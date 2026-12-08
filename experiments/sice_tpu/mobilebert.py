# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for SICE: HF dropout sites and the deterministic switch, the shared LoRA adapter, SICE's nnx.remat layer loop, float32 scores, a config builder and a strict loader; Tunix imports and the split/checkpoint remat removed.

"""MobileBERT bidirectional encoder.

Trigram embeddings concatenate adjacent token embeddings before projection.
Each layer uses an inverted bottleneck: attention and feed-forward networks
operate in true_hidden_size, with projections to and from hidden_size. Query
and key share a bottleneck projection; value reads the full hidden state.

The mobilebert-uncased configuration uses stacked ReLU feed-forward networks
and NoNorm, an elementwise affine transform, despite checkpoint tensors being
named LayerNorm. The backbone returns hidden states without a pooler or head.

For SICE, `MobileBertEncoder` computes Hugging Face's `MobileBertModel`
(transformers 4.55.2) in mobilebert-uncased's layout, which
`MobileBertConfig.from_hf_config` requires, in evaluation and training mode:

* Dropout where Hugging Face has it with bottlenecks: after the embeddings'
  NoNorm (`embeddings.dropout`), on the attention probabilities
  (`layers.{i}.attn.dropout`), and after the output bottleneck's projection,
  before its NoNorm (`layers.{i}.output_bottleneck_dropout`). The keyword
  `deterministic` turns every dropout off, the adapters' included.
* LoRA on `q_proj` (Hugging Face's `query`, on the shared bottleneck) and
  `v_proj` (`value`, on the layer input), called through `lora.apply`.
* Positions 0..T-1 in every window, token type 0, and a key mask that puts
  one finfo(float32).min in place of each padded key's score. At a window's
  last real token the trigram input reads the token after it, the pad id;
  Hugging Face, given the same padded ids, reads it too.
* NoNorm bounds no activation: |h| reaches 7.6e7 in mobilebert-uncased.

`MobileBertEncoder` holds only the frozen weights (`nnx.Param`), in
replicated sharding annotations (`ShardingConfig`): its dropouts have no RNG
state. `load_pretrained` builds it, loads every frozen weight strictly
(`loader.load_family_backbone`, by MobileBERT's name table `name_table`,
`CHECKPOINT_PREFIXES` and `is_ignored`), then attaches the LoRA adapters
(`LORA_TARGETS`) and the dropout streams. google/mobilebert-uncased has only
a `pytorch_model.bin`, which `loader.read_tensors` reads through a lazy
`torch.load`.

Precision (`precision.py`): the frozen weights are stored in the policy's
`frozen_param_dtype` and the encoder computes in its `compute_dtype`. NoNorm
and the softmax compute in float32, and the attention scores are cast to
float32 before they are scaled.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
import functools
import math
import sys
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np

from sice_tpu import loader
from sice_tpu import lora as lora_lib
from sice_tpu import precision

# The projections that get LoRA adapters (the GPU path's PEFT
# `target_modules`, Hugging Face's `query` and `value`): the query on the
# shared bottleneck and the value on the layer input, in every layer.
LORA_TARGETS = ("q_proj", "v_proj")

# The prefix of `MobileBertModel`'s names in pretraining checkpoints
# (`MobileBertForPreTraining`).
CHECKPOINT_PREFIXES = ("mobilebert.",)

# The layout of mobilebert-uncased, which this encoder implements: Hugging
# Face's `MobileBertConfig` fields and their values there (its defaults).
# With them Hugging Face always applies `embedding_transformation`, as this
# encoder does.
_LAYOUT = (
    ("normalization_type", "no_norm"),
    ("use_bottleneck", True),
    ("key_query_shared_bottleneck", True),
    ("use_bottleneck_attention", False),
    ("trigram_input", True),
)

# Hugging Face module names (relative to `encoder.layer.{i}`) of a layer's
# linear layers and NoNorms, mapped to their paths in an `EncoderLayer`; the
# stacked FFNs' are in `name_table`.
_LAYER_LINEARS: Mapping[str, tuple[str, ...]] = {
    "bottleneck.input.dense": ("bottleneck_input", "dense"),
    "bottleneck.attention.dense": ("bottleneck_attention", "dense"),
    "attention.self.query": ("attn", "q_proj"),
    "attention.self.key": ("attn", "k_proj"),
    "attention.self.value": ("attn", "v_proj"),
    "attention.output.dense": ("attn", "out_proj"),
    "intermediate.dense": ("final_intermediate",),
    "output.dense": ("final_output",),
    "output.bottleneck.dense": ("output_bottleneck",),
}
_LAYER_NORMS: Mapping[str, tuple[str, ...]] = {
    "bottleneck.input.LayerNorm": ("bottleneck_input", "norm"),
    "bottleneck.attention.LayerNorm": ("bottleneck_attention", "norm"),
    "attention.output.LayerNorm": ("attn", "out_norm"),
    "output.LayerNorm": ("final_output_norm",),
    "output.bottleneck.LayerNorm": ("output_bottleneck_norm",),
}

# Checkpoint tensors that the encoder, without a pooler, does not use: the
# pretraining heads, the pooler and the id buffers.
_IGNORED_PREFIXES = ("cls.", "pooler.")
_IGNORED_NAMES = frozenset(
    {"embeddings.position_ids", "embeddings.token_type_ids"}
)


@dataclasses.dataclass(frozen=True, slots=True)
class ShardingConfig:
  """Parameter partition specs for the MobileBERT model.

  SICE keeps MobileBERT's frozen weights whole on every device: every spec of
  `REPLICATED`, the one the modules use, is all-None.
  """

  emb_vd: P
  column_weight: P
  row_weight: P
  norm_weight: P


REPLICATED = ShardingConfig(
    emb_vd=P(None, None),
    column_weight=P(None, None),
    row_weight=P(None, None),
    norm_weight=P(None),
)


def _get_activation(name: str) -> Callable[[jax.Array], jax.Array]:
  """Returns the JAX activation corresponding to a supported HF name.

  Args:
    name: One of relu, silu, swish, gelu, gelu_new, or gelu_fast. GELU uses the
      exact error function; gelu_new and gelu_fast use the tanh approximation.

  Returns:
    An elementwise activation callable.

  Raises:
    ValueError: The activation name is unsupported.
  """
  if name == "relu":
    return jax.nn.relu
  if name in ("silu", "swish"):
    return jax.nn.silu
  if name == "gelu":
    return functools.partial(jax.nn.gelu, approximate=False)
  if name in ("gelu_new", "gelu_fast"):
    return functools.partial(jax.nn.gelu, approximate=True)
  raise ValueError(
      f"Unsupported activation: {name}. Expected one of: "
      "relu, silu, swish, gelu, gelu_new, gelu_fast."
  )


@dataclasses.dataclass(frozen=True)
class MobileBertConfig:
  """A Hugging Face `MobileBertModel` in mobilebert-uncased's layout.

  Hugging Face's names, but for `num_layers` (`num_hidden_layers`),
  `num_heads` (`num_attention_heads`), `hidden_dropout`
  (`hidden_dropout_prob`) and `attention_dropout`
  (`attention_probs_dropout_prob`). The defaults are Hugging Face's.

  Attributes:
    vocab_size: The vocabulary size.
    hidden_size: H, the width of the layers' input and output.
    embedding_size: E, the width of the word embeddings.
    true_hidden_size: The bottleneck's width, in which the attention and the
      FFNs compute (Hugging Face's `intra_bottleneck_size`).
    intermediate_size: The FFNs' inner width.
    num_layers: The number of layers.
    num_heads: The attention heads.
    num_feedforward_networks: The FFNs per layer, the last one followed by
      the output bottleneck.
    max_position_embeddings: The rows of the position table.
    type_vocab_size: The rows of the token-type table.
    hidden_act: The FFNs' activation (`_get_activation`).
    hidden_dropout: The dropout rate of the embeddings and the output
      bottleneck.
    attention_dropout: The dropout rate of the attention probabilities.
  """

  vocab_size: int
  hidden_size: int
  embedding_size: int
  true_hidden_size: int
  intermediate_size: int
  num_layers: int
  num_heads: int
  num_feedforward_networks: int
  max_position_embeddings: int = 512
  type_vocab_size: int = 2
  hidden_act: str = "relu"
  hidden_dropout: float = 0.0
  attention_dropout: float = 0.1

  @property
  def head_dim(self) -> int:
    return self.true_hidden_size // self.num_heads

  @classmethod
  def from_hf_config(cls, cfg: Mapping[str, Any]) -> MobileBertConfig:
    """Builds the config from a MobileBERT `config.json`.

    Missing keys take Hugging Face's `MobileBertConfig` defaults, those of
    mobilebert-uncased. As in Hugging Face, `true_hidden_size` is
    `intra_bottleneck_size` (the bottleneck is required): the
    `true_hidden_size` that Hugging Face writes, and does not read, is not
    read.

    Args:
      cfg: The parsed `config.json`.

    Returns:
      The matching `MobileBertConfig`.

    Raises:
      NotImplementedError: Naming the field, for a layout other than
        mobilebert-uncased's (`normalization_type` "no_norm",
        `use_bottleneck`, `key_query_shared_bottleneck`, not
        `use_bottleneck_attention`, `trigram_input`) or a `hidden_act` that
        `_get_activation` does not implement.
      ValueError: If the config is not a MobileBERT config.
    """
    model_type = cfg.get("model_type", "mobilebert")
    if model_type != "mobilebert":
      raise ValueError(
          f"Expected a MobileBERT config, got model_type={model_type}."
      )
    for field, supported in _LAYOUT:
      value = cfg.get(field, supported)
      if value != supported:
        raise NotImplementedError(
            f"MobileBERT's {field}={value!r} is not supported (only"
            f" {supported!r})."
        )
    hidden_act = cfg.get("hidden_act", "relu")
    try:
      _get_activation(hidden_act)
    except ValueError as e:
      raise NotImplementedError(
          f"MobileBERT's hidden_act={hidden_act!r} is not supported: {e}"
      ) from None
    return cls(
        vocab_size=int(cfg.get("vocab_size", 30522)),
        hidden_size=int(cfg.get("hidden_size", 512)),
        embedding_size=int(cfg.get("embedding_size", 128)),
        true_hidden_size=int(cfg.get("intra_bottleneck_size", 128)),
        intermediate_size=int(cfg.get("intermediate_size", 512)),
        num_layers=int(cfg.get("num_hidden_layers", 24)),
        num_heads=int(cfg.get("num_attention_heads", 4)),
        num_feedforward_networks=int(cfg.get("num_feedforward_networks", 4)),
        max_position_embeddings=int(cfg.get("max_position_embeddings", 512)),
        type_vocab_size=int(cfg.get("type_vocab_size", 2)),
        hidden_act=hidden_act,
        hidden_dropout=float(cfg.get("hidden_dropout_prob", 0.0)),
        attention_dropout=float(cfg.get("attention_probs_dropout_prob", 0.1)),
    )


class NoNorm(nnx.Module):
  """MobileBERT NoNorm: elementwise affine ``x * scale + bias`` (no norm)."""

  def __init__(
      self,
      dim: int,
      *,
      dtype,
      param_dtype,
      shd_config: ShardingConfig = REPLICATED,
  ):
    self.scale = nnx.Param(
        jnp.ones(dim, param_dtype), out_sharding=shd_config.norm_weight
    )
    self.bias = nnx.Param(
        jnp.zeros(dim, param_dtype), out_sharding=shd_config.norm_weight
    )
    self.dtype = dtype

  def __call__(self, x: jax.Array) -> jax.Array:
    result = x.astype(jnp.float32) * self.scale[...].astype(
        jnp.float32
    ) + self.bias[...].astype(jnp.float32)
    return result.astype(self.dtype)


def _no_norm(dim: int, policy: precision.Policy) -> NoNorm:
  """A NoNorm with the policy's dtypes."""
  return NoNorm(
      dim, dtype=policy.compute_dtype, param_dtype=policy.frozen_param_dtype
  )


def _linear(
    in_dim: int,
    out_dim: int,
    policy: precision.Policy,
    rngs: nnx.Rngs,
    *,
    sharding: P,
) -> nnx.Linear:
  """Builds a biased linear projection with an explicit partition spec."""
  return nnx.Linear(
      in_dim,
      out_dim,
      use_bias=True,
      rngs=rngs,
      dtype=policy.compute_dtype,
      param_dtype=policy.frozen_param_dtype,
      kernel_init=nnx.with_partitioning(
          nnx.initializers.lecun_normal(), sharding
      ),
      bias_init=nnx.with_partitioning(
          nnx.initializers.zeros_init(), P(sharding[-1])
      ),
  )


class Embeddings(nnx.Module):
  """Trigram word embeddings + learned position/token-type, then NoNorm."""

  def __init__(
      self,
      config: MobileBertConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    p = dict(dtype=policy.frozen_param_dtype)
    self.word_embeddings = nnx.Param(
        rngs.params.normal((config.vocab_size, config.embedding_size), **p),
        out_sharding=REPLICATED.emb_vd,
    )
    self.position_embeddings = nnx.Param(
        rngs.params.normal(
            (config.max_position_embeddings, config.hidden_size), **p
        ),
        out_sharding=REPLICATED.emb_vd,
    )
    self.token_type_embeddings = nnx.Param(
        rngs.params.normal((config.type_vocab_size, config.hidden_size), **p),
        out_sharding=REPLICATED.emb_vd,
    )
    # The trigram input: three embeddings per token.
    self.embedding_transformation = _linear(
        config.embedding_size * 3,
        config.hidden_size,
        policy,
        rngs,
        sharding=REPLICATED.column_weight,
    )
    self.norm = _no_norm(config.hidden_size, policy)
    self.dropout = nnx.Dropout(config.hidden_dropout)
    self.dtype = policy.compute_dtype

  def encode(
      self,
      tokens: jax.Array,
      positions: jax.Array,
      token_type_ids: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Embeds tokens with positions, token types, and trigram context.

    Args:
      tokens: [N, T] int token ids.
      positions: [N, T] rows of the position table.
      token_type_ids: [N, T] rows of the token-type table.
      deterministic: If True (evaluation), the dropout is off.

    Returns:
      [N, T, hidden_size] embeddings after NoNorm and the dropout.
    """
    x = self.word_embeddings[(tokens,)]
    # [next, current, previous], zeros beyond the window's ends.
    zero = jnp.zeros_like(x[:, :1, :])
    nxt = jnp.concatenate([x[:, 1:, :], zero], axis=1)
    prev = jnp.concatenate([zero, x[:, :-1, :]], axis=1)
    x = jnp.concatenate([nxt, x, prev], axis=-1)
    x = self.embedding_transformation(x)
    x = (
        x
        + self.position_embeddings[(positions,)]
        + self.token_type_embeddings[(token_type_ids,)]
    )
    x = self.norm(jnp.astype(x, self.dtype))
    return self.dropout(x, deterministic=deterministic)


class Bottleneck(nnx.Module):
  """Dense down-projection + NoNorm."""

  def __init__(
      self,
      in_dim: int,
      out_dim: int,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    self.dense = _linear(
        in_dim, out_dim, policy, rngs, sharding=REPLICATED.column_weight
    )
    self.norm = _no_norm(out_dim, policy)

  def __call__(self, x: jax.Array) -> jax.Array:
    return self.norm(self.dense(x))


class Attention(nnx.Module):
  """Bottleneck-space MHA; q/k from the shared bottleneck, v from hidden.

  The `q_proj` and `v_proj` projections are LoRA targets: they are called
  through `lora.apply`, so they may be replaced by `lora.LoraAdapter`s.
  """

  def __init__(
      self,
      config: MobileBertConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    t = config.true_hidden_size
    self.num_heads = config.num_heads
    self.head_dim = config.head_dim
    self.q_proj = _linear(
        t, t, policy, rngs, sharding=REPLICATED.column_weight
    )
    self.k_proj = _linear(
        t, t, policy, rngs, sharding=REPLICATED.column_weight
    )
    self.v_proj = _linear(
        config.hidden_size,
        t,
        policy,
        rngs,
        sharding=REPLICATED.column_weight,
    )
    self.out_proj = _linear(t, t, policy, rngs, sharding=REPLICATED.row_weight)
    self.out_norm = _no_norm(t, policy)
    self.dropout = nnx.Dropout(config.attention_dropout)

  def __call__(
      self,
      query_t: jax.Array,
      key_t: jax.Array,
      value_t: jax.Array,
      residual: jax.Array,
      key_mask: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Applies the attention block and its residual NoNorm.

    The scores are cast to float32, scaled, masked and normalised (softmax)
    in float32; the probabilities go back to the dtype of the values for
    their dropout and the context matmul.

    Args:
      query_t: [N, T, true_hidden_size] the shared bottleneck's output.
      key_t: The same.
      value_t: [N, T, hidden_size] the layer input.
      residual: [N, T, true_hidden_size] the input bottleneck's output.
      key_mask: [N, T] bool, True on the real tokens.
      deterministic: If True, the dropouts are off (the adapters' too).

    Returns:
      [N, T, true_hidden_size] the attention output.
    """
    b, s, _ = query_t.shape
    shape = (b, s, self.num_heads, self.head_dim)
    q = lora_lib.apply(self.q_proj, query_t, deterministic=deterministic)
    q = q.reshape(shape)
    k = self.k_proj(key_t).reshape(shape)
    v = lora_lib.apply(self.v_proj, value_t, deterministic=deterministic)
    v = v.reshape(shape)
    scores = jnp.einsum("bthd,bshd->bhts", q, k).astype(jnp.float32)
    scores = scores / math.sqrt(self.head_dim)
    scores = jnp.where(
        key_mask[:, None, None, :], scores, jnp.finfo(jnp.float32).min
    )
    probs = jax.nn.softmax(scores, axis=-1).astype(v.dtype)
    probs = self.dropout(probs, deterministic=deterministic)
    out = jnp.einsum("bhts,bshd->bthd", probs, v)
    out = out.reshape(b, s, self.num_heads * self.head_dim)
    return self.out_norm(self.out_proj(out) + residual)


class FFN(nnx.Module):
  """Bottleneck-space feed-forward (intermediate -> output) with NoNorm."""

  def __init__(
      self,
      config: MobileBertConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    t = config.true_hidden_size
    self.activation = _get_activation(config.hidden_act)
    self.intermediate = _linear(
        t,
        config.intermediate_size,
        policy,
        rngs,
        sharding=REPLICATED.column_weight,
    )
    self.output = _linear(
        config.intermediate_size,
        t,
        policy,
        rngs,
        sharding=REPLICATED.row_weight,
    )
    self.output_norm = _no_norm(t, policy)

  def __call__(self, x: jax.Array) -> jax.Array:
    h = self.activation(self.intermediate(x))
    return self.output_norm(self.output(h) + x)


class EncoderLayer(nnx.Module):
  """MobileBERT inverted-bottleneck transformer layer."""

  def __init__(
      self,
      config: MobileBertConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    self.activation = _get_activation(config.hidden_act)
    t = config.true_hidden_size
    self.bottleneck_input = Bottleneck(
        config.hidden_size, t, policy, rngs=rngs
    )
    self.bottleneck_attention = Bottleneck(
        config.hidden_size, t, policy, rngs=rngs
    )
    self.attn = Attention(config, policy, rngs=rngs)
    self.ffn_layers = nnx.List([
        FFN(config, policy, rngs=rngs)
        for _ in range(max(0, config.num_feedforward_networks - 1))
    ])
    self.final_intermediate = _linear(
        t,
        config.intermediate_size,
        policy,
        rngs,
        sharding=REPLICATED.column_weight,
    )
    self.final_output = _linear(
        config.intermediate_size,
        t,
        policy,
        rngs,
        sharding=REPLICATED.row_weight,
    )
    self.final_output_norm = _no_norm(t, policy)
    self.output_bottleneck = _linear(
        t, config.hidden_size, policy, rngs, sharding=REPLICATED.row_weight
    )
    self.output_bottleneck_dropout = nnx.Dropout(config.hidden_dropout)
    self.output_bottleneck_norm = _no_norm(config.hidden_size, policy)

  def __call__(
      self,
      hidden_states: jax.Array,
      key_mask: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Applies the layer.

    Args:
      hidden_states: [N, T, hidden_size] the layer input.
      key_mask: [N, T] bool, True on the real tokens.
      deterministic: If True, every dropout is off.

    Returns:
      [N, T, hidden_size] the layer output.
    """
    layer_input = self.bottleneck_input(hidden_states)
    shared = self.bottleneck_attention(hidden_states)
    x = self.attn(
        shared,
        shared,
        hidden_states,
        layer_input,
        key_mask,
        deterministic=deterministic,
    )
    for ffn in self.ffn_layers:
      x = ffn(x)
    return self.feed_forward(x, hidden_states, deterministic=deterministic)

  def feed_forward(
      self, x: jax.Array, hidden_states: jax.Array, *, deterministic: bool
  ) -> jax.Array:
    """Applies the feed-forward block and residual normalization."""
    inter = self.activation(self.final_intermediate(x))
    layer_output = self.final_output_norm(self.final_output(inter) + x)
    out = self.output_bottleneck_dropout(
        self.output_bottleneck(layer_output), deterministic=deterministic
    )
    return self.output_bottleneck_norm(out + hidden_states)


@functools.partial(nnx.remat, static_argnums=(3,))
def _remat_layer(
    layer: EncoderLayer,
    hidden_states: jax.Array,
    key_mask: jax.Array,
    deterministic: bool,
) -> jax.Array:
  return layer(hidden_states, key_mask, deterministic=deterministic)


class MobileBertEncoder(nnx.Module):
  """MobileBERT bidirectional encoder; returns ``last_hidden_state``.

  Hugging Face's `MobileBertModel` without a pooler. Built with frozen
  weights only; `lora.attach_training_modules` adds the LoRA adapters and the
  dropout streams (as `load_pretrained` does).

  Attributes:
    config: The architecture.
    lora_config: The adapters' LoRA configuration, or None (no adapters, or
      none attached yet).
    remat: Whether each layer is rematerialised in the backward pass.
    policy: The precision policy (`precision.py`).
    embeddings: The embedding block.
    layers: The encoder layers.
  """

  def __init__(
      self,
      config: MobileBertConfig,
      *,
      rngs: nnx.Rngs,
      remat: bool = False,
      policy: precision.Policy = precision.FP32,
  ):
    """Builds the encoder with random frozen weights and no dropout state.

    The weights are random draws, zero biases and unit NoNorm scales; only
    tests use them, since `load_pretrained` overwrites every one.

    Args:
      config: The architecture.
      rngs: Random stream for the weights (`params`, falls back to
        `default`).
      remat: Recompute each layer's activations in the backward pass
        (`nnx.remat`). It saves memory and does not change the dropout masks.
      policy: The dtype the frozen weights are stored in and the one the
        encoder computes in. Default: float32 throughout, Hugging Face's
        numerics, which the tests compare against; `load_pretrained` takes the
        run's policy.
    """
    self.config = config
    self.lora_config = None
    self.remat = remat
    self.policy = policy
    self.embeddings = Embeddings(config, policy, rngs=rngs)
    self.layers = nnx.List([
        EncoderLayer(config, policy, rngs=rngs)
        for _ in range(config.num_layers)
    ])

  def __call__(
      self,
      input_ids: jax.Array,
      attention_mask: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Encodes a batch of token windows.

    Args:
      input_ids: [N, T] int token ids; T <= max_position_embeddings.
      attention_mask: [N, T] bool or int, 1 for real tokens, 0 for padding.
      deterministic: If True (evaluation), every dropout is off.

    Returns:
      [N, T, hidden_size] last hidden state, in the policy's compute dtype.

    Raises:
      ValueError: If T exceeds the position table's rows.
    """
    b, s = input_ids.shape
    if s > self.config.max_position_embeddings:
      raise ValueError(
          f"A window of T={s} tokens takes positions 0 to {s - 1}, beyond the"
          " position table's"
          f" max_position_embeddings={self.config.max_position_embeddings}"
          " rows."
      )
    positions = jnp.broadcast_to(
        jnp.arange(s, dtype=jnp.int32)[None, :], (b, s)
    )
    token_type_ids = jnp.zeros((b, s), dtype=jnp.int32)
    key_mask = attention_mask.astype(jnp.bool_)
    x = self.embeddings.encode(
        input_ids, positions, token_type_ids, deterministic=deterministic
    )
    for layer in self.layers:
      if self.remat:
        x = _remat_layer(layer, x, key_mask, deterministic)
      else:
        x = layer(x, key_mask, deterministic=deterministic)
    return x


# ----------------------------------------------------------------------------
# Checkpoint names (PyTorch `MobileBertModel` names) and loading.
# ----------------------------------------------------------------------------


def _linear_rows(
    name: str, path: tuple[str | int, ...]
) -> dict[str, loader.Target]:
  """A linear layer's weight [out, in], transposed into a kernel, and bias."""
  return {
      f"{name}.weight": loader.Target((*path, "kernel"), np.transpose),
      f"{name}.bias": loader.Target((*path, "bias")),
  }


def _norm_rows(
    name: str, path: tuple[str | int, ...]
) -> dict[str, loader.Target]:
  """A NoNorm's weight (`scale`) and bias, named LayerNorm by Hugging Face."""
  return {
      f"{name}.weight": loader.Target((*path, "scale")),
      f"{name}.bias": loader.Target((*path, "bias")),
  }


def name_table(config: MobileBertConfig) -> dict[str, loader.Target]:
  """MobileBERT's checkpoint names to the frozen weights of an encoder.

  The mapping, expanded per layer and per stacked FFN: canonical
  `MobileBertModel` names (`loader.canonical_name` with `CHECKPOINT_PREFIXES`)
  to the paths of the weights in a `MobileBertEncoder` of `config` built
  without adapters. PyTorch's linear weights [out, in] are transposed into
  kernels [in, out].

  Args:
    config: The architecture.

  Returns:
    The table: the embeddings' rows, then each layer's.
  """
  table = {
      f"embeddings.{name}.weight": loader.Target(("embeddings", name))
      for name in (
          "word_embeddings",
          "position_embeddings",
          "token_type_embeddings",
      )
  }
  table |= _linear_rows(
      "embeddings.embedding_transformation",
      ("embeddings", "embedding_transformation"),
  )
  table |= _norm_rows("embeddings.LayerNorm", ("embeddings", "norm"))
  for i in range(config.num_layers):
    prefix = f"encoder.layer.{i}"
    for hf_name, path in _LAYER_LINEARS.items():
      table |= _linear_rows(f"{prefix}.{hf_name}", ("layers", i, *path))
    for hf_name, path in _LAYER_NORMS.items():
      table |= _norm_rows(f"{prefix}.{hf_name}", ("layers", i, *path))
    for j in range(config.num_feedforward_networks - 1):
      ffn = ("layers", i, "ffn_layers", j)
      table |= _linear_rows(
          f"{prefix}.ffn.{j}.intermediate.dense", (*ffn, "intermediate")
      )
      table |= _linear_rows(f"{prefix}.ffn.{j}.output.dense", (*ffn, "output"))
      table |= _norm_rows(
          f"{prefix}.ffn.{j}.output.LayerNorm", (*ffn, "output_norm")
      )
  return table


def is_ignored(name: str) -> bool:
  """Whether the encoder, without a pooler, leaves a checkpoint tensor unused.

  Args:
    name: A canonical checkpoint name.

  Returns:
    True for the pretraining heads (`cls.`), the pooler and the position and
    token-type id buffers.
  """
  return name in _IGNORED_NAMES or name.startswith(_IGNORED_PREFIXES)


def load_pretrained(
    model: str,
    *,
    lora: lora_lib.LoraConfig | None,
    rngs: nnx.Rngs,
    policy: precision.Policy,
    remat: bool = False,
    mesh: jax.sharding.Mesh | None = None,
    shard_weights: bool = False,
) -> MobileBertEncoder:
  """Builds a `MobileBertEncoder` with pretrained weights, then its adapters.

  `loader.load_family_backbone` with MobileBERT's architecture and names: the
  encoder is built without adapters or dropout state, every frozen weight is
  loaded strictly, and then the LoRA adapters (on `LORA_TARGETS`) and the
  dropout streams are attached (`lora.attach_training_modules`).

  Args:
    model: A MobileBERT checkpoint: a local directory or a Hugging Face model
      id at its default revision (`loader.resolve`), holding `config.json`
      and one of the weight files `loader.resolve` reads
      (google/mobilebert-uncased: `pytorch_model.bin`).
    lora: LoRA configuration, or None for no adapters.
    rngs: Random streams for the LoRA A initialisation (`params`) and the
      dropout masks (`dropout`); both fall back to `default`. The random
      frozen weights of the build, which the load overwrites, come from a
      stream of their own.
    policy: The run's precision policy (`precision.policy_for`): the frozen
      weights are stored in its `frozen_param_dtype` and the encoder
      computes in its `compute_dtype`.
    remat: See `MobileBertEncoder`.
    mesh: If given, the encoder's state is placed on it, replicated.
    shard_weights: Must be False: MobileBERT's frozen weights stay whole on
      every device.

  Returns:
    The encoder; frozen weights are `nnx.Param`, adapters `nnx.LoRAParam`.

  Raises:
    ValueError: If `shard_weights` is set, or on a checkpoint whose tensors
      do not map onto the encoder (`loader.load_strict`).
    NotImplementedError: For a configuration `MobileBertConfig.from_hf_config`
      does not implement.
  """
  if shard_weights:
    raise ValueError(
        "MobileBERT keeps its frozen weights whole on every device: it does"
        " not support --tpu_shard_weights on."
    )
  return loader.load_family_backbone(
      sys.modules[__name__],
      model,
      config_from_hf=MobileBertConfig.from_hf_config,
      build=lambda config, weight_rngs: MobileBertEncoder(
          config, rngs=weight_rngs, remat=remat, policy=policy
      ),
      lora_targets=LORA_TARGETS,
      lora=lora,
      rngs=rngs,
      policy=policy,
      mesh=mesh,
  )
