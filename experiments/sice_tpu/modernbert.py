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
# Modified for SICE: attention through sice_tpu.attention.attend, HF dropout sites and the deterministic switch, the shared LoRA adapter, SICE's nnx.remat layer loop, a config builder and a strict loader; Tunix imports, the [B, S, S] masks and the split/checkpoint remat removed.

"""ModernBERT bidirectional encoder.

Pre-norm blocks alternate global and sliding-window attention, with separate
rotary frequencies for each. Attention uses a fused Wqkv projection; the GeGLU
MLP uses Wi and Wo projections. LayerNorms and linear projections are bias-free,
and the first block's attention norm is the identity.

The backbone returns hidden states without an MLM head. Padding masks exclude
padded keys; output states at padded positions are not meaningful.

For SICE, `ModernBertEncoder` computes Hugging Face's `ModernBertModel`
(transformers 4.55.2) without biases or RoPE scaling, as
`ModernBertConfig.from_hf_config` requires, in evaluation and training mode:

* Attention through `attention.attend`, looked up as the module attribute
  when called (splash on a TPU, else dense or chunked): full in the global
  layers (layer i with i % `global_attn_every_n_layers` == 0) and within the
  band (`local_attention // 2`, `local_attention // 2`) in the others, Hugging
  Face's |i - j| <= `local_attention // 2`. The attention mask goes in as
  segment ids, so the encoder builds no [B, T, T] mask; a padded token
  attends to padding only (finite, never read).
* Positions 0..T-1 in every window; RoPE (rotate-half, float32 angles) with
  `global_rope_theta` in the global layers and `local_rope_theta` in the
  others.
* Dropout where Hugging Face has it: after the embeddings' norm
  (`embeddings.drop`, `embedding_dropout`), on the attention probabilities
  (`layers.{i}.attn.probs_dropout`, inside `attention.attend`) and after
  `Wo` (`layers.{i}.attn.out_drop`), both at `attention_dropout`, and in the
  MLP between act(input) * gate and `Wo` (`layers.{i}.mlp.drop`,
  `mlp_dropout`). The keyword `deterministic` turns every dropout off, the
  adapters' included. Only dense attention drops out probabilities: every
  rate is 0 in the public checkpoints, so splash runs in training too, and a
  positive `attention_dropout` takes the dense path in training.
* LoRA on the fused `Wqkv`, called through `lora.apply`: one adapter, whose
  B spans q, k and v, its delta added before the split, as PEFT's.
* The LayerNorms use the configuration's `norm_eps`, not a default
  (`modernbert_test.test_modernbert_config`).

`ModernBertEncoder` holds only the frozen weights (`nnx.Param`), in
replicated sharding annotations (`ShardingConfig`): its dropouts have no RNG
state. `load_pretrained` builds it, loads every frozen weight strictly
(`loader.load_family_backbone`, by ModernBERT's name table `name_table`,
`CHECKPOINT_PREFIXES` and `is_ignored`), then attaches the LoRA adapters
(`LORA_TARGETS`) and the dropout streams.

Precision (`precision.py`): the frozen weights are stored in the policy's
`frozen_param_dtype` and the encoder computes in its `compute_dtype`. The
LayerNorms, the RoPE angles and the attention logits and softmax compute in
float32.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
import functools
import sys
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np

from sice_tpu import attention
from sice_tpu import loader
from sice_tpu import lora as lora_lib
from sice_tpu import precision

# The projection that gets a LoRA adapter (the GPU path's PEFT
# `target_modules`): the fused query-key-value projection of every layer.
LORA_TARGETS = ("Wqkv",)

# The prefix of `ModernBertModel`'s names in the Hub's checkpoints
# (`ModernBertForMaskedLM`).
CHECKPOINT_PREFIXES = ("model.",)

# Checkpoint tensors that the encoder, without an MLM head, does not use: the
# head (`head.dense`, `head.norm`) and the decoder's bias and tied weight.
_IGNORED_PREFIXES = ("head.", "decoder.")

# Configuration fields whose True value adds a bias that this encoder does
# not implement.
_BIASES = ("attention_bias", "mlp_bias", "norm_bias")

# A layer's linear projections (relative to `layers.{i}`), the same names in
# Hugging Face's `ModernBertEncoderLayer` and in an `EncoderLayer`.
_LAYER_LINEARS = (
    ("attn", "Wqkv"),
    ("attn", "Wo"),
    ("mlp", "Wi"),
    ("mlp", "Wo"),
)


@dataclasses.dataclass(frozen=True, slots=True)
class ShardingConfig:
  """Parameter partition specs for the ModernBERT model.

  SICE keeps ModernBERT's frozen weights whole on every device: every spec of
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
class ModernBertConfig:
  """A Hugging Face `ModernBertModel` without biases or RoPE scaling.

  Hugging Face's names, but for `num_layers` (`num_hidden_layers`),
  `num_heads` (`num_attention_heads`) and `hidden_act`
  (`hidden_activation`). The defaults are Hugging Face's (ModernBERT-base's).

  Attributes:
    vocab_size: The vocabulary size.
    hidden_size: D, the width of the layers' input and output.
    intermediate_size: The GeGLU MLP's inner width (`Wi` gives twice it).
    num_layers: The number of layers.
    num_heads: The attention heads.
    max_position_embeddings: The longest input of the pretraining; RoPE
      itself has no position table.
    global_attn_every_n_layers: Layer i attends globally when i is a
      multiple of it, else within the local band.
    local_attention: The local band's full width: a token attends to the
      tokens at most `local_attention // 2` positions away.
    global_rope_theta: RoPE's base in the global layers.
    local_rope_theta: RoPE's base in the local layers.
    norm_eps: The LayerNorms' epsilon.
    hidden_act: The MLP's activation (`_get_activation`).
    embedding_dropout: The dropout rate after the embeddings' norm.
    attention_dropout: The dropout rate of the attention probabilities and
      of the attention output (after `Wo`).
    mlp_dropout: The dropout rate in the MLP, before `Wo`.
  """

  vocab_size: int
  hidden_size: int
  intermediate_size: int
  num_layers: int
  num_heads: int
  max_position_embeddings: int = 8192
  global_attn_every_n_layers: int = 3
  local_attention: int = 128
  global_rope_theta: float = 160000.0
  local_rope_theta: float = 10000.0
  norm_eps: float = 1e-5
  hidden_act: str = "gelu"
  embedding_dropout: float = 0.0
  attention_dropout: float = 0.0
  mlp_dropout: float = 0.0

  @property
  def head_dim(self) -> int:
    return self.hidden_size // self.num_heads

  def is_global(self, layer_idx: int) -> bool:
    """Returns whether layer_idx uses global attention."""
    return layer_idx % self.global_attn_every_n_layers == 0

  @classmethod
  def from_hf_config(cls, cfg: Mapping[str, Any]) -> ModernBertConfig:
    """Builds the config from a ModernBERT `config.json`.

    Missing keys take Hugging Face's `ModernBertConfig` defaults. A
    `local_rope_theta` of None is the global theta, as in Hugging Face.

    Args:
      cfg: The parsed `config.json`.

    Returns:
      The matching `ModernBertConfig`.

    Raises:
      NotImplementedError: Naming the field, for `attention_bias`, `mlp_bias`
        or `norm_bias` True, a `rope_scaling`, or a `hidden_activation` that
        `_get_activation` does not implement.
      ValueError: If the config is not a ModernBERT config.
    """
    model_type = cfg.get("model_type", "modernbert")
    if model_type != "modernbert":
      raise ValueError(
          f"Expected a ModernBERT config, got model_type={model_type}."
      )
    for field in _BIASES:
      if cfg.get(field, False):
        raise NotImplementedError(
            f"ModernBERT's {field}={cfg[field]!r} is not supported (only"
            " False)."
        )
    if cfg.get("rope_scaling") is not None:
      raise NotImplementedError(
          f"ModernBERT's rope_scaling={cfg['rope_scaling']!r} is not"
          " supported (only None)."
      )
    hidden_act = cfg.get("hidden_activation", "gelu")
    try:
      _get_activation(hidden_act)
    except ValueError as e:
      raise NotImplementedError(
          f"ModernBERT's hidden_activation={hidden_act!r} is not supported:"
          f" {e}"
      ) from None
    global_rope_theta = float(cfg.get("global_rope_theta", 160000.0))
    local_rope_theta = cfg.get("local_rope_theta", 10000.0)
    return cls(
        vocab_size=int(cfg.get("vocab_size", 50368)),
        hidden_size=int(cfg.get("hidden_size", 768)),
        intermediate_size=int(cfg.get("intermediate_size", 1152)),
        num_layers=int(cfg.get("num_hidden_layers", 22)),
        num_heads=int(cfg.get("num_attention_heads", 12)),
        max_position_embeddings=int(cfg.get("max_position_embeddings", 8192)),
        global_attn_every_n_layers=int(
            cfg.get("global_attn_every_n_layers", 3)
        ),
        local_attention=int(cfg.get("local_attention", 128)),
        global_rope_theta=global_rope_theta,
        local_rope_theta=(
            global_rope_theta
            if local_rope_theta is None
            else float(local_rope_theta)
        ),
        norm_eps=float(cfg.get("norm_eps", 1e-5)),
        hidden_act=hidden_act,
        embedding_dropout=float(cfg.get("embedding_dropout", 0.0)),
        attention_dropout=float(cfg.get("attention_dropout", 0.0)),
        mlp_dropout=float(cfg.get("mlp_dropout", 0.0)),
    )


class LayerNorm(nnx.Module):
  """Bias-free LayerNorm (weight only), computed in float32."""

  def __init__(self, dim: int, *, norm_eps: float, dtype, param_dtype):
    self.w = nnx.Param(
        jnp.ones(dim, param_dtype), out_sharding=REPLICATED.norm_weight
    )
    self.norm_eps = norm_eps
    self.dtype = dtype

  @jax.named_scope("layer_norm")
  def __call__(self, x: jax.Array) -> jax.Array:
    x = jnp.astype(x, jnp.float32)
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
    normed = (x - mean) * jax.lax.rsqrt(var + self.norm_eps)
    return jnp.astype(normed * jnp.astype(self.w[...], jnp.float32), self.dtype)


def _layer_norm(
    config: ModernBertConfig, policy: precision.Policy
) -> LayerNorm:
  """A LayerNorm of the hidden width with the config's eps and the dtypes."""
  return LayerNorm(
      config.hidden_size,
      norm_eps=config.norm_eps,
      dtype=policy.compute_dtype,
      param_dtype=policy.frozen_param_dtype,
  )


def _linear(
    in_dim: int,
    out_dim: int,
    policy: precision.Policy,
    rngs: nnx.Rngs,
    *,
    sharding: P,
) -> nnx.Linear:
  """Builds a bias-free linear projection with an explicit partition spec."""
  return nnx.Linear(
      in_dim,
      out_dim,
      use_bias=False,
      rngs=rngs,
      dtype=policy.compute_dtype,
      param_dtype=policy.frozen_param_dtype,
      kernel_init=nnx.with_partitioning(
          nnx.initializers.lecun_normal(), sharding
      ),
  )


def _rotate_half(x: jax.Array) -> jax.Array:
  x1, x2 = jnp.split(x, 2, axis=-1)
  return jnp.concatenate([-x2, x1], axis=-1)


def _apply_rope(
    q: jax.Array,
    k: jax.Array,
    positions: jax.Array,
    head_dim: int,
    theta: float,
) -> tuple[jax.Array, jax.Array]:
  """Full-head rotate_half RoPE. q/k: [B,S,H,D]; positions: [B,S]."""
  inv_freq = 1.0 / (
      theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim)
  )
  freqs = positions.astype(jnp.float32)[..., None] * inv_freq[None, None, :]
  emb = jnp.concatenate([freqs, freqs], axis=-1)  # [B,S,D]
  cos = jnp.cos(emb)[:, :, None, :].astype(q.dtype)
  sin = jnp.sin(emb)[:, :, None, :].astype(q.dtype)
  return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class Attention(nnx.Module):
  """ModernBERT attention: fused Wqkv, RoPE, scaled, global or local band.

  `Wqkv` is the LoRA target: it is called through `lora.apply`, so it may be
  replaced by a `lora.LoraAdapter`.
  """

  def __init__(
      self,
      config: ModernBertConfig,
      layer_idx: int,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
      mesh: jax.sharding.Mesh | None,
  ):
    self.num_heads = config.num_heads
    self.head_dim = config.head_dim
    self.scale = config.head_dim**-0.5
    self.is_global = config.is_global(layer_idx)
    self.rope_theta = (
        config.global_rope_theta if self.is_global else config.local_rope_theta
    )
    half = config.local_attention // 2
    self.local_window = None if self.is_global else (half, half)
    dim = config.num_heads * config.head_dim
    self.Wqkv = _linear(  # HF checkpoint name; pylint: disable=invalid-name
        config.hidden_size,
        3 * dim,
        policy,
        rngs,
        sharding=REPLICATED.column_weight,
    )
    self.Wo = _linear(  # HF checkpoint name; pylint: disable=invalid-name
        dim, config.hidden_size, policy, rngs, sharding=REPLICATED.row_weight
    )
    self.probs_dropout = nnx.Dropout(config.attention_dropout)
    self.out_drop = nnx.Dropout(config.attention_dropout)
    self.mesh = mesh

  @jax.named_scope("attention")
  def __call__(
      self,
      x: jax.Array,
      positions: jax.Array,
      segment_ids: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Applies the attention block, without its residual.

    Args:
      x: [N, T, D] the normalised layer input.
      positions: [N, T] the tokens' positions.
      segment_ids: int32 [N, T], 1 on the real tokens and 0 on padding.
      deterministic: If True, the dropouts are off (the adapter's too).

    Returns:
      [N, T, D] the attention output after `Wo` and its dropout.
    """
    b, s, _ = x.shape
    # Hugging Face's split of the fused projection, after the adapter's delta.
    qkv = lora_lib.apply(self.Wqkv, x, deterministic=deterministic).reshape(
        b, s, 3, self.num_heads, self.head_dim
    )
    q = qkv[:, :, 0]
    k = qkv[:, :, 1]
    v = qkv[:, :, 2]
    q, k = _apply_rope(q, k, positions, self.head_dim, self.rope_theta)
    out = attention.attend(
        q,
        k,
        v,
        segment_ids,
        scale=self.scale,
        mask="full",
        local_window=self.local_window,
        dropout=self.probs_dropout,
        deterministic=deterministic,
        mesh=self.mesh,
    )
    out = out.reshape(b, s, self.num_heads * self.head_dim)
    return self.out_drop(self.Wo(out), deterministic=deterministic)


class MLP(nnx.Module):
  """ModernBERT GeGLU MLP: Wi -> (input, gate) -> act(input) * gate -> Wo."""

  def __init__(
      self,
      config: ModernBertConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    self.activation = _get_activation(config.hidden_act)
    self.Wi = _linear(  # HF checkpoint name; pylint: disable=invalid-name
        config.hidden_size,
        2 * config.intermediate_size,
        policy,
        rngs,
        sharding=REPLICATED.column_weight,
    )
    self.Wo = _linear(  # HF checkpoint name; pylint: disable=invalid-name
        config.intermediate_size,
        config.hidden_size,
        policy,
        rngs,
        sharding=REPLICATED.row_weight,
    )
    self.drop = nnx.Dropout(config.mlp_dropout)

  @jax.named_scope("feed_forward")
  def __call__(self, x: jax.Array, *, deterministic: bool) -> jax.Array:
    inp, gate = jnp.split(self.Wi(x), 2, axis=-1)
    h = self.drop(self.activation(inp) * gate, deterministic=deterministic)
    return self.Wo(h)


class EncoderLayer(nnx.Module):
  """ModernBERT pre-norm block (layer 0 has an identity attn norm)."""

  def __init__(
      self,
      config: ModernBertConfig,
      layer_idx: int,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
      mesh: jax.sharding.Mesh | None,
  ):
    # Layer 0's attention norm is the identity.
    self.attn_norm = None if layer_idx == 0 else _layer_norm(config, policy)
    self.attn = Attention(config, layer_idx, policy, rngs=rngs, mesh=mesh)
    self.mlp_norm = _layer_norm(config, policy)
    self.mlp = MLP(config, policy, rngs=rngs)

  def __call__(
      self,
      x: jax.Array,
      positions: jax.Array,
      segment_ids: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Applies the layer.

    Args:
      x: [N, T, D] the layer input.
      positions: [N, T] the tokens' positions.
      segment_ids: int32 [N, T], 1 on the real tokens and 0 on padding.
      deterministic: If True, every dropout is off.

    Returns:
      [N, T, D] the layer output.
    """
    attn_in = x if self.attn_norm is None else self.attn_norm(x)
    x = x + self.attn(
        attn_in, positions, segment_ids, deterministic=deterministic
    )
    return x + self.mlp(self.mlp_norm(x), deterministic=deterministic)


@functools.partial(nnx.remat, static_argnums=(4,))
def _remat_layer(
    layer: EncoderLayer,
    x: jax.Array,
    positions: jax.Array,
    segment_ids: jax.Array,
    deterministic: bool,
) -> jax.Array:
  return layer(x, positions, segment_ids, deterministic=deterministic)


class Embedder(nnx.Module):
  """Token embeddings + bias-free LayerNorm (no position table; RoPE)."""

  def __init__(
      self,
      config: ModernBertConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    self.tok_embeddings = nnx.Param(
        rngs.params.normal(
            (config.vocab_size, config.hidden_size),
            dtype=policy.frozen_param_dtype,
        ),
        out_sharding=REPLICATED.emb_vd,
    )
    self.norm = _layer_norm(config, policy)
    self.drop = nnx.Dropout(config.embedding_dropout)
    self.dtype = policy.compute_dtype

  def encode(self, tokens: jax.Array, *, deterministic: bool) -> jax.Array:
    """Embeds tokens into the compute dtype: norm, then the dropout."""
    x = self.norm(jnp.astype(self.tok_embeddings[(tokens,)], self.dtype))
    return self.drop(x, deterministic=deterministic)


class ModernBertEncoder(nnx.Module):
  """ModernBERT bidirectional encoder; returns ``last_hidden_state``.

  Hugging Face's `ModernBertModel`. Built with frozen weights only;
  `lora.attach_training_modules` adds the LoRA adapters and the dropout
  streams (as `load_pretrained` does).

  Attributes:
    config: The architecture.
    lora_config: The adapters' LoRA configuration, or None (no adapters, or
      none attached yet).
    remat: Whether each layer is rematerialised in the backward pass.
    policy: The precision policy (`precision.py`).
    embeddings: The token embeddings and their norm.
    layers: The encoder layers.
    final_norm: The norm of the last layer's output.
  """

  def __init__(
      self,
      config: ModernBertConfig,
      *,
      rngs: nnx.Rngs,
      remat: bool = False,
      policy: precision.Policy = precision.FP32,
      mesh: jax.sharding.Mesh | None = None,
  ):
    """Builds the encoder with random frozen weights and no dropout state.

    The weights are random draws and unit norm weights; only tests use them,
    since `load_pretrained` overwrites every one.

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
      mesh: The run's device mesh, on which `attention.attend` runs splash
        attention per device, or None for one device.
    """
    self.config = config
    self.lora_config = None
    self.remat = remat
    self.policy = policy
    self.embeddings = Embedder(config, policy, rngs=rngs)
    self.layers = nnx.List([
        EncoderLayer(config, i, policy, rngs=rngs, mesh=mesh)
        for i in range(config.num_layers)
    ])
    self.final_norm = _layer_norm(config, policy)

  def __call__(
      self,
      input_ids: jax.Array,
      attention_mask: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Encodes a batch of token windows.

    Args:
      input_ids: [N, T] int token ids.
      attention_mask: [N, T] bool or int, 1 for real tokens, 0 for padding.
      deterministic: If True (evaluation), every dropout is off.

    Returns:
      [N, T, hidden_size] last hidden state, in the policy's compute dtype.
    """
    b, s = input_ids.shape
    positions = jnp.broadcast_to(
        jnp.arange(s, dtype=jnp.int32)[None, :], (b, s)
    )
    segment_ids = jnp.asarray(attention_mask).astype(jnp.int32)
    x = self.embeddings.encode(input_ids, deterministic=deterministic)
    for layer in self.layers:
      if self.remat:
        x = _remat_layer(layer, x, positions, segment_ids, deterministic)
      else:
        x = layer(x, positions, segment_ids, deterministic=deterministic)
    return self.final_norm(x)


# ----------------------------------------------------------------------------
# Checkpoint names (PyTorch `ModernBertModel` names) and loading.
# ----------------------------------------------------------------------------


def name_table(config: ModernBertConfig) -> dict[str, loader.Target]:
  """ModernBERT's checkpoint names to the frozen weights of an encoder.

  The mapping, expanded per layer: canonical `ModernBertModel` names
  (`loader.canonical_name` with `CHECKPOINT_PREFIXES`) to the paths of the
  weights in a `ModernBertEncoder` of `config` built without adapters. Layer 0
  has no `attn_norm` (the identity); PyTorch's linear weights [out, in] are
  transposed into kernels [in, out], `Wqkv` and `Wi` kept fused.

  Args:
    config: The architecture.

  Returns:
    The table: the embeddings' rows, each layer's, then the final norm's.
  """
  table = {
      "embeddings.tok_embeddings.weight": loader.Target(
          ("embeddings", "tok_embeddings")
      ),
      "embeddings.norm.weight": loader.Target(("embeddings", "norm", "w")),
  }
  for i in range(config.num_layers):
    norms = ("attn_norm", "mlp_norm") if i else ("mlp_norm",)
    for norm in norms:
      table[f"layers.{i}.{norm}.weight"] = loader.Target(
          ("layers", i, norm, "w")
      )
    for block, name in _LAYER_LINEARS:
      table[f"layers.{i}.{block}.{name}.weight"] = loader.Target(
          ("layers", i, block, name, "kernel"), np.transpose
      )
  table["final_norm.weight"] = loader.Target(("final_norm", "w"))
  return table


def is_ignored(name: str) -> bool:
  """Whether the encoder, without an MLM head, leaves a tensor unused.

  Args:
    name: A canonical checkpoint name.

  Returns:
    True for the MLM head (`head.`) and its decoder (`decoder.`: its bias,
    and its weight, tied to the token embeddings, where a file holds it).
  """
  return name.startswith(_IGNORED_PREFIXES)


def load_pretrained(
    model: str,
    *,
    lora: lora_lib.LoraConfig | None,
    rngs: nnx.Rngs,
    policy: precision.Policy,
    remat: bool = False,
    mesh: jax.sharding.Mesh | None = None,
    shard_weights: bool = False,
) -> ModernBertEncoder:
  """Builds a `ModernBertEncoder` with pretrained weights, then its adapters.

  `loader.load_family_backbone` with ModernBERT's architecture and names: the
  encoder is built without adapters or dropout state, every frozen weight is
  loaded strictly, and then the LoRA adapter (on `LORA_TARGETS`) and the
  dropout streams are attached (`lora.attach_training_modules`).

  Args:
    model: A ModernBERT checkpoint: a local directory or a Hugging Face model
      id at its default revision (`loader.resolve`), holding `config.json`
      and one of the weight files `loader.resolve` reads
      (answerdotai/ModernBERT-base: `model.safetensors`).
    lora: LoRA configuration, or None for no adapters.
    rngs: Random streams for the LoRA A initialisation (`params`) and the
      dropout masks (`dropout`); both fall back to `default`. The random
      frozen weights of the build, which the load overwrites, come from a
      stream of their own.
    policy: The run's precision policy (`precision.policy_for`): the frozen
      weights are stored in its `frozen_param_dtype` and the encoder
      computes in its `compute_dtype`.
    remat: See `ModernBertEncoder`.
    mesh: If given, the encoder's state is placed on it, replicated, and
      `attention.attend` runs splash attention per device on it.
    shard_weights: Must be False: ModernBERT's frozen weights stay whole on
      every device.

  Returns:
    The encoder; frozen weights are `nnx.Param`, adapters `nnx.LoRAParam`.

  Raises:
    ValueError: If `shard_weights` is set, or on a checkpoint whose tensors
      do not map onto the encoder (`loader.load_strict`).
    NotImplementedError: For a configuration `ModernBertConfig.from_hf_config`
      does not implement.
  """
  if shard_weights:
    raise ValueError(
        "ModernBERT keeps its frozen weights whole on every device: it does"
        " not support --tpu_shard_weights on."
    )
  return loader.load_family_backbone(
      sys.modules[__name__],
      model,
      config_from_hf=ModernBertConfig.from_hf_config,
      build=lambda config, weight_rngs: ModernBertEncoder(
          config, rngs=weight_rngs, remat=remat, policy=policy, mesh=mesh
      ),
      lora_targets=LORA_TARGETS,
      lora=lora,
      rngs=rngs,
      policy=policy,
      mesh=mesh,
  )
