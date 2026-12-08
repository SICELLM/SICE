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
# Modified for SICE: encoder only (no KV cache, sampler, logits or LM head); Hugging Face dropout sites with a deterministic switch; SICE's nnx.remat layer loop; attention through sice_tpu.attention, local layers by its one-sided band; LoRA through sice_tpu.lora; strict loading by a name table.

"""GPT-Neo decoder-only language model.

Learned token and absolute-position embeddings feed pre-LayerNorm blocks with
alternating global and local causal attention. Query, key, and value
projections are bias-free; output projections include bias. Attention scores
are unscaled, and the MLP uses gelu_new by default.

For SICE, `GptNeoEncoder` computes Hugging Face's `GPTNeoModel`
(transformers 4.55.2), its `last_hidden_state`, in evaluation and training
mode:

* Embeddings `wte[ids] + wpe[positions]`, with positions
  `max(cumsum(mask) - 1, 0)`: a window's real tokens take 0, 1, ... on
  either side of the padding.
* Unscaled causal attention through `attention.attend` (scale 1.0, float32
  logits): a real token attends to the real tokens up to it, a padded one to
  the padding up to it (finite, never read). A local layer's query also
  attends only to the keys at most `window_size - 1` places before it, the
  band (window_size - 1, 0) on the window's physical indices, as Hugging
  Face's `tril(bias) XOR tril(bias, -window_size)`.
* Hugging Face's sequential residuals: h = x + attn(ln_1(x)), then
  h + mlp(ln_2(h)).
* Dropout where Hugging Face has it: on the embeddings (`drop`), on the
  attention probabilities (`layers.{i}.attn.attn_dropout`, which `attend`
  applies), on the attention's output (`layers.{i}.attn.resid_dropout`) and
  on the MLP's (`layers.{i}.mlp.dropout`). The keyword `deterministic` turns
  every dropout off, the adapters' included.
* LoRA on `q_proj` and `v_proj`, called through `lora.apply`, as PEFT's
  adapters on the GPU path.

`GptNeoEncoder` is built with the frozen weights only (`nnx.Param`),
annotated for sharding by `ShardingConfig.get_default_sharding()` (`fsdp` on
one dimension of each matrix and embedding table): its dropouts have no RNG
state. `load_pretrained` builds it, loads every frozen weight strictly
(`loader.load_family_backbone`, by GPT-Neo's name table `name_table`,
`CHECKPOINT_PREFIXES` and `is_ignored`), whole or split over the mesh's
`fsdp` axis, then attaches the LoRA adapters (`LORA_TARGETS`) and the
dropout streams.

Precision (`precision.py`): the frozen weights are stored in the policy's
`frozen_param_dtype` and the encoder computes in its `compute_dtype`; the
LayerNorm statistics, the attention logits and the softmax are float32.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
import functools
import re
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

# The projections that get the LoRA adapters (the GPU path's PEFT
# `target_modules`): the query and value projections of every layer.
LORA_TARGETS = ("q_proj", "v_proj")

# The prefix of `GPTNeoModel`'s names in causal-LM checkpoints
# (`GPTNeoForCausalLM`).
CHECKPOINT_PREFIXES = ("transformer.",)

# The attention types of Hugging Face's `attention_layers`.
_ATTENTION_TYPES = ("global", "local")

# Checkpoint tensors the encoder does not use: the LM head (tied to `wte` in
# GPT-Neo; the encoder is built without one) and the attention buffers that
# the Hub's safetensors hold and Hugging Face rebuilds from the config: a
# layer's causal mask (`bias`, uint8; gpt-neo-125m's global layers have one)
# and its fill value (`masked_bias`, every layer).
_IGNORED_PREFIX = "lm_head."
_IGNORED_BUFFER = re.compile(r"h\.\d+\.attn\.attention\.(bias|masked_bias)")


@dataclasses.dataclass(frozen=True, slots=True)
class ShardingConfig:
  """Parameter partition specs for the GPT-Neo model."""

  emb_vd: P
  emb_dv: P
  column_weight: P
  row_weight: P
  norm_weight: P
  score_weight_d1: P

  @staticmethod
  def get_default_sharding(is_sampling: bool = False) -> "ShardingConfig":
    """Returns TP partition specs, adding FSDP when not sampling."""
    fsdp = None if is_sampling else "fsdp"
    # Shard embedding width so vocabulary sizes need not be divisible by TP.
    embedding_width = (fsdp, "tp") if fsdp else "tp"
    return ShardingConfig(
        emb_vd=P(None, embedding_width),
        emb_dv=P(embedding_width, None),
        column_weight=P(fsdp, "tp"),
        row_weight=P("tp", fsdp),
        norm_weight=P("tp"),
        score_weight_d1=P(fsdp, None),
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


def _attention_layers(cfg: Mapping[str, Any]) -> tuple[str, ...]:
  """Each layer's attention type, as Hugging Face's `GPTNeoConfig` sets it.

  A saved config's `attention_layers`, else `attention_types` expanded:
  `[[["global", "local"], 2]]` gives global, local, global, local.
  """
  if cfg.get("attention_layers") is not None:
    return tuple(cfg["attention_layers"])
  types = cfg.get("attention_types", [[list(_ATTENTION_TYPES), 12]])
  return tuple(
      kind for kinds, repeat in types for _ in range(repeat) for kind in kinds
  )


@dataclasses.dataclass(frozen=True)
class GptNeoConfig:
  """A Hugging Face `GPTNeoModel`'s architecture, in Hugging Face's names.

  Attributes:
    vocab_size: The vocabulary size.
    hidden_size: D, the width of the hidden states.
    num_layers: The number of layers.
    num_heads: The attention heads.
    attention_layers: Each layer's attention, "global" or "local".
    window_size: A local layer's window: a query attends to itself and the
      `window_size - 1` keys before it.
    intermediate_size: The MLP's inner width.
    activation_function: The MLP's activation (`_get_activation`).
    layer_norm_epsilon: The LayerNorms' epsilon.
    max_position_embeddings: The rows of the learned position table.
    embed_dropout: The dropout rate of the embeddings.
    attention_dropout: The dropout rate of the attention probabilities.
    resid_dropout: The dropout rate of the attention's and the MLP's outputs.
    shd_config: The frozen weights' sharding annotations.
  """

  vocab_size: int
  hidden_size: int
  num_layers: int
  num_heads: int
  attention_layers: tuple[str, ...]
  window_size: int
  intermediate_size: int
  activation_function: str = "gelu_new"
  layer_norm_epsilon: float = 1e-5
  max_position_embeddings: int = 2048
  embed_dropout: float = 0.0
  attention_dropout: float = 0.0
  resid_dropout: float = 0.0
  shd_config: ShardingConfig = ShardingConfig.get_default_sharding()

  @property
  def head_dim(self) -> int:
    return self.hidden_size // self.num_heads

  @classmethod
  def from_hf_config(cls, cfg: Mapping[str, Any]) -> GptNeoConfig:
    """Builds the config from a GPT-Neo `config.json`.

    Missing keys take Hugging Face's `GPTNeoConfig` defaults. The layers'
    attention types are `attention_layers`, which Hugging Face saves and
    reads back, else `attention_types` expanded; the MLP's width is
    `intermediate_size`, else 4 x `hidden_size`.

    Args:
      cfg: The parsed `config.json`.

    Returns:
      The matching `GptNeoConfig`.

    Raises:
      ValueError: If the config is not a GPT-Neo config, or its attention
        types are not one "global" or "local" per layer.
      NotImplementedError: Naming the field, for an `activation_function`
        that `_get_activation` does not implement.
    """
    model_type = cfg.get("model_type")
    if model_type != "gpt_neo":
      raise ValueError(
          f"Expected a GPT-Neo config, got model_type={model_type!r}."
      )
    activation = cfg.get("activation_function", "gelu_new")
    try:
      _get_activation(activation)
    except ValueError as e:
      raise NotImplementedError(
          f"GPT-Neo's activation_function={activation!r} is not supported:"
          f" {e}"
      ) from None
    num_layers = int(cfg.get("num_layers", 24))
    attention_layers = _attention_layers(cfg)
    if len(attention_layers) != num_layers:
      raise ValueError(
          f"GPT-Neo's config gives {len(attention_layers)} attention_layers"
          f" for {num_layers} layers: {attention_layers}."
      )
    unknown = sorted(set(attention_layers) - set(_ATTENTION_TYPES))
    if unknown:
      raise ValueError(
          f"GPT-Neo's attention_layers hold {', '.join(map(repr, unknown))};"
          f" each layer is one of {_ATTENTION_TYPES}."
      )
    hidden_size = int(cfg.get("hidden_size", 2048))
    intermediate_size = cfg.get("intermediate_size")
    return cls(
        vocab_size=int(cfg.get("vocab_size", 50257)),
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=int(cfg.get("num_heads", 16)),
        attention_layers=attention_layers,
        window_size=int(cfg.get("window_size", 256)),
        intermediate_size=(
            4 * hidden_size
            if intermediate_size is None
            else int(intermediate_size)
        ),
        activation_function=activation,
        layer_norm_epsilon=float(cfg.get("layer_norm_epsilon", 1e-5)),
        max_position_embeddings=int(cfg.get("max_position_embeddings", 2048)),
        embed_dropout=float(cfg.get("embed_dropout", 0.0)),
        attention_dropout=float(cfg.get("attention_dropout", 0.0)),
        resid_dropout=float(cfg.get("resid_dropout", 0.0)),
    )


def _linear(
    in_dim: int,
    out_dim: int,
    policy: precision.Policy,
    rngs: nnx.Rngs,
    *,
    sharding: P,
    use_bias: bool,
) -> nnx.Linear:
  """A linear layer, its kernel annotated `sharding`, any bias `[-1]`."""
  return nnx.Linear(
      in_dim,
      out_dim,
      use_bias=use_bias,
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


class LayerNorm(nnx.Module):
  """Standard LayerNorm (weight + bias), computed in float32."""

  def __init__(
      self,
      dim: int,
      *,
      norm_eps: float,
      dtype: jnp.dtype,
      param_dtype: jnp.dtype,
      shd_config: ShardingConfig = ShardingConfig.get_default_sharding(),
  ):
    self.w = nnx.Param(
        jnp.ones(dim, param_dtype), out_sharding=shd_config.norm_weight
    )
    self.b = nnx.Param(
        jnp.zeros(dim, param_dtype), out_sharding=shd_config.norm_weight
    )
    self.norm_eps = norm_eps
    self.dtype = dtype

  @jax.named_scope("layer_norm")
  def __call__(self, x: jax.Array) -> jax.Array:
    x = jnp.astype(x, jnp.float32)
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
    normed = (x - mean) * jax.lax.rsqrt(var + self.norm_eps)
    out = normed * jnp.astype(self.w[...], jnp.float32) + jnp.astype(
        self.b[...], jnp.float32
    )
    return jnp.astype(out, self.dtype)


def _layer_norm(config: GptNeoConfig, policy: precision.Policy) -> LayerNorm:
  """A LayerNorm over the hidden states, with the policy's dtypes."""
  return LayerNorm(
      config.hidden_size,
      norm_eps=config.layer_norm_epsilon,
      dtype=policy.compute_dtype,
      param_dtype=policy.frozen_param_dtype,
      shd_config=config.shd_config,
  )


class Attention(nnx.Module):
  """GPT-Neo multi-head attention: separate q/k/v, unscaled scores.

  `q_proj` and `v_proj` are the LoRA targets: they are called through
  `lora.apply`, so each may be replaced by a `lora.LoraAdapter`.
  """

  def __init__(
      self,
      config: GptNeoConfig,
      policy: precision.Policy,
      *,
      local_window: tuple[int, int] | None,
      rngs: nnx.Rngs,
  ):
    self.num_heads = config.num_heads
    self.head_dim = config.head_dim
    self.local_window = local_window
    hidden = config.hidden_size
    proj = config.num_heads * config.head_dim
    column = config.shd_config.column_weight
    # GPT-Neo: q/k/v projections have NO bias; out_proj HAS bias.
    self.q_proj = _linear(
        hidden, proj, policy, rngs, sharding=column, use_bias=False
    )
    self.k_proj = _linear(
        hidden, proj, policy, rngs, sharding=column, use_bias=False
    )
    self.v_proj = _linear(
        hidden, proj, policy, rngs, sharding=column, use_bias=False
    )
    self.out_proj = _linear(
        proj,
        hidden,
        policy,
        rngs,
        sharding=config.shd_config.row_weight,
        use_bias=True,
    )
    self.attn_dropout = nnx.Dropout(config.attention_dropout)
    self.resid_dropout = nnx.Dropout(config.resid_dropout)

  @jax.named_scope("attention")
  def __call__(
      self,
      x: jax.Array,
      segment_ids: jax.Array,
      *,
      deterministic: bool,
      mesh: jax.sharding.Mesh | None,
  ) -> jax.Array:
    """Applies the attention, its output projection and dropout included.

    Args:
      x: [B, T, D] the normalised layer input.
      segment_ids: int32 [B, T], 1 on the real tokens, 0 on the padding.
      deterministic: If True, the attention's, its output's and the
        adapters' dropouts are off.
      mesh: The run's device mesh for `attention.attend`, or None.

    Returns:
      [B, T, D] the output projection's output, after its dropout.
    """
    b, t, _ = x.shape
    heads = (b, t, self.num_heads, self.head_dim)
    query = lora_lib.apply(self.q_proj, x, deterministic=deterministic)
    key = self.k_proj(x)
    value = lora_lib.apply(self.v_proj, x, deterministic=deterministic)
    # GPT-Neo does NOT scale the attention scores; `attend`'s logits and
    # softmax are float32, as Hugging Face's.
    out = attention.attend(
        query.reshape(heads),
        key.reshape(heads),
        value.reshape(heads),
        segment_ids,
        scale=1.0,
        mask="causal",
        local_window=self.local_window,
        dropout=self.attn_dropout,
        deterministic=deterministic,
        mesh=mesh,
    )
    out = self.out_proj(out.reshape(b, t, self.num_heads * self.head_dim))
    return self.resid_dropout(out, deterministic=deterministic)


class MLP(nnx.Module):
  """GPT-Neo dense gelu_new MLP, with Hugging Face's dropout after c_proj."""

  def __init__(
      self,
      config: GptNeoConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    self.activation = _get_activation(config.activation_function)
    self.c_fc = _linear(
        config.hidden_size,
        config.intermediate_size,
        policy,
        rngs,
        sharding=config.shd_config.column_weight,
        use_bias=True,
    )
    self.c_proj = _linear(
        config.intermediate_size,
        config.hidden_size,
        policy,
        rngs,
        sharding=config.shd_config.row_weight,
        use_bias=True,
    )
    self.dropout = nnx.Dropout(config.resid_dropout)

  @jax.named_scope("feed_forward")
  def __call__(self, x: jax.Array, *, deterministic: bool) -> jax.Array:
    x = self.c_proj(self.activation(self.c_fc(x)))
    return self.dropout(x, deterministic=deterministic)


class DecoderLayer(nnx.Module):
  """GPT-Neo decoder layer (pre-LN, sequential residual)."""

  def __init__(
      self,
      config: GptNeoConfig,
      attention_type: str,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    self.attention_type = attention_type
    self.ln_1 = _layer_norm(config, policy)
    # A local layer's query attends to itself and the window_size - 1 keys
    # before it (splash's LocalMask keeps q - left <= kv <= q + right).
    self.attn = Attention(
        config,
        policy,
        local_window=(
            (config.window_size - 1, 0) if attention_type == "local" else None
        ),
        rngs=rngs,
    )
    self.ln_2 = _layer_norm(config, policy)
    self.mlp = MLP(config, policy, rngs=rngs)

  def __call__(
      self,
      x: jax.Array,
      segment_ids: jax.Array,
      *,
      deterministic: bool,
      mesh: jax.sharding.Mesh | None,
  ) -> jax.Array:
    """Applies the layer (Hugging Face's `GPTNeoBlock`).

    Args:
      x: [B, T, D] the layer input.
      segment_ids: int32 [B, T], 1 on the real tokens, 0 on the padding.
      deterministic: If True, every dropout is off.
      mesh: The run's device mesh for `attention.attend`, or None.

    Returns:
      [B, T, D] the layer output.
    """
    x = x + self.attn(
        self.ln_1(x), segment_ids, deterministic=deterministic, mesh=mesh
    )
    return x + self.mlp(self.ln_2(x), deterministic=deterministic)


class Embedder(nnx.Module):
  """Learned token + absolute position embeddings."""

  def __init__(
      self,
      vocab_size: int,
      embed_dim: int,
      max_position_embeddings: int,
      *,
      rngs: nnx.Rngs,
      dtype: jnp.dtype,
      param_dtype: jnp.dtype,
      shd_config: ShardingConfig = ShardingConfig.get_default_sharding(),
  ):
    self.input_embedding = nnx.Param(
        rngs.params.normal((vocab_size, embed_dim), dtype=param_dtype),
        out_sharding=shd_config.emb_vd,
    )
    self.position_embedding = nnx.Param(
        rngs.params.normal(
            (max_position_embeddings, embed_dim), dtype=param_dtype
        ),
        out_sharding=shd_config.emb_vd,
    )
    self.dtype = dtype

  @jax.named_scope("embedder_encode")
  def encode(self, tokens: jax.Array, positions: jax.Array) -> jax.Array:
    """Embeds tokens and positions into the configured compute dtype."""
    x = self.input_embedding[(tokens,)] + self.position_embedding[(positions,)]
    return jnp.astype(x, self.dtype)


# One function for every layer: JAX reuses its trace for layers whose graphs
# are equal (the same attention type and an activation that is one function,
# such as relu, unlike gelu's partial). Each call still computes with its own
# layer's weights and draws from its own layer's streams; only code that
# counts calls while tracing, such as `hf_parity.jax_dropout_calls`, then
# sees the first such layer's alone.
@functools.partial(nnx.remat, static_argnums=(3, 4))
def _remat_layer(
    layer: DecoderLayer,
    x: jax.Array,
    segment_ids: jax.Array,
    deterministic: bool,
    mesh: jax.sharding.Mesh | None,
) -> jax.Array:
  return layer(x, segment_ids, deterministic=deterministic, mesh=mesh)


class GptNeoEncoder(nnx.Module):
  """GPT-Neo decoder; returns Hugging Face's `last_hidden_state`.

  Hugging Face's `GPTNeoModel`: the final LayerNorm's output, without an LM
  head. Built with frozen weights only; `lora.attach_training_modules` adds
  the LoRA adapters and the dropout streams (as `load_pretrained` does).

  Attributes:
    config: The architecture.
    lora_config: The adapters' LoRA configuration, or None (no adapters, or
      none attached yet).
    policy: The precision policy (`precision.py`).
    remat: Whether each layer is rematerialised in the backward pass.
    mesh: The run's device mesh, which `attention.attend` runs splash
      attention on, or None for one device.
    embedder: The token and position embeddings.
    drop: The embeddings' dropout.
    layers: The decoder layers, each global or local (`attention_type`).
    final_norm: The final LayerNorm.
  """

  def __init__(
      self,
      config: GptNeoConfig,
      *,
      rngs: nnx.Rngs,
      remat: bool = False,
      policy: precision.Policy = precision.FP32,
      mesh: jax.sharding.Mesh | None = None,
  ):
    """Builds the encoder with random frozen weights and no dropout state.

    The weights are random draws, zero biases and unit LayerNorm weights;
    only tests use them, since `load_pretrained` overwrites every one.

    Args:
      config: The architecture.
      rngs: Random stream for the weights (`params`, falls back to
        `default`).
      remat: Recompute each layer's activations in the backward pass
        (`nnx.remat`). It saves memory and does not change the dropout masks,
        which every call draws anew.
      policy: The dtype the frozen weights are stored in and the one the
        encoder computes in. Default: float32 throughout, Hugging Face's
        numerics, which the tests compare against; `load_pretrained` takes the
        run's policy.
      mesh: The run's device mesh, or None.
    """
    self.config = config
    self.lora_config = None
    self.policy = policy
    self.remat = remat
    self.mesh = mesh
    self.embedder = Embedder(
        vocab_size=config.vocab_size,
        embed_dim=config.hidden_size,
        max_position_embeddings=config.max_position_embeddings,
        rngs=rngs,
        dtype=policy.compute_dtype,
        param_dtype=policy.frozen_param_dtype,
        shd_config=config.shd_config,
    )
    self.drop = nnx.Dropout(config.embed_dropout)
    self.layers = nnx.List([
        DecoderLayer(config, attention_type, policy, rngs=rngs)
        for attention_type in config.attention_layers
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

    Each window's real tokens take positions 0, 1, ... (`max(cumsum(mask) -
    1, 0)`), so left padding leaves their position embeddings unchanged; a
    local layer's band counts places in the window, padding included, as
    Hugging Face's does.

    Args:
      input_ids: [N, T] int token ids; T <= max_position_embeddings.
      attention_mask: [N, T] bool or int, 1 for real tokens, 0 for padding.
      deterministic: If True (evaluation), every dropout is off.

    Returns:
      [N, T, hidden_size] last hidden state, in the policy's compute dtype.

    Raises:
      ValueError: If T exceeds the positions the model learnt.
    """
    length = input_ids.shape[-1]
    if length > self.config.max_position_embeddings:
      raise ValueError(
          f"A window of T={length} tokens takes positions up to"
          f" {length - 1}, beyond GPT-Neo's"
          f" max_position_embeddings={self.config.max_position_embeddings}."
      )
    segment_ids = jnp.asarray(attention_mask).astype(jnp.int32)
    positions = jnp.maximum(jnp.cumsum(segment_ids, axis=-1) - 1, 0)
    x = self.drop(
        self.embedder.encode(input_ids, positions), deterministic=deterministic
    )
    for layer in self.layers:
      if self.remat:
        x = _remat_layer(layer, x, segment_ids, deterministic, self.mesh)
      else:
        x = layer(
            x, segment_ids, deterministic=deterministic, mesh=self.mesh
        )
    return self.final_norm(x)


# ----------------------------------------------------------------------------
# Checkpoint names (PyTorch `GPTNeoModel` names) and loading.
# ----------------------------------------------------------------------------


def _linear_rows(
    name: str, path: tuple[str | int, ...]
) -> dict[str, loader.Target]:
  """A biased linear layer's weight [out, in], transposed, and bias."""
  return {
      f"{name}.weight": loader.Target((*path, "kernel"), np.transpose),
      f"{name}.bias": loader.Target((*path, "bias")),
  }


def _norm_rows(
    name: str, path: tuple[str | int, ...]
) -> dict[str, loader.Target]:
  """A LayerNorm's weight (`w`) and bias (`b`)."""
  return {
      f"{name}.weight": loader.Target((*path, "w")),
      f"{name}.bias": loader.Target((*path, "b")),
  }


def name_table(config: GptNeoConfig) -> dict[str, loader.Target]:
  """GPT-Neo's checkpoint names to the frozen weights of an encoder.

  The mapping without the LM head, expanded per layer: canonical `GPTNeoModel`
  names (`loader.canonical_name` with `CHECKPOINT_PREFIXES`) to the paths of the
  weights in a `GptNeoEncoder` of `config` built without adapters. PyTorch's
  linear weights [out, in] are transposed into kernels [in, out]; q_proj, k_proj
  and v_proj have no bias.

  Args:
    config: The architecture.

  Returns:
    The table: the embeddings' and the final LayerNorm's rows, then each
    layer's.
  """
  table = {
      "wte.weight": loader.Target(("embedder", "input_embedding")),
      "wpe.weight": loader.Target(("embedder", "position_embedding")),
  }
  table |= _norm_rows("ln_f", ("final_norm",))
  for i in range(config.num_layers):
    prefix, layer = f"h.{i}", ("layers", i)
    for norm in ("ln_1", "ln_2"):
      table |= _norm_rows(f"{prefix}.{norm}", (*layer, norm))
    for name in ("q_proj", "k_proj", "v_proj"):
      table[f"{prefix}.attn.attention.{name}.weight"] = loader.Target(
          (*layer, "attn", name, "kernel"), np.transpose
      )
    table |= _linear_rows(
        f"{prefix}.attn.attention.out_proj", (*layer, "attn", "out_proj")
    )
    for name in ("c_fc", "c_proj"):
      table |= _linear_rows(f"{prefix}.mlp.{name}", (*layer, "mlp", name))
  return table


def is_ignored(name: str) -> bool:
  """Whether the encoder, without an LM head, leaves a tensor unused.

  Args:
    name: A canonical checkpoint name.

  Returns:
    True for the LM head (`lm_head.`) and for any layer's
    `attn.attention.bias` and `attn.attention.masked_bias` buffers.
  """
  return (
      name.startswith(_IGNORED_PREFIX)
      or _IGNORED_BUFFER.fullmatch(name) is not None
  )


def load_pretrained(
    model: str,
    *,
    lora: lora_lib.LoraConfig | None,
    rngs: nnx.Rngs,
    policy: precision.Policy,
    remat: bool = False,
    mesh: jax.sharding.Mesh | None = None,
    shard_weights: bool = False,
) -> GptNeoEncoder:
  """Builds a `GptNeoEncoder` with pretrained weights, then its adapters.

  `loader.load_family_backbone` with GPT-Neo's architecture and names: the
  encoder is built without adapters or dropout state, every frozen weight is
  loaded strictly, and then the LoRA adapters (on `LORA_TARGETS`) and the
  dropout streams are attached (`lora.attach_training_modules`).

  Args:
    model: A GPT-Neo checkpoint: a local directory or a Hugging Face model id
      at its default revision (`loader.resolve`), holding `config.json` and
      one of the weight files `loader.resolve` reads
      (EleutherAI/gpt-neo-125m: `model.safetensors`, float32, read without
      torch).
    lora: LoRA configuration, or None for no adapters.
    rngs: Random streams for the LoRA A initialisation (`params`) and the
      dropout masks (`dropout`); both fall back to `default`. The random
      frozen weights of the build, which the load overwrites, come from a
      stream of their own.
    policy: The run's precision policy (`precision.policy_for`): the frozen
      weights are stored in its `frozen_param_dtype` and the encoder
      computes in its `compute_dtype`.
    remat: See `GptNeoEncoder`.
    mesh: The run's device mesh, which the encoder attends on, or None for
      one device.
    shard_weights: Load each frozen weight onto `mesh` split by its sharding
      annotation (the `fsdp` axis), and the adapters and the dropout
      streams replicated, instead of whole on the default device.

  Returns:
    The encoder; frozen weights are `nnx.Param`, adapters `nnx.LoRAParam`.

  Raises:
    ValueError: If `shard_weights` is set without a mesh, for a config
      `GptNeoConfig.from_hf_config` refuses, or on a checkpoint whose
      tensors do not map onto the encoder (`loader.load_strict`).
    NotImplementedError: For an activation `GptNeoConfig.from_hf_config`
      does not implement.
  """
  if shard_weights and mesh is None:
    raise ValueError(
        "shard_weights splits the frozen weights over a mesh's fsdp axis:"
        " it needs a mesh."
    )
  return loader.load_family_backbone(
      sys.modules[__name__],
      model,
      config_from_hf=GptNeoConfig.from_hf_config,
      build=lambda config, weight_rngs: GptNeoEncoder(
          config, rngs=weight_rngs, remat=remat, policy=policy, mesh=mesh
      ),
      lora_targets=LORA_TARGETS,
      lora=lora,
      rngs=rngs,
      policy=policy,
      mesh=mesh if shard_weights else None,
  )
