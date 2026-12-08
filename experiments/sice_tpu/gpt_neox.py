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
# Modified for SICE: encoder only (no KV cache, sampler, logits or LM head); Hugging Face dropout sites with a deterministic switch; SICE's nnx.remat layer loop; attention through sice_tpu.attention; LoRA through sice_tpu.lora; strict loading by a name table.

"""GPT-NeoX / Pythia decoder-only language model.

Blocks use LayerNorm, fused biased query/key/value projections, partial rotary
embeddings, and a dense GELU MLP. Pythia uses parallel attention and MLP
residuals.

For SICE, `GptNeoXEncoder` computes Hugging Face's `GPTNeoXModel`
(transformers 4.55.2), its `last_hidden_state`, in evaluation and training
mode:

* Positions `max(cumsum(mask) - 1, 0)`: a window's real tokens take 0, 1, ...
  on either side of the padding. Rotate-half RoPE with base `rope_theta` on
  the first `rotary_ndims` dimensions of each query and key head.
* Causal attention through `attention.attend`, scaled by head_dim ** -0.5: a
  real token attends to the real tokens up to it, a padded one to the
  padding up to it (finite, never read).
* Hugging Face's residuals: parallel, x + attn(ln1(x)) + mlp(ln2(x)), or
  sequential (`use_parallel_residual`).
* Dropout where Hugging Face has it: on the embeddings (`emb_dropout`), on
  the attention probabilities (`layers.{i}.attn.attention_dropout`, which
  `attend` applies) and on the outputs of the attention and of the MLP
  (`layers.{i}.post_attention_dropout`, `layers.{i}.post_mlp_dropout`). The
  keyword `deterministic` turns every dropout off, the adapters' included.
* LoRA on the whole fused `query_key_value` projection, called through
  `lora.apply`: as PEFT's adapter on the GPU path, it updates the keys too.

`GptNeoXEncoder` is built with the frozen weights only (`nnx.Param`),
annotated for sharding by `ShardingConfig.get_default_sharding()` (`fsdp` on
one dimension of each matrix): its dropouts have no RNG state.
`load_pretrained` builds it, loads every frozen weight strictly
(`loader.load_family_backbone`, by GPT-NeoX's name table `name_table`,
`CHECKPOINT_PREFIXES` and `is_ignored`), whole or split over the mesh's
`fsdp` axis, then attaches the LoRA adapters (`LORA_TARGETS`) and the
dropout streams.

Precision (`precision.py`): the frozen weights are stored in the policy's
`frozen_param_dtype` and the encoder computes in its `compute_dtype`; the
LayerNorm statistics, the RoPE angles and the attention softmax are float32.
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

# The projection that gets the LoRA adapters (the GPU path's PEFT
# `target_modules`): the fused query-key-value projection of every layer.
LORA_TARGETS = ("query_key_value",)

# The prefix of `GPTNeoXModel`'s names in causal-LM checkpoints
# (`GPTNeoXForCausalLM`).
CHECKPOINT_PREFIXES = ("gpt_neox.",)

# Checkpoint tensors the encoder does not use: the LM head (it is built
# without one) and the buffers of older checkpoints such as Pythia's, which
# Hugging Face ignores or recomputes: each layer's causal mask, its fill
# value and RoPE's inverse frequencies.
_IGNORED_PREFIX = "embed_out."
_IGNORED_BUFFER = re.compile(
    r"layers\.\d+\.attention\.(bias|masked_bias|rotary_emb\.inv_freq)"
)


@dataclasses.dataclass(frozen=True, slots=True)
class ShardingConfig:
  """Parameter partition specs for the GPT-NeoX model."""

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


@dataclasses.dataclass(frozen=True)
class GptNeoXConfig:
  """A Hugging Face `GPTNeoXModel`'s architecture.

  Hugging Face's names, but for `num_layers` (`num_hidden_layers`),
  `num_heads` (`num_attention_heads`) and `rope_theta` (`rotary_emb_base`).

  Attributes:
    vocab_size: The vocabulary size.
    hidden_size: D, the width of the hidden states.
    num_layers: The number of layers.
    num_heads: The attention heads (as many key-value heads).
    intermediate_size: The MLP's inner width.
    rotary_pct: The fraction of each head's dimensions that RoPE rotates.
    rope_theta: RoPE's base.
    use_parallel_residual: Whether the attention and the MLP both read the
      layer input (Pythia), else the MLP reads the attention's residual sum.
    layer_norm_eps: The LayerNorms' epsilon.
    max_position_embeddings: The longest input the model was trained for;
      RoPE needs no position table.
    hidden_act: The MLP's activation (`_get_activation`).
    attention_dropout: The dropout rate of the attention probabilities.
    hidden_dropout: The dropout rate of the embeddings and of the attention's
      and the MLP's outputs.
    shd_config: The frozen weights' sharding annotations.
  """

  vocab_size: int
  hidden_size: int
  num_layers: int
  num_heads: int
  intermediate_size: int
  rotary_pct: float = 0.25
  rope_theta: float = 10000.0
  use_parallel_residual: bool = True
  layer_norm_eps: float = 1e-5
  max_position_embeddings: int = 2048
  hidden_act: str = "gelu"
  attention_dropout: float = 0.0
  hidden_dropout: float = 0.0
  shd_config: ShardingConfig = ShardingConfig.get_default_sharding()

  @property
  def head_dim(self) -> int:
    return self.hidden_size // self.num_heads

  @property
  def rotary_ndims(self) -> int:
    """Number of head dimensions to which rotary embeddings apply."""
    return int(self.head_dim * self.rotary_pct)

  @classmethod
  def from_hf_config(cls, cfg: Mapping[str, Any]) -> GptNeoXConfig:
    """Builds the config from a GPT-NeoX `config.json`.

    Missing keys take Hugging Face's `GPTNeoXConfig` defaults. RoPE's base is
    `rotary_emb_base`, as Hugging Face reads it: it sets its `rope_theta`
    from that key and ignores a `rope_theta` key.

    Args:
      cfg: The parsed `config.json`.

    Returns:
      The matching `GptNeoXConfig`.

    Raises:
      ValueError: If the config is not a GPT-NeoX config.
      NotImplementedError: Naming the field, for projections without biases
        (`attention_bias` False), any `rope_scaling`, or a `hidden_act` that
        `_get_activation` does not implement.
    """
    model_type = cfg.get("model_type")
    if model_type != "gpt_neox":
      raise ValueError(
          f"Expected a GPT-NeoX config, got model_type={model_type!r}."
      )
    if not cfg.get("attention_bias", True):
      raise NotImplementedError(
          "GPT-NeoX's attention_bias=False is not supported (only biased"
          " query_key_value and dense projections)."
      )
    if cfg.get("rope_scaling") is not None:
      raise NotImplementedError(
          f"GPT-NeoX's rope_scaling={cfg['rope_scaling']!r} is not supported"
          " (only None)."
      )
    hidden_act = cfg.get("hidden_act", "gelu")
    try:
      _get_activation(hidden_act)
    except ValueError as e:
      raise NotImplementedError(
          f"GPT-NeoX's hidden_act={hidden_act!r} is not supported: {e}"
      ) from None
    return cls(
        vocab_size=int(cfg.get("vocab_size", 50432)),
        hidden_size=int(cfg.get("hidden_size", 6144)),
        num_layers=int(cfg.get("num_hidden_layers", 44)),
        num_heads=int(cfg.get("num_attention_heads", 64)),
        intermediate_size=int(cfg.get("intermediate_size", 24576)),
        rotary_pct=float(cfg.get("rotary_pct", 0.25)),
        rope_theta=float(cfg.get("rotary_emb_base", 10000)),
        use_parallel_residual=bool(cfg.get("use_parallel_residual", True)),
        layer_norm_eps=float(cfg.get("layer_norm_eps", 1e-5)),
        max_position_embeddings=int(cfg.get("max_position_embeddings", 2048)),
        hidden_act=hidden_act,
        attention_dropout=float(cfg.get("attention_dropout", 0.0)),
        hidden_dropout=float(cfg.get("hidden_dropout", 0.0)),
    )


def _generate_pos_embeddings(
    positions: jax.Array, features: int, rope_theta: float
) -> tuple[jax.Array, jax.Array]:
  """Sin/Cos for rotary embeddings over ``features`` dims (half returned).

  ``features`` is ``rotary_ndims`` for GPT-NeoX partial rotary. Frequencies
  use float32 and highest-precision multiplication before sin/cos.
  """
  fraction = jnp.arange(0, features, 2, dtype=jnp.float32) / features
  timescale = rope_theta**fraction
  rotational_frequency = 1.0 / timescale
  sinusoid_inp = jnp.einsum(
      "BT,k->BTk",
      positions,
      rotational_frequency,
      precision=jax.lax.Precision.HIGHEST,
  )
  return jnp.sin(sinusoid_inp), jnp.cos(sinusoid_inp)


def apply_rotary_embedding(
    x: jax.Array, sin: jax.Array, cos: jax.Array
) -> jax.Array:
  """rotate_half RoPE (GPT-NeoX/Llama convention).

  x: [B,T,H,D], sin/cos: [B,T,D/2].
  """
  assert x.ndim == 4 and sin.ndim == 3 and cos.ndim == 3
  x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
  sin, cos = sin[:, :, None, :], cos[:, :, None, :]
  return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _linear(
    in_dim: int,
    out_dim: int,
    policy: precision.Policy,
    rngs: nnx.Rngs,
    *,
    sharding: P,
) -> nnx.Linear:
  """A biased linear layer, its kernel annotated `sharding`, its bias `[-1]`."""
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


def _layer_norm(config: GptNeoXConfig, policy: precision.Policy) -> LayerNorm:
  """A LayerNorm over the hidden states, with the policy's dtypes."""
  return LayerNorm(
      config.hidden_size,
      norm_eps=config.layer_norm_eps,
      dtype=policy.compute_dtype,
      param_dtype=policy.frozen_param_dtype,
      shd_config=config.shd_config,
  )


class Attention(nnx.Module):
  """GPT-NeoX multi-head attention with fused QKV and partial rotary.

  `query_key_value` is the LoRA target: it is called through `lora.apply`,
  so it may be replaced by a `lora.LoraAdapter`, whose update spans the
  queries, the keys and the values.
  """

  def __init__(
      self,
      config: GptNeoXConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    self.num_heads = config.num_heads
    self.head_dim = config.head_dim
    self.rotary_ndims = config.rotary_ndims
    self.scale = config.head_dim**-0.5
    hidden = config.hidden_size
    self.query_key_value = _linear(
        hidden,
        3 * config.num_heads * config.head_dim,
        policy,
        rngs,
        sharding=config.shd_config.column_weight,
    )
    self.dense = _linear(
        config.num_heads * config.head_dim,
        hidden,
        policy,
        rngs,
        sharding=config.shd_config.row_weight,
    )
    self.attention_dropout = nnx.Dropout(config.attention_dropout)

  def _rope(self, x: jax.Array, sin: jax.Array, cos: jax.Array) -> jax.Array:
    x_rot, x_pass = x[..., : self.rotary_ndims], x[..., self.rotary_ndims :]
    x_rot = apply_rotary_embedding(x_rot, sin, cos)
    return jnp.concatenate([x_rot, x_pass], axis=-1)

  @jax.named_scope("attention")
  def __call__(
      self,
      x: jax.Array,
      segment_ids: jax.Array,
      sin: jax.Array,
      cos: jax.Array,
      *,
      deterministic: bool,
      mesh: jax.sharding.Mesh | None,
  ) -> jax.Array:
    """Applies the attention, its output projection included.

    Args:
      x: [B, T, D] the normalised layer input.
      segment_ids: int32 [B, T], 1 on the real tokens, 0 on the padding.
      sin: [B, T, rotary_ndims / 2] RoPE's sines.
      cos: [B, T, rotary_ndims / 2] RoPE's cosines.
      deterministic: If True, the attention's and the adapter's dropouts are
        off.
      mesh: The run's device mesh for `attention.attend`, or None.

    Returns:
      [B, T, D] the output projection's output.
    """
    b, t, _ = x.shape
    qkv = lora_lib.apply(self.query_key_value, x, deterministic=deterministic)
    # Hugging Face's layout: [q, k, v] per head.
    qkv = qkv.reshape(b, t, self.num_heads, 3 * self.head_dim)
    query, key, value = jnp.split(qkv, 3, axis=-1)  # each [B,T,N,head_dim]

    query = self._rope(query, sin, cos)
    key = self._rope(key, sin, cos)

    out = attention.attend(
        query,
        key,
        value,
        segment_ids,
        mask="causal",
        scale=self.scale,
        dropout=self.attention_dropout,
        deterministic=deterministic,
        mesh=mesh,
    )
    out = out.reshape(b, t, self.num_heads * self.head_dim)
    return self.dense(out)


class MLP(nnx.Module):
  """GPT-NeoX dense GELU MLP."""

  def __init__(
      self,
      config: GptNeoXConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    self.activation = _get_activation(config.hidden_act)
    self.dense_h_to_4h = _linear(
        config.hidden_size,
        config.intermediate_size,
        policy,
        rngs,
        sharding=config.shd_config.column_weight,
    )
    self.dense_4h_to_h = _linear(
        config.intermediate_size,
        config.hidden_size,
        policy,
        rngs,
        sharding=config.shd_config.row_weight,
    )

  @jax.named_scope("feed_forward")
  def __call__(self, x: jax.Array) -> jax.Array:
    return self.dense_4h_to_h(self.activation(self.dense_h_to_4h(x)))


class DecoderLayer(nnx.Module):
  """GPT-NeoX decoder layer with parallel (or sequential) residual."""

  def __init__(
      self,
      config: GptNeoXConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    self.use_parallel_residual = config.use_parallel_residual
    self.input_layernorm = _layer_norm(config, policy)
    self.post_attention_layernorm = _layer_norm(config, policy)
    self.attn = Attention(config, policy, rngs=rngs)
    self.mlp = MLP(config, policy, rngs=rngs)
    self.post_attention_dropout = nnx.Dropout(config.hidden_dropout)
    self.post_mlp_dropout = nnx.Dropout(config.hidden_dropout)

  def __call__(
      self,
      x: jax.Array,
      segment_ids: jax.Array,
      sin: jax.Array,
      cos: jax.Array,
      *,
      deterministic: bool,
      mesh: jax.sharding.Mesh | None,
  ) -> jax.Array:
    """Applies the layer (Hugging Face's `GPTNeoXLayer`).

    Args:
      x: [B, T, D] the layer input.
      segment_ids: int32 [B, T], 1 on the real tokens, 0 on the padding.
      sin: [B, T, rotary_ndims / 2] RoPE's sines.
      cos: [B, T, rotary_ndims / 2] RoPE's cosines.
      deterministic: If True, every dropout is off.
      mesh: The run's device mesh for `attention.attend`, or None.

    Returns:
      [B, T, D] the layer output.
    """
    attn_out = self.attn(
        self.input_layernorm(x),
        segment_ids,
        sin,
        cos,
        deterministic=deterministic,
        mesh=mesh,
    )
    attn_out = self.post_attention_dropout(
        attn_out, deterministic=deterministic
    )
    if self.use_parallel_residual:
      # Pythia: attention and MLP both read the layer input.
      mlp_out = self.mlp(self.post_attention_layernorm(x))
      mlp_out = self.post_mlp_dropout(mlp_out, deterministic=deterministic)
      return mlp_out + attn_out + x
    attn_out = attn_out + x
    mlp_out = self.mlp(self.post_attention_layernorm(attn_out))
    mlp_out = self.post_mlp_dropout(mlp_out, deterministic=deterministic)
    return mlp_out + attn_out


class Embedder(nnx.Module):
  """Token embedder (no scaling, unlike Gemma)."""

  def __init__(
      self,
      vocab_size: int,
      embed_dim: int,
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
    self.dtype = dtype

  @jax.named_scope("embedder_encode")
  def encode(self, x: jax.Array) -> jax.Array:
    """Embeds token IDs into the configured compute dtype."""
    return jnp.astype(self.input_embedding[(x,)], self.dtype)


# One function for every layer: JAX reuses its trace for layers whose graphs
# are equal (an activation that is one function, such as relu, unlike gelu's
# partial). Each call still computes with its own layer's weights and draws
# from its own layer's streams; only code that counts calls while tracing,
# such as `hf_parity.jax_dropout_calls`, then sees the first layer's alone.
@functools.partial(nnx.remat, static_argnums=(5, 6))
def _remat_layer(
    layer: DecoderLayer,
    x: jax.Array,
    segment_ids: jax.Array,
    sin: jax.Array,
    cos: jax.Array,
    deterministic: bool,
    mesh: jax.sharding.Mesh | None,
) -> jax.Array:
  return layer(
      x, segment_ids, sin, cos, deterministic=deterministic, mesh=mesh
  )


class GptNeoXEncoder(nnx.Module):
  """GPT-NeoX / Pythia decoder; returns Hugging Face's `last_hidden_state`.

  Hugging Face's `GPTNeoXModel`: the final LayerNorm's output, without an LM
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
    embedder: The token embeddings.
    emb_dropout: The embeddings' dropout.
    layers: The decoder layers.
    final_norm: The final LayerNorm.
  """

  def __init__(
      self,
      config: GptNeoXConfig,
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
        rngs=rngs,
        dtype=policy.compute_dtype,
        param_dtype=policy.frozen_param_dtype,
        shd_config=config.shd_config,
    )
    self.emb_dropout = nnx.Dropout(config.hidden_dropout)
    self.layers = nnx.List([
        DecoderLayer(config, policy, rngs=rngs)
        for _ in range(config.num_layers)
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
    1, 0)`), so left padding leaves their states unchanged.

    Args:
      input_ids: [N, T] int token ids.
      attention_mask: [N, T] bool or int, 1 for real tokens, 0 for padding.
      deterministic: If True (evaluation), every dropout is off.

    Returns:
      [N, T, hidden_size] last hidden state, in the policy's compute dtype.
    """
    segment_ids = jnp.asarray(attention_mask).astype(jnp.int32)
    positions = jnp.maximum(jnp.cumsum(segment_ids, axis=-1) - 1, 0)
    x = self.emb_dropout(
        self.embedder.encode(input_ids), deterministic=deterministic
    )
    sin, cos = _generate_pos_embeddings(
        positions, self.config.rotary_ndims, self.config.rope_theta
    )
    sin, cos = sin.astype(x.dtype), cos.astype(x.dtype)
    for layer in self.layers:
      if self.remat:
        x = _remat_layer(
            layer, x, segment_ids, sin, cos, deterministic, self.mesh
        )
      else:
        x = layer(
            x,
            segment_ids,
            sin,
            cos,
            deterministic=deterministic,
            mesh=self.mesh,
        )
    return self.final_norm(x)


# ----------------------------------------------------------------------------
# Checkpoint names (PyTorch `GPTNeoXModel` names) and loading.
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
  """A LayerNorm's weight (`w`) and bias (`b`)."""
  return {
      f"{name}.weight": loader.Target((*path, "w")),
      f"{name}.bias": loader.Target((*path, "b")),
  }


def name_table(config: GptNeoXConfig) -> dict[str, loader.Target]:
  """GPT-NeoX's checkpoint names to the frozen weights of an encoder.

  The mapping without the LM head (`embed_out`), expanded per layer: canonical
  `GPTNeoXModel` names (`loader.canonical_name` with `CHECKPOINT_PREFIXES`) to
  the paths of the weights in a `GptNeoXEncoder` of `config` built without
  adapters. PyTorch's linear weights [out, in] are transposed into kernels
  [in, out]; the fused query_key_value stays fused, split per head in the
  forward as Hugging Face's `view(..., num_heads, 3 * head_dim)`.

  Args:
    config: The architecture.

  Returns:
    The table: the embeddings' and the final LayerNorm's rows, then each
    layer's.
  """
  table = {"embed_in.weight": loader.Target(("embedder", "input_embedding"))}
  table |= _norm_rows("final_layer_norm", ("final_norm",))
  for i in range(config.num_layers):
    prefix, layer = f"layers.{i}", ("layers", i)
    for norm in ("input_layernorm", "post_attention_layernorm"):
      table |= _norm_rows(f"{prefix}.{norm}", (*layer, norm))
    for name in ("query_key_value", "dense"):
      table |= _linear_rows(
          f"{prefix}.attention.{name}", (*layer, "attn", name)
      )
    for name in ("dense_h_to_4h", "dense_4h_to_h"):
      table |= _linear_rows(f"{prefix}.mlp.{name}", (*layer, "mlp", name))
  return table


def is_ignored(name: str) -> bool:
  """Whether the encoder, without an LM head, leaves a tensor unused.

  Args:
    name: A canonical checkpoint name.

  Returns:
    True for the LM head (`embed_out.`) and for each layer's
    `attention.bias`, `attention.masked_bias` and
    `attention.rotary_emb.inv_freq` buffers.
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
) -> GptNeoXEncoder:
  """Builds a `GptNeoXEncoder` with pretrained weights, then its adapters.

  `loader.load_family_backbone` with GPT-NeoX's architecture and names: the
  encoder is built without adapters or dropout state, every frozen weight is
  loaded strictly, and then the LoRA adapters (on `LORA_TARGETS`) and the
  dropout streams are attached (`lora.attach_training_modules`).

  Args:
    model: A GPT-NeoX checkpoint: a local directory or a Hugging Face model id
      at its default revision (`loader.resolve`), holding `config.json` and
      one of the weight files `loader.resolve` reads
      (EleutherAI/pythia-14m: `model.safetensors`, float16, read without
      torch).
    lora: LoRA configuration, or None for no adapters.
    rngs: Random streams for the LoRA A initialisation (`params`) and the
      dropout masks (`dropout`); both fall back to `default`. The random
      frozen weights of the build, which the load overwrites, come from a
      stream of their own.
    policy: The run's precision policy (`precision.policy_for`): the frozen
      weights are stored in its `frozen_param_dtype` and the encoder
      computes in its `compute_dtype`.
    remat: See `GptNeoXEncoder`.
    mesh: The run's device mesh, which the encoder attends on, or None for
      one device.
    shard_weights: Load each frozen weight onto `mesh` split by its sharding
      annotation (the `fsdp` axis), and the adapters and the dropout
      streams replicated, instead of whole on the default device.

  Returns:
    The encoder; frozen weights are `nnx.Param`, adapters `nnx.LoRAParam`.

  Raises:
    ValueError: If `shard_weights` is set without a mesh, or on a checkpoint
      whose tensors do not map onto the encoder (`loader.load_strict`).
    NotImplementedError: For a configuration `GptNeoXConfig.from_hf_config`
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
      config_from_hf=GptNeoXConfig.from_hf_config,
      build=lambda config, weight_rngs: GptNeoXEncoder(
          config, rngs=weight_rngs, remat=remat, policy=policy, mesh=mesh
      ),
      lora_targets=LORA_TARGETS,
      lora=lora,
      rngs=rngs,
      policy=policy,
      mesh=mesh if shard_weights else None,
  )
