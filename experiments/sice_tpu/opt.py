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
# Modified for SICE: encoder only (no KV cache, sampler, logits or LM head); Hugging Face dropout sites with a deterministic switch; SICE's nnx.remat layer loop; attention through sice_tpu.attention; LoRA through sice_tpu.lora; strict loading by a name table; the output through project_out, as Hugging Face's last_hidden_state.

"""OPT (Open Pre-trained Transformer) decoder-only language model.

Learned position embeddings have an offset of two. Optional input and output
projections connect word_embed_proj_dim to hidden_size. Blocks use scaled,
biased attention and a configurable activation (ReLU by default).

do_layer_norm_before selects the residual layout and decoder-level final norm;
OPT-350M uses post-LayerNorm blocks.

For SICE, `OptEncoder` computes Hugging Face's `OPTModel` (transformers
4.55.2), its `last_hidden_state`, in evaluation and training mode:

* Token embeddings, through `project_in` where they are narrower than the
  model (OPT-350m: 512 and 1024), plus the learned positions
  `embed_positions[cumsum(mask) - 1 + 2]`: a window's real tokens take 0, 1,
  ... on either side of the padding, as Hugging Face's `cumsum(mask) * mask -
  1` gives them.
* Causal attention through `attention.attend`, scaled by head_dim ** -0.5: a
  real token attends to the real tokens up to it, a padded one to the
  padding up to it (finite, never read).
* Hugging Face's two layouts (`do_layer_norm_before`): pre-LN (OPT-125m and
  the larger ones), x + attn(ln(x)) and x + mlp(ln(x)) with a final
  LayerNorm, and post-LN (OPT-350m), ln(x + attn(x)) and ln(x + mlp(x)).
* The output through `project_out` where the embeddings are narrower than
  the model, so that it is as wide as Hugging Face's `last_hidden_state`
  (512 for OPT-350m), the width the GPU path sizes the fusion by.
* Dropout where Hugging Face has it: on the attention probabilities
  (`layers.{i}.attn.attention_dropout`, which `attend` applies), after the
  self-attention (`layers.{i}.self_attn_dropout`) and after `fc2`
  (`layers.{i}.fc2_dropout`); none on the embeddings and no LayerDrop. The
  keyword `deterministic` turns every dropout off, the adapters' included.
* LoRA on `q_proj` and `v_proj`, called through `lora.apply`.

`OptEncoder` is built with the frozen weights only (`nnx.Param`), annotated
for sharding by `ShardingConfig.get_default_sharding()` (`fsdp` on one
dimension of each matrix): its dropouts have no RNG state. `load_pretrained`
builds it, loads every frozen weight strictly (`loader.load_family_backbone`,
by OPT's name table `name_table`, `CHECKPOINT_PREFIXES` and `is_ignored`),
whole or split over the mesh's `fsdp` axis, then attaches the LoRA adapters
(`LORA_TARGETS`) and the dropout streams.

Precision (`precision.py`): the frozen weights are stored in the policy's
`frozen_param_dtype` and the encoder computes in its `compute_dtype`; the
LayerNorm statistics and the attention softmax are float32.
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

# OPT positional embeddings are shifted by 2 (fairseq padding_idx convention).
_OPT_POS_OFFSET = 2

# The LayerNorms' epsilon: OPT's configuration has none, and Hugging Face
# builds them with `torch.nn.LayerNorm`'s default.
_NORM_EPS = 1e-5

# The projections that get the LoRA adapters (the GPU path's PEFT
# `target_modules`): each layer's query and value projections.
LORA_TARGETS = ("q_proj", "v_proj")

# The prefixes of `OPTModel`'s decoder names: causal-LM checkpoints
# (`OPTForCausalLM`) put `model.decoder.` before them, the original
# facebook/opt ones `decoder.`.
CHECKPOINT_PREFIXES = ("model.decoder.", "decoder.")

# Checkpoint tensors the encoder does not use: the LM head (it is built
# without one).
_IGNORED_PREFIX = "lm_head."


@dataclasses.dataclass(frozen=True, slots=True)
class ShardingConfig:
  """Parameter partition specs for the OPT model."""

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
class OptConfig:
  """A Hugging Face `OPTModel`'s architecture.

  Hugging Face's names, but for `hidden_size` (its `word_embed_proj_dim`, the
  width SICE reads), `embed_dim` (its `hidden_size`), `num_layers`
  (`num_hidden_layers`) and `num_heads` (`num_attention_heads`).

  Attributes:
    vocab_size: The vocabulary size.
    hidden_size: The width of the token embeddings and of the output,
      `word_embed_proj_dim` (Hugging Face's `hidden_size` when unset).
    embed_dim: D, the model's width: the positions, the layers and the final
      LayerNorm (Hugging Face's `hidden_size`).
    ffn_dim: The MLP's inner width.
    num_layers: The number of layers.
    num_heads: The attention heads.
    max_position_embeddings: The positions the model learnt; the table has
      two rows more (`_OPT_POS_OFFSET`).
    do_layer_norm_before: Pre-LN layers with a final LayerNorm (OPT-125m),
      else post-LN layers without one (OPT-350m).
    activation_function: The MLP's activation (`_get_activation`).
    dropout: The dropout rate after the self-attention and after `fc2`.
    attention_dropout: The dropout rate of the attention probabilities.
    shd_config: The frozen weights' sharding annotations.
  """

  vocab_size: int
  hidden_size: int
  embed_dim: int
  ffn_dim: int
  num_layers: int
  num_heads: int
  max_position_embeddings: int = 2048
  do_layer_norm_before: bool = True
  activation_function: str = "relu"
  dropout: float = 0.1
  attention_dropout: float = 0.0
  shd_config: ShardingConfig = ShardingConfig.get_default_sharding()

  @property
  def head_dim(self) -> int:
    return self.embed_dim // self.num_heads

  @property
  def has_projection(self) -> bool:
    """Whether the embeddings and the output are projected to and from D."""
    return self.hidden_size != self.embed_dim

  @classmethod
  def from_hf_config(cls, cfg: Mapping[str, Any]) -> OptConfig:
    """Builds the config from an OPT `config.json`.

    Missing keys take Hugging Face's `OPTConfig` defaults.

    Args:
      cfg: The parsed `config.json`.

    Returns:
      The matching `OptConfig`.

    Raises:
      ValueError: If the config is not an OPT config.
      NotImplementedError: Naming the field, for projections without biases
        (`enable_bias` False), LayerNorms without weights
        (`layer_norm_elementwise_affine` False), the legacy
        `_remove_final_layer_norm`, LayerDrop (`layerdrop` above 0), or an
        `activation_function` that `_get_activation` does not implement.
    """
    model_type = cfg.get("model_type")
    if model_type != "opt":
      raise ValueError(
          f"Expected an OPT config, got model_type={model_type!r}."
      )
    for field in ("enable_bias", "layer_norm_elementwise_affine"):
      if not cfg.get(field, True):
        raise NotImplementedError(
            f"OPT's {field}=False is not supported (only biased projections"
            " and LayerNorms with weights and biases)."
        )
    if cfg.get("_remove_final_layer_norm", False):
      raise NotImplementedError(
          "OPT's _remove_final_layer_norm=True, the flag of checkpoints"
          " fine-tuned before transformers 4.20.1, is not supported."
      )
    layerdrop = float(cfg.get("layerdrop", 0.0))
    if layerdrop > 0:
      raise NotImplementedError(
          f"OPT's layerdrop={layerdrop} is not supported (only 0: every"
          " layer runs in training)."
      )
    activation = cfg.get("activation_function", "relu")
    try:
      _get_activation(activation)
    except ValueError as e:
      raise NotImplementedError(
          f"OPT's activation_function={activation!r} is not supported: {e}"
      ) from None
    embed_dim = int(cfg.get("hidden_size", 768))
    projection = cfg.get("word_embed_proj_dim")
    return cls(
        vocab_size=int(cfg.get("vocab_size", 50272)),
        hidden_size=embed_dim if projection is None else int(projection),
        embed_dim=embed_dim,
        ffn_dim=int(cfg.get("ffn_dim", 3072)),
        num_layers=int(cfg.get("num_hidden_layers", 12)),
        num_heads=int(cfg.get("num_attention_heads", 12)),
        max_position_embeddings=int(cfg.get("max_position_embeddings", 2048)),
        do_layer_norm_before=bool(cfg.get("do_layer_norm_before", True)),
        activation_function=activation,
        dropout=float(cfg.get("dropout", 0.1)),
        attention_dropout=float(cfg.get("attention_dropout", 0.0)),
    )


def _linear(
    in_dim: int,
    out_dim: int,
    policy: precision.Policy,
    rngs: nnx.Rngs,
    *,
    sharding: P,
    use_bias: bool = True,
) -> nnx.Linear:
  """A linear layer, its kernel annotated `sharding`, a bias `sharding[-1]`."""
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


def _layer_norm(config: OptConfig, policy: precision.Policy) -> LayerNorm:
  """A LayerNorm over the model's width, with the policy's dtypes."""
  return LayerNorm(
      config.embed_dim,
      norm_eps=_NORM_EPS,
      dtype=policy.compute_dtype,
      param_dtype=policy.frozen_param_dtype,
      shd_config=config.shd_config,
  )


class Attention(nnx.Module):
  """OPT multi-head attention: separate biased q/k/v, scaled scores.

  `q_proj` and `v_proj` are the LoRA targets: they are called through
  `lora.apply`, so either may be replaced by a `lora.LoraAdapter`.
  """

  def __init__(
      self,
      config: OptConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    self.num_heads = config.num_heads
    self.head_dim = config.head_dim
    self.scale = config.head_dim**-0.5
    hidden = config.embed_dim
    proj = config.num_heads * config.head_dim
    column, row = config.shd_config.column_weight, config.shd_config.row_weight
    self.q_proj = _linear(hidden, proj, policy, rngs, sharding=column)
    self.k_proj = _linear(hidden, proj, policy, rngs, sharding=column)
    self.v_proj = _linear(hidden, proj, policy, rngs, sharding=column)
    self.out_proj = _linear(proj, hidden, policy, rngs, sharding=row)
    self.attention_dropout = nnx.Dropout(config.attention_dropout)

  @jax.named_scope("attention")
  def __call__(
      self,
      x: jax.Array,
      segment_ids: jax.Array,
      *,
      deterministic: bool,
      mesh: jax.sharding.Mesh | None,
  ) -> jax.Array:
    """Applies the attention, its output projection included.

    Args:
      x: [B, T, D] the attention's input.
      segment_ids: int32 [B, T], 1 on the real tokens, 0 on the padding.
      deterministic: If True, the attention's and the adapters' dropouts are
        off.
      mesh: The run's device mesh for `attention.attend`, or None.

    Returns:
      [B, T, D] the output projection's output.
    """
    b, t, _ = x.shape
    shape = (b, t, self.num_heads, self.head_dim)
    query = lora_lib.apply(self.q_proj, x, deterministic=deterministic)
    key = self.k_proj(x)
    value = lora_lib.apply(self.v_proj, x, deterministic=deterministic)
    out = attention.attend(
        query.reshape(shape),
        key.reshape(shape),
        value.reshape(shape),
        segment_ids,
        mask="causal",
        scale=self.scale,
        dropout=self.attention_dropout,
        deterministic=deterministic,
        mesh=mesh,
    )
    return self.out_proj(out.reshape(b, t, self.num_heads * self.head_dim))


class MLP(nnx.Module):
  """OPT dense MLP (fc1 -> act -> fc2)."""

  def __init__(
      self,
      config: OptConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    self.activation = _get_activation(config.activation_function)
    self.fc1 = _linear(
        config.embed_dim,
        config.ffn_dim,
        policy,
        rngs,
        sharding=config.shd_config.column_weight,
    )
    self.fc2 = _linear(
        config.ffn_dim,
        config.embed_dim,
        policy,
        rngs,
        sharding=config.shd_config.row_weight,
    )

  @jax.named_scope("feed_forward")
  def __call__(self, x: jax.Array) -> jax.Array:
    return self.fc2(self.activation(self.fc1(x)))


class DecoderLayer(nnx.Module):
  """OPT decoder layer; residual layout depends on ``do_layer_norm_before``."""

  def __init__(
      self,
      config: OptConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    self.do_layer_norm_before = config.do_layer_norm_before
    self.self_attn_layer_norm = _layer_norm(config, policy)
    self.attn = Attention(config, policy, rngs=rngs)
    self.self_attn_dropout = nnx.Dropout(config.dropout)
    self.final_layer_norm = _layer_norm(config, policy)
    self.mlp = MLP(config, policy, rngs=rngs)
    self.fc2_dropout = nnx.Dropout(config.dropout)

  def __call__(
      self,
      x: jax.Array,
      segment_ids: jax.Array,
      *,
      deterministic: bool,
      mesh: jax.sharding.Mesh | None,
  ) -> jax.Array:
    """Applies the layer (Hugging Face's `OPTDecoderLayer`).

    Args:
      x: [B, T, D] the layer input.
      segment_ids: int32 [B, T], 1 on the real tokens, 0 on the padding.
      deterministic: If True, every dropout is off.
      mesh: The run's device mesh for `attention.attend`, or None.

    Returns:
      [B, T, D] the layer output.
    """
    residual = x
    attn_in = self.self_attn_layer_norm(x) if self.do_layer_norm_before else x
    attn_out = self.attn(
        attn_in, segment_ids, deterministic=deterministic, mesh=mesh
    )
    attn_out = self.self_attn_dropout(attn_out, deterministic=deterministic)
    x = residual + attn_out
    if not self.do_layer_norm_before:
      x = self.self_attn_layer_norm(x)

    residual = x
    mlp_in = self.final_layer_norm(x) if self.do_layer_norm_before else x
    mlp_out = self.fc2_dropout(self.mlp(mlp_in), deterministic=deterministic)
    x = residual + mlp_out
    if not self.do_layer_norm_before:
      x = self.final_layer_norm(x)
    return x


class Embedder(nnx.Module):
  """Token + position embeddings and the optional in/out projections."""

  def __init__(
      self,
      config: OptConfig,
      policy: precision.Policy,
      *,
      rngs: nnx.Rngs,
  ):
    shd_config = config.shd_config
    self.embed_tokens = nnx.Param(
        rngs.params.normal(
            (config.vocab_size, config.hidden_size),
            dtype=policy.frozen_param_dtype,
        ),
        out_sharding=shd_config.emb_vd,
    )
    self.embed_positions = nnx.Param(
        rngs.params.normal(
            (
                config.max_position_embeddings + _OPT_POS_OFFSET,
                config.embed_dim,
            ),
            dtype=policy.frozen_param_dtype,
        ),
        out_sharding=shd_config.emb_vd,
    )
    if config.has_projection:
      self.project_in = _linear(
          config.hidden_size,
          config.embed_dim,
          policy,
          rngs,
          sharding=shd_config.column_weight,
          use_bias=False,
      )
      self.project_out = _linear(
          config.embed_dim,
          config.hidden_size,
          policy,
          rngs,
          sharding=shd_config.row_weight,
          use_bias=False,
      )
    else:
      self.project_in = None
      self.project_out = None
    self.dtype = policy.compute_dtype

  @jax.named_scope("embedder_encode")
  def encode(self, tokens: jax.Array, positions: jax.Array) -> jax.Array:
    """Embeds tokens and positions into the configured compute dtype.

    Args:
      tokens: [N, T] int token ids.
      positions: [N, T] the tokens' positions, from 0; the table's row is
        the position plus `_OPT_POS_OFFSET`.

    Returns:
      [N, T, embed_dim] the token embeddings, through `project_in` if there
      is one, plus the position embeddings.
    """
    x = self.embed_tokens[(tokens,)]
    if self.project_in is not None:
      x = self.project_in(x)
    pos = jnp.asarray(positions) + _OPT_POS_OFFSET
    x = x + self.embed_positions[(pos,)]
    return jnp.astype(x, self.dtype)


class OptEncoder(nnx.Module):
  """OPT decoder; returns Hugging Face's `last_hidden_state`.

  Hugging Face's `OPTModel`: the last layer's output, through the final
  LayerNorm (pre-LN) and `project_out` (when the embeddings are narrower than
  the model), without an LM head. Built with frozen weights only;
  `lora.attach_training_modules` adds the LoRA adapters and the dropout
  streams (as `load_pretrained` does).

  Attributes:
    config: The architecture.
    lora_config: The adapters' LoRA configuration, or None (no adapters, or
      none attached yet).
    policy: The precision policy (`precision.py`).
    remat: Whether each layer is rematerialised in the backward pass.
    mesh: The run's device mesh, which `attention.attend` runs splash
      attention on, or None for one device.
    embedder: The token and position embeddings and the projections.
    layers: The decoder layers.
    final_norm: The final LayerNorm (pre-LN), or None (post-LN).
  """

  def __init__(
      self,
      config: OptConfig,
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
    self.embedder = Embedder(config, policy, rngs=rngs)
    self.layers = nnx.List([
        DecoderLayer(config, policy, rngs=rngs)
        for _ in range(config.num_layers)
    ])
    self.final_norm = (
        _layer_norm(config, policy) if config.do_layer_norm_before else None
    )

  def __call__(
      self,
      input_ids: jax.Array,
      attention_mask: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Encodes a batch of token windows.

    Each window's real tokens take positions 0, 1, ... (`cumsum(mask) - 1`),
    so left padding leaves their states unchanged.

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
          f" {length - 1}, beyond OPT's"
          f" max_position_embeddings={self.config.max_position_embeddings}."
      )
    segment_ids = jnp.asarray(attention_mask).astype(jnp.int32)
    # Hugging Face's `cumsum(mask) * mask - 1` on the real tokens. A padded
    # token takes -1 before the window's first real token and the last real
    # token's position after it: rows of the table too, never read.
    positions = jnp.cumsum(segment_ids, axis=-1) - 1
    x = self.embedder.encode(input_ids, positions)
    mesh = self.mesh

    def forward(
        layer: DecoderLayer, x: jax.Array, segment_ids: jax.Array
    ) -> jax.Array:
      return layer(x, segment_ids, deterministic=deterministic, mesh=mesh)

    for layer in self.layers:
      # One nnx.remat per layer, so that each layer is traced: JAX reuses a
      # rematerialised function's trace for layers whose graphs are equal, as
      # OPT's are (its relu is one function, unlike gelu's partial), so a
      # shared one would trace the first layer only (each layer still draws
      # from its own streams), and the dropout calls that the tests count
      # while tracing would miss the other layers'.
      layer_forward = nnx.remat(forward) if self.remat else forward
      x = layer_forward(layer, x, segment_ids)
    if self.final_norm is not None:
      x = self.final_norm(x)
    if self.embedder.project_out is not None:
      x = self.embedder.project_out(x)
    return x


# ----------------------------------------------------------------------------
# Checkpoint names (PyTorch `OPTModel` decoder names) and loading.
# ----------------------------------------------------------------------------


def _linear_rows(
    name: str, path: tuple[str | int, ...], *, bias: bool = True
) -> dict[str, loader.Target]:
  """A linear layer's weight [out, in], transposed into a kernel, and bias."""
  rows = {f"{name}.weight": loader.Target((*path, "kernel"), np.transpose)}
  if bias:
    rows[f"{name}.bias"] = loader.Target((*path, "bias"))
  return rows


def _norm_rows(
    name: str, path: tuple[str | int, ...]
) -> dict[str, loader.Target]:
  """A LayerNorm's weight (`w`) and bias (`b`)."""
  return {
      f"{name}.weight": loader.Target((*path, "w")),
      f"{name}.bias": loader.Target((*path, "b")),
  }


def name_table(config: OptConfig) -> dict[str, loader.Target]:
  """OPT's checkpoint names to the frozen weights of an encoder.

  The mapping without the LM head, expanded per layer: canonical `OPTDecoder`
  names (`loader.canonical_name` with `CHECKPOINT_PREFIXES`) to the paths of the
  weights in an `OptEncoder` of `config` built without adapters. PyTorch's
  linear weights [out, in] are transposed into kernels [in, out].

  Args:
    config: The architecture.

  Returns:
    The table: the embeddings' rows, the projections' (`has_projection`) and
    the final LayerNorm's (`do_layer_norm_before`), then each layer's.
  """
  table = {
      "embed_tokens.weight": loader.Target(("embedder", "embed_tokens")),
      "embed_positions.weight": loader.Target(
          ("embedder", "embed_positions")
      ),
  }
  if config.has_projection:
    for name in ("project_in", "project_out"):
      table |= _linear_rows(name, ("embedder", name), bias=False)
  if config.do_layer_norm_before:
    table |= _norm_rows("final_layer_norm", ("final_norm",))
  for i in range(config.num_layers):
    prefix, layer = f"layers.{i}", ("layers", i)
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
      table |= _linear_rows(
          f"{prefix}.self_attn.{name}", (*layer, "attn", name)
      )
    for norm in ("self_attn_layer_norm", "final_layer_norm"):
      table |= _norm_rows(f"{prefix}.{norm}", (*layer, norm))
    for name in ("fc1", "fc2"):
      table |= _linear_rows(f"{prefix}.{name}", (*layer, "mlp", name))
  return table


def is_ignored(name: str) -> bool:
  """Whether the encoder, without an LM head, leaves a tensor unused.

  Args:
    name: A canonical checkpoint name.

  Returns:
    True for the LM head (`lm_head.`).
  """
  return name.startswith(_IGNORED_PREFIX)


def load_pretrained(
    model: str,
    *,
    lora: lora_lib.LoraConfig | None,
    rngs: nnx.Rngs,
    policy: precision.Policy,
    remat: bool = False,
    mesh: jax.sharding.Mesh | None = None,
    shard_weights: bool = False,
) -> OptEncoder:
  """Builds an `OptEncoder` with pretrained weights, then its adapters.

  `loader.load_family_backbone` with OPT's architecture and names: the
  encoder is built without adapters or dropout state, every frozen weight is
  loaded strictly, and then the LoRA adapters (on `LORA_TARGETS`) and the
  dropout streams are attached (`lora.attach_training_modules`).

  Args:
    model: An OPT checkpoint: a local directory or a Hugging Face model id at
      its default revision (`loader.resolve`), holding `config.json` and one
      of the weight files `loader.resolve` reads (facebook/opt-125m:
      `flax_model.msgpack`, read without torch; a `pytorch_model.bin` only
      through `loader.read_tensors`' lazy `torch.load`).
    lora: LoRA configuration, or None for no adapters.
    rngs: Random streams for the LoRA A initialisation (`params`) and the
      dropout masks (`dropout`); both fall back to `default`. The random
      frozen weights of the build, which the load overwrites, come from a
      stream of their own.
    policy: The run's precision policy (`precision.policy_for`): the frozen
      weights are stored in its `frozen_param_dtype` and the encoder
      computes in its `compute_dtype`.
    remat: See `OptEncoder`.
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
    NotImplementedError: For a configuration `OptConfig.from_hf_config`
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
      config_from_hf=OptConfig.from_hf_config,
      build=lambda config, weight_rngs: OptEncoder(
          config, rngs=weight_rngs, remat=remat, policy=policy, mesh=mesh
      ),
      lora_targets=LORA_TARGETS,
      lora=lora,
      rngs=rngs,
      policy=policy,
      mesh=mesh if shard_weights else None,
  )
