# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Qwen2 and Llama decoders: SICE's own forward over pip Tunix's modules.

Pip Tunix builds a Qwen2 checkpoint (Qwen1.5, Qwen2, Qwen2.5) or a Llama
checkpoint (Llama-3.x, SmolLM, SmolLM2) into its modules (`Qwen2`,
`Llama3`), which hold the frozen weights, and loads it from safetensors with
its manifest, without torch (`load_pretrained`). SICE does not run Tunix's
forward (`__call__` of the model and its `DecoderLayer`, Tunix's attention):
it treats an attention mask of None as bidirectional, its splash path needs
a mesh, cannot run on a CPU and builds its kernel in every layer, its remat
freezes the dropout masks, it has no evaluation switch for the adapters,
and its Llama ignores `rope_theta` (it always uses 1e6) and has no `llama3`
scaling. `DecoderEncoder` computes Hugging Face's `Qwen2Model` or
`LlamaModel` from Tunix's submodules instead: the embedder's `encode`, the
q, k, v and o projections (Tunix `Einsum`s; q and v are the LoRA targets,
called through `lora.apply`) and Qwen2's q, k and v biases, the RMSNorm
weights (`rms_norm`, in Hugging Face's order) and the MLP; RoPE from Hugging
Face's inverse frequencies (`rope_inv_freq`, with the `llama3` scaling of
Llama-3.1 and later), split-half; causal attention through
`attention.attend`; and its own per-layer `nnx.remat`, which draws new
dropout masks at every call.

The backbone is built without an LM head (Tunix's tied embedding), so a
checkpoint's `lm_head.weight` is left unread; every other tensor of the
checkpoint must load (`load_pretrained`). The adapters (`lora.LoraAdapter`
on `q_proj` and `v_proj`) are attached after the load; neither family has
another dropout site, since the attention dropout must be 0
(`decoder_config`). Like every family module, this one names the
checkpoint's tensors (`CHECKPOINT_PREFIXES`, `is_ignored`, and `name_table`,
built from Tunix's manifest), through which `--init_llm_from` loads a GPU
run's state dict (`loader.init_from_state`).

Precision (`precision.py`): the frozen weights are stored in the policy's
`frozen_param_dtype` (Qwen2's modules are built with it; Llama3's, which
have no dtype fields, get it from the loader's cast), and the encoder
computes in its `compute_dtype`: it casts the embeddings to it, Qwen2's
modules cast to it, and Llama3's compute in the dtype of their inputs and
weights. RMSNorm statistics, the RoPE angles and the attention softmax are
float32. Under `--llm_mode last` the last layer's trained weights are
float32 (`lora.set_llm_mode`): Qwen2's layer still computes in the compute
dtype; a Llama layer whose weight matrices train (`--quantification None`)
computes its projections in float32, the adapters on q and v casting their
outputs to the compute dtype, and the final norm casts the encoder's output
to the compute dtype.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
import glob
import json
import math
import os
import re
from typing import Any
import warnings

from flax import nnx
import huggingface_hub
import jax
from jax import numpy as jnp
import numpy as np
import safetensors
from tunix.models import hf_mapping
from tunix.models import safetensors_loader
from tunix.models.llama3 import model as llama3_model
from tunix.models.llama3 import params as llama3_params
from tunix.models.qwen2 import model as qwen2_model
from tunix.models.qwen2 import params as qwen2_params

from sice_tpu import attention
from sice_tpu import loader
from sice_tpu import lora as lora_lib
from sice_tpu import precision

# The projections that get LoRA adapters (the GPU path's PEFT
# `target_modules`): the attention query and value of every layer.
LORA_TARGETS = ("q_proj", "v_proj")

# The model types `decoder_config` reads, each with Tunix's model class and
# the builder of its manifest (`load_pretrained`).
_TUNIX_MODELS = {
    "qwen2": (qwen2_model.Qwen2, qwen2_params.build_from_hf_manifest),
    "llama": (llama3_model.Llama3, llama3_params.build_from_hf_manifest),
}
# The `rope_scaling` types (`rope_type`) that a model type's configuration may
# name; None means "default".
_ROPE_TYPES = {"qwen2": ("default",), "llama": ("default", "llama3")}
# The prefix of the base model's names in a causal-LM checkpoint.
CHECKPOINT_PREFIXES = ("model.",)
# Checkpoint tensors the encoder does not use: the LM head (it is built
# without one) and the RoPE buffers that older checkpoints saved.
_IGNORED_PREFIX = "lm_head."
_IGNORED_SUFFIX = ".rotary_emb.inv_freq"
# The deprecation notices of Flax APIs that Tunix's model and loader call
# (`Einsum`'s `sharding=`, `State.to_pure_dict`), which Flax attributes to
# its own modules; SICE cannot act on them.
_TUNIX_DEPRECATIONS = (
    "'sharding' is deprecated, use 'out_sharding' instead",
    "`flax.nnx.State` will be deprecated",
)


@dataclasses.dataclass(frozen=True)
class DecoderConfig:
  """A decoder's architecture: Tunix's configuration and what SICE reads.

  Attributes:
    family: The model type, "qwen2" or "llama".
    tunix: Tunix's `ModelConfig` (Qwen2's or Llama3's), which builds the
      modules and the manifest.
    vocab_size: The vocabulary size.
    hidden_size: D, the width of the hidden states.
    num_layers: The number of layers.
    num_heads: N, the query heads.
    num_kv_heads: K, the key-value heads (N % K == 0).
    head_dim: H, the width of a head.
    inv_freq: RoPE's H / 2 inverse frequencies, float32 values
      (`rope_inv_freq`, with the configuration's scaling).
    qkv_bias: Whether the q, k and v projections have biases (Qwen2's do,
      Llama's do not).
  """

  family: str
  tunix: Any
  vocab_size: int
  hidden_size: int
  num_layers: int
  num_heads: int
  num_kv_heads: int
  head_dim: int
  inv_freq: tuple[float, ...]
  qkv_bias: bool


def _rope_type(scaling: Mapping[str, Any]) -> Any:
  """A `rope_scaling`'s type: `rope_type`, else the legacy `type`."""
  return scaling.get("rope_type", scaling.get("type"))


def _llama3_inv_freq(
    inv_freq: np.ndarray, scaling: Mapping[str, Any]
) -> np.ndarray:
  """The `llama3` rule on the plain inverse frequencies, in float32.

  Hugging Face's `_compute_llama3_parameters` step by step, each step the
  float32 operation torch runs: a frequency whose wavelength exceeds
  `original_max_position_embeddings / low_freq_factor` is divided by
  `factor`, one shorter than `original_max_position_embeddings /
  high_freq_factor` is kept, and those between are interpolated. Torch
  computes a Python scalar divided by a tensor as the tensor's reciprocal
  times the scalar, and so does this.

  Args:
    inv_freq: float32 [H / 2], the plain frequencies.
    scaling: The configuration's `rope_scaling` of type "llama3".

  Returns:
    float32 [H / 2].
  """
  factor = np.float32(scaling["factor"])
  low_freq_factor = float(scaling["low_freq_factor"])
  high_freq_factor = float(scaling["high_freq_factor"])
  old_context_len = float(scaling["original_max_position_embeddings"])
  low_freq_wavelen = np.float32(old_context_len / low_freq_factor)
  high_freq_wavelen = np.float32(old_context_len / high_freq_factor)
  one = np.float32(1.0)
  wavelen = (one / inv_freq) * np.float32(2 * math.pi)
  inv_freq_llama = np.where(
      wavelen > low_freq_wavelen, inv_freq / factor, inv_freq
  )
  smooth_factor = (
      (one / wavelen) * np.float32(old_context_len)
      - np.float32(low_freq_factor)
  ) / np.float32(high_freq_factor - low_freq_factor)
  smoothed_inv_freq = (
      one - smooth_factor
  ) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
  is_medium_freq = ~(wavelen < high_freq_wavelen) & ~(
      wavelen > low_freq_wavelen
  )
  return np.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama).astype(
      np.float32
  )


def rope_inv_freq(
    head_dim: int, theta: float, scaling: Mapping[str, Any] | None
) -> np.ndarray:
  """RoPE's inverse frequencies, in float32 as Hugging Face computes them.

  The plain frequencies `1 / theta ** (arange(0, head_dim, 2) / head_dim)`
  (`_compute_default_rope_parameters`), then, for a scaling of type
  "llama3", Llama-3.1's rule (`_compute_llama3_parameters`,
  transformers/modeling_rope_utils.py:344-382). Each step is the float32
  operation torch runs, except the power: it is computed in float64 and
  rounded to float32 once, the correctly rounded value, which torch's
  float32 power also gave at 479 of the 480 frequencies checked (H 16 to
  128, theta 1e4 to 1e6), while NumPy's float32 power was up to 2 ulp off at
  75 of them, an error that the `llama3` interpolation magnifies. Hugging
  Face's attention factor is 1.0 for both types, so the sines and cosines
  are not rescaled.

  Args:
    head_dim: H, the width of a head.
    theta: The configuration's `rope_theta`.
    scaling: The configuration's `rope_scaling`: None or type "default" for
      the plain frequencies, or type "llama3" with its `factor`,
      `low_freq_factor`, `high_freq_factor` and
      `original_max_position_embeddings`. Its type is `rope_type`, else the
      legacy `type`.

  Returns:
    float32 [H / 2].

  Raises:
    NotImplementedError: Naming the type, for a scaling of any other type.
  """
  rope_type = "default" if scaling is None else _rope_type(scaling)
  if rope_type not in ("default", "llama3"):
    raise NotImplementedError(
        f"RoPE scaling of rope_type {rope_type!r} is not implemented (only"
        f" 'default' and 'llama3'): {scaling!r}."
    )
  exponents = np.arange(0, head_dim, 2).astype(np.float32) / np.float32(
      head_dim
  )
  power = np.float64(np.float32(theta)) ** exponents.astype(np.float64)
  inv_freq = np.float32(1.0) / power.astype(np.float32)
  if rope_type == "llama3":
    return _llama3_inv_freq(inv_freq, scaling)
  return inv_freq


def decoder_config(
    hf_config: Mapping[str, Any], policy: precision.Policy
) -> DecoderConfig:
  """A decoder's architecture from its `config.json`.

  Tunix's `ModelConfig` from the Hugging Face fields (`head_dim` from the
  configuration, else hidden_size / num_attention_heads; one key-value head
  per query head when the configuration names no `num_key_value_heads`),
  with a tied embedding (the backbone has no LM head) and no Tunix remat
  (`DecoderEncoder` rematerialises its layers itself): Qwen2's with the
  policy's dtypes, Llama3's without (it has no dtype fields: the loader
  casts the frozen weights to `policy.frozen_param_dtype` and
  `DecoderEncoder` casts the embeddings to the compute dtype). Absent
  optional fields take Hugging Face's defaults.

  Args:
    hf_config: The parsed `config.json`.
    policy: The run's precision policy: the frozen weights are stored in its
      `frozen_param_dtype`, and Qwen2's modules compute in its
      `compute_dtype`.

  Returns:
    The architecture.

  Raises:
    ValueError: If the model type is not one this module implements
      (`qwen2`, `llama`).
    NotImplementedError: Naming the field, for what the forward does not
      compute: an activation other than SiLU, attention dropout, RoPE on
      part of a head, a `rope_scaling` other than None or the default type
      (for Llama, or `llama3`); for Qwen2 a sliding window; for Llama biases
      on the attention projections or in the MLP.
  """
  model_type = hf_config.get("model_type")
  if model_type not in _TUNIX_MODELS:
    raise ValueError(
        f"decoder.py implements the model types {', '.join(_TUNIX_MODELS)},"
        f" not model_type={model_type!r}."
    )
  guards = [
      ("hidden_act", hf_config.get("hidden_act", "silu"), "silu"),
      (
          "attention_dropout",
          float(hf_config.get("attention_dropout", 0.0)),
          0.0,
      ),
      (
          "partial_rotary_factor",
          float(hf_config.get("partial_rotary_factor", 1.0)),
          1.0,
      ),
  ]
  if model_type == "qwen2":
    fields = ("use_sliding_window",)
  else:
    fields = ("attention_bias", "mlp_bias")
  guards += [(name, bool(hf_config.get(name, False)), False) for name in fields]
  for field, value, supported in guards:
    if value != supported:
      raise NotImplementedError(
          f"{field}={value!r} is not supported for {model_type} (only"
          f" {supported!r})."
      )
  scaling = hf_config.get("rope_scaling")
  rope_types = _ROPE_TYPES[model_type]
  if scaling is not None and _rope_type(scaling) not in rope_types:
    raise NotImplementedError(
        f"rope_scaling={scaling!r} is not supported for {model_type} (only"
        f" None or rope_type {' or '.join(map(repr, rope_types))})."
    )
  hidden_size = int(hf_config["hidden_size"])
  num_heads = int(hf_config["num_attention_heads"])
  num_kv_heads = int(hf_config.get("num_key_value_heads") or num_heads)
  head_dim = int(hf_config.get("head_dim") or hidden_size // num_heads)
  theta = float(hf_config.get("rope_theta", 10000.0))
  sizes = dict(
      num_layers=int(hf_config["num_hidden_layers"]),
      vocab_size=int(hf_config["vocab_size"]),
      embed_dim=hidden_size,
      hidden_dim=int(hf_config["intermediate_size"]),
      num_heads=num_heads,
      head_dim=head_dim,
      num_kv_heads=num_kv_heads,
      rope_theta=theta,
      norm_eps=float(hf_config.get("rms_norm_eps", 1e-6)),
  )
  if model_type == "qwen2":
    tunix = qwen2_model.ModelConfig(
        **sizes,
        use_tied_embedding=True,
        remat_config=qwen2_model.RematConfig.NONE,
        dtype=policy.compute_dtype,
        param_dtype=policy.frozen_param_dtype,
    )
  else:
    tunix = llama3_model.ModelConfig(
        **sizes,
        weight_tying=True,
        remat_config=llama3_model.RematConfig.NONE,
    )
  return DecoderConfig(
      family=model_type,
      tunix=tunix,
      vocab_size=tunix.vocab_size,
      hidden_size=hidden_size,
      num_layers=tunix.num_layers,
      num_heads=num_heads,
      num_kv_heads=num_kv_heads,
      head_dim=head_dim,
      inv_freq=tuple(map(float, rope_inv_freq(head_dim, theta, scaling))),
      qkv_bias=model_type == "qwen2",
  )


def rms_norm(norm: nnx.Module, x: jax.Array, dtype: jnp.dtype) -> jax.Array:
  """A Tunix RMSNorm in Hugging Face's order.

  `x * rsqrt(mean(x ** 2) + eps)` from float32 statistics, cast to `dtype`,
  then times the weight cast to `dtype` (`Qwen2RMSNorm`, `LlamaRMSNorm`).
  Tunix's own norm multiplies by the weight before the cast: the same in
  float32, not in bfloat16.

  Args:
    norm: A Tunix `RMSNorm`: its weight `w` and its `norm_eps`.
    x: [..., D] input.
    dtype: The output's dtype (the compute dtype).

  Returns:
    [..., D] in `dtype`.
  """
  x32 = x.astype(jnp.float32)
  variance = jnp.mean(jnp.square(x32), axis=-1, keepdims=True)
  y = (x32 * jax.lax.rsqrt(variance + norm.norm_eps)).astype(dtype)
  return y * norm.w[...].astype(dtype)


def _rope(x: jax.Array, sin: jax.Array, cos: jax.Array) -> jax.Array:
  """Split-half RoPE (Hugging Face's `rotate_half`) of x [N, T, heads, H]."""
  x1, x2 = jnp.split(x, 2, axis=-1)
  sin, cos = sin[:, :, None, :], cos[:, :, None, :]
  return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _layer(
    layer: nnx.Module,
    x: jax.Array,
    sin: jax.Array,
    cos: jax.Array,
    segment_ids: jax.Array,
    *,
    qkv_bias: bool,
    deterministic: bool,
    mesh: jax.sharding.Mesh | None,
) -> jax.Array:
  """One pre-norm decoder layer (`Qwen2DecoderLayer`, `LlamaDecoderLayer`).

  Args:
    layer: A Tunix `DecoderLayer`, whose submodules alone are called.
    x: [N, T, D] the layer's input, in the compute dtype.
    sin: [N, T, H / 2] RoPE's sines, in the compute dtype.
    cos: [N, T, H / 2] RoPE's cosines, in the compute dtype.
    segment_ids: int32 [N, T], 1 on real tokens and 0 on padding.
    qkv_bias: Whether to add the q, k and v biases.
    deterministic: If True (evaluation), the adapters' dropouts are off.
    mesh: The run's device mesh for `attention.attend`, or None.

  Returns:
    [N, T, D] in the compute dtype; in float32 from a Llama layer whose
    weight matrices train (`--llm_mode last`).
  """
  dtype = x.dtype
  attn = layer.attn
  h = rms_norm(layer.input_layernorm, x, dtype)
  q, k, v = (
      lora_lib.apply(projection, h, deterministic=deterministic)
      for projection in (attn.q_proj, attn.k_proj, attn.v_proj)
  )
  if qkv_bias:
    # Cast to the compute dtype: under --llm_mode last the last layer's
    # biases are trained float32 copies, which would make q, k and v float32.
    q, k, v = (
        y + bias[...].astype(dtype).reshape(y.shape[-2:])
        for y, bias in ((q, attn.q_bias), (k, attn.k_bias), (v, attn.v_bias))
    )
  q, k = _rope(q, sin, cos), _rope(k, sin, cos)
  a = attention.attend(
      q,
      k,
      v,
      segment_ids,
      scale=q.shape[-1] ** -0.5,
      mask="causal",
      mesh=mesh,
  )
  x = x + attn.o_proj(a)
  return x + layer.mlp(rms_norm(layer.post_attention_layernorm, x, dtype))


class DecoderEncoder(nnx.Module):
  """Hugging Face's `Qwen2Model` or `LlamaModel` (its last hidden state).

  Built from a loaded Tunix model (`load_pretrained`), whose submodules hold
  the frozen weights; `lora.attach_training_modules` replaces its `q_proj`
  and `v_proj` by adapters.

  Attributes:
    backbone: The Tunix model (`tunix.models.qwen2.model.Qwen2` or
      `tunix.models.llama3.model.Llama3`), without an LM head.
    config: The architecture.
    lora_config: The adapters' LoRA configuration, or None (no adapters, or
      none attached yet).
    policy: The precision policy (`precision.py`).
    remat: Whether each layer is rematerialised in the backward pass.
    mesh: The run's device mesh, which `attention.attend` runs splash
      attention on, or None for one device.
  """

  def __init__(
      self,
      backbone: nnx.Module,
      config: DecoderConfig,
      *,
      policy: precision.Policy,
      remat: bool,
      mesh: jax.sharding.Mesh | None,
  ):
    """Wraps a loaded Tunix model.

    Args:
      backbone: The Tunix model, its frozen weights loaded.
      config: Its architecture (`decoder_config`).
      policy: The precision policy its modules were built with.
      remat: Rematerialise each layer in the backward pass (`nnx.remat`,
        which draws the same dropout masks in the recomputation and new
        ones at every call).
      mesh: The run's device mesh, or None.
    """
    self.backbone = backbone
    self.config = config
    self.lora_config = None
    self.policy = policy
    self.remat = remat
    self.mesh = mesh

  def __call__(
      self,
      input_ids: jax.Array,
      attention_mask: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Encodes a batch of token windows.

    Each window's real tokens take positions 0, 1, ... (`max(cumsum(mask) -
    1, 0)`), so left padding leaves their states unchanged; a token attends
    causally to the real tokens of its window, and a padded one to padding
    only (finite, never read).

    Args:
      input_ids: [N, T] int token ids.
      attention_mask: [N, T] bool or int, 1 for real tokens, 0 for padding.
      deterministic: If True (evaluation), the adapters' dropouts are off.

    Returns:
      [N, T, D] last hidden state, in the policy's compute dtype.
    """
    dtype = self.policy.compute_dtype
    x = self.backbone.embedder.encode(input_ids).astype(dtype)
    segment_ids = jnp.asarray(attention_mask).astype(jnp.int32)
    positions = jnp.maximum(jnp.cumsum(segment_ids, axis=-1) - 1, 0)
    # float32 angles at full precision, as Hugging Face computes them: in
    # bfloat16, position 257 would round to 256.
    angles = jnp.einsum(
        "nt,k->ntk",
        positions.astype(jnp.float32),
        jnp.asarray(self.config.inv_freq, jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    sin, cos = jnp.sin(angles).astype(dtype), jnp.cos(angles).astype(dtype)
    qkv_bias, mesh = self.config.qkv_bias, self.mesh

    def forward(layer, x, sin, cos, segment_ids):
      return _layer(
          layer,
          x,
          sin,
          cos,
          segment_ids,
          qkv_bias=qkv_bias,
          deterministic=deterministic,
          mesh=mesh,
      )

    for layer in self.backbone.layers:
      # One nnx.remat per layer, so that each layer is traced: JAX reuses a
      # rematerialised function's trace for inputs of the same shapes, so a
      # shared one would trace the first layer only (each layer still draws
      # from its own streams), and the dropout calls that the tests count
      # while tracing would miss the other layers'.
      layer_forward = nnx.remat(forward) if self.remat else forward
      x = layer_forward(layer, x, sin, cos, segment_ids)
    return rms_norm(self.backbone.final_norm, x, dtype)


def is_ignored(name: str) -> bool:
  """Whether the encoder, without an LM head, leaves a tensor unread.

  Args:
    name: A checkpoint name, with or without its prefix (`model.`).

  Returns:
    True for the LM head (`lm_head.`) and the RoPE buffers that older
    checkpoints saved (`*.rotary_emb.inv_freq`).
  """
  return name.startswith(_IGNORED_PREFIX) or name.endswith(_IGNORED_SUFFIX)


def _rule_transform(
    spec: Mapping[str, Any], rule: Mapping[str, Any]
) -> Callable[[np.ndarray], np.ndarray]:
  """A manifest rule of one source and one target key, as a transform.

  The rule's ops in host NumPy (`hf_mapping.apply_host_manifest`, the
  executor Tunix's loader runs), on the tensor under the rule's source key.
  """
  (source,), (target,) = rule["source_keys"], rule["target_keys"]
  manifest = {**spec, "rules": [rule]}

  def transform(array: np.ndarray) -> np.ndarray:
    return hf_mapping.apply_host_manifest(
        manifest, {source: array}, drop_tied_targets=True
    )[target]

  return transform


def name_table(config: DecoderConfig) -> dict[str, loader.Target]:
  """The checkpoint names to the frozen weights of a `DecoderEncoder`.

  One row for each active rule of Tunix's manifest of `config` (Qwen2's or
  Llama3's `build_from_hf_manifest`, through `hf_mapping.parse_manifest`): a
  rule none of whose keys is dropped, as the tied LM head is. A row maps the
  rule's source, as a canonical `Qwen2Model` or `LlamaModel` name
  (`loader.canonical_name` with `CHECKPOINT_PREFIXES`), to its target under
  `backbone` (the target key's parts, digits as list indices), with the
  rule's ops, run in host NumPy, as the transform (`_rule_transform`).
  `load_pretrained` loads a checkpoint through Tunix's loader and the same
  manifest; `--init_llm_from` loads a state dict through this table
  (`loader.init_from_state`).

  Args:
    config: The architecture.

  Returns:
    The table, in the manifest's order.

  Raises:
    ValueError: For an active rule that has more than one source or target
      key.
  """
  _, build_manifest = _TUNIX_MODELS[config.family]
  spec = hf_mapping.parse_manifest(build_manifest(config.tunix))
  dropped = set(spec["dropped_keys"])
  table = {}
  for rule in spec["rules"]:
    sources, targets = rule["source_keys"], rule["target_keys"]
    if dropped.intersection((*sources, *targets)):
      continue
    if len(sources) != 1 or len(targets) != 1:
      raise ValueError(
          f"The {config.family} manifest maps {sources} to {targets}: a name"
          " table row needs a rule of one source and one target key."
      )
    path = tuple(
        int(part) if part.isdigit() else part for part in targets[0].split(".")
    )
    name = loader.canonical_name(sources[0], CHECKPOINT_PREFIXES)
    table[name] = loader.Target(
        ("backbone", *path), _rule_transform(spec, rule)
    )
  return table


def _check_tensor_names(directory: str, active: frozenset[str]) -> None:
  """Refuses a checkpoint with a tensor that neither loads nor is ignored.

  Tunix's loader only logs a warning for such a tensor. The names come from
  the safetensors headers alone.

  Args:
    directory: The checkpoint's directory.
    active: The names the manifest loads (`hf_mapping.active_source_keys`).

  Raises:
    ValueError: Naming the first such tensor and its file.
  """
  for path in sorted(glob.glob(os.path.join(directory, "*.safetensors"))):
    with safetensors.safe_open(path, framework="numpy") as f:
      for name in f.keys():
        if name not in active and not is_ignored(name):
          raise ValueError(
              f"Checkpoint tensor {name!r} ({path}) matches no weight of the"
              " decoder, and the decoder does not ignore it."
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
) -> DecoderEncoder:
  """Loads a Qwen2 or Llama checkpoint into Tunix's modules, then adapters.

  The family-module contract (`families`): Tunix's model class and manifest
  follow the configuration's `model_type` (`qwen2`: `Qwen2`; `llama`:
  `Llama3`); the checkpoint's tensor names are checked against the manifest
  (`_check_tensor_names`); Tunix's loader builds the model without adapters
  or dropout state, tied (no LM head), and fills every frozen weight from
  the safetensors, without torch, failing on any it leaves unfilled; then
  the LoRA adapters (on `LORA_TARGETS`) and the dropout streams are
  attached (`lora.attach_training_modules`), on the mesh with
  `shard_weights`.

  Args:
    model: A local directory or a Hugging Face model id at its default
      revision (its `*.safetensors` and `*.json` files are downloaded),
      holding `config.json` and safetensors weights.
    lora: LoRA configuration, or None for no adapters.
    rngs: Random streams for the LoRA A initialisation (`params`) and the
      dropout masks (`dropout`); both fall back to `default`.
    policy: The run's precision policy (`precision.policy_for`): the frozen
      weights are stored in its `frozen_param_dtype` and the encoder
      computes in its `compute_dtype`.
    remat: See `DecoderEncoder`.
    mesh: The run's device mesh, or None for one device.
    shard_weights: Load each frozen weight onto `mesh` split by its Tunix
      sharding annotation (the `fsdp` axis), and the adapters and the
      dropout streams replicated, instead of whole on the default device.

  Returns:
    The encoder; frozen weights are `nnx.Param`, adapters `nnx.LoRAParam`.

  Raises:
    ValueError: If `shard_weights` is set without a mesh; for a checkpoint
      tensor that the manifest does not load and the encoder does not
      ignore (naming it); from Tunix's loader for a weight the checkpoint
      does not fill or a misshaped one; from `decoder_config`.
    NotImplementedError: From `decoder_config`.
  """
  if shard_weights and mesh is None:
    raise ValueError(
        "shard_weights splits the frozen weights over a mesh's fsdp axis:"
        " it needs a mesh."
    )
  if os.path.isdir(model):
    directory = model
  else:
    directory = huggingface_hub.snapshot_download(
        model, allow_patterns=["*.safetensors", "*.json"]
    )
  with open(os.path.join(directory, "config.json"), encoding="utf-8") as f:
    config = decoder_config(json.load(f), policy)
  model_class, build_manifest = _TUNIX_MODELS[config.family]
  manifest = build_manifest(config.tunix)
  _check_tensor_names(directory, hf_mapping.active_source_keys(manifest))
  with warnings.catch_warnings():
    for message in _TUNIX_DEPRECATIONS:
      warnings.filterwarnings(
          "ignore", message=re.escape(message), category=DeprecationWarning
      )
    backbone = safetensors_loader.load_and_create_model(
        directory,
        model_class,
        config.tunix,
        manifest=manifest,
        mesh=mesh if shard_weights else None,
        dtype=policy.frozen_param_dtype,
    )
  encoder = DecoderEncoder(
      backbone, config, policy=policy, remat=remat, mesh=mesh
  )
  lora_lib.attach_training_modules(encoder, LORA_TARGETS, lora, rngs=rngs)
  if shard_weights:
    # As `loader.load_family_backbone` places the other families': off the
    # mesh, a forward jitted under it would write the adapters back split.
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    for _, variable in nnx.iter_graph(encoder):
      if isinstance(variable, (nnx.LoRAParam, nnx.RngState)):
        variable.set_value(jax.device_put(variable.get_value(), replicated))
  return encoder


def load_peft_lora(
    encoder: DecoderEncoder, tensors: Mapping[str, np.ndarray]
) -> None:
  """Copies PEFT's LoRA tensors into the encoder's adapters.

  A tensor's name goes through `loader.canonical_name` (PEFT's wrapping and
  the causal-LM checkpoint's `model.` removed) and must be one of
  `layers.{i}.self_attn.{q_proj,v_proj}.lora_{A,B}.weight`: PEFT's `lora_A`
  [rank, in] goes in as A = `lora_A`.T, `lora_B` [out, rank] as B =
  `lora_B`.T, in float32. Every adapter's A and B must be given. Nothing
  changes unless every check passes.

  Args:
    encoder: The encoder, with its adapters, updated in place.
    tensors: PEFT's tensors (e.g. from a `PeftModel`'s state dict).

  Raises:
    ValueError: If the encoder has no adapters; naming a tensor that is no
      adapter's A or B, or whose shape differs from it; naming the adapter
      tensors missing from `tensors`.
  """
  variables = {}
  for i, layer in enumerate(encoder.backbone.layers):
    for target in LORA_TARGETS:
      adapter = getattr(layer.attn, target)
      if not isinstance(adapter, lora_lib.LoraAdapter):
        raise ValueError(
            f"layers.{i}.self_attn.{target} has no LoRA adapter: the encoder"
            " was loaded without one."
        )
      prefix = f"layers.{i}.self_attn.{target}"
      variables[f"{prefix}.lora_A.weight"] = adapter.lora_a
      variables[f"{prefix}.lora_B.weight"] = adapter.lora_b
  values, sources = {}, {}
  for raw_name, array in tensors.items():
    name = loader.canonical_name(raw_name, CHECKPOINT_PREFIXES)
    variable = variables.get(name)
    if variable is None:
      raise ValueError(
          f"LoRA tensor {raw_name!r} ({name}) is no A or B of the decoder's"
          f" adapters on {', '.join(LORA_TARGETS)}."
      )
    if name in sources:
      raise ValueError(
          f"LoRA tensors {sources[name]!r} and {raw_name!r} are both {name}."
      )
    value = np.asarray(array, np.float32).T
    if value.shape != variable.shape:
      raise ValueError(
          f"LoRA tensor {raw_name!r} has shape {np.shape(array)}, transposed"
          f" {value.shape}; its adapter weight has {variable.shape}."
      )
    values[name], sources[name] = value, raw_name
  missing = [name for name in variables if name not in values]
  if missing:
    raise ValueError(
        f"No tensor for {len(missing)} adapter weights: {', '.join(missing)}."
    )
  for name, value in values.items():
    variables[name][...] = jnp.asarray(value)
