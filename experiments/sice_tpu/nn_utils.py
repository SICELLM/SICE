# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Shared layers and weight-layout helpers for the SICE recipe.

SICE trains LoRA adapters on a frozen language model together with three
fully trained modules (the Canon statistics encoder, the statistics fusion and
the prediction head). `PeftTrainer` trains only `nnx.LoRAParam` leaves once
LoRA is present, and flax type filters match subclasses, so the fully trained
weights are `TrainableParam`, an `nnx.LoRAParam` subclass. Frozen backbone
weights stay plain `nnx.Param`: a backbone is built with them alone
(`FrozenLinear`, dropouts without RNG state), loaded, and then given its
adapters and dropout streams by module replacement (`lora.py`,
`attach_dropout_rngs`).

The layers reproduce PyTorch's default initialisation and numerics (LayerNorm
without the fast-variance shortcut, exact GELU), which the reference relies
on. The layout helpers convert weights to and from the reference's PyTorch
parameter names without importing torch.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np

# Random frozen weights are N(0, 0.02^2) draws (Hugging Face's default
# `initializer_range`). Only tests use their values: the backbones' loaders
# overwrite every frozen weight.
FROZEN_INIT_STDDEV = 0.02

# A place in a module graph that holds a submodule (`module_slots`): its path
# from the root (the last element is an attribute name or an `nnx.List`
# index), the module or `nnx.List` that holds it, and the submodule.
Slot = tuple[tuple[str | int, ...], nnx.Module, nnx.Module]


class TrainableParam(nnx.LoRAParam):
  """A fully trained (non-adapter) weight, trained alongside the adapters."""


def torch_uniform(bound: float) -> nnx.Initializer:
  """U(-bound, bound)."""

  def init(key, shape, dtype=jnp.float32):
    return jax.random.uniform(key, shape, dtype, minval=-bound, maxval=bound)

  return init


def torch_linear_init(fan_in: int) -> nnx.Initializer:
  """PyTorch's default `nn.Linear` weight and bias init, U(+-1/sqrt(fan_in)).

  For the weight this is `kaiming_uniform(a=sqrt(5))`.
  """
  return torch_uniform(1.0 / math.sqrt(fan_in))


class Linear(nnx.Module):
  """`y = x @ kernel + bias` with PyTorch-default initialisation.

  The kernel is stored as [in_features, out_features] (the transpose of a
  PyTorch weight) and drawn before the bias. `kernel_init`/`bias_init`
  override the defaults, e.g. zeros for layers the reference zero-initialises.
  The matmul runs at `jax.lax.Precision.HIGHEST`, in full float32 (TPUs
  otherwise multiply float32 matrices in one bfloat16 pass).
  """

  def __init__(
      self,
      in_features: int,
      out_features: int,
      *,
      rngs: nnx.Rngs,
      kernel_init: nnx.Initializer | None = None,
      bias_init: nnx.Initializer | None = None,
  ):
    self.in_features = in_features
    self.out_features = out_features
    kernel_init = kernel_init or torch_linear_init(in_features)
    bias_init = bias_init or torch_linear_init(in_features)
    self.kernel = TrainableParam(
        kernel_init(rngs.params(), (in_features, out_features), jnp.float32)
    )
    self.bias = TrainableParam(
        bias_init(rngs.params(), (out_features,), jnp.float32)
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    return (
        jnp.dot(x, self.kernel[...], precision=jax.lax.Precision.HIGHEST)
        + self.bias[...]
    )


def frozen_init(key: jax.Array, shape: Sequence[int]) -> jax.Array:
  """Float32 N(0, `FROZEN_INIT_STDDEV`^2) draws for a frozen weight."""
  return jax.random.normal(key, shape, jnp.float32) * FROZEN_INIT_STDDEV


class FrozenLinear(nnx.Module):
  """A frozen pretrained linear layer, `y = x @ kernel + bias`.

  The kernel is stored as [in_features, out_features] (the transpose of a
  PyTorch weight). The kernel and the bias are plain `nnx.Param` in the
  backbone's frozen dtype, random (`frozen_init`) and zero until a loader
  fills them; the layer computes in the dtype of `x` (the backbone's compute
  dtype), to which both are cast. `lora.LoraAdapter` wraps it to add a
  trained adapter.
  """

  def __init__(
      self,
      in_features: int,
      out_features: int,
      *,
      use_bias: bool = True,
      rngs: nnx.Rngs,
  ):
    self.in_features = in_features
    self.out_features = out_features
    self.kernel = nnx.Param(
        frozen_init(rngs.params(), (in_features, out_features))
    )
    self.bias = (
        nnx.Param(jnp.zeros((out_features,), jnp.float32)) if use_bias else None
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    dtype = x.dtype
    kernel = self.kernel[...].astype(dtype)
    if self.bias is None:
      return jnp.dot(x, kernel)
    bias = self.bias[...].astype(dtype)
    return jnp.dot(x, kernel) + bias


def module_slots(
    module: nnx.Module, select: Callable[[str | int, nnx.Module], bool]
) -> list[Slot]:
  """The places of `module`'s graph that hold the submodules `select` picks.

  Every attribute and `nnx.List` item that holds a submodule is visited in
  the order of `nnx.iter_graph`: depth first, by sorted attribute names, and
  the children of a module that several parents share once (ALBERT's layer
  at every depth is one module).

  Args:
    module: The root.
    select: Called as `select(key, child)` for the submodule `child` held at
      attribute (or `nnx.List` index) `key`; True keeps the place.

  Returns:
    The places, as `Slot`s.
  """
  slots = []
  for path, parent in nnx.iter_graph(module):
    if not isinstance(parent, nnx.Module):
      continue
    for key, child in nnx.iter_children(parent):
      if isinstance(child, nnx.Module) and select(key, child):
        slots.append(((*path, key), parent, child))
  return slots


def replace_slots(
    slots: Sequence[Slot], replacement: Callable[[nnx.Module], nnx.Module]
) -> list[str]:
  """Puts `replacement(child)` in place of each slot's submodule.

  A submodule held at several places gets one replacement, made at its first
  place and put at all of them, so what was shared stays shared.

  Args:
    slots: Places from `module_slots`.
    replacement: Makes the new submodule from the old one.

  Returns:
    The slots' paths, their elements joined with "/".
  """
  made = {}
  for path, parent, child in slots:
    if id(child) not in made:
      made[id(child)] = replacement(child)
    if isinstance(parent, nnx.List):
      parent[path[-1]] = made[id(child)]
    else:
      setattr(parent, path[-1], made[id(child)])
  return ['/'.join(map(str, path)) for path, _, _ in slots]


def attach_dropout_rngs(module: nnx.Module, rngs: nnx.Rngs) -> list[str]:
  """Gives every dropout built without RNG state a stream from `rngs`.

  Backbones build their dropouts as `nnx.Dropout(rate)`, so that a strict
  loader finds no state but the frozen weights. Each such dropout is
  replaced, in graph order (`module_slots`), by an `nnx.Dropout` with the
  same rate, broadcast dimensions, default mode and stream name, which forks
  its stream from `rngs` (`dropout`, else `default`). Dropouts that hold a
  stream, such as a LoRA adapter's, stay.

  Args:
    module: The module to update in place.
    rngs: The streams to fork from.

  Returns:
    The paths of the replaced dropouts, their elements joined with "/".
  """
  slots = module_slots(
      module,
      lambda _, child: isinstance(child, nnx.Dropout) and child.rngs is None,
  )
  return replace_slots(
      slots,
      lambda dropout: nnx.Dropout(
          dropout.rate,
          broadcast_dims=dropout.broadcast_dims,
          deterministic=dropout.deterministic,
          rng_collection=dropout.rng_collection,
          rngs=rngs,
      ),
  )


class LayerNorm(nnx.Module):
  """PyTorch `nn.LayerNorm`: biased variance computed as E[(x - mean)^2].

  The statistics, the normalisation, the scale and the bias are computed in
  float32, whatever the dtype of the input and of the weights (bfloat16 in
  the bf16 backbone, `precision.py`); the result has the input's dtype.
  """

  def __init__(
      self,
      num_features: int,
      *,
      epsilon: float,
      param_type: type[nnx.Variable] = TrainableParam,
  ):
    self.epsilon = epsilon
    self.scale = param_type(jnp.ones((num_features,), jnp.float32))
    self.bias = param_type(jnp.zeros((num_features,), jnp.float32))

  def __call__(self, x: jax.Array) -> jax.Array:
    x = jnp.asarray(x)
    x32 = x.astype(jnp.float32)
    mean = jnp.mean(x32, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x32 - mean), axis=-1, keepdims=True)
    y = (x32 - mean) * jax.lax.rsqrt(var + self.epsilon)
    scale = self.scale[...].astype(jnp.float32)
    return (y * scale + self.bias[...].astype(jnp.float32)).astype(x.dtype)


class Embedding(nnx.Module):
  """PyTorch `nn.Embedding` (table initialised N(0, 1))."""

  def __init__(self, num_embeddings: int, features: int, *, rngs: nnx.Rngs):
    self.embedding = TrainableParam(
        jax.random.normal(rngs.params(), (num_embeddings, features))
    )

  def __call__(self, ids: jax.Array) -> jax.Array:
    return jnp.take(self.embedding[...], ids, axis=0)


def gelu_exact(x: jax.Array) -> jax.Array:
  """Erf-based GELU, as in PyTorch `nn.GELU()` and HuggingFace BERT."""
  return jax.nn.gelu(x, approximate=False)


def count_params(
    module: nnx.Module, param_filter: nnx.filterlib.Filter = nnx.Param
) -> int:
  """Number of scalars in the leaves of `module` matched by `param_filter`."""
  state = nnx.state(module, param_filter)
  return sum(int(x.size) for x in jax.tree.leaves(state))


# A reference (PyTorch) parameter: (name, variable, stored transposed, columns
# of the variable it fills or None for all of it). PyTorch Linear weights are
# [out, in], the transpose of a kernel.
LayoutEntry = tuple[str, nnx.Variable, bool, slice | None]


def linear_layout(name: str, layer: Linear) -> list[LayoutEntry]:
  return [
      (f'{name}.weight', layer.kernel, True, None),
      (f'{name}.bias', layer.bias, False, None),
  ]


def norm_layout(name: str, layer: LayerNorm) -> list[LayoutEntry]:
  return [
      (f'{name}.weight', layer.scale, False, None),
      (f'{name}.bias', layer.bias, False, None),
  ]


def export_layout(layout: Sequence[LayoutEntry]) -> dict[str, np.ndarray]:
  """The weights of `layout` under their PyTorch names and layouts."""
  state = {}
  for name, variable, transposed, cols in layout:
    value = np.asarray(variable[...])
    if cols is not None:
      value = value[..., cols]
    state[name] = np.array(value.T if transposed else value)
  return state


def load_layout(
    layout: Sequence[LayoutEntry],
    state: Mapping[str, Any],
    prefix: str = '',
) -> list[str]:
  """Copies PyTorch-named arrays into the variables of `layout` in place.

  Nothing changes unless every weight is present (else KeyError) with its
  shape (else ValueError).

  Args:
    layout: The module's reference layout.
    state: Arrays (anything `np.asarray` accepts) keyed by `prefix` plus the
      reference names.
    prefix: Prefix of the reference names in `state`.

  Returns:
    The sorted keys of `state` that start with `prefix` but were not used.
  """
  staged: dict[int, tuple[nnx.Variable, np.ndarray]] = {}
  used = set()
  for name, variable, transposed, cols in layout:
    key = prefix + name
    value = np.asarray(state[key], np.float32)
    if transposed:
      value = value.T
    if id(variable) not in staged:
      staged[id(variable)] = (variable, np.array(variable[...], np.float32))
    target = staged[id(variable)][1]
    view = target if cols is None else target[..., cols]
    if view.shape != value.shape:
      raise ValueError(
          f'{key!r} has shape {value.shape} after layout conversion, expected'
          f' {view.shape}.'
      )
    view[...] = value
    used.add(key)
  for variable, value in staged.values():
    variable.set_value(jnp.asarray(value))
  return sorted(k for k in state if k.startswith(prefix) and k not in used)
