# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""One PEFT LoRA adapter for every backbone, attached by module replacement.

The GPU path adapts a backbone with PEFT 0.15.2's LoRA on named projections
(`utilsLLM.py`): `y = base(x) + ((dropout(x) @ A) @ B) * alpha / rank`, with
A ~ U(+-1/sqrt(in)) (`kaiming_uniform(a=sqrt(5))`), B = 0, no adapter bias
and an independent dropout on each adapter's input. `LoraAdapter` computes
the same around any frozen projection: a linear layer (`nn_utils.FrozenLinear`,
a fused query-key-value projection included, whose delta is added before the
split, as PEFT does) or a Tunix `Einsum`.

A backbone is built without adapters or dropout state, so that a strict
loader sees only its frozen weights, and is loaded; `attach_training_modules`
then puts an adapter in place of every target projection (`attach_lora`)
and gives every dropout its RNG stream (`nn_utils.attach_dropout_rngs`).
Each target call site goes through `apply`, which passes the evaluation
switch to an adapter. A and B are float32 `nnx.LoRAParam` (the trained
leaves), cast to the dtype of the input where they are used. At BERT's
`layers.{i}.query` and `.value` the adapters' state paths are `lora_a`, `lora_b`
and `lora_dropout`, which `precision_test.test_fp32_tiny_state_paths_unchanged`
pins; only the frozen weights, which are never saved, move under `base`.

What of the backbone trains is the GPU path's `--llm_mode`
(`set_llm_mode`): the adapters ("lora"), nothing ("inference": the adapters
stay, frozen), or the last layer of the backbone's layer stack ("last",
`last_layer`), its adapters included, the adapters elsewhere frozen.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import math
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np

from sice_tpu import families
from sice_tpu import nn_utils

# The attribute names of the weight matrices that the GPU path's quantised
# model stores as integers, which `--llm_mode last` leaves frozen there: a
# linear layer's `kernel` and a Tunix Einsum's `w` (Tunix's RMSNorm weight is
# a one-dimensional `w`).
_WEIGHT_MATRICES = ("kernel", "w")


@dataclasses.dataclass(frozen=True)
class LoraConfig:
  """The PEFT `LoraConfig` of SICE, without adapter bias or rsLoRA.

  Attributes:
    rank: LoRA rank r.
    alpha: LoRA alpha; the adapter output is scaled by alpha / rank.
    dropout: Dropout rate on the adapter input (training only).
  """

  rank: int = 8
  alpha: float = 32.0
  dropout: float = 0.1

  @property
  def scaling(self) -> float:
    return self.alpha / self.rank


def _weight_shape(base: nnx.Module) -> tuple[int, tuple[int, ...]]:
  """The input width and output shape of a frozen projection's weight.

  Args:
    base: A module with a `kernel` [in, out] (a linear layer) or a `w`
      [in, *out] (a Tunix `Einsum` such as `BTD,DNH->BTNH`).

  Returns:
    `(in_features, out_shape)`.

  Raises:
    TypeError: If `base` has neither weight.
  """
  for name in ("kernel", "w"):
    weight = getattr(base, name, None)
    if isinstance(weight, nnx.Variable) and len(weight.shape) >= 2:
      return weight.shape[0], tuple(weight.shape[1:])
  raise TypeError(
      f"Cannot adapt a {type(base).__name__}: a LoRA target must hold a"
      " `kernel` [in, out] or a Tunix Einsum's `w` [in, *out]."
  )


class LoraAdapter(nnx.Module):
  """A PEFT LoRA adapter around a frozen projection.

  `y = base(x) + reshape(((dropout(x) @ A) @ B) * scaling, x.shape[:-1] +
  out_shape)` for any leading shape of x, computed in the dtype of x, in
  the order that the float32 goldens of the precision tests pin bit for bit
  (`x @ K + b + ((dropout(x) @ A) @ B) * s` for a linear base).

  Attributes:
    base: The frozen projection, called as `base(x)`.
    in_features: The width of x.
    out_shape: The trailing output shape of `base` ((out,) for a linear
      layer, (heads, head_dim) for an Einsum `BTD,DNH->BTNH`).
    lora_a: A, float32 [in_features, rank].
    lora_b: B, float32 [rank, prod(out_shape)], zero at first.
    lora_dropout: The dropout on the adapter input.
    scaling: alpha / rank.
  """

  def __init__(self, base: nnx.Module, config: LoraConfig, *, rngs: nnx.Rngs):
    """Wraps `base`.

    Args:
      base: The frozen projection.
      config: Rank, alpha and dropout rate.
      rngs: Streams for A (`params`) and the dropout (`dropout`); both fall
        back to `default`.
    """
    in_features, out_shape = _weight_shape(base)
    self.base = base
    self.in_features = in_features
    self.out_shape = out_shape
    a_init = nn_utils.torch_linear_init(in_features)
    self.lora_a = nnx.LoRAParam(
        a_init(rngs.params(), (in_features, config.rank), jnp.float32)
    )
    self.lora_b = nnx.LoRAParam(
        jnp.zeros((config.rank, math.prod(out_shape)), jnp.float32)
    )
    self.lora_dropout = nnx.Dropout(config.dropout, rngs=rngs)
    self.scaling = config.scaling

  @property
  def shape(self) -> tuple[int, ...]:
    """The base's `shape` if it has one (Tunix's attention reads it)."""
    return self.base.shape

  def __call__(self, x: jax.Array, *, deterministic: bool) -> jax.Array:
    """Applies the projection and its adapter.

    Args:
      x: [..., in_features] input.
      deterministic: If True (evaluation), the adapter's dropout is off.

    Returns:
      [..., *out_shape] in the dtype of x.
    """
    dtype = x.dtype
    y = self.base(x).astype(dtype)
    h = self.lora_dropout(x, deterministic=deterministic)
    h = jnp.dot(
        jnp.dot(h, self.lora_a[...].astype(dtype)),
        self.lora_b[...].astype(dtype),
    )
    return y + (h * self.scaling).reshape(*x.shape[:-1], *self.out_shape)


def apply(
    module: nnx.Module, x: jax.Array, *, deterministic: bool
) -> jax.Array:
  """Calls a LoRA target site's module, adapted or not.

  Args:
    module: A projection, or the `LoraAdapter` that replaced it.
    x: Its input.
    deterministic: The evaluation switch, passed to an adapter.

  Returns:
    `module(x, deterministic=deterministic)` for an adapter, else
    `module(x)`.
  """
  if isinstance(module, LoraAdapter):
    return module(x, deterministic=deterministic)
  return module(x)


def attach_lora(
    module: nnx.Module,
    targets: Sequence[str],
    config: LoraConfig,
    *,
    rngs: nnx.Rngs,
) -> list[str]:
  """Wraps every submodule held at a target attribute in a `LoraAdapter`.

  The submodules are wrapped in graph order (`nn_utils.module_slots`), so
  the adapters draw their weights and fork their dropout streams in that
  order. A submodule held at several places, such as ALBERT's shared layer's
  projections, gets one adapter, which every place then holds (PEFT's
  count). The checks run before anything changes.

  Args:
    module: The backbone to update in place, built and loaded.
    targets: Attribute names of the projections to adapt (PEFT's
      `target_modules`), e.g. ("query", "value").
    config: Rank, alpha and dropout rate.
    rngs: Streams for A (`params`) and the dropouts (`dropout`).

  Returns:
    The replaced places' paths, e.g. "layers/0/query".

  Raises:
    ValueError: If a target names no submodule (each such target is named),
      or one already holds an adapter.
  """
  targets = tuple(targets)
  slots = nn_utils.module_slots(module, lambda key, _: key in targets)
  matched = {path[-1] for path, _, _ in slots}
  missing = [target for target in targets if target not in matched]
  if missing:
    raise ValueError(
        f"No submodule of {type(module).__name__} is held at the LoRA"
        f" targets {', '.join(map(repr, missing))}."
    )
  for path, _, child in slots:
    if isinstance(child, LoraAdapter):
      raise ValueError(
          f"{'/'.join(map(str, path))}: {path[-1]!r} already holds a LoRA"
          " adapter."
      )
  return nn_utils.replace_slots(
      slots, lambda base: LoraAdapter(base, config, rngs=rngs)
  )


def attach_training_modules(
    backbone: nnx.Module,
    targets: Sequence[str],
    config: LoraConfig | None,
    *,
    rngs: nnx.Rngs,
) -> None:
  """Gives a built and loaded backbone what training needs.

  The adapters first (`attach_lora`, when `config` is given), then the
  backbone's dropout streams (`nn_utils.attach_dropout_rngs`), then
  `backbone.lora_config = config`. Every family's `load_pretrained` ends
  with it.

  Args:
    backbone: The backbone to update in place.
    targets: Attribute names of the projections to adapt.
    config: Rank, alpha and dropout rate, or None for no adapters.
    rngs: Streams for A (`params`) and the dropouts (`dropout`).
  """
  if config is not None:
    attach_lora(backbone, targets, config, rngs=rngs)
  nn_utils.attach_dropout_rngs(backbone, rngs)
  backbone.lora_config = config


def last_layer(backbone: nnx.Module) -> tuple[str | int, ...]:
  """The path of the last layer of a backbone's layer stack.

  The GPU path's rule (`utilsLLM.last_layer`) on the NNX graph: the layer
  stack is the shallowest non-empty `nnx.List` that `nnx.iter_graph`
  yields whose items are all `nnx.Module`s of one class, its depth the
  length of its path, and the last layer is its last item. That is
  `layers/<L-1>` for every family, `backbone/layers/<L-1>` for Qwen2 and
  Llama. ALBERT's `layers` holds its one shared layer L times, and
  `nnx.iter_graph` yields that layer once, at its first path: its state
  lies under `layers/0`.

  Args:
    backbone: The backbone.

  Returns:
    The stack's path plus `len(stack) - 1`, e.g. ("layers", 1).

  Raises:
    ValueError: Naming every candidate path, sorted, when two share the
      shallowest depth, and naming the backbone's class when there is none.
  """
  stacks = {
      path: node
      for path, node in nnx.iter_graph(backbone)
      if isinstance(node, nnx.List)
      and len(node) > 0
      and all(isinstance(item, nnx.Module) for item in node)
      and len({type(item) for item in node}) == 1
  }
  if not stacks:
    raise ValueError(
        f"{type(backbone).__name__} has no layer stack: no non-empty nnx.List"
        " whose items are all nnx.Modules of one class."
    )
  depth = min(map(len, stacks))
  shallowest = sorted(path for path in stacks if len(path) == depth)
  if len(shallowest) > 1:
    raise ValueError(
        f"{type(backbone).__name__} has more than one layer stack at the"
        f" shallowest depth: {', '.join(map(repr, shallowest))}."
    )
  (path,) = shallowest
  return (*path, len(stacks[path]) - 1)


def _module_at(root: nnx.Module, path: Sequence[str | int]) -> Any:
  """The module at `path` of `root`, or None if there is none there."""
  node = root
  for key in path:
    try:
      node = node[key] if isinstance(key, int) else getattr(node, key)
    except (AttributeError, IndexError, KeyError, TypeError):
      return None
  return node if isinstance(node, nnx.Module) else None


def _trained_copy(variable: nnx.Variable) -> nn_utils.TrainableParam:
  """A frozen weight as a trained one: a float32 copy, made on the host.

  The copy carries no sharding metadata, and its array is not on a mesh, so
  it is replicated like every trained leaf (`trainer.place_on_mesh`).
  """
  value = np.asarray(jax.device_get(variable[...]), np.float32)
  return nn_utils.TrainableParam(jnp.asarray(value))


def set_llm_mode(
    backbone: nnx.Module,
    mode: str,
    *,
    # pylint: disable-next=redefined-outer-name
    last_layer: tuple[str | int, ...] | None = None,
    quantized: bool = False,
) -> list[str]:
  """Sets what of a loaded backbone trains, as the GPU path's `--llm_mode`.

  The trainer trains the `nnx.LoRAParam`s (`nn_utils.TrainableParam` is
  one); plain `nnx.Param`s stay frozen.

  * "lora": the adapters train; nothing changes.
  * "inference": nothing trains. Every `nnx.LoRAParam` of the backbone (its
    adapters) becomes a frozen `nnx.Param` that holds the same float32
    array: the adapters stay, with B = 0 the pretrained backbone, and their
    dropouts stay active in training, as on the GPU path.
  * "last": the layer at `last_layer` trains, its adapters included: the
    variables that `nnx.iter_graph` yields for the module there, matched by
    identity wherever their first path in the backbone lies (ALBERT's
    shared layer is the module at `layers/<L-1>`, its variables under
    `layers/0`). Each frozen `nnx.Param` of the layer becomes a trained
    float32 copy (`_trained_copy`), except, when `quantized`, its weight
    matrices: frozen leaves named `kernel` or `w` with two or more
    dimensions, which the GPU path's 4-bit or 8-bit model stores as
    integers. The layer's norm weights, biases and adapters train then.
    The adapters outside the layer are frozen, as under "inference".

  Each variable that changes is replaced once, on every module that holds
  it, so that what was shared stays shared. The checks come first: on an
  error nothing has changed.

  Args:
    backbone: The loaded backbone, with its adapters, updated in place.
    mode: One of `families.LLM_MODES`.
    last_layer: The path of the layer "last" trains (the function
      `last_layer`); only with "last".
    quantized: Whether the GPU path's model is quantised (`--quantification`
      4-bit or 8-bit). Only "last" reads it.

  Returns:
    The sorted, "/"-joined paths of the backbone's `nnx.LoRAParam` leaves
    after the change, at their first paths (`layers/0/...` for ALBERT's
    layer).

  Raises:
    ValueError: For a mode outside `families.LLM_MODES`, for "last" without
      `last_layer`, for a `last_layer` given with another mode, and for a
      `last_layer` that names no module of the backbone.
  """
  if mode not in families.LLM_MODES:
    raise ValueError(
        f"Unknown --llm_mode {mode!r}: the GPU path's modes are"
        f" {', '.join(families.LLM_MODES)}."
    )
  if mode == "last" and last_layer is None:
    raise ValueError(
        "--llm_mode last needs last_layer, the path of the layer it trains."
    )
  if mode != "last" and last_layer is not None:
    raise ValueError(
        f"last_layer={last_layer!r} is for --llm_mode last, not {mode!r}."
    )
  in_layer = set()
  if mode == "last":
    layer = _module_at(backbone, last_layer)
    if layer is None:
      raise ValueError(
          f"last_layer={tuple(last_layer)!r} names no module of"
          f" {type(backbone).__name__}."
      )
    in_layer = {
        id(variable)
        for _, variable in nnx.iter_graph(layer)
        if isinstance(variable, nnx.Variable)
    }
  made = {}
  if mode != "lora":
    for path, variable in nnx.iter_graph(backbone):
      if not isinstance(variable, nnx.Variable):
        continue
      if id(variable) not in in_layer:
        if isinstance(variable, nnx.LoRAParam):
          made[id(variable)] = nnx.Param(variable.get_value())
        continue
      # In the layer: its adapters keep training, its random streams stay.
      if not isinstance(variable, nnx.Param) or isinstance(
          variable, nnx.LoRAParam
      ):
        continue
      matrix = path[-1] in _WEIGHT_MATRICES and variable.ndim >= 2
      if not (quantized and matrix):
        made[id(variable)] = _trained_copy(variable)
  # Every place that holds a variable that changes, found before any change.
  holders = [
      (parent, key, made[id(child)])
      for _, parent in nnx.iter_graph(backbone)
      if isinstance(parent, nnx.Module)
      for key, child in nnx.iter_children(parent)
      if id(child) in made
  ]
  for parent, key, variable in holders:
    if isinstance(parent, nnx.List):
      parent[key] = variable
    else:
      setattr(parent, key, variable)
  return sorted(
      "/".join(map(str, path))
      for path, variable in nnx.iter_graph(backbone)
      if isinstance(variable, nnx.LoRAParam)
  )
