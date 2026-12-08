# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Pretrained checkpoints: finding, reading and strictly loading them.

Every TPU backbone but Qwen2 and Llama, which load through Tunix's loader,
gets its pretrained weights here. `load_family_backbone` runs the steps for
a family's `load_pretrained` (the family-module contract of `families`):

* `resolve`: `config.json` and the weights of a local directory or a Hugging
  Face repository at its default revision, the first of: `model.safetensors`,
  every shard of `model.safetensors.index.json`, `flax_model.msgpack`, every
  shard of `flax_model.msgpack.index.json`, `pytorch_model.bin`, every shard
  of `pytorch_model.bin.index.json`.
* `read_tensors`: the tensors of every file as NumPy arrays under PyTorch
  names. Safetensors (bfloat16 kept) and Flax msgpack are read without
  torch; a `.bin` through a lazy `torch.load(weights_only=True)`, the
  PyTorch that the GPU path's data preparation installs. (`frozen_bytes`
  gives the size of the frozen weights a checkpoint makes, from the
  safetensors headers alone.)
* `canonical_name`: a tensor's name in the family's base model, without the
  family's prefix and PEFT's wrapping.
* `build_unsharded`: the backbone built without a mesh, with random frozen
  weights only (no adapters, no dropout state), or, for a load onto a mesh,
  with their shapes and dtypes only (`abstract`), so that a split load
  never holds the whole backbone on one device; its weights may carry
  sharding annotations.
* `load_strict`: every frozen `nnx.Param` filled exactly once from the
  family's name table (`Target`s), and every checkpoint tensor either loaded
  or on the family's ignore list. A tensor that maps nowhere, a missing or a
  misshaped weight stops the load with the tensor's name, so a checkpoint of
  another layout never trains from randomly initialised layers.
* `lora.attach_training_modules`: the LoRA adapters and the dropout streams.

`--init_llm_from` then starts the loaded backbone from a PyTorch state dict,
usually a GPU run's `<prefix>_llm.pt` (`read_torch_state`,
`init_from_state`), as the GPU path loads it with
`load_state_dict(strict=False)`: frozen tensors through the family's name
table, LoRA tensors into the adapters; quantised weights, the family's
ignored tensors and names that map nowhere are skipped and reported, and
only a wrong shape stops the load.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
import math
import os
from typing import Any, NamedTuple, Protocol, TypeVar

from absl import logging
from flax import nnx
from flax import serialization
from flax import traverse_util
import huggingface_hub
from huggingface_hub import errors as hf_errors
import jax
from jax import numpy as jnp
# NumPy's bfloat16: safetensors' NumPy reader needs it for BF16 tensors, such
# as Qwen2.5's and Llama-3's.
import ml_dtypes  # noqa: F401  pylint: disable=unused-import
import numpy as np
import safetensors
from safetensors import numpy as safetensors_numpy

from sice_tpu import families
from sice_tpu import lora as lora_lib
from sice_tpu import precision

# The weight files `resolve` looks for, in order, and their formats: each
# format's single file, then its index (`_INDEX_SUFFIX`), whose shards hold
# the tensors. A format that needs no torch comes first.
_WEIGHT_FILES = (
    ("model.safetensors", "safetensors"),
    ("model.safetensors.index.json", "safetensors"),
    ("flax_model.msgpack", "msgpack"),
    ("flax_model.msgpack.index.json", "msgpack"),
    ("pytorch_model.bin", "bin"),
    ("pytorch_model.bin.index.json", "bin"),
)
_INDEX_SUFFIX = ".index.json"
# PEFT's prefix of the base model's names in a `PeftModel`'s state dict.
_PEFT_PREFIX = "base_model.model."
# The LM heads of causal-LM checkpoints, which no backbone loads
# (`frozen_bytes`).
_LM_HEAD_PREFIXES = ("lm_head.", "embed_out.")
# The safetensors dtypes of floating-point tensors ("F32", "BF16", ...).
_FLOAT_DTYPE_PREFIXES = ("F", "BF")
# PEFT's LoRA tensors under canonical names (`canonical_name`): the suffix of
# each and the `lora.LoraAdapter` weight it loads into (`init_from_state`).
_LORA_TENSORS = ((".lora_A.weight", "lora_a"), (".lora_B.weight", "lora_b"))
# The companions of a bitsandbytes 8-bit layer's int8 `<module>.weight`.
_INT8_COMPANIONS = ("SCB", "weight_format")

_C = TypeVar("_C")
_M = TypeVar("_M", bound=nnx.Module)


class CheckpointFiles(NamedTuple):
  """A checkpoint's configuration and weight files (`resolve`).

  Attributes:
    config: The parsed `config.json`.
    paths: The local paths of the weight files: one file, or the shards of an
      index in name order.
    format: "safetensors", "msgpack" (Flax) or "bin" (PyTorch).
  """

  config: dict[str, Any]
  paths: tuple[str, ...]
  format: str


class Target(NamedTuple):
  """Where a checkpoint tensor goes in a backbone built without adapters.

  Attributes:
    path: The path of a frozen `nnx.Param`: attribute names and `nnx.List`
      indices, e.g. ("layers", 0, "query", "kernel").
    transform: Takes the tensor to the parameter's layout, e.g. `np.transpose`
      from a PyTorch linear weight [out, in] to a kernel [in, out].
  """

  path: tuple[str | int, ...]
  transform: Callable[[np.ndarray], np.ndarray] = lambda a: a


class LoadReport(NamedTuple):
  """What `load_strict` did.

  Attributes:
    loaded: The number of tensors loaded, one per frozen parameter.
    ignored: The names of the tensors it ignored, sorted.
  """

  loaded: int
  ignored: tuple[str, ...]


class InitReport(NamedTuple):
  """What `init_from_state` did with a state dict.

  The names are canonical (`canonical_name`) and sorted.

  Attributes:
    loaded: The number of frozen weights written.
    adapters: The number of LoRA tensors written into the adapters (each an
      A or a B).
    quantized: The tensors skipped as quantised: integer weights and their
      bitsandbytes companions (the checkpoint's own weights stay).
    ignored: The tensors the family does not use (its `is_ignored`).
    unexpected: The tensors skipped because nothing takes them, as
      `load_state_dict(strict=False)` skips a name the model lacks.
  """

  loaded: int
  adapters: int
  quantized: tuple[str, ...]
  ignored: tuple[str, ...]
  unexpected: tuple[str, ...]


class FamilyModule(Protocol):
  """A family module's members that `load_family_backbone` reads.

  `--init_llm_from` reads them for every family (`init_from_state`).
  """

  # The prefixes of the base model's names in the family's checkpoints, e.g.
  # "bert." in a pretraining checkpoint; `canonical_name` strips them.
  CHECKPOINT_PREFIXES: tuple[str, ...]

  def name_table(self, config: Any) -> Mapping[str, Target]:
    """Canonical checkpoint names to the frozen weights of `config`'s build."""

  def is_ignored(self, name: str) -> bool:
    """Whether the family does not use the checkpoint tensor `name`."""


def resolve(model: str) -> CheckpointFiles:
  """Finds a checkpoint's configuration and weight files.

  Args:
    model: A local directory, a Hugging Face model id (its default revision,
      downloaded or read from the cache), or a key of
      `families.PAPER_BACKBONES`.

  Returns:
    The parsed `config.json` and the first weight files found:
    `model.safetensors`, every shard that `model.safetensors.index.json`
    lists, `flax_model.msgpack`, every shard that
    `flax_model.msgpack.index.json` lists, `pytorch_model.bin`, or every
    shard that `pytorch_model.bin.index.json` lists.

  Raises:
    FileNotFoundError: If the checkpoint has none of these files, a local
      directory has no `config.json`, or an index lists a missing shard
      (naming the shard and the index).
    ValueError: If the Hub gives no `config.json` for the id (an unknown id,
      or offline without it in the cache).
  """
  if os.path.isdir(model):
    config_path = os.path.join(model, "config.json")
    if not os.path.isfile(config_path):
      raise FileNotFoundError(f"{model} has no config.json.")

    def fetch(name: str) -> str | None:
      path = os.path.join(model, name)
      return path if os.path.isfile(path) else None

  else:
    repo_id = families.PAPER_BACKBONES.get(model, model)
    config_path = _hub_config(repo_id)

    def fetch(name: str) -> str | None:
      try:
        return huggingface_hub.hf_hub_download(repo_id, name)
      except hf_errors.EntryNotFoundError:
        logging.info("%s has no %s.", repo_id, name)
        return None

  with open(config_path, encoding="utf-8") as f:
    config = json.load(f)
  for name, fmt in _WEIGHT_FILES:
    path = fetch(name)
    if path is None:
      continue
    if not name.endswith(_INDEX_SUFFIX):
      return CheckpointFiles(config, (path,), fmt)
    with open(path, encoding="utf-8") as f:
      shards = sorted(set(json.load(f)["weight_map"].values()))
    paths = []
    for shard in shards:
      shard_path = fetch(shard)
      if shard_path is None:
        raise FileNotFoundError(f"{model} has no {shard}, which {name} lists.")
      paths.append(shard_path)
    return CheckpointFiles(config, tuple(paths), fmt)
  raise FileNotFoundError(
      f"{model} has none of {', '.join(name for name, _ in _WEIGHT_FILES)}."
  )


def _hub_config(repo_id: str) -> str:
  """The local path of a Hub repository's `config.json`."""
  try:
    return huggingface_hub.hf_hub_download(repo_id, "config.json")
  except (
      hf_errors.HfHubHTTPError,
      hf_errors.HFValidationError,
      hf_errors.LocalEntryNotFoundError,
  ) as e:
    raise ValueError(
        f"Cannot fetch config.json of {repo_id!r} ({type(e).__name__}). The"
        f" backbone must be one of {sorted(families.PAPER_BACKBONES)}, a"
        " Hugging Face model id, or a local directory with config.json and"
        f" one of {[name for name, _ in _WEIGHT_FILES]}."
    ) from e


def read_tensors(files: CheckpointFiles) -> dict[str, np.ndarray]:
  """Reads a checkpoint's tensors under their PyTorch names.

  Every file of `files.paths` is read: the one weight file, or every shard
  of an index.

  Args:
    files: The checkpoint (`resolve`).

  Returns:
    The tensors of all the files: safetensors' in their stored dtypes
    (bfloat16 included); Flax msgpack's renamed to PyTorch names, kernels
    transposed to PyTorch's [out, in] (each shard renamed on its own: the
    names are renamed leaf by leaf); a `.bin`'s as float32.

  Raises:
    ValueError: If two shards hold the same tensor, or for another format.
  """
  tensors: dict[str, np.ndarray] = {}
  if files.format == "safetensors":
    for path in files.paths:
      _merge_shard(tensors, safetensors_numpy.load_file(path), path)
    return tensors
  if files.format == "msgpack":
    for path in files.paths:
      with open(path, "rb") as f:
        tree = serialization.msgpack_restore(f.read())
      _merge_shard(tensors, _flax_to_torch_names(tree), path)
    return tensors
  if files.format == "bin":
    import torch  # pylint: disable=g-import-not-at-top

    for path in files.paths:
      state = torch.load(path, map_location="cpu", weights_only=True)
      shard = {name: tensor.float().numpy() for name, tensor in state.items()}
      _merge_shard(tensors, shard, path)
    return tensors
  raise ValueError(f"Unknown checkpoint format {files.format!r}.")


def _merge_shard(
    tensors: dict[str, np.ndarray], shard: Mapping[str, np.ndarray], path: str
) -> None:
  """Adds the tensors of the shard at `path` to `tensors`, in place.

  Raises:
    ValueError: Naming the tensor and `path`, if `tensors` already holds one
      of the shard's names.
  """
  for name, array in shard.items():
    if name in tensors:
      raise ValueError(f"Tensor {name!r} is in two shards, one {path}.")
    tensors[name] = array


def read_torch_state(path: str) -> dict[str, Any]:
  """Reads a PyTorch state dict, such as a GPU run's `<prefix>_llm.pt`.

  `torch.load(path, map_location="cpu", weights_only=True)`, through a lazy
  import of the PyTorch that the GPU path's data preparation installs
  (`train.py` loads it with `weights_only=False`; every state dict
  `train.py` saves reads the same either way). Floating-point tensors become
  float32 arrays; other tensors keep their dtype, so that the integer
  weights of a 4-bit or 8-bit model mark themselves as quantised
  (`init_from_state`). Any other value is kept as it is.

  Args:
    path: The file.

  Returns:
    The state dict's entries in its order: NumPy arrays for its tensors.

  Raises:
    ValueError: Naming `path`, if the file holds no mapping.
  """
  import torch  # pylint: disable=g-import-not-at-top

  state = torch.load(path, map_location="cpu", weights_only=True)
  if not isinstance(state, Mapping):
    raise ValueError(
        f"{path} holds a {type(state).__name__}, not a state dict (a mapping"
        " of names to tensors)."
    )
  tensors = {}
  for name, value in state.items():
    if isinstance(value, torch.Tensor):
      value = (
          value.float().numpy() if value.is_floating_point() else value.numpy()
      )
    tensors[name] = value
  return tensors


def frozen_bytes(files: CheckpointFiles, dtype: jax.typing.DTypeLike) -> int:
  """The size of the frozen weights a checkpoint gives, stored in `dtype`.

  The element count of the checkpoint's floating-point tensors, other than
  an LM head's (`lm_head.*`, `embed_out.*`: no backbone loads one), times
  the size of `dtype`, whatever dtype the checkpoint stores. Safetensors
  files (every shard of an index) are read from their headers alone; msgpack
  and `.bin` files (also every shard of an index) through `read_tensors`,
  which gives a `.bin`'s every tensor as float32, so that a `.bin`'s integer
  and boolean buffers count too.

  Args:
    files: The checkpoint (`resolve`).
    dtype: The dtype of the frozen weights, e.g. bfloat16.

  Returns:
    The size in bytes.

  Raises:
    ValueError: From `read_tensors`.
  """
  shapes = []
  if files.format == "safetensors":
    for path in files.paths:
      with safetensors.safe_open(path, framework="numpy") as f:
        for name in f.keys():
          tensor = f.get_slice(name)
          if not name.startswith(_LM_HEAD_PREFIXES) and (
              tensor.get_dtype().startswith(_FLOAT_DTYPE_PREFIXES)
          ):
            shapes.append(tensor.get_shape())
  else:
    shapes = [
        array.shape
        for name, array in read_tensors(files).items()
        if not name.startswith(_LM_HEAD_PREFIXES)
        and jnp.issubdtype(array.dtype, jnp.floating)
    ]
  return sum(math.prod(shape) for shape in shapes) * jnp.dtype(dtype).itemsize


def _flax_to_torch_names(tree: Mapping[str, Any]) -> dict[str, np.ndarray]:
  """Renames a Hugging Face Flax parameter tree to PyTorch names."""
  out = {}
  for name, value in traverse_util.flatten_dict(tree, sep=".").items():
    prefix, _, leaf = name.rpartition(".")
    value = np.asarray(value)
    if leaf == "kernel":
      if value.ndim != 2:
        raise ValueError(f"Expected a 2-D kernel at {name!r}.")
      out[f"{prefix}.weight"] = value.T
    elif leaf in ("embedding", "scale"):
      out[f"{prefix}.weight"] = value
    else:
      out[name] = value
  return out


def canonical_name(name: str, prefixes: Sequence[str]) -> str:
  """A checkpoint tensor's name in the family's base model.

  Strips PEFT's `base_model.model.`, then the first of `prefixes` the name
  starts with and PEFT's `.base_layer.` infix, and turns PEFT's
  `.lora_A.default.` and `.lora_B.default.` into `.lora_A.` and `.lora_B.`.

  Args:
    name: The checkpoint's name.
    prefixes: The family's `CHECKPOINT_PREFIXES`.

  Returns:
    The canonical name.
  """
  name = name.removeprefix(_PEFT_PREFIX)
  for prefix in prefixes:
    if name.startswith(prefix):
      name = name[len(prefix) :]
      break
  name = name.replace(".base_layer.", ".")
  name = name.replace(".lora_A.default.", ".lora_A.")
  return name.replace(".lora_B.default.", ".lora_B.")


def _is_frozen(node: Any) -> bool:
  return isinstance(node, nnx.Param) and not isinstance(node, nnx.LoRAParam)


def node_at(root: nnx.Module, path: Sequence[str | int]) -> Any:
  """The node at `path` of `root`, through the LoRA adapters on the way.

  Follows `path` by attribute (a name) and item (an index) access. At a
  `lora.LoraAdapter` whose next element is not one of its attributes, it
  enters the adapter's `base`, the projection it replaced, so that a path of
  the backbone built without adapters (`Target.path`) finds its frozen leaf
  in the adapted backbone.

  Args:
    root: The module, e.g. a backbone with its adapters.
    path: Attribute names and `nnx.List` indices, e.g. ("layers", 0,
      "query", "kernel").

  Returns:
    The node: for that path the query's frozen kernel (an `nnx.Param`), and
    for ("layers", 0, "query") its adapter.

  Raises:
    AttributeError, IndexError, KeyError or TypeError: If `root` has no node
      at `path`.
  """
  node = root
  for key in path:
    if isinstance(node, lora_lib.LoraAdapter) and not (
        isinstance(key, str) and hasattr(node, key)
    ):
      node = node.base
    node = node[key] if isinstance(key, int) else getattr(node, key)
  return node


def _node_at(module: nnx.Module, path: Sequence[str | int]) -> Any:
  """The node at `path` of `module` (`node_at`), or None if it has none."""
  try:
    return node_at(module, path)
  except (AttributeError, IndexError, KeyError, TypeError):
    return None


def _path_text(path: Sequence[str | int]) -> str:
  return "/".join(map(str, path))


def _sharding(
    variable: nnx.Variable, mesh: jax.sharding.Mesh
) -> jax.sharding.NamedSharding:
  """A variable's sharding on `mesh` by its annotation; none: replicated."""
  return nnx.get_named_sharding(variable, mesh).get_value()


def _place(module: nnx.Module, mesh: jax.sharding.Mesh) -> None:
  """Puts every leaf of `module` that is not yet on `mesh` there."""
  for _, variable in nnx.iter_graph(module):
    if isinstance(variable, nnx.Variable):
      sharding = _sharding(variable, mesh)
      value = variable.get_value()
      if getattr(value, "sharding", None) != sharding:
        variable.set_value(jax.device_put(value, sharding))


def load_strict(
    module: nnx.Module,
    tensors: Mapping[str, np.ndarray],
    table: Mapping[str, Target],
    *,
    ignore: Callable[[str], bool],
    dtype: jax.typing.DTypeLike,
    mesh: jax.sharding.Mesh | None = None,
) -> LoadReport:
  """Fills every frozen weight of a backbone from a checkpoint, strictly.

  A tensor in `table` loads into its target, transformed and cast to
  `dtype`; a tensor not in `table` is ignored when `ignore(name)` holds and
  refused otherwise. Every frozen `nnx.Param` of `module` (not an
  `nnx.LoRAParam`) must be filled exactly once. Nothing changes unless every
  check passes. One log line gives the number of tensors loaded and the
  names of those ignored.

  Args:
    module: The backbone, built with random frozen weights or without arrays
      (`build_unsharded`), in place.
    tensors: The checkpoint's tensors under canonical names
      (`canonical_name`).
    table: Canonical names to the targets of `module`'s frozen weights.
    ignore: Whether a tensor the table does not hold is one the family does
      not use (pretraining heads, buffers).
    dtype: The dtype of the frozen weights (the precision policy's
      `frozen_param_dtype`).
    mesh: If given, each leaf of `module` is placed on it by its sharding
      annotation (`nnx.get_named_sharding`), replicated without one; a
      loaded tensor goes there from the host.

  Returns:
    The tensors loaded and ignored.

  Raises:
    ValueError: Naming the tensor (`!r`) for a tensor that is neither in
      `table` nor ignored, a target that is not a frozen `nnx.Param` of
      `module`, two tensors with one target, and a shape that differs from
      its parameter's after the transform; naming each frozen parameter
      that no tensor fills, by its table name or else its path; naming the
      path of each other variable built without an array
      (`build_unsharded(abstract=True)`) that no tensor fills.
  """
  dtype = jnp.dtype(dtype)
  owner = type(module).__name__
  frozen = {
      id(node): path
      for path, node in nnx.iter_graph(module)
      if _is_frozen(node)
  }
  fills: list[tuple[nnx.Variable, np.ndarray]] = []
  filled_by: dict[int, str] = {}
  ignored = []
  for name, array in tensors.items():
    target = table.get(name)
    if target is None:
      if not ignore(name):
        raise ValueError(
            f"Checkpoint tensor {name!r} matches no weight of {owner}, and"
            f" {owner} does not ignore it."
        )
      ignored.append(name)
      continue
    variable = _node_at(module, target.path)
    path = _path_text(target.path)
    if id(variable) not in frozen:
      found = "nothing" if variable is None else f"a {type(variable).__name__}"
      raise ValueError(
          f"Checkpoint tensor {name!r} maps to {path}, which holds {found},"
          f" not a frozen nnx.Param of {owner}."
      )
    if id(variable) in filled_by:
      raise ValueError(
          f"Checkpoint tensor {name!r} maps to {path}, which"
          f" {filled_by[id(variable)]!r} fills."
      )
    value = target.transform(np.asarray(array))
    if value.shape != variable.shape:
      raise ValueError(
          f"Checkpoint tensor {name!r} has shape {np.shape(array)},"
          f" {value.shape} in {owner}'s layout, and {path} has"
          f" {variable.shape}."
      )
    filled_by[id(variable)] = name
    fills.append((variable, value))
  if len(filled_by) < len(frozen):
    names = {}
    for name, target in table.items():
      names.setdefault(id(_node_at(module, target.path)), name)
    missing = [
        names.get(key, _path_text(path))
        for key, path in frozen.items()
        if key not in filled_by
    ]
    raise ValueError(
        f"The checkpoint has no tensor for {len(missing)} frozen weights of"
        f" {owner}: {', '.join(map(repr, missing))}."
    )
  abstract = [
      _path_text(path)
      for path, node in nnx.iter_graph(module)
      if isinstance(node, nnx.Variable)
      and isinstance(node.get_value(), jax.ShapeDtypeStruct)
      and id(node) not in filled_by
  ]
  if abstract:
    raise ValueError(
        f"{owner} was built without arrays (build_unsharded(abstract=True)),"
        f" and the checkpoint fills none of {', '.join(abstract)}."
    )
  for variable, value in fills:
    host = np.asarray(value, dtype)
    variable.set_value(
        jnp.asarray(host)
        if mesh is None
        else jax.device_put(host, _sharding(variable, mesh))
    )
  if mesh is not None:
    _place(module, mesh)
  ignored.sort()
  logging.info(
      "Loaded %d checkpoint tensors into %s; ignored %d: %s.",
      len(fills),
      owner,
      len(ignored),
      ", ".join(ignored) or "none",
  )
  return LoadReport(loaded=len(fills), ignored=tuple(ignored))


def build_unsharded(factory: Callable[[], _M], *, abstract: bool = False) -> _M:
  """Builds a module without a mesh, its sharding annotations kept.

  Flax shards an annotated weight as it is created (eager sharding), which
  needs a mesh. Importing Tunix turns that off for the whole process; this
  turns it off for the build alone, so a module builds the same whether or
  not Tunix was imported. `load_strict` places the weights on a mesh by
  their annotations.

  Args:
    factory: Builds the module.
    abstract: Build the weights' shapes and dtypes only (`nnx.eval_shape`:
      every leaf a `jax.ShapeDtypeStruct`, no array on any device), for a
      load that puts every weight on a mesh from the host (`load_strict`).

  Returns:
    The module.
  """
  with nnx.use_eager_sharding(False):
    return nnx.eval_shape(factory) if abstract else factory()


def load_family_backbone(
    family: FamilyModule,
    model: str,
    *,
    config_from_hf: Callable[[Mapping[str, Any]], _C],
    build: Callable[[_C, nnx.Rngs], _M],
    lora_targets: Sequence[str],
    lora: lora_lib.LoraConfig | None,
    rngs: nnx.Rngs,
    policy: precision.Policy,
    mesh: jax.sharding.Mesh | None = None,
) -> _M:
  """Builds a family's backbone, loads its checkpoint and attaches adapters.

  A family module's `load_pretrained` (the contract of `families`) checks its
  own options, then calls this:

  1. `resolve(model)` and `config_from_hf` of its `config.json`;
  2. `read_tensors`, the names through `canonical_name` with
     `family.CHECKPOINT_PREFIXES`;
  3. `build(config, nnx.Rngs(0))` under `build_unsharded`: the frozen
     weights only. Without `mesh` they are random draws of a stream of their
     own that the load overwrites, so that `rngs` feeds only the adapters
     and the dropouts, whatever the backbone's size. With `mesh` (a split
     load, or the replicated load of a family that places its weights on
     the run's mesh) the build is abstract (`build_unsharded(abstract=True)`):
     no random weights are made, and step 4 puts each weight on the mesh
     from the host, so that a split load never holds the whole backbone on
     one device;
  4. `load_strict` with `family.name_table(config)`, `family.is_ignored`, the
     policy's `frozen_param_dtype` and `mesh`;
  5. `lora.attach_training_modules(backbone, lora_targets, lora,
     rngs=rngs)`: each adapter draws its A and forks its dropout stream from
     `rngs`, in graph order, then the backbone's dropouts fork theirs;
  6. with `mesh`, the adapters and the dropout streams go on it too,
     replicated.

  For example, `bert.load_pretrained`:

      return loader.load_family_backbone(
          sys.modules[__name__], model,
          config_from_hf=BertConfig.from_hf_config,
          build=lambda config, weight_rngs: BertEncoder(
              config, rngs=weight_rngs, remat=remat, policy=policy),
          lora_targets=LORA_TARGETS, lora=lora, rngs=rngs, policy=policy,
          mesh=mesh)

  Args:
    family: The family module (from inside it, `sys.modules[__name__]`),
      with `CHECKPOINT_PREFIXES`, `name_table` and `is_ignored`.
    model: A local directory, a Hugging Face model id or a key of
      `families.PAPER_BACKBONES` (`resolve`).
    config_from_hf: The family's architecture from the parsed
      `config.json`, e.g. `BertConfig.from_hf_config`.
    build: Builds the backbone from that architecture with random frozen
      weights drawn from the given streams, without adapters and with
      dropouts that hold no RNG state (`nnx.Dropout(rate)`); it fixes
      `remat`, the policy and any mesh the forward needs.
    lora_targets: The attribute names of the projections that get adapters
      (`families.Family.lora_targets`).
    lora: The adapters' configuration, or None for none.
    rngs: Streams for the adapters' A (`params`) and the dropouts
      (`dropout`); both fall back to `default`.
    policy: The run's precision policy.
    mesh: If given, the backbone is placed on it: each frozen weight by its
      sharding annotation, replicated without one (`load_strict`), the
      adapters and the dropout streams replicated. A family whose weights
      carry `fsdp` annotations passes it only to split them
      (`shard_weights`).

  Returns:
    The backbone: frozen weights `nnx.Param`, adapters `nnx.LoRAParam`.

  Raises:
    ValueError: From `resolve`, from `load_strict`, or if two checkpoint
      tensors have one canonical name.
  """
  files = resolve(model)
  config = config_from_hf(files.config)
  tensors, sources = {}, {}
  for name, array in read_tensors(files).items():
    canonical = canonical_name(name, family.CHECKPOINT_PREFIXES)
    if canonical in sources:
      raise ValueError(
          f"Checkpoint tensors {sources[canonical]!r} and {name!r} are both"
          f" {canonical!r} without their prefixes."
      )
    sources[canonical] = name
    tensors[canonical] = array
  backbone = build_unsharded(
      lambda: build(config, nnx.Rngs(0)), abstract=mesh is not None
  )
  logging.info(
      "Loading %s from %s.", type(backbone).__name__, ", ".join(files.paths)
  )
  load_strict(
      backbone,
      tensors,
      family.name_table(config),
      ignore=family.is_ignored,
      dtype=policy.frozen_param_dtype,
      mesh=mesh,
  )
  lora_lib.attach_training_modules(backbone, lora_targets, lora, rngs=rngs)
  if mesh is not None:
    _place(backbone, mesh)
  return backbone


def _is_array(value: Any, kind: type[np.generic]) -> bool:
  """Whether `value` is a NumPy array of a dtype of `kind`.

  `kind` is `jnp.floating` (bfloat16 included) or `jnp.integer`.
  """
  return isinstance(value, np.ndarray) and jnp.issubdtype(value.dtype, kind)


def _adapter_weight(
    backbone: nnx.Module, name: str, table: Mapping[str, Target]
) -> tuple[nnx.Variable, tuple[str | int, ...]] | None:
  """The adapter weight that a canonical LoRA tensor name loads into.

  `<m>.lora_A.weight` and `<m>.lora_B.weight` load into the A and B of the
  `lora.LoraAdapter` that holds the frozen `<m>.weight` of `table`.

  Returns:
    The weight and its path, or None if `name` is no such tensor or no
    adapter holds `<m>.weight`.
  """
  for suffix, attribute in _LORA_TENSORS:
    if name.endswith(suffix):
      target = table.get(name.removesuffix(suffix) + ".weight")
      if target is None:
        return None
      path = target.path[:-1]
      adapter = node_at(backbone, path)
      if not isinstance(adapter, lora_lib.LoraAdapter):
        return None
      return getattr(adapter, attribute), (*path, attribute)
  return None


def _is_quantized(
    name: str,
    value: Any,
    table: Mapping[str, Target],
    arrays: Mapping[str, Any],
) -> bool:
  """Whether a canonical name is a quantised weight or a companion of one.

  An integer array at a name of `table`; a name that extends one with `.`
  (bitsandbytes 4-bit's `.absmax`, `.quant_map` and `.quant_state.*`);
  `<m>.SCB` or `<m>.weight_format` when `<m>.weight` is a name of `table`
  whose array in `arrays` is an integer one (bitsandbytes 8-bit).
  """
  if name in table:
    return _is_array(value, jnp.integer)
  if any(name[:i] in table for i, c in enumerate(name) if c == "."):
    return True
  module, _, suffix = name.rpartition(".")
  weight = f"{module}.weight"
  return (
      suffix in _INT8_COMPANIONS
      and weight in table
      and _is_array(arrays.get(weight), jnp.integer)
  )


def _in_layout(
    name: str,
    array: np.ndarray,
    transform: Callable[[np.ndarray], np.ndarray],
    variable: nnx.Variable,
    path: Sequence[str | int],
    owner: str,
) -> np.ndarray:
  """A state dict tensor in its leaf's layout; refuses another shape."""
  try:
    value = np.asarray(transform(array))
  except ValueError as e:  # E.g. a Tunix reshape of an array of another size.
    raise ValueError(
        f"State dict tensor {name!r} has shape {array.shape}, which does not"
        f" fit {_path_text(path)} of {owner}, of shape {variable.shape}: {e}"
    ) from e
  if value.shape != variable.shape:
    raise ValueError(
        f"State dict tensor {name!r} has shape {array.shape},"
        f" {value.shape} in {owner}'s layout, and {_path_text(path)} has"
        f" {variable.shape}."
    )
  return value


def init_from_state(
    backbone: nnx.Module,
    tensors: Mapping[str, Any],
    *,
    prefixes: Sequence[str],
    table: Mapping[str, Target],
    ignore: Callable[[str], bool],
    dtype: jax.typing.DTypeLike,
) -> InitReport:
  """Starts a loaded backbone from a state dict (`--init_llm_from`).

  The GPU path loads the state dict into its PEFT model with
  `load_state_dict(strict=False)`; this loads it into the TPU backbone
  through the family's names. Each name goes through `canonical_name(name,
  prefixes)` and is handled by the first of these cases that applies:

  1. `<m>.lora_A.weight` or `<m>.lora_B.weight`, an array, where `<m>.weight`
     is a name of `table` and a `lora.LoraAdapter` holds it: PEFT's A
     [rank, in] goes in as the adapter's `lora_a` = A.T and B [out, rank] as
     its `lora_b` = B.T ([rank, prod(out_shape)]), in float32.
  2. A name outside `table` that the family ignores (`ignore`; as in
     `load_strict`, the table comes first): reported as ignored.
  3. A name of `table` with a floating-point array: its target's
     `transform` of it, cast to `dtype`, goes into the frozen leaf at the
     target's path (`node_at`), with the sharding of the array it replaces.
  4. Quantised, reported and skipped, so that the checkpoint's weight stays:
     an integer array at a name of `table`; a name that extends one with `.`
     (bitsandbytes 4-bit's `.absmax`, `.quant_map` and `.quant_state.*`);
     `<m>.SCB` or `<m>.weight_format` when `<m>.weight` is a name of `table`
     whose array (by canonical name) is an integer one (bitsandbytes 8-bit).
  5. Anything else, reported as unexpected and skipped, as
     `load_state_dict(strict=False)` skips a name the model lacks: an
     unknown name, an adapter tensor where the backbone has no adapter, a
     value that is not an array.

  A shape that differs from its leaf's after the transform, in case 1 or 3,
  is the one refusal, as torch's `load_state_dict` refuses a size mismatch
  even with `strict=False`; nothing is written unless every shape fits. Run
  it before `lora.set_llm_mode`, so that a mode's trained copies and frozen
  adapters start from the state dict.

  Args:
    backbone: The loaded backbone with its adapters, updated in place.
    tensors: The state dict's entries (`read_torch_state`), under the
      family's checkpoint names, with or without PEFT's wrapping.
    prefixes: The family's `CHECKPOINT_PREFIXES`.
    table: The family's `name_table` of the backbone's configuration.
    ignore: The family's `is_ignored`.
    dtype: The dtype of the frozen weights (the precision policy's
      `frozen_param_dtype`).

  Returns:
    What was written and what was skipped. A state dict that writes nothing
    gives `loaded == adapters == 0`.

  Raises:
    ValueError: Naming the tensor (its canonical name, `!r`), its shape and
      its leaf's, for a shape that differs in case 1 or 3.
  """
  dtype = jnp.dtype(dtype)
  owner = type(backbone).__name__
  named = [(canonical_name(n, prefixes), v) for n, v in tensors.items()]
  arrays = dict(named)
  writes: list[tuple[nnx.Variable, np.ndarray, jnp.dtype]] = []
  loaded = adapters = 0
  quantized, ignored, unexpected = [], [], []
  for name, value in named:
    target = table.get(name)
    adapter = (
        _adapter_weight(backbone, name, table)
        if isinstance(value, np.ndarray)
        else None
    )
    if adapter is not None:
      variable, path = adapter
      layout = _in_layout(name, value, np.transpose, variable, path, owner)
      writes.append((variable, layout, jnp.dtype(jnp.float32)))
      adapters += 1
    elif target is None and ignore(name):
      ignored.append(name)
    elif target is not None and _is_array(value, jnp.floating):
      variable = node_at(backbone, target.path)
      layout = _in_layout(
          name, value, target.transform, variable, target.path, owner
      )
      writes.append((variable, layout, dtype))
      loaded += 1
    elif _is_quantized(name, value, table, arrays):
      quantized.append(name)
    else:
      unexpected.append(name)
  for variable, value, value_dtype in writes:
    variable[...] = jax.device_put(
        np.asarray(value, value_dtype), variable[...].sharding
    )
  return InitReport(
      loaded=loaded,
      adapters=adapters,
      quantized=tuple(sorted(quantized)),
      ignored=tuple(sorted(ignored)),
      unexpected=tuple(sorted(unexpected)),
  )
