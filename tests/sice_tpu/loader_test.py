# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for the strict checkpoint loader (`loader.py`).

Checkpoints are written into temporary directories: `config.json` and the
weights as one safetensors file, a Flax `flax_model.msgpack` or a PyTorch
`.bin`, or as the shards of any of the three with their index. A tiny OPT
checkpoint (`tiny_hf`) loads from Flax and from PyTorch shards. The strict
load fills a tiny module through a hand-written name table, and a tiny BERT
checkpoint whose tensors were renamed or dropped. Building an annotated
module runs in a fresh process, which has not imported Tunix, and so does
the split load of the shardable families, on 4 CPU devices (slow).
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
import pathlib
import re
import subprocess
import sys
from typing import Any

from flax import nnx
from flax import serialization
from jax import numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from safetensors import numpy as safetensors_numpy

import hf_parity
import sice_testing
from sice_tpu import bert
from sice_tpu import loader
from sice_tpu import nn_utils
from sice_tpu import opt
from sice_tpu import precision
import tiny_hf

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_EXPERIMENTS = os.path.join(_ROOT, "experiments")
_SHARDS = (
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
)
_INDEX = "model.safetensors.index.json"
# Hugging Face's sharded Flax and PyTorch weights (facebook/opt-6.7b has both
# and no safetensors): an index and the shards it lists.
_FLAX_SHARDS = (
    "flax_model-00001-of-00002.msgpack",
    "flax_model-00002-of-00002.msgpack",
)
_FLAX_INDEX = "flax_model.msgpack.index.json"
_BIN_SHARDS = (
    "pytorch_model-00001-of-00002.bin",
    "pytorch_model-00002-of-00002.bin",
)
_BIN_INDEX = "pytorch_model.bin.index.json"


def _config(directory: pathlib.Path) -> None:
  (directory / "config.json").write_text(json.dumps({"model_type": "bert"}))


def _write_index(
    directory: pathlib.Path,
    index: str,
    shards: Sequence[str],
    names: Sequence[Sequence[str]],
) -> None:
  """Writes an index whose weight map puts each of `names[i]` in `shards[i]`."""
  weight_map = {}
  for shard, part in zip(shards, names, strict=True):
    weight_map.update(dict.fromkeys(part, shard))
  (directory / index).write_text(
      json.dumps({"metadata": {}, "weight_map": weight_map})
  )


def _write(directory: pathlib.Path, tensors: Any, fmt: str) -> None:
  """Writes `config.json` ({"model_type": "bert"}) and the weight file(s).

  Args:
    directory: The checkpoint directory.
    tensors: The tensors; for "sharded", one mapping per shard.
    fmt: "safetensors" (`model.safetensors`) or "sharded" (two shards and
      their index).
  """
  _config(directory)
  if fmt == "safetensors":
    safetensors_numpy.save_file(tensors, str(directory / "model.safetensors"))
    return
  for shard, part in zip(_SHARDS, tensors, strict=True):
    safetensors_numpy.save_file(part, str(directory / shard))
  _write_index(directory, _INDEX, _SHARDS, tensors)


def test_resolve_order(tmp_path):
  # Every format present (empty weight files, valid two-shard indexes); the
  # winner is removed after each round.
  _config(tmp_path)
  for index, shards in (
      (_INDEX, _SHARDS),
      (_FLAX_INDEX, _FLAX_SHARDS),
      (_BIN_INDEX, _BIN_SHARDS),
  ):
    _write_index(tmp_path, index, shards, (["a"], ["b"]))
    for shard in shards:
      (tmp_path / shard).touch()
  for name in ("model.safetensors", "flax_model.msgpack", "pytorch_model.bin"):
    (tmp_path / name).touch()
  for winner, expected in (
      ("model.safetensors", ("safetensors", ["model.safetensors"])),
      (_INDEX, ("safetensors", list(_SHARDS))),
      ("flax_model.msgpack", ("msgpack", ["flax_model.msgpack"])),
      (_FLAX_INDEX, ("msgpack", list(_FLAX_SHARDS))),
      ("pytorch_model.bin", ("bin", ["pytorch_model.bin"])),
      (_BIN_INDEX, ("bin", list(_BIN_SHARDS))),
  ):
    files = loader.resolve(str(tmp_path))
    assert files.config == {"model_type": "bert"}
    found = (files.format, [os.path.basename(p) for p in files.paths])
    assert found == expected, f"expected {winner} to win"
    (tmp_path / winner).unlink()
  with pytest.raises(
      FileNotFoundError, match=r"pytorch_model\.bin\.index\.json\.$"
  ):
    loader.resolve(str(tmp_path))


@pytest.mark.parametrize(
    "index,shards",
    [(_INDEX, _SHARDS), (_FLAX_INDEX, _FLAX_SHARDS), (_BIN_INDEX, _BIN_SHARDS)],
    ids=["safetensors", "msgpack", "bin"],
)
def test_missing_shard_names_its_index(index, shards, tmp_path):
  _config(tmp_path)
  _write_index(tmp_path, index, shards, (["a"], ["b"]))
  (tmp_path / shards[0]).touch()
  with pytest.raises(
      FileNotFoundError,
      match=re.escape(f"{tmp_path} has no {shards[1]}, which {index} lists."),
  ):
    loader.resolve(str(tmp_path))


def test_reads_bf16_safetensors(tmp_path):
  _write(
      tmp_path,
      {"w": np.array([1.5, -2.0, 3.25], ml_dtypes.bfloat16)},
      "safetensors",
  )
  w = loader.read_tensors(loader.resolve(str(tmp_path)))["w"]
  assert w.dtype == ml_dtypes.bfloat16
  assert w.astype(np.float32).tolist() == [1.5, -2.0, 3.25]


def test_reads_sharded_index(tmp_path):
  _write(
      tmp_path,
      [
          {"a": np.array([1, 2], np.float32)},
          {"b": np.array([[3]], np.float32)},
      ],
      "sharded",
  )
  tensors = loader.read_tensors(loader.resolve(str(tmp_path)))
  assert {k: v.tolist() for k, v in tensors.items()} == {
      "a": [1.0, 2.0],
      "b": [[3.0]],
  }


def test_reads_bin_with_torch(tmp_path):
  torch = pytest.importorskip("torch")
  _config(tmp_path)
  torch.save(
      {"w": torch.tensor([1.5, -2.0], dtype=torch.float16)},
      tmp_path / "pytorch_model.bin",
  )
  w = loader.read_tensors(loader.resolve(str(tmp_path)))["w"]
  assert w.dtype == np.float32 and w.tolist() == [1.5, -2.0]


def test_reads_sharded_bin(tmp_path):
  torch = pytest.importorskip("torch")
  _config(tmp_path)
  parts = (
      {"a": torch.tensor([1.5, -2.0], dtype=torch.float16)},
      {"b": torch.tensor([[3.0]], dtype=torch.bfloat16)},
  )
  for shard, part in zip(_BIN_SHARDS, parts, strict=True):
    torch.save(part, tmp_path / shard)
  _write_index(tmp_path, _BIN_INDEX, _BIN_SHARDS, parts)
  tensors = loader.read_tensors(loader.resolve(str(tmp_path)))
  assert {k: (v.dtype, v.tolist()) for k, v in tensors.items()} == {
      "a": (np.float32, [1.5, -2.0]),
      "b": (np.float32, [[3.0]]),
  }
  # The second shard also holds "a".
  torch.save({**parts[1], "a": torch.zeros(2)}, tmp_path / _BIN_SHARDS[1])
  with pytest.raises(ValueError, match="'a' is in two shards"):
    loader.read_tensors(loader.resolve(str(tmp_path)))


def test_reads_sharded_msgpack(tmp_path):
  _config(tmp_path)
  kernel = np.arange(6, dtype=np.float32).reshape(2, 3)
  bias = np.ones(3, np.float32)
  table = np.full((4, 2), 0.5, np.float32)
  parts = (
      {"encoder": {"dense": {"kernel": kernel, "bias": bias}}},
      {"embeddings": {"word_embeddings": {"embedding": table}}},
  )
  for shard, part in zip(_FLAX_SHARDS, parts, strict=True):
    (tmp_path / shard).write_bytes(serialization.msgpack_serialize(part))
  # Hugging Face's Flax indexes join the tree's keys with "/".
  _write_index(
      tmp_path,
      _FLAX_INDEX,
      _FLAX_SHARDS,
      (
          ["encoder/dense/kernel", "encoder/dense/bias"],
          ["embeddings/word_embeddings/embedding"],
      ),
  )
  tensors = loader.read_tensors(loader.resolve(str(tmp_path)))
  assert sorted(tensors) == [
      "embeddings.word_embeddings.weight",
      "encoder.dense.bias",
      "encoder.dense.weight",
  ]
  np.testing.assert_array_equal(tensors["encoder.dense.weight"], kernel.T)
  np.testing.assert_array_equal(tensors["encoder.dense.bias"], bias)
  np.testing.assert_array_equal(
      tensors["embeddings.word_embeddings.weight"], table
  )
  # The second shard also holds the dense layer's kernel.
  (tmp_path / _FLAX_SHARDS[1]).write_bytes(
      serialization.msgpack_serialize(
          {**parts[1], "encoder": {"dense": {"kernel": kernel}}}
      )
  )
  with pytest.raises(ValueError, match="'encoder.dense.weight' is in two"):
    loader.read_tensors(loader.resolve(str(tmp_path)))


def _opt_frozen_leaves(ckpt: pathlib.Path) -> dict[Any, np.ndarray]:
  """The frozen weights of `opt.load_pretrained` of a checkpoint, by path."""
  encoder = opt.load_pretrained(
      str(ckpt), lora=None, rngs=nnx.Rngs(0), policy=precision.FP32
  )
  return {
      path: np.asarray(variable.get_value())
      for path, variable in nnx.to_flat_state(nnx.state(encoder, nnx.Param))
  }


@pytest.mark.parametrize("fmt", ["bin", "msgpack"])
def test_opt_loads_from_sharded_checkpoints(fmt, tmp_path_factory):
  # As facebook/opt-6.7b at its default revision: no safetensors, and the
  # PyTorch and Flax weights each in shards with their index.
  torch = pytest.importorskip("torch")
  ckpt = tiny_hf.make_checkpoint(
      "opt", tmp_path_factory.mktemp("ckpt"), weights="bin"
  )
  want = _opt_frozen_leaves(ckpt)
  whole = ckpt / "pytorch_model.bin"
  state = torch.load(whole, map_location="cpu", weights_only=True)
  whole.unlink()
  names = sorted(state)
  halves = (names[::2], names[1::2])
  index, shards = {
      "bin": (_BIN_INDEX, _BIN_SHARDS),
      "msgpack": (_FLAX_INDEX, _FLAX_SHARDS),
  }[fmt]
  for shard, half in zip(shards, halves, strict=True):
    part = {name: state[name] for name in half}
    if fmt == "bin":
      torch.save(part, ckpt / shard)
    else:  # As opt_test's `_copy` writes one Flax file.
      tree = hf_parity.flax_tree({n: t.numpy() for n, t in part.items()})
      (ckpt / shard).write_bytes(serialization.msgpack_serialize(tree))
  _write_index(ckpt, index, shards, halves)
  assert loader.resolve(str(ckpt)).format == fmt
  got = _opt_frozen_leaves(ckpt)
  assert got.keys() == want.keys()
  for path, array in want.items():
    np.testing.assert_array_equal(got[path], array, err_msg=str(path))


def test_canonical_name():
  assert (
      loader.canonical_name(
          "base_model.model.bert.encoder.layer.0.attention.self.query"
          ".base_layer.weight",
          ("bert.",),
      )
      == "encoder.layer.0.attention.self.query.weight"
  )
  assert (
      loader.canonical_name(
          "bert.encoder.layer.0.attention.self.query.lora_A.default.weight",
          ("bert.",),
      )
      == "encoder.layer.0.attention.self.query.lora_A.weight"
  )


class _Tiny(nnx.Module):
  """A frozen projection and a trained leaf."""

  def __init__(self):
    self.proj = nn_utils.FrozenLinear(3, 2, rngs=nnx.Rngs(0))
    self.adapter = nnx.LoRAParam(jnp.zeros(2))


_TABLE = {
    "proj.weight": loader.Target(("proj", "kernel"), np.transpose),
    "proj.bias": loader.Target(("proj", "bias")),
    "adapter": loader.Target(("adapter",)),
}
_GOOD = {"proj.weight": np.ones((2, 3)), "proj.bias": np.ones(2)}


@pytest.mark.parametrize(
    "tensors,name",
    [
        ({**_GOOD, "head.weight": np.ones(2)}, "head.weight"),  # unknown
        ({"proj.weight": np.ones((2, 3))}, "proj.bias"),  # missing
        ({**_GOOD, "proj.weight": np.ones((3, 3))}, "proj.weight"),  # shape
        ({**_GOOD, "adapter": np.ones(2)}, "adapter"),  # not a frozen Param
    ],
    ids=["unknown", "missing", "misshaped", "not_frozen"],
)
def test_strict_load_rejects_unknown_missing_and_misshaped(tensors, name):
  # The load stops and names the tensor.
  with pytest.raises(ValueError, match=re.escape(f"'{name}'")):
    loader.load_strict(
        _Tiny(), tensors, _TABLE, ignore=lambda n: False, dtype=jnp.float32
    )


@pytest.mark.parametrize(
    "edit,named",
    [
        (lambda t: {"distilbert." + k: v for k, v in t.items()}, "distilbert."),
        (
            lambda t: {k: v for k, v in t.items() if ".layer.1." not in k},
            "encoder.layer.1.",
        ),
    ],
    ids=["renamed_prefix", "missing_layer"],
)
def test_bert_checkpoint_must_map_completely(edit, named, tmp_path_factory):
  ckpt = tiny_hf.make_checkpoint("bert", tmp_path_factory.mktemp("ckpt"))
  weights = str(ckpt / "model.safetensors")
  tensors = safetensors_numpy.load_file(weights)
  safetensors_numpy.save_file(edit(tensors), weights)
  with pytest.raises(ValueError, match=re.escape(named)):
    bert.load_pretrained(
        str(ckpt), lora=None, rngs=nnx.Rngs(0), policy=precision.FP32
    )


def test_ignored_tensors_reported():
  report = loader.load_strict(
      _Tiny(),
      {**_GOOD, "pooler.dense.weight": np.ones(2)},
      _TABLE,
      ignore=lambda n: n.startswith("pooler."),
      dtype=jnp.float32,
  )
  assert report == loader.LoadReport(loaded=2, ignored=("pooler.dense.weight",))


def test_load_casts_to_policy_dtype():
  module = _Tiny()
  loader.load_strict(
      module, _GOOD, _TABLE, ignore=lambda n: False, dtype=jnp.bfloat16
  )
  assert module.proj.kernel[...].dtype == jnp.bfloat16
  assert module.adapter[...].dtype == jnp.float32
  np.testing.assert_array_equal(module.proj.kernel[...], np.ones((3, 2)))


class _WithExtraLeaf(nnx.Module):
  """A frozen projection beside a leaf that no checkpoint tensor fills."""

  def __init__(self):
    self.proj = nn_utils.FrozenLinear(3, 2, rngs=nnx.Rngs(0))
    self.extra = nnx.Variable(jnp.zeros(2))


def test_strict_load_refuses_an_abstract_leaf_it_does_not_fill():
  module = loader.build_unsharded(_WithExtraLeaf, abstract=True)
  with pytest.raises(
      ValueError,
      match=re.escape(
          "_WithExtraLeaf was built without arrays"
          " (build_unsharded(abstract=True)), and the checkpoint fills none"
          " of extra."
      ),
  ):
    loader.load_strict(
        module, _GOOD, _TABLE, ignore=lambda n: False, dtype=jnp.float32
    )


# Run in a fresh process: importing Tunix turns eager sharding off for the
# whole process, so a test process that imported it could not tell.
_BUILD_ANNOTATED = """
import sys
from flax import nnx
from sice_tpu import loader

def build():
  init = nnx.with_partitioning(nnx.initializers.lecun_normal(), ("fsdp", None))
  return nnx.Linear(4, 2, kernel_init=init, rngs=nnx.Rngs(0))

try:
  build()
  print("direct build works")
except ValueError:
  print("direct build raises")
kernel = loader.build_unsharded(build).kernel
print(tuple(nnx.get_partition_spec(kernel).get_value()))
print("tunix" in sys.modules, "torch" in sys.modules)
"""


def test_annotated_module_builds_without_tunix():
  proc = subprocess.run(
      [sys.executable, "-c", _BUILD_ANNOTATED],
      cwd=_EXPERIMENTS,
      env={**os.environ, "JAX_PLATFORMS": "cpu"},
      capture_output=True,
      text=True,
      timeout=600,
  )
  assert proc.returncode == 0, proc.stderr[-3000:]
  assert proc.stdout.splitlines() == [
      "direct build raises",
      "('fsdp', None)",
      "False False",
  ]


# On 4 CPU devices, each checkpoint of argv is loaded with its frozen weights
# split over `fsdp`, as `trainer.build_model` loads it under
# `--tpu_shard_weights`. Per checkpoint: the bytes of the arrays held by
# device 0 alone when `load_strict` starts, and the bytes of the loaded
# frozen weights.
_SPLIT_LOAD = """
import gc
import json
import sys

from flax import nnx
import jax

from sice_tpu import families
from sice_tpu import loader
from sice_tpu import lora
from sice_tpu import precision
from sice_tpu import runtime

device0 = {jax.devices()[0]}
at_entry = []
load_strict = loader.load_strict


def recording_load_strict(*args, **kwargs):
  at_entry.append(
      sum(a.nbytes for a in jax.live_arrays() if a.devices() == device0)
  )
  return load_strict(*args, **kwargs)


loader.load_strict = recording_load_strict
records = []
for checkpoint in sys.argv[1:]:
  encoder = families.load_backbone(
      checkpoint,
      lora=lora.LoraConfig(),
      rngs=nnx.Rngs(0),
      policy=precision.FP32,
      remat=False,
      mesh=runtime.make_mesh(4),
      shard_weights=True,
  )
  frozen = sum(
      variable.get_value().nbytes
      for _, variable in nnx.to_flat_state(nnx.state(encoder, runtime.FROZEN))
  )
  records.append([at_entry[-1], frozen])
  del encoder
  gc.collect()
print(json.dumps(records))
"""


@pytest.mark.slow
def test_split_load_builds_no_whole_model(tmp_path_factory):
  # Each chip holds at most 0.3 of the frozen weights while they load: the
  # backbone is built without arrays, and each weight goes from the host to
  # its shards.
  parent = tmp_path_factory.mktemp("ckpt")
  checkpoints = [
      str(tiny_hf.make_checkpoint(t, parent))
      for t in ("gpt_neox", "gpt_neo", "opt")
  ]
  proc = sice_testing.run_on_cpu_devices(4, ["-c", _SPLIT_LOAD, *checkpoints])
  records = json.loads(proc.stdout.strip().splitlines()[-1])
  assert len(records) == len(checkpoints)
  for checkpoint, (on_device0, frozen) in zip(checkpoints, records):
    assert frozen > 0, checkpoint
    assert on_device0 <= 0.3 * frozen, (checkpoint, on_device0 / frozen)
