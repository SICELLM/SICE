# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for frozen-weight sharding (`--tpu_shard_weights`) and donation.

* The flag, the `auto` rule (`runtime.should_shard_weights`), the frozen
  weights' size read from safetensors headers alone (`loader.frozen_bytes`),
  and the refusals of `on` (`cli.check_tpu_args` before data preparation,
  `run.run` at one device).
* `run.run`'s decision and the main log's lines: the reason of each
  decision, what each chip holds (`runtime.describe_frozen_weights`) and the
  peak memory (`runtime.describe_peak_memory`).
* On 8 CPU devices, in a subprocess: a tiny Qwen2 cell run by `run.run`
  with its frozen weights split over 4 devices, against the same cell on
  one device. Every frozen leaf annotated with `fsdp` holds a quarter of
  that dimension per device, the trained parts start replicated, and the
  test predictions agree.
* The train step donates the model (`SiceTrainer.jit_train_and_eval_step`):
  the frozen weights alias, and the model still trains, predicts, saves and
  loads. Arrays read from the model before a step are deleted by it, so the
  tests copy them to NumPy first.
* Tunix's activation constraints name the mesh's `tp` axis: on 4 CPU
  devices, with their CPU short-circuit removed, they fail on a ('fsdp',)
  mesh and pass on `runtime.make_mesh`'s ('fsdp', 'tp').
"""

from __future__ import annotations

import json
import logging
import math
import pathlib
import shutil
import types
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np
import pytest
import safetensors
import safetensors.numpy
from tunix.sft import peft_trainer

import hf_parity
import sice_testing
import tiny_hf
import utilsTrain

from sice_tpu import cli
from sice_tpu import data
from sice_tpu import families
from sice_tpu import handoff
from sice_tpu import loader
from sice_tpu import run
from sice_tpu import runtime
from sice_tpu import trainer

_GIB, _MIB = 2**30, 2**20
_QWEN2 = families.family_for("qwen2", "qwen2")
_BERT = families.family_for("bert", "bert")


def _args(argv: list[str], *extra: str) -> Any:
  """`train.py`'s arguments: `argv`, `--backend tpu`, then `extra`."""
  return utilsTrain.parse_args(argv + ["--backend", "tpu", *extra])


def _run_with_devices(script: str, devices: int, **fields: Any) -> Any:
  """Runs `script.format(**fields)` on `devices` CPU devices.

  Returns:
    The JSON of the last line it prints.
  """
  proc = sice_testing.run_on_cpu_devices(
      devices, ["-c", script.format(**fields)]
  )
  return json.loads(proc.stdout.strip().splitlines()[-1])


def _in_two_shards(src: pathlib.Path, dst: pathlib.Path) -> pathlib.Path:
  """A copy of a checkpoint with its tensors in two safetensors shards.

  The tensors are read with `safetensors.safe_open` and written as
  `model-0000{1,2}-of-00002.safetensors` with `model.safetensors.index.json`,
  beside a copy of `config.json`.

  Returns:
    `dst`.
  """
  dst.mkdir(parents=True)
  shutil.copy(src / "config.json", dst / "config.json")
  with safetensors.safe_open(str(src / "model.safetensors"), "numpy") as f:
    tensors = {name: f.get_tensor(name) for name in f.keys()}
  names, weight_map = sorted(tensors), {}
  for i, part in enumerate((names[::2], names[1::2])):
    shard = f"model-0000{i + 1}-of-00002.safetensors"
    safetensors.numpy.save_file(
        {name: tensors[name] for name in part}, str(dst / shard)
    )
    weight_map.update(dict.fromkeys(part, shard))
  (dst / "model.safetensors.index.json").write_text(
      json.dumps({"metadata": {}, "weight_map": weight_map})
  )
  return dst


def _raise(*args: Any, **kwargs: Any) -> None:
  raise AssertionError(f"called with {args} {kwargs}")


def test_tpu_shard_weights_flag(run_main_argv):
  assert _args(run_main_argv).tpu_shard_weights == "auto"
  assert (
      _args(run_main_argv, "--tpu_shard_weights", "off").tpu_shard_weights
      == "off"
  )
  with pytest.raises(SystemExit):
    _args(run_main_argv, "--tpu_shard_weights", "always")


def test_should_shard_weights():
  gib = 2**30
  assert runtime.should_shard_weights("auto", int(13.17 * gib), 32 * gib)
  assert not runtime.should_shard_weights("auto", int(0.9 * gib), 32 * gib)
  # A quarter is not more than a quarter.
  assert not runtime.should_shard_weights("auto", 8 * gib, 32 * gib)
  # Memory unknown (CPU).
  assert not runtime.should_shard_weights("auto", int(13.17 * gib), None)
  assert runtime.should_shard_weights("on", 0, None)
  assert not runtime.should_shard_weights("off", 64 * gib, 32 * gib)
  with pytest.raises(ValueError, match="always"):
    runtime.should_shard_weights("always", 0, None)


def test_frozen_bytes_reads_headers_only(tmp_path, monkeypatch):
  ckpt = tiny_hf.make_checkpoint(
      "qwen2", tmp_path, overrides={"tie_word_embeddings": False}
  )
  with safetensors.safe_open(str(ckpt / "model.safetensors"), "numpy") as f:
    n = sum(
        math.prod(f.get_slice(k).get_shape())
        for k in f.keys()
        if k != "lm_head.weight"
    )
  monkeypatch.setattr(loader, "read_tensors", _raise)
  monkeypatch.setattr(safetensors.numpy, "load_file", _raise)
  files = loader.resolve(str(ckpt))
  assert loader.frozen_bytes(files, jnp.bfloat16) == 2 * n
  sharded = loader.resolve(str(_in_two_shards(ckpt, tmp_path / "sharded")))
  assert len(sharded.paths) == 2
  assert loader.frozen_bytes(sharded, jnp.float32) == 4 * n


def test_shard_weights_on_refused(tmp_path, run_main_argv, monkeypatch):
  bert, qwen2 = (
      str(tiny_hf.make_checkpoint(t, tmp_path / t)) for t in ("bert", "qwen2")
  )
  on = ("--tpu_shard_weights", "on")
  for extra in (
      ("--model_name", bert, *on),
      ("--model_name", qwen2, *on, "--tpu_devices", "1"),
  ):
    with pytest.raises(ValueError, match="--tpu_shard_weights on"):
      cli.check_tpu_args(_args(run_main_argv, *extra))
  monkeypatch.setattr(
      handoff,
      "dataset_from_reference",
      lambda *a, **k: hf_parity.tiny_family_dataset(
          qwen2, train=8, val=4, test=4
      ),
  )
  # Refused before the model is built.
  monkeypatch.setattr(trainer, "build_model", _raise)
  monkeypatch.chdir(tmp_path)
  args = _args(
      run_main_argv,
      "--model_name",
      qwen2,
      "--tpu_shard_weights",
      "on",
      "--tpu_cache_dir",
      str(tmp_path / "xla"),
  )
  # This process has one CPU device.
  with pytest.raises(ValueError, match="one device"):
    run.run(args, (), None, logging.getLogger("sharding_test"))


@pytest.mark.parametrize(
    "family,data_parallel,chip,frozen,shard,reason",
    [
        # A 7B decoder's frozen weights against a v4 chip, and a 0.5B one's.
        (
            _QWEN2, 4, 31.25 * _GIB, 13.17 * _GIB, True,
            "13.17 GiB in bfloat16 is more than a quarter of one chip's"
            " 31.25 GiB",
        ),
        (
            _QWEN2, 4, 31.25 * _GIB, 942.73 * _MIB, False,
            "942.73 MiB in bfloat16 is at most a quarter of one chip's"
            " 31.25 GiB",
        ),
        # No size is read where the decision needs none.
        (_QWEN2, 4, None, None, False, "the memory of one chip is unknown"),
        (_QWEN2, 1, 31.25 * _GIB, None, False, "the run uses one device"),
        (
            _BERT, 4, 31.25 * _GIB, None, False,
            "the bert family keeps its frozen weights whole",
        ),
    ],
)  # fmt: skip
def test_auto_decision_names_its_reason(
    family, data_parallel, chip, frozen, shard, reason, monkeypatch, caplog
):
  read = []

  def frozen_bytes(files, dtype):
    read.append((files, jnp.dtype(dtype)))
    return int(frozen)

  monkeypatch.setattr(families, "family_of", lambda name: family)
  monkeypatch.setattr(
      runtime, "device_bytes", lambda: None if chip is None else int(chip)
  )
  monkeypatch.setattr(loader, "resolve", lambda name: f"files of {name}")
  monkeypatch.setattr(loader, "frozen_bytes", frozen_bytes)
  config = trainer.TrainConfig(
      output_dir="unused", backbone="decoder", data_parallel=data_parallel
  )
  logger = logging.getLogger("sharding_test.auto")
  with caplog.at_level(logging.INFO, logger=logger.name):
    got = run._with_shard_weights(config, "auto", logger)
  assert got == trainer.TrainConfig(
      output_dir="unused",
      backbone="decoder",
      data_parallel=data_parallel,
      shard_weights=shard,
  )
  decision = "sharded over 4 chips" if shard else "replicated"
  assert [r.getMessage() for r in caplog.records] == [
      f"[TPU] Frozen weights {decision} (--tpu_shard_weights auto): {reason}."
  ]
  # The frozen weights' bfloat16 size, under either precision.
  assert read == (
      [] if frozen is None else [("files of decoder", jnp.dtype(jnp.bfloat16))]
  )


def test_frozen_weights_and_peak_memory_lines(monkeypatch):
  class Weights(nnx.Module):

    def __init__(self):
      self.frozen = nnx.Param(jnp.zeros((3, 512), jnp.bfloat16))  # 3 KiB
      self.adapter = nnx.LoRAParam(jnp.zeros((2**20,), jnp.float32))

  weights = Weights()
  assert (
      runtime.describe_frozen_weights(weights, None)
      == "[TPU] Frozen weights: 3.00 KiB in bfloat16, on 1 chip."
  )
  # A leaf not yet on the mesh counts whole: `train_and_evaluate` replicates
  # it there.
  assert (
      runtime.describe_frozen_weights(weights, types.SimpleNamespace(size=4))
      == "[TPU] Frozen weights: 3.00 KiB in bfloat16, replicated on 4 chips."
  )
  sizes = (13.17 * _GIB, 942.73 * _MIB, 1.27 * _MIB, 3 * 1024)
  assert [runtime.format_bytes(n) for n in sizes] == [
      "13.17 GiB",
      "942.73 MiB",
      "1.27 MiB",
      "3.00 KiB",
  ]
  # CPU devices report no memory statistics.
  assert runtime.device_bytes() is None
  assert runtime.describe_peak_memory() is None
  chips = [
      types.SimpleNamespace(
          memory_stats=lambda peak=peak: {
              "bytes_limit": int(31.25 * _GIB),
              "peak_bytes_in_use": int(peak * _GIB),
          }
      )
      for peak in (12.5, 17.52, 3.0)
  ]
  monkeypatch.setattr(jax, "local_devices", lambda: chips)
  assert runtime.device_bytes() == int(31.25 * _GIB)
  assert (
      runtime.describe_peak_memory()
      == "[TPU] Peak memory per chip: 17.52 GiB of 31.25 GiB"
  )


# A tiny Qwen2 cell run by `run.run` twice on 8 CPU devices, each run from its
# own directory under `root`, with the hand-off returning a tiny dataset and
# `argv` (run_main.sh's) plus --backend tpu, the checkpoint and a short fp32
# schedule: (a) split over 4 devices (--tpu_shard_weights on), (b) on one
# device (--tpu_shard_weights off). Wrappers record per run its degree; at the
# start of training each frozen leaf's shape and per-device shard shape (from
# its array) and the partition spec of its sharding annotation (not of the
# array's placement, which would match its shard shape whatever it is), the
# frozen bytes in all and per device, and whether each trained leaf is
# replicated; after training, whether the frozen values and their sharding are
# unchanged (the values are copied to NumPy first: the train step donates the
# model); its updates, test predictions and main log.
_SPLIT_SCRIPT = """
import json
import logging
import math
import os

from flax import nnx
import numpy as np

import hf_parity
import tiny_hf
import utilsTrain
from sice_tpu import handoff
from sice_tpu import run
from sice_tpu import trainer

root, argv = {root!r}, {argv!r}
checkpoint = str(tiny_hf.make_checkpoint("qwen2", os.path.join(root, "ckpt")))
ds = hf_parity.tiny_family_dataset(checkpoint, train=16, val=4, test=4)
handoff.dataset_from_reference = lambda *args, **kwargs: ds


def frozen(model):
  state = nnx.to_flat_state(nnx.state(model, trainer._FROZEN))
  return dict(("/".join(map(str, p)), v.get_value()) for p, v in state)


def annotated_specs(model):
  # Each frozen leaf's partition spec as annotated (its Tunix `out_sharding`,
  # P() without one), not as its array is placed now.
  specs = nnx.get_partition_spec(nnx.state(model, trainer._FROZEN))
  return dict(
      (
          "/".join(map(str, p)),
          [list(a) if isinstance(a, tuple) else a for a in v.get_value()],
      )
      for p, v in nnx.to_flat_state(specs)
  )


build_model = trainer.build_model
train = trainer.SiceTrainer.train
train_and_evaluate = trainer.train_and_evaluate


def recording_build_model(config, ds, **kwargs):
  record["data_parallel"] = config.data_parallel
  return build_model(config, ds, **kwargs)


def recording_train(self, *args, **kwargs):
  start, specs = frozen(self.model), annotated_specs(self.model)
  values = dict((p, np.array(x)) for p, x in start.items())
  shardings = dict((p, x.sharding) for p, x in start.items())
  record["frozen_at_start"] = dict(
      (p, [list(x.shape), list(x.sharding.shard_shape(x.shape)), specs[p]])
      for p, x in start.items()
  )
  record["frozen_bytes"] = sum(x.nbytes for x in start.values())
  record["frozen_bytes_per_chip"] = sum(
      math.prod(x.sharding.shard_shape(x.shape)) * x.dtype.itemsize
      for x in start.values()
  )
  trained = nnx.to_flat_state(nnx.state(self.model, nnx.LoRAParam))
  record["trained_replicated_at_start"] = dict(
      ("/".join(map(str, p)), v.get_value().sharding.is_fully_replicated)
      for p, v in trained
  )
  result = train(self, *args, **kwargs)
  after = frozen(self.model)
  record["frozen_unchanged"] = all(
      np.array_equal(np.array(after[p]), value) for p, value in values.items()
  )
  record["frozen_still_sharded"] = all(
      after[p].sharding.is_equivalent_to(s, after[p].ndim)
      for p, s in shardings.items()
  )
  return result


def recording_train_and_evaluate(*args, **kwargs):
  result = train_and_evaluate(*args, **kwargs)
  record["updates"] = result.trainer.train_steps
  record["test_predictions"] = result.test_predictions.tolist()
  return result


trainer.build_model = recording_build_model
trainer.SiceTrainer.train = recording_train
trainer.train_and_evaluate = recording_train_and_evaluate


class Lines(logging.Handler):

  def emit(self, log_record):
    record["log"].append(log_record.getMessage())


runs = dict()
for name, extra in (
    ("a", ["--tpu_devices", "4", "--tpu_shard_weights", "on"]),
    ("b", ["--tpu_devices", "1", "--tpu_shard_weights", "off"]),
):
  record = runs[name] = dict(log=[])
  os.makedirs(os.path.join(root, name))
  os.chdir(os.path.join(root, name))
  args = utilsTrain.parse_args(
      argv
      + ["--backend", "tpu", "--model_name", checkpoint]
      + ["--tpu_precision", "fp32", "--num_epoch", "1", "--batch_size", "4"]
      + ["--grad_accum_steps", "2", "--seed", "0"]
      + extra
  )
  logger = logging.getLogger("split." + name)
  logger.setLevel(logging.INFO)
  logger.propagate = False
  logger.addHandler(Lines())
  run.run(args, (), None, logger)
print(json.dumps(runs))
"""


@pytest.mark.slow
def test_frozen_weights_split_over_fsdp(tmp_path, run_main_argv):
  r = _run_with_devices(
      _SPLIT_SCRIPT, devices=8, argv=run_main_argv, root=str(tmp_path)
  )
  a, b = r["a"], r["b"]
  assert a["data_parallel"] == 4 and a["updates"] == b["updates"] == 2
  for path, (shape, shard_shape, spec) in a["frozen_at_start"].items():
    # `spec` is the leaf's annotation: a dimension annotated with `fsdp` is
    # split in four; norms and biases (annotated `tp` only) stay whole.
    split = [d for d, axes in enumerate(spec) if axes and "fsdp" in axes]
    assert shard_shape == [
        s // 4 if d in split else s for d, s in enumerate(shape)
    ], path
  assert a["frozen_bytes_per_chip"] <= 0.3 * a["frozen_bytes"]
  # LoRA, Canon, fusion, head.
  assert all(a["trained_replicated_at_start"].values())
  assert a["frozen_unchanged"] and a["frozen_still_sharded"]
  np.testing.assert_allclose(
      a["test_predictions"], b["test_predictions"], rtol=1e-5, atol=1e-7
  )
  assert any(
      "Frozen weights sharded over 4 chips (--tpu_shard_weights on)" in line
      for line in a["log"]
  )
  assert any(
      "per chip, sharded over 4 chips (fsdp)." in line for line in a["log"]
  )
  assert any(
      "replicated (--tpu_shard_weights off)" in line for line in b["log"]
  )
  assert any(line.endswith(", on 1 chip.") for line in b["log"])


def _alias_bytes(step: Any, batch: Any) -> int:
  """The bytes the compiled train step `step` aliases (donated inputs)."""
  lowered = step.func.lower(*step.args, batch, jnp.asarray(True))
  return lowered.compile().memory_analysis().alias_size_in_bytes


def test_donated_step_keeps_model_usable(tmp_path):
  ckpt = str(tiny_hf.make_checkpoint("qwen2", tmp_path))
  ds = hf_parity.tiny_family_dataset(ckpt, train=4, val=4, test=4)
  config = trainer.TrainConfig(
      output_dir=str(tmp_path / "run"),
      backbone=ckpt,
      epochs=1,
      batch_size=4,
      precision="fp32",
  )
  model = trainer.build_model(config, ds)

  def new_trainer():
    return trainer.make_trainer(config, model, steps_per_epoch=1, max_steps=1)

  step, _ = new_trainer().jit_train_and_eval_step()
  batch = next(
      iter(
          data.train_batches(
              ds,
              ds.indices("train"),
              batch_size=4,
              num_epochs=1,
              seed=0,
              window_bucket=16,
          )
      )
  )
  aliased = _alias_bytes(step, batch)
  frozen = sum(
      x.nbytes for x in jax.tree.leaves(nnx.state(model, trainer._FROZEN))
  )
  assert aliased >= frozen
  # Beyond what Tunix's own step aliases: the optimizer state and the
  # gradient accumulator, which outweigh a tiny model's frozen weights.
  tunix_step, _ = peft_trainer.PeftTrainer.jit_train_and_eval_step(
      new_trainer()
  )
  assert aliased - _alias_bytes(tunix_step, batch) >= frozen
  result = trainer.train_and_evaluate(config, ds, model)
  assert result.trainer.train_steps == 1
  assert np.isfinite(result.test_predictions).all()
  trainer.save_weights(model, str(tmp_path / "final"), updates=1)
  rebuilt = trainer.build_model(config, ds)
  assert trainer.load_weights(rebuilt, str(tmp_path / "final")) == 1


# On 4 CPU devices: Tunix's `shard` replaced by a copy without its CPU
# short-circuit; a tiny Qwen2 `DecoderEncoder` loaded unsharded (under
# `root`) and placed replicated on the mesh, as `train_and_evaluate` places
# it, runs one jitted forward inside `with mesh:`. Prints "ok" or the error
# per mesh.
_TP_AXIS_SCRIPT = """
import json

from flax import nnx
import jax
from jax.interpreters import pxla
import jax.sharding as shd
import numpy as np
from tunix.models.qwen2 import model as qwen2_model

import tiny_hf
from sice_tpu import decoder
from sice_tpu import lora
from sice_tpu import precision
from sice_tpu import runtime
from sice_tpu import trainer


def shard(x, s):
  mesh = pxla.thread_resources.env.physical_mesh
  if mesh.empty:
    return x
  return jax.lax.with_sharding_constraint(
      x, shd.NamedSharding(mesh, shd.PartitionSpec(*s))
  )


qwen2_model.shard = shard
checkpoint = str(tiny_hf.make_checkpoint("qwen2", {root!r}))
forward = nnx.jit(lambda m, ids, mask: m(ids, mask, deterministic=True))
ids, mask = np.full((4, 16), 5, np.int32), np.ones((4, 16), np.int32)
auto = jax.sharding.AxisType.Auto
result = dict()
for name, mesh in (
    ("fsdp_only", jax.make_mesh((4,), ("fsdp",), axis_types=(auto,))),
    ("fsdp_tp", runtime.make_mesh(4)),
):
  encoder = decoder.load_pretrained(
      checkpoint,
      lora=lora.LoraConfig(),
      rngs=nnx.Rngs(0),
      policy=precision.FP32,
  )
  trainer.place_on_mesh(encoder, mesh)
  try:
    with mesh:
      jax.block_until_ready(forward(encoder, ids, mask))
    result[name] = "ok"
  except Exception as error:
    result[name] = type(error).__name__ + ": " + str(error)
print(json.dumps(result))
"""


@pytest.mark.slow
def test_tunix_constraints_need_tp_axis(tmp_path):
  r = _run_with_devices(_TP_AXIS_SCRIPT, devices=4, root=str(tmp_path))
  # jax.make_mesh((4,), ("fsdp",))
  assert "Resource axis: tp" in r["fsdp_only"]
  # runtime.make_mesh(4): (fsdp, tp) = (4, 1)
  assert r["fsdp_tp"] == "ok"
