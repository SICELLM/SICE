# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for the TPU path's precision policy (`precision.py`).

The tiny model is the paper model as `trainer.build_model` builds it (Canon,
fusion and head at the paper's sizes) on a tiny random BERT checkpoint (2
layers, width 32), with its zero-initialised trainable weights (LoRA B, the
fusion blocks' output layers, some biases) made non-zero so that every part
acts, and its backbone's adapters (LoRA A and B) set to the values pinned in
`data/fp32_tiny_state.npz`. The tiny batch is the 12 rows of a synthetic
dataset, packed by `data.eval_batches`; three plans have two windows.

`data/fp32_tiny_predictions.npy` and `data/fp32_tiny_embeddings.npy` hold the
tiny model's predictions and head inputs z on the tiny batch, computed by the
code as it stood before the precision policy (float32 throughout, under
`jax.default_matmul_precision("highest")`), on a 24-thread CPU (JAX 0.11.2).
The fp32 policy must reproduce both bit for bit. The head inputs make that
check sensitive to the backbone: one float32 ulp on every frozen weight
changes most of their bits but only a few predictions.

`data/fp32_tiny_state.npz` holds the tiny model's trainable state in that code:
the paths and shapes of its `nnx.LoRAParam` leaves and the paths of its
dropout streams (the names under which the TPU path saves weights and
checkpoints), and the values of the backbone's adapters. Only the adapters
are pinned by value, since later code draws them in another order: Canon,
fusion and head come from `build_model`'s own streams, and the values
`_tiny_model` gives the zero-initialised leaves depend only on their paths
and shapes, which `test_fp32_tiny_state_paths_unchanged` pins.

The three files come only from `data/make_fp32_fixture.py`, which generated
them once on that code (its docstring records how), never on later code; that
code is not part of this repository's history. XLA's CPU code may round
differently on another processor: there, the files need regenerating that
way, never a looser `assert_array_equal`.

`data/bert_training_golden.npz` pins BERT's training path: the losses, the
random streams' positions and the trained weights (as SHA-256 digests) after
three training updates of the tiny model. It comes only from
`data/make_bert_training_golden.py`, run once on the code as it stood when the
strict loader and the model-family registry were added, a version that is not
part of this repository's history (the script's docstring records how). The
test runs that script on this checkout's code, which must reproduce the file
bit for bit. The result depends on the number of CPUs the process may use,
by which XLA's CPU code splits the tiny model's matmuls: the file, written
with 24, reproduces with 12, 16 and 24; with 8, 2 of its 280 digests differ,
and with 1 to 4 the third loss and 224-225 digests. The test runs the script
on 12 of the CPUs it may use, and skips with fewer.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np
import pytest
from safetensors import numpy as safetensors_numpy

import sice_testing
from sice_tpu import bert
from sice_tpu import data
from sice_tpu import model as sice_model
from sice_tpu import nn_utils
from sice_tpu import precision
from sice_tpu import trainer

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_FP32_PREDICTIONS = os.path.join(_DATA, "fp32_tiny_predictions.npy")
_FP32_EMBEDDINGS = os.path.join(_DATA, "fp32_tiny_embeddings.npy")
_STATE = os.path.join(_DATA, "fp32_tiny_state.npz")
_TRAINING_GENERATOR = os.path.join(_DATA, "make_bert_training_golden.py")
_TRAINING_GOLDEN = os.path.join(_DATA, "bert_training_golden.npz")
# The usable CPUs the generator of `_TRAINING_GOLDEN` gets. XLA:CPU splits
# the tiny model's matmuls by the CPUs a process may use: the file, written
# with 24, reproduces bit for bit with 12, 16 and 24; with 8, 2 of its 280
# digests differ, and with 1 to 4 the third loss and 224-225 digests.
_GOLDEN_CPUS = 12
# The generator's environment: JAX on one CPU device.
_CPU_ENV = {
    **{
        k: v
        for k, v in os.environ.items()
        if k not in ("XLA_FLAGS", "JAX_NUM_CPU_DEVICES")
    },
    "JAX_PLATFORMS": "cpu",
}
# The backbone's adapters, whose values `_tiny_model` takes from `_STATE`.
_PINNED = [
    f"encoder/layers/{i}/{p}/lora_{ab}"
    for i in range(2)
    for p in ("query", "value")
    for ab in "ab"
]
_FROZEN = nnx.All(nnx.Param, nnx.Not(nnx.LoRAParam))
_HIGHEST = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)

# The tiny backbone's config.json.
_VOCAB = 128
_HF_CONFIG = {
    "model_type": "bert",
    "vocab_size": _VOCAB,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "intermediate_size": 64,
    "max_position_embeddings": 512,
    "type_vocab_size": 2,
    "layer_norm_eps": 1e-12,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "attention_probs_dropout_prob": 0.1,
}
# Canon dimensions of the synthetic data: K clauses, J join columns, F
# fanouts, T tables and C filter columns.
_K, _J, _F, _T, _C = 2, 2, 1, 2, 1
# Token counts of the plans (515, 640 and 700 have two windows) and their
# splits: 8 training, 2 validation and 2 test plans.
_LENGTHS = (12, 30, 75, 140, 260, 400, 515, 640, 33, 90, 700, 20)
_SPLIT = (0,) * 8 + (1, 1) + (2, 2)
_SEED = 3


_encoder = sice_testing.bert_encoder


def _dataset() -> data.SiceDataset:
  """The synthetic dataset: random plans, Canon features and labels."""
  rng = np.random.default_rng(0)
  n = len(_LENGTHS)
  flat = 40 * _J + 42 * _F + 4 * _T + 75 * _C
  mask_dim = 1 + _J + _F + _T + _C
  # [CLS] (101), ids in [103, _VOCAB), [SEP] (102).
  plans = [
      np.concatenate([[101], rng.integers(103, _VOCAB, length - 2), [102]])
      for length in _LENGTHS
  ]
  canon_x = np.zeros((n, _K, flat), np.float32)
  canon_mask = np.zeros((n, _K, mask_dim), np.float32)
  num_clauses = (1 + np.arange(n) % _K).astype(np.int32)
  for i in range(n):
    canon_x[i, : num_clauses[i]] = rng.normal(size=(num_clauses[i], flat))
    canon_mask[i, : num_clauses[i]] = 1.0
  return data.SiceDataset(
      token_ids=np.concatenate(plans).astype(np.int32),
      token_offsets=np.concatenate([[0], np.cumsum(_LENGTHS)]).astype(np.int64),
      window=sice_testing.BERT_WINDOW,
      labels=np.exp(rng.uniform(0.0, 10.0, n)),
      canon_x=canon_x,
      canon_mask=canon_mask,
      canon_counts=np.tile(np.asarray([_J, _F, _T, _C], np.float32), (n, 1)),
      canon_num_clauses=num_clauses,
      split=np.asarray(_SPLIT, np.int8),
      canon_dims=(_K, _J, _F, _T, _C),
      normalizer=data.Normalizer(1.0, float(np.exp(10.0))),
      meta={"system": "postgres", "workload": "tpch", "labels_unit": "ms"},
  )


def _write_checkpoint(directory: str) -> None:
  """Writes the tiny backbone: config.json and random model.safetensors.

  Kernels and embeddings are N(0, 0.2^2), large enough that attention is far
  from uniform; biases N(0, 0.1^2); LayerNorm scales 1 + N(0, 0.1^2).
  """
  template = bert.export_torch_weights(
      _encoder(
          bert.BertConfig.from_hf_config(_HF_CONFIG), None, rngs=nnx.Rngs(0)
      )
  )
  rng = np.random.default_rng(1)
  weights = {}
  for name, value in sorted(template.items()):
    noise = rng.standard_normal(value.shape).astype(np.float32)
    if name.endswith("LayerNorm.weight"):
      weights[name] = 1.0 + 0.1 * noise
    elif name.endswith("bias"):
      weights[name] = 0.1 * noise
    else:
      weights[name] = 0.2 * noise
  with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as f:
    json.dump(_HF_CONFIG, f)
  safetensors_numpy.save_file(
      weights, os.path.join(directory, "model.safetensors")
  )


def _tiny_model(backbone: str, name: str) -> Any:
  """`build_model` at precision `name`; zero trainable weights made non-zero.

  The backbone's adapters are then set to their values in the code before the
  precision policy, from `_STATE`, so that the goldens do not depend on how
  they are drawn.

  Raises:
    KeyError: a pinned adapter is not an `nnx.LoRAParam` of the model, or not
      in `_STATE`.
    ValueError: a pinned adapter's shape differs from its shape in `_STATE`.
  """
  config = trainer.TrainConfig(
      output_dir="unused", backbone=backbone, seed=_SEED, precision=name
  )
  model = trainer.build_model(config, _dataset())
  rng = np.random.default_rng(2)
  for _, variable in nnx.iter_graph(model):
    if isinstance(variable, nnx.LoRAParam) and not np.any(variable[...]):
      variable[...] = 0.1 * rng.standard_normal(variable.shape).astype(
          np.float32
      )
  lora = {
      "/".join(map(str, path)): variable
      for path, variable in nnx.iter_graph(model)
      if isinstance(variable, nnx.LoRAParam)
  }
  with np.load(_STATE) as state:
    for path in _PINNED:
      if path not in lora:
        raise KeyError(f"{path} is not an nnx.LoRAParam of the tiny model")
      value = state[path]
      if value.shape != lora[path].shape:
        raise ValueError(
            f"{path} has shape {lora[path].shape}, but"
            f" {os.path.basename(_STATE)} pins {value.shape}"
        )
      lora[path][...] = value
  return model


def _tiny_batches() -> list[dict[str, np.ndarray]]:
  """Every row of the dataset, 4 per batch, windows in buckets of 8."""
  ds = _dataset()
  return data.eval_batches(
      ds, np.arange(len(_LENGTHS)), batch_size=4, window_bucket=8
  )


@nnx.jit
def _embed(model, inputs):
  return model.embed(**inputs, deterministic=True)


def _embeddings(model, batches):
  """The head inputs z of the real rows of `batches`, [rows, D + 512]."""
  return np.concatenate([
      np.asarray(_embed(model, {k: b[k] for k in data.MODEL_INPUT_KEYS}))[
          b["weights"] > 0
      ]
      for b in batches
  ])


@nnx.jit
def _encode(encoder, input_ids, attention_mask):
  return encoder(input_ids, attention_mask, deterministic=True)


def _predict(model: Any, name: str, batches: Any) -> np.ndarray:
  """`trainer.predict` at the default matmul precision of policy `name`."""
  with precision.default_matmul_precision(precision.policy_for(name)):
    return trainer.predict(model, batches)


def _leaves(module: nnx.Module, param_filter: Any) -> list[jax.Array]:
  return [v[...] for _, v in nnx.to_flat_state(nnx.state(module, param_filter))]


def _by_path(module: nnx.Module, param_filter: Any) -> dict[str, np.ndarray]:
  state = nnx.to_flat_state(nnx.state(module, param_filter))
  return {"/".join(map(str, path)): np.array(v[...]) for path, v in state}


def _operand_dtypes(equation: Any) -> tuple[Any, ...]:
  return tuple(v.aval.dtype for v in equation.invars)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> str:
  directory = str(tmp_path_factory.mktemp("tiny_bert"))
  _write_checkpoint(directory)
  return directory


@pytest.fixture(scope="module")
def tiny_batch() -> list[dict[str, np.ndarray]]:
  return _tiny_batches()


@pytest.fixture(scope="module")
def tiny_model_fp32(tiny_checkpoint: str) -> Any:
  return _tiny_model(tiny_checkpoint, "fp32")


@pytest.fixture(scope="module")
def tiny_model_bf16(tiny_checkpoint: str) -> Any:
  return _tiny_model(tiny_checkpoint, "bf16")


def test_policy_for_rejects_other_names():
  with pytest.raises(ValueError, match="'fp16'.*bf16.*fp32"):
    precision.policy_for("fp16")


def test_param_dtypes_bf16(tiny_model_bf16):
  model = tiny_model_bf16
  frozen = _leaves(model.encoder, _FROZEN)
  lora = _leaves(model.encoder, nnx.LoRAParam)
  rest = [
      x
      for part in (model.canon, model.fusion, model.head)
      for x in _leaves(part, nnx.Param)
  ]
  assert frozen and lora and rest
  assert all(x.dtype == jnp.bfloat16 for x in frozen)
  assert all(x.dtype == jnp.float32 for x in lora + rest)


def test_fp32_policy_unchanged(tiny_model_fp32, tiny_batch):
  with precision.default_matmul_precision(precision.policy_for("fp32")):
    predictions = trainer.predict(tiny_model_fp32, tiny_batch)
    embeddings = _embeddings(tiny_model_fp32, tiny_batch)
  np.testing.assert_array_equal(predictions, np.load(_FP32_PREDICTIONS))
  np.testing.assert_array_equal(embeddings, np.load(_FP32_EMBEDDINGS))


@pytest.mark.slow
def test_bert_training_unchanged(tmp_path):
  # The generator, in a subprocess from the repository root, on this
  # checkout's code, on _GOLDEN_CPUS of the CPUs this process may use.
  cpus = sorted(os.sched_getaffinity(0))
  if len(cpus) < _GOLDEN_CPUS:
    pytest.skip(
        f"bert_training_golden.npz reproduces with {_GOLDEN_CPUS} or more"
        " usable CPUs (it was written with 24; with 8 or fewer XLA:CPU splits"
        " the tiny model's matmuls otherwise); this process may use"
        f" {len(cpus)}"
    )
  # The child inherits the CPUs of the thread that starts it: this one, which
  # has only those while it waits. (A `preexec_fn` would run Python in a
  # child forked while JAX's threads run, which JAX warns may deadlock.)
  os.sched_setaffinity(0, cpus[:_GOLDEN_CPUS])
  try:
    proc = subprocess.run(
        [sys.executable, _TRAINING_GENERATOR, str(tmp_path / "now.npz")],
        cwd=_ROOT,
        env=_CPU_ENV,
        capture_output=True,
        text=True,
        timeout=900,
    )
  finally:
    os.sched_setaffinity(0, cpus)
  assert proc.returncode == 0, proc.stderr[-5000:]
  with (
      np.load(tmp_path / "now.npz") as now,
      np.load(_TRAINING_GOLDEN) as golden,
  ):
    assert (
        sorted(now.files)
        == sorted(golden.files)
        == ["lora_sha256", "losses", "rng_counts"]
    )
    for key in golden.files:
      np.testing.assert_array_equal(now[key], golden[key], err_msg=key)


def test_fp32_tiny_state_paths_unchanged(tiny_model_fp32):
  # Weights and checkpoints hold the `nnx.LoRAParam`s and the dropout streams'
  # positions by path: those of earlier runs load only while these stay.
  lora = nnx.to_flat_state(nnx.state(tiny_model_fp32, nnx.LoRAParam))
  rng = nnx.to_flat_state(nnx.state(tiny_model_fp32, nnx.RngCount))
  with np.load(_STATE) as state:
    assert sorted(
        f"{'/'.join(map(str, p))} {tuple(v[...].shape)}" for p, v in lora
    ) == state["__lora_leaves__"].tolist()
    assert sorted(
        "/".join(map(str, p)) for p, _ in rng
    ) == state["__rng_paths__"].tolist()
    assert (
        len(state["__lora_leaves__"]), len(state["__rng_paths__"])
    ) == (280, 60)
    assert sorted(
        k for k in state.files if not k.startswith("__")
    ) == sorted(_PINNED)


def test_bf16_close_to_fp32(tiny_model_fp32, tiny_model_bf16, tiny_batch):
  pred_fp32 = _predict(tiny_model_fp32, "fp32", tiny_batch).astype(np.float64)
  pred_bf16 = _predict(tiny_model_bf16, "bf16", tiny_batch).astype(np.float64)
  rel = np.linalg.norm(pred_bf16 - pred_fp32) / np.linalg.norm(pred_fp32)
  assert 0 < rel < 2e-2


def test_bf16_backbone_close_to_fp32(
    tiny_model_fp32, tiny_model_bf16, tiny_batch
):
  # A bfloat16 rounding errs by at most 2^-9 relative; through two layers
  # the hidden states of the real tokens stay within 2 % of float32's.
  got, want = [], []
  for batch in tiny_batch:
    ids, mask = batch["input_ids"], batch["attention_mask"]
    real = mask.astype(bool)
    got.append(np.asarray(_encode(tiny_model_bf16.encoder, ids, mask))[real])
    want.append(np.asarray(_encode(tiny_model_fp32.encoder, ids, mask))[real])
  got = np.concatenate(got).astype(np.float64)
  want = np.concatenate(want).astype(np.float64)
  rel = np.linalg.norm(got - want) / np.linalg.norm(want)
  assert 0 < rel < 2e-2


def test_bf16_matmuls(tiny_model_bf16, tiny_batch):
  # Every matmul of the backbone takes bfloat16 operands; every other one
  # takes float32 operands at Precision.HIGHEST, forward and backward.
  inputs = {k: tiny_batch[0][k] for k in data.MODEL_INPUT_KEYS}
  forward = sice_testing.equations(
      sice_testing.traced(
          tiny_model_bf16, lambda m: m(**inputs, deterministic=True)
      ),
      "dot_general",
  )
  backbone = [d for d in forward if _operand_dtypes(d)[0] == jnp.bfloat16]
  # 12 per layer: query (kernel, LoRA A, LoRA B), key, value (3), the
  # attention's scores and context, its output projection, the FFN's two.
  assert len(backbone) == 2 * 12

  ds = _dataset()
  batch = next(
      data.train_batches(
          ds,
          ds.indices("train"),
          batch_size=4,
          num_epochs=1,
          seed=0,
          window_bucket=8,
      )
  )

  def gradient(model):
    def loss(m):
      return trainer.train_loss_fn(m, batch, False).primary_loss.unreduced_sum

    return nnx.grad(loss, argnums=nnx.DiffState(0, nnx.LoRAParam))(model)

  training = sice_testing.equations(
      sice_testing.traced(tiny_model_bf16, gradient), "dot_general"
  )
  for dots in (forward, training):
    for dot in dots:
      dtypes = _operand_dtypes(dot)
      assert dtypes in ((jnp.bfloat16,) * 2, (jnp.float32,) * 2), dot
      if dtypes[0] == jnp.float32:
        assert dot.params["precision"] == _HIGHEST, dot
  assert sum(_operand_dtypes(d)[0] == jnp.bfloat16 for d in training) > 24


def test_bf16_backbone_output_enters_the_fusion_as_float32(
    monkeypatch, tiny_model_bf16, tiny_batch
):
  seen = []
  fusion = sice_model.StatisticsFusion.__call__

  def recording_fusion(self, h0, *args, **kwargs):
    seen.append(h0.dtype)
    return fusion(self, h0, *args, **kwargs)

  monkeypatch.setattr(sice_model.StatisticsFusion, "__call__", recording_fusion)
  inputs = {k: tiny_batch[0][k] for k in data.MODEL_INPUT_KEYS}
  sice_testing.traced(
      tiny_model_bf16, lambda m: m(**inputs, deterministic=True)
  )
  assert seen == [jnp.float32]


def test_policy_dtypes_are_independent():
  # Frozen weights kept in float32, computation in bfloat16.
  policy = precision.Policy(
      compute_dtype=jnp.dtype(jnp.bfloat16),
      frozen_param_dtype=jnp.dtype(jnp.float32),
  )
  config = bert.BertConfig.from_hf_config({**_HF_CONFIG, "vocab_size": 16})
  encoder = _encoder(config, bert.LoraConfig(), rngs=nnx.Rngs(0), policy=policy)
  assert all(x.dtype == jnp.float32 for x in _leaves(encoder, nnx.Param))
  ids = np.ones((2, 8), np.int32)
  dots = sice_testing.equations(
      sice_testing.traced(encoder, lambda m: m(ids, ids, deterministic=True)),
      "dot_general",
  )
  assert len(dots) == 2 * 12
  assert all(_operand_dtypes(d) == (jnp.bfloat16,) * 2 for d in dots)


def test_bf16_softmax_in_float32(tiny_model_bf16, tiny_batch):
  # The attention softmax is the backbone's only exponential, one per layer.
  batch = tiny_batch[0]
  exps = sice_testing.equations(
      sice_testing.traced(
          tiny_model_bf16.encoder,
          lambda m, ids, mask: m(ids, mask, deterministic=True),
          batch["input_ids"],
          batch["attention_mask"],
      ),
      "exp",
  )
  assert [e.invars[0].aval.dtype for e in exps] == [jnp.float32] * 2


def test_layer_norm_statistics_in_float32():
  # 1000 and 1004 are bfloat16 numbers (8 significant bits), their mean 1002
  # is not. In float32: deviations +-2, variance 4, y = +-1 * 2 + 0.5.
  norm = nn_utils.LayerNorm(8, epsilon=1e-12, param_type=nnx.Param)
  norm.scale.set_value(jnp.full((8,), 2.0, jnp.bfloat16))
  norm.bias.set_value(jnp.full((8,), 0.5, jnp.bfloat16))
  y = norm(jnp.asarray([[1000.0, 1004.0] * 4], jnp.bfloat16))
  assert y.dtype == jnp.bfloat16
  np.testing.assert_array_equal(np.asarray(y, np.float32), [[-1.5, 2.5] * 4])


def test_bf16_training_step_finite(tmp_path, tiny_checkpoint):
  # Three updates of the run's trainer. A finite, positive gradient norm
  # means every gradient is finite and not all are zero.
  model = _tiny_model(tiny_checkpoint, "bf16")
  frozen, trainable = _by_path(model, _FROZEN), _by_path(model, nnx.LoRAParam)
  config = trainer.TrainConfig(
      output_dir=str(tmp_path),
      backbone=tiny_checkpoint,
      batch_size=4,
      window_bucket=8,
      max_steps=3,
      seed=_SEED,
      precision="bf16",
  )
  result = trainer.train_and_evaluate(config, _dataset(), model)
  logger = result.trainer.metrics_logger
  losses = np.asarray(logger.get_metric_history("", "loss", "train"))
  grad_norms = np.asarray(logger.get_metric_history("", "grad_norm", "train"))
  assert losses.shape == grad_norms.shape == (3,)
  assert np.isfinite(losses).all() and np.isfinite(grad_norms).all()
  assert (grad_norms > 0).all()
  # The frozen weights are unchanged bfloat16, the trained ones float32.
  for path, value in _by_path(model, _FROZEN).items():
    assert value.dtype == jnp.bfloat16, path
    np.testing.assert_array_equal(value, frozen[path], err_msg=path)
  after = _by_path(model, nnx.LoRAParam)
  for path, value in after.items():
    assert value.dtype == np.float32 and np.isfinite(value).all(), path
  assert any(not np.array_equal(after[p], v) for p, v in trainable.items())


def test_fp32_runs_at_highest_matmul_precision(
    tmp_path, monkeypatch, tiny_checkpoint, tiny_model_fp32
):
  # On TPU, float32 matmuls default to one bfloat16 pass: an fp32 run's
  # computations are traced at "highest".
  seen = []
  predict = trainer.predict

  def recording_predict(model, batches):
    seen.append(jax.config.jax_default_matmul_precision)
    return predict(model, batches)

  monkeypatch.setattr(trainer, "predict", recording_predict)
  config = trainer.TrainConfig(
      output_dir=str(tmp_path),
      backbone=tiny_checkpoint,
      window_bucket=8,
      eval_only=True,
      precision="fp32",
  )
  trainer.train_and_evaluate(config, _dataset(), tiny_model_fp32)
  assert seen and set(seen) == {"highest"}


def test_precision_must_match_the_model(tmp_path, tiny_model_bf16):
  config = trainer.TrainConfig(
      output_dir=str(tmp_path), eval_only=True, precision="fp32"
  )
  with pytest.raises(ValueError, match="precision='fp32'"):
    trainer.train_and_evaluate(config, _dataset(), tiny_model_bf16)
