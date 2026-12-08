# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for the SICE trainer (`trainer.py`).

Every run uses a tiny random-weight backbone and Canon encoder on a tiny
synthetic dataset built in memory (`sice_testing.tiny_model` and
`sice_testing.make_dataset`), on CPU, without torch or network. The
tests that need two devices also run in a subprocess on two CPU devices
(`sice_testing.run_on_cpu_devices`); one of them loads a tiny checkpoint
that `tiny_hf` writes with torch.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
import contextlib
import csv
import dataclasses
import inspect
import json
import math
import os
import shutil
import tempfile
import textwrap
import threading
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np
import pytest
from tunix.sft import peft_trainer

import sice_testing
from sice_tpu import canon
from sice_tpu import data
from sice_tpu import families
from sice_tpu import metrics
from sice_tpu import model as sice_model
from sice_tpu import nn_utils
from sice_tpu import runtime
from sice_tpu import trainer

_FROZEN = nnx.All(nnx.Param, nnx.Not(nnx.LoRAParam))
# Window bucket of most test batches and runs. The tiny plans have one or
# two windows, so the default buckets would run the backbone mostly on
# padding windows.
_BUCKET = 8


# 30 training plans (2 updates per epoch of 24 rows: 24 + 6), 10 validation
# and 9 test plans; one test plan has two windows.
_LENGTHS = (
    [20 + 7 * i for i in range(30)]
    + [30 + 5 * i for i in range(10)]
    + [40, 50, 60, 70, 80, 90, 100, 110, 600]
)
_SPLIT = [0] * 30 + [1] * 10 + [2] * 9


def _train(
    ds: data.SiceDataset,
    *,
    dropout: bool = True,
    on_epoch_end: Any = None,
    **kwargs: Any,
) -> tuple[trainer.RunResult, sice_model.SiceModel]:
  """Trains a tiny model on `ds` with `train_and_evaluate`.

  Args:
    ds: The dataset.
    dropout: Whether the model's dropout rates are the default (0.1) or 0.
    on_epoch_end: `train_and_evaluate`'s per-epoch callback.
    **kwargs: `TrainConfig` fields; the model's seed is the run's. The
      precision is fp32 (the tiny model's) unless given.

  Returns:
    The run's result and the trained model.
  """
  config = trainer.TrainConfig(**{"precision": "fp32", **kwargs})
  model = sice_testing.tiny_model(ds, config.seed, dropout=dropout)
  result = trainer.train_and_evaluate(
      config, ds, model, on_epoch_end=on_epoch_end
  )
  return result, model


def _leaves(module: nnx.Module, param_filter: Any) -> dict[str, np.ndarray]:
  """Copies of the variables matched by `param_filter`, keyed by path."""
  state = nnx.to_flat_state(nnx.state(module, param_filter))
  return {"/".join(map(str, path)): np.array(var[...]) for path, var in state}


def _variables(module: nnx.Module) -> dict[str, np.ndarray]:
  """Every variable of `module` (RNG keys as key data), keyed by path."""
  out = {}
  for path, var in nnx.to_flat_state(nnx.state(module)):
    value = var[...]
    if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
      value = jax.random.key_data(value)
    out["/".join(map(str, path))] = np.array(value)
  return out


def _relative_distance(
    got: dict[str, np.ndarray], want: dict[str, np.ndarray]
) -> float:
  """Relative L2 distance between two sets of leaves."""
  num = sum(float(np.sum((got[k] - want[k]) ** 2)) for k in want)
  den = sum(float(np.sum(want[k].astype(np.float64) ** 2)) for k in want)
  return math.sqrt(num / den)


@nnx.jit
def _numerator_gradient(
    model: sice_model.SiceModel, batch: dict[str, jax.Array]
) -> tuple[nnx.State, jax.Array]:
  """Gradient of the training loss's numerator (dropout off), denominator."""

  def numerator(m):
    out = trainer.train_loss_fn(m, batch, True)
    return out.primary_loss.unreduced_sum, out.primary_loss.denominator

  return nnx.grad(
      numerator, argnums=nnx.DiffState(0, nnx.LoRAParam), has_aux=True
  )(model)


@nnx.jit
def _eval_forward(
    model: sice_model.SiceModel, inputs: dict[str, jax.Array]
) -> jax.Array:
  return model(**inputs, deterministic=True)


_jit_train_loss = nnx.jit(
    trainer.train_loss_fn, static_argnames=("deterministic",)
)
_jit_eval_loss = nnx.jit(trainer.eval_loss_fn)


def _read_csv(path: str) -> list[dict[str, str]]:
  with open(path, newline="", encoding="utf-8") as f:
    return list(csv.DictReader(f))


def _prefetch_threads() -> list[threading.Thread]:
  """The input-prefetch threads that are running."""
  return [
      t
      for t in threading.enumerate()
      if t.name == runtime.PREFETCH_THREAD_NAME and t.is_alive()
  ]


@contextlib.contextmanager
def _watched_train_batches(fail_at: int | None = None):
  """Replaces `data.train_batches` by one that records who builds the batches.

  Args:
    fail_at: Raise a RuntimeError instead of building this (0-based) batch.

  Yields:
    The list of the threads that built the batches, one per batch built, in
    order.
  """
  builders = []
  real = data.train_batches

  def train_batches(*args, **kwargs):
    for i, batch in enumerate(real(*args, **kwargs)):
      if i == fail_at:
        raise RuntimeError(f"batch {i} failed")
      builders.append(threading.current_thread())
      yield batch

  with mock.patch.object(data, "train_batches", train_batches):
    yield builders


@contextlib.contextmanager
def _tiny_backbone(
    *,
    family: families.Family = families.family_for("bert", "bert"),
    vocab: int = sice_testing.TINY_VOCAB,
):
  """Makes `trainer.build_model` load a tiny random BERT of `vocab` ids.

  `families.load_backbone` builds `sice_testing.TINY_BERT` with that
  vocabulary and `families.family_of` gives `family` (a tiny backbone has no
  configuration to read).

  Yields:
    The `load_backbone` and `family_of` mocks, which record their calls.
  """

  # Any other keywords (the mesh, the weight sharding) reach it too.
  def load_backbone(name, *, lora, rngs, remat, policy, **kwargs):
    del name, remat, kwargs
    config = dataclasses.replace(sice_testing.TINY_BERT, vocab_size=vocab)
    return sice_testing.bert_encoder(config, lora, rngs=rngs, policy=policy)

  with (
      mock.patch.object(
          families, "load_backbone", side_effect=load_backbone
      ) as load,
      mock.patch.object(
          families, "family_of", return_value=family
      ) as family_of,
  ):
    yield load, family_of


class TrainRunTest(absltest.TestCase):
  """Checks of one 3-epoch run with the reference's TPC-H settings.

  The reference's 4 x 6 accumulation (`--batch_size 4 --grad_accum_steps 6`):
  each update runs as 6 micro-batches of 4 queries, packed into windows
  buckets of 16.
  """

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.tmp = tmp = tempfile.mkdtemp(dir=absltest.get_default_test_tmpdir())
    cls.ds = sice_testing.make_dataset(_LENGTHS, _SPLIT)
    cls.config = trainer.TrainConfig(
        output_dir=os.path.join(tmp, "out"),
        epochs=3,
        accumulation=(4, 6),
        precision="fp32",
    )
    cls.model = sice_testing.tiny_model(cls.ds)
    cls.before = _leaves(cls.model, nnx.Param)
    cls.result = trainer.train_and_evaluate(cls.config, cls.ds, cls.model)
    cls.steps_per_epoch = 2

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.tmp, ignore_errors=True)
    super().tearDownClass()

  def test_runs_the_paper_schedule(self):
    training = self.result.metrics["training"]
    self.assertEqual(training["steps_per_epoch"], self.steps_per_epoch)
    self.assertEqual(training["updates"], 3 * self.steps_per_epoch)
    self.assertEqual(self.result.trainer.train_steps, 6)
    self.assertFalse(training["early_stopped"])
    self.assertGreater(training["train_seconds"], 0.0)
    config = self.result.metrics["config"]
    self.assertEqual(config["accumulation"], [4, 6])
    # Each update runs as the reference's 6 micro-batches of 4 queries.
    self.assertIsNone(config["micro_batch"])
    self.assertEqual(config["resolved_micro_batch"], 4)
    self.assertEqual(config["gradient_accumulation_steps"], 6)
    self.assertEqual(config["resolved_eval_batch_size"], 4)
    self.assertEqual(self.result.trainer.config.gradient_accumulation_steps, 6)
    # 16 window slots per 6 queries of the micro-batch, rounded up.
    self.assertIsNone(config["window_bucket"])
    self.assertEqual(config["resolved_window_bucket"], 16)
    self.assertEqual(config["backbone_id"], "google/bert_uncased_L-2_H-256_A-4")
    self.assertEqual(
        self.result.metrics["num_rows"], {"train": 30, "val": 10, "test": 9}
    )

  def test_trainable_set_is_lora_canon_fusion_and_head(self):
    trainable = _leaves(self.model, nnx.LoRAParam)
    groups = {path.split("/")[0] for path in trainable}
    self.assertEqual(groups, {"encoder", "canon", "fusion", "head"})
    encoder_leaves = [p for p in trainable if p.startswith("encoder/")]
    self.assertNotEmpty(encoder_leaves)
    for path in encoder_leaves:
      self.assertRegex(path, r"/(query|value)/lora_[ab]$")
    self.assertEqual(
        nn_utils.count_params(self.model.encoder, nn_utils.TrainableParam), 0
    )
    for part in (self.model.canon, self.model.fusion, self.model.head):
      self.assertEqual(nn_utils.count_params(part, _FROZEN), 0)
    counts = self.result.metrics["parameters"]
    self.assertEqual(
        counts["trainable"],
        counts["lora"] + counts["canon"] + counts["fusion"] + counts["head"],
    )
    self.assertEqual(
        counts["trainable"], sum(v.size for v in trainable.values())
    )
    self.assertEqual(counts["lora"], 4 * 8 * 16)
    self.assertEqual(
        counts["frozen"],
        sum(v.size for v in _leaves(self.model, _FROZEN).values()),
    )

  def test_frozen_weights_unchanged_and_trainable_moved(self):
    after = _leaves(self.model, nnx.Param)
    frozen = _leaves(self.model, _FROZEN)
    self.assertNotEmpty(frozen)
    for path in frozen:
      np.testing.assert_array_equal(after[path], self.before[path], path)
    moved = {
        path.split("/")[0]
        for path, value in _leaves(self.model, nnx.LoRAParam).items()
        if not np.array_equal(value, self.before[path])
    }
    self.assertEqual(moved, {"encoder", "canon", "fusion", "head"})
    # LoRA B starts at zero and has moved; dead fusion queries never move.
    lora_b = self.model.encoder.layers[0].query.lora_b[...]
    self.assertGreater(float(jnp.max(jnp.abs(lora_b))), 0.0)
    block = self.model.fusion.blocks[0]
    np.testing.assert_array_equal(
        block.query.kernel[...], self.before["fusion/blocks/0/query/kernel"]
    )

  def test_metrics_json(self):
    path = os.path.join(self.config.output_dir, trainer.METRICS_FILE)
    with open(path, encoding="utf-8") as f:
      written = json.load(f)
    self.assertEqual(written, self.result.metrics)
    for split in ("val", "test"):
      self.assertEqual(set(written[split]), set(metrics.SUMMARY_KEYS))
      self.assertTrue(all(math.isfinite(v) for v in written[split].values()))
    test_rows = self.ds.indices("test")
    want = metrics.summarize(
        metrics.qerror(
            self.ds.normalizer.unnormalize(self.result.test_predictions),
            self.ds.eval_labels_ms(test_rows),
        )
    )
    for key, value in want.items():
      self.assertAlmostEqual(written["test"][key], value, places=9)

  def test_final_predictions_are_eval_mode_model_outputs(self):
    batches = data.eval_batches(
        self.ds, self.ds.indices("test"), batch_size=5, window_bucket=_BUCKET
    )
    inputs = [
        {k: jnp.asarray(b[k]) for k in data.MODEL_INPUT_KEYS} for b in batches
    ]
    want = np.concatenate([
        np.asarray(_eval_forward(self.model, x))[b["weights"] > 0]
        for x, b in zip(inputs, batches)
    ])
    np.testing.assert_allclose(
        self.result.test_predictions, want, rtol=1e-5, atol=1e-7
    )
    self.assertTrue(np.all((want > 0) & (want < 1)))

  def test_test_predictions_csv(self):
    rows = _read_csv(
        os.path.join(self.config.output_dir, trainer.PREDICTIONS_FILE)
    )
    self.assertEqual(
        list(rows[0]), ["row", "label_ms", "prediction_ms", "qerror"]
    )
    test_rows = self.ds.indices("test")
    self.assertEqual([int(r["row"]) for r in rows], list(test_rows))
    labels = np.array([float(r["label_ms"]) for r in rows])
    predictions = np.array([float(r["prediction_ms"]) for r in rows])
    np.testing.assert_array_equal(labels, self.ds.eval_labels_ms(test_rows))
    np.testing.assert_array_equal(
        predictions,
        self.ds.normalizer.unnormalize(self.result.test_predictions),
    )
    np.testing.assert_array_equal(
        [float(r["qerror"]) for r in rows],
        metrics.qerror_per_row(predictions, labels),
    )

  def test_history_has_every_epoch(self):
    history = self.result.metrics["history"]
    self.assertEqual([r["step"] for r in history], [0, 2, 4, 6])
    self.assertEqual([r["epoch"] for r in history], [None, 0, 1, 2])
    self.assertIsNone(history[0]["test"])
    for record in history[1:]:
      self.assertEqual(set(record["test"]), set(record["val"]))
    # The last epoch's summaries come from the trainer's evaluation pass and
    # the hook's test pass with the final weights.
    for split in ("val", "test"):
      for key, value in history[-1][split].items():
        self.assertAlmostEqual(
            value, self.result.metrics[split][key], delta=1e-5 * value
        )
    history_path = os.path.join(self.config.output_dir, trainer.HISTORY_FILE)
    with open(history_path, encoding="utf-8") as f:
      lines = [json.loads(line) for line in f]
    self.assertEqual(lines, history)

  def test_logged_metrics(self):
    logger = self.result.trainer.metrics_logger
    for mode in ("eval", "test"):
      q90 = logger.get_metric_history("", "qerror_q90", mode)
      self.assertLen(q90, 4 if mode == "eval" else 3)
    self.assertFalse(
        logger.metric_exists("", trainer.PREDICTION_KEY, "eval")
    )
    np.testing.assert_allclose(
        logger.get_metric_history("", "learning_rate", "train"), 1e-4
    )
    # One training loss and gradient norm per update, not per micro-step.
    self.assertLen(logger.get_metric_history("", "loss", "train"), 6)
    grad_norms = logger.get_metric_history("", "grad_norm", "train")
    self.assertLen(grad_norms, 6)
    self.assertTrue(np.all(np.asarray(grad_norms) > 0))
    # The evaluation loss is the mean squared error over the validation rows.
    val_rows = self.ds.indices("val")
    want = np.mean(
        np.square(
            self.result.val_predictions.astype(np.float64)
            - self.ds.norm_labels[val_rows]
        )
    )
    eval_loss = logger.get_metric_history("", "loss", "eval")[-1]
    np.testing.assert_allclose(eval_loss, want, rtol=1e-5)


class LossTest(absltest.TestCase):
  """The training and evaluation losses on single batches."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.ds = sice_testing.make_dataset(_LENGTHS, _SPLIT)
    cls.model = sice_testing.tiny_model(cls.ds)

  def _predict(self, batch: dict[str, np.ndarray]) -> np.ndarray:
    inputs = {k: jnp.asarray(batch[k]) for k in data.MODEL_INPUT_KEYS}
    return np.asarray(_eval_forward(self.model, inputs), np.float64)

  def _train_batches(self, **kwargs: Any) -> list[dict[str, np.ndarray]]:
    """One epoch of training batches of 24-row updates."""
    return list(
        data.train_batches(
            self.ds,
            self.ds.indices("train"),
            batch_size=24,
            num_epochs=1,
            seed=0,
            window_bucket=_BUCKET,
            **kwargs,
        )
    )

  def test_train_loss_reproduces_the_accumulated_mse(self):
    # The epoch's last batch is a short accumulation cycle: micro-batches of
    # 4 and 2 rows, each MSE divided by the 6 accumulation steps.
    batch = self._train_batches(accumulation=(4, 6))[-1]
    out = _jit_train_loss(self.model, batch, deterministic=True)
    errors = np.square(self._predict(batch) - batch["labels"])
    want = (np.mean(errors[:4]) + np.mean(errors[4:6])) / 6
    np.testing.assert_allclose(out.primary_loss.unreduced_sum, want, rtol=1e-6)
    # 24 row slots with denominator shares of 1/24 (float32).
    self.assertAlmostEqual(float(out.primary_loss.denominator), 1.0, places=6)
    self.assertEqual(out.aux_metrics, {})

  def _update_gradient(
      self, batches: Sequence[dict[str, np.ndarray]]
  ) -> dict[str, np.ndarray]:
    """What PeftTrainer applies for an update: sum(grads) / sum(denoms)."""
    total, denominator = {}, 0.0
    for batch in batches:
      grads, batch_denominator = _numerator_gradient(
          self.model, {k: jnp.asarray(v) for k, v in batch.items()}
      )
      for path, value in nnx.to_flat_state(grads):
        key = "/".join(map(str, path))
        total[key] = total.get(key, 0.0) + np.asarray(value[...], np.float64)
      denominator += float(batch_denominator)
    return {k: v / denominator for k, v in total.items()}

  def test_micro_batch_gradients_add_up_to_the_update(self):
    # The epoch's short last update (6 rows), as one batch or as 3
    # micro-batches of 8 (two without a real row), in both weighting modes.
    for accumulation in ((4, 6), None):
      updates = [
          self._train_batches(accumulation=accumulation, micro_batch=m)[
              -(24 // m) :
          ]
          for m in (24, 8)
      ]
      self.assertLen(updates[1], 3)
      want, got = map(self._update_gradient, updates)
      self.assertGreater(sum(float(np.sum(v**2)) for v in want.values()), 0)
      self.assertLess(_relative_distance(got, want), 1e-5, accumulation)

  def test_only_the_train_loss_uses_dropout(self):
    # Every dropout site runs once per loss call: in training mode for the
    # training loss, in evaluation mode for the evaluation loss. The losses
    # are only traced (jax.eval_shape), not compiled or run.
    batch = data.eval_batches(
        self.ds, self.ds.indices("train")[:4], batch_size=4, window_bucket=4
    )[0]
    graphdef, state = nnx.split(self.model)
    original = nnx.Dropout.__call__
    for loss_fn, deterministic in (
        (trainer.train_loss_fn, False),
        (trainer.eval_loss_fn, True),
    ):
      calls, merged = [], []

      def record(module, *args, **kwargs):
        calls.append((id(module), kwargs.get("deterministic")))
        return original(module, *args, **kwargs)

      def loss(state):
        merged.append(nnx.merge(graphdef, state))
        return loss_fn(merged[-1], batch)  # pylint: disable=cell-var-from-loop

      with mock.patch.object(nnx.Dropout, "__call__", record):
        jax.eval_shape(loss, state)
      sites = [
          id(node)
          for _, node in nnx.iter_graph(merged[-1])
          if isinstance(node, nnx.Dropout)
      ]
      self.assertNotEmpty(sites)
      self.assertCountEqual([i for i, _ in calls], sites)
      self.assertEqual({d for _, d in calls}, {deterministic})

  def test_eval_loss_is_the_mean_over_real_rows(self):
    rows = self.ds.indices("val")[:7]
    batch = data.eval_batches(
        self.ds, rows, batch_size=12, window_bucket=_BUCKET
    )[0]
    out = _jit_eval_loss(self.model, batch)
    predictions = self._predict(batch)
    np.testing.assert_allclose(
        out.aux_metrics[trainer.PREDICTION_KEY], predictions, rtol=1e-6
    )
    errors = np.square(predictions[:7] - batch["labels"][:7])
    np.testing.assert_allclose(
        out.primary_loss.unreduced_sum, np.sum(errors), rtol=1e-6
    )
    self.assertEqual(float(out.primary_loss.denominator), 7.0)
    # Padding rows (weight 0) do not count.
    padded = dict(batch, labels=batch["labels"].copy())
    padded["labels"][7:] = 0.5
    np.testing.assert_allclose(
        _jit_eval_loss(self.model, padded).primary_loss.compute(),
        out.primary_loss.compute(),
        rtol=1e-7,
    )

  def test_predictions_do_not_depend_on_the_packing(self):
    rows = np.concatenate([self.ds.indices("test"), self.ds.indices("val")])
    want = trainer.predict(
        self.model, data.eval_batches(self.ds, rows, batch_size=24)
    )
    self.assertLen(want, len(rows))
    for batch_size, bucket in ((24, 1), (1, 1), (5, 256)):
      batches = data.eval_batches(
          self.ds, rows, batch_size=batch_size, window_bucket=bucket
      )
      np.testing.assert_allclose(
          trainer.predict(self.model, batches),
          want,
          rtol=1e-6,
          atol=1e-7,
          err_msg=f"batch_size={batch_size}, window_bucket={bucket}",
      )


class TrainingBehaviourTest(absltest.TestCase):
  """Whole runs: learning, early stopping, seeding, devices."""

  def _run(
      self, workload: str = "syn", validation: bool = True, **kwargs: Any
  ) -> trainer.RunResult:
    """Runs the trainer on a dataset with 24 training rows (1 update/epoch).

    Args:
      workload: Workload name of the dataset.
      validation: Whether the dataset has validation rows; without them the
        trainer neither evaluates nor compiles an evaluation step.
      **kwargs: `TrainConfig` fields (default window bucket: `_BUCKET`).

    Returns:
      The run's result.
    """
    tmp = self.create_tempdir().full_path
    lengths = [20 + 9 * i for i in range(34)]
    split = [0] * 24 + ([1] * 6 if validation else [2] * 6) + [2] * 4
    ds = sice_testing.make_dataset(
        lengths, split, workload=workload, log_label_range=(8.5, 9.5)
    )
    kwargs = {"window_bucket": _BUCKET, **kwargs}
    result, _ = _train(ds, output_dir=os.path.join(tmp, "out"), **kwargs)
    return result

  def test_loss_decreases(self):
    result = self._run(epochs=10, lr=3e-3, canon_lr=3e-3)
    self.assertIsNone(result.metrics["config"]["accumulation"])
    losses = result.trainer.metrics_logger.get_metric_history(
        "", "loss", "train"
    )
    self.assertLen(losses, 10)
    self.assertLess(np.mean(losses[-3:]), 0.5 * np.mean(losses[:3]))
    val_losses = [r["val_loss"] for r in result.metrics["history"]]
    self.assertLess(val_losses[-1], 0.25 * val_losses[0])

  def test_accumulation_comes_from_the_config(self):
    # The loss weights and micro-batches follow `accumulation` and
    # `batch_size`, not the workload: TPC-H without accumulation, syn with
    # the reference's 4 x 6, TPC-H with updates of 8 queries.
    for workload, kwargs, want in (
        ("tpch", {}, (None, 24, 1, 1)),
        ("syn", {"accumulation": (4, 6)}, ([4, 6], 4, 6, 1)),
        ("tpch", {"batch_size": 8}, (None, 8, 1, 3)),
    ):
      with mock.patch.object(
          data, "train_batches", wraps=data.train_batches
      ) as batches:
        result = self._run(
            workload=workload, validation=False, epochs=1, **kwargs
        )
      config = result.metrics["config"]
      got = (
          config["accumulation"],
          config["resolved_micro_batch"],
          config["gradient_accumulation_steps"],
          result.trainer.train_steps,
      )
      self.assertEqual(got, want, workload)
      self.assertEqual(
          batches.call_args.kwargs["accumulation"],
          kwargs.get("accumulation"),
          workload,
      )

  def test_early_stop_ends_training(self):
    # With zero learning rates the validation P90 never improves: epoch 1
    # sets the best value, epochs 2 and 3 do not improve, training stops.
    with (
        mock.patch.object(trainer, "EARLY_STOP_AFTER_EPOCH", 1),
        mock.patch.object(trainer, "EARLY_STOP_PATIENCE", 2),
    ):
      result = self._run(epochs=8, lr=0.0, canon_lr=0.0, early_stop=True)
    training = result.metrics["training"]
    self.assertTrue(training["early_stopped"])
    self.assertEqual(training["stop_epoch"], 3)
    self.assertEqual(training["updates"], 4)
    self.assertEqual(result.trainer.train_steps, 4)
    self.assertEqual(
        [r["epoch"] for r in result.metrics["history"]], [None, 0, 1, 2, 3]
    )

  def test_same_seed_same_run(self):
    kwargs = dict(validation=False, epochs=1, seed=3, lr=3e-3, canon_lr=3e-3)
    first = self._run(**kwargs)
    with mock.patch.object(
        data, "train_batches", wraps=data.train_batches
    ) as batches:
      second = self._run(**kwargs)
    np.testing.assert_array_equal(
        first.test_predictions, second.test_predictions
    )
    # The seed also orders the data (the initialisation and dropout streams
    # are `build_model`'s: HelpersTest.test_build_model).
    self.assertEqual(batches.call_args.kwargs["seed"], 3)

  def test_data_parallel_matches_one_device(self):
    if jax.device_count() < 2:
      self.skipTest(
          "Needs 2 devices, e.g."
          " XLA_FLAGS=--xla_force_host_platform_device_count=2."
      )
    # Micro-batches of 4: each splits its rows and its packed windows.
    single = self._run(epochs=2, seed=5, micro_batch=4)
    parallel = self._run(epochs=2, seed=5, micro_batch=4, data_parallel=2)
    np.testing.assert_allclose(
        parallel.test_predictions, single.test_predictions, rtol=1e-5
    )

  def test_data_parallel_degree_of_the_default_sizes_uses_both_devices(self):
    if jax.device_count() != 2:
      self.skipTest(
          "Needs exactly 2 devices, e.g."
          " XLA_FLAGS=--xla_force_host_platform_device_count=2."
      )
    # What `run.run` does: the micro-batch of 4 queries gives the default
    # evaluation batch (4) and window bucket (16) and so the degree.
    config = trainer.TrainConfig(output_dir="unused", micro_batch=4)
    degree = runtime.data_parallel_degree(
        jax.device_count(), *trainer.batch_shapes(config)
    )
    self.assertEqual(degree, 2)
    single = self._run(
        epochs=2, seed=5, micro_batch=4, window_bucket=None, data_parallel=1
    )
    parallel = self._run(
        epochs=2,
        seed=5,
        micro_batch=4,
        window_bucket=None,
        data_parallel=degree,
    )
    self.assertEqual(parallel.metrics["config"]["data_parallel"], 2)
    self.assertLen(parallel.metrics["config"]["devices"], 2)
    np.testing.assert_allclose(
        parallel.test_predictions, single.test_predictions, rtol=1e-5
    )

  def test_data_parallel_degree_falls_back_when_a_size_does_not_divide(self):
    if jax.device_count() != 2:
      self.skipTest(
          "Needs exactly 2 devices, e.g."
          " XLA_FLAGS=--xla_force_host_platform_device_count=2."
      )
    # Micro-batches of 3 queries cannot be split over 2 devices (the trainer
    # raises for data_parallel=2, as in the test below), so the degree falls
    # back to 1 and the run trains on one of the two devices.
    config = trainer.TrainConfig(output_dir="unused", micro_batch=3)
    degree = runtime.data_parallel_degree(
        jax.device_count(), *trainer.batch_shapes(config)
    )
    self.assertEqual(degree, 1)
    result = self._run(
        epochs=1,
        validation=False,
        micro_batch=3,
        window_bucket=None,
        data_parallel=degree,
    )
    self.assertEqual(result.metrics["config"]["data_parallel"], 1)
    self.assertLen(result.metrics["config"]["devices"], 1)

  def test_data_parallel_needs_a_divisible_window_bucket(self):
    # The packed window axis is split over the devices too.
    with self.assertRaisesRegex(ValueError, "window_bucket=63"):
      self._run(epochs=1, data_parallel=2, window_bucket=63)

  def test_data_parallel_needs_a_divisible_micro_batch(self):
    # Every micro-batch is split over the devices. Training on job (which the
    # reference only evaluates) is also flagged.
    with (
        self.assertLogs(level="WARNING") as logs,
        self.assertRaisesRegex(ValueError, "micro_batch=3"),
    ):
      self._run(workload="job", epochs=1, data_parallel=2, micro_batch=3)
    self.assertTrue(
        any("weights trained on syn" in line for line in logs.output),
        logs.output,
    )

  def test_data_parallel_needs_a_mesh_of_its_degree(self):
    # The mesh the model was built on splits batches over its `fsdp` axis.
    ds = sice_testing.make_dataset(_LENGTHS, _SPLIT)
    mesh = jax.make_mesh(
        (1, 1),
        ("fsdp", "tp"),
        axis_types=(jax.sharding.AxisType.Auto,) * 2,
        devices=jax.devices()[:1],
    )
    config = trainer.TrainConfig(
        output_dir="unused",
        micro_batch=4,
        window_bucket=_BUCKET,
        data_parallel=2,
        precision="fp32",
    )
    with self.assertRaisesRegex(
        ValueError, r"data_parallel=2 needs a mesh of 2 devices on its 'fsdp'"
    ):
      trainer.train_and_evaluate(
          config, ds, sice_testing.tiny_model(ds), mesh=mesh
      )


class InputPrefetchTest(absltest.TestCase):
  """The training batches are built on a background thread (`runtime.prefetch`).

  The datasets have 24 training rows, so an update is one micro-batch of 24
  queries and every epoch one batch.
  """

  def _run(self, **kwargs: Any) -> trainer.RunResult:
    """Trains on a dataset with 24 training rows and no validation rows."""
    tmp = self.create_tempdir().full_path
    split = [0] * 24 + [2] * 6
    ds = sice_testing.make_dataset([20 + 9 * i for i in range(30)], split)
    kwargs = {"window_bucket": _BUCKET, **kwargs}
    result, _ = _train(ds, output_dir=os.path.join(tmp, "out"), **kwargs)
    return result

  def test_batches_are_built_off_the_training_thread(self):
    with _watched_train_batches() as builders:
      result = self._run(epochs=3)
    self.assertEqual(result.trainer.train_steps, 3)
    self.assertLen(builders, 3)
    self.assertNotIn(threading.current_thread(), builders)
    self.assertEqual({t.name for t in builders}, {runtime.PREFETCH_THREAD_NAME})
    self.assertEmpty(_prefetch_threads())

  def test_the_trainer_trains_on_the_prefetched_batches(self):
    seen = {}
    real_prefetch, real_train = runtime.prefetch, trainer.SiceTrainer.train

    def prefetch(batches, *args, **kwargs):
      seen["source"] = batches
      seen["prefetched"] = real_prefetch(batches, *args, **kwargs)
      return seen["prefetched"]

    def train(self_, train_ds, *args, **kwargs):
      seen["trained_on"] = train_ds
      return real_train(self_, train_ds, *args, **kwargs)

    with (
        mock.patch.object(runtime, "prefetch", prefetch),
        mock.patch.object(trainer.SiceTrainer, "train", train),
    ):
      self._run(epochs=2)
    self.assertIs(seen["trained_on"], seen["prefetched"])
    # The source is `data.train_batches`' generator, not a list.
    self.assertIsInstance(seen["source"], types.GeneratorType)

  def test_prefetching_does_not_change_the_run(self):
    # The batches arrive in the order they are built, so a run is the same as
    # one that builds them itself.
    def no_prefetch(batches, *args, **kwargs):
      del args, kwargs
      return contextlib.nullcontext(batches)

    kwargs = dict(epochs=3, seed=4, lr=3e-3, canon_lr=3e-3)
    prefetched = self._run(**kwargs)
    with mock.patch.object(runtime, "prefetch", no_prefetch):
      plain = self._run(**kwargs)
    np.testing.assert_array_equal(
        prefetched.test_predictions, plain.test_predictions
    )

  def test_the_thread_ends_when_training_stops_early(self):
    # 8 batches, of which training takes the first and one more: the producer
    # is left blocked on a full queue with batches still to build.
    with _watched_train_batches() as builders:
      result = self._run(epochs=8, max_steps=1)
    self.assertEqual(result.trainer.train_steps, 1)
    self.assertLess(len(builders), 8)
    self.assertEmpty(_prefetch_threads())

  def test_the_thread_ends_when_training_raises(self):
    with (
        _watched_train_batches() as builders,
        mock.patch.object(
            trainer.EpochEvaluator,
            "on_train_step_start",
            side_effect=RuntimeError("step failed"),
        ),
        self.assertRaisesRegex(RuntimeError, "step failed"),
    ):
      self._run(epochs=8)
    self.assertLess(len(builders), 8)
    self.assertEmpty(_prefetch_threads())

  def test_an_error_building_a_batch_fails_the_run(self):
    with (
        _watched_train_batches(fail_at=2),
        self.assertRaisesRegex(RuntimeError, "batch 2 failed"),
    ):
      self._run(epochs=8)
    self.assertEmpty(_prefetch_threads())

  def test_evaluation_without_training_builds_no_batches(self):
    with (
        _watched_train_batches() as builders,
        mock.patch.object(
            runtime, "prefetch", wraps=runtime.prefetch
        ) as prefetch,
    ):
      result = self._run(eval_only=True)
    self.assertEqual(result.trainer.train_steps, 0)
    self.assertEmpty(builders)
    prefetch.assert_not_called()
    self.assertEmpty(_prefetch_threads())


class MicroBatchAndResumeTest(absltest.TestCase):
  """Micro-batching and resuming reproduce one uninterrupted run.

  The model has every dropout rate at 0, so runs with different micro-batch
  sizes compute the same updates up to float32 rounding. TPC-H-like data:
  30 training rows (updates of 24 and 6 rows per epoch, the reference's
  4 x 6 accumulation weights; three plans have 2 windows) and 5 test rows,
  no validation rows (no evaluation step to compile); 1 epoch.
  """

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.tmp = tmp = tempfile.mkdtemp(dir=absltest.get_default_test_tmpdir())
    lengths = [20 + 7 * i for i in range(30)] + [30, 40, 50, 60, 70]
    for i in (3, 17, 28):
      lengths[i] = 520 + 10 * i
    cls.ds = sice_testing.make_dataset(lengths, [0] * 30 + [2] * 5)
    cls.checkpoints = os.path.join(tmp, "ckpt")
    # One forward pass per update (default window bucket 64).
    cls.whole, cls.whole_model = cls._run(micro_batch=24)
    # Micro-batches of 4 (6 per update, some without a real row, default
    # window bucket 16), stopped after the epoch's first update and resumed
    # from its checkpoint.
    cls.first, _ = cls._run(max_steps=1, checkpoint_dir=cls.checkpoints)
    cls.evaluated, _ = cls._run(checkpoint_dir=cls.checkpoints, eval_only=True)
    cls.resumed, cls.resumed_model = cls._run(checkpoint_dir=cls.checkpoints)

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.tmp, ignore_errors=True)
    super().tearDownClass()

  @classmethod
  def _run(
      cls, **kwargs: Any
  ) -> tuple[trainer.RunResult, sice_model.SiceModel]:
    """Trains the dropout-free tiny model; `kwargs` override the config."""
    return _train(
        cls.ds,
        dropout=False,
        output_dir=tempfile.mkdtemp(dir=cls.tmp),
        epochs=1,
        lr=1e-3,
        canon_lr=1e-3,
        accumulation=(4, 6),
        **kwargs,
    )

  def test_micro_batches_and_resume_reproduce_the_whole_run(self):
    for result, micro_steps, bucket in (
        (self.whole, 1, 64),
        (self.resumed, 6, 16),
    ):
      config = result.metrics["config"]
      self.assertEqual(config["gradient_accumulation_steps"], micro_steps)
      self.assertEqual(config["resolved_window_bucket"], bucket)
    self.assertLess(
        _relative_distance(
            _leaves(self.resumed_model, nnx.LoRAParam),
            _leaves(self.whole_model, nnx.LoRAParam),
        ),
        1e-6,
    )
    for name in ("loss", "grad_norm"):
      got = [
          v
          for r in (self.first, self.resumed)
          for v in r.trainer.metrics_logger.get_metric_history(
              "", name, "train"
          )
      ]
      np.testing.assert_allclose(
          got,
          self.whole.trainer.metrics_logger.get_metric_history(
              "", name, "train"
          ),
          rtol=2e-5,
          err_msg=name,
      )

  def test_resume_starts_at_the_next_update(self):
    # Interrupted after the epoch's first update: the resumed run skips that
    # update's 6 micro-batches and runs only the short one.
    self.assertEqual(self.first.trainer.train_steps, 1)
    self.assertTrue(os.path.isdir(os.path.join(self.checkpoints, "1")))
    self.assertEqual(self.resumed.trainer.train_steps, 2)
    self.assertLen(
        self.resumed.trainer.metrics_logger.get_metric_history(
            "", "loss", "train"
        ),
        1,
    )

  def test_eval_only_evaluates_a_checkpoint(self):
    # Evaluated between the interrupted and the resumed run: the weights of
    # update 1, exactly as the interrupted run ended.
    self.assertEqual(self.evaluated.trainer.train_steps, 1)
    self.assertEqual(self.evaluated.metrics["history"], [])
    np.testing.assert_allclose(
        self.evaluated.test_predictions, self.first.test_predictions, rtol=1e-6
    )
    empty = os.path.join(tempfile.mkdtemp(dir=self.tmp), "empty")
    with self.assertRaisesRegex(ValueError, "No checkpoint"):
      self._run(checkpoint_dir=empty, eval_only=True)


class ResumeTest(absltest.TestCase):
  """A run interrupted and resumed from its checkpoint is the whole run.

  Every dropout is on, so the resumed run must continue the dropout streams
  where the interrupted run stopped, besides the trained weights, optimizer
  state and data position that Tunix restores. The `TrainRunTest` data (2
  updates per epoch: 24 + 6 rows, the reference's 4 x 6 accumulation); 2
  epochs, a checkpoint every epoch.
  """

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.tmp = tempfile.mkdtemp(dir=absltest.get_default_test_tmpdir())
    cls.ds = sice_testing.make_dataset(_LENGTHS, _SPLIT)
    cls.epoch_records = []
    cls.whole, cls.whole_model = cls._run(
        "whole", on_epoch_end=cls.epoch_records.append
    )
    # Interrupted after update 3, in the second epoch, then run again.
    cls.first, _ = cls._run("resumed", max_steps=3)
    cls.resumed, cls.resumed_model = cls._run("resumed")

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.tmp, ignore_errors=True)
    super().tearDownClass()

  @classmethod
  def _run(
      cls, checkpoints: str, **kwargs: Any
  ) -> tuple[trainer.RunResult, sice_model.SiceModel]:
    """A 2-epoch run with checkpoints in `tmp/checkpoints`."""
    return _train(
        cls.ds,
        output_dir=tempfile.mkdtemp(dir=cls.tmp),
        epochs=2,
        accumulation=(4, 6),
        window_bucket=_BUCKET,
        checkpoint_dir=os.path.join(cls.tmp, checkpoints),
        checkpoint_every_epochs=1,
        **kwargs,
    )

  def test_resumed_run_is_the_whole_run(self):
    self.assertEqual(self.first.trainer.train_steps, 3)
    self.assertEqual(self.resumed.trainer.train_steps, 4)
    # The resumed run made only the last update.
    self.assertLen(
        self.resumed.trainer.metrics_logger.get_metric_history(
            "", "loss", "train"
        ),
        1,
    )
    # The same trained weights and dropout stream positions.
    for kind in (nnx.LoRAParam, nnx.RngCount):
      want = _leaves(self.whole_model, kind)
      got = _leaves(self.resumed_model, kind)
      self.assertEqual(list(got), list(want))
      for path, value in want.items():
        np.testing.assert_array_equal(got[path], value, path)
    np.testing.assert_array_equal(
        self.resumed.test_predictions, self.whole.test_predictions
    )

  def test_resumed_history_has_every_epoch(self):
    # The interrupted run's evaluations come with its checkpoint; the
    # resumed run also evaluates the weights it starts from (update 3).
    history = self.resumed.metrics["history"]
    self.assertEqual([r["step"] for r in history], [0, 2, 3, 4])

    def epochs(result):
      return [r for r in result.metrics["history"] if r["epoch"] is not None]

    self.assertEqual(epochs(self.resumed), epochs(self.whole))

  def test_epoch_callback_gets_each_epoch(self):
    self.assertEqual(
        self.epoch_records,
        [r for r in self.whole.metrics["history"] if r["epoch"] is not None],
    )

  def test_resume_keeps_early_stopping(self):
    # Zero learning rates: the validation P90 never improves, so with
    # patience 2 from epoch 1 training stops after epoch 3 (4 updates of 24
    # rows). Interrupted after epoch 2, the resumed run stops there too.
    tmp = self.create_tempdir().full_path
    lengths = [20 + 9 * i for i in range(34)]
    ds = sice_testing.make_dataset(
        lengths, [0] * 24 + [1] * 6 + [2] * 4, log_label_range=(8.5, 9.5)
    )
    kwargs = dict(
        epochs=8,
        lr=0.0,
        canon_lr=0.0,
        early_stop=True,
        window_bucket=_BUCKET,
        checkpoint_dir=os.path.join(tmp, "checkpoints"),
        checkpoint_every_epochs=1,
    )
    with (
        mock.patch.object(trainer, "EARLY_STOP_AFTER_EPOCH", 1),
        mock.patch.object(trainer, "EARLY_STOP_PATIENCE", 2),
    ):
      _train(ds, output_dir=os.path.join(tmp, "first"), max_steps=3, **kwargs)
      result, _ = _train(ds, output_dir=os.path.join(tmp, "second"), **kwargs)
    training = result.metrics["training"]
    self.assertEqual((training["stop_epoch"], training["updates"]), (3, 4))
    self.assertEqual(
        [r["epoch"] for r in result.metrics["history"]], [None, 0, 1, 2, 3]
    )


class WeightsTest(absltest.TestCase):
  """Final weights: saving, loading and evaluating them."""

  def test_save_and_load_weights(self):
    ds = sice_testing.make_dataset([20, 30, 40], [0, 1, 2])
    saved = sice_testing.tiny_model(ds, 1)
    loaded = sice_testing.tiny_model(ds, 2, encoder_seed=1)
    frozen = _leaves(loaded, _FROZEN)
    path = os.path.join(self.create_tempdir().full_path, "final")
    trainer.save_weights(saved, path, updates=7)
    self.assertEqual(trainer.load_weights(loaded, path), 7)
    # The trained weights are the saved ones, the frozen backbone's are not
    # saved (they are the pretrained ones).
    want, got = _leaves(saved, nnx.LoRAParam), _leaves(loaded, nnx.LoRAParam)
    self.assertEqual(list(got), list(want))
    for path, value in want.items():
      np.testing.assert_array_equal(got[path], value, path)
    for path, value in _leaves(loaded, _FROZEN).items():
      np.testing.assert_array_equal(value, frozen[path], path)

  def test_eval_only_without_a_checkpoint_dir_evaluates_the_model(self):
    ds = sice_testing.make_dataset(_LENGTHS, _SPLIT)
    result, model = _train(
        ds,
        output_dir=self.create_tempdir().full_path,
        eval_only=True,
        window_bucket=_BUCKET,
    )
    self.assertEqual(result.trainer.train_steps, 0)
    self.assertEqual(result.metrics["history"], [])
    batches = data.eval_batches(
        ds, ds.indices("test"), batch_size=24, window_bucket=_BUCKET
    )
    np.testing.assert_array_equal(
        result.test_predictions, trainer.predict(model, batches)
    )


class HelpersTest(parameterized.TestCase):
  """Defaults, model building and the early-stopping rule."""

  @parameterized.parameters(
      (1, 1, 16),
      (4, 1, 16),
      (6, 1, 16),
      (7, 1, 32),
      (8, 1, 32),
      (12, 1, 32),
      (24, 1, 64),
      (4, 4, 16),
      (24, 8, 64),
      (6, 3, 18),
      (12, 12, 36),
  )
  def test_default_window_bucket(self, micro_batch, data_parallel, want):
    self.assertEqual(
        trainer.default_window_bucket(micro_batch, data_parallel), want
    )

  @parameterized.parameters(
      # (TrainConfig fields, (micro-batch, evaluation batch, window bucket))
      ({}, (24, 24, 64)),
      ({"accumulation": (4, 6)}, (4, 4, 16)),
      ({"micro_batch": 8}, (8, 8, 32)),
      ({"batch_size": 8}, (8, 8, 32)),
      # Given sizes are kept.
      ({"micro_batch": 8, "eval_batch_size": 5, "window_bucket": 7}, (8, 5, 7)),
      ({"accumulation": (4, 6), "eval_batch_size": 12}, (4, 12, 16)),
      # The default window bucket is a multiple of data_parallel, a given one
      # is not rounded (it must divide).
      ({"accumulation": (4, 6), "data_parallel": 3}, (4, 4, 18)),
      ({"window_bucket": 10, "data_parallel": 3}, (24, 24, 10)),
      # Plans of one window: one window per query of the micro-batch.
      ({"accumulation": (4, 6), "single_window": True}, (4, 4, 4)),
      ({"single_window": True, "data_parallel": 5}, (24, 24, 25)),
      ({"single_window": True, "window_bucket": 7}, (24, 24, 7)),
      # A window chunk, rounded up to a multiple of data_parallel, rounds the
      # bucket, given or default, up to a multiple of it.
      ({"accumulation": (4, 6), "window_chunk": 6}, (4, 4, 18)),
      ({"window_bucket": 7, "window_chunk": 4}, (24, 24, 8)),
      ({"window_bucket": 8, "window_chunk": 4}, (24, 24, 8)),
      ({"window_chunk": 3, "data_parallel": 2}, (24, 24, 64)),
      (
          {"window_bucket": 10, "window_chunk": 3, "data_parallel": 3},
          (24, 24, 12),
      ),
  )
  def test_batch_shapes(self, fields, want):
    config = trainer.TrainConfig(output_dir="unused", **fields)
    shapes = trainer.batch_shapes(config)
    self.assertEqual(tuple(shapes), want)
    self.assertEqual(
        (shapes.micro_batch, shapes.eval_batch_size, shapes.window_bucket), want
    )

  def test_window_chunk_must_be_positive(self):
    # None, not 0, encodes every window at once (`--tpu_window_chunk 0`).
    config = trainer.TrainConfig(output_dir="unused", window_chunk=0)
    with self.assertRaisesRegex(ValueError, "window_chunk=0 must be at least"):
      trainer.batch_shapes(config)

  def test_accumulation_needs_its_batch_size(self):
    config = trainer.TrainConfig(
        output_dir="unused", batch_size=12, accumulation=(4, 6)
    )
    # Checked before the model (None here) is used.
    with self.assertRaisesRegex(ValueError, "needs batch_size=24, not 12"):
      trainer.train_and_evaluate(
          config, sice_testing.make_dataset(_LENGTHS, _SPLIT), None
      )

  def test_early_stop_rule_matches_the_reference_loop(self):
    rng = np.random.default_rng(0)
    for trial in range(200):
      after, patience = int(rng.integers(0, 4)), int(rng.integers(1, 4))
      p90s = rng.integers(1, 6, size=12).astype(float)
      if trial % 10 == 0:
        p90s[rng.integers(0, 12)] = np.nan
      # evaluation/trainer.py:990-1008, transcribed.
      want, best, wait = None, math.inf, 0
      for epoch, p90 in enumerate(p90s):
        if epoch >= after:
          if p90 < best:
            best, wait = p90, 0
          else:
            wait += 1
          if wait >= patience:
            want = epoch
            break
      hook = trainer.EpochEvaluator(
          _NoRows(),
          steps_per_epoch=1,
          val_batches=[],
          test_batches=[],
          early_stop=True,
          history_path="unused",
      )
      got = None
      with (
          mock.patch.object(trainer, "EARLY_STOP_AFTER_EPOCH", after),
          mock.patch.object(trainer, "EARLY_STOP_PATIENCE", patience),
      ):
        for epoch, p90 in enumerate(p90s):
          if hook.update_early_stop(epoch, p90):
            got = epoch
            break
      self.assertEqual(got, want, (after, patience, p90s))

  def test_build_model(self):
    # `build_model` with a tiny backbone in place of the pretrained one.
    ds = sice_testing.make_dataset(_LENGTHS, _SPLIT)
    loaded, meshes = [], []

    def build(vocab=sice_testing.TINY_VOCAB, mesh=None, **kwargs):
      config = trainer.TrainConfig(output_dir="unused", **kwargs)
      with _tiny_backbone(vocab=vocab) as (load, _):
        model = trainer.build_model(config, ds, mesh=mesh)
      (name,), load_kwargs = load.call_args
      loaded.append((name, load_kwargs["remat"]))
      meshes.append(load_kwargs["mesh"])
      return model

    first = _variables(build(seed=3))
    self.assertEqual(loaded[-1], ("bert2", False))
    same, other = _variables(build(seed=3)), _variables(build(seed=4))
    # The seed fixes every weight and dropout stream; another seed changes
    # those of the backbone and of the rest.
    self.assertEqual(list(same), list(first))
    for path, value in first.items():
      np.testing.assert_array_equal(same[path], value, path)
    for part in ("encoder/", "canon/", "fusion/", "head/"):
      self.assertTrue(
          any(
              not np.array_equal(other[path], value)
              for path, value in first.items()
              if path.startswith(part)
          ),
          part,
      )
    self.assertEqual(
        build().config.canon, canon.CanonConfig.from_dims(ds.canon_dims)
    )
    build(backbone="/my/bert", remat=True)
    self.assertEqual(loaded[-1], ("/my/bert", True))
    # The model encodes the windows in chunks of `effective_window_chunk`.
    self.assertEqual(build(window_chunk=4).config.window_chunk, 4)
    # The backbone is loaded onto the run's mesh (none for one device).
    mesh = object()
    build(mesh=mesh)
    self.assertIsNone(meshes[0])
    self.assertIs(meshes[-1], mesh)
    # Token ids beyond the backbone's vocabulary would be read as others.
    with self.assertRaisesRegex(ValueError, "vocabulary"):
      build(vocab=100)

  @parameterized.parameters(True, False)
  def test_build_model_sets_mean_pool_from_family(self, causal):
    # A causal decoder fuses every token and reads their mean; an encoder
    # reads position 0.
    family = dataclasses.replace(
        families.family_for("bert", "tiny"), causal=causal
    )
    with _tiny_backbone(family=family) as (load, family_of):
      model = trainer.build_model(
          trainer.TrainConfig(output_dir="unused"),
          sice_testing.make_dataset(_LENGTHS, _SPLIT),
      )
    # The family of the model it loads.
    family_of.assert_called_once_with(load.call_args.args[0])
    self.assertIs(model.config.mean_pool, causal)
    self.assertEqual(model.config.fusion_chunk, 512)

  def test_recipe_does_not_import_torch(self):
    with open(trainer.__file__, encoding="utf-8") as f:
      tree = ast.parse(f.read())
    imported = set()
    for node in ast.walk(tree):
      if isinstance(node, ast.Import):
        imported.update(alias.name.split(".")[0] for alias in node.names)
      elif isinstance(node, ast.ImportFrom) and node.module:
        imported.add(node.module.split(".")[0])
    self.assertNoCommonElements(imported, {"torch", "transformers"})


class _NoRows:
  """A dataset stand-in without rows, for the early-stopping hook."""

  def indices(self, split: str) -> np.ndarray:
    del split
    return np.zeros((0,), np.int64)


def _method_source(method: Any) -> str:
  """`ast.unparse` of a method's definition, its docstring left out."""
  (definition,) = ast.parse(textwrap.dedent(inspect.getsource(method))).body
  if ast.get_docstring(definition) is not None:
    del definition.body[0]
  return ast.unparse(definition)


def test_jit_train_and_eval_step_is_tunix_s_with_the_model_donated():
  # SiceTrainer's copy of the method of the pinned Tunix differs from it only
  # by the model's donation and the legacy mesh's accessor: a Tunix upgrade
  # that changes the original fails here.
  tunix = _method_source(peft_trainer.PeftTrainer.jit_train_and_eval_step)
  for original, sice in (
      ("pxla.thread_resources.env.physical_mesh", "_legacy_mesh()"),
      (
          "donate_argnames=('optimizer', 'grad_accumulator')",
          "donate_argnames=('model', 'optimizer', 'grad_accumulator')",
      ),
  ):
    assert original in tunix
    tunix = tunix.replace(original, sice)
  assert _method_source(trainer.SiceTrainer.jit_train_and_eval_step) == tunix


# Two devices: scripts and test methods run in a subprocess on two CPU
# devices (`sice_testing.run_on_cpu_devices`), so that they never skip.

# The tiny model on a (2, 1) mesh, its word embeddings already split over
# `fsdp` (as `--tpu_shard_weights` splits frozen weights): whether every leaf
# is on the mesh, whether every other leaf is replicated, the embeddings'
# partition spec.
_REPLICATED = """
import jax
from jax.sharding import NamedSharding, PartitionSpec as P
from flax import nnx
import sice_testing
import trainer_test as t
from sice_tpu import runtime, trainer

mesh = runtime.make_mesh(2)
model = sice_testing.tiny_model(
    sice_testing.make_dataset(t._LENGTHS, t._SPLIT)
)
embeddings = model.encoder.embeddings.word_embeddings
embeddings.set_value(
    jax.device_put(embeddings.get_value(), NamedSharding(mesh, P("fsdp", None)))
)
trainer.place_on_mesh(model, mesh)
shardings = {
    path: variable.get_value().sharding
    for path, variable in nnx.to_flat_state(nnx.state(model))
}
path = ("encoder", "embeddings", "word_embeddings")
print(
    all(
        isinstance(s, NamedSharding) and s.mesh == mesh
        for s in shardings.values()
    ),
    all(s.spec == P() for p, s in shardings.items() if p != path),
    tuple(shardings[path].spec),
)
"""

# Two-epoch float32 runs on 30 training rows (updates of 24 rows and a short
# one of 6) with the reference's 4 x 6 accumulation, on one device and then
# split over two: the largest difference of their per-update training losses
# and final predictions, and the updates. (Not of the trained weights: the
# true gradient of an attention key bias is 0, softmax ignoring a shift of
# every score, so those biases follow rounding noise, which Adam scales up
# and which differs with the order of the sums, without changing an output.)
_ACCUMULATION = """
import os
import tempfile
import numpy as np
import sice_testing
import trainer_test as t

ds = sice_testing.make_dataset(t._LENGTHS, t._SPLIT)
runs = []
for data_parallel in (1, 2):
  with tempfile.TemporaryDirectory() as tmp:
    result, _ = t._train(
        ds,
        output_dir=os.path.join(tmp, "out"),
        epochs=2,
        seed=5,
        batch_size=24,
        accumulation=(4, 6),
        micro_batch=4,
        window_bucket=8,
        lr=3e-3,
        canon_lr=3e-3,
        data_parallel=data_parallel,
    )
  runs.append(result)
single, parallel = runs
assert len(parallel.metrics["config"]["devices"]) == 2
assert single.trainer.train_steps == parallel.trainer.train_steps
losses = [
    np.asarray(r.trainer.metrics_logger.get_metric_history("", "loss", "train"))
    for r in runs
]
pairs = [
    tuple(losses),
    (single.val_predictions, parallel.val_predictions),
    (single.test_predictions, parallel.test_predictions),
]
diff = max(float(np.max(np.abs(a - b))) for a, b in pairs)
print(diff, parallel.trainer.train_steps)
"""

# As `run.run` runs on several devices: a tiny BERT checkpoint (directory
# argv[1]) loaded by `build_model` onto the mesh, then trained on it (outputs
# under argv[2]); and the same run on one device. Whether the backbone was on
# the mesh before training, the devices the run used, and the largest
# difference of the two runs' final predictions.
_BUILT_ON_THE_MESH = """
import sys
import jax
import numpy as np
from flax import nnx
import hf_parity
import tiny_hf
from sice_tpu import runtime, trainer

parent, out = sys.argv[1:]
checkpoint = str(tiny_hf.make_checkpoint("bert", parent))
ds = hf_parity.tiny_family_dataset(checkpoint, train=8, val=2, test=2)
predictions = []
for data_parallel in (1, 2):
  config = trainer.TrainConfig(
      output_dir=f"{out}/{data_parallel}",
      backbone=checkpoint,
      epochs=2,
      batch_size=4,
      precision="fp32",
      seed=0,
      data_parallel=data_parallel,
  )
  mesh = runtime.make_mesh(data_parallel)
  model = trainer.build_model(config, ds, mesh=mesh)
  if mesh is not None:
    on_mesh = all(
        isinstance(s, jax.sharding.NamedSharding) and s.mesh == mesh
        for s in (
            variable.get_value().sharding
            for _, variable in nnx.to_flat_state(nnx.state(model.encoder))
        )
    )
  result = trainer.train_and_evaluate(config, ds, model, mesh=mesh)
  predictions.append(
      np.concatenate([result.val_predictions, result.test_predictions])
  )
print(
    on_mesh,
    len(result.metrics["config"]["devices"]),
    float(np.max(np.abs(predictions[0] - predictions[1]))),
)
"""


def test_bert_state_replicated_on_2d_mesh():
  proc = sice_testing.run_on_cpu_devices(2, ["-c", _REPLICATED])
  assert proc.stdout.strip().splitlines()[-1] == "True True ('fsdp', None)"


def test_data_parallel_matches_one_device_with_accumulation():
  # The epoch's short last update is split over the devices too.
  diff, updates = sice_testing.run_on_cpu_devices(
      2, ["-c", _ACCUMULATION]
  ).stdout.split()[-2:]
  assert float(diff) <= 1e-7 and updates == "4"


@pytest.mark.slow
def test_model_built_on_the_mesh_trains_as_on_one_device(
    tmp_path, tmp_path_factory
):
  # The checkpoint's directory names no model family (`tiny_hf`).
  proc = sice_testing.run_on_cpu_devices(
      2,
      [
          "-c",
          _BUILT_ON_THE_MESH,
          str(tmp_path_factory.mktemp("ckpt")),
          str(tmp_path),
      ],
  )
  on_mesh, devices, diff = proc.stdout.split()[-3:]
  # As test_data_parallel_matches_one_device (rtol 1e-5).
  assert (on_mesh, devices) == ("True", "2") and float(diff) <= 1e-5


def test_two_device_methods_pass_on_two_cpu_devices(tmp_path):
  # TrainingBehaviourTest's three methods that skip on one device.
  proc = sice_testing.run_on_cpu_devices(
      2,
      [
          "-m",
          "pytest",
          "tests/sice_tpu/trainer_test.py",
          "-q",
          "-p",
          "no:cacheprovider",
          "--basetemp",
          str(tmp_path),
          "-k",
          "TrainingBehaviourTest and (data_parallel_matches_one_device or"
          " default_sizes_uses_both or falls_back_when)",
      ],
  )
  assert "3 passed" in proc.stdout and "skipped" not in proc.stdout


if __name__ == "__main__":
  absltest.main()
