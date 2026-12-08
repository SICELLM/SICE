# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for the TPU backend's outputs (`outputs.py`) and runs (`run.py`).

The run tests call `run.run` as `train.py --backend tpu` does, each from its
own temporary directory (`train.py` runs from `experiments/`), with a main
logger writing to the tagged log file. The hand-off returns the GPU path's
prepared postgres/tpch data (`tpch_reference`) cut to its 8 training, 4
validation and 4 test plans with the fewest tokens (two windows each), and
BERT-2 trains on them for 4 epochs of 2 updates (micro-batches of 2 queries,
2 per update) with a checkpoint every 2 epochs. They need `queryPlans/tpch`.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import json
import logging
import os
import re
import shutil
import types
from typing import Any

import dataset_utils
import gpu_path
import jax
import numpy as np
from orbax.checkpoint import v1 as ocp
import pandas as pd
import pytest
import trainer as gpu_trainer  # evaluation/trainer.py, the GPU path's.
import utilsTrain

from sice_tpu import cli
from sice_tpu import data
from sice_tpu import families
from sice_tpu import handoff
from sice_tpu import metrics
from sice_tpu import outputs
from sice_tpu import run
from sice_tpu import runtime
from sice_tpu import trainer

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_EXPERIMENTS = os.path.join(_ROOT, "experiments")
_HAS_TPCH = os.path.isdir(os.path.join(_ROOT, "queryPlans", "tpch"))
_needs_tpch = pytest.mark.skipif(
    not _HAS_TPCH, reason="queryPlans/tpch is absent (see queryPlans/README.md)"
)
_TPU = ["--backend", "tpu"]
_M1 = "google-bert_uncased_L-2_H-256_A-4"
# The run tests' cells: 8 training plans in updates of 2 x 2 queries give 2
# updates per epoch, so the checkpoints are at updates 4 and 8.
_CELL = dict(
    num_epoch=4, checkpoint_interval=2, batch_size=2, grad_accum_steps=2
)
_STEPS_PER_EPOCH = 2
_GPU_LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
# What `runtime.describe_frozen_weights` says of a stand-in model.
_FROZEN_LINE = "[TPU] Frozen weights: 1.00 KiB in float32, on 1 chip."


# Names.


def test_tagged_log_file():
  assert (
      outputs.tagged_log_file(
          "logs/postgres/Train_tpch_Test_tpch/sice_full_M_b4_cx2_seed42.log",
          "bf16",
      )
      == "logs/postgres/Train_tpch_Test_tpch/sice_full_M_b4_cx2_tpu_seed42.log"
  )
  assert (
      outputs.tagged_log_file(
          outputs.tagged_log_file("a_seed1.log", "bf16"), "bf16"
      )
      == "a_tpu_seed1.log"
  )


def test_tagged_log_file_without_a_seed():
  # The tag goes before the extension; an inner "_seed" is not the suffix.
  assert outputs.tagged_log_file("logs/x.log", "bf16") == "logs/x_tpu.log"
  assert (
      outputs.tagged_log_file("x_seed4_y.log", "bf16") == "x_seed4_y_tpu.log"
  )
  assert outputs.tagged_log_file("logs.d/x", "bf16") == "logs.d/x_tpu"
  assert outputs.tagged_log_file("logs/x_tpu.log", "bf16") == "logs/x_tpu.log"


def test_fp32_runs_have_their_own_names():
  # An fp32 run of a cell never skips onto, or resumes from, a bf16 run's
  # files: its tag is _tpu_fp32.
  gpu = "logs/postgres/Train_tpch_Test_tpch/sice_full_M_b4_cx2_seed42.log"
  bf16 = outputs.tagged_log_file(gpu, "bf16")
  fp32 = outputs.tagged_log_file(gpu, "fp32")
  assert fp32 == (
      "logs/postgres/Train_tpch_Test_tpch/"
      "sice_full_M_b4_cx2_tpu_fp32_seed42.log"
  )
  assert outputs.tagged_log_file("logs/x.log", "fp32") == "logs/x_tpu_fp32.log"
  # Tagging again keeps the name; a name tagged for the other precision gets
  # this run's tag instead of a second one.
  for name, tagged in (("bf16", bf16), ("fp32", fp32)):
    assert outputs.tagged_log_file(tagged, name) == tagged
  assert outputs.tagged_log_file(bf16, "fp32") == fp32
  assert outputs.tagged_log_file(fp32, "bf16") == bf16
  # Hence every derived name differs too.
  assert outputs.run_dir(bf16) != outputs.run_dir(fp32)
  assert not set(utilsTrain.derive_result_paths(bf16)) & set(
      utilsTrain.derive_result_paths(fp32)
  )


def test_backend_tag_with_steps():
  assert [
      outputs.backend_tag(p, n)
      for p, n in (("bf16", 5), ("fp32", 5), ("bf16", None), ("fp32", None))
  ] == ["_tpu_steps5", "_tpu_fp32_steps5", "_tpu", "_tpu_fp32"]


def test_tagged_log_file_token_order():
  tagged = outputs.tagged_log_file(
      "logs/p/T/sice_full_M_b4_cx2_seed42.log",
      "bf16",
      max_steps=5,
      mean_pool=True,
  )
  assert tagged == "logs/p/T/sice_full_M_b4_cx2_meanPool_tpu_steps5_seed42.log"
  assert (
      outputs.tagged_log_file(tagged, "bf16", max_steps=5, mean_pool=True)
      == tagged
  )
  assert (
      outputs.tagged_log_file(tagged, "bf16")
      == "logs/p/T/sice_full_M_b4_cx2_meanPool_tpu_seed42.log"
  )
  assert (
      outputs.tagged_log_file(tagged, "fp32", max_steps=2)
      == "logs/p/T/sice_full_M_b4_cx2_meanPool_tpu_fp32_steps2_seed42.log"
  )


def test_derive_result_paths_unchanged():
  assert utilsTrain.derive_result_paths(
      "logs/postgres/T/sice_full_M_b4_cx2_seed42.log"
  ) == (
      "results/postgres/T/sice_full_M_b4_cx2_cdf_seed42.csv",
      "results/postgres/T/sice_full_M_b4_cx2_cdf_seed42_perquery.csv",
  )


def _result_paths_before(log_file: str) -> tuple[str, str]:
  """The result paths of train.py before `derive_result_paths` existed.

  A copy of train.py's code for them from before then, verbatim apart from the
  names.
  """
  _lf = log_file
  _csv_dir = re.sub(r'(^|/)logs/', r'\1results/', os.path.dirname(_lf), count=1)
  _csv_dir = _csv_dir.replace('logs_Train_', 'results_Train_', 1)
  _stem = os.path.basename(_lf).rsplit('.log', 1)[0]
  _csv_name = re.sub(r'_seed(\d+)$', r'_cdf_seed\1', _stem) + '.csv'
  _ft_csv_path = os.path.join(_csv_dir, _csv_name)
  return _ft_csv_path, _ft_csv_path.rsplit('.csv', 1)[0] + '_perquery.csv'


@pytest.mark.parametrize(
    "log_file",
    [
        "logs/postgres/Train_tpch_Test_tpch/sice_full_M_b4_cx2_seed42.log",
        "logs/postgres/Train_tpch_Test_tpch/sice_full_M_b4_cx2_tpu_seed42.log",
        "/abs/experiments/logs/duckdb/Train_job_Test_syn/x_seed7.log",
        "a/logs/b/logs/c_seed1.log",
        "logs/logs_Train_tpch_Test_tpch/x_seed3.log",
        "mylogs/x_seed1.log",
        "logs/x_seed42_inference.log",
        "logs/x.log",
        "logs/x",
        "logs/x.log.log",
        "x_seed1.log",
        "logs/x_seed1.log",
        "",
    ],
)
def test_derive_result_paths_is_the_old_derivation(log_file):
  assert utilsTrain.derive_result_paths(log_file) == _result_paths_before(
      log_file
  )


def test_train_py_derives_its_result_paths_with_it():
  # The joint finetune's evaluation (the run_main.sh cells) takes its CDF
  # and per-query paths from derive_result_paths; the inline copy is gone.
  with open(os.path.join(_EXPERIMENTS, "train.py"), encoding="utf-8") as f:
    source = f.read()
  calls = re.findall(r"utilsTrain\.derive_result_paths\((\w+)\)", source)
  assert calls == ["_lf"]
  assert r"r'_cdf_seed\1'" not in source


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--refined_pool"],
        ["--workloads_train", "job", "--workload_test", "syn"],
        ["--workloads_train", "job", "--workload_test", "job_full"],
        ["--batch_size", "24", "--grad_accum_steps", "1", "--seed", "7"],
        ["--model_name", "sentence-transformers/all-MiniLM-L12-v2"],
        ["--num_epoch", "3", "--checkpoint_interval", "0"],
        ["--llm_mode", "inference"],
        ["--llm_mode", "last"],
        ["--card", "--workloads_train", "job", "--workload_test", "job"],
        ["--train_ratio", "0.5"],
        ["--max_queries", "300"],
        # A file that exists from any working directory.
        ["--init_llm_from", os.path.abspath(__file__)],
    ],
)
def test_weights_dir_is_the_gpu_prefix_tagged(extra, run_main_argv):
  args = utilsTrain.parse_args(run_main_argv + _TPU + extra)
  cli.check_tpu_args(args)
  prefix = gpu_path.train_py_weight_prefix(args)
  assert outputs.weights_dir(args) == os.path.join(
      "finetuned_models", "postgres", "tpu", prefix + "_tpu"
  )


@pytest.mark.parametrize(
    "extra,opts",
    [
        (["--train_ratio", "0.5"], "_tr0.5"),
        (["--max_queries", "300"], "_mq300"),
        (["--max_queries", "300", "--train_ratio", "0.25"], "_tr0.25_mq300"),
    ],
)
def test_option_tokens_before_the_backend_tag(
    extra, opts, run_main_argv, tiny_ds
):
  # The GPU path's names (utilsTrain.set_run_option_names), tagged.
  args = utilsTrain.parse_args(run_main_argv + _TPU + extra)
  log = outputs.tagged_log_file(
      args.log_file,
      args.tpu_precision,
      options=utilsTrain.run_option_suffix(args),
  )
  assert log == (
      f"logs/postgres/Train_tpch_Test_tpch/sice_full_{_M1}_b4_cx2{opts}_tpu"
      "_seed42.log"
  )
  gpu = copy.copy(args)
  utilsTrain.set_run_option_names(gpu)
  assert log == gpu.log_file.replace("_seed42.log", "_tpu_seed42.log")
  assert outputs.tagged_log_file(log, args.tpu_precision, options=opts) == log
  assert outputs.weights_dir(args) == os.path.join(
      "finetuned_models",
      "postgres",
      "tpu",
      gpu_path.train_py_weight_prefix(args) + "_tpu",
  )
  cfg = cli.config_from_args(args, tiny_ds)
  assert cfg.output_dir.endswith(f"_cx2{opts}_tpu_seed42")
  assert cfg.checkpoint_dir.endswith(f"_seed42{opts}_tpu/checkpoints")


def test_weights_dir_of_run_main_tpch(run_main_argv):
  args = utilsTrain.parse_args(run_main_argv + _TPU)
  assert outputs.weights_dir(args) == (
      "finetuned_models/postgres/tpu/tpch_time_lora_google-bert_uncased_L-2"
      "_H-256_A-4_b4_canon_canonOr_llm_price_crossAttn_unifPool_randInit_e30"
      "_seed42_tpu"
  )


def test_weights_dir_of_an_fp32_run(run_main_argv):
  args = utilsTrain.parse_args(
      run_main_argv + _TPU + ["--tpu_precision", "fp32"]
  )
  assert outputs.weights_dir(args) == (
      "finetuned_models/postgres/tpu/tpch_time_lora_google-bert_uncased_L-2"
      "_H-256_A-4_b4_canon_canonOr_llm_price_crossAttn_unifPool_randInit_e30"
      "_seed42_tpu_fp32"
  )


def test_bert_names_unchanged(run_main_argv):
  # run_main.sh's BERT-2 tpch cell, named as train.py, cli and run name it.
  args = utilsTrain.parse_args(run_main_argv + _TPU)
  causal = families.family_of(args.model_name).causal
  log = outputs.tagged_log_file(
      args.log_file,
      args.tpu_precision,
      max_steps=args.tpu_max_steps,
      mean_pool=causal,
  )
  stem = "sice_full_google-bert_uncased_L-2_H-256_A-4_b4_cx2_tpu"
  assert log == f"logs/postgres/Train_tpch_Test_tpch/{stem}_seed42.log"
  assert utilsTrain.derive_result_paths(log) == tuple(
      f"results/postgres/Train_tpch_Test_tpch/{stem}_cdf_seed42{s}.csv"
      for s in ("", "_perquery")
  )
  assert outputs.weights_dir(args, mean_pool=causal) == (
      "finetuned_models/postgres/tpu/tpch_time_lora_google-bert_uncased_L-2"
      "_H-256_A-4_b4_canon_canonOr_llm_price_crossAttn_unifPool_randInit_e30"
      "_seed42_tpu"
  )


def test_imdb_workloads_share_weights_not_run_outputs(run_main_argv):
  # syn trains the IMDB weights; job and job_full evaluate them, each with
  # its own result files and trainer outputs.
  weights, runs, results = set(), set(), set()
  for workload in ("syn", "job", "job_full"):
    log_file = (
        f"logs/postgres/Train_job_Test_{workload}/sice_full_{_M1}_b24_cx2"
        "_seed42.log"
    )
    args = utilsTrain.parse_args(
        run_main_argv
        + _TPU
        + ["--workloads_train", "job", "--workload_test", workload]
        + ["--batch_size", "24", "--grad_accum_steps", "1"]
        + ["--log_file", log_file]
    )
    tagged = outputs.tagged_log_file(args.log_file, args.tpu_precision)
    weights.add(outputs.weights_dir(args))
    runs.add(outputs.run_dir(tagged))
    results.update(utilsTrain.derive_result_paths(tagged))
  assert weights == {
      "finetuned_models/postgres/tpu/imdb_time_lora_google-bert_uncased_L-2"
      "_H-256_A-4_b24_canon_canonOr_llm_price_crossAttn_unifPool_randInit_e30"
      "_seed42_tpu"
  }
  assert len(runs) == 3 and len(results) == 6


def test_run_dir():
  assert outputs.run_dir(
      "logs/postgres/Train_tpch_Test_tpch/sice_full_M_b4_cx2_tpu_seed42.log"
  ) == ("results/postgres/Train_tpch_Test_tpch/sice_full_M_b4_cx2_tpu_seed42")


# Result files and log lines.


def test_result_files_match_gpu_format(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)
  cdf, perq = outputs.write_results(
      "logs/p/T/x_tpu_seed1.log",
      np.array([1.0, 2.0, 4.0]),
      np.array([2.0, 2.0, 0.0]),
  )
  assert pd.read_csv(cdf).columns.tolist() == ["percentage", "Qerror"]
  q = pd.read_csv(perq)
  assert q.columns.tolist() == ["idx", "true_label", "est_label", "q_error"]
  assert q.q_error.tolist()[:2] == [2.0, 1.0] and np.isinf(q.q_error.iloc[2])
  assert (cdf, perq) == (
      "results/p/T/x_tpu_cdf_seed1.csv",
      "results/p/T/x_tpu_cdf_seed1_perquery.csv",
  )


def test_result_files_are_the_gpu_writers_bytes(tmp_path, monkeypatch):
  # The GPU path writes the per-query CSV in `evaluate` and the CDF of its
  # per-query Q-errors with `save_error_cdf` (train.py). Same values, same
  # bytes; a zero prediction gives an infinite Q-error in both.
  true = np.array([466.282, 1023.5, 25679.4, 3.25e3, 980.0])
  est = np.array([512.25, 1023.5, 1.0e3, 0.0, 77777.125])
  monkeypatch.chdir(tmp_path)
  cdf, perquery = outputs.write_results("logs/p/T/x_tpu_seed1.log", true, est)

  class Predictor:  # A non-PyTorch model: `evaluate` calls `predict`.

    def predict(self, x):
      del x
      return est

  identity = types.SimpleNamespace(
      unnormalize_labels=lambda v: np.asarray(v, np.float64)
  )
  args = types.SimpleNamespace(
      algo="llm_price_finetune", main_logger=logging.getLogger("gpu_writer")
  )
  _, _, q_dist, _ = gpu_trainer.evaluate(
      Predictor(),
      args,
      [(np.zeros((len(true), 1)), true)],
      identity,
      "cpu",
      prints=False,
      data_sec="test",
      perquery_path="gpu_perquery.csv",
  )
  dataset_utils.save_error_cdf(q_dist, "gpu_cdf.csv", error_type="Qerror")
  for ours, theirs in ((cdf, "gpu_cdf.csv"), (perquery, "gpu_perquery.csv")):
    with open(ours, "rb") as a, open(theirs, "rb") as b:
      assert a.read() == b.read(), ours


def test_result_files_per_query_csv_before_the_cdf(tmp_path, monkeypatch):
  # As on the GPU path. Aggregators look for the CDF, so a crash between the
  # two writes must not leave a CDF without its per-query CSV.
  def save_error_cdf(*args, **kwargs):
    raise OSError("No space left on device")

  monkeypatch.setattr(dataset_utils, "save_error_cdf", save_error_cdf)
  monkeypatch.chdir(tmp_path)
  log_file = "logs/p/T/x_tpu_seed1.log"
  with pytest.raises(OSError, match="No space left"):
    outputs.write_results(log_file, np.array([1.0, 2.0]), np.array([2.0, 2.0]))
  cdf, perquery = utilsTrain.derive_result_paths(log_file)
  assert not os.path.exists(cdf)
  assert pd.read_csv(perquery).q_error.tolist() == [2.0, 1.0]


def _collector() -> tuple[logging.Handler, list[str]]:
  """A logging handler and the list of the messages it receives."""
  messages = []
  handler = logging.Handler()
  handler.emit = lambda record: messages.append(record.getMessage())
  return handler, messages


def test_qerror_lines_are_the_gpu_print_qerror_lines(capsys):
  # print_qerror logs to train.py's main logger and prints to stdout.
  p = np.array([1.0, 3.3, 1e-3, 7e5, 12.5, 0.0, 2.0 / 3.0])
  t = np.array([2.0, 3.0, 5.0, 1.0, 12.5, 4.0, 1e17])
  gpu_logger = logging.getLogger("main_logger")
  level = gpu_logger.level
  handler, gpu_lines = _collector()
  gpu_logger.addHandler(handler)
  gpu_logger.setLevel(logging.INFO)  # As train.py's setup_loggers sets it.
  try:
    gpu_trainer.print_qerror(p, t, prints=True, data_sec="test")
  finally:
    gpu_logger.removeHandler(handler)
    gpu_logger.setLevel(level)
  gpu_stdout = capsys.readouterr().out.splitlines()

  tpu_logger = logging.getLogger("outputs_test.qerror_lines")
  tpu_logger.setLevel(logging.INFO)
  handler, tpu_lines = _collector()
  tpu_logger.addHandler(handler)
  try:
    outputs.log_qerror(
        tpu_logger, "test", metrics.summarize(metrics.qerror(p, t))
    )
  finally:
    tpu_logger.removeHandler(handler)
  assert gpu_lines[0] == "[QError] Data section: test" and len(gpu_lines) == 6
  assert tpu_lines == gpu_lines
  assert capsys.readouterr().out.splitlines() == gpu_stdout


def test_no_qerror_lines_without_rows():
  logger = logging.getLogger("outputs_test.no_rows")
  logger.setLevel(logging.INFO)
  handler, lines = _collector()
  logger.addHandler(handler)
  try:
    outputs.log_qerror(logger, "val", None)
  finally:
    logger.removeHandler(handler)
  assert lines == []


def test_failed_run_writes_no_results(
    tmp_path, monkeypatch, tiny_ds, run_main_argv
):
  def train_and_evaluate(config, ds, model, **kwargs):
    raise RuntimeError("training failed")

  monkeypatch.setattr(
      handoff, "dataset_from_reference", lambda *args, **kwargs: tiny_ds
  )
  monkeypatch.setattr(
      trainer, "build_model", lambda config, ds, **kwargs: "model"
  )
  monkeypatch.setattr(
      runtime, "describe_frozen_weights", lambda model, mesh: _FROZEN_LINE
  )
  monkeypatch.setattr(trainer, "train_and_evaluate", train_and_evaluate)
  monkeypatch.chdir(tmp_path)
  args = utilsTrain.parse_args(run_main_argv + _TPU)
  with pytest.raises(RuntimeError, match="training failed"):
    run.run(args, (), None, logging.getLogger("outputs_test.failed"))
  assert not [p for p in tmp_path.rglob("*") if p.is_file()]


@pytest.mark.parametrize(
    "precision,val,test,counts",
    [
        ("bf16", [np.nan], [0.5], "1 of 1 validation and 0 of 1 test"),
        ("fp32", [0.5], [np.inf], "0 of 1 validation and 1 of 1 test"),
        ("bf16", [np.nan], [-np.inf], "1 of 1 validation and 1 of 1 test"),
    ],
)
@pytest.mark.parametrize("trained", [False, True])
def test_non_finite_predictions_fail_the_run_without_results(
    precision,
    val,
    test,
    counts,
    trained,
    tmp_path,
    monkeypatch,
    caplog,
    tiny_ds,
    run_main_argv,
):
  # A NaN CDF would look like a result: the run fails instead, whether it
  # trained (and then saves no final weights) or evaluated final weights.
  saved = []

  def train_and_evaluate(config, ds, model, **kwargs):
    return trainer.RunResult(
        metrics={"test": None, "training": {"train_seconds": 1.0}},
        trainer=types.SimpleNamespace(train_steps=7),
        val_predictions=np.array(val, np.float32),
        test_predictions=np.array(test, np.float32),
    )

  weights = tmp_path / "weights"
  if trained:
    (weights / outputs.FINAL).mkdir(parents=True)
  monkeypatch.setattr(outputs, "weights_dir", lambda argsP, **kw: str(weights))
  monkeypatch.setattr(
      handoff, "dataset_from_reference", lambda *args, **kwargs: tiny_ds
  )
  monkeypatch.setattr(
      trainer, "build_model", lambda config, ds, **kwargs: "model"
  )
  monkeypatch.setattr(
      runtime, "describe_frozen_weights", lambda model, mesh: _FROZEN_LINE
  )
  monkeypatch.setattr(trainer, "load_weights", lambda model, path: 7)
  monkeypatch.setattr(trainer, "train_and_evaluate", train_and_evaluate)
  monkeypatch.setattr(
      trainer, "save_weights", lambda *args, **kwargs: saved.append(args)
  )
  monkeypatch.chdir(tmp_path)
  args = utilsTrain.parse_args(
      run_main_argv + _TPU + ["--tpu_precision", precision]
  )
  logger = logging.getLogger("outputs_test.non_finite")
  with caplog.at_level(logging.ERROR, logger=logger.name):
    with pytest.raises(FloatingPointError) as error:
      run.run(args, (), None, logger)
  message = str(error.value)
  assert f"{counts} predictions are not finite" in message
  assert f"--tpu_precision {precision}" in message
  # float32 is suggested after bf16 only.
  assert ("Try --tpu_precision fp32" in message) == (precision == "bf16")
  assert ("final weights are not saved" in message) == (not trained)
  assert message in [r.getMessage() for r in caplog.records]  # the main log
  assert not list(tmp_path.rglob("*.csv"))
  assert saved == []


def test_run_names_a_capped_decoder_run(
    tmp_path, monkeypatch, tiny_ds, run_main_argv, ckpt
):
  # `run.run` names its final weights and result files with both tokens,
  # even for a --log_file that train.py has not tagged.
  saved = []

  def train_and_evaluate(config, ds, model, **kwargs):
    return trainer.RunResult(
        metrics={"test": None, "training": {"train_seconds": 1.0}},
        trainer=types.SimpleNamespace(train_steps=3),
        val_predictions=np.zeros(0, np.float32),
        test_predictions=np.full(ds.indices("test").size, 0.5, np.float32),
    )

  monkeypatch.setattr(
      handoff, "dataset_from_reference", lambda *args, **kwargs: tiny_ds
  )
  monkeypatch.setattr(
      trainer, "build_model", lambda config, ds, **kwargs: "model"
  )
  monkeypatch.setattr(
      runtime, "describe_frozen_weights", lambda model, mesh: _FROZEN_LINE
  )
  monkeypatch.setattr(trainer, "train_and_evaluate", train_and_evaluate)
  monkeypatch.setattr(
      trainer,
      "save_weights",
      lambda model, path, *, updates: saved.append(path),
  )
  monkeypatch.chdir(tmp_path)
  qwen = str(ckpt("qwen2"))
  args = utilsTrain.parse_args(
      run_main_argv + _TPU + ["--model_name", qwen, "--tpu_max_steps", "3"]
  )
  run.run(args, (), None, logging.getLogger("outputs_test.decoder"))
  assert saved == [
      os.path.join(outputs.weights_dir(args, mean_pool=True), outputs.FINAL)
  ]
  assert saved[0].endswith(
      "_unifPool_meanPool_randInit_e30_seed42_tpu_steps3/final"
  )
  stem = f"sice_full_{_M1}_b4_cx2_meanPool_tpu_steps3"
  results = tmp_path / "results" / "postgres" / "Train_tpch_Test_tpch"
  assert sorted(p.name for p in results.iterdir()) == [
      f"{stem}_cdf_seed42.csv",
      f"{stem}_cdf_seed42_perquery.csv",
  ]


# Runs (`run.run`).


class _Preempted(Exception):
  """Stands in for the preemption of a spot TPU VM."""


class _Stop(Exception):
  """Ends `run.run` where the trainer would start."""


def _raise(error: Exception) -> None:
  """Raises `error`: a `raise` statement where a lambda needs an expression."""
  raise error


def _shortest(ds: data.SiceDataset, **counts: int) -> data.SiceDataset:
  """The dataset's `counts[split]` rows with the fewest tokens per split."""
  lengths = np.diff(ds.token_offsets)
  rows = np.sort(
      np.concatenate([
          ds.indices(split)[
              np.argsort(lengths[ds.indices(split)], kind="stable")[:n]
          ]
          for split, n in counts.items()
      ])
  )
  tokens = [ds.tokens(row) for row in rows]
  return data.SiceDataset(
      token_ids=np.concatenate(tokens),
      token_offsets=np.concatenate(
          [[0], np.cumsum([len(t) for t in tokens])]
      ).astype(np.int64),
      window=ds.window,
      labels=ds.labels[rows],
      canon_x=ds.canon_x[rows],
      canon_mask=ds.canon_mask[rows],
      canon_counts=ds.canon_counts[rows],
      canon_num_clauses=ds.canon_num_clauses[rows],
      split=ds.split[rows],
      canon_dims=ds.canon_dims,
      normalizer=ds.normalizer,
      meta=dict(ds.meta),
  )


@pytest.fixture(scope="module")
def tiny_tpch(tpch_reference) -> data.SiceDataset:
  """The tpch hand-off's 8 + 4 + 4 shortest plans (two windows each)."""
  with pytest.MonkeyPatch.context() as mp:
    mp.chdir(_EXPERIMENTS)
    ds = handoff.dataset_from_reference(
        tpch_reference.result,
        tpch_reference.argsP,
        tpch_reference.tokenizer,
        system="postgres",
        workload="tpch",
    )
  return _shortest(ds, train=8, val=4, test=4)


def _cell_args(tpch_reference, workload: str = "tpch", **values: Any) -> Any:
  """The arguments `train.py --backend tpu` passes to `run.run` for a cell.

  Args:
    tpch_reference: The prepared data (its arguments are the template).
    workload: The test workload; syn, job and job_full train on job.
    **values: Argument values on top of `_CELL`'s.

  Returns:
    The arguments, with the log file tagged as `train.py` tags it (relative
    to the cell's directory; with the option tokens of `--train_ratio`,
    `--max_queries` and `--init_llm_from`) and the canonical training
    workload `parse_args` derives.
  """
  args = copy.copy(tpch_reference.argsP)
  train = "job" if workload in ("syn", "job", "job_full") else workload
  args.workloads_train, args.workload_test = [train], workload
  args.canonical_wl_prefix = "imdb" if train == "job" else train
  for name, value in {**_CELL, **values}.items():
    setattr(args, name, value)
  args.log_file = outputs.tagged_log_file(
      f"logs/postgres/Train_{train}_Test_{workload}/sice_full_{_M1}"
      f"_b{args.batch_size}_cx2_seed{args.seed}.log",
      args.tpu_precision,
      max_steps=args.tpu_max_steps,
      options=utilsTrain.run_option_suffix(args),
  )
  return args


@contextlib.contextmanager
def _main_logger(log_file: str):
  """A logger that appends to `log_file` as train.py's main logger does."""
  os.makedirs(os.path.dirname(log_file), exist_ok=True)
  logger = logging.getLogger(f"outputs_test.main.{log_file}")
  logger.setLevel(logging.INFO)
  logger.propagate = False
  handler = logging.FileHandler(log_file, mode="a")
  handler.setFormatter(logging.Formatter(_GPU_LOG_FORMAT))
  logger.addHandler(handler)
  try:
    yield logger
  finally:
    logger.removeHandler(handler)
    handler.close()


def _preempt_after(update: int):
  """An `on_train_step_start` hook that stops training after `update`.

  It waits until the checkpoint of `update` is on disk, as when the VM is
  preempted after the checkpoint was written.
  """

  def on_train_step_start(self, train_ctx):
    del self
    if train_ctx.train_steps == update:
      train_ctx.checkpoint_manager.wait()
      raise _Preempted(f"after update {update}")

  return on_train_step_start


def _run_cell(
    root: str,
    args: Any,
    tpch_reference: Any,
    ds: data.SiceDataset,
    preempt_after: int | None = None,
) -> None:
  """`run.run` from `root`, with the hand-off returning `ds`.

  Args:
    root: The cell's working directory, created if missing.
    args: The cell's arguments (`_cell_args`).
    tpch_reference: The prepared data, passed on as `load_data`'s result.
    ds: The dataset the hand-off returns (with the cell's workload).
    preempt_after: Raise `_Preempted` after this update's checkpoint.
  """

  def dataset_from_reference(
      load_data_result, argsP, tokenizer, *, system, workload
  ):
    assert load_data_result is tpch_reference.result
    assert (argsP, tokenizer) == (args, tpch_reference.tokenizer)
    return dataclasses.replace(
        ds, meta={**ds.meta, "system": system, "workload": workload}
    )

  os.makedirs(root, exist_ok=True)
  with pytest.MonkeyPatch.context() as mp:
    mp.chdir(root)
    mp.setattr(handoff, "dataset_from_reference", dataset_from_reference)
    if preempt_after is not None:
      mp.setattr(
          trainer.EpochEvaluator,
          "on_train_step_start",
          _preempt_after(preempt_after),
      )
    with _main_logger(args.log_file) as logger:
      run.run(args, tpch_reference.result, tpch_reference.tokenizer, logger)


def _files(root: str) -> dict[str, bytes]:
  """Every file under `root` and its content, by path relative to `root`."""
  files = {}
  for directory, _, names in os.walk(root):
    for name in names:
      path = os.path.join(directory, name)
      with open(path, "rb") as f:
        files[os.path.relpath(path, root)] = f.read()
  return files


def _gpu_cell_files(args: Any) -> dict[str, bytes]:
  """The files a GPU run of the cell writes, with stand-in contents.

  Its log and companion, CDF and per-query CSV, the three final `.pt` weights
  and a periodic checkpoint, under the GPU path's names (train.py).
  """
  log_file = args.log_file.replace("_tpu_seed", "_seed")
  prefix = gpu_path.train_py_weight_prefix(args)
  checkpoint = re.sub(r"_e\d+(?=_seed)", "", prefix) + "_epoch2.pt"
  paths = [
      log_file,
      log_file.replace(".log", "_inference.log"),
      *utilsTrain.derive_result_paths(log_file),
      *(
          f"finetuned_models/postgres/{prefix}_{part}.pt"
          for part in ("llm", "price", "mlp")
      ),
      f"finetuned_models/postgres/checkpoints/{checkpoint}",
  ]
  return {path: f"GPU run: {path}".encode() for path in paths}


@dataclasses.dataclass(frozen=True)
class Cell:
  """A finished TPU run of a cell (`_run_cell`).

  Attributes:
    root: Its working directory.
    args: Its arguments.
    before: The files under `root` before the run.
  """

  root: str
  args: Any
  before: dict[str, bytes]

  def path(self, *parts: str) -> str:
    return os.path.join(self.root, *parts)

  @property
  def results(self) -> tuple[str, str]:
    """The CDF and per-query CSV paths."""
    return tuple(
        self.path(p) for p in utilsTrain.derive_result_paths(self.args.log_file)
    )

  @property
  def weights(self) -> str:
    return self.path(outputs.weights_dir(self.args))

  def metrics(self) -> dict[str, Any]:
    """The trainer's `metrics.json`."""
    path = self.path(outputs.run_dir(self.args.log_file), trainer.METRICS_FILE)
    with open(path, encoding="utf-8") as f:
      return json.load(f)

  def log_messages(self) -> list[str]:
    """The messages of the main log."""
    with open(self.path(self.args.log_file), encoding="utf-8") as f:
      # "<date> <time> <level> <message>", train.py's format.
      return [line.split(" ", 3)[3] for line in f.read().splitlines()]


@pytest.fixture(scope="module")
def tpch_cell(tmp_path_factory, tpch_reference, tiny_tpch) -> Cell:
  """An uninterrupted TPU run of a tpch cell whose GPU run's files exist."""
  root = str(tmp_path_factory.mktemp("tpch_cell"))
  args = _cell_args(tpch_reference)
  for path, content in _gpu_cell_files(args).items():
    os.makedirs(os.path.join(root, os.path.dirname(path)), exist_ok=True)
    with open(os.path.join(root, path), "wb") as f:
      f.write(content)
  before = _files(root)
  _run_cell(root, args, tpch_reference, tiny_tpch)
  return Cell(root, args, before)


def _final_params(weights: str) -> dict[str, np.ndarray]:
  """The trained parameters in a weights directory's `final/`, by path.

  They are restored onto the default device, with the shapes and dtypes
  their metadata records: without a sharding to restore to, Orbax warns that
  it reads the saved one from file.
  """
  path = os.path.join(weights, outputs.FINAL)
  device = jax.sharding.SingleDeviceSharding(jax.devices()[0])
  abstract = jax.tree.map(
      lambda meta: jax.ShapeDtypeStruct(
          meta.shape, meta.dtype, sharding=device
      ),
      ocp.metadata(path).metadata,
  )
  loaded = ocp.load(path, abstract)
  return {
      jax.tree_util.keystr(path): np.asarray(leaf)
      for path, leaf in jax.tree_util.tree_flatten_with_path(loaded)[0]
  }


def _final_updates(weights: str) -> int:
  """The updates of the final weights, recorded with them."""
  return ocp.metadata(os.path.join(weights, outputs.FINAL)).custom_metadata[
      "updates"
  ]


def _steps(weights: str) -> list[int]:
  """The updates of the checkpoints in a weights directory."""
  directory = os.path.join(weights, outputs.CHECKPOINTS)
  return sorted(int(n) for n in os.listdir(directory) if n.isdigit())


@_needs_tpch
def test_tpu_outputs_never_touch_gpu_files(tpch_cell):
  after = _files(tpch_cell.root)
  gpu = _gpu_cell_files(tpch_cell.args)
  assert {path: after[path] for path in gpu} == gpu
  new = sorted(set(after) - set(tpch_cell.before))
  assert new and all("_tpu" in path for path in new), new
  assert not [path for path in new if path.endswith(".pt")]


@_needs_tpch
def test_tpu_cell_layout(tpch_cell):
  stem = f"sice_full_{_M1}_b2_cx2_tpu"
  results = "results/postgres/Train_tpch_Test_tpch"
  weights = (
      "finetuned_models/postgres/tpu/tpch_time_lora_google-bert_uncased_L-2"
      "_H-256_A-4_b2_canon_canonOr_llm_price_crossAttn_unifPool_randInit_e4"
      "_seed42_tpu"
  )
  for path in (
      f"logs/postgres/Train_tpch_Test_tpch/{stem}_seed42.log",
      f"{results}/{stem}_cdf_seed42.csv",
      f"{results}/{stem}_cdf_seed42_perquery.csv",
      f"{results}/{stem}_seed42/{trainer.METRICS_FILE}",
      f"{results}/{stem}_seed42/{trainer.HISTORY_FILE}",
      f"{results}/{stem}_seed42/{trainer.PREDICTIONS_FILE}",
  ):
    assert os.path.isfile(tpch_cell.path(path)), path
  assert tpch_cell.weights == tpch_cell.path(weights)
  # The final weights (Orbax) and a checkpoint every 2 epochs.
  assert ocp.is_orbax_checkpoint(tpch_cell.path(weights, outputs.FINAL))
  assert _final_updates(tpch_cell.weights) == 4 * _STEPS_PER_EPOCH
  assert _steps(tpch_cell.weights) == [4, 8]


@_needs_tpch
def test_tpu_cell_results(tpch_cell, tiny_tpch):
  cdf_path, perquery_path = tpch_cell.results
  cdf, perquery = pd.read_csv(cdf_path), pd.read_csv(perquery_path)
  rows = tiny_tpch.indices("test")
  assert len(cdf) == len(perquery) == len(rows)
  assert perquery.idx.tolist() == list(range(len(rows)))
  # The labels the GPU path scores against, the final model's predictions.
  np.testing.assert_array_equal(
      perquery.true_label, tiny_tpch.eval_labels_ms(rows)
  )
  predictions = pd.read_csv(
      tpch_cell.path(
          outputs.run_dir(tpch_cell.args.log_file), trainer.PREDICTIONS_FILE
      )
  )
  np.testing.assert_array_equal(perquery.est_label, predictions.prediction_ms)
  np.testing.assert_array_equal(
      perquery.q_error,
      metrics.qerror_per_row(perquery.est_label, perquery.true_label),
  )
  np.testing.assert_array_equal(cdf.Qerror, np.sort(perquery.q_error))
  assert tpch_cell.metrics()["training"]["updates"] == 4 * _STEPS_PER_EPOCH


def _qerror_block(section: str, summary: dict[str, float]) -> list[str]:
  """The GPU path's main-log lines of a Q-error summary."""
  return [
      f"[QError] Data section: {section}",
      f"[QError] Median: {summary['q50']}",
      f"[QError] 90th percentile: {summary['q90']}",
      f"[QError] 95th percentile: {summary['q95']}",
      f"[QError] Max: {summary['max']}",
      f"[QError] Mean: {summary['mean']}",
  ]


@_needs_tpch
def test_main_log_has_the_gpu_qerror_lines(tpch_cell):
  # After each epoch the validation and test Q-errors, at the end the test
  # Q-errors of the final model, as the GPU path logs them.
  run_metrics = tpch_cell.metrics()
  epochs = [r for r in run_metrics["history"] if r["epoch"] is not None]
  assert [r["epoch"] for r in epochs] == [0, 1, 2, 3]
  want = []
  for record in epochs:
    want += _qerror_block("val", record["val"]) + _qerror_block(
        "test", record["test"]
    )
  want += _qerror_block("test", run_metrics["test"])
  messages = tpch_cell.log_messages()
  assert [m for m in messages if m.startswith("[QError]")] == want
  assert any(m.startswith("[Train] Training took ") for m in messages)


@_needs_tpch
def test_rerun_resumes_after_interruption(
    tmp_path, tpch_reference, tiny_tpch, tpch_cell
):
  root = str(tmp_path)
  args = _cell_args(tpch_reference)
  weights = os.path.join(root, outputs.weights_dir(args))
  with pytest.raises(_Preempted):
    _run_cell(root, args, tpch_reference, tiny_tpch, preempt_after=4)
  # Stopped after the epoch-2 checkpoint: no final weights, no results.
  assert _steps(weights) == [4]
  assert not os.path.exists(os.path.join(weights, outputs.FINAL))
  assert not [p for p in _files(root) if p.endswith(".csv") and "_cdf_" in p]

  _run_cell(root, args, tpch_reference, tiny_tpch)  # The same command again.
  cell = Cell(root, args, {})
  assert _final_updates(weights) == 4 * _STEPS_PER_EPOCH
  assert cell.metrics()["training"]["updates"] == 4 * _STEPS_PER_EPOCH
  assert _steps(weights) == [4, 8]
  # The resumed run is the uninterrupted one: the same final weights, and the
  # same validation and test Q-errors after every epoch and at the end.
  want = _final_params(tpch_cell.weights)
  got = _final_params(weights)
  assert list(got) == list(want)
  for path, value in want.items():
    np.testing.assert_array_equal(got[path], value, err_msg=path)
  for record, want_record in zip(
      cell.metrics()["history"], tpch_cell.metrics()["history"], strict=True
  ):
    assert record == want_record
  for got_path, want_path in zip(cell.results, tpch_cell.results):
    with open(got_path, "rb") as a, open(want_path, "rb") as b:
      assert a.read() == b.read(), got_path


@_needs_tpch
def test_rerun_with_final_weights_only_evaluates(
    tmp_path, tpch_reference, tiny_tpch, tpch_cell
):
  # Run again after it finished, the cell loads its final weights and
  # evaluates them, as the GPU path does when its .pt weights exist.
  root = str(tmp_path / "cell")
  shutil.copytree(tpch_cell.root, root)
  args = _cell_args(tpch_reference)
  cell = Cell(root, args, _files(root))
  logged = len(cell.log_messages())
  _run_cell(root, args, tpch_reference, tiny_tpch)
  after = _files(root)
  # The weights and checkpoints are untouched; the results are the same.
  weights = os.path.relpath(cell.weights, root)
  assert {p: c for p, c in after.items() if p.startswith(weights)} == {
      p: c for p, c in cell.before.items() if p.startswith(weights)
  }
  for path in cell.results:
    relative = os.path.relpath(path, root)
    assert after[relative] == cell.before[relative], relative
  run_metrics = cell.metrics()
  assert run_metrics["config"]["eval_only"]
  assert run_metrics["training"]["updates"] == 0
  assert run_metrics["history"] == []
  messages = cell.log_messages()[logged:]
  final = os.path.join(outputs.weights_dir(args), outputs.FINAL)
  assert (
      f"[Train] Skipped training (loaded saved finetune weights from {final})"
      in messages
  ), messages
  assert [m for m in messages if m.startswith("[QError]")] == _qerror_block(
      "test", run_metrics["test"]
  )


@pytest.mark.slow
@_needs_tpch
def test_inference_mode_cell_trains_then_evaluates(
    tmp_path, tpch_reference, tiny_tpch
):
  # --llm_mode inference through run.run: Canon, the fusion and the head
  # train, the backbone's adapters stay frozen.
  root = str(tmp_path)
  args = _cell_args(tpch_reference, llm_mode="inference")
  _run_cell(root, args, tpch_reference, tiny_tpch)
  cell = Cell(root, args, _files(root))
  assert "_inference_" in os.path.basename(cell.weights)
  assert not any("lora" in str(p) for p in _final_params(cell.weights))
  # BERT-2's weights and its frozen adapters.
  frozen = (
      r"\[TPU\] Frozen weights: [\d.]+ [KMG]iB in bfloat16 and [\d.]+ [KMG]iB"
      r" in float32, on 1 chip\."
  )
  assert any(re.fullmatch(frozen, m) for m in cell.log_messages())
  # The same cell again: evaluation only, from final/.
  _run_cell(root, args, tpch_reference, tiny_tpch)
  after = _files(root)
  assert cell.metrics()["config"]["eval_only"]
  for path in cell.results:
    relative = os.path.relpath(path, root)
    assert after[relative] == cell.before[relative], relative


@_needs_tpch
def test_imdb_family_trains_once(tmp_path, tpch_reference, tiny_tpch):
  # syn trains the IMDB weights; job evaluates them (run_main.sh's order),
  # each cell with its own result files and trainer outputs.
  root = str(tmp_path)
  syn, job = (
      _cell_args(tpch_reference, workload, num_epoch=1, checkpoint_interval=1)
      for workload in ("syn", "job")
  )
  _run_cell(root, syn, tpch_reference, tiny_tpch)
  _run_cell(root, job, tpch_reference, tiny_tpch)
  syn_cell, job_cell = Cell(root, syn, {}), Cell(root, job, {})
  assert syn_cell.weights == job_cell.weights
  assert "/tpu/imdb_time_lora_" in syn_cell.weights
  assert _steps(syn_cell.weights) == [2]
  assert syn_cell.metrics()["training"]["updates"] == _STEPS_PER_EPOCH
  assert job_cell.metrics()["config"]["eval_only"]
  assert job_cell.metrics()["training"]["updates"] == 0
  assert job_cell.metrics()["dataset"]["workload"] == "job"
  # Same weights and test plans: the same predictions.
  syn_results = pd.read_csv(syn_cell.results[1])
  job_results = pd.read_csv(job_cell.results[1])
  pd.testing.assert_frame_equal(job_results, syn_results)
  assert sorted(
      os.path.relpath(p, root)
      for cell in (syn_cell, job_cell)
      for p in (*cell.results, cell.path(outputs.run_dir(cell.args.log_file)))
  ) == sorted(
      f"results/postgres/Train_job_Test_{w}/sice_full_{_M1}_b2_cx2_tpu{s}"
      for w in ("syn", "job")
      for s in ("_cdf_seed42.csv", "_cdf_seed42_perquery.csv", "_seed42")
  )


@pytest.mark.slow
@_needs_tpch
def test_step_capped_run_never_shares_files(
    tmp_path, tpch_reference, tiny_tpch, monkeypatch
):
  # `_cell_args` tags the log file as train.py does.
  capped = _cell_args(tpch_reference, tpu_max_steps=2)
  _run_cell(str(tmp_path), capped, tpch_reference, tiny_tpch)
  # The main log, the CDF and per-query CSV, the trainer's outputs
  # (`run_dir`), the final weights and the checkpoints.
  files = sorted(_files(str(tmp_path)))
  assert files and all("_steps2" in path for path in files), files
  weights = str(tmp_path / outputs.weights_dir(capped))
  assert weights.endswith("_seed42_tpu_steps2")
  assert _final_updates(weights) == 2 and _steps(weights) == [2]
  # The same cell uncapped trains: it neither evaluates the capped final/
  # nor resumes from the capped checkpoints.
  seen = []
  monkeypatch.setattr(
      trainer,
      "train_and_evaluate",
      lambda config, *a, **k: seen.append(config) or _raise(_Stop()),
  )
  with pytest.raises(_Stop):
    _run_cell(
        str(tmp_path), _cell_args(tpch_reference), tpch_reference, tiny_tpch
    )
  assert (
      seen[0].eval_only,
      seen[0].max_steps,
      "_steps" in seen[0].checkpoint_dir,
  ) == (False, None, False)


@pytest.mark.slow
@_needs_tpch
def test_subsampled_run_never_shares_files(
    tmp_path, tpch_reference, tiny_tpch, monkeypatch
):
  # As the step-capped run: `_cell_args` tags the log file as train.py does.
  _run_cell(
      str(tmp_path),
      _cell_args(tpch_reference, max_queries=300),
      tpch_reference,
      tiny_tpch,
  )
  # The main log, the CDF and per-query CSV, the trainer's outputs
  # (`run_dir`), the final weights and the checkpoints.
  files = sorted(_files(str(tmp_path)))
  assert files and all("_mq300" in path for path in files), files
  # The same cell without --max_queries trains: it neither evaluates the
  # subset's final/ nor resumes from its checkpoints.
  seen = []
  monkeypatch.setattr(
      trainer,
      "train_and_evaluate",
      lambda config, *a, **k: seen.append(config) or _raise(_Stop()),
  )
  with pytest.raises(_Stop):
    _run_cell(
        str(tmp_path), _cell_args(tpch_reference), tpch_reference, tiny_tpch
    )
  assert (seen[0].eval_only, "_mq300" in seen[0].checkpoint_dir) == (
      False,
      False,
  )


@pytest.mark.slow
@_needs_tpch
def test_init_llm_from_runs_have_their_own_names(
    tmp_path, tpch_reference, tiny_tpch, monkeypatch
):
  torch = pytest.importorskip("torch")
  pt = str(tmp_path / "llm.pt")

  def save(seed):
    # A GPU predictor of the cell's backbone, lora_B and embeddings
    # perturbed, saved as train.py saves _llm.pt.
    llm = gpu_path.predictor(tpch_reference.argsP.model_name)
    gpu_path.perturb(llm.model, seed=seed)
    torch.save(llm.model.state_dict(), pt)
    with open(pt, "rb") as f:
      return "_init" + hashlib.sha256(f.read()).hexdigest()[:8]

  token, root = save(3), str(tmp_path / "cells")
  init = _cell_args(tpch_reference, init_llm_from=pt)
  # Trains from the state dict.
  _run_cell(root, init, tpch_reference, tiny_tpch)
  files = sorted(_files(root))
  assert files and all(token in path for path in files), files
  cell = Cell(root, init, _files(root))
  # The same file: evaluation only, from final/.
  _run_cell(
      root,
      _cell_args(tpch_reference, init_llm_from=pt),
      tpch_reference,
      tiny_tpch,
  )
  after = _files(root)
  assert cell.metrics()["config"]["eval_only"]
  # The backbone rebuilt from the same file: the same predictions.
  for path in cell.results:
    relative = os.path.relpath(path, root)
    assert after[relative] == cell.before[relative], relative
  # Other bytes at the same path: other names.
  save(4)
  seen = []
  monkeypatch.setattr(
      trainer,
      "train_and_evaluate",
      lambda config, *a, **k: seen.append(config) or _raise(_Stop()),
  )
  # Neither finds the first run's weights.
  for args in (
      _cell_args(tpch_reference, init_llm_from=pt),
      _cell_args(tpch_reference),
  ):
    with pytest.raises(_Stop):
      _run_cell(root, args, tpch_reference, tiny_tpch)
  assert [
      (config.eval_only, token in config.checkpoint_dir) for config in seen
  ] == [(False, False), (False, False)]
