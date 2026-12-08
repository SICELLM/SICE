# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Fixtures shared by the `sice_tpu` tests.

* `gpu_prepared(cell, *extra)` runs the GPU path's data preparation for a
  cell's `train.py` arguments, followed by `extra`, once per session for each
  argument list: the "tpch" cell is `run_main.sh postgres tpch` (BERT-2, seed
  42), and the "imdb" cell trains and tests on job, from copies of the first
  rows of the IMDB plan files (`_IMDB_ROWS`).
* `tpch_reference` is `gpu_prepared("tpch")`.
* `experiments_cwd` runs a test from `experiments/`, the working directory of
  `train.py`, where the relative data paths of `tpch_reference.argsP` resolve.
* `run_main_argv` is the argument list of that `train.py` call.
* `tiny_ds` is a three-row synthetic dataset with BERT's windows.
* `multi_window_ds` is `tiny_ds` with a 600-token training plan, two of
  BERT's windows (as BERT's TPC-H plans have).
* `ckpt(model_type, **overrides)` writes a tiny checkpoint
  (`tiny_hf.make_checkpoint`) in a fresh directory and returns its path.
* `_xla_cache_dir` (every test) points `--tpu_cache_dir`'s default, which
  `run.run` sets JAX's persistent compilation cache up with, at a temporary
  directory: the tests must not fill the home directory's cache.
* `_restore_jax_cache_settings` (every test) and
  `_restore_jax_cache_settings_after_module` (every module) undo what the
  test, or the module's fixtures, did to the process-wide settings of that
  cache.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
import contextlib
import dataclasses
import functools
import os
import pathlib
from typing import Any

import jax
from jax.experimental.compilation_cache import compilation_cache
import numpy as np
import pytest

import sice_testing
from sice_tpu import data

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_EXPERIMENTS = os.path.join(_ROOT, "experiments")
_TPCH_TAG = "sice_full_google-bert_uncased_L-2_H-256_A-4_b4_cx2_seed42"
# The arguments `experiments/experiment_scripts/run_main.sh postgres tpch`
# passes to `train.py` for BERT-2 and seed 42 (run_main.sh:62-76), without its
# `--backend`.
_TPCH_ARGV = (
    "--dat_paths_train", "../queryPlans/tpch/postgres/",
    "--dat_path_test", "../queryPlans/tpch/postgres/",
    "--db", "postgres", "--workloads_train", "tpch", "--workload_test", "tpch",
    "--algo", "llm_price_finetune", "--llm_mode", "lora",
    "--model_name", "google/bert_uncased_L-2_H-256_A-4",
    "--learning_rate", "0.0001", "--batch_size", "4", "--hid_units", "2048",
    "--train_ratio", "1.0", "--num_epoch", "30", "--seed", "42",
    "--quantification", "4-bit",
    "--canon", "--canon_or", "--price_random_init",
    "--n_cross_layers", "2", "--cross_attn_direction", "one",
    "--unified_window_pool",
    "--checkpoint_interval", "5",
    "--grad_accum_steps", "6",
    "--log_file", f"logs/postgres/Train_tpch_Test_tpch/{_TPCH_TAG}.log",
    "--output_dir_qerror",
    f"results/postgres/Train_tpch_Test_tpch/{_TPCH_TAG}.csv",
    "--output_dir_abs",
    f"results/postgres/Train_tpch_Test_tpch/{_TPCH_TAG}_abs.txt",
)  # fmt: skip
# The plan files of `gpu_prepared`'s "imdb" cell and how many of their first
# rows it copies (None: all): 800 training plans, the 69 job test plans and
# 100 job card test plans.
_IMDB_ROWS = {
    "long_raw_postgres_imdb.csv": 800,
    "long_raw_postgres_imdb_job.csv": None,
    "long_raw_postgres_imdb_job_sub.csv": 100,
}
# The process-wide settings of JAX's persistent compilation cache that
# `runtime.setup_runtime` changes.
_JAX_CACHE_SETTINGS = (
    "jax_compilation_cache_dir",
    "jax_persistent_cache_min_compile_time_secs",
)


@dataclasses.dataclass(frozen=True)
class PreparedData:
  """The output of the GPU path's data preparation for one cell.

  Attributes:
    result: The 19-tuple of `utilsTrain.load_data`.
    argsP: The parsed `train.py` arguments, as data preparation left them
      (with the Canon dimensions it sets). The output paths are
      run_main.sh's, relative to `experiments/`, and so are the "tpch"
      cell's data paths (`gpu_prepared`).
    tokenizer: `handoff.load_tokenizer` of the backbone.
    y_norm_in_order: float64, the datasets' normalised labels: training,
      then validation, then test items.
  """

  result: tuple[Any, ...]
  argsP: Any
  tokenizer: Any
  y_norm_in_order: np.ndarray


@pytest.fixture(scope="session", autouse=True)
def _xla_cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
  """Sets `$SICE_TPU_CACHE_DIR` to a temporary directory for the session.

  `--tpu_cache_dir` defaults to it when `utilsTrain.parse_args` runs, so the
  arguments of `tpch_reference` and of every test's own parse have it.

  Args:
    tmp_path_factory: pytest's temporary directories.

  Yields:
    Nothing, until the session ends.
  """
  with pytest.MonkeyPatch.context() as mp:
    mp.setenv("SICE_TPU_CACHE_DIR", str(tmp_path_factory.mktemp("xla_cache")))
    yield


@contextlib.contextmanager
def _jax_cache_settings_restored() -> Iterator[None]:
  """On exit, puts JAX's persistent-cache settings back if they changed."""
  saved = {name: getattr(jax.config, name) for name in _JAX_CACHE_SETTINGS}
  try:
    yield
  finally:
    now = {name: getattr(jax.config, name) for name in _JAX_CACHE_SETTINGS}
    if now != saved:
      # JAX keeps the cache it has set up: reset it, as `setup_runtime` does.
      compilation_cache.reset_cache()
      for name, value in saved.items():
        jax.config.update(name, value)


@pytest.fixture(autouse=True)
def _restore_jax_cache_settings() -> Iterator[None]:
  """Restores JAX's persistent-cache settings after a test that changed them.

  `runtime.setup_runtime`, which `run.run` calls, sets the cache directory
  and the compile-time threshold for the whole process; the next test starts
  from the settings this one started from.

  Yields:
    Nothing, until the test ends.
  """
  with _jax_cache_settings_restored():
    yield


@pytest.fixture(scope="module", autouse=True)
def _restore_jax_cache_settings_after_module() -> Iterator[None]:
  """Restores JAX's persistent-cache settings after each module's tests.

  A module-scoped fixture is set up before `_restore_jax_cache_settings`
  saves the settings for the first test that uses it, so what the fixture
  changes (`outputs_test.tpch_cell` calls `run.run`) outlives that test: it
  ends with the module.

  Yields:
    Nothing, until the module's tests are done.
  """
  with _jax_cache_settings_restored():
    yield


def _plan_files(directory: str, names: Iterable[str]) -> str:
  """The repository's plan directory `directory`; skips without its files.

  Args:
    directory: A plan directory, relative to the repository root.
    names: The plan files the cell reads from it.

  Returns:
    The directory's path.
  """
  path = os.path.join(_ROOT, directory)
  missing = [n for n in names if not os.path.isfile(os.path.join(path, n))]
  if missing:
    pytest.skip(
        f"{directory} lacks {', '.join(missing)} (see queryPlans/README.md)"
    )
  return path


@pytest.fixture(scope="session")
def gpu_prepared(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[..., PreparedData]:
  """`utilsTrain.load_data` for a cell, as `train.py` calls it.

  `prepare(cell, *extra)` parses the cell's `train.py` arguments followed by
  `extra` (`utilsTrain.parse_args`) and runs the GPU path's data preparation
  on them (`gpu_path.prepared_data`: from `experiments/`, with loggers that
  write nowhere), with `handoff.predictor_stub` of the backbone in place of
  the 4-bit predictor. The cells:

  * "tpch": `run_main.sh postgres tpch`'s arguments (`_TPCH_ARGV`), on
    `queryPlans/tpch/postgres/`.
  * "imdb": the same with `--workloads_train job --workload_test job`, whose
    plan directories are both a copy of the first rows of
    `queryPlans/imdb/postgres/`'s files (`_IMDB_ROWS`), written once.

  Every call shares one Canon feature cache in a temporary directory, whose
  entries are keyed by their query lists. Each argument list is prepared
  once, and its result is shared by every test of the session that asks for
  it: do not modify it. A cell whose plan files are absent skips.

  Args:
    tmp_path_factory: pytest's temporary directories.

  Returns:
    `prepare(cell, *extra)`, which returns the prepared data.
  """
  # Imported here: the GPU path's modules take seconds to import, and
  # `handoff` is the module under test.
  import gpu_path
  import utilsTrain

  from sice_tpu import handoff

  canon_cache_dir = str(tmp_path_factory.mktemp("canon_cache"))

  @functools.cache
  def imdb_plans() -> str:
    source = _plan_files("queryPlans/imdb/postgres", _IMDB_ROWS)
    target = tmp_path_factory.mktemp("imdb", numbered=False) / "postgres"
    return gpu_path.plan_copy(source, str(target), _IMDB_ROWS)

  @functools.cache
  def prepare(cell: str, *extra: str) -> PreparedData:
    if cell == "tpch":
      _plan_files("queryPlans/tpch/postgres", ["long_raw_postgres_tpch.csv"])
      argv = _TPCH_ARGV
    elif cell == "imdb":
      plans = imdb_plans()
      argv = (
          *_TPCH_ARGV,
          "--workloads_train", "job", "--workload_test", "job",
          "--dat_paths_train", plans, "--dat_path_test", plans,
      )  # fmt: skip
    else:
      raise ValueError(f"gpu_prepared has no cell {cell!r}")
    args = utilsTrain.parse_args([*argv, *extra])
    predictor = handoff.predictor_stub(args.model_name)
    result = gpu_path.prepared_data(
        args, predictor, canon_cache_dir=canon_cache_dir
    )
    y_norm = np.concatenate(
        [np.asarray(d.labels, np.float64) for d in result[10:13]]
    )
    return PreparedData(result, args, predictor.tokenizer, y_norm)

  return prepare


@pytest.fixture(scope="session")
def tpch_reference(gpu_prepared: Callable[..., PreparedData]) -> PreparedData:
  """`utilsTrain.load_data` for postgres/tpch: `gpu_prepared("tpch")`.

  The result is shared by every test of the session: do not modify it.
  """
  return gpu_prepared("tpch")


@pytest.fixture
def experiments_cwd(monkeypatch: pytest.MonkeyPatch) -> None:
  """Runs the test from `experiments/`, as run_main.sh runs `train.py`."""
  monkeypatch.chdir(_EXPERIMENTS)


@pytest.fixture
def run_main_argv() -> list[str]:
  """The `train.py` arguments of `run_main.sh postgres tpch`, BERT-2, seed 42.

  Without `--backend`. The data and output paths are relative to
  `experiments/`.
  """
  return list(_TPCH_ARGV)


def _tiny_dataset(lengths: tuple[int, int, int]) -> data.SiceDataset:
  """A postgres/tpch dataset of three plans of `lengths`, one per split.

  Its plans are [CLS] (101) ... [SEP] (102) in BERT's windows. Its Canon
  inputs have one clause with one token of each kind: (K, J, F, T, C) =
  (1, 1, 1, 1, 1).
  """
  plans = [[101, *range(1000, 1000 + n - 2), 102] for n in lengths]
  flat, mask = 40 + 42 + 4 + 75, 1 + 4
  return data.SiceDataset(
      token_ids=np.concatenate(plans).astype(np.int32),
      token_offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
      window=sice_testing.BERT_WINDOW,
      labels=np.array([2.0, 20.0, 200.0]),
      canon_x=np.zeros((3, 1, flat), np.float32),
      canon_mask=np.ones((3, 1, mask), np.float32),
      canon_counts=np.ones((3, 4), np.float32),
      canon_num_clauses=np.ones(3, np.int32),
      split=np.array([0, 1, 2], np.int8),
      canon_dims=(1, 1, 1, 1, 1),
      normalizer=data.Normalizer(1.0, 1000.0),
      meta={"system": "postgres", "workload": "tpch", "labels_unit": "ms"},
  )


@pytest.fixture
def tiny_ds() -> data.SiceDataset:
  """Three short plans of 4, 5 and 6 tokens, one window each."""
  return _tiny_dataset((4, 5, 6))


@pytest.fixture
def multi_window_ds() -> data.SiceDataset:
  """`tiny_ds` with a 600-token training plan: two of BERT's windows."""
  return _tiny_dataset((600, 5, 6))


@pytest.fixture
def ckpt(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[..., pathlib.Path]:
  """Writes tiny checkpoints, each in a fresh directory.

  Args:
    tmp_path_factory: pytest's temporary directories, whose paths name no
      model family, as `tiny_hf.make_checkpoint` needs.

  Returns:
    `make(model_type, **overrides)`: writes `tiny_hf.make_checkpoint` of
    `model_type`, its configuration fields `overrides` replacing the tiny
    values, in a new directory, and returns the checkpoint's directory.
  """
  # Imported when used: `tiny_hf` imports torch and transformers.
  import tiny_hf  # pylint: disable=g-import-not-at-top

  def make(model_type: str, **overrides: Any) -> pathlib.Path:
    return tiny_hf.make_checkpoint(
        model_type, tmp_path_factory.mktemp("ckpt"), overrides=overrides
    )

  return make
