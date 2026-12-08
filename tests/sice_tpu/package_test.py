# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests of package-wide properties of `sice_tpu` and of the tests' isolation.

* `import sice_tpu` loads no JAX: only its submodules do, and `train.py`
  imports them only under `--backend tpu`.
* `SiceTrainer` shows no metrics in Tunix's progress bar.
* What a test does to JAX's persistent compilation cache settings
  (`runtime.setup_runtime`) does not reach the next test
  (`conftest._restore_jax_cache_settings`). In a run of the whole suite, the
  last test also sees what the modules before this one left
  (`conftest._restore_jax_cache_settings_after_module`).
"""

from __future__ import annotations

import os
import subprocess
import sys

import jax

from sice_tpu import runtime
from sice_tpu import trainer

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_EXPERIMENTS = os.path.join(_ROOT, "experiments")
_IMPORT_SICE_TPU = "import sys, sice_tpu; print('jax' in sys.modules)"
# The settings at collection time, before any test has run.
_AT_IMPORT = (
    jax.config.jax_compilation_cache_dir,
    jax.config.jax_persistent_cache_min_compile_time_secs,
)


def test_import_sice_tpu_loads_no_jax():
  proc = subprocess.run(
      [sys.executable, "-c", _IMPORT_SICE_TPU],
      cwd=_EXPERIMENTS,
      capture_output=True,
      text=True,
      check=True,
  )
  assert proc.stdout.strip() == "False"


def test_progress_bar_metrics_empty():
  assert trainer.SiceTrainer._tqdm_train_metrics.fget(None) == []


def test_setup_runtime_changes_the_cache_settings(tmp_path):
  # In file order, this test runs right before the next one.
  runtime.setup_runtime(str(tmp_path))
  assert (
      jax.config.jax_compilation_cache_dir,
      jax.config.jax_persistent_cache_min_compile_time_secs,
  ) == (str(tmp_path), 0)


def test_runtime_settings_restored_between_tests():
  assert (
      jax.config.jax_compilation_cache_dir,
      jax.config.jax_persistent_cache_min_compile_time_secs,
  ) == _AT_IMPORT
