# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Test configuration shared by the repository's tests.

`pytest.ini` declares the markers and puts `experiments/` (the `sice_tpu`
package and the GPU path's modules) and `evaluation/` (modules that
`experiments/train.py` imports by their top-level names) on `sys.path`, as
they are when a script runs from `experiments/`, and `tests/` too (helpers
that tests in several directories share, such as `tiny_hf`).

* JAX runs on the CPU (`JAX_PLATFORMS=cpu`, unless the environment sets it):
  the suite is CPU-only and its goldens are bit-exact, and a CUDA plugin in
  the environment would otherwise move JAX to the GPU, where the goldens
  differ in the last bits, and by more where float32 matmuls run in TF32.
* `SICE_SQL_TRAIN` and `SICE_SQL_TEST` are removed from the environment: the
  database-update experiment sets them, and they override the SQL file of
  every Canon data preparation (`sice_lib.get_sql_file_for_workload`). Tests
  that need them set them with `monkeypatch.setenv`.
* Tests marked `real_ckpt` download real checkpoints from the Hugging Face
  Hub: they are skipped unless `SICE_REAL_CKPT_TESTS=1`.
* absl's flags are parsed once: `absltest.TestCase.create_tempdir()` reads
  `--test_tmpdir`, and under pytest nothing else parses the flags.
* Tunix's default Weights & Biases metrics backend is disabled: with `wandb`
  installed it registers a process-wide `jax.monitoring` listener and shares
  one global run between loggers, so closing one logger breaks the others.
"""

import os
import sys

import pytest

# Before anything imports JAX, which reads JAX_PLATFORMS when it is imported.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("WANDB_MODE", "disabled")
for _name in ("SICE_SQL_TRAIN", "SICE_SQL_TEST"):
    os.environ.pop(_name, None)

try:
    from absl import flags
except ImportError:  # The GPU path's environment does not need absl-py.
    flags = None
if flags is not None and not flags.FLAGS.is_parsed():
    # argv[:1] means "defaults only"; known_only ignores pytest's own options.
    flags.FLAGS(sys.argv[:1], known_only=True)

_REAL_CKPT_SKIP = pytest.mark.skip(
    reason="set SICE_REAL_CKPT_TESTS=1 to download and test real checkpoints"
)


def pytest_collection_modifyitems(items):
    """Skips the tests marked `real_ckpt` unless `SICE_REAL_CKPT_TESTS=1`."""
    if os.environ.get("SICE_REAL_CKPT_TESTS") == "1":
        return
    for item in items:
        if item.get_closest_marker("real_ckpt") is not None:
            item.add_marker(_REAL_CKPT_SKIP)


class _WandbBackendUnavailable:
    """Stands in for Metrax's `WandbBackend`; `MetricsLoggerOptions` skips it."""

    def __init__(self, *args, **kwargs):
        raise ImportError(
            "The default Metrax WandbBackend is disabled in tests; construct a"
            " wandb run explicitly instead."
        )


@pytest.fixture(autouse=True)
def _disable_default_wandb_backend(monkeypatch):
    # Only for tests that use Tunix: importing it here would import JAX in
    # every test, and JAX is imported only under the TPU backend.
    if "tunix.sft.metrics_logger" in sys.modules:
        monkeypatch.setattr(
            "tunix.sft.metrics_logger.WandbBackend", _WandbBackendUnavailable
        )
    yield
