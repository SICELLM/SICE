# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Fixtures shared by the GPU-path tests.

* `tiny_dir` (session): `tiny_dir(model_type)` is the directory of the tiny
  checkpoint of a model type of `tiny_hf.MODEL_TYPES`, built at its first
  request. The checkpoints share one parent directory whose path names no
  model family, as the GPU path's loader routing needs.
* `_cpu_fp32` (every test): runs the test inside `gpu_path.cpu_fp32()`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import functools

import pytest

import gpu_path
import tiny_hf


@pytest.fixture(scope="session")
def tiny_dir(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[[str], str]:
  """Builds each tiny checkpoint once, under one `ckpt` directory.

  Args:
    tmp_path_factory: pytest's temporary directories.

  Returns:
    A function of a model type that returns its checkpoint directory.
  """
  parent = tmp_path_factory.mktemp("ckpt")

  @functools.cache
  def checkpoint_dir(model_type: str) -> str:
    return str(tiny_hf.make_checkpoint(model_type, parent))

  return checkpoint_dir


@pytest.fixture(autouse=True)
def _cpu_fp32() -> Iterator[None]:
  """Runs the test on CPU, the GPU path's backbones loaded in float32."""
  with gpu_path.cpu_fp32():
    yield
