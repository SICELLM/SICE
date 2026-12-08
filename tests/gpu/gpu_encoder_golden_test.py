# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The GPU path computes for every encoder family what it computed before.

`data/encoder_golden.npz` holds, for the tiny checkpoint of each encoder type
of `make_encoder_golden.ENCODER_TYPES`, the joint model's LLM half of the head
input, its predictions and the windows of each plan, on a batch of two short
plans and on a batch with two plans of several windows. It was written once
by `make_encoder_golden.py` from the GPU code as it stood before any change to
the GPU path, a version of the code that is not part of this repository's
history. The comparison is bit for bit; the file is specific to the processor
it was written on (see the generator).

The helpers import no JAX module, which is checked on their source: `import
peft`, `import utilsLLM` and `transformers.GPT2Model` put JAX into
`sys.modules` themselves when flax is installed.
"""

from __future__ import annotations

import ast
import os

import numpy as np
import pytest

import make_encoder_golden

_GOLDEN = os.path.join(os.path.dirname(__file__), "data", "encoder_golden.npz")
_JAX_MODULES = ("jax", "flax", "optax", "orbax", "tunix", "sice_tpu")


@pytest.mark.parametrize("model_type", make_encoder_golden.ENCODER_TYPES)
def test_gpu_encoders_unchanged(model_type, tiny_dir):
  golden = np.load(_GOLDEN)
  actual = make_encoder_golden.outputs(model_type, tiny_dir(model_type))
  # Six keys: two batches, three kinds.
  assert sorted(actual) == sorted(
      k for k in golden.files if k.startswith(model_type + ".")
  )
  for key, value in actual.items():
    # Bit for bit.
    np.testing.assert_array_equal(value, golden[key], err_msg=key)


@pytest.mark.parametrize("name", ["gpu_path.py", "make_encoder_golden.py"])
def test_gpu_helpers_import_no_jax_module(name):
  # Anywhere in the file, as cli_test.test_no_module_level_jax_imports reads
  # sources.
  path = os.path.join(os.path.dirname(__file__), name)
  with open(path, encoding="utf-8") as f:
    tree = ast.parse(f.read())
  imported = {
      a.name
      for n in ast.walk(tree)
      if isinstance(n, ast.Import)
      for a in n.names
  }
  imported |= {
      n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
  }
  assert not [m for m in imported if m.split(".")[0] in _JAX_MODULES]
