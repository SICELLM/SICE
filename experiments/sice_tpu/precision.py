# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The precision policy of the TPU path (`train.py --tpu_precision`).

TPU matrix units multiply bfloat16 numbers, so the language model, which
does most of the computation, runs in bfloat16 by default. As on the GPU
path, which runs only the language model in float16 (with 4-bit weights) and
everything else in float32:

* "bf16" (the default): the backbone's frozen weights are stored in bfloat16
  and it computes in bfloat16. Its LoRA weights are trained, so they stay
  float32 and are cast to bfloat16 where they are used. LayerNorm statistics
  and the attention softmax are computed in float32 (`bert.py`,
  `nn_utils.LayerNorm`).
* "fp32": everything in float32, with full-precision matmuls by default
  (`default_matmul_precision`): the numerics of the PyTorch reference, which
  the CPU tests compare against.

Under both, the backbone's output is cast to float32 before the fusion
(`model.SiceModel.embed`), and Canon, the fusion, the head, the loss and the
optimizer state are float32, every matmul of Canon, the fusion and the head
at `jax.lax.Precision.HIGHEST` (TPUs otherwise multiply float32 matrices in
one bfloat16 pass).
"""

from __future__ import annotations

import contextlib
import dataclasses
from typing import Any

import jax
from jax import numpy as jnp


@dataclasses.dataclass(frozen=True)
class Policy:
  """How the language model stores its weights and computes.

  Attributes:
    compute_dtype: The dtype of the backbone's activations and matmuls; its
      weights, LoRA included, are cast to it where they are used.
    frozen_param_dtype: The dtype the backbone's frozen (pretrained) weights
      are stored in. Its LoRA weights are trained and stay float32.
  """

  compute_dtype: jnp.dtype
  frozen_param_dtype: jnp.dtype


BF16 = Policy(jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.bfloat16))
FP32 = Policy(jnp.dtype(jnp.float32), jnp.dtype(jnp.float32))
_POLICIES = {"bf16": BF16, "fp32": FP32}


def policy_for(name: str) -> Policy:
  """The policy of a `--tpu_precision` value, "bf16" or "fp32".

  Raises:
    ValueError: For another name.
  """
  try:
    return _POLICIES[name]
  except KeyError:
    raise ValueError(
        f"Unknown precision {name!r}; expected one of {sorted(_POLICIES)}."
    ) from None


def default_matmul_precision(
    policy: Policy,
) -> contextlib.AbstractContextManager[Any]:
  """A context with the default matmul precision of a run under `policy`.

  float32 compute: "highest", full float32 matmuls (TPUs otherwise multiply
  float32 matrices in one bfloat16 pass), as the float32 reference computes.
  bfloat16 compute: JAX's default; the backbone's matmuls take bfloat16
  operands, and Canon, the fusion and the head request
  `jax.lax.Precision.HIGHEST` themselves.

  Args:
    policy: The run's policy.

  Returns:
    The context; computations traced inside it use that default.
  """
  if policy.compute_dtype == jnp.float32:
    return jax.default_matmul_precision("highest")
  return contextlib.nullcontext()
