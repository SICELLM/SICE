# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The golden of tests/gpu/gpu_encoder_golden_test.py: the GPU path's encoders.

This script, tests/gpu/make_encoder_golden.py, is the only source of
`data/encoder_golden.npz`. For the tiny checkpoint (`tiny_hf`) of each model
type of `ENCODER_TYPES`, it records what the GPU path computes on CPU, in
float32, on one thread: the joint model that `train.py` builds for
`run_main.sh`'s configuration (`gpu_path.joint_model`) runs each batch of
`BATCHES`, and `outputs` keeps its LLM half of the head input, its
predictions and the windows of each plan.

The file records, bit for bit, the GPU code as it stood before any change to
the GPU path, and is specific to the processor it was written on, like the
float32 goldens of tests/sice_tpu/data. It was generated once, in a checkout
<dir> of that code with this checkout's tests/tiny_hf.py, tests/gpu/ and
experiments/model_family.py copied in, never from later GPU code. That
version of the code is not part of this repository's history; this is how
the file was made:

  cp tests/tiny_hf.py <dir>/tests/ && cp experiments/model_family.py \
      <dir>/experiments/ && cp -r tests/gpu <dir>/tests/
  cd <dir> && python tests/gpu/make_encoder_golden.py OUT.npz

Run from the repository root, it puts experiments/, evaluation/, tests/ and
tests/gpu/ on `sys.path`, as pytest.ini does for the tests.
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile

if __name__ == "__main__":
  for _directory in ("tests/gpu", "tests", "evaluation", "experiments"):
    sys.path.insert(0, os.path.join(os.getcwd(), _directory))

# pylint: disable=g-import-not-at-top,wrong-import-position
import numpy as np
import torch

import gpu_path
import tiny_hf
# pylint: enable=g-import-not-at-top,wrong-import-position

ENCODER_TYPES = (
    "bert", "roberta", "electra", "albert", "mobilebert", "modernbert",
    "deberta-v2",
)  # fmt: skip
# Plans of one window each, and one such plan with two plans of several
# windows: the GPU path's two ways through `forward_per_window`.
BATCHES = {
    "short": gpu_path.SHORT_PLANS,
    "windowed": gpu_path.SHORT_PLANS[:1] + gpu_path.LONG_PLANS,
}


def outputs(model_type: str, checkpoint: str) -> dict[str, np.ndarray]:
  """What the GPU path computes for a checkpoint, on CPU, on one thread.

  `gpu_path.joint_model(gpu_path.predictor(checkpoint), seed=0)` runs each
  batch of `BATCHES` inside `gpu_path.cpu_fp32()`, with torch on one thread;
  the caller's thread count is restored after.

  Args:
    model_type: The checkpoint's model type, the keys' prefix.
    checkpoint: The checkpoint directory.

  Returns:
    Per batch, at `f"{model_type}.{batch}.{kind}"`: `llm_half`, float32
    [B, D] (`gpu_path.llm_half`); `predictions`, float32 [B]; `windows`,
    int64 [B], the windows of each plan (`forward_per_window`'s owners).
  """
  threads = torch.get_num_threads()
  torch.set_num_threads(1)
  try:
    with gpu_path.cpu_fp32():
      model = gpu_path.joint_model(gpu_path.predictor(checkpoint), seed=0)
      arrays = {}
      for batch, texts in BATCHES.items():
        key = f"{model_type}.{batch}."
        arrays[key + "llm_half"] = gpu_path.llm_half(model, texts)
        arrays[key + "predictions"] = gpu_path.predictions(model, texts)
        with torch.no_grad():
          _, _, _, owners, _ = model.llm.forward_per_window(list(texts))
        arrays[key + "windows"] = np.bincount(
            owners.numpy(), minlength=len(texts)
        )
  finally:
    torch.set_num_threads(threads)
  return arrays


def main(out: str) -> None:
  arrays = {}
  with tempfile.TemporaryDirectory() as directory:
    # The GPU path picks a checkpoint's loader by substrings of its path: the
    # parent names no model family, as pytest's `ckpt0` in `tiny_dir`.
    parent = pathlib.Path(directory, "ckpt")
    parent.mkdir()
    for model_type in ENCODER_TYPES:
      checkpoint = tiny_hf.make_checkpoint(model_type, parent)
      arrays.update(outputs(model_type, str(checkpoint)))
  long_plans = len(gpu_path.LONG_PLANS)
  for model_type in ENCODER_TYPES:
    short = arrays[f"{model_type}.short.windows"].tolist()
    windowed = arrays[f"{model_type}.windowed.windows"].tolist()
    print(f"{model_type}: windows per plan {short} and {windowed}")
    # The long plans take the sliding-window path.
    assert min(windowed[-long_plans:]) >= 2, (model_type, windowed)
  np.savez(out, **arrays)
  print(f"{len(arrays)} keys written to {out}")


if __name__ == "__main__":
  if len(sys.argv) != 2:
    sys.exit(f"usage: {sys.argv[0]} OUT.npz")
  main(sys.argv[1])
