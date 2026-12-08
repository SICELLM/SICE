# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The BERT training golden of tests/sice_tpu/precision_test.py.

This script, tests/sice_tpu/data/make_bert_training_golden.py, is the only
source of `bert_training_golden.npz` in this directory. It generated the file
once, on the code as it stood when the strict loader and the model-family
registry were added, a version that is not part of this repository's history.
Later code must reproduce the file bit for bit, never regenerate it
(`precision_test.test_bert_training_unchanged` runs this script on the
checkout's code). The file was made from the root of a checkout <dir> of
that code:

  cd <dir> && JAX_PLATFORMS=cpu taskset -c 0-11 python \
      tests/sice_tpu/data/make_bert_training_golden.py OUT.npz

Its result depends on the number of CPUs the process may use, by which XLA's
CPU code splits the tiny model's matmuls: the file, written with 24,
reproduces bit for bit with 12, 16 and 24; with 8, 2 of its 280 digests
differ, and with 1 to 4 the third loss and 224-225 digests. The command
above gives it 12 CPUs (`taskset -c 0-11`), as the test does.

It runs on one CPU device. With copies of precision_test.py's helpers
(`_HF_CONFIG`, `_write_checkpoint` with the `_encoder` it calls, and
`_dataset`) it writes the tiny BERT checkpoint, builds the paper model on the
synthetic dataset with `trainer.build_model`, and trains it with
`trainer.train_and_evaluate` for three updates of two micro-batches of two
queries, in float32, seed 5, with every dropout at rate 0.1. OUT.npz holds:

* `losses`: the three updates' training losses, float64;
* `rng_counts`: "<path> <count>" of every random stream after training,
  sorted;
* `lora_sha256`: "<path> <SHA-256 hex digest>" of the float32 bytes of every
  trained leaf (`nnx.LoRAParam`: the adapters, Canon, the fusion and the
  head) after training, sorted: 280 leaves.
"""

import hashlib
import json
import os
import sys
import tempfile
from typing import Any

_ROOT = os.getcwd()
for _d in ("evaluation", "experiments"):
  sys.path.insert(0, os.path.join(_ROOT, _d))

from flax import nnx  # noqa: E402
import jax  # noqa: E402
import numpy as np  # noqa: E402
from safetensors import numpy as safetensors_numpy  # noqa: E402

from sice_tpu import bert  # noqa: E402
from sice_tpu import data  # noqa: E402
from sice_tpu import lora  # noqa: E402
from sice_tpu import trainer  # noqa: E402

# ---- precision_test.py's helpers, as they stood in that code ---------------
# (`_dataset`'s window is sice_testing.BERT_WINDOW, written out.)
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


def _encoder(
    config: bert.BertConfig,
    lora_config: lora.LoraConfig | None,
    *,
    rngs: nnx.Rngs,
    **kwargs: Any,
) -> bert.BertEncoder:
  """A random-weight encoder given its adapters and dropout streams."""
  encoder = bert.BertEncoder(config, rngs=rngs, **kwargs)
  lora.attach_training_modules(
      encoder, bert.LORA_TARGETS, lora_config, rngs=rngs
  )
  return encoder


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
      window=data.WindowSpec(512, 409, 0, (512,)),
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
# -----------------------------------------------------------------------------


def _by_path(model: nnx.Module, variable_type: Any) -> dict[str, Any]:
  """The model's variables of `variable_type`, keyed by their joined paths."""
  return {
      "/".join(map(str, path)): variable
      for path, variable in nnx.to_flat_state(nnx.state(model, variable_type))
  }


def _sha256(value: Any) -> str:
  """The SHA-256 hex digest of an array's float32 bytes."""
  return hashlib.sha256(np.asarray(value, np.float32).tobytes()).hexdigest()


def main(out: str) -> None:
  if jax.device_count() != 1:
    sys.exit(f"Run on one CPU device, not {jax.devices()}.")
  with tempfile.TemporaryDirectory() as directory:
    checkpoint = os.path.join(directory, "bert")
    os.mkdir(checkpoint)
    _write_checkpoint(checkpoint)
    config = trainer.TrainConfig(
        output_dir=os.path.join(directory, "run"),
        backbone=checkpoint,
        precision="fp32",
        seed=5,
        batch_size=4,
        micro_batch=2,
        window_bucket=8,
        epochs=2,
        max_steps=3,
    )
    ds = _dataset()
    model = trainer.build_model(config, ds)
    result = trainer.train_and_evaluate(config, ds, model)
  losses = np.asarray(
      result.trainer.metrics_logger.get_metric_history("", "loss", "train"),
      np.float64,
  )
  rng_counts = sorted(
      f"{path} {int(count[...])}"
      for path, count in _by_path(model, nnx.RngCount).items()
  )
  lora_sha256 = sorted(
      f"{path} {_sha256(leaf[...])}"
      for path, leaf in _by_path(model, nnx.LoRAParam).items()
  )
  print("updates", result.trainer.train_steps, "losses", losses)
  counts = sorted({line.split()[-1] for line in rng_counts})
  print("random streams:", len(rng_counts), "at counts", counts)
  print("trained leaves:", len(lora_sha256))
  assert result.trainer.train_steps == 3 and losses.shape == (3,), losses
  assert np.all(np.isfinite(losses)) and len(lora_sha256) == 280
  np.savez(
      out,
      losses=losses,
      rng_counts=np.array(rng_counts),
      lora_sha256=np.array(lora_sha256),
  )


if __name__ == "__main__":
  if len(sys.argv) != 2:
    sys.exit(f"usage: {sys.argv[0]} OUT.npz")
  main(sys.argv[1])
