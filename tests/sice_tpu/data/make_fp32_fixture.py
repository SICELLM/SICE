# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The float32 goldens of tests/sice_tpu/precision_test.py and its state file.

This script, tests/sice_tpu/data/make_fp32_fixture.py, is the only source of
`fp32_tiny_predictions.npy`, `fp32_tiny_embeddings.npy` and
`fp32_tiny_state.npz` in this directory. It generated them once, on the code
as it stood just before the precision policy, never on later code. That code
is not part of this repository's history. The script ran from the root of a
checkout <dir> of it:

  cd <dir> && JAX_PLATFORMS=cpu python \
      <this checkout>/tests/sice_tpu/data/make_fp32_fixture.py \
      PREDICTIONS.npy EMBEDDINGS.npy STATE.npz

It builds the tiny model with copies of precision_test.py's helpers
(`_dataset`, `_write_checkpoint`, and `_tiny_model` without its last step,
which sets the adapters saved here), using only APIs that exist in that code
(`TrainConfig.precision` exists there and is ignored by `build_model`), and
predicts the tiny batch with `trainer.predict` under
`jax.default_matmul_precision("highest")`, as that code's trainer does, and
also saves the head inputs z (`SiceModel.embed`) of the same rows.

STATE.npz is the model's trainable state as `_tiny_model` leaves it:
`__lora_leaves__`, every `nnx.LoRAParam` as "<path joined with /> <shape
tuple>", sorted; `__rng_paths__`, the sorted paths of the `nnx.RngCount`s
(one per dropout); and the backbone's adapters by path
(`encoder/layers/<i>/<query|value>/lora_<a|b>`).
"""

import json
import os
import sys
import tempfile
import time

_ROOT = os.getcwd()
for _d in ("evaluation", "experiments"):
  sys.path.insert(0, os.path.join(_ROOT, _d))

from flax import nnx  # noqa: E402
import jax  # noqa: E402
import numpy as np  # noqa: E402
from safetensors import numpy as safetensors_numpy  # noqa: E402

from sice_tpu import bert  # noqa: E402
from sice_tpu import data  # noqa: E402
from sice_tpu import trainer  # noqa: E402

# ---- precision_test.py's helpers, kept runnable on that code ----------------
_VOCAB = 128
_HF_CONFIG = {
    "model_type": "bert",
    "vocab_size": _VOCAB,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "intermediate_size": 64,
    "max_position_embeddings": data.MAX_LEN,
    "type_vocab_size": 2,
    "layer_norm_eps": 1e-12,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "attention_probs_dropout_prob": 0.1,
}
_K, _J, _F, _T, _C = 2, 2, 1, 2, 1
_LENGTHS = (12, 30, 75, 140, 260, 400, 515, 640, 33, 90, 700, 20)
_SPLIT = (0,) * 8 + (1, 1) + (2, 2)
_SEED = 3


def _dataset():
  rng = np.random.default_rng(0)
  n = len(_LENGTHS)
  flat = 40 * _J + 42 * _F + 4 * _T + 75 * _C
  mask_dim = 1 + _J + _F + _T + _C
  plans = [
      np.concatenate(
          [[data.CLS_ID], rng.integers(103, _VOCAB, length - 2), [data.SEP_ID]]
      )
      for length in _LENGTHS
  ]
  canon_x = np.zeros((n, _K, flat), np.float32)
  canon_mask = np.zeros((n, _K, mask_dim), np.float32)
  num_clauses = (1 + np.arange(n) % _K).astype(np.int32)
  for i in range(n):
    canon_x[i, : num_clauses[i]] = rng.normal(size=(num_clauses[i], flat))
    canon_mask[i, : num_clauses[i]] = 1.0
  return data.SiceDataset(
      token_ids=np.concatenate(plans).astype(np.uint16),
      token_offsets=np.concatenate([[0], np.cumsum(_LENGTHS)]).astype(np.int64),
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


def _write_checkpoint(directory):
  template = bert.export_torch_weights(
      bert.BertEncoder(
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


def _tiny_model(backbone, precision):
  config = trainer.TrainConfig(
      output_dir="unused", backbone=backbone, seed=_SEED, precision=precision
  )
  model = trainer.build_model(config, _dataset())
  rng = np.random.default_rng(2)
  for _, variable in nnx.iter_graph(model):
    if isinstance(variable, nnx.LoRAParam) and not np.any(variable[...]):
      variable[...] = 0.1 * rng.standard_normal(variable.shape).astype(
          np.float32
      )
  return model


def _tiny_batches():
  ds = _dataset()
  return data.eval_batches(
      ds, np.arange(len(_LENGTHS)), batch_size=4, window_bucket=8
  )


@nnx.jit
def _embed(model, inputs):
  return model.embed(**inputs, deterministic=True)


def _embeddings(model, batches):
  """The head inputs z of the real rows of `batches`, [rows, D + 512]."""
  return np.concatenate([
      np.asarray(_embed(model, {k: b[k] for k in data.MODEL_INPUT_KEYS}))[
          b["weights"] > 0
      ]
      for b in batches
  ])
# -----------------------------------------------------------------------------


def _trainable_state(model):
  """STATE.npz's arrays (see the module docstring)."""
  lora = nnx.to_flat_state(nnx.state(model, nnx.LoRAParam))
  rng = nnx.to_flat_state(nnx.state(model, nnx.RngCount))
  adapters = {
      "/".join(map(str, path)): np.asarray(variable[...])
      for path, variable in lora
      if path[0] == "encoder"
  }
  return {
      "__lora_leaves__": np.array(
          sorted(
              f"{'/'.join(map(str, p))} {tuple(v[...].shape)}" for p, v in lora
          )
      ),
      "__rng_paths__": np.array(sorted("/".join(map(str, p)) for p, _ in rng)),
      **dict(sorted(adapters.items())),
  }


def main(out, out_embeddings, out_state):
  with tempfile.TemporaryDirectory() as directory:
    _write_checkpoint(directory)
    t0 = time.perf_counter()
    model = _tiny_model(directory, "fp32")
    state = _trainable_state(model)
    t1 = time.perf_counter()
    batches = _tiny_batches()
    with jax.default_matmul_precision("highest"):
      predictions = trainer.predict(model, batches)
      embeddings = _embeddings(model, batches)
    t2 = time.perf_counter()
    plain = trainer.predict(model, batches)
  print("build %.1fs, compile+predict %.1fs" % (t1 - t0, t2 - t1))
  print("windows per batch", [int(b["window_valid"].sum()) for b in batches])
  print("predictions", predictions.dtype, predictions.shape, predictions)
  print(
      "without the context, bit-identical:", np.array_equal(plain, predictions)
  )
  print("embeddings", embeddings.dtype, embeddings.shape)
  print(
      "state: %d LoRAParam leaves, %d RngCounts, adapters %s"
      % (
          len(state["__lora_leaves__"]),
          len(state["__rng_paths__"]),
          [k for k in state if not k.startswith("__")],
      )
  )
  assert predictions.dtype == np.float32 and np.all(np.isfinite(predictions))
  assert embeddings.dtype == np.float32 and np.all(np.isfinite(embeddings))
  np.save(out, predictions)
  np.save(out_embeddings, embeddings)
  np.savez(out_state, **state)


if __name__ == "__main__":
  if len(sys.argv) != 4:
    sys.exit(f"usage: {sys.argv[0]} PREDICTIONS.npy EMBEDDINGS.npy STATE.npz")
  main(*sys.argv[1:])
