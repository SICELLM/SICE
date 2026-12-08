# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Helpers that the `sice_tpu` tests share.

* `BERT_WINDOW`: the windows of the BERT models (512 tokens, stride 409,
  padded with [PAD], id 0, to one sequence bucket of 512), which
  `handoff.window_spec` gives their tokenizers. Datasets built without the
  hand-off use it.
* `canon_clause`: one Canon clause row and its mask, padded as the GPU path
  pads them.
* `make_dataset`: a small synthetic dataset built in memory, with BERT's
  windows; `tiny_model`: a tiny SICE model for it, on a random-weight BERT
  backbone (`TINY_BERT`, built by `bert_encoder`), as `trainer.build_model`
  seeds its parts.
* `DEBERTA_TINY`: the tiny DeBERTa-v2 configuration of `deberta_v2_test`
  and `deberta_v2_hf_parity_test`.
* `traced` and `equations`: the jaxpr of a function of a module, and the
  equations of one primitive in a jaxpr, for the tests that check what a
  computation is made of (its matmuls' dtypes, its rematerialised parts).
* `run_on_cpu_devices`: Python in a subprocess on several CPU devices, for
  the tests that need more than the one device of the test process.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import math
import os
import subprocess
import sys
from typing import Any

from flax import nnx
import jax
import numpy as np

from sice_tpu import bert
from sice_tpu import canon
from sice_tpu import data
from sice_tpu import lora as lora_lib
from sice_tpu import model as sice_model

BERT_WINDOW = data.WindowSpec(512, 409, 0, (512,))
# Canon dimensions of `make_dataset`'s data: K clauses, J join columns, F
# fanouts, T tables and C filter columns.
_K, _J, _F, _T, _C = 2, 2, 1, 2, 1
_FLAT = 40 * _J + 42 * _F + 4 * _T + 75 * _C
_MASK = 1 + _J + _F + _T + _C
# The vocabulary of `make_dataset`'s plans and of `TINY_BERT`.
TINY_VOCAB = 128
# The backbone of `tiny_model`.
TINY_BERT = bert.BertConfig(
    vocab_size=TINY_VOCAB,
    hidden_size=16,
    num_layers=1,
    num_heads=2,
    intermediate_size=32,
)
# Canon and head sizes of `tiny_model`; the token feature sizes stay those of
# the real datasets.
_CANON_OVERRIDES = dict(
    d_model=16,
    n_layers=1,
    n_heads=2,
    ffn_ratio=2.0,
    or_n_heads=2,
    len_dim=4,
    out_dim=16,
)
_MODEL_OVERRIDES = dict(head_hidden=32)
# A tiny DeBERTa-v2 configuration (its config.json) at tiny_hf's sizes with
# DeBERTa-v3's attention (log buckets, keys shared with the relative table,
# the table layer-normalised, no absolute positions or token types), 8
# buckets, so that distances of 4 and more are bucketed, and 32 positions.
DEBERTA_TINY = {
    "model_type": "deberta-v2",
    "vocab_size": 128,
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "intermediate_size": 128,
    "max_position_embeddings": 32,
    "type_vocab_size": 0,
    "layer_norm_eps": 1e-7,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "attention_probs_dropout_prob": 0.1,
    "relative_attention": True,
    "max_relative_positions": -1,
    "position_buckets": 8,
    "position_biased_input": False,
    "pos_att_type": "p2c|c2p",
    "share_att_key": True,
    "norm_rel_ebd": "layer_norm",
    "pad_token_id": 0,
}
# The value of the absent tokens' features in a padded clause row.
_PAD = -1000.0
_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
# The directories the subprocesses of `run_on_cpu_devices` import from.
_PYTHONPATH = ("experiments", "evaluation", "tests", "tests/sice_tpu")
# How much of a failed subprocess's output its error shows.
_TAIL = 4000


def canon_clause(
    rng: np.random.Generator,
    counts: Sequence[int],
    maxima: Sequence[int] = (2, 1, 2, 1),
) -> tuple[np.ndarray, list[int]]:
  """One Canon clause padded like the reference: -1000 pads and a prefix mask.

  Args:
    rng: Draws the real tokens' features, N(0, 1).
    counts: The clause's join columns, fanouts, tables and filter columns.
    maxima: The dataset's (J, F, T, C), the most of each kind of token.

  Returns:
    The clause row, float64 [40 J + 42 F + 4 T + 75 C]: each kind's real
    tokens, then its absent ones (-1000s; an absent table is
    [0, -1000, -1000, -1000]). And its mask [1 + J + F + T + C]: 1 for the
    clause and for each real token.
  """
  nj, nf, nt, nc = counts
  mj, mf, mt, mc = maxima
  x = np.concatenate([
      rng.normal(size=40 * nj),
      np.full(40 * (mj - nj), _PAD),
      rng.normal(size=42 * nf),
      np.full(42 * (mf - nf), _PAD),
      rng.normal(size=4 * nt),
      np.tile([0.0, _PAD, _PAD, _PAD], mt - nt),
      rng.normal(size=75 * nc),
      np.full(75 * (mc - nc), _PAD),
  ])
  mask = [1]
  for n, size in zip(counts, maxima):
    mask += [1] * n + [0] * (size - n)
  return x, mask


def bert_encoder(
    config: bert.BertConfig,
    lora_config: lora_lib.LoraConfig | None,
    *,
    rngs: nnx.Rngs,
    **kwargs: Any,
) -> bert.BertEncoder:
  """A random-weight encoder given its adapters and dropout streams.

  Args:
    config: The encoder's architecture.
    lora_config: Its adapters' configuration, or None for none.
    rngs: Streams for the weights and A (`params`) and the dropout streams
      (`dropout`).
    **kwargs: Other `bert.BertEncoder` arguments (`remat`, `policy`).

  Returns:
    The encoder, built and then adapted as `bert.load_pretrained` adapts a
    loaded one.
  """
  encoder = bert.BertEncoder(config, rngs=rngs, **kwargs)
  lora_lib.attach_training_modules(
      encoder, bert.LORA_TARGETS, lora_config, rngs=rngs
  )
  return encoder


def make_dataset(
    lengths: Sequence[int],
    split: Sequence[int],
    *,
    workload: str = "tpch",
    log_label_range: tuple[float, float] = (0.0, 10.0),
    seed: int = 0,
) -> data.SiceDataset:
  """Builds a small synthetic dataset in memory, with BERT's windows.

  Plans are [CLS] (101), ids in [103, TINY_VOCAB), [SEP] (102). Labels are
  exp(U(log_label_range)); the normaliser spans exp(0)..exp(10), so the
  normalised labels are about U(range / 10).

  Args:
    lengths: Token count of each plan.
    split: Split id (0 train, 1 val, 2 test) of each plan.
    workload: Workload name in the metadata.
    log_label_range: Range of the log labels.
    seed: NumPy seed.

  Returns:
    The dataset.
  """
  rng = np.random.default_rng(seed)
  n = len(lengths)
  plans = [
      np.concatenate([[101], rng.integers(103, TINY_VOCAB, l - 2), [102]])
      for l in lengths
  ]
  canon_x = np.zeros((n, _K, _FLAT), np.float32)
  canon_mask = np.zeros((n, _K, _MASK), np.float32)
  counts = np.zeros((n, 4), np.float32)
  num_clauses = np.zeros(n, np.int32)
  for i in range(n):
    num_clauses[i] = 1 + i % _K
    for k in range(num_clauses[i]):
      clause_counts = (1 + (i + k) % 2, 1, 1 + i % 2, (i + k) % 2)
      canon_x[i, k], canon_mask[i, k] = canon_clause(
          rng, clause_counts, (_J, _F, _T, _C)
      )
      if k == 0:
        counts[i] = clause_counts
  labels = np.exp(rng.uniform(*log_label_range, size=n))
  return data.SiceDataset(
      token_ids=np.concatenate(plans).astype(np.int32),
      token_offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
      window=BERT_WINDOW,
      labels=labels,
      canon_x=canon_x,
      canon_mask=canon_mask,
      canon_counts=counts,
      canon_num_clauses=num_clauses,
      split=np.asarray(split, np.int8),
      canon_dims=(_K, _J, _F, _T, _C),
      normalizer=data.Normalizer(
          float(min(1.0, labels.min())),
          float(max(math.exp(10.0), labels.max())),
      ),
      meta={"system": "postgres", "workload": workload, "labels_unit": "ms"},
  )


def tiny_model(
    ds: data.SiceDataset,
    seed: int = 0,
    *,
    encoder_seed: int = 0,
    dropout: bool = True,
    num_layers: int = TINY_BERT.num_layers,
    remat: bool = False,
    **overrides: Any,
) -> sice_model.SiceModel:
  """A tiny float32 model; all but its backbone use `build_model`'s streams.

  Args:
    ds: The dataset; it fixes the Canon input layout.
    seed: Seed of the Canon encoder, fusion and head (`build_model`'s).
    encoder_seed: Seed of the tiny backbone.
    dropout: False sets every dropout rate to 0 (else they are 0.1).
    num_layers: Layers of the backbone, `TINY_BERT` otherwise.
    remat: Rematerialise each backbone layer in the backward pass.
    **overrides: Other `model.SiceConfig` fields, e.g. `window_chunk`.

  Returns:
    The model.
  """
  bert_config = dataclasses.replace(TINY_BERT, num_layers=num_layers)
  lora_config = bert.LoraConfig()
  canon_overrides, model_overrides = _CANON_OVERRIDES, _MODEL_OVERRIDES
  if not dropout:
    bert_config = dataclasses.replace(
        bert_config, hidden_dropout=0.0, attention_dropout=0.0
    )
    lora_config = bert.LoraConfig(dropout=0.0)
    canon_overrides = dict(canon_overrides, dropout=0.0)
    model_overrides = dict(model_overrides, fusion_dropout=0.0)
  encoder = bert_encoder(
      bert_config,
      lora_config,
      rngs=nnx.Rngs(params=encoder_seed, dropout=encoder_seed + 1),
      remat=remat,
  )
  config = sice_model.SiceConfig(
      backbone=encoder.config,
      lora=encoder.lora_config,
      canon=canon.CanonConfig.from_dims(ds.canon_dims, **canon_overrides),
      **{**model_overrides, **overrides},
  )
  key = jax.random.key(seed)
  return sice_model.SiceModel(
      config,
      rngs=nnx.Rngs(
          params=jax.random.fold_in(key, 2), dropout=jax.random.fold_in(key, 3)
      ),
      encoder=encoder,
  )


def equations(jaxpr: Any, primitive: str) -> list[Any]:
  """The equations of `primitive` in `jaxpr`, its sub-jaxprs included."""
  found = []
  for equation in jaxpr.eqns:
    if equation.primitive.name == primitive:
      found.append(equation)
    for param in equation.params.values():
      for sub in param if isinstance(param, (list, tuple)) else (param,):
        if isinstance(sub, jax.extend.core.ClosedJaxpr):
          found += equations(sub.jaxpr, primitive)
        elif isinstance(sub, jax.extend.core.Jaxpr):
          found += equations(sub, primitive)
  return found


def traced(module: nnx.Module, fn: Any, *args: Any) -> Any:
  """The jaxpr of `fn(module, *args)`."""
  graphdef, state = nnx.split(module)
  return jax.make_jaxpr(
      lambda state, *args: fn(nnx.merge(graphdef, state), *args)
  )(state, *args).jaxpr


def run_on_cpu_devices(
    n: int, argv: Sequence[str], *, timeout: float = 1800
) -> subprocess.CompletedProcess:
  """Runs `python *argv` from the repository root on `n` CPU devices.

  The subprocess gets `JAX_PLATFORMS=cpu`, `JAX_NUM_CPU_DEVICES=n`, no
  `XLA_FLAGS`, and the repository's `experiments`, `evaluation`, `tests` and
  `tests/sice_tpu` as its `PYTHONPATH`, so that `-c` code can import
  `sice_tpu` and the test modules and helpers.

  Args:
    n: The number of CPU devices.
    argv: The arguments after the interpreter, e.g. `["-c", code]` or
      `["-m", "pytest", ...]`.
    timeout: Seconds before the subprocess is killed (`TimeoutExpired`).

  Returns:
    The finished process, with its output as text.

  Raises:
    AssertionError: If it exits with a non-zero status; the message has the
      end of its output and of its error output.
  """
  env = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
  env.update(
      JAX_PLATFORMS="cpu",
      JAX_NUM_CPU_DEVICES=str(n),
      PYTHONPATH=os.pathsep.join(os.path.join(_ROOT, p) for p in _PYTHONPATH),
  )
  proc = subprocess.run(
      [sys.executable, *argv],
      cwd=_ROOT,
      env=env,
      capture_output=True,
      text=True,
      timeout=timeout,
      check=False,
  )
  if proc.returncode:
    raise AssertionError(
        f"{' '.join(argv)[:200]} on {n} CPU devices exited with status"
        f" {proc.returncode}.\nstdout (end):\n{proc.stdout[-_TAIL:]}\nstderr"
        f" (end):\n{proc.stderr[-_TAIL:]}"
    )
  return proc
