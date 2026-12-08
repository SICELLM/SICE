# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Output names, result files and log lines of the TPU backend.

`train.py` skips or resumes a run when its output files exist and derives the
result files' names from the log file's (`--log_file`). Every name the TPU
path writes therefore carries the tag `_tpu`, or `_tpu_fp32` under
`--tpu_precision fp32` (`backend_tag`), so neither a GPU run and a TPU run of
the same cell nor a bf16 and an fp32 run ever read, skip over or overwrite
each other's files. A run capped at N optimizer updates (`--tpu_max_steps N`)
adds `_steps<N>` to the tag, so it shares no file with a run of every epoch
either. A causal decoder's run, which reads the mean of a window's real
tokens instead of position 0, carries `_meanPool` before the tag
(`model_family.MEAN_POOL_TAG`). A run on part of the data or started from a
state dict carries the GPU path's option tokens
(`utilsTrain.run_option_suffix`) between `_meanPool` and the tag: `_tr<r>`
for a `--train_ratio` r in (0, 1), `_mq<N>` for a positive `--max_queries` N
and `_init<d>` for an `--init_llm_from` that names a file
(`<stem>[_meanPool][_tr<r>][_mq<N>][_init<d>]<tag>_seed<S>` for a log file).
So it shares no file with the plain run of its cell, which trains instead of
evaluating its weights. A run of `run_main.sh`'s
postgres/tpch cell (BERT-2, seed 42, bf16) writes these files, relative to
`experiments/`, where `<L>` is
`sice_full_google-bert_uncased_L-2_H-256_A-4_b4_cx2_tpu` and `<P>` the GPU
path's weight prefix:

* `logs/postgres/Train_tpch_Test_tpch/<L>_seed42.log` and
  `<L>_seed42_inference.log` (`train.py`'s loggers).
* `results/postgres/Train_tpch_Test_tpch/<L>_cdf_seed42.csv` and
  `<L>_cdf_seed42_perquery.csv`: the GPU path's test Q-error CDF and
  per-query CSV (`write_results`), written last.
* `results/postgres/Train_tpch_Test_tpch/<L>_seed42/`: the trainer's own
  outputs (`run_dir`: `metrics.json`, `history.jsonl`, `test_predictions.csv`).
* `finetuned_models/postgres/tpu/<P>_tpu/` (`weights_dir`): `final/` holds the
  final weights (Orbax) and `checkpoints/` the training checkpoints, one every
  `--checkpoint_interval` epochs. The IMDB workloads share one: syn trains it,
  job and job_full evaluate it, as on the GPU path.
"""

from __future__ import annotations

from collections.abc import Mapping
import logging
import os
import re
from typing import Any

import dataset_utils
import model_family
import numpy as np
import pandas as pd
import utilsTrain

from sice_tpu import metrics

# The backend tag in the TPU path's file names, by `--tpu_precision`.
TAG = "_tpu"
_TAGS = {"bf16": TAG, "fp32": TAG + "_fp32"}
# A backend tag of any precision and step cap (`backend_tag`) at the end of a
# name's stem, which a re-tag replaces.
_BACKEND_TAG = re.compile(r"_tpu(_fp32)?(_steps\d+)?$")
# The subdirectories of `weights_dir`: the final weights and the checkpoints.
FINAL = "final"
CHECKPOINTS = "checkpoints"
# The seed suffix of run_main.sh's log names (`..._cx2_seed42.log`), which
# `train.py` turns into the result files' `_cdf_seed42`.
_SEED_SUFFIX = re.compile(r"_seed\d+$")
# The GPU path's Q-error summary lines (`print_qerror`,
# evaluation/trainer.py:125-141): label and `metrics.summarize` key.
_QERROR_LINES = (
    ("Median", "q50"),
    ("90th percentile", "q90"),
    ("95th percentile", "q95"),
    ("Max", "max"),
    ("Mean", "mean"),
)


def backend_tag(precision: str, max_steps: int | None = None) -> str:
  """The tag of a run's file names.

  `_tpu` for bf16 and `_tpu_fp32` for fp32, then `_steps<N>` for a run
  capped at N optimizer updates.

  Args:
    precision: The run's `--tpu_precision`.
    max_steps: The run's `--tpu_max_steps`, or None for a run of every epoch.

  Returns:
    `_tpu`, `_tpu_fp32`, `_tpu_steps<N>` or `_tpu_fp32_steps<N>`.

  Raises:
    ValueError: For another precision.
  """
  if precision not in _TAGS:
    raise ValueError(
        f"Unknown precision {precision!r}; expected one of {sorted(_TAGS)}."
    )
  return _TAGS[precision] + ("" if max_steps is None else f"_steps{max_steps}")


def tagged_log_file(
    log_file: str,
    precision: str,
    *,
    max_steps: int | None = None,
    mean_pool: bool = False,
    options: str = "",
) -> str:
  """The TPU path's log file for a `--log_file`.

  The run's tag (`backend_tag`) goes before the name's trailing `_seed<N>`,
  or before the extension when there is none. A causal decoder's run gets
  `_meanPool` (`model_family.MEAN_POOL_TAG`) and then the run's option
  tokens before the tag: `<stem>[_meanPool][<options>]<tag>_seed<N>.log`. A
  name that carries a tag already gets the run's tag in its place, and one
  that carries `_meanPool` or the options there keeps them: tagging a tagged
  name with the same keywords changes nothing, and a name tagged for the
  other precision or another step cap is re-tagged, not tagged twice.

  Args:
    log_file: The `--log_file` path, e.g.
      `logs/postgres/Train_tpch_Test_tpch/sice_full_M_b4_cx2_seed42.log`.
    precision: The run's `--tpu_precision`, "bf16" or "fp32".
    max_steps: The run's `--tpu_max_steps`, or None for a run of every epoch.
    mean_pool: Whether the backbone is a causal decoder
      (`families.Family.causal`).
    options: The run's option tokens (`utilsTrain.run_option_suffix`), e.g.
      `_tr0.5_mq300`, or "" for a run on all the data without an
      `--init_llm_from` file.

  Returns:
    The tagged path, e.g.
    `logs/postgres/Train_tpch_Test_tpch/sice_full_M_b4_cx2_tpu_seed42.log`
    for bf16 (`..._cx2_tpu_fp32_seed42.log` for fp32,
    `..._cx2_meanPool_tpu_steps5_seed42.log` for a decoder's bf16 run capped
    at 5 updates, and `..._cx2_tr0.5_tpu_seed42.log` for a bf16 run with
    `--train_ratio 0.5`).
  """
  tag = backend_tag(precision, max_steps)
  root, extension = os.path.splitext(log_file)
  seed = _SEED_SUFFIX.search(root)
  stem, suffix = (root[: seed.start()], seed.group()) if seed else (root, "")
  stem = _BACKEND_TAG.sub("", stem).removesuffix(options)
  if mean_pool and not stem.endswith(model_family.MEAN_POOL_TAG):
    stem += model_family.MEAN_POOL_TAG
  return f"{stem}{options}{tag}{suffix}{extension}"


def weights_dir(argsP: Any, *, mean_pool: bool = False) -> str:
  """The directory of a run's final weights and checkpoints.

  `finetuned_models/<db>/tpu/<P><options><tag>`, relative to `experiments/`
  as the GPU path's weights are, where `<tag>` is the run's `backend_tag` (of
  its `--tpu_precision` and `--tpu_max_steps`: `<P>_tpu` for a bf16 run of
  every epoch without option tokens), `<options>` the run's option tokens
  (`utilsTrain.run_option_suffix`), and `<P>` the GPU path's prefix through
  `_seed<S>` for the configuration `cli.check_tpu_args` accepts, with
  `_meanPool` (`model_family.MEAN_POOL_TAG`) right after its `_unifPool` for
  a causal decoder. `<P><options>` is the prefix of the GPU path's final
  weights (`<P><options>_llm.pt`, `_price.pt`, `_mlp.pt`; train.py's
  `prefix`). Its training workload is the canonical one, so syn, job and
  job_full share the IMDB weights.

  Args:
    argsP: The `train.py` arguments, accepted by `cli.check_tpu_args`.
    mean_pool: Whether the backbone is a causal decoder
      (`families.Family.causal`).

  Returns:
    The directory.
  """
  task = "card" if argsP.card else "time"
  model = argsP.model_name.replace("/", "-")
  # train.py's _arch_path_suffix: the only one of its parts that the TPU
  # backend's configuration leaves free is --refined_pool (a name only).
  arch = "_crossAttn" + ("_refinedPool" if argsP.refined_pool else "")
  pool = "_unifPool" + (model_family.MEAN_POOL_TAG if mean_pool else "")
  prefix = (
      f"{argsP.canonical_wl_prefix}_{task}_{argsP.llm_mode}_{model}"
      f"_b{argsP.batch_size}_canon_canonOr_llm_price{arch}{pool}_randInit"
      f"_e{argsP.num_epoch}_seed{argsP.seed}"
  )
  return os.path.join(
      "finetuned_models",
      argsP.db,
      "tpu",
      prefix
      + utilsTrain.run_option_suffix(argsP)
      + backend_tag(argsP.tpu_precision, argsP.tpu_max_steps),
  )


def run_dir(log_file: str) -> str:
  """The trainer's own output directory of a run (`TrainConfig.output_dir`).

  The log file's name without its extension, in the directory of the run's
  result files: one per test workload, also where the IMDB workloads share
  their weights.

  Args:
    log_file: The run's tagged log file.

  Returns:
    The directory, e.g.
    `results/postgres/Train_tpch_Test_tpch/sice_full_M_b4_cx2_tpu_seed42`.
  """
  cdf_path, _ = utilsTrain.derive_result_paths(log_file)
  name = os.path.splitext(os.path.basename(log_file))[0]
  return os.path.join(os.path.dirname(cdf_path), name)


def write_results(
    log_file: str, true_labels: np.ndarray, est_labels: np.ndarray
) -> tuple[str, str]:
  """Writes the GPU path's test result files of a run.

  At `utilsTrain.derive_result_paths(log_file)`: the per-query CSV of the GPU
  path's `evaluate` (columns `idx`, `true_label`, `est_label`, `q_error`, in
  test order), then the CDF of the per-query Q-errors
  (`dataset_utils.save_error_cdf`, columns `percentage`, `Qerror`). The GPU
  path writes them in that order too, and the CDF, which result tables look
  for, comes last: a run that stops between the two leaves no CDF. A pair
  with a zero gets an infinite Q-error, as on the GPU path.

  Args:
    log_file: The run's tagged log file.
    true_labels: The test labels the GPU path scores against
      (`SiceDataset.eval_labels_ms`).
    est_labels: The de-normalised test predictions, in the same order.

  Returns:
    The CDF and per-query CSV paths.
  """
  cdf_path, perquery_path = utilsTrain.derive_result_paths(log_file)
  true_labels = np.asarray(true_labels, np.float64).reshape(-1)
  est_labels = np.asarray(est_labels, np.float64).reshape(-1)
  q_errors = metrics.qerror_per_row(est_labels, true_labels)
  os.makedirs(os.path.dirname(cdf_path), exist_ok=True)
  pd.DataFrame({
      "idx": range(len(true_labels)),
      "true_label": true_labels,
      "est_label": est_labels,
      "q_error": q_errors,
  }).to_csv(perquery_path, index=False)
  print(f"Per-query predictions saved to {perquery_path}")
  dataset_utils.save_error_cdf(q_errors, cdf_path, error_type="Qerror")
  return cdf_path, perquery_path


def log_qerror(
    logger: logging.Logger,
    data_sec: str,
    summary: Mapping[str, float] | None,
) -> None:
  """Reports a Q-error summary as the GPU path's `print_qerror` does.

  The same lines on stdout and, prefixed with `[QError]`, in the main log.

  Args:
    logger: `train.py`'s main logger.
    data_sec: The data section, "val" or "test".
    summary: A `metrics.summarize` result, or None (no rows: no lines).
  """
  if summary is None:
    return
  lines = [("Data section", data_sec)]
  lines += [(label, summary[key]) for label, key in _QERROR_LINES]
  for label, value in lines:
    print(f"{label + ':':<20}{value}")
    logger.info(f"[QError] {label}: {value}")


def log_epoch(logger: logging.Logger, record: Mapping[str, Any]) -> None:
  """Reports an epoch's validation and test Q-errors as the GPU path does.

  Args:
    logger: `train.py`'s main logger.
    record: The epoch's record of `trainer.EpochEvaluator`.
  """
  log_qerror(logger, "val", record["val"])
  log_qerror(logger, "test", record["test"])
