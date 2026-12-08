# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Trains and evaluates SICE with the Tunix `PeftTrainer`.

SICE estimates a query's run time from its plan text (a frozen language model
of one of the `families`, with LoRA adapters, reads overlapping windows of the
plan) and the statistics of its predicates (the Canon encoder), fused by
cross-attention. `train_and_evaluate` runs the paper configuration of the
PyTorch reference (`run_main.sh`: `train.py --algo llm_price_finetune
--llm_mode lora --canon --canon_or --price_random_init --n_cross_layers 2
--cross_attn_direction one --unified_window_pool`) on a `data.SiceDataset`,
with the settings of a `TrainConfig`:

* The LoRA adapters, the Canon encoder, the fusion and the head train jointly
  for 30 epochs with Adam (`optim.make_optimizer`) on updates of 24 queries,
  reshuffled every epoch; the final weights are kept. What of the language
  model trains is the GPU path's `--llm_mode` (`llm_mode`,
  `lora.set_llm_mode`): its adapters (`lora`, the paper's), nothing
  (`inference`), or the last layer of its layer stack (`last`); each part
  keeps its learning rate in every mode. With `accumulation`
  the loss weights reproduce the reference's gradient accumulation (6
  micro-batches of 4 queries for TPC-H and TPC-DS), the epoch's short last
  update included (`data.py`).
* The language model computes in bfloat16 by default and everything else in
  float32 (`precision`, `precision.py`).
* Each update runs as micro-batches of `micro_batch` queries, whose
  gradients Tunix accumulates (`gradient_accumulation_steps`) into exactly
  the reference's update for every micro-batch size. Every dropout is active
  in training and off in evaluation.
* With `data_parallel` > 1 every batch is split over that many devices, the
  `fsdp` axis of a ('fsdp', 'tp') mesh with one device on `tp`
  (`runtime.make_mesh`), the gradient accumulation unchanged; `run.run` sets
  it to the most devices that divide the batch sizes. With `shard_weights`
  the backbone's frozen weights are loaded split over `fsdp` by their
  sharding annotations (`run.run` decides it, `--tpu_shard_weights`). The
  trained weights, the random streams and every frozen weight not split over
  `fsdp` are replicated on the mesh (`place_on_mesh`). The next training
  batch is built on a host thread while the current step runs
  (`runtime.prefetch`).
* The model is donated to the jitted training step, as Tunix donates the
  optimizer state (`SiceTrainer.jit_train_and_eval_step`): the frozen
  weights the step returns unchanged keep their buffers instead of being
  copied at every step. A step deletes the arrays it was given and the model
  holds its outputs: read the model's weights again after a step (copy them,
  e.g. to NumPy, to keep them).
* After every epoch, validation and test Q-errors are logged (logging only,
  as in the reference). `early_stop` reproduces the reference's ablation
  scripts: stop when the validation P90 has not improved for 5 epochs,
  checked from epoch 20, keeping the current weights.
* The reference trains the IMDB workloads once, on syn, and evaluates job and
  job_full with those weights: train syn with `checkpoint_dir=D`, then run
  job and job_full with `checkpoint_dir=D` and `eval_only` (or save syn's
  final weights with `save_weights` and evaluate them with `load_weights`
  and `eval_only`, as `run.py` does).
* A run with a `checkpoint_dir` that holds checkpoints resumes from the
  latest one exactly where it stopped (`SiceTrainer`): an interrupted run
  run again ends with the uninterrupted run's weights and evaluations.

Outputs in `output_dir`: `metrics.json` (Q-error summaries of the final
model, per-epoch history, parameter counts, configuration),
`test_predictions.csv` (per test query, in the reference's test order:
dataset row, label, prediction and Q-error) and `history.jsonl` (the
per-epoch summaries so far). Training metrics go to TensorBoard in `log_dir`
when it is set.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
import dataclasses
import functools
import json
import math
import os
import re
import time
from typing import Any, NamedTuple
import warnings

from absl import logging
from flax import nnx
import fsspec
import jax
from jax import numpy as jnp
from jax.interpreters import pxla
import numpy as np
from orbax.checkpoint import v1 as ocp
from tunix.sft import checkpoint_options
from tunix.sft import hooks
from tunix.sft import metrics_logger
from tunix.sft import peft_trainer
from tunix.sft import sharding_utils
from tunix.sft import utils as tunix_utils

from sice_tpu import canon
from sice_tpu import data
from sice_tpu import families
from sice_tpu import loader
from sice_tpu import lora as lora_lib
from sice_tpu import metrics
from sice_tpu import model as sice_model
from sice_tpu import nn_utils
from sice_tpu import optim
from sice_tpu import precision
from sice_tpu import runtime

# Workloads the reference only evaluates, with the weights trained on syn.
_EVAL_ONLY_WORKLOADS = ("job", "job_full")
# `early_stop` (evaluation/trainer.py:990-1008): from this 0-based epoch
# on, a validation P90 that is not strictly below the best so far counts
# towards the patience and an improvement resets the count.
EARLY_STOP_AFTER_EPOCH = 20
EARLY_STOP_PATIENCE = 5

# Auxiliary metric of `eval_loss_fn` that carries the batch's predictions.
PREDICTION_KEY = "prediction"
METRICS_FILE = "metrics.json"
PREDICTIONS_FILE = "test_predictions.csv"
HISTORY_FILE = "history.jsonl"
# The mesh axis batches are split over (`TrainingConfig.data_sharding_axis`).
_DATA_AXIS = runtime.DATA_AXIS
# Frozen backbone weights: plain `nnx.Param`, neither adapters nor trained.
_FROZEN = runtime.FROZEN
# The key of a checkpoint's custom metadata that holds the run state Tunix
# does not restore (`SiceTrainer`).
RUN_STATE_KEY = "sice_run_state"
# JAX's deprecation notice of the legacy `with mesh:` context, which
# `PeftTrainer` reads, so SICE keeps it (`_legacy_mesh`).
_LEGACY_MESH_DEPRECATION = (
    "jax.interpreters.pxla.thread_resources is deprecated"
)


@dataclasses.dataclass(frozen=True)
class TrainConfig:
  """Run settings of `train_and_evaluate`.

  None selects the default rule of `micro_batch`, `eval_batch_size`,
  `window_bucket` and `max_steps`.

  Attributes:
    output_dir: Directory for `metrics.json`, `test_predictions.csv` and
      `history.jsonl`.
    backbone: bert2 (google/bert_uncased_L-2_H-256_A-4), sentbert
      (sentence-transformers/all-MiniLM-L12-v2), bert4
      (google/bert_uncased_L-4_H-768_A-12), or another Hugging Face id or
      local directory of a model family the TPU path implements
      (`families.FAMILIES`).
    epochs: Training epochs.
    batch_size: Queries per optimizer update.
    micro_batch: Queries per forward and backward pass, a divisor of
      `batch_size`. Default: the micro-batch size of `accumulation`, else
      `batch_size`. Every update is the same for every value; smaller values
      need less memory.
    accumulation: The reference's gradient accumulation that the loss weights
      reproduce, (micro-batch size, accumulation steps) with product
      `batch_size`: each micro-batch's mean squared error divided by the
      steps, the epoch's short last update included (`train.py --batch_size`
      and `--grad_accum_steps`; run_main.sh passes (4, 6) for tpch and
      tpcds). None: an update's loss is the mean over its queries.
    eval_batch_size: Queries per evaluation batch (default: the micro-batch
      size). Outputs do not depend on it.
    window_bucket: The packed plan windows of a batch fill a window axis whose
      length is the smallest multiple of this that holds them. Default
      (`default_window_bucket`): with `single_window`, the micro-batch size;
      otherwise 16 per 6 queries of the micro-batch, 16 * ceil(micro_batch /
      6) (16 for 4 queries, 64 for 24); either rounded up to a multiple of
      `data_parallel`. With `window_chunk`, the bucket, given or default, is
      rounded up to a multiple of the chunk (`batch_shapes`). Smaller values
      waste less backbone compute on padding windows but compile more batch
      shapes. Outputs do not depend on it beyond float rounding.
    single_window: Every plan of the dataset fits one window
      (`data.max_windows(ds) == 1`), so a micro-batch holds one window per
      query: the default window bucket is the micro-batch size.
    lr: Learning rate of the language model's trained weights (`llm_mode`),
      the fusion and the head.
    canon_lr: Constant learning rate of the Canon encoder.
    seed: Seed of the initialisation, dropout and data order.
    checkpoint_dir: Checkpoint directory of this run (empty: no checkpoints;
      relative to the working directory). The latest checkpoint in it is
      restored and training resumes from it, exactly where the run that
      wrote it stopped (`SiceTrainer`).
    checkpoint_every_epochs: Epochs between checkpoints (the reference's
      `--checkpoint_interval 5`).
    early_stop: Stop when the validation P90 Q-error stops improving (the
      reference's ablation scripts). Off on the paper path.
    max_steps: Debug: stop after this many optimizer updates (default: all
      epochs).
    log_dir: TensorBoard directory of the training metrics (empty: no metrics
      backend).
    remat: Recompute each backbone layer in the backward pass (saves memory,
      same results).
    window_chunk: The backbone encodes the windows of a batch in chunks of
      this many (`model.encode_windows`), rounded up to a multiple of
      `data_parallel` (`effective_window_chunk`), which bounds its memory
      for batches of many windows in evaluation and in training, where
      each chunk's forward runs again in the backward pass. None: every
      window at once. It keeps the method but changes the dropout masks
      drawn in training (each chunk draws its own); evaluation outputs
      change only by float rounding.
    data_parallel: Devices to split every batch over (data parallelism); 1
      runs on one device. Must divide the micro-batch and evaluation batch
      sizes and `window_bucket` (`batch_shapes`, which resolve the default
      bucket at this degree). `run.run` sets it to the largest such number
      up to the machine's local devices or `--tpu_devices`
      (`run._with_data_parallel`).
    shard_weights: Load the backbone's frozen weights split over the mesh's
      `fsdp` axis by their sharding annotations (each device holds
      1/`data_parallel` of every annotated dimension), instead of whole on
      every device. Only for more than one device and a family that splits
      its weights (`families.Family.shardable`: the decoders); `run.run`
      sets it from `--tpu_shard_weights` (`run._with_shard_weights`).
      Outputs do not depend on it beyond float rounding.
    eval_only: Only evaluate, without training: the latest checkpoint in
      `checkpoint_dir`, or with no `checkpoint_dir` the model's weights as
      given (e.g. from `load_weights`). The reference evaluates JOB-light and
      JOB (job, job_full) this way, with the weights trained on the synthetic
      workload (syn).
    precision: The precision policy, "bf16" or "fp32" (`train.py
      --tpu_precision`, `precision.py`). bf16: the language model's frozen
      weights are stored in bfloat16 and it computes in bfloat16. fp32:
      float32 throughout, at the default matmul precision "highest". Canon,
      the fusion and the head compute in float32 under both. `build_model`
      builds the model with it; `train_and_evaluate` needs a model built so.
    llm_mode: What of the language model trains (`train.py --llm_mode`,
      `lora.set_llm_mode`): "lora" its LoRA adapters; "inference" nothing
      (the adapters stay, frozen); "last" the last layer of its layer stack
      (`lora.last_layer`), its adapters included, the adapters elsewhere
      frozen, the layer's weights as float32 copies of the loaded ones.
      `build_model` builds the model with it.
    quantification: The GPU path's `--quantification` ("None", "4-bit" or
      "8-bit"). The TPU path quantises nothing; under `llm_mode` "last",
      anything but "None" keeps the layer's weight matrices frozen, as the
      GPU path's quantised model does, and trains its norms, biases and
      adapters.
    init_llm_from: A PyTorch state dict that the backbone starts from
      (`train.py --init_llm_from`, usually a GPU run's `<prefix>_llm.pt`;
      relative to the working directory), loaded as the GPU path loads it
      (`build_model`). Empty: none. A path that names nothing gets the GPU
      path's warning, and the backbone is the checkpoint's.
  """

  output_dir: str
  backbone: str = "bert2"
  epochs: int = 30
  batch_size: int = 24
  micro_batch: int | None = None
  accumulation: tuple[int, int] | None = None
  eval_batch_size: int | None = None
  window_bucket: int | None = None
  single_window: bool = False
  lr: float = 1e-4
  canon_lr: float = 2e-5
  seed: int = 42
  checkpoint_dir: str = ""
  checkpoint_every_epochs: int = 5
  early_stop: bool = False
  max_steps: int | None = None
  log_dir: str = ""
  remat: bool = False
  window_chunk: int | None = None
  data_parallel: int = 1
  shard_weights: bool = False
  eval_only: bool = False
  precision: str = "bf16"
  llm_mode: str = "lora"
  quantification: str = "None"
  init_llm_from: str = ""


def default_window_bucket(
    micro_batch: int, data_parallel: int = 1, *, single_window: bool = False
) -> int:
  """The default `window_bucket`: room for the windows of a micro-batch.

  Args:
    micro_batch: Queries per micro-batch.
    data_parallel: Devices the packed window axis is split over.
    single_window: Every plan fits one window.

  Returns:
    With `single_window`, `micro_batch` (one window per query); otherwise 16
    per 6 queries, 16 * ceil(micro_batch / 6). Either rounded up to a
    multiple of `data_parallel`.
  """
  bucket = micro_batch if single_window else 16 * -(-micro_batch // 6)
  return -(-bucket // data_parallel) * data_parallel


def effective_window_chunk(config: TrainConfig) -> int | None:
  """The windows per backbone call of a run (`model.encode_windows`).

  Args:
    config: The run settings.

  Returns:
    None without `config.window_chunk` (every window at once), else
    `window_chunk` rounded up to a multiple of `data_parallel`, so that the
    windows of every chunk split evenly over the devices of the window axis.

  Raises:
    ValueError: If `window_chunk` is below 1.
  """
  chunk, data_parallel = config.window_chunk, config.data_parallel
  if chunk is None:
    return None
  if chunk < 1:
    raise ValueError(
        f"window_chunk={chunk} must be at least 1 (None: every window at"
        " once)."
    )
  return -(-chunk // data_parallel) * data_parallel


class BatchShapes(NamedTuple):
  """The sizes of the batches a run uses (`TrainConfig`'s defaults resolved).

  Attributes:
    micro_batch: Queries per training micro-batch.
    eval_batch_size: Queries per evaluation batch.
    window_bucket: The packed window axis is a multiple of it.
  """

  micro_batch: int
  eval_batch_size: int
  window_bucket: int


def batch_shapes(config: TrainConfig) -> BatchShapes:
  """The batch sizes `train_and_evaluate` runs with, as it resolves them.

  Args:
    config: The run settings. The default window bucket depends on its
      `data_parallel` and `single_window` (`default_window_bucket`).

  Returns:
    `config.micro_batch`, `config.eval_batch_size` and `config.window_bucket`,
    with the defaults described in `TrainConfig` where they are None. With a
    window chunk, the window bucket is rounded up to a multiple of
    `effective_window_chunk(config)`, so that the chunks divide every
    batch's window axis.
  """
  accumulation = config.accumulation
  micro_batch = config.micro_batch or (
      accumulation[0] if accumulation else config.batch_size
  )
  bucket = config.window_bucket or default_window_bucket(
      micro_batch, config.data_parallel, single_window=config.single_window
  )
  chunk = effective_window_chunk(config)
  if chunk is not None:
    bucket = -(-bucket // chunk) * chunk
  return BatchShapes(
      micro_batch=micro_batch,
      eval_batch_size=config.eval_batch_size or micro_batch,
      window_bucket=bucket,
  )


def build_model(
    config: TrainConfig,
    ds: data.SiceDataset,
    *,
    mesh: jax.sharding.Mesh | None = None,
) -> sice_model.SiceModel:
  """Builds the paper-path model for a dataset.

  The backbone is loaded through its model family (`families.load_backbone`),
  started from the state dict of `config.init_llm_from` if it names one
  (`_init_llm_from`), then `config.llm_mode` sets what of it trains
  (`lora.set_llm_mode`, with the layer of `lora.last_layer` under "last"),
  so that a mode's trained copies start from the state dict. It and the
  rest of the model draw their initial weights and dropout masks from
  independent streams of `config.seed`. The model encodes the windows in
  chunks of `effective_window_chunk(config)`, and reads a window at
  position 0, or, for a causal decoder (`families.Family.causal`), as the
  mean of its fused real tokens (`model.SiceConfig.mean_pool`).

  Args:
    config: The run settings (backbone, precision, seed, remat, window
      chunk, data parallelism, weight sharding, the state dict to start
      from, and the mode with its quantification).
    ds: The dataset; it fixes the Canon input layout.
    mesh: The run's device mesh (`runtime.make_mesh`), which the backbone is
      loaded onto, its frozen weights split over `fsdp` with
      `config.shard_weights`, or None for one device. `train_and_evaluate`
      places the rest of the model on it.

  Returns:
    The model: the backbone's trained weights (its LoRA adapters under
    "lora", its last layer's weights and adapters under "last") are
    `nnx.LoRAParam`, the Canon encoder, fusion and head `TrainableParam`,
    all float32; the backbone's frozen weights are `nnx.Param`, stored in
    the precision policy's dtype (frozen adapters: float32).

  Raises:
    ValueError: If a token id of the dataset is negative or not below the
      backbone's vocabulary size, for an unknown precision or mode, for a
      backbone whose model family the TPU path does not implement, with
      `config.shard_weights` for a family that keeps its weights whole or
      without a mesh, or for a tensor of `config.init_llm_from` whose shape
      is not its weight's (`loader.init_from_state`).
  """
  key = jax.random.key(config.seed)

  def rngs(i: int) -> nnx.Rngs:
    return nnx.Rngs(
        params=jax.random.fold_in(key, i),
        dropout=jax.random.fold_in(key, i + 1),
    )

  family = families.family_of(config.backbone)
  policy = precision.policy_for(config.precision)
  encoder = families.load_backbone(
      config.backbone,
      lora=lora_lib.LoraConfig(),
      rngs=rngs(0),
      policy=policy,
      remat=config.remat,
      mesh=mesh,
      shard_weights=config.shard_weights,
  )
  if config.init_llm_from:
    _init_llm_from(encoder, family, config.init_llm_from, policy)
  lora_lib.set_llm_mode(
      encoder,
      config.llm_mode,
      last_layer=(
          lora_lib.last_layer(encoder) if config.llm_mode == "last" else None
      ),
      quantized=config.quantification != "None",
  )
  vocab_size = encoder.config.vocab_size
  low, high = int(ds.token_ids.min()), int(ds.token_ids.max())
  if low < 0 or high >= vocab_size:
    raise ValueError(
        f"The dataset's token ids run from {low} to {high}, outside the"
        f" {vocab_size}-token vocabulary of backbone={config.backbone} (ids 0"
        f" to {vocab_size - 1}); it was tokenised with another tokenizer."
    )
  model_config = sice_model.SiceConfig(
      backbone=encoder.config,
      lora=encoder.lora_config,
      canon=canon.CanonConfig.from_dims(ds.canon_dims),
      window_chunk=effective_window_chunk(config),
      mean_pool=family.causal,
  )
  return sice_model.SiceModel(model_config, rngs=rngs(2), encoder=encoder)


def _init_llm_from(
    encoder: families.Backbone,
    family: families.Family,
    path: str,
    policy: precision.Policy,
) -> None:
  """Starts a loaded backbone from a state dict, as `train.py` does.

  `train.py` (`--init_llm_from`) loads the file into its language model with
  `load_state_dict(strict=False)` when `os.path.exists(path)` holds, and
  otherwise warns and goes on. Here the file is read without the GPU path's
  model (`loader.read_torch_state`) and loaded through the family's names
  (`loader.init_from_state`); the lines printed are the GPU path's, with
  the TPU path's counts and the names skipped as unexpected.

  Args:
    encoder: The loaded backbone, with its adapters, updated in place.
    family: Its model family.
    path: The state dict, relative to the working directory.
    policy: The run's precision policy: the frozen weights' dtype.

  Raises:
    ValueError: From `loader.read_torch_state`, and for a tensor whose shape
      is not its weight's (`loader.init_from_state`).
  """
  if not os.path.exists(path):
    print(f"[init_llm_from] WARNING: file not found: {path}", flush=True)
    return
  module = families.family_module(family)
  tensors = loader.read_torch_state(path)
  report = loader.init_from_state(
      encoder,
      tensors,
      prefixes=module.CHECKPOINT_PREFIXES,
      table=module.name_table(encoder.config),
      ignore=module.is_ignored,
      dtype=policy.frozen_param_dtype,
  )
  written = report.loaded + report.adapters
  lines = [
      f"[init_llm_from] Loaded LLM weights from {path}",
      f"[init_llm_from] state_dict keys={len(tensors)}, loaded={written}"
      f" ({report.adapters} adapter tensors),"
      f" quantised={len(report.quantized)}, ignored={len(report.ignored)},"
      f" unexpected={len(report.unexpected)}",
  ]
  if report.unexpected:
    lines.append(
        "[init_llm_from] Skipped as unexpected, as"
        " load_state_dict(strict=False) skips them:"
        f" {list(report.unexpected)}"
    )
  if not written:
    lines.append(
        "[init_llm_from] ERROR: nothing loaded."
        f" sd-keys[:3]={list(tensors)[:3]}"
    )
  for line in lines:
    print(line, flush=True)


def parameter_counts(model: sice_model.SiceModel) -> dict[str, int]:
  """Parameters per component; `PeftTrainer` trains the `nnx.LoRAParam`s.

  Args:
    model: The model.

  Returns:
    The trained parameters of the backbone (`lora`: its adapters under
    `--llm_mode lora`, none under `inference`, its last layer's weights and
    adapters under `last`), `canon`, `fusion` and `head`, their sum
    `trainable`, and the `frozen` backbone weights (frozen adapters
    included).
  """
  count = nn_utils.count_params
  return {
      "lora": count(model.encoder, nnx.LoRAParam),
      "canon": count(model.canon, nnx.LoRAParam),
      "fusion": count(model.fusion, nnx.LoRAParam),
      "head": count(model.head, nnx.LoRAParam),
      "trainable": count(model, nnx.LoRAParam),
      "frozen": count(model, _FROZEN),
  }


def _rng_counts(model: sice_model.SiceModel) -> dict[str, int]:
  """The positions of the model's random streams (`nnx.RngCount`), by path."""
  return {
      "/".join(map(str, path)): int(count[...])
      for path, count in nnx.to_flat_state(nnx.state(model, nnx.RngCount))
  }


def _set_rng_counts(
    model: sice_model.SiceModel, counts: Mapping[str, int]
) -> None:
  """Moves the model's random streams to the positions `_rng_counts` gave.

  Raises:
    ValueError: If the paths are not the model's streams.
  """
  state = nnx.state(model, nnx.RngCount)
  flat = nnx.to_flat_state(state)
  paths = ["/".join(map(str, path)) for path, _ in flat]
  if sorted(paths) != sorted(counts):
    raise ValueError(
        "The checkpoint's random streams are not the model's: "
        f"{sorted(set(paths) ^ set(counts))[:5]}."
    )
  for key, (_, count) in zip(paths, flat):
    count[...] = jnp.asarray(counts[key], count[...].dtype)
  nnx.update(model, state)


def _orbax_path(path: str) -> str:
  """A path as Orbax takes it: absolute if local (Orbax rejects relative)."""
  return path if "://" in path else os.path.abspath(path)


def _legacy_mesh() -> jax.sharding.Mesh:
  """The mesh of the legacy `with mesh:` context (empty outside one).

  `PeftTrainer` reads the mesh from this context only, so the trainer enters
  it (`train_and_evaluate`), and JAX's notice that it is deprecated is
  silenced here, as pytest.ini silences it where Tunix reads the context.
  """
  with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=re.escape(_LEGACY_MESH_DEPRECATION),
        category=DeprecationWarning,
    )
    return pxla.thread_resources.env.physical_mesh


def save_weights(
    model: sice_model.SiceModel, path: str, *, updates: int
) -> None:
  """Saves a model's trained weights as an Orbax checkpoint at `path`.

  The trained weights are the `nnx.LoRAParam`s: the backbone's trained
  weights (its LoRA adapters under `--llm_mode lora`, none under
  `inference`, its last layer's weights and adapters under `last`), the
  Canon encoder, the fusion and the head; the frozen backbone weights are
  the pretrained ones `build_model` loads, and frozen adapters keep the
  values `build_model` draws. The number of updates goes with them as
  metadata. Orbax writes a temporary directory and renames it, so `path`
  exists only once the weights are complete.

  Args:
    model: The model.
    path: The checkpoint directory; it must not exist.
    updates: The optimizer updates that trained the weights.
  """
  ocp.save(
      _orbax_path(path),
      nnx.state(model, nnx.LoRAParam),
      custom_metadata={"updates": int(updates)},
  )


def load_weights(model: sice_model.SiceModel, path: str) -> int:
  """Loads `save_weights`'s weights into a model built as the saved one was.

  Args:
    model: The model, e.g. from `build_model` with the same settings.
    path: The checkpoint directory.

  Returns:
    The optimizer updates that trained the weights.
  """
  path = _orbax_path(path)
  nnx.update(model, ocp.load(path, nnx.state(model, nnx.LoRAParam)))
  return int(ocp.metadata(path).custom_metadata["updates"])


def _predictions(
    model: sice_model.SiceModel,
    batch: Mapping[str, jax.Array],
    deterministic: bool,
) -> jax.Array:
  inputs = {k: batch[k] for k in data.MODEL_INPUT_KEYS}
  return model(**inputs, deterministic=deterministic)


def train_loss_fn(
    model: sice_model.SiceModel,
    batch: Mapping[str, jax.Array],
    deterministic: bool = False,
) -> tunix_utils.LossOutput:
  """The reference's training loss on one (micro-)batch.

  `sum(weights * (prediction - labels) ** 2)` with the denominator
  `sum(loss_denominator)`. `PeftTrainer` adds up the gradients of an
  update's micro-batches and divides them by the sum of their denominators,
  which is 1, so every update follows the reference's mean squared error
  whatever the micro-batch size (see `data.py`).

  Args:
    model: The model.
    batch: A batch of `data.train_batches` (`data.BATCH_KEYS`).
    deterministic: Python bool that disables dropout. Training uses False:
      as in the reference's `model.train()`, every dropout is active. (A
      regular parameter: `nnx.value_and_grad` cannot bind keyword-only
      ones.)

  Returns:
    The loss.
  """
  error = _predictions(model, batch, deterministic) - batch["labels"]
  return tunix_utils.LossOutput(
      primary_loss=tunix_utils.WeightedMetric(
          jnp.sum(batch["weights"] * jnp.square(error)),
          jnp.sum(batch["loss_denominator"], dtype=jnp.float32),
      ),
      aux_metrics={},
  )


def eval_loss_fn(
    model: sice_model.SiceModel, batch: Mapping[str, jax.Array]
) -> tunix_utils.LossOutput:
  """Evaluation loss: the mean squared error of the real rows, dropout off.

  The squared errors of the rows with a positive weight are summed and
  divided by their number, so `PeftTrainer`'s weighted mean over the batches
  is the mean squared error of the whole split. The batch's predictions are
  returned as the auxiliary metric `PREDICTION_KEY` for `SiceTrainer`.

  Args:
    model: The model.
    batch: A batch of `data.eval_batches`; rows with weight 0 are padding.

  Returns:
    The loss, with the [B] predictions as an auxiliary metric.
  """
  predictions = _predictions(model, batch, True)
  real = (batch["weights"] > 0).astype(predictions.dtype)
  return tunix_utils.LossOutput(
      primary_loss=tunix_utils.WeightedMetric(
          jnp.sum(real * jnp.square(predictions - batch["labels"])),
          jnp.sum(real),
      ),
      aux_metrics={PREDICTION_KEY: predictions},
  )


class SiceTrainer(peft_trainer.PeftTrainer):
  """`PeftTrainer` that keeps the predictions of every evaluation batch.

  `_post_process_eval_step` (the trainer's extension point for auxiliary
  outputs) moves each batch's predictions (`PREDICTION_KEY`) to
  `eval_predictions`, for `EpochEvaluator`, instead of logging their mean.

  With gradient accumulation only an update's last micro-step computes the
  gradient norm (the others report 0), and `PeftTrainer` would log the mean
  over the micro-steps; `_post_process_train_step` makes it log their
  maximum, the update's norm. The progress bar shows no metrics: at every
  update `PeftTrainer` averages each shown metric over all earlier updates,
  so updates slow down as a run goes on. The log has every update's loss.

  The model is donated to the jitted train step too
  (`jit_train_and_eval_step`): the step returns every frozen weight
  unchanged, and without the donation it would write a second copy of every
  device's frozen weights at every step (about 3.3 GiB per chip for a 7B
  decoder split over 4 chips).

  Resuming: `PeftTrainer` restores the latest checkpoint's trained weights
  and optimizer state and skips the batches trained on before. Every
  checkpoint also holds, in its custom metadata (`RUN_STATE_KEY`), the rest
  of the state a resumed run needs: the positions of the model's random
  streams (every dropout mask draws from one) and `EpochEvaluator`'s state
  (the evaluations so far and early stopping). The trainer moves the streams
  on restore and `train_and_evaluate` hands the evaluator its state, so a
  resumed run continues exactly as the interrupted one would have.

  Attributes:
    eval_predictions: The predictions of the current evaluation pass.
    restored_state: The run state of the restored checkpoint (empty
      without one).
  """

  def __init__(
      self, *args: Any, save_interval_steps: int = 0, **kwargs: Any
  ):
    """Builds the trainer and restores the latest checkpoint, if any.

    Args:
      *args: `PeftTrainer`'s arguments.
      save_interval_steps: The updates between checkpoints (0: none).
      **kwargs: `PeftTrainer`'s keyword arguments.
    """
    super().__init__(*args, **kwargs)
    self.eval_predictions: list[jax.Array] = []
    self._save_interval_steps = save_interval_steps
    restored = self._restored_custom_metadata or {}
    self.restored_state: dict[str, Any] = dict(
        restored.get(RUN_STATE_KEY) or {}
    )
    if "rng_counts" in self.restored_state:
      _set_rng_counts(self.model, self.restored_state["rng_counts"])
    elif self.train_steps:
      logging.warning(
          "The checkpoint of update %d holds no random stream positions: the"
          " resumed run draws other dropout masks than the interrupted one"
          " would have.",
          self.train_steps,
      )

  def run_state(self) -> dict[str, Any]:
    """The run state a checkpoint holds beyond Tunix's (JSON types)."""
    state = {"rng_counts": _rng_counts(self.model)}
    if isinstance(self.training_hooks, EpochEvaluator):
      state["evaluator"] = self.training_hooks.state()
    return state

  def custom_checkpoint_metadata(self) -> dict[str, Any]:
    """The custom metadata of the checkpoint saved after this update.

    `PeftTrainer` calls it before every micro-step and with every update's
    save. Only the updates that save a checkpoint read the run state, which
    waits for the device.

    Returns:
      {RUN_STATE_KEY: run_state()} after an update that saves a checkpoint,
      else nothing.
    """
    interval = self._save_interval_steps
    if not interval or self.train_steps % interval:
      return {}
    return {RUN_STATE_KEY: self.run_state()}

  def _save_last_checkpoint(self) -> None:
    # PeftTrainer's (when the training loop ends, after its last update or
    # where early stopping ended it), with the run state.
    if not self.config.checkpoint_root_directory:
      return
    last_saved = self.checkpoint_manager.latest_step()
    if last_saved is None or last_saved < self.train_steps:
      self.checkpoint_manager.save(
          self.train_steps,
          self.model,
          self.optimizer,
          save_only_lora_params=self._lora_enabled,
          force=True,
          custom_metadata={RUN_STATE_KEY: self.run_state()},
      )

  # Adapted from Tunix's `PeftTrainer.jit_train_and_eval_step`
  # (`tunix/sft/peft_trainer.py` at d6adddf), Copyright 2025 Google LLC,
  # licensed under the Apache License, Version 2.0
  # (`LICENSES/Apache-2.0.txt`). Modified for SICE: "model" added to the
  # train step's `donate_argnames`, and the legacy mesh read through
  # `_legacy_mesh`.
  def jit_train_and_eval_step(
      self, skip_jit: bool = False, cache_nnx_graph: bool = False
  ):
    """The train and eval step functions, jitted once; the model donated.

    `PeftTrainer.jit_train_and_eval_step` at the pinned Tunix commit
    (`tunix/sft/peft_trainer.py:656-698`), with `"model"` added to the
    jitted train step's `donate_argnames` (Tunix donates the optimizer and
    the gradient accumulator only); it reads the legacy mesh through
    `_legacy_mesh`. The step returns the model's state, the frozen weights
    unchanged: donated, they alias their outputs instead of being copied at
    every step. The step deletes the arrays it is given; the model holds its
    outputs.

    Args:
      skip_jit: Return the step functions without jitting them.
      cache_nnx_graph: Cache the NNX graph of the step's arguments
        (`nnx.cached_partial`); `PeftTrainer.train` passes True.

    Returns:
      The train step and the eval step, with the model (and, for training,
      the optimizer and the gradient accumulator) bound.
    """
    train_step = self.create_train_step_fn()
    eval_step = self.create_eval_step_fn()
    if skip_jit:
      return train_step, eval_step

    if self._jitted_train_step_fn is None:
      self._shard_optimizer(_legacy_mesh())
      self._jitted_train_step_fn = nnx.jit(
          train_step,
          donate_argnames=("model", "optimizer", "grad_accumulator"),
      )
      self._jitted_eval_step_fn = nnx.jit(eval_step)

      def maybe_cache_and_partial(f, *args):
        if cache_nnx_graph:
          # wrap with partial so we can access jitted_fn in a consistent way.
          return functools.partial(nnx.cached_partial(f, *args))
        else:
          return functools.partial(f, *args)

      self._jitted_train_step_fn = maybe_cache_and_partial(
          self._jitted_train_step_fn,
          self.model,
          self.optimizer,
          self.grad_accumulator,
      )
      self._jitted_eval_step_fn = maybe_cache_and_partial(
          self._jitted_eval_step_fn, self.model
      )
    return self._jitted_train_step_fn, self._jitted_eval_step_fn

  @property
  def _tqdm_train_metrics(self) -> list[str]:
    return []

  def _post_process_train_step(self, aux: Any) -> None:
    del aux
    buffered = self._buffered_train_metrics.additional_metrics
    buffered["grad_norm"] = (buffered["grad_norm"][0], np.max)

  def _post_process_eval_step(self, aux: Any) -> None:
    self.eval_predictions.append(aux[PREDICTION_KEY])
    self._buffered_eval_metrics.additional_metrics.pop(PREDICTION_KEY)


def _real_rows(
    predictions: Sequence[jax.Array],
    batches: Sequence[Mapping[str, np.ndarray]],
) -> np.ndarray:
  """The float32 predictions of the real (weight > 0) rows of `batches`."""
  parts = [
      np.asarray(p, np.float32)[np.asarray(b["weights"]) > 0]
      for p, b in zip(predictions, batches, strict=True)
  ]
  return np.concatenate(parts) if parts else np.zeros((0,), np.float32)


@nnx.jit
def _forward(
    model: sice_model.SiceModel, inputs: dict[str, jax.Array]
) -> jax.Array:
  return model(**inputs, deterministic=True)


def predict(
    model: sice_model.SiceModel, batches: Sequence[Mapping[str, np.ndarray]]
) -> np.ndarray:
  """Evaluation-mode predictions (normalised) of the real rows of `batches`.

  Args:
    model: The model.
    batches: Batches of `data.eval_batches`.

  Returns:
    float32 predictions in (0, 1), one per real row, in order.
  """
  outputs = []
  for batch in batches:
    inputs = {k: batch[k] for k in data.MODEL_INPUT_KEYS}
    outputs.append(
        _forward(model, sharding_utils.shard_input(inputs, (_DATA_AXIS,)))
    )
  return _real_rows(outputs, batches)


class EpochEvaluator(hooks.TrainingHooks):
  """Per-epoch Q-errors and the reference's optional early stopping.

  `PeftTrainer` evaluates the validation batches before the first update and
  after every `steps_per_epoch` updates; this hook runs after each of those
  passes. It turns the pass's predictions (kept by `SiceTrainer`) into the
  validation Q-error summary and, after an epoch, predicts the test split
  for a test summary (logging only, like the reference's per-epoch test
  evaluation). Both are logged to the trainer's metrics logger (modes `eval`
  and `test`), kept in `history` and written to `history_path`.

  With `early_stop` (`evaluation/trainer.py:990-1008`), from epoch
  `EARLY_STOP_AFTER_EPOCH` on, a validation P90 that is not strictly below
  the best so far increments a counter that an improvement resets; when it
  reaches `EARLY_STOP_PATIENCE`, the hook ends training after the current
  epoch by lowering `config.max_steps`. The current weights are kept.

  After an epoch's record is kept, `on_epoch_end` receives it. `state` and
  `restore` carry the records and the early-stopping state over to a resumed
  run (`SiceTrainer`).

  Attributes:
    history: One record per evaluation pass.
    best_val_p90: Best validation P90 among the checked epochs.
    stop_epoch: The epoch after which early stopping ended training, if any.
  """

  def __init__(
      self,
      ds: data.SiceDataset,
      *,
      steps_per_epoch: int,
      val_batches: Sequence[Mapping[str, np.ndarray]],
      test_batches: Sequence[Mapping[str, np.ndarray]],
      early_stop: bool,
      history_path: str,
      on_epoch_end: Callable[[Mapping[str, Any]], None] | None = None,
  ):
    self._ds = ds
    self._steps_per_epoch = steps_per_epoch
    self._batches = {"val": val_batches, "test": test_batches}
    self._rows = {"val": ds.indices("val"), "test": ds.indices("test")}
    self._early_stop = early_stop
    self._history_path = history_path
    self._on_epoch_end = on_epoch_end
    self.history: list[dict[str, Any]] = []
    self.best_val_p90 = math.inf
    self._wait = 0
    self.stop_epoch: int | None = None

  def state(self) -> dict[str, Any]:
    """The records and the early-stopping state, in JSON types."""
    return metrics.json_safe({
        "history": self.history,
        "best_val_p90": self.best_val_p90,
        "wait": self._wait,
        "stop_epoch": self.stop_epoch,
    })

  def restore(self, state: Mapping[str, Any]) -> None:
    """Continues from a `state` (of the run a checkpoint resumes)."""
    self.history = [dict(record) for record in state["history"]]
    best = state["best_val_p90"]
    self.best_val_p90 = math.inf if best is None else best
    self._wait = state["wait"]
    self.stop_epoch = state["stop_epoch"]

  def update_early_stop(self, epoch: int, val_p90: float) -> bool:
    """Records a finished epoch's validation P90; True means stop."""
    if epoch < EARLY_STOP_AFTER_EPOCH:
      return False
    if val_p90 < self.best_val_p90:
      self.best_val_p90 = val_p90
      self._wait = 0
    else:
      self._wait += 1
    return self._wait >= EARLY_STOP_PATIENCE

  def on_train_start(self, train_ctx: peft_trainer.PeftTrainer):
    pass

  def on_train_end(self, train_ctx: peft_trainer.PeftTrainer):
    pass

  def on_train_step_start(self, train_ctx: peft_trainer.PeftTrainer):
    pass

  def on_train_step_end(
      self,
      train_ctx: peft_trainer.PeftTrainer,
      train_step: int,
      train_loss: float,
  ):
    pass

  def on_eval_step_start(self, train_ctx: peft_trainer.PeftTrainer):
    pass

  def on_eval_step_end(self, train_ctx: SiceTrainer, eval_loss: float):
    step = train_ctx.train_steps
    epoch_end = step > 0 and step % self._steps_per_epoch == 0
    val = _real_rows(train_ctx.eval_predictions, self._batches["val"])
    train_ctx.eval_predictions = []
    record = {
        "step": step,
        "epoch": step // self._steps_per_epoch - 1 if epoch_end else None,
        "val_loss": float(eval_loss),
        "val": metrics.qerror_summary(self._ds, self._rows["val"], val),
        "test": None,
    }
    if epoch_end and self._batches["test"]:
      test = predict(train_ctx.model, self._batches["test"])
      record["test"] = metrics.qerror_summary(
          self._ds, self._rows["test"], test
      )
    for split, mode in (("val", "eval"), ("test", "test")):
      for name, value in (record[split] or {}).items():
        train_ctx.metrics_logger.log(
            train_ctx.metrics_prefix, f"qerror_{name}", value, mode, step
        )
    logging.info(
        "Step %d (epoch %s): val loss %.6f | val Q-error %s | test Q-error %s",
        step,
        "init" if record["epoch"] is None else record["epoch"],
        record["val_loss"],
        metrics.summary_text(record["val"]),
        metrics.summary_text(record["test"]),
    )
    self.history.append(record)
    metrics.write_text(
        self._history_path,
        "".join(json.dumps(metrics.json_safe(r)) + "\n" for r in self.history),
    )
    if epoch_end and self._on_epoch_end is not None:
      self._on_epoch_end(record)
    if epoch_end and self._early_stop and record["val"] is not None:
      if self.update_early_stop(record["epoch"], record["val"]["q90"]):
        self.stop_epoch = record["epoch"]
        train_ctx.config.max_steps = step
        logging.info(
            "Early stop after epoch %d: no validation P90 below %.4f for %d"
            " epochs.",
            record["epoch"],
            self.best_val_p90,
            EARLY_STOP_PATIENCE,
        )


def place_on_mesh(model: nnx.Module, mesh: jax.sharding.Mesh) -> None:
  """Puts a model's state on a device mesh, replicated unless already on it.

  A leaf that is already on `mesh` (a `NamedSharding` of it, such as a
  frozen weight split over `fsdp`) keeps its sharding; every other leaf (the
  LoRA adapters, Canon, the fusion, the head, the random streams, frozen
  weights placed elsewhere) is replicated, `NamedSharding(mesh, P())`.

  Args:
    model: The model; its variables are updated in place.
    mesh: The run's device mesh (`runtime.make_mesh`).
  """
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  for _, variable in nnx.iter_graph(model):
    if not isinstance(variable, nnx.Variable):
      continue
    value = variable.get_value()
    sharding = getattr(value, "sharding", None)
    if not (
        isinstance(sharding, jax.sharding.NamedSharding)
        and sharding.mesh == mesh
    ):
      variable.set_value(jax.device_put(value, replicated))


def make_trainer(
    config: TrainConfig,
    model: sice_model.SiceModel,
    *,
    steps_per_epoch: int,
    max_steps: int,
    gradient_accumulation_steps: int = 1,
) -> SiceTrainer:
  """The `PeftTrainer` of a run, with the reference optimizer and losses.

  Args:
    config: The run settings.
    model: The model.
    steps_per_epoch: Optimizer updates per epoch (evaluation interval and
      learning-rate decay boundary).
    max_steps: Optimizer updates to run.
    gradient_accumulation_steps: Micro-batches (training batches) per update.

  Returns:
    The trainer; training uses `train_loss_fn` (dropout on), evaluation
    `eval_loss_fn` (dropout off). Both receive each batch as `batch`.
  """
  checkpointing = logging_options = None
  save_interval_steps = 0
  if config.checkpoint_dir:
    save_interval_steps = config.checkpoint_every_epochs * steps_per_epoch
    checkpointing = checkpoint_options.checkpointing_options_from_dict(
        {"save_interval_steps": save_interval_steps}
    )
  if config.log_dir:
    logging_options = metrics_logger.MetricsLoggerOptions(
        log_dir=config.log_dir, project_name="sice"
    )
  training_config = peft_trainer.TrainingConfig(
      eval_every_n_steps=steps_per_epoch,
      max_steps=max_steps,
      gradient_accumulation_steps=gradient_accumulation_steps,
      checkpoint_root_directory=(
          _orbax_path(config.checkpoint_dir) if config.checkpoint_dir else None
      ),
      checkpointing_options=checkpointing,
      metrics_logging_options=logging_options,
      data_sharding_axis=(_DATA_AXIS,),
  )
  optimizer = optim.make_optimizer(
      steps_per_epoch=steps_per_epoch, lr=config.lr, canon_lr=config.canon_lr
  )
  trainer = SiceTrainer(
      model,
      optimizer,
      training_config,
      save_interval_steps=save_interval_steps,
  )
  trainer.with_loss_fn(train_loss_fn).with_gen_model_input_fn(
      lambda batch: {"batch": batch}
  )
  trainer.eval_loss_fn = eval_loss_fn
  return trainer


@dataclasses.dataclass
class RunResult:
  """What a run produced.

  Attributes:
    metrics: The content of `metrics.json`.
    trainer: The trainer (its metrics logger holds the logged history).
    val_predictions: Final normalised validation predictions.
    test_predictions: Final normalised test predictions.
  """

  metrics: dict[str, Any]
  trainer: SiceTrainer
  val_predictions: np.ndarray
  test_predictions: np.ndarray


def train_and_evaluate(
    config: TrainConfig,
    ds: data.SiceDataset,
    model: sice_model.SiceModel,
    *,
    mesh: jax.sharding.Mesh | None = None,
    on_epoch_end: Callable[[Mapping[str, Any]], None] | None = None,
) -> RunResult:
  """Trains `model` on `ds`, evaluates it and writes the outputs.

  Args:
    config: The run settings.
    ds: The dataset.
    model: The model, e.g. from `build_model`; it is trained in place. Its
      backbone has the precision policy of `config.precision`.
    mesh: The device mesh `model` was built on (`build_model`), whose
      `fsdp` axis has `config.data_parallel` devices; None builds
      `runtime.make_mesh(config.data_parallel)` (none for one device). The
      model is placed on it (`place_on_mesh`) and every batch split over
      `fsdp`.
    on_epoch_end: Receives the record of each epoch's validation and test
      Q-errors (an element of `metrics.json`'s history), as it is made.

  Returns:
    The run's metrics, trainer and final predictions.

  Raises:
    ValueError: For inconsistent settings (including a `data_parallel` that
      does not divide the batch sizes, or one above the device count), a
      `mesh` whose `fsdp` axis is not `config.data_parallel` devices, or a
      model whose backbone was built with another precision than
      `config.precision`.
  """
  accumulation = config.accumulation
  if accumulation and math.prod(accumulation) != config.batch_size:
    raise ValueError(
        f"accumulation={tuple(accumulation)} ({accumulation[1]} micro-batches"
        f" of {accumulation[0]} queries) needs batch_size="
        f"{math.prod(accumulation)}, not {config.batch_size}."
    )
  micro_batch, eval_batch_size, bucket = batch_shapes(config)
  if config.batch_size % micro_batch:
    raise ValueError(
        f"micro_batch={micro_batch} must divide batch_size={config.batch_size}."
    )
  policy = precision.policy_for(config.precision)
  if model.encoder.policy != policy:
    raise ValueError(
        f"precision={config.precision!r} needs a backbone built with {policy},"
        f" not {model.encoder.policy} (build_model builds it from the config)."
    )
  micro_steps = config.batch_size // micro_batch
  if ds.workload in _EVAL_ONLY_WORKLOADS and not config.eval_only:
    logging.warning(
        "The reference does not train on %s: it evaluates it with the weights"
        " trained on syn (train syn with checkpoint_dir=D, then run %s with"
        " checkpoint_dir=D and eval_only).",
        ds.workload,
        ds.workload,
    )
  if jax.device_count() > config.data_parallel:
    logging.warning(
        "Using %d of %d devices: data_parallel splits every batch over more.",
        config.data_parallel,
        jax.device_count(),
    )
  rows = {split: ds.indices(split) for split in data.SPLITS}
  if not rows["train"].size:
    raise ValueError("The dataset has no training rows.")
  if config.early_stop and not rows["val"].size:
    raise ValueError("early_stop needs validation rows.")
  steps_per_epoch = data.steps_per_epoch(rows["train"].size, config.batch_size)
  max_steps = config.max_steps or config.epochs * steps_per_epoch
  counts = parameter_counts(model)
  # Every batch array is split over the devices along its first axis: the
  # query axis of the per-query arrays and the packed window axis.
  data_parallel = config.data_parallel
  if data_parallel < 1 or any(
      size % data_parallel for size in (micro_batch, eval_batch_size, bucket)
  ):
    raise ValueError(
        f"data_parallel={data_parallel} must divide micro_batch={micro_batch},"
        f" eval_batch_size={eval_batch_size} and window_bucket={bucket}."
    )
  if mesh is None:
    mesh = runtime.make_mesh(data_parallel)
  elif mesh.shape.get(_DATA_AXIS) != data_parallel:
    raise ValueError(
        f"data_parallel={data_parallel} needs a mesh of {data_parallel}"
        f" devices on its {_DATA_AXIS!r} axis, not {dict(mesh.shape)}."
    )
  logging.info(
      "SICE %s/%s: rows %s, %d updates per epoch, accumulation %s, %d"
      " micro-batches of %d queries per update, window bucket %d, %d updates;"
      " parameters %s.",
      ds.system,
      ds.workload,
      {k: int(v.size) for k, v in rows.items()},
      steps_per_epoch,
      accumulation,
      micro_steps,
      micro_batch,
      bucket,
      max_steps,
      counts,
  )

  fs, _ = fsspec.core.url_to_fs(config.output_dir)
  fs.makedirs(config.output_dir, exist_ok=True)
  val_batches, test_batches = (
      data.eval_batches(
          ds, rows[split], batch_size=eval_batch_size, window_bucket=bucket
      )
      for split in ("val", "test")
  )
  train_iter = data.train_batches(
      ds,
      rows["train"],
      batch_size=config.batch_size,
      num_epochs=config.epochs,
      seed=config.seed,
      accumulation=accumulation,
      micro_batch=micro_batch,
      window_bucket=bucket,
  )
  trainer = make_trainer(
      config,
      model,
      steps_per_epoch=steps_per_epoch,
      max_steps=max_steps,
      gradient_accumulation_steps=micro_steps,
  )
  evaluator = EpochEvaluator(
      ds,
      steps_per_epoch=steps_per_epoch,
      val_batches=val_batches,
      test_batches=test_batches,
      early_stop=config.early_stop,
      history_path=os.path.join(config.output_dir, HISTORY_FILE),
      on_epoch_end=on_epoch_end,
  )
  trainer.with_training_hooks(evaluator)
  # The trainer restored the latest checkpoint of `checkpoint_dir`, if any.
  if config.eval_only and config.checkpoint_dir and not trainer.train_steps:
    raise ValueError(
        "No checkpoint to evaluate in"
        f" checkpoint_dir={config.checkpoint_dir}."
    )
  if "evaluator" in trainer.restored_state:
    evaluator.restore(trainer.restored_state["evaluator"])
  if evaluator.stop_epoch is not None:
    # Early stopping had ended the run that wrote the checkpoint.
    max_steps = trainer.train_steps

  train_seconds = 0.0
  with contextlib.ExitStack() as stack:
    stack.enter_context(precision.default_matmul_precision(policy))
    if mesh is not None:
      stack.enter_context(mesh)
      place_on_mesh(model, mesh)
    if config.eval_only or trainer.train_steps >= max_steps:
      if config.checkpoint_dir:
        logging.info(
            "Evaluating the weights of update %d without training.",
            trainer.train_steps,
        )
      else:
        logging.info("Evaluating the model's weights without training.")
      trainer.close()
    else:
      start = time.perf_counter()
      # The thread that builds the batches ends with the training, however
      # it ends (early stopping stops it before the last batch).
      with runtime.prefetch(train_iter) as batches:
        trainer.train(batches, val_batches or None)
      train_seconds = time.perf_counter() - start
    predictions = {
        "val": predict(model, val_batches),
        "test": predict(model, test_batches),
    }

  summaries = {
      split: metrics.qerror_summary(ds, rows[split], predictions[split])
      for split in ("val", "test")
  }
  logging.info(
      "Final model after %d updates: val Q-error %s | test Q-error %s",
      trainer.train_steps,
      metrics.summary_text(summaries["val"]),
      metrics.summary_text(summaries["test"]),
  )
  # The devices the run computed on: the mesh's, or the default device.
  devices = jax.devices()[:1] if mesh is None else mesh.devices.flat
  results = metrics.json_safe({
      "val": summaries["val"],
      "test": summaries["test"],
      "num_rows": {k: int(v.size) for k, v in rows.items()},
      "training": {
          "updates": trainer.train_steps,
          "steps_per_epoch": steps_per_epoch,
          "max_steps": max_steps,
          "epochs_completed": trainer.train_steps / steps_per_epoch,
          "early_stopped": evaluator.stop_epoch is not None,
          "stop_epoch": evaluator.stop_epoch,
          "best_val_p90": evaluator.best_val_p90 if config.early_stop else None,
          "train_seconds": train_seconds,
      },
      "history": evaluator.history,
      "parameters": counts,
      "dataset": {
          "system": ds.system,
          "workload": ds.workload,
          "labels_unit": ds.meta.get("labels_unit"),
          "canon_dims": list(ds.canon_dims),
          "norm_min_cost": ds.normalizer.min_cost,
          "norm_max_cost": ds.normalizer.max_cost,
      },
      "config": {
          **dataclasses.asdict(config),
          "backbone_id": families.PAPER_BACKBONES.get(
              config.backbone, config.backbone
          ),
          "resolved_micro_batch": micro_batch,
          "gradient_accumulation_steps": micro_steps,
          "resolved_eval_batch_size": eval_batch_size,
          "resolved_window_bucket": bucket,
          "backend": jax.default_backend(),
          "devices": [str(d) for d in devices],
      },
  })
  metrics.write_text(
      os.path.join(config.output_dir, METRICS_FILE),
      json.dumps(results, indent=1, allow_nan=False) + "\n",
  )
  metrics.write_test_predictions(
      os.path.join(config.output_dir, PREDICTIONS_FILE),
      ds,
      rows["test"],
      predictions["test"],
  )
  return RunResult(
      metrics=results,
      trainer=trainer,
      val_predictions=predictions["val"],
      test_predictions=predictions["test"],
  )
