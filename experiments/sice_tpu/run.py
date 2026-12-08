# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The TPU backend's run, which `train.py --backend tpu` calls.

`train.py` prepares the data with the GPU path's own code and then calls
`run` instead of building the PyTorch model. `run` stops on a multi-host
slice (`runtime.require_single_host`), sets up the runtime
(`runtime.setup_runtime`: the persistent XLA compilation cache in
`--tpu_cache_dir`), hands the prepared datasets off to a `data.SiceDataset`
(`handoff`), turns the arguments into a `trainer.TrainConfig` (`cli`), splits
every batch over as many of the machine's devices (at most `--tpu_devices`)
as divide the batch sizes (`_with_data_parallel`, which it logs to the main
log with its reason), builds the device mesh (`runtime.make_mesh`), decides
whether the backbone's frozen weights are split over it
(`_with_shard_weights`, `--tpu_shard_weights`, logged with its reason) and
then builds the JAX model on it, logging what the frozen weights take on
each chip. Then, as the GPU path does with its `.pt` weights:

* If the final weights of the run's configuration exist (`final/` in
  `outputs.weights_dir`), it loads them and only evaluates. The IMDB
  workloads share them: job and job_full evaluate the weights syn trained.
* Otherwise it trains (`trainer.train_and_evaluate`), resuming from the
  latest checkpoint in `checkpoints/` if an earlier run of the same command
  was interrupted on this machine, logs each epoch's validation and test
  Q-errors to the main log, and saves the final weights.

A run capped by `--tpu_max_steps N` trains at most N updates. Its weights
directory and every other output name carry `_steps<N>` (`outputs`), so a run
of every epoch neither evaluates nor resumes from its weights. Likewise, every
output name of a run on part of the data or started from a state dict carries
its option tokens, `_tr<r>` (`--train_ratio`), `_mq<N>` (`--max_queries`) and
`_init<d>` (`--init_llm_from`), so the plain run of the cell trains instead of
evaluating that run's weights.

On devices with memory statistics (TPUs) the main log then gets the most
memory a chip used. The result files (`outputs.write_results`) come last,
after training and evaluation succeeded. A validation or test prediction that
is not finite (NaN or infinite, as from a diverged run or an overflow in
bfloat16) is a failure too: a CDF of NaN Q-errors would look like a result,
and saved final weights would make the next run of the command evaluate them
instead of training. Every failure raises, so `train.py` exits with a
non-zero status and writes no result file.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import functools
import logging
import os
from typing import Any

import jax
from jax import numpy as jnp
import numpy as np
import utilsTrain

from sice_tpu import cli
from sice_tpu import families
from sice_tpu import handoff
from sice_tpu import loader
from sice_tpu import outputs
from sice_tpu import runtime
from sice_tpu import trainer


def _report(main_logger: logging.Logger, message: str) -> None:
  """Prints a message and writes it to the main log."""
  print(message, flush=True)
  main_logger.info(message)


def _with_data_parallel(
    config: trainer.TrainConfig,
    max_devices: int | None,
    main_logger: logging.Logger,
) -> trainer.TrainConfig:
  """`config` with `data_parallel` the most devices that divide its batches.

  The degrees are tried from the devices the run may use downwards, each
  with the batch sizes the trainer resolves at it (`trainer.batch_shapes`: a
  default window bucket is rounded up to a multiple of the degree), and the
  first that divides all three sizes is taken. So the default bucket never
  rules a degree out: updates of 24 queries split over 6 devices with a
  bucket of 66, where the one-device bucket, 64, would allow only 4.

  Args:
    config: The run settings.
    max_devices: `--tpu_devices`: use at most this many of the local devices
      (None: all of them).
    main_logger: `train.py`'s main logger, which gets the choice and why.

  Returns:
    `config` with `data_parallel` set; the trainer resolves the sizes the
    degree divides.
  """
  local = jax.local_device_count()
  n_devices = local if max_devices is None else min(local, max_devices)
  if n_devices < local:
    _report(
        main_logger,
        f"[TPU] --tpu_devices {max_devices}: using {n_devices} of the {local}"
        " local devices.",
    )
  # Degree 1 divides every size, so the loop ends with a degree.
  for degree in range(n_devices, 0, -1):
    shapes = trainer.batch_shapes(
        dataclasses.replace(config, data_parallel=degree)
    )
    if all(size % degree == 0 for size in shapes):
      break
  _report(
      main_logger, runtime.describe_data_parallel(n_devices, degree, *shapes)
  )
  return dataclasses.replace(config, data_parallel=degree)


def _with_shard_weights(
    config: trainer.TrainConfig, setting: str, main_logger: logging.Logger
) -> trainer.TrainConfig:
  """`config` with `shard_weights` as `--tpu_shard_weights` decides it.

  The frozen weights are split over the mesh's `fsdp` axis when the
  backbone's family splits its weights (`families.Family.shardable`), the
  run uses more than one device, the setting is not `off`, and
  `runtime.should_shard_weights` holds: always for `on`; for `auto`, when
  the frozen weights in bfloat16 (`loader.frozen_bytes`, read only then,
  whatever `--tpu_precision`) take more than a quarter of one chip's memory
  (`runtime.device_bytes`). The decision goes to the main log with its
  reason: the two sizes, the unknown memory of a chip, the family that keeps
  its weights whole, or the one device.

  Args:
    config: The run settings, with their `data_parallel`
      (`_with_data_parallel`).
    setting: `--tpu_shard_weights`: "auto", "on" or "off".
    main_logger: `train.py`'s main logger, which gets the decision.

  Returns:
    `config` with `shard_weights` set.

  Raises:
    ValueError: For "on" when the run uses one device.
  """
  flag = f"--tpu_shard_weights {setting}"
  family = families.family_of(config.backbone)
  devices = config.data_parallel
  reason = None
  if setting == "off":
    shard = False
  elif not family.shardable:
    # `cli.check_tpu_args` refused "on" for such a family.
    shard = False
    reason = f"the {family.name} family keeps its frozen weights whole"
  elif devices == 1:
    if setting == "on":
      raise ValueError(
          f"{flag} splits the frozen weights over the devices, and this run"
          " uses one device (see its data parallelism line: --tpu_devices"
          " and the batch sizes set it). Use --tpu_shard_weights auto or"
          " off."
      )
    shard, reason = False, "the run uses one device"
  else:
    chip = runtime.device_bytes()
    # Only "auto" with a known chip memory needs the frozen weights' size.
    frozen = 0
    if setting == "auto" and chip is not None:
      frozen = loader.frozen_bytes(
          loader.resolve(config.backbone), jnp.bfloat16
      )
    shard = runtime.should_shard_weights(setting, frozen, chip)
    if setting == "auto":
      reason = (
          "the memory of one chip is unknown"
          if chip is None
          else f"{runtime.format_bytes(frozen)} in bfloat16 is"
          f" {'more than' if shard else 'at most'} a quarter of one chip's"
          f" {runtime.format_bytes(chip)}"
      )
  decision = f"sharded over {devices} chips" if shard else "replicated"
  _report(
      main_logger,
      f"[TPU] Frozen weights {decision} ({flag})"
      + (f": {reason}." if reason else "."),
  )
  return dataclasses.replace(config, shard_weights=shard)


def _require_finite(
    result: trainer.RunResult,
    precision: str,
    main_logger: logging.Logger,
    *,
    trained_now: bool,
) -> None:
  """Raises if a final validation or test prediction is not finite.

  Args:
    result: The run's result.
    precision: The run's `--tpu_precision`.
    main_logger: `train.py`'s main logger, which gets the message too.
    trained_now: Whether the run trained (its final weights are not saved
      then), or evaluated saved final weights.

  Raises:
    FloatingPointError: Naming how many predictions of each split are NaN or
      infinite, and the precision.
  """
  counts = [
      (int(np.size(p) - np.count_nonzero(np.isfinite(p))), int(np.size(p)))
      for p in (result.val_predictions, result.test_predictions)
  ]
  if not any(bad for bad, _ in counts):
    return
  (bad_val, n_val), (bad_test, n_test) = counts
  message = (
      f"[TPU] {bad_val} of {n_val} validation and {bad_test} of {n_test} test"
      " predictions are not finite (NaN or infinite) with --tpu_precision"
      f" {precision}. No result files are written"
      + (", and the final weights are not saved." if trained_now else ".")
  )
  if precision == "bf16":
    message += (
        " Try --tpu_precision fp32, which runs the language model in float32."
    )
  main_logger.error(message)
  raise FloatingPointError(message)


def run(
    argsP: Any,
    load_data_result: Sequence[Any],
    tokenizer: Any,
    main_logger: logging.Logger,
) -> None:
  """Trains and evaluates SICE in JAX on the GPU path's prepared data.

  Args:
    argsP: The `train.py` arguments after data preparation.
    load_data_result: The tuple `utilsTrain.load_data` returned.
    tokenizer: The backbone's tokenizer, which prepared the data.
    main_logger: `train.py`'s main logger.

  Raises:
    RuntimeError: On a multi-host slice (`runtime.require_single_host`).
    ValueError: If the TPU backend does not support the arguments
      (`cli.check_tpu_args`), the prepared data cannot be handed off, or
      `--tpu_shard_weights on` meets a run on one device
      (`_with_shard_weights`).
    FloatingPointError: If a final validation or test prediction is not
      finite.
  """
  runtime.require_single_host()
  for note in cli.check_tpu_args(argsP):
    _report(main_logger, note)
  runtime.setup_runtime(argsP.tpu_cache_dir)
  ds = handoff.dataset_from_reference(
      load_data_result,
      argsP,
      tokenizer,
      system=argsP.db,
      workload=argsP.workload_test,
  )
  config = _with_data_parallel(
      cli.config_from_args(argsP, ds), argsP.tpu_devices, main_logger
  )
  # A causal decoder's outputs carry `_meanPool`, as `cli.config_from_args`
  # and `train.py` name them.
  mean_pool = families.family_of(argsP.model_name).causal
  final = os.path.join(
      outputs.weights_dir(argsP, mean_pool=mean_pool), outputs.FINAL
  )
  trained = os.path.isdir(final)
  if trained:
    config = dataclasses.replace(config, checkpoint_dir="", eval_only=True)
  mesh = runtime.make_mesh(config.data_parallel)
  config = _with_shard_weights(config, argsP.tpu_shard_weights, main_logger)
  main_logger.info("[TPU] %s", config)
  model = trainer.build_model(config, ds, mesh=mesh)
  _report(main_logger, runtime.describe_frozen_weights(model, mesh))
  if trained:
    updates = trainer.load_weights(model, final)
    print(
        "[auto-skip-finetune] Final finetune weights already exist -> load +"
        f" skip training: {final} ({updates} updates)",
        flush=True,
    )
    main_logger.info(
        f"[Train] Skipped training (loaded saved finetune weights from {final})"
    )
    result = trainer.train_and_evaluate(config, ds, model, mesh=mesh)
    _require_finite(
        result, argsP.tpu_precision, main_logger, trained_now=False
    )
  else:
    result = trainer.train_and_evaluate(
        config,
        ds,
        model,
        mesh=mesh,
        on_epoch_end=functools.partial(outputs.log_epoch, main_logger),
    )
    seconds = result.metrics["training"]["train_seconds"]
    main_logger.info(f"[Train] Training took {seconds * 1000:.2f} ms")
    _require_finite(
        result, argsP.tpu_precision, main_logger, trained_now=True
    )
    updates = result.trainer.train_steps
    trainer.save_weights(model, final, updates=updates)
    _report(
        main_logger,
        f"[TPU] Saved the final weights ({updates} updates) to {final}",
    )
  peak_memory = runtime.describe_peak_memory()
  if peak_memory is not None:
    _report(main_logger, peak_memory)
  # The final model's test Q-errors and result files, as the GPU path's
  # evaluation after training writes them.
  outputs.log_qerror(main_logger, "test", result.metrics["test"])
  rows = ds.indices("test")
  cdf_path, perquery_path = outputs.write_results(
      outputs.tagged_log_file(
          argsP.log_file,
          argsP.tpu_precision,
          max_steps=argsP.tpu_max_steps,
          mean_pool=mean_pool,
          options=utilsTrain.run_option_suffix(argsP),
      ),
      ds.eval_labels_ms(rows),
      ds.normalizer.unnormalize(result.test_predictions),
  )
  main_logger.info(
      "[TPU] Results written to %s and %s", cdf_path, perquery_path
  )
