# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The arguments of `train.py --backend tpu` and the run settings they give.

The TPU backend implements the configuration `run_main.sh` passes to
`train.py`: `--algo llm_price_finetune --llm_mode lora --learning_rate 0.0001
--hid_units 2048 --train_ratio 1.0 --canon --canon_or --price_random_init
--n_cross_layers 2 --cross_attn_direction one --unified_window_pool`, with
every other setting of the model, its training schedule, the data and the
labels at the parser's default. `--llm_mode` may be any of the GPU path's
modes (`families.LLM_MODES`): `inference` trains nothing of the language
model, `lora` its adapters and `last` the last layer of its layer stack
(`lora.set_llm_mode`). `--card` predicts output cardinalities from the GPU
path's labels and plans (`handoff`); as on the GPU path, a test workload
other than syn, job, job_full and stats stops the run in
`utilsTrain.prepare_paths`, and job_full's card plans, which have no SQL
file, at their SQL lookup. `--train_ratio` and `--max_queries` take every
value and do what they do on the GPU path (`handoff`): a ratio in (0, 1)
subsamples the training rows of a separate training file, a positive N keeps
the first N plans of each plan file, and every other value keeps every row.
`--init_llm_from` takes every path, as on the GPU path: a state dict, usually
a GPU run's `<prefix>_llm.pt`, that the backbone starts from
(`trainer.build_model`), and a path that names no file gets the GPU path's
warning when the model is built. The run's names carry the tokens of these
three options (`outputs`). `--num_epoch`, `--seed` and
`--checkpoint_interval` are free, and so are `--batch_size` and
`--grad_accum_steps` from 1 up. The run trains on one workload
(`--workloads_train`) from one plan directory (`--dat_paths_train`). Early
stopping is off (patience 0, whatever `--early_stop_after_epoch`) or the
ablation scripts' (`--early_stop_patience 5 --early_stop_after_epoch 20`).
`--quantification` quantises nothing, but under `--llm_mode last` it
decides, as on the GPU path, whether the layer's weight matrices train (only
under None). `--tpu_shard_weights on` needs more than one device and a
decoder, and `--tpu_max_steps` (a cap on the optimizer updates, named
`_steps<N>` in every output, `outputs.backend_tag`) is at least 1.
`check_tpu_args` rejects any other setting before data preparation starts.
The backbone (`--model_name`) must be of a model family the TPU path
implements (`families.FAMILIES`), which `train.py` checks before data
preparation too (`families.family_of`), and must not be a name that the GPU
path loads through `_load_google_model`, whose seven LoRA targets no TPU
family has (`families.gpu_loader`); its plans are cut into windows of the
model's own input length (`model_family`'s window rule,
`handoff.load_tokenizer`).
"""

from __future__ import annotations

import os
from typing import Any

import transformers
import utilsTrain

from sice_tpu import data
from sice_tpu import families
from sice_tpu import outputs
from sice_tpu import precision
from sice_tpu import trainer

# The four Canon switches that `--canon` sets.
_CANON_SWITCHES = (
    "price_n_parsing",
    "price_n_filter",
    "price_n_fanout",
    "price_n_pairwise",
)
# Constant learning rate of the Canon encoder: the GPU path's
# --price_random_init schedule with --price_warmup_epochs 0
# (evaluation/trainer.py:757-778).
CANON_LR = 2e-5


def _setting(flag: str, value: Any, accepted: Any) -> str:
  """How the error message names a setting."""
  if accepted is True:
    return f"a run without {flag}"
  if value is True:
    return flag
  return f"{flag} {value}"


def check_tpu_args(argsP: Any) -> list[str]:
  """Checks that the TPU backend implements a `train.py` configuration.

  Args:
    argsP: The parsed `train.py` arguments.

  Returns:
    Notes for the log: the settings that are ignored, and under `--llm_mode
    last` what trains where the GPU path's choice needs saying (a quantised
    model's frozen weight matrices; ALBERT's shared layer group), the only
    case in which the model's configuration is read.

  Raises:
    ValueError: For the first setting the TPU backend does not implement,
      "--backend tpu does not support <setting>", among them a mode outside
      the GPU path's, a `--model_name` that the GPU path loads through
      `_load_google_model` (`families.gpu_loader`), and
      `--tpu_shard_weights on` with `--tpu_devices 1` or for a model family
      that keeps its frozen weights whole (`families.Family.shardable`).
  """
  # (flag, value, accepted value), checked in this order: the settings that
  # run_main.sh passes, then the parser defaults the TPU backend implements.
  # --llm_mode accepts each of the GPU path's modes. --train_ratio,
  # --max_queries and --init_llm_from take every value, as on the GPU path.
  settings = (
      ("--algo", argsP.algo, "llm_price_finetune"),
      ("--llm_mode", argsP.llm_mode, families.LLM_MODES),
      ("--learning_rate", argsP.learning_rate, 1e-4),
      ("--hid_units", argsP.hid_units, 2048),
      ("--canon", all(getattr(argsP, s) for s in _CANON_SWITCHES), True),
      ("--canon_or", argsP.price_n_or, True),
      ("--price_random_init", argsP.price_random_init, True),
      ("--n_cross_layers", argsP.n_cross_layers, 2),
      ("--cross_attn_direction", argsP.cross_attn_direction, "one"),
      ("--unified_window_pool", argsP.unified_window_pool, True),
      # The labels and the data.
      ("--removed_fields", argsP.removed_fields, None),
      ("--bucketize_input", argsP.bucketize_input, None),
      ("--stats_token_inject", argsP.stats_token_inject, False),
      ("--embeddings_exist", argsP.embeddings_exist, False),
      # The model.
      ("--no_llm_residual", argsP.no_llm_residual, False),
      ("--no_or_transformer", argsP.no_or_transformer, False),
      ("--cross_attn_context", argsP.cross_attn_context, "single"),
      ("--cross_attn_dropout", argsP.cross_attn_dropout, 0.1),
      ("--canon_or_max_clauses", argsP.price_n_or_max_clauses, 16),
      ("--price_bin_size", argsP.price_bin_size, 40),
      ("--price_n_layers", argsP.price_n_layers, 6),
      ("--price_n_embd", argsP.price_n_embd, 256),
      ("--price_n_heads", argsP.price_n_heads, 8),
      ("--price_ffn_ratio", argsP.price_ffn_ratio, 4.0),
      ("--or_n_layers", argsP.or_n_layers, 1),
      ("--or_n_heads", argsP.or_n_heads, 4),
      ("--or_ffn_ratio", argsP.or_ffn_ratio, 1.0),
      ("--price_output_dim", argsP.price_output_dim, 0),
      # What trains, and the schedule.
      ("--freeze_all_price", argsP.freeze_all_price, False),
      ("--freeze_price_encoder", argsP.freeze_price_encoder, False),
      ("--unfreeze_last_n_blocks", argsP.unfreeze_last_n_blocks, 0),
      ("--freeze_llm_until_epoch", argsP.freeze_llm_until_epoch, 0),
      ("--lr_schedule", argsP.lr_schedule, "step"),
      ("--warmup_epochs", argsP.warmup_epochs, 3),
      ("--price_lr_schedule", argsP.price_lr_schedule, None),
      ("--price_warmup_epochs", argsP.price_warmup_epochs, 0),
      ("--price_warmup_lr", argsP.price_warmup_lr, None),
      ("--cross_attn_lr", argsP.cross_attn_lr, None),
      # Initial weights and file locations.
      ("--resume_checkpoint", argsP.resume_checkpoint, ""),
      (
          "--skip_train_load_finetuned_weights",
          argsP.skip_train_load_finetuned_weights,
          False,
      ),
      ("--subdir_tag", argsP.subdir_tag, ""),
  )
  for flag, value, accepted in settings:
    if flag == "--llm_mode":
      if value not in accepted:
        raise ValueError(
            f"--backend tpu does not support --llm_mode {value} (the GPU"
            f" path's modes are {', '.join(accepted[:-1])} and {accepted[-1]})"
        )
    elif value != accepted:
      raise ValueError(
          "--backend tpu does not support"
          f" {_setting(flag, value, accepted)}"
      )
  # The GPU path's _load_google_model puts LoRA on seven projections, which
  # no TPU family has: its adapters would not be the GPU path's in any mode.
  # Refused by name, before anything reads the model's configuration.
  if families.gpu_loader(argsP.model_name) == "google":
    raise ValueError(
        f"--backend tpu does not support --model_name {argsP.model_name}: the"
        " GPU path loads it through _load_google_model, with LoRA on q_proj,"
        " k_proj, v_proj, o_proj, gate_proj, up_proj and down_proj, which no"
        " TPU family has"
    )
  # Sizes that fail later, in the trainer or the degree of data parallelism,
  # or, for --tpu_max_steps, would train every epoch or not at all under a
  # capped run's name (`--tpu_devices` None: every local device;
  # `--tpu_window_chunk` 0: every window at once; `--tpu_max_steps` None:
  # every epoch).
  for flag, value, minimum in (
      ("--batch_size", argsP.batch_size, 1),
      ("--grad_accum_steps", argsP.grad_accum_steps, 1),
      ("--tpu_devices", argsP.tpu_devices, 1),
      ("--tpu_window_chunk", argsP.tpu_window_chunk, 0),
      ("--tpu_max_steps", argsP.tpu_max_steps, 1),
  ):
    if value is not None and value < minimum:
      raise ValueError(
          f"--backend tpu does not support {flag} {value} (it must be at"
          f" least {minimum})"
      )
  # --tpu_shard_weights on splits the frozen weights over the devices: it
  # needs more than one, and a family whose weights split (the decoders).
  # (`run.run` refuses it too when the batch sizes leave one device.)
  if argsP.tpu_shard_weights == "on":
    if argsP.tpu_devices == 1:
      raise ValueError(
          "--backend tpu does not support --tpu_shard_weights on with"
          " --tpu_devices 1 (it splits the frozen weights over more than one"
          " device)"
      )
    family = families.family_of(argsP.model_name)
    if not family.shardable:
      raise ValueError(
          "--backend tpu does not support --tpu_shard_weights on for"
          f" --model_name {argsP.model_name} (the {family.name} family keeps"
          " its frozen weights whole on every device)"
      )
  # One training workload from one plan directory: the hand-off reads the
  # training file again to find the raw labels (handoff._raw_labels).
  for flag, values in (
      ("--workloads_train", argsP.workloads_train),
      ("--dat_paths_train", argsP.dat_paths_train),
  ):
    if len(values) != 1:
      raise ValueError(
          f"--backend tpu does not support {flag} {' '.join(values)} (it"
          " trains on one workload, from one plan directory)"
      )
  # No early stopping (patience 0: the GPU path then never stops early,
  # whatever --early_stop_after_epoch), or the ablation scripts' rule, which
  # the trainer implements.
  early_stop = (argsP.early_stop_patience, argsP.early_stop_after_epoch)
  ablation_rule = (trainer.EARLY_STOP_PATIENCE, trainer.EARLY_STOP_AFTER_EPOCH)
  if early_stop[0] != 0 and early_stop != ablation_rule:
    raise ValueError(
        "--backend tpu does not support --early_stop_patience"
        f" {early_stop[0]} --early_stop_after_epoch {early_stop[1]}"
    )
  # Every output name derives from the log file's.
  if not argsP.log_file:
    raise ValueError("--backend tpu does not support a run without --log_file")
  notes = []
  if argsP.quantification != "None":
    dtype = precision.policy_for(argsP.tpu_precision).compute_dtype
    notes.append(
        f"--quantification {argsP.quantification} is ignored under --backend"
        " tpu: the TPU path does not quantise the language model, which runs"
        f" in {dtype.name} (--tpu_precision {argsP.tpu_precision})."
    )
  if argsP.llm_mode == "last":
    notes += _last_layer_notes(argsP)
  return notes


def _last_layer_notes(argsP: Any) -> list[str]:
  """What `--llm_mode last` trains, where the GPU path's choice needs saying.

  Under a `--quantification` other than None the layer's weight matrices
  stay frozen, as in the GPU path's quantised model, which stores them as
  integers; ALBERT's last layer is the one layer group all its layers share
  (`lora.last_layer`). Reads the model's configuration.

  Args:
    argsP: The `train.py` arguments, with `--llm_mode last`.

  Returns:
    The notes.
  """
  model_name = argsP.model_name
  notes = []
  if argsP.quantification != "None":
    notes.append(
        "--llm_mode last trains the norms, biases and adapters of"
        f" {model_name}'s last layer and keeps its weight matrices frozen, as"
        f" the GPU path's {argsP.quantification} model does (--quantification"
        " None trains them too)."
    )
  config = transformers.AutoConfig.from_pretrained(
      families.PAPER_BACKBONES.get(model_name, model_name),
      trust_remote_code=True,
  )
  if config.model_type == "albert":
    notes.append(
        f"--llm_mode last trains {model_name}'s one layer group, which all"
        f" {config.num_hidden_layers} layers share, as on the GPU path."
    )
  return notes


def config_from_args(
    argsP: Any, ds: data.SiceDataset
) -> trainer.TrainConfig:
  """The `trainer.TrainConfig` of a `train.py --backend tpu` run.

  An optimizer update holds `--batch_size` x `--grad_accum_steps` queries.
  With `--grad_accum_steps` > 1 it runs as micro-batches of `--batch_size`
  queries, each weighted as the GPU path accumulates them (the micro-batch's
  mean squared error divided by the accumulation steps); otherwise its loss
  is the mean over its queries. The workload plays no part. The dataset
  sets `single_window`: whether every plan fits one window, which sizes the
  default window bucket. `--tpu_remat auto` takes the model family's choice
  (`families.Family.remat`), `--tpu_window_chunk 0` encodes every window of
  a batch at once (`window_chunk` None), and `--tpu_max_steps` caps the
  optimizer updates (`max_steps`; None: every epoch). `--llm_mode` and
  `--quantification` go to `llm_mode` and `quantification`; the mode is in
  the weights directory's name (`outputs.weights_dir`). `--init_llm_from`
  goes to `init_llm_from` as it is.

  Args:
    argsP: The `train.py` arguments, accepted by `check_tpu_args`.
    ds: The run's dataset.

  Returns:
    The settings. The trainer's own outputs go to the run's
    `outputs.run_dir` (one per test workload), its checkpoints to
    `checkpoints/` in `outputs.weights_dir`, every `--checkpoint_interval`
    epochs (none if it is 0, as on the GPU path). Paths are relative to
    `experiments/`, and the log file is tagged first, as `train.py` tags it
    (with the run's `--tpu_precision` and `--tpu_max_steps`, `_meanPool` for
    a causal decoder, and the run's option tokens).

  Raises:
    ValueError: If the TPU path implements no family of `--model_name`
      (`families.family_of`).
  """
  family = families.family_of(argsP.model_name)
  log_file = outputs.tagged_log_file(
      argsP.log_file,
      argsP.tpu_precision,
      max_steps=argsP.tpu_max_steps,
      mean_pool=family.causal,
      options=utilsTrain.run_option_suffix(argsP),
  )
  checkpointing = argsP.checkpoint_interval > 0
  accumulating = argsP.grad_accum_steps > 1
  if argsP.tpu_remat == "auto":
    remat = family.remat
  else:
    remat = argsP.tpu_remat == "on"
  return trainer.TrainConfig(
      output_dir=outputs.run_dir(log_file),
      backbone=argsP.model_name,
      epochs=argsP.num_epoch,
      batch_size=argsP.batch_size * argsP.grad_accum_steps,
      micro_batch=argsP.batch_size if accumulating else None,
      accumulation=(
          (argsP.batch_size, argsP.grad_accum_steps) if accumulating else None
      ),
      single_window=data.max_windows(ds) == 1,
      lr=argsP.learning_rate,
      canon_lr=CANON_LR,
      seed=argsP.seed,
      checkpoint_dir=(
          os.path.join(
              outputs.weights_dir(argsP, mean_pool=family.causal),
              outputs.CHECKPOINTS,
          )
          if checkpointing
          else ""
      ),
      checkpoint_every_epochs=max(argsP.checkpoint_interval, 0),
      early_stop=argsP.early_stop_patience > 0,
      max_steps=argsP.tpu_max_steps,
      remat=remat,
      window_chunk=argsP.tpu_window_chunk or None,
      precision=argsP.tpu_precision,
      llm_mode=argsP.llm_mode,
      quantification=argsP.quantification,
      init_llm_from=argsP.init_llm_from,
  )
