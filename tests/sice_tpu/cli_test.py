# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for the backend option (`cli.py`, `run.py`, `train.py`, `run_main.sh`).

The argument checks and run settings use `train.py`'s parser on the arguments
of `run_main.sh postgres tpch` (BERT-2, seed 42). The `train.py` tests run it
in a subprocess from `experiments/`, through the GPU path's data preparation
for postgres/tpch, with `sice_tpu.run.run` replaced; they and the `run.run`
test need `queryPlans/tpch`.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import types

import jax
import numpy as np
import pandas as pd
import pytest
import tiny_hf
import utilsTrain

from sice_tpu import cli
from sice_tpu import handoff
from sice_tpu import outputs
from sice_tpu import run
from sice_tpu import runtime
from sice_tpu import trainer

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_EXPERIMENTS = os.path.join(_ROOT, "experiments")
_HAS_TPCH = os.path.isdir(os.path.join(_ROOT, "queryPlans", "tpch"))
_NO_TPCH = "queryPlans/tpch is absent (see queryPlans/README.md)"
_TPU = ["--backend", "tpu"]
_TPU_LOG = "sice_full_google-bert_uncased_L-2_H-256_A-4_b4_cx2_tpu_seed42"
# What `runtime.describe_frozen_weights` says of a stand-in model.
_FROZEN_LINE = "[TPU] Frozen weights: 1.00 KiB in float32, on 1 chip."
# The weights directory of the run_main.sh tpch cell (BERT-2, seed 42).
_TPU_WEIGHTS = (
    "finetuned_models/postgres/tpu/tpch_time_lora_google-bert_uncased_L-2"
    "_H-256_A-4_b4_canon_canonOr_llm_price_crossAttn_unifPool_randInit_e30"
    "_seed42_tpu"
)


def _without(argv: list[str], flag: str) -> list[str]:
  """`argv` without `flag` and its value, if it has one."""
  i = argv.index(flag)
  has_value = i + 1 < len(argv) and not argv[i + 1].startswith("--")
  return argv[:i] + argv[i + 2 if has_value else i + 1 :]


# The backend option.


def test_backend_defaults_to_torch(monkeypatch, run_main_argv):
  monkeypatch.delenv("BACKEND", raising=False)
  assert utilsTrain.parse_args(run_main_argv).backend == "torch"


def test_backend_env_sets_default(monkeypatch, run_main_argv):
  monkeypatch.setenv("BACKEND", "tpu")
  assert utilsTrain.parse_args(run_main_argv).backend == "tpu"


def test_backend_env_must_name_a_backend(monkeypatch, capsys, run_main_argv):
  # argparse checks only command-line values against the choices.
  monkeypatch.setenv("BACKEND", "TPU")
  with pytest.raises(SystemExit):
    utilsTrain.parse_args(run_main_argv)
  assert "BACKEND='TPU'" in capsys.readouterr().err
  args = utilsTrain.parse_args(run_main_argv + ["--backend", "torch"])
  assert args.backend == "torch"


def test_empty_backend_env_is_unset(monkeypatch, run_main_argv):
  # As run_main.sh reads it (${BACKEND:-torch}): an empty BACKEND must not
  # stop a direct train.py call on the GPU path.
  monkeypatch.setenv("BACKEND", "")
  assert utilsTrain.parse_args(run_main_argv).backend == "torch"
  args = utilsTrain.parse_args(run_main_argv + ["--backend", "tpu"])
  assert args.backend == "tpu"


def test_tpu_settings_defaults(monkeypatch, run_main_argv):
  monkeypatch.delenv("SICE_TPU_CACHE_DIR", raising=False)
  args = utilsTrain.parse_args(run_main_argv)
  assert (args.tpu_precision, args.tpu_cache_dir) == (
      "bf16",
      "~/.cache/sice_tpu/xla",
  )
  monkeypatch.setenv("SICE_TPU_CACHE_DIR", "/cache/xla")
  args = utilsTrain.parse_args(run_main_argv + ["--tpu_precision", "fp32"])
  assert (args.tpu_precision, args.tpu_cache_dir) == ("fp32", "/cache/xla")


def test_run_main_passes_backend(tmp_path, run_main_argv):
  # A copy of run_main.sh in <tmp>/experiments/experiment_scripts runs a fake
  # `python` that appends its arguments to $ARGS_FILE.
  scripts = tmp_path / "experiments" / "experiment_scripts"
  scripts.mkdir(parents=True)
  shutil.copy(
      os.path.join(_EXPERIMENTS, "experiment_scripts", "run_main.sh"), scripts
  )
  (tmp_path / "queryPlans" / "tpch" / "postgres").mkdir(parents=True)
  fake_bin = tmp_path / "bin"
  fake_bin.mkdir()
  python = fake_bin / "python"
  python.write_text(
      '#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$ARGS_FILE"\n'
  )
  python.chmod(0o755)
  env = {k: v for k, v in os.environ.items() if k not in ("BACKEND", "EPOCHS")}
  env.update(
      PATH=f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
      MODELS="google/bert_uncased_L-2_H-256_A-4",
      SEEDS="42",
  )
  for backend in (None, "tpu"):
    args_file = tmp_path / f"args_{backend}.txt"
    run_env = dict(env, ARGS_FILE=str(args_file))
    if backend:
      run_env["BACKEND"] = backend
    subprocess.run(
        ["bash", str(scripts / "run_main.sh"), "postgres", "tpch"],
        env=run_env,
        check=True,
        capture_output=True,
    )
    assert args_file.read_text().splitlines() == [
        "train.py",
        "--backend",
        backend or "torch",
        *run_main_argv,
    ]


# Supported arguments (`check_tpu_args`).


@pytest.mark.parametrize(
    "extra,flag",
    [
        (["--cross_attn_direction", "bi"], "--cross_attn_direction"),
        (["--freeze_llm_until_epoch", "5"], "--freeze_llm_until_epoch"),
        (["--n_cross_layers", "4"], "--n_cross_layers"),
    ],
)
def test_rejects_unsupported_flags(extra, flag, run_main_argv):
  with pytest.raises(ValueError, match=re.escape(flag)):
    cli.check_tpu_args(
        utilsTrain.parse_args(run_main_argv + ["--backend", "tpu"] + extra)
    )


# Every other setting `check_tpu_args` rejects, given after run_main.sh's
# arguments (argparse keeps a flag's last value), and the flag it names.
_UNSUPPORTED = (
    (["--algo", "llm_finetune"], "--algo"),
    (["--llm_mode", "full"], "--llm_mode"),
    (["--learning_rate", "0.001"], "--learning_rate"),
    (["--hid_units", "1024"], "--hid_units"),
    (["--n_cross_layers", "0"], "--n_cross_layers"),
    (["--no_llm_residual"], "--no_llm_residual"),
    (["--no_or_transformer"], "--no_or_transformer"),
    (["--cross_attn_context", "clauses"], "--cross_attn_context"),
    (["--cross_attn_dropout", "0.3"], "--cross_attn_dropout"),
    (["--cross_attn_lr", "0.001"], "--cross_attn_lr"),
    (["--canon_or_max_clauses", "8"], "--canon_or_max_clauses"),
    (["--price_bin_size", "20"], "--price_bin_size"),
    (["--price_n_layers", "4"], "--price_n_layers"),
    (["--price_n_embd", "128"], "--price_n_embd"),
    (["--price_n_heads", "4"], "--price_n_heads"),
    (["--price_ffn_ratio", "2"], "--price_ffn_ratio"),
    (["--or_n_layers", "2"], "--or_n_layers"),
    (["--or_n_heads", "8"], "--or_n_heads"),
    (["--or_ffn_ratio", "4"], "--or_ffn_ratio"),
    (["--price_output_dim", "514"], "--price_output_dim"),
    (["--freeze_all_price"], "--freeze_all_price"),
    (["--freeze_price_encoder"], "--freeze_price_encoder"),
    (["--unfreeze_last_n_blocks", "2"], "--unfreeze_last_n_blocks"),
    (["--lr_schedule", "cosine"], "--lr_schedule"),
    (["--warmup_epochs", "5"], "--warmup_epochs"),
    (["--price_lr_schedule", "step"], "--price_lr_schedule"),
    (["--price_warmup_epochs", "5"], "--price_warmup_epochs"),
    (["--price_lr", "0.001"], "--price_warmup_lr"),
    (["--resume_checkpoint", "ckpt.pt"], "--resume_checkpoint"),
    (
        ["--skip_train_load_finetuned_weights"],
        "--skip_train_load_finetuned_weights",
    ),
    (["--subdir_tag", "model_selection"], "--subdir_tag"),
    (["--removed_fields", "cost"], "--removed_fields"),
    (["--bucketize_input", "unified"], "--bucketize_input"),
    (["--stats_token_inject"], "--stats_token_inject"),
    (["--embeddings_exist"], "--embeddings_exist"),
    (["--early_stop_patience", "5"], "--early_stop_patience"),
    (["--early_stop_patience", "-1"], "--early_stop_patience"),
    (
        ["--early_stop_patience", "3", "--early_stop_after_epoch", "20"],
        "--early_stop_patience",
    ),
    # Sizes below 1, which would fail only after data preparation.
    (["--batch_size", "0"], "--batch_size"),
    (["--batch_size", "-4"], "--batch_size"),
    (["--grad_accum_steps", "0"], "--grad_accum_steps"),
    # More than one training workload or plan directory: the hand-off reads
    # one training file.
    (["--workloads_train", "tpch", "tpcds"], "--workloads_train"),
    (
        ["--dat_paths_train", "../queryPlans/tpch/postgres/", "../x/"],
        "--dat_paths_train",
    ),
)


@pytest.mark.parametrize("extra,flag", _UNSUPPORTED)
def test_rejects_every_other_setting(extra, flag, run_main_argv):
  args = utilsTrain.parse_args(run_main_argv + _TPU + extra)
  with pytest.raises(ValueError) as error:
    cli.check_tpu_args(args)
  message = str(error.value)
  assert message.startswith("--backend tpu does not support "), message
  assert flag in message.split(), message


@pytest.mark.parametrize(
    "flag",
    [
        "--canon",
        "--canon_or",
        "--price_random_init",
        "--unified_window_pool",
        "--log_file",
    ],
)
def test_rejects_a_run_without_a_required_flag(flag, run_main_argv):
  args = utilsTrain.parse_args(_without(run_main_argv, flag) + _TPU)
  with pytest.raises(
      ValueError,
      match=f"^--backend tpu does not support a run without {flag}$",
  ):
    cli.check_tpu_args(args)


def test_run_main_flags_accepted_and_quantification_noted(run_main_argv):
  notes = cli.check_tpu_args(
      utilsTrain.parse_args(run_main_argv + ["--backend", "tpu"])
  )
  assert any("--quantification" in n for n in notes)


@pytest.mark.parametrize(
    "extra",
    [
        ["--num_epoch", "2", "--seed", "7", "--checkpoint_interval", "0"],
        # run_main.sh's settings for the other workloads.
        ["--batch_size", "24", "--grad_accum_steps", "1"],
        ["--workloads_train", "job", "--workload_test", "syn"],
        ["--model_name", "sentence-transformers/all-MiniLM-L12-v2"],
        # The ablation scripts' early stopping, and none: patience 0 stops
        # nothing on the GPU path, whatever the start epoch.
        ["--early_stop_patience", "5", "--early_stop_after_epoch", "20"],
        ["--early_stop_after_epoch", "20"],
        ["--early_stop_patience", "0", "--early_stop_after_epoch", "7"],
        ["--tpu_precision", "fp32"],
        ["--tpu_devices", "2"],
        # Every --train_ratio and --max_queries, as on the GPU path: a ratio
        # in (0, 1) subsamples the training rows, and a positive N keeps the
        # first N plans of each file; the others keep every row.
        ["--train_ratio", "-1"],
        ["--train_ratio", "0.5"],
        ["--train_ratio", "0"],
        ["--max_queries", "100"],
        ["--max_queries", "-5"],
        ["--batch_size", "1", "--grad_accum_steps", "1"],
    ],
)
def test_accepts_the_free_settings(extra, run_main_argv):
  cli.check_tpu_args(utilsTrain.parse_args(run_main_argv + _TPU + extra))


def test_accepts_a_run_without_train_ratio(run_main_argv):
  # A train.py call typed by hand gets the parser's --train_ratio -1.
  args = utilsTrain.parse_args(_without(run_main_argv, "--train_ratio") + _TPU)
  assert args.train_ratio == -1
  cli.check_tpu_args(args)


def test_card_accepted(run_main_argv):
  # Only the data change: nothing to refuse (job_full stops later, at its SQL
  # lookup, on both paths).
  for test in ("syn", "job", "job_full"):
    cli.check_tpu_args(
        utilsTrain.parse_args(
            run_main_argv
            + _TPU
            + ["--card", "--workloads_train", "syn", "--workload_test", test]
        )
    )


def test_init_llm_from_accepted(tiny_ds, run_main_argv, tmp_path):
  # Every path, as on the GPU path: a missing one is the load's WARNING.
  (tmp_path / "llm.pt").write_bytes(b"")
  for pt in (str(tmp_path / "llm.pt"), str(tmp_path / "missing.pt")):
    args = utilsTrain.parse_args(
        _without(run_main_argv, "--quantification")
        + _TPU
        + ["--init_llm_from", pt]
    )
    assert cli.check_tpu_args(args) == []
    assert cli.config_from_args(args, tiny_ds).init_llm_from == pt


def test_rejects_the_parsers_six_training_workloads(run_main_argv):
  args = utilsTrain.parse_args(
      _without(run_main_argv, "--workloads_train") + _TPU
  )
  with pytest.raises(ValueError) as error:
    cli.check_tpu_args(args)
  assert str(error.value).startswith(
      "--backend tpu does not support --workloads_train tpcds tpch syn job"
  )


def test_no_early_stopping_with_patience_0(tiny_ds, run_main_argv):
  args = utilsTrain.parse_args(
      run_main_argv + _TPU + ["--early_stop_after_epoch", "20"]
  )
  cli.check_tpu_args(args)
  assert not cli.config_from_args(args, tiny_ds).early_stop


def test_canon_switches_may_be_given_one_by_one(run_main_argv):
  switches = ["--canon_parsing", "--canon_filter", "--canon_fanout"]
  argv = _without(run_main_argv, "--canon") + switches + _TPU
  with pytest.raises(ValueError, match="without --canon$"):
    cli.check_tpu_args(utilsTrain.parse_args(argv))
  cli.check_tpu_args(utilsTrain.parse_args(argv + ["--canon_pairwise"]))


def test_no_notes_without_quantification(run_main_argv):
  argv = _without(run_main_argv, "--quantification") + _TPU
  assert cli.check_tpu_args(utilsTrain.parse_args(argv)) == []


def test_llm_mode_notes(tiny_ds, run_main_argv):
  # Every part trains at a lora run's rate in every mode, as on the GPU path:
  # nothing to note.
  def notes(*extra):
    argv = _without(run_main_argv, "--quantification") + _TPU + list(extra)
    return cli.check_tpu_args(utilsTrain.parse_args(argv))

  # BERT-2.
  modes = ("lora", "inference", "last")
  assert [notes("--llm_mode", mode) for mode in modes] == [[], [], []]
  argv = run_main_argv + _TPU + ["--llm_mode", "inference"]
  config = cli.config_from_args(utilsTrain.parse_args(argv), tiny_ds)
  assert config.llm_mode == "inference"


def test_tpu_devices_flag(run_main_argv):
  assert [
      utilsTrain.parse_args(run_main_argv + _TPU + extra).tpu_devices
      for extra in ([], ["--tpu_devices", "2"])
  ] == [None, 2]
  with pytest.raises(ValueError, match="--tpu_devices 0"):
    cli.check_tpu_args(
        utilsTrain.parse_args(run_main_argv + _TPU + ["--tpu_devices", "0"])
    )


def test_tpu_window_chunk_flag(tiny_ds, multi_window_ds, run_main_argv):
  cfg = cli.config_from_args(
      utilsTrain.parse_args(
          run_main_argv + _TPU + ["--tpu_window_chunk", "6"]
      ),
      multi_window_ds,
  )
  # 16 rounded up to a multiple of 6.
  assert (cfg.window_chunk, trainer.batch_shapes(cfg).window_bucket) == (6, 18)
  dp4 = dataclasses.replace(cfg, data_parallel=4)
  # 6 rounded up to 8.
  assert (
      trainer.effective_window_chunk(dp4),
      trainer.batch_shapes(dp4).window_bucket,
  ) == (8, 16)
  assert (
      cli.config_from_args(
          utilsTrain.parse_args(run_main_argv + _TPU), tiny_ds
      ).window_chunk
      is None
  )
  with pytest.raises(ValueError, match="--tpu_window_chunk -1"):
    cli.check_tpu_args(
        utilsTrain.parse_args(
            run_main_argv + _TPU + ["--tpu_window_chunk", "-1"]
        )
    )


def test_tpu_max_steps_flag(tiny_ds, run_main_argv):
  args = utilsTrain.parse_args(run_main_argv + _TPU + ["--tpu_max_steps", "5"])
  cfg = cli.config_from_args(args, tiny_ds)
  assert (cfg.max_steps, cfg.output_dir) == (
      5,
      "results/postgres/Train_tpch_Test_tpch/"
      + _TPU_LOG.replace("_tpu_", "_tpu_steps5_"),
  )
  assert cfg.checkpoint_dir == f"{_TPU_WEIGHTS}_steps5/checkpoints"
  assert utilsTrain.parse_args(run_main_argv + _TPU).tpu_max_steps is None
  with pytest.raises(ValueError, match="--tpu_max_steps 0"):
    cli.check_tpu_args(
        utilsTrain.parse_args(run_main_argv + _TPU + ["--tpu_max_steps", "0"])
    )


# Run settings (`config_from_args`).


def test_config_from_args_tpch(tiny_ds, run_main_argv):
  # run_main.sh passes --batch_size 4 --grad_accum_steps 6 for tpch.
  cfg = cli.config_from_args(
      utilsTrain.parse_args(run_main_argv + ["--backend", "tpu"]), tiny_ds
  )
  assert (
      cfg.batch_size,
      cfg.micro_batch,
      cfg.canon_lr,
      cfg.precision,
      cfg.epochs,
  ) == (24, 4, 2e-5, "bf16", 30)


def test_config_from_args_sets_every_field(tiny_ds, run_main_argv):
  cfg = cli.config_from_args(
      utilsTrain.parse_args(run_main_argv + _TPU), tiny_ds
  )
  assert cfg == trainer.TrainConfig(
      output_dir=f"results/postgres/Train_tpch_Test_tpch/{_TPU_LOG}",
      backbone="google/bert_uncased_L-2_H-256_A-4",
      epochs=30,
      batch_size=24,
      micro_batch=4,
      accumulation=(4, 6),
      # tiny_ds's plans fit one window each.
      single_window=True,
      lr=1e-4,
      canon_lr=2e-5,
      seed=42,
      checkpoint_dir=f"{_TPU_WEIGHTS}/checkpoints",
      checkpoint_every_epochs=5,
      early_stop=False,
      # --tpu_remat auto: BERT's family rematerialises nothing.
      remat=False,
      # --tpu_window_chunk 0: every window at once.
      window_chunk=None,
      precision="bf16",
      llm_mode="lora",
      # Quantises nothing; it decides only what --llm_mode last trains.
      quantification="4-bit",
  )
  # No gradient accumulation (the other workloads), early stopping, fp32.
  cfg = cli.config_from_args(
      utilsTrain.parse_args(
          run_main_argv
          + _TPU
          + ["--batch_size", "24", "--grad_accum_steps", "1"]
          + ["--early_stop_patience", "5", "--early_stop_after_epoch", "20"]
          + ["--seed", "7", "--num_epoch", "3", "--checkpoint_interval", "2"]
          + ["--tpu_precision", "fp32"]
      ),
      tiny_ds,
  )
  assert (
      cfg.batch_size,
      cfg.micro_batch,
      cfg.accumulation,
      cfg.early_stop,
      cfg.seed,
      cfg.epochs,
      cfg.checkpoint_every_epochs,
      cfg.precision,
  ) == (24, None, None, True, 7, 3, 2, "fp32")


def test_config_from_args_without_checkpoints(tiny_ds, run_main_argv):
  # As on the GPU path, --checkpoint_interval 0 writes no checkpoints (and
  # an interrupted run starts over).
  args = utilsTrain.parse_args(
      run_main_argv + _TPU + ["--checkpoint_interval", "0"]
  )
  cfg = cli.config_from_args(args, tiny_ds)
  assert (cfg.checkpoint_dir, cfg.checkpoint_every_epochs) == ("", 0)


def test_config_from_args_tags_the_log_file(tiny_ds, run_main_argv):
  # The outputs are the TPU path's even for an untagged --log_file.
  args = utilsTrain.parse_args(run_main_argv + _TPU)
  tagged = copy.copy(args)
  tagged.log_file = outputs.tagged_log_file(args.log_file, args.tpu_precision)
  assert "_tpu" not in args.log_file
  assert cli.config_from_args(args, tiny_ds) == cli.config_from_args(
      tagged, tiny_ds
  )


def test_config_from_args_fp32_has_its_own_outputs(tiny_ds, run_main_argv):
  # --tpu_precision fp32 neither resumes from nor skips onto a bf16 run.
  cfg = cli.config_from_args(
      utilsTrain.parse_args(
          run_main_argv + _TPU + ["--tpu_precision", "fp32"]
      ),
      tiny_ds,
  )
  stem = _TPU_LOG.replace("_tpu_", "_tpu_fp32_")
  assert (cfg.precision, cfg.output_dir, cfg.checkpoint_dir) == (
      "fp32",
      f"results/postgres/Train_tpch_Test_tpch/{stem}",
      f"{_TPU_WEIGHTS}_fp32/checkpoints",
  )


@pytest.mark.parametrize(
    "extra,want",
    [
        # run_main.sh's tpch and tpcds, and its other workloads.
        (["--batch_size", "4", "--grad_accum_steps", "6"], (24, 4, (4, 6))),
        (["--batch_size", "24", "--grad_accum_steps", "1"], (24, None, None)),
        # Not the workload's.
        (["--workload_test", "syn"], (24, 4, (4, 6))),
        (["--batch_size", "8", "--grad_accum_steps", "1"], (8, None, None)),
        (["--batch_size", "8", "--grad_accum_steps", "3"], (24, 8, (8, 3))),
    ],
)
def test_accumulation_comes_from_grad_accum_steps(
    extra, want, tiny_ds, run_main_argv
):
  args = utilsTrain.parse_args(run_main_argv + _TPU + extra)
  cfg = cli.config_from_args(args, tiny_ds)
  assert (cfg.batch_size, cfg.micro_batch, cfg.accumulation) == want


# The TPU run (`run.run`).


@pytest.mark.usefixtures("experiments_cwd")
@pytest.mark.parametrize(
    "precision,tag", [("bf16", "_tpu"), ("fp32", "_tpu_fp32")]
)
def test_run_trains_the_handed_off_dataset(
    precision, tag, tpch_reference, monkeypatch, caplog, tmp_path
):
  calls = []

  def build_model(config, ds, **kwargs):
    calls.append(("build_model", config, ds))
    return "model"

  def train_and_evaluate(config, ds, model, **kwargs):
    calls.append(("train_and_evaluate", config, ds, model))
    return trainer.RunResult(
        metrics={"test": None, "training": {"train_seconds": 1.0}},
        trainer=types.SimpleNamespace(train_steps=7),
        val_predictions=np.zeros(0, np.float32),
        test_predictions=np.full(ds.indices("test").size, 0.5, np.float32),
    )

  def save_weights(model, path, *, updates):
    calls.append(("save_weights", model, path, updates))

  monkeypatch.setattr(trainer, "build_model", build_model)
  monkeypatch.setattr(
      runtime, "describe_frozen_weights", lambda model, mesh: _FROZEN_LINE
  )
  monkeypatch.setattr(trainer, "train_and_evaluate", train_and_evaluate)
  monkeypatch.setattr(trainer, "save_weights", save_weights)
  # The data paths are relative to experiments/, the outputs go to tmp_path.
  weights = str(tmp_path / "weights")
  monkeypatch.setattr(outputs, "weights_dir", lambda argsP, **kw: weights)
  args = copy.copy(tpch_reference.argsP)
  args.tpu_precision = precision
  args.log_file = str(
      tmp_path / "logs" / "postgres" / "Train_tpch_Test_tpch" / "x_seed42.log"
  )
  with caplog.at_level(logging.INFO, logger="cli_test"):
    run.run(
        args,
        tpch_reference.result,
        tpch_reference.tokenizer,
        logging.getLogger("cli_test"),
    )
  assert [call[0] for call in calls] == [
      "build_model",
      "train_and_evaluate",
      "save_weights",
  ]
  (_, config, ds), (_, *trained), (_, *saved) = calls
  assert trained == [config, ds, "model"]
  assert saved == ["model", os.path.join(weights, outputs.FINAL), 7]
  # `run.run` adds the degree of data parallelism (runtime_test.py): TPC-H's
  # micro-batches of 4 queries over the devices there are.
  assert config.data_parallel == runtime.data_parallel_degree(
      jax.local_device_count(), 4, 4, 16
  )
  assert config == dataclasses.replace(
      cli.config_from_args(args, ds), data_parallel=config.data_parallel
  )
  assert config.precision == precision
  assert (ds.system, ds.workload) == ("postgres", "tpch")
  assert [ds.indices(s).size for s in ("train", "val", "test")] == [
      1474,
      363,
      363,
  ]
  assert any("--quantification" in r.getMessage() for r in caplog.records)
  # The result files: tagged, one row per test query.
  results = tmp_path / "results" / "postgres" / "Train_tpch_Test_tpch"
  assert sorted(p.name for p in results.iterdir()) == [
      f"x{tag}_cdf_seed42.csv",
      f"x{tag}_cdf_seed42_perquery.csv",
  ]
  assert len(pd.read_csv(results / f"x{tag}_cdf_seed42_perquery.csv")) == 363


def test_run_raises_when_training_fails(tiny_ds, run_main_argv, monkeypatch):
  def train_and_evaluate(config, ds, model, **kwargs):
    raise RuntimeError("training failed")

  monkeypatch.setattr(
      handoff, "dataset_from_reference", lambda *args, **kwargs: tiny_ds
  )
  monkeypatch.setattr(
      trainer, "build_model", lambda config, ds, **kwargs: "model"
  )
  monkeypatch.setattr(
      runtime, "describe_frozen_weights", lambda model, mesh: _FROZEN_LINE
  )
  monkeypatch.setattr(trainer, "train_and_evaluate", train_and_evaluate)
  args = utilsTrain.parse_args(run_main_argv + _TPU)
  with pytest.raises(RuntimeError, match="training failed"):
    run.run(args, (), None, logging.getLogger("cli_test"))


# `train.py --backend tpu`, run as run_main.sh runs it.

# Runs experiments/train.py (argv[1]) with the arguments argv[4:], as `python
# train.py` from experiments/ would, with `sice_tpu.run.run` replaced: the
# replacement writes what it receives to the JSON file argv[2] and, if argv[3]
# is "raise", then raises RuntimeError. If argv[3] is "no_data", the data
# preparation (`utilsTrain.load_data`) raises RuntimeError. Building the GPU
# path's predictor and `torch.save` to a file raise too: should train.py run
# the GPU path (no TPU branch, or a broken one), it would otherwise overwrite
# the cell's weights in experiments/finetuned_models/ or train for hours.
# (Pickling a tensor calls `torch.save` on a buffer, which stays allowed.)
_TRAIN_PY_WRAPPER = """\
import json, os, runpy, sys

train_py, record, mode, *argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(train_py))
import torch
import utilsLLM
import utilsTrain
from sice_tpu import run


def gpu_path(*args, **kwargs):
  raise RuntimeError("train.py --backend tpu ran the GPU path")


def no_data(*args, **kwargs):
  raise RuntimeError("train.py read the data")


if mode == "no_data":
  utilsTrain.load_data = no_data


def save_to_buffers_only(obj, f, *args, **kwargs):
  if isinstance(f, (str, os.PathLike)):
    gpu_path()
  return torch_save(obj, f, *args, **kwargs)


utilsLLM.QueryPlanPredictor.__init__ = gpu_path
torch_save, torch.save = torch.save, save_to_buffers_only


def recording_run(argsP, load_data_result, tokenizer, main_logger):
  with open(record, "w") as f:
    json.dump({
        "log_file": argsP.log_file,
        "rows": [len(load_data_result[i]) for i in (10, 11, 12)],
        "tokenizer": tokenizer.name_or_path,
        "logger": main_logger.name,
    }, f)
  if mode == "raise":
    raise RuntimeError("TPU training failed")


run.run = recording_run
sys.argv = [train_py, *argv]
runpy.run_path(train_py, run_name="__main__")
"""


@pytest.fixture(scope="module")
def canon_cache_dir(tmp_path_factory):
  """A Canon feature cache shared by the `train.py` runs of this module."""
  return tmp_path_factory.mktemp("canon_cache")


def _outputs_under(root, argv: list[str]) -> list[str]:
  """`argv` with its log and result files moved under `root`."""
  argv = list(argv)
  for flag in ("--log_file", "--output_dir_qerror", "--output_dir_abs"):
    i = argv.index(flag) + 1
    argv[i] = os.path.join(root, argv[i])
  return argv


def _train_py(tmp_path, canon_cache_dir, argv, mode):
  """Runs train.py with `argv` and `run.run` replaced (`_TRAIN_PY_WRAPPER`).

  Args:
    tmp_path: Directory of the wrapper and the record.
    canon_cache_dir: The Canon feature cache.
    argv: train.py's arguments.
    mode: "record", "raise" or "no_data".

  Returns:
    The finished process and the record of what `run.run` received (None if
    it was not called).
  """
  wrapper = tmp_path / "train_py_wrapper.py"
  wrapper.write_text(_TRAIN_PY_WRAPPER)
  record = tmp_path / "run_arguments.json"
  env = dict(
      os.environ,
      JAX_PLATFORMS="cpu",
      SICE_CANON_CACHE_DIR=str(canon_cache_dir),
  )
  # BACKEND would set the default backend; HF_TOKEN makes train.py log in to
  # the Hugging Face Hub.
  for name in ("BACKEND", "HF_TOKEN"):
    env.pop(name, None)
  train_py = os.path.join(_EXPERIMENTS, "train.py")
  proc = subprocess.run(
      [sys.executable, str(wrapper), train_py, str(record), mode, *argv],
      cwd=_EXPERIMENTS,
      env=env,
      capture_output=True,
      text=True,
      timeout=1800,
  )
  return proc, (json.loads(record.read_text()) if record.exists() else None)


@pytest.mark.skipif(not _HAS_TPCH, reason=_NO_TPCH)
@pytest.mark.parametrize(
    "extra,tag", [([], "_tpu"), (["--tpu_precision", "fp32"], "_tpu_fp32")]
)
def test_tpu_log_file_is_tagged(
    extra, tag, tmp_path, canon_cache_dir, run_main_argv
):
  proc, recorded = _train_py(
      tmp_path,
      canon_cache_dir,
      _outputs_under(tmp_path, run_main_argv) + _TPU + extra,
      "record",
  )
  assert proc.returncode == 0, proc.stderr[-5000:]
  recorded_log_file = recorded["log_file"]
  stem = _TPU_LOG.replace("_tpu_", f"{tag}_")
  assert recorded_log_file.endswith(f"/{stem}.log")
  # train.py's loggers wrote the tagged log and its companion, nothing else.
  log_dir = tmp_path / "logs" / "postgres" / "Train_tpch_Test_tpch"
  assert sorted(p.name for p in log_dir.iterdir()) == [
      f"{stem}.log",
      f"{stem}_inference.log",
  ]
  # run.run received the prepared datasets, the stub's tokenizer and the
  # main logger.
  assert recorded["rows"] == [1474, 363, 363]
  assert recorded["tokenizer"] == "google/bert_uncased_L-2_H-256_A-4"
  assert recorded["logger"] == "main_logger"


@pytest.mark.skipif(not _HAS_TPCH, reason=_NO_TPCH)
def test_capped_run_logs_carry_the_step_tag(
    tmp_path, canon_cache_dir, run_main_argv
):
  # train.py's own tag starts the naming chain: its loggers write the log
  # files before any data is read, so a few-step run never writes into the
  # logs of a run of every epoch.
  proc, _ = _train_py(
      tmp_path,
      canon_cache_dir,
      _outputs_under(tmp_path, run_main_argv) + _TPU + ["--tpu_max_steps", "5"],
      "no_data",
  )
  assert "train.py read the data" in proc.stderr, proc.stderr[-3000:]
  stem = _TPU_LOG.replace("_tpu_", "_tpu_steps5_")
  log_dir = tmp_path / "logs" / "postgres" / "Train_tpch_Test_tpch"
  assert sorted(p.name for p in log_dir.iterdir()) == [
      f"{stem}.log",
      f"{stem}_inference.log",
  ]


@pytest.mark.skipif(not _HAS_TPCH, reason=_NO_TPCH)
def test_tpu_decoder_names_carry_mean_pool(
    tmp_path, tmp_path_factory, canon_cache_dir, run_main_argv, tiny_ds
):
  qwen = str(tiny_hf.make_checkpoint("qwen2", tmp_path_factory.mktemp("ckpt")))
  argv = _outputs_under(tmp_path, run_main_argv)
  argv[argv.index("--model_name") + 1] = qwen
  # train.py stops where data preparation starts.
  proc, _ = _train_py(tmp_path, canon_cache_dir, argv + _TPU, "no_data")
  assert "train.py read the data" in proc.stderr, proc.stderr[-3000:]
  stem = (
      "sice_full_google-bert_uncased_L-2_H-256_A-4_b4_cx2_meanPool_tpu_seed42"
  )
  log_dir = tmp_path / "logs" / "postgres" / "Train_tpch_Test_tpch"
  assert sorted(p.name for p in log_dir.iterdir()) == [
      f"{stem}.log",
      f"{stem}_inference.log",
  ]
  cfg = cli.config_from_args(
      utilsTrain.parse_args(run_main_argv + _TPU + ["--model_name", qwen]),
      tiny_ds,
  )
  assert cfg.output_dir.endswith("_cx2_meanPool_tpu_seed42")
  assert cfg.checkpoint_dir.endswith(
      "_unifPool_meanPool_randInit_e30_seed42_tpu/checkpoints"
  )


@pytest.mark.skipif(not _HAS_TPCH, reason=_NO_TPCH)
@pytest.mark.parametrize("backend,tag", [("torch", ""), ("tpu", "_tpu")])
def test_option_tokens_in_the_log_names(
    backend, tag, tmp_path, canon_cache_dir, run_main_argv
):
  # train.py itself names the files: its loggers write them before the
  # wrapper stops the run. Before the fix they were the plain run's,
  # `..._cx2_seed42.log`, and --backend tpu refused both options.
  argv = _outputs_under(tmp_path, run_main_argv) + [
      "--backend", backend, "--max_queries", "300", "--train_ratio", "0.5"
  ]  # fmt: skip
  proc, _ = _train_py(tmp_path, canon_cache_dir, argv, "no_data")
  stem = (
      "sice_full_google-bert_uncased_L-2_H-256_A-4_b4_cx2_tr0.5_mq300"
      f"{tag}_seed42"
  )
  log_dir = tmp_path / "logs" / "postgres" / "Train_tpch_Test_tpch"
  assert sorted(p.name for p in log_dir.iterdir()) == [
      f"{stem}.log",
      f"{stem}_inference.log",
  ], proc.stderr[-3000:]


@pytest.mark.skipif(not _HAS_TPCH, reason=_NO_TPCH)
def test_tpu_failure_exits_nonzero_without_results(
    tmp_path, canon_cache_dir, run_main_argv
):
  proc, recorded = _train_py(
      tmp_path,
      canon_cache_dir,
      _outputs_under(tmp_path, run_main_argv) + _TPU,
      "raise",
  )
  assert proc.returncode != 0
  # The failure is the replaced run.run's, raised through train.py.
  assert recorded is not None, proc.stderr[-5000:]
  assert "RuntimeError: TPU training failed" in proc.stderr
  assert not list(tmp_path.rglob("*_cdf_*.csv"))


def test_train_py_refuses_an_unsupported_backbone_before_reading_data(
    tmp_path, canon_cache_dir, run_main_argv
):
  # A local GPT-2 configuration, a model type no TPU family implements:
  # train.py reads it to name the log file (`families.family_of`), before
  # data preparation, which would raise "train.py read the data".
  gpt2 = tmp_path / "gpt2"
  gpt2.mkdir()
  (gpt2 / "config.json").write_text(json.dumps({"model_type": "gpt2"}))
  argv = _outputs_under(tmp_path, run_main_argv)
  argv[argv.index("--model_name") + 1] = str(gpt2)
  proc, recorded = _train_py(tmp_path, canon_cache_dir, argv + _TPU, "no_data")
  assert proc.returncode != 0
  assert (
      f"ValueError: --backend tpu does not support --model_name {gpt2}:"
  ) in proc.stderr, proc.stderr[-5000:]
  assert "train.py read the data" not in proc.stderr
  assert recorded is None


@pytest.mark.parametrize("backend", ["torch", "tpu"])
def test_card_refused_on_tpch_by_both_paths(
    backend, tmp_path, canon_cache_dir, run_main_argv
):
  # utilsTrain.prepare_paths exits for a card test workload other than syn,
  # job, job_full and stats, before data preparation.
  argv = _outputs_under(tmp_path, run_main_argv) + [
      "--backend", backend, "--card"
  ]  # fmt: skip
  proc, recorded = _train_py(tmp_path, canon_cache_dir, argv, "no_data")
  assert (proc.returncode, recorded) == (1, None), proc.stderr[-3000:]
  assert "Only syn/job/stats workloads are supported for card" in proc.stdout
  assert "train.py read the data" not in proc.stderr


# JAX is imported only under --backend tpu.

_JAX_MODULES = ("jax", "flax", "optax", "orbax", "tunix", "sice_tpu")
# The test of train.py's `--backend tpu` branches, as `ast.unparse` writes it.
_TPU_BRANCH = "argsP.backend == 'tpu'"


def _module_level_imports(statements, tests=()):
  """The imports that run when a module runs (outside functions and classes).

  Args:
    statements: The module's statements (`ast.Module.body`).
    tests: The tests of the enclosing `if` statements (internal).

  Yields:
    (imported module, the tests of the `if` statements it is in).
  """
  for node in statements:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
      continue
    if isinstance(node, ast.Import):
      for alias in node.names:
        yield alias.name, tests
    elif isinstance(node, ast.ImportFrom):
      yield "." * node.level + (node.module or ""), tests
    elif isinstance(node, ast.If):
      branch = tests + (ast.unparse(node.test),)
      yield from _module_level_imports(node.body, branch)
      yield from _module_level_imports(node.orelse, tests)
    else:  # try, with, for, while (and an except clause's body).
      for field in ("body", "handlers", "orelse", "finalbody"):
        yield from _module_level_imports(getattr(node, field, []), tests)


@pytest.mark.parametrize(
    "name",
    [
        "train.py",
        "utilsTrain.py",
        "utilsLLM.py",
        "sice_lib.py",
        "model_family.py",
    ],
)
def test_no_module_level_jax_imports(name):
  with open(os.path.join(_EXPERIMENTS, name), encoding="utf-8") as f:
    tree = ast.parse(f.read())
  tpu_imports = []
  for module, tests in _module_level_imports(tree.body):
    if module.split(".")[0] not in _JAX_MODULES:
      continue
    # Only train.py's --backend tpu branches import the TPU backend.
    assert name == "train.py", (name, module)
    assert module.split(".")[0] == "sice_tpu", module
    assert _TPU_BRANCH in tests, (module, tests)
    tpu_imports.append(module)
  # The scan sees the branches' imports.
  assert bool(tpu_imports) == (name == "train.py")
