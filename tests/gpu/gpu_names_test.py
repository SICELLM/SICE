# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The `meanPool` and option name tokens on the GPU path.

A causal decoder (`model_family.is_causal_decoder`) windows its plans by the
window rule, padded on the right, on every path, and the unified fused readout
reads each of its windows as the mean of the window's real tokens, not at
position 0 (`gpu_decoder_test.py`). So its runs never take the names of a
decoder run made under the old windows, padding or position-0 readout:
`utilsTrain.set_llm_mean_pool` marks such a run (`argsP.llm_mean_pool`) and
puts `_meanPool` (`model_family.MEAN_POOL_TAG`) in its log and result names;
`train.py`'s weight, checkpoint, auto-skip and auto-resume names, and the joint
weights that `--algo llm_price` loads (`utilsLLM._load_price_embedder`), end
their architecture suffix with `meanPool`; the names without one
(`--algo llm_finetune`'s checkpoints and weights, the weights that
`--llm_pretrained` loads from them, and the MLP of `--algo llm` and
`llm_price`) carry `_meanPool` (`train._mean_pool_suffix`);
`utilsLLM.embedding_cache_paths` tags the embedding caches; and plan
selection's saved models record the readout and refuse to load into a model of
the other. Encoder names stay as they were (the literals below), and the TPU
path names the same decoder run with only its backend tag added.

A run with a `--train_ratio` in (0, 1), a positive `--max_queries` or an
`--init_llm_from` that names a file may train on other data, or from other
weights, than the plain run of its cell, so the two never share a name:
`utilsTrain.set_run_option_names` puts the options' tokens
(`utilsTrain.run_option_suffix`) after `_meanPool` in its log and result
names, and `argsP.run_option_suffix` follows the seed part of `train.py`'s
weight and checkpoint names, or ends a name without one. Plain runs keep their
names, `run_main.sh`'s `--train_ratio 1.0` included.

The decoders are the tiny checkpoints of conftest's `tiny_dir`; BERT-2's
configuration comes from the Hugging Face cache, as in the TPU path's tests.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import types
from typing import Any

import pytest

import gpu_path
from plan_selection.models import sice as plan_selection_sice
from sice_tpu import outputs
import tiny_hf
import utilsLLM
import utilsTrain

# PEFT's notice that the GPU path's GPT-2 loader (`_load_gpt2_model`, left as
# it was) leaves LoRA's `fan_in_fan_out` False for GPT-2's Conv1D
# projections, which PEFT then sets to True itself.
pytestmark = pytest.mark.filterwarnings(
    "ignore:fan_in_fan_out is set to False but the target module is `Conv1D`"
    ":UserWarning"
)

_TRAIN_PY = os.path.join(os.path.dirname(utilsTrain.__file__), "train.py")
# train.py's functions that its file names call.
_NAME_FUNCTIONS = (
    "_price_path_suffix",
    "_context_suffix_parts",
    "_arch_path_suffix",
    "_mean_pool_suffix",
)
# The tests of train.py's branches that build the names without an
# architecture suffix (`_train_py_name`): `--algo llm_finetune`'s checkpoint
# and saved weights, its `--skip_train_load_finetuned_weights` load, the
# `--llm_pretrained` loads of its weights by `--algo llm_price` and `llm`, and
# the MLP that `--algo llm` and `llm_price` save.
_FINETUNE = "argsP.algo == 'llm_finetune'"
_SKIP_LOAD = (
    "getattr(argsP, 'skip_train_load_finetuned_weights', False)"
    " and argsP.algo == 'llm_finetune'"
)
_LLM_PRICE_LOAD = "argsP.algo == 'llm_price' and argsP.llm_pretrained"
_LLM_LOAD = "argsP.algo == 'llm' and argsP.llm_pretrained"
_INFERENCE_MLP = (
    "argsP.algo in ('llm', 'llm_price') and isinstance(trained_model, nn.Module)"
)
_BERT2 = "google/bert_uncased_L-2_H-256_A-4"  # An encoder.
# How BERT-2's embedding-cache names start under `run_main.sh`'s flags; the
# plan file whose caches the tests name, and its part of the names; and how a
# combined cache's name ends (Canon flags, cross-attention depth, randInit).
_E = (
    "embeddings/postgres/embeddings_google-bert_uncased_L-2_H-256_A-4"
    "_bucketize-None_quant-4-bit_pretrained-None_pretrainedTask-None"
)
_DAT = "../queryPlans/tpch/postgres/long_raw_postgres_tpch.csv"
_T = "_..-queryPlans-tpch-postgres-long_raw_postgres_tpch"
_COMBINED = "_combined-canon-or_cx2-randInit.csv"
# BERT-2's log under `run_main.sh`'s flags (`_args`), and the part of the
# joint finetune's names before their epoch and seed parts.
_PLAIN = (
    "logs/postgres/Train_tpch_Test_tpch/"
    "sice_full_google-bert_uncased_L-2_H-256_A-4_b4_cx2_seed42.log"
)
_P = (
    "tpch_time_lora_google-bert_uncased_L-2_H-256_A-4_b4_canon_canonOr"
    "_llm_price_crossAttn_unifPool_randInit"
)
# The joint finetune's names (`gpu_path.train_py_prefix`): its saved weights,
# checkpoints, auto-skip and `--skip_train_load_finetuned_weights` load.
_NAMES = ("prefix", "_ckpt_prefix", "_pfx_as", "_prefix")
# The arguments `experiments/experiment_scripts/run_main.sh postgres tpch`
# passes to `train.py` for seed 42 (`tests/sice_tpu/conftest.py`'s
# `_TPCH_ARGV`), but the model, the algorithm and the output paths (`_args`).
_RUN_MAIN_TPCH_ARGV = (
    "--dat_paths_train", "../queryPlans/tpch/postgres/",
    "--dat_path_test", "../queryPlans/tpch/postgres/",
    "--db", "postgres", "--workloads_train", "tpch", "--workload_test", "tpch",
    "--llm_mode", "lora",
    "--learning_rate", "0.0001", "--batch_size", "4", "--hid_units", "2048",
    "--train_ratio", "1.0", "--num_epoch", "30", "--seed", "42",
    "--quantification", "4-bit",
    "--canon", "--canon_or", "--price_random_init",
    "--n_cross_layers", "2", "--cross_attn_direction", "one",
    "--unified_window_pool",
    "--checkpoint_interval", "5",
    "--grad_accum_steps", "6",
)  # fmt: skip


def _args(
    model_name: str,
    *extra: str,
    stem: str = "sice_full_google-bert_uncased_L-2_H-256_A-4_b4_cx2",
    algo: str = "llm_price_finetune",
) -> argparse.Namespace:
  """`train.py`'s arguments of `run_main.sh postgres tpch`, seed 42.

  Args:
    model_name: `--model_name`.
    *extra: More `train.py` arguments, which override the ones above.
    stem: The log and result names' stem, before `_seed42`.
    algo: `--algo`.

  Returns:
    The parsed arguments, with `run_main.sh`'s log and result paths of
    `stem`.
  """
  name = f"Train_tpch_Test_tpch/{stem}_seed42"
  return utilsTrain.parse_args([
      *_RUN_MAIN_TPCH_ARGV,
      "--model_name", model_name,
      "--algo", algo,
      "--log_file", f"logs/postgres/{name}.log",
      "--output_dir_qerror", f"results/postgres/{name}.csv",
      "--output_dir_abs", f"results/postgres/{name}_abs.txt",
      *extra,
  ])  # fmt: skip


def _prefixes(args: argparse.Namespace) -> list[str]:
  """train.py's names of the joint finetune's files for `args` (`_NAMES`)."""
  return [gpu_path.train_py_prefix(args, name) for name in _NAMES]


def _mirror(args: argparse.Namespace) -> str:
  """`_arch_path_suffix_local(args)`, `train._arch_path_suffix`'s mirror.

  It is nested in `utilsLLM._load_price_embedder`, which names the joint
  weights that `--algo llm_price` loads, so it is compiled from `utilsLLM.py`'s
  syntax tree, with nothing else in its namespace.
  """
  path = utilsLLM.__file__
  with open(path, encoding="utf-8") as f:
    tree = ast.parse(f.read(), filename=path)
  (function,) = [
      node
      for node in ast.walk(tree)
      if isinstance(node, ast.FunctionDef)
      and node.name == "_arch_path_suffix_local"
  ]
  namespace: dict[str, Any] = {}
  module = ast.Module(body=[function], type_ignores=[])
  exec(compile(module, path, "exec"), namespace)  # pylint: disable=exec-used
  return namespace["_arch_path_suffix_local"](args)


def _name_the_run(args: argparse.Namespace) -> None:
  """Runs the statements of `train.py` that name a run, on `args`.

  `train.py` trains when it is imported, so its statements after
  `argsP = utilsTrain.parse_args()` and before the `_GSUB` assignment, which
  give the run its log and result names before anything is written, are
  compiled from its syntax tree.
  """
  with open(_TRAIN_PY, encoding="utf-8") as f:
    tree = ast.parse(f.read(), filename=_TRAIN_PY)
  heads = [ast.unparse(s).partition("\n")[0] for s in tree.body]
  first = heads.index("argsP = utilsTrain.parse_args()") + 1
  (last,) = [i for i, h in enumerate(heads) if h.startswith("_GSUB = ")]
  module = ast.Module(body=tree.body[first:last], type_ignores=[])
  namespace = {"argsP": args, "os": os, "utilsTrain": utilsTrain}
  exec(compile(module, _TRAIN_PY, "exec"), namespace)  # pylint: disable=exec-used


def _train_py_name(args: argparse.Namespace, branch: str, name: str) -> str:
  """The value that train.py's branch `if <branch>:` gives `name`, for `args`.

  `train.py` trains when it is imported, so the assignment of `name` in that
  branch, with the statements before it in the branch that assign the names
  it reads (and so on, backwards), is compiled from its syntax tree with
  train.py's `_NAME_FUNCTIONS`. It runs with `argsP = args` and `_GSUB = ""`;
  the branch's loads, saves and prints are left out.

  Args:
    args: Parsed `train.py` arguments.
    branch: The branch's test, as `ast.unparse` writes it.
    name: The variable that holds the name.

  Returns:
    The name.
  """
  with open(_TRAIN_PY, encoding="utf-8") as f:
    tree = ast.parse(f.read(), filename=_TRAIN_PY)

  def variables(node: ast.AST, context: type[ast.expr_context]) -> set[str]:
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, context)
    }

  (body,) = [
      node.body
      for node in ast.walk(tree)
      if isinstance(node, ast.If)
      and ast.unparse(node.test) == branch
      and any(name in variables(s, ast.Store) for s in node.body)
  ]
  end = next(i for i, s in enumerate(body) if name in variables(s, ast.Store))
  statements, needed = [body[end]], variables(body[end], ast.Load)
  for statement in reversed(body[:end]):
    if variables(statement, ast.Store) & needed:
      statements.insert(0, statement)
      needed |= variables(statement, ast.Load)
  functions = [
      node
      for node in tree.body
      if isinstance(node, ast.FunctionDef) and node.name in _NAME_FUNCTIONS
  ]
  namespace = {"argsP": args, "_GSUB": ""}
  module = ast.Module(body=functions + statements, type_ignores=[])
  exec(compile(module, _TRAIN_PY, "exec"), namespace)  # pylint: disable=exec-used
  return namespace[name]


def test_encoder_names_unchanged():
  args = _args(_BERT2)
  assert utilsTrain.set_llm_mean_pool(args) is False
  assert args.log_file == (
      "logs/postgres/Train_tpch_Test_tpch/"
      "sice_full_google-bert_uncased_L-2_H-256_A-4_b4_cx2_seed42.log"
  )
  assert utilsTrain.derive_result_paths(args.log_file)[0] == (
      "results/postgres/Train_tpch_Test_tpch/"
      "sice_full_google-bert_uncased_L-2_H-256_A-4_b4_cx2_cdf_seed42.csv"
  )
  assert gpu_path.train_py_weight_prefix(args) == (
      "tpch_time_lora_google-bert_uncased_L-2_H-256_A-4_b4_canon_canonOr"
      "_llm_price_crossAttn_unifPool_randInit_e30_seed42"
  )
  assert _mirror(args) == "_crossAttn_unifPool"
  assert utilsLLM.embedding_cache_paths(
      _args(_BERT2, algo="llm_price"), _DAT
  ) == (
      f"{_E}_algo-llm_price{_T}.csv",
      f"{_E}_algo-llm_price{_T}{_COMBINED}",
  )
  assert utilsLLM.embedding_cache_paths(_args(_BERT2, algo="llm"), _DAT) == (
      f"{_E}{_T}.csv",
      None,
  )


def test_gpu_decoder_names_carry_mean_pool(tiny_dir):
  args = _args(tiny_dir("qwen2"), stem="sice_full_M_b4_cx2")
  assert utilsTrain.set_llm_mean_pool(args) is True
  assert args.log_file == (
      "logs/postgres/Train_tpch_Test_tpch/"
      "sice_full_M_b4_cx2_meanPool_seed42.log"
  )
  assert args.output_dir_qerror == (
      "results/postgres/Train_tpch_Test_tpch/"
      "sice_full_M_b4_cx2_meanPool_seed42.csv"
  )
  assert utilsTrain.derive_result_paths(args.log_file)[0].endswith(
      "/sice_full_M_b4_cx2_meanPool_cdf_seed42.csv"
  )
  assert gpu_path.train_py_weight_prefix(args).endswith(
      "_llm_price_crossAttn_unifPool_meanPool_randInit_e30_seed42"
  )
  assert _mirror(args) == "_crossAttn_unifPool_meanPool"
  llm_price = _args(tiny_dir("qwen2"), algo="llm_price")
  utilsTrain.set_llm_mean_pool(llm_price)
  cache, combined = utilsLLM.embedding_cache_paths(llm_price, _DAT)
  assert cache.endswith(f"_algo-llm_price_meanPool{_T}.csv")
  assert combined == cache[: -len(".csv")] + _COMBINED


@pytest.mark.parametrize("decoder", [False, True], ids=["encoder", "decoder"])
def test_names_without_an_arch_suffix(decoder, tiny_dir):
  # An encoder's names stay as they were. A decoder's carry the token, and the
  # --llm_pretrained loads still find the weights its llm_finetune saved.
  model = tiny_dir("qwen2") if decoder else _BERT2
  m, tag = model.replace("/", "-"), "_meanPool" if decoder else ""
  finetune, llm, llm_price = (
      _args(model, algo=algo) for algo in ("llm_finetune", "llm", "llm_price")
  )
  for args in (finetune, llm, llm_price):  # Named as train.py names them.
    assert utilsTrain.set_llm_mean_pool(args) is decoder
    assert utilsTrain.set_run_option_names(args) == ""
  saved = f"tpch_time_lora_{m}_b4{tag}"
  assert _train_py_name(finetune, _FINETUNE, "_ckpt_prefix") == saved
  assert _train_py_name(finetune, _FINETUNE, "_ft_prefix") == saved
  assert _train_py_name(finetune, _SKIP_LOAD, "_prefix") == saved
  llm.embed_size = 256  # train.py sets it from the embeddings.
  assert _train_py_name(llm, _INFERENCE_MLP, "mlp_name") == (
      f"tpch_test-tpch_time_llm_pretrained-None_canon_canonOr_{m}_emb256_h2048"
      f"{tag}_seed42_mlp.pt"
  )
  for args, branch in ((llm, _LLM_LOAD), (llm_price, _LLM_PRICE_LOAD)):
    args.llm_pretrained, args.llm_pretrained_task = "lora", "time"
    args.ft_batch_size = 4  # The run that saved `saved`.
    assert _train_py_name(args, branch, "llm_path") == (
        f"finetuned_models/postgres/{saved}_llm.pt"
    )


@pytest.mark.parametrize("t", tiny_hf.MODEL_TYPES)
def test_name_token_agrees_with_readout(t, tiny_dir):
  args, llm = _args(tiny_dir(t)), gpu_path.predictor(tiny_dir(t))
  assert (
      utilsTrain.set_llm_mean_pool(args)
      == llm.is_causal_decoder
      == gpu_path.joint_model(llm, seed=0).llm_mean_pool
  )
  assert llm.is_causal_decoder == (
      t in ("qwen2", "llama", "gpt_neo", "gpt_neox", "opt", "gpt2")
  )


def test_gpu_and_tpu_decoder_names_differ_by_backend_tag_only(tiny_dir):
  log = "logs/postgres/Train_tpch_Test_tpch/sice_full_M_b4_cx2_seed42.log"
  args = _args(tiny_dir("qwen2"), stem="sice_full_M_b4_cx2")
  utilsTrain.set_llm_mean_pool(args)
  assert args.log_file == log.replace("_seed42", "_meanPool_seed42")
  assert outputs.tagged_log_file(log, "bf16", mean_pool=True) == log.replace(
      "_seed42", "_meanPool_tpu_seed42"
  )
  assert outputs.weights_dir(args, mean_pool=True) == os.path.join(
      "finetuned_models",
      "postgres",
      "tpu",
      gpu_path.train_py_weight_prefix(args) + "_tpu",
  )


@pytest.mark.parametrize(
    ("backend", "tag"), [("torch", "_meanPool"), ("tpu", "_meanPool_tpu")]
)
def test_train_py_tags_a_decoder_run_once(backend, tag, tiny_dir):
  # The GPU path tags the run itself; the TPU path's tag already holds it.
  args = _args(tiny_dir("qwen2"), stem="sice_full_M_b4_cx2")
  args.backend = backend
  _name_the_run(args)
  assert args.log_file == (
      f"logs/postgres/Train_tpch_Test_tpch/sice_full_M_b4_cx2{tag}_seed42.log"
  )


def test_runs_without_an_llm_keep_their_names(tiny_dir):
  # train.py's default --model_name is a decoder, so a baseline's is too.
  args = _args(tiny_dir("qwen2"), stem="qf_M", algo="qf")
  names = (args.log_file, args.output_dir_qerror, args.output_dir_abs)
  assert utilsTrain.set_llm_mean_pool(args) is False
  assert (args.log_file, args.output_dir_qerror, args.output_dir_abs) == names


def test_plan_selection_refuses_a_model_of_the_other_readout(tmp_path):
  # A manifest saved before decoders read the mean has no llm_mean_pool.
  (tmp_path / "latest").mkdir()
  (tmp_path / "latest" / "manifest.json").write_text(
      json.dumps({"mini": 1.0, "maxi": 2.0, "maxima": {"a": 1}})
  )
  me = types.SimpleNamespace(
      work_dir=str(tmp_path),
      mini=1.0,
      maxi=2.0,
      maxima={"a": 1},
      loss_cfg={"loss": "mse"},
      model=types.SimpleNamespace(llm_mean_pool=True),
  )
  with pytest.raises(ValueError, match="llm_mean_pool"):
    plan_selection_sice.SiceModel.load(me, "latest")


# The option tokens: `--train_ratio` in (0, 1), a positive `--max_queries` and
# an `--init_llm_from` that names a file.


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--train_ratio", "1.0"],
        ["--train_ratio", "-1"],
        ["--train_ratio", "0"],
        ["--max_queries", "-1"],
        ["--max_queries", "0"],
        ["--init_llm_from", "missing.pt"],
    ],
)
def test_plain_runs_keep_their_names(extra):
  # run_main.sh passes --train_ratio 1.0.
  args = _args(_BERT2, *extra)
  assert utilsTrain.set_run_option_names(args) == ""
  assert args.log_file == _PLAIN
  assert _prefixes(args) == [
      f"{_P}_e30_seed42",
      f"{_P}_seed42",
      f"{_P}_e30_seed42",
      f"{_P}_e30_seed42",
  ]


def test_option_tokens_in_every_name(tmp_path):
  pt = tmp_path / "llm.pt"
  pt.write_bytes(b"sice")
  opts = f"_tr0.5_mq300_init{hashlib.sha256(b'sice').hexdigest()[:8]}"
  # The tokens' order is fixed, whatever the order of the flags.
  args = _args(
      _BERT2,
      "--max_queries", "300",
      "--init_llm_from", str(pt),
      "--train_ratio", "0.5",
  )  # fmt: skip
  assert utilsTrain.set_run_option_names(args) == opts
  assert args.log_file == _PLAIN.replace("_seed42", opts + "_seed42")
  assert args.output_dir_qerror.endswith(f"_cx2{opts}_seed42.csv")
  assert utilsTrain.derive_result_paths(args.log_file)[0].endswith(
      f"_cx2{opts}_cdf_seed42.csv"
  )
  assert _prefixes(args) == [
      f"{_P}_e30_seed42{opts}",
      f"{_P}_seed42{opts}",
      f"{_P}_e30_seed42{opts}",
      f"{_P}_e30_seed42{opts}",
  ]
  # Tagging twice changes nothing.
  assert utilsTrain.option_log_file(args.log_file, opts) == args.log_file
  # The same path with other bytes: other names.
  pt.write_bytes(b"another state dict")
  digest = hashlib.sha256(b"another state dict").hexdigest()[:8]
  assert utilsTrain.run_option_suffix(args) == f"_tr0.5_mq300_init{digest}"


def test_decoder_option_tokens_follow_mean_pool(tiny_dir):
  args = _args(
      tiny_dir("qwen2"), "--max_queries", "300", stem="sice_full_M_b4_cx2"
  )
  utilsTrain.set_llm_mean_pool(args)
  utilsTrain.set_run_option_names(args)
  assert args.log_file == (
      "logs/postgres/Train_tpch_Test_tpch/"
      "sice_full_M_b4_cx2_meanPool_mq300_seed42.log"
  )
  assert gpu_path.train_py_weight_prefix(args).endswith(
      "_unifPool_meanPool_randInit_e30_seed42_mq300"
  )
  # The same run, given the stem of the files it wrote: named once, by
  # train.py's own statements.
  again = _args(
      tiny_dir("qwen2"),
      "--max_queries", "300",
      stem="sice_full_M_b4_cx2_meanPool_mq300",
  )  # fmt: skip
  again.backend = "torch"
  _name_the_run(again)
  assert (again.log_file, again.output_dir_qerror) == (
      args.log_file,
      args.output_dir_qerror,
  )


def test_mlp_weights_carry_the_options():
  # --algo llm and llm_price train their MLP on the run's own data, so a
  # subsampled or truncated run never overwrites the plain run's MLP.
  args = _args(_BERT2, "--max_queries", "300", algo="llm")
  utilsTrain.set_run_option_names(args)
  args.embed_size = 256  # train.py sets it from the embeddings.
  m = _BERT2.replace("/", "-")
  assert _train_py_name(args, _INFERENCE_MLP, "mlp_name") == (
      f"tpch_test-tpch_time_llm_pretrained-None_canon_canonOr_{m}_emb256_h2048"
      "_seed42_mq300_mlp.pt"
  )


def test_every_training_prefix_ends_with_the_options():
  # llm_finetune's and price_finetune's names too.
  with open(_TRAIN_PY, encoding="utf-8") as f:
    tree = ast.parse(f.read(), filename=_TRAIN_PY)
  targets = (
      "_ckpt_prefix", "_pfx_as", "_prefix", "prefix", "_ft_prefix", "price_out"
  )
  sites = [
      ast.unparse(node.value)
      for node in ast.walk(tree)
      if isinstance(node, ast.Assign)
      and ast.unparse(node.targets[0]) in targets
      and "canonical_wl_prefix" in ast.unparse(node.value)
  ]
  assert len(sites) == 9
  assert all("argsP.run_option_suffix" in site for site in sites)
