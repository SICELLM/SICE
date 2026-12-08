# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The GPU path's model for tests, built by its own code, on CPU in float32.

* `cpu_fp32()` runs the GPU path's code on CPU with its backbones in float32:
  `QueryPlanPredictor` would load a backbone onto a GPU and run it under
  float16 autocast there (`utilsLLM._process_batch_optimized`), and without
  quantisation its loaders ask for float16 (DeBERTa's excepted). It also
  silences two notices of torch that tests cannot act on.
* `predictor(checkpoint)` is the `QueryPlanPredictor` that `train.py` builds
  for `run_main.sh`'s configuration, unquantised; its `mode` and
  `quantification` keywords give other `--llm_mode` and `--quantification`.
  `perturb(predictor.model, seed=...)` draws its adapters' B and moves its
  input embeddings, as a trained run's `_llm.pt` differs from the checkpoint.
* `joint_model(predictor, seed=...)` is the model of the `llm_price_finetune`
  branch of `train.py`, built by the branch's own code compiled from
  `train.py`'s syntax tree (importing `train.py` trains), with non-trivial
  weights, in evaluation mode. `tiny_args` gives it `run_main.sh`'s model
  options and Canon inputs of one clause with one token of each kind.
* `optimizer_parts(model, args)` is the learning rate of each part of the
  joint model at a few epochs, from `trainer.train`'s own optimizer and
  scheduler code, compiled from `evaluation/trainer.py`'s syntax tree, or
  from another copy of that code (`setup`, such as the plan-selection
  harness's).
* `collate` and `canon_items` make its input from plan texts, with all-zero
  Canon features; `head_input`, `llm_half` and `predictions` run it on one
  batch. `SHORT_PLANS` are plans of one window and `LONG_PLANS` plans of
  several windows, for every family.
* `plan_copy` writes the first rows of plan files into a directory of their
  own, and `prepared_data` runs `train.py`'s data preparation on them: its
  datasets, with their Canon features.
* `train_py_prefix(argsP, name)` is a name that `train.py` gives the joint
  finetune's files for `argsP`, computed by its own code: the prefix of its
  saved weights, checkpoints, auto-skip or `--skip_train_load_finetuned_weights`
  load. `train_py_weight_prefix(argsP)` is the first.

It imports no JAX module (`gpu_encoder_golden_test.py` checks its source),
though `peft`, which `utilsLLM` imports, and `transformers.GPT2Model` import
JAX themselves where flax is installed.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import copy
import functools
import json
import logging
import os
import shutil
import types
from typing import Any
from unittest import mock
import warnings

import numpy as np
import pandas as pd
import torch
import transformers

import model_family
import trainer
import utilsLLM
import utilsTrain

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
# Where `run_main.sh` runs `train.py`.
_EXPERIMENTS = os.path.join(_ROOT, "experiments")
_TRAIN_PY = os.path.join(_EXPERIMENTS, "train.py")
# train.py's functions that the joint finetune's names call (`train_py_prefix`).
_PREFIX_FUNCTIONS = (
    "_price_path_suffix",
    "_context_suffix_parts",
    "_arch_path_suffix",
)
# `joint_model` adds N(0, 0.02²) noise to the constant trainable tensors, from
# a generator seeded with _NOISE_SEED plus its seed.
_NOISE_STD = 0.02
_NOISE_SEED = 1234
# A clause of one join column, fanout, table and filter column, the Canon
# dimensions `tiny_args` sets: 40 + 42 + 4 + 75 features and 1 + 4 mask
# entries.
_CANON_FEATURES = 161
_CANON_MASK = 5
_DEFAULT_LABEL = 0.5
# Notices of torch on the GPU path's code that `cpu_fp32` silences: CUDA
# autocast, which the backbone's forward asks for, turns itself off without
# CUDA; the evaluation fast path of `nn.TransformerEncoder` (Canon's) uses
# nested tensors, a prototype API (once per process).
_TORCH_NOTICES = (
    "User provided device_type of 'cuda', but CUDA is not available",
    "The PyTorch API of nested tensors is in prototype stage",
)
# The model options of `run_main.sh`'s train.py call (run_main.sh:66-72).
_RUN_MAIN_MODEL_FLAGS = (
    "--algo", "llm_price_finetune", "--llm_mode", "lora",
    "--canon", "--canon_or", "--price_random_init",
    "--n_cross_layers", "2", "--cross_attn_direction", "one",
    "--unified_window_pool",
)  # fmt: skip
# Data options the parser requires; nothing reads data.
_PLACEHOLDER_DATA_FLAGS = (
    "--dat_paths_train", "../queryPlans/tpch/postgres/",
    "--dat_path_test", "../queryPlans/tpch/postgres/",
    "--db", "postgres", "--workloads_train", "tpch", "--workload_test", "tpch",
)  # fmt: skip

# Two plans of one window for every family, 85 and 88 characters, that start
# with the same character.
SHORT_PLANS = (
    json.dumps({
        "Node Type": "Seq Scan",
        "Relation Name": "lineitem",
        "Filter": "(l_quantity < 24)",
    }),
    json.dumps({
        "Node Type": "Sort",
        "Sort Key": ["o_orderdate"],
        "Plans": [{"Node Type": "Seq Scan"}],
    }),
)


def _append_plan(children: int) -> str:
  """An Append plan over `children` sequential scans."""
  scans = [
      {
          "Node Type": "Seq Scan",
          "Relation Name": f"t{i}",
          "Filter": f"(c{i} > {7 * i})",
          "Startup Cost": 1.5 * i,
          "Total Cost": 3.25 * i,
      }
      for i in range(children)
  ]
  return json.dumps({"Node Type": "Append", "Plans": scans})


# Two plans of several windows, 2,830 and 3,541 characters: 4 and 5 windows at
# L 1024, 7 and 9 at L 512, 28 and 35 at L 128.
LONG_PLANS = (_append_plan(24), _append_plan(30))


def _float32_loading(model_class: Any) -> types.SimpleNamespace:
  """Stands in for a model class whose `from_pretrained` loads in float32."""
  from_pretrained = model_class.from_pretrained

  def float32_from_pretrained(*args: Any, **kwargs: Any) -> Any:
    return from_pretrained(*args, **{**kwargs, "torch_dtype": torch.float32})

  return types.SimpleNamespace(from_pretrained=float32_from_pretrained)


@contextlib.contextmanager
def cpu_fp32() -> Iterator[None]:
  """Runs the GPU path's code on CPU, with its backbones loaded in float32.

  `torch.cuda.is_available` returns False, so `QueryPlanPredictor` loads its
  backbone onto the CPU and the autocast of its forward is off. The backbone
  classes it loads with, `utilsLLM.AutoModel` and
  `utilsLLM.AutoModelForCausalLM` and `transformers.GPT2Model` (which
  `_load_gpt2_model` imports when it runs), load in float32. Torch's notices
  that autocast is off and that nested tensors are a prototype API are
  silenced (`_TORCH_NOTICES`).

  Yields:
    Nothing, until the context ends.
  """
  with contextlib.ExitStack() as stack:
    stack.enter_context(
        mock.patch.object(torch.cuda, "is_available", lambda: False)
    )
    for module, name in (
        (utilsLLM, "AutoModel"),
        (utilsLLM, "AutoModelForCausalLM"),
        (transformers, "GPT2Model"),
    ):
      stand_in = _float32_loading(getattr(module, name))
      stack.enter_context(mock.patch.object(module, name, stand_in))
    stack.enter_context(warnings.catch_warnings())
    for notice in _TORCH_NOTICES:
      warnings.filterwarnings("ignore", notice, UserWarning)
    yield


def predictor(
    checkpoint: str, *, mode: str = "lora", quantification: str = "None"
) -> utilsLLM.QueryPlanPredictor:
  """The `QueryPlanPredictor` of `train.py`, on CPU in float32.

  The call of `train.py` for `run_main.sh`'s configuration by default, but
  with `--quantification None` (`run_main.sh` passes `4-bit`). LoRA's initial
  weights are drawn with the torch seed 0, without touching the caller's
  random state. `utilsLLM.QueryPlanPredictor` is looked up at each call.

  Args:
    checkpoint: The model name or checkpoint directory.
    mode: `--llm_mode`: "inference", "lora" or "last".
    quantification: `--quantification`: "None", "4-bit" or "8-bit".

  Returns:
    The predictor, its backbone wrapped by PEFT's LoRA.
  """
  with cpu_fp32(), torch.random.fork_rng(devices=[]):
    torch.manual_seed(0)
    return utilsLLM.QueryPlanPredictor(
        checkpoint,
        mode,
        use_sliding_window=True,
        window_stride_ratio=model_family.WINDOW_STRIDE_RATIO,
        quantification=quantification,
    )


def perturb(
    model: torch.nn.Module, *, seed: int, embeddings: bool = True
) -> None:
  """Makes a GPU predictor's PEFT model differ from its checkpoint, in place.

  From `torch.Generator().manual_seed(seed)`, under `torch.no_grad()`: every
  `lora_B` parameter is drawn N(0, 0.1²), in `named_parameters()` order, so
  that the adapters change the outputs; then, with `embeddings`, the input
  embeddings (`model.get_input_embeddings().weight`) get 0.05 N(0, 1) added,
  so that a frozen weight differs from the checkpoint's too.

  Args:
    model: The predictor's PEFT model (`predictor(...).model`).
    seed: Seeds the draws.
    embeddings: Whether to perturb the input embeddings too.
  """
  generator = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for name, param in model.named_parameters():
      if ".lora_B." in name:
        param.copy_(0.1 * torch.randn(param.shape, generator=generator))
    if embeddings:
      weight = model.get_input_embeddings().weight
      noise = torch.randn(weight.shape, generator=generator, dtype=weight.dtype)
      weight.add_(0.05 * noise)


def tiny_args(
    predictor: utilsLLM.QueryPlanPredictor,
    *extra: str,
) -> argparse.Namespace:
  """`train.py`'s arguments for `joint_model(predictor, ...)`.

  `run_main.sh`'s model options and `--hid_units 2048`, unquantised, with
  placeholder postgres/tpch data options and the predictor's model name, then
  `extra`. Data preparation would set the Canon dimensions and the LLM's
  width: here every kind of Canon token has one (`canon_items`' inputs), and
  the width is `predictor.hidden_dim`.

  Args:
    predictor: The predictor (`predictor`).
    *extra: More `train.py` arguments, which override the ones above.

  Returns:
    The parsed arguments.
  """
  args = utilsTrain.parse_args([
      *_RUN_MAIN_MODEL_FLAGS,
      "--hid_units", "2048",
      "--quantification", "None",
      "--batch_size", "4",
      "--seed", "42",
      "--log_file", "/dev/null",
      *_PLACEHOLDER_DATA_FLAGS,
      "--model_name", predictor.model_name,
      *extra,
  ])  # fmt: skip
  args.price_max_n_join_col = 1
  args.price_max_n_fanout = 1
  args.price_max_n_table = 1
  args.price_max_n_filter_col = 1
  args.embed_size = predictor.hidden_dim
  return args


@functools.cache
def _train_py() -> tuple[
    Callable[..., Any], Callable[[argparse.Namespace, Any], torch.nn.Module]
]:
  """The collate function and the model construction of `train.py`.

  `train.py` trains when it is imported, so they are compiled from its syntax
  tree: the functions `_batch_llm_inputs` and `llm_price_or_collate`, and the
  body of the `llm_price_finetune` branch of its model if/elif chain.

  Returns:
    `(llm_price_or_collate, build)`. `build(argsP, LLM)` runs the branch, on
    CPU, and returns the `model_comb` it builds.
  """
  with open(_TRAIN_PY, encoding="utf-8") as f:
    tree = ast.parse(f.read(), filename=_TRAIN_PY)
  names = ("_batch_llm_inputs", "llm_price_or_collate")
  functions = [
      n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names
  ]
  assert len(functions) == len(names), f"{names} not found in {_TRAIN_PY}"
  namespace: dict[str, Any] = {"torch": torch, "device": "cpu"}
  collate_module = ast.Module(body=functions, type_ignores=[])
  # pylint: disable-next=exec-used
  exec(compile(collate_module, _TRAIN_PY, "exec"), namespace)

  # The branch that builds the embedder (a later branch of the same name loads
  # a pretrained PRICE model).
  branches = []
  for node in tree.body:
    while isinstance(node, ast.If):
      builds_embedder = any(
          isinstance(n, ast.Name) and n.id == "build_price_embedder"
          for statement in node.body
          for n in ast.walk(statement)
      )
      if builds_embedder and (
          ast.unparse(node.test) == "argsP.algo == 'llm_price_finetune'"
      ):
        branches.append(node)
      node = node.orelse[0] if len(node.orelse) == 1 else None
  assert len(branches) == 1, f"{len(branches)} model blocks in {_TRAIN_PY}"
  block = compile(
      ast.Module(body=branches[0].body, type_ignores=[]), _TRAIN_PY, "exec"
  )

  def build(args: argparse.Namespace, llm: Any) -> torch.nn.Module:
    variables = {
        "__file__": _TRAIN_PY,
        "argsP": args,
        "LLM": llm,
        "device": "cpu",
        "torch": torch,
        "os": os,
    }
    exec(block, variables)  # pylint: disable=exec-used
    return variables["model_comb"]

  return namespace["llm_price_or_collate"], build


def joint_model(
    predictor: utilsLLM.QueryPlanPredictor,
    *,
    seed: int,
    args: argparse.Namespace | None = None,
) -> torch.nn.Module:
  """The joint model of `train.py` around `predictor`, in evaluation mode.

  `train.py`'s `llm_price_finetune` branch (`_train_py`) runs on a copy of
  `args` with `quantification` "None", its random initialisation seeded with
  `seed` without touching the caller's random state. Then every trainable
  tensor that starts all 0 or all 1 (LoRA B, the fusion's output layers,
  LayerNorms, attention biases), which would make its part add nothing,
  gets N(0, 0.02²) noise from a generator seeded with 1234 + `seed`.

  Args:
    predictor: The predictor (`predictor`).
    seed: Seeds the initialisation and the noise.
    args: `train.py`'s arguments; `tiny_args(predictor)` by default.

  Returns:
    The `LLMPriceJointModel`.
  """
  _, build = _train_py()
  args = copy.copy(tiny_args(predictor) if args is None else args)
  args.quantification = "None"
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(seed)
    model = build(args, predictor)
  generator = torch.Generator().manual_seed(_NOISE_SEED + seed)
  with torch.no_grad():
    for parameter in model.parameters():
      constant = bool(torch.all(parameter == 0) or torch.all(parameter == 1))
      if parameter.requires_grad and constant:
        noise = torch.randn(
            parameter.shape, generator=generator, dtype=parameter.dtype
        )
        parameter.add_(_NOISE_STD * noise)
  return model.eval()


@functools.cache
def _optimizer_setup() -> types.CodeType:
  """The statements of `trainer.train` that build its optimizer and scheduler.

  From `bs, device, epochs = ...` through the `if not scheduler:` block,
  compiled from `evaluation/trainer.py`'s syntax tree.
  """
  path = trainer.__file__
  with open(path, encoding="utf-8") as f:
    tree = ast.parse(f.read(), filename=path)
  (train,) = [
      n
      for n in tree.body
      if isinstance(n, ast.FunctionDef) and n.name == "train"
  ]
  heads = [ast.unparse(s).partition("\n")[0] for s in train.body]
  (first,) = [
      i for i, h in enumerate(heads) if h.startswith("bs, device, epochs = ")
  ]
  last = heads.index("if not scheduler:")
  statements = ast.Module(body=train.body[first : last + 1], type_ignores=[])
  return compile(statements, path, "exec")


def optimizer_parts(
    model: torch.nn.Module,
    args: argparse.Namespace,
    epochs: Sequence[int] = (0, 19, 20, 45),
    *,
    setup: (
        Callable[[torch.nn.Module, argparse.Namespace], tuple[Any, Any]] | None
    ) = None,
) -> tuple[dict[str, list[float]], dict[str, str]]:
  """The learning rates `trainer.train` gives each part of the joint model.

  `train`'s statements that build its optimizer and scheduler
  (`_optimizer_setup`) run in a namespace of `trainer`'s globals with
  `model`, a copy of `args` with `device` "cpu", and no optimizer or
  scheduler, as `train.py` calls `train`. `setup`, when given, builds them
  instead, from `model` and the same copy of `args`: a copy of `train`'s
  statements elsewhere, such as the plan-selection harness's. The scheduler
  must be a `LambdaLR` (the `--price_random_init` branch, or the separate
  schedules of `--price_lr_schedule`).

  The parts: "backbone" (the trainable parameters of `model.llm`), "canon"
  (`model.price.price_core_parameters()`), "fusion"
  (`model.price.cross_attn_parameters()`) and "head" (`model.mlp`).

  Args:
    model: The joint model (`joint_model`).
    args: `train.py`'s arguments (`tiny_args`).
    epochs: The epochs at which to read the rates.
    setup: `setup(model, args) -> (optimizer, scheduler)`, in place of
      `train`'s statements; None for `train`'s own.

  Returns:
    `(rates, parts)`: for each part with a parameter in some optimizer group,
    its learning rate at each of `epochs`, its group's base rate times the
    group's lambda; and the part of each of `model.named_parameters()` that a
    group holds, by name.

  Raises:
    AssertionError: A part with a parameter in some group is not held whole
      by one group.
  """
  args = copy.copy(args)
  args.device = "cpu"
  if setup is None:
    namespace = vars(trainer) | {
        "model": model, "args": args, "optimizer": None, "scheduler": None
    }
    exec(_optimizer_setup(), namespace)  # pylint: disable=exec-used
    optimizer, scheduler = namespace["optimizer"], namespace["scheduler"]
  else:
    optimizer, scheduler = setup(model, args)
  groups = [{id(p) for p in g["params"]} for g in optimizer.param_groups]
  members = {
      "backbone": [p for p in model.llm.parameters() if p.requires_grad],
      "canon": list(model.price.price_core_parameters()),
      "fusion": list(model.price.cross_attn_parameters()),
      "head": list(model.mlp.parameters()),
  }
  rates, part_of = {}, {}
  for part, params in members.items():
    ids = {id(p) for p in params}
    holding = [g for g, group in enumerate(groups) if ids & group]
    if not holding:
      continue
    assert len(holding) == 1 and ids <= groups[holding[0]], (part, holding)
    (g,) = holding
    rates[part] = [
        scheduler.base_lrs[g] * scheduler.lr_lambdas[g](e) for e in epochs
    ]
    part_of |= dict.fromkeys(ids, part)
  held = set().union(*groups)
  parts = {
      n: part_of[id(p)] for n, p in model.named_parameters() if id(p) in held
  }
  return rates, parts


def collate(
    items: Sequence[tuple[Any, ...]],
) -> tuple[tuple[Any, ...], torch.Tensor]:
  """`train.py`'s `llm_price_or_collate`: the model's input and the labels."""
  return _train_py()[0](items)


def canon_items(
    texts: Sequence[str], labels: Sequence[float] | None = None
) -> list[tuple[Any, ...]]:
  """Dataset items of `texts` with all-zero Canon features.

  Args:
    texts: Plan texts.
    labels: Their labels; 0.5 each by default.

  Returns:
    Per text, as `collate` takes it: the text, the clause's features (zeros
    [1, 161]) and mask (ones [1, 5]), its counts of join columns, fanouts,
    tables and filter columns (1.0 each), one clause, and the label.
  """
  if labels is None:
    labels = [_DEFAULT_LABEL] * len(texts)
  return [
      (
          text,
          torch.zeros(1, _CANON_FEATURES),
          torch.ones(1, _CANON_MASK),
          1.0,
          1.0,
          1.0,
          1.0,
          1,
          label,
      )
      for text, label in zip(texts, labels, strict=True)
  ]


def _forward(model: torch.nn.Module, texts: Sequence[str]) -> torch.Tensor:
  """The model's output [B, 1] on one batch of `texts`, in evaluation mode."""
  x, _ = collate(canon_items(texts))
  model.eval()
  with torch.no_grad():
    return model(x)


def head_input(model: torch.nn.Module, texts: Sequence[str]) -> np.ndarray:
  """The head's input z [B, D + 512]: the LLM half, then the statistics half.

  Args:
    model: The joint model.
    texts: One batch of plan texts.

  Returns:
    z, as `model.mlp` receives it.
  """
  inputs = []
  hook = model.mlp.register_forward_pre_hook(
      lambda module, args: inputs.append(args[0])
  )
  try:
    _forward(model, texts)
  finally:
    hook.remove()
  (z,) = inputs
  return z.numpy()


def llm_half(model: torch.nn.Module, texts: Sequence[str]) -> np.ndarray:
  """The LLM half of the head's input, [B, D] (`head_input`)."""
  return head_input(model, texts)[:, : model.llm.hidden_dim]


def predictions(model: torch.nn.Module, texts: Sequence[str]) -> np.ndarray:
  """The model's predictions [B] on one batch of plan texts."""
  return _forward(model, texts)[:, 0].numpy()


def plan_copy(source: str, target: str, rows: Mapping[str, int | None]) -> str:
  """Writes the first rows of plan files into a directory of their own.

  Args:
    source: A directory of plan files, such as `queryPlans/imdb/postgres`.
    target: The directory to write; it is created.
    rows: Per file name in `source`, how many of its first rows to write
      (`pd.read_csv(nrows=n)`, written without an index), or None to copy the
      whole file.

  Returns:
    `target + "/"`: `utilsTrain.prepare_paths` appends file names to the
    directory string.
  """
  os.makedirs(target, exist_ok=True)
  for name, n in rows.items():
    path, copy_path = os.path.join(source, name), os.path.join(target, name)
    if n is None:
      shutil.copyfile(path, copy_path)
    else:
      pd.read_csv(path, nrows=n).to_csv(copy_path, index=False)
  return target + "/"


def prepared_data(
    args: argparse.Namespace, predictor: Any, *, canon_cache_dir: str
) -> tuple[Any, ...]:
  """`train.py`'s data preparation for `args`, by the GPU path's code.

  `utilsTrain.prepare_paths(args)`, then `utilsTrain.load_data` as `train.py`
  calls it, without the collate function, which only the returned DataLoaders
  use. They run from `experiments/`, as `run_main.sh` runs `train.py`, with
  `SICE_CANON_CACHE_DIR` set to `canon_cache_dir`; both are restored
  afterwards. `args.main_logger` and `args.inference_logger` become a logger
  without a handler that does not propagate, so the data path's log lines
  (INFO) go nowhere.

  Args:
    args: `train.py`'s arguments (`utilsTrain.parse_args`, `tiny_args`).
    predictor: The predictor (`predictor`), or a stand-in with what data
      preparation reads of it: `tokenizer`, `model_name` and `hidden_dim`.
    canon_cache_dir: The directory of the Canon feature cache.

  Returns:
    `load_data`'s 19-tuple; items 10 to 12 are the training, validation and
    test datasets.
  """
  logger = logging.getLogger("gpu_path.prepared_data")
  logger.propagate = False
  args.main_logger = args.inference_logger = logger
  with (
      contextlib.chdir(_EXPERIMENTS),
      mock.patch.dict(os.environ, {"SICE_CANON_CACHE_DIR": canon_cache_dir}),
  ):
    train_paths, test_path, dat_dict = utilsTrain.prepare_paths(args)
    return utilsTrain.load_data(
        args, args.dat_path_test, train_paths, test_path, dat_dict, predictor
    )


def _assigns(statement: ast.stmt, name: str) -> bool:
  """Whether `statement` is an assignment to the variable `name`."""
  return (
      isinstance(statement, ast.Assign)
      and ast.unparse(statement.targets[0]) == name
  )


def train_py_prefix(argsP: Any, name: str) -> str:
  """A name of the joint finetune's files for `argsP`, by train.py's code.

  train.py's assignments in the body of the `if` or `elif` whose test
  contains `'llm_price_finetune'` and whose body assigns `name`, from the
  body's first assignment through the one to `name`, compiled from train.py's
  syntax tree (importing train.py trains). They run with `_GSUB = ""`,
  train.py's `_price_path_suffix`, `_context_suffix_parts` and
  `_arch_path_suffix` (`_PREFIX_FUNCTIONS`), and a copy of `argsP` that
  carries `run_option_suffix = utilsTrain.run_option_suffix(argsP)` unless
  `argsP` has one (`utilsTrain.set_run_option_names` sets it in train.py).

  Args:
    argsP: Parsed `train.py` arguments.
    name: "prefix" (the saved weights), "_ckpt_prefix" (checkpoints),
      "_pfx_as" (the auto-skip) or "_prefix"
      (`--skip_train_load_finetuned_weights`).

  Returns:
    The name.
  """
  with open(_TRAIN_PY, encoding="utf-8") as f:
    tree = ast.parse(f.read(), filename=_TRAIN_PY)
  functions = [
      node
      for node in tree.body
      if isinstance(node, ast.FunctionDef) and node.name in _PREFIX_FUNCTIONS
  ]
  (body,) = [
      node.body
      for node in ast.walk(tree)
      if isinstance(node, ast.If)
      and "'llm_price_finetune'" in ast.unparse(node.test)
      and any(_assigns(s, name) for s in node.body)
  ]
  assignments = [s for s in body if isinstance(s, ast.Assign)]
  end = next(i for i, s in enumerate(assignments) if _assigns(s, name))
  args = copy.copy(argsP)
  if not hasattr(args, "run_option_suffix"):
    args.run_option_suffix = utilsTrain.run_option_suffix(argsP)
  namespace = {"argsP": args, "_GSUB": ""}
  module = ast.Module(body=functions + assignments[: end + 1], type_ignores=[])
  # pylint: disable-next=exec-used
  exec(compile(module, _TRAIN_PY, "exec"), namespace)
  return namespace[name]


def train_py_weight_prefix(argsP: Any) -> str:
  """The prefix of the joint finetune's saved `.pt` weights for `argsP`.

  `train_py_prefix(argsP, "prefix")`.
  """
  return train_py_prefix(argsP, "prefix")
