# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Hugging Face and PEFT references for the tests of the TPU backbones.

Each TPU backbone must compute Hugging Face's `last_hidden_state` at float32
on the real tokens of right-padded windows, its LoRA adapters must compute
PEFT 0.15.2's, and its dropout sites must be Hugging Face's and PEFT's. The
helpers:

* References: `hf_model` (a checkpoint as `AutoModel`, in evaluation mode);
  `peft_wrap` (SICE's LoRA, r 8, alpha 32, dropout 0.1, with random non-zero
  A and B), whose adapters `copy_peft_lora` copies into a JAX backbone;
  `torch_state` (a state dict, PEFT's names kept); `flax_tree` (tensors
  under Hugging Face's Flax names, the tree of a `flax_model.msgpack`);
  `redraw_weights` (`tiny_hf`'s).
* Inputs: `windows`, random windows of a tiny checkpoint, whose real tokens
  are its characters (ids 5 to 99, after the special tokens), and, for the
  real checkpoints, `plan_windows`, the first windows of two TPC-H-like
  plans. For a few SICE training steps, `tiny_family_dataset`: pieces of
  those plans tokenised by a checkpoint's own tokenizer.
* Comparisons: `hf_states` and `jax_states`, the two backbones' hidden
  states; `assert_matches_hf` on every real token; `position0_rel` on the
  windows' first tokens. `hf_states` and `hf_decoder_states` compute a
  process's first float64 reference twice and return the second, as the
  first was sometimes off (`_reference_forward`).
* Dropout sites: `hf_dropout_calls` and `jax_dropout_calls` count the
  dropout calls of one training-mode forward by rate and input shape.
* Random streams: `rng_counts`, the position of each of a JAX module's
  streams, which shows whether training calls draw new dropout masks;
  `jax_train_states`, the JAX backbone's states in one training-mode
  forward; `randomize_lora_b`, non-zero adapters, whose dropout masks show
  in the outputs; `train_step`, one jitted training-mode forward and
  backward pass of a backbone.
* Decoders: `decoder_batch`, random windows padded on either side;
  `hf_decoder_states`, Hugging Face's states with the positions SICE gives
  the real tokens; `per_token_rel_l2`, the distance of each real token.
* Weight sharding: `sharded_load_check`, a family's checkpoint loaded with
  its frozen weights split over several CPU devices, in a subprocess, and
  optionally started from a state dict as `--init_llm_from` starts it.
"""

from __future__ import annotations

import collections
from collections.abc import Iterator, Mapping, Sequence
import contextlib
import importlib
import json
import os
from typing import Any
from unittest import mock
import warnings

from flax import nnx
from flax import traverse_util
import jax
from jax import numpy as jnp
import numpy as np
import peft
import torch
import transformers

from sice_tpu import data
from sice_tpu import handoff
from sice_tpu import loader
from sice_tpu import lora
from sice_tpu import precision
from sice_tpu import runtime
import sice_testing
import tiny_hf

redraw_weights = tiny_hf.redraw_weights

# The ids of a tiny checkpoint's characters (`tiny_hf.char_tokenizer`).
_CHARACTER_IDS = (5, 100)
# Whether this process has run a float64 reference forward
# (`_reference_forward`).
_float64_forward_done = False
# Two cleaned PostgreSQL plans (`utilsLLM.read_json_and_clean`'s text) in the
# shape of TPC-H's: Q3, longer than a BERT window, and Q6.
_PLANS = (
    {
        "Node Type": "Limit",
        "Parallel Aware": False,
        "Startup Cost": 2961640.58,
        "Total Cost": 2961640.61,
        "Plan Rows": 10,
        "Plan Width": 44,
        "Output": [
            "lineitem.l_orderkey",
            (
                "(sum((lineitem.l_extendedprice * ('1'::numeric -"
                " lineitem.l_discount))))"
            ),
            "orders.o_orderdate",
            "orders.o_shippriority",
        ],
        "Plans": [{
            "Node Type": "Sort",
            "Parent Relationship": "Outer",
            "Parallel Aware": False,
            "Startup Cost": 2961640.58,
            "Total Cost": 2969529.21,
            "Plan Rows": 3155452,
            "Plan Width": 44,
            "Sort Key": [
                (
                    "(sum((lineitem.l_extendedprice * ('1'::numeric -"
                    " lineitem.l_discount)))) DESC"
                ),
                "orders.o_orderdate",
            ],
            "Plans": [{
                "Node Type": "Aggregate",
                "Strategy": "Sorted",
                "Partial Mode": "Finalize",
                "Parent Relationship": "Outer",
                "Parallel Aware": False,
                "Startup Cost": 2539107.44,
                "Total Cost": 2893051.75,
                "Plan Rows": 3155452,
                "Plan Width": 44,
                "Group Key": [
                    "lineitem.l_orderkey",
                    "orders.o_orderdate",
                    "orders.o_shippriority",
                ],
                "Plans": [{
                    "Node Type": "Gather Merge",
                    "Parent Relationship": "Outer",
                    "Parallel Aware": False,
                    "Startup Cost": 2539107.44,
                    "Total Cost": 2827313.15,
                    "Plan Rows": 2629544,
                    "Plan Width": 44,
                    "Workers Planned": 2,
                    "Plans": [{
                        "Node Type": "Hash Join",
                        "Parent Relationship": "Outer",
                        "Parallel Aware": True,
                        "Join Type": "Inner",
                        "Startup Cost": 427815.51,
                        "Total Cost": 1885224.6,
                        "Plan Rows": 1314772,
                        "Plan Width": 24,
                        "Inner Unique": False,
                        "Hash Cond": (
                            "(lineitem.l_orderkey = orders.o_orderkey)"
                        ),
                        "Plans": [
                            {
                                "Node Type": "Seq Scan",
                                "Parent Relationship": "Outer",
                                "Parallel Aware": True,
                                "Relation Name": "lineitem",
                                "Alias": "lineitem",
                                "Startup Cost": 0.0,
                                "Total Cost": 1374099.31,
                                "Plan Rows": 13457946,
                                "Plan Width": 16,
                                "Filter": (
                                    "(lineitem.l_shipdate > '1995-03-15'::date)"
                                ),
                            },
                            {
                                "Node Type": "Hash",
                                "Parent Relationship": "Inner",
                                "Parallel Aware": True,
                                "Startup Cost": 418674.34,
                                "Total Cost": 418674.34,
                                "Plan Rows": 731294,
                                "Plan Width": 12,
                                "Plans": [{
                                    "Node Type": "Hash Join",
                                    "Parent Relationship": "Outer",
                                    "Parallel Aware": True,
                                    "Join Type": "Inner",
                                    "Startup Cost": 54279.56,
                                    "Total Cost": 418674.34,
                                    "Plan Rows": 731294,
                                    "Plan Width": 12,
                                    "Hash Cond": (
                                        "(orders.o_custkey ="
                                        " customer.c_custkey)"
                                    ),
                                    "Plans": [
                                        {
                                            "Node Type": "Seq Scan",
                                            "Parent Relationship": "Outer",
                                            "Relation Name": "orders",
                                            "Alias": "orders",
                                            "Startup Cost": 0.0,
                                            "Total Cost": 352826.67,
                                            "Plan Rows": 3637466,
                                            "Plan Width": 16,
                                            "Filter": (
                                                "(orders.o_orderdate <"
                                                " '1995-03-15'::date)"
                                            ),
                                        },
                                        {
                                            "Node Type": "Hash",
                                            "Parent Relationship": "Inner",
                                            "Startup Cost": 50217.5,
                                            "Total Cost": 50217.5,
                                            "Plan Rows": 124965,
                                            "Plan Width": 4,
                                            "Plans": [{
                                                "Node Type": "Seq Scan",
                                                "Parent Relationship": "Outer",
                                                "Relation Name": "customer",
                                                "Alias": "customer",
                                                "Startup Cost": 0.0,
                                                "Total Cost": 50217.5,
                                                "Plan Rows": 124965,
                                                "Plan Width": 4,
                                                "Filter": (
                                                    "(customer.c_mktsegment ="
                                                    " 'BUILDING'::bpchar)"
                                                ),
                                            }],
                                        },
                                    ],
                                }],
                            },
                        ],
                    }],
                }],
            }],
        }],
    },
    {
        "Node Type": "Aggregate",
        "Strategy": "Plain",
        "Partial Mode": "Finalize",
        "Parallel Aware": False,
        "Startup Cost": 1360164.34,
        "Total Cost": 1360164.35,
        "Plan Rows": 1,
        "Plan Width": 32,
        "Output": ["sum((l_extendedprice * l_discount))"],
        "Plans": [{
            "Node Type": "Gather",
            "Parent Relationship": "Outer",
            "Parallel Aware": False,
            "Startup Cost": 1360164.12,
            "Total Cost": 1360164.33,
            "Plan Rows": 2,
            "Plan Width": 32,
            "Workers Planned": 2,
            "Plans": [{
                "Node Type": "Seq Scan",
                "Parent Relationship": "Outer",
                "Parallel Aware": True,
                "Relation Name": "lineitem",
                "Alias": "lineitem",
                "Startup Cost": 0.0,
                "Total Cost": 1356670.82,
                "Plan Rows": 498660,
                "Plan Width": 12,
                "Filter": (
                    "((l_shipdate >= '1994-01-01'::date) AND (l_shipdate <"
                    " '1995-01-01 00:00:00'::timestamp without time zone) AND"
                    " (l_discount >= 0.05) AND (l_discount <= 0.07) AND"
                    " (l_quantity < '24'::numeric))"
                ),
            }],
        }],
    },
)


def _numpy(tensor: torch.Tensor) -> np.ndarray:
  """A tensor as an array; float16 and bfloat16 become float32."""
  tensor = tensor.detach()
  if tensor.dtype in (torch.float16, torch.bfloat16):
    tensor = tensor.float()
  return tensor.numpy()


def _rel_l2(got: np.ndarray, want: np.ndarray) -> np.ndarray:
  """Per-row relative L2 distance ||got - want|| / ||want||, in float64."""
  got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
  return np.linalg.norm(got - want, axis=-1) / np.linalg.norm(want, axis=-1)


def hf_model(
    path: str, *, attn: str = "eager", dtype: torch.dtype = torch.float32
) -> torch.nn.Module:
  """A checkpoint as Hugging Face's `AutoModel` (no head), in eval mode.

  Args:
    path: A local directory or a Hub id.
    attn: The attention implementation; "eager" applies the attention
      dropout through `torch.nn.functional.dropout`.
    dtype: The weights' and the computation's dtype.
  """
  model = transformers.AutoModel.from_pretrained(
      path, attn_implementation=attn, torch_dtype=dtype
  )
  return model.eval()


def peft_wrap(
    model: torch.nn.Module,
    targets: Sequence[str],
    *,
    seed: int,
    b_scale: float = 1.0,
) -> peft.PeftModel:
  """Adds SICE's LoRA adapters to `model` (in place) with PEFT 0.15.2.

  Rank 8, alpha 32, dropout 0.1 and no adapter bias, as the GPU path sets
  them, on the modules named by `targets` (PEFT's `target_modules`). Every
  `lora_A` and `lora_B` weight is then drawn N(0, 0.2^2) in float32 from
  `torch.Generator().manual_seed(seed)`, so that the adapters change the
  outputs, and every `lora_B` is multiplied by `b_scale`; the caller's
  random state is left alone.

  Args:
    model: The base model, e.g. `hf_model`'s.
    targets: PEFT's `target_modules`.
    seed: Seeds the draws.
    b_scale: The factor on each B after its draw. It draws nothing, so A and
      B are `b_scale=1`'s draws, B scaled. On a tiny checkpoint's strong
      weights the update 4 B A of full-size adapters dominates the base
      weights, and float32 rounding alone can then put both float32
      forwards, Hugging Face's included, farther from float64 than a parity
      bound. Such a test weakens the adapters, not its bound: the tests take
      0.25, a power of two, which keeps the float32 copy of a float64 model's
      B, the JAX adapter's, exact.

  Returns:
    The PEFT model, in evaluation mode.
  """
  config = lora.LoraConfig()
  peft_config = peft.LoraConfig(
      r=config.rank,
      lora_alpha=config.alpha,
      lora_dropout=config.dropout,
      target_modules=list(targets),
      bias="none",
  )
  with torch.random.fork_rng(devices=[]):
    peft_model = peft.get_peft_model(model, peft_config)
  generator = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for name, param in peft_model.named_parameters():
      if ".lora_A." in name or ".lora_B." in name:
        param.copy_(0.2 * torch.randn(param.shape, generator=generator))
        if ".lora_B." in name:
          param.mul_(b_scale)
  return peft_model.eval()


def torch_state(module: torch.nn.Module) -> dict[str, np.ndarray]:
  """`module.state_dict()` as float32 arrays, under its own (PEFT) names."""
  return {
      name: tensor.detach().to(torch.float32).numpy()
      for name, tensor in module.state_dict().items()
  }


def flax_tree(weights: Mapping[str, np.ndarray]) -> dict[str, Any]:
  """PyTorch-named tensors as a Hugging Face Flax parameter tree.

  The tree that a `flax_model.msgpack` holds and `loader.read_tensors` reads
  back: the `weight` of an embedding table (BERT's `..._embeddings`, OPT's
  `embed_tokens` and `embed_positions`) is its `embedding`, a LayerNorm's
  (BERT's `LayerNorm`, OPT's `..._layer_norm`) its `scale`, and any other
  `weight` [out, in] becomes a `kernel` [in, out]; the other tensors keep
  their names.

  Args:
    weights: Tensors under PyTorch names, e.g. a state dict's.

  Returns:
    The nested parameter tree, one level per element of the names.
  """
  flat = {}
  for name, value in weights.items():
    prefix, _, leaf = name.rpartition(".")
    if leaf != "weight":
      flat[name] = value
    elif prefix.endswith(("_embeddings", "embed_tokens", "embed_positions")):
      flat[f"{prefix}.embedding"] = value
    elif prefix.endswith(("LayerNorm", "_layer_norm")):
      flat[f"{prefix}.scale"] = value
    else:
      flat[f"{prefix}.kernel"] = value.T
  return traverse_util.unflatten_dict(flat, sep=".")


def _at(node: Any, path: Sequence[str | int]) -> Any:
  """The node at `path` (attribute names and list indices) of `node`."""
  for key in path:
    node = node[key] if isinstance(key, int) else getattr(node, key)
  return node


def copy_peft_lora(
    peft_model: peft.PeftModel,
    enc: nnx.Module,
    paths: Mapping[str, tuple[str | int, ...]],
) -> None:
  """Copies PEFT's adapters into a JAX backbone's adapters.

  Args:
    peft_model: The model `peft_wrap` returned.
    enc: The JAX backbone, with adapters (`lora.attach_lora`).
    paths: Each wrapped Hugging Face module's name in the base model (e.g.
      "encoder.layer.0.attention.self.query") to the path of its
      `lora.LoraAdapter` in `enc` (e.g. ("layers", 0, "query")); () is
      `enc` itself. `lora_A` [rank, in] and `lora_B` [out, rank] go in
      transposed.

  Raises:
    TypeError: If a path holds no `lora.LoraAdapter`.
    ValueError: If an adapter's shapes differ from PEFT's.
  """
  base_model = peft_model.get_base_model()
  for name, path in paths.items():
    module = base_model.get_submodule(name)
    adapter = _at(enc, path)
    if not isinstance(adapter, lora.LoraAdapter):
      raise TypeError(f"{path} holds a {type(adapter).__name__}.")
    for variable, weight in (
        (adapter.lora_a, module.lora_A["default"].weight),
        (adapter.lora_b, module.lora_B["default"].weight),
    ):
      value = _numpy(weight).astype(np.float32).T
      if value.shape != variable.shape:
        raise ValueError(
            f"{name}: PEFT's {value.shape[::-1]} transposed is not the"
            f" adapter's {variable.shape} at {path}."
        )
      variable[...] = jnp.asarray(value)


def windows(  # pylint: disable=invalid-name
    lengths: Sequence[int], T: int, *, pad_id: int
) -> tuple[np.ndarray, np.ndarray]:
  """Random right-padded windows of a tiny checkpoint's tokens.

  Args:
    lengths: The number of real tokens of each window; 0 gives a fully
      padded window.
    T: The window length.
    pad_id: The id of the padding.

  Returns:
    int32 ids [len(lengths), T], their real tokens drawn (from a fixed seed)
    among the characters' ids other than `pad_id`, and the int32 attention
    mask, 1 on the real tokens.

  Raises:
    ValueError: If a length exceeds T.
  """
  if max(lengths, default=0) > T:
    raise ValueError(f"A window of {max(lengths)} tokens does not fit T={T}.")
  rng = np.random.default_rng(0)
  real = np.setdiff1d(np.arange(*_CHARACTER_IDS), [pad_id])
  ids = np.full((len(lengths), T), pad_id, np.int32)
  mask = np.zeros((len(lengths), T), np.int32)
  for row, length in enumerate(lengths):
    ids[row, :length] = rng.choice(real, length)
    mask[row, :length] = 1
  return ids, mask


def _reference_forward(model: torch.nn.Module, **inputs: torch.Tensor) -> Any:
  """`model(**inputs)`; a process's first float64 reference runs twice.

  On the 24-thread CPU these tests were written on (torch 2.7.0, MKL with
  OpenMP threads), Hugging Face's first float64 forward in a process was off
  by 4.9e-4 to 7.5e-3 at the last 128 or 256 positions of its first window in
  7 of 149 processes, and a later forward in the same process never was. So
  the first forward of a float64 model in evaluation mode is run and
  discarded, once per process (`_float64_forward_done`): in 96 more fresh
  processes, 3 of the discarded forwards were off (by 4.9e-4 to 3.6e-3, in
  blocks of 128 positions), and every reference returned equalled the next
  one. A model in training mode runs once: its output is no reference (its
  dropout masks are random), and `hf_dropout_calls` counts the dropout calls
  of a single forward.

  Args:
    model: A Hugging Face model (or PEFT's), called under `torch.no_grad()`.
    **inputs: Its keyword arguments.

  Returns:
    The model's output, of its last call.
  """
  global _float64_forward_done  # pylint: disable=global-statement
  if (
      not _float64_forward_done
      and not model.training
      and next(model.parameters()).dtype == torch.float64
  ):
    model(**inputs)
    _float64_forward_done = True
  return model(**inputs)


def hf_states(
    model: torch.nn.Module, ids: np.ndarray, mask: np.ndarray
) -> np.ndarray:
  """Hugging Face's `last_hidden_state` [N, T, D] of the windows."""
  with torch.no_grad():
    out = _reference_forward(
        model,
        input_ids=torch.from_numpy(np.asarray(ids, np.int64)),
        attention_mask=torch.from_numpy(np.asarray(mask, np.int64)),
    )
  return _numpy(out.last_hidden_state)


def jax_states(
    enc: nnx.Module, ids: np.ndarray, mask: np.ndarray
) -> np.ndarray:
  """The JAX backbone's float32 hidden states [N, T, D] in evaluation.

  The forward is jitted and traced afresh at every call, so a patched module
  takes effect, under the default matmul precision of the backbone's policy
  ("highest" at float32).
  """
  forward = nnx.jit(lambda e, i, m: e(i, m, deterministic=True))
  with precision.default_matmul_precision(enc.policy):
    out = forward(
        enc, jnp.asarray(ids, jnp.int32), jnp.asarray(mask, jnp.int32)
    )
  return np.asarray(out, np.float32)


def jax_train_states(
    enc: nnx.Module, ids: np.ndarray, mask: np.ndarray
) -> np.ndarray:
  """The JAX backbone's float32 hidden states [N, T, D] in training mode.

  One jitted forward with every dropout on (`deterministic=False`), traced
  afresh, under the default matmul precision of the backbone's policy, as
  `jax_states`: each call draws new masks from `enc`'s random streams, whose
  positions (`rng_counts`) advance.
  """
  forward = nnx.jit(lambda e, i, m: e(i, m, deterministic=False))
  with precision.default_matmul_precision(enc.policy):
    out = forward(
        enc, jnp.asarray(ids, jnp.int32), jnp.asarray(mask, jnp.int32)
    )
  return np.asarray(out, np.float32)


def assert_matches_hf(
    enc: nnx.Module,
    model: torch.nn.Module,
    ids: np.ndarray,
    mask: np.ndarray,
    *,
    atol: float = 2e-5,
    token_rel: float | None = None,
) -> np.ndarray:
  """Asserts that the JAX backbone computes Hugging Face's hidden states.

  The JAX states must be finite everywhere, padding included, and equal to
  Hugging Face's on the real tokens: within `atol`, or, when `token_rel` is
  given, within a relative L2 distance of `token_rel` per token.

  Returns:
    Hugging Face's states.
  """
  want = hf_states(model, ids, mask)
  got = jax_states(enc, ids, mask)
  assert got.shape == want.shape, (got.shape, want.shape)
  assert np.isfinite(got).all(), "The JAX states are not all finite."
  real = np.asarray(mask).astype(bool)
  if token_rel is None:
    np.testing.assert_allclose(got[real], want[real], rtol=0, atol=atol)
  else:
    worst = float(_rel_l2(got[real], want[real]).max())
    assert worst <= token_rel, f"per-token relative L2 {worst:.3g}"
  return want


@contextlib.contextmanager
def torch_dropout_calls() -> Iterator[list[tuple[float, tuple[int, ...]]]]:
  """Records `(p, input shape)` of each training-mode dropout call, p > 0.

  It patches `torch.nn.functional.dropout`, which `torch.nn.Dropout` (PEFT's
  `lora_dropout` included) and Hugging Face's eager attention call.
  """
  calls = []
  dropout = torch.nn.functional.dropout

  def recording(tensor, p=0.5, training=True, inplace=False):
    if training and p > 0:
      calls.append((float(p), tuple(tensor.shape)))
    return dropout(tensor, p, training, inplace)

  with mock.patch.object(torch.nn.functional, "dropout", recording):
    yield calls


@contextlib.contextmanager
def nnx_dropout_calls() -> Iterator[list[tuple[float, tuple[int, ...]]]]:
  """Records `(rate, input shape)` of each training-mode `nnx.Dropout` call.

  Only calls with a rate above 0 count. A traced call counts once per trace.
  """
  calls = []
  call = nnx.Dropout.__call__

  def recording(self, inputs, *, deterministic=None, rngs=None):
    training = not (
        self.deterministic if deterministic is None else deterministic
    )
    if training and self.rate > 0:
      calls.append((float(self.rate), tuple(inputs.shape)))
    return call(self, inputs, deterministic=deterministic, rngs=rngs)

  with mock.patch.object(nnx.Dropout, "__call__", recording):
    yield calls


def hf_dropout_calls(
    model: torch.nn.Module, ids: np.ndarray, mask: np.ndarray
) -> collections.Counter[tuple[float, tuple[int, ...]]]:
  """`{(rate, input shape): calls}` of one training-mode Hugging Face forward.

  The model is put in training mode for the forward and back in its mode
  after.
  """
  training = model.training
  model.train()
  try:
    with torch_dropout_calls() as calls:
      hf_states(model, ids, mask)
  finally:
    model.train(training)
  return collections.Counter(calls)


def jax_dropout_calls(
    enc: nnx.Module, ids: np.ndarray, mask: np.ndarray
) -> collections.Counter[tuple[float, tuple[int, ...]]]:
  """`{(rate, input shape): calls}` of one training-mode JAX forward.

  The forward is traced once (`jax.eval_shape`) on a copy of `enc`: nothing
  is compiled and `enc`'s RNG streams do not advance.
  """
  graphdef, state = nnx.split(enc)

  def forward(state):
    return nnx.merge(graphdef, state)(
        jnp.asarray(ids, jnp.int32),
        jnp.asarray(mask, jnp.int32),
        deterministic=False,
    )

  with nnx_dropout_calls() as calls:
    jax.eval_shape(forward, state)
  return collections.Counter(calls)


def rng_counts(module: nnx.Module) -> dict[str, int]:
  """The position (`nnx.RngCount`) of each of `module`'s random streams.

  Keyed by the stream's path, its elements joined with "/", as the trainer
  keys a checkpoint's streams. An `nnx.Dropout` draws one key from its
  stream at each training-mode call at a rate strictly between 0 and 1; in
  evaluation, and at rate 0 or 1, it draws none.
  """
  return {
      "/".join(map(str, path)): int(count[...])
      for path, count in nnx.to_flat_state(nnx.state(module, nnx.RngCount))
  }


def randomize_lora_b(module: nnx.Module, seed: int, std: float = 0.1) -> None:
  """Draws the B of every LoRA adapter of `module` from N(0, std²), in place.

  An adapter's B starts at zero, as PEFT's, so neither the adapter nor its
  dropout mask changes an output until B is drawn. The adapters are drawn in
  graph order (`nnx.iter_graph`, one draw for an adapter held at several
  places) from `np.random.default_rng(seed)`, in float32.
  """
  rng = np.random.default_rng(seed)
  for _, node in nnx.iter_graph(module):
    if isinstance(node, lora.LoraAdapter):
      node.lora_b[...] = jnp.asarray(
          std * rng.standard_normal(node.lora_b.shape), jnp.float32
      )


def train_step(
    module: nnx.Module, ids: np.ndarray, mask: np.ndarray
) -> tuple[jax.Array, nnx.State]:
  """One jitted training-mode forward and backward pass of a backbone.

  The loss is the sum of the squared hidden states, differentiated with
  respect to the LoRA adapters (`nnx.LoRAParam`), with every dropout on
  (`deterministic=False`). As a training step does, it advances in place each
  random stream that a dropout draws from (`rng_counts`). It is traced afresh
  at every call, under the default matmul precision of the backbone's policy.

  Args:
    module: The backbone, with its adapters and dropout streams.
    ids: [N, T] token ids.
    mask: [N, T], 1 on the real tokens.

  Returns:
    The hidden states [N, T, D] and the gradients of the adapters' weights.
  """

  def loss(m: nnx.Module, i: jax.Array, k: jax.Array):
    out = m(i, k, deterministic=False)
    return jnp.sum(out.astype(jnp.float32) ** 2), out

  step = nnx.jit(
      nnx.value_and_grad(
          loss, argnums=nnx.DiffState(0, nnx.LoRAParam), has_aux=True
      )
  )
  with precision.default_matmul_precision(module.policy):
    (_, out), grads = step(
        module, jnp.asarray(ids, jnp.int32), jnp.asarray(mask, jnp.int32)
    )
  return out, grads


def decoder_batch(
    lengths: Sequence[int],
    length: int,
    *,
    left: bool,
    vocab: int = 128,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
  """Random windows of a decoder, padded on the right or the left.

  Args:
    lengths: The number of real tokens of each window; 0 gives a fully
      padded window.
    length: T, the window length.
    left: Pad on the left (the real tokens last) instead of the right.
    vocab: The real tokens' ids are drawn from 1 to `vocab` - 1.
    seed: Seeds the draw.

  Returns:
    int32 ids [len(lengths), T], 0 on the padding, and the int32 attention
    mask, 1 on the real tokens.

  Raises:
    ValueError: If a length exceeds T.
  """
  if max(lengths, default=0) > length:
    raise ValueError(
        f"A window of {max(lengths)} tokens does not fit T={length}."
    )
  rng = np.random.default_rng(seed)
  ids = np.zeros((len(lengths), length), np.int32)
  mask = np.zeros((len(lengths), length), np.int32)
  for row, real in enumerate(lengths):
    tokens = slice(length - real, length) if left else slice(0, real)
    ids[row, tokens] = rng.integers(1, vocab, real)
    mask[row, tokens] = 1
  return ids, mask


def hf_decoder_states(
    model: str | os.PathLike[str] | torch.nn.Module,
    ids: np.ndarray,
    mask: np.ndarray,
    *,
    dtype: torch.dtype = torch.float64,
) -> np.ndarray:
  """Hugging Face's `last_hidden_state` [N, T, D] of a decoder's windows.

  Hugging Face is given the positions that SICE's decoders give each
  window's real tokens, `max(cumsum(mask) - 1, 0)`: 0, 1, ... from the first
  real token, so that a left-padded window's tokens are where a right-padded
  one's are.

  A checkpoint runs with SDPA attention. The eager attention computes its
  softmax in float32, in which a float64 model's mask value (the float64
  minimum) is -inf, so a query that may attend no key (padding before a
  left-padded window's first real token, or a window without real tokens)
  gets NaN, which the next layer's zero attention weights carry into every
  token (0 * NaN = NaN); SDPA gives such a query zeros.

  Args:
    model: A checkpoint (a directory or a Hub id), loaded by `hf_model` in
      `dtype`, or a model (e.g. `peft_wrap`'s), run as it is.
    ids: [N, T] token ids.
    mask: [N, T], 1 on the real tokens.
    dtype: The dtype a checkpoint is loaded in.

  Returns:
    The states, float64.
  """
  if not isinstance(model, torch.nn.Module):
    model = hf_model(os.fspath(model), attn="sdpa", dtype=dtype)
  attention_mask = torch.from_numpy(np.asarray(mask, np.int64))
  positions = torch.clamp(torch.cumsum(attention_mask, dim=1) - 1, min=0)
  with torch.no_grad():
    out = _reference_forward(
        model,
        input_ids=torch.from_numpy(np.asarray(ids, np.int64)),
        attention_mask=attention_mask,
        position_ids=positions,
    )
  return out.last_hidden_state.detach().to(torch.float64).numpy()


def per_token_rel_l2(
    out: jax.Array | np.ndarray, ref: np.ndarray, mask: np.ndarray
) -> np.ndarray:
  """The relative L2 distance ||out - ref|| / ||ref|| of each real token.

  Args:
    out: [N, T, D] states, of any float dtype (bfloat16 included).
    ref: [N, T, D] the reference states.
    mask: [N, T], 1 on the real tokens.

  Returns:
    float64, one distance per real token, in row-major order.
  """
  real = np.asarray(mask).astype(bool)
  return _rel_l2(
      np.asarray(out, np.float64)[real], np.asarray(ref, np.float64)[real]
  )


def plan_windows(model_id: str) -> tuple[np.ndarray, np.ndarray]:
  """The first windows of two TPC-H-like plans for a real checkpoint.

  The plans' texts go through the backbone's tokenizer
  (`handoff.load_tokenizer`, the GPU path's) with its special tokens, as the
  hand-off tokenises; each is cut to the tokenizer's `model_max_length` and
  right-padded with its pad id to the longer one.

  Returns:
    int32 ids [2, T] and the int32 attention mask, 1 on the real tokens.
  """
  tokenizer = handoff.load_tokenizer(model_id)
  length = int(tokenizer.model_max_length)
  tokens = [
      tokenizer.encode(json.dumps(plan), add_special_tokens=True)[:length]
      for plan in _PLANS
  ]
  width = max(map(len, tokens))
  ids = np.full((len(tokens), width), tokenizer.pad_token_id, np.int32)
  mask = np.zeros((len(tokens), width), np.int32)
  for row, row_tokens in enumerate(tokens):
    ids[row, : len(row_tokens)] = row_tokens
    mask[row, : len(row_tokens)] = 1
  return ids, mask


def tiny_family_dataset(
    checkpoint: str, *, train: int, val: int, test: int, seed: int = 0
) -> data.SiceDataset:
  """A tiny postgres/tpch dataset tokenised by a checkpoint's tokenizer.

  The plan texts are pieces, 40 to 700 characters long, of the two
  TPC-H-like plans' text: the first is 700 characters, more than 512 tokens
  with a tiny checkpoint's tokenizer (one token per character), and the
  second 40, in the 512 bucket. They are tokenised as the hand-off does
  (`handoff._token_arrays` with `handoff.load_tokenizer(checkpoint)`) and cut
  into the tokenizer's windows (`handoff.window_spec`).

  Args:
    checkpoint: A local checkpoint (`tiny_hf.make_checkpoint`).
    train: The number of training rows, the first ones.
    val: The number of validation rows, after them.
    test: The number of test rows, the last ones.
    seed: Seeds the pieces and the labels.

  Returns:
    The dataset: `tiny_ds`'s Canon inputs (one clause with one token of each
    kind, dims (1, 1, 1, 1, 1)) and run times from 2 to 200 ms.
  """
  n = train + val + test
  rng = np.random.default_rng(seed)
  source = " ".join(json.dumps(plan) for plan in _PLANS)
  lengths = rng.integers(40, 701, n)
  lengths[:2] = (700, 40)
  starts = rng.integers(0, len(source) - lengths + 1)
  tokenizer = handoff.load_tokenizer(checkpoint)
  texts = [source[start : start + size] for start, size in zip(starts, lengths)]
  # pylint: disable-next=protected-access
  token_ids, token_offsets = handoff._token_arrays(tokenizer, texts)
  return data.SiceDataset(
      token_ids=token_ids,
      token_offsets=token_offsets,
      window=handoff.window_spec(tokenizer),
      labels=2.0 * 10.0 ** rng.uniform(0.0, 2.0, n),
      canon_x=np.zeros((n, 1, sum(data.CANON_TOKEN_WIDTHS)), np.float32),
      canon_mask=np.ones((n, 1, 5), np.float32),
      canon_counts=np.ones((n, 4), np.float32),
      canon_num_clauses=np.ones(n, np.int32),
      split=np.repeat(np.int8([0, 1, 2]), [train, val, test]),
      canon_dims=(1, 1, 1, 1, 1),
      normalizer=data.Normalizer(1.0, 1000.0),
      meta={"system": "postgres", "workload": "tpch", "labels_unit": "ms"},
  )


def position0_rel(
    enc: nnx.Module,
    model: torch.nn.Module,
    ids: np.ndarray,
    mask: np.ndarray,
) -> float:
  """The largest relative L2 distance of the windows' position-0 states."""
  return float(
      _rel_l2(
          jax_states(enc, ids, mask)[:, 0], hf_states(model, ids, mask)[:, 0]
      ).max()
  )


# `sharded_load_check`'s subprocess: prints `_sharded_load_record`'s JSON.
_SHARDED_LOAD = """
import json

import hf_parity

record = hf_parity._sharded_load_record(
    {module!r}, {checkpoint!r}, {devices}, {init_from!r}
)
print(json.dumps(record))
"""


def sharded_load_check(
    module: str,
    checkpoint: str,
    *,
    devices: int = 4,
    init_from: str | None = None,
) -> dict[str, Any]:
  """Loads a family's checkpoint with its frozen weights split over devices.

  In a subprocess on `devices` CPU devices (`sice_testing.run_on_cpu_devices`),
  `sice_tpu.<module>.load_pretrained` loads `checkpoint` at float32 with
  SICE's LoRA adapters (`lora.LoraConfig()`) twice: split over the `fsdp`
  axis of `runtime.make_mesh(devices)` (`mesh`, `shard_weights=True`), and
  whole, without a mesh. With `init_from`, each load is then started from
  that state dict as `--init_llm_from` starts a run's backbone
  (`loader.init_from_state` of `loader.read_torch_state(init_from)` through
  the family's names, the frozen weights at float32). Each runs a forward in
  evaluation on the same right-padded windows (`decoder_batch`), the split
  one jitted inside the legacy `with mesh:`, where the trainer runs it.

  Args:
    module: The family's module in `sice_tpu`, e.g. "gpt_neox".
    checkpoint: A local checkpoint directory (`tiny_hf.make_checkpoint`).
    devices: The CPU devices, at least 2: the size of the mesh's `fsdp` axis.
    init_from: A state dict file (`torch.save`), by absolute path, or None.

  Returns:
    `split` and `whole`: the paths, their elements joined with ".", of the
    frozen weights whose sharding annotation names `fsdp`, as `split` when
    each device holds 1/`devices` of every dimension annotated with it and
    as `whole` otherwise; `lora_split`: the paths of the LoRA weights
    (`nnx.LoRAParam`) split over the devices rather than replicated;
    `max_abs_diff`: the largest absolute difference between the two
    forwards' hidden states; `init_loaded`: the frozen tensors that
    `init_from` wrote into the split and the whole load
    (`loader.InitReport.loaded`), [0, 0] without it.
  """
  script = _SHARDED_LOAD.format(
      module=module, checkpoint=checkpoint, devices=devices, init_from=init_from
  )
  proc = sice_testing.run_on_cpu_devices(devices, ["-c", script])
  return json.loads(proc.stdout.strip().splitlines()[-1])


def _sharded_load_record(
    module: str, checkpoint: str, devices: int, init_from: str | None = None
) -> dict[str, Any]:
  """`sharded_load_check`'s measurements, run in its subprocess."""
  family = importlib.import_module(f"sice_tpu.{module}")
  mesh = runtime.make_mesh(devices)
  init_loaded = []

  def load(**kwargs: Any) -> nnx.Module:
    encoder = family.load_pretrained(
        checkpoint,
        lora=lora.LoraConfig(),
        rngs=nnx.Rngs(0),
        policy=precision.FP32,
        **kwargs,
    )
    loaded = 0
    if init_from is not None:
      loaded = loader.init_from_state(
          encoder,
          loader.read_torch_state(init_from),
          prefixes=family.CHECKPOINT_PREFIXES,
          table=family.name_table(encoder.config),
          ignore=family.is_ignored,
          dtype=precision.FP32.frozen_param_dtype,
      ).loaded
    init_loaded.append(loaded)
    return encoder

  def dotted(path: Sequence[str | int]) -> str:
    return ".".join(map(str, path))

  ids, mask = decoder_batch((16, 9, 11, 5), 16, left=False)
  encoder = load(mesh=mesh, shard_weights=True)
  with warnings.catch_warnings():
    # JAX deprecates the legacy context, which Tunix's trainer reads.
    warnings.filterwarnings("ignore", "`with mesh:`", DeprecationWarning)
    with mesh:
      split_states = jax_states(encoder, ids, mask)
  whole_states = jax_states(load(), ids, mask)
  frozen = nnx.state(encoder, runtime.FROZEN)
  arrays = {path: v.get_value() for path, v in nnx.to_flat_state(frozen)}
  split, whole = [], []
  for path, spec in nnx.to_flat_state(nnx.get_partition_spec(frozen)):
    dims = [
        d
        for d, axes in enumerate(spec.get_value())
        if runtime.DATA_AXIS in (axes if isinstance(axes, tuple) else (axes,))
    ]
    if dims:
      array = arrays[path]
      shard = array.sharding.shard_shape(array.shape)
      even = all(shard[d] * devices == array.shape[d] for d in dims)
      (split if even else whole).append(dotted(path))
  lora_split = [
      dotted(path)
      for path, v in nnx.to_flat_state(nnx.state(encoder, nnx.LoRAParam))
      if not v.get_value().sharding.is_fully_replicated
  ]
  return {
      "split": split,
      "whole": whole,
      "lora_split": lora_split,
      "max_abs_diff": float(np.abs(split_states - whole_states).max()),
      "init_loaded": init_loaded,
  }
