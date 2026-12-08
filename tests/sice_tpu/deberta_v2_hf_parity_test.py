# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""experiments/sice_tpu/deberta_v2.py against Hugging Face's DebertaV2Model.

At float32 on CPU, on tiny configurations that cover DeBERTa-v2's options,
with weights re-drawn strong (`hf_parity.redraw_weights`): the hidden states
at every position, padding included, the log-bucket relative positions, and
the dropout sites in training mode. The encoder is filled from the model's
state dict by the module's name table (`deberta_v2.name_table`,
`loader.load_strict`). With LoRA, against PEFT: the adapter on `query_proj`
acts on the relative table too, with a dropout mask of its own. Also the
remat test that counts the dropouts' random streams
(`hf_parity.rng_counts`): `hf_parity` imports torch, so it cannot be in the
torch-free `deberta_v2_test.py`; the deviation of bfloat16 from float32,
recorded; and microsoft/deberta-v3-small, opt-in (`real_ckpt`).
"""

from __future__ import annotations

import collections
from collections.abc import Mapping
import csv
import functools
import itertools
import json
import os
from typing import Any
from unittest import mock

from flax import nnx
from jax import numpy as jnp
import numpy as np
import pytest

torch = pytest.importorskip("torch")

# pylint: disable=g-import-not-at-top
from transformers.models.deberta_v2 import modeling_deberta_v2

import hf_parity
import sice_testing
from sice_tpu import data
from sice_tpu import deberta_v2 as dv2
from sice_tpu import handoff
from sice_tpu import loader
from sice_tpu import lora
from sice_tpu import nn_utils
from sice_tpu import precision
import tiny_hf
# pylint: enable=g-import-not-at-top

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

# deberta_v2_test's tiny configuration: DeBERTa-v3's attention with 8 log
# buckets (distances of 4 and more are bucketed) and 32 positions; this
# module's copy.
_TINY = dict(sice_testing.DEBERTA_TINY)
_LENGTHS = (24, 13, 1, 7)
# Every combination of: log buckets, or none with the distances clamped at 8
# (active at T = 24); keys shared with the relative table or not; no conv
# layer, or one of kernel 3.
_POSITIONS = {
    "buckets": {},
    "clamped": {"position_buckets": -1, "max_relative_positions": 8},
}
_KEYS = {"shared": {}, "unshared": {"share_att_key": False}}
_CONVS = {"noconv": {}, "conv3": {"conv_kernel_size": 3, "conv_act": "gelu"}}
# Each case: configuration overrides, T and the windows' lengths.
_CASES: dict[str, tuple[dict[str, Any], int, tuple[int, ...]]] = {
    f"{p}_{k}_{c}": (_POSITIONS[p] | _KEYS[k] | _CONVS[c], 24, _LENGTHS)
    for p, k, c in itertools.product(_POSITIONS, _KEYS, _CONVS)
} | {
    "conv5_groups2_tanh": (
        {"conv_kernel_size": 5, "conv_groups": 2, "conv_act": "tanh"},
        24,
        _LENGTHS,
    ),
    "absolute_types_embed16_c2p_unnormed": (
        {
            "position_biased_input": True,
            "type_vocab_size": 2,
            "embedding_size": 16,
            "pos_att_type": "c2p",
            "norm_rel_ebd": "none",
        },
        24,
        _LENGTHS,
    ),
    "p2c_unshared": (
        {"pos_att_type": "p2c", "share_att_key": False},
        24,
        _LENGTHS,
    ),
    # The scale still counts c2p and p2c.
    "absolute_only": (
        {"relative_attention": False, "position_biased_input": True},
        24,
        _LENGTHS,
    ),
    "max_relative16": ({"max_relative_positions": 16}, 24, _LENGTHS),
    "no_pos_att_type": ({"pos_att_type": None}, 24, _LENGTHS),
    "t32": ({}, 32, (32, 31, 2)),
    # Longer than the 32 positions: the c2p and p2c rows clamp.
    "t60": ({}, 60, (60, 17)),
}
# Each dropout site: its attribute path in the encoder, in Hugging Face's
# model, and whether it is in every layer (the paths then start at a layer).
_SITES = {
    "embeddings": ("embeddings.dropout", "embeddings.dropout", False),
    "pos_dropout": (
        "attention.pos_dropout",
        "attention.self.pos_dropout",
        True,
    ),
    "attention_probs": ("attention.dropout", "attention.self.dropout", True),
    "attention_output": (
        "attention_output_dropout",
        "attention.output.dropout",
        True,
    ),
    "output": ("output_dropout", "output.dropout", True),
    "conv": ("conv.dropout", "encoder.conv.dropout", False),
}
# The LoRA targets, PEFT's `target_modules` on the GPU path.
_TARGETS = ("query_proj", "value_proj")
# The TPC-H plans of the real-checkpoint test.
_TPCH_PLANS = os.path.join(
    _ROOT, "queryPlans", "tpch", "postgres", "long_raw_postgres_tpch.csv"
)


def _redraw(model: torch.nn.Module) -> None:
  """`hf_parity.redraw_weights(model, seed=0)`, the conv kernel as a matrix.

  The rule draws matrices and vectors. The conv layer's kernel
  [D, D / groups, k] is the matrix [D, D / groups * k] that multiplies the
  unfolded windows: it is shown to the rule in that shape, then put back.
  """
  conv = model.encoder.conv.conv if model.encoder.conv is not None else None
  if conv is not None:
    shape = conv.weight.shape
    conv.weight = torch.nn.Parameter(conv.weight.detach().reshape(shape[0], -1))
  hf_parity.redraw_weights(model, seed=0)
  if conv is not None:
    conv.weight = torch.nn.Parameter(conv.weight.detach().reshape(shape))


def _hf(overrides: Mapping[str, Any] | None = None) -> torch.nn.Module:
  """A `DebertaV2Model` of `_TINY | overrides`, re-drawn, in evaluation mode."""
  fields = {k: v for k, v in _TINY.items() if k != "model_type"}
  config = tiny_hf.tiny_config("deberta-v2", **fields | dict(overrides or {}))
  # Its initialisation, which _redraw replaces, leaves torch's state alone.
  with torch.random.fork_rng(devices=[]):
    model = modeling_deberta_v2.DebertaV2Model(config)
  _redraw(model)
  return model.eval()


def _encoder_from_hf(
    model: torch.nn.Module, *, remat: bool = False
) -> dv2.DebertaV2Encoder:
  """A float32 encoder holding `model`'s weights, every one filled once."""
  config = dv2.DebertaV2Config.from_hf_config(model.config.to_dict())
  enc = dv2.DebertaV2Encoder(config, rngs=nnx.Rngs(0), remat=remat)
  loader.load_strict(
      enc,
      hf_parity.torch_state(model),
      dv2.name_table(config),
      ignore=dv2.is_ignored,
      dtype=jnp.float32,
  )
  return enc


def _train_states(enc: dv2.DebertaV2Encoder, ids, mask) -> np.ndarray:
  """The encoder's float32 hidden states of one jitted training forward."""
  forward = nnx.jit(lambda e, i, m: e(i, m, deterministic=False))
  ids, mask = jnp.asarray(ids, jnp.int32), jnp.asarray(mask, jnp.int32)
  with precision.default_matmul_precision(enc.policy):
    return np.asarray(forward(enc, ids, mask), np.float32)


def _hf_train_states(model: torch.nn.Module, ids, mask) -> np.ndarray:
  """Hugging Face's `last_hidden_state` of one training-mode forward."""
  model.train()
  try:
    return hf_parity.hf_states(model, ids, mask)
  finally:
    model.eval()


def _at(root: Any, path: str) -> Any:
  """The attribute at a dotted `path` of `root`."""
  return functools.reduce(getattr, path.split("."), root)


def _zero_dropouts(enc: dv2.DebertaV2Encoder, model: torch.nn.Module) -> None:
  """Sets every dropout rate of both models to 0."""
  for _, node in nnx.iter_graph(enc):
    if isinstance(node, nnx.Dropout):
      node.rate = 0.0
  for module in model.modules():
    if isinstance(module, torch.nn.Dropout):
      module.p = 0.0


class _Double(nnx.Module):
  """x -> 2 * x in a dropout's place."""

  def __call__(self, x, *, deterministic):
    del deterministic
    return 2 * x


class _TorchDouble(torch.nn.Module):
  """x -> 2 * x in a dropout's place."""

  def forward(self, x):
    return 2 * x


@pytest.mark.parametrize("case", sorted(_CASES))
def test_deberta_matches_hf(case):
  overrides, t, lengths = _CASES[case]
  model = _hf(overrides)
  ids, mask = hf_parity.windows(lengths, t, pad_id=0)
  # Every position, padding included.
  np.testing.assert_allclose(
      hf_parity.jax_states(_encoder_from_hf(model), ids, mask),
      hf_parity.hf_states(model, ids, mask),
      atol=2e-5,
      rtol=0,
  )


@pytest.mark.parametrize("buckets,max_rel", [(256, 512), (8, 32), (8, 16)])
def test_relative_positions_match_torch(buckets, max_rel):
  d = np.arange(-4095, 4096)
  # The distances -4095..-1 from row 0, then 0..4095 from column 0.
  ours = np.concatenate([
      dv2.relative_positions(1, 4096, buckets, max_rel)[0, :0:-1],
      dv2.relative_positions(4096, 1, buckets, max_rel)[:, 0],
  ])
  np.testing.assert_array_equal(
      ours,
      modeling_deberta_v2.make_log_bucket_position(
          torch.from_numpy(d), buckets, max_rel
      )
      .long()
      .numpy(),
  )
  # The p2c indices are the c2p ones transposed.
  rel = dv2.relative_positions(40, 40, buckets, max_rel)
  np.testing.assert_array_equal(rel, -rel.T)


def test_deberta_dropout_sites():
  model = _hf({"conv_kernel_size": 3, "attention_probs_dropout_prob": 0.2})
  enc = _encoder_from_hf(model)
  nn_utils.attach_dropout_rngs(enc, nnx.Rngs(dropout=1))
  ids, mask = hf_parity.windows(_LENGTHS, 24, pad_id=0)
  with hf_parity.nnx_dropout_calls() as jax_calls:
    enc(jnp.asarray(ids), jnp.asarray(mask), deterministic=False)
  with hf_parity.torch_dropout_calls() as hf_calls:
    _hf_train_states(model, ids, mask)
  # (16, 64): pos_dropout on the [2S, D] table; the sixth (4, 24, 64) call
  # is the conv layer's dropout.
  assert (
      collections.Counter(jax_calls)
      == collections.Counter(hf_calls)
      == {(0.1, (4, 24, 64)): 6, (0.1, (16, 64)): 2, (0.2, (4, 4, 24, 24)): 2}
  )


@pytest.mark.parametrize(
    "site",
    [
        "embeddings",
        "pos_dropout",
        "attention_probs",
        "attention_output",
        "output",
        "conv",
    ],
)
def test_deberta_dropout_site_parity(site):
  model = _hf({"conv_kernel_size": 3})
  enc = _encoder_from_hf(model)
  _zero_dropouts(enc, model)
  jax_path, hf_path, per_layer = _SITES[site]
  for root in enc.layers if per_layer else [enc]:
    _at(root, jax_path).rate = 1.0
  for root in model.encoder.layer if per_layer else [model]:
    _at(root, hf_path).p = 1.0
  ids, mask = hf_parity.windows(_LENGTHS, 24, pad_id=0)
  np.testing.assert_allclose(
      _train_states(enc, ids, mask),
      _hf_train_states(model, ids, mask),
      atol=3e-5,
      rtol=0,
  )


def test_conv_dropout_precedes_its_activation():
  # A rate of 1.0 cannot show the order (gelu(0) = tanh(0) = 0); a doubling
  # can: after the activation instead, the outputs differ by 2.1.
  model = _hf({"conv_kernel_size": 3})
  enc = _encoder_from_hf(model)
  _zero_dropouts(enc, model)
  enc.conv.dropout = _Double()
  model.encoder.conv.dropout = _TorchDouble()
  ids, mask = hf_parity.windows(_LENGTHS, 24, pad_id=0)
  want = _hf_train_states(model, ids, mask)
  np.testing.assert_allclose(
      _train_states(enc, ids, mask), want, atol=3e-5, rtol=0
  )


def test_deberta_remat_draws_new_masks():
  # Conv kernel 3 and every rate 0.1: each of the 10 dropouts (the
  # embeddings', the conv layer's and 4 per layer) draws a key at every
  # training call, inside the rematerialised layers too.
  enc = _encoder_from_hf(_hf({"conv_kernel_size": 3}), remat=True)
  nn_utils.attach_dropout_rngs(enc, nnx.Rngs(dropout=1))
  ids, mask = hf_parity.windows((16, 9), 16, pad_id=0)
  before = hf_parity.rng_counts(enc)
  first = _train_states(enc, ids, mask)
  second = _train_states(enc, ids, mask)
  after = {path: count + 2 for path, count in before.items()}
  assert len(before) == 10 and hf_parity.rng_counts(enc) == after
  assert np.abs(first - second).max() > 1e-3
  # Evaluation repeats and draws no key.
  np.testing.assert_array_equal(
      hf_parity.jax_states(enc, ids, mask), hf_parity.jax_states(enc, ids, mask)
  )
  assert hf_parity.rng_counts(enc) == after


@pytest.mark.parametrize("share", [True, False])
def test_deberta_lora_matches_peft(share):
  model = _hf({"share_att_key": share})
  ids, mask = hf_parity.windows(_LENGTHS, 24, pad_id=0)
  enc = _encoder_from_hf(model)
  peft_model = hf_parity.peft_wrap(model, _TARGETS, seed=1).eval()
  lora.attach_training_modules(
      enc, _TARGETS, lora.LoraConfig(), rngs=nnx.Rngs(0)
  )
  hf_parity.copy_peft_lora(
      peft_model,
      enc,
      {
          f"encoder.layer.{i}.attention.self.{t}": ("layers", i, "attention", t)
          for i in (0, 1)
          for t in _TARGETS
      },
  )
  adapters = [
      path
      for path, node in nnx.iter_graph(enc)
      if isinstance(node, lora.LoraAdapter)
  ]
  # As PEFT's suffix match: never pos_query_proj, pos_key_proj or key_proj.
  assert len(adapters) == 4 and {path[-1] for path in adapters} == set(_TARGETS)
  want = hf_parity.hf_states(peft_model, ids, mask)
  np.testing.assert_allclose(
      hf_parity.jax_states(enc, ids, mask), want, atol=2e-5, rtol=0
  )
  if share:
    # Negative control, eager: query_proj's adapter left out of its call on
    # the [2S, D] relative table, the only 2-D input an adapter gets.
    call = lora.LoraAdapter.__call__

    def without_table_adapter(self, x, *, deterministic):
      if x.ndim == 2:
        return self.base(x)
      return call(self, x, deterministic=deterministic)

    with mock.patch.object(lora.LoraAdapter, "__call__", without_table_adapter):
      with precision.default_matmul_precision(enc.policy):
        patched = enc(jnp.asarray(ids), jnp.asarray(mask), deterministic=True)
    assert np.abs(np.asarray(patched) - want).max() > 0.1


def test_deberta_dropout_inventory_with_adapters():
  # The hidden dropout at 0.15, so that the adapters' 0.1 stands apart.
  model = _hf({
      "conv_kernel_size": 3,
      "hidden_dropout_prob": 0.15,
      "attention_probs_dropout_prob": 0.2,
  })
  enc = _encoder_from_hf(model)
  lora.attach_training_modules(
      enc, _TARGETS, lora.LoraConfig(), rngs=nnx.Rngs(0)
  )
  peft_model = hf_parity.peft_wrap(model, _TARGETS, seed=1).train()
  ids, mask = hf_parity.windows(_LENGTHS, 24, pad_id=0)
  with hf_parity.nnx_dropout_calls() as jax_calls:
    enc(jnp.asarray(ids), jnp.asarray(mask), deterministic=False)
  with hf_parity.torch_dropout_calls() as hf_calls:
    hf_parity.hf_states(peft_model, ids, mask)
  # PEFT sees the table call as (1, 16, 64).
  assert (
      collections.Counter(jax_calls)
      == collections.Counter(
          (p, s[1:] if s[0] == 1 else s) for p, s in hf_calls
      )
      == {
          (0.15, (4, 24, 64)): 6,
          (0.15, (16, 64)): 2,
          (0.2, (4, 4, 24, 24)): 2,
          (0.1, (4, 24, 64)): 4,
          # query_proj's adapter on the [2S, D] table: a second, independent
          # draw per layer.
          (0.1, (16, 64)): 2,
      }
  )


def test_deberta_bf16_deviation_recorded(tmp_path_factory, record_property):
  # The deviation is recorded; bfloat16 stays the default.
  path = str(
      tiny_hf.make_checkpoint("deberta-v2", tmp_path_factory.mktemp("ckpt"))
  )
  ids, mask = hf_parity.windows((40, 25, 3), 40, pad_id=0)
  fp32_out, bf16_out = (
      hf_parity.jax_states(
          dv2.load_pretrained(path, lora=None, rngs=nnx.Rngs(0), policy=policy),
          ids,
          mask,
      )
      for policy in (precision.FP32, precision.BF16)
  )
  # The relative L2 distance at position 0, the encoders' readout.
  h32, h16 = fp32_out[:, 0], bf16_out[:, 0]
  deviation = float(
      np.max(np.linalg.norm(h16 - h32, axis=-1) / np.linalg.norm(h32, axis=-1))
  )
  record_property("bf16_rel_l2", deviation)
  assert np.isfinite(bf16_out).all() and deviation < 5e-2


def test_tiny_deberta_exercises_the_relative_table():
  # The checkpoint that test_family_trains_few_steps[deberta-v2] trains.
  cfg = tiny_hf.tiny_config("deberta-v2")
  assert (
      cfg.relative_attention
      and cfg.share_att_key
      and cfg.position_buckets > 0
      and not cfg.position_biased_input
  )
  assert cfg.pos_att_type == ["p2c", "c2p"] and cfg.norm_rel_ebd == "layer_norm"


@pytest.mark.real_ckpt
# The tokenizer SICE uses, converted from sentencepiece, warns that it has no
# byte fallback; on these plans its ids are the sentencepiece tokenizer's,
# none of them unknown.
@pytest.mark.filterwarnings(
    "ignore:The sentencepiece tokenizer that you are converting:UserWarning"
)
def test_deberta_v3_small_matches_hf(record_property):
  model_id = "microsoft/deberta-v3-small"
  tokenizer = handoff.load_tokenizer(model_id)
  # Rows 0, 40, ..., 160, after the header.
  with open(_TPCH_PLANS, newline="", encoding="utf-8") as f:
    texts = [
        json.dumps(json.loads(row[1]))
        for row in itertools.islice(csv.reader(f), 1, 162, 40)
    ]
  windows = [
      window
      for text in texts
      for window in data.split_windows(
          np.asarray(tokenizer.encode(text, add_special_tokens=True)), 512, 409
      )
  ][:6]
  ids = np.full(
      (len(windows), max(map(len, windows))), tokenizer.pad_token_id, np.int32
  )
  mask = np.zeros_like(ids)
  for row, window in enumerate(windows):
    ids[row, : len(window)] = window
    mask[row, : len(window)] = 1
  want = hf_parity.hf_states(hf_parity.hf_model(model_id), ids, mask)
  fp32_out, bf16_out = (
      hf_parity.jax_states(
          dv2.load_pretrained(
              model_id, lora=None, rngs=nnx.Rngs(0), policy=policy
          ),
          ids,
          mask,
      )
      for policy in (precision.FP32, precision.BF16)
  )
  real = mask.astype(bool)

  def rel(got: np.ndarray) -> float:
    """The relative L2 distance to Hugging Face's states on real tokens."""
    return float(
        np.linalg.norm((got - want)[real]) / np.linalg.norm(want[real])
    )

  rel_fp32, rel_bf16 = rel(fp32_out), rel(bf16_out)
  got0, want0 = bf16_out[:, 0], want[:, 0]
  cos0 = float(
      np.min(
          np.sum(got0 * want0, axis=-1)
          / (np.linalg.norm(got0, axis=-1) * np.linalg.norm(want0, axis=-1))
      )
  )
  assert rel_fp32 <= 1e-5 and np.abs(fp32_out - want)[real].max() <= 2e-4
  record_property("bf16_rel_l2", rel_bf16)
  record_property("bf16_pos0_min_cosine", cos0)
  assert rel_bf16 <= 3e-2 and cos0 >= 0.999
