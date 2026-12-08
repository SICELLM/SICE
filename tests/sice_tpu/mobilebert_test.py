# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""MobileBERT (`mobilebert.py`, based on Google's Tunix) against HF and PEFT.

At float32 on CPU, on tiny checkpoints with strong weights (the `ckpt`
fixture, `tiny_hf`), against Hugging Face in float64: NoNorm bounds no
activation, so the hidden states compare per token by relative L2 distance.
The tests cover the hidden states on the real tokens of right-padded windows
(remat off and on), the configuration's guards, the position table's limit
and the refusal to split the weights, the LoRA adapters against PEFT's, the
dropout sites in training mode, new dropout masks at every training step
under remat, the Hub's layout (`pytorch_model.bin`, a `mobilebert.` prefix
and a pretraining head) and bfloat16's deviation from float32, which is
recorded. Opt-in (`real_ckpt`): google/mobilebert-uncased at position 0.
"""

from __future__ import annotations

import collections
import pathlib
import shutil

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np
import pytest
from safetensors import numpy as safetensors_numpy
import torch
import transformers

from hf_parity import assert_matches_hf
from hf_parity import copy_peft_lora
from hf_parity import hf_dropout_calls
from hf_parity import hf_model
from hf_parity import hf_states
from hf_parity import jax_dropout_calls
from hf_parity import jax_states
from hf_parity import peft_wrap
from hf_parity import plan_windows
from hf_parity import randomize_lora_b
from hf_parity import rng_counts
from hf_parity import train_step
from hf_parity import windows
from sice_tpu import handoff
from sice_tpu import lora
from sice_tpu import mobilebert
from sice_tpu import precision
import tiny_hf

# HF in float64 (NoNorm: activations unbounded).
_FP64 = dict(dtype=torch.float64)
# PEFT's adapted modules (HF names) to the paths of their JAX adapters.
_LORA_PATHS = {
    f"encoder.layer.{i}.attention.self.{hf}": ("layers", i, "attn", jx)
    for i in range(2)
    for hf, jx in (("query", "q_proj"), ("value", "v_proj"))
}


def _load(
    path: str | pathlib.Path,
    lora_config: lora.LoraConfig | None = None,
    policy: precision.Policy = precision.FP32,
    remat: bool = False,
) -> mobilebert.MobileBertEncoder:
  """`mobilebert.load_pretrained`, its adapters given `lora_config`."""
  return mobilebert.load_pretrained(
      str(path), lora=lora_config, rngs=nnx.Rngs(0), policy=policy, remat=remat
  )


def _rel(a: np.ndarray, b: np.ndarray) -> float:
  """The largest relative L2 distance |a - b|_2 / |b|_2 over the rows."""
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  rows = np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)
  return float(rows.max())


def _unit(x: np.ndarray) -> np.ndarray:
  """The rows of `x` divided by their L2 norms, in float64."""
  x = np.asarray(x, np.float64)
  return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.mark.parametrize("remat", [False, True])
def test_mobilebert_matches_hf(ckpt, remat):
  path = ckpt("mobilebert", num_feedforward_networks=2)
  enc = _load(path, remat=remat)
  assert_matches_hf(
      enc,
      hf_model(path, **_FP64),
      *windows([64, 37, 5, 0], 64, pad_id=0),
      token_rel=2e-5,
  )
  assert (
      enc.config.hidden_size
      == handoff.output_width(transformers.AutoConfig.from_pretrained(path))
      == 64
  )


@pytest.mark.parametrize(
    "field, value",
    [
        ("normalization_type", "layer_norm"),
        ("use_bottleneck", False),
        ("key_query_shared_bottleneck", False),
        ("use_bottleneck_attention", True),
        ("trigram_input", False),
        ("hidden_act", "tanh"),
    ],
)
def test_mobilebert_config_guards(field, value):
  with pytest.raises(NotImplementedError, match=field):
    mobilebert.MobileBertConfig.from_hf_config(
        {**tiny_hf.tiny_config("mobilebert").to_dict(), field: value}
    )


def test_mobilebert_position_and_sharding_guards(ckpt):
  path = ckpt("mobilebert", max_position_embeddings=32)
  enc = _load(path)
  ids, mask = windows([10], 33, pad_id=0)
  with pytest.raises(ValueError, match="max_position_embeddings=32"):
    jax_states(enc, ids, mask)
  assert jax_states(enc, ids[:, :32], mask[:, :32]).shape == (1, 32, 64)
  with pytest.raises(ValueError, match="--tpu_shard_weights"):
    mobilebert.load_pretrained(
        str(path),
        lora=None,
        rngs=nnx.Rngs(0),
        policy=precision.FP32,
        shard_weights=True,
    )


def test_mobilebert_lora_matches_peft(ckpt):
  path = ckpt(
      "mobilebert", num_feedforward_networks=2, intra_bottleneck_size=32
  )
  # A quarter of peft_wrap's B (b_scale, a power of two: the float32 copy
  # stays exact), so that the update 4 B A (standard deviation 0.12)
  # perturbs the base weights (0.2). At full size (0.46) it dominates them,
  # and one token then amplifies rounding: neither Hugging Face's float32
  # forward (2.7e-5 away) nor this one (5.4e-5) is within 2e-5 of float64
  # there, though this encoder run in float64 is 4e-14 from PEFT's. At a
  # quarter the adapters still move every token by more than 0.28 (relative
  # L2), and a wrong alpha (16) leaves more than 0.13.
  peft_model, enc = (
      peft_wrap(
          hf_model(path, **_FP64), ("query", "value"), seed=1, b_scale=0.25
      ),
      _load(path, lora.LoraConfig()),
  )
  copy_peft_lora(peft_model, enc, _LORA_PATHS)
  # q 32 -> 32 and v 64 -> 32 per layer, as PEFT.
  assert (
      sum(x.size for x in jax.tree.leaves(nnx.state(enc, nnx.LoRAParam)))
      == 2560
  )
  assert_matches_hf(
      enc, peft_model, *windows([64, 37, 0], 64, pad_id=0), token_rel=2e-5
  )


def test_mobilebert_dropout_inventory_matches_hf(ckpt):
  path = ckpt(
      "mobilebert",
      num_feedforward_networks=2,
      embedding_size=32,
      intra_bottleneck_size=32,
      hidden_dropout_prob=0.15,
      attention_probs_dropout_prob=0.25,
  )
  ids, mask = windows([16, 9, 3], 16, pad_id=0)
  hf_calls = hf_dropout_calls(
      peft_wrap(hf_model(path), ("query", "value"), seed=1), ids, mask
  )
  assert (
      jax_dropout_calls(_load(path, lora.LoraConfig()), ids, mask)
      == hf_calls
      == collections.Counter({
          # The embeddings and each output bottleneck; the probabilities.
          (0.15, (3, 16, 64)): 3,
          (0.25, (3, 4, 16, 16)): 2,
          # The q_proj adapter (shared bottleneck); the v_proj adapter
          # (layer input).
          (0.1, (3, 16, 32)): 2,
          (0.1, (3, 16, 64)): 2,
      })
  )


def test_mobilebert_remat_draws_new_masks(ckpt):  # --tpu_remat on
  # Every dropout rate above 0, so that every site draws.
  path = ckpt(
      "mobilebert",
      num_feedforward_networks=2,
      hidden_dropout_prob=0.15,
      attention_probs_dropout_prob=0.25,
  )
  enc, (ids, mask) = (
      _load(path, lora.LoraConfig(), remat=True),
      windows([16, 9], 16, pad_id=0),
  )
  randomize_lora_b(enc, seed=1)
  before = rng_counts(enc)
  (out1, grads), (out2, _) = (
      train_step(enc, ids, mask),
      train_step(enc, ids, mask),
  )
  assert float(jnp.abs(out1 - out2).max()) > 1e-3 and rng_counts(enc) == {
      k: v + 2 for k, v in before.items()
  }
  assert all(np.all(np.isfinite(g)) for g in jax.tree.leaves(grads))
  np.testing.assert_array_equal(
      jax_states(enc, ids, mask), jax_states(enc, ids, mask)
  )


# The hub's layout: pytorch_model.bin only, the mobilebert. prefix, a cls.
# head.
def test_mobilebert_loads_bin(ckpt, tmp_path):
  src = ckpt("mobilebert", num_feedforward_networks=2)
  tensors = {
      f"mobilebert.{k}": torch.from_numpy(v)
      for k, v in safetensors_numpy.load_file(
          src / "model.safetensors"
      ).items()
  }
  torch.save(
      {**tensors, "cls.predictions.bias": torch.zeros(128)},
      tmp_path / "pytorch_model.bin",
  )
  shutil.copy(src / "config.json", tmp_path)
  ids, mask = windows([64, 20], 64, pad_id=0)
  np.testing.assert_array_equal(
      jax_states(_load(tmp_path), ids, mask), jax_states(_load(src), ids, mask)
  )
  torch.save(
      {**tensors, "mobilebert.encoder.layer.0.extra.weight": torch.zeros(1)},
      tmp_path / "pytorch_model.bin",
  )
  with pytest.raises(ValueError, match="extra.weight"):  # strict: named
    _load(tmp_path)


def test_mobilebert_bf16_deviation_recorded(ckpt, record_property):
  """Records bfloat16's deviation from float32 at position 0.

  `_rel` is the largest relative L2 distance over the windows' position-0
  states, `_unit` divides each by its L2 norm. A measurement, not a parity
  bar: on this checkpoint the deviation measured 2.8e-2, and 2.5e-2
  normalised, under which the bound 5e-2 leaves room; it catches a
  regression.
  """
  path, (ids, mask) = (
      ckpt("mobilebert", num_feedforward_networks=2),
      windows([64, 37], 64, pad_id=0),
  )
  h32, h16 = (
      jax_states(_load(path, policy=p), ids, mask)[:, 0]
      for p in (precision.FP32, precision.BF16)
  )
  record_property("bf16_rel_l2", _rel(h16, h32))
  normalised = _rel(_unit(h16), _unit(h32))
  record_property("bf16_rel_l2_normalised", normalised)
  assert np.isfinite(h16).all() and normalised < 5e-2


@pytest.mark.real_ckpt
def test_mobilebert_uncased_matches_hf(record_property):
  # .bin only: torch reads it on both sides.
  i = "google/mobilebert-uncased"
  ids, mask = plan_windows(i)
  ref = hf_states(hf_model(i), ids, mask)[:, 0]
  h32, h16 = (
      jax_states(_load(i, policy=p), ids, mask)[:, 0]
      for p in (precision.FP32, precision.BF16)
  )
  record_property("bf16_rel_l2_normalised", _rel(_unit(h16), _unit(ref)))
  assert _rel(h32, ref) <= 1e-4 and _rel(_unit(h16), _unit(ref)) < 5e-2
