# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""ModernBERT (`modernbert.py`, based on Google's Tunix) against HF and PEFT.

At float32 on CPU, on tiny checkpoints with strong weights (the `ckpt`
fixture, `tiny_hf`). As a RoPE model, ModernBERT's hidden states compare per
token by relative L2 distance, against Hugging Face's eager and SDPA
attention, on windows longer than the local layers' band, padded with id 0
or 4. The tests cover the configuration (`norm_eps`, the local RoPE theta and
the guards), splash attention against dense attention (slow), the fused `Wqkv`
adapter against PEFT's, the dropout sites in training mode, new dropout masks
at every training step under remat (the family's default), and the Hub's
layout (a `model.` prefix and the MLM head). Opt-in (`real_ckpt`):
answerdotai/ModernBERT-base at position 0.
"""

from __future__ import annotations

import collections
import functools
import pathlib

from flax import nnx
import jax
import numpy as np
import pytest
from safetensors import numpy as safetensors_numpy
import transformers

from hf_parity import assert_matches_hf
from hf_parity import copy_peft_lora
from hf_parity import hf_dropout_calls
from hf_parity import hf_model
from hf_parity import jax_dropout_calls
from hf_parity import jax_states
from hf_parity import peft_wrap
from hf_parity import per_token_rel_l2
from hf_parity import plan_windows
from hf_parity import position0_rel
from hf_parity import rng_counts
from hf_parity import train_step
from hf_parity import windows
from sice_tpu import attention
from sice_tpu import handoff
from sice_tpu import lora
from sice_tpu import modernbert
from sice_tpu import precision
import tiny_hf

# Layers 0 and 3 attend globally, 1 and 2 within the band 8 = 16 // 2.
_FOUR = dict(num_hidden_layers=4, global_attn_every_n_layers=3)


def _load(
    path: str | pathlib.Path,
    lora_config: lora.LoraConfig | None = None,
    remat: bool = False,
) -> modernbert.ModernBertEncoder:
  """`modernbert.load_pretrained` at float32, adapters given `lora_config`."""
  return modernbert.load_pretrained(
      str(path),
      lora=lora_config,
      rngs=nnx.Rngs(0),
      policy=precision.FP32,
      remat=remat,
  )


def _train(enc: modernbert.ModernBertEncoder, ids, mask) -> np.ndarray:
  """The hidden states of one jitted training step (`train_step`)."""
  return np.asarray(train_step(enc, ids, mask)[0])


def test_modernbert_config():  # norm_eps from the config, not a default
  cfg = tiny_hf.tiny_config(
      "modernbert", norm_eps=1e-6, local_rope_theta=None
  ).to_dict()
  c = modernbert.ModernBertConfig.from_hf_config(cfg)
  assert (c.norm_eps, c.global_rope_theta, c.local_rope_theta) == (
      1e-6,
      160000.0,
      160000.0,
  )
  for field, value in [
      ("attention_bias", True),
      ("mlp_bias", True),
      ("norm_bias", True),
      ("rope_scaling", {"rope_type": "linear", "factor": 2.0}),
  ]:
    with pytest.raises(NotImplementedError, match=field):
      modernbert.ModernBertConfig.from_hf_config({**cfg, field: value})


def test_modernbert_activation_and_sharding_guards(ckpt):
  cfg = tiny_hf.tiny_config("modernbert").to_dict()
  with pytest.raises(NotImplementedError, match="hidden_activation"):
    modernbert.ModernBertConfig.from_hf_config(
        {**cfg, "hidden_activation": "tanh"}
    )
  with pytest.raises(ValueError, match="--tpu_shard_weights"):
    modernbert.load_pretrained(
        str(ckpt("modernbert")),
        lora=None,
        rngs=nnx.Rngs(0),
        policy=precision.FP32,
        shard_weights=True,
    )


def test_modernbert_mesh_reaches_attention(ckpt):
  mesh = jax.make_mesh((1, 1), ("fsdp", "tp"))
  enc = modernbert.load_pretrained(
      str(ckpt("modernbert")),
      lora=lora.LoraConfig(),
      rngs=nnx.Rngs(0),
      policy=precision.FP32,
      mesh=mesh,
  )
  # attention.attend runs splash per device on it.
  assert all(layer.attn.mesh is mesh for layer in enc.layers)
  leaves = jax.tree.leaves(nnx.state(enc))
  assert leaves and all(
      leaf.sharding.mesh == mesh and leaf.sharding.is_fully_replicated
      for leaf in leaves
  )


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
# 4: a non-zero pad id, as ModernBERT-base's 50283.
@pytest.mark.parametrize("pad_id", [0, 4])
def test_modernbert_matches_hf(ckpt, attn, pad_id):
  path = ckpt("modernbert", **_FOUR)
  enc = _load(path)
  assert_matches_hf(
      enc,
      hf_model(path, attn=attn),
      *windows([40, 29, 7, 0], 40, pad_id=pad_id),  # T 40 > window 16
      token_rel=2e-5,
  )
  assert (
      enc.config.hidden_size
      == handoff.output_width(transformers.AutoConfig.from_pretrained(path))
      == 64
  )


@pytest.mark.slow
def test_modernbert_splash_matches_dense(ckpt, monkeypatch):
  enc, attend, (ids, mask) = (
      _load(ckpt("modernbert", **_FOUR)),
      attention.attend,
      windows([128, 77, 0], 128, pad_id=0),
  )
  out = {}
  # T a multiple of the 128 block; jax_states retraces each time.
  for impl in ("dense", "splash"):
    monkeypatch.setattr(
        attention,
        "attend",
        functools.partial(attend, impl=impl, interpret=True),
    )
    out[impl] = jax_states(enc, ids, mask)
  # Per token, the RoPE families' criterion. Per element, atol 1e-5 is below
  # float32 rounding here (four layers of strong weights; the residual stream
  # reaches |x| 40): dense is 1.3e-5 from the float64 answer, so that check
  # would fail even an exact splash (this splash: 1.4e-5 from it, 1.1e-5 from
  # dense at one element; Hugging Face's float32: 2.2e-5). Per token they
  # differ by 3e-6; a band one token off moves every token by more than 0.04,
  # attended padding every token of the padded window by more than 0.2.
  assert per_token_rel_l2(out["splash"], out["dense"], mask).max() <= 1e-5


def test_modernbert_lora_matches_peft(ckpt):
  path = ckpt("modernbert")
  # A quarter of peft_wrap's B (b_scale, a power of two: the float32 copy
  # stays exact), as for MobileBERT. At full size 2e-5 is below float32
  # rounding: the float64 answer itself (this encoder's and PEFT's agree to
  # 2e-14) is 2.8e-5 from PEFT's float32 at one token, this encoder's float32
  # 2.3e-5. At a quarter the adapters still move every token by more than
  # 0.6 (relative L2), and a wrong alpha (16) leaves more than 0.4.
  peft_model, enc = (
      peft_wrap(hf_model(path), ("Wqkv",), seed=1, b_scale=0.25),
      _load(path, lora.LoraConfig()),
  )
  copy_peft_lora(
      peft_model,
      enc,
      {
          f"layers.{i}.attn.Wqkv": ("layers", i, "attn", "Wqkv")
          for i in range(2)
      },
  )
  # One adapter; B spans q, k and v.
  assert enc.layers[0].attn.Wqkv.lora_b.shape == (8, 192)
  assert_matches_hf(
      enc, peft_model, *windows([40, 29, 0], 40, pad_id=0), token_rel=2e-5
  )


def test_modernbert_dropout_inventory_matches_hf(ckpt):
  path = ckpt(
      "modernbert",
      intermediate_size=128,
      embedding_dropout=0.15,
      attention_dropout=0.25,
      mlp_dropout=0.35,
  )
  ids, mask = windows([16, 9, 3], 16, pad_id=0)
  hf_calls = hf_dropout_calls(
      peft_wrap(hf_model(path), ("Wqkv",), seed=1), ids, mask
  )
  assert (
      jax_dropout_calls(_load(path, lora.LoraConfig()), ids, mask)
      == hf_calls
      == collections.Counter({
          # The embeddings; the Wqkv adapter's input.
          (0.15, (3, 16, 64)): 1,
          (0.1, (3, 16, 64)): 2,
          # The probabilities (inside attention.attend); after Wo.
          (0.25, (3, 4, 16, 16)): 2,
          (0.25, (3, 16, 64)): 2,
          # The MLP, between act(input) * gate and Wo.
          (0.35, (3, 16, 128)): 2,
      })
  )


def test_modernbert_remat_draws_new_masks(ckpt):
  path = ckpt(
      "modernbert",
      embedding_dropout=0.1,
      attention_dropout=0.1,
      mlp_dropout=0.1,
  )
  # remat: the family default.
  enc, (ids, mask) = (
      _load(path, lora.LoraConfig(), remat=True),
      windows([16, 9], 16, pad_id=0),
  )
  before = rng_counts(enc)
  # Jitted forwards, deterministic=False.
  a, b = _train(enc, ids, mask), _train(enc, ids, mask)
  assert not np.allclose(a, b) and {
      p: c - before[p] for p, c in rng_counts(enc).items()
  } == {p: 2 for p in before}
  np.testing.assert_array_equal(
      jax_states(enc, ids, mask), jax_states(enc, ids, mask)
  )


# The Hub's layout: ModernBertForMaskedLM's `model.` prefix, its head and the
# decoder's bias.
def test_modernbert_loads_masked_lm_layout(ckpt, tmp_path):
  src = ckpt("modernbert")
  tensors = {
      f"model.{name}": array
      for name, array in safetensors_numpy.load_file(
          src / "model.safetensors"
      ).items()
  }
  head = {
      "head.dense.weight": np.zeros((64, 64), np.float32),
      "head.norm.weight": np.ones(64, np.float32),
      "decoder.bias": np.zeros(128, np.float32),
  }
  safetensors_numpy.save_file(
      {**tensors, **head}, str(tmp_path / "model.safetensors")
  )
  (tmp_path / "config.json").write_bytes((src / "config.json").read_bytes())
  ids, mask = windows([40, 21], 40, pad_id=0)
  np.testing.assert_array_equal(
      jax_states(_load(tmp_path), ids, mask), jax_states(_load(src), ids, mask)
  )
  safetensors_numpy.save_file(
      {**tensors, "model.layers.0.attn.extra.weight": np.zeros(1, np.float32)},
      str(tmp_path / "model.safetensors"),
  )
  with pytest.raises(ValueError, match="extra.weight"):  # strict: named
    _load(tmp_path)


@pytest.mark.real_ckpt
def test_modernbert_base_matches_hf(record_property):
  # One window per plan (L 8192): T 982, which attention.attend runs dense.
  i = "answerdotai/ModernBERT-base"
  error = position0_rel(_load(i), hf_model(i, attn="sdpa"), *plan_windows(i))
  record_property("position0_rel", error)
  assert error <= 1e-4
