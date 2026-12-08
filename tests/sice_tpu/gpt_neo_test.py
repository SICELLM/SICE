# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""GPT-Neo (`gpt_neo.py`, based on Google's Tunix) against HF and PEFT.

At float32 on CPU, on tiny checkpoints with strong weights (`tiny_hf`) whose
layer 0 attends globally and layer 1 locally, against Hugging Face's
`GPTNeoModel` in float64, given the positions the encoder uses
(`hf_parity.hf_decoder_states`). The tests cover the hidden states on the
real tokens of right- and left-padded windows with a local band that binds,
beside a fully padded window that must stay finite, and a control with the
same weights but no binding band, which must not match; the configuration's
guards; the LoRA adapters on `q_proj` and `v_proj` against PEFT's; the
dropout sites in training mode against HF+PEFT's; new dropout masks at every
training step under remat; the attention buffers of older checkpoints, which
the load ignores; and, on 4 CPU devices, the frozen weights split over
`fsdp` (slow). Opt-in (`real_ckpt`): EleutherAI/gpt-neo-125m.
"""

from __future__ import annotations

import collections
import os
import pathlib
import shutil

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np
import pytest
from safetensors import numpy as safetensors_numpy

torch = pytest.importorskip("torch")

# pylint: disable=g-import-not-at-top
import hf_parity
from sice_tpu import families
from sice_tpu import gpt_neo
from sice_tpu import loader
from sice_tpu import lora
from sice_tpu import precision
import tiny_hf
# pylint: enable=g-import-not-at-top

# The tiny configuration's dropout rates are 0, at which a dropout draws no
# key: the tests that count the sites set them above 0.
_DROPOUTS = {
    "embed_dropout": 0.11,
    "attention_dropout": 0.12,
    "resid_dropout": 0.13,
}
# PEFT's adapted modules (names in `GPTNeoModel`) to the paths of their JAX
# adapters.
_LORA_PATHS = {
    f"h.{i}.attn.attention.{t}": ("layers", i, "attn", t)
    for i in range(2)
    for t in ("q_proj", "v_proj")
}


def _checkpoint(
    tmp_path_factory: pytest.TempPathFactory, **overrides
) -> pathlib.Path:
  """A tiny GPT-Neo checkpoint (seed 0) in a directory of its own."""
  return tiny_hf.make_checkpoint(
      "gpt_neo", tmp_path_factory.mktemp("ckpt"), overrides=overrides
  )


def _encoder(
    ckpt: str | os.PathLike[str],
    lora_config: lora.LoraConfig | None = None,
    **kw,
) -> gpt_neo.GptNeoEncoder:
  """`gpt_neo.load_pretrained` of a checkpoint at float32."""
  return gpt_neo.load_pretrained(
      str(ckpt),
      lora=lora_config,
      rngs=nnx.Rngs(0, dropout=1),
      policy=precision.FP32,
      **kw,
  )


def _batch(left: bool) -> tuple[np.ndarray, np.ndarray]:
  """Windows of 16, 9, 11 and 0 real tokens (T 16), padded on one side."""
  return hf_parity.decoder_batch((16, 9, 11, 0), 16, left=left)


def _weights(ckpt: pathlib.Path) -> dict[str, np.ndarray]:
  """A tiny checkpoint's tensors, under their checkpoint names."""
  return safetensors_numpy.load_file(str(ckpt / "model.safetensors"))


@pytest.mark.parametrize("left", [False, True], ids=["right", "left"])
def test_gpt_neo_matches_hf(tmp_path_factory, left):
  # Layer 1's band (3, 0) binds at T 16; at window_size 16 no band binds.
  ckpt = _checkpoint(tmp_path_factory, window_size=4)
  wide_ckpt = _checkpoint(tmp_path_factory, window_size=16)
  # The same seed and shapes give the same weights: only the band differs.
  weights, wide_weights = _weights(ckpt), _weights(wide_ckpt)
  assert weights.keys() == wide_weights.keys()
  assert all(np.array_equal(weights[k], wide_weights[k]) for k in weights)
  ids, mask = _batch(left)
  got = hf_parity.jax_states(_encoder(ckpt), ids, mask)
  wide = hf_parity.jax_states(_encoder(wide_ckpt), ids, mask)
  assert got.shape == (4, 16, 64) and np.all(np.isfinite(got))
  # Row 3 has no real token: Hugging Face gets rows 0-2.
  want = hf_parity.hf_decoder_states(str(ckpt), ids[:3], mask[:3])
  real = mask[:3] == 1
  assert np.abs(got[:3] - want)[real].max() <= 2e-5
  assert np.abs(wide[:3] - want)[real].max() > 1e-3


def test_gpt_neo_config_guards():
  cfg = tiny_hf.tiny_config("gpt_neo").to_dict()
  # Without attention_layers, the layers come from attention_types; without
  # intermediate_size, the MLP is 4 x hidden_size wide.
  parsed = gpt_neo.GptNeoConfig.from_hf_config(
      {k: v for k, v in cfg.items() if k != "attention_layers"}
      | {"intermediate_size": None}
  )
  assert parsed.attention_layers == ("global", "local")
  assert parsed.intermediate_size == 4 * 64
  with pytest.raises(NotImplementedError, match="activation_function"):
    gpt_neo.GptNeoConfig.from_hf_config(
        {**cfg, "activation_function": "quick_gelu"}
    )


def test_gpt_neo_refuses_other_configs_and_sharding_without_mesh(
    tmp_path_factory,
):
  cfg = tiny_hf.tiny_config("gpt_neo").to_dict()
  with pytest.raises(ValueError, match="model_type='gpt2'"):
    gpt_neo.GptNeoConfig.from_hf_config(tiny_hf.tiny_config("gpt2").to_dict())
  with pytest.raises(ValueError, match="3 attention_layers for 2 layers"):
    gpt_neo.GptNeoConfig.from_hf_config(
        {**cfg, "attention_layers": ["global", "local", "global"]}
    )
  with pytest.raises(ValueError, match="'sparse'"):
    gpt_neo.GptNeoConfig.from_hf_config(
        {**cfg, "attention_layers": ["global", "sparse"]}
    )
  ckpt = _checkpoint(tmp_path_factory)
  with pytest.raises(ValueError, match="needs a mesh"):
    _encoder(ckpt, shard_weights=True)
  # One token more than the position table's rows (128): JAX would clamp the
  # gather of the last position.
  enc = _encoder(ckpt)
  ones = jnp.ones((1, enc.config.max_position_embeddings + 1), jnp.int32)
  with pytest.raises(ValueError, match="max_position_embeddings"):
    enc(ones, ones, deterministic=True)


def test_gpt_neo_lora_matches_peft(tmp_path_factory):
  ckpt = _checkpoint(tmp_path_factory, window_size=4)
  # A quarter of peft_wrap's B (b_scale, a power of two: the float32 copy
  # stays exact), so that the update 4 B A (standard deviation 0.11)
  # perturbs the base weights (0.2). At full size (0.45) it dominates them,
  # and float32 rounding alone puts both float32 forwards about 2e-5 from
  # float64 (with q and k kept float64: Hugging Face's 1.9e-5, this one's
  # 2.1e-5); adapter seeds 1 and 4 then miss 2e-5. At a quarter, seeds 1 to
  # 5 stay within 1.2e-5, and a wrong alpha (16) or a bypassed q_proj or
  # v_proj adapter misses by 2.2 to 3.5.
  peft_model = hf_parity.peft_wrap(
      hf_parity.hf_model(str(ckpt), dtype=torch.float64),
      ("q_proj", "v_proj"),
      seed=1,
      b_scale=0.25,
  )
  enc = _encoder(ckpt, lora.LoraConfig())
  hf_parity.copy_peft_lora(peft_model, enc, _LORA_PATHS)
  assert (
      {p[-1] for p, n in nnx.iter_graph(enc) if isinstance(n, lora.LoraAdapter)}
      == set(families.family_for("gpt_neo", str(ckpt)).lora_targets)
      == {"q_proj", "v_proj"}
  )
  ids, mask = _batch(left=False)
  got = hf_parity.jax_states(enc, ids, mask)  # evaluation
  want = hf_parity.hf_decoder_states(peft_model, ids[:3], mask[:3])
  assert np.abs(got[:3] - want)[mask[:3] == 1].max() <= 2e-5


def test_gpt_neo_dropout_inventory_matches_hf(tmp_path_factory):
  ckpt = _checkpoint(tmp_path_factory, **_DROPOUTS)
  ids, mask = hf_parity.decoder_batch((16, 9), 16, left=False)
  peft_model = hf_parity.peft_wrap(
      hf_parity.hf_model(str(ckpt), dtype=torch.float64),
      ("q_proj", "v_proj"),
      seed=1,
  )
  hf = hf_parity.hf_dropout_calls(peft_model, ids, mask)
  jx = hf_parity.jax_dropout_calls(
      _encoder(ckpt, lora.LoraConfig(), remat=True), ids, mask
  )
  # The embeddings; 2 x the probabilities; 2 x (after out_proj, after
  # c_proj); 2 x the inputs of the q and v adapters.
  assert (
      hf
      == jx
      == collections.Counter({
          (0.11, (2, 16, 64)): 1,
          (0.12, (2, 4, 16, 16)): 2,
          (0.13, (2, 16, 64)): 4,
          (0.1, (2, 16, 64)): 4,
      })
  )


def test_gpt_neo_remat_draws_new_masks(tmp_path_factory):  # --tpu_remat on
  enc = _encoder(
      _checkpoint(tmp_path_factory, **_DROPOUTS),
      lora.LoraConfig(),
      remat=True,
  )
  # With B = 0 the adapters' masks would not show.
  hf_parity.randomize_lora_b(enc, seed=1)
  ids, mask = hf_parity.decoder_batch((16, 9), 16, left=False)
  before = hf_parity.rng_counts(enc)
  # The embeddings' stream, 3 per layer and the 4 adapters'.
  assert len(before) == 11
  (out1, grads), (out2, _) = (
      hf_parity.train_step(enc, ids, mask),
      hf_parity.train_step(enc, ids, mask),
  )
  assert float(jnp.abs(out1 - out2).max()) > 1e-3
  assert hf_parity.rng_counts(enc) == {k: v + 2 for k, v in before.items()}
  assert all(np.all(np.isfinite(g)) for g in jax.tree.leaves(grads))
  eval1, eval2 = (hf_parity.jax_states(enc, ids, mask) for _ in range(2))
  np.testing.assert_array_equal(eval1, eval2)


def test_gpt_neo_ignores_attention_buffers(tmp_path_factory):
  ckpt = _checkpoint(tmp_path_factory)
  # The tiny checkpoint re-saved with the attention buffers of the Hub's
  # gpt-neo-125m safetensors: a causal mask (uint8; there, on the global
  # layers) and its fill value (there, on every layer).
  old = tmp_path_factory.mktemp("old") / ckpt.name
  shutil.copytree(ckpt, old)
  buffers = {}
  for i in (0, 1):
    prefix = f"transformer.h.{i}.attn.attention"
    buffers[f"{prefix}.bias"] = np.tril(np.ones((128, 128), np.uint8))[
        None, None
    ]
    buffers[f"{prefix}.masked_bias"] = np.array(-1e9, np.float32)
  safetensors_numpy.save_file(
      _weights(ckpt) | buffers,
      str(old / "model.safetensors"),
      metadata={"format": "pt"},
  )
  assert buffers.keys() <= loader.read_tensors(loader.resolve(str(old))).keys()
  x, m = (jnp.asarray(a, jnp.int32) for a in _batch(left=False))
  np.testing.assert_array_equal(
      _encoder(old)(x, m, deterministic=True),
      _encoder(ckpt)(x, m, deterministic=True),
  )
  assert all(
      gpt_neo.is_ignored(f"h.{i}.attn.attention.{n}")
      for i in (0, 1)
      for n in ("bias", "masked_bias")
  )
  assert gpt_neo.is_ignored("lm_head.weight")
  assert not gpt_neo.is_ignored("h.0.attn.attention.out_proj.bias")


@pytest.mark.slow
def test_gpt_neo_loads_sharded(tmp_path_factory):
  r = hf_parity.sharded_load_check(
      "gpt_neo", str(_checkpoint(tmp_path_factory)), devices=4
  )
  assert r["whole"] == [] and r["lora_split"] == []
  # Within the parity tolerance, 2e-5, not GPT-NeoX's 1e-5: the split
  # forward sums its partial products in another order, and GPT-Neo's
  # unscaled logits amplify the rounding. The two forwards are 1.2e-5 apart,
  # each within 8e-6 of a float64 one (split 4.9e-6, whole 7.9e-6; Hugging
  # Face's own float32 forward 8.6e-6). A shard on the wrong device or lost
  # moves the states by 2 to 4.
  assert r["max_abs_diff"] <= 2e-5
  assert {
      "embedder.input_embedding",
      "embedder.position_embedding",
      "layers.1.attn.q_proj.base.kernel",
      "layers.1.attn.out_proj.kernel",
      "layers.1.mlp.c_fc.kernel",
  } <= set(r["split"])


@pytest.mark.real_ckpt
def test_gpt_neo_125m_matches_hf():
  """gpt-neo-125m (float32 safetensors) against Hugging Face at float32.

  Its safetensors also hold attention buffers, which the load ignores: the
  global layers' causal masks (`bias`, uint8) and every layer's
  `masked_bias`. The plans' first window (989 tokens) exceeds the local
  layers' window of 256.
  """
  ids, mask = hf_parity.plan_windows("EleutherAI/gpt-neo-125m")
  want = hf_parity.hf_decoder_states(
      "EleutherAI/gpt-neo-125m", ids, mask, dtype=torch.float32
  )
  got = hf_parity.jax_states(_encoder("EleutherAI/gpt-neo-125m"), ids, mask)
  assert hf_parity.per_token_rel_l2(got, want, mask).max() <= 1e-4
