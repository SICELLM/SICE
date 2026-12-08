# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""GPT-NeoX (`gpt_neox.py`, based on Google's Tunix) against HF and PEFT.

At float32 on CPU, on tiny checkpoints with strong weights (`tiny_hf`),
against Hugging Face's `GPTNeoXModel` in float64, given the positions the
encoder uses (`hf_parity.hf_decoder_states`). The tests cover the hidden
states on the real tokens of right- and left-padded windows, for both
residual layouts, three rotary fractions and two RoPE bases, beside a fully
padded window that must stay finite; the configuration's guards; the strict
load, which ignores the LM head and the buffers of older checkpoints and
names any other tensor; the LoRA adapter on the whole fused
`query_key_value` projection against PEFT's; the dropout sites in training
mode against HF+PEFT's; new dropout masks at every training step under
remat; and, on 4 CPU devices, the frozen weights split over `fsdp` (slow).
Opt-in (`real_ckpt`): EleutherAI/pythia-14m.
"""

from __future__ import annotations

import collections
import os

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np
import pytest

torch = pytest.importorskip("torch")

# pylint: disable=g-import-not-at-top
import hf_parity
from sice_tpu import families
from sice_tpu import gpt_neox
from sice_tpu import loader
from sice_tpu import lora
from sice_tpu import precision
import tiny_hf
# pylint: enable=g-import-not-at-top

# The tiny configuration's dropout rates are 0, at which a dropout draws no
# key: the tests that count the sites set them above 0.
_DROPOUTS = {"attention_dropout": 0.11, "hidden_dropout": 0.13}
# PEFT's adapted modules (names in `GPTNeoXModel`) to the paths of their JAX
# adapters.
_LORA_PATHS = {
    f"layers.{i}.attention.query_key_value": (
        "layers", i, "attn", "query_key_value"
    )
    for i in range(2)
}


def _encoder(
    ckpt: str | os.PathLike[str],
    lora_config: lora.LoraConfig | None = None,
    **kw,
) -> gpt_neox.GptNeoXEncoder:
  """`gpt_neox.load_pretrained` of a checkpoint at float32."""
  return gpt_neox.load_pretrained(
      str(ckpt),
      lora=lora_config,
      rngs=nnx.Rngs(0, dropout=1),
      policy=precision.FP32,
      **kw,
  )


def _batch(left: bool) -> tuple[np.ndarray, np.ndarray]:
  """Windows of 16, 9, 11 and 0 real tokens (T 16), padded on one side."""
  return hf_parity.decoder_batch((16, 9, 11, 0), 16, left=left)


@pytest.mark.parametrize("left", [False, True], ids=["right", "left"])
@pytest.mark.parametrize(
    "overrides",
    [
        {
            "rotary_pct": 0.25,
            "use_parallel_residual": True,
            "rotary_emb_base": 10000,
        },
        {
            "rotary_pct": 1.0,
            "use_parallel_residual": False,
            "rotary_emb_base": 50000,
        },
        {
            "rotary_pct": 0.5,
            "use_parallel_residual": True,
            "rotary_emb_base": 50000,
        },
    ],
    ids=["quarter-parallel", "full-sequential", "half-parallel"],
)
def test_gpt_neox_matches_hf(tmp_path, overrides, left):
  ckpt = tiny_hf.make_checkpoint("gpt_neox", tmp_path, overrides=overrides)
  ids, mask = _batch(left)
  got = hf_parity.jax_states(_encoder(ckpt), ids, mask)
  assert got.shape == (4, 16, 64) and got.dtype == jnp.float32
  assert np.all(np.isfinite(got))
  # Row 3 has no real token: Hugging Face gets rows 0-2.
  want = hf_parity.hf_decoder_states(str(ckpt), ids[:3], mask[:3])
  assert np.abs(got[:3] - want)[mask[:3] == 1].max() <= 2e-5


def test_gpt_neox_config_guards():
  cfg = tiny_hf.tiny_config("gpt_neox").to_dict()
  # Hugging Face reads the base from rotary_emb_base, not rope_theta.
  assert (
      gpt_neox.GptNeoXConfig.from_hf_config(
          {**cfg, "rotary_emb_base": 10000, "rope_theta": 50000}
      ).rope_theta
      == 10000
  )
  for field, value in (
      ("attention_bias", False),
      ("rope_scaling", {"rope_type": "linear", "factor": 2.0}),
      ("hidden_act", "quick_gelu"),
  ):
    with pytest.raises(NotImplementedError, match=field):
      gpt_neox.GptNeoXConfig.from_hf_config({**cfg, field: value})


def test_gpt_neox_refuses_other_models_and_sharding_without_mesh(tmp_path):
  with pytest.raises(ValueError, match="model_type='gpt2'"):
    gpt_neox.GptNeoXConfig.from_hf_config(
        tiny_hf.tiny_config("gpt2").to_dict()
    )
  with pytest.raises(ValueError, match="needs a mesh"):
    _encoder(tiny_hf.make_checkpoint("gpt_neox", tmp_path), shard_weights=True)


def test_gpt_neox_ignores_head_and_buffers(tmp_path):
  files = loader.resolve(str(tiny_hf.make_checkpoint("gpt_neox", tmp_path)))
  config = gpt_neox.GptNeoXConfig.from_hf_config(files.config)
  tensors = {
      loader.canonical_name(name, gpt_neox.CHECKPOINT_PREFIXES): array
      for name, array in loader.read_tensors(files).items()
  }
  # The LM head, and the buffers that older checkpoints such as Pythia's
  # saved: the causal mask, its fill value and RoPE's inverse frequencies.
  extra = {
      "embed_out.weight": np.zeros((128, 64), np.float32),
      "layers.0.attention.bias": np.ones((1, 1, 128, 128), np.uint8),
      "layers.0.attention.masked_bias": np.array(-1e9, np.float32),
      "layers.1.attention.rotary_emb.inv_freq": np.ones(2, np.float32),
  }
  table = gpt_neox.name_table(config)

  def build() -> gpt_neox.GptNeoXEncoder:
    return loader.build_unsharded(
        lambda: gpt_neox.GptNeoXEncoder(config, rngs=nnx.Rngs(0))
    )

  built = build()
  # No adapter, no RNG state.
  assert all(
      type(v) is nnx.Param
      for _, v in nnx.iter_graph(built)
      if isinstance(v, nnx.Variable)
  )
  report = loader.load_strict(
      built,
      tensors | extra,
      table,
      ignore=gpt_neox.is_ignored,
      dtype=jnp.float32,
  )
  assert set(extra) <= set(report.ignored)
  with pytest.raises(ValueError, match=r"layers\.0\.attention\.dense\.extra"):
    loader.load_strict(
        build(),
        tensors | {"layers.0.attention.dense.extra": np.zeros(1)},
        table,
        ignore=gpt_neox.is_ignored,
        dtype=jnp.float32,
    )


def test_gpt_neox_lora_matches_peft(tmp_path):
  ckpt = tiny_hf.make_checkpoint("gpt_neox", tmp_path)
  peft_model = hf_parity.peft_wrap(
      hf_parity.hf_model(str(ckpt), dtype=torch.float64),
      ("query_key_value",),
      seed=1,
  )
  enc = _encoder(ckpt, lora.LoraConfig())
  hf_parity.copy_peft_lora(peft_model, enc, _LORA_PATHS)
  assert (
      {p[-1] for p, n in nnx.iter_graph(enc) if isinstance(n, lora.LoraAdapter)}
      == set(families.family_for("gpt_neox", str(ckpt)).lora_targets)
      == {"query_key_value"}
  )
  # B spans q, k and v.
  assert enc.layers[0].attn.query_key_value.lora_b[...].shape == (8, 3 * 64)
  ids, mask = _batch(left=False)
  got = hf_parity.jax_states(enc, ids, mask)  # evaluation
  want = hf_parity.hf_decoder_states(peft_model, ids[:3], mask[:3])
  assert np.abs(got[:3] - want)[mask[:3] == 1].max() <= 2e-5


def test_gpt_neox_dropout_inventory_matches_hf(tmp_path):
  ckpt = tiny_hf.make_checkpoint("gpt_neox", tmp_path, overrides=_DROPOUTS)
  ids, mask = hf_parity.decoder_batch((16, 9), 16, left=False)
  peft_model = hf_parity.peft_wrap(
      hf_parity.hf_model(str(ckpt), dtype=torch.float64),
      ("query_key_value",),
      seed=1,
  )
  hf = hf_parity.hf_dropout_calls(peft_model, ids, mask)
  jx = hf_parity.jax_dropout_calls(
      _encoder(ckpt, lora.LoraConfig(), remat=True), ids, mask
  )
  # The embeddings and 2 x (post-attention, post-MLP); 2 x the
  # probabilities; the 2 adapters' inputs.
  assert (
      hf
      == jx
      == collections.Counter({
          (0.13, (2, 16, 64)): 5,
          (0.11, (2, 4, 16, 16)): 2,
          (0.1, (2, 16, 64)): 2,
      })
  )


def test_gpt_neox_remat_draws_new_masks(tmp_path):  # --tpu_remat on
  enc = _encoder(
      tiny_hf.make_checkpoint("gpt_neox", tmp_path, overrides=_DROPOUTS),
      lora.LoraConfig(),
      remat=True,
  )
  # With B = 0 the adapters' masks would not show.
  hf_parity.randomize_lora_b(enc, seed=1)
  ids, mask = hf_parity.decoder_batch((16, 9), 16, left=False)
  before = hf_parity.rng_counts(enc)
  # The embeddings' stream, 3 per layer and the 2 adapters'.
  assert len(before) == 9
  (out1, grads), (out2, _) = (
      hf_parity.train_step(enc, ids, mask),
      hf_parity.train_step(enc, ids, mask),
  )
  assert float(jnp.abs(out1 - out2).max()) > 1e-3
  assert hf_parity.rng_counts(enc) == {k: v + 2 for k, v in before.items()}
  assert all(np.all(np.isfinite(g)) for g in jax.tree.leaves(grads))
  eval1, eval2 = (hf_parity.jax_states(enc, ids, mask) for _ in range(2))
  np.testing.assert_array_equal(eval1, eval2)


@pytest.mark.slow
def test_gpt_neox_loads_sharded(tmp_path):
  r = hf_parity.sharded_load_check(
      "gpt_neox", str(tiny_hf.make_checkpoint("gpt_neox", tmp_path)), devices=4
  )
  assert r["whole"] == [] and r["lora_split"] == []
  assert r["max_abs_diff"] <= 1e-5
  assert {
      "embedder.input_embedding",
      "layers.1.attn.query_key_value.base.kernel",
      "layers.1.attn.dense.kernel",
      "layers.1.mlp.dense_h_to_4h.kernel",
      "layers.1.mlp.dense_4h_to_h.kernel",
  } <= set(r["split"])


@pytest.mark.real_ckpt
def test_pythia_14m_matches_hf():
  """pythia-14m (float16 safetensors) against Hugging Face at float32.

  On these plans float32 rounding alone exceeds the bound of 1e-4. The
  largest per-token relative L2 is 4.7e-4 between the two float32 forwards,
  3.0e-4 from Hugging Face's float32 forward to its float64 one, and 2.7e-4
  from this one to Hugging Face's float64 forward. In layers 3 to 5 the
  attention logits reach about 2.9e3, 1.6e4 and 7.6e4, where adjacent
  float32 values are 2.4e-4 to 7.8e-3 apart, and the softmax turns a
  logit's absolute error into about the same relative error in its
  probability. The defects tried move the states by at least 4.7e-2: RoPE
  angles rounded to bfloat16, a LayerNorm epsilon of 1e-6, a wrong RoPE
  base, rotary fraction or scale.
  """
  ids, mask = hf_parity.plan_windows("EleutherAI/pythia-14m")
  want = hf_parity.hf_decoder_states(
      "EleutherAI/pythia-14m", ids, mask, dtype=torch.float32
  )
  got = hf_parity.jax_states(_encoder("EleutherAI/pythia-14m"), ids, mask)
  assert hf_parity.per_token_rel_l2(got, want, mask).max() <= 1e-4
