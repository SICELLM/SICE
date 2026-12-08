# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for Llama (Llama-3.x, SmolLM) through `sice_tpu.decoder`.

At float32 on CPU, on tiny Llama checkpoints (`tiny_hf`, weights re-drawn
strong; head_dim 32 and 131,072 positions, as Llama-3.2 has) against Hugging
Face's `LlamaModel` in float64, given the positions the encoder uses
(`hf_parity.hf_decoder_states`), as per-token relative L2 distances: RoPE's
inverse frequencies, plain and with the `llama3` scaling, against Hugging
Face's; that a process's first float64 reference is computed twice (the
first one was sometimes off, here at T 512); the configuration guards and
fields; the hidden states of right- and left-padded windows with the RoPE
bases of SmolLM, SmolLM2 and Llama-3 and with Llama-3.2's scaling, at T 512,
where a dropped scaling shows, and at T 6144 on the chunked path (slow); the
LoRA adapters against PEFT's; the dropout sites in training mode against
HF+PEFT's; bfloat16; remat drawing new dropout masks; and, on 4 CPU devices,
the frozen weights split over `fsdp` (slow). Opt-in (`real_ckpt`):
HuggingFaceTB/SmolLM2-135M, and meta-llama/Llama-3.2-1B with `HF_TOKEN` (the
only real checkpoint with the `llama3` scaling).
"""

from __future__ import annotations

import collections
import json
import os
import pathlib
import shutil
import types
from typing import Any

from flax import nnx
from jax import numpy as jnp
import numpy as np
import pytest

torch = pytest.importorskip("torch")

# pylint: disable=g-import-not-at-top
from transformers import modeling_rope_utils

import hf_parity
from sice_tpu import decoder
from sice_tpu import lora
from sice_tpu import precision
import tiny_hf
# pylint: enable=g-import-not-at-top

ROPE_INIT_FUNCTIONS = modeling_rope_utils.ROPE_INIT_FUNCTIONS

# Llama-3.2's `rope_scaling` (Llama-3.1's has factor 8).
_LLAMA32 = {
    "rope_type": "llama3",
    "factor": 32.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 8192,
}
# The RoPE bases of SmolLM (1e4), SmolLM2 (1e5) and Llama-3 (5e5), and
# Llama-3.2's scaled RoPE.
_CASES = {
    "theta1e4": {"rope_theta": 1e4},
    "theta1e5": {"rope_theta": 1e5},
    "theta5e5": {"rope_theta": 5e5},
    "llama3_scaled": {"rope_theta": 5e5, "rope_scaling": _LLAMA32},
}


def _encoder(
    ckpt: str | os.PathLike[str],
    policy: precision.Policy = precision.FP32,
    lora_config: lora.LoraConfig | None = None,
    remat: bool = False,
) -> decoder.DecoderEncoder:
  """`decoder.load_pretrained` of a checkpoint (a directory or a Hub id)."""
  return decoder.load_pretrained(
      str(ckpt), lora=lora_config, rngs=nnx.Rngs(0), policy=policy, remat=remat
  )


def _llama(parent: pathlib.Path, case: str, **overrides: Any) -> pathlib.Path:
  """A tiny Llama of `_CASES[case]`: head_dim 32, 131,072 positions.

  Positions above the `llama3` rule's 8192 original ones, as in Llama-3.2;
  `hidden_size` 128 gives the 4 heads a head_dim of 32.
  """
  return tiny_hf.make_checkpoint(
      "llama",
      parent,
      overrides={
          "hidden_size": 128,
          "max_position_embeddings": 131072,
          **_CASES[case],
          **overrides,
      },
  )


def _with_config(
    src: pathlib.Path, dst: pathlib.Path, **changes: Any
) -> pathlib.Path:
  """A copy of a checkpoint at `dst` with `config.json` fields changed."""
  shutil.copytree(src, dst)
  path = dst / "config.json"
  path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))
  return dst


class _Counting(torch.nn.Module):
  """A stand-in model whose `last_hidden_state` is its number of calls."""

  def __init__(self, dtype: torch.dtype):
    super().__init__()
    self.weight = torch.nn.Parameter(torch.zeros((), dtype=dtype))
    self.calls = 0

  def forward(self, input_ids, attention_mask, position_ids=None):
    del attention_mask, position_ids  # Unused.
    self.calls += 1
    return types.SimpleNamespace(
        last_hidden_state=torch.full(
            (*input_ids.shape, 1), float(self.calls), dtype=torch.float64
        )
    )


def _real_parity(model: str) -> float:
  """The real-checkpoint comparison with Hugging Face, as its largest distance.

  Two EXPLAIN-style plans (`hf_parity.plan_windows`: the GPU path's
  tokenizer, its BOS kept, right-padded with its pad id), through the
  encoder and through Hugging Face, both at float32.

  Returns:
    The largest per-token relative L2 distance between the two.
  """
  ids, mask = hf_parity.plan_windows(model)
  out = _encoder(model)(jnp.asarray(ids), jnp.asarray(mask), deterministic=True)
  ref = hf_parity.hf_decoder_states(model, ids, mask, dtype=torch.float32)
  return float(hf_parity.per_token_rel_l2(out, ref, mask).max())


def test_first_float64_reference_is_computed_twice(monkeypatch):
  # As in a process that has computed no float64 reference yet.
  monkeypatch.setattr(hf_parity, "_float64_forward_done", False)
  ids, mask = hf_parity.decoder_batch((4, 2), 4, left=False)
  # A float32 model runs once, and so does a float64 one in training mode,
  # whose dropout calls `hf_dropout_calls` counts.
  for model in (_Counting(torch.float32).eval(), _Counting(torch.float64)):
    hf_parity.hf_states(model, ids, mask)
    assert model.calls == 1
  # The first float64 reference: two forwards, the second's states.
  model = _Counting(torch.float64).eval()
  first = hf_parity.hf_decoder_states(model, ids, mask)
  assert model.calls == 2, f"{model.calls} forward(s)"
  assert (first == 2).all()
  # Then one forward per reference, of every model.
  assert (hf_parity.hf_decoder_states(model, ids, mask) == 3).all()
  other = _Counting(torch.float64).eval()
  hf_parity.hf_states(other, ids, mask)
  assert (model.calls, other.calls) == (3, 1)


@pytest.mark.parametrize(
    "head_dim,theta,scaling",
    [
        (64, 5e5, _LLAMA32),
        (128, 5e5, {**_LLAMA32, "factor": 8.0}),
        (64, 1e4, None),
        (64, 1e5, None),
    ],
    ids=["3.2", "3.1", "smollm", "smollm2"],
)
def test_rope_inv_freq_matches_hf(head_dim, theta, scaling):
  cfg = types.SimpleNamespace(
      rope_theta=theta,
      head_dim=head_dim,
      hidden_size=4 * head_dim,
      num_attention_heads=4,
      rope_scaling=scaling,
      max_position_embeddings=131072,
  )
  ref, attention_factor = ROPE_INIT_FUNCTIONS[
      "llama3" if scaling else "default"
  ](cfg, "cpu")
  assert attention_factor == 1.0
  np.testing.assert_allclose(
      decoder.rope_inv_freq(head_dim, theta, scaling), ref.numpy(), rtol=3e-7
  )


@pytest.mark.parametrize(
    "field,value",
    [
        ("attention_bias", True),
        ("mlp_bias", True),
        ("rope_scaling", {"rope_type": "yarn", "factor": 4.0}),
        ("hidden_act", "gelu"),
        ("attention_dropout", 0.1),
    ],
)
def test_llama_config_guards(field, value):
  with pytest.raises(NotImplementedError, match=field):
    decoder.decoder_config(
        {**tiny_hf.tiny_config("llama").to_dict(), field: value},
        precision.FP32,
    )


def test_llama_config_fields():
  cfg = decoder.decoder_config(
      tiny_hf.tiny_config("llama", hidden_size=128).to_dict(), precision.BF16
  )
  assert (cfg.family, cfg.head_dim, cfg.qkv_bias, cfg.tunix.weight_tying) == (
      "llama",
      32,
      False,
      True,
  )
  assert (
      decoder.decoder_config(
          tiny_hf.tiny_config("llama", head_dim=64).to_dict(), precision.FP32
      ).head_dim
      == 64
  )
  for rope_type in ("linear", "dynamic", "yarn", "longrope"):
    with pytest.raises(NotImplementedError, match=rope_type):
      decoder.rope_inv_freq(32, 5e5, {"rope_type": rope_type, "factor": 2.0})


@pytest.mark.parametrize("case", sorted(_CASES))
@pytest.mark.parametrize("left", [False, True], ids=["right", "left"])
def test_llama_matches_hf(tmp_path, case, left):
  ckpt = _llama(tmp_path, case)
  ids, mask = hf_parity.decoder_batch((512, 300, 77), 512, left=left)
  out = _encoder(ckpt)(jnp.asarray(ids), jnp.asarray(mask), deterministic=True)
  assert (
      hf_parity.per_token_rel_l2(
          out, hf_parity.hf_decoder_states(ckpt, ids, mask), mask
      ).max()
      <= 2e-5
  )


def test_llama_scaling_is_visible(tmp_path):
  # The parity above would see a dropped llama3 rule.
  scaled = _llama(tmp_path / "s", "llama3_scaled")
  unscaled = _with_config(scaled, tmp_path / "u", rope_scaling=None)
  ids, mask = hf_parity.decoder_batch((512,), 512, left=False)
  out = _encoder(unscaled)(
      jnp.asarray(ids), jnp.asarray(mask), deterministic=True
  )
  assert (
      hf_parity.per_token_rel_l2(
          out, hf_parity.hf_decoder_states(scaled, ids, mask), mask
      ).max()
      > 1e-2
  )


@pytest.mark.slow
def test_llama_scaled_long_window_matches_hf(tmp_path):
  # T 6144: the chunked path on CPU.
  ckpt = _llama(tmp_path, "llama3_scaled")
  ids, mask = hf_parity.decoder_batch((6144,), 6144, left=False)
  out = _encoder(ckpt)(jnp.asarray(ids), jnp.asarray(mask), deterministic=True)
  assert (
      hf_parity.per_token_rel_l2(
          out, hf_parity.hf_decoder_states(ckpt, ids, mask), mask
      ).max()
      <= 2e-5
  )


def test_llama_dropout_inventory_matches_hf(tmp_path):
  # The four adapter inputs are Llama's only dropout sites.
  ckpt = _llama(tmp_path, "theta5e5")
  ids, mask = hf_parity.decoder_batch((16, 9), 16, left=False)
  hf = hf_parity.hf_dropout_calls(
      hf_parity.peft_wrap(
          hf_parity.hf_model(str(ckpt)), ("q_proj", "v_proj"), seed=1
      ),
      ids,
      mask,
  )
  jx = hf_parity.jax_dropout_calls(
      _encoder(ckpt, lora_config=lora.LoraConfig(), remat=True), ids, mask
  )
  assert hf == jx == collections.Counter({(0.1, (2, 16, 128)): 4})


def test_llama_lora_matches_peft(tmp_path):
  ckpt = _llama(tmp_path, "theta5e5")  # GQA: v_proj, 2 heads
  # A quarter of peft_wrap's B (b_scale, as for MobileBERT). At full size
  # 1e-5 sits on float32 rounding: Hugging Face's own float32 PEFT forward is
  # 7.78e-6 from its float64 one, this one 8.74e-6. At a quarter this one is
  # 4.4e-6 from it (Hugging Face's float32 3.8e-6), the adapters still move
  # every token by more than 0.41 (relative L2), and a wrong alpha (16)
  # leaves more than 0.25.
  peft_model = hf_parity.peft_wrap(
      hf_parity.hf_model(str(ckpt), dtype=torch.float64),
      ("q_proj", "v_proj"),
      seed=1,
      b_scale=0.25,
  )
  enc = _encoder(ckpt, lora_config=lora.LoraConfig())
  decoder.load_peft_lora(
      enc,
      {
          n: t.numpy()
          for n, t in peft_model.state_dict().items()
          if "lora_" in n
      },
  )
  ids, mask = hf_parity.decoder_batch((64, 41, 17), 64, left=False)
  out = enc(jnp.asarray(ids), jnp.asarray(mask), deterministic=True)
  want = hf_parity.hf_decoder_states(peft_model, ids, mask)
  assert hf_parity.per_token_rel_l2(out, want, mask).max() <= 1e-5
  # The adapters still move the states.
  assert (
      hf_parity.per_token_rel_l2(
          want, hf_parity.hf_decoder_states(ckpt, ids, mask), mask
      ).min()
      > 0.1
  )
  with pytest.raises(ValueError, match="k_proj"):
    decoder.load_peft_lora(
        enc,
        {
            "base_model.model.layers.0.self_attn.k_proj.lora_A.weight": (
                np.zeros((8, 128), np.float32)
            )
        },
    )


def test_llama_bf16_close_to_fp32(tmp_path):
  ckpt = _llama(tmp_path, "theta5e5")
  ids, mask = hf_parity.decoder_batch((64, 41, 17), 64, left=False)
  out = _encoder(ckpt, policy=precision.BF16)(
      jnp.asarray(ids), jnp.asarray(mask), deterministic=True
  )
  assert out.dtype == jnp.bfloat16
  assert (
      np.median(
          hf_parity.per_token_rel_l2(
              out, hf_parity.hf_decoder_states(ckpt, ids, mask), mask
          )
      )
      <= 5e-2
  )


def test_llama_remat_draws_new_masks(tmp_path):
  enc = _encoder(
      _llama(tmp_path, "theta5e5"), lora_config=lora.LoraConfig(), remat=True
  )
  # With B = 0 the adapters' masks would not show.
  hf_parity.randomize_lora_b(enc, seed=1)
  ids, mask = map(
      jnp.asarray, hf_parity.decoder_batch((32, 20), 32, left=False)
  )
  step = nnx.jit(
      nnx.value_and_grad(
          lambda m: jnp.sum(
              m(ids, mask, deterministic=False).astype(jnp.float32) ** 2
          ),
          argnums=nnx.DiffState(0, nnx.LoRAParam),
      )
  )
  before = hf_parity.rng_counts(enc)
  (l1, _), (l2, _) = step(enc), step(enc)
  assert (
      l1 != l2
      and len(before) == 4
      and all(
          hf_parity.rng_counts(enc)[p] == c + 2 for p, c in before.items()
      )
  )
  np.testing.assert_array_equal(
      enc(ids, mask, deterministic=True), enc(ids, mask, deterministic=True)
  )


@pytest.mark.slow
def test_llama_loads_sharded(tmp_path):
  r = hf_parity.sharded_load_check(
      "decoder", str(_llama(tmp_path, "theta5e5")), devices=4
  )
  assert r["whole"] == [] and r["lora_split"] == []
  # The split sums round otherwise: 1.0e-5 here, where the states reach 4.9.
  assert r["max_abs_diff"] <= 1e-4
  # Every frozen weight but the norms', which carry only `tp`.
  assert set(r["split"]) == {"backbone.embedder.input_embedding"} | {
      f"backbone.layers.{i}.{weight}"
      for i in range(2)
      for weight in (
          "attn.q_proj.base.w",
          "attn.k_proj.w",
          "attn.v_proj.base.w",
          "attn.o_proj.w",
          "mlp.gate_proj.kernel",
          "mlp.up_proj.kernel",
          "mlp.down_proj.kernel",
      )
  }


@pytest.mark.real_ckpt
def test_smollm2_135m_matches_hf():
  assert _real_parity("HuggingFaceTB/SmolLM2-135M") <= 1e-4


@pytest.mark.real_ckpt
@pytest.mark.skipif(
    not os.environ.get("HF_TOKEN"),
    reason="meta-llama/Llama-3.2-1B is gated: set HF_TOKEN",
)
def test_llama_3_2_1b_matches_hf():
  assert _real_parity("meta-llama/Llama-3.2-1B") <= 1e-4
