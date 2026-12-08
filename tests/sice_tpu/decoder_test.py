# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for `sice_tpu.decoder`: Qwen2 through SICE's forward over pip Tunix.

At float32 on CPU, on tiny Qwen2 checkpoints (`tiny_hf`, weights re-drawn
strong) against Hugging Face's `Qwen2Model` in float64: the hidden states of
every real token, right- and left-padded, given HF the positions the encoder
uses (`hf_parity.hf_decoder_states`), as per-token relative L2 distances; the
LoRA adapters against PEFT's; the dropout sites in training mode against
HF+PEFT's; and the configuration guards, the strict load (an unknown, a
missing and a misshaped tensor), the load without torch, the tied load of an
untied checkpoint, a forward that never calls Tunix's own forward or
attention, bfloat16, and remat drawing new dropout masks. Qwen2's and
Llama's forwards through splash attention (interpret mode) match dense.
Qwen/Qwen2.5-0.5B is opt-in (`real_ckpt`).
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Sequence
import functools
import json
import os
import pathlib
import shutil
import subprocess
import sys
from typing import Any

from flax import nnx
from jax import numpy as jnp
import numpy as np
import pytest
from safetensors import numpy as safetensors_numpy

torch = pytest.importorskip("torch")

# pylint: disable=g-import-not-at-top
import transformers
from tunix.models import reference_attention
from tunix.models.qwen2 import model as qwen2_model

import hf_parity
from sice_tpu import attention
from sice_tpu import decoder
from sice_tpu import lora
from sice_tpu import precision
import tiny_hf
# pylint: enable=g-import-not-at-top

RematConfig = qwen2_model.RematConfig

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

# test_qwen2_loads_without_torch: a subprocess in which `import torch` fails
# loads a tiny checkpoint at bfloat16, with adapters, and runs a forward.
_NO_TORCH = """
import sys

sys.modules["torch"] = None

from flax import nnx
from jax import numpy as jnp

from sice_tpu import decoder
from sice_tpu import lora
from sice_tpu import precision

enc = decoder.load_pretrained(
    "{ckpt}", lora=lora.LoraConfig(), rngs=nnx.Rngs(0), policy=precision.BF16
)
ones = jnp.ones((2, 16), jnp.int32)
out = enc(ones, ones, deterministic=True)
assert out.dtype == jnp.bfloat16 and out.shape == (2, 16, 64), out
assert sys.modules["torch"] is None
"""
_ENV = {
    **os.environ,
    "JAX_PLATFORMS": "cpu",
    "PYTHONPATH": os.path.join(_ROOT, "experiments"),
}

# Two plans as PostgreSQL's EXPLAIN (FORMAT JSON) prints them, in the shape
# of TPC-H's Q6 and Q3.
_PLANS = (
    json.dumps([{
        "Plan": {
            "Node Type": "Aggregate",
            "Strategy": "Plain",
            "Startup Cost": 1360164.34,
            "Total Cost": 1360164.35,
            "Plan Rows": 1,
            "Plan Width": 32,
            "Plans": [{
                "Node Type": "Seq Scan",
                "Parent Relationship": "Outer",
                "Relation Name": "lineitem",
                "Alias": "lineitem",
                "Startup Cost": 0.0,
                "Total Cost": 1356670.82,
                "Plan Rows": 498660,
                "Plan Width": 12,
                "Filter": (
                    "((l_shipdate >= '1994-01-01'::date) AND (l_shipdate <"
                    " '1995-01-01'::date) AND (l_discount >= 0.05) AND"
                    " (l_discount <= 0.07) AND (l_quantity < '24'::numeric))"
                ),
            }],
        }
    }]),
    json.dumps([{
        "Plan": {
            "Node Type": "Limit",
            "Startup Cost": 2961640.58,
            "Total Cost": 2961640.61,
            "Plan Rows": 10,
            "Plan Width": 44,
            "Plans": [{
                "Node Type": "Sort",
                "Parent Relationship": "Outer",
                "Sort Key": [
                    "(sum((lineitem.l_extendedprice * ('1'::numeric -"
                    " lineitem.l_discount)))) DESC",
                    "orders.o_orderdate",
                ],
                "Plans": [{
                    "Node Type": "Hash Join",
                    "Parent Relationship": "Outer",
                    "Join Type": "Inner",
                    "Startup Cost": 427815.51,
                    "Total Cost": 1885224.6,
                    "Plan Rows": 1314772,
                    "Hash Cond": "(lineitem.l_orderkey = orders.o_orderkey)",
                    "Plans": [
                        {
                            "Node Type": "Seq Scan",
                            "Parent Relationship": "Outer",
                            "Relation Name": "lineitem",
                            "Plan Rows": 13457946,
                            "Filter": (
                                "(lineitem.l_shipdate > '1995-03-15'::date)"
                            ),
                        },
                        {
                            "Node Type": "Hash",
                            "Parent Relationship": "Inner",
                            "Plans": [{
                                "Node Type": "Hash Join",
                                "Join Type": "Inner",
                                "Hash Cond": (
                                    "(orders.o_custkey = customer.c_custkey)"
                                ),
                                "Plans": [
                                    {
                                        "Node Type": "Seq Scan",
                                        "Relation Name": "orders",
                                        "Filter": (
                                            "(orders.o_orderdate <"
                                            " '1995-03-15'::date)"
                                        ),
                                    },
                                    {
                                        "Node Type": "Seq Scan",
                                        "Relation Name": "customer",
                                        "Filter": (
                                            "(customer.c_mktsegment ="
                                            " 'BUILDING'::bpchar)"
                                        ),
                                    },
                                ],
                            }],
                        },
                    ],
                }],
            }],
        }
    }]),
)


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


def _copy(
    src: pathlib.Path,
    dst: pathlib.Path,
    edit: Callable[[dict[str, np.ndarray]], None],
    **config: Any,
) -> pathlib.Path:
  """Copies a checkpoint with other tensors and config.json fields.

  Args:
    src: The checkpoint.
    dst: The directory of the copy.
    edit: Changes the copy's tensors, a dict, in place.
    **config: config.json fields of the copy.

  Returns:
    `dst`.
  """
  shutil.copytree(src, dst)
  weights = dst / "model.safetensors"
  tensors = safetensors_numpy.load_file(str(weights))
  edit(tensors)
  safetensors_numpy.save_file(tensors, str(weights), metadata={"format": "pt"})
  path = dst / "config.json"
  path.write_text(json.dumps({**json.loads(path.read_text()), **config}))
  return dst


def _without_lm_head(src: pathlib.Path, dst: pathlib.Path) -> pathlib.Path:
  """An untied checkpoint as a tied one: no `lm_head.weight`, tied config."""
  return _copy(
      src,
      dst,
      lambda tensors: tensors.pop("lm_head.weight"),
      tie_word_embeddings=True,
  )


def _with_tensor(
    src: pathlib.Path, name: str, array: np.ndarray
) -> pathlib.Path:
  """A copy of a checkpoint, next to it, with one more tensor."""
  return _copy(
      src,
      src.with_name(f"{src.name}-extra"),
      lambda tensors: tensors.update({name: array}),
  )


def _raise(*args, **kwargs):
  raise AssertionError(f"called with {len(args)} arguments and {kwargs}")


def _tokenized(
    model: str, texts: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
  """The texts' ids and mask from a checkpoint's tokenizer, right-padded.

  As the GPU path loads it, a tokenizer without a pad token pads with its
  EOS token; each text keeps the special tokens the tokenizer adds and at
  most 512 tokens.
  """
  tokenizer = transformers.AutoTokenizer.from_pretrained(model)
  if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
  tokenizer.padding_side = "right"
  encoded = tokenizer(
      list(texts),
      padding="longest",
      truncation=True,
      max_length=512,
      return_tensors="np",
  )
  return (
      encoded["input_ids"].astype(np.int32),
      encoded["attention_mask"].astype(np.int32),
  )


def test_decoder_config_fields():
  hf = tiny_hf.tiny_config("qwen2").to_dict()
  cfg = decoder.decoder_config(hf, precision.BF16)
  assert (
      cfg.family,
      cfg.hidden_size,
      cfg.num_heads,
      cfg.num_kv_heads,
      cfg.head_dim,
      cfg.qkv_bias,
  ) == ("qwen2", 64, 4, 2, 16, True)
  assert (
      cfg.tunix.use_tied_embedding
      and cfg.tunix.dtype == jnp.bfloat16
      and cfg.tunix.remat_config == RematConfig.NONE
  )
  np.testing.assert_allclose(
      cfg.inv_freq,
      1 / hf["rope_theta"] ** (np.arange(0, 16, 2) / 16),
      rtol=3e-7,
  )
  with pytest.raises(ValueError, match="gpt2"):
    decoder.decoder_config(
        tiny_hf.tiny_config("gpt2").to_dict(), precision.FP32
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("use_sliding_window", True),
        ("rope_scaling", {"rope_type": "linear", "factor": 2.0}),
        ("hidden_act", "gelu"),
        ("attention_dropout", 0.1),
        ("partial_rotary_factor", 0.5),
    ],
)
def test_qwen2_config_guards(field, value):
  with pytest.raises(NotImplementedError, match=field):
    decoder.decoder_config(
        {**tiny_hf.tiny_config("qwen2").to_dict(), field: value},
        precision.FP32,
    )


@pytest.mark.parametrize(
    "overrides",
    [{}, {"num_key_value_heads": 4}, {"tie_word_embeddings": False}],
    ids=["gqa", "mha", "untied"],
)
@pytest.mark.parametrize("left", [False, True], ids=["right", "left"])
def test_qwen2_matches_hf(tmp_path, overrides, left):
  ckpt = tiny_hf.make_checkpoint("qwen2", tmp_path, overrides=overrides)
  ids, mask = hf_parity.decoder_batch((64, 41, 17), 64, left=left)
  out = _encoder(ckpt)(jnp.asarray(ids), jnp.asarray(mask), deterministic=True)
  assert (
      hf_parity.per_token_rel_l2(
          out, hf_parity.hf_decoder_states(ckpt, ids, mask), mask
      ).max()
      <= 2e-5
  )


@pytest.mark.slow
def test_qwen2_long_window_matches_hf(tmp_path):  # T 2048: chunked on CPU
  ckpt = tiny_hf.make_checkpoint("qwen2", tmp_path)
  ids, mask = hf_parity.decoder_batch((2048, 1500), 2048, left=False)
  out = _encoder(ckpt)(jnp.asarray(ids), jnp.asarray(mask), deterministic=True)
  assert (
      hf_parity.per_token_rel_l2(
          out, hf_parity.hf_decoder_states(ckpt, ids, mask), mask
      ).max()
      <= 2e-5
  )


def test_qwen2_loads_without_torch(tmp_path):
  script = _NO_TORCH.format(ckpt=tiny_hf.make_checkpoint("qwen2", tmp_path))
  assert (
      subprocess.run(
          [sys.executable, "-c", script], env=_ENV, timeout=600
      ).returncode
      == 0
  )


def test_untied_checkpoint_loads_without_lm_head(tmp_path):
  untied = tiny_hf.make_checkpoint(
      "qwen2", tmp_path / "u", overrides={"tie_word_embeddings": False}
  )
  tied = _without_lm_head(untied, tmp_path / "t")
  ids, mask = map(jnp.asarray, hf_parity.decoder_batch((16, 9), 16, left=False))
  assert not hasattr(_encoder(untied).backbone, "lm_head")
  np.testing.assert_array_equal(
      _encoder(untied)(ids, mask, deterministic=True),
      _encoder(tied)(ids, mask, deterministic=True),
  )


def test_qwen2_load_rejects_unknown_tensor(tmp_path):
  ckpt = _with_tensor(
      tiny_hf.make_checkpoint("qwen2", tmp_path),
      "model.layers.0.self_attn.q_norm.weight",
      np.ones(16, np.float32),
  )
  with pytest.raises(
      ValueError, match=r"model\.layers\.0\.self_attn\.q_norm\.weight"
  ):
    _encoder(ckpt)


def test_qwen2_load_rejects_missing_and_misshaped_tensors(tmp_path):
  # Tunix's loader, which the decoders load through instead of
  # `loader.load_strict`, names the weight in its own terms.
  ckpt = tiny_hf.make_checkpoint("qwen2", tmp_path)
  missing = _copy(
      ckpt,
      tmp_path / "missing",
      lambda tensors: tensors.pop("model.layers.1.self_attn.k_proj.bias"),
  )
  with pytest.raises(ValueError, match=r"layers\.1\.attn\.k_bias"):
    _encoder(missing)
  misshaped = _copy(
      ckpt,
      tmp_path / "misshaped",
      lambda tensors: tensors.update({"model.norm.weight": np.ones(32)}),
  )
  with pytest.raises(ValueError, match=r"Shape mismatch for final_norm\.w"):
    _encoder(misshaped)


def test_qwen2_lora_matches_peft(tmp_path):
  ckpt = tiny_hf.make_checkpoint("qwen2", tmp_path)  # GQA: v_proj, 2 heads
  peft_model = hf_parity.peft_wrap(
      hf_parity.hf_model(str(ckpt), dtype=torch.float64),
      ("q_proj", "v_proj"),
      seed=1,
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
  assert (
      hf_parity.per_token_rel_l2(
          out, hf_parity.hf_decoder_states(peft_model, ids, mask), mask
      ).max()
      <= 1e-5
  )
  with pytest.raises(ValueError, match="k_proj"):
    decoder.load_peft_lora(
        enc,
        {
            "base_model.model.layers.0.self_attn.k_proj.lora_A.weight": (
                np.zeros((8, 64), np.float32)
            )
        },
    )


def test_qwen2_dropout_inventory_matches_hf(tmp_path):
  # The four adapter inputs are Qwen2's only dropout sites.
  ckpt = tiny_hf.make_checkpoint("qwen2", tmp_path)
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
  assert hf == jx == collections.Counter({(0.1, (2, 16, 64)): 4})


def test_forward_never_calls_tunix_attention(tmp_path, monkeypatch):
  for owner, name in [
      (qwen2_model.Attention, "__call__"),
      (qwen2_model.Attention, "block"),
      (qwen2_model.DecoderLayer, "__call__"),
      (qwen2_model.Qwen2, "__call__"),
      (reference_attention, "reference_attention"),
  ]:
    monkeypatch.setattr(owner, name, _raise)
  ones = jnp.ones((2, 16), jnp.int32)
  enc = _encoder(tiny_hf.make_checkpoint("qwen2", tmp_path))
  assert np.isfinite(np.asarray(enc(ones, ones, deterministic=True))).all()


def test_qwen2_bf16_close_to_fp32(tmp_path):
  ckpt = tiny_hf.make_checkpoint("qwen2", tmp_path)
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


def test_qwen2_remat_draws_new_masks(tmp_path):
  enc = _encoder(
      tiny_hf.make_checkpoint("qwen2", tmp_path),
      lora_config=lora.LoraConfig(),
      remat=True,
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
@pytest.mark.parametrize("model_type", ["qwen2", "llama"])
def test_decoder_splash_matches_dense(tmp_path, monkeypatch, model_type):
  enc, attend = (
      _encoder(tiny_hf.make_checkpoint(model_type, tmp_path)),
      attention.attend,
  )
  ids, mask = hf_parity.decoder_batch((128, 77, 0), 128, left=False)
  out = {}
  # T 128, one splash block; the eager forward looks `attend` up per layer.
  for impl in ("dense", "splash"):
    monkeypatch.setattr(
        attention,
        "attend",
        functools.partial(attend, impl=impl, interpret=True),
    )
    out[impl] = enc(jnp.asarray(ids), jnp.asarray(mask), deterministic=True)
  # Per token, the RoPE families' criterion. Measured: 1.4e-6 (Qwen2) and
  # 1.5e-6 (Llama), margins 7.1x and 6.5x; a splash mask without its causal
  # part moves half the tokens by more than 1.0.
  assert (
      hf_parity.per_token_rel_l2(out["splash"], out["dense"], mask).max()
      <= 1e-5
  )


@pytest.mark.real_ckpt
def test_qwen2_5_0_5b_matches_hf():  # two EXPLAIN-style plans, right-padded
  ids, mask = _tokenized("Qwen/Qwen2.5-0.5B", _PLANS)
  out = _encoder("Qwen/Qwen2.5-0.5B")(
      jnp.asarray(ids), jnp.asarray(mask), deterministic=True
  )
  ref = hf_parity.hf_decoder_states(
      "Qwen/Qwen2.5-0.5B", ids, mask, dtype=torch.float32
  )
  assert hf_parity.per_token_rel_l2(out, ref, mask).max() <= 1e-4
