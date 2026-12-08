# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""ALBERT through `bert.py`, against Hugging Face and PEFT.

ALBERT is BERT with embeddings E wide, which `embedding_hidden_mapping_in`
always projects to the hidden size, and one layer that every depth runs. At
float32 on CPU, on tiny checkpoints with strong weights (the `ckpt` fixture,
`tiny_hf`) of three layers: the hidden states on the real tokens of
right-padded windows, with exact and tanh GELU (`gelu_new`) and E smaller
than and equal to the hidden size; the refusal of the layouts `bert.py` does
not implement, and ALBERT's own defaults for a configuration's missing
fields; the shared layer's two LoRA adapters (PEFT's count), which draw a
new dropout mask at each application of the layer, against PEFT's; the
dropout sites in training mode; and the bfloat16 policy's deviation,
measured. Opt-in (`real_ckpt`): albert/albert-base-v2 at position 0, at
float32 and bfloat16.
"""

from __future__ import annotations

import collections
import pathlib
from unittest import mock

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np
import pytest
import transformers

from hf_parity import assert_matches_hf
from hf_parity import hf_dropout_calls
from hf_parity import hf_model
from hf_parity import jax_dropout_calls
from hf_parity import jax_states
from hf_parity import jax_train_states
from hf_parity import peft_wrap
from hf_parity import plan_windows
from hf_parity import position0_rel
from hf_parity import randomize_lora_b
from hf_parity import rng_counts
from hf_parity import windows
from sice_tpu import bert
from sice_tpu import lora
from sice_tpu import precision
import tiny_hf

# The position (`rng_counts`) of the shared layer's query adapter's dropout
# stream: one stream, however many times the layer runs.
_QUERY_STREAM = "layers/0/query/lora_dropout/rngs/count"


def _load(
    path: str | pathlib.Path,
    lora_config: lora.LoraConfig | None = None,
    policy: precision.Policy = precision.FP32,
    remat: bool = False,
) -> bert.BertEncoder:
  """`bert.load_pretrained`, its adapters given `lora_config`."""
  return bert.load_pretrained(
      str(path), lora=lora_config, rngs=nnx.Rngs(0), policy=policy, remat=remat
  )


def _query_adapter_masks(
    enc: bert.BertEncoder, ids: np.ndarray, mask: np.ndarray
) -> list[np.ndarray]:
  """The shared query adapter's dropout masks in one eager training forward.

  The adapter (`layers/0/query`) runs once at each application of the shared
  layer. A call's mask is where its dropout's output is not zero: the
  dropout zeroes the elements it drops and scales the others, and its input,
  the layer's input, has no zeros.

  Returns:
    One boolean mask [N, T, D] per call, in the order of the calls.
  """
  dropout = enc.layers[0].query.lora_dropout
  call = nnx.Dropout.__call__
  masks = []

  def recording(self, inputs, *, deterministic=None, rngs=None):
    out = call(self, inputs, deterministic=deterministic, rngs=rngs)
    if self is dropout:
      masks.append(np.asarray(out) != 0)
    return out

  with mock.patch.object(nnx.Dropout, "__call__", recording):
    enc(jnp.asarray(ids), jnp.asarray(mask), deterministic=False)
  return masks


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
# E < H, E = H (H 64).
@pytest.mark.parametrize(
    "act, embedding_size", [("gelu", 32), ("gelu_new", 32), ("gelu_new", 64)]
)
def test_albert_matches_hf(ckpt, attn, act, embedding_size):
  path = ckpt(
      "albert",
      num_hidden_layers=3,
      hidden_act=act,
      embedding_size=embedding_size,
  )
  enc = _load(path)
  # embedding_hidden_mapping_in, also when E = H.
  assert enc.embeddings.projection is not None
  assert_matches_hf(
      enc, hf_model(path, attn=attn), *windows([64, 37, 5, 0], 64, pad_id=0)
  )


@pytest.mark.parametrize(
    "field, value",
    [("num_hidden_groups", 2), ("inner_group_num", 2), ("hidden_act", "relu")],
)
def test_albert_config_guards(field, value):
  with pytest.raises(NotImplementedError, match=field):
    bert.BertConfig.from_hf_config(
        {**tiny_hf.tiny_config("albert").to_dict(), field: value}
    )


def test_albert_config_defaults_are_hugging_faces():
  # A config.json with the required fields only reads as AlbertConfig's
  # defaults (not BERT's): tanh GELU, no dropout, E = 128.
  required = (
      "vocab_size",
      "hidden_size",
      "num_hidden_layers",
      "num_attention_heads",
      "intermediate_size",
  )
  sizes = {k: tiny_hf.tiny_config("albert").to_dict()[k] for k in required}
  config = bert.BertConfig.from_hf_config({"model_type": "albert", **sizes})
  assert config == bert.BertConfig.from_hf_config(
      transformers.AlbertConfig(**sizes).to_dict()
  )
  assert config.hidden_act == "gelu_new" and config.embedding_size == 128
  assert config.hidden_dropout == config.attention_dropout == 0.0
  assert config.shared_layers and config.has_projection


@pytest.mark.parametrize("remat", [False, True])
def test_albert_shared_layer_has_two_adapters(ckpt, remat):
  path = ckpt("albert", num_hidden_layers=3)
  enc = _load(path, lora.LoraConfig(), remat=remat)
  assert enc.layers[0] is enc.layers[1] is enc.layers[2]
  peft_model = peft_wrap(hf_model(path), ("query", "value"), seed=1)
  peft_count = sum(
      p.numel() for n, p in peft_model.named_parameters() if "lora_" in n
  )
  adapters = nnx.state(enc, nnx.LoRAParam)
  assert sum(x.size for x in jax.tree.leaves(adapters)) == peft_count == 2048
  # One copy of the shared layer's adapters and streams, under layers/0.
  targets = ("query", "value")
  assert {"/".join(map(str, p)) for p, _ in nnx.to_flat_state(adapters)} == {
      f"layers/0/{t}/lora_{w}" for t in targets for w in "ab"
  }
  assert {p for p in rng_counts(enc) if "/lora_dropout/" in p} == {
      f"layers/0/{t}/lora_dropout/rngs/count" for t in targets
  }
  # ALBERT's own dropouts are 0, and B = 0 would hide the adapters' masks.
  randomize_lora_b(enc, seed=1)
  ids, mask = windows([16, 9], 16, pad_id=0)
  before = rng_counts(enc)[_QUERY_STREAM]
  # Two jitted training forwards: a fresh key at each of the three
  # applications of the layer.
  a, b = jax_train_states(enc, ids, mask), jax_train_states(enc, ids, mask)
  assert rng_counts(enc)[_QUERY_STREAM] - before == 6
  assert not np.allclose(a, b)
  # Evaluation repeats and draws no key.
  counts = rng_counts(enc)
  np.testing.assert_array_equal(
      jax_states(enc, ids, mask), jax_states(enc, ids, mask)
  )
  assert rng_counts(enc) == counts
  if not remat:
    m = _query_adapter_masks(enc, ids, mask)
    assert len(m) == 3
    assert not any(
        np.array_equal(m[i], m[j]) for i, j in ((0, 1), (0, 2), (1, 2))
    )


def test_albert_dropout_inventory_matches_hf(ckpt):
  path = ckpt(
      "albert",
      num_hidden_layers=3,
      embedding_size=32,
      hidden_dropout_prob=0.15,
      attention_probs_dropout_prob=0.25,
  )
  ids, mask = windows([16, 9, 3], 16, pad_id=0)
  hf_calls = hf_dropout_calls(
      peft_wrap(hf_model(path), ("query", "value"), seed=1), ids, mask
  )
  # The embeddings (at E, before the projection); at each of the three
  # applications of the layer, the two adapters' inputs, the attention
  # probabilities and the attention output; no FFN-output dropout.
  assert (
      jax_dropout_calls(_load(path, lora.LoraConfig()), ids, mask)
      == hf_calls
      == collections.Counter({
          (0.15, (3, 16, 32)): 1,
          (0.1, (3, 16, 64)): 6,
          (0.25, (3, 4, 16, 16)): 3,
          (0.15, (3, 16, 64)): 3,
      })
  )


def test_albert_lora_matches_peft(ckpt):
  path = ckpt("albert", num_hidden_layers=3)
  peft_model = peft_wrap(hf_model(path), ("query", "value"), seed=1)
  enc = _load(path, lora.LoraConfig())
  bert.load_torch_weights(  # PEFT's names
      enc,
      {k: v.numpy() for k, v in peft_model.state_dict().items()},
      require_all_frozen=True,
  )
  ids, mask = windows([64, 37, 0], 64, pad_id=0)
  # float32 rounding grows with each application of the strong shared
  # adapters (scale 4): Hugging Face's own states are 2.8e-5 from its float64
  # ones here, ours 2.5e-5, and they are 2.3e-5 apart; the bound is about
  # twice that gap.
  ref = assert_matches_hf(enc, peft_model, ids, mask, atol=5e-5)
  base = assert_matches_hf(_load(path), hf_model(path), ids, mask)
  assert np.abs(ref - base)[mask == 1].max() > 0.1  # the adapters act


def test_albert_bf16_deviation_recorded(ckpt, record_property):
  """Measures the bfloat16 policy's deviation from float32 at position 0.

  A measurement, recorded as `bf16_rel_l2`: the largest relative L2 distance
  of the windows' position-0 states, 1.9e-2 on this checkpoint. The default
  policy stays bfloat16; the bound, 0.05, guards against a regression only.
  """
  path = ckpt("albert", num_hidden_layers=3)
  ids, mask = windows([64, 37], 64, pad_id=0)
  h32, h16 = (
      jax_states(_load(path, policy=p), ids, mask)[:, 0]
      for p in (precision.FP32, precision.BF16)
  )
  rel = float(
      np.max(np.linalg.norm(h16 - h32, axis=-1) / np.linalg.norm(h32, axis=-1))
  )
  record_property("bf16_rel_l2", rel)
  assert np.isfinite(rel) and rel < 0.05


@pytest.mark.real_ckpt
def test_albert_base_v2_matches_hf(record_property):
  i, model = "albert/albert-base-v2", hf_model("albert/albert-base-v2")
  rel = {
      p: position0_rel(_load(i, policy=p), model, *plan_windows(i))
      for p in (precision.FP32, precision.BF16)
  }
  record_property("bf16_rel_l2", rel[precision.BF16])
  assert rel[precision.FP32] <= 1e-4 and rel[precision.BF16] < 0.3
