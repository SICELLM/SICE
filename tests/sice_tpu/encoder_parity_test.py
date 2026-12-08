# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""RoBERTa and ELECTRA through `bert.py`, against Hugging Face and PEFT.

At float32 on CPU, on tiny checkpoints with strong weights (the `ckpt`
fixture, `tiny_hf`): the hidden states on the real tokens of right-padded
windows, RoBERTa's from position pad_token_id + 1 and ELECTRA's from
embeddings E wide (smaller than, larger than and equal to the hidden size);
the LoRA adapters against PEFT's; the dropout sites in training mode (BERT's
too); RoBERTa's position guard; and ELECTRA's Flax checkpoint, the format
the Hub has for it. Opt-in (`real_ckpt`): distilbert/distilroberta-base and
google/electra-small-discriminator at position 0.
"""

from __future__ import annotations

import collections
import pathlib
import shutil
from unittest import mock

from flax import nnx
from flax import serialization
import model_family
import numpy as np
import pytest
from safetensors import numpy as safetensors_numpy
import transformers

from hf_parity import assert_matches_hf
from hf_parity import flax_tree
from hf_parity import hf_dropout_calls
from hf_parity import hf_model
from hf_parity import jax_dropout_calls
from hf_parity import jax_states
from hf_parity import peft_wrap
from hf_parity import plan_windows
from hf_parity import position0_rel
from hf_parity import windows
from sice_tpu import bert
from sice_tpu import families
from sice_tpu import loader
from sice_tpu import lora
from sice_tpu import precision


def _load(
    path: str | pathlib.Path, lora_config: lora.LoraConfig | None = None
) -> bert.BertEncoder:
  """`bert.load_pretrained` at float32, its adapters given `lora_config`."""
  return bert.load_pretrained(
      str(path), lora=lora_config, rngs=nnx.Rngs(0), policy=precision.FP32
  )


def _write_msgpack(
    directory: pathlib.Path,
    src: pathlib.Path,
    *,
    prefix: str,
    extra: dict[str, np.ndarray],
) -> None:
  """Writes `src`'s checkpoint as a Flax one, the layout of the Hub's ELECTRA.

  `directory` gets a copy of `src`'s `config.json` and a
  `flax_model.msgpack` (no safetensors) holding `src`'s tensors, their names
  after `prefix` as in a pretraining model, beside the PyTorch-named
  tensors of `extra` (its heads), under Hugging Face's Flax names
  (`hf_parity.flax_tree`).
  """
  tensors = safetensors_numpy.load_file(src / "model.safetensors")
  tree = flax_tree({
      **{f"{prefix}{name}": value for name, value in tensors.items()},
      **extra,
  })
  (directory / "flax_model.msgpack").write_bytes(
      serialization.msgpack_serialize(tree)
  )
  shutil.copy(src / "config.json", directory / "config.json")


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_roberta_matches_hf(ckpt, attn):
  path = ckpt("roberta")  # 514 positions, pad 1, tokenizer 512
  enc = _load(path)
  config = transformers.AutoConfig.from_pretrained(path)
  assert enc.config.position_offset == 2
  assert model_family.usable_positions(config) == 512
  assert_matches_hf(
      enc,
      hf_model(path, attn=attn),
      *windows([512, 300, 7, 0], 512, pad_id=1),
  )


# E < H, E > H, E = H (H 64).
@pytest.mark.parametrize("embedding_size", [32, 96, 64])
def test_electra_matches_hf(ckpt, embedding_size):
  path = ckpt("electra", embedding_size=embedding_size)
  enc = _load(path)
  assert (enc.embeddings.projection is None) == (embedding_size == 64)
  assert_matches_hf(
      enc, hf_model(path), *windows([64, 37, 5, 0], 64, pad_id=0)
  )


@pytest.mark.parametrize("model_type, pad", [("roberta", 1), ("electra", 0)])
def test_roberta_electra_lora_match_peft(ckpt, model_type, pad):
  path = ckpt(model_type)
  peft_model = peft_wrap(hf_model(path), ("query", "value"), seed=1)
  enc = _load(path, lora.LoraConfig())
  bert.load_torch_weights(  # PEFT's names
      enc,
      {k: v.numpy() for k, v in peft_model.state_dict().items()},
      require_all_frozen=True,
  )
  wrapped = {
      p[-1]
      for p, node in nnx.iter_graph(enc)
      if isinstance(node, lora.LoraAdapter)
  }
  assert (
      wrapped
      == set(families.family_for(model_type, str(path)).lora_targets)
      == {"query", "value"}
  )
  ids, mask = windows([64, 37, 0], 64, pad_id=pad)
  ref = assert_matches_hf(enc, peft_model, ids, mask)
  base = assert_matches_hf(_load(path), hf_model(path), ids, mask)
  assert np.abs(ref - base)[mask == 1].max() > 0.1  # the adapters act


@pytest.mark.parametrize("model_type", ["bert", "roberta", "electra"])
def test_bert_family_dropout_inventory_matches_hf(ckpt, model_type):
  e = 32 if model_type == "electra" else 64
  path = ckpt(
      model_type,
      hidden_dropout_prob=0.15,
      attention_probs_dropout_prob=0.25,
      **({"embedding_size": 32} if e == 32 else {}),
  )
  ids, mask = windows(
      [16, 9, 3], 16, pad_id=1 if model_type == "roberta" else 0
  )
  # The embeddings (ELECTRA's at E, before the projection); the adapters'
  # inputs, the attention probabilities, the attention and FFN outputs.
  expected = collections.Counter({(0.15, (3, 16, e)): 1})
  expected += collections.Counter({
      (0.1, (3, 16, 64)): 4,
      (0.25, (3, 4, 16, 16)): 2,
      (0.15, (3, 16, 64)): 4,
  })
  hf_calls = hf_dropout_calls(
      peft_wrap(hf_model(path), ("query", "value"), seed=1), ids, mask
  )
  assert (
      jax_dropout_calls(_load(path, lora.LoraConfig()), ids, mask)
      == hf_calls
      == expected
  )


def test_roberta_position_guard(ckpt):
  enc = _load(ckpt("roberta"))
  ids, mask = windows([10], 513, pad_id=1)  # 514 rows, offset 2
  with pytest.raises(ValueError, match="max_position_embeddings"):
    jax_states(enc, ids, mask)
  assert jax_states(enc, ids[:, :512], mask[:, :512]).shape == (1, 512, 64)


def test_electra_loads_msgpack_with_prefix(ckpt, tmp_path):
  src = ckpt("electra", embedding_size=32)
  _write_msgpack(
      tmp_path,
      src,
      prefix="electra.",
      extra={
          "discriminator_predictions.dense.weight": np.ones(
              (64, 64), np.float32
          )
      },
  )
  with mock.patch.object(loader.logging, "info") as info:
    enc = _load(tmp_path)
  # Reported as ignored.
  assert "discriminator_predictions.dense.weight" in str(info.call_args_list)
  ids, mask = windows([64, 20], 64, pad_id=0)
  np.testing.assert_array_equal(
      jax_states(enc, ids, mask), jax_states(_load(src), ids, mask)
  )


def _real(model_id: str) -> None:
  """Asserts a real checkpoint's position-0 states are Hugging Face's.

  On the first windows of two TPC-H-like plans (`plan_windows`), within a
  relative L2 distance of 1e-4 (`position0_rel`), which it prints.

  Args:
    model_id: The checkpoint's Hugging Face id.
  """
  rel = position0_rel(
      _load(model_id), hf_model(model_id), *plan_windows(model_id)
  )
  print(f"{model_id}: position-0 relative L2 {rel:.3g}")
  assert rel <= 1e-4


@pytest.mark.real_ckpt
def test_distilroberta_matches_hf():
  _real("distilbert/distilroberta-base")


@pytest.mark.real_ckpt
def test_electra_small_matches_hf():
  # JAX reads flax_model.msgpack (no torch), Hugging Face pytorch_model.bin.
  _real("google/electra-small-discriminator")
