# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for the model-family registry (`families.py`) and its gates.

The registry is the TPU path's allowlist: `handoff.predictor_stub` refuses
any other `model_type` before data preparation, and `families.load_backbone`
loads a backbone through its family's module.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import types

import model_family
import pytest
import transformers

import tiny_hf
from sice_tpu import families
from sice_tpu import handoff

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_EXPERIMENTS = os.path.join(_ROOT, "experiments")


@pytest.mark.parametrize(
    "model_type", ["gpt2", "xlm-roberta", "distilbert", "mpnet", "t5"]
)
def test_family_for_refuses_unsupported(model_type):
  with pytest.raises(
      ValueError,
      match=(
          rf"^--backend tpu does not support --model_name m: its model_type"
          rf" is '{model_type}'; the TPU backend implements .*\bbert\b"
      ),
  ):
    families.family_for(model_type, "m")


def test_registry_causal_flags_match_model_family():
  for family in families.FAMILIES:
    for model_type in family.model_types:
      assert family.causal is model_family.is_causal_decoder(
          tiny_hf.tiny_config(model_type)
      ), model_type


def test_families_import_no_jax():
  proc = subprocess.run(
      [
          sys.executable,
          "-c",
          "import sys, sice_tpu.families;"
          " print('jax' in sys.modules, 'transformers' in sys.modules)",
      ],
      cwd=_EXPERIMENTS,
      capture_output=True,
      text=True,
      timeout=600,
  )
  assert proc.returncode == 0, proc.stderr[-3000:]
  assert proc.stdout.split() == ["False", "False"]


def test_family_of_reads_the_config_after_the_aliases(
    tmp_path_factory, monkeypatch
):
  parent = tmp_path_factory.mktemp("ckpt")
  assert families.family_of(
      str(tiny_hf.make_checkpoint("bert", parent))
  ) == families.FAMILIES[0]
  gpt2 = str(tiny_hf.make_checkpoint("gpt2", parent))
  with pytest.raises(ValueError, match="its model_type is 'gpt2'"):
    families.family_of(gpt2)
  read = []

  def from_pretrained(name, **kwargs):
    read.append((name, kwargs))
    return types.SimpleNamespace(model_type="bert")

  monkeypatch.setattr(
      transformers.AutoConfig, "from_pretrained", from_pretrained
  )
  families.family_of.cache_clear()
  try:
    assert families.family_of("bert2").name == "bert"
  finally:
    families.family_of.cache_clear()
  assert read == [
      ("google/bert_uncased_L-2_H-256_A-4", {"trust_remote_code": True})
  ]


def test_load_backbone_dispatches_through_the_registry(monkeypatch):
  calls = []
  fake = types.ModuleType("fake_family")
  fake.load_pretrained = lambda model, **kwargs: calls.append((model, kwargs))
  monkeypatch.setitem(sys.modules, "fake_family", fake)
  family = families.Family(
      "fake", ("fake",), False, ("q",), False, False,
      "fake_family:load_pretrained",
  )  # fmt: skip
  monkeypatch.setattr(families, "family_of", lambda name: family)
  families.load_backbone(
      "bert2", lora=None, rngs="rngs", policy="policy", remat=True
  )
  assert calls == [(
      "google/bert_uncased_L-2_H-256_A-4",
      dict(
          lora=None,
          rngs="rngs",
          policy="policy",
          remat=True,
          mesh=None,
          shard_weights=False,
      ),
  )]
  with pytest.raises(ValueError, match="--tpu_shard_weights"):
    families.load_backbone(
        "m", lora=None, rngs=None, policy=None, remat=False, shard_weights=True
    )
  assert len(calls) == 1


def test_predictor_stub_refuses_unsupported_family(
    tmp_path_factory, monkeypatch
):
  # train.py builds the stub before utilsTrain.load_data.
  path = str(tiny_hf.make_checkpoint("gpt2", tmp_path_factory.mktemp("ckpt")))
  monkeypatch.setattr(
      handoff,
      "load_tokenizer",
      lambda name: pytest.fail("tokenizer loaded before the family check"),
  )
  with pytest.raises(
      ValueError,
      match=re.escape(
          f"--backend tpu does not support --model_name {path}: its"
          " model_type is 'gpt2'"
      ),
  ):
    handoff.predictor_stub(path)


def test_output_width_follows_gpu_order():
  assert (
      handoff.output_width(
          transformers.OPTConfig(hidden_size=64, word_embed_proj_dim=32)
      )
      == 32
  )
  assert [
      handoff.output_width(tiny_hf.tiny_config(t)) for t in ("bert", "gpt2")
  ] == [64, 64]
