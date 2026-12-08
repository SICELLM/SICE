# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for `tiny_hf`, the offline factory of tiny Hugging Face checkpoints.

* Each tokenizer adds its family's special tokens and returns
  `token_type_ids` only where the real tokenizer does (ModernBERT's model
  rejects them, GPT-Neo would add them to every position); its input limit
  and the positions are those of `_LIMITS`.
* Each checkpoint directory routes to the GPU path's loader of the real
  checkpoint it stands for: `QueryPlanPredictor._load_model` picks a loader by
  substrings of the model name, a local directory's full path included.
* The checkpoints load with the Hub offline and an empty Hugging Face cache.
* Tests marked `real_ckpt` run only with `SICE_REAL_CKPT_TESTS=1`.

It imports no JAX module: the GPU path's environment runs it too.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys

import pytest
import transformers
import utilsLLM

import tiny_hf

_ENC = ("bert", "electra", "albert", "mobilebert", "modernbert", "deberta-v2")
# `encode("ab")`, as tokens.
_TOKENS = {
    **dict.fromkeys(_ENC, ["[CLS]", "a", "b", "[SEP]"]),
    "roberta": ["<s>", "a", "b", "</s>"],
    "llama": ["<bos>", "a", "b"],
    "opt": ["<bos>", "a", "b"],
    **dict.fromkeys(("qwen2", "gpt_neo", "gpt_neox", "gpt2"), ["a", "b"]),
}
_NONE = int(1e30)  # transformers' "no limit"
# (tokenizer.model_max_length, config.max_position_embeddings)
_LIMITS = {
    "bert": (_NONE, 512),
    "roberta": (512, 514),
    "electra": (512, 512),
    "albert": (512, 512),
    "mobilebert": (_NONE, 512),
    "modernbert": (1024, 1024),
    "deberta-v2": (_NONE, 512),
    "qwen2": (4096, 128),
    "llama": (4096, 128),
    "gpt_neo": (4096, 128),
    "gpt_neox": (_NONE, 128),
    "opt": (_NONE, 128),
    "gpt2": (4096, 128),
}
# The real checkpoint each tiny one stands for (BERT: the paper's BERT-2).
_REAL = {
    "bert": "google/bert_uncased_L-2_H-256_A-4",
    "roberta": "distilbert/distilroberta-base",
    "electra": "google/electra-small-discriminator",
    "albert": "albert/albert-base-v2",
    "mobilebert": "google/mobilebert-uncased",
    "modernbert": "answerdotai/ModernBERT-base",
    "deberta-v2": "microsoft/deberta-v3-small",
    "qwen2": "Qwen/Qwen2.5-0.5B",
    "llama": "meta-llama/Llama-3.2-1B",
    "gpt_neo": "EleutherAI/gpt-neo-125m",
    "gpt_neox": "EleutherAI/pythia-14m",
    "opt": "facebook/opt-125m",
    "gpt2": "openai-community/gpt2",
}
# Run with the checkpoint directories as arguments.
_LOAD_EACH = """
import sys
import transformers

for path in sys.argv[1:]:
  transformers.AutoConfig.from_pretrained(path)
  transformers.AutoTokenizer.from_pretrained(path)
  _, loaded = transformers.AutoModel.from_pretrained(
      path, output_loading_info=True
  )
  assert not loaded["missing_keys"], (path, loaded["missing_keys"])
print("ok", len(sys.argv) - 1)
"""


@pytest.fixture(scope="module")
def tiny_dirs(tmp_path_factory):
  """Every tiny checkpoint, each in a directory of its own named `ckpt<N>`."""
  return {
      model_type: tiny_hf.make_checkpoint(
          model_type, tmp_path_factory.mktemp("ckpt")
      )
      for model_type in tiny_hf.MODEL_TYPES
  }


class _Loaders:
  """A stand-in `QueryPlanPredictor`: each `_load_*` method returns its name."""

  def __getattr__(self, name):
    if not name.startswith("_load_"):
      raise AttributeError(name)
    return lambda *args, **kwargs: name


def _gpu_loader(model_name: str) -> str:
  """The `QueryPlanPredictor._load_*_model` method the GPU path would call."""
  load_model = utilsLLM.QueryPlanPredictor._load_model
  # The arguments after `self` and `model_name`: the choice reads none of them.
  others = list(inspect.signature(load_model).parameters)[2:]
  return load_model(_Loaders(), model_name, **dict.fromkeys(others))


@pytest.mark.parametrize("model_type", tiny_hf.MODEL_TYPES)
def test_tokenizers_add_family_specials(tiny_dirs, model_type):
  tok = transformers.AutoTokenizer.from_pretrained(tiny_dirs[model_type])
  cfg = transformers.AutoConfig.from_pretrained(tiny_dirs[model_type])
  assert tok.convert_ids_to_tokens(tok.encode("ab")) == _TOKENS[model_type]
  with_types = model_type in _ENC and model_type != "modernbert"
  assert ("token_type_ids" in tok("ab")) == with_types
  limits = (tok.model_max_length, cfg.max_position_embeddings)
  assert limits == _LIMITS[model_type]
  sizes = (cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size)
  assert sizes == (2, 64, 128)
  assert cfg.pad_token_id is None or tok.pad_token_id == cfg.pad_token_id


@pytest.mark.parametrize("model_type", tiny_hf.MODEL_TYPES)
def test_tiny_dirs_route_like_real_checkpoints(tiny_dirs, model_type):
  want = _gpu_loader(_REAL[model_type])
  assert _gpu_loader(str(tiny_dirs[model_type])) == want


@pytest.mark.slow
def test_tiny_checkpoints_load_offline(tiny_dirs, tmp_path):
  cache = tmp_path / "cache"
  cache.mkdir()
  proc = subprocess.run(
      [sys.executable, "-c", _LOAD_EACH, *map(str, tiny_dirs.values())],
      env=dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_CACHE=str(cache)),
      capture_output=True,
      text=True,
      timeout=600,
  )
  assert proc.returncode == 0, proc.stderr
  assert proc.stdout.split()[-2:] == ["ok", "13"]
  assert not any(cache.iterdir())


@pytest.mark.real_ckpt
def test_real_ckpt_tests_run_only_when_opted_in():
  assert os.environ.get("SICE_REAL_CKPT_TESTS") == "1"
