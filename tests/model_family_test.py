# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for `model_family`, the window rule that both paths share.

The window-length table holds 33 checkpoints, read offline from their
tokenizer and configuration files, then Qwen2.5-7B and a configuration
without positions. For the 20 encoders, the rule gives the length that the
GPU path's loaders give them. The name token of causal decoders' runs
(`mean_pool_log_file`) is tested here too.

It imports no JAX and no torch: the GPU path's environment runs it too.
"""

from __future__ import annotations

import os
import subprocess
import sys
import types

import pytest

import model_family

_EXPERIMENTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"
)
_NONE = int(1e30)  # transformers' "no limit"
# (tokenizer limit, model_type, max_position_embeddings, pad_token_id, L by
# the rule, L of the GPU loaders): the 20 encoders, then the decoders.
_ROWS = [
    (_NONE, "bert", 512, 0, 512, 512),  # google/bert_uncased_L-2_H-256_A-4
    (_NONE, "bert", 512, 0, 512, 512),  # google/bert_uncased_L-4_H-768_A-12
    (512, "bert", 512, 0, 512, 512),  # sentence-transformers/all-MiniLM-L12-v2
    (512, "bert", 512, 0, 512, 512),  # google-bert/bert-base-uncased
    (_NONE, "bert", 512, 0, 512, 512),  # microsoft/MiniLM-L12-H384-uncased
    (512, "bert", 512, 0, 512, 512),  # s-t/paraphrase-TinyBERT-L6-v2
    (512, "roberta", 514, 1, 512, 512),  # FacebookAI/roberta-base
    (512, "roberta", 514, 1, 512, 512),  # distilbert/distilroberta-base
    (512, "xlm-roberta", 514, 1, 512, 512),  # FacebookAI/xlm-roberta-base
    (512, "electra", 512, 0, 512, 512),  # google/electra-small-discriminator
    (512, "electra", 512, 0, 512, 512),  # google/electra-base-generator
    (512, "albert", 512, 0, 512, 512),  # albert/albert-base-v2
    (512, "albert", 512, 0, 512, 512),  # s-t/paraphrase-albert-base-v2
    (_NONE, "deberta-v2", 512, 0, 512, 512),  # microsoft/deberta-v3-small
    (_NONE, "mobilebert", 512, 0, 512, 512),  # google/mobilebert-uncased
    (8192, "modernbert", 8192, 50283, 8192, 8192),  # ModernBERT-base
    (512, "distilbert", 512, 0, 512, 512),  # distilbert-base-uncased
    (512, "distilbert", 512, 0, 512, 512),  # s-t/multi-qa-distilbert-cos-v1
    (512, "mpnet", 514, 1, 512, 512),  # sentence-transformers/all-mpnet-base-v2
    (512, "mpnet", 514, 1, 512, 512),  # microsoft/mpnet-base
    (32768, "qwen2", 131072, None, 32768, 32768),  # Qwen/Qwen2-0.5B
    (131072, "qwen2", 32768, None, 32768, 131072),  # Qwen/Qwen2.5-0.5B
    (32768, "qwen2", 32768, None, 32768, 32768),  # Qwen/Qwen1.5-0.5B
    (131072, "qwen2", 32768, None, 32768, 131072),  # Qwen2.5-0.5B-Instruct
    (131072, "llama", 131072, None, 131072, 131072),  # meta-llama/Llama-3.2-1B
    (_NONE, "llama", 2048, None, 2048, 2048),  # HuggingFaceTB/SmolLM-135M
    (8192, "llama", 8192, None, 8192, 8192),  # HuggingFaceTB/SmolLM2-135M
    (8192, "llama", 8192, 2, 8192, 8192),  # SmolLM2-360M-Instruct
    (1024, "gpt2", 1024, None, 1024, 1024),  # openai-community/gpt2
    (1024, "gpt2", 1024, None, 1024, 1024),  # distilbert/distilgpt2
    (2048, "gpt_neo", 2048, None, 2048, 2048),  # EleutherAI/gpt-neo-125m
    (_NONE, "gpt_neox", 2048, None, 2048, 2048),  # EleutherAI/pythia-14m
    (_NONE, "opt", 2048, 1, 2048, 2048),  # facebook/opt-125m
    (131072, "qwen2", 131072, None, 131072, 131072),  # Qwen/Qwen2.5-7B
    (_NONE, "bert", None, None, 512, None),  # a configuration without positions
]
_CAUSAL_TYPES = (
    "qwen2", "llama", "gpt_neo", "gpt_neox", "opt", "gpt2", "gemma", "qwen3",
    "mistral",
)  # fmt: skip
_OTHER_TYPES = (
    "bert", "roberta", "xlm-roberta", "electra", "albert", "mobilebert",
    "modernbert", "deberta-v2", "distilbert", "mpnet", "unknown-x",
)  # fmt: skip
# Prints whether "jax", "torch" and "transformers" are in sys.modules.
_IMPORT_MODEL_FAMILY = (
    "import sys, model_family;"
    " print(*(m in sys.modules for m in ('jax', 'torch', 'transformers')))"
)


def _cfg(model_type, positions, pad_token_id):
  return types.SimpleNamespace(
      model_type=model_type,
      max_position_embeddings=positions,
      pad_token_id=pad_token_id,
  )


@pytest.mark.parametrize("row", _ROWS)
def test_window_length_table(row):
  assert model_family.window_length(row[0], _cfg(*row[1:4])) == row[4]


@pytest.mark.parametrize("row", _ROWS[:20])
def test_rule_equals_gpu_caps_for_encoders(row):
  config = _cfg(*row[1:4])
  assert (
      model_family.window_length(row[0], config)
      == model_family.gpu_window_length(row[0], config)
      == row[5]
  )


@pytest.mark.parametrize(
    "model_type,causal",
    [(t, True) for t in _CAUSAL_TYPES] + [(t, False) for t in _OTHER_TYPES],
)
def test_is_causal_decoder(model_type, causal):
  config = types.SimpleNamespace(model_type=model_type)
  assert model_family.is_causal_decoder(config) is causal
  config = types.SimpleNamespace(model_type=model_type, is_decoder=True)
  assert model_family.is_causal_decoder(config) is True


def test_window_stride():
  strides = [model_family.window_stride(n) for n in (512, 2048, 32768)]
  assert strides == [409, 1638, 26214]


def test_mean_pool_log_file():
  assert (
      model_family.mean_pool_log_file("logs/p/T/a_seed1.log")
      == "logs/p/T/a_meanPool_seed1.log"
  )
  assert (
      model_family.mean_pool_log_file("logs/p/T/a_meanPool_seed1.log")
      == "logs/p/T/a_meanPool_seed1.log"
  )
  assert model_family.mean_pool_log_file("a.log") == "a_meanPool.log"


def test_model_family_import_is_light():
  proc = subprocess.run(
      [sys.executable, "-c", _IMPORT_MODEL_FAMILY],
      cwd=_EXPERIMENTS,
      capture_output=True,
      text=True,
  )
  assert proc.returncode == 0, proc.stderr
  assert proc.stdout.split() == ["False", "False", "False"]
