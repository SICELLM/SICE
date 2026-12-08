# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tiny random Hugging Face checkpoints of the model families SICE runs.

`make_checkpoint` writes one, offline, into a local directory that
`transformers`' `from_pretrained`, the GPU path's loaders and the TPU path's
loaders read: `config.json`, re-drawn weights and a character-level
tokenizer.

* Configurations (`tiny_config`): 2 layers, hidden size 64, 4 attention heads
  (Qwen2 and Llama: 2 key-value heads), intermediate size 128, a vocabulary of
  128, each family's own options at small sizes and its default dropout
  rates.
* Tokenizers (`char_tokenizer`): the family's special tokens, then one token
  per printable ASCII character. They add the special tokens the real
  tokenizers add. The BERT-type encoders other than ModernBERT return
  `token_type_ids` and the others do not, as with the real tokenizers:
  ModernBERT's model rejects them, and GPT-Neo would add
  `wte[token_type_ids]` to every position. The encoders' input limits are of
  the kind their real tokenizers have. The decoders' have no limit or one
  above their 128 positions, so that the positions bound their windows, as
  Qwen2.5-0.5B's do (131,072 tokens against 32,768 positions).
* Weights (`redraw_weights`): far from Hugging Face's small initialisation,
  which makes attention almost uniform and hides bugs.

The GPU path picks a loader by substrings of the model name, a directory's
whole path included (`utilsLLM.QueryPlanPredictor._load_model`). A checkpoint
directory is `<parent>/<model_type>-tiny`, so `parent` must name no family:
`tmp_path_factory.mktemp("ckpt")` does not, while `tmp_path` holds the name
of the test.
"""

from __future__ import annotations

from collections.abc import Mapping
import pathlib
from typing import Any

import tokenizers
from tokenizers import models
from tokenizers import pre_tokenizers
from tokenizers import processors
import torch
import transformers

MODEL_TYPES = (
    "bert", "roberta", "electra", "albert", "mobilebert", "modernbert",
    "deberta-v2", "qwen2", "llama", "gpt_neo", "gpt_neox", "opt", "gpt2",
)  # fmt: skip
# Saved in their `AutoModelForCausalLM` layout; the encoders in `AutoModel`'s.
_DECODERS = frozenset({"qwen2", "llama", "gpt_neo", "gpt_neox", "opt", "gpt2"})

_SIZES = {
    "vocab_size": 128,
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "intermediate_size": 128,
}
_DECODER_IDS = {"bos_token_id": 2, "eos_token_id": 3}
# `AutoConfig.for_model` arguments. Every special token id is the tokenizer's
# (`_TOKENIZERS`); ALBERT's and ModernBERT's BOS and EOS are [CLS] and [SEP],
# as in their real configurations.
_CONFIGS: dict[str, dict[str, Any]] = {
    "bert": {**_SIZES, "pad_token_id": 0},
    "roberta": {
        **_SIZES,
        "max_position_embeddings": 514,
        "pad_token_id": 1,
        "bos_token_id": 0,
        "eos_token_id": 2,
    },
    "electra": {**_SIZES, "embedding_size": 32, "pad_token_id": 0},
    "albert": {
        **_SIZES,
        "embedding_size": 32,
        "pad_token_id": 0,
        "bos_token_id": 2,
        "eos_token_id": 3,
    },
    "mobilebert": {
        **_SIZES,
        "embedding_size": 32,
        "intra_bottleneck_size": 32,
        "true_hidden_size": 32,
        "num_feedforward_networks": 1,
        "intermediate_size": 64,
        "pad_token_id": 0,
    },
    "modernbert": {
        **_SIZES,
        "max_position_embeddings": 1024,
        "local_attention": 16,
        "pad_token_id": 0,
        "bos_token_id": 2,
        "eos_token_id": 3,
        "cls_token_id": 2,
        "sep_token_id": 3,
    },
    # DeBERTa-v3-small's attention.
    "deberta-v2": {
        **_SIZES,
        "relative_attention": True,
        "position_biased_input": False,
        "pos_att_type": ["p2c", "c2p"],
        "position_buckets": 32,
        "max_relative_positions": -1,
        "share_att_key": True,
        "norm_rel_ebd": "layer_norm",
        "pad_token_id": 0,
    },
    "qwen2": {
        **_SIZES,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        "pad_token_id": 3,
        **_DECODER_IDS,
    },
    "llama": {
        **_SIZES,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        **_DECODER_IDS,
    },
    # Layer 0 attends globally, layer 1 within a window of 8 tokens.
    "gpt_neo": {
        "vocab_size": 128,
        "hidden_size": 64,
        "num_layers": 2,
        "num_heads": 4,
        "intermediate_size": 128,
        "attention_types": [[["global", "local"], 1]],
        "window_size": 8,
        "max_position_embeddings": 128,
        **_DECODER_IDS,
    },
    "gpt_neox": {
        **_SIZES,
        "rotary_pct": 0.25,
        "max_position_embeddings": 128,
        **_DECODER_IDS,
    },
    "opt": {
        "vocab_size": 128,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "ffn_dim": 128,
        "word_embed_proj_dim": 64,
        "layerdrop": 0.0,
        "max_position_embeddings": 128,
        "pad_token_id": 0,
        **_DECODER_IDS,
    },
    "gpt2": {
        "vocab_size": 128,
        "n_embd": 64,
        "n_layer": 2,
        "n_head": 4,
        "n_inner": 128,
        "n_positions": 128,
        **_DECODER_IDS,
    },
}

# The 95 printable ASCII characters; their ids follow the special tokens'.
_CHARACTERS = tuple(chr(code) for code in range(32, 127))
_BERT_TOKENS = (
    ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"),
    "[CLS] $A [SEP]",
    {
        "pad_token": "[PAD]",
        "unk_token": "[UNK]",
        "cls_token": "[CLS]",
        "sep_token": "[SEP]",
        "mask_token": "[MASK]",
    },
)
_ROBERTA_TOKENS = (
    ("<s>", "<pad>", "</s>", "<unk>", "<mask>"),
    "<s> $A </s>",
    {
        "bos_token": "<s>",
        "pad_token": "<pad>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "mask_token": "<mask>",
        "cls_token": "<s>",
        "sep_token": "</s>",
    },
)


def _decoder_tokens(
    template: str | None, pad: str | None
) -> tuple[tuple[str, ...], str | None, dict[str, str]]:
  """A decoder's special tokens, its template and its tokens' roles."""
  roles = {"unk_token": "<unk>", "bos_token": "<bos>", "eos_token": "<eos>"}
  if pad is not None:
    roles["pad_token"] = pad
  return ("<pad>", "<unk>", "<bos>", "<eos>"), template, roles


# Per model type: the special tokens in id order (from 0), the template that
# adds them to a text (None: none), and their roles. A decoder has a padding
# token only where the real one has: Qwen2.5 pads with its EOS, OPT with its
# own; the GPU path pads the others with EOS.
_TOKENIZERS = {
    **dict.fromkeys(
        ("bert", "electra", "albert", "mobilebert", "modernbert", "deberta-v2"),
        _BERT_TOKENS,
    ),
    "roberta": _ROBERTA_TOKENS,
    "qwen2": _decoder_tokens(None, pad="<eos>"),
    "llama": _decoder_tokens("<bos> $A", pad=None),
    "gpt_neo": _decoder_tokens(None, pad=None),
    "gpt_neox": _decoder_tokens(None, pad=None),
    "opt": _decoder_tokens("<bos> $A", pad="<pad>"),
    "gpt2": _decoder_tokens(None, pad=None),
}
# Their real tokenizers return no `token_type_ids`.
_WITHOUT_TOKEN_TYPES = _DECODERS | {"roberta", "modernbert"}
# `make_checkpoint`'s tokenizer limits (None: no limit).
_MODEL_MAX_LENGTHS = {
    "bert": None,
    "roberta": 512,
    "electra": 512,
    "albert": 512,
    "mobilebert": None,
    "modernbert": 1024,
    "deberta-v2": None,
    "qwen2": 4096,
    "llama": 4096,
    "gpt_neo": 4096,
    "gpt_neox": None,
    "opt": None,
    "gpt2": 4096,
}


def tiny_config(
    model_type: str, **overrides: Any
) -> transformers.PretrainedConfig:
  """The tiny configuration of a model type of `MODEL_TYPES`.

  Its dropout rates are transformers' defaults: 0.1 for BERT, RoBERTa,
  ELECTRA, DeBERTa-v2, GPT-2 and OPT's `dropout`; MobileBERT 0 (hidden) and
  0.1 (attention); 0 for ALBERT, ModernBERT, GPT-Neo, GPT-NeoX, Qwen2, Llama
  and OPT's `attention_dropout`. A test that needs a dropout site to draw
  sets its rate above 0: `nnx.Dropout` draws no key at rate 0.

  Args:
    model_type: The `config.model_type`.
    **overrides: Configuration fields that replace the tiny values.

  Returns:
    The configuration.

  Raises:
    KeyError: For a model type outside `MODEL_TYPES`.
  """
  return transformers.AutoConfig.for_model(
      model_type, **{**_CONFIGS[model_type], **overrides}
  )


def char_tokenizer(
    model_type: str, model_max_length: int | None
) -> transformers.PreTrainedTokenizerFast:
  """A tokenizer with one token per character and the family's special tokens.

  Its ids are the special tokens' (in the family's order, from 0), then the
  95 printable ASCII characters'. Every other character is the unknown token.

  Args:
    model_type: A model type of `MODEL_TYPES`.
    model_max_length: The tokenizer's input limit; None for no limit.

  Returns:
    The tokenizer, which `save_pretrained` writes as `tokenizer.json` and the
    configuration files `AutoTokenizer` reads.
  """
  specials, template, roles = _TOKENIZERS[model_type]
  vocab = {token: i for i, token in enumerate(specials + _CHARACTERS)}
  backend = tokenizers.Tokenizer(
      models.WordLevel(vocab, unk_token=roles["unk_token"])
  )
  # One piece per character, newlines included.
  backend.pre_tokenizer = pre_tokenizers.Split(
      tokenizers.Regex(r"[\s\S]"), behavior="isolated"
  )
  if template is not None:
    backend.post_processor = processors.TemplateProcessing(
        single=template,
        special_tokens=[(t, vocab[t]) for t in template.split() if t != "$A"],
    )
  options: dict[str, Any] = dict(roles)
  if model_type in _WITHOUT_TOKEN_TYPES:
    options["model_input_names"] = ["input_ids", "attention_mask"]
  if model_max_length is not None:
    options["model_max_length"] = model_max_length
  return transformers.PreTrainedTokenizerFast(
      tokenizer_object=backend, **options
  )


def redraw_weights(model: torch.nn.Module, *, seed: int) -> None:
  """Re-draws every floating-point parameter of `model` in place.

  Matrices (embedding tables included) are drawn N(0, 0.2²), biases
  N(0, 0.1²) and normalisation weights 1 + N(0, 0.1²), in float32 from
  `torch.Generator().manual_seed(seed)`, in `named_parameters()` order (a
  tied parameter once); buffers are left alone. The same seed and parameter
  shapes give the same weights, whatever else the configurations set.

  Args:
    model: The model.
    seed: The generator's seed.

  Raises:
    ValueError: For a parameter that is neither a matrix nor one-dimensional.
  """
  generator = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for name, param in model.named_parameters():
      if not param.is_floating_point():
        continue
      if param.ndim not in (1, 2):
        raise ValueError(
            f"No rule re-draws {name!r} of shape {tuple(param.shape)}."
        )
      noise = torch.randn(param.shape, generator=generator)
      if param.ndim == 2:
        param.copy_(0.2 * noise)
      elif name.rsplit(".", 1)[-1] == "bias":
        param.copy_(0.1 * noise)
      else:  # The weight of a LayerNorm, RMSNorm or MobileBERT's NoNorm.
        param.copy_(1.0 + 0.1 * noise)


def make_checkpoint(
    model_type: str,
    parent: pathlib.Path,
    *,
    overrides: Mapping[str, Any] | None = None,
    seed: int = 0,
    weights: str = "safetensors",
) -> pathlib.Path:
  """Writes a tiny checkpoint of `model_type`, offline.

  Args:
    model_type: A model type of `MODEL_TYPES`.
    parent: The directory to write it under; its path must name no family.
    overrides: Configuration fields that replace the tiny values
      (`tiny_config`).
    seed: Seeds the model's construction and `redraw_weights`.
    weights: The weight file: "safetensors" (`model.safetensors`) or "bin"
      (`pytorch_model.bin`).

  Returns:
    `<parent>/<model_type>-tiny`, holding `config.json`, the weights in the
    `AutoModelForCausalLM` layout for the decoders and the `AutoModel` layout
    for the encoders, and the tokenizer (`char_tokenizer`).

  Raises:
    ValueError: If `weights` is neither "safetensors" nor "bin".
  """
  if weights not in ("safetensors", "bin"):
    raise ValueError(
        f"weights must be 'safetensors' or 'bin', not {weights!r}."
    )
  config = tiny_config(model_type, **(overrides or {}))
  auto_model = (
      transformers.AutoModelForCausalLM
      if model_type in _DECODERS
      else transformers.AutoModel
  )
  # Seeded without changing the caller's random state.
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(seed)
    model = auto_model.from_config(config)
  redraw_weights(model, seed=seed)
  path = pathlib.Path(parent) / f"{model_type}-tiny"
  model.save_pretrained(path, safe_serialization=weights == "safetensors")
  char_tokenizer(model_type, _MODEL_MAX_LENGTHS[model_type]).save_pretrained(
      path
  )
  return path
