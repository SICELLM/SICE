# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The window rule that the GPU and TPU paths share, and causal decoders.

A plan's tokens are cut into windows of L tokens that start
`window_stride(L)` tokens apart. L is the model's own maximum input length
(`window_length`): the smaller of its tokenizer's `model_max_length` and the
positions its configuration can use, or `DEFAULT_WINDOW_LENGTH` when neither
limits it. The TPU path windows every model family by this rule.
`gpu_window_length` is the rule for causal decoders (`is_causal_decoder`)
and, for every other model, the length that the GPU path's model loaders
give it, which is the rule's for every encoder checked. A causal decoder's
runs carry `MEAN_POOL_TAG` in their file names (`mean_pool_log_file`).

Importing this module imports neither JAX nor torch nor transformers: both
paths import it, and only `is_causal_decoder` reads transformers' tables of
model types, when it is called.
"""

from __future__ import annotations

import os
import re
from typing import Any

DEFAULT_WINDOW_LENGTH = 512
# A tokenizer limit above this is no limit: transformers stores int(1e30)
# when a checkpoint names none (google/bert_uncased_*, Pythia, OPT).
NO_TOKENIZER_LIMIT = 1_000_000
# The window stride as a fraction of the window length
# (`QueryPlanPredictor(window_stride_ratio=0.8)` in train.py).
WINDOW_STRIDE_RATIO = 0.8
# Model types whose position ids start at pad_token_id + 1 (transformers'
# `create_position_ids_from_input_ids`): their max_position_embeddings counts
# pad_token_id + 1 positions that no token uses. OPT's configuration already
# leaves out its offset of 2.
PADDING_OFFSET_MODEL_TYPES = frozenset({
    "roberta", "xlm-roberta", "xlm-roberta-xl", "camembert", "data2vec-text",
    "longformer", "roberta-prelayernorm", "xmod", "mpnet", "ibert", "luke",
    "markuplm",
})  # fmt: skip
# The name token of a causal decoder's runs, which read the mean of a
# window's real tokens: their files never take the names of a run that read
# position 0.
MEAN_POOL_TAG = "_meanPool"
# The seed suffix of run_main.sh's log names (`..._cx2_seed42.log`).
_SEED_SUFFIX = re.compile(r"_seed\d+$")


def is_causal_decoder(config: Any) -> bool:
    """Whether a configuration is a causal (decoder-only) language model.

    Its model type has a causal-LM head class in transformers and no
    masked-LM head class, or the configuration runs as a decoder
    (`is_decoder`). Encoders that can also run as decoders (BERT, RoBERTa,
    ELECTRA) have both head classes; ALBERT, MobileBERT, ModernBERT and
    DeBERTa-v2 have a masked-LM head only; a remote-code type in neither
    table counts as an encoder.

    Args:
        config: A Hugging Face configuration (`model_type`, `is_decoder`).

    Returns:
        True for a causal decoder.
    """
    from transformers.models.auto.modeling_auto import (
        MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
        MODEL_FOR_MASKED_LM_MAPPING_NAMES,
    )

    if getattr(config, "is_decoder", False):
        return True
    model_type = getattr(config, "model_type", "") or ""
    return (
        model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
        and model_type not in MODEL_FOR_MASKED_LM_MAPPING_NAMES
    )


def usable_positions(config: Any) -> int | None:
    """The positions a window can use, or None if the configuration has none.

    `max_position_embeddings`, minus `pad_token_id + 1` (a pad id of 1 when
    unset) for `PADDING_OFFSET_MODEL_TYPES`: RoBERTa's 514 give 512.

    Args:
        config: A Hugging Face configuration.

    Returns:
        The usable positions.
    """
    positions = getattr(config, "max_position_embeddings", None)
    if not positions:
        return None
    positions = int(positions)
    if getattr(config, "model_type", "") in PADDING_OFFSET_MODEL_TYPES:
        pad = getattr(config, "pad_token_id", None)
        positions -= (1 if pad is None else int(pad)) + 1
    return positions


def window_length(tokenizer_max_length: int, config: Any) -> int:
    """The window length L of a model, the rule both paths share.

    Args:
        tokenizer_max_length: The tokenizer's `model_max_length` as loaded;
            above `NO_TOKENIZER_LIMIT` it is no limit.
        config: The model's Hugging Face configuration.

    Returns:
        The smaller of the tokenizer's limit and `usable_positions(config)`,
        or `DEFAULT_WINDOW_LENGTH` when neither limits.
    """
    limits = []
    if tokenizer_max_length and tokenizer_max_length <= NO_TOKENIZER_LIMIT:
        limits.append(int(tokenizer_max_length))
    positions = usable_positions(config)
    if positions:
        limits.append(positions)
    return min(limits) if limits else DEFAULT_WINDOW_LENGTH


def gpu_window_length(tokenizer_max_length: int, config: Any) -> int:
    """The rule for causal decoders, else the GPU path's loaders' length.

    A causal decoder takes `window_length`. Every other model keeps its
    tokenizer's limit, which the GPU path's encoder loaders replace by
    `max_position_embeddings` when it is above `NO_TOKENIZER_LIMIT`
    (`QueryPlanPredictor`'s `_load_bert_model`, `_load_modernbert_model`,
    `_load_sentence_transformers_model` and `_load_generic_model`).

    Args:
        tokenizer_max_length: The tokenizer's `model_max_length` as loaded.
        config: The model's Hugging Face configuration.

    Returns:
        The window length.
    """
    if is_causal_decoder(config):
        return window_length(tokenizer_max_length, config)
    positions = getattr(config, "max_position_embeddings", None)
    if tokenizer_max_length > NO_TOKENIZER_LIMIT and positions:
        return int(positions)
    return int(tokenizer_max_length)


def window_stride(length: int) -> int:
    """The distance between the starts of windows of `length` tokens."""
    return int(length * WINDOW_STRIDE_RATIO)


def mean_pool_log_file(path: str) -> str:
    """A log or result path, named as a causal decoder's run names it.

    `MEAN_POOL_TAG` goes before the name's trailing `_seed<N>`, or before
    the extension when there is none. A name that carries the tag there
    already is returned unchanged.

    Args:
        path: The path, e.g. `--log_file`'s
            `logs/postgres/Train_tpch_Test_tpch/sice_full_M_b4_cx2_seed42.log`.

    Returns:
        The tagged path, e.g. `..._cx2_meanPool_seed42.log`.
    """
    root, extension = os.path.splitext(path)
    seed = _SEED_SUFFIX.search(root)
    stem, suffix = (root[: seed.start()], seed.group()) if seed else (root, "")
    if not stem.endswith(MEAN_POOL_TAG):
        stem += MEAN_POOL_TAG
    return f"{stem}{suffix}{extension}"
