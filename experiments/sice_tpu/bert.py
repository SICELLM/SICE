# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Frozen BERT-family encoders for the SICE recipe, adapted by LoRA.

SICE runs every window of a plan's token sequence through a pretrained
Hugging Face `BertModel` whose weights are frozen; only LoRA adapters on the
attention `query` and `value` projections of every layer train. This module
reproduces `BertModel` in Flax NNX (eval and train mode): absolute position
ids 0..T-1 in every window, token type 0, an additive key-padding mask, exact
(erf) GELU, post-LayerNorm residual blocks, and dropout after the embedding
LayerNorm, on the attention probabilities, and on the self-output and
FFN-output dense layers before their residual LayerNorm. The pooler is not
built; SICE uses the last hidden state.

`RobertaModel` and `ElectraModel` have BERT's layers and differ only in
their embeddings, which the same modules compute: RoBERTa's position ids
start at `pad_token_id + 1` (those Hugging Face derives from the ids of a
right-padded window's real tokens), and ELECTRA's tables and LayerNorm are
E = `embedding_size` wide, projected to the hidden size after the embedding
dropout when E differs from it.

`AlbertModel` (one layer group of one layer, as every public checkpoint
has) runs ELECTRA's embeddings, projected to the hidden size whatever E
(`embedding_hidden_mapping_in`), then one BERT layer at every depth
(`BertConfig.shared_layers`): `BertEncoder.layers` holds that one layer
`num_layers` times, and NNX keeps one copy of its state, under `layers.0`.
The layer has no dropout after its FFN output (Hugging Face builds one but
never calls it), and its activation is exact or tanh GELU (`gelu_new`).

`BertEncoder` holds only the frozen weights (`nnx.Param`): its dropouts have
no RNG state and its projections are `nn_utils.FrozenLinear`s.
`load_pretrained` builds it, loads every frozen weight strictly, then
attaches PEFT's LoRA (`lora.py`) to the `query` and `value` projections
(`LORA_TARGETS`) and the dropout streams (`lora.attach_training_modules`);
the adapters (`nnx.LoRAParam`) sit at `layers.{i}.query` and `.value`
(ALBERT's two at `layers.0`, applied at every depth, each call with a new
dropout mask). The checkpoint is found and read by `loader` (safetensors and
Flax msgpack without torch) and mapped by BERT's name table (`name_table`,
`CHECKPOINT_PREFIXES`, `is_ignored`), which `load_torch_weights` and
`export_torch_weights` share.

Precision (`precision.py`): the frozen weights are stored in the policy's
`frozen_param_dtype` and the encoder computes in its `compute_dtype`
(bfloat16 for both by default). The adapters' weights stay float32 and are
cast to the compute dtype where they are used; LayerNorm statistics and the
attention softmax are computed in float32.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import math
import sys
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np

from sice_tpu import families
from sice_tpu import loader
from sice_tpu import lora as lora_lib
from sice_tpu import nn_utils
from sice_tpu import precision

# `lora.LoraConfig`, the PEFT `LoraConfig` of SICE, also as `bert.LoraConfig`,
# which `bert_test`'s `test_lora_config_defaults_are_the_paper_values` pins.
LoraConfig = lora_lib.LoraConfig

# `families.PAPER_BACKBONES`, the three backbones of the SICE paper, also as
# `bert.PAPER_BACKBONES`, whose keys `load_pretrained` takes.
PAPER_BACKBONES = families.PAPER_BACKBONES

# The projections that get LoRA adapters (the GPU path's PEFT
# `target_modules`): the attention query and value of every layer.
LORA_TARGETS = ("query", "value")

# The prefixes of the base model's names in pretraining checkpoints
# (`BertForPreTraining`, `RobertaForMaskedLM`, `ElectraForPreTraining`,
# `AlbertForPreTraining`).
CHECKPOINT_PREFIXES = ("bert.", "roberta.", "electra.", "albert.")

# The model types `BertConfig.from_hf_config` reads.
_MODEL_TYPES = ("bert", "roberta", "electra", "albert")

# HF module names (relative to `encoder.layer.{i}`) of the six linear layers
# of a BERT layer, mapped to the `BertLayer` attribute that holds each.
_LAYER_LINEARS: Mapping[str, str] = {
    "attention.self.query": "query",
    "attention.self.key": "key",
    "attention.self.value": "value",
    "attention.output.dense": "attention_output",
    "intermediate.dense": "intermediate",
    "output.dense": "output",
}
_LAYER_NORMS: Mapping[str, str] = {
    "attention.output.LayerNorm": "attention_layer_norm",
    "output.LayerNorm": "output_layer_norm",
}
# ALBERT's one layer (`AlbertTransformer`'s group 0, inner layer 0) and the
# names of its linear layers and LayerNorms relative to it, mapped as above.
_ALBERT_LAYER = "encoder.albert_layer_groups.0.albert_layers.0"
_ALBERT_LINEARS: Mapping[str, str] = {
    "attention.query": "query",
    "attention.key": "key",
    "attention.value": "value",
    "attention.dense": "attention_output",
    "ffn": "intermediate",
    "ffn_output": "output",
}
_ALBERT_NORMS: Mapping[str, str] = {
    "attention.LayerNorm": "attention_layer_norm",
    "full_layer_layer_norm": "output_layer_norm",
}

# Checkpoint tensors that the encoders, without a pooler, do not use: the
# pooler, the pretraining heads (BERT's, RoBERTa's, ELECTRA's discriminator
# and generator, ALBERT's masked-LM and sentence-order heads) and the id
# buffers.
_IGNORED_PREFIXES = (
    "pooler.",
    "cls.",
    "lm_head.",
    "discriminator_predictions.",
    "generator_predictions.",
    "generator_lm_head.",
    "predictions.",
    "sop_classifier.",
)
_IGNORED_NAMES = frozenset(
    {"embeddings.position_ids", "embeddings.token_type_ids"}
)


def _gelu_new(x: jax.Array) -> jax.Array:
  """Hugging Face's `gelu_new`, GELU's tanh approximation (ALBERT v2's).

  `0.5 x (1 + tanh(t))` with `t = sqrt(2 / pi) (x + 0.044715 x^3)`, computed
  through the exact identity `0.5 (1 + tanh(t)) = sigmoid(2 t)`, so that a
  TPU's approximate `tanh` is not used: ALBERT's one layer, run at every
  depth, would accumulate its error.
  """
  t = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)
  return x * jax.nn.sigmoid(2.0 * t)


# The activations of `BertConfig.hidden_act`, by Hugging Face's names.
_ACTIVATIONS: Mapping[str, Callable[[jax.Array], jax.Array]] = {
    "gelu": nn_utils.gelu_exact,
    "gelu_new": _gelu_new,
}


@dataclasses.dataclass(frozen=True)
class BertConfig:
  """A Hugging Face BERT, RoBERTa, ELECTRA or ALBERT architecture.

  Absolute positions. The fields beyond `BertModel`'s:

  Attributes:
    position_offset: The row of the position table that a window's first
      token reads: RoBERTa's `pad_token_id + 1`, the position Hugging Face
      gives the first real token; 0 for the others.
    embedding_size: ELECTRA's and ALBERT's E, the width of the embedding
      tables and their LayerNorm; None (BERT, RoBERTa) for the hidden size.
    shared_layers: ALBERT's architecture: one layer, which every depth runs,
      without a dropout after its FFN output, and the embeddings projected
      to the hidden size whatever E.
    hidden_act: The FFN's activation: "gelu" (exact) or, for ALBERT only,
      "gelu_new" (tanh).
  """

  vocab_size: int
  hidden_size: int
  num_layers: int
  num_heads: int
  intermediate_size: int
  max_position_embeddings: int = 512
  type_vocab_size: int = 2
  layer_norm_eps: float = 1e-12
  hidden_dropout: float = 0.1
  attention_dropout: float = 0.1
  position_offset: int = 0
  embedding_size: int | None = None
  shared_layers: bool = False
  hidden_act: str = "gelu"

  @property
  def head_dim(self) -> int:
    return self.hidden_size // self.num_heads

  @property
  def embedding_width(self) -> int:
    """The width of the embedding tables and their LayerNorm."""
    return self.embedding_size or self.hidden_size

  @property
  def has_projection(self) -> bool:
    """Whether the embeddings are projected to the hidden size.

    ALBERT's (`embedding_hidden_mapping_in`) always are, ELECTRA's
    (`embeddings_project`) when E differs from the hidden size.
    """
    return self.shared_layers or self.embedding_width != self.hidden_size

  @classmethod
  def from_hf_config(cls, cfg: Mapping[str, Any]) -> BertConfig:
    """Builds the config from a BERT, RoBERTa, ELECTRA or ALBERT `config.json`.

    Missing optional keys take the Hugging Face config defaults (ELECTRA's
    and ALBERT's `embedding_size`: 128; ALBERT's `hidden_act`: "gelu_new",
    and its dropout probabilities: 0). RoBERTa's `position_offset` is
    `pad_token_id + 1` (a pad id of 1 when unset): the positions that
    `model_family.usable_positions` subtracts from `max_position_embeddings`.
    ALBERT's config has `shared_layers`.

    Args:
      cfg: The parsed `config.json`.

    Returns:
      The matching `BertConfig`.

    Raises:
      NotImplementedError: Naming the field, for variants this encoder does
        not implement: another activation, relative positions, a decoder,
        and ALBERT's layouts with several layer groups (`num_hidden_groups`)
        or several layers in a group (`inner_group_num`).
      ValueError: If the config is not a BERT, RoBERTa, ELECTRA or ALBERT
        config.
    """
    model_type = cfg.get("model_type", "bert")
    if model_type not in _MODEL_TYPES:
      raise ValueError(
          "Expected a BERT, RoBERTa, ELECTRA or ALBERT config, got"
          f" model_type={model_type}."
      )
    albert = model_type == "albert"
    # ALBERT's config defaults to tanh GELU and no dropout.
    act, dropout = ("gelu_new", 0.0) if albert else ("gelu", 0.1)
    hidden_act = cfg.get("hidden_act", act)
    checks = [
        (
            "hidden_act",
            hidden_act,
            ("gelu", "gelu_new") if albert else ("gelu",),
        ),
        (
            "position_embedding_type",
            cfg.get("position_embedding_type", "absolute"),
            ("absolute",),
        ),
        ("is_decoder", bool(cfg.get("is_decoder", False)), (False,)),
    ]
    if albert:
      checks += [
          (key, int(cfg.get(key, 1)), (1,))
          for key in ("num_hidden_groups", "inner_group_num")
      ]
    for key, value, supported in checks:
      if value not in supported:
        raise NotImplementedError(
            f"{key}={value!r} is not supported for {model_type} (only"
            f" {' or '.join(map(repr, supported))})."
        )
    position_offset, embedding_size = 0, None
    if model_type == "roberta":
      pad = cfg.get("pad_token_id")
      position_offset = (1 if pad is None else int(pad)) + 1
    elif model_type in ("electra", "albert"):
      embedding_size = int(cfg.get("embedding_size", 128))
    return cls(
        vocab_size=int(cfg["vocab_size"]),
        hidden_size=int(cfg["hidden_size"]),
        num_layers=int(cfg["num_hidden_layers"]),
        num_heads=int(cfg["num_attention_heads"]),
        intermediate_size=int(cfg["intermediate_size"]),
        max_position_embeddings=int(cfg.get("max_position_embeddings", 512)),
        type_vocab_size=int(cfg.get("type_vocab_size", 2)),
        layer_norm_eps=float(cfg.get("layer_norm_eps", 1e-12)),
        hidden_dropout=float(cfg.get("hidden_dropout_prob", dropout)),
        attention_dropout=float(
            cfg.get("attention_probs_dropout_prob", dropout)
        ),
        position_offset=position_offset,
        embedding_size=embedding_size,
        shared_layers=albert,
        hidden_act=hidden_act,
    )


class BertEmbeddings(nnx.Module):
  """Word + token-type-0 + absolute position embeddings, LayerNorm, dropout.

  The tables and the LayerNorm are `config.embedding_width` (E) wide.

  Attributes:
    position_offset: The position row of a window's first token
      (`BertConfig.position_offset`).
    projection: The projection E -> hidden size when the config has one
      (`BertConfig.has_projection`: ALBERT's `embedding_hidden_mapping_in`,
      ELECTRA's `embeddings_project`), else None. `BertEncoder` applies it
      to this block's output in the compute dtype, as Hugging Face's
      `ElectraModel` and `AlbertTransformer` apply it to their embeddings'
      output (after the dropout).
  """

  def __init__(self, config: BertConfig, *, rngs: nnx.Rngs):
    e = config.embedding_width
    self.position_offset = config.position_offset
    self.word_embeddings = nnx.Param(
        nn_utils.frozen_init(rngs.params(), (config.vocab_size, e))
    )
    self.position_embeddings = nnx.Param(
        nn_utils.frozen_init(rngs.params(), (config.max_position_embeddings, e))
    )
    self.token_type_embeddings = nnx.Param(
        nn_utils.frozen_init(rngs.params(), (config.type_vocab_size, e))
    )
    self.layer_norm = nn_utils.LayerNorm(
        e, epsilon=config.layer_norm_eps, param_type=nnx.Param
    )
    self.dropout = nnx.Dropout(config.hidden_dropout)
    self.projection = (
        nn_utils.FrozenLinear(e, config.hidden_size, rngs=rngs)
        if config.has_projection
        else None
    )

  def __call__(self, input_ids: jax.Array, *, deterministic: bool) -> jax.Array:
    """Embeds a batch of windows: positions `position_offset` onwards.

    Args:
      input_ids: [N, T] int token ids.
      deterministic: If True (evaluation), the dropout is off.

    Returns:
      [N, T, E] embeddings, before `projection`.

    Raises:
      ValueError: If the window's positions run beyond the position table.
    """
    seq_len = input_ids.shape[-1]
    start = self.position_offset
    rows = self.position_embeddings.shape[0]
    if start + seq_len > rows:
      raise ValueError(
          f"A window of T={seq_len} tokens takes positions {start} to"
          f" {start + seq_len - 1} (position offset {start}), beyond the"
          f" position table's max_position_embeddings={rows} rows."
      )
    x = jnp.take(self.word_embeddings[...], input_ids, axis=0)
    # Same summation order as HF: (word + token type) + position.
    x = x + self.token_type_embeddings[...][0]
    x = x + self.position_embeddings[...][start : start + seq_len]
    x = self.layer_norm(x)
    return self.dropout(x, deterministic=deterministic)


class BertLayer(nnx.Module):
  """One post-LayerNorm BERT layer (HF `BertLayer`, or ALBERT's `AlbertLayer`).

  The `query` and `value` projections are LoRA targets: they are called
  through `lora.apply`, so they may be replaced by `lora.LoraAdapter`s.
  ALBERT's layer (`BertConfig.shared_layers`) has no dropout after its FFN
  output: Hugging Face's `AlbertLayer` builds one but never calls it.
  """

  def __init__(self, config: BertConfig, *, rngs: nnx.Rngs):
    d, f = config.hidden_size, config.intermediate_size
    self.num_heads = config.num_heads
    self.head_dim = config.head_dim
    self.hidden_act = config.hidden_act
    self.query = nn_utils.FrozenLinear(d, d, rngs=rngs)
    self.key = nn_utils.FrozenLinear(d, d, rngs=rngs)
    self.value = nn_utils.FrozenLinear(d, d, rngs=rngs)
    self.attention_dropout = nnx.Dropout(config.attention_dropout)
    self.attention_output = nn_utils.FrozenLinear(d, d, rngs=rngs)
    self.attention_output_dropout = nnx.Dropout(config.hidden_dropout)
    self.attention_layer_norm = nn_utils.LayerNorm(
        d, epsilon=config.layer_norm_eps, param_type=nnx.Param
    )
    self.intermediate = nn_utils.FrozenLinear(d, f, rngs=rngs)
    self.output = nn_utils.FrozenLinear(f, d, rngs=rngs)
    self.output_dropout = (
        None if config.shared_layers else nnx.Dropout(config.hidden_dropout)
    )
    self.output_layer_norm = nn_utils.LayerNorm(
        d, epsilon=config.layer_norm_eps, param_type=nnx.Param
    )

  def _self_attention(
      self, x: jax.Array, mask_bias: jax.Array, *, deterministic: bool
  ) -> jax.Array:
    """Multi-head self-attention before the output projection.

    The scores are scaled, masked and normalised (softmax) in float32; the
    probabilities go back to the dtype of `x` for their dropout and the
    context matmul.

    Args:
      x: [N, T, D] layer input.
      mask_bias: [N, 1, 1, T] float32 additive bias, 0 on real and
        finfo(float32).min on padded keys.
      deterministic: If True, attention-probability dropout is off.

    Returns:
      [N, T, D] concatenated per-head context vectors.
    """
    n, t, d = x.shape
    shape = (n, t, self.num_heads, self.head_dim)
    q = lora_lib.apply(self.query, x, deterministic=deterministic)
    q = q.reshape(shape)
    k = self.key(x).reshape(shape)
    v = lora_lib.apply(self.value, x, deterministic=deterministic)
    v = v.reshape(shape)
    scores = jnp.einsum("nqhd,nkhd->nhqk", q, k).astype(jnp.float32)
    scores = scores / math.sqrt(self.head_dim)
    probs = jax.nn.softmax(scores + mask_bias, axis=-1).astype(x.dtype)
    probs = self.attention_dropout(probs, deterministic=deterministic)
    return jnp.einsum("nhqk,nkhd->nqhd", probs, v).reshape(n, t, d)

  def __call__(
      self, x: jax.Array, mask_bias: jax.Array, *, deterministic: bool
  ) -> jax.Array:
    """Applies the layer; see `_self_attention` for the arguments."""
    a = self._self_attention(x, mask_bias, deterministic=deterministic)
    a = self.attention_output(a)
    a = self.attention_output_dropout(a, deterministic=deterministic)
    x = self.attention_layer_norm(a + x)
    h = _ACTIVATIONS[self.hidden_act](self.intermediate(x))
    h = self.output(h)
    if self.output_dropout is not None:
      h = self.output_dropout(h, deterministic=deterministic)
    return self.output_layer_norm(h + x)


@functools.partial(nnx.remat, static_argnums=(3,))
def _remat_layer(
    layer: BertLayer, x: jax.Array, mask_bias: jax.Array, deterministic: bool
) -> jax.Array:
  return layer(x, mask_bias, deterministic=deterministic)


class BertEncoder(nnx.Module):
  """HF `BertModel`, `RobertaModel`, `ElectraModel` or `AlbertModel`.

  Without a pooler. Built with frozen weights only;
  `lora.attach_training_modules` adds the LoRA adapters and the dropout
  streams (as `load_pretrained` does).

  Attributes:
    config: The architecture.
    lora_config: The adapters' LoRA configuration, or None (no adapters, or
      none attached yet).
    remat: Whether each layer is rematerialised in the backward pass.
    policy: The precision policy (`precision.py`).
    embeddings: Embedding block.
    layers: The encoder layers, in order; ALBERT's one layer
      (`BertConfig.shared_layers`) at every depth.
  """

  def __init__(
      self,
      config: BertConfig,
      *,
      rngs: nnx.Rngs,
      remat: bool = False,
      policy: precision.Policy = precision.FP32,
  ):
    """Builds the encoder with random frozen weights and no dropout state.

    The weights are `nn_utils.frozen_init` draws and zero biases, not a full
    `BertPreTrainedModel._init_weights` (the std is not read from the config
    and the padding row of the word embeddings is not zeroed); only tests
    use them, since `load_pretrained` overwrites every one.

    Args:
      config: The architecture.
      rngs: Random stream for the weights (`params`, falls back to
        `default`).
      remat: Recompute each layer's activations in the backward pass
        (`nnx.remat`), as the reference's gradient checkpointing does. It
        saves memory and does not change the dropout masks.
      policy: The dtype the frozen weights are stored in and the one the
        encoder computes in. Default: float32 throughout, the reference's
        numerics, which the tests compare against; `load_pretrained` takes
        the run's policy.
    """
    self.config = config
    self.lora_config = None
    self.remat = remat
    self.policy = policy
    self.embeddings = BertEmbeddings(config, rngs=rngs)
    if config.shared_layers:
      # One module at every depth: NNX keeps one copy of its state, under
      # `layers/0`, and each depth calls it.
      layers = [BertLayer(config, rngs=rngs)] * config.num_layers
    else:
      layers = [BertLayer(config, rngs=rngs) for _ in range(config.num_layers)]
    self.layers = nnx.List(layers)
    # The frozen weights are drawn in float32, the same draws under every
    # policy, and stored in the policy's dtype.
    for _, variable in nnx.iter_graph(self):
      if isinstance(variable, nnx.Param):
        variable.set_value(variable[...].astype(policy.frozen_param_dtype))

  def __call__(
      self,
      input_ids: jax.Array,
      attention_mask: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Encodes a batch of token windows.

    Args:
      input_ids: [N, T] int token ids; T <= max_position_embeddings -
        position_offset.
      attention_mask: [N, T] bool or int, 1 for real tokens, 0 for padding.
      deterministic: If True (evaluation), every dropout is off.

    Returns:
      [N, T, D] last hidden state, in the policy's compute dtype.
    """
    x = self.embeddings(input_ids, deterministic=deterministic)
    x = x.astype(self.policy.compute_dtype)
    if self.embeddings.projection is not None:
      # ELECTRA's or ALBERT's projection to the hidden size: a matmul, in
      # the compute dtype.
      x = self.embeddings.projection(x)
    # HF adds finfo.min to the scores of padded keys (in float32 here).
    mask_bias = jnp.where(
        attention_mask.astype(bool), 0.0, jnp.finfo(jnp.float32).min
    ).astype(jnp.float32)[:, None, None, :]
    for layer in self.layers:
      if self.remat:
        x = _remat_layer(layer, x, mask_bias, deterministic)
      else:
        x = layer(x, mask_bias, deterministic=deterministic)
    return x


# ----------------------------------------------------------------------------
# Checkpoint names (PyTorch `BertModel` names) and loading.
# ----------------------------------------------------------------------------


def name_table(config: BertConfig) -> dict[str, loader.Target]:
  """The checkpoint names to the frozen weights of a `BertEncoder`.

  Canonical `BertModel` names (`loader.canonical_name` with
  `CHECKPOINT_PREFIXES`), which `RobertaModel` and `ElectraModel` share, to
  the paths of the weights in an encoder built without adapters; ELECTRA's
  `embeddings_project` when its E differs from the hidden size. ALBERT
  (`BertConfig.shared_layers`) shares the embeddings' names; its
  `encoder.embedding_hidden_mapping_in` and its one layer's weights
  (`encoder.albert_layer_groups.0.albert_layers.0`) map to the projection
  and to `layers/0`, the state of every depth. PyTorch's linear weights
  [out, in] are transposed into kernels [in, out]; every transform is the
  identity or a transpose, so it is its own inverse (`export_torch_weights`
  applies it to go back).

  Args:
    config: The architecture.

  Returns:
    The table: the embeddings' rows, then each layer's (ALBERT's one).
  """
  table = {
      "embeddings.word_embeddings.weight": loader.Target(
          ("embeddings", "word_embeddings")
      ),
      "embeddings.position_embeddings.weight": loader.Target(
          ("embeddings", "position_embeddings")
      ),
      "embeddings.token_type_embeddings.weight": loader.Target(
          ("embeddings", "token_type_embeddings")
      ),
      "embeddings.LayerNorm.weight": loader.Target(
          ("embeddings", "layer_norm", "scale")
      ),
      "embeddings.LayerNorm.bias": loader.Target(
          ("embeddings", "layer_norm", "bias")
      ),
  }
  if config.has_projection:
    projection = (
        "encoder.embedding_hidden_mapping_in"
        if config.shared_layers
        else "embeddings_project"
    )
    table[f"{projection}.weight"] = loader.Target(
        ("embeddings", "projection", "kernel"), np.transpose
    )
    table[f"{projection}.bias"] = loader.Target(
        ("embeddings", "projection", "bias")
    )
  if config.shared_layers:
    layers = [(_ALBERT_LAYER, 0, _ALBERT_LINEARS, _ALBERT_NORMS)]
  else:
    layers = [
        (f"encoder.layer.{i}", i, _LAYER_LINEARS, _LAYER_NORMS)
        for i in range(config.num_layers)
    ]
  for hf_layer, i, linears, norms in layers:
    for hf_name, attr in linears.items():
      prefix = f"{hf_layer}.{hf_name}"
      table[f"{prefix}.weight"] = loader.Target(
          ("layers", i, attr, "kernel"), np.transpose
      )
      table[f"{prefix}.bias"] = loader.Target(("layers", i, attr, "bias"))
    for hf_name, attr in norms.items():
      prefix = f"{hf_layer}.{hf_name}"
      table[f"{prefix}.weight"] = loader.Target(("layers", i, attr, "scale"))
      table[f"{prefix}.bias"] = loader.Target(("layers", i, attr, "bias"))
  return table


def is_ignored(name: str) -> bool:
  """Whether the encoder, without a pooler, leaves a checkpoint tensor unused.

  Args:
    name: A canonical checkpoint name.

  Returns:
    True for the pooler, the pretraining heads (BERT's `cls.`, RoBERTa's
    `lm_head.`, ELECTRA's discriminator and generator heads, ALBERT's
    `predictions.` and `sop_classifier.`) and the position and token-type id
    buffers.
  """
  return name in _IGNORED_NAMES or name.startswith(_IGNORED_PREFIXES)


def _node_at(encoder: BertEncoder, path: Sequence[str | int]) -> Any:
  """The module or variable at a `name_table` path of an adapted encoder.

  A `lora.LoraAdapter` on the way is stepped through: it holds the
  projection it replaced under `base`.
  """
  node = encoder
  for key in path:
    if isinstance(node, lora_lib.LoraAdapter):
      node = node.base
    node = node[key] if isinstance(key, int) else getattr(node, key)
  return node


def _torch_table(
    encoder: BertEncoder,
) -> dict[str, tuple[nnx.Variable, Callable[[np.ndarray], np.ndarray]]]:
  """The encoder's variables and their transforms by canonical name.

  `name_table`'s rows, then for each projection with an adapter PEFT's
  `lora_A` [rank, in] and `lora_B` [out, rank], transposed into A and B.
  """
  table, adapters = {}, {}
  for name, target in name_table(encoder.config).items():
    table[name] = (_node_at(encoder, target.path), target.transform)
    holder = _node_at(encoder, target.path[:-1])
    if isinstance(holder, lora_lib.LoraAdapter) and name.endswith(".weight"):
      adapters[name.removesuffix(".weight")] = holder
  for module, adapter in adapters.items():
    table[f"{module}.lora_A.weight"] = (adapter.lora_a, np.transpose)
    table[f"{module}.lora_B.weight"] = (adapter.lora_b, np.transpose)
  return table


def load_torch_weights(
    encoder: BertEncoder,
    weights: Mapping[str, np.ndarray],
    *,
    require_all_frozen: bool,
) -> list[str]:
  """Copies PyTorch-named tensors into the encoder.

  A tensor's name goes through `loader.canonical_name` (so PEFT's names load
  too) and must be in `name_table` or name an adapter's `lora_A` or `lora_B`,
  unless BERT ignores it (`is_ignored`); its shape must be its variable's.
  PyTorch [out, in] linear weights are transposed. LoRA tensors
  (`...lora_A.weight` [rank, in], `...lora_B.weight` [out, rank]) load into
  the adapters.

  Args:
    encoder: The encoder to update in place.
    weights: PyTorch state-dict tensors (any float dtype), stored in the
      dtype of their variables: the frozen ones in the encoder's policy's
      `frozen_param_dtype`, the adapters in float32.
    require_all_frozen: If True, every frozen tensor must be present.

  Returns:
    The canonical names of the loaded tensors.

  Raises:
    ValueError: On an unknown or misshaped tensor, or a missing frozen
      tensor when `require_all_frozen` is set.
  """
  table = _torch_table(encoder)
  loaded: list[str] = []
  for raw_name, array in weights.items():
    name = loader.canonical_name(raw_name, CHECKPOINT_PREFIXES)
    if name not in table:
      if is_ignored(name):
        continue
      raise ValueError(f"Tensor {raw_name!r} matches no encoder weight.")
    variable, transform = table[name]
    value = transform(np.asarray(array, dtype=np.float32))
    if value.shape != variable.shape:
      raise ValueError(
          f"Tensor {raw_name!r} has shape {np.shape(array)}, {value.shape} in"
          f" the encoder's layout; its weight has {variable.shape}."
      )
    variable[...] = jnp.asarray(value, variable.dtype)
    loaded.append(name)
  if require_all_frozen:
    done = set(loaded)
    missing = [
        n
        for n, (v, _) in table.items()
        if not isinstance(v, nnx.LoRAParam) and n not in done
    ]
    if missing:
      raise ValueError(f"Missing frozen tensors: {missing}.")
  return loaded


def export_torch_weights(encoder: BertEncoder) -> dict[str, np.ndarray]:
  """The encoder's weights under their canonical PyTorch names (`name_table`).

  The inverse of `load_torch_weights`: float32 arrays with [out, in] linear
  weights, `...lora_A.weight` [rank, in] and `...lora_B.weight` [out, rank].
  """
  return {
      name: np.ascontiguousarray(
          transform(np.asarray(variable[...], np.float32))
      )
      for name, (variable, transform) in _torch_table(encoder).items()
  }


def load_pretrained(
    model: str,
    *,
    lora: LoraConfig | None,
    rngs: nnx.Rngs,
    policy: precision.Policy,
    remat: bool = False,
    mesh: jax.sharding.Mesh | None = None,
    shard_weights: bool = False,
) -> BertEncoder:
  """Builds a `BertEncoder` with pretrained frozen weights, then its adapters.

  `loader.load_family_backbone` with BERT's architecture and names: the
  encoder is built without adapters or dropout state, every frozen weight is
  loaded strictly, and then the LoRA adapters (on `LORA_TARGETS`) and the
  dropout streams are attached (`lora.attach_training_modules`).

  Args:
    model: A BERT, RoBERTa, ELECTRA or ALBERT checkpoint: a local directory,
      a Hugging Face model id, or a key of `PAPER_BACKBONES`
      (`loader.resolve`). The directory or repository must hold
      `config.json` and one of the weight files `loader.resolve` reads.
    lora: LoRA configuration, or None for no adapters.
    rngs: Random streams for the LoRA A initialisation (`params`) and the
      dropout masks (`dropout`); both fall back to `default`. The random
      frozen weights of the build, which the load overwrites, come from a
      stream of their own, so these streams feed only the adapters and the
      dropouts.
    policy: The run's precision policy (`precision.policy_for`): the frozen
      weights are stored in its `frozen_param_dtype` and the encoder
      computes in its `compute_dtype`.
    remat: See `BertEncoder`.
    mesh: If given, the encoder's state is placed on it, replicated.
    shard_weights: Must be False: the encoder's frozen weights stay whole on
      every device.

  Returns:
    The encoder; frozen weights are `nnx.Param`, adapters `nnx.LoRAParam`.

  Raises:
    ValueError: If `shard_weights` is set, or on a checkpoint whose tensors
      do not map onto the encoder (`loader.load_strict`).
  """
  if shard_weights:
    raise ValueError(
        "BERT-family encoders keep their frozen weights whole on every"
        " device: they do not support --tpu_shard_weights on."
    )
  return loader.load_family_backbone(
      sys.modules[__name__],
      model,
      config_from_hf=BertConfig.from_hf_config,
      build=lambda config, weight_rngs: BertEncoder(
          config, rngs=weight_rngs, remat=remat, policy=policy
      ),
      lora_targets=LORA_TARGETS,
      lora=lora,
      rngs=rngs,
      policy=policy,
      mesh=mesh,
  )
