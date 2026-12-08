# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Frozen DeBERTa-v2/v3 encoder for the SICE recipe, adapted by LoRA.

DeBERTa replaces BERT's absolute positions by disentangled attention: to the
content scores q k^T each layer adds content-to-position (c2p) and
position-to-content (p2c) scores against a table of relative-position
embeddings, at the row of each query-key distance, log-bucketed. This module
reproduces Hugging Face's `DebertaV2Model` (transformers 4.55.2) in Flax NNX,
in evaluation and training mode, with DeBERTa-v2's options (absolute
positions, token types, an embedding projection, the convolution after the
first layer, position projections of their own):

* Relative positions are computed on the host, in NumPy float32 as torch
  computes them (`relative_positions`: XLA's float32 log disagrees with
  torch's at a distance of 17852 for DeBERTa-v3), and enter the trace as
  int32 constants: the relative-table row of every pair of tokens, cached
  per configuration and window length.
* The attention mask is HF's outer product m_q m_k, applied by replacing the
  masked scores with finfo(float32).min: a padded query attends uniformly to
  every key, where BERT's additive mask leaves it on the real keys.
* c2p and p2c are gathered from the [N, H, T, 2S] products with the table
  (`relative_impl="gather"`), or taken from [N, H, T, 2T - 1] products by
  Transformer-XL's gather-free relative shift (`"shift"`, the default: the
  faster form on a TPU at TPC-H's per-chip window shapes); the two agree to
  float32 rounding.
* As in HF, the relative table is dropped out at the hidden rate, and the
  convolution's dropout precedes its activation.

`DebertaV2Encoder` holds only the frozen weights (`nnx.Param`): its dropouts
have no RNG state, and its projections are `nn_utils.FrozenLinear`s called
through `lora.apply`, so that an adapter put in a projection's place
(`lora.attach_training_modules`) acts at every call site. With
`share_att_key` the attention's `query_proj` and `key_proj` also project the
relative table, so an adapter on `query_proj` acts on the table too, with a
dropout mask of its own, as PEFT's does.

`load_pretrained` builds the encoder, loads every frozen weight strictly
(`loader.load_family_backbone`, by DeBERTa's name table `name_table`,
`CHECKPOINT_PREFIXES` and `is_ignored`), then attaches the LoRA adapters to
`query_proj` and `value_proj` (`LORA_TARGETS`; PEFT's suffix match leaves
`pos_query_proj` and `pos_key_proj` without) and the dropout streams.
Microsoft's checkpoints are `pytorch_model.bin` only: float16 tensors under
`deberta.`, read through `loader.read_tensors`' lazy `torch.load`, with an
absolute position table that DeBERTa-v3 does not use and pretraining heads,
both ignored. A checkpoint holding LoRA tensors is refused, as is any tensor
that maps nowhere.

Precision (`precision.py`): the frozen weights are stored in the policy's
`frozen_param_dtype` and the encoder computes in its `compute_dtype`. The
three score products return float32; the scores are summed, scaled, masked
and normalised (softmax) in float32, and the LayerNorms, the relative
table's included, compute in float32. The GPU path computes DeBERTa in
float32; the TPU path's default stays bfloat16, and the tests record its
deviation from float32.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import functools
import sys
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np

from sice_tpu import loader
from sice_tpu import lora as lora_lib
from sice_tpu import nn_utils
from sice_tpu import precision

# The projections that get LoRA adapters (the GPU path's PEFT
# `target_modules`): the attention's query and value in every layer.
LORA_TARGETS = ("query_proj", "value_proj")

# The prefix of `DebertaV2Model`'s names in pretraining checkpoints.
CHECKPOINT_PREFIXES = ("deberta.",)

# The relative-position terms HF implements (`pos_att_type`).
_POS_ATT_TYPES = ("c2p", "p2c")
# The activations of HF's convolution (`conv_act`).
_CONV_ACTIVATIONS = {"gelu": nn_utils.gelu_exact, "tanh": jnp.tanh}
# The ways to compute c2p and p2c (`DebertaV2Encoder`'s `relative_impl`).
_RELATIVE_IMPLS = ("gather", "shift")

# HF module names (relative to `encoder.layer.{i}`) of the linear layers
# every DeBERTa layer has, mapped to their paths in a `Layer`.
_LAYER_LINEARS: Mapping[str, tuple[str, ...]] = {
    "attention.self.query_proj": ("attention", "query_proj"),
    "attention.self.key_proj": ("attention", "key_proj"),
    "attention.self.value_proj": ("attention", "value_proj"),
    "attention.output.dense": ("attention_output",),
    "intermediate.dense": ("intermediate",),
    "output.dense": ("output",),
}
_LAYER_NORMS: Mapping[str, str] = {
    "attention.output.LayerNorm": "attention_layer_norm",
    "output.LayerNorm": "output_layer_norm",
}

# Checkpoint tensors that `DebertaV2Model` does not use: the position-id
# buffer; the absolute position table, which DeBERTa-v3's checkpoints hold
# although `position_biased_input` is off (with it on, `name_table` loads
# it); and the heads of pretraining and fine-tuning.
_IGNORED_NAMES = frozenset(
    {"embeddings.position_ids", "embeddings.position_embeddings.weight"}
)
_IGNORED_PREFIXES = (
    "lm_predictions.",
    "mask_predictions.",
    "pooler.",
    "classifier.",
    "cls.",
    "lm_head.",
)


@dataclasses.dataclass(frozen=True)
class DebertaV2Config:
  """Architecture of a Hugging Face `DebertaV2Model`.

  The defaults are those of HF's `DebertaV2Config` and of the `getattr`
  defaults its modeling code reads. `pos_att_type` and `norm_rel_ebd` are
  tuples, so that the configuration is hashable: it keys the cache of
  relative-position tables.
  """

  vocab_size: int
  hidden_size: int
  num_layers: int
  num_heads: int
  intermediate_size: int
  max_position_embeddings: int = 512
  type_vocab_size: int = 0
  layer_norm_eps: float = 1e-7
  hidden_dropout: float = 0.1
  attention_dropout: float = 0.1
  hidden_act: str = "gelu"
  embedding_size: int | None = None
  position_biased_input: bool = True
  relative_attention: bool = False
  max_relative_positions: int = -1
  position_buckets: int = -1
  pos_att_type: tuple[str, ...] = ()
  share_att_key: bool = False
  norm_rel_ebd: tuple[str, ...] = ("none",)
  conv_kernel_size: int = 0
  conv_groups: int = 1
  conv_act: str = "tanh"
  pad_token_id: int = 0

  @property
  def head_dim(self) -> int:
    return self.hidden_size // self.num_heads

  @property
  def emb_size(self) -> int:
    """The width of the embedding tables: `embedding_size`, else hidden."""
    return self.embedding_size or self.hidden_size

  @property
  def max_relative(self) -> int:
    """`max_relative_positions`, or `max_position_embeddings` below 1."""
    if self.max_relative_positions < 1:
      return self.max_position_embeddings
    return self.max_relative_positions

  @property
  def att_span(self) -> int:
    """HF's `pos_ebd_size`: the relative table has 2 * att_span rows."""
    if self.position_buckets > 0:
      return self.position_buckets
    return self.max_relative

  @property
  def scale_factor(self) -> int:
    """The scores are divided by sqrt(head_dim * scale_factor).

    1 + the number of relative terms, counted even without relative
    attention, as HF counts them.
    """
    return 1 + sum(term in self.pos_att_type for term in _POS_ATT_TYPES)

  @classmethod
  def from_hf_config(cls, cfg: Mapping[str, Any]) -> DebertaV2Config:
    """Builds the config from a Hugging Face DeBERTa-v2 `config.json` mapping.

    Missing keys take HF's defaults. `pos_att_type` may be a "|"-separated
    string (as `config.json` files hold it) or a list (as HF saves it); None,
    "none" and empty mean no relative term.

    Args:
      cfg: The parsed `config.json`.

    Returns:
      The matching `DebertaV2Config`.

    Raises:
      ValueError: If the config is not a DeBERTa-v2 config (model_type
        "deberta-v2", which DeBERTa-v3 checkpoints use too).
      NotImplementedError: For options this encoder does not implement:
        `hidden_act` other than gelu; relative terms other than c2p and p2c;
        an `attention_head_size` whose heads do not make up the hidden size;
        with the convolution (`conv_kernel_size` > 0), an even kernel or a
        `conv_act` other than gelu and tanh.
    """
    model_type = cfg.get("model_type")
    if model_type != "deberta-v2":
      raise ValueError(
          "Expected a DeBERTa-v2 config (model_type 'deberta-v2'), got"
          f" model_type={model_type!r}."
      )
    pos_att_type = cfg.get("pos_att_type") or ()
    if isinstance(pos_att_type, str):
      pos_att_type = [x.strip() for x in pos_att_type.lower().split("|")]
    pos_att_type = tuple(x for x in pos_att_type if x not in ("", "none"))
    unknown = sorted(set(pos_att_type) - set(_POS_ATT_TYPES))
    hidden, heads = int(cfg["hidden_size"]), int(cfg["num_attention_heads"])
    head_size = int(cfg.get("attention_head_size", hidden // heads))
    hidden_act = cfg.get("hidden_act", "gelu")
    kernel = int(cfg.get("conv_kernel_size", 0))
    conv_act = cfg.get("conv_act", "tanh")
    for unsupported, option in (
        (hidden_act != "gelu", f"hidden_act={hidden_act!r}"),
        (bool(unknown), f"pos_att_type entries {unknown}"),
        (
            head_size * heads != hidden,
            f"{heads} heads of size {head_size} for hidden_size={hidden}",
        ),
        (kernel > 0 and kernel % 2 == 0, f"conv_kernel_size={kernel}"),
        (kernel > 0 and conv_act not in _CONV_ACTIVATIONS, f"{conv_act=}"),
    ):
      if unsupported:
        raise NotImplementedError(f"DeBERTa-v2 with {option} is not supported.")
    norm_rel_ebd = tuple(
        x.strip()
        for x in str(cfg.get("norm_rel_ebd", "none")).lower().split("|")
    )
    embedding_size = cfg.get("embedding_size")
    return cls(
        vocab_size=int(cfg["vocab_size"]),
        hidden_size=hidden,
        num_layers=int(cfg["num_hidden_layers"]),
        num_heads=heads,
        intermediate_size=int(cfg["intermediate_size"]),
        max_position_embeddings=int(cfg.get("max_position_embeddings", 512)),
        type_vocab_size=int(cfg.get("type_vocab_size", 0)),
        layer_norm_eps=float(cfg.get("layer_norm_eps", 1e-7)),
        hidden_dropout=float(cfg.get("hidden_dropout_prob", 0.1)),
        attention_dropout=float(cfg.get("attention_probs_dropout_prob", 0.1)),
        hidden_act=hidden_act,
        embedding_size=None if embedding_size is None else int(embedding_size),
        position_biased_input=bool(cfg.get("position_biased_input", True)),
        relative_attention=bool(cfg.get("relative_attention", False)),
        max_relative_positions=int(cfg.get("max_relative_positions", -1)),
        position_buckets=int(cfg.get("position_buckets", -1)),
        pos_att_type=pos_att_type,
        share_att_key=bool(cfg.get("share_att_key", False)),
        norm_rel_ebd=norm_rel_ebd,
        conv_kernel_size=kernel,
        conv_groups=int(cfg.get("conv_groups", 1)),
        conv_act=conv_act,
        pad_token_id=int(cfg.get("pad_token_id", 0) or 0),
    )


# ----------------------------------------------------------------------------
# Relative positions (on the host, NumPy float32 as torch computes them).
# ----------------------------------------------------------------------------


def _log_bucket_position(
    rel: np.ndarray, buckets: int, max_position: int
) -> np.ndarray:
  """HF's `make_log_bucket_position`, in float32 as the torch function.

  Distances below `buckets // 2` are kept; longer ones map to
  ceil(log(|r| / mid) / log((max_position - 1) / mid) * (mid - 1)) + mid,
  signed.
  """
  mid = buckets // 2
  sign = np.sign(rel)
  abs_pos = np.where((rel < mid) & (rel > -mid), mid - 1, np.abs(rel))
  # log(0) and 0 * inf occur only where abs_pos <= mid, where r is kept.
  with np.errstate(divide="ignore", invalid="ignore"):
    log_pos = np.ceil(
        np.log(abs_pos.astype(np.float32) / np.float32(mid))
        / np.log(np.float32((max_position - 1) / mid))
        * np.float32(mid - 1)
    ) + np.float32(mid)
  bucket = np.where(
      abs_pos <= mid, rel.astype(np.float32), log_pos * sign.astype(np.float32)
  )
  return bucket.astype(np.int64)


def relative_positions(
    query_len: int, key_len: int, buckets: int, max_relative: int
) -> np.ndarray:
  """HF's `build_relative_position`: the relative position of key k to query q.

  Computed on the host in NumPy float32, as torch computes it: XLA's float32
  log disagrees with torch's at |q - k| = 17852 for DeBERTa-v3's 256 buckets
  and 512 positions, NumPy's agrees at every |q - k| < 32768 checked.

  Args:
    query_len: The number of queries.
    key_len: The number of keys.
    buckets: `position_buckets`.
    max_relative: The resolved `max_relative_positions`
      (`DebertaV2Config.max_relative`).

  Returns:
    int64 [query_len, key_len]: q - k, log-bucketed (HF's
    `make_log_bucket_position`) when `buckets` and `max_relative` are above
    0. The buckets are antisymmetric: r(k, q) = -r(q, k).
  """
  rel = np.arange(query_len)[:, None] - np.arange(key_len)[None, :]
  if buckets > 0 and max_relative > 0:
    rel = _log_bucket_position(rel, buckets, max_relative)
  return rel


@functools.lru_cache(maxsize=64)
def _relative_tables(
    config: DebertaV2Config, seq_len: int
) -> tuple[np.ndarray, np.ndarray]:
  """The relative-table rows of c2p and p2c for every pair of tokens.

  `c2p[i, j] = clip(r(i, j) + span)` for query i and key j (HF's `c2p_pos`)
  and `p2c[i, j] = clip(-r(i, j) + span)` for key i and query j (`p2c_pos`),
  clipped to [0, 2 * span - 1], with span = `att_span` and r =
  `relative_positions`. Cached per configuration and window length, so a
  trace computes them once.

  Returns:
    The read-only int32 [T, T] tables `(c2p, p2c)`.
  """
  rel = relative_positions(
      seq_len, seq_len, config.position_buckets, config.max_relative
  )
  span = config.att_span
  c2p = np.clip(rel + span, 0, 2 * span - 1).astype(np.int32)
  p2c = np.clip(-rel + span, 0, 2 * span - 1).astype(np.int32)
  for table in (c2p, p2c):
    table.flags.writeable = False
  return c2p, p2c


def _rows_by_distance(table: np.ndarray) -> np.ndarray:
  """A [T, T] table that depends only on i - j, as a [2T - 1] vector.

  Entry r + T - 1 is the table's value at the distance i - j = r, for r from
  -(T - 1) to T - 1: row 0 read backwards, then column 0.
  """
  return np.concatenate([table[0, :0:-1], table[:, 0]])


def _rel_shift(x: jax.Array, t: int) -> jax.Array:
  """Transformer-XL's relative shift: scores by distance to scores by key.

  Args:
    x: [..., T, 2T - 1]: x[..., i, r + T - 1] is the score of token i at the
      distance r = i - j.
    t: T.

  Returns:
    [..., T, T]: y[..., i, j] = x[..., i, (i - j) + T - 1], by static flips,
    reshapes and slices (no gather).
  """
  if t == 1:  # The only distance is 0: x is [..., 1, 1] already.
    return x
  x = jnp.flip(x, axis=-1)  # y[..., i, j] is now x[..., i, T - 1 - i + j].
  lead = x.shape[:-2]
  flat = x.reshape(lead + (t * (2 * t - 1),))
  flat = flat[..., t - 1 : t - 1 + t * (2 * t - 2)]
  return flat.reshape(lead + (t, 2 * t - 2))[..., :t]


# ----------------------------------------------------------------------------
# Layers.
# ----------------------------------------------------------------------------


def _layer_norm(config: DebertaV2Config) -> nn_utils.LayerNorm:
  return nn_utils.LayerNorm(
      config.hidden_size, epsilon=config.layer_norm_eps, param_type=nnx.Param
  )


class Embeddings(nnx.Module):
  """HF's `DebertaV2Embeddings`: position ids 0..T-1 in every window, type 0.

  word (+ position) (+ token type), the embedding projection when the tables
  are narrower than the hidden size, LayerNorm, the mask, dropout.
  """

  def __init__(self, config: DebertaV2Config, *, rngs: nnx.Rngs):
    e, d = config.emb_size, config.hidden_size

    def table(rows: int) -> nnx.Param:
      return nnx.Param(nn_utils.frozen_init(rngs.params(), (rows, e)))

    self.word_embeddings = table(config.vocab_size)
    self.position_embeddings = (
        table(config.max_position_embeddings)
        if config.position_biased_input
        else None
    )
    self.token_type_embeddings = (
        table(config.type_vocab_size) if config.type_vocab_size > 0 else None
    )
    self.embed_proj = (
        nn_utils.FrozenLinear(e, d, use_bias=False, rngs=rngs)
        if e != d
        else None
    )
    self.layer_norm = _layer_norm(config)
    self.dropout = nnx.Dropout(config.hidden_dropout)

  def __call__(
      self, input_ids: jax.Array, mask: jax.Array, *, deterministic: bool
  ) -> jax.Array:
    """Embeds [N, T] ids; `mask` [N, T] bool zeroes the padded positions."""
    seq_len = input_ids.shape[-1]
    x = jnp.take(self.word_embeddings[...], input_ids, axis=0)
    # HF's order: (word + position) + token type, unlike BERT's.
    if self.position_embeddings is not None:
      x = x + self.position_embeddings[...][:seq_len]
    if self.token_type_embeddings is not None:
      x = x + self.token_type_embeddings[...][0]
    if self.embed_proj is not None:
      x = lora_lib.apply(self.embed_proj, x, deterministic=deterministic)
    x = self.layer_norm(x)
    x = x * mask[..., None].astype(x.dtype)
    return self.dropout(x, deterministic=deterministic)


class DisentangledSelfAttention(nnx.Module):
  """HF's `DisentangledSelfAttention`, before the output projection.

  Self-attention only (no `query_states`). Every projection is called
  through `lora.apply`, so any of them may hold an adapter; with
  `share_att_key`, `query_proj` and `key_proj` also project the relative
  table, else `pos_key_proj` (c2p) and `pos_query_proj` (p2c) do.
  """

  def __init__(
      self, config: DebertaV2Config, *, rngs: nnx.Rngs, relative_impl: str
  ):
    d = config.hidden_size
    self.config = config
    self.relative_impl = relative_impl
    self.query_proj = nn_utils.FrozenLinear(d, d, rngs=rngs)
    self.key_proj = nn_utils.FrozenLinear(d, d, rngs=rngs)
    self.value_proj = nn_utils.FrozenLinear(d, d, rngs=rngs)
    own = config.relative_attention and not config.share_att_key
    self.pos_key_proj = (
        nn_utils.FrozenLinear(d, d, rngs=rngs)
        if own and "c2p" in config.pos_att_type
        else None
    )
    self.pos_query_proj = (
        nn_utils.FrozenLinear(d, d, rngs=rngs)
        if own and "p2c" in config.pos_att_type
        else None
    )
    # HF drops the relative table out at the hidden rate.
    self.pos_dropout = (
        nnx.Dropout(config.hidden_dropout)
        if config.relative_attention
        else None
    )
    self.dropout = nnx.Dropout(config.attention_dropout)

  def _relative_scores(
      self, x: jax.Array, table: jax.Array, rows: jax.Array, t: int
  ) -> jax.Array:
    """x_i . table[row of (i, j)] for every token i and token j.

    Args:
      x: [N, T, H, d] the queries (c2p) or the keys (p2c).
      table: [2S, H, d] the projected relative table.
      rows: int32 table rows: [T, T] by token pair for "gather", [2T - 1] by
        distance i - j for "shift" (`_rows_by_distance`).
      t: T.

    Returns:
      float32 [N, H, T, T].
    """
    if self.relative_impl == "gather":
      full = jnp.einsum(
          "nihd,phd->nhip", x, table, preferred_element_type=jnp.float32
      )
      return jnp.take_along_axis(full, rows[None, None], axis=-1)
    # The gather is on the weight-sized table, not on the scores.
    full = jnp.einsum(
        "nihd,rhd->nhir", x, table[rows], preferred_element_type=jnp.float32
    )
    return _rel_shift(full, t)

  def __call__(
      self,
      x: jax.Array,
      mask: jax.Array,
      rel: jax.Array | None,
      c2p_rows: jax.Array | None,
      p2c_rows: jax.Array | None,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Multi-head disentangled self-attention.

    Args:
      x: [N, T, D] layer input.
      mask: [N, 1, T, T] bool, True where both the query and the key are real
        tokens.
      rel: [2S, D] the relative table (normalised), or None without relative
        attention.
      c2p_rows: The c2p table rows (see `_relative_scores`), or None.
      p2c_rows: The p2c table rows, or None.
      deterministic: If True (evaluation), every dropout is off.

    Returns:
      [N, T, D] concatenated per-head context vectors.
    """
    c = self.config
    n, t, d = x.shape
    h, hd = c.num_heads, c.head_dim
    project = functools.partial(lora_lib.apply, deterministic=deterministic)
    q = project(self.query_proj, x).reshape(n, t, h, hd)
    k = project(self.key_proj, x).reshape(n, t, h, hd)
    v = project(self.value_proj, x).reshape(n, t, h, hd)
    scores = jnp.einsum(
        "nqhd,nkhd->nhqk", q, k, preferred_element_type=jnp.float32
    )
    if c.relative_attention:
      rel = self.pos_dropout(rel, deterministic=deterministic)
      if c.share_att_key:
        # The content projections, adapters included: PEFT's adapter on
        # query_proj acts on this call too, with a dropout mask of its own.
        pos_q = project(self.query_proj, rel)
        pos_k = project(self.key_proj, rel)
      else:
        pos_q = pos_k = None
        if self.pos_query_proj is not None:
          pos_q = project(self.pos_query_proj, rel)
        if self.pos_key_proj is not None:
          pos_k = project(self.pos_key_proj, rel)
      size = rel.shape[0]
      if "c2p" in c.pos_att_type:
        scores = scores + self._relative_scores(
            q, pos_k.reshape(size, h, hd), c2p_rows, t
        )
      if "p2c" in c.pos_att_type:
        p2c = self._relative_scores(k, pos_q.reshape(size, h, hd), p2c_rows, t)
        scores = scores + jnp.swapaxes(p2c, -1, -2)
    scores = scores / np.sqrt(np.float32(hd * c.scale_factor))
    # HF replaces masked scores (never a sum of two finfo.min).
    scores = jnp.where(mask, scores, jnp.finfo(jnp.float32).min)
    probs = jax.nn.softmax(scores, axis=-1).astype(x.dtype)
    probs = self.dropout(probs, deterministic=deterministic)
    return jnp.einsum("nhqk,nkhd->nqhd", probs, v).reshape(n, t, d)


class Layer(nnx.Module):
  """HF's `DebertaV2Layer`: a post-LayerNorm block, as BERT's."""

  def __init__(
      self, config: DebertaV2Config, *, rngs: nnx.Rngs, relative_impl: str
  ):
    d, f = config.hidden_size, config.intermediate_size
    self.attention = DisentangledSelfAttention(
        config, rngs=rngs, relative_impl=relative_impl
    )
    self.attention_output = nn_utils.FrozenLinear(d, d, rngs=rngs)
    self.attention_output_dropout = nnx.Dropout(config.hidden_dropout)
    self.attention_layer_norm = _layer_norm(config)
    self.intermediate = nn_utils.FrozenLinear(d, f, rngs=rngs)
    self.output = nn_utils.FrozenLinear(f, d, rngs=rngs)
    self.output_dropout = nnx.Dropout(config.hidden_dropout)
    self.output_layer_norm = _layer_norm(config)

  def __call__(
      self,
      x: jax.Array,
      mask: jax.Array,
      rel: jax.Array | None,
      c2p_rows: jax.Array | None,
      p2c_rows: jax.Array | None,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Applies the layer; see `DisentangledSelfAttention` for the arguments."""
    project = functools.partial(lora_lib.apply, deterministic=deterministic)
    a = self.attention(
        x, mask, rel, c2p_rows, p2c_rows, deterministic=deterministic
    )
    a = project(self.attention_output, a)
    a = self.attention_output_dropout(a, deterministic=deterministic)
    x = self.attention_layer_norm(a + x)
    h = nn_utils.gelu_exact(project(self.intermediate, x))
    h = project(self.output, h)
    h = self.output_dropout(h, deterministic=deterministic)
    return self.output_layer_norm(h + x)


class ConvLayer(nnx.Module):
  """HF's `ConvLayer`: a convolution of the embeddings after the first layer.

  y = LayerNorm(h + act(dropout(mask * (conv(e) + b)))) * mask, with e the
  embeddings and h the first layer's output: the dropout precedes the
  activation.
  """

  def __init__(self, config: DebertaV2Config, *, rngs: nnx.Rngs):
    d, k, g = config.hidden_size, config.conv_kernel_size, config.conv_groups
    self.groups = g
    self.padding = (k - 1) // 2
    # lax's 'WIO' layout [k, D / groups, D]; torch's weight is
    # [D, D / groups, k]. Both cross-correlate.
    self.kernel = nnx.Param(nn_utils.frozen_init(rngs.params(), (k, d // g, d)))
    self.bias = nnx.Param(jnp.zeros((d,), jnp.float32))
    self.layer_norm = _layer_norm(config)
    self.dropout = nnx.Dropout(config.hidden_dropout)
    self.act = _CONV_ACTIVATIONS[config.conv_act]

  def __call__(
      self,
      x: jax.Array,
      residual: jax.Array,
      mask: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Adds the convolved embeddings to the first layer's output.

    Args:
      x: [N, T, D] the embeddings (the first layer's input).
      residual: [N, T, D] the first layer's output.
      mask: [N, T] bool, True on real tokens.
      deterministic: If True (evaluation), the dropout is off.

    Returns:
      [N, T, D], zero at padded positions.
    """
    dtype = x.dtype
    out = jax.lax.conv_general_dilated(
        x,
        self.kernel[...].astype(dtype),
        window_strides=(1,),
        padding=[(self.padding, self.padding)],
        dimension_numbers=("NWC", "WIO", "NWC"),
        feature_group_count=self.groups,
    ) + self.bias[...].astype(dtype)
    out = jnp.where(mask[..., None], out, jnp.zeros((), dtype))
    out = self.act(self.dropout(out, deterministic=deterministic))
    y = self.layer_norm(residual + out)
    return y * mask[..., None].astype(y.dtype)


@functools.partial(nnx.remat, static_argnums=(6,))
def _remat_layer(
    layer: Layer,
    x: jax.Array,
    mask: jax.Array,
    rel: jax.Array | None,
    c2p_rows: jax.Array | None,
    p2c_rows: jax.Array | None,
    deterministic: bool,
) -> jax.Array:
  return layer(x, mask, rel, c2p_rows, p2c_rows, deterministic=deterministic)


class DebertaV2Encoder(nnx.Module):
  """HF's `DebertaV2Model` (its last hidden state).

  Built with frozen weights only; `load_pretrained` loads them, then
  `lora.attach_training_modules` adds the LoRA adapters and the dropout
  streams.

  Attributes:
    config: The architecture.
    lora_config: The adapters' LoRA configuration, or None (no adapters, or
      none attached yet).
    remat: Whether each layer is rematerialised in the backward pass.
    policy: The precision policy (`precision.py`).
    relative_impl: How c2p and p2c are computed: "shift" (the default, the
      faster on a TPU) or "gather".
    embeddings: The embedding block.
    rel_embeddings: The relative table [2 * att_span, D], or None without
      relative attention.
    rel_layer_norm: The relative table's LayerNorm, or None (HF builds it
      whenever `norm_rel_ebd` names it).
    conv: The convolution after the first layer, or None.
    layers: The encoder layers.
  """

  def __init__(
      self,
      config: DebertaV2Config,
      *,
      rngs: nnx.Rngs,
      remat: bool = False,
      policy: precision.Policy = precision.FP32,
      relative_impl: str = "shift",
  ):
    """Builds the encoder with random frozen weights and no dropout state.

    The weights are `nn_utils.frozen_init` draws, zero biases and unit
    LayerNorm scales; only tests use them, since a loader overwrites every
    one.

    Args:
      config: The architecture.
      rngs: Random stream for the weights (`params`, falls back to
        `default`).
      remat: Recompute each layer's activations in the backward pass
        (`nnx.remat`). It saves memory and does not change the dropout masks.
      policy: The dtype the frozen weights are stored in and the one the
        encoder computes in. Default: float32 throughout, HF's numerics,
        which the tests compare against.
      relative_impl: "shift" (default) takes c2p and p2c from the
        products with the table's row of every distance by a relative shift,
        without gathers on [N, H, T, T] scores, at twice the matmul work, and
        the faster form on a TPU; "gather" gathers them from the products
        with the relative table.

    Raises:
      ValueError: For another `relative_impl`.
    """
    if relative_impl not in _RELATIVE_IMPLS:
      raise ValueError(
          f"Unknown relative_impl {relative_impl!r}; expected one of"
          f" {_RELATIVE_IMPLS}."
      )
    self.config = config
    self.lora_config = None
    self.remat = remat
    self.policy = policy
    self.relative_impl = relative_impl
    self.embeddings = Embeddings(config, rngs=rngs)
    rel_shape = (2 * config.att_span, config.hidden_size)
    self.rel_embeddings = (
        nnx.Param(nn_utils.frozen_init(rngs.params(), rel_shape))
        if config.relative_attention
        else None
    )
    self.rel_layer_norm = (
        _layer_norm(config) if "layer_norm" in config.norm_rel_ebd else None
    )
    self.conv = (
        ConvLayer(config, rngs=rngs) if config.conv_kernel_size > 0 else None
    )
    self.layers = nnx.List([
        Layer(config, rngs=rngs, relative_impl=relative_impl)
        for _ in range(config.num_layers)
    ])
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
      input_ids: [N, T] int token ids; T <= max_position_embeddings with
        absolute positions, any T without.
      attention_mask: [N, T] bool or int, 1 for real tokens, 0 for padding.
      deterministic: If True (evaluation), every dropout is off.

    Returns:
      [N, T, D] last hidden state, in the policy's compute dtype.
    """
    c = self.config
    dtype = self.policy.compute_dtype
    seq_len = input_ids.shape[-1]
    mask = attention_mask.astype(bool)
    x = self.embeddings(input_ids, mask, deterministic=deterministic)
    x = x.astype(dtype)
    # HF's attention mask: the outer product of the query and key masks.
    mask4 = mask[:, None, :, None] & mask[:, None, None, :]
    rel = c2p_rows = p2c_rows = None
    if c.relative_attention:
      rel = self.rel_embeddings[...]
      if self.rel_layer_norm is not None:
        rel = self.rel_layer_norm(rel)
      rel = rel.astype(dtype)
      tables = _relative_tables(c, seq_len)
      if self.relative_impl == "shift":
        tables = tuple(_rows_by_distance(table) for table in tables)
      c2p_rows, p2c_rows = (jnp.asarray(table) for table in tables)
    h = x
    for i, layer in enumerate(self.layers):
      args = (h, mask4, rel, c2p_rows, p2c_rows)
      if self.remat:
        h = _remat_layer(layer, *args, deterministic)
      else:
        h = layer(*args, deterministic=deterministic)
      # Outside the rematerialised layer.
      if i == 0 and self.conv is not None:
        h = self.conv(x, h, mask, deterministic=deterministic)
    return h


# ----------------------------------------------------------------------------
# Checkpoint names (PyTorch `DebertaV2Model` names) and loading.
# ----------------------------------------------------------------------------


def _conv_kernel(a: np.ndarray) -> np.ndarray:
  """torch's Conv1d weight [D, D / groups, k] -> lax's 'WIO' [k, D / groups, D].

  Reversing the axes is its own inverse.
  """
  return np.transpose(a, (2, 1, 0))


def _linear_rows(
    name: str, path: tuple[str | int, ...]
) -> dict[str, loader.Target]:
  """A linear layer's weight [out, in], transposed into a kernel, and bias."""
  return {
      f"{name}.weight": loader.Target((*path, "kernel"), np.transpose),
      f"{name}.bias": loader.Target((*path, "bias")),
  }


def _norm_rows(
    name: str, path: tuple[str | int, ...]
) -> dict[str, loader.Target]:
  """A LayerNorm's weight (`scale`) and bias."""
  return {
      f"{name}.weight": loader.Target((*path, "scale")),
      f"{name}.bias": loader.Target((*path, "bias")),
  }


def name_table(config: DebertaV2Config) -> dict[str, loader.Target]:
  """DeBERTa's checkpoint names to the frozen weights of a `DebertaV2Encoder`.

  Canonical `DebertaV2Model` names (`loader.canonical_name` with
  `CHECKPOINT_PREFIXES`) to the paths of the weights in an encoder of
  `config` built without adapters, a row only where `config` builds the
  module, as Hugging Face does. PyTorch's linear weights [out, in] are
  transposed into kernels [in, out] and the convolution's weight into lax's
  layout (`_conv_kernel`); every transform is its own inverse.

  Args:
    config: The architecture.

  Returns:
    The table: the embeddings' rows, the relative table's and the
    convolution's, then each layer's.
  """
  table = {
      "embeddings.word_embeddings.weight": loader.Target(
          ("embeddings", "word_embeddings")
      )
  }
  if config.position_biased_input:
    table["embeddings.position_embeddings.weight"] = loader.Target(
        ("embeddings", "position_embeddings")
    )
  if config.type_vocab_size > 0:
    table["embeddings.token_type_embeddings.weight"] = loader.Target(
        ("embeddings", "token_type_embeddings")
    )
  if config.emb_size != config.hidden_size:  # Without a bias.
    table["embeddings.embed_proj.weight"] = loader.Target(
        ("embeddings", "embed_proj", "kernel"), np.transpose
    )
  table |= _norm_rows("embeddings.LayerNorm", ("embeddings", "layer_norm"))
  if config.relative_attention:
    table["encoder.rel_embeddings.weight"] = loader.Target(("rel_embeddings",))
  # HF builds it whenever norm_rel_ebd names it, even without relative
  # attention.
  if "layer_norm" in config.norm_rel_ebd:
    table |= _norm_rows("encoder.LayerNorm", ("rel_layer_norm",))
  if config.conv_kernel_size > 0:
    table["encoder.conv.conv.weight"] = loader.Target(
        ("conv", "kernel"), _conv_kernel
    )
    table["encoder.conv.conv.bias"] = loader.Target(("conv", "bias"))
    table |= _norm_rows("encoder.conv.LayerNorm", ("conv", "layer_norm"))
  linears = dict(_LAYER_LINEARS)
  if config.relative_attention and not config.share_att_key:
    if "c2p" in config.pos_att_type:
      linears["attention.self.pos_key_proj"] = ("attention", "pos_key_proj")
    if "p2c" in config.pos_att_type:
      linears["attention.self.pos_query_proj"] = ("attention", "pos_query_proj")
  for i in range(config.num_layers):
    for hf_name, path in linears.items():
      table |= _linear_rows(
          f"encoder.layer.{i}.{hf_name}", ("layers", i, *path)
      )
    for hf_name, attr in _LAYER_NORMS.items():
      table |= _norm_rows(f"encoder.layer.{i}.{hf_name}", ("layers", i, attr))
  return table


def is_ignored(name: str) -> bool:
  """Whether `DebertaV2Model` leaves a checkpoint tensor unused.

  `loader.load_strict` asks only for names that `name_table` does not hold,
  so the absolute position table is ignored only without
  `position_biased_input`.

  Args:
    name: A canonical checkpoint name.

  Returns:
    True for the position-id buffer, the absolute position table and the
    heads (`lm_predictions.`, `mask_predictions.`, `pooler.`, `classifier.`,
    `cls.`, `lm_head.`).
  """
  return name in _IGNORED_NAMES or name.startswith(_IGNORED_PREFIXES)


def load_pretrained(
    model: str,
    *,
    lora: lora_lib.LoraConfig | None,
    rngs: nnx.Rngs,
    policy: precision.Policy,
    remat: bool = False,
    mesh: jax.sharding.Mesh | None = None,
    shard_weights: bool = False,
) -> DebertaV2Encoder:
  """Builds a `DebertaV2Encoder` with pretrained weights, then its adapters.

  `loader.load_family_backbone` with DeBERTa's architecture and names: the
  encoder is built without adapters or dropout state, every frozen weight is
  loaded strictly, and then the LoRA adapters (on `LORA_TARGETS`) and the
  dropout streams are attached (`lora.attach_training_modules`).

  Args:
    model: A local directory or a Hugging Face model id at its default
      revision (`loader.resolve`), holding `config.json` and one of the
      weight files `loader.resolve` reads (Microsoft's: `pytorch_model.bin`).
    lora: LoRA configuration, or None for no adapters.
    rngs: Random streams for the LoRA A initialisation (`params`) and the
      dropout masks (`dropout`); both fall back to `default`. The random
      frozen weights of the build, which the load overwrites, come from a
      stream of their own.
    policy: The run's precision policy (`precision.policy_for`): the frozen
      weights are stored in its `frozen_param_dtype` and the encoder
      computes in its `compute_dtype`.
    remat: See `DebertaV2Encoder`.
    mesh: If given, the encoder's state is placed on it, replicated.
    shard_weights: Must be False: DeBERTa's frozen weights stay whole on
      every device.

  Returns:
    The encoder; frozen weights are `nnx.Param`, adapters `nnx.LoRAParam`.

  Raises:
    ValueError: If `shard_weights` is set, or on a checkpoint whose tensors
      do not map onto the encoder (`loader.load_strict`), LoRA tensors
      included.
  """
  if shard_weights:
    raise ValueError(
        "DeBERTa keeps its frozen weights whole on every device: it does not"
        " support --tpu_shard_weights on."
    )
  return loader.load_family_backbone(
      sys.modules[__name__],
      model,
      config_from_hf=DebertaV2Config.from_hf_config,
      build=lambda config, weight_rngs: DebertaV2Encoder(
          config, rngs=weight_rngs, remat=remat, policy=policy
      ),
      lora_targets=LORA_TARGETS,
      lora=lora,
      rngs=rngs,
      policy=policy,
      mesh=mesh,
  )
