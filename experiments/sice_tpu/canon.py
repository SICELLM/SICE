# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Canon, the statistics encoder of SICE.

Canon encodes a query's predicates, rewritten offline into disjunctive normal
form, into the 512-d statistics embedding `stat512`:

1. Per clause, `ScaleEmbedding` builds a virtual token, one token per join
   column histogram and one per fanout, and the first AND transformer encodes
   them.
2. `FilterEmbedding` appends table and filter tokens to that output and the
   second AND transformer (separate weights) encodes all tokens; its position 0
   is the clause embedding.
3. The OR transformer prepends a [CLS] token to the query's clause embeddings
   and returns the [CLS] output.
4. `stat512 = dropout(ELU(Linear([cls; len_net(counts)])))`.

This reproduces the reference's paper path (`--canon --canon_or
--price_random_init`): the vendored PRICE modules
(`canon/price/model/module.py`, the AND transformer of
`canon/and_transformer.py`), the OR transformer (`canon/or_transformer.py`)
and the statistics head of `PRICEEmbedder.forward`
(`experiments/sice_lib.py:1661-1692`). Details that matter for fidelity:

* The PRICE block is not a standard transformer block: both residuals start
  from LayerNorm outputs and the first dropout acts on the whole residual sum.
* Masked keys get the finite score -1e9 in the AND transformers
  (`masked_fill`), so the all-masked rows of padded clauses stay finite; the
  OR transformer adds -inf for padded clauses, which hides them exactly.
* Every weight is a `nn_utils.TrainableParam` with PyTorch's default
  initialisation, including the packed Xavier-uniform in-projection and the
  zero biases of `torch.nn.MultiheadAttention`.
* The eight per-head Query/Key/Value Linears of each PRICE attention layer are
  fused into one `[d_model, d_model]` kernel per projection (head h owns
  columns `[h * head_size, (h + 1) * head_size)`): exact, with the same
  parameter count and initial distribution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import math
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np

from sice_tpu import data
from sice_tpu import nn_utils

# torch.nn.LayerNorm's default epsilon, used by every Canon LayerNorm.
_LAYER_NORM_EPS = 1e-5
# The value the PRICE attention head assigns to masked scores (module.py:33).
_AND_MASK_FILL = -1e9
# len_net reads [n_join_cols, n_fanouts, n_tables, n_filter_cols].
_NUM_COUNTS = 4
# Full float32 matmuls under every precision policy (`precision.py`).
_HIGHEST = jax.lax.Precision.HIGHEST


@dataclasses.dataclass(frozen=True)
class CanonConfig:
  """Sizes of the Canon encoder (defaults: the paper's).

  The token counts per clause (`num_join_cols` J, `num_fanouts` F,
  `num_tables` T, `num_filter_cols` C) and `max_clauses` K are dataset maxima
  fixed by the offline featuriser: they set the input layout, not the
  parameter shapes. A join token is a `hist_dim` histogram; a fanout token is
  `fanout_dim` wide (that histogram, the orphan fraction and the outer-join
  flag). `ffn_ratio` sets the AND feed-forward (and tail) width and
  `or_ffn_ratio` the OR one, both relative to `d_model`; `dropout` is the rate
  of every Canon dropout site.
  """

  num_join_cols: int
  num_fanouts: int
  num_tables: int
  num_filter_cols: int
  max_clauses: int
  d_model: int = 256
  n_layers: int = 6
  n_heads: int = 8
  ffn_ratio: float = 4.0
  dropout: float = 0.1
  hist_dim: int = data.CANON_TOKEN_WIDTHS[0]
  fanout_dim: int = data.CANON_TOKEN_WIDTHS[1]
  table_dim: int = data.CANON_TOKEN_WIDTHS[2]
  filter_dim: int = data.CANON_TOKEN_WIDTHS[3]
  or_n_layers: int = 1
  or_n_heads: int = 4
  or_ffn_ratio: float = 1.0
  len_dim: int = 16
  out_dim: int = 512

  @classmethod
  def from_dims(cls, dims: Sequence[int], **kwargs: Any) -> CanonConfig:
    """Builds a config from a dataset's `canon_dims` (K, J, F, T, C)."""
    k, j, f, t, c = (int(d) for d in dims)
    return cls(
        num_join_cols=j,
        num_fanouts=f,
        num_tables=t,
        num_filter_cols=c,
        max_clauses=k,
        **kwargs,
    )

  @property
  def num_scale_tokens(self) -> int:
    """S = 1 + J + F: the virtual, join and fanout tokens."""
    return 1 + self.num_join_cols + self.num_fanouts

  @property
  def flat_dim(self) -> int:
    """Width of a clause row: [J joins | F fanouts | T tables | C filters]."""
    return (
        self.hist_dim * self.num_join_cols
        + self.fanout_dim * self.num_fanouts
        + self.table_dim * self.num_tables
        + self.filter_dim * self.num_filter_cols
    )

  @property
  def mask_dim(self) -> int:
    """Tokens per clause, 1 + J + F + T + C (the virtual token first)."""
    return self.num_scale_tokens + self.num_tables + self.num_filter_cols


class ScaleEmbedding(nnx.Module):
  """PRICE `ScaleEmbedding` (module.py:153-195).

  Builds `[virtual; join tokens; fanout tokens]`. A join token is
  `Linear(hist_dim + 1 -> d)` of `[sum(hist), hist]`; a fanout token is
  `Linear(fanout_dim + 1 -> d)` of `[sum(token[:hist_dim]), token]`. The
  virtual token is row 1 of a 2-row embedding table; row 0 is never read and
  is kept for parameter parity.
  """

  def __init__(self, config: CanonConfig, *, rngs: nnx.Rngs):
    self.num_join_cols = config.num_join_cols
    self.num_fanouts = config.num_fanouts
    self.hist_dim = config.hist_dim
    self.fanout_dim = config.fanout_dim
    self.join_hist_embeddings = nn_utils.Linear(
        config.hist_dim + 1, config.d_model, rngs=rngs
    )
    self.fanout_embeddings = nn_utils.Linear(
        config.fanout_dim + 1, config.d_model, rngs=rngs
    )
    self.virtual_token_embedding = nn_utils.Embedding(
        2, config.d_model, rngs=rngs
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    """Maps clause rows [N, flat_dim] to scale tokens [N, 1 + J + F, d]."""
    n = x.shape[0]
    join_end = self.num_join_cols * self.hist_dim
    fanout_end = join_end + self.num_fanouts * self.fanout_dim
    joins = x[:, :join_end].reshape(n, self.num_join_cols, self.hist_dim)
    fanouts = x[:, join_end:fanout_end].reshape(
        n, self.num_fanouts, self.fanout_dim
    )
    join_sums = jnp.sum(joins, axis=-1, keepdims=True)
    fanout_sums = jnp.sum(fanouts[..., : self.hist_dim], axis=-1, keepdims=True)
    join_tokens = self.join_hist_embeddings(
        jnp.concatenate([join_sums, joins], axis=-1)
    )
    fanout_tokens = self.fanout_embeddings(
        jnp.concatenate([fanout_sums, fanouts], axis=-1)
    )
    virtual = self.virtual_token_embedding(jnp.ones((n, 1), jnp.int32))
    return jnp.concatenate([virtual, join_tokens, fanout_tokens], axis=1)


class FilterEmbedding(nnx.Module):
  """PRICE `FilterEmbedding` (module.py:198-243) without pairwise tokens.

  Appends table tokens (`Linear(table_dim -> d)`) and filter tokens
  (`Linear(filter_dim -> d)`) to the first AND transformer's output, which is
  not re-embedded. The reference never builds pairwise tokens on this path.
  """

  def __init__(self, config: CanonConfig, *, rngs: nnx.Rngs):
    self.num_tables = config.num_tables
    self.num_filter_cols = config.num_filter_cols
    self.table_dim = config.table_dim
    self.filter_dim = config.filter_dim
    self.table_start = (
        config.hist_dim * config.num_join_cols
        + config.fanout_dim * config.num_fanouts
    )
    self.table_embeddings = nn_utils.Linear(
        config.table_dim, config.d_model, rngs=rngs
    )
    self.filter_embeddings = nn_utils.Linear(
        config.filter_dim, config.d_model, rngs=rngs
    )

  def __call__(self, scaling_output: jax.Array, x: jax.Array) -> jax.Array:
    """Returns `[scaling_output; tables; filters]`, [N, S + T + C, d]."""
    n = x.shape[0]
    filter_start = self.table_start + self.num_tables * self.table_dim
    filter_end = filter_start + self.num_filter_cols * self.filter_dim
    tables = x[:, self.table_start : filter_start].reshape(
        n, self.num_tables, self.table_dim
    )
    filters = x[:, filter_start:filter_end].reshape(
        n, self.num_filter_cols, self.filter_dim
    )
    return jnp.concatenate(
        [
            scaling_output,
            self.table_embeddings(tables),
            self.filter_embeddings(filters),
        ],
        axis=1,
    )


class AndAttention(nnx.Module):
  """PRICE `MultiHeadAttention` (module.py:11-62) with its heads fused.

  Per head: `softmax(masked_fill(q k^T / sqrt(head_size), key invalid,
  -1e9))`, dropout on the weights, times `v`; then the heads are concatenated
  and projected. Only keys are masked; padded queries are computed and never
  read.
  """

  def __init__(
      self, d_model: int, n_heads: int, dropout: float, *, rngs: nnx.Rngs
  ):
    self.n_heads = n_heads
    self.head_size = d_model // n_heads
    width = n_heads * self.head_size
    self.query = nn_utils.Linear(d_model, width, rngs=rngs)
    self.key = nn_utils.Linear(d_model, width, rngs=rngs)
    self.value = nn_utils.Linear(d_model, width, rngs=rngs)
    self.projection = nn_utils.Linear(width, d_model, rngs=rngs)
    self.dropout = nnx.Dropout(dropout, rngs=rngs)

  def __call__(
      self, x: jax.Array, key_valid: jax.Array, *, deterministic: bool
  ) -> jax.Array:
    """Self-attention over x [N, L, d] with key_valid [N, L] (True = valid)."""
    n, length, _ = x.shape

    def split_heads(t: jax.Array) -> jax.Array:
      t = t.reshape(n, length, self.n_heads, self.head_size)
      return t.transpose(0, 2, 1, 3)

    q = split_heads(self.query(x))
    k = split_heads(self.key(x))
    v = split_heads(self.value(x))
    scores = jnp.einsum('nhqd,nhkd->nhqk', q, k, precision=_HIGHEST)
    scores = scores / math.sqrt(self.head_size)
    scores = jnp.where(key_valid[:, None, None, :], scores, _AND_MASK_FILL)
    weights = jax.nn.softmax(scores, axis=-1)
    weights = self.dropout(weights, deterministic=deterministic)
    out = jnp.einsum('nhqk,nhkd->nhqd', weights, v, precision=_HIGHEST)
    out = out.transpose(0, 2, 1, 3).reshape(n, length, -1)
    return self.projection(out)


class AndBlock(nnx.Module):
  """PRICE `Block` (module.py:81-113).

  `a = LN1(h)`, `r = dropout(a + MHA(a))`, `n = LN2(r)`,
  `out = n + dropout(W2 ELU(W1 n))`: residuals come from the LayerNorm
  outputs and the first dropout acts on the residual sum.
  """

  def __init__(
      self,
      d_model: int,
      n_heads: int,
      ffn_ratio: float,
      dropout: float,
      *,
      rngs: nnx.Rngs,
  ):
    ffn_dim = int(ffn_ratio * d_model)
    self.attention = AndAttention(d_model, n_heads, dropout, rngs=rngs)
    self.norm1 = nn_utils.LayerNorm(d_model, epsilon=_LAYER_NORM_EPS)
    self.norm2 = nn_utils.LayerNorm(d_model, epsilon=_LAYER_NORM_EPS)
    self.ffn_in = nn_utils.Linear(d_model, ffn_dim, rngs=rngs)
    self.ffn_out = nn_utils.Linear(ffn_dim, d_model, rngs=rngs)
    self.attention_dropout = nnx.Dropout(dropout, rngs=rngs)
    self.ffn_dropout = nnx.Dropout(dropout, rngs=rngs)

  def __call__(
      self, h: jax.Array, key_valid: jax.Array, *, deterministic: bool
  ) -> jax.Array:
    a = self.norm1(h)
    r = a + self.attention(a, key_valid, deterministic=deterministic)
    r = self.attention_dropout(r, deterministic=deterministic)
    n = self.norm2(r)
    f = self.ffn_out(jax.nn.elu(self.ffn_in(n)))
    f = self.ffn_dropout(f, deterministic=deterministic)
    return n + f


class AndTransformer(nnx.Module):
  """PRICE `Encoder` (module.py:116-150), Canon's AND transformer.

  `n_layers` `AndBlock`s, then `LayerNorm -> Linear(d -> ffn_ratio d) -> ELU
  -> dropout -> Linear(ffn_ratio d -> d)`, with no final LayerNorm.
  """

  def __init__(
      self,
      d_model: int,
      n_layers: int,
      n_heads: int,
      ffn_ratio: float,
      dropout: float,
      *,
      rngs: nnx.Rngs,
  ):
    proj_dim = int(ffn_ratio * d_model)
    self.blocks = nnx.List([
        AndBlock(d_model, n_heads, ffn_ratio, dropout, rngs=rngs)
        for _ in range(n_layers)
    ])
    self.norm = nn_utils.LayerNorm(d_model, epsilon=_LAYER_NORM_EPS)
    self.linear = nn_utils.Linear(d_model, proj_dim, rngs=rngs)
    self.output = nn_utils.Linear(proj_dim, d_model, rngs=rngs)
    self.dropout = nnx.Dropout(dropout, rngs=rngs)

  def __call__(
      self, x: jax.Array, key_valid: jax.Array, *, deterministic: bool
  ) -> jax.Array:
    """Encodes tokens x [N, L, d]; key_valid [N, L] is True at real tokens."""
    for block in self.blocks:
      x = block(x, key_valid, deterministic=deterministic)
    y = jax.nn.elu(self.linear(self.norm(x)))
    y = self.dropout(y, deterministic=deterministic)
    return self.output(y)


class OrEncoderLayer(nnx.Module):
  """`torch.nn.TransformerEncoderLayer` as the OR transformer builds it.

  Post-norm, ReLU, `batch_first`, LayerNorm eps 1e-5, dropout at the
  attention weights, after the FFN activation and on both residual branches
  (`torch/nn/modules/transformer.py:905-942`). The in-projection is one packed
  `[d, 3d]` kernel (columns: Q, K, V; head h uses `[h * hd, (h + 1) * hd)` of
  each) initialised Xavier-uniform over the packed matrix; its bias and the
  out-projection bias start at zero (`activation.py:1116-1126`).
  """

  def __init__(
      self,
      d_model: int,
      n_heads: int,
      ffn_dim: int,
      dropout: float,
      *,
      rngs: nnx.Rngs,
  ):
    self.n_heads = n_heads
    self.head_dim = d_model // n_heads
    xavier_bound = math.sqrt(6.0 / (d_model + 3 * d_model))
    self.in_proj = nn_utils.Linear(
        d_model,
        3 * d_model,
        rngs=rngs,
        kernel_init=nn_utils.torch_uniform(xavier_bound),
        bias_init=nnx.initializers.zeros_init(),
    )
    self.out_proj = nn_utils.Linear(
        d_model, d_model, rngs=rngs, bias_init=nnx.initializers.zeros_init()
    )
    self.linear1 = nn_utils.Linear(d_model, ffn_dim, rngs=rngs)
    self.linear2 = nn_utils.Linear(ffn_dim, d_model, rngs=rngs)
    self.norm1 = nn_utils.LayerNorm(d_model, epsilon=_LAYER_NORM_EPS)
    self.norm2 = nn_utils.LayerNorm(d_model, epsilon=_LAYER_NORM_EPS)
    self.attention_dropout = nnx.Dropout(dropout, rngs=rngs)
    self.dropout = nnx.Dropout(dropout, rngs=rngs)
    self.dropout1 = nnx.Dropout(dropout, rngs=rngs)
    self.dropout2 = nnx.Dropout(dropout, rngs=rngs)

  def __call__(
      self, x: jax.Array, key_padding: jax.Array, *, deterministic: bool
  ) -> jax.Array:
    """Encodes x [B, L, d]; key_padding [B, L] is True at padded keys."""
    b, length, d = x.shape

    def split_heads(t: jax.Array) -> jax.Array:
      t = t.reshape(b, length, self.n_heads, self.head_dim)
      return t.transpose(0, 2, 1, 3)

    q, k, v = jnp.split(self.in_proj(x), 3, axis=-1)
    q, k, v = split_heads(q), split_heads(k), split_heads(v)
    scores = jnp.einsum('bhqd,bhkd->bhqk', q, k, precision=_HIGHEST)
    scores = scores / math.sqrt(self.head_dim)
    # torch turns the boolean key padding mask into an additive -inf mask.
    scores = scores + jnp.where(key_padding, -jnp.inf, 0.0)[:, None, None, :]
    weights = jax.nn.softmax(scores, axis=-1)
    weights = self.attention_dropout(weights, deterministic=deterministic)
    attn = jnp.einsum('bhqk,bhkd->bhqd', weights, v, precision=_HIGHEST)
    attn = self.out_proj(attn.transpose(0, 2, 1, 3).reshape(b, length, d))
    x = self.norm1(x + self.dropout1(attn, deterministic=deterministic))
    f = jax.nn.relu(self.linear1(x))
    f = self.linear2(self.dropout(f, deterministic=deterministic))
    return self.norm2(x + self.dropout2(f, deterministic=deterministic))


class OrTransformer(nnx.Module):
  """Canon's OR transformer (`canon/or_transformer.py`).

  Prepends a learned [CLS] token (initialised N(0, 0.02^2)) to the clause
  embeddings, runs the encoder layers with padded clauses masked as keys
  ([CLS] is never masked) and returns the [CLS] output. Like
  `torch.nn.TransformerEncoder`, which deep-copies one initialised layer, all
  layers start from the same weights.
  """

  def __init__(
      self,
      d_model: int,
      n_layers: int,
      n_heads: int,
      ffn_ratio: float,
      dropout: float,
      *,
      rngs: nnx.Rngs,
  ):
    self.cls_token = nn_utils.TrainableParam(
        0.02 * jax.random.normal(rngs.params(), (1, 1, d_model), jnp.float32)
    )
    ffn_dim = int(d_model * ffn_ratio)
    self.layers = nnx.List([
        OrEncoderLayer(d_model, n_heads, ffn_dim, dropout, rngs=rngs)
        for _ in range(n_layers)
    ])
    if n_layers > 1:
      first = nnx.state(self.layers[0], nnx.Param)
      for layer in list(self.layers)[1:]:
        nnx.update(layer, first)

  def __call__(
      self,
      clause_emb: jax.Array,
      clause_padding: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Maps clauses [B, K, d] and padding [B, K] (True = pad) to [B, d]."""
    b, _, d = clause_emb.shape
    cls = jnp.broadcast_to(self.cls_token[...], (b, 1, d))
    x = jnp.concatenate([cls, clause_emb], axis=1)
    key_padding = jnp.concatenate(
        [jnp.zeros((b, 1), jnp.bool_), clause_padding], axis=1
    )
    for layer in self.layers:
      x = layer(x, key_padding, deterministic=deterministic)
    return x[:, 0, :]


class CanonEncoder(nnx.Module):
  """Canon core: DNF clause features -> statistics embedding `stat512`.

  Holds every Canon-core weight of the reference (11,108,432 parameters with
  the default sizes, whatever the token counts). Dropout draws from the
  `dropout` stream of `rngs` (or its `default` stream). Computation follows
  the dtype of the weights and inputs: float32 in the recipe, like the
  reference, which runs Canon outside the backbone's fp16 autocast, with
  every matmul at `jax.lax.Precision.HIGHEST` under both precision policies
  (`precision.py`).
  """

  def __init__(self, config: CanonConfig, *, rngs: nnx.Rngs):
    self.config = config
    c = config
    self.scale_embedding = ScaleEmbedding(c, rngs=rngs)
    self.filter_embedding = FilterEmbedding(c, rngs=rngs)
    self.scale_encoder = AndTransformer(
        c.d_model, c.n_layers, c.n_heads, c.ffn_ratio, c.dropout, rngs=rngs
    )
    self.filter_encoder = AndTransformer(
        c.d_model, c.n_layers, c.n_heads, c.ffn_ratio, c.dropout, rngs=rngs
    )
    self.or_transformer = OrTransformer(
        c.d_model,
        c.or_n_layers,
        c.or_n_heads,
        c.or_ffn_ratio,
        c.dropout,
        rngs=rngs,
    )
    self.len_net = nn_utils.Linear(_NUM_COUNTS, c.len_dim, rngs=rngs)
    self.linear = nn_utils.Linear(c.d_model + c.len_dim, c.out_dim, rngs=rngs)
    self.dropout = nnx.Dropout(c.dropout, rngs=rngs)

  def __call__(
      self,
      canon_x: jax.Array,
      canon_mask: jax.Array,
      canon_counts: jax.Array,
      canon_num_clauses: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Encodes a batch of queries.

    Args:
      canon_x: [B, K, flat_dim] clause rows, laid out as [J join histograms |
        F fanouts | T tables | C filters]. Padded token slots hold -1000 and
        padded clauses are zero rows.
      canon_mask: [B, K, 1 + J + F + T + C]; 1 marks a real token, 0 a
        padded one (all zeros for a padded clause).
      canon_counts: [B, 4] float counts [J, F, T, C] of each query's first
        clause.
      canon_num_clauses: [B] int number of real clauses (>= 1); clauses
        `k >= canon_num_clauses` are padding.
      deterministic: Disables dropout when True (evaluation).

    Returns:
      stat512: [B, out_dim], after the ELU and the dropout.
    """
    c = self.config
    b, k = canon_x.shape[:2]
    x = jnp.asarray(canon_x).reshape(b * k, c.flat_dim)
    key_valid = jnp.asarray(canon_mask).reshape(b * k, c.mask_dim) != 0

    scale_tokens = self.scale_embedding(x)
    scaling_output = self.scale_encoder(
        scale_tokens,
        key_valid[:, : c.num_scale_tokens],
        deterministic=deterministic,
    )
    filter_tokens = self.filter_embedding(scaling_output, x)
    filtering_output = self.filter_encoder(
        filter_tokens, key_valid, deterministic=deterministic
    )
    # Clause rows are query-major, so this restores [B, K, d]
    # (canon/and_transformer.py:32-51).
    clause_emb = filtering_output[:, 0, :].reshape(b, k, c.d_model)
    num_clauses = jnp.asarray(canon_num_clauses)
    clause_padding = jnp.arange(k)[None, :] >= num_clauses[:, None]
    query_emb = self.or_transformer(
        clause_emb, clause_padding, deterministic=deterministic
    )

    len_features = self.len_net(jnp.asarray(canon_counts))
    stat = self.linear(jnp.concatenate([query_emb, len_features], axis=-1))
    stat = jax.nn.elu(stat)
    return self.dropout(stat, deterministic=deterministic)


def _reference_layout(encoder: CanonEncoder) -> list[nn_utils.LayoutEntry]:
  """Maps every reference (PyTorch) Canon parameter onto `encoder`.

  Names are relative to the reference's `PRICEEmbedder` (equivalently its
  `RegressionModel`, whose unused `output`/`final_linear*` heads are not part
  of Canon), in its state_dict order.
  """
  linear, norm = nn_utils.linear_layout, nn_utils.norm_layout
  scale = encoder.scale_embedding
  entries = linear(
      'scale_embedding.join_hist_embeddings', scale.join_hist_embeddings
  )
  entries += linear(
      'scale_embedding.fanout_embeddings', scale.fanout_embeddings
  )
  entries.append((
      'scale_embedding.virtual_token_embedding.weight',
      scale.virtual_token_embedding.embedding,
      False,
      None,
  ))
  filt = encoder.filter_embedding
  entries += linear('filter_embedding.table_embeddings', filt.table_embeddings)
  entries += linear(
      'filter_embedding.filter_embeddings', filt.filter_embeddings
  )

  for enc_name in ('scale_encoder', 'filter_encoder'):
    enc = getattr(encoder, enc_name)
    for i, block in enumerate(enc.blocks):
      prefix = f'{enc_name}.blocks.{i}'
      attn = block.attention
      for h in range(attn.n_heads):
        cols = slice(h * attn.head_size, (h + 1) * attn.head_size)
        head = f'{prefix}.attention.heads.{h}'
        for torch_name, layer in (
            ('Key', attn.key),
            ('Query', attn.query),
            ('Value', attn.value),
        ):
          entries.append(
              (f'{head}.{torch_name}.weight', layer.kernel, True, cols)
          )
          entries.append((f'{head}.{torch_name}.bias', layer.bias, False, cols))
      entries += linear(f'{prefix}.attention.projection', attn.projection)
      entries += norm(f'{prefix}.norm1', block.norm1)
      entries += norm(f'{prefix}.norm2', block.norm2)
      entries += linear(f'{prefix}.feed_forward.net.0', block.ffn_in)
      entries += linear(f'{prefix}.feed_forward.net.2', block.ffn_out)
    entries += norm(f'{enc_name}.norm', enc.norm)
    entries += linear(f'{enc_name}.linear', enc.linear)
    entries += linear(f'{enc_name}.output', enc.output)

  orx = encoder.or_transformer
  entries.append(('or_transformer.cls_token', orx.cls_token, False, None))
  for i, layer in enumerate(orx.layers):
    prefix = f'or_transformer.encoder.layers.{i}'
    entries.append(
        (f'{prefix}.self_attn.in_proj_weight', layer.in_proj.kernel, True, None)
    )
    entries.append(
        (f'{prefix}.self_attn.in_proj_bias', layer.in_proj.bias, False, None)
    )
    entries += linear(f'{prefix}.self_attn.out_proj', layer.out_proj)
    entries += linear(f'{prefix}.linear1', layer.linear1)
    entries += linear(f'{prefix}.linear2', layer.linear2)
    entries += norm(f'{prefix}.norm1', layer.norm1)
    entries += norm(f'{prefix}.norm2', layer.norm2)

  entries += linear('len_net', encoder.len_net)
  entries += linear('linear', encoder.linear)
  return entries


def to_torch_state_dict(encoder: CanonEncoder) -> dict[str, np.ndarray]:
  """Returns the weights under the reference's PyTorch names and layouts.

  The keys and layouts are those of the reference `PRICEEmbedder`'s Canon
  parameters; e.g. each AND head's `Query.weight` is `[head_size, d_model]`
  and `linear.weight` is `[out_dim, d_model + len_dim]`.
  """
  return nn_utils.export_layout(_reference_layout(encoder))


def load_torch_state_dict(
    encoder: CanonEncoder, state: Mapping[str, Any], *, prefix: str = ''
) -> list[str]:
  """Copies reference (PyTorch) Canon weights into `encoder` in place.

  Args:
    encoder: The encoder to update.
    state: Arrays keyed by the reference's parameter names, e.g. `{k:
      v.numpy() for k, v in price_embedder.state_dict().items()}`.
    prefix: Prefix of the Canon names in `state`, e.g. `'price.'` for the
      reference's joint model.

  Returns:
    The sorted keys of `state` that start with `prefix` but are not Canon
    weights (e.g. the fusion's `stat_proj.*`).

  Raises:
    KeyError: If a Canon weight is missing.
    ValueError: If a weight has the wrong shape.
  """
  return nn_utils.load_layout(_reference_layout(encoder), state, prefix)
