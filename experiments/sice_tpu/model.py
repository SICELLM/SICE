# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Statistics fusion, window pooling, prediction head and the SICE model.

SICE predicts a query's min-max-normalised log runtime from its plan text and
the statistics of its predicates. On the paper path (`experiments/train.py
--algo llm_price_finetune --canon --canon_or --n_cross_layers 2
--cross_attn_direction one --unified_window_pool`) a batch of B queries goes
through:

1. The backbone (`families.Backbone`, e.g. `bert.BertEncoder`) on every
   window of every plan, packed into one window axis of N slots
   (`window_owner` holds each window's batch row and `window_valid` marks
   real windows). An encoder's window is represented by its position-0
   hidden state; a causal decoder's (`SiceConfig.mean_pool`), whose position
   0 sees only the window's first token, by the states of all its tokens.
   With `SiceConfig.window_chunk` it runs on chunks of that many windows in
   turn (`encode_windows`). The backbone computes in its precision policy's
   dtype (bfloat16 by default, `precision.py`) and its output is cast to
   float32: Canon, the fusion, the pooling and the head compute in float32,
   with full-precision (`jax.lax.Precision.HIGHEST`) matmuls.
2. `canon.CanonEncoder`, which encodes the predicates into `stat512`.
3. `StatisticsFusion`: `stat_proj(stat512)` is one context token per query,
   and two `PlanCrossAttentionBlock`s refine each window's position-0 state
   (an encoder) or each of its tokens' states (a causal decoder, in chunks of
   `SiceConfig.fusion_chunk` tokens: `fused_token_sums`) by attending to its
   owner's token.
4. `pool_windows`: each window's vector, its refined position-0 state or the
   mean of its real tokens' refined states (BOS included; `token_mean`), is
   L2-normalised and each query's valid windows are averaged into `e`.
5. `PredictionHead` maps `z = [e; stat512]` to a sigmoid output.

Windows are processed independently up to the per-query mean, so the packing
(order, padding windows, slot count) does not change the outputs, nor do the
window chunks and a decoder's token chunks in evaluation (in training each
chunk draws its own dropout masks).

This reproduces `PlanCrossAttentionBlock`, `_zero_init_block`, `_segment_mean`
and the unified per-window branch of `PRICEEmbedder.forward`, with its
causal-decoder readout (`experiments/sice_lib.py:1292-1302, 1367-1488,
1584-1600, 1714-1740`), `LLMPriceJointModel.forward` (`:1864-1867`) and
`Prediction` (`evaluation/trainer.py:43-94`). Facts that shape the port:

* The context is one token with an all-ones mask, so every attention softmax
  is identically 1 and a block acts on each plan token independently: running
  the blocks on position 0 only is exact for an encoder, and so is running
  them on chunks of a decoder's tokens. The attention queries, keys and
  first LayerNorm still run, as in the reference (their gradient is zero).
* Dropout acts on the attention weights (independently per head), on the
  attention output and on the feed-forward output; the head has none.
* The attention output projection and the last feed-forward layer start at
  zero, so every block starts as the identity.
* The eight per-head `Linear(D, D/8)` query, key and value layers of a block
  are fused into one `Linear(D, D)` each (head h owns columns
  `[h * D/8, (h + 1) * D/8)`): exact, with the same parameter count and
  initial distribution.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
import math
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np

# Aliased: `SiceConfig` has fields named `lora` and `canon`; `bert` follows.
from sice_tpu import bert as bert_lib
from sice_tpu import canon as canon_lib
from sice_tpu import families
from sice_tpu import lora as lora_lib
from sice_tpu import nn_utils

# torch.nn.LayerNorm's default epsilon, used by both fusion LayerNorms.
_LAYER_NORM_EPS = 1e-5
# torch.nn.functional.normalize's default epsilon.
_NORMALIZE_EPS = 1e-12
# Width of the fusion feed-forward layer over the model width.
_FFN_RATIO = 4
# Reference attribute names of the head's linear layers, in forward order.
_HEAD_LAYERS = ('out_mlp1', 'mid_mlp1', 'mid_mlp2', 'out_mlp2')
# Full float32 matmuls under every precision policy (`precision.py`).
_HIGHEST = jax.lax.Precision.HIGHEST


class PlanCrossAttentionBlock(nnx.Module):
  """The reference `PlanCrossAttentionBlock` (sice_lib.py:1442-1474).

  For plan tokens `x` and context tokens `c`:

    a = Proj(concat_h(dropout(softmax(q_h k_h^T / sqrt(D/H))) v_h))
    x = x + dropout(a)
    x = x + dropout(W2 gelu(W1 LN2(x)))

  with `q_h = LN1(x) Wq_h + bq_h`, `k_h = c Wk_h + bk_h` and
  `v_h = c Wv_h + bv_h`. Only the queries are normalised; the context enters
  the keys and values as is. LayerNorm epsilon is 1e-5 and GELU is exact.
  `Proj` and `W2` start at zero, so the block starts as the identity. Every
  context token is attended (the reference's mask is all ones).
  """

  def __init__(
      self,
      dim: int,
      *,
      num_heads: int = 8,
      dropout: float = 0.1,
      rngs: nnx.Rngs,
  ):
    """Builds the block.

    Args:
      dim: Model width D (the backbone's hidden size), a multiple of H.
      num_heads: Attention heads H.
      dropout: Rate of the three dropout sites.
      rngs: Streams for the weights (`params`) and the dropout masks
        (`dropout`, falls back to `default`).
    """
    self.dim = dim
    self.num_heads = num_heads
    self.head_dim = dim // num_heads
    zeros = nnx.initializers.zeros_init()
    self.norm1 = nn_utils.LayerNorm(dim, epsilon=_LAYER_NORM_EPS)
    self.query = nn_utils.Linear(dim, dim, rngs=rngs)
    self.key = nn_utils.Linear(dim, dim, rngs=rngs)
    self.value = nn_utils.Linear(dim, dim, rngs=rngs)
    self.attention_dropout = nnx.Dropout(dropout, rngs=rngs)
    self.projection = nn_utils.Linear(
        dim, dim, rngs=rngs, kernel_init=zeros, bias_init=zeros
    )
    self.attention_output_dropout = nnx.Dropout(dropout, rngs=rngs)
    self.norm2 = nn_utils.LayerNorm(dim, epsilon=_LAYER_NORM_EPS)
    self.ffn_in = nn_utils.Linear(dim, _FFN_RATIO * dim, rngs=rngs)
    self.ffn_out = nn_utils.Linear(
        _FFN_RATIO * dim, dim, rngs=rngs, kernel_init=zeros, bias_init=zeros
    )
    self.ffn_dropout = nnx.Dropout(dropout, rngs=rngs)

  def _split_heads(self, t: jax.Array) -> jax.Array:
    return t.reshape(*t.shape[:-1], self.num_heads, self.head_dim)

  def __call__(
      self, x: jax.Array, context: jax.Array, *, deterministic: bool
  ) -> jax.Array:
    """Refines plan tokens with the context.

    Args:
      x: [..., D] plan tokens (on the paper path, each window's position 0).
      context: [..., C, D] context tokens (C = 1 on the paper path: the
        projected statistics embedding); its leading dimensions broadcast to
        those of `x`.
      deterministic: If True (evaluation), every dropout is off.

    Returns:
      [..., D], the refined tokens.
    """
    lead = x.shape[:-1]
    q = self._split_heads(self.query(self.norm1(x)))  # [..., H, hd]
    kv_shape = (*lead, *context.shape[-2:-1], self.num_heads, self.head_dim)
    k = jnp.broadcast_to(self._split_heads(self.key(context)), kv_shape)
    v = jnp.broadcast_to(self._split_heads(self.value(context)), kv_shape)
    scores = jnp.einsum('...hd,...chd->...hc', q, k, precision=_HIGHEST)
    scores = scores / math.sqrt(self.head_dim)
    weights = jax.nn.softmax(scores, axis=-1)  # [..., H, C]
    weights = self.attention_dropout(weights, deterministic=deterministic)
    heads = jnp.einsum('...hc,...chd->...hd', weights, v, precision=_HIGHEST)
    heads = heads.reshape(x.shape)
    attn = self.projection(heads)
    x = x + self.attention_output_dropout(attn, deterministic=deterministic)
    ffn = self.ffn_out(nn_utils.gelu_exact(self.ffn_in(self.norm2(x))))
    return x + self.ffn_dropout(ffn, deterministic=deterministic)


class StatisticsFusion(nnx.Module):
  """`stat_proj` plus the plan-side cross-attention blocks.

  `c = stat_proj(stat512)` (`Linear(stat_dim -> D)`, no LayerNorm) is the
  single context token of every window of a query (the reference's
  `ctx_w = stat_ctx[win_owner]`, sice_lib.py:1633-1638, 1706-1713).
  """

  def __init__(
      self,
      dim: int,
      stat_dim: int = 512,
      *,
      num_layers: int = 2,
      num_heads: int = 8,
      dropout: float = 0.1,
      rngs: nnx.Rngs,
  ):
    """Builds the fusion.

    Args:
      dim: Model width D (the backbone's hidden size).
      stat_dim: Width of the statistics embedding.
      num_layers: Number of `PlanCrossAttentionBlock`s.
      num_heads: Attention heads per block.
      dropout: Dropout rate of the blocks.
      rngs: Streams for the weights and the dropout masks.
    """
    self.dim = dim
    self.stat_dim = stat_dim
    self.stat_proj = nn_utils.Linear(stat_dim, dim, rngs=rngs)
    self.blocks = nnx.List([
        PlanCrossAttentionBlock(
            dim, num_heads=num_heads, dropout=dropout, rngs=rngs
        )
        for _ in range(num_layers)
    ])

  def __call__(
      self,
      h0: jax.Array,
      stat512: jax.Array,
      window_owner: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Refines the windows' position-0 states with their owners' statistics.

    Args:
      h0: [N, D] position-0 hidden states of the packed windows (any
        [N, ..., D] works; e.g. [N, T, D] refines every token).
      stat512: [B, stat_dim] statistics embeddings of the batch's queries.
      window_owner: [N] int, the query (row of `stat512`) of each window.
      deterministic: If True (evaluation), every dropout is off.

    Returns:
      The refined states, shaped like `h0`.
    """
    window_owner = jnp.asarray(window_owner)
    # The reference's `ctx_w = stat_ctx[win_owner]`: [N, 1, ..., 1, 1, D],
    # one context token per window (shared by all of its tokens).
    context = self.stat_proj(stat512)[window_owner]
    context = context.reshape(
        context.shape[0], *([1] * (h0.ndim - 2)), 1, self.dim
    )
    x = h0
    for block in self.blocks:
      x = block(x, context, deterministic=deterministic)
    return x


def pool_windows(
    x: jax.Array,
    window_owner: jax.Array,
    window_valid: jax.Array,
    num_rows: int,
) -> jax.Array:
  """L2-normalises every window's vector and averages each query's windows.

  The reference's `_segment_mean(F.normalize(llm_w[:, 0, :], p=2, dim=1),
  win_owner, B)` (sice_lib.py:1292-1302, 1720) on packed windows:
  `u_w = x_w / max(||x_w||_2, 1e-12)` and, for query b,
  `e_b = sum_{valid w, owner w = b} u_w / max(n_b, 1)` with n_b its number
  of valid windows; the mean is not renormalised. The sums are segment sums
  over the owners, so the window order does not matter. Invalid (padding)
  windows reach neither the output nor the gradient, even when they hold
  non-finite values. A query without a valid window (a padding row) gets
  e = 0. A zero vector normalises to zero with PyTorch's finite gradient
  (`1 / 1e-12` times the upstream gradient), not NaN.

  Args:
    x: [N, D] window vectors.
    window_owner: [N] int, the query of each window, in [0, num_rows).
    window_valid: [N] bool (or 0/1); True marks a real window.
    num_rows: B, the number of queries (static).

  Returns:
    [B, D] pooled embeddings.
  """
  x = jnp.asarray(x)
  owner = jnp.asarray(window_owner)
  valid = jnp.asarray(window_valid).astype(bool)
  # Padding windows become zero vectors, which normalise to exact zeros.
  x = jnp.where(valid[:, None], x, 0.0)
  sq_norm = jnp.sum(jnp.square(x), axis=-1, keepdims=True)
  nonzero = sq_norm > 0
  # sqrt is evaluated away from 0: a zero vector gets the norm's zero
  # subgradient (as in PyTorch) instead of NaN.
  norm = jnp.where(nonzero, jnp.sqrt(jnp.where(nonzero, sq_norm, 1.0)), 0.0)
  unit = x / jnp.maximum(norm, _NORMALIZE_EPS)
  total = jax.ops.segment_sum(unit, owner, num_segments=num_rows)
  count = jax.ops.segment_sum(
      valid.astype(x.dtype), owner, num_segments=num_rows
  )
  return total / jnp.maximum(count, 1.0)[:, None]


class PredictionHead(nnx.Module):
  """The reference `Prediction(in_dim, hidden)` with its default arguments.

  `hid = ReLU(out_mlp1(z))`, `mid = ReLU(mid_mlp2(ReLU(mid_mlp1(hid))))`,
  `y = sigmoid(out_mlp2(hid + mid))` (evaluation/trainer.py:43-94); no
  dropout or normalisation, PyTorch default initialisation.
  """

  def __init__(self, in_dim: int, hidden: int = 2048, *, rngs: nnx.Rngs):
    """Builds the head.

    Args:
      in_dim: Width of `z` (the backbone's hidden size + 512).
      hidden: Width of the three hidden layers.
      rngs: Stream for the weights (`params`).
    """
    self.in_dim = in_dim
    self.hidden = hidden
    self.out_mlp1 = nn_utils.Linear(in_dim, hidden, rngs=rngs)
    self.mid_mlp1 = nn_utils.Linear(hidden, hidden, rngs=rngs)
    self.mid_mlp2 = nn_utils.Linear(hidden, hidden, rngs=rngs)
    self.out_mlp2 = nn_utils.Linear(hidden, 1, rngs=rngs)

  def __call__(self, z: jax.Array) -> jax.Array:
    """Maps z [B, in_dim] to predictions [B] in (0, 1)."""
    hid = jax.nn.relu(self.out_mlp1(z))
    mid = jax.nn.relu(self.mid_mlp1(hid))
    mid = jax.nn.relu(self.mid_mlp2(mid))
    return jax.nn.sigmoid(self.out_mlp2(hid + mid))[..., 0]


def _scan_chunks(
    module: nnx.Module,
    fn: Callable[..., jax.Array],
    xs: tuple[jax.Array, ...],
    *,
    deterministic: bool,
) -> jax.Array:
  """Runs `fn(module, *x)` on each chunk x of `xs` in turn (`nnx.scan`).

  In training every random stream of the module draws one key per call,
  split into one key per chunk (`nnx.split_rngs`), so each chunk, and each
  call, draws its own dropout masks; afterwards every stream holds its
  unsplit key again, one draw further. (A loop over chunks that closed over
  the streams would reuse one mask for every chunk, and `jax.lax.map` over
  the module raises in training.) In evaluation nothing is split and no
  stream moves.

  Args:
    module: The module that `fn` runs, shared by every chunk.
    fn: `fn(module, *x)`, where x holds one chunk of each array of `xs`.
    xs: Arrays whose leading axis indexes the chunks, of one length.
    deterministic: If True (evaluation), every dropout is off.

  Returns:
    `fn`'s outputs, stacked over the chunks on a leading axis.
  """
  in_axes = (0,) * len(xs)
  if deterministic:
    # No dropout runs: every chunk shares the whole state, unsplit.
    every = nnx.StateAxes({...: None})
    return nnx.scan(fn, in_axes=(every, *in_axes), out_axes=0)(module, *xs)
  # Chunk k gets key k of every stream; the rest of the state is shared.
  keyed = nnx.StateAxes({nnx.RngState: 0, ...: None})
  with nnx.split_rngs(module, splits=xs[0].shape[0]):
    return nnx.scan(fn, in_axes=(keyed, *in_axes), out_axes=0)(module, *xs)


def encode_windows(
    encoder: families.Backbone,
    input_ids: jax.Array,
    attention_mask: jax.Array,
    *,
    deterministic: bool,
    window_chunk: int | None,
) -> jax.Array:
  """Runs the backbone on a batch's packed windows, at once or in chunks.

  Chunks bound the backbone's activation memory to that of `window_chunk`
  windows in evaluation and in training, where each chunk is rematerialised
  (`nnx.remat`, which leaves its dropout masks unchanged): the backward pass
  keeps the chunks' inputs and runs each chunk's forward again, whether or
  not the layers are rematerialised too (if they are, the remats nest and
  each layer's forward runs a third time). Of the n = N / window_chunk chunks,
  chunk k holds windows k, k + n, k + 2n, ...: when the window axis is split
  over devices in blocks (the `fsdp` axis) and `window_chunk` is a multiple
  of their number, every chunk splits evenly over them too. The chunks run
  through the backbone in turn (`_scan_chunks`) and their outputs are put
  back in window order.

  In training each chunk, and each call, draws its own dropout masks, and in
  evaluation no random stream moves (`_scan_chunks`). Windows are encoded
  independently, so evaluation outputs equal the unchunked ones up to float
  rounding; in training the method is the same and only the masks differ.

  Args:
    encoder: The backbone (`families.Backbone`).
    input_ids: [N, T] int token ids of the packed windows.
    attention_mask: [N, T], 1 for real tokens, 0 for padding.
    deterministic: If True (evaluation), every dropout is off.
    window_chunk: The windows per backbone call, a divisor of N; None for
      one call on every window.

  Returns:
    [N, T, D], the backbone's hidden states of the windows, in order.

  Raises:
    ValueError: If `window_chunk` does not divide N.
  """
  if window_chunk is None:
    return encoder(input_ids, attention_mask, deterministic=deterministic)
  num_windows = input_ids.shape[0]
  if window_chunk < 1 or num_windows % window_chunk:
    raise ValueError(
        f'window_chunk={window_chunk} must divide the {num_windows} windows'
        ' of the batch.'
    )
  num_chunks = num_windows // window_chunk

  def chunked(x: jax.Array) -> jax.Array:
    # [N, ...] -> [n, window_chunk, ...]; [k, j] is window k + j * n.
    return x.reshape(window_chunk, num_chunks, *x.shape[1:]).swapaxes(0, 1)

  def encode(
      backbone: families.Backbone, ids: jax.Array, mask: jax.Array
  ) -> jax.Array:
    return backbone(ids, mask, deterministic=deterministic)

  if not deterministic:
    # The backward pass runs each chunk's forward again, instead of keeping
    # the activations of every chunk.
    encode = nnx.remat(encode)
  hidden = _scan_chunks(
      encoder,
      encode,
      (chunked(input_ids), chunked(attention_mask)),
      deterministic=deterministic,
  )
  # [n, window_chunk, T, D] -> [N, T, D] in window order.
  return hidden.swapaxes(0, 1).reshape(num_windows, *hidden.shape[2:])


def _real_token_count(attention_mask: jax.Array) -> jax.Array:
  """[N, 1] float32: the real tokens of each window, or 1 if it has none."""
  real = jnp.asarray(attention_mask).astype(bool)
  return jnp.maximum(jnp.sum(real, axis=1), 1).astype(jnp.float32)[:, None]


def token_mean(x: jax.Array, attention_mask: jax.Array) -> jax.Array:
  """The mean of each window's real tokens: a causal decoder's window vector.

  The reference's `(llm_w * m).sum(1) / m.sum(1).clamp(min=1)`
  (`experiments/sice_lib.py:1728-1732`), with `where` in place of the
  product, so that padded positions reach neither the mean nor its gradient
  even when they hold non-finite values. A window without a real token (a
  padding window) gets 0.

  Args:
    x: [N, T, D] float32 token states.
    attention_mask: [N, T], 1 for real tokens, 0 for padding.

  Returns:
    [N, D]: `sum(where(mask, x, 0), axis=1) / max(count, 1)`, count being the
    window's real tokens.
  """
  real = jnp.asarray(attention_mask).astype(bool)
  total = jnp.sum(jnp.where(real[..., None], x, 0.0), axis=1)
  return total / _real_token_count(attention_mask)


def fused_token_sums(
    fusion: StatisticsFusion,
    hidden: jax.Array,
    attention_mask: jax.Array,
    stat512: jax.Array,
    window_owner: jax.Array,
    *,
    chunk: int,
    deterministic: bool,
) -> jax.Array:
  """Fuses every token of the windows, in chunks of tokens, and sums them.

  The fusion acts on each token alone (its context is one token), so
  running it on chunks of a window's tokens is exact. Each chunk is
  rematerialised (`nnx.remat`), so the backward pass holds the fusion's
  activations (up to [N, chunk, 4D] in the feed-forward layer) of one chunk
  at a time, never [N, T, 4D]. Padded positions are zeroed before the
  fusion and left out of the sums, both with `where`: they may hold anything
  (the backbone's states of padding, or ±3e38 or NaN), and junk that reached
  the fusion would make its gradients non-finite even with the sum leaving
  it out.

  The chunks run through the fusion in turn (`_scan_chunks`): in training
  each chunk, and each call, draws its own dropout masks, and in evaluation
  no random stream moves.

  Args:
    fusion: The fusion.
    hidden: [N, T, D] the backbone's hidden states of the packed windows, in
      any float dtype (the fusion computes in float32).
    attention_mask: [N, T], 1 for real tokens, 0 for padding.
    stat512: [B, stat_dim] statistics embeddings of the batch's queries.
    window_owner: [N] int, the query (row of `stat512`) of each window.
    chunk: Tokens per chunk, at least 1; if it does not divide T, the T
      tokens form one chunk.
    deterministic: If True (evaluation), every dropout is off.

  Returns:
    [C, N, D] float32, C the number of chunks: for chunk c and window n, the
    sum of the fused states of the window's real tokens among the chunk's
    tokens (c * chunk to (c + 1) * chunk - 1).
  """
  hidden = jnp.asarray(hidden)
  num_windows, num_tokens = hidden.shape[:2]
  if num_tokens % chunk:
    chunk = num_tokens
  num_chunks = num_tokens // chunk
  real = jnp.asarray(attention_mask).astype(bool)
  hidden = jnp.where(real[..., None], hidden, 0)

  def chunked(x: jax.Array) -> jax.Array:
    # [N, T, ...] -> [C, N, chunk, ...]; [c, :, j] is token c * chunk + j.
    shape = (num_windows, num_chunks, chunk, *x.shape[2:])
    return x.reshape(shape).swapaxes(0, 1)

  @nnx.remat
  def fuse_and_sum(
      module: StatisticsFusion, states: jax.Array, is_real: jax.Array
  ) -> jax.Array:
    # [N, chunk, D] -> [N, D]: the fused states of the chunk's real tokens,
    # summed.
    fused = module(
        states.astype(jnp.float32),
        stat512,
        window_owner,
        deterministic=deterministic,
    )
    return jnp.sum(jnp.where(is_real[..., None], fused, 0.0), axis=1)

  return _scan_chunks(
      fusion,
      fuse_and_sum,
      (chunked(hidden), chunked(real)),
      deterministic=deterministic,
  )


@dataclasses.dataclass(frozen=True)
class SiceConfig:
  """Architecture of `SiceModel` (defaults: the paper path).

  Attributes:
    backbone: The backbone's architecture (its `config`, e.g. a
      `bert.BertConfig`): `hidden_size` is the width of its output.
    lora: LoRA adapters of the backbone (None: frozen backbone, no LoRA).
    canon: The Canon encoder's sizes.
    fusion_layers: Number of fusion blocks.
    fusion_heads: Attention heads per fusion block.
    fusion_dropout: Dropout rate of the fusion blocks.
    head_hidden: Hidden width of the prediction head.
    window_chunk: The windows per backbone call (`encode_windows`), a
      divisor of every batch's window count; None: every window at once.
      The chunks bound the backbone's memory in evaluation and in training,
      where each chunk's forward runs again in the backward pass.
    mean_pool: Whether the backbone is a causal decoder, whose position 0
      sees only a window's first token: the fusion then refines every token
      of a window, which is read as the mean of its real tokens (BOS
      included). False (an encoder): position 0 is refined and read.
    fusion_chunk: With `mean_pool`, the tokens per fusion call
      (`fused_token_sums`), at least 1; it bounds the fusion's activation
      memory. A batch whose T it does not divide runs in one call. Outputs do
      not depend on it beyond float rounding, but in training each chunk
      draws its own dropout masks.

  Raises:
    ValueError: If `fusion_chunk` is below 1.
  """

  backbone: Any
  lora: lora_lib.LoraConfig | None
  canon: canon_lib.CanonConfig
  fusion_layers: int = 2
  fusion_heads: int = 8
  fusion_dropout: float = 0.1
  head_hidden: int = 2048
  window_chunk: int | None = None
  mean_pool: bool = False
  fusion_chunk: int = 512

  def __post_init__(self):
    if self.fusion_chunk < 1:
      raise ValueError(f'fusion_chunk={self.fusion_chunk} must be at least 1.')

  @property
  def hidden_size(self) -> int:
    """D, the width of the backbone's output."""
    return self.backbone.hidden_size

  @property
  def stat_dim(self) -> int:
    """Width of the statistics embedding (512)."""
    return self.canon.out_dim

  @property
  def head_in_dim(self) -> int:
    """Width of z = [pooled plan embedding; statistics embedding]."""
    return self.hidden_size + self.stat_dim


class SiceModel(nnx.Module):
  """The SICE cost model (reference `LLMPriceJointModel` on the paper path).

  Attributes:
    config: The architecture.
    encoder: The frozen backbone with its LoRA adapters (`nnx.Param` /
      `nnx.LoRAParam`), stored and computing as its precision policy sets
      (`precision.py`).
    canon: The Canon statistics encoder (`TrainableParam`). The optimizer
      groups its weights by this attribute name (`optim.CANON_ATTR`).
    fusion: `StatisticsFusion` (`TrainableParam`).
    head: `PredictionHead` (`TrainableParam`).
  """

  def __init__(
      self,
      config: SiceConfig,
      *,
      rngs: nnx.Rngs,
      encoder: families.Backbone | None = None,
  ):
    """Builds the model.

    Args:
      config: The architecture.
      rngs: Streams for the weights (`params`) and the dropout masks
        (`dropout`, falls back to `default`).
      encoder: A ready backbone, e.g. from `families.load_backbone`, of
        architecture `config.backbone` and with the adapters of
        `config.lora`. If None (for tests), `config.backbone` must be a
        `bert.BertConfig`: a BERT encoder with random frozen weights is
        built, in float32 throughout, and given its adapters and dropout
        streams from `rngs`, as `bert.load_pretrained` does after loading.
    """
    if encoder is None:
      encoder = bert_lib.BertEncoder(config.backbone, rngs=rngs)
      lora_lib.attach_training_modules(
          encoder, bert_lib.LORA_TARGETS, config.lora, rngs=rngs
      )
    self.config = config
    self.encoder = encoder
    self.canon = canon_lib.CanonEncoder(config.canon, rngs=rngs)
    self.fusion = StatisticsFusion(
        config.hidden_size,
        config.stat_dim,
        num_layers=config.fusion_layers,
        num_heads=config.fusion_heads,
        dropout=config.fusion_dropout,
        rngs=rngs,
    )
    self.head = PredictionHead(
        config.head_in_dim, config.head_hidden, rngs=rngs
    )

  def embed(
      self,
      input_ids: jax.Array,
      attention_mask: jax.Array,
      window_owner: jax.Array,
      window_valid: jax.Array,
      canon_x: jax.Array,
      canon_mask: jax.Array,
      canon_counts: jax.Array,
      canon_num_clauses: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """The head's input z = [pooled plan embedding; stat512], [B, D + 512].

    The reference's `LLMPriceJointModel.forward_embeddings`. A window is read
    at position 0, or with `config.mean_pool` (a causal decoder) as the mean
    of its real tokens, each fused (`fused_token_sums`).

    Args:
      input_ids: [N, T] int token ids of the batch's packed windows (N a
        multiple of `config.window_chunk`, if set).
      attention_mask: [N, T], 1 for real tokens, 0 for padding.
      window_owner: [N] int, the query (batch row, in [0, B)) of each
        window.
      window_valid: [N] bool, True for real windows. Invalid (padding)
        windows do not affect any output; a query without a valid window
        pools to a zero plan embedding.
      canon_x: [B, K, flat_dim] Canon clause features.
      canon_mask: [B, K, mask_dim] Canon token masks.
      canon_counts: [B, 4] first-clause token counts.
      canon_num_clauses: [B] int number of real clauses.
      deterministic: If True (evaluation), every dropout is off.

    Returns:
      [B, D + stat_dim] float32.
    """
    input_ids = jnp.asarray(input_ids)
    attention_mask = jnp.asarray(attention_mask)
    window_owner = jnp.asarray(window_owner)
    window_valid = jnp.asarray(window_valid)
    hidden = encode_windows(
        self.encoder,
        input_ids,
        attention_mask,
        deterministic=deterministic,
        window_chunk=self.config.window_chunk,
    )
    if self.config.mean_pool:
      # One dropout draw of stat512 feeds every chunk's context and z.
      stat512 = self.canon(
          canon_x,
          canon_mask,
          canon_counts,
          canon_num_clauses,
          deterministic=deterministic,
      )
      sums = fused_token_sums(
          self.fusion,
          hidden,
          attention_mask,
          stat512,
          window_owner,
          chunk=self.config.fusion_chunk,
          deterministic=deterministic,
      )
      # [N, D]: the mean of each window's fused real tokens.
      refined = jnp.sum(sums, axis=0) / _real_token_count(attention_mask)
    else:
      # [N, D]; the fusion, the pooling and the head compute in float32.
      h0 = hidden[:, 0, :].astype(jnp.float32)
      stat512 = self.canon(
          canon_x,
          canon_mask,
          canon_counts,
          canon_num_clauses,
          deterministic=deterministic,
      )
      # One dropout draw of stat512 feeds both the context and z.
      refined = self.fusion(
          h0, stat512, window_owner, deterministic=deterministic
      )
    pooled = pool_windows(refined, window_owner, window_valid, stat512.shape[0])
    return jnp.concatenate([pooled, stat512], axis=-1)

  def __call__(
      self, *args: jax.Array, deterministic: bool, **kwargs: jax.Array
  ) -> jax.Array:
    """Predicts the normalised log runtimes, [B] in (0, 1).

    Args:
      *args: The inputs of `embed`.
      deterministic: If True (evaluation), every dropout is off.
      **kwargs: The inputs of `embed`.

    Returns:
      [B] predictions.
    """
    return self.head(self.embed(*args, deterministic=deterministic, **kwargs))


# ----------------------------------------------------------------------------
# PyTorch reference names (no torch).
# ----------------------------------------------------------------------------


def _block_layout(
    prefix: str, block: PlanCrossAttentionBlock
) -> list[nn_utils.LayoutEntry]:
  """Reference names of one block, in the reference's state_dict order."""
  entries = nn_utils.norm_layout(f'{prefix}.norm1', block.norm1)
  for h in range(block.num_heads):
    cols = slice(h * block.head_dim, (h + 1) * block.head_dim)
    for torch_name, layer in (
        ('Query', block.query),
        ('Key', block.key),
        ('Value', block.value),
    ):
      name = f'{prefix}.cross_attn.heads.{h}.{torch_name}'
      entries.append((f'{name}.weight', layer.kernel, True, cols))
      entries.append((f'{name}.bias', layer.bias, False, cols))
  entries += nn_utils.linear_layout(
      f'{prefix}.cross_attn.projection', block.projection
  )
  entries += nn_utils.norm_layout(f'{prefix}.norm2', block.norm2)
  entries += nn_utils.linear_layout(f'{prefix}.feed_forward.0', block.ffn_in)
  entries += nn_utils.linear_layout(f'{prefix}.feed_forward.2', block.ffn_out)
  return entries


def _layout(
    module: StatisticsFusion | PredictionHead,
) -> list[nn_utils.LayoutEntry]:
  """Maps the reference parameter names onto `module`'s variables.

  Fusion names are those of the reference `PRICEEmbedder` (`*_price.pt`);
  head names those of `Prediction` (`*_mlp.pt`).
  """
  if isinstance(module, StatisticsFusion):
    entries = nn_utils.linear_layout('stat_proj', module.stat_proj)
    for i, block in enumerate(module.blocks):
      entries += _block_layout(f'cross_attn_blocks.{i}', block)
    return entries
  if isinstance(module, PredictionHead):
    entries = []
    for name in _HEAD_LAYERS:
      entries += nn_utils.linear_layout(name, getattr(module, name))
    return entries
  raise TypeError(
      f'Expected a StatisticsFusion or PredictionHead, got {type(module)}.'
  )


def to_torch_state_dict(
    module: StatisticsFusion | PredictionHead,
) -> dict[str, np.ndarray]:
  """Returns the weights under the reference's PyTorch names and layouts.

  Args:
    module: A `StatisticsFusion` (keys `stat_proj.*` and
      `cross_attn_blocks.{i}.*` with per-head `Query`/`Key`/`Value` of shape
      [D/H, D]) or a `PredictionHead` (keys `out_mlp1.*`, `mid_mlp1.*`,
      `mid_mlp2.*`, `out_mlp2.*`). Linear weights are [out, in].

  Returns:
    A `{name: float32 array}` dict.
  """
  return nn_utils.export_layout(_layout(module))


def load_torch_state_dict(
    module: StatisticsFusion | PredictionHead,
    state: Mapping[str, Any],
    *,
    prefix: str = '',
) -> list[str]:
  """Copies reference (PyTorch) weights into `module` in place.

  Nothing is changed if a weight is missing (KeyError) or misshaped
  (ValueError).

  Args:
    module: A `StatisticsFusion` or a `PredictionHead`.
    state: Arrays keyed by the reference names (see `to_torch_state_dict`),
      e.g. a `*_price.pt` or `*_mlp.pt` state dict converted to numpy.
    prefix: Prefix of the names in `state` (e.g. `'price.'` or `'mlp.'` for
      the reference joint model's state dict).

  Returns:
    The sorted keys of `state` that start with `prefix` but were not used
    (e.g. the Canon weights of a `*_price.pt`).
  """
  return nn_utils.load_layout(_layout(module), state, prefix)


def to_torch_state_dicts(model: SiceModel) -> dict[str, dict[str, np.ndarray]]:
  """The reference's saved state dicts of the trainable modules.

  Args:
    model: The model.

  Returns:
    `{'price': ..., 'mlp': ...}`: `price` holds the Canon and fusion weights
    under the names of the reference `PRICEEmbedder` (`*_price.pt`) and
    `mlp` the head's (`*_mlp.pt`). LoRA weights are exported by
    `bert.export_torch_weights`.
  """
  price = canon_lib.to_torch_state_dict(model.canon)
  price.update(to_torch_state_dict(model.fusion))
  return {'price': price, 'mlp': to_torch_state_dict(model.head)}


def load_torch_state_dicts(
    model: SiceModel,
    *,
    price: Mapping[str, Any] | None = None,
    mlp: Mapping[str, Any] | None = None,
) -> None:
  """Loads the reference's `*_price.pt` and/or `*_mlp.pt` weights.

  Every weight must be present and every key used. LoRA weights load with
  `bert.load_torch_weights`.

  Args:
    model: The model to update in place.
    price: Canon + fusion weights under the reference `PRICEEmbedder` names
      (numpy arrays), or None.
    mlp: Head weights under the reference `Prediction` names, or None.

  Raises:
    KeyError: If a weight is missing.
    ValueError: On a wrong shape or an unknown key. Modules loaded before the
      error keep their new weights.
  """
  if price is not None:
    unused = set(canon_lib.load_torch_state_dict(model.canon, price))
    unused &= set(load_torch_state_dict(model.fusion, price))
    if unused:
      raise ValueError(
          f'Unknown keys in the price state dict: {sorted(unused)}.'
      )
  if mlp is not None:
    unused = load_torch_state_dict(model.head, mlp)
    if unused:
      raise ValueError(f'Unknown keys in the mlp state dict: {unused}.')
