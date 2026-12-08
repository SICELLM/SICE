# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for the SICE recipe's fusion, pooling, head and assembled model."""

from __future__ import annotations

import collections
from collections.abc import Callable
import dataclasses
import functools
import math
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np

import hf_parity
import sice_testing
from sice_tpu import bert
from sice_tpu import canon
from sice_tpu import model as sice_model
from sice_tpu import nn_utils
from sice_tpu import optim

# Reference parameter counts for D = 256 / 384 / 768 (BERT-2, SentBERT,
# BERT-4): fusion = stat_proj (513 D) + 2 blocks of 12 D^2 + 13 D.
_FUSION_PARAMS = {256: 1_710_848, 384: 3_745_920, 768: 14_569_728}
_HEAD_PARAMS = {256: 9_969_665, 384: 10_231_809, 768: 11_018_241}
_CANON_PARAMS = 11_108_432
# Paper backbones: architecture, LoRA (q/v, rank 8) parameters, frozen
# BertModel parameters without the pooler, and the total trainable count.
_PAPER = {
    'bert2': (
        dict(
            hidden_size=256, num_layers=2, num_heads=4, intermediate_size=1024
        ),
        16_384,
        9_525_248,
        22_805_329,
    ),
    'sentbert': (
        dict(
            hidden_size=384, num_layers=12, num_heads=12, intermediate_size=1536
        ),
        147_456,
        33_212_160,
        25_233_617,
    ),
    'bert4': (
        dict(
            hidden_size=768, num_layers=4, num_heads=12, intermediate_size=3072
        ),
        98_304,
        52_188_672,
        36_794_705,
    ),
}
_TPCH_DIMS = (1, 11, 12, 7, 6)

_D = 16  # Width of the tiny model (8 fusion heads of size 2).
_T = 10  # Tokens per window in the tiny batches.
_TINY_BERT = bert.BertConfig(
    vocab_size=41,
    hidden_size=_D,
    num_layers=2,
    num_heads=2,
    intermediate_size=32,
    max_position_embeddings=_T,
)
_TINY_CANON = canon.CanonConfig(
    num_join_cols=2,
    num_fanouts=2,
    num_tables=2,
    num_filter_cols=2,
    max_clauses=2,
    d_model=16,
    n_layers=1,
    n_heads=4,
    ffn_ratio=2.0,
    hist_dim=5,
    fanout_dim=7,
    table_dim=4,
    filter_dim=6,
    or_n_heads=2,
    len_dim=4,
    out_dim=12,
)
_TINY = sice_model.SiceConfig(
    backbone=_TINY_BERT,
    lora=bert.LoraConfig(),
    canon=_TINY_CANON,
    head_hidden=24,
)
_WINDOW_KEYS = ('input_ids', 'attention_mask', 'window_owner', 'window_valid')
_ROW_KEYS = ('canon_x', 'canon_mask', 'canon_counts', 'canon_num_clauses')
_MODEL_KEYS = _WINDOW_KEYS + _ROW_KEYS
_FROZEN = nnx.All(nnx.Param, nnx.Not(nnx.LoRAParam))


_encoder = sice_testing.bert_encoder


def _perturb(module: nnx.Module, seed: int, scale: float = 0.2) -> None:
  """Adds N(0, scale^2) noise to every weight (zero-init layers included)."""
  rng = np.random.default_rng(seed)
  for _, node in nnx.iter_graph(module):
    if isinstance(node, nnx.Param):
      value = np.asarray(node[...])
      noise = scale * rng.standard_normal(value.shape)
      node[...] = jnp.asarray(value + noise, jnp.float32)


def _batch(
    num_windows: list[int], seed: int, bucket: int = 4, tokens: int = _T
) -> dict[str, np.ndarray]:
  """Random tiny-model inputs laid out like `data.py` batches.

  Query i owns `num_windows[i]` real windows of random lengths. The windows
  are packed row by row and padded to a multiple of `bucket` with all-PAD
  windows (mask 0, owner 0, invalid). Padded Canon clauses are zero rows with
  zero masks.

  Args:
    num_windows: Real windows per query.
    seed: NumPy seed.
    bucket: The window axis is a multiple of it.
    tokens: Tokens per window (T), real tokens then PAD (id 0).

  Returns:
    The model's keyword inputs.
  """
  rng = np.random.default_rng(seed)
  b = len(num_windows)
  slots = bucket * max(1, math.ceil(sum(num_windows) / bucket))
  ids = np.zeros((slots, tokens), np.int32)
  attention = np.zeros((slots, tokens), np.int32)
  owner = np.zeros(slots, np.int32)
  valid = np.zeros(slots, np.bool_)
  slot = 0
  for i, n in enumerate(num_windows):
    for _ in range(n):
      length = int(rng.integers(2, tokens + 1))
      ids[slot, :length] = rng.integers(1, _TINY_BERT.vocab_size, length)
      attention[slot, :length] = 1
      owner[slot] = i
      valid[slot] = True
      slot += 1
  cfg = _TINY_CANON
  k = cfg.max_clauses
  num_clauses = rng.integers(1, k + 1, b).astype(np.int32)
  x = rng.uniform(0.0, 1.0, (b, k, cfg.flat_dim)).astype(np.float32)
  mask = (rng.uniform(size=(b, k, cfg.mask_dim)) < 0.8).astype(np.float32)
  mask[..., 0] = 1.0
  for i in range(b):
    x[i, num_clauses[i] :] = 0.0
    mask[i, num_clauses[i] :] = 0.0
  return {
      'input_ids': ids,
      'attention_mask': attention,
      'window_owner': owner,
      'window_valid': valid,
      'canon_x': x,
      'canon_mask': mask,
      'canon_counts': rng.integers(1, 4, (b, 4)).astype(np.float32),
      'canon_num_clauses': num_clauses,
  }


def _select_rows(
    batch: dict[str, np.ndarray], rows: list[int]
) -> dict[str, np.ndarray]:
  """A batch of only `rows` (in that order) and their valid windows."""
  keep = [
      w
      for r in rows
      for w in np.flatnonzero(batch['window_valid'])
      if batch['window_owner'][w] == r
  ]
  out = {k: batch[k][keep] for k in ('input_ids', 'attention_mask')}
  out['window_owner'] = np.array(
      [rows.index(int(batch['window_owner'][w])) for w in keep], np.int32
  )
  out['window_valid'] = np.ones(len(keep), np.bool_)
  out.update({k: batch[k][rows] for k in _ROW_KEYS})
  return out


def _concat(
    first: dict[str, np.ndarray], second: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
  """The rows of `first` then those of `second`, windows likewise."""
  out = {k: np.concatenate([first[k], second[k]], 0) for k in _MODEL_KEYS}
  out['window_owner'] = np.concatenate([
      first['window_owner'],
      second['window_owner'] + first['canon_num_clauses'].shape[0],
  ]).astype(np.int32)
  return out


@functools.partial(nnx.jit, static_argnames=('deterministic',))
def _jit_apply(model, batch, deterministic):
  return model(**batch, deterministic=deterministic)


@nnx.jit
def _jit_grads(model, batch, weights, labels):
  """Gradients of sum(weights * (pred - labels)^2) w.r.t. the trainable set."""

  def loss(m):
    pred = m(**batch, deterministic=True)
    return jnp.sum(weights * (pred - labels) ** 2)

  return nnx.grad(loss, argnums=nnx.DiffState(0, nnx.LoRAParam))(model)


def _pad(
    batch: dict[str, np.ndarray], num_rows: int, num_slots: int
) -> dict[str, np.ndarray]:
  """Pads like data.py: rows copying row 0 (no window), all-PAD windows."""
  out = dict(batch)
  extra_rows = num_rows - batch['canon_num_clauses'].shape[0]
  for key in _ROW_KEYS:
    out[key] = np.concatenate([batch[key]] + [batch[key][:1]] * extra_rows)
  extra = num_slots - batch['input_ids'].shape[0]
  for key in _WINDOW_KEYS:
    pad = np.zeros((extra,) + batch[key].shape[1:], batch[key].dtype)
    out[key] = np.concatenate([batch[key], pad])
  return out


def _dropout_calls(
    module: nnx.Module,
    forward: Callable[[nnx.Module, bool], Any],
    deterministic: bool,
) -> dict[str, list[tuple[Any, ...]]]:
  """The `nnx.Dropout` calls of `forward(module, deterministic)`, by path.

  The pass is traced once with `jax.eval_shape`: every Python call happens as
  in a real pass, but nothing is compiled (an eager train-mode pass compiles
  a PRNG kernel per input shape).

  Returns:
    `{path: [(input shape, rate, broadcast_dims, deterministic), ...]}`.
  """
  graphdef, state = nnx.split(module)
  paths, calls = {}, collections.defaultdict(list)
  original = nnx.Dropout.__call__

  def record(self, inputs, **kwargs):
    calls[paths[id(self)]].append((
        tuple(inputs.shape),
        self.rate,
        tuple(self.broadcast_dims),
        kwargs['deterministic'],
    ))
    return original(self, inputs, **kwargs)

  def run(state):
    copy = nnx.merge(graphdef, state)
    for path, node in nnx.iter_graph(copy):
      if isinstance(node, nnx.Dropout):
        paths[id(node)] = '.'.join(map(str, path))
    return forward(copy, deterministic)

  with mock.patch.object(nnx.Dropout, '__call__', record):
    jax.eval_shape(run, state)
  return dict(calls)


def _dropout_shapes(
    module: nnx.Module,
    forward: Callable[[nnx.Module, bool], Any],
    deterministic: bool,
) -> collections.Counter[tuple[Any, ...]]:
  """The `nnx.Dropout` calls of `forward(module, deterministic)`, by shape.

  Traced once with `jax.eval_shape`, as `_dropout_calls` does, but without
  paths: the modules that `nnx.scan` and `nnx.remat` call are copies, which
  no path of `module` names.

  Returns:
    `{(input shape, rate, deterministic): calls}`.
  """
  graphdef, state = nnx.split(module)
  calls = collections.Counter()
  original = nnx.Dropout.__call__

  def record(self, inputs, **kwargs):
    calls[(tuple(inputs.shape), self.rate, kwargs['deterministic'])] += 1
    return original(self, inputs, **kwargs)

  def run(state):
    return forward(nnx.merge(graphdef, state), deterministic)

  with mock.patch.object(nnx.Dropout, '__call__', record):
    jax.eval_shape(run, state)
  return calls


class _TokenwiseBackbone(nnx.Module):
  """A stand-in backbone whose every position sees only its own token.

  The state of a token is its row of a frozen N(0, 1) table, `table[id]`, so
  position 0 knows only the window's first token, as in a causal decoder.
  With `fill`, padded positions hold `fill * (-1) ** d` at dimension d
  instead: junk a real backbone may leave there.
  """

  def __init__(
      self,
      vocab_size: int,
      dim: int,
      *,
      seed: int = 0,
      fill: float | None = None,
  ):
    table = np.random.default_rng(seed).standard_normal((vocab_size, dim))
    self.table = nnx.Param(jnp.asarray(table, jnp.float32))
    self.fill = fill

  def __call__(
      self,
      input_ids: jax.Array,
      attention_mask: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    del deterministic  # No dropout.
    states = self.table[...][jnp.asarray(input_ids)]
    if self.fill is None:
      return states
    junk = self.fill * (-1.0) ** jnp.arange(states.shape[-1])
    return jnp.where(jnp.asarray(attention_mask)[..., None] > 0, states, junk)


def _decoder_model(
    fill: float | None = None, **overrides: Any
) -> sice_model.SiceModel:
  """`_TINY` pooled as a causal decoder, on a `_TokenwiseBackbone`.

  It fuses every token in chunks of 5 (`overrides` replace these and any
  other `SiceConfig` field). Its fusion and head are moved off their
  initial values, so that every block acts; the same arguments give the
  same weights and random streams.
  """
  config = dataclasses.replace(
      _TINY, **{'mean_pool': True, 'fusion_chunk': 5, **overrides}
  )
  model = sice_model.SiceModel(
      config,
      rngs=nnx.Rngs(params=0, dropout=1),
      encoder=_TokenwiseBackbone(
          _TINY_BERT.vocab_size, _D, seed=7, fill=fill
      ),
  )
  _perturb(model.fusion, 2)
  _perturb(model.head, 3, scale=0.1)
  return model


def _decoder_batch() -> dict[str, np.ndarray]:
  """`_batch([2, 1, 4], seed=0)` whose first token holds the pad id, 0.

  8 window slots of 10 tokens, slot 7 a padding window. The first window's
  first token is real but carries the pad id, as EOS does in Pythia's
  windows (EOS = pad = 0).
  """
  batch = _batch([2, 1, 4], seed=0)
  batch['input_ids'][0, 0] = 0
  return batch


@nnx.jit
def _jit_train_grads(model, batch):
  """Training-mode gradients of sum(pred^2) w.r.t. the trainable set."""

  def loss(m):
    return jnp.sum(m(**batch, deterministic=False) ** 2)

  return nnx.grad(loss, argnums=nnx.DiffState(0, nnx.LoRAParam))(model)


def _one_piece_plan_embedding(
    model: sice_model.SiceModel, batch: dict[str, np.ndarray]
) -> jax.Array:
  """A `mean_pool` model's pooled plan embedding, fused in one piece.

  The reference for `fused_token_sums`' chunks, in evaluation: one fusion
  call on every token (padding zeroed), each window read by `token_mean`.
  """
  mask, owner = batch['attention_mask'], batch['window_owner']
  h = model.encoder(batch['input_ids'], mask, deterministic=True)
  stat = model.canon(*(batch[k] for k in _ROW_KEYS), deterministic=True)
  fused = model.fusion(
      jnp.where(mask[..., None] > 0, h, 0.0), stat, owner, deterministic=True
  )
  return sice_model.pool_windows(
      sice_model.token_mean(fused, mask),
      owner,
      batch['window_valid'],
      stat.shape[0],
  )


# ----------------------------------------------------------------------------
# Float64 NumPy transcriptions of the reference (eval mode), written from the
# PyTorch sources with their parameter names and per-head layout:
# sice_lib.py:1292-1302, 1367-1474, 1633-1638, 1706-1725 and
# evaluation/trainer.py:43-94.
# ----------------------------------------------------------------------------


def _np_state(module: nnx.Module) -> dict[str, np.ndarray]:
  return {
      k: np.asarray(v, np.float64)
      for k, v in sice_model.to_torch_state_dict(module).items()
  }


def _np_linear(sd: dict[str, np.ndarray], name: str, x: np.ndarray):
  return x @ sd[name + '.weight'].T + sd[name + '.bias']


def _np_layer_norm(sd: dict[str, np.ndarray], name: str, x: np.ndarray):
  mu = x.mean(-1, keepdims=True)
  var = ((x - mu) ** 2).mean(-1, keepdims=True)
  y = (x - mu) / np.sqrt(var + 1e-5)
  return y * sd[name + '.weight'] + sd[name + '.bias']


def _np_gelu(x: np.ndarray) -> np.ndarray:
  return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _np_block(
    sd: dict[str, np.ndarray],
    prefix: str,
    x: np.ndarray,
    context: np.ndarray,
    num_heads: int,
) -> np.ndarray:
  """PlanCrossAttentionBlock.forward on x [N, D] with context [N, C, D]."""
  xn = _np_layer_norm(sd, prefix + '.norm1', x)
  heads = []
  for h in range(num_heads):
    hp = f'{prefix}.cross_attn.heads.{h}'
    q = _np_linear(sd, hp + '.Query', xn)
    k = _np_linear(sd, hp + '.Key', context)
    v = _np_linear(sd, hp + '.Value', context)
    s = np.einsum('nd,ncd->nc', q, k) / math.sqrt(k.shape[-1])
    a = np.exp(s - s.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    heads.append(np.einsum('nc,ncd->nd', a, v))
  attn = _np_linear(
      sd, prefix + '.cross_attn.projection', np.concatenate(heads, -1)
  )
  x = x + attn
  hidden = _np_gelu(
      _np_linear(
          sd,
          prefix + '.feed_forward.0',
          _np_layer_norm(sd, prefix + '.norm2', x),
      )
  )
  return x + _np_linear(sd, prefix + '.feed_forward.2', hidden)


def _np_fusion(
    sd: dict[str, np.ndarray],
    h0: np.ndarray,
    stat: np.ndarray,
    owner: np.ndarray,
    num_layers: int,
    num_heads: int,
) -> np.ndarray:
  """stat_proj + blocks on windows h0 [N, D]; each gets its owner's token."""
  context = _np_linear(sd, 'stat_proj', np.asarray(stat, np.float64))
  ctx_w = context[np.asarray(owner)][:, None, :]  # stat_ctx[win_owner]
  x = np.asarray(h0, np.float64)
  for i in range(num_layers):
    x = _np_block(sd, f'cross_attn_blocks.{i}', x, ctx_w, num_heads)
  return x


def _np_pool(
    x: np.ndarray, owner: np.ndarray, valid: np.ndarray, num_rows: int
) -> np.ndarray:
  """_segment_mean(F.normalize(rows), win_owner, B) over the valid windows."""
  sums = np.zeros((num_rows, x.shape[-1]))
  counts = np.zeros(num_rows)
  for w in range(x.shape[0]):
    if valid[w]:
      row = np.asarray(x[w], np.float64)
      sums[owner[w]] += row / max(np.linalg.norm(row), 1e-12)
      counts[owner[w]] += 1
  return sums / np.maximum(counts, 1.0)[:, None]


def _np_head(sd: dict[str, np.ndarray], z: np.ndarray) -> np.ndarray:
  relu = lambda t: np.maximum(t, 0.0)
  hid = relu(_np_linear(sd, 'out_mlp1', np.asarray(z, np.float64)))
  mid = relu(_np_linear(sd, 'mid_mlp1', hid))
  mid = relu(_np_linear(sd, 'mid_mlp2', mid))
  logit = _np_linear(sd, 'out_mlp2', hid + mid)
  return (1.0 / (1.0 + np.exp(-logit)))[:, 0]


def _rel_l2(got: np.ndarray, want: np.ndarray) -> float:
  got = np.asarray(got, np.float64)
  return float(np.linalg.norm(got - want) / np.linalg.norm(want))


# ----------------------------------------------------------------------------
# Tests.
# ----------------------------------------------------------------------------


class ParamCountTest(parameterized.TestCase):

  @parameterized.parameters(256, 384, 768)
  def test_fusion_and_head(self, d):
    fusion = nnx.eval_shape(
        lambda: sice_model.StatisticsFusion(d, rngs=nnx.Rngs(0))
    )
    head = nnx.eval_shape(
        lambda: sice_model.PredictionHead(d + 512, rngs=nnx.Rngs(0))
    )
    self.assertEqual(nn_utils.count_params(fusion), _FUSION_PARAMS[d])
    self.assertEqual(
        nn_utils.count_params(fusion, nn_utils.TrainableParam),
        _FUSION_PARAMS[d],
    )
    self.assertEqual(nn_utils.count_params(fusion.stat_proj), 513 * d)
    for block in fusion.blocks:
      self.assertEqual(nn_utils.count_params(block), 12 * d * d + 13 * d)
      dead = sum(
          nn_utils.count_params(m)
          for m in (block.query, block.key, block.norm1)
      )
      self.assertEqual(dead, 2 * d * d + 4 * d)  # kept for state parity
    self.assertEqual(nn_utils.count_params(head), _HEAD_PARAMS[d])
    self.assertEqual(
        nn_utils.count_params(head, nn_utils.TrainableParam), _HEAD_PARAMS[d]
    )

  @parameterized.named_parameters((name, name) for name in _PAPER)
  def test_paper_models(self, name):
    arch, lora, frozen, total = _PAPER[name]
    config = sice_model.SiceConfig(
        backbone=bert.BertConfig(vocab_size=30522, **arch),
        lora=bert.LoraConfig(),
        canon=canon.CanonConfig.from_dims(_TPCH_DIMS),
    )
    model = nnx.eval_shape(
        lambda: sice_model.SiceModel(config, rngs=nnx.Rngs(0))
    )
    d = arch['hidden_size']
    self.assertEqual(nn_utils.count_params(model, nnx.LoRAParam), total)
    self.assertEqual(
        nn_utils.count_params(model, nn_utils.TrainableParam),
        _CANON_PARAMS + _FUSION_PARAMS[d] + _HEAD_PARAMS[d],
    )
    self.assertEqual(nn_utils.count_params(model, _FROZEN), frozen)
    self.assertEqual(nn_utils.count_params(model.encoder, nnx.LoRAParam), lora)
    self.assertEqual(config.head_in_dim, d + 512)


class InitTest(absltest.TestCase):

  def test_fusion_init(self):
    d = 256
    fusion = sice_model.StatisticsFusion(d, rngs=nnx.Rngs(0))
    self.assertEqual(fusion.stat_proj.kernel.shape, (512, d))
    linears = [(fusion.stat_proj, 512)]
    for block in fusion.blocks:
      # Zero-initialised residual injections (weights and biases).
      for layer in (block.projection, block.ffn_out):
        np.testing.assert_array_equal(layer.kernel[...], 0.0)
        np.testing.assert_array_equal(layer.bias[...], 0.0)
      for norm in (block.norm1, block.norm2):
        np.testing.assert_array_equal(norm.scale[...], 1.0)
        np.testing.assert_array_equal(norm.bias[...], 0.0)
        self.assertEqual(norm.epsilon, 1e-5)
      linears += [
          (block.query, d),
          (block.key, d),
          (block.value, d),
          (block.ffn_in, d),
      ]
      self.assertEqual(block.ffn_in.kernel.shape, (d, 4 * d))
      self.assertEqual(block.ffn_out.kernel.shape, (4 * d, d))
      self.assertEqual(block.num_heads, 8)
      self.assertEqual(block.head_dim, d // 8)
    for layer, fan_in in linears:
      bound = 1.0 / math.sqrt(fan_in)
      kernel = np.asarray(layer.kernel[...])
      bias = np.asarray(layer.bias[...])
      self.assertLessEqual(np.abs(kernel).max(), bound)
      self.assertLessEqual(np.abs(bias).max(), bound)
      # U(-b, b) has std b / sqrt(3).
      self.assertAlmostEqual(kernel.std() * math.sqrt(3) / bound, 1.0, 1)

  def test_head_init(self):
    head = sice_model.PredictionHead(16 + 512, hidden=256, rngs=nnx.Rngs(0))
    for name, fan_in, fan_out in (
        ('out_mlp1', 528, 256),
        ('mid_mlp1', 256, 256),
        ('mid_mlp2', 256, 256),
        ('out_mlp2', 256, 1),
    ):
      layer = getattr(head, name)
      self.assertEqual(layer.kernel.shape, (fan_in, fan_out))
      bound = 1.0 / math.sqrt(fan_in)
      self.assertLessEqual(np.abs(np.asarray(layer.kernel[...])).max(), bound)
      self.assertLessEqual(np.abs(np.asarray(layer.bias[...])).max(), bound)
      self.assertGreater(
          np.abs(np.asarray(layer.kernel[...])).max(), 0.9 * bound
      )


class PlanCrossAttentionBlockTest(parameterized.TestCase):

  def _block(self, seed=0, dropout=0.1, perturb=True):
    block = sice_model.PlanCrossAttentionBlock(
        _D, dropout=dropout, rngs=nnx.Rngs(params=seed, dropout=seed + 1)
    )
    if perturb:
      _perturb(block, seed + 2)
    return block

  @parameterized.parameters(True, False)
  def test_identity_at_init(self, deterministic):
    block = self._block(perturb=False)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(5, 3, _D)), jnp.float32)
    ctx = jnp.asarray(rng.normal(size=(5, 3, 1, _D)), jnp.float32)
    out = block(x, ctx, deterministic=deterministic)
    np.testing.assert_array_equal(out, x)

  @parameterized.parameters(1, 3)
  def test_matches_numpy_reference(self, num_context):
    block = self._block()
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6, _D)).astype(np.float32)
    ctx = rng.normal(size=(6, num_context, _D)).astype(np.float32)
    got = block(jnp.asarray(x), jnp.asarray(ctx), deterministic=True)
    sd = {
        f'b.{k}': v
        for k, v in _np_state_of_block(block).items()  # per-head layout
    }
    want = _np_block(sd, 'b', x.astype(np.float64), ctx, 8)
    self.assertLess(_rel_l2(got, want), 1e-6)
    self.assertGreater(_rel_l2(x, want), 0.1)  # the block is not trivial

  def test_tokenwise_so_position_zero_suffices(self):
    block = self._block()
    rng = np.random.default_rng(2)
    tokens = jnp.asarray(rng.normal(size=(4, 7, _D)), jnp.float32)
    ctx = jnp.asarray(rng.normal(size=(4, 1, _D)), jnp.float32)
    every = block(tokens, ctx[:, None], deterministic=True)  # [4, 7, D]
    for t in range(7):
      alone = block(tokens[:, t], ctx, deterministic=True)
      np.testing.assert_allclose(every[:, t], alone, rtol=1e-6, atol=1e-6)
    # Other tokens do not influence position 0.
    shuffled = tokens.at[:, 1:].set(tokens[:, 1:][:, ::-1] * 3.0)
    np.testing.assert_allclose(
        block(shuffled, ctx[:, None], deterministic=True)[:, 0],
        every[:, 0],
        rtol=1e-6,
        atol=1e-6,
    )

  def test_context_broadcasts_over_leading_dims(self):
    block = self._block()
    rng = np.random.default_rng(3)
    x = jnp.asarray(rng.normal(size=(2, 5, _D)), jnp.float32)
    ctx = jnp.asarray(rng.normal(size=(2, 1, 1, _D)), jnp.float32)
    tiled = jnp.broadcast_to(ctx, (2, 5, 1, _D))
    np.testing.assert_allclose(
        block(x, ctx, deterministic=True),
        block(x, tiled, deterministic=True),
        rtol=1e-6,
        atol=1e-6,
    )

  @parameterized.parameters(True, False)
  def test_query_key_norm1_get_zero_gradient(self, deterministic):
    block = self._block()
    rng = np.random.default_rng(4)
    x = jnp.asarray(rng.normal(size=(6, _D)), jnp.float32)
    ctx = jnp.asarray(rng.normal(size=(6, 1, _D)), jnp.float32)
    r = jnp.asarray(rng.normal(size=(6, _D)), jnp.float32)

    def loss(b):
      return jnp.sum(b(x, ctx, deterministic=deterministic) * r)

    grads = nnx.grad(loss)(block)
    for dead in (grads['query'], grads['key'], grads['norm1']):
      for g in jax.tree.leaves(dead):
        np.testing.assert_array_equal(g, 0.0)
    for live in ('value', 'projection', 'norm2', 'ffn_in', 'ffn_out'):
      self.assertGreater(
          max(float(jnp.abs(g).max()) for g in jax.tree.leaves(grads[live])),
          0.0,
          msg=live,
      )

  def test_attention_weight_dropout_is_per_head(self):
    # Only the attention-weight dropout is active, the projection is the
    # identity and the FFN adds 0, so out - x = concat_h(r_h v_h) with
    # r_h in {0, 1 / (1 - p)}, drawn per (row, head).
    p = 0.5
    block = self._block(dropout=p, perturb=False)
    block.attention_output_dropout.rate = 0.0
    block.ffn_dropout.rate = 0.0
    block.projection.kernel[...] = jnp.eye(_D)
    _perturb(block.value, 5)
    rng = np.random.default_rng(5)
    x = jnp.asarray(rng.normal(size=(64, _D)), jnp.float32)
    ctx = jnp.asarray(rng.normal(size=(64, 1, _D)), jnp.float32)
    delta = np.asarray(block(x, ctx, deterministic=False) - x)
    v = np.asarray(block.value(ctx[:, 0]))
    delta = delta.reshape(64, 8, _D // 8)
    v = v.reshape(64, 8, _D // 8)
    dropped = np.all(delta == 0.0, axis=-1)
    kept = np.all(np.isclose(delta, v / (1 - p), rtol=1e-6, atol=1e-6), -1)
    self.assertTrue(np.all(dropped | kept))
    self.assertBetween(dropped.mean(), 0.35, 0.65)
    # Independent heads: a row's 8 heads agree with probability 2 / 2^8, a
    # mask shared by the heads always.
    self.assertLess(np.mean(np.all(dropped == dropped[:, :1], axis=1)), 0.1)

  def test_dropout_only_in_training(self):
    block = self._block()
    rng = np.random.default_rng(6)
    x = jnp.asarray(rng.normal(size=(8, _D)), jnp.float32)
    ctx = jnp.asarray(rng.normal(size=(8, 1, _D)), jnp.float32)
    eval1 = block(x, ctx, deterministic=True)
    np.testing.assert_array_equal(eval1, block(x, ctx, deterministic=True))
    train1 = block(x, ctx, deterministic=False)
    train2 = block(x, ctx, deterministic=False)
    self.assertFalse(np.allclose(train1, eval1))
    self.assertFalse(np.allclose(train1, train2))
    no_dropout = self._block(dropout=0.0)
    np.testing.assert_array_equal(
        no_dropout(x, ctx, deterministic=False),
        no_dropout(x, ctx, deterministic=True),
    )


def _np_state_of_block(
    block: sice_model.PlanCrossAttentionBlock,
) -> dict[str, np.ndarray]:
  """A block's weights under reference names (via a one-block fusion)."""
  fusion = sice_model.StatisticsFusion(
      block.dim, 4, num_layers=1, rngs=nnx.Rngs(0)
  )
  nnx.update(fusion.blocks[0], nnx.state(block, nnx.Param))
  prefix = 'cross_attn_blocks.0.'
  return {
      k[len(prefix) :]: v
      for k, v in _np_state(fusion).items()
      if k.startswith(prefix)
  }


class StatisticsFusionTest(parameterized.TestCase):

  def _fusion(self, seed=0, perturb=True):
    fusion = sice_model.StatisticsFusion(
        _D, 12, rngs=nnx.Rngs(params=seed, dropout=seed + 1)
    )
    if perturb:
      _perturb(fusion, seed + 2)
    return fusion

  @parameterized.parameters(True, False)
  def test_identity_at_init(self, deterministic):
    fusion = self._fusion(perturb=False)
    rng = np.random.default_rng(0)
    h0 = jnp.asarray(rng.normal(size=(7, _D)), jnp.float32)
    stat = jnp.asarray(rng.normal(size=(3, 12)), jnp.float32)
    owner = jnp.asarray([0, 0, 1, 2, 2, 2, 0], jnp.int32)
    np.testing.assert_array_equal(
        fusion(h0, stat, owner, deterministic=deterministic), h0
    )

  def test_matches_numpy_reference(self):
    fusion = self._fusion()
    rng = np.random.default_rng(1)
    h0 = rng.normal(size=(7, _D)).astype(np.float32)
    stat = rng.normal(size=(3, 12)).astype(np.float32)
    owner = np.array([2, 0, 0, 1, 2, 2, 0], np.int32)  # any order
    got = fusion(jnp.asarray(h0), jnp.asarray(stat), owner, deterministic=True)
    want = _np_fusion(_np_state(fusion), h0, stat, owner, 2, 8)
    self.assertLess(_rel_l2(got, want), 1e-6)
    self.assertGreater(_rel_l2(h0, want), 0.1)

  def test_each_window_uses_its_owners_statistics(self):
    fusion = self._fusion()
    rng = np.random.default_rng(3)
    h0 = jnp.asarray(rng.normal(size=(5, _D)), jnp.float32)
    stat = jnp.asarray(rng.normal(size=(4, 12)), jnp.float32)
    owner = np.array([3, 1, 1, 0, 3], np.int32)
    packed = fusion(h0, stat, owner, deterministic=True)
    for w, b in enumerate(owner):
      alone = fusion(
          h0[w : w + 1],
          stat[b : b + 1],
          jnp.zeros((1,), jnp.int32),
          deterministic=True,
      )
      # Values are O(1): fp32 noise of the [5, D] vs [1, D] matmuls.
      np.testing.assert_allclose(packed[w], alone[0], rtol=1e-6, atol=1e-5)

  def test_position_zero_equals_full_tokens(self):
    fusion = self._fusion()
    rng = np.random.default_rng(2)
    tokens = jnp.asarray(rng.normal(size=(5, 6, _D)), jnp.float32)
    stat = jnp.asarray(rng.normal(size=(3, 12)), jnp.float32)
    owner = jnp.asarray([0, 1, 1, 2, 0], jnp.int32)
    every = fusion(tokens, stat, owner, deterministic=True)  # [N, T, D]
    first = fusion(tokens[:, 0], stat, owner, deterministic=True)  # [N, D]
    np.testing.assert_allclose(every[:, 0], first, rtol=1e-6, atol=1e-6)


class PoolWindowsTest(absltest.TestCase):

  def test_segment_mean_equals_per_row_mean(self):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(9, 7)).astype(np.float32)
    # Unsorted owners, invalid windows anywhere; row 4 has no valid window.
    owner = np.array([0, 0, 1, 2, 2, 2, 1, 3, 0], np.int32)
    valid = np.array([1, 1, 1, 1, 0, 1, 0, 1, 1], np.bool_)
    got = np.asarray(sice_model.pool_windows(x, owner, valid, 5))
    self.assertEqual(got.shape, (5, 7))
    for b in range(5):
      windows = x[(owner == b) & valid].astype(np.float64)
      if not windows.size:
        np.testing.assert_array_equal(got[b], 0.0)
        continue
      unit = windows / np.linalg.norm(windows, axis=-1, keepdims=True)
      np.testing.assert_allclose(
          got[b], unit.mean(0), rtol=1e-6, atol=1e-7, err_msg=str(b)
      )
    np.testing.assert_allclose(
        got, _np_pool(x, owner, valid, 5), rtol=1e-6, atol=1e-7
    )
    # The mean of unit vectors is not renormalised; one window gives a unit
    # vector.
    norms = np.linalg.norm(got, axis=-1)
    self.assertAlmostEqual(norms[3], 1.0, places=6)
    self.assertLess(norms[0], 1.0)
    # 0/1 integer validity works too.
    np.testing.assert_array_equal(
        sice_model.pool_windows(x, owner, valid.astype(np.int32), 5), got
    )

  def test_window_order_does_not_matter(self):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(12, 5)).astype(np.float32)
    owner = rng.integers(0, 4, 12).astype(np.int32)
    valid = rng.uniform(size=12) < 0.7
    perm = rng.permutation(12)
    np.testing.assert_allclose(
        sice_model.pool_windows(x[perm], owner[perm], valid[perm], 4),
        sice_model.pool_windows(x, owner, valid, 4),
        rtol=1e-6,
        atol=1e-7,
    )

  def test_padding_windows_are_ignored(self):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6, 6)).astype(np.float32)
    owner = np.array([0, 0, 1, 0, 0, 1], np.int32)
    valid = np.array([1, 1, 1, 0, 0, 0], np.bool_)
    junk = x.copy()
    junk[3] = np.nan
    junk[4] = np.inf
    junk[5] = 1e30
    clean = sice_model.pool_windows(x, owner, valid, 2)
    np.testing.assert_array_equal(
        sice_model.pool_windows(junk, owner, valid, 2), clean
    )
    np.testing.assert_allclose(
        clean,
        sice_model.pool_windows(x[:3], owner[:3], valid[:3], 2),
        rtol=1e-6,
        atol=1e-7,
    )
    r = jnp.asarray(rng.normal(size=(2, 6)), jnp.float32)
    grad = jax.grad(
        lambda t: jnp.sum(sice_model.pool_windows(t, owner, valid, 2) * r)
    )(jnp.asarray(junk))
    self.assertTrue(np.all(np.isfinite(grad)))
    np.testing.assert_array_equal(np.asarray(grad)[~valid], 0.0)

  def test_zero_vector_and_empty_row(self):
    x = np.zeros((3, 4), np.float32)
    owner = np.array([0, 1, 0], np.int32)
    valid = np.array([1, 0, 0], np.bool_)
    np.testing.assert_array_equal(
        sice_model.pool_windows(x, owner, valid, 2), 0.0
    )
    # F.normalize clamps the norm at 1e-12: a finite gradient, as in torch.
    r = jnp.asarray([0.3, -0.7, 0.2, 0.1], jnp.float32)
    grad = jax.grad(
        lambda t: jnp.sum(sice_model.pool_windows(t, owner, valid, 2)[0] * r)
    )(jnp.asarray(x))
    np.testing.assert_allclose(grad[0], r / 1e-12, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(grad)[~valid], 0.0)


class PredictionHeadTest(absltest.TestCase):

  def test_matches_numpy_reference(self):
    head = sice_model.PredictionHead(12, hidden=24, rngs=nnx.Rngs(0))
    _perturb(head, 1, scale=0.1)
    z = np.random.default_rng(0).normal(size=(9, 12)).astype(np.float32)
    got = head(jnp.asarray(z))
    self.assertEqual(got.shape, (9,))
    want = _np_head(_np_state(head), z)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)
    self.assertTrue(np.all((np.asarray(got) > 0) & (np.asarray(got) < 1)))
    self.assertGreater(np.std(np.asarray(got)), 1e-3)


class TorchStateDictTest(absltest.TestCase):

  def test_reference_names_and_shapes(self):
    d = 256
    fusion_sd = sice_model.to_torch_state_dict(
        sice_model.StatisticsFusion(d, rngs=nnx.Rngs(0))
    )
    # stat_proj + 2 x (norm1 2 + 8 heads x 3 x 2 + projection 2 + norm2 2 +
    # feed_forward 4), as the reference PRICEEmbedder's fusion keys.
    self.assertLen(fusion_sd, 2 + 2 * 58)
    self.assertEqual(sum(v.size for v in fusion_sd.values()), _FUSION_PARAMS[d])
    expected = {
        'stat_proj.weight': (256, 512),
        'stat_proj.bias': (256,),
        'cross_attn_blocks.0.norm1.weight': (256,),
        'cross_attn_blocks.0.cross_attn.heads.0.Query.weight': (32, 256),
        'cross_attn_blocks.1.cross_attn.heads.7.Key.bias': (32,),
        'cross_attn_blocks.1.cross_attn.heads.3.Value.weight': (32, 256),
        'cross_attn_blocks.0.cross_attn.projection.weight': (256, 256),
        'cross_attn_blocks.1.norm2.bias': (256,),
        'cross_attn_blocks.0.feed_forward.0.weight': (1024, 256),
        'cross_attn_blocks.1.feed_forward.2.weight': (256, 1024),
        'cross_attn_blocks.1.feed_forward.2.bias': (256,),
    }
    for name, shape in expected.items():
      self.assertEqual(fusion_sd[name].shape, shape, msg=name)
    head_sd = sice_model.to_torch_state_dict(
        sice_model.PredictionHead(12, hidden=24, rngs=nnx.Rngs(0))
    )
    self.assertEqual(head_sd['out_mlp1.weight'].shape, (24, 12))
    self.assertEqual(head_sd['out_mlp2.weight'].shape, (1, 24))
    self.assertEqual(
        set(head_sd),
        {
            f'{layer}.{p}'
            for layer in ('out_mlp1', 'mid_mlp1', 'mid_mlp2', 'out_mlp2')
            for p in ('weight', 'bias')
        },
    )

  def test_round_trip_and_head_columns(self):
    fusion = sice_model.StatisticsFusion(_D, 12, rngs=nnx.Rngs(0))
    _perturb(fusion, 1)
    sd = sice_model.to_torch_state_dict(fusion)
    # Head h of the reference owns columns [2h, 2h + 2) of the fused kernel.
    np.testing.assert_array_equal(
        sd['cross_attn_blocks.1.cross_attn.heads.5.Value.weight'],
        np.asarray(fusion.blocks[1].value.kernel[...])[:, 10:12].T,
    )
    other = sice_model.StatisticsFusion(_D, 12, rngs=nnx.Rngs(7))
    unused = sice_model.load_torch_state_dict(
        other,
        {'price.' + k: v for k, v in sd.items()} | {'x': 1},
        prefix='price.',
    )
    self.assertEqual(unused, [])
    back = sice_model.to_torch_state_dict(other)
    for k in sd:
      np.testing.assert_array_equal(back[k], sd[k])
    head = sice_model.PredictionHead(12, hidden=24, rngs=nnx.Rngs(0))
    head_sd = sice_model.to_torch_state_dict(head)
    head_sd['out_mlp2.bias'] = np.array([0.25], np.float32)
    other_head = sice_model.PredictionHead(12, hidden=24, rngs=nnx.Rngs(3))
    self.assertEqual(
        sice_model.load_torch_state_dict(other_head, head_sd | {'extra': 0}),
        ['extra'],
    )
    np.testing.assert_array_equal(other_head.out_mlp2.bias[...], [0.25])

  def test_load_errors_leave_module_unchanged(self):
    fusion = sice_model.StatisticsFusion(_D, 12, rngs=nnx.Rngs(0))
    before = sice_model.to_torch_state_dict(fusion)
    sd = {k: v + 1.0 for k, v in before.items()}
    missing = dict(sd)
    del missing['cross_attn_blocks.0.cross_attn.heads.2.Key.bias']
    with self.assertRaises(KeyError):
      sice_model.load_torch_state_dict(fusion, missing)
    wrong = dict(sd)
    wrong['stat_proj.weight'] = wrong['stat_proj.weight'].T
    with self.assertRaises(ValueError):
      sice_model.load_torch_state_dict(fusion, wrong)
    after = sice_model.to_torch_state_dict(fusion)
    for k in before:
      np.testing.assert_array_equal(after[k], before[k])
    with self.assertRaises(TypeError):
      sice_model.to_torch_state_dict(fusion.blocks[0])

  def test_model_state_dicts(self):
    model = sice_model.SiceModel(_TINY, rngs=nnx.Rngs(0))
    donor = sice_model.SiceModel(_TINY, rngs=nnx.Rngs(1))
    _perturb(donor.fusion, 2)
    sds = sice_model.to_torch_state_dicts(donor)
    self.assertEqual(
        set(sds['price']),
        set(canon.to_torch_state_dict(donor.canon))
        | set(sice_model.to_torch_state_dict(donor.fusion)),
    )
    for broken, error in (
        ({'price': sds['price'] | {'stat_proj.extra': 0}}, ValueError),
        ({'mlp': sds['mlp'] | {'extra': 0}}, ValueError),
        (
            {
                'price': {
                    k: v for k, v in sds['price'].items() if k != 'linear.bias'
                }
            },
            KeyError,
        ),
        ({'price': sds['price'], 'mlp': {}}, KeyError),
    ):
      with self.assertRaises(error):
        sice_model.load_torch_state_dicts(model, **broken)
    sice_model.load_torch_state_dicts(model, price=sds['price'], mlp=sds['mlp'])
    now = sice_model.to_torch_state_dicts(model)
    for part in ('price', 'mlp'):
      for k in sds[part]:
        np.testing.assert_array_equal(now[part][k], sds[part][k])


class SiceConfigTest(absltest.TestCase):

  def test_properties_and_defaults(self):
    self.assertEqual(_TINY.hidden_size, _D)
    self.assertEqual(_TINY.stat_dim, 12)
    self.assertEqual(_TINY.head_in_dim, _D + 12)
    paper = sice_model.SiceConfig(
        backbone=_TINY_BERT, lora=bert.LoraConfig(), canon=_TINY_CANON
    )
    self.assertEqual(
        (paper.fusion_layers, paper.fusion_heads, paper.fusion_dropout),
        (2, 8, 0.1),
    )
    self.assertEqual(paper.head_hidden, 2048)
    # Encoders: position 0 fused and read.
    self.assertEqual((paper.mean_pool, paper.fusion_chunk), (False, 512))

  def test_fusion_chunk_must_be_positive(self):
    for chunk in (0, -512):
      with self.assertRaisesRegex(ValueError, 'must be at least 1'):
        dataclasses.replace(_TINY, fusion_chunk=chunk)
    self.assertEqual(dataclasses.replace(_TINY, fusion_chunk=1).fusion_chunk, 1)


class SiceModelTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.model = sice_model.SiceModel(_TINY, rngs=nnx.Rngs(params=0, dropout=1))
    _perturb(cls.model.fusion, 2)  # leave the identity init
    _perturb(cls.model.head, 3, scale=0.1)
    _perturb(cls.model.encoder, 4, scale=0.05)  # LoRA B != 0 too
    # 7 real windows in 8 slots: one padding window.
    cls.batch = _batch([2, 1, 4], seed=0)

  def test_output(self):
    out = _jit_apply(self.model, self.batch, deterministic=True)
    self.assertEqual(out.shape, (3,))
    self.assertTrue(np.all((np.asarray(out) > 0) & (np.asarray(out) < 1)))

  def test_composition(self):
    m, batch = self.model, self.batch
    hidden = m.encoder(
        jnp.asarray(batch['input_ids']),
        jnp.asarray(batch['attention_mask']),
        deterministic=True,
    )
    h0 = hidden[:, 0]  # [N, D]
    stat = m.canon(
        batch['canon_x'],
        batch['canon_mask'],
        batch['canon_counts'],
        batch['canon_num_clauses'],
        deterministic=True,
    )
    owner, valid = batch['window_owner'], batch['window_valid']
    refined = m.fusion(h0, stat, owner, deterministic=True)
    z = jnp.concatenate(
        [sice_model.pool_windows(refined, owner, valid, 3), stat], -1
    )
    np.testing.assert_allclose(
        m.embed(**batch, deterministic=True), z, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        m(**batch, deterministic=True), m.head(z), rtol=1e-6, atol=1e-7
    )
    # Against the NumPy reference fusion, pooling and head on h0 and stat.
    want_e = _np_pool(
        _np_fusion(
            _np_state(m.fusion), np.asarray(h0), np.asarray(stat), owner, 2, 8
        ),
        owner,
        valid,
        3,
    )
    np.testing.assert_allclose(z[:, :_D], want_e, rtol=1e-5, atol=1e-6)
    want = _np_head(
        _np_state(m.head), np.concatenate([want_e, np.asarray(stat)], -1)
    )
    np.testing.assert_allclose(
        m(**batch, deterministic=True), want, rtol=1e-5, atol=1e-6
    )

  def test_fusion_is_identity_at_init(self):
    model = sice_model.SiceModel(_TINY, rngs=nnx.Rngs(5))
    batch = self.batch
    hidden = model.encoder(
        jnp.asarray(batch['input_ids']),
        jnp.asarray(batch['attention_mask']),
        deterministic=True,
    )
    pooled = sice_model.pool_windows(
        hidden[:, 0], batch['window_owner'], batch['window_valid'], 3
    )
    np.testing.assert_array_equal(
        model.embed(**batch, deterministic=True)[:, :_D], pooled
    )

  def test_padding_windows_do_not_change_outputs(self):
    want = _jit_apply(self.model, self.batch, deterministic=True)
    # Same layout, junk in the padding windows (tokens, attention masks and
    # owners).
    rng = np.random.default_rng(1)
    junk = dict(self.batch)
    pad = ~self.batch['window_valid']
    for key, high in (
        ('input_ids', _TINY_BERT.vocab_size),
        ('attention_mask', 2),
        ('window_owner', 3),
    ):
      junk[key] = self.batch[key].copy()
      junk[key][pad] = rng.integers(0, high, junk[key][pad].shape)
    np.testing.assert_array_equal(
        _jit_apply(self.model, junk, deterministic=True), want
    )
    # More padding windows (a larger bucket, 16 slots) and none at all.
    for bucket in (16, 1):
      other = _select_rows(self.batch, [0, 1, 2])
      extra = bucket * math.ceil(7 / bucket) - 7
      for key in _WINDOW_KEYS:
        other[key] = np.concatenate(
            [other[key], np.zeros((extra,) + other[key].shape[1:], np.int32)]
        ).astype(self.batch[key].dtype)
      self.assertLen(other['window_valid'], max(bucket, 7))
      np.testing.assert_allclose(
          _jit_apply(self.model, other, deterministic=True),
          want,
          rtol=1e-6,
          atol=1e-7,
      )

  def test_window_order_does_not_change_outputs(self):
    want = _jit_apply(self.model, self.batch, deterministic=True)
    perm = np.random.default_rng(3).permutation(8)
    shuffled = dict(self.batch)
    for key in _WINDOW_KEYS:
      shuffled[key] = self.batch[key][perm]
    np.testing.assert_allclose(
        _jit_apply(self.model, shuffled, deterministic=True),
        want,
        rtol=1e-6,
        atol=1e-7,
    )

  def test_packed_equals_per_row(self):
    # Each row alone (padded to the packed shape, so one compiled forward
    # serves every call) and a pair of rows in the other order.
    batch = _batch([3, 1, 5, 2], seed=4)
    slots = batch['input_ids'].shape[0]
    packed = np.asarray(_jit_apply(self.model, batch, deterministic=True))
    for rows in ([0], [1], [2], [3], [2, 0]):
      alone = _jit_apply(
          self.model,
          _pad(_select_rows(batch, rows), 4, slots),
          deterministic=True,
      )
      np.testing.assert_allclose(
          np.asarray(alone)[: len(rows)],
          packed[rows],
          rtol=1e-6,
          atol=1e-7,
          err_msg=str(rows),
      )

  def test_padding_rows_do_not_change_outputs(self):
    want = _jit_apply(self.model, self.batch, deterministic=True)
    # Rows with their own windows.
    extra = _batch([3, 4], seed=9)
    got = _jit_apply(self.model, _concat(self.batch, extra), deterministic=True)
    np.testing.assert_allclose(got[:3], want, rtol=1e-6, atol=1e-7)
    # data.py's padding rows: copies of the first row's Canon inputs that
    # own no window; their plan embedding pools to zero.
    copies = dict(self.batch)
    for key in _ROW_KEYS:
      copies[key] = np.concatenate(
          [self.batch[key]] + [self.batch[key][:1]] * 2
      )
    got = _jit_apply(self.model, copies, deterministic=True)
    np.testing.assert_allclose(got[:3], want, rtol=1e-6, atol=1e-7)
    self.assertTrue(np.all((np.asarray(got) > 0) & (np.asarray(got) < 1)))
    z = self.model.embed(**copies, deterministic=True)
    np.testing.assert_array_equal(z[3:, :_D], 0.0)

  def test_padding_rows_with_zero_weight_do_not_change_gradients(self):
    labels = np.asarray([0.2, 0.7, 0.4], np.float32)
    padded = dict(self.batch)
    for key in _ROW_KEYS:
      padded[key] = np.concatenate(
          [self.batch[key]] + [self.batch[key][:1]] * 2
      )

    def grads(batch, weights, labels):
      return _jit_grads(self.model, batch, weights, labels)

    want = grads(self.batch, np.full(3, 1 / 3, np.float32), labels)
    got = grads(
        padded,
        np.asarray([1 / 3] * 3 + [0, 0], np.float32),
        np.concatenate([labels, [0.9, 0.9]]).astype(np.float32),
    )
    for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want)):
      self.assertTrue(np.all(np.isfinite(g)))
      np.testing.assert_allclose(g, w, rtol=1e-5, atol=1e-8)

  def test_deterministic_and_repeatable(self):
    m, batch = self.model, self.batch
    first = _jit_apply(m, batch, deterministic=True)
    np.testing.assert_array_equal(
        _jit_apply(m, batch, deterministic=True), first
    )
    # Same seeds: the same weights and dropout streams (keys and counts).
    twin_a = sice_model.SiceModel(_TINY, rngs=nnx.Rngs(params=7, dropout=8))
    twin_b = sice_model.SiceModel(_TINY, rngs=nnx.Rngs(params=7, dropout=8))
    leaves_a, leaves_b = (
        jax.tree.leaves(
            nnx.state(t), is_leaf=lambda x: isinstance(x, nnx.Variable)
        )
        for t in (twin_a, twin_b)
    )
    self.assertEqual(len(leaves_a), len(leaves_b))
    for a, b in zip(leaves_a, leaves_b):
      a, b = a.get_value(), b.get_value()
      if jnp.issubdtype(a.dtype, jax.dtypes.prng_key):
        a, b = jax.random.key_data(a), jax.random.key_data(b)
      np.testing.assert_array_equal(a, b)

  def test_trainable_set_is_lora_canon_fusion_head(self):
    model = sice_model.SiceModel(_TINY, rngs=nnx.Rngs(0))
    seen = {'lora': 0, 'frozen': 0, 'canon': 0, 'fusion': 0, 'head': 0}
    for path, node in nnx.iter_graph(model):
      if not isinstance(node, nnx.Param):
        continue
      top, name = path[0], path[-1]
      if top == 'encoder':
        if name in ('lora_a', 'lora_b'):
          self.assertIs(type(node), nnx.LoRAParam, msg=path)
          self.assertIn(path[-2], ('query', 'value'), msg=path)
          seen['lora'] += node[...].size
        else:
          self.assertIs(type(node), nnx.Param, msg=path)
          seen['frozen'] += node[...].size
      else:
        self.assertIn(top, ('canon', 'fusion', 'head'), msg=path)
        self.assertIs(type(node), nn_utils.TrainableParam, msg=path)
        seen[top] += node[...].size
    # LoRA: 2 layers x {query, value} x (A [16, 8] + B [8, 16]).
    self.assertEqual(seen['lora'], 2 * 2 * (2 * _D * 8))
    self.assertEqual(seen['frozen'], nn_utils.count_params(model, _FROZEN))
    self.assertEqual(seen['canon'], nn_utils.count_params(model.canon))
    trainable = nnx.state(model, nnx.LoRAParam)
    self.assertEqual(
        sum(x.size for x in jax.tree.leaves(trainable)),
        seen['lora'] + seen['canon'] + seen['fusion'] + seen['head'],
    )
    # The optimizer groups: Canon alone in 'canon'.
    sizes = collections.Counter()
    for group, leaf in zip(
        jax.tree.leaves(optim.param_labels(trainable)),
        jax.tree.leaves(trainable),
        strict=True,
    ):
      sizes[group] += leaf.size
    self.assertEqual(sizes[optim.CANON_GROUP], seen['canon'])
    self.assertEqual(
        sizes[optim.MAIN_GROUP], seen['lora'] + seen['fusion'] + seen['head']
    )

  def test_gradients_reach_exactly_the_trainable_set(self):
    m, batch = self.model, self.batch

    grads = _jit_grads(
        m, batch, np.ones(3, np.float32), np.zeros(3, np.float32)
    )
    self.assertEqual(
        sum(x.size for x in jax.tree.leaves(grads)),
        nn_utils.count_params(m, nnx.LoRAParam),
    )
    holder = sice_model.SiceModel(_TINY, rngs=nnx.Rngs(0))
    nnx.update(holder, grads)
    for block in holder.fusion.blocks:
      for dead in (block.query, block.key, block.norm1):
        for g in jax.tree.leaves(nnx.state(dead)):
          np.testing.assert_array_equal(g, 0.0)
      for live in (block.value, block.projection, block.ffn_in, block.ffn_out):
        self.assertGreater(float(jnp.abs(live.kernel[...]).max()), 0.0)
    self.assertGreater(
        float(jnp.abs(holder.fusion.stat_proj.kernel[...]).max()), 0.0
    )
    self.assertGreater(
        float(jnp.abs(holder.canon.linear.kernel[...]).max()), 0.0
    )
    self.assertGreater(
        float(jnp.abs(holder.encoder.layers[0].value.lora_a[...]).max()), 0.0
    )

  def test_encoder_argument(self):
    encoder = _encoder(_TINY_BERT, bert.LoraConfig(), rngs=nnx.Rngs(0))
    model = sice_model.SiceModel(_TINY, rngs=nnx.Rngs(1), encoder=encoder)
    self.assertIs(model.encoder, encoder)


class SiceModelDropoutSiteTest(absltest.TestCase):

  def test_inventory(self):
    config = dataclasses.replace(_TINY, fusion_dropout=0.25)
    model = sice_model.SiceModel(config, rngs=nnx.Rngs(0))
    batch = _batch([2, 1, 4], seed=0)  # 8 window slots.
    n, d, h = batch['input_ids'].shape[0], _D, config.fusion_heads

    def forward(m, deterministic):
      return m(**batch, deterministic=deterministic)

    for deterministic in (False, True):
      calls = _dropout_calls(model, forward, deterministic)
      # Every site of the backbone (embeddings + 5 per layer), Canon (3 per
      # AND block + 1 tail per AND transformer, 4 per OR layer, stat512) and
      # fusion runs once: one stat512 draw feeds both the fusion and z.
      counts = collections.Counter(p.split('.')[0] for p in calls)
      self.assertEqual(
          counts,
          {
              'encoder': 1 + 5 * _TINY_BERT.num_layers,
              'canon': (
                  2 * (3 * _TINY_CANON.n_layers + 1)
                  + 4 * _TINY_CANON.or_n_layers
                  + 1
              ),
              'fusion': 3 * config.fusion_layers,
          },
      )
      for path, site_calls in calls.items():
        self.assertLen(site_calls, 1, msg=path)
        self.assertEqual(site_calls[0][2:], ((), deterministic), msg=path)
      want = {}
      for i in range(config.fusion_layers):
        p = f'fusion.blocks.{i}'
        want[f'{p}.attention_dropout'] = (n, h, 1)  # Per window and head.
        want[f'{p}.attention_output_dropout'] = (n, d)
        want[f'{p}.ffn_dropout'] = (n, d)
      self.assertEqual(
          {p: c[0][:2] for p, c in calls.items() if p.startswith('fusion.')},
          {path: (shape, 0.25) for path, shape in want.items()},
      )
      self.assertEqual(calls['canon.dropout'][0][:2], ((3, 12), 0.1))


class DecoderPoolingTest(parameterized.TestCase):
  """Causal decoders (`mean_pool`): every token fused, in chunks; the mean."""

  def test_token_mean_reads_real_tokens_only(self):
    # The GPU path's (x * m).sum(1) / m.sum(1).clamp(min=1). The L2
    # normalisation of `pool_windows` hides any positive scale of a window's
    # vector, so the divisor is pinned here.
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 5, 4)).astype(np.float32)
    mask = np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [0] * 5], np.int32)
    junk = np.where(mask[..., None] > 0, x, np.nan).astype(np.float32)
    got = sice_model.token_mean(junk, mask)
    want = (x * mask[..., None]).sum(1) / np.maximum(mask.sum(1), 1)[:, None]
    np.testing.assert_allclose(got, want, rtol=1e-6)
    np.testing.assert_array_equal(got[2], 0.0)  # A padding window.
    grad = jax.grad(lambda t: jnp.sum(sice_model.token_mean(t, mask)))(
        jnp.asarray(junk)
    )
    np.testing.assert_array_equal(np.asarray(grad)[mask == 0], 0.0)
    np.testing.assert_allclose(
        np.asarray(grad)[mask > 0],
        np.outer([1 / 3] * 3 + [1 / 5] * 5, np.ones(4)),
        rtol=1e-6,
    )

  def test_decoder_pooling_matches_numpy(self):
    # Every token fused (2 chunks of 5 tokens), each window read as the mean
    # of its real tokens (the first token and the pad-id token included),
    # L2-normalised and averaged per query.
    m, b = _decoder_model(), _decoder_batch()
    h = np.asarray(m.encoder.table[...], np.float64)[b['input_ids']]
    n, t, d = h.shape
    stat = m.canon(*(b[k] for k in _ROW_KEYS), deterministic=True)
    fused = _np_fusion(
        _np_state(m.fusion),
        h.reshape(n * t, d),
        np.asarray(stat),
        np.repeat(b['window_owner'], t),
        2,
        8,
    ).reshape(n, t, d)
    real = b['attention_mask'][..., None]
    windows = (fused * real).sum(1) / np.maximum(real.sum(1), 1)
    want = _np_pool(windows, b['window_owner'], b['window_valid'], 3)
    self.assertLessEqual(
        _rel_l2(m.embed(**b, deterministic=True)[:, :_D], want), 1e-6
    )

  @parameterized.parameters(1e30, 3e38, float('nan'))
  def test_padding_never_reaches_gradients(self, fill):
    # Junk at every padded position, the padding window (slot 7) included,
    # changes no output and keeps the gradients finite; the real token that
    # carries the pad id counts.
    b = _decoder_batch()
    clean, junk = _decoder_model(), _decoder_model(fill=fill)
    want = clean.embed(**b, deterministic=True)
    np.testing.assert_array_equal(junk.embed(**b, deterministic=True), want)
    self.assertTrue(np.all(np.isfinite(want)))
    grads = jax.tree.leaves(_jit_train_grads(junk, b))
    self.assertTrue(all(np.all(np.isfinite(g)) for g in grads))
    hole = dict(b, attention_mask=b['attention_mask'].copy())
    hole['attention_mask'][0, 0] = 0
    self.assertGreater(
        float(np.abs(clean.embed(**hole, deterministic=True) - want).max()),
        1e-6,
    )

  def test_fusion_chunks_equal_unchunked_in_evaluation(self):
    b = _batch([2, 1, 4], seed=1, tokens=1024)
    want = _one_piece_plan_embedding(_decoder_model(), b)
    for chunk in (512, 1024, 384):  # 2 chunks; 1; 384 does not divide 1024: 1
      m = _decoder_model(fusion_chunk=chunk)
      before = hf_parity.rng_counts(m)
      np.testing.assert_allclose(
          m.embed(**b, deterministic=True)[:, :_D], want, atol=1e-6
      )
      # Evaluation draws no key: nnx.split_rngs would draw one (count + 1).
      self.assertEqual(hf_parity.rng_counts(m), before)

  def test_fusion_chunk_gradients_equal_unchunked(self):
    # Dropout off, the plan half of z alone: the gradients reach the fusion
    # and, through stat512 (every chunk's context), Canon as they do through
    # one fusion of every token.
    b = _decoder_batch()
    w = np.random.default_rng(4).standard_normal((3, _D)).astype(np.float32)

    def grads(plan_embedding):
      def loss(m):
        return jnp.sum(w * plan_embedding(m))

      grad = nnx.jit(
          nnx.grad(loss, argnums=nnx.DiffState(0, nnx.LoRAParam))
      )(_decoder_model())  # 2 chunks of 5 tokens
      return nnx.to_flat_state(grad)

    got = grads(lambda m: m.embed(**b, deterministic=True)[:, :_D])
    want = grads(lambda m: _one_piece_plan_embedding(m, b))
    live = set()
    for (path, g), (_, r) in zip(got, want, strict=True):
      np.testing.assert_allclose(
          g[...], r[...], rtol=1e-5, atol=1e-6, err_msg=str(path)
      )
      if np.abs(r[...]).max() > 1e-6:
        live.add(path[0])
    self.assertEqual(live, {'canon', 'fusion'})

  def test_fusion_chunks_draw_distinct_masks(self):
    # Two chunks of 512 tokens with equal states: they fuse alike only if
    # they share their dropout masks.
    m, b = _decoder_model(), _batch([1, 1], seed=2, tokens=1024)
    h = np.asarray(m.encoder.table[...])[b['input_ids']]
    h[:, 512:] = h[:, :512]
    mask, owner = np.ones_like(b['attention_mask']), b['window_owner']
    stat = m.canon(*(b[k] for k in _ROW_KEYS), deterministic=True)
    sums = nnx.jit(
        functools.partial(
            sice_model.fused_token_sums, chunk=512, deterministic=False
        )
    )
    before = hf_parity.rng_counts(m.fusion)
    first = sums(m.fusion, h, mask, stat, owner)
    second = sums(m.fusion, h, mask, stat, owner)
    self.assertEqual(first.shape, (2, 4, _D))
    # A mask per chunk, new masks per call.
    self.assertGreater(float(jnp.abs(first[0] - first[1]).max()), 1e-3)
    self.assertGreater(float(jnp.abs(first - second).max()), 1e-3)
    # The 6 dropout streams of the 2 blocks, one draw per call each.
    self.assertLen(before, 6)
    self.assertEqual(
        hf_parity.rng_counts(m.fusion), {k: v + 2 for k, v in before.items()}
    )
    ev = sice_model.fused_token_sums(
        m.fusion, h, mask, stat, owner, chunk=512, deterministic=True
    )
    np.testing.assert_array_equal(ev[0], ev[1])

  def test_decoder_dropout_inventory(self):
    m, b = _decoder_model(fusion_dropout=0.25), _batch([2, 1, 4], seed=0)

    def forward(model, deterministic):
      return model(**b, deterministic=deterministic)

    for det in (False, True):
      calls = _dropout_shapes(m, forward, det)
      fusion_calls = {k: c for k, c in calls.items() if k[1] == 0.25}
      # Each block's three sites on a chunk of 5 tokens of the 8 windows
      # (the attention weights per token and head), traced once for both
      # chunks.
      self.assertEqual(
          fusion_calls,
          {((8, 5, 8, 1), 0.25, det): 2, ((8, 5, _D), 0.25, det): 4},
      )

  def test_decoder_embedding_depends_on_whole_plan(self):
    # Two queries of one full window each, with the same first token and the
    # same Canon inputs: only their later tokens differ.
    b = _batch([1, 1], seed=3)
    b['attention_mask'][:2] = 1
    b['input_ids'][:2, 0] = 5
    for k in _ROW_KEYS:
      b[k][1] = b[k][0]
    z_mean = _decoder_model().embed(**b, deterministic=True)
    z_first = _decoder_model(mean_pool=False).embed(**b, deterministic=True)
    self.assertGreater(float(np.abs(z_mean[0] - z_mean[1]).max()), 1e-4)
    # Position 0 cannot tell them apart.
    np.testing.assert_array_equal(z_first[0], z_first[1])


if __name__ == '__main__':
  absltest.main()
