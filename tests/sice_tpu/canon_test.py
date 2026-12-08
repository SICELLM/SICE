# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for the SICE recipe's Canon statistics encoder."""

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

from sice_tpu import canon
from sice_tpu import nn_utils

# Canon-core parameter count of the reference (any token counts).
_CANON_PARAMS = 11_108_432
_PAD = -1e3  # The reference padder's value for padded token slots.

# A small config that exercises every code path quickly.
_TINY = canon.CanonConfig(
    num_join_cols=2,
    num_fanouts=3,
    num_tables=2,
    num_filter_cols=2,
    max_clauses=3,
    d_model=16,
    n_layers=2,
    n_heads=4,
    ffn_ratio=2.0,
    hist_dim=5,
    fanout_dim=7,
    table_dim=4,
    filter_dim=6,
    or_n_layers=1,
    or_n_heads=2,
    or_ffn_ratio=1.0,
    len_dim=4,
    out_dim=8,
)


def _make_batch(
    cfg: canon.CanonConfig, num_clauses: list[int], seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Random clause features padded like the reference padder.

  Within a real clause, each token group keeps a random number (>= 1) of real
  tokens; padded slots hold -1000 (a padded table token is [0, -1000, ...])
  with mask 0. Padded clauses are zero rows with all-zero masks.

  Args:
    cfg: The encoder config.
    num_clauses: Real clauses per query.
    seed: NumPy seed.

  Returns:
    (canon_x, canon_mask, canon_counts, canon_num_clauses).
  """
  rng = np.random.default_rng(seed)
  b, k = len(num_clauses), cfg.max_clauses
  x = np.zeros((b, k, cfg.flat_dim), np.float32)
  mask = np.zeros((b, k, cfg.mask_dim), np.float32)
  counts = np.zeros((b, 4), np.float32)
  groups = (
      (cfg.num_join_cols, cfg.hist_dim),
      (cfg.num_fanouts, cfg.fanout_dim),
      (cfg.num_tables, cfg.table_dim),
      (cfg.num_filter_cols, cfg.filter_dim),
  )
  for q, n_q in enumerate(num_clauses):
    for c in range(n_q):
      parts, row_mask, used = [], [1.0], []
      for g, (n_max, width) in enumerate(groups):
        n = int(rng.integers(1, n_max + 1))
        tokens = rng.uniform(0.0, 1.0, (n_max, width)).astype(np.float32)
        tokens[n:] = _PAD
        if g == 2:
          tokens[n:, 0] = 0.0
        parts.append(tokens.ravel())
        row_mask += [1.0] * n + [0.0] * (n_max - n)
        used.append(n)
      x[q, c] = np.concatenate(parts)
      mask[q, c] = row_mask
      if c == 0:
        counts[q] = used
  return x, mask, counts, np.asarray(num_clauses, np.int32)


def _failed_query_clause(
    cfg: canon.CanonConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """The reference's fallback clause: zeros, counts (1, 2, 1, 1), unmasked."""
  n_used = (1, 2, 1, 1)
  groups = (
      (cfg.num_join_cols, cfg.hist_dim),
      (cfg.num_fanouts, cfg.fanout_dim),
      (cfg.num_tables, cfg.table_dim),
      (cfg.num_filter_cols, cfg.filter_dim),
  )
  parts, row_mask = [], [1.0]
  for g, ((n_max, width), n) in enumerate(zip(groups, n_used)):
    tokens = np.zeros((n_max, width), np.float32)
    tokens[n:] = _PAD
    if g == 2:
      tokens[n:, 0] = 0.0
    parts.append(tokens.ravel())
    row_mask += [1.0] * n + [0.0] * (n_max - n)
  return (
      np.concatenate(parts),
      np.asarray(row_mask, np.float32),
      np.asarray(n_used, np.float32),
  )


def _perturbed_state(
    encoder: canon.CanonEncoder, seed: int
) -> dict[str, np.ndarray]:
  """Reference-layout weights with every tensor moved off its init."""
  rng = np.random.default_rng(seed)
  return {
      k: (v + 0.05 * rng.standard_normal(v.shape)).astype(np.float32)
      for k, v in canon.to_torch_state_dict(encoder).items()
  }


def _numpy_reference(
    sd: dict[str, np.ndarray],
    cfg: canon.CanonConfig,
    x: np.ndarray,
    mask: np.ndarray,
    counts: np.ndarray,
    num_clauses: np.ndarray,
) -> np.ndarray:
  """Float64 NumPy transcription of the PyTorch reference (eval mode).

  Written from the reference sources with their parameter names and per-head
  layout (canon/price/model/module.py, canon/or_transformer.py,
  torch.nn.TransformerEncoderLayer, experiments/sice_lib.py:1669-1692).

  Args:
    sd: Weights keyed by the reference's parameter names.
    cfg: The encoder config.
    x: [B, K, flat_dim] clause rows.
    mask: [B, K, mask_dim] token masks.
    counts: [B, 4] first-clause counts.
    num_clauses: [B] real clauses per query.

  Returns:
    stat512, [B, out_dim].
  """
  w = {k: np.asarray(v, np.float64) for k, v in sd.items()}

  def lin(t, name):
    return t @ w[name + '.weight'].T + w[name + '.bias']

  def layer_norm(t, name):
    mu = t.mean(-1, keepdims=True)
    var = ((t - mu) ** 2).mean(-1, keepdims=True)
    return (t - mu) / np.sqrt(var + 1e-5) * w[name + '.weight'] + w[
        name + '.bias'
    ]

  def elu(t):
    return np.where(t > 0, t, np.expm1(np.minimum(t, 0.0)))

  def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

  def price_encoder(h, valid, prefix):
    head_size = cfg.d_model // cfg.n_heads
    for layer in range(cfg.n_layers):
      p = f'{prefix}.blocks.{layer}'
      a = layer_norm(h, p + '.norm1')
      heads = []
      for j in range(cfg.n_heads):
        hp = f'{p}.attention.heads.{j}'
        q, k, v = (
            lin(a, hp + '.Query'),
            lin(a, hp + '.Key'),
            lin(a, hp + '.Value'),
        )
        s = q @ np.swapaxes(k, -1, -2) / math.sqrt(head_size)
        s = np.where(valid[:, None, :], s, -1e9)  # masked_fill on keys
        heads.append(softmax(s) @ v)
      r = a + lin(np.concatenate(heads, -1), p + '.attention.projection')
      n = layer_norm(r, p + '.norm2')
      ffn = lin(
          elu(lin(n, p + '.feed_forward.net.0')), p + '.feed_forward.net.2'
      )
      h = n + ffn
    t = elu(lin(layer_norm(h, prefix + '.norm'), prefix + '.linear'))
    return lin(t, prefix + '.output')

  b, k = x.shape[:2]
  xs = np.asarray(x, np.float64).reshape(b * k, -1)
  valid = np.asarray(mask).reshape(b * k, -1) != 0
  j_n, f_n = cfg.num_join_cols, cfg.num_fanouts
  t_n, c_n = cfg.num_tables, cfg.num_filter_cols
  # ScaleEmbedding: one Linear per token, [sum, hist] inputs.
  tokens = [
      np.broadcast_to(
          w['scale_embedding.virtual_token_embedding.weight'][1],
          (b * k, cfg.d_model),
      )
  ]
  for i in range(j_n):
    hist = xs[:, i * cfg.hist_dim : (i + 1) * cfg.hist_dim]
    inp = np.concatenate([hist.sum(1, keepdims=True), hist], 1)
    tokens.append(lin(inp, 'scale_embedding.join_hist_embeddings'))
  base = j_n * cfg.hist_dim
  for i in range(f_n):
    tok = xs[:, base + i * cfg.fanout_dim : base + (i + 1) * cfg.fanout_dim]
    inp = np.concatenate([tok[:, : cfg.hist_dim].sum(1, keepdims=True), tok], 1)
    tokens.append(lin(inp, 'scale_embedding.fanout_embeddings'))
  s_tok = 1 + j_n + f_n
  scale_out = price_encoder(
      np.stack(tokens, 1), valid[:, :s_tok], 'scale_encoder'
  )
  # FilterEmbedding.
  base += f_n * cfg.fanout_dim
  extra = []
  for i in range(t_n):
    tok = xs[:, base + i * cfg.table_dim : base + (i + 1) * cfg.table_dim]
    extra.append(lin(tok, 'filter_embedding.table_embeddings'))
  base += t_n * cfg.table_dim
  for i in range(c_n):
    tok = xs[:, base + i * cfg.filter_dim : base + (i + 1) * cfg.filter_dim]
    extra.append(lin(tok, 'filter_embedding.filter_embeddings'))
  filt_in = np.concatenate([scale_out, np.stack(extra, 1)], 1)
  clause = price_encoder(filt_in, valid, 'filter_encoder')[:, 0]
  # reshape_clauses + OrTransformer (post-norm TransformerEncoderLayer).
  d, n_heads = cfg.d_model, cfg.or_n_heads
  hd = d // n_heads
  cls = np.broadcast_to(w['or_transformer.cls_token'], (b, 1, d))
  y = np.concatenate([cls, clause.reshape(b, k, d)], 1)
  padded = np.arange(k)[None, :] >= np.asarray(num_clauses)[:, None]
  key_pad = np.concatenate([np.zeros((b, 1), bool), padded], 1)
  for layer in range(cfg.or_n_layers):
    p = f'or_transformer.encoder.layers.{layer}'
    qkv = (
        y @ w[p + '.self_attn.in_proj_weight'].T
        + w[p + '.self_attn.in_proj_bias']
    )
    # in_proj rows [0, d) are Q, [d, 2d) are K and [2d, 3d) are V.
    q, kk, v = qkv[..., :d], qkv[..., d : 2 * d], qkv[..., 2 * d :]
    outs = []
    for h in range(n_heads):
      sl = slice(h * hd, (h + 1) * hd)
      s = q[..., sl] @ np.swapaxes(kk[..., sl], -1, -2) / math.sqrt(hd)
      s = s + np.where(key_pad, -np.inf, 0.0)[:, None, :]
      outs.append(softmax(s) @ v[..., sl])
    attn = lin(np.concatenate(outs, -1), p + '.self_attn.out_proj')
    y = layer_norm(y + attn, p + '.norm1')
    ffn = lin(np.maximum(lin(y, p + '.linear1'), 0.0), p + '.linear2')
    y = layer_norm(y + ffn, p + '.norm2')
  len_features = lin(np.asarray(counts, np.float64), 'len_net')
  return elu(lin(np.concatenate([y[:, 0], len_features], 1), 'linear'))


@functools.partial(nnx.jit, static_argnames=('deterministic',))
def _jit_apply(encoder, x, mask, counts, num_clauses, deterministic):
  return encoder(x, mask, counts, num_clauses, deterministic=deterministic)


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


class CanonConfigTest(absltest.TestCase):

  def test_tpch_dims(self):
    cfg = canon.CanonConfig.from_dims((1, 11, 12, 7, 6))
    self.assertEqual(cfg.max_clauses, 1)
    self.assertEqual(cfg.num_scale_tokens, 24)
    # The TPC-H Canon tensors of the reference: (1, 1422) and mask (1, 37).
    self.assertEqual(cfg.flat_dim, 1422)
    self.assertEqual(cfg.mask_dim, 37)


class CanonParamCountTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('tpch', (1, 11, 12, 7, 6)),
      ('tpcds', (3, 14, 16, 9, 9)),
      ('four_clauses', (4, 14, 16, 9, 5)),
      ('minimal', (1, 1, 2, 1, 1)),
  )
  def test_count_is_dims_independent(self, dims):
    cfg = canon.CanonConfig.from_dims(dims)
    encoder = nnx.eval_shape(lambda: canon.CanonEncoder(cfg, rngs=nnx.Rngs(0)))
    self.assertEqual(nn_utils.count_params(encoder), _CANON_PARAMS)
    self.assertEqual(
        nn_utils.count_params(encoder, nn_utils.TrainableParam), _CANON_PARAMS
    )
    parts = {
        'scale_embedding': 22_528,
        'filter_embedding': 20_736,
        'scale_encoder': 5_264_640,
        'filter_encoder': 5_264_640,
        'or_transformer': 396_032,
        'len_net': 80,
        'linear': 139_776,
    }
    for name, want in parts.items():
      self.assertEqual(
          nn_utils.count_params(getattr(encoder, name)), want, msg=name
      )


class CanonRealConfigTest(absltest.TestCase):
  """Checks on the paper-size encoder with the TPC-H dims."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.cfg = canon.CanonConfig.from_dims((1, 11, 12, 7, 6))
    cls.encoder = canon.CanonEncoder(cls.cfg, rngs=nnx.Rngs(0))

  def test_every_param_is_trainable(self):
    params = jax.tree.leaves(
        nnx.state(self.encoder, nnx.Param),
        is_leaf=lambda v: isinstance(v, nnx.Variable),
    )
    self.assertNotEmpty(params)
    for p in params:
      self.assertIs(type(p), nn_utils.TrainableParam)
    others = jax.tree.leaves(
        nnx.state(self.encoder, nnx.Not(nnx.Param)),
        is_leaf=lambda v: isinstance(v, nnx.Variable),
    )
    for v in others:  # only dropout RNG state besides the weights
      self.assertIsInstance(v, nnx.RngState)

  def test_reference_names_and_shapes(self):
    sd = canon.to_torch_state_dict(self.encoder)
    # The reference PRICEEmbedder (cx=0) state_dict has 734 Canon entries.
    self.assertLen(sd, 734)
    self.assertEqual(sum(v.size for v in sd.values()), _CANON_PARAMS)
    expected_shapes = {
        'scale_embedding.join_hist_embeddings.weight': (256, 41),
        'scale_embedding.fanout_embeddings.weight': (256, 43),
        'scale_embedding.virtual_token_embedding.weight': (2, 256),
        'filter_embedding.table_embeddings.weight': (256, 4),
        'filter_embedding.filter_embeddings.weight': (256, 75),
        'scale_encoder.blocks.5.attention.heads.7.Query.weight': (32, 256),
        'filter_encoder.blocks.0.attention.heads.0.Value.bias': (32,),
        'filter_encoder.blocks.2.attention.projection.weight': (256, 256),
        'scale_encoder.blocks.3.feed_forward.net.0.weight': (1024, 256),
        'scale_encoder.blocks.3.feed_forward.net.2.weight': (256, 1024),
        'filter_encoder.norm.weight': (256,),
        'filter_encoder.linear.weight': (1024, 256),
        'filter_encoder.output.weight': (256, 1024),
        'or_transformer.cls_token': (1, 1, 256),
        'or_transformer.encoder.layers.0.self_attn.in_proj_weight': (768, 256),
        'or_transformer.encoder.layers.0.self_attn.in_proj_bias': (768,),
        'or_transformer.encoder.layers.0.self_attn.out_proj.weight': (
            256,
            256,
        ),
        'or_transformer.encoder.layers.0.linear1.weight': (256, 256),
        'or_transformer.encoder.layers.0.norm2.bias': (256,),
        'len_net.weight': (16, 4),
        'linear.weight': (512, 272),
    }
    for name, shape in expected_shapes.items():
      self.assertEqual(sd[name].shape, shape, msg=name)

  def test_pytorch_default_initialisation(self):
    enc = self.encoder
    orl = enc.or_transformer.layers[0]
    zero_bias = {id(orl.in_proj.bias), id(orl.out_proj.bias)}
    for _, node in nnx.iter_graph(enc):
      if isinstance(node, nn_utils.LayerNorm):
        np.testing.assert_array_equal(node.scale[...], 1.0)
        np.testing.assert_array_equal(node.bias[...], 0.0)
      if not isinstance(node, nn_utils.Linear) or node is orl.in_proj:
        continue
      bound = 1.0 / math.sqrt(node.in_features)
      kernel = np.asarray(node.kernel[...])
      self.assertLessEqual(np.abs(kernel).max(), bound)
      if kernel.size > 10_000:
        self.assertAlmostEqual(kernel.std() * math.sqrt(3) / bound, 1.0, 1)
      if id(node.bias) in zero_bias:
        np.testing.assert_array_equal(node.bias[...], 0.0)
      else:
        self.assertLessEqual(np.abs(np.asarray(node.bias[...])).max(), bound)
    # MHA in-projection: Xavier-uniform over the packed [768, 256] matrix.
    in_proj = np.asarray(orl.in_proj.kernel[...])
    xavier = math.sqrt(6.0 / (256 + 768))
    self.assertLessEqual(np.abs(in_proj).max(), xavier)
    self.assertGreater(np.abs(in_proj).max(), 0.99 * xavier)
    self.assertAlmostEqual(in_proj.std() * math.sqrt(3) / xavier, 1.0, 2)
    cls = np.asarray(enc.or_transformer.cls_token[...])
    self.assertBetween(cls.std(), 0.015, 0.025)  # N(0, 0.02^2)
    virtual = np.asarray(
        enc.scale_embedding.virtual_token_embedding.embedding[...]
    )
    self.assertBetween(virtual.std(), 0.85, 1.15)  # N(0, 1)

  def test_forward_shape(self):
    # Traced only; the tiny-config tests check the values.
    batch = _make_batch(self.cfg, [1, 1, 1])
    graphdef, state = nnx.split(self.encoder)
    out = jax.eval_shape(
        lambda s: nnx.merge(graphdef, s)(*batch, deterministic=True), state
    )
    self.assertEqual(out.shape, (3, 512))
    self.assertEqual(out.dtype, jnp.float32)


class CanonEncoderTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.encoder = canon.CanonEncoder(_TINY, rngs=nnx.Rngs(params=0, dropout=1))
    canon.load_torch_state_dict(
        self.encoder, _perturbed_state(self.encoder, seed=0)
    )

  def _apply(self, batch, *, deterministic=True, encoder=None):
    # Jitted: eager JAX compiles every primitive for each new input shape.
    encoder = encoder or self.encoder
    return np.asarray(_jit_apply(encoder, *batch, deterministic=deterministic))

  def test_matches_numpy_reference(self):
    batch = _make_batch(_TINY, [3, 1, 2, 3, 1], seed=1)
    got = self._apply(batch)
    want = _numpy_reference(
        canon.to_torch_state_dict(self.encoder), _TINY, *batch
    )
    self.assertEqual(got.shape, (5, _TINY.out_dim))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)

  def test_matches_numpy_reference_two_or_layers(self):
    cfg = dataclasses.replace(
        _TINY, or_n_layers=2, n_layers=1, or_ffn_ratio=2.0
    )
    encoder = canon.CanonEncoder(cfg, rngs=nnx.Rngs(3))
    canon.load_torch_state_dict(encoder, _perturbed_state(encoder, seed=3))
    batch = _make_batch(cfg, [2, 3, 1], seed=2)
    want = _numpy_reference(canon.to_torch_state_dict(encoder), cfg, *batch)
    np.testing.assert_allclose(
        self._apply(batch, encoder=encoder), want, rtol=1e-5, atol=1e-5
    )

  def test_padded_clauses_do_not_change_output(self):
    x, mask, counts, nc = _make_batch(_TINY, [1, 2, 3, 1], seed=4)
    base = self._apply((x, mask, counts, nc))
    rng = np.random.default_rng(5)
    x2, mask2 = x.copy(), mask.copy()
    for q, n in enumerate(nc):
      x2[q, n:] = rng.normal(0.0, 50.0, x2[q, n:].shape)
      mask2[q, n:] = rng.integers(0, 2, mask2[q, n:].shape)
    np.testing.assert_array_equal(self._apply((x2, mask2, counts, nc)), base)

  def test_padded_tokens_do_not_change_output(self):
    x, mask, counts, nc = _make_batch(_TINY, [2, 3, 1], seed=6)
    base = self._apply((x, mask, counts, nc))
    x2 = x.copy()
    x2[x2 == _PAD] = 123.0
    self.assertGreater(int((x == _PAD).sum()), 0)
    np.testing.assert_array_equal(self._apply((x2, mask, counts, nc)), base)

  def test_num_clauses_selects_the_clauses(self):
    x, mask, counts, _ = _make_batch(_TINY, [3, 3], seed=7)
    full = self._apply((x, mask, counts, np.array([3, 3], np.int32)))
    fewer = self._apply((x, mask, counts, np.array([3, 2], np.int32)))
    np.testing.assert_array_equal(full[0], fewer[0])
    self.assertGreater(np.abs(full[1] - fewer[1]).max(), 1e-6)

  def test_degenerate_clauses_are_finite(self):
    # A failed query (one all-zero unmasked clause) next to all-masked padded
    # clauses: -1e9 masking keeps values and gradients finite.
    x, mask, counts, nc = _make_batch(_TINY, [1, 3], seed=8)
    x[0, 0], mask[0, 0], counts[0] = _failed_query_clause(_TINY)
    out = self._apply((x, mask, counts, nc))
    self.assertTrue(np.isfinite(out).all())

    def loss(model):
      return jnp.sum(model(x, mask, counts, nc, deterministic=True) ** 2)

    grads = nnx.jit(nnx.grad(loss))(self.encoder)
    for g in jax.tree.leaves(grads):
      self.assertTrue(np.isfinite(np.asarray(g)).all())
    # Row 0 of the virtual-token table is never read.
    row0 = grads['scale_embedding']['virtual_token_embedding']['embedding']
    np.testing.assert_array_equal(row0[...][0], 0.0)

  def test_virtual_token_row0_is_unused(self):
    batch = _make_batch(_TINY, [2, 1], seed=9)
    base = self._apply(batch)
    table = self.encoder.scale_embedding.virtual_token_embedding.embedding
    table[...] = table[...].at[0].set(1e3)
    np.testing.assert_array_equal(self._apply(batch), base)

  def test_deterministic_is_repeatable(self):
    batch = _make_batch(_TINY, [3, 1, 2], seed=10)
    first = self._apply(batch)
    np.testing.assert_array_equal(self._apply(batch), first)
    twin = canon.CanonEncoder(_TINY, rngs=nnx.Rngs(params=0, dropout=1))
    canon.load_torch_state_dict(twin, _perturbed_state(twin, seed=0))
    np.testing.assert_array_equal(self._apply(batch, encoder=twin), first)

  def test_dropout_only_when_not_deterministic(self):
    batch = _make_batch(_TINY, [3, 1, 2, 1] * 3, seed=11)

    def apply(deterministic):
      return self._apply(batch, deterministic=deterministic)

    evaluation = apply(True)
    train_a, train_b = apply(False), apply(False)
    self.assertGreater(np.abs(train_a - evaluation).max(), 1e-4)
    self.assertGreater(np.abs(train_a - train_b).max(), 1e-4)
    # Some outputs are dropped (zeroed) by the final dropout.
    self.assertGreater(int((train_a == 0).sum()), int((evaluation == 0).sum()))
    np.testing.assert_allclose(apply(True), evaluation, rtol=1e-6, atol=1e-6)

  def test_zero_dropout_rate_is_deterministic(self):
    cfg = dataclasses.replace(_TINY, dropout=0.0)
    encoder = canon.CanonEncoder(cfg, rngs=nnx.Rngs(0))
    batch = _make_batch(cfg, [2, 3], seed=12)
    np.testing.assert_array_equal(
        self._apply(batch, deterministic=False, encoder=encoder),
        self._apply(batch, deterministic=True, encoder=encoder),
    )

  def test_or_layers_start_identical(self):
    # torch.nn.TransformerEncoder deep-copies one initialised layer.
    cfg = dataclasses.replace(_TINY, or_n_layers=3)
    layers = canon.CanonEncoder(cfg, rngs=nnx.Rngs(0)).or_transformer.layers
    first = jax.tree.leaves(nnx.state(layers[0], nnx.Param))
    for layer in list(layers)[1:]:
      for a, b in zip(first, jax.tree.leaves(nnx.state(layer, nnx.Param))):
        np.testing.assert_array_equal(a, b)
      self.assertIsNot(layer.in_proj.kernel, layers[0].in_proj.kernel)

  def test_state_dict_round_trip(self):
    batch = _make_batch(_TINY, [2, 3, 1], seed=13)
    sd = canon.to_torch_state_dict(self.encoder)
    other = canon.CanonEncoder(_TINY, rngs=nnx.Rngs(99))
    self.assertGreater(
        np.abs(self._apply(batch, encoder=other) - self._apply(batch)).max(),
        1e-3,
    )
    extra = {'price.' + k: v for k, v in sd.items()}
    extra['price.stat_proj.weight'] = np.zeros((4, 8), np.float32)
    extra['mlp.out.weight'] = np.zeros((1,), np.float32)
    unused = canon.load_torch_state_dict(other, extra, prefix='price.')
    self.assertEqual(unused, ['price.stat_proj.weight'])
    np.testing.assert_array_equal(
        self._apply(batch, encoder=other), self._apply(batch)
    )
    back = canon.to_torch_state_dict(other)
    self.assertEqual(set(back), set(sd))
    for k in sd:
      np.testing.assert_array_equal(back[k], sd[k])

  def test_state_dict_errors(self):
    sd = canon.to_torch_state_dict(self.encoder)
    missing = dict(sd)
    del missing['or_transformer.cls_token']
    with self.assertRaises(KeyError):
      canon.load_torch_state_dict(self.encoder, missing)
    wrong = dict(sd)
    wrong['linear.weight'] = wrong['linear.weight'].T
    with self.assertRaises(ValueError):
      canon.load_torch_state_dict(self.encoder, wrong)


class CanonDropoutSiteTest(absltest.TestCase):
  """Pins the reference's dropout sites (canon_test had no placement check)."""

  def test_inventory(self):
    cfg = dataclasses.replace(_TINY, dropout=0.3)
    encoder = canon.CanonEncoder(cfg, rngs=nnx.Rngs(0))
    batch = _make_batch(cfg, [3, 1])
    b, k, d = 2, cfg.max_clauses, cfg.d_model
    n = b * k  # Clause rows through the AND transformers.
    want = {}
    for enc, length in (
        ('scale_encoder', cfg.num_scale_tokens),
        ('filter_encoder', cfg.mask_dim),
    ):
      for i in range(cfg.n_layers):
        p = f'{enc}.blocks.{i}'
        want[f'{p}.attention.dropout'] = (n, cfg.n_heads, length, length)
        want[f'{p}.attention_dropout'] = (n, length, d)  # On a + MHA(a).
        want[f'{p}.ffn_dropout'] = (n, length, d)
      want[f'{enc}.dropout'] = (n, length, int(cfg.ffn_ratio * d))
    for i in range(cfg.or_n_layers):
      p = f'or_transformer.layers.{i}'
      want[f'{p}.attention_dropout'] = (b, cfg.or_n_heads, k + 1, k + 1)
      want[f'{p}.dropout1'] = (b, k + 1, d)
      want[f'{p}.dropout'] = (b, k + 1, int(cfg.or_ffn_ratio * d))
      want[f'{p}.dropout2'] = (b, k + 1, d)
    want['dropout'] = (b, cfg.out_dim)  # stat512.
    self.assertLen(want, 19)

    def forward(m, deterministic):
      return m(*batch, deterministic=deterministic)

    for deterministic in (False, True):
      # Each site once, with the config rate, a mask per element and the
      # caller's flag.
      self.assertEqual(
          _dropout_calls(encoder, forward, deterministic),
          {
              path: [(shape, 0.3, (), deterministic)]
              for path, shape in want.items()
          },
      )

  def test_and_block_dropout_acts_on_the_residual_sum(self):
    # r = dropout(a + MHA(a)): with MHA(a) = 0 the dropout still masks a.
    block = canon.AndBlock(16, 4, 2.0, 0.5, rngs=nnx.Rngs(0))
    block.attention.dropout.rate = 0.0
    block.ffn_dropout.rate = 0.0
    for v in (
        block.attention.projection.kernel,
        block.attention.projection.bias,
    ):
      v[...] = jnp.zeros_like(v[...])
    h = jax.random.normal(jax.random.key(0), (3, 5, 16))
    valid = jnp.ones((3, 5), bool)
    train = block(h, valid, deterministic=False)
    evaluation = block(h, valid, deterministic=True)
    self.assertGreater(float(jnp.abs(train - evaluation).max()), 1e-2)

  def test_stat512_is_scaled_by_the_last_dropout(self):
    # stat512 = dropout(ELU(.)) with only that site active: every kept value
    # is the evaluation value / (1 - p), the others are 0.
    cfg = dataclasses.replace(_TINY, dropout=0.0)
    encoder = canon.CanonEncoder(cfg, rngs=nnx.Rngs(params=0, dropout=1))
    encoder.dropout.rate = 0.5
    batch = _make_batch(cfg, [3, 1, 2, 2], seed=15)
    train = np.asarray(_jit_apply(encoder, *batch, deterministic=False))
    evaluation = np.asarray(_jit_apply(encoder, *batch, deterministic=True))
    kept = train != 0
    self.assertBetween(kept.mean(), 0.25, 0.75)
    np.testing.assert_allclose(train[kept], evaluation[kept] / 0.5, rtol=1e-6)


if __name__ == '__main__':
  absltest.main()
