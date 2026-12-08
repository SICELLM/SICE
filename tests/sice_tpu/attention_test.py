# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for the attention of the long-window families (`attention.py`).

* `choose_impl` picks splash on a TPU and dense or chunked attention
  elsewhere.
* Dense attention matches `jax.nn.dot_product_attention` on real tokens, and
  chunked attention matches dense attention for every mask and band,
  forward and gradients.
* Splash runs in interpret mode on the CPU: it matches dense attention for
  each mask, band, grouped-query attention and padding, in float32 and
  bfloat16, and over several blocks; its kernel gets q, k and v in one
  dtype; it needs a length its blocks divide; it builds its kernel once per
  shape, and a kernel first built in a trace serves later traces; it runs
  under `jax.shard_map` on four CPU devices (a subprocess), which refuses a
  batch the devices do not divide.
* Unknown implementations and masks, and query heads that are not a
  multiple of the key-value heads, are refused.
* The bands follow HF's GPT-Neo and ModernBERT conventions, and splash's
  masks equal the dense ones.
* Fully padded rows stay finite on every path, forward and backward.
* Attention dropout runs only on the dense path, on HF's [B, N, T, S]
  probabilities; a rate-0 dropout in training mode is inactive.
* Chunked attention's gradient memory grows linearly with the length.
* On a TPU, splash lowers for every mask, band and head size of the
  long-window families' real checkpoints (skipped elsewhere).
"""

from __future__ import annotations

from collections.abc import Sequence
import functools
import json
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as splash
import numpy as np
import pytest
import sice_testing

from sice_tpu import attention

# (length, dropout active, backend) and what `choose_impl` picks (block 512).
_CHOICES = [
    ((2048, False, "tpu"), "splash"), ((384, False, "tpu"), "splash"),
    ((2048, True, "tpu"), "dense"), ((640, False, "tpu"), "dense"),
    ((320, False, "tpu"), "dense"), ((3000, False, "tpu"), "chunked"),
    ((1024, False, "cpu"), "dense"), ((2048, False, "cpu"), "chunked"),
]  # fmt: skip
# Splash against dense attention: T, N, K, mask, band, the two lengths.
_SPLASH = {
    "causal": (256, 4, 4, "causal", None, (256, 256)),
    "full": (256, 4, 4, "full", None, (256, 256)),
    "gpt_neo_band": (128, 4, 4, "causal", (7, 0), (128, 128)),
    "modernbert_band": (128, 4, 4, "full", (4, 4), (128, 128)),
    "gqa": (256, 4, 2, "causal", None, (256, 256)),
    "right_padding": (256, 4, 2, "causal", None, (256, 77)),
    "all_padding_row": (256, 4, 2, "causal", None, (256, 0)),
}  # fmt: skip
# Splash over several blocks against dense attention, T 512 with block 128
# (4 x 4 blocks, which the masks keep whole, cut or skip): N, K, mask, band,
# the two lengths.
_SPLASH_BLOCKS = {
    "causal": (4, 4, "causal", None, (512, 512)),
    "gpt_neo_band": (4, 4, "causal", (100, 0), (512, 512)),
    "modernbert_band": (4, 4, "full", (64, 64), (512, 512)),
    "gqa_padding": (4, 2, "causal", None, (300, 0)),
}  # fmt: skip
# Splash under `jax.shard_map` on a (4, 1) mesh, jitted in the trainer's
# legacy `with mesh:` context, against dense attention without a mesh. Prints
# {B: [largest |difference| of the output, of dq, dk and dv, the output's
# partition spec]} for B 4 and 8 (one and two sequences per device), after
# checking that B 2 is refused.
_SHARD_MAP_SCRIPT = """
import json
import warnings

import jax
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

import attention_test as t
from sice_tpu import attention, runtime

warnings.filterwarnings("ignore", "`with mesh:`", DeprecationWarning)
mesh = runtime.make_mesh(4)
try:
  attention.attend(
      *t._inputs(2, 256, 4, 2, 64, lens=(256, 256)),
      scale=0.125, impl="splash", interpret=True, mesh=mesh,
  )
except ValueError as e:
  assert "2 sequences are not a multiple of its 4 devices" in str(e), e
else:
  raise AssertionError("2 sequences were split over 4 devices")
result = {}
for b in (4, 8):
  lens = [256 - 32 * i for i in range(b)]
  q, k, v, seg = t._inputs(b, 256, 4, 2, 64, lens=lens)
  placed = [
      jax.device_put(x, NamedSharding(mesh, P("fsdp", *[None] * (x.ndim - 1))))
      for x in (q, k, v, seg)
  ]
  splash_kw = dict(scale=0.125, interpret=True, mesh=mesh)
  with mesh:
    out = jax.jit(
        lambda *a: attention.attend(*a, impl="splash", **splash_kw)
    )(*placed)
    o_s, g_s = t._fwd_grads("splash", *placed, **splash_kw)
  o_d, g_d = t._fwd_grads("dense", q, k, v, seg, scale=0.125)
  result[b] = [
      float(np.abs(o_s - o_d).max()),
      *(float(np.abs(a - d).max()) for a, d in zip(g_s, g_d)),
      list(out.sharding.spec),
  ]
print(json.dumps(result))
"""


def _inputs(
    batch: int,
    length: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    lens: Sequence[int],
    dtype: Any = jnp.float32,
    seed: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """q [B, T, N, H] and k, v [B, T, K, H] ~ N(0, 1); right-padded segment ids.

  Args:
    batch: B.
    length: T.
    heads: N, the query heads.
    kv_heads: K, the key and value heads.
    head_dim: H.
    lens: Each sequence's real tokens; the ids are 1 on them and 0 after.
    dtype: The dtype of q, k and v.
    seed: Seeds the draws.
  """
  rng = np.random.default_rng(seed)
  q, k, v = (
      jnp.asarray(rng.normal(size=(batch, length, n, head_dim)), dtype)
      for n in (heads, kv_heads, kv_heads)
  )
  seg = np.arange(length)[None] < np.asarray(lens)[:, None]
  return q, k, v, jnp.asarray(seg, jnp.int32)


def _fwd_grads(
    impl: str, q: jax.Array, k: jax.Array, v: jax.Array, seg: jax.Array, **kw
) -> tuple[np.ndarray, list[np.ndarray]]:
  """`attend(impl=impl, **kw)` and the gradients of `sum(out * w)` (jitted).

  Args:
    impl: The implementation.
    q: Queries.
    k: Keys.
    v: Values.
    seg: Segment ids.
    **kw: The other arguments of `attend`.

  Returns:
    The output and the gradients with respect to q, k and v, as float32
    NumPy; `w` is a fixed N(0, 1) draw of the output's shape.
  """
  w = np.random.default_rng(1).normal(size=q.shape).astype(np.float32)

  def loss(q, k, v):
    out = attention.attend(q, k, v, seg, impl=impl, **kw)
    return jnp.sum(out.astype(jnp.float32) * w), out

  grad = jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True)
  (_, out), grads = jax.jit(grad)(q, k, v)
  return np.asarray(out, np.float32), [np.asarray(g, np.float32) for g in grads]


def _ulp(x: np.ndarray) -> float:
  """The bfloat16 ulp at the largest |x|."""
  return 2.0 ** (np.floor(np.log2(np.abs(x).max())) - 7)


def _run_with_devices(script: str, devices: int) -> Any:
  """`json.loads` of the last line `script` prints on `devices` CPU devices."""
  proc = sice_testing.run_on_cpu_devices(devices, ["-c", script])
  return json.loads(proc.stdout.strip().splitlines()[-1])


def _grad_temp_bytes(impl: str, length: int) -> int:
  """The compiled temporary bytes of the gradient of one attention call.

  With Qwen2.5-7B's heads (28 query, 4 key-value, head_dim 128), bfloat16,
  one sequence of `length` tokens.
  """
  q = jax.ShapeDtypeStruct((1, length, 28, 128), jnp.bfloat16)
  kv = jax.ShapeDtypeStruct((1, length, 4, 128), jnp.bfloat16)
  seg = jax.ShapeDtypeStruct((1, length), jnp.int32)

  def loss(q, k, v, seg):
    out = attention.attend(q, k, v, seg, scale=128**-0.5, impl=impl)
    return jnp.sum(out.astype(jnp.float32))

  grad = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))
  compiled = grad.lower(q, kv, kv, seg).compile()
  return compiled.memory_analysis().temp_size_in_bytes


def test_choose_impl():
  for (t, active, backend), impl in _CHOICES:
    choice = attention.choose_impl(
        t, dropout_active=active, backend=backend, block=512
    )
    assert choice == impl


def test_dense_matches_dot_product_attention():
  q, k, v, seg = _inputs(2, 256, 4, 2, 32, lens=(256, 100))
  real = np.asarray(seg, bool)
  out = attention.attend(q, k, v, seg, scale=32**-0.5, impl="dense")
  ref = jax.nn.dot_product_attention(
      q,
      k,
      v,
      scale=32**-0.5,
      is_causal=True,
      key_value_seq_lengths=jnp.array([256, 100]),
  )
  np.testing.assert_allclose(
      np.asarray(out)[real], np.asarray(ref)[real], atol=1e-6
  )


@pytest.mark.parametrize("t", [1024, 1000])  # 1000: the last chunk is padded
def test_chunked_equals_dense(t):
  q, k, v, seg = _inputs(2, t, 4, 2, 64, lens=(t, 700))
  (oc, gc), (od, gd) = (
      _fwd_grads(i, q, k, v, seg, scale=0.125, chunk=256)
      for i in ("chunked", "dense")
  )
  # Dense and chunked attention reduce in other orders: XLA:CPU blocks the
  # dense logits at about 256 rows. Measured forward: 0 at T 1024 and 8.94e-7
  # at T 1000, a margin of 2.2x over float32 rounding. Chunks one position
  # off (`q_pos = start + 1 + jnp.arange(size)` in `_chunked`) move it by 3.4
  # and 3.6.
  assert np.abs(oc - od).max() <= 2e-6
  assert max(np.abs(a - b).max() for a, b in zip(gc, gd)) <= 1e-5


@pytest.mark.parametrize(
    "mask,window",
    [
        ("causal", None), ("full", None), ("causal", (7, 0)),
        ("full", (4, 4)), ("full", (5, 2)), ("causal", (3, 2)),
    ],
    ids=lambda x: "_".join(map(str, x)) if isinstance(x, tuple) else str(x),
)  # fmt: skip
def test_chunked_equals_dense_for_every_mask(mask, window):
  # Chunked attention builds each chunk's mask from positions, not from
  # `static_mask`; T 300 in chunks of 128 pads the last chunk.
  q, k, v, seg = _inputs(2, 300, 4, 2, 64, lens=(300, 170))
  kw = dict(scale=0.125, mask=mask, local_window=window, chunk=128)
  (oc, gc), (od, gd) = (
      _fwd_grads(i, q, k, v, seg, **kw) for i in ("chunked", "dense")
  )
  # Float32 rounding, as in test_chunked_equals_dense. Measured: forward up to
  # 1.31e-6 (full, (4, 4)), gradients up to 2.6e-6 (causal), margins 2.3x and
  # 3.8x over that rounding. Chunks one position off move every case but
  # ("full", None), which reads no positions, by 2.7 to 4.7.
  assert np.abs(oc - od).max() <= 3e-6
  assert max(np.abs(a - b).max() for a, b in zip(gc, gd)) <= 1e-5


@pytest.mark.slow
@pytest.mark.parametrize("case", sorted(_SPLASH))
def test_splash_interpret_matches_dense(case):
  t, n, kv, mask, window, lens = _SPLASH[case]
  for dtype in (jnp.float32, jnp.bfloat16):
    q, k, v, seg = _inputs(2, t, n, kv, 64, lens, dtype=dtype)
    kw = dict(scale=0.125, mask=mask, local_window=window)
    o_s, g_s = _fwd_grads("splash", q, k, v, seg, interpret=True, **kw)
    o_d, g_d = _fwd_grads("dense", q, k, v, seg, **kw)
    fwd = np.abs(o_s - o_d).max()
    grads = [np.abs(a - b).max() for a, b in zip(g_s, g_d)]
    if dtype == jnp.float32:
      assert fwd <= 1e-6 and max(grads) <= 1e-5
    else:
      assert fwd <= 2 * _ulp(o_d)
      assert all(g <= 4 * _ulp(b) for g, b in zip(grads, g_d))


@pytest.mark.slow
@pytest.mark.parametrize("case", sorted(_SPLASH_BLOCKS))
def test_splash_interpret_multi_block(case):
  n, kv, mask, window, lens = _SPLASH_BLOCKS[case]
  q, k, v, seg = _inputs(2, 512, n, kv, 64, lens)
  kw = dict(scale=0.125, mask=mask, local_window=window)
  o_s, g_s = _fwd_grads("splash", q, k, v, seg, interpret=True, block=128, **kw)
  o_d, g_d = _fwd_grads("dense", q, k, v, seg, **kw)
  # Float32 rounding. Measured: forward up to 9.5e-7 (gpt_neo_band),
  # gradients up to 4.8e-6 (causal), margins 2.1x and 2.1x over that rounding;
  # a probe with B 3, GQA and a padded row in every case measured 7.2e-7 and
  # 4.8e-6.
  assert np.abs(o_s - o_d).max() <= 2e-6
  assert max(np.abs(a - b).max() for a, b in zip(g_s, g_d)) <= 1e-5


def test_local_window_conventions():
  tril, i = np.tril(np.ones((16, 16), bool)), np.arange(16)
  # HF GPT-Neo, window_size 4: keys i - 3 ... i.
  assert np.array_equal(
      attention.static_mask(16, "causal", (3, 0)), tril ^ np.tril(tril, -4)
  )
  # HF ModernBERT, local_attention 8: |i - j| <= 4.
  assert np.array_equal(
      attention.static_mask(16, "full", (4, 4)),
      np.abs(i[:, None] - i) <= 8 // 2,
  )
  for mask, window in [
      ("causal", None), ("full", None), ("causal", (3, 0)), ("causal", (3, 2)),
      ("full", (4, 4)),
  ]:  # fmt: skip
    assert np.array_equal(
        attention.splash_mask(16, mask, window)[:, :],
        attention.static_mask(16, mask, window),
    )


@pytest.mark.parametrize("impl", ["dense", "chunked", "splash"])
def test_all_padding_rows_finite(impl):
  out, grads = _fwd_grads(
      impl,
      *_inputs(2, 256, 4, 2, 64, lens=(0, 0)),
      scale=0.125,
      chunk=128,
      interpret=impl == "splash",
  )
  assert np.isfinite(out).all() and all(np.isfinite(g).all() for g in grads)


def test_active_dropout_uses_dense(monkeypatch):
  q, k, v, seg = _inputs(1, 128, 4, 2, 32, lens=(128,))
  drop = nnx.Dropout(0.5, rngs=nnx.Rngs(dropout=0))
  train = attention.attend(  # impl="auto"
      q, k, v, seg, scale=1.0, dropout=drop, deterministic=False
  )
  evaluation = attention.attend(
      q, k, v, seg, scale=1.0, dropout=drop, deterministic=True
  )
  assert not np.allclose(train, evaluation)
  np.testing.assert_array_equal(
      evaluation, attention.attend(q, k, v, seg, scale=1.0, impl="dense")
  )
  for impl in ("splash", "chunked"):
    with pytest.raises(ValueError, match="dropout"):
      attention.attend(
          q,
          k,
          v,
          seg,
          scale=1.0,
          dropout=drop,
          deterministic=False,
          impl=impl,
          interpret=True,
      )
  shapes, call = [], nnx.Dropout.__call__
  monkeypatch.setattr(
      nnx.Dropout,
      "__call__",
      lambda self, x, **kw: shapes.append(x.shape) or call(self, x, **kw),
  )
  attention.attend(q, k, v, seg, scale=1.0, dropout=drop, deterministic=False)
  assert shapes == [(1, 4, 128, 128)]  # HF's [B, N, T, S], 2 KV heads repeated


def test_rate_zero_dropout_is_inactive(monkeypatch):
  # The real checkpoints' attention dropout is 0.0, and the families
  # pass it in training mode: active, it would raise in splash and chunked
  # attention and send impl="auto" to dense attention at every length.
  q, k, v, seg = _inputs(1, 128, 4, 2, 32, lens=(128,))
  drop = nnx.Dropout(0.0, rngs=nnx.Rngs(dropout=0))
  attention.attend(
      q,
      k,
      v,
      seg,
      scale=1.0,
      dropout=drop,
      deterministic=False,
      impl="splash",
      interpret=True,
  )
  active, choose = [], attention.choose_impl
  monkeypatch.setattr(
      attention,
      "choose_impl",
      lambda *a, **kw: active.append(kw["dropout_active"]) or choose(*a, **kw),
  )
  attention.attend(q, k, v, seg, scale=1.0, dropout=drop, deterministic=False)
  assert active == [False]


def test_splash_block_must_divide_length():
  with pytest.raises(ValueError, match="640"):
    attention.attend(
        *_inputs(1, 640, 4, 2, 64, lens=(640,)),
        scale=0.125,
        impl="splash",
        block=512,
        interpret=True,
    )


def test_splash_kernel_built_once_per_shape(monkeypatch):
  built, make = [], splash.make_splash_mha_single_device
  monkeypatch.setattr(
      splash,
      "make_splash_mha_single_device",
      lambda *a, **kw: built.append(1) or make(*a, **kw),
  )
  attention.splash_kernel.cache_clear()
  for _ in range(2):
    attention.attend(
        *_inputs(2, 256, 4, 2, 64, lens=(256, 100)),
        scale=0.125,
        impl="splash",
        interpret=True,
    )
  assert len(built) == 1


def test_splash_kernel_cached_across_traces():
  # The families call `attend` under jit, so the kernel is first built in a
  # trace; a cached kernel holding that trace's arrays fails the next trace.
  attention.splash_kernel.cache_clear()
  q, k, v, seg = _inputs(2, 128, 4, 2, 64, lens=(128, 50))
  outs = [
      jax.jit(
          functools.partial(
              attention.attend, scale=0.125, impl="splash", interpret=True
          )
      )(q, k, v, seg)
      for _ in range(2)
  ]
  np.testing.assert_array_equal(*outs)


def test_splash_gets_one_dtype(monkeypatch):
  # A Llama's trained last layer under --llm_mode last --quantification None
  # gives bfloat16 q and v beside a float32 k (llm_mode_test).
  q, k, v, seg = _inputs(2, 128, 4, 2, 64, lens=(128, 77), dtype=jnp.bfloat16)
  k = k.astype(jnp.float32)
  seen, build = [], attention.splash_kernel

  def recording_build(*args):
    kernel = build(*args)
    return lambda q, k, v, **kw: (
        seen.append((q.dtype, k.dtype, v.dtype)) or kernel(q, k, v, **kw)
    )

  monkeypatch.setattr(attention, "splash_kernel", recording_build)
  out = attention.attend(
      q, k, v, seg, scale=0.125, impl="splash", interpret=True
  )
  assert seen == [(jnp.dtype(jnp.float32),) * 3]
  assert out.dtype == jnp.bfloat16
  dense = attention.attend(q, k, v, seg, scale=0.125, impl="dense")
  real = np.asarray(seg, bool)
  o, d = (np.asarray(x, np.float32)[real] for x in (out, dense))
  # Measured: 1 ulp.
  assert np.abs(o - d).max() <= 2 * _ulp(d)


def test_rejects_unknown_arguments():
  q, k, v, seg = _inputs(1, 128, 4, 2, 32, lens=(128,))
  for kw, match in [
      (dict(impl="flash"), "impl 'flash'"),
      (dict(mask="local"), "mask 'local'"),
  ]:
    with pytest.raises(ValueError, match=match):
      attention.attend(q, k, v, seg, scale=1.0, **kw)
  _, k3, v3, _ = _inputs(1, 128, 3, 3, 32, lens=(128,))
  with pytest.raises(ValueError, match="4 query heads cannot share 3"):
    attention.attend(q, k3, v3, seg, scale=1.0)


@pytest.mark.slow
def test_splash_under_shard_map_matches_unsharded():
  for b, (fwd, dq, dk, dv, spec) in _run_with_devices(
      _SHARD_MAP_SCRIPT, devices=4
  ).items():
    assert fwd <= 1e-6 and max(dq, dk, dv) <= 1e-5, b
    assert spec == ["fsdp", None, None, None], b


@pytest.mark.slow
def test_chunked_memory_grows_linearly():
  # Dense attention's grows 4x.
  assert _grad_temp_bytes("chunked", 8192) <= 2.2 * _grad_temp_bytes(
      "chunked", 4096
  )


@pytest.mark.skipif(
    jax.default_backend() != "tpu",
    reason="needs a TPU",
)
@pytest.mark.parametrize(
    "n,kv,h,mask,window",
    [
        (14, 2, 64, "causal", None),
        (28, 4, 128, "causal", None),
        (12, 12, 64, "full", None),
        (12, 12, 64, "full", (64, 64)),
        (12, 12, 64, "causal", (255, 0)),
        (4, 4, 32, "causal", None),
    ],
    ids=[
        "head_dim64",
        "head_dim128",
        "modernbert_global",
        "modernbert_local",
        "gpt_neo_local",
        "pythia_head_dim32",
    ],
)
def test_splash_lowers_on_tpu(n, kv, h, mask, window):
  q, k, v, seg = _inputs(
      2, 2048, n, kv, h, lens=(2048, 1500), dtype=jnp.bfloat16
  )
  kw = dict(scale=h**-0.5, mask=mask, local_window=window)
  (o_s, g_s), (o_d, g_d) = (
      _fwd_grads(i, q, k, v, seg, **kw) for i in ("splash", "dense")
  )
  assert np.abs(o_s - o_d).max() <= 2 * _ulp(o_d)
  assert all(np.abs(a - b).max() <= 4 * _ulp(b) for a, b in zip(g_s, g_d))
