# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Attention for the long-window families: splash on a TPU, chunked or dense.

Qwen2, Llama, GPT-Neo, GPT-NeoX, OPT and ModernBERT attend through `attend`;
the 512-token encoders (the BERT family, MobileBERT, DeBERTa) keep their own
attention. `attend` takes queries [B, T, N, H] and keys and values
[B, T, K, H]: grouped-query attention, query head n reading key-value head
n // (N // K), as HF's `repeat_kv`. Segment ids [B, T] mark the real tokens
(1) and the padding (0), and a token attends only where the ids are equal, and
where the static mask allows: `causal` or `full`, AND-ed with an optional band
(left, right) that keeps q - left <= kv <= q + right. GPT-Neo's local layers
are `causal` with the band (window_size - 1, 0), ModernBERT's are `full` with
(w // 2, w // 2). Every row keeps its diagonal, so padded rows, which attend
to padding only, stay finite in the forward and the backward pass. Logits and
softmax are float32 on every path; the output has the dtype of v.

Three implementations compute it:

* `splash`: JAX's Pallas splash-attention kernel, which keeps no [T, S]
  buffer. It runs on a TPU (on a CPU only in interpret mode, for tests), at
  lengths that are multiples of 128 and of its block. Padding goes through the
  kernel's segment ids; the kernel is built once per shape (`splash_kernel`).
  It gets q, k and v in one dtype, their common type. A kernel runs on one
  device's sequences: with a multi-device mesh, the call goes inside
  `jax.shard_map` over the mesh's `fsdp` axis.
* `chunked`: pure JAX, the queries in chunks under `jax.lax.map`, each
  chunk's logits recomputed in the backward pass (`jax.checkpoint`), so that
  memory grows linearly with the length. The portable long-window path.
* `dense`: pure JAX, the probabilities [B, N, T, S] in HF's layout; the only
  implementation with attention dropout, and quadratic in memory.

`impl="auto"` picks one by `choose_impl`: splash on a TPU when no dropout is
active and the length fits its blocks; else dense with active dropout or up
to 1024 tokens; else chunked.
"""

from __future__ import annotations

import functools

from flax import nnx
import jax
from jax import numpy as jnp
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as splash
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as mask_lib
from jax.sharding import PartitionSpec as P
import numpy as np

from sice_tpu import runtime

_IMPLS = ("auto", "splash", "chunked", "dense")
_MASKS = ("causal", "full")
# Splash's blocks are multiples of 128, its kernels' lane count, even in
# interpret mode.
_SPLASH_LANES = 128
# The longest sequence `impl="auto"` gives dense attention off a TPU.
_DENSE_MAX_LENGTH = 1024


def _check_choice(name: str, value: str, choices: tuple[str, ...]) -> None:
  if value not in choices:
    raise ValueError(
        f"Unknown attention {name} {value!r}; expected one of {choices}."
    )


def _check_heads(num_heads: int, num_kv_heads: int) -> None:
  if num_heads % num_kv_heads:
    raise ValueError(
        f"{num_heads} query heads cannot share {num_kv_heads} key-value"
        " heads: the query heads must be a multiple of them."
    )


def _splash_fits(length: int, block: int) -> bool:
  """Whether splash runs at `length`: a multiple of 128 and of its block."""
  return length % _SPLASH_LANES == 0 and length % min(block, length) == 0


def choose_impl(
    length: int, *, dropout_active: bool, backend: str, block: int = 512
) -> str:
  """The implementation `attend(impl="auto")` runs.

  Args:
    length: T, the sequence length.
    dropout_active: Whether attention dropout is active; only dense
      attention applies it.
    backend: The JAX backend (`attend` passes `jax.default_backend()`).
    block: Splash's block size; it runs with min(block, length).

  Returns:
    "splash" on a TPU, without active dropout, when `length` is a multiple of
    128 and of min(`block`, `length`); else "dense" with active dropout or up
    to 1024 tokens; else "chunked". Off a TPU, never "splash".
  """
  if backend == "tpu" and not dropout_active and _splash_fits(length, block):
    return "splash"
  if dropout_active or length <= _DENSE_MAX_LENGTH:
    return "dense"
  return "chunked"


def _static_rule(
    q_pos: np.ndarray | jax.Array,
    kv_pos: np.ndarray | jax.Array,
    mask: str,
    local_window: tuple[int, int] | None,
) -> np.ndarray | jax.Array | None:
  """Where query positions may attend key positions, before segment ids.

  Args:
    q_pos: Query positions, a NumPy or JAX integer array.
    kv_pos: Key positions, an array of the same kind that broadcasts with
      `q_pos` (e.g. [R, 1] and [1, S]).
    mask: "causal" (kv <= q) or "full".
    local_window: None, or the band (left, right): q - left <= kv <= q +
      right, AND-ed with the mask.

  Returns:
    The broadcast bool array; None for "full" without a band (every pair).
  """
  keep = kv_pos <= q_pos if mask == "causal" else None
  if local_window is not None:
    left, right = local_window
    band = (q_pos - left <= kv_pos) & (kv_pos <= q_pos + right)
    keep = band if keep is None else keep & band
  return keep


def static_mask(
    length: int, mask: str, local_window: tuple[int, int] | None
) -> np.ndarray:
  """The static mask of dense attention, before segment ids.

  Chunked attention computes the same rule per chunk of queries, without the
  [T, T] array.

  Args:
    length: T.
    mask: "causal" or "full".
    local_window: None, or the band (left, right): q - left <= kv <= q +
      right.

  Returns:
    bool [T, T]: True where query q (row) may attend key kv (column).

  Raises:
    ValueError: For another `mask`.
  """
  _check_choice("mask", mask, _MASKS)
  pos = np.arange(length)
  keep = _static_rule(pos[:, None], pos[None, :], mask, local_window)
  return np.ones((length, length), bool) if keep is None else keep


def splash_mask(
    length: int, mask: str, local_window: tuple[int, int] | None
) -> mask_lib.Mask:
  """`static_mask` as one head's splash mask.

  A causal band is splash's `LocalMask` without its right side: the band
  (left, right) AND kv <= q keeps q - left <= kv <= q.

  Args:
    length: T.
    mask: "causal" or "full".
    local_window: None, or the band (left, right).

  Returns:
    `CausalMask` or `FullMask` of shape (T, T); with a band, `LocalMask((T,
    T), (left, right), 0)` for "full" and `LocalMask((T, T), (left, 0), 0)`
    for "causal".

  Raises:
    ValueError: For another `mask`.
  """
  _check_choice("mask", mask, _MASKS)
  shape = (length, length)
  if local_window is not None:
    left, right = local_window
    if mask == "causal":
      right = 0
    return mask_lib.LocalMask(shape, (left, right), 0)
  if mask == "causal":
    return mask_lib.CausalMask(shape)
  return mask_lib.FullMask(shape)


@functools.lru_cache(maxsize=None)
def splash_kernel(
    length: int,
    num_heads: int,
    num_kv_heads: int,
    mask: str,
    local_window: tuple[int, int] | None,
    block: int,
    interpret: bool,
) -> splash.SplashAttentionKernel:
  """The splash kernel of one attention shape, built once per process.

  Building it processes the mask on the host (seconds at 32768 tokens), so
  it is cached instead of rebuilt in every layer and trace.

  Args:
    length: T, a multiple of 128 and of min(`block`, T).
    num_heads: N, the query heads: one copy of `splash_mask` each.
    num_kv_heads: K, the key-value heads of the calls (N % K == 0); the
      kernel reads them from k and v.
    mask: "causal" or "full".
    local_window: None, or the band (left, right).
    block: Every block size of the kernel is min(`block`, T).
    interpret: Run through the Pallas interpreter (CPU tests).

  Returns:
    A kernel for one sequence: q [N, T, H], k and v [K, T, H] and their
    segment ids.

  Raises:
    ValueError: If N is not a multiple of K, or for another `mask`.
  """
  _check_heads(num_heads, num_kv_heads)
  size = min(block, length)
  sizes = splash.BlockSizes(
      block_q=size,
      block_kv=size,
      block_kv_compute=size,
      block_q_dkv=size,
      block_kv_dkv=size,
      block_kv_dkv_compute=size,
      block_q_dq=size,
      block_kv_dq=size,
  )
  heads = mask_lib.MultiHeadMask(
      [splash_mask(length, mask, local_window)] * num_heads
  )
  # The kernel holds its mask's block tables as arrays. Built in a trace (the
  # first call is usually under jit), they would be that trace's tracers, and
  # every later trace would fail on the cached kernel.
  with jax.ensure_compile_time_eval():
    return splash.make_splash_mha_single_device(
        heads, block_sizes=sizes, interpret=interpret
    )


def _attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    allowed: jax.Array,
    *,
    scale: float,
    dropout: nnx.Dropout | None = None,
) -> jax.Array:
  """Attention of queries to every key: dense, and one chunk of `chunked`.

  Args:
    q: [B, R, N, H] queries.
    k: [B, S, K, H] keys.
    v: [B, S, K, H] values.
    allowed: bool [B, R, S], where a query may attend a key.
    scale: Multiplies the float32 logits.
    dropout: Applied, in training mode, to the probabilities [B, N, R, S]
      (HF's layout), if given.

  Returns:
    [B, R, N, H] in the dtype of v.
  """
  b, r, n, h = q.shape
  kv_heads = k.shape[2]
  groups = n // kv_heads
  # Query head n = kv * groups + g reads key-value head kv, as `repeat_kv`.
  q = q.reshape(b, r, kv_heads, groups, h)
  logits = jnp.einsum(
      "brkgh,bskh->bkgrs", q, k, preferred_element_type=jnp.float32
  )
  logits = logits.reshape(b, n, r, -1) * scale
  logits = jnp.where(allowed[:, None], logits, jnp.finfo(jnp.float32).min)
  probs = jax.nn.softmax(logits, axis=-1).astype(v.dtype)
  if dropout is not None:
    probs = dropout(probs, deterministic=False)
  probs = probs.reshape(b, kv_heads, groups, r, -1)
  out = jnp.einsum("bkgrs,bskh->brkgh", probs, v)
  return out.reshape(b, r, n, h)


def _dense(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array,
    *,
    scale: float,
    mask: str,
    local_window: tuple[int, int] | None,
    dropout: nnx.Dropout | None,
) -> jax.Array:
  """Dense attention; `attend` has the arguments (`dropout` only if active)."""
  same = segment_ids[:, :, None] == segment_ids[:, None, :]
  allowed = jnp.logical_and(static_mask(q.shape[1], mask, local_window), same)
  return _attention(q, k, v, allowed, scale=scale, dropout=dropout)


def _chunked(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array,
    *,
    scale: float,
    mask: str,
    local_window: tuple[int, int] | None,
    chunk: int,
) -> jax.Array:
  """Dense attention per chunk of queries; `attend` has the arguments."""
  b, length, n, h = q.shape
  size = min(chunk, length)
  count = -(-length // size)
  pad = count * size - length
  # [count, B, size, ...]: the last chunk's padded rows are dropped below.
  q_chunks = jnp.pad(q, ((0, 0), (0, pad), (0, 0), (0, 0)))
  q_chunks = q_chunks.reshape(b, count, size, n, h).swapaxes(0, 1)
  ids_chunks = jnp.pad(segment_ids, ((0, 0), (0, pad)))
  ids_chunks = ids_chunks.reshape(b, count, size).swapaxes(0, 1)
  kv_pos = jnp.arange(length)

  @jax.checkpoint
  def one_chunk(args):
    q_chunk, ids_chunk, start = args
    allowed = ids_chunk[:, :, None] == segment_ids[:, None, :]
    q_pos = start + jnp.arange(size)
    keep = _static_rule(q_pos[:, None], kv_pos[None, :], mask, local_window)
    if keep is not None:
      allowed = allowed & keep
    return _attention(q_chunk, k, v, allowed, scale=scale)

  out = jax.lax.map(one_chunk, (q_chunks, ids_chunks, jnp.arange(count) * size))
  return out.swapaxes(0, 1).reshape(b, count * size, n, h)[:, :length]


def _splash(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array,
    *,
    scale: float,
    mask: str,
    local_window: tuple[int, int] | None,
    block: int,
    mesh: jax.sharding.Mesh | None,
    interpret: bool,
) -> jax.Array:
  """Splash attention; `attend` has the arguments.

  The kernel gets q, k and v in one dtype, their common type
  (`jnp.result_type`); the output has the dtype of v. One dtype is left as
  it is. Mixed dtypes are cast up: a Llama's trained last layer under
  `--llm_mode last --quantification None` gives bfloat16 q and v beside a
  float32 k, so the kernel computes in float32, as the float32 logits of
  dense and chunked attention do, and returns bfloat16.
  """
  length, num_heads, num_kv_heads = q.shape[1], q.shape[2], k.shape[2]
  out_dtype = v.dtype
  dtype = jnp.result_type(q, k, v)
  q, k, v = (x.astype(dtype) for x in (q, k, v))

  def on_device(q, k, v, segment_ids):
    kernel = splash_kernel(
        length, num_heads, num_kv_heads, mask, local_window, block, interpret
    )

    def one_sequence(q, k, v, ids):
      return kernel(q, k, v, segment_ids=splash.SegmentIds(q=ids, kv=ids))

    def heads_first(x):  # [B, T, heads, H] <-> [B, heads, T, H]
      return jnp.swapaxes(x, 1, 2)

    # The kernel does not scale the logits.
    out = jax.vmap(one_sequence)(
        heads_first(q * scale), heads_first(k), heads_first(v), segment_ids
    )
    return heads_first(out).astype(v.dtype)

  if mesh is None or mesh.size == 1:
    result = on_device(q, k, v, segment_ids)
  else:
    shards = mesh.shape[runtime.DATA_AXIS]
    if q.shape[0] % shards:
      raise ValueError(
          f"Splash attention splits the batch over the mesh's"
          f" {runtime.DATA_AXIS!r} axis: {q.shape[0]} sequences are not a"
          f" multiple of its {shards} devices."
      )
    batch = P(runtime.DATA_AXIS, None, None, None)
    result = jax.shard_map(
        on_device,
        mesh=mesh,
        in_specs=(batch,) * 3 + (P(runtime.DATA_AXIS, None),),
        out_specs=batch,
        check_vma=False,
    )(q, k, v, segment_ids)
  return result.astype(out_dtype)


def attend(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array,
    *,
    scale: float,
    mask: str = "causal",
    local_window: tuple[int, int] | None = None,
    dropout: nnx.Dropout | None = None,
    deterministic: bool = True,
    impl: str = "auto",
    block: int = 512,
    chunk: int = 512,
    mesh: jax.sharding.Mesh | None = None,
    interpret: bool = False,
) -> jax.Array:
  """Self-attention of the long-window families; see the module docstring.

  Args:
    q: [B, T, N, H] queries.
    k: [B, T, K, H] keys, N % K == 0.
    v: [B, T, K, H] values.
    segment_ids: int32 [B, T], 1 for real tokens and 0 for padding; a token
      attends where the ids are equal.
    scale: Multiplies the logits (splash: q); HF's `scaling`.
    mask: "causal" or "full".
    local_window: None, or the band (left, right): q - left <= kv <= q +
      right, AND-ed with `mask`.
    dropout: HF's attention dropout on the probabilities. It is active when
      its rate is above 0 and `deterministic` is False, and then needs dense
      attention.
    deterministic: True in evaluation: no dropout.
    impl: "auto" (`choose_impl` with `jax.default_backend()`), "splash",
      "chunked" or "dense".
    block: Splash's block size; its kernel runs with min(block, T).
    chunk: The queries per chunk of chunked attention.
    mesh: The run's device mesh (`runtime.make_mesh`). With more than one
      device, splash runs per device under `jax.shard_map`, the batch split
      over its `fsdp` axis; the other implementations are left to XLA.
    interpret: Run splash through the Pallas interpreter (CPU tests).

  Returns:
    [B, T, N, H] in the dtype of v.

  Raises:
    ValueError: For an unknown `impl` or `mask`; if N is not a multiple of K;
      for active dropout with `impl` "splash" or "chunked"; for "splash" at a
      length that is not a multiple of 128 and of min(`block`, T); and if
      splash runs under `shard_map` with B not a multiple of the `fsdp` axis.
  """
  _check_choice("impl", impl, _IMPLS)
  _check_choice("mask", mask, _MASKS)
  _check_heads(q.shape[2], k.shape[2])
  length = q.shape[1]
  dropout_active = (
      dropout is not None and dropout.rate > 0 and not deterministic
  )
  if impl == "auto":
    impl = choose_impl(
        length,
        dropout_active=dropout_active,
        backend=jax.default_backend(),
        block=block,
    )
  elif dropout_active and impl != "dense":
    raise ValueError(
        f"impl={impl!r} has no attention dropout: active dropout (rate"
        f" {dropout.rate}) runs with impl='dense' or 'auto'."
    )
  if impl == "splash":
    if not _splash_fits(length, block):
      raise ValueError(
          f"impl='splash' needs a length that is a multiple of"
          f" {_SPLASH_LANES} and of its block min(block, length): length"
          f" {length}, block {block}."
      )
    return _splash(
        q,
        k,
        v,
        segment_ids,
        scale=scale,
        mask=mask,
        local_window=local_window,
        block=block,
        mesh=mesh,
        interpret=interpret,
    )
  if impl == "chunked":
    return _chunked(
        q,
        k,
        v,
        segment_ids,
        scale=scale,
        mask=mask,
        local_window=local_window,
        chunk=chunk,
    )
  return _dense(
      q,
      k,
      v,
      segment_ids,
      scale=scale,
      mask=mask,
      local_window=local_window,
      dropout=dropout if dropout_active else None,
  )
