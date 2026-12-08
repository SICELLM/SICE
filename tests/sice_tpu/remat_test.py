# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for `--tpu_remat` and window chunking (`model.encode_windows`).

Rematerialised layers and a backbone run on chunks of a batch's windows must
draw fresh dropout masks at every training step and for every chunk, and
keep the layout of the random streams, which checkpoints and resumed runs
read by path. The model is `sice_testing.tiny_model` with a BERT backbone of
2 layers (every dropout rate 0.1), on synthetic plans of one to three of
BERT's windows, on CPU.

Remat changes neither the outputs nor the gradients nor the masks, so the
tests that it happens count the rematerialised computations (`remat2`
equations) in a traced training gradient: one per layer for every family
with `--tpu_remat` (each family's tiny checkpoint, `tiny_hf`), one for the
window chunks in training, whose backward pass runs each chunk's forward
again, and one for a decoder's fusion on chunks of tokens.
"""

from __future__ import annotations

import dataclasses

from flax import nnx
from jax import numpy as jnp
import numpy as np
import pytest
import utilsTrain

import hf_parity
import sice_testing
from sice_tpu import cli
from sice_tpu import data
from sice_tpu import families
from sice_tpu import lora
from sice_tpu import model as model_lib
from sice_tpu import precision
import tiny_hf

_TPU = ["--backend", "tpu"]
# Plans of 2, 3, 1 and 2 of BERT's windows (512 tokens, stride 409), twice:
# the first n // 2 plans hold n windows for n = 8 and 16.
_LENGTHS = (600, 1000, 300, 700) * 2
_DS = sice_testing.make_dataset(_LENGTHS, [2] * len(_LENGTHS))
# {path: int}, the position (`nnx.RngCount`) of each of a module's streams.
_counts = hf_parity.rng_counts
# The primitive of `nnx.remat` (`jax.checkpoint`) in a jaxpr, in JAX 0.11.2.
_REMAT = "remat2"
# The model types of every family the TPU path implements.
_MODEL_TYPES = tuple(t for f in families.FAMILIES for t in f.model_types)


def _remats(module, fn):
  """The rematerialised computations in the jaxpr of `fn(module)`."""
  return len(sice_testing.equations(sice_testing.traced(module, fn), _REMAT))


def _training_gradient(*inputs, **keyword_inputs):
  """`m -> the LoRA gradient of sum(m(*inputs, **keyword_inputs))`, training."""

  def gradient(module):
    return nnx.grad(
        lambda m: jnp.sum(m(*inputs, **keyword_inputs, deterministic=False)),
        argnums=nnx.DiffState(0, nnx.LoRAParam),
    )(module)

  return gradient


def _model(remat=False, window_chunk=None):
  """The tiny model with a backbone of 2 layers, built from fixed seeds."""
  # Without a chunk, built as the model was before chunks existed.
  chunk = {} if window_chunk is None else {"window_chunk": window_chunk}
  return sice_testing.tiny_model(_DS, num_layers=2, remat=remat, **chunk)


def _inputs(n):
  """The `MODEL_INPUT_KEYS` of an eval batch of n windows, all real."""
  (batch,) = data.eval_batches(
      _DS, np.arange(n // 2), batch_size=n // 2, window_bucket=n
  )
  assert batch["window_valid"].shape == (n,) and batch["window_valid"].all()
  return {k: batch[k] for k in data.MODEL_INPUT_KEYS}


class _ChunkSum(nnx.Module):
  """A backbone stand-in: every window gets the sum of its chunk's ids."""

  def __call__(self, input_ids, attention_mask, *, deterministic):
    del attention_mask, deterministic
    total = jnp.sum(input_ids, axis=0, keepdims=True, dtype=jnp.float32)
    return jnp.broadcast_to(total, input_ids.shape)[..., None]


def test_tpu_remat_flag(tiny_ds, run_main_argv, monkeypatch):
  def remat(*extra):
    args = utilsTrain.parse_args(run_main_argv + _TPU + list(extra))
    return cli.config_from_args(args, tiny_ds).remat

  assert (
      remat(),
      remat("--tpu_remat", "on"),
      remat("--tpu_remat", "off"),
  ) == (False, True, False)  # auto: BERT's Family.remat
  monkeypatch.setattr(
      families,
      "family_of",
      lambda name: dataclasses.replace(families.FAMILIES[0], remat=True),
  )
  assert (remat(), remat("--tpu_remat", "off")) == (True, False)


@pytest.mark.slow
@pytest.mark.parametrize("model_type", _MODEL_TYPES)
def test_remat_wraps_every_layer(model_type, tmp_path_factory):
  # With remat, the traced gradient holds one rematerialised computation per
  # layer, without it none: outputs, gradients and masks are the same either
  # way, so only the program shows that remat happens. Three layers, but
  # GPT-Neo's two of its `attention_layers`; ALBERT's one shared layer runs
  # at each of its three depths.
  layers = 2 if model_type == "gpt_neo" else 3
  overrides = {} if model_type == "gpt_neo" else {"num_hidden_layers": layers}
  path = tiny_hf.make_checkpoint(
      model_type, tmp_path_factory.mktemp("ckpt"), overrides=overrides
  )
  ids = np.full((2, 16), 5, np.int32)
  ids[:, 0] = 2
  mask = np.ones((2, 16), np.int32)
  mask[1, 10:] = 0
  for remat, want in ((False, 0), (True, layers)):
    encoder = families.load_backbone(
        str(path),
        lora=lora.LoraConfig(),
        rngs=nnx.Rngs(0),
        policy=precision.FP32,
        remat=remat,
    )
    assert _remats(encoder, _training_gradient(ids, mask)) == want, f"{remat=}"


def test_remat_draws_new_dropout_masks_each_step():
  model, inputs = _model(remat=True), _inputs(8)
  step = nnx.jit(
      lambda m, i: nnx.value_and_grad(
          lambda m: jnp.sum(m(**i, deterministic=False)),
          argnums=nnx.DiffState(0, nnx.LoRAParam),
      )(m)[0]
  )
  c0 = _counts(model)
  first = float(step(model, inputs))
  c1 = _counts(model)
  second = float(step(model, inputs))
  c2 = _counts(model)
  assert first != second
  d1, d2 = ({p: b[p] - a[p] for p in c0} for a, b in ((c0, c1), (c1, c2)))
  assert d1 == d2 and all(
      d1[p] == 1 for p in d1 if p.startswith(("encoder/", "fusion/"))
  )
  evaluate = nnx.jit(lambda m, i: m(**i, deterministic=True))
  np.testing.assert_array_equal(
      evaluate(model, inputs), evaluate(model, inputs)
  )


def test_window_chunks_match_unchunked_in_evaluation():
  embed = nnx.jit(lambda m, i: m.embed(**i, deterministic=True))
  chunked = _model(window_chunk=4)
  before = _counts(chunked)
  np.testing.assert_allclose(
      embed(chunked, _inputs(16)),
      embed(_model(), _inputs(16)),
      rtol=0,
      atol=1e-6,
  )
  # Evaluation splits no stream: nnx.split_rngs draws a key (count + 1) even
  # when no dropout runs.
  assert _counts(chunked) == before


def test_window_chunk_must_divide_the_windows():
  # The model's chunk reaches `encode_windows`, which refuses one that does
  # not divide the batch's windows.
  with pytest.raises(ValueError, match="window_chunk=3 must divide the 16"):
    _model(window_chunk=3).embed(**_inputs(16), deterministic=True)


def test_chunk_k_holds_every_nth_window():
  # Windows 0..11 (ids equal to the index) in chunks of 3: n = 4 chunks and
  # chunk k = {k, k + 4, k + 8}, so a window axis split over devices in
  # blocks splits every chunk over them; outputs return in window order.
  ids = np.repeat(np.arange(12, dtype=np.int32)[:, None], 2, axis=1)
  hidden = model_lib.encode_windows(
      _ChunkSum(), ids, np.ones_like(ids), deterministic=True, window_chunk=3
  )
  want = [sum(range(w % 4, 12, 4)) for w in range(12)]
  np.testing.assert_array_equal(np.asarray(hidden)[:, :, 0], np.c_[want, want])


# Decoders run chunks with remat on.
@pytest.mark.parametrize("remat", [False, True])
def test_window_chunks_draw_distinct_masks(remat):
  # 16 copies of one window, chunks of 4.
  ids, mask = (
      np.tile(_inputs(16)[k][:1], (16, 1))
      for k in ("input_ids", "attention_mask")
  )
  run = nnx.jit(
      lambda e, i, m: model_lib.encode_windows(
          e, i, m, deterministic=False, window_chunk=4
      )
  )
  encoder = _model(remat=remat, window_chunk=4).encoder
  first = np.asarray(run(encoder, ids, mask))
  second = np.asarray(run(encoder, ids, mask))
  assert len({w.tobytes() for w in first}) == 16
  assert not np.array_equal(first, second)


def test_window_chunks_are_rematerialised_in_training():
  # The backward pass keeps the chunks' inputs and runs each chunk's forward
  # again, so chunks bound the backbone's memory in training even when its
  # layers are not rematerialised (here): one remat, of the scanned chunk.
  model, inputs = _model(window_chunk=4), _inputs(16)
  assert _remats(model, _training_gradient(**inputs)) == 1
  assert _remats(model, lambda m: m(**inputs, deterministic=True)) == 0


def test_fusion_chunks_are_rematerialised():
  # A decoder's fusion runs on chunks of tokens (`model.fused_token_sums`),
  # each rematerialised, so that the backward pass holds one chunk's
  # activations at a time: one remat, of the scanned chunk (the backbone's
  # layers are not rematerialised and its windows not chunked here).
  model = sice_testing.tiny_model(_DS, num_layers=2, mean_pool=True)
  assert _remats(model, _training_gradient(**_inputs(8))) == 1


# Checkpoints and resumed runs read the RNG counts by path.
@pytest.mark.parametrize("remat", [False, True])
def test_window_chunk_keeps_rng_state_layout(remat):
  model, inputs = _model(remat=remat, window_chunk=4), _inputs(16)

  def layout():
    state = nnx.to_flat_state(nnx.state(model, nnx.RngState))
    return [(p, v[...].shape) for p, v in state]

  before = layout()
  nnx.jit(
      lambda m, i: nnx.grad(
          lambda m: jnp.sum(m(**i, deterministic=False)),
          argnums=nnx.DiffState(0, nnx.LoRAParam),
      )(m)
  )(model, inputs)
  assert layout() == before
