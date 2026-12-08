# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for experiments/sice_tpu/deberta_v2.py that need no torch (CPU).

The encoder's configuration, its frozen-only build, the two forms of the
relative-position terms, padding, a fully padded window and remat; the
strict loading of checkpoints written here (`load_pretrained`; the `.bin`
test needs torch), the parameter counts of deberta-v3-small and the family's
registration. `deberta_v2_hf_parity_test.py` compares it with Hugging Face's
`DebertaV2Model` and PEFT.
"""

from __future__ import annotations

from collections.abc import Mapping
import functools
import json
import pathlib
import re

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np
import pytest
from safetensors import numpy as safetensors_numpy

import sice_testing
from sice_tpu import deberta_v2 as dv2
from sice_tpu import families
from sice_tpu import lora
from sice_tpu import nn_utils
from sice_tpu import precision

# The tiny configuration: DeBERTa-v3's attention with 8 log buckets
# (distances of 4 and more are bucketed) and 32 positions; this module's
# copy.
_TINY = dict(sice_testing.DEBERTA_TINY)
# config.json of microsoft/deberta-v3-small, SICE's DeBERTa checkpoint.
_V3_SMALL = {
    "model_type": "deberta-v2",
    "attention_probs_dropout_prob": 0.1,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "hidden_size": 768,
    "initializer_range": 0.02,
    "intermediate_size": 3072,
    "max_position_embeddings": 512,
    "relative_attention": True,
    "position_buckets": 256,
    "norm_rel_ebd": "layer_norm",
    "share_att_key": True,
    "pos_att_type": "p2c|c2p",
    "layer_norm_eps": 1e-07,
    "max_relative_positions": -1,
    "position_biased_input": False,
    "num_attention_heads": 12,
    "num_hidden_layers": 6,
    "type_vocab_size": 0,
    "vocab_size": 128100,
}


def _redraw(module: nnx.Module) -> None:
  """Re-draws every frozen weight by the tests' rule, from default_rng(0).

  In graph order: matrices (embedding tables and the conv kernel included)
  N(0, 0.2^2), biases N(0, 0.1^2) and LayerNorm scales 1 + N(0, 0.1^2), far
  from the build's N(0, 0.02^2), which makes attention almost uniform.
  """
  rng = np.random.default_rng(0)
  for path, variable in nnx.iter_graph(module):
    if not isinstance(variable, nnx.Param):
      continue
    noise = rng.standard_normal(variable.shape)
    if len(variable.shape) >= 2:
      value = 0.2 * noise
    elif path[-1] == "bias":
      value = 0.1 * noise
    else:
      value = 1.0 + 0.1 * noise
    variable.set_value(jnp.asarray(value, variable.dtype))


def _encoder(
    *, remat: bool = False, relative_impl: str = "shift", **overrides
) -> dv2.DebertaV2Encoder:
  """A float32 encoder of `_TINY | overrides` with re-drawn weights."""
  config = dv2.DebertaV2Config.from_hf_config(_TINY | overrides)
  enc = dv2.DebertaV2Encoder(
      config, rngs=nnx.Rngs(0), remat=remat, relative_impl=relative_impl
  )
  _redraw(enc)
  return enc


def _windows(
    lengths: tuple[int, ...], t: int, pad: int = 0
) -> tuple[jax.Array, jax.Array]:
  """int32 windows of `t` tokens, ids in [1, 128), right-padded with `pad`.

  The real ids depend only on `lengths`, not on `t` or `pad`.
  """
  rng = np.random.default_rng(0)
  ids = np.full((len(lengths), t), pad, np.int32)
  mask = np.zeros((len(lengths), t), np.int32)
  for row, n in enumerate(lengths):
    ids[row, :n] = rng.integers(1, _TINY["vocab_size"], n)
    mask[row, :n] = 1
  return jnp.asarray(ids), jnp.asarray(mask)


@functools.partial(nnx.jit, static_argnums=(3,))
def _apply(enc, ids, mask, deterministic):
  # Jitted: eager JAX compiles every primitive for each new input shape.
  return enc(ids, mask, deterministic=deterministic)


def _out(enc: dv2.DebertaV2Encoder, ids, mask) -> jax.Array:
  """The jitted evaluation output, in the encoder's compute dtype."""
  return _apply(enc, ids, mask, True)


def _train_out(enc: dv2.DebertaV2Encoder, ids, mask) -> jax.Array:
  """The output of one jitted training-mode forward (it draws new masks)."""
  return _apply(enc, ids, mask, False)


@functools.partial(nnx.jit, static_argnums=(3,))
def _grads(enc, ids, mask, deterministic):
  """d sum(out ** 2) / d (every frozen weight), one leaf per `nnx.Param`."""

  def loss(e):
    return jnp.sum(e(ids, mask, deterministic=deterministic) ** 2)

  return jax.tree.leaves(nnx.grad(loss)(enc))


def _frozen(e: nnx.Module) -> dict[tuple[str | int, ...], np.ndarray]:
  """{path: array} of `e`'s frozen weights (plain `nnx.Param` leaves)."""
  return {
      path: np.array(variable[...])
      for path, variable in nnx.iter_graph(e)
      if isinstance(variable, nnx.Param)
      and not isinstance(variable, nnx.LoRAParam)
  }


def _export(enc: dv2.DebertaV2Encoder) -> dict[str, np.ndarray]:
  """The encoder's frozen weights under their canonical checkpoint names.

  Every DeBERTa transform is its own inverse, so a name's transform takes
  its weight back to the checkpoint's layout.
  """
  frozen = _frozen(enc)
  return {
      name: np.ascontiguousarray(target.transform(frozen[target.path]))
      for name, target in dv2.name_table(enc.config).items()
  }


def _write(directory: pathlib.Path, tensors: Mapping[str, np.ndarray]) -> str:
  """Writes `_TINY` as config.json and `tensors`, if any, as model.safetensors.

  Returns:
    The checkpoint directory.
  """
  directory.mkdir(exist_ok=True)
  (directory / "config.json").write_text(json.dumps(_TINY))
  if tensors:
    safetensors_numpy.save_file(
        dict(tensors), str(directory / "model.safetensors")
    )
  return str(directory)


def _load(path: str, **kwargs) -> dv2.DebertaV2Encoder:
  """`load_pretrained` of a checkpoint without adapters, at float32."""
  return dv2.load_pretrained(
      path, lora=None, rngs=nnx.Rngs(5), policy=precision.FP32, **kwargs
  )


def test_config_from_hf():
  c = dv2.DebertaV2Config.from_hf_config(_V3_SMALL)
  assert (
      c.pos_att_type,
      c.norm_rel_ebd,
      c.head_dim,
      c.max_relative,
      c.att_span,
      c.scale_factor,
  ) == (("p2c", "c2p"), ("layer_norm",), 64, 512, 256, 3)
  # The form Hugging Face saves.
  assert (
      dv2.DebertaV2Config.from_hf_config(
          _V3_SMALL | {"pos_att_type": ["p2c", "c2p"]}
      )
      == c
  )
  for empty in (None, "none", "", []):
    config = dv2.DebertaV2Config.from_hf_config(
        _V3_SMALL | {"pos_att_type": empty}
    )
    assert (config.pos_att_type, config.scale_factor) == ((), 1)
  with pytest.raises(ValueError, match="'deberta'"):
    dv2.DebertaV2Config.from_hf_config(_V3_SMALL | {"model_type": "deberta"})
  for change in (
      {"hidden_act": "relu"},
      {"conv_kernel_size": 4},
      {"conv_kernel_size": 3, "conv_act": "relu"},
      {"attention_head_size": 32},
      {"pos_att_type": "p2c|p2p"},
  ):
    with pytest.raises(NotImplementedError):
      dv2.DebertaV2Config.from_hf_config(_V3_SMALL | change)


def test_built_encoder_holds_only_frozen_params():
  enc = dv2.DebertaV2Encoder(
      dv2.DebertaV2Config.from_hf_config(_TINY),
      rngs=nnx.Rngs(0),
      policy=precision.BF16,
  )
  variables = [v for _, v in nnx.iter_graph(enc) if isinstance(v, nnx.Variable)]
  # No adapters and no dropout RNG state: only frozen weights, in bfloat16.
  assert {type(v) for v in variables} == {nnx.Param}
  assert {v.dtype for v in variables} == {jnp.dtype(jnp.bfloat16)}
  out = _out(enc, *_windows((24, 7), 24))
  assert out.shape == (2, 24, 64) and out.dtype == jnp.bfloat16
  assert enc.lora_config is None


@pytest.mark.parametrize(
    "overrides,t",
    [
        ({}, 24),  # Log buckets.
        ({"position_buckets": -1, "max_relative_positions": 8}, 24),  # Clamps.
        ({}, 60),  # A window longer than the 32 positions.
    ],
)
def test_relative_shift_equals_gather(overrides, t):
  ids, mask = _windows((t, 13, 1), t)
  np.testing.assert_allclose(
      _out(_encoder(relative_impl="shift", **overrides), ids, mask),
      _out(_encoder(relative_impl="gather", **overrides), ids, mask),
      atol=1e-6,
      rtol=0,
  )
  with pytest.raises(ValueError, match="'dense'"):
    _encoder(relative_impl="dense")


def test_default_relative_impl_is_shift():
  """The shift form is the default: it is the faster one on a TPU."""
  config = dv2.DebertaV2Config.from_hf_config(_TINY)
  assert dv2.DebertaV2Encoder(config, rngs=nnx.Rngs(0)).relative_impl == "shift"


@pytest.mark.parametrize(
    "relative_impl,atol",
    [
        ("gather", 1e-6),
        # The shift form's [T, 2T - 1] products change their summation order
        # with T: at T = 40 its real tokens move by float32 rounding (2.4e-6
        # at outputs up to |4|, a few ulps; gather moves them by 0.0).
        ("shift", 1e-5),
    ],
)
def test_deberta_padding_invariance(relative_impl, atol):
  enc = _encoder(relative_impl=relative_impl)
  lengths = (24, 13, 1, 7)
  at_24 = _out(enc, *_windows(lengths, 24))
  # More padding, and padding that is not the pad id.
  at_40 = _out(enc, *_windows(lengths, 40, pad=5))
  for row, n in enumerate(lengths):
    np.testing.assert_allclose(
        at_40[row, :n], at_24[row, :n], atol=atol, rtol=0
    )


def test_deberta_fully_padded_window_finite():
  enc = _encoder(conv_kernel_size=3)
  ids, mask = _windows((12, 0), 12)
  out = np.asarray(_out(enc, ids, mask))
  np.testing.assert_allclose(
      out[0], _out(enc, ids[:1], mask[:1])[0], atol=1e-5, rtol=0
  )
  grads = _grads(enc, ids, mask, True)
  assert np.isfinite(out).all() and all(np.isfinite(g).all() for g in grads)


def test_deberta_remat_keeps_outputs_and_gradients():
  ids, mask = _windows((16, 5), 16)
  plain, remat = (_encoder(remat=r, conv_kernel_size=3) for r in (False, True))
  for enc in (plain, remat):
    # The same streams in the same graph order: both draw the same masks.
    nn_utils.attach_dropout_rngs(enc, nnx.Rngs(dropout=1))
  np.testing.assert_allclose(
      _out(remat, ids, mask), _out(plain, ids, mask), atol=1e-6, rtol=0
  )
  for got, want in zip(
      _grads(remat, ids, mask, False),
      _grads(plain, ids, mask, False),
      strict=True,
  ):
    np.testing.assert_allclose(got, want, atol=1e-5, rtol=1e-5)
  # New masks at every call in the rematerialised layers: with the two
  # dropouts outside them (the embeddings' and the conv layer's) off, only
  # theirs can make the outputs differ. deberta_v2_hf_parity_test counts
  # every stream (`hf_parity` needs torch).
  remat.embeddings.dropout.rate = remat.conv.dropout.rate = 0.0
  assert (
      np.abs(_train_out(remat, ids, mask) - _train_out(remat, ids, mask)).max()
      > 1e-3
  )


def test_deberta_loader(tmp_path):
  enc = _encoder()
  # As DeBERTa-v3's checkpoints hold them: under "deberta.", with the
  # position-id buffer, an absolute position table that the configuration
  # does not use and pretraining heads.
  good = {f"deberta.{name}": a for name, a in _export(enc).items()} | {
      "deberta.embeddings.position_ids": np.arange(32, dtype=np.int64)[None],
      "deberta.embeddings.position_embeddings.weight": np.ones(
          (32, 64), np.float32
      ),
      "lm_predictions.lm_head.bias": np.zeros(128, np.float32),
      "mask_predictions.classifier.weight": np.zeros((1, 64), np.float32),
  }
  # As PEFT saves the wrapped model.
  peft = {
      "base_model.model."
      + re.sub(r"\.(query_proj|value_proj)\.", r".\1.base_layer.", name): a
      for name, a in good.items()
  }
  for case, tensors in (("good", good), ("peft", peft)):
    jax.tree.map(
        np.testing.assert_array_equal,
        _frozen(_load(_write(tmp_path / case, tensors))),
        _frozen(enc),
    )
  # The load stops and names the tensor.
  for case, change, named in (
      (
          "unknown",
          {"deberta.encoder.extra.weight": np.ones(3, np.float32)},
          "encoder.extra.weight",
      ),
      (
          "misshaped",
          {
              "deberta.encoder.rel_embeddings.weight": np.ones(
                  (15, 64), np.float32
              )
          },
          "encoder.rel_embeddings.weight",
      ),
      (
          "missing",  # None: dropped.
          {"deberta.encoder.layer.1.output.dense.bias": None},
          "encoder.layer.1.output.dense.bias",
      ),
      (
          "lora",
          {
              "deberta.encoder.layer.0.attention.self.query_proj.lora_A"
              ".weight": np.ones((8, 64), np.float32)
          },
          "lora_A",
      ),
  ):
    with pytest.raises(ValueError, match=re.escape(named)):
      _load(
          _write(
              tmp_path / case,
              {k: v for k, v in (good | change).items() if v is not None},
          )
      )
  with pytest.raises(ValueError, match="shard"):
    _load(str(tmp_path / "good"), shard_weights=True)


def test_deberta_loader_reads_bin(tmp_path):
  torch = pytest.importorskip("torch")
  enc = _encoder()
  _write(tmp_path, {})
  # The real checkpoints' format: float16 tensors in pytorch_model.bin.
  torch.save(
      {
          f"deberta.{name}": torch.from_numpy(a).half()
          for name, a in _export(enc).items()
      },
      tmp_path / "pytorch_model.bin",
  )
  jax.tree.map(
      np.testing.assert_array_equal,
      _frozen(_load(str(tmp_path))),
      {
          path: a.astype(np.float16).astype(np.float32)
          for path, a in _frozen(enc).items()
      },
  )


def test_deberta_v3_small_parameter_counts():
  # DeBERTa-v3-small's parameter counts, without a download: the shapes alone.
  def build():
    enc = dv2.DebertaV2Encoder(
        dv2.DebertaV2Config.from_hf_config(_V3_SMALL), rngs=nnx.Rngs(0)
    )
    lora.attach_training_modules(
        enc, ("query_proj", "value_proj"), lora.LoraConfig(), rngs=nnx.Rngs(1)
    )
    return enc

  enc = nnx.eval_shape(build)
  assert (
      nn_utils.count_params(enc, nnx.All(nnx.Param, nnx.Not(nnx.LoRAParam)))
      == 141_304_320
  )
  assert nn_utils.count_params(enc, nnx.LoRAParam) == 147_456


def test_deberta_family_registered():
  assert families.family_for(
      "deberta-v2", "microsoft/deberta-v3-small"
  ) == families.Family(
      "deberta-v2",
      ("deberta-v2",),
      False,
      ("query_proj", "value_proj"),
      True,
      False,
      "sice_tpu.deberta_v2:load_pretrained",
  )
