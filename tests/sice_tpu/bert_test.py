# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for experiments/sice_tpu/bert.py (CPU, no network).

The backbone is compared with Hugging Face's `BertModel` and PEFT's LoRA on a
tiny checkpoint (`tiny_hf`) through the `hf_parity` helpers, which use torch.
"""

from __future__ import annotations

import collections
from collections.abc import Callable
import functools
import json
import os
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax import serialization
from huggingface_hub import errors as hf_errors
import jax
from jax import numpy as jnp
import numpy as np
import pytest
from safetensors import numpy as safetensors_numpy

import hf_parity
import sice_testing
from sice_tpu import bert
from sice_tpu import loader
from sice_tpu import lora
from sice_tpu import nn_utils
from sice_tpu import precision
import tiny_hf

_FROZEN = nnx.All(nnx.Param, nnx.Not(nnx.LoRAParam))


@functools.partial(nnx.jit, static_argnums=(3,))
def _apply(encoder, ids, mask, deterministic):
  # Jitted: eager JAX compiles every primitive for each new input shape.
  return encoder(ids, mask, deterministic=deterministic)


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
        kwargs["deterministic"],
    ))
    return original(self, inputs, **kwargs)

  def run(state):
    copy = nnx.merge(graphdef, state)
    for path, node in nnx.iter_graph(copy):
      if isinstance(node, nnx.Dropout):
        paths[id(node)] = ".".join(map(str, path))
    return forward(copy, deterministic)

  with mock.patch.object(nnx.Dropout, "__call__", record):
    jax.eval_shape(run, state)
  return dict(calls)


_TINY_HF_CONFIG = {
    "model_type": "bert",
    "vocab_size": 97,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "intermediate_size": 64,
    "max_position_embeddings": 40,
    "type_vocab_size": 2,
    "layer_norm_eps": 1e-12,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "attention_probs_dropout_prob": 0.1,
    "pad_token_id": 0,
}

# config.json fields of the paper backbones (all three: vocab 30522, 512
# positions, 2 token types, eps 1e-12, gelu, dropout 0.1).
_PAPER_HF_CONFIGS = {
    "bert2": dict(
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=1024,
    ),
    "sentbert": dict(
        hidden_size=384,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=1536,
    ),
    "bert4": dict(
        hidden_size=768,
        num_hidden_layers=4,
        num_attention_heads=12,
        intermediate_size=3072,
    ),
}
# Trainable LoRA parameters of the paper runs (PEFT, q/v, rank 8) and frozen
# parameters of HF `BertModel` without the pooler.
_PAPER_LORA_PARAMS = {"bert2": 16_384, "sentbert": 147_456, "bert4": 98_304}
_PAPER_FROZEN_PARAMS = {
    "bert2": 9_525_248,
    "sentbert": 33_212_160,
    "bert4": 52_188_672,
}


def _paper_hf_config(name: str) -> dict[str, object]:
  return {
      "model_type": "bert",
      "vocab_size": 30522,
      "max_position_embeddings": 512,
      "type_vocab_size": 2,
      "layer_norm_eps": 1e-12,
      "hidden_act": "gelu",
      "hidden_dropout_prob": 0.1,
      "attention_probs_dropout_prob": 0.1,
      **_PAPER_HF_CONFIGS[name],
  }


_encoder = sice_testing.bert_encoder


def _tiny_config(**overrides) -> bert.BertConfig:
  config = bert.BertConfig.from_hf_config(_TINY_HF_CONFIG)
  return bert.BertConfig(**{**config.__dict__, **overrides})


def _windows(
    lengths: list[int], seq_len: int, seed: int = 0
) -> tuple[jax.Array, jax.Array]:
  """Random token windows right-padded with id 0 to `seq_len`."""
  rng = np.random.default_rng(seed)
  ids = np.zeros((len(lengths), seq_len), np.int32)
  mask = np.zeros((len(lengths), seq_len), np.int32)
  for row, n in enumerate(lengths):
    ids[row, :n] = rng.integers(1, _TINY_HF_CONFIG["vocab_size"], n)
    mask[row, :n] = 1
  return jnp.asarray(ids), jnp.asarray(mask)


def _randomize_lora(encoder: bert.BertEncoder, seed: int = 0) -> None:
  rng = np.random.default_rng(seed)
  for layer in encoder.layers:
    for linear in (layer.query, layer.value):
      linear.lora_a[...] = jnp.asarray(
          rng.uniform(-0.2, 0.2, linear.lora_a.shape), jnp.float32
      )
      linear.lora_b[...] = jnp.asarray(
          rng.normal(0.0, 0.2, linear.lora_b.shape), jnp.float32
      )


def _write_checkpoint(
    directory: str, weights: dict[str, np.ndarray], fmt: str
) -> None:
  """Writes config.json plus a HF-style checkpoint with unused extras."""
  with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as f:
    json.dump(_TINY_HF_CONFIG, f)
  d = _TINY_HF_CONFIG["hidden_size"]
  pooler = {
      "pooler.dense.weight": np.ones((d, d), np.float32),
      "pooler.dense.bias": np.ones((d,), np.float32),
  }
  if fmt == "safetensors":
    # Pretraining-style names: `bert.` prefix, heads and id buffers.
    tensors = {f"bert.{k}": v for k, v in {**weights, **pooler}.items()}
    tensors["cls.predictions.bias"] = np.zeros((7,), np.float32)
    tensors["bert.embeddings.position_ids"] = np.arange(40)[None]
    safetensors_numpy.save_file(
        tensors, os.path.join(directory, "model.safetensors")
    )
  else:
    tree = hf_parity.flax_tree({**weights, **pooler})
    with open(os.path.join(directory, "flax_model.msgpack"), "wb") as f:
      f.write(serialization.msgpack_serialize(tree))


class BertConfigTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("bert2", "bert2", 256, 2, 4, 1024),
      ("sentbert", "sentbert", 384, 12, 12, 1536),
      ("bert4", "bert4", 768, 4, 12, 3072),
  )
  def test_from_hf_config_paper_backbones(
      self, name, hidden, layers, heads, ffn
  ):
    config = bert.BertConfig.from_hf_config(_paper_hf_config(name))
    self.assertEqual(
        config,
        bert.BertConfig(
            vocab_size=30522,
            hidden_size=hidden,
            num_layers=layers,
            num_heads=heads,
            intermediate_size=ffn,
        ),
    )
    self.assertEqual(config.head_dim, hidden // heads)

  @parameterized.named_parameters(
      ("tanh_gelu", {"hidden_act": "gelu_new"}, NotImplementedError),
      (
          "relative_positions",
          {"position_embedding_type": "relative_key"},
          NotImplementedError,
      ),
      ("decoder", {"is_decoder": True}, NotImplementedError),
      ("not_bert", {"model_type": "xlm-roberta"}, ValueError),
  )
  def test_from_hf_config_rejects_unsupported(self, overrides, error):
    with self.assertRaises(error):
      bert.BertConfig.from_hf_config({**_TINY_HF_CONFIG, **overrides})

  def test_lora_config_defaults_are_the_paper_values(self):
    config = bert.LoraConfig()
    self.assertIs(bert.LoraConfig, lora.LoraConfig)
    self.assertEqual(
        (config.rank, config.alpha, config.dropout), (8, 32.0, 0.1)
    )
    self.assertEqual(config.scaling, 4.0)


class BertEncoderTest(parameterized.TestCase):

  def test_output_shape_and_dtype(self):
    encoder = _encoder(_tiny_config(), bert.LoraConfig(), rngs=nnx.Rngs(0))
    ids, mask = _windows([24, 7, 1], seq_len=24)
    out = _apply(encoder, ids, mask, True)
    self.assertEqual(out.shape, (3, 24, 32))
    self.assertEqual(out.dtype, jnp.float32)
    self.assertTrue(np.all(np.isfinite(out)))

  def test_frozen_weights_are_param_and_adapters_lora_param(self):
    encoder = _encoder(_tiny_config(), bert.LoraConfig(), rngs=nnx.Rngs(0))
    lora_paths, frozen_types = [], set()
    for path, variable in nnx.iter_graph(encoder):
      if not isinstance(variable, nnx.Param):
        continue
      if isinstance(variable, nnx.LoRAParam):
        self.assertIs(type(variable), nnx.LoRAParam)
        lora_paths.append(".".join(map(str, path)))
      else:
        frozen_types.add(type(variable))
    self.assertEqual(frozen_types, {nnx.Param})
    self.assertCountEqual(
        lora_paths,
        [
            f"layers.{i}.{name}.lora_{ab}"
            for i in range(2)
            for name in ("query", "value")
            for ab in ("a", "b")
        ],
    )
    # No fully trained (TrainableParam) weights inside the backbone.
    self.assertEqual(nn_utils.count_params(encoder, nn_utils.TrainableParam), 0)

  @parameterized.named_parameters(
      ("bert2", "bert2"), ("sentbert", "sentbert"), ("bert4", "bert4")
  )
  def test_paper_backbone_parameter_counts(self, name):
    config = bert.BertConfig.from_hf_config(_paper_hf_config(name))
    encoder = nnx.eval_shape(
        lambda: _encoder(config, bert.LoraConfig(), rngs=nnx.Rngs(0))
    )
    self.assertEqual(
        nn_utils.count_params(encoder, nnx.LoRAParam), _PAPER_LORA_PARAMS[name]
    )
    self.assertEqual(
        nn_utils.count_params(encoder, _FROZEN), _PAPER_FROZEN_PARAMS[name]
    )

  def test_lora_initialisation(self):
    encoder = _encoder(_tiny_config(), bert.LoraConfig(), rngs=nnx.Rngs(0))
    bound = 1.0 / np.sqrt(32)
    a_values = []
    for layer in encoder.layers:
      for linear in (layer.query, layer.value):
        a = np.asarray(linear.lora_a[...])
        self.assertEqual(a.shape, (32, 8))
        self.assertEqual(linear.lora_b.shape, (8, 32))
        self.assertLessEqual(np.abs(a).max(), bound)
        self.assertGreater(np.abs(a).max(), 0.8 * bound)
        np.testing.assert_array_equal(np.asarray(linear.lora_b[...]), 0.0)
        self.assertEqual(linear.scaling, 4.0)
        a_values.append(a)
      for linear in (layer.key, layer.attention_output, layer.intermediate):
        self.assertIsInstance(linear, nn_utils.FrozenLinear)
    self.assertLen({a.tobytes() for a in a_values}, len(a_values))

  def test_lora_with_zero_b_equals_frozen_encoder(self):
    config = _tiny_config()
    frozen = _encoder(config, None, rngs=nnx.Rngs(1))
    adapted = _encoder(config, bert.LoraConfig(), rngs=nnx.Rngs(2))
    # By name: an adapter holds its projection's weights under `base`.
    bert.load_torch_weights(
        adapted, bert.export_torch_weights(frozen), require_all_frozen=True
    )
    ids, mask = _windows([20, 9], seq_len=20)
    np.testing.assert_array_equal(
        _apply(adapted, ids, mask, True),
        _apply(frozen, ids, mask, True),
    )

  def test_lora_equals_merged_weights(self):
    config = _tiny_config()
    adapted = _encoder(config, bert.LoraConfig(), rngs=nnx.Rngs(2))
    _randomize_lora(adapted)
    # By name: an adapter holds its projection's weights under `base`.
    frozen_weights = {
        name: value
        for name, value in bert.export_torch_weights(adapted).items()
        if ".lora_" not in name
    }
    merged = _encoder(config, None, rngs=nnx.Rngs(3))
    bert.load_torch_weights(merged, frozen_weights, require_all_frozen=True)
    for src, dst in zip(adapted.layers, merged.layers):
      for name in ("query", "value"):
        lin = getattr(src, name)
        delta = lin.lora_a[...] @ lin.lora_b[...] * 4.0
        getattr(dst, name).kernel[...] = lin.base.kernel[...] + delta
    ids, mask = _windows([20, 9], seq_len=20)
    out = _apply(adapted, ids, mask, True)
    np.testing.assert_allclose(
        out, _apply(merged, ids, mask, True), atol=2e-5, rtol=0
    )
    frozen = _encoder(config, None, rngs=nnx.Rngs(3))
    bert.load_torch_weights(frozen, frozen_weights, require_all_frozen=True)
    self.assertGreater(
        np.abs(out - _apply(frozen, ids, mask, True)).max(), 1e-2
    )

  def test_deterministic_is_repeatable(self):
    encoder = _encoder(_tiny_config(), bert.LoraConfig(), rngs=nnx.Rngs(0))
    _randomize_lora(encoder)
    ids, mask = _windows([16, 5], seq_len=16)
    first = _apply(encoder, ids, mask, True)
    np.testing.assert_array_equal(first, _apply(encoder, ids, mask, True))

  def test_dropout_only_when_not_deterministic(self):
    encoder = _encoder(
        _tiny_config(), bert.LoraConfig(), rngs=nnx.Rngs(params=0, dropout=1)
    )
    ids, mask = _windows([16, 5], seq_len=16)
    evaluation = _apply(encoder, ids, mask, True)
    train_1 = _apply(encoder, ids, mask, False)
    train_2 = _apply(encoder, ids, mask, False)
    self.assertGreater(np.abs(train_1 - evaluation).max(), 1e-3)
    self.assertGreater(np.abs(train_1 - train_2).max(), 1e-3)
    np.testing.assert_array_equal(evaluation, _apply(encoder, ids, mask, True))

  def test_zero_rates_make_training_mode_deterministic(self):
    config = _tiny_config(hidden_dropout=0.0, attention_dropout=0.0)
    encoder = _encoder(config, bert.LoraConfig(dropout=0.0), rngs=nnx.Rngs(0))
    _randomize_lora(encoder)
    ids, mask = _windows([16, 5], seq_len=16)
    np.testing.assert_array_equal(
        _apply(encoder, ids, mask, False),
        _apply(encoder, ids, mask, True),
    )

  def test_lora_dropout_acts_on_the_adapter_input_only(self):
    config = _tiny_config(hidden_dropout=0.0, attention_dropout=0.0)
    encoder = _encoder(config, bert.LoraConfig(dropout=0.5), rngs=nnx.Rngs(0))
    ids, mask = _windows([16, 5], seq_len=16)
    # B = 0: the adapter adds exact zeros whatever its dropout mask.
    np.testing.assert_array_equal(
        _apply(encoder, ids, mask, False),
        _apply(encoder, ids, mask, True),
    )
    _randomize_lora(encoder)
    self.assertGreater(
        np.abs(
            _apply(encoder, ids, mask, False) - _apply(encoder, ids, mask, True)
        ).max(),
        1e-3,
    )

  def test_each_adapter_has_its_own_dropout(self):
    encoder = _encoder(_tiny_config(), bert.LoraConfig(), rngs=nnx.Rngs(0))
    layer = encoder.layers[0]
    self.assertIsNot(layer.query.lora_dropout, layer.value.lora_dropout)
    x = jnp.ones((4, 16, 32))
    q = layer.query.lora_dropout(x, deterministic=False)
    v = layer.value.lora_dropout(x, deterministic=False)
    self.assertFalse(np.array_equal(q, v))
    np.testing.assert_allclose(
        np.unique(np.concatenate([q, v]).round(5)), [0.0, round(1 / 0.9, 5)]
    )
    np.testing.assert_array_equal(
        layer.query.lora_dropout(x, deterministic=True), x
    )

  def test_padding_does_not_change_real_token_outputs(self):
    encoder = _encoder(_tiny_config(), bert.LoraConfig(), rngs=nnx.Rngs(0))
    _randomize_lora(encoder)
    lengths = [30, 17, 1]
    ids, mask = _windows(lengths, seq_len=36)
    padded = _apply(encoder, ids, mask, True)
    for row, n in enumerate(lengths):
      alone = _apply(
          encoder, ids[row : row + 1, :n], mask[row : row + 1, :n], True
      )
      np.testing.assert_allclose(padded[row, :n], alone[0], atol=1e-5)

  def test_padded_token_ids_are_ignored(self):
    encoder = _encoder(_tiny_config(), bert.LoraConfig(), rngs=nnx.Rngs(0))
    ids, mask = _windows([20, 6], seq_len=20)
    other_ids = jnp.where(mask.astype(bool), ids, 42)
    a = _apply(encoder, ids, mask, True)
    b = _apply(encoder, other_ids, mask, True)
    np.testing.assert_allclose(a[0], b[0], atol=1e-6)
    np.testing.assert_allclose(a[1, :6], b[1, :6], atol=1e-6)

  def test_fully_padded_window_is_finite(self):
    encoder = _encoder(_tiny_config(), bert.LoraConfig(), rngs=nnx.Rngs(0))
    ids, mask = _windows([12, 0], seq_len=12)
    out = _apply(encoder, ids, mask, True)
    self.assertTrue(np.all(np.isfinite(out)))
    alone = _apply(encoder, ids[:1], mask[:1], True)
    np.testing.assert_allclose(out[0], alone[0], atol=1e-6)

  def test_positions_restart_and_token_type_is_zero(self):
    encoder = _encoder(_tiny_config(), None, rngs=nnx.Rngs(0))
    ids, mask = _windows([10], seq_len=10)
    pair = _apply(
        encoder,
        jnp.concatenate([ids, ids]),
        jnp.concatenate([mask, mask]),
        True,
    )
    np.testing.assert_array_equal(pair[0], pair[1])
    before = _apply(encoder, ids, mask, True)
    types = encoder.embeddings.token_type_embeddings
    noise = jax.random.normal(jax.random.key(1), (32,))
    types[1] = types[1] + noise
    np.testing.assert_array_equal(_apply(encoder, ids, mask, True), before)
    types[0] = types[0] + noise
    self.assertGreater(
        np.abs(_apply(encoder, ids, mask, True) - before).max(), 1e-3
    )

  def test_remat_keeps_outputs_dropout_and_gradients(self):
    config = _tiny_config()
    plain = _encoder(
        config, bert.LoraConfig(), rngs=nnx.Rngs(params=0, dropout=1)
    )
    _randomize_lora(plain)
    remat = _encoder(
        config,
        bert.LoraConfig(),
        rngs=nnx.Rngs(params=0, dropout=1),
        remat=True,
    )
    nnx.update(remat, nnx.state(plain))
    ids, mask = _windows([16, 5], seq_len=16)
    np.testing.assert_allclose(
        _apply(remat, ids, mask, True),
        _apply(plain, ids, mask, True),
        atol=1e-6,
    )
    weights = jax.random.normal(jax.random.key(0), (2, 16, 32))

    @nnx.jit
    def grads(model):
      def loss(m):
        return jnp.sum(m(ids, mask, deterministic=False) * weights)

      return nnx.grad(loss, argnums=nnx.DiffState(0, nnx.LoRAParam))(model)

    expected = grads(plain)
    actual = grads(remat)
    for want, got in zip(jax.tree.leaves(expected), jax.tree.leaves(actual)):
      np.testing.assert_allclose(got, want, atol=1e-5, rtol=1e-5)

  def test_only_adapters_get_gradients_and_b_first(self):
    encoder = _encoder(_tiny_config(), bert.LoraConfig(), rngs=nnx.Rngs(0))
    ids, mask = _windows([16, 5], seq_len=16)
    weights = jax.random.normal(jax.random.key(0), (2, 16, 32))

    def loss(model):
      return jnp.sum(model(ids, mask, deterministic=True) * weights)

    grads = nnx.jit(nnx.grad(loss, argnums=nnx.DiffState(0, nnx.LoRAParam)))(
        encoder
    )
    flat = dict(nnx.to_flat_state(grads))
    self.assertLen(flat, 8)
    for path, grad in flat.items():
      value = np.abs(np.asarray(grad[...]))
      if path[-1] == "lora_a":
        np.testing.assert_array_equal(value, 0.0)  # B = 0 at init.
      else:
        self.assertGreater(value.max(), 1e-4, msg=str(path))


class LoadPretrainedTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.config = bert.BertConfig.from_hf_config(_TINY_HF_CONFIG)
    self.source = _encoder(self.config, None, rngs=nnx.Rngs(7))
    self.weights = bert.export_torch_weights(self.source)
    self.ids, self.mask = _windows([20, 8], seq_len=20)

  def _assert_same_as_source(self, encoder: bert.BertEncoder) -> None:
    np.testing.assert_array_equal(
        _apply(encoder, self.ids, self.mask, True),
        _apply(self.source, self.ids, self.mask, True),
    )

  def test_export_names_and_layouts(self):
    self.assertLen(self.weights, 5 + 16 * 2)
    self.assertEqual(
        self.weights["encoder.layer.1.intermediate.dense.weight"].shape,
        (64, 32),
    )
    np.testing.assert_array_equal(
        self.weights["encoder.layer.0.attention.self.query.weight"],
        np.asarray(self.source.layers[0].query.kernel[...]).T,
    )

  @parameterized.named_parameters(
      ("safetensors", "safetensors"), ("msgpack", "msgpack")
  )
  def test_loads_local_checkpoint(self, fmt):
    directory = self.create_tempdir().full_path
    _write_checkpoint(directory, self.weights, fmt)
    encoder = bert.load_pretrained(
        directory,
        lora=bert.LoraConfig(),
        rngs=nnx.Rngs(0),
        policy=precision.FP32,
    )
    self.assertEqual(encoder.config, self.config)
    self._assert_same_as_source(encoder)
    np.testing.assert_array_equal(
        np.asarray(encoder.layers[1].value.lora_b[...]), 0.0
    )

  def test_prefers_safetensors_over_msgpack(self):
    directory = self.create_tempdir().full_path
    _write_checkpoint(directory, self.weights, "safetensors")
    other = bert.export_torch_weights(
        _encoder(self.config, None, rngs=nnx.Rngs(8))
    )
    _write_checkpoint(directory, other, "msgpack")
    encoder = bert.load_pretrained(
        directory, lora=None, rngs=nnx.Rngs(0), policy=precision.FP32
    )
    self._assert_same_as_source(encoder)

  def test_load_torch_weights_overrides_frozen_and_lora_tensors(self):
    directory = self.create_tempdir().full_path
    _write_checkpoint(directory, self.weights, "msgpack")
    encoder = bert.load_pretrained(
        directory,
        lora=bert.LoraConfig(),
        rngs=nnx.Rngs(0),
        policy=precision.FP32,
    )
    rng = np.random.default_rng(0)
    name = "encoder.layer.0.attention.self.value"
    override = {
        f"{name}.weight": rng.normal(size=(32, 32)).astype(np.float16),
        # PEFT state-dict names of the paper's saved LLM weights.
        f"base_model.model.{name}.lora_A.default.weight": (
            rng.normal(size=(8, 32)).astype(np.float32)
        ),
        f"base_model.model.{name}.lora_B.default.weight": (
            rng.normal(size=(32, 8)).astype(np.float32)
        ),
    }
    bert.load_torch_weights(encoder, override, require_all_frozen=False)
    value = encoder.layers[0].value
    np.testing.assert_array_equal(
        value.base.kernel[...],
        override[f"{name}.weight"].astype(np.float32).T,
    )
    np.testing.assert_array_equal(
        value.lora_a[...],
        override[f"base_model.model.{name}.lora_A.default.weight"].T,
    )
    np.testing.assert_array_equal(
        value.lora_b[...],
        override[f"base_model.model.{name}.lora_B.default.weight"].T,
    )
    np.testing.assert_array_equal(
        encoder.layers[0].query.base.kernel[...],
        self.source.layers[0].query.kernel,
    )

  @parameterized.named_parameters(
      ("unknown_tensor", {"encoder.layer.9.output.dense.bias": np.zeros(32)}),
      (
          "wrong_shape",
          {"embeddings.LayerNorm.weight": np.ones((31,), np.float32)},
      ),
      (
          "lora_without_adapter",
          {
              "encoder.layer.0.attention.self.key.lora_A.weight": np.zeros(
                  (8, 32)
              )
          },
      ),
      (
          "quantisation_state",
          {"encoder.layer.0.attention.self.query.weight.absmax": np.ones(4)},
      ),
  )
  def test_rejects_bad_tensors(self, tensors):
    encoder = _encoder(self.config, bert.LoraConfig(), rngs=nnx.Rngs(0))
    with self.assertRaises(ValueError):
      bert.load_torch_weights(encoder, tensors, require_all_frozen=False)

  def test_requires_every_frozen_tensor(self):
    encoder = _encoder(self.config, None, rngs=nnx.Rngs(0))
    partial = dict(self.weights)
    del partial["encoder.layer.1.output.LayerNorm.bias"]
    with self.assertRaisesRegex(ValueError, "output.LayerNorm.bias"):
      bert.load_torch_weights(encoder, partial, require_all_frozen=True)
    loaded = bert.load_torch_weights(encoder, partial, require_all_frozen=False)
    self.assertLen(loaded, len(partial))

  def test_directory_without_weights(self):
    directory = self.create_tempdir().full_path
    with self.assertRaises(FileNotFoundError):
      bert.load_pretrained(
          directory, lora=None, rngs=nnx.Rngs(0), policy=precision.FP32
      )

  def test_hub_alias_falls_back_to_msgpack(self):
    directory = self.create_tempdir().full_path
    _write_checkpoint(directory, self.weights, "msgpack")
    requests = []

    def fake_download(repo_id, filename):
      requests.append((repo_id, filename))
      path = os.path.join(directory, filename)
      if not os.path.exists(path):
        raise hf_errors.EntryNotFoundError(f"{repo_id} has no {filename}")
      return path

    with mock.patch.object(
        loader.huggingface_hub, "hf_hub_download", side_effect=fake_download
    ):
      encoder = bert.load_pretrained(
          "bert2", lora=None, rngs=nnx.Rngs(0), policy=precision.FP32
      )
    repo = "google/bert_uncased_L-2_H-256_A-4"
    self.assertEqual(
        requests,
        [
            (repo, "config.json"),
            (repo, "model.safetensors"),
            (repo, "model.safetensors.index.json"),
            (repo, "flax_model.msgpack"),
        ],
    )
    self._assert_same_as_source(encoder)

  def test_unknown_backbone_names_the_aliases(self):
    missing = hf_errors.LocalEntryNotFoundError("not cached and offline")
    with mock.patch.object(
        loader.huggingface_hub, "hf_hub_download", side_effect=missing
    ):
      with self.assertRaisesRegex(ValueError, "bert2.*bert4.*sentbert"):
        bert.load_pretrained(
            "bert3", lora=None, rngs=nnx.Rngs(0), policy=precision.FP32
        )


class BertDropoutSiteTest(absltest.TestCase):
  """Pins the dropout sites of HF `BertModel` and PEFT LoRA."""

  def test_inventory(self):
    # Distinct rates pin the config field behind each site.
    config = _tiny_config(hidden_dropout=0.1, attention_dropout=0.2)
    encoder = _encoder(config, bert.LoraConfig(dropout=0.3), rngs=nnx.Rngs(0))
    ids, mask = _windows([16, 5, 9], seq_len=16)
    n, t, d, h = 3, 16, config.hidden_size, config.num_heads
    want = {"embeddings.dropout": ((n, t, d), 0.1)}
    for i in range(config.num_layers):
      for name, site in (
          ("query.lora_dropout", ((n, t, d), 0.3)),  # The adapter input.
          ("value.lora_dropout", ((n, t, d), 0.3)),
          ("attention_dropout", ((n, h, t, t), 0.2)),  # Per head.
          ("attention_output_dropout", ((n, t, d), 0.1)),
          ("output_dropout", ((n, t, d), 0.1)),
      ):
        want[f"layers.{i}.{name}"] = site

    def forward(m, deterministic):
      return m(ids, mask, deterministic=deterministic)

    for deterministic in (False, True):
      self.assertEqual(
          _dropout_calls(encoder, forward, deterministic),
          {
              path: [(shape, rate, (), deterministic)]
              for path, (shape, rate) in want.items()
          },
      )

  def test_hidden_dropout_acts_on_the_residual_branches(self):
    # LN(x + dropout(dense(.))): with both dense layers of every layer zeroed
    # the branches are 0, so the hidden dropout changes nothing.
    encoder = _encoder(_tiny_config(), None, rngs=nnx.Rngs(0))
    encoder.embeddings.dropout.rate = 0.0
    for layer in encoder.layers:
      layer.attention_dropout.rate = 0.0
      for dense in (layer.attention_output, layer.output):
        dense.kernel[...] = jnp.zeros_like(dense.kernel[...])
        dense.bias[...] = jnp.zeros_like(dense.bias[...])
    ids, mask = _windows([16, 5], seq_len=16)
    # Equal up to the float rounding of two compiled programs; a dropout
    # after the LayerNorm would change outputs by O(1).
    np.testing.assert_allclose(
        _apply(encoder, ids, mask, False),
        _apply(encoder, ids, mask, True),
        rtol=0,
        atol=1e-5,
    )

  def test_embedding_dropout_follows_the_layer_norm(self):
    embeddings = _encoder(_tiny_config(), None, rngs=nnx.Rngs(0)).embeddings
    ids, _ = _windows([16, 5], seq_len=16)
    train = np.asarray(embeddings(ids, deterministic=False))
    evaluation = np.asarray(embeddings(ids, deterministic=True))
    kept = train != 0
    self.assertBetween(kept.mean(), 0.8, 0.98)
    np.testing.assert_allclose(
        train[kept], evaluation[kept] / (1 - 0.1), rtol=1e-6
    )


# BERT's backbone against Hugging Face through the `hf_parity` helpers.
def test_bert_matches_hf(tmp_path_factory):
  path = str(tiny_hf.make_checkpoint("bert", tmp_path_factory.mktemp("ckpt")))
  enc = bert.load_pretrained(
      path, lora=None, rngs=nnx.Rngs(0), policy=precision.FP32
  )
  hf_parity.assert_matches_hf(
      enc,
      hf_parity.hf_model(path),
      *hf_parity.windows([24, 9, 1, 0], 24, pad_id=0),
  )


def test_bert_lora_matches_peft(tmp_path_factory):
  path = str(tiny_hf.make_checkpoint("bert", tmp_path_factory.mktemp("ckpt")))
  peft_model = hf_parity.peft_wrap(
      hf_parity.hf_model(path), ("query", "value"), seed=1
  )
  enc = bert.load_pretrained(
      path, lora=lora.LoraConfig(), rngs=nnx.Rngs(0), policy=precision.FP32
  )
  hf_parity.copy_peft_lora(
      peft_model,
      enc,
      {
          f"encoder.layer.{i}.attention.self.{t}": ("layers", i, t)
          for i in range(2)
          for t in ("query", "value")
      },
  )
  hf_parity.assert_matches_hf(
      enc, peft_model, *hf_parity.windows([24, 9, 0], 24, pad_id=0)
  )


def test_bert_dropout_sites_match_peft(tmp_path_factory):
  path = str(tiny_hf.make_checkpoint("bert", tmp_path_factory.mktemp("ckpt")))
  ids, mask = hf_parity.windows([24, 9, 0], 24, pad_id=0)
  peft_model = hf_parity.peft_wrap(
      hf_parity.hf_model(path), ("query", "value"), seed=1
  )
  enc = bert.load_pretrained(
      path, lora=lora.LoraConfig(), rngs=nnx.Rngs(0), policy=precision.FP32
  )
  calls = hf_parity.jax_dropout_calls(enc, ids, mask)
  assert calls == hf_parity.hf_dropout_calls(peft_model, ids, mask)
  # The embeddings, then per layer the two adapters' inputs, the attention
  # probabilities, the attention output and the FFN output.
  assert calls == {(0.1, (3, 24, 64)): 1 + 2 * 4, (0.1, (3, 4, 24, 24)): 2}
  assert not peft_model.training


def test_plan_windows_position0_matches_hf(tmp_path_factory):
  # The helpers of the real-checkpoint tests, on the tiny checkpoint: its
  # tokenizer has one token per character, so both plans fill a window of
  # `max_position_embeddings` (512) tokens.
  path = str(tiny_hf.make_checkpoint("bert", tmp_path_factory.mktemp("ckpt")))
  ids, mask = hf_parity.plan_windows(path)
  assert ids.dtype == mask.dtype == np.int32 and ids.shape == (2, 512)
  assert (ids[:, 0] == 2).all() and mask.all()  # [CLS], then the plan.
  enc = bert.load_pretrained(
      path, lora=None, rngs=nnx.Rngs(0), policy=precision.FP32
  )
  assert (
      hf_parity.position0_rel(enc, hf_parity.hf_model(path), ids, mask) < 1e-5
  )


def test_load_pretrained_places_on_mesh_and_keeps_weights_whole(
    tmp_path_factory,
):
  path = str(tiny_hf.make_checkpoint("bert", tmp_path_factory.mktemp("ckpt")))
  mesh = jax.make_mesh((1,), ("fsdp",))
  enc = bert.load_pretrained(
      path,
      lora=lora.LoraConfig(),
      rngs=nnx.Rngs(0),
      policy=precision.FP32,
      mesh=mesh,
  )
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  leaves = jax.tree.leaves(nnx.state(enc))
  assert leaves and all(leaf.sharding == replicated for leaf in leaves)
  with pytest.raises(ValueError, match="--tpu_shard_weights"):
    bert.load_pretrained(
        path,
        lora=lora.LoraConfig(),
        rngs=nnx.Rngs(0),
        policy=precision.FP32,
        mesh=mesh,
        shard_weights=True,
    )


if __name__ == "__main__":
  absltest.main()
