# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for `lora.py`: one LoRA adapter, attached by module replacement.

* `LoraAdapter` computes PEFT 0.15.2's LoRA (`hf_parity.peft_wrap`) around a
  plain linear layer, a fused projection and a Tunix `Einsum`, for any
  leading shape, with a new dropout mask at every training call.
* `attach_lora` wraps each target once, a module shared by several layers
  included, and names the targets that match nothing.
* A backbone is built with frozen weights only; `attach_training_modules`
  adds its adapters and the dropout streams (`nn_utils.attach_dropout_rngs`).
"""

from __future__ import annotations

import collections

from flax import nnx
from jax import numpy as jnp
import numpy as np
import pytest
import torch
from tunix.models.qwen2 import model as qwen2_model

import hf_parity
from sice_tpu import bert
from sice_tpu import lora
from sice_tpu import nn_utils

# bert_test's tiny architecture: hidden size 32, 2 layers.
_TINY = bert.BertConfig(
    vocab_size=97,
    hidden_size=32,
    num_layers=2,
    num_heads=4,
    intermediate_size=64,
    max_position_embeddings=40,
)


def N(*shape: int) -> np.ndarray:  # pylint: disable=invalid-name
  """Float32 N(0, 1) draws of `shape`."""
  return np.random.default_rng(0).standard_normal(shape).astype(np.float32)


def _pair(
    d_in: int, d_out: int, bias: bool = True
) -> tuple[lora.LoraAdapter, torch.nn.Module, np.ndarray]:
  """A PEFT-wrapped torch linear layer and a JAX adapter holding its weights.

  Args:
    d_in: Input width.
    d_out: Output width.
    bias: Whether the linear layer has a bias.

  Returns:
    The adapter (a `FrozenLinear` base with the torch layer's weight and
    bias, A = lora_A.T and B = lora_B.T), the PEFT model and an input
    x of shape [3, 5, d_in].
  """
  with torch.random.fork_rng(devices=[]):
    torch_model = torch.nn.Sequential(
        collections.OrderedDict(proj=torch.nn.Linear(d_in, d_out, bias=bias))
    )
  hf_parity.redraw_weights(torch_model, seed=0)
  peft_model = hf_parity.peft_wrap(torch_model, ["proj"], seed=1)
  adapter = lora.LoraAdapter(
      nn_utils.FrozenLinear(d_in, d_out, use_bias=bias, rngs=nnx.Rngs(0)),
      lora.LoraConfig(),
      rngs=nnx.Rngs(params=1, dropout=2),
  )
  state = hf_parity.torch_state(peft_model)
  adapter.base.kernel[...] = state["base_model.model.proj.base_layer.weight"].T
  if bias:
    adapter.base.bias[...] = state["base_model.model.proj.base_layer.bias"]
  hf_parity.copy_peft_lora(peft_model, adapter, {"proj": ()})
  return adapter, peft_model, N(3, 5, d_in)


class _Layer(nnx.Module):

  def __init__(self, rngs: nnx.Rngs):
    self.query = nn_utils.FrozenLinear(8, 8, rngs=rngs)
    self.value = nn_utils.FrozenLinear(8, 8, rngs=rngs)


class _Stack(nnx.Module):
  """One layer at two positions, as ALBERT shares its layer."""

  def __init__(self, layer: _Layer):
    self.layers = nnx.List([layer, layer])


class _Drops(nnx.Module):

  def __init__(self):
    self.a = nnx.Dropout(0.1)
    self.b = nnx.Dropout(0.3, broadcast_dims=(1,))


@pytest.mark.parametrize("bias", [True, False])
def test_adapter_matches_peft_linear(bias):
  adapter, peft_model, x = _pair(16, 24, bias=bias)
  np.testing.assert_allclose(
      adapter(jnp.asarray(x), deterministic=True),
      peft_model(torch.from_numpy(x)).detach().numpy(),
      rtol=0,
      atol=1e-6,
  )


def test_adapter_on_fused_projection():
  # Wqkv, query_key_value: one adapter over [D, 3D], the delta before any
  # split.
  adapter, peft_model, x = _pair(16, 48)
  assert (adapter.lora_a.shape, adapter.lora_b.shape) == ((16, 8), (8, 48))
  np.testing.assert_allclose(
      adapter(jnp.asarray(x), deterministic=True),
      peft_model(torch.from_numpy(x)).detach().numpy(),
      rtol=0,
      atol=1e-6,
  )


# Tunix's Einsum passes its sharding to `nnx.Param` under the deprecated name.
@pytest.mark.filterwarnings(
    "ignore:'sharding' is deprecated:DeprecationWarning"
)
def test_adapter_on_tunix_einsum():
  base = qwen2_model.Einsum(
      "BTD,DNH->BTNH",
      (16, 4, 6),
      rngs=nnx.Rngs(0),
      sharding=(None, None, None),
      dtype=jnp.float32,
      param_dtype=jnp.float32,
  )
  adapter = lora.LoraAdapter(
      base, lora.LoraConfig(), rngs=nnx.Rngs(params=1, dropout=2)
  )
  adapter.lora_b[...] = 0.2 * N(8, 24)
  flat = lora.LoraAdapter(
      nn_utils.FrozenLinear(16, 24, use_bias=False, rngs=nnx.Rngs(3)),
      lora.LoraConfig(),
      rngs=nnx.Rngs(4),
  )
  flat.base.kernel[...] = base.w[...].reshape(16, 24)
  flat.lora_a[...], flat.lora_b[...] = adapter.lora_a[...], adapter.lora_b[...]
  x = N(2, 5, 16)
  np.testing.assert_allclose(
      adapter(x, deterministic=True),
      flat(x, deterministic=True).reshape(2, 5, 4, 6),
      rtol=0,
      atol=1e-6,
  )
  assert adapter.shape == base.shape == (16, 4, 6)
  assert adapter.lora_b.shape == (8, 24)


def test_adapter_any_leading_shape():
  adapter, _, _ = _pair(16, 24)
  # [2S, D] (DeBERTa's relative table) and [N, T, D].
  for shape in ((10, 16), (2, 3, 5, 16)):
    x = N(*shape)
    y = adapter(x, deterministic=True)
    assert y.shape == shape[:-1] + (24,)
    np.testing.assert_allclose(
        y.reshape(-1, 24),
        adapter(x.reshape(-1, 16), deterministic=True),
        rtol=0,
        atol=1e-6,
    )


def test_shared_module_wrapped_once():
  model = _Stack(_Layer(nnx.Rngs(0)))
  assert lora.attach_lora(
      model, ("query", "value"), lora.LoraConfig(), rngs=nnx.Rngs(1)
  ) == ["layers/0/query", "layers/0/value"]
  assert model.layers[0].query is model.layers[1].query
  assert isinstance(model.layers[1].query, lora.LoraAdapter)
  assert nn_utils.count_params(model, nnx.LoRAParam) == 2 * (8 * 8 + 8 * 8)


def test_module_held_by_two_parents_wrapped_once():
  model = _Stack(_Layer(nnx.Rngs(0)))
  model.layers[1] = _Layer(nnx.Rngs(1))
  model.layers[1].query = model.layers[0].query
  assert lora.attach_lora(
      model, ("query",), lora.LoraConfig(), rngs=nnx.Rngs(2)
  ) == ["layers/0/query", "layers/1/query"]
  assert model.layers[0].query is model.layers[1].query
  assert isinstance(model.layers[1].query, lora.LoraAdapter)
  assert nn_utils.count_params(model, nnx.LoRAParam) == 8 * 8 + 8 * 8


def test_attach_unknown_target_raises():
  with pytest.raises(ValueError, match="'keys'"):
    lora.attach_lora(
        _Layer(nnx.Rngs(0)),
        ("query", "keys"),
        lora.LoraConfig(),
        rngs=nnx.Rngs(1),
    )


def test_attach_twice_raises():
  layer = _Layer(nnx.Rngs(0))
  lora.attach_lora(layer, ("query",), lora.LoraConfig(), rngs=nnx.Rngs(1))
  with pytest.raises(ValueError, match="'query' already holds"):
    lora.attach_lora(layer, ("query",), lora.LoraConfig(), rngs=nnx.Rngs(2))


def test_apply_calls_plain_modules_without_deterministic():
  layer = _Layer(nnx.Rngs(0))
  x = jnp.asarray(N(4, 8))
  plain = lora.apply(layer.value, x, deterministic=False)
  np.testing.assert_array_equal(plain, layer.value(x))
  lora.attach_lora(layer, ("value",), lora.LoraConfig(), rngs=nnx.Rngs(1))
  # B = 0: the adapter adds zeros, whatever its dropout mask.
  np.testing.assert_array_equal(
      lora.apply(layer.value, x, deterministic=False), plain
  )


def test_adapter_dropout_per_call():
  adapter, _, _ = _pair(16, 24)
  x = jnp.ones((4, 16))
  assert not np.array_equal(
      adapter(x, deterministic=False), adapter(x, deterministic=False)
  )
  want = adapter.base(x) + (x @ adapter.lora_a[...]) @ adapter.lora_b[...] * 4.0
  np.testing.assert_allclose(
      adapter(x, deterministic=True), want, rtol=0, atol=1e-6
  )


def test_attach_dropout_rngs_gives_streams():
  module = _Drops()
  assert not nnx.to_flat_state(nnx.state(module, nnx.RngState))
  assert nn_utils.attach_dropout_rngs(module, nnx.Rngs(dropout=0)) == [
      "a",
      "b",
  ]
  assert [(d.rate, tuple(d.broadcast_dims)) for d in (module.a, module.b)] == [
      (0.1, ()),
      (0.3, (1,)),
  ]
  assert len(nnx.to_flat_state(nnx.state(module, nnx.RngCount))) == 2


def test_built_backbone_has_only_frozen_params():
  encoder = bert.BertEncoder(_TINY, rngs=nnx.Rngs(0))
  assert {
      type(v) for _, v in nnx.iter_graph(encoder) if isinstance(v, nnx.Variable)
  } == {nnx.Param}
  lora.attach_training_modules(
      encoder,
      ("query", "value"),
      lora.LoraConfig(),
      rngs=nnx.Rngs(params=1, dropout=2),
  )
  assert encoder.lora_config == lora.LoraConfig()
  assert nn_utils.count_params(encoder, nnx.LoRAParam) == 2048
  # The embeddings' dropout and 5 per layer.
  assert len(nnx.to_flat_state(nnx.state(encoder, nnx.RngCount))) == 11
