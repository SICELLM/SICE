# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for `--llm_mode` under `--backend tpu`: the GPU path's three modes.

`lora` trains the backbone's LoRA adapters, `inference` nothing of the
backbone, and `last` the last layer of its layer stack, adapters included,
with the adapters elsewhere frozen (`lora.last_layer`, `lora.set_llm_mode`).
Each mode is checked against the same mode of the GPU path (`gpu_path`),
on the tiny checkpoints of every registered family (`tiny_hf`): the
backbone's trained tensors, also under `--quantification 4-bit`, where the
layer's weight matrices stay frozen; every part's learning rate; and what a
few training steps move. ALBERT's shared layer is also checked without its
family. `cli.check_tpu_args` accepts the three modes, refuses the names that
the GPU path loads through `_load_google_model`, and notes what `last`
trains where the GPU path's choice needs saying.
"""

from __future__ import annotations

import collections
import math
import re
import types

from flax import nnx
import gpu_path
import hf_parity
import jax
from jax import numpy as jnp
import numpy as np
import pytest
import tiny_hf
import utilsLLM
import utilsTrain

from sice_tpu import attention
from sice_tpu import canon
from sice_tpu import cli
from sice_tpu import families
from sice_tpu import lora
from sice_tpu import model as sice_model
from sice_tpu import nn_utils
from sice_tpu import optim
from sice_tpu import runtime
from sice_tpu import trainer

_TPU = ["--backend", "tpu"]
_MODES = ("inference", "lora", "last")
# A rate of 1e-4 decayed by 0.9 every 20 epochs, at epochs 0, 19, 20 and 45.
_DECAYED = [1e-4, 1e-4, 9e-5, 8.1e-5]
# The registered model types, so a family registered later is checked too.
_CASES = [t for f in families.FAMILIES for t in f.model_types]
# The layer index in a TPU path ("layers/1/...") or a GPU name ("...layer.1.",
# "...layers.1.", "...h.1.").
_LAYER = re.compile(r"(?:^|[./])(?:layers?|h)[./](\d+)[./]")
# The <x> of the `_load_<x>_model` methods that `_load_model` calls.
_ROUTES = (
    "llama", "modernbert", "bert", "gpt2", "gpt_oss", "qwen",
    "sentence_transformers", "google", "generic",
)  # fmt: skip
# The TPU model's attributes under the names `gpu_path.optimizer_parts` gives
# the parts.
_PARTS = {
    "encoder": "backbone",
    "canon": "canon",
    "fusion": "fusion",
    "head": "head",
}
# The updates at which `_tpu_rates` reads the rates: one update per epoch.
_UPDATES = (0, 19, 20, 45)
# The adapters of `_shared_stack`, under the shared layer's first path.
_SHARED_ADAPTERS = [
    f"layers/0/{t}/lora_{x}" for t in ("query", "value") for x in "ab"
]


class _Holder(nnx.Module):
  """A module that holds each keyword argument as an attribute."""

  def __init__(self, **attributes: nnx.Module | nnx.Variable):
    for name, value in attributes.items():
      setattr(self, name, value)


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
  """`ckpts(model_type)`: its tiny checkpoint's directory, built once.

  A model type that no family registers yet skips the test.
  """
  made = {}

  def ckpt(model_type: str) -> str:
    if model_type not in _CASES:
      pytest.skip(f"no TPU family registers {model_type!r} yet")
    if model_type not in made:
      made[model_type] = str(
          tiny_hf.make_checkpoint(model_type, tmp_path_factory.mktemp("ckpt"))
      )
    return made[model_type]

  return ckpt


def _gpu_trained(
    path: str, mode: str, quantification: str = "None"
) -> dict[str, tuple[int, ...]]:
  """{name: shape} of the GPU path's trained backbone tensors."""
  llm = gpu_path.predictor(path, mode=mode, quantification=quantification)
  return {
      name: tuple(p.shape)
      for name, p in llm.model.named_parameters()
      if p.requires_grad
  }


def _tpu_model(
    path: str,
    mode: str,
    precision: str = "fp32",
    quantification: str = "None",
) -> sice_model.SiceModel:
  """The TPU path's model of a checkpoint under `mode`."""
  config = trainer.TrainConfig(
      output_dir="unused",
      backbone=path,
      precision=precision,
      llm_mode=mode,
      quantification=quantification,
  )
  return trainer.build_model(
      config, hf_parity.tiny_family_dataset(path, train=2, val=1, test=1)
  )


def _trained(module: nnx.Module) -> dict[str, tuple[int, ...]]:
  """{"/"-joined path: shape} of the `nnx.LoRAParam` leaves of `module`."""
  return {
      "/".join(map(str, path)): tuple(variable[...].shape)
      for path, variable in nnx.to_flat_state(nnx.state(module, nnx.LoRAParam))
  }


def _values(model: nnx.Module) -> dict[str, np.ndarray]:
  """{"/"-joined path: a copy of its value} of every `nnx.Param` leaf."""
  return {
      "/".join(map(str, path)): np.array(variable[...])
      for path, variable in nnx.to_flat_state(nnx.state(model, nnx.Param))
  }


def _tpu_rates(model: sice_model.SiceModel) -> dict[str, list[float]]:
  """Each trained part's learning rate at the updates of `_UPDATES`.

  `optim.make_optimizer` (one update per epoch) updates the model's trained
  leaves 46 times with gradients of ones. Adam's update of a constant
  gradient is minus the learning rate (to 1e-5 here), the same for every
  element of a leaf; every leaf of a part must give the part's rates.

  Args:
    model: The model.

  Returns:
    {part: its rates}, the parts named as `_PARTS` names the attributes.
  """
  params = nnx.to_pure_dict(nnx.state(model, nnx.LoRAParam))
  tx = optim.make_optimizer(steps_per_epoch=1, lr=1e-4, canon_lr=cli.CANON_LR)
  update = jax.jit(tx.update)
  state, ones = tx.init(params), jax.tree.map(jnp.ones_like, params)
  leaves = collections.defaultdict(list)
  for step in range(max(_UPDATES) + 1):
    updates, state = update(ones, state, params)
    if step in _UPDATES:
      for path, leaf in jax.tree_util.tree_flatten_with_path(updates)[0]:
        rate = -np.asarray(leaf, np.float64)
        np.testing.assert_allclose(rate, rate.flat[0], rtol=1e-6)
        leaves[path].append(float(rate.flat[0]))
  rates = {}
  for path, leaf_rates in leaves.items():
    part = _PARTS[path[0].key]
    rates.setdefault(part, leaf_rates)
    np.testing.assert_allclose(
        leaf_rates,
        rates[part],
        rtol=1e-6,
        err_msg=jax.tree_util.keystr(path),
    )
  return rates


def _tpu_parts(model: sice_model.SiceModel, joint) -> dict[str, str]:
  """{torch name: part} of the TPU model's Canon, fusion and head weights.

  The names are those of the GPU path's joint model (`price.` before the
  Canon and fusion names, `mlp.` before the head's); names that are not
  parameters of `joint` (buffers) drop out.
  """
  parameters = dict(joint.named_parameters())
  exported = (
      ("price.", "canon", canon.to_torch_state_dict(model.canon)),
      ("price.", "fusion", sice_model.to_torch_state_dict(model.fusion)),
      ("mlp.", "head", sice_model.to_torch_state_dict(model.head)),
  )
  return {
      prefix + name: part
      for prefix, part, state in exported
      for name in state
      if prefix + name in parameters
  }


def test_modes_as_gpu(ckpts, run_main_argv):
  assert families.LLM_MODES == _MODES
  for mode in _MODES:
    cli.check_tpu_args(
        utilsTrain.parse_args(run_main_argv + _TPU + ["--llm_mode", mode])
    )
  with pytest.raises(
      ValueError, match=r"^--backend tpu does not support --llm_mode full \("
  ):
    cli.check_tpu_args(
        utilsTrain.parse_args(run_main_argv + _TPU + ["--llm_mode", "full"])
    )
  # The GPU path refuses it too (QueryPlanPredictor.__init__).
  with pytest.raises(ValueError, match="Unknown mode 'full'"):
    gpu_path.predictor(ckpts("bert"), mode="full")


def test_gpu_loader_routes_as_utilsLLM():
  # `_load_model` itself, on a stand-in whose `_load_<x>_model` return x.
  stub = types.SimpleNamespace(**{
      f"_load_{route}_model": (lambda *a, _route=route, **k: _route)
      for route in _ROUTES
  })
  names = [
      "meta-llama/Llama-3.2-1B",
      "answerdotai/ModernBERT-base",
      "google/bert_uncased_L-2_H-256_A-4",
      "distilbert/distilgpt2",
      "gpt2",
      "openai/gpt-oss-20b",
      "Qwen/Qwen2.5-0.5B",
      "sentence-transformers/all-MiniLM-L12-v2",
      "intfloat/e5-small-v2",
      "nomic-ai/nomic-embed-text-v1",
      "google/gemma-2b",
      "/ckpt/google/smol",
      "/ckpt/GPT2-tiny",
      "HuggingFaceTB/SmolLM2-135M",
  ]
  gpu = [
      utilsLLM.QueryPlanPredictor._load_model(stub, name, *[None] * 9)
      for name in names
  ]
  assert [families.gpu_loader(name) for name in names] == gpu
  # "gpt2" is matched case-sensitively.
  assert gpu[-4:] == ["google", "google", "generic", "generic"]


def test_last_layer_found_generically(ckpts):
  # As on the GPU path: the last item of the shallowest layer list of one class.
  for case in _CASES:
    tunix = case in ("qwen2", "llama")  # SICE's forward over Tunix's model
    want = ("backbone", "layers", 1) if tunix else ("layers", 1)
    model = _tpu_model(ckpts(case), "lora")
    assert lora.last_layer(model.encoder) == want, case

  def lin(n):
    return nnx.List([nnx.Linear(2, 2, rngs=nnx.Rngs(0)) for _ in range(n)])

  mixed = nnx.List([nnx.Linear(2, 2, rngs=nnx.Rngs(0)), nnx.Dropout(0.1)])
  stacked = _Holder(
      misc=mixed,
      enc=_Holder(layers=nnx.List([_Holder(ffn=lin(5)) for _ in range(3)])),
  )
  assert lora.last_layer(stacked) == ("enc", "layers", 2)
  with pytest.raises(ValueError, match=r"\('a',\).*\('b',\)"):
    lora.last_layer(_Holder(a=lin(2), b=lin(3)))
  with pytest.raises(ValueError, match="Linear"):
    lora.last_layer(nnx.Linear(2, 2, rngs=nnx.Rngs(0)))


def _shared_stack() -> _Holder:
  """ALBERT's layout without its family: one layer held three times.

  Its adapters are attached once, as PEFT counts them (`lora.attach_lora`).
  """
  layer = _Holder(
      query=nn_utils.FrozenLinear(8, 8, rngs=nnx.Rngs(0)),
      value=nn_utils.FrozenLinear(8, 8, rngs=nnx.Rngs(1)),
  )
  stack = _Holder(layers=nnx.List([layer] * 3))
  adapted = lora.attach_lora(
      stack, ("query", "value"), lora.LoraConfig(), rngs=nnx.Rngs(2)
  )
  assert adapted == ["layers/0/query", "layers/0/value"]
  return stack


def test_shared_layer_trains_under_its_first_path():
  # last_layer names layers/2; the shared layer's variables live under
  # layers/0, so a test of path prefixes against it would find none.
  stack = _shared_stack()
  kernel = np.asarray(stack.layers[0].query.base.kernel[...])
  assert lora.last_layer(stack) == ("layers", 2)
  weights = [
      f"layers/0/{t}/base/{w}"
      for t in ("query", "value")
      for w in ("bias", "kernel")
  ]
  assert lora.set_llm_mode(stack, "last", last_layer=("layers", 2)) == sorted(
      _SHARED_ADAPTERS + weights
  )
  assert stack.layers[0] is stack.layers[1] is stack.layers[2]
  assert isinstance(stack.layers[1].query.base.kernel, nn_utils.TrainableParam)
  np.testing.assert_array_equal(stack.layers[2].query.base.kernel[...], kernel)
  # Each variable replaced once: one copy of each.
  assert nn_utils.count_params(stack, nnx.LoRAParam) == 2 * (64 + 8 + 64 + 64)
  # Quantised, the kernels stay frozen, as bitsandbytes' integer weights do.
  quantized = _shared_stack()
  biases = [w for w in weights if w.endswith("bias")]
  assert lora.set_llm_mode(
      quantized, "last", last_layer=("layers", 2), quantized=True
  ) == sorted(_SHARED_ADAPTERS + biases)
  frozen = _shared_stack()
  assert lora.set_llm_mode(frozen, "inference") == []
  assert (
      type(frozen.layers[2].query.lora_a)
      is type(frozen.layers[0].value.lora_b)
      is nnx.Param
  )


def test_set_llm_mode_refuses_what_it_cannot_do():
  stack = _shared_stack()
  with pytest.raises(ValueError, match="full"):
    lora.set_llm_mode(stack, "full")
  with pytest.raises(ValueError, match="last_layer"):
    lora.set_llm_mode(stack, "last")
  with pytest.raises(ValueError, match="last_layer"):
    lora.set_llm_mode(stack, "lora", last_layer=("layers", 2))
  # No item 3, no attribute `key`, and a variable, not a module.
  kernel = ("layers", 0, "query", "base", "kernel")
  for path in (("layers", 3), ("layers", 0, "key"), kernel):
    with pytest.raises(ValueError, match=re.escape(repr(path))):
      lora.set_llm_mode(stack, "last", last_layer=path)
  # The checks come first: nothing changed.
  assert lora.set_llm_mode(stack, "lora") == _SHARED_ADAPTERS
  assert isinstance(stack.layers[0].query.base.kernel, nnx.Param)
  assert not isinstance(stack.layers[0].query.base.kernel, nnx.LoRAParam)


def test_google_loader_names_refused(run_main_argv):
  # Its seven LoRA targets: no TPU family has them.
  for mode in _MODES:
    argv = run_main_argv + _TPU + ["--llm_mode", mode]
    with pytest.raises(
        ValueError,
        match=(
            r"^--backend tpu does not support --model_name /ckpt/google/smol:"
            " the GPU path loads it through _load_google_model"
        ),
    ):
      cli.check_tpu_args(
          utilsTrain.parse_args(argv + ["--model_name", "/ckpt/google/smol"])
      )


@pytest.mark.slow
@pytest.mark.parametrize(
    "case,mode,quantification",
    [(c, m, "None") for c in _CASES for m in _MODES]
    + [(c, "last", "4-bit") for c in _CASES],
)
def test_trained_backbone_leaves_match_gpu(case, mode, quantification, ckpts):
  if quantification != "None":
    # run_main.sh's setting; the GPU side needs bitsandbytes (a CPU build).
    pytest.importorskip("bitsandbytes")
  gpu = _gpu_trained(ckpts(case), mode, quantification)
  tpu = _trained(
      _tpu_model(ckpts(case), mode, quantification=quantification).encoder
  )
  assert (len(tpu), sum(map(math.prod, tpu.values()))) == (
      len(gpu),
      sum(map(math.prod, gpu.values())),
  )
  assert sum(p.endswith(("/lora_a", "/lora_b")) for p in tpu) == sum(
      ".lora_" in n for n in gpu
  )
  # On the GPU path, last trains a layer of every family.
  assert bool(gpu) == (mode != "inference")
  if mode == "last":
    # The tiny models have 2 layers; ALBERT's one shared layer keeps its
    # state under layers/0.
    layers = {m[1] if (m := _LAYER.search(p)) else None for p in tpu}
    assert layers == {"0" if case == "albert" else "1"}


@pytest.mark.parametrize("mode", _MODES)
def test_learning_rates_match_gpu(mode, ckpts):
  # Tiny BERT. The GPU path gives every part a lora run's rate.
  llm = gpu_path.predictor(ckpts("bert"), mode=mode)
  args = gpu_path.tiny_args(llm, "--llm_mode", mode)
  model = _tpu_model(ckpts("bert"), mode)
  joint = gpu_path.joint_model(llm, seed=0, args=args)
  gpu, parts = gpu_path.optimizer_parts(joint, args)
  tpu = _tpu_rates(model)
  want = {"canon": [2e-5] * 4, "fusion": _DECAYED, "head": _DECAYED} | (
      {} if mode == "inference" else {"backbone": _DECAYED}
  )
  assert set(gpu) == set(tpu) == set(want)
  # Each weight is in its part's group.
  assert _tpu_parts(model, joint) == {
      name: part for name, part in parts.items() if not name.startswith("llm.")
  }
  for part, rates in want.items():
    np.testing.assert_allclose(gpu[part], rates, rtol=1e-6, err_msg=part)
    np.testing.assert_allclose(tpu[part], rates, rtol=1e-4, err_msg=part)


@pytest.mark.slow
@pytest.mark.parametrize(
    "case,mode,quantification",
    [
        ("bert", "inference", "None"),
        ("bert", "last", "None"),
        ("albert", "last", "None"),
        ("qwen2", "last", "None"),
        ("qwen2", "last", "4-bit"),
        ("qwen2", "lora", "None"),
    ],
)
def test_mode_trains_only_its_leaves(
    case, mode, quantification, ckpts, tmp_path
):
  ds = hf_parity.tiny_family_dataset(ckpts(case), train=4, val=2, test=2)
  config = trainer.TrainConfig(
      output_dir=str(tmp_path),
      backbone=ckpts(case),
      epochs=1,
      batch_size=2,
      precision="fp32",
      seed=0,
      llm_mode=mode,
      quantification=quantification,
  )
  model = trainer.build_model(config, ds)
  trained, before = set(_trained(model)), _values(model)
  result = trainer.train_and_evaluate(config, ds, model)
  moved = {
      path
      for path, value in _values(model).items()
      if not np.array_equal(value, before[path])
  }
  assert result.trainer.train_steps == 2
  assert np.isfinite(result.test_predictions).all()
  assert moved <= trained
  assert {path.split("/")[0] for path in moved} >= {"canon", "fusion", "head"}
  backbone = {path for path in moved if path.startswith("encoder/")}
  assert bool(backbone) == any(path.startswith("encoder/") for path in trained)
  if mode == "last":
    # Qwen2's k bias gets no gradient, so it does not move.
    layer = "0" if case == "albert" else "1"
    assert all(_LAYER.search(path)[1] == layer for path in backbone), backbone


@pytest.mark.parametrize(
    "case,quantification",
    [("qwen2", "4-bit"), ("qwen2", "None"), ("llama", "None")],
)
def test_last_layer_dtypes(case, quantification, ckpts, monkeypatch):
  # The bf16 policy: trained leaves in float32, the computation in bfloat16.
  encoder = _tpu_model(
      ckpts(case), "last", precision="bf16", quantification=quantification
  ).encoder
  trained = nnx.to_flat_state(nnx.state(encoder, nnx.LoRAParam))
  assert {v[...].dtype for _, v in trained} == {np.dtype(jnp.float32)}
  frozen = nnx.to_flat_state(nnx.state(encoder, trainer._FROZEN))
  assert jnp.dtype(jnp.bfloat16) in {v[...].dtype for _, v in frozen}
  seen, attend = [], attention.attend
  monkeypatch.setattr(
      attention,
      "attend",
      lambda q, k, v, *a, **kw: seen.append((q.dtype, k.dtype, v.dtype))
      or attend(q, k, v, *a, **kw),
  )
  ids, mask = map(
      jnp.asarray, hf_parity.decoder_batch((16, 9), 16, left=False)
  )
  # Llama under None: a float32 layer, cast back by the final norm.
  assert encoder(ids, mask, deterministic=True).dtype == jnp.bfloat16
  bf16, f32 = jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)
  if case == "qwen2":
    # Qwen2's trained biases are cast where they are added.
    assert seen == [(bf16,) * 3] * 2
  else:
    # Llama under None: the frozen first layer, then the trained last layer,
    # its float32 k_proj beside the adapted q and v, which the adapters cast
    # to their input's bfloat16. attention._splash casts the three to one
    # dtype for the kernel.
    assert seen == [(bf16,) * 3, (bf16, f32, bf16)]


def test_frozen_weights_line_names_each_dtype():
  # The frozen float32 adapters of inference beside bfloat16 weights: each
  # dtype's size, largest first (sharding_test checks the line of one dtype).
  model = _Holder(
      weights=nnx.Param(jnp.zeros((3, 512), jnp.bfloat16)),  # 3 KiB
      adapters=nnx.Param(jnp.zeros((256,), jnp.float32)),  # 1 KiB
      trained=nnx.LoRAParam(jnp.zeros((2**20,), jnp.float32)),
  )
  sizes = "3.00 KiB in bfloat16 and 1.00 KiB in float32"
  assert runtime.describe_frozen_weights(model, None) == (
      f"[TPU] Frozen weights: {sizes}, on 1 chip."
  )
  # A stand-in mesh: a leaf not on it counts whole on each chip.
  mesh = types.SimpleNamespace(size=4)
  assert runtime.describe_frozen_weights(model, mesh) == (
      f"[TPU] Frozen weights: {sizes}, replicated on 4 chips."
  )
  model.adapters = nnx.Param(jnp.zeros((1024,), jnp.float32))  # 4 KiB
  assert runtime.describe_frozen_weights(model, None) == (
      "[TPU] Frozen weights: 4.00 KiB in float32 and 3.00 KiB in bfloat16,"
      " on 1 chip."
  )


def test_last_layer_notes_follow_quantification(ckpts, run_main_argv, tiny_ds):
  # run_main.sh passes --quantification 4-bit.
  argv = run_main_argv + _TPU + ["--llm_mode", "last"]
  argv += ["--model_name", ckpts("qwen2")]
  notes = cli.check_tpu_args(utilsTrain.parse_args(argv))
  # The general note on --quantification 4-bit stays.
  assert any(
      n.startswith("--quantification 4-bit is ignored under --backend tpu")
      for n in notes
  )
  assert any(
      "keeps its weight matrices frozen, as the GPU path's 4-bit model does"
      in n
      for n in notes
  )
  unquantized = utilsTrain.parse_args(argv + ["--quantification", "None"])
  notes = cli.check_tpu_args(unquantized)
  assert not any("weight matrices" in n for n in notes)
  config = cli.config_from_args(utilsTrain.parse_args(argv), tiny_ds)
  assert config.quantification == "4-bit"


def test_albert_last_note(ckpts, run_main_argv):
  # The GPU path trains ALBERT's one layer group.
  argv = run_main_argv + _TPU + ["--quantification", "None"]
  argv += ["--llm_mode", "last", "--model_name", ckpts("albert")]
  assert cli.check_tpu_args(utilsTrain.parse_args(argv)) == [
      f"--llm_mode last trains {ckpts('albert')}'s one layer group, which all"
      " 2 layers share, as on the GPU path."
  ]
