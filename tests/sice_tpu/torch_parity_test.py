# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The JAX model against the PyTorch model it reproduces: BERT-2 and a decoder.

The PyTorch model is the one `experiments/train.py` builds for `run_main.sh
postgres tpch` with BERT-2 (its `llm_price_finetune` branch): the backbone with
its LoRA adapters (`utilsLLM.QueryPlanPredictor`), Canon and the fusion
(`sice_lib.PRICEEmbedder`) and the head (`sice_lib.LLMPriceJointModel`). The
tests run `train.py`'s own code for it, compiled from its source (importing
`train.py` trains), through `gpu_path.joint_model`, with these changes:

* The backbone is unquantised and float32: with `--quantification None` the GPU
  path loads it in float16.
* The model runs on CPU (`gpu_path.cpu_fp32`) in evaluation mode, whatever the
  machine has.
* The weights are made non-trivial. Seeded noise goes on every trainable tensor
  that starts constant (LoRA B, the fusion's output layers, LayerNorms,
  attention biases): untouched, LoRA and the fusion blocks would add nothing.
  With BERT-2, the head's weights on the plan embedding get a gain: the plan is
  a mean of unit vectors, about 12 times smaller in norm than the statistics
  embedding. Without the gain, a 1 % error in LoRA's scaling or in the fusion's
  output layers, BERT's LayerNorm epsilon at 1e-5 instead of 1e-12, or GELU
  replaced by its tanh approximation each move a prediction by 0.4 to 1.7
  times the tolerance below, and with it by 5 to 9.5 times (measured by making
  each change in the PyTorch model).

`bert.load_torch_weights` and `model.load_torch_state_dicts` copy its weights
into the model `trainer.build_model` builds under the float32 precision policy,
and both models predict the first 8 TPC-H test rows: the PyTorch model through
the GPU path's collate function and `forward_per_window`, the JAX model from the
hand-off's dataset through `data.eval_batches` and `trainer.predict`. On CPU
(JAX 0.11.2, torch 2.7.0) the predictions differ by at most 1.2e-7, 2.5e-7
relative, which is 40 times inside the tolerance. The head's inputs z (the
plan embedding, then the statistics embedding: `forward_embeddings` and
`SiceModel.embed`) differ by 7.4e-7 to 7.6e-7 relative, for a bound of 3e-6.

`test_decoder_forward_matches_pytorch_fp32` shows that both paths read a causal
decoder alike: each window as the mean of its fused real tokens, L2-normalised,
then the mean over the plan's windows, cut alike. The PyTorch model is
`train.py`'s with `run_main.sh`'s model options (`gpu_path.tiny_args`) around a
tiny Qwen2 (`tiny_hf`): 128 positions, so windows of 128 tokens, 102 apart,
and no BOS (`model_test.DecoderPoolingTest` and `gpu_decoder_test` show that
each path counts a BOS). Five plans are one window long, three are 5, 28 and
35 windows long. The JAX model loads the checkpoint itself and the PyTorch
model's LoRA (`decoder.load_peft_lora`), Canon, fusion and head; its dataset
holds the plans as the hand-off tokenises them. The predictions differ by at
most 6e-8, 85 times inside the tolerance. z's halves have bounds of their own,
as the statistics half (norm 11.7) dominates z's norm and the plan half's is
at most 1: the plan half differs by 4.8e-7 relative, for a bound of 1e-5, and
the statistics half by 9.5e-7 to 9.9e-7, for 3e-6. A 0.1 % error in LoRA's
scaling (the JAX model's B times 1.001) moves the plan half by 19 times its
bound and the predictions by 0.2 times their tolerance.

The bounds on the statistics embedding are three times float32 rounding: in
both tests, each path's statistics embedding is 5.7e-7 to 8.0e-7 from the
float64 one (PyTorch's Canon in float64), and the decoder's statistics
half computed under `nnx.jit` was up to 1.06e-6 from PyTorch's, so 3e-6 keeps
2.8 times over the largest. The errors the check is meant for, about 1e-3 in
LoRA, the fusion or a backbone weight, exceed them by orders of magnitude.

`test_predictor_call_matches_train_py` pins `gpu_path.predictor` to `train.py`:
`QueryPlanPredictor` receives the same arguments from both, `train.py`'s call
compiled from its syntax tree with `run_main.sh`'s `--llm_mode lora`,
unquantised.

The BERT-2 test needs `queryPlans/tpch` and the BERT-2 checkpoint (in the
Hugging Face cache, or downloaded); every test needs torch.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping, Sequence
import json
import os
import types
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

# pylint: disable=g-import-not-at-top
import gpu_path
import model_family
from sice_tpu import bert
from sice_tpu import data
from sice_tpu import decoder
from sice_tpu import handoff
from sice_tpu import model as sice_model
from sice_tpu import precision
from sice_tpu import trainer
import tiny_hf
import utilsLLM
# pylint: enable=g-import-not-at-top

pytestmark = pytest.mark.usefixtures("experiments_cwd")

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_TRAIN_PY = os.path.join(_ROOT, "experiments", "train.py")
# Position of the test dataset in the tuple `utilsTrain.load_data` returns.
_TEST_DATASET = 12
_ROWS = 8
_POLICY = "fp32"
# Gain on the head's weights on the plan embedding: its norm is below 1 (a mean
# of unit vectors) and the statistics embedding's is about 12.
_PLAN_GAIN = 12.0
# Trainable parameters of the paper model with BERT-2: LoRA 16,384, Canon
# 11,108,432, fusion 1,710,848 and head 9,969,665.
_TRAINABLE_PARAMETERS = 22_805_329
# Plans for the tiny Qwen2 (a token per character, no BOS) in its windows of
# 128 tokens: five of one window (52 to 88 tokens), then three longer ones
# (2,830, 3,541 and 489 tokens: 28, 35 and 5 windows, each last one partly
# filled).
_DECODER_PLANS = (
    *gpu_path.SHORT_PLANS,
    *(
        json.dumps({"Node Type": "Seq Scan", "Relation Name": r})
        for r in ("orders", "customer", "nation")
    ),
    *gpu_path.LONG_PLANS,
    json.dumps({
        "Node Type": "Hash Join",
        "Plans": json.loads(gpu_path.LONG_PLANS[0])["Plans"][:4],
    }),
)


@pytest.fixture(autouse=True)
def _cpu_fp32() -> Iterator[None]:
  """Runs the GPU path's code on CPU, its backbone loaded in float32."""
  with gpu_path.cpu_fp32():
    yield


def _build_torch_sice(args: Any) -> Any:
  """The PyTorch joint model of BERT-2, float32 on CPU, in evaluation mode.

  Args:
    args: The `train.py` arguments after data preparation.

  Returns:
    The `LLMPriceJointModel` that `train.py` builds, with `gpu_path`'s
    non-trivial weights and the head's weights on the plan embedding
    multiplied by `_PLAN_GAIN`.
  """
  model = gpu_path.joint_model(
      gpu_path.predictor(args.model_name), seed=0, args=args
  )
  assert {p.dtype for p in model.parameters()} == {torch.float32}
  trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
  assert trainable == _TRAINABLE_PARAMETERS
  # The noise reached the tensors that start at 0.
  parameters = dict(model.named_parameters())
  lora_b = [p for name, p in parameters.items() if ".lora_B." in name]
  assert lora_b and all(torch.any(p != 0) for p in lora_b)
  fusion_output = parameters["price.cross_attn_blocks.1.feed_forward.2.weight"]
  assert torch.any(fusion_output != 0)
  with torch.no_grad():
    model.mlp.out_mlp1.weight[:, : args.embed_size] *= _PLAN_GAIN
  return model


def _strip(state: Mapping[str, Any], prefix: str) -> dict[str, Any]:
  return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


def _load_torch_weights(
    model: sice_model.SiceModel, torch_model: Any
) -> list[str]:
  """Copies the PyTorch joint model's weights into a JAX model.

  Args:
    model: The JAX model, with Canon, fusion and head of the PyTorch model's
      shapes.
    torch_model: The PyTorch joint model.

  Returns:
    The frozen backbone tensors that the copy changed: those the JAX model had
    loaded from the pretrained checkpoint that differ from the PyTorch model's.
  """
  state = {k: v.detach().numpy() for k, v in torch_model.state_dict().items()}
  backbone = _strip(state, "llm.model.")
  price, mlp = _strip(state, "price."), _strip(state, "mlp.")
  assert len(backbone) + len(price) + len(mlp) == len(state)
  pretrained = bert.export_torch_weights(model.encoder)
  bert.load_torch_weights(model.encoder, backbone, require_all_frozen=True)
  sice_model.load_torch_state_dicts(model, price=price, mlp=mlp)
  loaded = bert.export_torch_weights(model.encoder)
  return [
      name
      for name in loaded
      if ".lora_" not in name
      and not np.array_equal(pretrained[name], loaded[name])
  ]


def _relative(a: np.ndarray, b: np.ndarray) -> float:
  """The relative L2 distance of `a` from `b`, |a - b| / |b|."""
  return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _head_inputs(
    model: sice_model.SiceModel, batches: Sequence[Mapping[str, np.ndarray]]
) -> np.ndarray:
  """The JAX model's head input z of the real rows of `batches`.

  Args:
    model: The JAX model.
    batches: Batches of `data.eval_batches`.

  Returns:
    float32 z [rows, D + 512] in evaluation mode (`SiceModel.embed`), one row
    per real (weight > 0) row, in order.
  """
  parts = []
  for batch in batches:
    z = model.embed(
        **{k: batch[k] for k in data.MODEL_INPUT_KEYS}, deterministic=True
    )
    parts.append(np.asarray(z)[np.asarray(batch["weights"]) > 0])
  return np.concatenate(parts)


def _synthetic_dataset(
    tokenizer: Any, texts: Sequence[str]
) -> data.SiceDataset:
  """A postgres/tpch dataset of `texts`, every row in the test split.

  The texts are tokenised as the hand-off tokenises them
  (`handoff._token_arrays`) and cut into the tokenizer's windows
  (`handoff.window_spec`). The run times go from 2 to 200 ms, and the Canon
  inputs are `gpu_path.canon_items`': one clause with one token of each kind,
  all-zero features.

  Args:
    tokenizer: The backbone's tokenizer (`handoff.load_tokenizer`).
    texts: Plan texts, in row order.

  Returns:
    The dataset.
  """
  n = len(texts)
  # pylint: disable-next=protected-access
  token_ids, token_offsets = handoff._token_arrays(tokenizer, texts)
  return data.SiceDataset(
      token_ids=token_ids,
      token_offsets=token_offsets,
      window=handoff.window_spec(tokenizer),
      labels=np.geomspace(2.0, 200.0, n),
      canon_x=np.zeros((n, 1, sum(data.CANON_TOKEN_WIDTHS)), np.float32),
      canon_mask=np.ones((n, 1, 5), np.float32),
      canon_counts=np.ones((n, 4), np.float32),
      canon_num_clauses=np.ones(n, np.int32),
      split=np.full(n, data.SPLITS["test"], np.int8),
      canon_dims=(1, 1, 1, 1, 1),
      normalizer=data.Normalizer(1.0, 1000.0),
      meta={"system": "postgres", "workload": "tpch", "labels_unit": "ms"},
  )


def test_forward_matches_pytorch_fp32(tpch_reference):
  # The PyTorch model's predictions for the first test rows.
  torch_model = _build_torch_sice(tpch_reference.argsP)
  test_set = tpch_reference.result[_TEST_DATASET]
  x, y = gpu_path.collate([test_set[i] for i in range(_ROWS)])
  with torch.no_grad():
    preds_torch = torch_model(x)[:, 0].numpy()

  # The JAX dataset's rows are the same plans, with the same labels.
  ds = handoff.dataset_from_reference(
      tpch_reference.result,
      tpch_reference.argsP,
      tpch_reference.tokenizer,
      system="postgres",
      workload="tpch",
  )
  rows = ds.indices("test")[:_ROWS]
  for row, text in zip(rows, x[0]):
    tokens = tpch_reference.tokenizer.encode(text, add_special_tokens=True)
    np.testing.assert_array_equal(ds.tokens(row), tokens)
  np.testing.assert_array_equal(ds.norm_labels[rows], y[:, 0].numpy())

  # The JAX model, holding the PyTorch model's weights.
  config = trainer.TrainConfig(
      output_dir="", backbone=tpch_reference.argsP.model_name, precision=_POLICY
  )
  jax_model = trainer.build_model(config, ds)
  changed = _load_torch_weights(jax_model, torch_model)
  # Both load the pretrained float32 backbone: the copy changes LoRA's alone.
  assert not changed, f"pretrained backbone tensors differ: {changed[:5]}"
  batches = data.eval_batches(ds, rows, batch_size=_ROWS)
  with precision.default_matmul_precision(precision.policy_for(_POLICY)):
    preds_jax = trainer.predict(jax_model, batches)

  np.testing.assert_allclose(preds_jax, preds_torch, rtol=1e-5, atol=1e-7)
  # The head's input z: the plan embedding, then the statistics embedding.
  with torch.no_grad():
    z_torch = torch_model.forward_embeddings(x).numpy()
  with precision.default_matmul_precision(precision.policy_for(_POLICY)):
    z_jax = _head_inputs(jax_model, batches)
  # Float32 rounding: the paths are 7.4e-7 to 7.6e-7 apart, each path 5.7e-7
  # to 8.0e-7 from float64 (PyTorch's Canon in float64), and the decoder
  # test's statistics half reached 1.06e-6 computed under nnx.jit; 3e-6
  # keeps 2.8 times over the largest.
  assert _relative(z_jax, z_torch) <= 3e-6


@pytest.mark.slow
def test_decoder_forward_matches_pytorch_fp32(tmp_path_factory):
  # The PyTorch model around a tiny Qwen2: the window rule gives it windows of
  # its 128 positions, and each fused window is read as the mean of its real
  # tokens.
  ckpt = str(tiny_hf.make_checkpoint("qwen2", tmp_path_factory.mktemp("ckpt")))
  llm = gpu_path.predictor(ckpt)
  torch_model = gpu_path.joint_model(llm, seed=0)
  assert llm.tokenizer.model_max_length == 128 and torch_model.llm_mean_pool
  preds_torch = gpu_path.predictions(torch_model, _DECODER_PLANS)
  z_torch = gpu_path.head_input(torch_model, _DECODER_PLANS)

  # The JAX dataset's rows are the same tokens, cut into the same windows.
  ds = _synthetic_dataset(handoff.load_tokenizer(ckpt), _DECODER_PLANS)
  assert (ds.window.length, ds.window.stride) == (128, 102)
  for row, text in enumerate(_DECODER_PLANS):
    np.testing.assert_array_equal(
        ds.tokens(row), llm.tokenizer.encode(text, add_special_tokens=True)
    )

  # The JAX model, holding the PyTorch model's LoRA, Canon, fusion and head.
  config = trainer.TrainConfig(output_dir="", backbone=ckpt, precision=_POLICY)
  jax_model = trainer.build_model(config, ds)
  assert jax_model.config.mean_pool
  state = {k: v.detach().numpy() for k, v in torch_model.state_dict().items()}
  backbone = _strip(state, "llm.model.")
  decoder.load_peft_lora(
      jax_model.encoder, {k: v for k, v in backbone.items() if ".lora_" in k}
  )
  sice_model.load_torch_state_dicts(
      jax_model, price=_strip(state, "price."), mlp=_strip(state, "mlp.")
  )
  rows = np.arange(len(_DECODER_PLANS))
  batches = data.eval_batches(ds, rows, batch_size=len(_DECODER_PLANS))
  with precision.default_matmul_precision(precision.policy_for(_POLICY)):
    preds_jax = trainer.predict(jax_model, batches)
    z_jax = _head_inputs(jax_model, batches)

  np.testing.assert_allclose(preds_jax, preds_torch, rtol=1e-5, atol=1e-7)
  d = llm.hidden_dim
  assert _relative(z_jax[:, :d], z_torch[:, :d]) <= 1e-5  # the plan half
  # The statistics half, at float32 rounding: the paths are 9.5e-7 to 9.9e-7
  # apart, each path 5.7e-7 to 8.0e-7 from float64 (PyTorch's Canon in
  # float64), and 8.8e-7 to 1.06e-6 apart with z computed under nnx.jit;
  # 3e-6 keeps 2.8 times over the largest.
  assert _relative(z_jax[:, d:], z_torch[:, d:]) <= 3e-6


def test_predictor_call_matches_train_py(monkeypatch):
  # `gpu_path.predictor`'s call of `QueryPlanPredictor`, recorded.
  calls = []

  def record(*args: Any, **kwargs: Any) -> None:
    calls.append((args, kwargs))

  monkeypatch.setattr(utilsLLM, "QueryPlanPredictor", record)
  gpu_path.predictor("ckpt")
  # `train.py`'s call, compiled from its source, with the arguments that
  # `gpu_path.predictor`'s defaults stand for (the helper is unquantised).
  with open(_TRAIN_PY, encoding="utf-8") as f:
    tree = ast.parse(f.read(), filename=_TRAIN_PY)
  (call,) = [
      n
      for n in ast.walk(tree)
      if isinstance(n, ast.Call) and ast.unparse(n.func) == "QueryPlanPredictor"
  ]
  args = types.SimpleNamespace(
      model_name="ckpt", llm_mode="lora", quantification="None"
  )
  names = {
      "QueryPlanPredictor": record,
      "argsP": args,
      "model_family": model_family,
  }
  # pylint: disable-next=eval-used
  eval(compile(ast.Expression(call), _TRAIN_PY, "eval"), names)
  assert calls[0] == calls[1]
