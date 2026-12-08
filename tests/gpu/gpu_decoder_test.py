# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The GPU path's causal decoders: the window rule, right padding, mean readout.

A causal decoder's hidden state at position 0 depends only on its window's
first token. So `QueryPlanPredictor` gives a causal decoder
(`model_family.is_causal_decoder`) windows of the model's own input length
(`model_family.window_length`), padded on the right, and the joint model of
`run_main.sh`'s configuration reads each of its fused windows as the mean of
the window's real tokens, BOS included, before the L2 normalisation and the
mean over the plan's windows (`LLMPriceJointModel.llm_mean_pool`). Encoders
keep their loaders' windows, their padding side and the position-0 readout
(`gpu_encoder_golden_test.py` checks their outputs bit for bit).

The models are the GPU path's own (`gpu_path`), on CPU in float32, around the
tiny checkpoints of conftest's `tiny_dir`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import pathlib

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import transformers

import gpu_path
import make_encoder_golden
import sice_lib
from sice_tpu import handoff
import tiny_hf
import utilsLLM

DECODERS = ("qwen2", "llama", "gpt_neo", "gpt_neox", "opt")

# PEFT's notice that the GPU path's GPT-2 loader (`_load_gpt2_model`, left as
# it was) leaves LoRA's `fan_in_fan_out` False for GPT-2's Conv1D
# projections, which PEFT then sets to True itself.
pytestmark = pytest.mark.filterwarnings(
    "ignore:fan_in_fan_out is set to False but the target module is `Conv1D`"
    ":UserWarning"
)

# conftest's `tiny_dir` while a test runs (`_tiny_dir_for_helpers`).
_tiny_dir: Callable[[str], str] | None = None


@pytest.fixture(autouse=True)
def _tiny_dir_for_helpers(tiny_dir: Callable[[str], str]) -> Iterator[None]:
  """Lets `_model`, which takes a model type, find its tiny checkpoint."""
  global _tiny_dir  # pylint: disable=global-statement
  _tiny_dir = tiny_dir
  yield
  _tiny_dir = None


def _model(t: str, *extra: str) -> torch.nn.Module:
  """`train.py`'s joint model around the tiny `t` checkpoint (`gpu_path`).

  Args:
    t: A model type of `tiny_hf.MODEL_TYPES`.
    *extra: More `train.py` arguments (`gpu_path.tiny_args`).

  Returns:
    The joint model, seeded 0, in evaluation mode.
  """
  llm = gpu_path.predictor(_tiny_dir(t))
  return gpu_path.joint_model(
      llm, seed=0, args=gpu_path.tiny_args(llm, *extra)
  )


def _fused(
    model: torch.nn.Module, texts: Sequence[str]
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, int]:
  """The LLM half of one batch and what the fusion's readout reads.

  Args:
    model: The joint model (`_model`).
    texts: One batch of plan texts.

  Returns:
    `(half, w, masks, owner, B)`: `gpu_path.llm_half(model, texts)`; the
    output of the last fusion block in that call, the fused plan tokens
    [Nw, T, D]; and the windows' masks [Nw, T], their owners [Nw] and the
    number of texts of `model.llm.forward_per_window(texts)`.
  """
  states = []
  hook = model.price.cross_attn_blocks[-1].register_forward_hook(
      lambda module, args, output: states.append(output)
  )
  try:
    half = gpu_path.llm_half(model, texts)
  finally:
    hook.remove()
  (w,) = states
  with torch.no_grad():
    _, _, masks, owner, B = model.llm.forward_per_window(list(texts))
  return half, w, masks, owner, B


def _mean_readout(
    w: torch.Tensor, masks: torch.Tensor, owner: torch.Tensor, B: int
) -> torch.Tensor:
  """Each window's mean of its fused real tokens, L2, then each plan's mean."""
  m = masks.to(w.dtype)[..., None]
  return sice_lib._segment_mean(  # pylint: disable=protected-access
      F.normalize((w * m).sum(1) / m.sum(1), p=2, dim=1), owner, B
  )


def _position0(
    llm: utilsLLM.QueryPlanPredictor, ids: Sequence[int]
) -> torch.Tensor:
  """The backbone's last hidden state at position 0 of one sequence of ids."""
  backbone = llm.model.get_base_model()
  if type(backbone).__name__.endswith("ForCausalLM"):  # Llama's loader
    backbone = backbone.model
  with torch.no_grad():
    return backbone(input_ids=torch.tensor([ids])).last_hidden_state[0, 0]


def _left_padded(
    t: str, tmp_path_factory: pytest.TempPathFactory
) -> pathlib.Path:
  """A fresh tiny `t` checkpoint whose tokenizer pads on the left."""
  # The parent's name names no model family (the loaders' routing).
  path = tiny_hf.make_checkpoint(t, tmp_path_factory.mktemp("left"))
  # Saved only as a loading argument; the attribute set later is not.
  tokenizer = transformers.AutoTokenizer.from_pretrained(
      path, padding_side="left"
  )
  tokenizer.save_pretrained(path)
  return path


def _train(
    model: torch.nn.Module, steps: int
) -> tuple[np.ndarray, dict[str, float], dict[str, bool]]:
  """Trains `model` for `steps` steps on one batch of the four plans.

  In training mode: Adam (learning rate 1e-3) on the trainable tensors, the
  MSE against the labels 0.2, 0.4, 0.6 and 0.8, the gradients clipped to norm
  5.

  Args:
    model: The joint model (`_model`).
    steps: The number of steps.

  Returns:
    `(losses, grad, moved)`: the loss of each step; per trainable tensor, by
    name, its largest absolute gradient at the first step (0 without one) and
    whether training changed it.
  """
  x, y = gpu_path.collate(
      gpu_path.canon_items(
          gpu_path.SHORT_PLANS + gpu_path.LONG_PLANS,
          labels=(0.2, 0.4, 0.6, 0.8),
      )
  )
  named = {n: p for n, p in model.named_parameters() if p.requires_grad}
  params = list(named.values())
  start = {n: p.detach().clone() for n, p in named.items()}
  optimizer = torch.optim.Adam(params, lr=1e-3)
  model.train()
  losses, grad = [], {}
  for step in range(steps):
    optimizer.zero_grad()
    loss = F.mse_loss(model(x), y)
    loss.backward()
    if step == 0:
      grad = {
          n: 0.0 if p.grad is None else p.grad.abs().max().item()
          for n, p in named.items()
      }
    torch.nn.utils.clip_grad_norm_(params, 5.0)
    optimizer.step()
    losses.append(loss.item())
  moved = {n: not torch.equal(p, start[n]) for n, p in named.items()}
  return np.array(losses), grad, moved


@pytest.mark.parametrize("t", tiny_hf.MODEL_TYPES)
def test_causal_flag_matches_measured_causality(t, tiny_dir):
  llm = gpu_path.predictor(tiny_dir(t))
  assert llm.is_causal_decoder is torch.equal(
      _position0(llm, [5, 40, 41, 42, 43, 44]),
      _position0(llm, [5, 60, 61, 62, 63, 64]),
  )


@pytest.mark.parametrize(
    "t,length",
    [
        *((t, 128) for t in DECODERS + ("gpt2",)),
        ("bert", 512),
        ("modernbert", 1024),
    ],
)
def test_decoder_window_and_padding(t, length, tmp_path_factory):
  tok = gpu_path.predictor(str(_left_padded(t, tmp_path_factory))).tokenizer
  assert (tok.model_max_length, tok.padding_side) == (
      length,
      "right" if length == 128 else "left",
  )


@pytest.mark.parametrize("t", DECODERS)
def test_decoder_readout_is_masked_mean(t, tiny_dir):
  model = _model(t)
  for texts in (
      gpu_path.SHORT_PLANS,
      gpu_path.SHORT_PLANS[:1] + gpu_path.LONG_PLANS,
  ):
    half, w, masks, owner, B = _fused(model, texts)
    np.testing.assert_allclose(
        half, _mean_readout(w, masks, owner, B), rtol=0, atol=1e-6
    )
  if t in ("llama", "opt"):  # BOS opens window 0 and is one of its real tokens
    tokenizer = model.llm.tokenizer
    assert (
        tokenizer.encode(gpu_path.SHORT_PLANS[0])[0] == tokenizer.bos_token_id
    )


# Besides gpu_encoder_golden_test.test_gpu_encoders_unchanged.
@pytest.mark.parametrize("t", make_encoder_golden.ENCODER_TYPES)
def test_encoder_readout_unchanged(t, tiny_dir):
  model = _model(t)
  assert model.llm.is_causal_decoder is False and model.llm_mean_pool is False
  half, w, _, owner, B = _fused(model, gpu_path.SHORT_PLANS)
  np.testing.assert_array_equal(
      half,
      sice_lib._segment_mean(  # pylint: disable=protected-access
          F.normalize(w[:, 0, :], p=2, dim=1), owner, B
      ),
  )


@pytest.mark.parametrize("t", DECODERS + ("gpt2",))
def test_decoders_see_the_whole_plan(t, tiny_dir):
  model = _model(t)
  assert (
      len({model.llm.tokenizer.encode(p)[0] for p in gpu_path.SHORT_PLANS})
      == 1
  )
  half = gpu_path.llm_half(model, gpu_path.SHORT_PLANS)
  # Exactly 0.0 with the position-0 readout.
  assert np.abs(half[0] - half[1]).max() > 1e-4


# The right-padded text path, and token-id windows.
@pytest.mark.parametrize("t", DECODERS)
def test_decoder_padding_and_window_invariance(t, tiny_dir):
  model, a = _model(t), gpu_path.SHORT_PLANS[0]
  for batch in ([a, gpu_path.SHORT_PLANS[1]], [a, gpu_path.LONG_PLANS[0]]):
    np.testing.assert_allclose(
        gpu_path.llm_half(model, batch)[0],
        gpu_path.llm_half(model, [a])[0],
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.parametrize("t", ("qwen2", "opt"))
def test_mean_readout_under_bi(t, tiny_dir):
  half, w, masks, owner, B = _fused(
      _model(t, "--cross_attn_direction", "bi"),
      gpu_path.SHORT_PLANS[:1] + gpu_path.LONG_PLANS,
  )
  np.testing.assert_allclose(
      half, _mean_readout(w, masks, owner, B), rtol=0, atol=1e-6
  )


@pytest.mark.slow
@pytest.mark.parametrize("t", DECODERS + ("bert",))
def test_gpu_training_steps_per_family(t, tiny_dir):
  losses, grad, moved = _train(_model(t), steps=6)
  assert np.isfinite(losses).all()
  assert all(grad[n] > 0 for n in grad if ".lora_" in n)
  # The attention's query, key and norm1 get exactly 0.
  assert max(grad[n] for n in grad if "cross_attn_blocks" in n) > 0
  assert all(
      moved[n]
      for n in moved
      if ".lora_" in n
      or ("cross_attn_blocks" in n and "feed_forward.2" in n)
  )


@pytest.mark.parametrize("t", tiny_hf.MODEL_TYPES)
def test_both_paths_agree_on_windows(t, tiny_dir):
  checkpoint = tiny_dir(t)
  llm, tpu = gpu_path.predictor(checkpoint), handoff.load_tokenizer(checkpoint)
  for attr in ("model_max_length", "padding_side", "pad_token_id"):
    assert getattr(tpu, attr) == getattr(llm.tokenizer, attr), attr
  config = transformers.AutoConfig.from_pretrained(checkpoint)
  assert handoff.output_width(config) == llm.hidden_dim
