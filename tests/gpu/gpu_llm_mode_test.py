# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The GPU path's `--llm_mode`: what each mode trains, and at which rates.

* `last` trains the last block of the backbone's layer stack in every family:
  the last item of the shallowest non-empty `nn.ModuleList` whose items are
  all of one class (`utilsLLM.last_layer`). For ALBERT that is its one layer
  group, which all its layers share. Under 4-bit quantisation only the
  block's floating-point tensors train: bitsandbytes' integer weights stay
  frozen.
* Every part of the joint model trains at a `lora` run's rate, whatever the
  language model's optimizer group holds (`trainer.group_lambdas`): Canon at
  2e-5; the fusion, the head and a trained backbone at 1e-4, times 0.9 every
  20 epochs. Handed out by the groups' positions, the lambdas shifted onto
  other parts when a group was empty: an `inference` run trained Canon at
  1e-3 with the step decay and the fusion at a constant 2e-6. The
  plan-selection harness's copy of that code (`plan_selection.models.sice`)
  hands them out the same way.

The models are the GPU path's own (`gpu_path`), on CPU in float32, around the
tiny checkpoints of conftest's `tiny_dir`, which have 2 layers.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
from torch import nn
import transformers

import gpu_path
from plan_selection.models import sice as harness
import tiny_hf
import utilsLLM

# PEFT's notice that the GPU path's GPT-2 loader (`_load_gpt2_model`, left as
# it was) leaves LoRA's `fan_in_fan_out` False for GPT-2's Conv1D
# projections, which PEFT then sets to True itself.
pytestmark = pytest.mark.filterwarnings(
    "ignore:fan_in_fan_out is set to False but the target module is `Conv1D`"
    ":UserWarning"
)

# The step decay of a 1e-4 base rate at epochs 0, 19, 20 and 45.
_DECAYED = [1e-4, 1e-4, 9e-5, 8.1e-5]
# Each tiny model's last layer (of 2), and its tensors and elements under
# --quantification None.
_LAST = {
    "bert": ("base_model.model.encoder.layer.1", 20, 35520),
    "roberta": ("base_model.model.encoder.layer.1", 20, 35520),
    "electra": ("base_model.model.encoder.layer.1", 20, 35520),
    "deberta-v2": ("base_model.model.encoder.layer.1", 20, 35520),
    "albert": ("base_model.model.encoder.albert_layer_groups.0", 20, 35520),
    "mobilebert": ("base_model.model.encoder.layer.1", 32, 17376),
    "modernbert": ("base_model.model.layers.1", 8, 43136),
    "qwen2": ("base_model.model.layers.1", 16, 38912),
    "llama": ("base_model.model.model.layers.1", 13, 38784),
    "gpt_neo": ("base_model.model.h.1", 17, 35328),
    "gpt_neox": ("base_model.model.layers.1", 14, 35520),
    "opt": ("base_model.model.decoder.layers.1", 20, 35520),
    "gpt2": ("base_model.model.h.1", 18, 38080),
}
# The tensors of the last layer that train under --quantification 4-bit.
_4BIT = {
    "bert": 14, "roberta": 14, "electra": 14, "deberta-v2": 14, "albert": 14,
    "mobilebert": 23, "modernbert": 4, "qwen2": 9, "llama": 6, "gpt_neo": 11,
    "gpt_neox": 10, "opt": 14, "gpt2": 14,
}  # fmt: skip


@pytest.mark.parametrize("t", tiny_hf.MODEL_TYPES)
def test_last_trains_the_last_layer_of_every_family(t, tiny_dir, capsys):
  layer, tensors, elements = _LAST[t]
  llm = gpu_path.predictor(tiny_dir(t), mode="last")
  trained = {n for n, p in llm.model.named_parameters() if p.requires_grad}
  # Before the fix: empty but for llama.
  assert trained == {
      n for n, _ in llm.model.named_parameters() if n.startswith(layer + ".")
  }, t
  assert len(trained) == tensors and utilsLLM.last_layer(llm.model)[0] == layer
  shared = ", the layer group all 2 layers share" if t == "albert" else ""
  assert (
      f"[llm_mode last] Training {layer}{shared}: {tensors} tensors,"
      f" {elements:,} elements"
  ) in capsys.readouterr().out


# run_main.sh's --quantification.
@pytest.mark.slow
@pytest.mark.parametrize("t", tiny_hf.MODEL_TYPES)
def test_last_under_4bit_trains_the_floating_point_tensors(t, tiny_dir):
  pytest.importorskip("bitsandbytes")
  llm, layer = (
      gpu_path.predictor(tiny_dir(t), mode="last", quantification="4-bit"),
      _LAST[t][0],
  )
  trained = {n for n, p in llm.model.named_parameters() if p.requires_grad}
  assert trained == {
      n
      for n, p in llm.model.named_parameters()
      if n.startswith(layer + ".") and p.is_floating_point()
  }
  # The weight matrices are bitsandbytes' uint8 and stay frozen.
  assert len(trained) == _4BIT[t]


# A multimodal Gemma 3 (google/gemma-3-4b, 12b, 27b), which keeps its layer
# count in `text_config`; the name routes it to `_load_google_model`.
def test_last_reads_a_nested_layer_count(tmp_path, capsys):
  tokenizer = tiny_hf.char_tokenizer("llama", None)
  text = transformers.Gemma3TextConfig(
      vocab_size=max(len(tokenizer), 300), hidden_size=64,
      intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
      num_key_value_heads=1, head_dim=32, max_position_embeddings=512,
      sliding_window=64, pad_token_id=tokenizer.pad_token_id,
      eos_token_id=tokenizer.eos_token_id, bos_token_id=tokenizer.bos_token_id,
  )  # fmt: skip
  vision = transformers.SiglipVisionConfig(
      hidden_size=32, intermediate_size=64, num_hidden_layers=1,
      num_attention_heads=2, image_size=28, patch_size=14,
  )  # fmt: skip
  config = transformers.Gemma3Config(
      text_config=text.to_dict(),
      vision_config=vision.to_dict(),
      mm_tokens_per_image=4,
  )
  path = tmp_path / "gemma-3-tiny"
  transformers.AutoModelForCausalLM.from_config(config).save_pretrained(path)
  tokenizer.save_pretrained(path)
  llm = gpu_path.predictor(str(path), mode="last")
  layer = "base_model.model.model.language_model.layers.1"
  (line,) = [
      s
      for s in capsys.readouterr().out.splitlines()
      if s.startswith("[llm_mode last] Training ")
  ]
  # Before the fix: an AttributeError, as Gemma3Config has no
  # num_hidden_layers.
  assert line.startswith(f"[llm_mode last] Training {layer}:"), line
  assert "share" not in line
  trained = {n for n, p in llm.model.named_parameters() if p.requires_grad}
  assert trained and trained == {
      n for n, _ in llm.model.named_parameters() if n.startswith(layer + ".")
  }


# The shallowest one-class ModuleList; deeper and mixed lists do not count.
def test_the_layer_stack_is_found_generically():
  lin = lambda n: nn.ModuleList([nn.Linear(2, 2) for _ in range(n)])
  model = nn.Module()
  model.misc = nn.ModuleList([nn.Linear(2, 2), nn.ReLU()])
  model.encoder = nn.Module()
  model.encoder.layer = nn.ModuleList(
      [nn.Sequential(nn.Linear(2, 2)) for _ in range(3)]
  )
  model.encoder.layer[0].add_module("ffn", lin(5))
  assert utilsLLM.last_layer(model)[0] == "encoder.layer.2"
  tie = nn.Module()
  tie.a, tie.b = lin(2), lin(3)
  with pytest.raises(ValueError, match=r"'a'.*'b'"):
    utilsLLM.last_layer(tie)
  with pytest.raises(ValueError, match="Linear"):
    utilsLLM.last_layer(nn.Linear(2, 2))


# Tiny BERT, with and without a language-model group.
@pytest.mark.parametrize("mode", ["inference", "lora", "last"])
def test_every_part_trains_at_its_lora_rate(mode, tiny_dir):
  llm = gpu_path.predictor(tiny_dir("bert"), mode=mode)
  args = gpu_path.tiny_args(llm, "--llm_mode", mode)
  model = gpu_path.joint_model(llm, seed=0, args=args)
  rates, _ = gpu_path.optimizer_parts(model, args)
  want = {"canon": [2e-5] * 4, "fusion": _DECAYED, "head": _DECAYED} | (
      {} if mode == "inference" else {"backbone": _DECAYED}
  )
  # last before the fix: no backbone part, as BERT's layers did not train.
  assert set(rates) == set(want)
  # inference before the fix: Canon [1e-3, 1e-3, 9e-4, 8.1e-4], the fusion
  # [2e-6] * 4.
  for part, expected in want.items():
    np.testing.assert_allclose(rates[part], expected, rtol=1e-6, err_msg=part)
  # The separate-schedule branch: --price_lr_schedule other than
  # --lr_schedule, reached without --price_random_init.
  if mode != "last":
    separate = copy.copy(args)
    separate.price_random_init, separate.price_lr_schedule = False, "cosine"
    rates, _ = gpu_path.optimizer_parts(model, separate)
    # Canon's base: 2.85e-5.
    cosine = [
        2.85e-5 * max(1e-7, 0.5 * (1 + math.cos(math.pi * e / args.num_epoch)))
        for e in (0, 19, 20, 45)
    ]
    # inference before the fix: the fusion got the cosine, Canon the step decay.
    for part, expected in (want | {"canon": cosine}).items():
      np.testing.assert_allclose(
          rates[part], expected, rtol=1e-6, err_msg=part
      )


def _harness_setup(model, args):
  """The plan-selection harness's persistent optimizer and scheduler."""
  optimizer = harness.build_optimizer(model, args)
  scheduler = harness.build_scheduler(
      optimizer, args, int(args.num_epoch), model
  )
  return optimizer, scheduler


# Its pinned configuration is lora's; inference has no language-model group.
@pytest.mark.parametrize("mode", ["inference", "lora"])
def test_plan_selection_harness_gives_every_part_its_lora_rate(mode, tiny_dir):
  llm = gpu_path.predictor(tiny_dir("bert"), mode=mode)
  args = gpu_path.tiny_args(llm, "--llm_mode", mode)
  model = gpu_path.joint_model(llm, seed=0, args=args)
  want = {"canon": [2e-5] * 4, "fusion": _DECAYED, "head": _DECAYED} | (
      {} if mode == "inference" else {"backbone": _DECAYED}
  )
  separate = copy.copy(args)
  separate.price_random_init, separate.price_lr_schedule = False, "cosine"
  cosine = [
      2.85e-5 * max(1e-7, 0.5 * (1 + math.cos(math.pi * e / args.num_epoch)))
      for e in (0, 19, 20, 45)
  ]
  # inference before the fix: Canon [1e-3, 1e-3, 9e-4, 8.1e-4] and the fusion
  # [2e-6] * 4; under separate schedules, the fusion the cosine and Canon the
  # step decay.
  for arguments, expected in (
      (args, want),
      (separate, want | {"canon": cosine}),
  ):
    rates, _ = gpu_path.optimizer_parts(model, arguments, setup=_harness_setup)
    assert set(rates) == set(expected)
    for part, rate in expected.items():
      np.testing.assert_allclose(rates[part], rate, rtol=1e-6, err_msg=part)


# --freeze_all_price's groups: LLM and head.
def test_the_head_keeps_its_rate_without_canon_groups(tiny_dir):
  llm = gpu_path.predictor(tiny_dir("bert"))
  args = gpu_path.tiny_args(llm)
  model = gpu_path.joint_model(llm, seed=0, args=args)
  model.price.requires_grad_(False)
  rates, _ = gpu_path.optimizer_parts(model, args)
  assert set(rates) == {"backbone", "head"}
  # The head before the fix: [2e-6] * 4.
  for part in rates:
    np.testing.assert_allclose(rates[part], _DECAYED, rtol=1e-6, err_msg=part)
