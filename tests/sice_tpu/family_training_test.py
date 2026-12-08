# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The full SICE model trains a few steps with each model family.

Each family's tiny checkpoint (`tiny_hf`) is the backbone of the paper model
as `trainer.build_model` builds it, on a tiny dataset tokenised by the
checkpoint's own tokenizer (`hf_parity.tiny_family_dataset`), and
`trainer.train_and_evaluate` trains it for two epochs at the family's own
remat default (`--tpu_remat auto`). `MODEL_TYPES` lists the families; a new
family adds its type. A causal decoder's model reads its windows as the
mean of their fused tokens (`model.SiceConfig.mean_pool`), and its plans,
longer than its window, span several windows.
"""

from __future__ import annotations

from flax import nnx
import numpy as np
import pytest

import hf_parity
import tiny_hf
from sice_tpu import data
from sice_tpu import families
from sice_tpu import trainer

MODEL_TYPES = (
    "bert",
    "deberta-v2",
    "roberta",
    "electra",
    "qwen2",
    "albert",
    "mobilebert",
    "modernbert",
    "gpt_neox",
    "gpt_neo",
    "opt",
    "llama",
)


def _trained(model: nnx.Module) -> dict[str, np.ndarray]:
  """The LoRA adapters' and the fusion's trained weights, by path."""
  trained = {}
  for path, variable in nnx.to_flat_state(nnx.state(model, nnx.LoRAParam)):
    name = "/".join(map(str, path))
    if "lora_" in name or name.startswith("fusion/"):
      trained[name] = np.array(variable[...])
  return trained


@pytest.mark.slow
@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_family_trains_few_steps(model_type, tmp_path, tmp_path_factory):
  parent = tmp_path_factory.mktemp("ckpt")
  ckpt = str(tiny_hf.make_checkpoint(model_type, parent))
  ds = hf_parity.tiny_family_dataset(ckpt, train=4, val=2, test=2)
  if model_type == "modernbert":  # L 1024: the buckets 512 and 1024
    assert {
        b["input_ids"].shape[1]
        for b in data.eval_batches(ds, np.arange(len(ds.labels)), batch_size=1)
    } == {512, 1024}
  config = trainer.TrainConfig(
      output_dir=str(tmp_path),
      backbone=ckpt,
      epochs=2,
      batch_size=2,
      precision="fp32",
      seed=0,
      remat=families.family_of(ckpt).remat,  # --tpu_remat auto's choice
  )
  model = trainer.build_model(config, ds)
  if families.family_of(ckpt).causal:
    # Plans of up to 700 characters exceed the tiny decoders' L of 128.
    assert model.config.mean_pool and data.max_windows(ds) >= 2
  before = _trained(model)
  result = trainer.train_and_evaluate(config, ds, model)
  losses = result.trainer.metrics_logger.get_metric_history("", "loss", "train")
  assert len(losses) == 4 and np.isfinite(losses).all()
  after = _trained(model)
  for part in ("lora_", "fusion/"):
    assert any(
        not np.array_equal(after[p], v) for p, v in before.items() if part in p
    ), part
  assert result.test_predictions.shape == (2,)
  assert np.isfinite(result.test_predictions).all()
