# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for `--init_llm_from` under `--backend tpu`: a GPU run's state dict.

`train.py` loads the state dict that `--init_llm_from` names, usually a GPU
run's `<prefix>_llm.pt`, into its language model with
`load_state_dict(strict=False)`. `trainer.build_model` loads it after the
backbone and before `--llm_mode` (`loader.read_torch_state`,
`loader.init_from_state`): frozen tensors through the family's name table
(Qwen2's and Llama's built from Tunix's manifests, `decoder.name_table`),
LoRA tensors into the adapters, transposed. Quantised weights and their
bitsandbytes companions are skipped, so that the checkpoint's own weights
stay (the TPU path quantises nothing), and names that map nowhere are
skipped and listed, as `strict=False` skips them. A state dict that loads
nothing gets the GPU path's ERROR line and a missing file its WARNING; only
a wrong shape stops the run.

The reference is the GPU path's predictor on a tiny checkpoint of every
registered family (`gpu_path.predictor`, `tiny_hf`), its adapters' B and its
input embeddings perturbed (`gpu_path.perturb`), in float64, compared on the
real tokens of right-padded windows. On 4 CPU devices (slow), the frozen
weights split over `fsdp` stay split when the init writes them
(`hf_parity.sharded_load_check`).
"""

from __future__ import annotations

import copy
from typing import Any

from flax import nnx
from jax import numpy as jnp
import numpy as np
import pytest

torch = pytest.importorskip("torch")

# pylint: disable=g-import-not-at-top
from safetensors import torch as safetensors_torch

import gpu_path
import hf_parity
from sice_tpu import bert
from sice_tpu import decoder
from sice_tpu import families
from sice_tpu import handoff
from sice_tpu import loader
from sice_tpu import lora
from sice_tpu import precision
from sice_tpu import trainer
import tiny_hf
# pylint: enable=g-import-not-at-top

# The registered model types.
_TYPES = [t for f in families.FAMILIES for t in f.model_types]
# BERT's first key projection in a GPU state dict: no adapter there.
_KEY = "base_model.model.encoder.layer.0.attention.self.key"


def _torch_states(llm: Any, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
  """The GPU predictor's last hidden state [N, T, D], in float64.

  A float64 copy of its PEFT model's base model (the `.model` of a
  `*ForCausalLM`, the backbone without its LM head), in evaluation mode.
  """
  model = llm.model.get_base_model()
  if type(model).__name__.endswith("ForCausalLM"):
    model = model.model
  model = copy.deepcopy(model).double().eval()
  with torch.no_grad():
    out = model(
        input_ids=torch.from_numpy(np.asarray(ids, np.int64)),
        attention_mask=torch.from_numpy(np.asarray(mask, np.int64)),
    )
  return out.last_hidden_state.numpy()


def _build(path: str, init: str = "", mode: str = "lora"):
  """The TPU path's model of a checkpoint at float32, started from `init`."""
  config = trainer.TrainConfig(
      output_dir="unused",
      backbone=path,
      precision="fp32",
      llm_mode=mode,
      init_llm_from=init,
  )
  return trainer.build_model(
      config, hf_parity.tiny_family_dataset(path, train=2, val=1, test=1)
  )


def _bert(path: str) -> bert.BertEncoder:
  """A tiny BERT checkpoint's encoder, with adapters, at float32."""
  return bert.load_pretrained(
      path, lora=lora.LoraConfig(), rngs=nnx.Rngs(0), policy=precision.FP32
  )


def _bert_init(enc: bert.BertEncoder, tensors) -> loader.InitReport:
  """`loader.init_from_state` with BERT's names, at float32."""
  return loader.init_from_state(
      enc,
      tensors,
      prefixes=bert.CHECKPOINT_PREFIXES,
      table=bert.name_table(enc.config),
      ignore=bert.is_ignored,
      dtype=jnp.float32,
  )


def _peft_sd(path: str) -> dict[str, np.ndarray]:
  """A GPU `.pt`'s tensors under PEFT's names: BERT with adapters on q, v."""
  return hf_parity.torch_state(
      hf_parity.peft_wrap(hf_parity.hf_model(path), ("query", "value"), seed=1)
  )


def _frozen(enc: nnx.Module) -> dict[tuple[object, ...], np.ndarray]:
  """The frozen weights of `enc` (plain `nnx.Param`s), by path."""
  state = nnx.state(enc, trainer._FROZEN)
  return {path: np.asarray(v[...]) for path, v in nnx.to_flat_state(state)}


@pytest.mark.slow
@pytest.mark.parametrize("model_type", _TYPES)
def test_gpu_state_dict_starts_every_family(
    model_type, tmp_path, tmp_path_factory, capsys
):
  path = str(
      tiny_hf.make_checkpoint(model_type, tmp_path_factory.mktemp("ckpt"))
  )
  llm = gpu_path.predictor(path)
  gpu_path.perturb(llm.model, seed=3)
  # What train.py saves as <prefix>_llm.pt.
  torch.save(llm.model.state_dict(), tmp_path / "llm.pt")
  ids, mask = hf_parity.windows(
      [24, 9, 1], 24, pad_id=handoff.load_tokenizer(path).pad_token_id
  )
  ref = _torch_states(llm, ids, mask)
  capsys.readouterr()
  model = _build(path, str(tmp_path / "llm.pt"))
  # Every tensor of the GPU path's state dict maps.
  assert ", unexpected=0" in capsys.readouterr().out
  assert (
      hf_parity.per_token_rel_l2(
          hf_parity.jax_states(model.encoder, ids, mask), ref, mask
      ).max()
      <= 2e-5
  )
  assert (
      hf_parity.per_token_rel_l2(
          hf_parity.jax_states(_build(path).encoder, ids, mask), ref, mask
      ).max()
      > 1e-3
  )


@pytest.mark.slow
@pytest.mark.parametrize("quantification", ["4-bit", "8-bit"])
def test_quantized_state_dict_skips_integer_weights(
    quantification, tmp_path, tmp_path_factory
):
  # run_main.sh's 4-bit, on CPU.
  pytest.importorskip("bitsandbytes")
  path = str(tiny_hf.make_checkpoint("bert", tmp_path_factory.mktemp("ckpt")))
  llm = gpu_path.predictor(path, quantification=quantification)
  gpu_path.perturb(llm.model, seed=3, embeddings=False)
  sd = llm.model.state_dict()
  torch.save(sd, tmp_path / "llm.pt")
  enc, plain = _bert(path), _bert(path)
  report = _bert_init(enc, loader.read_torch_state(str(tmp_path / "llm.pt")))
  canonical = {
      loader.canonical_name(n, bert.CHECKPOINT_PREFIXES): t
      for n, t in sd.items()
  }

  def quantized(n, t):
    return (
        not t.is_floating_point()
        or ".weight." in n
        or n.endswith((".SCB", ".weight_format"))
    )

  assert list(report.quantized) == sorted(
      n
      for n, t in canonical.items()
      if quantized(n, t) and not bert.is_ignored(n)
  )
  assert report.adapters == 8 and not report.unexpected
  # The floating-point weights as loaded, the integer ones skipped.
  assert all(
      np.array_equal(a, _frozen(plain)[p]) for p, a in _frozen(enc).items()
  )
  table = bert.name_table(enc.config)
  for name, t in canonical.items():
    if ".lora_" in name:
      # e.g. "encoder.layer.0.attention.self.query", "A.weight".
      module, rest = name.split(".lora_")
      adapter = loader.node_at(enc, table[module + ".weight"].path[:-1])
      np.testing.assert_array_equal(
          getattr(adapter, "lora_" + rest[0].lower())[...],
          t.float().numpy().T,
      )


@pytest.mark.parametrize(
    "extra,field,name",
    [
        (
            {
                "base_model.model.classifier.weight": np.ones(
                    (2, 64), np.float32
                )
            },
            "unexpected",
            "classifier.weight",
        ),
        (
            {f"{_KEY}.lora_A.default.weight": np.ones((8, 64), np.float32)},
            "unexpected",
            "encoder.layer.0.attention.self.key.lora_A.weight",
        ),
        (
            {
                f"{_KEY}.weight": np.ones((64, 64), np.int8),
                f"{_KEY}.SCB": np.ones(64, np.float32),
                f"{_KEY}.weight_format": np.zeros((), np.uint8),
            },
            "quantized",
            "encoder.layer.0.attention.self.key.SCB",
        ),
    ],
    ids=["unknown", "no_adapter", "8bit"],
)
def test_init_skips_what_the_gpu_path_skips(
    extra, field, name, tmp_path_factory
):
  # load_state_dict(strict=False) loads around them.
  path = str(tiny_hf.make_checkpoint("bert", tmp_path_factory.mktemp("ckpt")))
  report = _bert_init(_bert(path), {**_peft_sd(path), **extra})
  assert name in getattr(report, field)
  assert report.adapters == 8 and report.loaded > 0
  nothing = _bert_init(
      _bert(path),
      {"base_model.model.classifier.weight": np.ones((2, 64), np.float32)},
  )
  assert (nothing.loaded, nothing.adapters, nothing.unexpected) == (
      0,
      0,
      ("classifier.weight",),
  )


def test_init_refuses_a_wrong_shape(tmp_path_factory):
  # Torch raises "size mismatch" even with strict=False.
  path = str(tiny_hf.make_checkpoint("bert", tmp_path_factory.mktemp("ckpt")))
  with pytest.raises(
      ValueError, match=r"'embeddings\.LayerNorm\.weight'.*\b63\b.*\b64\b"
  ):
    _bert_init(
        _bert(path),
        {
            **_peft_sd(path),
            "base_model.model.embeddings.LayerNorm.weight": np.ones(
                63, np.float32
            ),
        },
    )


def test_init_lines_as_the_gpu_path(tmp_path, tmp_path_factory, capsys):
  # train.py's lines: the run goes on.
  path = str(tiny_hf.make_checkpoint("bert", tmp_path_factory.mktemp("ckpt")))
  missing, other = str(tmp_path / "missing.pt"), str(tmp_path / "other.pt")
  model = _build(path, missing)
  out = capsys.readouterr().out
  assert f"[init_llm_from] WARNING: file not found: {missing}" in out
  plain = _frozen(_build(path).encoder)
  assert all(
      np.array_equal(a, plain[p]) for p, a in _frozen(model.encoder).items()
  )
  torch.save({"classifier.weight": torch.ones(2, 64)}, other)
  _build(path, other)
  out = capsys.readouterr().out
  assert f"[init_llm_from] Loaded LLM weights from {other}" in out
  assert (
      "[init_llm_from] ERROR: nothing loaded."
      " sd-keys[:3]=['classifier.weight']" in out
  )


@pytest.mark.parametrize("model_type", ["qwen2", "llama"])
def test_decoder_name_table_reproduces_tunix_loading(
    model_type, tmp_path_factory
):
  path = str(
      tiny_hf.make_checkpoint(
          model_type,
          tmp_path_factory.mktemp("ckpt"),
          overrides={"tie_word_embeddings": False},
      )
  )
  enc = decoder.load_pretrained(
      path, lora=None, rngs=nnx.Rngs(0), policy=precision.FP32
  )
  before = {
      p: np.asarray(v[...])
      for p, v in nnx.to_flat_state(nnx.state(enc, nnx.Param))
  }
  table = decoder.name_table(enc.config)
  paths = [tuple(t.path) for t in table.values()]
  # Every frozen leaf, once.
  assert len(paths) == len(set(paths)) and set(paths) == set(before)
  report = loader.init_from_state(
      enc,
      loader.read_tensors(loader.resolve(path)),
      prefixes=decoder.CHECKPOINT_PREFIXES,
      table=table,
      ignore=decoder.is_ignored,
      dtype=jnp.float32,
  )
  assert (
      report.loaded,
      report.adapters,
      report.ignored,
      report.unexpected,
  ) == (
      len(before),
      0,
      ("lm_head.weight",),
      (),
  )
  for p, v in nnx.to_flat_state(nnx.state(enc, nnx.Param)):
    np.testing.assert_array_equal(v[...], before[p], err_msg=str(p))


@pytest.mark.slow
def test_init_keeps_split_weights_split(tmp_path, tmp_path_factory):
  # The init writes each frozen weight with the sharding of the array it
  # replaces, so that the weights split over fsdp stay split.
  ckpt = tiny_hf.make_checkpoint("gpt_neox", tmp_path_factory.mktemp("ckpt"))
  tensors = safetensors_torch.load_file(str(ckpt / "model.safetensors"))
  torch.save(
      {n: 1.5 * t for n, t in tensors.items() if t.is_floating_point()},
      tmp_path / "llm.pt",
  )
  r = hf_parity.sharded_load_check(
      "gpt_neox", str(ckpt), devices=4, init_from=str(tmp_path / "llm.pt")
  )
  plain = hf_parity.sharded_load_check("gpt_neox", str(ckpt), devices=4)
  assert r["split"] == plain["split"] != []
  assert r["whole"] == [] and r["lora_split"] == []
  # Float32 rounding: the two forwards are 7.1e-6 apart and each 6.9e-6 to
  # 7.6e-6 from Hugging Face's float64 forward, from which its own float32
  # forward is 7.7e-6 (the plain checkpoint's forwards, whose states are
  # smaller, are 1.8e-6 apart); 2e-5 keeps 2.8 times over 7.1e-6. A load
  # without the init is 2.2 away.
  assert r["max_abs_diff"] <= 2e-5
  # Both loads took every tensor but the LM head's, which GPT-NeoX ignores.
  assert r["init_loaded"] == [len(tensors) - 1] * 2


def test_frozen_adapters_keep_loaded_values(tmp_path, tmp_path_factory):
  # --llm_mode inference after a lora run, as on the GPU path.
  path = str(tiny_hf.make_checkpoint("bert", tmp_path_factory.mktemp("ckpt")))
  llm = gpu_path.predictor(path)
  gpu_path.perturb(llm.model, seed=3, embeddings=False)
  torch.save(llm.model.state_dict(), tmp_path / "llm.pt")
  enc = _build(path, str(tmp_path / "llm.pt"), mode="inference").encoder
  assert not nnx.to_flat_state(nnx.state(enc, nnx.LoRAParam))
  ids, mask = hf_parity.windows([24, 9], 24, pad_id=0)
  assert (
      hf_parity.per_token_rel_l2(
          hf_parity.jax_states(enc, ids, mask),
          _torch_states(llm, ids, mask),
          mask,
      ).max()
      <= 2e-5
  )
