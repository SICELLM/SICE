# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""OPT (`opt.py`, based on Google's Tunix) against HF and PEFT.

At float32 on CPU, on tiny checkpoints with strong weights (`tiny_hf`),
against Hugging Face's `OPTModel` in float64, given the positions the
encoder uses (`hf_parity.hf_decoder_states`). The tests cover the hidden
states on the real tokens of right- and left-padded windows, beside a fully
padded window that must stay finite, in OPT-125m's layout (pre-LN, no
projection) and OPT-350m's (post-LN, the embeddings narrower than the model
and the output projected back to their width by `project_out`); the
configuration's guards and refusals; the dropout switch (training draws
masks, evaluation repeats) and the dropout sites in training mode against
HF+PEFT's; new dropout masks at every training step under remat; the LoRA
adapters on the biased `q_proj` and `v_proj` against PEFT's; the checkpoint
layouts (`decoder.`, `model.decoder.` beside an LM head, and a Flax msgpack
read without torch); and, on 4 CPU devices, the frozen weights split over
`fsdp` (slow). Opt-in (`real_ckpt`): facebook/opt-125m.
"""

from __future__ import annotations

import collections
import os
import pathlib
import shutil

from flax import nnx
from flax import serialization
import jax
from jax import numpy as jnp
import numpy as np
import pytest
from safetensors import numpy as safetensors_numpy

torch = pytest.importorskip("torch")

# pylint: disable=g-import-not-at-top
import transformers

import hf_parity
import sice_testing
from sice_tpu import families
from sice_tpu import handoff
from sice_tpu import loader
from sice_tpu import lora
from sice_tpu import opt
from sice_tpu import precision
import tiny_hf
# pylint: enable=g-import-not-at-top

# OPT-350m's layout: post-LN, the embeddings and the output 32 wide, the model
# 64.
_PROJECTED = {"word_embed_proj_dim": 32, "do_layer_norm_before": False}
# OPT's `attention_dropout` is 0 by default, at which a dropout draws no key;
# the tests that count the sites set it, and `dropout` (0.1), to rates of
# their own.
_DROPOUTS = {"dropout": 0.13, "attention_dropout": 0.11}
# PEFT's adapted modules (names in `OPTModel`) to the paths of their JAX
# adapters.
_LORA_PATHS = {
    f"decoder.layers.{i}.self_attn.{target}": ("layers", i, "attn", target)
    for i in range(2)
    for target in ("q_proj", "v_proj")
}

# test_opt_checkpoint_prefixes: a subprocess in which `import torch` fails
# loads a Flax checkpoint and saves its forward on the given windows.
_NO_TORCH = """
import sys

sys.modules["torch"] = None

from flax import nnx
from jax import numpy as jnp
import numpy as np

from sice_tpu import opt
from sice_tpu import precision

windows = np.load({windows!r})
enc = opt.load_pretrained(
    {ckpt!r}, lora=None, rngs=nnx.Rngs(0, dropout=1), policy=precision.FP32
)
out = enc(
    jnp.asarray(windows["ids"]),
    jnp.asarray(windows["mask"]),
    deterministic=True,
)
np.save({out!r}, np.asarray(out))
assert sys.modules["torch"] is None
"""


def _encoder(
    ckpt: str | os.PathLike[str],
    lora_config: lora.LoraConfig | None = None,
    **kw,
) -> opt.OptEncoder:
  """`opt.load_pretrained` of a checkpoint at float32."""
  return opt.load_pretrained(
      str(ckpt),
      lora=lora_config,
      rngs=nnx.Rngs(0, dropout=1),
      policy=precision.FP32,
      **kw,
  )


def _batch(left: bool) -> tuple[np.ndarray, np.ndarray]:
  """Windows of 16, 9, 11 and 0 real tokens (T 16), padded on one side."""
  return hf_parity.decoder_batch((16, 9, 11, 0), 16, left=left)


def _copy(
    src: pathlib.Path,
    dst: pathlib.Path,
    weights: dict[str, np.ndarray],
    *,
    flax: bool = False,
) -> pathlib.Path:
  """`src`'s config.json beside other weights, in `dst`.

  Args:
    src: A checkpoint.
    dst: The directory of the copy.
    weights: The copy's tensors, under PyTorch names.
    flax: Write them as a `flax_model.msgpack` under Hugging Face's Flax
      names (`hf_parity.flax_tree`) instead of a `model.safetensors`.

  Returns:
    `dst`.
  """
  shutil.copy(src / "config.json", dst / "config.json")
  if flax:
    (dst / "flax_model.msgpack").write_bytes(
        serialization.msgpack_serialize(hf_parity.flax_tree(weights))
    )
  else:
    safetensors_numpy.save_file(
        weights, str(dst / "model.safetensors"), metadata={"format": "pt"}
    )
  return dst


@pytest.mark.parametrize("left", [False, True], ids=["right", "left"])
@pytest.mark.parametrize(
    "overrides,width",
    [({}, 64), (_PROJECTED, 32)],
    ids=["pre-ln", "post-ln-projected"],
)
def test_opt_matches_hf(tmp_path, overrides, width, left):
  ckpt = tiny_hf.make_checkpoint("opt", tmp_path, overrides=overrides)
  enc = _encoder(ckpt)
  ids, mask = _batch(left)
  got = hf_parity.jax_states(enc, ids, mask)
  assert got.shape == (4, 16, width)
  assert np.all(np.isfinite(got))
  assert enc.config.embed_dim == 64
  assert (
      enc.config.hidden_size
      == width
      == handoff.output_width(transformers.AutoConfig.from_pretrained(ckpt))
  )
  # Row 3 has no real token: Hugging Face gets rows 0-2.
  want = hf_parity.hf_decoder_states(str(ckpt), ids[:3], mask[:3])
  assert np.abs(got[:3] - want)[mask[:3] == 1].max() <= 2e-5


def test_opt_config_guards():
  cfg = tiny_hf.tiny_config("opt").to_dict()
  for field, value in (
      ("enable_bias", False),
      ("layer_norm_elementwise_affine", False),
      ("_remove_final_layer_norm", True),
      ("layerdrop", 0.1),
      ("activation_function", "quick_gelu"),
  ):
    with pytest.raises(NotImplementedError, match=field):
      opt.OptConfig.from_hf_config({**cfg, field: value})


def test_opt_refuses_other_models_long_windows_and_sharding_without_mesh(
    tmp_path,
):
  with pytest.raises(ValueError, match="model_type='gpt2'"):
    opt.OptConfig.from_hf_config(tiny_hf.tiny_config("gpt2").to_dict())
  ckpt = tiny_hf.make_checkpoint("opt", tmp_path)
  with pytest.raises(ValueError, match="needs a mesh"):
    _encoder(ckpt, shard_weights=True)
  # 129 tokens, one more than the tiny checkpoint's 128 positions.
  ids, mask = hf_parity.decoder_batch((129,), 129, left=False)
  with pytest.raises(ValueError, match="max_position_embeddings=128"):
    _encoder(ckpt)(jnp.asarray(ids), jnp.asarray(mask), deterministic=True)


def test_opt_dropout_active_only_in_training(tmp_path):
  ckpt = tiny_hf.make_checkpoint("opt", tmp_path, overrides=_DROPOUTS)
  ids, mask = hf_parity.decoder_batch((16, 9), 16, left=False)
  x, m = jnp.asarray(ids), jnp.asarray(mask)
  plain = _encoder(ckpt)  # no adapters: the backbone's own sites
  np.testing.assert_array_equal(
      plain(x, m, deterministic=True), plain(x, m, deterministic=True)
  )
  assert (
      float(
          jnp.abs(
              plain(x, m, deterministic=False)
              - plain(x, m, deterministic=True)
          )[mask == 1].max()
      )
      > 1e-3
  )
  peft_model = hf_parity.peft_wrap(
      hf_parity.hf_model(str(ckpt), dtype=torch.float64),
      ("q_proj", "v_proj"),
      seed=1,
  )
  hf = hf_parity.hf_dropout_calls(peft_model, ids, mask)
  jx = hf_parity.jax_dropout_calls(
      _encoder(ckpt, lora.LoraConfig(), remat=True), ids, mask
  )
  # 2 x the probabilities; 2 x after the self-attention; 2 x after fc2,
  # which Hugging Face applies to the flattened [B * T, D]; the 2 x (q, v)
  # adapters' inputs. No embedding dropout.
  assert hf == collections.Counter({
      (0.11, (2, 4, 16, 16)): 2,
      (0.13, (2, 16, 64)): 2,
      (0.13, (32, 64)): 2,
      (0.1, (2, 16, 64)): 4,
  })
  assert jx == collections.Counter({
      (0.11, (2, 4, 16, 16)): 2,
      (0.13, (2, 16, 64)): 4,
      (0.1, (2, 16, 64)): 4,
  })


def test_opt_remat_draws_new_masks(tmp_path):  # --tpu_remat on
  enc = _encoder(
      tiny_hf.make_checkpoint("opt", tmp_path, overrides=_DROPOUTS),
      lora.LoraConfig(),
      remat=True,
  )
  # With B = 0 the adapters' masks would not show.
  hf_parity.randomize_lora_b(enc, seed=1)
  ids, mask = hf_parity.decoder_batch((16, 9), 16, left=False)
  before = hf_parity.rng_counts(enc)
  # 3 per layer (the probabilities, after the self-attention, after fc2)
  # and the 4 adapters'.
  assert len(before) == 10
  (out1, grads), (out2, _) = (
      hf_parity.train_step(enc, ids, mask),
      hf_parity.train_step(enc, ids, mask),
  )
  assert float(jnp.abs(out1 - out2).max()) > 1e-3
  assert hf_parity.rng_counts(enc) == {k: v + 2 for k, v in before.items()}
  assert all(np.all(np.isfinite(g)) for g in jax.tree.leaves(grads))
  eval1, eval2 = (hf_parity.jax_states(enc, ids, mask) for _ in range(2))
  np.testing.assert_array_equal(eval1, eval2)


def test_opt_lora_matches_peft(tmp_path):
  ckpt = tiny_hf.make_checkpoint("opt", tmp_path, overrides=_PROJECTED)
  peft_model = hf_parity.peft_wrap(
      hf_parity.hf_model(str(ckpt), dtype=torch.float64),
      ("q_proj", "v_proj"),
      seed=1,
  )
  enc = _encoder(ckpt, lora.LoraConfig())
  hf_parity.copy_peft_lora(peft_model, enc, _LORA_PATHS)
  assert (
      {p[-1] for p, n in nnx.iter_graph(enc) if isinstance(n, lora.LoraAdapter)}
      == set(families.family_for("opt", str(ckpt)).lora_targets)
      == {"q_proj", "v_proj"}
  )
  # The adapters wrap biased projections.
  attn = enc.layers[0].attn
  assert attn.q_proj.base.bias.shape == attn.v_proj.base.bias.shape == (64,)
  ids, mask = _batch(left=False)
  got = hf_parity.jax_states(enc, ids, mask)  # evaluation
  want = hf_parity.hf_decoder_states(peft_model, ids[:3], mask[:3])
  assert np.abs(got[:3] - want)[mask[:3] == 1].max() <= 2e-5


def test_opt_checkpoint_prefixes(tmp_path_factory):
  ckpt = tiny_hf.make_checkpoint("opt", tmp_path_factory.mktemp("ckpt"))
  tensors = safetensors_numpy.load_file(str(ckpt / "model.safetensors"))
  assert all(name.startswith("model.decoder.") for name in tensors)
  dirs = {
      # The original facebook/opt checkpoints' names.
      "decoder": _copy(
          ckpt,
          tmp_path_factory.mktemp("decoder"),
          {name.removeprefix("model."): v for name, v in tensors.items()},
      ),
      # OPTForCausalLM's, with its LM head (tied to the token embeddings).
      "model_decoder": _copy(
          ckpt,
          tmp_path_factory.mktemp("model_decoder"),
          tensors
          | {"lm_head.weight": tensors["model.decoder.embed_tokens.weight"]},
      ),
      "msgpack": _copy(
          ckpt, tmp_path_factory.mktemp("msgpack"), tensors, flax=True
      ),
  }
  ids, mask = hf_parity.decoder_batch((16, 9), 16, left=False)
  x, m = jnp.asarray(ids), jnp.asarray(mask)
  want = np.asarray(_encoder(ckpt)(x, m, deterministic=True))
  for layout in ("decoder", "model_decoder"):
    np.testing.assert_array_equal(
        _encoder(dirs[layout])(x, m, deterministic=True), want
    )
  assert loader.resolve(str(dirs["msgpack"])).format == "msgpack"
  scratch = tmp_path_factory.mktemp("no_torch")
  np.savez(scratch / "windows.npz", ids=ids, mask=mask)
  sice_testing.run_on_cpu_devices(
      1,
      [
          "-c",
          _NO_TORCH.format(
              windows=str(scratch / "windows.npz"),
              ckpt=str(dirs["msgpack"]),
              out=str(scratch / "out.npy"),
          ),
      ],
  )
  no_torch = np.load(scratch / "out.npy")
  np.testing.assert_allclose(no_torch, want, atol=1e-6)


@pytest.mark.slow
def test_opt_loads_sharded(tmp_path):
  ckpt = tiny_hf.make_checkpoint("opt", tmp_path, overrides=_PROJECTED)
  r = hf_parity.sharded_load_check("opt", str(ckpt), devices=4)
  assert r["whole"] == [] and r["lora_split"] == []
  assert r["max_abs_diff"] <= 1e-5
  assert {
      "embedder.embed_tokens",
      "embedder.embed_positions",
      "embedder.project_in.kernel",
      "embedder.project_out.kernel",
      "layers.1.attn.q_proj.base.kernel",
      "layers.1.mlp.fc1.kernel",
  } <= set(r["split"])


@pytest.mark.real_ckpt
def test_opt_125m_matches_hf():
  """facebook/opt-125m against Hugging Face at float32.

  JAX reads `flax_model.msgpack` (without torch), Hugging Face
  `pytorch_model.bin`. The tokenizer opens each plan's first window with
  BOS, `</s>` (id 2).
  """
  assert loader.resolve("facebook/opt-125m").format == "msgpack"
  ids, mask = hf_parity.plan_windows("facebook/opt-125m")
  assert (ids[:, 0] == 2).all()
  want = hf_parity.hf_decoder_states(
      "facebook/opt-125m", ids, mask, dtype=torch.float32
  )
  got = hf_parity.jax_states(_encoder("facebook/opt-125m"), ids, mask)
  assert hf_parity.per_token_rel_l2(got, want, mask).max() <= 1e-4
