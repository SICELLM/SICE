# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The model families of the TPU path, keyed by `config.model_type`.

The registry is the TPU path's allowlist: `handoff.predictor_stub` refuses
every other model type before data preparation (`family_for`), and
`trainer.build_model` loads the backbone through its family's module
(`load_backbone`). A `Family` names that module's `load_pretrained`, the
family-module contract:

    load_pretrained(model: str, *, lora: lora.LoraConfig | None,
                    rngs: nnx.Rngs, policy: precision.Policy,
                    remat: bool = False, mesh: Mesh | None = None,
                    shard_weights: bool = False) -> Backbone

It builds the backbone without adapters or dropout state, loads every frozen
weight strictly, then attaches the LoRA adapters and the dropout streams
(`lora.attach_training_modules`). Every family module also exposes
`CHECKPOINT_PREFIXES` (the prefixes its checkpoints put before the base
model's names), `name_table(config)` (canonical checkpoint names to the
paths of its frozen weights before adapters, as `loader.Target`s) and
`is_ignored(name)` (the checkpoint tensors it does not use), through which
`--init_llm_from` loads a state dict (`loader.init_from_state`); a family
loaded by `loader.load_strict` runs `loader.load_family_backbone` with them.
`family_module` imports a family's module.

`LLM_MODES` are the GPU path's `--llm_mode`s, which every family runs
(`lora.set_llm_mode`), and `gpu_loader` names the loader the GPU path picks
for a model name, which decides its LoRA targets there.

Importing this module imports neither JAX nor torch nor transformers: the
family modules are imported when a backbone is loaded, and `family_of` reads
a configuration with transformers when it is called.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import functools
import importlib
import types
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
  from flax import nnx
  import jax

  from sice_tpu import lora as lora_lib
  from sice_tpu import precision

# The three backbones of the SICE paper (`TrainConfig.backbone` aliases).
PAPER_BACKBONES: Mapping[str, str] = {
    "bert2": "google/bert_uncased_L-2_H-256_A-4",
    "sentbert": "sentence-transformers/all-MiniLM-L12-v2",
    "bert4": "google/bert_uncased_L-4_H-768_A-12",
}

# The GPU path's `--llm_mode`s (`utilsLLM.QueryPlanPredictor`): what of the
# language model trains. "inference": nothing; "lora": its LoRA adapters;
# "last": the last layer of its layer stack (`lora.set_llm_mode`).
LLM_MODES: tuple[str, ...] = ("inference", "lora", "last")


@dataclasses.dataclass(frozen=True)
class Family:
  """A model family the TPU path implements.

  Attributes:
    name: The family's name.
    model_types: The `config.model_type`s it loads.
    causal: Whether it is a causal decoder
      (`model_family.is_causal_decoder`).
    lora_targets: The attribute names of the projections that get LoRA
      adapters (the GPU path's PEFT `target_modules`).
    remat: Whether `--tpu_remat auto` rematerialises its layers.
    shardable: Whether its frozen weights can be split over the `fsdp` axis
      (`--tpu_shard_weights`).
    loader: Its `load_pretrained`, as "<module>:<function>", imported when a
      backbone is loaded.
  """

  name: str
  model_types: tuple[str, ...]
  causal: bool
  lora_targets: tuple[str, ...]
  remat: bool
  shardable: bool
  loader: str


# BERT first, one family per line; a new family appends its entry.
FAMILIES: tuple[Family, ...] = (
    Family("bert", ("bert",), False, ("query", "value"), False, False, "sice_tpu.bert:load_pretrained"),
    Family("deberta-v2", ("deberta-v2",), False, ("query_proj", "value_proj"), True, False, "sice_tpu.deberta_v2:load_pretrained"),
    Family("roberta", ("roberta",), False, ("query", "value"), False, False, "sice_tpu.bert:load_pretrained"),
    Family("electra", ("electra",), False, ("query", "value"), False, False, "sice_tpu.bert:load_pretrained"),
    Family("qwen2", ("qwen2",), True, ("q_proj", "v_proj"), True, True, "sice_tpu.decoder:load_pretrained"),
    Family("albert", ("albert",), False, ("query", "value"), False, False, "sice_tpu.bert:load_pretrained"),
    Family("mobilebert", ("mobilebert",), False, ("q_proj", "v_proj"), False, False, "sice_tpu.mobilebert:load_pretrained"),
    Family("modernbert", ("modernbert",), False, ("Wqkv",), True, False, "sice_tpu.modernbert:load_pretrained"),
    Family("gpt_neox", ("gpt_neox",), True, ("query_key_value",), True, True, "sice_tpu.gpt_neox:load_pretrained"),
    Family("gpt_neo", ("gpt_neo",), True, ("q_proj", "v_proj"), True, True, "sice_tpu.gpt_neo:load_pretrained"),
    Family("opt", ("opt",), True, ("q_proj", "v_proj"), True, True, "sice_tpu.opt:load_pretrained"),
    Family("llama", ("llama",), True, ("q_proj", "v_proj"), True, True, "sice_tpu.decoder:load_pretrained"),
)  # fmt: skip


class BackboneConfig(Protocol):
  """What SICE reads from a backbone's architecture."""

  vocab_size: int
  # The width of the backbone's output, which sizes the fusion and the head.
  hidden_size: int


class Backbone(Protocol):
  """A loaded backbone with its adapters (`load_backbone`).

  Attributes:
    config: Its architecture.
    lora_config: The configuration of its LoRA adapters, or None.
    policy: Its precision policy (`precision.py`).
  """

  config: BackboneConfig
  lora_config: lora_lib.LoraConfig | None
  policy: precision.Policy

  def __call__(
      self,
      input_ids: jax.Array,
      attention_mask: jax.Array,
      *,
      deterministic: bool,
  ) -> jax.Array:
    """Encodes windows of tokens.

    Args:
      input_ids: [N, T] int32 token ids.
      attention_mask: [N, T], 1 for real tokens, 0 for padding.
      deterministic: If True (evaluation), every dropout is off.

    Returns:
      [N, T, D] hidden states in the policy's compute dtype, D =
      `config.hidden_size`.
    """


def family_for(model_type: str, model_name: str) -> Family:
  """The family that loads `model_type`.

  Args:
    model_type: The backbone's `config.model_type`.
    model_name: The backbone, as `--model_name` names it (for the message).

  Returns:
    The family.

  Raises:
    ValueError: If no family loads `model_type`.
  """
  for family in FAMILIES:
    if model_type in family.model_types:
      return family
  supported = [t for family in FAMILIES for t in family.model_types]
  raise ValueError(
      f"--backend tpu does not support --model_name {model_name}: its"
      f" model_type is {model_type!r}; the TPU backend implements"
      f" {', '.join(supported)}."
  )


@functools.cache
def family_of(model_name: str) -> Family:
  """The family of a backbone, from its Hugging Face configuration.

  Args:
    model_name: A local directory, a Hugging Face id, or a key of
      `PAPER_BACKBONES`.

  Returns:
    The family (cached per name).

  Raises:
    ValueError: If the TPU path does not implement its model type
      (`family_for`).
  """
  import transformers  # pylint: disable=g-import-not-at-top

  config = transformers.AutoConfig.from_pretrained(
      PAPER_BACKBONES.get(model_name, model_name), trust_remote_code=True
  )
  return family_for(config.model_type, model_name)


def gpu_loader(model_name: str) -> str:
  """The loader the GPU path picks for a model name.

  `QueryPlanPredictor._load_model`'s substring tests, in their order and
  case (utilsLLM.py:288-323): "gpt2" (outside the BERT branch),
  "sentence-transformers" and "all-MiniLM-L6-v2" match the name as given,
  every other substring its lower case. The loaders put LoRA on different
  projections: `_load_google_model` on q_proj, k_proj, v_proj, o_proj,
  gate_proj, up_proj and down_proj.

  Args:
    model_name: The `--model_name`.

  Returns:
    The <x> of the `_load_<x>_model` method it calls: "llama",
    "modernbert", "bert" ("gpt2" for a name of that branch that holds
    "gpt2", such as distilbert/distilgpt2), "gpt2", "gpt_oss", "qwen",
    "sentence_transformers" (also the intfloat, e5- and nomic names),
    "google" (a name holding "google/" or "gemma") or "generic".
  """
  name = model_name.lower()
  if "llama" in name:
    return "llama"
  if "modernbert" in name:
    return "modernbert"
  if "bert" in name or "electra" in name:
    return "gpt2" if "gpt2" in name else "bert"
  if "gpt2" in model_name:
    return "gpt2"
  # The GPU path also tests "openai/gpt-oss-20b" and "qwen3", which these
  # imply.
  if "gpt-oss-20b" in name:
    return "gpt_oss"
  if "qwen" in name:
    return "qwen"
  if (
      "sentence-transformers" in model_name
      or "all-MiniLM-L6-v2" in model_name
      or any(part in name for part in ("intfloat", "e5-", "nomic"))
  ):
    return "sentence_transformers"
  if "google/" in name or "gemma" in name:
    return "google"
  return "generic"


def family_module(family: Family) -> types.ModuleType:
  """The module of a family's `load_pretrained` (`Family.loader`), imported.

  Args:
    family: The family.

  Returns:
    The module, e.g. `sice_tpu.bert`, with the family-module contract.
  """
  return importlib.import_module(family.loader.partition(":")[0])


def load_backbone(
    model_name: str,
    *,
    lora: lora_lib.LoraConfig | None,
    rngs: nnx.Rngs,
    policy: precision.Policy,
    remat: bool,
    mesh: jax.sharding.Mesh | None = None,
    shard_weights: bool = False,
) -> Backbone:
  """Loads a pretrained backbone through its family's `load_pretrained`.

  Args:
    model_name: A local directory, a Hugging Face id, or a key of
      `PAPER_BACKBONES`.
    lora: The LoRA adapters' configuration, or None for none.
    rngs: The streams that draw the adapters' A (`params`) and fork the
      dropout streams (`dropout`).
    policy: The run's precision policy.
    remat: Rematerialise each layer in the backward pass.
    mesh: The device mesh, or None for one device.
    shard_weights: Split the frozen weights over the mesh's `fsdp` axis.

  Returns:
    The backbone, with its adapters and dropout streams.

  Raises:
    ValueError: If the family is not implemented (`family_of`), or
      `shard_weights` is set for a family that keeps its weights whole.
  """
  family = family_of(model_name)
  if shard_weights and not family.shardable:
    raise ValueError(
        f"--backend tpu does not support --tpu_shard_weights on for"
        f" --model_name {model_name}: the {family.name} family keeps its"
        " frozen weights whole on every device."
    )
  function = family.loader.partition(":")[2]
  load_pretrained = getattr(family_module(family), function)
  return load_pretrained(
      PAPER_BACKBONES.get(model_name, model_name),
      lora=lora,
      rngs=rngs,
      policy=policy,
      remat=remat,
      mesh=mesh,
      shard_weights=shard_weights,
  )
