# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Optimizer for the SICE recipe.

The reference (`evaluation/trainer.py`) trains with `torch.optim.Adam` (betas
0.9/0.999, eps 1e-8, no weight decay) over four parameter groups:

| group                       | learning rate at epoch e     |
|-----------------------------|------------------------------|
| LoRA adapters               | 1e-4 * 0.9 ** (e // 20)      |
| Canon statistics encoder    | 2e-5, constant               |
| statistics fusion           | 1e-4 * 0.9 ** (e // 20)      |
| prediction head             | 1e-4 * 0.9 ** (e // 20)      |

The decay is a `LambdaLR` stepped once per epoch, and every optimizer step
first clips the gradient of all parameters with
`torch.nn.utils.clip_grad_norm_(model.parameters(), 5)`. Here the groups with
the decayed rate form the `main` group and the Canon encoder (the `canon`
attribute of `SiceModel`) the `canon` group:
`chain(clip_by_global_norm_torch(5), multi_transform({'main': adam(schedule),
'canon': adam(2e-5)}, param_labels))`.

`optax.adam` with `eps_root=0` computes torch's Adam update (`eps` outside the
square root) up to float32 rounding, except that optax evaluates the bias
corrections `1 - b**t` in float32 (torch: Python float64). This changes each
of the earliest updates by at most ~1.3e-5 relative; the gap falls below 1e-6
after about 4000 updates.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from flax import nnx
import jax
from jax import numpy as jnp
import optax

# Attribute name of the Canon encoder on `SiceModel`.
CANON_ATTR = 'canon'
# Group labels used by `param_labels` and `make_optimizer`.
MAIN_GROUP = 'main'
CANON_GROUP = 'canon'


def clip_by_global_norm_torch(
    max_norm: float = 5.0, eps: float = 1e-6
) -> optax.GradientTransformation:
  """`torch.nn.utils.clip_grad_norm_` as an optax transformation.

  One global L2 norm (the L2 norm of the per-leaf L2 norms) is taken over the
  whole update tree, and every leaf is multiplied by
  `min(1, max_norm * (1 / (norm + eps)))`, even when that is 1.
  `optax.clip_by_global_norm` differs: it has no `eps` and rescales by
  `max_norm / norm` only when `norm >= max_norm`.

  Args:
    max_norm: Maximum global norm (the reference uses 5).
    eps: Added to the norm before dividing (torch uses 1e-6).

  Returns:
    A stateless gradient transformation.
  """

  def init_fn(params: optax.Params) -> optax.EmptyState:
    del params
    return optax.EmptyState()

  def update_fn(
      updates: optax.Updates,
      state: optax.EmptyState,
      params: optax.Params | None = None,
  ) -> tuple[optax.Updates, optax.EmptyState]:
    del params
    leaf_norms = jnp.stack([
        jnp.sqrt(jnp.sum(jnp.square(g.astype(jnp.float32))))
        for g in jax.tree.leaves(updates)
    ])
    total_norm = jnp.sqrt(jnp.sum(jnp.square(leaf_norms)))
    coef = jnp.minimum(max_norm * jnp.reciprocal(total_norm + eps), 1.0)
    updates = jax.tree.map(lambda g: (g * coef).astype(g.dtype), updates)
    return updates, state

  return optax.GradientTransformation(init_fn, update_fn)


def main_lr_schedule(
    *,
    base_lr: float,
    steps_per_epoch: int,
    decay: float = 0.9,
    decay_every_epochs: int = 20,
) -> optax.Schedule:
  """Per-epoch step decay of the reference `LambdaLR`, indexed by update.

  The reference steps its scheduler after each epoch's optimizer steps, so
  update `s` (0-based) runs at
  `base_lr * decay ** ((s // steps_per_epoch) // decay_every_epochs)`.
  `optax.exponential_decay(staircase=True)` and
  `optax.piecewise_constant_schedule` round differently, so they are not exact
  replacements.

  Args:
    base_lr: Rate of epochs `[0, decay_every_epochs)`.
    steps_per_epoch: Optimizer updates per epoch.
    decay: Multiplicative decay factor.
    decay_every_epochs: Epochs between decays.

  Returns:
    A schedule mapping the update count to the learning rate (float32).
  """

  def schedule(count: jax.typing.ArrayLike) -> jax.Array:
    epoch = jnp.asarray(count, jnp.int32) // steps_per_epoch
    num_decays = epoch // decay_every_epochs
    return jnp.asarray(
        base_lr * jnp.power(jnp.float32(decay), num_decays), jnp.float32
    )

  return schedule


def param_labels(params: Any) -> Any:
  """Labels every parameter `'canon'` or `'main'`.

  A leaf is `'canon'` when the first element of its path is `CANON_ATTR` (the
  `SiceModel` attribute holding the Canon encoder); everything else (LoRA
  adapters, fusion, head) is `'main'`. `PeftTrainer`'s `nnx.Optimizer` hands
  the optimizer `nnx.state(model, nnx.LoRAParam)`: at `init` with
  `nnx.Variable` nodes, which get the labels (so the label tree is a prefix of
  the state, as `optax.masked` needs), at `update` as pure arrays.

  Args:
    params: Parameter (or gradient) pytree rooted at the model.

  Returns:
    A pytree of group labels with the structure of `params` (cut at
    `nnx.Variable` nodes).
  """

  def label(path: Sequence[Any], _: Any) -> str:
    first = getattr(path[0], 'key', getattr(path[0], 'name', None))
    return CANON_GROUP if first == CANON_ATTR else MAIN_GROUP

  return jax.tree_util.tree_map_with_path(
      label, params, is_leaf=lambda x: isinstance(x, nnx.Variable)
  )


def make_optimizer(
    *,
    steps_per_epoch: int,
    lr: float = 1e-4,
    canon_lr: float = 2e-5,
    clip_norm: float = 5.0,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> optax.GradientTransformation:
  """The reference optimizer: torch clipping, then two Adam groups.

  The `main` Adam is wrapped in `optax.inject_hyperparams` (only the learning
  rate is injected, as float32), which leaves the updates unchanged and lets
  `PeftTrainer` log the current main learning rate.

  Args:
    steps_per_epoch: Optimizer updates per epoch (sets the decay boundary).
    lr: Base learning rate of the main group (LoRA, fusion, head).
    canon_lr: Constant learning rate of the Canon encoder.
    clip_norm: Global gradient-norm bound over all trainable leaves.
    b1: Adam beta1.
    b2: Adam beta2.
    eps: Adam epsilon (added outside the square root, as in torch).

  Returns:
    The gradient transformation to hand to `PeftTrainer`.
  """
  # b1, b2 and eps stay static Python floats. An injected float32 b2 would
  # weight each new squared gradient by 1 - float32(b2) instead of torch's
  # float32(1 - b2), 1.3e-5 relatively less: an offset that never decays.
  main_adam = optax.inject_hyperparams(
      optax.adam,
      static_args=('b1', 'b2', 'eps', 'eps_root'),
      hyperparam_dtype=jnp.float32,
  )(
      learning_rate=main_lr_schedule(
          base_lr=lr, steps_per_epoch=steps_per_epoch
      ),
      b1=b1,
      b2=b2,
      eps=eps,
      eps_root=0.0,
  )
  canon_adam = optax.adam(canon_lr, b1=b1, b2=b2, eps=eps, eps_root=0.0)
  return optax.chain(
      clip_by_global_norm_torch(clip_norm),
      optax.multi_transform(
          {MAIN_GROUP: main_adam, CANON_GROUP: canon_adam}, param_labels
      ),
  )
