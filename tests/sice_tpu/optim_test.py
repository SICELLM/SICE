# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for experiments/sice_tpu/optim.py.

The reference semantics (torch.optim.Adam groups, LambdaLR stepped per epoch,
clip_grad_norm_) are re-implemented below in float64 NumPy; torch itself is
not imported.
"""

from __future__ import annotations

import math
from typing import Any, Callable

from flax import nnx
import jax
from jax import numpy as jnp
import numpy as np
import optax
import pytest
from tunix.sft import peft_trainer
from tunix.sft import utils as tunix_utils

from sice_tpu import nn_utils
from sice_tpu import optim

_LR = 1e-4
_CANON_LR = 2e-5


class _Canon(nnx.Module):
  """Stands in for the Canon encoder (attribute `canon` of the model)."""

  def __init__(self, rngs: nnx.Rngs):
    self.embed = nn_utils.Linear(3, 4, rngs=rngs)
    self.blocks = nnx.List([nn_utils.Linear(4, 4, rngs=rngs) for _ in range(2)])

  def __call__(self, x: jax.Array) -> jax.Array:
    x = self.embed(x)
    for block in self.blocks:
      x = jnp.tanh(block(x))
    return x


class _Encoder(nnx.Module):
  """A frozen weight with a LoRA adapter."""

  def __init__(self, rngs: nnx.Rngs):
    self.kernel = nnx.Param(jax.random.normal(rngs.params(), (3, 4)))
    self.lora_a = nnx.LoRAParam(0.3 * jax.random.normal(rngs.params(), (3, 2)))
    self.lora_b = nnx.LoRAParam(0.3 * jax.random.normal(rngs.params(), (2, 4)))

  def __call__(self, x: jax.Array) -> jax.Array:
    lora = (x @ self.lora_a[...]) @ self.lora_b[...]
    return x @ self.kernel[...] + lora


class _Fusion(nnx.Module):

  def __init__(self, rngs: nnx.Rngs):
    # Decoy name: contains "canon" but is not the Canon encoder.
    self.canonical = nn_utils.Linear(4, 4, rngs=rngs)

  def __call__(self, x: jax.Array) -> jax.Array:
    return self.canonical(x)


class _TinySice(nnx.Module):
  """Has the trainable groups of `SiceModel`: LoRA, canon, fusion, head."""

  def __init__(self, rngs: nnx.Rngs, *, with_canon: bool = True):
    self.encoder = _Encoder(rngs)
    self.canon = _Canon(rngs) if with_canon else None
    self.canon_proj = nn_utils.Linear(4, 4, rngs=rngs)  # Decoy name.
    self.fusion = _Fusion(rngs)
    self.head = nn_utils.Linear(8, 1, rngs=rngs)

  def __call__(self, x: jax.Array) -> jax.Array:
    if self.canon is not None:
      stats = self.canon(x)
    else:
      stats = jnp.tanh(x @ jnp.ones((3, 4)))
    fused = self.fusion(self.encoder(x)) + self.canon_proj(stats)
    return self.head(jnp.concatenate([fused, stats * fused], -1))[:, 0]


def _keyed(tree: Any) -> dict[str, np.ndarray]:
  leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
  return {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in leaves}


def _torch_adam_step(
    g: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    t: int,
    lr: float,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """float64 torch.optim.Adam step t (1-based): returns (update, m, v).

  As in torch's kernels, the Python scalars `1 - b1`, `b2` and `1 - b2` are
  cast to float32 (for large t the second-moment weights then sum to 1 +
  1.3e-5, not 1); the bias corrections stay float64.

  Args:
    g: Gradient.
    m: First moment before the step.
    v: Second moment before the step.
    t: Step number, 1-based.
    lr: Learning rate of the step.
    b1: Adam beta1.
    b2: Adam beta2.
    eps: Adam epsilon.
  """
  m = m + float(np.float32(1 - b1)) * (g - m)
  v = float(np.float32(b2)) * v + float(np.float32(1 - b2)) * g * g
  step_size = lr / (1 - b1**t)
  denom = np.sqrt(v) / math.sqrt(1 - b2**t) + eps
  return -step_size * m / denom, m, v


def _reference_torch_steps(
    params0: dict[str, np.ndarray],
    grads_seq: list[dict[str, np.ndarray]],
    lr_fn: Callable[[str, int], float],
    *,
    clip: float = 5.0,
) -> tuple[dict[str, np.ndarray], int]:
  """float64: clip_grad_norm_(all, clip) then torch.optim.Adam per leaf."""
  p = {k: v.astype(np.float64) for k, v in params0.items()}
  m = {k: np.zeros_like(v) for k, v in p.items()}
  v = {k: np.zeros_like(x) for k, x in p.items()}
  clipped = 0
  for t, grads in enumerate(grads_seq, start=1):
    norm = math.sqrt(
        sum(
            float(np.sum(np.square(g.astype(np.float64))))
            for g in grads.values()
        )
    )
    coef = min(1.0, clip / (norm + 1e-6))
    clipped += int(coef < 1.0)
    for k in p:
      g = grads[k].astype(np.float64) * coef
      u, m[k], v[k] = _torch_adam_step(g, m[k], v[k], t, lr_fn(k, t - 1))
      p[k] = p[k] + u
  return p, clipped


def _synthetic_grads(
    template: dict[str, np.ndarray], num_steps: int, seed: int
) -> list[dict[str, np.ndarray]]:
  """Random gradients whose global norm is log-uniform in [0.5, 50]."""
  rng = np.random.default_rng(seed)
  out = []
  for _ in range(num_steps):
    g = {
        k: rng.standard_normal(v.shape).astype(np.float32)
        for k, v in template.items()
    }
    norm = math.sqrt(
        sum(float(np.sum(x.astype(np.float64) ** 2)) for x in g.values())
    )
    target = math.exp(rng.uniform(math.log(0.5), math.log(50.0)))
    out.append(
        {k: (x * (target / norm)).astype(np.float32) for k, x in g.items()}
    )
  return out


def _main_lr(step: int, steps_per_epoch: int) -> float:
  return _LR * 0.9 ** ((step // steps_per_epoch) // 20)


def _expected_group(key: str) -> str:
  """Group of a `_TinySice` leaf, derived without `optim.param_labels`."""
  if key.startswith("['canon']"):
    return optim.CANON_GROUP
  return optim.MAIN_GROUP


# ----------------------------------------------------------------- schedule


@pytest.mark.parametrize('steps_per_epoch', [1, 7, 62])
def test_main_lr_schedule_epoch_boundaries(steps_per_epoch):
  schedule = optim.main_lr_schedule(
      base_lr=_LR, steps_per_epoch=steps_per_epoch
  )
  jitted = jax.jit(schedule)
  for epoch in (0, 1, 19, 20, 21, 29, 39, 40, 41):
    first = epoch * steps_per_epoch
    last = first + steps_per_epoch - 1
    expected = _LR * 0.9 ** (epoch // 20)
    for step in (first, last):
      got = schedule(step)
      assert got.dtype == jnp.float32
      np.testing.assert_allclose(float(got), expected, rtol=3e-7)
      assert float(jitted(jnp.int32(step))) == float(got)
  boundary = 20 * steps_per_epoch
  assert float(schedule(boundary - 1)) == np.float32(_LR)
  assert float(schedule(boundary)) < float(schedule(boundary - 1))


def test_main_lr_schedule_custom_decay():
  schedule = optim.main_lr_schedule(
      base_lr=1.0, steps_per_epoch=3, decay=0.5, decay_every_epochs=2
  )
  got = [float(schedule(s)) for s in range(0, 18, 3)]
  assert got == [1.0, 1.0, 0.5, 0.5, 0.25, 0.25]


# --------------------------------------------------------------------- clip


def _clip(updates: Any, max_norm: float = 5.0) -> Any:
  tx = optim.clip_by_global_norm_torch(max_norm)
  out, state = tx.update(updates, tx.init(updates))
  assert state == optax.EmptyState()
  return out


def test_clip_scale_formula_when_active():
  grads = {
      'a': jnp.asarray([3.0, 4.0]),  # norm 5
      'b': {'c': jnp.asarray([[12.0]])},  # norm 12 -> global norm 13
  }
  out = _clip(grads)
  scale = 5.0 / (13.0 + 1e-6)
  np.testing.assert_allclose(
      np.asarray(out['a']), [3 * scale, 4 * scale], rtol=3e-7
  )
  np.testing.assert_allclose(
      np.asarray(out['b']['c']), [[12 * scale]], rtol=3e-7
  )
  total = math.sqrt(sum(float(jnp.sum(x**2)) for x in jax.tree.leaves(out)))
  np.testing.assert_allclose(total, 13 * scale, rtol=3e-7)


def test_clip_is_identity_below_max_norm():
  rng = np.random.default_rng(0)
  grads = {
      'x': jnp.asarray(rng.standard_normal((4, 3)), jnp.float32),
      'y': jnp.asarray(rng.standard_normal((5,)), jnp.float32),
  }
  norm = math.sqrt(sum(float(jnp.sum(x**2)) for x in jax.tree.leaves(grads)))
  grads = jax.tree.map(lambda x: x * (2.0 / norm), grads)
  out = jax.jit(_clip)(grads)
  for k in grads:
    np.testing.assert_array_equal(np.asarray(out[k]), np.asarray(grads[k]))


def test_clip_uses_eps_at_the_threshold():
  # torch scales by 5 / (5 + 1e-6) < 1 at norm exactly 5;
  # optax.clip_by_global_norm would leave the gradient unchanged.
  grads = {'a': jnp.asarray([3.0, 4.0])}
  out = np.asarray(_clip(grads)['a'])
  np.testing.assert_allclose(
      out, np.asarray([3.0, 4.0]) * (5 / (5 + 1e-6)), rtol=3e-7
  )
  assert np.all(out < np.asarray([3.0, 4.0]))


def test_clip_norm_is_global_over_all_leaves():
  rng = np.random.default_rng(1)
  grads = [
      jnp.asarray(rng.standard_normal(s) * 4, jnp.float32)
      for s in ((3, 2), (7,), (2, 2, 2))
  ]
  out = _clip(grads)
  norm = math.sqrt(
      sum(float(np.sum(np.asarray(g, np.float64) ** 2)) for g in grads)
  )
  assert norm > 5
  for g, o in zip(grads, out):
    np.testing.assert_allclose(
        np.asarray(o), np.asarray(g) * 5 / (norm + 1e-6), rtol=2e-6
    )


# --------------------------------------------------------------------- adam


def test_adam_updates_track_torch_and_the_gap_decays():
  # Every update of the main group vs float64 torch.optim.Adam on the same
  # gradients. optim.py documents the one systematic difference: optax's
  # float32 bias corrections, up to ~1.3e-5 relative in the earliest updates,
  # decaying with t (the float32 rounding floor is ~1e-6).
  num_steps = 4000
  rng = np.random.default_rng(2)
  grads = {
      'w': 0.5 * rng.standard_normal((num_steps, 16)),
      # Gradients comparable to eps: the update depends on eps being added
      # outside the square root.
      'tiny': 1e-8 * rng.standard_normal((num_steps, 16)),
      'dead': np.zeros((num_steps, 2)),
  }
  grads = {k: g.astype(np.float32) for k, g in grads.items()}
  norms = np.sqrt(
      sum(np.sum(np.square(g, dtype=np.float64), 1) for g in grads.values())
  )
  assert norms.max() < 4.9  # The clip coefficient is exactly 1.
  tx = optim.make_optimizer(steps_per_epoch=10**6)  # No decay in the run.
  params = {k: jnp.zeros(g.shape[1:], jnp.float32) for k, g in grads.items()}

  def body(state, g):
    updates, state = tx.update(g, state, params)
    return state, updates

  _, updates = jax.jit(lambda s, g: jax.lax.scan(body, s, g))(
      tx.init(params), grads
  )
  np.testing.assert_array_equal(np.asarray(updates['dead']), 0.0)
  for k in ('w', 'tiny'):
    m = v = np.zeros(grads[k].shape[1:])
    want = np.empty(grads[k].shape)
    for t, g in enumerate(grads[k].astype(np.float64), start=1):
      want[t - 1], m, v = _torch_adam_step(g, m, v, t, _LR)
    got = np.asarray(updates[k], np.float64)
    rel = np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)
    assert rel.max() <= 2e-5, (k, rel.max())
    assert rel[3000:].max() <= 3e-6, (k, rel[3000:].max())


def test_inject_hyperparams_leaves_updates_unchanged():
  # make_optimizer injects the main learning rate (for logging); b1, b2 and
  # eps stay static. The updates must equal those of the same chain with
  # plain optax.adam in both groups, bitwise.
  rng = np.random.default_rng(3)
  params = {
      'canon': {'w': jnp.zeros((3, 2), jnp.float32)},
      'head': {'w': jnp.zeros((4,), jnp.float32)},
  }
  schedule = optim.main_lr_schedule(base_lr=_LR, steps_per_epoch=1)
  plain = optax.chain(
      optim.clip_by_global_norm_torch(5.0),
      optax.multi_transform(
          {
              optim.MAIN_GROUP: optax.adam(schedule, eps_root=0.0),
              optim.CANON_GROUP: optax.adam(_CANON_LR, eps_root=0.0),
          },
          optim.param_labels,
      ),
  )
  injected = optim.make_optimizer(steps_per_epoch=1)
  s_plain, s_inj = plain.init(params), injected.init(params)
  for _ in range(23):  # Crosses the decay at update 20.
    g = jax.tree.map(
        lambda p: jnp.asarray(2 * rng.standard_normal(p.shape), jnp.float32),
        params,
    )
    u_plain, s_plain = jax.jit(plain.update)(g, s_plain, params)
    u_inj, s_inj = jax.jit(injected.update)(g, s_inj, params)
    for group in ('canon', 'head'):
      np.testing.assert_array_equal(
          np.asarray(u_plain[group]['w']), np.asarray(u_inj[group]['w'])
      )


# -------------------------------------------------------------- param groups


def test_param_labels_on_nnx_state():
  model = _TinySice(nnx.Rngs(0))
  state = nnx.state(model, nnx.LoRAParam)
  for tree in (state, nnx.as_pure(state)):
    labels = _keyed(optim.param_labels(tree))
    canon = {k for k, v in labels.items() if v == optim.CANON_GROUP}
    main = {k for k, v in labels.items() if v == optim.MAIN_GROUP}
    assert canon == {
        "['canon']['blocks'][0]['bias']",
        "['canon']['blocks'][0]['kernel']",
        "['canon']['blocks'][1]['bias']",
        "['canon']['blocks'][1]['kernel']",
        "['canon']['embed']['bias']",
        "['canon']['embed']['kernel']",
    }
    assert main == {
        "['canon_proj']['bias']",
        "['canon_proj']['kernel']",
        "['encoder']['lora_a']",
        "['encoder']['lora_b']",
        "['fusion']['canonical']['bias']",
        "['fusion']['canonical']['kernel']",
        "['head']['bias']",
        "['head']['kernel']",
    }
  # The frozen backbone weight is not an optimizer leaf at all.
  assert not any('kernel' in k and 'encoder' in k for k in labels)


def test_param_labels_use_the_top_level_attribute():
  # Only the model's own `canon` attribute is the Canon encoder.
  tree = {
      'canon': {'w': np.zeros(2)},
      'canon2': {'w': np.zeros(2)},
      'head': {'canon': np.zeros(1)},
  }
  assert optim.param_labels(tree) == {
      'canon': {'w': 'canon'},
      'canon2': {'w': 'main'},
      'head': {'canon': 'main'},
  }


# ------------------------------------------------- nnx.Optimizer integration


def _synthetic_loss(model: nnx.Module, grads: Any) -> jax.Array:
  # d/dp sum(<p, g>) is exactly g, so the optimizer sees `grads` unchanged.
  params = nnx.as_pure(nnx.state(model, nnx.LoRAParam))
  return sum(
      jnp.vdot(p, g)
      for p, g in zip(jax.tree.leaves(params), jax.tree.leaves(grads))
  )


@nnx.jit
def _train_step(model: nnx.Module, optimizer: nnx.Optimizer, grads: Any):
  _, g = nnx.value_and_grad(
      _synthetic_loss, argnums=nnx.DiffState(0, nnx.LoRAParam)
  )(model, grads)
  optimizer.update(model, g)


@pytest.mark.parametrize('zero_init', [True, False])
def test_make_optimizer_with_nnx_optimizer_matches_reference(zero_init):
  steps_per_epoch, num_steps = 1, 23  # The decay starts at update 20.
  model = _TinySice(nnx.Rngs(0))
  if zero_init:
    nnx.update(
        model,
        jax.tree.map(
            jnp.zeros_like, nnx.as_pure(nnx.state(model, nnx.LoRAParam))
        ),
    )
  frozen0 = np.asarray(model.encoder.kernel[...])
  optimizer = nnx.Optimizer(
      model,
      optim.make_optimizer(steps_per_epoch=steps_per_epoch),
      wrt=nnx.LoRAParam,
  )
  pure = nnx.as_pure(nnx.state(model, nnx.LoRAParam))
  params0 = _keyed(pure)
  grads_seq = _synthetic_grads(params0, num_steps, seed=4)
  treedef = jax.tree.structure(pure)
  keys = list(params0)

  for step, grads in enumerate(grads_seq):
    _train_step(
        model,
        optimizer,
        jax.tree.unflatten(treedef, [jnp.asarray(grads[k]) for k in keys]),
    )
    logged = tunix_utils.try_get_learning_rate(optimizer.opt_state)
    assert float(logged) == float(
        optim.main_lr_schedule(base_lr=_LR, steps_per_epoch=steps_per_epoch)(
            step
        )
    )

  def lr_fn(key: str, step: int) -> float:
    if _expected_group(key) == optim.CANON_GROUP:
      return _CANON_LR
    return _main_lr(step, steps_per_epoch)

  want, clipped = _reference_torch_steps(params0, grads_seq, lr_fn)
  assert 0 < clipped < num_steps  # Both regimes are exercised.
  got = _keyed(nnx.as_pure(nnx.state(model, nnx.LoRAParam)))
  for k in keys:
    if zero_init:
      # The params are the summed updates: compare relatively. optax's
      # float32 bias corrections change each early update by up to ~1.3e-5
      # relative (see optim.py); measured here: 8e-6.
      assert np.max(np.abs(got[k] - want[k])) <= 3e-5 * np.max(
          np.abs(want[k])
      ), k
    else:
      np.testing.assert_allclose(got[k], want[k], rtol=0, atol=1e-6, err_msg=k)
  np.testing.assert_array_equal(np.asarray(model.encoder.kernel[...]), frozen0)
  assert float(logged) == np.float32(_LR) * np.float32(0.9)


def test_make_optimizer_without_canon_leaves():
  model = _TinySice(nnx.Rngs(0), with_canon=False)
  optimizer = nnx.Optimizer(
      model, optim.make_optimizer(steps_per_epoch=1), wrt=nnx.LoRAParam
  )
  before = _keyed(nnx.as_pure(nnx.state(model, nnx.LoRAParam)))
  grads = jax.tree.map(
      jnp.ones_like, nnx.as_pure(nnx.state(model, nnx.LoRAParam))
  )
  _train_step(model, optimizer, grads)
  after = _keyed(nnx.as_pure(nnx.state(model, nnx.LoRAParam)))
  # Adam's first step moves every element by lr * g / (|g| + eps) ~= lr.
  for k in before:
    np.testing.assert_allclose(before[k] - after[k], _LR, rtol=0, atol=1e-6)


# -------------------------------------------------- PeftTrainer integration


def test_peft_trainer_trains_each_group_at_its_rate():
  model = _TinySice(nnx.Rngs(0))
  frozen0 = np.asarray(model.encoder.kernel[...])
  params0 = _keyed(nnx.as_pure(nnx.state(model, nnx.LoRAParam)))

  def loss_fn(model: nnx.Module, x: jax.Array, y: jax.Array) -> jax.Array:
    return jnp.mean(jnp.square(model(x) - y))

  rng = np.random.default_rng(5)
  batch = {
      'x': rng.standard_normal((6, 3)).astype(np.float32),
      'y': rng.standard_normal((6,)).astype(np.float32),
  }
  config = peft_trainer.TrainingConfig(eval_every_n_steps=100, max_steps=1)
  trainer = peft_trainer.PeftTrainer(
      model, optim.make_optimizer(steps_per_epoch=4), config
  ).with_loss_fn(loss_fn)
  trainer.train([batch])

  after = _keyed(nnx.as_pure(nnx.state(model, nnx.LoRAParam)))
  # One Adam step moves every element with a nonzero gradient by lr.
  for k, before in params0.items():
    want = _CANON_LR if _expected_group(k) == optim.CANON_GROUP else _LR
    np.testing.assert_allclose(
        np.max(np.abs(after[k] - before)), want, rtol=0, atol=1e-6, err_msg=k
    )
  np.testing.assert_array_equal(np.asarray(model.encoder.kernel[...]), frozen0)
  lrs = trainer.metrics_logger.get_metric_history('', 'learning_rate', 'train')
  np.testing.assert_allclose(np.asarray(lrs), _LR, rtol=1e-7)
