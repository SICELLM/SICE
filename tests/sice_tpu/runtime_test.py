# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""Tests for the TPU runtime (`runtime.py`) and how `run.py` uses it.

* `make_mesh` builds the ('fsdp', 'tp') device mesh (on four CPU devices, in
  a subprocess, and on part of a TPU v4 slice of fake chips), and
  `require_single_host` stops a multi-host run.
* `data_parallel_degree` is the most devices that divide fixed batch sizes,
  and `describe_data_parallel` words a run's degree for the main log.
* `prefetch` builds the next batches on a background thread.
* `setup_runtime` points JAX's persistent compilation cache at a directory.
* `run.run` calls them, and picks the degree with the sizes the trainer
  resolves at each degree. Its tests make up the device counts by replacing
  `jax.local_device_count` and `runtime.make_mesh`, so they need no extra
  devices.

How the trainer uses `prefetch`, the degree and the mesh on real devices is
tested in `trainer_test.py`, which has two-device tests too.
"""

from __future__ import annotations

import dataclasses
import gc
import itertools
import logging
import queue
import threading
import time
import types
from unittest import mock

import jax
from jax import numpy as jnp
from jax.experimental.compilation_cache import compilation_cache
import pytest
import sice_testing
import utilsTrain

from sice_tpu import cli
from sice_tpu import handoff
from sice_tpu import outputs
from sice_tpu import run
from sice_tpu import runtime
from sice_tpu import trainer

_TPU = ["--backend", "tpu"]
# The event JAX records when it loads an executable from the cache.
_CACHE_HIT = "/jax/compilation_cache/cache_hits"
# What `runtime.describe_frozen_weights` says of a stand-in model.
_FROZEN_LINE = "[TPU] Frozen weights: 1.00 KiB in float32, on 1 chip."


# The device mesh and the one-host guard.


def test_make_mesh_is_fsdp_by_tp():
  code = (
      "from sice_tpu import runtime; m = runtime.make_mesh(4);"
      " print(m.axis_names, dict(m.shape), runtime.make_mesh(1))"
  )
  proc = sice_testing.run_on_cpu_devices(4, ["-c", code])
  assert proc.stdout.strip() == "('fsdp', 'tp') {'fsdp': 4, 'tp': 1} None"


def test_make_mesh_needs_the_devices():
  for data_parallel in (0, jax.device_count() + 1):
    with pytest.raises(ValueError, match=f"data_parallel={data_parallel} must"):
      runtime.make_mesh(data_parallel)


class _FakeV4Chip:
  """A chip of a v4-8 slice, as JAX's mesh functions see it."""

  platform = "tpu"
  device_kind = "TPU v4"
  core_on_chip = 0
  process_index = 0

  def __init__(self, i):
    self.id = i
    # The slice's four chips form a 2x2x1 cuboid.
    self.coords = (i % 2, i // 2, 0)

  def __repr__(self):
    return f"_FakeV4Chip({self.id})"


def test_make_mesh_takes_part_of_a_v4_slice(monkeypatch):
  # A degree below the device count (`--tpu_devices 3`, or `--batch_size 6`
  # on a v4-8) splits batches over the first chips, which need not fill a
  # cuboid of the slice: 3 of a v4-8's 4 chips do not.
  chips = [_FakeV4Chip(i) for i in range(4)]
  monkeypatch.setattr(jax, "devices", lambda *a: chips)
  auto = (jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto)
  for n in (3, 2):
    mesh = runtime.make_mesh(n)
    assert mesh.devices.ravel().tolist() == chips[:n]
    assert dict(mesh.shape) == {"fsdp": n, "tp": 1}
    assert mesh.axis_types == auto
  # All the chips, in the slice's topology order (`jax.make_mesh`'s).
  mesh = runtime.make_mesh(4)
  assert [chip.id for chip in mesh.devices.ravel()] == [0, 2, 1, 3]
  assert dict(mesh.shape) == {"fsdp": 4, "tp": 1}
  assert mesh.axis_types == auto


def test_single_host_guard(monkeypatch, run_main_argv):
  monkeypatch.setattr(jax, "process_count", lambda: 2)
  with pytest.raises(RuntimeError, match="2 processes"):
    runtime.require_single_host()
  monkeypatch.setattr(
      runtime,
      "setup_runtime",
      lambda d: pytest.fail("set up before the host check"),
  )
  with pytest.raises(RuntimeError):
    run.run(
        utilsTrain.parse_args(run_main_argv + _TPU),
        (),
        None,
        logging.getLogger("runtime_test.hosts"),
    )


# The degree of data parallelism.


@pytest.mark.parametrize(
    "n_devices,micro_batch,eval_batch,window_bucket,want",
    [
        # A TPU VM's chips against TPC-H (micro-batches of 4 queries).
        (8, 4, 24, 16, 4),
        (4, 4, 24, 16, 4),
        (3, 4, 24, 16, 2),
        (1, 4, 24, 16, 1),
        # Against the other workloads (one micro-batch of 24 queries).
        (8, 24, 24, 64, 8),
        (4, 24, 24, 64, 4),
        (2, 24, 24, 64, 2),
        # Each of the three sizes limits the degree on its own.
        (8, 12, 24, 48, 6),
        (8, 24, 20, 48, 4),
        (8, 24, 24, 36, 6),
        # Device counts that divide nothing.
        (7, 4, 4, 16, 4),
        (5, 6, 6, 6, 3),
        (8, 5, 7, 9, 1),
    ],
)
def test_data_parallel_degree_cases(
    n_devices, micro_batch, eval_batch, window_bucket, want
):
  got = runtime.data_parallel_degree(
      n_devices, micro_batch, eval_batch, window_bucket
  )
  assert got == want


def test_data_parallel_degree_falls_back():
  assert runtime.data_parallel_degree(8, 4, 24, 16) == 4
  assert runtime.data_parallel_degree(4, 4, 24, 16) == 4
  assert runtime.data_parallel_degree(3, 4, 24, 16) == 2
  assert runtime.data_parallel_degree(1, 4, 24, 16) == 1


def test_data_parallel_degree_is_the_largest_common_divisor_up_to_n():
  sizes = (1, 2, 3, 4, 6, 8, 12, 16, 24, 64)
  for n, *values in itertools.product(range(1, 10), sizes, sizes, sizes):
    want = max(d for d in range(1, n + 1) if all(v % d == 0 for v in values))
    assert runtime.data_parallel_degree(n, *values) == want, (n, values)


@pytest.mark.parametrize("bad", [0, -1])
@pytest.mark.parametrize("position", range(4))
def test_data_parallel_degree_needs_positive_sizes(position, bad):
  args = [8, 4, 24, 16]
  args[position] = bad
  with pytest.raises(ValueError, match="positive"):
    runtime.data_parallel_degree(*args)


def test_describe_data_parallel_all_devices():
  assert runtime.describe_data_parallel(8, 8, 24, 24, 64) == (
      "[TPU] Data parallelism over all 8 devices (micro_batch=24,"
      " eval_batch_size=24, window_bucket=64)."
  )
  assert runtime.describe_data_parallel(1, 1, 4, 4, 16) == (
      "[TPU] Data parallelism over 1 device (micro_batch=4,"
      " eval_batch_size=4, window_bucket=16)."
  )


def test_describe_data_parallel_says_why_devices_stay_idle():
  # TPC-H on a v5e-8: the micro-batch and the evaluation batch hold 4 queries.
  assert runtime.describe_data_parallel(8, 4, 4, 4, 16) == (
      "[TPU] Data parallelism over 4 of 8 devices: micro_batch=4 and"
      " eval_batch_size=4 are not multiples of 8, and 4 is the largest degree"
      " that divides micro_batch=4, eval_batch_size=4 and window_bucket=16."
      " The other 4 devices stay idle."
  )
  # One size in the way.
  assert runtime.describe_data_parallel(8, 6, 24, 24, 12) == (
      "[TPU] Data parallelism over 6 of 8 devices: window_bucket=12 is not a"
      " multiple of 8, and 6 is the largest degree that divides"
      " micro_batch=24, eval_batch_size=24 and window_bucket=12. The other 2"
      " devices stay idle."
  )
  # One device left over.
  assert runtime.describe_data_parallel(8, 7, 7, 7, 7).endswith(
      "The other 1 device stays idle."
  )


@pytest.mark.parametrize(
    "args",
    [
        (0, 1, 4, 4, 16),
        (8, 0, 4, 4, 16),
        (8, 4, 0, 4, 16),
        (8, 4, 4, -1, 16),
        (8, 4, 4, 4, 0),
        # More devices than the run can use.
        (4, 8, 8, 8, 16),
    ],
)
def test_describe_data_parallel_needs_a_possible_degree(args):
  with pytest.raises(ValueError, match="at most the device count"):
    runtime.describe_data_parallel(*args)


# The input prefetch.


def _raises_after(n, error):
  yield from range(n)
  raise error


def _prefetch_threads():
  return [
      t
      for t in threading.enumerate()
      if t.name == runtime.PREFETCH_THREAD_NAME and t.is_alive()
  ]


def _wait_for(condition, seconds=10.0):
  """Waits until `condition()` holds; False if it does not within `seconds`."""
  deadline = time.monotonic() + seconds
  while time.monotonic() < deadline:
    if condition():
      return True
    time.sleep(0.005)
  return condition()


def test_prefetch_preserves_order_and_errors():
  assert list(runtime.prefetch(iter(range(100)))) == list(range(100))
  with pytest.raises(RuntimeError, match="boom"):
    list(runtime.prefetch(_raises_after(3, RuntimeError("boom"))))


@pytest.mark.parametrize("size", [1, 2, 7, 1000])
def test_prefetch_preserves_order_for_every_queue_size(size):
  assert list(runtime.prefetch(range(50), size=size)) == list(range(50))


def test_prefetch_of_nothing_and_of_one_item():
  assert list(runtime.prefetch(iter(()))) == []
  assert list(runtime.prefetch([("a", 1)])) == [("a", 1)]


def test_prefetch_passes_the_items_on_untouched():
  items = [None, 0, "", (), {}, [1]]
  got = list(runtime.prefetch(items))
  assert got == items
  assert all(a is b for a, b in zip(got, items))


def test_prefetch_delivers_the_items_before_the_error():
  got = []
  with pytest.raises(RuntimeError, match="boom") as excinfo:
    for item in runtime.prefetch(_raises_after(3, RuntimeError("boom"))):
      got.append(item)
  assert got == [0, 1, 2]
  # It is the producer's own exception, with the producer's traceback.
  assert any(entry.name == "_raises_after" for entry in excinfo.traceback)


def test_prefetch_reraises_whatever_the_producer_raised():
  class Custom(BaseException):
    pass

  with pytest.raises(Custom):
    list(runtime.prefetch(_raises_after(2, Custom())))
  with pytest.raises(KeyError, match="missing"):
    list(runtime.prefetch(_raises_after(0, KeyError("missing"))))


def test_prefetch_is_finished_after_the_end_and_after_an_error():
  batches = runtime.prefetch(iter(range(2)))
  assert list(batches) == [0, 1]
  with pytest.raises(StopIteration):
    next(batches)
  batches = runtime.prefetch(_raises_after(1, RuntimeError("boom")))
  assert next(batches) == 0
  with pytest.raises(RuntimeError, match="boom"):
    next(batches)
  with pytest.raises(StopIteration):
    next(batches)
  # Neither leaves its thread behind, closed or not.
  assert not _prefetch_threads()


class _SlowQueue(queue.Queue):
  """A queue whose `put` is slow to return, like a thread slow to finish."""

  def put(self, item, block=True, timeout=None):
    super().put(item, block, timeout)
    time.sleep(0.05)


def _prefetch_with_a_slow_queue(source):
  slow = types.SimpleNamespace(
      Queue=_SlowQueue, Full=queue.Full, Empty=queue.Empty
  )
  with mock.patch.object(runtime, "queue", slow):
    return runtime.prefetch(source)


def test_prefetch_thread_has_ended_when_the_consumer_sees_the_end():
  # The consumer gets the last message while the producer is still returning
  # from putting it: it waits for the thread before the iteration ends.
  batches = _prefetch_with_a_slow_queue(range(2))
  assert list(batches) == [0, 1]
  assert not _prefetch_threads()


def test_prefetch_thread_has_ended_when_the_consumer_sees_the_error():
  batches = _prefetch_with_a_slow_queue(
      _raises_after(2, RuntimeError("boom"))
  )
  with pytest.raises(RuntimeError, match="boom"):
    list(batches)
  assert not _prefetch_threads()


def test_prefetch_builds_the_batches_on_a_background_thread():
  threads = []

  def source():
    for i in range(5):
      threads.append(threading.current_thread())
      yield i

  assert list(runtime.prefetch(source())) == list(range(5))
  assert len(threads) == 5
  assert threading.current_thread() not in threads
  assert {t.name for t in threads} == {runtime.PREFETCH_THREAD_NAME}
  # A daemon thread cannot keep a stuck run from exiting.
  assert all(t.daemon for t in threads)


@pytest.mark.parametrize(
    "kwargs,size", [({}, 2), ({"size": 1}, 1), ({"size": 3}, 3)]
)
def test_prefetch_runs_ahead_of_the_consumer_by_at_most_its_size(kwargs, size):
  produced = []

  def source():
    for i in itertools.count():
      produced.append(i)
      yield i

  with runtime.prefetch(source(), **kwargs) as batches:
    assert next(batches) == 0
    # While the consumer holds item 0 the producer fills the queue and builds
    # one more item, which it waits to hand over.
    ahead = list(range(size + 2))
    assert _wait_for(lambda: len(produced) >= len(ahead))
    time.sleep(0.1)
    assert produced == ahead
    assert next(batches) == 1
    assert _wait_for(lambda: len(produced) >= len(ahead) + 1)
  assert not _prefetch_threads()


def test_prefetch_size_must_be_positive():
  # A size of 0 would make an unbounded queue.
  for size in (0, -1):
    with pytest.raises(ValueError, match="size"):
      runtime.prefetch(range(3), size=size)
  assert not _prefetch_threads()


def test_prefetch_stops_its_thread_when_closed_early():
  # An endless source whose producer sits blocked on a full queue.
  batches = runtime.prefetch(itertools.count(), size=2)
  assert [next(batches) for _ in range(5)] == [0, 1, 2, 3, 4]
  assert len(_prefetch_threads()) == 1
  batches.close()
  assert not _prefetch_threads()
  with pytest.raises(StopIteration):
    next(batches)
  batches.close()  # Closing again is fine.


def test_prefetch_stops_its_thread_when_the_consumer_raises():
  class Failure(Exception):
    pass

  with pytest.raises(Failure):
    with runtime.prefetch(itertools.count()) as batches:
      next(batches)
      raise Failure
  assert not _prefetch_threads()


def test_prefetch_stops_its_thread_when_the_consumer_leaves_a_loop():
  with runtime.prefetch(itertools.count()) as batches:
    for item in batches:
      if item == 3:
        break
  assert not _prefetch_threads()


def test_prefetch_stops_its_thread_when_the_iterator_is_dropped():
  batches = runtime.prefetch(itertools.count())
  next(batches)
  assert len(_prefetch_threads()) == 1
  del batches
  gc.collect()
  assert _wait_for(lambda: not _prefetch_threads())


def test_prefetch_close_waits_for_a_batch_under_construction():
  building = threading.Event()
  release = threading.Event()

  def source():
    yield 0
    building.set()
    release.wait(10)
    yield 1

  batches = runtime.prefetch(source())
  assert next(batches) == 0
  assert building.wait(10)
  closer = threading.Thread(target=batches.close)
  closer.start()
  time.sleep(0.05)
  assert closer.is_alive()  # Still waiting for the batch being built.
  release.set()
  closer.join(10)
  assert not closer.is_alive()
  assert not _prefetch_threads()


# The persistent compilation cache.


@pytest.fixture
def cache_config():
  """Restores the process-wide persistent-cache settings after a test."""
  names = (
      "jax_compilation_cache_dir",
      "jax_persistent_cache_min_compile_time_secs",
  )
  saved = {name: getattr(jax.config, name) for name in names}
  yield
  compilation_cache.reset_cache()
  for name, value in saved.items():
    jax.config.update(name, value)


def _compile_something(offset):
  """Compiles a new function (no in-memory cache holds it)."""
  jax.jit(lambda x: x * 2 + offset)(jnp.arange(8.0)).block_until_ready()


def test_compilation_cache_written(tmp_path, cache_config):
  runtime.setup_runtime(str(tmp_path))
  jax.jit(lambda x: x * 2 + 1)(jnp.arange(8.0)).block_until_ready()
  assert any(tmp_path.iterdir())


def test_setup_runtime_sets_the_cache_options(tmp_path, cache_config):
  runtime.setup_runtime(str(tmp_path))
  assert jax.config.jax_compilation_cache_dir == str(tmp_path)
  # Every compilation is cached, not only those that took a second.
  assert jax.config.jax_persistent_cache_min_compile_time_secs == 0


def test_setup_runtime_expands_the_home_directory(
    tmp_path, monkeypatch, cache_config
):
  monkeypatch.setenv("HOME", str(tmp_path))
  monkeypatch.chdir(tmp_path)
  runtime.setup_runtime("~/.cache/sice_tpu/xla")
  cache = tmp_path / ".cache" / "sice_tpu" / "xla"
  assert jax.config.jax_compilation_cache_dir == str(cache)
  _compile_something(3)
  assert any(cache.iterdir())
  # Not a directory called "~" under the working directory.
  assert not (tmp_path / "~").exists()


def test_compilation_cache_follows_a_new_directory(tmp_path, cache_config):
  # JAX sets its cache up once per process unless it is reset: a process that
  # points it elsewhere (a test run does) must not keep writing to the first
  # directory.
  first, second = tmp_path / "first", tmp_path / "second"
  runtime.setup_runtime(str(first))
  _compile_something(1)
  assert any(first.iterdir())
  entries = sorted(p.name for p in first.iterdir())
  runtime.setup_runtime(str(second))
  _compile_something(2)
  assert any(second.iterdir())
  assert sorted(p.name for p in first.iterdir()) == entries


def test_compilation_cache_is_read_back(tmp_path, cache_config):
  runtime.setup_runtime(str(tmp_path))
  events = []

  def listener(name, **kwargs):
    del kwargs
    events.append(name)

  def new_jit():
    return jax.jit(lambda x: x * 3 + 1)

  x = jnp.arange(8.0)
  jax.monitoring.register_event_listener(listener)
  try:
    new_jit()(x).block_until_ready()
    assert _CACHE_HIT not in events
    # The same computation again, as in the next process: JAX holds no
    # executable of this function object, so it loads the cached one.
    new_jit()(x).block_until_ready()
  finally:
    jax.monitoring.unregister_event_listener(listener)
  assert _CACHE_HIT in events


# `run.run` sets the runtime up and splits batches over the devices.


class _Stop(Exception):
  """Ends `run.run` where the trainer would start."""


def _run_to_the_trainer(
    monkeypatch, dataset, args, n_devices, logger, mesh=None
):
  """Runs `run.run` up to `trainer.train_and_evaluate`, which stops it.

  Args:
    monkeypatch: pytest's monkeypatch.
    dataset: The dataset the hand-off returns.
    args: The `train.py` arguments.
    n_devices: What `jax.local_device_count()` returns.
    logger: The main logger.
    mesh: What `runtime.make_mesh` returns (the devices are made up, so it
      builds no mesh).

  Returns:
    The calls up to the trainer, in order: ("setup_runtime", cache_dir),
    ("dataset_from_reference",), ("make_mesh", degree), ("build_model",
    config, mesh) and last ("train_and_evaluate", config, mesh), with the
    mesh each was given.
  """
  calls = []

  def dataset_from_reference(*args, **kwargs):
    calls.append(("dataset_from_reference",))
    return dataset

  def make_mesh(data_parallel):
    calls.append(("make_mesh", data_parallel))
    return mesh

  def build_model(config, ds, **kwargs):
    calls.append(("build_model", config, kwargs.get("mesh")))
    return "model"

  def train_and_evaluate(config, ds, model, **kwargs):
    calls.append(("train_and_evaluate", config, kwargs.get("mesh")))
    raise _Stop

  monkeypatch.setattr(jax, "local_device_count", lambda: n_devices)
  monkeypatch.setattr(
      runtime,
      "setup_runtime",
      lambda cache_dir: calls.append(("setup_runtime", cache_dir)),
  )
  monkeypatch.setattr(handoff, "dataset_from_reference", dataset_from_reference)
  monkeypatch.setattr(runtime, "make_mesh", make_mesh)
  monkeypatch.setattr(trainer, "build_model", build_model)
  # The model is a stand-in: no frozen weights to describe.
  monkeypatch.setattr(
      runtime, "describe_frozen_weights", lambda model, mesh: _FROZEN_LINE
  )
  monkeypatch.setattr(trainer, "train_and_evaluate", train_and_evaluate)
  with pytest.raises(_Stop):
    run.run(args, (), None, logger)
  return calls


def test_run_sets_up_the_runtime_before_anything_else(
    monkeypatch, tiny_ds, run_main_argv
):
  args = utilsTrain.parse_args(
      run_main_argv + _TPU + ["--tpu_cache_dir", "/cache/xla"]
  )
  mesh = object()
  calls = _run_to_the_trainer(
      monkeypatch,
      tiny_ds,
      args,
      1,
      logging.getLogger("runtime_test.setup"),
      mesh=mesh,
  )
  assert [call[0] for call in calls] == [
      "setup_runtime",
      "dataset_from_reference",
      "make_mesh",
      "build_model",
      "train_and_evaluate",
  ]
  assert calls[0] == ("setup_runtime", "/cache/xla")
  # The mesh of the run's degree is built before the model, which is built
  # and trained on it.
  config = calls[-1][1]
  assert calls[2:] == [
      ("make_mesh", config.data_parallel),
      ("build_model", config, mesh),
      ("train_and_evaluate", config, mesh),
  ]


def test_run_checks_the_arguments_before_setting_up_the_runtime(
    monkeypatch, run_main_argv
):
  args = utilsTrain.parse_args(
      run_main_argv + _TPU + ["--cross_attn_direction", "bi"]
  )
  calls = []
  monkeypatch.setattr(
      runtime, "setup_runtime", lambda cache_dir: calls.append(cache_dir)
  )
  with pytest.raises(ValueError, match="--cross_attn_direction"):
    run.run(args, (), None, logging.getLogger("runtime_test.refused"))
  assert calls == []


# run_main.sh's tpch passes --batch_size 4 --grad_accum_steps 6: micro-batches
# of 4 queries. Its other workloads train on updates of 24 queries.
_TPCH = []
_OTHER = ["--batch_size", "24", "--grad_accum_steps", "1"]


@pytest.mark.parametrize(
    "extra,n_devices,shapes,degree,where",
    [
        # The micro-batch size, and with it the default evaluation batch and
        # window bucket, are the trainer's: TPC-H splits 4 queries, the other
        # workloads 24. A v5e-8 has 8 chips, a v4-8 4.
        (_TPCH, 8, (4, 4, 16), 4, "over 4 of 8 devices"),
        (_TPCH, 4, (4, 4, 16), 4, "over all 4 devices"),
        (_TPCH, 1, (4, 4, 16), 1, "over 1 device"),
        (_OTHER, 8, (24, 24, 64), 8, "over all 8 devices"),
        (_OTHER, 4, (24, 24, 64), 4, "over all 4 devices"),
        (_OTHER, 1, (24, 24, 64), 1, "over 1 device"),
        # A device count that divides no size.
        (_TPCH, 3, (4, 4, 16), 2, "over 2 of 3 devices"),
        # 24 queries over 6 devices, with the window bucket of that degree.
        (_OTHER, 6, (24, 24, 66), 6, "over all 6 devices"),
    ],
)
def test_run_data_parallel_degree_from_the_resolved_sizes(
    extra,
    n_devices,
    shapes,
    degree,
    where,
    monkeypatch,
    multi_window_ds,
    run_main_argv,
    caplog,
):
  args = utilsTrain.parse_args(run_main_argv + _TPU + extra)
  logger = logging.getLogger("runtime_test.degree")
  with caplog.at_level(logging.INFO, logger=logger.name):
    calls = _run_to_the_trainer(
        monkeypatch, multi_window_ds, args, n_devices, logger
    )
  config = calls[-1][1]
  # `config_from_args` leaves the evaluation batch and the window bucket at
  # their defaults: the degree comes from the sizes the trainer resolves them
  # to, which it also runs with.
  assert (config.eval_batch_size, config.window_bucket) == (None, None)
  assert tuple(trainer.batch_shapes(config)) == shapes
  assert config.data_parallel == degree
  # The run's log has the choice, once, and why if not every device is used.
  logged = [
      r.getMessage()
      for r in caplog.records
      if r.name == logger.name and "Data parallelism" in r.getMessage()
  ]
  assert logged == [runtime.describe_data_parallel(n_devices, degree, *shapes)]
  assert where in logged[0]
  assert ("largest degree" in logged[0]) == (degree < n_devices)


def test_run_logs_why_a_v5e_8_uses_four_chips_for_tpch(
    monkeypatch, multi_window_ds, run_main_argv, caplog
):
  args = utilsTrain.parse_args(run_main_argv + _TPU)
  logger = logging.getLogger("runtime_test.v5e")
  with caplog.at_level(logging.INFO, logger=logger.name):
    _run_to_the_trainer(monkeypatch, multi_window_ds, args, 8, logger)
  assert (
      "[TPU] Data parallelism over 4 of 8 devices: micro_batch=4 and"
      " eval_batch_size=4 are not multiples of 8, and 4 is the largest degree"
      " that divides micro_batch=4, eval_batch_size=4 and window_bucket=16."
      " The other 4 devices stay idle."
  ) in [r.getMessage() for r in caplog.records]


def test_run_data_parallel_degree_is_in_the_logged_config(
    monkeypatch, multi_window_ds, run_main_argv, caplog
):
  args = utilsTrain.parse_args(run_main_argv + _TPU)
  logger = logging.getLogger("runtime_test.config")
  with caplog.at_level(logging.INFO, logger=logger.name):
    _run_to_the_trainer(monkeypatch, multi_window_ds, args, 8, logger)
  (line,) = [
      r.getMessage()
      for r in caplog.records
      if r.getMessage().startswith("[TPU] TrainConfig(")
  ]
  assert "data_parallel=4" in line


def test_run_data_parallel_degree_of_an_evaluation_only_run(
    monkeypatch, multi_window_ds, run_main_argv, tmp_path
):
  # A finished cell loads its final weights and evaluates them: on every
  # device the sizes allow, too.
  (tmp_path / outputs.FINAL).mkdir()
  monkeypatch.setattr(
      outputs, "weights_dir", lambda argsP, **kw: str(tmp_path)
  )
  monkeypatch.setattr(trainer, "load_weights", lambda model, path: 7)
  args = utilsTrain.parse_args(run_main_argv + _TPU)
  calls = _run_to_the_trainer(
      monkeypatch,
      multi_window_ds,
      args,
      8,
      logging.getLogger("runtime_test.eval"),
  )
  config = calls[-1][1]
  assert config.eval_only
  assert config.data_parallel == 4


@pytest.mark.parametrize(
    "extra,n_devices,shapes,degree",
    [
        # Updates of 24 queries on 6 devices: degree 6's window bucket is 66.
        (_OTHER, 6, (24, 24, 66), 6),
        # Micro-batches of 6 queries on 8 devices: degree 6, bucket 18.
        (["--batch_size", "6", "--grad_accum_steps", "4"], 8, (6, 6, 18), 6),
    ],
)
def test_degree_tries_lower_degrees(
    extra,
    n_devices,
    shapes,
    degree,
    monkeypatch,
    multi_window_ds,
    run_main_argv,
):
  calls = _run_to_the_trainer(
      monkeypatch,
      multi_window_ds,
      utilsTrain.parse_args(run_main_argv + _TPU + extra),
      n_devices,
      logging.getLogger("runtime_test.lower"),
  )
  config = calls[-1][1]
  assert (config.data_parallel, tuple(trainer.batch_shapes(config))) == (
      degree,
      shapes,
  )


def test_tpu_devices_caps_degree(
    monkeypatch, multi_window_ds, run_main_argv, caplog
):
  logger = logging.getLogger("runtime_test.cap")
  args = utilsTrain.parse_args(run_main_argv + _TPU + ["--tpu_devices", "1"])
  with caplog.at_level(logging.INFO, logger=logger.name):
    calls = _run_to_the_trainer(monkeypatch, multi_window_ds, args, 4, logger)
  assert calls[-1][1].data_parallel == 1
  assert "[TPU] --tpu_devices 1: using 1 of the 4 local devices." in [
      r.getMessage() for r in caplog.records
  ]


def test_tpu_devices_above_the_local_count_uses_them_all(
    monkeypatch, multi_window_ds, run_main_argv, caplog
):
  logger = logging.getLogger("runtime_test.above")
  args = utilsTrain.parse_args(run_main_argv + _TPU + ["--tpu_devices", "8"])
  with caplog.at_level(logging.INFO, logger=logger.name):
    calls = _run_to_the_trainer(monkeypatch, multi_window_ds, args, 4, logger)
  assert calls[-1][1].data_parallel == 4
  messages = [r.getMessage() for r in caplog.records]
  assert not any("--tpu_devices" in m for m in messages)
  assert (
      "[TPU] Data parallelism over all 4 devices (micro_batch=4,"
      " eval_batch_size=4, window_bucket=16)."
  ) in messages


def test_window_bucket_defaults(tiny_ds, multi_window_ds, run_main_argv):
  # Plans of one window: a window per query of the micro-batch, rounded up
  # to a multiple of the degree. Otherwise 16 per 6 queries.
  assert [
      trainer.default_window_bucket(4, 1, single_window=True),
      trainer.default_window_bucket(6, 4, single_window=True),
  ] == [4, 8]
  assert [
      trainer.default_window_bucket(4, 1),
      trainer.default_window_bucket(24, 1),
  ] == [16, 64]
  args = utilsTrain.parse_args(run_main_argv + _TPU)
  assert [
      cli.config_from_args(args, ds).single_window
      for ds in (tiny_ds, multi_window_ds)
  ] == [True, False]


@pytest.mark.parametrize("n_devices", range(1, 10))
@pytest.mark.parametrize(
    "extra", [_TPCH, _OTHER, ["--batch_size", "8", "--grad_accum_steps", "3"]]
)
@pytest.mark.parametrize("dataset", ["tiny_ds", "multi_window_ds"])
def test_run_data_parallel_degree_satisfies_the_trainers_rule(
    dataset, extra, n_devices, monkeypatch, request, run_main_argv
):
  # Whatever the device count and the window bucket's rule (one window per
  # plan or more), every size the trainer resolves is a multiple of the
  # degree (so the trainer's own check cannot fail), no more devices than
  # there are are used, and no higher degree would do.
  args = utilsTrain.parse_args(run_main_argv + _TPU + extra)
  calls = _run_to_the_trainer(
      monkeypatch,
      request.getfixturevalue(dataset),
      args,
      n_devices,
      logging.getLogger("runtime_test.rule"),
  )
  config = calls[-1][1]

  def divides_its_sizes(degree):
    at_degree = dataclasses.replace(config, data_parallel=degree)
    return all(size % degree == 0 for size in trainer.batch_shapes(at_degree))

  assert 1 <= config.data_parallel <= n_devices
  assert divides_its_sizes(config.data_parallel)
  higher = range(config.data_parallel + 1, n_devices + 1)
  assert not any(divides_its_sizes(d) for d in higher)
