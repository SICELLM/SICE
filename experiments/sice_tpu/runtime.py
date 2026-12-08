# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""What a run on a TPU VM needs besides the model and the trainer.

* One host (`require_single_host`): a run trains on the chips of one TPU VM;
  a multi-host slice stops it before anything else.
* Data parallelism over the devices of the machine. A run splits every batch
  over as many devices as divide its sizes (`run._with_data_parallel` tries
  each degree; `data_parallel_degree` is the most devices that divide fixed
  sizes), so that a device count that does not divide a batch (a v5e-8 has
  8 chips, a TPC-H micro-batch 4 queries) costs devices, not the run.
  `describe_data_parallel` words the degree, and why devices stay idle, for
  the run's log. `make_mesh` builds the device mesh: batches split over its
  `fsdp` axis, and its `tp` axis has one device.
* A persistent XLA compilation cache (`setup_runtime`): the next cell of
  `run_main.sh`, or a run restarted on the same VM, loads the executables of
  the model's steps instead of compiling them again. The default cache
  directory (`--tpu_cache_dir`) is on the VM's disk, so the cache does not
  outlive the VM: a preempted spot TPU is deleted and created again without
  it.
* Input prefetch (`prefetch`): the training batches are built on the host
  (`data.train_batches`) while the device runs the current step.
* Frozen-weight sharding (`--tpu_shard_weights`): `should_shard_weights`
  is the rule of each setting, with a chip's memory from `device_bytes`
  (`run.run` decides). `describe_frozen_weights` words what the frozen
  weights take on each chip, and `describe_peak_memory` the most memory a
  chip used, for the run's log.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Iterator
import math
import os
import queue
import threading
from typing import TypeVar

from flax import nnx
import jax
from jax.experimental.compilation_cache import compilation_cache
import numpy as np

T = TypeVar("T")

# The device mesh's axes (`make_mesh`): batches split over `DATA_AXIS`; the
# other axis has one device, for Tunix's sharding annotations, which name it.
DATA_AXIS = "fsdp"
_MESH_AXES = (DATA_AXIS, "tp")
# The backbone's frozen weights: plain `nnx.Param`, neither adapters nor
# trained (the trained weights are `nnx.LoRAParam`s).
FROZEN = nnx.All(nnx.Param, nnx.Not(nnx.LoRAParam))
# The settings of `--tpu_shard_weights` (`should_shard_weights`).
_SHARD_WEIGHTS_SETTINGS = ("auto", "on", "off")
# The keys of a device's `memory_stats()` that the log lines read.
_BYTES_LIMIT, _PEAK_BYTES = "bytes_limit", "peak_bytes_in_use"
_GIB = 2**30
# The name of the threads that build batches ahead (`prefetch`).
PREFETCH_THREAD_NAME = "sice-prefetch"
# Seconds a blocked prefetch thread waits before it looks at its stop flag.
_POLL_SECONDS = 0.05
# What a prefetch thread queues: an item, the end of the source, an error.
_ITEM, _END, _ERROR = range(3)


def setup_runtime(cache_dir: str) -> None:
  """Points XLA's persistent compilation cache at a directory.

  Every compilation is cached (JAX's default skips those that took less than
  a second), and every later compilation of the same computation, in this
  process or another, loads the executable from `cache_dir`. Call it before
  the first computation; calling it again points the process at another
  directory.

  Args:
    cache_dir: The cache directory (`--tpu_cache_dir`); a leading `~` is
      expanded. JAX creates the directory at the first compilation.
  """
  # JAX sets its cache up once and keeps it: reset it, so that a process that
  # has used another directory (a test run) follows this one.
  compilation_cache.reset_cache()
  compilation_cache.set_cache_dir(os.path.expanduser(cache_dir))
  jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


def require_single_host() -> None:
  """Stops a run on a multi-host slice: the TPU path trains on one host.

  Raises:
    RuntimeError: If JAX runs more than one process.
  """
  n = jax.process_count()
  if n > 1:
    raise RuntimeError(
        f"--backend tpu trains on one host; this slice has {n} processes (a"
        " multi-host slice such as a v4-16). Use a single-host TPU VM such as"
        " a v4-8."
    )


def make_mesh(data_parallel: int) -> jax.sharding.Mesh | None:
  """The device mesh of a run that splits every batch over `data_parallel`.

  Args:
    data_parallel: The devices to split every batch over: the first
      `data_parallel` of `jax.devices()`.

  Returns:
    None for 1 (one device, no mesh); else a ('fsdp', 'tp') mesh of shape
    (`data_parallel`, 1). Over every device it is `jax.make_mesh`'s: all of
    `jax.devices()`, in the slice's topology order (on a v4-8, chips 0, 2, 1
    and 3). Over fewer it holds the first `data_parallel` of `jax.devices()`,
    in their order.

  Raises:
    ValueError: If `data_parallel` is below 1 or above the device count.
  """
  devices = jax.devices()
  if not 1 <= data_parallel <= len(devices):
    raise ValueError(
        f"data_parallel={data_parallel} must be at least 1 and at most the"
        f" {len(devices)} devices there are."
    )
  if data_parallel == 1:
    return None
  axis_types = (jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto)
  if data_parallel == len(devices):
    return jax.make_mesh(
        (data_parallel, 1), _MESH_AXES, axis_types=axis_types, devices=devices
    )
  # `jax.make_mesh` asserts that its devices fill a cuboid of the slice, which
  # 3 of a v4-8's 2x2x1 chips do not (`AssertionError ... dims=(2, 2, 1)`),
  # and a data-parallel axis needs no topology.
  return jax.sharding.Mesh(
      np.asarray(devices[:data_parallel]).reshape(data_parallel, 1),
      _MESH_AXES,
      axis_types=axis_types,
  )


def data_parallel_degree(
    n_devices: int, micro_batch: int, eval_batch: int, window_bucket: int
) -> int:
  """The most devices that can split batches of fixed sizes.

  A batch is split along its first axis (`trainer.TrainConfig.data_parallel`):
  the queries of a training micro-batch and of an evaluation batch, and the
  packed window axis, a multiple of the window bucket. The number of devices
  must divide all three. (A run's default window bucket depends on the
  degree: `run._with_data_parallel` tries each degree with its own sizes.)

  Args:
    n_devices: The devices the run can use (`jax.local_device_count()`).
    micro_batch: Queries per training micro-batch.
    eval_batch: Queries per evaluation batch.
    window_bucket: The window axis is a multiple of it.

  Returns:
    The largest d <= `n_devices` that divides `micro_batch`, `eval_batch` and
    `window_bucket`: `n_devices` if it does, else a smaller number, at least 1.

  Raises:
    ValueError: If an argument is not positive.
  """
  if min(n_devices, micro_batch, eval_batch, window_bucket) < 1:
    raise ValueError(
        "The device count and the batch sizes must be positive, not"
        f" n_devices={n_devices}, micro_batch={micro_batch},"
        f" eval_batch={eval_batch}, window_bucket={window_bucket}."
    )
  sizes = (micro_batch, eval_batch, window_bucket)
  for degree in range(n_devices, 1, -1):
    if all(size % degree == 0 for size in sizes):
      return degree
  return 1


def _and(items: list[str]) -> str:
  """Joins words as in 'a', 'a and b' or 'a, b and c'."""
  return ", ".join(items[:-1]) + (" and " if items[:-1] else "") + items[-1]


def _devices(n: int) -> str:
  return "1 device" if n == 1 else f"{n} devices"


def describe_data_parallel(
    n_devices: int,
    degree: int,
    micro_batch: int,
    eval_batch: int,
    window_bucket: int,
) -> str:
  """A line for the run's log: the degree of data parallelism, and why.

  The sizes are those the trainer resolves at `degree`
  (`trainer.batch_shapes`): the default window bucket depends on it.

  Args:
    n_devices: The devices the run can use.
    degree: The devices it splits every batch over
      (`run._with_data_parallel`).
    micro_batch: Queries per training micro-batch.
    eval_batch: Queries per evaluation batch.
    window_bucket: The window axis is a multiple of it.

  Returns:
    The degree and the sizes it divides; if devices stay idle, also which
    sizes the device count does not divide.

  Raises:
    ValueError: If an argument is not positive, or `degree` is above
      `n_devices`.
  """
  if (
      min(n_devices, degree, micro_batch, eval_batch, window_bucket) < 1
      or degree > n_devices
  ):
    raise ValueError(
        "The device count, the degree and the batch sizes must be positive"
        f" and the degree at most the device count, not n_devices={n_devices},"
        f" degree={degree}, micro_batch={micro_batch},"
        f" eval_batch={eval_batch}, window_bucket={window_bucket}."
    )
  sizes = {
      "micro_batch": micro_batch,
      "eval_batch_size": eval_batch,
      "window_bucket": window_bucket,
  }
  named = [f"{name}={size}" for name, size in sizes.items()]
  if degree == n_devices:
    devices = "1 device" if n_devices == 1 else f"all {n_devices} devices"
    return f"[TPU] Data parallelism over {devices} ({', '.join(named)})."
  blocking = [
      f"{name}={size}" for name, size in sizes.items() if size % n_devices
  ]
  idle = n_devices - degree
  return (
      f"[TPU] Data parallelism over {degree} of {n_devices} devices:"
      f" {_and(blocking)}"
      f" {'is not a multiple' if len(blocking) == 1 else 'are not multiples'}"
      f" of {n_devices}, and {degree} is the largest degree that divides"
      f" {_and(named)}. The other {_devices(idle)}"
      f" {'stays' if idle == 1 else 'stay'} idle."
  )


def format_bytes(n_bytes: float) -> str:
  """A size for the run's log: in GiB, MiB below 1 GiB, KiB below 1 MiB.

  Args:
    n_bytes: The size in bytes.

  Returns:
    The size with two decimals and its unit, e.g. "13.17 GiB".
  """
  for unit, scale in (("GiB", _GIB), ("MiB", 2**20)):
    if n_bytes >= scale:
      return f"{n_bytes / scale:.2f} {unit}"
  return f"{n_bytes / 2**10:.2f} KiB"


def should_shard_weights(
    setting: str, frozen_bytes: int, device_bytes: int | None
) -> bool:
  """Whether a `--tpu_shard_weights` setting splits the frozen weights.

  It applies to a run that can split them: on more than one device, with a
  backbone whose family splits its weights (`families.Family.shardable`),
  which `run.run` checks first.

  Args:
    setting: "auto", "on" or "off".
    frozen_bytes: The size of the frozen weights in bfloat16
      (`loader.frozen_bytes`); only "auto" reads it.
    device_bytes: The memory of one device (`device_bytes`), or None if it
      is unknown.

  Returns:
    "on": True; "off": False; "auto": True when the memory of a device is
    known and the frozen weights take more than a quarter of it.

  Raises:
    ValueError: For another setting.
  """
  if setting not in _SHARD_WEIGHTS_SETTINGS:
    raise ValueError(
        f"--tpu_shard_weights is one of {', '.join(_SHARD_WEIGHTS_SETTINGS)},"
        f" not {setting!r}."
    )
  if setting != "auto":
    return setting == "on"
  return device_bytes is not None and frozen_bytes > device_bytes / 4


def device_bytes() -> int | None:
  """The memory of one device: the first local device's byte limit.

  Returns:
    `memory_stats()["bytes_limit"]` of `jax.local_devices()[0]` (31.25 GiB
    on a TPU v4 chip), or None for a device without memory statistics (a
    CPU).
  """
  stats = jax.local_devices()[0].memory_stats()
  return int(stats[_BYTES_LIMIT]) if stats and _BYTES_LIMIT in stats else None


def _bytes_per_device(
    array: jax.Array, mesh: jax.sharding.Mesh | None
) -> int:
  """The bytes of `array` that each device of `mesh` holds."""
  sharding = getattr(array, "sharding", None)
  if isinstance(sharding, jax.sharding.NamedSharding) and sharding.mesh == mesh:
    return math.prod(sharding.shard_shape(array.shape)) * array.dtype.itemsize
  # Not on the mesh yet: `trainer.place_on_mesh` replicates it there.
  return array.nbytes


def describe_frozen_weights(
    model: nnx.Module, mesh: jax.sharding.Mesh | None
) -> str:
  """A line for the run's log: what the frozen weights take on each chip.

  It reads the arrays of the model's frozen weights (`FROZEN`): a weight
  split over `mesh` counts its shard on each chip (`sharding.shard_shape`),
  and a weight not yet on `mesh` counts whole, since
  `trainer.train_and_evaluate` replicates it there. Frozen weights of more
  than one dtype (the frozen float32 adapters of `--llm_mode inference`
  beside bfloat16 weights) get each dtype's size, largest first; the size
  per chip counts every dtype.

  Args:
    model: The model, e.g. from `trainer.build_model`.
    mesh: The run's device mesh (`make_mesh`), or None for one device.

  Returns:
    For example "[TPU] Frozen weights: 13.17 GiB in bfloat16, 3.29 GiB per
    chip, sharded over 4 chips (fsdp).", "[TPU] Frozen weights: 942.73 MiB
    in bfloat16, replicated on 4 chips.", "[TPU] Frozen weights: 1.27 MiB
    in float32, on 1 chip." or "[TPU] Frozen weights: 18.17 MiB in bfloat16
    and 64.00 KiB in float32, on 1 chip." (sizes as `format_bytes` writes
    them).
  """
  arrays = [
      variable.get_value()
      for _, variable in nnx.to_flat_state(nnx.state(model, FROZEN))
  ]
  total = sum(array.nbytes for array in arrays)
  by_dtype = collections.Counter()
  for array in arrays:
    by_dtype[array.dtype.name] += array.nbytes
  sizes = " and ".join(
      f"{format_bytes(n_bytes)} in {dtype}"
      for dtype, n_bytes in sorted(
          by_dtype.items(), key=lambda item: (-item[1], item[0])
      )
  )
  line = f"[TPU] Frozen weights: {sizes}"
  if mesh is None:
    return f"{line}, on 1 chip."
  per_chip = sum(_bytes_per_device(array, mesh) for array in arrays)
  if per_chip < total:
    return (
        f"{line}, {format_bytes(per_chip)} per chip, sharded over"
        f" {mesh.size} chips ({DATA_AXIS})."
    )
  return f"{line}, replicated on {mesh.size} chips."


def describe_peak_memory() -> str | None:
  """A line for the run's log: the most memory a chip has used.

  Returns:
    "[TPU] Peak memory per chip: <peak> GiB of <limit> GiB": the largest
    `peak_bytes_in_use` of the local devices (since the process started) and
    that device's `bytes_limit`. None for devices without memory statistics
    (CPUs).
  """
  stats = [device.memory_stats() or {} for device in jax.local_devices()]
  if not all(_PEAK_BYTES in s and _BYTES_LIMIT in s for s in stats):
    return None
  peak = max(stats, key=lambda s: s[_PEAK_BYTES])
  return (
      f"[TPU] Peak memory per chip: {peak[_PEAK_BYTES] / _GIB:.2f} GiB of"
      f" {peak[_BYTES_LIMIT] / _GIB:.2f} GiB"
  )


def _produce(
    iterator: Iterator[T], messages: queue.Queue, stop: threading.Event
) -> None:
  """Queues the items of `iterator`, then its end or its error; or stops.

  It never holds a reference to the `Prefetcher` it works for, so that
  dropping the `Prefetcher` can stop it (`Prefetcher.__del__`).

  Args:
    iterator: The source of the items.
    messages: The queue to the consumer, `(kind, payload)` tuples.
    stop: Set when the consumer has gone.
  """

  def put(message: tuple[int, object]) -> bool:
    # Waits for room, but not beyond the consumer's departure.
    while not stop.is_set():
      try:
        messages.put(message, timeout=_POLL_SECONDS)
        return True
      except queue.Full:
        pass
    return False

  try:
    for item in iterator:
      if not put((_ITEM, item)):
        return
    put((_END, None))
  except BaseException as error:
    # Whatever it was, the consumer gets it (it would wait for ever otherwise).
    put((_ERROR, error))


class Prefetcher(Iterator[T]):
  """The items of an iterable, built ahead on a background thread.

  Iterate over it (`prefetch` makes one). To stop before the end, `close` it
  or iterate inside a `with` statement: the thread then ends with the
  consumer. (A `Prefetcher` that is dropped stops its thread too, a moment
  later.)
  """

  def __init__(self, batches: Iterable[T], size: int):
    # Before anything can fail: `__del__` needs it.
    self._stop = threading.Event()
    if size < 1:
      raise ValueError(f"The prefetch size must be at least 1, not {size}.")
    self._messages: queue.Queue = queue.Queue(maxsize=size)
    self._finished = False
    self._thread = threading.Thread(
        target=_produce,
        args=(iter(batches), self._messages, self._stop),
        name=PREFETCH_THREAD_NAME,
        daemon=True,
    )
    self._thread.start()

  def __iter__(self) -> Prefetcher[T]:
    return self

  def __next__(self) -> T:
    if self._finished:
      raise StopIteration
    kind, payload = self._messages.get()
    if kind == _ITEM:
      return payload
    # The thread has queued its last message and is ending.
    self._finished = True
    self._join()
    if kind == _ERROR:
      raise payload
    raise StopIteration

  def __enter__(self) -> Prefetcher[T]:
    return self

  def __exit__(self, *exc_info: object) -> None:
    self.close()

  def __del__(self):
    self._stop.set()

  def _join(self) -> None:
    if threading.current_thread() is not self._thread:
      self._thread.join()

  def _drain(self) -> None:
    while True:
      try:
        self._messages.get_nowait()
      except queue.Empty:
        return

  def close(self) -> None:
    """Stops the thread, once the batch it is building is done, and ends.

    The items built ahead are dropped. Closing twice is fine.
    """
    self._finished = True
    self._stop.set()
    # A thread blocked on a full queue wakes up when the queue has room.
    self._drain()
    self._join()
    self._drain()


def prefetch(batches: Iterable[T], size: int = 2) -> Prefetcher[T]:
  """Builds the next items of `batches` on a background thread.

  The thread runs ahead of the consumer by at most `size` items (plus the one
  it is building), so the next batch is ready when the step that runs now is
  done. The items come in the order `batches` gives them. An exception that
  `batches` raises is raised to the consumer, after the items that preceded
  it. When the consumer stops before the end, `close` the result (or use it in
  a `with` statement): the thread then ends too.

  Args:
    batches: The source, iterated on the new thread. It is not iterated
      anywhere else while the `Prefetcher` lives.
    size: Items the thread may queue ahead; at least 1.

  Returns:
    An iterator over the items of `batches`.

  Raises:
    ValueError: If `size` is below 1.
  """
  return Prefetcher(batches, size)
