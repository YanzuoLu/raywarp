"""Built-in per-pass GPU/CPU profiler and VRAM hierarchy breakdown (`Renderer.profile`).

Measures every stage of a frame with zero overhead on normal `Renderer.render()` calls:
- On CUDA devices, each stage span is bracketed by `wp.Event(enable_timing=True)` pairs and
  resolved after the measured repeats via `wp.get_event_elapsed_time` (no mid-frame sync).
- On CPU devices, each stage span is timed with `time.perf_counter()`.
- Per-stage kernel launch counts are collected only while `profile()` is active via a scoped
  wrapper around `wp.launch`, `wp.launch_tiled`, and (when loaded) OptiX `Pipeline.trace`.
- Device memory is categorised across `GpuScene` and `Renderer` into six buckets
  (`geometry_bvh`, `textures`, `gi_bakes`, `outputs`, `per_world_tables`, `scratch_other`),
  deduplicated by buffer pointer so aliased views are never double-counted, alongside Warp's
  CUDA mempool current/peak usage when on CUDA.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import sys
import threading
import time
import types
from collections.abc import Callable, Generator, Iterable, Mapping
from typing import TYPE_CHECKING, Final, cast, final

import warp as wp

from raywarp._base import arguments
from raywarp.core.pipeline.platform.device import device_caps
from raywarp.core.pipeline.platform.tuning import current as current_tuning
from raywarp.core.post.grading import transform

if TYPE_CHECKING:
  from raywarp.core.pipeline.renderer import Renderer

_MIB: Final[float] = 1024.0 * 1024.0

# Canonical frame stage order reported by `RenderProfile.passes`.
STAGES: Final[tuple[str, ...]] = (
  "active_worlds",
  "device_writes",
  "lights_pack",
  "look_prepare",
  "camera_rig",
  "accel_update",
  "gi_bakes",
  "primary_trace",
  "area_shadows",
  "temporal_history",
  "imaging_display",
  "sensor_post",
  "validation",
)


@final
@dataclasses.dataclass(frozen=True, slots=True)
class PassTiming:
  """Timing and launch count for one frame stage.

  Attributes:
    name: stage identifier (one of `STAGES`).
    ms: mean elapsed time per frame in milliseconds (GPU event time on CUDA, wall time on CPU).
    launches: per-frame kernel / raygen launch count attributed to this stage.
    share: fraction of the frame's total time in `[0.0, 1.0]`.
  """

  name: str
  ms: float
  launches: int
  share: float = 0.0

  def to_dict(self) -> dict[str, object]:
    """Serialises this stage timing into a JSON-compatible dictionary."""
    return {
      "name": self.name,
      "ms": self.ms,
      "launches": self.launches,
      "share": self.share,
    }


@final
@dataclasses.dataclass(frozen=True, slots=True)
class MemoryBreakdown:
  """Categorised device memory footprint of a `GpuScene` + `Renderer` (bytes and MiB).

  Attributes:
    geometry_bvh_bytes: meshes, deformables, BVH / OptiX acceleration structures and buffers.
    textures_bytes: material textures, environment maps, IES profiles, and LUT textures.
    gi_bakes_bytes: GI probe volumes, light visibility grids, and bake staging buffers.
    outputs_bytes: render output buffers (deduplicated across aliased views).
    per_world_tables_bytes: scene slot tables, per-world overrides/defaults, and light/material
      kernel tables.
    scratch_other_bytes: camera rig, temporal history, imaging, area shadows, sensor, validation,
      and active-world scratch buffers.
    mempool_used_bytes: Warp CUDA mempool currently allocated bytes (`None` on CPU or when
      mempool is disabled).
    mempool_reserved_bytes: Warp CUDA mempool high-water reserved bytes (`None` on CPU or when
      mempool is disabled).
  """

  geometry_bvh_bytes: int
  textures_bytes: int
  gi_bakes_bytes: int
  outputs_bytes: int
  per_world_tables_bytes: int
  scratch_other_bytes: int
  mempool_used_bytes: int | None = None
  mempool_reserved_bytes: int | None = None

  @property
  def total_bytes(self) -> int:
    """Sum of all categorised device allocations in bytes."""
    return (
      self.geometry_bvh_bytes
      + self.textures_bytes
      + self.gi_bakes_bytes
      + self.outputs_bytes
      + self.per_world_tables_bytes
      + self.scratch_other_bytes
    )

  @property
  def geometry_bvh_mb(self) -> float:
    """Geometry and BVH memory in MiB."""
    return self.geometry_bvh_bytes / _MIB

  @property
  def textures_mb(self) -> float:
    """Texture and environment map memory in MiB."""
    return self.textures_bytes / _MIB

  @property
  def gi_bakes_mb(self) -> float:
    """GI probe volume and light-grid memory in MiB."""
    return self.gi_bakes_bytes / _MIB

  @property
  def outputs_mb(self) -> float:
    """Render output buffer memory in MiB."""
    return self.outputs_bytes / _MIB

  @property
  def per_world_tables_mb(self) -> float:
    """Scene and per-world table memory in MiB."""
    return self.per_world_tables_bytes / _MIB

  @property
  def scratch_other_mb(self) -> float:
    """Camera, post-process, history, and scratch buffer memory in MiB."""
    return self.scratch_other_bytes / _MIB

  @property
  def total_mb(self) -> float:
    """Total categorised device memory in MiB."""
    return self.total_bytes / _MIB

  @property
  def mempool_used_mb(self) -> float | None:
    """Warp CUDA mempool used memory in MiB (`None` on CPU)."""
    return None if self.mempool_used_bytes is None else self.mempool_used_bytes / _MIB

  @property
  def mempool_reserved_mb(self) -> float | None:
    """Warp CUDA mempool peak/reserved memory in MiB (`None` on CPU)."""
    return None if self.mempool_reserved_bytes is None else self.mempool_reserved_bytes / _MIB

  def categories(self) -> dict[str, int]:
    """Mapping from category name to byte count."""
    return {
      "geometry_bvh": self.geometry_bvh_bytes,
      "textures": self.textures_bytes,
      "gi_bakes": self.gi_bakes_bytes,
      "outputs": self.outputs_bytes,
      "per_world_tables": self.per_world_tables_bytes,
      "scratch_other": self.scratch_other_bytes,
    }

  def to_dict(self) -> dict[str, object]:
    """Serialises the VRAM breakdown into a JSON-compatible dictionary."""
    cats = self.categories()
    return {
      "categories_bytes": cats,
      "categories_mb": {k: v / _MIB for k, v in cats.items()},
      "total_bytes": self.total_bytes,
      "total_mb": self.total_mb,
      "mempool_used_bytes": self.mempool_used_bytes,
      "mempool_used_mb": self.mempool_used_mb,
      "mempool_reserved_bytes": self.mempool_reserved_bytes,
      "mempool_reserved_mb": self.mempool_reserved_mb,
    }


@final
@dataclasses.dataclass(frozen=True, slots=True)
class RenderProfile:
  """Complete performance and VRAM profile returned by `Renderer.profile()`.

  Attributes:
    device: Warp device string (e.g. `"cuda:0"` or `"cpu"`).
    backend: active traversal backend (`"optix"` or `"software"`).
    nworld: number of worlds rendered.
    ncam: number of cameras rendered.
    resolution: `(width, height)` default camera resolution in pixels.
    warmup: number of unmeasured warmup frames executed before timing.
    repeats: number of measured frames averaged into `passes` and `total_ms`.
    total_ms: mean full-frame time in milliseconds.
    passes: per-stage `PassTiming` entries in canonical `STAGES` order.
    memory: categorised device memory breakdown (`MemoryBreakdown`).
  """

  device: str
  backend: str
  nworld: int
  ncam: int
  resolution: tuple[int, int]
  warmup: int
  repeats: int
  total_ms: float
  passes: tuple[PassTiming, ...]
  memory: MemoryBreakdown

  @property
  def total_launches(self) -> int:
    """Sum of kernel / raygen launches per frame across all stages."""
    return sum(p.launches for p in self.passes)

  @property
  def fps(self) -> float:
    """Effective throughput in frames per second (`0.0` if `total_ms <= 0`)."""
    return 1000.0 / self.total_ms if self.total_ms > 0.0 else 0.0

  def pass_map(self) -> dict[str, PassTiming]:
    """Stage name -> `PassTiming` dictionary."""
    return {p.name: p for p in self.passes}

  def stage(self, name: str) -> PassTiming:
    """Returns the `PassTiming` for stage `name`.

    Raises:
      KeyError: if `name` is not a known stage.
    """
    for p in self.passes:
      if p.name == name:
        return p
    raise KeyError(f"unknown profile stage {name!r}; expected one of {STAGES}")

  def to_dict(self) -> dict[str, object]:
    """Serialises the full profile into a JSON-compatible dictionary."""
    return {
      "device": self.device,
      "backend": self.backend,
      "nworld": self.nworld,
      "ncam": self.ncam,
      "resolution": list(self.resolution),
      "warmup": self.warmup,
      "repeats": self.repeats,
      "total_ms": self.total_ms,
      "fps": self.fps,
      "total_launches": self.total_launches,
      "passes": [p.to_dict() for p in self.passes],
      "memory": self.memory.to_dict(),
    }

  def summary(self) -> str:
    """Formats a human-readable table of per-pass timings, launch counts, and VRAM hierarchy."""
    w, h = self.resolution
    lines = [
      f"Raywarp Profile ({self.device}, {self.backend}, {self.nworld}w x {self.ncam}c @ {w}x{h}, "
      f"warmup={self.warmup}, repeats={self.repeats})",
      f"{'Stage':<20} {'Time (ms)':>10} {'Share':>8} {'Launches':>10}",
      "-" * 52,
    ]
    for p in self.passes:
      lines.append(f"{p.name:<20} {p.ms:>10.3f} {p.share * 100.0:>7.1f}% {p.launches:>10d}")
    lines.append("-" * 52)
    lines.append(f"{'TOTAL':<20} {self.total_ms:>10.3f} {100.0:>7.1f}% {self.total_launches:>10d}  ({self.fps:.1f} FPS)")
    lines.append("")
    lines.append(f"{'Memory Category':<20} {'Size (MiB)':>10} {'Bytes':>14}")
    lines.append("-" * 46)
    for name, nbytes in self.memory.categories().items():
      lines.append(f"{name:<20} {nbytes / _MIB:>10.3f} {nbytes:>14,d}")
    lines.append("-" * 46)
    lines.append(f"{'TOTAL':<20} {self.memory.total_mb:>10.3f} {self.memory.total_bytes:>14,d}")
    if self.memory.mempool_used_bytes is not None and self.memory.mempool_reserved_bytes is not None:
      lines.append(
        f"Warp CUDA mempool: used={self.memory.mempool_used_mb:.3f} MiB, "
        f"peak={self.memory.mempool_reserved_mb:.3f} MiB"
      )
    return "\n".join(lines)


# --- Launch counter (active ONLY inside Renderer.profile) ----------------------------------------

_COUNTER_LOCK = threading.Lock()
_COUNTER_REFCOUNT = 0
_COUNTER_SAVED: list[tuple[object, str, object]] = []
_COUNTER_LOCAL = threading.local()


def _thread_counters() -> list[_LaunchCounter]:
  """Active `_LaunchCounter` stack for the current thread."""
  stack = getattr(_COUNTER_LOCAL, "stack", None)
  if stack is None:
    stack = []
    _COUNTER_LOCAL.stack = stack
  return stack


def _install_wrapper(target: object, attr: str, *, skip_recorded: bool = False) -> None:
  """Replaces `target.attr` once (caller holds `_COUNTER_LOCK`) if not already wrapped."""
  if any(t is target and a == attr for t, a, _ in _COUNTER_SAVED):
    return
  orig = getattr(target, attr, None)
  if not callable(orig):
    return
  fn = cast(Callable[..., object], orig)

  @functools.wraps(fn)
  def wrapped(*args: object, **kwargs: object) -> object:
    if not (skip_recorded and kwargs.get("record_cmd", False)):
      for counter in _thread_counters():
        counter.count += 1
    return fn(*args, **kwargs)

  _COUNTER_SAVED.append((target, attr, orig))
  setattr(target, attr, wrapped)


class _LaunchCounter:
  """Scoped wrapper counting Warp and OptiX launches while profiling; restored on exit."""

  def __init__(self) -> None:
    self.count = 0

  def __enter__(self) -> _LaunchCounter:
    global _COUNTER_REFCOUNT
    with _COUNTER_LOCK:
      _install_wrapper(wp, "launch", skip_recorded=True)
      _install_wrapper(wp, "launch_tiled", skip_recorded=True)
      _install_wrapper(wp.Launch, "launch")
      optix_mod = sys.modules.get("raywarp.core.trace.optix.thin_optix")
      if isinstance(optix_mod, types.ModuleType):
        pipeline_cls = getattr(optix_mod, "OptixThinPipeline", None)
        if isinstance(pipeline_cls, type):
          _install_wrapper(pipeline_cls, "trace")
      _COUNTER_REFCOUNT += 1
    _thread_counters().append(self)
    return self

  def __exit__(self, *_: object) -> None:
    global _COUNTER_REFCOUNT
    stack = _thread_counters()
    for i in range(len(stack) - 1, -1, -1):
      if stack[i] is self:
        del stack[i]
        break
    with _COUNTER_LOCK:
      _COUNTER_REFCOUNT -= 1
      if _COUNTER_REFCOUNT == 0:
        for target, attr, orig in reversed(_COUNTER_SAVED):
          setattr(target, attr, orig)
        _COUNTER_SAVED.clear()


# --- Span timing (CUDA events vs CPU perf_counter) -----------------------------------------------


class _FrameTimer:
  """Records per-stage elapsed times and launch counts across `repeats` frames."""

  def __init__(self, device: wp.Device, counter: _LaunchCounter) -> None:
    self._device = device
    self._cuda = device.is_cuda
    self._counter = counter
    self._cpu_ms: dict[str, float] = dict.fromkeys(STAGES, 0.0)
    self._cuda_spans: list[tuple[str, wp.Event, wp.Event]] = []
    self._frame_cuda_spans: list[tuple[wp.Event, wp.Event]] = []
    self._frame_cpu_ms = 0.0
    self._launches: dict[str, int] = dict.fromkeys(STAGES, 0)

  @contextlib.contextmanager
  def frame(self) -> Generator[None]:
    """Times one full frame (summed across repeats)."""
    if self._cuda:
      stream = wp.get_stream(self._device)
      start = wp.Event(self._device, enable_timing=True)
      end = wp.Event(self._device, enable_timing=True)
      stream.record_event(start)
      try:
        yield
      finally:
        stream.record_event(end)
        self._frame_cuda_spans.append((start, end))
    else:
      t0 = time.perf_counter()
      try:
        yield
      finally:
        self._frame_cpu_ms += (time.perf_counter() - t0) * 1000.0

  @contextlib.contextmanager
  def stage(self, name: str) -> Generator[None]:
    """Times one named stage span and attributes its launches to `name`."""
    before = self._counter.count
    if self._cuda:
      stream = wp.get_stream(self._device)
      start = wp.Event(self._device, enable_timing=True)
      end = wp.Event(self._device, enable_timing=True)
      stream.record_event(start)
      try:
        yield
      finally:
        stream.record_event(end)
        self._launches[name] += self._counter.count - before
        self._cuda_spans.append((name, start, end))
    else:
      t0 = time.perf_counter()
      try:
        yield
      finally:
        self._cpu_ms[name] += (time.perf_counter() - t0) * 1000.0
        self._launches[name] += self._counter.count - before

  def resolve(self, repeats: int) -> tuple[float, tuple[PassTiming, ...]]:
    """Synchronises once (on CUDA) and returns `(mean_total_ms, passes)`."""
    totals = dict(self._cpu_ms)
    total_ms = self._frame_cpu_ms
    if self._cuda:
      wp.synchronize_device(self._device)
      for name, start, end in self._cuda_spans:
        totals[name] += float(wp.get_event_elapsed_time(start, end, synchronize=False))
      total_ms = sum(float(wp.get_event_elapsed_time(s, e, synchronize=False)) for s, e in self._frame_cuda_spans)
    inv = 1.0 / repeats
    mean_stage_ms = {name: totals[name] * inv for name in STAGES}
    sum_stages = sum(mean_stage_ms.values())
    mean_total = max(total_ms * inv, sum_stages)
    denom = mean_total if mean_total > 0.0 else 1.0
    passes = tuple(
      PassTiming(
        name=name,
        ms=mean_stage_ms[name],
        launches=round(self._launches[name] * inv),
        share=mean_stage_ms[name] / denom,
      )
      for name in STAGES
    )
    return mean_total, passes


# --- Memory breakdown walker ---------------------------------------------------------------------


def _texture_bytes(tex: wp.Texture) -> int:
  """Estimates allocated device bytes for a Warp texture including its mipmap chain (exact
  block-compressed size for `CompressedTexture2D`)."""
  compressed = getattr(tex, "compressed_bytes", None)
  if compressed is not None:
    return int(compressed)
  width = int(getattr(tex, "width", 0) or 0)
  height = int(getattr(tex, "height", 0) or 0)
  depth = max(int(getattr(tex, "depth", 1) or 1), 1)
  channels = max(int(getattr(tex, "num_channels", 1) or 1), 1)
  dtype = getattr(tex, "dtype", None)
  elem_size = wp.types.type_size_in_bytes(dtype) if dtype is not None else 4
  levels = max(int(getattr(tex, "num_mip_levels", 1) or 1), 1) if getattr(tex, "is_mipmapped", False) else 1
  total = 0
  for level in range(levels):
    lw = max(width >> level, 1)
    lh = max(height >> level, 1)
    ld = max(depth >> level, 1)
    total += lw * lh * ld * channels * elem_size
  return total


def _iter_children(obj: object) -> Iterable[object]:
  """Yields child objects from containers, dataclasses, and custom instances for VRAM traversal."""
  if isinstance(obj, Mapping):
    return obj.values()
  if isinstance(obj, (list, tuple, set, frozenset)):
    return obj
  if isinstance(obj, wp.Mesh):
    return (obj.points, obj.indices, obj.velocities)
  if isinstance(obj, wp.Bvh):
    return (obj.lowers, obj.uppers)
  out: list[object] = []
  obj_dict = getattr(obj, "__dict__", None)
  if isinstance(obj_dict, dict):
    out.extend(obj_dict.values())
  for cls in type(obj).__mro__:
    slots = getattr(cls, "__slots__", ())
    if isinstance(slots, str):
      slots = (slots,)
    for slot in slots:
      if slot not in ("__dict__", "__weakref__"):
        val = getattr(obj, slot, None)
        if val is not None:
          out.append(val)
  return out


def _is_leaf_skip(obj: object) -> bool:
  """Whether `obj` is a primitive, module, type, callable, or Warp device/runtime to skip."""
  if obj is None or isinstance(obj, bool | int | float | str | bytes | bytearray | memoryview | type | types.ModuleType):
    return True
  if isinstance(obj, wp.Device) or callable(obj):
    return True
  cls_mod = type(obj).__module__
  return cls_mod.startswith(("numpy", "mujoco", "pxr", "newton", "threading", "_thread", "concurrent", "weakref"))


def _collect_bytes(
  roots: Iterable[object],
  device: wp.Device,
  seen_objs: set[int],
  seen_ptrs: set[int],
) -> int:
  """Accumulates unique device bytes reachable from `roots` on `device`."""
  stack = list(roots)
  total = 0
  while stack:
    obj = stack.pop()
    if _is_leaf_skip(obj):
      continue
    oid = id(obj)
    if oid in seen_objs:
      continue
    seen_objs.add(oid)
    if isinstance(obj, wp.array):
      if obj.device == device and obj.capacity > 0:
        ptr = int(obj.ptr) if obj.ptr else 0
        key = ptr if ptr != 0 else -oid
        if key not in seen_ptrs:
          seen_ptrs.add(key)
          total += int(obj.capacity)
      continue
    if isinstance(obj, wp.Texture):
      tex_dev = getattr(obj, "device", None)
      if tex_dev is None or tex_dev == device:
        tid = int(getattr(obj, "id", 0) or 0)
        key = -(tid if tid != 0 else oid)
        if key not in seen_ptrs:
          seen_ptrs.add(key)
          total += _texture_bytes(obj)
      continue
    if type(obj).__module__.startswith("warp.") and not isinstance(obj, wp.Mesh | wp.Bvh):
      continue
    stack.extend(_iter_children(obj))
  return total


def measure_memory[S](renderer: Renderer[S]) -> MemoryBreakdown:
  """Measures the categorised VRAM footprint of `renderer` and its `GpuScene`."""
  device = renderer.device
  scene = renderer.scene
  seen_objs: set[int] = {id(renderer), id(scene)}
  seen_ptrs: set[int] = set()

  # Order matters: claim dedicated buckets first so shared parent objects never shadow them.
  outputs_bytes = _collect_bytes((renderer._buffers,), device, seen_objs, seen_ptrs)  # noqa: SLF001
  textures_bytes = _collect_bytes(
    (
      scene.textures,
      scene.texture_array,
      scene.tex_size,
      scene.tex_layout,
      scene.environment,
      scene.ies,
      renderer._tables.dfg,  # noqa: SLF001
      renderer._tables.layers[2] if renderer._tables.layers is not None else None,  # noqa: SLF001
      renderer._lut,  # noqa: SLF001
    ),
    device,
    seen_objs,
    seen_ptrs,
  )
  gi_bakes_bytes = _collect_bytes(
    (
      renderer._baked,  # noqa: SLF001
      renderer._tables.no_gi,  # noqa: SLF001
      renderer._local_probes,  # noqa: SLF001
    ),
    device,
    seen_objs,
    seen_ptrs,
  )
  geometry_bvh_bytes = _collect_bytes(
    (
      scene.meshes,
      scene.mesh_instances,
      scene.deformables,
      scene.instance_type,
      scene.material_uv,
      scene.layers,
      renderer._software,  # noqa: SLF001
      renderer._backend,  # noqa: SLF001
      renderer._proxies,  # noqa: SLF001
    ),
    device,
    seen_objs,
    seen_ptrs,
  )
  per_world_tables_bytes = _collect_bytes(
    (
      scene.tables,
      renderer._per_world,  # noqa: SLF001
      renderer._absent,  # noqa: SLF001
      renderer._tables,  # noqa: SLF001
    ),
    device,
    seen_objs,
    seen_ptrs,
  )
  scratch_other_bytes = _collect_bytes(
    (
      renderer._rig,  # noqa: SLF001
      renderer._active,  # noqa: SLF001
      renderer._history,  # noqa: SLF001
      renderer._imaging,  # noqa: SLF001
      renderer._area,  # noqa: SLF001
      renderer._rtao,  # noqa: SLF001
      renderer._svgf,  # noqa: SLF001
      renderer._decals,  # noqa: SLF001
      renderer._sensor,  # noqa: SLF001
      renderer._watch,  # noqa: SLF001
      renderer._seed,  # noqa: SLF001
      scene.headlight,
      scene.derive_inputs,
      scene.optics_inputs,
      scene.segment_id,
      scene.binding,
    ),
    device,
    seen_objs,
    seen_ptrs,
  )

  mempool_used: int | None = None
  mempool_reserved: int | None = None
  if device.is_cuda and wp.is_mempool_enabled(device):
    mempool_used = wp.get_mempool_used_mem_current(device)
    mempool_reserved = wp.get_mempool_used_mem_high(device)

  return MemoryBreakdown(
    geometry_bvh_bytes=geometry_bvh_bytes,
    textures_bytes=textures_bytes,
    gi_bakes_bytes=gi_bakes_bytes,
    outputs_bytes=outputs_bytes,
    per_world_tables_bytes=per_world_tables_bytes,
    scratch_other_bytes=scratch_other_bytes,
    mempool_used_bytes=mempool_used,
    mempool_reserved_bytes=mempool_reserved,
  )


# --- Profiled frame execution --------------------------------------------------------------------


def _run_profiled_frame[S](
  renderer: Renderer[S],
  sim: S | None,
  seed: wp.array[wp.int32, [1]],
  timer: _FrameTimer,
) -> None:
  """Executes one eager frame of `renderer`, recording every stage in `timer`."""
  backend = renderer._backend  # noqa: SLF001
  backend.prepare(renderer.context())
  capturing = device_caps(renderer.device).capturing()
  if not capturing:
    renderer._before_replay(sim)  # noqa: SLF001

  with timer.frame():
    with timer.stage("active_worlds"):
      if renderer._active.ids is not None:  # noqa: SLF001
        renderer._active.update()  # noqa: SLF001
        renderer._reset_worlds(renderer._active.resumed)  # noqa: SLF001

    with timer.stage("device_writes"):
      renderer._device_writes(sim)  # noqa: SLF001
      slots = renderer._scene_slots(sim)  # noqa: SLF001
      frame = renderer._per_world.frame(slots, absent=renderer._absent, env_lit=renderer.features.env_lit)  # noqa: SLF001

    with timer.stage("lights_pack"):
      renderer._pack_lights(frame)  # noqa: SLF001

    with timer.stage("look_prepare"):
      look = {name: renderer._per_world.renderer_field(name) for name in transform.PER_WORLD_FIELDS}  # noqa: SLF001
      renderer._tables.grading.prepare(look)  # noqa: SLF001

    with timer.stage("camera_rig"):
      renderer._rig.pose(  # noqa: SLF001
        slots.get("camera.pos"),
        slots.get("camera.rot"),
        frame.camera_fovy,
        frame.camera_intrinsics,
        frame.camera_distortion,
        renderer._tables.launch_worlds,  # noqa: SLF001
      )

    with timer.stage("temporal_history"):
      history = renderer._history  # noqa: SLF001
      if history is not None:
        history.begin(
          frame,
          renderer._rig.pos,  # noqa: SLF001
          renderer._rig.rot,  # noqa: SLF001
          taa=renderer.settings.taa_enabled(),
          svgf=renderer.settings.svgf_enabled(),
          rtao=renderer.settings.rtao_enabled(),
        )

    with timer.stage("accel_update"):
      ctx = renderer.context()
      backend.refit(ctx, frame)

    with timer.stage("gi_bakes"):
      ctx = renderer._bake(ctx, frame)  # noqa: SLF001
      ctx = renderer._ensure_local_probes(ctx, frame)  # noqa: SLF001

    with timer.stage("primary_trace"):
      if renderer.features.counters:
        renderer._tables.counters.zero_()  # noqa: SLF001
      backend.launch(ctx, frame, seed)

    with timer.stage("area_shadows"):
      renderer._run_area(ctx, frame, seed)  # noqa: SLF001

    with timer.stage("imaging_display"):
      renderer._run_rtao(ctx, frame, seed)  # noqa: SLF001
      renderer._run_svgf(ctx, frame)  # noqa: SLF001
      renderer._run_decals(frame)  # noqa: SLF001
      renderer._run_imaging(frame)  # noqa: SLF001

    with timer.stage("temporal_history"):
      renderer._end_frame(frame)  # noqa: SLF001

    with timer.stage("sensor_post"):
      renderer._run_sensor(frame, seed)  # noqa: SLF001
      renderer._run_lut()  # noqa: SLF001

    with timer.stage("validation"):
      every = current_tuning().validate_every
      renderer._watch.end(sim, frame, renderer.features, every=every, capturing=capturing)  # noqa: SLF001


def profile_renderer[S](
  renderer: Renderer[S],
  sim: S | None = None,
  *,
  seed: int | wp.array[wp.int32, [1]] = 0,
  active: wp.array[wp.int32, [int]] | None = None,
  warmup: int = 0,
  repeats: int = 1,
) -> RenderProfile:
  """Profiles `renderer` over `repeats` measured frames (after `warmup` warmup frames).

  Args:
    renderer: open `Renderer` to profile.
    sim: simulator state passed to each frame (None for static scenes).
    seed: render seed (int or 1-element int32 device array).
    active: optional active world list (as in `Renderer.render`).
    warmup: number of unmeasured warmup frames to run before profiling (>= 0).
    repeats: number of measured frames to average (>= 1).

  Returns:
    `RenderProfile` with per-pass timings, launch counts, and categorised VRAM breakdown.
  """
  renderer._check_open("profile")  # noqa: SLF001
  warmup = arguments.check_int("warmup", warmup, low=0)
  repeats = arguments.check_int("repeats", repeats, low=1)
  seed_array = renderer._seed_array(seed)  # noqa: SLF001
  renderer._check_sim(sim)  # noqa: SLF001
  renderer._use_active(active)  # noqa: SLF001

  for _ in range(warmup):
    renderer.eager_frame(sim, seed_array, polled=False)
    renderer._renders += 1  # noqa: SLF001
  if warmup > 0 and renderer.device.is_cuda:
    wp.synchronize_device(renderer.device)

  with _LaunchCounter() as counter:
    timer = _FrameTimer(renderer.device, counter)
    for _ in range(repeats):
      _run_profiled_frame(renderer, sim, seed_array, timer)
      renderer._renders += 1  # noqa: SLF001
    total_ms, passes = timer.resolve(repeats)

  memory = measure_memory(renderer)
  return RenderProfile(
    device=str(renderer.device),
    backend=renderer.features.traversal,
    nworld=renderer.nworld,
    ncam=renderer.ncam,
    resolution=(renderer.width, renderer.height),
    warmup=warmup,
    repeats=repeats,
    total_ms=total_ms,
    passes=passes,
    memory=memory,
  )
