"""Compiles the Warp kernels of a renderer's first frame in the background, in parallel, so that
the first render does not compile them one after the other.

Warp compiles a module when one of its kernels is first launched, so a cold first frame compiles
its ~10 modules one after the other (the GI probe tracer alone takes 3-7 s of NVRTC). `start`
compiles them on background threads instead (NVRTC releases the GIL): the first frame waits for
the slowest module rather than for their sum. `first_frame` lists the kernels, as `wp.Kernel`
objects (imports: a renamed or moved kernel fails loudly), from the renderer's Features and its
trace backend's `first_frame_kernels`; a kernel missing from it still compiles on first launch.
Modules already in Warp's kernel cache load in milliseconds, so a warm start is unaffected.

Only renderer-owned kernels are listed: user binding modules compile on their ordinary launch
path, not on an unsolicited background thread. A module loads on one thread at a time, whoever
loads it (a warm-up, a launch on another thread, the caller's code):
`core/pipeline/platform/module_lock.py`.

The caller's own Warp work may run meanwhile (`tests/unit/test_warmup_threads.py`: a simulation,
host reads and a second Renderer while the modules load): the threads pass the device
explicitly (never `wp.ScopedDevice` / `ScopedStream`, whose save and restore are process-wide,
and no `array.numpy()`), `wp.force_load` restores the thread's CUDA context, and Warp (1.18)
generates code under its codegen lock and compiles in per-thread build directories.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Final, NamedTuple, final

import numpy as np
import warp as wp

from raywarp.core.pipeline import bake_keys, baked, cameras
from raywarp.core.pipeline.derive import fields
from raywarp.core.pipeline.platform import cadence
from raywarp.core.pipeline.platform.device import device_caps, process_cores
from raywarp.core.pipeline.worlds import optics, validator_kernels
from raywarp.core.pipeline.worlds import tables as per_world
from raywarp.core.post import decals as decals_lib
from raywarp.core.post.aa import taa as taa_lib
from raywarp.core.post.aa import tsr as tsr_lib
from raywarp.core.post.denoise import svgf as svgf_lib
from raywarp.core.post.display import deferred
from raywarp.core.post.sensor import effects
from raywarp.core.post.temporal import history
from raywarp.core.shade.gi import atlas as gi_atlas
from raywarp.core.shade.gi import camera_watch as gi_camera_watch
from raywarp.core.shade.gi import cube as gi_cube
from raywarp.core.shade.gi import groups as gi_groups
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.gi import rebakes as gi_rebakes
from raywarp.core.shade.gi import relight as gi_relight
from raywarp.core.shade.gi import slots as gi_slots
from raywarp.core.shade.lights import bvh as light_bvh
from raywarp.core.shade.lights import flood
from raywarp.core.shade.lights import pack as light_pack
from raywarp.core.shade.shadows import area as area_shadows
from raywarp.core.trace.accel import deformable_bvh, lbvh

if TYPE_CHECKING:
  from types import ModuleType

  from raywarp.core.trace.backend import TraceBackend
  from raywarp.core.trace.context import FrameContext

# Compile threads per block size (each runs one module's compile): the process's cores (its
# affinity mask), at most 16.
MAX_WORKERS: Final = min(16, process_cores())


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class CompileStatus:
  """What a Renderer's kernels are doing (`Renderer.compile_status`).

  Attributes:
    pending: the Warp modules still compiling or loading in the background (empty: ready).
    modules: the modules its current kernels need (`first_frame`).
    elapsed_s: seconds since that compile started.
  """

  pending: tuple[str, ...]
  modules: int
  elapsed_s: float


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class FirstFrame:
  """The Warp kernels of a frame, by the block size they are launched with.

  Attributes:
    default: launched with Warp's default block size.
    render: launched with the renderer's (`Features.block_dim`): the render kernels.
  """

  default: tuple[wp.Kernel, ...] = ()
  render: tuple[wp.Kernel, ...] = ()

  def modules(self) -> tuple[list[wp.Module], list[wp.Module]]:
    """(default, render) Warp modules of the kernels, each once, in listing order."""
    return _unique(k.module for k in self.default), _unique(k.module for k in self.render)


class WarpModule(NamedTuple):
  """One Warp module a frame loads, at the block size it loads with (None: Warp's default): a unit
  of a software renderer's nearby warm (`Renderer.nearby_modules`)."""

  module: wp.Module
  block_dim: int | None


def load(device: wp.DeviceLike, units: list[WarpModule], workers: int) -> tuple[int, int, float]:
  """Loads `units` on `device`, `workers` at a time, the bundled ones fetched first (each compiled
  into Warp's kernel cache when missing): (loaded, 0, seconds), `nearby.Plan.create`'s shape. A CUDA
  device's context is acquired on this thread before the loading threads start."""
  start = time.perf_counter()
  if not units:
    return 0, 0, time.perf_counter() - start
  dev = wp.get_device(device)
  if dev.is_cuda:
    # Warp acquires a device's primary context and makes its streams on the first read of its
    # context, without a lock: loading threads that each read it first at once could corrupt the
    # driver's state and abort the process.
    _ = dev.context
  with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="rw_module") as pool:
    list(pool.map(lambda u: _load_module(dev, u.module, u.block_dim), units))
  return len(units), 0, time.perf_counter() - start


def _unique(modules: Iterable[wp.Module]) -> list[wp.Module]:
  """`modules` without repeats (each loads on one compile thread)."""
  return list(dict.fromkeys(modules))


def kernel(k: Callable[..., None]) -> wp.Kernel:
  """A module-level `@wp.kernel` as the `wp.Kernel` it is at run time (the Warp stubs type the
  decorated function as itself).

  Raises:
    TypeError: for a function that is not a Warp kernel.
  """
  if not isinstance(k, wp.Kernel):
    raise TypeError(f"warm-up entry {k!r} is not a Warp kernel")
  return k


def module_kernels(module: ModuleType) -> tuple[wp.Kernel, ...]:
  """The module-level kernels of a Python module whose kernels are private to it.

  Raises:
    RuntimeError: when it holds none (a warm-up entry that would warm nothing).
  """
  found = tuple(wp.get_module(module.__name__).kernels.values())
  if not found:
    raise RuntimeError(f"warm-up entry {module.__name__} holds no module-level Warp kernel")
  return found


def first_frame(ctx: FrameContext, backend: TraceBackend | type[TraceBackend]) -> FirstFrame:
  """The kernels of a renderer's first frame (as far as known: see the module doc)."""
  f = ctx.features
  if ctx.settings.path.samples and ctx.effective.any_rgb and f.traversal == "software":
    from raywarp.core.trace.software_backend import path_frame_kernels  # noqa: PLC0415

    own = path_frame_kernels(ctx)
  else:
    own = backend.first_frame_kernels(f, ctx.camera_model, device_caps(ctx.scene.device))
  # Only explicitly listed renderer kernels. A binding's defining module can hold arbitrary
  # simulator/user kernels: sweeping it here races the caller's own Warp launches.
  default = [*module_kernels(cameras), *own.default]
  if ctx.scene.nlight:
    default.append(kernel(light_pack.pack))
  if baked.uses_light_bvh(ctx):
    # The Light BVH refit (`Baked.grid_for`), first launched by the frame a graph records.
    default.extend(light_bvh.refit_kernels(ctx.tables.light_pack.lights.dtype))
  if _validates(ctx):
    default.append(kernel(validator_kernels.validate))
  # What the frames can bake and build: both OptiX and Software run Wavefront, routing GI,
  # relight, and light-grid visibility through thin tracers without per-scene monolithic compiles.
  gi = ctx.effective.gi
  culling = ctx.effective.culling
  need_relight = gi and ctx.relight is not None and _relights(ctx)
  if (gi and ctx.settings.gi.update_every > 0) or ctx.settings.performance.rebuild_every > 0:
    default.append(kernel(cadence.tick))  # periodic GI updates / BVH rebuilds
  world_tree = bool(np.asarray(ctx.layout.per_world, bool).any() or ctx.scene.deformables.count)
  if world_tree and f.traversal == "software":
    default.extend(module_kernels(lbvh))  # the software world BVH's rebuilds (checked at its build)
  if need_relight:
    default += [*module_kernels(gi_relight), *module_kernels(gi_slots), *module_kernels(gi_rebakes)]
  if gi and bake_keys.camera_dependence(ctx) != gi_camera_watch.NONE:
    default.extend(module_kernels(gi_camera_watch))  # the probes' camera snapshots (`Baked.probes`)
  if ctx.scene.deformables.count:
    default.append(kernel(deformable_bvh.face_normals))  # their triangles and normals, every frame
  if _writes_columns(ctx):
    default.extend(module_kernels(per_world))  # `InstanceColumns` writes / reads, the live camera gather
  if f.history:
    default.extend(module_kernels(history))  # frame bookkeeping
  default.extend(
    _feature_kernels(
      ctx,
      gi=gi,
      culling=culling,
      need_relight=need_relight,
    )
  )
  sensor_active = (
    ctx.settings.sensor.color()
    or ctx.settings.sensor.depth != "off"
    or any(k.startswith("sensor.") for k in ctx.per_world_fields)
  )
  if sensor_active:
    default.extend(_sensor_kernels(ctx))
  if f.any_rgb:
    default.extend(_post_kernels(ctx))
  # The derived per-world fields' kernels (`derived_fields` imports this module: read at call time).
  default.extend(
    fields.kernels(
      ctx.per_world_fields,
      material_selection=fields.selects_shading(ctx.scene, ctx.per_world_fields),
      shininess=fields.reads_shininess(ctx.scene, ctx.per_world_fields),
    )
  )
  if f.world_optics:
    default.append(kernel(optics.compose_optics))  # the per-world instance optics
  return FirstFrame(default=tuple(default), render=own.render)


def _post_kernels(ctx: FrameContext) -> list[wp.Kernel]:
  """Deferred display, area shadow, SVGF, TAA, TSR, and decal kernels."""
  s = ctx.settings
  out = list(deferred.first_frame_kernels(s)) if s.deferred_display() else []
  if s.area_rays():
    out.append(kernel(area_shadows.apply_kernel))
  if s.svgf_enabled():
    out.extend(module_kernels(svgf_lib))
  if s.taa_enabled():
    out.extend(module_kernels(taa_lib))
  if s.tsr_enabled():
    out.extend(tsr_lib.TSR_KERNELS)
  if ctx.buffers.layout.has("hdr") and ctx.buffers.layout.has("position") and ctx.buffers.layout.has("normal"):
    out.extend(module_kernels(decals_lib))
  return out


def _relights(ctx: FrameContext) -> bool:
  """Whether the worlds' GI radiance inputs can differ (`baked.gi_tracked`, from the declarations
  and the binding's tables: no frame yet), so that a bake can be relit."""
  if ctx.nworld <= 1:
    return False
  if ctx.source_gi_fields or any(gi_groups.gi_slot(name) for name in ctx.per_world_fields):
    return True
  slots = {**ctx.scene.tables, **ctx.scene.binding.slots(None)}
  return any(
    gi_groups.gi_slot(name) and isinstance(a, wp.array) and a.ndim >= 1 and a.shape[0] > 1 for name, a in slots.items()
  )


def _writes_columns(ctx: FrameContext) -> bool:
  """Whether the renderer launches `per_world`'s scatter / gather: instance columns of a declared
  geometry group or instance field (`Renderer.per_world.columns`, written after the first frame:
  their module loads now, not at the first write), or live scene-camera tables
  (`per_world.LiveCameras`)."""
  groups = ctx.layout.groups.values()
  declared = any(mask.any() for mask in groups) or any(f.startswith("instance.") for f in ctx.per_world_fields)
  return bool(declared or ctx.scene.binding.cameras(None))


def _validates(ctx: FrameContext) -> bool:
  """Whether the frame's validation kernel runs (`validator.Validator.active`, as far as the
  context tells): shared scenery, per-world tables or a baked effect checked across worlds."""
  f = ctx.features
  return bool(ctx.layout.nshared or ctx.per_world_fields or (ctx.nworld > 1 and (f.gi or f.culling)))


def _sensor_kernels(ctx: FrameContext) -> list[wp.Kernel]:
  """The sensor pass's kernels (`core/post/sensor/effects.py`) for the build's color / depth
  outputs: every sensor setting and the outputs are run time, so turning noise, vignette, response
  or the depth model on, or requesting color or depth later, must load them, not compile them."""
  out: list[wp.Kernel] = []
  if ctx.features.any_rgb:
    out += [
      effects._make_color(),
      effects._make_color_hdr(),
      effects._make_refresh(),
      effects._make_refresh_hdr(),
    ]
  else:
    out.append(effects._make_refresh())
  out.append(effects.make_stereo())
  return [*out, *module_kernels(effects)]


def _feature_kernels(
  ctx: FrameContext,
  *,
  gi: bool,
  culling: bool,
  need_relight: bool = False,
) -> list[wp.Kernel]:
  """The factory-made kernels of `ctx`'s first frame: active Wavefront kernels
  (`wavefront.active_kernels`), GI probes, and light grid."""
  from raywarp.core.trace.optix import wavefront  # noqa: PLC0415

  out: list[wp.Kernel] = wavefront.active_kernels(ctx, gi=gi, culling=culling, need_relight=need_relight)
  if gi:
    # The bake's own kernels (probe groups, atlas, cube, the hidden-instance colors).
    out += [k for m in (gi_groups, gi_atlas, gi_cube, baked) for k in module_kernels(m)]
    out.append(kernel(gi_kernels.rotate_rays))
  if culling:
    out.append(kernel(flood.seed_kernel))
  return out


@final
class Warmup:
  """`first_frame`'s modules compiling on background threads (one per block size).

  A compile error is kept and raised by `wait`, before the frame launches anything.
  Workers finish before interpreter teardown, including when no first frame is rendered:
  abandoning native compiler work can race Warp's temporary-directory and runtime cleanup (an
  interrupted script exits once its compile is done).
  """

  def __init__(self, ctx: FrameContext, backend: TraceBackend, after: Warmup | None) -> None:
    """Starts the compile threads of a renderer's first-frame modules (see `first_frame`).

    `after`: an earlier warm-up of the same renderer not waited for (its Features changed
    meanwhile): these threads wait for it first, so that no module loads on two threads.
    """
    default, render = first_frame(ctx, backend).modules()
    self.modules = default + render
    self._after = after
    self._errors: list[Exception] = []
    self.started = time.perf_counter()
    # The modules loaded so far (`status`; set by the loader threads).
    self.loaded: set[str] = set()
    device = ctx.scene.device
    self._threads = [
      threading.Thread(target=self._load, args=(device, mods, block_dim), name="rw_warmup", daemon=False)
      for mods, block_dim in ((render, ctx.features.block_dim), (default, None))
      if mods
    ]
    for t in self._threads:
      t.start()

  def _load(self, device: wp.DeviceLike, mods: list[wp.Module], block_dim: int | None) -> None:
    """One compile thread: after the earlier warm-up, loads `mods` into Warp's local cache (errors
    kept for `wait`)."""
    if self._after is not None:
      self._after.join()
    try:
      self._run(device, mods, block_dim)
      self.loaded.update(m.name for m in mods)
    except Exception as e:  # noqa: BLE001 (any compile error: raised again by `wait`, on the caller's thread)
      self._errors.append(e)

  @staticmethod
  def _run(device: wp.DeviceLike, mods: list[wp.Module], block_dim: int | None) -> None:
    """Loads distinct modules `mods` on parallel threads (`_load_module`)."""
    if len(mods) == 1:
      _load_module(device, mods[0], block_dim)
      return
    with ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="rw_module") as pool:
      futures = [pool.submit(_load_module, device, mod, block_dim) for mod in mods]
      for future in futures:
        future.result()

  def status(self) -> tuple[tuple[str, ...], int, float]:
    """(the modules still loading, the modules listed, seconds since the start)."""
    pending = tuple(m.name for m in self.modules if m.name not in self.loaded)
    return pending, len(self.modules), time.perf_counter() - self.started

  def join(self) -> None:
    """Blocks until its threads (and the earlier warm-up's) are done, errors or not."""
    if self._after is not None:
      self._after.join()
    for t in self._threads:
      t.join()

  def wait(self) -> None:
    """Blocks until every listed module is loaded (and the earlier warm-up's threads are done).

    Raises:
      Exception: the first compile error of its threads (Warp's build error; the earlier
        warm-up's are not raised: its Features are no longer the renderer's).
    """
    self.join()
    if self._errors:
      raise self._errors[0]


def start(ctx: FrameContext, backend: TraceBackend, after: Warmup | None = None) -> Warmup:
  """Starts compiling a renderer's first-frame modules on background threads (`after`: see
  `Warmup`)."""
  return Warmup(ctx, backend, after)


def _load_module(device: wp.DeviceLike, module: wp.Module, block_dim: int | None) -> None:
  """Loads `module` on `device` (`wp.force_load`; a module loads on one thread at a time:
  `module_lock`)."""
  wp.force_load(device=device, modules=[module], block_dim=block_dim, max_workers=0)
