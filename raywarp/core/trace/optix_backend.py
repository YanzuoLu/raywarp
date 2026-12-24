"""The OptiX trace backend: traces all rays on the GPU's RT cores through Wavefront thin-trace
(`OptixRenderer` -> `WavefrontRenderer` + `OptixThinTracer`).

Nothing here loads driver OptiX or the programs' modules at import time: `device_reason` reads the
device's `DeviceCaps.optix` and `scene_reason` the scene; the rest runs only for a Renderer that
selected this backend.
"""

from __future__ import annotations

import types
import warnings
from typing import TYPE_CHECKING, ClassVar, final

import numpy as np
import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.pipeline import warmup
from raywarp.core.pipeline.gpu_scene.gpu_scene import camera_free
from raywarp.core.pipeline.platform import tuning
from raywarp.core.pipeline.platform.device import device_caps, host_copy
from raywarp.core.trace.accel.bvh import SceneBvh

if TYPE_CHECKING:
  from raywarp.core.kernels.abi.features import Features
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.core.pipeline.platform.device import DeviceCaps
  from raywarp.core.pipeline.worlds.sharing import Layout
  from raywarp.core.shade.gi.volume import GiRays
  from raywarp.core.shade.shadows.area import AreaLaunch
  from raywarp.core.trace.backend import GridTracer
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.frame_structs import Inputs
  from raywarp.core.trace.optix.launch import OptixRenderer
  from raywarp.core.trace.optix.wavefront import WavefrontRenderer
  from raywarp.core.trace.rays.primary import CameraModel


@final
class OptixBackend:
  """Hardware ray tracing through Wavefront OptiX (see the module doc); one per Renderer.

  Attributes:
    optix: the current build (None before the first `prepare` or after `close`).
    warm: the first frame's Warp modules compiling beside a new build, None once waited for.
  """

  name: ClassVar[str] = "optix"
  mesh_frames: ClassVar[bool] = False
  supersamples: ClassVar[bool] = True
  # Every shape (height fields, SDFs as triangles); deformables are added by the scene (`resolve`).
  shape_types: ClassVar[tuple[int, ...]] = tuple(int(t) for t in ShapeType if t != ShapeType.FLEX)

  def __init__(self) -> None:
    """No build yet (`prepare` makes it)."""
    self.optix: OptixRenderer | None = None
    self.warm: warmup.Warmup | None = None

  @staticmethod
  def device_reason(caps: DeviceCaps) -> str | None:
    """None if OptiX runs on the device of `caps` (`DeviceCaps.optix`), else why not."""
    return caps.optix.reason if not caps.optix.available else None

  @staticmethod
  def scene_reason(scene: GpuScene, layout: Layout | None = None) -> str | None:
    """None if OptiX traces every geometry of `scene` and what `layout` declares, else what it
    cannot (`_unsupported`)."""
    reason = _unsupported(scene, layout)
    return None if reason is None else f"the scene has {reason}"

  @staticmethod
  def analytic_planes(scene: GpuScene, layout: Layout) -> int:  # noqa: ARG004 (TraceBackend)
    """Every rendered plane (`accel.rendered_planes`: planes are never instanced)."""
    from raywarp.core.trace.optix.accel import rendered_planes  # noqa: PLC0415 (OptiX host code: on use)

    return len(rendered_planes(scene.rendered, np.asarray(host_copy(scene.instance_type), np.int32)))

  @staticmethod
  def preferred(caps: DeviceCaps) -> bool:
    """traversal="auto" takes OptiX on GPUs with RT cores (its gain is the traversal hardware)."""
    return caps.rt_cores

  @staticmethod
  def first_frame_kernels(f: Features, model: CameraModel, caps: DeviceCaps) -> warmup.FirstFrame:  # noqa: ARG004 (TraceBackend)
    """The Warp kernels beside the fixed thin OptiX module: instance/curve/primitive writers,
    dynamic bodies, micromaps, and launch-parameter store (active Wavefront kernels are added by
    `warmup.first_frame`)."""
    from raywarp.core.trace.optix import accel, dynamic, instances, mesh_inputs  # noqa: PLC0415
    from raywarp.core.trace.optix.device import params  # noqa: PLC0415
    from raywarp.core.trace.optix.omm import kernels as omm_kernels  # noqa: PLC0415

    default = [instances.write_instances(shared=shared, world_optics=f.world_optics) for shared in (False, True)]
    default.append(instances.write_world_fused(world_optics=f.world_optics))
    default.append(instances.write_world_fused_mixed(world_optics=f.world_optics))
    shape_set = set(f.shape_types)
    default += [instances.write_curves(shared=shared) for shared in (False, True)]
    if shape_set & {
      int(ShapeType.SPHERE),
      int(ShapeType.CAPSULE),
      int(ShapeType.ELLIPSOID),
      int(ShapeType.CYLINDER),
      int(ShapeType.BOX),
    }:
      default += [instances.write_primitive_bounds(shared=shared) for shared in (False, True)]
    if f.world_optics:
      default.append(warmup.kernel(accel.write_world_flags))  # the per-world instance flags
    mods: list[types.ModuleType] = [instances, mesh_inputs]
    if int(ShapeType.FLEX) in shape_set:
      mods.append(dynamic)
    if f.alpha_cutout:
      mods.append(omm_kernels)
    default += [k for m in mods for k in warmup.module_kernels(m)]
    default.append(warmup.kernel(params.store_words))
    return warmup.FirstFrame(default=tuple(default))

  @staticmethod
  def hardware_probes(f: Features) -> bool:
    """`OptixThinTracer` serves all GI placement, probe, Basis, and Relight rays without per-scene
    kernel compiles."""
    return f.gi

  def configure(self, ctx: FrameContext) -> None:
    """No software mesh BLASes until a software ray kernel needs them (`software_meshes`)."""
    ctx.software.mesh_bvh_id = wp.zeros(max(ctx.scene.meshes.nmesh, 1), dtype=wp.uint64, device=ctx.scene.device)
    ctx.software.rot_trace = None

  def prepare(self, ctx: FrameContext, *, wait: bool = True) -> None:
    """Builds the OptiX renderer of the context's spec if needed (structures; thin PTX)."""
    from raywarp.core.trace.optix import graph, launch  # noqa: PLC0415

    key = launch.spec_key(ctx)
    if device_caps(ctx.scene.device).capturing():
      if graph.recording(wp.get_stream(ctx.scene.device)) is None:
        raise RuntimeError(
          'traversal="optix" can only be captured by Renderer.capture(step, sim) (put the simulation step '
          "in `step`): stream capture cannot record OptiX launches, so the graph is cut around them"
        )
      if self.optix is None or self.optix.key != key:
        raise RuntimeError(
          'traversal="optix": render once outside the CUDA graph capture first (it compiles the OptiX '
          "programs and builds the acceleration structures; again after changing a setting)"
        )
    if self.optix is not None and self.optix.key != key:
      if self.optix.rendered:  # built by Renderer() and never used: no warning
        warnings.warn("a compiled-in setting changed since the OptiX structures were built; rebuilding them", stacklevel=3)
      self.optix.close()
      self.optix = None
    if self.optix is None:
      self.warm = warmup.start(ctx, self, after=self.warm)
      self.optix = launch.OptixRenderer(ctx)
    self.optix.begin_frame()
    if wait and self.warm is not None:
      self.warm.wait()
      self.warm = None

  def refit(self, ctx: FrameContext, frame: Frame) -> None:
    """Nothing ahead of the frame: `launch` writes the instances and refits on the stream."""

  def software_bvh(self, ctx: FrameContext, frame: Frame) -> None:
    """Builds (on first use) and refits a 1-world software scene BVH for world-0 AABB queries
    (GI volume placement and auto local probes): all OptiX GI/grid rays trace via `OptixThinTracer`,
    so `nworld > 1` software BVH copies are never needed."""
    sw = ctx.software
    if sw.bvh is None or sw.bvh.nworld != 1:
      sw.bvh = SceneBvh(ctx.scene, 1, ctx.layout)
    sw.bvh.refit(frame, ctx.settings.performance.rebuild_every)

  def software_meshes(self, ctx: FrameContext) -> None:
    """Builds the mesh BLASes if a software helper requests them (cached by the scene)."""
    ctx.software.mesh_bvh_id = ctx.scene.meshes.bvhs(tuning.MESH_BVH, used=ctx.tables.mesh_used)

  def grid_tracer(
    self, ctx: FrameContext, frame: Frame, see_through: bool
  ) -> GridTracer | None:  # positional `see_through`: TraceBackend's
    """The build's Wavefront light-grid visibility tracer (`OptixRenderer.grid_tracer`)."""
    return self.optix.grid_tracer(ctx, frame, see_through) if self.optix is not None else None

  def gi_tracer(self, ctx: FrameContext, frame: Frame) -> GiRays | None:
    """The GI bake's rays through `OptixRenderer.gi_tracer`."""
    return self.optix.gi_tracer(ctx, frame) if self.optix is not None else None

  def launch(self, ctx: FrameContext, frame: Frame, seed: wp.array[wp.int32, [1]]) -> Inputs | None:
    """Traces a frame through Wavefront OptiX; returns None."""
    if self.optix is None:
      raise RuntimeError("OptixBackend.launch needs a build (`prepare`)")
    self.optix.render(ctx, frame, seed)
    return None

  def area_shadows(self, ctx: FrameContext, frame: Frame, launch: AreaLaunch) -> None:
    """The soft area-shadow pass through `OptixRenderer.area_shadows`."""
    if self.optix is None:
      raise RuntimeError("OptixBackend.area_shadows needs a build (`prepare`)")
    self.optix.area_shadows(ctx, launch, frame=frame)

  def wavefront_renderer(self, ctx: FrameContext, frame: Frame) -> WavefrontRenderer:
    """Refreshes OptiX acceleration structures for `frame` and returns `OptixRenderer.wavefront`."""
    if self.optix is None:
      raise RuntimeError("OptixBackend.wavefront_renderer needs a build (`prepare`)")
    self.optix.refresh(ctx, frame)
    return self.optix._open_wavefront()  # noqa: SLF001

  def join_background(self) -> None:
    """Waits for the first frame's Warp modules (`TraceBackend.join_background`)."""
    if self.warm is not None:
      self.warm.join()

  def poll_transport(self) -> None:
    """Nothing: OptiX renders no transport (`TraceBackend.poll_transport`)."""

  def close(self) -> None:
    """Waits for the first frame's compiles and releases the build (waiting for the device)."""
    if self.warm is not None:
      self.warm.join()
      self.warm = None
    if self.optix is not None:
      self.optix.close()
      self.optix = None


def _unsupported(scene: GpuScene, layout: Layout | None = None) -> str | None:
  """None if the OptiX backend can trace the scene's rendered geometry, else what it cannot: dim-1
  deformables (segments; surfaces are triangle GASes, `dynamic.py`), writable meshes, rendered
  instances unseen by the camera (`types.NO_CAMERA`), a per-world ray visibility `layout`
  declares, and media (closed medium shells or a world medium)."""
  if any(int(d) == 1 for d in scene.deformables.dim):
    return "dim-1 flex geometry"
  if np.any(camera_free(scene)[scene.rendered]):
    return "instances unseen by the camera (InstanceFlags without PRIMARY_VISIBLE)"
  if scene.meshes.writable is not None:
    return "writable meshes"
  if layout is not None and layout.nray:
    return "instances with per-world ray visibility (PerWorld.ray_visibility)"
  if scene.media is not None:
    return "media (closed medium shells or a world medium)"
  return None
