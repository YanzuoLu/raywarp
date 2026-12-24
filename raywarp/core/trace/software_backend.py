"""The software trace backend: traces all rays through Warp BVHs (on CPU and non-RTX GPUs) via
`WavefrontRenderer` + `SoftwareThinTracer`.

Available on every device and for every scene. Its structures are the renderer's software scene
BVH (`SceneBvh`, `context.SoftwareScene.bvh`: the per-world tree refit every frame, the shared one)
and the mesh BLASes, optionally built in better-aligned frames (`mesh_frames`,
`trace.mesh_trace_frames`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, final

import numpy as np
import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi import rays as trace
from raywarp.core.pipeline import warmup
from raywarp.core.pipeline.platform import tuning
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.trace.accel import bounds, query
from raywarp.core.trace.accel.bvh import SceneBvh

if TYPE_CHECKING:
  from raywarp.core.kernels.abi.features import Features
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.core.pipeline.platform.device import DeviceCaps
  from raywarp.core.pipeline.warmup import FirstFrame, Warmup
  from raywarp.core.pipeline.worlds.sharing import Layout
  from raywarp.core.shade.gi.volume import GiRays
  from raywarp.core.shade.shadows.area import AreaLaunch
  from raywarp.core.trace.backend import GridTracer
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.frame_structs import Inputs
  from raywarp.core.trace.optix.wavefront import WavefrontRenderer
  from raywarp.core.trace.rays.primary import CameraModel


def path_frame_kernels(ctx: FrameContext) -> FirstFrame:
  """Geometry preparation shared with the raster path, without unused shading kernels."""
  from raywarp.core.kernels.abi import structs  # noqa: PLC0415
  from raywarp.core.kernels.abi.output_layout import OUT_FIRST, OUT_GUIDES  # noqa: PLC0415
  from raywarp.core.trace.optix import thin_software  # noqa: PLC0415

  f = ctx.features
  default = [warmup.kernel(bounds.instance_bounds)]
  if f.mesh_frames:
    default.append(warmup.kernel(trace.mesh_trace_frames))
  out = ctx.buffers.struct(ctx.output_tables())
  if (out.table.wants & (structs.WANT_DEPTH | structs.WANT_SEG)) or (out.bits & (OUT_FIRST & ~OUT_GUIDES)):
    default.append(thin_software._make_primary_kernel(f.alpha_cutout, f.world_optics))  # noqa: SLF001
  return warmup.FirstFrame(default=tuple(default))


@final
class SoftwareBackend:
  """Warp BVH Wavefront traversal (see the module doc); one per Renderer.

  Attributes:
    warmed: the Features whose first-frame modules `warm` compiled (or compiles).
    warm: that compile while it runs (`warmup.Warmup`), None once waited for.
  """

  name: ClassVar[str] = "software"
  mesh_frames: ClassVar[bool] = True
  supersamples: ClassVar[bool] = False
  shape_types: ClassVar[tuple[int, ...]] = tuple(int(t) for t in ShapeType if t != ShapeType.FLEX)

  def __init__(self) -> None:
    """Nothing compiled yet."""
    self.warmed: Features | None = None
    self.warm: Warmup | None = None
    self._wavefront: WavefrontRenderer | None = None
    self._shared_mesh_frames_for: int | None = None
    self._static_bvh_refit_for: int | None = None

  @staticmethod
  def device_reason(caps: DeviceCaps) -> str | None:  # noqa: ARG004 (TraceBackend)
    """Always None: the software traversal runs on every device."""
    return None

  @staticmethod
  def scene_reason(scene: GpuScene, layout: Layout | None = None) -> str | None:  # noqa: ARG004 (TraceBackend)
    """Always None: the software traversal traces every geometry."""
    return None

  @staticmethod
  def analytic_planes(scene: GpuScene, layout: Layout) -> int:  # noqa: ARG004 (TraceBackend)
    """The per-world planes kept out of the worlds' BVHs (`sharing.Layout.planes`: with shared
    scenery; without, planes are BVH members)."""
    return len(layout.planes)

  @staticmethod
  def preferred(caps: DeviceCaps) -> bool:  # noqa: ARG004 (TraceBackend)
    """Always True: traversal="auto" takes it wherever OptiX is not preferred, and for the
    geometry OptiX does not trace."""
    return True

  @staticmethod
  def tracer(f: trace.TraceFeatures, cull: bool) -> trace.Tracer:
    """The software queries of `f` (`query.software_tracer`)."""
    return query.software_tracer(f, cull=cull)

  @staticmethod
  def first_frame_kernels(f: Features, model: CameraModel, caps: DeviceCaps) -> FirstFrame:  # noqa: ARG004 (TraceBackend)
    """The scene BVH refit's bounds, mesh trace frames (`mesh_frames`), and universal software
    thin-trace kernels (`thin_software._make_*`)."""
    from raywarp.core.trace.optix import thin_software  # noqa: PLC0415

    default: list[wp.Kernel] = [warmup.kernel(bounds.instance_bounds)]
    if f.mesh_frames:
      default.append(warmup.kernel(trace.mesh_trace_frames))
    default.append(thin_software._make_primary_kernel(f.alpha_cutout, f.world_optics))  # noqa: SLF001
    if f.any_rgb:
      if f.glossy > 0 or f.transparency or f.gi:
        default.append(thin_software._make_closest_kernel(f.alpha_cutout, f.world_optics))  # noqa: SLF001
      if f.shadows or f.culling or f.gi:
        default.append(
          thin_software._make_shadow_kernel(f.alpha_cutout, f.translucent_shadows, f.world_optics)  # noqa: SLF001
        )
    return warmup.FirstFrame(default=tuple(default))

  @staticmethod
  def hardware_probes(f: Features) -> bool:
    """Routes GI placement, probe, Basis, and Relight rays through `WavefrontRenderer` +
    `SoftwareThinTracer` with zero per-scene legacy compiles."""
    return f.gi

  def configure(self, ctx: FrameContext) -> None:
    """(Re)builds the scene BVH for the renderer's worlds, the mesh BLASes and the mesh-frame
    rotations."""
    f = ctx.features
    scene = ctx.scene
    sw = ctx.software
    if f.mesh_frames and ctx.layout.compact:
      raise ValueError("mesh BVH frames need per-world poses of every instance (MuJoCo's layout)")
    if sw.bvh is None or sw.bvh.nworld != ctx.nworld:
      sw.bvh = SceneBvh(scene, ctx.nworld, ctx.layout)
      self._static_bvh_refit_for = None
    sw.mesh_bvh_id = scene.meshes.bvhs(tuning.MESH_BVH, used=ctx.tables.mesh_used, framed=f.mesh_frames)
    if f.mesh_frames and sw.rot_trace is None:
      sw.mesh_frame = wp.array(scene.meshes.frames, dtype=wp.mat33, device=scene.device)
      sw.rot_trace = wp.zeros((ctx.nworld, ctx.layout.ncolumn), dtype=wp.mat33, device=scene.device)
      types = host_copy(scene.instance_type)[: ctx.layout.ncolumn]
      mesh = (types == int(ShapeType.MESH)) | (types == int(ShapeType.SDF))
      # Per-world columns first: the shared ones are read from world 0's row only (`tree_pose`).
      per_world = ctx.layout.per_world[: ctx.layout.ncolumn]
      own = np.flatnonzero(mesh & per_world)
      cols = np.concatenate([own, np.flatnonzero(mesh & ~per_world)]).astype(np.int32)
      sw.mesh_columns = wp.array(cols, dtype=int, device=scene.device)
      sw.mesh_per_world = len(own)
      self._shared_mesh_frames_for = None
    elif not f.mesh_frames:
      sw.rot_trace = None
      sw.mesh_columns = None
      self._shared_mesh_frames_for = None

  def prepare(self, ctx: FrameContext, *, wait: bool = True) -> None:
    """Starts compiling the first frame's modules of `ctx.features` (once per Features); `wait` for
    them (and for an earlier warm-up of other Features still running)."""
    if self.warmed != ctx.features:
      self.warmed = ctx.features
      self.warm = warmup.start(ctx, self, after=self.warm)
    if wait and self.warm is not None:
      self.warm.wait()
      self.warm = None

  def refit(self, ctx: FrameContext, frame: Frame) -> None:
    """Refits the scene BVH to the frame's poses; the meshes' trace frames follow them (shared
    mesh trace frames are computed once, per-world mesh frames every frame)."""
    sw = ctx.software
    if sw.bvh is None:
      raise RuntimeError("SoftwareBackend.refit before configure (no scene BVH)")
    if not (ctx.static_poses and self._static_bvh_refit_for == id(sw.bvh)):
      sw.bvh.refit(frame, ctx.settings.performance.rebuild_every)
      self._static_bvh_refit_for = id(sw.bvh) if ctx.static_poses else None
    if sw.rot_trace is not None and sw.mesh_frame is not None and sw.mesh_columns is not None:
      n_total = sw.mesh_columns.shape[0]
      n_own = sw.mesh_per_world
      if n_total > n_own and self._shared_mesh_frames_for != id(sw.rot_trace):
        wp.launch(
          trace.mesh_trace_frames,
          dim=(1, n_total),
          inputs=[frame.instance_mesh, frame.instance_rot, sw.mesh_columns, n_own, sw.mesh_frame],
          outputs=[sw.rot_trace],
          device=ctx.scene.device,
        )
        self._shared_mesh_frames_for = id(sw.rot_trace)
      if n_own > 0:
        wp.launch(
          trace.mesh_trace_frames,
          dim=(ctx.nworld, n_own),
          inputs=[frame.instance_mesh, frame.instance_rot, sw.mesh_columns, n_own, sw.mesh_frame],
          outputs=[sw.rot_trace],
          device=ctx.scene.device,
        )

  def _get_wavefront(self, device: wp.Device) -> WavefrontRenderer:
    """Returns (creating lazily if needed) the software `WavefrontRenderer` on `device`."""
    from raywarp.core.trace.optix.thin_software import SoftwareThinTracer  # noqa: PLC0415
    from raywarp.core.trace.optix.wavefront import WavefrontRenderer  # noqa: PLC0415

    if self._wavefront is None or self._wavefront.device != device:
      self._close_wavefront()
      self._wavefront = WavefrontRenderer(device, SoftwareThinTracer(device))
    return self._wavefront

  def poll_transport(self) -> None:
    """The wavefront's transport's `poll` (`TraceBackend.poll_transport`)."""
    if self._wavefront is not None and self._wavefront.transport is not None:
      self._wavefront.transport.poll()

  def _close_wavefront(self) -> None:
    """Releases the wavefront renderer once its device is done (its transport's unreported
    failure raises, the renderer released all the same)."""
    wavefront, self._wavefront = self._wavefront, None
    if wavefront is None:
      return
    try:
      if wavefront.device.is_cuda:
        wp.synchronize_device(wavefront.device)
    finally:
      wavefront.close()

  def software_bvh(self, ctx: FrameContext, frame: Frame) -> None:
    """Nothing: the scene BVH is this backend's, refit every frame."""

  def software_meshes(self, ctx: FrameContext) -> None:
    """Nothing: the mesh BLASes are built by `configure`."""

  def grid_tracer(self, ctx: FrameContext, frame: Frame, see_through: bool) -> GridTracer | None:  # noqa: ARG002 (TraceBackend)
    """Wavefront light-grid visibility tracer over the software BVH."""
    return self._get_wavefront(ctx.scene.device).grid_tracer(ctx, frame)

  def gi_tracer(self, ctx: FrameContext, frame: Frame) -> GiRays | None:
    """Wavefront GI tracer (placement, probe, Basis, Relight) over the software BVH."""
    return self._get_wavefront(ctx.scene.device).gi_tracer(ctx, frame)

  def launch(self, ctx: FrameContext, frame: Frame, seed: wp.array[wp.int32, [1]]) -> Inputs | None:
    """Launches the software `WavefrontRenderer` for the frame; returns None."""
    self._get_wavefront(ctx.scene.device).render(ctx, frame, seed)
    return None

  def area_shadows(self, ctx: FrameContext, frame: Frame, launch: AreaLaunch) -> None:
    """Traces the soft area-shadow pass through `WavefrontRenderer`."""
    self._get_wavefront(ctx.scene.device).area_shadows(ctx, frame, launch)

  def wavefront_renderer(self, ctx: FrameContext, frame: Frame) -> WavefrontRenderer:  # noqa: ARG002 (TraceBackend)
    """Returns the software `WavefrontRenderer` ready to trace against `frame`."""
    return self._get_wavefront(ctx.scene.device)

  def join_background(self) -> None:
    """Waits for the first frame's Warp modules (`TraceBackend.join_background`)."""
    if self.warm is not None:
      self.warm.join()

  def close(self) -> None:
    """Waits for a running first-frame compile (`warm`) and releases the wavefront renderer."""
    if self.warm is not None:
      self.warm.join()
      self.warm = None
    self._close_wavefront()
