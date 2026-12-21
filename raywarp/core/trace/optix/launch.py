"""One Wavefront OptiX build of a Renderer (`OptixRenderer`): acceleration structures and thin-trace
wavefront renderer (`WavefrontRenderer` + `OptixThinTracer`).

A frame, enqueued on Warp's stream without host synchronisation: the structures' writes and
refits (`accel.OptixScene`, once per frame: light-grid, GI, area-shadow, and camera
passes share them) followed by `WavefrontRenderer` executing primary/secondary/shadow traces
through the single fixed thin-trace OptiX module (`thin_optix.py`).

CUDA graphs: stream capture cannot record OptiX calls (see `graph.py`). Inside `Renderer.capture`
the Warp kernels of a frame are captured as usual and the capture is cut at the OptiX calls
(refits, `optixLaunch`), which `RenderGraph.launch` enqueues between the graph segments.
"""

from __future__ import annotations

import dataclasses
import threading
import weakref
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.pipeline.platform.device import device_caps, host_copy
from raywarp.core.trace import omm_sources
from raywarp.core.trace.optix import accel, graph
from raywarp.core.trace.optix.context import address
from raywarp.core.trace.optix.dispatch import will_use_light_bvh
from raywarp.core.trace.optix.thin_optix import precompile_ptx
from raywarp.core.trace.optix.wavefront import OptixThinTracer, WavefrontRenderer, inline_fast_tier

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.shade.gi.volume import GiRays
  from raywarp.core.shade.shadows.area import AreaLaunch
  from raywarp.core.trace.backend import GridTracer
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.optix.thin_optix import (
    OptixThinFastPipeline,
    OptixThinFastRichPipeline,
    OptixThinPipeline,
  )


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class SpecKey:
  """What an OptixRenderer is built for (`spec_key`; it is rebuilt when this changes)."""

  nworld: int
  cut_all: bool  # every instance with a material may be cut out (`_cut_all`)
  micromaps: bool  # cut-out meshes may get opacity micromaps (`omm_sources.allowed`)
  world_optics: bool = False


# The tables that decide which instances are cut out (`accel.cut_instances`).
_CUT_TABLES: Final = frozenset({"material.alpha_cutoff", "instance.material"})


def _cut_all(ctx: FrameContext) -> bool:
  """Whether every instance with a material may be cut out: its cutoffs or material ids are
  per-world declarations, or live binding slots (MuJoCo's `geom_matid`: a write moves a geom onto
  a cut-out material without a rebuild), so the build cannot know the cut-out set."""
  varying = _CUT_TABLES & (ctx.per_world_fields | set(ctx.scene.binding.slots(None)))
  if "material.alpha_cutoff" in varying:
    return True
  if not varying:
    return False
  cutoff = ctx.scene.tables.get("material.alpha_cutoff")
  return cutoff is not None and cutoff.shape[-1] > 0 and _any_cutoff(cutoff)


# Whether a static cutoff table holds a cutoff > 0, per table (read back once: `_cut_all` runs at
# every frame's `spec_key`).
_CUTOFFS_LOCK: Final = threading.RLock()
_CUTOFFS: Final[weakref.WeakKeyDictionary[wp.array, bool]] = weakref.WeakKeyDictionary()


def _any_cutoff(cutoff: wp.array) -> bool:
  """Whether the static table `cutoff` has a cutoff > 0 (cached per table)."""
  with _CUTOFFS_LOCK:
    found = _CUTOFFS.get(cutoff)
    if found is not None:
      return found
  has_cutoff = bool(np.any(host_copy(cutoff) > 0.0))
  with _CUTOFFS_LOCK:
    _CUTOFFS[cutoff] = has_cutoff
    return has_cutoff


def spec_key(ctx: FrameContext) -> SpecKey:
  """What an OptixRenderer is built for (rebuilt only when world count or acceleration-structure
  flags change; runtime settings, camera model, `aa.spp`, and outputs never rebuild it)."""
  return SpecKey(
    nworld=ctx.nworld,
    cut_all=_cut_all(ctx),
    micromaps=omm_sources.allowed(ctx),
    world_optics=ctx.effective.world_optics,
  )


@final
class OptixRenderer:
  """Acceleration structures and Wavefront thin-trace renderer of a `Renderer`.

  Attributes:
    key: the build's spec (`spec_key`).
    scene: the acceleration structures (`accel.OptixScene`, None after `close`).
    wavefront: the `WavefrontRenderer` backed by `OptixThinTracer` (None after `close`).
    rendered: a frame was rendered with this build.
    fresh: the structures hold the current frame (written and built once per frame).
    closed: released (`close`); graphs captured with it raise.
  """

  def __init__(self, ctx: FrameContext) -> None:
    """Builds the acceleration structures and sets up the thin-trace `WavefrontRenderer`."""
    self.key = spec_key(ctx)
    self.device = ctx.scene.device
    caps = device_caps(self.device)
    if caps.kind == "cuda" and not caps.capturing():
      # Kick off ONLY the OptiX PTX module(s) this frame will actually execute BEFORE
      # `OptixScene(...)` so NVRTC overlaps with mesh GAS builds and compaction. Thread exact
      # `(caps, aniso, ies, light_bvh, light_linking)` gates so Frame 1 NEVER misses its cache key.
      eff = ctx.effective
      shape_set = set(eff.shape_types)
      scene_caps = (
        bool(shape_set & {int(ShapeType.SPHERE), int(ShapeType.CAPSULE)}),
        bool(shape_set & {int(ShapeType.ELLIPSOID), int(ShapeType.CYLINDER)}),
        self.key.micromaps,
      )
      use_aniso = eff.any_rgb and eff.textures and eff.anisotropy > 1
      use_ies = eff.any_rgb and not eff.unlit and eff.ies
      use_light_bvh = eff.any_rgb and not eff.unlit and will_use_light_bvh(ctx)
      use_light_linking = eff.any_rgb and not eff.unlit and (eff.light_linking or ctx.tables.linking_active)
      tier = inline_fast_tier(
        ctx,
        out_bits=ctx.buffers.layout.bits,
        has_reflective=eff.glossy > 0,
        has_light_bvh=use_light_bvh,
      )
      need_wavefront_ptx = tier == "none" or eff.gi or eff.culling or ctx.settings.area_rays()
      if need_wavefront_ptx:
        precompile_ptx(self.device, "thin", caps=scene_caps)
      if tier == "fast":
        precompile_ptx(self.device, "fast", caps=scene_caps)
        if eff.transparency:
          precompile_ptx(self.device, "fast_alpha", caps=scene_caps)
      elif tier == "rich":
        from raywarp.core.trace.optix.device import thin_fast_rich_programs  # noqa: PLC0415

        has_primary_glass = eff.any_rgb and (
          eff.transparency or eff.transmissive or eff.refraction or eff.glass_shapes
        )
        has_glass = has_primary_glass or (eff.any_rgb and eff.shadows and (eff.translucent_shadows or eff.tinted_shadows))
        spp = ctx.settings.aa.spp if eff.any_rgb else 1
        if has_glass and not has_primary_glass and spp == 1:
          precompile_ptx(
            self.device,
            "rich",
            kind=thin_fast_rich_programs.RICH_KIND_GLASS_OPAQUE,
            aniso=use_aniso,
            ies=use_ies,
            light_bvh=use_light_bvh,
            light_linking=use_light_linking,
            caps=scene_caps,
          )
        else:
          prog = thin_fast_rich_programs.rich_raygen_name(spp=spp, glass=has_glass)
          kind = thin_fast_rich_programs.RICH_KIND_BY_RAYGEN[prog]
          precompile_ptx(
            self.device,
            "rich",
            kind=kind,
            aniso=use_aniso,
            ies=use_ies,
            light_bvh=use_light_bvh,
            light_linking=use_light_linking,
            caps=scene_caps,
          )
          if has_primary_glass and spp == 1:
            precompile_ptx(
              self.device,
              "rich",
              kind=thin_fast_rich_programs.RICH_KIND_GLASS_OPAQUE,
              aniso=use_aniso,
              ies=use_ies,
              light_bvh=use_light_bvh,
              light_linking=use_light_linking,
              caps=scene_caps,
            )
        # Overlap Pass-2 compacted reflection bounce PTX compile in parallel with Pass 1!
        if eff.any_rgb and not eff.unlit and eff.glossy > 0 and spp == 1:
          bounce_kind = (
            thin_fast_rich_programs.RICH_KIND_GLASS_BOUNCE
            if has_glass
            else thin_fast_rich_programs.RICH_KIND_BOUNCE
          )
          precompile_ptx(
            self.device,
            "rich",
            kind=bounce_kind,
            ies=use_ies,
            light_bvh=use_light_bvh,
            light_linking=use_light_linking,
            caps=scene_caps,
          )
    scene = ctx.scene
    alpha_varies = self.key.world_optics or bool(
      (set(scene.binding.slots(None)) | ctx.per_world_fields) & {"instance.color", "material.base_color"}
    )
    scene_obj = accel.OptixScene(
      scene,
      ctx.nworld,
      ctx.layout,
      device=self.device,
      mesh_used=ctx.tables.mesh_used,
      reach_limits=ctx.tables.reach_limits,
      mesh_frame=None if scene.meshes.frames is None else scene.meshes.frames.astype(np.float32),
      alpha_cutout=True,
      translucent_shadows=True,
      cut_all=self.key.cut_all,
      opacity_micromaps=self.key.micromaps,
      optics=(ctx.tables.shadow_transmit, ctx.tables.twosided) if self.key.world_optics else None,
      alpha_varies=alpha_varies,
    )
    self.scene: accel.OptixScene | None = scene_obj
    self.rendered = self.fresh = self.closed = False
    self._unbuilt = False
    self._apart: tuple[int, int] | None = None
    tracer = OptixThinTracer(scene_obj, self.device, cut_fn=self._cut_thin)
    self.wavefront: WavefrontRenderer | None = WavefrontRenderer(self.device, tracer, scene=scene_obj)

  def _open_scene(self) -> accel.OptixScene:
    """The acceleration structures (raises after `close`)."""
    if self.scene is None:
      raise RuntimeError("the OptiX renderer was closed")
    return self.scene

  def _open_wavefront(self) -> WavefrontRenderer:
    """The wavefront renderer (raises after `close`)."""
    if self.wavefront is None:
      raise RuntimeError("the OptiX renderer was closed")
    return self.wavefront

  def _cut_thin(
    self, pipeline: OptixThinPipeline | OptixThinFastPipeline | OptixThinFastRichPipeline, program: str, count: int
  ) -> None:
    """Cuts a CUDA graph capture around a thin OptiX launch (`graph.Segments.cut`)."""
    segments = graph.recording(wp.get_stream(self.device))
    if segments is None:
      raise RuntimeError("an OptiX launch is captured only inside Renderer.capture (OptixBackend.prepare)")
    sc0 = self._open_scene()
    handle = sc0.worlds.handle
    shared_handle = sc0.shared.handle
    build, self._unbuilt = self._unbuilt, False
    apart = build and self._apart is not None

    def work(stream: wp.Stream) -> None:
      sc = self._open_scene()
      if apart:
        sc.rebuild_apart(stream)
      elif build:
        sc.build(stream)
      if build and (sc.worlds.handle != handle or sc.shared.handle != shared_handle):
        raise RuntimeError("the OptiX IAS handle changed after the graph was captured")
      pipeline.trace(stream, program, count)

    def check() -> str | None:
      if self.closed or self.scene is None:
        return "the OptiX renderer of this graph was rebuilt or closed since the capture: capture again"
      if pipeline.destroyed:
        return "the OptiX thin pipeline of this graph was released: capture again"
      if self.scene.worlds.handle != handle or self.scene.shared.handle != shared_handle:
        return "the OptiX IAS handle changed after the graph was captured"
      return None

    segments.cut(work, check=check)

  def begin_frame(self) -> None:
    """A new frame: its first `refresh` writes and builds the structures."""
    self.fresh = False
    self._apart = None

  def refresh(self, ctx: FrameContext, frame: Frame) -> None:
    """Writes and builds the structures for this frame, once (the build is left to the frame's
    first cut in a capture, `_cut_thin`)."""
    if self.fresh:
      return
    sc = self._open_scene()
    sc.rebuild_every = ctx.settings.performance.rebuild_every
    sc.write(frame, visibility=ctx.features.visibility, poses_unchanged=ctx.static_poses)
    self._apart = None
    capturing = device_caps(self.device).capturing()
    self._unbuilt = capturing and sc.needs_build
    if not capturing:
      sc.build(wp.get_stream(self.device))
    self.fresh = True

  def _bake_structures(self, ctx: FrameContext, frame: Frame, colors: wp.array[wp.vec4, [int, int]]) -> None:
    """Writes and builds the structures of `frame` with the probe geometry's instance colors
    `colors`, once per frame and colors; inside a capture the build is left to `_cut_thin`."""
    if colors is frame.instance_color:
      self.refresh(ctx, frame)
      return
    key = (id(frame), address(colors))
    if self._apart == key:
      return
    apart = dataclasses.replace(frame, instance_color=colors)
    sc = self._open_scene()
    sc.rebuild_every = ctx.settings.performance.rebuild_every
    if device_caps(self.device).capturing():
      sc.write(apart, visibility=ctx.features.visibility)
      self._unbuilt = True
    else:
      sc.build_apart(apart, wp.get_stream(self.device), visibility=ctx.features.visibility)
    self._apart = key
    self.fresh = False

  def grid_tracer(self, ctx: FrameContext, frame: Frame, see_through: bool) -> GridTracer | None:
    """The light grid's visibility test traced via `WavefrontRenderer` over world 0 of `frame`."""
    if device_caps(self.device).capturing():
      return None

    def _prepare() -> None:
      if see_through:
        self._open_scene().build_apart(frame, wp.get_stream(self.device), visibility=ctx.features.visibility)
        self.fresh, self._apart = False, None
      else:
        self.refresh(ctx, frame)

    return self._open_wavefront().grid_tracer(ctx, frame, prepare=_prepare)

  def gi_tracer(self, ctx: FrameContext, frame: Frame) -> GiRays:
    """The GI bake's rays traced via `WavefrontRenderer` over `_bake_structures`."""
    return self._open_wavefront().gi_tracer(
      ctx, frame, prepare_structures=lambda src, cols: self._bake_structures(ctx, src, cols)
    )

  def area_shadows(self, ctx: FrameContext, launch: AreaLaunch, *, frame: Frame) -> None:
    """Launches the soft area-shadow pass through `WavefrontRenderer`."""
    self.refresh(ctx, frame)
    self._open_wavefront().area_shadows(ctx, frame, launch)

  def render(self, ctx: FrameContext, frame: Frame, seed: wp.array[wp.int32, [1]]) -> None:
    """Updates the acceleration structures and traces a frame."""
    self.refresh(ctx, frame)
    self.rendered = True
    self._open_wavefront().render(ctx, frame, seed)

  def close(self) -> None:
    """Releases the OptiX acceleration structures and Wavefront renderer (waits for the device)."""
    if self.closed:
      return
    self.closed = True
    wp.synchronize_device(self.device)
    if self.wavefront is not None:
      self.wavefront.close()
      self.wavefront = None
    if self.scene is not None:
      close_scene = getattr(self.scene, "close", None)
      if callable(close_scene):
        close_scene()
      self.scene = None
