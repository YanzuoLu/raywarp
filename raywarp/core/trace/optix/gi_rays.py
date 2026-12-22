"""Wavefront GI ray tracing (`WavefrontGiRays`, `WavefrontPlacement`, `_GiScratch`).

Routes GI probe placement (`survey`, `static`, `walls`, `ao`), probe baking, linear light-group
basis tracing, and per-world relighting through `ThinTracer` and the scene-free `wf_gi` kernels.

Node graphs: a launch that evaluates them spans at most their scratch lanes (one per ray); a hit
whose material has several live leaves (`shader_graph.Continuation.LOCAL`) is shaded once per leaf
on the layer's one closest-hit trace, each pass with its own shadow batch, the passes after the
first before it where the ray's state steps at pass 0.

A frame the transport reaches (`dispatch.gi_transport`: a medium, or a graph that continues one
ray per leaf) bakes its probe, relight and basis rays in the transport instead
(`TransportRunner.trace_gi`): each bake's own rays and their first hits (`wf_gi.make_*_roots`, one
closest-hit trace keeping both sides), shaded and written by the transport to the bake's own
outputs, its later bounces traced again (`retraces_bounces`).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, final

import numpy as np
import warp as wp

from raywarp.core.kernels import transport, wf_gi, wf_secondary
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
from raywarp.core.kernels.wf_common import (
  WF_MODULE_OPTIONS,
  ShadowBatch,
  WavefrontChunk,
  WavefrontGeo,
  reset_counter_kernel,
)
from raywarp.core.pipeline.gpu_scene.gpu_scene import shadow_transmit
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.trace.optix.device.thin_programs import THIN_CLOSEST_BATCH, THIN_SHADOW_BATCH
from raywarp.core.trace.optix.dispatch import (
  _alloc_closest_batch,
  _copy_struct,
  _materials_from_layered,
  _new_chunk,
  _wavefront_trace_flags,
  _wavefront_word,
  build_wavefront_structs,
  gi_transport,
  leaf_passes,
)
from raywarp.core.trace.optix.thin_software import SoftwareThinTracer

if TYPE_CHECKING:
  from collections.abc import Callable

  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.shade.gi import basis as gi_basis
  from raywarp.core.shade.gi.cube import Cube
  from raywarp.core.shade.gi.relight import RelightTracer
  from raywarp.core.shade.gi.volume import ProbeInputs
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.optix.wavefront import WavefrontRenderer

wp.set_module_options(dict(WF_MODULE_OPTIONS))


@final
class _GiScratch:
  """Lazily grown chunk scratch buffers for wavefront GI placement, probe bake, and light grid."""

  def __init__(self, device: wp.Device) -> None:
    self.device = device
    self.ray_cap = 0
    self.sh_cap = 0
    self.cb_fwd = _alloc_closest_batch(1, device)
    self.cb_rev = _alloc_closest_batch(1, device)
    self.free = self._alloc_free(1)
    self.probe = self._alloc_probe(1)
    self.basis_st = self._alloc_basis(1)
    self.keys = wp.zeros(1, dtype=wp.vec3i, device=device)
    self.sq = self._alloc_sq(1, 1)
    self.area_pix_cap = 0
    self.area_item_cap = 0
    self.area_pq = self._alloc_area_pq(1)
    self.area_cb = _alloc_closest_batch(1, device, count=self.area_pq.count)
    self.area_iq = self._alloc_area_iq(1)

  def _alloc_area_pq(self, cap: int) -> wf_secondary.AreaPixelQueue:
    dev = self.device
    pq = wf_secondary.AreaPixelQueue()
    pq.world_adr = wp.zeros(cap, dtype=wp.vec2i, device=dev)
    pq.pixel_info = wp.zeros(cap, dtype=wp.vec3i, device=dev)
    pq.origin = wp.zeros(cap, dtype=wp.vec3, device=dev)
    pq.direction = wp.zeros(cap, dtype=wp.vec3, device=dev)
    pq.cone = wp.zeros(cap, dtype=wp.vec2, device=dev)
    pq.item_range = wp.zeros(cap, dtype=wp.vec2i, device=dev)
    pq.count = wp.zeros(1, dtype=wp.int32, device=dev)
    pq.capacity = cap
    return pq

  def _alloc_area_iq(self, cap: int) -> wf_secondary.AreaItemQueue:
    dev = self.device
    iq = wf_secondary.AreaItemQueue()
    iq.c_fade = wp.zeros(cap, dtype=wp.vec3, device=dev)
    iq.v_weight = wp.zeros(cap, dtype=wp.float32, device=dev)
    iq.count = wp.zeros(1, dtype=wp.int32, device=dev)
    iq.capacity = cap
    return iq

  def ensure_area(self, pix_cap: int, item_cap: int, sh_cap: int) -> None:
    """Monotonically sizes persistent CUDA-graph-safe queues for `area_shadows`."""
    if pix_cap > self.area_pix_cap:
      self.area_pix_cap = pix_cap
      self.area_pq = self._alloc_area_pq(pix_cap)
      self.area_cb = _alloc_closest_batch(pix_cap, self.device, count=self.area_pq.count)
    if item_cap > self.area_item_cap:
      self.area_item_cap = item_cap
      self.area_iq = self._alloc_area_iq(item_cap)
    self.ensure(2 * item_cap, sh_cap)

  def _alloc_free(self, cap: int) -> wf_gi.FreeChunkState:
    dev = self.device
    st = wf_gi.FreeChunkState()
    st.origin = wp.zeros(cap, dtype=wp.vec3, device=dev)
    st.direction = wp.zeros(cap, dtype=wp.vec3, device=dev)
    st.length = wp.zeros(cap, dtype=wp.float32, device=dev)
    st.travelled = wp.zeros(cap, dtype=wp.float32, device=dev)
    st.result_t = wp.zeros(cap, dtype=wp.float32, device=dev)
    st.flags = wp.zeros(cap, dtype=wp.int32, device=dev)
    return st

  def _alloc_probe(self, cap: int) -> wf_gi.ProbeChunkState:
    dev = self.device
    st = wf_gi.ProbeChunkState()
    st.origin = wp.zeros(cap, dtype=wp.vec3, device=dev)
    st.direction = wp.zeros(cap, dtype=wp.vec3, device=dev)
    st.travelled = wp.zeros(cap, dtype=wp.float32, device=dev)
    st.throughput = wp.zeros(cap, dtype=wp.float32, device=dev)
    st.tint = wp.zeros(cap, dtype=wp.vec3, device=dev)
    st.dist = wp.zeros(cap, dtype=wp.float32, device=dev)
    st.sky = wp.zeros(cap, dtype=wp.float32, device=dev)
    st.weight = wp.zeros(cap, dtype=wp.vec3, device=dev)
    st.at = wp.zeros(cap, dtype=wp.float32, device=dev)
    st.normals = wp.zeros(cap, dtype=wp.vec2ui, device=dev)
    st.flags = wp.zeros(cap, dtype=wp.int32, device=dev)
    return st

  def _alloc_basis(self, cap: int) -> wf_gi.BasisChunkState:
    dev = self.device
    st = wf_gi.BasisChunkState()
    st.origin = wp.zeros(cap, dtype=wp.vec3, device=dev)
    st.travelled = wp.zeros(cap, dtype=wp.float32, device=dev)
    st.glass_tint = wp.zeros(cap, dtype=wp.vec3, device=dev)
    st.flags = wp.zeros(cap, dtype=wp.int32, device=dev)
    return st

  def _alloc_sq(self, ray_cap: int, sh_cap: int) -> ShadowBatch:
    dev = self.device
    sq = ShadowBatch()
    sq.ray0 = wp.zeros(sh_cap, dtype=wp.vec4, device=dev)
    sq.weight = wp.zeros(sh_cap, dtype=wp.vec3, device=dev)
    sq.meta = wp.zeros(sh_cap, dtype=wp.vec3i, device=dev)
    sq.count = wp.zeros(1, dtype=wp.int32, device=dev)
    sq.capacity = sh_cap
    sq.accum_hdr = wp.zeros(ray_cap, dtype=wp.vec3, device=dev)
    sq.accum_direct = wp.zeros(ray_cap, dtype=wp.vec3, device=dev)
    sq.accum_indirect = wp.zeros(1, dtype=wp.vec3, device=dev)
    sq.budget_vis = wp.zeros(1, dtype=wp.vec3, device=dev)
    sq.shadow_aov = wp.zeros(ray_cap, dtype=wp.float32, device=dev)
    sq.primary_scale = wp.zeros(1, dtype=wp.float32, device=dev)
    sq.soft_filter = 0
    sq.soft_pen_param = wp.zeros(1, dtype=wp.vec4, device=dev)
    sq.soft_pix_dst = wp.zeros(1, dtype=wp.int32, device=dev)
    sq.soft_accum = wp.zeros(1, dtype=wp.vec3, device=dev)
    sq.soft_unsh = wp.zeros(1, dtype=wp.vec3, device=dev)
    sq.soft_pen_acc = wp.zeros(1, dtype=wp.vec2, device=dev)
    sq.soft_state_bits = wp.zeros(1, dtype=wp.uint32, device=dev)
    sq.soft_geom = wp.zeros(1, dtype=wp.uint32, device=dev)
    sq.soft_pix_info = wp.zeros(1, dtype=wp.vec4, device=dev)
    return sq

  def ensure(
    self,
    ray_cap: int,
    sh_cap: int,
    *,
    need_rev: bool = False,
    need_probe: bool = False,
    need_basis: bool = False,
    need_keys: bool = False,
    accum_cap: int | None = None,
  ) -> None:
    hdr_cap = max(ray_cap, accum_cap or ray_cap)
    if ray_cap > self.ray_cap or hdr_cap > self.sq.accum_hdr.shape[0]:
      self.ray_cap = max(self.ray_cap, ray_cap)
      if self.cb_fwd.capacity < self.ray_cap:
        self.cb_fwd = _alloc_closest_batch(self.ray_cap, self.device)
      if self.free.origin.shape[0] < self.ray_cap:
        self.free = self._alloc_free(self.ray_cap)
      self.sq = self._alloc_sq(hdr_cap, max(self.sh_cap, sh_cap, hdr_cap))
      self.sh_cap = self.sq.capacity
      if need_probe and self.probe.origin.shape[0] < self.ray_cap:
        self.probe = self._alloc_probe(self.ray_cap)
    elif sh_cap > self.sh_cap:
      self.sh_cap = sh_cap
      self.sq = self._alloc_sq(max(self.sq.accum_hdr.shape[0], 1), sh_cap)
    if need_rev and self.cb_rev.capacity < ray_cap:
      self.cb_rev = _alloc_closest_batch(ray_cap, self.device)
    if need_probe and self.probe.origin.shape[0] < ray_cap:
      self.probe = self._alloc_probe(ray_cap)
    if need_basis and self.basis_st.origin.shape[0] < ray_cap:
      self.basis_st = self._alloc_basis(ray_cap)
    if need_keys and self.keys.shape[0] < ray_cap:
      self.keys = wp.zeros(ray_cap, dtype=wp.vec3i, device=self.device)


@wp.kernel(enable_backward=False)
def _set_count_kernel(count: wp.array1d[wp.int32], value: int):
  """Sets a 1-element queue counter on the device (CUDA-graph-safe)."""
  count[0] = value


@wp.kernel(enable_backward=False)
def _set_count_if_any_kernel(count: wp.array1d[wp.int32], value: int, any_active: wp.array1d[wp.int32]):
  """Sets `count[0] = value` only when `any_active` signals work (else 0); zero host syncs."""
  if any_active.shape[0] > 0 and any_active[0] == 0 and any_active[1] == 0:
    count[0] = 0
  else:
    count[0] = value


@wp.kernel(enable_backward=False)
def _set_relight_chunk_count_kernel(
  count: wp.array1d[wp.int32],
  cnt_r: int,
  first_s: int,
  base_samples: int,
  nray: int,
  any_active: wp.array1d[wp.int32],
  dirty_count: wp.array1d[wp.int32],
):
  """Sets `count[0]` to the active compacted rays in chunk `[first_s, first_s + cnt_r // nray)`."""
  if any_active.shape[0] > 0 and any_active[0] == 0 and any_active[1] == 0:
    count[0] = 0
    return
  if dirty_count.shape[0] > 0:
    active_samples = dirty_count[0] * base_samples - first_s
    if active_samples <= 0:
      count[0] = 0
      return
    count[0] = wp.min(cnt_r, active_samples * nray)
  else:
    count[0] = cnt_r


@final
class WavefrontPlacement:
  """GI placement rays (`survey`, `static`, `walls`, `ao`) executed via `ThinTracer`."""

  def __init__(
    self,
    wf: WavefrontRenderer,
    ctx: FrameContext,
    frame: Frame,
    colors: wp.array[wp.vec4, [int, int]],
  ) -> None:
    """Prepares wavefront GI placement tracing for `frame` with probe geometry `colors`."""
    self.wf = wf
    self.ctx = ctx
    self.frame = dataclasses.replace(frame, instance_color=colors)
    self.geo, mats, _lit, self.cams, _env, _out = build_wavefront_structs(ctx, self.frame, wf.scene)
    self.mats = _materials_from_layered(mats)
    self.chunk = _new_chunk(wf.device)
    self.chunk.spp = 1
    self.chunk.trace_flags = _wavefront_trace_flags(ctx, wf.scene, centred=False, bake=True)
    self._has_curves = wf.scene is not None and (wf.scene.has_world_curves or wf.scene.has_shared_curves)

  def _trace_cb(self, gs: _GiScratch, count: int) -> None:
    dev = self.wf.device
    wp.launch(_set_count_kernel, dim=1, inputs=[gs.cb_fwd.count, count], device=dev)
    self.wf.tracer.trace_closest_batch(
      self.ctx, self.frame, self.geo, self.cams, self.chunk, gs.cb_fwd, max_count=count
    )
    if self._has_curves:
      wp.launch(wf_gi.make_backface_emit(), dim=count, inputs=[self.geo, gs.cb_fwd, count], outputs=[gs.cb_rev], device=dev)
      wp.launch(_set_count_kernel, dim=1, inputs=[gs.cb_rev.count, count], device=dev)
      self.wf.tracer.trace_closest_batch(
        self.ctx, self.frame, self.geo, self.cams, self.chunk, gs.cb_rev, max_count=count
      )
      wp.launch(wf_gi.make_backface_merge(), dim=count, inputs=[gs.cb_rev, count], outputs=[gs.cb_fwd], device=dev)

  def _run_free(self, gs: _GiScratch, see_through: wp.array1d[wp.int32], count: int) -> None:
    dev = self.wf.device
    k_emit = wf_gi.make_free_emit()
    k_step = wf_gi.make_free_step()
    for _ in range(gi_kernels.SEE_THROUGH_LAYERS):
      wp.launch(k_emit, dim=count, inputs=[gs.free, count], outputs=[gs.cb_fwd], device=dev)
      self._trace_cb(gs, count)
      wp.launch(k_step, dim=count, inputs=[self.geo, self.mats, see_through, gs.cb_fwd, count], outputs=[gs.free], device=dev)

  def survey(self, launch: gi_kernels.SurveyLaunch, n: int) -> None:
    """`n` (ray, point) units of a survey via `ThinTracer`."""
    if n <= 0:
      return
    dev = self.wf.device
    gs = self.wf._gi_scratch()
    batch = min(n, 1 << 18)
    gs.ensure(batch, 1, need_rev=self._has_curves)
    k_emit = wf_gi.make_survey_emit()
    k_fin = wf_gi.make_survey_finish()
    for first in range(0, n, batch):
      cnt = min(batch, n - first)
      wp.launch(k_emit, dim=cnt, inputs=[launch, first, cnt], outputs=[gs.cb_fwd], device=dev)
      self._trace_cb(gs, cnt)
      wp.launch(k_fin, dim=cnt, inputs=[self.geo, self.mats, launch, first, cnt, gs.cb_fwd], device=dev)

  def static(self, launch: gi_kernels.StaticLaunch, n: int) -> None:
    """`n` (ray, probe) units of the static bake via `ThinTracer`."""
    if n <= 0:
      return
    dev = self.wf.device
    gs = self.wf._gi_scratch()
    batch = min(n, 1 << 18)
    gs.ensure(batch, 1, need_rev=self._has_curves)
    k_init = wf_gi.make_static_init()
    k_fin = wf_gi.make_static_finish()
    for first in range(0, n, batch):
      cnt = min(batch, n - first)
      wp.launch(k_init, dim=cnt, inputs=[launch, first, cnt], outputs=[gs.free], device=dev)
      self._run_free(gs, launch.see_through, cnt)
      wp.launch(k_fin, dim=cnt, inputs=[launch, first, cnt, gs.free], device=dev)

  def walls(self, launch: gi_kernels.WallsLaunch, n: int) -> None:
    """`n` texels of the ambient cube's walls via `ThinTracer`."""
    if n <= 0:
      return
    dev = self.wf.device
    gs = self.wf._gi_scratch()
    tex_batch = max(1, min(n, (1 << 18) // 14))
    gs.ensure(tex_batch * 14, 1, need_rev=self._has_curves)
    k_init = wf_gi.make_walls_init()
    k_fin = wf_gi.make_walls_finish()
    for first in range(0, n, tex_batch):
      ntex = min(tex_batch, n - first)
      nray = ntex * 14
      wp.launch(k_init, dim=nray, inputs=[launch, first, ntex], outputs=[gs.free], device=dev)
      self._run_free(gs, launch.see_through, nray)
      wp.launch(k_fin, dim=ntex, inputs=[launch, first, ntex, gs.free], device=dev)

  def ao(self, launch: gi_kernels.AoLaunch, n: int) -> None:
    """`n` listed texels of contact occlusion via `ThinTracer`."""
    if n <= 0:
      return
    dev = self.wf.device
    gs = self.wf._gi_scratch()
    arays = gi_kernels.AO_RAYS
    tex_batch = max(1, min(n, (1 << 18) // arays))
    gs.ensure(tex_batch * arays, 1, need_rev=self._has_curves)
    k_init = wf_gi.make_ao_init()
    k_fin = wf_gi.make_ao_finish()
    for first in range(0, n, tex_batch):
      ntex = min(tex_batch, n - first)
      nray = ntex * arays
      wp.launch(k_init, dim=nray, inputs=[launch, first, ntex], outputs=[gs.free], device=dev)
      self._run_free(gs, launch.see_through, nray)
      wp.launch(k_fin, dim=ntex, inputs=[launch, first, ntex, gs.free], device=dev)


def _has_static_transparency(ctx: FrameContext) -> bool:
  """Whether any static (non-dynamic) instance needs multi-layer pass-through in GI relight."""
  if not ctx.effective.transparency:
    return False
  dyn = np.asarray(ctx.layout.dynamic, bool).copy()
  for mask in ctx.layout.groups.values():
    dyn |= np.asarray(mask, bool)
  sc = ctx.scene
  tx = shadow_transmit(sc)
  static_tx = tx.size > 0 and bool(np.any(np.any(tx > 0.0, axis=-1) & (~dyn[: len(tx)])))
  sc_caps = sc.capabilities
  pw_alpha = "instance.color" in ctx.per_world_fields or "material.base_color" in ctx.per_world_fields
  return static_tx or sc_caps.transmissive or sc_caps.alpha_map or pw_alpha


@final
class WavefrontGiRays:
  """GI bake rays (`GiRays` protocol) executed through `ThinTracer` + scene-free `wf_gi` kernels."""

  def __init__(
    self,
    wf: WavefrontRenderer,
    ctx: FrameContext,
    frame: Frame,
    *,
    prepare_structures: Callable[[Frame, wp.array[wp.vec4, [int, int]]], None] | None = None,
  ) -> None:
    """Wraps `wf` to trace GI probe and placement rays over `frame` via `ThinTracer`."""
    self.wf = wf
    self.ctx = ctx
    self.frame = frame
    self._prepare_structures = prepare_structures
    self._last_prepared: tuple[int, int, int] | None = None
    graphs = ctx.scene.graph is not None
    # The node graphs' scratch lanes a launch spans at most (0: no graphs) and the leaf passes of a
    # hit (`dispatch.leaf_passes`).
    self._lanes = ctx.tables.graph_scratch.shape[2] if graphs else 0
    self._npass = leaf_passes(ctx) if graphs else 1
    # The bakes run in the transport (the module doc).
    self._transport = isinstance(wf.tracer, SoftwareThinTracer) and gi_transport(ctx)

  def _batch(self, n: int) -> int:
    """`n` rays a launch at once, capped at the node graphs' scratch lanes."""
    return min(n, self._lanes) if self._lanes else n

  @property
  def retraces_bounces(self) -> bool:
    """Whether a bake's later bounces trace their rays again: a ray can reach several live graph
    leaves, whose normals one `RayHits` row does not keep, or branch in the transport, where no
    one point along its first ray is its hit."""
    return self._npass > 1 or self._transport

  def _gi_chunk(self) -> WavefrontChunk:
    """A one-sample chunk of the GI's rays (the bake's visibility, `THIN_BAKE_MASK`)."""
    chunk = _new_chunk(self.wf.device)
    chunk.spp = 1
    chunk.trace_flags = _wavefront_trace_flags(self.ctx, self.wf.scene, centred=False, bake=True)
    return chunk

  def _trace_roots(
    self,
    src: Frame,
    structs: tuple[WavefrontGeo, LayeredMaterials, Lights, Cameras, EnvironmentArrays, OutputArrays],
    chunk: WavefrontChunk,
    goal: int,
    roots: transport.GiRoots,
    count: int,
  ) -> None:
    """Traces the `count` first rays the bake's roots kernel wrote (`roots.first`) once, keeping
    both sides of every surface, then the roots from those hits through the transport
    (`TransportRunner.trace_gi`, `goal`), which writes the bake's outputs."""
    geo, _mats, _lit, cams, _env, _out = structs
    wp.launch(_set_count_kernel, dim=1, inputs=[roots.first.count, count], device=self.wf.device)
    self.wf.tracer.trace_closest_batch(self.ctx, src, geo, cams, chunk, roots.first, max_count=count)
    self.wf.transport_runner().trace_gi(self.ctx, src, self.wf.tracer, chunk, structs, goal, roots, count)

  def prepare(self, n_rays: int) -> None:
    """Eagerly links thin OptiX GI raygen pipelines, allocates probe scratch and chunk dummies,
    and loads GI probe Warp modules outside a CUDA graph capture (when a disk-cached GI bake
    skips `probe()` on Frame 0 while periodic `gi.update_every > 0` or dynamic shared GI will run
    inside capture)."""
    if n_rays <= 0:
      return
    caps = self.wf._cached_caps(self.ctx)
    bvh = self.ctx.light_bvh
    light_cap = self.ctx.effective.light_cap
    if bvh is not None and self.ctx.scene.nlight > 128:
      probe_casters = min(caps.n_casters, bvh.ndir + wf_gi.GI_BVH_RIS_SAMPLES)
    else:
      probe_casters = min(caps.n_casters, light_cap) if light_cap > 0 else caps.n_casters
    sh_mult = max(1, probe_casters)
    batch = max(1, min(n_rays, (1 << 17) // max(1, sh_mult // 4)))
    if hasattr(self.wf.tracer, "pipeline"):
      pipe = self.wf.tracer.pipeline()
      if hasattr(pipe, "prepare"):
        pipe.prepare(THIN_CLOSEST_BATCH, batch)
        if self.ctx.effective.shadows and caps.n_casters > 0:
          pipe.prepare(THIN_SHADOW_BATCH, batch * sh_mult)
    _new_chunk(self.wf.device)
    if self._transport:
      # The transport's pool, its GI rows and the bakes' kernels, outside any capture.
      self.wf._gi_scratch().ensure(max(1, min(n_rays, 1 << 17)), 1, need_probe=True, need_keys=True)
      self.wf.transport_runner().prepare(self.ctx, self.frame)
      for k in (
        wf_gi.make_probe_roots(),
        wf_gi.make_relight_roots(),
        wf_gi.make_basis_roots(),
        wf_gi.make_probe_write_out(),
        wf_gi.make_relight_init(),
        wf_gi.make_relight_reduce(),
        *transport.make_advance_transport(),
        transport.gi_init,
        _set_count_kernel,
      ):
        wp.load_module(k.module, device=self.wf.device)
      return
    self.wf._gi_scratch().ensure(batch, batch * sh_mult, need_probe=True)
    for k in (
      wf_gi.make_probe_init(),
      wf_gi.make_probe_emit(),
      wf_gi.make_probe_shade_step(),
      wf_gi.make_probe_write_out(),
      _set_count_kernel,
      reset_counter_kernel,
    ):
      wp.load_module(k.module, device=self.wf.device)

  def _ensure_structures(self, source: Frame, colors: wp.array[wp.vec4, [int, int]]) -> None:
    """Prepares backend acceleration structures once per `(source, colors)` pair within this
    `WavefrontGiRays` lifetime (avoids redundant IAS rebuilds across relight/slot loops)."""
    if self._prepare_structures is None:
      return
    key = (id(source), id(colors), int(colors.ptr or 0))
    if self._last_prepared == key:
      return
    self._prepare_structures(source, colors)
    self._last_prepared = key

  def probe(  # noqa: PLR0915 (the bake's rays in the transport or through their layers)
    self,
    launch: gi_kernels.ProbeLaunch,
    n: int,
    *,
    source: Frame,
    colors: wp.array[wp.vec4, [int, int]],
    lit: Lights,
    env: EnvironmentArrays,
  ) -> None:
    """Traces and shades `n` probe rays in chunks via `ThinTracer` (zero per-scene compiles)."""
    if n <= 0:
      return
    self._ensure_structures(source, colors)
    src = dataclasses.replace(source, instance_color=colors)
    geo, mats, _lit0, cams, _env0, out = build_wavefront_structs(self.ctx, src, self.wf.scene)
    # GI diffuse probe bounces average 256+ rays across 2-cascade neighbors: 1 shadow ray per light
    # is unbiased and avoids Nx shadow-ray blowup in QUALITY (`shadows.samples=4`).
    geo = _copy_struct(geo)
    geo.rt = _copy_struct(geo.rt)
    geo.rt.shadow_samples = 1
    # Apply the probe bake's own `lit` and `env` with full runtime wavefront word bits.
    word = _wavefront_word(self.ctx, self.wf.scene)
    lit_use = _copy_struct(lit)
    toggles.store(lit_use, word & ~toggles.GEO_ALL)
    env_use = _copy_struct(env)
    env_use.params = _copy_struct(env.params)
    toggles.store(env_use, word & ~toggles.GEO_ALL)
    env_use.params.rt = geo.rt
    if self._transport:
      # Each ray a root of the transport from its first hit: its light, wall and sky into the
      # chunk's scratch, written out as the layers' are.
      dev = self.wf.device
      chunk = self._gi_chunk()
      batch = max(1, min(n, 1 << 17))
      gs = self.wf._gi_scratch()
      gs.ensure(batch, 1, need_probe=True, need_keys=True)
      k_roots = wf_gi.make_probe_roots()
      k_out = wf_gi.make_probe_write_out()
      structs = (geo, mats, lit_use, cams, env_use, out)
      runner = self.wf.transport_runner()
      for first in range(0, n, batch):
        cnt = min(batch, n - first)
        wp.launch(k_roots, dim=cnt, inputs=[env_use, launch, first, cnt], outputs=[gs.cb_fwd, gs.keys], device=dev)
        roots = runner.gi_roots(gs.cb_fwd, gs.keys, launch.spread, env_use.gi.cube)
        roots.record = 1
        roots.total, roots.fixed = gs.sq.accum_hdr, gs.sq.accum_direct
        st = gs.probe
        roots.dist, roots.sky, roots.weight, roots.at, roots.normals = st.dist, st.sky, st.weight, st.at, st.normals
        self._trace_roots(src, structs, chunk, transport.GOAL_PROBE, roots, cnt)
        wp.launch(k_out, dim=cnt, inputs=[env_use, launch, gs.probe, gs.sq, first, cnt], device=dev)
      return

    eff = self.ctx.effective
    caps = self.wf._cached_caps(self.ctx)
    bvh = self.ctx.light_bvh
    if bvh is not None and self.ctx.scene.nlight > 128:
      probe_casters = min(caps.n_casters, bvh.ndir + wf_gi.GI_BVH_RIS_SAMPLES)
    else:
      probe_casters = min(caps.n_casters, geo.rt.light_cap) if geo.rt.light_cap > 0 else caps.n_casters
    sh_mult = max(1, probe_casters)
    batch = self._batch(max(1, min(n, (1 << 17) // max(1, sh_mult // 4))))
    gs = self.wf._gi_scratch()
    gs.ensure(batch, batch * sh_mult, need_probe=True)

    chunk = _new_chunk(self.wf.device)
    chunk.spp = 1
    chunk.trace_flags = _wavefront_trace_flags(self.ctx, self.wf.scene, centred=False, bake=True)
    nlayer = (3 * self.ctx.params.max_layers) if eff.transparency else 1
    dev = self.wf.device

    k_init = wf_gi.make_probe_init()
    k_emit = wf_gi.make_probe_emit()
    k_shade = wf_gi.make_probe_shade_step()
    k_out = wf_gi.make_probe_write_out()

    for first in range(0, n, batch):
      cnt = min(batch, n - first)
      wp.launch(k_init, dim=cnt, inputs=[env_use, launch, first, cnt], outputs=[gs.probe, gs.sq], device=dev)
      for _step in range(nlayer):
        wp.launch(k_emit, dim=cnt, inputs=[launch, gs.probe, first, cnt], outputs=[gs.cb_fwd], device=dev)
        wp.launch(_set_count_kernel, dim=1, inputs=[gs.cb_fwd.count, cnt], device=dev)
        self.wf.tracer.trace_closest_batch(self.ctx, src, geo, cams, chunk, gs.cb_fwd, max_count=cnt)
        for leaf_pass in reversed(range(self._npass)):
          wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[gs.sq.count], device=dev)
          wp.launch(
            k_shade,
            dim=cnt,
            inputs=[geo, mats, lit_use, cams, env_use, launch, gs.cb_fwd, out, first, cnt, leaf_pass],
            outputs=[gs.probe, gs.sq],
            device=dev,
          )
          if eff.shadows and caps.n_casters > 0:
            self.wf.trace_shadows(self.ctx, src, (geo, mats, lit_use, cams, out), chunk, gs.sq, max_count=cnt * sh_mult)
      wp.launch(k_out, dim=cnt, inputs=[env_use, launch, gs.probe, gs.sq, first, cnt], device=dev)

  def _basis_roots(  # noqa: PLR0913 (the launch, its structs and what the bounce reads)
    self,
    src: Frame,
    structs: tuple[WavefrontGeo, LayeredMaterials, Lights, Cameras, EnvironmentArrays, OutputArrays],
    q: gi_basis.BasisTraceLaunch,
    goal: int,
    cube: Cube,
    vol_scale: float,
    indirect: wp.array3d[wp.vec3] | None = None,
  ) -> None:
    """The basis launch `q`'s rays as roots of the transport (`goal`): its first trace (each
    group's light to `q.basis_fixed`, wall and sky; no ray hit kept) or a later bounce (each
    group's bounce over basis cube `cube`, the aggregated groups' in `vol_scale`, to `indirect`)."""
    total = q.nray * q.nprobe
    dev = self.wf.device
    env_use = structs[4]
    chunk = self._gi_chunk()
    batch = max(1, min(total, 1 << 16))
    gs = self.wf._gi_scratch()
    gs.ensure(batch, 1, need_keys=True)
    k_roots = wf_gi.make_basis_roots()
    runner = self.wf.transport_runner()
    for first in range(0, total, batch):
      cnt = min(batch, total - first)
      wp.launch(k_roots, dim=cnt, inputs=[env_use, q, first, cnt], outputs=[gs.cb_fwd, gs.keys], device=dev)
      roots = runner.gi_roots(gs.cb_fwd, gs.keys, q.spread, cube)
      roots.groups, roots.sky_group = q.nbasis, q.sky_group
      roots.group_of, roots.group_is_unit = q.group_of, q.group_is_unit
      roots.vol_scale, roots.nprobe, roots.first_probe, roots.first_unit = float(vol_scale), q.nprobe, q.first, first
      if goal == transport.GOAL_BASIS:
        roots.record = 1
        roots.basis, roots.basis_dist, roots.basis_sky, roots.hits = q.basis_fixed, q.ray_dist, q.ray_sky, q.hits
      else:
        assert indirect is not None
        roots.basis = indirect
      self._trace_roots(src, structs, chunk, goal, roots, cnt)

  def placement(self, colors: wp.array[wp.vec4, [int, int]]) -> WavefrontPlacement:
    """Returns `WavefrontPlacement` tracing over geometry with `colors`."""
    self._ensure_structures(self.frame, colors)
    return WavefrontPlacement(self.wf, self.ctx, self.frame, colors)

  @property
  def has_relight(self) -> bool:
    """Wavefront traces per-world GI relight rays through `ThinTracer` + scene-free `wf_gi`."""
    return True

  @property
  def has_basis(self) -> bool:
    """Wavefront traces Linear Light-Group Basis GI rays through `ThinTracer` + `wf_gi`."""
    return True

  def basis_tracer(
    self,
    *,
    source: Frame,
    colors: wp.array[wp.vec4, [int, int]],
  ):
    """Returns a `BasisTracer` executing `BasisTraceLaunch` via `self.wf.tracer` + `wf_gi`."""

    def trace(q: gi_basis.BasisTraceLaunch, inputs: ProbeInputs, lit: Lights) -> None:
      total = q.nray * q.nprobe
      if total <= 0:
        return
      self._ensure_structures(source, colors)
      src = dataclasses.replace(source, instance_color=colors)
      geo, mats, _lit0, cams, _env0, out = build_wavefront_structs(self.ctx, src, self.wf.scene)
      geo = _copy_struct(geo)
      geo.rt = _copy_struct(geo.rt)
      geo.rt.shadow_samples = 1
      word = _wavefront_word(self.ctx, self.wf.scene)
      lit_use = _copy_struct(lit)
      toggles.store(lit_use, word & ~toggles.GEO_ALL)
      env_use = _copy_struct(inputs.env)
      env_use.params = _copy_struct(inputs.env.params)
      toggles.store(env_use, word & ~toggles.GEO_ALL)
      env_use.params.rt = geo.rt

      if self._transport:
        # Each ray a root of the transport from its first hit, each group's light, its wall and sky
        # written whole to the bake's outputs.
        self._basis_roots(src, (geo, mats, lit_use, cams, env_use, out), q, transport.GOAL_BASIS, env_use.gi.cube, 1.0)
        return
      eff = self.ctx.effective
      caps = self.wf._cached_caps(self.ctx)
      sh_mult = max(1, caps.n_casters)
      batch = self._batch(max(1, min(total, (1 << 16) // max(1, max(sh_mult, q.nbasis) // 4))))
      gs = self.wf._gi_scratch()
      gs.ensure(batch, batch * sh_mult, need_basis=True, accum_cap=batch * q.nbasis)

      chunk = _new_chunk(self.wf.device)
      chunk.spp = 1
      chunk.trace_flags = _wavefront_trace_flags(self.ctx, self.wf.scene, centred=False, bake=True)
      dev = self.wf.device
      n_glass = 4 if eff.transparency else 1

      k_init = wf_gi.make_basis_init()
      k_emit = wf_gi.make_basis_emit()
      k_shade = wf_gi.make_basis_shade_step()
      k_scatter = wf_gi.make_basis_scatter()

      shadowed = eff.shadows and caps.n_casters > 0
      # One leaf: every step's shadows in one batch, traced after the last; several: each leaf
      # pass's own batch, traced and added at its step.
      per_pass = self._npass > 1

      def shadows(first: int, cnt: int) -> None:
        if shadowed:
          self.wf.trace_shadows(self.ctx, src, (geo, mats, lit_use, cams, out), chunk, gs.sq, max_count=cnt * sh_mult)
          wp.launch(k_scatter, dim=cnt, inputs=[q, gs.sq, first, cnt], device=dev)

      for first in range(0, total, batch):
        cnt = min(batch, total - first)
        wp.launch(k_init, dim=cnt, inputs=[env_use, q, first, cnt], outputs=[gs.basis_st, gs.sq], device=dev)
        wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[gs.sq.count], device=dev)
        for step in range(n_glass):
          wp.launch(k_emit, dim=cnt, inputs=[q, gs.basis_st, first, cnt], outputs=[gs.cb_fwd], device=dev)
          wp.launch(_set_count_kernel, dim=1, inputs=[gs.cb_fwd.count, cnt], device=dev)
          self.wf.tracer.trace_closest_batch(self.ctx, src, geo, cams, chunk, gs.cb_fwd, max_count=cnt)
          for leaf_pass in reversed(range(self._npass)):
            if per_pass:
              wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[gs.sq.count], device=dev)
            wp.launch(
              k_shade,
              dim=cnt,
              inputs=[geo, mats, lit_use, cams, env_use, q, gs.cb_fwd, out, first, cnt, int(step + 1 == n_glass), leaf_pass],
              outputs=[gs.basis_st, gs.sq],
              device=dev,
            )
            if per_pass:
              shadows(first, cnt)
        if not per_pass:
          shadows(first, cnt)

    return trace

  def basis_bouncer(
    self,
    *,
    source: Frame,
    colors: wp.array[wp.vec4, [int, int]],
  ):
    """Returns `bounce(q, inputs, cube, vol_scale, indirect)`: one later bounce of the basis bake
    traced again (`retraces_bounces`), every hit's live graph leaves' bounce times each group's
    basis cube `cube` added to `indirect` (`wf_gi.make_basis_bounce_step`)."""

    def bounce(
      q: gi_basis.BasisTraceLaunch, inputs: ProbeInputs, cube: Cube, vol_scale: float, indirect: wp.array3d[wp.vec3]
    ) -> None:
      total = q.nray * q.nprobe
      if total <= 0:
        return
      self._ensure_structures(source, colors)
      src = dataclasses.replace(source, instance_color=colors)
      geo, mats, _lit0, cams, _env0, out = build_wavefront_structs(self.ctx, src, self.wf.scene)
      env_use = _copy_struct(inputs.env)
      env_use.params = _copy_struct(inputs.env.params)
      toggles.store(env_use, _wavefront_word(self.ctx, self.wf.scene) & ~toggles.GEO_ALL)
      env_use.params.rt = geo.rt
      if self._transport:
        # Each ray a root of the transport again, each group's bounce over `cube` to `indirect`.
        roots_of = (geo, mats, _lit0, cams, env_use, out)
        self._basis_roots(src, roots_of, q, transport.GOAL_BOUNCE, cube, vol_scale, indirect)
        return
      batch = self._batch(max(1, min(total, 1 << 16)))
      gs = self.wf._gi_scratch()
      gs.ensure(batch, 1, need_basis=True)
      chunk = _new_chunk(self.wf.device)
      chunk.spp = 1
      chunk.trace_flags = _wavefront_trace_flags(self.ctx, self.wf.scene, centred=False, bake=True)
      dev = self.wf.device
      n_glass = 4 if self.ctx.effective.transparency else 1
      k_init = wf_gi.make_basis_state_init()
      k_emit = wf_gi.make_basis_emit()
      k_bounce = wf_gi.make_basis_bounce_step()
      for first in range(0, total, batch):
        cnt = min(batch, total - first)
        wp.launch(k_init, dim=cnt, inputs=[env_use, q, first, cnt], outputs=[gs.basis_st], device=dev)
        for step in range(n_glass):
          wp.launch(k_emit, dim=cnt, inputs=[q, gs.basis_st, first, cnt], outputs=[gs.cb_fwd], device=dev)
          wp.launch(_set_count_kernel, dim=1, inputs=[gs.cb_fwd.count, cnt], device=dev)
          self.wf.tracer.trace_closest_batch(self.ctx, src, geo, cams, chunk, gs.cb_fwd, max_count=cnt)
          wp.launch(
            k_bounce,
            dim=cnt,
            inputs=[geo, mats, cams, env_use, q, cube, vol_scale, gs.cb_fwd, out, first, cnt, int(step + 1 == n_glass)],
            outputs=[gs.basis_st, indirect],
            device=dev,
          )

    return bounce

  def relight_tracer(  # noqa: C901, PLR0915 (shared-base opaque + moving-light + translucent relight dispatch)
    self,
    *,
    source: Frame,
    colors: wp.array[wp.vec4, [int, int]],
  ) -> RelightTracer:
    """Returns a `RelightTracer` executing `RelightLaunch` via `self.wf.tracer` + `wf_gi`."""

    def trace(launch: gi_kernels.RelightLaunch, inputs: ProbeInputs, lit: Lights, rows: int) -> None:  # noqa: C901, PLR0915
      total_samples = rows * launch.ncell * launch.nsample
      nray = int(launch.dirs.shape[0])
      if total_samples <= 0 or nray <= 0:
        return
      self._ensure_structures(source, colors)
      if colors is source.instance_color:
        src = source
        geo, mats, _lit0, cams, _env0, out = self.wf._get_structs(self.ctx, source)
      else:
        src = dataclasses.replace(source, instance_color=colors)
        geo, mats, _lit0, cams, _env0, out = build_wavefront_structs(self.ctx, src, self.wf.scene)
      geo = _copy_struct(geo)
      geo.rt = _copy_struct(geo.rt)
      geo.rt.shadow_samples = 1
      # Honor `_bake_slots` zero-emission `dark_mats` and `inputs.env` (`slot_fields` / `dark_env`).
      if inputs.mats.material_emission is not mats.material_emission:
        mats = _copy_struct(mats)
        mats.material_emission = inputs.mats.material_emission
      word = _wavefront_word(self.ctx, self.wf.scene)
      lit_use = _copy_struct(lit)
      toggles.store(lit_use, word & ~toggles.GEO_ALL)
      env_use = _copy_struct(inputs.env)
      env_use.params = _copy_struct(inputs.env.params)
      toggles.store(env_use, word & ~toggles.GEO_ALL)
      env_use.params.rt = geo.rt

      eff = self.ctx.effective
      caps = self.wf._cached_caps(self.ctx)
      bvh = self.ctx.light_bvh
      if bvh is not None and self.ctx.scene.nlight > 128:
        sh_mult = max(1, min(caps.n_casters, bvh.ndir + wf_gi.GI_BVH_RIS_SAMPLES))
      else:
        sh_mult = max(1, caps.n_casters)
      # Coarse relight probe rays only need at most 2 layers (glass pass-through + opaque hit),
      # and only when at least one *static* (non-dynamic) instance is translucent/transmissive:
      # dynamic instances are masked to alpha=0 for GI rays and skipped in a single closest-hit ray.
      nlayer = min(2, max(1, self.ctx.params.max_layers)) if _has_static_transparency(self.ctx) else 1
      dev = self.wf.device
      chunk = _new_chunk(self.wf.device)
      chunk.spp = 1
      chunk.trace_flags = _wavefront_trace_flags(self.ctx, self.wf.scene, centred=False, bake=True)

      if self._transport:
        # Each ray a root of the transport from its first hit (no shared hits across worlds), its
        # light into the chunk's scratch; a sample's six sums once all its rays are in.
        batch_samples = max(1, min(total_samples, max(nray, 1 << 19) // nray))
        gs = self.wf._gi_scratch()
        gs.ensure(batch_samples * nray, 1, need_probe=True, need_keys=True)
        k_init = wf_gi.make_relight_init()
        k_roots = wf_gi.make_relight_roots()
        k_red = wf_gi.make_relight_reduce()
        structs = (geo, mats, lit_use, cams, env_use, out)
        runner = self.wf.transport_runner()
        for first_s in range(0, total_samples, batch_samples):
          cnt_s = min(batch_samples, total_samples - first_s)
          cnt_r = cnt_s * nray
          wp.launch(k_init, dim=cnt_r, inputs=[env_use, launch, first_s, cnt_s], outputs=[gs.probe, gs.sq], device=dev)
          wp.launch(k_roots, dim=cnt_r, inputs=[env_use, launch, first_s, cnt_s], outputs=[gs.cb_fwd, gs.keys], device=dev)
          roots = runner.gi_roots(gs.cb_fwd, gs.keys, launch.spread, env_use.gi.cube)
          roots.total = gs.sq.accum_hdr
          roots.glow = int(inputs.glow)
          self._trace_roots(src, structs, chunk, transport.GOAL_RELIGHT, roots, cnt_r)
          wp.launch(k_red, dim=cnt_s, inputs=[env_use, launch, gs.sq, first_s, cnt_s], device=dev)
        return

      base_samples = launch.ncell * launch.nsample
      base_rays = base_samples * nray
      gs = self.wf._gi_scratch()

      # Opaque fast path: ALL `rows` worlds trace the exact same `base_rays <= 32,768` static
      # world-0 closest-hit rays! Trace them ONCE instead of `rows` times.
      if nlayer == 1:
        # Undeclared simulator tracking lights (e.g. MuJoCo `mode="track"`) are skipped in GI
        # motion digests so their authored Frame-0 geometry is shared across worlds unless the
        # caller explicitly randomized `light.pos` / `light.dir` via `PerWorld`.
        shared_light_pos = src.light_pos.shape[0] <= 1 or "light.pos" not in self.ctx.per_world_fields
        shared_light_dir = src.light_dir.shape[0] <= 1 or "light.dir" not in self.ctx.per_world_fields
        # The worlds' shadow rays are one set while the hits' surfaces are: one live graph leaf
        # each, which does not read the worlds' cameras.
        shared_surfaces = self._npass == 1 and not self.ctx.scene._graph_camera_rows  # noqa: SLF001 (upload metadata)
        shared_light_geom = (
          shared_light_pos
          and shared_light_dir
          and shared_surfaces
          and src.light_size.shape[0] <= 1
          and src.light_type.shape[0] <= 1
          and src.light_shape.shape[0] <= 1
          and src.instance_material.shape[0] <= 1
          and not eff.translucent_shadows
          and base_rays * max(1, lit_use.nlight) <= 524_288
        )
        if shared_light_geom:
          vis_slots = base_rays * max(1, lit_use.nlight)
          batch_rays = max(nray, self._batch(min(total_samples * nray, 1 << 20)))
          batch_samples = max(1, min(total_samples, batch_rays // nray))
          accum_cap = max(vis_slots, batch_samples * nray)
          gs.ensure(base_rays, base_rays * sh_mult, need_probe=False, accum_cap=accum_cap)
          k_bemit = wf_gi.make_relight_base_emit()
          wp.launch(k_bemit, dim=base_rays, inputs=[env_use, launch], outputs=[gs.cb_fwd], device=dev)
          wp.launch(_set_count_if_any_kernel, dim=1, inputs=[gs.cb_fwd.count, base_rays, launch.any_active], device=dev)
          self.wf.tracer.trace_closest_batch(self.ctx, src, geo, cams, chunk, gs.cb_fwd, max_count=base_rays)
          if eff.shadows and caps.n_casters > 0 and lit_use.nlight > 0:
            wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[gs.sq.count], device=dev)
            k_bsh = wf_gi.make_relight_base_shadows()
            block = self._batch(base_rays)
            for first_b in range(0, base_rays, block):
              wp.launch(
                k_bsh,
                dim=min(block, base_rays - first_b),
                inputs=[geo, mats, lit_use, cams, env_use, launch, gs.cb_fwd, out, first_b],
                outputs=[gs.sq],
                device=dev,
              )
            self.wf.trace_shadows(self.ctx, src, (geo, mats, lit_use, cams, out), chunk, gs.sq, max_count=base_rays * sh_mult)
          k_sh_ray = wf_gi.make_relight_shade_shared_ray()
          k_red = wf_gi.make_relight_reduce()
          for first_s in range(0, total_samples, batch_samples):
            cnt_s = min(batch_samples, total_samples - first_s)
            cnt_r = cnt_s * nray
            wp.launch(
              k_sh_ray,
              dim=cnt_r,
              inputs=[geo, mats, lit_use, cams, env_use, launch, gs.cb_fwd, out, first_s, cnt_s],
              outputs=[gs.sq],
              device=dev,
            )
            wp.launch(k_red, dim=cnt_s, inputs=[env_use, launch, gs.sq, first_s, cnt_s], device=dev)
          return

        # Moving/per-world light geometry on opaque scene: share the `base_rays <= 32,768`
        # closest-hit rays ONCE and stream only per-world shadows in large chunks.
        batch_rays = max(nray, self._batch(min(total_samples * nray, (1 << 20) // max(1, sh_mult // 4))))
        batch_samples = max(1, min(total_samples, batch_rays // nray))
        max_rays = max(base_rays, batch_samples * nray)
        gs.ensure(max_rays, batch_samples * nray * sh_mult, need_probe=False)
        k_bemit = wf_gi.make_relight_base_emit()
        wp.launch(k_bemit, dim=base_rays, inputs=[env_use, launch], outputs=[gs.cb_fwd], device=dev)
        wp.launch(_set_count_if_any_kernel, dim=1, inputs=[gs.cb_fwd.count, base_rays, launch.any_active], device=dev)
        self.wf.tracer.trace_closest_batch(self.ctx, src, geo, cams, chunk, gs.cb_fwd, max_count=base_rays)
        k_shade_base = wf_gi.make_relight_shade_from_base()
        k_red = wf_gi.make_relight_reduce()
        for first_s in range(0, total_samples, batch_samples):
          cnt_s = min(batch_samples, total_samples - first_s)
          cnt_r = cnt_s * nray
          # Pass 0 starts each ray's sum, the later leaf passes add to it.
          for leaf_pass in range(self._npass):
            wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[gs.sq.count], device=dev)
            wp.launch(
              k_shade_base,
              dim=cnt_r,
              inputs=[geo, mats, lit_use, cams, env_use, launch, gs.cb_fwd, out, first_s, cnt_s, leaf_pass],
              outputs=[gs.sq],
              device=dev,
            )
            if eff.shadows and caps.n_casters > 0:
              self.wf.trace_shadows(self.ctx, src, (geo, mats, lit_use, cams, out), chunk, gs.sq, max_count=cnt_r * sh_mult)
          wp.launch(k_red, dim=cnt_s, inputs=[env_use, launch, gs.sq, first_s, cnt_s], device=dev)
        return

      batch_rays = max(nray, self._batch(min(total_samples * nray, (1 << 19) // max(1, sh_mult // 4))))
      batch_samples = max(1, min(total_samples, batch_rays // nray))
      max_rays = batch_samples * nray
      gs.ensure(max_rays, max_rays * sh_mult, need_probe=True)

      k_init = wf_gi.make_relight_init()
      k_emit = wf_gi.make_relight_emit()
      k_shade = wf_gi.make_relight_shade_step()
      k_red = wf_gi.make_relight_reduce()

      for first_s in range(0, total_samples, batch_samples):
        cnt_s = min(batch_samples, total_samples - first_s)
        cnt_r = cnt_s * nray
        wp.launch(k_init, dim=cnt_r, inputs=[env_use, launch, first_s, cnt_s], outputs=[gs.probe, gs.sq], device=dev)
        for _step in range(nlayer):
          wp.launch(k_emit, dim=cnt_r, inputs=[launch, gs.probe, cnt_r], outputs=[gs.cb_fwd], device=dev)
          wp.launch(
            _set_relight_chunk_count_kernel,
            dim=1,
            inputs=[gs.cb_fwd.count, cnt_r, first_s, base_samples, nray, launch.any_active, launch.dirty_count],
            device=dev,
          )
          self.wf.tracer.trace_closest_batch(self.ctx, src, geo, cams, chunk, gs.cb_fwd, max_count=cnt_r)
          for leaf_pass in reversed(range(self._npass)):
            wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[gs.sq.count], device=dev)
            wp.launch(
              k_shade,
              dim=cnt_r,
              inputs=[geo, mats, lit_use, cams, env_use, launch, gs.cb_fwd, out, first_s, cnt_s, leaf_pass],
              outputs=[gs.probe, gs.sq],
              device=dev,
            )
            if eff.shadows and caps.n_casters > 0:
              self.wf.trace_shadows(self.ctx, src, (geo, mats, lit_use, cams, out), chunk, gs.sq, max_count=cnt_r * sh_mult)
        wp.launch(k_red, dim=cnt_s, inputs=[env_use, launch, gs.sq, first_s, cnt_s], device=dev)

    return trace
