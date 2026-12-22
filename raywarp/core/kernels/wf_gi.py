"""Wavefront GI bake & light-grid visibility kernels (`module="unique"`, scene-free).

Routes all GI placement (`survey`, `static`, `walls`, `ao`), GI probe shading (`probe`), and
light-grid visibility (`grid`) ray queries through the single fixed `OptixThinTracer` (or
`SoftwareThinTracer` for CPU parity), eliminating per-scene `trace_probe_rays` / `walls_kernel` /
`visibility_kernel` recompilations.
"""

from __future__ import annotations

import functools

import warp as wp

from raywarp._base.types import MAXVAL as MJ_MAXVAL
from raywarp.core.kernels import layer
from raywarp.core.kernels import probe as probe_lib
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.rays import UNBOUNDED_SHADOW_DIST, Hit, offset_floor, ray_offset
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
from raywarp.core.kernels.abi.tables import emission_radiance, exposure_at, table_row
from raywarp.core.kernels.generic import concrete, device_generic
from raywarp.core.kernels.reflections import panel_light
from raywarp.core.kernels.surface import env_radiance
from raywarp.core.kernels.wf_common import (
  CL_FLAG_UNCULLED,
  SH_FLAG_DIRECT,
  SH_FLAG_SHADOW_AOV,
  WAVEFRONT_GI_FEATURES,
  WF_MODULE_OPTIONS,
  BoundedShadowBatch,
  ClosestBatch,
  ShadowBatch,
  WavefrontGeo,
  _emit_light_shadows,
  _pack_wf,
  _push_closest_ray,
  _push_shadow_ray,
  _thin_shadow_origin_normal,
  decode_vis_hit,
  load_vis_raw,
  make_gi_light_evaluators,
  make_shadow_emitters,
  store_vec4ui,
  vis_gi,
  vis_t,
  wf_kernel_options,
)
from raywarp.core.post.grading import color as grading_color
from raywarp.core.shade import gi as gi_lib
from raywarp.core.shade.gi import basis as gi_basis
from raywarp.core.shade.gi import cube as cube_lib
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.gi.cube import FACES, INSIDE_BIT, WALL_STEPS, Cube
from raywarp.core.shade.gi.groups import group_used
from raywarp.core.shade.gi.probes import MISS_DISTANCE, fibonacci_direction, probe_cell, probe_corner, probe_position
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.shade.lights import flood as light_flood
from raywarp.core.shade.lights import ltc, punctual, sources
from raywarp.core.shade.lights import pack as light_pack
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import graph, material
from raywarp.core.shade.materials.material import LayeredMaterials, Materials
from raywarp.core.shade.materials.octahedral import pack_unit

wp.set_module_options(dict(WF_MODULE_OPTIONS))

# Unbiased shadowed LightBVH RIS samples & candidates per GI probe ray (`nlight > 128`):
# eliminates X-ray wall bleed in multi-room offices while staying O(log N) for 10k lights.
GI_BVH_RIS_SAMPLES: int = 4
GI_BVH_RIS_CANDIDATES: int = 8


@wp.struct
class ProbeChunkState:
  """Per-ray state across translucent layers for one chunk of `ProbeLaunch` / local-probe rays."""

  origin: wp.array1d[wp.vec3]
  direction: wp.array1d[wp.vec3]
  travelled: wp.array1d[wp.float32]
  throughput: wp.array1d[wp.float32]
  tint: wp.array1d[wp.vec3]
  dist: wp.array1d[wp.float32]
  sky: wp.array1d[wp.float32]
  weight: wp.array1d[wp.vec3]
  at: wp.array1d[wp.float32]
  normals: wp.array1d[wp.vec2ui]
  flags: wp.array1d[wp.int32]  # bit 0: active, bit 1: found, bit 2: placed


@wp.struct
class FreeChunkState:
  """Per-ray state across `SEE_THROUGH_LAYERS` for `static`, `walls`, and `ao` ray batches."""

  origin: wp.array1d[wp.vec3]
  direction: wp.array1d[wp.vec3]
  length: wp.array1d[wp.float32]
  travelled: wp.array1d[wp.float32]
  result_t: wp.array1d[wp.float32]
  flags: wp.array1d[wp.int32]  # bit 0: active, bit 1: backface, bit 2: hit


# ---------------------------------------------------------------------------
# Back-face reverse-ray pass for OptiX curve primitives (`with_back_faces`)
# ---------------------------------------------------------------------------


@functools.cache
def make_backface_emit() -> wp.Kernel:
  """Emits reverse rays from forward hits back toward origins (OptiX curve back-face recovery)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo)
  def backface_emit(
    # Model:
    geo: WavefrontGeo,
    # In:
    cb_fwd: ClosestBatch,
    n: int,
    # Out:
    cb_rev: ClosestBatch,
  ):
    """For each active forward ray `i`, emits the reverse ray needed by `with_back_faces`."""
    i = wp.tid()
    if i >= n:
      return
    r0 = cb_fwd.ray0[i]
    max_dist = r0[3]
    if max_dist <= 0.0:
      cb_rev.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      return
    origin = wp.vec3(r0[0], r0[1], r0[2])
    direction = cb_fwd.direction[i]
    v_fwd = load_vis_raw(cb_fwd.vis, i)
    gi = vis_gi(v_fwd)
    end = wp.min(max_dist, wp.static(gi_kernels.BACK_REACH)) if gi == -1 else vis_t(v_fwd)
    start = origin + direction * end
    end -= ray_offset(start, offset_floor(geo, gi))
    if end <= 0.0:
      cb_rev.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      return
    _push_closest_ray(cb_rev, i, origin + direction * end, -direction, end, cb_fwd.meta[i][0], -1)

  return backface_emit


@functools.cache
def make_backface_merge() -> wp.Kernel:
  """Merges reverse-ray hits into `cb_fwd.vis` matching `gi.kernels.with_back_faces`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def backface_merge(
    # In:
    cb_rev: ClosestBatch,
    n: int,
    # Out:
    cb_fwd: ClosestBatch,
  ):
    """Replaces `cb_fwd.vis[i]` when the reverse ray finds a nearer exit face."""
    i = wp.tid()
    if i >= n:
      return
    end = cb_rev.ray0[i][3]
    if end <= 0.0:
      return
    v_rev = load_vis_raw(cb_rev.vis, i)
    r_gi = vis_gi(v_rev)
    if r_gi == -1:
      return
    r_t = vis_t(v_rev)
    if r_t >= end:
      return
    store_vec4ui(cb_fwd.vis.data, i, wp.vec4ui(v_rev[0], wp.cast(end - r_t, wp.uint32), v_rev[2], v_rev[3]))

  return backface_merge


# ---------------------------------------------------------------------------
# Light-grid visibility (`grid_tracer`)
# ---------------------------------------------------------------------------


@functools.cache
def make_grid_emit() -> wp.Kernel:
  """Emits light-grid visibility occlusion rays for a chunk of `flood.Pass` pairs into `sq`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def grid_emit(
    # Model:
    lit: Lights,
    # In:
    g: light_flood.Pass,
    first: int,
    count: int,
    # Out:
    sq: ShadowBatch,
  ):
    """Emits 1 (punctual/directional) or up to 5 (area) occlusion rays for pair `first + tid`."""
    local = wp.tid()
    if local >= count:
      return
    sq.shadow_aov[local] = 0.0
    i = first + local
    pair = g.pairs[i]
    samples = wp.where(pair >= wp.static(light_flood.MARKED), 1, 5)
    pair = pair & wp.static(light_flood.MARKED - 1)
    q = pair // g.nchunk
    li = g.light0 + pair - q * g.nchunk
    light = punctual.fetch(lit, 0, li)
    if not light.active:
      return
    ijk = light_flood.lattice_ijk(g.dims, q)
    p = g.origin + wp.vec3(float(ijk[0]), float(ijk[1]), float(ijk[2])) * (0.5 * g.cell)
    if light.shape != wp.static(area_lights.SHAPE_NONE):
      a = area_lights.area_of(light)
      one_sided = a.shape == wp.static(area_lights.SHAPE_RECT) or a.shape == wp.static(area_lights.SHAPE_DISK)
      if a.range > 0.0 and wp.length(a.center - p) > a.range + g.cell:
        return
      if one_sided and wp.dot(p - a.center, a.normal) <= 0.0:
        return
      for s in range(samples):
        to_l = area_lights.shape_points(a, s) - p
        dist = wp.length(to_l)
        if dist <= 0.0:
          sq.shadow_aov[local] = 1.0
          return
        _push_shadow_ray(
          sq, p, to_l / dist, dist * wp.static(area_lights.SHADOW_END), wp.vec3(1.0), 0, wp.static(SH_FLAG_SHADOW_AOV), local
        )
      return
    if light.type == wp.static(punctual.LIGHT_DIRECTIONAL):
      _push_shadow_ray(
        sq, p, -light.dir, wp.static(UNBOUNDED_SHADOW_DIST), wp.vec3(1.0), 0, wp.static(SH_FLAG_SHADOW_AOV), local
      )
      return
    to_l = light.pos - p
    dist = wp.length(to_l)
    if light.range > 0.0 and dist > light.range + g.cell:
      return
    if dist <= 0.0:
      sq.shadow_aov[local] = 1.0
      return
    inv_d = 1.0 / dist
    l_dir = to_l * inv_d
    # Conservative cone / hemisphere culling for punctual spot and cosine emitters: skip lattice
    # points strictly outside the outer cone (or behind a cosine emitter's horizon) even after
    # accounting for a half-cell ball angular margin.
    r_ball = 0.5 * g.cell
    if dist > r_ball and (light.type == wp.static(punctual.LIGHT_SPOT) or light.type == wp.static(punctual.LIGHT_COSINE)):
      cos_t = wp.clamp(wp.dot(-l_dir, light.dir), -1.0, 1.0)
      sin_m = r_ball * inv_d
      cos_m = wp.sqrt(wp.max(1.0 - sin_m * sin_m, 0.0))
      sin_t = wp.sqrt(wp.max(1.0 - cos_t * cos_t, 0.0))
      cos_best = wp.where(cos_t >= cos_m, 1.0, cos_t * cos_m + sin_t * sin_m)
      if light.type == wp.static(punctual.LIGHT_COSINE) and cos_best <= 0.0:
        return
      if light.cos_outer > wp.static(punctual.NO_CONE) and cos_best < light.cos_outer:
        return
    _push_shadow_ray(
      sq, p, l_dir, dist * wp.static(area_lights.SHADOW_END), wp.vec3(1.0), 0, wp.static(SH_FLAG_SHADOW_AOV), local
    )

  return grid_emit


@functools.cache
def make_grid_finish() -> wp.Kernel:
  """Marks reached `flood.Pass` pairs (`-1 - pair`) from `ShadowBatch.shadow_aov`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def grid_finish(
    # In:
    g: light_flood.Pass,
    first: int,
    count: int,
    sq: ShadowBatch,
  ):
    """Updates `g.pairs[first + tid]` when any occlusion ray was unoccluded."""
    local = wp.tid()
    if local >= count:
      return
    if sq.shadow_aov[local] > 0.0:
      i = first + local
      pair = g.pairs[i] & wp.static(light_flood.MARKED - 1)
      g.pairs[i] = -1 - pair

  return grid_finish


# ---------------------------------------------------------------------------
# GI Placement: Survey, Static, Walls, AO
# ---------------------------------------------------------------------------


@functools.cache
def make_survey_emit() -> wp.Kernel:
  """Emits survey rays (`RELOCATE_RAYS` per moving point) into `ClosestBatch`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def survey_emit(
    # In:
    q: gi_kernels.SurveyLaunch,
    first_unit: int,
    count: int,
    # Out:
    cb: ClosestBatch,
  ):
    """Emits survey ray `(point, r)` for chunk slot `tid`."""
    local = wp.tid()
    if local >= count:
      return
    unit = first_unit + local
    r = unit // q.npoint
    point = q.first + (unit - r * q.npoint)
    if q.moving[point] == 0:
      cb.ray0[local] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      return
    d = fibonacci_direction(r, wp.static(gi_kernels.RELOCATE_RAYS))
    _push_closest_ray(cb, local, q.origins[point], d, 1.0e30, _pack_wf(0, wp.static(CL_FLAG_UNCULLED)), -1)

  return survey_emit


@functools.cache
def make_survey_finish() -> wp.Kernel:
  """Writes `SurveyLaunch.kinds` and `dists` from traced `ClosestBatch.vis`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo, mats=Materials)
  def survey_finish(
    # Model:
    geo: WavefrontGeo,
    mats: Materials,
    # In:
    q: gi_kernels.SurveyLaunch,
    first_unit: int,
    count: int,
    cb: ClosestBatch,
  ):
    """Classifies each survey ray hit matching `gi.kernels.make_survey_ray`."""
    local = wp.tid()
    if local >= count:
      return
    unit = first_unit + local
    r = unit // q.npoint
    point = q.first + (unit - r * q.npoint)
    if q.moving[point] == 0:
      return
    d = fibonacci_direction(r, wp.static(gi_kernels.RELOCATE_RAYS))
    hit = decode_vis_hit(geo, mats, cb.vis, 0, local, q.origins[point], d)
    kind = wp.static(gi_kernels.SURVEY_NONE)
    dist = 1.0e30
    if hit.instance_id != -1:
      dist = hit.dist
      passed = hit.instance_id >= 0 and hit.instance_id < q.see_through.shape[0] and q.see_through[hit.instance_id] != 0
      if not passed:
        if gi_kernels.back_face(geo, hit, d):
          kind = wp.static(gi_kernels.SURVEY_BACK)
        elif wp.dot(hit.normal, d) > 0.0:
          kind = wp.static(gi_kernels.SURVEY_TWOSIDED_BACK) | ((hit.instance_id + 1) << 2)
        else:
          kind = wp.static(gi_kernels.SURVEY_FRONT)
    q.kinds[point, r] = kind
    q.dists[point, r] = dist

  return survey_finish


@functools.cache
def make_free_step() -> wp.Kernel:
  """Advances a chunk of `FreeChunkState` rays through one `SEE_THROUGH_LAYERS` iteration."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo, mats=Materials)
  def free_step(
    # Model:
    geo: WavefrontGeo,
    mats: Materials,
    see_through: wp.array1d[wp.int32],
    cb: ClosestBatch,
    count: int,
    # Out:
    st: FreeChunkState,
  ):
    """Steps active rays past `see_through` glass or records the first opaque hit & backface bit."""
    i = wp.tid()
    if i >= count:
      return
    fl = st.flags[i]
    if (fl & 1) == 0:
      return
    hit = decode_vis_hit(geo, mats, cb.vis, 0, i, st.origin[i], st.direction[i])
    if hit.instance_id == -1:
      st.flags[i] = fl & ~1
      return
    t = st.travelled[i] + hit.dist
    if t >= st.length[i]:
      st.flags[i] = fl & ~1
      return
    if hit.instance_id >= 0 and hit.instance_id < see_through.shape[0]:
      if see_through[hit.instance_id] != 0:
        d = st.direction[i]
        o = st.origin[i]
        p = o + d * hit.dist
        st.origin[i] = o + d * (hit.dist + ray_offset(p, offset_floor(geo, hit.instance_id)))
        st.travelled[i] = t
        return
    is_back = 2 if gi_kernels.back_face(geo, hit, st.direction[i]) else 0
    is_ts_back = 8 if (is_back == 0 and wp.dot(hit.normal, st.direction[i]) > 0.0) else 0
    inst_packed = ((hit.instance_id + 1) & 0x07FFFFFF) << 4
    st.result_t[i] = t
    st.flags[i] = 4 | is_back | is_ts_back | inst_packed

  return free_step


@functools.cache
def make_free_emit() -> wp.Kernel:
  """Emits active `FreeChunkState` rays into `ClosestBatch`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def free_emit(
    # In:
    st: FreeChunkState,
    count: int,
    # Out:
    cb: ClosestBatch,
  ):
    """Queues active rays with remaining length `length - travelled` (unculled)."""
    i = wp.tid()
    if i >= count:
      return
    if (st.flags[i] & 1) == 0:
      cb.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      return
    rem = st.length[i] - st.travelled[i]
    if rem <= 0.0:
      cb.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      return
    _push_closest_ray(cb, i, st.origin[i], st.direction[i], rem, _pack_wf(0, wp.static(CL_FLAG_UNCULLED)), -1)

  return free_emit


@functools.cache
def make_static_init() -> wp.Kernel:
  """Initializes a chunk of `StaticLaunch` rays into `FreeChunkState`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def static_init(
    # In:
    q: gi_kernels.StaticLaunch,
    first_unit: int,
    count: int,
    # Out:
    st: FreeChunkState,
  ):
    """Initializes `ray_radiance` to `MISS_DISTANCE` and populates active static rays."""
    local = wp.tid()
    if local >= count:
      return
    unit = first_unit + local
    r = unit // q.nprobe
    probe = q.first + (unit - r * q.nprobe)
    q.ray_radiance[probe, r] = wp.vec4(0.0, 0.0, 0.0, wp.static(MISS_DISTANCE))
    if q.active[probe] == 0:
      st.flags[local] = 0
      return
    x = probe % q.counts[0]
    y = (probe // q.counts[0]) % q.counts[1]
    z = probe // (q.counts[0] * q.counts[1])
    st.origin[local] = q.origin + wp.cw_mul(q.spacing, wp.vec3(float(x), float(y), float(z))) + q.offset[probe]
    st.direction[local] = q.dirs[r]
    st.length[local] = q.length
    st.travelled[local] = 0.0
    st.result_t[local] = wp.static(MISS_DISTANCE)
    st.flags[local] = 1

  return static_init


@functools.cache
def make_static_finish() -> wp.Kernel:
  """Writes finished `FreeChunkState` static ray distances into `StaticLaunch.ray_radiance`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def static_finish(
    # In:
    q: gi_kernels.StaticLaunch,
    first_unit: int,
    count: int,
    st: FreeChunkState,
  ):
    """Writes hit distance (negative on back faces) matching `gi.kernels.make_static_ray`."""
    local = wp.tid()
    if local >= count:
      return
    fl = st.flags[local]
    if (fl & 4) == 0:
      return
    unit = first_unit + local
    r = unit // q.nprobe
    probe = q.first + (unit - r * q.nprobe)
    t = st.result_t[local]
    if (fl & 2) != 0:
      t = t * wp.static(gi_kernels.BACKFACE_DISTANCE)
    q.ray_radiance[probe, r] = wp.vec4(0.0, 0.0, 0.0, t)

  return static_finish


@functools.cache
def make_walls_init() -> wp.Kernel:
  """Initializes 14 rays per texel (8 corner-sight + 6 axis/inside rays) for `WallsLaunch`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def walls_init(
    # In:
    q: gi_kernels.WallsLaunch,
    first_texel: int,
    n_texel: int,
    # Out:
    st: FreeChunkState,
  ):
    """Populates rays `0..13` for chunk texel `local_tex`."""
    local = wp.tid()
    if local >= n_texel * 14:
      return
    local_tex = local // 14
    ray_k = local - local_tex * 14
    t_idx = first_texel + local_tex
    vol = q.vol
    cube = vol.cube
    nx = cube.counts[0]
    ny = cube.counts[1]
    i = t_idx % nx
    j = (t_idx // nx) % ny
    k = t_idx // (nx * ny)
    p = gi_kernels.texel_centre(cube, i, j, k)
    st.origin[local] = p
    st.travelled[local] = 0.0
    st.result_t[local] = wp.static(MISS_DISTANCE)
    if ray_k < 8:
      base, alpha = probe_cell(vol, p)
      probe, _t = probe_corner(vol, base, alpha, ray_k)
      if vol.active[probe] == 0:
        st.flags[local] = 0
        return
      to = probe_position(vol, probe) - p
      dist = wp.length(to)
      if dist <= 1.0e-6:
        st.flags[local] = 0
        return
      st.direction[local] = to / dist
      st.length[local] = dist
      st.flags[local] = 1
    else:
      d = ray_k - 8
      axis = wp.vec3(0.0)
      axis[d // 2] = wp.where(d % 2 == 0, 1.0, -1.0)
      st.direction[local] = axis
      st.length[local] = wp.static(MISS_DISTANCE)
      st.flags[local] = 1

  return walls_init


@functools.cache
def make_walls_finish() -> wp.Kernel:
  """Reduces the 14 traced rays per texel into `WallsLaunch.walls`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def walls_finish(
    # In:
    q: gi_kernels.WallsLaunch,
    first_texel: int,
    n_texel: int,
    st: FreeChunkState,
  ):
    """Writes channels 0..3 of `q.walls[k, j, i, :]` matching `gi.kernels.make_walls_texel`."""
    local_tex = wp.tid()
    if local_tex >= n_texel:
      return
    t_idx = first_texel + local_tex
    vol = q.vol
    cube = vol.cube
    nx = cube.counts[0]
    ny = cube.counts[1]
    i = t_idx % nx
    j = (t_idx // nx) % ny
    k = t_idx // (nx * ny)
    p = gi_kernels.texel_centre(cube, i, j, k)
    base, alpha = probe_cell(vol, p)
    ray_base = local_tex * 14

    sight = int(0)
    for c in range(8):
      probe, _t = probe_corner(vol, base, alpha, c)
      if vol.active[probe] != 0:
        fl = st.flags[ray_base + c]
        if (fl & 4) == 0:
          sight = sight | (1 << c)

    backs = int(0)
    raw_backs = int(0)
    opp_same_pairs = int(0)
    steps = float(wp.static(WALL_STEPS))
    for a in range(3):
      length = 1.0 / cube.inv_cell[a]
      fl_pos = st.flags[ray_base + 8 + 2 * a]
      fl_neg = st.flags[ray_base + 8 + 2 * a + 1]
      pos_hit = (fl_pos & 4) != 0
      neg_hit = (fl_neg & 4) != 0
      if pos_hit and (fl_pos & 2) != 0:
        backs += 1
      if neg_hit and (fl_neg & 2) != 0:
        backs += 1
      pos_raw = pos_hit and (fl_pos & 10) != 0
      neg_raw = neg_hit and (fl_neg & 10) != 0
      if pos_raw:
        raw_backs += 1
      if neg_raw:
        raw_backs += 1
      if pos_raw and neg_raw and (fl_pos >> 4) == (fl_neg >> 4) and (fl_pos >> 4) != 0:
        opp_same_pairs += 1
      t_pos = st.result_t[ray_base + 8 + 2 * a]
      t_neg = st.result_t[ray_base + 8 + 2 * a + 1]
      frac_pos = wp.min(t_pos / length, 1.0) if pos_hit else 1.0
      frac_neg = wp.min(t_neg / length, 1.0) if neg_hit else 1.0
      step_pos = int(wp.floor(frac_pos * steps))
      step_neg = int(wp.floor(frac_neg * steps))
      q.walls[k, j, i, a] = wp.uint16(step_pos * 256 + step_neg)

    if backs >= wp.static(gi_kernels.INSIDE_AXES) or (
      raw_backs >= wp.static(gi_kernels.INSIDE_AXES) and opp_same_pairs >= 2
    ):
      sight = sight | (1 << wp.static(INSIDE_BIT))
    q.walls[k, j, i, 3] = wp.uint16(sight)

  return walls_finish


@functools.cache
def make_ao_init() -> wp.Kernel:
  """Initializes `AO_RAYS` rays per listed texel for `AoLaunch`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def ao_init(
    # In:
    q: gi_kernels.AoLaunch,
    first_texel: int,
    n_texel: int,
    # Out:
    st: FreeChunkState,
  ):
    """Populates contact-occlusion ray `r` of listed texel `first_texel + local_tex`."""
    local = wp.tid()
    n_rays = wp.static(gi_kernels.AO_RAYS)
    if local >= n_texel * n_rays:
      return
    local_tex = local // n_rays
    r = local - local_tex * n_rays
    c = q.cells[first_texel + local_tex]
    st.origin[local] = gi_kernels.texel_centre(q.cube, c[0], c[1], c[2])
    st.direction[local] = fibonacci_direction(r, n_rays)
    st.length[local] = q.reach
    st.travelled[local] = 0.0
    st.result_t[local] = q.reach
    st.flags[local] = 1

  return ao_init


@functools.cache
def make_ao_finish() -> wp.Kernel:
  """Reduces `AO_RAYS` traced distances per texel into the 6 face channels of `AoLaunch.ao`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def ao_finish(
    # In:
    q: gi_kernels.AoLaunch,
    first_texel: int,
    n_texel: int,
    st: FreeChunkState,
  ):
    """Writes 6-face contact occlusion matching `gi.kernels.make_ao_texel`."""
    local_tex = wp.tid()
    if local_tex >= n_texel:
      return
    c = q.cells[first_texel + local_tex]
    n_rays = wp.static(gi_kernels.AO_RAYS)
    ray_base = local_tex * n_rays
    occluded = wp.vector(0.0, length=6, dtype=float)
    weight = wp.vector(0.0, length=6, dtype=float)
    inv_reach = 1.0 / wp.max(q.reach, 1.0e-20)
    for r in range(n_rays):
      d = fibonacci_direction(r, n_rays)
      fl = st.flags[ray_base + r]
      free_frac = wp.min(st.result_t[ray_base + r] * inv_reach, 1.0) if (fl & 4) != 0 else 1.0
      occ = (1.0 - free_frac) * wp.static(gi_kernels.CONTACT_AO_STRENGTH)
      for f in range(wp.static(FACES)):
        w = wp.max(0.0, wp.dot(d, gi_kernels._face_axis(f)))
        occluded[f] += occ * w
        weight[f] += w
    for f in range(wp.static(FACES)):
      q.ao[c[2], c[1], c[0], f] = wp.uint8(int(wp.round(255.0 * (1.0 - occluded[f] / wp.max(weight[f], 1.0e-9)))))

  return ao_finish


# ---------------------------------------------------------------------------
# GI Probe Shading (`GiRays.probe`)
# ---------------------------------------------------------------------------


@functools.cache
def make_probe_init() -> wp.Kernel:
  """Initializes one chunk of `ProbeLaunch` rays into `ProbeChunkState` + `ShadowBatch`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def probe_init(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.ProbeLaunch,
    first_unit: int,
    count: int,
    # Out:
    st: ProbeChunkState,
    sq: ShadowBatch,
  ):
    """Initializes probe ray state (respecting `group_used` gate on device for CUDA graphs)."""
    local = wp.tid()
    if local >= count:
      return
    unit = first_unit + local
    rp = q.nray * q.nprobe
    gi_grp = unit // rp
    rem = unit - gi_grp * rp
    r = rem // q.nprobe
    probe = q.first + (rem - r * q.nprobe)
    g = q.first_group + gi_grp
    sq.accum_hdr[local] = wp.vec3(0.0)
    sq.accum_direct[local] = wp.vec3(0.0)
    st.dist[local] = wp.static(MISS_DISTANCE)
    st.sky[local] = 0.0
    st.weight[local] = wp.vec3(0.0)
    st.at[local] = -1.0
    st.normals[local] = wp.vec2ui(pack_unit(wp.vec3(0.0, 0.0, 1.0)), pack_unit(wp.vec3(0.0, 0.0, 1.0)))
    st.travelled[local] = 0.0
    st.throughput[local] = 1.0
    st.tint[local] = wp.vec3(1.0)
    if not group_used(q.gate, q.rep, q.nworld, g):
      st.flags[local] = 0
      return
    vol = env.gi
    if vol.active[probe] == 0:
      st.flags[local] = 0
      return
    pos = probe_position(vol, probe)
    update_seed = wp.static(gi_kernels.SEED_STRIDE) * q.updates[0]
    d, _mis_w = gi_kernels._probe_ray_dir(q.portals, pos, q.dirs[r], update_seed, probe * q.nray + r)
    st.origin[local] = pos
    st.direction[local] = d
    st.flags[local] = 1

  return probe_init


@functools.cache
def make_probe_emit() -> wp.Kernel:
  """Emits active probe rays from `ProbeChunkState` into `ClosestBatch` (world 0, unculled)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def probe_emit(
    # In:
    _q: gi_kernels.ProbeLaunch,
    st: ProbeChunkState,
    _first_unit: int,
    count: int,
    # Out:
    cb: ClosestBatch,
  ):
    """Writes active probe rays to `cb` (inactive slots get `max_dist = -1.0`)."""
    local = wp.tid()
    if local >= count:
      return
    if (st.flags[local] & 1) == 0:
      cb.ray0[local] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      return
    _push_closest_ray(
      cb, local, st.origin[local], st.direction[local], float(MJ_MAXVAL), _pack_wf(0, wp.static(CL_FLAG_UNCULLED)), -1
    )

  return probe_emit


@wp.func
def probe_bounce(
  # In:
  lobes: material.Lobes,
  surf: material.Surface,
) -> wp.vec3:
  """A probe hit's diffuse feedback per unit share: the weight of the volume's irradiance there
  (its diffuse color, occlusion, `probe.BOUNCE_ENERGY` and the share the clearcoat lets through)."""
  return lobes.diffuse_color * (surf.occlusion * wp.static(probe_lib.BOUNCE_ENERGY)) * (1.0 - lobes.coat_albedo)


@functools.cache
def make_probe_roots() -> wp.Kernel:
  """The first rays of a chunk of `ProbeLaunch` rays the transport traces (`TransportRunner.
  trace_gi`): unit `first_unit + tid` of the launch from its probe along its direction (as
  `probe_init` sets them) in its group's representative world, both sides of every surface met;
  its key (`transport.GiRoots.key`): the update's seed, the ray's stream and its group in the
  launch. A group the gate skips (its key's group -1: nothing written) or an inactive probe: no
  ray (length -1)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def probe_roots(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.ProbeLaunch,
    first_unit: int,
    count: int,
    # Out:
    cb: ClosestBatch,
    key: wp.array1d[wp.vec3i],
  ):
    """Probe ray `first_unit + tid`'s first ray and key (see `make_probe_roots`)."""
    local = wp.tid()
    if local >= count:
      return
    unit = first_unit + local
    rp = q.nray * q.nprobe
    gi_grp = unit // rp
    rem = unit - gi_grp * rp
    r = rem // q.nprobe
    probe = q.first + (rem - r * q.nprobe)
    g = q.first_group + gi_grp
    update_seed = wp.static(gi_kernels.SEED_STRIDE) * q.updates[0]
    key[local] = wp.vec3i(update_seed, probe * q.nray + r, gi_grp)
    cb.ray0[local] = wp.vec4(0.0, 0.0, 0.0, -1.0)
    if not group_used(q.gate, q.rep, q.nworld, g):
      key[local] = wp.vec3i(update_seed, probe * q.nray + r, -1)
      return
    vol = env.gi
    if vol.active[probe] == 0:
      return
    pos = probe_position(vol, probe)
    d, _mis_w = gi_kernels._probe_ray_dir(q.portals, pos, q.dirs[r], update_seed, probe * q.nray + r)
    _push_closest_ray(cb, local, pos, d, float(MJ_MAXVAL), _pack_wf(q.rep[g], wp.static(CL_FLAG_UNCULLED)), -1)

  return probe_roots


@functools.cache
def make_probe_light(bounded: bool):  # noqa: C901, PLR0915 (the light tree's and the list's lights of a probe hit)
  """probe_light(geo, lit, sq, world, surf, lobes, point, normal, view, nov, share, update_seed,
  stream, dst, sh_flag) -> the direct light per unit share of a probe hit's leaf of surface `surf`
  (`WAVEFRONT_GI_FEATURES`' light evaluation: past LIGHT_BVH_MIN_LIGHTS lights of an active tree
  its directional lights and GI_BVH_RIS_SAMPLES reservoir samples, else the frame's light list and
  its remainder): a light that casts shadows (shadows on) emits its shadow rays of weight `share`
  times its unshadowed light into `sq` (target `dst`, flags `sh_flag`; a `BoundedShadowBatch` with
  `bounded`, else a `ShadowBatch`), the others' light is summed. Writes nothing else: the probe,
  relight and local probe steps and the transport's GI roots shade a leaf with it alike."""
  f = WAVEFRONT_GI_FEATURES
  emit_light_shadows = make_shadow_emitters(bounded).light_shadows
  Sink = BoundedShadowBatch if bounded else ShadowBatch
  area_eval, cam_source = make_gi_light_evaluators()
  ctx_fn, unshadowed_fn = area_eval.context, area_eval.unshadowed
  cam_begin = cam_source.begin_for or cam_source.begin
  cam_light_of, cam_rem = cam_source.light_of, cam_source.remainder
  gi_est = sources._make_estimate(has_spot=True, bound=f.bound)
  gi_ies_est = sources._make_ies_estimate(has_spot=True, bound=f.bound)

  @wp.func
  def _gi_unshadowed(
    lit: Lights,
    light: punctual.Light,
    lobes: material.Lobes,
    ctx: ltc.Frame,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
  ) -> tuple[wp.vec3, bool]:
    return unshadowed_fn(lit, light, lobes, ctx, point, normal, view, nov)

  @wp.func
  def _gi_cam_begin(
    geo: WavefrontGeo,
    lit: Lights,
    worldid: int,
    point: wp.vec3,
    normal: wp.vec3,
    inst_id: int,
  ):
    return cam_begin(geo, lit, worldid, point, normal, inst_id)  # pyrefly: ignore[bad-argument-count]

  @wp.func
  @device_generic
  def probe_light(  # noqa: C901, PLR0915 (both light sources of a probe hit)
    # Model:
    geo: WavefrontGeo,
    lit: Lights,
    # Out:
    sq: Sink,
    # In:
    world: int,
    surf: material.Surface,
    lobes: material.Lobes,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
    share: wp.vec3,
    update_seed: int,
    stream: int,
    dst: int,
    sh_flag: int,
  ) -> wp.vec3:
    """The direct light of a probe hit's leaf (see `make_probe_light`)."""
    ctx = ctx_fn(lit, lobes, normal, view, nov)
    shadowed = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
    direct_imm = wp.vec3(0.0)
    use_bvh_ris = (
      shadowed
      and lit.extras.shape[0] > 0
      and lit.extras[0].bvh_active != 0
      and lit.nlight > wp.static(bvh_lib.LIGHT_BVH_MIN_LIGHTS)
    )
    if use_bvh_ris:
      extras = lit.extras[0]
      profiled = (lit.bits & wp.static(toggles.CLASS_IES)) != 0
      for di in range(extras.bvh_ndir):
        li = extras.bvh_dir_lights[di]
        light = punctual.fetch(lit, world, li)
        c, caster = _gi_unshadowed(lit, light, lobes, ctx, point, normal, view, nov)
        if caster and wp.length_sq(c) > 0.0:
          w_ray = wp.cw_mul(share, c)
          if wp.length_sq(w_ray) > 0.0:
            sh_org, sh_n = _thin_shadow_origin_normal(lit, light, lobes, point, normal, surf.origin)
            emit_light_shadows(geo, lit, sq, world, light, li, point, sh_n, sh_org, update_seed, stream, w_ray, dst, sh_flag)
        else:
          direct_imm += c
      if extras.bvh_nnode > 0:
        rng = wp.rand_init(update_seed ^ (world * 73856093) ^ 0x517CC1B7, stream)
        inv_s = wp.static(1.0 / float(GI_BVH_RIS_SAMPLES))
        inv_m = wp.static(1.0 / float(GI_BVH_RIS_CANDIDATES))
        for _s_idx in range(wp.static(GI_BVH_RIS_SAMPLES)):
          res = bvh_lib.reservoir_empty()
          for m_idx in range(wp.static(GI_BVH_RIS_CANDIDATES)):
            u_draw = (float(m_idx) + wp.randf(rng)) * inv_m
            cand_li, pmf = bvh_lib.sample_bvh_light(extras, point, normal, u_draw)
            u_sel = wp.randf(rng)
            if cand_li >= 0 and pmf > 0.0 and bvh_lib.light_linked(extras, cand_li, surf.instance_id):
              if profiled:
                _rk, est_e = gi_ies_est(lit, world, cand_li, point, normal)
              else:
                _rk, est_e = gi_est(lit, world, cand_li, point, normal)
              target_hat = grading_color.luminance(est_e)
              w_ris = target_hat / pmf if target_hat > 0.0 else 0.0
              res = bvh_lib.reservoir_update(res, cand_li, target_hat, est_e, w_ris, u_sel)
            else:
              res = bvh_lib.reservoir_update(res, -1, 0.0, wp.vec3(0.0), 0.0, u_sel)
          win_li = res.light
          win_w = bvh_lib.reservoir_weight(res) * inv_s
          if win_li >= 0 and win_w > 0.0:
            light = punctual.fetch(lit, world, win_li)
            c, caster = _gi_unshadowed(lit, light, lobes, ctx, point, normal, view, nov)
            c = c * win_w
            if caster and wp.length_sq(c) > 0.0:
              w_ray = wp.cw_mul(share, c)
              if wp.length_sq(w_ray) > 0.0:
                sh_org, sh_n = _thin_shadow_origin_normal(lit, light, lobes, point, normal, surf.origin)
                emit_light_shadows(
                  geo, lit, sq, world, light, win_li, point, sh_n, sh_org, update_seed, stream, w_ray, dst, sh_flag
                )
            else:
              direct_imm += c
    else:
      slots, first_li, last_li, rest = _gi_cam_begin(geo, lit, world, point, normal, surf.instance_id)
      for j in range(first_li, last_li):
        li = cam_light_of(lit, slots, j)
        light = punctual.fetch(lit, world, li)
        c, caster = _gi_unshadowed(lit, light, lobes, ctx, point, normal, view, nov)
        if shadowed and caster and wp.length_sq(c) > 0.0:
          w_ray = wp.cw_mul(share, c)
          if wp.length_sq(w_ray) > 0.0:
            sh_org, sh_n = _thin_shadow_origin_normal(lit, light, lobes, point, normal, surf.origin)
            emit_light_shadows(geo, lit, sq, world, light, li, point, sh_n, sh_org, update_seed, stream, w_ray, dst, sh_flag)
        else:
          direct_imm += c
      direct_imm += cam_rem(rest, lobes)
    return direct_imm

  return probe_light


@functools.cache
def _make_probe_hit_stepper():  # noqa: C901, PLR0915 (shared probe + relight + local-probe step helper)
  """Returns the shared lean single-layer probe shading `@wp.func` (`WAVEFRONT_GI_FEATURES`)
  used by `probe_shade_step` and `relight_shade_step`: a hit on a node graph one live leaf,
  weighted, per leaf pass."""
  f = WAVEFRONT_GI_FEATURES
  begin_hit = graph.make_begin_hit(f)
  leaf_surface = graph.make_leaf_surface(f)
  shading_lobes = material.lobes_of(f)
  cover_fn = layer.make_coverage(f, fold=False)
  relative_emission = material.make_relative_emission(f)
  probe_light = make_probe_light(False)

  @wp.func
  def _gi_eval_surface(
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    worldid: int,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: float,
    mat_id: int,
    ordinal: int,
    gctx: graph.ShadingPoint,
    lane: int,
  ) -> tuple[float, material.Surface, wp.vec3]:
    _leaf, _base, w, surf, normal = leaf_surface(
      geo, mats, worldid, hit, point, direction, footprint, mat_id, ordinal, gctx, lane, mats.graph_scratch
    )
    return w, surf, normal

  @wp.func
  def _gi_irradiance(
    vol: gi_lib.Volume,
    worldid: int,
    point: wp.vec3,
    amb_normal: wp.vec3,
    outward: wp.vec3,
  ) -> wp.vec4:
    return gi_lib.irradiance(vol, worldid, point, amb_normal, outward)

  @wp.func
  def step_probe_ray(  # noqa: C901, PLR0915
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    cb: ClosestBatch,
    out: OutputArrays,
    local: int,
    world: int,
    geo_world: int,
    d: wp.vec3,
    spread: float,
    update_seed: int,
    stream: int,
    record_direct: int,
    leaf_pass: int,
    # Out:
    st: ProbeChunkState,
    sq: ShadowBatch,
  ):
    """Shades one layer hit for active probe/relight ray `local` and queues direct shadows.

    A hit on a node graph: its leaves (`graph.begin_hit`, Camera and Window in render camera 0 of
    `world`). One live leaf shades as its material does, scaled by its weight; with more (opaque:
    `shader_graph.continuation_mode` LOCAL) pass `leaf_pass` shades the k-th, its shadow rays a
    batch of their own. A pass after the first only adds its leaf's light (the dispatch runs those
    first, on the hit and the state the layer started with); pass 0 also places the hit, handles
    the sky, back faces and pass-through, and steps the ray."""
    fl = st.flags[local]
    if (fl & 1) == 0:
      return
    later = leaf_pass > 0
    p = env.params
    throughput = st.throughput[local]
    tint = st.tint[local]

    hit = decode_vis_hit(geo, mats, cb.vis, geo_world, local, st.origin[local], d)
    if hit.instance_id == -1:
      if later:
        return
      amb = env.ambient_radiance[table_row(world, env.ambient_radiance.shape[0])]
      if (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (p.rt.flags & wp.static(toggles.ENV_LIT)) != 0:
        amb = amb + env_radiance(env, p, world, d, spread)
      light_sky = amb * throughput
      if (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
        light_sky = wp.cw_mul(light_sky, tint)
      sq.accum_hdr[local] = sq.accum_hdr[local] + light_sky
      if record_direct != 0:
        sq.accum_direct[local] = sq.accum_direct[local] + light_sky
        st.sky[local] = throughput
      st.flags[local] = fl & ~1
      return

    origin = st.origin[local]
    point = origin + d * hit.dist
    t = st.travelled[local] + hit.dist
    lane = graph.lane_of(wp.int64(local), mats.graph_scratch)
    mat_id, _nleaf, gctx = begin_hit(
      geo, mats, cams, out, world, hit, point, d, spread * t, 0, wp.static(graph.RAY_DIFFUSE), lane
    )
    nlive, ordinal = graph.live_leaves(mats.graph, mat_id, lane, mats.graph_scratch)
    if nlive > 1:
      ordinal = graph.live_leaf(mats.graph, mat_id, leaf_pass, lane, mats.graph_scratch)
    if later and (nlive <= 1 or ordinal < 0):
      return
    w_leaf, surf, normal = _gi_eval_surface(geo, mats, world, hit, point, d, spread * t, mat_id, wp.max(ordinal, 0), gctx, lane)
    if ordinal < 0:
      w_leaf = 0.0
    layered = (p.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0 and (env.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
    opacity = float(1.0)
    if layered:
      opacity = wp.clamp(surf.alpha, 0.0, 1.0)
      if opacity < wp.static(material.OPAQUE) and wp.dot(hit.normal, d) > 0.0:
        if not later:
          st.travelled[local] = t
          st.origin[local] = point + d * ray_offset(point, offset_floor(geo, hit.instance_id))
        return

    found = (fl & 2) != 0
    if not found and opacity >= wp.static(probe_lib._SOLID):
      fl = fl | 2
      if record_direct != 0 and not later:
        st.dist[local] = t
      if opacity >= wp.static(material.OPAQUE) and gi_kernels.back_face(geo, hit, d):
        if later:
          return
        sq.accum_hdr[local] = wp.vec3(0.0)
        if record_direct != 0:
          sq.accum_direct[local] = wp.vec3(0.0)
          st.dist[local] = wp.static(gi_kernels.BACKFACE_DISTANCE) * t
          st.sky[local] = 0.0
          st.weight[local] = wp.vec3(0.0)
          st.at[local] = -1.0
        st.flags[local] = 0
        return

    if panel_light(mats, lit, world, hit.instance_id):
      surf.emissive = wp.vec3(0.0)

    view = -d
    nov = wp.max(wp.dot(normal, view), 1.0e-4)
    lobes = shading_lobes(env.dfg_lut, surf, nov)
    bounce = probe_bounce(lobes, surf)
    rel = relative_emission(p.relative_emission, surf)
    emitted = emission_radiance(surf.emissive, exposure_at(env.exposure, world), rel)

    if layered and (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
      cover = cover_fn(geo, env, surf, normal, d, hit)
      share, next_t, next_tint = layer.composite_transmissive(wp.vec3(0.0), throughput, tint, wp.vec3(1.0), cover)
    else:
      share, next_t = layer.composite(wp.vec3(0.0), throughput, wp.vec3(1.0), opacity)
      next_tint = tint
    share = share * w_leaf
    next_t = next_t * w_leaf

    sh_flag = wp.static(SH_FLAG_DIRECT) if record_direct != 0 else 0
    direct_imm = probe_light(
      geo, lit, sq, world, surf, lobes, point, normal, view, nov, share, update_seed, stream, local, sh_flag
    )

    fixed_add = wp.cw_mul(share, direct_imm + emitted)
    bounce_share = wp.cw_mul(share, bounce)
    e = _gi_irradiance(env.gi, world, point, surf.ambient_normal, surf.outward)
    sq.accum_hdr[local] = sq.accum_hdr[local] + fixed_add + wp.cw_mul(bounce_share, wp.vec3(e[0], e[1], e[2]))
    if record_direct != 0:
      sq.accum_direct[local] = sq.accum_direct[local] + fixed_add
    if later:
      return
    # The bounce's hit (`RayHits`: one normal pair; a bake whose rays reach several live leaves
    # traces its later bounces again, `GiRays.retraces_bounces`).
    if record_direct != 0:
      st.weight[local] = st.weight[local] + bounce_share
      placed = (fl & 4) != 0
      if not placed:
        st.at[local] = t
        st.normals[local] = wp.vec2ui(pack_unit(surf.ambient_normal), pack_unit(surf.outward))
        if opacity >= wp.static(probe_lib._SOLID):
          fl = fl | 4

    st.throughput[local] = next_t
    st.tint[local] = next_tint
    if next_t < wp.static(layer.MIN_THROUGHPUT):
      st.flags[local] = fl & ~1
    else:
      st.travelled[local] = t
      st.origin[local] = point + d * ray_offset(point, offset_floor(geo, hit.instance_id))
      st.flags[local] = fl

  return step_probe_ray


@functools.cache
def make_probe_shade_step() -> wp.Kernel:
  """Single scene-free GI probe shading kernel matching `kernels/probe.make_probe_shading`."""
  step_probe_ray = _make_probe_hit_stepper()

  @wp.kernel(**wf_kernel_options(max_registers=96))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def probe_shade_step(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.ProbeLaunch,
    cb: ClosestBatch,
    out: OutputArrays,
    first_unit: int,
    count: int,
    leaf_pass: int,
    # Out:
    st: ProbeChunkState,
    sq: ShadowBatch,
  ):
    """Shades one layer hit (its live graph leaf `leaf_pass`: `step_probe_ray`) for each active
    probe ray and queues direct-light shadows in `sq`."""
    local = wp.tid()
    if local >= count:
      return
    unit = first_unit + local
    rp = q.nray * q.nprobe
    gi_grp = unit // rp
    rem = unit - gi_grp * rp
    r = rem // q.nprobe
    probe = q.first + (rem - r * q.nprobe)
    g = q.first_group + gi_grp
    world = q.rep[g]
    update_seed = wp.static(gi_kernels.SEED_STRIDE) * q.updates[0]
    stream = probe * q.nray + r
    d = st.direction[local]
    step_probe_ray(geo, mats, lit, cams, env, cb, out, local, world, 0, d, q.spread, update_seed, stream, 1, leaf_pass, st, sq)

  return probe_shade_step


@functools.cache
def make_probe_write_out() -> wp.Kernel:
  """Flushes finished `ProbeChunkState` + `ShadowBatch` results into `ProbeLaunch` outputs."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def probe_write_out(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.ProbeLaunch,
    st: ProbeChunkState,
    sq: ShadowBatch,
    first_unit: int,
    count: int,
  ):
    """Writes `ray_radiance`, `ray_sky`, and optional `hits` for each chunk unit."""
    local = wp.tid()
    if local >= count:
      return
    unit = first_unit + local
    rp = q.nray * q.nprobe
    gi_grp = unit // rp
    rem = unit - gi_grp * rp
    r = rem // q.nprobe
    probe = q.first + (rem - r * q.nprobe)
    g = q.first_group + gi_grp
    if not group_used(q.gate, q.rep, q.nworld, g):
      return
    vol = env.gi
    row = gi_grp * vol.nprobe + probe
    record = q.hits.at.shape[0] != 0
    if vol.active[probe] == 0:
      q.ray_radiance[row, r] = wp.vec4(0.0, 0.0, 0.0, wp.static(MISS_DISTANCE))
      q.ray_sky[row, r] = 0.0
      if record:
        q.hits.fixed[row, r] = wp.vec3(0.0)
        q.hits.at[row, r] = -1.0
      return
    rad = sq.accum_hdr[local]
    q.ray_radiance[row, r] = wp.vec4(rad[0], rad[1], rad[2], st.dist[local])
    q.ray_sky[row, r] = st.sky[local]
    if record:
      q.hits.fixed[row, r] = sq.accum_direct[local]
      q.hits.weight[row, r] = wp.vec3h(st.weight[local])
      q.hits.at[row, r] = st.at[local]
      q.hits.normals[row, r] = st.normals[local]

  return probe_write_out


# ---------------------------------------------------------------------------
# GI Per-World Relight (`RelightTracer` via `ThinTracer`)
# ---------------------------------------------------------------------------


@wp.func
def _relight_world(q: gi_kernels.RelightLaunch, row: int) -> int:
  """Resolves compacted relight `row` to its world index, or `-1` when inactive/skipped."""
  if q.fixed_world >= 0:
    if q.gate[0] == 0:
      return -1
    return q.fixed_world
  if q.world_ids.shape[0] > 0:
    if row >= q.dirty_count[0]:
      return -1
    return q.world_ids[row]
  if q.gate[0] == 0 and q.changed[row] == 0:
    return -1
  return row


@functools.cache
def make_relight_init() -> wp.Kernel:
  """Initializes one chunk of `RelightLaunch` rays (`cnt_samples * nray`) into `ProbeChunkState`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def relight_init(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.RelightLaunch,
    first_sample: int,
    cnt_samples: int,
    # Out:
    st: ProbeChunkState,
    sq: ShadowBatch,
  ):
    """Initializes relight ray state respecting `q.gate` / `q.changed` on device."""
    if q.any_active.shape[0] > 0 and q.any_active[0] == 0 and q.any_active[1] == 0:
      return
    local = wp.tid()
    nray = q.dirs.shape[0]
    if local >= cnt_samples * nray:
      return
    sample_local = local // nray
    sample_idx = first_sample + sample_local
    cs = q.ncell * q.nsample
    row = sample_idx // cs
    rem = sample_idx - row * cs
    c = rem // q.nsample
    s = rem - c * q.nsample
    w = _relight_world(q, row)
    sq.accum_hdr[local] = wp.vec3(0.0)
    st.travelled[local] = 0.0
    st.throughput[local] = 1.0
    st.tint[local] = wp.vec3(1.0)
    if w < 0:
      st.flags[local] = 0
      return
    vol = env.gi
    probe = q.samples[c, s]
    if vol.active[probe] == 0:
      st.flags[local] = 0
      return
    st.origin[local] = probe_position(vol, probe)
    st.flags[local] = 1

  return relight_init


@functools.cache
def make_relight_emit() -> wp.Kernel:
  """Emits active relight rays from `ProbeChunkState` into `ClosestBatch` (world 0, unculled)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def relight_emit(
    # In:
    q: gi_kernels.RelightLaunch,
    st: ProbeChunkState,
    cnt_rays: int,
    # Out:
    cb: ClosestBatch,
  ):
    """Writes active relight rays to `cb` (inactive slots get `max_dist = -1.0`)."""
    if q.any_active.shape[0] > 0 and q.any_active[0] == 0 and q.any_active[1] == 0:
      return
    local = wp.tid()
    if local >= cnt_rays:
      return
    if (st.flags[local] & 1) == 0:
      cb.ray0[local] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      return
    nray = q.dirs.shape[0]
    r = local - (local // nray) * nray
    _push_closest_ray(cb, local, st.origin[local], q.dirs[r], float(MJ_MAXVAL), _pack_wf(0, wp.static(CL_FLAG_UNCULLED)), -1)

  return relight_emit


@functools.cache
def make_relight_roots() -> wp.Kernel:
  """The first rays of a chunk of `RelightLaunch` rays (`cnt_samples * nray` from sample
  `first_sample`) the transport traces (`TransportRunner.trace_gi`): ray r of a sample from its
  probe along direction r in its row's world (`_relight_world`), both sides of every surface met;
  its key: seed 0, the ray's stream and its row. A launch without active rows or a row it skips
  (its key's row -1: nothing written) or an inactive probe: no ray (length -1)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def relight_roots(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.RelightLaunch,
    first_sample: int,
    cnt_samples: int,
    # Out:
    cb: ClosestBatch,
    key: wp.array1d[wp.vec3i],
  ):
    """Relight ray `tid`'s first ray and key (see `make_relight_roots`)."""
    local = wp.tid()
    nray = q.dirs.shape[0]
    if local >= cnt_samples * nray:
      return
    sample_local = local // nray
    r = local - sample_local * nray
    sample_idx = first_sample + sample_local
    cs = q.ncell * q.nsample
    row = sample_idx // cs
    rem = sample_idx - row * cs
    c = rem // q.nsample
    s = rem - c * q.nsample
    key[local] = wp.vec3i(0, (c * q.nsample + s) * nray + r, -1)
    cb.ray0[local] = wp.vec4(0.0, 0.0, 0.0, -1.0)
    if q.any_active.shape[0] > 0 and q.any_active[0] == 0 and q.any_active[1] == 0:
      return
    w = _relight_world(q, row)
    if w < 0:
      return
    key[local] = wp.vec3i(0, (c * q.nsample + s) * nray + r, row)
    vol = env.gi
    probe = q.samples[c, s]
    if vol.active[probe] == 0:
      return
    _push_closest_ray(
      cb, local, probe_position(vol, probe), q.dirs[r], float(MJ_MAXVAL), _pack_wf(w, wp.static(CL_FLAG_UNCULLED)), -1
    )

  return relight_roots


@functools.cache
def make_relight_shade_step() -> wp.Kernel:
  """Single scene-free GI relight shading kernel matching `gi.kernels.make_relight_sample`."""
  step_probe_ray = _make_probe_hit_stepper()

  @wp.kernel(**wf_kernel_options(max_registers=96))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def relight_shade_step(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.RelightLaunch,
    cb: ClosestBatch,
    out: OutputArrays,
    first_sample: int,
    cnt_samples: int,
    leaf_pass: int,
    # Out:
    st: ProbeChunkState,
    sq: ShadowBatch,
  ):
    """Shades one layer hit (its live graph leaf `leaf_pass`: `step_probe_ray`) for each active
    relight ray and queues direct-light shadows in `sq`."""
    if q.any_active.shape[0] > 0 and q.any_active[0] == 0 and q.any_active[1] == 0:
      return
    local = wp.tid()
    nray = q.dirs.shape[0]
    if local >= cnt_samples * nray:
      return
    sample_local = local // nray
    r = local - sample_local * nray
    sample_idx = first_sample + sample_local
    cs = q.ncell * q.nsample
    row = sample_idx // cs
    rem = sample_idx - row * cs
    c = rem // q.nsample
    s = rem - c * q.nsample
    w = _relight_world(q, row)
    if w < 0:
      return
    stream = (c * q.nsample + s) * nray + r
    step_probe_ray(geo, mats, lit, cams, env, cb, out, local, w, 0, q.dirs[r], q.spread, 0, stream, 0, leaf_pass, st, sq)

  return relight_shade_step


@functools.cache
def make_relight_reduce() -> wp.Kernel:
  """Reduces finished `RelightLaunch` ray radiances into 6 directional cosine-weighted sums."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def relight_reduce(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.RelightLaunch,
    sq: ShadowBatch,
    first_sample: int,
    cnt_samples: int,
  ):
    """Writes `q.sums[row, c, s * 6 + 0..5]` matching `gi.kernels.make_relight_sample`."""
    if q.any_active.shape[0] > 0 and q.any_active[0] == 0 and q.any_active[1] == 0:
      return
    sample_local = wp.tid()
    if sample_local >= cnt_samples:
      return
    sample_idx = first_sample + sample_local
    cs = q.ncell * q.nsample
    row = sample_idx // cs
    rem = sample_idx - row * cs
    c = rem // q.nsample
    s = rem - c * q.nsample
    w = _relight_world(q, row)
    if w < 0:
      return
    px = wp.vec3(0.0)
    nx = wp.vec3(0.0)
    py = wp.vec3(0.0)
    ny = wp.vec3(0.0)
    pz = wp.vec3(0.0)
    nz = wp.vec3(0.0)
    probe = q.samples[c, s]
    if env.gi.active[probe] != 0:
      nray = q.dirs.shape[0]
      ray_base = sample_local * nray
      for r in range(nray):
        radiance = sq.accum_hdr[ray_base + r]
        if not wp.isfinite(radiance):
          continue
        d = q.dirs[r]
        px += radiance * wp.max(d[0], 0.0)
        nx += radiance * wp.max(-d[0], 0.0)
        py += radiance * wp.max(d[1], 0.0)
        ny += radiance * wp.max(-d[1], 0.0)
        pz += radiance * wp.max(d[2], 0.0)
        nz += radiance * wp.max(-d[2], 0.0)
    out_row = row if q.fixed_world >= 0 else w
    at = s * 6
    q.sums[out_row, c, at] = px
    q.sums[out_row, c, at + 1] = nx
    q.sums[out_row, c, at + 2] = py
    q.sums[out_row, c, at + 3] = ny
    q.sums[out_row, c, at + 4] = pz
    q.sums[out_row, c, at + 5] = nz

  return relight_reduce


@functools.cache
def make_relight_base_emit() -> wp.Kernel:
  """Emits the unique static world-0 closest-hit rays once for all worlds."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def relight_base_emit(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.RelightLaunch,
    # Out:
    cb: ClosestBatch,
  ):
    """Writes one world-0 unculled probe ray per `(c, s, r)` into `cb` (shared across all rows)."""
    if q.any_active.shape[0] > 0 and q.any_active[0] == 0 and q.any_active[1] == 0:
      return
    b = wp.tid()
    nray = q.dirs.shape[0]
    base_samples = q.ncell * q.nsample
    if b >= base_samples * nray:
      return
    sample_idx = b // nray
    r = b - sample_idx * nray
    c = sample_idx // q.nsample
    s = sample_idx - c * q.nsample
    vol = env.gi
    probe = q.samples[c, s]
    if vol.active[probe] == 0:
      cb.ray0[b] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      return
    _push_closest_ray(
      cb, b, probe_position(vol, probe), q.dirs[r], float(MJ_MAXVAL), _pack_wf(0, wp.static(CL_FLAG_UNCULLED)), -1
    )

  return relight_base_emit


@functools.cache
def make_relight_base_shadows() -> wp.Kernel:  # noqa: C901 (shared relight base-shadow emission)
  """Emits shared world-0 shadow rays once per `(base_ray, light)` when light geometry is shared
  (the dispatch shares them only while every hit has at most one live graph leaf, whose surface
  does not read the camera: `WavefrontGiRays.relight_tracer`)."""
  f = WAVEFRONT_GI_FEATURES
  begin_hit = graph.make_begin_hit(f)
  leaf_surface = graph.make_leaf_surface(f)
  shading_lobes = material.lobes_of(f)

  @wp.kernel(**wf_kernel_options(max_registers=96))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def relight_base_shadows(  # noqa: C901 (shared relight base-shadow emission)
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.RelightLaunch,
    cb: ClosestBatch,
    out: OutputArrays,
    first: int,
    # Out:
    sq: ShadowBatch,
  ):
    """Queues world-0 shadow visibility rays of base rays `first + tid` into
    `sq.accum_direct[b * nlight + li]` (one launch over at most a node graph's scratch lanes)."""
    if q.any_active.shape[0] > 0 and q.any_active[0] == 0 and q.any_active[1] == 0:
      return
    b = first + wp.tid()
    nray = q.dirs.shape[0]
    base_samples = q.ncell * q.nsample
    if b >= base_samples * nray:
      return
    nlight = lit.nlight
    base_slot = b * nlight
    for li in range(nlight):
      sq.accum_direct[base_slot + li] = wp.vec3(0.0)
    sample_idx = b // nray
    r = b - sample_idx * nray
    c = sample_idx // q.nsample
    s = sample_idx - c * q.nsample
    vol = env.gi
    probe = q.samples[c, s]
    if vol.active[probe] == 0:
      return
    origin = probe_position(vol, probe)
    d = q.dirs[r]
    hit = decode_vis_hit(geo, mats, cb.vis, 0, b, origin, d)
    if hit.instance_id == -1 or gi_kernels.back_face(geo, hit, d):
      return
    point = origin + d * hit.dist
    lane = graph.lane_of(wp.int64(b), mats.graph_scratch)
    mat_id, _nleaf, gctx = begin_hit(
      geo, mats, cams, out, 0, hit, point, d, q.spread * hit.dist, 0, wp.static(graph.RAY_DIFFUSE), lane
    )
    _nlive, ordinal = graph.live_leaves(mats.graph, mat_id, lane, mats.graph_scratch)
    if ordinal < 0:
      return
    _leaf, _base, _w, surf, normal = leaf_surface(
      geo, mats, 0, hit, point, d, q.spread * hit.dist, mat_id, ordinal, gctx, lane, mats.graph_scratch
    )
    nov = wp.max(wp.dot(normal, -d), 1.0e-4)
    lobes = shading_lobes(env.dfg_lut, surf, nov)
    for li in range(nlight):
      light = punctual.fetch(lit, 0, li)
      if not light.cast_shadow:
        continue
      any_active = light.active
      if not any_active and lit.lights.shape[0] > 1:
        for rw in range(1, lit.lights.shape[0]):
          if lit.lights[rw, li].active:
            any_active = True
            break
      if not any_active:
        continue
      is_area = (lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and light.shape != wp.static(area_lights.SHAPE_NONE)
      can_back = lobes.thin_walled and lobes.subsurface_weight > 0.0
      if is_area:
        al = area_lights.area_of(light)
        front_ok = area_lights.above_horizon(al, point, normal)
        if not front_ok and (not can_back or not area_lights.above_horizon(al, point, -normal)):
          continue
      else:
        l_dir = (
          -light.dir
          if light.type == wp.static(punctual.LIGHT_DIRECTIONAL)
          else (light.pos - point)
        )
        nol = wp.dot(normal, l_dir)
        if not can_back and nol <= -lobes.wrap * wp.length(l_dir):
          continue
      sh_org, sh_n = _thin_shadow_origin_normal(lit, light, lobes, point, normal, surf.origin)
      _emit_light_shadows(
        geo,
        lit,
        sq,
        0,
        light,
        li,
        point,
        sh_n,
        sh_org,
        0,
        b,
        wp.vec3(1.0),
        base_slot + li,
        wp.static(SH_FLAG_DIRECT),
      )

  return relight_base_shadows


@functools.cache
def make_relight_shade_shared_ray() -> wp.Kernel:  # noqa: PLR0915 (inline Warp relight kernel)
  """1-thread-per-ray opaque relight shading reading shared world-0 hits `cb` and shared shadow vis
  `sq.accum_direct[b * nlight + li]`, writing `sq.accum_hdr[local]` (zero per-world OptiX rays): a
  hit on a node graph its one live leaf, weighted (`make_relight_base_shadows`)."""
  f = WAVEFRONT_GI_FEATURES
  begin_hit = graph.make_begin_hit(f)
  leaf_surface = graph.make_leaf_surface(f)
  shading_lobes = material.lobes_of(f)
  relative_emission = material.make_relative_emission(f)
  area_eval, cam_source = make_gi_light_evaluators()
  ctx_fn, unshadowed_fn = area_eval.context, area_eval.unshadowed
  cam_begin = cam_source.begin_for or cam_source.begin
  cam_light_of, cam_rem = cam_source.light_of, cam_source.remainder

  @wp.kernel(**wf_kernel_options(max_registers=96))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def relight_shade_shared_ray(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.RelightLaunch,
    cb: ClosestBatch,
    out: OutputArrays,
    first_sample: int,
    cnt_samples: int,
    # In / Out:
    sq: ShadowBatch,
  ):
    """Shades one ray `(row, c, s, r)` from shared base hits & shared shadow vis."""
    if q.any_active.shape[0] > 0 and q.any_active[0] == 0 and q.any_active[1] == 0:
      return
    local = wp.tid()
    nray = q.dirs.shape[0]
    if local >= cnt_samples * nray:
      return
    sample_local = local // nray
    r = local - sample_local * nray
    sample_idx = first_sample + sample_local
    cs = q.ncell * q.nsample
    row = sample_idx // cs
    rem = sample_idx - row * cs
    c = rem // q.nsample
    s = rem - c * q.nsample
    w = _relight_world(q, row)
    if w < 0:
      return
    sq.accum_hdr[local] = wp.vec3(0.0)
    vol = env.gi
    probe = q.samples[c, s]
    if vol.active[probe] == 0:
      return
    origin = probe_position(vol, probe)
    d = q.dirs[r]
    b = rem * nray + r
    p = env.params
    hit = decode_vis_hit(geo, mats, cb.vis, 0, b, origin, d)
    if hit.instance_id == -1:
      amb = env.ambient_radiance[table_row(w, env.ambient_radiance.shape[0])]
      if (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (p.rt.flags & wp.static(toggles.ENV_LIT)) != 0:
        amb = amb + env_radiance(env, p, w, d, q.spread)
      sq.accum_hdr[local] = amb
      return
    if gi_kernels.back_face(geo, hit, d):
      return
    point = origin + d * hit.dist
    lane = graph.lane_of(wp.int64(local), mats.graph_scratch)
    mat_id, _nleaf, gctx = begin_hit(
      geo, mats, cams, out, w, hit, point, d, q.spread * hit.dist, 0, wp.static(graph.RAY_DIFFUSE), lane
    )
    _nlive, ordinal = graph.live_leaves(mats.graph, mat_id, lane, mats.graph_scratch)
    if ordinal < 0:
      return
    _leaf, _base, w_leaf, surf, normal = leaf_surface(
      geo, mats, w, hit, point, d, q.spread * hit.dist, mat_id, ordinal, gctx, lane, mats.graph_scratch
    )
    if panel_light(mats, lit, w, hit.instance_id):
      surf.emissive = wp.vec3(0.0)
    view = -d
    nov = wp.max(wp.dot(normal, view), 1.0e-4)
    lobes = shading_lobes(env.dfg_lut, surf, nov)
    bounce = lobes.diffuse_color * (surf.occlusion * wp.static(probe_lib.BOUNCE_ENERGY)) * (1.0 - lobes.coat_albedo)
    rel = relative_emission(p.relative_emission, surf)
    emitted = emission_radiance(surf.emissive, exposure_at(env.exposure, w), rel)
    ctx = ctx_fn(lit, lobes, normal, view, nov)
    shadowed = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
    direct_sum = wp.vec3(0.0)
    nlight = lit.nlight
    slots, first_li, last_li, rest = cam_begin(geo, lit, w, point, normal, surf.instance_id)  # pyrefly: ignore[bad-argument-count]
    for j in range(first_li, last_li):
      li = cam_light_of(lit, slots, j)
      light = punctual.fetch(lit, w, li)
      c_lit, caster = unshadowed_fn(lit, light, lobes, ctx, point, normal, view, nov)
      if wp.length_sq(c_lit) > 0.0:
        if shadowed and caster:
          direct_sum += wp.cw_mul(c_lit, sq.accum_direct[b * nlight + li])
        else:
          direct_sum += c_lit
    direct_sum += cam_rem(rest, lobes)
    e = gi_lib.irradiance(vol, w, point, surf.ambient_normal, surf.outward)
    sq.accum_hdr[local] = (direct_sum + emitted + wp.cw_mul(bounce, wp.vec3(e[0], e[1], e[2]))) * w_leaf

  return relight_shade_shared_ray


@functools.cache
def make_relight_shade_from_base() -> wp.Kernel:  # noqa: C901, PLR0915 (inline Warp relight kernel)
  """Shades one chunk of opaque relight rays from shared world-0 hits `cb` and queues shadows: a
  hit on a node graph one live leaf, weighted, per leaf pass (pass 0 first: it starts the ray's
  sum, the sky and back faces; the later ones add)."""
  f = WAVEFRONT_GI_FEATURES
  begin_hit = graph.make_begin_hit(f)
  leaf_surface = graph.make_leaf_surface(f)
  shading_lobes = material.lobes_of(f)
  relative_emission = material.make_relative_emission(f)
  area_eval, cam_source = make_gi_light_evaluators()
  ctx_fn, unshadowed_fn = area_eval.context, area_eval.unshadowed
  cam_begin = cam_source.begin_for or cam_source.begin
  cam_light_of, cam_rem = cam_source.light_of, cam_source.remainder
  gi_est = sources._make_estimate(has_spot=True, bound=f.bound)
  gi_ies_est = sources._make_ies_estimate(has_spot=True, bound=f.bound)

  @wp.kernel(**wf_kernel_options(max_registers=96))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def relight_shade_from_base(  # noqa: C901, PLR0915 (inline Warp relight kernel with LightBVH RIS)
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    q: gi_kernels.RelightLaunch,
    cb: ClosestBatch,
    out: OutputArrays,
    first_sample: int,
    cnt_samples: int,
    leaf_pass: int,
    # Out:
    sq: ShadowBatch,
  ):
    """Reads shared base hit `cb.vis[b]`, shades world `w`, and queues per-world shadows in `sq`."""
    if q.any_active.shape[0] > 0 and q.any_active[0] == 0 and q.any_active[1] == 0:
      return
    local = wp.tid()
    nray = q.dirs.shape[0]
    if local >= cnt_samples * nray:
      return
    sample_local = local // nray
    r = local - sample_local * nray
    sample_idx = first_sample + sample_local
    cs = q.ncell * q.nsample
    row = sample_idx // cs
    rem = sample_idx - row * cs
    c = rem // q.nsample
    s = rem - c * q.nsample
    w = _relight_world(q, row)
    if w < 0:
      return
    later = leaf_pass > 0
    if not later:
      sq.accum_hdr[local] = wp.vec3(0.0)
    vol = env.gi
    probe = q.samples[c, s]
    if vol.active[probe] == 0:
      return
    origin = probe_position(vol, probe)
    d = q.dirs[r]
    b = rem * nray + r
    p = env.params
    hit = decode_vis_hit(geo, mats, cb.vis, 0, b, origin, d)
    if hit.instance_id == -1:
      if not later:
        amb = env.ambient_radiance[table_row(w, env.ambient_radiance.shape[0])]
        if (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (p.rt.flags & wp.static(toggles.ENV_LIT)) != 0:
          amb = amb + env_radiance(env, p, w, d, q.spread)
        sq.accum_hdr[local] = amb
      return
    if gi_kernels.back_face(geo, hit, d):
      return
    point = origin + d * hit.dist
    lane = graph.lane_of(wp.int64(local), mats.graph_scratch)
    mat_id, _nleaf, gctx = begin_hit(
      geo, mats, cams, out, w, hit, point, d, q.spread * hit.dist, 0, wp.static(graph.RAY_DIFFUSE), lane
    )
    nlive, ordinal = graph.live_leaves(mats.graph, mat_id, lane, mats.graph_scratch)
    if nlive > 1:
      ordinal = graph.live_leaf(mats.graph, mat_id, leaf_pass, lane, mats.graph_scratch)
    if ordinal < 0 or (later and nlive <= 1):
      return
    _leaf, _base, w_leaf, surf, normal = leaf_surface(
      geo, mats, w, hit, point, d, q.spread * hit.dist, mat_id, ordinal, gctx, lane, mats.graph_scratch
    )
    if panel_light(mats, lit, w, hit.instance_id):
      surf.emissive = wp.vec3(0.0)
    view = -d
    nov = wp.max(wp.dot(normal, view), 1.0e-4)
    lobes = shading_lobes(env.dfg_lut, surf, nov)
    bounce = lobes.diffuse_color * (surf.occlusion * wp.static(probe_lib.BOUNCE_ENERGY)) * (1.0 - lobes.coat_albedo)
    rel = relative_emission(p.relative_emission, surf)
    emitted = emission_radiance(surf.emissive, exposure_at(env.exposure, w), rel)
    ctx = ctx_fn(lit, lobes, normal, view, nov)
    shadowed = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
    direct_imm = wp.vec3(0.0)
    use_bvh_ris = (
      shadowed
      and lit.extras.shape[0] > 0
      and lit.extras[0].bvh_active != 0
      and lit.nlight > wp.static(bvh_lib.LIGHT_BVH_MIN_LIGHTS)
    )
    if use_bvh_ris:
      extras = lit.extras[0]
      profiled = (lit.bits & wp.static(toggles.CLASS_IES)) != 0
      for di in range(extras.bvh_ndir):
        li = extras.bvh_dir_lights[di]
        light = punctual.fetch(lit, w, li)
        c_lit, caster = unshadowed_fn(lit, light, lobes, ctx, point, normal, view, nov)
        if caster and wp.length_sq(c_lit) > 0.0:
          sh_org, sh_n = _thin_shadow_origin_normal(lit, light, lobes, point, normal, surf.origin)
          _emit_light_shadows(geo, lit, sq, w, light, li, point, sh_n, sh_org, 0, b, c_lit * w_leaf, local, 0)
        else:
          direct_imm += c_lit
      if extras.bvh_nnode > 0:
        rng = wp.rand_init(0x517CC1B7, b)
        inv_s = wp.static(1.0 / float(GI_BVH_RIS_SAMPLES))
        inv_m = wp.static(1.0 / float(GI_BVH_RIS_CANDIDATES))
        for _s_idx in range(wp.static(GI_BVH_RIS_SAMPLES)):
          res = bvh_lib.reservoir_empty()
          for m_idx in range(wp.static(GI_BVH_RIS_CANDIDATES)):
            u_draw = (float(m_idx) + wp.randf(rng)) * inv_m
            cand_li, pmf = bvh_lib.sample_bvh_light(extras, point, normal, u_draw)
            u_sel = wp.randf(rng)
            if cand_li >= 0 and pmf > 0.0 and bvh_lib.light_linked(extras, cand_li, surf.instance_id):
              if profiled:
                _rk, est_e = gi_ies_est(lit, w, cand_li, point, normal)
              else:
                _rk, est_e = gi_est(lit, w, cand_li, point, normal)
              target_hat = grading_color.luminance(est_e)
              w_ris = target_hat / pmf if target_hat > 0.0 else 0.0
              res = bvh_lib.reservoir_update(res, cand_li, target_hat, est_e, w_ris, u_sel)
            else:
              res = bvh_lib.reservoir_update(res, -1, 0.0, wp.vec3(0.0), 0.0, u_sel)
          win_li = res.light
          win_w = bvh_lib.reservoir_weight(res) * inv_s
          if win_li >= 0 and win_w > 0.0:
            light = punctual.fetch(lit, w, win_li)
            c_lit, caster = unshadowed_fn(lit, light, lobes, ctx, point, normal, view, nov)
            c_lit = c_lit * win_w
            if caster and wp.length_sq(c_lit) > 0.0:
              sh_org, sh_n = _thin_shadow_origin_normal(lit, light, lobes, point, normal, surf.origin)
              _emit_light_shadows(geo, lit, sq, w, light, win_li, point, sh_n, sh_org, 0, b, c_lit * w_leaf, local, 0)
            else:
              direct_imm += c_lit
    else:
      slots, first_li, last_li, rest = cam_begin(geo, lit, w, point, normal, surf.instance_id)  # pyrefly: ignore[bad-argument-count]
      for j in range(first_li, last_li):
        li = cam_light_of(lit, slots, j)
        light = punctual.fetch(lit, w, li)
        c_lit, caster = unshadowed_fn(lit, light, lobes, ctx, point, normal, view, nov)
        if shadowed and caster and wp.length_sq(c_lit) > 0.0:
          sh_org, sh_n = _thin_shadow_origin_normal(lit, light, lobes, point, normal, surf.origin)
          _emit_light_shadows(geo, lit, sq, w, light, li, point, sh_n, sh_org, 0, b, c_lit * w_leaf, local, 0)
        else:
          direct_imm += c_lit
      direct_imm += cam_rem(rest, lobes)
    e = gi_lib.irradiance(vol, w, point, surf.ambient_normal, surf.outward)
    sq.accum_hdr[local] = sq.accum_hdr[local] + (direct_imm + emitted + wp.cw_mul(bounce, wp.vec3(e[0], e[1], e[2]))) * w_leaf

  return relight_shade_from_base


# ---------------------------------------------------------------------------
# Wavefront Linear Light-Group Basis GI (`BasisVolume.bake` via `ThinTracer`)
# ---------------------------------------------------------------------------


@wp.struct
class BasisChunkState:
  """Per-ray state across glass pass-through for one chunk of `BasisTraceLaunch` rays."""

  origin: wp.array1d[wp.vec3]
  travelled: wp.array1d[wp.float32]
  glass_tint: wp.array1d[wp.vec3]
  flags: wp.array1d[wp.int32]  # bit 0: active


@wp.func
def basis_light(
  # Model:
  lit: Lights,
  # In:
  world: int,
  li: int,
  group_of: wp.array1d[wp.int32],
  group_is_unit: wp.array1d[wp.int32],
  nbasis: int,
) -> tuple[int, punctual.Light]:
  """Light `li` of world `world` as a basis bake lights it: its group (-1: none, or the light is
  off in an aggregated group) and the light, a single light's group's on at unit white, intensity 1,
  without its auto-range and with its area radiance of that (`assign_basis_groups`)."""
  g = int(-1)
  if li < group_of.shape[0]:
    g = group_of[li]
  if g >= nbasis:
    g = -1
  light = punctual.fetch(lit, world, li)
  if g < 0:
    return g, light
  if group_is_unit[g] != 0:
    light.active = True
    light.color = wp.vec3(1.0, 1.0, 1.0)
    light.intensity = 1.0
    light.color_intensity = wp.vec3(1.0, 1.0, 1.0)
    # Clear stale frame-0 auto-range so dim/dark frame-0 lights do not clip when raised later.
    light.range = 0.0
    light.inv_range_sq = 0.0
    if light.shape != wp.static(area_lights.SHAPE_NONE):
      light.radiance = light_pack.area_radiance(light.shape, light.radius, light.half, wp.vec3(1.0, 1.0, 1.0), 1.0)
  elif not light.active:
    g = -1
  return g, light


@functools.cache
def make_basis_init() -> wp.Kernel:
  """Initializes one chunk of `BasisTraceLaunch` rays into `BasisChunkState` + `ShadowBatch`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def basis_init(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_basis.BasisTraceLaunch,
    first_unit: int,
    count: int,
    # Out:
    st: BasisChunkState,
    sq: ShadowBatch,
  ):
    """Clears basis outputs and seeds active probe origins for chunk slot `tid` (none, and no
    output written, while the launch's gate is 0)."""
    local = wp.tid()
    if local >= count:
      return
    if q.gate[0] == 0:
      st.flags[local] = 0
      return
    unit = first_unit + local
    r = unit // q.nprobe
    probe = q.first + (unit - r * q.nprobe)
    vol = env.gi
    for k in range(q.nbasis):
      q.basis_fixed[k, probe, r] = wp.vec3(0.0)
      sq.accum_hdr[local * q.nbasis + k] = wp.vec3(0.0)
    q.ray_sky[probe, r] = 0.0
    q.ray_dist[probe, r] = wp.static(MISS_DISTANCE)
    q.hits.at[probe, r] = -1.0
    q.hits.fixed[probe, r] = wp.vec3(0.0)
    q.hits.weight[probe, r] = wp.vec3h(wp.float16(0.0), wp.float16(0.0), wp.float16(0.0))
    q.hits.normals[probe, r] = wp.vec2ui(wp.uint32(0), wp.uint32(0))
    st.travelled[local] = 0.0
    st.glass_tint[local] = wp.vec3(1.0)
    if vol.active[probe] == 0:
      st.flags[local] = 0
      return
    st.origin[local] = probe_position(vol, probe)
    st.flags[local] = 1

  return basis_init


@functools.cache
def make_basis_state_init() -> wp.Kernel:
  """Seeds one chunk of `BasisTraceLaunch` rays' `BasisChunkState` (the launch's outputs kept: a
  bounce traced again, `make_basis_bounce_step`)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def basis_state_init(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_basis.BasisTraceLaunch,
    first_unit: int,
    count: int,
    # Out:
    st: BasisChunkState,
  ):
    """Seeds active probe origins for chunk slot `tid` (none while the launch's gate is 0)."""
    local = wp.tid()
    if local >= count:
      return
    if q.gate[0] == 0:
      st.flags[local] = 0
      return
    unit = first_unit + local
    r = unit // q.nprobe
    probe = q.first + (unit - r * q.nprobe)
    vol = env.gi
    st.travelled[local] = 0.0
    st.glass_tint[local] = wp.vec3(1.0)
    if vol.active[probe] == 0:
      st.flags[local] = 0
      return
    st.origin[local] = probe_position(vol, probe)
    st.flags[local] = 1

  return basis_state_init


@functools.cache
def make_basis_emit() -> wp.Kernel:
  """Emits active `BasisChunkState` rays into `ClosestBatch` (world 0, unculled)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def basis_emit(
    # In:
    q: gi_basis.BasisTraceLaunch,
    st: BasisChunkState,
    first_unit: int,
    count: int,
    # Out:
    cb: ClosestBatch,
  ):
    """Writes active basis probe rays to `cb` (inactive slots get `max_dist = -1.0`)."""
    local = wp.tid()
    if local >= count:
      return
    if (st.flags[local] & 1) == 0:
      cb.ray0[local] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      return
    unit = first_unit + local
    r = unit // q.nprobe
    _push_closest_ray(cb, local, st.origin[local], q.dirs[r], float(MJ_MAXVAL), _pack_wf(0, wp.static(CL_FLAG_UNCULLED)), -1)

  return basis_emit


@functools.cache
def make_basis_roots() -> wp.Kernel:
  """The first rays of a chunk of `BasisTraceLaunch` rays the transport traces (`TransportRunner.
  trace_gi`), its first trace or a later bounce: unit `first_unit + tid` (ray r = unit // nprobe
  of probe `first + unit % nprobe`) from its probe along direction r in world 0, both sides of
  every surface met; its key: the ray's seed (`probe * nray + r`; a light's shadow rays stream
  its row), stream 0 and page 0. A closed gate (its key's page -1: nothing written) or an
  inactive probe: no ray (length -1)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def basis_roots(
    # Model:
    env: EnvironmentArrays,
    # In:
    q: gi_basis.BasisTraceLaunch,
    first_unit: int,
    count: int,
    # Out:
    cb: ClosestBatch,
    key: wp.array1d[wp.vec3i],
  ):
    """Basis ray `first_unit + tid`'s first ray and key (see `make_basis_roots`)."""
    local = wp.tid()
    if local >= count:
      return
    unit = first_unit + local
    r = unit // q.nprobe
    probe = q.first + (unit - r * q.nprobe)
    key[local] = wp.vec3i(probe * q.nray + r, 0, wp.where(q.gate[0] == 0, -1, 0))
    if q.gate[0] == 0 or env.gi.active[probe] == 0:
      cb.ray0[local] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      return
    _push_closest_ray(
      cb, local, probe_position(env.gi, probe), q.dirs[r], float(MJ_MAXVAL), _pack_wf(0, wp.static(CL_FLAG_UNCULLED)), -1
    )

  return basis_roots


@functools.cache
def make_basis_shade_step() -> wp.Kernel:  # noqa: C901, PLR0915
  """Scene-free Wavefront shading kernel matching `probe.basis_trace_kernel`: a hit on a node graph
  one live leaf, weighted, per leaf pass (the later passes first, adding their leaf's light; pass 0
  then places the hit, the sky, back faces and glass, and ends the ray)."""
  f = WAVEFRONT_GI_FEATURES
  begin_hit = graph.make_begin_hit(f)
  leaf_surface = graph.make_leaf_surface(f)
  shading_lobes = material.lobes_of(f)
  relative_emission = material.make_relative_emission(f)
  area_eval, _ = make_gi_light_evaluators()
  ctx_fn, unshadowed_fn = area_eval.context, area_eval.unshadowed

  @wp.func
  def _basis_eval_surface(
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    worldid: int,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: float,
    mat_id: int,
    ordinal: int,
    gctx: graph.ShadingPoint,
    lane: int,
  ) -> tuple[float, material.Surface, wp.vec3]:
    _leaf, _base, w, surf, normal = leaf_surface(
      geo, mats, worldid, hit, point, direction, footprint, mat_id, ordinal, gctx, lane, mats.graph_scratch
    )
    return w, surf, normal

  @wp.func
  def _basis_unshadowed(
    lit: Lights,
    light: punctual.Light,
    lobes: material.Lobes,
    ctx: ltc.Frame,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
  ) -> tuple[wp.vec3, bool]:
    return unshadowed_fn(lit, light, lobes, ctx, point, normal, view, nov)

  @wp.kernel(**wf_kernel_options(max_registers=96))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def basis_shade_step(  # noqa: C901, PLR0915
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    q: gi_basis.BasisTraceLaunch,
    cb: ClosestBatch,
    out: OutputArrays,
    first_unit: int,
    count: int,
    final_step: int,
    leaf_pass: int,
    # Out:
    st: BasisChunkState,
    sq: ShadowBatch,
  ):
    """Steps active basis rays past glass or shades hits (their live graph leaf `leaf_pass`, world
    0's render camera 0) and queues per-group shadows in `sq`."""
    local = wp.tid()
    if local >= count:
      return
    if (st.flags[local] & 1) == 0:
      return
    later = leaf_pass > 0
    unit = first_unit + local
    r = unit // q.nprobe
    probe = q.first + (unit - r * q.nprobe)
    org = st.origin[local]
    direction = q.dirs[r]
    glass_tint = st.glass_tint[local]
    hit = decode_vis_hit(geo, mats, cb.vis, 0, local, org, direction)

    if (
      final_step == 0
      and hit.instance_id >= 0
      and hit.instance_id < geo.instance_shadow_transmit.shape[0]
    ):
      tr = geo.instance_shadow_transmit[hit.instance_id]
      if tr[0] > 0.0 or tr[1] > 0.0 or tr[2] > 0.0:
        if later:
          return
        if wp.dot(hit.normal, direction) <= 0.0:
          st.glass_tint[local] = wp.cw_mul(glass_tint, tr)
        st.travelled[local] = st.travelled[local] + hit.dist
        hit_p = org + direction * hit.dist
        st.origin[local] = hit_p + direction * ray_offset(hit_p, offset_floor(geo, hit.instance_id))
        return

    if hit.instance_id == -1:
      if later:
        return
      st.flags[local] = 0
      amb = env.ambient_radiance[table_row(0, env.ambient_radiance.shape[0])]
      emissive_g = q.sky_group + 1
      if emissive_g < q.nbasis:
        q.basis_fixed[emissive_g, probe, r] = wp.cw_mul(amb, glass_tint)
      else:
        q.basis_fixed[q.sky_group, probe, r] = wp.cw_mul(amb, glass_tint)
      sky_col = wp.vec3(0.0)
      if (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (env.params.rt.flags & wp.static(toggles.ENV_LIT)) != 0:
        sky_col = env_radiance(env, env.params, 0, direction, q.spread)
      if emissive_g < q.nbasis:
        q.basis_fixed[q.sky_group, probe, r] = wp.cw_mul(sky_col, glass_tint)
      else:
        q.basis_fixed[q.sky_group, probe, r] = q.basis_fixed[q.sky_group, probe, r] + wp.cw_mul(sky_col, glass_tint)
      q.ray_sky[probe, r] = (glass_tint[0] + glass_tint[1] + glass_tint[2]) * wp.static(1.0 / 3.0)
      return

    total_t = st.travelled[local] + hit.dist
    if gi_kernels.back_face(geo, hit, direction):
      if not later:
        st.flags[local] = 0
        q.ray_dist[probe, r] = total_t * wp.static(gi_kernels.BACKFACE_DISTANCE)
      return

    view = -direction
    point = org + direction * hit.dist
    footprint = total_t * q.spread
    lane = graph.lane_of(wp.int64(local), mats.graph_scratch)
    mat_id, _nleaf, gctx = begin_hit(
      geo, mats, cams, out, 0, hit, point, direction, footprint, 0, wp.static(graph.RAY_DIFFUSE), lane
    )
    nlive, ordinal = graph.live_leaves(mats.graph, mat_id, lane, mats.graph_scratch)
    if nlive > 1:
      ordinal = graph.live_leaf(mats.graph, mat_id, leaf_pass, lane, mats.graph_scratch)
    if later and (nlive <= 1 or ordinal < 0):
      return
    w_leaf, surf, normal = _basis_eval_surface(
      geo, mats, 0, hit, point, direction, footprint, mat_id, wp.max(ordinal, 0), gctx, lane
    )
    if ordinal < 0:
      w_leaf = 0.0
    leaf_tint = glass_tint * w_leaf
    if wp.dot(normal, view) < 0.0:
      normal = -normal
    nov = wp.max(wp.dot(normal, view), 1.0e-4)
    lobes = shading_lobes(env.dfg_lut, surf, nov)
    if not later:
      st.flags[local] = 0
      q.ray_dist[probe, r] = total_t
      # The bounce's hit (`RayHits`: one normal pair; a bake whose rays reach several live leaves
      # traces its later bounces again, `GiRays.retraces_bounces`).
      bounce = wp.cw_mul(lobes.diffuse_color, leaf_tint) * (surf.occlusion * wp.static(probe_lib.BOUNCE_ENERGY))
      bounce = bounce * (1.0 - lobes.coat_albedo)
      q.hits.at[probe, r] = total_t
      q.hits.weight[probe, r] = wp.vec3h(wp.float16(bounce[0]), wp.float16(bounce[1]), wp.float16(bounce[2]))
      q.hits.normals[probe, r] = wp.vec2ui(pack_unit(surf.ambient_normal), pack_unit(surf.outward))
    if panel_light(mats, lit, 0, hit.instance_id):
      surf.emissive = wp.vec3(0.0)
    relative = relative_emission(env.params.relative_emission, surf)
    emis = wp.cw_mul(emission_radiance(surf.emissive, exposure_at(env.exposure, 0), relative), leaf_tint)
    emissive_g = q.sky_group + 1
    if emissive_g < q.nbasis:
      q.basis_fixed[emissive_g, probe, r] = q.basis_fixed[emissive_g, probe, r] + emis
    else:
      q.basis_fixed[q.sky_group, probe, r] = q.basis_fixed[q.sky_group, probe, r] + emis

    ctx = ctx_fn(lit, lobes, normal, view, nov)
    shadowed = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
    nlight = wp.min(lit.nlight, q.group_of.shape[0])
    seed = probe * q.nray + r
    for li in range(nlight):
      g, light = basis_light(lit, 0, li, q.group_of, q.group_is_unit, q.nbasis)
      if g < 0:
        continue
      c, caster = _basis_unshadowed(lit, light, lobes, ctx, point, normal, view, nov)
      w_c = wp.cw_mul(c, leaf_tint)
      if wp.length_sq(w_c) <= 0.0:
        continue
      if shadowed and caster:
        sh_org, sh_n = _thin_shadow_origin_normal(lit, light, lobes, point, normal, surf.origin)
        _emit_light_shadows(
          geo, lit, sq, 0, light, li, point, sh_n, sh_org, seed, li, w_c, local * q.nbasis + g, 0
        )
      else:
        q.basis_fixed[g, probe, r] = q.basis_fixed[g, probe, r] + w_c

  return basis_shade_step


@functools.cache
def make_basis_bounce_step() -> wp.Kernel:
  """One later bounce of the basis bake traced again (`GiRays.retraces_bounces`): steps the rays
  past glass as `basis_shade_step` does and at each hit adds every live graph leaf's weighted
  bounce times each group's basis cube to `indirect[k, probe, r]` (in the group's scale, as
  `basis.bounce_basis_hits` reads it)."""
  f = WAVEFRONT_GI_FEATURES
  begin_hit = graph.make_begin_hit(f)
  leaf_surface = graph.make_leaf_surface(f)
  shading_lobes = material.lobes_of(f)

  @wp.kernel(**wf_kernel_options(max_registers=96))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def basis_bounce_step(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    q: gi_basis.BasisTraceLaunch,
    cube: Cube,
    vol_scale: float,
    cb: ClosestBatch,
    out: OutputArrays,
    first_unit: int,
    count: int,
    final_step: int,
    # Out:
    st: BasisChunkState,
    indirect: wp.array3d[wp.vec3],
  ):
    """Steps active basis rays past glass or adds their hit's bounce to `indirect`."""
    local = wp.tid()
    if local >= count:
      return
    if (st.flags[local] & 1) == 0:
      return
    unit = first_unit + local
    r = unit // q.nprobe
    probe = q.first + (unit - r * q.nprobe)
    org = st.origin[local]
    direction = q.dirs[r]
    glass_tint = st.glass_tint[local]
    hit = decode_vis_hit(geo, mats, cb.vis, 0, local, org, direction)
    if final_step == 0 and hit.instance_id >= 0 and hit.instance_id < geo.instance_shadow_transmit.shape[0]:
      tr = geo.instance_shadow_transmit[hit.instance_id]
      if tr[0] > 0.0 or tr[1] > 0.0 or tr[2] > 0.0:
        if wp.dot(hit.normal, direction) <= 0.0:
          st.glass_tint[local] = wp.cw_mul(glass_tint, tr)
        st.travelled[local] = st.travelled[local] + hit.dist
        hit_p = org + direction * hit.dist
        st.origin[local] = hit_p + direction * ray_offset(hit_p, offset_floor(geo, hit.instance_id))
        return
    st.flags[local] = 0
    if hit.instance_id == -1 or gi_kernels.back_face(geo, hit, direction):
      return
    view = -direction
    point = org + direction * hit.dist
    footprint = (st.travelled[local] + hit.dist) * q.spread
    lane = graph.lane_of(wp.int64(local), mats.graph_scratch)
    mat_id, nleaf, gctx = begin_hit(
      geo, mats, cams, out, 0, hit, point, direction, footprint, 0, wp.static(graph.RAY_DIFFUSE), lane
    )
    for ordinal in range(nleaf):
      _leaf, _base, w, surf, normal = leaf_surface(
        geo, mats, 0, hit, point, direction, footprint, mat_id, ordinal, gctx, lane, mats.graph_scratch
      )
      if w <= 0.0:
        continue
      if wp.dot(normal, view) < 0.0:
        normal = -normal
      lobes = shading_lobes(env.dfg_lut, surf, wp.max(wp.dot(normal, view), 1.0e-4))
      bounce = wp.cw_mul(lobes.diffuse_color, glass_tint * w) * (surf.occlusion * wp.static(probe_lib.BOUNCE_ENERGY))
      bounce = bounce * (1.0 - lobes.coat_albedo)
      for k in range(q.nbasis):
        e = cube_lib.ambient(cube, k, point, surf.ambient_normal, surf.outward)
        inv = 1.0 / wp.where(q.group_is_unit[k] != 0, 1.0, vol_scale)
        indirect[k, probe, r] = indirect[k, probe, r] + wp.cw_mul(bounce, wp.vec3(e[0], e[1], e[2]) * inv)

  return basis_bounce_step


@functools.cache
def make_basis_scatter() -> wp.Kernel:
  """Adds shadowed basis radiances from `sq.accum_hdr` into `q.basis_fixed` and clears them (the
  batch's next leaf pass starts from zero)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def basis_scatter(
    # In:
    q: gi_basis.BasisTraceLaunch,
    sq: ShadowBatch,
    first_unit: int,
    count: int,
  ):
    """Accumulates `sq.accum_hdr[local * q.nbasis + k]` into `q.basis_fixed[k, probe, r]`."""
    local = wp.tid()
    if local >= count:
      return
    unit = first_unit + local
    r = unit // q.nprobe
    probe = q.first + (unit - r * q.nprobe)
    base = local * q.nbasis
    for k in range(q.nbasis):
      val = sq.accum_hdr[base + k]
      if wp.length_sq(val) > 0.0:
        q.basis_fixed[k, probe, r] = q.basis_fixed[k, probe, r] + val
        sq.accum_hdr[base + k] = wp.vec3(0.0)

  return basis_scatter


