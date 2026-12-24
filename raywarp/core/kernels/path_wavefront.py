"""Path events on the software transport's compacted state and fixed root lanes."""

from __future__ import annotations

import functools
import math
from dataclasses import replace
from typing import Final, NamedTuple

import warp as wp

from raywarp._base.types import RayVisibility
from raywarp.core.kernels import medium, path_camera, path_lights, path_rng, path_world
from raywarp.core.kernels import path_bsdf as bsdf
from raywarp.core.kernels import transport as t
from raywarp.core.kernels.abi.output_layout import OUT_ALBEDO, OUT_ALPHA, OUT_NORMAL, put3
from raywarp.core.kernels.abi.rays import SHADOW_RAY, Hit, SoftwareFields, offset_floor, ray_offset
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays, u32s
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import store_hdr, write_display
from raywarp.core.kernels.generic import concrete, device_generic
from raywarp.core.kernels.wf_common import (
  CL_FLAG_UNCULLED,
  CL_KIND_SHIFT,
  EV_BASE,
  EV_TOTAL,
  EV_VALID,
  START_CAMERA,
  START_DEPTH,
  START_FOOTPRINT,
  START_SPREAD,
  WORLD_MASK,
  WavefrontChunk,
  WavefrontGeo,
  _pack_wf,
  _store_bounded_slot,
  _window_slot,
  decode_vis_hit_raw,
  kind_flags,
  load_vis_raw,
  slot_direction,
  slot_light,
  wf_kernel_options,
)
from raywarp.core.post.grading.transform import make_display
from raywarp.core.shade.environment import background as background_lib
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.materials import brdf, evaluate, graph
from raywarp.core.shade.materials.material import LayeredMaterials, Surface
from raywarp.core.trace.accel import query
from raywarp.core.trace.rays import camera
from raywarp.scene.model.shader_graph import CODE_MODE, CODE_OP, CODE_PARAM, ROOT_CODE, ROOT_NCODE, Op

# Wavefront state columns reused in this integrator. Slots move at compaction, root lanes do not.
BOUNCE: Final = t.S_EVENT
DIFFUSE: Final = t.S_NEXT_LEAF
GLOSSY: Final = t.S_REFLECT
TRANSMIT: Final = t.S_NEXT_EVENT
VOLUME: Final = t.S_SCATTER
TRANSPARENT: Final = t.S_LAYERS
PREV_OBJECT: Final = t.S_CHANNEL
RAY_BITS: Final = int(RayVisibility.ALL)
SINGULAR: Final = 1 << 6
BACKGROUND: Final = 1 << 7
PASSED_TRANSPARENT: Final = 1 << 8
DIFFUSE_TRANSMISSION: Final = 1 << 9
LAST_LIGHT: Final = t.S_SPLIT
EVENT_STRIDE: Final = 16
CAMERA_DIMENSIONS: Final = 4


@wp.struct
class Options:
  max_bounces: int
  diffuse_bounces: int
  glossy_bounces: int
  transmission_bounces: int
  volume_bounces: int
  transparent_max_bounces: int
  min_light_bounces: int
  min_transparent_bounces: int
  sample_clamp_direct: float
  sample_clamp_indirect: float
  caustics_reflective: bool
  caustics_refractive: bool
  blur_glossy: float
  film_transparent: bool
  film_transparent_glass: bool
  film_transparent_roughness: float
  use_pixel_jitter: bool
  film_exposure: float
  denoising_pass_follow_reflections: bool
  denoising_pass_use_albedo_roughness_weighting: bool
  filter_table: wp.array1d[float]
  closure_tables: wp.array1d[float]
  material_kind: wp.array1d[int]
  multiscatter: wp.array1d[wp.uint8]
  world_distribution: path_world.Distribution
  light_visibility: wp.array2d[int]
  sampler: path_rng.Sampler


@wp.struct
class Sample:
  color: wp.vec3
  normal: wp.vec3
  albedo: wp.vec3
  alpha: float
  feature_beta: wp.vec3


@wp.struct
class Lobes:
  diffuse: wp.vec3
  glossy: wp.vec3
  transmission: wp.vec3


@wp.struct
class LightPasses:
  direct: Lobes
  indirect: Lobes
  other: wp.vec3


@wp.struct
class PathParts:
  film: LightPasses
  initial_ratio: Lobes
  has_initial: bool


@wp.struct
class Continuation:
  valid: bool
  origin: wp.vec3
  direction: wp.vec3
  beta: wp.vec3
  spread: float
  width: float
  remaining: float
  travelled: float
  spawn: float
  pdf: float
  ray: int
  column: int
  split: int
  receiver: int
  last_light: int
  stack_size: int
  shadow_value: wp.vec3
  shadow_basis: Lobes


@wp.struct
class Batch:
  opts: Options
  pending: wp.array1d[Continuation]
  roots: wp.array1d[Sample]
  results: wp.array1d[Sample]
  sum: wp.array1d[Sample]
  stats: wp.array1d[wp.int64]
  round_index: wp.array1d[int]
  lane_parts: wp.array1d[PathParts]
  result_parts: wp.array1d[LightPasses]
  film_parts: wp.array2d[LightPasses]


@wp.struct
class Vertex:
  hit: Hit
  point: wp.vec3
  wi: wp.vec3
  ng: wp.vec3
  backside: bool
  width: float
  mat_id: int
  nleaf: int
  glane: int
  shader: graph.ShadingPoint
  shell: int
  world: int
  include_reflect: bool
  include_transmit: bool
  min_alpha: float


@wp.struct
class Leaf:
  surf: Surface
  optic: evaluate.Optics
  weight: float
  normal: wp.vec3
  row: int
  graph_row: int


@wp.func
def sample_state(lay: t.TransportLayout, k: int) -> tuple[int, int, int]:
  return (
    t.get_i(lay, lay.in_base, t.S_KEY_LO, k),
    t.get_i(lay, lay.in_base, t.S_KEY_HI, k),
    wp.static(CAMERA_DIMENSIONS) + t.get_i(lay, lay.in_base, t.S_RNG, k) * wp.static(EVENT_STRIDE),
  )


@wp.func
def random(lay: t.TransportLayout, k: int, dimension: int) -> float:
  key, sample, first = sample_state(lay, k)
  return path_rng.pcg(key, sample, first + dimension)


@wp.func
def graph_kind(kind: int) -> int:
  r = kind & wp.static(RAY_BITS)
  glossy = wp.static(graph.RAY_GLOSSY) | wp.where((kind & wp.static(SINGULAR)) != 0, wp.static(graph.RAY_SINGULAR), 0)
  if r == wp.static(int(RayVisibility.CAMERA)):
    return wp.static(graph.RAY_CAMERA)
  if r == wp.static(int(RayVisibility.DIFFUSE)):
    return wp.static(graph.RAY_DIFFUSE | graph.RAY_REFLECTION)
  if r == wp.static(int(RayVisibility.GLOSSY)):
    return glossy | wp.static(graph.RAY_REFLECTION)
  if r == wp.static(int(RayVisibility.TRANSMISSION)):
    if (kind & wp.static(DIFFUSE_TRANSMISSION)) != 0:
      return wp.static(graph.RAY_DIFFUSE | graph.RAY_TRANSMISSION)
    return glossy | wp.static(graph.RAY_TRANSMISSION)
  return 0


@wp.func
def clamp_sample(opts: Options, color: wp.vec3, depth: int) -> wp.vec3:
  scale = 3.0 * wp.where(depth > 0, opts.sample_clamp_indirect, opts.sample_clamp_direct)
  total = wp.abs(color[0]) + wp.abs(color[1]) + wp.abs(color[2])
  if scale > 0.0 and total > scale:
    return color * (scale / total)
  return color


@wp.func
def add_lobes(basis: Lobes, kind: int, transmits: bool, value: wp.vec3) -> Lobes:
  if transmits:
    basis.transmission += value
  elif kind == wp.static(bsdf.DIFFUSE) or kind == wp.static(bsdf.SHEEN):
    basis.diffuse += value
  else:
    basis.glossy += value
  return basis


@wp.func
def scale_lobes(basis: Lobes, scale: wp.vec3) -> Lobes:
  basis.diffuse = wp.cw_mul(basis.diffuse, scale)
  basis.glossy = wp.cw_mul(basis.glossy, scale)
  basis.transmission = wp.cw_mul(basis.transmission, scale)
  return basis


@wp.func
def plus_lobes(a: Lobes, b: Lobes) -> Lobes:
  a.diffuse += b.diffuse
  a.glossy += b.glossy
  a.transmission += b.transmission
  return a


@wp.func
def basis_ratio(basis: Lobes, sum: wp.vec3) -> Lobes:
  inv = wp.vec3(1.0 / wp.max(sum[0], 1.0e-30), 1.0 / wp.max(sum[1], 1.0e-30), 1.0 / wp.max(sum[2], 1.0e-30))
  return scale_lobes(basis, inv)


@wp.func
def add(batch: Batch, lane: int, color: wp.vec3, depth: int):
  r = batch.roots[lane]
  contribution = clamp_sample(batch.opts, color, depth)
  r.color += contribution
  batch.roots[lane] = r
  if batch.lane_parts.shape[0] > 0:
    p = batch.lane_parts[lane]
    if p.has_initial:
      l = scale_lobes(p.initial_ratio, contribution)
      if depth > 0:
        p.film.indirect = plus_lobes(p.film.indirect, l)
      else:
        p.film.direct = plus_lobes(p.film.direct, l)
    else:
      p.film.other += contribution
    batch.lane_parts[lane] = p


@wp.func
def add_light(batch: Batch, lane: int, color: wp.vec3, depth: int, basis: Lobes):
  if depth != 0 or batch.lane_parts.shape[0] == 0:
    add(batch, lane, color, depth)
    return
  contribution = clamp_sample(batch.opts, color, depth)
  r = batch.roots[lane]
  r.color += contribution
  batch.roots[lane] = r
  p = batch.lane_parts[lane]
  p.film.direct = plus_lobes(p.film.direct, scale_lobes(basis, contribution))
  batch.lane_parts[lane] = p


@wp.func
def mis(p: float, q: float) -> float:
  if q <= 0.0 or p < 0.0:
    return 1.0
  if p <= 0.0:
    return 0.0
  return medium.power_heuristic(p, q)


@wp.func
def continuation_probability(opts: Options, depth: int, layers: int, kind: int, beta: wp.vec3) -> float:
  after_transparency = (kind & wp.static(PASSED_TRANSPARENT)) != 0
  if (not after_transparency and depth <= opts.min_light_bounces + 1) or (
    after_transparency and layers <= opts.min_transparent_bounces + 1
  ):
    return 1.0
  return wp.min(1.0, wp.sqrt(wp.max(bsdf.max_component(beta), 0.0)))


@wp.func
def medium_coefficients(view: medium.MediaView, size: int, lane: int) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
  a = view.table.sigma_a[view.table.world]
  s = view.table.sigma_s[view.table.world]
  e = view.table.emission[view.table.world]
  for i in range(size):
    m = medium.slot_medium(view.stack, i, lane)
    a += view.table.sigma_a[m]
    s += view.table.sigma_s[m]
    e += view.table.emission[m]
  return a, s, e


@wp.func
def volume_phase(view: medium.MediaView, size: int, lane: int, cos_theta: float) -> wp.vec3:
  value = wp.vec3(0.0)
  for i in range(-1, size):
    m = view.table.world
    if i >= 0:
      m = medium.slot_medium(view.stack, i, lane)
    value += view.table.sigma_s[m] * medium.hg_phase(view.table.g[m], cos_theta)
  return value


@wp.func
def shadow_request(
  lay: t.TransportLayout,
  work: t.TransportWork,
  k: int,
  lane: int,
  world: int,
  p: wp.vec3,
  n: wp.vec3,
  eps: float,
  ls: path_lights.LightSample,
  value: wp.vec3,
  shell: int,
  m: int,
  leaf: int,
  eta: float,
) -> bool:
  if not ls.casts_shadow or lay.w == 0:
    return False
  # Offset the endpoints without changing the direction used to evaluate either proposal PDF.
  d = ls.direction
  side = wp.where(wp.dot(d, n) >= 0.0, 1.0, -1.0)
  origin = p + n * (eps * side)
  limit = ls.distance
  if wp.isfinite(limit):
    endpoint = p + d * limit
    delta = endpoint - origin
    limit = wp.length(delta)
    if limit <= eps:
      return False
    d = delta / limit
    limit -= eps
  sq = t.bounded_batch(work, lay, lane)
  idx = _window_slot(sq)
  if idx < 0:
    return False
  _store_bounded_slot(sq, idx, origin, d, limit, value, world, 0, lane, ls.row)
  t.write_start(lay, k, lane, shell, m, leaf, eta, n)
  t.set_i(lay, lay.out_base, wp.static(START_DEPTH), lane, t.get_i(lay, lay.in_base, wp.static(TRANSPARENT), k))
  t._set_phase(lay, lane, wp.static(t.PHASE_SHADOW))
  return True


def make_shadow(walk: query.ShadowWalk):
  """Walk true transparency and absorption, without treating glass as a straight connection."""
  begin = graph.make_begin_hit(t.WAVEFRONT_FEATURES)
  optics = evaluate.make_leaf_hit(t.WAVEFRONT_FEATURES)
  closest = walk.closest

  @wp.func
  @device_generic
  def visibility[G: SoftwareFields](
    geo: G,
    mats: LayeredMaterials,
    cams: Cameras,
    lit: punctual.Lights,
    out: OutputArrays,
    layout: t.TransportLayout,
    work: t.TransportWork,
    lane: int,
    limit: int,
  ) -> wp.vec3:
    sq = t.bounded_batch(work, layout, lane)
    i = lane * sq.width
    ray = sq.ray0[i]
    o = wp.vec3(ray[0], ray[1], ray[2])
    d = slot_direction(sq, i)
    distance = ray[3]
    world = sq.meta[i][0] & wp.static(WORLD_MASK)
    li = slot_light(sq, i)
    view = t.media_view(work, layout)
    size = t.start_shadow(geo, layout, view, world, lit.extras, li, d, lane, distance)
    if size < 0:
      return wp.vec3(0.0)
    view.stack = view.shadow
    a, s, _e = medium_coefficients(view, size, lane)
    select = query.shadow_candidates(view, mats.graph.roots, lit.extras, li, True)
    cam = t.get_i(layout, layout.out_base, wp.static(START_CAMERA), lane)
    layers = t.get_i(layout, layout.out_base, wp.static(START_DEPTH), lane)
    width = t.get_f(layout, layout.out_base, wp.static(START_FOOTPRINT), lane)
    spread = t.get_f(layout, layout.out_base, wp.static(START_SPREAD), lane)
    glane = graph.lane_of(wp.int64(lane), mats.graph_scratch)
    visible = wp.vec3(1.0)
    offset = float(0.0)
    while offset < distance:
      hit = closest(geo, world, o + offset * d, d, distance - offset, wp.static(SHADOW_RAY), select)
      if hit.instance_id == -1:
        return wp.cw_mul(visible, medium.attenuation(a + s, distance))
      if layers >= limit:
        return wp.vec3(0.0)
      offset += hit.dist
      p = o + offset * d
      r, n, _ctx = begin(
        geo, mats, cams, out, world, hit, p, d, width + spread * offset, cam, wp.static(graph.RAY_SHADOW), glane
      )
      through = float(0.0)
      for j in range(n):
        leaf, base, mix = graph.graph_leaf(mats.graph, r, j, glane, mats.graph_scratch)
        if mix > 0.0:
          bound = graph.bound_inputs(mats.graph, leaf, glane, mats.graph_scratch)
          optical = optics(geo, mats, world, hit, p, d, width + spread * offset, base, bound)
          through += (1.0 - optical.cover) * mix
      if through <= 0.0:
        return wp.vec3(0.0)
      visible *= through
      layers += 1
      offset += ray_offset(p, offset_floor(geo, hit.instance_id))
    return wp.cw_mul(visible, medium.attenuation(a + s, distance))

  return visibility


def make_occlusion(any_hit: query.BodyAny):
  """Writes the occlusion values the graph of the material a lane's ray hit reads (`Op.OCCLUSION`): the share of cosine
  rays around the shading normal that no caster of shadow rays stops within the distance. A ray starts on the side of
  the hit face it leaves to, so its own face never stops it."""
  shading_point = graph.make_shading_point(t.WAVEFRONT_FEATURES)

  @wp.func
  @device_generic
  def occlusion[G: SoftwareFields](
    geo: G,
    mats: LayeredMaterials,
    cams: Cameras,
    out: OutputArrays,
    lay: t.TransportLayout,
    work: t.TransportWork,
    sampler: path_rng.Sampler,
    k: int,
  ):
    b = lay.in_base
    lane = t.get_i(lay, b, wp.static(t.S_LANE), k)
    if lane < 0:
      return
    w = t.get_i(lay, b, wp.static(t.S_WORLD), k)
    o = t.get_v(lay, b, wp.static(t.S_ORIGIN), k)
    d = t.get_v(lay, b, wp.static(t.S_DIRECTION), k)
    hit = decode_vis_hit_raw(geo, mats, load_vis_raw(work.cb.vis, k), w, o, d)
    if hit.instance_id < 0:
      return
    root = graph.hit_material(geo, w, hit)
    if not graph.has_graph(mats.graph, root):
      return
    start = mats.graph.roots[root, wp.static(ROOT_CODE)]
    end = start + mats.graph.roots[root, wp.static(ROOT_NCODE)]
    i = int(start)
    while i < end and mats.graph.code[i, wp.static(CODE_OP)] != wp.static(int(Op.OCCLUSION)):
      i += 1
    if i == end:
      return
    p = o + d * hit.dist
    camera_pixel = camera.pixel_at(cams, out, True, w, t.get_i(lay, b, wp.static(t.S_CAMERA), k), 0, 0)
    n = shading_point(geo, mats, w, hit, p, d, 0.0, camera_pixel, 0).n
    x, y = brdf.orthonormal_basis(n)
    eps = ray_offset(p, offset_floor(geo, hit.instance_id))
    key, sample, first = sample_state(lay, k)
    values = wp.vec4(1.0)
    while i < end:
      if mats.graph.code[i, wp.static(CODE_OP)] == wp.static(int(Op.OCCLUSION)):
        row = mats.graph.params[mats.graph.code[i, wp.static(CODE_PARAM)]]
        rays = int(row[1])
        free = int(0)
        for j in range(rays):
          u = path_rng.sample2(sampler, key, sample * rays + j, first + 10)
          r = wp.sqrt(u[0])
          phi = wp.static(2.0 * math.pi) * u[1]
          z = wp.sqrt(wp.max(1.0 - u[0], 0.0)) * wp.where(row[2] > 0.0, -1.0, 1.0)
          to = x * (r * wp.cos(phi)) + y * (r * wp.sin(phi)) + n * z
          side = wp.where(wp.dot(hit.normal, to) > 0.0, 1.0, -1.0)
          if not any_hit(geo, w, p + hit.normal * (side * eps), to, row[0], wp.static(SHADOW_RAY)):
            free += 1
        values[mats.graph.code[i, wp.static(CODE_MODE)] & 0xFFFF] = float(free) / float(rays)
      i += 1
    mats.graph_occlusion[graph.lane_of(wp.int64(lane), mats.graph_scratch)] = values

  return occlusion


class Kernels(NamedTuple):
  init: wp.Kernel
  prep: wp.Kernel
  shade: wp.Kernel
  next: wp.Kernel
  reduce: wp.Kernel


@functools.cache
def make_kernels():
  device_options = wf_kernel_options(max_registers=None)
  generate = path_camera.make_path_camera()
  begin_hit = graph.make_begin_hit(t.WAVEFRONT_FEATURES)
  # The film integrates subpixel normal variation by sampling the surface, not by widening its authored BSDF.
  leaf_surface = graph.make_leaf_surface(replace(t.WAVEFRONT_FEATURES, specular_aa=False), authored_normals=True)
  leaf_hit = evaluate.make_leaf_hit(t.WAVEFRONT_FEATURES, cycles_tint=True)
  background = background_lib.make_background(t.WAVEFRONT_FEATURES)
  factory = getattr(background_lib, "make_world_radiance", None)
  world_graph = factory(t.WAVEFRONT_FEATURES) if factory is not None else None
  display = make_display(graded=False)

  @wp.func
  def world_radiance(env: EnvironmentArrays, world: int, direction: wp.vec3, ray_kind: int) -> wp.vec3:
    if wp.static(world_graph is not None):
      return world_graph(env, env.params, world, direction, 0.0, ray_kind)
    return background(env, env.params, world, direction, 0.0, (ray_kind & wp.static(graph.RAY_CAMERA)) != 0)

  @wp.func
  def setup_pixel(cams: Cameras, out: OutputArrays, chunk: WavefrontChunk, pix: int) -> camera.Pixel:
    unit = chunk.world_offset + pix // chunk.chunk_nray
    ray = chunk.ray_offset + pix % chunk.chunk_nray
    w, r = camera.launch_ids(cams, chunk.nunit, unit, ray)
    result = camera.Pixel()
    result.camid = -1
    if w >= 0:
      result = camera.setup_pixel(cams, out, True, w, r)
    return result

  @wp.kernel(**device_options)
  def init(
    cams: Cameras,
    chunk: WavefrontChunk,
    out: OutputArrays,
    words: wp.array1d[int],
    reals: wp.array1d[float],
    work: t.TransportWork,
    batch: Batch,
    first_sample: int,
    sample_count: int,
  ):
    lane = wp.tid()
    if work.ctl[wp.static(t.CTL_INIT)] == 0 or lane >= work.ctl[wp.static(t.CTL_ROOTS)]:
      return
    if lane == 0 and batch.stats.shape[0] > 0:
      batch.round_index[0] = -1
    lay = t.layout_of(words, reals, work.ctl)
    i = work.ctl[wp.static(t.CTL_START)] + lane
    pix = setup_pixel(cams, out, chunk, i // sample_count)
    b = lay.in_base
    for col in range(wp.static(t.STATE_WORDS)):
      t.set_i(lay, b, col, lane, 0)
    t.set_i(lay, b, wp.static(t.S_LANE), lane, -1)
    t.set_i(lay, lay.event_base, wp.static(EV_VALID), lane, 0)
    t._set_phase(lay, lane, wp.static(t.PHASE_DONE))
    batch.results[i] = Sample()
    if batch.lane_parts.shape[0] > 0:
      batch.lane_parts[lane] = PathParts()
      batch.result_parts[i] = LightPasses()
    root = Sample()
    root.feature_beta = wp.vec3(1.0)
    batch.roots[lane] = root
    if pix.camid < 0 or not pix.want_rgb:
      return
    sample = i % sample_count + first_sample
    seed = chunk.seed[0]
    opts = batch.opts
    key = path_camera.pixel_key(pix, seed, opts.sampler)
    o, d, limit, spread, width = generate(
      cams,
      chunk.cam_model,
      pix,
      seed,
      key,
      sample,
      opts.filter_table,
      opts.use_pixel_jitter,
      opts.sampler,
    )
    if limit <= 0.0:
      return
    t.set_v(lay, b, wp.static(t.S_ORIGIN), lane, o)
    t.set_v(lay, b, wp.static(t.S_DIRECTION), lane, d)
    t.set_v(lay, b, wp.static(t.S_BETA), lane, wp.vec3(1.0))
    t.set_f(lay, b, wp.static(t.S_REMAINING), lane, limit)
    t.set_f(lay, b, wp.static(t.S_SPREAD), lane, spread)
    t.set_f(lay, b, wp.static(t.S_FOOTPRINT), lane, width)
    t.set_f(lay, b, wp.static(t.S_PDF), lane, -1.0)
    t.set_i(lay, b, wp.static(t.S_WORLD), lane, pix.worldid)
    t.set_i(lay, b, wp.static(t.S_CAMERA), lane, pix.camid)
    t.set_i(lay, b, wp.static(t.S_PIXEL), lane, camera.buffer_index(pix))
    t.set_i(lay, b, wp.static(t.S_SAMPLE), lane, i)
    t.set_i(lay, b, wp.static(t.S_LANE), lane, lane)
    t.set_i(lay, b, wp.static(t.S_KIND), lane, wp.static(int(RayVisibility.CAMERA) | BACKGROUND))
    t.set_i(lay, b, wp.static(PREV_OBJECT), lane, -1)
    t.set_i(lay, b, wp.static(LAST_LIGHT), lane, -1)
    t.set_i(lay, b, wp.static(t.S_KEY_LO), lane, key)
    t.set_i(lay, b, wp.static(t.S_KEY_HI), lane, sample)
    t.set_i(lay, lay.root_base, wp.static(t.R_FLAGS), lane, 0)
    t.set_i(lay, lay.root_base, wp.static(t.R_PIXEL), lane, camera.buffer_index(pix))
    t.set_i(lay, lay.root_base, wp.static(t.R_SAMPLE), lane, sample)
    t.set_f(lay, lay.root_base, wp.static(t.R_SPAWN), lane, 0.0)
    t.set_f(lay, lay.root_base, wp.static(t.R_SEGMENT), lane, wp.static(math.inf))
    t._set_phase(lay, lane, wp.static(t.PHASE_TRACE))

  @wp.kernel(**device_options)
  def prep(words: wp.array1d[int], reals: wp.array1d[float], work: t.TransportWork, batch: Batch):
    k = wp.tid()
    lay = t.layout_of(words, reals, work.ctl)
    active = work.ctl[wp.static(t.CTL_ACTIVE)]
    if k == 0:
      work.cb.count[0] = active
      if batch.stats.shape[0] > 0:
        round = batch.round_index[0] + 1
        if round < batch.stats.shape[0]:
          wp.atomic_add(batch.stats, round, wp.int64(active))
        batch.round_index[0] = round
    if k >= active:
      return
    b = lay.in_base
    lane = t.get_i(lay, b, wp.static(t.S_LANE), k)
    if lane < 0:
      work.cb.ray0[k] = wp.vec4(0.0)
      return
    o = t.get_v(lay, b, wp.static(t.S_ORIGIN), k)
    work.cb.ray0[k] = wp.vec4(o[0], o[1], o[2], t.get_f(lay, b, wp.static(t.S_REMAINING), k))
    work.cb.direction[k] = t.get_v(lay, b, wp.static(t.S_DIRECTION), k)
    w = t.get_i(lay, b, wp.static(t.S_WORLD), k)
    kind = t.get_i(lay, b, wp.static(t.S_KIND), k) & wp.static(RAY_BITS)
    flags = kind_flags(kind, wp.static(CL_KIND_SHIFT)) | wp.static(CL_FLAG_UNCULLED)
    work.cb.meta[k] = wp.vec2i(_pack_wf(w, flags), -1)

  @wp.func(inline=False)
  def leaf_at(geo: WavefrontGeo, mats: LayeredMaterials, v: Vertex, j: int) -> Leaf:
    index, row, mix, surf, n = leaf_surface(
      geo,
      mats,
      v.world,
      v.hit,
      v.point,
      -v.wi,
      v.width,
      v.mat_id,
      j,
      v.shader,
      v.glane,
      mats.graph_scratch,
    )
    leaf = Leaf()
    leaf.surf = surf
    leaf.weight = mix
    leaf.normal = n
    leaf.row = row
    leaf.graph_row = index
    leaf.optic = leaf_hit(
      geo,
      mats,
      v.world,
      v.hit,
      v.point,
      -v.wi,
      v.width,
      row,
      graph.bound_inputs(mats.graph, index, v.glane, mats.graph_scratch),
    )
    return leaf

  @wp.func(inline=False)
  def lobe(opts: Options, l: Leaf, v: Vertex, kind: int) -> bsdf.Closure:
    source_kind = wp.static(bsdf.SOURCE_PRINCIPLED)
    if l.row >= 0 and l.row < opts.material_kind.shape[0]:
      source_kind = opts.material_kind[l.row]
    multiscatter = True
    if l.row >= 0 and l.row < opts.multiscatter.shape[0]:
      multiscatter = opts.multiscatter[l.row] != wp.uint8(0)
    n = l.normal
    surf = l.surf
    if kind == wp.static(bsdf.COAT) and wp.length_sq(surf.coat_normal) > 0.0:
      surf.coat_normal = bsdf.valid_reflection_normal(v.ng, v.wi, surf.coat_normal)
    elif kind == wp.static(bsdf.METAL) or kind == wp.static(bsdf.GLASS) or kind == wp.static(bsdf.DIELECTRIC):
      n = bsdf.valid_reflection_normal(v.ng, v.wi, n)
    return bsdf.closure(
      kind,
      surf,
      l.optic,
      n,
      v.wi,
      l.weight,
      v.backside,
      v.include_reflect,
      v.include_transmit,
      v.min_alpha,
      opts.closure_tables,
      source_kind,
      multiscatter,
    )

  @wp.func(inline=False)
  def nee(
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: punctual.Lights,
    env: EnvironmentArrays,
    lay: t.TransportLayout,
    work: t.TransportWork,
    batch: Batch,
    k: int,
    lane: int,
    v: Vertex,
    beta: wp.vec3,
    depth: int,
    total: float,
    pending: Continuation,
  ) -> Continuation:
    key, sample, first = sample_state(lay, k)
    u = path_rng.sample3(batch.opts.sampler, key, sample, first + 1)
    ls = path_lights.sample(lit, batch.opts.world_distribution, v.world, v.point, v.hit.instance_id, u[0], wp.vec2(u[1], u[2]))
    if ls.pdf <= 0.0:
      return pending
    if ls.row < 0:
      ls.radiance = world_radiance(env, v.world, ls.direction, 0)
    if bsdf.max_component(ls.radiance) <= 0.0:
      return pending
    eval = wp.vec3(0.0)
    pdf = float(0.0)
    components = Lobes()
    primary_parts = batch.lane_parts.shape[0] > 0 and depth == 0
    m = int(-1)
    leaf = int(-1)
    eta = float(1.0)
    across = wp.dot(v.ng, ls.direction) < 0.0
    for j in range(v.nleaf):
      l = leaf_at(geo, mats, v, j)
      if l.weight > 0.0:
        if across and v.shell >= 0 and l.optic.transmission > 0.0:
          m = t.entry_row(mats.graph, work.media.table, v.mat_id, l.row)
          leaf = l.graph_row
          eta = l.optic.ior
        for a in range(wp.static(bsdf.CLOSURES)):
          c = lobe(batch.opts, l, v, a)
          b, q = bsdf.eval_pdf(c, v.wi, ls.direction)
          pdf += c.selection * q
          diffuse = a == wp.static(bsdf.DIFFUSE) or a == wp.static(bsdf.SHEEN)
          ray = wp.where(diffuse, wp.static(int(RayVisibility.DIFFUSE)), wp.static(int(RayVisibility.GLOSSY)))
          if across:
            ray = wp.static(int(RayVisibility.TRANSMISSION))
          if path_lights.visible_to(lit, batch.opts.light_visibility, v.world, ls.row, ray):
            eval += b
            if primary_parts:
              components = add_lobes(components, a, across, b)
    if bsdf.max_component(eval) <= 0.0:
      return pending
    share = wp.where(ls.delta, 1.0, mis(ls.pdf, pdf / total))
    weight = wp.cw_mul(wp.cw_mul(beta, eval), ls.radiance) * (share / ls.pdf)
    light_basis = basis_ratio(components, eval)
    # The shadow walk accumulates only its visibility in path mode; clamp after transmittance.
    shell = wp.where(m >= 0 and m < work.media.table.world, v.shell, -1)
    if shadow_request(
      lay,
      work,
      k,
      lane,
      v.world,
      v.point,
      v.hit.normal,
      ray_offset(v.point, offset_floor(geo, v.hit.instance_id)),
      ls,
      wp.vec3(1.0),
      shell,
      m,
      leaf,
      eta,
    ):
      pending.shadow_value = weight
      pending.shadow_basis = light_basis
    else:
      add_light(batch, lane, weight, depth, light_basis)
    return pending

  @wp.func(inline=False)
  def scatter(
    lit: punctual.Lights,
    env: EnvironmentArrays,
    lay: t.TransportLayout,
    work: t.TransportWork,
    batch: Batch,
    k: int,
    lane: int,
    view: medium.MediaView,
    size: int,
    world: int,
    point: wp.vec3,
    d: wp.vec3,
    beta: wp.vec3,
    sigma_s: wp.vec3,
    depth: int,
    width: float,
  ) -> Continuation:
    ch = Continuation()
    ch.last_light = -1
    ch.receiver = -1
    ch.stack_size = size
    ch.origin = point
    ch.remaining = wp.static(math.inf)
    ch.ray = wp.static(int(RayVisibility.VOLUME_SCATTER))
    ch.column = wp.static(VOLUME)
    ch.width = width
    total = bsdf.mean(sigma_s)
    key, sample, first = sample_state(lay, k)
    u = path_rng.sample3(batch.opts.sampler, key, sample, first + 1)
    ls = path_lights.sample(lit, batch.opts.world_distribution, world, point, -1, u[0], wp.vec2(u[1], u[2]))
    if ls.pdf > 0.0 and path_lights.visible_to(lit, batch.opts.light_visibility, world, ls.row, ch.ray):
      if ls.row < 0:
        ls.radiance = world_radiance(env, world, ls.direction, 0)
      phase = volume_phase(view, size, lane, wp.dot(d, ls.direction))
      share = wp.where(ls.delta, 1.0, mis(ls.pdf, bsdf.mean(phase) / total))
      l = wp.cw_mul(wp.cw_mul(beta, phase), ls.radiance) * (share / ls.pdf)
      if bsdf.max_component(l) > 0.0:
        if shadow_request(lay, work, k, lane, world, point, wp.vec3(0.0), 1.0e-6, ls, wp.vec3(1.0), -1, -1, -1, 1.0):
          ch.shadow_value = l
        else:
          add(batch, lane, l, depth)
    u_phase = path_rng.sample3(batch.opts.sampler, key, sample, first + 4)
    target = u_phase[0] * total
    selected = view.table.world
    for i in range(-1, size):
      m = view.table.world
      if i >= 0:
        m = medium.slot_medium(view.stack, i, lane)
      weight = bsdf.mean(view.table.sigma_s[m])
      if weight > 0.0:
        selected = m
        target -= weight
        if target <= 0.0:
          break
    d_new, p = medium.sample_hg(view.table.g[selected], d, u_phase[1], u_phase[2])
    ch.direction = d_new
    phase = view.table.sigma_s[selected]
    pdf = bsdf.mean(phase) / total
    ch.pdf = -1.0
    if p > 0.0:
      phase = volume_phase(view, size, lane, wp.dot(d, d_new))
      pdf = bsdf.mean(phase) / total
      ch.pdf = pdf
    if pdf > 0.0:
      ch.valid = True
      ch.beta = wp.cw_mul(beta, phase) / pdf
    r = batch.roots[lane]
    r.alpha = 1.0
    batch.roots[lane] = r
    return ch

  @wp.kernel(**device_options)
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def shade(
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: punctual.Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    out: OutputArrays,
    words: wp.array1d[int],
    reals: wp.array1d[float],
    work: t.TransportWork,
    batch: Batch,
  ):
    k = wp.tid()
    if k >= work.ctl[wp.static(t.CTL_ACTIVE)]:
      return
    lay = t.layout_of(words, reals, work.ctl)
    b = lay.in_base
    lane = t.get_i(lay, b, wp.static(t.S_LANE), k)
    if lane < 0:
      return
    pending = Continuation()
    pending.last_light = -1
    batch.pending[lane] = pending
    work.sq.accum_hdr[lane] = wp.vec3(0.0)
    t.set_i(lay, lay.event_base, wp.static(EV_BASE), lane, 0)
    t.set_i(lay, lay.event_base, wp.static(EV_TOTAL), lane, 0)
    t.set_i(lay, lay.event_base, wp.static(EV_VALID), lane, 0)
    t._set_phase(lay, lane, wp.static(t.PHASE_NEXT))
    raw = load_vis_raw(work.cb.vis, k)
    t._store_hit(lay, lane, raw)
    opts = batch.opts
    w = t.get_i(lay, b, wp.static(t.S_WORLD), k)
    depth = t.get_i(lay, b, wp.static(BOUNCE), k)
    layers = t.get_i(lay, b, wp.static(TRANSPARENT), k)
    kind = t.get_i(lay, b, wp.static(t.S_KIND), k)
    previous_object = t.get_i(lay, b, wp.static(PREV_OBJECT), k)
    previous_distance = t.get_f(lay, b, wp.static(t.S_TRAVELLED), k)
    previous_pdf = t.get_f(lay, b, wp.static(t.S_PDF), k)
    o = t.get_v(lay, b, wp.static(t.S_ORIGIN), k)
    d = t.get_v(lay, b, wp.static(t.S_DIRECTION), k)
    beta = t.get_v(lay, b, wp.static(t.S_BETA), k)
    hit = decode_vis_hit_raw(geo, mats, raw, w, o, d)
    limit = t.get_f(lay, b, wp.static(t.S_REMAINING), k)
    distance = wp.where(hit.instance_id >= 0, hit.dist, limit)
    ray = kind & wp.static(RAY_BITS)
    lamp, row = path_lights.closest(
      lit,
      opts.light_visibility,
      w,
      o,
      d,
      distance,
      ray,
      t.get_i(lay, b, wp.static(LAST_LIGHT), k),
      previous_object,
    )
    if row >= 0:
      distance = lamp[3]
    view = t.media_view(work, lay)
    size = t.get_i(lay, b, wp.static(t.S_STACK), k)
    sigma_a, sigma_s, emit_v = medium_coefficients(view, size, lane)
    sigma = sigma_a + sigma_s
    spawn = t.get_f(lay, lay.root_base, wp.static(t.R_SPAWN), lane)
    segment = distance + spawn
    if bsdf.max_component(emit_v) > 0.0:
      add(batch, lane, wp.cw_mul(beta, medium.segment_emission(sigma, emit_v, segment)), depth - 1)
    width = t.get_f(lay, b, wp.static(t.S_FOOTPRINT), k)
    spread = t.get_f(lay, b, wp.static(t.S_SPREAD), k)
    key, sample, first = sample_state(lay, k)
    if bsdf.max_component(sigma_s) > 0.0:
      u_flight = path_rng.sample2(opts.sampler, key, sample, first + 8)
      flight = medium.sample_free_flight(sigma, u_flight[0], u_flight[1])
      if flight < segment:
        if depth >= opts.max_bounces + 1 or t.get_i(lay, b, wp.static(VOLUME), k) >= opts.volume_bounces + 1:
          return
        density = medium.free_flight_density(sigma, flight)
        if density <= 0.0:
          return
        beta = wp.cw_mul(beta, medium.attenuation(sigma, flight)) / density
        q = continuation_probability(opts, depth, layers, kind, wp.cw_mul(beta, sigma_s))
        if q > 0.0 and path_rng.sample1(opts.sampler, key, sample, first) < q:
          x = o + d * (flight - spawn)
          batch.pending[lane] = scatter(
            lit, env, lay, work, batch, k, lane, view, size, w, x, d, beta / q, sigma_s, depth, width + spread * flight
          )
        return
      survival = medium.free_flight_survival(sigma, segment)
      if survival <= 0.0:
        return
      beta /= survival
    beta = wp.cw_mul(beta, medium.attenuation(sigma, segment))
    if bsdf.max_component(beta) <= 0.0:
      return
    if row >= 0:
      if depth == 0 or path_lights.linked(lit, row, previous_object):
        light = punctual.fetch(lit, w, row)
        p_l = path_lights.finite_pdf(lit, light, o - d * previous_distance, d)
        add(batch, lane, wp.cw_mul(beta, wp.vec3(lamp[0], lamp[1], lamp[2])) * mis(previous_pdf, p_l), depth - 1)
      if layers < opts.transparent_max_bounces:
        eps = ray_offset(o + distance * d, 0.0)
        pending.valid = True
        pending.origin = o + (distance + eps) * d
        pending.direction = d
        pending.beta = beta
        pending.spread = spread
        pending.width = width + spread * (distance + eps)
        pending.remaining = limit - distance - eps
        pending.travelled = previous_distance + distance + eps
        pending.spawn = eps
        pending.pdf = previous_pdf
        pending.ray = kind
        pending.column = wp.static(TRANSPARENT)
        pending.receiver = previous_object
        pending.last_light = row
        pending.stack_size = size
        batch.pending[lane] = pending
      return
    if hit.instance_id < 0:
      camera_background = (kind & wp.static(BACKGROUND)) != 0
      if not (opts.film_transparent and camera_background):
        p_l = path_lights.selection_pdf(lit) * path_world.density(opts.world_distribution, d)
        add(batch, lane, wp.cw_mul(beta, world_radiance(env, w, d, graph_kind(kind))) * mis(previous_pdf, p_l), depth - 1)
        root = batch.roots[lane]
        root.alpha = 1.0
        batch.roots[lane] = root
      for j in range(lit.nlight):
        light = punctual.fetch(lit, w, j)
        if (
          light.active
          and light.type == wp.static(punctual.LIGHT_DIRECTIONAL)
          and path_lights.visible_to(lit, opts.light_visibility, w, j, ray)
          and path_lights.linked(lit, j, previous_object)
        ):
          le, pdf = path_lights.sun_eval(light, d)
          add(batch, lane, wp.cw_mul(beta, le) * mis(previous_pdf, pdf * path_lights.selection_pdf(lit)), depth - 1)
      return
    v = Vertex()
    v.world = w
    v.hit = hit
    v.point = o + d * distance
    v.wi = -d
    v.backside = wp.dot(d, hit.normal) > 0.0
    v.ng = wp.where(v.backside, -hit.normal, hit.normal)
    v.width = width + spread * distance
    v.shell = medium.shell_of(view.shells, hit.instance_id, hit.face_id)
    v.glane = graph.lane_of(wp.int64(lane), mats.graph_scratch)
    v.include_reflect = opts.caustics_reflective or (kind & wp.static(int(RayVisibility.DIFFUSE))) == 0
    v.include_transmit = opts.caustics_refractive or (kind & wp.static(int(RayVisibility.DIFFUSE))) == 0
    v.min_alpha = 0.0
    if opts.blur_glossy > 0.0:
      min_pdf = t.get_f(lay, lay.root_base, wp.static(t.R_SEGMENT), lane)
      v.min_alpha = 0.5 * wp.sqrt(wp.max(0.0, 1.0 - min_pdf / opts.blur_glossy))
    row, nleaf, shader = begin_hit(
      geo, mats, cams, out, w, hit, v.point, d, v.width, t.get_i(lay, b, wp.static(t.S_CAMERA), k), graph_kind(kind), v.glane
    )
    v.mat_id = row
    v.nleaf = nleaf
    v.shader = shader
    roulette = continuation_probability(opts, depth, layers, kind, beta)
    live = roulette > 0.0 and path_rng.sample1(opts.sampler, key, sample, first) < roulette
    stop = (
      depth >= opts.max_bounces + 1
      or t.get_i(lay, b, wp.static(DIFFUSE), k) >= opts.diffuse_bounces + 1
      or t.get_i(lay, b, wp.static(GLOSSY), k) >= opts.glossy_bounces + 1
      or t.get_i(lay, b, wp.static(TRANSMIT), k) >= opts.transmission_bounces + 1
      or t.get_i(lay, b, wp.static(VOLUME), k) >= opts.volume_bounces + 1
    )
    total = float(0.0)
    transparent = wp.vec3(0.0)
    root = batch.roots[lane]
    guide = bsdf.max_component(root.feature_beta) > 1.0e-4
    diff_albedo = wp.vec3(0.0)
    spec_albedo = wp.vec3(0.0)
    normal = wp.vec3(0.0)
    guide_weight = float(0.0)
    non_specular = float(0.0)
    for j in range(nleaf):
      l = leaf_at(geo, mats, v, j)
      if l.weight > 0.0:
        add(batch, lane, wp.cw_mul(beta, l.surf.emissive) * (l.weight * l.optic.cover), depth - 1)
        for a in range(wp.static(bsdf.CLOSURES)):
          c = lobe(opts, l, v, a)
          total += c.selection
          if a == wp.static(bsdf.TRANSPARENT):
            transparent += c.weight
          elif guide:
            diffuse = a == wp.static(bsdf.DIFFUSE) or a == wp.static(bsdf.SHEEN)
            blend = wp.where(diffuse, 1.0, wp.smoothstep(0.0, 0.15, wp.sqrt(c.ax * c.ay)))
            aw = bsdf.mean(c.albedo)
            guide_weight += aw
            non_specular += aw * blend
            normal += c.n * aw
            if not opts.denoising_pass_use_albedo_roughness_weighting:
              blend = wp.where(diffuse, 1.0, 0.0)
            diff_albedo += c.albedo * blend
            spec_albedo += c.albedo * (1.0 - blend)
    if guide:
      feature = float(0.0)
      if guide_weight > 0.0:
        feature = wp.smoothstep(0.0, 0.5, non_specular / guide_weight)
      if not opts.denoising_pass_follow_reflections:
        feature = 1.0
      if guide_weight > 0.0 and (depth == 0 or opts.denoising_pass_follow_reflections):
        cam_rot = cams.camera_rot[w, t.get_i(lay, b, wp.static(t.S_CAMERA), k)]
        n_cam = wp.transpose(cam_rot) @ normal
        n_cam[2] = -n_cam[2]
        root.normal += n_cam * (bsdf.mean(root.feature_beta) * feature / (guide_weight + bsdf.mean(transparent)))
        root.albedo += wp.cw_mul(root.feature_beta, diff_albedo) * feature
      root.feature_beta = wp.cw_mul(root.feature_beta, transparent + spec_albedo * (1.0 - feature))
      # The emission has already been committed independently of the guides.
      root.color = batch.roots[lane].color
      batch.roots[lane] = root
    if not live or total <= 0.0:
      return
    beta /= roulette
    if not stop:
      pending = nee(geo, mats, lit, env, lay, work, batch, k, lane, v, beta, depth, total, pending)
    if stop:
      total = bsdf.mean(transparent)
    if total <= 0.0:
      batch.pending[lane] = pending
      return
    u_bsdf = path_rng.sample4(opts.sampler, key, sample, first + 4)
    slot = u_bsdf[0] * total
    selected = bsdf.Closure()
    chosen = Leaf()
    for j in range(nleaf):
      l = leaf_at(geo, mats, v, j)
      if l.weight > 0.0:
        for a in range(wp.static(bsdf.CLOSURES)):
          if not stop or a == wp.static(bsdf.TRANSPARENT):
            c = lobe(opts, l, v, a)
            if c.selection > 0.0:
              slot -= c.selection
              if selected.selection == 0.0 and slot <= 0.0:
                selected = c
                chosen = l
    s = bsdf.sample(selected, v.wi, v.ng, u_bsdf[1], u_bsdf[2], u_bsdf[3])
    if s.probability <= 0.0:
      batch.pending[lane] = pending
      return
    through = selected.kind == wp.static(bsdf.TRANSPARENT)
    p = s.probability * (selected.selection / total)
    f = s.value
    components = Lobes()
    first_parts = batch.lane_parts.shape[0] > 0 and depth == 0 and not through
    if first_parts and s.delta:
      components = add_lobes(components, selected.kind, s.crosses, f)
    if through:
      # All coverage closures have the same straight direction and belong to this delta measure.
      p = bsdf.mean(transparent) / total
      f = transparent
      if layers >= opts.transparent_max_bounces:
        batch.pending[lane] = pending
        return
    elif not s.delta:
      f = wp.vec3(0.0)
      p = float(0.0)
      for j in range(nleaf):
        l = leaf_at(geo, mats, v, j)
        if l.weight > 0.0:
          for a in range(wp.static(bsdf.CLOSURES)):
            c = lobe(opts, l, v, a)
            e, q = bsdf.eval_pdf(c, v.wi, s.direction)
            f += e
            p += c.selection * q
            if first_parts:
              components = add_lobes(components, a, wp.dot(v.ng, s.direction) < 0.0, e)
      p /= total
    if p <= 0.0:
      batch.pending[lane] = pending
      return
    if first_parts:
      parts = batch.lane_parts[lane]
      parts.initial_ratio = basis_ratio(components, f)
      parts.has_initial = True
      batch.lane_parts[lane] = parts
    if not through:
      r = batch.roots[lane]
      transparent_glass = (
        s.crosses and opts.film_transparent_glass and chosen.surf.perceptual_roughness < opts.film_transparent_roughness
      )
      if not transparent_glass:
        r.alpha = 1.0
      batch.roots[lane] = r
    eps = ray_offset(v.point, offset_floor(geo, hit.instance_id))
    side = wp.where(wp.dot(hit.normal, s.direction) > 0.0, 1.0, -1.0)
    pending.valid = True
    pending.origin = v.point + hit.normal * (side * eps)
    pending.direction = s.direction
    pending.beta = wp.cw_mul(beta, f) / p
    pending.spread = spread
    pending.width = v.width
    pending.stack_size = size
    pending.travelled = 0.0
    pending.remaining = wp.static(math.inf)
    pending.spawn = wp.dot(pending.origin - v.point, s.direction)
    if through:
      pending.ray = kind | wp.static(PASSED_TRANSPARENT)
      pending.column = wp.static(TRANSPARENT)
      pending.pdf = previous_pdf
      pending.receiver = previous_object
      pending.travelled = previous_distance + distance + pending.spawn
      pending.remaining = limit - distance - pending.spawn
    else:
      pending.receiver = hit.instance_id
      pending.pdf = wp.where(s.delta, -1.0, p)
      pending.ray = wp.static(int(RayVisibility.GLOSSY))
      pending.column = wp.static(GLOSSY)
      if s.delta:
        pending.ray |= wp.static(SINGULAR)
      if selected.kind == wp.static(bsdf.DIFFUSE) or selected.kind == wp.static(bsdf.SHEEN):
        pending.ray = wp.where(
          s.crosses, wp.static(int(RayVisibility.TRANSMISSION) | DIFFUSE_TRANSMISSION), wp.static(int(RayVisibility.DIFFUSE))
        )
        pending.column = wp.where(s.crosses, wp.static(TRANSMIT), wp.static(DIFFUSE))
      elif s.crosses:
        pending.ray = (pending.ray & wp.static(SINGULAR)) | wp.static(int(RayVisibility.TRANSMISSION))
        pending.column = wp.static(TRANSMIT)
        if (
          opts.film_transparent_glass
          and (kind & wp.static(BACKGROUND)) != 0
          and chosen.surf.perceptual_roughness < opts.film_transparent_roughness
        ):
          pending.ray |= wp.static(BACKGROUND)
        # Refraction used the closure's IOR, not the stack's top-priority dielectric.
        # Stack updates are deferred until the independent shadow ray is consumed.
        if v.shell >= 0:
          m = t.entry_row(mats.graph, view.table, v.mat_id, chosen.row)
          if m >= 0 and m < view.table.world:
            pending.split = v.shell + 1
            t.set_i(lay, lay.root_base, wp.static(t.R_PATH_EVENTS), lane, m)
            t.set_i(lay, lay.root_base, wp.static(t.R_TREE_EVENTS), lane, chosen.graph_row)
            t.set_f(lay, lay.root_base, wp.static(t.R_PSCALE), lane, chosen.optic.ior)
    batch.pending[lane] = pending

  @wp.kernel(**device_options)
  def next_state(words: wp.array1d[int], reals: wp.array1d[float], work: t.TransportWork, batch: Batch):
    k = wp.tid()
    if k >= work.ctl[wp.static(t.CTL_ACTIVE)]:
      return
    lay = t.layout_of(words, reals, work.ctl)
    b, o = lay.in_base, lay.out_base
    lane = t.get_i(lay, b, wp.static(t.S_LANE), k)
    t.set_i(lay, o, wp.static(t.S_LANE), k, -1)
    if lane < 0:
      return
    ch = batch.pending[lane]
    bounce = t.get_i(lay, b, wp.static(BOUNCE), k)
    if t._phase(lay, lane) == wp.static(t.PHASE_SHADOW):
      color = wp.cw_mul(ch.shadow_value, work.sq.accum_hdr[lane])
      if ch.column == wp.static(VOLUME):
        add(batch, lane, color, bounce)
      else:
        add_light(batch, lane, color, bounce, ch.shadow_basis)
    if not ch.valid or ch.remaining <= 0.0:
      sample = t.get_i(lay, b, wp.static(t.S_SAMPLE), k)
      batch.results[sample] = batch.roots[lane]
      if batch.lane_parts.shape[0] > 0:
        batch.result_parts[sample] = batch.lane_parts[lane].film
      return
    size = ch.stack_size
    if ch.split > 0:
      shell = ch.split - 1
      view = t.media_view(work, lay)
      m = t.get_i(lay, lay.root_base, wp.static(t.R_PATH_EVENTS), lane)
      l = t.get_i(lay, lay.root_base, wp.static(t.R_TREE_EVENTS), lane)
      eta = t.get_f(lay, lay.root_base, wp.static(t.R_PSCALE), lane)
      slot = medium.find_shell(view.shells, view.stack, size, lane, shell)
      if slot >= 0:
        size = medium.remove_slot(view.stack, size, lane, slot)
      else:
        entry = medium.checked_entry(
          view,
          shell,
          ch.receiver,
          t.get_i(lay, b, wp.static(t.S_WORLD), k),
          t.get_i(lay, b, wp.static(t.S_PIXEL), k),
          t.get_i(lay, b, wp.static(t.S_KEY_HI), k),
          lane,
          ch.remaining,
        )
        if entry < 0:
          return
        size = medium.push_shell(view.table, view.shells, view.stack, size, lane, entry, m, l, eta)
    t.copy_state(lay, b, k, o, k)
    t.set_v(lay, o, wp.static(t.S_ORIGIN), k, ch.origin)
    t.set_v(lay, o, wp.static(t.S_DIRECTION), k, ch.direction)
    t.set_v(lay, o, wp.static(t.S_BETA), k, ch.beta)
    t.set_f(lay, o, wp.static(t.S_REMAINING), k, ch.remaining)
    t.set_f(lay, o, wp.static(t.S_TRAVELLED), k, ch.travelled)
    t.set_f(lay, o, wp.static(t.S_FOOTPRINT), k, ch.width)
    t.set_f(lay, o, wp.static(t.S_SPREAD), k, ch.spread)
    t.set_f(lay, o, wp.static(t.S_PDF), k, ch.pdf)
    t.set_f(lay, lay.root_base, wp.static(t.R_SPAWN), lane, ch.spawn)
    t.set_i(lay, o, wp.static(PREV_OBJECT), k, ch.receiver)
    t.set_i(lay, o, wp.static(LAST_LIGHT), k, ch.last_light)
    t.set_i(lay, o, wp.static(t.S_KIND), k, ch.ray)
    t.set_i(lay, o, wp.static(t.S_STACK), k, size)
    t.set_i(lay, o, wp.static(t.S_RNG), k, t.get_i(lay, b, wp.static(t.S_RNG), k) + 1)
    t.set_i(lay, o, ch.column, k, t.get_i(lay, b, ch.column, k) + 1)
    if ch.column != wp.static(TRANSPARENT):
      t.set_i(lay, o, wp.static(BOUNCE), k, bounce + 1)
      if ch.pdf > 0.0:
        pdf = t.get_f(lay, lay.root_base, wp.static(t.R_SEGMENT), lane)
        t.set_f(lay, lay.root_base, wp.static(t.R_SEGMENT), lane, wp.min(pdf, ch.pdf))

  @wp.kernel(**device_options)
  def reduce(
    cams: Cameras,
    env: EnvironmentArrays,
    chunk: WavefrontChunk,
    batch: Batch,
    first_sample: int,
    sample_count: int,
    total_samples: int,
    out: OutputArrays,
  ):
    i = wp.tid()
    pix = setup_pixel(cams, out, chunk, i)
    if pix.camid < 0 or not pix.want_rgb:
      return
    start = i * sample_count
    r = Sample()
    if first_sample > 0:
      r = batch.sum[i]
    for j in range(sample_count):
      s = batch.results[start + j]
      r.color += s.color
      r.albedo += s.albedo
      r.normal += s.normal
      r.alpha += s.alpha
    batch.sum[i] = r
    adr = camera.buffer_index(pix)
    w = pix.worldid
    last = first_sample + sample_count == total_samples
    inv = 1.0 / float(total_samples)
    if batch.lane_parts.shape[0] > 0:
      parts = LightPasses()
      if first_sample > 0:
        parts = batch.film_parts[w, adr]
      for j in range(sample_count):
        p = batch.result_parts[start + j]
        parts.direct = plus_lobes(parts.direct, p.direct)
        parts.indirect = plus_lobes(parts.indirect, p.indirect)
        parts.other += p.other
      if last:
        scale = inv * batch.opts.film_exposure
        parts.direct = scale_lobes(parts.direct, wp.vec3(scale))
        parts.indirect = scale_lobes(parts.indirect, wp.vec3(scale))
        parts.other *= scale
      batch.film_parts[w, adr] = parts
    if not last:
      return
    hdr = r.color * (inv * batch.opts.film_exposure)
    alpha = wp.where(batch.opts.film_transparent, r.alpha * inv, 1.0)
    store_hdr(out, w, adr, hdr)
    if out_on(out.bits, wp.static(OUT_ALBEDO)):
      put3(out, out_half(out.half, wp.static(OUT_ALBEDO)), out.table.albedo, out.table.albedo16, w, adr, r.albedo * inv)
    if out_on(out.bits, wp.static(OUT_NORMAL)):
      put3(out, out_half(out.half, wp.static(OUT_NORMAL)), out.table.normal, out.table.normal16, w, adr, r.normal * inv)
    if env.params.skip_display != 1:
      shown = display(env, w, hdr)
      write_display(out, w, adr, pix.lens.adr, pix.width * pix.height, shown, alpha)
    elif out_on(out.bits, wp.static(OUT_ALPHA)):
      u32s(out, out.table.rgb)[w, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

  return Kernels(init, prep, shade, next_state, reduce)
