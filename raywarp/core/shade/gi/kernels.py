"""The GPU / CPU kernels of the GI probes: placement (the relocation survey and move, the ambient
cube's walls, compact solids and contact occlusion), the static bake, ray directions and lobe
lists, probe rays, the bake's bounces and probe filter, map blends, the cube's resample, and the
update counter. The ray bodies (`make_probe_ray`, `make_static_ray`, `make_survey_ray`,
`make_walls_texel`, `make_ao_texel`) are shared by the software kernels and the OptiX programs
(`rays.optix.device.programs`).

Every update kernel reads the volume's device state only (`volume.ProbeVolume`: the update
counter, which picks the ray rotation and the random seed, a gate flag, and the groups'
representative worlds, `groups.Groups`), so an update is a fixed sequence of launches with no
host value in it: a CUDA graph replays it unchanged, and the gate makes the periodic cadence
(`gi.update_every`) a device decision (`Cadence.tick`). A group runs when the gate is open and a
world uses it this frame (`group_used`). The per-world relight kernel (`make_relight_kernel`)
serves `relight.Relight`.

Ray directions are the spherical Fibonacci set rotated once per update (`rotate_rays`); the
blends read per-update lobe lists (`lobe_rays`: the rays in the cosine lobe of each irradiance
texel and the power-50 lobe of each distance texel, with their weights), computed once per
(texel, ray) instead of once per (probe, texel, ray), and looped over instead of every ray (a
distance texel's lobe holds ~7 % of the rays).
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp._base.types import TWO_SIDED, ShapeType
from raywarp.core.kernels.abi import rays
from raywarp.core.kernels.abi.rays import BodyClosest, offset_floor, ray_offset
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.shade.gi.cube import (
  COMPACT_BIT,
  FACES,
  INSIDE_BIT,
  MAP_MAX,
  SOLID_SHIFT,
  VISIBLE_MIN,
  Cube,
  free_distance,
  store_texel,
  wall_channel,
  write_texel,
)
from raywarp.core.shade.gi.groups import group_used
from raywarp.core.shade.gi.probes import (
  DIST_TEXELS,
  DISTANCE_EXPONENT,
  IRR_TEXELS,
  GiExtras,
  Volume,
  fibonacci_direction,
  grid_position,
  irradiance,
  lookup,
  probe_coords,
  probe_index,
  probe_position,
  texel_direction,
)
from raywarp.core.shade.lights import portals as portals_lib
from raywarp.core.shade.materials.octahedral import oct_encode, unpack_unit
from raywarp.core.trace.rays import seeds as ray_seeds

wp.set_module_options({"enable_backward": False, "max_unroll": 0})

# Relocation pass: fixed rays, back-face fraction above which a probe is inside; a survey ray's
# first hit (`survey_kernel`).
RELOCATE_RAYS: Final = 64
BACKFACE_FRACTION: Final = 0.25
SURVEY_NONE: Final = 0
SURVEY_BACK: Final = 1
SURVEY_FRONT: Final = 2
SURVEY_TWOSIDED_BACK: Final = 3
# A probe moves away from a front face closer than this share of the spacing (`relocate_step`;
# RTXGI standard, strictly > cube.bias = 0.25 * spacing so near-wall lookups stay in front of
# the wall plane and never overshoot the probe plane).
MIN_FRONT: Final = 0.30
# Free-path survey: a point is enclosed when front faces cover this share of its directions.
ENCLOSED_FRACTION: Final = 0.75
# Seed stride between updates (update k's probe rays draw from seed k x SEED_STRIDE's streams).
SEED_STRIDE: Final = 7919
# See-through surfaces (window glass) a static ray passes at most.
SEE_THROUGH_LAYERS: Final = 4
# The bake's probe filter (`filter_irradiance`): a neighbour is used when the probe's mean static
# distance towards it reaches this share of the way (a wall in between stops the rays short).
FILTER_REACH: Final = 0.9
# ... and when its texel's light is within this factor of the probe's (noise, not another region).
# gi_stress cases against their Mitsuba references at 512 px: 2 smeared the falloff around
# emitters (emissive_sphere blotch 0.47 without the filter -> 0.65); 1.5: emissive_sphere 0.52,
# door_rooms 0.26 -> 0.20.
FILTER_RATIO: Final = 1.5
# How far a hidden back face is looked for past a miss [m] (`with_back_faces`): past any closed
# primitive the GI meets, near enough for float32 ray-quadric tests (from 1 km a 0.4 m sphere's
# test cancels to a miss).
BACK_REACH: Final = 20.0
# Distance-texel lobe weights below this are dropped from its ray list (`lobe_rays`).
LOBE_MIN: Final = 1.0e-4
# Distance of a back-face hit relative to its hit distance (DDGI's negative distance: inside).
BACKFACE_DISTANCE: Final = -0.2
# Per-ray firefly clamp (`blend_irradiance`): a single outlier ray (e.g., candle flame micro-emitter
# or close bulb hotspot) is hue-preservingly clamped at `FIREFLY_RATIO` times the lobe's top-1
# trimmed mean radiance. Scale-invariant (homogeneous): leaves uniform white-furnace and normal
# rooms 100% unchanged while eliminating sparse single-ray probe blotches.
FIREFLY_RATIO: Final = 12.0
# A texel centre is inside a closed solid when at least this many of its six axis rays first meet
# a back face (all six inside a lone convex solid; five tolerates one ray escaping through a seam;
# four also classified the overlap texels at a room's creases, whose fill then came from outdoors:
# bright crease pixels on the window case).
INSIDE_AXES: Final = 5
# The longest run of a compact solid's texels along an axis (`compact_solids`): two probe spacings
# (cube.SUBDIV texels each), objects up to about a metre at a 0.5 m spacing; walls and slabs run
# longer along two axes.
COMPACT_TEXELS: Final = 10
# Contact occlusion (`ao_kernel`): fixed spherical Fibonacci rays per texel, shared by its six
# faces (cosine weights).
AO_RAYS: Final = 48
# ... and the share of a ray's occlusion it applies: the texel's occlusion also darkens the surfaces
# a texel away that read it (a shelf base's floor). gi_stress cases against their Mitsuba
# references at 512 px: full strength shelves blotch 1.80, half 0.80; contact_spheres 0.143 ->
# 0.231, within its limit.
CONTACT_AO_STRENGTH: Final = 0.5


@specialize
def with_back_faces(trace_closest: BodyClosest):
  """`trace_closest` with the back faces it does not report: OptiX's curve intersector (spheres,
  capsules) reports no hit for a ray from inside the curve, and the placement reads those back
  faces (a texel or probe inside a solid: `_make_inside`, the relocation survey). A second ray
  from just before the forward hit (or BACK_REACH away on a miss) back towards the origin meets
  the surface the forward ray passed, the exit face of the primitive the origin lies in: reported
  as the hit at its distance from the origin (its normal faces along the ray: a back face). For
  the hardware placement programs over scenes with curves
  (`rays.optix.device.programs._gi_programs`; the acceleration structures are the render's, whose
  curve GASes only OptiX's own intersector reads)."""

  @wp.func
  @device_generic
  def closest[G: rays.GeometryFields](
    # Model:
    geo: G,
    # In:
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> rays.Hit:
    """The closest hit, back faces included (see `with_back_faces`)."""
    hit = trace_closest(geo, worldid, origin, direction, max_dist)
    end = wp.where(hit.instance_id == -1, wp.min(max_dist, wp.static(BACK_REACH)), hit.dist)
    start = origin + direction * end
    end -= ray_offset(start, offset_floor(geo, hit.instance_id))
    if end <= 0.0:
      return hit
    back = trace_closest(geo, worldid, origin + direction * end, -direction, end)
    if back.instance_id == -1 or back.dist >= end:
      return hit
    back.dist = end - back.dist
    return back

  return closest


@wp.struct
class RayHit:
  """A probe ray's light without its bounce (`fixed`: direct light, emission, sky through its
  layers), and the bounce's weight (`weight`, summed over the layers) on the volume's irradiance
  at distance `at` along the ray (< 0: none) around shading normal `normal` (geometric normal
  `outward`): the light is `fixed + weight * irradiance` (`bounce_hits`)."""

  fixed: wp.vec3
  weight: wp.vec3
  at: float
  normal: wp.vec3
  outward: wp.vec3


@wp.func
def ray_hit(
  # In:
  fixed: wp.vec3,
  weight: wp.vec3,
  at: float,
  normal: wp.vec3,
  outward: wp.vec3,
) -> RayHit:
  """A `RayHit` of these fields."""
  out = RayHit()
  out.fixed = fixed
  out.weight = weight
  out.at = at
  out.normal = normal
  out.outward = outward
  return out


@wp.struct
class RayHits:
  """The `RayHit`s of a chunk's rays (rows as the ray buffers'), stored by the bake's traced update
  and bounced by its others (`bounce_hits`); empty (0 rows) for the periodic updates."""

  fixed: wp.array2d[wp.vec3]
  weight: wp.array2d[wp.vec3h]
  at: wp.array2d[float]
  # The shading and geometric normals (`octahedral.pack_unit`).
  normals: wp.array2d[wp.vec2ui]


@wp.func
@device_generic
def back_face[G: rays.GeometryFields](
  # Model:
  geo: G,
  # In:
  hit: rays.Hit,
  direction: wp.vec3,
) -> bool:
  """Whether `hit` (a ray along `direction`) is the back face of a solid: the ray started inside
  it. Closed primitives (sphere, capsule, ellipsoid, cylinder, box) have an interior whatever their
  two-sided render flag (a USD stage's gprims are all doubleSided unless its RTX settings cull
  faces: probes and texels inside them would otherwise stay active and dark). Two-sided meshes
  (USD doubleSided, `instance_twosided`) have no inside: both of their faces are front faces
  (single-sided quads of a room flagged doubleSided, wound outwards, would otherwise put every
  probe of the room "inside")."""
  if wp.dot(hit.normal, direction) <= 0.0:
    return False
  i = hit.instance_id
  if i < 0 or i >= geo.instance_twosided.shape[0] or (geo.instance_twosided[i] & wp.static(TWO_SIDED)) == 0:
    return True
  t = geo.instance_type[i]
  return t >= wp.static(int(ShapeType.SPHERE)) and t <= wp.static(int(ShapeType.BOX))


@wp.kernel
def rotate_rays(
  # In:
  rotations: wp.array1d[wp.mat33],
  updates: wp.array1d[int],
  gate: wp.array1d[int],
  nray: int,
  # Out:
  dirs: wp.array1d[wp.vec3],
):
  """Direction of probe ray r this update: the Fibonacci point r under the update's rotation."""
  r = wp.tid()
  if gate[0] == 0:
    return
  dirs[r] = rotations[updates[0] % rotations.shape[0]] @ fibonacci_direction(r, nray)


@wp.struct
class LobeRays:
  """The rays in each texel's lobe, in ray order (`lobe_rays`): texel t's k-th ray `ray[t, k]`
  and its weight `weight[t, k]`, k < `count[t]`; the blends loop over these only."""

  ray: wp.array2d[wp.int32]
  weight: wp.array2d[float]
  count: wp.array1d[wp.int32]


@wp.kernel
def lobe_rays(
  # In:
  dirs: wp.array1d[wp.vec3],
  gate: wp.array1d[int],
  nray: int,
  # Out:
  irradiance: LobeRays,
  distance: LobeRays,
):
  """The rays of texel t's lobe: cosine (irradiance texels: every ray in front of the texel's
  direction), power-50 cosine (distance texels: weights above LOBE_MIN, a cone of ~32 degrees, 7 %
  of the rays: 0.01 % of the lobe's weight dropped). One thread per texel, rays in order (the
  sums keep a fixed order: bit-reproducible bakes)."""
  t = wp.tid()
  if gate[0] == 0:
    return
  nirr = wp.static(IRR_TEXELS * IRR_TEXELS)
  n = int(0)
  if t < nirr:
    d = texel_direction(t, wp.static(IRR_TEXELS))
    for r in range(nray):
      w = wp.dot(d, dirs[r])
      if w > 0.0:
        irradiance.ray[t, n] = r
        irradiance.weight[t, n] = w
        n += 1
    irradiance.count[t] = n
  else:
    d = texel_direction(t - nirr, wp.static(DIST_TEXELS))
    for r in range(nray):
      w = wp.pow(wp.max(0.0, wp.dot(d, dirs[r])), wp.static(DISTANCE_EXPONENT))
      if w > wp.static(LOBE_MIN):
        distance.ray[t - nirr, n] = r
        distance.weight[t - nirr, n] = w
        n += 1
    distance.count[t - nirr] = n


@wp.func
def _sees(
  # Model:
  vol: Volume,
  # In:
  probe: int,
  towards: wp.vec3,
) -> bool:
  """Whether `probe`'s static rays reach `towards` (the mean distance of its distance texel
  nearest that direction covers it, FILTER_REACH): no wall between them."""
  v = towards - probe_position(vol, probe)
  dist = wp.length(v)
  uv = oct_encode(v / wp.max(dist, 1.0e-6))
  n = wp.static(DIST_TEXELS)
  tx = wp.clamp(int((uv[0] + 1.0) * 0.5 * float(n)), 0, n - 1)
  ty = wp.clamp(int((uv[1] + 1.0) * 0.5 * float(n)), 0, n - 1)
  return float(vol.distance[probe, ty * n + tx][0]) * vol.max_distance >= wp.static(FILTER_REACH) * dist


@wp.kernel
def filter_irradiance(
  # Model:
  vol: Volume,
  # Data in:
  src: wp.array2d[wp.vec4h],
  gate: wp.array1d[int],
  rep: wp.array1d[wp.int32],
  # In:
  nworld: int,
  first_group: int,
  # Out:
  target: wp.array2d[wp.vec4h],
):
  """Irradiance texel `texel` of probe `probe` of group `first_group + i`: the 1-2-1 binomial mean
  over its 3 x 3 x 3 grid neighbours that are active, see it both ways (`_sees`: no wall between
  them) and hold light within FILTER_RATIO of its own. The bake's maps hold one set of rays each
  (no temporal mean): this averages the probes' noise (the blotches of a window-lit room, where
  few rays meet the sunlit patch) over a probe spacing (`ProbeVolume.bake`)."""
  i, probe, texel = wp.tid()
  g = first_group + i
  if not group_used(gate, rep, nworld, g) or vol.active[probe] == 0:
    return
  row = g * vol.nprobe
  here = probe_position(vol, probe)
  c = probe_coords(vol, probe)
  own = wp.vec4(src[row + probe, texel])
  lum = own[0] + own[1] + own[2]
  total = own * 8.0
  wsum = float(8.0)
  for k in range(27):
    d = wp.vec3i(k % 3 - 1, (k // 3) % 3 - 1, k // 9 - 1)
    w = float((2 - wp.abs(d[0])) * (2 - wp.abs(d[1])) * (2 - wp.abs(d[2])))
    n = c + d
    if k == 13 or wp.min(n) < 0 or n[0] >= vol.counts[0] or n[1] >= vol.counts[1] or n[2] >= vol.counts[2]:
      continue
    other = probe_index(vol, n)
    if vol.active[other] == 0:
      continue
    v = wp.vec4(src[row + other, texel])
    # A neighbour whose light differs by more than FILTER_RATIO is another region, not noise (a
    # probe outside a window seeing in through it).
    other_lum = v[0] + v[1] + v[2]
    if other_lum > wp.static(FILTER_RATIO) * lum or lum > wp.static(FILTER_RATIO) * other_lum:
      continue
    if wp.abs(v[3] - own[3]) > 0.25:
      continue
    if not _sees(vol, probe, probe_position(vol, other)) or not _sees(vol, other, here):
      continue
    total += v * w
    wsum += w
  target[row + probe, texel] = wp.vec4h(total / wsum)


@wp.kernel
def blend_irradiance_cascade(  # noqa: PLR0915 (2-cascade near/far distance-split bake blend)
  # Model:
  vol: Volume,
  # Data in:
  ray_radiance: wp.array2d[wp.vec4],
  ray_sky: wp.array2d[float],
  lobes: LobeRays,
  portals: portals_lib.PortalTable,
  dirs: wp.array1d[wp.vec3],
  updates: wp.array1d[int],
  gate: wp.array1d[int],
  rep: wp.array1d[wp.int32],
  # In:
  nworld: int,
  nray: int,
  first_group: int,
  first: int,
  # Out:
  near_out: wp.array2d[wp.vec4h],
  far_out: wp.array2d[wp.vec4h],
):
  """2-Cascade RC distance-split bake blend: splits probe rays at `t_split = 0.75 * max(spacing)`
  into local near-field `(J_0, beta_0)` and far-field `(E_1, sky_tot)` so cascade filtering
  smooths ONLY far-field `E_1` across neighbours while preserving sharp near-field bleed."""
  i, probe, texel = wp.tid()
  probe += first
  g = first_group + i
  if not group_used(gate, rep, nworld, g) or vol.active[probe] == 0:
    return
  ray_row = i * vol.nprobe + probe
  row = g * vol.nprobe + probe
  t_split = 0.75 * wp.max(vol.spacing[0], wp.max(vol.spacing[1], vol.spacing[2]))

  wsum = float(0.0)
  lsum = float(0.0)
  max_l = float(0.0)
  max_w = float(0.0)
  max_wl = float(0.0)
  use_portals = portals.nportal > 0
  td = texel_direction(texel, wp.static(IRR_TEXELS))
  origin = probe_position(vol, probe)
  update_seed = wp.static(SEED_STRIDE) * updates[0]
  n_iter = nray if use_portals else lobes.count[texel]
  for k in range(n_iter):
    r = k if use_portals else lobes.ray[texel, k]
    ray = ray_radiance[ray_row, r]
    if ray[3] < 0.0:
      continue
    w = float(0.0)
    if use_portals:
      d, mis_w = _probe_ray_dir(portals, origin, dirs[r], update_seed, probe * nray + r)
      cos_w = wp.dot(td, d)
      if cos_w <= 0.0:
        continue
      w = cos_w * mis_w
    else:
      w = lobes.weight[texel, k]
    sample = wp.vec4(ray[0] * vol.scale, ray[1] * vol.scale, ray[2] * vol.scale, ray_sky[ray_row, r])
    if not wp.isfinite(sample):
      continue
    peak = wp.max(wp.max(sample[0], sample[1]), wp.max(sample[2], 0.0))
    wsum += w
    lsum += w * peak
    if peak > max_l:
      max_l = peak
      max_w = w
      max_wl = w * peak

  cap = _firefly_cap(wsum, lsum, max_w, max_wl)
  j0_sum = wp.vec3(0.0)
  e1_sum = wp.vec3(0.0)
  sky_sum = float(0.0)
  w_far = float(0.0)
  for k in range(n_iter):
    r = k if use_portals else lobes.ray[texel, k]
    ray = ray_radiance[ray_row, r]
    if ray[3] < 0.0:
      continue
    w = float(0.0)
    if use_portals:
      d, mis_w = _probe_ray_dir(portals, origin, dirs[r], update_seed, probe * nray + r)
      cos_w = wp.dot(td, d)
      if cos_w <= 0.0:
        continue
      w = cos_w * mis_w
    else:
      w = lobes.weight[texel, k]
    sample = wp.vec4(ray[0] * vol.scale, ray[1] * vol.scale, ray[2] * vol.scale, ray_sky[ray_row, r])
    if not wp.isfinite(sample):
      continue
    cl = _clamp_sample(sample, cap)
    rgb = wp.vec3(cl[0], cl[1], cl[2])
    sky_sum += cl[3] * w
    if ray[3] < t_split:
      j0_sum += rgb * w
    else:
      e1_sum += rgb * w
      w_far += w

  inv_tot = 1.0 / wp.max(wsum, 1.0e-9)
  j0 = j0_sum * inv_tot
  beta0 = wp.clamp(w_far * inv_tot, 0.0, 1.0)
  e1 = e1_sum / wp.max(w_far, 1.0e-9) if w_far > 1.0e-6 else wp.vec3(0.0)
  sky_tot = wp.clamp(sky_sum * inv_tot, 0.0, 1.0)
  near_out[row, texel] = wp.vec4h(
    wp.vec4(
      wp.clamp(j0[0], 0.0, wp.static(MAP_MAX)),
      wp.clamp(j0[1], 0.0, wp.static(MAP_MAX)),
      wp.clamp(j0[2], 0.0, wp.static(MAP_MAX)),
      beta0,
    )
  )
  far_out[row, texel] = wp.vec4h(
    wp.vec4(
      wp.clamp(e1[0], 0.0, wp.static(MAP_MAX)),
      wp.clamp(e1[1], 0.0, wp.static(MAP_MAX)),
      wp.clamp(e1[2], 0.0, wp.static(MAP_MAX)),
      sky_tot,
    )
  )


@wp.func(inline=True)
def _adaptive_ddgi_blend(
  old: wp.vec4,
  new_rgb: wp.vec3,
  new_sky: float,
  hysteresis: float,
) -> wp.vec4:
  """DDGI adaptive hysteresis blend (Majercik et al. 2019 / RTXGI): preserves full `hysteresis`
  for `rel <= 0.45` (smooth motion and Monte Carlo variance), smoothly drops toward
  `min(hysteresis, 0.35)` for large jumps (`rel >= 0.85`), and keeps static `sky_seen` visibility
  ultra-stable (`h_sky >= 0.98`)."""
  if hysteresis <= 0.0:
    return wp.vec4(
      wp.clamp(new_rgb[0], 0.0, wp.static(MAP_MAX)),
      wp.clamp(new_rgb[1], 0.0, wp.static(MAP_MAX)),
      wp.clamp(new_rgb[2], 0.0, wp.static(MAP_MAX)),
      wp.clamp(new_sky, 0.0, 1.0),
    )
  h = hysteresis
  dr = wp.abs(new_rgb[0] - old[0])
  dg = wp.abs(new_rgb[1] - old[1])
  db = wp.abs(new_rgb[2] - old[2])
  max_diff = wp.max(dr, wp.max(dg, db))
  peak_old = wp.max(old[0], wp.max(old[1], old[2]))
  peak_new = wp.max(new_rgb[0], wp.max(new_rgb[1], new_rgb[2]))
  peak_max = wp.max(peak_old, wp.max(peak_new, 1.0e-7))
  rel = max_diff / peak_max
  if rel > 0.45:
    t_drop = wp.clamp((rel - 0.45) / 0.40, 0.0, 1.0)
    s_drop = t_drop * t_drop * (3.0 - 2.0 * t_drop)
    h = h * (1.0 - s_drop) + wp.min(h, 0.35) * s_drop
  h_sky = wp.max(hysteresis, 0.98)
  mixed_rgb = new_rgb * (1.0 - h) + wp.vec3(old[0], old[1], old[2]) * h
  mixed_sky = new_sky * (1.0 - h_sky) + old[3] * h_sky
  return wp.vec4(
    wp.clamp(mixed_rgb[0], 0.0, wp.static(MAP_MAX)),
    wp.clamp(mixed_rgb[1], 0.0, wp.static(MAP_MAX)),
    wp.clamp(mixed_rgb[2], 0.0, wp.static(MAP_MAX)),
    wp.clamp(mixed_sky, 0.0, 1.0),
  )


@wp.func(inline=True)
def _filter_irradiance_cascade_texel(
  vol: Volume,
  near_buf: wp.array2d[wp.vec4h],
  far_buf: wp.array2d[wp.vec4h],
  row: int,
  probe: int,
  texel: int,
  old: wp.vec4,
  hysteresis: float,
) -> wp.vec4h:
  """Filters far-field cascade `E_1` across visible 3x3x3 neighbours, recomposes
  `E = J_0 + beta_0 * E_1_filtered`, and blends temporally with `_adaptive_ddgi_blend`."""
  here = probe_position(vol, probe)
  c = probe_coords(vol, probe)
  near = wp.vec4(near_buf[row + probe, texel])
  own_far = wp.vec4(far_buf[row + probe, texel])
  j0 = wp.vec3(near[0], near[1], near[2])
  beta0 = near[3]
  e_out = j0
  sky_out = own_far[3]
  if beta0 > 1.0e-5:
    lum = own_far[0] + own_far[1] + own_far[2]
    w0 = 8.0 * beta0
    total = wp.vec3(own_far[0], own_far[1], own_far[2]) * w0
    sky_acc = own_far[3] * w0
    wsum = w0
    for k in range(27):
      d = wp.vec3i(k % 3 - 1, (k // 3) % 3 - 1, k // 9 - 1)
      w = float((2 - wp.abs(d[0])) * (2 - wp.abs(d[1])) * (2 - wp.abs(d[2])))
      n = c + d
      if k == 13 or wp.min(n) < 0 or n[0] >= vol.counts[0] or n[1] >= vol.counts[1] or n[2] >= vol.counts[2]:
        continue
      other = probe_index(vol, n)
      if vol.active[other] == 0:
        continue
      other_beta = float(near_buf[row + other, texel][3])
      if other_beta <= 1.0e-5:
        continue
      v = wp.vec4(far_buf[row + other, texel])
      other_lum = v[0] + v[1] + v[2]
      if other_lum > wp.static(FILTER_RATIO) * lum or lum > wp.static(FILTER_RATIO) * other_lum:
        continue
      if wp.abs(v[3] - own_far[3]) > 0.25:
        continue
      if not _sees(vol, probe, probe_position(vol, other)) or not _sees(vol, other, here):
        continue
      w_eff = w * other_beta
      total += wp.vec3(v[0], v[1], v[2]) * w_eff
      sky_acc += v[3] * w_eff
      wsum += w_eff
    e1_filt = total / wsum
    e_out = j0 + e1_filt * beta0
    sky_out = sky_acc / wsum
  return wp.vec4h(_adaptive_ddgi_blend(old, e_out, sky_out, hysteresis))


@wp.kernel
def filter_irradiance_cascade(
  # Model:
  vol: Volume,
  # Data in:
  near_buf: wp.array2d[wp.vec4h],
  far_buf: wp.array2d[wp.vec4h],
  gate: wp.array1d[int],
  rep: wp.array1d[wp.int32],
  # In:
  nworld: int,
  first_group: int,
  hysteresis: float,
  # Out:
  target: wp.array2d[wp.vec4h],
):
  """Filters ONLY the far-field cascade `E_1` across visible 3x3x3 neighbours, recomposes
  `E = J_0 + beta_0 * E_1_filtered` (exact white-furnace energy conservation, sharp local bleed),
  and blends temporally into `target` with adaptive DDGI hysteresis (`hysteresis == 0`: replace)."""
  i, probe, texel = wp.tid()
  g = first_group + i
  if not group_used(gate, rep, nworld, g) or vol.active[probe] == 0:
    return
  row = g * vol.nprobe
  old = wp.vec4(target[row + probe, texel])
  target[row + probe, texel] = _filter_irradiance_cascade_texel(
    vol, near_buf, far_buf, row, probe, texel, old, hysteresis
  )


@wp.kernel
def filter_irradiance_cascade_dev(
  # Model:
  vol: Volume,
  # Data in:
  near_buf: wp.array2d[wp.vec4h],
  far_buf: wp.array2d[wp.vec4h],
  gate: wp.array1d[int],
  rep: wp.array1d[wp.int32],
  hysteresis_buf: wp.array1d[float],
  # In:
  nworld: int,
  first_group: int,
  # Out:
  target: wp.array2d[wp.vec4h],
):
  """Device-hysteresis variant of `filter_irradiance_cascade`: reads adaptive hysteresis from
  `hysteresis_buf[0]` with zero host syncs (CUDA-graph capturable)."""
  i, probe, texel = wp.tid()
  g = first_group + i
  if not group_used(gate, rep, nworld, g) or vol.active[probe] == 0:
    return
  row = g * vol.nprobe
  old = wp.vec4(target[row + probe, texel])
  target[row + probe, texel] = _filter_irradiance_cascade_texel(
    vol, near_buf, far_buf, row, probe, texel, old, hysteresis_buf[0]
  )


@wp.func(inline=True)
def _probe_ray_dir(
  # Model:
  portals: portals_lib.PortalTable,
  # In:
  origin: wp.vec3,
  base_dir: wp.vec3,
  update_seed: int,
  stream: int,
) -> tuple[wp.vec3, float]:
  """Direction and MIS weight for a probe ray (25% portal / 75% sphere MIS with portals, else
  `(base_dir, 1.0)`)."""
  if portals.nportal <= 0:
    return base_dir, 1.0
  u_pick = ray_seeds.hash_float(update_seed, stream * 3 + 1)
  u1 = ray_seeds.hash_float(update_seed, stream * 3 + 2)
  u2 = ray_seeds.hash_float(update_seed, stream * 3 + 3)
  return portals_lib.sample_sphere_mis(portals, origin, base_dir, u_pick, u1, u2)


@wp.kernel
def bounce_hits(
  # Model:
  vol: Volume,
  # Data in:
  dirs: wp.array1d[wp.vec3],
  hits: RayHits,
  portals: portals_lib.PortalTable,
  updates: wp.array1d[int],
  gate: wp.array1d[int],
  rep: wp.array1d[wp.int32],
  # In:
  nworld: int,
  nray: int,
  first_group: int,
  first: int,
  # Out:
  ray_radiance: wp.array2d[wp.vec4],
):
  """Ray r of probe `first + probe` of group `first_group + i` lit again from its `RayHit`: its
  light without the bounce plus the bounce's weight times the volume's irradiance now (a bake's
  update after the traced one: one more bounce, no ray traced). The hit distance stays."""
  i, probe, r = wp.tid()
  probe += first
  g = first_group + i
  if not group_used(gate, rep, nworld, g):
    return
  row = i * vol.nprobe + probe
  light = hits.fixed[row, r]
  at = hits.at[row, r]
  if at >= 0.0:
    n = hits.normals[row, r]
    origin = probe_position(vol, probe)
    d, _w = _probe_ray_dir(portals, origin, dirs[r], wp.static(SEED_STRIDE) * updates[0], probe * nray + r)
    e = irradiance(vol, rep[g], origin + d * at, unpack_unit(n[0]), unpack_unit(n[1]))
    light += wp.cw_mul(wp.vec3(hits.weight[row, r]), wp.vec3(e[0], e[1], e[2]))
  ray_radiance[row, r] = wp.vec4(light[0], light[1], light[2], ray_radiance[row, r][3])


@wp.func(inline=True)
def _firefly_cap(wsum: float, lsum: float, max_w: float, max_wl: float) -> float:
  """Scale-invariant per-ray radiance cap (`FIREFLY_RATIO` x top-1 trimmed lobe mean)."""
  mean_all = lsum / wp.max(wsum, 1.0e-9)
  rem_w = wsum - max_w
  trimmed = wp.where(rem_w > 1.0e-9, wp.max(lsum - max_wl, 0.0) / wp.max(rem_w, 1.0e-9), mean_all)
  base_lum = wp.where(trimmed > 1.0e-6 * mean_all, trimmed, mean_all)
  return wp.min(base_lum * wp.static(FIREFLY_RATIO), wp.static(MAP_MAX))


@wp.func(inline=True)
def _clamp_sample(sample: wp.vec4, cap: float) -> wp.vec4:
  """Hue-preserving per-ray firefly clamp on RGB channels (leaves sky visibility untouched)."""
  peak = wp.max(wp.max(sample[0], sample[1]), wp.max(sample[2], 0.0))
  if peak > cap and cap > 0.0:
    s = cap / peak
    return wp.vec4(sample[0] * s, sample[1] * s, sample[2] * s, sample[3])
  return sample


@wp.func
def _blend_lobe_rays(
  ray_radiance: wp.array2d[wp.vec4],
  ray_sky: wp.array2d[float],
  lobes: LobeRays,
  vol_scale: float,
  ray_row: int,
  texel: int,
) -> tuple[wp.vec4, float]:
  """Two-pass firefly-clamped cosine-lobe accumulation without portals."""
  total = wp.vec4(0.0)
  wsum = float(0.0)
  lsum = float(0.0)
  max_l = float(0.0)
  max_w = float(0.0)
  max_wl = float(0.0)
  cnt = lobes.count[texel]
  for k in range(cnt):
    r = lobes.ray[texel, k]
    ray = ray_radiance[ray_row, r]
    if ray[3] < 0.0:
      continue
    sample = wp.vec4(ray[0] * vol_scale, ray[1] * vol_scale, ray[2] * vol_scale, ray_sky[ray_row, r])
    if not wp.isfinite(sample):
      continue
    w = lobes.weight[texel, k]
    peak = wp.max(wp.max(sample[0], sample[1]), wp.max(sample[2], 0.0))
    wsum += w
    lsum += w * peak
    if peak > max_l:
      max_l = peak
      max_w = w
      max_wl = w * peak
  cap = _firefly_cap(wsum, lsum, max_w, max_wl)
  for k in range(cnt):
    r = lobes.ray[texel, k]
    ray = ray_radiance[ray_row, r]
    if ray[3] < 0.0:
      continue
    sample = wp.vec4(ray[0] * vol_scale, ray[1] * vol_scale, ray[2] * vol_scale, ray_sky[ray_row, r])
    if not wp.isfinite(sample):
      continue
    total += _clamp_sample(sample, cap) * lobes.weight[texel, k]
  return total, wsum


@wp.func
def _blend_portal_rays(
  vol: Volume,
  ray_radiance: wp.array2d[wp.vec4],
  ray_sky: wp.array2d[float],
  portals: portals_lib.PortalTable,
  dirs: wp.array1d[wp.vec3],
  update_seed: int,
  ray_row: int,
  probe: int,
  texel: int,
  nray: int,
) -> tuple[wp.vec4, float]:
  """Two-pass firefly-clamped MIS portal accumulation."""
  td = texel_direction(texel, wp.static(IRR_TEXELS))
  origin = probe_position(vol, probe)
  total = wp.vec4(0.0)
  wsum = float(0.0)
  lsum = float(0.0)
  max_l = float(0.0)
  max_w = float(0.0)
  max_wl = float(0.0)
  for r in range(nray):
    ray = ray_radiance[ray_row, r]
    if ray[3] < 0.0:
      continue
    d, mis_w = _probe_ray_dir(portals, origin, dirs[r], update_seed, probe * nray + r)
    cos_w = wp.dot(td, d)
    if cos_w <= 0.0:
      continue
    sample = wp.vec4(ray[0] * vol.scale, ray[1] * vol.scale, ray[2] * vol.scale, ray_sky[ray_row, r])
    if not wp.isfinite(sample):
      continue
    w = cos_w * mis_w
    peak = wp.max(wp.max(sample[0], sample[1]), wp.max(sample[2], 0.0))
    wsum += w
    lsum += w * peak
    if peak > max_l:
      max_l = peak
      max_w = w
      max_wl = w * peak
  cap = _firefly_cap(wsum, lsum, max_w, max_wl)
  for r in range(nray):
    ray = ray_radiance[ray_row, r]
    if ray[3] < 0.0:
      continue
    d, mis_w = _probe_ray_dir(portals, origin, dirs[r], update_seed, probe * nray + r)
    cos_w = wp.dot(td, d)
    if cos_w <= 0.0:
      continue
    sample = wp.vec4(ray[0] * vol.scale, ray[1] * vol.scale, ray[2] * vol.scale, ray_sky[ray_row, r])
    if not wp.isfinite(sample):
      continue
    total += _clamp_sample(sample, cap) * (cos_w * mis_w)
  return total, wsum


@wp.kernel
def blend_irradiance(
  # Model:
  vol: Volume,
  # Data in:
  ray_radiance: wp.array2d[wp.vec4],
  ray_sky: wp.array2d[float],
  lobes: LobeRays,
  portals: portals_lib.PortalTable,
  dirs: wp.array1d[wp.vec3],
  updates: wp.array1d[int],
  gate: wp.array1d[int],
  rep: wp.array1d[wp.int32],
  # In:
  nworld: int,
  nray: int,
  first_group: int,
  first: int,
  hysteresis: float,
  # Out:
  target: wp.array2d[wp.vec4h],
):
  """Blends the ray results of probe `first + probe` of group `first_group + i` (ray rows: the
  groups from `first_group`) into irradiance texel `texel` of `target` with hysteresis."""
  i, probe, texel = wp.tid()
  probe += first
  g = first_group + i
  if not group_used(gate, rep, nworld, g) or vol.active[probe] == 0:
    return
  h = hysteresis
  ray_row = i * vol.nprobe + probe
  row = g * vol.nprobe + probe
  if portals.nportal <= 0:
    total, wsum = _blend_lobe_rays(ray_radiance, ray_sky, lobes, vol.scale, ray_row, texel)
  else:
    update_seed = wp.static(SEED_STRIDE) * updates[0]
    total, wsum = _blend_portal_rays(vol, ray_radiance, ray_sky, portals, dirs, update_seed, ray_row, probe, texel, nray)
  result = total / wp.max(wsum, 1.0e-9)
  old = wp.vec4(target[row, texel])
  target[row, texel] = wp.vec4h(
    _adaptive_ddgi_blend(old, wp.vec3(result[0], result[1], result[2]), result[3], h)
  )


@wp.kernel
def accumulate_static(
  # Model:
  vol: Volume,
  # Data in:
  ray_radiance: wp.array2d[wp.vec4],
  distance: LobeRays,
  # In:
  first: int,
  # Out:
  distance_sum: wp.array2d[wp.vec3],
):
  """Adds the static rays of probe `first + tid` to the weighted sums of its distance texel
  `texel` (distance, distance², weight): the static bake pools all its ray sets before dividing
  (`resolve_static`)."""
  probe, texel = wp.tid()
  probe += first
  if vol.active[probe] == 0:
    return
  acc = wp.vec3(0.0)
  for k in range(distance.count[texel]):
    dist = wp.min(wp.abs(ray_radiance[probe, distance.ray[texel, k]][3]), vol.max_distance)
    if not wp.isfinite(dist):
      continue
    w = distance.weight[texel, k]
    acc += wp.vec3(dist * w, dist * dist * w, w)
  distance_sum[probe, texel] = distance_sum[probe, texel] + acc


@wp.kernel
def resolve_static(
  # Data in:
  distance_sum: wp.array2d[wp.vec3],
  # Out:
  vol: Volume,
):
  """The static bake's distance moments of probe `probe`'s texel `texel` from its pooled sums."""
  probe, texel = wp.tid()
  d = distance_sum[probe, texel]
  # In units of the volume's max distance (`Volume.distance`: float16 squares overflow past 256 m).
  inv = 1.0 / wp.max(d[2], 1.0e-9)
  unit = 1.0 / vol.max_distance
  vol.distance[probe, texel] = wp.vec2h(wp.float16(d[0] * inv * unit), wp.float16(d[1] * inv * unit * unit))


@wp.func
def texel_centre(
  # Model:
  cube: Cube,
  # In:
  i: int,
  j: int,
  k: int,
) -> wp.vec3:
  """World position of the centre of cube texel (k, j, i)."""
  cell = wp.vec3(1.0 / cube.inv_cell[0], 1.0 / cube.inv_cell[1], 1.0 / cube.inv_cell[2])
  return cube.origin + wp.cw_mul(cell, wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5))


@wp.func
def _face_axis(
  # In:
  face: int,
) -> wp.vec3:
  """Unit axis of cube face `face` (2 a: +axis a, 2 a + 1: -axis a)."""
  axis = wp.vec3(0.0)
  axis[face // 2] = wp.where(face % 2 == 0, 1.0, -1.0)
  return axis


@wp.func
def contact_open(
  # Data in:
  ao: wp.array4d[wp.uint8],
  # In:
  i: int,
  j: int,
  k: int,
  face: int,
) -> float:
  """The open share (0-1) of texel (k, j, i)'s face `face` (`ao_kernel`)."""
  return float(ao[k, j, i, face]) * wp.static(1.0 / 255.0)


@wp.kernel
def resample_cube(
  # Model:
  vol: Volume,
  # Data in:
  gate: wp.array1d[int],
  rep: wp.array1d[wp.int32],
  ao: wp.array4d[wp.uint8],
  # In:
  nworld: int,
  row0: int,
  # Out:
  texels: wp.array4d[wp.float16],
):
  """Ambient-cube texel (k, j, i) of row row0 + r = k * ny + j of group g's six slabs (row0:
  the first row of a CPU band, `volume.ProbeVolume.refresh`): the probe lookup at
  the texel centre for each axis normal, biased along it by the normal bias; a face the probes do
  not see is flagged invalid (`cube.store_texel`, dilated by `cube.CubeTexture.finish`). Only the
  groups that updated (`group_used`)."""
  g, r, i = wp.tid()
  if not group_used(gate, rep, nworld, g):
    return
  cube = vol.cube
  k, j = (row0 + r) // cube.counts[1], (row0 + r) % cube.counts[1]
  p = texel_centre(cube, i, j, k)
  sight = wall_channel(cube, i, j, k, 3)
  row = g * vol.nprobe
  nfaces = int(FACES)
  for face in range(nfaces):
    axis = _face_axis(face)
    p_back = p - axis * cube.bias
    v, seen = lookup(vol, row, p_back, p, p, axis, sight)
    c_open = contact_open(ao, i, j, k, face)
    v = wp.vec4(v[0] * c_open, v[1] * c_open, v[2] * c_open, v[3])
    write_texel(cube, g * wp.static(FACES) + face, k, j, i, store_texel(v, seen >= wp.static(VISIBLE_MIN), 3), texels)


@wp.kernel
def advance(
  # In:
  gate: wp.array1d[int],
  count: int,
  # Out:
  updates: wp.array1d[int],
):
  """Counts `count` gated updates (the next one uses the next rotation and seed)."""
  if gate[0] != 0:
    updates[0] = updates[0] + count


@wp.kernel
def restart(
  # In:
  gate: wp.array1d[int],
  count: int,
  # Out:
  updates: wp.array1d[int],
):
  """Sets the update count to `count` when the gate is set (a gated cold re-bake)."""
  if gate[0] != 0:
    updates[0] = count


@wp.kernel
def set_basis_active(
  # In:
  gate: wp.array1d[int],
  active: int,
  row: int,
  # Out:
  extras: wp.array1d[GiExtras],
):
  """Sets whether probe lookups read the linear basis slabs (`GiExtras.basis_active` of element
  `row`: a page's) when the gate is set (a gated cold re-bake)."""
  if gate[0] != 0:
    ex = extras[row]
    ex.basis_active = active
    extras[row] = ex


@wp.kernel
def clear_maps(
  # In:
  gate: wp.array1d[int],
  # Out:
  maps: wp.array2d[wp.vec4h],
):
  """Zeroes probe maps when the gate is set (a gated cold re-bake)."""
  i, j = wp.tid()
  if gate[0] != 0:
    maps[i, j] = wp.vec4h()


@wp.kernel
def clear_texels(
  # In:
  gate: wp.array1d[int],
  # Out:
  texels: wp.array4d[wp.float16],
):
  """Zeroes cube texels (every channel of each (i, j, k)) when the gate is set (a gated cold
  re-bake)."""
  i, j, k = wp.tid()
  if gate[0] != 0:
    for c in range(texels.shape[3]):
      texels[i, j, k, c] = wp.float16(0.0)


@wp.struct
class SurveyLaunch:
  """One survey launch: `npoint` points from `first` (their `origins`, those still `moving`),
  RELOCATE_RAYS fixed directions each, glass (`see_through`) passed; out: per ray its first hit
  as SURVEY_NONE / SURVEY_BACK / SURVEY_FRONT (`kinds`) and its distance (`dists`)."""

  see_through: wp.array1d[wp.int32]
  origins: wp.array1d[wp.vec3]
  moving: wp.array1d[wp.int32]
  first: int
  npoint: int
  kinds: wp.array2d[wp.int32]
  dists: wp.array2d[float]


@wp.kernel
def probe_positions(
  # Model:
  vol: Volume,
  # Out:
  out: wp.array1d[wp.vec3],
):
  """Probe tid's position (grid point + relocation offset)."""
  out[wp.tid()] = probe_position(vol, wp.tid())


@wp.kernel
def relocate_step(  # noqa: C901, PLR0915 (two-pass Boyer-Moore closed-solid relocation)
  # Data in:
  kinds: wp.array2d[wp.int32],
  dists: wp.array2d[float],
  # In:
  last: int,
  first: int,
  # Out:
  moving: wp.array1d[wp.int32],
  origins: wp.array1d[wp.vec3],
  vol: Volume,
):
  """Probe `first + tid`, still moving, from its survey (`survey_kernel`, from `origins`):
  inside (mostly back faces) it moves to the closest back face, else away from a front face closer
  than MIN_FRONT spacing, at most 0.45 spacing from its grid point; it stops
  (classified: inactive when still inside) when it does not move or on the `last` step. The survey
  is a pure function of the position, so a probe that did not move has converged."""
  probe = first + wp.tid()
  if moving[probe] == 0:
    return
  backfaces = int(0)
  closest_back = float(1.0e27)
  closest_back_dir = wp.vec3(0.0)
  closest_front = float(1.0e27)
  closest_front_dir = wp.vec3(0.0)
  ts_closest_front = float(1.0e27)
  ts_closest_front_dir = wp.vec3(0.0)
  # Boyer-Moore majority vote over two-sided backface instance IDs to detect closed double-sided
  # USD solids (spheres, furniture, bathtubs, thick walls) without misclassifying open sheets or
  # multi-instance outward-wound rooms.
  maj_inst = int(0)
  maj_votes = int(0)
  nrays = int(RELOCATE_RAYS)
  for r in range(nrays):
    raw_k = kinds[probe, r]
    kind = raw_k & 3
    dist = dists[probe, r]
    if kind == wp.static(SURVEY_BACK):
      backfaces += 1
      if dist < closest_back:
        closest_back = dist
        closest_back_dir = fibonacci_direction(r, wp.static(RELOCATE_RAYS))
    elif kind == wp.static(SURVEY_FRONT):
      if dist < closest_front:
        closest_front = dist
        closest_front_dir = fibonacci_direction(r, wp.static(RELOCATE_RAYS))
    elif kind == wp.static(SURVEY_TWOSIDED_BACK):
      inst = raw_k >> 2
      if inst > 0:
        if maj_votes == 0:
          maj_inst = inst
          maj_votes = 1
        elif inst == maj_inst:
          maj_votes += 1
        else:
          maj_votes -= 1
      if dist < ts_closest_front:
        ts_closest_front = dist
        ts_closest_front_dir = fibonacci_direction(r, wp.static(RELOCATE_RAYS))
  enclosed_solid = False
  if maj_inst > 0:
    maj_count = int(0)
    maj_dir_sum = wp.vec3(0.0)
    maj_cback = float(1.0e27)
    maj_cback_dir = wp.vec3(0.0)
    for r in range(nrays):
      raw_k = kinds[probe, r]
      if (raw_k & 3) == wp.static(SURVEY_TWOSIDED_BACK) and (raw_k >> 2) == maj_inst:
        d = fibonacci_direction(r, wp.static(RELOCATE_RAYS))
        dist = dists[probe, r]
        maj_count += 1
        maj_dir_sum += d
        if dist < maj_cback:
          maj_cback = dist
          maj_cback_dir = d
    # Closed solid enclosure: > 50% of survey rays hit back faces of the SAME instance from all
    # around the probe (an open planar wall or wavy curtain covers at most one hemisphere:
    # |sum(d)| / count >= 0.50; multi-instance outward-wound rooms split across 6 instances).
    if maj_count > (wp.static(RELOCATE_RAYS) // 2) and wp.length(maj_dir_sum) < 0.45 * float(maj_count):
      enclosed_solid = True
      backfaces += maj_count
      if maj_cback < closest_back:
        closest_back = maj_cback
        closest_back_dir = maj_cback_dir
  if not enclosed_solid and ts_closest_front < closest_front:
    closest_front = ts_closest_front
    closest_front_dir = ts_closest_front_dir
  fraction = float(backfaces) / float(wp.static(RELOCATE_RAYS))
  min_spacing = wp.min(vol.spacing[0], wp.min(vol.spacing[1], vol.spacing[2]))
  min_front = wp.static(MIN_FRONT) * min_spacing
  offset = vol.offset[probe]
  full = offset
  moved = False
  if last == 0:
    if fraction > wp.static(BACKFACE_FRACTION):
      full = offset + closest_back_dir * (closest_back + 0.5 * min_front)
      moved = True
    elif closest_front < min_front:
      full = offset - closest_front_dir * (min_front - closest_front)
      moved = True
  # Clamp onto the 0.45 spacing ellipsoid instead of aborting so near-wall probes still escape.
  normalized = wp.cw_div(full, vol.spacing)
  norm_sq = wp.dot(normalized, normalized)
  if moved and norm_sq >= 0.45 * 0.45:
    scale_lim = 0.449 / wp.sqrt(norm_sq)
    full = full * scale_lim
    if wp.length(full - offset) <= 0.02 * min_spacing:
      moved = False
  if moved:
    vol.offset[probe] = full
    origins[probe] = grid_position(vol, probe) + full
  else:
    moving[probe] = 0
    vol.active[probe] = wp.where(fraction > wp.static(BACKFACE_FRACTION), 0, 1)


@wp.struct
class WallsLaunch:
  """One walls launch: every texel of volume `vol`'s cube, glass (`see_through`) passed; out:
  the walls array (`cube.Cube.walls`)."""

  vol: Volume
  see_through: wp.array1d[wp.int32]
  walls: wp.array4d[wp.uint16]


@wp.func
def _run(
  # Data in:
  walls: wp.array4d[wp.uint16],
  # In:
  start: wp.vec3i,
  a: int,
  step: int,
) -> int:
  """Inside texels from `start` (inside a solid) along axis `a` (`step` +-1) before the solid ends
  (an outside texel, the box's end, or a surface into another solid), at most COMPACT_TEXELS + 1."""
  at = wp.vec3i(start[0], start[1], start[2])
  n = walls.shape[2 - a]
  count = int(0)
  nsteps = int(COMPACT_TEXELS + 1)
  for _t in range(nsteps):
    if at[a] + step < 0 or at[a] + step >= n:
      return count
    if free_distance(int(walls[at[2], at[1], at[0], a]), step > 0) < 1.0:
      # A surface before the next texel: this solid ends (the next one is outside or another
      # solid's interior).
      return count
    at[a] = at[a] + step
    if (int(walls[at[2], at[1], at[0], 3]) >> wp.static(INSIDE_BIT)) & 1 == 0:
      return count
    count += 1
  return count


@wp.func
def _run_dir(
  # Data in:
  walls: wp.array4d[wp.uint16],
  # In:
  start: wp.vec3i,
  dx: int,
  dy: int,
  dz: int,
) -> int:
  """Inside texels from `start` along cardinal or face-diagonal step `(dx, dy, dz)` before the
  solid ends, at most COMPACT_TEXELS + 1."""
  at = wp.vec3i(start[0], start[1], start[2])
  nx = walls.shape[2]
  ny = walls.shape[1]
  nz = walls.shape[0]
  count = int(0)
  nsteps = int(COMPACT_TEXELS + 1)
  for _t in range(nsteps):
    nx_i = at[0] + dx
    ny_j = at[1] + dy
    nz_k = at[2] + dz
    if nx_i < 0 or nx_i >= nx or ny_j < 0 or ny_j >= ny or nz_k < 0 or nz_k >= nz:
      return count
    # Cardinal steps check the exact wall distance; diagonal steps check that the destination
    # texel is still inside a solid (catches 45-degree sloped walls and roofs!).
    if dx != 0 and dy == 0 and dz == 0:
      if free_distance(int(walls[at[2], at[1], at[0], 0]), dx > 0) < 1.0:
        return count
    elif dy != 0 and dx == 0 and dz == 0:
      if free_distance(int(walls[at[2], at[1], at[0], 1]), dy > 0) < 1.0:
        return count
    elif dz != 0 and dx == 0 and dy == 0:
      if free_distance(int(walls[at[2], at[1], at[0], 2]), dz > 0) < 1.0:
        return count
    at = wp.vec3i(nx_i, ny_j, nz_k)
    if (int(walls[at[2], at[1], at[0], 3]) >> wp.static(INSIDE_BIT)) & 1 == 0:
      return count
    count += 1
  return count


@wp.kernel
def compact_solids(
  # Out:
  walls: wp.array4d[wp.uint16],
):
  """Texel (k, j, i) inside a solid: `cube.COMPACT_BIT` when its solid is compact (spheres,
  furniture, bathtubs, cushions), rejecting walls, floors, ceilings, sloped 45-degree walls
  (checked via 3 cardinal + 6 face-diagonal directions), and tall thin room dividers."""
  k, j, i = wp.tid()
  bits = int(walls[k, j, i, 3])
  if (bits >> wp.static(INSIDE_BIT)) & 1 == 0:
    return
  c = wp.vec3i(i, j, k)
  lim = wp.static(COMPACT_TEXELS)
  rx = 1 + _run_dir(walls, c, 1, 0, 0) + _run_dir(walls, c, -1, 0, 0)
  ry = 1 + _run_dir(walls, c, 0, 1, 0) + _run_dir(walls, c, 0, -1, 0)
  rz = 1 + _run_dir(walls, c, 0, 0, 1) + _run_dir(walls, c, 0, 0, -1)
  # Tall thin vertical divider / wall / closet cap: spans > lim vertically and is thin horizontally.
  if rz > lim and (rx <= 3 or ry <= 3):
    return
  long_dirs = (1 if rx > lim else 0) + (1 if ry > lim else 0) + (1 if rz > lim else 0)
  if long_dirs >= 2:
    return
  # Also check the 6 face-diagonal directions to reject 45-degree sloped walls, ramps & roofs!
  if 1 + _run_dir(walls, c, 1, 1, 0) + _run_dir(walls, c, -1, -1, 0) > lim:
    long_dirs += 1
  if 1 + _run_dir(walls, c, 1, -1, 0) + _run_dir(walls, c, -1, 1, 0) > lim:
    long_dirs += 1
  if 1 + _run_dir(walls, c, 1, 0, 1) + _run_dir(walls, c, -1, 0, -1) > lim:
    long_dirs += 1
  if 1 + _run_dir(walls, c, 1, 0, -1) + _run_dir(walls, c, -1, 0, 1) > lim:
    long_dirs += 1
  if 1 + _run_dir(walls, c, 0, 1, 1) + _run_dir(walls, c, 0, -1, -1) > lim:
    long_dirs += 1
  if 1 + _run_dir(walls, c, 0, 1, -1) + _run_dir(walls, c, 0, -1, 1) > lim:
    long_dirs += 1
  if long_dirs >= 2:
    return
  walls[k, j, i, 3] = wp.uint16(bits | (1 << wp.static(COMPACT_BIT)))


@wp.kernel
def compact_neighbours(
  # Out:
  walls: wp.array4d[wp.uint16],
):
  """Texel (k, j, i) outside solids: bit `cube.SOLID_SHIFT` + d when its neighbour along direction
  d (2 a: +a, 2 a + 1: -a) is inside a compact solid (`compact_solids`): a footprint may reach it
  without a leak."""
  k, j, i = wp.tid()
  bits = int(walls[k, j, i, 3])
  if (bits >> wp.static(INSIDE_BIT)) & 1 != 0:
    return
  n = wp.vec3i(walls.shape[2], walls.shape[1], walls.shape[0])
  ndirs = int(6)
  for d in range(ndirs):
    a = d // 2
    near = wp.vec3i(i, j, k)
    near[a] = near[a] + wp.where(d % 2 == 0, 1, -1)
    if near[a] >= 0 and near[a] < n[a]:
      if (int(walls[near[2], near[1], near[0], 3]) >> wp.static(COMPACT_BIT)) & 1 != 0:
        bits = bits | (1 << (wp.static(SOLID_SHIFT) + d))
  walls[k, j, i, 3] = wp.uint16(bits)


@wp.kernel
def near_walls(
  # Data in:
  walls: wp.array4d[wp.uint16],
  # Out:
  ao: wp.array4d[wp.uint8],
  near: wp.array1d[wp.int32],
):
  """Texel (k, j, i): open contact occlusion (255 per face), and whether `ao_kernel` traces it: 1
  outside solids where an axis meets a wall within a texel (else nothing close: the probes' own
  occlusion holds)."""
  k, j, i = wp.tid()
  nfaces = int(FACES)
  for f in range(nfaces):
    ao[k, j, i, f] = wp.uint8(255)
  t = (k * walls.shape[1] + j) * walls.shape[2] + i
  near[t] = 0
  if (int(walls[k, j, i, 3]) >> wp.static(INSIDE_BIT)) & 1 != 0:
    return
  for a in range(3):
    raw = int(walls[k, j, i, a])
    if free_distance(raw, True) < 1.0 or free_distance(raw, False) < 1.0:
      near[t] = 1


@wp.kernel
def list_cells(
  # Data in:
  flags: wp.array1d[wp.int32],
  index: wp.array1d[wp.int32],
  # In:
  nx: int,
  ny: int,
  # Out:
  cells: wp.array1d[wp.vec3i],
):
  """The (i, j, k) of flagged texel t at its place in the exclusive scan `index`."""
  t = wp.tid()
  if flags[t] != 0:
    cells[index[t]] = wp.vec3i(t % nx, (t // nx) % ny, t // (nx * ny))


@wp.struct
class AoLaunch:
  """One contact-occlusion launch: the listed texels `cells` of cube `cube`, AO_RAYS fixed rays
  each reaching `reach`, glass and emitters (`see_through`) passed; out: the contact occlusion
  per texel face (`ao`)."""

  cube: Cube
  see_through: wp.array1d[wp.int32]
  cells: wp.array1d[wp.vec3i]
  reach: float
  ao: wp.array4d[wp.uint8]


@wp.struct
class StaticLaunch:
  """One static-bake launch: `nprobe` probes from `first` of a volume, `nray` rays each along
  `dirs`, at most `length` long, window glass (`see_through`) passed; out: per ray the hit
  distance (negative: a back face; MISS_DISTANCE: none)."""

  origin: wp.vec3
  spacing: wp.vec3
  counts: wp.vec3i
  offset: wp.array1d[wp.vec3]
  active: wp.array1d[wp.int32]
  see_through: wp.array1d[wp.int32]
  dirs: wp.array1d[wp.vec3]
  length: float
  first: int
  nprobe: int
  nray: int
  ray_radiance: wp.array2d[wp.vec4]


@wp.struct
class ProbeLaunch:
  """One probe-ray launch of an update: `nprobe` probes from `first` of the launch's groups from
  `first_group`, `nray` rays each, the update's directions and counter, its gate, the groups'
  representative worlds; out: the ray results and, unless empty, their hits (`RayHits`)."""

  dirs: wp.array1d[wp.vec3]
  updates: wp.array1d[int]
  gate: wp.array1d[int]
  rep: wp.array1d[wp.int32]
  nworld: int
  nray: int
  spread: float
  first_group: int
  first: int
  nprobe: int
  ray_radiance: wp.array2d[wp.vec4]
  ray_sky: wp.array2d[float]
  hits: RayHits
  portals: portals_lib.PortalTable


@wp.struct
class RelightLaunch:
  """One per-world relight launch: `ncell` cells x `nsample` sample probes per row, fixed `dirs`,
  `gate` / `changed` / `fixed_world`, compacted dirty world list `(world_ids, dirty_count)`, and
  output `sums`."""

  dirs: wp.array1d[wp.vec3]
  samples: wp.array2d[wp.int32]
  gate: wp.array1d[int]
  changed: wp.array1d[wp.int32]
  fixed_world: int
  spread: float
  ncell: int
  nsample: int
  sums: wp.array3d[wp.vec3]
  any_active: wp.array1d[wp.int32]
  world_ids: wp.array1d[wp.int32]
  dirty_count: wp.array1d[wp.int32]
