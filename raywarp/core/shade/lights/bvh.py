"""SAOH Light BVH & Conty-Kulla (2018) hierarchical importance sampling / RIS for scenes with
hundreds to 10,000+ lights (`nlight > LIGHT_BVH_MIN_LIGHTS` or `lighting.light_bvh=True`), bypassing
the spatial light grid's per-cell memory blowup.

`LightBVHNode` is exactly 48 bytes (19,999 nodes = ~960 KB for 10k lights, 0 build rays).
`LightExtras` bundles the Light BVH, textured-light texture array, and 64-bit light/shadow
linking masks behind a single 1-element device array on `Lights.extras` (+56 B in `LaunchParams`).
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp._base.records import record_field
from raywarp._base.types import LightShape, LightType
from raywarp._base.warp_structs import warp_struct
from raywarp.core.shade.lights.ies_table import IesProfile

if TYPE_CHECKING:
  from shape_extensions import IntVar

  from raywarp._base.dims import AnyDeviceArray
  from raywarp.core.shade.lights.punctual import Light as PackedLight

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Auto-dispatch threshold: scenes with more lights than this use the Light BVH instead of `grid.py`.
LIGHT_BVH_MIN_LIGHTS: Final = 128
# Minimum light count before reservoir RIS engages (1..16 light paths stay exact and untouched).
RIS_MIN_LIGHTS: Final = 16
# Maximum lights stored in a single Light BVH leaf (4 keeps tree depth <= 13 for 10k lights).
LIGHT_BVH_LEAF_SIZE: Final = 4
# Stratified RIS candidate count bounds (`M = 4` for k_cap <= 4, `M = 8` for k_cap > 4) and max
# shadow-traced local winners per shading point.
RIS_CANDIDATES_MIN: Final = 4
RIS_CANDIDATES_MAX: Final = 8
RIS_WINNERS_MAX: Final = 2
RIS_SAMPLES_MIN: Final = RIS_CANDIDATES_MIN
RIS_SAMPLES: Final = RIS_CANDIDATES_MAX
# Maximum tree depth for iterative traversal (supports > 10^6 lights).
_MAX_DEPTH: Final = 32
# Default light/shadow linking mask (all 64 bits set: linked to everything).
DEFAULT_LINK_MASK: Final = int(0xFFFFFFFFFFFFFFFF)
# Conservative irradiance floor [lux] and minimum effective range [m] used to derive a finite
# `inv_range_sq > 0` for physically unbounded (`range == inf`) IES lights so distant IES clusters
# range-cull cleanly without clipping visible light pools on dim scenes.
IES_RANGE_EPS: Final = 1.0e-3
IES_MIN_EFFECTIVE_RANGE: Final = 32.0
IES_MAX_INV_RANGE_SQ: Final = 1.0 / (IES_MIN_EFFECTIVE_RANGE * IES_MIN_EFFECTIVE_RANGE)


@wp.struct
class LightBVHNode:
  """48-byte SAOH Light BVH node (Conty-Kulla 2018).

  Internal node: `left_or_first >= 0` (left child index), `right_or_count` (right child index).
  Leaf node: `left_or_first < 0` (`first = -(left_or_first + 1)` in `bvh_order`),
  `right_or_count` (count of lights in leaf).
  `axis_cone`: emission cone axis scaled by `0.5 + 0.5 * cos(theta_o)` in `[0.5, 1]` for
  directional cones (`theta_o <= pi/2`, including 90 deg spots and planar Rect/Disk lights), or
  length 0 for omnidirectional emission.
  """

  bounds_min: wp.vec3
  flux: wp.float32
  bounds_max: wp.vec3
  left_or_first: wp.int32
  axis_cone: wp.vec3
  right_or_count: wp.int32


@wp.struct
class LightExtras:
  """Extended lighting tables behind a single 1-element device array `Lights.extras`
  (+56 B in `LaunchParams`): Light BVH, textured-light texture bank, and 64-bit light/shadow
  linking masks."""

  bvh_nodes: wp.array1d[LightBVHNode]
  bvh_order: wp.array1d[wp.int32]
  bvh_leaf_flux: wp.array1d[wp.float32]
  bvh_miss_next: wp.array1d[wp.int32]
  bvh_node_flux_rgb: wp.array1d[wp.vec3]
  bvh_node_range: wp.array1d[wp.vec3]
  bvh_nnode: wp.int32
  bvh_dir_lights: wp.array1d[wp.int32]
  bvh_ndir: wp.int32
  bvh_active: wp.int32
  bvh_rgb_exact: wp.int32
  bvh_frame_seed: wp.int32
  textures: wp.array1d[wp.Texture2D]
  light_link: wp.array1d[wp.uint64]
  shadow_link: wp.array1d[wp.uint64]
  inst_light_link: wp.array1d[wp.uint64]
  inst_shadow_link: wp.array1d[wp.uint64]
  linking_active: wp.int32


@wp.struct
class LightReservoir:
  """Single-winner weighted RIS reservoir (Talbot et al. 2005 / Bitterli et al. 2020).

  Unbiased selected-sample weight is `W = w_sum / (m * target_hat)` (`reservoir_weight`).
  """

  light: wp.int32
  w_sum: wp.float32
  target_hat: wp.float32
  e_sel: wp.vec3
  m: wp.int32


@wp.func(inline=True)
def reservoir_empty() -> LightReservoir:
  """An empty `LightReservoir` ready for candidate streaming."""
  r = LightReservoir()
  r.light = -1
  r.w_sum = 0.0
  r.target_hat = 0.0
  r.e_sel = wp.vec3(0.0)
  r.m = 0
  return r


@wp.func(inline=True)
def reservoir_update(
  # In:
  r: LightReservoir,
  light: int,
  target_hat: float,
  e: wp.vec3,
  w: float,
  u: float,
) -> LightReservoir:
  """Streams one candidate `(light, target_hat, e)` with RIS weight `w = target_hat / pdf` into
  reservoir `r` using uniform `u` in `[0, 1)`. Always increments `r.m` so `W` stays unbiased."""
  r.m += 1
  if w > 0.0:
    r.w_sum += w
    if r.light < 0 or u * r.w_sum < w:
      r.light = light
      r.target_hat = target_hat
      r.e_sel = e
  return r


@wp.func(inline=True)
def reservoir_weight(
  # In:
  r: LightReservoir,
) -> float:
  """Unbiased RIS weight `W = w_sum / (M * target_hat)` for the winner of reservoir `r`."""
  if r.light < 0 or r.m <= 0 or r.target_hat <= 0.0:
    return 0.0
  return r.w_sum / (float(r.m) * r.target_hat)


@wp.func(inline=True)
def _node_importance(
  # In:
  node: LightBVHNode,
  point: wp.vec3,
  normal: wp.vec3,
) -> float:
  """Conty-Kulla (2018) importance metric of a Light BVH node seen from `(point, normal)`."""
  if node.flux <= 0.0:
    return 0.0
  center = (node.bounds_min + node.bounds_max) * 0.5
  half = (node.bounds_max - node.bounds_min) * 0.5
  radius_sq = wp.length_sq(half)
  to_node = center - point
  dist_sq = wp.length_sq(to_node)
  # Closest point on the node's AABB bounds the geometric attenuation from below.
  clamped_p = wp.vec3(
    wp.clamp(point[0], node.bounds_min[0], node.bounds_max[0]),
    wp.clamp(point[1], node.bounds_min[1], node.bounds_max[1]),
    wp.clamp(point[2], node.bounds_min[2], node.bounds_max[2]),
  )
  min_d2 = wp.max(wp.length_sq(clamped_p - point), wp.max(radius_sq * 0.25, 1.0e-3))
  # Inside the node's bounding sphere: full hemisphere and emission cone (0 sqrts).
  if dist_sq <= radius_sq or dist_sq <= 1.0e-12:
    return node.flux / min_d2

  inv_dist = 1.0 / wp.sqrt(dist_sq)
  sin_u_sq = wp.min(radius_sq / dist_sq, 1.0)
  sin_u = wp.sqrt(sin_u_sq)
  cos_u = wp.sqrt(wp.max(0.0, 1.0 - sin_u_sq))
  dir_to_node = to_node * inv_dist

  # Cosine of angle to nearest point on node sphere relative to shading normal.
  # Keep a small positive back-hemisphere floor so thin-walled foliage and wrapped cloth retain
  # non-zero sampling support for back-lit lights while front-lit surfaces still direct >99% mass
  # into the front hemisphere.
  cos_i = wp.dot(normal, dir_to_node)
  cos_surf = float(1.0)
  if cos_i <= -sin_u:
    cos_surf = 1.0e-3
  elif cos_i < cos_u:
    sin_i = wp.sqrt(wp.max(0.0, 1.0 - cos_i * cos_i))
    cos_surf = wp.max(1.0e-3, cos_i * cos_u + sin_i * sin_u)

  # Emission cone orientation factor (0-length axis_cone => omnidirectional: fast skip).
  cone_factor = float(1.0)
  ax_sq = wp.length_sq(node.axis_cone)
  if ax_sq > 1.0e-8:
    ax_len = wp.sqrt(ax_sq)
    axis = node.axis_cone / ax_len
    cos_o = wp.clamp(2.0 * ax_len - 1.0, 0.0, 1.0)
    cos_e = wp.dot(axis, -dir_to_node)
    sin_o = wp.sqrt(wp.max(0.0, 1.0 - cos_o * cos_o))
    cos_ou = wp.max(-1.0, cos_o * cos_u - sin_o * sin_u)
    if cos_e < cos_ou:
      sin_e = wp.sqrt(wp.max(0.0, 1.0 - cos_e * cos_e))
      sin_ou = wp.sqrt(wp.max(0.0, 1.0 - cos_ou * cos_ou))
      cone_factor = wp.max(0.0, cos_e * cos_ou + sin_e * sin_ou)
      if cone_factor <= 0.0:
        return 0.0

  return node.flux * cos_surf * cone_factor / min_d2


@wp.func
def sample_bvh_light(
  # Model:
  extras: LightExtras,
  # In:
  point: wp.vec3,
  normal: wp.vec3,
  u: float,
) -> tuple[int, float]:
  """O(log N) Conty-Kulla hierarchical importance descent through the Light BVH.

  Returns `(light_index, pmf)` where `pmf` is the discrete selection probability of `light_index`
  (or `(-1, 0.0)` when no node has positive importance).
  """
  if extras.bvh_nnode <= 0:
    return -1, 0.0
  idx = int(0)
  pmf = float(1.0)
  xi = wp.clamp(u, 0.0, 0.9999999)
  for _depth in range(wp.static(_MAX_DEPTH)):
    node = extras.bvh_nodes[idx]
    if node.left_or_first < 0:
      first = -(node.left_or_first + 1)
      count = wp.max(node.right_or_count, 1)
      if count == 1:
        return extras.bvh_order[first], pmf
      w_sum = node.flux
      if w_sum > 0.0 and extras.bvh_leaf_flux.shape[0] >= first + count:
        # Single-pass CDF scan using the precomputed leaf flux sum `node.flux`.
        target = xi * w_sum
        acc = float(0.0)
        pick = int(-1)
        w_pick = float(0.0)
        last_pos_k = int(-1)
        last_pos_w = float(0.0)
        for k in range(count):
          wk = wp.max(extras.bvh_leaf_flux[first + k], 0.0)
          if wk > 0.0:
            last_pos_k = k
            last_pos_w = wk
          acc += wk
          if target < acc and wk > 0.0:
            pick = k
            w_pick = wk
            break
        if pick < 0 and last_pos_k >= 0:
          pick = last_pos_k
          w_pick = last_pos_w
        if pick >= 0 and w_pick > 0.0:
          return extras.bvh_order[first + pick], pmf * (w_pick / w_sum)
      pick = wp.clamp(int(xi * float(count)), 0, count - 1)
      return extras.bvh_order[first + pick], pmf / float(count)
    left_idx = node.left_or_first
    right_idx = node.right_or_count
    if left_idx == right_idx:
      idx = left_idx
      continue
    wl = _node_importance(extras.bvh_nodes[left_idx], point, normal)
    wr = _node_importance(extras.bvh_nodes[right_idx], point, normal)
    wsum = wl + wr
    if wsum <= 0.0:
      return -1, 0.0
    pl = wl / wsum
    if xi < pl:
      idx = left_idx
      pmf *= pl
      xi = wp.clamp(xi / wp.max(pl, 1.0e-9), 0.0, 0.99999994)
    else:
      idx = right_idx
      pr = 1.0 - pl
      pmf *= pr
      xi = wp.clamp((xi - pl) / wp.max(pr, 1.0e-9), 0.0, 0.99999994)
  return -1, 0.0


@wp.func(inline=True)
def cluster_irradiance(
  # Model:
  extras: LightExtras,
  # In:
  idx: int,
  point: wp.vec3,
  normal: wp.vec3,
  falloff_floor: float,
) -> wp.vec3:
  """Deterministic smooth Lambertian irradiance of a collapsed Light BVH cluster `idx`
  (Barnes-Hut / Lightcuts far-field approximation, 0 Monte Carlo noise)."""
  node = extras.bvh_nodes[idx]
  if node.flux <= 0.0:
    return wp.vec3(0.0)
  center = (node.bounds_min + node.bounds_max) * 0.5
  to_c = center - point
  d2 = wp.length_sq(to_c)
  inv_r2 = extras.bvh_node_range[idx][1]
  att = float(1.0)
  if inv_r2 >= 0.0:
    factor = d2 * inv_r2
    if factor >= 1.0:
      return wp.vec3(0.0)
    w = wp.clamp(1.0 - factor * factor, 0.0, 1.0)
    att = (w * w) / wp.max(d2, falloff_floor)
  inv_d = 1.0 / wp.sqrt(wp.max(d2, 1.0e-12))
  dir_c = to_c * inv_d
  nol = wp.max(wp.dot(normal, dir_c), 0.0)
  if nol <= 0.0:
    return wp.vec3(0.0)
  cone_f = float(1.0)
  ax_sq = wp.length_sq(node.axis_cone)
  if ax_sq > 1.0e-8:
    ax_len = wp.sqrt(ax_sq)
    axis = node.axis_cone / ax_len
    cos_o = wp.clamp(2.0 * ax_len - 1.0, 0.0, 1.0)
    cos_e = wp.dot(axis, -dir_c)
    if cos_e <= cos_o:
      return wp.vec3(0.0)
    t = wp.clamp((cos_e - cos_o) / wp.max(0.15 * (1.0 - cos_o), 1.0e-4), 0.0, 1.0)
    cone_f = t * t * (3.0 - 2.0 * t)
  return extras.bvh_node_flux_rgb[idx] * (att * nol * cone_f)


@wp.func(inline=True)
def point_seed(
  # In:
  worldid: int,
  point: wp.vec3,
  normal: wp.vec3,
) -> int:
  """Deterministic spatial hash seed for Light BVH RIS at `(worldid, point, normal)`."""
  qx = int(wp.floor(point[0] * 1024.0))
  qy = int(wp.floor(point[1] * 1024.0))
  qz = int(wp.floor(point[2] * 1024.0))
  qn = int(wp.floor((normal[0] + normal[1] * 3.0 + normal[2] * 7.0) * 64.0))
  return (worldid * 73856093) ^ (qx * 19349663) ^ (qy * 83492791) ^ (qz * 1640531527) ^ qn


@wp.func(inline=True)
def point_seed_temporal(
  # In:
  worldid: int,
  point: wp.vec3,
  normal: wp.vec3,
  frame_seed: int,
) -> int:
  """Spatial + temporal frame hash seed for Light BVH RIS so TAA/SVGF averages across frames."""
  base = point_seed(worldid, point, normal)
  if frame_seed == 0:
    return base
  return base ^ (frame_seed * 668265263)


@wp.func(inline=True)
def tree_entries(
  # Model:
  extras: LightExtras,
) -> int:
  """Entries of a walk over every light of the tree (`tree_light`): its directional lights, then
  its local lights in leaf order (each light once; 0 without a tree)."""
  if extras.bvh_active == 0:
    return 0
  nlocal = int(0)
  if extras.bvh_nnode > 0:
    nlocal = extras.bvh_order.shape[0]
  return extras.bvh_ndir + nlocal


@wp.func(inline=True)
def tree_light(
  # Model:
  extras: LightExtras,
  # In:
  j: int,
) -> int:
  """Light id of entry `j` of the walk over every light of the tree (`tree_entries`): directional
  light `j`, then the leaves' lights in the tree's fixed order (refits keep it)."""
  if j < extras.bvh_ndir:
    return extras.bvh_dir_lights[j]
  return extras.bvh_order[j - extras.bvh_ndir]


@wp.func(inline=True)
def light_linked(
  # Model:
  extras: LightExtras,
  # In:
  li: int,
  instance_id: int,
) -> bool:
  """Whether light `li` illuminates `instance_id` under 64-bit `lightLink` masks."""
  if extras.linking_active == 0 or instance_id < 0:
    return True
  if li < 0 or li >= extras.light_link.shape[0] or instance_id >= extras.inst_light_link.shape[0]:
    return True
  return (extras.light_link[li] & extras.inst_light_link[instance_id]) != wp.uint64(0)


@wp.func(inline=True)
def shadow_linked(
  # Model:
  extras: LightExtras,
  # In:
  li: int,
  occluder_id: int,
) -> bool:
  """Whether `occluder_id` casts shadows for light `li` under 64-bit `shadowLink` masks."""
  if extras.linking_active == 0 or occluder_id < 0:
    return True
  if li < 0 or li >= extras.shadow_link.shape[0] or occluder_id >= extras.inst_shadow_link.shape[0]:
    return True
  return (extras.shadow_link[li] & extras.inst_shadow_link[occluder_id]) != wp.uint64(0)


def _expand_bits_10[N: IntVar](v: np.ndarray[[N], np.dtype[np.uint32]]) -> np.ndarray[[N], np.dtype[np.uint32]]:
  """Expands 10-bit unsigned integers into 30-bit Morton bit-interleaved positions."""
  x = np.asarray(v, dtype=np.uint32)
  x = np.bitwise_and(np.bitwise_or(x, np.left_shift(x, 16)), 0x030000FF)
  x = np.bitwise_and(np.bitwise_or(x, np.left_shift(x, 8)), 0x0300F00F)
  x = np.bitwise_and(np.bitwise_or(x, np.left_shift(x, 4)), 0x030C30C3)
  return np.bitwise_and(np.bitwise_or(x, np.left_shift(x, 2)), 0x09249249).astype(np.uint32)


def _merge_cones[N: IntVar](
  ax_l: np.ndarray[[N, 3], np.dtype[np.float32]],
  ax_r: np.ndarray[[N, 3], np.dtype[np.float32]],
  fl_l: np.ndarray[[N], np.dtype[np.float32]],
  fl_r: np.ndarray[[N], np.dtype[np.float32]],
) -> np.ndarray[[N, 3], np.dtype[np.float32]]:
  """Vectorized orientation-cone merge of child pairs `(ax_l, ax_r)` where
  `len(ax) = 0.5 + 0.5 * cos(theta_o)` in `[0.5, 1.0]` (0 vector = omnidirectional)."""
  len_l = np.linalg.norm(ax_l, axis=1)
  len_r = np.linalg.norm(ax_r, axis=1)
  out = np.zeros_like(ax_l)
  only_l = (fl_l > 0.0) & (fl_r <= 0.0)
  only_r = (fl_r > 0.0) & (fl_l <= 0.0)
  if np.any(only_l):
    out[only_l] = ax_l[only_l]
  if np.any(only_r):
    out[only_r] = ax_r[only_r]
  both = (~only_l) & (~only_r) & (len_l > 1.0e-4) & (len_r > 1.0e-4)
  if not np.any(both):
    return out
  ul = ax_l[both] / np.maximum(len_l[both, None], 1.0e-6)
  ur = ax_r[both] / np.maximum(len_r[both, None], 1.0e-6)
  w_ax = ul * fl_l[both, None] + ur * fl_r[both, None]
  w_len = np.linalg.norm(w_ax, axis=1)
  good = w_len > 1.0e-6
  if not np.any(good):
    return out
  mean = np.zeros_like(w_ax)
  mean[good] = w_ax[good] / w_len[good, None]
  cos_l = np.clip(2.0 * len_l[both] - 1.0, 0.0, 1.0)
  cos_r = np.clip(2.0 * len_r[both] - 1.0, 0.0, 1.0)
  th_l = np.arccos(np.clip((ul * mean).sum(axis=1), -1.0, 1.0)) + np.arccos(cos_l)
  th_r = np.arccos(np.clip((ur * mean).sum(axis=1), -1.0, 1.0)) + np.arccos(cos_r)
  spread = np.maximum(th_l, th_r)
  valid = good & (spread <= 0.5 * math.pi + 1.0e-5)
  merged = np.zeros_like(w_ax)
  merged[valid] = mean[valid] * (0.5 + 0.5 * np.cos(np.minimum(spread[valid], 0.5 * math.pi)))[:, None]
  out[both] = merged
  return out


def build_light_bvh_host[N: IntVar](  # noqa: PLR0915  # vectorized Morton LBVH construction passes
  pos: np.ndarray[[N, 3], np.dtype[np.float32]],
  direction: np.ndarray[[N, 3], np.dtype[np.float32]],
  flux: np.ndarray[[N], np.dtype[np.float32]],
  cos_outer: np.ndarray[[N], np.dtype[np.float32]],
  radius: np.ndarray[[N], np.dtype[np.float32]] | None = None,
  *,
  indices: np.ndarray[[N], np.dtype[np.int32]] | None = None,
  leaf_size: int = LIGHT_BVH_LEAF_SIZE,
) -> tuple[np.ndarray[[int], np.dtype[np.void]], np.ndarray[[N], np.dtype[np.int32]]]:
  """Vectorized Morton-ordered bottom-up Light BVH builder on host NumPy (0 build rays, <5 ms
  for 10,000 lights, 48 B/node).

  Returns `(nodes_struct_array, order)` where `nodes_struct_array` has Warp `LightBVHNode.ctype`
  dtype (48 B/node, root at index 0) and `order` is `(N,) int32` original light indices.
  """
  n = pos.shape[0]
  node_dtype = np.dtype(warp_struct(LightBVHNode).ctype)
  if n == 0:
    return np.zeros(0, dtype=node_dtype), np.zeros(n, dtype=np.int32)

  pos_f = np.asarray(pos, dtype=np.float32)
  dir_f = np.asarray(direction, dtype=np.float32)
  flux_f = np.maximum(np.asarray(flux, dtype=np.float32), 0.0)
  cos_f = np.asarray(cos_outer, dtype=np.float32)
  rad_f = np.zeros(n, dtype=np.float32) if radius is None else np.maximum(np.asarray(radius, dtype=np.float32), 0.0)

  # 1. 30-bit Morton sort by light position for O(N log N) spatial coherence.
  pmin = pos_f.min(axis=0)
  pext = np.maximum(pos_f.max(axis=0) - pmin, 1.0e-6)
  q = np.clip(((pos_f - pmin) / pext * 1023.0).astype(np.uint32), 0, 1023)
  morton = np.bitwise_or(
    np.bitwise_or(np.left_shift(_expand_bits_10(q[:, 0]), 2), np.left_shift(_expand_bits_10(q[:, 1]), 1)),
    _expand_bits_10(q[:, 2]),
  )
  local_order = np.argsort(morton, kind="stable").astype(np.int32)
  order = local_order if indices is None else np.asarray(indices, dtype=np.int32)[local_order]

  s_pos = pos_f[local_order]
  s_dir = dir_f[local_order]
  s_flux = flux_f[local_order]
  s_cos = cos_f[local_order]
  s_rad = rad_f[local_order]

  l_min = s_pos - s_rad[:, None]
  l_max = s_pos + s_rad[:, None]
  is_dir = s_cos > -1.0
  ax_norm = np.linalg.norm(s_dir, axis=1, keepdims=True)
  unit_dir = np.where(ax_norm > 1.0e-6, s_dir / np.maximum(ax_norm, 1.0e-6), np.array([[0.0, 0.0, -1.0]], np.float32))

  # 2. Pack into leaves of size `leaf_size` using vectorized reduceat.
  nleaf = (n + leaf_size - 1) // leaf_size
  starts = (np.arange(nleaf) * leaf_size).astype(np.int32)
  counts = np.minimum(leaf_size, n - starts).astype(np.int32)
  leaf_min = np.minimum.reduceat(l_min, starts, axis=0)
  leaf_max = np.maximum.reduceat(l_max, starts, axis=0)
  leaf_flux = np.add.reduceat(s_flux, starts)
  # Leaf orientation cone: include angular spread arccos(dir . mean) + arccos(cos_outer) so
  # opposing or diverging spotlights in one leaf fall back to omnidirectional instead of culling.
  leaf_all_dir = np.bitwise_and.reduceat(is_dir.astype(np.uint8), starts).astype(bool)
  leaf_w_ax = np.add.reduceat(unit_dir * s_flux[:, None], starts, axis=0)
  leaf_w_len = np.linalg.norm(leaf_w_ax, axis=1)
  leaf_ax = np.zeros((nleaf, 3), dtype=np.float32)
  ok_dir = leaf_all_dir & (leaf_w_len > 1.0e-6)
  if np.any(ok_dir):
    mean_dir = np.zeros((nleaf, 3), dtype=np.float32)
    mean_dir[ok_dir] = leaf_w_ax[ok_dir] / leaf_w_len[ok_dir, None]
    leaf_id = np.repeat(np.arange(nleaf).astype(np.int32), counts)
    dot_mean = np.clip(np.sum(unit_dir * mean_dir[leaf_id], axis=1), -1.0, 1.0)
    ang = np.arccos(dot_mean) + np.arccos(np.clip(s_cos, -1.0, 1.0))
    max_spread = np.maximum.reduceat(ang, starts)
    valid_cone = ok_dir & (max_spread <= 0.5 * math.pi + 1.0e-5)
    leaf_ax[valid_cone] = (
      mean_dir[valid_cone] * (0.5 + 0.5 * np.cos(np.minimum(max_spread[valid_cone], 0.5 * math.pi)))[:, None]
    )

  # 3. Build binary tree levels bottom-up (at most 14 levels for 64k leaves), then store root at 0.
  levels: list[
    tuple[
      np.ndarray[[int, 3], np.dtype[np.float32]],
      np.ndarray[[int, 3], np.dtype[np.float32]],
      np.ndarray[[int], np.dtype[np.float32]],
      np.ndarray[[int, 3], np.dtype[np.float32]],
      np.ndarray[[int], np.dtype[np.int32]],
      np.ndarray[[int], np.dtype[np.int32]],
    ]
  ] = [(leaf_min, leaf_max, leaf_flux, leaf_ax, -(starts + 1), counts)]
  cur_min, cur_max, cur_flux, cur_ax = leaf_min, leaf_max, leaf_flux, leaf_ax
  while len(cur_flux) > 1:
    m = len(cur_flux)
    npairs = m // 2
    odd = m & 1
    p_min = np.minimum(cur_min[0 : 2 * npairs : 2], cur_min[1 : 2 * npairs : 2])
    p_max = np.maximum(cur_max[0 : 2 * npairs : 2], cur_max[1 : 2 * npairs : 2])
    p_flux = cur_flux[0 : 2 * npairs : 2] + cur_flux[1 : 2 * npairs : 2]
    p_ax = _merge_cones(
      cur_ax[0 : 2 * npairs : 2],
      cur_ax[1 : 2 * npairs : 2],
      cur_flux[0 : 2 * npairs : 2],
      cur_flux[1 : 2 * npairs : 2],
    )
    l_idx = (np.arange(npairs) * 2).astype(np.int32)
    r_idx = l_idx + 1
    if odd:
      p_min = np.vstack([p_min, cur_min[-1:]])
      p_max = np.vstack([p_max, cur_max[-1:]])
      p_flux = np.concatenate([p_flux, cur_flux[-1:]])
      p_ax = np.vstack([p_ax, cur_ax[-1:]])
      # Odd trailing child promoted directly (tagged via negative left_idx = -2 - child_local_idx).
      l_idx = np.concatenate([l_idx, np.array([-2 - (m - 1)], dtype=np.int32)])
      r_idx = np.concatenate([r_idx, np.array([0], dtype=np.int32)])
    levels.append((p_min, p_max, p_flux, p_ax, l_idx, r_idx))
    cur_min, cur_max, cur_flux, cur_ax = p_min, p_max, p_flux, p_ax

  # 4. Lay levels out top-down so root is index 0, fixing child offsets in O(log N) vectorized ops.
  n_levels = len(levels)
  offsets = [0] * n_levels
  total = 0
  for lv in range(n_levels - 1, -1, -1):
    offsets[lv] = total
    total += len(levels[lv][2])

  nodes = np.zeros(total, dtype=node_dtype)
  for lv in range(n_levels - 1, -1, -1):
    bmin, bmax, fl, ax, l_ch, r_ch = levels[lv]
    off = offsets[lv]
    cnt_lv = len(fl)
    sl = slice(off, off + cnt_lv)
    record_field(nodes, "bounds_min")[sl] = bmin
    record_field(nodes, "bounds_max")[sl] = bmax
    record_field(nodes, "flux")[sl] = fl
    record_field(nodes, "axis_cone")[sl] = ax
    if lv == 0:
      record_field(nodes, "left_or_first")[sl] = l_ch
      record_field(nodes, "right_or_count")[sl] = r_ch
    else:
      child_off = offsets[lv - 1]
      # Handle promoted odd node (marked by l_ch <= -2): copy its child's links directly.
      promoted = l_ch <= -2
      normal = ~promoted
      left_global = np.empty(cnt_lv, dtype=np.int32)
      right_global = np.empty(cnt_lv, dtype=np.int32)
      left_global[normal] = l_ch[normal] + child_off
      right_global[normal] = r_ch[normal] + child_off
      if np.any(promoted):
        # Child lives at `child_off + (-l_ch - 2)` in `levels[lv - 1]`.
        c_local = -l_ch[promoted] - 2
        if lv - 1 == 0:
          left_global[promoted] = levels[0][4][c_local]
          right_global[promoted] = levels[0][5][c_local]
        else:
          # Point both children to the promoted node's single child (handled in `sample_bvh_light`).
          left_global[promoted] = child_off + c_local
          right_global[promoted] = child_off + c_local
      record_field(nodes, "left_or_first")[sl] = left_global
      record_field(nodes, "right_or_count")[sl] = right_global
  return _preorder_bvh_nodes(nodes), order


def _preorder_bvh_nodes(nodes: np.ndarray[[int], np.dtype[np.void]]) -> np.ndarray[[int], np.dtype[np.void]]:
  """Permutes BVH nodes into DFS pre-order (root at 0, left child at `idx + 1`) and collapses
  promoted single-child wrapper nodes so stackless skip-pointer traversal visits every leaf once."""
  n = len(nodes)
  if n <= 1:
    return nodes
  left_arr = np.asarray(record_field(nodes, "left_or_first"), dtype=np.int32)
  right_arr = np.asarray(record_field(nodes, "right_or_count"), dtype=np.int32)

  def _unwrap(idx: int) -> int:
    while left_arr[idx] >= 0 and left_arr[idx] == right_arr[idx]:
      idx = int(left_arr[idx])
    return idx

  order_old: list[int] = []
  stack: list[int] = [_unwrap(0)]
  while stack:
    cur = stack.pop()
    order_old.append(cur)
    if left_arr[cur] >= 0:
      r = _unwrap(int(right_arr[cur]))
      l = _unwrap(int(left_arr[cur]))
      stack.append(r)
      stack.append(l)

  out_n = len(order_old)
  old_to_new = np.full(n, -1, dtype=np.int32)
  for new_i, old_i in enumerate(order_old):
    old_to_new[old_i] = new_i

  out = np.empty(out_n, dtype=nodes.dtype)
  idx_arr = np.asarray(order_old, dtype=np.int32)
  out[:] = nodes[idx_arr]
  out_left = record_field(out, "left_or_first")
  out_right = record_field(out, "right_or_count")
  for new_i, old_i in enumerate(order_old):
    if left_arr[old_i] >= 0:
      out_left[new_i] = old_to_new[_unwrap(int(left_arr[old_i]))]
      out_right[new_i] = old_to_new[_unwrap(int(right_arr[old_i]))]
  return out


def _build_cut_tables(
  nodes: np.ndarray[[int], np.dtype[np.void]],
  order: np.ndarray[[int], np.dtype[np.int32]],
  flux: np.ndarray[[int], np.dtype[np.float32]],
  flux_rgb: np.ndarray[[int, 3], np.dtype[np.float32]],
  inv_range_sq: np.ndarray[[int], np.dtype[np.float32]],
) -> tuple[
  np.ndarray[[int], np.dtype[np.int32]],
  np.ndarray[[int, 3], np.dtype[np.float32]],
  np.ndarray[[int, 3], np.dtype[np.float32]],
]:
  """Computes stackless pre-order skip pointers (`miss_next`), exact per-node RGB flux sums
  (`node_flux_rgb`), and per-node `(max_range, avg_inv_range_sq, max_single_flux)` for
  deterministic Barnes-Hut."""
  nnode = len(nodes)
  miss_next = np.full(nnode, -1, dtype=np.int32)
  node_rgb = np.zeros((nnode, 3), dtype=np.float32)
  node_range = np.zeros((nnode, 3), dtype=np.float32)
  if nnode == 0:
    return miss_next, node_rgb, node_range

  left_arr = np.asarray(record_field(nodes, "left_or_first"), dtype=np.int32)
  right_arr = np.asarray(record_field(nodes, "right_or_count"), dtype=np.int32)
  end_idx = np.zeros(nnode, dtype=np.int32)
  w_sum = np.zeros(nnode, dtype=np.float64)
  w_inv_r2 = np.zeros(nnode, dtype=np.float64)
  has_unbounded = np.zeros(nnode, dtype=bool)
  has_bounded = np.zeros(nnode, dtype=bool)
  has_nofalloff = np.zeros(nnode, dtype=bool)
  max_r = np.zeros(nnode, dtype=np.float32)
  max_fl = np.zeros(nnode, dtype=np.float32)

  for i in range(nnode - 1, -1, -1):
    lf = int(left_arr[i])
    rc = int(right_arr[i])
    if lf < 0:
      end_idx[i] = i + 1
      first = -(lf + 1)
      ids = order[first : first + max(rc, 1)]
      node_rgb[i] = flux_rgb[ids].sum(axis=0)
      fl_i = np.maximum(flux[ids].astype(np.float64), 0.0)
      max_fl[i] = float(fl_i.max()) if len(fl_i) > 0 else 0.0
      ir_i = inv_range_sq[ids]
      if np.any(ir_i < 0.0):
        has_nofalloff[i] = True
      if np.any(ir_i > 0.0):
        has_bounded[i] = True
      if np.any(ir_i <= 0.0):
        has_unbounded[i] = True
      else:
        max_r[i] = float(np.max(1.0 / np.sqrt(ir_i)))
      w_sum[i] = float(fl_i.sum())
      w_inv_r2[i] = float(np.sum(fl_i * np.maximum(ir_i, 0.0)))
    else:
      end_idx[i] = end_idx[rc]
      node_rgb[i] = node_rgb[lf] + node_rgb[rc]
      w_sum[i] = w_sum[lf] + w_sum[rc]
      w_inv_r2[i] = w_inv_r2[lf] + w_inv_r2[rc]
      max_fl[i] = max(float(max_fl[lf]), float(max_fl[rc]))
      has_unbounded[i] = has_unbounded[lf] or has_unbounded[rc]
      has_bounded[i] = has_bounded[lf] or has_bounded[rc]
      has_nofalloff[i] = has_nofalloff[lf] or has_nofalloff[rc]
      if not has_unbounded[i]:
        max_r[i] = max(float(max_r[lf]), float(max_r[rc]))
    miss_next[i] = int(end_idx[i]) if end_idx[i] < nnode else -1

  node_range[:, 0] = np.where(has_unbounded, 0.0, max_r).astype(np.float32)
  avg_ir2 = np.where(w_sum > 0.0, w_inv_r2 / np.maximum(w_sum, 1.0e-12), 0.0)
  # Pure unbounded nodes keep `inv_r2 == 0.0` (never extinguished); mixed bounded+unbounded or
  # classic-attenuation nodes mark `-1.0` so traversal descends into pure subtrees cleanly.
  mixed_bound = has_bounded & has_unbounded
  node_range[:, 1] = np.where(has_nofalloff | mixed_bound, -1.0, np.where(has_unbounded, 0.0, avg_ir2)).astype(
    np.float32
  )
  node_range[:, 2] = max_fl
  return miss_next, node_rgb, node_range


def _merge_subtrees(
  subtrees: list[tuple[np.ndarray[[int], np.dtype[np.void]], np.ndarray[[int], np.dtype[np.int32]]]],
) -> tuple[np.ndarray[[int], np.dtype[np.void]], np.ndarray[[int], np.dtype[np.int32]]]:
  """Joins 1..3 disjoint pre-order BVH subtrees (bounded / unbounded / classic) under minimal
  top-level internal nodes so classic or unbounded lights never poison clustering in sibling
  physical subtrees."""
  if len(subtrees) == 0:
    node_dtype = np.dtype(warp_struct(LightBVHNode).ctype)
    return np.zeros(0, dtype=node_dtype), np.zeros(0, dtype=np.int32)
  if len(subtrees) == 1:
    return subtrees[0]
  node_dtype = subtrees[0][0].dtype
  cur_nodes, cur_order = subtrees[0]
  for next_nodes, next_order in subtrees[1:]:
    n_l = len(cur_nodes)
    n_r = len(next_nodes)
    order_off = len(cur_order)
    merged_order = np.concatenate([cur_order, next_order])
    merged = np.empty(1 + n_l + n_r, dtype=node_dtype)
    record_field(merged, "bounds_min")[0] = np.minimum(
      record_field(cur_nodes, "bounds_min")[0], record_field(next_nodes, "bounds_min")[0]
    )
    record_field(merged, "bounds_max")[0] = np.maximum(
      record_field(cur_nodes, "bounds_max")[0], record_field(next_nodes, "bounds_max")[0]
    )
    fl_l = float(record_field(cur_nodes, "flux")[0])
    fl_r = float(record_field(next_nodes, "flux")[0])
    record_field(merged, "flux")[0] = fl_l + fl_r
    ax_m = _merge_cones(
      np.asarray(record_field(cur_nodes, "axis_cone")[0], dtype=np.float32).reshape(1, 3),
      np.asarray(record_field(next_nodes, "axis_cone")[0], dtype=np.float32).reshape(1, 3),
      np.array([fl_l], dtype=np.float32),
      np.array([fl_r], dtype=np.float32),
    )
    record_field(merged, "axis_cone")[0] = ax_m[0]
    record_field(merged, "left_or_first")[0] = 1
    record_field(merged, "right_or_count")[0] = 1 + n_l
    # Shift left subtree child pointers by +1.
    merged[1 : 1 + n_l] = cur_nodes
    l_lf = record_field(merged, "left_or_first")[1 : 1 + n_l]
    l_rc = record_field(merged, "right_or_count")[1 : 1 + n_l]
    l_int = l_lf >= 0
    l_lf[l_int] += 1
    l_rc[l_int] += 1
    # Shift right subtree child pointers by +(1 + n_l) and leaf order offsets by +order_off.
    merged[1 + n_l :] = next_nodes
    r_lf = record_field(merged, "left_or_first")[1 + n_l :]
    r_rc = record_field(merged, "right_or_count")[1 + n_l :]
    r_int = r_lf >= 0
    r_leaf = ~r_int
    r_lf[r_int] += 1 + n_l
    r_rc[r_int] += 1 + n_l
    r_lf[r_leaf] -= order_off
    cur_nodes, cur_order = merged, merged_order
  return cur_nodes, cur_order


@final
class LightBVH:
  """Device SAOH Light BVH built from a frame's lights (`nlight > LIGHT_BVH_MIN_LIGHTS` or
  `lighting.light_bvh=True`)."""

  def __init__[N: IntVar](
    self,
    pos: np.ndarray[[N, 3], np.dtype[np.float32]],
    direction: np.ndarray[[N, 3], np.dtype[np.float32]],
    flux: np.ndarray[[N], np.dtype[np.float32]],
    cos_outer: np.ndarray[[N], np.dtype[np.float32]],
    radius: np.ndarray[[N], np.dtype[np.float32]] | None = None,
    *,
    light_types: np.ndarray[[N], np.dtype[np.int32]] | None = None,
    flux_rgb: np.ndarray[[N, 3], np.dtype[np.float32]] | None = None,
    inv_range_sq: np.ndarray[[N], np.dtype[np.float32]] | None = None,
    rgb_exact: bool = True,
    ies_profiles: wp.array[IesProfile, [int]] | None = None,
    device: wp.Device,
  ) -> None:
    """Builds and uploads the 48 B/node SAOH Light BVH + stackless Barnes-Hut cut tables on
    `device`, keeping directional lights outside the spatial tree for direct evaluation."""
    n = len(pos)
    if light_types is not None and n > 0:
      is_sun = np.asarray(light_types, dtype=np.int32).reshape(n) == int(LightType.DIRECTIONAL)
      dir_ids = np.flatnonzero(is_sun).astype(np.int32)
      local_ids = np.flatnonzero(~is_sun).astype(np.int32)
    else:
      dir_ids = np.zeros(0, dtype=np.int32)
      local_ids = np.arange(n).astype(np.int32)
    flux_all = np.maximum(np.asarray(flux, dtype=np.float32), 0.0)
    rgb_all = (
      np.repeat(flux_all[:, None], 3, axis=1)
      if flux_rgb is None
      else np.maximum(np.asarray(flux_rgb, dtype=np.float32).reshape(n, 3), 0.0)
    )
    inv_r2_all = (
      np.zeros(n, dtype=np.float32)
      if inv_range_sq is None
      else np.asarray(inv_range_sq, dtype=np.float32).reshape(n)
    )
    pos_arr = np.asarray(pos, dtype=np.float32)
    dir_arr = np.asarray(direction, dtype=np.float32)
    cos_arr = np.asarray(cos_outer, dtype=np.float32)
    rad_arr = None if radius is None else np.asarray(radius, dtype=np.float32)
    # Partition local lights into disjoint (bounded tight/hemi/omni, unbounded, classic) subtrees
    # so omnidirectional or wide-hemisphere lights never dilute tight downward IES/spot cones and
    # classic or unbounded lights never disable clustering in physical subtrees.
    ir_local = inv_r2_all[local_ids] if len(local_ids) > 0 else np.zeros(0, dtype=np.float32)
    cos_local = cos_arr[local_ids] if len(local_ids) > 0 else np.zeros(0, dtype=np.float32)
    bounded = ir_local > 0.0
    buckets = [
      local_ids[bounded & (cos_local >= 0.3)],
      local_ids[bounded & (cos_local >= 0.0) & (cos_local < 0.3)],
      local_ids[bounded & (cos_local < 0.0)],
      local_ids[ir_local == 0.0],
      local_ids[ir_local < 0.0],
    ]
    subtrees = [
      build_light_bvh_host(
        pos_arr[ids],
        dir_arr[ids],
        flux_all[ids],
        cos_arr[ids],
        None if rad_arr is None else rad_arr[ids],
        indices=ids,
      )
      for ids in buckets
      if len(ids) > 0
    ]
    nodes_host, order_host = _merge_subtrees(subtrees)
    miss_host, node_rgb_host, node_range_host = _build_cut_tables(nodes_host, order_host, flux_all, rgb_all, inv_r2_all)

    self.nnode: int = len(nodes_host)
    self.nlight: int = n
    self.ndir: int = len(dir_ids)
    self.rgb_exact: bool = rgb_exact
    self.nodes: wp.array[LightBVHNode, [int]] = (
      wp.array(nodes_host, dtype=LightBVHNode, device=device)
      if self.nnode > 0
      else wp.zeros(1, dtype=LightBVHNode, device=device)
    )
    self.order: wp.array[wp.int32, [int]] = (
      wp.array(order_host, dtype=wp.int32, device=device) if len(order_host) > 0 else wp.zeros(1, dtype=wp.int32, device=device)
    )
    leaf_flux_host = flux_all[order_host] if len(order_host) > 0 else np.zeros(0, dtype=np.float32)
    self.leaf_flux: wp.array[wp.float32, [int]] = (
      wp.array(leaf_flux_host, dtype=wp.float32, device=device)
      if len(leaf_flux_host) > 0
      else wp.zeros(1, dtype=wp.float32, device=device)
    )
    self.miss_next: wp.array[wp.int32, [int]] = (
      wp.array(miss_host, dtype=wp.int32, device=device) if self.nnode > 0 else wp.zeros(1, dtype=wp.int32, device=device)
    )
    self.node_flux_rgb: wp.array[wp.vec3, [int]] = (
      wp.array(node_rgb_host, dtype=wp.vec3, device=device) if self.nnode > 0 else wp.zeros(1, dtype=wp.vec3, device=device)
    )
    self.node_range: wp.array[wp.vec3, [int]] = (
      wp.array(node_range_host, dtype=wp.vec3, device=device) if self.nnode > 0 else wp.zeros(1, dtype=wp.vec3, device=device)
    )
    self.dir_lights: wp.array[wp.int32, [int]] = (
      wp.array(dir_ids, dtype=wp.int32, device=device) if self.ndir > 0 else wp.zeros(1, dtype=wp.int32, device=device)
    )
    self.device = device
    self._has_ies_profiles: bool = ies_profiles is not None
    self._ies_profiles: wp.array[IesProfile, [int]] = (
      ies_profiles if ies_profiles is not None else wp.zeros(1, dtype=IesProfile, device=device)
    )
    # Precompute bottom-up height-grouped pre-order node lists for 0-sync GPU refit.
    left_h = np.asarray(record_field(nodes_host, "left_or_first"), dtype=np.int32)
    right_h = np.asarray(record_field(nodes_host, "right_or_count"), dtype=np.int32)
    heights = np.zeros(self.nnode, dtype=np.int32)
    for i in range(self.nnode - 1, -1, -1):
      lf = int(left_h[i])
      if lf >= 0:
        heights[i] = 1 + max(int(heights[lf]), int(heights[int(right_h[i])]))
    max_h = int(heights.max()) if self.nnode > 0 else -1
    level_chunks: list[np.ndarray[[int], np.dtype[np.int32]]] = []
    self._refit_slices: list[tuple[int, int]] = []
    off = 0
    for h in range(max_h + 1):
      ids_h = np.flatnonzero(heights == h).astype(np.int32)
      level_chunks.append(ids_h)
      self._refit_slices.append((off, len(ids_h)))
      off += len(ids_h)
    refit_order_host = np.concatenate(level_chunks) if level_chunks else np.zeros(1, dtype=np.int32)
    self._refit_order: wp.array[wp.int32, [int]] = wp.array(refit_order_host, dtype=wp.int32, device=device)
    self._refit_w_sum: wp.array[wp.float32, [int]] = wp.zeros(max(self.nnode, 1), dtype=wp.float32, device=device)
    self._refit_w_ir2: wp.array[wp.float32, [int]] = wp.zeros(max(self.nnode, 1), dtype=wp.float32, device=device)
    self._refit_flags: wp.array[wp.int32, [int]] = wp.zeros(max(self.nnode, 1), dtype=wp.int32, device=device)
    self.vram_bytes: int = (
      nodes_host.nbytes
      + order_host.nbytes
      + leaf_flux_host.nbytes
      + miss_host.nbytes
      + node_rgb_host.nbytes
      + node_range_host.nbytes
      + dir_ids.nbytes
      + refit_order_host.nbytes
      + max(self.nnode, 1) * 12
    )

  def prepare_refit(self, packed_dtype: type) -> None:
    """Loads the module of `refit`'s kernels for lights packed as `packed_dtype` on the tree's
    device (`refit_kernels`), so that a first refit inside a CUDA graph capture loads nothing: a
    driver older than CUDA 12.3 cannot load a module while a stream captures."""
    wp.load_module(refit_kernels(packed_dtype)[0].module, device=self.device)

  def refit(self, packed: AnyDeviceArray, *, floor_dark: bool = False) -> None:
    """Refits leaf and internal node bounds, flux, RGB flux, orientation cones, and range tables
    in place on device directly from packed lights (0 D2H syncs, 100% CUDA-graph capturable)."""
    if self.nnode <= 0 or not self._refit_slices:
      return
    leaf_kernel = _make_refit_leaves_kernel(packed.dtype)
    _leaf_off, leaf_cnt = self._refit_slices[0]
    if leaf_cnt > 0:
      wp.launch(
        leaf_kernel,
        dim=leaf_cnt,
        inputs=[
          packed,
          self.order,
          self._refit_order,
          int(floor_dark),
          self._ies_profiles,
          int(self._has_ies_profiles),
        ],
        outputs=[
          self.nodes,
          self.leaf_flux,
          self.node_flux_rgb,
          self.node_range,
          self._refit_w_sum,
          self._refit_w_ir2,
          self._refit_flags,
        ],
        device=self.device,
      )
    for off, cnt in self._refit_slices[1:]:
      if cnt > 0:
        wp.launch(
          _refit_bvh_internal,
          dim=cnt,
          inputs=[self._refit_order, off],
          outputs=[
            self.nodes,
            self.node_flux_rgb,
            self.node_range,
            self._refit_w_sum,
            self._refit_w_ir2,
            self._refit_flags,
          ],
          device=self.device,
        )


@wp.func(inline=True)
def _merge_cone_dev(
  ax_l: wp.vec3,
  ax_r: wp.vec3,
  fl_l: float,
  fl_r: float,
) -> wp.vec3:
  """Device orientation-cone merge matching `_merge_cones` (`len = 0.5 + 0.5 * cos(theta_o)`)."""
  if fl_l <= 0.0 and fl_r > 0.0:
    return ax_r
  if fl_r <= 0.0 and fl_l > 0.0:
    return ax_l
  if fl_l <= 0.0 and fl_r <= 0.0:
    return wp.vec3(0.0)
  len_l = wp.length(ax_l)
  len_r = wp.length(ax_r)
  if len_l <= 1.0e-4 or len_r <= 1.0e-4:
    return wp.vec3(0.0)
  ul = ax_l / len_l
  ur = ax_r / len_r
  w_ax = ul * fl_l + ur * fl_r
  w_len = wp.length(w_ax)
  if w_len <= 1.0e-6:
    return wp.vec3(0.0)
  mean = w_ax / w_len
  cos_l = wp.clamp(2.0 * len_l - 1.0, 0.0, 1.0)
  cos_r = wp.clamp(2.0 * len_r - 1.0, 0.0, 1.0)
  th_l = wp.acos(wp.clamp(wp.dot(ul, mean), -1.0, 1.0)) + wp.acos(cos_l)
  th_r = wp.acos(wp.clamp(wp.dot(ur, mean), -1.0, 1.0)) + wp.acos(cos_r)
  spread = wp.max(th_l, th_r)
  if spread > wp.static(0.5 * math.pi + 1.0e-5):
    return wp.vec3(0.0)
  return mean * (0.5 + 0.5 * wp.cos(wp.min(spread, wp.static(0.5 * math.pi))))


def refit_kernels(packed_dtype: type) -> tuple[wp.Kernel, ...]:
  """The kernels `LightBVH.refit` launches for lights packed as `packed_dtype` (made on first
  call), all in this module, which they load with its default block size."""
  return (_make_refit_leaves_kernel(packed_dtype), _refit_bvh_internal)


@functools.cache
def _make_refit_leaves_kernel(packed_dtype: type) -> wp.Kernel:  # noqa: C901, PLR0915 (in-place multi-row LightBVH leaf refit)
  """Lazily builds the LightBVH leaf refit kernel for `packed_dtype` (no `punctual` import)."""
  from raywarp.core.kernels.generic import concrete  # noqa: PLC0415

  shape_rect = int(LightShape.RECT)
  shape_disk = int(LightShape.DISK)
  light_cosine = int(LightType.COSINE)
  light_tube = int(LightType.TUBE)

  @wp.kernel
  @concrete(packed=wp.array2d[packed_dtype])
  def _refit_bvh_leaves(  # noqa: C901, PLR0915 (in-place multi-row LightBVH leaf refit)
    packed: wp.array2d[PackedLight],
    order: wp.array1d[wp.int32],
    refit_order: wp.array1d[wp.int32],
    floor_dark: int,
    ies_profiles: wp.array1d[IesProfile],
    has_ies_profiles: int,
    nodes: wp.array1d[LightBVHNode],
    leaf_flux: wp.array1d[wp.float32],
    node_flux_rgb: wp.array1d[wp.vec3],
    node_range: wp.array1d[wp.vec3],
    w_sum_out: wp.array1d[wp.float32],
    w_ir2_out: wp.array1d[wp.float32],
    flags_out: wp.array1d[wp.int32],
  ):
    idx = refit_order[wp.tid()]
    node = nodes[idx]
    first = -(node.left_or_first + 1)
    count = wp.max(node.right_or_count, 1)
    nrows = packed.shape[0]
    bmin = wp.vec3(1.0e30, 1.0e30, 1.0e30)
    bmax = wp.vec3(-1.0e30, -1.0e30, -1.0e30)
    sum_fl = float(0.0)
    sum_rgb = wp.vec3(0.0)
    max_fl = float(0.0)
    max_r = float(0.0)
    sum_w_ir2 = float(0.0)
    lflags = int(0)
    leaf_ax = wp.vec3(0.0)
    leaf_ax_fl = float(0.0)
    for k in range(count):
      li = order[first + k]
      l0 = packed[0, li]
      pmin = l0.pos
      pmax = l0.pos
      # The emitter's bounding radius (`area.bound_radius`: a disk's larger semi-axis).
      ext = wp.where(l0.shape == wp.static(shape_disk), wp.max(l0.half[0], l0.half[1]), wp.max(l0.radius, wp.length(l0.half)))
      fl = float(0.0)
      if l0.active:
        lum0 = 0.2126 * l0.color[0] + 0.7152 * l0.color[1] + 0.0722 * l0.color[2]
        fl = wp.max(lum0 * l0.intensity, 0.0)
      ci0 = wp.max(l0.color_intensity, wp.vec3(0.0)) if l0.active else wp.vec3(0.0)
      cos_o = l0.cos_outer
      l0_type = l0.type
      if (
        l0.shape == wp.static(shape_rect)
        or l0.shape == wp.static(shape_disk)
        or l0_type == wp.static(light_cosine)
      ):
        cos_o = wp.max(cos_o, 0.0)
      ir2 = l0.inv_range_sq
      is_classic = (
        wp.abs(l0.attenuation[0] - 1.0) > 1.0e-6
        or wp.abs(l0.attenuation[1]) > 1.0e-6
        or wp.abs(l0.attenuation[2]) > 1.0e-6
      )
      ies_id = l0.ies
      has_ies = ies_id != 0
      is_tube = l0_type == wp.static(light_tube)
      dir_varies = bool(False)
      ir2_varies = bool(False)
      for r in range(1, nrows):
        lr = packed[r, li]
        pmin = wp.min(pmin, lr.pos)
        pmax = wp.max(pmax, lr.pos)
        ext = wp.max(ext, wp.max(lr.radius, wp.length(lr.half)))
        if lr.active:
          lumr = 0.2126 * lr.color[0] + 0.7152 * lr.color[1] + 0.0722 * lr.color[2]
          fl = wp.max(fl, wp.max(lumr * lr.intensity, 0.0))
        cr = lr.cos_outer
        lr_type = lr.type
        if (
          lr.shape == wp.static(shape_rect)
          or lr.shape == wp.static(shape_disk)
          or lr_type == wp.static(light_cosine)
        ):
          cr = wp.max(cr, 0.0)
        cos_o = wp.min(cos_o, cr)
        if wp.length_sq(lr.dir - l0.dir) > 1.0e-10:
          dir_varies = True
        if (
          wp.abs(lr.attenuation[0] - 1.0) > 1.0e-6
          or wp.abs(lr.attenuation[1]) > 1.0e-6
          or wp.abs(lr.attenuation[2]) > 1.0e-6
        ):
          is_classic = True
        if lr.ies != 0:
          has_ies = True
        if lr_type == wp.static(light_tube):
          is_tube = True
        if wp.abs(lr.inv_range_sq - ir2) > 1.0e-5:
          ir2_varies = True
      if has_ies and has_ies_profiles != 0 and ies_id > 0:
        prof = ies_profiles[ies_id - 1]
        fl = fl * prof.max_bound
        if not is_tube and not dir_varies and prof.cos_outer >= 0.0:
          cos_o = wp.max(cos_o, prof.cos_outer)
          ci0 = ci0 * prof.cone_mean
        else:
          ci0 = ci0 * prof.sph_mean
      if floor_dark != 0 and fl <= 0.0:
        fl = 1.0
      if is_classic or ir2_varies:
        ir2 = -1.0
      elif has_ies:
        if has_ies_profiles == 0 or ies_id <= 0:
          ir2 = -1.0
        elif ir2 == 0.0:
          ir2 = wp.min(wp.static(IES_RANGE_EPS) / wp.max(fl, 1.0e-12), wp.static(IES_MAX_INV_RANGE_SQ))
      if dir_varies:
        cos_o = -3.0
      pos_c = 0.5 * (pmin + pmax)
      rad = ext + 0.5 * wp.length(pmax - pmin)
      bmin = wp.min(bmin, pos_c - wp.vec3(rad, rad, rad))
      bmax = wp.max(bmax, pos_c + wp.vec3(rad, rad, rad))
      leaf_flux[first + k] = fl
      sum_fl += fl
      sum_rgb += ci0
      max_fl = wp.max(max_fl, fl)
      if ir2 < 0.0:
        lflags = lflags | 4
        lflags = lflags | 2
      elif ir2 > 0.0:
        lflags = lflags | 1
        max_r = wp.max(max_r, 1.0 / wp.sqrt(ir2))
        sum_w_ir2 += fl * ir2
      else:
        lflags = lflags | 2
      ax_k = wp.vec3(0.0)
      if cos_o >= 0.0:
        dlen = wp.length(l0.dir)
        if dlen > 1.0e-6:
          ax_k = (l0.dir / dlen) * (0.5 + 0.5 * wp.clamp(cos_o, 0.0, 1.0))
      if k == 0:
        leaf_ax = ax_k
        leaf_ax_fl = fl
      else:
        leaf_ax = _merge_cone_dev(leaf_ax, ax_k, leaf_ax_fl, fl)
        leaf_ax_fl += fl
    node.bounds_min = bmin
    node.bounds_max = bmax
    node.flux = sum_fl
    node.axis_cone = leaf_ax
    nodes[idx] = node
    node_flux_rgb[idx] = sum_rgb
    has_bounded = (lflags & 1) != 0
    has_unbounded = (lflags & 2) != 0
    has_nofalloff = (lflags & 4) != 0
    out_r = 0.0 if has_unbounded else max_r
    out_ir2 = float(0.0)
    if has_nofalloff or (has_bounded and has_unbounded):
      out_ir2 = -1.0
    elif has_unbounded:
      out_ir2 = 0.0
    elif sum_fl > 0.0:
      out_ir2 = sum_w_ir2 / wp.max(sum_fl, 1.0e-12)
    node_range[idx] = wp.vec3(out_r, out_ir2, max_fl)
    w_sum_out[idx] = sum_fl
    w_ir2_out[idx] = sum_w_ir2
    flags_out[idx] = lflags

  return _refit_bvh_leaves


@wp.kernel
def _refit_bvh_internal(
  refit_order: wp.array1d[wp.int32],
  level_offset: int,
  nodes: wp.array1d[LightBVHNode],
  node_flux_rgb: wp.array1d[wp.vec3],
  node_range: wp.array1d[wp.vec3],
  w_sum_io: wp.array1d[wp.float32],
  w_ir2_io: wp.array1d[wp.float32],
  flags_io: wp.array1d[wp.int32],
):
  """Bottom-up internal node merge for in-place GPU LightBVH refit."""
  idx = refit_order[level_offset + wp.tid()]
  node = nodes[idx]
  lf = node.left_or_first
  rc = node.right_or_count
  nl = nodes[lf]
  nr = nodes[rc]
  node.bounds_min = wp.min(nl.bounds_min, nr.bounds_min)
  node.bounds_max = wp.max(nl.bounds_max, nr.bounds_max)
  node.flux = nl.flux + nr.flux
  node.axis_cone = _merge_cone_dev(nl.axis_cone, nr.axis_cone, nl.flux, nr.flux)
  nodes[idx] = node
  node_flux_rgb[idx] = node_flux_rgb[lf] + node_flux_rgb[rc]
  fl = flags_io[lf] | flags_io[rc]
  ws = w_sum_io[lf] + w_sum_io[rc]
  wi = w_ir2_io[lf] + w_ir2_io[rc]
  has_bounded = (fl & 1) != 0
  has_unbounded = (fl & 2) != 0
  has_nofalloff = (fl & 4) != 0
  nr_l = node_range[lf]
  nr_r = node_range[rc]
  out_r = 0.0 if has_unbounded else wp.max(nr_l[0], nr_r[0])
  out_ir2 = float(0.0)
  if has_nofalloff or (has_bounded and has_unbounded):
    out_ir2 = -1.0
  elif has_unbounded:
    out_ir2 = 0.0
  elif ws > 0.0:
    out_ir2 = wi / wp.max(ws, 1.0e-12)
  node_range[idx] = wp.vec3(out_r, out_ir2, wp.max(nr_l[2], nr_r[2]))
  w_sum_io[idx] = ws
  w_ir2_io[idx] = wi
  flags_io[idx] = fl


def build_light_extras(
  *,
  device: wp.Device,
  bvh: LightBVH | None = None,
  textures: wp.array[wp.Texture2D, [int]] | None = None,
  light_link: wp.array[wp.uint64, [int]] | None = None,
  shadow_link: wp.array[wp.uint64, [int]] | None = None,
  inst_light_link: wp.array[wp.uint64, [int]] | None = None,
  inst_shadow_link: wp.array[wp.uint64, [int]] | None = None,
  linking_active: bool = False,
  frame_seed: int = 0,
) -> wp.array[LightExtras, [1]]:
  """Builds a 1-element device array of `LightExtras` for `Lights.extras`."""
  e = LightExtras()
  if bvh is not None and (bvh.nnode > 0 or bvh.ndir > 0):
    e.bvh_nodes = bvh.nodes
    e.bvh_order = bvh.order
    e.bvh_leaf_flux = bvh.leaf_flux
    e.bvh_miss_next = bvh.miss_next
    e.bvh_node_flux_rgb = bvh.node_flux_rgb
    e.bvh_node_range = bvh.node_range
    e.bvh_nnode = bvh.nnode
    e.bvh_dir_lights = bvh.dir_lights
    e.bvh_ndir = bvh.ndir
    e.bvh_active = 1
    e.bvh_rgb_exact = 1 if bvh.rgb_exact else 0
    e.bvh_frame_seed = frame_seed
  else:
    e.bvh_nodes = wp.zeros(1, dtype=LightBVHNode, device=device)
    e.bvh_order = wp.zeros(1, dtype=wp.int32, device=device)
    e.bvh_leaf_flux = wp.zeros(1, dtype=wp.float32, device=device)
    e.bvh_miss_next = wp.zeros(1, dtype=wp.int32, device=device)
    e.bvh_node_flux_rgb = wp.zeros(1, dtype=wp.vec3, device=device)
    e.bvh_node_range = wp.zeros(1, dtype=wp.vec3, device=device)
    e.bvh_nnode = 0
    e.bvh_dir_lights = wp.zeros(1, dtype=wp.int32, device=device)
    e.bvh_ndir = 0
    e.bvh_active = 0
    e.bvh_rgb_exact = 0
    e.bvh_frame_seed = 0
  if textures is not None:
    e.textures = textures
  else:
    e.textures = wp.zeros(1, dtype=wp.Texture2D, device=device)
  ones = wp.array([DEFAULT_LINK_MASK], dtype=wp.uint64, device=device)
  e.light_link = light_link if light_link is not None else ones
  e.shadow_link = shadow_link if shadow_link is not None else ones
  e.inst_light_link = inst_light_link if inst_light_link is not None else ones
  e.inst_shadow_link = inst_shadow_link if inst_shadow_link is not None else ones
  e.linking_active = 1 if linking_active else 0
  return wp.array([e], dtype=LightExtras, device=device)
