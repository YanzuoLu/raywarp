"""Shared light-grid cell lookup and scalar-register top-K light ranking (`@wp.func(inline=True)`).

Single source of truth used by both OptiX inline rich (`thin_fast_rich_programs.py`) and software
BVH inline rich (`thin_fast_software_rich.py`):
- Pre-hoists `hot_row`, `spotted`, `falloff`, and cell bounds before the cell loop,
- Early-culls inactive, back-facing, and out-of-range lights BEFORE `sqrt`/`div` and color loads,
- Keeps top-4 / top-8 heaps strictly in scalar registers (`0 B .local`, `0 call.uni`),
- Returns `(next_li, weak_y, next_y)` for C0 continuous `(K+1)`-th margin handoff across rank swaps.
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.generic import device_generic
from raywarp.core.post.grading import color as grading_color
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.shade.lights import ies as ies_lib
from raywarp.core.shade.lights import punctual, sources
from raywarp.core.shade.lights.punctual import RichLightFields
from raywarp.core.shade.materials import brdf, material
from raywarp.core.shade.materials.material import Lobes

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Maximum top-K exact lights ranked inline in OptiX & SW rich (`BALANCED=4`, `QUALITY=8`, `refl=2`).
LIGHT_CAP_MAX: Final = 8
TopLightIds = wp.types.vector(length=LIGHT_CAP_MAX, dtype=int)


@wp.func(inline=True)
@device_generic
def cell_range[L: RichLightFields](
  lit: L,
  worldid: int,
  point: wp.vec3,
  normal: wp.vec3,
) -> tuple[int, int, int, wp.vec3]:
  """Inline light-grid cell lookup matching `sources.make_cell` (0 non-OptiX calls)."""
  zero = wp.vec3(0.0)
  rows = lit.grid_valid.shape[0] // 2
  if rows == 0 or lit.grid_valid[worldid % rows] == 0:
    return -1, 0, lit.nlight, zero
  q = (point - lit.grid_origin) * lit.grid_inv_cell
  if (
    q[0] < 0.0
    or q[1] < 0.0
    or q[2] < 0.0
    or q[0] >= float(lit.grid_dims[0])
    or q[1] >= float(lit.grid_dims[1])
    or q[2] >= float(lit.grid_dims[2])
  ):
    return -1, 0, lit.nlight, zero
  c = punctual.cell_of(lit.grid_origin, lit.grid_inv_cell, lit.grid_dims, point, normal)
  far = sources.far_field(lit, worldid, c, normal)
  ncell = lit.grid_dims[0] * lit.grid_dims[1] * lit.grid_dims[2]
  ndynamic = lit.grid_start[ncell + 1] - lit.grid_start[ncell]
  if ndynamic == 0:
    return -2, lit.grid_start[c], lit.grid_start[c + 1], far
  count = lit.grid_start[c + 1] - lit.grid_start[c]
  return c, 0, count + ndynamic, far


@wp.func(inline=True)
@device_generic
def cell_light[L: RichLightFields](lit: L, cell: int, j: int) -> int:
  """Light id of grid slot `j` matching `sources.make_cell`."""
  if cell == -2:
    return lit.grid_lights[j]
  if cell >= 0:
    start = lit.grid_start[cell]
    count = lit.grid_start[cell + 1] - start
    if j >= count:
      ncell = lit.grid_dims[0] * lit.grid_dims[1] * lit.grid_dims[2]
      return lit.grid_lights[lit.grid_start[ncell] + j - count]
    return lit.grid_lights[start + j]
  return j


@wp.func(inline=True)
def far_remainder(rest: wp.vec3, lobes: Lobes, coated: bool) -> wp.vec3:
  """Irradiance remainder (light-grid far field + capped-out lights) matching
  `sources.lobe_remainder`."""
  albedo = lobes.diffuse_color + wp.cw_mul(lobes.spec_albedo, lobes.energy_comp)
  if coated and (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0:
    albedo = wp.cw_mul(albedo, material.coat_base_scale(lobes, lobes.coat_nov)) + wp.vec3(lobes.coat_albedo)
  return wp.cw_mul(wp.max(rest, wp.vec3(0.0)), albedo) * brdf.diffuse_lambert()


@wp.func(inline=True)
@device_generic
def hot_estimate_pair[L: RichLightFields](
  lit: L,
  hot_row: int,
  worldid: int,
  li: int,
  spotted: bool,
  falloff: float,
  point: wp.vec3,
  normal: wp.vec3,
  use_ies: bool,
) -> tuple[wp.vec3, wp.vec3]:
  """`(ranking_irradiance, remainder_irradiance)` from `LightHot` with early range/horizon culling
  and bound-folded IES coarse `(bound, azimuthal_mean)` weighting (`use_ies=False` folds IES)."""
  c = punctual._hot_quad(lit.hot, hot_row, li, 2)
  flags = punctual._bits(c[3])
  if (flags & wp.static(punctual.HOT_ACTIVE)) == 0:
    return wp.vec3(0.0), wp.vec3(0.0)
  ltype = flags & wp.static(punctual.HOT_TYPE_MASK)
  if ltype == wp.static(punctual.LIGHT_DIRECTIONAL):
    nol = wp.dot(normal, wp.vec3(-c[0], -c[1], -c[2]))
    if nol <= 0.0:
      return wp.vec3(0.0), wp.vec3(0.0)
    b = punctual._hot_quad(lit.hot, hot_row, li, 1)
    e = wp.vec3(b[0], b[1], b[2]) * nol
    return e, e
  a = punctual._hot_quad(lit.hot, hot_row, li, 0)
  d = wp.vec3(a[0], a[1], a[2]) - point
  nd = wp.dot(normal, d)
  if nd <= 0.0:
    return wp.vec3(0.0), wp.vec3(0.0)
  d2 = wp.length_sq(d)
  inv_r2 = a[3]
  if inv_r2 > 0.0 and d2 * inv_r2 >= 1.0:
    return wp.vec3(0.0), wp.vec3(0.0)
  inv_d = 1.0 / wp.sqrt(wp.max(d2, 1.0e-12))
  nol = nd * inv_d
  att = float(1.0)
  if inv_r2 >= 0.0:
    x = d2 * inv_r2
    w = wp.clamp(1.0 - x * x, 0.0, 1.0)
    att = (w * w) / wp.max(d2, falloff)
  if (flags & wp.static(punctual.HOT_CLASSIC)) != 0:
    att = punctual._classic(att, punctual.fetch(lit, worldid, li).attenuation, d2 * inv_d)
  b = punctual._hot_quad(lit.hot, hot_row, li, 1)
  cos_theta = float(0.0)
  have_cos = bool(False)
  if spotted:
    cos_theta = -wp.dot(d, wp.vec3(c[0], c[1], c[2])) * inv_d
    have_cos = True
    att = punctual._lobe(att, ltype, cos_theta)
    if (flags & wp.static(punctual.HOT_CONED)) != 0 and cos_theta <= b[3]:
      att = att * punctual.cone_factor(punctual.fetch(lit, worldid, li), cos_theta)
  e = wp.vec3(b[0], b[1], b[2]) * (att * nol)
  if use_ies:
    inst = flags >> wp.static(punctual.HOT_IES_SHIFT)
    if inst != 0 and ltype != wp.static(punctual.LIGHT_TUBE):
      if not have_cos:
        cos_theta = -wp.dot(d, wp.vec3(c[0], c[1], c[2])) * inv_d
      iw = ies_lib.coarse(lit.ies, inst, cos_theta)
      return e * iw[0], e * iw[1]
  return e, e


@wp.func(inline=True)
@device_generic
def hot_estimate[L: RichLightFields](
  lit: L,
  hot_row: int,
  worldid: int,
  li: int,
  spotted: bool,
  falloff: float,
  point: wp.vec3,
  normal: wp.vec3,
) -> wp.vec3:
  """Hot-record irradiance estimate with pre-hoisted `hot_row`/`spotted`/`falloff` (non-IES,
  zero `ies_lib` codegen)."""
  c = punctual._hot_quad(lit.hot, hot_row, li, 2)
  flags = punctual._bits(c[3])
  if (flags & wp.static(punctual.HOT_ACTIVE)) == 0:
    return wp.vec3(0.0)
  ltype = flags & wp.static(punctual.HOT_TYPE_MASK)
  if ltype == wp.static(punctual.LIGHT_DIRECTIONAL):
    nol = wp.dot(normal, wp.vec3(-c[0], -c[1], -c[2]))
    if nol <= 0.0:
      return wp.vec3(0.0)
    b = punctual._hot_quad(lit.hot, hot_row, li, 1)
    return wp.vec3(b[0], b[1], b[2]) * nol
  a = punctual._hot_quad(lit.hot, hot_row, li, 0)
  d = wp.vec3(a[0], a[1], a[2]) - point
  nd = wp.dot(normal, d)
  if nd <= 0.0:
    return wp.vec3(0.0)
  d2 = wp.length_sq(d)
  inv_r2 = a[3]
  if inv_r2 > 0.0 and d2 * inv_r2 >= 1.0:
    return wp.vec3(0.0)
  inv_d = 1.0 / wp.sqrt(wp.max(d2, 1.0e-12))
  nol = nd * inv_d
  att = float(1.0)
  if inv_r2 >= 0.0:
    x = d2 * inv_r2
    w = wp.clamp(1.0 - x * x, 0.0, 1.0)
    att = (w * w) / wp.max(d2, falloff)
  if (flags & wp.static(punctual.HOT_CLASSIC)) != 0:
    att = punctual._classic(att, punctual.fetch(lit, worldid, li).attenuation, d2 * inv_d)
  b = punctual._hot_quad(lit.hot, hot_row, li, 1)
  if spotted:
    cos_theta = -wp.dot(d, wp.vec3(c[0], c[1], c[2])) * inv_d
    att = punctual._lobe(att, ltype, cos_theta)
    if (flags & wp.static(punctual.HOT_CONED)) != 0 and cos_theta <= b[3]:
      att = att * punctual.cone_factor(punctual.fetch(lit, worldid, li), cos_theta)
  return wp.vec3(b[0], b[1], b[2]) * (att * nol)


@wp.func(inline=True)
@device_generic
def light_estimate[L: RichLightFields](
  lit: L,
  worldid: int,
  li: int,
  point: wp.vec3,
  normal: wp.vec3,
) -> wp.vec3:
  """Convenience wrapper around `hot_estimate` for single-light lookups."""
  hot_row = punctual.table_row(worldid, lit.hot.shape[0])
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  return hot_estimate(lit, hot_row, worldid, li, spotted, lit.falloff_floor, point, normal)


@wp.func(inline=True)
@device_generic
def light_estimate_rem[L: RichLightFields](
  lit: L,
  worldid: int,
  li: int,
  point: wp.vec3,
  normal: wp.vec3,
  use_ies: bool,
) -> wp.vec3:
  """Remainder irradiance estimate for single light `li` (IES azimuthal-mean weighted when on)."""
  hot_row = punctual.table_row(worldid, lit.hot.shape[0])
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  _rank, rem = hot_estimate_pair(lit, hot_row, worldid, li, spotted, lit.falloff_floor, point, normal, use_ies)
  return rem


@wp.func(inline=True)
def top_light(top: TopLightIds, idx: int) -> int:
  """Constant-indexed read of `top[idx]` (`0 B .local` even with `MAX_UNROLL=6`)."""
  if idx == 0:
    return top[0]
  if idx == 1:
    return top[1]
  if idx == 2:
    return top[2]
  if idx == 3:
    return top[3]
  if idx == 4:
    return top[4]
  if idx == 5:
    return top[5]
  if idx == 6:
    return top[6]
  return top[7]


def _make_rank_top_fns(*, ies: bool, light_linking: bool):  # noqa: C901, PLR0915 (Warp @wp.func factory)
  """Builds specialized `(rank_top4, rank_top8, rank_top)` excluding `ies_lib` / `bvh_lib`
  codegen when `ies=False` / `light_linking=False`."""

  @wp.func(inline=True)
  @device_generic
  def _rank_top4[L: RichLightFields](  # noqa: C901, PLR0915 (scalar-register 4-slot heap, 0 B .local)
    lit: L,
    worldid: int,
    cell: int,
    first: int,
    last: int,
    k_cap: int,
    far: wp.vec3,
    point: wp.vec3,
    normal: wp.vec3,
    use_ies: bool,
    use_link: bool,
    inst_id: int,
  ) -> tuple[TopLightIds, int, wp.vec3, int, float, float]:
    """4-slot scalar-register top-K (`<= 4`, 8 scalar regs, `0 B .local`) light ranking."""
    i0 = int(-1)
    i1 = int(-1)
    i2 = int(-1)
    i3 = int(-1)
    y0 = float(0.0)
    y1 = wp.where(1 >= k_cap, 3.4e38, 0.0)
    y2 = wp.where(2 >= k_cap, 3.4e38, 0.0)
    y3 = wp.where(3 >= k_cap, 3.4e38, 0.0)
    weakest = int(0)
    weak_y = float(0.0)
    next_li = int(-1)
    next_y = float(0.0)
    total = far
    hot_row = punctual.table_row(worldid, lit.hot.shape[0])
    spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
    falloff = lit.falloff_floor
    c_start = int(0)
    c_count = int(0)
    dyn_start = int(0)
    if cell >= 0:
      c_start = lit.grid_start[cell]
      c_count = lit.grid_start[cell + 1] - c_start
      ncell = lit.grid_dims[0] * lit.grid_dims[1] * lit.grid_dims[2]
      dyn_start = lit.grid_start[ncell]
    for j in range(first, last):
      if cell == -2:
        li = lit.grid_lights[j]
      elif cell >= 0:
        li = lit.grid_lights[dyn_start + j - c_count] if j >= c_count else lit.grid_lights[c_start + j]
      else:
        li = j
      if wp.static(light_linking):
        if use_link:
          if not bvh_lib.light_linked(lit.extras[0], li, inst_id):
            continue
      if wp.static(ies):
        re, me = hot_estimate_pair(lit, hot_row, worldid, li, spotted, falloff, point, normal, use_ies)
      else:
        re = hot_estimate(lit, hot_row, worldid, li, spotted, falloff, point, normal)
        me = re
      y = grading_color.luminance(re)
      if y > 0.0:
        total = total + me
        if y > weak_y:
          ev_li = i0
          if weakest == 0:
            ev_li = i0
            y0, i0 = y, li
          elif weakest == 1:
            ev_li = i1
            y1, i1 = y, li
          elif weakest == 2:
            ev_li = i2
            y2, i2 = y, li
          else:
            ev_li = i3
            y3, i3 = y, li
          if ev_li >= 0 and weak_y > next_y:
            next_y = weak_y
            next_li = ev_li
          weakest, weak_y = 0, y0
          if y1 < weak_y:
            weakest, weak_y = 1, y1
          if y2 < weak_y:
            weakest, weak_y = 2, y2
          if y3 < weak_y:
            weakest, weak_y = 3, y3
        elif y > next_y:
          next_y = y
          next_li = li
    top = TopLightIds(i0, i1, i2, i3, -1, -1, -1, -1)
    n = wp.where(i0 >= 0, 1, 0) + wp.where(i1 >= 0, 1, 0) + wp.where(i2 >= 0, 1, 0) + wp.where(i3 >= 0, 1, 0)
    for k in range(n):
      if wp.static(ies):
        _rk, mk = hot_estimate_pair(lit, hot_row, worldid, top_light(top, k), spotted, falloff, point, normal, use_ies)
      else:
        mk = hot_estimate(lit, hot_row, worldid, top_light(top, k), spotted, falloff, point, normal)
      total = total - mk
    return top, n, wp.max(total, wp.vec3(0.0)), next_li, weak_y, next_y

  @wp.func(inline=True)
  @device_generic
  def _rank_top8[L: RichLightFields](  # noqa: C901, PLR0915 (scalar top-8 heap for 0 B .local)
    lit: L,
    worldid: int,
    cell: int,
    first: int,
    last: int,
    k_cap: int,
    far: wp.vec3,
    point: wp.vec3,
    normal: wp.vec3,
    use_ies: bool,
    use_link: bool,
    inst_id: int,
  ) -> tuple[TopLightIds, int, wp.vec3, int, float, float]:
    """8-slot scalar-register top-K (`5..8`, `0 B .local`) light ranking."""
    i0 = int(-1)
    i1 = int(-1)
    i2 = int(-1)
    i3 = int(-1)
    i4 = int(-1)
    i5 = int(-1)
    i6 = int(-1)
    i7 = int(-1)
    y0 = float(0.0)
    y1 = float(0.0)
    y2 = float(0.0)
    y3 = float(0.0)
    y4 = float(0.0)
    y5 = wp.where(5 >= k_cap, 3.4e38, 0.0)
    y6 = wp.where(6 >= k_cap, 3.4e38, 0.0)
    y7 = wp.where(7 >= k_cap, 3.4e38, 0.0)
    weakest = int(0)
    weak_y = float(0.0)
    next_li = int(-1)
    next_y = float(0.0)
    total = far
    hot_row = punctual.table_row(worldid, lit.hot.shape[0])
    spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
    falloff = lit.falloff_floor
    c_start = int(0)
    c_count = int(0)
    dyn_start = int(0)
    if cell >= 0:
      c_start = lit.grid_start[cell]
      c_count = lit.grid_start[cell + 1] - c_start
      ncell = lit.grid_dims[0] * lit.grid_dims[1] * lit.grid_dims[2]
      dyn_start = lit.grid_start[ncell]
    for j in range(first, last):
      if cell == -2:
        li = lit.grid_lights[j]
      elif cell >= 0:
        li = lit.grid_lights[dyn_start + j - c_count] if j >= c_count else lit.grid_lights[c_start + j]
      else:
        li = j
      if wp.static(light_linking):
        if use_link:
          if not bvh_lib.light_linked(lit.extras[0], li, inst_id):
            continue
      if wp.static(ies):
        re, me = hot_estimate_pair(lit, hot_row, worldid, li, spotted, falloff, point, normal, use_ies)
      else:
        re = hot_estimate(lit, hot_row, worldid, li, spotted, falloff, point, normal)
        me = re
      y = grading_color.luminance(re)
      if y > 0.0:
        total = total + me
        if y > weak_y:
          ev_li = i0
          if weakest == 0:
            ev_li = i0
            y0, i0 = y, li
          elif weakest == 1:
            ev_li = i1
            y1, i1 = y, li
          elif weakest == 2:
            ev_li = i2
            y2, i2 = y, li
          elif weakest == 3:
            ev_li = i3
            y3, i3 = y, li
          elif weakest == 4:
            ev_li = i4
            y4, i4 = y, li
          elif weakest == 5:
            ev_li = i5
            y5, i5 = y, li
          elif weakest == 6:
            ev_li = i6
            y6, i6 = y, li
          else:
            ev_li = i7
            y7, i7 = y, li
          if ev_li >= 0 and weak_y > next_y:
            next_y = weak_y
            next_li = ev_li
          weakest, weak_y = 0, y0
          if y1 < weak_y:
            weakest, weak_y = 1, y1
          if y2 < weak_y:
            weakest, weak_y = 2, y2
          if y3 < weak_y:
            weakest, weak_y = 3, y3
          if y4 < weak_y:
            weakest, weak_y = 4, y4
          if y5 < weak_y:
            weakest, weak_y = 5, y5
          if y6 < weak_y:
            weakest, weak_y = 6, y6
          if y7 < weak_y:
            weakest, weak_y = 7, y7
        elif y > next_y:
          next_y = y
          next_li = li
    top = TopLightIds(i0, i1, i2, i3, i4, i5, i6, i7)
    n = (
      wp.where(i0 >= 0, 1, 0)
      + wp.where(i1 >= 0, 1, 0)
      + wp.where(i2 >= 0, 1, 0)
      + wp.where(i3 >= 0, 1, 0)
      + wp.where(i4 >= 0, 1, 0)
      + wp.where(i5 >= 0, 1, 0)
      + wp.where(i6 >= 0, 1, 0)
      + wp.where(i7 >= 0, 1, 0)
    )
    for k in range(n):
      if wp.static(ies):
        _rk, mk = hot_estimate_pair(lit, hot_row, worldid, top_light(top, k), spotted, falloff, point, normal, use_ies)
      else:
        mk = hot_estimate(lit, hot_row, worldid, top_light(top, k), spotted, falloff, point, normal)
      total = total - mk
    return top, n, wp.max(total, wp.vec3(0.0)), next_li, weak_y, next_y

  @wp.func(inline=True)
  @device_generic
  def _rank_top[L: RichLightFields](
    lit: L,
    worldid: int,
    cell: int,
    first: int,
    last: int,
    k_cap: int,
    far: wp.vec3,
    point: wp.vec3,
    normal: wp.vec3,
    use_ies: bool,
    use_link: bool,
    inst_id: int,
  ) -> tuple[TopLightIds, int, wp.vec3, int, float, float]:
    """Dispatches `k_cap <= 4` to 4-slot heap and `5..8` to 8-slot heap."""
    if k_cap <= 4:
      return _rank_top4(lit, worldid, cell, first, last, k_cap, far, point, normal, use_ies, use_link, inst_id)
    return _rank_top8(lit, worldid, cell, first, last, k_cap, far, point, normal, use_ies, use_link, inst_id)

  return _rank_top4, _rank_top8, _rank_top


rank_top4, rank_top8, rank_top = _make_rank_top_fns(ies=True, light_linking=True)
_rank_top4_plain, _rank_top8_plain, rank_top_plain = _make_rank_top_fns(ies=False, light_linking=False)


@wp.func(inline=True)
def _bvh_cone_culls(
  axis_cone: wp.vec3,
  to_c: wp.vec3,
  radius: float,
  dist_sq: float,
  inv_dist: float,
) -> bool:
  """Inlined cone-culling test matching `sources._node_cone_culls` (0 device calls)."""
  ax_sq = wp.length_sq(axis_cone)
  if ax_sq <= 1.0e-8 or dist_sq <= radius * radius:
    return False
  ax_len = wp.sqrt(ax_sq)
  axis = axis_cone / ax_len
  cos_o = wp.clamp(2.0 * ax_len - 1.0, 0.0, 1.0)
  sin_o = wp.sqrt(wp.max(0.0, 1.0 - cos_o * cos_o))
  sin_u = wp.min(radius * inv_dist, 1.0)
  cos_u = wp.sqrt(wp.max(0.0, 1.0 - sin_u * sin_u))
  cos_e = wp.dot(axis, -to_c) * inv_dist
  return cos_e <= cos_o * cos_u - sin_o * sin_u


@wp.func(inline=True)
@device_generic
def bvh_local_irradiance[L: RichLightFields](
  lit: L,
  worldid: int,
  point: wp.vec3,
  normal: wp.vec3,
  use_ies: bool,
  inv_theta2: float,
) -> wp.vec3:
  """O(log N) stackless cone-culled Barnes-Hut local-light irradiance over `LightBVH` (0B local)."""
  extras = lit.extras[0]
  if extras.bvh_nnode <= 0:
    return wp.vec3(0.0)
  total = wp.vec3(0.0)
  hot_row = punctual.table_row(worldid, lit.hot.shape[0])
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  falloff = lit.falloff_floor
  can_cluster = extras.bvh_rgb_exact != 0
  idx = int(0)
  while idx >= 0:
    node = extras.bvh_nodes[idx]
    mn = extras.bvh_miss_next[idx]
    if node.left_or_first < 0:
      first = -(node.left_or_first + 1)
      count = wp.max(node.right_or_count, 1)
      for k in range(count):
        li = extras.bvh_order[first + k]
        _re, me = hot_estimate_pair(lit, hot_row, worldid, li, spotted, falloff, point, normal, use_ies)
        total = total + me
      idx = mn
      continue
    if node.flux <= 0.0:
      idx = mn
      continue
    center = (node.bounds_min + node.bounds_max) * 0.5
    half = (node.bounds_max - node.bounds_min) * 0.5
    radius_sq = wp.length_sq(half)
    radius = wp.sqrt(radius_sq)
    to_c = center - point
    dist_sq = wp.length_sq(to_c)
    nrange = extras.bvh_node_range[idx]
    max_r = nrange[0]
    if max_r > 0.0:
      lim = max_r + radius
      if dist_sq >= lim * lim:
        idx = mn
        continue
    if dist_sq > radius_sq:
      if wp.dot(normal, to_c) <= -radius:
        idx = mn
        continue
      inv_dist = 1.0 / wp.sqrt(dist_sq)
      if _bvh_cone_culls(node.axis_cone, to_c, radius, dist_sq, inv_dist):
        idx = mn
        continue
    if (
      can_cluster
      and nrange[1] >= 0.0
      and dist_sq > radius_sq * inv_theta2
      and sources._can_collapse_node(extras, node)
    ):
      total = total + bvh_lib.cluster_irradiance(extras, idx, point, normal, falloff)
      idx = mn
      continue
    idx = idx + 1
  return total


@wp.func(inline=True)
@device_generic
def rank_bvh_cut4[L: RichLightFields](  # noqa: C901, PLR0915 (stackless scalar-register LightBVH top-4, 0 B .local)
  lit: L,
  worldid: int,
  k_cap: int,
  point: wp.vec3,
  normal: wp.vec3,
  use_ies: bool,
  use_link: bool,
  inst_id: int,
  is_reflection: bool,
) -> tuple[TopLightIds, int, wp.vec3, int, float, float]:
  """Stackless scalar-register Barnes-Hut `LightBVH` cut (`k_cap <= 4`, `0 B .local`) matching
  `sources._rank_bvh_cut` with greedy seed descent + cone/range culling + C0 `(K+1)`-th handoff."""
  extras = lit.extras[0]
  i0 = int(-1)
  i1 = int(-1)
  i2 = int(-1)
  i3 = int(-1)
  y0 = float(0.0)
  y1 = wp.where(1 >= k_cap, 3.4e38, 0.0)
  y2 = wp.where(2 >= k_cap, 3.4e38, 0.0)
  y3 = wp.where(3 >= k_cap, 3.4e38, 0.0)
  weakest = int(0)
  weak_y = float(0.0)
  next_li = int(-1)
  next_y = float(0.0)
  total = wp.vec3(0.0)
  hot_row = punctual.table_row(worldid, lit.hot.shape[0])
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  falloff = lit.falloff_floor

  for di in range(extras.bvh_ndir):
    li = extras.bvh_dir_lights[di]
    if use_link and not bvh_lib.light_linked(extras, li, inst_id):
      continue
    re, me = hot_estimate_pair(lit, hot_row, worldid, li, spotted, falloff, point, normal, use_ies)
    y = grading_color.luminance(re)
    if y > 0.0:
      total = total + me
      if y > weak_y:
        ev_li = i0
        if weakest == 0:
          ev_li = i0
          y0, i0 = y, li
        elif weakest == 1:
          ev_li = i1
          y1, i1 = y, li
        elif weakest == 2:
          ev_li = i2
          y2, i2 = y, li
        else:
          ev_li = i3
          y3, i3 = y, li
        if ev_li >= 0 and weak_y > next_y:
          next_y = weak_y
          next_li = ev_li
        weakest, weak_y = 0, y0
        if y1 < weak_y:
          weakest, weak_y = 1, y1
        if y2 < weak_y:
          weakest, weak_y = 2, y2
        if y3 < weak_y:
          weakest, weak_y = 3, y3
      elif y > next_y:
        next_y = y
        next_li = li

  if extras.bvh_nnode > 0:
    seed_leaf = int(0)
    for _depth in range(wp.static(bvh_lib._MAX_DEPTH)):
      snode = extras.bvh_nodes[seed_leaf]
      if snode.left_or_first < 0:
        break
      l_ch = snode.left_or_first
      r_ch = snode.right_or_count
      if l_ch == r_ch:
        seed_leaf = l_ch
      else:
        wl = bvh_lib._node_importance(extras.bvh_nodes[l_ch], point, normal)
        wr = bvh_lib._node_importance(extras.bvh_nodes[r_ch], point, normal)
        seed_leaf = wp.where(wl >= wr, l_ch, r_ch)

    sleaf = extras.bvh_nodes[seed_leaf]
    if sleaf.left_or_first < 0:
      s_first = -(sleaf.left_or_first + 1)
      s_count = wp.max(sleaf.right_or_count, 1)
      for k in range(s_count):
        li = extras.bvh_order[s_first + k]
        if use_link and not bvh_lib.light_linked(extras, li, inst_id):
          continue
        re, me = hot_estimate_pair(lit, hot_row, worldid, li, spotted, falloff, point, normal, use_ies)
        y = grading_color.luminance(re)
        if y > 0.0:
          total = total + me
          if y > weak_y:
            ev_li = i0
            if weakest == 0:
              ev_li = i0
              y0, i0 = y, li
            elif weakest == 1:
              ev_li = i1
              y1, i1 = y, li
            elif weakest == 2:
              ev_li = i2
              y2, i2 = y, li
            else:
              ev_li = i3
              y3, i3 = y, li
            if ev_li >= 0 and weak_y > next_y:
              next_y = weak_y
              next_li = ev_li
            weakest, weak_y = 0, y0
            if y1 < weak_y:
              weakest, weak_y = 1, y1
            if y2 < weak_y:
              weakest, weak_y = 2, y2
            if y3 < weak_y:
              weakest, weak_y = 3, y3
          elif y > next_y:
            next_y = y
            next_li = li
    else:
      seed_leaf = -1

    can_cluster = (extras.bvh_rgb_exact != 0) and (not use_link)
    inv_theta2 = wp.where(
      is_reflection,
      wp.static(float(sources.BVH_REFLECTION_INV_THETA2)),
      wp.static(float(sources.BVH_PRIMARY_INV_THETA2)),
    )
    leaf_budget = wp.where(
      is_reflection,
      wp.where(k_cap <= 2, 6, 10),
      wp.where(k_cap <= 2, 16, 32),
    )
    tie_mult = wp.where(is_reflection, 2.0, 1.25)
    n_leaf_evals = int(0)
    idx = int(0)
    while idx >= 0:
      if idx == seed_leaf:
        idx = extras.bvh_miss_next[idx]
        continue
      node = extras.bvh_nodes[idx]
      mn = extras.bvh_miss_next[idx]
      if node.left_or_first < 0:
        first = -(node.left_or_first + 1)
        count = wp.max(node.right_or_count, 1)
        for k in range(count):
          li = extras.bvh_order[first + k]
          if use_link and not bvh_lib.light_linked(extras, li, inst_id):
            continue
          re, me = hot_estimate_pair(lit, hot_row, worldid, li, spotted, falloff, point, normal, use_ies)
          n_leaf_evals += 1
          y = grading_color.luminance(re)
          if y > 0.0:
            total = total + me
            if y > weak_y:
              ev_li = i0
              if weakest == 0:
                ev_li = i0
                y0, i0 = y, li
              elif weakest == 1:
                ev_li = i1
                y1, i1 = y, li
              elif weakest == 2:
                ev_li = i2
                y2, i2 = y, li
              else:
                ev_li = i3
                y3, i3 = y, li
              if ev_li >= 0 and weak_y > next_y:
                next_y = weak_y
                next_li = ev_li
              weakest, weak_y = 0, y0
              if y1 < weak_y:
                weakest, weak_y = 1, y1
              if y2 < weak_y:
                weakest, weak_y = 2, y2
              if y3 < weak_y:
                weakest, weak_y = 3, y3
            elif y > next_y:
              next_y = y
              next_li = li
        idx = mn
        continue
      if node.flux <= 0.0:
        idx = mn
        continue
      contains_seed = seed_leaf >= 0 and idx <= seed_leaf and (mn < 0 or seed_leaf < mn)
      if not contains_seed:
        center = (node.bounds_min + node.bounds_max) * 0.5
        half = (node.bounds_max - node.bounds_min) * 0.5
        radius_sq = wp.length_sq(half)
        radius = wp.sqrt(radius_sq)
        to_c = center - point
        dist_sq = wp.length_sq(to_c)
        nrange = extras.bvh_node_range[idx]
        max_r = nrange[0]
        if max_r > 0.0:
          lim = max_r + radius
          if dist_sq >= lim * lim:
            idx = mn
            continue
        if dist_sq > radius_sq:
          if wp.dot(normal, to_c) <= -radius:
            idx = mn
            continue
        dist = wp.sqrt(dist_sq)
        inv_dist = 1.0 / wp.max(dist, 1.0e-12)
        if _bvh_cone_culls(node.axis_cone, to_c, radius, dist_sq, inv_dist):
          idx = mn
          continue
        if (
          can_cluster
          and nrange[1] >= 0.0
          and dist_sq > radius_sq * inv_theta2
          and sources._can_collapse_node(extras, node)
        ):
          d_min = wp.max(dist - radius, 0.0)
          min_d2 = wp.max(d_min * d_min, falloff)
          cos_surf_max = float(1.0)
          if dist_sq > radius_sq:
            sin_u = wp.min(radius * inv_dist, 1.0)
            cos_u = wp.sqrt(wp.max(0.0, 1.0 - sin_u * sin_u))
            cos_i = wp.dot(normal, to_c) * inv_dist
            if cos_i < cos_u:
              sin_i = wp.sqrt(wp.max(0.0, 1.0 - cos_i * cos_i))
              cos_surf_max = wp.max(0.0, cos_i * cos_u + sin_i * sin_u)
          max_y = (nrange[2] * cos_surf_max) / min_d2
          if max_y <= weak_y or (weak_y > 0.0 and n_leaf_evals >= leaf_budget and max_y <= weak_y * tie_mult):
            total = total + bvh_lib.cluster_irradiance(extras, idx, point, normal, falloff)
            idx = mn
            continue
      idx = idx + 1

  top = TopLightIds(i0, i1, i2, i3, -1, -1, -1, -1)
  n = wp.where(i0 >= 0, 1, 0) + wp.where(i1 >= 0, 1, 0) + wp.where(i2 >= 0, 1, 0) + wp.where(i3 >= 0, 1, 0)
  for k in range(n):
    _rk, mk = hot_estimate_pair(lit, hot_row, worldid, top_light(top, k), spotted, falloff, point, normal, use_ies)
    total = total - mk
  return top, n, wp.max(total, wp.vec3(0.0)), next_li, weak_y, next_y


@wp.func(inline=True)
@device_generic
def rank_bvh_cut8[L: RichLightFields](  # noqa: C901, PLR0915 (stackless scalar-register LightBVH top-8, 0 B .local)
  lit: L,
  worldid: int,
  k_cap: int,
  point: wp.vec3,
  normal: wp.vec3,
  use_ies: bool,
  use_link: bool,
  inst_id: int,
  is_reflection: bool,
) -> tuple[TopLightIds, int, wp.vec3, int, float, float]:
  """Stackless scalar-register Barnes-Hut `LightBVH` cut (`k_cap in 5..8`, `0 B .local`)."""
  extras = lit.extras[0]
  i0 = int(-1)
  i1 = int(-1)
  i2 = int(-1)
  i3 = int(-1)
  i4 = int(-1)
  i5 = int(-1)
  i6 = int(-1)
  i7 = int(-1)
  y0 = float(0.0)
  y1 = float(0.0)
  y2 = float(0.0)
  y3 = float(0.0)
  y4 = float(0.0)
  y5 = wp.where(5 >= k_cap, 3.4e38, 0.0)
  y6 = wp.where(6 >= k_cap, 3.4e38, 0.0)
  y7 = wp.where(7 >= k_cap, 3.4e38, 0.0)
  weakest = int(0)
  weak_y = float(0.0)
  next_li = int(-1)
  next_y = float(0.0)
  total = wp.vec3(0.0)
  hot_row = punctual.table_row(worldid, lit.hot.shape[0])
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  falloff = lit.falloff_floor

  for di in range(extras.bvh_ndir):
    li = extras.bvh_dir_lights[di]
    if use_link and not bvh_lib.light_linked(extras, li, inst_id):
      continue
    re, me = hot_estimate_pair(lit, hot_row, worldid, li, spotted, falloff, point, normal, use_ies)
    y = grading_color.luminance(re)
    if y > 0.0:
      total = total + me
      if y > weak_y:
        ev_li = i0
        if weakest == 0:
          ev_li = i0
          y0, i0 = y, li
        elif weakest == 1:
          ev_li = i1
          y1, i1 = y, li
        elif weakest == 2:
          ev_li = i2
          y2, i2 = y, li
        elif weakest == 3:
          ev_li = i3
          y3, i3 = y, li
        elif weakest == 4:
          ev_li = i4
          y4, i4 = y, li
        elif weakest == 5:
          ev_li = i5
          y5, i5 = y, li
        elif weakest == 6:
          ev_li = i6
          y6, i6 = y, li
        else:
          ev_li = i7
          y7, i7 = y, li
        if ev_li >= 0 and weak_y > next_y:
          next_y = weak_y
          next_li = ev_li
        weakest, weak_y = 0, y0
        if y1 < weak_y:
          weakest, weak_y = 1, y1
        if y2 < weak_y:
          weakest, weak_y = 2, y2
        if y3 < weak_y:
          weakest, weak_y = 3, y3
        if y4 < weak_y:
          weakest, weak_y = 4, y4
        if y5 < weak_y:
          weakest, weak_y = 5, y5
        if y6 < weak_y:
          weakest, weak_y = 6, y6
        if y7 < weak_y:
          weakest, weak_y = 7, y7
      elif y > next_y:
        next_y = y
        next_li = li

  if extras.bvh_nnode > 0:
    seed_leaf = int(0)
    for _depth in range(wp.static(bvh_lib._MAX_DEPTH)):
      snode = extras.bvh_nodes[seed_leaf]
      if snode.left_or_first < 0:
        break
      l_ch = snode.left_or_first
      r_ch = snode.right_or_count
      if l_ch == r_ch:
        seed_leaf = l_ch
      else:
        wl = bvh_lib._node_importance(extras.bvh_nodes[l_ch], point, normal)
        wr = bvh_lib._node_importance(extras.bvh_nodes[r_ch], point, normal)
        seed_leaf = wp.where(wl >= wr, l_ch, r_ch)

    sleaf = extras.bvh_nodes[seed_leaf]
    if sleaf.left_or_first < 0:
      s_first = -(sleaf.left_or_first + 1)
      s_count = wp.max(sleaf.right_or_count, 1)
      for k in range(s_count):
        li = extras.bvh_order[s_first + k]
        if use_link and not bvh_lib.light_linked(extras, li, inst_id):
          continue
        re, me = hot_estimate_pair(lit, hot_row, worldid, li, spotted, falloff, point, normal, use_ies)
        y = grading_color.luminance(re)
        if y > 0.0:
          total = total + me
          if y > weak_y:
            ev_li = i0
            if weakest == 0:
              ev_li = i0
              y0, i0 = y, li
            elif weakest == 1:
              ev_li = i1
              y1, i1 = y, li
            elif weakest == 2:
              ev_li = i2
              y2, i2 = y, li
            elif weakest == 3:
              ev_li = i3
              y3, i3 = y, li
            elif weakest == 4:
              ev_li = i4
              y4, i4 = y, li
            elif weakest == 5:
              ev_li = i5
              y5, i5 = y, li
            elif weakest == 6:
              ev_li = i6
              y6, i6 = y, li
            else:
              ev_li = i7
              y7, i7 = y, li
            if ev_li >= 0 and weak_y > next_y:
              next_y = weak_y
              next_li = ev_li
            weakest, weak_y = 0, y0
            if y1 < weak_y:
              weakest, weak_y = 1, y1
            if y2 < weak_y:
              weakest, weak_y = 2, y2
            if y3 < weak_y:
              weakest, weak_y = 3, y3
            if y4 < weak_y:
              weakest, weak_y = 4, y4
            if y5 < weak_y:
              weakest, weak_y = 5, y5
            if y6 < weak_y:
              weakest, weak_y = 6, y6
            if y7 < weak_y:
              weakest, weak_y = 7, y7
          elif y > next_y:
            next_y = y
            next_li = li
    else:
      seed_leaf = -1

    can_cluster = (extras.bvh_rgb_exact != 0) and (not use_link)
    inv_theta2 = wp.where(
      is_reflection,
      wp.static(float(sources.BVH_REFLECTION_INV_THETA2)),
      wp.static(float(sources.BVH_PRIMARY_INV_THETA2)),
    )
    leaf_budget = wp.where(is_reflection, 16, 48)
    tie_mult = wp.where(is_reflection, 2.0, 1.25)
    n_leaf_evals = int(0)
    idx = int(0)
    while idx >= 0:
      if idx == seed_leaf:
        idx = extras.bvh_miss_next[idx]
        continue
      node = extras.bvh_nodes[idx]
      mn = extras.bvh_miss_next[idx]
      if node.left_or_first < 0:
        first = -(node.left_or_first + 1)
        count = wp.max(node.right_or_count, 1)
        for k in range(count):
          li = extras.bvh_order[first + k]
          if use_link and not bvh_lib.light_linked(extras, li, inst_id):
            continue
          re, me = hot_estimate_pair(lit, hot_row, worldid, li, spotted, falloff, point, normal, use_ies)
          n_leaf_evals += 1
          y = grading_color.luminance(re)
          if y > 0.0:
            total = total + me
            if y > weak_y:
              ev_li = i0
              if weakest == 0:
                ev_li = i0
                y0, i0 = y, li
              elif weakest == 1:
                ev_li = i1
                y1, i1 = y, li
              elif weakest == 2:
                ev_li = i2
                y2, i2 = y, li
              elif weakest == 3:
                ev_li = i3
                y3, i3 = y, li
              elif weakest == 4:
                ev_li = i4
                y4, i4 = y, li
              elif weakest == 5:
                ev_li = i5
                y5, i5 = y, li
              elif weakest == 6:
                ev_li = i6
                y6, i6 = y, li
              else:
                ev_li = i7
                y7, i7 = y, li
              if ev_li >= 0 and weak_y > next_y:
                next_y = weak_y
                next_li = ev_li
              weakest, weak_y = 0, y0
              if y1 < weak_y:
                weakest, weak_y = 1, y1
              if y2 < weak_y:
                weakest, weak_y = 2, y2
              if y3 < weak_y:
                weakest, weak_y = 3, y3
              if y4 < weak_y:
                weakest, weak_y = 4, y4
              if y5 < weak_y:
                weakest, weak_y = 5, y5
              if y6 < weak_y:
                weakest, weak_y = 6, y6
              if y7 < weak_y:
                weakest, weak_y = 7, y7
            elif y > next_y:
              next_y = y
              next_li = li
        idx = mn
        continue
      if node.flux <= 0.0:
        idx = mn
        continue
      contains_seed = seed_leaf >= 0 and idx <= seed_leaf and (mn < 0 or seed_leaf < mn)
      if not contains_seed:
        center = (node.bounds_min + node.bounds_max) * 0.5
        half = (node.bounds_max - node.bounds_min) * 0.5
        radius_sq = wp.length_sq(half)
        radius = wp.sqrt(radius_sq)
        to_c = center - point
        dist_sq = wp.length_sq(to_c)
        nrange = extras.bvh_node_range[idx]
        max_r = nrange[0]
        if max_r > 0.0:
          lim = max_r + radius
          if dist_sq >= lim * lim:
            idx = mn
            continue
        if dist_sq > radius_sq:
          if wp.dot(normal, to_c) <= -radius:
            idx = mn
            continue
        dist = wp.sqrt(dist_sq)
        inv_dist = 1.0 / wp.max(dist, 1.0e-12)
        if _bvh_cone_culls(node.axis_cone, to_c, radius, dist_sq, inv_dist):
          idx = mn
          continue
        if (
          can_cluster
          and nrange[1] >= 0.0
          and dist_sq > radius_sq * inv_theta2
          and sources._can_collapse_node(extras, node)
        ):
          d_min = wp.max(dist - radius, 0.0)
          min_d2 = wp.max(d_min * d_min, falloff)
          cos_surf_max = float(1.0)
          if dist_sq > radius_sq:
            sin_u = wp.min(radius * inv_dist, 1.0)
            cos_u = wp.sqrt(wp.max(0.0, 1.0 - sin_u * sin_u))
            cos_i = wp.dot(normal, to_c) * inv_dist
            if cos_i < cos_u:
              sin_i = wp.sqrt(wp.max(0.0, 1.0 - cos_i * cos_i))
              cos_surf_max = wp.max(0.0, cos_i * cos_u + sin_i * sin_u)
          max_y = (nrange[2] * cos_surf_max) / min_d2
          if max_y <= weak_y or (weak_y > 0.0 and n_leaf_evals >= leaf_budget and max_y <= weak_y * tie_mult):
            total = total + bvh_lib.cluster_irradiance(extras, idx, point, normal, falloff)
            idx = mn
            continue
      idx = idx + 1

  top = TopLightIds(i0, i1, i2, i3, i4, i5, i6, i7)
  n = (
    wp.where(i0 >= 0, 1, 0)
    + wp.where(i1 >= 0, 1, 0)
    + wp.where(i2 >= 0, 1, 0)
    + wp.where(i3 >= 0, 1, 0)
    + wp.where(i4 >= 0, 1, 0)
    + wp.where(i5 >= 0, 1, 0)
    + wp.where(i6 >= 0, 1, 0)
    + wp.where(i7 >= 0, 1, 0)
  )
  for k in range(n):
    _rk, mk = hot_estimate_pair(lit, hot_row, worldid, top_light(top, k), spotted, falloff, point, normal, use_ies)
    total = total - mk
  return top, n, wp.max(total, wp.vec3(0.0)), next_li, weak_y, next_y


@wp.func(inline=True)
@device_generic
def rank_bvh_cut[L: RichLightFields](
  lit: L,
  worldid: int,
  k_cap: int,
  point: wp.vec3,
  normal: wp.vec3,
  use_ies: bool,
  use_link: bool,
  inst_id: int,
  is_reflection: bool,
) -> tuple[TopLightIds, int, wp.vec3, int, float, float]:
  """Dispatches stackless `LightBVH` cut (`k_cap <= 4` vs `5..8`, `0 B .local`)."""
  if k_cap <= 4:
    return rank_bvh_cut4(lit, worldid, k_cap, point, normal, use_ies, use_link, inst_id, is_reflection)
  return rank_bvh_cut8(lit, worldid, k_cap, point, normal, use_ies, use_link, inst_id, is_reflection)


@wp.func(inline=True)
@device_generic
def light_is_exact[L: RichLightFields](
  lit: L,
  worldid: int,
  li: int,
  point: wp.vec3,
  normal: wp.vec3,
  k_cap: int,
  use_grid: bool,
) -> bool:
  """Whether camera-ray direct lighting evaluates light `li` exactly (for `panel_emissive`
  double-count suppression under LightGrid + `light_cap`)."""
  cell = int(-1)
  first = int(0)
  last = lit.nlight
  if use_grid:
    cell, first, last, _far = cell_range(lit, worldid, point, normal)
  cap = wp.min(k_cap, wp.static(LIGHT_CAP_MAX))
  ranked = cap > 0 and (last - first) > cap
  hot_row = punctual.table_row(worldid, lit.hot.shape[0])
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  falloff = lit.falloff_floor
  y = float(0.0)
  if ranked:
    y = grading_color.luminance(hot_estimate(lit, hot_row, worldid, li, spotted, falloff, point, normal))
  found = bool(False)
  above = int(0)
  for j in range(first, last):
    other = cell_light(lit, cell, j)
    if other == li:
      found = True
    elif ranked and above < cap:
      other_y = grading_color.luminance(hot_estimate(lit, hot_row, worldid, other, spotted, falloff, point, normal))
      if other_y > y or (other_y == y and not found):
        above += 1
  return found and (not ranked or (y > 0.0 and above < cap))
