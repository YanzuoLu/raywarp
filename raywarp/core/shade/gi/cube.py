"""Probe lookups resampled into ambient-cube 3D textures: what camera and reflection hits read
(a few hardware-filtered fetches instead of the 8-probe lookup).

After every update the probe lookup (`probes.lookup`: 8 probes, Chebyshev visibility) is
evaluated at the centre of every texel of a regular grid over the probe box (`subdiv` texels per
probe spacing and axis) for the six axis normals, each looked up from a point biased along its
normal by the volume's normal bias. Shading blends the three axis values facing its normal by the
squared normal components (Valve's ambient cube), sampled at the point pushed one texel along the
normal. One slab of (nz, ny, nx) texels per (group, axis direction), rgb = E / pi times
`Volume.scale`, a = sky visibility; three fetches (`ambient`).

Leaks (bright corners and edges) are kept out by three parts:
1. Wall-aware filtering (`wall_aware`): a static texture of each texel's free distance along the
   six axes (`walls`, traced once at placement: `kernels.walls_kernel`). Per axis, the lookup
   point moves onto a texel centre when a wall lies between it and the other texel of its
   trilinear footprint (or between it and the nearest texel), so hardware filtering never mixes
   in a texel on the other side of a wall, whatever the wall's thickness; a point on a wall's plane
   (a crease) reads the texel on its open side.
2. Validity: a texel face none of whose probes sees it (visible weight below `VISIBLE_MIN`: inside
   geometry, behind furniture, a closet without probes) is invalid instead of a renormalised
   average of occluded probes; invalid faces take the mean of their valid neighbours that no wall
   separates from them (`dilate`: DILATE_PASSES passes, more for a probe volume's cube), texels
   inside solids that of their outside neighbours (a probe volume's cube), then any texel the mean
   of its valid neighbours across walls (one pass); the rest keep their own value (deep inside
   geometry).
3. Placement: the default probe box spans all static geometry and one spacing more (`baked`).

Layout: slab s of (nz, ny, nx) texels, tiled along the texture's depth then height (`layout`); x
spans the slab, so the hardware clamps it, y and z are clamped in the lookup to the slab's texel
centres (no filtering across slabs). The texel budget lowers the subdivision for many slabs
(continuous randomisation, `subdivision`); a cube that cannot fit raises.

Map units, float16. Invalid texel faces are flagged in the staging texels only, by a negative
flag channel (`-1 - value`) during the resample and dilation.
"""

from __future__ import annotations

import enum
import math
import warnings
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.platform.device import host_copy, launch_bands
from raywarp.core.shade.gi.groups import group_used
from raywarp.core.shade.materials.texture import tex3d_f4

if TYPE_CHECKING:
  from collections.abc import Mapping

  from raywarp._base.dims import AnyHostArray

wp.set_module_options({"enable_backward": False})

# (gate, rep, nworld): which groups ran this update (`groups.group_used`).
type GroupGate = tuple[wp.array1d[int], wp.array1d[wp.int32], int]

# Texels per probe spacing and axis: at least SUBDIV, more for texels of at most the scene's
# texel size (`baked._probe_grid`: its derived spacing / SUBDIV, so a coarser gi.spacing or a grid
# coarsened by gi.max_probes keeps it), at most MAX_SUBDIV (it drops until the cube fits its
# budget).
SUBDIV: Final = 4
MAX_SUBDIV: Final = 8
# Texel budget of the slabs of a cube (8 B per texel; the staging texels hold as many: a 128 MB
# texture).
MAX_TEXELS: Final = 1 << 24
# Largest 3D texture side (CUDA).
MAX_SIDE: Final = 16384
FACES: Final = 6
# Largest map value written: the probe maps' and the cube's (float16's largest finite value is
# 65504).
MAP_MAX: Final = 6.0e4
# A texel face is valid when the probes that see it carry at least this share of the trilinear
# weight: the lookup's Chebyshev floor (`probes._CHEBYSHEV_FLOOR`), the weight a fully occluded
# probe keeps; below it the value is the renormalised mix of probes that do not see the point.
VISIBLE_MIN: Final = 0.05
# Dilation passes: an invalid face up to this many texels from a valid one that no wall separates
# from it takes its neighbours' mean (probe-less pockets up to about this wide); then one pass
# across walls fills the texels inside geometry next to valid ones (a lookup at a convex corner
# can reach one through the diagonal of its footprint).
DILATE_PASSES: Final = 3
# Fewest texel rows per CPU band of the dilation passes (`CubeTexture.finish`).
ROW_BAND: Final = 8
# Free distances are stored in 1/255 texel steps (8 bits), two per 16-bit channel; 255: at least
# one texel free.
WALL_STEPS: Final = 255
# The texture unit's linear filter weights have 8 fractional bits: lookups are snapped to that
# grid (`fetch`).
FILTER_STEPS: Final = 256
# Walls channel 3: bits 0-7 the probe sight mask (`kernels.walls_kernel`); bit INSIDE_BIT the texel
# centre lies inside a closed solid; bit COMPACT_BIT it lies inside a compact solid (an object in a
# room: `kernels.compact_solids`); bit SOLID_SHIFT + d (d = 2 a + (0: +a, 1: -a)) the neighbour
# along direction d is inside a compact solid. A compact solid's texels hold the space around it
# (`dilate`): a footprint may reach them without a leak.
INSIDE_BIT: Final = 8
SIGHT_MASK: Final = (1 << INSIDE_BIT) - 1
SOLID_SHIFT: Final = 9
COMPACT_BIT: Final = 15


class Stage(enum.IntEnum):
  """The texels a dilation pass fills (`dilate`): outside solids, from the neighbours no wall
  separates from them; inside solids, from any neighbour; any texel still invalid, walls ignored
  (the last pass)."""

  OUTSIDE = 0
  INSIDE = 1
  ACROSS = 2


@wp.struct
class Cube:
  """The ambient-cube textures of a probe volume (a field of `probes.Volume`).

  Attributes:
    texture: float16 rgba, trilinear, clamped, unnormalised texel coordinates: the slabs.
    walls: uint16 rgba, nearest, clamped, unnormalised: per texel of a slab, the free distance
      [texels, 0-1] along +a / -a in the high / low byte of channel a; channel 3 the probe sight
      mask and the solid bits (`SIGHT_MASK`, `INSIDE_BIT`, `COMPACT_BIT`, `SOLID_SHIFT`).
    svopp: (nz, ny, nx) uint32 per dual cell: bit 31 `has_plane`, bits 30..24 signed plane offset,
      bits 23..12 6+6 octahedral plane normal, bits 11..0 12-bit open-edge graph (`0xFFF`: open
      dual cell, pure 3-fetch HW trilinear).
    ao_pos: uint8 rgba UNORM linear 3D texture holding `(+x, +y, +z, avg)` contact open shares.
    ao_neg: uint8 rgba UNORM linear 3D texture holding `(-x, -y, -z, 1)` contact open shares.
    has_ao_tex: 1 once `ao_pos`/`ao_neg` hold uploaded contact occlusion (0 uses raw `ao_vol`).
    origin: lower corner of the texel box (the probe box).
    inv_cell: texels per metre per axis.
    counts: (nx, ny, nz) texels of a slab.
    tiles: slabs per row of the texture's depth.
    bias: lookup offset along the normal (one texel) [m].
  """

  texture: wp.Texture3D
  walls: wp.Texture3D
  svopp: wp.array3d[wp.uint32]
  ao_pos: wp.Texture3D
  ao_neg: wp.Texture3D
  has_ao_tex: int
  origin: wp.vec3
  inv_cell: wp.vec3
  counts: wp.vec3i
  tiles: int
  bias: float


@wp.func(inline=True)
def slab_origin(
  # Model:
  cube: Cube,
  # In:
  slab: int,
) -> wp.vec2i:
  """(y, z) texel offsets of slab `slab` in the texture."""
  return wp.vec2i((slab // cube.tiles) * cube.counts[1], (slab % cube.tiles) * cube.counts[2])


@wp.func(inline=True)
def fetch(
  # Model:
  cube: Cube,
  # In:
  q: wp.vec3,
  slab: int,
) -> wp.vec4:
  """Trilinear value of slab `slab` at texel coordinates q (centres at +0.5, y / z clamped to the
  slab's texel centres). y and z are snapped to 1/FILTER_STEPS texel before the slab's offset is
  added: the hardware filter weights (FILTER_STEPS steps) then do not depend on where the slab
  lies in the texture (a group's lookups equal those of the same world rendered alone)."""
  at = slab_origin(cube, slab)
  y = float(at[0]) + snap(wp.clamp(q[1], 0.5, float(cube.counts[1]) - 0.5))
  z = float(at[1]) + snap(wp.clamp(q[2], 0.5, float(cube.counts[2]) - 0.5))
  return tex3d_f4(cube.texture, snap(q[0]), y, z)


@wp.func(inline=True)
def snap(
  # In:
  x: float,
) -> float:
  """`x` rounded down to a multiple of 1 / FILTER_STEPS (exact in float32 below 2^15 texels)."""
  return wp.floor(x * wp.static(float(FILTER_STEPS))) * wp.static(1.0 / float(FILTER_STEPS))


@wp.func
def free_distance(
  # In:
  raw: int,
  positive: bool,
) -> float:
  """Free distance [texels, 0-1] towards +axis (`positive`) or -axis of a 16-bit walls channel."""
  d = wp.where(positive, raw >> 8, raw & 255)
  return float(d) / float(wp.static(WALL_STEPS))


@wp.func
def wall_channel(
  # Model:
  cube: Cube,
  # In:
  i: int,
  j: int,
  k: int,
  c: int,
) -> int:
  """Raw 16-bit channel `c` of texel (i, j, k)'s walls (the walls texture, nearest)."""
  v = tex3d_f4(cube.walls, float(i) + 0.5, float(j) + 0.5, float(k) + 0.5)
  return int(wp.round(v[c] * 65535.0))


@wp.func
def sighted(
  # Model:
  cube: Cube,
  # In:
  cell: wp.vec3,
  a: int,
  at: float,
) -> bool:
  """Whether a probe is in sight of the centre of the texel `cell` moved to `at` along axis `a`."""
  other = wp.vec3(cell[0], cell[1], cell[2])
  other[a] = wp.clamp(at, 0.5, float(cube.counts[a]) - 0.5)
  walls = tex3d_f4(cube.walls, other[0], other[1], other[2])
  return (int(wp.round(walls[3] * 65535.0)) & wp.static(SIGHT_MASK)) != 0


@wp.func
def wall_aware(
  # Model:
  cube: Cube,
  # In:
  q: wp.vec3,
) -> wp.vec3:
  """Texel coordinates `q` clamped to the box, moved per axis onto a texel centre where a wall
  separates them from a texel of their trilinear footprint (one walls fetch, two on a crease).

  Along axis a the footprint holds the texel c containing q and its neighbour on q's side. With
  the free distance d from c's centre towards q (texels): d >= 1, nothing in between: q stays;
  |q - c| <= d, the wall lies beyond q: q moves onto c's centre; else the wall lies between c and
  q (c is behind it): q moves onto the neighbour's centre. A q on the wall itself (within the
  stored distances' rounding: a receiver at the edge of a perpendicular wall, a crease) stays on
  c's side, unless no probe is in sight of c's centre and one is of the neighbour's: c then lies
  inside the wall and holds a dilated value (possibly the other side's light), the neighbour the
  open side's.
  """
  out = wp.vec3(0.0)
  cell = wp.vec3(0.0)
  for a in range(3):
    n = float(cube.counts[a])
    out[a] = wp.clamp(q[a], 0.5, n - 0.5)
    cell[a] = wp.min(wp.floor(out[a]), n - 1.0) + 0.5
  walls = tex3d_f4(cube.walls, cell[0], cell[1], cell[2])
  bits = int(wp.round(walls[3] * 65535.0))
  # c inside a compact solid holds the nearest values of the space around it (`dilate`): nothing
  # to keep apart.
  inside = (bits >> wp.static(COMPACT_BIT)) & 1 != 0
  for a in range(3):
    s = out[a] - cell[a]
    d = free_distance(int(wp.round(walls[a] * 65535.0)), s >= 0.0)
    # The texel beyond the wall on q's side holds this space's values when it lies inside a compact
    # solid (`SOLID_SHIFT`): no snap (smooth filtering around objects, at curved and slanted
    # surfaces, and where the offset point entered one).
    ahead = (bits >> (wp.static(SOLID_SHIFT) + 2 * a + wp.where(s >= 0.0, 0, 1))) & 1 != 0
    if d < 1.0 and not inside and not ahead:
      # The stored distances are rounded down by at most one step: within two of q, q is on the
      # wall.
      beyond = wp.abs(s) - d
      across = cell[a] + wp.where(s >= 0.0, 1.0, -1.0)
      move = beyond >= wp.static(2.0 / float(WALL_STEPS))
      if not move and beyond > -wp.static(2.0 / float(WALL_STEPS)) and (bits & wp.static(SIGHT_MASK)) == 0:
        move = sighted(cube, cell, a, across)
      out[a] = wp.where(move, across, cell[a])
  return out


@wp.func
def _clamp_wall(
  # In:
  q_s: float,
  q_b: float,
  sign: float,
  wall_pos: float,
  tol: float,
  margin: float,
) -> float:
  """Clamps `q_b` back to the `q_s` side of `wall_pos` when `wall_pos` lies strictly ahead of `q_s`
  along `sign` and `q_b` approaches or crosses it."""
  if (wall_pos - q_s) * sign > tol and (q_b - wall_pos) * sign > -margin:
    stopped = wall_pos - sign * margin
    # Never push backwards past the surface point `q_s`.
    if (stopped - q_s) * sign < 0.0:
      return q_s
    return stopped
  return q_b


@wp.func
def _clamp_axis(
  # In:
  walls: wp.vec4,
  cell_a: float,
  a: int,
  q_s: float,
  q_b: float,
) -> float:
  """Stops the normal-bias step `q_s -> q_b` along axis `a` before it punches through a
  non-compact wall (e.g. a thin floor beneath a curved sphere) lying strictly ahead of `q_s`,
  using the pre-fetched walls texel `walls` at coordinate `cell_a` along axis `a`.

  Checks both wall directions from `cell_a` (`pos` and `not pos`):
  1. Looking forward (`pos`) from a non-compact cell, stops before any non-compact wall ahead.
  2. Looking backward (`not pos`) from a non-compact cell, catches a thin wall sitting between
     `q_s` and `cell_a` (even when the neighbouring texel on `q_s`'s side lies inside a compact
     object like a sphere resting on the floor) and returns the texel centre on `q_s`'s side."""
  diff = q_b - q_s
  if wp.abs(diff) <= 1.0e-6:
    return q_b
  pos = diff > 0.0
  sign = wp.where(pos, 1.0, -1.0)
  bits = int(wp.round(walls[3] * 65535.0))
  inside = (bits >> wp.static(COMPACT_BIT)) & 1 != 0
  if inside:
    return q_b
  raw = int(wp.round(walls[a] * 65535.0))
  tol = wp.static(2.0 / float(WALL_STEPS))
  margin = wp.static(3.0 / float(WALL_STEPS))
  # 1. Wall from `cell_a` in direction `sign` (`pos`).
  ahead_fwd = (bits >> (wp.static(SOLID_SHIFT) + 2 * a + wp.where(pos, 0, 1))) & 1 != 0
  d_fwd = free_distance(raw, pos)
  if d_fwd < 1.0 and not ahead_fwd:
    q_b = _clamp_wall(q_s, q_b, sign, cell_a + sign * d_fwd, tol, margin)
  # 2. Wall from `cell_a` in direction `-sign` (`not pos`): a wall strictly between `q_s` and
  #    `cell_a` separates the opposing room / void from `q_s`, even if the neighbour on `q_s`'s
  #    side is inside a compact solid resting on that wall (e.g. a sphere on a thin floor).
  d_back = free_distance(raw, not pos)
  if d_back < 1.0:
    wall_pos = cell_a - sign * d_back
    q_b = _clamp_wall(q_s, q_b, sign, wall_pos, tol, margin)
  return q_b


@wp.func(inline=True)
def _fetch_tex(
  tex: wp.Texture3D,
  counts: wp.vec3i,
  tiles: int,
  q: wp.vec3,
  slab: int,
) -> wp.vec4:
  """Trilinear sample of `slab` from 3D texture `tex` at unnormalised texel coordinates `q`."""
  y0 = (slab // tiles) * counts[1]
  z0 = (slab % tiles) * counts[2]
  y = float(y0) + snap(wp.clamp(q[1], 0.5, float(counts[1]) - 0.5))
  z = float(z0) + snap(wp.clamp(q[2], 0.5, float(counts[2]) - 0.5))
  return tex3d_f4(tex, snap(q[0]), y, z)


@wp.func(inline=True)
def _svopp_step(mask: int, e12: int) -> int:
  """One hop of bitwise BFS over the 12-bit dual-cell open-edge mask `e12`."""
  ex = (e12 & 1) | ((e12 & 2) << 1) | ((e12 & 4) << 2) | ((e12 & 8) << 3)
  mask = mask | ((mask & ex) << 1) | ((mask >> 1) & ex)
  ey = ((e12 >> 4) & 3) | (((e12 >> 6) & 3) << 4)
  mask = mask | ((mask & ey) << 2) | ((mask >> 2) & ey)
  ez = (e12 >> 8) & 15
  mask = mask | ((mask & ez) << 4) | ((mask >> 4) & ez)
  return mask & 0xFF


@wp.func(inline=True)
def _svopp_bfs(seed_bit: int, e12: int) -> int:
  """3-step loop-free bitwise BFS over `e12` (diameter of the 3D cube is 3)."""
  m = _svopp_step(seed_bit, e12)
  m = _svopp_step(m, e12)
  return _svopp_step(m, e12)


@wp.func(inline=True)
def _svopp_encode_oct(n: wp.vec3) -> int:
  """Encodes unit normal `n` into 12 bits (6+6 octahedral on [0..60]: exact cardinal & 45 deg)."""
  l1 = wp.abs(n[0]) + wp.abs(n[1]) + wp.abs(n[2])
  inv = 1.0 / wp.max(l1, 1.0e-8)
  u = n[0] * inv
  v = n[1] * inv
  if n[2] < 0.0:
    u_old = u
    u = (1.0 - wp.abs(v)) * wp.where(u_old >= 0.0, 1.0, -1.0)
    v = (1.0 - wp.abs(u_old)) * wp.where(v >= 0.0, 1.0, -1.0)
  ox = wp.clamp(int(wp.round((u * 0.5 + 0.5) * 60.0)), 0, 60)
  oy = wp.clamp(int(wp.round((v * 0.5 + 0.5) * 60.0)), 0, 60)
  return (ox << 6) | oy


@wp.func(inline=True)
def _svopp_decode_oct(q_oct: int) -> wp.vec3:
  """Decodes 12-bit octahedral plane normal."""
  ox = (q_oct >> 6) & 63
  oy = q_oct & 63
  u = float(ox) * wp.static(2.0 / 60.0) - 1.0
  v = float(oy) * wp.static(2.0 / 60.0) - 1.0
  z = 1.0 - wp.abs(u) - wp.abs(v)
  if z < 0.0:
    u_old = u
    u = (1.0 - wp.abs(v)) * wp.where(u_old >= 0.0, 1.0, -1.0)
    v = (1.0 - wp.abs(u_old)) * wp.where(v >= 0.0, 1.0, -1.0)
  return wp.normalize(wp.vec3(u, v, z))


@wp.func(inline=True)
def _svopp_encode_d(d: float) -> int:
  """Encodes signed plane offset `d` in [-0.87, +0.87] into 7 bits [0..126] (0.0 -> 63 exact)."""
  return wp.clamp(int(wp.round((d / 0.87) * 63.0 + 63.0)), 0, 126)


@wp.func(inline=True)
def _svopp_decode_d(q_d: int) -> float:
  """Decodes 7-bit signed plane offset in [-0.87, +0.87]."""
  return (float(q_d) - 63.0) * wp.static(0.87 / 63.0)


@wp.func(inline=True)
def _svopp_edge_open(d_pos: float, d_neg: float, cmp0: int, cmp1: int) -> bool:
  """Whether a dual-cell edge is open: clear both ways, or crosses only a compact solid's own
  surface (not an intervening thin wall/floor between the compact solid and opposing space)."""
  if d_pos >= 1.0 and d_neg >= 1.0:
    return True
  if cmp0 != 0 and cmp1 != 0:
    return True
  if (cmp0 != 0) != (cmp1 != 0):
    return (d_pos + d_neg) >= 0.94
  return False


@wp.func(inline=True)
def _svopp_edge_t(d_pos: float, d_neg: float) -> float:
  """Sub-voxel wall crossing position in [0, 1] along a blocked edge."""
  if d_pos < 1.0 and d_neg < 1.0:
    return 0.5 * (d_pos + (1.0 - d_neg))
  if d_pos < 1.0:
    return d_pos
  return 1.0 - d_neg


@wp.kernel
def build_svopp(  # noqa: C901, PLR0915 (unrolled 12-edge dual-cell plane fitter)
  # Data in:
  walls: wp.array4d[wp.uint16],
  # Out:
  svopp: wp.array3d[wp.uint32],
):
  """Builds the 4-byte SVOPP descriptor for dual cell `(i0, j0, k0)` from `walls` (0 RT rays)."""
  k0, j0, i0 = wp.tid()
  nz = walls.shape[0]
  ny = walls.shape[1]
  nx = walls.shape[2]
  i1 = wp.min(i0 + 1, nx - 1)
  j1 = wp.min(j0 + 1, ny - 1)
  k1 = wp.min(k0 + 1, nz - 1)

  # Compact bits at the 8 dual-cell corners.
  c0 = (int(walls[k0, j0, i0, 3]) >> wp.static(COMPACT_BIT)) & 1
  c1 = (int(walls[k0, j0, i1, 3]) >> wp.static(COMPACT_BIT)) & 1
  c2 = (int(walls[k0, j1, i0, 3]) >> wp.static(COMPACT_BIT)) & 1
  c3 = (int(walls[k0, j1, i1, 3]) >> wp.static(COMPACT_BIT)) & 1
  c4 = (int(walls[k1, j0, i0, 3]) >> wp.static(COMPACT_BIT)) & 1
  c5 = (int(walls[k1, j0, i1, 3]) >> wp.static(COMPACT_BIT)) & 1
  c6 = (int(walls[k1, j1, i0, 3]) >> wp.static(COMPACT_BIT)) & 1
  c7 = (int(walls[k1, j1, i1, 3]) >> wp.static(COMPACT_BIT)) & 1

  e12 = int(0)
  # 4 X-edges (bits 0..3)
  tx0 = float(0.5)
  tx1 = float(0.5)
  tx2 = float(0.5)
  tx3 = float(0.5)
  if i0 == i1:
    e12 = e12 | 0x00F
  else:
    dp = free_distance(int(walls[k0, j0, i0, 0]), True)
    dn = free_distance(int(walls[k0, j0, i1, 0]), False)
    if _svopp_edge_open(dp, dn, c0, c1):
      e12 = e12 | 1
    else:
      tx0 = _svopp_edge_t(dp, dn)
    dp = free_distance(int(walls[k0, j1, i0, 0]), True)
    dn = free_distance(int(walls[k0, j1, i1, 0]), False)
    if _svopp_edge_open(dp, dn, c2, c3):
      e12 = e12 | 2
    else:
      tx1 = _svopp_edge_t(dp, dn)
    dp = free_distance(int(walls[k1, j0, i0, 0]), True)
    dn = free_distance(int(walls[k1, j0, i1, 0]), False)
    if _svopp_edge_open(dp, dn, c4, c5):
      e12 = e12 | 4
    else:
      tx2 = _svopp_edge_t(dp, dn)
    dp = free_distance(int(walls[k1, j1, i0, 0]), True)
    dn = free_distance(int(walls[k1, j1, i1, 0]), False)
    if _svopp_edge_open(dp, dn, c6, c7):
      e12 = e12 | 8
    else:
      tx3 = _svopp_edge_t(dp, dn)

  # 4 Y-edges (bits 4..7)
  ty0 = float(0.5)
  ty1 = float(0.5)
  ty2 = float(0.5)
  ty3 = float(0.5)
  if j0 == j1:
    e12 = e12 | 0x0F0
  else:
    dp = free_distance(int(walls[k0, j0, i0, 1]), True)
    dn = free_distance(int(walls[k0, j1, i0, 1]), False)
    if _svopp_edge_open(dp, dn, c0, c2):
      e12 = e12 | 16
    else:
      ty0 = _svopp_edge_t(dp, dn)
    dp = free_distance(int(walls[k0, j0, i1, 1]), True)
    dn = free_distance(int(walls[k0, j1, i1, 1]), False)
    if _svopp_edge_open(dp, dn, c1, c3):
      e12 = e12 | 32
    else:
      ty1 = _svopp_edge_t(dp, dn)
    dp = free_distance(int(walls[k1, j0, i0, 1]), True)
    dn = free_distance(int(walls[k1, j1, i0, 1]), False)
    if _svopp_edge_open(dp, dn, c4, c6):
      e12 = e12 | 64
    else:
      ty2 = _svopp_edge_t(dp, dn)
    dp = free_distance(int(walls[k1, j0, i1, 1]), True)
    dn = free_distance(int(walls[k1, j1, i1, 1]), False)
    if _svopp_edge_open(dp, dn, c5, c7):
      e12 = e12 | 128
    else:
      ty3 = _svopp_edge_t(dp, dn)

  # 4 Z-edges (bits 8..11)
  tz0 = float(0.5)
  tz1 = float(0.5)
  tz2 = float(0.5)
  tz3 = float(0.5)
  if k0 == k1:
    e12 = e12 | 0xF00
  else:
    dp = free_distance(int(walls[k0, j0, i0, 2]), True)
    dn = free_distance(int(walls[k1, j0, i0, 2]), False)
    if _svopp_edge_open(dp, dn, c0, c4):
      e12 = e12 | 256
    else:
      tz0 = _svopp_edge_t(dp, dn)
    dp = free_distance(int(walls[k0, j0, i1, 2]), True)
    dn = free_distance(int(walls[k1, j0, i1, 2]), False)
    if _svopp_edge_open(dp, dn, c1, c5):
      e12 = e12 | 512
    else:
      tz1 = _svopp_edge_t(dp, dn)
    dp = free_distance(int(walls[k0, j1, i0, 2]), True)
    dn = free_distance(int(walls[k1, j1, i0, 2]), False)
    if _svopp_edge_open(dp, dn, c2, c6):
      e12 = e12 | 1024
    else:
      tz2 = _svopp_edge_t(dp, dn)
    dp = free_distance(int(walls[k0, j1, i1, 2]), True)
    dn = free_distance(int(walls[k1, j1, i1, 2]), False)
    if _svopp_edge_open(dp, dn, c3, c7):
      e12 = e12 | 2048
    else:
      tz3 = _svopp_edge_t(dp, dn)

  if e12 == 0xFFF:
    svopp[k0, j0, i0] = wp.uint32(0x00000FFF)
    return

  # Check if `e12` cleanly bipartitions the 8 corners into two connected components A and B.
  comp_a = _svopp_bfs(1, e12)
  comp_b = 0xFF ^ comp_a
  if comp_b == 0:
    svopp[k0, j0, i0] = wp.uint32(e12)
    return
  seed_b = comp_b & (-comp_b)
  if _svopp_bfs(seed_b, e12) != comp_b:
    svopp[k0, j0, i0] = wp.uint32(e12)
    return

  # Oriented rough normal pointing strictly from A to B.
  n0 = wp.vec3(0.0)
  for m in range(8):
    cm = wp.vec3(float(m & 1), float((m >> 1) & 1), float((m >> 2) & 1))
    if ((comp_b >> m) & 1) != 0:
      n0 += cm
    else:
      n0 -= cm
  if wp.length_sq(n0) < 1.0e-6:
    svopp[k0, j0, i0] = wp.uint32(e12)
    return
  n0 = wp.normalize(n0)

  # Collect crossing points on blocked edges connecting A and B (centroid + 3x3 covariance).
  p_sum = wp.vec3(0.0)
  p_cnt = float(0.0)
  for e in range(12):
    if ((e12 >> e) & 1) != 0:
      continue
    p = wp.vec3(0.0)
    if e < 4:
      p = wp.vec3(
        wp.where(e == 0, tx0, wp.where(e == 1, tx1, wp.where(e == 2, tx2, tx3))),
        float(e & 1),
        float((e >> 1) & 1),
      )
    elif e < 8:
      ee = e - 4
      p = wp.vec3(
        float(ee & 1),
        wp.where(ee == 0, ty0, wp.where(ee == 1, ty1, wp.where(ee == 2, ty2, ty3))),
        float((ee >> 1) & 1),
      )
    else:
      ee = e - 8
      p = wp.vec3(
        float(ee & 1),
        float((ee >> 1) & 1),
        wp.where(ee == 0, tz0, wp.where(ee == 1, tz1, wp.where(ee == 2, tz2, tz3))),
      )
    p_sum += p
    p_cnt += 1.0
  if p_cnt < 2.5:
    svopp[k0, j0, i0] = wp.uint32(e12)
    return
  p_bar = p_sum / p_cnt

  c00 = float(0.0)
  c01 = float(0.0)
  c02 = float(0.0)
  c11 = float(0.0)
  c12 = float(0.0)
  c22 = float(0.0)
  for e in range(12):
    if ((e12 >> e) & 1) != 0:
      continue
    p = wp.vec3(0.0)
    if e < 4:
      p = wp.vec3(
        wp.where(e == 0, tx0, wp.where(e == 1, tx1, wp.where(e == 2, tx2, tx3))),
        float(e & 1),
        float((e >> 1) & 1),
      )
    elif e < 8:
      ee = e - 4
      p = wp.vec3(
        float(ee & 1),
        wp.where(ee == 0, ty0, wp.where(ee == 1, ty1, wp.where(ee == 2, ty2, ty3))),
        float((ee >> 1) & 1),
      )
    else:
      ee = e - 8
      p = wp.vec3(
        float(ee & 1),
        float((ee >> 1) & 1),
        wp.where(ee == 0, tz0, wp.where(ee == 1, tz1, wp.where(ee == 2, tz2, tz3))),
      )
    q = p - p_bar
    c00 += q[0] * q[0]
    c01 += q[0] * q[1]
    c02 += q[0] * q[2]
    c11 += q[1] * q[1]
    c12 += q[1] * q[2]
    c22 += q[2] * q[2]

  # Smallest eigenvector of C = largest eigenvector of (tr * I - C), seeded at `n0`.
  tr = c00 + c11 + c22
  np_vec = n0
  if tr > 1.0e-6:
    m00 = tr - c00
    m11 = tr - c11
    m22 = tr - c22
    v = n0
    for _it in range(8):
      w = wp.vec3(
        m00 * v[0] - c01 * v[1] - c02 * v[2],
        -c01 * v[0] + m11 * v[1] - c12 * v[2],
        -c02 * v[0] - c12 * v[1] + m22 * v[2],
      )
      wl = wp.length(w)
      if wl > 1.0e-8:
        v = w / wl
    np_vec = v
  if wp.dot(np_vec, n0) < 0.0:
    np_vec = -np_vec
  dp_val = wp.dot(np_vec, p_bar - wp.vec3(0.5, 0.5, 0.5))

  q_oct = _svopp_encode_oct(np_vec)
  q_d = _svopp_encode_d(dp_val)
  n_q = _svopp_decode_oct(q_oct)
  d_q = _svopp_decode_d(q_d)

  # Validate planarity residual AND exact topological separation of A vs B.
  ok = int(1)
  for e in range(12):
    if ((e12 >> e) & 1) != 0:
      continue
    p = wp.vec3(0.0)
    if e < 4:
      p = wp.vec3(
        wp.where(e == 0, tx0, wp.where(e == 1, tx1, wp.where(e == 2, tx2, tx3))),
        float(e & 1),
        float((e >> 1) & 1),
      )
    elif e < 8:
      ee = e - 4
      p = wp.vec3(
        float(ee & 1),
        wp.where(ee == 0, ty0, wp.where(ee == 1, ty1, wp.where(ee == 2, ty2, ty3))),
        float((ee >> 1) & 1),
      )
    else:
      ee = e - 8
      p = wp.vec3(
        float(ee & 1),
        float((ee >> 1) & 1),
        wp.where(ee == 0, tz0, wp.where(ee == 1, tz1, wp.where(ee == 2, tz2, tz3))),
      )
    if wp.abs(wp.dot(n_q, p - wp.vec3(0.5, 0.5, 0.5)) - d_q) > 0.16:
      ok = int(0)
  if ok != 0:
    for m in range(8):
      cm = wp.vec3(float(m & 1) - 0.5, float((m >> 1) & 1) - 0.5, float((m >> 2) & 1) - 0.5)
      s = wp.dot(n_q, cm) - d_q
      in_b = ((comp_b >> m) & 1) != 0
      if (in_b and s <= 0.002) or (not in_b and s >= -0.002):
        ok = int(0)
  if ok != 0:
    svopp[k0, j0, i0] = (
      (wp.uint32(1) << wp.uint32(31))
      | (wp.uint32(q_d) << wp.uint32(24))
      | (wp.uint32(q_oct) << wp.uint32(12))
      | wp.uint32(e12)
    )
  else:
    svopp[k0, j0, i0] = wp.uint32(e12)


@wp.kernel
def pack_ao_textures(
  # Data in:
  ao: wp.array4d[wp.uint8],
  # Out:
  ao_pos: wp.array4d[wp.uint8],
  ao_neg: wp.array4d[wp.uint8],
):
  """Packs 6-face uint8 `ao` into two RGBA8 3D arrays (`+x,+y,+z,avg` and `-x,-y,-z,255`)."""
  k, j, i = wp.tid()
  px = int(ao[k, j, i, 0])
  nx = int(ao[k, j, i, 1])
  py = int(ao[k, j, i, 2])
  ny = int(ao[k, j, i, 3])
  pz = int(ao[k, j, i, 4])
  nz = int(ao[k, j, i, 5])
  avg = (px + nx + py + ny + pz + nz + 3) // 6
  ao_pos[k, j, i, 0] = wp.uint8(px)
  ao_pos[k, j, i, 1] = wp.uint8(py)
  ao_pos[k, j, i, 2] = wp.uint8(pz)
  ao_pos[k, j, i, 3] = wp.uint8(avg)
  ao_neg[k, j, i, 0] = wp.uint8(nx)
  ao_neg[k, j, i, 1] = wp.uint8(ny)
  ao_neg[k, j, i, 2] = wp.uint8(nz)
  ao_neg[k, j, i, 3] = wp.uint8(255)


@wp.func(inline=True)
def _dual_cell(cube: Cube, q: wp.vec3) -> tuple[wp.vec3i, wp.vec3]:
  """(dual cell base `(i0, j0, k0)`, local fractions `(tx, ty, tz)` in `[0, 1]`) for `q`."""
  nx = cube.counts[0]
  ny = cube.counts[1]
  nz = cube.counts[2]
  ux = wp.clamp(q[0] - 0.5, 0.0, float(wp.max(nx - 1, 0)))
  uy = wp.clamp(q[1] - 0.5, 0.0, float(wp.max(ny - 1, 0)))
  uz = wp.clamp(q[2] - 0.5, 0.0, float(wp.max(nz - 1, 0)))
  i0 = wp.clamp(int(wp.floor(ux)), 0, wp.max(nx - 2, 0))
  j0 = wp.clamp(int(wp.floor(uy)), 0, wp.max(ny - 2, 0))
  k0 = wp.clamp(int(wp.floor(uz)), 0, wp.max(nz - 2, 0))
  tx = wp.clamp(ux - float(i0), 0.0, 1.0) if nx > 1 else 0.0
  ty = wp.clamp(uy - float(j0), 0.0, 1.0) if ny > 1 else 0.0
  tz = wp.clamp(uz - float(k0), 0.0, 1.0) if nz > 1 else 0.0
  return wp.vec3i(i0, j0, k0), wp.vec3(tx, ty, tz)


@wp.func(inline=True)
def _svopp_clamp_desc(
  desc: wp.uint32,
  c0: wp.vec3i,
  q_surf: wp.vec3,
  step: wp.vec3,
  t_max: float,
  min_s0: float,
  min_t: float,
) -> float:
  """Clamps `t_max` before crossing a non-compact SVOPP plane `desc` strictly ahead of `q_surf`."""
  if t_max <= 0.0 or (desc >> wp.uint32(31)) == wp.uint32(0):
    return t_max
  n_q = _svopp_decode_oct(int((desc >> wp.uint32(12)) & wp.uint32(0xFFF)))
  d_q = _svopp_decode_d(int((desc >> wp.uint32(24)) & wp.uint32(0x7F)))
  center = wp.vec3(float(c0[0]) + 1.0, float(c0[1]) + 1.0, float(c0[2]) + 1.0)
  s0 = wp.dot(n_q, q_surf - center) - d_q
  s1 = wp.dot(n_q, (q_surf + step * t_max) - center) - d_q
  # Only clamp planes separated from `q_surf` by at least `min_s0`: prevents self-clamping a
  # curved wall/curtain against its own cell-averaged plane while catching thin floors beneath
  # compact solids (`near_compact` passes `min_s0 = 0.12`, non-compact passes `0.18`).
  if wp.abs(s0) > min_s0 and s0 * s1 < 0.0:
    t_hit = t_max * (s0 / (s0 - s1))
    if t_hit > min_t:
      return wp.max(t_hit - 0.05, 0.0)
  return t_max


@wp.func(inline=True)
def _svopp_clamp_axis_cut(
  cube: Cube,
  desc: wp.uint32,
  c0: wp.vec3i,
  p_cell: wp.vec3,
  q_surf: wp.vec3,
  outward: wp.vec3,
  t_max: float,
) -> float:
  """Clamps `t_max` against a non-planar `desc` whose 4 edges along axis `a` are all blocked
  (e.g. a compact solid resting on a thin floor), reading the exact floor/wall position from the
  opposite side of the blocked axis so the compact solid's own surface never masks it."""
  if (desc >> wp.uint32(31)) != wp.uint32(0) or (desc & wp.uint32(0xFFF)) == wp.uint32(0xFFF):
    return t_max
  e12 = int(desc & wp.uint32(0xFFF))
  for a in range(3):
    if ((e12 >> (4 * a)) & 0xF) == 0 and wp.abs(outward[a]) > 0.1:
      pos = outward[a] > 0.0
      sign = wp.where(pos, 1.0, -1.0)
      opp = wp.vec3(p_cell[0], p_cell[1], p_cell[2])
      opp_a = float(c0[a] + (1 if pos else 0)) + 0.5
      opp[a] = opp_a
      w_opp = tex3d_f4(cube.walls, opp[0], opp[1], opp[2])
      raw = int(wp.round(w_opp[a] * 65535.0))
      d_opp = free_distance(raw, not pos)
      if d_opp < 1.0:
        wpos = opp_a - sign * d_opp
        ahead = (wpos - q_surf[a]) * sign
        if ahead > 0.05:
          t_hit = ahead / wp.abs(outward[a])
          if t_hit < t_max:
            t_max = wp.max(t_hit - 0.05, 0.0)
  return t_max


@wp.func
def svopp_bias_point(
  cube: Cube,
  point: wp.vec3,
  outward: wp.vec3,
) -> tuple[wp.vec3, wp.vec3]:
  """`(q_biased, q_surf)` in unnormalised texel coordinates, stepped 1 texel per axis along
  `outward` and safely clamped against crossing non-compact SVOPP planes strictly ahead."""
  q_surf = wp.cw_mul(point - cube.origin, cube.inv_cell)
  q_raw = q_surf + outward
  q_end = wp.vec3(
    wp.clamp(q_raw[0], 0.5, float(cube.counts[0]) - 0.5),
    wp.clamp(q_raw[1], 0.5, float(cube.counts[1]) - 0.5),
    wp.clamp(q_raw[2], 0.5, float(cube.counts[2]) - 0.5),
  )
  if cube.svopp.shape[0] <= 0:
    return q_end, q_surf
  c_start, _ts = _dual_cell(cube, q_surf)
  c_end, _te = _dual_cell(cube, q_end)
  d_start = cube.svopp[c_start[2], c_start[1], c_start[0]]
  same_cell = c_start[0] == c_end[0] and c_start[1] == c_end[1] and c_start[2] == c_end[2]
  d_end = d_start if same_cell else cube.svopp[c_end[2], c_end[1], c_end[0]]
  # Ultra-fast open-space path (~84% of pixels): both start and end dual cells are open!
  if (d_start & wp.uint32(0xFFF)) == wp.uint32(0xFFF) and (d_end & wp.uint32(0xFFF)) == wp.uint32(0xFFF):
    return q_end, q_surf
  in_wall = False
  near_compact = False
  p_cell = wp.vec3(0.5)
  p_walls = wp.vec4(1.0)
  if (d_start & wp.uint32(0xFFF)) != wp.uint32(0xFFF):
    p_cell = wp.vec3(
      wp.min(wp.floor(wp.clamp(q_surf[0], 0.5, float(cube.counts[0]) - 0.5)), float(cube.counts[0]) - 1.0) + 0.5,
      wp.min(wp.floor(wp.clamp(q_surf[1], 0.5, float(cube.counts[1]) - 0.5)), float(cube.counts[1]) - 1.0) + 0.5,
      wp.min(wp.floor(wp.clamp(q_surf[2], 0.5, float(cube.counts[2]) - 0.5)), float(cube.counts[2]) - 1.0) + 0.5,
    )
    p_walls = tex3d_f4(cube.walls, p_cell[0], p_cell[1], p_cell[2])
    p_bits = int(wp.round(p_walls[3] * 65535.0))
    in_wall = ((p_bits >> wp.static(INSIDE_BIT)) & 1 != 0) and ((p_bits >> wp.static(COMPACT_BIT)) & 1 == 0)
    near_compact = ((p_bits >> wp.static(COMPACT_BIT)) & 1 != 0) or (((p_bits >> wp.static(SOLID_SHIFT)) & 0x3F) != 0)
  if in_wall:
    return q_end, q_surf
  t_max = float(1.0)
  if near_compact:
    t_max = _svopp_clamp_desc(d_start, c_start, q_surf, outward, t_max, 0.12, 0.12)
    t_max = _svopp_clamp_axis_cut(cube, d_start, c_start, p_cell, q_surf, outward, t_max)
    if not same_cell:
      t_max = _svopp_clamp_desc(d_end, c_end, q_surf, outward, t_max, 0.12, 0.12)
      t_max = _svopp_clamp_axis_cut(cube, d_end, c_end, p_cell, q_surf, outward, t_max)
  elif not same_cell:
    # On non-compact surfaces, never self-clamp against the surface's own cell `d_start`
    # (prevents concave wavy curtains from trapping behind their cell-averaged plane).
    t_max = _svopp_clamp_desc(d_end, c_end, q_surf, outward, t_max, 0.18, 0.20)
  q = q_surf + outward * t_max
  return wp.vec3(
    wp.clamp(q[0], 0.5, float(cube.counts[0]) - 0.5),
    wp.clamp(q[1], 0.5, float(cube.counts[1]) - 0.5),
    wp.clamp(q[2], 0.5, float(cube.counts[2]) - 0.5),
  ), q_surf


@wp.func(inline=True)
def _svopp_axis_flip(
  cube: Cube,
  anchor_cell: wp.vec3,
  axis: int,
  b: int,
  t_a: float,
  out_a: float,
  raw_a: int,
  bits: int,
  unsighted: bool,
  c0_a: int,
) -> bool:
  """Whether non-planar SVOPP anchor corner `b` flips across `axis`, keeping 90-deg creases on
  the sighted room side instead of stepping into unsighted solid wall-interior texels."""
  tol = wp.static(1.0 / float(WALL_STEPS))
  crease_tol = float(0.05)
  pos = b == 0
  dist = t_a if pos else (1.0 - t_a)
  d = free_distance(raw_a, pos)
  ahead = ((bits >> (wp.static(SOLID_SHIFT) + 2 * axis + (0 if pos else 1))) & 1) != 0
  flip = 1.0 if pos else -1.0
  if d >= 1.0 or ahead or flip * out_a < -0.05:
    return False
  across = float(c0_a + (1 - b)) + 0.5
  if dist > d + tol:
    if unsighted or dist > d + crease_tol:
      return True
    return sighted(cube, anchor_cell, axis, across)
  if unsighted and dist > d - crease_tol:
    return sighted(cube, anchor_cell, axis, across)
  return False


@wp.func
def _svopp_corner_mask(  # noqa: C901 (planar + wall-aware 90-deg crease corner mask)
  cube: Cube,
  c0: wp.vec3i,
  t: wp.vec3,
  q_surf: wp.vec3,
  outward: wp.vec3,
  desc: wp.uint32,
  clamped: bool,
) -> int:
  """Active 8-bit corner mask `M` in `[1..255]` for dual cell `c0` (`0xFF`: open cell)."""
  e12 = int(desc & wp.uint32(0xFFF))
  if e12 == 0xFFF:
    return 0xFF
  if (desc >> wp.uint32(31)) != wp.uint32(0):
    n_q = _svopp_decode_oct(int((desc >> wp.uint32(12)) & wp.uint32(0xFFF)))
    d_q = _svopp_decode_d(int((desc >> wp.uint32(24)) & wp.uint32(0x7F)))
    s_q = wp.dot(n_q, t - wp.vec3(0.5, 0.5, 0.5)) - d_q
    n_dot_out = wp.dot(n_q, outward)
    # Near a perpendicular 90-deg corner crease (`|dot(n_q, outward)| < 0.2`), 7-bit `d_q`
    # quantization (±0.007 texels) or grazing corner intersection precision can place `t` across
    # the quantized plane into a solid wall-interior corner (`inside=1, sight=0`, holding bright
    # dilated exterior sky). Hand points within `0.05` texels of a perpendicular wall plane to
    # the higher-precision 8-bit `walls` + crease-sight anchor below.
    if not (wp.abs(n_dot_out) < 0.2 and wp.abs(s_q) < 0.05):
      if wp.abs(s_q) < 0.015:
        # If `q_surf` is strictly on one side of this plane, it is an opposing wall ahead of
        # `q_surf`: stay on `q_surf`'s side; use `dot(n_q, outward)` for the surface's own wall.
        center = wp.vec3(float(c0[0]) + 1.0, float(c0[1]) + 1.0, float(c0[2]) + 1.0)
        s_surf = wp.dot(n_q, q_surf - center) - d_q
        s_q = s_surf if wp.abs(s_surf) > 0.05 else n_dot_out
      mask = int(0)
      for m in range(8):
        cm = wp.vec3(float(m & 1) - 0.5, float((m >> 1) & 1) - 0.5, float((m >> 2) & 1) - 0.5)
        if s_q * (wp.dot(n_q, cm) - d_q) > 0.0:
          mask = mask | (1 << m)
      if mask != 0:
        return mask
  # Non-planar crease / L-corner / tight wavy fold:
  # 1. Sub-voxel axis-wise wall-aware anchor from nearest corner `b_near` (1 walls fetch):
  #    prevents the `u = 0.5` midpoint wall-jump leak at L-corners (`T1`) and keeps 90-deg corner
  #    creases on the sighted room side instead of stepping into unsighted solid wall texels.
  bx = 1 if t[0] >= 0.5 else 0
  by = 1 if t[1] >= 0.5 else 0
  bz = 1 if t[2] >= 0.5 else 0
  anchor_cell = wp.vec3(float(c0[0] + bx) + 0.5, float(c0[1] + by) + 0.5, float(c0[2] + bz) + 0.5)
  w = tex3d_f4(cube.walls, anchor_cell[0], anchor_cell[1], anchor_cell[2])
  bits = int(wp.round(w[3] * 65535.0))
  unsighted = (bits & wp.static(SIGHT_MASK)) == 0
  if not clamped and ((bits >> wp.static(COMPACT_BIT)) & 1) == 0 and ((bits >> wp.static(SOLID_SHIFT)) & 0x3F) == 0:
    if _svopp_axis_flip(cube, anchor_cell, 0, bx, t[0], outward[0], int(wp.round(w[0] * 65535.0)), bits, unsighted, c0[0]):
      bx = 1 - bx
    if _svopp_axis_flip(cube, anchor_cell, 1, by, t[1], outward[1], int(wp.round(w[1] * 65535.0)), bits, unsighted, c0[1]):
      by = 1 - by
    if _svopp_axis_flip(cube, anchor_cell, 2, bz, t[2], outward[2], int(wp.round(w[2] * 65535.0)), bits, unsighted, c0[2]):
      bz = 1 - bz
  anchor = bx | (by << 1) | (bz << 2)
  # 2. Front-facing normal guard: if `anchor` is strictly behind the surface plane AND not
  #    clamped against an ahead wall AND not a compact-solid texel (whose dilated value is already
  #    valid room space; flipping it along `outward` can jump through a thin floor beneath a
  #    resting solid), pick the closest front-facing corner to `t`.
  u_surf = q_surf - wp.vec3(float(c0[0]) + 0.5, float(c0[1]) + 0.5, float(c0[2]) + 0.5)
  c_anc = wp.vec3(float(bx), float(by), float(bz))
  if (
    not clamped
    and ((bits >> wp.static(COMPACT_BIT)) & 1) == 0
    and ((bits >> wp.static(SOLID_SHIFT)) & 0x3F) == 0
    and wp.dot(c_anc - u_surf, outward) < -0.05
  ):
    best_m = anchor
    best_d2 = float(1.0e9)
    for m in range(8):
      cm = wp.vec3(float(m & 1), float((m >> 1) & 1), float((m >> 2) & 1))
      if wp.dot(cm - u_surf, outward) >= -0.05:
        dv = cm - t
        d2 = wp.dot(dv, dv)
        if d2 < best_d2:
          best_d2 = d2
          best_m = m
    anchor = best_m
  return _svopp_bfs(1 << anchor, e12)


@wp.func
def _sample_svopp_slab(
  tex: wp.Texture3D,
  counts: wp.vec3i,
  tiles: int,
  c0: wp.vec3i,
  t: wp.vec3,
  mask: int,
  slab: int,
) -> wp.vec4:
  """Smooth zero-leak reconstruction of `slab` over active corners `mask` of dual cell `c0`.
  Uses 1 HW fetch when `mask` is separable (open / axis walls / 90 deg edges), 2-3 Z-filtered HW
  fetches on vertical diagonal walls (45 deg / 18 deg), and masked corner blend otherwise."""
  if mask == 0xFF:
    q = wp.vec3(float(c0[0]) + 0.5 + t[0], float(c0[1]) + 0.5 + t[1], float(c0[2]) + 0.5 + t[2])
    return _fetch_tex(tex, counts, tiles, q, slab)
  # Separability test: M == (bx & by & bz).
  bx = (1 if (mask & 0x55) != 0 else 0) | (2 if (mask & 0xAA) != 0 else 0)
  by = (1 if (mask & 0x33) != 0 else 0) | (2 if (mask & 0xCC) != 0 else 0)
  bz = (1 if (mask & 0x0F) != 0 else 0) | (2 if (mask & 0xF0) != 0 else 0)
  mx = (0x55 if (bx & 1) != 0 else 0) | (0xAA if (bx & 2) != 0 else 0)
  my = (0x33 if (by & 1) != 0 else 0) | (0xCC if (by & 2) != 0 else 0)
  mz = (0x0F if (bz & 1) != 0 else 0) | (0xF0 if (bz & 2) != 0 else 0)
  if mask == (mx & my & mz):
    tx = 0.0 if bx == 1 else (1.0 if bx == 2 else t[0])
    ty = 0.0 if by == 1 else (1.0 if by == 2 else t[1])
    tz = 0.0 if bz == 1 else (1.0 if bz == 2 else t[2])
    q = wp.vec3(float(c0[0]) + 0.5 + tx, float(c0[1]) + 0.5 + ty, float(c0[2]) + 0.5 + tz)
    return _fetch_tex(tex, counts, tiles, q, slab)
  # 1-axis Z-symmetry factorization (vertical 45 deg & 18 deg walls): HW-filter along Z.
  if (mask & 0x0F) == (mask >> 4):
    zf = float(c0[2]) + 0.5 + t[2]
    acc = wp.vec4(0.0)
    wsum = float(0.0)
    for xy in range(4):
      if ((mask >> xy) & 1) != 0:
        wx = t[0] if (xy & 1) != 0 else (1.0 - t[0])
        wy = t[1] if (xy & 2) != 0 else (1.0 - t[1])
        w = wx * wy + 1.0e-5
        q = wp.vec3(float(c0[0] + (xy & 1)) + 0.5, float(c0[1] + ((xy >> 1) & 1)) + 0.5, zf)
        acc += _fetch_tex(tex, counts, tiles, q, slab) * w
        wsum += w
    return acc / wp.max(wsum, 1.0e-6)
  # General 3D diagonal corner blend (all 8 corners share one L1 texture cache line).
  acc = wp.vec4(0.0)
  wsum = float(0.0)
  for m in range(8):
    if ((mask >> m) & 1) != 0:
      wx = t[0] if (m & 1) != 0 else (1.0 - t[0])
      wy = t[1] if (m & 2) != 0 else (1.0 - t[1])
      wz = t[2] if (m & 4) != 0 else (1.0 - t[2])
      w = wx * wy * wz + 1.0e-5
      q = wp.vec3(
        float(c0[0] + (m & 1)) + 0.5,
        float(c0[1] + ((m >> 1) & 1)) + 0.5,
        float(c0[2] + ((m >> 2) & 1)) + 0.5,
      )
      acc += _fetch_tex(tex, counts, tiles, q, slab) * w
      wsum += w
  return acc / wp.max(wsum, 1.0e-6)


@wp.func
def lookup_point(
  # Model:
  cube: Cube,
  # In:
  point: wp.vec3,
  outward: wp.vec3,
) -> wp.vec3:
  """Wall-clamped texel coordinates of `point` offset along unit geometric normal `outward`."""
  q, _q_surf = svopp_bias_point(cube, point, outward)
  return q


@wp.func
def ambient_from_texture(
  tex: wp.Texture3D,
  tiles: int,
  cube: Cube,
  first: int,
  c0: wp.vec3i,
  t: wp.vec3,
  mask: int,
  normal: wp.vec3,
) -> wp.vec4:
  """Evaluates an ambient-cube slab group starting at `first` from `tex` using precomputed SVOPP
  dual cell `(c0, t, mask)` (shared mask classification & corner weights across all 3 axes)."""
  fx = first + wp.where(normal[0] >= 0.0, 0, 1)
  fy = first + wp.where(normal[1] >= 0.0, 2, 3)
  fz = first + wp.where(normal[2] >= 0.0, 4, 5)
  nx2 = normal[0] * normal[0]
  ny2 = normal[1] * normal[1]
  nz2 = normal[2] * normal[2]
  counts = cube.counts
  tx = t[0]
  ty = t[1]
  tz = t[2]
  separable = mask == 0xFF
  if not separable:
    # Separability test: M == (bx & by & bz).
    bx = (1 if (mask & 0x55) != 0 else 0) | (2 if (mask & 0xAA) != 0 else 0)
    by = (1 if (mask & 0x33) != 0 else 0) | (2 if (mask & 0xCC) != 0 else 0)
    bz = (1 if (mask & 0x0F) != 0 else 0) | (2 if (mask & 0xF0) != 0 else 0)
    mx = (0x55 if (bx & 1) != 0 else 0) | (0xAA if (bx & 2) != 0 else 0)
    my = (0x33 if (by & 1) != 0 else 0) | (0xCC if (by & 2) != 0 else 0)
    mz = (0x0F if (bz & 1) != 0 else 0) | (0xF0 if (bz & 2) != 0 else 0)
    if mask == (mx & my & mz):
      tx = 0.0 if bx == 1 else (1.0 if bx == 2 else t[0])
      ty = 0.0 if by == 1 else (1.0 if by == 2 else t[1])
      tz = 0.0 if bz == 1 else (1.0 if bz == 2 else t[2])
      separable = True
  if separable:
    q = wp.vec3(float(c0[0]) + 0.5 + tx, float(c0[1]) + 0.5 + ty, float(c0[2]) + 0.5 + tz)
    return (
      _fetch_tex(tex, counts, tiles, q, fx) * nx2
      + _fetch_tex(tex, counts, tiles, q, fy) * ny2
      + _fetch_tex(tex, counts, tiles, q, fz) * nz2
    )
  # 1-axis Z-symmetry factorization (vertical 45 deg & 18 deg walls): HW-filter along Z.
  # Runtime loop bound prevents `MAX_UNROLL=6` from unrolling 4x3 = 12 tex3d instructions.
  if (mask & 0x0F) == (mask >> 4):
    zf = float(c0[2]) + 0.5 + t[2]
    acc = wp.vec4(0.0)
    wsum = float(0.0)
    n_xy = wp.where(mask != 0xFF, 4, 0)
    for xy in range(n_xy):
      if ((mask >> xy) & 1) != 0:
        wx = t[0] if (xy & 1) != 0 else (1.0 - t[0])
        wy = t[1] if (xy & 2) != 0 else (1.0 - t[1])
        w = wx * wy + 1.0e-5
        q = wp.vec3(float(c0[0] + (xy & 1)) + 0.5, float(c0[1] + ((xy >> 1) & 1)) + 0.5, zf)
        val = (
          _fetch_tex(tex, counts, tiles, q, fx) * nx2
          + _fetch_tex(tex, counts, tiles, q, fy) * ny2
          + _fetch_tex(tex, counts, tiles, q, fz) * nz2
        )
        acc += val * w
        wsum += w
    return acc / wp.max(wsum, 1.0e-6)
  # General 3D diagonal corner blend (all 8 corners share one L1 texture cache line).
  acc = wp.vec4(0.0)
  wsum = float(0.0)
  for m in range(8):
    if ((mask >> m) & 1) != 0:
      wx = t[0] if (m & 1) != 0 else (1.0 - t[0])
      wy = t[1] if (m & 2) != 0 else (1.0 - t[1])
      wz = t[2] if (m & 4) != 0 else (1.0 - t[2])
      w = wx * wy * wz + 1.0e-5
      q = wp.vec3(
        float(c0[0] + (m & 1)) + 0.5,
        float(c0[1] + ((m >> 1) & 1)) + 0.5,
        float(c0[2] + ((m >> 2) & 1)) + 0.5,
      )
      val = (
        _fetch_tex(tex, counts, tiles, q, fx) * nx2
        + _fetch_tex(tex, counts, tiles, q, fy) * ny2
        + _fetch_tex(tex, counts, tiles, q, fz) * nz2
      )
      acc += val * w
      wsum += w
  return acc / wp.max(wsum, 1.0e-6)


@wp.func(inline=True)
def svopp_prepare(
  cube: Cube,
  point: wp.vec3,
  outward: wp.vec3,
) -> tuple[wp.vec3i, wp.vec3, int]:
  """Single-pass SVOPP lookup preparation returning `(c0, t, mask)`: 1-2 uint32 loads on open
  pixels (~84% of screen) with zero redundant `svopp` or `walls` fetches."""
  q_surf = wp.cw_mul(point - cube.origin, cube.inv_cell)
  q_raw = q_surf + outward
  q_end = wp.vec3(
    wp.clamp(q_raw[0], 0.5, float(cube.counts[0]) - 0.5),
    wp.clamp(q_raw[1], 0.5, float(cube.counts[1]) - 0.5),
    wp.clamp(q_raw[2], 0.5, float(cube.counts[2]) - 0.5),
  )
  c_end, t_end = _dual_cell(cube, q_end)
  if cube.svopp.shape[0] <= 0:
    return c_end, t_end, 0xFF
  c_start, _ts = _dual_cell(cube, q_surf)
  d_start = cube.svopp[c_start[2], c_start[1], c_start[0]]
  same_cell = c_start[0] == c_end[0] and c_start[1] == c_end[1] and c_start[2] == c_end[2]
  d_end = d_start if same_cell else cube.svopp[c_end[2], c_end[1], c_end[0]]
  if (d_start & wp.uint32(0xFFF)) == wp.uint32(0xFFF) and (d_end & wp.uint32(0xFFF)) == wp.uint32(0xFFF):
    return c_end, t_end, 0xFF
  in_wall = False
  near_compact = False
  p_cell = wp.vec3(0.5)
  p_walls = wp.vec4(1.0)
  if (d_start & wp.uint32(0xFFF)) != wp.uint32(0xFFF):
    p_cell = wp.vec3(
      wp.min(wp.floor(wp.clamp(q_surf[0], 0.5, float(cube.counts[0]) - 0.5)), float(cube.counts[0]) - 1.0) + 0.5,
      wp.min(wp.floor(wp.clamp(q_surf[1], 0.5, float(cube.counts[1]) - 0.5)), float(cube.counts[1]) - 1.0) + 0.5,
      wp.min(wp.floor(wp.clamp(q_surf[2], 0.5, float(cube.counts[2]) - 0.5)), float(cube.counts[2]) - 1.0) + 0.5,
    )
    p_walls = tex3d_f4(cube.walls, p_cell[0], p_cell[1], p_cell[2])
    p_bits = int(wp.round(p_walls[3] * 65535.0))
    in_wall = ((p_bits >> wp.static(INSIDE_BIT)) & 1 != 0) and ((p_bits >> wp.static(COMPACT_BIT)) & 1 == 0)
    near_compact = ((p_bits >> wp.static(COMPACT_BIT)) & 1 != 0) or (((p_bits >> wp.static(SOLID_SHIFT)) & 0x3F) != 0)
  c_out = c_end
  t_out = t_end
  d_out = d_end
  clamped = False
  if not in_wall:
    t_max = float(1.0)
    if near_compact:
      t_max = _svopp_clamp_desc(d_start, c_start, q_surf, outward, t_max, 0.12, 0.12)
      t_max = _svopp_clamp_axis_cut(cube, d_start, c_start, p_cell, q_surf, outward, t_max)
      if not same_cell:
        t_max = _svopp_clamp_desc(d_end, c_end, q_surf, outward, t_max, 0.12, 0.12)
        t_max = _svopp_clamp_axis_cut(cube, d_end, c_end, p_cell, q_surf, outward, t_max)
    elif not same_cell:
      t_max = _svopp_clamp_desc(d_end, c_end, q_surf, outward, t_max, 0.18, 0.20)
    if t_max < 0.9999:
      q_clamped = q_surf + outward * t_max
      q_fin = wp.vec3(
        wp.clamp(q_clamped[0], 0.5, float(cube.counts[0]) - 0.5),
        wp.clamp(q_clamped[1], 0.5, float(cube.counts[1]) - 0.5),
        wp.clamp(q_clamped[2], 0.5, float(cube.counts[2]) - 0.5),
      )
      c_out, t_out = _dual_cell(cube, q_fin)
      d_out = cube.svopp[c_out[2], c_out[1], c_out[0]]
      clamped = True
  return c_out, t_out, _svopp_corner_mask(cube, c_out, t_out, q_surf, outward, d_out, clamped)


@wp.func(inline=True)
def ambient_with_q(
  # Model:
  cube: Cube,
  # In:
  group: int,
  point: wp.vec3,
  normal: wp.vec3,
  outward: wp.vec3,
) -> tuple[wp.vec4, wp.vec3]:
  """`(ambient_rgba, q_svopp)` of `group` at `point` via zero-leak SVOPP reconstruction, returning
  the clamped texel coordinates `q_svopp` so callers reuse them for relight and directional AO."""
  c0, t, mask = svopp_prepare(cube, point, outward)
  q = wp.vec3(float(c0[0]) + 0.5 + t[0], float(c0[1]) + 0.5 + t[1], float(c0[2]) + 0.5 + t[2])
  return ambient_from_texture(cube.texture, cube.tiles, cube, group * wp.static(FACES), c0, t, mask, normal), q


@wp.func(inline=True)
def ambient_fast(
  # Model:
  cube: Cube,
  # In:
  group: int,
  point: wp.vec3,
  normal: wp.vec3,
  outward: wp.vec3,
) -> tuple[wp.vec4, wp.vec3]:
  """Fast 3-fetch HW-trilinear `(ambient_rgba, q_fast)` lookup (for 1-bounce secondary reflections
  and interior fallbacks: zero `svopp`/`walls` loads and zero 8-corner fallback loop)."""
  q_raw = wp.cw_mul(point - cube.origin, cube.inv_cell) + outward
  q = wp.vec3(
    wp.clamp(q_raw[0], 0.5, float(cube.counts[0]) - 0.5),
    wp.clamp(q_raw[1], 0.5, float(cube.counts[1]) - 0.5),
    wp.clamp(q_raw[2], 0.5, float(cube.counts[2]) - 0.5),
  )
  first = group * wp.static(FACES)
  vx = fetch(cube, q, first + wp.where(normal[0] >= 0.0, 0, 1))
  vy = fetch(cube, q, first + wp.where(normal[1] >= 0.0, 2, 3))
  vz = fetch(cube, q, first + wp.where(normal[2] >= 0.0, 4, 5))
  return vx * (normal[0] * normal[0]) + vy * (normal[1] * normal[1]) + vz * (normal[2] * normal[2]), q


@wp.func
def ambient(
  # Model:
  cube: Cube,
  # In:
  group: int,
  point: wp.vec3,
  normal: wp.vec3,
  outward: wp.vec3,
) -> wp.vec4:
  """Map value (E / pi times the volume's scale, sky visibility) of group `group` at `point`
  around unit `normal` (`outward`: geometric normal) via zero-leak SVOPP reconstruction."""
  c0, t, mask = svopp_prepare(cube, point, outward)
  return ambient_from_texture(cube.texture, cube.tiles, cube, group * wp.static(FACES), c0, t, mask, normal)


@wp.func(inline=True)
def directional_ao_tex(
  # Model:
  cube: Cube,
  # In:
  q: wp.vec3,
  direction: wp.vec3,
) -> float:
  """Fast 2-fetch HW-3D directional macro occlusion (0-1) at texel coordinates `q` along unit
  `direction` (returns `1.0` when `cube.has_ao_tex == 0`; omits the 24-load `ao_vol` fallback)."""
  if cube.has_ao_tex == 0:
    return 1.0
  d2 = wp.vec3(direction[0] * direction[0], direction[1] * direction[1], direction[2] * direction[2])
  denom = wp.max(d2[0] + d2[1] + d2[2], 1.0e-6)
  qx = wp.clamp(q[0], 0.5, float(cube.counts[0]) - 0.5)
  qy = wp.clamp(q[1], 0.5, float(cube.counts[1]) - 0.5)
  qz = wp.clamp(q[2], 0.5, float(cube.counts[2]) - 0.5)
  pos = tex3d_f4(cube.ao_pos, qx, qy, qz)
  neg = tex3d_f4(cube.ao_neg, qx, qy, qz)
  ox = wp.where(direction[0] >= 0.0, pos[0], neg[0])
  oy = wp.where(direction[1] >= 0.0, pos[1], neg[1])
  oz = wp.where(direction[2] >= 0.0, pos[2], neg[2])
  return wp.clamp((ox * d2[0] + oy * d2[1] + oz * d2[2]) / denom, 0.0, 1.0)


@wp.func(inline=True)
def _ao_texel(
  ao_vol: wp.array4d[wp.uint8],
  k: int,
  j: int,
  i: int,
  fx: int,
  fy: int,
  fz: int,
  d2: wp.vec3,
) -> float:
  return float(ao_vol[k, j, i, fx]) * d2[0] + float(ao_vol[k, j, i, fy]) * d2[1] + float(ao_vol[k, j, i, fz]) * d2[2]


@wp.func
def directional_ao_at(
  # Model:
  ao_vol: wp.array4d[wp.uint8],
  cube: Cube,
  # In:
  q: wp.vec3,
  direction: wp.vec3,
) -> float:
  """Directional macro occlusion (0-1) from the ambient cube's per-face contact occlusion at
  texel coordinates `q` along unit `direction` (2 HW-3D RGBA8 fetches when `cube.has_ao_tex != 0`,
  else trilinear over `ao_vol`)."""
  d2 = wp.vec3(direction[0] * direction[0], direction[1] * direction[1], direction[2] * direction[2])
  denom = wp.max(d2[0] + d2[1] + d2[2], 1.0e-6)
  if cube.has_ao_tex != 0:
    qx = wp.clamp(q[0], 0.5, float(cube.counts[0]) - 0.5)
    qy = wp.clamp(q[1], 0.5, float(cube.counts[1]) - 0.5)
    qz = wp.clamp(q[2], 0.5, float(cube.counts[2]) - 0.5)
    pos = tex3d_f4(cube.ao_pos, qx, qy, qz)
    neg = tex3d_f4(cube.ao_neg, qx, qy, qz)
    ox = wp.where(direction[0] >= 0.0, pos[0], neg[0])
    oy = wp.where(direction[1] >= 0.0, pos[1], neg[1])
    oz = wp.where(direction[2] >= 0.0, pos[2], neg[2])
    return wp.clamp((ox * d2[0] + oy * d2[1] + oz * d2[2]) / denom, 0.0, 1.0)
  nx_max = cube.counts[0] - 1
  ny_max = cube.counts[1] - 1
  nz_max = cube.counts[2] - 1
  ux = wp.clamp(q[0] - 0.5, 0.0, float(nx_max))
  uy = wp.clamp(q[1] - 0.5, 0.0, float(ny_max))
  uz = wp.clamp(q[2] - 0.5, 0.0, float(nz_max))
  i0 = wp.clamp(int(wp.floor(ux)), 0, nx_max)
  j0 = wp.clamp(int(wp.floor(uy)), 0, ny_max)
  k0 = wp.clamp(int(wp.floor(uz)), 0, nz_max)
  i1 = wp.min(i0 + 1, nx_max)
  j1 = wp.min(j0 + 1, ny_max)
  k1 = wp.min(k0 + 1, nz_max)
  tx = ux - float(i0)
  ty = uy - float(j0)
  tz = uz - float(k0)
  fx = wp.where(direction[0] >= 0.0, 0, 1)
  fy = wp.where(direction[1] >= 0.0, 2, 3)
  fz = wp.where(direction[2] >= 0.0, 4, 5)
  c000 = _ao_texel(ao_vol, k0, j0, i0, fx, fy, fz, d2)
  c100 = _ao_texel(ao_vol, k0, j0, i1, fx, fy, fz, d2)
  c010 = _ao_texel(ao_vol, k0, j1, i0, fx, fy, fz, d2)
  c110 = _ao_texel(ao_vol, k0, j1, i1, fx, fy, fz, d2)
  c001 = _ao_texel(ao_vol, k1, j0, i0, fx, fy, fz, d2)
  c101 = _ao_texel(ao_vol, k1, j0, i1, fx, fy, fz, d2)
  c011 = _ao_texel(ao_vol, k1, j1, i0, fx, fy, fz, d2)
  c111 = _ao_texel(ao_vol, k1, j1, i1, fx, fy, fz, d2)
  c00 = c000 + (c100 - c000) * tx
  c10 = c010 + (c110 - c010) * tx
  c01 = c001 + (c101 - c001) * tx
  c11 = c011 + (c111 - c011) * tx
  c0 = c00 + (c10 - c00) * ty
  c1 = c01 + (c11 - c01) * ty
  val = c0 + (c1 - c0) * tz
  return wp.clamp(val / (255.0 * denom), 0.0, 1.0)


@wp.func
def directional_ao(
  # Model:
  ao_vol: wp.array4d[wp.uint8],
  cube: Cube,
  # In:
  point: wp.vec3,
  direction: wp.vec3,
  outward: wp.vec3,
) -> float:
  """Directional macro occlusion (0-1) at `point` along unit `direction` (typically reflection
  vector `R`), using wall-clamped `lookup_point` (2 HW-3D RGBA8 fetches when `has_ao_tex != 0`)."""
  q = lookup_point(cube, point, outward)
  return directional_ao_at(ao_vol, cube, q, direction)


@wp.func
def store_texel(
  # In:
  value: wp.vec4,
  valid: bool,
  flag: int,
) -> wp.vec4:
  """A resampled texel value with channel `flag` flagged (`-1 - value`) when invalid; channels
  clamped to the float16 range."""
  out = value
  for c in range(4):
    out[c] = wp.clamp(out[c], 0.0, wp.static(MAP_MAX))
  if not valid:
    out[flag] = -1.0 - out[flag]
  return out


@wp.func
def write_texel(
  # Model:
  cube: Cube,
  # In:
  slab: int,
  k: int,
  j: int,
  i: int,
  value: wp.vec4,
  # Out:
  texels: wp.array4d[wp.float16],
):
  """Writes the staging texel (k, j, i) of slab `slab`."""
  at = slab_origin(cube, slab)
  for c in range(4):
    texels[at[1] + k, at[0] + j, i, c] = wp.float16(value[c])


@wp.kernel
def dilate(
  # Model:
  cube: Cube,
  # Data in:
  gate: wp.array1d[int],
  rep: wp.array1d[wp.int32],
  # In:
  nworld: int,
  stage: int,
  row0: int,
  # Out:
  texels: wp.array4d[wp.float16],
):
  """One dilation pass: each invalid texel (k, j, i) of slab s (row row0 + r =
  (s * nz + k) * ny + j; row0: the first row of a CPU band) takes the mean of the six
  neighbours' valid values: `Stage.OUTSIDE`, of the texels outside solids, from the neighbours no
  wall separates from it; `Stage.INSIDE`, of the texels inside a solid (`INSIDE_BIT`), from the
  outside neighbours across its surface and the inside ones no surface separates from it (filled
  from outside inwards, after the outside: each takes its nearest outside values, never another
  solid's); `Stage.ACROSS`, of any texel, walls ignored. Filled values are flagged +2: a pass only
  reads values valid before it, so the result does not depend on the thread order (nor on the
  bands). Only the slabs of the groups that ran (`groups.group_used`)."""
  r, i = wp.tid()
  row = row0 + r
  j = row % cube.counts[1]
  k = (row // cube.counts[1]) % cube.counts[2]
  s = row // (cube.counts[1] * cube.counts[2])
  if not group_used(gate, rep, nworld, s // wp.static(FACES)):
    return
  at = slab_origin(cube, s)
  z, y = at[1] + k, at[0] + j
  idx = wp.vec3i(i, j, k)
  solid = (wall_channel(cube, i, j, k, 3) >> wp.static(INSIDE_BIT)) & 1 != 0
  if (stage == wp.static(int(Stage.OUTSIDE)) and solid) or (stage == wp.static(int(Stage.INSIDE)) and not solid):
    return
  across = stage != wp.static(int(Stage.OUTSIDE))
  opp_dir = (s % wp.static(FACES)) ^ 1
  if float(texels[z, y, i, 3]) < 0.0:
    total = wp.vec4(0.0)
    count = float(0.0)
    for nb in range(6):
      a = nb // 2
      step = wp.where(nb % 2 == 0, 1, -1)
      nidx = wp.vec3i(idx[0], idx[1], idx[2])
      nidx[a] = idx[a] + step
      if nidx[a] < 0 or nidx[a] >= cube.counts[a]:
        continue
      walled = free_distance(wall_channel(cube, i, j, k, a), step > 0) < 1.0
      if walled and not across:
        continue
      if walled and stage == wp.static(int(Stage.ACROSS)) and nb == opp_dir:
        # Directional across-wall guard: never pull radiance from BEHIND this slab's face normal
        # across a wall (fills trapped curtain pleats & sofa tufts from their front/side neighbors
        # without leaking bright room light across a 1 cm wall into a dark room!).
        continue
      if walled and stage == wp.static(int(Stage.INSIDE)):
        # Inside a solid: an outside neighbour across its surface, or an inside one of the same
        # solid (no surface between); never another solid's interior.
        if (wall_channel(cube, nidx[0], nidx[1], nidx[2], 3) >> wp.static(INSIDE_BIT)) & 1 != 0:
          continue
      nz, ny = at[1] + nidx[2], at[0] + nidx[1]
      v = float(texels[nz, ny, nidx[0], 3])
      if v < 0.0 or v >= 2.0:
        continue
      for e in range(4):
        total[e] += float(texels[nz, ny, nidx[0], e])
      count += 1.0
    if count > 0.0:
      mean = total / count
      mean[3] += 2.0
      for e in range(4):
        texels[z, y, i, e] = wp.float16(mean[e])


@wp.kernel
def settle(
  # Model:
  cube: Cube,
  # Data in:
  gate: wp.array1d[int],
  rep: wp.array1d[wp.int32],
  # In:
  nworld: int,
  final: int,
  row0: int,
  # Out:
  texels: wp.array4d[wp.float16],
):
  """After a dilation pass: filled values (flag >= 2) become valid; with `final`, the faces still
  invalid keep their own value (`-1 - flag` undone). Only the slabs of the groups that ran. Texel
  row row0 + r = z * Y + y of the staging array (row0: the first row of a CPU band)."""
  r, i = wp.tid()
  z, y = (row0 + r) // texels.shape[1], (row0 + r) % texels.shape[1]
  slab = (y // cube.counts[1]) * cube.tiles + z // cube.counts[2]
  # The last depth row of slabs can be partly padding (`layout`): no group, nothing to settle.
  if slab // wp.static(FACES) >= rep.shape[0]:
    return
  if not group_used(gate, rep, nworld, slab // wp.static(FACES)):
    return
  v = float(texels[z, y, i, 3])
  if v >= 2.0:
    texels[z, y, i, 3] = wp.float16(v - 2.0)
  elif final != 0 and v < 0.0:
    texels[z, y, i, 3] = wp.float16(-1.0 - v)


def subdivision(
  probes: tuple[int, int, int], spacing: tuple[float, float, float], nslab: int, budget: int, cell: float | None = None
) -> int:
  """Texels per probe spacing (texels of at most `cell` [m], SUBDIV to MAX_SUBDIV; None: SUBDIV),
  lowered until the cube's `nslab` slabs fit `budget` texels and MAX_SIDE (warned below
  SUBDIV).

  Raises:
    ValueError: when even one texel per spacing does not fit.
  """
  cell = max(spacing) / SUBDIV if cell is None else cell
  sub = min(MAX_SUBDIV, max(SUBDIV, math.ceil(max(spacing) / cell - 1.0e-6)))
  while sub > 1 and not _fits(probes, nslab, sub, budget):
    sub -= 1
  if not _fits(probes, nslab, sub, budget):
    n = math.prod(probes) * nslab
    raise ValueError(
      f"ambient cube (GI / sky visibility): {math.prod(probes)} probes x {nslab} slabs ({n} texels at one "
      f"texel per probe spacing) exceed its budget of {budget} texels (texture side <= {MAX_SIDE}): "
      "lower gi.max_probes or the number of distinct per-world GI inputs (irradiance groups)"
    )
  if sub < SUBDIV:
    warnings.warn(
      f"ambient cube (GI / sky visibility): {sub} texels per probe spacing (of {SUBDIV}) to fit "
      f"{math.prod(probes)} probes x {nslab} slabs in {budget} texels: coarser indirect light",
      RuntimeWarning,
      stacklevel=3,
    )
  return sub


def _fits(probes: tuple[int, int, int], nslab: int, sub: int, budget: int) -> bool:
  """Whether `nslab` slabs of `sub` texels per spacing fit `budget` and the texture limits."""
  nx, ny, nz = (p * sub for p in probes)
  if nx * ny * nz * nslab > budget:
    return False
  _tiles, height, depth = layout((nx, ny, nz), nslab)
  return max(nx, height, depth) <= MAX_SIDE


def layout(counts: tuple[int, int, int], nslab: int) -> tuple[int, int, int]:
  """(slabs per depth row, texture height, texture depth) [texels] of `nslab` slabs of `counts`
  (nx, ny, nz) texels."""
  _nx, ny, nz = counts
  tiles = max(1, min(nslab, MAX_SIDE // nz))
  return tiles, math.ceil(nslab / tiles) * ny, tiles * nz


def texture3d(
  texels: wp.array[wp.float16, [int, int, int, 4]]
  | wp.array[wp.uint16, [int, int, int, 4]]
  | wp.array[wp.uint8, [int, int, int, 4]],
  *,
  linear: bool,
) -> wp.Texture3D:
  """A clamped 3D texture holding `texels` (unnormalised coordinates)."""
  return wp.Texture3D(
    texels,
    filter_mode=wp.TextureFilterMode.LINEAR if linear else wp.TextureFilterMode.CLOSEST,
    address_mode=wp.TextureAddressMode.CLAMP,
    normalized_coords=False,
    device=texels.device,
  )


@final
class CubeTexture:
  """The cube textures of a volume and their staging texels (`kernels.resample_cube` writes the
  staging texels, `finish` dilates and uploads them).

  Args:
    lo: lower corner of the probe box [m]; spacing: probe spacing per axis [m]; probes: probes
    per axis; nslab: slabs (6 per group); budget: texels of all slabs at most; cell: the largest
    texel [m] (`subdivision`); passes: the dilation passes of `finish` outside solids and inside
    them (`Stage`).
  """

  def __init__(
    self,
    lo: tuple[float, float, float],
    spacing: tuple[float, float, float],
    probes: tuple[int, int, int],
    nslab: int,
    device: wp.Device,
    *,
    budget: int = MAX_TEXELS,
    cell: float | None = None,
    passes: tuple[int, int] = (DILATE_PASSES, 0),
    shared_walls: Cube | None = None,
    slab_budget: int | None = None,
  ) -> None:
    """Allocates the staging texels, the walls (no wall anywhere, or reused from `shared_walls`
    without allocating duplicate walls/ao textures) and the textures; `struct` is the lookup's
    `Cube`. The staging arrays are what the bake writes; a frozen volume releases them (`release`)
    and keeps the textures only."""
    self.device = device
    self.nslab = nslab
    self._shared_walls = shared_walls is not None
    if shared_walls is not None:
      nx, ny, nz = shared_walls.counts[0], shared_walls.counts[1], shared_walls.counts[2]
      self.subdiv = max(1, nx // max(probes[0], 1))
      tiles, height, depth = layout((nx, ny, nz), nslab)
      if nx * ny * nz * nslab > budget or max(nx, height, depth) > MAX_SIDE:
        raise ValueError(
          f"shared-walls ambient cube ({nx}x{ny}x{nz} x {nslab} slabs -> {nx}x{height}x{depth}) "
          f"exceeds budget {budget} texels or side limit {MAX_SIDE}: lower gi.max_probes"
        )
    else:
      budget_slabs = max(nslab, slab_budget) if slab_budget is not None else nslab
      self.subdiv = subdivision(probes, spacing, budget_slabs, budget, cell)
      nx, ny, nz = (p * self.subdiv for p in probes)
      tiles, height, depth = layout((nx, ny, nz), nslab)
    self._texel_shape = (depth, height, nx, 4)
    self._walls_shape = (nz, ny, nx, 4)
    self.texels: wp.array[wp.float16, [int, int, int, 4]] | None = wp.zeros(self._texel_shape, dtype=wp.float16, device=device)
    self.passes = passes
    cube = Cube()
    # Derived from the maps and the placement (hashed as arrays by the bake keys): named by
    # their layout only.
    cube.texture = bake_cache.register_texture(texture3d(self.staging(), linear=True), f"gi-cube:{self._texel_shape}")
    if shared_walls is not None:
      self.walls: wp.array[wp.uint16, [int, int, int, 4]] | None = None
      self.svopp: wp.array[wp.uint32, [int, int, int]] = shared_walls.svopp
      self.ao: wp.array[wp.uint8, [int, int, int, 8]] = wp.empty((0, 0, 0, 8), dtype=wp.uint8, device=device)
      self._ao_pos: wp.array[wp.uint8, [int, int, int, 4]] | None = None
      self._ao_neg: wp.array[wp.uint8, [int, int, int, 4]] | None = None
      cube.walls = shared_walls.walls
      cube.svopp = shared_walls.svopp
      cube.ao_pos = shared_walls.ao_pos
      cube.ao_neg = shared_walls.ao_neg
      cube.has_ao_tex = shared_walls.has_ao_tex
      cube.origin = shared_walls.origin
      cube.inv_cell = shared_walls.inv_cell
      cube.counts = shared_walls.counts
      cube.tiles = tiles
      cube.bias = shared_walls.bias
    else:
      self.walls = wp.full(self._walls_shape, 0xFFFF, dtype=wp.uint16, device=device)
      self.svopp = wp.full(self._walls_shape[:3], wp.uint32(0x00000FFF), dtype=wp.uint32, device=device)
      # Contact occlusion per texel face (`kernels.ao_kernel`, open until the placement writes it;
      # six faces, padded to 8 bytes): what every resample reads, so a release keeps it.
      self.ao = wp.full((*self._walls_shape[:3], 8), 255, dtype=wp.uint8, device=device)
      self._ao_pos = wp.full((*self._walls_shape[:3], 4), 255, dtype=wp.uint8, device=device)
      self._ao_neg = wp.full((*self._walls_shape[:3], 4), 255, dtype=wp.uint8, device=device)
      cube.walls = bake_cache.register_texture(texture3d(self.wall_array(), linear=False), f"gi-walls:{self._walls_shape}")
      cube.svopp = self.svopp
      cube.ao_pos = bake_cache.register_texture(texture3d(self._ao_pos, linear=True), f"gi-ao-pos:{self._walls_shape[:3]}")
      cube.ao_neg = bake_cache.register_texture(texture3d(self._ao_neg, linear=True), f"gi-ao-neg:{self._walls_shape[:3]}")
      cube.has_ao_tex = 0
      texel = [s / self.subdiv for s in spacing]
      cube.origin = wp.vec3(*lo)
      cube.inv_cell = wp.vec3(*(1.0 / t for t in texel))
      cube.counts = wp.vec3i(nx, ny, nz)
      cube.tiles = tiles
      cube.bias = float(max(texel))
    self.struct = cube

  @property
  def nbytes(self) -> int:
    """Device memory of the textures and of the staging arrays still held."""
    walls_tex = 0 if self._shared_walls else 16 * math.prod(self._walls_shape[:3])
    textures = 8 * math.prod(self._texel_shape[:3]) + walls_tex
    arrays = (self.texels, self.walls, self.ao, None if self._shared_walls else self.svopp, self._ao_pos, self._ao_neg)
    return textures + sum(int(a.capacity) for a in arrays if a is not None)

  def staging(self) -> wp.array[wp.float16, [int, int, int, 4]]:
    """The staging texels (allocated again after `release`: a resample writes every texel)."""
    if self.texels is None:
      self.texels = wp.zeros(self._texel_shape, dtype=wp.float16, device=self.device)
    return self.texels

  def wall_array(self) -> wp.array[wp.uint16, [int, int, int, 4]]:
    """The walls array the placement writes and a restore fills (allocated again after
    `release`; the kernels read the walls texture)."""
    if self.walls is None:
      self.walls = wp.full(self._walls_shape, 0xFFFF, dtype=wp.uint16, device=self.device)
    return self.walls

  def release(self) -> None:
    """Frees the staging texels and walls (a frozen bake: the textures and the contact
    occlusion hold everything the lookups and a later resample read); `staging` /
    `wall_array` allocate them again."""
    self.texels = None
    self.walls = None
    self._ao_pos = None
    self._ao_neg = None

  def set_walls(self) -> None:
    """Uploads the walls (`walls`, written by `kernels.walls_kernel` or a restore) into their
    texture and rebuilds the 4-byte SVOPP dual-cell table from `walls`."""
    if self.walls is None:
      raise RuntimeError("the cube's walls array was released (a frozen bake): nothing to upload")
    self.struct.walls.copy_from(self.walls)
    wp.launch(build_svopp, dim=self._walls_shape[:3], inputs=[self.walls], outputs=[self.svopp], device=self.device)

  def set_ao(self) -> None:
    """Packs `self.ao` into the two hardware-filtered RGBA8 3D textures (`ao_pos`, `ao_neg`)."""
    if self._shared_walls:
      return
    if self._ao_pos is None:
      self._ao_pos = wp.empty((*self._walls_shape[:3], 4), dtype=wp.uint8, device=self.device)
    if self._ao_neg is None:
      self._ao_neg = wp.empty((*self._walls_shape[:3], 4), dtype=wp.uint8, device=self.device)
    wp.launch(
      pack_ao_textures,
      dim=self._walls_shape[:3],
      inputs=[self.ao],
      outputs=[self._ao_pos, self._ao_neg],
      device=self.device,
    )
    self.struct.ao_pos.copy_from(self._ao_pos)
    self.struct.ao_neg.copy_from(self._ao_neg)
    self.struct.has_ao_tex = 1

  def restore_texels(self, texels: AnyHostArray) -> bool:
    """Uploads pre-dilated host `texels` straight into the 3D ambient-cube texture, skipping all
    34 dilation/settle passes; returns False if the shape does not match this cube."""
    if tuple(texels.shape) != self._texel_shape:
      return False
    staging = self.staging()
    staging.assign(texels)
    self.struct.texture.copy_from(staging)
    return True

  def finish(self, runs: GroupGate, *, passes: tuple[int, int] | None = None) -> None:
    """Dilates the invalid faces of the resampled staging texels of the groups that ran (`runs`:
    gate, rep, nworld of `groups.group_used`): wall-aware passes outside solids and inside them
    followed by a final `Stage.ACROSS` fallback pass for isolated invalid voxels; then uploads
    them into the texture."""
    c = self.struct.counts
    dev = self.device
    gate, rep, nworld = runs
    texels = self.staging()
    module = wp.get_module(dilate.__module__)
    outside, inside = self.passes if passes is None else passes
    stages = [Stage.OUTSIDE] * outside + [Stage.INSIDE] * inside + [Stage.ACROSS]
    common = [self.struct, gate, rep, nworld]
    last_idx = len(stages) - 1
    for idx, stage in enumerate(stages):
      is_last = int(idx == last_idx)

      def run_dilate(a: int, b: int, inputs: tuple[object, ...] = (*common, int(stage))) -> None:
        """Dilates texel rows [a, b) of every slab (row (s * nz + k) * ny + j)."""
        wp.launch(dilate, dim=(b - a, c[0]), inputs=[*inputs, a], outputs=[texels], device=dev)

      def run_settle(a: int, b: int, inputs: tuple[object, ...] = (*common, is_last)) -> None:
        """Settles staging rows [a, b) (row z * Y + y)."""
        wp.launch(settle, dim=(b - a, texels.shape[2]), inputs=[*inputs, a], outputs=[texels], device=dev)

      launch_bands(module, device=dev, n=self.nslab * c[2] * c[1], launch=run_dilate, min_band=ROW_BAND)
      launch_bands(module, device=dev, n=texels.shape[0] * texels.shape[1], launch=run_settle, min_band=ROW_BAND)
    self.struct.texture.copy_from(texels)

  def to_arrays(self) -> dict[str, AnyHostArray]:
    """The cube as host arrays (a bake cache entry: `from_arrays`).

    Raises:
      RuntimeError: the staging arrays were released.
    """
    if self.texels is None or self.walls is None:
      raise RuntimeError("the cube's staging arrays were released (a frozen bake): its state is in the bake cache")
    s = self.struct
    return {
      "texels": host_copy(self.texels),
      "walls": host_copy(self.walls),
      "origin": np.asarray(s.origin, np.float32),
      "inv_cell": np.asarray(s.inv_cell, np.float32),
      "tiles": np.asarray(s.tiles, np.int32),
      "bias": np.asarray(s.bias, np.float32),
    }


def from_arrays(a: Mapping[str, AnyHostArray], device: wp.Device, digest: str) -> Cube:
  """The `Cube` of the arrays of `CubeTexture.to_arrays` on `device` (bit-identical; its
  textures registered under `digest`: an input of other bakes)."""
  texels = wp.array(a["texels"], dtype=wp.float16, device=device)
  walls = wp.array(a["walls"], dtype=wp.uint16, device=device)
  nz, ny, nx = walls.shape[:3]
  svopp = wp.empty((nz, ny, nx), dtype=wp.uint32, device=device)
  wp.launch(build_svopp, dim=(nz, ny, nx), inputs=[walls], outputs=[svopp], device=device)
  ao_one = wp.full((1, 1, 1, 4), 255, dtype=wp.uint8, device=device)
  cube = Cube()
  cube.texture = bake_cache.register_texture(texture3d(texels, linear=True), f"{digest}:texels")
  cube.walls = bake_cache.register_texture(texture3d(walls, linear=False), f"{digest}:walls")
  cube.svopp = svopp
  cube.ao_pos = bake_cache.register_texture(texture3d(ao_one, linear=True), f"{digest}:ao_pos")
  cube.ao_neg = bake_cache.register_texture(texture3d(ao_one, linear=True), f"{digest}:ao_neg")
  cube.has_ao_tex = 0
  cube.origin = wp.vec3(*a["origin"])
  cube.inv_cell = wp.vec3(*a["inv_cell"])
  cube.counts = wp.vec3i(nx, ny, nz)
  cube.tiles = int(a["tiles"])
  cube.bias = float(a["bias"])
  return cube
