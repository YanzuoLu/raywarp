"""The corner values of writable mesh sub-slots, rearranged and packed on the device
(`gpu_scene/dynamic_meshes.py`): an asset's corner normals, UV sets and colors as an update gives
them (`MeshUpdate`, the asset's triangle order) go into its sub-slots' segments as the host bake
puts them (`writable.bake_parts`), packed as the static upload packs them (`octahedral.
pack_normals_host`, `pack_uvs_host`, `pack_tangents_host`; the tangents: `dynamic_meshes.
corner_tangents`), bit for bit.

The host keeps the integer plan: the sub-slot of each triangle (`part`), its index in the
sub-slot (`rank`, `writable.Geometry.rank`) and a row per sub-slot (`SLOT_*`: where its values go,
what it writes, its copy). A launch takes a contiguous range of an asset's triangles (at most
`CHUNK`, of any sub-slots), one thread per triangle: for each copy c the thread looks up sub-slot
(c, part) and writes the triangle's corner j at 3 rank + j of the sub-slot's segments, from the
given corner `writable._MIRROR[j]` in a mirror. A sub-slot's corner normals go through its copy's
normal transform (`writable.normal_transform`, `TRANSFORMED`), a normal it zeroes taking the
triangle's face normal from the vertex and face pools; its tangents (`TANGENTS`) come from the
same pools, the given first-set UVs and the transformed normals.

A sub-slot's UV set is packed over its own range: every range of the asset's triangles first
merges its UVs into the sub-slots' bounds (`clear_uv_bounds`, `reduce_uv_bounds`), then
`finish_uv_ranges` turns the bounds into the ranges and scales once, and `pack_mesh_corners` packs
(an asset of more than one range reads its UVs twice). `CornerWork` holds the buffers of one
writer: the staged ranges (two pinned host pages, one device copy), the slot table and the bounds.

The float64 arithmetic is numpy's, in its order, without fused multiply-adds or fast math; the
float32 packing rounds halves to even (`numpy.rint`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Final, final

import numpy as np
import warp as wp

from raywarp.core.shade.materials.octahedral import DEFAULT_UV_RANGE, PACKED_ZERO

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": False, "fuse_fp": False})

# Threads per block of every launch.
BLOCK: Final = 256
# The most triangles of one launch: the staged values of a range (`CornerWork`, `STAGED_BYTES`).
CHUNK: Final = 65536
# Columns of a sub-slot's row of the slot table: its first value in the normal pool (and the
# tangent table), in the texcoord pool for each UV set and in the color pool (-1: not carried),
# its copy's first vertex in the vertex pool, its first triangle in the face pool, what it writes
# (`WRITES`, `TANGENTS`; with `MIRRORED`, `TRANSFORMED`), its copy (its row of the transforms).
SLOT_NORMAL: Final = 0
SLOT_UV0: Final = 1
SLOT_UV1: Final = 2
SLOT_COLOR: Final = 3
SLOT_VERT: Final = 4
SLOT_FACE: Final = 5
SLOT_FLAGS: Final = 6
SLOT_COPY: Final = 7
slot_row = wp.types.vector(length=8, dtype=wp.int32)
# Flags of a sub-slot: the corner attributes it writes, its tangents, and its copy's mirror and
# (not identity) rest stretch.
WRITES: Final = {"normals": 1, "uv0": 2, "uv1": 4, "colors": 8}
TANGENTS: Final = 16
MIRRORED: Final = 32
TRANSFORMED: Final = 64
# The corner attributes and integer columns staged per triangle: (name, dtype, rows per triangle).
STAGED: Final = (
  ("normals", wp.vec3, 3),
  ("uv0", wp.vec2, 3),
  ("uv1", wp.vec2, 3),
  ("colors", wp.vec4, 3),
  ("part", wp.int32, 1),
  ("rank", wp.int32, 1),
)
# Bytes per triangle of each staged column.
STAGED_BYTES: Final = {name: rows * wp.types.type_size_in_bytes(dtype) for name, dtype, rows in STAGED}
# Alignment of the staged columns in their buffers (bytes).
ALIGN: Final = 256
# The scales, zero codes and handedness bit of the octahedral codes (`octahedral.pack_normals_host`,
# `pack_tangents_host`) and the UV codes (`pack_uvs_host`).
_SNORM16: Final = 32767.0
_SNORM15: Final = 16383.0
_ZERO_LO16: Final = 0x8000
_HANDEDNESS_BIT: Final = 0x80000000
# `writable._MIN_NORMAL_LENGTH`; `dynamic_meshes.corner_tangents`' UV determinant and length floors.
_MIN_NORMAL_LENGTH: Final = 1.0e-30
_MIN_UV_DET: Final = 1.0e-14
_MIN_TANGENT_LENGTH: Final = 1.0e-12
# `octahedral._encode_uv_segment`: the smallest half extent of a UV range.
_MIN_UV_HALF: Final = 1.0e-6


def slot_flags(write: frozenset[str], tangent: bool, *, mirrored: bool, transformed: bool) -> int:
  """A sub-slot's `SLOT_FLAGS`: the attributes `write` and the tangents it writes, and its copy's
  mirror and stretch (0: it writes nothing)."""
  flags = sum(WRITES[name] for name in write) | (TANGENTS if tangent else 0)
  if flags:
    flags |= (MIRRORED if mirrored else 0) | (TRANSFORMED if transformed else 0)
  return flags


# Device functions -------------------------------------------------------------------------------


@wp.func
def _l1(
  # In:
  d: wp.vec3,
) -> wp.float32:
  """|x| + |y| + |z| in numpy's order."""
  return (wp.abs(d[0]) + wp.abs(d[1])) + wp.abs(d[2])


@wp.func
def _octahedral(
  # In:
  d: wp.vec3,
) -> wp.vec2:
  """`octahedral._oct_encode_f32` of a vector of L1 norm above 1e-12: times the reciprocal of the
  norm, folded below the equator, clipped to [-1, 1]."""
  inv = wp.float32(1.0) / _l1(d)
  u = d[0] * inv
  v = d[1] * inv
  if d[2] < 0.0:
    uu = (1.0 - wp.abs(v)) * wp.where(u >= 0.0, 1.0, -1.0)
    v = (1.0 - wp.abs(u)) * wp.where(v >= 0.0, 1.0, -1.0)
    u = uu
  return wp.vec2(wp.clamp(u, -1.0, 1.0), wp.clamp(v, -1.0, 1.0))


@wp.func
def _snorm(
  # In:
  x: wp.float32,
  scale: wp.float32,
  mask: wp.int32,
) -> wp.uint32:
  """A coordinate x in [-1, 1] as a two's complement snorm of `scale` (its low bits `mask`),
  halves to even."""
  return wp.uint32(wp.int32(wp.rint(x * scale)) & mask)


@wp.func
def _pack_normal(
  # In:
  n: wp.vec3,
) -> wp.uint32:
  """`octahedral.pack_normals_host` of one normal (its zero code for an L1 norm up to 1e-12)."""
  if _l1(n) > 1.0e-12:
    uv = _octahedral(n)
    return _snorm(uv[0], wp.static(_SNORM16), 0xFFFF) | (_snorm(uv[1], wp.static(_SNORM16), 0xFFFF) << wp.uint32(16))
  return wp.uint32(wp.static(PACKED_ZERO))


@wp.func
def _pack_tangent(
  # In:
  t: wp.vec3,
  negative: bool,
) -> wp.uint32:
  """`octahedral.pack_tangents_host` of one tangent direction and its handedness (`negative`)."""
  sign = wp.where(negative, wp.uint32(wp.static(_HANDEDNESS_BIT)), wp.uint32(0))
  if _l1(t) > 1.0e-12:
    uv = _octahedral(t)
    return _snorm(uv[0], wp.static(_SNORM16), 0xFFFF) | (_snorm(uv[1], wp.static(_SNORM15), 0x7FFF) << wp.uint32(16)) | sign
  return wp.uint32(wp.static(_ZERO_LO16)) | sign


@wp.func
def _uv_code(
  # In:
  uv: wp.vec2,
  pack: wp.vec4,
) -> wp.vec2s:
  """`octahedral._encode_uv_segment` of one UV (`pack`: its range's float32 centre and inverse
  scale per axis): (uv - centre) * inverse scale, clipped, halves to even."""
  x = wp.clamp((uv[0] - pack[0]) * pack[2], -wp.static(_SNORM16), wp.static(_SNORM16))
  y = wp.clamp((uv[1] - pack[1]) * pack[3], -wp.static(_SNORM16), wp.static(_SNORM16))
  return wp.vec2s(wp.int16(wp.rint(x)), wp.int16(wp.rint(y)))


@wp.func
def _norm(
  # In:
  v: wp.vec3d,
) -> wp.float64:
  """The length of `v` as numpy's `linalg.norm` sums it: the squares in order."""
  return wp.sqrt((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2])


@wp.func
def _transform(
  # In:
  n: wp.vec3,
  m: wp.mat33d,
) -> wp.vec3d:
  """Row vector `n` (float32, promoted) times `m`, summed in order."""
  x = wp.float64(n[0])
  y = wp.float64(n[1])
  z = wp.float64(n[2])
  return wp.vec3d(
    (x * m[0, 0] + y * m[1, 0]) + z * m[2, 0],
    (x * m[0, 1] + y * m[1, 1]) + z * m[2, 1],
    (x * m[0, 2] + y * m[1, 2]) + z * m[2, 2],
  )


@wp.func
def _stretched(
  # In:
  n: wp.vec3d,
  face: wp.vec3d,
) -> wp.vec3:
  """`writable._bake_normals` of one transformed normal `n`: unit, the unit face normal `face`
  when its length is at most `_MIN_NORMAL_LENGTH`."""
  length = _norm(n)
  if length <= wp.float64(wp.static(_MIN_NORMAL_LENGTH)):
    return wp.vec3(face)
  return wp.vec3(n / length)


@wp.func
def _stretch(
  # In:
  n0: wp.vec3,
  n1: wp.vec3,
  n2: wp.vec3,
  m: wp.mat33d,
  vert: wp.array[wp.vec3],
  vb: int,
  tri: wp.vec3i,
):
  """`writable._bake_normals` of a triangle's corner normals in a copy of normal transform `m`
  (its baked triangle `tri`, its vertices from row `vb` of `vert`)."""
  a0 = _transform(n0, m)
  a1 = _transform(n1, m)
  a2 = _transform(n2, m)
  floor = wp.float64(wp.static(_MIN_NORMAL_LENGTH))
  unit = wp.vec3d()
  if _norm(a0) <= floor or _norm(a1) <= floor or _norm(a2) <= floor:
    p0 = wp.vec3d(vert[vb + tri[0]])
    f = wp.cross(wp.vec3d(vert[vb + tri[1]]) - p0, wp.vec3d(vert[vb + tri[2]]) - p0)
    unit = f / wp.max(_norm(f), floor)
  return _stretched(a0, unit), _stretched(a1, unit), _stretched(a2, unit)


@wp.func
def _tangent(
  # In:
  t: wp.vec3d,
  n: wp.vec3,
) -> wp.vec3:
  """`corner_tangents` at one corner: triangle tangent `t` made orthogonal to the corner normal
  `n`, unit (zero when shorter than `_MIN_TANGENT_LENGTH`)."""
  nd = wp.vec3d(n)
  o = t - nd * wp.dot(nd, t)
  length = _norm(o)
  if length > wp.float64(wp.static(_MIN_TANGENT_LENGTH)):
    return wp.vec3(o / length)
  return wp.vec3(0.0)


@wp.func
def _write_tangents(
  # In:
  vert: wp.array[wp.vec3],
  vb: int,
  tri: wp.vec3i,
  w0: wp.vec2,
  w1: wp.vec2,
  w2: wp.vec2,
  n0: wp.vec3,
  n1: wp.vec3,
  n2: wp.vec3,
  base: int,
  # Out:
  tangent: wp.array[wp.uint32],
) -> None:
  """`corner_tangents` of a baked triangle `tri` (vertices from row `vb` of `vert`) of corner UVs
  `w0`, `w1`, `w2` and normals `n0`, `n1`, `n2`, packed at rows `base` + j of `tangent`: its
  dp/du made orthogonal to each corner normal, handedness the sign of (n x dp/du) . dp/dv."""
  p0 = wp.vec3d(vert[vb + tri[0]])
  e1 = wp.vec3d(vert[vb + tri[1]]) - p0
  e2 = wp.vec3d(vert[vb + tri[2]]) - p0
  d1 = wp.vec2d(w1) - wp.vec2d(w0)
  d2 = wp.vec2d(w2) - wp.vec2d(w0)
  det = d1[0] * d2[1] - d2[0] * d1[1]
  inv = wp.float64(0.0)
  if wp.abs(det) > wp.float64(wp.static(_MIN_UV_DET)):
    inv = wp.float64(1.0) / det
  t = (e1 * d2[1] - e2 * d1[1]) * inv
  b = (e2 * d1[0] - e1 * d2[0]) * inv
  negative = wp.dot(wp.cross(wp.cross(e1, e2), t), b) < wp.float64(0.0)
  tangent[base] = _pack_tangent(_tangent(t, n0), negative)
  tangent[base + 1] = _pack_tangent(_tangent(t, n1), negative)
  tangent[base + 2] = _pack_tangent(_tangent(t, n2), negative)


@wp.func
def _write_uvs(
  # In:
  w0: wp.vec2,
  w1: wp.vec2,
  w2: wp.vec2,
  pack: wp.vec4,
  base: int,
  # Out:
  texcoord: wp.array[wp.vec2s],
) -> None:
  """Corner UVs `w0`, `w1`, `w2` packed (`_uv_code`) at rows `base` + j of `texcoord`."""
  texcoord[base] = _uv_code(w0, pack)
  texcoord[base + 1] = _uv_code(w1, pack)
  texcoord[base + 2] = _uv_code(w2, pack)


# Kernels ---------------------------------------------------------------------------------------


@wp.kernel
def clear_uv_bounds(
  # In:
  slots: wp.array[slot_row],
  first: int,
  # Out:
  lo: wp.array2d[wp.vec2],
  hi: wp.array2d[wp.vec2],
) -> None:
  """UV set s of sub-slot first + i (one thread each): empty bounds when the sub-slot writes it."""
  i, s = wp.tid()
  k = first + i
  if slots[k][wp.static(SLOT_FLAGS)] & (wp.static(WRITES["uv0"]) << s):
    lo[k, s] = wp.vec2(wp.inf, wp.inf)
    hi[k, s] = wp.vec2(-wp.inf, -wp.inf)


@wp.kernel
def reduce_uv_bounds(
  # In:
  uv0: wp.array[wp.vec2],
  uv1: wp.array[wp.vec2],
  part: wp.array[wp.int32],
  slots: wp.array[slot_row],
  first: int,
  nparts: int,
  ncopy: int,
  # Out:
  lo: wp.array2d[wp.vec2],
  hi: wp.array2d[wp.vec2],
) -> None:
  """Triangle i of a staged range (one thread each): the lowest and highest of its corners' UVs
  merged into the bounds of each copy's sub-slot `part[i]` writing that set."""
  i = wp.tid()
  p = part[i]
  for c in range(ncopy):
    k = first + c * nparts + p
    flags = slots[k][wp.static(SLOT_FLAGS)]
    if flags & wp.static(WRITES["uv0"]):
      a = uv0[3 * i]
      b = uv0[3 * i + 1]
      d = uv0[3 * i + 2]
      wp.atomic_min(lo, k, 0, wp.min(wp.min(a, b), d))
      wp.atomic_max(hi, k, 0, wp.max(wp.max(a, b), d))
    if flags & wp.static(WRITES["uv1"]):
      a = uv1[3 * i]
      b = uv1[3 * i + 1]
      d = uv1[3 * i + 2]
      wp.atomic_min(lo, k, 1, wp.min(wp.min(a, b), d))
      wp.atomic_max(hi, k, 1, wp.max(wp.max(a, b), d))


@wp.func
def _uv_axis(
  # In:
  low: wp.float32,
  high: wp.float32,
) -> wp.vec3:
  """`octahedral._encode_uv_segment` on one axis of bounds [low, high]: float32 centre, scale
  and inverse scale, from the float64 centre and half extent (at least `_MIN_UV_HALF`)."""
  lo = wp.float64(low)
  hi = wp.float64(high)
  centre = wp.float64(0.5) * (lo + hi)
  half = wp.max(wp.float64(0.5) * (hi - lo), wp.float64(wp.static(_MIN_UV_HALF)))
  return wp.vec3(
    wp.float32(centre),
    wp.float32(half / wp.float64(wp.static(_SNORM16))),
    wp.float32(wp.float64(wp.static(_SNORM16)) / half),
  )


@wp.kernel
def finish_uv_ranges(
  # In:
  slots: wp.array[slot_row],
  first: int,
  lo: wp.array2d[wp.vec2],
  hi: wp.array2d[wp.vec2],
  # Out:
  ranges: wp.array2d[wp.vec4],
  pack: wp.array2d[wp.vec4],
) -> None:
  """UV set s of sub-slot first + i (one thread each), when it writes it: its range (centre,
  scale per axis, `Meshes.adr`'s `uv_range` / `uv1_range`) and packing (centre, inverse scale)
  from its bounds; the default range without triangles."""
  i, s = wp.tid()
  k = first + i
  if slots[k][wp.static(SLOT_FLAGS)] & (wp.static(WRITES["uv0"]) << s):
    a = lo[k, s]
    b = hi[k, s]
    if a[0] > b[0]:
      ranges[k, s] = wp.vec4(
        wp.static(DEFAULT_UV_RANGE[0]),
        wp.static(DEFAULT_UV_RANGE[1]),
        wp.static(DEFAULT_UV_RANGE[2]),
        wp.static(DEFAULT_UV_RANGE[3]),
      )
      pack[k, s] = wp.vec4(0.0, 0.0, wp.static(_SNORM16), wp.static(_SNORM16))
    else:
      u = _uv_axis(a[0], b[0])
      v = _uv_axis(a[1], b[1])
      ranges[k, s] = wp.vec4(u[0], v[0], u[1], v[1])
      pack[k, s] = wp.vec4(u[0], v[0], u[2], v[2])


@wp.kernel
def pack_mesh_corners(
  # In:
  normals: wp.array[wp.vec3],
  uv0: wp.array[wp.vec2],
  uv1: wp.array[wp.vec2],
  colors: wp.array[wp.vec4],
  part: wp.array[wp.int32],
  rank: wp.array[wp.int32],
  slots: wp.array[slot_row],
  first: int,
  nparts: int,
  ncopy: int,
  transforms: wp.array[wp.mat33d],
  pack: wp.array2d[wp.vec4],
  vert: wp.array[wp.vec3],
  face: wp.array[wp.vec3i],
  # Out:
  normal: wp.array[wp.uint32],
  texcoord: wp.array[wp.vec2s],
  color: wp.array[wp.vec4],
  tangent: wp.array[wp.uint32],
) -> None:
  """Triangle i of a staged range (one thread each): for each copy, what sub-slot `part[i]`
  writes (`SLOT_FLAGS`) of its corners 3 `rank[i]` + j, from the given corner j (`MIRRORED`: of
  the reversed winding's) of `normals`, `uv0`, `uv1`, `colors`: the packed normals (transformed:
  `TRANSFORMED`), UVs (`pack`: `finish_uv_ranges`), colors and tangents."""
  i = wp.tid()
  p = part[i]
  r = rank[i]
  dst = 3 * r
  i0 = 3 * i
  for c in range(ncopy):
    k = first + c * nparts + p
    row = slots[k]
    flags = row[wp.static(SLOT_FLAGS)]
    if flags == 0:
      continue
    # The given corner of each written corner (a mirror's winding reversed: `writable._MIRROR`).
    i1 = i0 + 1
    i2 = i0 + 2
    if flags & wp.static(MIRRORED):
      i1 = i0 + 2
      i2 = i0 + 1
    if flags & wp.static(WRITES["uv0"]):
      _write_uvs(uv0[i0], uv0[i1], uv0[i2], pack[k, 0], row[wp.static(SLOT_UV0)] + dst, texcoord)
    if flags & wp.static(WRITES["uv1"]):
      _write_uvs(uv1[i0], uv1[i1], uv1[i2], pack[k, 1], row[wp.static(SLOT_UV1)] + dst, texcoord)
    if flags & wp.static(WRITES["colors"]):
      base = row[wp.static(SLOT_COLOR)] + dst
      color[base] = colors[i0]
      color[base + 1] = colors[i1]
      color[base + 2] = colors[i2]
    if flags & wp.static(WRITES["normals"] | TANGENTS):
      n0 = normals[i0]
      n1 = normals[i1]
      n2 = normals[i2]
      tri = face[row[wp.static(SLOT_FACE)] + r]
      vb = row[wp.static(SLOT_VERT)]
      if flags & wp.static(TRANSFORMED):
        n0, n1, n2 = _stretch(n0, n1, n2, transforms[row[wp.static(SLOT_COPY)]], vert, vb, tri)
      base = row[wp.static(SLOT_NORMAL)] + dst
      if flags & wp.static(WRITES["normals"]):
        normal[base] = _pack_normal(n0)
        normal[base + 1] = _pack_normal(n1)
        normal[base + 2] = _pack_normal(n2)
      if flags & wp.static(TANGENTS):
        _write_tangents(vert, vb, tri, uv0[i0], uv0[i1], uv0[i2], n0, n1, n2, base, tangent)


# Host workspace --------------------------------------------------------------------------------


@final
@dataclasses.dataclass(frozen=True, slots=True)
class CornerPools:
  """The arrays `pack_mesh_corners` writes (`Meshes.normal`, `texcoord`, `color` and the tangent
  table, empty when none is kept) and reads (`Meshes.vert`, `face`)."""

  normal: wp.array
  texcoord: wp.array
  color: wp.array
  tangent: wp.array
  vert: wp.array
  face: wp.array


@final
@dataclasses.dataclass(slots=True, eq=False)
class _Page:
  """A host page of staged columns (name -> its array and its NumPy view) and the event after
  the last copies from it (None: none pending, or a CPU device)."""

  arrays: dict[str, wp.array]
  views: dict[str, np.ndarray]
  done: wp.Event | None = None


def _columns(buffer: wp.array, offsets: Mapping[str, int], rows: int) -> dict[str, wp.array]:
  """Typed views of the staged columns at `offsets` of `buffer` (uint8), `rows` triangles each."""
  device = buffer.device
  out: dict[str, wp.array] = {}
  for name, dtype, per in STAGED:
    if name in offsets:
      out[name] = wp.array(
        ptr=buffer.ptr + offsets[name], dtype=dtype, shape=(per * rows,), device=device, pinned=buffer.pinned
      )
    else:
      out[name] = wp.empty(0, dtype=dtype, device=device)
  return out


@final
class CornerWork:
  """The device workspace of one writer of writable meshes (`DynamicMeshes`): the staged ranges
  of triangles (the columns of `fields` and `part`, `rank`: two pinned host pages, one device
  copy, `chunk` triangles each), the slot table (`table`, sent by `send_table`), each copy's normal
  transform, and per sub-slot and UV set its bounds, range and packing.

  Every call enqueues on the device's current stream. A host page is filled again once the copies
  from it are done (its event); the device copy, the table and the bounds are rewritten in stream
  order after the launches that read them.

  Attributes:
    table: (nslot, 8) int32 the host slot table (`SLOT_*`).
    nbytes: device bytes of the workspace.
  """

  def __init__(self, device: wp.DeviceLike, *, fields: frozenset[str], chunk: int, nslot: int, transforms: np.ndarray) -> None:
    """A workspace for the corner attributes `fields`, ranges of `chunk` triangles (1 to `CHUNK`),
    `nslot` sub-slots and copies of normal transforms `transforms` ((ncopy, 3, 3) float64,
    `writable.normal_transform`)."""
    self.device = wp.get_device(device)
    self.chunk = chunk
    offsets: dict[str, int] = {}
    size = 0
    for name, _, _ in STAGED:
      if name in fields or name in ("part", "rank"):
        offsets[name] = size
        size += -(-STAGED_BYTES[name] * chunk // ALIGN) * ALIGN
    cuda = self.device.is_cuda
    # The buffers the staged columns are views of (kept alive with them).
    self._buffers = [wp.empty(size, dtype=wp.uint8, device=self.device)]
    self._staged = _columns(self._buffers[0], offsets, chunk)
    self._pages: list[_Page] = []
    for _ in range(2 if cuda else 1):
      self._buffers.append(wp.empty(size, dtype=wp.uint8, device="cpu", pinned=cuda))
      columns = _columns(self._buffers[-1], offsets, chunk)
      self._pages.append(_Page(columns, {name: array.numpy() for name, array in columns.items()}))
    self._turn = 0
    self._table = wp.zeros(max(nslot, 1), dtype=slot_row, device="cpu")
    self.table: np.ndarray = self._table.numpy()[:nslot]
    self._slots = wp.zeros(max(nslot, 1), dtype=slot_row, device=self.device)
    self._transforms = wp.array(np.asarray(transforms, np.float64).reshape(-1, 3, 3), dtype=wp.mat33d, device=self.device)
    self._lo = wp.zeros((max(nslot, 1), 2), dtype=wp.vec2, device=self.device)
    self._hi = wp.zeros((max(nslot, 1), 2), dtype=wp.vec2, device=self.device)
    self._ranges = wp.zeros((max(nslot, 1), 2), dtype=wp.vec4, device=self.device)
    self._pack = wp.zeros((max(nslot, 1), 2), dtype=wp.vec4, device=self.device)
    self._ranges_host = wp.zeros((max(nslot, 1), 2), dtype=wp.vec4, device="cpu", pinned=cuda)
    self._ranges_done: wp.Event | None = None
    self.nbytes = size + sum(
      int(a.capacity) for a in (self._slots, self._transforms, self._lo, self._hi, self._ranges, self._pack)
    )

  def send_table(self) -> int:
    """Sends the slot table (`table`); returns its bytes."""
    wp.copy(self._slots, self._table)
    return int(self._table.capacity)

  def write(
    self,
    corners: Mapping[str, np.ndarray],
    part: np.ndarray,
    rank: np.ndarray,
    *,
    first: int,
    nparts: int,
    ncopy: int,
    read: frozenset[str],
    uv: frozenset[str],
    pools: CornerPools,
  ) -> tuple[int, int]:
    """Writes the corner values of one asset's sub-slots (table rows first + c nparts + p of its
    copy c, sub-slot p) from its triangles' `corners` (name -> (T, 3, k) float32, the asset's
    order), `part` and `rank` ((T,) int32): stages the attributes `read`, merges the bounds of the
    UV sets `uv` (written by a sub-slot) into ranges first. Nothing without triangles or `read`.
    Returns (bytes staged, launches)."""
    n = len(part)
    if not n or not read:
      return 0, 0
    names = [name for name, _, _ in STAGED[:4] if name in read]
    spans = [(start, min(start + self.chunk, n)) for start in range(0, n, self.chunk)]
    sent = launches = 0
    whole = len(spans) == 1
    if uv:
      wp.launch(
        clear_uv_bounds,
        dim=(ncopy * nparts, 2),
        inputs=[self._slots, first],
        outputs=[self._lo, self._hi],
        device=self.device,
        block_dim=BLOCK,
      )
      for start, end in spans:
        sent += self._stage(corners, part, rank, start, end, [*names, "part", "rank"] if whole else [*sorted(uv), "part"])
        wp.launch(
          reduce_uv_bounds,
          dim=end - start,
          inputs=[self._staged["uv0"], self._staged["uv1"], self._staged["part"], self._slots, first, nparts, ncopy],
          outputs=[self._lo, self._hi],
          device=self.device,
          block_dim=BLOCK,
        )
      wp.launch(
        finish_uv_ranges,
        dim=(ncopy * nparts, 2),
        inputs=[self._slots, first, self._lo, self._hi],
        outputs=[self._ranges, self._pack],
        device=self.device,
        block_dim=BLOCK,
      )
      launches += 2 + len(spans)
    for start, end in spans:
      if not (uv and whole):
        sent += self._stage(corners, part, rank, start, end, [*names, "part", "rank"])
      staged = self._staged
      wp.launch(
        pack_mesh_corners,
        dim=end - start,
        inputs=[
          staged["normals"],
          staged["uv0"],
          staged["uv1"],
          staged["colors"],
          staged["part"],
          staged["rank"],
          self._slots,
          first,
          nparts,
          ncopy,
          self._transforms,
          self._pack,
          pools.vert,
          pools.face,
        ],
        outputs=[pools.normal, pools.texcoord, pools.color, pools.tangent],
        device=self.device,
        block_dim=BLOCK,
      )
      launches += 1
    return sent, launches

  def _stage(
    self, corners: Mapping[str, np.ndarray], part: np.ndarray, rank: np.ndarray, start: int, end: int, names: Sequence[str]
  ) -> int:
    """Copies the columns `names` of triangles [start, end) into the next host page and from it to
    the device (after the copies last made from that page); returns the bytes."""
    page = self._pages[self._turn]
    self._turn = (self._turn + 1) % len(self._pages)
    if page.done is not None:
      wp.synchronize_event(page.done)
    sent = 0
    for name in names:
      source = part if name == "part" else rank if name == "rank" else corners[name]
      values = source[start:end]
      view = page.views[name][: values.size // (values.shape[-1] if values.ndim > 1 else 1)]
      np.copyto(view, values.reshape(view.shape))
      wp.copy(self._staged[name], page.arrays[name], count=len(view))
      sent += view.nbytes
    page.done = wp.get_stream(self.device).record_event() if self.device.is_cuda else None
    return sent

  def read_ranges(self) -> int:
    """Copies every sub-slot's UV ranges to the host (`ranges`); returns the bytes."""
    wp.copy(self._ranges_host, self._ranges)
    self._ranges_done = wp.get_stream(self.device).record_event() if self.device.is_cuda else None
    return int(self._ranges.capacity)

  def ranges(self) -> np.ndarray:
    """(nslot, 2, 4) float32 the UV ranges `read_ranges` copied, once the copy is done (rows of
    the sub-slots that wrote a set in the launches before it)."""
    if self._ranges_done is not None:
      wp.synchronize_event(self._ranges_done)
      self._ranges_done = None
    return self._ranges_host.numpy().reshape(-1, 2, 4)
