"""Stores a 3D direction in two numbers (octahedral mapping onto the square [-1, 1]²), or packed in
32 bits: one definition for every user.

`oct_encode` / `oct_decode` (float coordinates: the GI probes' maps, `shade/gi/probes.py`) and
`pack_unit` / `unpack_unit` (two snorm16 coordinates in one uint32, error < 1e-4 rad: the OptiX
payload's face normals, `trace/optix/device/trace.py`, and the mesh face normals packed at build
time, `trace/optix/mesh_inputs.face_normals`).
"""

from __future__ import annotations

import concurrent.futures
import os
from collections.abc import Sequence
from typing import Final

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# snorm16 scale of a packed coordinate.
_SNORM16: Final = 32767.0
# Sign bit of a 16-bit two's complement code, and the code range (2^15, 2^16).
_SIGN16: Final = 32768
_RANGE16: Final = 65536
# snorm15 scale / sign / range for 15-bit v coordinate in `pack_tangent` (bit 31 = handedness).
_SNORM15: Final = 16383.0
_SIGN15: Final = 16384
_RANGE15: Final = 32768
# Disjoint sentinel for a zero vector (snorm16 never produces -32768 = 0x8000 for x in [-1, 1]).
PACKED_ZERO: Final = 0x80008000
_ZERO_LO16: Final = 0x8000
_HANDEDNESS_BIT: Final = 0x80000000
# Default UV affine range (u_center, v_center, u_scale, v_scale) mapping int16 0 -> (0, 0).
DEFAULT_UV_RANGE: Final = (0.0, 0.0, 1.0 / _SNORM16, 1.0 / _SNORM16)


@wp.func
def _sign_not_zero(
  # In:
  v: wp.float32,
) -> wp.float32:
  """+1 for v >= 0, else -1 (the octahedral fold's sign)."""
  return wp.where(v >= 0.0, 1.0, -1.0)


@wp.func
def oct_encode(
  # In:
  d: wp.vec3,
) -> wp.vec2:
  """Unit direction -> octahedral coordinates in [-1, 1]²."""
  l1 = wp.abs(d[0]) + wp.abs(d[1]) + wp.abs(d[2])
  if l1 <= 0.0:
    return wp.vec2(0.0, 0.0)
  inv_l1 = 1.0 / l1
  u = d[0] * inv_l1
  v = d[1] * inv_l1
  if d[2] < 0.0:
    # Lower hemisphere: fold the octahedron's lower half over the square's corners.
    uu = (1.0 - wp.abs(v)) * _sign_not_zero(u)
    v = (1.0 - wp.abs(u)) * _sign_not_zero(v)
    u = uu
  return wp.vec2(u, v)


@wp.func
def oct_decode(
  # In:
  uv: wp.vec2,
) -> wp.vec3:
  """Octahedral coordinates in [-1, 1]² -> unit direction."""
  x = uv[0]
  y = uv[1]
  z = 1.0 - wp.abs(x) - wp.abs(y)
  if z < 0.0:
    xx = (1.0 - wp.abs(y)) * _sign_not_zero(x)
    y = (1.0 - wp.abs(x)) * _sign_not_zero(y)
    x = xx
  return wp.normalize(wp.vec3(x, y, z))


@wp.func
def _snorm16(
  # In:
  x: wp.float32,
) -> wp.uint32:
  """X in [-1, 1] as a 16-bit two's complement snorm (low 16 bits)."""
  return wp.uint32(wp.int32(wp.round(x * wp.static(_SNORM16))) & 0xFFFF)


@wp.func
def _from_snorm16(
  # In:
  bits: wp.uint32,
) -> wp.float32:
  """The value of a 16-bit snorm (sign-extended from bit 15)."""
  i = wp.int32(bits & wp.uint32(0xFFFF))
  if i >= wp.static(_SIGN16):
    i -= wp.static(_RANGE16)
  return wp.float32(i) * wp.static(1.0 / _SNORM16)


@wp.func
def pack_unit(
  # In:
  n: wp.vec3,
) -> wp.uint32:
  """A non-zero vector's direction as two snorm16 octahedral coordinates (u low, v high)."""
  uv = oct_encode(n)
  return _snorm16(uv[0]) | (_snorm16(uv[1]) << wp.uint32(16))


@wp.func
def unpack_unit(
  # In:
  packed: wp.uint32,
) -> wp.vec3:
  """The unit direction of `pack_unit`'s code."""
  return oct_decode(wp.vec2(_from_snorm16(packed), _from_snorm16(packed >> wp.uint32(16))))


@wp.func
def pack_unit_or_zero(
  # In:
  n: wp.vec3,
) -> wp.uint32:
  """Packs a unit direction (or `PACKED_ZERO` for a zero/degenerate normal)."""
  if wp.length_sq(n) <= 1.0e-24:
    return wp.uint32(0x8000) | (wp.uint32(0x8000) << wp.uint32(16))
  return pack_unit(n)


@wp.func
def unpack_unit_or_zero(
  # In:
  packed: wp.uint32,
) -> wp.vec3:
  """Unpacks a vertex normal from `pack_unit_or_zero` (`PACKED_ZERO` -> zero vector)."""
  if packed == (wp.uint32(0x8000) | (wp.uint32(0x8000) << wp.uint32(16))):
    return wp.vec3(0.0)
  return unpack_unit(packed)


@wp.func
def _snorm15(
  # In:
  x: wp.float32,
) -> wp.uint32:
  """X in [-1, 1] as a 15-bit two's complement snorm (low 15 bits)."""
  return wp.uint32(wp.int32(wp.round(x * wp.static(_SNORM15))) & 0x7FFF)


@wp.func
def _from_snorm15(
  # In:
  bits: wp.uint32,
) -> wp.float32:
  """The value of a 15-bit snorm (sign-extended from bit 14)."""
  i = wp.int32(bits & wp.uint32(0x7FFF))
  if i >= wp.static(_SIGN15):
    i -= wp.static(_RANGE15)
  return wp.float32(i) * wp.static(1.0 / _SNORM15)


@wp.func
def pack_tangent(
  # In:
  t: wp.vec4,
) -> wp.uint32:
  """Packs tangent `(tx, ty, tz, handedness)` into 32 bits: snorm16 u (bits 0..15), snorm15 v
  (bits 16..30), bit 31 = 1 when handedness < 0. Zero tangents encode `0x8000` in bits 0..15."""
  sign = wp.where(t[3] < 0.0, wp.uint32(1) << wp.uint32(31), wp.uint32(0))
  d = wp.vec3(t[0], t[1], t[2])
  if wp.length_sq(d) <= 1.0e-24:
    return wp.uint32(_ZERO_LO16) | sign
  uv = oct_encode(d)
  return _snorm16(uv[0]) | (_snorm15(uv[1]) << wp.uint32(16)) | sign


@wp.func
def unpack_tangent(
  # In:
  packed: wp.uint32,
) -> wp.vec4:
  """Unpacks `pack_tangent` into `(tx, ty, tz, handedness)` (zero direction if sentinel)."""
  w = wp.where((packed & (wp.uint32(1) << wp.uint32(31))) != wp.uint32(0), -1.0, 1.0)
  if (packed & wp.uint32(0xFFFF)) == wp.uint32(_ZERO_LO16):
    return wp.vec4(0.0, 0.0, 0.0, w)
  u = _from_snorm16(packed)
  v = _from_snorm15(packed >> wp.uint32(16))
  d = oct_decode(wp.vec2(u, v))
  return wp.vec4(d[0], d[1], d[2], w)


@wp.func(inline=True)
def unpack_uv(
  # In:
  q: wp.vec2s,
  uv_range: wp.vec4,
) -> wp.vec2:
  """Decodes a per-mesh affine int16 UV `q` via `(u_center, v_center, u_scale, v_scale)`."""
  return wp.vec2(wp.float32(q[0]) * uv_range[2] + uv_range[0], wp.float32(q[1]) * uv_range[3] + uv_range[1])


# --- Vectorized host packers (NumPy) -------------------------------------------------------------


# Minimum vector count to parallelize host octahedral packing across CPU threads.
_OCT_PARALLEL_MIN: Final = 65_536
_OCT_MAX_THREADS: Final = 8


def _oct_encode_f32(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Vectorized float32 octahedral encoding of `(N, 3)` vectors -> `(u, v, valid_mask)`."""
  x, y, z = d[:, 0], d[:, 1], d[:, 2]
  l1 = np.abs(x) + np.abs(y) + np.abs(z)
  valid = l1 > np.float32(1.0e-12)
  inv = np.where(valid, np.float32(1.0) / np.where(valid, l1, np.float32(1.0)), np.float32(0.0))
  u = x * inv
  v = y * inv
  neg = z < np.float32(0.0)
  if np.any(neg):
    un, vn = u[neg], v[neg]
    u[neg] = (np.float32(1.0) - np.abs(vn)) * np.where(un >= np.float32(0.0), np.float32(1.0), np.float32(-1.0))
    v[neg] = (np.float32(1.0) - np.abs(un)) * np.where(vn >= np.float32(0.0), np.float32(1.0), np.float32(-1.0))
  np.clip(u, np.float32(-1.0), np.float32(1.0), out=u)
  np.clip(v, np.float32(-1.0), np.float32(1.0), out=v)
  return u, v, valid


def _pack_normals_chunk(d: np.ndarray, out: np.ndarray) -> None:
  """Packs a `(K, 3)` float32 chunk of normals into preallocated `(K,)` uint32 `out`."""
  u, v, valid = _oct_encode_f32(d)
  qu = (np.rint(u * np.float32(_SNORM16)).astype(np.int32) & 0xFFFF).astype(np.uint32)
  qv = (np.rint(v * np.float32(_SNORM16)).astype(np.int32) & 0xFFFF).astype(np.uint32)
  np.copyto(out, np.where(valid, qu | (qv << np.uint32(16)), np.uint32(PACKED_ZERO)))


def pack_normals_host(normals: np.ndarray) -> np.ndarray:
  """Packs `(N, 3)` normals into `(N,)` uint32 octahedral codes (`PACKED_ZERO` for zero normals)."""
  d = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
  n = len(d)
  out = np.empty(n, dtype=np.uint32)
  if not n:
    return out
  threads = min(_OCT_MAX_THREADS, os.cpu_count() or 1)
  if n >= _OCT_PARALLEL_MIN and threads > 1:
    step = (n + threads - 1) // threads
    with concurrent.futures.ThreadPoolExecutor(threads) as pool:
      list(pool.map(lambda s: _pack_normals_chunk(d[s : s + step], out[s : s + step]), range(0, n, step)))
    return out
  _pack_normals_chunk(d, out)
  return out


def _pack_tangents_chunk(t: np.ndarray, out: np.ndarray) -> None:
  """Packs a `(K, 4)` float32 chunk of tangents into preallocated `(K,)` uint32 `out`."""
  u, v, valid = _oct_encode_f32(t[:, :3])
  qu = (np.rint(u * np.float32(_SNORM16)).astype(np.int32) & 0xFFFF).astype(np.uint32)
  qv = (np.rint(v * np.float32(_SNORM15)).astype(np.int32) & 0x7FFF).astype(np.uint32)
  sign = np.where(t[:, 3] < np.float32(0.0), np.uint32(_HANDEDNESS_BIT), np.uint32(0))
  packed = qu | (qv << np.uint32(16)) | sign
  zero = np.uint32(_ZERO_LO16) | sign
  np.copyto(out, np.where(valid, packed, zero))


def pack_tangents_host(tangents: np.ndarray) -> np.ndarray:
  """Packs `(N, 4)` tangents `(tx, ty, tz, handedness)` into `(N,)` uint32 (`pack_tangent`)."""
  t = np.asarray(tangents, dtype=np.float32).reshape(-1, 4)
  n = len(t)
  out = np.empty(n, dtype=np.uint32)
  if not n:
    return out
  threads = min(_OCT_MAX_THREADS, os.cpu_count() or 1)
  if n >= _OCT_PARALLEL_MIN and threads > 1:
    step = (n + threads - 1) // threads
    with concurrent.futures.ThreadPoolExecutor(threads) as pool:
      list(pool.map(lambda s: _pack_tangents_chunk(t[s : s + step], out[s : s + step]), range(0, n, step)))
    return out
  _pack_tangents_chunk(t, out)
  return out


def _encode_uv_segment(seg: np.ndarray, dst: np.ndarray) -> np.ndarray:
  """Encodes one `(K, 2)` float32 UV segment into int16 `dst`; returns `(4,)` float32 range."""
  lo = seg.min(axis=0)
  hi = seg.max(axis=0)
  if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
    safe = np.where(np.isfinite(seg), seg, np.float32(0.0))
    lo = safe.min(axis=0)
    hi = safe.max(axis=0)
  else:
    safe = seg
  lo64 = lo.astype(np.float64)
  hi64 = hi.astype(np.float64)
  center = 0.5 * (lo64 + hi64)
  half = np.maximum(0.5 * (hi64 - lo64), 1.0e-6)
  scale = half / _SNORM16
  inv_scale = (np.float64(_SNORM16) / half).astype(np.float32)
  c32 = center.astype(np.float32)
  encoded = np.rint(np.clip((safe - c32) * inv_scale, np.float32(-_SNORM16), np.float32(_SNORM16))).astype(np.int16)
  np.copyto(dst, encoded)
  return np.array([center[0], center[1], scale[0], scale[1]], dtype=np.float32)


def pack_uvs_host(
  uvs: np.ndarray,
  slices: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
  """Packs `(M, 2)` float UVs into `(M, 2)` int16 with per-slice affine `(u_center, v_center,
  u_scale, v_scale)` ranges (`(len(slices), 4)` float32).

  Overlapping slices (e.g. stretched mesh copies sharing a UV range) merge into one component so
  every shared texcoord is encoded once with a single consistent affine range.
  """
  pts = np.asarray(uvs, dtype=np.float32).reshape(-1, 2)
  m = len(pts)
  q = np.zeros((m, 2), dtype=np.int16)
  ranges = np.tile(np.array(DEFAULT_UV_RANGE, dtype=np.float32), (len(slices), 1))
  if not m:
    return q, ranges
  # Collect valid [start, end) intervals and merge overlaps into connected components.
  valid_intervals: list[tuple[int, int, int]] = []
  for idx, (adr, num) in enumerate(slices):
    if adr >= 0 and num > 0:
      start = min(max(adr, 0), m)
      end = min(start + num, m)
      if start < end:
        valid_intervals.append((start, end, idx))
  valid_intervals.sort()
  groups: list[tuple[int, int, list[int]]] = []
  for start, end, idx in valid_intervals:
    if groups and start < groups[-1][1]:
      g_start, g_end, g_ids = groups[-1]
      g_ids.append(idx)
      groups[-1] = (g_start, max(g_end, end), g_ids)
    else:
      groups.append((start, end, [idx]))
  if not groups:
    rng = _encode_uv_segment(pts, q)
    if len(ranges) > 0:
      ranges[:] = rng
    return q, ranges
  threads = min(_OCT_MAX_THREADS, os.cpu_count() or 1)
  if m >= _OCT_PARALLEL_MIN and len(groups) >= 4 and threads > 1:
    with concurrent.futures.ThreadPoolExecutor(threads) as pool:
      group_ranges = list(pool.map(lambda g: _encode_uv_segment(pts[g[0] : g[1]], q[g[0] : g[1]]), groups))
    for (_, _, g_ids), rng in zip(groups, group_ranges, strict=True):
      for idx in g_ids:
        ranges[idx] = rng
  else:
    for start, end, g_ids in groups:
      rng = _encode_uv_segment(pts[start:end], q[start:end])
      for idx in g_ids:
        ranges[idx] = rng
  return q, ranges
