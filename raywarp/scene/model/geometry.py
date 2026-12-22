"""Vectorised polygon-mesh helpers shared by adapters (numpy only, no Python loop per face)."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt

from raywarp.scene.model.tables import ORIGINAL_NORMALS
from raywarp.scene.model.types import Array, Column, Rows

if TYPE_CHECKING:
  from raywarp.scene.model.tables import Meshes as HostMeshes

# Corners of a triangle (faces of this many corners need no fan).
_TRIANGLE: Final = 3


def triangulate(
  counts: npt.ArrayLike,
  indices: npt.ArrayLike,
  holes: npt.ArrayLike | None = None,
  *,
  left_handed: bool = False,
) -> tuple[Rows[np.int64, 3], Rows[np.int64, 3], Column[np.int64]]:
  """Fan-triangulates polygons given as (face vertex counts, face vertex indices).

  Args:
    counts: (F,) vertices per face; faces with fewer than 3 are skipped.
    indices: (sum(counts),) vertex index of every face corner.
    holes: indices of faces to skip (USD holeIndices); as in Hydra, an index that names no face
      (negative or >= F) skips nothing.
    left_handed: reverse the winding (USD orientation = leftHanded) to counter-clockwise.

  Returns:
    (tris (T, 3) vertex indices, corners (T, 3) face-corner indices (for faceVarying data),
    tri_face (T,) source face of each triangle).
  """
  counts = np.asarray(counts, dtype=np.int64)
  indices = np.asarray(indices, dtype=np.int64)
  starts = np.zeros(len(counts), dtype=np.int64)
  if len(counts) > 1:
    np.cumsum(counts[:-1], out=starts[1:])
  ntri = np.maximum(counts - 2, 0)
  hole_ids = np.zeros(0, np.int64) if holes is None else np.asarray(holes, dtype=np.int64).reshape(-1)
  hole_ids = hole_ids[(hole_ids >= 0) & (hole_ids < len(counts))]  # a negative index must not wrap
  ntri[hole_ids] = 0
  if np.all(counts == _TRIANGLE) and not len(hole_ids):
    corners = np.arange(3 * len(counts)).astype(np.int64).reshape(-1, 3)
    tri_face = np.arange(len(counts)).astype(np.int64)
  else:
    tri_face = np.repeat(np.arange(len(counts)).astype(np.int64), ntri)
    first = np.cumsum(ntri) - ntri
    k = np.arange(len(tri_face)).astype(np.int64) - first[tri_face]
    base = starts[tri_face]
    corners = np.stack([base, base + k + 1, base + k + 2], axis=1)
  if left_handed:
    corners = corners[:, [0, 2, 1]]
  return indices[corners], corners, tri_face


# Welding tolerance relative to a point set's extent: float32 keeps ~6e-8 of relative precision, so
# seam copies of one authored position (computed apart, e.g. cos 0 vs cos 2 pi) land well within it,
# while distinct vertices of one mesh are never a millionth of its size apart in practice.
WELD_TOLERANCE: Final = 1e-6


def weld(points: Rows[np.float32, 3] | Rows[np.float64, 3]) -> tuple[Column[np.int64], Column[np.int64]]:
  """(representative, inverse): one source index per welded position and each point's welded index.

  Points are welded when they round to the same cell of `WELD_TOLERANCE` x the set's largest
  extent (exact equality would leave seams whose copies differ by rounding open).
  """
  p = np.asarray(points, np.float64)
  if not len(p):
    return np.zeros(0, np.int64), np.zeros(0, np.int64)
  origin = p.min(axis=0)
  extent = float(np.ptp(p, axis=0).max())
  keys = np.round((p - origin) / max(extent * WELD_TOLERANCE, 1e-12)).astype(np.int64)
  _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
  return first.astype(np.int64), inverse.reshape(-1).astype(np.int64)


def smooth_normals(
  points: Rows[np.float32, 3] | Rows[np.float64, 3], tris: Rows[np.int32, 3] | Rows[np.int64, 3]
) -> Rows[np.float32, 3]:
  """Area-weighted vertex normals (what Storm shows for subdivision meshes without normals)."""
  p = points.astype(np.float64)
  # Unnormalised face normals: their length is twice the triangle's area.
  fn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
  normals = np.zeros((len(points), 3), dtype=np.float64)
  flat = tris.reshape(-1)
  for axis in range(3):
    normals[:, axis] = np.bincount(flat, weights=np.repeat(fn[:, axis], 3), minlength=len(points))
  length = np.linalg.norm(normals, axis=1, keepdims=True)
  return (normals / np.maximum(length, 1e-20)).astype(np.float32)


def cone_mesh(
  radius: float, height: float, segments: int = 32
) -> tuple[Rows[np.float32, 3], Rows[np.int32, 3], Rows[np.float32, 3], Rows[np.int32, 3]]:
  """A closed cone along +Z centred at the origin (apex at +height/2), USD Cone's shape.

  Returns:
    (points, tris, normals, normal_idx): corner-indexed normals, smooth on the side, flat on the
    base.
  """
  angles = np.arange(segments) * (2.0 * math.pi / segments)
  ring = np.stack([radius * np.cos(angles), radius * np.sin(angles), np.full(segments, -0.5 * height)], axis=1)
  points = np.concatenate([ring, [[0.0, 0.0, 0.5 * height]], [[0.0, 0.0, -0.5 * height]]]).astype(np.float32)
  apex, centre = segments, segments + 1
  i = np.arange(segments)
  j = (i + 1) % segments
  side = np.stack([i, j, np.full(segments, apex)], axis=1)
  base = np.stack([j, i, np.full(segments, centre)], axis=1)
  slope = radius / max(height, 1e-12)
  side_normals = np.stack([np.cos(angles), np.sin(angles), np.full(segments, slope)], axis=1)
  side_normals /= np.linalg.norm(side_normals, axis=1, keepdims=True)
  normals = np.concatenate([side_normals, [[0.0, 0.0, -1.0]]]).astype(np.float32)
  # Apex corners take the normal halfway between their two ring normals.
  mid = np.stack([np.cos(angles + math.pi / segments), np.sin(angles + math.pi / segments), np.full(segments, slope)], axis=1)
  mid /= np.linalg.norm(mid, axis=1, keepdims=True)
  normals = np.concatenate([normals, mid.astype(np.float32)])
  side_idx = np.stack([i, j, segments + 1 + i], axis=1)
  base_idx = np.full((segments, 3), segments)
  tris = np.concatenate([side, base]).astype(np.int32)
  normal_idx = np.concatenate([side_idx, base_idx]).astype(np.int32)
  return points, tris, normals, normal_idx


def axis_rotation(axis: str) -> np.ndarray[[3, 3], np.dtype[np.float64]]:
  """Rotation mapping local +Z to the USD `axis` (a cyclic permutation, right-handed)."""
  if axis == "X":
    return np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
  if axis == "Y":
    return np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
  return np.eye(3)


# --- 30-bit Morton Z-order spatial triangle & first-use vertex reordering ------------------------

MORTON_MIN_TRIS: Final = 256
_MORTON_THREADS: Final = 16
_MAX_POOL_ROWS: Final = np.iinfo(np.int32).max


def _build_morton_lut() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Precomputed 10-bit -> 30-bit Morton bit-spread lookup tables for X, Y, Z axes."""
  lut_z: list[int] = []
  for v in range(1024):
    x = (v | (v << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    lut_z.append((x | (x << 2)) & 0x09249249)
  z = np.array(lut_z, dtype=np.uint32)
  return np.array([v << 2 for v in lut_z], dtype=np.uint32), np.array([v << 1 for v in lut_z], dtype=np.uint32), z


_MORTON_LUT_X, _MORTON_LUT_Y, _MORTON_LUT_Z = _build_morton_lut()


def _disjoint_slices(starts: Sequence[int], counts: Sequence[int]) -> set[int]:
  """Indices whose non-empty `[start, start + count)` ranges do not overlap any other entry."""
  items = [(s, s + c, idx) for idx, (s, c) in enumerate(zip(starts, counts, strict=True)) if c > 0]
  items.sort()
  ok = set(range(len(starts)))
  prev_end = -1
  prev_idx = -1
  for s, e, idx in items:
    if s < prev_end:
      ok.discard(idx)
      ok.discard(prev_idx)
    if e > prev_end:
      prev_end = e
      prev_idx = idx
  return ok


def _first_use_order(indices: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
  """`(order, inv)` permuting `[0, n)` into first-appearance order along `indices` (unreferenced
  entries follow at the tail so `n` stays unchanged)."""
  flat = indices.reshape(-1)
  idx_dtype = np.int32 if flat.size < _MAX_POOL_ROWS else np.int64
  first_idx = np.full(n, flat.size, dtype=idx_dtype)
  first_idx[flat[::-1]] = np.arange(flat.size).astype(idx_dtype)[::-1]
  order = np.argsort(first_idx, kind="quicksort")
  inv = np.empty(n, dtype=np.int32)
  inv[order] = np.arange(n).astype(np.int32)
  return order, inv


def _morton_tri_order(pts: np.ndarray, tri: np.ndarray) -> np.ndarray | None:
  """30-bit Morton Z-order sort permutation of triangle centroids (None if degenerate span)."""
  c = pts[tri[:, 0]].copy()
  c += pts[tri[:, 1]]
  c += pts[tri[:, 2]]
  lo = c.min(axis=0)
  span = c.max(axis=0) - lo
  if float(span.max()) <= 1.0e-12:
    return None
  scale = 1023.0 / np.maximum(span, 1.0e-12)
  q = np.clip((c - lo) * scale, 0.0, 1023.0).astype(np.uint32)
  code = _MORTON_LUT_X[q[:, 0]] | _MORTON_LUT_Y[q[:, 1]] | _MORTON_LUT_Z[q[:, 2]]
  return np.argsort(code, kind="quicksort")


def _reorder_attr_slice(
  pool: np.ndarray | None,
  idx_arr: np.ndarray | None,
  *,
  aa: int,
  an: int,
  ta: int,
  nt: int,
  tri_order: np.ndarray | None,
  tri_s: np.ndarray,
  new_tris: np.ndarray,
  v_order: np.ndarray,
  nv: int,
  exclusive: bool,
) -> None:
  """Permutes one corner-attribute slice along `tri_order` and first-use vertex order."""
  if pool is None or idx_arr is None or an <= 0:
    return
  a_idx = idx_arr[ta : ta + nt]
  if tri_order is not None:
    a_idx = a_idx[tri_order]
  if exclusive and an == nv and np.array_equal(a_idx, tri_s):
    pool[aa : aa + an] = pool[aa : aa + an][v_order]
    idx_arr[ta : ta + nt] = new_tris
    return
  if exclusive and int(a_idx.min()) >= 0 and int(a_idx.max()) < an:
    a_ord, a_inv = _first_use_order(a_idx, an)
    pool[aa : aa + an] = pool[aa : aa + an][a_ord]
    idx_arr[ta : ta + nt] = a_inv[a_idx]
    return
  idx_arr[ta : ta + nt] = a_idx


@dataclasses.dataclass(slots=True)
class _MortonWork:
  """Mutable host mesh pool slices and exclusivity sets for `morton_reorder_table`."""

  hm: HostMeshes
  points: np.ndarray
  tris: np.ndarray
  normals: np.ndarray | None
  normal_idx: np.ndarray | None
  uvs: np.ndarray | None
  uv_idx: np.ndarray | None
  uv1_idx: np.ndarray | None
  colors: np.ndarray | None
  color_idx: np.ndarray | None
  tangents: np.ndarray | None
  tangent_idx: np.ndarray | None
  tangent1_idx: np.ndarray | None
  generated: np.ndarray | None
  generated_adr: np.ndarray
  originals: dict[str, tuple[np.ndarray, np.ndarray, set[int]]]
  excl_n: set[int]
  excl_u0: set[int]
  excl_u1: set[int]
  excl_c: set[int]
  excl_g0: set[int]
  excl_g1: set[int]

  def reorder_mesh(self, m: int) -> None:
    """Reorders triangles and vertices of host mesh `m` in place in the copied buffers."""
    hm = self.hm
    va, nv = int(hm.vert_adr[m]), int(hm.vert_num[m])
    ta, nt = int(hm.tri_adr[m]), int(hm.tri_num[m])
    tri = self.tris[ta : ta + nt]
    if int(tri.min()) < 0 or int(tri.max()) >= nv:
      return
    pts = self.points[va : va + nv]
    tri_order = _morton_tri_order(pts, tri)
    tri_s = tri[tri_order] if tri_order is not None else tri
    v_order, inv = _first_use_order(tri_s, nv)
    self.points[va : va + nv] = pts[v_order]
    new_tris = inv[tri_s]
    self.tris[ta : ta + nt] = new_tris
    if self.generated is not None and (dest := int(self.generated_adr[m])) >= 0:
      src = int(hm.generated_adr[m])
      self.generated[dest : dest + nv] = hm.generated[src : src + nv][v_order]
    for pool, idx_arr, adr, num, excl in (
      (self.normals, self.normal_idx, int(hm.normal_adr[m]), int(hm.normal_num[m]), m in self.excl_n),
      (self.uvs, self.uv_idx, int(hm.uv_adr[m]), int(hm.uv_num[m]), m in self.excl_u0),
      (self.uvs, self.uv1_idx, int(hm.uv1_adr[m]), int(hm.uv1_num[m]), m in self.excl_u1),
      (self.colors, self.color_idx, int(hm.color_adr[m]), int(hm.color_num[m]), m in self.excl_c),
      (self.tangents, self.tangent_idx, int(hm.tangent_adr[m]), int(hm.tangent_num[m]), m in self.excl_g0),
      (self.tangents, self.tangent1_idx, int(hm.tangent1_adr[m]), int(hm.tangent1_num[m]), m in self.excl_g1),
      *(
        (values, indices, int(getattr(hm, f"{name}_adr")[m]), int(getattr(hm, f"{name}_num")[m]), m in exclusive)
        for name, (values, indices, exclusive) in self.originals.items()
      ),
    ):
      _reorder_attr_slice(
        pool,
        idx_arr,
        aa=adr,
        an=num,
        ta=ta,
        nt=nt,
        tri_order=tri_order,
        tri_s=tri_s,
        new_tris=new_tris,
        v_order=v_order,
        nv=nv,
        exclusive=excl,
      )


def morton_reorder_table(
  hm: HostMeshes, *, min_tris: int = MORTON_MIN_TRIS, skip: frozenset[int] = frozenset()
) -> tuple[HostMeshes, int]:
  """Bit-exact 30-bit Morton Z-order triangle and first-use vertex reordering on a host `Meshes`
  table for every mesh with at least `min_tris` triangles but the meshes `skip` (writable meshes
  keep their triangle order); returns `(table, reordered_count)`."""
  nmesh = len(hm)
  if nmesh == 0:
    return hm, 0
  tri_num = np.asarray(hm.tri_num, np.int64)
  vert_num = np.asarray(hm.vert_num, np.int64)
  tri_adr = np.asarray(hm.tri_adr, np.int64)
  vert_adr = np.asarray(hm.vert_adr, np.int64)
  disjoint_v = _disjoint_slices(vert_adr.tolist(), vert_num.tolist())
  disjoint_t = _disjoint_slices(tri_adr.tolist(), tri_num.tolist())
  candidates = [
    m
    for m in range(nmesh)
    if tri_num[m] >= min_tris and vert_num[m] > 0 and m in disjoint_v and m in disjoint_t and m not in skip
  ]
  if not candidates:
    return hm, 0

  n_num = np.asarray(hm.normal_num, np.int64)
  u0_num = np.asarray(hm.uv_num, np.int64)
  u1_num = np.asarray(hm.uv1_num, np.int64)
  c_num = np.asarray(hm.color_num, np.int64)
  g0_num = np.asarray(hm.tangent_num, np.int64)
  g1_num = np.asarray(hm.tangent1_num, np.int64)
  excl_tangent_all = _disjoint_slices(
    [*np.asarray(hm.tangent_adr, np.int64).tolist(), *np.asarray(hm.tangent1_adr, np.int64).tolist()],
    [*g0_num.tolist(), *g1_num.tolist()],
  )
  excl_uv_all = _disjoint_slices(
    [*np.asarray(hm.uv_adr, np.int64).tolist(), *np.asarray(hm.uv1_adr, np.int64).tolist()],
    [*u0_num.tolist(), *u1_num.tolist()],
  )
  arrays: dict[str, Array] = {name: np.asarray(a) for name, a in hm.arrays().items()}
  has_n = any(n_num[m] > 0 for m in candidates)
  has_u0 = any(u0_num[m] > 0 for m in candidates)
  has_u1 = any(u1_num[m] > 0 for m in candidates)
  has_c = any(c_num[m] > 0 for m in candidates)
  has_g0 = any(g0_num[m] > 0 for m in candidates)
  has_g1 = any(g1_num[m] > 0 for m in candidates)
  originals = {}
  for name in ORIGINAL_NORMALS:
    counts = np.asarray(getattr(hm, f"{name}_num"), np.int64)
    if any(counts[m] > 0 for m in candidates):
      starts = np.asarray(getattr(hm, f"{name}_adr"), np.int64)
      originals[name] = (
        arrays[f"{name}s"].copy(), arrays[f"{name}_idx"].copy(), _disjoint_slices(starts.tolist(), counts.tolist())
      )

  generated_adr = np.array(hm.generated_adr, copy=True)
  generated = None
  if any(generated_adr[m] >= 0 for m in candidates):
    # A source shared by several rows cannot be permuted in place for just one of them.
    shared = _disjoint_slices(generated_adr.tolist(), np.where(generated_adr >= 0, vert_num, 0).tolist())
    tail = len(hm.generated)
    for m in candidates:
      if generated_adr[m] < 0 or m in shared:
        continue
      generated_adr[m] = tail
      tail += int(vert_num[m])
    generated = np.empty((tail, 3), dtype=hm.generated.dtype)
    generated[: len(hm.generated)] = hm.generated
    for m in candidates:
      # Keep the unpermuted values if the same existing index check also skips geometry.
      dest, src, n = int(generated_adr[m]), int(hm.generated_adr[m]), int(vert_num[m])
      if dest != src:
        generated[dest : dest + n] = hm.generated[src : src + n]

  work = _MortonWork(
    hm=hm,
    points=np.array(arrays["points"], dtype=np.float32, copy=True),
    tris=np.array(arrays["tris"], dtype=np.int32, copy=True),
    normals=np.array(arrays["normals"], dtype=np.float32, copy=True) if has_n else None,
    normal_idx=np.array(arrays["normal_idx"], dtype=np.int32, copy=True) if has_n else None,
    uvs=np.array(arrays["uvs"], dtype=np.float32, copy=True) if (has_u0 or has_u1) else None,
    uv_idx=np.array(arrays["uv_idx"], dtype=np.int32, copy=True) if has_u0 else None,
    uv1_idx=np.array(arrays["uv1_idx"], dtype=np.int32, copy=True) if has_u1 else None,
    colors=np.array(arrays["colors"], dtype=np.float32, copy=True) if has_c else None,
    color_idx=np.array(arrays["color_idx"], dtype=np.int32, copy=True) if has_c else None,
    tangents=np.array(arrays["tangents"], dtype=np.float32, copy=True) if (has_g0 or has_g1) else None,
    tangent_idx=np.array(arrays["tangent_idx"], dtype=np.int32, copy=True) if has_g0 else None,
    tangent1_idx=np.array(arrays["tangent1_idx"], dtype=np.int32, copy=True) if has_g1 else None,
    generated=generated,
    generated_adr=generated_adr,
    originals=originals,
    excl_n=_disjoint_slices(np.asarray(hm.normal_adr, np.int64).tolist(), n_num.tolist()),
    excl_u0={m for m in range(nmesh) if m in excl_uv_all},
    excl_u1={m for m in range(nmesh) if (m + nmesh) in excl_uv_all},
    excl_c=_disjoint_slices(np.asarray(hm.color_adr, np.int64).tolist(), c_num.tolist()),
    excl_g0={m for m in range(nmesh) if m in excl_tangent_all},
    excl_g1={m for m in range(nmesh) if (m + nmesh) in excl_tangent_all},
  )
  if len(candidates) >= 4 and int(tri_num[candidates].sum()) >= 10_000:
    with concurrent.futures.ThreadPoolExecutor(min(_MORTON_THREADS, len(candidates))) as pool:
      list(pool.map(work.reorder_mesh, candidates))
  else:
    for m in candidates:
      work.reorder_mesh(m)

  updates: dict[str, Array | None] = {
    "points": work.points,
    "tris": work.tris,
    "normals": work.normals,
    "normal_idx": work.normal_idx,
    "uvs": work.uvs,
    "uv_idx": work.uv_idx,
    "uv1_idx": work.uv1_idx,
    "colors": work.colors,
    "color_idx": work.color_idx,
    "tangents": work.tangents,
    "tangent_idx": work.tangent_idx,
    "tangent1_idx": work.tangent1_idx,
    "generated": work.generated,
    "generated_adr": work.generated_adr,
  }
  for k_name, val in updates.items():
    if val is not None:
      arrays[k_name] = val
  for name, (values, indices, _) in work.originals.items():
    arrays[f"{name}s"], arrays[f"{name}_idx"] = values, indices
  return type(hm).from_columns(arrays), len(candidates)
