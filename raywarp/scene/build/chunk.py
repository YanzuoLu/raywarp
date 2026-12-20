"""Ingest-time 64k-triangle spatial chunking and vertex-cache / fetch reordering.

Splits monolithic static meshes (e.g. dense photogrammetry or CAD scans exceeding 65,536
triangles) by recursive longest-axis centroid median splits into compact, tight-AABB chunks. Each
chunk gets its own compacted vertex and corner-attribute pools, optional position welding (keeping
hard-edge normal / UV seams intact), and spatial Morton Z-order + first-use vertex-fetch reordering
for tighter BLAS AABBs, faster BVH builds, and better vertex cache locality.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, final

import numpy as np
import numpy.typing as npt

from raywarp.scene.build.mesh_pool import MeshAttributes
from raywarp.scene.model import geometry
from raywarp.scene.model.types import (
  NO_MATERIAL,
  NO_MESH,
  Array,
  Column,
  InstanceFlags,
  InstanceId,
  MaterialId,
  Rows,
)
from raywarp.scene.model.xform import XformLike

if TYPE_CHECKING:
  from raywarp.scene.build.builder import SceneBuilder

# Target triangle budget per spatial chunk (matching ClaudeView's 64k spatial chunks).
DEFAULT_MAX_TRIS: Final = 65_536
_RGB: Final = 3
_MAX_INT32: Final = 2**31 - 1

type _CornerPair = tuple[np.ndarray[[int, int], np.dtype[np.float32]] | None, Rows[np.int32, 3] | None]


def _build_morton_lut() -> tuple[Column[np.uint32], Column[np.uint32], Column[np.uint32]]:
  """10-bit -> 30-bit Morton bit-spread lookup tables for X, Y and Z."""
  v = np.arange(1024).astype(np.uint32)
  x = np.bitwise_and(np.bitwise_or(v, np.left_shift(v, 16)), 0x030000FF)
  x = np.bitwise_and(np.bitwise_or(x, np.left_shift(x, 8)), 0x0300F00F)
  x = np.bitwise_and(np.bitwise_or(x, np.left_shift(x, 4)), 0x030C30C3)
  z = np.bitwise_and(np.bitwise_or(x, np.left_shift(x, 2)), 0x09249249).astype(np.uint32)
  return np.left_shift(z, 2).astype(np.uint32), np.left_shift(z, 1).astype(np.uint32), z


_LUT_X, _LUT_Y, _LUT_Z = _build_morton_lut()


@final
@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class MeshChunk:
  """One spatially compact mesh chunk ready for `SceneBuilder.add_mesh` / `add_mesh_parts`.

  Attributes:
    points: (V, 3) float32 compacted vertex positions of this chunk.
    tris: (T, 3) int32 triangle vertex indices into `points`.
    attributes: compacted corner attributes (`MeshAttributes`) for this chunk.
    tri_part: optional (T,) int32 per-triangle material/part index (None when single-part).
    aabb: (2, 3) float32 tight axis-aligned bounding box `[min, max]` of `points`.
  """

  points: Rows[np.float32, 3]
  tris: Rows[np.int32, 3]
  attributes: MeshAttributes
  tri_part: Column[np.int32] | None
  aabb: np.ndarray[[2, 3], np.dtype[np.float32]]

  @property
  def aabb_volume(self) -> float:
    """Volume of this chunk's axis-aligned bounding box (0 for flat / empty chunks)."""
    ext = np.maximum(self.aabb[1].astype(np.float64) - self.aabb[0].astype(np.float64), 0.0)
    return float(ext[0] * ext[1] * ext[2])


def _aabb(points: Rows[np.float32, 3]) -> np.ndarray[[2, 3], np.dtype[np.float32]]:
  """Tight `(2, 3)` float32 `[min, max]` bounding box of `points`."""
  if not len(points):
    return np.zeros((2, 3), dtype=np.float32)
  return np.stack([points.min(axis=0), points.max(axis=0)], axis=0).astype(np.float32)


def _first_use_order(indices: Rows[np.int32, 3], n: int) -> tuple[Column[np.int64], Column[np.int32]]:
  """`(order, inv)` permuting `[0, n)` into first-appearance order along `indices`."""
  flat = indices.reshape(-1)
  idx_dtype: type[np.int32] | type[np.int64] = np.int32 if flat.size < _MAX_INT32 else np.int64
  first_idx = np.full(n, flat.size, dtype=idx_dtype)
  rev_positions = np.arange(flat.size).astype(idx_dtype)[::-1]
  first_idx[flat[::-1]] = rev_positions
  order = np.argsort(first_idx, kind="quicksort").astype(np.int64)
  inv = np.empty(n, dtype=np.int32)
  inv[order] = np.arange(n).astype(np.int32)
  return order, inv


def _morton_codes(points: Rows[np.float32, 3], tris: Rows[np.int32, 3]) -> Column[np.uint32] | None:
  """30-bit Morton Z-order codes of triangle centroids (None when spatial span is degenerate)."""
  c = points[tris[:, 0]].copy()
  c += points[tris[:, 1]]
  c += points[tris[:, 2]]
  lo = c.min(axis=0)
  span = c.max(axis=0) - lo
  if float(span.max()) <= 1.0e-12:
    return None
  scale = 1023.0 / np.maximum(span.astype(np.float64), 1.0e-12)
  q = np.clip((c.astype(np.float64) - lo.astype(np.float64)) * scale, 0.0, 1023.0).astype(np.uint32)
  return np.bitwise_or(np.bitwise_or(_LUT_X[q[:, 0]], _LUT_Y[q[:, 1]]), _LUT_Z[q[:, 2]]).astype(np.uint32)


def _normalize_attr(
  name: str,
  values: npt.ArrayLike | None,
  index: npt.ArrayLike | None,
  *,
  width: int,
  tris: Rows[np.int32, 3],
  npoint: int,
) -> _CornerPair:
  """Validates and normalizes one optional corner attribute into `(values (N, W), idx (T, 3))`."""
  if values is None:
    return None, None
  v = np.asarray(values, dtype=np.float32)
  if v.ndim > 1 and v.shape[-1] != width and not (name == "colors" and v.shape[-1] == _RGB):
    raise ValueError(f"chunk_mesh {name}: expected rows of {width} values, got shape {v.shape}")
  v = v.reshape(-1, v.shape[-1] if v.ndim > 1 else width)
  if name == "colors" and v.shape[1] == _RGB:
    v = np.concatenate([v, np.ones((len(v), 1), dtype=np.float32)], axis=1)
  v = np.ascontiguousarray(v.reshape(-1, width), dtype=np.float32)
  if v.size and not (bool(np.isfinite(v.min())) and bool(np.isfinite(v.max()))):
    raise ValueError(f"chunk_mesh {name}: NaN / inf values")
  if index is None:
    if len(v) != npoint:
      raise ValueError(f"chunk_mesh {name}: per-vertex attribute needs {npoint} rows, got {len(v)}")
    idx = tris.copy()
  else:
    idx = np.ascontiguousarray(index, dtype=np.int32).reshape(-1, 3)
    if idx.shape != tris.shape:
      raise ValueError(f"chunk_mesh {name}: corner indices shape {idx.shape} != {tris.shape}")
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= len(v)):
      raise ValueError(f"chunk_mesh {name}: corner index out of range [0, {len(v)})")
  return v, idx


def _compact_pool(
  values: np.ndarray[[int, int], np.dtype[np.float32]], idx: Rows[np.int32, 3]
) -> tuple[np.ndarray[[int, int], np.dtype[np.float32]], Rows[np.int32, 3]]:
  """Compacts `values` to only rows referenced by `idx` and remaps `idx` densely to `[0, V')`."""
  used, inv = np.unique(idx.reshape(-1), return_inverse=True)
  return np.ascontiguousarray(values[used], dtype=np.float32), inv.astype(np.int32).reshape(-1, 3)


def _split_spatial(centroids: Rows[np.float32, 3], max_tris: int) -> list[Column[np.int32]]:
  """Recursively median-splits triangle indices along the longest centroid axis until
  <= max_tris."""
  n = len(centroids)
  if n == 0:
    return []
  full = np.arange(n).astype(np.int32)
  if n <= max_tris:
    return [full]
  chunks: list[Column[np.int32]] = []
  stack: list[Column[np.int32]] = [full]
  while stack:
    idx = stack.pop()
    if len(idx) <= max_tris:
      chunks.append(idx)
      continue
    c = centroids[idx]
    span = c.max(axis=0) - c.min(axis=0)
    sx, sy, sz = float(span[0]), float(span[1]), float(span[2])
    axis = 0 if (sx >= sy and sx >= sz) else (1 if sy >= sz else 2)
    mid = len(idx) // 2
    part = np.argpartition(c[:, axis], mid)
    # Push right half first so LIFO pops left-to-right deterministically.
    stack.append(idx[part[mid:]])
    stack.append(idx[part[:mid]])
  return chunks


def optimize_mesh_cache(
  points: Rows[np.float32, 3],
  tris: Rows[np.int32, 3],
  *,
  attrs: dict[str, _CornerPair] | None = None,
  tri_part: Column[np.int32] | None = None,
) -> tuple[Rows[np.float32, 3], Rows[np.int32, 3], dict[str, _CornerPair], Column[np.int32] | None]:
  """Reorders triangles by `(tri_part, 30-bit Morton Z-order)` and vertices/attributes into
  first-use fetch order for GPU vertex-cache and BVH-build locality."""
  if not len(tris):
    return points, tris, {} if attrs is None else dict(attrs), tri_part
  codes = _morton_codes(points, tris)
  if tri_part is not None and codes is not None:
    keys = np.bitwise_or(np.left_shift(tri_part.astype(np.uint64), 32), codes.astype(np.uint64))
    tri_order = np.argsort(keys, kind="quicksort")
  elif tri_part is not None:
    tri_order = np.argsort(tri_part, kind="stable")
  elif codes is not None:
    tri_order = np.argsort(codes, kind="quicksort")
  else:
    tri_order = None

  t_ord = np.ascontiguousarray(tris[tri_order] if tri_order is not None else tris, dtype=np.int32)
  part_ord = None if tri_part is None else np.ascontiguousarray(tri_part[tri_order] if tri_order is not None else tri_part)
  v_order, v_inv = _first_use_order(t_ord, len(points))
  new_points = np.ascontiguousarray(points[v_order], dtype=np.float32)
  new_tris = np.ascontiguousarray(v_inv[t_ord], dtype=np.int32)

  new_attrs: dict[str, _CornerPair] = {}
  if attrs is not None:
    for name, (vals, idx) in attrs.items():
      if vals is None or idx is None:
        new_attrs[name] = (None, None)
        continue
      a_ord = idx[tri_order] if tri_order is not None else idx
      a_perm, a_inv = _first_use_order(a_ord, len(vals))
      new_attrs[name] = (
        np.ascontiguousarray(vals[a_perm], dtype=np.float32),
        np.ascontiguousarray(a_inv[a_ord], dtype=np.int32),
      )
  return new_points, new_tris, new_attrs, part_ord


def average_cache_miss_ratio(tris: npt.ArrayLike, *, cache_size: int = 16) -> float:
  """FIFO post-transform vertex cache miss ratio (ACMR = misses / triangles; lower is better).

  A perfectly coherent strip mesh approaches 0.5; an unindexed / random triangle soup is near 3.0.
  """
  if cache_size < 1:
    raise ValueError(f"cache_size must be >= 1, got {cache_size}")
  t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
  if not len(t):
    return 0.0
  # Last-seen timestamp per vertex: in the FIFO iff `seen_at[v] > clock - cache_size`.
  max_v = int(t.max()) + 1
  seen_at = np.full(max_v, -cache_size - 1, dtype=np.int64)
  clock = 0
  misses = 0
  for v in t.reshape(-1).tolist():
    if clock - int(seen_at[v]) >= cache_size:
      misses += 1
      seen_at[v] = clock
      clock += 1
  return misses / len(t)


def _validate_mesh_inputs(
  points: npt.ArrayLike, tris: npt.ArrayLike, tri_part: npt.ArrayLike | None
) -> tuple[Rows[np.float32, 3], Rows[np.int32, 3], Column[np.int32] | None]:
  """Validates `points`, `tris` and optional `tri_part` into contiguous float32 / int32 arrays."""
  p = np.ascontiguousarray(points, dtype=np.float32)
  if (p.ndim > 1 and p.shape[-1] != 3) or p.size % 3:
    raise ValueError(f"chunk_mesh points: expected (V, 3), got shape {p.shape}")
  p = p.reshape(-1, 3)
  if p.size and not (bool(np.isfinite(p.min())) and bool(np.isfinite(p.max()))):
    raise ValueError("chunk_mesh points: NaN / inf values")
  t = np.ascontiguousarray(tris, dtype=np.int32)
  if (t.ndim > 1 and t.shape[-1] != 3) or t.size % 3:
    raise ValueError(f"chunk_mesh tris: expected (T, 3), got shape {t.shape}")
  t = t.reshape(-1, 3)
  if t.size and (int(t.min()) < 0 or int(t.max()) >= len(p)):
    raise ValueError(f"chunk_mesh tris: vertex index out of range [0, {len(p)})")
  part = None
  if tri_part is not None:
    part = np.ascontiguousarray(tri_part, dtype=np.int32).reshape(-1)
    if len(part) != len(t):
      raise ValueError(f"chunk_mesh tri_part: length {len(part)} != triangle count {len(t)}")
  return p, t, part


def _build_chunk(
  points: Rows[np.float32, 3],
  tris: Rows[np.int32, 3],
  attrs: dict[str, _CornerPair],
  part: Column[np.int32] | None,
  tri_indices: Column[np.int32],
  *,
  optimize_cache: bool,
) -> MeshChunk:
  """Compacts and optionally cache-optimizes one triangle slice into a `MeshChunk`."""
  sub_tris = tris[tri_indices]
  c_points, c_tris = _compact_pool(points, sub_tris)
  c_part = None if part is None else np.ascontiguousarray(part[tri_indices], dtype=np.int32)
  c_attrs: dict[str, _CornerPair] = {}
  for val_name in ("normals", "uvs", "uvs1", "colors"):
    vals, idx = attrs[val_name]
    c_attrs[val_name] = (None, None) if (vals is None or idx is None) else _compact_pool(vals, idx[tri_indices])
  if optimize_cache:
    c_points, c_tris, c_attrs, c_part = optimize_mesh_cache(c_points, c_tris, attrs=c_attrs, tri_part=c_part)
  mesh_attrs = MeshAttributes()
  n_v, n_i = c_attrs["normals"]
  if n_v is not None and n_i is not None:
    mesh_attrs["normals"], mesh_attrs["normal_idx"] = n_v, n_i
  u_v, u_i = c_attrs["uvs"]
  if u_v is not None and u_i is not None:
    mesh_attrs["uvs"], mesh_attrs["uv_idx"] = u_v, u_i
  u1_v, u1_i = c_attrs["uvs1"]
  if u1_v is not None and u1_i is not None:
    mesh_attrs["uvs1"], mesh_attrs["uv1_idx"] = u1_v, u1_i
  col_v, col_i = c_attrs["colors"]
  if col_v is not None and col_i is not None:
    mesh_attrs["colors"], mesh_attrs["color_idx"] = col_v, col_i
  return MeshChunk(points=c_points, tris=c_tris, attributes=mesh_attrs, tri_part=c_part, aabb=_aabb(c_points))


def chunk_mesh(
  points: npt.ArrayLike,
  tris: npt.ArrayLike,
  attributes: MeshAttributes | None = None,
  *,
  tri_part: npt.ArrayLike | None = None,
  max_tris: int = DEFAULT_MAX_TRIS,
  weld: bool = False,
  optimize_cache: bool = True,
) -> list[MeshChunk]:
  """Splits a static triangle mesh into tight-AABB spatial chunks of at most `max_tris` triangles.

  Args:
    points: (V, 3) finite vertex positions.
    tris: (T, 3) triangle vertex indices.
    attributes: optional `MeshAttributes` (normals, uvs, uvs1, colors and their corner indices).
    tri_part: optional (T,) per-triangle part / material indices preserved per chunk.
    max_tris: maximum triangles per output chunk (default 65,536).
    weld: weld duplicate vertex positions within `geometry.WELD_TOLERANCE` before chunking
      (corner-indexed normals, UVs and colors keep their exact seams).
    optimize_cache: reorder each chunk's triangles by Morton Z-order (within material parts) and
      vertices/attributes into first-use fetch order.

  Returns:
    Compact `MeshChunk` list covering every input triangle exactly once (empty if `len(tris) == 0`).

  Raises:
    ValueError: for `max_tris < 1`, non-finite values, or out-of-range indices.
  """
  if max_tris < 1:
    raise ValueError(f"chunk_mesh: max_tris must be >= 1, got {max_tris}")
  p, t, part = _validate_mesh_inputs(points, tris, tri_part)
  if not len(t):
    return []
  a = MeshAttributes() if attributes is None else attributes
  attrs: dict[str, _CornerPair] = {
    "normals": _normalize_attr("normals", a.get("normals"), a.get("normal_idx"), width=3, tris=t, npoint=len(p)),
    "uvs": _normalize_attr("uvs", a.get("uvs"), a.get("uv_idx"), width=2, tris=t, npoint=len(p)),
    "uvs1": _normalize_attr("uvs1", a.get("uvs1"), a.get("uv1_idx"), width=2, tris=t, npoint=len(p)),
    "colors": _normalize_attr("colors", a.get("colors"), a.get("color_idx"), width=4, tris=t, npoint=len(p)),
  }
  if weld and len(p):
    rep, inv = geometry.weld(p)
    p = np.ascontiguousarray(p[rep], dtype=np.float32)
    t = np.ascontiguousarray(inv[t], dtype=np.int32)
  centroids = ((p[t[:, 0]] + p[t[:, 1]] + p[t[:, 2]]) * (1.0 / 3.0)).astype(np.float32)
  groups = _split_spatial(centroids, max_tris)
  return [_build_chunk(p, t, attrs, part, idx, optimize_cache=optimize_cache) for idx in groups]


def add_chunked_mesh(  # noqa: PLR0913  # mirrors SceneBuilder.add_mesh / add_instance options
  builder: SceneBuilder,
  points: npt.ArrayLike,
  tris: npt.ArrayLike,
  attributes: MeshAttributes | None = None,
  *,
  material: MaterialId = NO_MATERIAL,
  materials: Sequence[MaterialId] | None = None,
  tri_part: npt.ArrayLike | None = None,
  xform: XformLike = None,
  max_tris: int = DEFAULT_MAX_TRIS,
  weld: bool = False,
  optimize_cache: bool = True,
  flags: int = InstanceFlags.DEFAULT,
  path: str | None = None,
  body: str | None = None,
  label: str | None = None,
) -> list[InstanceId]:
  """Chunks a static mesh into <= `max_tris`-triangle BLAS chunks and adds them to `builder`.

  For single-material meshes, pass `material`. For multi-material meshes, pass `materials`
  (one `MaterialId` per part) together with `tri_part`. Returns the added `InstanceId` list.
  """
  if materials is not None and tri_part is None:
    raise ValueError("add_chunked_mesh: `materials` requires `tri_part`")
  chunks = chunk_mesh(points, tris, attributes, tri_part=tri_part, max_tris=max_tris, weld=weld, optimize_cache=optimize_cache)
  added: list[InstanceId] = []
  nparts = len(materials) if materials is not None else 1
  for ci, ch in enumerate(chunks):
    chunk_path = None if path is None else (path if len(chunks) == 1 else f"{path}/chunk_{ci}")
    if materials is not None and ch.tri_part is not None:
      mesh_ids = builder.add_mesh_parts(ch.points, ch.tris, tri_part=ch.tri_part, nparts=nparts, **ch.attributes)
      for part_idx, (mid, mat_id) in enumerate(zip(mesh_ids, materials, strict=True)):
        if mid == NO_MESH:
          continue
        part_path = None if chunk_path is None else f"{chunk_path}/part_{part_idx}"
        added.append(
          builder.add_instance(
            "mesh", mesh=mid, material=mat_id, xform=xform, flags=flags, path=part_path, body=body, label=label
          )
        )
    else:
      mid = builder.add_mesh(ch.points, ch.tris, **ch.attributes)
      added.append(
        builder.add_instance(
          "mesh", mesh=mid, material=material, xform=xform, flags=flags, path=chunk_path, body=body, label=label
        )
      )
  return added


def aabb_volume(points: Array) -> float:
  """Axis-aligned bounding box volume of a `(V, 3)` point set (0 if empty)."""
  p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
  if not len(p):
    return 0.0
  ext = np.maximum(p.max(axis=0) - p.min(axis=0), 0.0)
  return float(ext[0] * ext[1] * ext[2])
