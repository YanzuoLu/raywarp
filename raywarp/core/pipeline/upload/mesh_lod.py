"""Optional load-time mesh simplification (LOD) and spatial reordering (`SceneOptions.mesh_lod`).

Operates on host triangle meshes before GPU upload and BLAS build so USD, glTF, Newton, Isaac Lab,
MuJoCo, and `SceneBuilder` share one implementation with zero adapter duplication:
- Decimation (`ratio < 1.0`, `len(tris) >= min_triangles`): optional `fast-simplification` QEM with
  attribute-aware seam unification, exact `max_error` enforcement via collapse-prefix replay, and
  vectorized transfer of normals, UVs, second UVs, and vertex colors.
- Spatial & vertex-cache reordering (`reorder=True`): pure-NumPy 30-bit Morton Z-order triangle
  sorting by centroid followed by first-use vertex reordering for BVH and L2 locality.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Final, final

import numpy as np

from raywarp.core.pipeline.upload.options import MeshLod
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.tables import ORIGINAL_NORMALS, pack_original_normals
from raywarp.scene.model.tables import Meshes as HostMeshes
from raywarp.scene.model.types import Column, Rows

if TYPE_CHECKING:
  from shape_extensions import IntVar

_MIN_NORMAL_LEN: Final = 1.0e-12
_MORTON_BITS: Final = 1023.0


@final
@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class OptimizedMesh:
  """One optimized triangle mesh and its optional corner attributes."""

  points: Rows[np.float32, 3]
  tris: Rows[np.int32, 3]
  normals: Rows[np.float32, 3] | None = None
  normal_idx: Rows[np.int32, 3] | None = None
  uvs: Rows[np.float32, 2] | None = None
  uv_idx: Rows[np.int32, 3] | None = None
  uvs1: Rows[np.float32, 2] | None = None
  uv1_idx: Rows[np.int32, 3] | None = None
  colors: Rows[np.float32, 4] | None = None
  color_idx: Rows[np.int32, 3] | None = None
  tangents: Rows[np.float32, 4] | None = None
  tangent_idx: Rows[np.int32, 3] | None = None
  tangents1: Rows[np.float32, 4] | None = None
  tangent1_idx: Rows[np.int32, 3] | None = None
  originals: dict[str, tuple[Rows[np.float32, 3], Rows[np.int32, 3]]] = dataclasses.field(default_factory=dict)
  generated: Rows[np.float32, 3] | None = None
  generated_loss: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class LodMeshes:
  """An optimized scene and the source rows whose authored Generated could not be transferred."""

  scene: Scene
  generated_loss: dict[int, str]


def _expand_bits_10(v: np.ndarray[[int], np.dtype[np.uint32]]) -> np.ndarray[[int], np.dtype[np.uint32]]:
  """Spreads 10-bit integer coordinates into every 3rd bit of a 30-bit Morton code."""
  x = np.bitwise_and(v, 0x3FF)
  x = np.bitwise_and(np.bitwise_or(x, np.left_shift(x, 16)), 0x030000FF)
  x = np.bitwise_and(np.bitwise_or(x, np.left_shift(x, 8)), 0x0300F00F)
  x = np.bitwise_and(np.bitwise_or(x, np.left_shift(x, 4)), 0x030C30C3)
  return np.bitwise_and(np.bitwise_or(x, np.left_shift(x, 2)), 0x09249249).astype(np.uint32)


def _morton_order(points: Rows[np.float32, 3], tris: Rows[np.int32, 3]) -> Column[np.intp]:
  """30-bit Morton Z-order sort permutation over triangle centroids."""
  centroids = (points[tris[:, 0]] + points[tris[:, 1]] + points[tris[:, 2]]) * (1.0 / 3.0)
  lo = centroids.min(axis=0)
  span = np.maximum(centroids.max(axis=0) - lo, 1.0e-12)
  q = np.clip(((centroids - lo) / span) * _MORTON_BITS, 0.0, _MORTON_BITS).astype(np.uint32)
  code = np.bitwise_or(
    np.bitwise_or(np.left_shift(_expand_bits_10(q[:, 0]), 2), np.left_shift(_expand_bits_10(q[:, 1]), 1)),
    _expand_bits_10(q[:, 2]),
  )
  return np.argsort(code, kind="stable")


def _reorder_mesh(mesh: OptimizedMesh) -> OptimizedMesh:
  """Reorders triangles by 30-bit Morton centroid code and vertices in first-use fetch order."""
  if len(mesh.tris) <= 1:
    return mesh
  tri_order = _morton_order(mesh.points, mesh.tris)
  tris = np.ascontiguousarray(mesh.tris[tri_order], dtype=np.int32)
  n_idx = None if mesh.normal_idx is None else np.ascontiguousarray(mesh.normal_idx[tri_order], dtype=np.int32)
  u_idx = None if mesh.uv_idx is None else np.ascontiguousarray(mesh.uv_idx[tri_order], dtype=np.int32)
  u1_idx = None if mesh.uv1_idx is None else np.ascontiguousarray(mesh.uv1_idx[tri_order], dtype=np.int32)
  c_idx = None if mesh.color_idx is None else np.ascontiguousarray(mesh.color_idx[tri_order], dtype=np.int32)
  g_idx = None if mesh.tangent_idx is None else np.ascontiguousarray(mesh.tangent_idx[tri_order], dtype=np.int32)
  g1_idx = None if mesh.tangent1_idx is None else np.ascontiguousarray(mesh.tangent1_idx[tri_order], dtype=np.int32)

  # Compact & reorder vertices in first-appearance order along the Morton-sorted triangle stream.
  flat = tris.reshape(-1)
  _uniq, first = np.unique(flat, return_index=True)
  v_order = flat[np.sort(first)]
  inv = np.empty(len(mesh.points), dtype=np.int32)
  inv[v_order] = np.arange(len(v_order)).astype(np.int32)
  points = np.ascontiguousarray(mesh.points[v_order], dtype=np.float32)
  new_tris = np.ascontiguousarray(inv[tris], dtype=np.int32)

  def _remap_attr[W: IntVar](
    vals: Rows[np.float32, W] | None, idx: Rows[np.int32, 3] | None
  ) -> tuple[Rows[np.float32, W] | None, Rows[np.int32, 3] | None]:
    if vals is None or idx is None:
      return None, None
    if len(vals) == len(mesh.points) and np.array_equal(idx, tris):
      return np.ascontiguousarray(vals[v_order], dtype=np.float32), new_tris
    return vals, idx

  normals, n_idx = _remap_attr(mesh.normals, n_idx)
  uvs, u_idx = _remap_attr(mesh.uvs, u_idx)
  uvs1, u1_idx = _remap_attr(mesh.uvs1, u1_idx)
  colors, c_idx = _remap_attr(mesh.colors, c_idx)
  tangents, g_idx = _remap_attr(mesh.tangents, g_idx)
  tangents1, g1_idx = _remap_attr(mesh.tangents1, g1_idx)
  originals = {}
  for name, (values, index) in mesh.originals.items():
    v, i = _remap_attr(values, index[tri_order])
    assert v is not None and i is not None
    originals[name] = v, i
  return OptimizedMesh(
    points=points,
    tris=new_tris,
    normals=normals,
    normal_idx=n_idx,
    uvs=uvs,
    uv_idx=u_idx,
    uvs1=uvs1,
    uv1_idx=u1_idx,
    colors=colors,
    color_idx=c_idx,
    tangents=tangents,
    tangent_idx=g_idx,
    tangents1=tangents1,
    tangent1_idx=g1_idx,
    originals=originals,
    generated=mesh.generated[v_order] if mesh.generated is not None else None,
    generated_loss=mesh.generated_loss,
  )


def _unify_corners(mesh: OptimizedMesh) -> OptimizedMesh:
  """Expands split-corner attributes into 1:1 per-vertex pools so UV and hard-normal seams become
  topological borders preserved by QEM simplification."""
  tris = mesh.tris
  cols: list[np.ndarray[[int], np.dtype[np.int32]]] = [tris.reshape(-1)]
  # Original normals arrive as one row per corner. Equal values at a shared point do not
  # constitute a seam; canonicalize their bits before forming the corner keys.
  originals = {}
  for name, (values, index) in mesh.originals.items():
    _, first, inverse = np.unique(values.view(np.uint32), axis=0, return_index=True, return_inverse=True)
    originals[name] = values[first], inverse.reshape(-1)[index].astype(np.int32)
  attr_specs = (
    (mesh.normals, mesh.normal_idx),
    (mesh.uvs, mesh.uv_idx),
    (mesh.uvs1, mesh.uv1_idx),
    (mesh.colors, mesh.color_idx),
    (mesh.tangents, mesh.tangent_idx),
    (mesh.tangents1, mesh.tangent1_idx),
    *originals.values(),
  )
  all_shared = all(
    vals is None or (idx is not None and len(vals) == len(mesh.points) and np.array_equal(idx, tris))
    for vals, idx in attr_specs
  )
  if all_shared:
    return dataclasses.replace(mesh, originals=originals) if originals else mesh
  for vals, idx in attr_specs:
    if vals is not None and idx is not None:
      cols.append(idx.reshape(-1))
  keys = np.stack(cols, axis=1)
  uniq_keys, inv = np.unique(keys, axis=0, return_inverse=True)
  new_tris = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int32)
  points = np.ascontiguousarray(mesh.points[uniq_keys[:, 0]], dtype=np.float32)
  col_i = 1
  out_vals: list[np.ndarray | None] = []
  for vals, idx in attr_specs:
    if vals is not None and idx is not None:
      out_vals.append(np.ascontiguousarray(vals[uniq_keys[:, col_i]], dtype=np.float32))
      col_i += 1
    else:
      out_vals.append(None)
  normals, uvs, uvs1, colors, tangents, tangents1, *original_values = out_vals
  expanded = {}
  for name, values in zip(originals, original_values, strict=True):
    assert values is not None
    expanded[name] = values, new_tris
  return OptimizedMesh(
    points=points,
    tris=new_tris,
    normals=normals,
    normal_idx=new_tris if normals is not None else None,
    uvs=uvs,
    uv_idx=new_tris if uvs is not None else None,
    uvs1=uvs1,
    uv1_idx=new_tris if uvs1 is not None else None,
    colors=colors,
    color_idx=new_tris if colors is not None else None,
    tangents=tangents,
    tangent_idx=new_tris if tangents is not None else None,
    tangents1=tangents1,
    tangent1_idx=new_tris if tangents1 is not None else None,
    originals=expanded,
    generated=mesh.generated[uniq_keys[:, 0]] if mesh.generated is not None else None,
    generated_loss=mesh.generated_loss,
  )


def _transfer_attr(
  vals: np.ndarray[[int, int], np.dtype[np.float32]],
  idx_map: Column[np.int32],
  n_out: int,
  *,
  normalize: bool = False,
) -> np.ndarray[[int, int], np.dtype[np.float32]]:
  """Transfers a 1:1 per-vertex attribute pool across QEM collapses via `idx_map`."""
  width = vals.shape[1]
  acc = np.zeros((n_out, width), dtype=np.float64)
  cnt = np.zeros(n_out, dtype=np.float64)
  valid = (idx_map >= 0) & (idx_map < n_out)
  dst = idx_map[valid]
  np.add.at(acc, dst, vals[valid].astype(np.float64))
  np.add.at(cnt, dst, 1.0)
  if normalize:
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    out = np.where(norms > _MIN_NORMAL_LEN, acc / np.maximum(norms, _MIN_NORMAL_LEN), 0.0)
    return np.ascontiguousarray(out, dtype=np.float32)
  out = acc / np.maximum(cnt[:, None], 1.0)
  return np.ascontiguousarray(out, dtype=np.float32)


def _transfer_tangents(
  vals: np.ndarray[[int, int], np.dtype[np.float32]], idx_map: Column[np.int32], n_out: int
) -> np.ndarray[[int, int], np.dtype[np.float32]]:
  """`_transfer_attr` of a tangent pool (`MeshAttributes.tangents`): the tangents averaged, each
  bitangent sign that of the averaged signs (a row whose tangent averages to zero: none)."""
  out = _transfer_attr(vals, idx_map, n_out)
  sign = np.sign(out[:, 3])
  out[:, 3] = sign
  out[(sign == 0.0) | ~np.any(out[:, :3] != 0.0, axis=1)] = 0.0
  return out


def _transfer_generated(values: np.ndarray, idx_map: np.ndarray, n_out: int) -> tuple[np.ndarray | None, str | None]:
  """Copies each surviving group only when its members have identical source float32 bits."""
  source = np.flatnonzero((idx_map >= 0) & (idx_map < n_out))
  dest = idx_map[source]
  first = np.full(n_out, len(values), np.intp)
  np.minimum.at(first, dest, source)
  if np.any(first == len(values)):
    j = int(np.flatnonzero(first == len(values))[0])
    return None, f"output point {j} has no source in the accepted LOD mapping"
  bits = np.ascontiguousarray(values, dtype="<f4").view("<u4")
  conflicts = np.flatnonzero(np.any(bits[source] != bits[first[dest]], axis=1))
  if len(conflicts):
    k = int(conflicts[0])
    j, a, b = int(dest[k]), int(first[dest[k]]), int(source[k])
    return None, f"output point {j} joins source points {a} and {b} with different generated values"
  return values[first], None


def _decimate_mesh(mesh: OptimizedMesh, lod: MeshLod) -> OptimizedMesh:
  """Decimates `mesh` with `fast-simplification` respecting `lod.ratio` and `lod.max_error`."""
  try:
    import fast_simplification  # noqa: PLC0415  # optional `[meshopt]` extra
  except ImportError as exc:
    raise ImportError(
      "SceneOptions.mesh_lod with ratio < 1.0 requires 'fast-simplification' (install raywarp[meshopt])"
    ) from exc

  unified = _unify_corners(mesh)
  pts64 = np.ascontiguousarray(unified.points, dtype=np.float64)
  tris32 = np.ascontiguousarray(unified.tris, dtype=np.int32)
  reduction = 1.0 - lod.ratio
  _p, _t, collapses = fast_simplification.simplify(
    pts64,
    tris32,
    target_reduction=reduction,
    preserve_border=lod.preserve_border,
    return_collapses=True,
  )
  if len(collapses) == 0:
    return unified

  p_rep, t_rep, idx_map = fast_simplification.replay_simplification(pts64, tris32, collapses)
  if lod.max_error is not None:
    span = pts64.max(axis=0) - pts64.min(axis=0)
    diag = float(np.sqrt(float(np.dot(span, span))))
    tol = lod.max_error * max(diag, 1.0e-12)

    def _max_disp(p_cur: np.ndarray, m_cur: np.ndarray) -> float:
      valid = (m_cur >= 0) & (m_cur < len(p_cur))
      if not np.any(valid):
        return 0.0
      return float(np.linalg.norm(pts64[valid] - p_cur[m_cur[valid]], axis=1).max())

    if _max_disp(p_rep, idx_map) > tol:
      lo_k, hi_k = 0, len(collapses)
      best = (pts64, tris32, np.arange(len(pts64)).astype(np.int32))
      while lo_k < hi_k:
        mid = (lo_k + hi_k + 1) // 2
        pm, tm, mm = fast_simplification.replay_simplification(pts64, tris32, collapses[:mid])
        if _max_disp(pm, mm) <= tol:
          best = (pm, tm, mm)
          lo_k = mid
        else:
          hi_k = mid - 1
      p_rep, t_rep, idx_map = best

  t_out = np.ascontiguousarray(t_rep, dtype=np.int32).reshape(-1, 3)
  if len(t_out) == 0:
    return unified
  p_out = np.ascontiguousarray(p_rep, dtype=np.float32).reshape(-1, 3)
  n_out = len(p_out)
  map32 = np.asarray(idx_map, dtype=np.int32).reshape(-1)
  normals = None if unified.normals is None else _transfer_attr(unified.normals, map32, n_out, normalize=True)
  uvs = None if unified.uvs is None else _transfer_attr(unified.uvs, map32, n_out)
  uvs1 = None if unified.uvs1 is None else _transfer_attr(unified.uvs1, map32, n_out)
  colors = None if unified.colors is None else _transfer_attr(unified.colors, map32, n_out)
  tangents = None if unified.tangents is None else _transfer_tangents(unified.tangents, map32, n_out)
  tangents1 = None if unified.tangents1 is None else _transfer_tangents(unified.tangents1, map32, n_out)
  generated, generated_loss = (
    _transfer_generated(unified.generated, map32, n_out) if unified.generated is not None else (None, unified.generated_loss)
  )
  return OptimizedMesh(
    points=p_out,
    tris=t_out,
    normals=normals,
    normal_idx=t_out if normals is not None else None,
    uvs=uvs,
    uv_idx=t_out if uvs is not None else None,
    uvs1=uvs1,
    uv1_idx=t_out if uvs1 is not None else None,
    colors=colors,
    color_idx=t_out if colors is not None else None,
    tangents=tangents,
    tangent_idx=t_out if tangents is not None else None,
    tangents1=tangents1,
    tangent1_idx=t_out if tangents1 is not None else None,
    originals={name: (_transfer_attr(values, map32, n_out), t_out) for name, (values, _) in unified.originals.items()},
    generated=generated,
    generated_loss=generated_loss,
  )


def optimize_mesh(mesh: OptimizedMesh, lod: MeshLod) -> OptimizedMesh:
  """Simplifies (when `lod.ratio < 1.0` and `len(tris) >= lod.min_triangles`) and spatially
  reorders (`lod.reorder`) one triangle mesh."""
  out = mesh
  if lod.ratio < 1.0 and len(out.tris) >= lod.min_triangles:
    out = _decimate_mesh(out, lod)
  if lod.reorder:
    out = _reorder_mesh(out)
  return out


def _extract_host_mesh(hm: HostMeshes, h: int) -> OptimizedMesh:
  """Slices host mesh `h` out of the concatenated `HostMeshes` pools into an `OptimizedMesh`."""
  va, vn = int(hm.vert_adr[h]), int(hm.vert_num[h])
  ta, tn = int(hm.tri_adr[h]), int(hm.tri_num[h])
  na, nn = int(hm.normal_adr[h]), int(hm.normal_num[h])
  ua, un = int(hm.uv_adr[h]), int(hm.uv_num[h])
  u1a, u1n = int(hm.uv1_adr[h]), int(hm.uv1_num[h])
  ca, cn = int(hm.color_adr[h]), int(hm.color_num[h])
  ga, gn = int(hm.tangent_adr[h]), int(hm.tangent_num[h])
  g1a, g1n = int(hm.tangent1_adr[h]), int(hm.tangent1_num[h])
  view = hm.get(h)
  return OptimizedMesh(
    points=np.ascontiguousarray(hm.points[va : va + vn], dtype=np.float32),
    tris=np.ascontiguousarray(hm.tris[ta : ta + tn], dtype=np.int32),
    normals=np.ascontiguousarray(hm.normals[na : na + nn], dtype=np.float32) if nn > 0 else None,
    normal_idx=np.ascontiguousarray(hm.normal_idx[ta : ta + tn], dtype=np.int32) if nn > 0 else None,
    uvs=np.ascontiguousarray(hm.uvs[ua : ua + un], dtype=np.float32) if un > 0 else None,
    uv_idx=np.ascontiguousarray(hm.uv_idx[ta : ta + tn], dtype=np.int32) if un > 0 else None,
    uvs1=np.ascontiguousarray(hm.uvs[u1a : u1a + u1n], dtype=np.float32) if u1n > 0 else None,
    uv1_idx=np.ascontiguousarray(hm.uv1_idx[ta : ta + tn], dtype=np.int32) if u1n > 0 else None,
    colors=np.ascontiguousarray(hm.colors[ca : ca + cn], dtype=np.float32) if cn > 0 else None,
    color_idx=np.ascontiguousarray(hm.color_idx[ta : ta + tn], dtype=np.int32) if cn > 0 else None,
    tangents=np.ascontiguousarray(hm.tangents[ga : ga + gn], dtype=np.float32) if gn > 0 else None,
    tangent_idx=np.ascontiguousarray(hm.tangent_idx[ta : ta + tn], dtype=np.int32) if gn > 0 else None,
    tangents1=np.ascontiguousarray(hm.tangents[g1a : g1a + g1n], dtype=np.float32) if g1n > 0 else None,
    tangent1_idx=np.ascontiguousarray(hm.tangent1_idx[ta : ta + tn], dtype=np.int32) if g1n > 0 else None,
    originals={
      name: (values, getattr(view, f"{name}_idx")) for name in ORIGINAL_NORMALS if len(values := getattr(view, f"{name}s"))
    },
    generated=view.generated,
  )


def apply_mesh_lod(  # noqa: PLR0915  # rebuilds the mesh rows and their pools together
  scene: Scene, lod: MeshLod, report: LoadReport, *, skip: frozenset[int] = frozenset()
) -> LodMeshes:
  """Optimizes each mesh but the writable rows in `skip`, and retains each Generated conflict."""
  hm = scene.meshes
  nmesh = len(hm)
  if nmesh == 0:
    return LodMeshes(scene, {})

  pts_list: list[Rows[np.float32, 3]] = []
  tris_list: list[Rows[np.int32, 3]] = []
  nrm_list: list[Rows[np.float32, 3]] = []
  nidx_list: list[Rows[np.int32, 3]] = []
  uv_list: list[Rows[np.float32, 2]] = []
  uidx_list: list[Rows[np.int32, 3]] = []
  u1idx_list: list[Rows[np.int32, 3]] = []
  col_list: list[Rows[np.float32, 4]] = []
  cidx_list: list[Rows[np.int32, 3]] = []
  tan_list: list[Rows[np.float32, 4]] = []
  gidx_list: list[Rows[np.int32, 3]] = []
  g1idx_list: list[Rows[np.int32, 3]] = []
  originals = []
  generated_list = []
  generated_adr = np.full(nmesh, -1, np.int32)
  generated_loss: dict[int, str] = {}
  unchanged_sources: dict[tuple[int, int], int] = {}
  unchanged_points: dict[tuple[int, int], int] = {}
  generated_size = 0

  rows = np.zeros((nmesh, 16), dtype=np.int32)
  aabb = np.zeros((nmesh, 2, 3), dtype=np.float32)
  va = ta = na = ua = ca = ga = 0
  tris_before = tris_after = 0

  for h in range(nmesh):
    raw = _extract_host_mesh(hm, h)
    tris_before += len(raw.tris)
    opt = raw if h in skip else optimize_mesh(raw, lod)
    tris_after += len(opt.tris)

    nv, nt = len(opt.points), len(opt.tris)
    if opt.generated_loss is not None:
      generated_loss[h] = opt.generated_loss
    if opt.generated is not None and nv:
      source = int(hm.generated_adr[h]), nv
      if opt.generated is raw.generated and source in unchanged_sources:
        generated_adr[h] = unchanged_sources[source]
      else:
        generated_adr[h] = generated_size
        if opt.generated is raw.generated:
          unchanged_sources[source] = generated_size
        generated_list.append(opt.generated)
        generated_size += nv
    originals.append((nt, opt.originals))
    nn = 0 if opt.normals is None else len(opt.normals)
    nu = 0 if opt.uvs is None else len(opt.uvs)
    nu1 = 0 if opt.uvs1 is None else len(opt.uvs1)
    nc = 0 if opt.colors is None else len(opt.colors)
    ng = 0 if opt.tangents is None else len(opt.tangents)
    ng1 = 0 if opt.tangents1 is None else len(opt.tangents1)

    u1a = ua + nu
    point_span = int(hm.vert_adr[h]), nv
    if opt.points is raw.points and point_span in unchanged_points:
      vstart = unchanged_points[point_span]
    else:
      vstart = va
      if opt.points is raw.points:
        unchanged_points[point_span] = va
      pts_list.append(opt.points)
      va += nv
    rows[h] = (vstart, nv, ta, nt, na, nn, ua, nu, u1a, nu1, ca, nc, ga, ng, ga + ng, ng1)
    if nv > 0:
      aabb[h, 0] = opt.points.min(axis=0)
      aabb[h, 1] = opt.points.max(axis=0)

    tris_list.append(opt.tris)
    nidx_list.append(opt.normal_idx if opt.normal_idx is not None else np.full((nt, 3), -1, dtype=np.int32))
    uidx_list.append(opt.uv_idx if opt.uv_idx is not None else np.full((nt, 3), -1, dtype=np.int32))
    u1idx_list.append(opt.uv1_idx if opt.uv1_idx is not None else np.full((nt, 3), -1, dtype=np.int32))
    cidx_list.append(opt.color_idx if opt.color_idx is not None else np.full((nt, 3), -1, dtype=np.int32))
    gidx_list.append(opt.tangent_idx if opt.tangent_idx is not None else np.full((nt, 3), -1, dtype=np.int32))
    g1idx_list.append(opt.tangent1_idx if opt.tangent1_idx is not None else np.full((nt, 3), -1, dtype=np.int32))
    if opt.normals is not None:
      nrm_list.append(opt.normals)
    if opt.uvs is not None:
      uv_list.append(opt.uvs)
    if opt.uvs1 is not None:
      uv_list.append(opt.uvs1)
    if opt.colors is not None:
      col_list.append(opt.colors)
    tan_list.extend(t for t in (opt.tangents, opt.tangents1) if t is not None)

    ta += nt
    na += nn
    ua += nu + nu1
    ca += nc
    ga += ng + ng1

  report.count("gpu.mesh_lod.meshes", nmesh)
  report.count("gpu.mesh_lod.triangles_before", tris_before)
  report.count("gpu.mesh_lod.triangles_after", tris_after)

  col_names = (
    "vert_adr",
    "vert_num",
    "tri_adr",
    "tri_num",
    "normal_adr",
    "normal_num",
    "uv_adr",
    "uv_num",
    "uv1_adr",
    "uv1_num",
    "color_adr",
    "color_num",
    "tangent_adr",
    "tangent_num",
    "tangent1_adr",
    "tangent1_num",
  )
  new_meshes = HostMeshes.from_columns(
    {
      **{name: rows[:, i] for i, name in enumerate(col_names)},
      "aabb": aabb,
      "generated_adr": generated_adr,
      "generated_displaced": hm.generated_displaced,
      "generated": np.concatenate(generated_list) if generated_list else np.empty((0, 3), dtype="<f4"),
      "points": np.concatenate(pts_list) if pts_list else np.zeros((0, 3), dtype=np.float32),
      "tris": np.concatenate(tris_list) if tris_list else np.zeros((0, 3), dtype=np.int32),
      "normals": np.concatenate(nrm_list) if nrm_list else np.zeros((0, 3), dtype=np.float32),
      "normal_idx": np.concatenate(nidx_list) if nidx_list else np.zeros((0, 3), dtype=np.int32),
      "uvs": np.concatenate(uv_list) if uv_list else np.zeros((0, 2), dtype=np.float32),
      "uv_idx": np.concatenate(uidx_list) if uidx_list else np.zeros((0, 3), dtype=np.int32),
      "uv1_idx": np.concatenate(u1idx_list) if u1idx_list else np.zeros((0, 3), dtype=np.int32),
      "colors": np.concatenate(col_list) if col_list else np.zeros((0, 4), dtype=np.float32),
      "color_idx": np.concatenate(cidx_list) if cidx_list else np.zeros((0, 3), dtype=np.int32),
      "tangents": np.concatenate(tan_list) if tan_list else np.zeros((0, 4), dtype=np.float32),
      "tangent_idx": np.concatenate(gidx_list) if gidx_list else np.zeros((0, 3), dtype=np.int32),
      "tangent1_idx": np.concatenate(g1idx_list) if g1idx_list else np.zeros((0, 3), dtype=np.int32),
      **pack_original_normals(originals),
    }
  )
  new_meta = {k: v for k, v in scene.meta.items() if k not in ("morton_reordered", "mesh_digests", "mesh_radii")}
  return LodMeshes(dataclasses.replace(scene, meshes=new_meshes, meta=new_meta), generated_loss)
