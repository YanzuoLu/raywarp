"""Unit tests for 64k-tri spatial chunking and cache reordering (`raywarp.scene.build.chunk`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import raywarp as rw
from raywarp.scene.build.chunk import (
  DEFAULT_MAX_TRIS,
  aabb_volume,
  add_chunked_mesh,
  average_cache_miss_ratio,
  chunk_mesh,
  optimize_mesh_cache,
)
from raywarp.scene.build.mesh_pool import MeshAttributes


def _make_spread_out_mesh(n_clusters: int = 8, grid_n: int = 81) -> tuple[np.ndarray, np.ndarray, MeshAttributes, np.ndarray]:
  """Creates a >100k-tri mesh of spatially separated surface patches along a 3D diagonal."""
  # Each grid_n x grid_n patch has 2 * (grid_n - 1)^2 triangles -> 8 * 12,800 = 102,400 tris.
  all_pts: list[np.ndarray] = []
  all_tris: list[np.ndarray] = []
  all_norms: list[np.ndarray] = []
  all_uvs: list[np.ndarray] = []
  all_uv1: list[np.ndarray] = []
  all_cols: list[np.ndarray] = []
  all_parts: list[np.ndarray] = []

  v_offset = 0
  idx = np.arange(grid_n * grid_n).astype(np.int32).reshape(grid_n, grid_n)
  base_t0 = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:]], axis=2).reshape(-1, 3)
  base_t1 = np.stack([idx[:-1, :-1], idx[1:, 1:], idx[1:, :-1]], axis=2).reshape(-1, 3)
  base_tris = np.concatenate([base_t0, base_t1], axis=0)

  lin = np.linspace(0.0, 1.0, grid_n, dtype=np.float32)
  gx, gy = np.meshgrid(lin, lin)

  for c in range(n_clusters):
    origin = np.array([c * 12.0, c * 10.0, c * 8.0], dtype=np.float32)
    pts = np.stack([gx.ravel() + origin[0], gy.ravel() + origin[1], np.sin(gx.ravel() * 3.0) * 0.2 + origin[2]], axis=1)
    norms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(pts), 1))
    uvs = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)
    uv1 = np.stack([gx.ravel() * 0.5 + c * 0.1, gy.ravel() * 0.5], axis=1).astype(np.float32)
    cols = np.tile(np.array([[c / max(1, n_clusters - 1), 0.5, 1.0 - c / max(1, n_clusters - 1), 1.0]], np.float32), (len(pts), 1))
    all_pts.append(pts.astype(np.float32))
    all_tris.append(base_tris + v_offset)
    all_norms.append(norms)
    all_uvs.append(uvs)
    all_uv1.append(uv1)
    all_cols.append(cols)
    all_parts.append(np.full(len(base_tris), c % 3, dtype=np.int32))
    v_offset += len(pts)

  points = np.concatenate(all_pts, axis=0)
  tris = np.concatenate(all_tris, axis=0)
  attrs = MeshAttributes(
    normals=np.concatenate(all_norms, axis=0),
    uvs=np.concatenate(all_uvs, axis=0),
    uvs1=np.concatenate(all_uv1, axis=0),
    colors=np.concatenate(all_cols, axis=0),
  )
  tri_part = np.concatenate(all_parts, axis=0)
  return points, tris, attrs, tri_part


def _tri_signature(
  points: np.ndarray,
  tris: np.ndarray,
  attrs: MeshAttributes,
  tri_part: np.ndarray | None,
) -> np.ndarray:
  """Canonical row array of every triangle's vertices, attributes and part id."""
  p = points[tris].reshape(len(tris), 9)
  cols = [p]
  for val_key, idx_key in (("normals", "normal_idx"), ("uvs", "uv_idx"), ("uvs1", "uv1_idx"), ("colors", "color_idx")):
    vals = attrs.get(val_key)
    if vals is not None:
      idx = attrs.get(idx_key)
      c_idx = tris if idx is None else np.asarray(idx, dtype=np.int32)
      cols.append(np.asarray(vals, dtype=np.float32)[c_idx].reshape(len(tris), -1))
  if tri_part is not None:
    cols.append(tri_part.astype(np.float32)[:, None])
  flat = np.concatenate(cols, axis=1)
  # Lexicographically sort rows by raw float values for order-independent exact equality.
  order = np.lexsort(flat[:, :9].T[::-1])
  return flat[order]


def test_chunk_100k_tri_mesh_preserves_attributes_and_tightens_aabbs() -> None:
  points, tris, attrs, tri_part = _make_spread_out_mesh(n_clusters=8, grid_n=81)
  assert len(tris) == 102_400
  mono_vol = aabb_volume(points)

  chunks = chunk_mesh(points, tris, attrs, tri_part=tri_part, max_tris=DEFAULT_MAX_TRIS)
  assert len(chunks) == 2
  assert all(len(ch.tris) <= DEFAULT_MAX_TRIS for ch in chunks)
  assert sum(len(ch.tris) for ch in chunks) == len(tris)

  chunk_vol_sum = sum(ch.aabb_volume for ch in chunks)
  reduction = 1.0 - chunk_vol_sum / mono_vol
  assert reduction > 0.50, f"expected >50% AABB volume reduction, got {reduction:.1%}"

  # Tighter budget (16k tris -> 8 chunks) achieves even tighter AABBs.
  chunks_16k = chunk_mesh(points, tris, attrs, tri_part=tri_part, max_tris=16_384)
  assert len(chunks_16k) == 8
  assert all(len(ch.tris) <= 16_384 for ch in chunks_16k)
  reduction_16k = 1.0 - sum(ch.aabb_volume for ch in chunks_16k) / mono_vol
  assert reduction_16k > 0.90, f"expected >90% AABB volume reduction at 16k chunks, got {reduction_16k:.1%}"


def test_chunk_preserves_exact_geometry_normals_uvs_colors_and_materials() -> None:
  points, tris, attrs, tri_part = _make_spread_out_mesh(n_clusters=4, grid_n=12)
  chunks = chunk_mesh(points, tris, attrs, tri_part=tri_part, max_tris=300, optimize_cache=True)
  assert len(chunks) > 1
  assert all(len(ch.tris) <= 300 for ch in chunks)

  expected = _tri_signature(points, tris, attrs, tri_part)
  actual = np.concatenate([_tri_signature(ch.points, ch.tris, ch.attributes, ch.tri_part) for ch in chunks], axis=0)
  actual = actual[np.lexsort(actual[:, :9].T[::-1])]
  np.testing.assert_array_equal(actual, expected)


def test_vertex_welding_keeps_hard_edge_normals_and_uv_seams() -> None:
  # Two quads sharing edge x=1 with duplicated vertices, distinct hard normals and distinct UVs.
  points = np.array(
    [
      [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],  # quad 0 (+Z normal)
      [1, 0, 0], [1, 0, -1], [1, 1, -1], [1, 1, 0],  # quad 1 (+X normal, duplicate edge vertices!)
    ],
    dtype=np.float32,
  )
  tris = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
  normals = np.array([[0, 0, 1]] * 4 + [[1, 0, 0]] * 4, dtype=np.float32)
  uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]], dtype=np.float32)
  attrs = MeshAttributes(normals=normals, uvs=uvs)

  chunks = chunk_mesh(points, tris, attrs, max_tris=100, weld=True, optimize_cache=False)
  assert len(chunks) == 1
  ch = chunks[0]
  # 8 input positions weld down to 6 unique 3D positions!
  assert len(ch.points) == 6
  expected = _tri_signature(points, tris, attrs, None)
  actual = _tri_signature(ch.points, ch.tris, ch.attributes, None)
  np.testing.assert_array_equal(actual, expected)


def test_cache_optimization_improves_acmr_on_scrambled_mesh() -> None:
  # 40x40 grid with randomly shuffled triangles -> terrible vertex cache locality.
  n = 40
  gx, gy = np.meshgrid(np.linspace(0.0, 10.0, n, dtype=np.float32), np.linspace(0.0, 10.0, n, dtype=np.float32))
  pts = np.stack([gx.ravel(), gy.ravel(), np.zeros_like(gx.ravel())], axis=1).astype(np.float32)
  idx = np.arange(n * n).astype(np.int32).reshape(n, n)
  t0 = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:]], axis=2).reshape(-1, 3)
  t1 = np.stack([idx[:-1, :-1], idx[1:, 1:], idx[1:, :-1]], axis=2).reshape(-1, 3)
  tris = np.concatenate([t0, t1], axis=0)
  rng = np.random.default_rng(42)
  scrambled = tris[rng.permutation(len(tris))]

  acmr_before = average_cache_miss_ratio(scrambled, cache_size=16)
  opt_pts, opt_tris, _, _ = optimize_mesh_cache(pts, scrambled)
  acmr_after = average_cache_miss_ratio(opt_tris, cache_size=16)
  assert acmr_after < acmr_before * 0.6, f"ACMR did not drop enough: before={acmr_before:.3f}, after={acmr_after:.3f}"
  assert len(opt_pts) == len(pts) and len(opt_tris) == len(tris)


def test_add_chunked_mesh_builder_and_rayw_roundtrip(tmp_path: Path) -> None:
  points, tris, attrs, tri_part = _make_spread_out_mesh(n_clusters=4, grid_n=12)
  b = rw.SceneBuilder()
  mats = [
    b.add_material(rw.Material(base_color=(0.8, 0.2, 0.2), name="m0")),
    b.add_material(rw.Material(base_color=(0.2, 0.8, 0.2), name="m1")),
    b.add_material(rw.Material(base_color=(0.2, 0.2, 0.8), name="m2")),
  ]
  inst_ids = add_chunked_mesh(
    b, points, tris, attrs, materials=mats, tri_part=tri_part, max_tris=300, weld=True, path="/Scan"
  )
  assert len(inst_ids) >= 4
  out = tmp_path / "chunked.rayw"
  scene = b.build(out)
  assert len(scene.meshes.tris) == len(tris)
  assert scene.nmesh >= 4
  # Verify every mesh AABB in the built Scene is tight (much smaller than monolithic AABB).
  mono_vol = aabb_volume(points)
  mesh_vols = [
    float(np.prod(np.maximum(scene.meshes.aabb[i, 1] - scene.meshes.aabb[i, 0], 0.0))) for i in range(scene.nmesh)
  ]
  assert sum(mesh_vols) < mono_vol * 0.25


def test_chunk_mesh_edge_and_error_cases() -> None:
  assert chunk_mesh(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)) == []
  pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
  tri = np.array([[0, 1, 2]], np.int32)
  with pytest.raises(ValueError, match="max_tris"):
    chunk_mesh(pts, tri, max_tris=0)
  with pytest.raises(ValueError, match="NaN"):
    chunk_mesh(np.array([[np.nan, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), tri)
  with pytest.raises(ValueError, match="out of range"):
    chunk_mesh(pts, np.array([[0, 1, 5]], np.int32))
