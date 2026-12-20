"""Unit and render tests for optional load-time mesh LOD & spatial cache reordering
(`SceneOptions.mesh_lod` / `rw.MeshLod`)."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.pipeline.upload.mesh_lod import OptimizedMesh, optimize_mesh


def _uv_sphere(nu: int = 32, nv: int = 24, radius: float = 0.6) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Builds a subdivided UV sphere mesh `(points, tris, normals, uvs)`."""
  phis = np.linspace(0.05 * math.pi, 0.95 * math.pi, nv, dtype=np.float32)
  thetas = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False, dtype=np.float32)
  tt, pp = np.meshgrid(thetas, phis)
  x = np.sin(pp) * np.cos(tt)
  y = np.sin(pp) * np.sin(tt)
  z = np.cos(pp)
  normals = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
  points = (normals * radius).astype(np.float32)
  u = (tt / (2.0 * math.pi)).reshape(-1)
  v = (pp / math.pi).reshape(-1)
  uvs = np.stack([u, v], axis=-1).astype(np.float32)
  tris = []
  for j in range(nv - 1):
    for i in range(nu):
      i1 = (i + 1) % nu
      a = j * nu + i
      b = j * nu + i1
      c = (j + 1) * nu + i1
      d = (j + 1) * nu + i
      tris.append((a, c, b))
      tris.append((a, d, c))
  return points, np.asarray(tris, dtype=np.int32), normals, uvs


def _acmr(tris: np.ndarray, fifo_size: int = 16) -> float:
  """Average Cache Miss Ratio (misses per triangle) on a `fifo_size`-entry vertex FIFO cache."""
  cache: list[int] = []
  misses = 0
  for tri in tris.tolist():
    for v in tri:
      if v not in cache:
        misses += 1
        cache.append(v)
        if len(cache) > fifo_size:
          cache.pop(0)
  return misses / max(len(tris), 1)


def test_mesh_lod_options_validation():
  """`MeshLod` and `SceneOptions.mesh_lod` validate all arguments cleanly."""
  lod = rw.MeshLod(ratio=0.5, max_error=0.01, min_triangles=64, preserve_border=True, reorder=True)
  opts = rw.SceneOptions(mesh_lod=lod)
  assert opts.mesh_lod is lod
  with pytest.raises(ValueError, match="ratio"):
    rw.MeshLod(ratio=0.0)
  with pytest.raises(ValueError, match="ratio"):
    rw.MeshLod(ratio=1.5)
  with pytest.raises(ValueError, match="max_error"):
    rw.MeshLod(max_error=0.0)
  with pytest.raises(ValueError, match="min_triangles"):
    rw.MeshLod(min_triangles=2)
  with pytest.raises(TypeError, match="mesh_lod"):
    rw.SceneOptions(mesh_lod="bad")  # pyrefly: ignore[bad-argument-type]


def test_morton_and_vertex_cache_reordering_improves_locality_without_deps(monkeypatch):
  """`MeshLod(ratio=1.0, reorder=True)` runs in pure NumPy without `fast_simplification`,
  sharply improves vertex-cache locality (ACMR) on shuffled meshes, and preserves triangle set."""
  monkeypatch.setitem(sys.modules, "fast_simplification", None)
  pts, tris, nrm, uvs = _uv_sphere(24, 18)
  rng = np.random.default_rng(7)
  shuffled_tris = tris[rng.permutation(len(tris))]
  acmr_before = _acmr(shuffled_tris)

  opt = optimize_mesh(
    OptimizedMesh(points=pts, tris=shuffled_tris, normals=nrm, normal_idx=shuffled_tris, uvs=uvs, uv_idx=shuffled_tris),
    rw.MeshLod(ratio=1.0, reorder=True),
  )
  acmr_after = _acmr(opt.tris)
  assert len(opt.tris) == len(tris)
  assert acmr_after < acmr_before * 0.75, f"expected ACMR reduction: {acmr_before:.3f} -> {acmr_after:.3f}"
  assert opt.normals is not None and opt.uvs is not None
  np.testing.assert_allclose(np.linalg.norm(opt.normals, axis=-1), 1.0, atol=1e-5)


def test_decimation_missing_dependency_raises_clear_import_error(monkeypatch):
  """`MeshLod(ratio < 1.0)` raises an actionable `ImportError` without `fast_simplification`."""
  monkeypatch.setitem(sys.modules, "fast_simplification", None)
  pts, tris, nrm, uvs = _uv_sphere(16, 12)
  with pytest.raises(ImportError, match="fast-simplification"):
    optimize_mesh(
      OptimizedMesh(points=pts, tris=tris, normals=nrm, normal_idx=tris, uvs=uvs, uv_idx=tris),
      rw.MeshLod(ratio=0.5, min_triangles=16),
    )


def test_decimation_preserves_attributes_respects_max_error_and_renders():
  """`SceneOptions(mesh_lod=MeshLod(...))` simplifies at the `rw.upload` boundary, preserves
  normals/UVs/colors/split seams, enforces `max_error`, and renders visually close to full res."""
  pytest.importorskip("fast_simplification")
  pts, tris, nrm, uvs = _uv_sphere(32, 24, radius=0.65)
  colors = np.concatenate([uvs, np.full((len(pts), 1), 0.5, np.float32), np.ones((len(pts), 1), np.float32)], axis=1)

  # 1. Verify ratio + attribute preservation + split-corner seam unification.
  # Create split UV indices on half the faces to exercise `_unify_corners`.
  uv_pool = np.concatenate([uvs, np.clip(1.0 - uvs, 0.0, 1.0)], axis=0)
  uv_idx = tris.copy()
  uv_idx[len(uv_idx) // 2 :] += len(pts)
  opt_50 = optimize_mesh(
    OptimizedMesh(
      points=pts,
      tris=tris,
      normals=nrm,
      normal_idx=tris,
      uvs=uv_pool,
      uv_idx=uv_idx,
      uvs1=uvs,
      uv1_idx=tris,
      colors=colors,
      color_idx=tris,
    ),
    rw.MeshLod(ratio=0.4, min_triangles=32, preserve_border=True, reorder=True),
  )
  assert len(opt_50.tris) < 0.65 * len(tris)
  assert opt_50.normals is not None and opt_50.uvs is not None and opt_50.uvs1 is not None and opt_50.colors is not None
  np.testing.assert_allclose(np.linalg.norm(opt_50.normals, axis=-1), 1.0, atol=1e-4)
  assert np.all((opt_50.uvs >= -1e-4) & (opt_50.uvs <= 1.0 + 1e-4))

  # 2. Verify `max_error` clamps aggressive reduction cleanly.
  opt_strict = optimize_mesh(
    OptimizedMesh(points=pts, tris=tris, normals=nrm, normal_idx=tris),
    rw.MeshLod(ratio=0.05, max_error=0.008, min_triangles=32),
  )
  opt_loose = optimize_mesh(
    OptimizedMesh(points=pts, tris=tris, normals=nrm, normal_idx=tris),
    rw.MeshLod(ratio=0.05, max_error=None, min_triangles=32),
  )
  assert len(opt_strict.tris) > len(opt_loose.tris)

  # 3. End-to-end `SceneBuilder -> rw.upload(options=SceneOptions(mesh_lod=...)) -> Renderer`.
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.75, 0.35, 0.25), specular_roughness=0.5))
  mid = b.add_mesh(pts, tris, normals=nrm, uvs=uvs)
  b.add_instance("mesh", mesh=mid, material=mat)
  # Small 12-tri mesh below min_triangles should NOT be decimated.
  box_pts = np.array(
    [[-0.2, -0.2, -0.2], [0.2, -0.2, -0.2], [0.2, 0.2, -0.2], [-0.2, 0.2, -0.2],
     [-0.2, -0.2, 0.2], [0.2, -0.2, 0.2], [0.2, 0.2, 0.2], [-0.2, 0.2, 0.2]],
    dtype=np.float32,
  )
  box_tris = np.array(
    [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
     [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7]],
    dtype=np.int32,
  )
  small_mid = b.add_mesh(box_pts, box_tris)
  xf = np.eye(4, dtype=np.float32)
  xf[:3, 3] = (1.0, 0.0, 0.0)
  b.add_instance("mesh", mesh=small_mid, material=mat, xform=xf)
  b.add_light(rw.Light.sun((0.3, 0.4, -1.0), illuminance=5.0))
  cam_xf = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, -2.5], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
  b.add_camera("main", rw.scene.Camera(xform=cam_xf, focal_length=24.0))
  sc = b.build()

  gpu_full = rw.upload(sc, device="cpu")
  gpu_lod = rw.upload(
    sc,
    device="cpu",
    options=rw.SceneOptions(mesh_lod=rw.MeshLod(ratio=0.35, max_error=0.03, min_triangles=64)),
  )
  assert len(gpu_lod.meshes.faces[0]) < 0.6 * len(gpu_full.meshes.faces[0])
  assert len(gpu_lod.meshes.faces[1]) == len(box_tris)  # below min_triangles: preserved
  assert gpu_lod.report.counts["gpu.mesh_lod.triangles_after"] < gpu_lod.report.counts["gpu.mesh_lod.triangles_before"]

  cfg = rw.RenderSettings(outputs=rw.Outputs.of("rgb", "depth"), gi=rw.settings.GI(enabled=False))
  with rw.Renderer(gpu_full, nworld=1, resolution=(32, 24), settings=cfg) as r_full:
    r_full.render()
    assert r_full.outputs.rgb is not None
    rgb_full = r_full.outputs.rgb.numpy()[0, 0, :, :, :3].astype(np.float32)
  with rw.Renderer(gpu_lod, nworld=1, resolution=(32, 24), settings=cfg) as r_lod:
    r_lod.render()
    assert r_lod.outputs.rgb is not None
    rgb_lod = r_lod.outputs.rgb.numpy()[0, 0, :, :, :3].astype(np.float32)
  assert rgb_full.mean() > 10.0 and rgb_lod.mean() > 10.0
  mae = float(np.abs(rgb_full - rgb_lod).mean())
  assert mae < 4.0, f"LOD render drifted too far from full-res: MAE={mae:.2f} / 255"


def test_mujoco_scene_options_mesh_lod():
  """`rw.integrations.mujoco.scene(..., options=SceneOptions(mesh_lod=...))` reduces mesh
  triangles and renders cleanly via the same core `optimize_mesh` path."""
  mujoco = pytest.importorskip("mujoco")
  mjw = pytest.importorskip("mujoco_warp")
  pytest.importorskip("fast_simplification")
  import raywarp.integrations.mujoco as rw_mj

  pts, tris, _nrm, _uvs = _uv_sphere(24, 16, radius=0.4)
  v_str = " ".join(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in pts.tolist())
  f_str = " ".join(f"{a} {b} {c}" for a, b, c in tris.tolist())
  xml = f"""
  <mujoco>
    <asset><mesh name="ball" vertex="{v_str}" face="{f_str}"/></asset>
    <worldbody>
      <light pos="0 -2 2" dir="0 1 -1"/>
      <geom type="mesh" mesh="ball" rgba="0.8 0.3 0.2 1"/>
      <camera name="cam" pos="0 -2 0" xyaxes="1 0 0 0 0 1" fovy="45"/>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)
  m = mjw.put_model(mjm)
  d = mjw.put_data(mjm, mjd, nworld=1)

  gpu_lod = rw_mj.scene(
    mjm, m, d, options=rw.SceneOptions(mesh_lod=rw.MeshLod(ratio=0.4, min_triangles=32))
  )
  assert len(gpu_lod.meshes.faces[0]) < 0.65 * len(tris)
  cfg = rw.RenderSettings(outputs=rw.Outputs.of("rgb"), gi=rw.settings.GI(enabled=False))
  with rw.Renderer(gpu_lod, nworld=1, resolution=(24, 24), settings=cfg) as r:
    r.render(d)
    assert r.outputs.rgb is not None
    rgb = r.outputs.rgb.numpy()[0, 0, :, :, :3]
    assert rgb.mean() > 5.0
