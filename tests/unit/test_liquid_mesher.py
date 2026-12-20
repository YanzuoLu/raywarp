"""Tests for the pure-Warp GPU/CPU SPH/MPM liquid surface mesher (`raywarp.scene.liquid`)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import ShapeType
from raywarp.core.pipeline.gpu_scene.deformables import Deformables, to_deformable_part
from raywarp.scene import (
  Camera,
  InstanceKind,
  Light,
  LiquidMesher,
  LiquidMesherConfig,
  Material,
  SceneBuilder,
  add_liquid_mesh,
  water_material,
)
from raywarp.scene.model.types import MaterialId

CPU = wp.get_device("cpu")


def _sphere_particles(
  center: tuple[float, float, float] = (0.0, 0.0, 0.45),
  radius: float = 0.24,
  spacing: float = 0.055,
) -> np.ndarray:
  """Regular 3D lattice of SPH particles inside a sphere."""
  n_steps = max(round(2.0 * radius / spacing) + 1, 2)
  coords = np.linspace(-radius, radius, n_steps, dtype=np.float32)
  gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
  pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
  mask = np.sum(pts * pts, axis=1) <= radius * radius
  return np.ascontiguousarray(pts[mask] + np.asarray(center, dtype=np.float32), dtype=np.float32)


def _look_xform(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  """Camera-to-world (3, 4) transform looking from `eye` toward `target` (+Z up)."""
  e = np.asarray(eye, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  fwd = t - e
  fwd = fwd / math.sqrt(float(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right = right / math.sqrt(float(right[0] * right[0] + right[1] * right[1] + right[2] * right[2]))
  up = np.cross(right, fwd)
  m = np.zeros((3, 4), dtype=np.float32)
  m[:, 0] = right
  m[:, 1] = up
  m[:, 2] = -fwd
  m[:, 3] = e
  return m


def _tx(pos: tuple[float, float, float]) -> np.ndarray:
  """Translation-only (4, 4) transform."""
  m = np.eye(4, dtype=np.float32)
  m[:3, 3] = pos
  return m


@pytest.mark.parametrize("anisotropy", [False, True])
def test_liquid_mesher_watertight_outward_smooth_sphere(anisotropy: bool) -> None:
  """Extracting a sphere of SPH particles yields a watertight, genus-0, outward-wound mesh
  with smooth unit vertex normals closely matching the analytic sphere normals."""
  center = (0.0, 0.0, 0.45)
  pts = _sphere_particles(center=center, radius=0.24, spacing=0.055)
  cfg = LiquidMesherConfig(
    grid_min=(-0.45, -0.45, 0.0),
    grid_max=(0.45, 0.45, 0.9),
    voxel_size=0.04,
    particle_radius=0.055,
    anisotropy=anisotropy,
    smooth_passes=1,
  )
  mesher = LiquidMesher(cfg, device=CPU)
  dev_pts = wp.array(pts, dtype=wp.vec3, device=CPU)
  mesh = mesher.update(dev_pts)
  verts, tris, norms = mesh.to_numpy()

  assert len(verts) > 100 and len(tris) > 200
  assert np.isfinite(verts).all() and np.isfinite(norms).all()
  assert tris.min() >= 0 and tris.max() < len(verts)

  # Watertight 2-manifold: every undirected edge is shared by exactly 2 triangles.
  edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
  edges_sorted = np.sort(edges, axis=1)
  unique_edges, counts = np.unique(edges_sorted, axis=0, return_counts=True)
  assert (counts == 2).all(), f"Non-watertight mesh: edge multiplicity histogram {np.unique(counts, return_counts=True)}"
  # Genus-0 closed sphere: Euler characteristic V - E + F = 2.
  assert len(verts) - len(unique_edges) + len(tris) == 2

  # Outward CCW face winding & smooth unit vertex normals.
  c = np.asarray(center, dtype=np.float32)
  tri_p = verts[tris]
  face_n = np.cross(tri_p[:, 1] - tri_p[:, 0], tri_p[:, 2] - tri_p[:, 0])
  centroids = tri_p.mean(axis=1) - c
  assert (np.sum(face_n * centroids, axis=1) > 0.0).all()

  n_len = np.linalg.norm(norms, axis=1)
  np.testing.assert_allclose(n_len, 1.0, atol=1.0e-4)
  radial = verts - c
  radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1.0e-8)
  assert float(np.sum(norms * radial, axis=1).mean()) > 0.99


def test_liquid_mesher_zero_d2h_sync_and_buffer_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
  """Steady-state `update()` performs zero D2H host syncs, zero buffer reallocations, and clears
  unused tail triangles to degenerate `(0, 0, 0)` on device."""
  pts0 = _sphere_particles(center=(0.0, 0.0, 0.45), radius=0.20, spacing=0.06)
  pts1 = _sphere_particles(center=(0.05, 0.0, 0.45), radius=0.16, spacing=0.06)
  cfg = LiquidMesherConfig(
    grid_min=(-0.45, -0.45, 0.0),
    grid_max=(0.45, 0.45, 0.9),
    voxel_size=0.045,
    particle_radius=0.06,
    anisotropy=True,
    clear_tail=True,
  )
  mesher = LiquidMesher(cfg, device=CPU)
  dev_pts0 = wp.array(pts0, dtype=wp.vec3, device=CPU)
  dev_pts1 = wp.array(pts1, dtype=wp.vec3, device=CPU)
  dev_rad = wp.full(len(pts1), 0.055, dtype=float, device=CPU)

  m0 = mesher.update(dev_pts0)
  ptrs = (m0.vertices.ptr, m0.normals.ptr, m0.triangles.ptr, m0.vertex_count.ptr, m0.triangle_count.ptr)

  def _forbid(*_a, **_kw):
    raise AssertionError("steady-state LiquidMesher.update() must not perform D2H host sync")

  monkeypatch.setattr(wp.array, "numpy", _forbid)
  monkeypatch.setattr(wp, "synchronize", _forbid)
  monkeypatch.setattr(wp, "synchronize_device", _forbid)
  monkeypatch.setattr(wp, "synchronize_stream", _forbid)

  m1 = mesher.update(dev_pts1, dev_rad)
  assert (m1.vertices.ptr, m1.normals.ptr, m1.triangles.ptr, m1.vertex_count.ptr, m1.triangle_count.ptr) == ptrs

  monkeypatch.undo()
  nt1 = int(m1.triangle_count.numpy()[0])
  assert 0 < nt1 < mesher.max_triangles
  tail = m1.triangles.numpy()[nt1:]
  assert (tail == 0).all()


def test_liquid_mesher_batched_multi_world() -> None:
  """`update_batched()` extracts distinct watertight droplets across `B=2` worlds with zero sync."""
  pts_a = _sphere_particles(center=(-0.15, 0.0, 0.45), radius=0.16, spacing=0.06)
  pts_b = _sphere_particles(center=(0.15, 0.0, 0.45), radius=0.16, spacing=0.06)
  n = min(len(pts_a), len(pts_b))
  batched = np.stack([pts_a[:n], pts_b[:n]], axis=0)

  cfg = LiquidMesherConfig(
    grid_min=(-0.45, -0.35, 0.1),
    grid_max=(0.45, 0.35, 0.8),
    voxel_size=0.045,
    particle_radius=0.06,
    anisotropy=False,
    smooth_passes=1,
  )
  mesher = LiquidMesher(cfg, device=CPU)
  dev_batched = wp.array(batched, dtype=wp.vec3, device=CPU)
  out = mesher.update_batched(dev_batched)

  vc = out.vertex_count.numpy()
  tc = out.triangle_count.numpy()
  assert vc[0] > 40 and vc[1] > 40 and tc[0] > 80 and tc[1] > 80
  mean_x0 = float(out.vertices.numpy()[0, : vc[0], 0].mean())
  mean_x1 = float(out.vertices.numpy()[1, : vc[1], 0].mean())
  assert mean_x0 < -0.10 and mean_x1 > 0.10


def test_wavefront_renders_refractive_sph_water_blob() -> None:
  """End-to-end WavefrontRenderer test: an SPH particle droplet meshes into a smooth watertight
  water blob (`transmission=1.0, ior=1.333`, 2-slot nested dielectric) and refracts cleanly."""
  pts = _sphere_particles(center=(0.0, 0.0, 0.45), radius=0.22, spacing=0.055)
  cfg = LiquidMesherConfig(
    grid_min=(-0.4, -0.4, 0.05),
    grid_max=(0.4, 0.4, 0.85),
    voxel_size=0.045,
    particle_radius=0.055,
    anisotropy=True,
    smooth_passes=1,
  )
  mesher = LiquidMesher(cfg, device=CPU)
  liquid_mesh = mesher.update(wp.array(pts, dtype=wp.vec3, device=CPU))

  def _render_variant(mode: str) -> dict[str, np.ndarray]:
    b = SceneBuilder()
    m_floor = b.add_material(Material(base_color=(0.75, 0.25, 0.15), specular_roughness=0.6))
    m_back = b.add_material(Material(base_color=(0.15, 0.75, 0.35), specular_roughness=0.5))
    b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(8.0, 8.0, 0.1), material=m_floor)
    # Bright green backdrop box behind the droplet so refraction/transmission is unambiguous.
    b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 1.2, 0.6)), size=(1.5, 0.1, 0.8), material=m_back)
    if mode == "water":
      add_liquid_mesh(b, liquid_mesh, material=water_material(ior=1.333, roughness=0.02), medium_priority=1)
    elif mode == "opaque":
      m_opaque = b.add_material(Material(base_color=(0.05, 0.05, 0.85), specular_roughness=0.3))
      add_liquid_mesh(b, liquid_mesh, material=m_opaque)
    b.add_light(Light.sun((0.25, 0.55, -0.85), illuminance=5.0, color=(1.0, 0.98, 0.95)))
    b.add_camera("main", Camera(xform=_look_xform((0.0, -1.6, 0.55), (0.0, 0.0, 0.45)), focal_length=28.0))
    sc = b.build()
    gpu = rw.upload(sc, device="cpu")
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("rgb", "hdr", "depth", "normal"),
      shadows=rw.settings.Shadows(enabled=True),
      gi=rw.settings.GI(enabled=False),
      performance=rw.settings.Performance(traversal="software"),
    )
    r = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=settings)
    try:
      f = r.render()
      return {k: getattr(f, k).numpy().copy() for k in ("hdr", "rgb", "depth", "normal")}
    finally:
      r.close()

  water = _render_variant("water")
  opaque = _render_variant("opaque")
  empty = _render_variant("empty")

  for k in ("hdr", "rgb", "depth", "normal"):
    assert np.isfinite(water[k]).all()

  # Center pixel hits the water droplet (closer depth than empty backdrop).
  cy, cx = 12, 16
  assert water["depth"][0, 0, cy, cx] < empty["depth"][0, 0, cy, cx] - 0.5
  # Water droplet is refractive/transmissive: differs from empty air (Fresnel specular glint +
  # Beer-Lambert tinting) and opaque blob, and transmits green energy from the backdrop.
  water_roi = water["hdr"][0, 0, 8:16, 12:20, :3]
  opaque_roi = opaque["hdr"][0, 0, 8:16, 12:20, :3]
  empty_roi = empty["hdr"][0, 0, 8:16, 12:20, :3]
  assert float(np.abs(water_roi - empty_roi).mean()) > 0.02
  assert float(np.abs(water_roi - empty_roi).max()) > 0.15
  assert float(np.abs(water_roi - opaque_roi).mean()) > 0.10
  # Green backdrop refracted through water produces stronger green channel than blue opaque blob.
  assert float(water_roi[..., 1].mean()) > float(opaque_roi[..., 1].mean()) + 0.1


def test_liquid_mesher_deformable_flex_integration() -> None:
  """`to_deformable_part` and `write_flex_vertices` feed extracted liquid meshes into Raywarp's
  `Deformables` (dim=3 closed surface) and render cleanly in `WavefrontRenderer`."""
  pts = _sphere_particles(center=(0.0, 0.0, 0.45), radius=0.20, spacing=0.06)
  cfg = LiquidMesherConfig(
    grid_min=(-0.4, -0.4, 0.05),
    grid_max=(0.4, 0.4, 0.85),
    voxel_size=0.05,
    particle_radius=0.06,
    anisotropy=False,
    smooth_passes=1,
  )
  mesher = LiquidMesher(cfg, device=CPU)
  mesh = mesher.update(wp.array(pts, dtype=wp.vec3, device=CPU))

  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.7))
  m_liquid = b.add_material(Material(base_color=(0.15, 0.65, 0.9), specular_roughness=0.05, specular_ior=1.333))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(8.0, 8.0, 0.1), material=m_floor)
  b.add_light(Light.sun((0.2, 0.55, -0.85), illuminance=4.0))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -1.6, 0.55), (0.0, 0.0, 0.45)), focal_length=28.0))
  gpu = rw.upload(b.build(), device="cpu")

  part, init_verts = to_deformable_part(mesh, material=MaterialId(m_liquid), rgba=(0.15, 0.65, 0.9, 1.0))
  flex_vert = wp.array(init_verts[None], dtype=wp.vec3, device=CPU)
  gpu = dataclasses.replace(
    gpu,
    deformables=Deformables.create([part], init_verts, device=CPU),
    tables={**gpu.tables, "flex.vert": flex_vert},
    capabilities=dataclasses.replace(
      gpu.capabilities, shape_types=tuple(sorted({*gpu.capabilities.shape_types, int(ShapeType.FLEX)}))
    ),
  )

  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "depth"),
    shadows=rw.settings.Shadows(enabled=True),
    gi=rw.settings.GI(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  r = rw.Renderer(gpu, nworld=1, resolution=(24, 18), settings=settings)
  try:
    f0 = r.render()
    assert f0.hdr is not None
    hdr0 = f0.hdr.numpy()
    assert np.isfinite(hdr0).all()
    assert float(hdr0[0, 0, 9, 12, 2]) > float(hdr0[0, 0, 9, 12, 0])
    # Update flex vertices directly on device via write_flex_vertices (zero host sync).
    mesher.write_flex_vertices(flex_vert, worldid=0, vertadr=0, vertnum=len(init_verts))
    f1 = r.render()
    assert f1.hdr is not None
    assert np.isfinite(f1.hdr.numpy()).all()
  finally:
    r.close()
