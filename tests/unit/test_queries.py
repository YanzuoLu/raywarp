"""Focused tests for:
1. Batched GPU ray queries (`probe_rays`, `pick_pixel`, `sample_free_space` / `FreeSpace.sample`).
2. Distance mip-coverage cutout preservation for 1-SPP foliage (`surfaces.foliage_mip_coverage`).
"""

from __future__ import annotations

import math

import numpy as np

import raywarp as rw
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.trace.optix import thin_software
from raywarp.core.trace.queries import FreeSpace
from raywarp.scene import (
  AlphaMode,
  Camera,
  ColorSpace,
  InstanceKind,
  Light,
  Material,
  RaywarpExt,
  SceneBuilder,
)
from raywarp.scene.model.types import Slot, TextureRef


def _tx(pos: tuple[float, float, float]) -> np.ndarray:
  m = np.eye(4, dtype=np.float32)
  m[:3, 3] = pos
  return m


def _look_xform(pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  fwd = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
  fwd /= math.sqrt(float(np.dot(fwd, fwd)))
  up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
  if abs(float(np.dot(fwd, up_ref))) > 0.99:
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
  right = np.cross(fwd, up_ref)
  right /= math.sqrt(float(np.dot(right, right)))
  up = np.cross(right, fwd)
  xf = np.zeros((3, 4), dtype=np.float32)
  xf[:, :3] = np.stack([right, up, -fwd], axis=1)
  xf[:, 3] = pos
  return xf


def _triangle_box_scene(*, with_shared: bool) -> rw.scene.Scene:
  """Pure triangle (BOX) scene for testing multi-world ray queries with/without shared scenery."""
  b = SceneBuilder()
  m_gray = b.add_material(Material(base_color=(0.6, 0.6, 0.6), specular_roughness=0.5))
  m_red = b.add_material(Material(base_color=(0.8, 0.2, 0.2), specular_roughness=0.5))
  if with_shared:
    b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, -0.25)), size=(4.0, 4.0, 0.25), material=m_gray, path="floor")
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.4)), size=(0.3, 0.3, 0.3), material=m_red, path="actor")
  b.add_light(Light.point((1.5, -1.5, 3.0), intensity=15.0))
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  return b.build()


def test_batched_probe_rays_pick_pixel_and_free_space_zero_recompile() -> None:
  """`probe_rays`, `pick_pixel`, `sample_free_space`, and `FreeSpace.sample` reuse the active
  Wavefront thin tracer with zero recompiles, full multi-world isolation, and accurate clearance."""
  gpu = rw.upload(_triangle_box_scene(with_shared=True), device="cpu")
  pw = rw.PerWorld(pose=["actor"])
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth", "seg"),
    gi=rw.settings.GI(enabled=False),
    lighting=rw.settings.Lights(light_grid=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=2, resolution=(16, 16), per_world=pw, settings=cfg) as r:
    # World 0 actor at (-1.0, 0, 0.4), World 1 actor at (+1.0, 0, 0.4).
    actor_pos = r.per_world.columns("instance.pos", "actor")
    actor_pos.assign(np.array([[[-1.0, 0.0, 0.4]], [[1.0, 0.0, 0.4]]], dtype=np.float32))

    out = r.render()
    assert out.depth is not None and out.seg is not None
    depth = host_copy(out.depth)
    seg = host_copy(out.seg)

    # Warm thin-closest kernel once; subsequent queries must compile 0 new kernels.
    _ = r.probe_rays(origins=[[0.0, 0.0, 2.0]], directions=[[0.0, 0.0, -1.0]], world_ids=0)
    compiles_before = thin_software.software_thin_compile_count()

    # A. Batched probe_rays across both worlds + sky miss.
    origins = np.array(
      [
        [-1.0, 0.0, 2.0],  # world 0: hits actor top at z = 0.7 -> dist = 1.3
        [-1.0, 0.0, 2.0],  # world 1: misses actor, hits floor at z = 0.0 -> dist = 2.0
        [1.0, 0.0, 2.0],  # world 1: hits actor top at z = 0.7 -> dist = 1.3
        [0.0, 0.0, 2.0],  # world 0: shoots up -> miss
      ],
      dtype=np.float32,
    )
    directions = np.array(
      [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
      dtype=np.float32,
    )
    hits = r.probe_rays(origins, directions, world_ids=[0, 1, 1, 0])
    hit_b = host_copy(hits.hit)
    dist = host_copy(hits.dist)
    inst = host_copy(hits.instance_id)
    nrm = host_copy(hits.normal)
    assert hit_b.tolist() == [True, True, True, False]
    assert np.isclose(dist[0], 1.3, atol=1e-3)
    assert np.isclose(dist[1], 2.0, atol=1e-3)
    assert np.isclose(dist[2], 1.3, atol=1e-3)
    assert inst[0] == inst[2] and inst[0] != inst[1] and inst[3] == -1
    assert np.allclose(nrm[0], [0.0, 0.0, 1.0], atol=1e-3)

    # B. Batched pick_pixel matches rendered seg & depth across worlds.
    pxs = [4, 8, 12, 0]
    pys = [8, 8, 8, 0]
    wids = [0, 0, 1, 1]
    picks = r.pick_pixel(pxs, pys, camera="cam", world_ids=wids)
    p_hit = host_copy(picks.hit)
    p_inst = host_copy(picks.instance_id)
    for idx, (px, py, w) in enumerate(zip(pxs, pys, wids, strict=True)):
      expected_seg = int(seg[w, 0, py, px])
      if expected_seg == -1:
        assert not p_hit[idx]
        assert int(p_inst[idx]) == -1
      else:
        assert p_hit[idx]
        assert int(p_inst[idx]) == expected_seg
        assert float(depth[w, 0, py, px]) > 0.0

    # C. Batched sample_free_space & FreeSpace(r).sample.
    pts = np.array(
      [
        [-1.0, 0.0, 0.4],  # inside world-0 actor box (half-size 0.3)
        [-1.0, 0.0, 0.4],  # in world 1, actor is at +1.0 -> outside, 0.4m above floor!
        [0.0, 0.0, 2.5],  # open space
      ],
      dtype=np.float32,
    )
    fs_out = r.sample_free_space(pts, world_ids=[0, 1, 0], n_directions=32, clearance=0.35)
    assert host_copy(fs_out.inside).tolist() == [True, False, False]
    assert host_copy(fs_out.is_free).tolist() == [False, True, True]
    assert float(host_copy(fs_out.clearance)[0]) == 0.0
    assert 0.35 <= float(host_copy(fs_out.clearance)[1]) <= 0.45

    # FreeSpace helper with random bounds + deterministic seed.
    fs = FreeSpace(r)
    s1 = fs.sample(bounds=((-2.0, -2.0, 0.2), (2.0, 2.0, 2.0)), count=12, seed=7, world_ids=0, n_directions=16)
    s2 = r.free_space.sample(bounds=((-2.0, -2.0, 0.2), (2.0, 2.0, 2.0)), count=12, seed=7, world_ids=0, n_directions=16)
    assert np.array_equal(host_copy(s1.points), host_copy(s2.points))
    assert np.allclose(host_copy(s1.clearance), host_copy(s2.clearance), atol=1e-6)
    assert np.array_equal(host_copy(s1.inside), host_copy(s2.inside))

    # Zero thin-tracer recompiles across all query calls!
    assert thin_software.software_thin_compile_count() == compiles_before


def test_distance_mip_coverage_preserves_distant_cutout_and_keeps_zero_exact() -> None:
  """`surfaces.foliage_mip_coverage=0.0` preserves exact LOD-0 alpha cutout; `> 0.0` boosts coarse
  mip opacity at distance so fine 50%-coverage foliage doesn't vanish at 1 SPP."""
  # 64x64 checkerboard opacity map (50% opaque, 50% transparent -> coarse mips average 0.50).
  op_tex = np.zeros((64, 64, 4), dtype=np.uint8)
  yy, xx = np.indices((64, 64))
  on = ((xx + yy) % 2) == 0
  op_tex[on] = [255, 255, 255, 255]
  op_tex[~on] = [0, 0, 0, 255]

  b = SceneBuilder()
  tid = b.add_texture(op_tex, colorspace=ColorSpace.DATA)
  # Cutoff 0.55 > 0.50 mean mip alpha, so unboosted coarse mips drop out while Castaño boost
  # `0.50 * (1 + 0.25 * lod)` exceeds 0.55 for lod >= 0.4!
  m_leaf = b.add_material(
    Material(
      base_color=(0.3, 0.8, 0.3),
      ext=RaywarpExt(alpha_mode=AlphaMode.MASK, alpha_cutoff=0.55),
    ).with_texture(Slot.GEOMETRY_OPACITY, TextureRef(tid))
  )
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.0)), size=(2.0, 0.02, 2.0), material=m_leaf, path="foliage")
  b.add_light(Light.sun((0.0, 1.0, -0.5), illuminance=3.0))
  # Distant camera at y = -12m so dist * mip_coverage >> 1.
  b.add_camera("far", Camera(xform=_look_xform((0.0, -12.0, 0.0), (0.0, 0.0, 0.0)), focal_length=45.0))
  gpu = rw.upload(b.build(), device="cpu")

  cfg_lod0 = rw.RenderSettings(
    outputs=rw.Outputs.of("seg"),
    gi=rw.settings.GI(enabled=False),
    lighting=rw.settings.Lights(light_grid=False),
    surfaces=rw.settings.Surfaces(foliage_mip_coverage=0.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, resolution=(24, 24), settings=cfg_lod0) as r:
    seg_lod0_arr = r.render().seg
    assert seg_lod0_arr is not None
    seg_lod0 = host_copy(seg_lod0_arr)[0, 0]
    cov_lod0 = float(np.mean(seg_lod0 >= 0))

    r.update_settings(**{"surfaces.foliage_mip_coverage": 1.0})
    seg_mip_arr = r.render().seg
    assert seg_mip_arr is not None
    seg_mip = host_copy(seg_mip_arr)[0, 0]
    cov_mip = float(np.mean(seg_mip >= 0))

    # Both hit the foliage card; with Castaño mip-coverage boost at distance, coverage is preserved
    # (no dropout) and exceeds the noisy 1-SPP checkerboard hit rate.
    assert cov_lod0 > 0.0
    assert cov_mip >= cov_lod0
    assert cov_mip > 0.45

    # Returning to 0.0 restores bit-exact LOD-0 cutout!
    r.update_settings(**{"surfaces.foliage_mip_coverage": 0.0})
    seg_back_arr = r.render().seg
    assert seg_back_arr is not None
    seg_back = host_copy(seg_back_arr)[0, 0]
    assert np.array_equal(seg_back, seg_lod0)
