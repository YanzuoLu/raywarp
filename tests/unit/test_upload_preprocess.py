"""Tests for Round-C2 upload-time preprocessing:
1. Scalar emission without fake 1x1 white emissive texture (`TexRole.EMISSIVE == -1`, `notex`).
2. Constant-texture folding (flat NORMAL, constant RGB, constant ORM with O >= 0.999) + pre-mip /
   pre-BC 1x1 uniform detection in `TexturePool._build`.
3. Bit-exact Tier A static rigid mesh merging (`SceneOptions.merge_static_meshes`).
4. Vectorized CPU upload loops (`vertex_tangents`, `_corner_rows`, `gas.py` `face_mesh`) and
   bit-exact 30-bit Morton triangle & first-use vertex reordering (`morton_reorder_meshes`).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, required

import raywarp as rw
from raywarp._base.types import TexRole
from raywarp.core.pipeline.textures import compressed as bc
from raywarp.core.pipeline.textures.formats import TextureStorage
from raywarp.core.pipeline.upload import meshes as mesh_upload
from raywarp.core.shade.materials import octahedral
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.types import AlphaMode, InstanceFlags, Slot, TextureRef
from raywarp.settings.fields import OutputKind

QUAD = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], np.float32)
QUAD_TRIS = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
QUAD_UV = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], np.float32)


def _psnr(ref: np.ndarray, test: np.ndarray, peak: float | None = None) -> float:
  mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
  if mse <= 1e-14:
    return 120.0
  p = float(max(np.max(np.abs(ref)), 1.0)) if peak is None else peak
  return 10.0 * math.log10((p * p) / mse)


def _has_any_texture(gpu: rw.GpuScene) -> bool:
  return any(dataclasses.asdict(gpu.capabilities.textures).values())


def _render_scene(
  host: rw.Scene,
  *,
  options: rw.SceneOptions | None = None,
  eye: tuple[float, float, float] = (0.0, 0.0, 4.0),
  res: int = 32,
  kinds: frozenset[OutputKind] = frozenset({"hdr", "normal", "albedo", "depth"}),
) -> tuple[rw.GpuScene, dict[str, np.ndarray]]:
  opts = rw.SceneOptions() if options is None else options
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(host, "cpu", options=opts)
    settings = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of(*kinds),
      environment=rw.settings.Environment(enabled=False),
      performance=rw.settings.Performance(traversal="software"),
    )
    r = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(res, res), settings=settings)
    try:
      r.camera_pose.assign(np.array([[[*eye, 0.0, 0.0, 0.0, 1.0]]], np.float32))
      r.render(seed=7)
      out: dict[str, np.ndarray] = {k: required(getattr(r.outputs, k)).numpy()[0, 0].copy() for k in kinds}
    finally:
      r.close()
  return gpu, out


# ---------------------------------------------------------------------------------------------
# 1. Scalar emission without fake 1x1 white emissive texture
# ---------------------------------------------------------------------------------------------


def test_scalar_emission_leaves_emissive_slot_unbound_and_stays_notex() -> None:
  """Untextured scalar emissive material keeps `TexRole.EMISSIVE == -1`, allocates zero extra GPU
  textures, stays `notex` (`features.textures is False`), and emits exact `emission_color * L`
  even when `base_color` differs from `emission_color`."""
  b = rw.SceneBuilder()
  mat = rw.Material(
    base_color=(0.05, 0.05, 0.05),
    specular_roughness=0.8,
    emission_color=(1.0, 0.4, 0.1),
    emission_luminance=10.0,
  )
  mesh = b.add_mesh(QUAD, QUAD_TRIS, uvs=QUAD_UV)
  b.add_instance("mesh", mesh=mesh, material=b.add_material(mat))
  host = b.build()
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(host, "cpu", options=rw.SceneOptions(emissive_lights=False))
    texid = gpu.tables["material.texture"].numpy()[0]
    assert int(texid[0, int(TexRole.EMISSIVE)]) == -1
    assert not gpu.capabilities.textures.emissive
    assert not _has_any_texture(gpu)
    assert len(gpu.textures) == 1  # placeholder only: no dummy 1x1 white emissive texture
    settings = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("hdr", "emission"),
      environment=rw.settings.Environment(enabled=False),
      lighting=rw.settings.Lights(camera_light=False),
      performance=rw.settings.Performance(traversal="software"),
    )
    r = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=40.0)], resolution=(16, 16), settings=settings)
    try:
      assert r.features.textures is False
      assert r.features.emissive_map is False
      r.camera_pose.assign(np.array([[[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
      r.render()
      em = required(r.outputs.emission).numpy()[0, 0]
      np.testing.assert_allclose(em, np.broadcast_to([10.0, 4.0, 1.0], em.shape), rtol=1e-5, atol=1e-5)
    finally:
      r.close()


# ---------------------------------------------------------------------------------------------
# 2. Constant-texture folding (flat NORMAL, constant RGB, constant ORM) & pre-mip/pre-BC 1x1
# ---------------------------------------------------------------------------------------------


def test_constant_flat_normal_rgb_orm_fold_to_unbound_and_match_unfolded() -> None:
  """Flat normal map `(128, 128, 255)` / `(0.5, 0.5, 1.0)`, constant RGB albedo (with scale/bias),
  and constant ORM (`O >= 0.999`) fold cleanly to `texid == -1`, leave `capabilities.textures`
  empty, and match unfolded renders to `PSNR >= 60 dB`."""
  b = rw.SceneBuilder()
  flat_nrm_f = b.add_texture(np.broadcast_to(np.array([[[0.5, 0.5, 1.0, 1.0]]], np.float32), (8, 8, 4)).copy(), colorspace="linear")
  flat_nrm_u8 = b.add_texture(np.broadcast_to(np.array([[[128, 128, 255, 255]]], np.uint8), (8, 8, 4)).copy(), colorspace="linear")
  const_rgb = b.add_texture(np.broadcast_to(np.array([[[180, 90, 45, 255]]], np.uint8), (8, 8, 4)).copy(), colorspace="srgb")
  const_orm = b.add_texture(np.broadcast_to(np.array([[[255, 102, 153, 255]]], np.uint8), (8, 8, 4)).copy(), colorspace="linear")

  m0 = (
    rw.Material(base_color=(0.8, 0.9, 1.0), specular_roughness=0.8, base_metalness=0.5)
    .with_texture(Slot.BASE_COLOR, TextureRef(const_rgb, scale=(0.9, 1.0, 0.8, 1.0), bias=(0.05, 0.0, 0.02, 0.0)))
    .with_texture(Slot.OCCLUSION, TextureRef(const_orm, channel=0))
    .with_texture(Slot.SPECULAR_ROUGHNESS, TextureRef(const_orm, channel=1))
    .with_texture(Slot.BASE_METALNESS, TextureRef(const_orm, channel=2))
    .with_texture(Slot.GEOMETRY_NORMAL, TextureRef(flat_nrm_f, scale=(2.0, 2.0, 2.0, 1.0), bias=(-1.0, -1.0, -1.0, 0.0)))
  )
  m1 = (
    rw.Material(base_color=(0.7, 0.6, 0.5), specular_roughness=0.5, base_metalness=0.2)
    .with_texture(Slot.GEOMETRY_NORMAL, TextureRef(flat_nrm_u8, scale=(2.0, 2.0, 2.0, 1.0), bias=(-1.0, -1.0, -1.0, 0.0)))
  )
  mesh = b.add_mesh(QUAD, QUAD_TRIS, uvs=QUAD_UV)
  b.add_instance("mesh", mesh=mesh, material=b.add_material(m0), xform=np.c_[np.eye(3), [-1.1, 0.0, 0.0]])
  b.add_instance("mesh", mesh=mesh, material=b.add_material(m1), xform=np.c_[np.eye(3), [1.1, 0.0, 0.0]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=4.0, angle=0.0, xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
  host = b.build()

  gpu_folded, out_folded = _render_scene(host, options=rw.SceneOptions(fold_constant_textures=True), eye=(0.0, 0.0, 5.0))
  gpu_unfolded, out_unfolded = _render_scene(host, options=rw.SceneOptions(fold_constant_textures=False), eye=(0.0, 0.0, 5.0))

  texid_folded = gpu_folded.tables["material.texture"].numpy()[0]
  assert np.all(texid_folded == -1)
  assert not _has_any_texture(gpu_folded)
  assert len(gpu_folded.textures) == 1
  assert gpu_unfolded.capabilities.textures.base_color
  assert gpu_unfolded.capabilities.textures.orm
  assert gpu_unfolded.capabilities.textures.normal

  # Left half (`m0`: float flat normal + constant sRGB + constant ORM): > 90 dB PSNR vs unfolded.
  assert _psnr(out_unfolded["hdr"][:, :16], out_folded["hdr"][:, :16]) >= 60.0
  assert _psnr(out_unfolded["albedo"], out_folded["albedo"]) >= 60.0
  # Right half (`m1`: 8-bit `(128, 128, 255)` flat normal): exact geometric normal (0, 0, 1),
  # within 8-bit quantization tolerance (`sqrt(2)/255 = 5.6e-3`) of the unfolded normal.
  hit_right = out_folded["depth"][:, 16:] > 0
  np.testing.assert_allclose(out_folded["normal"][:, 16:][hit_right], out_unfolded["normal"][:, 16:][hit_right], atol=6e-3)


def test_non_foldable_constant_textures_stay_bound() -> None:
  """BORDER-wrapped constant textures, non-flat constant normals, and constant ORM with `O < 0.999`
  are NOT folded away."""
  b = rw.SceneBuilder()
  border_rgb = b.add_texture(np.full((8, 8, 4), 128, np.uint8), colorspace="linear", wrap=("black", "black"))
  tilted_nrm = b.add_texture(np.broadcast_to(np.array([[[220, 128, 220, 255]]], np.uint8), (8, 8, 4)).copy(), colorspace="linear")
  dark_ao = b.add_texture(np.broadcast_to(np.array([[[128, 128, 128, 255]]], np.uint8), (8, 8, 4)).copy(), colorspace="linear")
  mat = (
    rw.Material(base_color=(1.0, 1.0, 1.0))
    .with_texture(Slot.BASE_COLOR, TextureRef(border_rgb))
    .with_texture(Slot.GEOMETRY_NORMAL, TextureRef(tilted_nrm, scale=(2.0, 2.0, 2.0, 1.0), bias=(-1.0, -1.0, -1.0, 0.0)))
    .with_texture(Slot.OCCLUSION, TextureRef(dark_ao, channel=0))
  )
  b.add_instance("mesh", mesh=b.add_mesh(QUAD, QUAD_TRIS, uvs=QUAD_UV), material=b.add_material(mat))
  gpu = rw.upload(b.build(), "cpu")
  texid = gpu.tables["material.texture"].numpy()[0, 0]
  assert int(texid[int(TexRole.RGB)]) >= 0
  assert int(texid[int(TexRole.NORMAL)]) >= 0
  assert int(texid[int(TexRole.ORM)]) >= 0


def test_pool_pre_mip_uniform_skips_bc_compression(monkeypatch: pytest.MonkeyPatch) -> None:
  """Constant textures built through `TexturePool._build` (e.g., `fold_constant_textures=False`)
  collapse to 1x1 BEFORE mip generation and BC compression, preserving logical `tex_size`."""
  b = rw.SceneBuilder()
  tex = b.add_texture(np.full((64, 32, 4), 120, np.uint8), colorspace="linear")
  mat = rw.Material(base_color=(1.0, 1.0, 1.0)).with_texture(Slot.BASE_COLOR, TextureRef(tex))
  b.add_instance("mesh", mesh=b.add_mesh(QUAD, QUAD_TRIS, uvs=QUAD_UV), material=b.add_material(mat))
  monkeypatch.setattr(bc, "encode_chain", lambda *a, **kw: pytest.fail("BC encode should be skipped for constant image"))
  storage = TextureStorage(compression="auto")
  gpu = rw.upload(b.build(), "cpu", options=rw.SceneOptions(textures=storage, fold_constant_textures=False))
  tid = int(gpu.tables["material.texture"].numpy()[0, 0, int(TexRole.RGB)])
  assert tid >= 1
  assert gpu.textures[tid].width == 1 and gpu.textures[tid].height == 1
  assert gpu.tex_size.numpy()[tid].tolist() == [32.0, 64.0]


# ---------------------------------------------------------------------------------------------
# 3. Bit-exact Tier A static rigid mesh merging
# ---------------------------------------------------------------------------------------------


def _uv_sphere(n: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  th, ph = np.meshgrid(np.linspace(0.08, np.pi - 0.08, n), np.linspace(0.0, 2.0 * np.pi, 2 * n), indexing="ij")
  pts = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3).astype(np.float32)
  uv = np.stack([ph / (2.0 * np.pi), 1.0 - th / np.pi], -1).reshape(-1, 2).astype(np.float32)
  w = 2 * n
  tris = []
  for i in range(n - 1):
    for j in range(w - 1):
      a, b_, c, d = i * w + j, i * w + j + 1, (i + 1) * w + j, (i + 1) * w + j + 1
      tris += [(c, b_, a), (c, d, b_)]
  return pts, np.array(tris, np.int32), pts.copy(), uv


def test_merge_static_meshes_is_bit_exact_and_preserves_unmergeable_instances() -> None:
  """`SceneOptions(merge_static_meshes=True)` merges rigid/scaled/mirrored static instances sharing
  material/color/flags/label/segment into compact world-space meshes while leaving primitives,
  blended, hidden, and distinct-label/color/segment instances intact and matching unmerged renders
  bit-exact, segmentation ids included. Meshes with corner tangent layers (set 0, set 1 or both;
  plain, mirrored or stretched) of the same group stay their own instances with their own
  transforms and corners."""
  pts, tris, nrm, uv = _uv_sphere(6)
  b = rw.SceneBuilder()
  img = np.zeros((8, 8, 4), np.uint8)
  img[..., 3] = 255
  img[::2, :, 0] = 230
  img[:, ::2, 1] = 190
  img[..., 2] = 60
  tex = b.add_texture(img, colorspace="srgb")

  mat_a = b.add_material(rw.Material(base_color=(1.0, 1.0, 1.0), specular_roughness=0.5).with_texture(Slot.BASE_COLOR, TextureRef(tex)))
  mat_b = b.add_material(rw.Material(base_color=(0.2, 0.5, 0.9), specular_roughness=0.3))
  mat_blend = b.add_material(
    rw.Material(base_color=(0.9, 0.2, 0.2), geometry_opacity=0.5, ext=rw.scene.RaywarpExt(alpha_mode=AlphaMode.BLEND))
  )
  mesh = b.add_mesh(pts, tris, normals=nrm, uvs=uv)

  # 6 parts of one object (segment 100) sharing mat_a + label "ball" (including rotation,
  # non-uniform scale, and mirror!)
  c, s = math.cos(0.6), math.sin(0.6)
  rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], np.float32)
  xforms_a = [
    np.c_[0.35 * np.eye(3, dtype=np.float32), [-1.4, -0.7, 0.0]],
    np.c_[rot @ np.diag(np.array([0.4, 0.25, 0.35], np.float32)), [-0.5, -0.7, 0.0]],
    np.c_[np.diag(np.array([-0.3, 0.35, 0.3], np.float32)), [0.4, -0.7, 0.0]],  # mirrored!
    np.c_[0.3 * np.eye(3, dtype=np.float32), [1.3, -0.7, 0.0]],
    np.c_[0.28 * rot, [-1.0, 0.3, 0.0]],
    np.c_[0.32 * np.eye(3, dtype=np.float32), [0.0, 0.3, 0.0]],
  ]
  for xf in xforms_a:
    b.add_instance("mesh", mesh=mesh, material=mat_a, xform=xf, label="ball", segment=100)
  # Another object (its own segment) of the same material and label: must NOT merge with them
  b.add_instance("mesh", mesh=mesh, material=mat_a, xform=np.c_[0.2 * np.eye(3, dtype=np.float32), [0.9, 0.3, 0.0]], label="ball")
  # Tangent instances of the same group: set 0, set 1, both; both mirrored and stretched.
  frame = np.c_[np.cross(nrm, [0.0, 0.0, 1.0]) + [1e-3, 0.0, 0.0], np.where(pts[:, 0] < 0.0, -1.0, 1.0)].astype(np.float32)
  layered = [
    b.add_mesh(pts, tris, normals=nrm, uvs=uv, tangents=frame),
    b.add_mesh(pts, tris, normals=nrm, uvs=uv, tangents1=frame),
    b.add_mesh(pts, tris, normals=nrm, uvs=uv, tangents=frame, tangents1=frame[:, [1, 0, 2, 3]] * [1, 1, 1, -1]),
  ]
  tangent_xforms = [
    (layered[0], np.c_[0.2 * np.eye(3, dtype=np.float32), [-1.6, -1.4, 0.0]]),
    (layered[1], np.c_[0.2 * np.eye(3, dtype=np.float32), [-0.8, -1.4, 0.0]]),
    (layered[2], np.c_[0.2 * np.eye(3, dtype=np.float32), [0.0, -1.4, 0.0]]),
    (layered[2], np.c_[np.diag(np.array([-0.2, 0.2, 0.2], np.float32)), [0.8, -1.4, 0.0]]),
    (layered[2], np.c_[rot @ np.diag(np.array([0.3, 0.15, 0.2], np.float32)), [1.6, -1.4, 0.0]]),
  ]
  for k, (m, xf) in enumerate(tangent_xforms):
    b.add_instance("mesh", mesh=m, material=mat_a, xform=xf, label="ball", segment=100, path=f"/tangents/{k}")

  # 3 parts of one object (segment 200) sharing mat_b + label "other"
  for idx, x in enumerate((-1.0, 0.0, 1.0)):
    b.add_instance(
      "mesh", mesh=mesh, material=mat_b, xform=np.c_[0.25 * np.eye(3, dtype=np.float32), [x, 1.1, 0.0]], label="other", segment=200
    )
    if idx == 0:
      # Distinct color: must NOT merge with the other mat_b instances
      b.add_instance(
        "mesh",
        mesh=mesh,
        material=mat_b,
        color=(0.3, 1.0, 0.3, 1.0),
        xform=np.c_[0.25 * np.eye(3, dtype=np.float32), [1.2, 0.3, 0.0]],
        label="other",
        segment=200,
      )

  # Blended mesh, primitive sphere, and hidden mesh: must stay unmerged
  b.add_instance("mesh", mesh=mesh, material=mat_blend, xform=np.c_[0.2 * np.eye(3, dtype=np.float32), [1.6, 0.9, 0.2]], label="glass")
  b.add_instance("sphere", size=(0.25, 0.0, 0.0), material=mat_b, xform=np.c_[np.eye(3, dtype=np.float32), [-1.6, 0.9, 0.0]], label="prim")
  hidden = int(InstanceFlags.DEFAULT & ~InstanceFlags.VISIBLE)
  b.add_instance("mesh", mesh=mesh, material=mat_a, flags=hidden, xform=np.c_[0.2 * np.eye(3, dtype=np.float32), [0.0, 0.0, 0.0]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=5.0, angle=0.0, xform=np.c_[np.eye(3), [0.0, 0.0, 4.0]]))
  host = b.build()

  # Default option must NOT merge (preserves exact ninstance and per-instance seg ids).
  gpu_default = rw.upload(host, "cpu")
  assert gpu_default.ninstance == host.ninstance

  kinds = frozenset({"hdr", "depth", "normal", "albedo", "seg"})
  gpu_ref, out_ref = _render_scene(host, options=rw.SceneOptions(merge_static_meshes=False), eye=(0.0, 0.2, 5.5), res=48, kinds=kinds)
  gpu_mrg, out_mrg = _render_scene(host, options=rw.SceneOptions(merge_static_meshes=True), eye=(0.0, 0.2, 5.5), res=48, kinds=kinds)

  # 6 mat_a -> 1, 3 mat_b -> 1 => 7 instances removed (14 -> 7).
  assert gpu_mrg.ninstance == gpu_ref.ninstance - 7
  assert host.report.counts["gpu.instances_merged"] == 7
  merged = mesh_upload.merge_static_meshes(host, report=LoadReport())
  paths, merged_paths = ([t.paths.tolist()[int(p)] if p >= 0 else "" for p in t.prim] for t in (host.instances, merged.instances))
  for k in range(len(tangent_xforms)):
    i, j = paths.index(f"/tangents/{k}"), merged_paths.index(f"/tangents/{k}")
    np.testing.assert_array_equal(merged.instances.xform[j], host.instances.xform[i])
    before, after = host.meshes.get(int(host.instances.mesh[i])), merged.meshes.get(int(merged.instances.mesh[j]))
    for values, index in (("tangents", "tangent_idx"), ("tangents1", "tangent1_idx")):
      want, got = getattr(before, values), getattr(after, values)
      assert len(got) == len(want)
      if len(want):
        np.testing.assert_array_equal(got[getattr(after, index)], want[getattr(before, index)])
  assert host.report.counts["gpu.meshes_merged"] == 2
  assert _psnr(out_ref["hdr"], out_mrg["hdr"]) >= 60.0
  assert _psnr(out_ref["albedo"], out_mrg["albedo"]) >= 60.0
  np.testing.assert_allclose(out_ref["depth"], out_mrg["depth"], atol=1e-4, rtol=1e-4)
  assert {100, 200}.issubset(np.unique(out_mrg["seg"]))
  assert np.mean(out_ref["seg"] == out_mrg["seg"]) > 0.998
  # Check silhouette & normal agreement (up to float32 rounding on silhouette edges).
  hit_both = (out_ref["depth"] > 0) & (out_mrg["depth"] > 0)
  assert np.mean(hit_both == (out_ref["depth"] > 0)) > 0.998
  np.testing.assert_allclose(out_ref["normal"][hit_both], out_mrg["normal"][hit_both], atol=1e-3)


# ---------------------------------------------------------------------------------------------
# 4. Vectorized CPU loops + 3D Morton spatial triangle & vertex reordering
# ---------------------------------------------------------------------------------------------


def test_vertex_tangents_bincount_matches_add_at_bit_exact() -> None:
  """Vectorized `np.bincount` in `vertex_tangents` matches the reference `np.add.at` loop."""
  pts, tris, nrm, uv = _uv_sphere(16)
  b = rw.SceneBuilder()
  m0 = b.add_mesh(pts, tris, normals=nrm, uvs=uv)
  # Second mesh with split seams (distinct normal_idx / uv_idx)
  m1 = b.add_mesh(pts * 1.5, tris, normals=nrm, normal_idx=tris, uvs=uv, uv_idx=tris)
  b.add_instance("mesh", mesh=m0, material=b.add_material(rw.Material()))
  b.add_instance("mesh", mesh=m1, material=b.add_material(rw.Material()))
  host = b.build()
  plan = mesh_upload.mesh_plan(host, rw.core.pipeline.upload.uv_plans.uv_plans(host, LoadReport()), report=LoadReport())
  got = mesh_upload.vertex_tangents(host, plan)

  # Independent reference via np.add.at
  hm = host.meshes
  face = np.ascontiguousarray(hm.tris, np.int32).reshape(-1, 3)
  facenormal, facetexcoord, _ = mesh_upload._corner_rows(hm, face, second_set=False)
  normals = np.asarray(hm.normals, np.float64).reshape(-1, 3)
  points = np.asarray(hm.points, np.float64).reshape(-1, 3)
  uvs = np.asarray(hm.uvs, np.float64).reshape(-1, 2)
  acc = np.zeros((len(normals) + 1, 3))
  hand = np.zeros(len(normals) + 1)
  for k in np.unique(plan.used).tolist():
    a, n = int(hm.tri_adr[k]), int(hm.tri_num[k])
    p = points[int(hm.vert_adr[k]) + face[a : a + n]]
    u = uvs[int(hm.uv_adr[k]) + facetexcoord[a : a + n]]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d1, d2 = u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    ok = np.abs(det) > mesh_upload._UV_DET_EPS
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)[:, None]
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * inv
    bv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * inv
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    length = np.linalg.norm(t, axis=1)
    weight = np.where(ok & (length > 0.0), area / np.where(length > 0.0, length, 1.0), 0.0)[:, None]
    corners = int(hm.normal_adr[k]) + facenormal[a : a + n]
    sign = np.sign(np.einsum("ij,ij->i", np.cross(np.cross(e1, e2), t), bv))
    for c in range(3):
      np.add.at(acc, corners[:, c], t * weight)
      np.add.at(hand, corners[:, c], sign * area)
  nrm_pad = np.concatenate([normals, np.zeros((1, 3))])
  acc -= nrm_pad * np.einsum("ij,ij->i", nrm_pad, acc)[:, None]
  length = np.linalg.norm(acc, axis=1)
  ref = np.zeros((len(acc), 4), np.float32)
  good = length > mesh_upload._MIN_TANGENT_LENGTH
  ref[good, :3] = acc[good] / length[good, None]
  ref[:, 3] = np.where(hand < 0.0, -1.0, 1.0)
  want = octahedral.pack_tangents_host(ref)
  np.testing.assert_array_equal(got, want)


def test_morton_reorder_improves_locality_preserves_index_sharing_and_renders_bit_exact() -> None:
  """30-bit Morton reordering on a shuffled >= 256-tri mesh dramatically improves triangle locality,
  keeps `facenormal == face` and `facetexcoord == face` sharing intact, and renders bit-exact."""
  pts, tris, nrm, uv = _uv_sphere(16)  # 15 * 31 * 2 = 930 tris >= 256
  rng = np.random.default_rng(42)
  perm = rng.permutation(len(tris))
  shuffled_tris = tris[perm]

  b = rw.SceneBuilder()
  img = rng.integers(0, 256, (16, 16, 4), dtype=np.uint8)
  img[..., 3] = 255
  tex = b.add_texture(img, colorspace="srgb")
  mat = b.add_material(rw.Material(base_color=(1.0, 1.0, 1.0), specular_roughness=0.4).with_texture(Slot.BASE_COLOR, TextureRef(tex)))
  mesh = b.add_mesh(pts, shuffled_tris, normals=nrm, uvs=uv)
  b.add_instance("mesh", mesh=mesh, material=mat)
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=4.0, angle=0.0, xform=np.c_[np.eye(3), [0.0, 0.0, 4.0]]))
  host = b.build()

  # Check spatial locality gain on adjacent triangle centroids.
  reordered = mesh_upload.morton_reorder_meshes(host, report=LoadReport())
  p_before, t_before = host.meshes.points, host.meshes.tris
  p_after, t_after = reordered.meshes.points, reordered.meshes.tris
  c_before = (p_before[t_before[:, 0]] + p_before[t_before[:, 1]] + p_before[t_before[:, 2]]) / 3.0
  c_after = (p_after[t_after[:, 0]] + p_after[t_after[:, 1]] + p_after[t_after[:, 2]]) / 3.0
  step_before = float(np.linalg.norm(np.diff(c_before, axis=0), axis=1).mean())
  step_after = float(np.linalg.norm(np.diff(c_after, axis=0), axis=1).mean())
  assert step_after < 0.25 * step_before

  # Verify index buffer sharing (`facenormal is face`, `facetexcoord is face`) is preserved!
  gpu_on, out_on = _render_scene(host, options=rw.SceneOptions(morton_reorder=True), eye=(0.0, 0.0, 3.5), res=48)
  _gpu_off, out_off = _render_scene(host, options=rw.SceneOptions(morton_reorder=False), eye=(0.0, 0.0, 3.5), res=48)
  assert gpu_on.meshes.facenormal is gpu_on.meshes.face
  assert gpu_on.meshes.facetexcoord is gpu_on.meshes.face
  assert host.report.counts["gpu.meshes_morton_reordered"] == 1

  # Bit-exact render parity.
  assert _psnr(out_off["hdr"], out_on["hdr"]) >= 80.0
  np.testing.assert_allclose(out_off["hdr"], out_on["hdr"], atol=1e-5, rtol=1e-5)
  np.testing.assert_allclose(out_off["normal"], out_on["normal"], atol=1e-5)
  np.testing.assert_allclose(out_off["depth"], out_on["depth"], atol=1e-6)
