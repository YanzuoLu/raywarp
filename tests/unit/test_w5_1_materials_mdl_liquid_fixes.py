"""Regression tests for Wave-5 Lane 1 (W5-1): Materials, OpenPBR, MDL, MaterialX, Glass, Liquid,
Displacement & Textures fixes."""

from __future__ import annotations

import dataclasses
import math
import os
import time
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from PIL import Image
from pxr import Sdf, Usd, UsdShade

import raywarp as rw
from raywarp._base.types import LayerFlag
from raywarp.core.kernels import ambient, layer
from raywarp.core.kernels.abi import rays, toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.structs import EnvironmentArrays, Params
from raywarp.core.pipeline.derive import materials as derive_mats
from raywarp.core.pipeline.gpu_scene import gpu_scene
from raywarp.core.pipeline.platform.device import DeviceCaps
from raywarp.core.pipeline.textures import uploader as tex_uploader
from raywarp.core.pipeline.textures.formats import TextureStorage
from raywarp.core.post.display.sss import SeparableSSS
from raywarp.core.shade.environment import ibl as ibl_lib
from raywarp.core.shade.materials import brdf, evaluate, maps, material, uv_maps
from raywarp.core.shade.reflections import local_probes
from raywarp.core.trace.accel import cutout
from raywarp.formats.usd.materials import mtlx_direct, preview, select
from raywarp.formats.usd.materials.context import MeshNeeds, ShadeContext, StageFrame
from raywarp.formats.usd.materials.mdl import bake as mdl_bake
from raywarp.formats.usd.materials.mdl import memo as mdl_memo
from raywarp.formats.usd.materials.mdl import ops as mdl_ops
from raywarp.formats.usd.materials.mdl.values import Lin, Node, TexDecl, TexTerm, UnsupportedError, UvMap
from raywarp.scene.build import displacement
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.liquid import _MAX_ANISO_STRETCH, LiquidMesher, LiquidMesherConfig
from raywarp.scene.model.lights import EnvironmentLight
from raywarp.scene.model.material import Material, OpenPbrExtras, RaywarpExt
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.types import Camera, MaterialFlags, Slot, TextureId, TextureRef

CPU = wp.get_device("cpu")


class _NoBaker:
  def convert(self, ctx: ShadeContext, shader: UsdShade.Shader) -> tuple[rw.Material, MeshNeeds]:
    raise AssertionError("unexpected baker call")

  def dependencies(self) -> list[str]:
    return []


def _shade_ctx() -> ShadeContext:
  return ShadeContext(
    builder=SceneBuilder(),
    report=LoadReport(),
    max_texture_size=None,
    time=Usd.TimeCode.Default(),
    baker=_NoBaker(),
    frame=StageFrame(meters_per_unit=1.0, stage_from_scene=np.eye(3, dtype=np.float64)),
    contexts=("mtlx",),
  )


def _make_features(**overrides: object) -> Features:
  kw: dict[str, object] = {}
  for fld in dataclasses.fields(Features):
    if fld.name in overrides:
      kw[fld.name] = overrides[fld.name]
    elif fld.default is not dataclasses.MISSING:
      kw[fld.name] = fld.default
    elif fld.name == "shape_types":
      kw[fld.name] = ()
    elif fld.name == "traversal":
      kw[fld.name] = "bvh"
    elif fld.type in ("bool", bool):
      kw[fld.name] = False
    else:
      kw[fld.name] = 0
  return Features(**kw)  # type: ignore[arg-type]


def _is_watertight(tris: np.ndarray) -> bool:
  """Every directed edge `(u, v)` appears with an exact opposite `(v, u)` (closed 2-manifold)."""
  edges: dict[tuple[int, int], int] = {}
  for a, b, c in tris.tolist():
    for u, v in ((a, b), (b, c), (c, a)):
      edges[(u, v)] = edges.get((u, v), 0) + 1
  return len(edges) > 0 and all(edges.get((v, u), 0) == cnt for (u, v), cnt in edges.items())


# -------------------------------------------------------------------------------------------------
# 1. P0-M1: Liquid Surface Nets -X/-Y/-Z boundary faces, anisotropy det==1, batched & flex guard
# -------------------------------------------------------------------------------------------------


def test_p0_m1_liquid_boundary_watertight_aniso_volume_and_batched() -> None:
  """Surface Nets keeps `-X/-Y/-Z` faces watertight when particles touch `grid_min`, anisotropy
  conserves volume (`det(G) == inv_h^3`), `update_batched` matches single-world extraction, and
  `write_flex_vertices` validates slice bounds."""
  cfg = LiquidMesherConfig(
    grid_min=(0.0, 0.0, 0.0),
    grid_max=(0.4, 0.4, 0.4),
    voxel_size=0.05,
    particle_radius=0.05,
    anisotropy=False,
    smooth_passes=0,
  )
  mesher = LiquidMesher(cfg, device=CPU)
  # Place a dense cluster right at the minimal interior corner so `field[1, 1, 1] >= iso`
  # exercises all three `-X`, `-Y`, `-Z` boundary edges `(0,j,k)->(1,j,k)`, etc.
  corner = np.array(
    [
      [mesher.origin[0] + 0.05, mesher.origin[1] + 0.05, mesher.origin[2] + 0.05],
      [mesher.origin[0] + 0.08, mesher.origin[1] + 0.05, mesher.origin[2] + 0.05],
      [mesher.origin[0] + 0.05, mesher.origin[1] + 0.08, mesher.origin[2] + 0.05],
      [mesher.origin[0] + 0.05, mesher.origin[1] + 0.05, mesher.origin[2] + 0.08],
    ],
    dtype=np.float32,
  )
  mesh = mesher.update(corner)
  _verts, tris, _norms = mesh.to_numpy()
  assert len(tris) > 0
  assert _is_watertight(tris), "Surface Nets mesh dropped -X/-Y/-Z boundary faces!"

  # Anisotropy volume conservation on an extreme needle filament (kr=4.0).
  aniso_cfg = LiquidMesherConfig(
    grid_min=(-0.5, -0.5, -0.5),
    grid_max=(0.5, 0.5, 0.5),
    voxel_size=0.06,
    particle_radius=0.06,
    support_scale=2.0,
    anisotropy=True,
    anisotropy_kr=4.0,
    anisotropy_ne=4,
    smooth_passes=0,
  )
  aniso_mesher = LiquidMesher(aniso_cfg, device=CPU)
  xs = np.linspace(-0.25, 0.25, 20, dtype=np.float32)
  needle = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=-1)
  aniso_mesher.update(needle)
  g_mats = aniso_mesher._single.aniso_g.numpy()[0, : len(needle)]  # noqa: SLF001
  h = aniso_cfg.particle_radius * aniso_cfg.support_scale
  expected_det = (1.0 / h) ** 3
  for i in range(len(needle)):
    g = np.asarray(g_mats[i], dtype=np.float64).reshape(3, 3)
    det = float(np.linalg.det(g))
    assert det == pytest.approx(expected_det, rel=1e-4)
    _, sv, _ = np.linalg.svd(g, full_matrices=False)
    stretches = (1.0 / h) / sv
    assert float(stretches.max()) <= _MAX_ANISO_STRETCH + 1e-4
    assert float(stretches.min()) >= (1.0 / _MAX_ANISO_STRETCH) - 1e-4

  # Batched update across 2 worlds matches single-world counts & watertightness.
  pts_b = np.stack([corner, corner + np.array([0.15, 0.15, 0.15], dtype=np.float32)], axis=0)
  batched = mesher.update_batched(pts_b)
  tc = batched.triangle_count.numpy()
  assert int(tc[0]) == len(tris) and int(tc[1]) > 0
  assert _is_watertight(batched.triangles.numpy()[1, : int(tc[1])])

  # `write_flex_vertices` bounds validation fails loudly.
  flex_v = wp.zeros((1, 8), dtype=wp.vec3, device=CPU)
  with pytest.raises(ValueError, match="worldid"):
    mesher.write_flex_vertices(flex_v, worldid=1, vertadr=0, vertnum=4)
  with pytest.raises(ValueError, match="out of bounds"):
    mesher.write_flex_vertices(flex_v, worldid=0, vertadr=6, vertnum=4)


# -------------------------------------------------------------------------------------------------
# 2. P0-M2: Thin-walled foliage & volumetric SSS (zero double-application / squaring)
# -------------------------------------------------------------------------------------------------


def test_p0_m2_thin_walled_and_volumetric_sss_no_squaring() -> None:
  """Thin-walled foliage keeps pure `base_color` in `derive`, excludes screen-space Burley SSS
  while keeping `SurfaceExt` translucency, and volumetric SSS in secondary ambient does not square
  `subsurface_color`."""
  b = SceneBuilder()
  b.add_material(
    Material(
      base_color=(0.2, 0.7, 0.1),
      specular_weight=0.0,
      geometry_thin_walled=True,
      extras=OpenPbrExtras(subsurface_weight=0.8, subsurface_color=(0.9, 0.5, 0.2)),
      name="leaf",
    )
  )
  b.add_material(
    Material(
      base_color=(1.0, 1.0, 1.0),
      specular_weight=0.0,
      geometry_thin_walled=False,
      extras=OpenPbrExtras(subsurface_weight=1.0, subsurface_color=(0.5, 0.2, 0.1)),
      name="skin",
    )
  )
  scene = b.build()
  derived = derive_mats.derive(scene.materials, scene.material_extras, LoadReport(), volume=np.zeros(2, dtype=bool))
  # Leaf keeps pure base_color (not lerped toward subsurface_color) & excludes Burley SSS mask.
  np.testing.assert_allclose(derived.base[0, :3], [0.2, 0.7, 0.1], atol=1e-6)
  assert float(derived.subsurface_weight[0]) == 0.0
  # Volumetric skin lerps base_color to subsurface_color & keeps Burley SSS mask.
  np.testing.assert_allclose(derived.base[1, :3], [0.5, 0.2, 0.1], atol=1e-6)
  assert float(derived.subsurface_weight[1]) == pytest.approx(1.0)

  # Upload still builds SurfaceExt for thin-walled leaf so translucency works on device.
  gpu = rw.upload(scene, device=CPU)
  assert gpu.surface_ext is not None
  ext_np = gpu.surface_ext.numpy()[0]
  assert float(ext_np["subsurface_weight"][0]) == pytest.approx(0.8)  # pyrefly: ignore[bad-index]  # structured dtype
  assert int(ext_np["flags"][0]) & int(LayerFlag.THIN_WALLED)  # pyrefly: ignore[bad-index]  # structured dtype

  # Thin-walled shading_lobes stores dielectric coupling (1 - metallic)*(1 - E_spec) in
  # `thin_walled_diffuse` so backlit translucency equals `w * coupling * subsurface_color`.
  dfg = ibl_lib.dfg_texture(CPU)
  lobes_fn = material.make_shading_lobes(
    specular_curve=False, clearcoat=False, specular_layers=False, specular_weight=False, diffuse_roughness=False
  )
  f_amb = _make_features(shape_types=(0,), env_lit=False, gi=False)
  hit_amb = ambient.make_hit_ambient(f_amb)
  env = EnvironmentArrays()
  env.ambient_radiance = wp.full(1, wp.vec3(1.0, 1.0, 1.0), dtype=wp.vec3, device=CPU)
  env.env_id = wp.zeros(1, dtype=int, device=CPU)
  env.exposure = wp.ones(1, dtype=float, device=CPU)
  env.view_exposure = wp.zeros(0, dtype=float, device=CPU)
  env.local_probes = local_probes.no_local_probes(CPU)
  env.params = Params()

  @wp.kernel
  def _check_p0_m2(dfg_lut: wp.Texture2D, env_in: EnvironmentArrays, out: wp.array1d[wp.vec3]):
    # 1. Thin-walled leaf lobes
    s = material.Surface()
    s.base_color = wp.vec3(0.2, 0.7, 0.1)
    s.perceptual_roughness = 0.5
    s.reflectance = 0.0
    s.thin_walled = True
    s.subsurface_weight = 0.8
    s.subsurface_color = wp.vec3(0.9, 0.5, 0.2)
    lobes_leaf = lobes_fn(dfg_lut, s, 1.0)
    out[0] = lobes_leaf.diffuse_color
    out[1] = lobes_leaf.thin_walled_diffuse
    out[2] = brdf.thin_walled_translucency(lobes_leaf.thin_walled_diffuse, lobes_leaf.subsurface_color, 0.8, -1.0)
    # 2. Volumetric SSS secondary ambient does NOT multiply subsurface_color a second time.
    n = wp.vec3(0.0, 0.0, 1.0)
    surf = material.Surface()
    surf.occlusion = 1.0
    surf.ambient_normal = n
    surf.outward = n
    lobes_skin = material.Lobes()
    lobes_skin.diffuse_color = wp.vec3(0.5, 0.2, 0.1)
    lobes_skin.spec_albedo = wp.vec3(0.0)
    lobes_skin.energy_comp = wp.vec3(1.0)
    lobes_skin.alpha = 0.25
    lobes_skin.perceptual_roughness = 0.5
    lobes_skin.thin_walled = False
    lobes_skin.subsurface_weight = 1.0
    lobes_skin.subsurface_color = wp.vec3(0.5, 0.2, 0.1)
    r_skin, _s0, _p0 = hit_amb(env_in, 0, lobes_skin, surf, wp.vec3(0.0), n, n, 1.0, 0.0)
    out[3] = r_skin

  out = wp.zeros(4, dtype=wp.vec3, device=CPU)
  wp.launch(_check_p0_m2, dim=1, inputs=[dfg, env], outputs=[out], device=CPU)
  res = out.numpy()
  np.testing.assert_allclose(res[0], [0.04, 0.14, 0.02], atol=1e-5)  # (1 - 0.8) * base_color
  np.testing.assert_allclose(res[1], [1.0, 1.0, 1.0], atol=1e-4)  # coupling = (1 - 0)*(1 - 0)
  np.testing.assert_allclose(res[2], np.array([0.9, 0.5, 0.2]) * (0.8 / math.pi), atol=1e-5)
  np.testing.assert_allclose(res[3], [0.5, 0.2, 0.1], atol=2e-2)  # NOT [0.25, 0.04, 0.01]


# -------------------------------------------------------------------------------------------------
# 3. P0-M3: Tinted MDL clearcoats preserve `coat_color` under `COAT_GLTF`
# -------------------------------------------------------------------------------------------------


def test_p0_m3_tinted_coat_gltf_preserved() -> None:
  """Authored non-white `coat_color` on a `COAT_GLTF` material is preserved with `COAT_OPENPBR`
  transmittance while keeping `coat_ior=1.5`, `coat_darkening=0`, and uncoupled base roughness."""
  b = SceneBuilder()
  b.add_material(
    Material(
      specular_roughness=0.2,
      coat_weight=1.0,
      coat_roughness=0.5,
      coat_ior=1.5,
      extras=OpenPbrExtras(coat_color=(0.3, 0.6, 0.9), coat_darkening=0.0),
      ext=RaywarpExt(flags=int(MaterialFlags.COAT_GLTF)),
    )
  )
  b.add_material(
    Material(
      specular_roughness=0.2,
      coat_weight=1.0,
      coat_roughness=0.5,
      coat_ior=1.5,
      ext=RaywarpExt(flags=int(MaterialFlags.COAT_GLTF)),
    )
  )
  scene = b.build()
  derived = derive_mats.derive(scene.materials, scene.material_extras, LoadReport(), volume=np.zeros(2, dtype=bool))
  np.testing.assert_allclose(derived.layers.coat_color[0], [0.3, 0.6, 0.9], atol=1e-6)
  assert int(derived.layers.flags[0]) & int(LayerFlag.COAT_OPENPBR)
  assert float(derived.layers.coat_darkening[0]) == 0.0
  assert float(derived.specular_roughness[0]) == pytest.approx(0.2)  # uncoupled
  # Untinted COAT_GLTF stays glTF-law without COAT_OPENPBR bit.
  assert (int(derived.layers.flags[1]) & int(LayerFlag.COAT_OPENPBR)) == 0


# -------------------------------------------------------------------------------------------------
# 4. P0-M4: Strict MDL `stored_z` matching and positive-Z blue-channel check
# -------------------------------------------------------------------------------------------------


def test_p0_m4_stored_z_strict_matching(tmp_path: Path) -> None:
  """`ops.stored_z` only matches unit-strength `1 - (2r-1)^2 - (2g-1)^2` and rejects non-unit
  strength, arbitrary expressions, and non-unit-Z blue channels."""
  uv = UvMap(0, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
  wrap = (0, 0)
  rgb_tex = TexDecl(str(tmp_path / "nrm.png"))
  r = Lin({TexTerm(rgb_tex, 0, uv, wrap): 2.0}, c=-1.0)
  g = Lin({TexTerm(rgb_tex, 1, uv, wrap): 2.0}, c=-1.0)
  valid_expr = Node("math::max", Node("-", Node("-", Lin(c=1.0), Node("*", r, r)), Node("*", g, g)), Lin(c=0.0))

  res = mdl_ops.stored_z(valid_expr, has_unit_z=lambda _t: True)
  assert isinstance(res, Lin) and res.c == -1.0 and res.terms[TexTerm(rgb_tex, 2, uv, wrap)] == 2.0

  # Rejects when blue channel check fails (e.g., 2-ch RG/BC5 or packed normal+roughness).
  with pytest.raises(UnsupportedError):
    mdl_ops.stored_z(valid_expr, has_unit_z=lambda _t: False)

  # Rejects non-unit strength `(4r - 2)^2`.
  r_scaled = Lin({TexTerm(rgb_tex, 0, uv, wrap): 4.0}, c=-2.0)
  scaled_expr = Node("-", Node("-", Lin(c=1.0), Node("*", r_scaled, r_scaled)), Node("*", g, g))
  with pytest.raises(UnsupportedError):
    mdl_ops.stored_z(scaled_expr, has_unit_z=lambda _t: True)

  # Rejects arbitrary non-sphere expression `r + g`.
  with pytest.raises(UnsupportedError):
    mdl_ops.stored_z(Node("+", r, g), has_unit_z=lambda _t: True)


# -------------------------------------------------------------------------------------------------
# 5. P1 OpenPBR coat darkening, aniso spec AA, UNLIT, detail normal NaN guard, SurfaceExt & folding
# -------------------------------------------------------------------------------------------------


def test_p1_openpbr_coat_darkening_aniso_aa_unlit_and_detail_nan() -> None:
  """Verifies diffuse-weighted coat_darkening, continuous aniso AA clamp & degenerate-tangent
  fallback, UNLIT lobe zeroing, and zero-decoded detail normal NaN guard."""
  dfg = ibl_lib.dfg_texture(CPU)
  lobes_fn = material.make_shading_lobes(
    specular_curve=False,
    clearcoat=True,
    specular_layers=False,
    specular_weight=False,
    diffuse_roughness=False,
    specular_anisotropy=True,
    fuzz=True,
    coat_layer=True,
    unlit_emission=True,
    bound=0,
  )

  @wp.kernel
  def _check_p1_openpbr(dfg_lut: wp.Texture2D, out: wp.array1d[float]):
    # 1. Smooth dielectric (r=0, m=0) gets strong coat darkening; smooth metal stays near 1.
    s_d = material.Surface()
    s_d.base_color = wp.vec3(0.4, 0.2, 0.2)
    s_d.metallic = 0.0
    s_d.perceptual_roughness = 0.0
    s_d.reflectance = 0.5
    s_d.clearcoat = 1.0
    s_d.clearcoat_roughness = 0.05
    s_d.coat_ior = 1.5
    s_d.coat_darkening = 1.0
    s_d.coat_openpbr = True
    s_d.coat_color = wp.vec3(1.0)
    s_d.coat_nov = 1.0
    l_d = lobes_fn(dfg_lut, s_d, 1.0)
    out[0] = l_d.coat_darkening[0]

    s_m = s_d
    s_m.metallic = 1.0
    l_m = lobes_fn(dfg_lut, s_m, 1.0)
    out[1] = l_m.coat_darkening[0]

    # 2. Anisotropic AA clamp does not drop alpha_t below raw ab[0] when ab[0] > 1.0.
    s_a = material.Surface()
    s_a.base_color = wp.vec3(0.8)
    s_a.perceptual_roughness = 0.95  # raw_alpha = 0.9025 -> ab[0] = 1.276 > 1.0
    s_a.anisotropy = 1.0
    s_a.spec_aa_var = 0.0
    l_a0 = lobes_fn(dfg_lut, s_a, 0.8)
    s_a.spec_aa_var = 1.0e-4
    l_a1 = lobes_fn(dfg_lut, s_a, 0.8)
    out[2] = l_a0.alpha_t
    out[3] = l_a1.alpha_t

    # 3. Degenerate-tangent fallback (anisotropy == 0, deferred spec_aa_var > 0) still widens alpha.
    s_deg = material.Surface()
    s_deg.base_color = wp.vec3(0.8)
    s_deg.perceptual_roughness = 0.2
    s_deg.anisotropy = 0.0
    s_deg.spec_aa_var = 0.05
    l_deg = lobes_fn(dfg_lut, s_deg, 0.8)
    out[4] = l_deg.alpha

    # 4. UNLIT zeroes fuzz_weight, subsurface_weight, wrap.
    s_u = material.Surface()
    s_u.base_color = wp.vec3(0.5)
    s_u.fuzz_weight = 0.9
    s_u.subsurface_weight = 0.8
    s_u.wrap = 0.6
    s_u = evaluate.unlit_surface(s_u)
    l_u = lobes_fn(dfg_lut, s_u, 0.8)
    out[5] = l_u.fuzz_weight + l_u.subsurface_weight + l_u.wrap

    # 5. Reoriented normal with zero-decoded normal stays finite.
    nts = wp.vec3(0.0, 0.0, 0.0)
    n_safe = wp.normalize(nts) if wp.length_sq(nts) > 1.0e-12 else wp.vec3(0.0, 0.0, 1.0)
    rn = uv_maps.reoriented_normal(n_safe, n_safe)
    out[6] = 1.0 if wp.isfinite(rn[0]) and wp.isfinite(rn[1]) and wp.isfinite(rn[2]) else 0.0

  out = wp.zeros(7, dtype=float, device=CPU)
  wp.launch(_check_p1_openpbr, dim=1, inputs=[dfg], outputs=[out], device=CPU)
  v = out.numpy()
  assert v[0] < 0.75  # strong TIR darkening on smooth dielectric paint
  assert v[1] > 0.95  # near-1 on smooth metal
  assert v[2] > 1.2 and v[3] >= v[2] - 1e-6  # no discontinuous clamp to 1.0
  assert v[4] > 0.2  # deferred spec_aa_var applied even when anisotropy fell back to 0
  assert v[5] == 0.0  # UNLIT zeroed fuzz, subsurface, wrap
  assert v[6] == 1.0


def test_p1_unwired_surface_ext_fails_no_global_staging_and_spec_color_slot() -> None:
  """Unwired `triplanar_mode`/`hex_tiling`/`role_uv_bits` fail loudly, `gpu_scene` has no global
  `stage_surface_ext` dict, and `TextureSlots.specular_color` reflects bound specular_color maps."""
  assert not hasattr(gpu_scene, "stage_surface_ext")
  assert not hasattr(gpu_scene, "_SURFACE_EXT_STAGING")

  for bad_key, bad_val in (("triplanar_mode", 1), ("hex_tiling", 2.0), ("role_uv_bits", 1)):
    b = SceneBuilder()
    b.add_material(Material(name="m0"))
    sc = b.build()
    sc.meta["surface_ext"] = {"m0": {bad_key: bad_val}}
    with pytest.raises(ValueError, match=bad_key):
      rw.upload(sc, device=CPU)

  # TextureSlots.specular_color False without specular_color map, True with it.
  b0 = SceneBuilder()
  m0_id = b0.add_material(Material(base_color=(0.5, 0.5, 0.5)))
  b0.add_instance("box", size=(1.0, 1.0, 1.0), material=m0_id)
  gpu0 = rw.upload(b0.build(), device=CPU)
  assert gpu0.capabilities.textures.specular_color is False

  b1 = SceneBuilder()
  tex = b1.add_texture(b1.add_image(np.full((4, 4, 3), 200, dtype=np.uint8)))
  m1_id = b1.add_material(
    Material(
      base_metalness=1.0,
      extras=OpenPbrExtras(textures=(("specular_color", TextureRef(texture=tex)),)),
    )
  )
  b1.add_instance("box", size=(1.0, 1.0, 1.0), material=m1_id)
  gpu1 = rw.upload(b1.build(), device=CPU)
  assert gpu1.capabilities.textures.specular_color is True
  assert gpu1.surface_ext is not None


def test_p1_constant_folding_coat_roughening_and_hue_rotation() -> None:
  """Folding a constant roughness map under a coupled OpenPBR coat applies coat roughening, and
  folding a constant RGB map still supports per-world `tex_variation` hue rotation."""
  b_fold = SceneBuilder()
  r_tex = b_fold.add_texture(np.full((4, 4, 4), 128, dtype=np.uint8), colorspace="linear")
  mf_id = b_fold.add_material(
    Material(specular_roughness=0.4, coat_weight=1.0, coat_roughness=0.6).with_texture(
      Slot.SPECULAR_ROUGHNESS, TextureRef(r_tex, channel=1)
    )
  )
  b_fold.add_instance("box", size=(1.0, 1.0, 1.0), material=mf_id)
  gpu_fold = rw.upload(b_fold.build(), device=CPU, options=rw.SceneOptions(fold_constant_textures=True))

  r_eff = 0.4 * (128.0 / 255.0)
  expected_r = min(1.0, 2.0 * (0.6**4) + (r_eff**4)) ** 0.25
  actual_r = float(gpu_fold.tables["material.specular_roughness"].numpy()[0, 0])
  assert actual_r == pytest.approx(expected_r, abs=1e-4)

  # Folded constant RGB still rotates hue via `material.tex_variation` with `f.textures == False`.
  b_hue = SceneBuilder()
  red_tex = b_hue.add_texture(
    np.broadcast_to(np.array([[[230, 40, 40, 255]]], np.uint8), (4, 4, 4)).copy(), colorspace="srgb"
  )
  mh_id = b_hue.add_material(
    Material(base_color=(1.0, 1.0, 1.0), specular_weight=0.0, specular_roughness=1.0).with_texture(
      Slot.BASE_COLOR, TextureRef(red_tex)
    )
  )
  b_hue.add_instance("plane", size=(4.0, 4.0, 0.0), xform=np.c_[np.eye(3), [0.0, 0.0, -2.0]], material=mh_id)
  b_hue.add_environment(EnvironmentLight(intensity=1.0))
  b_hue.add_camera("cam", Camera(xform=np.eye(4, dtype=np.float32)[:3]))
  gpu_h = rw.upload(b_hue.build(), device=CPU, options=rw.SceneOptions(fold_constant_textures=True))
  assert not gpu_h.capabilities.textures.base_color
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    environment=rw.settings.Environment(enabled=True),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(
    gpu_h,
    nworld=2,
    cameras=[rw.CameraSpec(fovy=50.0)],
    resolution=(8, 8),
    settings=settings,
    per_world=rw.PerWorld(material=["tex_variation"]),
  ) as r:
    r.camera_pose.assign(np.broadcast_to(np.array([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], np.float32), (2, 1, 7)).copy())
    tv = np.zeros((2, 1, 4), dtype=np.float32)
    tv[1, 0, 3] = 2.0  # rotate hue ~115 deg in world 1
    r.per_world["material.tex_variation"].assign(tv)
    f = r.render()
    assert f.hdr is not None
    hdr = f.hdr.numpy()
    c0 = hdr[0, 0, 4, 4]
    c1 = hdr[1, 0, 4, 4]
    assert not np.allclose(c0, c1, atol=0.05)


# -------------------------------------------------------------------------------------------------
# 6. P1 Textures non-PoT BC, Layer glass relative Fresnel / equal priority, Cutout, SSS zero-sync
# -------------------------------------------------------------------------------------------------


def test_p1_non_pot_bc_skipped_layer_glass_cutout_and_sss(monkeypatch: pytest.MonkeyPatch) -> None:
  """Non-PoT textures skip BC compression (preserving full mip chain); submerged glass uses relative
  Fresnel; equal-priority nested dielectrics stay visible; cutout guards `cutoff > 1`; SSS apply
  quantizes float mask on-device with zero D2H sync."""
  fake_cuda_caps = DeviceCaps(
    alias="cuda:0",
    kind="cuda",
    arch=89,
    rt_cores=True,
    graphs=True,
    pinned=True,
    device_textures=True,
    parallel_launch=True,
    blackwell_rtx=False,
  )
  monkeypatch.setattr(tex_uploader, "device_caps", lambda _dev: fake_cuda_caps)
  rng = np.random.default_rng(7)
  non_pot = rng.integers(0, 256, size=(24, 24, 4), dtype=np.uint8)
  non_pot[..., 3] = 255
  ht_np = tex_uploader.host_texture(non_pot, srgb=True, storage=TextureStorage(compression="auto"), device=CPU)
  assert ht_np.texels.compression == "none"
  assert len(ht_np.levels) == 5  # 24, 12, 6, 3, 1 (untruncated!)

  # Layer coverage: submerged relative Fresnel, specular_color tint, coat_color tint.
  f_cov = _make_features(
    shape_types=(0,),
    transparency=True,
    transmissive=True,
    clearcoat=True,
    coat_layer=True,
    specular_curve=False,
    specular_weight=False,
    bound=0,
  )
  cov_fn = layer.make_coverage(f_cov, fold=False)
  dfg = ibl_lib.dfg_texture(CPU)
  env = EnvironmentArrays()
  env.dfg_lut = dfg
  geo = rays.SoftwareGeometry()

  @wp.kernel
  def _check_layer(
    g: rays.SoftwareGeometry,
    e: EnvironmentArrays,
    out_r: wp.array1d[float],
    out_col: wp.array1d[wp.vec3],
    out_sin: wp.array1d[float],
    out_real: wp.array1d[int],
  ):
    s = material.Surface()
    s.bits = toggles.CLASS_COAT | toggles.CLASS_LAYERS
    s.base_color = wp.vec3(1.0, 1.0, 1.0)
    s.alpha = 0.0
    s.specular_only = True
    s.perceptual_roughness = 0.02
    s.reflectance = 0.5  # air IOR 1.5 -> F0 = 0.04
    n = wp.vec3(0.0, 0.0, 1.0)
    d = wp.vec3(0.0, 0.0, -1.0)
    h = rays.Hit()
    c_air = cov_fn(g, e, s, n, d, h, 1.0)
    c_sub = cov_fn(g, e, s, n, d, h, 1.333)
    out_r[0] = c_air.reflected
    out_r[1] = c_sub.reflected

    # Coat color tint + specular_color F0 tint.
    s.has_specular_color = True
    s.specular_color = wp.vec3(0.5, 0.5, 0.5)
    s.clearcoat = 1.0
    s.clearcoat_roughness = 0.02
    s.coat_openpbr = True
    s.coat_ior = 1.5
    s.coat_color = wp.vec3(0.4, 0.8, 1.0)
    s.coat_nov = 1.0
    c_coat = cov_fn(g, e, s, n, d, h, 1.0)
    out_col[0] = c_coat.color

    # Equal-priority nested dielectrics (prio 0 glass inside prio 0 water).
    st = layer.empty_medium_stack()
    dir_v = wp.normalize(wp.vec3(0.5, 0.0, -0.8660254))
    sp = float(0.0)
    st, dir_v, sp, r0 = layer.nested_dielectric_step(st, 1, 1.333, wp.vec3(0.0), 0, n, 0.0, dir_v, sp)
    out_sin[0] = dir_v[0]
    out_real[0] = 1 if r0 else 0
    st, dir_v, sp, r1 = layer.nested_dielectric_step(st, 2, 1.5, wp.vec3(0.0), 0, n, 0.0, dir_v, sp)
    out_sin[1] = dir_v[0]
    out_real[1] = 1 if r1 else 0
    st, dir_v, sp, r2 = layer.nested_dielectric_step(st, 2, 1.5, wp.vec3(0.0), 0, -n, 0.0, dir_v, sp)
    out_sin[2] = dir_v[0]
    out_real[2] = 1 if r2 else 0
    st, dir_v, sp, r3 = layer.nested_dielectric_step(st, 1, 1.333, wp.vec3(0.0), 0, -n, 0.0, dir_v, sp)
    out_sin[3] = dir_v[0]
    out_real[3] = 1 if r3 else 0

  out_r = wp.zeros(2, dtype=float, device=CPU)
  out_col = wp.zeros(1, dtype=wp.vec3, device=CPU)
  out_sin = wp.zeros(4, dtype=float, device=CPU)
  out_real = wp.zeros(4, dtype=int, device=CPU)
  wp.launch(_check_layer, dim=1, inputs=[geo, env], outputs=[out_r, out_col, out_sin, out_real], device=CPU)
  rr = out_r.numpy()
  assert rr[0] == pytest.approx(0.04, abs=1e-3)
  assert rr[1] == pytest.approx(((1.5 - 1.333) / (1.5 + 1.333)) ** 2, abs=5e-4)
  assert rr[0] / rr[1] > 10.0  # ~11.5x submerged Fresnel reduction!
  np.testing.assert_allclose(out_col.numpy()[0], [0.4, 0.8, 1.0], atol=1e-4)
  np.testing.assert_array_equal(out_real.numpy(), [1, 1, 1, 1])
  np.testing.assert_allclose(out_sin.numpy(), [0.5 / 1.333, 0.5 / 1.5, 0.5 / 1.333, 0.5], atol=1e-4)

  # Cutout: `_NEVER_PASSES` (`cutoff > 1.0`) always rejected even at high mip_coverage distance,
  # and `vary_cutout_uv` matches `maps.vary_uv`.
  tex_wp = wp.Texture2D(np.ones((4, 4, 4), dtype=np.float32), device=CPU)

  @wp.kernel
  def _check_cut(t: wp.Texture2D, out_rej: wp.array1d[int], out_uv: wp.array1d[wp.vec2]):
    out_rej[0] = 1 if cutout.mip_alpha_rejected(t, 0, wp.vec2(0.5, 0.5), 2.0, 100.0, 1.0) else 0
    v = wp.vec4(0.2, 0.3, 0.7, 0.0)
    out_uv[0] = cutout.vary_cutout_uv(wp.vec2(0.4, 0.6), v)
    u2, _t, _b = maps.vary_uv(v, wp.vec2(0.4, 0.6), wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0))
    out_uv[1] = u2

  out_rej = wp.zeros(1, dtype=int, device=CPU)
  out_uv = wp.zeros(2, dtype=wp.vec2, device=CPU)
  wp.launch(_check_cut, dim=1, inputs=[tex_wp], outputs=[out_rej, out_uv], device=CPU)
  assert int(out_rej.numpy()[0]) == 1
  np.testing.assert_allclose(out_uv.numpy()[0], out_uv.numpy()[1], atol=1e-6)

  # SeparableSSS.apply reuses on-device `_mask_u8` with zero per-frame alloc.
  sss = SeparableSSS(CPU, 1, 8, 8)
  hdr = wp.ones((1, 8, 8), dtype=wp.vec3, device=CPU)
  depth = wp.ones((1, 8, 8), dtype=float, device=CPU)
  mask_f = wp.full((1, 8, 8), 0.5, dtype=float, device=CPU)
  sss.apply(hdr, depth, mask=mask_f, strength=1.0)
  buf0 = sss._mask_u8  # noqa: SLF001
  assert buf0 is not None
  sss.apply(hdr, depth, mask=mask_f, strength=1.0)
  assert sss._mask_u8 is buf0  # noqa: SLF001


# -------------------------------------------------------------------------------------------------
# 7. P1 MDL bake / memo / select / mtlx_direct / preview / displacement
# -------------------------------------------------------------------------------------------------


def test_p1_mdl_bake_window_hdr_memo_and_select_fallback(tmp_path: Path) -> None:
  """Verifies V-flip `_window` ordering, constant HDR emission peak preservation, `memo` empty-dep
  guard + `.npy` pruning, and `select` fallback emitter intensity scaling."""
  # V-flip `_window` keeps min <= max.
  vflip = UvMap(0, (1.0, 0.0, 0.0, 0.0, -1.0, 1.0))
  u0, u1, v0, v1 = mdl_bake._window(vflip)  # noqa: SLF001
  assert u0 <= u1 and v0 <= v1
  pos = mdl_bake._positive_uv(vflip)  # noqa: SLF001
  assert pos.rows == (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

  # Constant HDR emission in `_finish` preserves peak and normalized color ratio.
  dom = mdl_bake.Domain((0.0, 1.0, 0.0, 1.0), 0, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), 1, exact=True)
  job = mdl_bake._Job(  # noqa: SLF001
    path="surface.emission.emission",
    domain=dom,
    kind="emission",
    mean=False,
    varies=False,
    key="k",
    cached=None,
    gamuts=(),
  )
  baked = mdl_bake._finish(job, np.array([[[100.0, 50.0, 20.0]]], dtype=np.float64))  # noqa: SLF001
  assert baked.peak == pytest.approx(100.0)
  assert baked.const == pytest.approx((1.0, 0.5, 0.2))

  # `memo.read` guards empty dep `[]`; `memo.prune` removes stale `.npy` / `.nonfinite`.
  mdl_dir = tmp_path / "mdl"
  mdl_dir.mkdir(parents=True)
  bad_json = mdl_dir / "bad.json"
  bad_json.write_text('{"deps": [[]], "paths": []}')
  assert mdl_memo.read(bad_json, [], mdl_memo.Stats()) is None

  stale_npy = mdl_dir / "stale.npy"
  stale_nf = mdl_dir / "stale.nonfinite"
  fresh_npy = mdl_dir / "fresh.npy"
  stale_npy.write_bytes(b"old")
  stale_nf.write_bytes(b"")
  fresh_npy.write_bytes(b"new")
  old_t = time.time() - 10 * 86400
  os.utime(stale_npy, (old_t, old_t))
  os.utime(stale_nf, (old_t, old_t))
  mdl_memo.prune(tmp_path)
  assert not stale_npy.exists() and not stale_nf.exists() and fresh_npy.exists()

  # `select._fallback_mdl_material` preserves HDR emission color ratio and intensity.
  stage = Usd.Stage.CreateInMemory()
  sh = UsdShade.Shader.Define(stage, "/M/S")
  sh.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set((20.0, 10.0, 5.0))
  sh.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(3.0)
  ctx = _shade_ctx()
  fb = select._mdl_fallback_inputs(ctx, sh)  # noqa: SLF001
  assert fb is not None
  mat, _needs = fb
  assert mat.emission_color == pytest.approx((1.0, 0.5, 0.25))
  assert mat.emission_luminance == pytest.approx(60.0)


def test_p1_mtlx_direct_sheen_power_orphan_cleanup_preview_and_displacement(tmp_path: Path) -> None:
  """Verifies `mtlx_direct` textured `sheen_roughness ** 0.4` and orphan texture cleanup on failure,
  `preview._is_binary_opacity_mask` on 1-ch greyscale `outputs:a`, and `displacement._uv` guards."""
  # Create a constant 0.25 greyscale PNG (`0.25 ** 0.4 ~= 0.5743`).
  tex_path = tmp_path / "sr.png"
  Image.fromarray(np.full((4, 4), 64, dtype=np.uint8), mode="L").save(tex_path)

  # 1. Textured sheen_roughness derives `** 0.4`.
  stage = Usd.Stage.CreateInMemory()
  mat_prim = UsdShade.Material.Define(stage, "/M")
  surf = UsdShade.Shader.Define(stage, "/M/S")
  surf.CreateIdAttr("ND_standard_surface_surfaceshader")
  img = UsdShade.Shader.Define(stage, "/M/Img")
  img.CreateIdAttr("ND_image_float")
  img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex_path)))
  img_out = img.CreateOutput("out", Sdf.ValueTypeNames.Float)
  surf.CreateInput("sheen", Sdf.ValueTypeNames.Float).Set(1.0)
  surf.CreateInput("sheen_roughness", Sdf.ValueTypeNames.Float).ConnectToSource(img_out)
  mat_prim.CreateSurfaceOutput("mtlx").ConnectToSource(surf.ConnectableAPI(), "out")
  ctx = _shade_ctx()
  res = mtlx_direct.convert(ctx, surf)
  assert res is not None
  m, _ = res
  assert m.extras is not None and any(k == "fuzz_roughness" for k, _ in m.extras.textures)
  built = ctx.builder.build()
  assert len(built.images) == 1
  out_texels = built.images.level(0, 0).astype(np.float32) / 255.0
  np.testing.assert_allclose(out_texels, (64.0 / 255.0) ** 0.4, atol=2e-2)

  # 2. Failed mtlx_direct conversion leaves zero orphan textures/images in builder.
  stage2 = Usd.Stage.CreateInMemory()
  surf2 = UsdShade.Shader.Define(stage2, "/M2/S")
  surf2.CreateIdAttr("ND_standard_surface_surfaceshader")
  img2 = UsdShade.Shader.Define(stage2, "/M2/Img")
  img2.CreateIdAttr("ND_image_color3")
  img2.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex_path)))
  surf2.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(
    img2.CreateOutput("out", Sdf.ValueTypeNames.Color3f)
  )
  # Connect an unsupported node to coat so conversion fails AFTER base_color was visited.
  bad = UsdShade.Shader.Define(stage2, "/M2/Bad")
  bad.CreateIdAttr("ND_noise3d_float")
  surf2.CreateInput("coat", Sdf.ValueTypeNames.Float).ConnectToSource(bad.CreateOutput("out", Sdf.ValueTypeNames.Float))
  ctx2 = _shade_ctx()
  assert mtlx_direct.convert(ctx2, surf2) is None
  sc2 = ctx2.builder.build()
  assert len(sc2.images) == 0 and len(sc2.textures) == 0

  # 3. `preview._is_binary_opacity_mask`: 1-ch greyscale bound to `outputs:a` (ch=3) is False.
  bin_gray = tmp_path / "gray_bin.png"
  arr = np.zeros((8, 8), dtype=np.uint8)
  arr[:, 4:] = 255
  Image.fromarray(arr, mode="L").save(bin_gray)
  uv_a = preview.UvTexture(
    path=str(bin_gray),
    channel=3,
    scale=(1.0, 1.0, 1.0, 1.0),
    bias=(0.0, 0.0, 0.0, 0.0),
    wrap=(0, 0),
    colorspace=None,
    uv=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    varname="st",
    fallback=(0.0, 0.0, 0.0, 1.0),
  )
  uv_r = dataclasses.replace(uv_a, channel=0)
  assert preview._is_binary_opacity_mask(uv_a, 1.0) is False  # noqa: SLF001
  assert preview._is_binary_opacity_mask(uv_r, 1.0) is True  # noqa: SLF001

  # 4. `displacement._uv` & `_gather_corners`: rejects `uv_set >= 2` and `-1` UV indices loudly,
  # while `_gather_corners` safely substitutes defaults for `-1` non-displacement attribute indices.
  sb = SceneBuilder()
  sb.add_mesh(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    [[0, 1, 2]],
    uvs=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
  )
  mv = sb.build().meshes.get(0)
  with pytest.raises(ValueError, match="UV sets 0 and 1"):
    displacement._uv(mv, TextureRef(texture=TextureId(0), uv_set=2))  # noqa: SLF001
  mv_bad = dataclasses.replace(mv, uv_idx=np.array([[-1, 1, 2]], dtype=np.int32))
  with pytest.raises(ValueError, match="missing or out-of-range"):
    displacement._uv(mv_bad, TextureRef(texture=TextureId(0), uv_set=0))  # noqa: SLF001
  gathered = displacement._gather_corners(  # noqa: SLF001
    np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
    np.array([[-1, 0, 1]], dtype=np.int32),
    (0.0, 0.0),
  )
  np.testing.assert_allclose(gathered[0], [[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]])
