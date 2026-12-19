"""Targeted regression tests for P0/P1/PTX hardening across `raywarp/core/shade/`,
`raywarp/core/pipeline/derive/`, `raywarp/core/pipeline/worlds/`, and `pipeline/baked.py`.
"""

from __future__ import annotations

import math
import pathlib
import tempfile

import numpy as np
import pytest
import warp as wp
import warp._src.build as wp_build
from warp._src.context import ModuleBuilder

import raywarp as rw
from raywarp._base.records import record_field
from raywarp._base.types import ColorRule, tex_affine
from raywarp.core.pipeline.derive import fields as derive_fields
from raywarp.core.pipeline.worlds import optics as world_optics
from raywarp.core.shade.environment import fog as fog_lib
from raywarp.core.shade.environment import ibl as ibl_lib
from raywarp.core.shade.gi import basis as gi_basis
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import bvh as light_bvh
from raywarp.core.shade.lights import ltc as ltc_lib
from raywarp.core.shade.lights import pack as light_pack
from raywarp.core.shade.lights import portals as portals_lib
from raywarp.core.shade.lights import punctual as punctual_lib
from raywarp.core.shade.materials import brdf, maps, material, openpbr_lobes, texture
from raywarp.core.shade.reflections import local_probes

# ---------------------------------------------------------------------------
# 1. Direct hardware texture wrappers: CPU execution + sm_86 PTX 0 vprintf
# ---------------------------------------------------------------------------


@wp.kernel
def _sample_all_tex(
  t2: wp.Texture2D,
  t2_2: wp.Texture2D,
  t2_1: wp.Texture2D,
  t3: wp.Texture3D,
  out: wp.array1d[wp.vec4],
):
  a = texture.tex2d_lod_f4(t2, 0.5, 0.5, 0.0)
  b = texture.tex2d_f4(t2, 0.5, 0.5)
  c = texture.tex2d_f2(t2_2, 0.5, 0.5)
  d = texture.tex2d_f1(t2_1, 0.5, 0.5)
  e = texture.tex3d_f4(t3, 0.5, 0.5, 0.5)
  out[0] = a + b + wp.vec4(c[0], c[1], d, 0.0) + e


def test_direct_tex_wrappers_cpu_and_sm86_ptx_zero_vprintf() -> None:
  """`tex2d_lod_f4`/`tex2d_f4`/`tex2d_f2`/`tex2d_f1`/`tex3d_f4` match values on CPU and emit 0
  `vprintf` calls in NVRTC `sm_86` PTX."""
  dev = wp.get_device("cpu")
  t2 = wp.Texture2D(np.full((4, 4, 4), 0.25, np.float32), device=dev)
  t2_2 = wp.Texture2D(np.full((4, 4, 2), 0.5, np.float32), device=dev)
  t2_1 = wp.Texture2D(np.full((4, 4), 0.75, np.float32), device=dev)
  t3 = wp.Texture3D(np.full((4, 4, 4, 4), 0.1, np.float32), device=dev)
  out = wp.zeros(1, dtype=wp.vec4, device=dev)
  wp.launch(_sample_all_tex, dim=1, inputs=[t2, t2_2, t2_1, t3], outputs=[out], device=dev)
  np.testing.assert_allclose(out.numpy()[0], [1.1, 1.1, 1.35, 0.6], atol=1e-5)

  mod = _sample_all_tex.module
  opts = mod.resolve_options(wp.config, block_dim=256) | {"output_arch": 86, "block_dim": 256}
  builder = ModuleBuilder(mod, opts)
  cu_src = builder.codegen("cuda")
  with tempfile.TemporaryDirectory() as td:
    cu_path = pathlib.Path(td) / "tex_direct.cu"
    ptx_path = pathlib.Path(td) / "tex_direct.ptx"
    cu_path.write_text(cu_src)
    wp_build.build_cuda(
      str(cu_path),
      86,
      str(ptx_path),
      verify_fp=False,
      fast_math=True,
      fuse_fp=True,
      pch_dir=None,
      use_precompiled_headers=False,
    )
    ptx = ptx_path.read_text()
  assert ptx.count("vprintf") == 0
  assert "tex.level.2d" in ptx
  assert "tex.3d" in ptx


# ---------------------------------------------------------------------------
# 2. Textured RectLight specular with fuzz=False & coat_normal
# ---------------------------------------------------------------------------


def test_textured_rectlight_frame_sets_view_without_fuzz() -> None:
  """`ltc.make_frame_func(fuzz=False)` unconditionally sets `fr.view = view` so textured RectLight
  specular dominant-direction lookup never uses a zero view vector."""
  dev = wp.get_device("cpu")
  make_frame = ltc_lib.make_frame_func(
    specular_curve=False, clearcoat=True, fuzz=False, coat_normal=True, coat_layer=True
  )

  @wp.kernel
  def _check_frame(
    lit: punctual_lib.Lights,
    view: wp.vec3,
    out_view: wp.array1d[wp.vec3],
  ):
    lobes = material.Lobes()
    lobes.perceptual_roughness = 0.2
    lobes.alpha = 0.04
    lobes.f0 = wp.vec3(0.04)
    lobes.energy_comp = wp.vec3(1.0)
    fr = make_frame(lit, lobes, wp.vec3(0.0, 0.0, 1.0), view, 0.8)
    out_view[0] = fr.view

  lit = punctual_lib.Lights()
  lit.ltc_minv, lit.ltc_mag = ltc_lib.ltc_textures(dev)
  v_in = wp.vec3(0.0, -0.6, 0.8)
  out_view = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_check_frame, dim=1, inputs=[lit, v_in], outputs=[out_view], device=dev)
  np.testing.assert_allclose(out_view.numpy()[0], [0.0, -0.6, 0.8], atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Thin-walled foliage: energy conservation & back-lit shadow origin flip
# ---------------------------------------------------------------------------


def test_thin_walled_foliage_energy_conservation_and_backlit_shadow() -> None:
  """Thin-walled materials scale front `diffuse_color` by `(1 - subsurface_weight)` while keeping
  full back-lit transmission, and small-loop back-lit shadow rays trace from `back_origin` without
  self-intersecting the thin leaf."""
  dev = wp.get_device("cpu")
  dfg = ibl_lib.dfg_texture(dev)
  shading_lobes = material.make_shading_lobes(
    specular_curve=False, clearcoat=False, specular_layers=False, specular_weight=False, diffuse_roughness=False
  )

  @wp.kernel
  def _check_lobes(
    dfg_lut: wp.Texture2D,
    sss_w: float,
    out_front: wp.array1d[wp.vec3],
    out_base: wp.array1d[wp.vec3],
  ):
    s = material.Surface()
    s.base_color = wp.vec3(0.5, 0.8, 0.2)
    s.perceptual_roughness = 0.5
    s.reflectance = 0.5
    s.thin_walled = True
    s.subsurface_weight = sss_w
    s.subsurface_color = wp.vec3(1.0, 1.0, 1.0)
    lobes = shading_lobes(dfg_lut, s, 0.8)
    out_front[0] = lobes.diffuse_color
    out_base[0] = lobes.thin_walled_diffuse

  front = wp.zeros(1, dtype=wp.vec3, device=dev)
  base = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_check_lobes, dim=1, inputs=[dfg, 0.75], outputs=[front, base], device=dev)
  # `thin_walled_diffuse` stores dielectric transmission coupling `(1 - metallic) * (1 - E_spec)`
  # (not multiplied by `base_color`); `diffuse_color` is `(1 - sss_w) * coupling * base_color`.
  np.testing.assert_allclose(front.numpy()[0], base.numpy()[0] * np.array([0.5, 0.8, 0.2], dtype=np.float32) * 0.25, atol=1e-5)
  assert np.all(base.numpy()[0] > 0.9)

  # Full render with 1 back-lit directional light (uses `_make_small_loop` -> `_entry_evaluators`):
  # a thin leaf between camera and sun must transmit non-zero radiance (not self-shadow!).
  b = rw.SceneBuilder()
  leaf_mat = b.add_material(
    rw.Material(
      base_color=(0.3, 0.8, 0.2),
      specular_roughness=0.6,
      geometry_thin_walled=True,
      extras=rw.scene.OpenPbrExtras(subsurface_weight=0.8, subsurface_color=(0.8, 1.0, 0.4)),
    )
  )
  quad = b.add_mesh(
    [[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]],
    [[0, 1, 2], [0, 2, 3]],
  )
  b.add_instance("mesh", mesh=quad, material=leaf_mat, xform=np.eye(4, dtype=np.float32))
  # Sun shining from +Y toward -Y (behind the leaf seen from camera at -Y looking +Y).
  b.add_light(rw.Light.sun(direction=(0.0, -1.0, 0.0), illuminance=5.0))
  gpu = rw.upload(b.build(), device="cpu")
  cam = rw.CameraSpec(fovy=45.0)
  # Camera at (0, -2, 0) looking along +Y (camera -Z = +Y, +Y_cam = +Z, +X_cam = +X):
  # rotation +90 deg around +X maps (0,0,-1)->(0,1,0) and (0,1,0)->(0,0,1).
  cam_pose = wp.transform(wp.vec3(0.0, -2.0, 0.0), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * math.pi))
  settings = rw.RenderSettings(
    outputs=rw.settings.Outputs(hdr=rw.settings.FloatOutput()),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    shadows=rw.settings.Shadows(enabled=True),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(16, 16), settings=settings) as r:
    r.camera_pose.assign([[cam_pose]])
    out = r.render()
    assert out.hdr is not None
    center = out.hdr.numpy()[0, 0, 8, 8]
    assert np.all(np.isfinite(center))
    assert float(center[1]) > 0.2, f"Back-lit thin-walled leaf self-shadowed: {center}"


# ---------------------------------------------------------------------------
# 4. OpenPBR coat darkening with coat_ior=0.5 & white coat fast-path
# ---------------------------------------------------------------------------


def test_openpbr_coat_darkening_sub_unit_ior_and_white_transmittance() -> None:
  """`coat_ior=0.5` produces finite, bounded `coat_darkening` with no NaN/blowup, and white
  `coat_color` short-circuits `coat_transmittance` to `(1, 1, 1)`."""
  dev = wp.get_device("cpu")
  dfg = ibl_lib.dfg_texture(dev)
  shading_lobes = material.make_shading_lobes(
    specular_curve=False,
    clearcoat=True,
    specular_layers=False,
    specular_weight=False,
    diffuse_roughness=False,
    coat_layer=True,
  )

  @wp.kernel
  def _check_coat(
    dfg_lut: wp.Texture2D,
    out_dark: wp.array1d[wp.vec3],
    out_trans: wp.array1d[wp.vec3],
  ):
    s = material.Surface()
    s.bits = wp.static(1 << 16 | 1 << 17)
    s.base_color = wp.vec3(0.8, 0.2, 0.1)
    s.perceptual_roughness = 0.5
    s.reflectance = 0.5
    s.clearcoat = 1.0
    s.clearcoat_roughness = 0.1
    s.coat_openpbr = True
    s.coat_ior = 0.5
    s.coat_darkening = 1.0
    s.coat_color = wp.vec3(1.0, 1.0, 1.0)
    s.coat_nov = 0.7
    s.coat_normal = wp.vec3(0.0, 0.0, 1.0)
    lobes = shading_lobes(dfg_lut, s, 0.7)
    out_dark[0] = lobes.coat_darkening
    out_trans[0] = material.coat_transmittance(wp.vec3(1.0, 1.0, 1.0), 1.5, 0.5, 0.7)

  dark = wp.zeros(1, dtype=wp.vec3, device=dev)
  trans = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_check_coat, dim=1, inputs=[dfg], outputs=[dark, trans], device=dev)
  d = dark.numpy()[0]
  assert np.all(np.isfinite(d)) and np.all(d > 0.0) and np.all(d <= 1.01), d
  np.testing.assert_array_equal(trans.numpy()[0], [1.0, 1.0, 1.0])


# ---------------------------------------------------------------------------
# 6. WorldOptics modulo indexing, alpha=True switch, tinted glass shadows
# ---------------------------------------------------------------------------


def test_world_optics_modulo_indexing_alpha_switch_and_tinted_glass_shadows() -> None:
  """`compose_optics` uses modulo indexing (`w % shape[0]`), preserves tinted glass shadow
  transmittance when `instance_color` is non-white, and `switched(..., alpha=True)` enables
  per-world optics."""
  dev = wp.get_device("cpu")
  # Verify `switched(..., alpha=True)` on a scene with a glass material.
  b = rw.SceneBuilder()
  glass = b.add_material(rw.Material(transmission_weight=1.0, specular_ior=1.5))
  b.add_instance("box", material=glass, size=(0.2, 0.2, 0.2), xform=np.eye(4, dtype=np.float32))
  gpu = rw.upload(b.build(), device="cpu")
  assert world_optics.switched(gpu, {"material.base_color"}, alpha=False) is None
  assert world_optics.switched(gpu, {"material.base_color"}, alpha=True) is not None

  # Verify `compose_optics` modulo indexing & non-white tinted glass shadow transmittance.
  nworld, ninst = 4, 1
  medium = wp.array([wp.vec4(0.0, 0.0, 0.0, 1.5)], dtype=wp.vec4, device=dev)
  volume = wp.array([0], dtype=wp.int32, device=dev)
  see_alpha = wp.array([0.0], dtype=float, device=dev)  # full glass transmission
  transmissive = wp.array([1], dtype=wp.int32, device=dev)
  doubled = wp.array([0], dtype=wp.int32, device=dev)
  closed = wp.array([1], dtype=wp.int32, device=dev)
  chord = wp.array([0.0], dtype=float, device=dev)
  no_shadow = wp.array([0], dtype=wp.int32, device=dev)
  inst_mat = wp.zeros((1, ninst), dtype=int, device=dev)
  # 2-row instance_color indexed across 4 worlds -> world 2 wraps to row 0, world 3 to row 1.
  inst_col = wp.array(
    [[wp.vec4(0.9, 0.1, 0.1, 1.0)], [wp.vec4(0.1, 0.9, 0.1, 1.0)]],
    dtype=wp.vec4,
    device=dev,
  )
  mat_base = wp.array([[wp.vec4(1.0, 1.0, 1.0, 1.0)]], dtype=wp.vec4, device=dev)
  spec_ior = wp.array([[1.5]], dtype=float, device=dev)
  shadow_out = wp.zeros(nworld * ninst, dtype=wp.vec3, device=dev)
  optics_out = wp.zeros((nworld * ninst, 1), dtype=wp.vec4, device=dev)
  twosided_out = wp.zeros(nworld * ninst, dtype=int, device=dev)

  wp.launch(
    world_optics.compose_optics,
    dim=(nworld, ninst),
    inputs=[
      medium,
      volume,
      see_alpha,
      transmissive,
      doubled,
      closed,
      chord,
      no_shadow,
      inst_mat,
      inst_col,
      mat_base,
      spec_ior,
      int(ColorRule.TINT),
      0,
      1,
    ],
    outputs=[shadow_out, optics_out, twosided_out],
    device=dev,
  )
  sh = shadow_out.numpy()
  # Tinted glass casts colored non-black shadow!
  assert sh[0, 0] > 0.7 and sh[0, 1] < 0.15
  assert sh[1, 1] > 0.7 and sh[1, 0] < 0.15
  # Modulo wrap: world 2 == world 0, world 3 == world 1 (not clamped to row 1!).
  np.testing.assert_allclose(sh[2], sh[0], atol=1e-6)
  np.testing.assert_allclose(sh[3], sh[1], atol=1e-6)


# ---------------------------------------------------------------------------
# 7. Worlds validation: negative fog.range & per-world instance.material=999
# ---------------------------------------------------------------------------


def test_validation_catches_negative_fog_range_and_per_world_bad_material_id() -> None:
  """Validation catches negative `fog.range` and out-of-range `instance.material` (999 and -2) in
  world 1 even when `instance.pos` is static (1-row)."""
  b = rw.SceneBuilder()
  m0 = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  b.add_instance("box", material=m0, size=(0.5, 0.5, 0.5), xform=np.eye(4, dtype=np.float32))
  b.add_light(rw.Light.sun((0.0, 0.0, -1.0), illuminance=2.0))
  gpu = rw.upload(b.build(), device="cpu")
  cam = rw.CameraSpec(fovy=45.0)
  pose = wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity())

  # Negative fog.range in world 1 raises on next validated frame.
  with rw.Renderer(
    gpu,
    nworld=2,
    cameras=[cam],
    resolution=(8, 8),
    per_world=rw.PerWorld(env=["fog.range"]),
  ) as r:
    r.camera_pose.assign([[pose], [pose]])
    r.per_world["fog.range"].assign(np.array([[0.0, 10.0, 0.0], [0.0, 10.0, -0.5]], dtype=np.float32))
    r.render()
    with pytest.raises(ValueError, match=r"fog\.range"):
      r.render()

  # Out-of-range per-world instance.material=999 and -2 in world 1 (with 1-row static poses!).
  for bad_id in (999, -2):
    with rw.Renderer(
      gpu,
      nworld=2,
      cameras=[cam],
      resolution=(8, 8),
      per_world=rw.PerWorld(material=["instance.material"]),
    ) as r:
      r.camera_pose.assign([[pose], [pose]])
      r.per_world["instance.material"].assign(np.array([[0], [bad_id]], dtype=np.int32))
      r.render()
      with pytest.raises(ValueError, match=r"instance\.material"):
        r.render()

  assert derive_fields.DERIVED_SLOTS["material.coat_eta"] == "material.coat_ior"


# ---------------------------------------------------------------------------
# 8. NaN / Inf guards, Light BVH > 90 deg spot, Basis GI emissive split, P1 wins
# ---------------------------------------------------------------------------


@wp.kernel
def _check_guards(
  out_probe_dir: wp.array1d[wp.vec3],
  out_area_rad: wp.array1d[wp.vec3],
  out_fog: wp.array1d[float],
  out_vndf: wp.array1d[wp.vec3],
  out_oklch: wp.array1d[wp.vec4],
  out_cone: wp.array1d[float],
  out_fon: wp.array1d[float],
):
  # local_probes zero-length guard: hit_p == probe_pos must return direction, not NaN.
  out_probe_dir[0] = local_probes.parallax_box_direction(
    wp.vec3(1.0, 0.0, 0.0),
    wp.vec3(1.0, 0.0, 0.0),
    wp.vec3(1.0, 0.0, 0.0),
    wp.vec3(-1.0, -1.0, -1.0),
    wp.vec3(1.0, 1.0, 1.0),
  )
  # pack.area_radiance zero width/height returns 0.
  out_area_rad[0] = light_pack.area_radiance(
    wp.static(area_lights.SHAPE_RECT), 0.1, wp.vec2(0.0, 1.0), wp.vec3(1.0), 100.0
  )
  # fog_amount negative haze & negative distance stays in [0, 1].
  out_fog[0] = fog_lib.fog_amount(wp.vec3(0.0, 10.0, -5.0), -3.0)
  # sample_ggx_vndf_cap with degenerate alpha=0 returns finite normal.
  out_vndf[0] = brdf.sample_ggx_vndf_cap(wp.vec3(0.0, 0.0, 1.0), 0.0, 0.0, 0.5, 0.999999)
  # OKLCH rotation of white/unit color stays in [0, 1].
  ident = tex_affine(1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
  out_oklch[0] = maps.color_texel_map(ident, 1.2, wp.vec4(1.0, 1.0, 0.98, 1.0))
  # cone_factor inner-cone fast path matches exact value.
  lit = punctual_lib.Light()
  lit.cos_outer = math.cos(0.8)
  lit.cos_inner = math.cos(0.5)
  lit.cone_start = 0.5
  lit.cone_scale = 1.0 / (0.8 - 0.5)
  out_cone[0] = punctual_lib.cone_factor(lit, math.cos(0.2))
  # _fon_loss_factor fast acos matches exact formula within 1e-4.
  out_fon[0] = openpbr_lobes._fon_loss_factor(0.5)


def test_nan_guards_bvh_wide_spot_portals_and_basis_emissive_split() -> None:
  """Verifies `local_probes` zero-length guard, zero-extent area radiance, negative fog clamp,
  degenerate VNDF guard, OKLCH unit clamp, cone inner early-out, `_fon_loss_factor` fast acos,
  wide spotlight (> 90 deg) BVH cone, coplanar portal fallback, and Basis GI emissive separation."""
  dev = wp.get_device("cpu")
  out_probe = wp.zeros(1, dtype=wp.vec3, device=dev)
  out_area = wp.zeros(1, dtype=wp.vec3, device=dev)
  out_fog = wp.zeros(1, dtype=float, device=dev)
  out_vndf = wp.zeros(1, dtype=wp.vec3, device=dev)
  out_oklch = wp.zeros(1, dtype=wp.vec4, device=dev)
  out_cone = wp.zeros(1, dtype=float, device=dev)
  out_fon = wp.zeros(1, dtype=float, device=dev)
  wp.launch(
    _check_guards,
    dim=1,
    inputs=[],
    outputs=[out_probe, out_area, out_fog, out_vndf, out_oklch, out_cone, out_fon],
    device=dev,
  )
  np.testing.assert_allclose(out_probe.numpy()[0], [1.0, 0.0, 0.0], atol=1e-6)
  np.testing.assert_array_equal(out_area.numpy()[0], [0.0, 0.0, 0.0])
  assert 0.0 <= float(out_fog.numpy()[0]) <= 1.0
  assert np.all(np.isfinite(out_vndf.numpy()[0]))
  ok = out_oklch.numpy()[0]
  assert np.all(np.isfinite(ok)) and np.all(ok[:3] >= 0.0) and np.all(ok[:3] <= 1.0)
  assert float(out_cone.numpy()[0]) == 1.0
  # Compare `_fon_loss_factor(0.5)` against exact `acos(0.5)` formula.
  c = 0.5
  s = math.sqrt(1.0 - c * c)
  g = s * (math.acos(c) - s * c) + (2.0 / 3.0) * (s * c * (1.0 + s + s * s) / (1.0 + s) - s)
  exact_fon = max((0.5 - 2.0 / (3.0 * math.pi)) - g / math.pi, 0.0)
  assert abs(float(out_fon.numpy()[0]) - exact_fon) < 1e-4

  # Light BVH wide spotlight (> 90 deg, cos_outer = -0.5) must NOT build a narrow < 90 deg cone.
  nodes, _order = light_bvh.build_light_bvh_host(
    pos=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
    direction=np.array([[0.0, 0.0, -1.0]], dtype=np.float32),
    flux=np.array([10.0], dtype=np.float32),
    cos_outer=np.array([-0.5], dtype=np.float32),
  )
  axis_cos = np.asarray(record_field(nodes, "axis_cone")[0], dtype=np.float32)
  assert np.all(axis_cos == 0.0), f"Wide spotlight >90 deg got narrow cone: {axis_cos}"

  # Coplanar portal MIS fallback returns finite unit direction and unbiased 0.0 weight.
  @wp.kernel
  def _check_coplanar_portal(
    table: portals_lib.PortalTable,
    out_d: wp.array1d[wp.vec3],
    out_w: wp.array1d[float],
  ):
    d, wt = portals_lib.sample_hemisphere_mis(table, wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 1.0), 0.05, 0.4, 0.6)
    out_d[0] = d
    out_w[0] = wt

  p = portals_lib.Portal()
  p.center = wp.vec3(0.0, 0.0, 0.0)
  p.axis_x = wp.vec3(1.0, 0.0, 0.0)
  p.axis_y = wp.vec3(0.0, 1.0, 0.0)
  p.normal = wp.vec3(0.0, 0.0, 1.0)
  p.half = wp.vec2(1.0, 1.0)
  ptable = portals_lib.PortalTable()
  ptable.portals = wp.array([p], dtype=portals_lib.Portal, device=dev)
  ptable.nportal = 1
  out_d = wp.zeros(1, dtype=wp.vec3, device=dev)
  out_w = wp.zeros(1, dtype=float, device=dev)
  wp.launch(_check_coplanar_portal, dim=1, inputs=[ptable], outputs=[out_d, out_w], device=dev)
  assert np.all(np.isfinite(out_d.numpy()[0])) and float(out_w.numpy()[0]) == 0.0

  # Basis GI reserves separate sky_group and emissive_group so env_intensity=0 keeps emissive=1.
  group_of, nbasis, _is_unit = gi_basis.assign_basis_groups(1, np.array([5.0], dtype=np.float32))
  assert nbasis == 3  # 1 light + 1 sky + 1 emissive
  assert int(group_of[0]) == 0
  packed = wp.zeros((1, 1), dtype=punctual_lib.Light, device=dev)
  g_wp = wp.array(group_of, dtype=wp.int32, device=dev)
  unit_wp = wp.array([1, 0, 0], dtype=wp.int32, device=dev)
  auth_wp = wp.zeros(3, dtype=wp.vec3, device=dev)
  env_zero = wp.array([0.0], dtype=float, device=dev)
  weights = wp.zeros((1, 3), dtype=wp.vec3, device=dev)
  wp.launch(
    gi_basis.update_basis_weights,
    dim=1,
    inputs=[packed, g_wp, unit_wp, auth_wp, env_zero, 1.0, 1.0, 3, 1],
    outputs=[weights],
    device=dev,
  )
  w_np = weights.numpy()[0]
  np.testing.assert_allclose(w_np[1], [0.0, 0.0, 0.0], atol=1e-6)  # sky dimmed to 0
  np.testing.assert_allclose(w_np[2], [1.0, 1.0, 1.0], atol=1e-6)  # emissive stays 1
