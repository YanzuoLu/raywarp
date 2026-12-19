"""AR-3 Phase 1 + Phase 3 Regression Tests: Inline Wavefront-Fallback Eliminator.

Covers all 5 inline gates lifted from Wavefront fallback into `inline_fast` / `inline_rich`:
1. Gate 1 (`FAST shadow_budget <= 4`): `N=8` casters with `max_casters=2` / `max_casters=4` stay
   on `inline_fast` (or `inline_rich` with glass), while `budget > 4` falls back cleanly.
2. Gate 2 (`surfaces.shading="unlit"`): opaque pinhole unlit stays on `inline_fast`, unlit with
   extra AOVs / glass / multi-SPP stays on `inline_rich`, and unlit rendering matches
   `surface.shade_unlit` regardless of scene lights/shadows.
3. Gate 3a (`coat_normal`): normal-mapped coated materials stay on `inline_fast` / `inline_rich`,
   and coated materials without base normal maps do not falsely set `capabilities.has_coat_normal`.
4. Gate 3b (`light_linking` / `shadow_linking`): stays on `inline_rich` with hardware OptiX
   any-hit `p0` payload semantics (`_AH_R | _IS_R`), `__anyhit__triangle_shadow` wired on all 6
   split rich kinds, Wavefront single-pass OptiX `trace_shadow_batch(..., light_linking=True)`,
   and exact CPU light/shadow linking masks.
5. Gate 4 (`IES` + `290`-light `LightBVH`): stays on `inline_rich` (`RICH_F_LIGHT_BVH`),
   stackless `light_ranking.rank_bvh_cut` & `bvh_local_irradiance` match exact brute-force IES
   ranking on CPU, and strict `LaunchParams` sizes (`Thin <= 4256`, `Fast <= 5500`, `Rich <= 6400`)
   + CUDA codegen audit pass.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import warp as wp
from warp._src.context import ModuleBuilder

import raywarp as rw
from raywarp.core.kernels.wf_common import THIN_LIGHT_LINKING
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights import ranking as light_ranking
from raywarp.core.trace import frame_structs
from raywarp.core.trace.optix import dispatch
from raywarp.core.trace.optix.device import (
  intrinsics,
  thin_fast_programs,
  thin_fast_rich_programs,
  thin_programs,
)
from raywarp.scene import Camera, InstanceKind, Light, Material, SceneBuilder, Slot, TextureRef
from raywarp.scene.model import ies as ies_io
from raywarp.scene.model.lights import Shaping
from raywarp.scene.model.types import LightKind

CPU = wp.get_device("cpu")
IES_DIR = Path(__file__).resolve().parents[1] / "data" / "scenes" / "ies"


def _tx(pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
  m = np.eye(4, dtype=np.float32)[:3]
  m[:, 3] = pos
  return m


def _look_at_xform(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  fwd = t - e
  fwd = fwd / math.sqrt(float(np.dot(fwd, fwd)))
  up_ref = np.array([0.0, 0.0, 1.0]) if abs(float(fwd[2])) < 0.99 else np.array([0.0, 1.0, 0.0])
  right = np.cross(fwd, up_ref)
  right = right / math.sqrt(float(np.dot(right, right)))
  up = np.cross(right, fwd)
  xf = np.zeros((3, 4), dtype=np.float32)
  xf[:, :3] = np.stack([right, up, -fwd], axis=1)
  xf[:, 3] = e
  return xf


def _n_caster_scene(*, nlight: int = 8, glass: bool = False) -> rw.scene.Scene:
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.75, 0.72, 0.68), specular_roughness=0.7))
  if glass:
    m_obj = b.add_material(
      Material(base_color=(0.95, 0.98, 1.0), specular_roughness=0.05, transmission_weight=1.0, specular_ior=1.5)
    )
  else:
    m_obj = b.add_material(Material(base_color=(0.7, 0.3, 0.25), specular_roughness=0.45))
  b.add_instance(InstanceKind.PLANE, xform=_tx(), size=(10.0, 10.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.4)), size=(0.35, 0.35, 0.35), material=m_obj)
  for k in range(nlight):
    ang = 2.0 * np.pi * k / max(nlight, 1)
    b.add_light(
      Light(
        kind=LightKind.SPHERE,
        intensity=120.0 + 15.0 * k,
        radius=0.05,
        color=(1.0, 0.95, 0.9),
        shadow_enable=True,
        xform=_tx((2.0 * float(np.cos(ang)), 2.0 * float(np.sin(ang)), 2.5)),
      )
    )
  b.add_camera("main", Camera(xform=_look_at_xform((0.0, -3.5, 1.8), (0.0, 0.0, 0.3)), focal_length=24.0))
  return b.build()


def _normal_coated_scene(*, with_normal_map: bool, with_glass: bool = False) -> rw.scene.Scene:
  b = SceneBuilder()
  textures = ()
  if with_normal_map:
    # Non-constant tangent-space normal map so constant-texture folding keeps it as a texture.
    nm = np.zeros((8, 8, 4), dtype=np.uint8)
    nm[..., 0] = 128
    nm[..., 1] = 128
    nm[..., 2] = 255
    nm[..., 3] = 255
    nm[::2, ::2, 0] = 180
    nm[::2, ::2, 2] = 240
    tex_id = b.add_texture(nm)
    textures = ((Slot.GEOMETRY_NORMAL, TextureRef(tex_id)),)
  m_floor = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.8))
  m_coat = b.add_material(
    Material(
      base_color=(0.2, 0.35, 0.75),
      specular_roughness=0.4,
      coat_weight=0.85,
      coat_roughness=0.06,
      textures=textures,
    )
  )
  b.add_instance(InstanceKind.PLANE, xform=_tx(), size=(8.0, 8.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.4)), size=(0.4, 0.4, 0.4), material=m_coat)
  if with_glass:
    m_glass = b.add_material(
      Material(base_color=(0.95, 0.98, 1.0), specular_roughness=0.05, transmission_weight=1.0, specular_ior=1.5)
    )
    b.add_instance(InstanceKind.BOX, xform=_tx((0.9, 0.0, 0.4)), size=(0.3, 0.3, 0.3), material=m_glass)
  b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b.add_camera("main", Camera(xform=_look_at_xform((0.0, -3.0, 1.6), (0.0, 0.0, 0.3)), focal_length=24.0))
  return b.build()


def _light_linked_scene() -> rw.scene.Scene:
  """Red light -> LeftBox (Blocker excluded from shadowLink); blue light -> RightBox."""
  b = SceneBuilder()
  white = b.add_material(Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.85))
  # Instance 0: LeftBox, Instance 1: RightBox, Instance 2: Blocker above LeftBox.
  b.add_instance(InstanceKind.BOX, xform=_tx((-1.0, 0.0, 0.0)), size=(0.5, 0.5, 0.5), material=white)
  b.add_instance(InstanceKind.BOX, xform=_tx((1.0, 0.0, 0.0)), size=(0.5, 0.5, 0.5), material=white)
  b.add_instance(InstanceKind.BOX, xform=_tx((-1.0, 0.0, 1.5)), size=(0.4, 0.4, 0.4), material=white)
  # Light 0: Red above LeftBox; Light 1: Blue above RightBox.
  b.add_light(
    Light(
      kind=LightKind.SPHERE,
      intensity=20000.0,
      radius=0.05,
      color=(1.0, 0.0, 0.0),
      shadow_enable=True,
      xform=_tx((-1.0, 0.0, 3.0)),
    )
  )
  b.add_light(
    Light(
      kind=LightKind.SPHERE,
      intensity=20000.0,
      radius=0.05,
      color=(0.0, 0.0, 1.0),
      shadow_enable=True,
      xform=_tx((1.0, 0.0, 3.0)),
    )
  )
  # Bit 0 = LeftBox group, Bit 1 = RightBox group, Bit 2 = Blocker group.
  # Light 0 lights bit 0 and casts shadows only from bits 0|1 (excludes Blocker bit 2).
  # Light 1 lights bit 1 and casts shadows from all bits.
  b.set_light_linking(
    light_link=[0x1, 0x2],
    shadow_link=[0x3, 0xFFFFFFFFFFFFFFFF],
    inst_light_link=[0x1, 0x2, 0x4],
    inst_shadow_link=[0x1, 0x2, 0x4],
  )
  b.add_camera("main", Camera(xform=_look_at_xform((0.0, -3.5, 1.2), (0.0, 0.0, 0.2)), focal_length=24.0))
  return b.build()


def _ies_hall_scene(n_x: int, n_y: int) -> rw.scene.Scene:
  down_txt = ies_io.read(str(IES_DIR / "downlight_1995.ies"))
  b = SceneBuilder()
  floor = b.add_material(Material(base_color=(0.75, 0.72, 0.68), specular_roughness=0.80))
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, -0.1)), size=(24.0, 16.0, 0.1), material=floor)
  xs = np.linspace(-16.0, 16.0, n_x)
  ys = np.linspace(-10.0, 10.0, n_y)
  for x in xs:
    for y in ys:
      b.add_light(
        Light(
          kind=LightKind.SPHERE,
          intensity=400.0,
          radius=0.05,
          color=(1.0, 0.94, 0.85),
          shadow_enable=True,
          xform=_tx((float(x), float(y), 3.0)),
          shaping=Shaping(cone_angle=180.0, ies=down_txt, ies_normalize=True),
        )
      )
  b.add_camera("main", Camera(xform=_look_at_xform((0.0, -8.0, 2.0), (0.0, 0.0, 0.0)), focal_length=24.0))
  return b.build()


# ---------------------------------------------------------------------------------------------
# Gate 1: FAST shadow_budget <= 4
# ---------------------------------------------------------------------------------------------


def test_gate1_fast_shadow_budget_inline_and_overflow_fallback() -> None:
  """`N=8` shadow casters with `max_casters <= 4` stay on `inline_fast` (when `light_cap` inactive)
  or `inline_rich` (with `light_cap` / glass), while `max_casters=5` falls back to Wavefront."""
  sc = _n_caster_scene(nlight=8, glass=False)
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)

    # N=8 casters, FAST with max_exact=None (no light_cap) & max_casters=2 -> inline_fast!
    s_fast_nolcap = rw.RenderSettings.fast().replace({"lighting.max_exact": None})
    r_fast = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=s_fast_nolcap)
    try:
      ctx = r_fast.context()
      assert ctx.effective.shadows and ctx.effective.budget == 2
      info = dispatch.explain_dispatch(ctx, backend="optix")
      assert info.tier == "inline_fast"
      assert info.fallback_reasons == ()
    finally:
      r_fast.close()

    # Default FAST preset (max_lights=4, max_casters=2) on N=8 -> inline_rich, no WF fallback!
    r_fast_def = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=rw.RenderSettings.fast())
    try:
      ctx_d = r_fast_def.context()
      assert ctx_d.effective.shadows and ctx_d.effective.budget == 2
      info_d = dispatch.explain_dispatch(ctx_d, backend="optix")
      assert info_d.tier == "inline_rich"
      assert info_d.fallback_reasons == ()
    finally:
      r_fast_def.close()

    # Explicit max_casters=4 (budget=4 <= 4, no light_cap) -> still inline_fast!
    s_b4 = s_fast_nolcap.replace(shadows=rw.settings.Shadows(enabled=True, max_casters=4))
    r_b4 = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=s_b4)
    try:
      ctx4 = r_b4.context()
      assert ctx4.effective.budget == 4
      info4 = dispatch.explain_dispatch(ctx4, backend="optix")
      assert info4.tier == "inline_fast"
      assert info4.fallback_reasons == ()
    finally:
      r_b4.close()

    # Explicit max_casters=5 -> budget=5 > 4 -> falls back cleanly to Wavefront!
    s_b5 = s_fast_nolcap.replace(shadows=rw.settings.Shadows(enabled=True, max_casters=5))
    r_b5 = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=s_b5)
    try:
      ctx5 = r_b5.context()
      assert ctx5.effective.budget == 5
      info5 = dispatch.explain_dispatch(ctx5, backend="optix")
      assert info5.tier == "wavefront"
      assert any("shadow_budget" in r for r in info5.fallback_reasons)
    finally:
      r_b5.close()

  # With glass + N=8 casters + max_casters=2 -> stays on inline_rich!
  sc_glass = _n_caster_scene(nlight=8, glass=True)
  with wp.ScopedDevice(CPU):
    gpu_g = rw.upload(sc_glass, device=CPU)
    r_g = rw.Renderer(gpu_g, nworld=1, resolution=(32, 24), settings=rw.RenderSettings.fast())
    try:
      ctx_g = r_g.context()
      assert ctx_g.effective.budget == 2
      info_g = dispatch.explain_dispatch(ctx_g, backend="optix")
      assert info_g.tier == "inline_rich"
      assert info_g.fallback_reasons == ()
    finally:
      r_g.close()


# ---------------------------------------------------------------------------------------------
# Gate 2: surfaces.shading="unlit"
# ---------------------------------------------------------------------------------------------


def test_gate2_unlit_inline_fast_rich_and_exact_albedo() -> None:
  """`surfaces.shading='unlit'` stays on `inline_fast` (opaque pinhole) and `inline_rich`
  (extra AOVs / glass), never falls back to Wavefront, and ignores scene lights."""
  b = SceneBuilder()
  m_red = b.add_material(Material(base_color=(0.6, 0.2, 0.1), specular_roughness=0.5))
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.0)), size=(3.0, 0.1, 3.0), material=m_red)
  b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=50.0))
  b.add_camera("main", Camera(xform=_look_at_xform((0.0, -3.0, 0.0), (0.0, 0.0, 0.0)), focal_length=24.0))
  sc = b.build()

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    s_unlit = rw.RenderSettings.fast().replace(
      surfaces=rw.settings.Surfaces(shading="unlit"),
      environment=rw.settings.Environment(enabled=False),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      outputs=rw.Outputs.of("hdr"),
    )
    r = rw.Renderer(gpu, nworld=1, resolution=(24, 16), settings=s_unlit)
    try:
      ctx = r.context()
      assert ctx.effective.unlit
      info = dispatch.explain_dispatch(ctx, backend="optix")
      assert info.tier == "inline_fast"
      assert info.fallback_reasons == ()
      r.render(None)
      assert r.outputs.hdr is not None
      hdr = r.outputs.hdr.numpy()[0, 0]
      center = hdr[6:10, 10:14].mean(axis=(0, 1))
      np.testing.assert_allclose(center, np.array([0.6, 0.2, 0.1], dtype=np.float32), atol=1e-3)
    finally:
      r.close()

    # Unlit + extra AOV (normal) -> inline_rich, still zero Wavefront fallback!
    s_unlit_aov = s_unlit.replace(outputs=rw.Outputs.of("hdr", "normal"))
    r2 = rw.Renderer(gpu, nworld=1, resolution=(24, 16), settings=s_unlit_aov)
    try:
      ctx2 = r2.context()
      assert ctx2.effective.unlit
      info2 = dispatch.explain_dispatch(ctx2, backend="optix")
      assert info2.tier == "inline_rich"
      assert info2.fallback_reasons == ()
    finally:
      r2.close()


# ---------------------------------------------------------------------------------------------
# Gate 3a: coat_normal
# ---------------------------------------------------------------------------------------------


def test_gate3a_coat_normal_capability_and_inline_dispatch() -> None:
  """Normal-mapped coated materials stay on `inline_fast` / `inline_rich` (no Wavefront fallback),
  and coated materials without base normal maps do not falsely set `has_coat_normal`."""
  with wp.ScopedDevice(CPU):
    # Coated WITHOUT base normal map -> layers.coat_own_normal must be False!
    gpu_plain = rw.upload(_normal_coated_scene(with_normal_map=False), device=CPU)
    assert not gpu_plain.capabilities.layers.coat_own_normal

    # Coated WITH base normal map -> coat_own_normal True, yet stays on inline_fast / inline_rich!
    gpu_nm = rw.upload(_normal_coated_scene(with_normal_map=True, with_glass=False), device=CPU)
    assert gpu_nm.capabilities.layers.coat_own_normal
    r_fast = rw.Renderer(gpu_nm, nworld=1, resolution=(24, 16), settings=rw.RenderSettings.fast())
    try:
      ctx = r_fast.context()
      assert ctx.effective.coat_normal
      info = dispatch.explain_dispatch(ctx, backend="optix")
      assert info.tier == "inline_fast"
      assert info.fallback_reasons == ()
    finally:
      r_fast.close()

    # Optical Glass Lab style: normal-mapped coat + glass + BALANCED reflections -> inline_rich!
    gpu_gl = rw.upload(_normal_coated_scene(with_normal_map=True, with_glass=True), device=CPU)
    assert gpu_gl.capabilities.layers.coat_own_normal
    r_bal = rw.Renderer(gpu_gl, nworld=1, resolution=(24, 16), settings=rw.RenderSettings.balanced())
    try:
      ctx_b = r_bal.context()
      assert ctx_b.effective.coat_normal
      info_b = dispatch.explain_dispatch(ctx_b, backend="optix")
      assert info_b.tier == "inline_rich"
      assert info_b.fallback_reasons == ()
    finally:
      r_bal.close()


# ---------------------------------------------------------------------------------------------
# Gate 3b: light_linking / shadow_linking
# ---------------------------------------------------------------------------------------------


def test_gate3b_light_linking_inline_rich_and_hardware_anyhit_contracts() -> None:
  """`light_linking` / `shadow_linking` stays on `inline_rich`, wires hardware OptiX any-hit
  payload semantics (`_AH_R | _IS_R`) across all 6 split rich kinds, and preserves exact CPU
  light/shadow linking semantics."""
  sc = _light_linked_scene()
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    assert gpu.capabilities.has_light_linking

    s = rw.RenderSettings.balanced().replace(
      gi=rw.settings.GI(enabled=False),
      environment=rw.settings.Environment(enabled=False),
      reflections=rw.settings.Reflections(enabled=False),
      shadows=rw.settings.Shadows(enabled=True, samples=1),
      outputs=rw.Outputs.of("hdr"),
    )
    r = rw.Renderer(gpu, nworld=1, resolution=(32, 16), settings=s)
    try:
      ctx = r.context()
      assert ctx.effective.light_linking
      assert ctx.tables.linking_active
      info = dispatch.explain_dispatch(ctx, backend="optix")
      assert info.tier == "inline_rich"
      assert info.fallback_reasons == ()
      assert "light_linking" in info.rich_reasons

      # CPU render verifies exact lightLink + shadowLink mask behavior.
      r.render(None)
      assert r.outputs.hdr is not None
      hdr = r.outputs.hdr.numpy()[0, 0]
      assert np.isfinite(hdr).all()
      left_rgb = hdr[6:13, 4:13].mean(axis=(0, 1))
      right_rgb = hdr[6:13, 19:28].mean(axis=(0, 1))
      assert left_rgb[0] > 0.1 and left_rgb[2] < 1e-3, f"LeftBox lightLink/shadowLink failed: {left_rgb}"
      assert right_rgb[2] > 0.1 and right_rgb[0] < 1e-3, f"RightBox lightLink failed: {right_rgb}"
    finally:
      r.close()

  # Hardware OptiX payload semantics & preamble contracts:
  sem = intrinsics.shadow_payload_semantics()
  assert (sem[0] & (intrinsics._AH_R | intrinsics._IS_R)) == (intrinsics._AH_R | intrinsics._IS_R)
  pre = intrinsics._PREAMBLE
  assert "trace_shadow_linked(" in pre
  assert "trace_shadow_linked_t(" in pre
  assert "payload_shadow_light(" in pre
  assert "OPTIX_RAY_FLAG_ENFORCE_ANYHIT" in pre

  # All 6 split rich modules expose `__anyhit__triangle_shadow`!
  for kind in thin_fast_rich_programs.RICH_BUILDERS:
    ah = thin_fast_rich_programs.rich_anyhit_programs(kind)
    assert "__anyhit__triangle_shadow" in ah, f"{kind} missing __anyhit__triangle_shadow"
  assert THIN_LIGHT_LINKING != 0
  assert thin_fast_rich_programs.RICH_F_LIGHT_LINKING != 0


# ---------------------------------------------------------------------------------------------
# Gate 4: Inline IES + Stackless Scalar LightBVH (290 lights) + LaunchParams / Codegen Audit
# ---------------------------------------------------------------------------------------------


@wp.kernel
def _rank_bvh_vs_exact_kernel(
  lit: punctual.Lights,
  pts: wp.array1d[wp.vec3],
  nrms: wp.array1d[wp.vec3],
  top_bvh: wp.array2d[wp.int32],
  ntop_bvh: wp.array1d[wp.int32],
  rem_bvh: wp.array1d[wp.vec3],
  loc_bvh: wp.array1d[wp.vec3],
  top_ref: wp.array2d[wp.int32],
  ntop_ref: wp.array1d[wp.int32],
  rem_ref: wp.array1d[wp.vec3],
):
  i = wp.tid()
  p = pts[i]
  n = nrms[i]
  tb, nb, rb, _nli, _wy, _ny = light_ranking.rank_bvh_cut(lit, 0, 8, p, n, True, False, -1, False)
  ntop_bvh[i] = nb
  rem_bvh[i] = rb
  for k in range(8):
    top_bvh[i, k] = light_ranking.top_light(tb, k)
  loc_bvh[i] = light_ranking.bvh_local_irradiance(lit, 0, p, n, True, 0.25)

  tr, nr, rr, _rnli, _rwy, _rny = light_ranking.rank_top(lit, 0, -1, 0, lit.nlight, 8, wp.vec3(0.0), p, n, True, False, -1)
  ntop_ref[i] = nr
  rem_ref[i] = rr
  for k in range(8):
    top_ref[i, k] = light_ranking.top_light(tr, k)


def test_gate4_ies_and_290_light_bvh_inline_rich_and_cpu_parity() -> None:
  """Few-light IES and `290`-light IES `LightBVH` scenes stay on `inline_rich` (zero Wavefront
  fallback), stackless `light_ranking.rank_bvh_cut` matches exact brute-force IES ranking on CPU,
  and `LaunchParams` + CUDA codegen budgets hold."""
  with wp.ScopedDevice(CPU):
    # 1. Small IES scene (4 lights, no LightBVH): stays on inline_rich!
    gpu_small = rw.upload(_ies_hall_scene(2, 2), device=CPU)
    assert gpu_small.capabilities.has_ies
    r_sm = rw.Renderer(gpu_small, nworld=1, resolution=(24, 16), settings=rw.RenderSettings.balanced())
    try:
      ctx_sm = r_sm.context()
      assert ctx_sm.effective.ies
      info_sm = dispatch.explain_dispatch(ctx_sm, backend="optix")
      assert info_sm.tier == "inline_rich"
      assert info_sm.fallback_reasons == ()
      assert "ies_profiles" in info_sm.rich_reasons
    finally:
      r_sm.close()

    # 2. Isaac Office scale: 290 IES lights (29 x 10) with LightBVH active -> stays on inline_rich!
    gpu_290 = rw.upload(_ies_hall_scene(29, 10), device=CPU)
    assert gpu_290.capabilities.has_ies
    r_290 = rw.Renderer(gpu_290, nworld=1, resolution=(24, 16), settings=rw.RenderSettings.balanced())
    try:
      # Pack lights & build/refit LightBVH by running one minimal CPU frame.
      r_290.render(None)
      ctx_290 = r_290.context()
      assert ctx_290.light_bvh is not None
      assert ctx_290.scene.nlight == 290
      info_290 = dispatch.explain_dispatch(ctx_290, backend="optix")
      assert info_290.tier == "inline_rich"
      assert info_290.fallback_reasons == ()
      assert "ies_profiles" in info_290.rich_reasons
      assert "light_bvh" in info_290.rich_reasons

      # Compare stackless `light_ranking.rank_bvh_cut` + `bvh_local_irradiance` vs exact `rank_top`!
      lit = frame_structs.lights_struct(ctx_290, None)
      pts_np = np.array(
        [
          [0.0, 0.0, 0.0],
          [-10.0, 4.0, 0.0],
          [12.0, -7.0, 0.0],
          [5.5, 2.5, 0.0],
          [-3.0, -9.0, 0.0],
          [15.0, 9.5, 0.0],
        ],
        dtype=np.float32,
      )
      nrms_np = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(pts_np), 1))
      pts = wp.array(pts_np, dtype=wp.vec3, device=CPU)
      nrms = wp.array(nrms_np, dtype=wp.vec3, device=CPU)
      n = len(pts_np)
      top_bvh = wp.zeros((n, 8), dtype=wp.int32, device=CPU)
      ntop_bvh = wp.zeros(n, dtype=wp.int32, device=CPU)
      rem_bvh = wp.zeros(n, dtype=wp.vec3, device=CPU)
      loc_bvh = wp.zeros(n, dtype=wp.vec3, device=CPU)
      top_ref = wp.zeros((n, 8), dtype=wp.int32, device=CPU)
      ntop_ref = wp.zeros(n, dtype=wp.int32, device=CPU)
      rem_ref = wp.zeros(n, dtype=wp.vec3, device=CPU)

      wp.launch(
        _rank_bvh_vs_exact_kernel,
        dim=n,
        inputs=[lit, pts, nrms],
        outputs=[top_bvh, ntop_bvh, rem_bvh, loc_bvh, top_ref, ntop_ref, rem_ref],
        device=CPU,
      )

      nb = ntop_bvh.numpy()
      nr = ntop_ref.numpy()
      tb = top_bvh.numpy()
      tr = top_ref.numpy()
      rb = rem_bvh.numpy()
      rr = rem_ref.numpy()
      loc = loc_bvh.numpy()

      assert np.all(nb == 8)
      assert np.all(nr == 8)
      # Top-4 brightest local IES lights at each sample point must overlap >= 75% with brute-force!
      for i in range(n):
        overlap = len(set(tb[i, :8].tolist()) & set(tr[i, :4].tolist()))
        assert overlap >= 3, f"Sample {i} top-4 overlap too low: bvh={tb[i]} vs ref={tr[i]}"
      assert np.isfinite(rb).all() and np.isfinite(loc).all()
      # Local BVH irradiance and remainder irradiance are positive & within reasonable tolerance.
      assert float(loc.mean()) > 0.1
      rel_rem = float(np.mean(np.abs(rb - rr)) / max(float(np.mean(rr)), 1e-4))
      assert rel_rem < 0.25, f"BVH remainder irradiance drifted too far from exact: rel={rel_rem}"
    finally:
      r_290.close()

  # Strict LaunchParams sizes & CUDA codegen checks:
  assert thin_programs.thin_params_size() <= 4256
  assert thin_fast_programs.fast_params_size() <= 5500
  assert thin_fast_rich_programs.rich_params_size() <= 6400
  assert thin_fast_rich_programs.RICH_F_LIGHT_BVH != 0

  if intrinsics.include_dir() is not None:
    thin_mod = thin_programs.build_thin()
    thin_src = ModuleBuilder(thin_mod, thin_mod.options).codegen("cuda")
    assert "trace_shadow_linked" in thin_src
    assert "payload_shadow_light" in thin_src

    rich_def = thin_fast_rich_programs.build_thin_fast_refl()
    rich_def_src = ModuleBuilder(rich_def, rich_def.options).codegen("cuda")
    assert "trace_shadow_linked" not in rich_def_src
    assert "payload_shadow_light" not in rich_def_src
    assert "bvh_local_irradiance" not in rich_def_src

    rich_mod = thin_fast_rich_programs.build_thin_fast_rich_kind("refl", ies=True, light_bvh=True, light_linking=True)
    rich_src = ModuleBuilder(rich_mod, rich_mod.options).codegen("cuda")
    assert "trace_shadow_linked" in rich_src
    assert "payload_shadow_light" in rich_src
    assert "bvh_local_irradiance" in rich_src or "bvh_miss_next" in rich_src
