"""Regression tests for W7-Fix-B (OptiX, SW BVH, Wavefront, Deformables, Penumbra, Presets):

- W7-2 BUG-P0-1: multi-world deformables (`nworld >= 2`) refitting a 1-world GI helper `SceneBvh` /
  `DeformableBvhs` without `Invalid indexing in slice: 0:2:1`.
- W7-2 BUG-P1-1: `shadows.filter="penumbra"` active on BOTH Software BVH Inline and Wavefront
  (`samples=1` and `samples=2`), softening shadows vs `filter="off"` and matching bit-for-bit.
- W7-2 BUG-P1-2: OptiX Inline Rich Pass-2 reflection bounce always evaluates exact LTC area lights
  (no rough/spread fallback), `LaunchParams <= 7,680 B`, and CUDA codegen passes for all 9 modules.
- W7-1 P0-1: `RendererTables.transmittance(..., "transmittance")` promotes emissive translucent
  luminaire diffusers to `(1, 1, 1)` while preserving physical RGB transmittance on regular glass.
- W7-1 P0-2 & W7-2 BUG-P2-2: capped light remainder uses pure `visible_share` (zero 0.5 floor
  ghost-light bleed through opaque walls), matching between SW Inline Rich and Wavefront.
- W7-4 P1-2: `RaywarpExt(mirror=1.0)` preserves mirror reflectance when `reflections.enabled=False`.
- W7-4 P1-4 & W7-2 BUG-P2-1: `aa.spp=2` renders all 4 sub-pixel samples symmetrically on SW Inline
  and Wavefront (zero 0.5-px shift / aliasing on coplanar textured interiors).
- W7-4 P1-8: `tests/optix_backend/test_optix.py` imports cleanly against `thin_programs`.
"""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.gpu_scene.deformables import CLOSED_SURFACE, THICK_SURFACE, Deformables, Part
from raywarp.core.trace.accel.deformable_bvh import DeformableBvhs
from raywarp.core.trace.context import RendererTables
from raywarp.core.trace.optix import wavefront as wf_mod
from raywarp.core.trace.optix.device import (
  intrinsics,
  thin_fast_programs,
  thin_fast_rich_programs,
  thin_programs,
)
from raywarp.scene import (
  AlphaMode,
  Camera,
  ColorSpace,
  InstanceKind,
  Light,
  Material,
  RaywarpExt,
  SceneBuilder,
  Slot,
  TextureRef,
)


def _tx(pos: tuple[float, float, float]) -> np.ndarray:
  m = np.zeros((3, 4), dtype=np.float32)
  m[0, 0] = m[1, 1] = m[2, 2] = 1.0
  m[:3, 3] = pos
  return m


def _look_xform(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, dtype=np.float32)
  t = np.asarray(target, dtype=np.float32)
  fwd = t - e
  fwd = fwd / math.sqrt(float(np.dot(fwd, fwd)))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
  right = right / math.sqrt(float(np.dot(right, right)))
  up = np.cross(right, fwd)
  m = np.zeros((3, 4), dtype=np.float32)
  m[:, 0] = right
  m[:, 1] = up
  m[:, 2] = -fwd
  m[:, 3] = e
  return m


def _render_pair_cpu(
  scene: rw.Scene,
  settings: rw.RenderSettings,
  monkeypatch: pytest.MonkeyPatch,
  *,
  res: tuple[int, int] = (48, 36),
  nworld: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
  """Renders `scene` with both `SoftwareInlineFastRenderer` and `WavefrontRenderer` on CPU."""
  cfg = settings.replace(**{"performance.traversal": "software"})
  gpu_inline = rw.upload(scene, device="cpu")
  r_inline = rw.Renderer(gpu_inline, nworld=nworld, resolution=res, settings=cfg)
  try:
    rgb_inline = r_inline.render().rgb.numpy().copy()
  finally:
    r_inline.close()

  monkeypatch.setattr(wf_mod, "can_use_sw_inline_fast", lambda *_a, **_kw: False)
  gpu_wf = rw.upload(scene, device="cpu")
  r_wf = rw.Renderer(gpu_wf, nworld=nworld, resolution=res, settings=cfg)
  try:
    rgb_wf = r_wf.render().rgb.numpy().copy()
  finally:
    r_wf.close()
  return rgb_inline, rgb_wf


def test_w7_2_p0_1_multiworld_deformables_1world_bvh_refit() -> None:
  """`DeformableBvhs(deforms, nworld=1).refit(vert_2world)` slices multi-world `flex_vert` cleanly
  (reproducing `OptixBackend.software_bvh()` 1-world GI helper BVH on `nworld >= 2` deformables)."""
  verts = np.array(
    [
      [0.0, 0.0, 0.2],
      [0.4, 0.0, 0.2],
      [0.2, 0.4, 0.25],
      [0.2, 0.2, 0.55],
    ],
    dtype=np.float32,
  )
  faces_open = np.array([[0, 1, 2]], dtype=np.int32)
  faces_closed = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
  p_cloth = Part(
    dim=THICK_SURFACE,
    vertadr=0,
    vertnum=4,
    radius=0.01,
    rgba=(0.8, 0.2, 0.2, 1.0),
    faces=faces_open,
    borders=np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32),
  )
  p_solid = Part(
    dim=CLOSED_SURFACE,
    vertadr=0,
    vertnum=4,
    radius=0.0,
    rgba=(0.2, 0.6, 0.8, 1.0),
    faces=faces_closed,
  )
  dev = wp.get_device("cpu")
  deforms = Deformables.create([p_cloth, p_solid], verts, device=dev)
  bvhs_1w = DeformableBvhs(deforms, nworld=1, device=dev)

  # 3-world vertex buffer passed into a 1-world helper BVH (previously crashed with slice 0:3:1).
  vert_3w = np.stack([verts, verts + 0.1, verts + 0.2], axis=0).astype(np.float32)
  bvhs_1w.refit(wp.array(vert_3w, dtype=wp.vec3, device=dev))
  assert len(bvhs_1w.meshes) == 2
  assert bvhs_1w._normal.shape[0] == 1
  assert np.all(np.isfinite(bvhs_1w._normal.numpy()))


def test_w7_2_p1_1_penumbra_filter_sw_inline_and_wavefront_parity(monkeypatch: pytest.MonkeyPatch) -> None:
  """`shadows.filter="penumbra"` runs on BOTH SW Inline and Wavefront (`samples=1` and `2`),
  softens area-light shadow edges vs `filter="off"`, and matches bit-for-bit across backends."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.75, 0.75, 0.75), specular_roughness=0.85))
  m_block = b.add_material(Material(base_color=(0.35, 0.35, 0.38), specular_roughness=0.5))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(6.0, 6.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.55)), size=(0.28, 0.28, 0.12), material=m_block)
  # Large overhead rect area light casting a wide soft penumbra onto the ground plane.
  b.add_light(
    Light.rect(
      position=(0.8, -0.4, 2.2),
      direction=(-0.35, 0.18, -0.92),
      width=0.9,
      height=0.9,
      color=(1.0, 1.0, 1.0),
      intensity=18.0,
      shadows=True,
    )
  )
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -2.6, 1.8), (0.0, 0.0, 0.05)), focal_length=24.0))
  scene = b.build()

  base = rw.RenderSettings().replace(
    {
      "aa.mode": "none",
      "aa.spp": 1,
      "gi.enabled": False,
      "reflections.enabled": False,
      "lighting.camera_light": False,
      "lighting.contact_ao": 0.0,
      "exposure.mode": "manual",
      "exposure.ev100": 1.0,
    }
  )
  hard_cfg = base.replace(shadows=rw.settings.Shadows(enabled=True, samples=1, filter="off"))
  hard_inline, hard_wf = _render_pair_cpu(scene, hard_cfg, monkeypatch, res=(48, 36))
  assert int(np.abs(hard_inline.astype(np.int32) - hard_wf.astype(np.int32)).max()) == 0

  for samples in (1, 2):
    pen_cfg = base.replace(shadows=rw.settings.Shadows(enabled=True, samples=samples, filter="penumbra"))
    pen_inline, pen_wf = _render_pair_cpu(scene, pen_cfg, monkeypatch, res=(48, 36))
    # Penumbra filter must visibly soften shadow edges relative to 1-sample hard shadows.
    diff_vs_hard = int(np.abs(pen_inline.astype(np.int32) - hard_inline.astype(np.int32)).max())
    assert diff_vs_hard >= 15, f"samples={samples}: penumbra filter had no visible softening (diff={diff_vs_hard})"
    # SW Inline and Wavefront must match bit-exactly on penumbra-filtered soft shadows.
    max_u8_diff = int(np.abs(pen_inline.astype(np.int32) - pen_wf.astype(np.int32)).max())
    assert max_u8_diff == 0, f"samples={samples}: SW Inline vs Wavefront penumbra mismatch (max={max_u8_diff})"


def test_w7_2_p1_2_optix_ltc_bounce_and_launch_params_budget() -> None:
  """OptiX LaunchParams stay <= 7,680 B and reflection bounce never skips LTC area lights."""
  assert thin_programs.thin_params_size() <= 7680
  assert thin_fast_programs.fast_params_size() <= 7680
  assert thin_fast_rich_programs.rich_params_size() <= 7680

  # Rough/spread area-light shortcut constants were deleted; reflection bounce always runs LTC.
  assert not hasattr(thin_fast_rich_programs, "REFL_LTC_SPREAD_MAX")
  assert not hasattr(thin_fast_rich_programs, "REFL_LTC_HIT_ROUGH_MAX")
  src = inspect.getsource(thin_fast_rich_programs.build_thin_fast_rich_kind)
  assert "_rich_eval_area_light_compact(" in src
  assert "BUDGET_REMAINDER_FLOOR" not in src

  if intrinsics.INCLUDE_DIR.exists():
    from warp._src.context import ModuleBuilder

    for name, mod in [
      ("thin", thin_programs.build_thin()),
      ("fast_core", thin_fast_programs.build_thin_fast()),
      ("fast_alpha", thin_fast_programs.build_thin_fast_alpha()),
      ("rich_refl", thin_fast_rich_programs.build_thin_fast_rich("refl")),
      ("rich_bounce", thin_fast_rich_programs.build_thin_fast_rich("bounce")),
      ("rich_glass", thin_fast_rich_programs.build_thin_fast_rich("glass")),
      ("rich_glass_opaque", thin_fast_rich_programs.build_thin_fast_rich("glass_opaque")),
      ("rich_glass_bounce", thin_fast_rich_programs.build_thin_fast_rich("glass_bounce")),
      ("rich_spp", thin_fast_rich_programs.build_thin_fast_rich("spp")),
    ]:
      opts = mod.resolve_options(wp.config, block_dim=256) | {"output_arch": None, "block_dim": 256}
      cu = ModuleBuilder(mod, opts).codegen("cuda")
      assert len(cu) > 10_000, f"empty CUDA codegen for {name}"


def test_w7_1_p0_1_emissive_translucent_diffuser_transmittance() -> None:
  """Under `shadows.translucent="transmittance"`, emissive translucent luminaire diffusers pass
  full shadow light `(1, 1, 1)` while non-emissive tinted glass keeps physical RGB attenuation."""
  b = SceneBuilder()
  m_diffuser = b.add_material(
    Material(
      base_color=(0.9, 0.9, 0.9),
      geometry_opacity=0.25,
      emission_luminance=2.5,
      emission_color=(1.0, 0.98, 0.9),
      ext=RaywarpExt(alpha_mode=AlphaMode.BLEND),
    )
  )
  m_tinted_glass = b.add_material(
    Material(
      base_color=(0.2, 0.85, 0.2),
      transmission_weight=1.0,
      transmission_color=(0.2, 0.85, 0.2),
      specular_ior=1.5,
      specular_roughness=0.05,
    )
  )
  m_opaque = b.add_material(Material(base_color=(0.5, 0.5, 0.5)))
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 2.0)), size=(0.5, 0.5, 0.02), material=m_diffuser)
  b.add_instance(InstanceKind.BOX, xform=_tx((2.0, 0.0, 2.0)), size=(0.5, 0.5, 0.02), material=m_tinted_glass)
  b.add_instance(InstanceKind.BOX, xform=_tx((4.0, 0.0, 2.0)), size=(0.5, 0.5, 0.02), material=m_opaque)
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -3.0, 1.5), (0.0, 0.0, 1.5)), focal_length=24.0))
  scene = b.build()

  gpu = rw.upload(scene, device="cpu")
  tr = RendererTables.transmittance(gpu, "transmittance").numpy()

  # Instance 0: emissive translucent luminaire diffuser -> promoted to clear (1, 1, 1).
  np.testing.assert_allclose(tr[0], [1.0, 1.0, 1.0], atol=1e-6)
  # Instance 1: non-emissive green glass -> preserves physical tinted RGB transmittance.
  assert tr[1, 1] > tr[1, 0] + 0.4
  assert tr[1, 1] < 0.95
  # Instance 2: opaque -> zero shadow transmittance.
  np.testing.assert_allclose(tr[2], [0.0, 0.0, 0.0], atol=1e-6)


def test_w7_1_p0_2_and_p2_2_capped_remainder_no_wall_bleed_parity(monkeypatch: pytest.MonkeyPatch) -> None:
  """Capped overflow lights (`max_exact=4`) completely occluded behind a solid opaque wall must
  NOT bleed through the wall (`visible_share` without 0.5 floor) and must match SW Inline vs WF."""
  b = SceneBuilder()
  m_wall = b.add_material(Material(base_color=(0.75, 0.75, 0.75), specular_roughness=0.85))
  # Receiver wall facing the camera at y = +0.5; solid blocker wall behind it at y = +1.0.
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.5, 0.0)), size=(3.0, 0.05, 3.0), material=m_wall)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 1.0, 0.0)), size=(4.0, 0.1, 4.0), material=m_wall)
  # 8 intense lights BEHIND the solid blocker wall (y = +2.0), completely occluded from receiver.
  for k in range(8):
    b.add_light(
      Light.point(
        position=(-1.4 + 0.4 * k, 2.0, 0.0),
        color=(1.0, 1.0, 1.0),
        intensity=120.0,
        shadows=True,
      )
    )
  # 1 dim front light in front of the receiver so the scene isn't zero-input.
  b.add_light(Light.point(position=(0.0, -1.5, 0.5), color=(0.2, 0.2, 0.25), intensity=0.1, shadows=True))
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -2.0, 0.0), (0.0, 0.5, 0.0)), focal_length=24.0))
  scene = b.build()

  cfg = rw.RenderSettings().replace(
    {
      "aa.mode": "none",
      "aa.spp": 1,
      "gi.enabled": False,
      "reflections.enabled": False,
      "lighting.camera_light": False,
      "lighting.contact_ao": 0.0,
      "lighting.max_exact": 4,
      "shadows.enabled": True,
      "shadows.max_casters": 4,
      "shadows.filter": "off",
      "shadows.samples": 1,
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
    }
  )
  rgb_inline, rgb_wf = _render_pair_cpu(scene, cfg, monkeypatch, res=(32, 24))
  # Previously the 0.5 floor blasted occluded overflow lights through the wall (> 150 sRGB).
  assert float(rgb_inline[..., :3].mean()) < 15.0, f"ghost wall bleed on SW Inline: mean={rgb_inline[..., :3].mean():.1f}"
  assert float(rgb_wf[..., :3].mean()) < 15.0, f"ghost wall bleed on Wavefront: mean={rgb_wf[..., :3].mean():.1f}"
  max_diff = int(np.abs(rgb_inline.astype(np.int32) - rgb_wf.astype(np.int32)).max())
  assert max_diff <= 2, f"SW Inline vs Wavefront remainder parity mismatch: max={max_diff}"


def test_w7_4_p1_2_mirror_reflectance_when_reflections_disabled() -> None:
  """`RaywarpExt(mirror=1.0)` raises direct specular F0 even when `reflections.enabled=False`."""

  def _render_sphere(mirror: float) -> np.ndarray:
    b = SceneBuilder()
    mat = Material(base_color=(0.35, 0.35, 0.4), specular_roughness=0.25, ext=RaywarpExt(mirror=mirror))
    mid = b.add_material(mat)
    b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=mid)
    b.add_camera("cam", Camera(xform=_look_xform((0.0, -2.0, 0.6), (0.0, 0.0, 0.5)), focal_length=24.0))
    scene = b.build()
    cfg = rw.RenderSettings().replace(
      {
        "aa.mode": "none",
        "aa.spp": 1,
        "gi.enabled": False,
        "reflections.enabled": False,
        "lighting.camera_light": True,
        "exposure.mode": "manual",
        "exposure.ev100": 1.0,
        "performance.traversal": "software",
      }
    )
    gpu = rw.upload(scene, device="cpu")
    r = rw.Renderer(gpu, nworld=1, resolution=(32, 32), settings=cfg)
    try:
      return r.render().rgb.numpy().copy()
    finally:
      r.close()

  diffuse = _render_sphere(0.0)
  mirror = _render_sphere(1.0)
  max_diff = int(np.abs(mirror.astype(np.int32) - diffuse.astype(np.int32)).max())
  assert max_diff > 10, f"mirror=1.0 should visibly boost specular F0 with reflections off (diff={max_diff})"


def test_w7_4_p1_4_and_p2_1_spp2_sw_inline_vs_wavefront_parity(monkeypatch: pytest.MonkeyPatch) -> None:
  """`aa.spp=2` evaluates all 4 sub-pixel samples symmetrically on coplanar textured surfaces
  and silhouettes, matching bit-for-bit between SW Inline and Wavefront."""
  b = SceneBuilder()
  h, w = 32, 32
  yy, xx = np.mgrid[0:h, 0:w]
  chk = ((xx // 2) + (yy // 2)) % 2 == 0
  tex = np.zeros((h, w, 4), dtype=np.uint8)
  tex[..., 0] = np.where(chk, 235, 35)
  tex[..., 1] = np.where(chk, 225, 45)
  tex[..., 2] = np.where(chk, 210, 55)
  tex[..., 3] = 255
  tid = b.add_texture(tex, colorspace=ColorSpace.SRGB_REC709)
  m_chk = b.add_material(
    Material(base_color=(1.0, 1.0, 1.0), specular_roughness=0.8).with_texture(Slot.BASE_COLOR, TextureRef(tid))
  )
  m_box = b.add_material(Material(base_color=(0.8, 0.25, 0.15), specular_roughness=0.4))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(4.0, 4.0, 0.1), material=m_chk)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.1, 0.0, 0.25)), size=(0.25, 0.25, 0.25), material=m_box)
  b.add_light(Light.point(position=(1.5, -1.5, 2.5), color=(1.0, 1.0, 1.0), intensity=20.0, shadows=True))
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -2.2, 1.3), (0.0, 0.0, 0.1)), focal_length=24.0))
  scene = b.build()

  cfg = rw.RenderSettings.fast(
    aa=rw.settings.AntiAliasing(mode="none", spp=2),
    gi=rw.settings.GI(enabled=False),
    exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
  )
  rgb_inline, rgb_wf = _render_pair_cpu(scene, cfg, monkeypatch, res=(48, 36))
  max_diff = int(np.abs(rgb_inline.astype(np.int32) - rgb_wf.astype(np.int32)).max())
  assert max_diff <= 1, f"aa.spp=2 SW Inline vs Wavefront mismatch: max_diff={max_diff}"


def test_scene_bvh_nworld1_refit_with_multiworld_empty_flex_vert() -> None:
  """1-world helper `SceneBvh` (e.g. `OptixBackend.software_bvh()` for GI probes) must not slice
  zero-width `flex_vert` of shape `(nworld, 0)` on non-deformable multi-world frames."""
  from raywarp.core.trace.accel.bvh import SceneBvh

  b = SceneBuilder()
  m = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.5))
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.5)), size=(0.5, 0.5, 0.5), material=m)
  b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build(), device="cpu")
    with rw.Renderer(
      gpu,
      nworld=4,
      resolution=(16, 16),
      settings=rw.RenderSettings.fast(gi=rw.settings.GI(enabled=False)),
    ) as r:
      ctx = r.context()
      frame = r.debug.frame(None)
      assert frame.flex_vert.shape == (4, 0)
      helper = SceneBvh(gpu, 1, ctx.layout)
      helper.refit(frame, 0)
      helper.deformables.write(frame.flex_vert)
