"""Targeted unit tests for Wave-3 H2 (SW inline fast BALANCED/QUALITY unlock), H4 (TAA HDR_SQRT16
+ write-back skip + branched rational compression), M1 (uniform multi-cam batching across Bloom,
Sensor, SVGF, SSS, DoF, Decals), and H3 (unchanged-frame GI relight skip)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp import CameraSpec
from raywarp.core.post.decals import make_decal
from raywarp.core.trace.optix import wavefront as wf_mod
from raywarp.scene import (
  Camera,
  ColorSpace,
  InstanceKind,
  Light,
  Material,
  SceneBuilder,
  Slot,
  TextureRef,
)
from raywarp.scene.model.types import TextureId
from raywarp.settings import GI, Outputs, Post, RenderSettings, Sensor
from raywarp.settings import AntiAliasing as AA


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


def _test_scene(*, ncam: int = 1, glass: bool = False, textured: bool = True) -> rw.Scene:
  b = SceneBuilder()
  tex_id: TextureId | None = None
  if textured:
    yy, xx = np.mgrid[0:32, 0:32]
    chk = ((xx // 4) + (yy // 4)) % 2 == 0
    img = np.zeros((32, 32, 4), dtype=np.uint8)
    img[..., 0] = np.where(chk, 210, 60)
    img[..., 1] = np.where(chk, 165, 115)
    img[..., 2] = np.where(chk, 85, 200)
    img[..., 3] = 255
    tex_id = b.add_texture(img, colorspace=ColorSpace.SRGB_REC709)

  m_floor = Material(base_color=(0.55, 0.52, 0.48), specular_roughness=0.65)
  if tex_id is not None:
    m_floor = m_floor.with_texture(Slot.BASE_COLOR, TextureRef(tex_id))
  mid_floor = b.add_material(m_floor)
  mid_metal = b.add_material(Material(base_color=(0.85, 0.78, 0.58), base_metalness=0.9, specular_roughness=0.12))
  m_box = Material(base_color=(0.82, 0.28, 0.20), specular_roughness=0.35)
  if glass:
    m_box = Material(
      base_color=(0.95, 0.98, 1.0),
      specular_roughness=0.05,
      transmission_weight=1.0,
      specular_ior=1.5,
    )
    if tex_id is not None:
      m_box = m_box.with_texture(Slot.BASE_COLOR, TextureRef(tex_id))
  mid_box = b.add_material(m_box)

  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(4.0, 4.0, 0.1), material=mid_floor)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((-0.4, 0.0, 0.35)), size=(0.35, 0.35, 0.35), material=mid_metal)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.4, 0.1, 0.32)), size=(0.3, 0.3, 0.3), material=mid_box)
  b.add_light(
    Light.sphere(
      position=(1.6, -1.8, 2.5),
      radius=0.3,
      intensity=18.0,
      color=(1.0, 0.95, 0.9),
    )
  )
  b.add_light(
    Light.sphere(
      position=(-1.8, 1.4, 2.0),
      radius=0.25,
      intensity=8.0,
      color=(0.75, 0.85, 1.0),
    )
  )
  for c in range(ncam):
    angle = -0.35 + 0.35 * c
    eye = (2.2 * math.sin(angle), -2.4 * math.cos(angle), 1.3 + 0.15 * c)
    b.add_camera(f"cam{c}", Camera(xform=_look_xform(eye, (0.0, 0.0, 0.35)), focal_length=24.0))
  return b.build()


def _render_sw_vs_wf(
  scene: rw.Scene,
  settings: RenderSettings,
  monkeypatch: pytest.MonkeyPatch,
  *,
  cameras: list[CameraSpec] | None = None,
  res: tuple[int, int] = (48, 36),
  nframes: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
  gpu = rw.upload(scene, device="cpu")
  orig_gate = wf_mod.can_use_sw_inline_fast
  with rw.Renderer(gpu, nworld=1, cameras=cameras, resolution=res, settings=settings) as r_fast:
    assert orig_gate(r_fast.context()), "expected H2 software inline fast gate to be True"
    out_fast: rw.RenderOutputs | None = None
    for _ in range(nframes):
      out_fast = r_fast.render()
    assert out_fast is not None and out_fast.rgb is not None
    fast_rgb = out_fast.rgb.numpy().copy()

  monkeypatch.setattr(wf_mod, "can_use_sw_inline_fast", lambda *_a, **_kw: False)
  try:
    with rw.Renderer(gpu, nworld=1, cameras=cameras, resolution=res, settings=settings) as r_wf:
      out_wf: rw.RenderOutputs | None = None
      for _ in range(nframes):
        out_wf = r_wf.render()
      assert out_wf is not None and out_wf.rgb is not None
      wf_rgb = out_wf.rgb.numpy().copy()
  finally:
    monkeypatch.setattr(wf_mod, "can_use_sw_inline_fast", orig_gate)
  return fast_rgb, wf_rgb


@pytest.mark.slow  # compiles sw_fast_pbr_refl/glass on CPU and runs full BALANCED/QUALITY parity vs Wavefront
def test_h2_sw_inline_fast_balanced_quality_taa_visible_lights_and_glass(monkeypatch: pytest.MonkeyPatch) -> None:
  """H2: SW inline fast unlocks TAA (BALANCED/QUALITY), aniso=8, visible_lights, and
  glass+distortion+AOVs with < 0.002 mean sRGB parity vs Wavefront."""
  sc = _test_scene(ncam=1, glass=False, textured=True)
  cfg_bal = rw.RenderSettings.balanced(
    gi=GI(enabled=False),
    aa=AA(mode="taa"),
    outputs=Outputs.of("rgb", "depth"),
  ).replace({"shadows.filter": "off", "lighting.visible_lights": True, "surfaces.anisotropy": 8})
  fast_rgb, wf_rgb = _render_sw_vs_wf(sc, cfg_bal, monkeypatch, nframes=2)
  mean_delta = float(np.mean(np.abs(fast_rgb.astype(np.float32) - wf_rgb.astype(np.float32))) / 255.0)
  assert mean_delta < 0.002, f"H2 BALANCED+TAA+visible_lights mean sRGB delta={mean_delta:.6f}"

  sc_glass = _test_scene(ncam=1, glass=True, textured=True)
  cfg_glass = rw.RenderSettings.quality(
    gi=GI(enabled=False),
    aa=AA(mode="taa"),
    outputs=Outputs.of("rgb", "depth", "normal"),
  ).replace({"shadows.filter": "off", "surfaces.anisotropy": 8, "lighting.visible_lights": True})
  cam_dist = [CameraSpec(mount="cam0", distortion=(-0.18, 0.06, 0.002, -0.001))]
  fast_g, wf_g = _render_sw_vs_wf(sc_glass, cfg_glass, monkeypatch, cameras=cam_dist, nframes=2)
  mean_delta_g = float(np.mean(np.abs(fast_g.astype(np.float32) - wf_g.astype(np.float32))) / 255.0)
  assert mean_delta_g < 0.002, f"H2 glass+distortion+AOVs+TAA mean sRGB delta={mean_delta_g:.6f}"


def test_h4_taa_sqrt16_writeback_skip_and_sensor_safety(monkeypatch: pytest.MonkeyPatch) -> None:
  """H4: TAA uses HDR_SQRT16 internal HDR, skips taa_write_back when outputs.hdr is not needed
  (< 0.001 sRGB parity vs FP32), and keeps write-back when outputs.hdr or sensor needs it."""
  from raywarp.settings.outputs import internal_sqrt_hdr

  s_taa = RenderSettings(aa=AA(mode="taa"))
  assert s_taa.written_outputs().hdr == internal_sqrt_hdr()

  s_ssf = RenderSettings().replace({"shadows.filter": "penumbra", "shadows.samples": 2})
  assert s_ssf.written_outputs().hdr == internal_sqrt_hdr()

  gpu = rw.upload(_test_scene(ncam=1, textured=True), device="cpu")
  launched: list[str] = []
  orig_launch = wp.launch

  def _rec(kernel, *args, **kwargs):
    launched.append(getattr(kernel, "key", str(kernel)))
    return orig_launch(kernel, *args, **kwargs)

  with rw.Renderer(gpu, nworld=1, resolution=(48, 36), settings=s_taa) as r_fast:
    r_fast.render()
    launched.clear()
    monkeypatch.setattr(wp, "launch", _rec)
    try:
      out_sqrt16 = r_fast.render()
    finally:
      monkeypatch.setattr(wp, "launch", orig_launch)
    assert out_sqrt16.rgb is not None
    rgb_sqrt16 = out_sqrt16.rgb.numpy().copy()

  assert not any("taa_write_back" in k for k in launched), f"taa_write_back should be skipped: {launched}"

  # Compare against explicit FP32 linear HDR (which forces write_back=True as well).
  s_fp32 = RenderSettings(aa=AA(mode="taa"), outputs=Outputs.of("rgb", "hdr"))
  with rw.Renderer(gpu, nworld=1, resolution=(48, 36), settings=s_fp32) as r_fp32:
    r_fp32.render()
    launched.clear()
    monkeypatch.setattr(wp, "launch", _rec)
    try:
      out_fp32 = r_fp32.render()
    finally:
      monkeypatch.setattr(wp, "launch", orig_launch)
    assert out_fp32.rgb is not None
    rgb_fp32 = out_fp32.rgb.numpy().copy()

  assert any("taa_write_back" in k for k in launched), "taa_write_back must run when outputs.hdr is requested"
  mean_srgb_delta = float(np.mean(np.abs(rgb_sqrt16.astype(np.float32) - rgb_fp32.astype(np.float32))) / 255.0)
  assert mean_srgb_delta < 0.001, f"H4 HDR_SQRT16+direct-read vs FP32 delta={mean_srgb_delta:.6f}"

  # Verify TAA + sensor pixel noise forces write-back so sensor reads TAA-resolved HDR.
  s_taa_sensor = RenderSettings(aa=AA(mode="taa"), sensor=Sensor(noise=True, full_well=5000.0))
  with rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=s_taa_sensor) as r_sens:
    r_sens.render()
    launched.clear()
    monkeypatch.setattr(wp, "launch", _rec)
    try:
      r_sens.render()
    finally:
      monkeypatch.setattr(wp, "launch", orig_launch)
  assert any("taa_write_back" in k for k in launched), "taa_write_back must run when sensor pixel effects read HDR"


def test_m1_uniform_multicam_batching_launch_counts_and_parity(monkeypatch: pytest.MonkeyPatch) -> None:
  """M1: Uniform multi-cam batches Bloom+display, Sensor+ISP+depth, SSS, DoF, and Decals cleanly
  with bit-exact (or < 1e-5) parity vs per-camera execution."""
  gpu = rw.upload(_test_scene(ncam=4, textured=True), device="cpu")
  orig_launch = wp.launch

  exp_manual = rw.settings.Exposure(mode="manual", ev100=1.0)
  gi_off = GI(enabled=False)
  # 1. Bloom + deferred_display: 4 uniform cams -> <= 10 launches (vs 40 unbatched)
  s_bloom = RenderSettings(gi=gi_off, exposure=exp_manual, post=Post(bloom_strength=0.35, bloom_threshold=0.8))
  with rw.Renderer(gpu, nworld=1, resolution=(32, 32), settings=s_bloom) as r:
    r.render()
    keys: list[str] = []

    def _rec(kernel, *args, **kwargs):
      keys.append(getattr(kernel, "key", str(kernel)))
      return orig_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", _rec)
    try:
      out_b = r.render()
    finally:
      monkeypatch.setattr(wp, "launch", orig_launch)
    bloom_disp_keys = [
      k for k in keys if any(t in k for t in ("bloom", "downsample", "upsample", "extract", "display"))
    ]
    assert len(bloom_disp_keys) <= 10, f"expected <=10 batched bloom+display launches, got {len(bloom_disp_keys)}: {bloom_disp_keys}"
    assert out_b.rgb is not None
    rgb_batched = out_b.rgb.numpy().copy()

  # Compare cam 0 against single-cam renderer (exact parity on same frame).
  with rw.Renderer(gpu, nworld=1, cameras=["cam0"], resolution=(32, 32), settings=s_bloom) as r0:
    r0.render()
    out_b0 = r0.render()
    assert out_b0.rgb is not None
    rgb_cam0 = out_b0.rgb.numpy().copy()
  np.testing.assert_array_equal(rgb_batched[0, 0], rgb_cam0[0, 0])

  # 2. Sensor (noise + Bayer + JPEG + depth): batched uniform 4-cam
  s_sensor = RenderSettings(
    gi=gi_off,
    exposure=exp_manual,
    outputs=Outputs.of("rgb", "depth"),
    sensor=Sensor(vignette=(-0.3, 0.0, 0.0), bayer="rggb", jpeg_quality=85, depth="range"),
  )
  with rw.Renderer(gpu, nworld=1, resolution=(32, 32), settings=s_sensor) as r:
    r.render()
    keys = []
    monkeypatch.setattr(wp, "launch", _rec)
    try:
      out_s = r.render()
    finally:
      monkeypatch.setattr(wp, "launch", orig_launch)
    isp_keys = [k for k in keys if any(t in k for t in ("bayer_", "jpeg_8x8", "color_pass", "range_pass"))]
    # 1 color_pass + 2 bayer + 1 jpeg + 1 range = 5 launches (vs 20 unbatched)
    assert len(isp_keys) == 5, f"expected 5 batched sensor/ISP/depth launches, got {len(isp_keys)}: {isp_keys}"
    assert out_s.rgb is not None
    rgb_s = out_s.rgb.numpy().copy()
  with rw.Renderer(gpu, nworld=1, cameras=["cam0"], resolution=(32, 32), settings=s_sensor) as r0:
    r0.render()
    out_s0 = r0.render()
    assert out_s0.rgb is not None
    rgb_s0 = out_s0.rgb.numpy().copy()
  np.testing.assert_array_equal(rgb_s[0, 0], rgb_s0[0, 0])

  # 3. SSS + Post-DoF + Decals batched uniform 4-cam
  s_hdr_fx = RenderSettings(
    gi=gi_off,
    exposure=exp_manual,
    outputs=Outputs.of("rgb", "hdr", "position", "normal", "depth"),
    post=Post(sss_strength=0.4, dof_aperture=0.08, dof_mode="post"),
  )
  decal = make_decal(pos=(0.0, 0.0, 0.02), size=(1.5, 1.5, 0.2), color=(0.1, 0.8, 0.2, 0.7))
  with rw.Renderer(gpu, nworld=1, resolution=(32, 32), settings=s_hdr_fx) as r:
    r.set_decals([decal])
    r.render()
    keys = []
    monkeypatch.setattr(wp, "launch", _rec)
    try:
      out_fx = r.render()
    finally:
      monkeypatch.setattr(wp, "launch", orig_launch)
    decal_keys = [k for k in keys if "decal" in k or "_clear_tiles" in k or "_sort_tiles" in k]
    sss_keys = [k for k in keys if "_sss_pass_flat" in k]
    dof_keys = [
      k
      for k in keys
      if any(t in k for t in ("_coc_pixel_flat", "_tile_reduce", "_dilate_tiles", "_gather_bokeh", "_copy_back_flat"))
    ]
    assert len(decal_keys) == 4, f"expected 4 batched decal launches, got {len(decal_keys)}: {decal_keys}"
    assert len(sss_keys) == 2, f"expected 2 batched SSS launches, got {len(sss_keys)}: {sss_keys}"
    assert len(dof_keys) == 6, f"expected 6 batched DoF launches, got {len(dof_keys)}: {dof_keys}"
    assert out_fx.rgb is not None
    rgb_fx = out_fx.rgb.numpy().copy()

  with rw.Renderer(gpu, nworld=1, cameras=["cam0"], resolution=(32, 32), settings=s_hdr_fx) as r0:
    r0.set_decals([decal])
    r0.render()
    out_fx0 = r0.render()
    assert out_fx0.rgb is not None
    rgb_fx0 = out_fx0.rgb.numpy().copy()
  np.testing.assert_array_equal(rgb_fx[0, 0], rgb_fx0[0, 0])

  # 4. SVGF batched uniform 4-cam: 6 launches (1 reproject + 5 atrous) vs 24 unbatched
  s_svgf = RenderSettings(
    gi=gi_off,
    exposure=exp_manual,
    post=Post(denoiser="svgf"),
  ).replace({"shadows.samples": 2})
  with rw.Renderer(gpu, nworld=1, resolution=(32, 32), settings=s_svgf) as r:
    r.render()
    keys = []
    monkeypatch.setattr(wp, "launch", _rec)
    try:
      out_svgf = r.render()
    finally:
      monkeypatch.setattr(wp, "launch", orig_launch)
    svgf_keys = [k for k in keys if "svgf_" in k]
    assert len(svgf_keys) == 5, f"expected 5 batched SVGF launches, got {len(svgf_keys)}: {svgf_keys}"
    assert out_svgf.rgb is not None
    rgb_svgf = out_svgf.rgb.numpy().copy()

  with rw.Renderer(gpu, nworld=1, cameras=["cam0"], resolution=(32, 32), settings=s_svgf) as r0:
    r0.render()
    out_svgf0 = r0.render()
    assert out_svgf0.rgb is not None
    rgb_svgf0 = out_svgf0.rgb.numpy().copy()
  np.testing.assert_array_equal(rgb_svgf[0, 0], rgb_svgf0[0, 0])


@pytest.mark.slow  # full GI bake + relight on CPU (~4.3 s warm / >10 s cold)
def test_h3_relight_unchanged_emits_zero_rays(monkeypatch: pytest.MonkeyPatch) -> None:
  """H3: `gi.relight='on_change'` sets `any_active=0` and emits 0 rays on unchanged frames."""
  from raywarp.core.shade.gi import relight as gi_relight  # noqa: PLC0415

  gpu = rw.upload(_test_scene(ncam=1, textured=False), device="cpu")
  s_gi = RenderSettings.fast(gi=GI(enabled=True, relight="on_change"))
  pw = rw.PerWorld(material=["base_color"])
  with rw.Renderer(gpu, nworld=2, resolution=(16, 16), settings=s_gi, per_world=pw) as r:
    colors = np.zeros((2, 3, 4), dtype=np.float32)
    colors[0, :, :3] = (0.7, 0.7, 0.7)
    colors[1, :, :3] = (0.9, 0.2, 0.2)
    colors[..., 3] = 1.0
    r.per_world["material.base_color"].assign(colors)
    # Frame 1: initial GI bake + relight state initialized.
    r.render()
    assert r.debug.gi_volume is not None and r.debug.gi_volume.relight is not None
    # Simulate CUDA device-side path (zero host syncs, device-side any_active skip).
    monkeypatch.setattr(gi_relight, "_host_skip_allowed", lambda _dev, *, capturing: False)
    orig_pg = r._baked._probe_geometry
    reused_frame_colors: list[bool] = []

    def _spy_pg(ctx, frame, backend, **kw):
      geo = orig_pg(ctx, frame, backend, **kw)
      reused_frame_colors.append(geo.instance_color is frame.instance_color)
      return geo

    monkeypatch.setattr(r._baked, "_probe_geometry", _spy_pg)
    r.render()
    rel = r.debug.gi_volume.relight
    assert int(rel._step_flags.numpy()[1]) == 0, "expected any_active=0 on unchanged frame"
    assert reused_frame_colors and all(reused_frame_colors), "static scene must reuse frame.instance_color"


def test_pass5_nonuniform_multicam_penumbra_camera_adr() -> None:
  """Pass-5 P0 regression: `thin_optix.py` must index `ctx.cameras.adr[ci]` (not `.adrs`) on
  non-uniform multi-cam rigs with `shadows.filter='penumbra'`."""
  import inspect  # noqa: PLC0415

  from raywarp.core.trace.optix import thin_optix  # noqa: PLC0415

  src = inspect.getsource(thin_optix.OptixThinTracer.render_inline_rich)
  assert "ctx.cameras.adrs" not in src
  assert "ctx.cameras.adr" in src
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.6, 0.6, 0.6), specular_roughness=0.6))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(4.0, 4.0, 0.1), material=m_floor)
  b.add_light(Light.sun((0.2, -0.3, -1.0), illuminance=3.5))
  b.add_camera("cam0", Camera(xform=_look_xform((0.0, -2.0, 1.0), (0.0, 0.0, 0.2))))
  b.add_camera("cam1", Camera(xform=_look_xform((0.4, -2.0, 1.0), (0.0, 0.0, 0.2))))
  gpu = rw.upload(b.build(), device="cpu")
  cfg = RenderSettings.balanced(gi=GI(enabled=False), aa=AA(mode="none"))
  specs = [CameraSpec(mount="cam0", resolution=(32, 24)), CameraSpec(mount="cam1", resolution=(24, 24))]
  with rw.Renderer(gpu, nworld=1, cameras=specs, resolution=(32, 24), settings=cfg) as r:
    ctx = r.context()
    assert len(ctx.cameras.adr) == 2
    assert ctx.cameras.adr[0] == 0
    assert ctx.cameras.adr[1] == 32 * 24
    out = r.render()
    assert len(out.cameras) == 2
    assert out.cameras[0].rgb is not None and out.cameras[0].rgb.shape == (1, 1, 24, 32)
    assert out.cameras[1].rgb is not None and out.cameras[1].rgb.shape == (1, 1, 24, 24)
