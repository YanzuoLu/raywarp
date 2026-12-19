"""Sprint-6A regression tests for Post, AA/TAA/FXAA, Exposure, Grading, Sensor, Decals, SVGF,
Settings, and Renderer pipeline fixes (P0-1..P0-12, P1-1..P1-9, P2)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import ProjectionType
from raywarp.core.build.variants import resolve
from raywarp.core.kernels.abi.output_layout import (
  OUT_DEPTH,
  OUT_FLOW_STATUS,
  OUT_HDR,
  OUT_NORMAL,
  OUT_POSITION,
  OUT_RGBA,
  OUT_ROUGHNESS,
  OUT_SEG,
  FlowStatus,
)
from raywarp.core.kernels.abi.structs import (
  WANT_DEPTH,
  WANT_RGB,
  Cameras,
  Lens,
  OutputArrays,
  OutputTable,
  lens_coefficients,
)
from raywarp.core.post.aa import fxaa as fxaa_lib
from raywarp.core.post.aa import taa as taa_lib
from raywarp.core.post.decals import Decal, DecalPass, make_decal
from raywarp.core.post.denoise import svgf as svgf_lib
from raywarp.core.post.display import dof as dof_lib
from raywarp.core.post.display import helpers as display_helpers
from raywarp.core.post.display import sss as sss_lib
from raywarp.core.post.grading import colorimetry
from raywarp.core.post.grading import lut as lut_lib
from raywarp.core.post.sensor import effects as sensor_effects
from raywarp.core.post.temporal import state as temporal_state

NO_GI = rw.settings.GI(enabled=False)


def _simple_card_scene(*, light_intensity: float = 50.0, with_geo: bool = True) -> rw.Scene:
  b = rw.SceneBuilder()
  if with_geo:
    mat = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.8))
    b.add_instance("box", material=mat, size=(5.0, 5.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  if light_intensity > 0.0:
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.DISTANT,
        intensity=light_intensity,
        xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]],
      )
    )
  return b.build()


def _cam_pose_z2() -> np.ndarray:
  # Camera at (0, 0, 2) looking down -Z (identity quaternion [0, 0, 0, 1] in xyzw).
  return np.array([[[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32)


def _make_lens(adr: int = 0, wants: int = WANT_RGB | WANT_DEPTH, proj: int = int(ProjectionType.PERSPECTIVE)) -> Lens:
  lens = Lens()
  lens.projection = proj
  lens.sensorsize = wp.vec2(0.0, 0.0)
  lens.znear = 0.01
  lens.zfar = 100.0
  lens.exposure = 1.0
  lens.adr = adr
  lens.wants = wants
  lens.scale = 1
  lens.aperture_radius = 0.0
  lens.focus_distance = 1.0
  lens.rolling_shutter = 0.0
  return lens


# ---------------------------------------------------------------------------
# P0-1: Independent per-channel RNG streams in Sensor shot/read noise
# ---------------------------------------------------------------------------


def test_p0_1_sensor_noise_independent_channel_rng_streams() -> None:
  """Perturbing R in the exact-Poisson regime (< 32 e-) must never desync G or B RNG streams."""
  dev = wp.get_device("cpu")
  w, h = 16, 16
  npix = w * h

  def _run_hdr_sensor(r_val: float) -> np.ndarray:
    hdr = wp.full((1, npix), wp.vec3(r_val, 0.004, 0.002), dtype=wp.vec3, device=dev)
    rgb = wp.zeros((1, npix), dtype=wp.uint32, device=dev)
    skip = wp.zeros(1, dtype=bool, device=dev)
    tbl = OutputTable()
    tbl.wants = WANT_RGB
    tbl.world_skip = skip
    tbl.hdr = wp.uint64(hdr.ptr)
    tbl.rgb = wp.uint64(rgb.ptr)
    out = OutputArrays()
    out.table = tbl
    out.rows = 1
    out.row = npix
    out.bits = OUT_HDR | OUT_RGBA
    out.half = 0

    cams = Cameras()
    cams.lens = wp.array([_make_lens(0, WANT_RGB)], dtype=Lens, device=dev)
    cams.camera_res = wp.array([wp.vec2i(w, h)], dtype=wp.vec2i, device=dev)
    cams.worlds = wp.zeros(0, dtype=int, device=dev)
    cams.nworld = 1
    cams.nrender = 1
    cams.nray = npix

    sn = sensor_effects.Sensor(dev, 1, [(w, h)])
    cfg = rw.RenderSettings(
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      post=rw.settings.Post(tone_mapper="clamp"),
      sensor=rw.settings.Sensor(noise=True, full_well=1000.0, read_noise=2.0),
    )
    sn.configure(cfg, per_world=False, deferred_on=False)
    world_tables = {
      "sensor.noise": wp.array([wp.vec2(1000.0, 2.0)], dtype=wp.vec2, device=dev),
      "sensor.vignette": wp.array([wp.vec3(0.0, 0.0, 0.0)], dtype=wp.vec3, device=dev),
      "sensor.response": wp.array([wp.vec4(1.0, 1.0, 0.5, 1.0)], dtype=wp.vec4, device=dev),
    }
    seed = wp.array([42], dtype=wp.int32, device=dev)
    sn.run(out, cams, seed=seed, motion=None, world=world_tables, skip=skip)
    packed = rgb.numpy().view(np.uint8).reshape(h, w, 4)
    return packed.copy()

  a = _run_hdr_sensor(0.005)  # 5 electrons (exact Poisson)
  b = _run_hdr_sensor(0.025)  # 25 electrons (different Poisson draw count!)
  c = _run_hdr_sensor(0.500)  # 500 electrons (Gaussian branch!)
  np.testing.assert_array_equal(a[..., 1], b[..., 1])
  np.testing.assert_array_equal(a[..., 2], b[..., 2])
  np.testing.assert_array_equal(a[..., 1], c[..., 1])
  np.testing.assert_array_equal(a[..., 2], c[..., 2])


# ---------------------------------------------------------------------------
# P0-2 & P0-4: log_hdr LUT fusion with Sensor, _deferred_active & set_lut
# ---------------------------------------------------------------------------


def test_p0_2_p0_4_log_hdr_lut_with_sensor_and_set_lut_sync(monkeypatch: pytest.MonkeyPatch) -> None:
  """`log_hdr` LUT fuses into `color_pass_hdr` when Sensor is active, raises loudly in
  `Lut3DPass.run`, and `set_lut` syncs `_imaging`, `_sensor.deferred_on`, and `skip_display`."""
  gpu = rw.upload(_simple_card_scene(light_intensity=400.0), device="cpu")
  base_cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    exposure=rw.settings.Exposure(mode="manual", ev100=4.0),
    post=rw.settings.Post(tone_mapper="clamp"),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    sensor=rw.settings.Sensor(vignette=(-0.1, 0.0, 0.0)),
    performance=rw.settings.Performance(traversal="software"),
  )

  # 1. Manual exposure + explicit hdr + sensor: deferred starts off; set_lut(log_hdr) turns it on.
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=base_cfg) as r:
    r.camera_pose.assign(_cam_pose_z2())
    assert r._imaging is None  # noqa: SLF001
    assert r._sensor is not None and not r._sensor.deferred_on  # noqa: SLF001
    assert r._params.skip_display == 0  # noqa: SLF001

    r.set_lut("identity", input_space="log_hdr")
    assert r._imaging is not None  # noqa: SLF001
    assert r._sensor.deferred_on is True  # noqa: SLF001
    assert r._params.skip_display == 1  # noqa: SLF001

    # Verify `_apply_lut_3d_outputs` is NEVER launched; LUT fuses inside `color_pass_hdr`.
    launched: list[str] = []
    orig_launch = wp.launch

    def _rec(kernel, *args, **kwargs):
      launched.append(getattr(kernel, "key", str(kernel)))
      return orig_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", _rec)
    r.render()
    monkeypatch.setattr(wp, "launch", orig_launch)
    assert r._lut_fused is True  # noqa: SLF001
    assert not any("_apply_lut_3d_outputs" in k for k in launched), launched
    ev0_center = int(r.outputs.rgb.numpy()[0, 0, 8, 8, 0])

    # Raise exposure by +3 stops -> log_hdr separates bright >1.0 HDR even with clamp + Sensor!
    r.update_settings(**{"exposure.ev100": 1.0})
    r.render()
    ev1_center = int(r.outputs.rgb.numpy()[0, 0, 8, 8, 0])
    assert ev1_center > ev0_center + 20, f"log_hdr + sensor failed to separate +3 EV: {ev0_center} vs {ev1_center}"

    # Direct `Lut3DPass.run` on a `log_hdr` LUT raises loudly.
    assert r._lut is not None  # noqa: SLF001
    ctx = r.context()
    with pytest.raises(RuntimeError, match="log_hdr"):
      r._lut.run(r._buffers.struct(ctx.output_tables()), r._rig.lens, r._tables.launch_worlds)  # noqa: SLF001

    # Clearing LUT tears down `_imaging` and resets `_sensor.deferred_on` & `skip_display`.
    r.set_lut(None)
    assert r._imaging is None  # noqa: SLF001
    assert r._sensor.deferred_on is False  # noqa: SLF001
    assert r._params.skip_display == 0  # noqa: SLF001


# ---------------------------------------------------------------------------
# P0-3: TAA sqrt-FP16 history dynamic range + compressed Catmull-Rom
# ---------------------------------------------------------------------------


def test_p0_3_taa_sqrt_fp16_dynamic_range_and_no_ringing_halo() -> None:
  """Sqrt-FP16 TAA history preserves both 200,000 nits and 1e-7 nits, and Karis-compressed
  Catmull-Rom eliminates negative-lobe dark ringing halos next to bright highlights."""
  dev = wp.get_device("cpu")
  w, h = 12, 12
  npix = w * h
  taa = taa_lib.Taa(dev, 1, [(w, h)], [0])

  hdr_grid = np.full((1, h, w, 3), 0.5, dtype=np.float32)
  hdr_grid[0, 0:4, 0:4] = 200000.0  # > 65504 FP16 max
  hdr_grid[0, 8:12, 8:12] = 1.0e-7  # < FP16 min normal (6.1e-5)
  hdr_init = hdr_grid.reshape(1, npix, 3)

  hdr = wp.array(hdr_init, dtype=wp.vec3, device=dev)
  depth = wp.full((1, npix), 2.0, dtype=wp.float32, device=dev)
  status = wp.full((1, npix), wp.uint8(int(FlowStatus.VALID)), dtype=wp.uint8, device=dev)
  skip = wp.zeros(1, dtype=bool, device=dev)

  tbl = OutputTable()
  tbl.wants = WANT_RGB
  tbl.world_skip = skip
  tbl.hdr = wp.uint64(hdr.ptr)
  tbl.depth = wp.uint64(depth.ptr)
  tbl.flow_status = wp.uint64(status.ptr)
  out = OutputArrays()
  out.table = tbl
  out.rows = 1
  out.row = npix
  out.bits = OUT_HDR | OUT_DEPTH
  out.half = 0

  tmp = temporal_state.Temporal()
  tmp.frame = wp.zeros(1, dtype=int, device=dev)
  tmp.count = wp.zeros((1, 1), dtype=int, device=dev)
  tmp.motion = wp.zeros((1, npix), dtype=wp.vec2, device=dev)
  tmp.reset_history = wp.zeros(1, dtype=wp.uint8, device=dev)
  tmp.flags = temporal_state.TEMPORAL_TAA
  lenses = wp.array([_make_lens(0, WANT_RGB)], dtype=Lens, device=dev)
  exp = wp.ones(1, dtype=float, device=dev)

  for f in range(4):
    hdr.assign(hdr_init)
    tmp.frame.fill_(f)
    tmp.count.fill_(f)
    taa.run(out, tmp, exp, lenses)

  res = hdr.numpy().reshape(h, w, 3)
  assert res[1, 1, 0] == pytest.approx(200000.0, rel=5e-3)
  assert res[10, 10, 0] == pytest.approx(1.0e-7, rel=2e-2)

  # Sub-pixel Catmull-Rom fetch right next to the 200,000-nit highlight must NOT ring down to 0!
  @wp.kernel
  def _probe(hist: wp.array3d[wp.uint32], out_v: wp.array1d[wp.vec3]):
    out_v[0] = taa_lib._sample_catmull_rom_5tap(hist, 0, 1, 0, 12, 12, wp.vec2(4.75, 2.5), 1.0)

  probe_out = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_probe, dim=1, inputs=[taa.history], outputs=[probe_out], device=dev)
  val = float(probe_out.numpy()[0, 0])
  assert val > 0.1, f"Catmull-Rom rang down to {val} next to bright highlight"


# ---------------------------------------------------------------------------
# P0-6: Host colorimetry `_white_xy_host` matches device at extreme Kelvin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kelvin", [1000.0, 1001.0, 25000.0, 40000.0])
@pytest.mark.parametrize("tint", [-0.5, 0.5])
def test_p0_6_white_xy_host_matches_device_at_bounds(kelvin: float, tint: float) -> None:
  """Host `_white_xy_host` / `adaptation_matrix_host` preserves tint at <=1000K and >=25000K."""
  xy_dev, mat_dev = colorimetry.white_balance([(kelvin, tint)])
  xy_host = colorimetry._white_xy_host(kelvin, tint)  # noqa: SLF001
  xy_zero = colorimetry._white_xy_host(kelvin, 0.0)  # noqa: SLF001
  assert np.hypot(xy_host[0] - xy_zero[0], xy_host[1] - xy_zero[1]) > 1e-3
  np.testing.assert_allclose(xy_host, xy_dev[0], atol=1e-4)
  mat_host = np.asarray(colorimetry.adaptation_matrix_host(kelvin, tint), dtype=np.float32).reshape(3, 3)
  np.testing.assert_allclose(mat_host, mat_dev[0], atol=1e-3)


# ---------------------------------------------------------------------------
# P0-7 & P1-1: Locked auto-exposure empty-world lock & runtime tweaks
# ---------------------------------------------------------------------------


def test_p0_7_p1_1_locked_auto_exposure_empty_world_and_runtime_tweaks() -> None:
  """Empty/miss worlds lock on frame 1 (no permanent host_copy stall), and locked mode honors
  runtime compensation / key / min_ev / max_ev changes immediately without re-metering."""
  empty_gpu = rw.upload(_simple_card_scene(light_intensity=0.0, with_geo=False), device="cpu")
  cfg = rw.RenderSettings(
    aa=rw.settings.AntiAliasing(mode="none"),
    exposure=rw.settings.Exposure(mode="auto", adaptation="locked"),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False, background=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(empty_gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(_cam_pose_z2())
    r.render()
    assert r._imaging is not None and r._imaging.auto is not None  # noqa: SLF001
    # Empty/black frame records fallback state `2` and stays unlocked so later lit frames meter.
    assert int(r._imaging.auto.valid.numpy()[0, 0]) == 2  # noqa: SLF001
    assert r._exposure_locked is False  # noqa: SLF001

  # Lit card: runtime compensation tweak applies immediately in locked mode without re-metering.
  lit_gpu = rw.upload(_simple_card_scene(light_intensity=50.0, with_geo=True), device="cpu")
  with rw.Renderer(lit_gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(_cam_pose_z2())
    r.render()
    assert r._exposure_locked is True  # noqa: SLF001
    ev0 = float(r._imaging.auto.ev.numpy()[0, 0])  # noqa: SLF001
    rgb0 = float(r.outputs.rgb.numpy()[0, 0, 8, 8, 0])

    r.update_settings(**{"exposure.compensation": 1.0})
    r.render()
    ev1 = float(r._imaging.auto.ev.numpy()[0, 0])  # noqa: SLF001
    rgb1 = float(r.outputs.rgb.numpy()[0, 0, 8, 8, 0])
    assert ev1 == pytest.approx(ev0 - 1.0, abs=1e-4)
    assert rgb1 > rgb0 + 15.0
    assert r._exposure_locked is True  # noqa: SLF001


# ---------------------------------------------------------------------------
# P0-8 & P1-3: Decals broadcast world_skip & active worlds
# ---------------------------------------------------------------------------


def test_p0_8_p1_3_decals_broadcast_skip_and_active_worlds() -> None:
  """Broadcast `(1,)` `world_skip` skips ALL worlds (not only w=0), and `worlds` restricts work."""
  dev = wp.get_device("cpu")
  nworld, w, h = 3, 16, 16
  dpass = DecalPass(dev, nworld, w, h)
  d = make_decal(pos=(0.0, 0.0, 0.0), size=(4.0, 4.0, 1.0), color=(1.0, 0.0, 0.0, 1.0), fade_edge=0.0)
  decals = wp.array([d], dtype=Decal, device=dev).reshape((1, 1))
  cam_pos = wp.full((nworld,), wp.vec3(0.0, 0.0, 2.0), dtype=wp.vec3, device=dev)
  cam_rot = wp.full((nworld,), wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), dtype=wp.mat33, device=dev)
  fovy = wp.full((nworld,), 45.0, dtype=float, device=dev)
  pos = wp.zeros((nworld, h, w), dtype=wp.vec3, device=dev)
  nrm = wp.full((nworld, h, w), wp.vec3(0.0, 0.0, 1.0), dtype=wp.vec3, device=dev)
  col = wp.full((nworld, h, w), wp.vec3(0.0, 1.0, 0.0), dtype=wp.vec3, device=dev)

  # Broadcast skip=[True] must skip worlds 0, 1, AND 2!
  skip_all = wp.array([True], dtype=wp.bool, device=dev)
  dpass.apply(
    decals, cam_pos=cam_pos, cam_rot=cam_rot, cam_fovy_deg=fovy, position=pos, normal=nrm, color_buf=col, world_skip=skip_all
  )
  np.testing.assert_allclose(col.numpy()[..., 1], 1.0)
  np.testing.assert_allclose(col.numpy()[..., 0], 0.0)

  # Active worlds=[1] modifies ONLY world 1; worlds 0 and 2 stay untouched.
  active = wp.array([1], dtype=wp.int32, device=dev)
  dpass.apply(
    decals, cam_pos=cam_pos, cam_rot=cam_rot, cam_fovy_deg=fovy, position=pos, normal=nrm, color_buf=col, worlds=active
  )
  arr = col.numpy()
  np.testing.assert_allclose(arr[0, :, :, 0], 0.0)
  np.testing.assert_allclose(arr[1, :, :, 0], 1.0)
  np.testing.assert_allclose(arr[2, :, :, 0], 0.0)


# ---------------------------------------------------------------------------
# P0-9 & P1-2: SVGF lazy AO, active worlds, WANT_RGB, ortho/bundle projection
# ---------------------------------------------------------------------------


def test_p0_9_p1_2_svgf_lazy_ao_active_worlds_want_rgb_and_ortho() -> None:
  """SVGF allocates AO buffers lazily, respects `cams.worlds` and `WANT_RGB`, and handles
  orthographic virtual specular reprojection cleanly."""
  dev = wp.get_device("cpu")
  nworld, w, h = 2, 8, 8
  npix = w * h
  den = svgf_lib.SvgfDenoiser(dev, nworld, [(w, h), (w, h)], [0, npix], rtao=False)
  assert den.prev_ao.shape == (1, 1) and den.ao_a.shape == (1, 1) and den.ao_b.shape == (1, 1)
  den.ensure_ao(True)
  assert den.prev_ao.shape == (nworld, 2 * npix) and den.ao_a.shape == (nworld, 2 * npix)
  den.ensure_ao(False)
  assert den.prev_ao.shape == (1, 1)

  total = 2 * npix
  hdr = wp.full((nworld, total), wp.vec3(0.9, 0.9, 0.9), dtype=wp.vec3, device=dev)
  depth = wp.full((nworld, total), 2.0, dtype=wp.float32, device=dev)
  normal = wp.full((nworld, total), wp.vec3(0.0, 0.0, 1.0), dtype=wp.vec3, device=dev)
  pos = wp.zeros((nworld, total), dtype=wp.vec3, device=dev)
  rough = wp.full((nworld, total), 0.1, dtype=wp.float32, device=dev)
  seg = wp.ones((nworld, total), dtype=wp.int32, device=dev)
  status = wp.full((nworld, total), int(FlowStatus.VALID), dtype=wp.uint8, device=dev)
  skip = wp.zeros(nworld, dtype=bool, device=dev)

  tbl = OutputTable()
  tbl.wants = WANT_RGB | WANT_DEPTH
  tbl.world_skip = skip
  tbl.hdr, tbl.depth, tbl.normal, tbl.position = (wp.uint64(a.ptr) for a in (hdr, depth, normal, pos))
  tbl.roughness, tbl.seg, tbl.flow_status = (wp.uint64(a.ptr) for a in (rough, seg, status))
  out = OutputArrays()
  out.table, out.rows, out.row = tbl, nworld, total
  out.bits = OUT_HDR | OUT_DEPTH | OUT_NORMAL | OUT_POSITION | OUT_ROUGHNESS | OUT_SEG | OUT_FLOW_STATUS

  tmp = temporal_state.Temporal()
  tmp.frame = wp.zeros(nworld, dtype=int, device=dev)
  tmp.count = wp.ones((nworld, 2), dtype=int, device=dev)
  tmp.gz = wp.zeros((nworld, 2, total), dtype=wp.float16, device=dev)
  tmp.motion = wp.zeros((nworld, total), dtype=wp.vec2, device=dev)
  pc = temporal_state.PrevCamera()
  pc.pos = wp.vec3(0.0, 0.0, 2.0)
  pc.rot = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
  pc.fovy = 2.0
  tmp.prev_camera = wp.full((nworld, 2), pc, dtype=temporal_state.PrevCamera, device=dev)
  tmp.prev_instance_pos = wp.zeros((nworld, 1), dtype=wp.vec3, device=dev)
  tmp.prev_instance_rot = wp.zeros((nworld, 1), dtype=wp.mat33, device=dev)
  tmp.reset_history = wp.zeros(nworld, dtype=wp.uint8, device=dev)
  tmp.jitter = wp.zeros(nworld, dtype=wp.vec2, device=dev)
  tmp.diffuse_irrad = wp.full((nworld, total), wp.vec3(0.2, 0.2, 0.2), dtype=wp.vec3, device=dev)
  tmp.specular_rad = wp.full((nworld, total), wp.vec3(0.1, 0.1, 0.1), dtype=wp.vec3, device=dev)
  tmp.diffuse_albedo = wp.full((nworld, total), wp.vec3h(0.5, 0.5, 0.5), dtype=wp.vec3h, device=dev)
  tmp.refl_dist = wp.full((nworld, total), wp.float16(1.5), dtype=wp.float16, device=dev)
  tmp.geo_normal_oct = wp.zeros((nworld, total), dtype=wp.uint32, device=dev)
  tmp.flags = temporal_state.TEMPORAL_SVGF

  # Cam 0: ortho + WANT_RGB; Cam 1: depth-only (WANT_RGB == 0). Active worlds: only [1].
  cams = Cameras()
  cams.lens = wp.array(
    [_make_lens(0, WANT_RGB | WANT_DEPTH, int(ProjectionType.ORTHOGRAPHIC)), _make_lens(npix, WANT_DEPTH)],
    dtype=Lens,
    device=dev,
  )
  cams.camera_pos = wp.full((nworld, 2), wp.vec3(0.0, 0.0, 2.0), dtype=wp.vec3, device=dev)
  cams.camera_rot = wp.full((nworld, 2), wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), dtype=wp.mat33, device=dev)
  cams.camera_fovy = wp.full((nworld, 2), 2.0, dtype=float, device=dev)
  cams.camera_intrinsics = wp.zeros((nworld, 2), dtype=wp.vec4, device=dev)
  cams.camera_distortion = wp.zeros((nworld, 2), dtype=lens_coefficients, device=dev)
  cams.camera_res = wp.array([wp.vec2i(w, h), wp.vec2i(w, h)], dtype=wp.vec2i, device=dev)
  cams.worlds = wp.array([1], dtype=int, device=dev)
  cams.nworld = 1
  cams.nrender = 2
  cams.nray = total

  den.run(out, tmp, cams, passes=2, alpha=0.2)
  # World 0 was not in `cams.worlds`, so its history/hdr remained untouched.
  assert int(den.prev_hist_len.numpy()[0, 0]) == 0
  # World 1 cam 0 ran cleanly on orthographic projection; cam 1 (no WANT_RGB) was skipped.
  assert int(den.prev_hist_len.numpy()[1, 0]) > 0
  assert int(den.prev_hist_len.numpy()[1, npix]) == 0
  assert np.isfinite(hdr.numpy()).all()


# ---------------------------------------------------------------------------
# P0-10, P0-11, P0-12, P1-4..P1-9, P2
# ---------------------------------------------------------------------------


def test_p0_10_gi_bake_updates_rebuild_gi() -> None:
  rows = {r.name: r for r in rw.RenderSettings.fields_table()}
  assert rows["gi.bake_updates"].rebuild == "gi"
  s1 = rw.RenderSettings(gi=rw.settings.GI(bake_updates=2))
  s2 = rw.RenderSettings(gi=rw.settings.GI(bake_updates=6))
  assert s1.rebuild_inputs("gi") != s2.rebuild_inputs("gi")


def test_p0_11_p1_4_sensor_fxaa_keeps_hdr_and_isp_only_skips_color_pass(monkeypatch: pytest.MonkeyPatch) -> None:
  """FXAA + Sensor + log_hdr keeps `color_pass_hdr`; ISP-only skips `color_pass`."""
  gpu = rw.upload(_simple_card_scene(light_intensity=400.0), device="cpu")

  # 1. FXAA + Sensor + log_hdr LUT stays on linear HDR path (does not silently drop log_hdr).
  cfg_fxaa = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth"),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    post=rw.settings.Post(tone_mapper="clamp"),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    aa=rw.settings.AntiAliasing(mode="fxaa"),
    grading=rw.settings.Grading(lut="identity", lut_input_space="log_hdr"),
    sensor=rw.settings.Sensor(vignette=(-0.1, 0.0, 0.0)),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg_fxaa) as r:
    r.camera_pose.assign(_cam_pose_z2())
    r.render()
    assert r._lut_fused is True  # noqa: SLF001

  # 2. ISP-only (`bayer="rggb"`) skips `color_pass` and `color_pass_hdr` completely.
  cfg_isp = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    sensor=rw.settings.Sensor(bayer="rggb"),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg_isp) as r:
    r.camera_pose.assign(_cam_pose_z2())
    assert r._sensor is not None and not r._sensor.pixel_color_on and r._sensor.isp_on  # noqa: SLF001
    r.render()
    launched: list[str] = []
    orig_launch = wp.launch

    def _rec(kernel, *args, **kwargs):
      launched.append(getattr(kernel, "key", str(kernel)))
      return orig_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", _rec)
    r.render()
    monkeypatch.setattr(wp, "launch", orig_launch)
    assert any("bayer_mosaic" in k for k in launched), launched
    assert not any("color_pass" in k for k in launched), launched


def test_p0_12_renderer_close_releases_all_tables() -> None:
  gpu = rw.upload(_simple_card_scene(), device="cpu")
  cfg = rw.RenderSettings(gi=NO_GI, performance=rw.settings.Performance(traversal="software"))
  r = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(8, 8), settings=cfg)
  r.close()
  for attr in ("_per_world", "_tables", "_rig", "_software", "_absent", "_active", "_seed", "_buffers"):
    assert getattr(r, attr) is None, attr
  r.close()  # idempotent


def test_p1_5_fxaa_ortho_bend_zero_on_tilted_plane_and_one_on_silhouette() -> None:
  """On orthographic cameras, linear depth is affine on tilted planes (bend == 0), while a
  hit/miss silhouette gives bend == 1."""

  @wp.kernel
  def _check_ortho_bend(out_bends: wp.array1d[float]):
    # Tilted plane in ortho: linear depths 2.0, 2.5, 3.0 -> bend == 0.0
    out_bends[0] = fxaa_lib.bend(2.0, 2.5, 3.0)
    # Ortho silhouette: hit (2.0) next to miss (-1.0) -> bend == 1.0
    out_bends[1] = fxaa_lib.bend(2.0, 2.0, -1.0)
    # Ortho sky: all misses (-1.0) -> bend == 0.0
    out_bends[2] = fxaa_lib.bend(-1.0, -1.0, -1.0)

  out = wp.zeros(3, dtype=float, device="cpu")
  wp.launch(_check_ortho_bend, dim=1, inputs=[], outputs=[out], device="cpu")
  b = out.numpy()
  assert b[0] == pytest.approx(0.0, abs=1e-6)
  assert b[1] == pytest.approx(1.0, abs=1e-6)
  assert b[2] == pytest.approx(0.0, abs=1e-6)


def test_p1_6_p1_7_p1_8_p1_9_p2_checks() -> None:
  # P1-6: log_hdr with lut=None does not force deferred_display.
  s_no_lut = rw.RenderSettings(
    exposure=rw.settings.Exposure(mode="manual"),
    grading=rw.settings.Grading(lut=None, lut_input_space="log_hdr"),
  )
  assert not s_no_lut.deferred_display()

  # P1-7: focal_length_y_px honors custom Lens.intrinsics over fovy_deg.
  @wp.kernel
  def _check_fy(lenses: wp.array1d[Lens], intr: wp.array1d[wp.vec4], out_fy: wp.array1d[float]):
    out_fy[0] = display_helpers.focal_length_y_px(lenses[0], intr[0], 60.0, 100, 100)

  lens = _make_lens()
  lens.sensorsize = wp.vec2(0.02, 0.02)
  # fx = fy = 0.04 m on 0.02 m sensor -> fy_px = 100 * 0.04 / 0.02 = 200 px (not 60 deg = 86.6 px)
  fy_out = wp.zeros(1, dtype=float, device="cpu")
  wp.launch(
    _check_fy,
    dim=1,
    inputs=[wp.array([lens], dtype=Lens, device="cpu"), wp.array([wp.vec4(0.04, 0.04, 0.0, 0.0)], dtype=wp.vec4, device="cpu")],
    outputs=[fy_out],
    device="cpu",
  )
  assert float(fy_out.numpy()[0]) == pytest.approx(200.0, rel=1e-4)

  # P1-7 & P1-8: TiledDoF and SeparableSSS accept lens+intrinsics and float mask (via host_copy).
  dev = wp.get_device("cpu")
  hdr = wp.ones((1, 8, 8), dtype=wp.vec3, device=dev)
  depth = wp.full((1, 8, 8), 2.0, dtype=float, device=dev)
  mask = wp.full((1, 8, 8), 0.5, dtype=float, device=dev)
  sss_lib.SeparableSSS(dev, 1, 8, 8).apply(hdr, depth, mask=mask, strength=0.5)
  dof_lib.TiledDoF(dev, 1, 8, 8).apply(hdr, depth, aperture=0.1, focus_dist=1.0)
  assert np.isfinite(hdr.numpy()).all()

  # P1-9: Lut3DPass.set(None) resets world_indices to 1-element [-1].
  lp = lut_lib.Lut3DPass(dev, 4, [(8, 8)])
  lp.set("warm", world_indices=[0, 0, 0, 0])
  assert lp.world_indices.shape == (4,)
  lp.set(None)
  assert lp.world_indices.shape == (1,) and int(lp.world_indices.numpy()[0]) == -1

  # P2: BALANCED / QUALITY exported in rw.settings; dead block-dim constants removed from resolve.
  assert rw.settings.BALANCED is rw.BALANCED
  assert rw.settings.QUALITY is rw.QUALITY
  assert not hasattr(resolve, "PRIMITIVE_BLOCK_DIM")
  assert not hasattr(resolve, "DEFAULT_BLOCK_DIM")
