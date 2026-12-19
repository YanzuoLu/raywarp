"""Targeted regression tests for post-processing hardening (SVGF, TAA, FXAA, AutoExposure,
SSS, Post-DoF, Bloom, Lens, Sensor, ISP, Temporal)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.kernels.abi.output_layout import (
  OUT_DEPTH,
  OUT_FLOW_STATUS,
  OUT_HDR,
  OUT_MISS_FAR,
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
  EnvironmentArrays,
  Lens,
  OutputArrays,
  OutputTable,
)
from raywarp.core.post.aa import taa as taa_lib
from raywarp.core.post.denoise import svgf as svgf_lib
from raywarp.core.post.display import bloom as bloom_lib
from raywarp.core.post.display import deferred
from raywarp.core.post.display import dof as dof_lib
from raywarp.core.post.display import lens as lens_lib
from raywarp.core.post.display import sss as sss_lib
from raywarp.core.post.exposure import auto as exposure_lib
from raywarp.core.post.exposure import source as exposure_source
from raywarp.core.post.sensor import effects as sensor_effects
from raywarp.core.post.sensor import isp as sensor_isp
from raywarp.core.post.sensor.inputs import SensorParams
from raywarp.core.post.temporal import state as temporal_state
from raywarp.core.trace.rays import camera as cam_rays


def _ptr(arr: wp.array) -> wp.uint64:
  return wp.uint64(arr.ptr or 0)


def _make_lens(adr: int = 0, wants: int = WANT_RGB | WANT_DEPTH, zfar: float = 100.0) -> Lens:
  l = Lens()
  l.projection = 0
  l.sensorsize = wp.vec2(0.0, 0.0)
  l.znear = 0.01
  l.zfar = zfar
  l.exposure = 1.0
  l.adr = adr
  l.wants = wants
  l.scale = 1
  l.aperture_radius = 0.0
  l.focus_distance = 1.0
  l.rolling_shutter = 0.0
  return l


# ---------------------------------------------------------------------------
# 1. SVGF: no-RTAO OOB guard, NaN/Inf sanitization, passes validation
# ---------------------------------------------------------------------------


def _make_svgf_fixtures(nworld: int, w: int, h: int, device: str = "cpu"):
  npix = w * h
  hdr = wp.zeros((nworld, npix), dtype=wp.vec3, device=device)
  depth = wp.full((nworld, npix), 2.0, dtype=wp.float32, device=device)
  normal = wp.full((nworld, npix), wp.vec3(0.0, 0.0, 1.0), dtype=wp.vec3, device=device)
  pos = wp.zeros((nworld, npix), dtype=wp.vec3, device=device)
  rough = wp.full((nworld, npix), 0.5, dtype=wp.float32, device=device)
  seg = wp.ones((nworld, npix), dtype=wp.int32, device=device)
  flow_status = wp.full((nworld, npix), int(FlowStatus.VALID), dtype=wp.uint8, device=device)
  world_skip = wp.zeros(nworld, dtype=bool, device=device)

  tbl = OutputTable()
  tbl.wants = WANT_RGB | WANT_DEPTH
  tbl.world_skip = world_skip
  tbl.hdr = _ptr(hdr)
  tbl.depth = _ptr(depth)
  tbl.normal = _ptr(normal)
  tbl.position = _ptr(pos)
  tbl.roughness = _ptr(rough)
  tbl.seg = _ptr(seg)
  tbl.flow_status = _ptr(flow_status)

  out = OutputArrays()
  out.table = tbl
  out.rows = nworld
  out.row = npix
  out.bits = OUT_HDR | OUT_DEPTH | OUT_NORMAL | OUT_POSITION | OUT_ROUGHNESS | OUT_SEG | OUT_FLOW_STATUS
  out.half = 0

  tmp = temporal_state.Temporal()
  tmp.frame = wp.zeros(nworld, dtype=int, device=device)
  tmp.count = wp.zeros((nworld, 1), dtype=int, device=device)
  tmp.gz = wp.zeros((nworld, 2, npix), dtype=wp.float16, device=device)
  tmp.motion = wp.zeros((nworld, npix), dtype=wp.vec2, device=device)
  tmp.prev_camera = wp.zeros((nworld, 1), dtype=temporal_state.PrevCamera, device=device)
  tmp.prev_instance_pos = wp.zeros((nworld, 1), dtype=wp.vec3, device=device)
  tmp.prev_instance_rot = wp.zeros((nworld, 1), dtype=wp.mat33, device=device)
  tmp.reset_history = wp.zeros(nworld, dtype=wp.uint8, device=device)
  tmp.jitter = wp.zeros(nworld, dtype=wp.vec2, device=device)
  tmp.diffuse_irrad = wp.full((nworld, npix), wp.vec3(1.0, 0.8, 0.6), dtype=wp.vec3, device=device)
  tmp.specular_rad = wp.full((nworld, npix), wp.vec3(0.2, 0.2, 0.2), dtype=wp.vec3, device=device)
  tmp.diffuse_albedo = wp.full((nworld, npix), wp.vec3h(0.5, 0.5, 0.5), dtype=wp.vec3h, device=device)
  tmp.refl_dist = wp.zeros((nworld, npix), dtype=wp.float16, device=device)
  tmp.geo_normal_oct = wp.zeros((nworld, npix), dtype=wp.uint32, device=device)
  tmp.flags = temporal_state.TEMPORAL_SVGF

  cams = Cameras()
  cams.lens = wp.array([_make_lens(0)], dtype=Lens, device=device)
  cams.camera_pos = wp.zeros((nworld, 1), dtype=wp.vec3, device=device)
  cams.camera_rot = wp.full((nworld, 1), wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), dtype=wp.mat33, device=device)
  cams.camera_fovy = wp.full((nworld, 1), 60.0, dtype=float, device=device)
  cams.camera_res = wp.array([wp.vec2i(w, h)], dtype=wp.vec2i, device=device)
  cams.nworld = nworld
  cams.nrender = 1
  cams.nray = npix

  keep = (hdr, depth, normal, pos, rough, seg, flow_status, world_skip)
  return out, tmp, cams, keep


def test_svgf_passes_validation() -> None:
  dev = wp.get_device("cpu")
  den = svgf_lib.SvgfDenoiser(dev, 1, [(4, 4)], [0])
  out, tmp, cams, _keep = _make_svgf_fixtures(1, 4, 4, "cpu")
  with pytest.raises(ValueError, match="passes"):
    den.run(out, tmp, cams, passes=0, alpha=0.1)


def test_svgf_without_rtao_no_oob_and_nan_inf_sanitized() -> None:
  """SVGF with `rtao_raw=None` never reads OOB on `(1, 1)` dummy, skips AO filter writes, and
  sanitizes NaN/+Inf HDR, diffuse, specular, and `refl_dist` without poisoning output/moments."""
  dev = wp.get_device("cpu")
  nworld, w, h = 2, 8, 8
  den = svgf_lib.SvgfDenoiser(dev, nworld, [(w, h)], [0])
  out, tmp, cams, (hdr, *_rest) = _make_svgf_fixtures(nworld, w, h, "cpu")

  # Seed sentinel in ao_a/ao_b/prev_ao to prove rtao_on==0 skips writing AO buffers.
  den.ao_a.fill_(0.42)
  den.ao_b.fill_(0.42)
  den.prev_ao.fill_(wp.float16(0.42))

  # Inject +Inf, -Inf, and NaN in hdr, diffuse_irrad, specular_rad, and refl_dist.
  hdr_np = np.full((nworld, w * h, 3), 0.7, dtype=np.float32)
  hdr_np[0, 5] = [np.inf, np.nan, -np.inf]
  hdr.assign(hdr_np)

  diff_np = np.full((nworld, w * h, 3), 1.0, dtype=np.float32)
  diff_np[0, 5] = [np.inf, np.nan, 1e20]
  diff_np[1, 10] = [1e30, 1e30, 1e30]
  tmp.diffuse_irrad.assign(diff_np)

  spec_np = np.full((nworld, w * h, 3), 0.2, dtype=np.float32)
  spec_np[0, 5] = [np.nan, np.inf, -5.0]
  spec_np[1, 10] = [1e30, 0.0, 0.0]
  tmp.specular_rad.assign(spec_np)

  refl_np = np.zeros((nworld, w * h), dtype=np.float32)
  refl_np[0, 5] = np.inf
  refl_np[1, 10] = np.nan
  tmp.refl_dist.assign(refl_np.astype(np.float16))

  # Run 2 frames (frame 0 cold, frame 1 temporal reprojection with virtual spec path active).
  den.run(out, tmp, cams, passes=3, alpha=0.1, rtao_raw=None, rtao_strength=0.0)
  tmp.count.fill_(1)
  den.run(out, tmp, cams, passes=3, alpha=0.1, rtao_raw=None, rtao_strength=0.0)

  out_hdr = hdr.numpy()
  assert np.isfinite(out_hdr).all(), "SVGF output contains NaN/Inf"
  assert np.isfinite(den.prev_diff.numpy()).all()
  assert np.isfinite(den.prev_spec.numpy()).all()
  assert np.isfinite(den.prev_m_diff.numpy()).all()
  assert np.isfinite(den.prev_m_spec.numpy()).all()
  # AO buffers were completely untouched when rtao_raw is None.
  np.testing.assert_allclose(den.ao_a.numpy(), 0.42, rtol=1e-5)
  np.testing.assert_allclose(den.ao_b.numpy(), 0.42, rtol=1e-5)
  np.testing.assert_allclose(den.prev_ao.numpy().astype(np.float32), 0.42, atol=1e-3)


# ---------------------------------------------------------------------------
# 2. TAA: Catmull-Rom 12-texel accuracy, +Inf sanitization, sky depth, WANT_RGB & active worlds
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_catmull_rom(
  history: wp.array3d[wp.uint32],
  width: int,
  height: int,
  pts: wp.array1d[wp.vec2],
  exp_s: float,
  out: wp.array1d[wp.vec3],
):
  i = wp.tid()
  out[i] = taa_lib._sample_catmull_rom_5tap(history, 0, 0, 0, width, height, pts[i], exp_s)


@wp.kernel
def _pack_unpack_hist(
  src: wp.array1d[wp.vec3],
  packed: wp.array3d[wp.uint32],
  unpacked: wp.array1d[wp.vec3],
):
  i = wp.tid()
  p = taa_lib._pack_hdr(src[i])
  packed[0, 0, i] = p
  unpacked[i] = taa_lib._unpack_hdr(p)


def _ref_catmull_rom_5tap_np(img: np.ndarray, px: float, py: float) -> np.ndarray:
  h, w = img.shape[:2]

  def bilinear(u: float, v: float) -> np.ndarray:
    fx = max(0.0, min(u - 0.5, float(w - 1)))
    fy = max(0.0, min(v - 0.5, float(h - 1)))
    x0 = int(np.floor(fx))
    y0 = int(np.floor(fy))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    tx, ty = fx - x0, fy - y0
    top = img[y0, x0] * (1.0 - tx) + img[y0, x1] * tx
    bot = img[y1, x0] * (1.0 - tx) + img[y1, x1] * tx
    return top * (1.0 - ty) + bot * ty

  sx, sy = px - 0.5, py - 0.5
  bx, by = np.floor(sx), np.floor(sy)
  fx, fy = sx - bx, sy - by
  wx = [fx * (-0.5 + fx * (1.0 - 0.5 * fx)), 1.0 + fx * fx * (-2.5 + 1.5 * fx), fx * (0.5 + fx * (2.0 - 1.5 * fx)), fx * fx * (-0.5 + 0.5 * fx)]
  wy = [fy * (-0.5 + fy * (1.0 - 0.5 * fy)), 1.0 + fy * fy * (-2.5 + 1.5 * fy), fy * (0.5 + fy * (2.0 - 1.5 * fy)), fy * fy * (-0.5 + 0.5 * fy)]
  wx12, wy12 = wx[1] + wx[2], wy[1] + wy[2]
  tc1_x, tc1_y = bx + 0.5, by + 0.5
  tc12_x, tc12_y = tc1_x + wx[2] / max(wx12, 1e-6), tc1_y + wy[2] / max(wy12, 1e-6)
  w_top, w_left, w_mid, w_right, w_bot = wx12 * wy[0], wx[0] * wy12, wx12 * wy12, wx[3] * wy12, wx12 * wy[3]
  acc = (
    bilinear(tc12_x, tc1_y - 1.0) * w_top
    + bilinear(tc1_x - 1.0, tc12_y) * w_left
    + bilinear(tc12_x, tc12_y) * w_mid
    + bilinear(tc1_x + 2.0, tc12_y) * w_right
    + bilinear(tc12_x, tc1_y + 2.0) * w_bot
  )
  res = acc / max(w_top + w_left + w_mid + w_right + w_bot, 1e-6)
  ix1, ix2 = max(0, min(int(bx), w - 1)), max(0, min(int(bx) + 1, w - 1))
  iy1, iy2 = max(0, min(int(by), h - 1)), max(0, min(int(by) + 1, h - 1))
  c4 = np.stack([img[iy1, ix1], img[iy1, ix2], img[iy2, ix1], img[iy2, ix2]])
  return np.clip(res, c4.min(axis=0), c4.max(axis=0))


def test_taa_catmull_rom_12texel_matches_reference() -> None:
  rng = np.random.default_rng(7)
  w, h = 10, 8
  exp_s = 1.5
  img_lin = rng.uniform(0.1, 5.0, size=(h, w, 3)).astype(np.float32)
  src_wp = wp.array(img_lin.reshape(w * h, 3), dtype=wp.vec3, device="cpu")
  hist = wp.zeros((1, 1, w * h), dtype=wp.uint32, device="cpu")
  unpacked_wp = wp.zeros(w * h, dtype=wp.vec3, device="cpu")
  wp.launch(_pack_unpack_hist, dim=w * h, inputs=[src_wp], outputs=[hist, unpacked_wp], device="cpu")
  img_unpacked = unpacked_wp.numpy().reshape(h, w, 3) * exp_s
  lum = 0.2126 * img_unpacked[..., 0] + 0.7152 * img_unpacked[..., 1] + 0.0722 * img_unpacked[..., 2]
  scale = np.where(lum > 1e-4, np.log(1.0 + lum) / np.maximum(lum, 1e-4), 1.0 - 0.5 * lum + (1.0 / 3.0) * lum * lum)
  img_tm = img_unpacked * scale[..., None]
  coords = [
    (0.1, 0.2),
    (0.5, 0.5),
    (1.25, 2.75),
    (4.8, 3.3),
    (w - 0.2, h - 0.3),
    (w - 1.1, 0.4),
    (0.0, h - 0.1),
  ]
  pts = wp.array([wp.vec2(px, py) for px, py in coords], dtype=wp.vec2, device="cpu")
  out = wp.zeros(len(coords), dtype=wp.vec3, device="cpu")
  wp.launch(_eval_catmull_rom, dim=len(coords), inputs=[hist, w, h, pts, exp_s], outputs=[out], device="cpu")
  got = out.numpy()
  expected = np.stack([_ref_catmull_rom_5tap_np(img_tm, px, py) for px, py in coords])
  np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_taa_sanitizes_inf_ignores_sky_depth_and_respects_active_and_wants() -> None:
  dev = wp.get_device("cpu")
  nworld, w, h = 2, 6, 6
  npix = w * h
  # Two cameras: cam 0 wants RGB, cam 1 has WANT_RGB == 0 (depth-only).
  total = 2 * npix
  hdr = wp.full((nworld, total), wp.vec3(1.0, 1.0, 1.0), dtype=wp.vec3, device=dev)
  depth = wp.full((nworld, total), 50.0, dtype=wp.float32, device=dev)  # == zfar (sky miss)
  flow_status = wp.full((nworld, total), int(FlowStatus.VALID), dtype=wp.uint8, device=dev)
  world_skip = wp.zeros(nworld, dtype=bool, device=dev)

  tbl = OutputTable()
  tbl.wants = WANT_RGB | WANT_DEPTH
  tbl.world_skip = world_skip
  tbl.hdr = _ptr(hdr)
  tbl.depth = _ptr(depth)
  tbl.flow_status = _ptr(flow_status)
  out = OutputArrays()
  out.table = tbl
  out.rows = nworld
  out.row = total
  out.bits = OUT_HDR | OUT_DEPTH | OUT_FLOW_STATUS | OUT_MISS_FAR
  out.half = 0

  tmp = temporal_state.Temporal()
  tmp.frame = wp.zeros(nworld, dtype=int, device=dev)
  tmp.count = wp.zeros((nworld, 2), dtype=int, device=dev)
  tmp.motion = wp.zeros((nworld, total), dtype=wp.vec2, device=dev)
  tmp.reset_history = wp.zeros(nworld, dtype=wp.uint8, device=dev)
  tmp.flags = temporal_state.TEMPORAL_TAA

  exposure = wp.ones(nworld, dtype=float, device=dev)
  lens = wp.array([_make_lens(0, WANT_RGB | WANT_DEPTH, zfar=50.0), _make_lens(npix, WANT_DEPTH, zfar=50.0)], dtype=Lens, device=dev)
  taa = taa_lib.Taa(dev, nworld, [(w, h), (w, h)], [0, npix])

  # Put sentinel on cam 1 (WANT_RGB == 0) and NaN/+Inf on cam 0 world 0.
  hdr_np = np.ones((nworld, total, 3), dtype=np.float32)
  hdr_np[0, 3] = [np.inf, np.nan, -np.inf]
  hdr_np[:, npix:] = 7.5  # sentinel on cam 1
  hdr.assign(hdr_np)

  # Frame 0: warm up both worlds.
  taa.run(out, tmp, exposure, lens)
  assert np.isfinite(hdr.numpy()[:, :npix]).all()
  assert np.isfinite(taa.history.numpy()[:, 0, :npix]).all()
  # Cam 1 (WANT_RGB == 0) must stay untouched.
  np.testing.assert_array_equal(hdr.numpy()[:, npix:], 7.5)

  # Frame 1: run only world 0 via `worlds=[0]`, put distinct motion on sky neighbors vs center.
  hdr_w1_before = hdr.numpy()[1].copy()
  tmp.frame.fill_(1)
  tmp.count.fill_(1)
  hdr_np = hdr.numpy().copy()
  # Keep a small steady-state radiance change (a 2x uniform jump intentionally decays TAA history
  # via static-DR / moving-shadow reactivity) so `hist_len == 2` isolates sky-depth motion gating.
  hdr_np[0, 0:npix] = 1.05
  hdr_np[0, 14] = [np.inf, 1.05, np.nan]
  hdr_np[1, 0:npix] = 99.0  # skipped world 1 must remain 99.0 in out.hdr
  hdr.assign(hdr_np)
  hdr_w1_before = hdr.numpy()[1].copy()

  # Neighbor pixel (2, 2) has depth == zfar (50.0) and bogus huge motion, center (3, 3) has
  # depth == zfar and motion (0, 0). Since zfar is ignored, center keeps its own motion (0, 0).
  mot_np = np.zeros((nworld, total, 2), dtype=np.float32)
  mot_np[0, 2 * w + 2] = [100.0, 100.0]
  tmp.motion.assign(mot_np)

  active_worlds = wp.array([0], dtype=wp.int32, device=dev)
  taa.run(out, tmp, exposure, lens, worlds=active_worlds)
  res = hdr.numpy()
  assert np.isfinite(res[0, :npix]).all()
  # Center pixel (3, 3) accumulated history (hist_len == 2), proving sky neighbor's OOB motion
  # was ignored.
  assert int(taa.hist_len.numpy()[0, 1, 3 * w + 3]) == 2
  # Skipped world 1 was untouched by `worlds=[0]`.
  np.testing.assert_array_equal(res[1], hdr_w1_before)


# ---------------------------------------------------------------------------
# 3. Auto-exposure: +Inf finite guard, fetch_raw precision, locked early-exit
# ---------------------------------------------------------------------------


def test_auto_exposure_inf_guard_fetch_raw_and_locked_skip() -> None:
  dev = wp.get_device("cpu")
  nworld, w, h = 1, 16, 16
  hdr = wp.full((nworld, w * h), wp.vec3(1.0, 1.0, 1.0), dtype=wp.vec3, device=dev)
  hdr_np = hdr.numpy()
  hdr_np[0, :4] = [np.inf, np.inf, np.inf]
  hdr_np[0, 4:8] = [np.nan, -np.inf, 0.0]
  hdr.assign(hdr_np)

  # Tiny manual exposure (1e-30) would underflow fetch * (1 / manual); fetch_raw reads radiance
  # directly.
  src = exposure_source.Source()
  src.kind = exposure_source.HDR
  src.hdr = hdr
  src.hdr16 = wp.zeros((1, 1), dtype=wp.vec3h, device=dev)
  src.exposure = wp.array([1.0e-30], dtype=float, device=dev)
  src.lens = wp.array([_make_lens(0)], dtype=Lens, device=dev)
  src.worlds = wp.zeros(0, dtype=int, device=dev)

  ae = exposure_lib.AutoExposure(dev, nworld, 1)
  ae.configure(rw.settings.Exposure(mode="auto", adaptation="locked"))
  ae.run(src, [(w, h)], nworld)
  ev0 = float(ae.ev.numpy()[0, 0])
  assert np.isfinite(ev0)
  # Scene luminance 1.0 -> EV100 = log2(1.0 * 100 / 12.5) = 3.0 (bin center 3.0625);
  # default key 0.18 shifts by -log2(0.18 / 0.125) = -0.526 -> expected EV ~ 2.536.
  expected_ev = 3.0 - float(np.log2(rw.settings.Exposure().key / 0.125))
  assert abs(ev0 - expected_ev) < 0.2, f"expected EV ~{expected_ev:.3f}, got {ev0}"
  assert int(ae.valid.numpy()[0, 0]) == 1

  # Now change image to 1000x brighter; locked view must skip metering and keep ev0.
  hdr.fill_(wp.vec3(1000.0, 1000.0, 1000.0))
  ae.run(src, [(w, h)], nworld)
  assert float(ae.ev.numpy()[0, 0]) == pytest.approx(ev0)
  assert int(ae.histogram.numpy().sum()) == 0


# ---------------------------------------------------------------------------
# 4. SSS & DoF: active_worlds isolation, dilation > 16 px, smooth -0.25 CoC,
#    kernel registration, configure pre-upload, TAA-before-Bloom/SSS/DoF order
# ---------------------------------------------------------------------------


def test_sss_and_dof_active_worlds_isolation() -> None:
  dev = wp.get_device("cpu")
  nworld, w, h = 2, 16, 16
  hdr_init = np.zeros((nworld, w * h, 3), dtype=np.float32)
  hdr_init[:, : w * (h // 2)] = 4.0
  depth_np = np.full((nworld, w * h), 1.0, dtype=np.float32)
  fovy = wp.full((nworld, 1), 60.0, dtype=float, device=dev)
  active = wp.array([0], dtype=wp.int32, device=dev)

  # SSS active-worlds isolation.
  hdr_sss = wp.array(hdr_init.copy(), dtype=wp.vec3, device=dev)
  depth = wp.array(depth_np, dtype=float, device=dev)
  sss = sss_lib.SeparableSSS(dev, nworld, w, h)
  sss.apply_flat(hdr_sss, depth, 0, fovy_deg=fovy, cam=0, strength=1.0, width_m=0.05, worlds=active, nunit=1)
  sss_out = hdr_sss.numpy()
  assert not np.allclose(sss_out[0], hdr_init[0]), "world 0 should be diffused by SSS"
  np.testing.assert_array_equal(sss_out[1], hdr_init[1])

  # DoF active-worlds isolation.
  hdr_dof = wp.array(hdr_init.copy(), dtype=wp.vec3, device=dev)
  dof = dof_lib.TiledDoF(dev, nworld, w, h)
  dof.apply_flat(hdr_dof, depth, fovy, 0, 0, aperture=0.2, focus_dist=5.0, max_coc=12.0, worlds=active, nunit=1)
  dof_out = hdr_dof.numpy()
  assert not np.allclose(dof_out[0], hdr_init[0]), "world 0 should be blurred by DoF"
  np.testing.assert_array_equal(dof_out[1], hdr_init[1])


def test_dof_large_coc_dilation_exceeds_single_tile() -> None:
  """With `max_coc=28.0` (> 16 px tile), foreground near-field bokeh bleeds beyond 16 px."""
  dev = wp.get_device("cpu")
  w, h = 64, 32
  # Left column (x in [0, 12)) is near foreground (z=0.3, bright 10.0); right side is far
  # in-focus (z=5.0, dark 0.0).
  hdr_np = np.zeros((1, h, w, 3), dtype=np.float32)
  depth_np = np.full((1, h, w), 5.0, dtype=np.float32)
  hdr_np[0, :, :12] = 10.0
  depth_np[0, :, :12] = 0.3

  hdr = wp.array(hdr_np, dtype=wp.vec3, device=dev)
  depth = wp.array(depth_np, dtype=float, device=dev)
  dof = dof_lib.TiledDoF(dev, 1, w, h)
  dof.apply(hdr, depth, aperture=0.5, focus_dist=5.0, fovy_deg=60.0, max_coc=28.0)
  out = hdr.numpy()[0, h // 2, :, 0]
  # Tile 0 covers x=[0..15], tile 1 covers x=[16..31], tile 2 covers x=[32..47].
  # At x=33 (21 px past the foreground edge at x=12, in tile 2), foreground CoC=28 still bleeds.
  assert out[33] > 0.05, f"expected near-field bokeh bleed at x=33 (tile 2), got {out[33]}"


def test_dof_smooth_transition_across_near_coc_threshold() -> None:
  """Sweeping `center_coc` across `-0.25` in a near-field tile produces a smooth alpha ramp."""
  dev = wp.get_device("cpu")
  w, h = 32, 32
  # Constant background color = 0.0 everywhere, except center pixel (x=16, y=16) has color 1.0
  # and a far corner pixel (x=0, y=0) sets tile r_near = 12.0 via coc = -12.0.
  hdr_np = np.zeros((1, h, w, 3), dtype=np.float32)
  hdr_np[0, 16, 16] = 1.0
  hdr = wp.array(hdr_np, dtype=wp.vec3, device=dev)

  coc_vals = np.linspace(-0.20, -0.55, 15)
  center_vals = []
  tiles = wp.zeros((1, 2, 2), dtype=wp.vec2, device=dev)
  tiles_np = np.zeros((1, 2, 2, 2), dtype=np.float32)
  tiles_np[0, :, :, 0] = 12.0
  tiles_np[0, :, :, 1] = -12.0
  tiles.assign(tiles_np)
  dst = wp.zeros((1, h, w), dtype=wp.vec3, device=dev)

  hdr_flat = hdr.reshape((1, h * w))
  no_worlds = wp.zeros(0, dtype=int, device=dev)
  empty_lens = wp.zeros(1, dtype=dof_lib.Lens, device=dev)

  for c in coc_vals:
    coc_np = np.zeros((1, h, w), dtype=np.float32)
    coc_np[0, 16, 16] = float(c)
    # Give one nearby pixel at (18, 16) a near color=0.0 so tap_w > 0 near center.
    coc_np[0, 16, 18] = -6.0
    coc = wp.array(coc_np, dtype=float, device=dev)
    wp.launch(
      dof_lib._gather_bokeh_flat,
      dim=(1, h, w),
      inputs=[hdr_flat, no_worlds, empty_lens, 0, 0, w, h, coc, tiles],
      outputs=[dst],
      device=dev,
    )
    center_vals.append(float(dst.numpy()[0, 16, 16, 0]))

  diffs = np.abs(np.diff(center_vals))
  assert diffs.max() < 0.25, f"discontinuity across center_coc=-0.25: vals={center_vals}, diffs={diffs}"


def test_deferred_configure_preuploads_sss_and_registers_kernels_and_orders_taa() -> None:
  dev = wp.get_device("cpu")
  s = rw.RenderSettings(
    post=rw.settings.Post(sss_strength=0.5, sss_falloff=(0.9, 0.4, 0.2), dof_aperture=0.1, dof_mode="post", bloom_strength=0.4)
  )
  im = deferred.Imaging(dev, 1, [(16, 16)])
  im.configure(s, need_exposed=False)
  assert im._sss is not None
  assert im._sss[0]._falloff == (0.9, 0.4, 0.2)

  ff = set(deferred.first_frame_kernels(s))
  rc = set(deferred.reachable_kernels())
  for k in (*sss_lib.FLAT_KERNELS, *dof_lib.FLAT_KERNELS):
    assert k in ff and k in rc

  # Verify TAA (`pre_display`) runs BEFORE bloom extraction (zeroing HDR leaves bloom mip 0 zero).
  s_bloom = rw.RenderSettings(
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    post=rw.settings.Post(bloom_strength=0.5, bloom_threshold=1.0),
  )
  im2 = deferred.Imaging(dev, 1, [(8, 8)])
  im2.configure(s_bloom, need_exposed=False)
  hdr = wp.full((1, 64), wp.vec3(50.0, 50.0, 50.0), dtype=wp.vec3, device=dev)
  rgb = wp.zeros((1, 64), dtype=wp.uint32, device=dev)
  lens = wp.array([_make_lens(0, WANT_RGB)], dtype=Lens, device=dev)
  exposure = wp.ones(1, dtype=float, device=dev)
  fovy = wp.full((1, 1), 60.0, dtype=float, device=dev)

  src = exposure_source.Source()
  src.kind = exposure_source.HDR
  src.hdr = hdr
  src.hdr16 = im2.placeholders.vec3h
  src.exposure = exposure
  src.lens = lens
  src.worlds = wp.zeros(0, dtype=int, device=dev)

  env = EnvironmentArrays()
  env.look = wp.zeros(1, dtype=rw.core.post.grading.look.Look, device=dev)

  tbl = OutputTable()
  tbl.wants = WANT_RGB
  tbl.world_skip = wp.zeros(1, dtype=bool, device=dev)
  tbl.rgb = _ptr(rgb)
  tbl.hdr = _ptr(hdr)
  out = OutputArrays()
  out.table = tbl
  out.rows = 1
  out.row = 64
  out.bits = OUT_HDR | 1  # OUT_RGBA=1
  out.half = 0

  im2.run(src, exposure_source.HDR, env, out, fovy, None, pre_display=lambda: hdr.zero_())
  assert im2._bloom is not None
  assert float(im2._bloom[0].mips[0].numpy().max()) == 0.0


def test_bloom_extract_fast_path_and_want_rgb_skip() -> None:
  dev = wp.get_device("cpu")
  w, h = 8, 8
  hdr = wp.full((1, 2 * w * h), wp.vec3(10.0, 10.0, 10.0), dtype=wp.vec3, device=dev)
  lens = wp.array([_make_lens(0, WANT_RGB), _make_lens(w * h, WANT_DEPTH)], dtype=Lens, device=dev)
  src = exposure_source.Source()
  src.kind = exposure_source.HDR
  src.hdr = hdr
  src.hdr16 = wp.zeros((1, 1), dtype=wp.vec3h, device=dev)
  src.exposure = wp.ones(1, dtype=float, device=dev)
  src.lens = lens
  src.worlds = wp.zeros(0, dtype=int, device=dev)
  scale = wp.ones((1, 2), dtype=float, device=dev)

  b0 = bloom_lib.Bloom(dev, 1, w, h)
  mip0 = b0.extract_source(src, scale, 0, 1, threshold=1.0, knee=0.5)
  assert float(mip0.numpy().mean()) > 1.0

  # Cam 1 has WANT_RGB == 0 -> extract_source and _run_pyramid must leave all mips at 0.
  b1 = bloom_lib.Bloom(dev, 1, w, h)
  mip1 = b1.extract_source(src, scale, 1, 1, threshold=1.0, knee=0.5)
  assert float(np.abs(mip1.numpy()).max()) == 0.0


# ---------------------------------------------------------------------------
# 5. Lens aberration clamp, Sensor configure/release, stereo/range bounds,
#    display shot_read_noise guard, _mirror_bayer limit<=2, temporal occluded
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_channel_pos(aberrations: wp.array1d[float], out: wp.array1d[wp.mat22]):
  i = wp.tid()
  out[i] = lens_lib.channel_positions(10, 12, wp.vec2(8.0, 8.0), aberrations[i])


def test_lens_aberration_clamped_against_div_by_zero() -> None:
  vals = wp.array([-1.0, 1.0, -5.0, 5.0, float("nan")], dtype=float, device="cpu")
  out = wp.zeros(5, dtype=wp.mat22, device="cpu")
  wp.launch(_eval_channel_pos, dim=5, inputs=[vals], outputs=[out], device="cpu")
  arr = out.numpy()
  assert np.isfinite(arr).all()
  # -1.0 and -5.0 clamp identically to -0.5; +1.0 and +5.0 clamp identically to +0.5.
  np.testing.assert_allclose(arr[0], arr[2])
  np.testing.assert_allclose(arr[1], arr[3])


def test_sensor_configure_allocates_clean_for_motion_and_releases_when_off() -> None:
  dev = wp.get_device("cpu")
  sn = sensor_effects.Sensor(dev, 2, [(16, 16)])

  # Enable motion blur + depth + bayer + jpeg with auto-exposure (HDR path, no FXAA):
  # clean_hdr is allocated, while display-space `clean` is skipped to save 8 B/px.
  s_on = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth", "motion"),
    sensor=rw.settings.Sensor(motion_blur=0.5, depth="range", bayer="rggb", jpeg_quality=75),
  )
  sn.configure(s_on, per_world=False)
  assert sn.clean.shape == (1, 1)
  assert sn.clean_hdr.shape == (2, 256)
  assert sn.clean_depth.shape == (2, 256)
  assert sn._cfa.shape == (2, 256)
  assert sn._jpeg_buf.shape == (2, 256)
  assert sn.marked.shape == (1, 1)

  # Manual exposure without HDR output (display path): `clean` allocated instead of `clean_hdr`.
  s_disp = s_on.replace(exposure={"mode": "manual"})
  sn.configure(s_disp, per_world=False)
  assert sn.clean.shape == (2, 256)
  assert sn.clean_hdr.shape == (1, 1)

  # Enable FXAA: marked allocated.
  s_fxaa = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth"),
    aa=rw.settings.AntiAliasing(mode="fxaa"),
  )
  sn.configure(s_fxaa, per_world=False)
  assert sn.marked.shape == (2, 256)
  assert sn.clean.shape == (2, 256)
  assert sn.clean_depth.shape == (1, 1)
  assert sn.clean_hdr.shape == (1, 1)
  assert sn._cfa.shape == (1, 1)
  assert sn._jpeg_buf.shape == (1, 1)

  # Turn everything off: all scratch buffers released back to (1, 1).
  sn.configure(rw.RenderSettings(), per_world=False)
  assert sn.clean.shape == (1, 1)
  assert sn.clean_hdr.shape == (1, 1)
  assert sn.clean_depth.shape == (1, 1)
  assert sn.marked.shape == (1, 1)
  assert sn._cfa.shape == (1, 1)
  assert sn._jpeg_buf.shape == (1, 1)


def test_stereo_and_range_depth_bounds_no_float16_inf() -> None:
  dev = wp.get_device("cpu")
  w, h = 16, 16
  npix = w * h
  clean_depth = wp.full((1, npix), 9.9, dtype=float, device=dev)
  depth16 = wp.zeros((1, npix), dtype=wp.float16, device=dev)
  world_skip = wp.zeros(1, dtype=bool, device=dev)

  tbl = OutputTable()
  tbl.wants = WANT_DEPTH
  tbl.world_skip = world_skip
  tbl.depth16 = _ptr(depth16)
  out = OutputArrays()
  out.table = tbl
  out.rows = 1
  out.row = npix
  out.bits = OUT_DEPTH
  out.half = OUT_DEPTH

  cams = Cameras()
  cams.lens = wp.array([_make_lens(0, WANT_DEPTH)], dtype=Lens, device=dev)
  cams.camera_pos = wp.zeros((1, 1), dtype=wp.vec3, device=dev)
  cams.camera_rot = wp.full((1, 1), wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), dtype=wp.mat33, device=dev)
  cams.camera_fovy = wp.full((1, 1), 60.0, dtype=float, device=dev)
  cams.camera_intrinsics = wp.zeros((1, 1), dtype=wp.vec4, device=dev)
  cams.camera_res = wp.array([wp.vec2i(w, h)], dtype=wp.vec2i, device=dev)
  cams.nworld = 1
  cams.nrender = 1
  cams.nray = npix

  p = SensorParams()
  p.stereo = True
  p.baseline = 0.05
  p.disparity_noise = 2.0  # huge noise: drives dn near 0 so fb/dn would overflow float16!
  p.disparity_step = 0.0
  p.min_depth = 0.5
  p.max_depth = 10.0
  p.miss = 0  # "zero"

  seed = wp.array([42], dtype=wp.int32, device=dev)
  frame = wp.zeros(1, dtype=int, device=dev)

  wp.launch(sensor_effects.make_stereo(), dim=(1, h), inputs=[cams, p, clean_depth, seed, frame, 0], outputs=[out], device=dev)
  d_stereo = depth16.numpy()[0].astype(np.float32)
  assert np.isfinite(d_stereo).all(), "stereo float16 depth overflowed to Inf/NaN"
  nonzero = d_stereo[d_stereo > 0.0]
  assert len(nonzero) > 0
  assert (nonzero >= 0.5 - 1e-2).all() and (nonzero <= 10.0 + 1e-2).all()

  # Range model with huge sigma also stays finite and within [min_depth, max_depth] (or miss=0).
  p.stereo = False
  p.range_noise = wp.vec3(50000.0, 0.0, 0.0)
  wp.launch(sensor_effects.range_pass, dim=(1, npix), inputs=[cams, p, clean_depth, seed, frame, 0, 0], outputs=[out], device=dev)
  d_range = depth16.numpy()[0].astype(np.float32)
  assert np.isfinite(d_range).all(), "range float16 depth overflowed to Inf/NaN"
  nonzero_r = d_range[d_range > 0.0]
  assert (nonzero_r >= 0.5 - 1e-2).all() and (nonzero_r <= 10.0 + 1e-2).all()


@wp.kernel
def _eval_shot_read(vals: wp.array1d[float], out: wp.array1d[float]):
  i = wp.tid()
  v, _s = sensor_effects.shot_read_noise(vals[i], wp.vec2(4000.0, 3.0), -2.5, wp.uint32(123 + i))
  out[i] = v


def test_shot_read_noise_guards_non_finite() -> None:
  vals = wp.array([0.5, float("inf"), float("-inf"), float("nan")], dtype=float, device="cpu")
  out = wp.zeros(4, dtype=float, device="cpu")
  wp.launch(_eval_shot_read, dim=4, inputs=[vals], outputs=[out], device="cpu")
  arr = out.numpy()
  assert np.isfinite(arr).all()
  assert (arr >= 0.0).all() and (arr <= 1.0).all()


@wp.kernel
def _eval_mirror_bayer(coords: wp.array1d[int], limit: int, out: wp.array1d[int]):
  i = wp.tid()
  out[i] = sensor_isp._mirror_bayer(coords[i], limit)


def test_mirror_bayer_small_limits() -> None:
  for limit in (1, 2, 3, 6):
    coords_np = np.array(list(range(-2, limit + 2)), dtype=np.int32)
    coords = wp.array(coords_np, dtype=int, device="cpu")
    out = wp.zeros(len(coords_np), dtype=int, device="cpu")
    wp.launch(_eval_mirror_bayer, dim=len(coords_np), inputs=[coords, limit], outputs=[out], device="cpu")
    got = out.numpy()
    assert (got >= 0).all() and (got < limit).all()
    if limit >= 2:
      np.testing.assert_array_equal(got & 1, coords_np & 1)


@wp.kernel
def _eval_occluded(tmp: temporal_state.Temporal, lens: Lens, zexp: float, out: wp.array1d[int]):
  pix = cam_rays.Pixel()
  pix.camid = 1
  pix.width = 4
  pix.height = 4
  pix.px = 2
  pix.py = 2
  pix.lens = lens
  out[0] = int(temporal_state.occluded(tmp, pix, 0, 0, wp.vec2(0.0, 0.0), zexp))


def test_temporal_occluded_uses_lens_adr_for_heterogeneous_cameras() -> None:
  """Camera 1 (4x4) starts at `lens.adr = 64` (after an 8x8 camera 0), NOT `1 * 4 * 4 = 16`."""
  dev = wp.get_device("cpu")
  tmp = temporal_state.Temporal()
  # Total pixels = 64 (cam 0) + 16 (cam 1) = 80.
  gz_np = np.full((1, 2, 80), 10.0, dtype=np.float16)
  # Put an occluder at z=1.0 at cam 1's true address (64 + 2*4 + 2 = 74), leaving 16 + 10 at 10.0.
  gz_np[0, 0, 64 : 80] = 1.0
  tmp.gz = wp.array(gz_np, dtype=wp.float16, device=dev)

  lens = _make_lens(adr=64)
  out = wp.zeros(1, dtype=int, device=dev)
  # Point at zexp=5.0 is behind cam 1's previous depth (1.0) -> MUST be occluded (1)!
  # Old buggy code read offset 1*4*4 = 16 where depth was 10.0 and returned 0.
  wp.launch(_eval_occluded, dim=1, inputs=[tmp, lens, 5.0], outputs=[out], device=dev)
  assert int(out.numpy()[0]) == 1


@pytest.mark.parametrize("ncam", [4, 16])
def test_multicam_fxaa_uniform_batching_parity_and_launch_count(
  ncam: int, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Uniform-resolution multi-cam FXAA batches all `ncam` cameras into 1 `aa_filter` + 1
  `aa_write` launch and matches per-camera sequential FXAA bit-exactly."""
  dev = wp.get_device("cpu")
  nworld = 2
  w, h = 16, 12
  npix = w * h
  total = ncam * npix
  rng = np.random.default_rng(1234 + ncam)

  # Build synthetic color + depth buffers with sharp diagonal geometric edges per (world, cam).
  rgb_init = np.zeros((nworld, total), dtype=np.uint32)
  depth_init = np.full((nworld, total), 5.0, dtype=np.float32)
  yy, xx = np.mgrid[0:h, 0:w]
  for wi in range(nworld):
    for ci in range(ncam):
      adr = ci * npix
      fg = (xx + ((ci + wi) % 5) - yy) > 2
      r = np.where(fg, 220 - (ci * 7) % 80, 30 + (ci * 11) % 60).astype(np.uint32)
      g = np.where(fg, 80 + (wi * 50 + ci * 9) % 100, 180 - (ci * 5) % 60).astype(np.uint32)
      b = np.where(fg, 40 + (ci * 13) % 70, 210 - (wi * 40)).astype(np.uint32)
      a = np.full((h, w), 255, dtype=np.uint32)
      packed = (a << 24) | (b << 16) | (g << 8) | r
      rgb_init[wi, adr : adr + npix] = packed.ravel()
      d = np.where(fg, 1.5 + 0.05 * ci, 6.0 + 0.1 * wi).astype(np.float32)
      d += rng.uniform(-1e-4, 1e-4, size=d.shape).astype(np.float32)
      depth_init[wi, adr : adr + npix] = d.ravel()

  def _make_state() -> tuple[OutputArrays, Cameras, wp.array, sensor_effects.Sensor, tuple[object, ...]]:
    rgb_arr = wp.array(rgb_init.copy(), dtype=wp.uint32, device=dev)
    depth_arr = wp.array(depth_init.copy(), dtype=wp.float32, device=dev)
    world_skip = wp.zeros(nworld, dtype=bool, device=dev)
    tbl = OutputTable()
    tbl.wants = WANT_RGB | WANT_DEPTH
    tbl.world_skip = world_skip
    tbl.rgb = _ptr(rgb_arr)
    tbl.depth = _ptr(depth_arr)
    out = OutputArrays()
    out.table = tbl
    out.rows = nworld
    out.row = total
    out.bits = OUT_RGBA | OUT_DEPTH
    out.half = 0

    cams = Cameras()
    cams.lens = wp.array([_make_lens(ci * npix, WANT_RGB | WANT_DEPTH) for ci in range(ncam)], dtype=Lens, device=dev)
    cams.camera_pos = wp.zeros((nworld, ncam), dtype=wp.vec3, device=dev)
    cams.camera_rot = wp.zeros((nworld, ncam), dtype=wp.mat33, device=dev)
    cams.camera_fovy = wp.full((nworld, ncam), 60.0, dtype=float, device=dev)
    cams.camera_intrinsics = wp.zeros((nworld, ncam), dtype=wp.vec4, device=dev)
    cams.camera_res = wp.array([wp.vec2i(w, h) for _ in range(ncam)], dtype=wp.vec2i, device=dev)
    cams.nworld = nworld
    cams.nrender = ncam
    cams.nray = total
    cams.worlds = wp.zeros(0, dtype=int, device=dev)

    sn = sensor_effects.Sensor(dev, nworld, [(w, h)] * ncam)
    cfg = rw.RenderSettings(outputs=rw.Outputs.of("rgb", "depth"), aa=rw.settings.AntiAliasing(mode="fxaa"))
    sn.configure(cfg, per_world=False)
    return out, cams, rgb_arr, sn, (depth_arr, world_skip)

  out_batch, cams_batch, rgb_batch, sn_batch, _keep_b = _make_state()
  out_ref, cams_ref, rgb_ref, sn_ref, _keep_r = _make_state()
  seed = wp.zeros(1, dtype=wp.int32, device=dev)
  skip = wp.zeros(nworld, dtype=bool, device=dev)

  # Reference: run per-camera sequential FXAA (`cam = 0..ncam-1`).
  for ci in range(ncam):
    wp.launch(
      sensor_effects.aa_filter,
      dim=(nworld, npix),
      inputs=[out_ref, cams_ref, sn_ref.params, ci, sn_ref.srgb8, 0],
      outputs=[sn_ref.clean, sn_ref.marked],
      device=dev,
    )
    wp.launch(
      sensor_effects.aa_write,
      dim=(nworld, npix),
      inputs=[cams_ref, sn_ref.clean, ci, 0],
      outputs=[sn_ref.marked, out_ref],
      device=dev,
    )

  # Batched: `Sensor.run()` should launch 1 `aa_filter` + 1 `aa_write` (on single-band / GPU).
  launches: list[tuple[str, object]] = []
  orig_launch = wp.launch

  def _rec_launch(kernel, *args, dim=0, **kwargs):
    name = getattr(kernel, "key", str(kernel))
    launches.append((name, dim))
    return orig_launch(kernel, *args, dim=dim, **kwargs)

  monkeypatch.setattr(wp, "launch", _rec_launch)
  sn_batch.run(out_batch, cams_batch, seed=seed, motion=None, world={}, skip=skip)
  monkeypatch.setattr(wp, "launch", orig_launch)

  got = rgb_batch.numpy()
  ref = rgb_ref.numpy()
  # Confirm FXAA actually modified geometric edge pixels.
  assert int(np.count_nonzero(got != rgb_init)) > 0
  # Bit-exact parity between batched 1-launch and per-camera sequential reference!
  np.testing.assert_array_equal(got, ref)
  assert int(sn_batch.marked.numpy().sum()) == 0
  filter_launches = [d for name, d in launches if "aa_filter" in name]
  write_launches = [d for name, d in launches if "aa_write" in name]
  assert len(filter_launches) == 1 and filter_launches[0] == (nworld * ncam, npix)
  assert len(write_launches) == 1 and write_launches[0] == (nworld * ncam, npix)


def test_multicam_fxaa_mixed_res_and_taa_uniform_batching(monkeypatch: pytest.MonkeyPatch) -> None:
  """Mixed-res multi-cam FXAA falls back cleanly to per-camera launches; uniform multi-cam TAA
  batches `taa_resolve` + `taa_write_back` into 1 launch each with bit-exact parity."""
  dev = wp.get_device("cpu")
  # 1. Mixed-res FXAA fallback: (16, 12) + (8, 8).
  sizes = [(16, 12), (8, 8)]
  adrs = [0, 16 * 12]
  total = sum(w * h for w, h in sizes)
  rgb_arr = wp.full((1, total), wp.uint32(0xFF804020), dtype=wp.uint32, device=dev)
  depth_arr = wp.full((1, total), 2.0, dtype=wp.float32, device=dev)
  tbl = OutputTable()
  tbl.wants = WANT_RGB | WANT_DEPTH
  tbl.world_skip = wp.zeros(1, dtype=bool, device=dev)
  tbl.rgb = _ptr(rgb_arr)
  tbl.depth = _ptr(depth_arr)
  out = OutputArrays()
  out.table = tbl
  out.rows = 1
  out.row = total
  out.bits = OUT_RGBA | OUT_DEPTH
  cams = Cameras()
  cams.lens = wp.array([_make_lens(a, WANT_RGB | WANT_DEPTH) for a in adrs], dtype=Lens, device=dev)
  cams.camera_pos = wp.zeros((1, 2), dtype=wp.vec3, device=dev)
  cams.camera_rot = wp.zeros((1, 2), dtype=wp.mat33, device=dev)
  cams.camera_fovy = wp.full((1, 2), 60.0, dtype=float, device=dev)
  cams.camera_intrinsics = wp.zeros((1, 2), dtype=wp.vec4, device=dev)
  cams.camera_res = wp.array([wp.vec2i(w, h) for w, h in sizes], dtype=wp.vec2i, device=dev)
  cams.nworld = 1
  cams.nrender = 2
  cams.nray = total
  cams.worlds = wp.zeros(0, dtype=int, device=dev)

  sn = sensor_effects.Sensor(dev, 1, sizes)
  sn.configure(rw.RenderSettings(outputs=rw.Outputs.of("rgb", "depth"), aa=rw.settings.AntiAliasing(mode="fxaa")), per_world=False)
  launches: list[str] = []
  orig_launch = wp.launch

  def _rec(kernel, *args, **kwargs):
    launches.append(getattr(kernel, "key", str(kernel)))
    return orig_launch(kernel, *args, **kwargs)

  monkeypatch.setattr(wp, "launch", _rec)
  sn.run(out, cams, seed=wp.zeros(1, dtype=wp.int32, device=dev), motion=None, world={}, skip=wp.zeros(1, dtype=bool, device=dev))
  monkeypatch.setattr(wp, "launch", orig_launch)
  assert sum("aa_filter" in n for n in launches) == 2
  assert sum("aa_write" in n for n in launches) == 2

  # 2. Uniform 4-cam TAA batching: 1 resolve + 1 write_back launch and bit-exact vs per-cam.
  ncam = 4
  w, h = 12, 8
  npix = w * h
  tot_t = ncam * npix
  rng = np.random.default_rng(77)
  hdr_init = rng.uniform(0.1, 2.0, size=(2, tot_t, 3)).astype(np.float32)

  def _make_taa_state():
    hdr = wp.array(hdr_init.copy(), dtype=wp.vec3, device=dev)
    depth = wp.full((2, tot_t), 3.0, dtype=wp.float32, device=dev)
    status = wp.zeros((2, tot_t), dtype=wp.uint8, device=dev)
    t_tbl = OutputTable()
    t_tbl.wants = WANT_RGB | WANT_DEPTH
    t_tbl.world_skip = wp.zeros(2, dtype=bool, device=dev)
    t_tbl.hdr = _ptr(hdr)
    t_tbl.depth = _ptr(depth)
    t_tbl.flow_status = _ptr(status)
    t_out = OutputArrays()
    t_out.table = t_tbl
    t_out.rows = 2
    t_out.row = tot_t
    t_out.bits = OUT_HDR | OUT_DEPTH
    tmp = temporal_state.Temporal()
    tmp.frame = wp.zeros(2, dtype=int, device=dev)
    tmp.count = wp.zeros((2, ncam), dtype=int, device=dev)
    tmp.reset_history = wp.ones(2, dtype=wp.uint8, device=dev)
    tmp.motion = wp.zeros((2, tot_t), dtype=wp.vec2, device=dev)
    lens_arr = wp.array([_make_lens(ci * npix, WANT_RGB | WANT_DEPTH) for ci in range(ncam)], dtype=Lens, device=dev)
    exp_arr = wp.ones(2, dtype=float, device=dev)
    taa = taa_lib.Taa(dev, 2, [(w, h)] * ncam, [ci * npix for ci in range(ncam)])
    return t_out, tmp, exp_arr, lens_arr, hdr, taa, (depth, status, t_tbl.world_skip)

  out_b, tmp_b, exp_b, lens_b, hdr_b, taa_b, _keep_tb = _make_taa_state()
  out_r, tmp_r, exp_r, lens_r, hdr_r, taa_r, _keep_tr = _make_taa_state()

  # Run 2 frames (frame 0 reset, frame 1 temporal blend).
  taa_launches: list[tuple[str, object]] = []

  def _rec_t(kernel, *args, dim=0, **kwargs):
    taa_launches.append((getattr(kernel, "key", str(kernel)), dim))
    return orig_launch(kernel, *args, dim=dim, **kwargs)

  for f_idx in range(2):
    tmp_b.frame.assign([f_idx, f_idx])
    tmp_r.frame.assign([f_idx, f_idx])
    tmp_b.reset_history.assign([1 if f_idx == 0 else 0, 1 if f_idx == 0 else 0])
    tmp_r.reset_history.assign([1 if f_idx == 0 else 0, 1 if f_idx == 0 else 0])
    tmp_b.count.assign(np.full((2, ncam), f_idx, dtype=np.int32))
    tmp_r.count.assign(np.full((2, ncam), f_idx, dtype=np.int32))
    taa_launches.clear()
    monkeypatch.setattr(wp, "launch", _rec_t)
    taa_b.run(out_b, tmp_b, exp_b, lens_b)
    monkeypatch.setattr(wp, "launch", orig_launch)
    assert len(taa_launches) == 2
    assert taa_launches[0][1] == (2 * ncam, npix)
    assert taa_launches[1][1] == (2 * ncam, npix)
    for ci in range(ncam):
      wp.launch(
        taa_lib.taa_resolve,
        dim=(2, npix),
        inputs=[out_r, tmp_r, exp_r, taa_r._ones, lens_r, ci, ci * npix, w, h, taa_r._no_worlds],
        outputs=[taa_r.history, taa_r.hist_len],
        device=dev,
      )
      wp.launch(
        taa_lib.taa_write_back,
        dim=(2, npix),
        inputs=[tmp_r, taa_r.history, lens_r, ci, ci * npix, taa_r._no_worlds],
        outputs=[out_r],
        device=dev,
      )
    np.testing.assert_array_equal(hdr_b.numpy(), hdr_r.numpy())
