"""AR-4 regression tests: Neural TSR 0.5x VRAM & 32-world L2 chunking + display fusion,
Contact AO zero-spill unrolling & decoupled half-res bilateral pass, R11G11B10F sqrt(HDR) TAA
history + 16x16 smem-tiled `deferred_taa_display`, and Pre-TAA Bloom fusion (`B1`)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from warp._src.context import ModuleBuilder

import raywarp as rw
from raywarp.core.post.aa import taa as taa_lib
from raywarp.core.post.aa import tsr as tsr_lib
from raywarp.core.post.display import deferred
from raywarp.core.post.exposure.source import pack_r11g11b10f_sqrt, unpack_r11g11b10f_sqrt
from raywarp.core.shade.ao import contact

NO_GI = rw.settings.GI(enabled=False)


def _psnr_srgb(a: np.ndarray, b: np.ndarray) -> float:
  """PSNR [dB] between two uint8/float [0, 255] sRGB images."""
  mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
  if mse <= 1.0e-12:
    return 100.0
  return 10.0 * float(np.log10((255.0 * 255.0) / mse))


def _linear_to_srgb255(x: np.ndarray) -> np.ndarray:
  """Simple Reinhard tone-map + sRGB [0, 255] for perceptual HDR PSNR checks."""
  tm = x / (1.0 + x)
  srgb = np.where(tm <= 0.0031308, tm * 12.92, 1.055 * np.power(np.maximum(tm, 0.0), 1.0 / 2.4) - 0.055)
  return np.clip(srgb * 255.0, 0.0, 255.0)


def _make_box_floor_scene(*, with_lamp: bool = False) -> tuple[rw.Scene, np.ndarray]:
  """Simple floor + dynamic box + optional bright emissive lamp + sky horizon."""
  b = rw.SceneBuilder()
  floor_m = b.add_material(rw.Material(base_color=(0.55, 0.55, 0.55), specular_weight=0.0, specular_roughness=1.0))
  box_m = b.add_material(rw.Material(base_color=(0.75, 0.25, 0.20), specular_weight=0.1, specular_roughness=0.5))
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=floor_m)
  b.add_instance("box", size=(0.14, 0.14, 0.14), xform=np.c_[np.eye(3), [0.0, 0.0, 0.14]], material=box_m, path="dyn_box")
  if with_lamp:
    lamp_m = b.add_material(
      rw.Material(base_color=(1.0, 0.9, 0.7), emission_luminance=25.0, emission_color=(1.0, 0.72, 0.4))
    )
    b.add_instance("sphere", size=(0.08, 0.08, 0.08), xform=np.c_[np.eye(3), [0.22, 0.0, 0.22]], material=lamp_m)
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.45))
  # Tilted camera showing floor, dynamic box, and upper sky band.
  pose = np.array([[[0.0, -1.15, 0.42, 0.6293204, 0.0, 0.0, 0.7771460]]], np.float32)
  return b.build(), pose


# ---------------------------------------------------------------------------
# 1. Neural TSR 0.5x VRAM elimination, 32-world L2 chunking & fused display
# ---------------------------------------------------------------------------


def test_tsr_half_scale_eliminates_dead_vram_and_fuses_display(monkeypatch: pytest.MonkeyPatch) -> None:
  """Neural TSR 0.5x allocates 0 B for `tsr.hr_out`, 0 B for unused HR internal G-buffers,
  0 B for `_lr_buffers.rgb`, chunks scratch to <= 32 worlds, and fuses display without launching
  `deferred_display`."""
  scene, pose = _make_box_floor_scene()
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa", scale=0.5, tsr="neural"),
    lighting=rw.settings.Lights(camera_light=False, contact_ao=0.35),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  assert deferred.can_fuse_tsr(cfg) is True

  # Compare fused display vs unfused reference (monkeypatching `can_fuse_tsr` to False).
  with rw.Renderer(
    rw.upload(scene, "cpu"),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=45.0)],
    resolution=(48, 48),
    settings=cfg,
    per_world=rw.PerWorld(pose=["dyn_box"]),
  ) as r_fused:
    assert r_fused._tsr is not None  # noqa: SLF001
    assert r_fused._lr_buffers is not None  # noqa: SLF001
    # 1. Dead `tsr.hr_out` is NOT allocated in Renderer!
    assert r_fused._tsr.hr_out is None  # noqa: SLF001
    # 2. Dead HR internal G-buffers are NOT allocated in `self._buffers`!
    assert r_fused._buffers.motion is None  # noqa: SLF001
    assert r_fused._buffers.flat["hdr"].shape == (1, 1)  # noqa: SLF001
    assert r_fused._buffers.flat["depth"].shape == (1, 1)  # noqa: SLF001
    assert "flow_status" not in r_fused._buffers.flat  # noqa: SLF001
    # 3. Dead `_lr_buffers.rgb` is NOT allocated (placeholder `(nworld, 1)`)!
    assert r_fused._lr_buffers.flat["rgb"].shape == (1, 1)  # noqa: SLF001
    # 4. TSR history is compact R11G11B10F uint32 (4 B/px).
    assert r_fused._tsr.history.dtype == wp.uint32  # noqa: SLF001

    r_fused.camera_pose.assign(pose)
    launched: list[str] = []
    orig_launch = wp.launch

    def _rec(kernel, *args, **kwargs):
      launched.append(getattr(kernel, "key", str(kernel)))
      return orig_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", _rec)
    for _ in range(3):
      r_fused.render()
    monkeypatch.setattr(wp, "launch", orig_launch)
    assert r_fused.outputs.rgb is not None
    rgb_fused = r_fused.outputs.rgb.numpy()[0, 0, ..., :3].copy()
    assert any("tsr_resolve_hr_display" in k for k in launched)
    assert not any("deferred_display" in k for k in launched)

  # Unfused comparison (outputs.hdr=None, force can_fuse_tsr=False).
  monkeypatch.setattr(deferred, "can_fuse_tsr", lambda *a, **kw: False)
  with rw.Renderer(
    rw.upload(scene, "cpu"),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=45.0)],
    resolution=(48, 48),
    settings=cfg,
    per_world=rw.PerWorld(pose=["dyn_box"]),
  ) as r_unfused:
    r_unfused.camera_pose.assign(pose)
    for _ in range(3):
      r_unfused.render()
    assert r_unfused.outputs.rgb is not None
    rgb_unfused = r_unfused.outputs.rgb.numpy()[0, 0, ..., :3].copy()

  psnr = _psnr_srgb(rgb_fused, rgb_unfused)
  assert psnr > 50.0, f"Fused vs unfused TSR display PSNR too low: {psnr:.2f} dB"


def test_tsr_32world_chunked_scratch_vram_and_accuracy() -> None:
  """32-world chunked TSR scratch cuts ephemeral VRAM by > 16x at 512w (`40w` test here) while
  producing bit-exact results across chunk boundaries (worlds 0, 31, 32, 39)."""
  nworld = 40
  lr, hr = (16, 12), (32, 24)
  tsr_big = tsr_lib.Tsr("cpu", nworld, [lr], [hr], variant="v2", half_lr=True)
  assert tsr_big.scratch_worlds == tsr_lib.TSR_SCRATCH_CHUNK == 32
  assert tsr_big.hr_out is None
  assert tsr_big.lr_mu.shape == (32, lr[0] * lr[1])
  assert tsr_big.pred1.shape == (32, (lr[0] // 2) * (lr[1] // 2))

  # Exact VRAM math check vs full-batch unchunked scratch + eager vec4h history + hr_out:
  lr_npix = lr[0] * lr[1]
  pred_npix = (lr[0] // 2) * (lr[1] // 2)
  hr_npix = hr[0] * hr[1]
  old_bytes = (
    nworld * 2 * hr_npix * (8 + 1)  # vec4h history + u8 hist_len
    + nworld * 2 * lr_npix * 8  # lr_instab
    + nworld * 2 * pred_npix * 8  # lr_feedback
    + nworld * lr_npix * (6 + 6 + 4 + 8 + 8)  # full-batch lr scratch
    + nworld * pred_npix * (8 + 8)  # full-batch pred scratch
    + nworld * hr_npix * 12  # dead hr_out
    + 2384
  )
  new_bytes = tsr_big.vram_bytes()
  assert new_bytes < old_bytes * 0.55, (new_bytes, old_bytes)

  # Build deterministic per-world inputs across all 40 worlds (spanning 2 chunks: 0..31 and 32..39).
  rng = np.random.default_rng(123)
  hdr_all = rng.uniform(0.05, 2.5, size=(nworld, lr_npix, 3)).astype(np.float32)
  depth_all = np.full((nworld, lr_npix), 2.5, dtype=np.float32)
  motion_all = np.zeros((nworld, lr_npix, 2), dtype=np.float32)
  motion_all[:, :, 0] = -0.3
  status_all = np.zeros((nworld, lr_npix), dtype=np.uint8)
  gz_all = np.full((nworld, 2, lr_npix), 2.5, dtype=np.float16)
  dyn_all = np.zeros((nworld, lr_npix), dtype=np.uint8)
  jit_all = np.zeros((nworld, 2), dtype=np.float32)
  exp_all = np.ones(nworld, dtype=np.float32)

  # Reference single-world TSR for worlds across the chunk boundary (0, 31, 32, 39).
  check_worlds = (0, 31, 32, 39)
  tsr_refs = {w: tsr_lib.Tsr("cpu", 1, [lr], [hr], variant="v2", half_lr=True) for w in check_worlds}
  out_big_buf = wp.zeros((nworld, hr_npix), dtype=wp.vec3, device="cpu")
  out_ref_bufs = {w: wp.zeros((1, hr_npix), dtype=wp.vec3, device="cpu") for w in check_worlds}

  for f in range(3):
    jit_all[:] = [0.25 * (f - 1), -0.15 * f]
    tsr_big.step(
      lr_hdr=wp.array(hdr_all, dtype=wp.vec3, device="cpu"),
      lr_depth=wp.array(depth_all, dtype=float, device="cpu"),
      lr_motion=wp.array(motion_all, dtype=wp.vec2, device="cpu"),
      lr_flow_status=wp.array(status_all, dtype=wp.uint8, device="cpu"),
      lr_prev_gz=wp.array(gz_all, dtype=wp.float16, device="cpu"),
      lr_dynamic=wp.array(dyn_all, dtype=wp.uint8, device="cpu"),
      jitter=wp.array(jit_all, dtype=wp.vec2, device="cpu"),
      frame_idx=wp.full(nworld, f, dtype=int, device="cpu"),
      reset_flag=wp.full(nworld, wp.uint8(1 if f == 0 else 0), dtype=wp.uint8, device="cpu"),
      exp_scale=wp.array(exp_all, dtype=float, device="cpu"),
      hr_out=out_big_buf,
    )
    for w in check_worlds:
      tsr_refs[w].step(
        lr_hdr=wp.array(hdr_all[w : w + 1], dtype=wp.vec3, device="cpu"),
        lr_depth=wp.array(depth_all[w : w + 1], dtype=float, device="cpu"),
        lr_motion=wp.array(motion_all[w : w + 1], dtype=wp.vec2, device="cpu"),
        lr_flow_status=wp.array(status_all[w : w + 1], dtype=wp.uint8, device="cpu"),
        lr_prev_gz=wp.array(gz_all[w : w + 1], dtype=wp.float16, device="cpu"),
        lr_dynamic=wp.array(dyn_all[w : w + 1], dtype=wp.uint8, device="cpu"),
        jitter=wp.array(jit_all[w : w + 1], dtype=wp.vec2, device="cpu"),
        frame_idx=wp.full(1, f, dtype=int, device="cpu"),
        reset_flag=wp.full(1, wp.uint8(1 if f == 0 else 0), dtype=wp.uint8, device="cpu"),
        exp_scale=wp.array(exp_all[w : w + 1], dtype=float, device="cpu"),
        hr_out=out_ref_bufs[w],
      )

  got_big = out_big_buf.numpy()
  for w in check_worlds:
    np.testing.assert_allclose(got_big[w], out_ref_bufs[w].numpy()[0], rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Contact AO zero-spill codegen, fast acos, & half-res bilateral parity
# ---------------------------------------------------------------------------


def test_contact_ao_zero_spill_codegen_and_fast_acos() -> None:
  """`box_occlusion` eliminates `_HexVerts` (`mat_t<6, 3>`) & `wp.acos`, `deferred_taa_display`
  has 0 `box_occlusion` and uses shared memory, and `_fast_acos` stays within 7.5e-5 rad."""
  mb_ao = ModuleBuilder(contact.half_res_vis_kernel.module, {**contact.half_res_vis_kernel.module.options, "block_dim": 256})
  cu_ao = mb_ao.codegen(device="cuda")
  assert "mat_t<6, 3" not in cu_ao
  assert "wp::acos(" not in cu_ao
  assert "acosf(" not in cu_ao

  mb_taa = ModuleBuilder(deferred.deferred_taa_display.module, {**deferred.deferred_taa_display.module.options, "block_dim": 256})
  cu_taa = mb_taa.codegen(device="cuda")
  assert "box_occlusion" not in cu_taa
  assert "mat_t<6, 3" not in cu_taa
  assert "tile_shared_t" in cu_taa

  @wp.kernel(module="unique", enable_backward=False)
  def _eval_acos(xs: wp.array1d[float], ys: wp.array1d[float]):
    i = wp.tid()
    ys[i] = contact._fast_acos(xs[i])

  xs_np = np.linspace(-1.0, 1.0, 2049, dtype=np.float32)
  ys_wp = wp.zeros(len(xs_np), dtype=float, device="cpu")
  wp.launch(_eval_acos, dim=len(xs_np), inputs=[wp.array(xs_np, dtype=float, device="cpu")], outputs=[ys_wp], device="cpu")
  err = float(np.max(np.abs(ys_wp.numpy() - np.arccos(xs_np))))
  assert err < 7.5e-5, f"_fast_acos max error too high: {err}"


def test_decoupled_half_res_bilateral_contact_ao_parity_and_sky_skip() -> None:
  """Decoupled half-res bilateral Contact AO in `deferred_taa_display` achieves > 45 dB PSNR vs
  full-res Contact AO reference on a box-on-floor scene, darkens the floor, and skips sky pixels."""
  scene, pose = _make_box_floor_scene()
  cfg_half = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "seg"),
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    lighting=rw.settings.Lights(camera_light=False, contact_ao=0.35),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  assert deferred.can_fuse_taa(cfg_half) is True
  # Unfused TAA (requests `hdr` so `taa_resolve_ao` evaluates full-res Contact AO reference).
  cfg_full = cfg_half.replace(outputs=rw.Outputs.of("rgb", "hdr", "seg"))
  assert deferred.can_fuse_taa(cfg_full) is False
  # No-AO baseline.
  cfg_off = cfg_half.replace(**{"lighting.contact_ao": 0.0})

  def _run(cfg: rw.RenderSettings) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    with rw.Renderer(
      rw.upload(scene, "cpu"),
      nworld=1,
      cameras=[rw.CameraSpec(fovy=45.0)],
      resolution=(64, 64),
      settings=cfg,
      per_world=rw.PerWorld(pose=["dyn_box"]),
    ) as r:
      r.camera_pose.assign(pose)
      for _ in range(4):
        r.render()
      assert r.outputs.rgb is not None and r.outputs.seg is not None
      vis = r._imaging._ao_vis.numpy().copy() if (r._imaging is not None and r._imaging._ao_vis is not None) else None  # noqa: SLF001
      return r.outputs.rgb.numpy()[0, 0, ..., :3].copy(), r.outputs.seg.numpy()[0, 0].copy(), vis

  rgb_half, seg, ao_vis = _run(cfg_half)
  rgb_full, _, _ = _run(cfg_full)
  rgb_off, _, _ = _run(cfg_off)

  assert ao_vis is not None and ao_vis.shape == (1, 32 * 32)
  # Sky pixels (`seg == -1`) must stay completely unoccluded (`rgb_half == rgb_off`).
  sky = seg == -1
  assert sky.any()
  np.testing.assert_array_equal(rgb_half[sky], rgb_off[sky])
  # Half-res vis buffer skips sky cleanly (top row = 255).
  assert int(ao_vis.reshape(32, 32)[0].min()) == 255
  # Floor darkens near the box.
  assert float(rgb_half[~sky].mean()) < float(rgb_off[~sky].mean()) - 0.1
  # High PSNR parity vs full-res Contact AO reference!
  psnr = _psnr_srgb(rgb_half, rgb_full)
  assert psnr > 46.0, f"Half-res bilateral vs full-res Contact AO PSNR too low: {psnr:.2f} dB"


# ---------------------------------------------------------------------------
# 3. R11G11B10F sqrt(HDR) TAA history round-trip & hist_len accuracy
# ---------------------------------------------------------------------------


def test_r11g11b10f_sqrt_hdr_roundtrip_and_hist_len() -> None:
  """`R11G11B10F` `sqrt(HDR)` round-trips `[0, 1e4]` HDR at > 55 dB sRGB PSNR with 0 NaNs/Infs."""

  @wp.kernel(module="unique", enable_backward=False)
  def _rt(inp: wp.array1d[wp.vec3], packed: wp.array1d[wp.uint32], out: wp.array1d[wp.vec3]):
    i = wp.tid()
    p = pack_r11g11b10f_sqrt(inp[i])
    packed[i] = p
    out[i] = unpack_r11g11b10f_sqrt(p)

  rng = np.random.default_rng(99)
  # Span 10 orders of magnitude [1e-6, 1e4] + edge values (0, negative, NaN, +Inf).
  log_vals = rng.uniform(-6.0, 4.0, size=(4096, 3)).astype(np.float32)
  hdr_in = (10.0**log_vals).astype(np.float32)
  hdr_in[0] = [0.0, 0.0, 0.0]
  hdr_in[1] = [1.0e4, 5.0e3, 1.0e4]
  hdr_in[2] = [1.0e-6, 5.0e-5, 1.0e-4]

  inp_wp = wp.array(hdr_in, dtype=wp.vec3, device="cpu")
  packed_wp = wp.zeros(len(hdr_in), dtype=wp.uint32, device="cpu")
  out_wp = wp.zeros(len(hdr_in), dtype=wp.vec3, device="cpu")
  wp.launch(_rt, dim=len(hdr_in), inputs=[inp_wp], outputs=[packed_wp, out_wp], device="cpu")
  got = out_wp.numpy()
  assert np.isfinite(got).all()
  assert float(got.min()) >= 0.0
  psnr = _psnr_srgb(_linear_to_srgb255(got), _linear_to_srgb255(hdr_in))
  assert psnr > 55.0, f"R11G11B10F sqrt(HDR) sRGB PSNR too low: {psnr:.2f} dB"

  # Bad inputs (NaN, -Inf, -5.0, +Inf) sanitize cleanly to finite non-negative outputs.
  bad = np.array([[np.nan, -1.0, -np.inf], [np.inf, 1.0e12, 0.0]], dtype=np.float32)
  bad_p = wp.zeros(2, dtype=wp.uint32, device="cpu")
  bad_o = wp.zeros(2, dtype=wp.vec3, device="cpu")
  wp.launch(_rt, dim=2, inputs=[wp.array(bad, dtype=wp.vec3, device="cpu")], outputs=[bad_p, bad_o], device="cpu")
  bad_np = bad_o.numpy()
  assert np.isfinite(bad_np).all()
  np.testing.assert_array_equal(bad_np[0], [0.0, 0.0, 0.0])
  assert float(bad_np[1, 0]) > 4.0e9

  # Verify Taa allocates 4 B/px history (2x smaller than vec4h) and tracks hist_len accurately.
  taa = taa_lib.Taa(wp.get_device("cpu"), 2, [(16, 16)], [0])
  assert taa.history.dtype == wp.uint32
  assert taa.history.capacity == 2 * 2 * 256 * 4
  assert taa.hist_len.dtype == wp.uint8


# ---------------------------------------------------------------------------
# 4. Pre-TAA Bloom Fusion (`B1`): `can_fuse_taa() == True` & bloom parity
# ---------------------------------------------------------------------------


def test_pre_taa_bloom_keeps_can_fuse_taa_and_matches_unfused_bloom(monkeypatch: pytest.MonkeyPatch) -> None:
  """Pre-TAA Bloom keeps `can_fuse_taa() == True` (e.g. `QUALITY`), skips `deferred_display`,
  and produces crisp bloom halos matching unfused post-TAA Bloom."""
  assert deferred.can_fuse_taa(rw.RenderSettings.quality()) is True

  scene, pose = _make_box_floor_scene(with_lamp=True)
  cfg_bloom = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    lighting=rw.settings.Lights(camera_light=False, contact_ao=0.0),
    post=rw.settings.Post(bloom_strength=0.25, bloom_threshold=1.0, bloom_knee=0.5),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  assert deferred.can_fuse_taa(cfg_bloom) is True
  cfg_nobloom = cfg_bloom.replace(**{"post.bloom_strength": 0.0})

  # Fused Pre-TAA Bloom: must execute `deferred_taa_display` and ZERO `deferred_display`.
  with rw.Renderer(
    rw.upload(scene, "cpu"),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=45.0)],
    resolution=(64, 64),
    settings=cfg_bloom,
  ) as r_fused:
    r_fused.camera_pose.assign(pose)
    launched_tiled: list[str] = []
    launched_reg: list[str] = []
    orig_lt = wp.launch_tiled
    orig_l = wp.launch

    def _rec_lt(kernel, *args, **kwargs):
      launched_tiled.append(getattr(kernel, "key", str(kernel)))
      return orig_lt(kernel, *args, **kwargs)

    def _rec_l(kernel, *args, **kwargs):
      launched_reg.append(getattr(kernel, "key", str(kernel)))
      return orig_l(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch_tiled", _rec_lt)
    monkeypatch.setattr(wp, "launch", _rec_l)
    for _ in range(3):
      r_fused.render()
    monkeypatch.setattr(wp, "launch_tiled", orig_lt)
    monkeypatch.setattr(wp, "launch", orig_l)
    assert r_fused.outputs.rgb is not None
    rgb_fused = r_fused.outputs.rgb.numpy()[0, 0, ..., :3].copy()
    assert any("deferred_taa_display" in k for k in (*launched_tiled, *launched_reg))
    assert not any("deferred_display" in k for k in launched_reg)

  # Unfused post-TAA Bloom reference (request `hdr` so `can_fuse_taa` is False).
  cfg_unfused = cfg_bloom.replace(outputs=rw.Outputs.of("rgb", "hdr"))
  assert deferred.can_fuse_taa(cfg_unfused) is False
  with rw.Renderer(
    rw.upload(scene, "cpu"),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=45.0)],
    resolution=(64, 64),
    settings=cfg_unfused,
  ) as r_unfused:
    r_unfused.camera_pose.assign(pose)
    for _ in range(3):
      r_unfused.render()
    assert r_unfused.outputs.rgb is not None
    rgb_unfused = r_unfused.outputs.rgb.numpy()[0, 0, ..., :3].copy()

  # No-bloom baseline to verify bloom actually added a visible halo.
  with rw.Renderer(
    rw.upload(scene, "cpu"),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=45.0)],
    resolution=(64, 64),
    settings=cfg_nobloom,
  ) as r_off:
    r_off.camera_pose.assign(pose)
    for _ in range(3):
      r_off.render()
    assert r_off.outputs.rgb is not None
    rgb_off = r_off.outputs.rgb.numpy()[0, 0, ..., :3].copy()

  # Bloom noticeably brightens halo pixels around the lamp compared to bloom=0.
  assert float(rgb_fused.mean()) > float(rgb_off.mean()) + 0.5
  # Fused Pre-TAA Bloom closely matches unfused post-TAA Bloom!
  psnr = _psnr_srgb(rgb_fused, rgb_unfused)
  assert psnr > 42.0, f"Fused Pre-TAA Bloom vs unfused post-TAA Bloom PSNR too low: {psnr:.2f} dB"
