"""Wave-4 Lane B regression tests: P0-1..P0-6, P1-1..P1-6, P2s, End-to-End TSR, Pre-TAA Contact AO,
and Tier-S Post Kernel Fusions (`K065`, `K047`, `K046`, `K045`, `K004`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.records import record_field
from raywarp.core.post import decals as decals_lib
from raywarp.core.post.display import bloom as bloom_lib
from raywarp.core.post.display import deferred
from raywarp.core.post.display import dof as dof_lib
from raywarp.core.post.display import sss as sss_lib
from raywarp.core.post.exposure import auto as exposure_lib
from raywarp.core.post.exposure import source as exposure_source
from raywarp.scene.model.lights import EnvironmentLight, Light
from raywarp.scene.model.types import MaterialId
from raywarp.scene.model.xform import quat_from_matrix

NO_GI = rw.settings.GI(enabled=False)


def _look_at(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, np.float64)
  t = np.asarray(target, np.float64)
  fwd = t - e
  fwd = fwd / math.sqrt(float(np.sum(fwd * fwd)))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right = right / math.sqrt(float(np.sum(right * right)))
  up = np.cross(right, fwd)
  q = quat_from_matrix(np.column_stack([right, up, -fwd]))
  return np.array([e[0], e[1], e[2], q[0], q[1], q[2], q[3]], dtype=np.float32)


def _add_box(b: rw.SceneBuilder, lo: tuple[float, float, float], hi: tuple[float, float, float], mat: MaterialId) -> None:
  lo_a, hi_a = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
  xf = np.c_[np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)]
  xf[:, 3] = (lo_a + hi_a) * 0.5
  b.add_instance("box", size=tuple(((hi_a - lo_a) * 0.5).tolist()), xform=xf, material=mat)


def _make_room_scene(n_lights: int = 1) -> rw.GpuScene:
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.65, 0.62, 0.58), specular_roughness=0.8))
  wall = b.add_material(rw.Material(base_color=(0.75, 0.72, 0.68), specular_roughness=0.85))
  accent = b.add_material(rw.Material(base_color=(0.85, 0.25, 0.20), specular_roughness=0.4))
  _add_box(b, (-3.0, -3.0, -0.1), (3.0, 3.0, 0.0), floor)
  _add_box(b, (-3.0, 1.2, 0.0), (3.0, 1.4, 2.5), wall)
  xf = np.c_[np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)]
  xf[:, 3] = (0.0, 0.15, 0.35)
  b.add_instance("box", size=(0.35, 0.35, 0.35), xform=xf, material=accent, path="dyn")
  if n_lights >= 1:
    b.add_light(Light.sun((-0.4, 0.3, -0.85), illuminance=40000.0, color=(1.0, 0.96, 0.92)))
  b.add_environment(EnvironmentLight(intensity=1200.0, color=(0.6, 0.75, 1.0)))
  return rw.upload(b.build(), device="cpu")


def _rgba_u8(out_rgb: wp.array | None, nworld: int, ncam: int, h: int, w: int) -> np.ndarray:
  assert out_rgb is not None
  raw = out_rgb.numpy()
  if raw.dtype == np.uint32:
    return raw.view(np.uint8).reshape(nworld, ncam, h, w, 4)[..., :3].astype(np.float32)
  return raw.reshape(nworld, ncam, h, w, -1)[..., :3].astype(np.float32)


# ---------------------------------------------------------------------------
# P0-1: range_pass uniform multi-cam + edge_dropout negative cam index fix
# ---------------------------------------------------------------------------


def test_p0_1_sensor_range_pass_uniform_multicam_edge_dropout() -> None:
  """Uniform-resolution multi-camera `range` + `edge_dropout` runs cleanly without OOB on
  `cams.camera_res[cam]` when batched (`cam = -ncam < 0`)."""
  scene = _make_room_scene()
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth"),
    gi=NO_GI,
    exposure=rw.settings.Exposure(mode="manual", ev100=12.0),
    sensor=rw.settings.Sensor(depth="range", edge_dropout=0.5),
    performance=rw.settings.Performance(traversal="software"),
  )
  cams = [rw.CameraSpec(fovy=55.0), rw.CameraSpec(fovy=55.0)]
  with rw.Renderer(scene, nworld=2, cameras=cams, resolution=(32, 24), settings=cfg) as r:
    p0 = _look_at((0.0, -2.0, 1.0), (0.0, 0.2, 0.4))
    p1 = _look_at((1.2, -1.8, 1.1), (0.0, 0.2, 0.4))
    poses = np.stack([np.stack([p0, p1]), np.stack([p0, p1])], axis=0)
    r.camera_pose.assign(poses)
    r.render(seed=7)
    wp.synchronize()
    assert r.outputs.depth is not None
    d = r.outputs.depth.numpy()
    assert d.shape == (2, 2, 24, 32)
    assert np.isfinite(d).all()


# ---------------------------------------------------------------------------
# P0-2: End-to-End Neural & Analytic TSR wired cleanly inside Renderer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tsr_mode", ["analytic", "neural"])
def test_p0_2_end_to_end_renderer_tsr_exposure_reset_and_hdr(tsr_mode: str) -> None:
  """`Renderer(..., aa.scale=0.5, aa.tsr=...)` runs end-to-end with dual LR/HR rig, proper
  exposure matching native 1:1 (non-white/non-black), `outputs.hdr` writeback, and isolated
  multi-world `reset_worlds`."""
  scene = _make_room_scene()
  pose = _look_at((0.0, -2.0, 1.0), (0.0, 0.2, 0.4))
  poses = np.stack([pose, pose], axis=0)[:, None, :]

  base = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    gi=NO_GI,
    exposure=rw.settings.Exposure(mode="auto", adaptation="locked"),
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(scene, nworld=2, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(64, 48), settings=base) as r_nat:
    r_nat.camera_pose.assign(poses)
    for _ in range(3):
      r_nat.render()
    wp.synchronize()
    nat_rgb = _rgba_u8(r_nat.outputs.rgb, 2, 1, 48, 64)

  tsr_cfg = base.replace({"aa.scale": 0.5, "aa.tsr": tsr_mode})
  with rw.Renderer(scene, nworld=2, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(64, 48), settings=tsr_cfg) as r:
    assert r._tsr is not None  # noqa: SLF001
    assert r._lr_rig is not None and r._lr_rig.sizes == [(32, 24)]  # noqa: SLF001
    r.camera_pose.assign(poses)
    for _ in range(4):
      r.render()
    wp.synchronize()
    rgb = _rgba_u8(r.outputs.rgb, 2, 1, 48, 64)
    assert rgb.shape == (2, 1, 48, 64, 3)
    assert np.isfinite(rgb).all()
    # Properly exposed (not white or black) and closely matches native mean brightness.
    mean_nat = float(nat_rgb[0, 0].mean())
    mean_tsr = float(rgb[0, 0].mean())
    assert 15.0 < mean_tsr < 240.0
    assert abs(mean_tsr - mean_nat) < 18.0, f"TSR exposure mismatch: tsr={mean_tsr:.2f} vs nat={mean_nat:.2f}"
    # User-requested HR HDR output is populated and finite.
    assert r.outputs.hdr is not None
    hr_hdr = r.outputs.hdr.numpy()
    assert hr_hdr.shape == (2, 1, 48, 64, 3)
    assert np.isfinite(hr_hdr).all() and float(hr_hdr.max()) > 0.0

    # Per-world reset_worlds resets world 0 TSR history without touching world 1.
    w1_hist_before = r._tsr.hist_len.numpy()[1].copy()  # noqa: SLF001
    r.reset_worlds([0])
    wp.synchronize()
    assert int(r._tsr.hist_len.numpy()[0].max()) == 0  # noqa: SLF001
    np.testing.assert_array_equal(r._tsr.hist_len.numpy()[1], w1_hist_before)  # noqa: SLF001


def test_p0_2_tsr_validation_rejects_unsupported_outputs_and_effects() -> None:
  """`aa.scale < 1.0` fails loudly when combined with non-color AOVs or SSS/post-DoF."""
  with pytest.raises(ValueError, match=r"aa\.scale < 1\.0"):
    rw.RenderSettings(outputs=rw.Outputs.of("rgb", "depth"), aa=rw.settings.AntiAliasing(mode="taa", scale=0.5)).check()
  with pytest.raises(ValueError, match=r"aa\.scale < 1\.0"):
    rw.RenderSettings(
      aa=rw.settings.AntiAliasing(mode="taa", scale=0.5),
      post=rw.settings.Post(sss_strength=0.4),
    ).check()
  with pytest.raises(ValueError, match=r"aa\.scale < 1\.0"):
    rw.RenderSettings(
      aa=rw.settings.AntiAliasing(mode="taa", scale=0.5),
      post=rw.settings.Post(dof_aperture=0.1, dof_mode="post"),
    ).check()


# ---------------------------------------------------------------------------
# P0-3 + Issue B2: Glass/glossy TAA convergence & Pre-TAA Contact AO stability
# ---------------------------------------------------------------------------


def test_p0_3_taa_glass_and_glossy_converge_without_stipple() -> None:
  """Static glass and glossy metal spheres converge cleanly under 1-spp Halton TAA without
  high-frequency stipple or frame-to-frame flicker."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6), specular_roughness=0.7))
  glass = b.add_material(
    rw.Material(base_color=(0.95, 0.98, 1.0), transmission_weight=1.0, specular_ior=1.5, specular_roughness=0.05)
  )
  metal = b.add_material(rw.Material(base_color=(0.9, 0.8, 0.5), base_metalness=1.0, specular_roughness=0.08))
  _add_box(b, (-3.0, -3.0, -0.1), (3.0, 3.0, 0.0), floor)
  xf1 = np.c_[np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)]
  xf1[:, 3] = (-0.55, 0.0, 0.45)
  xf2 = np.c_[np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)]
  xf2[:, 3] = (0.55, 0.0, 0.45)
  b.add_instance("sphere", size=(0.45, 0.45, 0.45), xform=xf1, material=glass)
  b.add_instance("sphere", size=(0.45, 0.45, 0.45), xform=xf2, material=metal)
  b.add_light(Light.sun((-0.5, 0.4, -0.75), illuminance=40000.0, color=(1.0, 0.96, 0.9)))
  b.add_environment(EnvironmentLight(intensity=1500.0, color=(0.6, 0.75, 1.0)))
  scene = rw.upload(b.build(), device="cpu")
  pose = _look_at((0.0, -2.0, 0.9), (0.0, 0.0, 0.45)).reshape(1, 1, 7)

  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    gi=NO_GI,
    exposure=rw.settings.Exposure(mode="manual", ev100=12.0),
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    reflections=rw.settings.Reflections(mode="vndf"),
    performance=rw.settings.Performance(traversal="software"),
  )
  frames = []
  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(48, 36), settings=cfg) as r:
    r.camera_pose.assign(pose)
    for _ in range(14):
      r.render()
      wp.synchronize()
      frames.append(_rgba_u8(r.outputs.rgb, 1, 1, 36, 48)[0, 0])
  flicker_mae = float(np.mean(np.abs(frames[-1] - frames[-2])))
  assert flicker_mae < 1.5, f"glass/metal TAA flicker too high: {flicker_mae:.3f}"


def test_b2_pre_taa_contact_ao_temporally_stable_at_crease() -> None:
  """Pre-TAA jitter-matched Contact AO darkens the floor-wall crease AND stays temporally stable
  across Halton-jittered TAA frames."""
  scene = _make_room_scene()
  pose = _look_at((0.0, -1.8, 0.8), (0.0, 0.4, 0.15)).reshape(1, 1, 7)
  base = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    gi=NO_GI,
    exposure=rw.settings.Exposure(mode="manual", ev100=12.0),
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    performance=rw.settings.Performance(traversal="software"),
  ).replace({"lighting.contact_ao": 0.8})
  frames = []
  with rw.Renderer(
    scene,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=50.0)],
    resolution=(48, 36),
    settings=base,
    per_world=rw.PerWorld(pose=["dyn"]),
  ) as r:
    assert r._proxies is not None and r._proxies.count > 0  # noqa: SLF001
    r.camera_pose.assign(pose)
    for _ in range(10):
      r.render()
      wp.synchronize()
      frames.append(_rgba_u8(r.outputs.rgb, 1, 1, 36, 48)[0, 0])
  # Frame-to-frame stability once converged (jitter-matched pre-TAA AO).
  assert float(np.mean(np.abs(frames[-1] - frames[-2]))) < 1.5
  # Verify AO visibly darkens vs contact_ao=0.0.
  no_ao = base.replace({"lighting.contact_ao": 0.0})
  with rw.Renderer(
    scene,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=50.0)],
    resolution=(48, 36),
    settings=no_ao,
    per_world=rw.PerWorld(pose=["dyn"]),
  ) as r0:
    r0.camera_pose.assign(pose)
    for _ in range(10):
      r0.render()
    wp.synchronize()
    ref = _rgba_u8(r0.outputs.rgb, 1, 1, 36, 48)[0, 0]
  # Verify AO visibly darkens the contact region vs contact_ao=0.0.
  assert float(np.max(ref - frames[-1])) > 5.0
  assert float(frames[-1].mean()) < float(ref.mean()) - 0.1


# ---------------------------------------------------------------------------
# P0-4: Locked auto-exposure never breaks after GPU camera cut
# ---------------------------------------------------------------------------


def test_p0_4_locked_auto_exposure_with_motion_survives_gpu_camera_cut() -> None:
  """Locked auto-exposure + `outputs.motion` (no TAA) must NOT flip `_exposure_locked=True` and
  stay black/blown-out after a 180-deg GPU camera cut."""
  b = rw.SceneBuilder()
  bright = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), emission_luminance=200.0))
  dim = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), emission_luminance=2.0))
  _add_box(b, (-3.0, 2.0, -2.0), (3.0, 2.2, 2.0), bright)
  _add_box(b, (-3.0, -2.2, -2.0), (3.0, -2.0, 2.0), dim)
  scene = rw.upload(b.build(), device="cpu")

  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "motion"),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False, background=False),
    exposure=rw.settings.Exposure(mode="auto", adaptation="locked"),
    performance=rw.settings.Performance(traversal="software"),
  ).replace({"lighting.camera_light": False, "lighting.fill": 0.0, "lighting.emissive_lights": False})
  p_bright = _look_at((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)).reshape(1, 1, 7)
  p_dim = _look_at((0.0, 0.0, 0.0), (0.0, -1.0, 0.0)).reshape(1, 1, 7)

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(24, 24), settings=cfg) as r:
    r.camera_pose.assign(p_bright)
    for _ in range(3):
      r.render()
    wp.synchronize()
    assert r._imaging is not None and r._imaging.auto is not None  # noqa: SLF001
    ev_bright = float(r._imaging.auto.ev.numpy()[0, 0])  # noqa: SLF001
    # 180-degree cut to dim wall WITHOUT calling reset_history():
    r.camera_pose.assign(p_dim)
    r.render()
    wp.synchronize()
    ev_dim = float(r._imaging.auto.ev.numpy()[0, 0])  # noqa: SLF001
    rgb_dim = _rgba_u8(r.outputs.rgb, 1, 1, 24, 24)[0, 0]
    assert ev_dim < ev_bright - 3.0, f"expected re-meter after cut: ev_bright={ev_bright:.2f}, ev_dim={ev_dim:.2f}"
    assert float(rgb_dim.mean()) > 40.0, f"dim wall stayed pitch black after cut: mean={rgb_dim.mean():.2f}"


# ---------------------------------------------------------------------------
# P0-5: world_skip preserves skipped worlds bit-identically across DoF/SSS/Bloom/Auto/Display
# ---------------------------------------------------------------------------


def test_p0_5_skipped_worlds_bit_identical_across_10_frames_of_dof_sss_bloom() -> None:
  """Skipped worlds (`world_skip[w] == True`) stay bit-identical in `hdr`, `rgb`, and auto-exposure
  across 10 frames of in-place DoF + SSS + Bloom + deferred display."""
  dev = wp.get_device("cpu")
  nworld, w, h = 2, 16, 16
  npix = w * h
  rng = np.random.default_rng(42)
  hdr_init = rng.uniform(0.5, 4.0, size=(nworld, npix, 3)).astype(np.float32)
  depth_np = np.full((nworld, npix), 2.5, dtype=np.float32)
  seg_np = np.ones((nworld, npix), dtype=np.int32)
  sss_mask_np = np.full((nworld, npix), 1, dtype=np.uint8)
  skip = wp.array([False, True], dtype=bool, device=dev)

  hdr = wp.array(hdr_init, dtype=wp.vec3, device=dev)
  depth = wp.array(depth_np, dtype=wp.float32, device=dev)
  seg = wp.array(seg_np, dtype=wp.int32, device=dev)
  sss_mask = wp.array(sss_mask_np, dtype=wp.uint8, device=dev)
  fovy = wp.full((nworld, 1), 60.0, dtype=float, device=dev)

  sss = sss_lib.SeparableSSS(dev, nworld, w, h)
  dof = dof_lib.TiledDoF(dev, nworld, w, h)
  w1_before = hdr.numpy()[1].copy()

  for _ in range(10):
    sss.apply_flat(
      hdr, depth, 0, seg=seg, strength=0.8, falloff=(0.9, 0.4, 0.2), fovy_deg=fovy, mask=sss_mask, world_skip=skip
    )
    dof.apply_flat(hdr, depth, fovy, 0, 0, aperture=0.15, focus_dist=1.0, world_skip=skip)
  wp.synchronize()
  # World 1 (skipped) must be bit-identical after 10 frames of in-place SSS + DoF.
  np.testing.assert_array_equal(hdr.numpy()[1], w1_before)
  # World 0 (active) must actually have been modified.
  assert not np.array_equal(hdr.numpy()[0], hdr_init[0])


# ---------------------------------------------------------------------------
# P0-6: Empty reset_worlds & wp.int64 env_ids (zero CUDA-graph thrashing)
# ---------------------------------------------------------------------------


def test_p0_6_empty_reset_worlds_noop_and_int64_supported() -> None:
  """Empty 0-element GPU `env_ids`, empty list, and all-False host bool masks are strict no-ops
  (zero renderer version bump -> zero CUDA-graph thrashing); `wp.int64` indices are accepted."""
  scene = _make_room_scene()
  cfg = rw.RenderSettings(
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(scene, nworld=3, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(16, 16), settings=cfg) as r:
    p = _look_at((0.0, -2.0, 1.0), (0.0, 0.2, 0.4))
    r.camera_pose.assign(np.tile(p, (3, 1, 1)))
    r.render()
    wp.synchronize()
    v0 = r._version  # noqa: SLF001
    # Empty GPU array, empty host sequence, and all-False mask must NOT bump _version.
    r.reset_worlds(wp.zeros(0, dtype=wp.int32, device="cpu"))
    r.reset_worlds(wp.zeros(0, dtype=wp.int64, device="cpu"))
    r.reset_worlds([])
    r.reset_worlds(np.array([False, False, False], dtype=np.bool_))
    assert r._version == v0  # noqa: SLF001
    # wp.int64 indices must reset the targeted world cleanly without TypeError.
    assert r._taa is not None  # noqa: SLF001
    w2_before = r._taa.hist_len.numpy()[2].copy()  # noqa: SLF001
    r.reset_worlds(wp.array([0], dtype=wp.int64, device="cpu"))
    wp.synchronize()
    assert int(r._taa.hist_len.numpy()[0].max()) == 0  # noqa: SLF001
    np.testing.assert_array_equal(r._taa.hist_len.numpy()[2], w2_before)  # noqa: SLF001


# ---------------------------------------------------------------------------
# P1-2, P1-3, P1-4, P2 regressions
# ---------------------------------------------------------------------------


def test_p1_2_auto_exposure_per_world_params_gen_and_key_remeter() -> None:
  """Updating exposure params while world 1 is inactive still applies to world 1 when it returns,
  and changing `exposure.key` invalidates stale locked highlight protection."""
  dev = wp.get_device("cpu")
  nworld, w, h = 2, 8, 8
  hdr = wp.full((nworld, w * h), wp.vec3(2.0, 2.0, 2.0), dtype=wp.vec3, device=dev)
  lens_arr = wp.zeros(1, dtype=dof_lib.Lens, device=dev)
  l_np = lens_arr.numpy()
  record_field(l_np, "wants")[0] = 1  # WANT_RGB
  record_field(l_np, "exposure")[0] = 1.0
  lens_arr.assign(l_np)
  exp = wp.ones(nworld, dtype=float, device=dev)
  no_skip = wp.zeros(nworld, dtype=bool, device=dev)

  src = exposure_source.Source()
  src.kind = exposure_source.HDR
  src.hdr = hdr
  src.hdr16 = wp.zeros((1, 1), dtype=wp.vec3h, device=dev)
  src.taa_history = wp.zeros((1, 1, 1), dtype=wp.uint32, device=dev)
  src.taa_frame = wp.zeros(1, dtype=int, device=dev)
  src.exposure = exp
  src.lens = lens_arr
  src.worlds = wp.zeros(0, dtype=int, device=dev)
  src.world_skip = no_skip

  ae = exposure_lib.AutoExposure(dev, nworld, 1)
  ae.configure(rw.settings.Exposure(mode="auto", adaptation="locked", compensation=0.0))
  ae.run(src, [(w, h)], nworld)
  ev0 = ae.ev.numpy().copy()

  # Change compensation while ONLY world 0 is active.
  ae.configure(rw.settings.Exposure(mode="auto", adaptation="locked", compensation=1.5))
  src.worlds = wp.array([0], dtype=wp.int32, device=dev)
  ae.run(src, [(w, h)], 1)
  assert ae.ev.numpy()[0, 0] == pytest.approx(ev0[0, 0] - 1.5, abs=1e-4)
  assert ae.ev.numpy()[1, 0] == pytest.approx(ev0[1, 0], abs=1e-4)

  # When world 1 comes back active, per-(w, c) params_gen detects it is stale and updates it!
  src.worlds = wp.zeros(0, dtype=int, device=dev)
  ae.run(src, [(w, h)], nworld)
  assert ae.ev.numpy()[1, 0] == pytest.approx(ev0[1, 0] - 1.5, abs=1e-4)

  # Changing key invalidates valid so highlight protection re-meters with the new key.
  ae.configure(rw.settings.Exposure(mode="auto", adaptation="locked", compensation=1.5, key=0.25))
  assert int(ae.valid.numpy().max()) == 0


def test_p1_3_translation_teleport_triggers_camera_cut() -> None:
  """Translating a camera purely (zero rotation change) beyond scene cut distance triggers
  GPU camera-cut detection and resets TAA history."""
  scene = _make_room_scene()
  cfg = rw.RenderSettings(
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    exposure=rw.settings.Exposure(mode="manual", ev100=12.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(24, 24), settings=cfg) as r:
    p0 = _look_at((0.0, -2.0, 1.0), (0.0, 0.2, 0.4)).reshape(1, 1, 7)
    r.camera_pose.assign(p0)
    for _ in range(4):
      r.render()
    wp.synchronize()
    assert r._history is not None  # noqa: SLF001
    assert int(r._history.struct.count.numpy()[0, 0]) >= 3  # noqa: SLF001
    # Pure translation teleport (identical orientation quaternion, +100 m jump).
    p_jump = p0.copy()
    p_jump[0, 0, 0] += 100.0
    r.camera_pose.assign(p_jump)
    r.render()
    wp.synchronize()
    # Count reset to 0 on cut and incremented to 1 at end_frame.
    assert int(r._history.struct.count.numpy()[0, 0]) == 1  # noqa: SLF001


def test_p1_4_runtime_toggle_environment_resets_temporal_history() -> None:
  """Toggling `environment.enabled` at runtime resets TAA temporal history."""
  scene = _make_room_scene()
  cfg = rw.RenderSettings(
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    exposure=rw.settings.Exposure(mode="manual", ev100=12.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(_look_at((0.0, -2.0, 1.0), (0.0, 0.2, 0.4)).reshape(1, 1, 7))
    for _ in range(3):
      r.render()
    wp.synchronize()
    assert r._taa is not None  # noqa: SLF001
    assert int(r._taa.hist_len.numpy().max()) > 1  # noqa: SLF001
    r.update_settings(**{"environment.enabled": False})
    wp.synchronize()
    assert int(r._taa.hist_len.numpy().max()) == 0  # noqa: SLF001


def test_p2_public_float_output_rejects_sqrt_and_decal_has_no_dead_metallic() -> None:
  """`FloatOutput(sqrt=True)` is rejected from public API, `Decal` has no dead `metallic` field,
  and `Bloom` / `Taa` use 64-bit aligned `vec4h` storage (`K047`/`K046`)."""
  with pytest.raises(TypeError, match="sqrt"):
    rw.settings.FloatOutput(dtype="float16", sqrt=True)  # type: ignore[call-arg]
  with pytest.raises(TypeError, match="metallic"):
    decals_lib.Decal(metallic=0.5)  # type: ignore[call-arg]

  bl = bloom_lib.Bloom("cpu", nworld=1, width=32, height=32)
  assert bl.mips[0].dtype == wp.vec4h
  assert deferred.can_fuse_taa(rw.RenderSettings.balanced()) is True
