"""Tier 2 Track 4 tests: per-world RL episode reset, batched SVGF denoiser, 1-spp VNDF glossy
reflections, 1-spp RTAO, and lightweight 1-spp TAA."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, required

import raywarp as rw
from raywarp.core.trace.optix.device import params as optix_params


def _psnr(img: np.ndarray, ref: np.ndarray) -> float:
  """Peak signal-to-noise ratio [dB] for float images in [0, 1]."""
  mse = float(np.mean((img - ref) ** 2))
  if mse <= 1e-12:
    return 100.0
  return float(10.0 * np.log10(1.0 / mse))


def _look_at_quat(eye: np.ndarray, target: np.ndarray, up: np.ndarray | None = None) -> np.ndarray:
  """Warp quaternion `(x, y, z, w)` orienting camera `-z` from `eye` toward `target`."""
  up_v = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up is None else np.asarray(up, dtype=np.float64)
  fwd = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
  fwd_norm = float(np.sqrt(np.dot(fwd, fwd)))
  fwd = fwd / fwd_norm
  right = np.cross(fwd, up_v)
  right_norm = float(np.sqrt(np.dot(right, right)))
  if right_norm < 1e-6:
    right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
  else:
    right = right / right_norm
  true_up = np.cross(right, fwd)
  rot = np.column_stack([right, true_up, -fwd]).astype(np.float32)
  q = wp.quat_from_matrix(wp.mat33(*rot.ravel().tolist()))
  return np.array([q[0], q[1], q[2], q[3]], dtype=np.float32)


def _pose(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  """7-float `[px, py, pz, qx, qy, qz, qw]` camera transform."""
  e = np.array(eye, dtype=np.float32)
  q = _look_at_quat(e, np.array(target, dtype=np.float32))
  return np.concatenate([e, q])


def _two_wall_scene() -> rw.Scene:
  """Red wall at +y and green wall at -y under uniform ambient lighting (teleport/reset test)."""
  b = rw.SceneBuilder()
  red = b.add_material(rw.Material(base_color=(0.9, 0.05, 0.05), specular_roughness=0.8))
  green = b.add_material(rw.Material(base_color=(0.05, 0.9, 0.05), specular_roughness=0.8))
  floor = b.add_material(rw.Material(base_color=(0.4, 0.4, 0.4), specular_roughness=0.8))
  b.add_instance("plane", size=(10.0, 10.0, 0.0), material=floor)
  b.add_instance("box", size=(4.0, 0.1, 3.0), xform=np.c_[np.eye(3), [0.0, 2.0, 1.5]], material=red)
  b.add_instance("box", size=(4.0, 0.1, 3.0), xform=np.c_[np.eye(3), [0.0, -2.0, 1.5]], material=green)
  sky = np.full((8, 16, 3), 1.0, dtype=np.float32)
  return b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0))


def _glossy_metal_scene() -> rw.Scene:
  """Glossy metal floor (`r=0.35`) under a high-contrast alternating bright/dark overhead grid
  plus a bright emissive marker cube (to verify variance reduction + verbatim emission)."""
  b = rw.SceneBuilder()
  metal = b.add_material(rw.Material(base_color=(0.95, 0.9, 0.85), base_metalness=1.0, specular_roughness=0.35))
  bright = b.add_material(
    rw.Material(base_color=(1.0, 1.0, 1.0), specular_roughness=1.0, emission_luminance=40.0, emission_color=(1.0, 0.95, 0.8))
  )
  dark = b.add_material(rw.Material(base_color=(0.02, 0.02, 0.02), specular_roughness=1.0))
  emissive_dot = b.add_material(
    rw.Material(base_color=(0.0, 0.0, 0.0), specular_roughness=1.0, emission_luminance=25.0, emission_color=(0.1, 1.0, 0.2))
  )
  b.add_instance("plane", size=(10.0, 10.0, 0.0), material=metal)
  # Overhead checkerboard strips at z=2.5 so 1-spp VNDF rays bounce between bright & dark strips.
  for ix in range(-3, 4):
    for iy in range(-3, 4):
      mat = bright if (ix + iy) % 2 == 0 else dark
      b.add_instance("box", size=(0.35, 0.35, 0.05), xform=np.c_[np.eye(3), [ix * 0.7, iy * 0.7, 2.5]], material=mat)
  # Small emissive box in top-left corner of view to verify emission is preserved verbatim.
  b.add_instance("box", size=(0.12, 0.12, 0.12), xform=np.c_[np.eye(3), [-0.65, 0.65, 0.12]], material=emissive_dot)
  sky = np.full((8, 16, 3), 0.2, dtype=np.float32)
  return b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0))


def _rtao_corner_scene() -> rw.Scene:
  """Diffuse grey floor with a large box sitting on it under uniform white dome (indirect only)."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.85))
  wall = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6), specular_roughness=0.85))
  b.add_instance("plane", size=(10.0, 10.0, 0.0), material=grey)
  b.add_instance("box", size=(1.5, 0.4, 0.6), xform=np.c_[np.eye(3), [0.0, 0.4, 0.6]], material=wall)
  sky = np.full((8, 16, 3), 1.0, dtype=np.float32)
  return b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0))


def _diagonal_edge_scene() -> rw.Scene:
  """High-contrast rotated dark box over a bright floor for static-edge TAA PSNR measurement."""
  b = rw.SceneBuilder()
  bright = b.add_material(rw.Material(base_color=(0.95, 0.95, 0.95), specular_roughness=0.9))
  dark = b.add_material(rw.Material(base_color=(0.04, 0.04, 0.06), specular_roughness=0.9))
  b.add_instance("plane", size=(10.0, 10.0, 0.0), material=bright)
  ang = np.deg2rad(23.0)
  c, s = float(np.cos(ang)), float(np.sin(ang))
  rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
  b.add_instance("box", size=(0.55, 0.35, 0.2), xform=np.c_[rot, [0.0, 0.0, 0.2]], material=dark)
  sky = np.full((8, 16, 3), 1.0, dtype=np.float32)
  return b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0))


def test_optix_launch_params_stay_within_limit() -> None:
  """`ThinLaunchParams` stays well within `THIN_PARAMS_LIMIT` (<= 8192 B)."""
  from raywarp.core.trace.optix.device import thin_programs

  thin_sz = wp.types.type_size_in_bytes(thin_programs.ThinLaunchParams)
  assert thin_sz <= thin_programs.THIN_PARAMS_LIMIT <= optix_params.PARAMS_LIMIT


def test_aa_mode_helpers() -> None:
  """`aa.mode` selects FXAA or TAA via one unified setting."""
  assert rw.settings.AntiAliasing(mode="fxaa").fxaa_enabled()
  assert not rw.settings.AntiAliasing(mode="fxaa").taa_enabled()
  assert rw.settings.AntiAliasing(mode="taa").taa_enabled()
  assert not rw.settings.AntiAliasing(mode="taa").fxaa_enabled()
  assert not rw.settings.AntiAliasing().fxaa_enabled()
  assert not rw.settings.AntiAliasing().taa_enabled()


@pytest.mark.parametrize("mode", ["svgf", "taa"])
def test_multiworld_rl_episode_reset_zeroes_only_reset_world(mode: str) -> None:
  """Resetting world 0 (`reset_history([True, False])`) and teleporting world 0 produces zero
  ghosting from its pre-reset view while world 1 retains accumulated history."""
  with wp.ScopedDevice("cpu"):
    scene = rw.upload(_two_wall_scene())
    settings = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("rgb", "hdr"),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      post=rw.settings.Post(denoiser="svgf" if mode == "svgf" else "off"),
      aa=rw.settings.AntiAliasing(mode="taa" if mode == "taa" else "none"),
      performance=rw.settings.Performance(traversal="software"),
    )
    red_pose = _pose((0.0, 0.0, 1.2), (0.0, 2.0, 1.2))
    green_pose = _pose((0.0, 0.0, 1.2), (0.0, -2.0, 1.2))

    # Fresh 1-frame green reference (no prior history at all).
    with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(32, 32), settings=settings) as ref_r:
      ref_r.camera_pose.assign(green_pose.reshape(1, 1, 7))
      ref_r.render()
      fresh_green = required(ref_r.outputs.hdr).numpy()[0, 0].copy()

    # 2-world renderer: both worlds start looking at the red wall for 5 frames.
    with rw.Renderer(scene, nworld=2, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(32, 32), settings=settings) as r:
      poses = np.stack([red_pose, red_pose], axis=0).reshape(2, 1, 7)
      r.camera_pose.assign(poses)
      for _ in range(5):
        r.render()

      # Reset ONLY world 0, teleport world 0 to the green wall; keep world 1 static on red wall.
      r.reset_history(wp.array([True, False], dtype=wp.bool))
      assert r._history is not None
      flags = r._history.struct.reset_history.numpy()
      assert int(flags[0]) == 1 and int(flags[1]) == 0

      poses[0, 0] = green_pose
      r.camera_pose.assign(poses)
      r.render()

      # Reset flag cleared after the frame finishes.
      flags_after = r._history.struct.reset_history.numpy()
      assert int(flags_after[0]) == 0 and int(flags_after[1]) == 0

      hdr = required(r.outputs.hdr).numpy()
      w0_center = hdr[0, 0, 8:24, 8:24]
      ref_center = fresh_green[8:24, 8:24]
      # World 0 matches fresh green frame (zero red ghosting!).
      np.testing.assert_allclose(w0_center, ref_center, rtol=1e-4, atol=1e-4)
      assert float(w0_center[..., 1].mean()) > 5.0 * float(w0_center[..., 0].mean())

      # World 1 kept its accumulated history length (>= 6 frames) and remains red!
      w1_center = hdr[1, 0, 8:24, 8:24]
      assert float(w1_center[..., 0].mean()) > 5.0 * float(w1_center[..., 1].mean())
      if mode == "svgf":
        assert r._svgf is not None
        hlen = r._svgf.prev_hist_len.numpy().reshape(2, 32, 32)
        assert int(np.median(hlen[0, 8:24, 8:24])) == 1
        assert int(np.median(hlen[1, 8:24, 8:24])) >= 6
      else:
        assert r._taa is not None
        cur_slot_w0 = int((r._history.struct.frame.numpy()[0] - 1) % 2)
        cur_slot_w1 = int((r._history.struct.frame.numpy()[1] - 1) % 2)
        tlen = r._taa.hist_len.numpy().reshape(2, 2, 32, 32)
        assert int(np.median(tlen[0, cur_slot_w0, 8:24, 8:24])) == 1
        assert int(np.median(tlen[1, cur_slot_w1, 8:24, 8:24])) >= 6


def test_svgf_reduces_variance_on_vndf_glossy_metal_and_preserves_emission() -> None:
  """SVGF substantially reduces spatial variance on noisy 1-spp VNDF glossy metal (`r=0.35`)
  while preserving emissive geometry verbatim."""
  with wp.ScopedDevice("cpu"):
    scene = rw.upload(_glossy_metal_scene())
    cam = rw.CameraSpec(fovy=50.0)
    pose = _pose((0.0, -2.0, 1.3), (0.0, 0.2, 0.0)).reshape(1, 1, 7)

    raw_settings = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("rgb", "hdr", "emission"),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      reflections=rw.settings.Reflections(enabled=True, max_roughness=0.8, mode="vndf"),
      lighting=rw.settings.Lights(emissive_lights=False),
      post=rw.settings.Post(denoiser="off"),
      performance=rw.settings.Performance(traversal="software"),
    )
    svgf_settings = raw_settings.replace(post=rw.settings.Post(denoiser="svgf", svgf_passes=4, svgf_alpha=0.05))

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(48, 48), settings=raw_settings) as r_raw:
      r_raw.camera_pose.assign(pose)
      for _ in range(8):
        r_raw.render()
      raw_hdr = required(r_raw.outputs.hdr).numpy()[0, 0].copy()
      raw_emis = required(r_raw.outputs.emission).numpy()[0, 0].copy()

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(48, 48), settings=svgf_settings) as r_den:
      r_den.camera_pose.assign(pose)
      for _ in range(8):
        r_den.render()
      den_hdr = required(r_den.outputs.hdr).numpy()[0, 0].copy()

    # Central metal floor region (avoiding emissive marker box).
    raw_patch = raw_hdr[24:44, 16:40]
    den_patch = den_hdr[24:44, 16:40]
    raw_luma = 0.2126 * raw_patch[..., 0] + 0.7152 * raw_patch[..., 1] + 0.0722 * raw_patch[..., 2]
    den_luma = 0.2126 * den_patch[..., 0] + 0.7152 * den_patch[..., 1] + 0.0722 * den_patch[..., 2]
    raw_var = float(np.mean((raw_luma - np.mean(raw_luma)) ** 2))
    den_var = float(np.mean((den_luma - np.mean(den_luma)) ** 2))
    assert np.isfinite(den_hdr).all()
    assert raw_var > 0.1, f"expected noisy 1-spp VNDF reflections on r=0.35 metal, got raw_var={raw_var}"
    assert den_var < 0.25 * raw_var, f"expected SVGF to cut VNDF variance >4x: raw={raw_var:.4f}, den={den_var:.4f}"
    # Energy conservation: denoised mean stays close to noisy mean.
    assert abs(float(den_luma.mean()) - float(raw_luma.mean())) / max(float(raw_luma.mean()), 1e-4) < 0.35

    # Emissive box pixels are preserved verbatim without blurring away their peak luminance.
    emis_mask = raw_emis[..., 1] > 1.0
    assert emis_mask.any(), "expected emissive marker box in frame"
    np.testing.assert_allclose(den_hdr[emis_mask], raw_hdr[emis_mask], rtol=1e-2, atol=1e-2)


def test_rtao_darkens_corners_and_svgf_reduces_rtao_variance() -> None:
  """1-spp RTAO darkens the floor-wall crease relative to open floor, and SVGF jointly filters
  RTAO to reduce spatial variance on the floor."""
  with wp.ScopedDevice("cpu"):
    scene = rw.upload(_rtao_corner_scene())
    cam = rw.CameraSpec(fovy=50.0)
    pose = _pose((0.0, -1.6, 0.9), (0.0, 0.1, 0.2)).reshape(1, 1, 7)

    base_settings = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("rgb", "hdr", "seg"),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      lighting=rw.settings.Lights(rtao=False),
      performance=rw.settings.Performance(traversal="software"),
    )
    rtao_settings = base_settings.replace(
      lighting=rw.settings.Lights(rtao=True, rtao_radius=0.6, rtao_strength=1.0),
    )
    svgf_rtao_settings = rtao_settings.replace(
      post=rw.settings.Post(denoiser="svgf", svgf_passes=4, svgf_alpha=0.05),
    )

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(48, 48), settings=base_settings) as r_base:
      r_base.camera_pose.assign(pose)
      r_base.render()
      base_hdr = required(r_base.outputs.hdr).numpy()[0, 0].copy()
      seg = required(r_base.outputs.seg).numpy()[0, 0].copy()

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(48, 48), settings=rtao_settings) as r_ao:
      r_ao.camera_pose.assign(pose)
      for _ in range(6):
        r_ao.render()
      ao_hdr = required(r_ao.outputs.hdr).numpy()[0, 0].copy()
      assert r_ao._rtao is not None
      raw_ao = r_ao._rtao.launch.raw_ao.numpy().reshape(48, 48).astype(np.float32)

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(48, 48), settings=svgf_rtao_settings) as r_svgf:
      r_svgf.camera_pose.assign(pose)
      for _ in range(6):
        r_svgf.render()
      svgf_hdr = required(r_svgf.outputs.hdr).numpy()[0, 0].copy()
      assert r_svgf._svgf is not None
      filt_ao = r_svgf._svgf.prev_ao.numpy().reshape(48, 48).astype(np.float32)

    # Identify floor pixels near the wall crease vs open foreground floor.
    floor_id = int(seg[44, 24])
    wall_id = int(seg[18, 24])
    assert floor_id != wall_id and floor_id >= 0 and wall_id >= 0
    wall_rows = np.nonzero(seg[:, 24] == wall_id)[0]
    crease_y = int(wall_rows.max()) + 2
    crease_patch_base = base_hdr[crease_y : crease_y + 4, 16:32].mean()
    crease_patch_ao = ao_hdr[crease_y : crease_y + 4, 16:32].mean()
    crease_patch_svgf = svgf_hdr[crease_y : crease_y + 4, 16:32].mean()
    open_patch_base = base_hdr[42:46, 16:32].mean()
    open_patch_ao = ao_hdr[42:46, 16:32].mean()

    assert crease_patch_ao < 0.85 * crease_patch_base, (
      f"expected standalone RTAO to darken floor-wall crease: ao={crease_patch_ao:.4f} vs base={crease_patch_base:.4f}"
    )
    assert crease_patch_svgf < 0.85 * crease_patch_base, (
      f"expected SVGF+RTAO to darken floor-wall crease: svgf={crease_patch_svgf:.4f} vs base={crease_patch_base:.4f}"
    )
    # Open foreground floor stays bright (little to no occlusion).
    assert open_patch_ao > 0.90 * open_patch_base

    # SVGF filtering reduces spatial variance of the RTAO channel vs raw 1-spp binary visibility.
    floor_zone = seg[crease_y : crease_y + 10, 14:34] == floor_id
    raw_ao_zone = raw_ao[crease_y : crease_y + 10, 14:34][floor_zone]
    filt_ao_zone = filt_ao[crease_y : crease_y + 10, 14:34][floor_zone]
    raw_var = float(np.mean((raw_ao_zone - np.mean(raw_ao_zone)) ** 2))
    filt_var = float(np.mean((filt_ao_zone - np.mean(filt_ao_zone)) ** 2))
    assert raw_var > 0.02
    assert filt_var < 0.35 * raw_var, f"expected SVGF to denoise RTAO: raw_var={raw_var:.4f}, filt_var={filt_var:.4f}"


def test_taa_improves_static_edge_psnr_and_has_zero_static_motion() -> None:
  """1-spp TAA improves PSNR on a static high-contrast diagonal silhouette vs 1-spp baseline and
  outputs exact zero motion vectors on a static camera."""
  with wp.ScopedDevice("cpu"):
    scene = rw.upload(_diagonal_edge_scene())
    cam = rw.CameraSpec(fovy=45.0)
    pose = _pose((0.0, -1.8, 1.6), (0.0, 0.0, 0.1)).reshape(1, 1, 7)

    base = rw.RenderSettings(
      gi=NO_GI,
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      performance=rw.settings.Performance(traversal="software"),
    )
    ref_settings = base.replace(
      outputs=rw.Outputs.of("rgb"),
      aa=rw.settings.AntiAliasing(spp=4, mode="none"),
    )
    spp1_settings = base.replace(
      outputs=rw.Outputs.of("rgb"),
      aa=rw.settings.AntiAliasing(spp=1, mode="none"),
    )
    taa_settings = base.replace(
      outputs=rw.Outputs.of("rgb", "motion"),
      aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    )

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(48, 48), settings=ref_settings) as r_ref:
      r_ref.camera_pose.assign(pose)
      r_ref.render()
      ref_rgb = required(r_ref.outputs.rgb).numpy()[0, 0, ..., :3].astype(np.float32) / 255.0

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(48, 48), settings=spp1_settings) as r_1:
      r_1.camera_pose.assign(pose)
      r_1.render()
      spp1_rgb = required(r_1.outputs.rgb).numpy()[0, 0, ..., :3].astype(np.float32) / 255.0

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(48, 48), settings=taa_settings) as r_taa:
      r_taa.camera_pose.assign(pose)
      for _ in range(16):
        r_taa.render()
      taa_rgb = required(r_taa.outputs.rgb).numpy()[0, 0, ..., :3].astype(np.float32) / 255.0
      motion = required(r_taa.outputs.motion).numpy()[0, 0]

    # Exact zero motion on a static camera & static scene despite Halton sub-pixel jitter!
    assert float(np.max(np.abs(motion))) == 0.0, f"expected zero static motion, got max={np.max(np.abs(motion))}"

    psnr_1spp = _psnr(spp1_rgb, ref_rgb)
    psnr_taa = _psnr(taa_rgb, ref_rgb)
    assert psnr_taa > psnr_1spp + 2.0, f"expected TAA PSNR gain > 2 dB: 1-spp={psnr_1spp:.2f} dB, TAA={psnr_taa:.2f} dB"


def test_svgf_saturated_red_glossy_has_no_cyan_halo() -> None:
  """Direct diffuse vs specular tracking prevents cyan/firefly halos when a bright white specular
  highlight hits a saturated red glossy surface (`base_color=(0.9, 0.002, 0.002)`)."""
  with wp.ScopedDevice("cpu"):
    b = rw.SceneBuilder()
    sat_red = b.add_material(rw.Material(base_color=(0.9, 0.002, 0.002), specular_roughness=0.18))
    b.add_instance("plane", size=(10.0, 10.0, 0.0), material=sat_red)
    # Bright white point light positioned so its specular highlight hits the center of the plane.
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=500.0,
        color=(1.0, 1.0, 1.0),
        treat_as_point=True,
        xform=np.c_[np.eye(3), [0.0, 1.5, 1.5]],
      )
    )
    sky = np.full((8, 16, 3), 0.1, dtype=np.float32)
    scene = rw.upload(b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0)))

    cam = rw.CameraSpec(fovy=50.0)
    pose = _pose((0.0, -1.5, 1.5), (0.0, 0.0, 0.0)).reshape(1, 1, 7)
    base = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("rgb", "hdr"),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      shadows=rw.settings.Shadows(enabled=False),
      performance=rw.settings.Performance(traversal="software"),
    )
    svgf_settings = base.replace(post=rw.settings.Post(denoiser="svgf", svgf_passes=4, svgf_alpha=0.1))

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(32, 32), settings=base) as r_raw:
      r_raw.camera_pose.assign(pose)
      r_raw.render()
      raw_hdr = required(r_raw.outputs.hdr).numpy()[0, 0].copy()

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(32, 32), settings=svgf_settings) as r_den:
      r_den.camera_pose.assign(pose)
      for _ in range(4):
        r_den.render()
      den_hdr = required(r_den.outputs.hdr).numpy()[0, 0].copy()
      assert r_den._history is not None
      diff_irrad = r_den._history.struct.diffuse_irrad.numpy().reshape(32, 32, 3)

    # Confirm a strong white specular highlight exists in the view (G channel peaks from specular).
    assert float(raw_hdr[..., 1].max()) > 5.0
    # Demodulated diffuse irradiance must NOT blow up on G/B channels (previously >500x R!).
    assert float(diff_irrad[..., 1].max()) <= 1.2 * float(diff_irrad[..., 0].max()) + 0.1
    assert float(diff_irrad[..., 2].max()) <= 1.2 * float(diff_irrad[..., 0].max()) + 0.1
    # Zero cyan halo anywhere in the denoised image (R strictly dominates G and B everywhere),
    # mean RGB energy is conserved, and off-highlight red pixels match raw HDR closely.
    assert float((den_hdr[..., 1] - den_hdr[..., 0]).max()) < 0.0
    assert float((den_hdr[..., 2] - den_hdr[..., 0]).max()) < 0.0
    np.testing.assert_allclose(den_hdr.mean(axis=(0, 1)), raw_hdr.mean(axis=(0, 1)), rtol=0.05)
    np.testing.assert_allclose(den_hdr[6:10, 6:10], raw_hdr[6:10, 6:10], rtol=0.1, atol=0.05)


def test_svgf_preserves_translucency_and_distance_fog() -> None:
  """Signed SVGF `residual` preserves alpha-blended translucency (`geometry_opacity < 1`) and
  distance fog attenuation without turning translucent surfaces opaque or erasing fog."""
  with wp.ScopedDevice("cpu"):
    # Part 1: alpha-blended translucent red pane (opacity=0.3) in front of a dark background.
    b = rw.SceneBuilder()
    glass = b.add_material(
      rw.Material(
        base_color=(0.9, 0.05, 0.05),
        specular_roughness=0.8,
        geometry_opacity=0.3,
        ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
      )
    )
    b.add_instance("box", size=(4.0, 0.05, 4.0), xform=np.c_[np.eye(3), [0.0, 2.0, 0.0]], material=glass)
    sky = np.full((8, 16, 3), 1.0, dtype=np.float32)
    scene_tr = rw.upload(b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0)))
    cam = rw.CameraSpec(fovy=50.0)
    pose = _pose((0.0, 0.0, 0.0), (0.0, 2.0, 0.0)).reshape(1, 1, 7)

    raw_tr = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("rgb", "hdr"),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      transparency=rw.settings.Transparency(enabled=True),
      performance=rw.settings.Performance(traversal="software"),
    )
    svgf_tr = raw_tr.replace(post=rw.settings.Post(denoiser="svgf", svgf_passes=4, svgf_alpha=0.1))

    with rw.Renderer(scene_tr, nworld=1, cameras=[cam], resolution=(32, 32), settings=raw_tr) as r0:
      r0.camera_pose.assign(pose)
      r0.render()
      hdr_raw_tr = required(r0.outputs.hdr).numpy()[0, 0].copy()

    with rw.Renderer(scene_tr, nworld=1, cameras=[cam], resolution=(32, 32), settings=svgf_tr) as r1:
      r1.camera_pose.assign(pose)
      for _ in range(4):
        r1.render()
      hdr_svgf_tr = required(r1.outputs.hdr).numpy()[0, 0].copy()

    np.testing.assert_allclose(hdr_svgf_tr[6:26, 6:26], hdr_raw_tr[6:26, 6:26], rtol=1e-3, atol=1e-3)

    # Part 2: opaque red wall heavily attenuated by dark distance fog (haze).
    b2 = rw.SceneBuilder()
    wall = b2.add_material(rw.Material(base_color=(0.95, 0.1, 0.1), specular_roughness=0.8))
    b2.add_instance("box", size=(10.0, 0.1, 10.0), xform=np.c_[np.eye(3), [0.0, 8.0, 0.0]], material=wall)
    scene_fog = rw.upload(b2.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=2.0)))

    raw_fog = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("rgb", "hdr"),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      atmosphere=rw.settings.Atmosphere(color=(0.05, 0.05, 0.08), haze=0.3),
      performance=rw.settings.Performance(traversal="software"),
    )
    svgf_fog = raw_fog.replace(post=rw.settings.Post(denoiser="svgf", svgf_passes=4, svgf_alpha=0.1))

    with rw.Renderer(scene_fog, nworld=1, cameras=[cam], resolution=(32, 32), settings=raw_fog) as r2:
      r2.camera_pose.assign(pose)
      r2.render()
      hdr_raw_fog = required(r2.outputs.hdr).numpy()[0, 0].copy()

    with rw.Renderer(scene_fog, nworld=1, cameras=[cam], resolution=(32, 32), settings=svgf_fog) as r3:
      r3.camera_pose.assign(pose)
      for _ in range(4):
        r3.render()
      hdr_svgf_fog = required(r3.outputs.hdr).numpy()[0, 0].copy()

    # Fog darkened the red wall significantly below un-fogged (~1.9); SVGF preserves exact fog!
    assert float(hdr_raw_fog[16, 16, 0]) < 0.5
    np.testing.assert_allclose(hdr_svgf_fog[6:26, 6:26], hdr_raw_fog[6:26, 6:26], rtol=1e-3, atol=1e-3)


def test_taa_preserves_high_hdr_50000_nit_without_clipping() -> None:
  """TAA log-luminance compression preserves physical outdoor HDR (>= 50,000 nits) across frames
  without hard-clipping at 10,000 nits or introducing banding."""
  with wp.ScopedDevice("cpu"):
    b = rw.SceneBuilder()
    sun_wall = b.add_material(
      rw.Material(base_color=(0.0, 0.0, 0.0), specular_roughness=1.0, emission_luminance=50000.0, emission_color=(1.0, 0.95, 0.85))
    )
    b.add_instance("box", size=(6.0, 0.1, 6.0), xform=np.c_[np.eye(3), [0.0, 2.0, 0.0]], material=sun_wall)
    scene = rw.upload(b.build())
    cam = rw.CameraSpec(fovy=50.0)
    pose = _pose((0.0, 0.0, 0.0), (0.0, 2.0, 0.0)).reshape(1, 1, 7)

    taa_settings = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("rgb", "hdr"),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
      performance=rw.settings.Performance(traversal="software"),
    )
    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(24, 24), settings=taa_settings) as r_taa:
      r_taa.camera_pose.assign(pose)
      for _ in range(6):
        r_taa.render()
      hdr = required(r_taa.outputs.hdr).numpy()[0, 0, 6:18, 6:18]

    assert np.isfinite(hdr).all()
    # Must preserve ~50,000 nits faithfully (old Reinhard inverse hard-clipped at ~10,000 nits!).
    np.testing.assert_allclose(hdr[..., 0], 50000.0, rtol=1e-2)
    np.testing.assert_allclose(hdr[..., 1], 47500.0, rtol=1e-2)
    np.testing.assert_allclose(hdr[..., 2], 42500.0, rtol=1e-2)


def test_svgf_keeps_smooth_mirror_sharp_on_early_frames() -> None:
  """SVGF skips 5x5 specular spatial blur on smooth mirrors (`roughness <= 0.08`) on frames 1-3
  so mirror reflections stay razor sharp."""
  with wp.ScopedDevice("cpu"):
    b = rw.SceneBuilder()
    mirror = b.add_material(rw.Material(base_color=(0.95, 0.95, 0.95), base_metalness=1.0, specular_roughness=0.05))
    bright = b.add_material(
      rw.Material(base_color=(1.0, 1.0, 1.0), specular_roughness=1.0, emission_luminance=20.0, emission_color=(1.0, 1.0, 1.0))
    )
    dark = b.add_material(rw.Material(base_color=(0.01, 0.01, 0.01), specular_roughness=1.0))
    b.add_instance("plane", size=(10.0, 10.0, 0.0), material=mirror)
    b.add_instance("box", size=(0.5, 2.0, 0.05), xform=np.c_[np.eye(3), [-0.5, 0.0, 2.0]], material=bright)
    b.add_instance("box", size=(0.5, 2.0, 0.05), xform=np.c_[np.eye(3), [0.5, 0.0, 2.0]], material=dark)
    sky = np.full((8, 16, 3), 0.1, dtype=np.float32)
    scene = rw.upload(b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0)))

    cam = rw.CameraSpec(fovy=50.0)
    pose = _pose((0.0, -2.0, 1.2), (0.0, 0.0, 0.0)).reshape(1, 1, 7)
    raw_settings = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("rgb", "hdr"),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      reflections=rw.settings.Reflections(enabled=True, max_roughness=0.5, mode="dominant"),
      lighting=rw.settings.Lights(emissive_lights=False),
      performance=rw.settings.Performance(traversal="software"),
    )
    svgf_settings = raw_settings.replace(post=rw.settings.Post(denoiser="svgf", svgf_passes=4, svgf_alpha=0.1))

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(32, 32), settings=raw_settings) as r_raw:
      r_raw.camera_pose.assign(pose)
      r_raw.render()
      raw_hdr = required(r_raw.outputs.hdr).numpy()[0, 0].copy()

    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(32, 32), settings=svgf_settings) as r_den:
      r_den.camera_pose.assign(pose)
      r_den.render()  # frame 1 (slen == 1 < 4)
      den_hdr = required(r_den.outputs.hdr).numpy()[0, 0].copy()

    # Mirror reflection must stay razor sharp (no 5x5 blur across the bright/dark reflection edge).
    assert float(raw_hdr[16:28, 8:24].max()) > 10.0
    np.testing.assert_allclose(den_hdr[16:28, 8:24], raw_hdr[16:28, 8:24], rtol=1e-2, atol=1e-2)
