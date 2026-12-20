"""Regression tests for the systemic feature & config performance-cliff fixes:
1. Locked auto-exposure switches to `Params.skip_display = 2` (inline display, 0 HDR writes,
   0 deferred/auto-exposure launches) after frame 0 locks, and drops back to metering on reset or
   settings changes.
2. `GRID_MIN_LIGHTS == 17` keeps <= 16 lights uncull/inline-eligible under `light_grid="auto"`.
3. `lighting.visible_lights=False` keeps `effective.visible_lights == False` even when the scene
   contains camera-visible area lights.
4. Uniform-resolution multi-camera rigs batch `AutoExposure.meter`, `deferred_display`, and
   `Lut3DPass` into single launches while non-uniform rigs fall back cleanly.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI

import raywarp as rw
from raywarp.core.build.variants.resolve import GRID_MIN_LIGHTS
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.post.display import deferred
from raywarp.core.post.exposure import auto as exposure_lib
from raywarp.core.post.grading import lut as lut_lib


def _look_at(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  """`(7,)` camera pose `[px, py, pz, qx, qy, qz, qw]` looking from `eye` to `target`."""
  e = np.asarray(eye, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  fwd = t - e
  fwd = fwd / math.sqrt(float(np.sum(fwd * fwd)))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right = right / math.sqrt(float(np.sum(right * right)))
  up = np.cross(right, fwd)
  rot = np.column_stack((right, up, -fwd))
  trace = rot[0, 0] + rot[1, 1] + rot[2, 2]
  s = 2.0 * np.sqrt(max(trace + 1.0, 1e-12))
  qw = 0.25 * s
  qx = (rot[2, 1] - rot[1, 2]) / s
  qy = (rot[0, 2] - rot[2, 0]) / s
  qz = (rot[1, 0] - rot[0, 1]) / s
  return np.array([e[0], e[1], e[2], qx, qy, qz, qw], dtype=np.float32)


def _two_tone_room() -> rw.Scene:
  """Room with a bright left wall and a dark right wall so two cameras meter different EVs."""
  b = rw.SceneBuilder()
  bright = b.add_material(rw.Material(base_color=(0.85, 0.85, 0.85), specular_roughness=0.7))
  dark = b.add_material(rw.Material(base_color=(0.12, 0.10, 0.15), specular_roughness=0.7))
  floor = b.add_material(rw.Material(base_color=(0.4, 0.4, 0.4), specular_roughness=0.8))
  b.add_instance("box", material=floor, size=(6.0, 6.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]])
  b.add_instance("box", material=bright, size=(0.1, 4.0, 3.0), xform=np.c_[np.eye(3), [-2.0, 0.0, 1.5]])
  b.add_instance("box", material=dark, size=(0.1, 4.0, 3.0), xform=np.c_[np.eye(3), [2.0, 0.0, 1.5]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=60.0, radius=0.1, xform=np.c_[np.eye(3), [-1.2, 0.0, 2.0]]))
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=8.0, radius=0.1, xform=np.c_[np.eye(3), [1.2, 0.0, 2.0]]))
  return b.build()


def test_locked_auto_exposure_switches_to_skip_display_2_and_matches_deferred(monkeypatch: pytest.MonkeyPatch) -> None:
  """Locked auto-exposure as the sole deferred stage meters frame 0, then flips to
  `skip_display == 2` with `skip_hdr == True`, skipping `AutoExposure` and `deferred_display`
  while matching frame-0 RGB across multiple cameras with distinct metered EVs."""
  gpu = rw.upload(_two_tone_room(), device="cpu")
  settings = rw.RenderSettings(
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    exposure=rw.settings.Exposure(mode="auto", adaptation="locked"),
    outputs=rw.Outputs(rgb=rw.settings.ColorOutput()),
    performance=rw.settings.Performance(traversal="software"),
  )
  cams = [rw.CameraSpec(fovy=60.0), rw.CameraSpec(fovy=60.0)]
  pose_bright = _look_at((0.0, 0.0, 1.2), (-2.0, 0.0, 1.2))
  pose_dark = _look_at((0.0, 0.0, 1.2), (2.0, 0.0, 1.2))
  poses = np.stack([pose_bright, pose_dark], axis=0)[None, :, :]  # (1, 2, 7)

  with rw.Renderer(gpu, nworld=1, cameras=cams, resolution=(24, 24), settings=settings) as r:
    r.camera_pose.assign(poses)
    assert r._params.skip_display == 1  # noqa: SLF001
    assert not r._exposure_locked  # noqa: SLF001

    im_calls = 0
    ae_calls = 0
    assert r._imaging is not None and r._imaging.auto is not None  # noqa: SLF001
    orig_im_run = r._imaging.run  # noqa: SLF001
    orig_ae_run = r._imaging.auto.run  # noqa: SLF001

    def spy_im(*args, **kwargs):
      nonlocal im_calls
      im_calls += 1
      return orig_im_run(*args, **kwargs)

    def spy_ae(*args, **kwargs):
      nonlocal ae_calls
      ae_calls += 1
      return orig_ae_run(*args, **kwargs)

    monkeypatch.setattr(r._imaging, "run", spy_im)  # noqa: SLF001
    monkeypatch.setattr(r._imaging.auto, "run", spy_ae)  # noqa: SLF001

    # Frame 0: meters via AutoExposure + deferred_display, then locks inline path.
    out0 = r.render().rgb
    assert out0 is not None
    rgb0 = host_copy(out0).copy()
    assert im_calls == 1 and ae_calls == 1
    assert r._exposure_locked  # noqa: SLF001
    assert r._params.skip_display == 2  # noqa: SLF001
    assert r.context().output_tables().skip_hdr is True
    ev_cam0, ev_cam1 = r._imaging.auto.ev.numpy()[0]  # noqa: SLF001
    assert ev_cam0 > ev_cam1 + 1.0, f"expected distinct per-camera EVs, got {(ev_cam0, ev_cam1)}"

    # Frame 1 & Frame 2: zero AutoExposure/deferred_display calls, matching RGB for BOTH cameras.
    out1 = r.render().rgb
    assert out1 is not None
    rgb1 = host_copy(out1).copy()
    out2 = r.render().rgb
    assert out2 is not None
    rgb2 = host_copy(out2).copy()
    assert im_calls == 1 and ae_calls == 1
    assert int(np.max(np.abs(rgb1.astype(np.int32) - rgb0.astype(np.int32)))) <= 1
    np.testing.assert_array_equal(rgb1, rgb2)

    # `reset_history()` unlocks; next render re-meters once and re-locks to skip_display == 2.
    r.reset_history()
    assert not r._exposure_locked  # noqa: SLF001
    assert r._params.skip_display == 1  # noqa: SLF001
    out3 = r.render().rgb
    assert out3 is not None
    rgb3 = host_copy(out3).copy()
    assert im_calls == 2 and ae_calls == 2
    assert r._exposure_locked and r._params.skip_display == 2  # noqa: SLF001
    np.testing.assert_array_equal(rgb3, rgb0)

    # Direct `AutoExposure.reset` also cleanly drops back to metering on the next render.
    r._imaging.auto.reset(None)  # noqa: SLF001
    r.render()
    assert im_calls == 3 and ae_calls == 3
    assert r._exposure_locked and r._params.skip_display == 2  # noqa: SLF001

    # Enabling bloom, LUT, or non-locked adaptation disables inline skip_display == 2.
    r.update_settings(**{"post.bloom_strength": 0.25})
    assert not r._exposure_locked and r._params.skip_display == 1  # noqa: SLF001
    r.update_settings(**{"post.bloom_strength": 0.0})
    r.render()
    assert r._exposure_locked and r._params.skip_display == 2  # noqa: SLF001

    r.set_lut("filmic")
    assert not r._exposure_locked and r._params.skip_display == 1  # noqa: SLF001
    r.set_lut(None)
    r.render()
    assert r._exposure_locked and r._params.skip_display == 2  # noqa: SLF001

    r.update_settings(**{"exposure.adaptation": "per_frame"})
    assert not r._exposure_locked and r._params.skip_display == 1  # noqa: SLF001

    # Explicit HDR output stays on deferred display.
    r.update_settings(
      **{"exposure.adaptation": "locked", "outputs": rw.Outputs(rgb=rw.settings.ColorOutput(), hdr=rw.settings.FloatOutput())}
    )
    r.render()
    assert not r._exposure_locked and r._params.skip_display == 1  # noqa: SLF001


def _n_light_scene(nlight: int) -> rw.Scene:
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.8))
  b.add_instance("plane", material=m, size=(10.0, 10.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  for k in range(nlight):
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=10.0,
        radius=0.05,
        xform=np.c_[np.eye(3), [0.2 * k - 1.5, 0.0, 1.5]],
      )
    )
  return b.build()


def test_grid_min_lights_17_keeps_12_lights_inline_and_enables_grid_at_20() -> None:
  """`GRID_MIN_LIGHTS == 17`: 12 and 16 lights stay uncull/inline-eligible under
  `light_grid='auto'`, while 17 and 20 lights enable the light grid (and explicit
  `light_grid=True` still forces it)."""
  assert GRID_MIN_LIGHTS == 17
  for nlight, grid, want in (
    (12, "auto", False),
    (16, "auto", False),
    (17, "auto", True),
    (20, "auto", True),
    (12, True, True),
  ):
    gpu = rw.upload(_n_light_scene(nlight), device="cpu")
    cfg = rw.RenderSettings(
      gi=NO_GI,
      lighting=rw.settings.Lights(light_grid=grid),
      performance=rw.settings.Performance(traversal="software"),
    )
    with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(8, 8), settings=cfg) as r:
      assert r.features.culling is want, (nlight, grid)


def test_visible_lights_false_keeps_effective_visible_lights_false() -> None:
  """`lighting.visible_lights=False` keeps `effective.visible_lights == False` even when the scene
  has camera-visible area lights, and toggling it at runtime preserves the compiled build key."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.8))
  b.add_instance("plane", material=grey, size=(10.0, 10.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -3.0]])
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.RECT,
      intensity=50.0,
      width=1.0,
      height=1.0,
      xform=np.c_[np.eye(3), [0.0, 0.0, -1.5]],
      visible_in_primary_ray=True,
    )
  )
  gpu = rw.upload(b.build(), device="cpu")
  assert gpu.capabilities.visible_lights is True

  fast_cfg = rw.RenderSettings().replace(rw.FAST).replace(gi=NO_GI, performance=rw.settings.Performance(traversal="software"))
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=fast_cfg) as r:
    assert r.settings.lighting.visible_lights is False
    assert r.features.visible_lights is False
    build = r.context().features

    r.update_settings(**{"lighting.visible_lights": True})
    assert r.features.visible_lights
    assert dataclasses.replace(r.context().features, visible_lights=False) == build

    r.update_settings(**{"lighting.visible_lights": False})
    assert r.features.visible_lights is False
    assert r.context().features == build


def test_multicam_post_passes_batch_uniform_and_fallback_nonuniform(monkeypatch: pytest.MonkeyPatch) -> None:
  """Uniform-resolution multi-camera rigs launch `AutoExposure.meter`, `deferred_display`, and
  `Lut3DPass` once across all cameras (matching per-camera renders bit-for-bit); non-uniform rigs
  fall back cleanly to per-camera launches."""
  gpu = rw.upload(_two_tone_room(), device="cpu")
  cfg = rw.RenderSettings(
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    exposure=rw.settings.Exposure(mode="auto", adaptation="per_frame"),
    grading=rw.settings.Grading(lut="filmic", lut_strength=0.75),
    outputs=rw.Outputs(rgb=rw.settings.ColorOutput()),
    performance=rw.settings.Performance(traversal="software"),
  )
  cam_poses = [
    _look_at((0.0, 0.0, 1.2), (-2.0, 0.0, 1.2)),
    _look_at((0.0, 0.0, 1.2), (2.0, 0.0, 1.2)),
    _look_at((0.0, -0.5, 1.0), (-2.0, 0.3, 1.4)),
    _look_at((0.0, 0.5, 1.0), (2.0, -0.3, 1.4)),
  ]

  # Reference: each camera rendered individually.
  refs = []
  for p in cam_poses:
    with rw.Renderer(gpu, nworld=2, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=cfg) as r1:
      r1.camera_pose.assign(np.broadcast_to(p, (2, 1, 7)).copy())
      rgb_r1 = r1.render().rgb
      assert rgb_r1 is not None
      refs.append(host_copy(rgb_r1)[:, 0].copy())

  # Uniform 4-camera rig: 1 launch per post pass, bit-for-bit identical RGB.
  counts = {"meter": 0, "display": 0, "lut": 0}
  orig_launch = wp.launch
  orig_launch_tiled = wp.launch_tiled

  def spy_launch(kernel, *args, **kwargs):
    if kernel is deferred.deferred_display:
      counts["display"] += 1
    elif kernel is lut_lib._apply_lut_3d_outputs:  # noqa: SLF001
      counts["lut"] += 1
    return orig_launch(kernel, *args, **kwargs)

  def spy_launch_tiled(kernel, *args, **kwargs):
    if kernel is exposure_lib.meter:
      counts["meter"] += 1
    return orig_launch_tiled(kernel, *args, **kwargs)

  monkeypatch.setattr(wp, "launch", spy_launch)
  monkeypatch.setattr(wp, "launch_tiled", spy_launch_tiled)

  cams4 = [rw.CameraSpec(fovy=60.0) for _ in range(4)]
  with rw.Renderer(gpu, nworld=2, cameras=cams4, resolution=(16, 16), settings=cfg) as r4:
    r4.camera_pose.assign(np.broadcast_to(np.stack(cam_poses, axis=0), (2, 4, 7)).copy())
    rgb_r4 = r4.render().rgb
    assert rgb_r4 is not None
    got = host_copy(rgb_r4).copy()
    # Fused 3D LUT inside `deferred_display` eliminates the standalone `_apply_lut_3d_outputs` pass!
    assert counts == {"meter": 1, "display": 1, "lut": 0}
    for ci, ref in enumerate(refs):
      np.testing.assert_array_equal(got[:, ci], ref, err_msg=f"cam {ci} mismatch")

  # Standalone 3D LUT (no deferred display): uniform 4-cam rig launches `Lut3DPass` once.
  cfg_lut_only = cfg.replace({"exposure.mode": "manual"})
  counts = {"meter": 0, "display": 0, "lut": 0}
  with rw.Renderer(gpu, nworld=2, cameras=cams4, resolution=(16, 16), settings=cfg_lut_only) as r4_lut:
    r4_lut.camera_pose.assign(np.broadcast_to(np.stack(cam_poses, axis=0), (2, 4, 7)).copy())
    r4_lut.render()
    assert counts == {"meter": 0, "display": 0, "lut": 1}

  # Non-uniform 2-camera rig: falls back cleanly to 2 launches per post pass (LUT fused in display).
  counts = {"meter": 0, "display": 0, "lut": 0}
  cams_nonuniform = [rw.CameraSpec(fovy=60.0, resolution=(16, 16)), rw.CameraSpec(fovy=60.0, resolution=(24, 12))]
  with rw.Renderer(gpu, nworld=1, cameras=cams_nonuniform, resolution=(16, 16), settings=cfg) as r2:
    r2.camera_pose.assign(np.stack(cam_poses[:2], axis=0)[None, :, :])
    r2.render()
    assert counts == {"meter": 2, "display": 2, "lut": 0}
    cam0_rgb = r2.outputs.cameras[0].rgb
    assert cam0_rgb is not None
    np.testing.assert_array_equal(host_copy(cam0_rgb)[0, 0], refs[0][0])
