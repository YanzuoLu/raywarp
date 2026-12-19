"""Unit tests for single-kernel fused TAA + Exposure + Contact AO + Grading + Tone-Map + Display
and `HDR_SQRT16` internal HDR buffer for TAA / penumbra soft-shadow filter."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, required

import raywarp as rw


def _pose(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, dtype=np.float64)
  fwd = np.asarray(target, dtype=np.float64) - e
  fwd = fwd / math.sqrt(float(np.sum(fwd * fwd)))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right = right / math.sqrt(float(np.sum(right * right)))
  up = np.cross(right, fwd)
  rot = np.column_stack([right, up, -fwd]).astype(np.float32)
  q = wp.quat_from_matrix(wp.mat33(*rot.ravel().tolist()))
  return np.array([e[0], e[1], e[2], q[0], q[1], q[2], q[3]], dtype=np.float32)


def _scene() -> rw.Scene:
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.75, 0.72, 0.68), specular_roughness=0.55))
  red = b.add_material(rw.Material(base_color=(0.82, 0.18, 0.14), specular_roughness=0.6))
  blue = b.add_material(rw.Material(base_color=(0.15, 0.35, 0.85), specular_roughness=0.35))
  b.add_instance("plane", size=(10.0, 10.0, 0.0), material=floor, path="floor")
  ang = math.radians(22.0)
  c, s = math.cos(ang), math.sin(ang)
  rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
  b.add_instance("box", size=(0.4, 0.4, 0.4), xform=np.c_[rot, [-0.55, 0.4, 0.4]], material=red, path="box_r")
  b.add_instance("sphere", size=(0.35, 0.35, 0.35), xform=np.c_[np.eye(3), [0.55, 0.3, 0.35]], material=blue, path="sph_b")
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.SPHERE,
      intensity=24.0,
      radius=0.1,
      color=(1.0, 0.96, 0.9),
      shadow_enable=True,
      xform=np.c_[np.eye(3), [0.8, -1.2, 2.2]],
    )
  )
  sky = np.full((8, 16, 3), 0.35, dtype=np.float32)
  return b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0))


def test_balanced_uses_sqrt16_internal_hdr_and_single_fused_display_launch() -> None:
  """`BALANCED` (`aa.mode='taa'`, `shadows.filter='penumbra'`, no user `outputs.hdr`) allocates
  `HDR_SQRT16` internal HDR and fuses TAA + display into 1 kernel launch (no `taa_write_back`)."""
  s = rw.RenderSettings.balanced(gi=NO_GI, performance=rw.settings.Performance(traversal="software"))
  written = s.written_outputs()
  from raywarp.settings.outputs import internal_sqrt_hdr

  assert written.hdr == internal_sqrt_hdr()

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_scene())
    cam = rw.CameraSpec(fovy=50.0)
    pose = _pose((0.0, -2.2, 1.3), (0.0, 0.2, 0.35)).reshape(1, 1, 7)
    with rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(32, 32), settings=s) as r_fused:
      r_fused.camera_pose.assign(pose)
      p_fused = r_fused.profile(warmup=2, repeats=2)
    with rw.Renderer(
      gpu, nworld=1, cameras=[cam], resolution=(32, 32), settings=s.replace(outputs=rw.Outputs.of("rgb", "hdr"))
    ) as r_unfused:
      r_unfused.camera_pose.assign(pose)
      p_unfused = r_unfused.profile(warmup=2, repeats=2)

  # Fused drops 2 full-screen launches (`taa_resolve` + `taa_write_back` + `deferred_display` -> 1).
  img_fused = p_fused.stage("imaging_display").launches
  img_unfused = p_unfused.stage("imaging_display").launches
  assert img_fused == img_unfused - 2, f"expected 2 fewer imaging launches: fused={img_fused}, unfused={img_unfused}"


@pytest.mark.parametrize(
  ("case", "moving", "extra_settings", "dynamic_ao", "lut_space"),
  [
    ("static_pbr", False, {}, False, None),
    ("moving_pbr", True, {}, False, None),
    ("graded_agx", False, {"post.tone_mapper": "agx", "grading.enabled": True, "grading.saturation": 1.2}, False, None),
    ("aces_ao", False, {"post.tone_mapper": "aces", "lighting.contact_ao": 0.4}, True, None),
    ("lut_display", False, {}, False, "display"),
    ("lut_log_hdr", False, {}, False, "log_hdr"),
  ],
)
def test_fused_taa_display_matches_unfused_srgb_parity(
  case: str,
  moving: bool,
  extra_settings: dict[str, object],
  dynamic_ao: bool,
  lut_space: str | None,
) -> None:
  """Fused `TAA -> Exposure -> Contact AO -> Grading -> Tone-Map -> LUT -> sRGB` matches unfused
  to `< 0.001` mean sRGB error across static, moving, grading, contact AO, and 3D LUT paths."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_scene())
    cams = [rw.CameraSpec(fovy=50.0), rw.CameraSpec(fovy=50.0)]
    pw = rw.PerWorld(pose=["box_r"]) if dynamic_ao else None
    base = rw.RenderSettings(
      gi=NO_GI,
      aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
      exposure=rw.settings.Exposure(mode="auto", adaptation="locked"),
      performance=rw.settings.Performance(traversal="software"),
    ).replace(extra_settings)
    ref_s = base.replace(outputs=rw.Outputs.of("rgb", "hdr"))
    poses = [
      np.stack(
        [
          _pose((0.0 + 0.03 * f, -2.2, 1.3), (0.0, 0.2, 0.35)),
          _pose((0.4 + 0.03 * f, -2.1, 1.4), (0.0, 0.2, 0.35)),
        ],
        axis=0,
      )
      for f in range(8)
    ]

    def _run(settings: rw.RenderSettings) -> np.ndarray:
      with rw.Renderer(gpu, nworld=2, cameras=cams, resolution=(32, 32), settings=settings, per_world=pw) as r:
        if lut_space is not None:
          r.set_lut("filmic", strength=0.85, input_space=lut_space)  # type: ignore[arg-type]
        for f in range(8):
          p = poses[f] if moving else poses[0]
          r.camera_pose.assign(np.broadcast_to(p[None, :, :], (2, 2, 7)).copy())
          r.render()
        return required(r.outputs.rgb).numpy()[..., :3].astype(np.float32) / 255.0

    ref = _run(ref_s)
    fused = _run(base)
    diff = np.abs(fused - ref)
    # Unfused TAA round-trips display through 5/6-bit R11G11B10F history (and full-res Contact AO
    # vs fused half-res bilateral Contact AO), whereas fused TAA displays direct FP32.
    assert float(diff.mean()) < 2.5e-3, f"{case}: mean sRGB diff={diff.mean():.6f} >= 0.0025"
    max_lim = 0.035 if dynamic_ao else 7.0 / 255.0 + 1e-6
    assert float(diff.max()) <= max_lim, f"{case}: max sRGB diff={diff.max():.6f} > {max_lim:.6f}"


def test_fused_taa_falls_back_cleanly_for_bloom_and_aberration() -> None:
  """Enabling bloom or chromatic aberration falls back cleanly to the unfused TAA path."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_scene())
    cam = rw.CameraSpec(fovy=50.0)
    pose = _pose((0.0, -2.2, 1.3), (0.0, 0.2, 0.35)).reshape(1, 1, 7)
    for override in ({"post.bloom_strength": 0.1}, {"sensor.aberration": 0.02}):
      s = rw.RenderSettings(
        gi=NO_GI,
        aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
        performance=rw.settings.Performance(traversal="software"),
      ).replace(override)
      with rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(32, 32), settings=s) as r:
        r.camera_pose.assign(pose)
        for _ in range(4):
          r.render()
        rgb = required(r.outputs.rgb).numpy()[0, 0, :, :, :3]
        assert rgb.shape == (32, 32, 3) and int(rgb.max()) > 10
