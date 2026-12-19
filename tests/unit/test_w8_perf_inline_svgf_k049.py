"""Regression tests for W8-Perf-SVGF-K049:
1. Candidate 1 — Inline SVGF guide-buffer export (`QUALITY + SVGF` on inline `thin_fast_refl`).
2. Candidate 2 — `K049` compact FP16 internal motion buffer (`vec2h` 4 B/px vs `vec2` 8 B/px).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.outputs.render_outputs import Buffers
from raywarp.core.post.temporal.state import TEMPORAL_MOTION16
from raywarp.core.trace.optix import dispatch, wavefront
from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs
from raywarp.settings.outputs import MotionOutput, internal_half_motion


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
  mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
  if mse <= 1e-12:
    return 100.0
  return 10.0 * math.log10((255.0 * 255.0) / mse)


def _opaque_glossy_scene() -> rw.GpuScene:
  b = rw.SceneBuilder()
  floor_m = b.add_material(rw.Material(base_color=(0.45, 0.48, 0.52), specular_roughness=0.55))
  gloss_m = b.add_material(rw.Material(base_color=(0.75, 0.25, 0.18), base_metalness=0.2, specular_roughness=0.18))
  b.add_instance("plane", size=(10.0, 10.0, 0.0), material=floor_m)
  b.add_instance("sphere", xform=np.c_[np.eye(3), [0.0, 0.0, 0.5]], size=(0.5, 0.5, 0.5), material=gloss_m)
  b.add_instance("box", xform=np.c_[np.eye(3), [1.1, 0.2, 0.4]], size=(0.35, 0.35, 0.4), material=floor_m)
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.SPHERE,
      intensity=250.0,
      radius=0.2,
      treat_as_point=True,
      xform=np.c_[np.eye(3), [1.2, -1.8, 2.5]],
    )
  )
  sky = np.full((8, 16, 3), 0.35, dtype=np.float32)
  return rw.upload(b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0)))


def _glass_scene() -> rw.GpuScene:
  b = rw.SceneBuilder()
  floor_m = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.5))
  glass_m = b.add_material(
    rw.Material(base_color=(0.9, 0.95, 1.0), transmission_weight=0.85, specular_roughness=0.05)
  )
  b.add_instance("plane", size=(10.0, 10.0, 0.0), material=floor_m)
  b.add_instance("sphere", xform=np.c_[np.eye(3), [0.0, 0.0, 0.5]], size=(0.5, 0.5, 0.5), material=glass_m)
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.SPHERE,
      intensity=250.0,
      treat_as_point=True,
      xform=np.c_[np.eye(3), [1.2, -1.8, 2.5]],
    )
  )
  return rw.upload(b.build())


def _look_at(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  """Returns a `(1, 1, 7)` Raywarp camera pose `(pos, wxyz)` looking from `eye` toward `target`."""
  e = np.asarray(eye, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  fwd = t - e
  fwd /= np.linalg.norm(fwd)
  up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
  right = np.cross(fwd, up)
  right /= np.linalg.norm(right)
  cam_up = np.cross(right, fwd)
  # Camera local frame: +X right, +Y up, -Z forward.
  r = np.stack([right, cam_up, -fwd], axis=1)
  tr = r[0, 0] + r[1, 1] + r[2, 2]
  if tr > 0.0:
    s = 2.0 * math.sqrt(tr + 1.0)
    qw = 0.25 * s
    qx = (r[2, 1] - r[1, 2]) / s
    qy = (r[0, 2] - r[2, 0]) / s
    qz = (r[1, 0] - r[0, 1]) / s
  else:
    s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
    qw = (r[2, 1] - r[1, 2]) / s
    qx = 0.25 * s
    qy = (r[0, 1] + r[1, 0]) / s
    qz = (r[0, 2] + r[2, 0]) / s
  pose = np.zeros((1, 1, 7), dtype=np.float32)
  pose[0, 0, :3] = e.astype(np.float32)
  pose[0, 0, 3:] = [qw, qx, qy, qz]
  return pose


# ---------------------------------------------------------------------------
# Candidate 1: Inline SVGF Guide-Buffer Export
# ---------------------------------------------------------------------------


def test_launch_params_within_limit_and_svgf_flag_disjoint() -> None:
  """`FastLaunchParams` & `RichLaunchParams` stay <= 7,680 B and `RICH_SVGF` is disjoint."""
  assert thin_fast_programs.fast_params_size() <= 7680
  assert thin_fast_rich_programs.rich_params_size() <= 7680
  assert thin_fast_rich_programs.AUX_PTRS_LEN == 31

  used_rich_bits = {
    thin_fast_rich_programs.RICH_VISIBLE_LIGHTS,
    thin_fast_rich_programs.RICH_TEXTURED,
    thin_fast_rich_programs.RICH_COATED,
    thin_fast_rich_programs.RICH_TAA_MOTION,
    thin_fast_rich_programs.RICH_CENTRED_FIRST,
    thin_fast_rich_programs.RICH_SOFT_SHADOWS,
    thin_fast_rich_programs.RICH_LIGHT_GRID,
    thin_fast_rich_programs.RICH_LIGHT_PANELS,
    thin_fast_rich_programs.RICH_ANISO,
    thin_fast_rich_programs.RICH_LIGHT_CAP,
    thin_fast_rich_programs.RICH_ROLLING_SHUTTER,
    thin_fast_programs.FAST_UNIFORM_MULTICAM,
    thin_fast_programs.FAST_FLEX,
  }
  assert thin_fast_rich_programs.RICH_SVGF not in used_rich_bits
  assert (thin_fast_rich_programs.RICH_SVGF & (thin_fast_rich_programs.RICH_SVGF - 1)) == 0

  # Bound entries distinguish `RICH_SVGF=0` vs `RICH_SVGF=1` so non-SVGF pays 0 regs / 0 ms.
  p0 = thin_fast_rich_programs.RichLaunchParams()
  p1 = thin_fast_rich_programs.RichLaunchParams()
  p1.trace_flags = thin_fast_rich_programs.RICH_SVGF
  assert thin_fast_rich_programs.rich_bound_entries(p0) != thin_fast_rich_programs.rich_bound_entries(p1)


def test_inline_fast_tier_unlocks_opaque_svgf_and_guards_unsupported() -> None:
  """`inline_fast_tier` routes opaque/glossy SVGF to `'rich'`, keeping glass/ray-DoF/RTAO/spp>1
  in Wavefront (`'none'`)."""
  with wp.ScopedDevice("cpu"):
    cam = rw.CameraSpec(fovy=50.0)
    opaque_scene = _opaque_glossy_scene()

    for base in (rw.RenderSettings.quality(), rw.RenderSettings.balanced(), rw.RenderSettings.fast()):
      s = base.replace(**{"post.denoiser": "svgf", "gi.enabled": False, "performance.traversal": "software"})
      with rw.Renderer(opaque_scene, nworld=1, cameras=[cam], resolution=(32, 32), settings=s) as r:
        ctx = r.context()
        tier = dispatch.inline_fast_tier(
          ctx, out_bits=ctx.buffers.layout.bits, has_reflective=True, max_rays_per_caster=2, has_optix_tracer=True
        )
        assert tier == "rich", f"Expected 'rich' for opaque SVGF, got {tier!r}"

    # Ray-traced DoF + SVGF stays in Wavefront.
    s_dof = rw.RenderSettings.quality().replace(
      **{
        "post.denoiser": "svgf",
        "post.dof_mode": "ray",
        "post.dof_aperture": 0.05,
        "gi.enabled": False,
        "performance.traversal": "software",
      }
    )
    with rw.Renderer(opaque_scene, nworld=1, cameras=[cam], resolution=(32, 32), settings=s_dof) as r:
      ctx = r.context()
      assert dispatch.inline_fast_tier(ctx, out_bits=ctx.buffers.layout.bits, has_optix_tracer=True) == "none"

    # RTAO + SVGF stays in Wavefront.
    s_rtao = rw.RenderSettings.quality().replace(
      **{"post.denoiser": "svgf", "lighting.rtao": True, "gi.enabled": False, "performance.traversal": "software"}
    )
    with rw.Renderer(opaque_scene, nworld=1, cameras=[cam], resolution=(32, 32), settings=s_rtao) as r:
      ctx = r.context()
      assert dispatch.inline_fast_tier(ctx, out_bits=ctx.buffers.layout.bits, has_optix_tracer=True) == "none"

    # Translucent / glass + SVGF also qualifies for K030 inline OptiX (`'rich'`).
    glass_scene = _glass_scene()
    s_glass = rw.RenderSettings.quality().replace(
      **{"post.denoiser": "svgf", "gi.enabled": False, "performance.traversal": "software"}
    )
    with rw.Renderer(glass_scene, nworld=1, cameras=[cam], resolution=(32, 32), settings=s_glass) as r:
      ctx = r.context()
      assert dispatch.inline_fast_tier(ctx, out_bits=ctx.buffers.layout.bits, has_optix_tracer=True) == "rich"


def test_active_kernels_skips_wavefront_for_optix_inline_svgf() -> None:
  """Warmup `active_kernels()` for inline OptiX `QUALITY + SVGF` skips Wavefront shade kernels."""
  with wp.ScopedDevice("cpu"):
    cam = rw.CameraSpec(fovy=50.0)
    scene = _opaque_glossy_scene()
    s = rw.RenderSettings.quality().replace(
      **{"post.denoiser": "svgf", "gi.enabled": False, "performance.traversal": "software"}
    )
    with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(32, 32), settings=s) as r:
      ctx = r.context()
      optix_ctx = dataclasses.replace(ctx, features=dataclasses.replace(ctx.features, traversal="optix"))
      kernels = wavefront.active_kernels(optix_ctx, gi=False, culling=False, need_relight=False)
      names = {k.key for k in kernels}
      assert not any("shade_primary" in n for n in names), f"Unexpected Wavefront compile: {names}"
      assert any("write_rich_motion" in n for n in names)


# ---------------------------------------------------------------------------
# Candidate 2: K049 Compact FP16 Internal Motion Buffer
# ---------------------------------------------------------------------------


def test_k049_public_motion_stays_fp32_and_internal_motion_uses_fp16() -> None:
  """Public `outputs.motion` remains FP32 `vec2` and bindable; internal-only TAA/SVGF motion uses
  compact FP16 `vec2h` (50% VRAM)."""
  # Public MotionOutput has no `half` constructor kwarg.
  with pytest.raises(TypeError):
    MotionOutput(half=True)  # type: ignore[call-arg]
  assert MotionOutput().half is False
  assert internal_half_motion().half is True

  with wp.ScopedDevice("cpu"):
    cam = rw.CameraSpec(fovy=50.0)
    scene = _opaque_glossy_scene()

    # 1. Internal-only motion (BALANCED / QUALITY / SVGF without explicit `outputs.motion`).
    s_int = rw.RenderSettings.balanced().replace(**{"gi.enabled": False, "performance.traversal": "software"})
    assert s_int.outputs.motion is None
    written_int = s_int.written_outputs()
    assert written_int.motion is not None and written_int.motion.half is True
    assert "motion" not in Buffers.bindable(written_int)

    with rw.Renderer(scene, nworld=2, cameras=[cam], resolution=(32, 32), settings=s_int) as r:
      assert r._buffers.motion is not None  # noqa: SLF001
      assert wp.types.types_equal(r._buffers.motion.dtype, wp.vec2h)  # noqa: SLF001
      assert r._buffers.motion.capacity == 2 * 32 * 32 * 4  # noqa: SLF001 (4 B/px vs 8 B/px!)
      assert r._history is not None and r._history.motion_half is True  # noqa: SLF001
      r.camera_pose.assign(np.repeat(_look_at((0.0, -2.5, 1.0), (0.0, 0.0, 0.4)), 2, axis=0))
      r.render()
      assert (r._history.struct.flags & TEMPORAL_MOTION16) != 0  # noqa: SLF001

    # 2. Explicit public `outputs.motion` stays FP32 `vec2` and bindable.
    s_pub = rw.RenderSettings.balanced().replace(
      outputs=rw.Outputs.of("rgb", "motion"),
      **{"gi.enabled": False, "performance.traversal": "software"},
    )
    written_pub = s_pub.written_outputs()
    assert written_pub.motion is not None and written_pub.motion.half is False
    assert "motion" in Buffers.bindable(written_pub)

    mv_bound = wp.zeros((2, 1, 32, 32), dtype=wp.vec2, device="cpu")
    with rw.Renderer(
      scene, nworld=2, cameras=[cam], resolution=(32, 32), settings=s_pub, output_arrays={"motion": mv_bound}
    ) as r_pub:
      assert r_pub.outputs.motion is not None
      assert wp.types.types_equal(r_pub.outputs.motion.dtype, wp.vec2)
      assert r_pub.outputs.motion.ptr == mv_bound.ptr
      assert r_pub._history is not None and r_pub._history.motion_half is False  # noqa: SLF001
      r_pub.camera_pose.assign(np.repeat(_look_at((0.0, -2.5, 1.0), (0.0, 0.0, 0.4)), 2, axis=0))
      r_pub.render()
      assert (r_pub._history.struct.flags & TEMPORAL_MOTION16) == 0  # noqa: SLF001


def test_k049_fp16_internal_motion_parity_taa_and_svgf() -> None:
  """Moving-camera TAA and SVGF with internal FP16 motion match explicit FP32 motion at >= 55 dB."""
  with wp.ScopedDevice("cpu"):
    cam = rw.CameraSpec(fovy=50.0)
    scene = _opaque_glossy_scene()
    poses = [_look_at((0.08 * k, -2.5 + 0.05 * k, 1.0), (0.0, 0.0, 0.4)) for k in range(5)]

    for extra_name, extra in (
      ("taa", {"aa.mode": "taa", "post.denoiser": "off"}),
      ("svgf", {"aa.mode": "taa", "post.denoiser": "svgf"}),
    ):
      s_fp16 = rw.RenderSettings.balanced().replace(
        **{
          **extra,
          "gi.enabled": False,
          "exposure.mode": "manual",
          "exposure.ev100": 0.0,
          "performance.traversal": "software",
        }
      )
      s_fp32 = s_fp16.replace(outputs=rw.Outputs.of("rgb", "motion"))

      with (
        rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(64, 48), settings=s_fp16) as r16,
        rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(64, 48), settings=s_fp32) as r32,
      ):
        for p in poses:
          r16.camera_pose.assign(p)
          r32.camera_pose.assign(p)
          r16.render(seed=123)
          r32.render(seed=123)
        im16 = r16.outputs.rgb.numpy()[0, 0, ..., :3]  # type: ignore[union-attr]
        im32 = r32.outputs.rgb.numpy()[0, 0, ..., :3]  # type: ignore[union-attr]
        mv32 = r32.outputs.motion.numpy()[0, 0]  # type: ignore[union-attr]
        assert float(im16.mean()) > 20.0, f"{extra_name}: rendered image too dark ({im16.mean():.2f})"
        assert float(np.abs(mv32).max()) > 0.5, f"{extra_name}: expected nonzero motion, got {np.abs(mv32).max()}"
        psnr = _psnr(im16, im32)
        assert psnr >= 55.0, f"{extra_name}: FP16 internal motion vs FP32 PSNR={psnr:.2f} dB < 55 dB"
