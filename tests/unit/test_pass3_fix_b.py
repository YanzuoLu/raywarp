"""Targeted regression tests for Pass-3 Fix B:
- Renderer live `grading.*` scalar updates (manual+HDR & locked auto-exposure) and `rgb.alpha`
  `skip_display`
- Wavefront & dispatch routing/cache/queue fixes (`light.cast_shadow`, `light_cap`, 1-spp
  `sun_disc`, `sss_mask` reuse & weight tracking, `refl_mult` sizing, `shadows.enabled=False`
  reflection sun visibility)
- Nested-dielectric `exit_solid_coverage` internal Fresnel against `n_out`
- `pick_pixel` pinhole accuracy under ray DoF
- Auto-exposure highlight protection, dark/night compression, and bright-snow skewness compensation
- Alpha-transparent `AlphaMode.BLEND` fence AOV pass-through vs solid-glass AOV preservation
- P2 dead-weight cleanup & `THIN_TINTED_SHADOWS` bit reservation
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, required

import raywarp as rw
from raywarp.core.kernels import layer
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.structs import WANT_RGB, Lens
from raywarp.core.kernels.wf_common import WavefrontGeo
from raywarp.core.post.exposure import auto as exposure_lib
from raywarp.core.post.exposure import source as exposure_source
from raywarp.core.trace.optix import dispatch as optix_dispatch
from raywarp.core.trace.optix.thin_fast_software import sw_fast_mode
from raywarp.scene.model.types import AlphaMode, Slot, TextureRef


def _cam_pose(pos: tuple[float, float, float] = (0.0, 0.0, 2.0)) -> np.ndarray:
  """Camera at `pos` looking along -Z (identity quaternion [0, 0, 0, 1] in xyzw)."""
  return np.array([[[pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32)


def _colored_card_scene(*, color: tuple[float, float, float] = (0.9, 0.2, 0.1)) -> rw.Scene:
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=color, specular_roughness=0.8))
  b.add_instance("box", material=mat, size=(5.0, 5.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_light(
    rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=20.0, xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]])
  )
  return b.build()


# ---------------------------------------------------------------------------
# 1. Renderer live grading.* scalar updates (P0-4) & rgb.alpha skip_display (P1-10)
# ---------------------------------------------------------------------------


def test_live_grading_update_with_manual_hdr_and_locked_auto_exposure() -> None:
  """Live `update_settings` enabling/changing `grading.*` must affect rendered pixels under both
  `Outputs.of('rgb', 'hdr')` manual exposure (where 'hdr' is already written) and locked
  auto-exposure (where `_exposure_locked` previously short-circuited `_run_imaging`)."""
  gpu = rw.upload(_colored_card_scene(color=(0.95, 0.15, 0.10)), device="cpu")

  # Case A: Manual exposure + explicit ("rgb", "hdr"), grading initially off.
  cfg_manual = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    exposure=rw.settings.Exposure(mode="manual", ev100=2.0),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg_manual) as r:
    r.camera_pose.assign(_cam_pose())
    rgb0 = required(r.render().rgb).numpy()[0, 0, 8, 8, :3].astype(np.int32)
    assert int(rgb0[0]) - int(rgb0[2]) > 40, f"expected red card, got {rgb0}"

    # Turn grading on & desaturate; must build `_imaging` and apply grading!
    r.update_settings(**{"grading.enabled": True, "grading.saturation": 0.0})
    rgb1 = required(r.render().rgb).numpy()[0, 0, 8, 8, :3].astype(np.int32)
    assert abs(int(rgb1[0]) - int(rgb1[2])) <= 2, f"expected grayscale after saturation=0, got {rgb1}"

    # Live in-place scalar edit while grading stays on (0.0 -> 1.0) must also take effect.
    r.update_settings(**{"grading.saturation": 1.0})
    rgb2 = required(r.render().rgb).numpy()[0, 0, 8, 8, :3].astype(np.int32)
    assert int(rgb2[0]) - int(rgb2[2]) > 40, f"expected red restored at saturation=1, got {rgb2}"

  # Case B: Locked auto-exposure (locks on frame 0 with skip_display=2), then live grading update.
  cfg_auto = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    exposure=rw.settings.Exposure(mode="auto", adaptation="locked"),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg_auto) as r:
    r.camera_pose.assign(_cam_pose())
    rgb0 = required(r.render().rgb).numpy()[0, 0, 8, 8, :3].astype(np.int32)
    assert r._exposure_locked is True  # noqa: SLF001
    assert r._params.skip_display == 2  # noqa: SLF001
    assert int(rgb0[0]) - int(rgb0[2]) > 40

    r.update_settings(**{"grading.enabled": True, "grading.saturation": 0.0})
    assert not r._exposure_locked  # noqa: SLF001
    assert r._params.skip_display == 1  # noqa: SLF001
    rgb1 = required(r.render().rgb).numpy()[0, 0, 8, 8, :3].astype(np.int32)
    assert abs(int(rgb1[0]) - int(rgb1[2])) <= 2, f"locked auto-exposure dropped grading edit: {rgb1}"


def test_rgb_alpha_deferred_uses_skip_display_1_and_preserves_coverage() -> None:
  """`rgb.alpha=True` with deferred display sets `skip_display == 1` (no wasted inline tonemap)
  while preserving exact foreground/background coverage alpha."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.8, 0.2, 0.2), specular_roughness=0.8))
  b.add_instance("box", material=mat, size=(0.3, 0.3, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=20.0, xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
  gpu = rw.upload(b.build(), device="cpu")

  cfg = rw.RenderSettings(
    outputs=rw.Outputs(rgb=rw.settings.ColorOutput(alpha=True)),
    exposure=rw.settings.Exposure(mode="auto", adaptation="per_frame"),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False, background=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(_cam_pose())
    assert r._unlocked_skip_display() == 1  # noqa: SLF001
    assert r._params.skip_display == 1  # noqa: SLF001
    rgba = required(r.render().rgb).numpy()[0, 0]
    assert int(rgba[8, 8, 3]) == 255
    assert int(rgba[0, 0, 3]) == 0


# ---------------------------------------------------------------------------
# 2. Wavefront & dispatch routing/cache/queue/shadow-toggle fixes (P0-5, P1-6, P1-8, P1-4)
# ---------------------------------------------------------------------------


def test_bound_light_cast_shadow_is_conservative_and_cached(monkeypatch: pytest.MonkeyPatch) -> None:
  """When `light.cast_shadow` is bound, `_count_casters_raw` conservatively returns `nlight`
  (preventing forever-cached 0 casters when toggled at runtime) and `_cached_static_scene_caps`
  caches without repeated D2H `host_copy` syncs."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.8))
  b.add_instance("box", material=mat, size=(4.0, 4.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_instance("box", material=mat, size=(0.25, 0.25, 0.25), xform=np.c_[np.eye(3), [0.0, 0.0, 0.6]])
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.DISTANT,
      intensity=20.0,
      shadow_enable=False,
      xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]],
    )
  )
  gpu = rw.upload(b.build(), device="cpu")
  # Simulate a mutable bound `light.cast_shadow` slot starting at False.
  cast_arr = wp.array([[False]], dtype=bool, device="cpu")
  orig_slots = gpu.binding.slots

  def _bound_slots(sim: None) -> dict[str, object]:
    d = dict(orig_slots(sim))
    d["light.cast_shadow"] = cast_arr
    return d

  monkeypatch.setattr(gpu.binding, "slots", _bound_slots)

  cfg = rw.RenderSettings(
    exposure=rw.settings.Exposure(mode="manual", ev100=2.0),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r:
    ctx = r.context()
    assert optix_dispatch._count_casters_raw(ctx) == 1  # noqa: SLF001

    calls = 0
    orig_static = optix_dispatch._static_scene_caps  # noqa: SLF001

    def _spy(c):
      nonlocal calls
      calls += 1
      return orig_static(c)

    monkeypatch.setattr(optix_dispatch, "_static_scene_caps", _spy)
    optix_dispatch._STATIC_CAPS_CACHE.pop(id(ctx.scene), None)  # noqa: SLF001
    c1 = optix_dispatch._cached_static_scene_caps(ctx)  # noqa: SLF001
    c2 = optix_dispatch._cached_static_scene_caps(ctx)  # noqa: SLF001
    assert c1.n_casters == 1 and c2.n_casters == 1
    assert calls == 1, f"expected 1 cached static-caps build, got {calls}"


def test_dispatch_routing_light_cap_and_1spp_sun_disc() -> None:
  """`inline_fast_tier` routes active `light_cap < nlight` to `"rich"`, while 1-spp `sun_disc`
  stays `"fast"` (OptiX) / `"core"` (software) instead of needlessly routing to soft shadows."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6), specular_roughness=0.9))
  b.add_instance("box", material=mat, size=(4.0, 4.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  for i in range(4):
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.DISTANT,
        intensity=5.0,
        angle=0.1,
        xform=np.c_[np.eye(3), [float(i), 0.0, 3.0]],
      )
    )
  gpu = rw.upload(b.build(), device="cpu")
  cfg = rw.RenderSettings(
    exposure=rw.settings.Exposure(mode="manual", ev100=2.0),
    gi=NO_GI,
    reflections=rw.settings.Reflections(enabled=False),
    environment=rw.settings.Environment(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r:
    ctx = r.context()
    out_bits = ctx.buffers.layout.bits

    # 1-spp sun_disc with no light_cap: stays on lean fast/core tier.
    eff_sun1 = dataclasses.replace(
      ctx.effective,
      sun_disc=True,
      shadow_samples=1,
      light_cap=0,
      area_lights=False,
      culling=False,
      glossy=0,
      specular_weight=False,
      diffuse_roughness=False,
      light_panels=False,
      textures=False,
      vertex_colors=False,
      alpha_cutout=False,
      opacity_map=False,
      transparency=False,
      transmissive=False,
      refraction=False,
      glass_shapes=False,
      translucent_shadows=False,
      tinted_shadows=False,
    )
    ctx_sun1 = dataclasses.replace(ctx, effective=eff_sun1)
    assert optix_dispatch.inline_fast_tier(ctx_sun1, out_bits=out_bits, has_optix_tracer=True) == "fast"
    mode, _, _ = sw_fast_mode(ctx_sun1, has_reflective=False, out_bits=out_bits)
    assert mode == "core"

    # Active light_cap < nlight (2 < 4) must route OptiX inline tier to "rich"!
    ctx_cap = dataclasses.replace(ctx, effective=dataclasses.replace(eff_sun1, light_cap=2))
    assert optix_dispatch.inline_fast_tier(ctx_cap, out_bits=out_bits, has_optix_tracer=True) == "rich"


def test_wavefront_sss_mask_reuse_weight_tracking_and_refl_mult() -> None:
  """`WavefrontRenderer` keeps `_sss_mask_buf` persistently allocated across SSS toggles, updates
  cached `subsurface_weight` on in-place changes, and sizes `refl_mult` safely for multi-layer
  glass."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.8, 0.5, 0.4), specular_roughness=0.5))
  b.add_instance("box", material=mat, size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=20.0, xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
  gpu = rw.upload(b.build(), device="cpu")
  gpu.derive_inputs.subsurface_weight[0] = 0.5
  cfg = rw.RenderSettings(
    exposure=rw.settings.Exposure(mode="manual", ev100=2.0),
    post=rw.settings.Post(sss_strength=0.5),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  from raywarp.core.trace.software_backend import SoftwareBackend

  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(_cam_pose())
    r.render()
    assert isinstance(r._backend, SoftwareBackend)
    wf = r._backend._wavefront  # noqa: SLF001
    assert wf is not None and wf.sss_mask is not None
    ptr0 = wf.sss_mask.ptr
    assert int(wf.sss_mask.numpy()[0].max()) > 0

    # Mutate subsurface_weight to 0 in place: mask must reflect 0 on next render!
    gpu.derive_inputs.subsurface_weight[0] = 0.0
    r.render()
    assert int(wf.sss_mask.numpy()[0].max()) == 0

    # Toggle SSS off then back on: persistent buffer pointer is reused cleanly.
    r.update_settings(**{"post.sss_strength": 0.0})
    r.render()
    assert wf.sss_mask is None
    assert wf._sss_mask_buf is not None  # noqa: SLF001
    gpu.derive_inputs.subsurface_weight[0] = 0.8
    r.update_settings(**{"post.sss_strength": 0.5})
    r.render()
    assert wf.sss_mask is not None and wf.sss_mask.ptr == ptr0
    assert int(wf.sss_mask.numpy()[0].max()) > 0

  # Multi-layer clearcoated glass: ReflectQueue must hold >= 2 * max_layers per sample.
  b2 = rw.SceneBuilder()
  gmat = b2.add_material(
    rw.Material(
      base_color=(1.0, 1.0, 1.0),
      specular_roughness=0.05,
      transmission_weight=0.9,
      coat_weight=0.8,
      coat_roughness=0.05,
    )
  )
  for k in range(3):
    b2.add_instance("box", material=gmat, size=(2.0, 2.0, 0.02), xform=np.c_[np.eye(3), [0.0, 0.0, -0.2 * k]])
  b2.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=20.0, xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
  gpu2 = rw.upload(b2.build(), device="cpu")
  cfg2 = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "direct"),  # forces Wavefront path
    exposure=rw.settings.Exposure(mode="manual", ev100=2.0),
    transparency=rw.settings.Transparency(enabled=True, max_layers=4),
    reflections=rw.settings.Reflections(enabled=True),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu2, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg2) as r2:
    r2.camera_pose.assign(_cam_pose())
    r2.render()
    assert isinstance(r2._backend, SoftwareBackend)
    wf2 = r2._backend._wavefront  # noqa: SLF001
    assert wf2 is not None
    # 16x16 = 256 samples, clearcoat (2) * max_layers (4) = 8x -> capacity >= 256 * 8 = 2048.
    assert wf2.scratch.reflect_queue.capacity >= 256 * 8


def test_reflection_directional_light_not_attenuated_when_shadows_disabled() -> None:
  """With `shadows.enabled=False`, directional sun light at a reflection hit must NOT be
  attenuated by GI `sun_visibility` (Audit A P1-4)."""
  b = rw.SceneBuilder()
  mirror = b.add_material(rw.Material(base_color=(0.95, 0.95, 0.95), base_metalness=1.0, specular_roughness=0.02))
  wall = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  # Floor mirror at z=0, overhead occluder at z=2.5 blocking sun onto wall at y=2.0.
  b.add_instance("box", material=mirror, size=(4.0, 4.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_instance("box", material=wall, size=(4.0, 0.1, 2.0), xform=np.c_[np.eye(3), [0.0, 2.0, 1.0]])
  b.add_instance("box", material=wall, size=(4.0, 4.0, 0.1), xform=np.c_[np.eye(3), [0.0, 2.0, 2.5]])
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.DISTANT,
      intensity=15.0,
      shadow_enable=True,
      xform=np.c_[np.eye(3), [0.0, 0.0, 5.0]],
    )
  )
  gpu = rw.upload(b.build(), device="cpu")
  angle = -math.atan2(0.6, 0.8)
  pose = np.array([[[0.0, -1.5, 1.0, math.sin(angle / 2.0), 0.0, 0.0, math.cos(angle / 2.0)]]], dtype=np.float32)

  base = {
    "outputs": rw.Outputs.of("rgb", "hdr", "direct"),
    "exposure": rw.settings.Exposure(mode="manual", ev100=1.0),
    "shadows": rw.settings.Shadows(enabled=False),
    "reflections": rw.settings.Reflections(enabled=True, shadows="off"),
    "environment": rw.settings.Environment(enabled=False),
    "performance": rw.settings.Performance(traversal="software"),
  }
  with rw.Renderer(
    gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(16, 16), settings=rw.RenderSettings(gi=NO_GI, **base)
  ) as r_nogi:
    r_nogi.camera_pose.assign(pose)
    hdr_nogi = required(r_nogi.render().hdr).numpy()[0, 0]

  with rw.Renderer(
    gpu,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=50.0)],
    resolution=(16, 16),
    settings=rw.RenderSettings(gi=rw.settings.GI(enabled=True, spacing=0.6, rays=16), **base),
  ) as r_gi:
    r_gi.camera_pose.assign(pose)
    hdr_gi = required(r_gi.render().hdr).numpy()[0, 0]

  # With shadows disabled, GI can only ADD bounce light; it must never DARKEN reflected direct sun!
  assert float(hdr_gi.mean()) >= float(hdr_nogi.mean()) * 0.98


# ---------------------------------------------------------------------------
# 3. Nested-dielectric Fresnel (P1-9) & pick_pixel DoF (P1-11)
# ---------------------------------------------------------------------------


def test_exit_solid_coverage_nested_dielectric_fresnel_against_n_out() -> None:
  """`layer.exit_solid_coverage` computes internal Schlick Fresnel & critical angle against `n_out`
  (not air `1.0`) for nested dielectrics such as glass (`1.5`) submerged in water (`1.333`)."""

  @wp.kernel(module="unique", enable_backward=False)
  def _eval_exit(
    geo: WavefrontGeo,
    rough: wp.array2d[wp.float32],
    optics: wp.array2d[wp.vec4],
    dirs: wp.array1d[wp.vec3],
    n_outs: wp.array1d[wp.float32],
    out_refl: wp.array1d[wp.float32],
  ):
    i = wp.tid()
    c = layer.exit_solid_coverage(geo, rough, optics, 0, 0, 0, wp.vec3(0.0, 0.0, 1.0), dirs[i], n_outs[i])
    out_refl[i] = c.reflected

  dev = wp.get_device("cpu")
  geo = WavefrontGeo()
  geo.color_rule = 0
  geo.instance_material = wp.zeros((1, 1), dtype=int, device=dev)
  geo.instance_color = wp.array([[wp.vec4(1.0, 1.0, 1.0, 0.0)]], dtype=wp.vec4, device=dev)
  geo.material_base_color = wp.array([[wp.vec4(1.0, 1.0, 1.0, 0.0)]], dtype=wp.vec4, device=dev)
  rough = wp.zeros((1, 1), dtype=wp.float32, device=dev)
  optics = wp.zeros((1, 4), dtype=wp.vec4, device=dev)
  # ROW_MEDIUM = 0, MEDIUM_IOR = 3 -> glass IOR = 1.5
  opt_np = np.zeros((1, 4, 4), dtype=np.float32)
  opt_np[0, 0, 3] = 1.5
  optics.assign(opt_np)

  # Test 0 deg against air vs water, and 50 deg (TIR vs air, transmits into water).
  th50 = math.radians(50.0)
  d0 = wp.vec3(0.0, 0.0, 1.0)
  d50 = wp.vec3(math.sin(th50), 0.0, math.cos(th50))
  dirs = wp.array([d0, d0, d50, d50], dtype=wp.vec3, device=dev)
  n_outs = wp.array([1.0, 1.333, 1.0, 1.333], dtype=wp.float32, device=dev)
  out_refl = wp.zeros(4, dtype=wp.float32, device=dev)

  wp.launch(_eval_exit, dim=4, inputs=[geo, rough, optics, dirs, n_outs], outputs=[out_refl], device=dev)
  r_air0, r_wat0, r_air50, r_wat50 = out_refl.numpy().tolist()

  assert r_air0 == pytest.approx(((1.5 - 1.0) / (1.5 + 1.0)) ** 2, rel=1e-4)
  assert r_wat0 == pytest.approx(((1.5 - 1.333) / (1.5 + 1.333)) ** 2, rel=1e-4)
  assert r_air50 == pytest.approx(1.0, abs=1e-5)  # 50 deg > 41.8 deg glass-air critical angle (TIR)
  assert r_wat50 < 0.25  # 50 deg < 62.7 deg glass-water critical angle (no TIR!)


def test_pick_pixel_ignores_ray_dof_aperture() -> None:
  """`Renderer.pick_pixel` shoots exact center pinhole rays even when ray DoF is enabled."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.8))
  # Narrow pole at origin so any thin-lens aperture jitter misses it or shifts hit distance.
  b.add_instance("box", material=mat, size=(0.04, 0.04, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_instance("box", material=mat, size=(5.0, 5.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -3.0]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=10.0, xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
  gpu = rw.upload(b.build(), device="cpu")

  base = {
    "exposure": rw.settings.Exposure(mode="manual", ev100=1.0),
    "gi": NO_GI,
    "environment": rw.settings.Environment(enabled=False),
    "performance": rw.settings.Performance(traversal="software"),
  }
  cfg_pinhole = rw.RenderSettings(**base)
  cfg_dof = rw.RenderSettings(
    post=rw.settings.Post(dof_mode="ray", dof_aperture=0.5, dof_focus_distance=5.0),
    **base,
  )
  with (
    rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(33, 33), settings=cfg_pinhole) as rp,
    rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(33, 33), settings=cfg_dof) as rd,
  ):
    rp.camera_pose.assign(_cam_pose())
    rd.camera_pose.assign(_cam_pose())
    rp.render()
    rd.render()
    ref = rp.pick_pixel(16, 16)
    got = rd.pick_pixel(16, 16)
    assert bool(ref.hit.numpy()[0]) and bool(got.hit.numpy()[0])
    assert int(got.instance_id.numpy()[0]) == int(ref.instance_id.numpy()[0]) == 0
    assert float(got.dist.numpy()[0]) == pytest.approx(float(ref.dist.numpy()[0]), abs=1e-5)
    np.testing.assert_allclose(got.position.numpy()[0], ref.position.numpy()[0], atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Auto-exposure: dark-velvet+bright-subject, night, and bright-snow stability (Visual P0-7)
# ---------------------------------------------------------------------------


def _meter_synthetic(hdr_np: np.ndarray, *, settings: rw.settings.Exposure | None = None) -> float:
  """Runs `AutoExposure` on a synthetic `(H, W, 3)` linear HDR image and returns its metered EV."""
  dev = wp.get_device("cpu")
  h, w, _ = hdr_np.shape
  hdr = wp.array(hdr_np.reshape(1, h * w, 3).astype(np.float32), dtype=wp.vec3, device=dev)
  lens = Lens()
  lens.projection = 0
  lens.sensorsize = wp.vec2(0.0, 0.0)
  lens.znear = 0.01
  lens.zfar = 100.0
  lens.exposure = 1.0
  lens.adr = 0
  lens.wants = WANT_RGB
  lens.scale = 1
  lens.aperture_radius = 0.0
  lens.focus_distance = 1.0
  lens.rolling_shutter = 0.0

  src = exposure_source.Source()
  src.kind = exposure_source.HDR
  src.hdr = hdr
  src.hdr16 = wp.zeros((1, 1), dtype=wp.vec3h, device=dev)
  src.exposure = wp.ones(1, dtype=float, device=dev)
  src.lens = wp.array([lens], dtype=Lens, device=dev)
  src.worlds = wp.zeros(0, dtype=int, device=dev)

  ae = exposure_lib.AutoExposure(dev, 1, 1)
  ae.configure(settings or rw.settings.Exposure(mode="auto", adaptation="per_frame"))
  ae.run(src, [(w, h)], 1)
  return float(ae.ev.numpy()[0, 0])


def test_auto_exposure_dark_velvet_night_and_snow_stability() -> None:
  """Auto-exposure protects highlights on dark-velvet+bright-subject frames, preserves night mood
  via smooth low-light compression, and prevents bright snow from turning gloomy grey."""
  # 1. Dark velvet (75% at L=0.015) + bright watch bezel (15% at L=0.50) + speculars (10% at L=2.0).
  velvet = np.full((64, 64, 3), 0.015, dtype=np.float32)
  velvet[:10, :62] = 0.50  # ~15% bright watch metal
  velvet[10:16, :64] = 2.0  # ~9.4% bright specular highlights
  ev_velvet = _meter_synthetic(velvet)
  # Old unclamped meter boosted +2.5..3 EV (ev <= -2.5), blowing bezel to > 3.0.
  assert ev_velvet > -1.0, f"dark velvet over-boosted watch: ev={ev_velvet:.3f}"
  assert 0.50 * (2.0 ** -ev_velvet) < 1.2

  # Scale-invariant high-EV dark background + bright subject (physical SI units: 10 vs 300 nits).
  phys_velvet = np.full((64, 64, 3), 10.0, dtype=np.float32)
  phys_velvet[:16, :48] = 300.0  # 18.75% bright metallic subject
  ev_phys = _meter_synthetic(phys_velvet)
  # Unweighted [10%, 90%] mean is ~89% at 10 nits + 11% at 300 nits -> raw EV ~ 6.35.
  # Skew + highlight protection raises EV to ~7.19 so the 300-nit subject lands near _WHITE (2.0).
  raw_phys_ev = (0.890625 * math.log2(10.0 * 8.0) + 0.109375 * math.log2(300.0 * 8.0)) - math.log2(0.18 / 0.125)
  assert ev_phys > raw_phys_ev + 0.7, f"expected skew+highlight protection: {ev_phys:.3f} vs {raw_phys_ev:.3f}"
  assert 300.0 * (2.0 ** -ev_phys) < 2.2

  # 2. Night scenes: smooth low-light compression keeps dark night dark and strictly monotone.
  night_dim = np.full((32, 32, 3), 0.005, dtype=np.float32)
  night_mid = np.full((32, 32, 3), 0.025, dtype=np.float32)
  ev_dim = _meter_synthetic(night_dim)
  ev_mid = _meter_synthetic(night_mid)
  assert ev_dim > -exposure_lib._DARK_FLOOR  # noqa: SLF001
  assert ev_mid > ev_dim, f"night compression must stay strictly monotone: {ev_dim} vs {ev_mid}"
  assert ev_mid > -1.1, f"night scene boosted too hard: ev={ev_mid:.3f}"

  # 3. Bright snow (70% at L=0.60) + dark cabin/trees (30% at L=0.04): left-skew brightens snow.
  snow = np.full((64, 64, 3), 0.60, dtype=np.float32)
  snow[:19, :] = 0.04  # ~30% dark cabin/evergreens
  ev_snow = _meter_synthetic(snow)
  # Unweighted [10%, 90%] mean: 25% at 0.04 + 75% at 0.60.
  unweighted_ev = (0.25 * math.log2(0.04 * 8.0) + 0.75 * math.log2(0.60 * 8.0)) - math.log2(0.18 / 0.125)
  assert ev_snow < unweighted_ev - 0.15, f"expected left-skew brightening on snow: {ev_snow:.3f} vs {unweighted_ev:.3f}"


# ---------------------------------------------------------------------------
# 5. Alpha-transparent BLEND fence AOV pass-through vs solid glass AOVs (Visual P1-2)
# ---------------------------------------------------------------------------


def test_blend_alpha_zero_holes_pass_through_aovs_while_solid_glass_keeps_aovs() -> None:
  """On an `AlphaMode.BLEND` mesh with an opacity map, completely transparent (`alpha == 0`) holes
  must pass through to the background geometry in Depth / Normal / Seg AOVs, while solid wire
  (`alpha == 1`) AND solid clear glass keep their own surface AOVs."""
  b = rw.SceneBuilder()
  # Backdrop box at z=-1.0 (instance 0).
  back_mat = b.add_material(rw.Material(base_color=(0.2, 0.7, 0.2), specular_roughness=0.9))
  b.add_instance("box", material=back_mat, size=(5.0, 5.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -1.0]])

  # Wire fence quad at z=0.0 (instance 1): left half alpha=0 (hole), right half alpha=255 (wire).
  op_img = np.zeros((16, 16, 4), dtype=np.uint8)
  op_img[:, 8:, :] = 255  # u >= 0.5 solid wire, u < 0.5 completely transparent hole
  op_tex = b.add_texture(op_img, colorspace="linear")
  fence_mat = rw.Material(
    base_color=(0.8, 0.2, 0.2),
    specular_roughness=0.8,
    ext=rw.scene.RaywarpExt(alpha_mode=AlphaMode.BLEND),
  ).with_texture(Slot.GEOMETRY_OPACITY, TextureRef(op_tex, channel=3))
  fm = b.add_material(fence_mat)
  # Planar quad at z=0 facing +Z with UVs spanning [0, 1] left-to-right.
  verts = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], dtype=np.float32)
  faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
  uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
  mesh = b.add_mesh(verts, faces, uvs=uvs)
  b.add_instance("mesh", mesh=mesh, material=fm, xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=20.0, xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
  gpu = rw.upload(b.build(), device="cpu")

  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth", "normal", "seg"),
    exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
    transparency=rw.settings.Transparency(enabled=True, max_layers=4),
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(32, 32), settings=cfg) as r:
    r.camera_pose.assign(_cam_pose((0.0, 0.0, 2.0)))
    out = r.render()
    seg = required(out.seg).numpy()[0, 0]
    depth = required(out.depth).numpy()[0, 0]
    normal = required(out.normal).numpy()[0, 0]

  # Left side (col 10, fence hole): must see backdrop (instance 0, depth ~2.95), NOT fence (1).
  assert int(seg[16, 10]) == 0, f"expected backdrop instance 0 through fence hole, got {seg[16, 10]}"
  assert depth[16, 10] == pytest.approx(2.95, abs=0.05)
  assert normal[16, 10, 2] == pytest.approx(1.0, abs=1e-3)

  # Right side (col 22, solid wire): must see fence (instance 1, depth ~2.0)!
  assert int(seg[16, 22]) == 1, f"expected fence instance 1 on wire, got {seg[16, 22]}"
  assert depth[16, 22] == pytest.approx(2.0, abs=0.05)

  # Solid clear glass contract: clear transmissive glass MUST still record its own seg/depth.
  b2 = rw.SceneBuilder()
  back2 = b2.add_material(rw.Material(base_color=(0.2, 0.7, 0.2), specular_roughness=0.9))
  b2.add_instance("box", material=back2, size=(5.0, 5.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -1.0]])
  glass = b2.add_material(
    rw.Material(base_color=(1.0, 1.0, 1.0), specular_roughness=0.02, transmission_weight=1.0, specular_ior=1.5)
  )
  b2.add_instance("box", material=glass, size=(1.0, 1.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b2.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=20.0, xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
  gpu2 = rw.upload(b2.build(), device="cpu")
  with rw.Renderer(gpu2, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r2:
    r2.camera_pose.assign(_cam_pose((0.0, 0.0, 2.0)))
    out2 = r2.render()
    assert int(required(out2.seg).numpy()[0, 0, 8, 8]) == 1
    assert float(required(out2.depth).numpy()[0, 0, 8, 8]) == pytest.approx(1.9, abs=0.05)


# ---------------------------------------------------------------------------
# 6. P2 Dead-weight cleanup & bit 13 reservation
# ---------------------------------------------------------------------------


def test_p2_orphaned_queries_deleted_and_bit13_reserved() -> None:
  """Orphaned `core/kernels/abi/queries.py` is deleted and bit 13 is reserved in `toggles.py`."""
  root = Path(rw.__file__).resolve().parent
  assert not (root / "core" / "kernels" / "abi" / "queries.py").exists()
  assert toggles.THIN_TINTED_SHADOWS == (1 << 13)
  assert (toggles.ALL & toggles.THIN_TINTED_SHADOWS) == 0
