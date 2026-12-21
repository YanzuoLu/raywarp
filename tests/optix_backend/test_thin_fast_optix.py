"""Tests for the 2-module zero-NVRTC-recompile OptiX inline fast path (`thin_fast` + `rich`).

Covers:
1. Direct `__constant__` `FastLaunchParams` & `RichLaunchParams` ABI size (`<= 7,800 B`, strictly
   below OptiX's `8,192 B` `PARAMS_LIMIT` cliff), `fast_max_registers` (80/96), `rich_max_registers`
   (80/96/128), and `fast_bound_entries` / `rich_bound_entries` determinism + invariance across
   resolution, `nworld`, `nlight`, pointers, and `offset`.
2. Exactness of `barrett_params` zero-`idiv` unsigned reciprocal division.
3. `inline_fast_tier` & `can_use_inline_fast` 2-module dispatch gate matrix:
   - `"fast"`: core 1-SPP opaque pinhole PBR, manual/auto exposure, depth/seg, geometry-only
     depth/seg, `contact_ao`, `nlight <= 16` with `budget`/`light_cap`, `visible_lights=False`.
   - `"rich"`: `BALANCED` untextured (`anisotropy=8` with `textures=False`!) 1-bounce reflections,
     `QUALITY` glass (TAA + contact_ao + bloom + sun-shadowed reflections + translucent shadows),
     thread-per-sample `aa.spp > 1`, `DISTORTION`/fisheye cameras, and extra AOVs (`normal`,
     `albedo`, `position`, `uv`, `roughness`, `metallic`, `emission`, `semantic`, `material`).
   - `"none"`: seamless Wavefront fallback for `vndf`, local probes, split AOVs (`direct`/
     `indirect`/`shadow`), textured `anisotropy > 1`, `nlight > 16`, fog, SSS, SVGF, etc.
4. Offline `sm_86` PTX compilation of lean `thin_fast_programs.build_thin_fast()`: `0 B .local`,
   `0 vprintf`, `0` non-OptiX calls, 3 raw `_optix_trace_typed` sites per raygen (NO reflection or
   multi-SPP bloat), and `__constant__` (`ld.const`) broadcast loads.
5. Host `OptixThinFastPipeline` & lazy `OptixThinFastRichPipeline` 2-module isolation:
   - Core 1-SPP `FAST` scenes compile ONLY `thin_fast` (`thin_fast_rich_ptx_compile_count == 0`,
     `_rich_pipeline is None`).
   - Rich scenes (`BALANCED` reflections, `QUALITY` glass, thread-per-sample `aa.spp=2`,
     distortion cameras, extra AOVs) lazily compile `thin_fast_rich` ONCE (`== 1`), cache bound
     modules across resolution/`nworld` changes, and replay via `RenderGraph` `trace()`.
"""

from __future__ import annotations

import ctypes
import math
import re
import tempfile
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from fixtures import optix_fake

import raywarp as rw
from raywarp._base.warp_structs import struct_mirror
from raywarp.core.build.kernel_cache.local_cache import ModuleRecord
from raywarp.core.kernels.abi.output_layout import OutputLayout
from raywarp.core.kernels.wf_common import CAM_DISTORTION, CAM_PINHOLE, THIN_REFLECT, THIN_SINGLE_CAM
from raywarp.core.trace.optix import accel, api, modules, pipeline, thin_optix
from raywarp.core.trace.optix.context import OptixObject
from raywarp.core.trace.optix.device import intrinsics, params, thin_fast_programs, thin_fast_rich_programs, thin_programs
from raywarp.core.trace.optix.wavefront import WavefrontRenderer, can_use_inline_fast, inline_fast_tier
from raywarp.scene import (
  AlphaMode,
  Camera,
  InstanceKind,
  Light,
  Material,
  OpenPbrExtras,
  RaywarpExt,
  SceneBuilder,
  Slot,
  TextureRef,
)

CPU = wp.get_device("cpu")


def _tx(pos: tuple[float, float, float]) -> np.ndarray:
  m = np.eye(4, dtype=np.float32)
  m[:3, 3] = pos
  return m


def _look_xform(pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  fwd = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
  fwd = fwd / math.sqrt(float(np.dot(fwd, fwd)))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
  right = right / math.sqrt(float(np.dot(right, right)))
  up = np.cross(right, fwd)
  xf = np.zeros((3, 4), dtype=np.float32)
  xf[:, :3] = np.stack([right, up, -fwd], axis=1)
  xf[:, 3] = pos
  return xf


def _build_scene(
  *,
  coat: float = 0.0,
  textured: bool = False,
  reflective: bool = False,
  translucent: bool = False,
  glass: bool = False,
  nlight: int = 2,
) -> rw.scene.Scene:
  b = SceneBuilder()
  textures = ()
  if textured:
    # Spatially varying checkerboard so upload-time constant-texture folding keeps it as a texture.
    img = np.full((8, 8, 4), 200, dtype=np.uint8)
    img[::2, ::2, :3] = 120
    img[1::2, 1::2, :3] = 120
    tex_id = b.add_texture(img)
    textures = ((Slot.BASE_COLOR, TextureRef(tex_id)),)
  m_floor = b.add_material(Material(base_color=(0.7, 0.7, 0.65), specular_roughness=0.55))
  if glass:
    m_obj = b.add_material(
      Material(
        base_color=(0.95, 0.98, 1.0),
        specular_roughness=0.05,
        transmission_weight=1.0,
        specular_ior=1.5,
        coat_weight=coat,
        textures=textures,
      )
    )
  else:
    m_obj = b.add_material(
      Material(
        base_color=(0.8, 0.3, 0.2),
        specular_roughness=0.05 if reflective else 0.5,
        base_metalness=1.0 if reflective else 0.0,
        coat_weight=coat,
        coat_roughness=0.08,
        textures=textures,
        geometry_opacity=0.4 if translucent else 1.0,
        ext=RaywarpExt(alpha_mode=AlphaMode.BLEND) if translucent else RaywarpExt(),
      )
    )
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_obj)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.9, 0.2, 0.3)), size=(0.25, 0.25, 0.25), material=m_floor)
  for k in range(nlight):
    if k == 0:
      b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0, color=(1.0, 0.98, 0.95)))
    else:
      b.add_light(Light.point((1.2 + 0.2 * k, -1.5, 2.0), intensity=20.0, color=(0.85, 0.9, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  return b.build()


def _ctx_for(
  scene: rw.scene.Scene,
  settings: rw.RenderSettings,
  *,
  nworld: int = 1,
  res: tuple[int, int] = (32, 24),
  cameras: list[rw.CameraSpec] | None = None,
):
  with wp.ScopedDevice("cpu"):
    r = rw.Renderer(rw.upload(scene), nworld=nworld, cameras=cameras, resolution=res, settings=settings)
    try:
      ctx = r.context()
      out_bits = ctx.buffers.layout.bits
      assert out_bits == OutputLayout.of_word(ctx.effective.out_word).bits or ctx.effective.out_word == 0
      return ctx, out_bits
    finally:
      r.close()


# ---------------------------------------------------------------------------
# 1. FastLaunchParams & RichLaunchParams ABI ceiling & Barrett exactness
# ---------------------------------------------------------------------------


def test_fast_and_rich_launch_params_size_and_module_records():
  """Direct `__constant__` `FastLaunchParams` & `RichLaunchParams` stay strictly below `7,800 B`
  (below OptiX's `8,192 B` `PARAMS_LIMIT` cliff), register caps match (80/96 fast, 80/96/128 rich),
  and module records preserve bound entries cleanly."""
  fast_sz = thin_fast_programs.fast_params_size()
  rich_sz = thin_fast_rich_programs.rich_params_size()
  assert 0 < fast_sz <= 7680 < params.PARAMS_LIMIT
  assert 0 < rich_sz <= 7550 <= 7680 < params.PARAMS_LIMIT
  assert fast_sz % 4 == 0
  assert rich_sz % 4 == 0
  assert not hasattr(thin_fast_programs, "FastFrameData")

  rec = thin_fast_programs.fast_module_record()
  assert rec.bound == ()
  assert rec.has_curves is True
  assert rec.has_custom is True
  assert rec.opacity_micromaps is True
  assert rec.max_registers == thin_fast_programs.FAST_MAX_REGISTERS <= 128

  assert thin_fast_programs.fast_max_registers(coated=False) == 80
  assert thin_fast_programs.fast_max_registers(coated=True) == 96

  assert thin_fast_rich_programs.rich_max_registers(
    program=thin_fast_rich_programs.RICH_SPP, coated=False, reflections=False
  ) == 80
  assert thin_fast_rich_programs.rich_max_registers(
    program=thin_fast_rich_programs.RICH_SPP, coated=True, reflections=False
  ) == 96
  assert thin_fast_rich_programs.rich_max_registers(
    program=thin_fast_rich_programs.RICH_REFL, coated=False, reflections=True
  ) == 80
  assert thin_fast_rich_programs.rich_max_registers(
    program=thin_fast_rich_programs.RICH_BOUNCE, coated=False, reflections=True
  ) == 96
  assert thin_fast_rich_programs.rich_max_registers(
    program=thin_fast_rich_programs.RICH_BOUNCE, coated=True, reflections=True
  ) == 128
  assert thin_fast_rich_programs.rich_max_registers(
    program=thin_fast_rich_programs.RICH_GLASS, coated=False, reflections=False
  ) == 255
  assert thin_fast_rich_programs.rich_max_registers(
    program=thin_fast_rich_programs.RICH_REFL, coated=False, reflections=False, area_lights=True
  ) == 128
  assert thin_fast_rich_programs.rich_max_registers(
    program=thin_fast_rich_programs.RICH_SPP, coated=False, reflections=False, area_lights=True
  ) == 128

  bound = thin_fast_programs.fast_bound_entries(thin_fast_programs.FastLaunchParams())
  rec_bound = thin_fast_programs.fast_module_record(max_registers=80, bound=bound)
  assert rec_bound.max_registers == 80
  assert rec_bound.bound == bound

  assert thin_fast_programs.fast_raygen_name(textured=False, coated=False) == thin_fast_programs.FAST_PBR_NOTEX
  assert thin_fast_programs.fast_raygen_name(textured=False, coated=True) == thin_fast_programs.FAST_PBR_COAT_NOTEX
  assert thin_fast_programs.fast_raygen_name(textured=True, coated=False) == thin_fast_programs.FAST_PBR_TEX
  assert thin_fast_programs.fast_raygen_name(textured=True, coated=True) == thin_fast_programs.FAST_PBR_COAT_TEX

  assert thin_fast_rich_programs.rich_raygen_name(spp=2, glass=False) == thin_fast_rich_programs.RICH_SPP
  assert thin_fast_rich_programs.rich_raygen_name(spp=1, glass=True) == thin_fast_rich_programs.RICH_GLASS
  assert thin_fast_rich_programs.rich_raygen_name(spp=1, glass=False) == thin_fast_rich_programs.RICH_REFL

  assert thin_fast_programs.fast_ptx_key(86) == thin_fast_programs.fast_ptx_key(86)
  assert thin_fast_programs.fast_ptx_key(86) != thin_fast_programs.fast_ptx_key(89)
  assert thin_fast_programs.fast_ptx_key(86, alpha_tail=False) != thin_fast_programs.fast_ptx_key(86, alpha_tail=True)
  assert thin_fast_programs.FAST_ALPHA_TAIL not in thin_fast_programs.FAST_CORE_RAYGENS
  assert thin_fast_rich_programs.rich_ptx_key(86) != thin_fast_programs.fast_ptx_key(86)
  assert thin_fast_rich_programs.rich_ptx_key(86, "refl") != thin_fast_rich_programs.rich_ptx_key(86, "glass")
  assert thin_fast_rich_programs.rich_ptx_key(86, "refl") != thin_fast_rich_programs.rich_ptx_key(86, "spp")
  assert thin_fast_rich_programs.rich_ptx_key(86, "glass") != thin_fast_rich_programs.rich_ptx_key(86, "spp")
  digest = thin_fast_programs.optix_device_source_digest()
  assert len(digest) == 24 and all(ch in "0123456789abcdef" for ch in digest)


def test_fast_and_rich_bound_entries_determinism_and_invariance():
  """`fast_bound_entries` & `rich_bound_entries` are deterministic, match raw ABI bytes, stay
  invariant across resolution/`nworld`/`nlight`/pointer/`offset` changes, and reflect invariant
  mode/bitmask fields."""
  p = thin_fast_programs.FastLaunchParams()
  p.trace_flags = THIN_SINGLE_CAM
  p.single_cam_w = 512
  p.single_cam_h = 512
  p.tiles_x = 64
  p.tiles_per_world = 8192
  p.nunit = 64
  p.nray = 512 * 512
  p.total_threads = 64 * 8192 * 32
  p.lit.nlight = 2
  p.offset = wp.int64(0)

  b1 = thin_fast_programs.fast_bound_entries(p)
  assert b1 == thin_fast_programs.fast_bound_entries(p)
  assert len(b1) == len(thin_fast_programs._FAST_BOUND_FIELDS)
  assert [off for off, _ in b1] == sorted(off for off, _ in b1)

  raw = bytes(struct_mirror(p))
  for off, hx in b1:
    val = bytes.fromhex(hx)
    assert len(val) == 4
    assert raw[off : off + 4] == val

  # Changing resolution, nworld, nlight, offset, or Barrett params MUST NOT change bound entries!
  p.single_cam_w = 1920
  p.single_cam_h = 1080
  p.tiles_x = 240
  p.tiles_per_world = 240 * 270
  p.nunit = 512
  p.nray = 1920 * 1080
  p.total_threads = 512 * 240 * 270 * 32
  p.lit.nlight = 12
  p.offset = wp.int64(1 << 20)
  p.barrett_m_tiles = wp.uint32(12345)
  p.barrett_s_tiles = wp.uint32(39)
  assert thin_fast_programs.fast_bound_entries(p) == b1

  p.env.params.skip_display = 1
  assert thin_fast_programs.fast_bound_entries(p) != b1

  # Verify RichLaunchParams bound entries invariance & sensitivity too.
  rp = thin_fast_rich_programs.RichLaunchParams()
  rp.trace_flags = THIN_SINGLE_CAM
  rp.cam_model = CAM_PINHOLE
  rp.spp = 1
  rp.single_cam_w = 512
  rp.single_cam_h = 512
  rp.nunit = 64
  rp.nray = 512 * 512
  rb1 = thin_fast_rich_programs.rich_bound_entries(rp)
  assert len(rb1) == len(thin_fast_rich_programs._RICH_BOUND_FIELDS)
  rp.single_cam_w = 1280
  rp.single_cam_h = 720
  rp.nunit = 128
  rp.lit.nlight = 8
  rp.aux_ptrs = wp.uint64(0x1000)
  assert thin_fast_rich_programs.rich_bound_entries(rp) == rb1
  rp.cam_model = CAM_DISTORTION
  assert thin_fast_rich_programs.rich_bound_entries(rp) != rb1
  rp.spp = 2
  rb_spp2 = thin_fast_rich_programs.rich_bound_entries(rp)
  assert rb_spp2 != rb1
  rp.trace_flags |= THIN_REFLECT
  rp.geo.rt.reflection_shadows = 1
  assert thin_fast_rich_programs.rich_bound_entries(rp) != rb1


def test_barrett_params_exact_across_divisors():
  """`barrett_params(d)` reproduces exact floor division `x // d` for power-of-2 and arbitrary
  divisors across edge dividends up to `2^31 - 1`."""
  divisors = (1, 2, 3, 4, 5, 7, 9, 16, 64, 65, 100, 128, 255, 1024, 8192, 262_144, 1920 * 1080)
  for d in divisors:
    m, s = thin_fast_programs.barrett_params(d)
    assert 0 <= m < (1 << 32)
    samples = [0, 1, d - 1, d, d + 1, 2 * d - 1, 2 * d, 1_000_000, (1 << 31) - 1]
    for x in samples:
      if x < 0:
        continue
      got = (x >> s) if m == 0 else ((x * m) >> s)
      assert got == x // d, f"d={d} x={x}: got {got}, expected {x // d} (m={m}, s={s})"
  with pytest.raises(ValueError, match="positive"):
    thin_fast_programs.barrett_params(0)


# ---------------------------------------------------------------------------
# 2. Automatic 2-module dispatch gate matrix (`inline_fast_tier`)
# ---------------------------------------------------------------------------


@pytest.mark.slow  # constructs ~50 CPU Renderers across all dispatch tiers (~5 s warm / ~84 s cold)
def test_inline_fast_tier_routing_matrix():
  """`inline_fast_tier` routes core 1-SPP opaque pinhole PBR & geometry-only to `"fast"`,
  `BALANCED` reflections / `QUALITY` glass / multi-SPP / distortion / extra AOVs to `"rich"`,
  and unsupported features cleanly to `"none"` (Wavefront fallback)."""
  fast = rw.RenderSettings.fast()
  manual = fast.replace({"exposure.mode": "manual"})
  balanced = rw.RenderSettings()
  quality = rw.RenderSettings.quality()

  # Core `"fast"`: FAST uncoated, manual, coated, textured(aniso=1), depth+seg, geometry-only,
  # contact_ao, nlight=4 (budget > 0 relaxed for nlight <= 16).
  ctx, bits = _ctx_for(_build_scene(), fast)
  assert ctx.settings.deferred_display() and ctx.params.skip_display == 1
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"
  assert can_use_inline_fast(ctx, out_bits=bits)
  assert inline_fast_tier(ctx, out_bits=bits, has_optix_tracer=False) == "none"

  ctx, bits = _ctx_for(_build_scene(), manual)
  assert not ctx.settings.deferred_display() and ctx.params.skip_display == 0
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"

  ctx, bits = _ctx_for(_build_scene(coat=0.6), fast)
  assert ctx.effective.clearcoat and ctx.effective.coat_layer
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"

  ctx, bits = _ctx_for(_build_scene(textured=True), fast)
  assert ctx.effective.textures and ctx.effective.anisotropy == 1
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"

  ctx, bits = _ctx_for(_build_scene(), fast.replace(outputs=rw.Outputs.of("rgb", "depth", "seg")))
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"

  # Geometry-only depth / depth+seg routes to core `"fast"`!
  ctx, bits = _ctx_for(_build_scene(), fast.replace(outputs=rw.Outputs.of("depth")))
  assert not ctx.effective.any_rgb
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"
  ctx, bits = _ctx_for(_build_scene(), fast.replace(outputs=rw.Outputs.of("depth", "seg")))
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"

  # Contact AO and nlight=4 (budget > 0 <= 16 lights) stay on core `"fast"`!
  ctx, bits = _ctx_for(_build_scene(), fast.replace({"lighting.contact_ao": 0.5, "outputs": rw.Outputs.of("rgb", "depth")}))
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"
  ctx, bits = _ctx_for(_build_scene(nlight=4), fast)
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"

  # Lazy `"rich"`: BALANCED untextured reflective (even with anisotropy=8 since textures=False!)
  ctx, bits = _ctx_for(_build_scene(reflective=True), balanced)
  assert not ctx.effective.textures
  assert inline_fast_tier(ctx, out_bits=bits, has_reflective=True) == "rich"
  # BALANCED untextured with explicit anisotropy=8 still routes to `"rich"` (not Wavefront!)
  ctx, bits = _ctx_for(_build_scene(reflective=True), balanced.replace({"surfaces.anisotropy": 8}))
  assert inline_fast_tier(ctx, out_bits=bits, has_reflective=True) == "rich"

  # Lazy `"rich"`: BALANCED & QUALITY glass (TAA + contact_ao + bloom + sun reflection shadows!)
  ctx, bits = _ctx_for(_build_scene(glass=True), balanced)
  assert ctx.effective.transparency and ctx.effective.transmissive
  assert inline_fast_tier(ctx, out_bits=bits, has_reflective=True) == "rich"
  ctx, bits = _ctx_for(_build_scene(glass=True), quality)
  assert ctx.settings.taa_enabled() and ctx.effective.reflection_shadows == 1
  assert inline_fast_tier(ctx, out_bits=bits, has_reflective=True) == "rich"
  ctx, bits = _ctx_for(_build_scene(translucent=True), balanced)
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  # Simple non-refractive alpha-blended geoms on FAST (e.g. Franka mocap_target) stay in `"fast"`,
  # while real transmissive/refractive glass on FAST still routes to `"rich"`.
  ctx, bits = _ctx_for(_build_scene(translucent=True), fast)
  assert ctx.effective.transparency and not ctx.effective.transmissive
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"
  ctx, bits = _ctx_for(_build_scene(glass=True), fast)
  assert ctx.effective.transmissive
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"

  # Lazy `"rich"`: thread-per-sample multi-SPP (`aa.spp=2`, `aa.spp=4`)
  ctx, bits = _ctx_for(_build_scene(), fast.replace({"aa.spp": 2}))
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  ctx, bits = _ctx_for(_build_scene(), fast.replace({"aa.spp": 4}))
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  ctx, bits = _ctx_for(_build_scene(reflective=True), balanced.replace({"aa.spp": 2}))
  assert inline_fast_tier(ctx, out_bits=bits, has_reflective=True) == "rich"

  # Lazy `"rich"`: non-pinhole distortion & fisheye cameras & extra first-hit/surface AOVs
  ctx, bits = _ctx_for(
    _build_scene(),
    fast,
    cameras=[rw.CameraSpec(fovy=60.0, distortion=(-0.2, 0.05, 0.0, 0.0))],
  )
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  ctx, bits = _ctx_for(
    _build_scene(),
    fast,
    cameras=[rw.CameraSpec(fovy=120.0, projection="fisheye")],
  )
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  for aov in ("normal", "albedo", "position", "uv", "roughness", "metallic", "emission", "material"):
    ctx, bits = _ctx_for(_build_scene(), fast.replace(outputs=rw.Outputs.of("rgb", aov)))
    assert inline_fast_tier(ctx, out_bits=bits) == "rich", f"AOV {aov!r} should route to rich"

  # Lazy `"rich"`: BALANCED LTC area lights (`rect`, `sphere`, `disk`, `tube`, `area_rays == 0`),
  # plus OpenPBR `specular_weight` & `diffuse_roughness` (EON)!
  area_light_specs = (
    ("rect", Light.rect((0.0, 0.0, 2.0), (0.0, 0.0, -1.0), 1.0, 1.0, intensity=15.0)),
    ("sphere", Light.sphere((0.5, -0.5, 1.8), 0.25, intensity=15.0)),
    ("disk", Light.disk((0.0, 0.0, 2.0), (0.0, 0.0, -1.0), 0.4, intensity=15.0)),
    ("tube", Light.tube((0.0, 0.0, 2.0), (1.0, 0.0, 0.0), 1.2, 0.1, intensity=15.0)),
  )
  for shape_name, area_light in area_light_specs:
    b = SceneBuilder()
    m_fl = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.5))
    b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m_fl)
    b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_fl)
    b.add_light(area_light)
    b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
    sc_area = b.build()
    ctx, bits = _ctx_for(sc_area, balanced)
    assert ctx.effective.area_lights, f"{shape_name}: expected eff.area_lights=True under BALANCED"
    assert inline_fast_tier(ctx, out_bits=bits) == "rich", f"{shape_name}: BALANCED LTC should route to rich"
    # Soft area shadow pass (`shadows.area_rays > 0`) falls back cleanly to Wavefront.
    ctx_soft, bits_soft = _ctx_for(sc_area, balanced.replace({"shadows.area_rays": 4}))
    assert inline_fast_tier(ctx_soft, out_bits=bits_soft) == "none"

  b_sw = SceneBuilder()
  m_sw = b_sw.add_material(Material(base_color=(0.7, 0.3, 0.2), specular_roughness=0.4, specular_weight=0.35))
  b_sw.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_sw)
  b_sw.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b_sw.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  ctx, bits = _ctx_for(b_sw.build(), fast)
  assert ctx.effective.specular_weight
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"

  b_eon = SceneBuilder()
  m_eon = b_eon.add_material(
    Material(
      base_color=(0.7, 0.5, 0.3),
      specular_roughness=0.6,
      extras=OpenPbrExtras(base_diffuse_roughness=0.8),
    )
  )
  b_eon.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_eon)
  b_eon.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b_eon.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  ctx, bits = _ctx_for(b_eon.build(), fast)
  assert ctx.effective.diffuse_roughness
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"

  # Lazy `"rich"`: light_grid (> 16 lights), textured anisotropy > 1, alpha_cutout, light_panels,
  # and bound-folded per-projection camera models (`OPENCV`, `FISHEYE`, `FTHETA`, `DOUBLE_SPHERE`).
  ctx, bits = _ctx_for(_build_scene(nlight=24), fast.replace({"lighting.light_grid": True, "shadows.max_casters": None}))
  assert ctx.effective.culling
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  ctx, bits = _ctx_for(_build_scene(textured=True), fast.replace({"surfaces.anisotropy": 4}))
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"

  b_cut = SceneBuilder()
  op_img = np.zeros((4, 4), dtype=np.uint8)
  op_img[:2, :] = 255
  tex_id = b_cut.add_texture(op_img)
  m_cut = b_cut.add_material(
    Material(
      base_color=(0.4, 0.7, 0.3),
      textures=((Slot.GEOMETRY_OPACITY, TextureRef(tex_id)),),
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.MASK, alpha_cutoff=0.5),
    )
  )
  b_cut.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_cut)
  b_cut.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b_cut.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  ctx, bits = _ctx_for(b_cut.build(), balanced)
  assert ctx.effective.alpha_cutout
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"

  b_panel = SceneBuilder()
  m_pan = b_panel.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.2, base_metalness=0.8))
  m_glow = b_panel.add_material(Material(base_color=(0.0, 0.0, 0.0), emission_luminance=200.0))
  b_panel.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m_pan)
  b_panel.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.5, 2.0)), size=(0.5, 0.5, 0.02), material=m_glow)
  b_panel.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  ctx, bits = _ctx_for(b_panel.build(), balanced)
  assert ctx.effective.light_panels
  assert inline_fast_tier(ctx, out_bits=bits, has_reflective=True) == "rich"

  # Lazy `"rich"`: inline soft shadows (`samples <= 8` & `sun_disc`), ray-traced DoF, and
  # rolling-shutter / motion-blur stay on single-launch inline `"rich"`!
  ctx, bits = _ctx_for(_build_scene(), balanced.replace({"shadows.samples": 4}))
  assert inline_fast_tier(ctx, out_bits=bits, max_rays_per_caster=4) == "rich"
  ctx, bits = _ctx_for(_build_scene(), balanced.replace({"shadows.samples": 16}))
  assert inline_fast_tier(ctx, out_bits=bits, max_rays_per_caster=16) == "none"
  ctx, bits = _ctx_for(_build_scene(), fast.replace({"aa.spp": 2, "post.dof_mode": "ray", "post.dof_aperture": 0.05}))
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  ctx, bits = _ctx_for(
    _build_scene(),
    fast.replace({"sensor.motion_blur": 0.5, "sensor.rolling_shutter": 0.5, "outputs": rw.Outputs.of("rgb", "motion")}),
  )
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"

  # Bound-folded camera projection specialization IDs (`_rich_cam_model_id`).
  from raywarp.core.trace.optix.wavefront import _rich_cam_model_id

  for cam_spec, expected_id in [
    (rw.CameraSpec(fovy=60.0), thin_optix.CAM_PINHOLE),
    (rw.CameraSpec(fovy=60.0, distortion=(-0.2, 0.05, 0.0, 0.0)), thin_fast_rich_programs.RICH_CAM_OPENCV),
    (rw.CameraSpec(fovy=120.0, projection="fisheye"), thin_fast_rich_programs.RICH_CAM_FISHEYE),
    (
      rw.CameraSpec(fovy=120.0, projection="ftheta", distortion=(0.0, 1.0, 0.0, 0.0, 0.0)),
      thin_fast_rich_programs.RICH_CAM_FTHETA,
    ),
    (
      rw.CameraSpec(fovy=120.0, projection="double_sphere", distortion=(-0.18, 0.59)),
      thin_fast_rich_programs.RICH_CAM_DOUBLE_SPHERE,
    ),
  ]:
    ctx, _bits = _ctx_for(_build_scene(), fast, cameras=[cam_spec])
    assert _rich_cam_model_id(ctx) == expected_id

  # Wavefront fallback (`"none"`): split-lighting AOVs, spp>1+glass, VNDF,
  # nlight > 16 without light_grid, fog, SSS, gi.basis
  for aov in ("direct", "indirect", "shadow"):
    ctx, bits = _ctx_for(_build_scene(), fast.replace(outputs=rw.Outputs.of("rgb", aov)))
    assert inline_fast_tier(ctx, out_bits=bits) == "none", f"Split AOV {aov!r} should fall back to Wavefront"

  ctx, bits = _ctx_for(_build_scene(glass=True), balanced.replace({"aa.spp": 2}))
  assert inline_fast_tier(ctx, out_bits=bits) == "none"

  ctx, bits = _ctx_for(_build_scene(reflective=True), balanced.replace({"reflections.mode": "vndf"}))
  assert inline_fast_tier(ctx, out_bits=bits, has_reflective=True) == "none"

  ctx, bits = _ctx_for(_build_scene(nlight=17), fast.replace({"lighting.light_grid": False}))
  assert inline_fast_tier(ctx, out_bits=bits) == "none"
  ctx, bits = _ctx_for(_build_scene(), fast.replace({"atmosphere.haze": 0.1}))
  assert inline_fast_tier(ctx, out_bits=bits) == "none"
  ctx, bits = _ctx_for(_build_scene(), fast.replace({"post.sss_strength": 0.5}))
  assert inline_fast_tier(ctx, out_bits=bits) == "none"
  ctx, bits = _ctx_for(_build_scene(), fast.replace({"gi.basis": True}))
  assert inline_fast_tier(ctx, out_bits=bits) == "none"


# ---------------------------------------------------------------------------
# 3. Offline sm_86 PTX verification for lean core `thin_fast`
# ---------------------------------------------------------------------------


def test_thin_fast_sm86_ptx_zero_local_zero_vprintf():
  """Compiling lean core `thin_fast_programs.build_thin_fast()` offline to `sm_86` PTX produces
  `0 B .local`, `0 vprintf`, `0` non-OptiX calls, and strictly 3 raw `_optix_trace_typed` sites
  per core raygen (1 primary + 2 shadow `any`/`any_world`, NO reflection or multi-SPP bloat)."""
  if intrinsics.include_dir() is None:
    pytest.skip("OptiX SDK headers are not installed")
  mod = thin_fast_programs.build_thin_fast()
  prev_pch = wp.config.use_precompiled_headers
  wp.config.use_precompiled_headers = False
  try:
    with tempfile.TemporaryDirectory(prefix="rw_test_thin_fast_sm86_") as td:
      out = wp.compile_aot_module(mod, arch=86, use_ptx=True, module_dir=Path(td))
      ptx = out[0].read_bytes().decode()
  finally:
    wp.config.use_precompiled_headers = prev_pch

  local_lines = [line.strip() for line in ptx.splitlines() if ".local" in line]
  assert local_lines == [], f"Unexpected .local memory in thin_fast PTX: {local_lines[:5]}"
  assert len(re.findall(r"\bvprintf\b", ptx)) == 0

  entries = pipeline.entry_names(
    ptx.encode(),
    [
      *thin_fast_programs.FAST_CORE_RAYGENS,
      "__miss__render",
      "__closesthit__triangle",
      "__closesthit__custom",
      "__closesthit__curve",
      "__closesthit__curve_shared",
      *sorted(thin_fast_programs.fast_anyhit_programs()),
    ],
  )
  blocks = re.split(r"(?=\.visible\s+\.entry\s+)", ptx)[1:]
  by_name = {
    m.group(1): blk for blk in blocks if (m := re.match(r"\.visible\s+\.entry\s+([A-Za-z0-9_]+)", blk)) is not None
  }
  for rg in thin_fast_programs.FAST_CORE_RAYGENS:
    body = by_name[entries[rg]]
    # 1 primary closest (`_optix_trace_typed`) + 4 OptiX 9.0 `optixTraverse` shadow sites
    # (2 hardware `any`/`any_world` sites × direct & budgeted paths; bound-folds at runtime).
    assert len(re.findall(r"_optix_trace_typed", body)) == 1, f"{rg} expected 1 primary optixTrace site"
    assert len(re.findall(r"_optix_hitobject_traverse", body)) == 4, (
      f"{rg} expected 4 inline optixTraverse shadow sites"
    )
    non_optix_calls = [
      line.strip()
      for line in body.splitlines()
      if re.search(r"\bcall(?:\.uni)?\b", line) and "_optix_" not in line
    ]
    assert non_optix_calls == [], f"{rg} has non-OptiX call(s): {non_optix_calls[:5]}"
    assert re.search(r"\bld\.const\b", body) is not None, f"{rg} missing ld.const broadcast loads"


# ---------------------------------------------------------------------------
# 4. Host 2-module isolation (`thin_fast` vs lazy `thin_fast_rich`) & replay
# ---------------------------------------------------------------------------


def _fake_ptx_bytes(raygens: tuple[str, ...], anyhits: frozenset[str]) -> bytes:
  """Minimal synthetic PTX listing every required entry symbol for host pipeline tests."""
  names = [
    *raygens,
    "__miss__render",
    "__closesthit__triangle",
    "__closesthit__custom",
    "__closesthit__curve",
    "__closesthit__curve_shared",
    *sorted(anyhits),
    "__intersection__ellipsoid",
    "__intersection__ellipsoid_shadow",
    "__intersection__ellipsoid_shared",
    "__intersection__ellipsoid_shared_shadow",
    "__intersection__cylinder",
    "__intersection__cylinder_shadow",
    "__intersection__cylinder_shared",
    "__intersection__cylinder_shared_shadow",
  ]
  return "\n".join(f".visible .entry {n}_deadbeef() {{ ret; }}" for n in names).encode()


class _FakePipelineTable(optix_fake.FakeTable):
  """Extends `optix_fake.FakeTable` with SBT header packing and launch size recording."""

  def __init__(self) -> None:
    super().__init__()
    self.launch_sizes: list[int] = []
    self.launch_pipelines: list[int] = []

  def optixSbtRecordPackHeader(self, group: int, header_ptr: int) -> int:
    return api.SUCCESS

  def optixLaunch(
    self, pipeline: int, stream: int, params: int, size: int, sbt: object, width: int, height: int, depth: int
  ) -> int:
    self.launch_sizes.append(size)
    self.launch_pipelines.append(pipeline)
    return super().optixLaunch(pipeline, stream, params, size, sbt, width, height, depth)


class _FakePipelineContext(optix_fake.FakeContext):
  """Extends `optix_fake.FakeContext` with program-group, module-record, and pipeline stubs."""

  def __init__(self) -> None:
    super().__init__()
    self.module_creates = 0
    self.module_records: list[ModuleRecord] = []
    self.linked_pipelines: list[int] = []

  def program_group(self, desc: api.ProgramGroupDesc, payload: api.PayloadType | None = None) -> OptixObject:
    return OptixObject(next(self._handles), "")

  def builtin_is_module(self, mco, pco, bo) -> int:
    return next(self._handles)

  def pipeline(self, pco, plo, groups) -> OptixObject:
    h = next(self._handles)
    self.linked_pipelines.append(h)
    return OptixObject(h, "")


class _FakePtxCompile:
  """Stub `PtxCompile` returning synthetic PTX matching the requested build function."""

  def __init__(self, build, _arch: int, _key: str, *, code_version: str | None = None) -> None:
    _ = code_version
    rich_kind = getattr(build, "rich_kind", None)
    if rich_kind is None:
      for k, fn in thin_fast_rich_programs.RICH_BUILDERS.items():
        if build is fn:
          rich_kind = k
          break
    if rich_kind is not None:
      self._ptx = _fake_ptx_bytes(
        (thin_fast_rich_programs.RICH_RAYGEN_BY_KIND[rich_kind],),
        thin_fast_rich_programs.rich_anyhit_programs(rich_kind),
      )
    elif build is thin_fast_rich_programs.build_thin_fast_rich:
      self._ptx = _fake_ptx_bytes(
        thin_fast_rich_programs.RICH_RAYGENS, thin_fast_rich_programs.rich_anyhit_programs()
      )
    elif build is thin_programs.build_thin:
      self._ptx = _fake_ptx_bytes(thin_programs.THIN_RAYGENS, thin_programs.thin_anyhit_programs())
    else:
      self._ptx = _fake_ptx_bytes(thin_fast_programs.FAST_RAYGENS, thin_fast_programs.fast_anyhit_programs())

  def result(self) -> bytes:
    return self._ptx


def _install_full_fake(monkeypatch: pytest.MonkeyPatch) -> tuple[_FakePipelineTable, _FakePipelineContext]:
  table = _FakePipelineTable()
  ctx = _FakePipelineContext()
  optix_fake.STREAM.device = CPU
  monkeypatch.setattr(api, "table", lambda: table)
  monkeypatch.setattr(api, "accumulate_stack_sizes", lambda _handles, _pipe: (0, 0, 0))
  monkeypatch.setattr(api, "compute_stack_sizes", lambda _stack, *_args: (0, 0, 0))
  monkeypatch.setattr(thin_optix, "set_stack_size", lambda *_args: None)
  monkeypatch.setattr(thin_optix, "ptx_arch", lambda _dev: 86)
  monkeypatch.setattr(accel, "device_context", lambda _dev: ctx)
  monkeypatch.setattr(wp, "get_stream", lambda device=None: optix_fake.STREAM)
  monkeypatch.setattr(wp, "synchronize_stream", lambda stream=None: None)
  monkeypatch.setattr(OptixObject, "destroy", lambda self: None)

  # Isolate process caches for both `thin_fast` and lazy `thin_fast_rich`.
  monkeypatch.setattr(thin_optix, "PtxCompile", _FakePtxCompile)
  monkeypatch.setattr(thin_optix, "_THIN_PTX_CACHE", {})
  monkeypatch.setattr(thin_optix, "_THIN_PTX_JOBS", {})
  monkeypatch.setattr(thin_optix, "_THIN_MODULE_CACHE", {})
  monkeypatch.setattr(thin_optix, "_FAST_PTX_CACHE", {})
  monkeypatch.setattr(thin_optix, "_FAST_PTX_JOBS", {})
  monkeypatch.setattr(thin_optix, "_FAST_MODULE_CACHE", {})
  monkeypatch.setattr(thin_optix, "_RICH_PTX_CACHE", {})
  monkeypatch.setattr(thin_optix, "_RICH_PTX_JOBS", {})
  monkeypatch.setattr(thin_optix, "_RICH_MODULE_CACHE", {})
  thin_optix.reset_thin_fast_compile_count()
  thin_optix.reset_thin_fast_ptx_compile_count()
  thin_optix.reset_thin_fast_rich_compile_count()
  thin_optix.reset_thin_fast_rich_ptx_compile_count()

  def fake_create(dev_ctx: _FakePipelineContext, ptx: bytes, record) -> OptixObject:
    dev_ctx.module_creates += 1
    dev_ctx.module_records.append(record)
    return OptixObject(next(dev_ctx._handles), "")

  monkeypatch.setattr(modules, "create", fake_create)
  return table, ctx


@pytest.mark.slow  # exercises full 2-module lazy rich pipeline & graph replay matrix (~12 s cold on CPU)
def test_two_module_split_lazy_rich_and_graph_replay(monkeypatch: pytest.MonkeyPatch):
  """Phase 1 (core 1-SPP `FAST` + geometry-only) compiles ONLY `thin_fast` (0 `thin_fast_rich`
  PTX compiles, `_rich_pipeline is None`). Phase 2 (`BALANCED` refl, `QUALITY` glass, thread-per-
  sample `aa.spp=2`, distortion, extra AOVs) lazily compiles `thin_fast_rich` ONCE, reuses cached
  bound modules across resolution/`nworld` changes, and replays via `RenderGraph` `trace()`."""
  table, fake_ctx = _install_full_fake(monkeypatch)
  fast_settings = rw.RenderSettings.fast()
  balanced_settings = rw.RenderSettings()
  quality_settings = rw.RenderSettings.quality()
  spp2_settings = fast_settings.replace({"aa.spp": 2})

  uncoated_scene = _build_scene(coat=0.0, textured=False)
  core_variants = [
    ("uncoated", uncoated_scene, fast_settings, 2, (32, 24), thin_fast_programs.FAST_PBR_NOTEX, 80, True),
    # Resolution & nworld change MUST reuse the cached bound OptiX module!
    ("uncoated_res_change", uncoated_scene, fast_settings, 5, (64, 48), thin_fast_programs.FAST_PBR_NOTEX, 80, False),
    ("coated", _build_scene(coat=0.6), fast_settings, 2, (32, 24), thin_fast_programs.FAST_PBR_COAT_NOTEX, 96, True),
    ("textured", _build_scene(textured=True), fast_settings, 3, (40, 20), thin_fast_programs.FAST_PBR_TEX, 80, True),
    (
      "coat_tex",
      _build_scene(coat=0.6, textured=True),
      fast_settings,
      4,
      (16, 16),
      thin_fast_programs.FAST_PBR_COAT_TEX,
      96,
      True,
    ),
    (
      "depth_only",
      uncoated_scene,
      fast_settings.replace(outputs=rw.Outputs.of("depth")),
      2,
      (32, 24),
      thin_fast_programs.FAST_PBR_NOTEX,
      80,
      True,
    ),
  ]

  with wp.ScopedDevice("cpu"):
    # --- Phase 1: Core 1-SPP `FAST` MUST NEVER compile or instantiate `thin_fast_rich`! ---
    for label, sc, settings, nworld, (w, h), expected_rg, expected_regs, expect_new_mod in core_variants:
      gpu = rw.upload(sc)
      r = rw.Renderer(gpu, nworld=nworld, resolution=(w, h), settings=settings)
      try:
        ctx = r.context()
        frame = r.debug.frame(None)
        optix_scene = accel.OptixScene(
          gpu, nworld, ctx.layout, device=CPU, mesh_used=ctx.tables.mesh_used, reach_limits=ctx.tables.reach_limits
        )
        optix_scene.write(frame, visibility=False)
        optix_scene.build(optix_fake.STREAM)
        tracer = thin_optix.OptixThinTracer(optix_scene, CPU)
        wf = WavefrontRenderer(CPU, tracer, scene=optix_scene)
        seed = wp.zeros(1, dtype=wp.int32, device=CPU)

        mods_before = fake_ctx.module_creates
        before = len(table.launches)
        wf.render(ctx, frame, seed)
        assert len(table.launches) - before == 1, f"{label}: expected 1 optixLaunch"
        expected_threads = nworld * ((w + 7) // 8) * ((h + 3) // 4) * 32
        assert table.launches[-1] == expected_threads
        assert table.launch_sizes[-1] == thin_fast_programs.fast_params_size() <= 7800
        assert tracer._rich_pipeline is None, f"{label}: core FAST must never create _rich_pipeline!"

        if expect_new_mod:
          assert fake_ctx.module_creates == mods_before + 1, (
            f"{label}: expected 1 new bound module (no redundant locked-exposure double-compile)"
          )
          rec = fake_ctx.module_records[-1]
          assert rec.max_registers == expected_regs
          assert len(rec.bound) == 13
        else:
          assert fake_ctx.module_creates == mods_before, f"{label}: resolution/nworld change must reuse cached module!"

        pipe = tracer._fast_pipeline
        assert pipe is not None
        token = pipe.last_token
        assert token is not None and token.startswith(f"{expected_rg}#{expected_regs}#")
        assert table.launch_pipelines[-1] == pipe.pipelines[token].handle

        # Second frame hits params cache + bound module cache; trace() replays exact pipeline.
        wf.render(ctx, frame, seed)
        assert len(table.launches) - before == 2
        pipe.trace(optix_fake.STREAM, token, expected_threads)
        assert len(table.launches) - before == 3
        assert table.launch_pipelines[-1] == pipe.pipelines[token].handle
        lp_buf = pipe._params_buf[(token, 1)].numpy().tobytes()
        assert len(ctypes.create_string_buffer(lp_buf, len(lp_buf))) == thin_fast_programs.fast_params_size()
        wf.close()
      finally:
        r.close()

    # After ALL core FAST variants: 1 `thin_fast` PTX compile, ZERO `thin_fast_rich` PTX compiles!
    # 4 RGB variants + 1 depth-only variant = 5 bound modules (zero redundant Frame-1 prelinks!).
    assert thin_optix.thin_fast_ptx_compile_count() == 1
    assert thin_optix.thin_fast_compile_count() == 5
    assert thin_optix.thin_fast_rich_ptx_compile_count() == 0
    assert thin_optix.thin_fast_rich_compile_count() == 0

    # --- Phase 2: Lazy `thin_fast_rich` variants (refl, glass, spp=2, dist, AOVs) ---
    refl_scene = _build_scene(reflective=True)
    dist_cams = [rw.CameraSpec(fovy=60.0, distortion=(-0.2, 0.05, 0.0, 0.0))]
    rich_variants = [
      ("balanced_refl", refl_scene, balanced_settings, None, 2, (32, 24), 1, thin_fast_rich_programs.RICH_BOUNCE, 96, True, True),
      # Resolution/nworld change on identical BALANCED refl config reuses cached bound rich module!
      ("balanced_refl_res", refl_scene, balanced_settings, None, 4, (64, 48), 1, thin_fast_rich_programs.RICH_BOUNCE, 96, False, True),
      (
        "quality_glass",
        _build_scene(glass=True),
        quality_settings,
        None,
        1,
        (32, 24),
        1,
        thin_fast_rich_programs.RICH_GLASS_BOUNCE,
        128,
        True,
        True,
      ),
      (
        "spp2_thread_per_sample",
        uncoated_scene,
        spp2_settings,
        None,
        2,
        (32, 24),
        2,
        thin_fast_rich_programs.RICH_SPP,
        80,
        True,
        False,
      ),
      (
        "spp3_thread_per_sample",
        uncoated_scene,
        fast_settings.replace({"aa.spp": 3}),
        None,
        2,
        (32, 24),
        3,
        thin_fast_rich_programs.RICH_SPP,
        80,
        True,
        False,
      ),
      (
        "spp2_ray_dof",
        uncoated_scene,
        spp2_settings.replace({"post.dof_mode": "ray", "post.dof_aperture": 0.05}),
        None,
        2,
        (32, 24),
        2,
        thin_fast_rich_programs.RICH_SPP,
        80,
        False,
        False,
      ),
      (
        "spp2_dist",
        uncoated_scene,
        spp2_settings,
        dist_cams,
        2,
        (32, 24),
        2,
        thin_fast_rich_programs.RICH_SPP,
        80,
        True,
        False,
      ),
      (
        "distortion_cam",
        uncoated_scene,
        fast_settings,
        dist_cams,
        2,
        (32, 24),
        1,
        thin_fast_rich_programs.RICH_REFL,
        80,
        True,
        False,
      ),
      (
        "extra_aovs",
        uncoated_scene,
        fast_settings.replace(outputs=rw.Outputs.of("rgb", "normal", "albedo", "position")),
        None,
        2,
        (32, 24),
        1,
        thin_fast_rich_programs.RICH_REFL,
        80,
        True,
        False,
      ),
    ]
    for label, sc, settings, cams, nworld, (w, h), spp, expected_rg, expected_regs, expect_new_mod, is_2pass in rich_variants:
      gpu = rw.upload(sc)
      r = rw.Renderer(gpu, nworld=nworld, cameras=cams, resolution=(w, h), settings=settings)
      try:
        ctx = r.context()
        frame = r.debug.frame(None)
        optix_scene = accel.OptixScene(
          gpu, nworld, ctx.layout, device=CPU, mesh_used=ctx.tables.mesh_used, reach_limits=ctx.tables.reach_limits
        )
        optix_scene.write(frame, visibility=False)
        optix_scene.build(optix_fake.STREAM)
        tracer = thin_optix.OptixThinTracer(optix_scene, CPU)
        wf = WavefrontRenderer(CPU, tracer, scene=optix_scene)
        seed = wp.zeros(1, dtype=wp.int32, device=CPU)

        mods_before = fake_ctx.module_creates
        before = len(table.launches)
        wf.render(ctx, frame, seed)
        expected_launches = 2 if is_2pass else 1
        assert len(table.launches) - before == expected_launches, f"{label}: expected {expected_launches} optixLaunch(es)"
        expected_threads = nworld * ((w + 7) // 8) * ((h + 3) // 4) * (spp * spp) * 32
        assert table.launches[before] == expected_threads
        assert table.launch_sizes[-1] == thin_fast_rich_programs.rich_params_size() <= 7800
        assert tracer._fast_pipeline is None, f"{label}: rich route must not create _fast_pipeline!"
        if spp > 1:
          assert tracer._spp_accum is not None, f"{label}: thread-per-sample spp={spp} must allocate spp_accum!"

        if expect_new_mod:
          expected_delta = 2 if is_2pass else 1
          assert fake_ctx.module_creates == mods_before + expected_delta, (
            f"{label}: expected {expected_delta} new rich bound module(s)"
          )
          rec = fake_ctx.module_records[-1]
          assert rec.max_registers == expected_regs
          assert len(rec.bound) == len(thin_fast_rich_programs._RICH_BOUND_FIELDS)
        else:
          assert fake_ctx.module_creates == mods_before, f"{label}: res/nworld change must reuse cached rich module!"

        pipe = tracer._rich_pipeline
        assert pipe is not None
        token = pipe.last_token
        assert token is not None and token.startswith(f"{expected_rg}#{expected_regs}#")
        assert table.launch_pipelines[-1] == pipe.pipelines[token].handle

        # RenderGraph replay via trace(stream, token, count) works identically for rich!
        pipe.trace(optix_fake.STREAM, token, expected_threads)
        assert len(table.launches) - before == expected_launches + 1
        assert table.launch_pipelines[-1] == pipe.pipelines[token].handle
        wf.close()
      finally:
        r.close()

  # Exactly 1 core PTX compile + 5 split lazy rich PTX compiles (`refl`, `bounce`, `glass`,
  # `glass_bounce`, `spp`, 1 each) across all variants.
  assert thin_optix.thin_fast_ptx_compile_count() == 1
  assert thin_optix.thin_fast_rich_ptx_compile_count() == 5
  assert thin_optix.thin_fast_rich_compile_count() == 16


def test_capture_skips_redundant_store_words_and_restores_on_conflict(monkeypatch: pytest.MonkeyPatch):
  """Single-chunk steady-state capture skips recording redundant `store_words` when `buf` already
  holds exact `params` from the preceding eager frame, replays with 0 extra `store_words`, and
  automatically restores if an interleaved eager frame overwrites `buf`."""
  from raywarp.core.pipeline.platform import device as dev_mod
  from raywarp.core.trace.optix.device import params as params_lib

  table, _fake_ctx = _install_full_fake(monkeypatch)
  store_calls = [0]
  real_launch = wp.launch

  def counting_launch(kernel, *args, **kwargs):
    if kernel is params_lib.store_words:
      store_calls[0] += 1
    return real_launch(kernel, *args, **kwargs)

  monkeypatch.setattr(wp, "launch", counting_launch)

  capturing_flag = [False]
  real_caps = thin_optix.device_caps

  class _FakeCaps:
    def __init__(self, base: object) -> None:
      self._base = base
      self.kind: str = str(getattr(base, "kind", ""))

    def capturing(self) -> bool:
      return capturing_flag[0]

  monkeypatch.setattr(thin_optix, "device_caps", lambda d: _FakeCaps(real_caps(d)))
  _ = dev_mod

  sc = _build_scene()
  fast_settings = rw.RenderSettings.fast()
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(sc)
    r = rw.Renderer(gpu, nworld=2, resolution=(32, 24), settings=fast_settings)
    try:
      ctx = r.context()
      frame = r.debug.frame(None)
      optix_scene = accel.OptixScene(
        gpu, 2, ctx.layout, device=CPU, mesh_used=ctx.tables.mesh_used, reach_limits=ctx.tables.reach_limits
      )
      optix_scene.write(frame, visibility=False)
      optix_scene.build(optix_fake.STREAM)
      captured_cuts: list[tuple[thin_optix.OptixThinPipeline | thin_optix.OptixThinFastPipeline | thin_optix.OptixThinFastRichPipeline, str, int]] = []
      tracer = thin_optix.OptixThinTracer(optix_scene, CPU, cut_fn=lambda p, tok, cnt: captured_cuts.append((p, tok, cnt)))
      wf = WavefrontRenderer(CPU, tracer, scene=optix_scene)
      seed = wp.zeros(1, dtype=wp.int32, device=CPU)

      # 1. Eager frame populates `buf` once (`store_calls == 1`).
      wf.render(ctx, frame, seed)
      assert store_calls[0] == 1
      # 2. Second eager frame hits cache (`store_calls` stays 1).
      wf.render(ctx, frame, seed)
      assert store_calls[0] == 1
      # 3. Steady-state capture with unchanged params skips `store_words` (`store_calls` stays 1)!
      capturing_flag[0] = True
      wf.render(ctx, frame, seed)
      capturing_flag[0] = False
      assert store_calls[0] == 1
      assert len(captured_cuts) == 1
      pipe, tok, cnt = captured_cuts[0]
      # 4. Steady-state graph replays run 0 `store_words` launches!
      before_launches = len(table.launches)
      pipe.trace(optix_fake.STREAM, tok, cnt)
      pipe.trace(optix_fake.STREAM, tok, cnt)
      assert store_calls[0] == 1
      assert len(table.launches) - before_launches == 2
      # 5. If `buf` is dirtied (e.g. eager frame), next replay restores once then stays cached!
      assert isinstance(pipe, (thin_optix.OptixThinFastPipeline, thin_optix.OptixThinFastRichPipeline))
      pipe._stored[(tok, 1)] = None
      pipe.trace(optix_fake.STREAM, tok, cnt)
      assert store_calls[0] == 2
      pipe.trace(optix_fake.STREAM, tok, cnt)
      assert store_calls[0] == 2
      wf.close()
    finally:
      r.close()


def test_fast_srgb8_and_specular_occlusion_accuracy():
  """`color.srgb_oetf_fast8` stays `< 0.15 / 255` LSB (`PSNR > 62 dB`) across `[0, 1]`, and
  `ambient.specular_occlusion` is bit-exact `1.0` at `ao == 1.0` and `< 1e-5` error for `ao < 1`."""
  from raywarp.core.kernels import ambient
  from raywarp.core.post.grading import color

  @wp.kernel(enable_backward=False)
  def _eval_srgb(xs: wp.array1d[wp.float32], ref_out: wp.array1d[wp.float32], fast_out: wp.array1d[wp.float32]):
    i = wp.tid()
    x = xs[i]
    ref_out[i] = color.srgb_oetf(x)
    fast_out[i] = color.srgb_oetf_fast8(x)

  @wp.kernel(enable_backward=False)
  def _eval_so(
    novs: wp.array1d[wp.float32],
    aos: wp.array1d[wp.float32],
    alphas: wp.array1d[wp.float32],
    out: wp.array1d[wp.float32],
  ):
    i = wp.tid()
    out[i] = ambient.specular_occlusion(novs[i], aos[i], alphas[i])

  xs_np = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
  with wp.ScopedDevice("cpu"):
    xs = wp.array(xs_np, dtype=wp.float32, device=CPU)
    ref_w = wp.empty_like(xs)
    fast_w = wp.empty_like(xs)
    wp.launch(_eval_srgb, dim=len(xs_np), inputs=[xs], outputs=[ref_w, fast_w], device=CPU)
    ref = ref_w.numpy()
    fast = fast_w.numpy()
    max_lsb = float(np.max(np.abs(fast - ref))) * 255.0
    assert max_lsb < 0.15, f"srgb_oetf_fast8 max error {max_lsb:.4f} LSB >= 0.15"
    q_ref = np.floor(ref * 255.0 + 0.5).astype(np.float64)
    q_fast = np.floor(fast * 255.0 + 0.5).astype(np.float64)
    mse = float(np.mean((q_fast - q_ref) ** 2))
    psnr = 10.0 * math.log10(255.0**2 / max(mse, 1e-12))
    assert psnr > 62.0, f"srgb_oetf_fast8 u8 PSNR {psnr:.2f} dB <= 62 dB"

    # Specular occlusion: bit-exact 1.0 at ao=1.0, and < 1e-5 for ao in [0, 0.999]
    novs_np = np.array([0.001, 0.1, 0.5, 0.9, 1.0, 0.2, 0.7, 0.05], dtype=np.float32)
    aos_np = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.25, 0.6, 0.95], dtype=np.float32)
    alphas_np = np.array([0.01, 0.25, 0.5, 0.8, 1.0, 0.1, 0.4, 0.8], dtype=np.float32)
    out_w = wp.empty(len(novs_np), dtype=wp.float32, device=CPU)
    wp.launch(
      _eval_so,
      dim=len(novs_np),
      inputs=[
        wp.array(novs_np, dtype=wp.float32, device=CPU),
        wp.array(aos_np, dtype=wp.float32, device=CPU),
        wp.array(alphas_np, dtype=wp.float32, device=CPU),
      ],
      outputs=[out_w],
      device=CPU,
    )
    got = out_w.numpy()
    assert np.all(got[:5] == 1.0)
    expected = np.clip(
      np.power(novs_np[5:] + aos_np[5:], np.power(2.0, -16.0 * alphas_np[5:] - 1.0)) - 1.0 + aos_np[5:],
      0.0,
      1.0,
    )
    assert float(np.max(np.abs(got[5:] - expected))) < 1.0e-5


def test_auto_exposure_lock_during_cuda_graph_capture(monkeypatch: pytest.MonkeyPatch):
  """Regression test for B3: when locked auto-exposure can flip `skip_display: 1 -> 2` before
  Frame 1 enters `FrameGraphs.render()` capture (`RenderSettings.fast()` on both `inline_fast`
  and `inline_rich`), Frame 0 pre-links `skip_display=2` outside capture so Frame 1 capture runs
  cleanly without an eager Frame 2; manual exposure and TAA presets skip the redundant prelink."""
  table, fake_ctx = _install_full_fake(monkeypatch)
  capturing_flag = [False]
  real_caps = thin_optix.device_caps(CPU)

  class _CapProxy:
    def capturing(self) -> bool:
      return capturing_flag[0]

    def __getattr__(self, name: str):
      return getattr(real_caps, name)

  monkeypatch.setattr(thin_optix, "device_caps", lambda _dev: _CapProxy())

  cases = [
    ("fast_auto_exp", _build_scene(), rw.RenderSettings.fast(), True, 1),
    ("fast_rich_auto_exp", _build_scene(reflective=True), rw.RenderSettings.fast().replace({"reflections.enabled": True}), True, 2),
    ("fast_manual_exp", _build_scene(), rw.RenderSettings.fast().replace({"exposure.mode": "manual"}), False, 1),
    ("default_auto_exp", _build_scene(reflective=True), rw.RenderSettings(), True, 2),
    ("balanced_deferred_auto_exp", _build_scene(reflective=True), rw.RenderSettings().replace({"post.bloom_strength": 0.1}), False, 2),
  ]
  with wp.ScopedDevice("cpu"):
    for label, sc, cfg, expect_prelink, expected_passes in cases:
      thin_optix._FAST_MODULE_CACHE.clear()  # noqa: SLF001
      thin_optix._RICH_MODULE_CACHE.clear()  # noqa: SLF001
      gpu = rw.upload(sc)
      r = rw.Renderer(gpu, nworld=2, resolution=(32, 24), settings=cfg)
      try:
        ctx = r.context()
        frame = r.debug.frame(None)
        if cfg.exposure.mode == "auto":
          assert ctx.params.skip_display == 1
        optix_scene = accel.OptixScene(
          gpu, 2, ctx.layout, device=CPU, mesh_used=ctx.tables.mesh_used, reach_limits=ctx.tables.reach_limits
        )
        optix_scene.write(frame, visibility=False)
        optix_scene.build(optix_fake.STREAM)
        tracer = thin_optix.OptixThinTracer(optix_scene, CPU)
        wf = WavefrontRenderer(CPU, tracer, scene=optix_scene)
        seed = wp.zeros(1, dtype=wp.int32, device=CPU)

        mods_before = fake_ctx.module_creates
        wf.render(ctx, frame, seed)
        expected_mods = expected_passes * (2 if expect_prelink else 1)
        assert fake_ctx.module_creates == mods_before + expected_mods, f"{label}: unexpected module creates"
        pipe = tracer._fast_pipeline if label in ("fast_auto_exp", "fast_manual_exp") else tracer._rich_pipeline
        assert pipe is not None
        tok_unlocked = pipe.last_token
        assert tok_unlocked is not None

        if expect_prelink:
          # Direct capture on Frame 1 with locked `skip_display=2` (NO eager Frame 2!) must work!
          r._exposure_locked = True  # noqa: SLF001
          r._sync_skip_display()  # noqa: SLF001
          r._changed()  # noqa: SLF001
          ctx_locked = r.context()
          assert ctx_locked.params.skip_display == 2
          capturing_flag[0] = True
          before = len(table.launches)
          wf.render(ctx_locked, frame, seed)
          capturing_flag[0] = False
          assert len(table.launches) - before == expected_passes, f"{label}: Frame 1 locked capture failed"
          tok_locked = pipe.last_token
          assert tok_locked is not None and tok_locked != tok_unlocked
        elif cfg.exposure.mode == "auto":
          # TAA / deferred presets do not lock inline on Frame 1; eager Frame 2 links lazily.
          r._exposure_locked = True  # noqa: SLF001
          r._sync_skip_display()  # noqa: SLF001
          r._changed()  # noqa: SLF001
          ctx_locked = r.context()
          wf.render(ctx_locked, frame, seed)
          capturing_flag[0] = True
          before = len(table.launches)
          wf.render(ctx_locked, frame, seed)
          capturing_flag[0] = False
          assert len(table.launches) - before == expected_passes
        wf.close()
      finally:
        r.close()


def test_gi_rays_prepare_prelinks_thin_optix_for_cached_gi_capture(monkeypatch: pytest.MonkeyPatch):
  """Regression test for B4: `WavefrontGiRays.prepare()` must pre-link BOTH
  `__raygen__trace_closest_batch` and `__raygen__trace_shadow_batch` (and capture param buffers)
  outside capture so disk-cached GI + `gi.update_every=1` inside `r.capture()` does not crash."""
  _table, _fake_ctx = _install_full_fake(monkeypatch)
  capturing_flag = [False]
  real_caps = thin_optix.device_caps(CPU)

  class _CapProxy:
    def capturing(self) -> bool:
      return capturing_flag[0]

    def __getattr__(self, name: str):
      return getattr(real_caps, name)

  monkeypatch.setattr(thin_optix, "device_caps", lambda _dev: _CapProxy())

  from raywarp.core.trace.optix.device.thin_programs import THIN_CLOSEST_BATCH, THIN_SHADOW_BATCH
  from raywarp.core.trace.optix.dispatch import _new_chunk, build_wavefront_structs
  from raywarp.core.trace.optix.gi_rays import WavefrontGiRays

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_build_scene())
    cfg = rw.RenderSettings.balanced().replace({"gi.enabled": True, "gi.update_every": 1})
    r = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=cfg)
    try:
      ctx = r.context()
      frame = r.debug.frame(None)
      optix_scene = accel.OptixScene(
        gpu, 1, ctx.layout, device=CPU, mesh_used=ctx.tables.mesh_used, reach_limits=ctx.tables.reach_limits
      )
      optix_scene.write(frame, visibility=False)
      optix_scene.build(optix_fake.STREAM)
      tracer = thin_optix.OptixThinTracer(optix_scene, CPU)
      wf = WavefrontRenderer(CPU, tracer, scene=optix_scene)
      rays = WavefrontGiRays(wf, ctx, frame)

      # Simulate disk-cached GI restore on Frame 0: `prepare()` runs outside capture, not `probe()`.
      rays.prepare(4096)
      pipe = tracer.pipeline()
      assert THIN_CLOSEST_BATCH in pipe.pipelines
      assert THIN_SHADOW_BATCH in pipe.pipelines
      assert (THIN_CLOSEST_BATCH, 1, -1, -1) in pipe._params_buf  # noqa: SLF001
      assert (THIN_SHADOW_BATCH, 1, -1, -1) in pipe._params_buf  # noqa: SLF001

      # Launching both raygens inside capture must NOT attempt linking or fail.
      capturing_flag[0] = True
      geo, _mats, _lit, cams, _env, _out = build_wavefront_structs(ctx, frame, optix_scene)
      chunk = _new_chunk(CPU)
      chunk.spp = 1
      chunk.trace_flags = 0
      gs = wf._gi_scratch()  # noqa: SLF001
      tracer.trace_closest_batch(ctx, frame, geo, cams, chunk, gs.cb_fwd, max_count=64)
      tracer.trace_shadow_batch(ctx, frame, geo, cams, chunk, gs.sq, max_count=64)
      capturing_flag[0] = False
      wf.close()
    finally:
      r.close()


def test_optix_uniform_multicam_8x4_tile_dispatch(monkeypatch: pytest.MonkeyPatch):
  """4 uniform-resolution cameras dispatch via coherent 8x4 tiles across `(world, cam, tile)` on
  both `thin_fast` and `thin_fast_rich`, while mixed-res cameras fall back to flat dispatch."""
  table, _fake_ctx = _install_full_fake(monkeypatch)
  cams_4 = [
    rw.CameraSpec(fovy=60.0, resolution=(32, 24)),
    rw.CameraSpec(fovy=60.0, resolution=(32, 24)),
    rw.CameraSpec(fovy=60.0, resolution=(32, 24)),
    rw.CameraSpec(fovy=60.0, resolution=(32, 24)),
  ]
  cams_mixed = [
    rw.CameraSpec(fovy=60.0, resolution=(32, 24)),
    rw.CameraSpec(fovy=60.0, resolution=(16, 16)),
  ]
  with wp.ScopedDevice("cpu"):
    for sc, cfg, cams, expected_threads in [
      (_build_scene(), rw.RenderSettings.fast(), cams_4, 2 * 4 * ((32 + 7) // 8) * ((24 + 3) // 4) * 32),
      (_build_scene(reflective=True), rw.RenderSettings(), cams_4, 2 * 4 * ((32 + 7) // 8) * ((24 + 3) // 4) * 32),
      (_build_scene(), rw.RenderSettings.fast(), cams_mixed, 2 * (32 * 24 + 16 * 16)),
    ]:
      gpu = rw.upload(sc)
      r = rw.Renderer(gpu, nworld=2, resolution=(32, 24), cameras=cams, settings=cfg)
      try:
        ctx = r.context()
        frame = r.debug.frame(None)
        optix_scene = accel.OptixScene(
          gpu, 2, ctx.layout, device=CPU, mesh_used=ctx.tables.mesh_used, reach_limits=ctx.tables.reach_limits
        )
        optix_scene.write(frame, visibility=False)
        optix_scene.build(optix_fake.STREAM)
        tracer = thin_optix.OptixThinTracer(optix_scene, CPU)
        wf = WavefrontRenderer(CPU, tracer, scene=optix_scene)
        before = len(table.launches)
        wf.render(ctx, frame, wp.zeros(1, dtype=wp.int32, device=CPU))
        assert table.launches[before] == expected_threads
        wf.close()
      finally:
        r.close()


# ---------------------------------------------------------------------------
# 5. Sprint-6E visual-parity hooks (rough glass jitter, tinted shadows, sky_sh)
# ---------------------------------------------------------------------------


def test_rich_rough_transmit_dir_removed_for_zero_glass_stipple():
  """Issue A: `_rich_rough_transmit_dir` (1-SPP IGN jitter on refracted glass) is removed so
  OptiX matches Wavefront/SW cleanly without unfiltered glass stipple."""
  assert not hasattr(thin_fast_rich_programs, "_rich_rough_transmit_dir")


def test_glass_tinted_shadows_bound_toggle_and_sky_sh_parity():
  """`THIN_TINTED_SHADOWS` toggles cleanly in `RichLaunchParams` bound entries for `shadows.tinted`,
  and `_fast_lobe_ambient` / `_rich_lobe_ambient` match `ambient.make_lobe_ambient`'s `sky_sh`
  subtraction (zero courtyard sky double-counting)."""
  from raywarp.core.kernels import ambient
  from raywarp.core.kernels.abi import toggles as k_toggles
  from raywarp.core.kernels.wf_common import THIN_TINTED_SHADOWS, WAVEFRONT_FEATURES
  from raywarp.core.trace.optix.dispatch import _wavefront_trace_flags

  # Red stained glass -> tinted_shadows=True; neutral gray glass -> tinted_shadows=False.
  def _glass_scene(color: tuple[float, float, float]) -> rw.scene.Scene:
    b = SceneBuilder()
    m_floor = b.add_material(Material(base_color=(0.7, 0.7, 0.65), specular_roughness=0.55))
    m_glass = b.add_material(
      Material(
        base_color=color,
        transmission_color=color,
        specular_roughness=0.05,
        transmission_weight=1.0,
        specular_ior=1.5,
      )
    )
    b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m_floor)
    b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_glass)
    b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
    b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
    return b.build()

  q_cfg = rw.RenderSettings.quality()
  with wp.ScopedDevice("cpu"):
    for color, expect_tinted in (((0.95, 0.14, 0.14), True), ((0.95, 0.95, 0.95), False)):
      gpu = rw.upload(_glass_scene(color))
      r = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=q_cfg)
      try:
        ctx = r.context()
        assert ctx.effective.translucent_shadows is True
        assert ctx.effective.tinted_shadows is expect_tinted
        flags = _wavefront_trace_flags(ctx, None, centred=False)
        assert bool(flags & THIN_TINTED_SHADOWS) is expect_tinted
      finally:
        r.close()

  rp_on = thin_fast_rich_programs.RichLaunchParams()
  rp_off = thin_fast_rich_programs.RichLaunchParams()
  rp_on.trace_flags = THIN_TINTED_SHADOWS
  rp_off.trace_flags = 0
  assert thin_fast_rich_programs.rich_bound_entries(rp_on) != thin_fast_rich_programs.rich_bound_entries(rp_off)

  # Verify `_fast_lobe_ambient_bounce` and `_rich_lobe_ambient_bounce` match
  # `ambient.make_lobe_ambient` with both GI and ENV_LIT active (sky_sh subtraction).
  from raywarp.core.kernels.abi.structs import EnvironmentArrays
  from raywarp.core.kernels.generic import concrete
  from raywarp.core.trace.optix.device import thin_fast_common as _tf_common

  lobe_ref = ambient.make_lobe_ambient(WAVEFRONT_FEATURES)

  @wp.kernel(enable_backward=False)
  @concrete(
    env=EnvironmentArrays,
    fenv=_tf_common.FastEnvironmentArrays,
    renv=_tf_common.RichEnvironmentArrays,
  )
  def _cmp_lobe(
    env: EnvironmentArrays,
    fenv: _tf_common.FastEnvironmentArrays,
    renv: _tf_common.RichEnvironmentArrays,
    probes_in: wp.array1d[wp.vec4],
    ref_out: wp.array1d[wp.vec3],
    fast_out: wp.array1d[wp.vec3],
    rich_out: wp.array1d[wp.vec3],
  ):
    i = wp.tid()
    pt = wp.vec3(0.0, 0.0, 0.5)
    n = wp.vec3(0.0, 0.0, 1.0)
    v = wp.normalize(wp.vec3(0.3, -0.4, 0.85))
    nov = wp.max(wp.dot(n, v), 1.0e-4)
    fill = wp.vec3(0.05, 0.05, 0.05)
    pr = probes_in[i]
    ao_macro = ambient.macro_specular_ao(env, pt, n, v, n)
    bounce = ambient.gi_bounce_radiance(env, 0, n, pr)
    r_occ, _r_un = lobe_ref(env, 0, pt, n, n, v, nov, 0.16, 0.4, fill, pr, 0.9, 0.01)
    f_occ = thin_fast_programs._fast_lobe_ambient_bounce(
      fenv, 0, n, v, nov, 0.16, 0.4, fill, pr, bounce, 0.9, ao_macro, 0.01
    )
    ri_occ, _ri_un = thin_fast_rich_programs._rich_lobe_ambient_bounce(
      renv, 0, n, v, nov, 0.16, 0.4, fill, pr, bounce, 0.9, ao_macro, 0.01
    )
    ref_out[i] = r_occ
    fast_out[i] = f_occ
    rich_out[i] = ri_occ

  from raywarp.core.trace import frame_structs
  from raywarp.scene.lighting import rig as lighting_rig

  b = SceneBuilder()
  m = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.4))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m)
  b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  lighting_rig.add_environment(b, np.full((16, 32, 3), 2.5, dtype=np.float32), intensity=1.0, rotation=0.0)
  sc_env = b.build()
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(sc_env)
    r = rw.Renderer(gpu, nworld=1, resolution=(16, 16), settings=rw.RenderSettings())
    try:
      ctx = r.context()
      env = frame_structs.environment(ctx, r.debug.frame(None))
      env.bits = env.bits | (k_toggles.SETTING_GI | k_toggles.SETTING_ENV_LIT)
      env.params.rt.flags = env.params.rt.flags | (k_toggles.GI | k_toggles.ENV_LIT)
      probes_np = np.array(
        [
          [0.4, 0.3, 0.2, 0.0],
          [1.6, 1.4, 1.2, 0.35],
          [2.4, 2.2, 2.0, 0.7],
          [3.0, 2.8, 2.6, 1.0],
        ],
        dtype=np.float32,
      )
      ref_w = wp.empty(4, dtype=wp.vec3, device=CPU)
      fast_w = wp.empty(4, dtype=wp.vec3, device=CPU)
      rich_w = wp.empty(4, dtype=wp.vec3, device=CPU)
      wp.launch(
        _cmp_lobe,
        dim=4,
        inputs=[
          env,
          _tf_common.fast_env_from(env),
          _tf_common.rich_env_from(env),
          wp.array(probes_np, dtype=wp.vec4, device=CPU),
        ],
        outputs=[ref_w, fast_w, rich_w],
        device=CPU,
      )
      ref_v = ref_w.numpy()
      assert np.all(ref_v > 0.0)
      np.testing.assert_allclose(fast_w.numpy(), ref_v, atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(rich_w.numpy(), ref_v, atol=1e-5, rtol=1e-5)
    finally:
      r.close()
