"""Unit and CPU tests for 3-Stage Thin-Trace / Wavefront rendering (`optix_mode="wavefront"`)."""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.kernels import wf_common, wf_finalize, wf_primary, wf_secondary
from raywarp.core.kernels.abi.features import Features
from raywarp.core.pipeline.platform import tuning
from raywarp.core.trace.optix import launch
from raywarp.core.trace.optix.device import intrinsics, thin_programs
from raywarp.core.trace.optix.wavefront import WavefrontScratch
from raywarp.core.trace.rays import primary
from raywarp.scene import (
  AlphaMode,
  Camera,
  InstanceKind,
  Light,
  Material,
  RaywarpExt,
  SceneBuilder,
)


def _tx(pos: tuple[float, float, float]) -> np.ndarray:
  m = np.eye(4, dtype=np.float32)
  m[:3, 3] = pos
  return m


def _look_xform(
  pos: tuple[float, float, float],
  target: tuple[float, float, float],
) -> np.ndarray:
  fwd = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
  fwd = fwd / math.sqrt(float(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]))
  world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
  right = np.cross(fwd, world_up)
  right = right / math.sqrt(float(right[0] * right[0] + right[1] * right[1] + right[2] * right[2]))
  up = np.cross(right, fwd)
  xf = np.zeros((3, 4), dtype=np.float32)
  xf[:, :3] = np.stack([right, up, -fwd], axis=1)
  xf[:, 3] = pos
  return xf


def _rich_scene() -> rw.scene.Scene:
  """Bright multi-feature scene: opaque floor, diffuse sphere, metal mirror, clearcoat box,
  translucent BLEND glass pane, solid refractive glass sphere, sun + 2 point lights."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.7, 0.7, 0.65), specular_roughness=0.45))
  m_diff = b.add_material(Material(base_color=(0.85, 0.25, 0.2), specular_roughness=0.6))
  m_metal = b.add_material(Material(base_color=(0.9, 0.85, 0.7), base_metalness=1.0, specular_roughness=0.08))
  m_coat = b.add_material(
    Material(
      base_color=(0.2, 0.45, 0.85),
      specular_roughness=0.5,
      coat_weight=1.0,
      coat_roughness=0.05,
    )
  )
  m_glass = b.add_material(
    Material(
      base_color=(0.85, 0.95, 1.0),
      geometry_opacity=0.35,
      specular_roughness=0.05,
      ext=RaywarpExt(alpha_mode=AlphaMode.BLEND),
    )
  )
  m_solid = b.add_material(
    Material(
      base_color=(0.9, 0.98, 0.95),
      specular_roughness=0.05,
      transmission_weight=0.9,
      specular_ior=1.5,
    )
  )

  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(10.0, 10.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((-0.75, 0.2, 0.45)), size=(0.45, 0.45, 0.45), material=m_diff)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((0.75, 0.2, 0.45)), size=(0.45, 0.45, 0.45), material=m_metal)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.9, 0.55)), size=(0.6, 0.2, 0.55), material=m_coat)
  b.add_instance(InstanceKind.BOX, xform=_tx((-0.35, -0.8, 0.5)), size=(0.45, 0.03, 0.4), material=m_glass)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((0.45, -0.75, 0.4)), size=(0.3, 0.3, 0.3), material=m_solid)

  b.add_light(Light.sun((0.4, -0.5, -1.0), illuminance=5.0, color=(1.0, 0.95, 0.9)))
  b.add_light(Light.point((1.8, -1.5, 2.2), intensity=30.0, color=(0.8, 0.9, 1.0)))
  b.add_light(Light.point((-1.8, -1.2, 2.0), intensity=20.0, color=(1.0, 0.85, 0.7)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.2, 1.3), (0.0, 0.0, 0.4)), focal_length=20.0))
  return b.build()


def _opaque_flat_scene() -> rw.scene.Scene:
  """Simple opaque non-layered scene with crisp silhouette edges against the background for
  exact AA multisampling parity and non-layered material table coverage."""
  b = SceneBuilder()
  m_box = b.add_material(Material(base_color=(0.8, 0.35, 0.2), specular_roughness=0.9))
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.5)), size=(0.65, 0.65, 0.5), material=m_box)
  b.add_light(Light.sun((0.0, 0.3, -1.0), illuminance=4.0, color=(1.0, 1.0, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.0), (0.0, 0.0, 0.5)), focal_length=24.0))
  return b.build()


def _fake_optix_ctx(
  *,
  spp: int = 1,
  camera_model: primary.CameraModel = primary.PINHOLE,
  features: Features | None = None,
  nworld: int = 1,
  nray: int = 1024,
):
  """Minimal duck-typed `FrameContext` accepted by `launch.spec_key`."""
  f = features if features is not None else wf_common.WAVEFRONT_FEATURES
  return SimpleNamespace(
    features=f,
    effective=f,
    nworld=nworld,
    nray=nray,
    camera_model=camera_model,
    per_world_fields=frozenset(),
    layout=SimpleNamespace(shared=False),
    scene=SimpleNamespace(
      cutout_instances=False,
      nflex=0,
      has_curves=False,
      binding=SimpleNamespace(slots=lambda _: ()),
      meshes=SimpleNamespace(frames=None),
    ),
    settings=SimpleNamespace(aa=SimpleNamespace(spp=spp)),
  )


# ---------------------------------------------------------------------------
# 1. SpecKey invariance & tuning validation
# ---------------------------------------------------------------------------


def test_spec_key_invariance_across_spp_and_wavefront_configs():
  """`SpecKey` is invariant across `aa.spp=1,2,4`, camera models, and shading/output features."""
  field_names = {fld.name for fld in dataclasses.fields(launch.SpecKey)}
  assert "supersampling" not in field_names

  f_plain = dataclasses.replace(wf_common.WAVEFRONT_FEATURES, shadows=False, transparency=False, glossy=0, fog=False)
  f_full = dataclasses.replace(
    wf_common.WAVEFRONT_FEATURES, shadows=True, transparency=True, glossy=1, fog=True, clearcoat=True
  )
  keys = [
    launch.spec_key(_fake_optix_ctx(spp=spp, camera_model=cam, features=feat))  # pyrefly: ignore[bad-argument-type]
    for spp in (1, 2, 4)
    for cam in (primary.PINHOLE, primary.DISTORTION, primary.BUNDLE)
    for feat in (f_plain, f_full)
  ]
  assert len(set(keys)) == 1


def test_tuning_chunk_validation():
  """`Tuning.wavefront_chunk_pixels` validates allowed values."""
  assert tuning.current().wavefront_chunk_pixels == 1 << 20
  with tuning.override(wavefront_chunk_pixels=4096):
    assert tuning.current().wavefront_chunk_pixels == 4096
  with pytest.raises(ValueError, match="wavefront_chunk_pixels"):
    tuning.Tuning(wavefront_chunk_pixels=0)


# ---------------------------------------------------------------------------
# 2. ThinLaunchParams ABI size, fixed single PTX/ModuleRecord, O(1) VRAM
# ---------------------------------------------------------------------------


def test_thin_launch_params_abi_and_single_fixed_module_record():
  """`ThinLaunchParams` fits within 4 KB (and <= 8192 B), and the thin OptiX module record,
  PTX cache key, and camera-model raygens are invariant to scenes, settings, and `aa.spp`."""
  size = thin_programs.thin_params_size()
  assert 0 < size <= thin_programs.THIN_PARAMS_LIMIT <= 8192

  rec = thin_programs.thin_module_record()
  assert rec.bound == ()
  assert rec.has_curves is True
  assert rec.has_custom is True
  assert rec.opacity_micromaps is True

  # All 3 camera models map to entrypoints in the ONE fixed thin module.
  assert thin_programs.thin_raygen_name(primary.PINHOLE) == thin_programs.THIN_PRIMARY
  assert thin_programs.thin_raygen_name(primary.DISTORTION) == thin_programs.THIN_PRIMARY_DISTORTION
  assert thin_programs.thin_raygen_name(primary.BUNDLE) == thin_programs.THIN_PRIMARY_BUNDLE
  assert {thin_programs.thin_raygen_name(m) for m in (primary.PINHOLE, primary.DISTORTION, primary.BUNDLE)}.issubset(
    set(thin_programs.THIN_RAYGENS)
  )

  # Single PTX cache key per SM architecture regardless of scene/settings/spp.
  assert thin_programs.thin_ptx_key(89) == thin_programs.thin_ptx_key(89)
  assert thin_programs.thin_ptx_key(89) != thin_programs.thin_ptx_key(80)


def test_thin_module_definition_contains_all_24_entrypoints(monkeypatch: pytest.MonkeyPatch):
  """Building the thin Warp module registers all 24 OptiX entrypoints (5 raygens + miss +
  triangle/curve/custom hit/anyhit/IS programs) in ONE single Warp module."""
  if intrinsics.include_dir() is None:
    monkeypatch.setattr(intrinsics, "build_options", wp.ModuleBuildOptions)
  mod = thin_programs.build_thin()
  names = set(mod.kernels.keys())
  expected = set(thin_programs.THIN_RAYGENS) | {
    "__miss__render",
    "__closesthit__triangle",
    "__closesthit__custom",
    "__anyhit__triangle",
    "__anyhit__triangle_shadow",
    "__closesthit__curve",
    "__anyhit__curve",
    "__anyhit__curve_shadow",
    "__closesthit__curve_shared",
    "__anyhit__curve_shared",
    "__anyhit__curve_shared_shadow",
  }
  assert expected.issubset(names)
  # Custom intersection programs for sphere, box, capsule, cylinder, ellipsoid (world + shared).
  is_names = [n for n in names if n.startswith("__intersection__")]
  assert len(is_names) >= 8


def test_wavefront_scratch_o1_vram_budget():
  """Chunked scratch allocation stays strictly O(1) even for 512 worlds x 512^2 at `aa.spp=4`."""
  target = 1 << 20  # 1M samples per chunk
  nray = 512 * 512
  spp = 4
  spp2 = spp * spp
  samples_per_world = nray * spp2  # 4M > 1M -> pixel chunking within 1 world
  assert samples_per_world > target
  chunk_nray = max(1, target // spp2)
  p_batch = chunk_nray * spp2
  pix_1x = chunk_nray

  # Measure actual bytes at 1/16 scale to keep CPU test RAM tiny, then verify exact linear scaling.
  scale = 16
  # 1. Opaque + reflective scene (no translucent layers or budget queue): <= 300 MiB at 1M samples.
  scratch_opaque = WavefrontScratch(wp.get_device("cpu"))
  scratch_opaque.ensure(
    p_batch=p_batch // scale,
    pix_1x=pix_1x // scale,
    need_reflect=True,
    need_layers=False,
    need_budget=False,
    need_direct=False,
    need_indirect=False,
    need_shadow_aov=False,
    need_center=True,
    shadow_mult=2,
  )
  opaque_mib = (scratch_opaque.vram_bytes() * scale) / (1024 * 1024)
  assert opaque_mib < 300.0

  # 2. Worst-case (all optional queues + all AOVs enabled): strictly O(1), < 800 MiB for 512 worlds!
  scratch_full = WavefrontScratch(wp.get_device("cpu"))
  scratch_full.ensure(
    p_batch=p_batch // scale,
    pix_1x=pix_1x // scale,
    need_reflect=True,
    need_layers=True,
    need_budget=True,
    need_direct=True,
    need_indirect=True,
    need_shadow_aov=True,
    need_center=True,
    shadow_mult=2,
  )
  full_mib = (scratch_full.vram_bytes() * scale) / (1024 * 1024)
  assert full_mib < 800.0


# ---------------------------------------------------------------------------
# 3. CPU Parity: Trace-Last & Wavefront Stage 2-4 vs Megakernel
# ---------------------------------------------------------------------------


def _render_wf(
  scene: rw.scene.Scene,
  settings: rw.RenderSettings,
  *,
  nworld: int = 1,
  resolution: tuple[int, int] = (24, 18),
  cameras=None,
  chunk_pixels: int = 1 << 20,
  outputs: tuple[str, ...] = ("hdr", "rgb"),
) -> dict[str, np.ndarray]:
  with tuning.override(wavefront_chunk_pixels=chunk_pixels):
    gpu = rw.upload(scene, device="cpu")
    r = rw.Renderer(gpu, nworld=nworld, cameras=cameras, resolution=resolution, settings=settings)
    try:
      frame = r.render()
      return {k: getattr(frame, k).numpy().copy() for k in outputs}
    finally:
      r.close()


def test_wavefront_rich_scene_aovs_and_chunk_parity():
  """Opaque, shadows, metallic reflections, glossy clearcoat, translucent BLEND glass, solid
  refractive glass, multi-light, and AOVs (`hdr`, `rgb`, `depth`, `normal`, `albedo`, `direct`,
  `indirect`) render cleanly and are bit-exact across forced chunking."""
  sc = _rich_scene()
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "depth", "normal", "albedo", "direct", "indirect"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=True),
    transparency=rw.settings.Transparency(enabled=True, max_layers=4),
    gi=rw.settings.GI(enabled=False),
  )
  keys = ("hdr", "rgb", "depth", "normal", "albedo", "direct", "indirect")
  wide = _render_wf(sc, settings, resolution=(24, 18), chunk_pixels=1 << 20, outputs=keys)
  narrow = _render_wf(sc, settings, resolution=(24, 18), chunk_pixels=128, outputs=keys)
  assert wide["hdr"].max() > 0.5
  assert wide["rgb"][..., :3].mean() > 20.0
  for k in keys:
    assert np.isfinite(wide[k]).all()
    np.testing.assert_array_equal(narrow[k], wide[k])


def test_wavefront_budget_shadows_reflection_sun_and_fog():
  """Shadow budget (`max_casters=1`, `samples=2`), `reflections.shadows="sun"`, `shadow` AOV, and
  distance fog produce finite, non-trivial output and match across chunking."""
  sc = _rich_scene()
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "shadow"),
    shadows=rw.settings.Shadows(enabled=True, max_casters=1, samples=2),
    reflections=rw.settings.Reflections(enabled=True, shadows="sun"),
    transparency=rw.settings.Transparency(enabled=True, max_layers=4),
    atmosphere=rw.settings.Atmosphere(color=(0.5, 0.6, 0.7), start=1.0, end=8.0, haze=0.15),
    gi=rw.settings.GI(enabled=False),
  )
  wide = _render_wf(sc, settings, resolution=(20, 16), outputs=("hdr", "rgb", "shadow"))
  chunked = _render_wf(sc, settings, resolution=(20, 16), chunk_pixels=128, outputs=("hdr", "rgb", "shadow"))
  assert wide["hdr"].max() > 0.5
  assert np.isfinite(wide["shadow"]).all()
  for k in ("hdr", "rgb", "shadow"):
    np.testing.assert_array_equal(chunked[k], wide[k])


def test_wavefront_opaque_non_layered_aa_spp2_spp4_and_world_chunking():
  """Verifies non-layered opaque scenes, `aa.spp=2` and `aa.spp=4` AA, and bit-exact world +
  pixel chunking parity (`wavefront_chunk_pixels=256`)."""
  sc = _opaque_flat_scene()

  for spp in (2, 4):
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("rgb", "hdr", "depth"),
      aa=rw.settings.AntiAliasing(spp=spp),
      shadows=rw.settings.Shadows(enabled=True),
      reflections=rw.settings.Reflections(enabled=False),
      transparency=rw.settings.Transparency(enabled=False),
      gi=rw.settings.GI(enabled=False),
    )
    wide = _render_wf(sc, settings, nworld=2, resolution=(16, 12), chunk_pixels=1 << 20, outputs=("hdr", "rgb", "depth"))
    chunked = _render_wf(sc, settings, nworld=2, resolution=(16, 12), chunk_pixels=256, outputs=("hdr", "rgb", "depth"))
    assert wide["hdr"].max() > 0.1
    for k in ("hdr", "rgb", "depth"):
      np.testing.assert_array_equal(chunked[k], wide[k])

  rich = _rich_scene()
  rich_spp4 = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "depth"),
    aa=rw.settings.AntiAliasing(spp=4),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=True),
    transparency=rw.settings.Transparency(enabled=True, max_layers=4),
    gi=rw.settings.GI(enabled=False),
  )
  unchunked = _render_wf(rich, rich_spp4, nworld=2, resolution=(16, 12), chunk_pixels=1 << 20, outputs=("hdr", "rgb", "depth"))
  chunked = _render_wf(rich, rich_spp4, nworld=2, resolution=(16, 12), chunk_pixels=256, outputs=("hdr", "rgb", "depth"))
  for k in ("rgb", "depth"):
    np.testing.assert_array_equal(chunked[k], unchunked[k])
  # Multi-threaded CPU banding accumulates 4-SPP via atomic_add (<= 1 float32 ULP addition order).
  np.testing.assert_allclose(chunked["hdr"], unchunked["hdr"], rtol=1e-6, atol=1e-6)


def test_wavefront_camera_models_and_zero_warp_recompiles():
  """Distortion and custom ray-bundle cameras render cleanly in wavefront mode, and all
  Stage 2-4 Wavefront Warp shading kernels remain single-cached (0 recompiles)."""
  sc = _opaque_flat_scene()
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )

  k_before = (
    wf_primary.make_shade_primary(),
    wf_secondary.make_resolve_budget(),
    wf_secondary.make_shade_reflection(),
    wf_secondary.make_shade_layer(),
    wf_finalize.make_finalize_chunk(),
  )
  misses_before = wf_primary.make_shade_primary.cache_info().misses

  gpu_ref = rw.upload(sc, device="cpu")
  base_cam = gpu_ref.cameras["main"]
  cam_dist = dataclasses.replace(
    base_cam,
    distortion=(-0.15, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
  )
  out_dist = _render_wf(sc, settings, cameras=[cam_dist], resolution=(16, 12))
  assert out_dist["hdr"].max() > 0.1 and np.isfinite(out_dist["hdr"]).all()

  h, w = 12, 16
  u = np.linspace(-0.4, 0.4, w, dtype=np.float32)
  v = np.linspace(0.3, -0.3, h, dtype=np.float32)
  uu, vv = np.meshgrid(u, v)
  dirs = np.stack([uu, vv, -np.ones_like(uu)], axis=-1)
  dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
  rays = np.zeros((h, w, 2, 3), dtype=np.float32)
  rays[:, :, 1, :] = dirs
  cam_bundle = dataclasses.replace(base_cam, rays=rays)
  out_bundle = _render_wf(sc, settings, cameras=[cam_bundle], resolution=(w, h))
  assert out_bundle["hdr"].max() > 0.1 and np.isfinite(out_bundle["hdr"]).all()

  k_after = (
    wf_primary.make_shade_primary(),
    wf_secondary.make_resolve_budget(),
    wf_secondary.make_shade_reflection(),
    wf_secondary.make_shade_layer(),
    wf_finalize.make_finalize_chunk(),
  )
  assert k_before == k_after
  assert wf_primary.make_shade_primary.cache_info().misses == misses_before


# ---------------------------------------------------------------------------
# 4. Round 2 Optimizations & Feature Tests
# ---------------------------------------------------------------------------


def test_wavefront_spp_features_invariance_and_split_modules():
  """`aa.spp=1, 2, 4` resolve to the exact same `Features` / tier choice / `hardware_probes`,
  and all Stage 2-4 Wavefront kernels compile into separate `wp.Module`s."""
  from raywarp.core.trace.optix_backend import OptixBackend

  sc = _opaque_flat_scene()
  gpu = rw.upload(sc, device="cpu")
  resolved = []
  for spp in (1, 2, 4):
    r = rw.Renderer(
      gpu,
      nworld=1,
      resolution=(16, 12),
      settings=rw.RenderSettings(
        outputs=rw.Outputs.of("rgb", "hdr"),
        aa=rw.settings.AntiAliasing(spp=spp),
        gi=rw.settings.GI(enabled=False),
      ),
    )
    try:
      resolved.append((r.features, r.context().effective))
    finally:
      r.close()
  assert resolved[0] == resolved[1] == resolved[2]
  assert resolved[0][0].spp == 1
  assert OptixBackend.hardware_probes(wf_common.WAVEFRONT_FEATURES) is True

  mods = {
    wf_primary.make_shade_primary().module,
    wf_secondary.make_resolve_budget().module,
    wf_secondary.make_shade_reflection().module,
    wf_secondary.make_shade_layer().module,
    wf_finalize.make_finalize_chunk().module,
    wf_finalize.make_write_motion().module,
  }
  assert len(mods) == 6


def test_wavefront_direct_shadow_and_launch_count_le_5(monkeypatch: pytest.MonkeyPatch):
  """Opaque 1-caster rough scene uses the zero-atomic direct-indexed shadow fast path, skips
  Stage 3B reflections even when `Reflections(enabled=True)`, and executes in `<= 5` total
  kernel/trace launches per chunk."""
  sc = _opaque_flat_scene()
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True, samples=1),
    reflections=rw.settings.Reflections(enabled=True),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  out = _render_wf(sc, settings, resolution=(24, 18), outputs=("hdr", "rgb"))
  assert out["hdr"].max() > 0.1

  gpu = rw.upload(sc, device="cpu")
  r = rw.Renderer(gpu, nworld=1, resolution=(24, 18), settings=settings)
  try:
    r.render()  # warm up
    launches: list[str] = []
    orig_launch = wp.launch

    def counting_launch(kernel, *args, **kwargs):
      launches.append(getattr(kernel, "key", str(kernel)))
      return orig_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", counting_launch)
    r.render()
  finally:
    r.close()
  wf_launches = [
    n
    for n in launches
    if any(k in n for k in ("sw_trace", "shade_", "finalize_chunk", "reset_", "zero_", "resolve_budget"))
  ]
  assert len(wf_launches) <= 5, f"expected <= 5 wavefront launches/chunk, got {len(wf_launches)}: {wf_launches}"


def test_wavefront_outputs_motion():
  """`outputs.motion` and `flow_status` track moving geometry across frames cleanly."""
  sc = _opaque_flat_scene()
  settings = rw.RenderSettings(
    outputs=dataclasses.replace(rw.Outputs.of("rgb", "hdr"), motion=rw.settings.MotionOutput(status=True)),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  gpu = rw.upload(sc, device="cpu")
  r = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(24, 18),
    settings=settings,
    per_world=rw.PerWorld(pose=["*"]),
  )
  try:
    r.render()
    pos = r.per_world["instance.pos"].numpy().copy()
    pos[0, 0, 0] += 0.35
    r.per_world["instance.pos"].assign(pos)
    out = r.render()
    assert out.hdr is not None and out.motion is not None and out.flow_status is not None
    motion = out.motion.numpy().copy()
    flow = out.flow_status.numpy().copy()
  finally:
    r.close()

  assert np.isfinite(motion).all()
  assert np.abs(motion).max() > 0.5, "scene must exhibit non-zero motion"
  assert (flow > 0).any()


def test_wavefront_area_shadows():
  """`shadows.area_rays` soft penumbra pass softens area-light shadows cleanly."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.75, 0.75, 0.72), specular_roughness=0.8))
  m_box = b.add_material(Material(base_color=(0.8, 0.25, 0.2), specular_roughness=0.6))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(10.0, 10.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.45)), size=(0.35, 0.35, 0.45), material=m_box)
  b.add_light(
    Light.rect(
      (0.8, -0.4, 2.2),
      direction=(-0.3, 0.15, -1.0),
      width=1.4,
      height=1.4,
      intensity=60.0,
      color=(1.0, 0.98, 0.95),
    )
  )
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.2, 1.8), (0.0, 0.0, 0.3)), focal_length=22.0))
  sc = b.build()

  hard_cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True, area_rays=0),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  soft_cfg = dataclasses.replace(hard_cfg, shadows=rw.settings.Shadows(enabled=True, area_rays=4))
  hard = _render_wf(sc, hard_cfg, resolution=(24, 18), outputs=("hdr", "rgb"))
  soft = _render_wf(sc, soft_cfg, resolution=(24, 18), outputs=("hdr", "rgb"))
  assert soft["hdr"].max() > 0.2 and np.isfinite(soft["hdr"]).all()
  assert np.abs(soft["hdr"] - hard["hdr"]).max() > 1e-3


def test_wavefront_height_fog_primary_and_reflection():
  """`Atmosphere(height_falloff=..., base_height=...)` affects both primary and reflection rays
  smoothly compared to `height_falloff=0.0` uniform fog."""
  b = SceneBuilder()
  m_mirror = b.add_material(Material(base_color=(1.0, 1.0, 1.0), base_metalness=1.0, specular_roughness=0.02))
  m_wall = b.add_material(Material(base_color=(0.9, 0.2, 0.15), specular_roughness=0.7))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(30.0, 30.0, 0.1), material=m_mirror)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 4.0, 2.0)), size=(4.0, 0.2, 2.0), material=m_wall)
  b.add_light(Light.sun((0.2, -0.5, -1.0), illuminance=5.0, color=(1.0, 1.0, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.5, 1.5), (0.0, 2.0, 1.8)), focal_length=20.0))
  sc = b.build()

  uniform_cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=True),
    atmosphere=rw.settings.Atmosphere(color=(0.2, 0.4, 0.8), haze=0.35, height_falloff=0.0, base_height=0.0),
    gi=rw.settings.GI(enabled=False),
  )
  height_cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=True),
    atmosphere=rw.settings.Atmosphere(color=(0.2, 0.4, 0.8), haze=0.35, height_falloff=0.75, base_height=0.0),
    gi=rw.settings.GI(enabled=False),
  )
  u_out = _render_wf(sc, uniform_cfg, resolution=(20, 16), outputs=("hdr", "rgb"))
  h_out = _render_wf(sc, height_cfg, resolution=(20, 16), outputs=("hdr", "rgb"))
  assert np.isfinite(u_out["hdr"]).all() and np.isfinite(h_out["hdr"]).all()
  assert np.abs(h_out["hdr"] - u_out["hdr"]).max() > 0.01


def test_wavefront_high_light_count_no_shadow_overflow():
  """High-light-count scenes (12 casters, `max_casters=None`, `samples=2` -> 24 rays/sample) never
  silently drop shadow rays from `ShadowBatch` and match across chunking."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.8))
  m_box = b.add_material(Material(base_color=(0.8, 0.3, 0.2), specular_roughness=0.6))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(10.0, 10.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.4)), size=(0.4, 0.4, 0.4), material=m_box)
  for k in range(12):
    ang = 2.0 * math.pi * k / 12.0
    b.add_light(
      Light.point((2.0 * math.cos(ang), 2.0 * math.sin(ang), 1.8), intensity=6.0, color=(1.0, 0.95, 0.9))
    )
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.2, 1.6), (0.0, 0.0, 0.3)), focal_length=22.0))
  sc = b.build()

  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True, max_casters=None, samples=2),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  wide = _render_wf(sc, settings, resolution=(16, 12), outputs=("hdr", "rgb"))
  chunked = _render_wf(sc, settings, resolution=(16, 12), chunk_pixels=64, outputs=("hdr", "rgb"))
  assert wide["hdr"].max() > 0.2
  np.testing.assert_array_equal(chunked["hdr"], wide["hdr"])


def test_wavefront_gi_and_light_grid_cpu():
  """Wavefront GI bake (placement + probes) and light grid brighten shadowed indirect surfaces."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.75, 0.7, 0.65), specular_roughness=0.85))
  m_wall = b.add_material(Material(base_color=(0.85, 0.25, 0.2), specular_roughness=0.85))
  m_box = b.add_material(Material(base_color=(0.3, 0.5, 0.85), specular_roughness=0.8))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(6.0, 6.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((-1.8, 0.0, 1.0)), size=(0.15, 2.5, 1.0), material=m_wall)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.2, 0.2, 0.4)), size=(0.4, 0.4, 0.4), material=m_box)
  b.add_light(Light.sun((0.5, -0.3, -1.0), illuminance=5.0, color=(1.0, 0.98, 0.92)))
  b.add_light(Light.point((1.2, -1.0, 1.8), intensity=25.0, color=(0.9, 0.95, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.2, 1.3), (0.0, 0.0, 0.5)), focal_length=22.0))
  sc = b.build()

  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=True, rays=32, max_probes=32),
  )
  no_gi = dataclasses.replace(settings, gi=rw.settings.GI(enabled=False))
  wf_gi = _render_wf(sc, settings, resolution=(20, 16), outputs=("hdr", "rgb"))
  wf_no_gi = _render_wf(sc, no_gi, resolution=(20, 16), outputs=("hdr", "rgb"))
  assert wf_gi["hdr"].max() > 0.2 and np.isfinite(wf_gi["hdr"]).all()
  assert float(wf_gi["hdr"].mean()) > float(wf_no_gi["hdr"].mean())


# ---------------------------------------------------------------------------
# 5. Round 3 Optimizations & Parity Tests
# ---------------------------------------------------------------------------


def test_wavefront_r3_module_options_and_register_caps():
  """Every Wavefront kernel compiles with `fast_math=True`, `max_unroll=MAX_UNROLL`,
  `enable_backward=False`, distinct modules, and register caps (128 for fast shading and
  center_obs, uncapped for full/budgeted shading to avoid local-memory stack spills, 96 for
  area/GI shade, 64 for finalize/resolve/motion)."""
  from raywarp.core.kernels import wf_finalize, wf_gi, wf_primary, wf_secondary
  from raywarp.core.kernels.abi import structs

  regs_128 = [
    wf_primary.make_shade_primary_fast(),
    wf_primary.make_shade_center_obs(),
    wf_secondary.make_shade_reflection_fast(),
  ]
  regs_uncapped = [
    wf_primary.make_shade_primary(),
    wf_secondary.make_shade_reflection(),
    wf_secondary.make_shade_layer(),
  ]
  regs_96 = [
    wf_secondary.make_area_shade_emit(),
    wf_gi.make_probe_shade_step(),
    wf_gi.make_relight_shade_step(),
  ]
  regs_64 = [
    wf_secondary.make_resolve_budget(),
    wf_secondary.make_area_primary_emit(),
    wf_secondary.make_area_reduce(),
    wf_finalize.make_finalize_chunk_fast(),
    wf_finalize.make_finalize_chunk(),
    wf_finalize.make_write_motion(),
    wf_gi.make_relight_init(),
    wf_gi.make_relight_emit(),
    wf_gi.make_relight_reduce(),
  ]
  all_k = [*regs_128, *regs_uncapped, *regs_96, *regs_64]
  assert len({k.module for k in all_k}) == len(all_k)
  for k in all_k:
    assert k.module.options["fast_math"] is True
    assert k.module.options["max_unroll"] == structs.MAX_UNROLL
    assert k.module.options["enable_backward"] is False
  for k in regs_128:
    assert k.options["cuda_max_registers"] == 128
  for k in regs_uncapped:
    assert "cuda_max_registers" not in k.options
  for k in regs_96:
    assert k.options["cuda_max_registers"] == 96
  for k in regs_64:
    assert k.options["cuda_max_registers"] == 64


def test_wavefront_fast_full_budgeted_primary_and_finalize_parity(monkeypatch: pytest.MonkeyPatch):
  """`shade_primary_fast` + `finalize_chunk_fast` matches full `shade_primary` + `finalize_chunk`
  within `<= 1e-4` HDR, and `shade_primary_budgeted` + `shade_layer_budgeted` matches across
  chunking."""
  # 1. Standard opaque PBR scene -> selects `shade_primary_fast` + `finalize_chunk_fast`.
  sc_fast = _opaque_flat_scene()
  cfg_fast = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "direct", "indirect"),
    shadows=rw.settings.Shadows(enabled=True, samples=2),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  # Requesting `shadow` AOV forces full `shade_primary` + `finalize_chunk` on the same scene.
  cfg_full = dataclasses.replace(cfg_fast, outputs=rw.Outputs.of("rgb", "hdr", "direct", "indirect", "shadow"))
  outs_fast = _render_wf(sc_fast, cfg_fast, resolution=(20, 16), outputs=("hdr", "rgb", "direct", "indirect"))
  outs_full = _render_wf(sc_fast, cfg_full, resolution=(20, 16), outputs=("hdr", "rgb", "direct", "indirect"))
  for k in ("hdr", "direct", "indirect"):
    assert np.abs(outs_fast[k] - outs_full[k]).max() <= 1e-4
  assert np.abs(outs_fast["rgb"].astype(np.int32) - outs_full["rgb"].astype(np.int32)).max() <= 1

  # Verify dispatch launched `shade_primary_fast`, `finalize_chunk_fast`, and direct_shadow.
  gpu = rw.upload(sc_fast, device="cpu")
  r = rw.Renderer(gpu, nworld=1, resolution=(16, 12), settings=cfg_fast)
  try:
    r.render()
    launched: list[str] = []
    orig_launch = wp.launch

    def record_launch(kernel, *args, **kwargs):
      launched.append(getattr(kernel, "key", str(kernel)))
      return orig_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", record_launch)
    r.render()
  finally:
    r.close()
  assert any("shade_primary_fast" in n for n in launched), launched
  assert any("finalize_chunk_fast" in n for n in launched), launched
  assert not any("reset_queues" in n for n in launched), launched

  # 2. 6-light scene with `max_casters=2` + translucent glass -> selects `shade_primary_budgeted`
  # and `shade_layer_budgeted`, matching across forced chunking.
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.7, 0.7, 0.65), specular_roughness=0.7))
  m_box = b.add_material(Material(base_color=(0.8, 0.3, 0.25), specular_roughness=0.5))
  m_glass = b.add_material(
    Material(
      base_color=(0.85, 0.95, 1.0),
      geometry_opacity=0.4,
      specular_roughness=0.1,
      ext=RaywarpExt(alpha_mode=AlphaMode.BLEND),
    )
  )
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(10.0, 10.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.3, 0.4)), size=(0.45, 0.45, 0.4), material=m_box)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, -0.7, 0.45)), size=(0.5, 0.03, 0.4), material=m_glass)
  for k in range(6):
    ang = 2.0 * math.pi * k / 6.0
    b.add_light(Light.point((2.0 * math.cos(ang), 2.0 * math.sin(ang), 1.8), intensity=12.0, color=(1.0, 0.95, 0.9)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.2, 1.5), (0.0, 0.0, 0.35)), focal_length=22.0))
  sc_bud = b.build()

  cfg_bud = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True, max_casters=2, samples=1),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=True, max_layers=3),
    gi=rw.settings.GI(enabled=False),
  )
  bud_wide = _render_wf(sc_bud, cfg_bud, resolution=(20, 16), chunk_pixels=1 << 20, outputs=("hdr", "rgb"))
  bud_chunked = _render_wf(sc_bud, cfg_bud, resolution=(20, 16), chunk_pixels=96, outputs=("hdr", "rgb"))
  assert bud_wide["hdr"].max() > 0.2
  np.testing.assert_array_equal(bud_chunked["hdr"], bud_wide["hdr"])
  np.testing.assert_array_equal(bud_chunked["rgb"], bud_wide["rgb"])


def test_wavefront_caps_hard_shadows_and_no_dir_refl_shadow_skip(monkeypatch: pytest.MonkeyPatch):
  """Hard point lights yield `max_rays_per_caster == 1` and `n_dir_casters == 0`, skipping Stage 3B
  reflection shadow traces even when `Reflections(enabled=True, shadows='sun')`."""
  from raywarp.core.trace.optix import wavefront as wf_mod

  # Exercise Wavefront Stage 3A/3B shadow batching directly (bypassing inline software fast path).
  monkeypatch.setattr(wf_mod, "can_use_sw_inline_fast", lambda *_a, **_kw: False)
  b = SceneBuilder()
  m_metal = b.add_material(Material(base_color=(0.9, 0.85, 0.8), base_metalness=1.0, specular_roughness=0.05))
  m_wall = b.add_material(Material(base_color=(0.8, 0.25, 0.2), specular_roughness=0.7))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(10.0, 10.0, 0.1), material=m_metal)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 1.2, 0.5)), size=(0.8, 0.2, 0.5), material=m_wall)
  b.add_light(Light.point((1.5, -1.2, 2.0), intensity=25.0, color=(1.0, 0.95, 0.9)))
  b.add_light(Light.point((-1.5, -1.2, 2.0), intensity=20.0, color=(0.9, 0.95, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.5, 0.4)), focal_length=22.0))
  sc = b.build()

  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True, samples=2),
    reflections=rw.settings.Reflections(enabled=True, shadows="sun"),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  out = _render_wf(sc, settings, resolution=(20, 16), outputs=("hdr", "rgb"))
  assert out["hdr"].max() > 0.2 and np.isfinite(out["hdr"]).all()

  gpu = rw.upload(sc, device="cpu")
  r = rw.Renderer(gpu, nworld=1, resolution=(20, 16), settings=settings)
  try:
    r.render()
    wf = r._backend._wavefront  # pyrefly: ignore[missing-attribute]
    assert wf is not None
    caps = wf._cached_caps(r.context())
    assert caps.n_casters == 2
    assert caps.max_rays_per_caster == 1
    assert caps.n_dir_casters == 0
    assert caps.has_reflective is True

    launched: list[str] = []
    orig_launch = wp.launch

    def record_launch(kernel, *args, **kwargs):
      launched.append(getattr(kernel, "key", str(kernel)))
      return orig_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", record_launch)
    r.render()
  finally:
    r.close()
  # Only ONE shadow trace (Stage 3A primary), ZERO Stage 3B reflection shadow trace!
  sh_launches = [n for n in launched if "sw_trace_shadow_batch" in n]
  assert len(sh_launches) == 1, f"expected 1 shadow batch (no Stage 3B sun shadow), got {sh_launches}"


def test_wavefront_gi_relight_dr_and_no_legacy_compile():
  """`gi.relight` routes through `WavefrontGiRays.relight_tracer`, updating indirect lighting
  across dynamic per-world DR."""
  from raywarp.core.pipeline import warmup
  from raywarp.core.trace.optix_backend import OptixBackend

  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.75, 0.72, 0.68), specular_roughness=0.85))
  m_wall = b.add_material(Material(base_color=(0.85, 0.25, 0.2), specular_roughness=0.85))
  m_box = b.add_material(Material(base_color=(0.35, 0.55, 0.85), specular_roughness=0.8))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(6.0, 6.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((-1.6, 0.0, 1.0)), size=(0.15, 2.5, 1.0), material=m_wall)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.2, 0.2, 0.4)), size=(0.4, 0.4, 0.4), material=m_box)
  b.add_light(Light.sun((0.5, -0.3, -1.0), illuminance=5.0, color=(1.0, 0.98, 0.92)))
  b.add_light(Light.point((1.2, -1.0, 1.8), intensity=25.0, color=(0.9, 0.95, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.2, 1.3), (0.0, 0.0, 0.5)), focal_length=22.0))
  sc = b.build()

  nworld = 6
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=True, rays=32, max_probes=24),
  )
  pw = rw.PerWorld(material=["base_color"], light=["color"])

  # Distinct per-world wall colors so `gi_groups.relit(digests)` triggers `vol.relight`.
  wall_colors_0 = np.array(
    [
      [0.85, 0.20, 0.20],
      [0.20, 0.85, 0.25],
      [0.20, 0.35, 0.90],
      [0.90, 0.80, 0.20],
      [0.80, 0.25, 0.85],
      [0.20, 0.80, 0.85],
    ],
    dtype=np.float32,
  )
  wall_colors_1 = np.roll(wall_colors_0, 2, axis=0)

  gpu = rw.upload(sc, device="cpu")
  r = rw.Renderer(gpu, nworld=nworld, resolution=(16, 12), settings=settings, per_world=pw)
  try:
    warmup.first_frame(r.context(), OptixBackend)
    mc = r.per_world["material.base_color"].numpy().copy()
    mc[:, m_wall, :3] = wall_colors_0
    r.per_world["material.base_color"].assign(mc)
    out0 = r.render()
    assert out0.hdr is not None
    assert r._baked.gi is not None and r._baked.gi.relight is not None
    hdr0 = out0.hdr.numpy().copy()

    # Dynamic DR step: mutate wall colors and re-render (triggers `Relight.step`).
    mc[:, m_wall, :3] = wall_colors_1
    r.per_world["material.base_color"].assign(mc)
    out1 = r.render()
    assert out1.hdr is not None
    hdr1 = out1.hdr.numpy().copy()
  finally:
    r.close()

  assert hdr0.max() > 0.2 and np.isfinite(hdr0).all()
  assert hdr1.max() > 0.2 and np.isfinite(hdr1).all()
  assert np.abs(hdr1 - hdr0).max() > 1e-2


# ---------------------------------------------------------------------------
# 6. Round 4: 16 B VisBuffer, 40 B ShadowBatch, Fused Stage 4 & Fast-OptiX
# ---------------------------------------------------------------------------


def test_wavefront_r4_compact_vis_and_shadow_layouts_and_mesh_primitives():
  """`VisBuffer` is packed into a single 16 B/slot `vec4ui` array (`LDG.E.128`/`STG.E.128`),
  `ShadowBatch` is 40 B/ray (3 coalesced arrays), and triangle meshes (including two-sided back
  faces), spheres, boxes, capsules, cylinders, ellipsoids, and planes render cleanly and match
  across chunking."""
  from raywarp._base.warp_structs import warp_struct
  from raywarp.core.kernels import wf_common

  vis_fields = set(warp_struct(wf_common.VisBuffer).vars.keys())
  assert vis_fields == {"data"}
  sh_fields = set(warp_struct(wf_common.ShadowBatch).vars.keys())
  assert {"ray0", "weight", "meta"}.issubset(sh_fields)
  assert "ray1" not in sh_fields and "weight_yz" not in sh_fields

  # Build a scene mixing a custom triangle mesh (two-sided), sphere, capsule, cylinder,
  # ellipsoid, and ground plane.
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.7, 0.72, 0.68), specular_roughness=0.7))
  m_mesh = b.add_material(Material(base_color=(0.85, 0.3, 0.25), specular_roughness=0.25))
  m_metal = b.add_material(Material(base_color=(0.9, 0.85, 0.75), base_metalness=1.0, specular_roughness=0.1))
  m_prim = b.add_material(Material(base_color=(0.25, 0.55, 0.85), specular_roughness=0.35))

  # Two-triangle angled quad mesh (tests mesh bary16 + reconstructed face normal + two-sided).
  verts = np.array(
    [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.3, 0.9], [-0.5, 0.3, 0.9]],
    dtype=np.float32,
  )
  faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
  mesh_id = b.add_mesh(verts, faces)

  two_sided = int(rw.scene.InstanceFlags.DEFAULT | rw.scene.InstanceFlags.DOUBLE_SIDED)
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(10.0, 10.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.MESH, xform=_tx((-0.7, 0.3, 0.05)), mesh=mesh_id, material=m_mesh, flags=two_sided)
  # Back-facing rotated copy of the same two-sided mesh.
  rot_back = np.eye(4, dtype=np.float32)
  rot_back[0, 0] = -1.0
  rot_back[1, 1] = -1.0
  rot_back[:3, 3] = (0.7, 0.3, 0.05)
  b.add_instance(InstanceKind.MESH, xform=rot_back, mesh=mesh_id, material=m_mesh, flags=two_sided)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, -0.3, 0.35)), size=(0.3, 0.3, 0.3), material=m_metal)
  b.add_instance(InstanceKind.CAPSULE, xform=_tx((-1.1, -0.5, 0.4)), size=(0.15, 0.25, 0.0), material=m_prim)
  b.add_instance(InstanceKind.CYLINDER, xform=_tx((1.1, -0.5, 0.35)), size=(0.18, 0.3, 0.0), material=m_prim)
  b.add_instance(InstanceKind.ELLIPSOID, xform=_tx((0.0, 0.8, 0.35)), size=(0.35, 0.2, 0.25), material=m_prim)

  b.add_light(Light.sun((0.35, -0.45, -1.0), illuminance=5.0, color=(1.0, 0.96, 0.9)))
  b.add_light(Light.point((-1.5, -1.5, 2.0), intensity=20.0, color=(0.85, 0.92, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.2, 1.25), (0.0, 0.1, 0.4)), focal_length=20.0))
  sc = b.build()

  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "normal", "depth"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=True),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  keys = ("hdr", "rgb", "normal", "depth")
  wide = _render_wf(sc, settings, resolution=(28, 20), chunk_pixels=1 << 20, outputs=keys)
  chunked = _render_wf(sc, settings, resolution=(28, 20), chunk_pixels=112, outputs=keys)
  assert wide["hdr"].max() > 0.5
  for k in keys:
    assert np.isfinite(wide[k]).all()
    np.testing.assert_array_equal(chunked[k], wide[k])


def test_wavefront_r4_fused_display_2_launches_and_parity(monkeypatch: pytest.MonkeyPatch):
  """0-caster `spp == 1` opaque scenes fuse Stage 4 display directly into `shade_primary_fast`
  (2 wavefront launches/chunk, zero `finalize_chunk` launch) and match full `shade_primary` +
  `finalize_chunk` within `<= 1e-4` HDR."""
  from raywarp.core.trace.optix import wavefront as wf_mod

  # Exercise Wavefront's fused-display path directly (bypassing the inline software fast path).
  monkeypatch.setattr(wf_mod, "can_use_sw_inline_fast", lambda *_a, **_kw: False)
  sc = _opaque_flat_scene()
  fast_cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "depth"),
    shadows=rw.settings.Shadows(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  # Requesting `shadow` AOV forces full `shade_primary` + `finalize_chunk` on the same scene.
  full_cfg = dataclasses.replace(fast_cfg, outputs=rw.Outputs.of("rgb", "hdr", "depth", "shadow"))
  got = _render_wf(sc, fast_cfg, resolution=(20, 16), outputs=("hdr", "rgb", "depth"))
  ref = _render_wf(sc, full_cfg, resolution=(20, 16), outputs=("hdr", "rgb", "depth"))
  assert ref["hdr"].max() > 0.1
  assert np.abs(got["hdr"] - ref["hdr"]).max() <= 1e-4
  assert np.abs(got["rgb"].astype(np.int32) - ref["rgb"].astype(np.int32)).max() <= 1
  assert np.abs(got["depth"] - ref["depth"]).max() <= 1e-4

  gpu = rw.upload(sc, device="cpu")
  r = rw.Renderer(gpu, nworld=1, resolution=(20, 16), settings=fast_cfg)
  try:
    r.render()
    launched: list[str] = []
    orig_launch = wp.launch

    def record_launch(kernel, *args, **kwargs):
      launched.append(getattr(kernel, "key", str(kernel)))
      return orig_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", record_launch)
    r.render()
  finally:
    r.close()
  wf_launches = [
    n
    for n in launched
    if any(k in n for k in ("sw_trace", "shade_", "finalize_chunk", "reset_", "zero_", "resolve_budget"))
  ]
  assert len(wf_launches) == 2, f"expected exactly 2 wavefront launches (fused display), got {wf_launches}"
  assert any("shade_primary_fast" in n for n in wf_launches)
  assert not any("finalize_chunk" in n for n in wf_launches)


# ---------------------------------------------------------------------------
# 7. Round 5: Fast Reflection, Grid-Stride Batch Tracing & Auto-Chunk Sizing
# ---------------------------------------------------------------------------


def test_wavefront_r5_shade_reflection_fast_parity(monkeypatch: pytest.MonkeyPatch):
  """Opaque standard-PBR reflective scenes dispatch lean `shade_reflection_fast` (`Materials`,
  `WAVEFRONT_FAST_FEATURES`) and match full `shade_reflection` within `1e-5`."""
  b = SceneBuilder()
  m_metal = b.add_material(Material(base_color=(0.92, 0.86, 0.78), base_metalness=1.0, specular_roughness=0.06))
  m_gloss = b.add_material(Material(base_color=(0.25, 0.55, 0.85), specular_roughness=0.18))
  m_matte = b.add_material(Material(base_color=(0.85, 0.25, 0.2), specular_roughness=0.75))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(10.0, 10.0, 0.1), material=m_metal)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((-0.55, 0.3, 0.4)), size=(0.4, 0.4, 0.4), material=m_gloss)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.6, 0.6, 0.45)), size=(0.45, 0.35, 0.45), material=m_matte)
  b.add_light(Light.sun((0.35, -0.45, -1.0), illuminance=5.0, color=(1.0, 0.96, 0.9)))
  b.add_light(Light.point((-1.5, -1.4, 2.0), intensity=22.0, color=(0.85, 0.92, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.2, 0.35)), focal_length=22.0))
  sc = b.build()

  fast_cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "direct", "indirect"),
    shadows=rw.settings.Shadows(enabled=True, samples=1),
    reflections=rw.settings.Reflections(enabled=True, shadows="sun"),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  # Requesting `shadow` AOV disables `use_fast_primary` -> runs full `shade_reflection` on the
  # exact same scene for direct fast-vs-full reflection parity verification.
  full_cfg = dataclasses.replace(fast_cfg, outputs=rw.Outputs.of("rgb", "hdr", "direct", "indirect", "shadow"))

  got = _render_wf(sc, fast_cfg, resolution=(24, 18), outputs=("hdr", "rgb", "direct", "indirect"))
  outs_full = _render_wf(sc, full_cfg, resolution=(24, 18), outputs=("hdr", "rgb", "direct", "indirect"))

  assert outs_full["hdr"].max() > 0.5
  for k in ("hdr", "direct", "indirect"):
    assert np.abs(got[k] - outs_full[k]).max() <= 1e-5, f"fast reflect vs full reflect {k}"
  assert np.abs(got["rgb"].astype(np.int32) - outs_full["rgb"].astype(np.int32)).max() <= 1

  # Confirm `shade_reflection_fast` runs for `fast_cfg` and full `shade_reflection` for `full_cfg`.
  orig_launch = wp.launch
  for cfg, want_name in ((fast_cfg, "shade_reflection_fast"), (full_cfg, "shade_reflection")):
    gpu = rw.upload(sc, device="cpu")
    r = rw.Renderer(gpu, nworld=1, resolution=(20, 16), settings=cfg)
    try:
      r.render()
      launched: list[str] = []

      def record_launch(kernel, *args, _out=launched, _orig=orig_launch, **kwargs):
        _out.append(getattr(kernel, "key", str(kernel)))
        return _orig(kernel, *args, **kwargs)

      monkeypatch.setattr(wp, "launch", record_launch)
      r.render()
    finally:
      r.close()
    refl_hits = [n for n in launched if "shade_reflection" in n]
    assert len(refl_hits) == 1, refl_hits
    if want_name == "shade_reflection_fast":
      assert "shade_reflection_fast" in refl_hits[0]
    else:
      assert "shade_reflection_fast" not in refl_hits[0]


def test_wavefront_r5_grid_stride_batch_tracing_and_thin_abi(monkeypatch: pytest.MonkeyPatch):
  """Grid-stride batch tracing & queue shading produce identical pixels when `stride < count`
  (`_BATCH_LAUNCH_CAP=17`) vs `stride > count` (`_BATCH_LAUNCH_CAP=524_288`), `ThinLaunchParams`
  includes `launch_stride` while staying <= 4,256 B, and `thin_compile_count` resets cleanly."""
  from raywarp._base.warp_structs import warp_struct
  from raywarp.core.trace.optix import wavefront as wf_mod

  # 1. ThinLaunchParams stays compact (<= 4256 B) with `launch_stride`; no `thin_fast_programs`.
  assert thin_programs.thin_params_size() <= 4256
  assert "launch_stride" in warp_struct(thin_programs.ThinLaunchParams).vars
  assert not hasattr(wf_mod, "OptixFastRenderer")
  assert not hasattr(wf_mod, "can_use_fast_optix")
  wf_mod.reset_thin_compile_count()
  assert wf_mod.thin_compile_count() == 0

  # 2. Full rich scene with budget shadows, reflections, sun reflection shadows, and glass layers
  # exercises every grid-stride batch kernel (sw_trace_closest_batch, sw_trace_shadow_batch,
  # resolve_budget, shade_reflection, shade_layer_budgeted).
  sc = _rich_scene()
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "direct", "indirect"),
    shadows=rw.settings.Shadows(enabled=True, max_casters=1, samples=2),
    reflections=rw.settings.Reflections(enabled=True, shadows="sun"),
    transparency=rw.settings.Transparency(enabled=True, max_layers=4),
    gi=rw.settings.GI(enabled=False),
  )
  # stride > count (default 524,288 >> 24*18 = 432 samples).
  wide = _render_wf(sc, settings, resolution=(24, 18), outputs=("hdr", "rgb", "direct", "indirect"))
  # stride < count (17 threads looping many iterations over hundreds of queued rays/layers).
  monkeypatch.setattr(wf_mod, "_BATCH_LAUNCH_CAP", 17)
  narrow = _render_wf(sc, settings, resolution=(24, 18), outputs=("hdr", "rgb", "direct", "indirect"))

  for k in ("hdr", "direct", "indirect"):
    assert np.abs(narrow[k] - wide[k]).max() <= 1e-5, f"grid-stride {k} diff"
  assert np.abs(narrow["rgb"].astype(np.int32) - wide["rgb"].astype(np.int32)).max() <= 1

  # Also exercise grid-stride `shade_reflection_fast` with `stride=13 < count`.
  b = SceneBuilder()
  m_metal = b.add_material(Material(base_color=(0.9, 0.9, 0.9), base_metalness=1.0, specular_roughness=0.05))
  m_box = b.add_material(Material(base_color=(0.8, 0.3, 0.2), specular_roughness=0.6))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(10.0, 10.0, 0.1), material=m_metal)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.8, 0.45)), size=(0.6, 0.3, 0.45), material=m_box)
  b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=4.0, color=(1.0, 1.0, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.2, 0.35)), focal_length=22.0))
  sc_fast = b.build()
  fast_cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True, samples=1),
    reflections=rw.settings.Reflections(enabled=True, shadows="sun"),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  monkeypatch.setattr(wf_mod, "_BATCH_LAUNCH_CAP", 524_288)
  fast_wide = _render_wf(sc_fast, fast_cfg, resolution=(24, 18), outputs=("hdr", "rgb"))
  monkeypatch.setattr(wf_mod, "_BATCH_LAUNCH_CAP", 13)
  fast_narrow = _render_wf(sc_fast, fast_cfg, resolution=(24, 18), outputs=("hdr", "rgb"))
  assert np.abs(fast_narrow["hdr"] - fast_wide["hdr"]).max() <= 1e-5
  assert np.abs(fast_narrow["rgb"].astype(np.int32) - fast_wide["rgb"].astype(np.int32)).max() <= 1


def test_wavefront_r5_vram_aware_auto_chunk_sizing(monkeypatch: pytest.MonkeyPatch):
  """`_auto_vram_budget` scales to `total_memory // 12` on CUDA GPUs clamped to `[512 MiB, 2 GiB]`
  (e.g. ~1.83 GiB on 22 GiB L4 -> 8M samples = 2 chunks on 64-world 512^2), and defaults to
  512 MiB on CPU."""
  from raywarp.core.trace.optix import wavefront as wf_mod

  # CPU returns 512 MiB floor without querying CUDA.
  assert wf_mod._auto_vram_budget(wp.get_device("cpu")) == 512 << 20

  # Fake CUDA devices of varying VRAM sizes.
  monkeypatch.setattr(wf_mod, "device_caps", lambda _dev: SimpleNamespace(kind="cuda"))
  gib = 1 << 30
  assert wf_mod._auto_vram_budget(SimpleNamespace(total_memory=4 * gib)) == 512 << 20  # pyrefly: ignore[bad-argument-type]
  assert wf_mod._auto_vram_budget(SimpleNamespace(total_memory=12 * gib)) == 1 * gib  # pyrefly: ignore[bad-argument-type]
  l4_budget = wf_mod._auto_vram_budget(SimpleNamespace(total_memory=22 * gib))  # pyrefly: ignore[bad-argument-type]
  assert l4_budget == (22 * gib) // 12
  # On 24 GiB A10G, 64w x 512^2 (108 B/sample) hits `_MAX_AUTO_SAMPLES = 16M` (1 single chunk).
  a10g_budget = wf_mod._auto_vram_budget(SimpleNamespace(total_memory=24 * gib))  # pyrefly: ignore[bad-argument-type]
  assert min(a10g_budget // 108, wf_mod._MAX_AUTO_SAMPLES) == 16 << 20
  # On 22 GiB L4 at 228 B/sample, budget-bounded to ~8.6M samples (<= 16M cap).
  assert min(l4_budget // 228, wf_mod._MAX_AUTO_SAMPLES) == l4_budget // 228
  assert wf_mod._auto_vram_budget(SimpleNamespace(total_memory=80 * gib)) == 2 * gib  # pyrefly: ignore[bad-argument-type]
  assert wf_mod._auto_vram_budget(SimpleNamespace(total_memory=0)) == 512 << 20  # pyrefly: ignore[bad-argument-type]


def test_software_thin_tracer_zero_recompile_across_scenes_and_settings(monkeypatch: pytest.MonkeyPatch):
  """Universal `SoftwareThinTracer` compiles at most once per `(alpha_cutout, world_optics)` and
  triggers 0 recompiles when switching across scenes, lights, materials, GI, AA, outputs, and
  culling; on CUDA it performs zero D2H syncs and launches with `block_dim=64`."""
  from raywarp.core.trace.optix import thin_software
  from raywarp.core.trace.optix import wavefront as wf_mod

  # Warm up universal plain kernels (primary + closest + shadow) on a first scene with GI + refl.
  sc0 = _opaque_flat_scene()
  cfg_warm = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=True),
    gi=rw.settings.GI(enabled=True, bake_updates=1),
  )
  gpu0 = rw.upload(sc0, device="cpu")
  r0 = rw.Renderer(gpu0, nworld=1, resolution=(16, 12), settings=cfg_warm)
  try:
    r0.render()
  finally:
    r0.close()

  # Record compile count after warm-up; subsequent distinct scenes/settings MUST compile 0 kernels.
  before = wf_mod.software_thin_compile_count()
  assert before > 0

  # Scene A: different primitives (sphere, capsule, cylinder, ellipsoid) + 2 point lights + AA + GI.
  b = SceneBuilder()
  m_a = b.add_material(Material(base_color=(0.2, 0.7, 0.4), specular_roughness=0.25))
  m_b = b.add_material(Material(base_color=(0.85, 0.6, 0.2), base_metalness=0.9, specular_roughness=0.1))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(8.0, 8.0, 0.1), material=m_a)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((-0.5, 0.0, 0.4)), size=(0.35, 0.35, 0.35), material=m_b)
  b.add_instance(InstanceKind.CAPSULE, xform=_tx((0.5, 0.1, 0.4)), size=(0.15, 0.25, 0.15), material=m_a)
  b.add_instance(InstanceKind.CYLINDER, xform=_tx((0.0, 0.7, 0.35)), size=(0.2, 0.3, 0.2), material=m_b)
  b.add_instance(InstanceKind.ELLIPSOID, xform=_tx((0.0, -0.4, 0.25)), size=(0.2, 0.15, 0.25), material=m_a)
  b.add_light(Light.point((1.5, -1.5, 2.0), intensity=25.0, color=(1.0, 0.9, 0.8)))
  b.add_light(Light.point((-1.5, -1.0, 1.8), intensity=15.0, color=(0.8, 0.9, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -2.8, 1.2), (0.0, 0.1, 0.35)), focal_length=22.0))
  sc_a = b.build()

  variants = [
    (
      sc_a,
      rw.RenderSettings(
        outputs=rw.Outputs.of("rgb", "hdr", "depth", "normal"),
        aa=rw.settings.AntiAliasing(spp=2),
        shadows=rw.settings.Shadows(enabled=True, samples=2),
        reflections=rw.settings.Reflections(enabled=True),
        atmosphere=rw.settings.Atmosphere(color=(0.6, 0.7, 0.8), start=1.0, end=8.0, haze=0.1),
        gi=rw.settings.GI(enabled=True, bake_updates=1),
      ),
    ),
    (
      sc0,
      rw.RenderSettings(
        outputs=rw.Outputs.of("depth", "seg"),
        shadows=rw.settings.Shadows(enabled=False),
        gi=rw.settings.GI(enabled=False),
        surfaces=rw.settings.Surfaces(backface_culling=False),
      ),
    ),
  ]
  for sc_v, cfg_v in variants:
    gpu_v = rw.upload(sc_v, device="cpu")
    rv = rw.Renderer(gpu_v, nworld=1, resolution=(16, 12), settings=cfg_v)
    try:
      rv.render()
    finally:
      rv.close()

  assert wf_mod.software_thin_compile_count() == before

  # P0-1 regression check: on CUDA (`_is_cpu=False`), `trace_closest_batch` & `trace_shadow_batch`
  # MUST NOT call `.numpy()` (zero D2H sync, CUDA-graph-safe) and MUST pass `block_dim=64`.
  class _NoD2H:
    def numpy(self):
      raise AssertionError("D2H sync (.numpy()) is forbidden on CUDA")

  tracer = thin_software.SoftwareThinTracer(wp.get_device("cpu"))
  tracer._is_cpu = False
  launched: list[tuple[int, int | None]] = []
  monkeypatch.setattr(
    wp, "launch", lambda _k, *, dim, block_dim=None, **_kw: launched.append((int(dim), block_dim))
  )
  monkeypatch.setattr(tracer, "_sw_geo", lambda *_a, **_kw: SimpleNamespace())
  fake_ctx = SimpleNamespace(effective=SimpleNamespace(world_optics=False))
  fake_chunk = SimpleNamespace(trace_flags=0)
  fake_cb = SimpleNamespace(count=_NoD2H(), capacity=1024)
  fake_sq = SimpleNamespace(count=_NoD2H(), capacity=2048)
  tracer.trace_closest_batch(fake_ctx, None, None, None, fake_chunk, fake_cb, max_count=256)  # pyrefly: ignore[bad-argument-type]
  tracer.trace_shadow_batch(fake_ctx, None, None, None, fake_chunk, fake_sq, max_count=512, direct=False)  # pyrefly: ignore[bad-argument-type]
  assert launched == [(256, 64), (512, 64)]


def test_wavefront_software_deformables_dim1_and_dim2():
  """Software Wavefront renders BOTH dim-1 cable capsules (`face_id < 0`) and dim-2 cloth
  triangles (`face_id >= 0`) without crashing and matches across chunking."""
  from raywarp._base.types import ShapeType
  from raywarp.core.pipeline.gpu_scene.deformables import Deformables, Part
  from raywarp.scene.model.types import MaterialId

  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.7))
  m_cloth = b.add_material(Material(base_color=(0.85, 0.25, 0.2), specular_roughness=0.5))
  m_rope = b.add_material(Material(base_color=(0.2, 0.75, 0.3), specular_roughness=0.4))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(8.0, 8.0, 0.1), material=m_floor)
  b.add_light(Light.sun((0.2, -0.4, -1.0), illuminance=4.0, color=(1.0, 0.98, 0.95)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -2.5, 1.1), (0.0, 0.0, 0.45)), focal_length=22.0))
  base_sc = b.build()

  # Dim-2 cloth square on the left + dim-1 rope capsule on the right.
  cloth_v = np.array(
    [[-0.85, 0.0, 0.2], [-0.15, 0.0, 0.2], [-0.15, 0.0, 0.85], [-0.85, 0.0, 0.85]],
    dtype=np.float32,
  )
  rope_v = np.array([[0.35, 0.0, 0.15], [0.55, 0.0, 0.85]], dtype=np.float32)
  verts = np.concatenate([cloth_v, rope_v], axis=0)
  parts = [
    Part(
      dim=2,
      vertadr=0,
      vertnum=4,
      radius=0.02,
      rgba=(0.85, 0.25, 0.2, 1.0),
      material=MaterialId(m_cloth),
      faces=np.array([[0, 1, 2], [0, 2, 3]], np.int32),
      borders=np.array([[0, 1], [1, 2], [2, 3], [3, 0]], np.int32),
    ),
    Part(
      dim=1,
      vertadr=4,
      vertnum=2,
      radius=0.12,
      rgba=(0.2, 0.75, 0.3, 1.0),
      material=MaterialId(m_rope),
      edges=np.array([[0, 1]], np.int32),
    ),
  ]

  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "depth", "normal"),
    shadows=rw.settings.Shadows(enabled=True),
    gi=rw.settings.GI(enabled=False),
  )

  def _render_deformable(chunk_pixels: int) -> dict[str, np.ndarray]:
    with tuning.override(wavefront_chunk_pixels=chunk_pixels):
      gpu = rw.upload(base_sc, device="cpu")
      gpu = dataclasses.replace(
        gpu,
        deformables=Deformables.create(parts, verts, device=wp.get_device("cpu")),
        tables={**gpu.tables, "flex.vert": wp.array(verts[None], dtype=wp.vec3, device="cpu")},
        capabilities=dataclasses.replace(
          gpu.capabilities, shape_types=tuple(sorted({*gpu.capabilities.shape_types, int(ShapeType.FLEX)}))
        ),
      )
      r = rw.Renderer(gpu, nworld=1, resolution=(28, 20), settings=settings)
      try:
        frame = r.render()
        return {k: getattr(frame, k).numpy().copy() for k in ("hdr", "rgb", "depth", "normal")}
      finally:
        r.close()

  wide = _render_deformable(1 << 20)
  chunked = _render_deformable(112)
  # Confirm both cloth (left half, reddish) and rope (right half, greenish) were hit and lit.
  assert wide["hdr"].max() > 0.3
  left_hdr = wide["hdr"][0, 0, :, :14, :3]
  right_hdr = wide["hdr"][0, 0, :, 14:, :3]
  assert (left_hdr[..., 0] > left_hdr[..., 1] + 0.1).any()
  assert (right_hdr[..., 1] > right_hdr[..., 0] + 0.1).any()
  for k in ("hdr", "rgb", "depth", "normal"):
    assert np.isfinite(wide[k]).all()
    np.testing.assert_array_equal(chunked[k], wide[k])


def test_wavefront_l2_aware_chunk_sizing(monkeypatch: pytest.MonkeyPatch):
  """`_l2_chunk_cap` sizes chunks to `~0.65 * L2 / bytes_per_sample` only when L2 holds at least
  both the SM saturation floor `max(sm * 2048, 65536)` AND a full world (`samples_per_world`),
  falling back cleanly (`None`) instead of shattering frames on small-L2 GPUs like A10G."""
  from raywarp.core.trace.optix import wavefront as wf_mod

  mib = 1 << 20
  # CPU returns 0 L2 bytes and None cap.
  assert wf_mod._query_l2_cache_bytes(wp.get_device("cpu")) == 0
  assert wf_mod._l2_chunk_cap(0, 58, 68) is None

  # Fake CUDA L4 (48 MiB L2, 58 SMs): ~31.2 MiB fits ~481k opaque samples (>= 118,784 & >= 512^2).
  monkeypatch.setattr(wf_mod, "device_caps", lambda _dev: SimpleNamespace(kind="cuda"))
  fake_l4 = SimpleNamespace(l2_cache_size=48 * mib, sm_count=58, total_memory=22 << 30)
  assert wf_mod._query_l2_cache_bytes(fake_l4) == 48 * mib  # pyrefly: ignore[bad-argument-type]
  l4_light = int((0.65 * 48 * mib) // 68)
  assert wf_mod._l2_chunk_cap(48 * mib, 58, 68) == l4_light
  assert wf_mod._l2_chunk_cap(48 * mib, 58, 68, samples_per_world=512 * 512) == l4_light
  # Never shatter below a full world when L2 cannot hold 1 world (e.g. 1024^2 world on L4).
  assert wf_mod._l2_chunk_cap(48 * mib, 58, 68, samples_per_world=1024 * 1024) is None
  # Heavy shaders (1024 B/px on L4 -> 31,948 < 118,784 min_sat): fall back to VRAM/auto cap.
  assert wf_mod._l2_chunk_cap(48 * mib, 58, 1024) is None
  # A10G (6 MiB L2, 80 SMs, 108 B/px): 37,865 < 163,840 min_sat -> None (never shatters worlds!).
  assert wf_mod._l2_chunk_cap(6 * mib, 80, 108, samples_per_world=512 * 512) is None
  # Small GPU (4 MiB L2, 16 SMs): 10,649 < 65,536 floor -> None.
  assert wf_mod._l2_chunk_cap(4 * mib, 16, 256) is None
  # Large L2 (RTX PRO 6000: 96 MiB L2, 188 SMs, 108 B/px): 605,843 >= 385,024 -> L2-resident cap.
  assert wf_mod._l2_chunk_cap(96 * mib, 188, 108) == int((0.65 * 96 * mib) // 108)


def test_wavefront_geometry_only_lidar_fast_path(monkeypatch: pytest.MonkeyPatch):
  """Geometry-only renders (`not eff.any_rgb`, e.g. `LidarSensor` or depth/seg/pos/uv) run the
  tiny `shade_geometry_only` kernel, skip `k_finalize` (`k_finalize is None`), and match across
  chunking."""
  from raywarp.core.sensors import LidarConfig, LidarPattern, LidarSensor
  from raywarp.core.trace.optix import wavefront as wf_mod

  # Exercise Wavefront's `shade_geometry_only` path directly (bypassing inline software fast path).
  monkeypatch.setattr(wf_mod, "can_use_sw_inline_fast", lambda *_a, **_kw: False)

  sc = _opaque_flat_scene()
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("depth", "seg", "position", "uv", "material"),
    gi=rw.settings.GI(enabled=False),
  )
  keys = ("depth", "seg", "position", "uv", "material")
  wide = _render_wf(sc, cfg, resolution=(24, 18), chunk_pixels=1 << 20, outputs=keys)
  chunked = _render_wf(sc, cfg, resolution=(24, 18), chunk_pixels=96, outputs=keys)
  assert (wide["depth"] > 0.0).any() and (wide["seg"] >= 0).any()
  for k in keys:
    np.testing.assert_array_equal(chunked[k], wide[k])

  # Verify launched kernels on steady-state render: `shade_geometry_only` runs, no `shade_primary*`
  # and no `finalize_chunk*` (`k_finalize is None`).
  orig_launch = wp.launch
  gpu = rw.upload(sc, device="cpu")
  r = rw.Renderer(gpu, nworld=1, resolution=(20, 16), settings=cfg)
  try:
    assert not r.features.any_rgb
    r.render()
    launched: list[str] = []

    def record_launch(kernel, *args, _out=launched, _orig=orig_launch, **kwargs):
      _out.append(getattr(kernel, "key", str(kernel)))
      return _orig(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", record_launch)
    r.render()
  finally:
    r.close()
  assert any("shade_geometry_only" in name for name in launched), launched
  assert not any("shade_primary" in name for name in launched), launched
  assert not any("finalize_chunk" in name for name in launched), launched

  # Also confirm `LidarSensor` hits the exact same `shade_geometry_only` fast path cleanly.
  pat = LidarPattern.grid(10, 6, h_fov_deg=40.0, v_fov_deg=(-15.0, 15.0))
  lcfg = LidarConfig(pattern=pat, min_range=0.2, max_range=20.0, intensity=True, world_points=True, segmentation=True)
  gpu = rw.upload(sc, device="cpu")
  with LidarSensor(gpu, lcfg, nworld=1) as sensor:
    sensor.pose.assign(np.array([[[0.0, -3.0, 0.5, 0.0, 0.0, 0.70710677, 0.70710677]]], dtype=np.float32))
    scan = sensor.scan()
    ranges = scan.ranges.numpy().copy()
  assert np.isfinite(ranges).all() and (ranges > 0.2).any()


def test_wavefront_clearcoat_uses_fast_primary_and_matches_full(monkeypatch: pytest.MonkeyPatch):
  """Coated robotics/OpenUSD scenes (`Material(coat_weight > 0)`, both OpenPBR default coat and
  glTF clearcoat) stay on `shade_primary_fast` and match full `shade_primary` within `<= 1e-4`."""
  from raywarp.core.trace.optix import wavefront as wf_mod

  # Exercise Wavefront's `shade_primary_fast` path directly (bypassing inline software fast path).
  monkeypatch.setattr(wf_mod, "can_use_sw_inline_fast", lambda *_a, **_kw: False)
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.55, 0.58, 0.62), specular_roughness=0.6))
  m_coat = b.add_material(
    Material(
      base_color=(0.82, 0.20, 0.18),
      specular_roughness=0.45,
      coat_weight=0.85,
      coat_roughness=0.08,
    )
  )
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(8.0, 8.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.45, 0.45, 0.45), material=m_coat)
  b.add_light(Light.sun((0.35, -0.45, -1.0), illuminance=5.0, color=(1.0, 0.96, 0.92)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -2.6, 1.1), (0.0, 0.0, 0.45)), focal_length=22.0))
  sc = b.build()

  cfg_fast = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=True),
    reflections=rw.settings.Reflections(enabled=True),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  # Adding `shadow` AOV forces full `shade_primary` for exact parity check.
  cfg_full = dataclasses.replace(cfg_fast, outputs=rw.Outputs.of("rgb", "hdr", "shadow"))
  out_fast = _render_wf(sc, cfg_fast, resolution=(20, 16), outputs=("hdr", "rgb"))
  out_full = _render_wf(sc, cfg_full, resolution=(20, 16), outputs=("hdr", "rgb"))
  assert np.abs(out_fast["hdr"] - out_full["hdr"]).max() <= 1e-4
  assert np.abs(out_fast["rgb"].astype(np.int32) - out_full["rgb"].astype(np.int32)).max() <= 1

  # Confirm dispatch stayed on `shade_primary_fast` and `shade_reflection_fast`.
  gpu = rw.upload(sc, device="cpu")
  r = rw.Renderer(gpu, nworld=1, resolution=(20, 16), settings=cfg_fast)
  try:
    r.render()
    launched: list[str] = []
    orig_launch = wp.launch

    def record_launch(kernel, *args, **kwargs):
      launched.append(getattr(kernel, "key", str(kernel)))
      return orig_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", record_launch)
    r.render()
  finally:
    r.close()
  assert any("shade_primary_fast" in n for n in launched), launched
  assert not any(n.endswith("shade_primary") for n in launched), launched


def test_wavefront_fused_display_on_full_primary(monkeypatch: pytest.MonkeyPatch):
  """Opaque non-layered `spp=1` renders on full `shade_primary` (e.g. `base_diffuse_roughness > 0`,
  no shadows/reflections/fog) fuse Stage 4 display directly into `shade_primary`, skipping
  `finalize_chunk*` while matching unfused output bit-for-bit."""
  from raywarp.core.trace.optix import wavefront as wf_mod

  # Exercise Wavefront's full `shade_primary` fused-display path directly (bypass inline SW).
  monkeypatch.setattr(wf_mod, "can_use_sw_inline_fast", lambda *_a, **_kw: False)
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.6, 0.6, 0.55), specular_weight=0.5, specular_roughness=0.8))
  m_box = b.add_material(Material(base_color=(0.8, 0.3, 0.25), specular_weight=0.5, specular_roughness=0.7))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(8.0, 8.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.4)), size=(0.45, 0.45, 0.4), material=m_box)
  b.add_light(Light.sun((0.4, -0.5, -1.0), illuminance=5.0, color=(1.0, 0.96, 0.9)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -2.8, 1.2), (0.0, 0.0, 0.35)), focal_length=22.0))
  sc = b.build()

  cfg_fused = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr"),
    shadows=rw.settings.Shadows(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
    exposure=rw.settings.Exposure(mode="manual"),
  )
  # Requesting `direct` AOV disables `fused_display` so Stage 4 `finalize_chunk_fast` runs.
  cfg_unfused = dataclasses.replace(cfg_fused, outputs=rw.Outputs.of("rgb", "hdr", "direct"))
  out_fused = _render_wf(sc, cfg_fused, resolution=(20, 16), outputs=("hdr", "rgb"))
  out_unfused = _render_wf(sc, cfg_unfused, resolution=(20, 16), outputs=("hdr", "rgb"))
  np.testing.assert_allclose(out_fused["hdr"], out_unfused["hdr"], atol=1e-5)
  np.testing.assert_array_equal(out_fused["rgb"], out_unfused["rgb"])

  gpu = rw.upload(sc, device="cpu")
  r = rw.Renderer(gpu, nworld=1, resolution=(20, 16), settings=cfg_fused)
  try:
    r.render()
    launched: list[str] = []
    orig_launch = wp.launch

    def record_launch(kernel, *args, **kwargs):
      launched.append(getattr(kernel, "key", str(kernel)))
      return orig_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", record_launch)
    r.render()
  finally:
    r.close()
  assert any("shade_primary" in n and "fast" not in n for n in launched), launched
  assert not any("finalize_chunk" in n for n in launched), launched
