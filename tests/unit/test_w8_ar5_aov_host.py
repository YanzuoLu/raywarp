"""W8 AR-5 regression tests:
1. Opportunity #7: AOV-only light/shadow/GI/post bypass (`Outputs.lit` / `Outputs.has_color`,
   `OUT_RGBA` gating, `_surface_aovs_only`, `Baked.grid_for` / `lights_struct`, and bit-exact
   parity including `emission` + visible area lights).
2. Opportunity #10: Eager host dispatch caches (`Outputs` cached properties, `Baked.probes()`
   static-GI fast path & `probe_key` cache, `Renderer._run_imaging` env/source caches, and
   `PerWorldTables.frame()` cache) with strict invalidation checks.
3. K065: Static `mount=None` free-camera auto-exposure skip with exact behavior on moving
   cameras, camera cuts, `reset_history()` / `reset_worlds()`, and dynamic lights.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.kernels.abi import output_layout as ol
from raywarp.core.pipeline import bake_keys
from raywarp.core.post.exposure.auto import AutoExposure
from raywarp.core.trace import frame_structs
from raywarp.scene.build.builder import MaterialId
from raywarp.scene.model.lights import Light, LightKind
from raywarp.scene.model.xform import quat_from_matrix

NO_GI = rw.settings.GI(enabled=False)


def _unit3(v: np.ndarray) -> np.ndarray:
  return v / math.sqrt(float(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))


def _look_at(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, np.float64)
  t = np.asarray(target, np.float64)
  fwd = _unit3(t - e)
  up_ref = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.98 else np.array([0.0, 1.0, 0.0])
  right = _unit3(np.cross(fwd, up_ref))
  up = np.cross(right, fwd)
  q = quat_from_matrix(np.column_stack([right, up, -fwd]))
  return np.array([e[0], e[1], e[2], q[0], q[1], q[2], q[3]], dtype=np.float32)


def _add_box(b: rw.SceneBuilder, lo: tuple[float, float, float], hi: tuple[float, float, float], mat: MaterialId) -> None:
  lo_a, hi_a = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
  xf = np.zeros((3, 4), dtype=np.float32)
  xf[:3, :3] = np.eye(3, dtype=np.float32)
  xf[:, 3] = (lo_a + hi_a) * 0.5
  b.add_instance("box", size=tuple(((hi_a - lo_a) * 0.5).tolist()), xform=xf, material=mat)


def _rgb_u8(arr: wp.array | None, h: int, w: int) -> np.ndarray:
  assert arr is not None
  raw = arr.numpy()
  if raw.dtype == np.uint32:
    return raw.view(np.uint8).reshape(1, 1, h, w, 4)[0, 0, ..., :3].astype(np.float32)
  return raw.reshape(1, 1, h, w, -1)[0, 0, ..., :3].astype(np.float32)


def _rich_multi_light_scene(*, n_extra_lights: int = 20, include_glass: bool = True) -> rw.GpuScene[None]:
  """Multi-light scene with textured floor, metal sphere, glossy box, optional refractive glass,
  emissive box, and a visible rect area light."""
  b = rw.SceneBuilder()
  checker = np.zeros((16, 16, 4), dtype=np.uint8)
  checker[..., 3] = 255
  for y in range(16):
    for x in range(16):
      checker[y, x, :3] = (210, 190, 160) if (x // 4 + y // 4) % 2 == 0 else (60, 80, 110)
  tex_id = b.add_texture(checker, colorspace="srgb")

  floor = b.add_material(
    rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.65).with_texture(
      rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(tex_id)
    )
  )
  metal = b.add_material(rw.Material(base_color=(0.85, 0.72, 0.40), base_metalness=1.0, specular_roughness=0.25))
  coated_emit = b.add_material(
    rw.Material(
      base_color=(0.9, 0.4, 0.2),
      specular_roughness=0.35,
      coat_weight=0.8,
      coat_roughness=0.1,
      extras=rw.scene.OpenPbrExtras(coat_color=(0.6, 0.9, 1.0)),
      emission_luminance=12.0,
      emission_color=(1.0, 0.5, 0.2),
    )
  )
  _add_box(b, (-3.0, -3.0, -0.1), (3.0, 3.0, 0.0), floor)
  _add_box(b, (-0.9, 0.3, 0.0), (-0.3, 0.9, 0.6), metal)
  _add_box(b, (0.3, 0.2, 0.0), (0.9, 0.8, 0.6), coated_emit)
  if include_glass:
    glass = b.add_material(
      rw.Material(
        base_color=(0.9, 0.95, 1.0),
        specular_roughness=0.05,
        transmission_weight=1.0,
        specular_ior=1.5,
      )
    )
    b.add_instance("sphere", size=(0.25, 0.25, 0.25), material=glass, xform=np.c_[np.eye(3), [0.0, -0.35, 0.35]])

  # Directional sun + visible rect area light + N point lights (> GRID_MIN_LIGHTS).
  b.add_light(Light.sun((-0.3, 0.4, -0.85), illuminance=25000.0))
  b.add_light(
    Light(
      kind=LightKind.RECT,
      intensity=150.0,
      color=(1.0, 0.95, 0.8),
      width=0.6,
      height=0.4,
      visible_in_primary_ray=True,
      xform=np.c_[np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], np.float32), [0.0, 1.8, 0.9]],
    )
  )
  for i in range(n_extra_lights):
    ang = 2.0 * math.pi * i / max(n_extra_lights, 1)
    b.add_light(
      Light(
        kind=LightKind.SPHERE,
        intensity=80.0,
        color=(1.0, 0.9, 0.8),
        radius=0.08,
        xform=np.c_[np.eye(3), [1.5 * math.cos(ang), 1.5 * math.sin(ang), 1.8]],
      )
    )
  return rw.upload(b.build(), device="cpu")


# ---------------------------------------------------------------------------
# 1. Opportunity #7: Outputs taxonomy + AOV-only light/shadow/GI/post bypass
# ---------------------------------------------------------------------------


def test_outputs_three_tier_properties_and_caching() -> None:
  """`Outputs` cleanly separates geometry-only, surface-AOV-only (`shaded=True, lit=False`),
  lit-non-color (`direct`/`indirect`/`shadow`), and color (`rgb`/`hdr`/`luminance`), with
  `@cached_property` preserving equality, hashing, and `dataclasses.replace`."""
  geo = rw.Outputs.of("depth", "seg", "position", "uv", normal=rw.settings.NormalOutput(frame="geometric"))
  assert not geo.shaded and not geo.lit and not geo.has_color
  assert geo.kinds is geo.kinds  # cached_property returns identical frozenset instance

  surf = rw.Outputs.of("albedo", "normal", "roughness", "metallic", "emission")
  assert surf.shaded and not surf.lit and not surf.has_color
  assert (ol.layout_of(surf).bits & ol.OUT_ANY_COLOR) == 0

  lit_only = rw.Outputs.of("direct", "indirect", "shadow")
  assert lit_only.shaded and lit_only.lit and not lit_only.has_color
  assert (ol.layout_of(lit_only).bits & ol.OUT_RGBA) != 0

  for kind in ("rgb", "hdr", "luminance"):
    c = rw.Outputs.of(kind)
    assert c.shaded and c.lit and c.has_color

  # Frozen dataclass equality, hash, and replace remain exact with cached properties populated.
  surf2 = rw.Outputs.of("albedo", "normal", "roughness", "metallic", "emission")
  assert surf == surf2 and hash(surf) == hash(surf2)
  with_rgb = dataclasses.replace(surf, rgb=rw.settings.ColorOutput())
  assert with_rgb.lit and with_rgb.has_color and "rgb" in with_rgb.kinds and "rgb" not in surf.kinds


def test_aov_only_bypass_zero_lights_shadows_gi_post_and_bit_exact_parity() -> None:
  """AOV-only (`albedo`, `normal`, `roughness`, `metallic`, `depth`) on a 22-light + glass +
  GI + penumbra + Contact AO + TAA + auto-exposure scene runs 0 lights, 0 shadows, 0 GI bakes,
  0 LightGrid/LightBVH bakes, 0 post passes, 0 hidden RGBA/HDR buffers, and matches full-render
  AOVs bit-identically (`0.00e+00`)."""
  scene = _rich_multi_light_scene(n_extra_lights=20, include_glass=False)
  pose = _look_at((0.0, -2.2, 1.1), (0.0, 0.4, 0.35)).reshape(1, 1, 7)

  aov_out = rw.Outputs.of("albedo", "normal", "roughness", "metallic", "depth")
  full_out = rw.Outputs.of("rgb", "albedo", "normal", "roughness", "metallic", "depth")

  aov_cfg = rw.RenderSettings.balanced(
    outputs=aov_out,
    **{
      "performance.traversal": "software",
      "gi.enabled": True,
      "gi.spacing": 1.0,
      "gi.rays": 16,
      "gi.bake_updates": 2,
      "lighting.contact_ao": 0.35,
      "exposure.mode": "auto",
    },
  )
  # Reference full render with `aa.mode="none"` so primary rays hit identical pixel centers.
  ref_cfg = rw.RenderSettings.balanced(
    outputs=full_out,
    **{
      "performance.traversal": "software",
      "aa.mode": "none",
      "gi.enabled": True,
      "gi.spacing": 1.0,
      "gi.rays": 16,
      "gi.bake_updates": 2,
      "lighting.contact_ao": 0.35,
      "exposure.mode": "auto",
    },
  )

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(24, 18), settings=aov_cfg) as r_aov:
    r_aov.camera_pose.assign(pose)
    r_aov.render()
    wp.synchronize()
    eff = r_aov.features
    assert eff.any_rgb is True
    assert eff.nlight == 0
    assert eff.shadows is False
    assert eff.gi is False
    assert eff.glossy == 0
    assert eff.refraction is False
    assert eff.transparency is False
    assert eff.env_lit is False
    assert eff.culling is False
    assert r_aov._baked.gi is None  # noqa: SLF001
    assert r_aov._baked.grid is None  # noqa: SLF001
    assert r_aov._baked.light_bvh is None  # noqa: SLF001
    assert r_aov._imaging is None  # noqa: SLF001
    assert r_aov._proxies is None  # noqa: SLF001
    assert r_aov._taa is None  # noqa: SLF001
    assert r_aov._history is None  # noqa: SLF001
    assert not r_aov._buffers.layout.has("rgb")  # noqa: SLF001
    assert not r_aov._buffers.layout.has("hdr")  # noqa: SLF001
    assert frame_structs.lights_struct(r_aov.context(), None).nlight == 0
    got = {k: getattr(r_aov.outputs, k).numpy().copy() for k in ("albedo", "normal", "roughness", "metallic", "depth")}

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(24, 18), settings=ref_cfg) as r_ref:
    r_ref.camera_pose.assign(pose)
    r_ref.render()
    wp.synchronize()
    assert r_ref.features.nlight == scene.nlight
    assert r_ref.features.shadows is True
    assert r_ref.features.gi is True
    want = {k: getattr(r_ref.outputs, k).numpy().copy() for k in ("albedo", "normal", "roughness", "metallic", "depth")}

  for k in ("albedo", "normal", "roughness", "metallic", "depth"):
    max_diff = float(np.max(np.abs(got[k].astype(np.float64) - want[k].astype(np.float64))))
    assert max_diff == 0.0, f"{k} differed from full render: max_diff={max_diff:.3e}"


def test_aov_only_glass_scene_disables_refraction_and_light_bvh() -> None:
  """Even on a scene with refractive glass + >64 lights (`light_bvh`), AOV-only resolves
  `nlight=0`, `refraction=False`, `transparency=False`, and builds no LightBVH."""
  scene = _rich_multi_light_scene(n_extra_lights=68, include_glass=True)
  cfg = rw.RenderSettings.balanced(
    outputs=rw.Outputs.of("albedo", "normal", "roughness"),
    **{"performance.traversal": "software", "gi.enabled": True, "lighting.light_bvh": True},
  )
  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(16, 12), settings=cfg) as r:
    r.camera_pose.assign(_look_at((0.0, -2.2, 1.1), (0.0, 0.3, 0.35)).reshape(1, 1, 7))
    r.render()
    assert r.features.nlight == 0
    assert r.features.refraction is False
    assert r.features.transparency is False
    assert r.features.gi is False
    assert r._baked.light_bvh is None  # noqa: SLF001
    assert r._baked.grid is None  # noqa: SLF001
    assert not r._buffers.layout.has("rgb")  # noqa: SLF001


def test_emission_aov_only_keeps_visible_lights_and_clearcoat_with_zero_direct_lighting() -> None:
  """`Outputs.of("emission")` alone keeps `visible_lights` and clearcoat emission attenuation
  while zeroing direct lights/shadows/GI/post and matching a full lit render bit-identically."""
  scene = _rich_multi_light_scene(n_extra_lights=8, include_glass=False)
  pose = _look_at((0.0, -2.2, 1.0), (0.2, 1.2, 0.65)).reshape(1, 1, 7)

  em_cfg = rw.RenderSettings.balanced(
    outputs=rw.Outputs.of("emission"),
    **{"performance.traversal": "software", "gi.enabled": True, "lighting.visible_lights": True},
  )
  ref_cfg = rw.RenderSettings.balanced(
    outputs=rw.Outputs.of("rgb", "emission"),
    **{
      "performance.traversal": "software",
      "aa.mode": "none",
      "gi.enabled": False,
      "lighting.visible_lights": True,
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
    },
  )
  em_cfg = em_cfg.replace(**{"exposure.mode": "manual", "exposure.ev100": 0.0})

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(24, 18), settings=em_cfg) as r_em:
    r_em.camera_pose.assign(pose)
    r_em.render()
    assert r_em.features.nlight == 0
    assert r_em.features.shadows is False
    assert r_em.features.gi is False
    assert r_em.features.visible_lights is True
    assert r_em._imaging is None  # noqa: SLF001
    assert not r_em._buffers.layout.has("rgb")  # noqa: SLF001
    assert r_em.outputs.emission is not None
    got = r_em.outputs.emission.numpy().copy()

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(24, 18), settings=ref_cfg) as r_ref:
    r_ref.camera_pose.assign(pose)
    r_ref.render()
    assert r_ref.outputs.emission is not None
    want = r_ref.outputs.emission.numpy().copy()

  assert float(got.max()) > 1.0  # saw both emissive box and visible rect light
  np.testing.assert_array_equal(got, want)


# ---------------------------------------------------------------------------
# 2. Opportunity #10: Eager host dispatch caches & invalidation
# ---------------------------------------------------------------------------


def test_baked_probes_static_fast_path_and_invalidation(monkeypatch: pytest.MonkeyPatch) -> None:
  """On a static `nworld == 1` frozen GI scene, steady-state frames skip both `probe_key()` and
  `vol.groups.track()`, while settings changes, `reset_worlds()`, `update_gi()`, and dynamic
  `PerWorld` lights/transforms invalidate immediately."""
  scene = _rich_multi_light_scene(n_extra_lights=1, include_glass=False)
  pose = _look_at((0.0, -2.0, 1.0), (0.0, 0.3, 0.35)).reshape(1, 1, 7)
  cfg = rw.RenderSettings.balanced(
    **{
      "performance.traversal": "software",
      "gi.enabled": True,
      "gi.spacing": 1.0,
      "gi.rays": 16,
      "gi.bake_updates": 2,
    }
  )

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(16, 12), settings=cfg) as r:
    r.camera_pose.assign(pose)
    # Warm frames: bake on frame 0, auto-lock on frame 1, re-arm static GI on frame 2.
    for _ in range(3):
      r.render()
    assert r._baked._static_gi_ok is True  # noqa: SLF001
    vol = r._baked.gi  # noqa: SLF001
    assert vol is not None

    track_calls = 0
    key_calls = 0
    orig_track = vol.groups.track
    orig_probe_key = bake_keys.probe_key

    def _spy_track(*args: object, **kwargs: object) -> None:
      nonlocal track_calls
      track_calls += 1
      orig_track(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]

    def _spy_probe_key(*args: object, **kwargs: object) -> tuple[object, ...]:
      nonlocal key_calls
      key_calls += 1
      return orig_probe_key(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]

    monkeypatch.setattr(vol.groups, "track", _spy_track)
    monkeypatch.setattr(bake_keys, "probe_key", _spy_probe_key)

    # Steady-state frames must hit the fast path: 0 track() launches, 0 probe_key() rebuilds.
    for _ in range(5):
      r.render()
    assert track_calls == 0
    assert key_calls == 0

    # `reset_worlds()` bypasses the static fast path on the next frame (re-checks cleanly).
    r.reset_worlds()
    assert r._baked._reset_pending  # noqa: SLF001
    r.render()
    assert not r._baked._reset_pending  # noqa: SLF001

    # `update_gi()` forces probe updates even when `_static_gi_ok` is True.
    updates_before = r._baked.log.updates  # noqa: SLF001
    r.update_gi(updates=1)
    assert r._baked.log.updates == updates_before + 1  # noqa: SLF001

    # Settings change (`gi.spacing`) invalidates `probe_key` cache and re-bakes immediately!
    bakes_before = len(r._baked.log.bakes)  # noqa: SLF001
    r.update_settings(**{"gi.spacing": 0.75})
    r.render()
    assert key_calls >= 1
    assert len(r._baked.log.bakes) == bakes_before + 1  # noqa: SLF001

  # With `PerWorld(light=["strength"])` or `PerWorld(pose=...)`, dynamic lights invalidate GI!
  pw = rw.PerWorld(light=["strength"], pose=["*"])
  with rw.Renderer(
    scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(16, 12), settings=cfg, per_world=pw
  ) as r_dyn:
    r_dyn.camera_pose.assign(pose)
    r_dyn.render()
    assert r_dyn._baked._static_gi_ok is False  # noqa: SLF001
    s0 = r_dyn.per_world["light.strength"].numpy().copy()
    r_dyn.per_world["light.strength"].assign(s0 * 0.1)
    r_dyn.render()
    assert r_dyn._baked._dynamic_shared is True  # noqa: SLF001


def test_imaging_env_and_per_world_frame_caches_and_invalidation(monkeypatch: pytest.MonkeyPatch) -> None:
  """`Renderer._cached_imaging_env` / `_cached_imaging_source` and `PerWorldTables.frame()` reuse
  cached structs on steady-state frames and invalidate on settings, `bind_per_world`,
  `bind_outputs`, and `reset_worlds`."""
  scene = _rich_multi_light_scene(n_extra_lights=1, include_glass=False)
  pose = _look_at((0.0, -2.0, 1.0), (0.0, 0.3, 0.35)).reshape(1, 1, 7)
  pw = rw.PerWorld(light=["strength"])
  cfg = rw.RenderSettings.balanced(**{"performance.traversal": "software", "gi.enabled": False})

  with rw.Renderer(
    scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(16, 12), settings=cfg, per_world=pw
  ) as r:
    r.camera_pose.assign(pose)
    # PerWorldTables.frame() returns identical Frame object on steady-state calls.
    slots = r._scene_slots(None)  # noqa: SLF001
    f1 = r._per_world.frame(slots, absent=r._absent, env_lit=r.features.env_lit)  # noqa: SLF001
    f2 = r._per_world.frame(slots, absent=r._absent, env_lit=r.features.env_lit)  # noqa: SLF001
    assert f1 is f2
    # Invalidates on `env_lit` flip.
    f3 = r._per_world.frame(slots, absent=r._absent, env_lit=not r.features.env_lit)  # noqa: SLF001
    assert f3 is not f1
    # Invalidates on `bind_per_world`.
    r.render()
    f_before_bind = r._per_world.frame(r._scene_slots(None), absent=r._absent, env_lit=r.features.env_lit)  # noqa: SLF001
    strength_arr = r.per_world["light.strength"]
    assert isinstance(strength_arr, wp.array)
    replacement = wp.clone(strength_arr)
    r.bind_per_world("light.strength", replacement)
    f_after_bind = r._per_world.frame(r._scene_slots(None), absent=r._absent, env_lit=r.features.env_lit)  # noqa: SLF001
    assert f_after_bind is not f_before_bind
    assert f_after_bind.light_strength.ptr == replacement.ptr

    # `_run_imaging` caches `frame_structs.environment` on steady-state frames.
    r.render()
    env_calls = 0
    orig_env = frame_structs.environment

    def _spy_env(ctx: object, frame: object) -> object:
      nonlocal env_calls
      env_calls += 1
      return orig_env(ctx, frame)  # pyrefly: ignore[bad-argument-type]

    monkeypatch.setattr(frame_structs, "environment", _spy_env)
    env_cached = r._imaging_env_cache  # noqa: SLF001
    assert env_cached is not None
    for _ in range(4):
      r.render()
    assert env_calls == 0
    assert r._imaging_env_cache is env_cached  # noqa: SLF001

    # Settings change (`lighting.fill` bumps generation) invalidates imaging env cache immediately.
    r.update_settings(**{"lighting.fill": 0.05})
    r.render()
    assert env_calls >= 1
    env_after_fill = r._imaging_env_cache  # noqa: SLF001
    assert env_after_fill is not None and env_after_fill[1] is not env_cached[1]
    calls_after_fill = env_calls
    r.render()
    assert env_calls == calls_after_fill
    assert r._imaging_env_cache is env_after_fill  # noqa: SLF001

    # `bind_outputs` invalidates cached imaging `Source` / `EnvironmentArrays`.
    custom_rgb = wp.zeros((1, 1, 12, 16), dtype=wp.uint32, device="cpu")
    r.bind_outputs(rgb=custom_rgb)
    r.render()
    assert env_calls > calls_after_fill
    assert r._imaging_env_cache is not env_after_fill  # noqa: SLF001


# ---------------------------------------------------------------------------
# 3. K065: Free-cam static auto-exposure skip & safety gates
# ---------------------------------------------------------------------------


def test_k065_free_cam_auto_exposure_skip_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
  """K065 skips `AutoExposure.run()` on converged static `mount=None` free cameras, stays off on
  moving cameras (no `_changed()` thrash), immediately re-triggers on camera cuts and
  `reset_history()`/`reset_worlds()`, and never engages when lights are dynamic."""
  b = rw.SceneBuilder()
  bright = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), emission_luminance=400.0))
  dim = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6), emission_luminance=0.5))
  shell = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  _add_box(b, (-30.0, -15.0, -0.2), (30.0, 15.0, 0.0), shell)
  _add_box(b, (-12.0, 2.0, 0.0), (-4.0, 2.3, 6.0), bright)
  _add_box(b, (5.0, 2.0, 0.0), (13.0, 2.3, 6.0), dim)
  b.add_light(Light.sun((-0.3, 0.4, -0.8), illuminance=5.0))
  scene = rw.upload(b.build(), device="cpu")

  p_bright = _look_at((-8.0, -1.0, 2.5), (-8.0, 2.0, 2.5)).reshape(1, 1, 7)
  p_dim = _look_at((9.0, -1.0, 2.5), (9.0, 2.0, 2.5)).reshape(1, 1, 7)

  cfg = rw.RenderSettings.balanced(
    **{
      "performance.traversal": "software",
      "gi.enabled": False,
      "exposure.mode": "auto",
      "exposure.adaptation": "locked",
      "environment.enabled": False,
      "environment.background": False,
    }
  )

  # 1. Static free camera: locks on frame 1 and skips AutoExposure.run() on frames 2..5!
  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(20, 16), settings=cfg) as r:
    assert r._imaging is not None and r._imaging.auto is not None  # noqa: SLF001
    auto_runs = 0
    orig_run = AutoExposure.run

    def _spy_run(self: AutoExposure, *args: object, **kwargs: object) -> None:
      nonlocal auto_runs
      auto_runs += 1
      orig_run(self, *args, **kwargs)  # pyrefly: ignore[bad-argument-type]

    monkeypatch.setattr(AutoExposure, "run", _spy_run)

    r.camera_pose.assign(p_bright)
    r.render()  # Frame 0: meters & locks (valid == 1), camera touched this frame -> not skipped yet
    assert auto_runs == 1 and not r._auto_locked  # noqa: SLF001
    r.render()  # Frame 1: camera static -> arms `_auto_locked = True`
    assert auto_runs == 2 and r._auto_locked  # noqa: SLF001
    rgb_locked = _rgb_u8(r.outputs.rgb, 16, 20).copy()
    ev_bright = float(r._imaging.auto.ev.numpy()[0, 0])  # noqa: SLF001

    # Frames 2..5: `AutoExposure.run()` is skipped completely!
    for _ in range(4):
      r.render()
    assert auto_runs == 2, f"expected 0 AutoExposure.run calls while locked, got {auto_runs - 2}"
    rgb_after = _rgb_u8(r.outputs.rgb, 16, 20)
    assert float(np.max(np.abs(rgb_after - rgb_locked))) <= 2.0  # TAA settles smoothly at identical EV

    # 2. Sudden camera cut (17 m teleport to dim alcove): unlocks and re-meters on Frame 0!
    r.camera_pose.assign(p_dim)
    assert not r._auto_locked  # noqa: SLF001
    r.render()
    assert auto_runs == 3
    ev_dim = float(r._imaging.auto.ev.numpy()[0, 0])  # noqa: SLF001
    assert ev_dim < ev_bright - 3.5, f"camera cut did not re-meter: bright={ev_bright:.2f}, dim={ev_dim:.2f}"
    assert float(_rgb_u8(r.outputs.rgb, 16, 20).mean()) > 35.0

    # 3. Re-locks again on static dim view, then `reset_history()` immediately unlocks & re-meters!
    r.render()
    assert r._auto_locked  # noqa: SLF001
    runs_before_reset = auto_runs
    r.render()
    assert auto_runs == runs_before_reset  # skipped again!
    r.reset_history()
    assert not r._auto_locked  # noqa: SLF001
    r.render()
    assert auto_runs == runs_before_reset + 1

    # 4. Moving camera every frame: never locks and never thrashes `_generation`!
    r.camera_pose.assign(p_bright)
    r.render()
    gen_start = r._generation  # noqa: SLF001
    for k in range(1, 5):
      p_k = _look_at((-8.0 + 0.1 * k, -1.0, 2.5), (-8.0 + 0.1 * k, 2.0, 2.5)).reshape(1, 1, 7)
      r.camera_pose.assign(p_k)
      r.render()
      assert not r._auto_locked  # noqa: SLF001
    assert r._generation == gen_start  # noqa: SLF001

  # 5. Dynamic lights (`PerWorld(light=["strength"])`) never engage free-cam K065 auto-skip.
  pw = rw.PerWorld(light=["strength"])
  with rw.Renderer(
    scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(16, 12), settings=cfg, per_world=pw
  ) as r_dyn:
    r_dyn.camera_pose.assign(p_bright)
    for _ in range(4):
      r_dyn.render()
    assert r_dyn._auto_locked is False  # noqa: SLF001
    assert r_dyn._auto_skip_eligible() is False  # noqa: SLF001
