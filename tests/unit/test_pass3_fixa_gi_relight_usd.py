"""Targeted regression unit tests for Pass-3 Fix Subagent A (GI, Basis, Relight, Portals, Cache,
USD Preview Materials, OpenPBR Coverage, Warmup & Sky cleanup)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import warp as wp
from PIL import Image

import raywarp as rw
from raywarp._base.records import record_field
from raywarp.core.shade.gi import cube as gi_cube
from raywarp.core.shade.gi import probes as gi_probes
from raywarp.core.shade.gi import relight as gi_relight
from raywarp.core.shade.gi import slots as gi_slots
from raywarp.core.shade.lights import portals as portals_lib
from raywarp.core.shade.lights import punctual as punctual_lib
from raywarp.core.shade.materials import brdf as brdf_lib
from raywarp.core.shade.materials import material as mat_lib
from raywarp.scene.model import openpbr
from raywarp.scene.model.types import AlphaMode


def _box_room_with_area_light(*, kind: rw.scene.LightKind, size: tuple[float, float], radius: float, intensity: float) -> rw.Scene:
  """Closed diffuse box room with a single area light (RectLight or SphereLight)."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.75, 0.75, 0.75), base_metalness=0.0, specular_weight=0.0, specular_roughness=1.0))
  # 6 walls enclosing [-2.5, 2.5] x [-2.5, 2.5] x [0, 3.0]
  boxes = [
    ((-2.6, -2.6, -0.1), (2.6, 2.6, 0.0)),
    ((-2.6, -2.6, 3.0), (2.6, 2.6, 3.1)),
    ((-2.6, -2.6, 0.0), (-2.5, 2.6, 3.0)),
    ((2.5, -2.6, 0.0), (2.6, 2.6, 3.0)),
    ((-2.6, -2.6, 0.0), (2.6, -2.5, 3.0)),
    ((-2.6, 2.5, 0.0), (2.6, 2.6, 3.0)),
  ]
  for lo, hi in boxes:
    lo_a, hi_a = np.asarray(lo), np.asarray(hi)
    b.add_instance("box", size=tuple((hi_a - lo_a) / 2.0), xform=np.c_[np.eye(3), (lo_a + hi_a) / 2.0], material=wall)
  # Light near ceiling facing down (-z).
  if kind == rw.scene.LightKind.RECT:
    light = rw.Light(
      kind=kind,
      intensity=intensity,
      width=size[0],
      height=size[1],
      xform=np.c_[np.eye(3), [0.0, 0.0, 2.7]],
    )
  else:
    light = rw.Light(
      kind=kind,
      intensity=intensity,
      radius=radius,
      xform=np.c_[np.eye(3), [0.0, 0.0, 2.7]],
    )
  b.add_light(light)
  return b.build()


@pytest.mark.parametrize(
  ("kind", "size", "radius", "intensity"),
  [
    # 4m x 4m RectLight (A = 16 m^2): previously 16x too bright in gi.basis=True!
    (rw.scene.LightKind.RECT, (4.0, 4.0), 0.0, 200.0),
    # 5cm radius SphereLight (A = 0.00785 m^2): previously 127x too dark in gi.basis=True!
    (rw.scene.LightKind.SPHERE, (0.0, 0.0), 0.05, 200.0),
  ],
  ids=["large_rect_4x4", "small_sphere_5cm"],
)
def test_basis_gi_area_light_matches_standard_gi(
  kind: rw.scene.LightKind, size: tuple[float, float], radius: float, intensity: float
) -> None:
  """Audit B P0-1: Basis GI (`gi.basis=True`) applies `area_radiance` `1/area` scaling so large
  RectLights and small SphereLights match standard baked GI."""
  scene_host = _box_room_with_area_light(kind=kind, size=size, radius=radius, intensity=intensity)

  def _render_indirect(use_basis: bool) -> np.ndarray:
    with wp.ScopedDevice("cpu"):
      gpu = rw.upload(scene_host)
      settings = rw.RenderSettings(
        outputs=rw.Outputs.of("hdr", "indirect"),
        performance=rw.settings.Performance(traversal="software"),
        lighting=rw.settings.Lights(area_lights="ltc"),
        gi=rw.settings.GI(enabled=True, basis=use_basis, spacing=1.0, max_probes=32, rays=64, bake_updates=4),
        environment=rw.settings.Environment(enabled=False),
      )
      with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=90.0)], resolution=(12, 12), settings=settings) as r:
        r.camera_pose.assign(np.array([[[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
        r.render()
        assert r.outputs.indirect is not None
        return r.outputs.indirect.numpy()[0, 0, ..., :3].astype(np.float64)

  ref = _render_indirect(False)
  basis = _render_indirect(True)
  ref_mean = float(ref.mean())
  basis_mean = float(basis.mean())
  assert ref_mean > 0.0 and basis_mean > 0.0
  ratio = basis_mean / ref_mean
  assert 0.7 < ratio < 1.4, f"Basis GI vs standard GI ratio {ratio:.3f} (basis={basis_mean:.4f}, ref={ref_mean:.4f})"


def test_basis_dark_sky_revival_and_ambient_decoupling() -> None:
  """Audit B P1-4: Basis GI baked with world-0 `env_intensity=0` revives sky in world 1
  (`env_intensity=2`), keeping world-0 sky at 0 and `ambient_radiance`/emissive decoupled."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), base_metalness=0.0, specular_weight=0.0, specular_roughness=1.0))
  # Open-top floor + 3 walls so probes see the sky.
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=wall)
  b.add_instance("box", size=(2.0, 0.05, 1.0), xform=np.c_[np.eye(3), [0.0, 2.0, 1.0]], material=wall)
  b.add_environment(rw.scene.EnvironmentLight(intensity=5.0))
  scene_host = b.build()

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(scene_host)
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("hdr", "indirect"),
      performance=rw.settings.Performance(traversal="software"),
      gi=rw.settings.GI(enabled=True, basis=True, spacing=1.0, max_probes=32, rays=64, bake_updates=4),
      environment=rw.settings.Environment(enabled=True),
    )
    per_world = rw.PerWorld(env=["intensity"])
    with rw.Renderer(gpu, nworld=2, cameras=[rw.CameraSpec(fovy=90.0)], resolution=(8, 8), settings=settings, per_world=per_world) as r:
      r.camera_pose.assign(np.tile(np.array([0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0], np.float32), (2, 1, 1)))
      r.per_world["env.intensity"].assign(np.array([0.0, 2.0], np.float32))
      r.render()
      assert r.outputs.indirect is not None
      ind = r.outputs.indirect.numpy()[:, 0, ..., :3].astype(np.float64)
      assert ind[0].mean() < 1e-4, f"World 0 (env=0) should have 0 sky GI, got {ind[0].mean()}"
      assert ind[1].mean() > 0.1, f"World 1 (env=2) failed to revive sky baked at env=0: got {ind[1].mean()}"


def test_relight_resolve_dim_to_bright_overflow_and_neutral_dark_floor() -> None:
  """Audit B P0-2: `relight.resolve` uses an absolute floor for `dark` (catching tiny neutral
  references) AND spills `e_mine > RATIO_MAX * e_ref` overflow into `out_delta` so >16x dim->bright
  DR reconstructs `e_mine` without clipping at 16x."""
  dev = wp.get_device("cpu")
  vol_scale = 1.0
  field = gi_probes.RelightField()
  field.counts = wp.vec3i(1, 1, 1)
  field.tiles = 1
  field.rows = 2
  texels = wp.zeros((1, 6 * 2, 1, 4), dtype=wp.float16, device=dev)
  delta_texels = wp.zeros_like(texels)
  traced = wp.zeros((2, 6), dtype=wp.vec3, device=dev)
  traced_delta = wp.zeros((2, 6), dtype=wp.vec3, device=dev)
  ref_e = wp.zeros(6, dtype=wp.vec3, device=dev)
  # 2 worlds, 1 cell, 1 sample * 6 faces, vec3.
  sums = np.zeros((2, 1, 6, 3), dtype=np.float32)
  ref = np.zeros((1, 1, 6, 3), dtype=np.float32)
  # World 0: lit reference 0.01 -> mine 1.0 (100x brighter, exceeds RATIO_MAX=16).
  ref[0, 0, :, :] = 0.01
  sums[0, 0, :, :] = 1.0
  # World 1: tiny neutral dark reference 1e-8 -> mine 2.0 (previously missed `dark = 1e-4 * mean`).
  # Test with a second launch using ref = 1e-8.
  sample_w = wp.ones((1, 1), dtype=float, device=dev)
  face_w = wp.ones(6, dtype=float, device=dev)
  gate = wp.ones(1, dtype=int, device=dev)
  changed = wp.ones(2, dtype=wp.int32, device=dev)

  # Case 1: 100x dim -> bright (e_ref=0.01, e_mine=1.0)
  wp.launch(
    gi_relight.resolve,
    dim=(1, 6),
    inputs=[
      field,
      wp.array(sums[:1], dtype=wp.vec3, device=dev),
      wp.array(ref, dtype=wp.vec3, device=dev),
      sample_w,
      face_w,
      vol_scale,
      gate,
      changed,
    ],
    outputs=[texels, delta_texels, traced, traced_delta, ref_e],
    device=dev,
  )
  r0 = traced.numpy()[0, 0]
  d0 = traced_delta.numpy()[0, 0]
  recon0 = r0 * 0.01 + d0 / vol_scale
  np.testing.assert_allclose(r0, [16.0, 16.0, 16.0], rtol=1e-4)
  np.testing.assert_allclose(recon0, [1.0, 1.0, 1.0], rtol=1e-3)
  np.testing.assert_allclose(ref_e.numpy()[0], [0.01, 0.01, 0.01], rtol=1e-4)

  # Case 1b: pure linear 200x ramp in store_linear spills (200 - 16) * ref_e into delta_texels.
  ratio_200 = wp.full((1, 6), wp.vec3(200.0, 200.0, 200.0), dtype=wp.vec3, device=dev)
  lin_auth = wp.array([gi_slots.AUTHORED], dtype=wp.int32, device=dev)
  dummy_p = wp.ones((1, 2), dtype=wp.vec3, device=dev)
  wp.launch(
    gi_relight.store_linear,
    dim=(1, 6),
    inputs=[field, ratio_200, ref_e, traced_delta, dummy_p, dummy_p, dummy_p, lin_auth, gate, vol_scale],
    outputs=[texels, delta_texels],
    device=dev,
  )
  t_lin = texels.numpy()[0, 0, 0, :3].astype(np.float32) + 1.0
  d_lin = delta_texels.numpy()[0, 0, 0, :3].astype(np.float32)
  np.testing.assert_allclose(t_lin, [16.0, 16.0, 16.0], rtol=1e-3)
  np.testing.assert_allclose(t_lin * 0.01 + d_lin / vol_scale, [2.0, 2.0, 2.0], rtol=2e-3)

  # Case 2: tiny neutral dark reference (e_ref=1e-8, e_mine=2.0)
  ref_dark = np.full((1, 1, 6, 3), 1.0e-8, dtype=np.float32)
  sums_dark = np.full((1, 1, 6, 3), 2.0, dtype=np.float32)
  wp.launch(
    gi_relight.resolve,
    dim=(1, 6),
    inputs=[
      field,
      wp.array(sums_dark, dtype=wp.vec3, device=dev),
      wp.array(ref_dark, dtype=wp.vec3, device=dev),
      sample_w,
      face_w,
      vol_scale,
      gate,
      changed,
    ],
    outputs=[texels, delta_texels, traced, traced_delta, ref_e],
    device=dev,
  )
  r1 = traced.numpy()[0, 0]
  d1 = traced_delta.numpy()[0, 0]
  recon1 = r1 * 1.0e-8 + d1 / vol_scale
  np.testing.assert_allclose(recon1, [2.0, 2.0, 2.0], rtol=1e-3)


def test_relight_slots_decouple_emissive_from_env_intensity() -> None:
  """Audit B P1-4: `slots.slot_power` keeps a separate constant emissive/ambient slot at 1.0 when
  `env_intensity` drops to 0.0."""
  dev = wp.get_device("cpu")
  packed = wp.zeros((2, 1), dtype=punctual_lib.Light, device=dev)
  slot_of = wp.array([0], dtype=wp.int32, device=dev)
  env_int = wp.array([0.0, 3.0], dtype=float, device=dev)
  power = wp.zeros((2, 3), dtype=wp.vec3, device=dev)  # 1 light + 1 sky + 1 const
  wp.launch(gi_slots.slot_power, dim=2, inputs=[packed, slot_of, env_int, 2], outputs=[power], device=dev)
  p = power.numpy()
  np.testing.assert_allclose(p[0, 1], [0.0, 0.0, 0.0], atol=1e-6)  # sky = 0
  np.testing.assert_allclose(p[0, 2], [1.0, 1.0, 1.0], atol=1e-6)  # const = 1
  np.testing.assert_allclose(p[1, 1], [3.0, 3.0, 3.0], atol=1e-6)  # sky = 3
  np.testing.assert_allclose(p[1, 2], [1.0, 1.0, 1.0], atol=1e-6)  # const = 1


def test_relight_step_zero_d2h_sync_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
  """Audit B P1-1: Eager `Relight.step()` performs 0 `host_copy` D2H syncs on CUDA."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_weight=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=wall)
  b.add_instance("box", size=(2.0, 0.05, 1.5), xform=np.c_[np.eye(3), [0.0, 2.0, 1.5]], material=wall)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=50.0, radius=0.05, xform=np.c_[np.eye(3), [0.0, 0.0, 1.5]]))
  scene_host = b.build()

  has_cuda = wp.get_cuda_device_count() > 0
  dev_name = "cuda:0" if has_cuda else "cpu"
  with wp.ScopedDevice(dev_name):
    gpu = rw.upload(scene_host)
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("hdr"),
      performance=rw.settings.Performance(traversal="auto" if has_cuda else "software"),
      gi=rw.settings.GI(enabled=True, basis=False, spacing=1.0, max_probes=32, rays=32, bake_updates=2),
      environment=rw.settings.Environment(enabled=False),
    )
    per_world = rw.PerWorld(material=["base_color"])
    with rw.Renderer(gpu, nworld=2, cameras=[rw.CameraSpec(fovy=90.0)], resolution=(8, 8), settings=settings, per_world=per_world) as r:
      r.camera_pose.assign(np.tile(np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], np.float32), (2, 1, 1)))
      r.per_world["material.base_color"].assign(np.array([[[0.7, 0.7, 0.7, 1.0]], [[0.9, 0.2, 0.2, 1.0]]], np.float32))
      r.render()  # initial bake (creates Relight)
      assert r.debug.gi_volume is not None and r.debug.gi_volume.relight is not None
      assert not gi_relight._host_skip_allowed(type("_FakeCuda", (), {"is_cuda": True})(), capturing=False)  # noqa: SLF001

      if not has_cuda:
        # Exercise the CUDA device-predicated path in Relight.step() on CPU-only runners.
        monkeypatch.setattr(gi_relight, "_host_skip_allowed", lambda _dev, *, capturing: False)

      def _forbid_host_copy(*_a: object, **_kw: object) -> object:
        raise AssertionError("Relight.step() must not perform synchronous host_copy D2H sync on CUDA")

      monkeypatch.setattr(gi_relight, "host_copy", _forbid_host_copy)
      # Steady-state and DR-changed frames must both perform 0 host_copy syncs in Relight.step().
      r.render()
      r.per_world["material.base_color"].assign(np.array([[[0.7, 0.7, 0.7, 1.0]], [[0.2, 0.2, 0.9, 1.0]]], np.float32))
      r.render()


def test_portal_mis_boundary_samples_have_no_firefly_spike() -> None:
  """Audit B P0-3: Boundary stratified samples (`u = 0.0, 1.0 - 1e-7, 1.0`) and oblique portal
  origins never drop the generating portal's PDF to 0 or cause >100x MIS weight spikes."""
  dev = wp.get_device("cpu")

  @wp.kernel
  def _eval_portal_mis(
    table: portals_lib.PortalTable,
    origins: wp.array1d[wp.vec3],
    uvs: wp.array1d[wp.vec2],
    out_hemi_w: wp.array1d[float],
    out_sph_w: wp.array1d[float],
    out_sa: wp.array1d[float],
  ):
    i = wp.tid()
    org = origins[i]
    uv = uvs[i]
    # u_pick = 0.05 < PORTAL_SAMPLE_PROB (0.25) -> selects portal 0.
    _dh, wh = portals_lib.sample_hemisphere_mis(table, org, wp.vec3(0.0, 0.0, 1.0), 0.05, uv[0], uv[1])
    _ds, ws = portals_lib.sample_sphere_mis(table, org, wp.vec3(0.0, 0.0, 1.0), 0.05, uv[0], uv[1])
    out_hemi_w[i] = wh
    out_sph_w[i] = ws
    out_sa[i] = portals_lib.portal_solid_angle(table.portals[0], org)

  # Small distant portal so solid angle `sa` is tiny (~0.004 sr): dropping `pdf_p` would spike ws
  # to 4/3 (~1.33) instead of the true ~0.0012 (a >1000x spike!).
  p = portals_lib.Portal()
  p.center = wp.vec3(0.3, -0.2, 5.0)
  p.axis_x = wp.vec3(1.0, 0.0, 0.0)
  p.axis_y = wp.vec3(0.0, 1.0, 0.0)
  p.normal = wp.vec3(0.0, 0.0, -1.0)
  p.half = wp.vec2(0.15, 0.15)
  table = portals_lib.PortalTable()
  table.portals = wp.array([p], dtype=portals_lib.Portal, device=dev)
  table.nportal = 1

  edge_vals = [0.0, 1.0e-7, 0.5, 1.0 - 1.0e-7, 1.0]
  orig_list = [[0.0, 0.0, 0.0], [3.5, -2.5, 4.8], [-4.0, 3.0, 4.95]]
  origins = []
  uvs = []
  for o in orig_list:
    for u1 in edge_vals:
      for u2 in edge_vals:
        origins.append(o)
        uvs.append([u1, u2])
  n = len(origins)
  out_h = wp.zeros(n, dtype=float, device=dev)
  out_s = wp.zeros(n, dtype=float, device=dev)
  out_sa = wp.zeros(n, dtype=float, device=dev)
  wp.launch(
    _eval_portal_mis,
    dim=n,
    inputs=[table, wp.array(origins, dtype=wp.vec3, device=dev), wp.array(uvs, dtype=wp.vec2, device=dev)],
    outputs=[out_h, out_s, out_sa],
    device=dev,
  )
  wh = out_h.numpy()
  ws = out_s.numpy()
  sa = out_sa.numpy()
  assert np.all(np.isfinite(wh)) and np.all(np.isfinite(ws))
  # Sphere branch: pdf_mix >= 0.25 / sa + 0.75 / (4*pi), so ws <= (1/(4*pi)) / (0.25/sa) = sa / pi!
  upper_s = sa / np.pi + 1e-6
  assert np.all(ws <= upper_s), f"Portal sphere MIS boundary spike: max(ws/upper)={float((ws / upper_s).max()):.2f}"
  # Hemisphere branch: pdf_cos <= 1/pi, pdf_mix >= 0.25 / sa, so wh <= (1/pi) / (0.25/sa) = 4*sa/pi!
  upper_h = 4.0 * sa / np.pi + 1e-6
  assert np.all(wh <= upper_h), f"Portal hemi MIS boundary spike: max(wh/upper)={float((wh / upper_h).max()):.2f}"


def test_blend_irradiance_firefly_clamp_preserves_furnace_and_suppresses_spike() -> None:
  """Audit B P1-6: `blend_irradiance` keeps uniform white furnace exact, scales linearly, and
  suppresses single-ray 1000x micro-emitter firefly spikes while preserving hue."""
  dev = wp.get_device("cpu")
  settings = rw.settings.GI(spacing=1.0, max_probes=1, rays=32, normal_bias=0.0)
  vol = gi_probes.Volume()
  pv = rw.core.shade.gi.ProbeVolume(np.zeros(3), np.ones(3), spacing=1.0, cell=0.25, settings=settings, scale=1.0, device=dev)
  pv.directions()
  ray_rad, ray_sky = pv.ray_buffers()
  ray_sky.fill_(0.0)

  # 1. White furnace: all rays = (1, 1, 1) -> exact (1, 1, 1).
  furnace = np.ones((1, 32, 4), np.float32)
  ray_rad.assign(furnace)
  pv._blend_chunk(0, 1, 0.0, gate=pv.always)
  irr_furnace = pv.struct.irradiance.numpy()[0, :, :3].astype(np.float32)
  np.testing.assert_allclose(irr_furnace, 1.0, rtol=2e-3)

  # 2. Single 1000x warm candle firefly ray among 0.5 rays -> strongly suppressed (< 2.5), warm hue.
  spike = np.full((1, 32, 4), 0.5, np.float32)
  spike[:, :, 3] = 1.0
  spike[0, 0, :3] = (1000.0, 500.0, 100.0)
  ray_rad.assign(spike)
  pv._blend_chunk(0, 1, 0.0, gate=pv.always)
  irr_spike = pv.struct.irradiance.numpy()[0, :, :3].astype(np.float32)
  assert float(irr_spike.max()) < 2.5, f"Firefly spike was not clamped: max={float(irr_spike.max())}"
  # Hue preserved: R > G > B where the candle contributed.
  bright_t = int(np.asarray(np.argmax(irr_spike[:, 0])).item())
  assert irr_spike[bright_t, 0] > irr_spike[bright_t, 1] > irr_spike[bright_t, 2]
  _ = vol


def test_directional_ao_uses_wall_clamped_lookup_point_with_ao_tex() -> None:
  """Audit B P1-7: `cube.directional_ao` clamps `q` via `lookup_point` when `has_ao_tex != 0`."""
  dev = wp.get_device("cpu")
  # 4x4x4 cube of 1 m cells starting at (0, 0, 0).
  ct = gi_cube.CubeTexture((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (4, 4, 4), gi_cube.FACES, dev)
  # Mark a wall on x=1->2 (+x face of cell (1, 1, 1) has bit 0 set in walls).
  walls_np = np.zeros((4, 4, 4, 4), dtype=np.uint8)
  walls_np[1, 1, 1, 0] = 0  # 0 wall distance along +x from cell (1, 1, 1) -> wall right at boundary
  walls_np[1, 1, 1, 3] = 255
  assert ct.walls is not None
  ct.walls.assign(walls_np)
  ct.set_walls()
  # AO volume: cell (1, 1, 1) is open (255), cell (2, 1, 1) behind wall is pitch-dark (0).
  ao_np = np.full((4, 4, 4, 6), 255, dtype=np.uint8)
  ao_np[:, :, 2:, :] = 0
  ct.ao.assign(ao_np)
  ct.set_ao()
  assert ct.struct.has_ao_tex == 1

  @wp.kernel
  def _eval_ao(
    ao_vol: wp.array4d[wp.uint8],
    cube: gi_cube.Cube,
    out_with_tex: wp.array1d[float],
    out_no_tex: wp.array1d[float],
  ):
    p = wp.vec3(1.4, 1.5, 1.5)
    outward = wp.vec3(1.0, 0.0, 0.0)
    d = wp.vec3(0.0, 0.0, 1.0)
    out_with_tex[0] = gi_cube.directional_ao(ao_vol, cube, p, d, outward)
    c2 = cube
    c2.has_ao_tex = 0
    out_no_tex[0] = gi_cube.directional_ao(ao_vol, c2, p, d, outward)

  out_tex = wp.zeros(1, dtype=float, device=dev)
  out_vol = wp.zeros(1, dtype=float, device=dev)
  wp.launch(_eval_ao, dim=1, inputs=[ct.ao, ct.struct], outputs=[out_tex, out_vol], device=dev)
  # Both paths use the exact same wall-clamped `lookup_point` coordinates.
  np.testing.assert_allclose(out_tex.numpy()[0], out_vol.numpy()[0], atol=0.05)


def test_cache_keys_usd_digest_gi_key_and_light_bvh_invalidation(tmp_path: Path) -> None:
  """Audit B P0-4, P1-2, P1-3: USD cache key embeds AST `converter_digest`, `gi_key` hashes
  portals/light-links/light-textures, and `LightBVH` rebuilds on in-place DR light updates."""
  from raywarp.core.pipeline import bake_keys
  from raywarp.formats.usd import api as usd_api
  from raywarp.formats.usd import version as usd_version

  # P0-4: USD cache key embeds converter_digest.
  digest = usd_version.converter_digest()
  assert len(digest) >= 16
  k = usd_api.cache_key(tmp_path / "dummy.usda")
  assert digest in k.code and f"converter-{usd_version.CONVERTER}" in k.code

  # P1-2: gi_key changes when portals, light_link_mask, or light_tex_id change.
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=1.0))
  b.add_instance("box", size=(2.0, 2.0, 0.05), material=mat)
  b.add_light(
    rw.Light(kind=rw.scene.LightKind.RECT, intensity=50.0, width=1.0, height=1.0, xform=np.c_[np.eye(3), [0.0, 0.0, 2.0]])
  )
  host = b.build()

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(host)
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("hdr"),
      performance=rw.settings.Performance(traversal="software"),
      gi=rw.settings.GI(enabled=True, spacing=1.0, max_probes=16, rays=16, bake_updates=1),
    )
    with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec()], resolution=(8, 8), settings=settings) as r:
      r.camera_pose.assign(np.array([[[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
      r.render()
      ctx = r.context()
      vol = r.debug.gi_volume
      assert vol is not None
      frame = r._frame()  # noqa: SLF001
      see = np.ones(gpu.ninstance, dtype=np.int32)
      hidden = np.zeros(gpu.ninstance, dtype=np.bool_)
      k_base = bake_keys.gi_key(ctx, frame, vol.groups, see_host=see, hidden=hidden)
      assert k_base is not None

      # Change portals -> gi_key must differ.
      import dataclasses

      p_one = portals_lib.HostPortals(
        center=np.array([[0.0, 1.0, 1.0]], np.float32),
        axis_x=np.array([[1.0, 0.0, 0.0]], np.float32),
        axis_y=np.array([[0.0, 0.0, 1.0]], np.float32),
        normal=np.array([[0.0, -1.0, 0.0]], np.float32),
        half=np.array([[0.5, 0.5]], np.float32),
      )
      ctx_p = dataclasses.replace(ctx, scene=dataclasses.replace(ctx.scene, portals=p_one))
      k_portal = bake_keys.gi_key(ctx_p, frame, vol.groups, see_host=see, hidden=hidden)
      assert k_portal is not None and k_portal.hexdigest() != k_base.hexdigest()

      # Change light_link_mask -> gi_key must differ.
      ctx_ll = dataclasses.replace(ctx, scene=dataclasses.replace(ctx.scene, light_link_mask=np.array([0x3], np.uint64)))
      k_ll = bake_keys.gi_key(ctx_ll, frame, vol.groups, see_host=see, hidden=hidden)
      assert k_ll is not None and k_ll.hexdigest() != k_base.hexdigest()

      # Change light_tex_id -> gi_key must differ.
      ctx_lt = dataclasses.replace(ctx, scene=dataclasses.replace(ctx.scene, light_tex_id=np.array([0], np.int32)))
      k_lt = bake_keys.gi_key(ctx_lt, frame, vol.groups, see_host=see, hidden=hidden)
      assert k_lt is not None and k_lt.hexdigest() != k_base.hexdigest()

  # P1-3: LightBVH invalidates on in-place per_world light updates with light_bvh=True.
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(host)
    settings_bvh = rw.RenderSettings(
      outputs=rw.Outputs.of("hdr"),
      performance=rw.settings.Performance(traversal="software"),
      gi=rw.settings.GI(enabled=False),
      lighting=rw.settings.Lights(light_bvh=True),
    )
    per_world = rw.PerWorld(light=["pos"])
    with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec()], resolution=(8, 8), settings=settings_bvh, per_world=per_world) as r:
      r.camera_pose.assign(np.array([[[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
      r.per_world["light.pos"].assign(np.array([[[0.0, 0.0, 2.0]]], np.float32))
      r.render()
      bvh1 = r._baked.light_bvh  # noqa: SLF001
      assert bvh1 is not None
      aabb1 = np.asarray(record_field(bvh1.nodes.numpy(), "bounds_min")[0], dtype=np.float32).copy()
      # In-place DR update of light position -> LightBVH refits on GPU in-place with updated bounds.
      r.per_world["light.pos"].assign(np.array([[[10.0, 0.0, 2.0]]], np.float32))
      r.render()
      bvh2 = r._baked.light_bvh  # noqa: SLF001
      assert bvh2 is bvh1
      aabb2 = np.asarray(record_field(bvh2.nodes.numpy(), "bounds_min")[0], dtype=np.float32)
      assert aabb2[0] > aabb1[0] + 5.0


def test_usd_preview_semi_opaque_plastic_and_binary_fence_mask(tmp_path: Path) -> None:
  """Audit B P1-5 + Visual P0-6: `opacity = 0.85` smooth dielectric uses proportional thin-walled
  transmission (not solid 100% glass), and a binary wire-fence opacity texture without
  `opacityThreshold` imports as `AlphaMode.MASK` while a smooth gradient stays `AlphaMode.BLEND`."""
  pytest.importorskip("pxr")
  from pxr import Sdf, Usd, UsdGeom, UsdShade

  import raywarp.formats.usd

  # Create a binary chain-link fence PNG (0 and 255 with tiny edge) and a smooth gradient PNG.
  fence = np.zeros((64, 64, 4), dtype=np.uint8)
  fence[:, :, :3] = 180
  fence[::8, :, 3] = 255
  fence[:, ::8, 3] = 255
  fence_path = tmp_path / "fence.png"
  Image.fromarray(fence, "RGBA").save(fence_path)

  grad = np.zeros((64, 64, 4), dtype=np.uint8)
  grad[:, :, :3] = 200
  grad[:, :, 3] = np.linspace(0, 255, 64, dtype=np.uint8)[None, :]
  grad_path = tmp_path / "grad.png"
  Image.fromarray(grad, "RGBA").save(grad_path)

  stage = Usd.Stage.CreateNew(str(tmp_path / "preview_ops.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

  def _make_mat(name: str, tex_path: Path | None = None, **vals: float | tuple[float, float, float]) -> object:
    mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    s = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/S")
    s.CreateIdAttr("UsdPreviewSurface")
    for k, v in vals.items():
      if isinstance(v, tuple):
        s.CreateInput(k, Sdf.ValueTypeNames.Color3f).Set(v)
      else:
        s.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(v))
    if tex_path is not None:
      t = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Tex")
      t.CreateIdAttr("UsdUVTexture")
      t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(tex_path))
      t.CreateOutput("a", Sdf.ValueTypeNames.Float)
      s.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(t.ConnectableAPI(), "a")
    mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return mat

  plastic = _make_mat("SemiOpaquePlastic", diffuseColor=(0.2, 0.4, 0.8), opacity=0.85, ior=1.5, roughness=0.1, metallic=0.0)
  clear_glass = _make_mat("ClearGlass", diffuseColor=(0.95, 0.98, 1.0), opacity=0.15, ior=1.5, roughness=0.05, metallic=0.0)
  fence_mat = _make_mat("WireFence", tex_path=fence_path, diffuseColor=(0.3, 0.3, 0.3), roughness=0.4)
  grad_mat = _make_mat("SoftGrad", tex_path=grad_path, diffuseColor=(0.8, 0.8, 0.8), roughness=0.4)

  for i, m in enumerate((plastic, clear_glass, fence_mat, grad_mat)):
    q = UsdGeom.Mesh.Define(stage, f"/World/Q{i}")
    q.CreatePointsAttr([(0, 0, i), (1, 0, i), (1, 1, i), (0, 1, i)])
    q.CreateFaceVertexCountsAttr([4])
    q.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(q.GetPrim()).Bind(m)

  builder = raywarp.formats.usd.read(stage)
  mats = {m.name: m for m in builder.materials}

  pm = mats["/World/Looks/SemiOpaquePlastic"]
  assert pm.transmission_weight == pytest.approx(0.15, abs=1e-5)
  assert pm.geometry_thin_walled is True
  assert pm.ext.alpha_mode == AlphaMode.OPAQUE

  gm = mats["/World/Looks/ClearGlass"]
  assert gm.transmission_weight == pytest.approx(1.0)
  assert gm.geometry_thin_walled is False
  assert gm.ext.alpha_mode == AlphaMode.OPAQUE

  fm = mats["/World/Looks/WireFence"]
  assert fm.ext.alpha_mode == AlphaMode.MASK
  assert fm.ext.alpha_cutoff == pytest.approx(0.5)

  sm = mats["/World/Looks/SoftGrad"]
  assert sm.ext.alpha_mode == AlphaMode.BLEND


def test_partial_metal_preserves_f82_edge_tint_dip_in_ibl() -> None:
  """Audit B P1-8: `_metal_mix` preserves the OpenPBR F82 edge-tint grazing dip for partial metals
  (`0 < metallic < 1`) instead of canceling it via `target / lobes.spec_albedo`."""
  from raywarp.core.shade.environment import ibl as ibl_lib

  dev = wp.get_device("cpu")
  dfg_lut = ibl_lib.dfg_texture(dev)
  shading_lobes = mat_lib.make_shading_lobes(clearcoat=False, specular_layers=False)

  @wp.kernel
  def _eval_partial_metal_ibl(
    lut: wp.Texture2D,
    tint: wp.vec3,
    out_ibl: wp.array1d[wp.vec3],
  ):
    surf = mat_lib.Surface()
    surf.base_color = wp.vec3(0.9, 0.7, 0.3)
    surf.metallic = 0.5
    surf.perceptual_roughness = 0.2
    surf.reflectance = 0.5
    surf.specular_weight = 1.0
    surf.specular_color = tint
    surf.has_specular_color = True
    # Evaluate near grazing F82 peak (~cos(82 deg) = 0.14).
    lobes = shading_lobes(lut, surf, 0.14)
    out_ibl[0] = wp.cw_mul(lobes.spec_albedo, lobes.energy_comp)

  out_neutral = wp.zeros(1, dtype=wp.vec3, device=dev)
  out_dipped = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_eval_partial_metal_ibl, dim=1, inputs=[dfg_lut, wp.vec3(1.0, 1.0, 1.0)], outputs=[out_neutral], device=dev)
  wp.launch(_eval_partial_metal_ibl, dim=1, inputs=[dfg_lut, wp.vec3(0.2, 0.1, 0.05)], outputs=[out_dipped], device=dev)
  neutral = out_neutral.numpy()[0]
  dipped = out_dipped.numpy()[0]
  # Grazing F82 dip must visibly reduce the IBL specular response (previously canceled completely!).
  assert np.all(dipped < neutral - 0.05), f"Partial-metal F82 dip canceled: neutral={neutral}, dipped={dipped}"
  _ = brdf_lib


def test_openpbr_coverage_warmup_aov_and_sky_dead_code_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
  """Audit B P1-9, P1-10, P2-1: `openpbr.COVERAGE` updated, `cli/warmup --rich` warms
  `sw_fast_pbr_aov`, and dead `_sky`/`_disc_coverage` removed from `scene/lighting/sky.py`."""
  from raywarp.cli import warmup
  from raywarp.scene.lighting import sky

  assert openpbr.COVERAGE["specular_color"].status is openpbr.Status.SUPPORTED
  assert openpbr.COVERAGE["subsurface_radius"].status is openpbr.Status.APPROXIMATED
  assert openpbr.COVERAGE["subsurface_radius_scale"].status is openpbr.Status.APPROXIMATED

  assert not hasattr(sky, "_sky")
  assert not hasattr(sky, "_disc_coverage")
  assert not hasattr(sky, "texel_solid_angles")

  loaded: list[str] = []

  class _FakeMod:
    def load(self, _dev: object, **_kw: object) -> None:
      pass

  class _FakeKernel:
    def __init__(self, name: str) -> None:
      self.name = name
      self.module = _FakeMod()

  from raywarp.core.trace.optix import thin_fast_software as tfs
  from raywarp.core.trace.optix import thin_fast_software_rich as tfs_rich

  monkeypatch.setattr(tfs, "make_sw_fast_pbr", lambda **_kw: _FakeKernel("pbr"))
  monkeypatch.setattr(tfs_rich, "make_sw_fast_pbr_refl", lambda: _FakeKernel("refl"))
  monkeypatch.setattr(tfs_rich, "make_sw_fast_pbr_glass", lambda: _FakeKernel("glass"))
  monkeypatch.setattr(tfs_rich, "make_sw_fast_pbr_aov", lambda: _FakeKernel("aov"))
  monkeypatch.setattr(wp, "force_load", lambda **_kw: None)

  timings = warmup._warm_software(wp.get_device("cpu"), rich=True)  # noqa: SLF001
  loaded = [label for label, _ in timings]
  assert "sw_fast_pbr_aov" in loaded
  assert "sw_fast_pbr_refl" in loaded
  assert "sw_fast_pbr_glass" in loaded


def test_cached_gi_with_update_every_prepares_probe_geometry_frame1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Subagent 2 fix #3: Cache-restored GI with `gi.update_every > 0` eagerly prepares
  `_probe_geometry` on frame 1 so frame 2 never hits `host_copy` inside graph capture."""
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path))
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=1.0))
  b.add_instance("box", size=(2.0, 2.0, 0.05), material=mat)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=50.0, radius=0.05, xform=np.c_[np.eye(3), [0.0, 0.0, 2.0]]))
  host = b.build()

  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    gi=rw.settings.GI(enabled=True, spacing=1.0, max_probes=16, rays=16, bake_updates=1, update_every=2),
  )
  # First renderer populates the disk bake cache.
  with wp.ScopedDevice("cpu"), rw.Renderer(rw.upload(host), nworld=1, cameras=[rw.CameraSpec()], resolution=(8, 8), settings=settings) as r1:
    r1.camera_pose.assign(np.array([[[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    r1.render()

  # Second renderer restores GI from cache: frame 1 must still prepare software BVH & static mask!
  with wp.ScopedDevice("cpu"), rw.Renderer(rw.upload(host), nworld=1, cameras=[rw.CameraSpec()], resolution=(8, 8), settings=settings) as r2:
    r2.camera_pose.assign(np.array([[[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    r2.render()
    assert r2._baked._static_mask is not None  # noqa: SLF001
    assert r2.context().software.bvh is not None
    # Frame 2 (periodic GI update) runs cleanly without needing a late BVH build.
    r2.render()

