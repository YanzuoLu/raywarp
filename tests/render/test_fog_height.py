"""Exponential height fog, fog auto-exposure tracking, and fog on reflection hits
(`core/shade/environment/fog.py`, `settings.Atmosphere`, `kernels/reflections.py`)."""

from __future__ import annotations

import math

import numpy as np
import warp as wp
from conftest import NO_GI, required

import raywarp as rw
from raywarp._base.types import MAXVAL as MJ_MAXVAL
from raywarp.core.shade.environment.fog import fog_amount, height_fog_amount, height_fog_optical_depth


def test_height_fog_zero_falloff_is_bit_identical_to_uniform_fog() -> None:
  """With `height_falloff == 0.0`, `height_fog_amount` matches `fog_amount` bit-for-bit."""

  @wp.kernel
  def compare(
    dists: wp.array1d[float],
    origins: wp.array1d[wp.vec3],
    dirs: wp.array1d[wp.vec3],
    uniform_out: wp.array1d[float],
    height_out: wp.array1d[float],
  ) -> None:
    i = wp.tid()
    r = wp.vec3(2.0, 10.0, 0.25)
    uniform_out[i] = fog_amount(r, dists[i])
    height_out[i] = height_fog_amount(r, 0.0, 1.5, origins[i], dirs[i], dists[i])

  dists = wp.array([0.0, 1.0, 5.0, 12.0, float(MJ_MAXVAL)], dtype=float, device="cpu")
  origins = wp.array([(0, 0, -2), (0, 0, 0), (0, 0, 3), (0, 0, 10), (0, 0, 1)], dtype=wp.vec3, device="cpu")
  dirs = wp.array([(1, 0, 0), (0, 0, 1), (0, 0, -1), (0.6, 0, 0.8), (0.8, 0, -0.6)], dtype=wp.vec3, device="cpu")
  u = wp.zeros(5, dtype=float, device="cpu")
  h = wp.zeros(5, dtype=float, device="cpu")
  wp.launch(compare, dim=5, inputs=[dists, origins, dirs], outputs=[u, h], device="cpu")
  np.testing.assert_array_equal(h.numpy(), u.numpy())


def test_height_fog_analytic_integral_properties() -> None:
  """Analytic height-fog integral: horizontal exactness, finite upward sky integral, segment
  symmetry and additivity, and finite non-NaN saturation for downward misses."""

  @wp.kernel
  def eval_tau(
    haze: float,
    falloff: float,
    base_z: float,
    oz: wp.array1d[float],
    dz: wp.array1d[float],
    dist: wp.array1d[float],
    out: wp.array1d[float],
  ) -> None:
    i = wp.tid()
    out[i] = height_fog_optical_depth(haze, falloff, base_z, oz[i], dz[i], dist[i])

  haze, k, z0 = 0.4, 0.5, 1.0
  # 0: horizontal at z0, d=5 -> haze * 5 = 2.0
  # 1: horizontal at z0 + 2, d=5 -> haze * exp(-1) * 5
  # 2: upward sky ray from z0 (dz=1, MAXVAL) -> haze / k = 0.8 (finite!)
  # 3: nearly horizontal (u = 1e-6) -> Taylor branch matches analytic
  # 4: downward miss (dz=-1, MAXVAL) -> saturates cleanly, finite
  # 5 & 6: forward (z=0 -> z=4, dz=0.8, d=5) vs reverse (z=4 -> z=0, dz=-0.8, d=5)
  # 7 & 8: split segment (z=0->2 + z=2->4)
  oz = wp.array([1.0, 3.0, 1.0, 1.0, 1.0, 0.0, 4.0, 0.0, 2.0], dtype=float, device="cpu")
  dz = wp.array([0.0, 0.0, 1.0, 1.0e-6, -1.0, 0.8, -0.8, 0.8, 0.8], dtype=float, device="cpu")
  dist = wp.array([5.0, 5.0, float(MJ_MAXVAL), 2.0, float(MJ_MAXVAL), 5.0, 5.0, 2.5, 2.5], dtype=float, device="cpu")
  out = wp.zeros(9, dtype=float, device="cpu")
  wp.launch(eval_tau, dim=9, inputs=[haze, k, z0, oz, dz, dist], outputs=[out], device="cpu")
  tau = out.numpy()
  assert np.isfinite(tau).all()
  np.testing.assert_allclose(tau[0], haze * 5.0, rtol=1e-5)
  np.testing.assert_allclose(tau[1], haze * math.exp(-k * 2.0) * 5.0, rtol=1e-5)
  np.testing.assert_allclose(tau[2], haze / k, rtol=1e-5)
  np.testing.assert_allclose(tau[3], haze * 2.0, rtol=1e-4)
  assert tau[4] >= 80.0 and math.exp(-float(tau[4])) < 1e-30
  np.testing.assert_allclose(tau[5], tau[6], rtol=1e-5)  # symmetry
  np.testing.assert_allclose(tau[7] + tau[8], tau[5], rtol=1e-5)  # additivity

  # Atmosphere settings defaults and validation.
  a = rw.settings.Atmosphere()
  assert a.height_falloff == 0.0 and a.base_height == 0.0
  a2 = rw.settings.Atmosphere(haze=0.2, height_falloff=0.3, base_height=-1.0)
  assert a2.fog and a2.height_falloff == 0.3 and a2.base_height == -1.0


def test_fog_tracks_auto_exposure() -> None:
  """Under automatic exposure with a dim physical light (metered EV far from reference EV100),
  the fogged sky tracks the metered exposure cleanly instead of blowing out to white."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.9))
  b.add_instance("plane", size=(10, 10, 0), material=grey)
  # Dim indoor-level light: physical radiance ~ 10x dimmer than daylight EV100=15.
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=50.0, color=(1.0, 1.0, 1.0)))
  host = b.build()
  fog_srgb = (0.4, 0.5, 0.6)
  with wp.ScopedDevice("cpu"):
    scene = rw.upload(host)
    settings = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("rgb", "depth"),
      atmosphere=rw.settings.Atmosphere(color=fog_srgb, haze=0.3),
      exposure=rw.settings.Exposure(mode="auto", adaptation="per_frame"),
      environment=rw.settings.Environment(enabled=False),
      performance=rw.settings.Performance(traversal="software"),
    )
    r = rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(24, 16), settings=settings)
    # Tilted slightly upward so top rows see the fogged sky and bottom rows see the lit floor.
    eye, target = np.array([0.0, -2.0, 1.0]), np.array([0.0, 1.0, 0.8])
    front = (target - eye) / np.linalg.norm(target - eye, keepdims=True)
    right = np.cross(front, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right, keepdims=True)
    up = np.cross(right, front)
    q = wp.quat_from_matrix(wp.mat33(*np.stack([right, up, -front], axis=1).ravel().tolist()))
    r.camera_pose.assign(np.array([[[*eye, *q]]], np.float32))
    # Frame 0 meters the scene; frame 1 renders with `view_exposure` populated.
    r.render()
    r.render()
    rgb = required(r.outputs.rgb).numpy()[0, 0, :, :, :3].astype(np.float32) / 255.0
    depth = required(r.outputs.depth).numpy()[0, 0]
  sky = depth == 0.0
  assert sky.any()
  # Fogged sky stays near the requested fog_srgb rather than clipping to white (1, 1, 1).
  sky_mean = rgb[sky].mean(axis=0)
  np.testing.assert_allclose(sky_mean, fog_srgb, atol=0.06)


def test_fog_applies_to_reflection_hits() -> None:
  """A mirror floor reflecting a distant bright red wall fades toward the fog color under haze."""
  b = rw.SceneBuilder()
  mirror = b.add_material(rw.Material(base_color=(1.0, 1.0, 1.0), base_metalness=1.0, specular_roughness=0.02))
  red_glow = b.add_material(
    rw.Material(base_color=(1.0, 0.0, 0.0), specular_roughness=1.0, emission_luminance=20000.0, emission_color=(1, 0, 0))
  )
  b.add_instance("plane", size=(50, 50, 0), material=mirror)
  # Bright red wall 6 m overhead/behind so reflection ray travels ~12 m.
  b.add_instance("box", size=(10.0, 10.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 8.0]], material=red_glow)
  host = b.build()

  def render_center(haze: float) -> np.ndarray:
    with wp.ScopedDevice("cpu"):
      scene = rw.upload(host)
      settings = rw.RenderSettings(
        gi=NO_GI,
        outputs=rw.Outputs.of("rgb"),
        post=rw.settings.Post(tone_mapper="clamp"),
        exposure=rw.settings.Exposure(mode="manual"),
        reflections=rw.settings.Reflections(enabled=True),
        atmosphere=rw.settings.Atmosphere(color=(0.0, 0.0, 0.8), haze=haze),
        environment=rw.settings.Environment(enabled=False),
        lighting=rw.settings.Lights(emissive_lights=False),
        performance=rw.settings.Performance(traversal="software"),
      )
      r = rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=20.0)], resolution=(8, 8), settings=settings)
      # Camera at z=1 looking down at mirror z=0 -> reflects straight up to z=8 (dist=8 m).
      r.camera_pose.assign(np.array([[[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
      r.render()
      return required(r.outputs.rgb).numpy()[0, 0, 4, 4, :3].astype(np.float32) / 255.0

  clear = render_center(0.0)
  fogged = render_center(0.5)
  # Clear reflection is red; fogged reflection blends in blue fog over the 8 m reflection ray.
  assert clear[0] > 0.5 and clear[2] < 0.05
  assert fogged[2] > clear[2] + 0.35
  assert fogged[0] < clear[0] - 0.1


def test_height_fog_renders_end_to_end() -> None:
  """`atmosphere.height_falloff > 0` attenuates fog density with altitude in rendered pixels:
  a low target at `base_height` is strongly fogged while an identical target at higher Z at the
  same distance is much clearer, and upward sky stays mostly clear instead of solid fog."""
  b = rw.SceneBuilder()
  red = b.add_material(
    rw.Material(base_color=(1.0, 0.0, 0.0), specular_roughness=1.0, emission_luminance=20000.0, emission_color=(1, 0, 0))
  )
  # Two identical red walls at distance 6 m along +y: one at z=0 (low), one at z=6 (high).
  b.add_instance("box", size=(4.0, 0.1, 1.5), xform=np.c_[np.eye(3), [0.0, 6.0, 0.0]], material=red)
  b.add_instance("box", size=(4.0, 0.1, 1.5), xform=np.c_[np.eye(3), [0.0, 6.0, 6.0]], material=red)
  host = b.build()

  def render_at(z: float, falloff: float) -> np.ndarray:
    with wp.ScopedDevice("cpu"):
      scene = rw.upload(host)
      settings = rw.RenderSettings(
        gi=NO_GI,
        outputs=rw.Outputs.of("rgb"),
        post=rw.settings.Post(tone_mapper="clamp"),
        exposure=rw.settings.Exposure(mode="manual"),
        atmosphere=rw.settings.Atmosphere(color=(0.0, 0.0, 1.0), haze=0.5, height_falloff=falloff, base_height=0.0),
        environment=rw.settings.Environment(enabled=False),
        lighting=rw.settings.Lights(emissive_lights=False),
        performance=rw.settings.Performance(traversal="software"),
      )
      r = rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=20.0)], resolution=(8, 8), settings=settings)
      # Look horizontally along +y at altitude z.
      eye, target = np.array([0.0, 0.0, z]), np.array([0.0, 6.0, z])
      front = (target - eye) / np.linalg.norm(target - eye, keepdims=True)
      right = np.cross(front, [0.0, 0.0, 1.0])
      right /= np.linalg.norm(right, keepdims=True)
      up = np.cross(right, front)
      q = wp.quat_from_matrix(wp.mat33(*np.stack([right, up, -front], axis=1).ravel().tolist()))
      r.camera_pose.assign(np.array([[[*eye, *q]]], np.float32))
      r.render()
      return required(r.outputs.rgb).numpy()[0, 0, 4, 4, :3].astype(np.float32) / 255.0

  low = render_at(0.0, falloff=0.6)
  high = render_at(6.0, falloff=0.6)
  high_uniform = render_at(6.0, falloff=0.0)
  # Low wall at base_height is heavily blue-fogged (linear ~0.95 -> sRGB ~0.98);
  # high wall at z=6 m has tau ~ 0.082 -> blue linear ~0.079 -> sRGB ~0.31, staying mostly red!
  assert low[2] > 0.9 and high[2] < 0.35
  assert high[0] > 0.7 and low[0] < 0.35 and high_uniform[2] > 0.9


def test_visible_area_light_fogged_at_light_distance() -> None:
  """A visible area light close to the camera (1 m) against empty sky is fogged at 1 m, NOT at
  sky infinity."""
  b = rw.SceneBuilder()
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.RECT,
      width=2.0,
      height=2.0,
      intensity=50000.0,
      color=(1.0, 0.0, 0.0),
      visible_in_primary_ray=True,
      # Light at z=0 facing +z toward camera at z=1 looking down (-z).
      xform=np.c_[np.diag(np.array([1.0, -1.0, -1.0])), [0.0, 0.0, 0.0]],
    )
  )
  host = b.build()
  with wp.ScopedDevice("cpu"):
    scene = rw.upload(host)
    settings = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("rgb"),
      post=rw.settings.Post(tone_mapper="clamp"),
      exposure=rw.settings.Exposure(mode="manual"),
      atmosphere=rw.settings.Atmosphere(color=(0.0, 0.0, 1.0), start=5.0, end=10.0),
      environment=rw.settings.Environment(enabled=False),
      lighting=rw.settings.Lights(visible_lights=True),
      performance=rw.settings.Performance(traversal="software"),
    )
    r = rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=40.0)], resolution=(8, 8), settings=settings)
    # Camera at z=1 looking straight down (-z) at the rect light 1 m away (before fog start=5 m).
    r.camera_pose.assign(np.array([[[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    r.render()
    center = required(r.outputs.rgb).numpy()[0, 0, 4, 4, :3].astype(np.float32) / 255.0
  # At 1 m (< fog start 5 m), the visible red light must remain red with zero blue fog!
  assert center[0] > 0.8 and center[2] < 0.05, f"visible light was fogged at infinity: {center}"
