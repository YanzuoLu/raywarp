"""Clearcoat RT reflections, indoor reflection-on-glass skybox fix, and anisotropy `bent_normal`
gate (`core/kernels/ambient.py`, `core/kernels/reflections.py`, `core/kernels/surface.py`)."""

from __future__ import annotations

import numpy as np
import warp as wp
from conftest import NO_GI, required

import raywarp as rw


def _coat_floor_scene(*, coat_weight: float, coat_roughness: float) -> rw.Scene:
  """Diffuse dark-red floor with an optional clearcoat under a bright green overhead panel."""
  b = rw.SceneBuilder()
  floor = b.add_material(
    rw.Material(
      base_color=(0.4, 0.05, 0.05),
      base_metalness=0.0,
      specular_roughness=0.95,
      coat_weight=coat_weight,
      coat_roughness=coat_roughness,
    )
  )
  glow = b.add_material(
    rw.Material(base_color=(0.0, 1.0, 0.0), specular_roughness=1.0, emission_luminance=100.0, emission_color=(0, 1, 0))
  )
  b.add_instance("plane", size=(10, 10, 0), material=floor)
  b.add_instance("box", size=(2.0, 2.0, 0.02), xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]], material=glow)
  return b.build()


def _render_center_hdr(host: rw.Scene, *, reflections: bool, gi: rw.settings.GI = NO_GI) -> np.ndarray:
  with wp.ScopedDevice("cpu"):
    scene = rw.upload(host)
    settings = rw.RenderSettings(
      gi=gi,
      outputs=rw.Outputs.of("hdr"),
      reflections=rw.settings.Reflections(enabled=reflections),
      lighting=rw.settings.Lights(emissive_lights=False),
      environment=rw.settings.Environment(enabled=False),
      performance=rw.settings.Performance(traversal="software"),
    )
    r = rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=20.0)], resolution=(8, 8), settings=settings)
    r.camera_pose.assign(np.array([[[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    r.render()
    return required(r.outputs.hdr).numpy()[0, 0, 4, 4]


def test_clearcoat_traces_reflection_rays_when_smooth() -> None:
  """A diffuse floor with a glossy clearcoat (`coat_weight=1, coat_roughness=0.05`) reflects the
  overhead green panel via traced reflection rays; with `coat_weight=0` reflections add zero."""
  coated = _coat_floor_scene(coat_weight=1.0, coat_roughness=0.05)
  off = _render_center_hdr(coated, reflections=False)
  on = _render_center_hdr(coated, reflections=True)
  # Base is very rough (0.95 > max_roughness 0.5), so ONLY the clearcoat lobe traces a reflection.
  assert off[1] < 0.05
  assert on[1] > 1.0, f"expected traced clearcoat reflection of green panel, got {on}"

  # Zero cost / bit-identical when clearcoat == 0 on a rough diffuse floor.
  plain = _coat_floor_scene(coat_weight=0.0, coat_roughness=0.05)
  np.testing.assert_array_equal(_render_center_hdr(plain, reflections=True), _render_center_hdr(plain, reflections=False))


def test_reflection_on_indoor_glass_does_not_leak_outdoor_skybox() -> None:
  """Inside a sealed dark room with a bright blue outdoor HDR skybox, a mirror floor reflecting
  an indoor clear glass pane must not leak the outdoor skybox through the glass."""
  b = rw.SceneBuilder()
  mirror = b.add_material(rw.Material(base_color=(1.0, 1.0, 1.0), base_metalness=1.0, specular_roughness=0.02))
  wall = b.add_material(rw.Material(base_color=(0.3, 0.3, 0.3), specular_roughness=0.9))
  glass = b.add_material(
    rw.Material(
      base_color=(1.0, 1.0, 1.0),
      specular_roughness=0.02,
      transmission_weight=1.0,
    )
  )
  # Sealed 4x4x3 m dark room: floor is mirror, ceiling & walls are opaque dark grey.
  b.add_instance("plane", size=(10, 10, 0), material=mirror)
  b.add_instance("box", size=(2.2, 2.2, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]], material=wall)
  b.add_instance("box", size=(2.2, 0.1, 1.6), xform=np.c_[np.eye(3), [0.0, 2.1, 1.5]], material=wall)
  b.add_instance("box", size=(2.2, 0.1, 1.6), xform=np.c_[np.eye(3), [0.0, -2.1, 1.5]], material=wall)
  b.add_instance("box", size=(0.1, 2.2, 1.6), xform=np.c_[np.eye(3), [2.1, 0.0, 1.5]], material=wall)
  b.add_instance("box", size=(0.1, 2.2, 1.6), xform=np.c_[np.eye(3), [-2.1, 0.0, 1.5]], material=wall)
  # Clear glass pane hovering at z=2.0 inside the sealed room (reflection ray hits it).
  b.add_instance("box", size=(1.5, 1.5, 0.02), xform=np.c_[np.eye(3), [0.0, 0.0, 2.0]], material=glass)
  host = b.build()

  # Bright blue outdoor skybox (100 nits) outside the sealed room.
  sky = np.zeros((16, 32, 3), dtype=np.float32)
  sky[..., 2] = 100.0
  with wp.ScopedDevice("cpu"):
    scene = rw.upload(host.with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0)))
    gi_cfg = rw.settings.GI(enabled=True, spacing=1.0, max_probes=64, rays=64, bake_updates=2)
    settings = rw.RenderSettings(
      gi=gi_cfg,
      outputs=rw.Outputs.of("hdr"),
      reflections=rw.settings.Reflections(enabled=True),
      transparency=rw.settings.Transparency(enabled=True),
      environment=rw.settings.Environment(enabled=True),
      performance=rw.settings.Performance(traversal="software"),
    )
    r = rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=20.0)], resolution=(8, 8), settings=settings)
    r.camera_pose.assign(np.array([[[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    r.render()
    center = required(r.outputs.hdr).numpy()[0, 0, 4, 4]
  assert np.isfinite(center).all()
  # Previously glass blended `unoccluded` (100 nits blue skybox!) indoors -> ~95 blue.
  # With the fix, indoor sky visibility is ~0 so blue stays near 0 (< 5% of outdoor skybox).
  assert float(center[2]) < 5.0, f"outdoor skybox leaked into indoor reflection on glass: {center}"
