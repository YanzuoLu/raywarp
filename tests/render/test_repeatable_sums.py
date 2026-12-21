"""The same input renders bit for bit the same image, whatever the order in which the GPU runs the
threads that add to one pixel: the reflections of stacked transparent layers, the shadow rays of
several lights, the shadow budget's blends and the linked shadows, on the inline glass pass and
on the wavefront stages. Each case renders its scene several times in one Renderer and once in
each of two new Renderers, and compares every output bit for bit; one-layer and single-light
cases keep one writer per pixel and source."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.trace.optix.dispatch import explain_dispatch
from raywarp.core.trace.optix.thin_fast_software import sw_fast_mode

RES = (96, 72)
REPEATS = 4
# Above the panes, looking straight down (-Z).
POSE = np.array([[[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], np.float32)
_DEVICES = [
  pytest.param("cpu", marks=pytest.mark.slow),  # compiles the glass and wavefront kernels on the CPU
  *([pytest.param("cuda:0")] if wp.is_cuda_available() else []),
]


def _rotation(x_deg: float, y_deg: float) -> np.ndarray:
  ax, ay = np.radians(x_deg), np.radians(y_deg)
  rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(ax), -np.sin(ax)], [0.0, np.sin(ax), np.cos(ax)]])
  ry = np.array([[np.cos(ay), 0.0, np.sin(ay)], [0.0, 1.0, 0.0], [-np.sin(ay), 0.0, np.cos(ay)]])
  return ry @ rx


def _scene(*, panes: int, lights: int, linked: bool = False) -> rw.Scene:
  """A glossy floor and a glossy box above it (some reflections hit it), `panes` tilted tinted
  thin panes between them and the camera (partial coverage, thin transmission and a clear coat by
  turns), `lights` lights of very different strength (a bright and a dim sphere, a sun), and a
  sky of varying color seen through the panes. `linked`: the dim light reaches the floor only
  and the box casts no shadow of the bright one."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.6, 0.55, 0.5), specular_roughness=0.08))
  b.add_instance("box", size=(3.0, 3.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=floor)
  shiny = b.add_material(rw.Material(base_color=(0.2, 0.3, 0.8), base_metalness=1.0, specular_roughness=0.05))
  b.add_instance("box", size=(0.25, 0.25, 0.05), xform=np.c_[_rotation(30.0, 10.0), [0.3, -0.2, 1.4]], material=shiny)
  for k in range(panes):
    color = tuple(float(c) for c in np.eye(3)[k % 3] * 0.7 + 0.25)
    blend = rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND)
    if k % 3 == 0:  # partial coverage
      material = rw.Material(base_color=color, specular_roughness=0.03, geometry_opacity=0.6, ext=blend)
    elif k % 3 == 1:  # a tinted thin transmissive wall
      material = rw.Material(
        base_color=color,
        specular_roughness=0.05,
        transmission_weight=0.85,
        transmission_color=color,
        geometry_thin_walled=True,
      )
    else:  # partial coverage under a clear coat
      material = rw.Material(
        base_color=color, specular_roughness=0.04, geometry_opacity=0.5, coat_weight=1.0, coat_roughness=0.02, ext=blend
      )
    xform = np.c_[_rotation(12.0 * (k + 1) - 20.0, 7.0 * k - 9.0), [0.05 * k, -0.04 * k, 0.25 + 0.18 * k]]
    b.add_instance(
      "box",
      size=(0.9, 0.9, 0.004),
      xform=xform,
      material=b.add_material(material),
      flags=rw.scene.InstanceFlags.DEFAULT | rw.scene.InstanceFlags.DOUBLE_SIDED,
    )
  rig = [
    rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=4000.0, radius=0.04, xform=np.c_[np.eye(3), [0.6, 0.5, 2.5]]),
    rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=0.02, radius=0.02, xform=np.c_[np.eye(3), [-0.7, -0.4, 2.2]]),
    rw.Light.sun((0.3, -0.2, -1.0), illuminance=3.0, angle=1.0),
    *(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=30.0 * 0.2**k,
        radius=0.03,
        xform=np.c_[np.eye(3), [0.8 * np.cos(2.0 * k), 0.8 * np.sin(2.0 * k), 1.8]],
      )
      for k in range(3)
    ),
  ]
  for light in rig[:lights]:
    b.add_light(light)
  if linked:
    # Light 1 lights the floor (instance 0) only; the box (instance 1) casts no shadow of light 0.
    b.set_light_linking(
      light_link=[~0, 1, *([~0] * (lights - 2))],
      shadow_link=[~2, *([~0] * (lights - 1))],
      inst_light_link=[~0, *([~1] * (1 + panes))],
      inst_shadow_link=[~0, 2, *([~0] * panes)],
    )
  sky = np.linspace(0.2, 1.4, 8 * 16 * 3, dtype=np.float32).reshape(8, 16, 3)[:, :, ::-1].copy()
  return b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0))


def _settings(**changes: object) -> rw.RenderSettings:
  """Balanced, without the history and GI that make a frame depend on the frames before it."""
  base = {
    "performance.traversal": "software",
    "aa.mode": "none",
    "gi.enabled": False,
    "gi.update_every": 0,
    "exposure.mode": "manual",
    "lighting.visible_lights": False,
    "shadows.translucent": "transmittance",
    "outputs": rw.Outputs.of("hdr"),
  }
  return rw.RenderSettings.balanced(**{**base, **changes})


_AOVS = rw.Outputs.of("hdr", "direct", "indirect", "shadow", "depth", "seg")

# id: (scene, settings, the tier the frame runs on: "glass" and "refl" for the inline passes)
CASES = {
  "inline_layers": ({"panes": 4, "lights": 3}, {}, "glass"),
  "inline_one_layer_one_light": ({"panes": 1, "lights": 1}, {}, "glass"),
  "inline_opaque_lights": ({"panes": 0, "lights": 3}, {}, "refl"),
  "wavefront_layers": ({"panes": 4, "lights": 3}, {"outputs": _AOVS}, "wavefront"),
  "wavefront_budget": ({"panes": 4, "lights": 6}, {"outputs": _AOVS, "shadows.max_casters": 2}, "wavefront"),
  "wavefront_soft": ({"panes": 4, "lights": 3}, {"outputs": _AOVS, "shadows.samples": 2}, "wavefront"),
  "wavefront_linked": ({"panes": 4, "lights": 3, "linked": True}, {"outputs": _AOVS}, "wavefront"),
  "wavefront_opaque_lights": ({"panes": 0, "lights": 3}, {"outputs": _AOVS}, "wavefront"),
  "wavefront_opaque_one_light": ({"panes": 0, "lights": 1}, {"outputs": _AOVS}, "wavefront"),
}


def _outputs(r: rw.Renderer[None]) -> dict[str, np.ndarray]:
  """Every output of the last render, as its raw bits."""
  out = r.outputs
  return {k: np.array(getattr(out, k).numpy(), copy=True) for k in r.settings.outputs.kinds}


def _renders(scene: rw.Scene, settings: rw.RenderSettings, device: str, n: int) -> tuple[list[dict], str]:
  """`n` renders of `scene` in one new Renderer, and the tier its frames run on."""
  with rw.Renderer(
    rw.upload(scene, device), nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=RES, settings=settings
  ) as r:
    r.camera_pose.assign(POSE)
    images = []
    for _ in range(n):
      r.render()
      images.append(_outputs(r))
    ctx = r.context()
    tier = explain_dispatch(ctx).tier
    if tier == "software_rich":
      tier = sw_fast_mode(ctx)[0]
  return images, tier


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("case", list(CASES))
def test_repeated_renders_are_bit_identical(case: str, device: str) -> None:
  """Every output of every render equals the first render's bit for bit, and all colors are
  finite."""
  scene_kw, changes, tier = CASES[case]
  scene = _scene(**scene_kw)
  settings = _settings(**changes)
  first, got = _renders(scene, settings, device, REPEATS)
  assert got == tier
  images = first + _renders(scene, settings, device, 1)[0] + _renders(scene, settings, device, 1)[0]
  reference = images[0]
  assert np.isfinite(reference["hdr"]).all()
  for i, image in enumerate(images[1:], 1):
    for kind, values in reference.items():
      differ = values.view(np.uint8) != image[kind].view(np.uint8)
      assert not differ.any(), f"render {i} differs from render 0 in {kind} ({int(differ.sum())} bytes)"
