"""A light term takes its shadow rays however faint it is (`punctual.nonzero`): a blocked faint
light leaves its umbra exactly dark, a light's power scales its image without changing which
samples it reaches, and a faint weight through a translucent layer is shadowed as a strong one."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.shade.lights import punctual

_ALBEDO = 0.5
_LIGHT = np.array([0.0, 0.0, 2.0])
_BALL = (np.array([0.0, 0.0, 0.6]), 0.2)
_RES = (96, 64)
# From (0, -1.5, 1) looking at the origin (56.3 degrees about +X): the floor under the ball, the
# ball above it.
_POSE = np.array([[[0.0, -1.5, 1.0, 0.47185793, 0.0, 0.0, 0.88167200]]], np.float32)


@wp.kernel
def _nonzero_of(c: wp.array1d[wp.vec3], out: wp.array1d[wp.int32]):
  i = wp.tid()
  out[i] = wp.where(punctual.nonzero(c[i]), 1, 0)


def test_nonzero_reads_each_channel_of_either_sign() -> None:
  """Zero only for exact zeros (either sign); a tiny, negative or single-channel value counts,
  also where its square underflows."""
  cases = [(0.0, 0.0, 0.0), (-0.0, 0.0, -0.0), (0.0, 0.0, 1e-45), (-1e-30, 0.0, 0.0), (0.0, 1e-30, 0.0), (3.0, 0.0, 0.0)]
  out = wp.zeros(len(cases), dtype=wp.int32, device="cpu")
  wp.launch(_nonzero_of, dim=len(cases), inputs=[wp.array(cases, dtype=wp.vec3, device="cpu")], outputs=[out], device="cpu")
  assert out.numpy().tolist() == [0, 0, 1, 1, 1, 1]


def _render(
  intensity: float,
  *,
  color: tuple[float, float, float] = (1.0, 1.0, 1.0),
  radius: float = 0.0,
  sheet: bool = False,
  outputs: tuple[str, ...] = ("direct", "hdr", "position", "seg"),
  **settings: object,
) -> tuple[dict[str, np.ndarray], list[str]]:
  """A Lambertian floor, a ball under one point light, every light exact and traced; `sheet`: a
  blended sheet of opacity 0.99 between the camera and the floor, facing the camera, unlit (the
  light is behind it): the floor behind it weighs 0.01. Requesting `direct` renders through the
  wavefront kernels, without it the inline ones."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(_ALBEDO,) * 3, specular_weight=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(3.0, 3.0, 0.05), material=grey, xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], path="floor")
  b.add_instance("sphere", size=(_BALL[1], 0.0, 0.0), material=grey, xform=np.c_[np.eye(3), _BALL[0]], path="ball")
  if sheet:
    veil = rw.Material(
      base_color=(_ALBEDO,) * 3,
      specular_weight=0.0,
      specular_roughness=1.0,
      geometry_opacity=0.99,
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
    )
    quad = np.array([[-1.5, -0.9, 0.01], [1.5, -0.9, 0.01], [1.5, -0.9, 0.9], [-1.5, -0.9, 0.9]], np.float32)
    mesh = b.add_mesh(quad, np.array([[0, 1, 2], [0, 2, 3]], np.int32))
    b.add_instance("mesh", mesh=mesh, material=b.add_material(veil), xform=np.c_[np.eye(3), np.zeros(3)], path="sheet")
  b.add_light(rw.Light.point(tuple(_LIGHT), intensity=intensity, color=color, radius=radius))
  base = rw.RenderSettings.balanced().replace(
    **{
      "performance.traversal": "software",
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
      "aa.mode": "none",
      "gi.enabled": False,
      "reflections.enabled": False,
      "environment.enabled": False,
      "lighting.contact_ao": 0.0,
      "lighting.fill": 0.0,
      "lighting.max_exact": None,
      "shadows.max_casters": None,
      "shadows.filter": "off",
      "outputs": rw.Outputs.of(*outputs),
    }
  )
  with rw.Renderer(
    rw.upload(b.build(), device="cpu"),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=50.0)],
    resolution=_RES,
    settings=base.replace(**settings),
  ) as r:
    r.camera_pose.assign(_POSE)
    out = r.render()
    arrays = {name: getattr(out, name).numpy()[0, 0] for name in outputs}
    return arrays, list(r.scene.instance_names)


def _floor_masks(position: np.ndarray, floor: np.ndarray, margin: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
  """(fully blocked, fully lit) floor pixels of the point light, `margin` metres from the shadow's
  edge (float64 geometry)."""
  p = position.astype(np.float64)
  d = _LIGHT - p
  dist = np.linalg.norm(d, axis=-1)
  u = d / np.maximum(dist, 1e-12)[..., None]
  oc = p - _BALL[0]
  t = -(u * oc).sum(-1)
  closest = np.linalg.norm(oc + u * t[..., None], axis=-1)  # the ray's distance from the ball's centre
  on = floor & (np.abs(p[..., 2]) < 1e-3)
  return on & (closest < _BALL[1] - margin), on & (closest > _BALL[1] + margin)


def _reference(position: np.ndarray, intensity: float, color: tuple[float, float, float]) -> np.ndarray:
  """The floor's unshadowed direct light (float64)."""
  d = _LIGHT - position.astype(np.float64)
  d2 = (d * d).sum(-1)
  e = intensity * d[..., 2] / (d2 * np.sqrt(d2))
  return (_ALBEDO / np.pi) * e[..., None] * np.asarray(color)


@pytest.mark.slow  # the wavefront kernels compile on the CPU
@pytest.mark.parametrize("color", [(1.0, 1.0, 1.0), (1.0, 0.0, 0.0)])
def test_faint_blocked_light_leaves_its_umbra_dark(color: tuple[float, float, float]) -> None:
  """A light 1e4 times fainter than the floor's display range (each term about 4e-6): its umbra
  exactly zero, the lit floor its unshadowed light."""
  out, names = _render(1e-4, color=color)
  blocked, lit = _floor_masks(out["position"], out["seg"] == names.index("floor"))
  assert blocked.sum() > 10 and lit.sum() > 100
  assert (out["direct"][blocked] == 0.0).all()
  want = _reference(out["position"][lit], 1e-4, color)
  np.testing.assert_allclose(out["direct"][lit], want, rtol=1e-5, atol=0.0)


@pytest.mark.slow  # the wavefront kernels compile on the CPU
@pytest.mark.parametrize("radius", [0.0, 0.3])
@pytest.mark.parametrize("outputs", [("direct", "hdr"), ("hdr",)])
def test_power_scales_the_image_not_its_shadows(radius: float, outputs: tuple[str, ...]) -> None:
  """16 times the power with the exposure 16 times lower: the linear image 16 times the faint
  one's, the same pixels dark (the same shadow samples hit, however faint the light); exactly with
  one shadow ray, within the order of the samples' sum with four."""
  soft = {"shadows.samples": 4} if radius > 0.0 else {}
  faint, _ = _render(2e-3, radius=radius, outputs=outputs, **soft)
  strong, _ = _render(3.2e-2, radius=radius, outputs=outputs, **soft, **{"exposure.ev100": 4.0})
  for name in outputs:
    np.testing.assert_array_equal(strong[name] == 0.0, faint[name] == 0.0)
    if radius > 0.0:
      np.testing.assert_allclose(strong[name] / 16.0, faint[name], rtol=1e-5, atol=0.0)
    else:
      np.testing.assert_array_equal(strong[name] / 16.0, faint[name])


@pytest.mark.slow  # the wavefront kernels compile on the CPU
@pytest.mark.parametrize("outputs", [("direct", "hdr", "position", "seg"), ("hdr", "position", "seg")])
def test_faint_layer_weight_keeps_its_shadow(outputs: tuple[str, ...]) -> None:
  """The floor seen through a sheet that leaves it a weight of 0.01 (each term about 4e-3, each
  traced weight about 4e-5): the ball's umbra adds exactly nothing, the lit floor something."""
  out, names = _render(0.1, sheet=True, outputs=outputs)
  # The floor behind the sheet: the first hit is the sheet, the floor's point is not an output.
  sheet = out["seg"] == names.index("sheet")
  assert sheet.sum() > 100
  direct, names2 = _render(0.1, outputs=outputs)
  blocked, lit = _floor_masks(direct["position"], direct["seg"] == names2.index("floor"))
  behind_blocked, behind_lit = sheet & blocked, sheet & lit
  assert behind_blocked.sum() > 10 and behind_lit.sum() > 10
  assert (out["hdr"][behind_blocked] == 0.0).all()
  assert (out["hdr"][behind_lit] > 0.0).all()
