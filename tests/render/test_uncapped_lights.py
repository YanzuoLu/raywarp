"""Uncapped lighting (`lighting.max_exact=None`, every caster traced) shades every light exactly
whether the light tree is off, forced on or on by itself above `LIGHT_BVH_MIN_LIGHTS`: the floor's
direct light is the sum over all lights of their cosine over squared distance, the tree changes
the order of the sum, not its terms."""

from __future__ import annotations

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.pipeline import baked
from raywarp.core.shade.lights import bvh as bvh_lib

_ALBEDO = 0.5
_RES = (40, 30)


def _lights(nlight: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Positions, colours and intensities of `nlight` point lights over the floor."""
  rng = np.random.default_rng(2)
  pos = np.c_[rng.uniform(-1.4, 1.4, (nlight, 2)), 0.6 + rng.uniform(0.0, 0.6, nlight)]
  return pos, rng.uniform(0.3, 1.0, (nlight, 3)), np.full(nlight, 8.0 / nlight)


def _render(nlight: int, light_bvh: object) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
  """(direct, position, whether the pixel sees the floor) of a Lambertian floor under `nlight`
  point lights, and whether the light tree served the frame."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(_ALBEDO,) * 3, specular_weight=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(3.0, 3.0, 0.05), material=floor, xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], path="floor")
  pos, col, intensity = _lights(nlight)
  for k in range(nlight):
    b.add_light(rw.Light.point(tuple(pos[k]), intensity=float(intensity[k]), color=tuple(col[k])))
  settings = rw.RenderSettings.balanced().replace(
    **{
      "performance.traversal": "software",
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
      "aa.mode": "none",
      "gi.enabled": False,
      "reflections.enabled": False,
      "lighting.contact_ao": 0.0,
      "lighting.max_exact": None,
      "shadows.max_casters": None,
      "lighting.light_grid": False,
      "lighting.light_bvh": light_bvh,
      "outputs": rw.Outputs.of("direct", "position", "seg"),
    }
  )
  with rw.Renderer(
    rw.upload(b.build(), device="cpu"), nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=_RES, settings=settings
  ) as r:
    # From (0, -3, 3), turned 45 degrees about +X: looking at the origin.
    r.camera_pose.assign(np.array([[[0.0, -3.0, 3.0, 0.3826834, 0.0, 0.0, 0.9238795]]], np.float32))
    out = r.render()
    tree = baked.uses_light_bvh(r.context())
    assert out.direct is not None and out.position is not None and out.seg is not None
    floor_id = list(r.scene.instance_names).index("floor")
    return out.direct.numpy()[0, 0], out.position.numpy()[0, 0], out.seg.numpy()[0, 0] == floor_id, tree


def _reference(points: np.ndarray, nlight: int) -> np.ndarray:
  """The floor's direct radiance at `points` from every light (float64)."""
  pos, col, intensity = _lights(nlight)
  e = np.zeros((len(points), 3))
  for k in range(nlight):
    v = pos[k] - points
    d2 = (v * v).sum(-1)
    e += (intensity[k] * np.maximum(v[:, 2], 0.0) / (d2 * np.sqrt(d2)))[:, None] * col[k]
  return _ALBEDO / np.pi * e


@pytest.mark.slow  # the wavefront kernels compile on the CPU
@pytest.mark.parametrize(("nlight", "light_bvh"), [(40, False), (40, True), (130, False), (130, "auto"), (130, True)])
def test_uncapped_floor_takes_every_light(nlight: int, light_bvh: object) -> None:
  """The floor's direct light against the sum over every light, with and without the tree."""
  direct, position, floor, tree = _render(nlight, light_bvh)
  assert tree == (light_bvh is True or (light_bvh == "auto" and nlight > bvh_lib.LIGHT_BVH_MIN_LIGHTS))
  on_floor = floor & (np.abs(position[..., 0]) < 1.45) & (np.abs(position[..., 1]) < 1.45) & (np.abs(position[..., 2]) < 1e-3)
  assert on_floor.sum() > 100
  got = direct[on_floor].astype(np.float64)
  want = _reference(position[on_floor].astype(np.float64), nlight)
  np.testing.assert_allclose(got, want, rtol=2e-3, atol=1e-6)
