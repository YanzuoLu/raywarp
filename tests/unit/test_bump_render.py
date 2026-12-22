"""The bump test plane exposes the same surface to both sides of the software tracer."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.scene import Camera
from raywarp.scene.model.types import InstanceFlags

pytestmark = pytest.mark.slow

_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]
_RES = (40, 30)
_POINTS = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])
_TRIS = np.array([[0, 1, 2], [0, 2, 3]])
_UV = 0.5 * (_POINTS[:, :2] + 1.0)


def _plane(*, mirrored: bool, double_sided: bool) -> rw.Scene:
  b = rw.SceneBuilder()
  material = b.add_material(rw.Material())
  points, tris = _POINTS, _TRIS
  if mirrored:
    points = points * [-1.0, 1.0, 1.0]
    tris = tris[:, [0, 2, 1]]
  mesh = b.add_mesh(points, tris, uvs=_UV)
  flags = InstanceFlags.DEFAULT
  if double_sided:
    flags |= InstanceFlags.DOUBLE_SIDED
  b.add_instance("mesh", mesh=mesh, material=material, flags=flags, path="/plane")
  eye = np.array([0.35, -2.3, -2.0])
  direction = -eye / np.linalg.norm(eye)
  right = np.cross(direction, [0.0, 0.0, 1.0])
  right /= np.linalg.norm(right)
  rot = np.stack([right, np.cross(right, direction), -direction], axis=1)
  b.add_camera("cam", Camera(focal_length=40.0, horizontal_aperture=36.0, vertical_aperture=27.0, xform=np.c_[rot, eye]))
  return b.build()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("double_sided", [False, True])
def test_back_of_bump_plane_requires_per_instance_double_sided(device, mirrored, double_sided):
  settings = rw.RenderSettings.fast(
    **{"performance.traversal": "software", "gi.enabled": False, "reflections.enabled": False,
       "outputs": rw.Outputs.of("normal", "depth", "seg"), "aa.spp": 1}
  )  # fmt: skip
  scene = _plane(mirrored=mirrored, double_sided=double_sided)
  with rw.Renderer(rw.upload(scene, device=device), nworld=1, resolution=_RES, settings=settings) as r:
    out = r.render()
    depth = out.depth.numpy().reshape(-1)
    seg = out.seg.numpy().reshape(-1)
    normal = out.normal.numpy().reshape(-1, 3)
  hit = seg >= 0
  np.testing.assert_array_equal(np.isfinite(depth) & (depth > 0.0), hit)
  if double_sided:
    assert np.count_nonzero(hit) > hit.size // 3
    np.testing.assert_allclose(normal[hit], np.broadcast_to([0.0, 0.0, -1.0], normal[hit].shape), rtol=0, atol=1e-6)
  else:
    assert not hit.any()
