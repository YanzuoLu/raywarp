"""Compact bump differentials on the lens raster and on the hit triangle."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from raywarp._base.types import ProjectionType
from raywarp.core.shade.materials.bump import barycentric_step, compact_frame
from raywarp.core.trace.rays.camera import Pixel, bump_camera_cone, distorted_frame_ray_valid

_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]


def _unit(v):
  return v / np.linalg.norm(v)


@wp.kernel
def _frame(
  ng: wp.vec3,
  incoming: wp.vec3,
  radius: float,
  e1: wp.vec3,
  e2: wp.vec3,
  dp: wp.array1d[wp.vec3],
  duv: wp.array1d[wp.vec2],
  sides: wp.array1d[float],
):
  dx, dy, side = compact_frame(ng, incoming, radius)
  dp[0] = dx
  dp[1] = dy
  sides[0] = side
  duv[0] = barycentric_step(side * e1, side * e2, ng, dx)
  duv[1] = barycentric_step(side * e1, side * e2, ng, dy)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
  ("ng", "side", "radius", "degenerate"),
  [
    ((0, 0, 1), 1, 0.023, False),
    ((0, 0, 1), -1, 0.023, False),
    ((1, 1, 1), 1, 0.071, False),
    ((1, 1, 1), -1, 0.071, False),
    ((-0.4, 1, 0.2), 1, 0.1, False),
    ((1, -0.2, -0.4), -1, 0.04, False),
    ((0, 0, 1), -1, 0.0, False),
    ((0, 0, 1), 1, 0.023, True),
  ],
)
def test_compact_frame_steps_the_same_triangle(device, ng, side, radius, degenerate):
  ng = _unit(np.array(ng, dtype=np.float64))
  diagonal = [-1.0, 1.0, 1.0] if ng[0] == ng[1] == ng[2] else [1.0] * 3
  a = _unit(np.cross(diagonal, side * ng))
  b = np.cross(side * ng, a)
  expected = radius * np.array([a, b])
  u = _unit(np.cross([0.3, -0.4, 0.7], ng))
  e1 = 2.2 * u
  e2 = 0.2 * e1 + 0.9 * np.cross(ng, u) if not degenerate else 2.0 * e1
  dp = wp.empty(2, dtype=wp.vec3, device=device)
  duv = wp.empty(2, dtype=wp.vec2, device=device)
  sides = wp.empty(1, dtype=float, device=device)
  wp.launch(
    _frame, dim=1, inputs=[wp.vec3(*ng), wp.vec3(*(side * ng)), radius, wp.vec3(*e1), wp.vec3(*e2)],
    outputs=[dp, duv, sides], device=device,
  )  # fmt: skip
  assert sides.numpy()[0] == side
  np.testing.assert_allclose(dp.numpy(), expected, rtol=0, atol=2e-8)
  if degenerate:
    np.testing.assert_array_equal(duv.numpy(), 0.0)
  else:
    # Solve in 3D, independently of the device's 2D projection and determinant.
    steps = np.linalg.lstsq(side * np.stack([e1, e2], axis=1), expected.T, rcond=None)[0].T
    np.testing.assert_allclose(duv.numpy(), steps, rtol=0, atol=2e-8)


@wp.kernel
def _cone(
  pixels: wp.array1d[Pixel],
  subdiv: int,
  sx: int,
  sy: int,
  result: wp.array1d[wp.vec2],
  directions: wp.array1d[wp.vec3],
  offsets: wp.array1d[wp.vec3],
):
  i = wp.tid()
  pix = pixels[i]
  spread, width = bump_camera_cone(pix, subdiv, sx, sy)
  result[i] = wp.vec2(spread, width)
  direction, offset, _valid = distorted_frame_ray_valid(pix, subdiv, sx, sy)
  directions[i] = direction
  offsets[i] = offset


def _camera_cone(device, pix, subdiv=1, sx=0, sy=0):
  result = wp.empty(1, dtype=wp.vec2, device=device)
  vecs = [wp.empty(1, dtype=wp.vec3, device=device) for _ in range(2)]
  pixels = wp.array([pix], dtype=Pixel, device=device)
  wp.launch(_cone, dim=1, inputs=[pixels, subdiv, sx, sy], outputs=[result, *vecs], device=device)
  return result.numpy()[0], vecs[0].numpy()[0].astype(float), vecs[1].numpy()[0].astype(float)


def _pixel(projection, near):
  pix = Pixel()
  pix.px, pix.py = 18, 7
  pix.width, pix.height = 64, 48
  pix.lens.projection = int(projection)
  pix.lens.znear = near
  pix.lens.sensorsize = wp.vec2(36.0, 27.0)
  pix.intrinsics = wp.vec4(31.0, 53.0, 4.0, -2.0)
  pix.jitter = wp.vec2(0.27, -0.31)
  pix.fovy = 3.0
  return pix


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(("subdiv", "sx", "sy"), [(1, 0, 0), (3, 2, 1)])
def test_perspective_cone_uses_two_full_pixel_steps_at_the_actual_sample(device, subdiv, sx, sy):
  radii = []
  for near in (0.0, 0.01, 1.5):
    pix = _pixel(ProjectionType.PERSPECTIVE, near)
    (spread, width), d, offset = _camera_cone(device, pix, subdiv, sx, sy)
    np.testing.assert_array_equal(offset, 0.0)
    x, y = d[:2] / -d[2]
    dx, dy = 36.0 / (31.0 * pix.width), 27.0 / (53.0 * pix.height)
    expected = 0.5 * (np.linalg.norm(_unit([x + dx, y, -1.0]) - d) + np.linalg.norm(_unit([x, y + dy, -1.0]) - d))
    assert spread == pytest.approx(expected, abs=9e-8)
    assert width == pytest.approx(near / -d[2] * expected, abs=2e-7)
    # With no aperture shift, the radius at a fixed distance from the eye is clip-independent.
    radii.append(width + spread * (4.2 - near / -d[2]))
  np.testing.assert_allclose(radii, radii[0], rtol=0, atol=5e-7)


@pytest.mark.parametrize("device", _DEVICES)
def test_orthographic_cone_has_pixel_width_and_no_spread(device):
  pix = _pixel(ProjectionType.ORTHOGRAPHIC, 1.5)
  (spread, width), d, _offset = _camera_cone(device, pix, subdiv=3, sx=2, sy=2)
  np.testing.assert_array_equal(d, [0.0, 0.0, -1.0])
  assert spread == 0.0
  assert width == pytest.approx(3.0 / pix.height, abs=2e-7)


@pytest.mark.parametrize("device", _DEVICES)
def test_fisheye_cone_steps_inward_when_the_right_neighbor_is_invalid(device):
  pix = _pixel(ProjectionType.FISHEYE, 0.4)
  pix.lens.sensorsize = wp.vec2(0.0)
  pix.width, pix.height, pix.px, pix.py = 16, 16, 15, 8
  pix.jitter = wp.vec2(0.0)
  pix.fovy = 360.0
  (spread, width), d, _offset = _camera_cone(device, pix)

  def ray(x, y):
    r = np.hypot(x, y)
    return np.array([x * np.sin(r) / r, y * np.sin(r) / r, -np.cos(r)])

  x, y = 15.0 * np.pi / 16.0, -np.pi / 16.0
  step = np.pi / 8.0
  assert np.hypot(x + step, y) > np.pi
  np.testing.assert_allclose(d, ray(x, y), rtol=0, atol=4e-7)
  expected = 0.5 * (np.linalg.norm(ray(x - step, y) - d) + np.linalg.norm(ray(x, y + step) - d))
  assert spread == pytest.approx(expected, abs=4e-7)
  assert width == pytest.approx(0.4 * expected, abs=2e-7)
