"""Thin-lens aperture samples keyed by the render seed (`camera.Pixel.lens_key`)."""

import numpy as np
import warp as wp

from raywarp.core.kernels.abi.structs import Lens
from raywarp.core.trace.rays import camera

_PIXELS = 64
_GROUPS = (0, 1, 7, 536870910)


@wp.func
def _pixel(px: int, py: int, key: wp.uint32, aperture: float, focus: float) -> camera.Pixel:
  pix = camera.Pixel()
  pix.px = px
  pix.py = py
  pix.width = 64
  pix.height = 64
  lens = Lens()
  lens.projection = 0
  lens.aperture_radius = aperture
  lens.focus_distance = focus
  pix.lens = lens
  pix.lens_key = key
  return pix


@wp.kernel
def _uv(keys: wp.array1d[wp.uint32], subdiv: int, out: wp.array2d[wp.vec2]):
  k, p = wp.tid()
  out[k, p] = camera._keyed_lens_sample_uv(p % 8, p // 8, subdiv, p % subdiv, (p // 3) % subdiv, wp.uint32(0), keys[k])


@wp.kernel
def _rays(keys: wp.array1d[wp.uint32], focus: float, origins: wp.array2d[wp.vec3], dirs: wp.array2d[wp.vec3]):
  k, p = wp.tid()
  pix = _pixel(p % 8, p // 8, keys[k], 0.1, focus)
  d, o = camera.thin_lens_ray(pix, wp.normalize(wp.vec3(0.2, -0.1, -1.0)), wp.vec3(0.0), 1, 0, 0)
  origins[k, p] = o
  dirs[k, p] = d


@wp.kernel
def _unkeyed(origins: wp.array1d[wp.vec3], keys: wp.array1d[wp.uint32]):
  p = wp.tid()
  keys[p] = camera.Pixel().lens_key
  uv = camera._lens_sample_uv(p % 8, p // 8, 1, 0, 0, wp.uint32(0))
  disk = camera.concentric_disk(uv[0], uv[1]) * 0.1
  origins[p] = wp.vec3(disk[0], disk[1], 0.0)


def _zeros(shape, dtype):
  return wp.zeros(shape, dtype=dtype, device="cpu")


def _launch(kernel, dim, inputs, outputs):
  wp.launch(kernel, dim=dim, inputs=inputs, outputs=outputs, device="cpu")
  return [o.numpy() for o in outputs]


def test_key_zero_keeps_the_unkeyed_sample():
  """A pixel without a key (a new Pixel, or key 0) takes the one fixed CMJ disk sample."""
  keys = _zeros(1, wp.uint32)
  origins, _dirs = _launch(_rays, (1, _PIXELS), [keys, 3.0], [_zeros((1, _PIXELS), wp.vec3), _zeros((1, _PIXELS), wp.vec3)])
  expected, unset = _launch(_unkeyed, _PIXELS, [], [_zeros(_PIXELS, wp.vec3), wp.ones(_PIXELS, dtype=wp.uint32, device="cpu")])
  np.testing.assert_array_equal(origins[0], expected)
  np.testing.assert_array_equal(unset, 0)


def test_four_consecutive_keys_sample_each_quadrant_once():
  """Keys 4g + 1 .. 4g + 4 put one sample of every pixel in each half-open quadrant of the
  aperture square, and groups differ."""
  for subdiv in (1, 3):
    keys = np.array([4 * g + 1 + k for g in _GROUPS for k in range(4)], np.uint32)
    (uv,) = _launch(
      _uv,
      (len(keys), _PIXELS),
      [wp.array(keys, dtype=wp.uint32, device="cpu"), subdiv],
      [_zeros((len(keys), _PIXELS), wp.vec2)],
    )
    assert np.all(uv >= 0.0) and np.all(uv < 1.0)
    quadrant = (uv[..., 0] >= 0.5).astype(int) + 2 * (uv[..., 1] >= 0.5).astype(int)
    per_group = quadrant.reshape(len(_GROUPS), 4, _PIXELS)
    np.testing.assert_array_equal(np.sort(per_group, axis=1), np.broadcast_to(np.arange(4)[None, :, None], per_group.shape))
    groups = uv.reshape(len(_GROUPS), 4, _PIXELS, 2)
    for a in range(len(_GROUPS)):
      for b in range(a):
        assert not np.array_equal(groups[a], groups[b])


def test_keyed_rays_meet_on_the_focal_plane():
  """Every key's ray of a pixel passes through the same point of the focal plane."""
  keys = wp.array(np.arange(0, 9, dtype=np.uint32), dtype=wp.uint32, device="cpu")
  shape = (keys.shape[0], _PIXELS)
  origins, dirs = _launch(_rays, shape, [keys, 3.0], [_zeros(shape, wp.vec3), _zeros(shape, wp.vec3)])
  assert np.all(np.linalg.norm(origins[..., :2], axis=-1) <= 0.1 + 1e-6)
  focus = origins + dirs * (-3.0 / dirs[..., 2:3])
  np.testing.assert_allclose(focus, np.broadcast_to(focus[:1], focus.shape), atol=1e-5)
  assert np.unique(origins.reshape(-1, 3), axis=0).shape[0] == origins.shape[0] * origins.shape[1]
