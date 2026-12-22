"""A tagged mip chain observes the aperture footprint of the fast software shader."""

import json
import math
import statistics
import time
from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.textures import pool

_SIZE = 64
_FOVY = 40.0
_FOCUS = 4.5
_RADIUS = 0.3
_NEAR = 0.001
_KEY = 872790000


def _settings():
  return rw.RenderSettings.balanced(
    **{
      "performance.traversal": "software",
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
      "aa.mode": "none",
      "gi.enabled": False,
      "gi.update_every": 0,
      "lighting.visible_lights": False,
      "lighting.emissive_lights": False,
      "reflections.enabled": False,
      "surfaces.anisotropy": 1,
      "post.dof_mode": "ray",
      "post.dof_aperture": _RADIUS,
      "post.dof_focus_distance": _FOCUS,
      "outputs": rw.Outputs.of("hdr", "rgb", "depth", "seg", "position", "albedo", "emission"),
    }
  )


def _scene(device):
  b = rw.SceneBuilder()
  y, x = np.indices((_SIZE, _SIZE))
  rgba = np.ones((_SIZE, _SIZE, 4), np.float16)
  rgba[..., :3] = (0.25 + 0.5 * ((x // 2 + (y + x // 3) // 2) & 1))[..., None]
  tex = b.add_texture(rgba, colorspace="linear")
  # Default dielectric IOR keeps the canonical specular law and the lean shader eligible.
  m = b.add_material(rw.Material(base_color=(1.0, 1.0, 1.0), textures=((rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(tex)),)))
  quad = b.add_mesh(
    [(-4, -4, -6), (4, -4, -6), (4, 4, -6), (-4, 4, -6)],
    [(0, 1, 2), (0, 2, 3)],
    uvs=[(0, 0), (8, 0), (8, 8), (0, 8)],
  )
  b.add_instance("mesh", mesh=quad, material=m, path="receiver")
  b.add_light(rw.Light.point((0.0, 0.0, -1.5), intensity=20.0, shadows=False))
  original = pool.host_texture

  def colour_levels(*args, **kwargs):
    host = original(*args, **kwargs)
    # Keep the nonconstant base. The higher levels are uniform, so at those LODs colour
    # depends on footprint, not on the UV point the ray hit.
    levels = [host.levels[0], *(np.full_like(a, i / 8) for i, a in enumerate(host.levels[1:], 1))]
    return host._replace(levels=levels)

  with patch.object(pool, "host_texture", colour_levels):
    return rw.upload(b.build(), device)


def _expected_lod(pixel, hit):
  x, y = pixel
  scale = math.tan(math.radians(_FOVY / 2)) / (_SIZE / 2)
  focal = np.array([(x + 0.5 - _SIZE / 2) * scale * _FOCUS, (_SIZE / 2 - y - 0.5) * scale * _FOCUS, -_FOCUS])
  depth = -hit[2]
  # With the entering ray at the known focal point and the measured plane hit, solve for
  # its intercept on the aperture plane. This does not use the renderer's cone or mip math.
  aperture = (hit - (depth / _FOCUS) * focal) / (1 - depth / _FOCUS)
  a = focal - aperture
  b = a.copy()
  b[0] += _FOCUS * scale
  a /= np.linalg.norm(a)
  b /= np.linalg.norm(b)
  spread = np.linalg.norm(b - a)
  footprint = spread * (depth - _NEAR) / abs(a[2])
  lod = math.log2(footprint * _SIZE / math.sqrt(abs(a[2])))  # 1 UV unit per metre on the receiver
  return lod, float(spread), float(footprint), aperture


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA mip filtering and software wavefront dispatch")
def test_fast_thin_lens_samples_the_aperture_footprint():
  scene = _scene("cuda:0")
  assert any((t.width, t.height, t.num_mip_levels) == (_SIZE, _SIZE, 7) for t in scene.textures)
  r = rw.Renderer(
    scene, nworld=1, cameras=[rw.CameraSpec(fovy=_FOVY, znear=_NEAR)], resolution=(_SIZE, _SIZE), settings=_settings()
  )
  try:
    r.camera_pose.assign(np.array([[[0, 0, 0, 0, 0, 0, 1]]], dtype=np.float32))
    launched = set()
    launch = wp.launch

    def trace(kernel, *args, **kwargs):
      launched.add(kernel.key)
      return launch(kernel, *args, **kwargs)

    with patch.object(r, "_graphs", None), patch.object(wp, "launch", trace):
      cold = time.perf_counter()
      r.render(seed=_KEY)
      wp.synchronize_device(r.device)
      cold_ms = (time.perf_counter() - cold) * 1000
    fast = any("shade_primary_fast" in k for k in launched)
    print(
      "FAST_PATH",
      json.dumps(
        {"fast": fast, "kernels": sorted(launched), "cold_ms": cold_ms, "specular_weight": r.features.specular_weight}
      ),
      flush=True,
    )
    assert fast, sorted(launched)
    pixel = (0, 21)
    x, y = pixel
    hit = r.outputs.position[0, 0].numpy()[y, x, :3].astype(np.float64)
    albedo = r.outputs.albedo[0, 0].numpy()[y, x, :3]
    lod, spread, footprint, aperture = _expected_lod(pixel, hit)
    assert abs(hit[2] + 6.0) <= 1.0e-5
    assert np.linalg.norm(aperture) <= _RADIUS + 1.0e-5
    assert 1.0 < lod < 6.0
    expected = lod / 8
    elapsed = []
    with patch.object(r, "_graphs", None):
      for _ in range(8):
        a, b = wp.Event(r.device, enable_timing=True), wp.Event(r.device, enable_timing=True)
        r.device.stream.record_event(a)
        r.render(seed=_KEY)
        r.device.stream.record_event(b)
        wp.synchronize_event(b)
        elapsed.append(wp.get_event_elapsed_time(a, b))
    print(
      "FAST_MIP",
      json.dumps(
        {
          "pixel": pixel,
          "mip_levels": 7,
          "aperture": aperture.tolist(),
          "spread": spread,
          "footprint": footprint,
          "lod": lod,
          "expected": expected,
          "albedo": albedo.tolist(),
          "hot_gpu_ms": statistics.median(elapsed),
        }
      ),
      flush=True,
    )
    # CUDA linearly interpolates the texture levels with finite fractional precision.
    np.testing.assert_allclose(albedo, expected, atol=1 / (8 * 256) + 2e-5, rtol=0)
  finally:
    r.close()
