"""Speed and accuracy tests for the vectorized Hosek-Wilkie sky bake (`scene/lighting/sky.py`)."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from raywarp.scene.images.latlong import latlong_directions, texel_solid_angles
from raywarp.scene.lighting import sky


def _reference_sky(cfg: np.ndarray, cos_theta: np.ndarray, cos_gamma: np.ndarray) -> np.ndarray:
  c = cfg.T
  ct, cg = cos_theta[..., None], cos_gamma[..., None]
  gamma = np.arccos(np.clip(cg, -1.0, 1.0))
  denom = 1.0 + c[8] * c[8] - 2.0 * c[8] * cg
  mie = (1.0 + cg * cg) / (denom * np.sqrt(denom))
  first = 1.0 + c[0] * np.exp(c[1] / (ct + 0.01))
  return first * (c[2] + c[3] * np.exp(c[4] * gamma) + c[5] * cg * cg + c[6] * mie + c[7] * np.sqrt(ct))


def _reference_disc(dirs: np.ndarray, sun: np.ndarray, height: int) -> tuple[tuple[slice, slice], np.ndarray]:
  cos_reach = math.cos(sky.SUN_RADIUS + 2.0 * math.pi / height)
  rows, cols = np.nonzero(dirs @ sun > cos_reach)
  r0, r1, c0, c1 = int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1
  n = sky.DISC_SUPERSAMPLES
  sub = (np.arange(n) + 0.5) / n
  ys = (r0 + np.arange(r1 - r0)[:, None] + sub[None]).reshape(-1)
  xs = (c0 + np.arange(c1 - c0)[:, None] + sub[None]).reshape(-1)
  theta = ys / height * math.pi
  phi = (0.5 - xs / (2 * height)) * 2.0 * math.pi
  st = np.sin(theta)[:, None]
  d = np.stack(np.broadcast_arrays(st * np.cos(phi)[None], st * np.sin(phi)[None], np.cos(theta)[:, None]), axis=-1)
  inside = (d @ sun >= math.cos(sky.SUN_RADIUS)).astype(np.float64)
  coverage = inside.reshape(r1 - r0, n, c1 - c0, n).mean(axis=(1, 3))
  window = (slice(r0, r1), slice(c0, c1))
  if not coverage.any():
    coverage[np.unravel_index(np.argmax(dirs[window] @ sun), coverage.shape)] = 1.0
  omega = texel_solid_angles(height, 2 * height)[window]
  coverage *= 2.0 * math.pi * (1.0 - math.cos(sky.SUN_RADIUS)) / float((coverage * omega).sum())
  return window, np.where(dirs[window][..., 2] > 0.0, coverage, 0.0)


def _reference_sun_sky(
  elevation: float,
  azimuth: float = 0.0,
  *,
  turbidity: float = 3.0,
  ground_albedo: float = 0.3,
  height: int = 128,
) -> np.ndarray:
  """Direct reference formula matching the original full-grid Hosek-Wilkie implementation."""
  dirs = latlong_directions(height, 2 * height)
  sun = sky.sun_direction(elevation, azimuth)
  cfg, zenith = sky._cooked(turbidity, ground_albedo, math.radians(elevation))
  up = dirs[..., 2] > 0.0
  dome = _reference_sky(cfg, np.maximum(dirs[..., 2], 0.0), dirs @ sun) * zenith * sky.LUMINOUS_EFFICACY
  image = np.where(up[..., None], dome, 0.0)
  omega = texel_solid_angles(height, 2 * height)
  sun_rgb = sky.sun_radiance(elevation, turbidity)
  e_sky = (image * (omega * np.maximum(dirs[..., 2], 0.0))[..., None]).sum(axis=(0, 1))
  e_sun = sun_rgb * (2.0 * math.pi * (1.0 - math.cos(sky.SUN_RADIUS))) * math.sin(math.radians(elevation))
  image[~up] = ground_albedo * (e_sky + e_sun) / math.pi
  window, coverage = _reference_disc(dirs, sun, height)
  image[window] += coverage[..., None] * sun_rgb
  return image.astype(np.float32)


@pytest.mark.parametrize(
  ("elevation", "azimuth", "turbidity", "albedo"),
  [
    (0.0, 0.0, 3.0, 0.3),
    (15.0, 180.0, 6.0, 0.2),
    (40.0, 75.0, 3.0, 0.3),
    (89.5, 20.0, 2.0, 0.5),
    (90.0, 0.0, 4.0, 0.1),
  ],
)
def test_vectorized_sun_sky_matches_reference(elevation: float, azimuth: float, turbidity: float, albedo: float) -> None:
  """Vectorized `sun_sky` stays numerically identical (< 1e-4 rel diff) across sky regimes."""
  ref = _reference_sun_sky(elevation, azimuth, turbidity=turbidity, ground_albedo=albedo, height=128)
  got = sky.sun_sky(elevation, azimuth, turbidity=turbidity, ground_albedo=albedo, height=128)
  assert got.dtype == np.float32 and got.shape == ref.shape
  rel = np.abs(got - ref) / np.maximum(np.abs(ref), 1.0)
  assert float(rel.max()) < 1e-4


def test_vectorized_sun_sky_speed_512() -> None:
  """A 512-row sky map bakes much faster than the ~0.3 s unvectorized baseline (< 100 ms on CPU)."""
  sky.sun_sky(40.0, 75.0, height=512)  # warm grid cache
  t0 = time.perf_counter()
  img = sky.sun_sky(40.0, 75.0, height=512)
  elapsed = time.perf_counter() - t0
  assert img.shape == (512, 1024, 3) and np.isfinite(img).all()
  assert elapsed < 0.10, f"512-row sun_sky took {elapsed * 1e3:.1f} ms (expected < 100 ms)"
