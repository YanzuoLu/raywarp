"""A procedural clear sky with its sun: the Hosek-Wilkie sky model baked to an equirectangular
radiance map [nits] (`sun_sky`), for outdoor scenes and their randomisation.

The map feeds the ordinary environment path: `rw.Lighting(envmap=sun_sky(...), envmap_intensity=1)`
(physical nits; automatic exposure meters it). The upload cuts the sun disc out of the map as a
directional light with shadow rays and the disc's angular size (`latlong.extract_sun`; a low sun:
below), and the
rest lights the scene as image-based light and GI. Several skies (sun positions, turbidities) are
several maps: `Renderer.per_world["env.id"]` picks one per world. Nothing in the render kernels
changes; a 512-row map bakes in about 0.3 s on the host (NumPy), at scene build.

Sky: the Hosek-Wilkie RGB model (Hosek & Wilkie 2012, "An Analytic Model for Full Spectral
Sky-Dome Radiance"; dataset `data/hosek_rgb.npz` converted from the authors' reference
implementation `ArHosekSkyModelData_RGB.h`, version 1.4a, BSD 3-clause, Copyright (c) 2012-2013
Lukas Hosek and Alexander Wilkie): radiance x 683 lm / W [nits], linear Rec.709. It is fitted for
a sun from the horizon to the zenith, turbidity 1-10 and ground albedo 0-1.

Sun: the extraterrestrial solar illuminance (Darula, Kittler & Gueymard 2005) over the disc's solid
angle, a 5778 K blackbody's colour (`blackbody.blackbody_rgb`), times the transmittance
exp(-m (tau_R + tau_A)) at one wavelength per channel: Rayleigh optical depth 0.008735 l^-4.08
(Leckner 1978, l in um), aerosol beta l^-1.3 with beta = 0.04608 T - 0.04586 (Preetham, Shirley &
Smits 1999), relative air mass m of Kasten & Young 1989. The disc is drawn with its texels'
coverage (supersampled, normalised to the disc's solid angle), so the map holds the sun's exact
power (the part of the disc above the horizon).

A low or hazy sun (about 3 degrees and below at turbidity 3, 10 degrees at turbidity 6-10) is too
weak against its sky to be cut into a light (`latlong.SUN_MIN_SHARE`): it stays in the map as image
light, without a sharp shadow, as a real sunset HDR's does.

Below the horizon the map shows a Lambertian ground of the albedo under the sky and sun's
horizontal illuminance.
"""

from __future__ import annotations

import functools
import importlib.resources
import math
from typing import Final

import numpy as np

from raywarp.scene.images.colorspace import REC709_Y
from raywarp.scene.lighting.blackbody import blackbody_rgb

# Luminous efficacy of the dataset's radiometric radiance [lm / W].
LUMINOUS_EFFICACY: Final = 683.0
# Extraterrestrial solar illuminance [lux] (Darula, Kittler & Gueymard 2005).
SOLAR_ILLUMINANCE: Final = 133_800.0
# The sun's angular radius [rad] (diameter 0.533 deg, `Light.sun`'s 0.53).
SUN_RADIUS: Final = math.radians(0.533 / 2.0)
# The sun's photosphere temperature [K] (its colour above the atmosphere).
SUN_KELVIN: Final = 5778.0
# The wavelength of each channel [um] (Rec.709 red, green, blue dominant wavelengths) and the
# aerosols' Angstrom exponent.
CHANNEL_UM: Final = (0.611, 0.549, 0.464)
ANGSTROM_ALPHA: Final = 1.3
# Supersamples per texel side of the sun disc's coverage.
DISC_SUPERSAMPLES: Final = 8
# The model's fitted ranges.
TURBIDITY_RANGE: Final = (1.0, 10.0)


@functools.cache
def _dataset() -> tuple[np.ndarray, np.ndarray]:
  """(coefficients (3 channels, 2 albedos, 10 turbidities, 6 control points, 9), radiances (3, 2,
  10, 6)) of the Hosek-Wilkie RGB dataset."""
  with importlib.resources.files("raywarp.data").joinpath("hosek_rgb.npz").open("rb") as f, np.load(f) as data:
    return np.asarray(data["coeffs"], np.float64), np.asarray(data["radiance"], np.float64)


def _bezier(control: np.ndarray, s: float) -> np.ndarray:
  """The quintic Bezier at s of the 6 control points along the first axis of `control`."""
  weights = np.array([math.comb(5, k) * (1.0 - s) ** (5 - k) * s**k for k in range(6)])
  return weights @ control


def _cooked(turbidity: float, albedo: float, elevation: float) -> tuple[np.ndarray, np.ndarray]:
  """((3, 9) distribution coefficients, (3,) zenith radiances) of the model at a solar `elevation`
  [rad], bilinear in albedo and turbidity (`ArHosekSkyModel_CookConfiguration`)."""
  coeffs, radiance = _dataset()
  s = (elevation / (0.5 * math.pi)) ** (1.0 / 3.0)
  t0 = int(turbidity)
  rem = turbidity - t0
  cfg, rad = np.zeros((3, 9)), np.zeros(3)
  for t, wt in ((t0, 1.0 - rem), (t0 + 1, rem)):
    if wt == 0.0 or t > coeffs.shape[2]:
      continue
    for a, wa in ((0, 1.0 - albedo), (1, albedo)):
      cfg += wa * wt * np.stack([_bezier(coeffs[c, a, t - 1], s) for c in range(3)])
      rad += wa * wt * np.array([_bezier(radiance[c, a, t - 1], s) for c in range(3)])
  return cfg, rad


@functools.cache
def _sky_grid(
  height: int,
) -> tuple[
  int,
  np.ndarray[[int], np.dtype[np.float64]],
  np.ndarray[[int], np.dtype[np.float64]],
  np.ndarray[[int], np.dtype[np.float64]],
  np.ndarray[[int], np.dtype[np.float64]],
  np.ndarray[[int], np.dtype[np.float64]],
  np.ndarray[[int], np.dtype[np.float64]],
  np.ndarray[[int], np.dtype[np.float64]],
]:
  """Precomputed 1D zenith / azimuth trig tables and per-row solid angles for a (height, 2 height)
  equirectangular sky map (upper hemisphere rows only for the sky evaluation)."""
  width = 2 * height
  theta = (np.arange(height).astype(np.float64) + 0.5) / height * math.pi
  ct = np.cos(theta)
  up_rows = int(np.asarray(ct > 0.0, dtype=np.int64).sum())
  ct_u = np.ascontiguousarray(ct[:up_rows])
  st_u = np.ascontiguousarray(np.sin(theta[:up_rows]))
  sqrt_ct_u = np.ascontiguousarray(np.sqrt(ct_u))
  phi = (0.5 - (np.arange(width).astype(np.float64) + 0.5) / width) * (2.0 * math.pi)
  cp = np.ascontiguousarray(np.cos(phi))
  sp = np.ascontiguousarray(np.sin(phi))
  row_omega = np.ascontiguousarray(np.sin(theta) * (2.0 * math.pi / width) * (math.pi / height))
  row_weight = np.ascontiguousarray(row_omega[:up_rows] * ct_u)
  return up_rows, ct_u, st_u, sqrt_ct_u, cp, sp, row_omega, row_weight


def _sky_upper(
  cfg: np.ndarray,
  zenith: np.ndarray,
  ct_u: np.ndarray,
  st_u: np.ndarray,
  sqrt_ct_u: np.ndarray,
  cp: np.ndarray,
  sp: np.ndarray,
  sun: np.ndarray,
) -> np.ndarray[[int, int, 3], np.dtype[np.float32]]:
  """Fast vectorized Hosek-Wilkie upper-hemisphere sky radiance [nits], hoisting 1D zenith terms
  and reusing contiguous scratch buffers per channel."""
  c = cfg.T  # (9, 3)
  scale = zenith * LUMINOUS_EFFICACY
  # 1D row-only terms: (up_rows, 3), evaluated on H/2 rows instead of H * W * 3 pixels.
  first = (1.0 + c[0] * np.exp(c[1] / (ct_u[:, None] + 0.01))) * scale
  row_base = c[2] + c[7] * sqrt_ct_u[:, None]
  # 2D cos_gamma: (up_rows, width) via separable 1D outer product (no (H, W, 3) directions array).
  az_dot = sun[0] * cp + sun[1] * sp
  cg = st_u[:, None] * az_dot[None, :]
  cg += ct_u[:, None] * sun[2]
  cg = np.clip(cg, -1.0, 1.0)
  gamma = np.arccos(cg)
  cg2 = cg * cg
  one_p_cg2 = 1.0 + cg2

  out = np.empty((len(ct_u), len(cp), 3), dtype=np.float32)
  buf = np.empty_like(cg)
  acc = np.empty_like(cg)
  for ch in range(3):
    # Mie term: (1 + cg^2) / (1 + c8^2 - 2 c8 cg)^1.5 using x * sqrt(x) instead of pow(..., 1.5).
    c8 = float(c[8, ch])
    np.multiply(cg, -2.0 * c8, out=buf)
    buf += 1.0 + c8 * c8
    np.sqrt(buf, out=acc)
    buf *= acc
    np.divide(one_p_cg2, buf, out=acc)
    acc *= float(c[6, ch])
    # Exponential circumsolar term.
    np.multiply(gamma, float(c[4, ch]), out=buf)
    np.exp(buf, out=buf)
    buf *= float(c[3, ch])
    acc += buf
    # Quadratic + row baseline terms.
    np.multiply(cg2, float(c[5, ch]), out=buf)
    acc += buf
    acc += row_base[:, ch : ch + 1]
    acc *= first[:, ch : ch + 1]
    out[:, :, ch] = acc
  return out


def _disc_patch(
  sun: np.ndarray,
  elevation: float,
  azimuth: float,
  height: int,
  up_rows: int,
  row_omega: np.ndarray,
) -> tuple[slice, np.ndarray, np.ndarray]:
  """O(1) bounding patch (row slice, wrapped column indices, (nr, nc) coverage) of the sun disc."""
  width = 2 * height
  cos_sun = math.cos(SUN_RADIUS)
  reach = SUN_RADIUS + 2.0 * math.pi / height
  theta_s = 0.5 * math.pi - math.radians(elevation)
  r0 = max(0, math.floor((theta_s - reach) / math.pi * height))
  r1 = min(height, math.ceil((theta_s + reach) / math.pi * height) + 1)
  sin_min = math.sin(max(0.0, theta_s - reach))
  if theta_s - reach <= 0.0 or theta_s + reach >= math.pi or sin_min < 1.0e-3:
    cols_idx = np.arange(width)
  else:
    dphi = math.asin(min(1.0, math.sin(reach) / sin_min))
    az_norm = (math.radians(azimuth) + math.pi) % (2.0 * math.pi) - math.pi
    xc = (0.5 - az_norm / (2.0 * math.pi)) * width
    dx = dphi / (2.0 * math.pi) * width + 1.0
    c0 = math.floor(xc - dx)
    c1 = math.ceil(xc + dx) + 1
    cols_idx = (c0 + np.arange(c1 - c0)) % width
  n = DISC_SUPERSAMPLES
  sub = (np.arange(n).astype(np.float64) + 0.5) / n
  ys = (r0 + np.arange(r1 - r0).astype(np.float64)[:, None] + sub[None]).reshape(-1)
  xs = (cols_idx.astype(np.float64)[:, None] + sub[None]).reshape(-1)
  theta = ys / height * math.pi
  phi = (0.5 - xs / width) * (2.0 * math.pi)
  st = np.sin(theta)[:, None]
  dot = st * (sun[0] * np.cos(phi)[None] + sun[1] * np.sin(phi)[None]) + np.cos(theta)[:, None] * sun[2]
  coverage = (dot >= cos_sun).astype(np.float64).reshape(r1 - r0, n, len(cols_idx), n).mean(axis=(1, 3))
  if not coverage.any():
    th_c = (r0 + np.arange(r1 - r0).astype(np.float64) + 0.5) / height * math.pi
    ph_c = (0.5 - (cols_idx.astype(np.float64) + 0.5) / width) * (2.0 * math.pi)
    dot_c = np.sin(th_c)[:, None] * (sun[0] * np.cos(ph_c)[None] + sun[1] * np.sin(ph_c)[None]) + np.cos(th_c)[:, None] * sun[2]
    coverage[np.unravel_index(np.argmax(dot_c), coverage.shape)] = 1.0
  omega_w = row_omega[r0:r1, None]
  coverage *= 2.0 * math.pi * (1.0 - cos_sun) / float((coverage * omega_w).sum())
  up_w = ((r0 + np.arange(r1 - r0)) < up_rows)[:, None]
  return slice(r0, r1), cols_idx, np.where(up_w, coverage, 0.0)


def sun_direction(elevation: float, azimuth: float) -> np.ndarray:
  """The unit direction towards the sun [map frame, +z up] at `elevation` above the horizon and
  `azimuth` counter-clockwise from +x [degrees]."""
  e, a = math.radians(elevation), math.radians(azimuth)
  return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def sun_radiance(elevation: float, turbidity: float) -> np.ndarray:
  """(3,) the sun disc's linear Rec.709 radiance [nits] seen from the ground (module doc)."""
  zenith = 90.0 - elevation
  airmass = 1.0 / (math.cos(math.radians(zenith)) + 0.50572 * (96.07995 - zenith) ** -1.6364)
  beta = 0.04608 * turbidity - 0.04586
  um = np.asarray(CHANNEL_UM)
  depth = 0.008735 * um**-4.08 + beta * um**-ANGSTROM_ALPHA
  solid_angle = 2.0 * math.pi * (1.0 - math.cos(SUN_RADIUS))
  color = np.asarray(blackbody_rgb(SUN_KELVIN), np.float64)
  color /= float(color @ np.asarray(REC709_Y))
  return SOLAR_ILLUMINANCE / solid_angle * color * np.exp(-airmass * depth)


def sun_sky(
  elevation: float,
  azimuth: float = 0.0,
  *,
  turbidity: float = 3.0,
  ground_albedo: float = 0.3,
  height: int = 512,
) -> np.ndarray[[int, int, 3], np.dtype[np.float32]]:
  """A clear sky with its sun as a (height, 2 height, 3) equirectangular linear Rec.709 radiance
  map [nits] (module doc; +z up, row 0 the zenith, the centre column along +x).

  Args:
    elevation: the sun's elevation above the horizon [degrees], in [0, 90].
    azimuth: its azimuth counter-clockwise from +x [degrees].
    turbidity: the atmosphere's turbidity, in [1, 10] (2: very clear, 3: clear, 6: hazy).
    ground_albedo: the ground's albedo, in [0, 1] (the sky's lower light and the map's ground).
    height: the map's rows (at least 32).

  Raises:
    ValueError: for an argument outside its range.
  """
  if not 0.0 <= elevation <= 90.0:
    raise ValueError(f"sun_sky: elevation must be in [0, 90] degrees, got {elevation}")
  if not TURBIDITY_RANGE[0] <= turbidity <= TURBIDITY_RANGE[1]:
    raise ValueError(f"sun_sky: turbidity must be in [1, 10], got {turbidity}")
  if not 0.0 <= ground_albedo <= 1.0:
    raise ValueError(f"sun_sky: ground_albedo must be in [0, 1], got {ground_albedo}")
  if height < 32 or not math.isfinite(azimuth):
    raise ValueError(f"sun_sky: height must be >= 32 and azimuth finite, got {height}, {azimuth}")
  up_rows, ct_u, st_u, sqrt_ct_u, cp, sp, row_omega, row_weight = _sky_grid(height)
  sun = sun_direction(elevation, azimuth)
  cfg, zenith = _cooked(turbidity, ground_albedo, math.radians(elevation))
  image = np.empty((height, 2 * height, 3), dtype=np.float32)
  upper = _sky_upper(cfg, zenith, ct_u, st_u, sqrt_ct_u, cp, sp, sun)
  image[:up_rows] = upper
  # The ground: Lambertian under the sky's and the sun's horizontal illuminance.
  sun_rgb = sun_radiance(elevation, turbidity)
  e_sky = (upper.astype(np.float64).sum(axis=1) * row_weight[:, None]).sum(axis=0)
  e_sun = sun_rgb * (2.0 * math.pi * (1.0 - math.cos(SUN_RADIUS))) * math.sin(math.radians(elevation))
  image[up_rows:] = (ground_albedo * (e_sky + e_sun) / math.pi).astype(np.float32)
  rows_sl, cols_idx, coverage = _disc_patch(sun, elevation, azimuth, height, up_rows, row_omega)
  patch = image[rows_sl, cols_idx].astype(np.float64) + coverage[..., None] * sun_rgb
  image[rows_sl, cols_idx] = patch.astype(np.float32)
  return image
