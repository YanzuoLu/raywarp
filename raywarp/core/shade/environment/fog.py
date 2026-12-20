"""Distance fog, uniform haze and exponential height fog (`settings.Atmosphere`, `Features.fog`):
far surfaces fade to the fog color.

The camera or reflection ray's radiance L seen through the fog is L T + (1 - T) C, with the
transmittance T MuJoCo's linear fog between `start` and `end` (1 - linear(d)) times Beer-Lambert
haze exp(-tau) (`fog_amount` for uniform haze, `height_fog_amount` for analytic height-integral
optical depth along a ray segment `(origin, direction, dist)`), and C the world's fog color
(display-relative: divided by the effective exposure `fog_exposure`, tracking auto-exposure once
metered as well as the camera lens's compensation); a ray that misses runs MuJoCo's MAXVAL far
(yielding finite optical depth for upward rays in exponential height fog). Fused into the blend
per camera sample after layers are composited and into reflection hits; every value is per world
(`EnvironmentArrays.fog_color`, `fog_range`), so randomising them never recompiles.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import warp as wp

from raywarp._base.types import MAXVAL as MJ_MAXVAL
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.structs import EnvironmentArrays
from raywarp.core.kernels.abi.tables import batched1d, exposure_at
from raywarp.core.kernels.generic import specialize

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Exponent clamp for height-fog integrals (exp(80) ~ 5.5e34 < float32 max; exp(-88) = 0).
_MAX_EXPONENT: Final = 80.0
_MAX_TAU: Final = 88.0
_SMALL_U: Final = 1.0e-4


@wp.func
def fog_exposure(
  # Model:
  env: EnvironmentArrays,
  # In:
  worldid: int,
  exposure: float,
) -> float:
  """Effective exposure for the display-relative fog color: under auto-exposure (once camera 0
  has metered the world, `EnvironmentArrays.view_exposure` > 0), scales `view_exposure` by the
  camera's lens exposure ratio so the fog color keeps its target display brightness; under manual
  exposure or before the first metered frame, returns `exposure` unchanged."""
  n = env.view_exposure.shape[0]
  if n > 0:
    metered = env.view_exposure[worldid % n]
    if metered > 0.0:
      manual = exposure_at(env.exposure, worldid)
      if manual > 0.0:
        return metered * (exposure / manual)
  return exposure


@wp.func
def fog_amount(
  # In:
  fog_range: wp.vec3,
  dist: float,
) -> float:
  """Fraction of the fog color seen through `dist` of air; `fog_range` (start, end, haze)."""
  d = wp.max(dist, 0.0)
  haze = wp.max(fog_range[2], 0.0)
  start = fog_range[0]
  end = fog_range[1]
  linear = float(0.0)
  if end > start:
    linear = wp.clamp((d - start) / (end - start), 0.0, 1.0)
  return 1.0 - (1.0 - linear) * wp.exp(-haze * d)


@wp.func
def height_fog_optical_depth(
  # In:
  haze: float,
  height_falloff: float,
  base_height: float,
  origin_z: float,
  dir_z: float,
  dist: float,
) -> float:
  """Analytic optical depth integral `int_0^dist haze * exp(-height_falloff * (z(s) - base)) ds`
  for z(s) = origin_z + s * dir_z (+z up). Reduces identically to `haze * dist` when
  `height_falloff == 0.0`; stays finite and smooth for horizontal rays (Taylor series) and
  upward sky rays (`dist = MAXVAL`)."""
  if haze <= 0.0 or dist <= 0.0:
    return 0.0
  if height_falloff <= 0.0:
    return haze * dist
  a = -height_falloff * (origin_z - base_height)
  kd = height_falloff * dir_z
  u = kd * dist
  if wp.abs(u) < wp.static(_SMALL_U):
    if a > wp.static(_MAX_EXPONENT):
      return wp.static(_MAX_TAU)
    if a < wp.static(-_MAX_EXPONENT):
      return 0.0
    factor = 1.0 - 0.5 * u + u * u * (1.0 / 6.0) - u * u * u * (1.0 / 24.0)
    return wp.clamp(haze * wp.exp(a) * dist * factor, 0.0, wp.static(_MAX_TAU))
  b = a - u
  if (dir_z < 0.0 and b > wp.static(_MAX_EXPONENT)) or (dir_z > 0.0 and a > wp.static(_MAX_EXPONENT)):
    return wp.static(_MAX_TAU)
  ea = wp.where(a < wp.static(-_MAX_EXPONENT), 0.0, wp.exp(wp.min(a, wp.static(_MAX_EXPONENT))))
  eb = wp.where(b < wp.static(-_MAX_EXPONENT), 0.0, wp.exp(wp.min(b, wp.static(_MAX_EXPONENT))))
  return wp.clamp((haze / kd) * (ea - eb), 0.0, wp.static(_MAX_TAU))


@wp.func
def height_fog_amount(
  # In:
  fog_range: wp.vec3,
  height_falloff: float,
  base_height: float,
  origin: wp.vec3,
  direction: wp.vec3,
  dist: float,
) -> float:
  """Fraction of the fog color seen along ray `(origin, direction)` over `dist`: linear fog
  times analytic exponential height-fog transmittance (bit-identical to `fog_amount` when
  `height_falloff == 0.0`)."""
  if height_falloff <= 0.0:
    return fog_amount(fog_range, dist)
  start = fog_range[0]
  end = fog_range[1]
  linear = float(0.0)
  if end > start:
    linear = wp.clamp((dist - start) / (end - start), 0.0, 1.0)
  tau = height_fog_optical_depth(fog_range[2], height_falloff, base_height, origin[2], direction[2], dist)
  return 1.0 - (1.0 - linear) * wp.exp(-tau)


@specialize
def make_apply_fog(setting: Callable[[int, int, int], bool]):
  """apply_fog(env, worldid, radiance, origin, direction, instance_id, dist, exposure): `radiance`
  of a ray `(origin, direction)` whose hit is `instance_id` at `dist` (-1: a miss, as far as
  MuJoCo's MAXVAL) seen through the world's linear + exponential (uniform or height) fog, at the
  pixel's `exposure` (world x camera lens; auto-exposure tracked via `fog_exposure`). A tier build
  compiles the fog in and reads it at run time (`setting`, the build's `toggles.setting_on`,
  `toggles.FOG`: the radiance as it is off)."""

  @wp.func
  def apply_fog(
    # Model:
    env: EnvironmentArrays,
    # In:
    worldid: int,
    radiance: wp.vec3,
    origin: wp.vec3,
    direction: wp.vec3,
    instance_id: int,
    dist: float,
    exposure: float,
  ) -> wp.vec3:
    """The ray's radiance through the fog (see the module doc)."""
    if not setting(env.params.rt.flags, env.bits2, wp.static(toggles.FOG)):
      return radiance
    d = dist
    if instance_id == -1:
      d = float(MJ_MAXVAL)
    t = 1.0 - height_fog_amount(
      batched1d(env.fog_range, worldid),
      env.params.fog_height_falloff,
      env.params.fog_base_height,
      origin,
      direction,
      d,
    )
    fog = batched1d(env.fog_color, worldid) / fog_exposure(env, worldid, exposure)
    return radiance * t + fog * (1.0 - t)

  return apply_fog
