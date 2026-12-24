"""What a camera ray that leaves the scene sees: the environment map, or the background color.

`make_background` builds the miss shading of the camera rays (which may see a separate
background map). A sun cut out of the lighting map as a light
(`core.pipeline.gpu_scene.gpu_scene.EnvSuns`) is drawn back over it as its disc (`sun_disc`): the
map holds only the refill there. Reflections need no disc: the sun light's specular term is its
reflection (`lights.evaluators.source_widening`: a mirror shows the disc's size and radiance), and
their misses read the split-sum environment.
"""

from __future__ import annotations

from collections.abc import Callable

import warp as wp

from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.structs import EnvFields, EnvironmentArrays, Params, ParamsFields, env_lookup
from raywarp.core.kernels.abi.tables import batched1d, exposure_at
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.kernels.surface import env_lod, env_radiance, world_env_radiance
from raywarp.core.shade.environment import envmap
from raywarp.core.shade.lights.pack import MAX_ENV_LOBES
from raywarp.scene.model.shader_graph import RAY_CAMERA, RAY_GLOSSY, RAY_REFLECTION

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# background -> radiance of a ray leaving the scene (`make_background`).
type Background = Callable[[EnvironmentArrays, Params, int, wp.vec3, float, bool], wp.vec3]


@wp.func
@device_generic
def sun_disc[E: EnvFields](
  # Model:
  env: E,
  # In:
  worldid: int,
  direction: wp.vec3,
  spread: float,
) -> wp.vec3:
  """The radiance of the world's map's extracted sun/lobe discs along `direction` (up to
  `MAX_ENV_LOBES` slots per map; zero outside them), turned by the world's yaw and scaled by its
  intensity; each edge blended over the ray cone `spread` (no stair-stepped rim)."""
  e, yaw, _scale = env_lookup(env, worldid)
  base = e * wp.static(MAX_ENV_LOBES)
  total = wp.vec3(0.0)
  intensity = batched1d(env.env_intensity, worldid)
  inv_spread = 1.0 / wp.max(spread, 1.0e-6)
  for k in range(wp.static(MAX_ENV_LOBES)):
    slot = base + k
    if slot >= env.env_sun.shape[0]:
      break
    row = env.env_sun[slot]
    if row[3] <= 0.0:
      break
    toward = envmap.rotate_yaw(wp.vec3(row[0], row[1], row[2]), yaw)
    angle = 2.0 * wp.asin(wp.min(0.5 * wp.length(direction - toward), 1.0))  # exact near 0
    cover = wp.clamp(0.5 + (row[3] - angle) * inv_spread, 0.0, 1.0)
    if cover > 0.0:
      total += env.env_sun_radiance[slot] * (cover * intensity)
  return total


@specialize
def make_world_radiance(f: Features):
  """World radiance at a direction and a Light Path mask (zero for direct emitter evaluation)."""
  env_background = f.env_background
  on = toggles.on(f)

  @wp.func
  @device_generic
  def radiance[E: EnvFields, P: ParamsFields](
    env: E, p: P, worldid: int, direction: wp.vec3, spread: float, ray_kind: int,
  ) -> wp.vec3:
    if wp.static(env_background):
      if on(p.rt.flags, wp.static(toggles.ENV_BACKGROUND)):
        if env.world_ray_maps.shape[0] > 0:
          return world_env_radiance(env, worldid, direction, spread, ray_kind)
        if (ray_kind & wp.static(RAY_CAMERA)) != 0 and p.background_map >= 0:
          yaw = batched1d(env.env_yaw, worldid)
          bg_rad = env.env_radiance[p.background_map]
          return envmap.sample_radiance(bg_rad, direction, yaw, env_lod(bg_rad, spread)) * p.background_scale
        return env_radiance(env, p, worldid, direction, spread) + sun_disc(env, worldid, direction, spread)
    return env.background / exposure_at(env.exposure, worldid)

  return radiance


@specialize
def make_background(f: Features):
  """Miss shading for paths that only distinguish a camera ray from a glossy reflection."""
  radiance = make_world_radiance(f)

  @wp.func
  @device_generic
  def background[E: EnvFields, P: ParamsFields](
    env: E, p: P, worldid: int, direction: wp.vec3, spread: float, seen: bool,
  ) -> wp.vec3:
    kind = wp.where(seen, wp.static(RAY_CAMERA), wp.static(RAY_GLOSSY | RAY_REFLECTION))
    return radiance(env, p, worldid, direction, spread, kind)

  return background
