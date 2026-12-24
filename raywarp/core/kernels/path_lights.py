"""Solid-angle light proposals and their reverse densities for the path queue."""

from __future__ import annotations

import math

import warp as wp

from raywarp._base.types import RayVisibility
from raywarp.core.kernels import path_world, transport
from raywarp.core.kernels.abi.tables import batched
from raywarp.core.shade.lights import area, bvh, punctual, visible
from raywarp.core.shade.materials.brdf import orthonormal_basis


@wp.struct
class LightSample:
  row: int
  direction: wp.vec3
  distance: float
  radiance: wp.vec3
  pdf: float
  delta: bool
  casts_shadow: bool


@wp.func
def linked(lights: punctual.Lights, row: int, receiver: int) -> bool:
  return row < 0 or lights.extras.shape[0] == 0 or bvh.light_linked(lights.extras[0], row, receiver)


@wp.func
def visible_to(lights: punctual.Lights, masks: wp.array2d[int], world: int, row: int, ray: int) -> bool:
  if row < 0:
    return True
  if row < masks.shape[1]:
    return (batched(masks, world, row) & ray) != 0
  if ray == wp.static(int(RayVisibility.CAMERA)):
    return visible.listed(lights.visible, lights.nvisible, row)
  return True


@wp.func
def closest(
  lights: punctual.Lights,
  masks: wp.array2d[int],
  world: int,
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  ray: int,
  last: int,
  receiver: int,
) -> tuple[wp.vec4, int]:
  """Camera visibility is independent of whether a finite emitter participates in MIS."""
  best = max_dist
  row = int(-1)
  value = wp.vec3(0.0)
  for li in range(lights.nlight):
    if li == last or not visible_to(lights, masks, world, li, ray):
      continue
    if ray != wp.static(int(RayVisibility.CAMERA)) and not linked(lights, li, receiver):
      continue
    light = punctual.fetch(lights, world, li)
    if not light.active or light.shape == wp.static(area.SHAPE_NONE):
      continue
    distance = visible._distance(light, light.shape, origin, direction)
    if distance > 0.0 and distance < best:
      best = distance
      row = li
      value = transport.area_emitted(lights, light, area.area_of(light), origin, origin + direction * distance, direction)
  return wp.vec4(value[0], value[1], value[2], best), row


@wp.func
def selection_pdf(lights: punctual.Lights) -> float:
  # One slot for the world. A black world or a disabled analytic row is a null proposal.
  return 1.0 / float(lights.nlight + 1)


@wp.func
def cone(axis: wp.vec3, one_minus_cos: float, u: wp.vec2) -> wp.vec3:
  tang, bitang = orthonormal_basis(axis)
  delta = one_minus_cos * u[0]
  sin_theta = wp.sqrt(wp.max(0.0, delta * (2.0 - delta)))
  phi = 2.0 * wp.pi * u[1]
  return axis * (1.0 - delta) + (tang * wp.cos(phi) + bitang * wp.sin(phi)) * sin_theta


@wp.func
def sun_size(light: punctual.Light) -> float:
  s = wp.sin(0.5 * light.radius)
  return 2.0 * s * s


@wp.func
def sun_eval(light: punctual.Light, direction: wp.vec3) -> tuple[wp.vec3, float]:
  extent = sun_size(light)
  q = direction + light.dir
  if extent <= 0.0 or wp.length_sq(q) > 2.0 * extent:
    return wp.vec3(0.0), 0.0
  # The fork's distant table stores irradiance. Divide by the projected cone integral.
  radiance = light.color_intensity / (wp.pi * extent * (2.0 - extent))
  return radiance, 1.0 / (2.0 * wp.pi * extent)


@wp.func
def sample(
  lights: punctual.Lights,
  world_pdf: path_world.Distribution,
  world: int,
  point: wp.vec3,
  receiver: int,
  select: float,
  u: wp.vec2,
) -> LightSample:
  s = LightSample()
  s.row = wp.min(int(select * float(lights.nlight + 1)), lights.nlight) - 1
  s.casts_shadow = True
  s.distance = wp.static(math.inf)
  p = selection_pdf(lights)
  if s.row < 0:
    s.direction = path_world.sample(world_pdf, u)
    s.pdf = p * path_world.density(world_pdf, s.direction)
    return s
  light = punctual.fetch(lights, world, s.row)
  if not light.active or not linked(lights, s.row, receiver):
    return s
  s.casts_shadow = light.cast_shadow
  if light.type == wp.static(punctual.LIGHT_DIRECTIONAL):
    if light.radius > 0.0:
      s.direction = cone(-light.dir, sun_size(light), u)
      value, density = sun_eval(light, s.direction)
      s.radiance = value
      s.pdf = density * p
    else:
      s.delta = True
      s.direction = -light.dir
      s.radiance = light.color_intensity
      s.pdf = p
    return s
  if light.shape != wp.static(area.SHAPE_NONE):
    a = area.area_of(light)
    y = wp.vec3(0.0)
    pdf = float(0.0)
    if light.shape == wp.static(area.SHAPE_SPHERE) and wp.length_sq(point - light.pos) <= light.radius * light.radius:
      s.direction = cone(wp.vec3(0.0, 0.0, 1.0), 2.0, u)
      s.distance = visible._sphere_distance(light, point, s.direction)
      y = point + s.direction * s.distance
      pdf = 1.0 / (4.0 * wp.pi)
    else:
      y, pdf = transport.sample_area(a, point, u)
      v = y - point
      s.distance = wp.length(v)
      if s.distance <= 0.0:
        return s
      s.direction = v / s.distance
    s.pdf = p * pdf
    s.radiance = transport.area_emitted(lights, light, a, point, y, s.direction)
    return s
  d, distance, value = transport.punctual_radiance(lights, light, point)
  s.direction = d
  s.distance = distance
  s.radiance = value
  s.pdf = p
  s.delta = True
  return s


@wp.func
def finite_pdf(lights: punctual.Lights, light: punctual.Light, point: wp.vec3, d: wp.vec3) -> float:
  if light.shape == wp.static(area.SHAPE_NONE):
    return 0.0
  if light.shape == wp.static(area.SHAPE_SPHERE) and wp.length_sq(point - light.pos) <= light.radius * light.radius:
    return selection_pdf(lights) / (4.0 * wp.pi)
  return selection_pdf(lights) * transport.area_density(area.area_of(light), point, d)
