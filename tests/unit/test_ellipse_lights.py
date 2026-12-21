"""Elliptic disk lights (a DISK of semi-axes `radius` along local X and `radius_y` along local Y,
`Light.ellipse`): the record and its table, the upload's area pi a b and power, the photometric
helpers, and the area form's geometry (LTC form factor, sampling, extreme points, horizon support,
hit test, bounds) on the CPU against `fixtures.area_integrals` and brute force. A circle (a = b)
is the old disk: same table columns, same power, same packed radiance bit for bit."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import warp as wp
from fixtures.area_integrals import ellipse_form_factor, on_axis_irradiance

import raywarp as rw
from raywarp._base.types import LightShape
from raywarp.core.pipeline.upload import lights as host_lights
from raywarp.core.shade.lights import area, pack, punctual, visible
from raywarp.core.shade.lights.ltc import Frame
from raywarp.core.shade.materials import texture
from raywarp.scene.lighting import photometry
from raywarp.scene.lighting.blackbody import blackbody_rgb
from raywarp.scene.model.lights import Light, Lights
from raywarp.scene.model.types import LightKind

DOWN = (0.0, 0.0, -1.0)


def _tables(*lights: Light) -> dict[str, np.ndarray]:
  host_table = Lights.from_records(list(lights), bodies=[-1] * len(lights))
  slots, _ = host_lights.light_arrays(host_lights.derive_lights(host_table))
  return {k: v[0] for k, v in slots.items()}


# The record ---------------------------------------------------------------------------------------


def test_ellipse_frame_and_semi_axes():
  """X along the axis made perpendicular to the direction, -Z the direction, right-handed; the
  semi-axes in radius / radius_y; a circle's radius_y is its radius in the table."""
  light = Light.ellipse((1.0, 2.0, 3.0), (0.0, 0.0, -2.0), (1.0, 1.0, 0.5), 0.8, 0.2)
  x, y, z = (np.asarray(light.xform[:, k], np.float64) for k in range(3))
  np.testing.assert_allclose(x, np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0), atol=1e-12)
  np.testing.assert_allclose(-z, [0.0, 0.0, -1.0], atol=1e-12)
  np.testing.assert_allclose(np.cross(x, y), z, atol=1e-12)
  np.testing.assert_allclose(light.xform[:, 3], [1.0, 2.0, 3.0])
  assert (light.kind, light.radius, light.radius_y, light.intensity) == (LightKind.DISK, 0.8, 0.2, 1.0)
  table = Lights.from_records([light, Light.disk((0, 0, 1), DOWN, 0.3)], bodies=[-1, -1])
  np.testing.assert_array_equal(table.radius, [0.8, 0.3])
  np.testing.assert_array_equal(table.radius_y, [0.2, 0.3])


@pytest.mark.parametrize(
  ("args", "kw", "match"),
  [
    (((0, 0, 1), DOWN, (1, 0, 0), 0.5, 0.2), {"intensity": 1.0, "power": 10.0}, "not both"),
    (((0, 0, 1), DOWN, (1, 0, 0), 0.0, 0.2), {}, "semi-axis a"),
    (((0, 0, 1), DOWN, (1, 0, 0), 0.5, -0.2), {}, "semi-axis b"),
    (((0, 0, 1), DOWN, (1, 0, 0), 0.5, math.nan), {}, "semi-axis b"),
    (((0, 0, 1), DOWN, (1, 0, 0), math.inf, 0.2), {}, "semi-axis a"),
    (((0, 0, 1), DOWN, (0, 0, 3), 0.5, 0.2), {}, "parallel"),
    (((0, 0, 1), DOWN, (math.nan, 0, 0), 0.5, 0.2), {}, "finite"),
    (((0, 0, 1), (0, 0, 0), (1, 0, 0), 0.5, 0.2), {}, "direction"),
  ],
)
def test_ellipse_rejects_bad_axes(args, kw, match):
  with pytest.raises(ValueError, match=match):
    Light.ellipse(*args, **kw)


def test_builder_rejects_a_disk_with_one_semi_axis():
  b = rw.SceneBuilder()
  with pytest.raises(ValueError, match="semi-axes"):
    b.add_light(Light(kind=LightKind.DISK, radius=0.5, radius_y=0.0))
  b.add_light(Light(kind=LightKind.DISK, radius=0.0))  # no surface at all: a cosine point light


# Upload and photometry ----------------------------------------------------------------------------


def test_area_power_and_packed_size():
  """cd = L pi a b whatever the orientation; the area form's size slot holds the semi-axes, the
  punctual radius stays a; normalize divides by pi a b."""
  lights = [
    Light.ellipse((0, 0, 1), DOWN, (1, 0, 0), 0.8, 0.2, intensity=3.0),
    Light.ellipse((0, 0, 1), DOWN, (0, 1, 0), 0.2, 0.8, intensity=3.0),
    Light.disk((0, 0, 1), DOWN, 0.4, intensity=3.0),
    dataclasses.replace(Light.ellipse((0, 0, 1), DOWN, (1, 0, 0), 0.8, 0.2, intensity=3.0), normalize=True),
  ]
  t = _tables(*lights)
  np.testing.assert_allclose(t["light.strength"], [3 * math.pi * 0.16, 3 * math.pi * 0.16, 3 * math.pi * 0.16, 3.0], rtol=1e-6)
  assert t["light.shape"].tolist() == [LightShape.DISK] * 4
  np.testing.assert_allclose(t["light.size"][:3], [[0.8, 0.2], [0.2, 0.8], [0.4, 0.4]])
  np.testing.assert_allclose(t["light.radius"][:3], [0.8, 0.2, 0.4])


def test_exposure_temperature_and_scale_apply_once():
  """The record's exposure and colour temperature scale the radiance once; `temperature` sets the
  record's own fields and leaves `color` alone; the semi-axes (world sizes) scale only the area."""
  warm = dataclasses.replace(Light.ellipse((0, 0, 1), DOWN, (1, 0, 0), 0.6, 0.3, intensity=2.0, temperature=3000.0), exposure=1.0)
  assert warm.enable_color_temperature and warm.color_temperature == 3000.0 and warm.color == (1.0, 1.0, 1.0)
  big = Light.ellipse((0, 0, 1), DOWN, (1, 0, 0), 1.2, 0.6, intensity=2.0)
  derived = host_lights.derive_lights(Lights.from_records([warm, big], bodies=[-1, -1]))
  np.testing.assert_allclose(derived.radiance[0], np.array(blackbody_rgb(3000.0)) * 4.0, rtol=1e-6)
  np.testing.assert_allclose(derived.radiance[1], [2.0, 2.0, 2.0])
  np.testing.assert_allclose(derived.intensity[1], 2.0 * math.pi * 0.72, rtol=1e-6)


@pytest.mark.parametrize(("a", "b"), [(0.3, 0.3), (0.8, 0.2), (0.2, 0.8)])
def test_flux_and_power(a, b):
  """Flux pi^2 a b L; `power` [lm] gives L = Phi / (pi^2 a b) (white), the same for the swapped
  and the rotated ellipse; a = b is the disk's."""
  light = Light.ellipse((0, 0, 1), DOWN, (1, 0, 0), a, b, intensity=2.0)
  assert photometry.luminous_flux(light) == pytest.approx(2.0 * math.pi**2 * a * b, rel=1e-4)
  for axis in ((1, 0, 0), (0, 1, 0)):
    lit = Light.ellipse((0, 0, 1), DOWN, axis, a, b, power=1000.0)
    assert lit.intensity == pytest.approx(1000.0 / (math.pi**2 * a * b), rel=1e-4)
    assert photometry.luminous_flux(lit) == pytest.approx(1000.0, rel=1e-6)
  if a == b:
    assert photometry.with_power(Light.disk((0, 0, 1), DOWN, a), 1000.0).intensity == pytest.approx(
      Light.ellipse((0, 0, 1), DOWN, (1, 0, 0), a, b, power=1000.0).intensity, rel=1e-12
    )


@pytest.mark.parametrize(("a", "b"), [(0.5, 0.5), (0.8, 0.2), (1.2, 0.3)])
@pytest.mark.parametrize("distance", [0.1, 1.0, 5.0])
def test_illuminance_on_axis_is_exact(a, b, distance):
  """I / sqrt((a^2 + d^2) (b^2 + d^2)): the closed form of the ellipse's on-axis form factor."""
  light = Light.ellipse((0, 0, 1), DOWN, (1, 0, 0), a, b)
  solved = photometry.with_illuminance(light, 250.0, distance)
  assert solved.intensity * on_axis_irradiance(a, b, distance) == pytest.approx(250.0, rel=1e-6)


# The area form on the CPU -------------------------------------------------------------------------


def _area_light(center, normal, axis_x, a, b) -> area.AreaLight:
  light = area.AreaLight()
  light.shape = area.SHAPE_DISK
  light.center = wp.vec3(*center)
  light.normal = wp.vec3(*normal)
  light.axis_x = wp.vec3(*axis_x)
  light.axis_y = wp.vec3(*np.cross(normal, axis_x))
  light.half = wp.vec2(a, b)
  light.radius = a
  light.radiance = wp.vec3(1.0)
  return light


@wp.kernel
def _form_factor(light: area.AreaLight, points: wp.array[wp.vec3], normals: wp.array[wp.vec3], out: wp.array[float]):
  i = wp.tid()
  n = normals[i]
  t1, t2 = texture.orthonormal_basis(n)
  fr = Frame()
  fr.t1 = t1
  fr.t2 = t2
  fr.n = n
  out[i] = area.shape_integral(area.local_shape(light, points[i], fr), wp.identity(3, dtype=float))


def _ltc_and_reference(center, normal, axis_x, a, b, points, normals):
  light = _area_light(center, normal, axis_x, a, b)
  out = wp.zeros(len(points), dtype=float, device="cpu")
  args = [light, wp.array(points, dtype=wp.vec3, device="cpu"), wp.array(normals, dtype=wp.vec3, device="cpu"), out]
  wp.launch(_form_factor, dim=len(points), inputs=args, device="cpu")
  axis_y = np.cross(normal, axis_x)
  ref = [ellipse_form_factor(p, n, center, axis_x, axis_y, a, b, emit=normal, n=96) for p, n in zip(points, normals, strict=True)]
  return out.numpy().astype(np.float64), np.array(ref)


def _receivers(rng, count, spread, height):
  points = np.c_[rng.uniform(-spread, spread, (count, 2)), np.zeros(count)]
  tilt = rng.normal(size=(count, 3)) * np.array([0.3, 0.3, 0.0]) + np.array([0.0, 0.0, 1.0])
  normals = tilt / np.linalg.norm(tilt, axis=1, keepdims=True)
  above = np.array([_fully_above(p, n, height) for p, n in zip(points, normals, strict=True)])
  return points[above], normals[above]


def _fully_above(p, n, height) -> bool:
  return n @ (np.array([0.0, 0.0, height]) - p) > 1.3 * np.linalg.norm(n[:2])  # every point of a 1.2 m ellipse


@pytest.mark.parametrize(
  ("a", "b", "axis", "height"),
  [(0.3, 0.3, (1, 0, 0), 1.0), (0.8, 0.2, (1, 0, 0), 0.5), (0.8, 0.2, (0, 1, 0), 0.5), (1.2, 0.3, (1, 1, 0), 3.0)],
)
def test_ltc_diffuse_is_the_exact_form_factor(a, b, axis, height):
  """Receivers that see the whole ellipse (no horizon clip): the LTC diffuse term is its exact
  form factor (float32), near and far, along either axis and turned."""
  rng = np.random.default_rng(3)
  axis_x = np.asarray(axis, np.float64) / np.linalg.norm(axis)
  points, normals = _receivers(rng, 64, 1.5, height)
  got, ref = _ltc_and_reference((0.0, 0.0, height), (0.0, 0.0, -1.0), axis_x, a, b, points, normals)
  np.testing.assert_allclose(got, ref, rtol=2e-3)


def test_ltc_turns_with_the_ellipse():
  """A 4:1 ellipse turned 90 degrees lights the receivers transposed."""
  pts = np.array([[0.6, 0.1, 0.0], [0.1, 0.6, 0.0], [-0.3, 0.5, 0.0]])
  up = np.tile([0.0, 0.0, 1.0], (len(pts), 1))
  along_x, _ = _ltc_and_reference((0, 0, 0.4), (0, 0, -1), np.array([1.0, 0, 0]), 0.8, 0.2, pts, up)
  along_y, _ = _ltc_and_reference((0, 0, 0.4), (0, 0, -1), np.array([0, 1.0, 0]), 0.8, 0.2, pts[:, [1, 0, 2]], up)
  np.testing.assert_allclose(along_x, along_y, rtol=1e-5)


@pytest.mark.parametrize(("a", "b"), [(0.4, 0.2), (0.2, 0.4), (0.283, 0.283)])
@pytest.mark.parametrize("lift", [-0.1, 0.0, 0.1, 0.25])
def test_ltc_diffuse_across_the_horizon_is_the_visible_part(a, b, lift):
  """A vertical disk the floor's horizon cuts, its centre `lift` above the floor: the LTC diffuse
  term is the form factor of its part above the horizon, for a 2:1 ellipse standing,
  lying, and the circle of the same area."""
  rng = np.random.default_rng(2)
  points = np.c_[rng.uniform(0.05, 1.0, 64), rng.uniform(-0.6, 0.6, 64), np.zeros(64)]
  up = np.tile([0.0, 0.0, 1.0], (64, 1))
  got, ref = _ltc_and_reference((0.0, 0.0, lift), (1.0, 0.0, 0.0), np.array([0.0, 0.0, 1.0]), a, b, points, up)
  bright = ref > 1e-4
  rel = np.abs(got[bright] / ref[bright] - 1.0)
  assert rel.max() <= 0.02
  assert rel.mean() <= 0.01
  np.testing.assert_allclose(got[~bright], ref[~bright], atol=2e-6, rtol=0.0)


@wp.kernel
def _geometry(light: area.AreaLight, us: wp.array[wp.vec2], normals: wp.array[wp.vec3], samples: wp.array[wp.vec3],
              extremes: wp.array[wp.vec3], fallback: wp.array[wp.vec3], above: wp.array[int], bounds: wp.array[float]):
  i = wp.tid()
  samples[i] = area.sample_curved(light, wp.vec3(0.0, 0.0, -5.0), us[i])
  if i < 5:
    extremes[i] = area.shape_points(light, i)
  if i < normals.shape[0]:
    fallback[i] = area.horizon_fallback_point(light, normals[i])
    above[i] = int(area.above_horizon(light, light.center + normals[i] * 0.3, normals[i]))
  if i == 0:
    bounds[0] = area.bound_radius(light.shape, light.radius, light.half)


def test_sampling_extremes_support_and_bounds():
  """Samples uniform in the ellipse's area (second moments a^2 / 4, b^2 / 4); the four ends of its
  axes; the support point along a normal (brute force over its rim); the horizon test of a
  receiver 0.3 m along each normal from the centre (part of the ellipse is above its horizon iff
  the support distance exceeds 0.3 m); the bounding radius max(a, b)."""
  a, b = 0.8, 0.2
  axis_x = np.array([math.cos(0.3), math.sin(0.3), 0.0])
  light = _area_light((0.1, 0.2, 1.0), (0.0, 0.0, -1.0), axis_x, a, b)
  axis_y = np.cross([0.0, 0.0, -1.0], axis_x)
  rng = np.random.default_rng(5)
  us = rng.random((20000, 2)).astype(np.float32)
  normals = rng.normal(size=(64, 3))
  normals /= np.linalg.norm(normals, axis=1, keepdims=True)
  outs = [wp.zeros(n, dtype=d, device="cpu") for n, d in ((len(us), wp.vec3), (5, wp.vec3), (64, wp.vec3), (64, int), (1, float))]
  wp.launch(_geometry, dim=len(us), inputs=[light, wp.array(us, dtype=wp.vec2, device="cpu"), wp.array(normals, dtype=wp.vec3, device="cpu"), *outs], device="cpu")
  samples, extremes, fallback, above, bounds = (o.numpy() for o in outs)
  local = (samples - np.array([0.1, 0.2, 1.0])) @ np.stack([axis_x, axis_y], axis=1)
  assert np.all((local[:, 0] / a) ** 2 + (local[:, 1] / b) ** 2 <= 1.0 + 1e-5)
  np.testing.assert_allclose((local**2).mean(axis=0), [a * a / 4, b * b / 4], rtol=0.03)
  centre = np.array([0.1, 0.2, 1.0])
  np.testing.assert_allclose(extremes, [centre, centre + a * axis_x, centre - a * axis_x, centre + b * axis_y, centre - b * axis_y], atol=1e-6)
  t = np.linspace(0, 2 * math.pi, 20001)
  rim = centre + a * np.cos(t)[:, None] * axis_x + b * np.sin(t)[:, None] * axis_y
  best = rim[np.argmax(rim @ normals.T, axis=0)]
  np.testing.assert_allclose(fallback, best, atol=2e-4)
  support = (best - centre) @ normals.T
  np.testing.assert_array_equal(above.astype(bool), np.diag(support) > 0.3)
  assert bounds[0] == pytest.approx(max(a, b))


def test_circle_radiance_is_the_old_disk_s_bit_for_bit():
  """The packed radiance of a circle (a = b = r) is the old disk's color x I / (r r pi); an
  ellipse's is I / (pi a b)."""

  @wp.kernel
  def _radiance(out: wp.array[wp.vec3]):
    r = float(0.37)
    out[0] = pack.area_radiance(area.SHAPE_DISK, r, wp.vec2(r, r), wp.vec3(1.0), 2.5)
    out[1] = wp.vec3(1.0) * (2.5 / (r * r * wp.pi))
    out[2] = pack.area_radiance(area.SHAPE_DISK, 0.8, wp.vec2(0.8, 0.2), wp.vec3(1.0), 2.5)

  out = wp.zeros(3, dtype=wp.vec3, device="cpu")
  wp.launch(_radiance, dim=1, inputs=[out], device="cpu")
  got = out.numpy()
  np.testing.assert_array_equal(got[0], got[1])
  np.testing.assert_allclose(got[2], 2.5 / (math.pi * 0.16), rtol=1e-6)


@wp.kernel
def _hits(light: punctual.Light, origins: wp.array[wp.vec3], out: wp.array[float]):
  i = wp.tid()
  out[i] = visible._distance(light, area.SHAPE_DISK, origins[i], wp.vec3(0.0, 0.0, 1.0))


def test_camera_rays_see_the_ellipse_only():
  """Upward rays under a downward ellipse (a = 0.8 along x, b = 0.2 along y) at z = 1 hit inside
  it and miss outside, along each axis; from above (its back) they miss."""
  light = punctual.Light()
  light.pos = wp.vec3(0.0, 0.0, 1.0)
  light.dir = wp.vec3(0.0, 0.0, -1.0)
  light.axis_x = wp.vec3(1.0, 0.0, 0.0)
  light.axis_y = wp.vec3(0.0, -1.0, 0.0)
  light.half = wp.vec2(0.8, 0.2)
  light.radius = 0.8
  origins = np.array([[0.79, 0, 0], [0.81, 0, 0], [0, 0.19, 0], [0, 0.21, 0], [0.5, 0.15, 0], [0.5, 0.16, 0], [0, 0, 2]], np.float32)
  out = wp.zeros(len(origins), dtype=float, device="cpu")
  wp.launch(_hits, dim=len(origins), inputs=[light, wp.array(origins, dtype=wp.vec3, device="cpu"), out], device="cpu")
  # (0.5 / 0.8)^2 + (0.15 / 0.2)^2 = 0.953 inside; 0.16: 1.03 outside.
  np.testing.assert_allclose(out.numpy(), [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0])
