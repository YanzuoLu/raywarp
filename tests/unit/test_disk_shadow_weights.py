"""A disk light's shadow rays go to points uniform in its area (`area.sample_curved`): their
visible share is weighted by the points' solid-angle density (`area.curved_weight`), so the
shadowed light is the LTC term times the visible share of its irradiance. Checked against the
float64 integral of the visible part of the disk (`fixtures.area_integrals`) on the CPU: no
blocker, a full one, near-field half blockers with straight and oblique edges, a tinted blocker
and the far field (where the old cosine-only weight was already right)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp
from fixtures.area_integrals import ellipse_form_factor

from raywarp.core.shade.lights import area

# Shadow points per case: a run of the (0, 2)-sequence (`area.pattern_of`).
COUNT = 4096


@wp.kernel
def _visible_share(
  center: wp.vec3,
  radius: float,
  point: wp.vec3,
  normal: wp.vec3,
  edge: wp.vec4,
  tint: wp.vec3,
  out: wp.array[wp.vec3],
):
  """(weighted visible share, cosine-only visible share) of a disk emitting along -z over
  `COUNT` points; a point q is blocked (transmittance `tint`) where edge.xyz . q + edge.w <= 0."""
  a = area.AreaLight()
  a.shape = area.SHAPE_DISK
  a.center = center
  a.normal = wp.vec3(0.0, 0.0, -1.0)
  a.axis_x = wp.vec3(1.0, 0.0, 0.0)
  a.axis_y = wp.vec3(0.0, -1.0, 0.0)
  a.radius = radius
  a.half = wp.vec2(radius, radius)
  pattern = area.pattern_of(7, 0, 1, 0, COUNT)
  to_c = center - point
  d2_ref = wp.dot(to_c, to_c)
  seen = wp.vec3(0.0)
  wsum = float(0.0)
  seen_cos = wp.vec3(0.0)
  wsum_cos = float(0.0)
  for k in range(COUNT):
    q = area.sample_curved(a, point, area.pattern_point(pattern, k))
    to_q = q - point
    d2 = wp.dot(to_q, to_q)
    direction = to_q / wp.sqrt(d2)
    cos_r = wp.dot(direction, normal)
    if cos_r > 0.0:
      vis = wp.where(wp.dot(wp.vec3(edge[0], edge[1], edge[2]), q) + edge[3] > 0.0, wp.vec3(1.0), tint)
      w = area.curved_weight(a, cos_r, direction, d2, d2_ref)
      seen += vis * w
      wsum += w
      seen_cos += vis * cos_r
      wsum_cos += cos_r
  out[0] = seen / wsum
  out[1] = seen_cos / wsum_cos


def _shares(center, radius, point, normal, edge, tint) -> tuple[np.ndarray, np.ndarray]:
  out = wp.zeros(2, dtype=wp.vec3, device="cpu")
  args = [wp.vec3(*center), radius, wp.vec3(*point), wp.vec3(*normal), wp.vec4(*edge), wp.vec3(*tint), out]
  wp.launch(_visible_share, dim=1, inputs=args, device="cpu")
  weighted, cosine = out.numpy()
  return weighted, cosine


def _reference(center, radius, point, normal, edge, tint) -> np.ndarray:
  """Visible share of the irradiance: F(visible part) / F(disk), the blocked part through `tint`."""
  frame = ([1.0, 0.0, 0.0], [0.0, -1.0, 0.0])
  down = (0.0, 0.0, -1.0)
  whole = ellipse_form_factor(point, normal, center, *frame, radius, radius, emit=down, n=96)
  clip = [(edge[:3], edge[3])]
  seen = ellipse_form_factor(point, normal, center, *frame, radius, radius, emit=down, clips=clip, n=96)
  return (seen + np.asarray(tint) * (whole - seen)) / whole


_UP = (0.0, 0.0, 1.0)
_TILTED = (math.sin(0.6), 0.0, math.cos(0.6))
_OBLIQUE = (math.cos(0.4), math.sin(0.4), 0.0)
_OPAQUE = (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
  ("name", "center", "radius", "point", "normal", "edge", "tint"),
  [
    ("unblocked", (0.0, 0.0, 0.2), 0.5, (0.3, 0.1, 0.0), _UP, (0.0, 0.0, 0.0, 1.0), _OPAQUE),
    ("blocked", (0.0, 0.0, 0.2), 0.5, (0.3, 0.1, 0.0), _UP, (0.0, 0.0, 0.0, -1.0), _OPAQUE),
    ("near half", (0.0, 0.0, 0.15), 0.5, (0.35, 0.0, 0.0), _UP, (-1.0, 0.0, 0.0, 0.0), _OPAQUE),
    ("oblique edge", (0.0, 0.0, 0.2), 0.5, (-0.2, 0.1, 0.0), _TILTED, (*_OBLIQUE, 0.0), _OPAQUE),
    ("tinted", (0.0, 0.0, 0.15), 0.5, (0.35, 0.0, 0.0), _UP, (-1.0, 0.0, 0.0, 0.1), (0.2, 0.5, 0.9)),
    ("far half", (0.0, 0.0, 20.0), 0.5, (0.35, 0.0, 0.0), _UP, (-1.0, 0.0, 0.0, 0.0), _OPAQUE),
  ],
)
def test_disk_rays_weigh_the_visible_irradiance(name, center, radius, point, normal, edge, tint):
  """The weighted share matches the visible share of the irradiance (V = 1 unblocked, the tint
  fully blocked); near the disk the cosine-only share (each area-uniform point weighted alike in
  solid angle) was off by several percent."""
  weighted, cosine = _shares(center, radius, point, normal, edge, tint)
  ref = _reference(center, radius, point, normal, edge, tint)
  np.testing.assert_allclose(weighted, ref, atol=4e-3, err_msg=name)
  if name in ("near half", "oblique edge", "tinted"):
    assert np.abs(cosine - ref).max() > 0.03, (name, cosine, ref)
  if name == "far half":
    np.testing.assert_allclose(cosine, ref, atol=4e-3)
