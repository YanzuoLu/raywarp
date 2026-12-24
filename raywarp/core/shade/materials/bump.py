"""Compact hit differentials for bump height sampling."""

from __future__ import annotations

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.func
def compact_frame(ng_out: wp.vec3, incoming: wp.vec3, footprint: float) -> tuple[wp.vec3, wp.vec3, float]:
  """Expand a world-space cone radius into the two Cycles bump steps and the hit side.

  `ng_out` is the outward unit geometric normal and `incoming` points back along the ray.
  The frame uses the viewer-side geometric normal, independent of the input shading normal.
  """
  side = wp.where(wp.dot(ng_out, incoming) < 0.0, -1.0, 1.0)
  ng = side * ng_out
  diagonal = wp.vec3(1.0)
  if ng[0] == ng[1] and ng[1] == ng[2]:
    diagonal = wp.vec3(-1.0, 1.0, 1.0)
  a = wp.normalize(wp.cross(diagonal, ng))
  return footprint * a, footprint * wp.cross(ng, a), side


@wp.func
def barycentric_step(e1: wp.vec3, e2: wp.vec3, ng: wp.vec3, dp: wp.vec3) -> wp.vec2:
  """Solve for a step on the same triangle using the dominant projection of `ng`.

  Pass the viewer-side edges, i.e. `(P1 - P0) * side` and `(P2 - P0) * side`.
  An interpolated attribute steps by `(A1 - A0) * du + (A2 - A0) * dv`.
  """
  x, y, z = wp.abs(ng[0]), wp.abs(ng[1]), wp.abs(ng[2])
  i, j = int(0), int(1)
  if z < x or z < y:
    if y < x or y < z:
      i = 1
    j = 2
  p = e1[i] * e2[j]
  q = e2[i] * e1[j]
  # Compare the two products before subtraction: a fused multiply-subtract can
  # leave a residual on a collinear pair by rounding just one of the products.
  if p == q:
    return wp.vec2(0.0)
  inv = 1.0 / (p - q)
  return wp.vec2((dp[i] * e2[j] - dp[j] * e2[i]) * inv, (e1[i] * dp[j] - e1[j] * dp[i]) * inv)


@wp.func
def perturb(
  normal: wp.vec3, dx: wp.vec3, dy: wp.vec3, dhx: float, dhy: float, width: float, distance: float, strength: float,
) -> wp.vec3:
  """Cycles SVM's normal from two height differences at offsets scaled by `width`."""
  rx = wp.cross(dy, normal)
  ry = wp.cross(normal, dx)
  det = wp.dot(dx, rx)
  gradient = dhx * rx + dhy * ry
  scaled = width * wp.abs(det) * normal - distance * wp.sign(det) * gradient
  if wp.length_sq(scaled) == 0.0:
    return normal
  return wp.normalize((1.0 - strength) * normal + strength * wp.normalize(scaled))
