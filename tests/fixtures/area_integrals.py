"""Reference float64 integrals of planar area lights (disks, ellipses, rects) for the area-light
tests: no Warp.

`ellipse_form_factor` and `rect_form_factor` give the clamped-cosine form factor
F = (1 / pi) int max(cos_r, 0) max(cos_l, 0) / d^2 dA of a one-sided planar emitter seen from a
receiver point: the irradiance of a light of radiance L is pi L F, and a white Lambertian receiver
reflects L F. Optional `clips` keep the part of the emitter where m . q + o > 0 (a straight
occluder edge, or a light partly hidden): the visible share of a shadowed light is
F(clipped) / F(whole).

Rects are exact (the polygon's contour integral, Lambert). An ellipse center + a rho cos(phi) x +
b rho sin(phi) y, rho <= 1, is integrated in its unit-disk coordinates: the receiver's horizon and
every clip are straight lines there, so phi is split at the angles where a line crosses the rim or
two lines cross inside it, and rho runs over the part of each ray inside every half-plane. Each
piece is smooth: Gauss-Legendre converges spectrally (`converged` reports the change from n to
2 n nodes). `disk_form_factor` integrates an ellipse given by any two conjugate semi-axes (an LTC's
image of a disk light) the same way, seen from the origin.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np

type Vec = np.ndarray | Sequence[float]
type Clip = tuple[Vec, float]


def _gauss(n: int) -> tuple[np.ndarray, np.ndarray]:
  """Gauss-Legendre nodes and weights on [0, 1]."""
  x, w = np.polynomial.legendre.leggauss(n)
  return 0.5 * (x + 1.0), 0.5 * w


def _breaks(alpha: np.ndarray, lin: np.ndarray) -> list[float]:
  """Angles in the unit disk where a line alpha_k + lin_k . (x, y) = 0 crosses the rim, or two
  lines cross inside the disk."""
  out = []
  for al, (p, q) in zip(alpha, lin, strict=True):
    r = math.hypot(p, q)
    if abs(al) < r:
      t0, h = math.atan2(q, p), math.acos(-al / r)
      out += [t0 - h, t0 + h]
  for i in range(len(alpha)):
    for j in range(i + 1, len(alpha)):
      det = lin[i, 0] * lin[j, 1] - lin[i, 1] * lin[j, 0]
      if det != 0.0:
        x = (-alpha[i] * lin[j, 1] + alpha[j] * lin[i, 1]) / det
        y = (-alpha[j] * lin[i, 0] + alpha[i] * lin[j, 0]) / det
        if x * x + y * y < 1.0:
          out.append(math.atan2(y, x))
  return out


def ellipse_form_factor(  # noqa: PLR0913  # the receiver, the emitter's frame and semi-axes, the clips
  point: Vec,
  normal: Vec,
  center: Vec,
  axis_x: Vec,
  axis_y: Vec,
  a: float,
  b: float,
  *,
  emit: Vec,
  clips: Sequence[Clip] = (),
  n: int = 48,
) -> float:
  """Form factor of the ellipse of semi-axes `a` along unit `axis_x` and `b` along unit `axis_y`,
  emitting along the unit normal `emit`, seen from `point` with unit `normal`, over the part where
  every clip's m . q + o > 0."""
  p, nr, c, ex, ey = (np.asarray(v, np.float64) for v in (point, normal, center, axis_x, axis_y))
  facing = float((p - c) @ np.asarray(emit, np.float64))
  if facing <= 0.0:
    return 0.0
  planes = [(nr, -float(nr @ p)), *((np.asarray(m, np.float64), float(o)) for m, o in clips)]
  alpha = np.array([m @ c + o for m, o in planes])
  lin = np.array([[a * (m @ ex), b * (m @ ey)] for m, _ in planes])
  cuts = sorted({t % (2.0 * math.pi) for t in _breaks(alpha, lin)})
  bounds = [*cuts, cuts[0] + 2.0 * math.pi] if cuts else [0.0, 2.0 * math.pi]
  xs, ws = _gauss(n)
  total = 0.0
  for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
    if hi <= lo:
      continue
    phi = lo + (hi - lo) * xs
    beta = lin[:, :1] * np.cos(phi) + lin[:, 1:] * np.sin(phi)  # (k, n)
    with np.errstate(divide="ignore", invalid="ignore"):
      root = -alpha[:, None] / beta
    r_lo = np.max(np.where(beta > 0.0, root, 0.0), axis=0, initial=0.0)
    r_hi = np.min(np.where(beta < 0.0, root, 1.0), axis=0, initial=1.0)
    r_hi = np.where(np.any((beta == 0.0) & (alpha[:, None] <= 0.0), axis=0), 0.0, r_hi)
    r_lo, r_hi = np.clip(r_lo, 0.0, 1.0), np.clip(r_hi, 0.0, 1.0)
    r_hi = np.maximum(r_hi, r_lo)
    rho = r_lo[:, None] + (r_hi - r_lo)[:, None] * xs  # (n phi, n rho)
    q = (
      c
      + (a * rho * np.cos(phi)[:, None])[..., None] * ex
      + (b * rho * np.sin(phi)[:, None])[..., None] * ey
      - p
    )
    d2 = np.einsum("ijd,ijd->ij", q, q)
    f = np.maximum(q @ nr, 0.0) / (d2 * d2) * (a * b * rho)
    total += float(np.einsum("ij,ij,i->", f, (r_hi - r_lo)[:, None] * ws, (hi - lo) * ws))
  return total * facing / math.pi


def disk_form_factor(c: Vec, u: Vec, v: Vec, *, n: int = 96) -> float:
  """Form factor of the part above the horizon (z > 0) of the disk c + x u + y v, x^2 + y^2 <= 1
  (`u`, `v` any two independent vectors), seen from the origin with normal +z: the integral over
  the unit disk of |c . (u x v)| max(q_z, 0) / (pi |q|^4), q = c + x u + y v."""
  c, u, v = (np.asarray(w, np.float64) for w in (c, u, v))
  facing = abs(float(c @ np.cross(u, v)))
  if facing == 0.0:
    return 0.0
  alpha, lin = np.array([c[2]]), np.array([[u[2], v[2]]])
  cuts = sorted({t % (2.0 * math.pi) for t in _breaks(alpha, lin)})
  bounds = [*cuts, cuts[0] + 2.0 * math.pi] if cuts else [0.0, 2.0 * math.pi]
  xs, ws = _gauss(n)
  total = 0.0
  for lo, hi in itertools.pairwise(bounds):
    phi = lo + (hi - lo) * xs
    beta = u[2] * np.cos(phi) + v[2] * np.sin(phi)
    with np.errstate(divide="ignore", invalid="ignore"):
      root = -c[2] / beta
    # rho over [0, 1] where c_z + rho beta > 0.
    r_lo = np.clip(np.where(beta > 0.0, root, 0.0), 0.0, 1.0)
    r_hi = np.clip(np.where(beta < 0.0, root, 1.0), 0.0, 1.0)
    r_hi = np.where((beta == 0.0) & (c[2] <= 0.0), 0.0, np.maximum(r_hi, r_lo))
    rho = r_lo[:, None] + (r_hi - r_lo)[:, None] * xs  # (n phi, n rho)
    q = c + (rho * np.cos(phi)[:, None])[..., None] * u + (rho * np.sin(phi)[:, None])[..., None] * v
    d2 = np.einsum("ijd,ijd->ij", q, q)
    f = np.maximum(q[..., 2], 0.0) / (d2 * d2) * rho
    total += float(np.einsum("ij,ij,i->", f, (r_hi - r_lo)[:, None] * ws, (hi - lo) * ws))
  return total * facing / math.pi


def rect_form_factor(  # noqa: PLR0913
  point: Vec,
  normal: Vec,
  center: Vec,
  axis_x: Vec,
  axis_y: Vec,
  hx: float,
  hy: float,
  *,
  emit: Vec,
  clips: Sequence[Clip] = (),
) -> float:
  """Exact form factor of the rect center +- hx axis_x +- hy axis_y, emitting along the unit
  normal `emit`, seen from `point` with unit `normal`, over the part where every clip's
  m . q + o > 0."""
  p, nr, c, ex, ey = (np.asarray(v, np.float64) for v in (point, normal, center, axis_x, axis_y))
  if float((p - c) @ np.asarray(emit, np.float64)) <= 0.0:
    return 0.0
  poly = np.array([c - hx * ex - hy * ey, c + hx * ex - hy * ey, c + hx * ex + hy * ey, c - hx * ex + hy * ey])
  for m, o in clips:
    poly = _clip(poly, np.asarray(m, np.float64), float(o))
  t = np.cross(nr, ex if abs(float(nr @ ex)) < 0.9 else ey)
  t /= np.linalg.norm(t)
  frame = np.stack([t, np.cross(nr, t), nr])
  return _polygon_integral((poly - p) @ frame.T) if len(poly) >= 3 else 0.0


def _clip(poly: np.ndarray, m: np.ndarray, o: float) -> np.ndarray:
  """The part of a convex polygon where m . q + o >= 0."""
  out = []
  for k in range(len(poly)):
    u, v = poly[k], poly[(k + 1) % len(poly)]
    su, sv = float(m @ u) + o, float(m @ v) + o
    if su >= 0.0:
      out.append(u)
    if (su >= 0.0) != (sv >= 0.0):
      out.append(u + su / (su - sv) * (v - u))
  return np.array(out).reshape(-1, 3)


def _polygon_integral(poly: np.ndarray) -> float:
  """Clamped-cosine integral of a polygon seen from the origin (normal +z), clipped to z >= 0."""
  poly = _clip(poly, np.array([0.0, 0.0, 1.0]), 0.0)
  if len(poly) < 3:
    return 0.0
  u = poly / np.linalg.norm(poly, axis=1, keepdims=True)
  s = 0.0
  for k in range(len(u)):
    a, b = u[k], u[(k + 1) % len(u)]
    cr = np.cross(a, b)
    norm = math.sqrt(float(cr @ cr))
    if norm > 0.0:
      s += math.atan2(norm, float(a @ b)) * cr[2] / norm
  return abs(s) / (2.0 * math.pi)


def on_axis_irradiance(a: float, b: float, distance: float) -> float:
  """Irradiance of an ellipse of semi-axes a, b and radiance 1 on its axis at `distance`, facing
  it: pi a b / sqrt((a^2 + d^2) (b^2 + d^2)) (a circle's pi r^2 / (r^2 + d^2))."""
  return math.pi * a * b / math.sqrt((a * a + distance * distance) * (b * b + distance * distance))


def converged(value: float, coarse: float) -> float:
  """Relative change between a quadrature at 2 n and at n nodes."""
  return abs(value - coarse) / max(abs(value), 1e-300)
