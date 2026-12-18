"""Window / skylight light portals (`UsdLuxPortalLight`): rectangular openings sampled uniformly in
solid angle via spherical-rectangle sampling (`area.spherical_rect`) with 25% MIS in GI probe
updates and diffuse bounce rays.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.materials.texture import orthonormal_basis

if TYPE_CHECKING:
  from shape_extensions import IntVar

wp.set_module_options({"enable_backward": False})

# Fraction of diffuse GI bounce rays guided through light portals with MIS.
PORTAL_SAMPLE_PROB: Final = 0.25
_INV_FOUR_PI: Final = 1.0 / (4.0 * 3.141592653589793)
_INV_PI: Final = 1.0 / 3.141592653589793


@wp.struct
class Portal:
  """One rectangular window/skylight portal in world space."""

  center: wp.vec3
  axis_x: wp.vec3  # unit width axis
  axis_y: wp.vec3  # unit height axis
  normal: wp.vec3  # inward emission direction (local -Z)
  half: wp.vec2  # (half_width, half_height) [m]


@wp.struct
class PortalTable:
  """Device table of rectangular light portals."""

  portals: wp.array1d[Portal]
  nportal: int


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class HostPortals[N: IntVar]:
  """Host-side portal records uploaded onto `GpuScene`."""

  center: np.ndarray[[N, 3], np.dtype[np.float32]]
  axis_x: np.ndarray[[N, 3], np.dtype[np.float32]]
  axis_y: np.ndarray[[N, 3], np.dtype[np.float32]]
  normal: np.ndarray[[N, 3], np.dtype[np.float32]]
  half: np.ndarray[[N, 2], np.dtype[np.float32]]

  def __len__(self) -> int:
    """Number of rectangular light portals."""
    return len(self.center)

  @staticmethod
  def empty() -> HostPortals[int]:
    """Empty `HostPortals` table."""
    return HostPortals(
      center=np.zeros((0, 3), np.float32),
      axis_x=np.zeros((0, 3), np.float32),
      axis_y=np.zeros((0, 3), np.float32),
      normal=np.zeros((0, 3), np.float32),
      half=np.zeros((0, 2), np.float32),
    )


def upload_portals[N: IntVar](host: HostPortals[N], device: wp.Device) -> PortalTable:
  """Uploads `HostPortals` into a device `PortalTable`."""
  n = len(host)
  t = PortalTable()
  t.nportal = n
  if n <= 0:
    t.portals = wp.zeros(1, dtype=Portal, device=device)
    return t
  rows = []
  for i in range(n):
    p = Portal()
    p.center = wp.vec3(*host.center[i].tolist())
    p.axis_x = wp.vec3(*host.axis_x[i].tolist())
    p.axis_y = wp.vec3(*host.axis_y[i].tolist())
    p.normal = wp.vec3(*host.normal[i].tolist())
    p.half = wp.vec2(*host.half[i].tolist())
    rows.append(p)
  t.portals = wp.array(rows, dtype=Portal, device=device)
  return t


def empty_portals(device: wp.Device) -> PortalTable:
  """Placeholder empty `PortalTable` on `device`."""
  return upload_portals(HostPortals.empty(), device)


@wp.func(inline=True)
def _sr_solid_angle(
  # In:
  portal: Portal,
  origin: wp.vec3,
  sr: area_lights.SphericalRect,
) -> float:
  """Solid angle [sr] from an already-constructed `SphericalRect`, with small-angle fallback."""
  sa = sr.g01 + sr.g23
  if sr.tiny or sa <= 1.0e-7:
    to_c = portal.center - origin
    d2 = wp.max(wp.length_sq(to_c), 1.0e-6)
    cos_p = wp.abs(wp.dot(to_c / wp.sqrt(d2), portal.normal))
    area = 4.0 * portal.half[0] * portal.half[1]
    return wp.max(area * cos_p / d2, 0.0)
  return sa


@wp.func(inline=True)
def portal_solid_angle(
  # In:
  portal: Portal,
  origin: wp.vec3,
) -> float:
  """Solid angle [sr] subtended by rectangular `portal` seen from `origin` (0 if coplanar)."""
  ex = portal.axis_x * (2.0 * portal.half[0])
  ey = portal.axis_y * (2.0 * portal.half[1])
  corner = portal.center - ex * 0.5 - ey * 0.5
  sr = area_lights.spherical_rect(origin, corner, ex, ey)
  return _sr_solid_angle(portal, origin, sr)


@wp.func
def sample_portal(
  # In:
  portal: Portal,
  origin: wp.vec3,
  u: wp.vec2,
) -> tuple[wp.vec3, float]:
  """Samples a direction uniformly in solid angle towards `portal` from `origin` via
  `area.spherical_rect`. Returns `(unit_direction, solid_angle_pdf)`."""
  ex = portal.axis_x * (2.0 * portal.half[0])
  ey = portal.axis_y * (2.0 * portal.half[1])
  corner = portal.center - ex * 0.5 - ey * 0.5
  sr = area_lights.spherical_rect(origin, corner, ex, ey)
  target = area_lights.sample_rect(sr, u)
  delta = target - origin
  dist = wp.length(delta)
  if dist <= 1.0e-6:
    return wp.vec3(0.0, 0.0, 1.0), 0.0
  d = delta / dist
  sa = _sr_solid_angle(portal, origin, sr)
  pdf = wp.where(sa > 1.0e-7, 1.0 / sa, 0.0)
  return d, pdf


@wp.func
def ray_hits_portal(
  # In:
  portal: Portal,
  origin: wp.vec3,
  direction: wp.vec3,
) -> bool:
  """Whether ray `(origin, direction)` intersects rectangular `portal` in front of `origin`."""
  denom = wp.dot(direction, portal.normal)
  if wp.abs(denom) <= 1.0e-6:
    return False
  t = wp.dot(portal.center - origin, portal.normal) / denom
  if t <= 1.0e-4:
    return False
  hit_p = origin + direction * t - portal.center
  lx = wp.dot(hit_p, portal.axis_x)
  ly = wp.dot(hit_p, portal.axis_y)
  return wp.abs(lx) <= portal.half[0] and wp.abs(ly) <= portal.half[1]


@wp.func
def _portal_mixture_pdf_with_gen(
  # Model:
  table: PortalTable,
  # In:
  origin: wp.vec3,
  direction: wp.vec3,
  gen_idx: int,
  gen_pdf: float,
) -> float:
  """Solid-angle PDF of sampling `direction` from the uniform mixture over all portals in `table`,
  unconditionally including `inv_n * gen_pdf` for generating portal `gen_idx` (`gen_idx >= 0`) so
  float rounding on sampled portal edges never drops the generating portal's PDF to 0."""
  if table.nportal <= 0:
    return 0.0
  pdf = float(0.0)
  inv_n = 1.0 / float(table.nportal)
  for k in range(table.nportal):
    if k == gen_idx:
      pdf += inv_n * gen_pdf
    else:
      p = table.portals[k]
      if ray_hits_portal(p, origin, direction):
        sa = portal_solid_angle(p, origin)
        if sa > 1.0e-7:
          pdf += inv_n / sa
  return pdf


@wp.func
def portal_mixture_pdf(
  # Model:
  table: PortalTable,
  # In:
  origin: wp.vec3,
  direction: wp.vec3,
) -> float:
  """Solid-angle PDF of sampling `direction` from the uniform mixture over all portals in `table`
  (0 if the ray hits no portal)."""
  return _portal_mixture_pdf_with_gen(table, origin, direction, -1, 0.0)


@wp.func
def sample_hemisphere_mis(
  # Model:
  table: PortalTable,
  # In:
  origin: wp.vec3,
  normal: wp.vec3,
  u_pick: float,
  u1: float,
  u2: float,
) -> tuple[wp.vec3, float]:
  """25% portal / 75% cosine-weighted hemisphere MIS direction sampler for diffuse bounce rays.

  Returns `(direction, weight)` where `weight = (cos(theta) / pi) / pdf_mix` so multiplying
  outgoing radiance by `albedo * weight` yields an unbiased estimator (1.0 when `nportal == 0`).
  """
  if table.nportal <= 0:
    r = wp.sqrt(wp.clamp(u1, 0.0, 1.0))
    phi = wp.static(2.0 * wp.pi) * u2
    x = r * wp.cos(phi)
    y = r * wp.sin(phi)
    z = wp.sqrt(wp.max(0.0, 1.0 - x * x - y * y))
    t1, t2 = orthonormal_basis(normal)
    return wp.normalize(t1 * x + t2 * y + normal * z), 1.0

  p_portal = wp.static(PORTAL_SAMPLE_PROB)
  p_cos = 1.0 - p_portal
  d = wp.vec3(0.0, 0.0, 1.0)
  used_portal = bool(False)
  gen_idx = int(-1)
  gen_pdf = float(0.0)
  if u_pick < p_portal:
    idx = wp.clamp(int((u_pick / p_portal) * float(table.nportal)), 0, table.nportal - 1)
    d_p, pdf_one = sample_portal(table.portals[idx], origin, wp.vec2(u1, u2))
    if pdf_one <= 0.0:
      # Coplanar / degenerate portal: return zero weight so the mixture stays unbiased
      # (falling back to cosine with weight 1.0 biases the estimator by up to +25%).
      return d_p, 0.0
    d = d_p
    used_portal = True
    gen_idx = idx
    gen_pdf = pdf_one
  if not used_portal:
    r = wp.sqrt(wp.clamp(u1, 0.0, 1.0))
    phi = wp.static(2.0 * wp.pi) * u2
    x = r * wp.cos(phi)
    y = r * wp.sin(phi)
    z = wp.sqrt(wp.max(0.0, 1.0 - x * x - y * y))
    t1, t2 = orthonormal_basis(normal)
    d = wp.normalize(t1 * x + t2 * y + normal * z)

  cos_t = wp.dot(normal, d)
  if cos_t <= 1.0e-6:
    return d, 0.0
  pdf_cos = cos_t * wp.static(_INV_PI)
  pdf_p = _portal_mixture_pdf_with_gen(table, origin, d, gen_idx, gen_pdf)
  pdf_mix = p_portal * pdf_p + p_cos * pdf_cos
  if pdf_mix <= 1.0e-9:
    return d, 0.0
  return d, pdf_cos / pdf_mix


@wp.func
def sample_sphere_mis(
  # Model:
  table: PortalTable,
  # In:
  origin: wp.vec3,
  base_dir: wp.vec3,
  u_pick: float,
  u1: float,
  u2: float,
) -> tuple[wp.vec3, float]:
  """25% portal / 75% uniform-sphere MIS direction sampler for GI probe updates.

  Returns `(direction, mis_weight)` where `mis_weight = (1 / (4*pi)) / pdf_mix` so multiplying
  probe ray cosine weights by `mis_weight` remains unbiased (1.0 when `nportal == 0`).
  """
  if table.nportal <= 0:
    return base_dir, 1.0
  p_portal = wp.static(PORTAL_SAMPLE_PROB)
  p_sph = 1.0 - p_portal
  d = base_dir
  gen_idx = int(-1)
  gen_pdf = float(0.0)
  if u_pick < p_portal:
    idx = wp.clamp(int((u_pick / p_portal) * float(table.nportal)), 0, table.nportal - 1)
    d_p, pdf_p_one = sample_portal(table.portals[idx], origin, wp.vec2(u1, u2))
    if pdf_p_one <= 0.0:
      return base_dir, 0.0
    d = d_p
    gen_idx = idx
    gen_pdf = pdf_p_one
  pdf_sph = wp.static(_INV_FOUR_PI)
  pdf_p = _portal_mixture_pdf_with_gen(table, origin, d, gen_idx, gen_pdf)
  pdf_mix = p_portal * pdf_p + p_sph * pdf_sph
  if pdf_mix <= 1.0e-9:
    return d, 0.0
  return d, pdf_sph / pdf_mix
