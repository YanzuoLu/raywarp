"""Pure-Warp GPU/CPU SPH/MPM liquid surface mesher (Surface Nets + anisotropic splatting).

Extracts a smooth, watertight, outward-wound triangle mesh with analytical field-gradient vertex
normals from fluid particle positions `(N, 3)` (or batched `(B, N, 3)`), with zero D2H host syncs
during steady-state frame updates.

Algorithm (`alloy` / Yu & Turk 2013 inspired):
1. Optional Yu & Turk anisotropic neighborhood smoothing: bins particles into a preallocated 3D
   linked-list grid (`cell_head`, `particle_next`), computes weighted neighbor mean and 3x3
   covariance, and extracts volume-preserving inverse stretch matrices `G_p` via `wp.svd3`.
2. Smooth `C^2` quartic/Poly6 kernel splatting `(1 - q^2)^3` into a compact 3D scalar field `phi`.
3. Optional separable 3D `[0.25, 0.5, 0.25]` binomial smoothing passes on `phi`.
4. Dual Surface Nets vertex extraction: one vertex per active sign-changing voxel cell at the mean
   of its edge zero-crossings, with smooth unit vertex normals sampled from `-grad(phi(v))`.
5. Watertight quad emission across all sign-changing interior grid edges, split along the shorter
   diagonal into outward-wound CCW triangles, plus optional zero-sync degenerate tail clearing for
   fixed-capacity mesh / deformable (`flex`) buffers.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Final, cast, final

import numpy as np
import warp as wp

from raywarp.scene.model.material import Material
from raywarp.scene.model.types import InstanceId, InstanceKind, MaterialId, MeshId

if TYPE_CHECKING:
  from raywarp.scene.build.builder import SceneBuilder
  from raywarp.scene.model.xform import XformLike

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# Default water optical constants (20 C pure water, IOR 1.333).
WATER_IOR: Final = 1.333
WATER_ROUGHNESS: Final = 0.02
WATER_TINT: Final = (0.82, 0.95, 0.99)
_MAX_ANISO_STRETCH: Final = 1.5
_EPS: Final = 1.0e-8


def _host_copy(a: wp.array) -> np.ndarray:
  """Read `a` to host NumPy without swapping the CUDA stream or importing `core`."""
  device = wp.get_device(a.device)
  if not device.is_cuda:
    return np.asarray(a)
  out = wp.empty(a.shape, dtype=a.dtype, device="cpu")
  if a.ptr:
    wp.copy(out, a, stream=device.null_stream)
  return np.asarray(out)


@wp.func
def _flat_idx(i: int, j: int, k: int, ny: int, nz: int) -> int:
  """Flat row-major index into a `(nx, ny, nz)` 3D grid."""
  return (i * ny + j) * nz + k


@wp.func
def _sample_field(
  field: wp.array1d[float],
  nx: int,
  ny: int,
  nz: int,
  i: int,
  j: int,
  k: int,
) -> float:
  """Clamped scalar-field read at integer voxel `(i, j, k)`."""
  ci = wp.clamp(i, 0, nx - 1)
  cj = wp.clamp(j, 0, ny - 1)
  ck = wp.clamp(k, 0, nz - 1)
  return field[_flat_idx(ci, cj, ck, ny, nz)]


@wp.func
def _trilinear_value(
  field: wp.array1d[float],
  nx: int,
  ny: int,
  nz: int,
  gx: float,
  gy: float,
  gz: float,
) -> float:
  """Trilinear sample of `field` at continuous grid coordinates `(gx, gy, gz)`."""
  i0 = wp.clamp(int(wp.floor(gx)), 0, nx - 2)
  j0 = wp.clamp(int(wp.floor(gy)), 0, ny - 2)
  k0 = wp.clamp(int(wp.floor(gz)), 0, nz - 2)
  fx = wp.clamp(gx - float(i0), 0.0, 1.0)
  fy = wp.clamp(gy - float(j0), 0.0, 1.0)
  fz = wp.clamp(gz - float(k0), 0.0, 1.0)
  c000 = field[_flat_idx(i0, j0, k0, ny, nz)]
  c100 = field[_flat_idx(i0 + 1, j0, k0, ny, nz)]
  c010 = field[_flat_idx(i0, j0 + 1, k0, ny, nz)]
  c110 = field[_flat_idx(i0 + 1, j0 + 1, k0, ny, nz)]
  c001 = field[_flat_idx(i0, j0, k0 + 1, ny, nz)]
  c101 = field[_flat_idx(i0 + 1, j0, k0 + 1, ny, nz)]
  c011 = field[_flat_idx(i0, j0 + 1, k0 + 1, ny, nz)]
  c111 = field[_flat_idx(i0 + 1, j0 + 1, k0 + 1, ny, nz)]
  c00 = c000 + (c100 - c000) * fx
  c10 = c010 + (c110 - c010) * fx
  c01 = c001 + (c101 - c001) * fx
  c11 = c011 + (c111 - c011) * fx
  c0 = c00 + (c10 - c00) * fy
  c1 = c01 + (c11 - c01) * fy
  return c0 + (c1 - c0) * fz


@wp.func
def _trilinear_grad(
  field: wp.array1d[float],
  nx: int,
  ny: int,
  nz: int,
  gx: float,
  gy: float,
  gz: float,
) -> wp.vec3:
  """Smooth central-difference gradient of `field` at continuous grid coordinates `(gx, gy, gz)`."""
  i0 = wp.clamp(int(wp.floor(gx)), 0, nx - 2)
  j0 = wp.clamp(int(wp.floor(gy)), 0, ny - 2)
  k0 = wp.clamp(int(wp.floor(gz)), 0, nz - 2)
  fx = wp.clamp(gx - float(i0), 0.0, 1.0)
  fy = wp.clamp(gy - float(j0), 0.0, 1.0)
  fz = wp.clamp(gz - float(k0), 0.0, 1.0)

  grad = wp.vec3(0.0)
  for dz in range(2):
    wz = fz if dz == 1 else (1.0 - fz)
    kk = k0 + dz
    for dy in range(2):
      wy = fy if dy == 1 else (1.0 - fy)
      jj = j0 + dy
      for dx in range(2):
        wx = fx if dx == 1 else (1.0 - fx)
        ii = i0 + dx
        w = wx * wy * wz
        dfx = 0.5 * (_sample_field(field, nx, ny, nz, ii + 1, jj, kk) - _sample_field(field, nx, ny, nz, ii - 1, jj, kk))
        dfy = 0.5 * (_sample_field(field, nx, ny, nz, ii, jj + 1, kk) - _sample_field(field, nx, ny, nz, ii, jj - 1, kk))
        dfz = 0.5 * (_sample_field(field, nx, ny, nz, ii, jj, kk + 1) - _sample_field(field, nx, ny, nz, ii, jj, kk - 1))
        grad += wp.vec3(dfx, dfy, dfz) * w
  return grad


@wp.func
def _outer_sym(d: wp.vec3) -> wp.mat33:
  """Symmetric outer product `d d^T`."""
  return wp.mat33(
    d[0] * d[0],
    d[0] * d[1],
    d[0] * d[2],
    d[1] * d[0],
    d[1] * d[1],
    d[1] * d[2],
    d[2] * d[0],
    d[2] * d[1],
    d[2] * d[2],
  )


@wp.kernel
def _bin_particles(
  # In:
  positions: wp.array1d[wp.vec3],
  n_particles: int,
  origin: wp.vec3,
  inv_bin_size: float,
  bx: int,
  by: int,
  bz: int,
  # Out:
  bin_head: wp.array1d[int],
  particle_next: wp.array1d[int],
):
  """Inserts particles into a coarse 3D linked-list bin grid via `atomic_exch`."""
  p = wp.tid()
  if p >= n_particles:
    return
  pos = positions[p]
  ix = wp.clamp(int(wp.floor((pos[0] - origin[0]) * inv_bin_size)), 0, bx - 1)
  iy = wp.clamp(int(wp.floor((pos[1] - origin[1]) * inv_bin_size)), 0, by - 1)
  iz = wp.clamp(int(wp.floor((pos[2] - origin[2]) * inv_bin_size)), 0, bz - 1)
  bidx = _flat_idx(ix, iy, iz, by, bz)
  prev = wp.atomic_exch(bin_head, bidx, p)
  particle_next[p] = prev


@wp.func
def _neighbor_mean(
  positions: wp.array1d[wp.vec3],
  xp: wp.vec3,
  inv_ha2: float,
  ix: int,
  iy: int,
  iz: int,
  reach: int,
  bx: int,
  by: int,
  bz: int,
  bin_head: wp.array1d[int],
  particle_next: wp.array1d[int],
) -> tuple[wp.vec3, float, int]:
  """Weighted neighbor sum `(x_sum, w_sum, count)` over the `(2*reach+1)^3` bin neighborhood."""
  w_sum = float(0.0)
  x_sum = wp.vec3(0.0)
  nbr_count = int(0)
  for dz in range(-reach, reach + 1):
    cz = iz + dz
    if cz < 0 or cz >= bz:
      continue
    for dy in range(-reach, reach + 1):
      cy = iy + dy
      if cy < 0 or cy >= by:
        continue
      for dx in range(-reach, reach + 1):
        cx = ix + dx
        if cx < 0 or cx >= bx:
          continue
        q = bin_head[_flat_idx(cx, cy, cz, by, bz)]
        while q >= 0:
          xq = positions[q]
          diff = xq - xp
          q2 = wp.dot(diff, diff) * inv_ha2
          if q2 < 1.0:
            om = 1.0 - q2
            w = om * om * om
            w_sum += w
            x_sum += xq * w
            nbr_count += 1
          q = particle_next[q]
  return x_sum, w_sum, nbr_count


@wp.func
def _neighbor_covariance(
  positions: wp.array1d[wp.vec3],
  xp: wp.vec3,
  x_bar: wp.vec3,
  inv_ha2: float,
  ix: int,
  iy: int,
  iz: int,
  reach: int,
  bx: int,
  by: int,
  bz: int,
  bin_head: wp.array1d[int],
  particle_next: wp.array1d[int],
) -> wp.mat33:
  """Unnormalized weighted neighbor covariance around `x_bar` over the `(2*reach+1)^3` bins."""
  cov = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  for dz in range(-reach, reach + 1):
    cz = iz + dz
    if cz < 0 or cz >= bz:
      continue
    for dy in range(-reach, reach + 1):
      cy = iy + dy
      if cy < 0 or cy >= by:
        continue
      for dx in range(-reach, reach + 1):
        cx = ix + dx
        if cx < 0 or cx >= bx:
          continue
        q = bin_head[_flat_idx(cx, cy, cz, by, bz)]
        while q >= 0:
          xq = positions[q]
          diff = xq - xp
          q2 = wp.dot(diff, diff) * inv_ha2
          if q2 < 1.0:
            om = 1.0 - q2
            w = om * om * om
            cov = cov + _outer_sym(xq - x_bar) * w
          q = particle_next[q]
  return cov


@wp.kernel
def _compute_anisotropy(
  # In:
  positions: wp.array1d[wp.vec3],
  radii: wp.array1d[float],
  use_per_radius: int,
  default_radius: float,
  support_scale: float,
  n_particles: int,
  origin: wp.vec3,
  inv_bin_size: float,
  bx: int,
  by: int,
  bz: int,
  bin_head: wp.array1d[int],
  particle_next: wp.array1d[int],
  aniso_lambda: float,
  aniso_kr: float,
  aniso_ne: int,
  # Out:
  smooth_pos: wp.array1d[wp.vec3],
  aniso_g: wp.array1d[wp.mat33],
):
  """Computes Yu & Turk (2013) smoothed positions and volume-preserving inverse stretch `G_p`."""
  p = wp.tid()
  if p >= n_particles:
    return
  xp = positions[p]
  rp = radii[p] if use_per_radius != 0 else default_radius
  h = wp.max(rp * support_scale, wp.static(_EPS))
  ha = 2.0 * h
  inv_ha2 = 1.0 / (ha * ha)

  ix = wp.clamp(int(wp.floor((xp[0] - origin[0]) * inv_bin_size)), 0, bx - 1)
  iy = wp.clamp(int(wp.floor((xp[1] - origin[1]) * inv_bin_size)), 0, by - 1)
  iz = wp.clamp(int(wp.floor((xp[2] - origin[2]) * inv_bin_size)), 0, bz - 1)
  reach = wp.clamp(int(wp.ceil(ha * inv_bin_size)), 1, 4)

  x_sum, w_sum, nbr_count = _neighbor_mean(positions, xp, inv_ha2, ix, iy, iz, reach, bx, by, bz, bin_head, particle_next)
  x_bar = x_sum / w_sum if w_sum > wp.static(_EPS) else xp
  smooth_pos[p] = (1.0 - aniso_lambda) * xp + aniso_lambda * x_bar

  inv_h = 1.0 / h
  iso_g = wp.mat33(inv_h, 0.0, 0.0, 0.0, inv_h, 0.0, 0.0, 0.0, inv_h)
  if nbr_count < aniso_ne or w_sum <= wp.static(_EPS):
    aniso_g[p] = iso_g
    return

  cov = _neighbor_covariance(
    positions, xp, x_bar, inv_ha2, ix, iy, iz, reach, bx, by, bz, bin_head, particle_next
  ) * (1.0 / w_sum)
  u_mat = wp.mat33()
  sv = wp.vec3()
  v_mat = wp.mat33()
  wp.svd3(cov, u_mat, sv, v_mat)
  s0 = wp.max(sv[0], 0.0)
  if s0 <= 1.0e-12:
    aniso_g[p] = iso_g
    return

  min_ratio = 1.0 / wp.max(aniso_kr, 1.0)
  r0 = float(1.0)
  r1 = wp.max(wp.sqrt(wp.max(sv[1], 0.0) / s0), min_ratio)
  r2 = wp.max(wp.sqrt(wp.max(sv[2], 0.0) / s0), min_ratio)
  gmean = wp.pow(r0 * r1 * r2, 1.0 / 3.0)
  a0 = wp.clamp(r0 / gmean, 1.0 / wp.static(_MAX_ANISO_STRETCH), wp.static(_MAX_ANISO_STRETCH))
  a1 = wp.clamp(r1 / gmean, 1.0 / wp.static(_MAX_ANISO_STRETCH), wp.static(_MAX_ANISO_STRETCH))
  a2 = wp.clamp(r2 / gmean, 1.0 / wp.static(_MAX_ANISO_STRETCH), wp.static(_MAX_ANISO_STRETCH))
  diag_inv = wp.mat33(inv_h / a0, 0.0, 0.0, 0.0, inv_h / a1, 0.0, 0.0, 0.0, inv_h / a2)
  aniso_g[p] = u_mat @ diag_inv @ wp.transpose(u_mat)


@wp.kernel
def _splat_isotropic(
  # In:
  positions: wp.array1d[wp.vec3],
  radii: wp.array1d[float],
  use_per_radius: int,
  default_radius: float,
  support_scale: float,
  n_particles: int,
  origin: wp.vec3,
  voxel_size: float,
  nx: int,
  ny: int,
  nz: int,
  # Out:
  field: wp.array1d[float],
):
  """Splats particles isotropically with `(1 - q^2)^3` into `field`."""
  p = wp.tid()
  if p >= n_particles:
    return
  pos = positions[p]
  rp = radii[p] if use_per_radius != 0 else default_radius
  h = wp.max(rp * support_scale, wp.static(_EPS))
  inv_h2 = 1.0 / (h * h)
  inv_v = 1.0 / voxel_size

  min_x = wp.max(int(wp.floor((pos[0] - h - origin[0]) * inv_v)), 1)
  max_x = wp.min(int(wp.ceil((pos[0] + h - origin[0]) * inv_v)), nx - 2)
  min_y = wp.max(int(wp.floor((pos[1] - h - origin[1]) * inv_v)), 1)
  max_y = wp.min(int(wp.ceil((pos[1] + h - origin[1]) * inv_v)), ny - 2)
  min_z = wp.max(int(wp.floor((pos[2] - h - origin[2]) * inv_v)), 1)
  max_z = wp.min(int(wp.ceil((pos[2] + h - origin[2]) * inv_v)), nz - 2)
  if min_x > max_x or min_y > max_y or min_z > max_z:
    return

  for i in range(min_x, max_x + 1):
    dx = origin[0] + float(i) * voxel_size - pos[0]
    for j in range(min_y, max_y + 1):
      dy = origin[1] + float(j) * voxel_size - pos[1]
      dxy2 = dx * dx + dy * dy
      if dxy2 >= h * h:
        continue
      for k in range(min_z, max_z + 1):
        dz = origin[2] + float(k) * voxel_size - pos[2]
        q2 = (dxy2 + dz * dz) * inv_h2
        if q2 < 1.0:
          om = 1.0 - q2
          wp.atomic_add(field, _flat_idx(i, j, k, ny, nz), om * om * om)


@wp.kernel
def _splat_anisotropic(
  # In:
  smooth_pos: wp.array1d[wp.vec3],
  aniso_g: wp.array1d[wp.mat33],
  radii: wp.array1d[float],
  use_per_radius: int,
  default_radius: float,
  support_scale: float,
  n_particles: int,
  origin: wp.vec3,
  voxel_size: float,
  nx: int,
  ny: int,
  nz: int,
  # Out:
  field: wp.array1d[float],
):
  """Splats particles anisotropically using `(1 - ||G_p (x - x_p)||^2)^3` into `field`."""
  p = wp.tid()
  if p >= n_particles:
    return
  pos = smooth_pos[p]
  g_mat = aniso_g[p]
  rp = radii[p] if use_per_radius != 0 else default_radius
  h_max = wp.max(rp * support_scale, wp.static(_EPS)) * wp.static(_MAX_ANISO_STRETCH)
  inv_v = 1.0 / voxel_size

  min_x = wp.max(int(wp.floor((pos[0] - h_max - origin[0]) * inv_v)), 1)
  max_x = wp.min(int(wp.ceil((pos[0] + h_max - origin[0]) * inv_v)), nx - 2)
  min_y = wp.max(int(wp.floor((pos[1] - h_max - origin[1]) * inv_v)), 1)
  max_y = wp.min(int(wp.ceil((pos[1] + h_max - origin[1]) * inv_v)), ny - 2)
  min_z = wp.max(int(wp.floor((pos[2] - h_max - origin[2]) * inv_v)), 1)
  max_z = wp.min(int(wp.ceil((pos[2] + h_max - origin[2]) * inv_v)), nz - 2)
  if min_x > max_x or min_y > max_y or min_z > max_z:
    return

  for i in range(min_x, max_x + 1):
    dx = origin[0] + float(i) * voxel_size - pos[0]
    for j in range(min_y, max_y + 1):
      dy = origin[1] + float(j) * voxel_size - pos[1]
      for k in range(min_z, max_z + 1):
        dz = origin[2] + float(k) * voxel_size - pos[2]
        u = g_mat @ wp.vec3(dx, dy, dz)
        q2 = wp.dot(u, u)
        if q2 < 1.0:
          om = 1.0 - q2
          wp.atomic_add(field, _flat_idx(i, j, k, ny, nz), om * om * om)


@wp.kernel
def _blur_axis(
  # In:
  src: wp.array1d[float],
  nx: int,
  ny: int,
  nz: int,
  axis: int,
  # Out:
  dst: wp.array1d[float],
):
  """Separable `[0.25, 0.5, 0.25]` 1D binomial filter along `axis` (0: X, 1: Y, 2: Z) with
  Dirichlet-0 outer boundary clamping so extracted iso-surfaces stay closed/watertight."""
  i, j, k = wp.tid()
  if i == 0 or i == nx - 1 or j == 0 or j == ny - 1 or k == 0 or k == nz - 1:
    dst[_flat_idx(i, j, k, ny, nz)] = 0.0
    return
  center = _sample_field(src, nx, ny, nz, i, j, k)
  if axis == 0:
    lo = _sample_field(src, nx, ny, nz, i - 1, j, k)
    hi = _sample_field(src, nx, ny, nz, i + 1, j, k)
  elif axis == 1:
    lo = _sample_field(src, nx, ny, nz, i, j - 1, k)
    hi = _sample_field(src, nx, ny, nz, i, j + 1, k)
  else:
    lo = _sample_field(src, nx, ny, nz, i, j, k - 1)
    hi = _sample_field(src, nx, ny, nz, i, j, k + 1)
  dst[_flat_idx(i, j, k, ny, nz)] = 0.25 * lo + 0.5 * center + 0.25 * hi


@wp.func
def _edge_accum(
  sa: float,
  sb: float,
  iso: float,
  pa: wp.vec3,
  pb: wp.vec3,
  acc: wp.vec3,
  cnt: int,
) -> tuple[wp.vec3, int]:
  """Accumulates the linear edge zero-crossing into `(acc, cnt)` when `(sa, sb)` straddles `iso`."""
  in_a = sa >= iso
  in_b = sb >= iso
  if in_a != in_b:
    denom = sb - sa
    t = float(0.5)
    if wp.abs(denom) > 1.0e-12:
      t = wp.clamp((iso - sa) / denom, 0.0, 1.0)
    return acc + pa + (pb - pa) * t, cnt + 1
  return acc, cnt


@wp.kernel
def _extract_vertices(  # noqa: PLR0915
  # In:
  field: wp.array1d[float],
  nx: int,
  ny: int,
  nz: int,
  origin: wp.vec3,
  voxel_size: float,
  iso: float,
  max_verts: int,
  # Out:
  cell_to_vert: wp.array1d[int],
  vert_count: wp.array1d[int],
  vertices: wp.array1d[wp.vec3],
  normals: wp.array1d[wp.vec3],
):
  """Extracts one Surface Nets vertex & analytical gradient normal per sign-changing cell."""
  i, j, k = wp.tid()
  cidx = _flat_idx(i, j, k, ny, nz)
  cell_to_vert[cidx] = -1

  # Keep a 1-voxel outer border empty so closed droplets stay strictly interior to the grid.
  s000 = field[_flat_idx(i, j, k, ny, nz)]
  s100 = field[_flat_idx(i + 1, j, k, ny, nz)]
  s010 = field[_flat_idx(i, j + 1, k, ny, nz)]
  s110 = field[_flat_idx(i + 1, j + 1, k, ny, nz)]
  s001 = field[_flat_idx(i, j, k + 1, ny, nz)]
  s101 = field[_flat_idx(i + 1, j, k + 1, ny, nz)]
  s011 = field[_flat_idx(i, j + 1, k + 1, ny, nz)]
  s111 = field[_flat_idx(i + 1, j + 1, k + 1, ny, nz)]

  mask = int(0)
  if s000 >= iso:
    mask |= 1
  if s100 >= iso:
    mask |= 2
  if s010 >= iso:
    mask |= 4
  if s110 >= iso:
    mask |= 8
  if s001 >= iso:
    mask |= 16
  if s101 >= iso:
    mask |= 32
  if s011 >= iso:
    mask |= 64
  if s111 >= iso:
    mask |= 128

  if mask == 0 or mask == 255:
    return

  acc = wp.vec3(0.0)
  cnt = int(0)
  p000 = wp.vec3(0.0, 0.0, 0.0)
  p100 = wp.vec3(1.0, 0.0, 0.0)
  p010 = wp.vec3(0.0, 1.0, 0.0)
  p110 = wp.vec3(1.0, 1.0, 0.0)
  p001 = wp.vec3(0.0, 0.0, 1.0)
  p101 = wp.vec3(1.0, 0.0, 1.0)
  p011 = wp.vec3(0.0, 1.0, 1.0)
  p111 = wp.vec3(1.0, 1.0, 1.0)

  # 4 X-edges
  acc, cnt = _edge_accum(s000, s100, iso, p000, p100, acc, cnt)
  acc, cnt = _edge_accum(s010, s110, iso, p010, p110, acc, cnt)
  acc, cnt = _edge_accum(s001, s101, iso, p001, p101, acc, cnt)
  acc, cnt = _edge_accum(s011, s111, iso, p011, p111, acc, cnt)
  # 4 Y-edges
  acc, cnt = _edge_accum(s000, s010, iso, p000, p010, acc, cnt)
  acc, cnt = _edge_accum(s100, s110, iso, p100, p110, acc, cnt)
  acc, cnt = _edge_accum(s001, s011, iso, p001, p011, acc, cnt)
  acc, cnt = _edge_accum(s101, s111, iso, p101, p111, acc, cnt)
  # 4 Z-edges
  acc, cnt = _edge_accum(s000, s001, iso, p000, p001, acc, cnt)
  acc, cnt = _edge_accum(s100, s101, iso, p100, p101, acc, cnt)
  acc, cnt = _edge_accum(s010, s011, iso, p010, p011, acc, cnt)
  acc, cnt = _edge_accum(s110, s111, iso, p110, p111, acc, cnt)

  if cnt <= 0:
    return

  local = acc * (1.0 / float(cnt))
  gx = float(i) + local[0]
  gy = float(j) + local[1]
  gz = float(k) + local[2]

  vid = wp.atomic_add(vert_count, 0, 1)
  if vid >= max_verts:
    return

  cell_to_vert[cidx] = vid
  vertices[vid] = origin + wp.vec3(gx, gy, gz) * voxel_size
  # Outward normal points from inside (`phi >= iso`) to outside (`phi < iso`), i.e. `-grad(phi)`.
  g = _trilinear_grad(field, nx, ny, nz, gx, gy, gz)
  g_len = wp.length(g)
  if g_len > 1.0e-12:
    normals[vid] = -g / g_len
  else:
    normals[vid] = wp.vec3(0.0, 0.0, 1.0)


@wp.func
def _emit_quad(
  v0: int,
  v1: int,
  v2: int,
  v3: int,
  flip: bool,
  vertices: wp.array1d[wp.vec3],
  max_tris: int,
  tri_count: wp.array1d[int],
  triangles: wp.array1d[wp.vec3i],
):
  """Emits two outward-wound triangles for quad `(v0, v1, v2, v3)` split on the shorter diagonal."""
  if v0 < 0 or v1 < 0 or v2 < 0 or v3 < 0:
    return
  tid = wp.atomic_add(tri_count, 0, 2)
  if tid + 1 >= max_tris:
    return
  d02 = wp.length_sq(vertices[v2] - vertices[v0])
  d13 = wp.length_sq(vertices[v3] - vertices[v1])
  if d02 <= d13:
    if not flip:
      triangles[tid] = wp.vec3i(v0, v1, v2)
      triangles[tid + 1] = wp.vec3i(v0, v2, v3)
    else:
      triangles[tid] = wp.vec3i(v0, v2, v1)
      triangles[tid + 1] = wp.vec3i(v0, v3, v2)
  else:
    if not flip:
      triangles[tid] = wp.vec3i(v0, v1, v3)
      triangles[tid + 1] = wp.vec3i(v1, v2, v3)
    else:
      triangles[tid] = wp.vec3i(v0, v3, v1)
      triangles[tid + 1] = wp.vec3i(v1, v3, v2)


@wp.kernel
def _extract_triangles(
  # In:
  field: wp.array1d[float],
  cell_to_vert: wp.array1d[int],
  vertices: wp.array1d[wp.vec3],
  nx: int,
  ny: int,
  nz: int,
  iso: float,
  max_tris: int,
  # Out:
  tri_count: wp.array1d[int],
  triangles: wp.array1d[wp.vec3i],
):
  """Emits outward-wound triangles for the 3 minimal edges at interior corner `(i, j, k)`."""
  ii, jj, kk = wp.tid()
  i = ii + 1
  j = jj + 1
  k = kk + 1
  s0 = field[_flat_idx(i, j, k, ny, nz)]
  in0 = s0 >= iso

  # +X edge: (i, j, k) -> (i+1, j, k); outward +X when in0 and not in_x.
  if i < nx - 1:
    in_x = field[_flat_idx(i + 1, j, k, ny, nz)] >= iso
    if in0 != in_x:
      v0 = cell_to_vert[_flat_idx(i, j - 1, k - 1, ny, nz)]
      v1 = cell_to_vert[_flat_idx(i, j, k - 1, ny, nz)]
      v2 = cell_to_vert[_flat_idx(i, j, k, ny, nz)]
      v3 = cell_to_vert[_flat_idx(i, j - 1, k, ny, nz)]
      _emit_quad(v0, v1, v2, v3, not in0, vertices, max_tris, tri_count, triangles)

  # +Y edge: (i, j, k) -> (i, j+1, k); outward +Y when in0 and not in_y.
  if j < ny - 1:
    in_y = field[_flat_idx(i, j + 1, k, ny, nz)] >= iso
    if in0 != in_y:
      v0 = cell_to_vert[_flat_idx(i - 1, j, k - 1, ny, nz)]
      v1 = cell_to_vert[_flat_idx(i - 1, j, k, ny, nz)]
      v2 = cell_to_vert[_flat_idx(i, j, k, ny, nz)]
      v3 = cell_to_vert[_flat_idx(i, j, k - 1, ny, nz)]
      _emit_quad(v0, v1, v2, v3, not in0, vertices, max_tris, tri_count, triangles)

  # +Z edge: (i, j, k) -> (i, j, k+1); outward +Z when in0 and not in_z.
  if k < nz - 1:
    in_z = field[_flat_idx(i, j, k + 1, ny, nz)] >= iso
    if in0 != in_z:
      v0 = cell_to_vert[_flat_idx(i - 1, j - 1, k, ny, nz)]
      v1 = cell_to_vert[_flat_idx(i, j - 1, k, ny, nz)]
      v2 = cell_to_vert[_flat_idx(i, j, k, ny, nz)]
      v3 = cell_to_vert[_flat_idx(i - 1, j, k, ny, nz)]
      _emit_quad(v0, v1, v2, v3, not in0, vertices, max_tris, tri_count, triangles)


@wp.kernel
def _clear_tail(
  # In:
  tri_count: wp.array1d[int],
  # Out:
  triangles: wp.array1d[wp.vec3i],
):
  """Collapses unused tail triangles `triangles[tri_count[0]:]` to `(0, 0, 0)` (launched strictly
  after `_clamp_counts_only` so `tri_count[0]` is read-only with zero GPU data race)."""
  t = wp.tid()
  if t >= tri_count[0]:
    triangles[t] = wp.vec3i(0, 0, 0)


@wp.kernel
def _clamp_counts_only(
  max_verts: int,
  max_tris: int,
  vert_count: wp.array1d[int],
  tri_count: wp.array1d[int],
):
  """Clamps device vertex and triangle counters to buffer capacities (even triangle count because
  `_emit_quad` always emits pairs and skips the trailing odd slot)."""
  if vert_count[0] > max_verts:
    vert_count[0] = max_verts
  even_tris = max_tris - (max_tris & 1)
  if tri_count[0] > even_tris:
    tri_count[0] = even_tris


@wp.kernel
def _accum_laplacian(
  # In:
  vertices: wp.array1d[wp.vec3],
  triangles: wp.array1d[wp.vec3i],
  tri_count: wp.array1d[int],
  # Out:
  nbr_sum: wp.array1d[wp.vec3],
  nbr_deg: wp.array1d[int],
):
  """Accumulates 1-ring neighbor vertex sums and degrees per triangle for Taubin smoothing."""
  t = wp.tid()
  if t >= tri_count[0]:
    return
  tri = triangles[t]
  i0 = tri[0]
  i1 = tri[1]
  i2 = tri[2]
  if i0 == i1 or i1 == i2 or i2 == i0:
    return
  v0 = vertices[i0]
  v1 = vertices[i1]
  v2 = vertices[i2]
  wp.atomic_add(nbr_sum, i0, v1 + v2)
  wp.atomic_add(nbr_deg, i0, 2)
  wp.atomic_add(nbr_sum, i1, v0 + v2)
  wp.atomic_add(nbr_deg, i1, 2)
  wp.atomic_add(nbr_sum, i2, v0 + v1)
  wp.atomic_add(nbr_deg, i2, 2)


@wp.kernel
def _apply_taubin_step(
  # In:
  vert_count: wp.array1d[int],
  factor: float,
  # Out:
  vertices: wp.array1d[wp.vec3],
  nbr_sum: wp.array1d[wp.vec3],
  nbr_deg: wp.array1d[int],
):
  """Applies one Taubin displacement step `v += factor * (mean(nbrs) - v)` and clears scratch."""
  i = wp.tid()
  if i < vert_count[0]:
    deg = nbr_deg[i]
    if deg > 0:
      v = vertices[i]
      mean = nbr_sum[i] * (1.0 / float(deg))
      vertices[i] = v + (mean - v) * factor
  nbr_sum[i] = wp.vec3(0.0)
  nbr_deg[i] = 0


@wp.kernel
def _project_iso_and_normals(
  # In:
  field: wp.array1d[float],
  nx: int,
  ny: int,
  nz: int,
  origin: wp.vec3,
  voxel_size: float,
  iso: float,
  vert_count: wp.array1d[int],
  # Out:
  vertices: wp.array1d[wp.vec3],
  normals: wp.array1d[wp.vec3],
):
  """Projects smoothed vertices back onto the `phi = iso` surface via 1 clamped Newton step and
  re-evaluates analytic outward normals `-grad(phi) / ||grad(phi)||`."""
  i = wp.tid()
  if i >= vert_count[0]:
    return
  inv_v = 1.0 / voxel_size
  v = vertices[i]
  g = (v - origin) * inv_v
  val = _trilinear_value(field, nx, ny, nz, g[0], g[1], g[2])
  grad = _trilinear_grad(field, nx, ny, nz, g[0], g[1], g[2])
  g2 = wp.dot(grad, grad)
  if g2 > 1.0e-12:
    step = grad * ((iso - val) / g2)
    step_len = wp.length(step)
    if step_len > 0.5:
      step = step * (0.5 / step_len)
    g = g + step
    vertices[i] = origin + g * voxel_size
  grad2 = _trilinear_grad(field, nx, ny, nz, g[0], g[1], g[2])
  g_len = wp.length(grad2)
  if g_len > 1.0e-12:
    normals[i] = -grad2 / g_len


@wp.kernel
def _copy_to_flex_vertices(
  # In:
  vertices: wp.array1d[wp.vec3],
  vert_count: wp.array1d[int],
  worldid: int,
  vertadr: int,
  # Out:
  flex_vert: wp.array2d[wp.vec3],
):
  """Writes extracted liquid vertices into `flex_vert[worldid, vertadr : vertadr + count]`."""
  i = wp.tid()
  n = vert_count[0]
  if i < n:
    flex_vert[worldid, vertadr + i] = vertices[i]
  elif n > 0:
    flex_vert[worldid, vertadr + i] = vertices[0]
  else:
    flex_vert[worldid, vertadr + i] = wp.vec3(0.0)


@wp.kernel
def _copy_world_mesh(
  # In:
  src_verts: wp.array1d[wp.vec3],
  src_norms: wp.array1d[wp.vec3],
  src_tris: wp.array1d[wp.vec3i],
  src_vc: wp.array1d[int],
  src_tc: wp.array1d[int],
  worldid: int,
  max_verts: int,
  max_tris: int,
  # Out:
  dst_verts: wp.array2d[wp.vec3],
  dst_norms: wp.array2d[wp.vec3],
  dst_tris: wp.array2d[wp.vec3i],
  dst_vc: wp.array1d[int],
  dst_tc: wp.array1d[int],
):
  """Copies one world's extracted mesh into batched output arrays without host sync."""
  idx = wp.tid()
  if idx == 0:
    dst_vc[worldid] = src_vc[0]
    dst_tc[worldid] = src_tc[0]
  if idx < max_verts:
    dst_verts[worldid, idx] = src_verts[idx]
    dst_norms[worldid, idx] = src_norms[idx]
  if idx < max_tris:
    dst_tris[worldid, idx] = src_tris[idx]


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class LiquidMesherConfig:
  """Configuration for `LiquidMesher`.

  Attributes:
    grid_min: lower corner of the 3D extraction domain in world meters.
    grid_max: upper corner of the 3D extraction domain in world meters.
    voxel_size: uniform voxel spacing [m].
    particle_radius: default particle radius `r` [m] when per-particle radii are not passed.
    support_scale: kernel support radius multiplier (`h = support_scale * r`).
    iso_level: scalar field iso-surface level (`phi >= iso_level` is inside fluid).
    anisotropy: enable Yu & Turk (2013) anisotropic neighborhood covariance splatting.
    anisotropy_lambda: Laplacian position smoothing factor in `[0, 1]`.
    anisotropy_kr: maximum singular-value stretch ratio clamp (`>= 1.0`).
    anisotropy_ne: minimum neighbor count to activate anisotropic stretching.
    smooth_passes: number of separable 3D `[0.25, 0.5, 0.25]` scalar-field blur passes.
    max_particles: preallocated particle capacity for anisotropic binning scratch buffers.
    max_vertices: preallocated vertex buffer capacity (None: derived from grid surface area).
    max_triangles: preallocated triangle buffer capacity (None: `2 * max_vertices`).
    clear_tail: collapse unused triangles `triangles[tri_count:]` to `(0, 0, 0)` on device.
  """

  grid_min: tuple[float, float, float] = (-1.0, -1.0, -1.0)
  grid_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
  voxel_size: float = 0.04
  particle_radius: float = 0.05
  support_scale: float = 2.0
  iso_level: float = 0.35
  anisotropy: bool = True
  anisotropy_lambda: float = 0.5
  anisotropy_kr: float = 4.0
  anisotropy_ne: int = 8
  smooth_passes: int = 1
  max_particles: int = 65536
  max_vertices: int | None = None
  max_triangles: int | None = None
  clear_tail: bool = True

  def __post_init__(self) -> None:
    """Validates grid dimensions, kernel parameters, and capacities."""
    if self.voxel_size <= 0.0:
      raise ValueError(f"voxel_size must be > 0, got {self.voxel_size}")
    if self.particle_radius <= 0.0:
      raise ValueError(f"particle_radius must be > 0, got {self.particle_radius}")
    if self.support_scale <= 0.0:
      raise ValueError(f"support_scale must be > 0, got {self.support_scale}")
    if self.iso_level <= 0.0:
      raise ValueError(f"iso_level must be > 0, got {self.iso_level}")
    for a, (lo, hi) in enumerate(zip(self.grid_min, self.grid_max, strict=True)):
      if hi <= lo:
        raise ValueError(f"grid_max[{a}] ({hi}) must exceed grid_min[{a}] ({lo})")
    if self.smooth_passes < 0:
      raise ValueError(f"smooth_passes must be >= 0, got {self.smooth_passes}")
    if self.max_particles < 1:
      raise ValueError(f"max_particles must be >= 1, got {self.max_particles}")


@final
@dataclasses.dataclass(frozen=True, slots=True)
class LiquidMesh:
  """Device buffers holding one extracted watertight liquid triangle mesh.

  Attributes:
    vertices: `(max_vertices,)` world-space `wp.vec3` vertex positions.
    normals: `(max_vertices,)` smooth unit outward `wp.vec3` vertex normals.
    triangles: `(max_triangles,)` outward CCW `wp.vec3i` triangle vertex indices.
    vertex_count: `(1,)` int32 active vertex count on device.
    triangle_count: `(1,)` int32 active triangle count on device.
  """

  vertices: wp.array1d[wp.vec3]
  normals: wp.array1d[wp.vec3]
  triangles: wp.array1d[wp.vec3i]
  vertex_count: wp.array1d[int]
  triangle_count: wp.array1d[int]

  def to_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Copies the active `(vertices, triangles, normals)` slice to host float32/int32 arrays."""
    nv = int(_host_copy(self.vertex_count)[0])
    nt = int(_host_copy(self.triangle_count)[0])
    verts = np.asarray(_host_copy(self.vertices)[:nv], dtype=np.float32).reshape(-1, 3)
    tris = np.asarray(_host_copy(self.triangles)[:nt], dtype=np.int32).reshape(-1, 3)
    norms = np.asarray(_host_copy(self.normals)[:nv], dtype=np.float32).reshape(-1, 3)
    return verts, tris, norms


@final
@dataclasses.dataclass(frozen=True, slots=True)
class BatchedLiquidMesh:
  """Device buffers holding `nworld` extracted watertight liquid meshes."""

  vertices: wp.array2d[wp.vec3]
  normals: wp.array2d[wp.vec3]
  triangles: wp.array2d[wp.vec3i]
  vertex_count: wp.array1d[int]
  triangle_count: wp.array1d[int]


def water_material(
  *,
  ior: float = WATER_IOR,
  roughness: float = WATER_ROUGHNESS,
  tint: tuple[float, float, float] = WATER_TINT,
  name: str = "liquid_water",
) -> Material:
  """Returns a refractive Raywarp OpenPBR water material (`transmission=1.0`, `ior=1.333`)."""
  return Material(
    base_color=tint,
    specular_roughness=roughness,
    specular_ior=ior,
    transmission_weight=1.0,
    transmission_color=tint,
    geometry_thin_walled=False,
    name=name,
  )


def add_liquid_mesh(
  builder: SceneBuilder,
  mesh: LiquidMesh,
  *,
  material: MaterialId | Material | None = None,
  medium_priority: int = 0,
  xform: XformLike = None,
  name: str = "liquid",
) -> tuple[MeshId, InstanceId]:
  """Adds an extracted `LiquidMesh` (with smooth vertex normals) into `builder`.

  In Raywarp's 2-slot nested dielectric solver (`layer.py`), higher `medium_priority` wins in
  overlapping regions. Keep `medium_priority=0` for standalone water, or give an enclosing glass
  vessel a strictly higher priority than the liquid inside it (e.g. glass=2, liquid=1). When
  `material` is a `Material` (or omitted, creating `water_material`) and `medium_priority != 0`,
  registers `medium_priority` in `builder.meta["surface_ext"]`.
  """
  verts, tris, norms = mesh.to_numpy()
  if len(tris) == 0:
    raise ValueError("add_liquid_mesh: extracted liquid mesh has zero triangles")
  mat_name: str | None = None
  if material is None:
    mat_obj = water_material(name=f"{name}_water")
    mat_id = builder.add_material(mat_obj)
    mat_name = mat_obj.name
  elif isinstance(material, Material):
    if not material.name and medium_priority != 0:
      material = dataclasses.replace(material, name=f"{name}_liquid_mat")
    mat_id = builder.add_material(material)
    mat_name = material.name or None
  else:
    mat_id = material
  if mat_name is not None and medium_priority != 0:
    ext_meta = builder.meta.get("surface_ext")
    if not isinstance(ext_meta, dict):
      ext_meta = {}
      builder.meta["surface_ext"] = ext_meta
    entry = ext_meta.get(mat_name)
    if not isinstance(entry, dict):
      entry = {}
      ext_meta[mat_name] = entry
    entry["medium_priority"] = medium_priority
  mesh_id = builder.add_mesh(verts, tris, normals=norms)
  inst_id = builder.add_instance(InstanceKind.MESH, mesh=mesh_id, material=mat_id, xform=xform, path=f"/{name}")
  return mesh_id, inst_id


@final
class LiquidMesher:
  """Zero-sync pure-Warp SPH/MPM liquid mesher with preallocated scratch & output buffers."""

  def __init__(self, config: LiquidMesherConfig | None = None, *, device: wp.Device | str | None = None) -> None:
    """Preallocates 3D grid, anisotropic binning, and Surface Nets output buffers on `device`."""
    self.config = LiquidMesherConfig() if config is None else config
    self.device = wp.get_device() if device is None else wp.get_device(device)

    c = self.config
    # Pad by at least `ceil(h_max / voxel_size) + 1` (plus smoothing margin) so even particles on
    # `[grid_min, grid_max]` keep their support strictly interior to the Dirichlet-0 shell.
    h_max = c.particle_radius * c.support_scale * (_MAX_ANISO_STRETCH if c.anisotropy else 1.0)
    pad_voxels = max(2, math.ceil(h_max / c.voxel_size) + 1 + c.smooth_passes)
    pad = float(pad_voxels) * c.voxel_size
    self.origin = wp.vec3(c.grid_min[0] - pad, c.grid_min[1] - pad, c.grid_min[2] - pad)
    span = [c.grid_max[a] - c.grid_min[a] + 2.0 * pad for a in range(3)]
    self.nx = max(math.ceil(span[0] / c.voxel_size) + 1, 5)
    self.ny = max(math.ceil(span[1] / c.voxel_size) + 1, 5)
    self.nz = max(math.ceil(span[2] / c.voxel_size) + 1, 5)
    self.ncell = self.nx * self.ny * self.nz

    surf_est = min(self.ncell, 2 * (self.nx * self.ny + self.ny * self.nz + self.nz * self.nx))
    self.max_vertices = max(c.max_vertices if c.max_vertices is not None else surf_est, 16)
    self.max_triangles = max(c.max_triangles if c.max_triangles is not None else 2 * self.max_vertices, 32)

    dev = self.device
    self._field_a = wp.zeros(self.ncell, dtype=float, device=dev)
    self._field_b = wp.zeros(self.ncell, dtype=float, device=dev)
    self._cell_to_vert = wp.full(self.ncell, -1, dtype=int, device=dev)
    self._vert_count = wp.zeros(1, dtype=int, device=dev)
    self._tri_count = wp.zeros(1, dtype=int, device=dev)
    self._vertices = wp.zeros(self.max_vertices, dtype=wp.vec3, device=dev)
    self._normals = wp.zeros(self.max_vertices, dtype=wp.vec3, device=dev)
    self._triangles = wp.zeros(self.max_triangles, dtype=wp.vec3i, device=dev)
    self._smooth_sum = wp.zeros(self.max_vertices, dtype=wp.vec3, device=dev)
    self._smooth_deg = wp.zeros(self.max_vertices, dtype=int, device=dev)
    self._dummy_radii = wp.zeros(1, dtype=float, device=dev)

    # Coarse 3D bin grid for O(N) Yu & Turk anisotropic neighbor lookup (cell width = 2 * h).
    bin_size = max(2.0 * c.particle_radius * c.support_scale, c.voxel_size)
    self._inv_bin_size = 1.0 / bin_size
    self._bx = max(math.ceil(span[0] / bin_size) + 1, 1)
    self._by = max(math.ceil(span[1] / bin_size) + 1, 1)
    self._bz = max(math.ceil(span[2] / bin_size) + 1, 1)
    self._bin_head = wp.full(self._bx * self._by * self._bz, -1, dtype=int, device=dev)
    self._particle_next = wp.full(c.max_particles, -1, dtype=int, device=dev)
    self._smooth_pos = wp.zeros(c.max_particles, dtype=wp.vec3, device=dev)
    self._aniso_g = wp.zeros(c.max_particles, dtype=wp.mat33, device=dev)

    # Optional lazy batched buffers (allocated once for a given `nworld`).
    self._batched_nworld = 0
    self._batched: BatchedLiquidMesh | None = None

  @property
  def grid_shape(self) -> tuple[int, int, int]:
    """`(nx, ny, nz)` voxel grid resolution."""
    return (self.nx, self.ny, self.nz)

  @property
  def mesh(self) -> LiquidMesh:
    """View over the preallocated single-world mesh device buffers."""
    return LiquidMesh(
      vertices=self._vertices,
      normals=self._normals,
      triangles=self._triangles,
      vertex_count=self._vert_count,
      triangle_count=self._tri_count,
    )

  def _as_positions(self, positions: wp.array | np.ndarray) -> wp.array1d[wp.vec3]:
    """Normalizes `(N, 3)` host or device positions into a 1D `wp.vec3` array on `self.device`."""
    if isinstance(positions, wp.array):
      if positions.ndim == 1 and positions.dtype == wp.vec3:
        return positions if positions.device == self.device else positions.to(self.device)
      arr = _host_copy(positions)
    else:
      arr = positions
    pts = np.ascontiguousarray(np.asarray(arr, dtype=np.float32).reshape(-1, 3))
    return wp.array(pts, dtype=wp.vec3, device=self.device)

  def _as_radii(self, radii: wp.array | np.ndarray | None, n_particles: int) -> tuple[wp.array1d[float], int]:
    """Returns `(radii_array, use_per_radius)` on `self.device`."""
    if radii is None:
      return self._dummy_radii, 0
    if isinstance(radii, wp.array):
      arr = radii if radii.device == self.device else radii.to(self.device)
      if arr.shape[0] < n_particles:
        raise ValueError(f"radii length {arr.shape[0]} < particle count {n_particles}")
      return arr, 1
    host = np.ascontiguousarray(np.asarray(radii, dtype=np.float32).reshape(-1))
    if host.shape[0] < n_particles:
      raise ValueError(f"radii length {host.shape[0]} < particle count {n_particles}")
    return wp.array(host, dtype=float, device=self.device), 1

  def update(
    self,
    positions: wp.array | np.ndarray,
    radii: wp.array | np.ndarray | None = None,
    *,
    n_particles: int | None = None,
  ) -> LiquidMesh:
    """Extracts a smooth watertight liquid mesh from `(N, 3)` particles with zero D2H host syncs.

    Pass a preallocated device `wp.array` of `wp.vec3` for steady-state zero-allocation updates.
    """
    pos_arr = self._as_positions(positions)
    count = int(pos_arr.shape[0]) if n_particles is None else n_particles
    if count < 0 or count > pos_arr.shape[0]:
      raise ValueError(f"n_particles={count} outside [0, {pos_arr.shape[0]}]")
    rad_arr, use_per_r = self._as_radii(radii, count)
    c = self.config
    dev = self.device

    self._field_a.zero_()
    self._vert_count.zero_()
    self._tri_count.zero_()

    if count > 0:
      if c.anisotropy:
        if count > self._particle_next.shape[0]:
          raise ValueError(f"particle count {count} exceeds LiquidMesherConfig.max_particles={self._particle_next.shape[0]}")
        self._bin_head.fill_(-1)
        wp.launch(
          _bin_particles,
          dim=count,
          inputs=[pos_arr, count, self.origin, self._inv_bin_size, self._bx, self._by, self._bz],
          outputs=[self._bin_head, self._particle_next],
          device=dev,
        )
        wp.launch(
          _compute_anisotropy,
          dim=count,
          inputs=[
            pos_arr,
            rad_arr,
            use_per_r,
            c.particle_radius,
            c.support_scale,
            count,
            self.origin,
            self._inv_bin_size,
            self._bx,
            self._by,
            self._bz,
            self._bin_head,
            self._particle_next,
            c.anisotropy_lambda,
            c.anisotropy_kr,
            c.anisotropy_ne,
          ],
          outputs=[self._smooth_pos, self._aniso_g],
          device=dev,
        )
        wp.launch(
          _splat_anisotropic,
          dim=count,
          inputs=[
            self._smooth_pos,
            self._aniso_g,
            rad_arr,
            use_per_r,
            c.particle_radius,
            c.support_scale,
            count,
            self.origin,
            c.voxel_size,
            self.nx,
            self.ny,
            self.nz,
          ],
          outputs=[self._field_a],
          device=dev,
        )
      else:
        wp.launch(
          _splat_isotropic,
          dim=count,
          inputs=[
            pos_arr,
            rad_arr,
            use_per_r,
            c.particle_radius,
            c.support_scale,
            count,
            self.origin,
            c.voxel_size,
            self.nx,
            self.ny,
            self.nz,
          ],
          outputs=[self._field_a],
          device=dev,
        )

    active_field = self._field_a
    scratch_field = self._field_b
    for _ in range(c.smooth_passes):
      for axis in range(3):
        wp.launch(
          _blur_axis,
          dim=(self.nx, self.ny, self.nz),
          inputs=[active_field, self.nx, self.ny, self.nz, axis],
          outputs=[scratch_field],
          device=dev,
        )
        active_field, scratch_field = scratch_field, active_field

    wp.launch(
      _extract_vertices,
      dim=(self.nx - 1, self.ny - 1, self.nz - 1),
      inputs=[active_field, self.nx, self.ny, self.nz, self.origin, c.voxel_size, c.iso_level, self.max_vertices],
      outputs=[self._cell_to_vert, self._vert_count, self._vertices, self._normals],
      device=dev,
    )
    wp.launch(
      _extract_triangles,
      dim=(self.nx - 2, self.ny - 2, self.nz - 2),
      inputs=[active_field, self._cell_to_vert, self._vertices, self.nx, self.ny, self.nz, c.iso_level, self.max_triangles],
      outputs=[self._tri_count, self._triangles],
      device=dev,
    )
    wp.launch(
      _clamp_counts_only,
      dim=1,
      inputs=[self.max_vertices, self.max_triangles],
      outputs=[self._vert_count, self._tri_count],
      device=dev,
    )
    # 2-pass volume-preserving GPU Taubin smoothing (lambda=0.5, mu=-0.53) + 1 Newton
    # iso-projection step + analytic `-grad(phi) / ||grad(phi)||` normal re-evaluation.
    self._smooth_sum.zero_()
    self._smooth_deg.zero_()
    for _ in range(2):
      for factor in (0.5, -0.53):
        wp.launch(
          _accum_laplacian,
          dim=self.max_triangles,
          inputs=[self._vertices, self._triangles, self._tri_count],
          outputs=[self._smooth_sum, self._smooth_deg],
          device=dev,
        )
        wp.launch(
          _apply_taubin_step,
          dim=self.max_vertices,
          inputs=[self._vert_count, factor],
          outputs=[self._vertices, self._smooth_sum, self._smooth_deg],
          device=dev,
        )
    wp.launch(
      _project_iso_and_normals,
      dim=self.max_vertices,
      inputs=[active_field, self.nx, self.ny, self.nz, self.origin, c.voxel_size, c.iso_level, self._vert_count],
      outputs=[self._vertices, self._normals],
      device=dev,
    )
    if c.clear_tail:
      wp.launch(
        _clear_tail,
        dim=self.max_triangles,
        inputs=[self._tri_count],
        outputs=[self._triangles],
        device=dev,
      )
    return self.mesh

  def update_batched(
    self,
    positions: wp.array | np.ndarray,
    radii: wp.array | np.ndarray | None = None,
  ) -> BatchedLiquidMesh:
    """Extracts watertight liquid meshes for batched `(B, N, 3)` worlds with zero D2H syncs."""
    if isinstance(positions, wp.array):
      if positions.ndim == 2 and positions.dtype == wp.vec3:
        pos_2d = positions if positions.device == self.device else positions.to(self.device)
      else:
        host = np.ascontiguousarray(np.asarray(_host_copy(positions), dtype=np.float32))
        if host.ndim != 3 or host.shape[2] != 3:
          raise ValueError(f"batched positions must have shape (B, N, 3), got {host.shape}")
        pos_2d = wp.array(host, dtype=wp.vec3, device=self.device)
    else:
      host = np.ascontiguousarray(np.asarray(positions, dtype=np.float32))
      if host.ndim != 3 or host.shape[2] != 3:
        raise ValueError(f"batched positions must have shape (B, N, 3), got {host.shape}")
      pos_2d = wp.array(host, dtype=wp.vec3, device=self.device)

    nworld = int(pos_2d.shape[0])
    rad_2d: wp.array2d[float] | None = None
    if radii is not None:
      if isinstance(radii, wp.array) and radii.ndim == 2:
        rad_2d = radii if radii.device == self.device else radii.to(self.device)
      else:
        r_host = np.ascontiguousarray(np.asarray(_host_copy(radii) if isinstance(radii, wp.array) else radii, dtype=np.float32))
        rad_2d = wp.array(r_host, dtype=float, device=self.device)

    if self._batched is None or self._batched_nworld != nworld:
      dev = self.device
      self._batched_nworld = nworld
      self._batched = BatchedLiquidMesh(
        vertices=wp.zeros((nworld, self.max_vertices), dtype=wp.vec3, device=dev),
        normals=wp.zeros((nworld, self.max_vertices), dtype=wp.vec3, device=dev),
        triangles=wp.zeros((nworld, self.max_triangles), dtype=wp.vec3i, device=dev),
        vertex_count=wp.zeros(nworld, dtype=int, device=dev),
        triangle_count=wp.zeros(nworld, dtype=int, device=dev),
      )

    copy_dim = max(self.max_vertices, self.max_triangles)
    for w in range(nworld):
      row_pos = cast(wp.array1d[wp.vec3], pos_2d[w])
      row_rad = None if rad_2d is None else cast(wp.array1d[float], rad_2d[w])
      self.update(row_pos, row_rad)
      wp.launch(
        _copy_world_mesh,
        dim=copy_dim,
        inputs=[
          self._vertices,
          self._normals,
          self._triangles,
          self._vert_count,
          self._tri_count,
          w,
          self.max_vertices,
          self.max_triangles,
        ],
        outputs=[
          self._batched.vertices,
          self._batched.normals,
          self._batched.triangles,
          self._batched.vertex_count,
          self._batched.triangle_count,
        ],
        device=self.device,
      )
    return self._batched

  def write_flex_vertices(
    self,
    flex_vert: wp.array2d[wp.vec3],
    *,
    worldid: int = 0,
    vertadr: int = 0,
    vertnum: int | None = None,
  ) -> None:
    """Copies the latest extracted vertices into a Raywarp `flex.vert` slot without host sync."""
    count = self.max_vertices if vertnum is None else vertnum
    wp.launch(
      _copy_to_flex_vertices,
      dim=count,
      inputs=[self._vertices, self._vert_count, worldid, vertadr],
      outputs=[flex_vert],
      device=self.device,
    )
