"""Solid-angle density for direct sampling of a linear lat-long environment."""

from __future__ import annotations

import numpy as np
import warp as wp

from raywarp.core.shade.environment import latlong


@wp.struct
class Distribution:
  rows: wp.array1d[float]
  columns: wp.array2d[float]


def distribution(rgb: np.ndarray, device: wp.Device) -> Distribution:
  """Build row and conditional column CDFs from the same linear map that emission will evaluate."""
  rgb = np.asarray(rgb)
  h, w = rgb.shape[:2]
  weight = np.abs(rgb[..., :3]).mean(axis=-1, dtype=np.float64)
  out = Distribution()
  if np.all(weight == weight[0, 0]):
    return out
  theta = np.pi * (np.arange(h, dtype=np.float64) + 0.5) / h
  row_weight = weight.sum(1) * np.sin(theta)
  row_cdf = np.r_[0.0, row_weight.cumsum() / row_weight.sum()]
  sums = weight.sum(1)
  columns = np.empty((h, w + 1), np.float64)
  columns[:, 0] = 0
  columns[:, 1:] = weight.cumsum(axis=1) / np.where(sums > 0.0, sums, 1.0)[:, None]
  row_cdf[-1] = 1.0
  columns[:, -1] = 1.0
  out.rows = wp.array(row_cdf.astype(np.float32), dtype=wp.float32, device=device)
  out.columns = wp.array(columns.astype(np.float32), dtype=wp.float32, device=device)
  return out


@wp.func
def row_of(table: wp.array1d[float], sample: float) -> tuple[int, float]:
  lo = int(0)
  hi = table.shape[0] - 1
  while lo + 1 < hi:
    mid = (lo + hi) // 2
    if table[mid] <= sample:
      lo = mid
    else:
      hi = mid
  fraction = (sample - table[lo]) / wp.max(table[lo + 1] - table[lo], 1.0e-30)
  return lo, (float(lo) + fraction) / float(table.shape[0] - 1)


@wp.func
def column_of(table: wp.array2d[float], row: int, sample: float) -> float:
  lo = int(0)
  hi = table.shape[1] - 1
  while lo + 1 < hi:
    mid = (lo + hi) // 2
    if table[row, mid] <= sample:
      lo = mid
    else:
      hi = mid
  fraction = (sample - table[row, lo]) / wp.max(table[row, lo + 1] - table[row, lo], 1.0e-30)
  return (float(lo) + fraction) / float(table.shape[1] - 1)


@wp.func
def density(dist: Distribution, direction: wp.vec3) -> float:
  if dist.rows.shape[0] == 0:
    return wp.static(1.0 / (4.0 * wp.pi))
  uv = latlong.direction_to_uv(direction, 0.0)
  h = dist.rows.shape[0] - 1
  w = dist.columns.shape[1] - 1
  row = wp.min(int(uv[1] * float(h)), h - 1)
  col = wp.min(int(uv[0] * float(w)), w - 1)
  joint = (dist.rows[row + 1] - dist.rows[row]) * (dist.columns[row, col + 1] - dist.columns[row, col])
  sin_theta = wp.sqrt(direction[0] * direction[0] + direction[1] * direction[1])
  if sin_theta <= 0.0:
    return 0.0
  return joint * float(h * w) / (2.0 * wp.pi * wp.pi * sin_theta)


@wp.func
def sample(dist: Distribution, u: wp.vec2) -> wp.vec3:
  if dist.rows.shape[0] == 0:
    z = 1.0 - 2.0 * u[1]
    r = wp.sqrt(wp.max(0.0, 1.0 - z * z))
    phi = 2.0 * wp.pi * u[0]
    return wp.vec3(r * wp.cos(phi), r * wp.sin(phi), z)
  row, v = row_of(dist.rows, u[1])
  x = column_of(dist.columns, row, u[0])
  return latlong.uv_to_direction(wp.vec2(x, v))
