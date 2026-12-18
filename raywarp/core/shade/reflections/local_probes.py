"""Local Box-Projected Reflection Probes: Lagarde (2012) parallax-corrected specular probes for
indoor glossy surfaces (`128x64x6` GGX prefiltered equirectangular stacks, ~640 KB per probe).

Supports both authored probes (`LocalProbeSpec`) and automatic cavity placement
(`auto_place_probes`). `LocalProbeTable` is passed into `EnvironmentArrays.local_probes` as a
1-element device array (+56 B in `LaunchParams`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp.core.shade.environment import envmap
from raywarp.core.shade.materials import brdf
from raywarp.scene.images.latlong import latlong_directions

if TYPE_CHECKING:
  from shape_extensions import IntVar

wp.set_module_options({"enable_backward": False})

# Resolution of each local reflection probe's equirectangular radiance map (prefiltered into
# 128 x 64 x 6 GGX mip stack: ~640 KB per probe in float16 RGBA).
LOCAL_PROBE_WIDTH: Final = 128
LOCAL_PROBE_HEIGHT: Final = 64
LOCAL_PROBE_LEVELS: Final = 6
# Default smooth boundary fade margin as a fraction of the smallest box half-extent.
DEFAULT_BLEND_FRACTION: Final = 0.15


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class LocalProbeSpec:
  """Authored or auto-placed local box-projected reflection probe specification.

  Attributes:
    pos: world-space probe capture center `(x, y, z)` [m].
    box_min: world-space lower corner of the parallax projection box [m].
    box_max: world-space upper corner of the parallax projection box [m].
    blend_margin: interior edge fade width [m] (None: `DEFAULT_BLEND_FRACTION` of min half-extent).
  """

  pos: tuple[float, float, float]
  box_min: tuple[float, float, float]
  box_max: tuple[float, float, float]
  blend_margin: float | None = None


@wp.struct
class LocalProbe:
  """Device descriptor for one box-projected local reflection probe."""

  pos: wp.vec3
  box_min: wp.vec3
  box_max: wp.vec3
  blend_margin: float
  index: int


@wp.struct
class LocalProbeTable:
  """Device table of local box-projected reflection probes (stored behind a 1-element device array
  in `EnvironmentArrays.local_probes` for +56 B in `LaunchParams`)."""

  probes: wp.array1d[LocalProbe]
  nprobe: int
  radiance: wp.array1d[wp.Texture2D]
  prefiltered: wp.array1d[wp.Texture3D]
  scale: wp.array1d[float]


_NO_LOCAL_PROBES_CACHE: dict[str, tuple[wp.array[LocalProbeTable, [1]], object]] = {}


def no_local_probes(device: wp.Device) -> wp.array[LocalProbeTable, [1]]:
  """Placeholder 1-element empty `LocalProbeTable` array on `device` (cached so backing GPU
  buffers stay alive and never become dangling pointers inside `LocalProbeTable`)."""
  key = str(device)
  cached = _NO_LOCAL_PROBES_CACHE.get(key)
  if cached is not None:
    return cached[0]
  empty = envmap.empty_environments(device=device)
  probes = wp.zeros(1, dtype=LocalProbe, device=device)
  t = LocalProbeTable()
  t.probes = probes
  t.nprobe = 0
  t.radiance = empty.radiance
  t.prefiltered = empty.prefiltered
  t.scale = empty.scale
  buf = wp.array([t], dtype=LocalProbeTable, device=device)
  _NO_LOCAL_PROBES_CACHE[key] = (buf, (empty, probes, t))
  return buf


@wp.func(inline=True)
def parallax_box_direction(
  # In:
  point: wp.vec3,
  direction: wp.vec3,
  probe_pos: wp.vec3,
  box_min: wp.vec3,
  box_max: wp.vec3,
) -> wp.vec3:
  """Lagarde (2012) parallax-corrected box projection (~12 ALU ops): intersects ray
  `(point, direction)` against axis-aligned box `[box_min, box_max]` and returns the unit vector
  from `probe_pos` to that intersection point."""
  dx = wp.where(wp.abs(direction[0]) > 1.0e-7, direction[0], 1.0)
  dy = wp.where(wp.abs(direction[1]) > 1.0e-7, direction[1], 1.0)
  dz = wp.where(wp.abs(direction[2]) > 1.0e-7, direction[2], 1.0)
  tx = wp.where(
    wp.abs(direction[0]) > 1.0e-7, wp.max((box_max[0] - point[0]) / dx, (box_min[0] - point[0]) / dx), 1.0e30
  )
  ty = wp.where(
    wp.abs(direction[1]) > 1.0e-7, wp.max((box_max[1] - point[1]) / dy, (box_min[1] - point[1]) / dy), 1.0e30
  )
  tz = wp.where(
    wp.abs(direction[2]) > 1.0e-7, wp.max((box_max[2] - point[2]) / dz, (box_min[2] - point[2]) / dz), 1.0e30
  )
  dist = wp.max(wp.min(tx, wp.min(ty, tz)), 0.0)
  hit_p = point + direction * dist
  delta = hit_p - probe_pos
  length = wp.length(delta)
  return wp.where(length > 1.0e-6, delta / wp.max(length, 1.0e-6), direction)


@wp.func(inline=True)
def box_blend_weight(
  # In:
  point: wp.vec3,
  box_min: wp.vec3,
  box_max: wp.vec3,
  margin: float,
) -> float:
  """Smooth `[0, 1]` influence weight of a box probe at `point` (0 outside `[box_min, box_max]`,
  smoothstepped over `margin` inside each face)."""
  dx = wp.min(point[0] - box_min[0], box_max[0] - point[0])
  dy = wp.min(point[1] - box_min[1], box_max[1] - point[1])
  dz = wp.min(point[2] - box_min[2], box_max[2] - point[2])
  d = wp.min(dx, wp.min(dy, dz))
  if d <= 0.0:
    return 0.0
  if margin <= 1.0e-6 or d >= margin:
    return 1.0
  t = d / margin
  return t * t * (3.0 - 2.0 * t)


@wp.func(inline=True)
def sample_local_probes(
  # Model:
  table: LocalProbeTable,
  # In:
  point: wp.vec3,
  normal: wp.vec3,
  view: wp.vec3,
  alpha: float,
  perceptual_roughness: float,
  spread: float,
) -> tuple[wp.vec3, float]:
  """Evaluates all local box-projected reflection probes covering `point`, returning
  `(radiance, total_weight)` with `total_weight in [0, 1]`."""
  if table.nprobe <= 0:
    return wp.vec3(0.0), 0.0
  dominant = brdf.dominant_direction(view, normal, alpha)
  acc = wp.vec3(0.0)
  wsum = float(0.0)
  for k in range(table.nprobe):
    pr = table.probes[k]
    w = box_blend_weight(point, pr.box_min, pr.box_max, pr.blend_margin)
    if w <= 0.0:
      continue
    d_corr = parallax_box_direction(point, dominant, pr.pos, pr.box_min, pr.box_max)
    idx = pr.index
    rad = envmap.sample_specular(table.radiance[idx], table.prefiltered[idx], d_corr, 0.0, perceptual_roughness, spread)
    rad = rad * table.scale[idx]
    acc += rad * w
    wsum += w
  if wsum <= 1.0e-6:
    return wp.vec3(0.0), 0.0
  return acc / wsum, wp.min(wsum, 1.0)


def auto_place_probes(
  lo: np.ndarray[[3], np.dtype[np.float32]] | Sequence[float],
  hi: np.ndarray[[3], np.dtype[np.float32]] | Sequence[float],
  *,
  max_probes: int = 1,
) -> list[LocalProbeSpec]:
  """Auto-places local reflection probe(s) inside the bounded interior cavity `[lo, hi]`."""
  lo_a = np.asarray(lo, dtype=np.float64)
  hi_a = np.asarray(hi, dtype=np.float64)
  ext = hi_a - lo_a
  if not np.all(np.isfinite(ext)) or float(np.min(ext)) <= 1.0e-4:
    return []
  center = 0.5 * (lo_a + hi_a)
  margin = float(DEFAULT_BLEND_FRACTION * 0.5 * np.min(ext))
  if max_probes <= 1:
    return [
      LocalProbeSpec(
        pos=(float(center[0]), float(center[1]), float(center[2])),
        box_min=(float(lo_a[0]), float(lo_a[1]), float(lo_a[2])),
        box_max=(float(hi_a[0]), float(hi_a[1]), float(hi_a[2])),
        blend_margin=margin,
      )
    ]
  # Split along the longest axis for multi-room cavities.
  ext_list = ext.tolist()
  axis = ext_list.index(max(ext_list))
  n = min(max_probes, 4)
  specs: list[LocalProbeSpec] = []
  step = ext[axis] / n
  overlap = float(DEFAULT_BLEND_FRACTION * 0.5 * step)
  for i in range(n):
    bmin = lo_a.copy()
    bmax = hi_a.copy()
    bmin[axis] = lo_a[axis] + i * step - (overlap if i > 0 else 0.0)
    bmax[axis] = lo_a[axis] + (i + 1) * step + (overlap if i < n - 1 else 0.0)
    c = 0.5 * (bmin + bmax)
    m = float(DEFAULT_BLEND_FRACTION * 0.5 * np.min(bmax - bmin))
    specs.append(
      LocalProbeSpec(
        pos=(float(c[0]), float(c[1]), float(c[2])),
        box_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        box_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        blend_margin=m,
      )
    )
  return specs


def clamp_probe_box[H: IntVar, W: IntVar](
  spec: LocalProbeSpec, dist: np.ndarray[[H, W], np.dtype[np.float32]]
) -> LocalProbeSpec:
  """Clamps an auto-placed probe's parallax box `[box_min, box_max]` inward to the captured wall
  hit distances along each axis while keeping a valid positive volume around `spec.pos`."""
  h, w = dist.shape
  dirs = latlong_directions(h, w)
  pos = np.asarray(spec.pos, dtype=np.float64)
  bmin = np.asarray(spec.box_min, dtype=np.float64).copy()
  bmax = np.asarray(spec.box_max, dtype=np.float64).copy()
  valid = np.isfinite(dist) & (dist > 1.0e-4) & (dist < 1.0e6)
  for a in range(3):
    neg = valid & (dirs[:, :, a] < -0.7)
    if np.any(neg):
      proj = dist[neg].astype(np.float64) * (-dirs[neg, a].astype(np.float64))
      wall_d = max(float(np.percentile(proj, 75.0)), 0.1)
      bmin[a] = max(bmin[a], pos[a] - wall_d)
    pos_m = valid & (dirs[:, :, a] > 0.7)
    if np.any(pos_m):
      proj = dist[pos_m].astype(np.float64) * dirs[pos_m, a].astype(np.float64)
      wall_d = max(float(np.percentile(proj, 75.0)), 0.1)
      bmax[a] = min(bmax[a], pos[a] + wall_d)
    if bmax[a] - bmin[a] < 0.2:
      bmin[a] = min(bmin[a], pos[a] - 0.1)
      bmax[a] = max(bmax[a], pos[a] + 0.1)
  margin = float(DEFAULT_BLEND_FRACTION * 0.5 * np.min(bmax - bmin))
  return LocalProbeSpec(
    pos=(float(pos[0]), float(pos[1]), float(pos[2])),
    box_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
    box_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
    blend_margin=margin,
  )


def candidate_positions(spec: LocalProbeSpec) -> list[tuple[float, float, float]]:
  """Generates fallback interior positions inside `spec`'s box when `spec.pos` falls inside solid
  geometry."""
  pos = np.asarray(spec.pos, dtype=np.float64)
  bmin = np.asarray(spec.box_min, dtype=np.float64)
  bmax = np.asarray(spec.box_max, dtype=np.float64)
  half = np.maximum(0.5 * (bmax - bmin), 1.0e-3)
  eps = np.minimum(0.05 * half, 0.05)
  out: list[tuple[float, float, float]] = []
  for frac in (0.25, 0.5):
    for d in ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)):
      cand = np.clip(pos + np.asarray(d, dtype=np.float64) * (half * frac), bmin + eps, bmax - eps)
      out.append((float(cand[0]), float(cand[1]), float(cand[2])))
  return out


@final
class LocalProbeSet:
  """Host owner of the GGX-prefiltered `128x64x6` local box-projected reflection probes."""

  def __init__(
    self,
    specs: Sequence[LocalProbeSpec],
    images: Sequence[np.ndarray[[int, int, 3], np.dtype[np.float32]]],
    *,
    device: wp.Device,
  ) -> None:
    """Prefilters `images` into `128x64x6` GGX stacks and builds `table_buf` on `device`."""
    self.device = device
    self.specs = tuple(specs)
    self.maps = (
      envmap.build_environments(images, device=device, prefilter_levels=LOCAL_PROBE_LEVELS)
      if images
      else envmap.empty_environments(device=device)
    )
    rows: list[LocalProbe] = []
    for idx, s in enumerate(self.specs):
      p = LocalProbe()
      p.pos = wp.vec3(*s.pos)
      p.box_min = wp.vec3(*s.box_min)
      p.box_max = wp.vec3(*s.box_max)
      ext = np.asarray(s.box_max, np.float64) - np.asarray(s.box_min, np.float64)
      margin = float(DEFAULT_BLEND_FRACTION * 0.5 * np.min(ext)) if s.blend_margin is None else float(s.blend_margin)
      p.blend_margin = margin
      p.index = idx
      rows.append(p)
    self.probes = wp.array(rows, dtype=LocalProbe, device=device) if rows else wp.zeros(1, dtype=LocalProbe, device=device)
    t = LocalProbeTable()
    t.probes = self.probes
    t.nprobe = len(rows)
    t.radiance = self.maps.radiance
    t.prefiltered = self.maps.prefiltered
    t.scale = self.maps.scale
    self._table = t
    self.table_buf: wp.array[LocalProbeTable, [1]] = wp.array([t], dtype=LocalProbeTable, device=device)
