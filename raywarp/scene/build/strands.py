"""Strands (hair, curves) as triangle meshes swept along their center curves
(`tessellate_strands`), fine enough for a screen-space tolerance (`strand_tolerance`).

A strand set is S curves over P points: points `offsets[s]:offsets[s + 1]` belong to strand s, each
with a radius. The curve through a strand's points (`StrandBasis`) is a polyline, a uniform
Catmull-Rom spline (its end points repeated for the end tangents) or cubic Bezier segments: 3 k + 1
points for k segments sharing their end points (a cyclic strand: 3 k points, the last segment
closing on the first point). The radius is interpolated like the position. The shapes follow the
thick curves of Cycles (`kernel/geom/curve_intersect.h`):

* a spline sweeps a circle of the curve's radius in the curve's normal planes, open at its ends
  (the end points' normal planes cut it). Each segment, a cubic Bezier segment of (position,
  radius), is halved (de Casteljau) until its control points lie within the tolerance of its chord
  and their radii within the tolerance of the chord's; the pieces' end points are rings. Where the
  tangent turns at a point (Bezier corners) by more than the angle of a ring side the circle sweeps
  about the point in steps of that angle, else one ring takes the plane between the two tangents;
* a polyline is the union of a sphere at every point and the cone tangent to each two adjacent
  spheres (a sphere inside its neighbor is dropped: the larger one's surface is kept). The cones
  run between rings on the spheres; the spheres show between them (the round ends, the outer side
  of a corner) as rings swept about the sphere's center in steps of a side's angle. On the inner
  side of a corner, where the two cones overlap, the ring vertices meet where the incoming cone
  enters the outgoing one: the surface has no part inside the strand.

Every ring of a strand has the same number of sides, max(6, ceil(pi / acos(1 - tolerance / r)))
for the strand's largest ring radius r, so that ring polygons stay within the tolerance of their
circles.
Ring frames are rotation minimizing (double reflection, Wang et al. 2008, "Computation of rotation
minimizing frames"), from the axis least parallel to the first tangent; a cyclic strand spreads its
frame's twist at the closure over its arc length. A ring of radius 0 is one vertex (a pointed tip),
adjacent repeated points go (a polyline keeps the larger radius), a zero-length Bezier segment goes
and a strand of one distinct point is a sphere of its largest radius.

Corner attributes: the surface's normals (tilted along the curve by the radius' slope), uv0 (the arc
length over the strand's length, the angle around the curve over 2 pi; a sphere: its polar angle
over pi, its azimuth over 2 pi) and uv1 (the strand's root UV). `MeshUpdate.strands` gives each
triangle's strand and segment (the segment's index among the strand's points, as given) and each
vertex's tangent, cross-section radius and curve normal (the ring frame's). Triangles follow the
strands, each strand's rings in order, edge by edge.
"""

from __future__ import annotations

import enum
from typing import Final

import numpy as np
import numpy.typing as npt

from raywarp.scene.model.mesh_update import MeshUpdate, StrandAttributes

# The fewest sides of a strand's rings and of a sphere's parallels.
MIN_SIDES: Final = 6
# The screen-space tolerance of `strand_tolerance`, in pixels.
SCREEN_TOLERANCE_PX: Final = 0.2
# A piece whose control points span at most this many float32 steps of the strand set's largest
# coordinate is not halved again (the output positions are float32).
_FLOAT32_STEPS: Final = 4.0
# Turns of the tangent at a joint from this angle up are swept in at least two steps (the plane
# between two opposite tangents is undefined).
_REVERSAL: Final = np.pi * (1.0 - 1.0e-9)
# Squared lengths below this are zero (a frame transport across one point, a missing turn axis).
_TINY: Final = 1.0e-30
# A point lies inside a polyline's union of spheres and cones when its signed distance is below
# -this x the joint's radius.
_INSIDE: Final = 1.0e-7
# Halvings of the bisection of a cone generator where it enters the next cone.
_BISECTIONS: Final = 32


class StrandBasis(enum.IntEnum):
  """How a strand's curve goes through its points (`tessellate_strands`)."""

  LINEAR = 0  # a polyline
  CATMULL_ROM = 1  # a uniform Catmull-Rom spline through every point
  BEZIER = 2  # cubic Bezier segments of 4 points, adjacent segments sharing their end points


def tessellate_strands(  # noqa: PLR0913  # the strands' keyword-only columns
  asset: int,
  offsets: npt.ArrayLike,
  points: npt.ArrayLike,
  radii: npt.ArrayLike,
  material: npt.ArrayLike,
  *,
  basis: int,
  cyclic: npt.ArrayLike,
  root_uv: npt.ArrayLike,
  tolerance_m: float,
) -> MeshUpdate:
  """The swept surfaces of a strand set as one frame of writable mesh `asset` (see the module
  docstring): positions, triangles, their material rows, corner normals, uv0 and uv1, and the
  strand attributes.

  The same strands give the same mesh, so a frame keeps the previous frame's triangles where its
  strands keep their pieces and side counts (`Renderer.update_meshes` then only moves points).

  Args:
    asset: the writable mesh asset (`SceneBuilder.add_dynamic_mesh`).
    offsets: (S + 1,) int32 nondecreasing point offsets of the strands, from 0 to P.
    points: (P, 3) float32 points in the object's local frame [m].
    radii: (P,) float32 nonnegative radii [m].
    material: (S,) int32 material row of each strand.
    basis: the curve through the points (`StrandBasis`), one for the whole set.
    cyclic: (S,) uint8 whether each strand closes on its first point.
    root_uv: (S, 2) float32 UV of each strand's root (every corner's uv1).
    tolerance_m: the largest distance of the mesh to the swept surface [m, local] (> 0;
      `strand_tolerance`).

  Raises:
    ValueError: for arrays of other shapes, NaN / inf values, negative radii, offsets that do not
      run from 0 to P without decreasing, a Bezier strand of another point count, an unknown basis
      or a tolerance that is not positive.
  """
  s = _strands(offsets, points, radii, material, basis=basis, cyclic=cyclic, root_uv=root_uv, tolerance_m=tolerance_m)
  tol = float(tolerance_m)
  if s.basis == StrandBasis.LINEAR:
    line = _polyline(s)
    rings, joints = _polyline_rings(s, line, tol)
    lone = line.lone
  else:
    segs = _segments(s)
    pieces = _subdivide(segs.ctrl, tol, _FLOAT32_STEPS * float(np.finfo(np.float32).eps) * s.scale)
    rings, joints = _curve_rings(s, segs, pieces, tol)
    lone = segs.lone
  frames = _frames(rings, s.cyclic)
  return _mesh(asset, s, rings, frames, joints, lone, tol)


def strand_tolerance(  # noqa: PLR0913  # the strands' and the camera's keyword-only columns
  offsets: npt.ArrayLike,
  points: npt.ArrayLike,
  radii: npt.ArrayLike,
  *,
  basis: int,
  cyclic: npt.ArrayLike,
  local_to_world: npt.ArrayLike,
  eye: npt.ArrayLike,
  forward: npt.ArrayLike,
  focal_px: float,
  near: float,
) -> float | None:
  """The local `tolerance_m` of `tessellate_strands` for `SCREEN_TOLERANCE_PX` pixels of one camera
  and one instance: 0.2 z / (f sigma) rounded down to a positive float, z the smallest near-side
  depth of the strands' segment bounds (their Bezier control points; a polyline segment's end
  points; a single point; each grown by its largest radius) but at least `near`, f the focal
  length in pixels (max(fx, fy)), sigma the largest singular value of the local-to-world transform.
  None: the strands have no point. The tolerance of a frame is the smallest over its cameras and
  instances.

  Args:
    offsets: (S + 1,) point offsets of the strands (`tessellate_strands`).
    points: (P, 3) their points.
    radii: (P,) their radii.
    basis: their curve (`StrandBasis`).
    cyclic: (S,) whether each closes.
    local_to_world: (4, 4) or (3, 4) affine transform of the instance.
    eye: (3,) the camera's position (world).
    forward: (3,) the camera's viewing direction (world; normalized here).
    focal_px: the camera's focal length in pixels, max(fx, fy) (> 0).
    near: the camera's near clip distance (> 0).

  Raises:
    ValueError: as `tessellate_strands`, for a singular transform, a zero direction or a focal
      length or near distance that is not positive.
  """
  if not (focal_px > 0.0 and near > 0.0):
    raise ValueError(f"strand_tolerance: focal_px and near must be positive, got {focal_px} and {near}")
  m = np.asarray(local_to_world, np.float64)
  if m.shape not in ((4, 4), (3, 4)) or not np.all(np.isfinite(m)):
    raise ValueError(f"strand_tolerance: local_to_world is a finite (4, 4) or (3, 4) transform, got shape {m.shape}")
  sigma = float(np.linalg.svd(m[:3, :3], compute_uv=False)[0])
  fwd = np.asarray(forward, np.float64).reshape(3)
  length = float(np.linalg.norm(fwd))
  if not (sigma > 0.0 and length > 0.0):
    raise ValueError("strand_tolerance: a singular local_to_world or a zero forward direction")
  fwd /= length
  s = _strands(offsets, points, radii, np.zeros(len(np.asarray(offsets)) - 1, np.int32), basis=basis, cyclic=cyclic)
  if s.basis == StrandBasis.LINEAR:
    line = _polyline(s)
    hulls = [np.stack([line.pts[line.seg_from], line.pts[line.seg_to]], axis=1), line.lone[:, None, 1:]]
  else:
    segs = _segments(s)
    hulls = [segs.ctrl, segs.lone[:, None, 1:]]
  eye_world = np.asarray(eye, np.float64).reshape(3)
  depths = []
  for ctrl in hulls:
    if not len(ctrl):
      continue
    world = ctrl[..., :3] @ m[:3, :3].T + m[:3, 3]
    grow = sigma * np.max(ctrl[..., 3], axis=1)
    lo, hi = world.min(axis=1) - grow[:, None], world.max(axis=1) + grow[:, None]
    depths.append((0.5 * (lo + hi) - eye_world) @ fwd - 0.5 * (hi - lo) @ np.abs(fwd))
  if not depths:
    return None
  value = SCREEN_TOLERANCE_PX * max(float(np.concatenate(depths).min()), float(near)) / (focal_px * sigma)
  return max(float(np.nextafter(value, 0.0)), float(np.finfo(np.float64).smallest_subnormal))


# Input ----------------------------------------------------------------------------------------


class _Strands:
  """The validated strands: float64 (position, radius) points, int64 offsets, per strand columns."""

  def __init__(  # noqa: PLR0913  # the validated columns
    self,
    *,
    offsets: np.ndarray,
    pts: np.ndarray,
    material: np.ndarray,
    cyclic: np.ndarray,
    root_uv: np.ndarray,
    basis: StrandBasis,
  ) -> None:
    self.offsets = offsets
    self.pts = pts
    self.material = material
    self.cyclic = cyclic
    self.root_uv = root_uv
    self.basis = basis
    self.count = len(offsets) - 1
    # The largest coordinate (the float32 resolution of the output).
    self.scale = float(np.abs(pts[:, :3]).max()) if len(pts) else 0.0


def _strands(  # noqa: PLR0913  # the strands' columns
  offsets: npt.ArrayLike,
  points: npt.ArrayLike,
  radii: npt.ArrayLike,
  material: npt.ArrayLike,
  *,
  basis: int,
  cyclic: npt.ArrayLike,
  root_uv: npt.ArrayLike | None = None,
  tolerance_m: float = 1.0,
) -> _Strands:
  """The checked strands (`tessellate_strands`).

  Raises:
    ValueError: as `tessellate_strands`.
  """
  if isinstance(tolerance_m, bool) or not (isinstance(tolerance_m, int | float | np.integer | np.floating) and tolerance_m > 0):
    raise ValueError(f"tessellate_strands: tolerance_m must be positive, got {tolerance_m!r}")
  try:
    kind = StrandBasis(int(basis))
  except ValueError:
    raise ValueError(f"tessellate_strands: basis is one of {[int(b) for b in StrandBasis]}, got {basis!r}") from None
  off = np.asarray(offsets)
  pts = np.asarray(points, np.float64)
  rad = np.asarray(radii, np.float64)
  if off.ndim != 1 or len(off) < 1 or off.dtype.kind not in "iu":
    raise ValueError(f"tessellate_strands: offsets is a (S + 1,) integer array, got {off.dtype} {off.shape}")
  off = off.astype(np.int64)
  nstrand = len(off) - 1
  if pts.ndim != 2 or pts.shape[1] != 3 or rad.shape != (len(pts),):
    raise ValueError(f"tessellate_strands: points (P, 3) and radii (P,), got {pts.shape} and {rad.shape}")
  if off[0] != 0 or off[-1] != len(pts) or np.any(np.diff(off) < 0):
    raise ValueError(f"tessellate_strands: offsets run from 0 to {len(pts)} without decreasing")
  if not (np.all(np.isfinite(pts)) and np.all(np.isfinite(rad))) or np.any(rad < 0.0):
    raise ValueError("tessellate_strands: points and radii are finite, radii nonnegative")
  mat = np.asarray(material)
  cyc = np.asarray(cyclic)
  uv = np.zeros((nstrand, 2)) if root_uv is None else np.asarray(root_uv, np.float64)
  if (
    mat.shape != (nstrand,) or (mat.size and mat.dtype.kind not in "iu") or cyc.shape != (nstrand,) or uv.shape != (nstrand, 2)
  ):
    raise ValueError(
      f"tessellate_strands: material (S,) integers, cyclic (S,) and root_uv (S, 2) for S = {nstrand}, "
      f"got {mat.shape}, {cyc.shape} and {uv.shape}"
    )
  if not np.all(np.isfinite(uv)):
    raise ValueError("tessellate_strands: root_uv is finite")
  return _Strands(
    offsets=off,
    pts=np.concatenate([pts, rad[:, None]], axis=1),
    material=mat.astype(np.int32),
    cyclic=cyc.astype(bool),
    root_uv=uv,
    basis=kind,
  )


def _dedup(s: _Strands, *, keep_larger: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """The strands' points without adjacent repeats (nor a cyclic strand's closing repeat of its
  first point): ((n, 4) points, (n,) strand, (n,) index among the strand's given points). A repeat
  keeps the first point's radius, or (`keep_larger`) the larger one."""
  pts = s.pts.copy()
  owner = np.repeat(np.arange(s.count), np.diff(s.offsets))
  local = np.arange(len(pts)) - s.offsets[owner]
  if not len(pts):
    return pts, owner, local
  same = (owner[1:] == owner[:-1]) & np.all(pts[1:, :3] == pts[:-1, :3], axis=1)
  # Runs of one position: every point after a run's first goes.
  run = np.concatenate([[0], np.cumsum(~same)])
  if keep_larger:
    largest = np.zeros(run[-1] + 1)
    np.maximum.at(largest, run, pts[:, 3])
    pts[:, 3] = largest[run]
  keep = np.concatenate([[True], ~same])
  pts, owner, local = pts[keep], owner[keep], local[keep]
  counts = np.bincount(owner, minlength=s.count)
  last = np.cumsum(counts) - 1
  first = last - counts + 1
  closing = (counts > 1) & s.cyclic & np.all(pts[np.maximum(last, 0), :3] == pts[np.maximum(first, 0), :3], axis=1)
  if np.any(closing):
    if keep_larger:
      pts[first[closing], 3] = np.maximum(pts[first[closing], 3], pts[last[closing], 3])
    keep = np.ones(len(pts), bool)
    keep[last[closing]] = False
    pts, owner, local = pts[keep], owner[keep], local[keep]
  return pts, owner, local


def _lone(s: _Strands, has_geometry: np.ndarray) -> np.ndarray:
  """(K, 5) the spheres (strand, x, y, z, radius) of the strands with points but no segment: at
  their first point, of their largest given radius."""
  counts = np.diff(s.offsets)
  lone = np.flatnonzero(~has_geometry & (counts > 0))
  out = np.zeros((len(lone), 5))
  if len(lone):
    largest = np.zeros(s.count)
    np.maximum.at(largest, np.repeat(np.arange(s.count), counts), s.pts[:, 3])
    out[:, 0] = lone
    out[:, 1:4] = s.pts[s.offsets[lone], :3]
    out[:, 4] = largest[lone]
  return out


# Splines: segments and pieces -----------------------------------------------------------------


class _Segments:
  """The splines' cubic Bezier segments of (position, radius), strand-major.

  Attributes:
    ctrl: (G, 4, 4) control points (x, y, z, r).
    strand: (G,) the strand of each segment.
    index: (G,) its index among its strand's segments as given (`StrandAttributes`).
    chord: (G, 3) each segment's chord (the last resort of a tangent).
    lone: (K, 5) the strands of one distinct point (`_lone`).
  """

  def __init__(self, ctrl: np.ndarray, strand: np.ndarray, index: np.ndarray, lone: np.ndarray) -> None:
    self.ctrl = ctrl
    self.strand = strand
    self.index = index
    self.chord = ctrl[:, 3, :3] - ctrl[:, 0, :3]
    self.lone = lone


def _segments(s: _Strands) -> _Segments:
  """The Bezier segments of spline strands and their single points (spheres).

  Raises:
    ValueError: for a Bezier strand of another point count.
  """
  if s.basis == StrandBasis.BEZIER:
    ctrl, strand, index = _bezier_segments(s)
  else:
    pts, owner, local = _dedup(s, keep_larger=False)
    ctrl, strand, index = _catmull_rom_segments(pts, np.bincount(owner, minlength=s.count), local, s.cyclic)
  return _Segments(ctrl, strand, index, _lone(s, np.bincount(strand, minlength=s.count) > 0))


def _bezier_segments(s: _Strands) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """The Bezier strands' segments (zero-length ones dropped), their strands and indices.

  Raises:
    ValueError: for a strand of neither 0, 1 nor 3 k + 1 (cyclic: 3 k) points.
  """
  counts = np.diff(s.offsets)
  open_ok = (counts <= 1) | ((counts - 1) % 3 == 0)
  cyclic_ok = (counts <= 1) | ((counts % 3 == 0) & (counts >= 3))
  bad = np.flatnonzero(~np.where(s.cyclic, cyclic_ok, open_ok))
  if len(bad):
    raise ValueError(
      f"tessellate_strands: a Bezier strand has 3 k + 1 points (cyclic: 3 k), strands {bad[:8].tolist()} have "
      f"{counts[bad[:8]].tolist()}"
    )
  nseg = np.where(counts <= 1, 0, np.where(s.cyclic, counts // 3, (counts - 1) // 3))
  strand = np.repeat(np.arange(s.count), nseg)
  index = np.arange(len(strand)) - np.repeat(np.cumsum(nseg) - nseg, nseg)
  n = counts[strand]
  rows = s.offsets[strand][:, None] + (3 * index[:, None] + np.arange(4)[None, :]) % np.maximum(n, 1)[:, None]
  ctrl = s.pts[rows]
  moving = np.any(ctrl[:, 1:, :3] != ctrl[:, :1, :3], axis=(1, 2))
  return ctrl[moving], strand[moving], index[moving]


def _catmull_rom_segments(
  pts: np.ndarray, counts: np.ndarray, local: np.ndarray, cyclic: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """The Bezier segments of Catmull-Rom splines through points without repeats, their strands and
  indices (the given index of each segment's first point)."""
  nseg = np.where(counts < 2, 0, np.where(cyclic, counts, counts - 1))
  strand = np.repeat(np.arange(len(counts)), nseg)
  i = np.arange(len(strand)) - np.repeat(np.cumsum(nseg) - nseg, nseg)
  start = (np.cumsum(counts) - counts)[strand]
  n = counts[strand]
  closed = cyclic[strand]

  def at(j: np.ndarray) -> np.ndarray:
    return start + np.where(closed, j % np.maximum(n, 1), np.clip(j, 0, n - 1))

  p0, p1, p2, p3 = pts[at(i - 1)], pts[at(i)], pts[at(i + 1)], pts[at(i + 2)]
  # The uniform Catmull-Rom segment from p1 to p2 as a Bezier segment: its inner control points
  # are p1 + (p2 - p0) / 6 and p2 - (p3 - p1) / 6.
  ctrl = np.stack([p1, p1 + (p2 - p0) / 6.0, p2 - (p3 - p1) / 6.0, p2], axis=1)
  return ctrl, strand, local[at(i)]


def _flat(ctrl: np.ndarray, tol: float, tiny: float) -> np.ndarray:
  """(n,) whether each Bezier piece is within `tol` of its chord (control points' distance to the
  chord segment, radii's to the chord's) or spans at most `tiny`."""
  p = ctrl[..., :3]
  d = p[:, 3] - p[:, 0]
  dd = np.einsum("ij,ij->i", d, d)
  err = np.zeros(len(ctrl))
  for i in (1, 2):
    v = p[:, i] - p[:, 0]
    t = np.clip(np.einsum("ij,ij->i", v, d) / np.where(dd > 0.0, dd, 1.0), 0.0, 1.0)
    err = np.maximum(err, np.linalg.norm(v - t[:, None] * d, axis=1))
  r = ctrl[..., 3]
  err_r = np.maximum(np.abs(r[:, 1] - (2.0 * r[:, 0] + r[:, 3]) / 3.0), np.abs(r[:, 2] - (r[:, 0] + 2.0 * r[:, 3]) / 3.0))
  extent = np.max(np.abs(p[:, 1:] - p[:, :1]), axis=(1, 2))
  return ((err <= tol) & (err_r <= tol)) | (extent <= tiny)


class _Pieces:
  """The flat pieces of the segments, in curve order.

  Attributes:
    ctrl: (Q, 4, 4) control points.
    seg: (Q,) the segment of each piece.
  """

  def __init__(self, ctrl: np.ndarray, seg: np.ndarray) -> None:
    self.ctrl = ctrl
    self.seg = seg


def _subdivide(ctrl: np.ndarray, tol: float, tiny: float) -> _Pieces:
  """The segments halved (de Casteljau at 1/2) until flat (`_flat`), in order."""
  work, seg = ctrl, np.arange(len(ctrl))
  t0 = np.zeros(len(ctrl))
  span = np.ones(len(ctrl))
  out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
  while len(work):
    flat = _flat(work, tol, tiny)
    out.append((work[flat], seg[flat], t0[flat]))
    b, seg, a0, half = work[~flat], seg[~flat], t0[~flat], 0.5 * span[~flat]
    m01, m12, m23 = 0.5 * (b[:, 0] + b[:, 1]), 0.5 * (b[:, 1] + b[:, 2]), 0.5 * (b[:, 2] + b[:, 3])
    m012, m123 = 0.5 * (m01 + m12), 0.5 * (m12 + m23)
    mid = 0.5 * (m012 + m123)
    work = np.concatenate([np.stack([b[:, 0], m01, m012, mid], axis=1), np.stack([mid, m123, m23, b[:, 3]], axis=1)])
    seg = np.concatenate([seg, seg])
    t0 = np.concatenate([a0, a0 + half])
    span = np.concatenate([half, half])
  if not out:
    return _Pieces(np.zeros((0, 4, 4)), np.zeros(0, np.int64))
  pc, ps, p0 = (np.concatenate(c) for c in zip(*out, strict=True))
  order = np.lexsort((p0, ps))
  return _Pieces(pc[order], ps[order])


def _end_tangent(ctrl: np.ndarray, chord: np.ndarray, *, start: bool) -> tuple[np.ndarray, np.ndarray]:
  """(unit tangent, radius slope dr/ds) at the start (end) of Bezier pieces: toward the nearest
  control point apart from the end point, else along the segment's chord."""
  p, r = ctrl[..., :3], ctrl[..., 3]
  order = (0, 1, 2, 3) if start else (3, 2, 1, 0)
  end = p[:, order[0]]
  tangent = chord / np.maximum(np.linalg.norm(chord, axis=1, keepdims=True), 1.0e-300)
  slope = np.zeros(len(ctrl))
  found = np.zeros(len(ctrl), bool)
  for k in order[1:]:
    d = p[:, k] - end if start else end - p[:, k]
    length = np.linalg.norm(d, axis=1)
    use = ~found & (length > 0.0)
    tangent[use] = d[use] / length[use, None]
    dr = r[:, k] - r[:, order[0]] if start else r[:, order[0]] - r[:, k]
    slope[use] = dr[use] / length[use]
    found |= use
  return tangent, slope


# Rings ----------------------------------------------------------------------------------------


class _Rings:
  """The rings of the strands, strand-major in curve order.

  Attributes:
    strand: (R,) strand of each ring.
    center: (R, 3) ring centers.
    radius: (R,) ring radii (0: one vertex).
    tangent: (R, 3) unit tangents (the ring's plane normal).
    nu: (R,) the angle of the surface normal from the tangent (pi / 2: a cylinder's).
    seg: (R,) the segment the ring starts (an open strand's last ring: the last segment).
    start, count: (S,) each strand's first ring and ring count.
  """

  def __init__(  # noqa: PLR0913  # the ring columns
    self,
    strand: np.ndarray,
    center: np.ndarray,
    radius: np.ndarray,
    tangent: np.ndarray,
    nu: np.ndarray,
    seg: np.ndarray,
    nstrand: int,
  ) -> None:
    self.strand = strand
    self.center = center
    self.radius = radius
    self.tangent = tangent
    self.nu = nu
    self.seg = seg
    self.count = np.bincount(strand, minlength=nstrand)
    self.start = np.cumsum(self.count) - self.count


def _step(radius: np.ndarray, tol: float) -> np.ndarray:
  """The largest turn of a circle of `radius` about its center whose chord stays within `tol` of
  its arc (pi for radius 0)."""
  return 2.0 * np.arccos(np.clip(1.0 - tol / np.where(radius > 0.0, radius, np.inf), -1.0, 1.0))


def _rotate_toward(a: np.ndarray, b: np.ndarray, phi: np.ndarray) -> np.ndarray:
  """Unit vectors `a` turned by `phi` toward unit vectors `b` (about a x b; opposite ones: about the
  axis least parallel to a)."""
  axis = np.cross(a, b)
  length = np.linalg.norm(axis, axis=1)
  axis = np.where((length > 1.0e-12)[:, None], axis / np.maximum(length, 1.0e-300)[:, None], _perpendicular(a))
  return a * np.cos(phi)[:, None] + np.cross(axis, a) * np.sin(phi)[:, None]


def _perpendicular(t: np.ndarray) -> np.ndarray:
  """(n, 3) unit vectors normal to unit vectors `t`: the axis least parallel to each,
  orthogonalized."""
  axis = np.eye(3)[np.argmin(np.abs(t), axis=1)]
  n = axis - t * np.einsum("ij,ij->i", axis, t)[:, None]
  return n / np.linalg.norm(n, axis=1)[:, None]


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """(n,) the angles between unit vectors `a` and `b`."""
  return np.arccos(np.clip(np.einsum("ij,ij->i", a, b), -1.0, 1.0))


def _curve_rings(s: _Strands, segs: _Segments, pieces: _Pieces, tol: float) -> tuple[_Rings, _Joints]:
  """The rings of the spline pieces: one at each piece start (a joint turning by more than a side's
  angle: several, swept about the point, its inner side folded like a polyline's corner between
  the adjacent rings' spheres), and an open strand's end ring."""
  q = len(pieces.ctrl)
  strand = segs.strand[pieces.seg]
  chord = segs.chord[pieces.seg]
  t_out, k_out = _end_tangent(pieces.ctrl, chord, start=True)
  t_end, k_end = _end_tangent(pieces.ctrl, chord, start=False)
  count = np.bincount(strand, minlength=s.count)
  last_piece = np.cumsum(count) - 1
  first = np.ones(q, bool)
  first[1:] = strand[1:] != strand[:-1]
  # The piece before each piece of its strand (cyclic: wrapping around), -1 for an open start.
  prev = np.arange(q) - 1
  prev[first] = np.where(s.cyclic[strand[first]], last_piece[strand[first]], -1)
  has_prev = prev >= 0
  t_in = np.where(has_prev[:, None], t_end[np.maximum(prev, 0)], t_out)
  k_in = np.where(has_prev, k_end[np.maximum(prev, 0)], k_out)
  # A piece's start ring, then the end ring of each open strand's last piece.
  ends = last_piece[(count > 0) & ~s.cyclic]
  order = np.lexsort((np.concatenate([np.arange(q), ends + 0.5]), np.concatenate([strand, strand[ends]])))
  src_strand = np.concatenate([strand, strand[ends]])[order]
  center = np.concatenate([pieces.ctrl[:, 0, :3], pieces.ctrl[ends, 3, :3]])[order]
  radius = np.maximum(np.concatenate([pieces.ctrl[:, 0, 3], pieces.ctrl[ends, 3, 3]]), 0.0)[order]
  a = np.concatenate([t_in, t_end[ends]])[order]
  b = np.concatenate([t_out, t_end[ends]])[order]
  ka = np.concatenate([k_in, k_end[ends]])[order]
  kb = np.concatenate([k_out, k_end[ends]])[order]
  seg = segs.index[np.concatenate([pieces.seg, pieces.seg[ends]])][order]
  turn = _angle(a, b)
  step = _step(radius, tol)
  swept = ((turn > step) | (turn >= _REVERSAL)) & (radius > 0.0)
  steps = np.where(swept, np.maximum(np.ceil(turn / np.maximum(step, 1.0e-300)), np.where(turn >= _REVERSAL, 2, 1)), 0)
  steps = steps.astype(np.int64)
  nring = np.where(swept, steps + 1, 1)
  src = np.repeat(np.arange(len(src_strand)), nring)
  sub = np.arange(len(src)) - np.repeat(np.cumsum(nring) - nring, nring)
  frac = np.where(swept[src], sub / np.maximum(steps[src], 1), 0.5)
  mean = a[src] + b[src]
  mean_len = np.linalg.norm(mean, axis=1)
  mean = np.where((mean_len > 1.0e-12)[:, None], mean / np.maximum(mean_len, 1.0e-300)[:, None], a[src])
  tangent = np.where(swept[src][:, None], _rotate_toward(a[src], b[src], turn[src] * frac), mean)
  slope = ka[src] + (kb[src] - ka[src]) * frac
  rings = _Rings(src_strand[src], center[src], radius[src], tangent, np.arctan2(1.0, -slope), seg[src], s.count)
  return rings, _sweep_joints(rings, np.flatnonzero(swept), np.cumsum(nring) - nring, nring)


def _sweep_joints(rings: _Rings, swept: np.ndarray, group: np.ndarray, nring: np.ndarray) -> _Joints:
  """The swept joints of splines (`swept`: their ring groups, starting at `group` with `nring`
  rings): each the sphere of its point, between the spheres of the rings before and after it
  (cyclic: wrapping around the strand), where neither holds the other."""
  first, last = group[swept], group[swept] + nring[swept] - 1
  strand = rings.strand[first]
  start, count = rings.start[strand], rings.count[strand]
  before = start + (first - 1 - start) % count
  after = start + (last + 1 - start) % count

  def ball(i: np.ndarray) -> np.ndarray:
    return np.concatenate([rings.center[i], rings.radius[i][:, None]], axis=1)

  sphere, prev, nxt = ball(first), ball(before), ball(after)
  apart = np.ones(len(first), bool)
  for other in (prev, nxt):
    apart &= np.abs(other[:, 3] - sphere[:, 3]) < np.linalg.norm(other[:, :3] - sphere[:, :3], axis=1)
  apart &= (before != first) & (after != last)
  keep = np.flatnonzero(apart)
  return _Joints(
    first=first[keep],
    last=last[keep],
    before=before[keep],
    after=after[keep],
    sphere=sphere[keep],
    prev=prev[keep],
    next=nxt[keep],
  )


# Polylines ------------------------------------------------------------------------------------


class _Polyline:
  """The polyline strands' spheres (points without repeats or spheres inside a neighbor) and the
  cones between them.

  Attributes:
    pts: (n, 4) the spheres (center, radius), strand-major.
    owner: (n,) their strands; local: (n,) their indices among the strand's given points.
    seg_from, seg_to: (G,) each cone's spheres (a cyclic strand's last: to its first).
    lone: (K, 5) the strands of one sphere (`_lone`).
  """

  def __init__(self, pts: np.ndarray, owner: np.ndarray, local: np.ndarray, cyclic: np.ndarray, lone: np.ndarray) -> None:
    self.pts = pts
    self.owner = owner
    self.local = local
    self.lone = lone
    n = len(pts)
    counts = np.bincount(owner, minlength=len(cyclic))
    first = (np.cumsum(counts) - counts)[owner]
    last = first + counts[owner] - 1
    # The next sphere of each sphere's strand (cyclic: wrapping), -1 at an open end or alone.
    nxt = np.arange(n) + 1
    wrap = nxt > last
    nxt[wrap] = np.where(cyclic[owner[wrap]], first[wrap], -1)
    nxt[counts[owner] < 2] = -1
    self.next = nxt
    self.seg_from = np.flatnonzero(nxt >= 0)
    self.seg_to = nxt[self.seg_from]
    prev = np.full(n, -1)
    prev[self.seg_to] = self.seg_from
    self.prev = prev


def _polyline(s: _Strands) -> _Polyline:
  """The spheres and cones of polyline strands (a sphere inside an adjacent one dropped until none
  is)."""
  pts, owner, local = _dedup(s, keep_larger=True)
  while True:
    line = _Polyline(pts, owner, local, s.cyclic, np.zeros((0, 5)))
    inside = np.zeros(len(pts), bool)
    for other in (line.prev, line.next):
      j = np.flatnonzero(other >= 0)
      gap = np.linalg.norm(pts[j, :3] - pts[other[j], :3], axis=1)
      inside[j] |= gap + pts[j, 3] <= pts[other[j], 3]
    if not np.any(inside):
      break
    pts, owner, local = pts[~inside], owner[~inside], local[~inside]
  has = np.bincount(owner[line.next >= 0], minlength=s.count) > 0
  return _Polyline(pts, owner, local, s.cyclic, _lone(s, has))


class _Joints:
  """The swept joints of polylines: the corner spheres whose rings the inner side of the corner
  folds into (`_fold_joints`).

  Attributes:
    first, last: (J,) the joint's first ring (the incoming cone's end) and last ring (the outgoing
      cone's start).
    before, after: (J,) the incoming cone's start ring and the outgoing cone's end ring.
    sphere, prev, next: (J, 4) the joint's sphere and its neighbors (center, radius).
  """

  def __init__(self, **columns: np.ndarray) -> None:
    self.first = columns["first"]
    self.last = columns["last"]
    self.before = columns["before"]
    self.after = columns["after"]
    self.sphere = columns["sphere"]
    self.prev = columns["prev"]
    self.next = columns["next"]


def _polyline_rings(s: _Strands, line: _Polyline, tol: float) -> tuple[_Rings, _Joints]:
  """The rings of polyline strands: for each sphere, the rings it shows on (an open start or end:
  the cap from the pole to the cone's ring; a joint: the incoming cone's ring swept to the
  outgoing cone's about the center), each ring a circle of the sphere at polar angle gamma about
  its axis (its center c + r cos(gamma) axis, its radius r sin(gamma))."""
  pts, n = line.pts, len(line.pts)
  live = (line.next >= 0) | (line.prev >= 0)
  c, r = pts[:, :3], pts[:, 3]
  # Each sphere's outgoing cone (to `next`) and incoming one (from `prev`): axis and polar angle of
  # its rings, pi / 2 - beta with sin(beta) = (r0 - r1) / distance.
  t_out = np.zeros((n, 3))
  g_out = np.zeros(n)
  j = np.flatnonzero(line.next >= 0)
  d = c[line.next[j]] - c[j]
  length = np.linalg.norm(d, axis=1)
  t_out[j] = d / length[:, None]
  g_out[j] = 0.5 * np.pi - np.arcsin(np.clip((r[j] - r[line.next[j]]) / length, -1.0, 1.0))
  t_in = np.zeros((n, 3))
  g_in = np.zeros(n)
  j = np.flatnonzero(line.prev >= 0)
  t_in[j] = t_out[line.prev[j]]
  g_in[j] = g_out[line.prev[j]]
  is_start = live & (line.prev < 0)
  is_end = live & (line.next < 0)
  is_joint = live & ~is_start & ~is_end
  step = _step(r, tol)
  turn = np.where(is_joint, _angle(np.where(is_joint[:, None], t_in, t_out), t_out), 0.0)
  # Steps of each sphere's sweep: a cap from the pole (start: gamma pi to the cone's; end: the
  # cone's to 0) or a joint's turn and change of polar angle.
  sweep = np.where(is_start, np.pi - g_out, np.where(is_end, g_in, turn + np.abs(g_out - g_in)))
  steps = np.where(r > 0.0, np.ceil(sweep / np.maximum(step, 1.0e-300)), 0).astype(np.int64)
  steps = np.where(is_start | is_end, np.maximum(steps, 1), steps)
  steps = np.where(is_joint & (turn >= _REVERSAL) & (r > 0.0), np.maximum(steps, 2), steps)
  steps = np.where(live, steps, -1)
  nring = steps + 1
  src = np.repeat(np.arange(n), nring)
  sub = np.arange(len(src)) - np.repeat(np.cumsum(nring) - nring, nring)
  frac = sub / np.maximum(steps[src], 1)
  st, en, jo = is_start[src], is_end[src], is_joint[src]
  gamma = np.where(
    st, np.pi - (np.pi - g_out[src]) * frac, np.where(en, g_in[src] * (1.0 - frac), g_in[src] + (g_out[src] - g_in[src]) * frac)
  )
  gamma = np.where(jo & (steps[src] == 0), g_in[src], gamma)
  axis = np.where(
    st[:, None], t_out[src], np.where(en[:, None], t_in[src], _rotate_toward(t_in[src], t_out[src], turn[src] * frac))
  )
  axis = np.where(jo[:, None] & (steps[src] == 0)[:, None], t_in[src], axis)
  radius = r[src] * np.sin(gamma)
  radius = np.where((st & (sub == 0)) | (en & (sub == steps[src])), 0.0, np.maximum(radius, 0.0))
  center = c[src] + (r[src] * np.cos(gamma))[:, None] * axis
  # The segment a ring starts: the sphere's outgoing cone (an open end's rings: the incoming one).
  seg = line.local[np.where(en, line.prev[src], src)]
  rings = _Rings(line.owner[src], center, radius, axis, gamma, seg, s.count)
  # The joints with a sweep: their rings fold on the corner's inner side.
  group_first = np.cumsum(nring) - nring
  group_last = group_first + nring - 1
  jj = np.flatnonzero(is_joint & (steps > 0))
  joints = _Joints(
    first=group_first[jj],
    last=group_last[jj],
    before=group_last[line.prev[jj]],
    after=group_first[line.next[jj]],
    sphere=pts[jj],
    prev=pts[line.prev[jj]],
    next=pts[line.next[jj]],
  )
  return rings, joints


def _round_cone(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """(n,) signed distance of points `p` to the convex hull of spheres `a` and `b` ((n, 4) center
  and radius each; neither inside the other)."""
  ba = b[:, :3] - a[:, :3]
  l2 = np.einsum("ij,ij->i", ba, ba)
  rr = a[:, 3] - b[:, 3]
  a2 = l2 - rr * rr
  pa = p - a[:, :3]
  y = np.einsum("ij,ij->i", pa, ba)
  z = y - l2
  w = pa * l2[:, None] - ba * y[:, None]
  x2 = np.einsum("ij,ij->i", w, w)
  y2 = y * y * l2
  z2 = z * z * l2
  k = np.sign(rr) * rr * rr * x2
  far = np.sign(z) * a2 * z2 > k
  near = np.sign(y) * a2 * y2 < k
  il2 = 1.0 / l2
  side = (np.sqrt(np.maximum(x2 * a2 * il2, 0.0)) + y * rr) * il2 - a[:, 3]
  return np.where(far, np.sqrt(x2 + z2) * il2 - b[:, 3], np.where(near, np.sqrt(x2 + y2) * il2 - a[:, 3], side))


def _enter(p0: np.ndarray, p1: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """(n, 3) where segments p0 -> p1, starting outside the hull of spheres a and b and ending inside,
  cross its surface (bisection); p0 where it starts inside too."""
  lo, hi = np.zeros(len(p0)), np.ones(len(p0))
  for _ in range(_BISECTIONS):
    mid = 0.5 * (lo + hi)
    inside = _round_cone(p0 + (p1 - p0) * mid[:, None], a, b) < 0.0
    hi = np.where(inside, mid, hi)
    lo = np.where(inside, lo, mid)
  out = p0 + (p1 - p0) * hi[:, None]
  return np.where((_round_cone(p0, a, b) < 0.0)[:, None], p0, out)


def _fold_joints(positions: np.ndarray, joints: _Joints, vid: np.ndarray, nside: np.ndarray, rings: _Rings) -> None:
  """Folds the inner side of the polylines' swept joints (in place): a ring vertex whose sweep
  passes inside either cone takes, on all the joint's rings, the point where the incoming cone's
  generator enters the outgoing cone (else where the outgoing one leaves the incoming one)."""
  if not len(joints.first):
    return
  n = nside[rings.strand[joints.first]]
  jj = np.repeat(np.arange(len(n)), n)
  k = np.arange(len(jj)) - np.repeat(np.cumsum(n) - n, n)
  sphere, prev, nxt = joints.sphere[jj], joints.prev[jj], joints.next[jj]
  inner = np.zeros(len(jj), bool)
  first, last = joints.first[jj], joints.last[jj]
  a1, b0 = positions[vid[first] + k], positions[vid[last] + k]
  # The sweep's middle on the sphere and its rings between the two cones' rings.
  chord = a1 + b0 - 2.0 * sphere[:, :3]
  length = np.linalg.norm(chord, axis=1)
  mid = sphere[:, :3] + chord / np.maximum(length, 1.0e-300)[:, None] * sphere[:, 3:4]
  tests = [np.where((length > 0.0)[:, None], mid, a1)]
  span = last - first
  for step in range(1, int(span.max()) if len(span) else 0):
    on = step < span
    tests.append(np.where(on[:, None], positions[vid[np.minimum(first + step, last)] + k], a1))
  eps = _INSIDE * sphere[:, 3]
  for p in tests:
    inner |= (_round_cone(p, prev, sphere) < -eps) | (_round_cone(p, sphere, nxt) < -eps)
  before, after = joints.before[jj], joints.after[jj]
  enters = inner & (_round_cone(a1, sphere, nxt) < -eps)
  leaves = inner & ~enters & (_round_cone(b0, prev, sphere) < -eps)
  meet = np.zeros((len(jj), 3))
  e, l_ = np.flatnonzero(enters), np.flatnonzero(leaves)
  a0 = positions[vid[before[e]] + np.where(rings.radius[before[e]] > 0.0, k[e], 0)]
  meet[e] = _enter(a0, a1[e], sphere[e], nxt[e])
  b1 = positions[vid[after[l_]] + np.where(rings.radius[after[l_]] > 0.0, k[l_], 0)]
  meet[l_] = _enter(b1, b0[l_], prev[l_], sphere[l_])
  fold = enters | leaves
  for step in range(int(span.max()) + 1 if len(span) else 0):
    on = fold & (step <= span)
    positions[vid[first[on] + step] + k[on]] = meet[on]


# Frames ---------------------------------------------------------------------------------------


class _Frames:
  """The rings' frames and arc lengths.

  Attributes:
    normal, binormal: (R, 3) unit vectors spanning each ring's plane (binormal = tangent x normal).
    u: (R,) arc length from the strand's start over its length (a cyclic strand's: with the closing
      chord).
  """

  def __init__(self, normal: np.ndarray, binormal: np.ndarray, u: np.ndarray) -> None:
    self.normal = normal
    self.binormal = binormal
    self.u = u


def _transport(x0: np.ndarray, t0: np.ndarray, r0: np.ndarray, x1: np.ndarray, t1: np.ndarray) -> np.ndarray:
  """Frame vectors `r0` (normal to `t0` at `x0`) carried to (`x1`, `t1`): the double reflection
  method, or the minimal rotation from t0 to t1 between rings of one center."""
  v1 = x1 - x0
  c1 = np.einsum("ij,ij->i", v1, v1)
  apart = c1 > _TINY
  inv1 = np.where(apart, 2.0 / np.where(apart, c1, 1.0), 0.0)[:, None]
  r_l = r0 - inv1 * np.einsum("ij,ij->i", v1, r0)[:, None] * v1
  t_l = t0 - inv1 * np.einsum("ij,ij->i", v1, t0)[:, None] * v1
  v2 = t1 - t_l
  c2 = np.einsum("ij,ij->i", v2, v2)
  inv2 = np.where(c2 > _TINY, 2.0 / np.where(c2 > _TINY, c2, 1.0), 0.0)[:, None]
  reflected = r_l - inv2 * np.einsum("ij,ij->i", v2, r_l)[:, None] * v2
  # One center: rotate about t0 x t1 (R v = v c + k x v + k (k . v) / (1 + c), |k| = sin).
  k = np.cross(t0, t1)
  c = np.einsum("ij,ij->i", t0, t1)
  rotated = r0 * c[:, None] + np.cross(k, r0) + k * (np.einsum("ij,ij->i", k, r0) / np.maximum(1.0 + c, 1.0e-12))[:, None]
  r1 = np.where(apart[:, None], reflected, rotated)
  r1 -= t1 * np.einsum("ij,ij->i", r1, t1)[:, None]
  length = np.linalg.norm(r1, axis=1)
  return np.where((length > 1.0e-12)[:, None], r1 / np.maximum(length, 1.0e-300)[:, None], _perpendicular(t1))


def _frames(rings: _Rings, cyclic: np.ndarray) -> _Frames:
  """Rotation minimizing frames along each strand's rings (a cyclic strand: its closing twist spread
  over its arc length) and the rings' arc lengths."""
  n = len(rings.strand)
  normal = np.zeros((n, 3))
  x, t = rings.center, rings.tangent
  live = np.flatnonzero(rings.count > 0)
  first = rings.start[live]
  normal[first] = _perpendicular(t[first])
  arc = np.zeros(n)
  for j in range(1, int(rings.count.max()) if n else 0):
    on = live[rings.count[live] > j]
    i1 = rings.start[on] + j
    i0 = i1 - 1
    normal[i1] = _transport(x[i0], t[i0], normal[i0], x[i1], t[i1])
    arc[i1] = arc[i0] + np.linalg.norm(x[i1] - x[i0], axis=1)
  last = first + rings.count[live] - 1
  total = arc[last].copy()
  closed = cyclic[live]
  if np.any(closed):
    ci, cl = first[closed], last[closed]
    total[closed] += np.linalg.norm(x[ci] - x[cl], axis=1)
    back = _transport(x[cl], t[cl], normal[cl], x[ci], t[ci])
    twist = np.zeros(len(live))
    twist[closed] = np.arctan2(
      np.einsum("ij,ij->i", np.cross(normal[ci], back), t[ci]), np.einsum("ij,ij->i", normal[ci], back)
    )
    per = np.zeros(len(rings.count))
    per[live] = twist / np.where(total > 0.0, total, 1.0)
    angle = -per[rings.strand] * arc
    normal = normal * np.cos(angle)[:, None] + np.cross(t, normal) * np.sin(angle)[:, None]
  length = np.zeros(len(rings.count))
  length[live] = total
  per_ring = length[rings.strand]
  u = np.where(per_ring > 0.0, arc / np.where(per_ring > 0.0, per_ring, 1.0), 0.0)
  return _Frames(normal, np.cross(t, normal), u)


# Mesh -----------------------------------------------------------------------------------------


def sides(radius: npt.ArrayLike, tolerance_m: float) -> np.ndarray:
  """The side count of rings of largest radius `radius` (`tessellate_strands`): max(6,
  ceil(pi / acos(clamp(1 - tolerance / radius, -1, 1))))."""
  r = np.asarray(radius, np.float64)
  half = np.arccos(np.clip(1.0 - tolerance_m / np.where(r > 0.0, r, np.inf), -1.0, 1.0))
  n = np.ceil(np.pi / np.where(half > 0.0, half, np.pi))
  return np.maximum(MIN_SIDES, n).astype(np.int64)


class _Part:
  """Triangles of one kind (tubes, spheres) as corner records, three per triangle.

  Attributes:
    vertex: (3 T,) vertex index of each corner.
    normal: (3 T, 3) corner normals.
    uv0: (3 T, 2) corner uv0.
    strand, seg: (T,) strand and segment of each triangle.
  """

  def __init__(self, vertex: np.ndarray, normal: np.ndarray, uv0: np.ndarray, strand: np.ndarray, seg: np.ndarray) -> None:
    self.vertex = vertex
    self.normal = normal
    self.uv0 = uv0
    self.strand = strand
    self.seg = seg


def _tubes(
  rings: _Rings, frames: _Frames, nside: np.ndarray, vbase: np.ndarray, vnormal: np.ndarray, cyclic: np.ndarray
) -> _Part:
  """The triangles between consecutive rings (and a cyclic strand's last and first rings), edge by
  edge; a ring of radius 0 is one vertex (a fan). `vnormal`: (V, 3) the ring vertices' normals; a
  point's corners take the normal at angle k + 1/2 of their edge k."""
  nring = len(rings.strand)
  nxt = np.arange(nring) + 1
  end = rings.start + rings.count - 1
  is_last = np.zeros(nring, bool)
  is_last[end[rings.count > 0]] = True
  wrap = is_last & cyclic[rings.strand] & (rings.count[rings.strand] > 1)
  nxt[wrap] = rings.start[rings.strand[wrap]]
  pair = np.flatnonzero(~is_last | wrap)
  j0, j1 = pair, nxt[pair]
  full0, full1 = rings.radius[j0] > 0.0, rings.radius[j1] > 0.0
  n = nside[rings.strand[j0]]
  # Two triangles per edge between full rings, one toward a point, none between points.
  per_edge = full0.astype(np.int64) + full1.astype(np.int64)
  ntri = n * per_edge
  tri_pair = np.repeat(np.arange(len(pair)), ntri)
  idx = np.arange(len(tri_pair)) - np.repeat(np.cumsum(ntri) - ntri, ntri)
  per = np.maximum(per_edge[tri_pair], 1)
  k = idx // per
  second = (idx % per) == 1
  a, b = j0[tri_pair], j1[tri_pair]
  fa, fb = full0[tri_pair], full1[tri_pair]
  # Corners (ring, angle index), A = (a, k), B = (a, k + 1), C = (b, k + 1), D = (b, k): full to
  # full (A, B, C) and (A, C, D); a point to full (A, C, D); full to a point (A, B, C).
  acd = (fa & fb & second) | ~fa
  ring = np.stack([a, np.where(acd, b, a), b], axis=1)
  k2 = np.stack([k, k + 1, np.where(acd, k, k + 1)], axis=1)
  full = rings.radius[ring] > 0.0
  nn = n[tri_pair][:, None]
  vertex = vbase[ring] + np.where(full, k2 % nn, 0)
  normal = vnormal[vertex.reshape(-1)]
  # A point's corner: angle k + 1/2, its v (k + 1/2) / N.
  kk = np.where(full, k2, k[:, None] + 0.5)
  point = np.flatnonzero(~full.reshape(-1))
  if len(point):
    pr = ring.reshape(-1)[point]
    angle = 2.0 * np.pi * kk.reshape(-1)[point] / nn.repeat(3, axis=1).reshape(-1)[point]
    radial = frames.normal[pr] * np.cos(angle)[:, None] + frames.binormal[pr] * np.sin(angle)[:, None]
    normal[point] = np.sin(rings.nu[pr])[:, None] * radial + np.cos(rings.nu[pr])[:, None] * rings.tangent[pr]
  u = frames.u[ring]
  if np.any(wrap):
    closing = wrap[a][:, None] & (ring == rings.start[rings.strand[ring]]) & (np.arange(3) > 0)[None, :]
    u = np.where(closing, 1.0, u)
  uv0 = np.stack([u, kk / nn], axis=2).reshape(-1, 2)
  return _Part(vertex.reshape(-1), normal, uv0, rings.strand[a], rings.seg[a])


def _spheres(lone: np.ndarray, tol: float, vstart: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, _Part]:
  """The spheres of the single-point strands: (vertex positions, their strands, their polar angles,
  triangles); N meridians (`sides`), ceil(N / 2) bands, one vertex at each pole."""
  lone = lone[lone[:, 4] > 0.0]
  empty = np.zeros(0, np.int64)
  if not len(lone):
    return np.zeros((0, 3)), empty, np.zeros(0), _Part(empty, np.zeros((0, 3)), np.zeros((0, 2)), empty, empty)
  verts, owners, polar, parts = [], [], [], []
  base = vstart
  for row in lone:
    strand, center, radius = int(row[0]), row[1:4], float(row[4])
    n = int(sides(radius, tol))
    m = (n + 1) // 2
    theta = np.concatenate([[0.0], np.repeat(np.pi * np.arange(1, m) / m, n), [np.pi]])
    phi = np.concatenate([[0.0], np.tile(2.0 * np.pi * np.arange(n) / n, m - 1), [0.0]])
    dirs = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=1)
    verts.append(center + radius * dirs)
    owners.append(np.full(len(dirs), strand))
    polar.append(theta)
    i, k = (g.ravel() for g in np.meshgrid(np.arange(m), np.arange(n), indexing="ij"))
    # Band i, meridian k: (i, k), (i + 1, k), (i + 1, k + 1) and (i, k), (i + 1, k + 1), (i, k + 1),
    # outward; the poles' degenerate halves dropped.
    tri = np.concatenate(
      [
        np.stack([np.stack([i, k], 1), np.stack([i + 1, k], 1), np.stack([i + 1, k + 1], 1)], 1)[i < m - 1],
        np.stack([np.stack([i, k], 1), np.stack([i + 1, k + 1], 1), np.stack([i, k + 1], 1)], 1)[i > 0],
      ]
    )
    ti, tk = tri[..., 0], tri[..., 1].astype(np.float64)
    pole = (ti == 0) | (ti == m)
    tk = np.where(pole, tk.mean(axis=1, keepdims=True), tk)
    vertex = base + np.where(ti == 0, 0, np.where(ti == m, 1 + (m - 1) * n, 1 + (ti - 1) * n + tri[..., 1] % n))
    th, ph = np.pi * ti / m, 2.0 * np.pi * tk / n
    normal = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=2).reshape(-1, 3)
    uv0 = np.stack([ti / m, tk / n], axis=2).reshape(-1, 2)
    parts.append((vertex.reshape(-1), normal, uv0, np.full(len(tri), strand)))
    base += len(dirs)
  vertex, normal, uv0, strand = (np.concatenate(c) for c in zip(*parts, strict=True))
  part = _Part(vertex, normal, uv0, strand, np.zeros(len(strand), np.int64))
  return np.concatenate(verts), np.concatenate(owners), np.concatenate(polar), part


def _mesh(  # noqa: PLR0913  # the tessellation's parts
  asset: int,
  s: _Strands,
  rings: _Rings,
  frames: _Frames,
  joints: _Joints | None,
  lone: np.ndarray,
  tol: float,
) -> MeshUpdate:
  """The `MeshUpdate` of the rings and the spheres, strand by strand."""
  rmax = np.zeros(s.count)
  np.maximum.at(rmax, rings.strand, rings.radius)
  nside = sides(rmax, tol)
  per_ring = np.where(rings.radius > 0.0, nside[rings.strand], 1)
  vbase = np.cumsum(per_ring) - per_ring
  ring_of = np.repeat(np.arange(len(per_ring)), per_ring)
  k = np.arange(len(ring_of)) - vbase[ring_of]
  angle = 2.0 * np.pi * k / nside[rings.strand[ring_of]]
  radial = frames.normal[ring_of] * np.cos(angle)[:, None] + frames.binormal[ring_of] * np.sin(angle)[:, None]
  positions = rings.center[ring_of] + rings.radius[ring_of][:, None] * radial
  vnormal = np.sin(rings.nu)[ring_of][:, None] * radial + np.cos(rings.nu)[ring_of][:, None] * rings.tangent[ring_of]
  if joints is not None:
    _fold_joints(positions, joints, vbase, nside, rings)
  tubes = _tubes(rings, frames, nside, vbase, vnormal, s.cyclic)
  sp_pos, sp_strand, sp_polar, balls = _spheres(lone, tol, len(positions))
  # Per vertex: the curve's tangent, the cross-section radius and the frame's normal (a sphere's:
  # its z axis, its parallel's radius and its x axis).
  tangent_radius = np.concatenate([rings.tangent[ring_of], rings.radius[ring_of][:, None]], axis=1)
  axis = frames.normal[ring_of]
  triangles, normal, uv0 = tubes.vertex.reshape(-1, 3), tubes.normal, tubes.uv0
  owner, seg = tubes.strand, tubes.seg
  if len(sp_pos):
    # Spheres join their strands' places (strand-major vertices and triangles).
    tangent_radius = np.concatenate(
      [tangent_radius, np.column_stack([np.tile([0.0, 0.0, 1.0], (len(sp_pos), 1)), _lone_radius(lone, sp_strand, sp_polar)])]
    )
    axis = np.concatenate([axis, np.tile([1.0, 0.0, 0.0], (len(sp_pos), 1))])
    positions = np.concatenate([positions, sp_pos])
    vorder = np.argsort(np.concatenate([rings.strand[ring_of], sp_strand]), kind="stable")
    remap = np.empty(len(vorder), np.int64)
    remap[vorder] = np.arange(len(vorder))
    owner = np.concatenate([owner, balls.strand])
    torder = np.argsort(owner, kind="stable")
    corner = (3 * torder[:, None] + np.arange(3)[None, :]).reshape(-1)
    triangles = remap[np.concatenate([triangles, balls.vertex.reshape(-1, 3)])[torder]]
    normal = np.concatenate([normal, balls.normal])[corner]
    uv0 = np.concatenate([uv0, balls.uv0])[corner]
    owner, seg = owner[torder], np.concatenate([seg, balls.seg])[torder]
    positions, tangent_radius, axis = positions[vorder], tangent_radius[vorder], axis[vorder]
  ntri = len(triangles)
  return MeshUpdate(
    asset,
    positions.astype(np.float32),
    triangles=triangles.astype(np.int32),
    material=s.material[owner],
    normals=normal.astype(np.float32).reshape(ntri, 3, 3),
    uv0=uv0.astype(np.float32).reshape(ntri, 3, 2),
    uv1=np.repeat(s.root_uv[owner].astype(np.float32)[:, None, :], 3, axis=1),
    strands=StrandAttributes(
      np.stack([owner, seg], axis=1).astype(np.int32), tangent_radius.astype(np.float32), axis.astype(np.float32)
    ),
  )


def _lone_radius(lone: np.ndarray, strand: np.ndarray, polar: np.ndarray) -> np.ndarray:
  """(n,) the cross-section radius r sin(polar) of sphere vertices of strands `strand`."""
  if not len(strand):
    return np.zeros(0)
  r = np.zeros(int(lone[:, 0].max()) + 1)
  r[lone[:, 0].astype(np.int64)] = lone[:, 4]
  return r[strand] * np.sin(polar)
