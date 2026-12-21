"""Strands swept into triangle meshes (`scene/build/strands.py`): spline tubes open at their ends,
polylines as spheres joined by tangent cones, rings, frames, side counts and strand attributes."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from raywarp.scene.build.strands import SCREEN_TOLERANCE_PX, StrandBasis, sides, strand_tolerance, tessellate_strands

_TOL = 1.0e-3


def _one(points, radii, *, basis=StrandBasis.CATMULL_ROM, cyclic=0, tol=_TOL):
  """The mesh of one strand."""
  points = np.asarray(points, np.float64)
  return tessellate_strands(
    7, [0, len(points)], points, radii, [3], basis=basis, cyclic=[cyclic], root_uv=[[0.25, 0.75]], tolerance_m=tol
  )


def _boundary(tris):
  """The edges of one triangle only."""
  e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
  edges, counts = np.unique(e, axis=0, return_counts=True)
  return edges[counts == 1]


def _catmull_rom(points, radii, n=200):
  """(M, 4) dense samples of the uniform Catmull-Rom spline through the points (ends repeated), as
  Cycles evaluates it (`catmull_rom_basis_eval`)."""
  p = np.c_[np.asarray(points, np.float64), radii]
  out = []
  for i in range(len(p) - 1):
    p0, p1, p2, p3 = p[max(i - 1, 0)], p[i], p[i + 1], p[min(i + 2, len(p) - 1)]
    t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    s = 1.0 - t
    out.append(0.5 * (p0 * (-t * s * s) + p1 * (2 + t * t * (3 * t - 5)) + p2 * (2 + s * s * (3 * s - 5)) + p3 * (-s * t * t)))
  return np.concatenate([*out, p[-1:]])


def _sweep_error(x, curve):
  """Signed distance of points `x` to the sweep of dense curve samples (x, y, z, r)."""
  d = np.linalg.norm(x[:, None, :] - curve[None, :, :3], axis=2)
  j = np.argmin(d, axis=1)
  return d[np.arange(len(x)), j] - curve[j, 3]


def _hull_distance(x, spheres):
  """Signed distance of points `x` to the union of the hulls of consecutive spheres (x, y, z, r)."""
  out = np.full(len(x), np.inf)
  for a, b in itertools.pairwise(spheres):
    ab = b[:3] - a[:3]
    t = np.linspace(0.0, 1.0, 4001)
    # The hull of two spheres: the union of the spheres swept between them (radius linear).
    c = a[:3] + t[:, None] * ab
    r = a[3] + t * (b[3] - a[3])
    out = np.minimum(out, np.min(np.linalg.norm(x[:, None, :] - c[None], axis=2) - r[None], axis=1))
  return out


def test_a_helix_lies_on_its_catmull_rom_sweep_within_the_tolerance():
  th = np.linspace(0.0, 4.0 * np.pi, 25)
  points = np.stack([np.cos(th), np.sin(th), 0.15 * th], 1)
  radii = np.linspace(0.08, 0.02, len(points))
  u = _one(points, radii)
  curve = _catmull_rom(points, radii)
  p = u.positions.astype(np.float64)
  assert np.abs(_sweep_error(p[::7], curve)).max() < 0.05 * _TOL  # the vertices lie on the sweep
  centroid = p[u.triangles].mean(axis=1)
  # A triangle departs from the sweep by its ring polygon's and its chord's errors.
  assert _sweep_error(centroid[::5], curve).min() > -2.0 * _TOL
  # The side count of the strand's largest radius, the same for every ring.
  n = int(sides(radii.max(), _TOL))
  assert len(p) % n == 0 and len(_boundary(u.triangles)) == 2 * n  # open at both ends


def test_spline_ends_are_open_and_a_zero_radius_tip_is_one_vertex():
  points = [[0, 0, 0], [0, 0, 1], [0.2, 0, 2]]
  u = _one(points, [0.1, 0.08, 0.0])
  n = int(sides(0.1, _TOL))
  assert len(_boundary(u.triangles)) == n  # the root's rim only
  tip = np.flatnonzero(np.all(u.positions == np.float32([0.2, 0, 2]), axis=1))
  assert len(tip) == 1
  forward = u.strands.tangent_radius[tip[0], :3]
  assert np.all(u.normals[np.any(u.triangles == tip[0], axis=1)] @ forward > 0.0)  # the cone's tip leans forward


def test_a_closed_spline_is_a_closed_tube_whose_frames_meet():
  phi = np.linspace(0.0, 2.0 * np.pi, 9)[:-1]
  points = np.stack([np.cos(phi), np.sin(phi), 0.3 * np.sin(2 * phi)], 1)  # a twisted loop
  u = _one(points, np.full(8, 0.1), cyclic=1)
  assert len(_boundary(u.triangles)) == 0
  p = u.positions.astype(np.float64)
  lengths = np.linalg.norm(p[u.triangles[:, 1]] - p[u.triangles[:, 0]], axis=1)
  assert lengths.max() < 3.0 * np.median(lengths)  # no sheared closing band


def test_polyline_ends_and_corners_are_spheres_joined_by_cones():
  points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0.2, 1.2, 0.3]], np.float64)
  radii = np.array([0.1, 0.15, 0.05, 0.08])
  u = _one(points, radii, basis=StrandBasis.LINEAR)
  assert len(_boundary(u.triangles)) == 0  # closed by the end spheres
  p = u.positions.astype(np.float64)
  d = _hull_distance(p, np.c_[points, radii])
  # Every vertex on the union's surface: on a sphere or a cone, or where two cones meet.
  assert d.max() < 1e-6 and d.min() > -1e-3
  # The round ends reach a radius beyond the end points.
  assert np.isclose(p[:, 0].min(), -0.1, atol=1e-6)
  t = u.triangles
  normal = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
  area = np.linalg.norm(normal, axis=1)
  facing = np.einsum("ij,ij->i", normal, u.normals.mean(axis=1))
  assert area[facing < 0.0].sum() < 1e-4 * area.sum()  # no surface turned inside out


def test_a_polyline_sphere_inside_its_neighbor_is_dropped():
  inner = _one([[0, 0, 0], [0.2, 0, 0], [3, 0, 0]], [1.0, 0.1, 0.2], basis=StrandBasis.LINEAR)
  plain = _one([[0, 0, 0], [3, 0, 0]], [1.0, 0.2], basis=StrandBasis.LINEAR)
  np.testing.assert_array_equal(inner.positions, plain.positions)
  np.testing.assert_array_equal(inner.triangles, plain.triangles)


def test_repeats_go_and_a_single_point_is_a_sphere():
  base = _one([[0, 0, 0], [0, 0, 1], [0, 1, 1]], [0.1, 0.1, 0.1])
  repeated = _one([[0, 0, 0], [0, 0, 1], [0, 0, 1], [0, 1, 1]], [0.1, 0.1, 0.1, 0.1])
  np.testing.assert_array_equal(base.positions, repeated.positions)
  ball = _one([[1, 2, 3], [1, 2, 3]], [0.2, 0.3])
  np.testing.assert_allclose(np.linalg.norm(ball.positions - np.float32([1, 2, 3]), axis=1), 0.3, rtol=1e-6)
  assert len(_boundary(ball.triangles)) == 0


def test_bezier_segments_share_end_points_and_check_their_count():
  points = [[0, 0, 0], [0.3, 0.2, 0], [0.6, 0.2, 0], [1, 0, 0], [1.2, -0.4, 0], [1.6, -0.4, 0], [2, 0, 0]]
  u = _one(points, np.full(7, 0.05), basis=StrandBasis.BEZIER)
  assert np.isclose(u.positions[:, 0].min(), 0.0, atol=0.06) and np.isclose(u.positions[:, 0].max(), 2.0, atol=0.06)
  assert sorted(set(u.strands.strand_segment[:, 1].tolist())) == [0, 1]
  with pytest.raises(ValueError, match="3 k \\+ 1 points"):
    _one(points[:6], np.full(6, 0.05), basis=StrandBasis.BEZIER)


def test_strand_attributes_and_corner_attributes():
  rng = np.random.default_rng(1)
  points = np.cumsum(rng.normal(size=(12, 3)) * 0.1, axis=0)
  offsets = [0, 5, 5, 12]
  u = tessellate_strands(
    2,
    offsets,
    points,
    np.full(12, 0.01),
    [4, 5, 6],
    basis=StrandBasis.CATMULL_ROM,
    cyclic=[0, 0, 0],
    root_uv=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
    tolerance_m=_TOL,
  )
  s = u.strands
  assert s is not None and s.ntri == len(u.triangles) and s.nvert == len(u.positions)
  strand = s.strand_segment[:, 0]
  assert np.all(np.diff(strand) >= 0) and set(strand.tolist()) == {0, 2}  # strand-major, the empty one has none
  np.testing.assert_array_equal(u.material, np.where(strand == 0, 4, 6))
  np.testing.assert_allclose(u.uv1, np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], np.float32)[strand][:, None].repeat(3, 1))
  np.testing.assert_allclose(np.linalg.norm(s.tangent_radius[:, :3], axis=1), 1.0, rtol=1e-5)
  assert np.abs(np.einsum("ij,ij->i", s.tangent_radius[:, :3], s.axis)).max() < 1e-5
  assert u.uv0[..., 0].min() >= 0.0 and u.uv0[..., 0].max() == pytest.approx(1.0)
  # The same strands, a little moved, keep their triangles (an in-place update).
  moved = tessellate_strands(
    2,
    offsets,
    points + 1e-5,
    np.full(12, 0.01),
    [4, 5, 6],
    basis=1,
    cyclic=[0, 0, 0],
    root_uv=np.zeros((3, 2)),
    tolerance_m=_TOL,
  )
  np.testing.assert_array_equal(moved.triangles, u.triangles)


def test_no_point_gives_an_empty_frame():
  u = tessellate_strands(0, [0, 0], np.zeros((0, 3)), np.zeros(0), [0], basis=1, cyclic=[0], root_uv=[[0, 0]], tolerance_m=1.0)
  assert u.positions.shape == (0, 3) and u.triangles is not None and u.triangles.shape == (0, 3)


def test_side_counts_follow_the_tolerance():
  assert sides([0.0, 1e-4, 1e-3, 0.01, 0.1], 1e-3).tolist() == [6, 6, 6, 7, 23]
  assert int(sides(1.0, 1e-3)) == int(np.ceil(np.pi / np.arccos(1.0 - 1e-3)))


def test_strand_tolerance_takes_the_nearest_segment_bound():
  points = np.array([[0, 0, 5], [0, 0, 6], [0, 0, 9]], np.float64)
  xf = np.diag([2.0, 2.0, 2.0, 1.0])
  kw = {"basis": StrandBasis.LINEAR, "cyclic": [0], "eye": [0, 0, 0], "forward": [0, 0, 1], "focal_px": 1000.0}
  tol = strand_tolerance([0, 3], points, [0.1, 0.1, 0.1], local_to_world=xf, near=0.1, **kw)
  # World points 10, 12, 18 deep, grown by 2 x 0.1: z = 9.8.
  assert (
    tol == pytest.approx(SCREEN_TOLERANCE_PX * 9.8 / (1000.0 * 2.0), rel=1e-12) and tol < SCREEN_TOLERANCE_PX * 9.8 / 2000.0
  )
  behind = strand_tolerance([0, 3], -points, [0.1, 0.1, 0.1], local_to_world=xf, near=0.1, **kw)
  assert behind == pytest.approx(SCREEN_TOLERANCE_PX * 0.1 / 2000.0)  # the near clip distance
  assert strand_tolerance([0, 0], np.zeros((0, 3)), np.zeros(0), local_to_world=xf, near=0.1, **{**kw, "cyclic": [0]}) is None


def test_inputs_are_checked():
  with pytest.raises(ValueError, match="tolerance_m"):
    _one([[0, 0, 0], [1, 0, 0]], [0.1, 0.1], tol=0.0)
  with pytest.raises(ValueError, match="nonnegative"):
    _one([[0, 0, 0], [1, 0, 0]], [0.1, -0.1])
  with pytest.raises(ValueError, match="offsets"):
    tessellate_strands(0, [0, 3], np.zeros((2, 3)), np.zeros(2), [0], basis=0, cyclic=[0], root_uv=[[0, 0]], tolerance_m=1.0)
  with pytest.raises(ValueError, match="basis"):
    _one([[0, 0, 0], [1, 0, 0]], [0.1, 0.1], basis=5)
