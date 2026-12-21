"""The LTC form factor of a disk light cut by the receiver's horizon (`ltc.disk_integral`): the part
of the disk above the horizon, bracketed between the polygons inscribed in and circumscribed about
its arc (`ltc.clipped_disk_bounds`), against the float64 area integral of `fixtures.area_integrals`.
Circles and 2:1 to 8:1 ellipses, conjugate semi-axes (an LTC's image of a disk), the centre on
either side of the horizon and at its tangent heights, whole disks above it and the small-source
limit."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp
from fixtures.area_integrals import disk_form_factor, ellipse_form_factor

from raywarp.core.shade.lights import ltc


@wp.kernel
def _integrals(
  c: wp.array[wp.vec3],
  u: wp.array[wp.vec3],
  v: wp.array[wp.vec3],
  value: wp.array[float],
  bounds: wp.array[wp.vec3],
):
  i = wp.tid()
  value[i] = ltc.disk_integral(c[i], u[i], v[i])
  h = wp.sqrt(u[i][2] * u[i][2] + v[i][2] * v[i][2])
  if wp.abs(c[i][2]) < h:
    bounds[i] = ltc.clipped_disk_bounds(c[i], u[i], v[i])


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request: pytest.FixtureRequest) -> wp.Device:
  name = str(request.param)
  if name != "cpu" and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  return wp.get_device(name)


def _run(c: np.ndarray, u: np.ndarray, v: np.ndarray, device: wp.Device) -> tuple[np.ndarray, np.ndarray]:
  """(disk_integral, clipped_disk_bounds where the horizon crosses the disk, else 0) per row."""
  arrays = [wp.array(np.asarray(x, np.float32), dtype=wp.vec3, device=device) for x in (c, u, v)]
  value = wp.zeros(len(c), dtype=float, device=device)
  bounds = wp.zeros(len(c), dtype=wp.vec3, device=device)
  wp.launch(_integrals, len(c), inputs=[*arrays, value, bounds], device=device)
  return value.numpy().astype(np.float64), bounds.numpy().astype(np.float64)


def _reference(c: np.ndarray, u: np.ndarray, v: np.ndarray, n: int = 96) -> np.ndarray:
  # The float32 inputs the kernel sees.
  c, u, v = (np.asarray(x, np.float32).astype(np.float64) for x in (c, u, v))
  return np.array([disk_form_factor(ci, ui, vi, n=n) for ci, ui, vi in zip(c, u, v, strict=True)])


def _vertical_disks(a: float, b: float, turn: float, lifts: tuple[float, ...], seed: int = 2):
  """Vertical disks (emitting along +x) of semi-axes a, b, the a axis turned `turn` from the
  vertical, centres `lift` above the floor at the origin's x; 32 floor receivers each in front."""
  rng = np.random.default_rng(seed)
  c, u, v = [], [], []
  for lift in lifts:
    pts = np.c_[rng.uniform(0.05, 1.0, 32), rng.uniform(-0.6, 0.6, 32), np.zeros(32)]
    ax = np.array([0.0, -math.sin(turn), math.cos(turn)])
    ay = np.array([0.0, -math.cos(turn), -math.sin(turn)])
    for p in pts:
      c.append(np.array([0.0, 0.0, lift]) - p)
      u.append(a * ax)
      v.append(b * ay)
  return np.array(c), np.array(u), np.array(v)


def _check(got: np.ndarray, bounds: np.ndarray, ref: np.ndarray) -> None:
  """The acceptance gates: points with ref > 1e-4 within 2 % (mean |error| 1 %), darker ones within
  2e-6; crossing disks' brackets ordered in [0, 1], converged and holding the reference, the value
  their middle."""
  assert np.all(np.isfinite(got))
  bright = ref > 1e-4
  rel = np.abs(got[bright] / ref[bright] - 1.0)
  assert rel.max() <= 0.02
  assert rel.mean() <= 0.01
  np.testing.assert_allclose(got[~bright], ref[~bright], atol=2e-6, rtol=0.0)
  crossing = bounds[:, 2] != 0.0
  lower, upper, segments = bounds[crossing].T
  assert np.all(segments > 0), "the bracket met its tolerance"
  assert np.all((lower >= 0.0) & (lower <= upper) & (upper <= 1.0))
  slack = 1e-6 * ref[crossing] + 1e-9  # float32 inputs and outputs
  assert np.all((lower <= ref[crossing] + slack) & (ref[crossing] <= upper + slack))
  # The integral scales its inputs first: the float32 rounding moves thin arcs' brackets a little.
  np.testing.assert_allclose(got[crossing], 0.5 * (lower + upper), rtol=1e-4)


def test_reference_matches_the_ellipse_integral():
  """The conjugate-axes reference against `ellipse_form_factor` (receiver frame and principal
  axes): a vertical 2:1 ellipse half below the floor."""
  c, u, v = _vertical_disks(0.4, 0.2, 0.0, (0.0,))
  for ci, ui, vi in zip(c[:8], u[:8], v[:8], strict=True):
    p = np.array([0.0, 0.0, 0.0]) - ci  # the receiver, the light at the origin's centre
    direct = disk_form_factor(ci, ui, vi)
    frame = ellipse_form_factor(p, (0, 0, 1), (0, 0, 0), ui / 0.4, vi / 0.2, 0.4, 0.2, emit=(1, 0, 0), n=96)
    assert direct == pytest.approx(frame, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize(("a", "b"), [(0.3, 0.3), (0.4, 0.2), (0.4, 0.1), (0.4, 0.05)])
@pytest.mark.parametrize("turn", [0.0, math.pi / 2, math.pi / 6])
def test_crossing_disks_match_the_area_integral(device: wp.Device, a: float, b: float, turn: float):
  """Circle, 2:1, 4:1 and 8:1 vertical disks, long axis vertical, horizontal (swapped) or turned
  30 degrees, centres below, on and above the floor (the receivers' horizon)."""
  c, u, v = _vertical_disks(a, b, turn, (-0.1, 0.0, 0.1, 0.25))
  got, bounds = _run(c, u, v, device)
  _check(got, bounds, _reference(c, u, v))


def test_conjugate_semi_axes(device: wp.Device):
  """An LTC's sheared image of a disk (M^-1 = ((m00, 0, m02), (0, m11, 0), (m20, 0, 1))): the
  transformed semi-axes are no longer orthogonal nor of the disk's lengths."""
  rng = np.random.default_rng(7)
  c, u, v = _vertical_disks(0.4, 0.15, math.pi / 5, (-0.05, 0.05, 0.2))
  rows = []
  for ci, ui, vi in zip(c, u, v, strict=True):
    m00, m11 = rng.uniform(0.05, 1.0, 2)
    m = np.array([[m00, 0.0, rng.uniform(-0.6, 0.6)], [0.0, m11, 0.0], [rng.uniform(-0.6, 0.6), 0.0, 1.0]])
    rows.append((m @ ci, m @ ui, m @ vi))
  c, u, v = (np.array(x) for x in zip(*rows, strict=True))
  dot = np.abs(np.einsum("ij,ij->i", u, v)) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
  assert dot.max() > 0.3  # far from orthogonal
  got, bounds = _run(c, u, v, device)
  _check(got, bounds, _reference(c, u, v))


def test_tangent_heights_are_continuous(device: wp.Device):
  """The centre swept through both tangent heights c.z = -H and +H: 0 below, a thin visible arc
  (not lost to the centre being below) just above -H, the whole disk's form factor from +H on, and
  no step at either switch."""
  h = 0.4
  z = np.concatenate([np.linspace(-1.02, -0.9, 13), np.linspace(-0.2, 0.2, 9), np.linspace(0.9, 1.02, 13)]) * h
  c = np.c_[np.full_like(z, -0.3), np.full_like(z, 0.1), z]
  u = np.tile([0.0, 0.0, h], (len(z), 1))
  v = np.tile([0.0, 0.25, 0.0], (len(z), 1))
  got, bounds = _run(c, u, v, device)
  ref = _reference(c, u, v)
  np.testing.assert_array_equal(got[z < -1.001 * h], 0.0)
  assert got[np.argmin(np.abs(z + h))] <= 1e-9
  thin = (z > -0.999 * h) & (z < -0.9 * h)
  assert np.all(got[thin] > 0.0)
  _check(got, bounds, ref)
  # Across +H: the bracket's middle on one side, the exact cone on the other.
  edge = np.argmin(np.abs(z - h))
  assert got[edge - 1] == pytest.approx(ref[edge - 1], rel=0.0075)
  assert got[edge + 1] == pytest.approx(ref[edge + 1], rel=2e-3)


def test_whole_disks_and_small_sources(device: wp.Device):
  """Disks wholly above the horizon: the elliptical cone's form factor (float32), a long thin disk
  of a small area but a large extent included (the small-source limit is for disks small in every
  direction); small disks on both sides of SMALL_ELLIPSE, within SMALL_ELLIPSE."""
  c = np.array([[0.3, -0.2, 1.0], [0.0, 0.0, 2.0], [0.4, 0.1, 0.9], [0.0, 0.5, 2.0], [0.0, 0.5, 2.0]])
  u = np.array([[0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [0.3, 0.2, 0.1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
  v = np.array([[0.0, 0.2, 0.05], [0.0, 0.002, 0.0], [-0.1, 0.3, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
  # A 4:1 ellipse on either side of the small-source switch (max axis^2 = SMALL_ELLIPSE |c|^2).
  for scale in (0.98, 1.02):
    r = math.sqrt(ltc.SMALL_ELLIPSE * float(c[3] @ c[3])) * scale
    u[3 if scale < 1 else 4] = [r, 0.0, 0.0]
    v[3 if scale < 1 else 4] = [0.0, 0.25 * r, 0.0]
  got, _ = _run(c, u, v, device)
  ref = _reference(c, u, v)
  np.testing.assert_allclose(got[:3], ref[:3], rtol=2e-3)
  np.testing.assert_allclose(got[3:], ref[3:], rtol=ltc.SMALL_ELLIPSE)


def test_below_edge_on_and_scale(device: wp.Device):
  """0 for a disk wholly below the horizon (and tangent to it), seen edge on, or of no area; the
  same value at any common scale of the three vectors."""
  c = np.array([[0.2, 0.0, -0.5], [0.2, 0.0, -0.4], [1.0, 0.0, 0.5], [0.3, 0.1, 0.0]])
  u = np.array([[0.0, 0.0, 0.4], [0.0, 0.0, 0.4], [0.0, 0.25, 0.0], [0.0, 0.0, 0.4]])
  v = np.array([[0.0, 0.2, 0.0], [0.0, 0.2, 0.0], [0.5, 0.0, 0.25], [0.0, 0.0, 0.0]])
  got, _ = _run(c, u, v, device)
  np.testing.assert_array_equal(got, 0.0)
  c0, u0, v0 = np.array([[-0.3, 0.1, 0.05]]), np.array([[0.0, 0.1, 0.35]]), np.array([[0.0, 0.3, -0.1]])
  scales = np.array([1e-6, 1e-3, 1.0, 1e3, 1e6])[:, None]
  got, _ = _run(c0 * scales, u0 * scales, v0 * scales, device)
  assert got[2] > 0.0
  np.testing.assert_allclose(got, got[2], rtol=1e-5)
