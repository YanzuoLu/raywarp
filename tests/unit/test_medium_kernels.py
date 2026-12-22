"""The device medium functions (`kernels/medium.py`): the priority stack, the phase function, the
segment and free-flight terms and the strata of a segment's draws, against closed forms on the
CPU."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

from raywarp.core.kernels import medium
from raywarp.core.pipeline.upload.media import HostMedia, HostShells, device_media, device_shells


@wp.kernel
def _walk(
  table: medium.MediumTable,
  shells: medium.Shells,
  stack: medium.MediumStack,
  events: wp.array2d[wp.int32],
  normals: wp.array1d[wp.vec3],
  lane: int,
  out: wp.array2d[wp.float32],
):
  """Lane `lane` crosses `events` (shell, medium) in order along +x, a hit's geometric normal
  `normals[k]`; per crossing: real, n1, n2, the top medium after and the stack size."""
  size = int(0)
  d = wp.vec3(1.0, 0.0, 0.0)
  for k in range(events.shape[0]):
    shell = events[k, 0]
    m = events[k, 1]
    ior = table.ior[m]
    it = medium.interface_at(table, shells, stack, size, lane, shell, m, ior, normals[k], d)
    size = medium.cross(table, shells, stack, size, lane, shell, m, -1, ior, it)
    out[k, 0] = wp.where(it.real, 1.0, 0.0)
    out[k, 1] = it.n1
    out[k, 2] = it.n2
    out[k, 3] = float(medium.top_medium(table, stack, size, lane))
    out[k, 4] = float(size)


def _table(ior: list[float], priority: list[int]) -> medium.MediumTable:
  n = len(ior)
  media = HostMedia(
    sigma_a=np.zeros((n, 3), np.float32),
    sigma_s=np.zeros((n, 3), np.float32),
    emission=np.zeros((n, 3), np.float32),
    g=np.zeros(n, np.float32),
    ior=np.asarray(ior, np.float32),
    priority=np.asarray(priority, np.int32),
    bounds=np.ones(n - 1, bool),
  )
  return device_media(media, "cpu")


def _walk_events(events: list[tuple[int, int, bool]], ior: list[float], priority: list[int], nshell: int) -> np.ndarray:
  table = _table(ior, priority)
  hs = HostShells(
    instance_shell=np.zeros(1, np.int32),
    instance_faces=np.full(1, -1, np.int32),
    face_component=np.zeros(0, np.int32),
    flip=np.ones(nshell, np.int32),
    owner=np.zeros(nshell, np.int32),
    entry_pairs=np.zeros((0, 2), np.int32),
  )
  shells = device_shells(hs, "cpu")
  # Lane 1 of 2 from word 5 of a pool: the entries of the other lane interleave with its own.
  base, lanes = 5, 2
  stack = medium.make_stack(wp.zeros(base + medium.ENTRY_WORDS * nshell * lanes, dtype=wp.int32, device="cpu"), base, lanes)
  ev = wp.array(np.asarray([(s, m) for s, m, _ in events], np.int32), dtype=wp.int32, device="cpu")
  normals = wp.array(
    np.asarray([(-1.0 if enter else 1.0, 0.0, 0.0) for *_, enter in events], np.float32), dtype=wp.vec3, device="cpu"
  )
  out = wp.zeros((len(events), 5), dtype=wp.float32, device="cpu")
  wp.launch(_walk, dim=1, inputs=[table, shells, stack, ev, normals, 1, out], device="cpu")
  assert not stack.words.numpy()[:base].any()
  return out.numpy()


def test_stack_keeps_priority_and_entry_order():
  """Water (priority 1) in a glass (priority 2) whose wall it overlaps: entering the water inside
  the glass changes nothing; leaving the glass into the water bends 1.5 -> 1.33; leaving the water
  last returns to the world (row 2). Equal priorities nest by entry order."""
  # rows: 0 glass 1.5 (prio 2), 1 water 1.33 (prio 1), 2 world
  out = _walk_events([(0, 0, True), (1, 1, True), (0, 0, False), (1, 1, False)], [1.5, 1.33, 1.0], [2, 1, 0], 2)
  np.testing.assert_allclose(out[:, 0], (1, 0, 1, 1))
  np.testing.assert_allclose(out[:, 1:3], ((1.0, 1.5), (1.5, 1.5), (1.5, 1.33), (1.33, 1.0)), rtol=1e-6)
  np.testing.assert_allclose(out[:, 3:], ((0, 1), (0, 2), (1, 1), (2, 0)))
  # Equal priority: the later entered is on top; leaving the outer one first is a false interface.
  out = _walk_events([(0, 0, True), (1, 1, True), (0, 0, False), (1, 1, False)], [1.5, 1.33, 1.0], [0, 0, 0], 2)
  np.testing.assert_allclose(out[:, 0], (1, 1, 0, 1))
  np.testing.assert_allclose(out[:, 3], (0, 1, 1, 2))


@pytest.mark.parametrize("depth", [2, 3, 4, 12])
def test_stack_nests_without_a_depth_limit(depth: int):
  """`depth` concentric shells entered then left: every interface is real, the refraction indices
  step through each medium and back, the stack holds all `depth` at once."""
  ior = [1.1 + 0.05 * k for k in range(depth)] + [1.0]
  events = [(k, k, True) for k in range(depth)] + [(k, k, False) for k in reversed(range(depth))]
  out = _walk_events(events, ior, [0] * (depth + 1), depth)
  assert np.all(out[:, 0] == 1)
  assert out[depth - 1, 4] == depth
  expect_in = [1.0, *ior[: depth - 1]]
  np.testing.assert_allclose(out[:depth, 1], expect_in, rtol=1e-6)
  np.testing.assert_allclose(out[depth:, 2], [*reversed(ior[: depth - 1]), 1.0], rtol=1e-6)
  assert out[-1, 3] == depth


@wp.kernel(module="unique")
def _entry_codes(table: medium.MediumTable, shells: medium.Shells, stack: medium.MediumStack, out: wp.array1d[int]):
  first = medium.entry_code(shells, 0, 2)
  second = medium.entry_code(shells, 1, 4)
  out[0] = first
  out[1] = second
  out[2] = medium.entry_code(shells, 0, 0)
  out[3] = medium.entry_code(shells, 1, 2)
  out[4] = medium.entry_pair(shells, 5)[0]
  n = medium.push_shell(table, shells, stack, 0, 0, first, 0, 8, 1.5)
  n = medium.push_shell(table, shells, stack, n, 0, second, 1, 9, 1.33)
  n = medium.push_shell(table, shells, stack, n, 0, medium.entry_code(shells, 0, 1), 1, 10, 1.33)
  out[5] = n
  out[6] = medium.top_shell(shells, stack, n, 0)
  out[7] = medium.slot_entry(stack, 0, 0)
  out[8] = medium.slot_leaf(stack, 0, 0)
  medium.copy_stack(stack, stack, n, 0, 1)
  direction = wp.vec3(1.0, 0.0, 0.0)
  it = medium.interface_at(table, shells, stack, n, 1, 0, 0, 1.5, direction, direction)
  n = medium.cross(table, shells, stack, n, 1, medium.entry_code(shells, 0, 0), 0, -1, 1.5, it)
  out[9] = n
  out[10] = medium.slot_entry(stack, 0, 1)
  out[11] = medium.entry_pair(shells, out[10])[1]
  out[12] = medium.slot_entry(stack, 0, 0)


def test_split_shell_entrances_keep_the_same_stack_identity():
  """Two entry ids of the same shell share a slot, without rewriting its original entrance."""
  shells = device_shells(
    HostShells(
      instance_shell=np.array([0, 0, 0, 1, 1], np.int32),
      instance_faces=np.full(5, -1, np.int32),
      face_component=np.zeros(0, np.int32),
      flip=np.ones(2, np.int32),
      owner=np.array([0, 3], np.int32),
      entry_pairs=np.array([[0, 1], [0, 2], [1, 4]], np.int32),
    ),
    "cpu",
  )
  table = _table([1.5, 1.33, 1.0], [1, 1, 0])
  stack = medium.make_stack(wp.zeros(2 * 2 * medium.ENTRY_WORDS, dtype=int, device="cpu"), 0, 2)
  out = wp.empty(13, dtype=int, device="cpu")
  wp.launch(_entry_codes, dim=1, inputs=[table, shells, stack], outputs=[out], device="cpu")
  np.testing.assert_array_equal(out.numpy(), [3, 4, 0, -1, -1, 2, 1, 3, 8, 1, 4, 4, 3])


@wp.kernel
def _phase(g: float, u: wp.array2d[wp.float32], cos_out: wp.array1d[wp.float32], pdf_out: wp.array1d[wp.float32]):
  i = wp.tid()
  d, pdf = medium.sample_hg(g, wp.vec3(0.0, 0.0, 1.0), u[i, 0], u[i, 1])
  cos_out[i] = d[2]
  pdf_out[i] = pdf


@pytest.mark.parametrize("g", [0.0, 0.6, -0.6, 0.95])
def test_henyey_greenstein_sampling_matches_its_density(g: float):
  """Sampled cosines follow the HG marginal 2 pi p(cos) (histogram within its sampling error), the
  returned density is p, and p integrates to 1 over the sphere."""
  n = 200_000
  rng = np.random.default_rng(1)
  u = wp.array(rng.random((n, 2), dtype=np.float32), dtype=wp.float32, device="cpu")
  cos_out = wp.zeros(n, dtype=wp.float32, device="cpu")
  pdf_out = wp.zeros(n, dtype=wp.float32, device="cpu")
  wp.launch(_phase, dim=n, inputs=[g, u, cos_out, pdf_out], device="cpu")
  c = cos_out.numpy().astype(np.float64)

  def p(x: np.ndarray) -> np.ndarray:
    return (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * x) ** 1.5)

  np.testing.assert_allclose(pdf_out.numpy(), p(c), rtol=2e-3)
  edges = np.linspace(-1.0, 1.0, 21)
  hist = np.histogram(c, edges)[0] / n
  x = np.linspace(-1.0, 1.0, 200_001)
  cdf = np.concatenate([[0.0], np.cumsum(2 * math.pi * p(0.5 * (x[1:] + x[:-1])) * np.diff(x))])
  expect = np.diff(np.interp(edges, x, cdf))
  assert abs(cdf[-1] - 1.0) < 1e-4
  assert np.all(np.abs(hist - expect) <= 4.0 * np.sqrt(expect / n) + 1e-4), (hist, expect)


@wp.kernel
def _segments(
  sigma: wp.vec3,
  emission: wp.vec3,
  dist: wp.array1d[wp.float32],
  out: wp.array2d[wp.float32],
):
  i = wp.tid()
  t = medium.attenuation(sigma, dist[i])
  e = medium.segment_emission(sigma, emission, dist[i])
  out[i, 0] = t[0]
  out[i, 1] = e[0]
  out[i, 2] = e[1]
  out[i, 3] = medium.truncated_density(sigma, wp.vec3(1.0), 2.0, dist[i])
  out[i, 4] = medium.free_flight_density(sigma, dist[i])


def test_segment_terms_match_closed_forms():
  """Transmittance exp(-sigma d), emission e (1 - exp(-sigma d)) / sigma (e d when clear), and the
  channel-mixture densities integrate to 1 (truncated on [0, 2], free on [0, inf))."""
  sigma = wp.vec3(1.5, 0.0, 4.0)
  d = np.linspace(0.0, 2.0, 20_001, dtype=np.float32)
  out = wp.zeros((len(d), 5), dtype=wp.float32, device="cpu")
  wp.launch(
    _segments, dim=len(d), inputs=[sigma, wp.vec3(2.0, 3.0, 0.0), wp.array(d, device="cpu")], outputs=[out], device="cpu"
  )
  o = out.numpy().astype(np.float64)
  np.testing.assert_allclose(o[:, 0], np.exp(-1.5 * d), rtol=1e-6)
  np.testing.assert_allclose(o[:, 1], 2.0 * (1 - np.exp(-1.5 * d)) / 1.5, rtol=1e-5, atol=1e-7)
  np.testing.assert_allclose(o[:, 2], 3.0 * d, rtol=1e-6)
  assert abs(np.trapezoid(o[:, 3], d) - 1.0) < 1e-4
  far = np.linspace(0.0, 40.0, 400_001, dtype=np.float32)
  out = wp.zeros((len(far), 5), dtype=wp.float32, device="cpu")
  wp.launch(
    _segments,
    dim=len(far),
    inputs=[wp.vec3(1.5, 0.5, 4.0), wp.vec3(0.0), wp.array(far, device="cpu")],
    outputs=[out],
    device="cpu",
  )
  assert abs(np.trapezoid(out.numpy()[:, 4].astype(np.float64), far) - 1.0) < 1e-3


@wp.kernel
def _last_stratum(jitter: float, n: wp.array1d[wp.int32], out: wp.array2d[wp.float32]):
  i = wp.tid()
  u = medium.stratum(n[i] - 1, n[i], jitter)
  out[i, 0] = u
  out[i, 1] = medium.sample_truncated(1.0, wp.inf, u)


def test_the_top_of_the_last_stratum_draws_below_one():
  """The largest jitter in the last of n strata, where (n - 1 + jitter) / n rounds to 1 in float32,
  draws below 1, so the exponential truncated at an unbounded segment draws a finite distance."""
  n = np.array([2, 3, 4, 7, 16, 64], np.int32)
  out = wp.zeros((len(n), 2), dtype=wp.float32, device="cpu")
  wp.launch(_last_stratum, dim=len(n), inputs=[medium.BELOW_ONE, wp.array(n, device="cpu")], outputs=[out], device="cpu")
  o = out.numpy()
  assert np.all(o[:, 0] < 1.0), o[:, 0]
  assert np.all(np.isfinite(o[:, 1])), o[:, 1]
