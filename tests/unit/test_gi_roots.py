"""The GI roots of the transport (`kernels/transport.py`, `GiRoots`): their staged rows within the
transport's budget, a block's roots started from the bake's first rays and hits (`gi_init`), and
their targets written whole, once, only when the block ended without an overflow or a failure
(`gi_commit`, `gi_delivered`); the probe hit's diffuse feedback (`wf_gi.probe_bounce`)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from raywarp.core.kernels import medium, transport, wf_gi
from raywarp.core.kernels.wf_common import CL_FLAG_UNCULLED, ClosestBatch, VisBuffer, _pack_wf
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.gi.cube import Cube
from raywarp.core.shade.gi.probes import MISS_DISTANCE
from raywarp.core.shade.materials import material
from raywarp.core.trace.optix import transport_run

DEVICE = "cpu"
MISS = float(np.float32(MISS_DISTANCE))


@pytest.mark.parametrize("groups", [0, 1, 9])
def test_staged_rows_take_their_bytes_from_the_budget(groups: int):
  """12 bytes a lane a group: the pool, its overhead and the rows stay within the budget, the rows
  hold every lane of the widest shape, and more rows leave fewer lanes."""
  runner = transport_run.TransportRunner(wp.get_device(DEVICE))
  q = runner._ensure(2, 4, 8, None, groups)  # noqa: SLF001 (the pool's sizing)
  assert runner.words is not None
  staged = 0 if runner.staged is None else 12 * runner.staged.shape[0]
  assert (runner.staged is None) == (groups == 0)
  assert staged >= 12 * groups * q
  assert (
    4 * runner.words.shape[0] + staged + transport_run.overhead_bytes(q, wp.get_device(DEVICE)) <= transport_run.BUDGET_BYTES
  )
  assert all(transport.pool_words(s.lanes, 2, s.depth, s.width) <= runner.words.shape[0] for s in runner.shapes)
  bare = transport_run.TransportRunner(wp.get_device(DEVICE))._ensure(2, 4, 8, None, 0)  # noqa: SLF001
  assert q <= bare and (groups == 0) == (q == bare)


def _pool(lanes: int) -> tuple[wp.array, wp.array, wp.array]:
  """A block of `lanes` lanes (2 shells, D 4, W 8) and its control words; its error words."""
  words = wp.zeros(transport.pool_words(lanes, 2, 4, 8), dtype=wp.int32, device=DEVICE)
  ctl = np.zeros(transport.CTL_WORDS, np.int32)
  ctl[[transport.CTL_LANES, transport.CTL_DEPTH, transport.CTL_WIDTH, transport.CTL_SLOTS]] = lanes, 4, 8, 2
  return words, wp.array(ctl, dtype=wp.int32, device=DEVICE), wp.zeros(medium.ERROR_WORDS, dtype=wp.int32, device=DEVICE)


def _set(ctl: wp.array, **words: int) -> None:
  c = ctl.numpy()
  for name, value in words.items():
    c[getattr(transport, f"CTL_{name.upper()}")] = value
  ctl.assign(c)


def _first(n: int, lengths: list[float], worlds: list[int]) -> ClosestBatch:
  """`n` first rays (unit u from (u, 0, 0) along +z, length `lengths[u]`, world `worlds[u]`) and
  hits (instance 100 + u)."""
  cb = ClosestBatch()
  cb.ray0 = wp.array([(float(u), 0.0, 0.0, lengths[u]) for u in range(n)], dtype=wp.vec4, device=DEVICE)
  cb.direction = wp.array([(0.0, 0.0, 1.0)] * n, dtype=wp.vec3, device=DEVICE)
  cb.meta = wp.array([(_pack_wf(worlds[u], CL_FLAG_UNCULLED), -1) for u in range(n)], dtype=wp.vec2i, device=DEVICE)
  cb.count = wp.array([n], dtype=wp.int32, device=DEVICE)
  cb.capacity = n
  cb.vis = VisBuffer()
  cb.vis.data = wp.array([(100 + u, 0, 0, 0) for u in range(n)], dtype=wp.vec4ui, device=DEVICE)
  return cb


def _work(
  goal: int, ctl: wp.array, error: wp.array, roots: transport.GiRoots, lanes: int, groups: int
) -> transport.TransportWork:
  work = transport.TransportWork()
  work.ctl = ctl
  work.goal = goal
  view = medium.MediaView()
  view.error = error
  view.error_dist = wp.zeros(1, dtype=wp.float32, device=DEVICE)
  view.target = goal
  work.media = view
  sq = transport.BoundedShadowBatch()
  sq.accum_hdr = wp.zeros(lanes * max(groups, 1), dtype=wp.vec3, device=DEVICE)
  sq.accum_direct = wp.zeros(lanes, dtype=wp.vec3, device=DEVICE)
  work.sq = sq
  work.gi = roots
  return work


def _roots(runner: transport_run.TransportRunner, first: ClosestBatch, keys: list[tuple[int, int, int]]) -> transport.GiRoots:
  key = wp.array(keys, dtype=wp.vec3i, device=DEVICE)
  return runner.gi_roots(first, key, 0.25, Cube())


def test_init_starts_each_root_from_its_first_ray_and_hit():
  """A block's lane k starts unit CTL_START + k: its ray, world, cone, key and hit, an empty
  stack, its wall none and its sky 0, its staged rows cleared; a unit without a ray and the lanes
  past the roots stay idle."""
  lanes, n = 4, 6
  words, ctl, error = _pool(lanes)
  reals = words.view(wp.float32)
  runner = transport_run.TransportRunner(wp.get_device(DEVICE))
  first = _first(n, [5.0, 6.0, -1.0, 7.0, 8.0, 9.0], [0, 0, 0, 1, 0, 0])
  roots = _roots(runner, first, [(11 * u, 22 * u, u % 2) for u in range(n)])
  roots.groups = 3
  work = _work(transport.GOAL_BASIS, ctl, error, roots, lanes, 3)
  work.sq.accum_hdr.fill_(wp.vec3(9.0))
  work.sq.accum_direct.fill_(wp.vec3(9.0))
  _set(ctl, init=1, start=1, roots=3, active=3)
  wp.launch(transport.gi_init, dim=lanes, inputs=[words, reals, work], device=DEVICE)
  w, r = words.numpy(), reals.numpy()
  b, root, ev = 0, 64 * lanes, 64 * lanes + transport.ROOT_WORDS * lanes
  col = lambda base, c, k: base + c * lanes + k  # noqa: E731
  assert [w[col(b, transport.S_LANE, k)] for k in range(lanes)] == [0, -1, 2, -1]
  for k, unit in ((0, 1), (2, 3)):
    assert r[col(b, transport.S_ORIGIN, k)] == float(unit)
    assert r[col(b, transport.S_DIRECTION + 2, k)] == 1.0
    assert r[col(b, transport.S_REMAINING, k)] == [5.0, 6.0, -1.0, 7.0][unit]
    assert r[col(b, transport.S_SPREAD, k)] == 0.25 and r[col(b, transport.S_BETA, k)] == 1.0
    assert w[col(b, transport.S_WORLD, k)] == (1 if unit == 3 else 0)
    assert w[col(b, transport.S_SAMPLE, k)] == unit and w[col(b, transport.S_CAMERA, k)] == 0
    assert w[col(b, transport.S_KEY_LO, k)] == 11 * unit and w[col(b, transport.S_RNG, k)] == 22 * unit
    assert w[col(b, transport.S_STACK, k)] == 0 and w[col(b, transport.S_KIND, k)] == transport.KIND_CAMERA
    assert w[col(ev, transport.EV_HIT, k)] == 100 + unit
    assert w[col(ev, transport.EV_PHASE, k)] == transport.PHASE_EVENT
  for k in range(3):
    assert r[col(root, transport.R_DIST, k)] == MISS and r[col(root, transport.R_SKY, k)] == 0.0
    assert w[col(root, transport.R_FLAGS, k)] == 0 and w[col(root, transport.R_PIXEL, k)] == 1 + k
  np.testing.assert_array_equal(work.sq.accum_hdr.numpy(), 0.0)
  np.testing.assert_array_equal(work.sq.accum_direct.numpy(), 0.0)


@wp.kernel
def _stage(
  words: wp.array1d[wp.int32],
  reals: wp.array1d[wp.float32],
  work: transport.TransportWork,
  flags: wp.array1d[wp.int32],
):
  """Lane k's root record: flags `flags[k]`, wall 1 + k, sky 0.5 k; its staged rows 10 k + g
  (accum_direct 20 k)."""
  k = wp.tid()
  lay = transport.layout_of(words, reals, work.ctl)
  transport.set_i(lay, lay.root_base, transport.R_FLAGS, k, flags[k])
  transport.set_f(lay, lay.root_base, transport.R_DIST, k, 1.0 + float(k))
  transport.set_f(lay, lay.root_base, transport.R_SKY, k, 0.5 * float(k))
  groups = wp.max(work.gi.groups, 1)
  for g in range(groups):
    work.sq.accum_hdr[k * groups + g] = wp.vec3(float(10 * k + g))
  work.sq.accum_direct[k] = wp.vec3(float(20 * k))


def _commit(words: wp.array, work: transport.TransportWork, lanes: int) -> None:
  reals = words.view(wp.float32)
  wp.launch(transport.gi_commit, dim=lanes, inputs=[words, reals, work], device=DEVICE)
  wp.launch(transport.gi_delivered, dim=1, inputs=[work], device=DEVICE)


def _probe_targets(roots: transport.GiRoots, n: int) -> None:
  roots.total = wp.full(n, wp.vec3(-7.0), dtype=wp.vec3, device=DEVICE)
  roots.fixed = wp.full(n, wp.vec3(-7.0), dtype=wp.vec3, device=DEVICE)
  roots.dist = wp.full(n, -7.0, dtype=wp.float32, device=DEVICE)
  roots.sky = wp.full(n, -7.0, dtype=wp.float32, device=DEVICE)
  roots.weight = wp.full(n, wp.vec3(-7.0), dtype=wp.vec3, device=DEVICE)
  roots.at = wp.full(n, -7.0, dtype=wp.float32, device=DEVICE)
  roots.normals = wp.zeros(n, dtype=wp.vec2ui, device=DEVICE)


def test_probe_roots_are_written_whole_once_their_block_ended():
  """Unit CTL_START + k gets lane k's staged light, fixed light, wall and sky; a root inside a
  solid (its wall a fully covering back face, its tree never branched) its wall times
  BACKFACE_DISTANCE and nothing else, one that branched its light; a unit without a ray none and
  MISS_DISTANCE; a unit whose page is -1 nothing. Nothing while a state is left, after an overflow
  or a failure, and a block is written once."""
  lanes, n = 5, 7
  words, ctl, error = _pool(lanes)
  reals = words.view(wp.float32)
  runner = transport_run.TransportRunner(wp.get_device(DEVICE))
  first = _first(n, [1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0], [0] * n)
  keys = [(0, 0, 0)] * n
  keys[5] = (0, 0, -1)
  roots = _roots(runner, first, keys)
  _probe_targets(roots, n)
  work = _work(transport.GOAL_PROBE, ctl, error, roots, lanes, 1)
  back, split = transport.ROOT_BACK, transport.ROOT_SPLIT
  flags = wp.array([0, back, back | split, 0, 0], dtype=wp.int32, device=DEVICE)
  wp.launch(_stage, dim=lanes, inputs=[words, reals, work, flags], device=DEVICE)
  ready = {"start": 1, "roots": lanes, "active": 0, "overflow": 0, "delivered": 0}
  for blocked in ({"active": 1}, {"overflow": 1}, {"delivered": 1}):
    _set(ctl, **{**ready, **blocked})
    _commit(words, work, lanes)
    np.testing.assert_array_equal(roots.dist.numpy(), -7.0)
  error.assign(np.r_[medium.ERROR_PATH_EVENTS, np.zeros(medium.ERROR_WORDS - 1, np.int32)].astype(np.int32))
  _set(ctl, **ready)
  _commit(words, work, lanes)
  np.testing.assert_array_equal(roots.dist.numpy(), -7.0)
  error.zero_()
  _commit(words, work, lanes)
  assert ctl.numpy()[transport.CTL_DELIVERED] == 1
  total, fixed = roots.total.numpy()[:, 0], roots.fixed.numpy()[:, 0]
  dist, sky = roots.dist.numpy(), roots.sky.numpy()
  # units 1..5 from lanes 0..4
  assert (total[1], fixed[1], dist[1], sky[1]) == (0.0, 0.0, 1.0, 0.0)
  assert (total[2], fixed[2], sky[2]) == (0.0, 0.0, 0.0)
  assert dist[2] == pytest.approx(gi_kernels.BACKFACE_DISTANCE * 2.0)
  assert (total[3], fixed[3], dist[3], sky[3]) == (20.0, 40.0, 3.0, 1.0)
  assert (total[4], fixed[4], dist[4], sky[4]) == (0.0, 0.0, MISS, 0.0)
  assert (dist[5], dist[0], dist[6]) == (-7.0, -7.0, -7.0)
  assert roots.at.numpy()[1] == -1.0 and roots.weight.numpy()[1, 0] == 0.0
  # A second pass of the same block writes nothing again.
  work.sq.accum_hdr.fill_(wp.vec3(5.0))
  _commit(words, work, lanes)
  assert roots.total.numpy()[3, 0] == 20.0


@pytest.mark.parametrize("goal", [transport.GOAL_BASIS, transport.GOAL_BOUNCE])
def test_basis_roots_write_their_groups_at_their_probe_and_ray(goal: int):
  """Unit v = first_unit + CTL_START + k is ray v // nprobe of probe first_probe + v % nprobe: its
  groups' light to basis[g, probe, r]; the first trace also its wall, sky and an empty bounce
  hit."""
  lanes, groups, nprobe, nray = 2, 3, 3, 4
  words, ctl, error = _pool(lanes)
  reals = words.view(wp.float32)
  runner = transport_run.TransportRunner(wp.get_device(DEVICE))
  first = _first(4, [1.0] * 4, [0] * 4)
  roots = _roots(runner, first, [(0, 0, 0)] * 4)
  roots.groups, roots.nprobe, roots.first_probe, roots.first_unit = groups, nprobe, 1, 5
  roots.basis = wp.full((groups, 1 + nprobe, nray), wp.vec3(-7.0), dtype=wp.vec3, device=DEVICE)
  roots.basis_dist = wp.full((1 + nprobe, nray), -7.0, dtype=wp.float32, device=DEVICE)
  roots.basis_sky = wp.full((1 + nprobe, nray), -7.0, dtype=wp.float32, device=DEVICE)
  hits = gi_kernels.RayHits()
  hits.fixed = wp.full((1 + nprobe, nray), wp.vec3(-7.0), dtype=wp.vec3, device=DEVICE)
  hits.weight = wp.zeros((1 + nprobe, nray), dtype=wp.vec3h, device=DEVICE)
  hits.at = wp.full((1 + nprobe, nray), -7.0, dtype=wp.float32, device=DEVICE)
  hits.normals = wp.zeros((1 + nprobe, nray), dtype=wp.vec2ui, device=DEVICE)
  roots.hits = hits
  work = _work(goal, ctl, error, roots, lanes, groups)
  wp.launch(_stage, dim=lanes, inputs=[words, reals, work, wp.zeros(lanes, dtype=wp.int32, device=DEVICE)], device=DEVICE)
  _set(ctl, start=2, roots=lanes)
  _commit(words, work, lanes)
  basis = roots.basis.numpy()[..., 0]
  for k in range(lanes):
    v = 5 + 2 + k
    r, probe = v // nprobe, 1 + v % nprobe
    assert basis[:, probe, r].tolist() == [10.0 * k + g for g in range(groups)]
    if goal == transport.GOAL_BASIS:
      assert roots.basis_dist.numpy()[probe, r] == 1.0 + k
      assert roots.basis_sky.numpy()[probe, r] == 0.5 * k
      assert roots.hits.at.numpy()[probe, r] == -1.0
    else:
      assert roots.basis_dist.numpy()[probe, r] == -7.0
  assert np.count_nonzero(basis != -7.0) == lanes * groups


@wp.kernel
def _bounce(diffuse: wp.vec3, occlusion: float, coat: float, share: wp.vec3, e: wp.vec3, out: wp.array1d[wp.vec3]):
  lobes = material.Lobes()
  lobes.diffuse_color = diffuse
  lobes.coat_albedo = coat
  surf = material.Surface()
  surf.occlusion = occlusion
  out[0] = wp.cw_mul(wp.cw_mul(share, wf_gi.probe_bounce(lobes, surf)), e)


def test_the_bounce_keeps_the_diffuse_share_of_the_feedback():
  """B = S x diffuse x occlusion x BOUNCE_ENERGY x (1 - coat albedo) x E: S 0.5, diffuse 0.8,
  occlusion 0.5, coat 0.25 and E 2 give 0.261; no diffuse, no bounce."""
  out = wp.zeros(1, dtype=wp.vec3, device=DEVICE)
  args = [wp.vec3(0.8), 0.5, 0.25, wp.vec3(0.5), wp.vec3(2.0)]
  wp.launch(_bounce, dim=1, inputs=[*args, out], device=DEVICE)
  np.testing.assert_allclose(out.numpy()[0], 0.261, rtol=1e-6)
  wp.launch(_bounce, dim=1, inputs=[wp.vec3(0.0), *args[1:], out], device=DEVICE)
  np.testing.assert_array_equal(out.numpy()[0], 0.0)
