"""Shadow rays through graph surfaces (`transport.make_graph_shadow`, run by
`SoftwareThinTracer.trace_ordered_batch` with `graphs`) against a CPU enumeration of every path of
each ray: straight shadow rays along +x through boxes whose graph leaves have mask and blend
coverage, thin panes, solids entered through one leaf of a Mix or an Add, an opaque leaf, two
glasses of the same or another index, a glass inside a higher priority medium and a ray starting
inside a solid entered through another leaf than the shell's own. Each branch's RGB throughput is
the product of exp(-sigma t) over its true segments, the 1 - F of each real interface (normal
incidence) and the leaf shares it took; the windows of one or eight rays a lane give the same
sums, the lanes' own stacks are left as they were, and a branch point past the pending depth
leaves nothing of the ray's sum."""

from __future__ import annotations

import dataclasses
import functools
import warnings
from collections.abc import Callable

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.kernels import medium, transport
from raywarp.core.kernels import wf_common as c
from raywarp.core.shade.lights.bvh import LightExtras
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.trace.optix import dispatch, thin_software
from raywarp.scene.model.shader_graph import GraphBuilder, Shader

DEVICE = "cpu"
WORLD_SIGMA = np.array([0.02, 0.04, 0.06])
HALF = 0.25
WIDTH = 8
DEPTH = 4
E = rw.scene.OpenPbrExtras


def _glass(color: tuple[float, float, float], ior: float, name: str, weight: float = 1.0) -> rw.Material:
  return rw.Material(
    transmission_weight=weight, specular_ior=ior, transmission_color=color, extras=E(transmission_depth=1.0), name=name
  )


def _blend(opacity: float, name: str) -> rw.Material:
  return rw.Material(
    base_color=(0.5, 0.5, 0.5),
    geometry_opacity=opacity,
    ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
    name=name,
  )


def _mask(opacity: float, name: str) -> rw.Material:
  return rw.Material(
    base_color=(0.5, 0.5, 0.5), geometry_opacity=opacity, ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.MASK), name=name
  )


# The leaves' base materials.
MATERIALS = {
  m.name: m
  for m in (
    _glass((0.5, 0.7, 0.9), 1.5, "glass"),
    _glass((0.9, 0.5, 0.6), 1.5, "glass_same"),
    _glass((0.8, 0.6, 0.4), 1.33, "glass_other"),
    _glass((0.6, 0.8, 0.7), 1.5, "partial", weight=0.6),
    rw.Material(
      transmission_weight=1.0, specular_ior=1.5, transmission_color=(0.9, 0.6, 0.3), geometry_thin_walled=True, name="thin"
    ),
    rw.Material(base_color=(0.5, 0.5, 0.5), name="diffuse"),
    _blend(0.3, "cover"),
    _mask(0.3, "mask_open"),
    _mask(0.7, "mask_shut"),
    _glass((0.7, 0.75, 0.8), 1.33, "water"),
  )
}


@dataclasses.dataclass(frozen=True)
class Leaf:
  """A leaf as the enumeration reads it: its weight, coverage, transmission, tint, index, its
  base row's absorption, whether that row bounds a medium (a solid candidate) and its priority."""

  w: float
  a: float = 1.0
  t: float = 0.0
  tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
  ior: float = 1.5
  sigma: tuple[float, float, float] = (0.0, 0.0, 0.0)
  medium: bool = False
  priority: int = 0


def _sigma(name: str) -> tuple[float, float, float]:
  return tuple(-np.log(np.asarray(MATERIALS[name].transmission_color)))  # depth 1


def _solid(name: str, w: float = 1.0, **over: float) -> Leaf:
  m = MATERIALS[name]
  return Leaf(w=w, t=m.transmission_weight, ior=m.specular_ior, sigma=_sigma(name), medium=True, **over)


GLASS = _solid("glass")


@dataclasses.dataclass(frozen=True)
class Body:
  """A box from x0 to x1 along the rays: a graph root's leaves (`graph`), or a plain medium shell
  (one solid leaf, `graph` False); `shell`: it bounds a medium (a graph with a solid candidate)."""

  x0: float
  x1: float
  leaves: tuple[Leaf, ...]
  shell: bool
  graph: bool = True


def _fresnel(n1: float, n2: float) -> float:
  return ((n1 - n2) / (n1 + n2)) ** 2


def _face_pass(leaves: tuple[Leaf, ...], n_top: float, entering: bool) -> np.ndarray:
  """What passes a graph face straight: each leaf's uncovered share and, where it enters no solid,
  its covered transmission through a pane (1 - F) / (1 + F)."""
  s = np.zeros(3)
  for leaf in leaves:
    s += leaf.w * (1.0 - leaf.a)
    if leaf.t > 0.0 and not (entering and leaf.medium):
      f = _fresnel(n_top, leaf.ior)
      s += np.clip(leaf.tint, 0.0, 1.0) * leaf.w * leaf.a * leaf.t * (1.0 - f) / (1.0 + f)
  return s


type Entry = tuple[int, tuple[float, float, float], float, int]  # body, sigma, ior, priority


def _push(stack: list[Entry], entry: Entry) -> list[Entry]:
  """`stack` with `entry` above every entry of a priority up to its own (`medium.push_shell`)."""
  at = next((i for i, e in enumerate(stack) if e[3] > entry[3]), len(stack))
  return [*stack[:at], entry, *stack[at:]]


def enumerate_paths(bodies: list[Body], x_start: float, x_end: float, stack: list[Entry] | None = None) -> np.ndarray:
  """The RGB transmittance of a ray along +x from `x_start` to `x_end` (its stack `stack`): the sum
  over every path through `bodies` of its throughput."""
  faces = sorted((x, k, front) for k, b in enumerate(bodies) for x, front in ((b.x0, True), (b.x1, False)) if x > x_start)

  def top(st: list[Entry]) -> tuple[np.ndarray, float]:
    return (np.asarray(st[-1][1]), st[-1][2]) if st else (WORLD_SIGMA, 1.0)

  def go(i: int, x: float, st: list[Entry], beta: np.ndarray) -> np.ndarray:
    sigma, n_top = top(st)
    if i == len(faces) or faces[i][0] >= x_end:
      return beta * np.exp(-sigma * (x_end - x))
    xf, k, front = faces[i]
    beta = beta * np.exp(-sigma * (xf - x))
    body = bodies[k]
    slot = next((j for j, e in enumerate(st) if e[0] == k), -1)
    if slot >= 0:  # leaving through the entry the path holds
      real = slot == len(st) - 1
      below = st[-2][2] if len(st) >= 2 else 1.0
      f = _fresnel(n_top, below) if real else 0.0
      return go(i + 1, xf, st[:slot] + st[slot + 1 :], beta * (1.0 - f))
    entering = front and body.shell
    total = np.zeros(3)
    if body.graph:
      total += go(i + 1, xf, st, beta * _face_pass(body.leaves, n_top, entering))
    for leaf in body.leaves:
      if not (entering and leaf.medium and leaf.t > 0.0):
        continue
      real = not st or leaf.priority >= st[-1][3]
      f = _fresnel(n_top, leaf.ior) if real else 0.0
      share = leaf.w * leaf.a * leaf.t if body.graph else 1.0
      inner = _push(st, (k, leaf.sigma, leaf.ior, leaf.priority))
      total += go(i + 1, xf, inner, beta * np.clip(leaf.tint, 0.0, 1.0) * share * (1.0 - f))
    return total

  return go(0, x_start, list(stack or []), np.ones(3))


# A case: the root's graph (base rows by name), its leaves as the enumeration reads them, whether
# the root bounds a medium.
type Graph = Callable[[GraphBuilder, dict[str, int]], Shader]


@dataclasses.dataclass(frozen=True)
class Case:
  graph: Graph
  leaves: tuple[Leaf, ...]
  shell: bool


CASES: dict[str, Case] = {
  "mask_open": Case(lambda g, m: g.leaf(m["mask_open"]), (Leaf(w=1.0, a=0.0),), False),
  "mask_shut": Case(lambda g, m: g.leaf(m["mask_shut"]), (Leaf(w=1.0),), False),
  "thin": Case(lambda g, m: g.leaf(m["thin"]), (Leaf(w=1.0, t=1.0, tint=(0.9, 0.6, 0.3)),), False),
  "solid": Case(lambda g, m: g.leaf(m["glass"]), (GLASS,), True),
  "partial": Case(lambda g, m: g.leaf(m["partial"]), (_solid("partial"),), True),
  "opaque": Case(lambda g, m: g.leaf(m["diffuse"]), (Leaf(w=1.0),), False),
  "same_ior": Case(
    lambda g, m: g.mix(g.const(0.3), g.leaf(m["glass"]), g.leaf(m["glass_same"])),
    (dataclasses.replace(GLASS, w=0.7), _solid("glass_same", 0.3)),
    True,
  ),
  "other_ior": Case(
    lambda g, m: g.mix(g.const(0.3), g.leaf(m["glass"]), g.leaf(m["glass_other"])),
    (dataclasses.replace(GLASS, w=0.7), _solid("glass_other", 0.3)),
    True,
  ),
  "glass_diffuse": Case(
    lambda g, m: g.mix(g.const(0.4), g.leaf(m["glass"]), g.leaf(m["diffuse"])),
    (dataclasses.replace(GLASS, w=0.6), Leaf(w=0.4)),
    True,
  ),
  "weight_0": Case(lambda g, m: g.mix(g.const(0.0), g.leaf(m["glass"]), g.leaf(m["diffuse"])), (GLASS,), True),
  "weight_1": Case(lambda g, m: g.mix(g.const(1.0), g.leaf(m["glass"]), g.leaf(m["diffuse"])), (Leaf(w=1.0),), True),
  "add": Case(lambda g, m: g.add(g.leaf(m["glass"]), g.leaf(m["cover"])), (GLASS, Leaf(w=1.0, a=0.3)), True),
}
# Rows past the cases: two graph boxes on one ray, a glass in a higher priority water box, a ray
# starting inside a Mix's second glass.
CHAIN, NESTED, INSIDE = "chain", "nested", "inside"
ROWS = [*CASES, CHAIN, NESTED, INSIDE]


def _y(row: str) -> float:
  return float(ROWS.index(row))


def _scene() -> tuple[rw.Scene, dict[str, int], dict[str, int]]:
  """A box of half size HALF at x = 0 per case in its own row (y), its root showing the case's graph
  (a double-sided instance: a root bounding no medium shows both faces); on the chain row the
  glass and cover Add at x = -1 and the two-glass Mix at x = 1; on the nested row the solid
  glass root inside a water box of half size 2 HALF of priority 1; on the inside row the glass /
  glass_other Mix. The world absorbs. Returns the scene, the instances' indices by row (the nested
  row's water as "water") and the material rows by name."""
  b = rw.SceneBuilder()
  rows = {name: b.add_material(m) for name, m in MATERIALS.items()}
  instances: dict[str, int] = {}
  doubled = rw.scene.InstanceFlags.DEFAULT | rw.scene.InstanceFlags.DOUBLE_SIDED

  def box(row: str, graph: Graph, x: float = 0.0, half: float = HALF, key: str | None = None) -> None:
    root = b.add_material(rw.Material(name=f"root_{key or row}"))
    g = GraphBuilder()
    b.set_material_graph(root, g.build(graph(g, rows)))
    instances[key or row] = len(instances)
    b.add_instance(
      "box",
      size=(half, half, half),
      material=root,
      xform=np.c_[np.eye(3), [x, _y(row), 0.0]],
      flags=doubled,
      path=f"/{key or row}",
    )

  for name, case in CASES.items():
    box(name, case.graph)
  box(CHAIN, CASES["add"].graph, x=-1.0)
  box(CHAIN, CASES["other_ior"].graph, x=1.0, key="chain_b")
  box(NESTED, CASES["solid"].graph)
  instances["water"] = len(instances)
  w = 2.0 * HALF
  b.add_instance(
    "box",
    size=(w, 1.6 * HALF, 1.6 * HALF),
    material=rows["water"],
    xform=np.c_[np.eye(3), [0.0, _y(NESTED), 0.0]],
    path="/water",
  )
  box(INSIDE, CASES["other_ior"].graph)
  b.meta["surface_ext"] = {str(rows["water"]): {"medium_priority": 1}}
  b.set_world_medium(rw.Medium(sigma_a=tuple(WORLD_SIGMA)))
  return b.build(), instances, rows


@functools.cache
def _renderer() -> tuple[rw.Renderer, dict[str, int], dict[str, int]]:
  """The scene's renderer after one depth frame: its traced geometry is built and posed."""
  scene, instances, rows = _scene()
  settings = rw.RenderSettings(outputs=rw.Outputs.of("depth"), performance=rw.settings.Performance(traversal="software"))
  r = rw.Renderer(rw.upload(scene, DEVICE), nworld=1, cameras=[rw.CameraSpec()], resolution=(4, 4), settings=settings)
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    r.render()
  return r, instances, rows


# A ray: its row, start and end x, the medium stack it starts in as (instance key, material) pairs.
type Ray = tuple[str, float, float, list[tuple[str, str]]]


def _expected(ray: Ray) -> np.ndarray:
  """The CPU enumeration of `ray`'s paths."""
  row, x0, x1, stack = ray
  if row == CHAIN:
    a, b = CASES["add"], CASES["other_ior"]
    bodies = [Body(-1.0 - HALF, -1.0 + HALF, a.leaves, a.shell), Body(1.0 - HALF, 1.0 + HALF, b.leaves, b.shell)]
  elif row == NESTED:
    water = _solid("water", priority=1)
    bodies = [Body(-2 * HALF, 2 * HALF, (water,), True, graph=False), Body(-HALF, HALF, (GLASS,), True)]
  else:
    case = CASES["other_ior" if row == INSIDE else row]
    bodies = [Body(-HALF, HALF, case.leaves, case.shell)]
  entries = [(len(bodies) - 1, _sigma(m), MATERIALS[m].specular_ior, 0) for _key, m in stack]
  return enumerate_paths(bodies, x0, x1, entries)


def _batch(
  lanes: list[list[Ray]], width: int, depth: int, steps: int = 2
) -> tuple[np.ndarray, transport.TransportWork, medium.MediaView, np.ndarray, np.ndarray]:
  """Runs the lanes' windows (`width` slots, `depth` pending parents) through the graph shadow
  kernel: each ray of weight (2, 1, 0.5) toward a light at its end. Returns each slot's weighted
  transmittance (lane, slot, RGB), the work, the media view and the pool's lane stacks before and
  after."""
  r, instances, rows = _renderer()
  ctx, frame = r.context(), r._frame()
  media = ctx.scene.media
  assert media is not None
  owner = media.shells.owner.tolist()
  nlane, shells = len(lanes), media.shells.count
  at = transport.bases(nlane, shells, depth)
  words = np.zeros(transport.pool_words(nlane, shells, depth, width), np.int32)
  reals = words.view(np.float32)
  n = nlane * width
  ray0, weight, meta = np.zeros((n, 4), np.float32), np.zeros((n, 3), np.float32), np.zeros((n, 3), np.int32)
  flags = c.SH_FLAG_TRANSLUCENT | c.SH_FLAG_TINTED
  for lane, rays in enumerate(lanes):
    stack = rays[0][3]
    assert all(ray[3] == stack for ray in rays)
    for k, (key, m) in enumerate(stack):
      e = at.stack + medium.ENTRY_WORDS * (k * nlane + lane)
      words[e : e + 3] = owner.index(instances[key]), rows[m], -1
      reals[e + 3] = MATERIALS[m].specular_ior
    words[at.event + c.EV_VALID * nlane + lane] = words[at.event + c.EV_TOTAL * nlane + lane] = len(rays)
    out = at.output + lane
    words[out + c.START_SIZE * nlane] = len(stack)
    words[out + c.START_SHELL * nlane] = words[out + c.START_MEDIUM * nlane] = words[out + c.START_LEAF * nlane] = -1
    words[out + c.START_PIXEL * nlane] = lane
    words[out + c.START_CHANNEL * nlane] = -1
    for j, (row, x0, x1, _) in enumerate(rays):
      i = lane * width + j
      ray0[i] = (x0, _y(row) + 0.05, 0.05, x1 - x0)
      weight[i] = (2.0, 1.0, 0.5)
      meta[i] = (flags << c.FLAG_SHIFT, i, 0)
      e = at.extra + c.SLOT_WORDS * i
      reals[e : e + 3] = (1.0, 0.0, 0.0)
      words[e + c.SLOT_LI] = -1
  before = words[at.stack : at.shadow].copy()
  pool = wp.array(words, dtype=wp.int32, device=DEVICE)
  ctl = np.zeros(transport.CTL_WORDS, np.int32)
  ctl[[transport.CTL_LANES, transport.CTL_DEPTH, transport.CTL_WIDTH, transport.CTL_SLOTS]] = nlane, depth, width, shells
  ctl[[transport.CTL_STEP, transport.CTL_STEPS]] = 0, steps
  view = medium.MediaView()
  view.table, view.shells = media.table, media.shell_table
  view.guard = 4096
  view.error = wp.zeros(medium.ERROR_WORDS, dtype=wp.int32, device=DEVICE)
  view.error_dist = wp.zeros(1, dtype=wp.float32, device=DEVICE)
  work = transport.TransportWork()
  work.ctl = wp.array(ctl, dtype=wp.int32, device=DEVICE)
  work.sq.ray0 = wp.array(ray0, dtype=wp.vec4, device=DEVICE)
  work.sq.weight = wp.array(weight, dtype=wp.vec3, device=DEVICE)
  work.sq.meta = wp.array(meta, dtype=wp.vec3i, device=DEVICE)
  for name in ("accum_hdr", "accum_direct", "accum_indirect"):
    setattr(work.sq, name, wp.zeros(n, dtype=wp.vec3, device=DEVICE))
  work.media = view
  lit = Lights()
  lit.extras = wp.zeros(0, dtype=LightExtras, device=DEVICE)
  _geo, mats, _lit, cams, _env, out_arrays = dispatch.build_wavefront_structs(ctx, frame, None)
  tracer = thin_software.SoftwareThinTracer(wp.get_device(DEVICE))
  tracer.trace_ordered_batch(
    ctx, frame, (mats, lit, cams, out_arrays), pool, work, nlane, alpha_cutout=False, cull=True, graphs=True
  )
  hdr = work.sq.accum_hdr.numpy().astype(np.float64).reshape(nlane, width, 3)
  return hdr, work, view, before, pool.numpy()[at.stack : at.shadow]


def _through(row: str) -> Ray:
  return (row, -3.0, 3.0, [])


INSIDE_RAY: Ray = (INSIDE, 0.0, 3.0, [(INSIDE, "glass_other")])
RAYS = [*(_through(row) for row in [*CASES, CHAIN, NESTED]), INSIDE_RAY]


def _close(got: np.ndarray, want: np.ndarray) -> None:
  np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-5 * max(1.0, float(np.abs(want).max())))


@pytest.mark.parametrize("width", [1, WIDTH])
def test_graph_shadows_sum_every_path_of_each_ray(width: int) -> None:
  """Each slot holds its weight times the sum over its ray's enumerated paths, whether the lanes
  hold one ray or eight; the opaque leaves block, the open mask and the uncovered shares pass;
  the lanes' stacks are as they were."""
  plain = [ray for ray in RAYS if not ray[3]]
  lanes = [plain[k : k + width] for k in range(0, len(plain), width)] + [[INSIDE_RAY]]
  hdr, _work, view, before, after = _batch(lanes, width, DEPTH)
  assert int(view.error.numpy()[0]) == 0
  np.testing.assert_array_equal(after, before)
  w = np.array([2.0, 1.0, 0.5])
  for lane, rays in enumerate(lanes):
    for j, ray in enumerate(rays):
      _close(hdr[lane, j], w * _expected(ray))
  got = {ray[0]: hdr[lane, j] for lane, rays in enumerate(lanes) for j, ray in enumerate(rays)}
  for zero in ("opaque", "mask_shut", "weight_1"):
    np.testing.assert_array_equal(got[zero], 0.0)
  for through in ("mask_open", "thin", "solid", "add", "chain", "nested", "inside"):
    assert got[through].min() > 1e-3, through


def test_a_branch_point_past_the_pending_depth_keeps_nothing_of_the_ray() -> None:
  """The chain needs two pending parents (the first box's straight share goes on while its glass
  waits): with D = 1 its slot stays zero and the block asks for depth 2; with D = 2 it is the
  enumeration's sum. On the last ladder step the frame fails instead."""
  chain = _through(CHAIN)
  hdr, work, view, _, _ = _batch([[chain]], 1, 1)
  np.testing.assert_array_equal(hdr, 0.0)
  assert int(work.ctl.numpy()[transport.CTL_OVERFLOW]) == 2
  assert int(view.error.numpy()[0]) == 0
  hdr, work, view, _, _ = _batch([[chain]], 1, 2)
  _close(hdr[0, 0], np.array([2.0, 1.0, 0.5]) * _expected(chain))
  assert int(work.ctl.numpy()[transport.CTL_OVERFLOW]) == 0
  _hdr, _work, view, _, _ = _batch([[chain]], 1, 1, steps=1)
  err = view.error.numpy()
  assert int(err[medium.ERROR_CODE]) == medium.ERROR_PENDING_DEPTH
  assert int(err[medium.ERROR_COUNT]) == 2
