"""The ordered shadow query through media (`trace/accel/query.make_ordered_shadow`) and the
transport's shadow batch over it (`SoftwareThinTracer.trace_ordered_batch`) against closed forms:
true segment lengths in the shells and the world medium, the Fresnel transmittance of real
interfaces, total internal reflection, a shadow ray starting in a medium, a light inside one,
nested shells, an opaque blocker past the media and rays that any casting hit blocks."""

from __future__ import annotations

import functools
import math
import warnings

import numpy as np
import warp as wp

import raywarp as rw
from raywarp.core.kernels import medium
from raywarp.core.kernels import wf_common as c
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.rays import SoftwareGeometry
from raywarp.core.kernels.generic import concrete
from raywarp.core.shade.lights.bvh import LightExtras
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.trace.accel import query
from raywarp.core.trace.optix import thin_software

DEVICE = "cpu"
WORLD_SIGMA = (0.1, 0.2, 0.3)
GLASS = (0.5, 0.7, 0.9)
WATER = (0.8, 0.6, 0.4)


def _sigma(color: tuple[float, float, float], depth: float) -> np.ndarray:
  return -np.log(np.asarray(color)) / depth


def _fresnel(n1: float, n2: float) -> float:
  return ((n1 - n2) / (n1 + n2)) ** 2


def _scene() -> rw.Scene:
  """A glass cube (half 0.5, IOR 1.5) holding a water cube (half 0.25, IOR 1.33, higher priority)
  at the origin, an opaque box at x = 5, in an absorbing world. Instances 0 and 1 own shells 0, 1
  of media (material rows) 0, 1."""
  b = rw.SceneBuilder()
  glass = b.add_material(
    rw.Material(
      transmission_weight=1.0, specular_ior=1.5, transmission_color=GLASS, extras=rw.scene.OpenPbrExtras(transmission_depth=1.0)
    )
  )
  water = b.add_material(
    rw.Material(
      transmission_weight=1.0,
      specular_ior=1.33,
      transmission_color=WATER,
      extras=rw.scene.OpenPbrExtras(transmission_depth=1.0),
    )
  )
  wall = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  b.add_instance("box", size=(0.5, 0.5, 0.5), material=glass, path="/glass")
  b.add_instance("box", size=(0.25, 0.25, 0.25), material=water, path="/water")
  b.add_instance("box", size=(0.2, 2.0, 2.0), material=wall, xform=np.c_[np.eye(3), [5.0, 0.0, 0.0]], path="/wall")
  b.meta["surface_ext"] = {"1": {"medium_priority": 1}}
  b.set_world_medium(rw.Medium(sigma_a=WORLD_SIGMA))
  return b.build()


@functools.cache
def _kernel() -> wp.Kernel:
  shadow = query.make_ordered_shadow(
    types=thin_software._ALL_SHAPE_TYPES,
    trees=thin_software._UNIVERSAL_TREES,
    cull_backfaces=True,
    two_sided=True,
    ordered=False,
    alpha=None,
    switches=toggles.BACKFACE_CULLING,
    bound=thin_software._UNIVERSAL_BOUND,
  )

  @wp.kernel(module="unique", enable_backward=False, module_options=thin_software._sw_module_options())
  @concrete(geo=thin_software._LIVE_SW_GEO)
  def ordered(
    geo: SoftwareGeometry,
    view: medium.MediaView,
    extras: wp.array1d[LightExtras],
    rays: wp.array2d[wp.vec3],
    max_dist: wp.array1d[wp.float32],
    sizes: wp.array1d[wp.int32],
    out: wp.array1d[wp.vec3],
  ):
    i = wp.tid()
    out[i] = shadow(geo, 0, rays[i, 0], rays[i, 1], max_dist[i], view, i, sizes[i], i, extras, -1, False)

  return ordered


@functools.cache
def _renderer() -> rw.Renderer:
  """The scene's renderer after one frame: its traced geometry is built and posed."""
  r = rw.Renderer(rw.upload(_scene(), DEVICE), nworld=1, cameras=[rw.CameraSpec()], resolution=(8, 8))
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    r.render()
  return r


def _stacks(stacks: list[list[tuple[int, int]]]) -> tuple[medium.MediumStack, np.ndarray]:
  """Each lane's stack, given as (instance, medium row) pairs outermost first, entered with its
  medium's index without a leaf, and the sizes."""
  media = _renderer().context().scene.media
  assert media is not None
  owner, ior = media.shells.owner.tolist(), media.rows.ior
  q, s = len(stacks), media.shells.count
  words = np.zeros((s, q, medium.ENTRY_WORDS), np.int32)
  sizes = np.zeros(q, np.int32)
  for i, st in enumerate(stacks):
    for k, (inst, mat) in enumerate(st):
      words[k, i, :3] = owner.index(inst), mat, -1
      words[k, i, 3] = np.float32(ior[mat]).view(np.int32)
    sizes[i] = len(st)
  return medium.make_stack(wp.array(words.ravel(), dtype=wp.int32, device=DEVICE), 0, q), sizes


def _view(stacks: list[list[tuple[int, int]]]) -> tuple[medium.MediaView, np.ndarray]:
  """The media of the scene with lanes starting in `stacks` (`_stacks`) and their shadow stacks
  (filled by the query or `start_shadow`)."""
  media = _renderer().context().scene.media
  assert media is not None
  view = medium.MediaView()
  view.table, view.shells = media.table, media.shell_table
  view.stack, sizes = _stacks(stacks)
  view.shadow, _ = _stacks([[] for _ in stacks])
  view.guard = 4096
  view.error = wp.zeros(medium.ERROR_WORDS, dtype=wp.int32, device=DEVICE)
  view.error_dist = wp.zeros(1, dtype=wp.float32, device=DEVICE)
  return view, sizes


def _query(cases: list[tuple[tuple[float, ...], tuple[float, ...], float, list[tuple[int, int]]]]) -> np.ndarray:
  r = _renderer()
  geo = thin_software._build_universal_sw_geo(r.context(), r._frame(), cull=True, hidden_flex=None)
  q = len(cases)
  view, sizes = _view([case[3] for case in cases])
  # The query walks its shadow stack: start it as the lane's.
  view.shadow = view.stack
  rays = np.array([[case[0], np.asarray(case[1]) / np.linalg.norm(case[1])] for case in cases], np.float32)
  out = wp.zeros(q, dtype=wp.vec3, device=DEVICE)
  extras = wp.zeros(0, dtype=LightExtras, device=DEVICE)
  wp.launch(
    _kernel(),
    dim=q,
    inputs=[
      geo,
      view,
      extras,
      wp.array(rays, dtype=wp.vec3, device=DEVICE),
      wp.array(np.asarray([case[2] for case in cases], np.float32), device=DEVICE),
      wp.array(sizes, device=DEVICE),
      out,
    ],
    device=DEVICE,
  )
  assert int(view.error.numpy()[0]) == 0
  return out.numpy().astype(np.float64)


def _closed_forms() -> dict[str, np.ndarray]:
  sw, sg, sh = np.asarray(WORLD_SIGMA), _sigma(GLASS, 1.0), _sigma(WATER, 1.0)
  f_ag, f_gw = _fresnel(1.0, 1.5), _fresnel(1.5, 1.33)
  through = np.exp(-sw * 5.0) * np.exp(-sg * 0.5) * np.exp(-sh * 0.5) * (1.0 - f_ag) ** 2 * (1.0 - f_gw) ** 2
  return {
    "through": through,
    "from_glass": np.exp(-sg * 0.1) * (1.0 - f_ag) * np.exp(-sw * 2.5),
    # The light at x = -0.4: 2.5 m of world, then 0.1 m of glass.
    "light_in_glass": np.exp(-sw * 2.5) * (1.0 - f_ag) * np.exp(-sg * 0.1),
    # Past the water cube (y = 0.4): glass only.
    "glass_only": np.exp(-sw * 5.0) * np.exp(-sg * 1.0) * (1.0 - f_ag) ** 2,
    "world_only": np.exp(-sw * 2.0),
  }


_S = 1.0 / math.sqrt(2.0)
_GLASS = (0, 0)
# (origin, direction, max distance, the origin's stack as (instance, medium row) pairs).
_THROUGH = ((-3.0, 0.1, 0.05), (1.0, 0.0, 0.0), 6.0, [])
_FROM_GLASS = ((0.4, 0.1, 0.05), (1.0, 0.0, 0.0), 2.6, [_GLASS])
_LIGHT_IN_GLASS = ((-3.0, 0.1, 0.05), (1.0, 0.0, 0.0), 2.6, [])
_TIR = ((0.0, -0.45, 0.4), (_S, _S, 0.0), 1.0, [_GLASS])
_BLOCKED = ((-3.0, 0.1, 0.05), (1.0, 0.0, 0.0), 11.0, [])
_GLASS_ONLY = ((-3.0, 0.4, 0.05), (1.0, 0.0, 0.0), 6.0, [])
_WORLD_ONLY = ((-3.0, 0.1, 0.05), (1.0, 0.0, 0.0), 2.0, [])
_OUT_OF_GLASS = ((0.4, 0.1, 0.05), (1.0, 0.0, 0.0), 1.0, [_GLASS])


def test_ordered_shadow_matches_segments_and_interfaces():
  """Each case's RGB transmittance is the product of exp(-sigma t) over its true segments and
  1 - F at every real interface (normal incidence), 0 past the critical angle or a blocker."""
  want = _closed_forms()
  got = _query([_THROUGH, _FROM_GLASS, _LIGHT_IN_GLASS, _TIR, _BLOCKED, _GLASS_ONLY])
  np.testing.assert_allclose(got[0], want["through"], rtol=2e-5)
  np.testing.assert_allclose(got[1], want["from_glass"], rtol=2e-5)
  np.testing.assert_allclose(got[2], want["light_in_glass"], rtol=2e-5)
  np.testing.assert_allclose(got[3], 0.0, atol=1e-7)
  np.testing.assert_allclose(got[4], 0.0, atol=1e-7)
  np.testing.assert_allclose(got[5], want["glass_only"], rtol=2e-5)


def test_trace_ordered_batch_walks_each_lane_window():
  """Two lanes' windows of width 4, one starting outside the media and one inside the glass: each
  ray's weight times its transmittance lands in its own slot; a ray without the translucent flag
  is blocked by any casting hit (the glass shell) but still absorbed by the world medium."""
  want = _closed_forms()
  r = _renderer()
  translucent = c.SH_FLAG_TRANSLUCENT | c.SH_FLAG_TINTED
  lanes = [
    [(_THROUGH, translucent), (_LIGHT_IN_GLASS, translucent), (_GLASS_ONLY, translucent), (_WORLD_ONLY, 0)],
    [(_FROM_GLASS, translucent), (_TIR, translucent), (_OUT_OF_GLASS, 0)],
  ]
  expect = [
    [want["through"], want["light_in_glass"], want["glass_only"], want["world_only"]],
    [want["from_glass"], np.zeros(3), np.zeros(3)],
  ]
  width, weight = 4, np.array([2.0, 1.0, 0.5])
  nlane, n = len(lanes), len(lanes) * width
  view, sizes = _view([rays[0][0][3] for rays in lanes])
  # One word pool: the lanes' event rows, their shadow starts, then their slots' extras.
  st_base = c.EVENT_COLUMNS * nlane
  extra_base = st_base + c.START_COLUMNS * nlane
  words = np.zeros(extra_base + c.SLOT_WORDS * n, np.int32)
  reals = words.view(np.float32)
  ray0, w, meta = np.zeros((n, 4), np.float32), np.zeros((n, 3), np.float32), np.zeros((n, 3), np.int32)
  for lane, rays in enumerate(lanes):
    words[c.EV_VALID * nlane + lane] = words[c.EV_TOTAL * nlane + lane] = len(rays)
    words[st_base + c.START_SIZE * nlane + lane] = sizes[lane]
    words[st_base + c.START_SHELL * nlane + lane] = words[st_base + c.START_MEDIUM * nlane + lane] = -1
    words[st_base + c.START_PIXEL * nlane + lane] = lane
    for j, ((origin, direction, max_dist, _), flags) in enumerate(rays):
      i = lane * width + j
      ray0[i] = (*origin, max_dist)
      w[i] = weight
      meta[i] = (flags << c.FLAG_SHIFT, i, 0)
      e = extra_base + c.SLOT_WORDS * i
      reals[e : e + 3] = np.asarray(direction) / np.linalg.norm(direction)
      words[e + c.SLOT_LI] = -1
  pool = wp.array(words, dtype=wp.int32, device=DEVICE)
  sq = c.BoundedShadowBatch()
  sq.ray0 = wp.array(ray0, dtype=wp.vec4, device=DEVICE)
  sq.weight = wp.array(w, dtype=wp.vec3, device=DEVICE)
  sq.meta = wp.array(meta, dtype=wp.vec3i, device=DEVICE)
  sq.words, sq.reals = pool, pool.view(wp.float32)
  sq.ev_base, sq.extra_base, sq.lanes, sq.width = 0, extra_base, nlane, width
  sq.accum_hdr = wp.zeros(n, dtype=wp.vec3, device=DEVICE)
  sq.accum_direct = wp.zeros(n, dtype=wp.vec3, device=DEVICE)
  sq.accum_indirect = wp.zeros(n, dtype=wp.vec3, device=DEVICE)
  starts = c.ShadowStarts()
  starts.words, starts.reals, starts.base, starts.lanes = pool, pool.view(wp.float32), st_base, nlane
  lit = Lights()
  lit.extras = wp.zeros(0, dtype=LightExtras, device=DEVICE)

  tracer = thin_software.SoftwareThinTracer(wp.get_device(DEVICE))
  tracer.trace_ordered_batch(r.context(), r._frame(), lit, sq, view, starts, nlane, alpha_cutout=False, cull=True)
  assert int(view.error.numpy()[0]) == 0
  hdr = sq.accum_hdr.numpy().astype(np.float64).reshape(nlane, width, 3)
  for lane, rows in enumerate(expect):
    for j, t in enumerate(rows):
      np.testing.assert_allclose(hdr[lane, j], weight * t, rtol=2e-5, atol=1e-7)
  np.testing.assert_allclose(hdr[1, 3], 0.0)
  np.testing.assert_allclose(sq.accum_direct.numpy(), 0.0)
