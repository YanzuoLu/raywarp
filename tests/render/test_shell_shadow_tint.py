"""Ordered software shadows use the entrance surface of a shell, not its exit or average chord."""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import TexRole
from raywarp.core.kernels import medium, transport
from raywarp.core.kernels import wf_common as c
from raywarp.core.shade.lights.bvh import LightExtras
from raywarp.core.shade.materials.octahedral import pack_unit
from raywarp.core.trace.optix import dispatch, thin_software, transport_run
from raywarp.scene.model.shader_graph import Binding, GraphBuilder
from raywarp.scene.model.types import Slot, TextureRef

DEVICE = "cpu"
_IOR = 1.5
_F = ((_IOR - 1.0) / (_IOR + 1.0)) ** 2
_PASS = 1.0 - _F
_ENTRY = (0.4, 0.6, 0.8)
_EXIT = (0.9, 0.5, 0.3)
_WHITE = (1.0, 1.0, 1.0)
_COLORED = c.SH_FLAG_TRANSLUCENT | c.SH_FLAG_TINTED
_SHADOW = int(rw.RayVisibility.SHADOW)
_VERTICES = np.array([(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)], np.float32)
_FACES = np.array(
  [
    (0, 1, 3),
    (0, 3, 2),
    (4, 6, 7),
    (4, 7, 5),
    (0, 4, 5),
    (0, 5, 1),
    (2, 3, 7),
    (2, 7, 6),
    (0, 2, 6),
    (0, 6, 4),
    (1, 5, 7),
    (1, 7, 3),
  ],
  np.int32,
)


class Ray(NamedTuple):
  world: int = 0
  start: float = -2.0
  end: float = 2.0
  flags: int = _COLORED
  light: int = -1
  inside: bool = False


def _glass(tint: tuple[float, float, float], *, depth: float = 0.0) -> rw.Material:
  return rw.Material(
    transmission_weight=1.0,
    transmission_color=tint,
    specular_ior=_IOR,
    specular_roughness=0.0,
    extras=rw.scene.OpenPbrExtras(transmission_depth=depth) if depth else None,
  )


def _leaf_material(b: rw.SceneBuilder, base: int) -> int:
  g = GraphBuilder()
  row = b.add_material(rw.Material(name=f"surface_{base}"))
  b.set_material_graph(row, g.build(g.leaf(base)))
  return row


def _split_box(route: str, *, entry: int = 1, other: int = 0) -> tuple[rw.Scene, list[int]]:
  b = rw.SceneBuilder()
  rows = [b.add_material(_glass(color)) for color in (_EXIT, _ENTRY, _WHITE)]
  if route == "graph":
    rows = [_leaf_material(b, row) for row in rows]
  # The exit owns the shell; the entrance really hits a different instance and material.
  b.add_instance("mesh", mesh=b.add_mesh(_VERTICES, _FACES[2:]), material=rows[other], path="/shell")
  b.add_instance("mesh", mesh=b.add_mesh(_VERTICES, _FACES[:2]), material=rows[entry], path="/shell")
  if route == "unrelated-graph":
    unused = _leaf_material(b, b.add_material(rw.Material()))
    b.add_instance("box", size=(0.25, 0.25, 0.25), material=unused, xform=np.c_[np.eye(3), (0.0, 4.0, 0.0)])
  return b.build(), rows


def _renderer(scene: rw.Scene, *, worlds: int = 1, live: bool = False) -> rw.Renderer:
  opt = rw.RenderSettings(
    performance=rw.settings.Performance(traversal="software"),
    shadows=rw.settings.Shadows(translucent="transmittance"),
    gi=rw.settings.GI(enabled=False),
    outputs=rw.Outputs.of("hdr"),
  )
  r = rw.Renderer(
    rw.upload(scene, DEVICE),
    nworld=worlds,
    cameras=[rw.CameraSpec()],
    resolution=(1, 1),
    settings=opt,
    per_world=rw.PerWorld(material=["instance.material"], ray_visibility=[0, 1]) if live else None,
  )
  r.camera_pose.assign(np.tile(np.array([0.0, 6.0, 3.0, 0.0, 0.0, 0.0, 1.0], np.float32), (worlds, 1, 1)))
  return r


def _build_geometry(r: rw.Renderer) -> None:
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    r.render(seed=0)


@wp.kernel(enable_backward=False)
def _directions(direction: wp.array1d[wp.vec3], meta: wp.array1d[wp.vec3i]):
  i = wp.tid()
  m = meta[i]
  meta[i] = wp.vec3i(m[0], m[1], wp.cast(pack_unit(direction[i]), wp.int32))


def _batch(r: rw.Renderer, rays: list[Ray], *, parent: bool, width: int = 8) -> np.ndarray:
  ctx, frame = r.context(), r._frame()  # noqa: SLF001 (the test's frame)
  _geo, mats, lights, cams, _env, out = dispatch.build_wavefront_structs(ctx, frame, None)
  device = wp.get_device(DEVICE)
  tracer = thin_software.SoftwareThinTracer(device)
  n = len(rays)
  if not parent:
    width = 1
  directions = np.zeros((n * width, 3), np.float32)
  ray0, weights, metas = np.zeros((n * width, 4), np.float32), np.zeros_like(directions), np.zeros((n * width, 3), np.int32)
  for lane, ray in enumerate(rays):
    i = lane * width
    ray0[i] = (ray.start, 0.125, 0.25, abs(ray.end - ray.start))
    directions[i, 0] = 1.0 if ray.end > ray.start else -1.0
    weights[i] = 1.0
    metas[i, :2] = ((ray.flags << c.FLAG_SHIFT) | ray.world, lane)
  sq = c.ShadowBatch()
  sq.ray0 = wp.array(ray0, dtype=wp.vec4, device=device)
  sq.weight = wp.array(weights, dtype=wp.vec3, device=device)
  sq.meta = wp.array(metas, dtype=wp.vec3i, device=device)
  sq.count, sq.capacity = wp.array([n], dtype=wp.int32, device=device), n * width
  sq.accum_hdr, sq.accum_direct, sq.accum_indirect = (wp.zeros(n, dtype=wp.vec3, device=device) for _ in range(3))
  if not parent:
    wp.launch(_directions, dim=n, inputs=[wp.array(directions, dtype=wp.vec3, device=device), sq.meta], device=device)
    chunk = dispatch._new_chunk(DEVICE)  # noqa: SLF001 (the test's batch)
    chunk.trace_flags = dispatch._wavefront_trace_flags(ctx, None, centred=False)  # noqa: SLF001
    runner = transport_run.TransportRunner(device)
    runner.trace_batch(ctx, frame, tracer, chunk, sq, n, (mats, lights, cams, out), direct=False)
    assert int(runner.error.numpy()[0]) == 0
    return sq.accum_hdr.numpy()

  media = ctx.scene.media
  assert media is not None
  nslot, depth = media.shells.count, 4
  b = transport.bases(n, nslot, depth)
  pool = np.zeros(transport.pool_words(n, nslot, depth, width), np.int32)
  reals = pool.view(np.float32)
  ilink = wp.array([1, 1] + [0] * max(0, ctx.scene.ninstance - 2), dtype=wp.uint64, device=device)
  extras = [LightExtras(), LightExtras()]
  for li, row in enumerate(extras):
    row.linking_active = 1
    row.inst_shadow_link = ilink
    row.shadow_link = wp.array([1 << li], dtype=wp.uint64, device=device)
  lights.extras = wp.array(extras, dtype=LightExtras, device=device)
  entry_material = frame.instance_material.numpy()
  for lane, ray in enumerate(rays):
    pool[b.event + c.EV_VALID * n + lane] = 1
    start = b.output + lane
    pool[start + c.START_SIZE * n] = int(ray.inside)
    pool[start + c.START_SHELL * n] = -1
    pool[start + c.START_CHANNEL * n] = transport.CHANNEL_RGB
    reals[start + c.START_FOOTPRINT * n] = 0.001 * (lane + 1)
    reals[start + c.START_SPREAD * n] = 0.001
    if ray.inside:
      table_row = min(ray.world, entry_material.shape[0] - 1)
      mat = int(entry_material[table_row, 0])
      s = b.stack + medium.ENTRY_WORDS * lane
      pool[s : s + 3] = 0, mat, -1  # the shell owner's entrance code
      reals[s + 3] = media.rows.ior[mat]
    e = b.extra + c.SLOT_WORDS * lane * width
    reals[e : e + 3] = directions[lane * width]
    pool[e + c.SLOT_LI] = ray.light
  words = wp.array(pool, dtype=wp.int32, device=device)
  ctl = np.zeros(transport.CTL_WORDS, np.int32)
  ctl[[transport.CTL_LANES, transport.CTL_WIDTH, transport.CTL_SLOTS, transport.CTL_DEPTH]] = n, width, nslot, depth
  work = transport.TransportWork()
  work.ctl, work.sq = wp.array(ctl, dtype=wp.int32, device=device), sq
  view = medium.MediaView()
  view.table, view.shells = transport_run._frame_table(media.table, frame), media.shell_table  # noqa: SLF001
  view.error = wp.zeros(medium.ERROR_WORDS, dtype=wp.int32, device=device)
  view.error_dist, view.guard = wp.zeros(1, dtype=wp.float32, device=device), 4096
  work.media = view
  tracer.trace_ordered_batch(
    ctx, frame, (mats, lights, cams, out), words, work, n, alpha_cutout=False, cull=True, graphs=dispatch.graph_shadows(ctx)
  )
  assert int(view.error.numpy()[0]) == 0
  np.testing.assert_array_equal(words.numpy()[b.stack : b.shadow], pool[b.stack : b.shadow])
  return sq.accum_hdr.numpy()


@pytest.mark.parametrize("route", ["native", "unrelated-graph", "graph"])
def test_shell_tint_uses_only_the_actual_entrance(route: str) -> None:
  scene, _rows = _split_box(route)
  rays = [Ray(), Ray(start=2.0, end=-2.0), Ray(end=0.0), Ray(start=0.0, inside=True), Ray(flags=0)]
  want = np.array(
    [np.asarray(_ENTRY) * _PASS**2, np.asarray(_EXIT) * _PASS**2, np.asarray(_ENTRY) * _PASS, np.full(3, _PASS), np.zeros(3)]
  )
  with _renderer(scene) as r:
    _build_geometry(r)
    for parent in (False, True):
      np.testing.assert_allclose(_batch(r, rays, parent=parent), want, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(
      _batch(r, [Ray(light=0), Ray(light=1)], parent=True), np.stack((want[0], np.ones(3))), rtol=0.0, atol=1e-5
    )
    np.testing.assert_allclose(_batch(r, [Ray(flags=c.SH_FLAG_TRANSLUCENT)], parent=True), _PASS**2, rtol=0.0, atol=1e-5)


def test_shell_tint_tracks_the_world_and_shadow_visibility() -> None:
  host, rows = _split_box("native")
  rays = [Ray(world=0), Ray(world=1)]
  refs = []
  for entry, color in enumerate((_EXIT, _ENTRY, _WHITE)):
    with _renderer(_split_box("native", entry=entry)[0]) as fresh:
      _build_geometry(fresh)
      refs.append(_batch(fresh, [Ray()], parent=True)[0])
      np.testing.assert_allclose(refs[-1], np.asarray(color) * _PASS**2, rtol=0.0, atol=1e-5)
  with _renderer(host, worlds=2, live=True) as r:
    lookup = r.per_world["instance.material"]
    mask = r.per_world.columns("instance.ray_visibility")
    for entrances in ((1, 0), (0, 1), (1, 0)):
      lookup.assign(np.array([[rows[0], rows[i]] for i in entrances], np.int32))
      mask.assign(np.full((2, 2), _SHADOW, np.int32))
      _build_geometry(r)
      want = np.array([refs[i] for i in entrances])
      np.testing.assert_allclose(_batch(r, rays, parent=True), want, rtol=0.0, atol=1e-5)
    mask.assign(np.array([[_SHADOW, _SHADOW], [0, 0]], np.int32))
    _build_geometry(r)
    want[1] = 1.0
    np.testing.assert_allclose(_batch(r, rays, parent=True), want, rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("mode", ["beer", "folded", "mapped"])
def test_native_shadow_applies_beer_or_surface_texel_once(mode: str) -> None:
  b = rw.SceneBuilder()
  depth = 0.75
  if mode == "beer":
    glass = _glass(_ENTRY, depth=depth)
    through = np.asarray(_ENTRY) ** (2.0 / depth)
    half = np.asarray(_ENTRY) ** (1.0 / depth)
  else:
    rgb = (64, 128, 192)
    image = np.empty((8, 8, 4), np.uint8)
    image[:] = (*rgb, 255)
    if mode == "mapped":
      image[0, :, :3] = 255
    base = (0.8, 0.9, 0.7)
    glass = rw.Material(
      base_color=base,
      base_weight=0.75,
      transmission_weight=1.0,
      specular_ior=_IOR,
      ext=rw.scene.RaywarpExt(flags=rw.scene.MaterialFlags.TRANSMISSION_TINT),
    ).with_texture(Slot.BASE_COLOR, TextureRef(b.add_texture(image, colorspace="linear")))
    through, half = np.asarray(rgb) / 255.0 * base * 0.75, np.ones(3)
  b.add_instance("box", size=(1.0, 1.0, 1.0), material=b.add_material(glass))
  with _renderer(b.build()) as r:
    _build_geometry(r)
    if mode != "beer":
      frame = r._frame()  # noqa: SLF001 (check the actual fold / texture)
      rgb_slot = frame.material_texture.numpy()[0, 0, int(TexRole.RGB)]
      folded = frame.material_tex_affine.numpy()[0, 0, int(TexRole.RGB), 1, 3] != 0.0
      assert (rgb_slot < 0, folded) == (mode == "folded", mode == "folded")
    want = np.stack((through * _PASS**2, half * _PASS))
    for parent in (False, True):
      np.testing.assert_allclose(_batch(r, [Ray(), Ray(start=0.0, inside=True)], parent=parent), want, atol=1e-5, rtol=0.0)


def test_nested_graph_shadow_passes_the_leaf_share_without_its_tint() -> None:
  b = rw.SceneBuilder()
  outer = b.add_material(_glass(_WHITE))
  inner = b.add_material(_glass(_EXIT))
  black = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0)))
  root = b.add_material(rw.Material())
  g = GraphBuilder()
  # The covered branch enters the inner shell with weight 0.65 and transmission 0.75.
  b.set_material_graph(root, g.build(g.mix(g.const(0.35), g.leaf(inner, {Binding.TRANSMISSION: g.const(0.75)}), g.leaf(black))))
  b.add_instance("box", size=(1.0, 1.0, 1.0), material=outer)
  b.add_instance("box", size=(0.5, 0.5, 0.5), material=root)
  b.meta["surface_ext"] = {str(outer): {"medium_priority": 2}}
  with _renderer(b.build()) as r:
    _build_geometry(r)
    want = np.full(3, _PASS**2 * (0.65 * 0.75))
    for parent in (False, True):
      np.testing.assert_allclose(_batch(r, [Ray()], parent=parent)[0], want, rtol=0.0, atol=1e-5)
