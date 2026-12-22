"""Several worlds whose GI probes read their own render camera through node graphs (Camera, Window
coordinates at a probe ray's hit: `bake_keys.camera_world_gi`): one page of maps per world
(`Groups.fixed_worlds`, `ProbeVolume.pages`), each baked as a renderer of that world alone bakes,
again on the frame that world's camera 0 or inputs change, the other pages untouched.

Every world is checked against a new renderer of one world at its camera: the page's maps, cube
texels and counter, and the world's image. The worlds share the scene: only their cameras (and,
where a test says so, their light or material rows) differ.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._warp_compat import user_modules
from raywarp.core.pipeline import bake_keys
from raywarp.core.shade.gi import volume as gi_volume
from raywarp.core.shade.gi.probes import GiExtras
from raywarp.core.shade.gi.rebakes import Reason
from raywarp.core.trace.optix import dispatch
from raywarp.scene.model.shader_graph import Binding, GraphBuilder, Op, Value, enum_value

_A = rw.Material(base_color=(0.8, 0.3, 0.1), specular_weight=0.0, specular_roughness=1.0, name="a")
_B = rw.Material(base_color=(0.1, 0.4, 0.8), specular_weight=0.0, specular_roughness=1.0, name="b")
_WALL = rw.Material(base_color=(0.7, 0.7, 0.7), specular_weight=0.0, specular_roughness=1.0, name="wall")
_GLOW = rw.Material(base_color=(1.0, 1.0, 1.0), specular_roughness=1.0, emission_luminance=100.0, name="glow")

# Camera 0's poses (position, quaternion).
_POSES = {
  "A": (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
  "B": (0.3, -0.2, 1.3, 0.0, 0.0, 0.0, 1.0),
  "C": (-0.25, 0.3, 0.8, 0.0, 0.0, 0.0, 1.0),
}

# What the floor's Mix factor reads: (input node, component).
_READS = {"camera": (Op.CAMERA, 2), "window": (Op.WINDOW, 0)}

# The images and the room's material rows.
_RES = 12
_WALL_ROW = 2

# Exactness of the images (the pages' state: `_tolerance`).
_HDR = {"rtol": 1e-4, "atol": 1e-6}


def _devices() -> list[str]:
  return ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]


def _math(g: GraphBuilder, op: str, *args: Value) -> Value:
  """A Math node of `op` over `args` (the unused inputs 0)."""
  pad = [g.const(0.0)] * (3 - len(args))
  return g.node(Op.MATH, [*args, *pad], sub=enum_value("math.operation", op))


def _scene(read: str, nlight: int = 1, *, panel: bool = True) -> rw.Scene:
  """A 2 x 2 x 2 m room with a window under a constant sky, lit by an emissive ceiling panel
  (`panel`) and `nlight` sphere lights (the first of 30 W, the others dimmer, along the room); its
  floor mixes leaves a and b (b tilted, emitting) by a factor of what `read` names (`_READS`) at
  the hit: the probes' light depends on each world's camera 0."""
  b = rw.SceneBuilder()
  a_id, b_id = b.add_material(_A), b.add_material(_B)
  wall, glow = b.add_material(_WALL), b.add_material(_GLOW)
  floor = b.add_material(rw.Material(name="floor"))
  g = GraphBuilder()
  node, axis = _READS[read]
  x = _math(g, "ABSOLUTE", g.node(Op.SEPARATE, [g.node(node, [])], output=axis))
  fac = _math(g, "FRACT", _math(g, "MULTIPLY_ADD", x, g.const(0.37), g.const(0.1)))
  leaf_b = g.leaf(b_id, {Binding.NORMAL: g.const((-0.287, 0.287, 0.914)), Binding.EMISSION: g.const((0.3, 0.3, 0.3))})
  b.set_material_graph(floor, g.build(g.mix(fac, g.leaf(a_id), leaf_b)))
  b.add_instance("box", size=(1.1, 1.1, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=floor)
  b.add_instance("box", size=(0.2, 0.2, 0.3), xform=np.c_[np.eye(3), [0.3, -0.2, 0.3]], material=wall)
  if panel:
    b.add_instance("box", size=(0.3, 0.3, 0.01), xform=np.c_[np.eye(3), [0.0, 0.0, 1.98]], material=glow)
  boxes = [((-1.1, -1.1, 2.0), (1.1, 1.1, 2.1)), ((-1.1, -1.0, 0.0), (-1.0, 1.0, 2.0)), ((1.0, -1.0, 0.0), (1.1, 1.0, 2.0))]
  boxes += [((-1.1, -1.1, 0.0), (1.1, -1.0, 2.0)), ((-1.1, 1.0, 0.0), (-0.4, 1.1, 2.0)), ((0.4, 1.0, 0.0), (1.1, 1.1, 2.0))]
  boxes += [((-0.4, 1.0, 0.0), (0.4, 1.1, 0.8)), ((-0.4, 1.0, 1.6), (0.4, 1.1, 2.0))]
  for lo, hi in boxes:
    lo, hi = np.asarray(lo), np.asarray(hi)
    b.add_instance("box", size=tuple((hi - lo) / 2), xform=np.c_[np.eye(3), (lo + hi) / 2], material=wall)
  b.add_environment(rw.scene.EnvironmentLight(intensity=50.0))
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=30.0, radius=0.05, xform=np.c_[np.eye(3), [-0.4, 0.3, 1.2]]))
  for i in range(1, nlight):
    at = [-0.7 + 0.15 * i, -0.5 + 0.1 * i, 0.4 + 0.1 * i]
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=20.0 - i, radius=0.05, xform=np.c_[np.eye(3), at]))
  return b.build()


def _renderer(
  read: str,
  device: str,
  poses: str,
  *,
  ncam: int = 1,
  update_every: int = 0,
  relight: str = "on_change",
  per_world: rw.PerWorld | None = None,
  basis: bool = False,
  nlight: int = 1,
  panel: bool = True,
  rows: tuple[tuple[str, object], ...] = (),
) -> rw.Renderer[None]:
  """A renderer of `_scene(read, nlight, panel=panel)` with GI (`basis`: gi.basis), one world per
  letter of `poses` with camera 0 at that pose (`_POSES`; camera 1, when `ncam` is 2, at A), not
  yet rendered; `rows`: (per-world field, value of every world's row) written first (`_write`)."""
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    gi=rw.settings.GI(
      enabled=True,
      spacing=0.5,
      max_probes=64,
      rays=32,
      bake_updates=3,
      update_every=update_every,
      relight=relight,
      basis=basis,
    ),
    lighting=rw.settings.Lights(emissive_lights=False),
  ).replace(**{"reflections.enabled": False, "exposure.mode": "manual", "exposure.ev100": 0.0})
  r = rw.Renderer(
    rw.upload(_scene(read, nlight, panel=panel), device),
    nworld=len(poses),
    cameras=[rw.CameraSpec(fovy=90.0)] * ncam,
    resolution=(_RES, _RES),
    settings=settings,
    per_world=per_world or rw.PerWorld(camera=["fovy"]),
  )
  values = r.camera_pose.numpy()
  for w, name in enumerate(poses):
    values[w, 0] = _POSES[name]
    if ncam > 1:
      values[w, 1] = _POSES["A"]
  r.camera_pose.assign(values)
  for field, row in rows:
    for w in range(r.nworld):
      _write(r, field, w, row)
  return r


def _write(r: rw.Renderer[None], field: str, w: int, row: object) -> None:
  """Writes world w's row of per-world field `field` in place (a light field: one value per light;
  "material.base_color": the room's wall colour)."""
  table = r.per_world[field]
  values = table.numpy()
  if field == "material.base_color":
    values[w, _WALL_ROW, :3] = row
  else:
    values[w] = row
  table.assign(values)


def _pose(r: rw.Renderer[None], w: int, name: str, cam: int = 0) -> None:
  """Writes world w's camera `cam` pose in place."""
  values = r.camera_pose.numpy()
  values[w, cam] = _POSES[name]
  r.camera_pose.assign(values)


def _hdr(r: rw.Renderer[None], **kw: object) -> np.ndarray:
  """(nworld, H, W, 3) HDR of a render, camera 0."""
  out = r.render(**kw).hdr  # pyrefly: ignore[bad-argument-type]
  assert out is not None
  return out.numpy().reshape(r.nworld, -1, _RES, _RES, 3)[:, 0].astype(np.float64)


def _state(r: rw.Renderer[None], w: int | None = None) -> dict[str, np.ndarray]:
  """A one-world renderer's volume (`ProbeVolume.state`), or world w's page (`page_state`), with
  their basis's cube texels and weights."""
  vol = r.debug.gi_volume
  assert vol is not None
  state = vol.state() if w is None else vol.page_state(w)
  basis = vol.basis if w is None else (vol.bases[w] if vol.bases else None)
  if basis is not None:
    assert basis.cube.texels is not None
    state = state | {"basis_texels": basis.cube.texels.numpy(), "basis_weights": basis.weights.numpy()}
  return {k: np.asarray(v, np.float64) for k, v in state.items() if k not in ("box", "grid")}


def _page_bytes(r: rw.Renderer[None], w: int) -> dict[str, np.ndarray]:
  """World w's page as raw bytes: maps, atlas, cube texels, counter."""
  vol = r.debug.gi_volume
  assert vol is not None
  page = vol.pages[w]
  assert page.cube.texels is not None
  arrays = {"maps": page.struct.irradiance, "atlas": page.atlas.texels, "texels": page.cube.texels, "updates": page.updates}
  if vol.bases:
    basis = vol.bases[w]
    assert basis.cube.texels is not None
    arrays |= {"basis_texels": basis.cube.texels, "authored": basis.authored_power}
  return {k: a.numpy().copy() for k, a in arrays.items()}


def _refreshes(r: rw.Renderer[None]) -> list[int]:
  vol = r.debug.gi_volume
  assert vol is not None
  return vol.groups.refreshes.numpy().tolist()


def _tolerance(device: str, x: np.ndarray) -> dict[str, float]:
  """A page's state: exact on the CPU; on CUDA the order of the bake's atomic sums (half-float
  maps)."""
  scale = float(np.abs(x).max())
  return {"rtol": 1e-6, "atol": 0.0} if device == "cpu" else {"rtol": 5e-3, "atol": 1e-3 * scale}


def _assert_same(got: dict[str, np.ndarray], want: dict[str, np.ndarray], device: str) -> None:
  assert got.keys() == want.keys()
  for k in want:
    np.testing.assert_allclose(got[k], want[k], **_tolerance(device, want[k]), err_msg=k)


def _differs(got: dict[str, np.ndarray], want: dict[str, np.ndarray], device: str) -> bool:
  return any(not np.allclose(got[k], want[k], **_tolerance(device, want[k])) for k in want)


_TRUTH: dict[tuple[object, ...], tuple[np.ndarray, dict[str, np.ndarray]]] = {}


def _truth(read: str, device: str, pose: str, **kw: object) -> tuple[np.ndarray, dict[str, np.ndarray]]:
  """(image, volume) of a new renderer of one world at `pose` (`_renderer`'s keywords `kw`),
  rendered once."""
  key = (read, device, pose, repr(sorted(kw.items())))
  if key not in _TRUTH:
    with _renderer(read, device, pose, **kw) as fresh:  # pyrefly: ignore[bad-argument-type]
      hdr = _hdr(fresh)[0]
      _TRUTH[key] = (hdr, _state(fresh))
  return _TRUTH[key]


def _assert_world(r: rw.Renderer[None], hdr: np.ndarray, w: int, read: str, device: str, pose: str, **kw: object) -> None:
  """World w's image and page are a renderer's of that world alone at `pose` (`_truth`'s `kw`)."""
  want_hdr, want_state = _truth(read, device, pose, **kw)
  np.testing.assert_allclose(hdr[w], want_hdr, **_HDR, err_msg=f"world {w} at {pose}")
  if r.nworld > 1:
    _assert_same(_state(r, w), want_state, device)


def _assert_worlds(r: rw.Renderer[None], hdr: np.ndarray, read: str, device: str, poses: str, **kw: object) -> None:
  """Each world's image and page are a renderer's of that world alone at its pose."""
  for w, pose in enumerate(poses):
    _assert_world(r, hdr, w, read, device, pose, **kw)


@pytest.mark.slow  # GI bakes of up to four renderers per case
@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("read", ["camera", "window"])
@pytest.mark.parametrize("poses", ["A", "AB", "ABC"])
def test_each_world_holds_the_bake_of_a_renderer_of_that_world_alone(device: str, read: str, poses: str) -> None:
  """The worlds' cameras A, B, C give their probes different light (the one-world bakes differ);
  each world's page and image are those of a renderer of that world alone, also a frame later
  (no page baked again)."""
  assert _differs(_truth(read, device, "B")[1], _truth(read, device, "A")[1], device)
  with _renderer(read, device, poses) as r:
    hdr = _hdr(r)
    assert bake_keys.camera_world_gi(r.context()) == (len(poses) > 1)
    vol = r.debug.gi_volume
    assert vol is not None and vol.groups.fixed_worlds == (len(poses) > 1)
    _assert_worlds(r, hdr, read, device, poses)
    if len(poses) > 1:
      assert vol.relight is None and vol.struct.relight.rows == 0
      assert vol.struct.extras.shape[0] == len(poses) and len(vol.pages) == len(poses)
      assert _refreshes(r) == [1] * len(poses)
      np.testing.assert_allclose(_hdr(r), hdr, **_HDR)
      assert _refreshes(r) == [1] * len(poses)


@pytest.mark.slow  # GI bakes of four renderers per case
@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("read", ["camera", "window"])
def test_a_world_s_camera_change_bakes_its_page_alone(device: str, read: str) -> None:
  """Three worlds at A keep three pages; world 1 to B, then back to A, bakes its page alone (the
  others' keep every byte), a second camera's move bakes nothing; world 1 reading world 0's page
  instead of its own (the shared group of every world) is wrong."""
  with _renderer(read, device, "AAA", ncam=2) as r:
    _assert_worlds(r, _hdr(r), read, device, "AAA", ncam=2)
    before = [_page_bytes(r, w) for w in range(3)]
    _pose(r, 1, "B")
    hdr = _hdr(r)
    assert _refreshes(r) == [1, 2, 1]
    _assert_worlds(r, hdr, read, device, "ABA", ncam=2)
    for w in (0, 2):
      for k, v in _page_bytes(r, w).items():
        np.testing.assert_array_equal(v, before[w][k], err_msg=f"page {w} {k}")
    _pose(r, 2, "B", cam=1)
    np.testing.assert_allclose(_hdr(r), hdr, **_HDR)
    assert _refreshes(r) == [1, 2, 1]
    # World 1 reading world 0's page: its image is not its own.
    vol = r.debug.gi_volume
    assert vol is not None
    pages = vol._page_extras
    wp.copy(vol.struct.extras, wp.array([pages[0]] * 3, dtype=GiExtras, device=r.device))
    wrong = _hdr(r)
    assert not np.allclose(wrong[1], _truth(read, device, "B", ncam=2)[0], **_HDR)
    wp.copy(vol.struct.extras, wp.array(pages, dtype=GiExtras, device=r.device))
    np.testing.assert_allclose(_hdr(r), hdr, **_HDR)
    _pose(r, 1, "A")
    hdr = _hdr(r)
    assert _refreshes(r) == [1, 3, 1]
    _assert_worlds(r, hdr, read, device, "AAA", ncam=2)


@pytest.mark.slow  # GI bakes of three renderers
@pytest.mark.parametrize("device", _devices())
def test_one_group_of_every_world_reads_world_0_s_camera(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
  """Without a page per world (the volume of worlds sharing their inputs), world 1 shades with
  the probes of world 0's camera: not a renderer of world 1 alone."""
  monkeypatch.setattr(bake_keys, "camera_world_gi", lambda ctx: False)
  with _renderer("window", device, "AB") as r:
    hdr = _hdr(r)
    vol = r.debug.gi_volume
    assert vol is not None and not vol.groups.fixed_worlds
  np.testing.assert_allclose(hdr[0], _truth("window", device, "A")[0], **_HDR)
  assert not np.allclose(hdr[1], _truth("window", device, "B")[0], **_HDR)


@pytest.mark.slow  # GI bakes of three renderers
@pytest.mark.parametrize("device", _devices())
def test_a_skipped_world_bakes_its_page_when_it_renders_again(device: str) -> None:
  """A world the render skips (`active`) keeps its page while its camera moves; its next render
  bakes it first."""
  with _renderer("window", device, "ABC") as r:
    _hdr(r)
    active = wp.array([2, -1, 0], dtype=wp.int32, device=r.device)
    _hdr(r, active=active)
    _pose(r, 1, "A")
    _pose(r, 0, "C")
    _hdr(r, active=active)
    vol = r.debug.gi_volume
    assert vol is not None
    assert _refreshes(r) == [2, 1, 1]
    assert vol.groups.dirty.numpy().tolist() == [0, 1, 0]
    hdr = _hdr(r)
    assert _refreshes(r) == [2, 2, 1]
    assert vol.groups.dirty.numpy().tolist() == [0, 0, 0]
    _assert_worlds(r, hdr, "window", device, "CAC")


@pytest.mark.slow  # GI bakes of three renderers
@pytest.mark.parametrize("device", _devices())
def test_a_world_s_own_inputs_bake_its_page_alone(device: str) -> None:
  """World 1's light off then on (dark, then lit), world 0's wall colour: their pages alone are
  baked again, as renderers of those worlds alone with those rows bake them."""
  per_world = rw.PerWorld(camera=["fovy"], light=["strength"], material=["base_color"])
  with _renderer("camera", device, "AB", per_world=per_world) as r:
    strength = r.per_world["light.strength"]
    values = strength.numpy()
    lit = values[1].copy()
    values[1] = 0.0
    strength.assign(values)
    _hdr(r)
    assert _refreshes(r) == [1, 1]
    values[1] = lit
    strength.assign(values)
    hdr = _hdr(r)
    assert _refreshes(r) == [1, 2]
    _assert_worlds(r, hdr, "camera", device, "AB", per_world=per_world)
    color = r.per_world["material.base_color"]
    rows = color.numpy()
    rows[0, _WALL_ROW, :3] = (0.2, 0.6, 0.3)
    color.assign(rows)
    hdr = _hdr(r)
    assert _refreshes(r) == [2, 2]
  with _renderer("camera", device, "A", per_world=per_world) as fresh:
    color = fresh.per_world["material.base_color"]
    rows = color.numpy()
    rows[0, _WALL_ROW, :3] = (0.2, 0.6, 0.3)
    color.assign(rows)
    np.testing.assert_allclose(hdr[0], _hdr(fresh)[0], **_HDR)


@pytest.mark.slow  # GI bakes of five renderers
@pytest.mark.parametrize("device", _devices())
def test_each_page_holds_the_basis_of_its_world(device: str) -> None:
  """gi.basis: each world's page holds the basis a renderer of that world alone bakes (its slabs
  and weights) and its image; world 1's light dark, then lit: its weights alone change (a linear
  input bakes nothing); world 0's wall colour, then world 1's camera: that page and its basis
  alone are baked again."""
  per_world = rw.PerWorld(camera=["fovy"], light=["strength"], material=["base_color"])
  kw: dict[str, object] = {"basis": True, "per_world": per_world}
  dark = (("light.strength", [0.0]),)
  wall = (0.2, 0.6, 0.3)
  with _renderer("window", device, "AB", **kw) as r:  # pyrefly: ignore[bad-argument-type]
    lit = r.per_world["light.strength"].numpy()[1].copy()
    _write(r, "light.strength", 1, [0.0])
    hdr = _hdr(r)
    vol = r.debug.gi_volume
    assert vol is not None and vol.basis is None and len(vol.bases) == 2
    assert _refreshes(r) == [1, 1]
    _assert_world(r, hdr, 0, "window", device, "A", **kw)
    _assert_world(r, hdr, 1, "window", device, "B", **kw, rows=dark)
    before = _page_bytes(r, 1)
    _write(r, "light.strength", 1, lit)
    hdr = _hdr(r)
    assert _refreshes(r) == [1, 1]
    for k, v in _page_bytes(r, 1).items():
      np.testing.assert_array_equal(v, before[k], err_msg=k)
    want_hdr, want_state = _truth("window", device, "B", **kw)
    np.testing.assert_allclose(hdr[1], want_hdr, **_HDR)
    np.testing.assert_allclose(_state(r, 1)["basis_weights"], want_state["basis_weights"], rtol=1e-6)
    _write(r, "material.base_color", 0, wall)
    hdr = _hdr(r)
    assert _refreshes(r) == [2, 1]
    _assert_world(r, hdr, 0, "window", device, "A", **kw, rows=(("material.base_color", wall),))
    _pose(r, 1, "C")
    hdr = _hdr(r)
    assert _refreshes(r) == [2, 2]
    _assert_world(r, hdr, 1, "window", device, "C", **kw)


@pytest.mark.slow  # GI bakes of five renderers
@pytest.mark.parametrize("device", _devices())
def test_bases_of_more_lights_than_light_groups(device: str) -> None:
  """Nine lights: seven light groups, the three weakest one group (`assign_basis_groups`): each
  page's basis is its world's alone; world 1's lights of that group off (a linear input: weights
  only, as the renderer of that world alone with them off), then its camera moved: its page and
  basis baked with that group dark (unit-white), as that renderer bakes them. No emissive panel:
  its light would join that group (`light_instance`)."""
  per_world = rw.PerWorld(camera=["fovy"], light=["active"])
  kw: dict[str, object] = {"basis": True, "per_world": per_world, "nlight": 9, "panel": False}
  with _renderer("camera", device, "AB", **kw) as r:  # pyrefly: ignore[bad-argument-type]
    hdr = _hdr(r)
    vol = r.debug.gi_volume
    assert vol is not None and vol.bases[0].nbasis == 9
    _assert_worlds(r, hdr, "camera", device, "AB", **kw)
    basis = vol.bases[0]
    assert basis._group_of_host.tolist() == [0, 1, 2, 3, 4, 5, 6, 6, 6]
    active = [True] * 6 + [False] * 3  # the weakest: the same groups when off
    off = (("light.active", active),)
    _write(r, "light.active", 1, active)
    hdr = _hdr(r)
    assert _refreshes(r) == [1, 1]
    np.testing.assert_allclose(hdr[1], _truth("camera", device, "B", **kw, rows=off)[0], **_HDR)
    _pose(r, 1, "C")
    hdr = _hdr(r)
    assert _refreshes(r) == [1, 2]
    _assert_world(r, hdr, 1, "camera", device, "C", **kw, rows=off)


@pytest.mark.slow  # GI bakes of three renderers
@pytest.mark.parametrize("device", _devices())
def test_periodic_and_requested_updates_run_every_page(device: str) -> None:
  """gi.update_every=1 and `update_gi`: every page updated as a renderer of its world alone is;
  gi.relight="on_request" leaves the pages' bakes on the frame of their change, and a request
  does nothing."""
  with _renderer("camera", device, "AB", update_every=1, relight="on_request") as r:
    for _ in range(2):
      _hdr(r)
    r.update_gi(updates=2)
    hdr = _hdr(r)
    for w, pose in enumerate("AB"):
      with _renderer("camera", device, pose, update_every=1, relight="on_request") as fresh:
        for _ in range(2):
          _hdr(fresh)
        fresh.update_gi(updates=2)
        np.testing.assert_allclose(hdr[w], _hdr(fresh)[0], **_HDR)
        _assert_same(_state(r, w), _state(fresh), device)
    refreshes = _refreshes(r)
    r.request_gi_relight(wp.array([True, True], dtype=bool, device=r.device))
    _hdr(r)
    assert _refreshes(r) == refreshes
    _pose(r, 0, "B")
    hdr = _hdr(r)
    assert _refreshes(r) == [refreshes[0] + 1, refreshes[1]]


@pytest.mark.slow  # GI bakes of a renderer, twice
def test_relight_requests_and_policies_leave_the_pages_alone() -> None:
  """Pages have no tint: gi.relight="on_request" warns once and the pages still bake on the frame
  of a change; a request is checked as ever and does nothing (no bake, no stale graph), nor does a
  world reset; `rebuild_gi` places the volume again."""
  with _renderer("window", "cpu", "AB", relight="on_request") as r:
    with pytest.warns(RuntimeWarning, match="on_request"):
      _hdr(r)
    with warnings.catch_warnings():
      warnings.simplefilter("error")
      _hdr(r)
    vol = r.debug.gi_volume
    assert vol is not None and vol.relight is None and vol.struct.relight.rows == 0
    version = r._graph_version()
    r.request_gi_relight(wp.array([True, False], dtype=bool, device=r.device))
    for bad in (wp.zeros(3, dtype=bool, device=r.device), wp.zeros(2, dtype=wp.int32, device=r.device)):
      with pytest.raises(ValueError, match="bool array"):
        r.request_gi_relight(bad)
    with pytest.raises(TypeError, match="warp array"):
      r.request_gi_relight(np.zeros(2, bool))  # pyrefly: ignore[bad-argument-type]
    _hdr(r)
    assert _refreshes(r) == [1, 1] and r._graph_version() == version
    r.reset_worlds([1])
    _hdr(r)
    assert _refreshes(r) == [1, 1]
    _pose(r, 1, "C")
    _hdr(r)
    assert _refreshes(r) == [1, 2]
    r.rebuild_gi()
    hdr = _hdr(r)
    assert r.debug.gi_volume is not vol and _refreshes(r) == [1, 1]
    assert r.debug.gi_rebakes().bakes[-1] == str(Reason.REQUESTED)
    _assert_worlds(r, hdr, "window", "cpu", "AC")


@pytest.mark.slow  # GI bakes of three renderers
def test_pages_hold_one_world_s_layout_whatever_the_worlds(monkeypatch: pytest.MonkeyPatch) -> None:
  """A texel budget of one page's slabs: three pages, each with a one-world volume's layout; one
  page's ray results at a time (the smallest ray budget) bake the same; pages that do not fit the
  free memory raise before they are allocated."""
  with _renderer("window", "cpu", "A") as one:
    _hdr(one)
    vol = one.debug.gi_volume
    assert vol is not None
    texels = int(np.prod(vol.cube.texel_shape[:3]))
    subdiv = vol.cube.subdiv
  monkeypatch.setattr(gi_volume, "MAX_TEXELS", texels)
  monkeypatch.setattr(gi_volume, "RAY_BUDGET", 1)
  _TRUTH.clear()
  with _renderer("window", "cpu", "ABC") as r:
    hdr = _hdr(r)
    vol = r.debug.gi_volume
    assert vol is not None and vol.chunk == 1 and vol.cube.subdiv == subdiv
    assert all(int(np.prod(p.cube.texel_shape[:3])) == texels for p in vol.pages)
    _assert_worlds(r, hdr, "window", "cpu", "ABC")
  _TRUTH.clear()
  monkeypatch.setattr(gi_volume, "_available", lambda device: 1 << 10)
  with _renderer("window", "cpu", "AB") as r, pytest.raises(MemoryError, match="2 pages"):
    r.render()


@pytest.mark.slow  # the renderers' first-frame compiles
def test_several_worlds_reading_their_camera_leave_the_inline_kernels() -> None:
  """The inline software kernels read one cube for every world: GI of worlds reading their own
  camera runs on the wavefront, which reads each world's page."""
  with _renderer("window", "cpu", "AB") as r:
    ctx = r.context()
    assert bake_keys.camera_world_gi(ctx)
    assert not dispatch.can_use_sw_inline_fast(ctx)
    assert "camera_world_gi" in dispatch.explain_fallback(ctx, backend="software")
  with _renderer("window", "cpu", "A") as r:
    assert not bake_keys.camera_world_gi(r.context())


def _loaded() -> int:
  """Warp module binaries loaded so far."""
  return sum(len(m.execs) for m in user_modules().values())


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graph capture")
@pytest.mark.parametrize("basis", [False, True])
def test_replays_bake_the_pages_of_the_cameras_that_moved(basis: bool) -> None:
  """Cameras written in place between replays, of the renderer's own graphs and of an explicit
  capture: each replay bakes the pages of the worlds whose camera moved (with gi.basis, their
  basis too), as a renderer of that world alone; no module loads and no graph is recorded
  again."""
  device = "cuda:0"
  for pose in "ABC":
    _truth("window", device, pose, basis=basis)
  with _renderer("window", device, "AB", basis=basis) as r:
    for _ in range(3):
      _hdr(r)
    graphs = r._graphs
    assert graphs is not None
    recorded, loaded = len(graphs._graphs), _loaded()
    _pose(r, 1, "C")
    hdr = _hdr(r)
    assert _refreshes(r) == [1, 2]
    _assert_worlds(r, hdr, "window", device, "AC", basis=basis)
    g = r.capture()
    _pose(r, 0, "B")
    g.launch()
    assert _refreshes(r) == [2, 2]
    _pose(r, 0, "A")
    _pose(r, 1, "B")
    g.launch()
    assert _refreshes(r) == [3, 3]
    for w, pose in enumerate("AB"):
      _assert_same(_state(r, w), _truth("window", device, pose, basis=basis)[1], device)
    g.launch()
    assert _refreshes(r) == [3, 3]
    assert len(graphs._graphs) == recorded and _loaded() == loaded
