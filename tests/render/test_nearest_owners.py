"""`Renderer.nearest_owners`: per pixel, the nearest geometry whose caller-defined role passes a
filter, reported by the caller's id.

The references are the renderer's own camera outputs: the front owners of a scene are its
segment ids where every instance the filter rejects is unseen by the camera (`InstanceFlags`
without `PRIMARY_VISIBLE`), and the front depth its depth output.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, required

import raywarp as rw
from raywarp.scene.model.types import InstanceFlags

FULL = int(InstanceFlags.DEFAULT)
UNSEEN = int(InstanceFlags.VISIBLE | InstanceFlags.CAST_SHADOW)
GONE = int(InstanceFlags.CAST_SHADOW | InstanceFlags.PRIMARY_VISIBLE)
RES = (40, 32)
# Two role bits of the test (any bits work): a shell the front pass may skip, a moving object.
SHELL, MOVING = 4, 16
# Looking down -Z from the origin (identity rotation).
POSE = np.array([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], np.float32)
DEVICE = "cpu"


def _at(pos: tuple[float, float, float], scale: float = 1.0) -> np.ndarray:
  return np.c_[np.eye(3) * scale, np.asarray(pos, np.float64)]


def _sphere_mesh(rings: int = 10, segments: int = 20) -> tuple[np.ndarray, np.ndarray]:
  th = np.linspace(0.0, math.pi, rings + 1)
  ph = np.linspace(0.0, 2.0 * math.pi, segments + 1)
  t, p = np.meshgrid(th, ph, indexing="ij")
  pts = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1).reshape(-1, 3).astype(np.float32)
  w = segments + 1
  tris = [(i * w + j, (i + 1) * w + j, i * w + j + 1) for i in range(rings) for j in range(segments)]
  tris += [(i * w + j + 1, (i + 1) * w + j, (i + 1) * w + j + 1) for i in range(rings) for j in range(segments)]
  return pts, np.array(tris, np.int32)


# (name, role, rank) of every instance `host_scene` adds, in order.
ROWS = [
  ("back", 0, 0),
  ("ball", 0, 1),
  ("mover_a", MOVING, 2),
  ("mover_b", MOVING, 2),
  ("shell", SHELL, 3),
  ("unseen", 0, 4),
  ("gone", 0, 5),
  ("far_mover", MOVING, 6),
]


def host_scene(flags: dict[str, int] | None = None) -> rw.Scene:
  """A back wall, a sphere, a two-part mesh object (two instances: its material subsets) that
  moves, a static shell around it, a sphere unseen by the camera, a hidden one and a far moving
  box behind the wall's edge. `flags` override instances' flags by name."""
  flags = flags or {}
  b = rw.SceneBuilder()
  mats = [b.add_material(rw.Material(base_color=c)) for c in ((0.5, 0.5, 0.5), (0.8, 0.2, 0.1), (0.1, 0.2, 0.8))]
  pts, tris = _sphere_mesh()
  top = pts[tris].mean(1)[:, 2] > 0.0
  halves = [b.add_mesh(pts, tris[top]), b.add_mesh(pts, tris[~top])]

  def f(name: str) -> int:
    return flags.get(name, FULL)

  b.add_instance("box", size=(1.6, 1.2, 0.05), xform=_at((-0.6, 0.0, -6.0)), material=mats[0], flags=f("back"), path="back")
  b.add_instance("sphere", size=(0.5, 0.0, 0.0), xform=_at((-0.8, 0.2, -4.0)), material=mats[1], flags=f("ball"), path="ball")
  for k, name in enumerate(("mover_a", "mover_b")):
    b.add_instance("mesh", mesh=halves[k], xform=_at((0.7, -0.1, -3.5), 0.45), material=mats[1 + k], flags=f(name), path="mover")
  b.add_instance("sphere", size=(0.8, 0.0, 0.0), xform=_at((0.7, -0.1, -3.5)), material=mats[0], flags=f("shell"), path="shell")
  b.add_instance("sphere", size=(0.3, 0.0, 0.0), xform=_at((-0.2, 0.0, -2.0)), material=mats[1], flags=f("unseen"), path="unseen")
  b.add_instance("sphere", size=(0.3, 0.0, 0.0), xform=_at((0.2, 0.3, -2.0)), material=mats[1], flags=f("gone"), path="gone")
  b.add_instance("box", size=(0.3, 0.3, 0.3), xform=_at((1.3, 0.6, -7.0)), material=mats[2], flags=f("far_mover"), path="far")
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=3.0, angle=0.0))
  return b.build()


DEFAULT_FLAGS = {"unseen": UNSEEN, "gone": GONE}


def renderer(host: rw.Scene, **kw: object) -> rw.Renderer:
  settings = rw.RenderSettings(
    gi=NO_GI,
    outputs=rw.Outputs.of("depth", "seg", "position"),
    performance=rw.settings.Performance(traversal="software"),
    environment=rw.settings.Environment(enabled=False),
  )
  r = rw.Renderer(rw.upload(host, DEVICE), nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=RES, settings=settings, **kw)
  r.camera_pose.assign(POSE)
  return r


def tables(n: int, ident: list[int], role: list[int], rank: list[int]) -> tuple[wp.array, wp.array, wp.array]:
  assert len(ident) == n
  return tuple(wp.array(np.asarray(v, np.int32), dtype=wp.int32, device=DEVICE) for v in (ident, role, rank))


def ids_of(rows: list[tuple[str, int, int]]) -> list[int]:
  """Caller ids of the rows: the two mesh halves share one (one object), the largest 16-bit id
  and one beyond it included."""
  out, names = [], {}
  for name, _role, _rank in rows:
    key = "mover" if name.startswith("mover_") else name
    names.setdefault(key, [65535, 70000, 3, 7, 11, 13, 17, 19][len(names)])
    out.append(names[key])
  return out


def camera_view(flags: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """(caller ids, depth, distance from the eye) of the renderer's own camera outputs of
  `host_scene(flags)`."""
  with renderer(host_scene(flags)) as r:
    r.render()
    seg = required(r.outputs.seg).numpy()[0, 0].reshape(RES[1], RES[0])
    depth = required(r.outputs.depth).numpy()[0, 0].reshape(RES[1], RES[0])
    position = required(r.outputs.position).numpy()[0, 0].reshape(RES[1], RES[0], 3)
  ident = np.asarray([0, *ids_of(ROWS)])
  return ident[seg + 1], depth, np.linalg.norm(position.astype(np.float64), axis=-1)


def test_front_and_mover_owners_are_the_camera_view_of_the_passing_geometry() -> None:
  """The front pass (role & excluded == 0) and the mover pass (role & required == required) see
  the camera view of the instances they keep; the hidden and unseen instances are never seen; the
  two halves of the mesh report one id; ids beyond 16 bits pass unchanged."""
  ident = ids_of(ROWS)
  with renderer(host_scene(DEFAULT_FLAGS)) as r:
    t = tables(r.scene.ninstance, ident, [row[1] for row in ROWS], [row[2] for row in ROWS])
    every = r.nearest_owners(*t)
    no_shell = r.nearest_owners(*t, excluded=SHELL, required=MOVING)
    out = {k: v.numpy() for k, v in no_shell._asdict().items()}
    every_id, every_depth = every.front_id.numpy(), every.front_depth.numpy()
    assert not every.mover_id.numpy().any()
  want_every, depth, _ = camera_view(DEFAULT_FLAGS)
  np.testing.assert_array_equal(every_id, want_every)
  hit = want_every != 0
  np.testing.assert_allclose(every_depth[hit], depth[hit], rtol=1e-5)
  np.testing.assert_array_equal(every_depth[~hit], 0.0)
  want_front, depth, distance = camera_view({**DEFAULT_FLAGS, "shell": UNSEEN})
  np.testing.assert_array_equal(out["front_id"], want_front)
  front = want_front != 0
  # The depth along the optical axis, the distance from the eye (at the origin) along the ray.
  np.testing.assert_allclose(out["front_depth"][front], depth[front], rtol=1e-5)
  np.testing.assert_allclose(out["front_distance"][front], distance[front], rtol=1e-5)
  movers = {row[0]: UNSEEN for row in ROWS if not row[1] & MOVING}
  want_mover, _, _ = camera_view({**DEFAULT_FLAGS, **movers})
  np.testing.assert_array_equal(out["mover_id"], want_mover)
  for v in (65535, 70000):
    assert (out["front_id"] == v).any() or (out["mover_id"] == v).any()
  np.testing.assert_array_equal(out["front_distance"][~front], 0.0)


def test_equidistant_hits_go_to_the_lower_rank_then_slot() -> None:
  """Two coplanar quads overlap: within the tie window the lower rank wins, the lower slot at
  equal ranks (the renderer's own tie-break, the higher instance, is not the query's)."""
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material())
  quad = b.add_mesh(np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32), [[0, 1, 2], [0, 2, 3]])
  b.add_instance("mesh", mesh=quad, xform=_at((-0.3, 0.0, -3.0)), material=m, path="left")
  b.add_instance("mesh", mesh=quad, xform=_at((0.3, 0.0, -3.0)), material=m, path="right")
  with renderer(b.build()) as r:
    r.render()
    seg = required(r.outputs.seg).numpy()[0, 0].reshape(RES[1], RES[0])
    overlap = np.zeros_like(seg, bool)
    overlap[:, RES[0] // 2 - 2 : RES[0] // 2 + 2] = True
    overlap &= seg >= 0
    assert overlap.sum() > 10
    for rank, want in (([5, 3], 2), ([3, 5], 1), ([4, 4], 1)):
      out = r.nearest_owners(*tables(2, [1, 2], [0, 0], rank)).front_id.numpy()
      np.testing.assert_array_equal(out[overlap], want, err_msg=str(rank))


def test_max_dist_counts_from_the_eye_past_the_near_plane() -> None:
  """A sphere 4 m ahead (front face at 3.5 m) seen through a 0.5 m near plane: its distance and
  depth are the eye's, `max_dist` an eye distance."""
  b = rw.SceneBuilder()
  b.add_instance("sphere", size=(0.5, 0.0, 0.0), xform=_at((0.0, 0.0, -4.0)), material=b.add_material(rw.Material()))
  settings = rw.RenderSettings(gi=NO_GI, outputs=rw.Outputs.of("depth"), performance=rw.settings.Performance(traversal="software"))
  cam = rw.CameraSpec(fovy=10.0, znear=0.5)
  with rw.Renderer(rw.upload(b.build(), DEVICE), nworld=1, cameras=[cam], resolution=(8, 8), settings=settings) as r:
    r.camera_pose.assign(POSE)
    t = tables(1, [9], [0], [0])
    near = r.nearest_owners(*t, max_dist=3.6)
    centre = near.front_distance.numpy()[3:5, 3:5]
    assert (near.front_id.numpy()[3:5, 3:5] == 9).all()
    np.testing.assert_allclose(centre, 3.5, atol=5e-3)
    np.testing.assert_allclose(near.front_depth.numpy()[3:5, 3:5], 3.5, atol=5e-3)
    assert not r.nearest_owners(*t, max_dist=3.4).front_id.numpy().any()


def test_query_reads_the_frame_poses_without_rendering() -> None:
  """A query-only frame refits the structures to the poses written since the last render."""
  host = host_scene(DEFAULT_FLAGS)
  with renderer(host, per_world=rw.PerWorld(pose=["ball"])) as r:
    t = tables(r.scene.ninstance, ids_of(ROWS), [row[1] for row in ROWS], [row[2] for row in ROWS])
    before = r.nearest_owners(*t).front_id.numpy()
    r.per_world.columns("instance.pos", "ball").assign(np.array([[[5.0, 5.0, 5.0]]], np.float32))
    after = r.nearest_owners(*t).front_id.numpy()
  ball = ids_of(ROWS)[1]
  assert (before == ball).sum() > 10
  assert not (after == ball).any()


def test_an_empty_view_has_no_owner() -> None:
  """Every instance hidden or unseen: no pixel has an owner."""
  flags = dict.fromkeys((row[0] for row in ROWS), UNSEEN)
  with renderer(host_scene(flags)) as r:
    out = r.nearest_owners(*tables(r.scene.ninstance, ids_of(ROWS), [0] * len(ROWS), [0] * len(ROWS)), required=0)
    for v in out:
      assert not v.numpy().any()


def test_tables_are_checked() -> None:
  """Each table: one contiguous int32 entry per instance then per deformable, on the device."""
  with renderer(host_scene(DEFAULT_FLAGS)) as r:
    n = r.scene.ninstance
    good = wp.zeros(n, dtype=wp.int32, device=DEVICE)
    for bad in (
      wp.zeros(n + 1, dtype=wp.int32, device=DEVICE),
      wp.zeros(n, dtype=wp.int64, device=DEVICE),
      wp.zeros(2 * n, dtype=wp.int32, device=DEVICE)[::2],
      np.zeros(n, np.int32),
    ):
      with pytest.raises(ValueError, match="nearest_owners"):
        r.nearest_owners(good, bad, good)
    with pytest.raises(ValueError, match="camera"):
      r.nearest_owners(good, good, good, camera=1)


# A cloth (a surface) and a rope (segments) over a floor plane, seen from above.
FLEX_XML = """
<mujoco>
  <worldbody>
    <light type="directional" dir="0 0 -1"/>
    <geom type="plane" size="3 3 .1" rgba=".5 .5 .5 1"/>
    <flexcomp name="cloth" type="grid" count="5 5 1" spacing="0.15 0.15 0.15" pos="-0.4 0 0.5" radius="0.02" dim="2"/>
    <flexcomp name="rope" type="grid" count="6 1 1" spacing="0.12 0.12 0.12" pos="0.5 0 0.6" radius="0.04" dim="1"/>
    <camera name="cam" pos="0 0 2.5" xyaxes="1 0 0 0 1 0" fovy="60"/>
  </worldbody>
</mujoco>
"""


def test_deformables_take_the_slots_after_the_instances(scene) -> None:
  """A deformable reports the id at the instance count plus its flex id, surfaces and segments
  alike, as the segment output sees them."""
  pytest.importorskip("mujoco_warp")
  s = scene(FLEX_XML, cam_res=(48, 48), outputs=rw.Outputs.of("seg"), **{"performance.traversal": "software"}).render()
  n = s.scene.ninstance + s.scene.deformables.count
  assert s.scene.deformables.count == 2
  ident = 100 + np.arange(n)
  t = tuple(wp.array(v.astype(np.int32), dtype=wp.int32, device=s.scene.device) for v in (ident, np.zeros(n), np.arange(n)))
  out = s.r.nearest_owners(*t, sim=s.d).front_id.numpy()
  seg = s.seg()[0]
  flex = seg >= s.scene.flex_segment
  want = np.where(flex, 100 + s.scene.ninstance + seg - s.scene.flex_segment, np.where(seg >= 0, 100 + seg, 0))
  for k in range(2):
    assert (want == 100 + s.scene.ninstance + k).sum() > 5, k
  np.testing.assert_array_equal(out, want)
