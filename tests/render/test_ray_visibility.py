"""Per-world ray visibility (`PerWorld.ray_visibility`): the `RayVisibility` bits of the rays that
see an instance, per world and instance ("instance.ray_visibility").

A declared column starts as the instance's scene flags allow and its value replaces those flags:
a world whose column drops a kind of ray renders as the scene uploaded with the matching flags,
and a column can turn on what the flags turned off. "instance.visible" still hides the instance
from every ray. The references are the same scenes uploaded with static flags, rendered with the
same worlds and seed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, reference_exposure, required

import raywarp as rw
from raywarp.core.trace.optix import thin_fast_software
from raywarp.core.trace.optix.thin_software import SoftwareThinTracer
from raywarp.core.trace.optix_backend import OptixBackend
from raywarp.scene.model.mesh_update import MeshUpdate
from raywarp.scene.model.types import InstanceFlags

V = rw.RayVisibility
FULL = int(InstanceFlags.DEFAULT)
UNSEEN = int(InstanceFlags.VISIBLE | InstanceFlags.CAST_SHADOW)
NO_SHADOW = int(InstanceFlags.VISIBLE | InstanceFlags.PRIMARY_VISIBLE)
BARE = int(InstanceFlags.VISIBLE)  # neither seen by the camera nor casting a shadow
RES = 40
NWORLD = 2
# The device the scenes render on (a module global: a GPU run of these checks sets it).
DEVICE = "cpu"
EYE = (0.0, -3.0, 2.2)
TARGET = (-0.2, 0.6, 0.5)
CENTRE = (-0.5, 0.0, 0.8)


def look_at(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  """(1, 1, 7) camera pose (position, quaternion x y z w) at `eye` looking at `target`, +Z up."""
  e, t = np.asarray(eye, float), np.asarray(target, float)
  f = (t - e) / np.linalg.norm(t - e)
  right = np.cross(f, (0.0, 0.0, 1.0))
  right /= np.linalg.norm(right)
  up = np.cross(right, f)
  m = np.c_[right, up, -f]
  w = math.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
  x = math.copysign(math.sqrt(max(0.0, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) / 2.0, m[2, 1] - m[1, 2])
  y = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] + m[1, 1] - m[2, 2])) / 2.0, m[0, 2] - m[2, 0])
  z = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] - m[1, 1] + m[2, 2])) / 2.0, m[1, 0] - m[0, 1])
  return np.array([[[*e, x, y, z, w]]], np.float32)


def _at(pos: tuple[float, float, float], scale: float = 1.0) -> np.ndarray:
  return np.c_[np.eye(3) * scale, np.asarray(pos, np.float64)]


def _sphere_mesh(rings: int = 12, segments: int = 24) -> tuple[np.ndarray, np.ndarray]:
  """A unit UV sphere: points, triangles (outward winding)."""
  th = np.linspace(0.0, math.pi, rings + 1)
  ph = np.linspace(0.0, 2.0 * math.pi, segments + 1)
  t, p = np.meshgrid(th, ph, indexing="ij")
  pts = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1).reshape(-1, 3).astype(np.float32)
  w = segments + 1
  tris = [(i * w + j, (i + 1) * w + j, i * w + j + 1) for i in range(rings) for j in range(segments)]
  tris += [(i * w + j + 1, (i + 1) * w + j, (i + 1) * w + j + 1) for i in range(rings) for j in range(segments)]
  return pts, np.array(tris, np.int32)


def _matte(b: rw.SceneBuilder, rgb: tuple[float, float, float]) -> int:
  return b.add_material(rw.Material(base_color=rgb, specular_roughness=1.0))


def stage(b: rw.SceneBuilder, *, mirror: bool = True) -> None:
  """A matte floor, a mirror wall behind the object (else a matte wall) and a sun from +x +y, 60
  degrees up."""
  b.add_instance("box", size=(3.0, 3.0, 0.05), xform=_at((0.0, 0.0, -0.05)), material=_matte(b, (0.6, 0.6, 0.6)), path="floor")
  wall = (
    b.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), base_metalness=1.0, specular_roughness=0.02))
    if mirror
    else _matte(b, (0.3, 0.5, 0.3))
  )
  b.add_instance("box", size=(1.4, 0.02, 0.8), xform=_at((0.0, 1.2, 0.8)), material=wall, path="mirror")
  el, az = math.radians(60.0), math.radians(45.0)
  z = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
  x = np.cross((0.0, 0.0, 1.0), z)
  x /= np.linalg.norm(x)
  rot = np.c_[x, np.cross(z, x), z]
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=3.0, angle=0.0, xform=np.c_[rot, [0.0, 0.0, 3.0]]))


def add_ball(b: rw.SceneBuilder, flags: int) -> list[int]:
  """The object under test: a sphere mesh of three materials (three instances of one path, as a
  mesh with material subsets loads), with `flags`; its instance ids."""
  pts, tris = _sphere_mesh()
  z = pts[tris].mean(1)[:, 2]
  ids = []
  for part, rgb in ((z > 0.35, (0.8, 0.15, 0.1)), (np.abs(z) <= 0.35, (0.1, 0.7, 0.2)), (z < -0.35, (0.1, 0.2, 0.8))):
    mesh = b.add_mesh(pts, tris[part])
    ids.append(b.add_instance("mesh", mesh=mesh, xform=_at(CENTRE, 0.2), material=_matte(b, rgb), flags=flags, path="ball"))
  return ids


def scene(flags: int | None, *, mirror: bool = True) -> rw.Scene:
  """The stage (`mirror`: its wall a mirror) and the ball of `flags` (None: no ball)."""
  b = rw.SceneBuilder()
  stage(b, mirror=mirror)
  if flags is not None:
    add_ball(b, flags)
  return b.build()


# Settings per software path (`thin_fast_software.sw_fast_mode`, else the wavefront stages) and
# whether its scene has the mirror (a reflective surface selects the reflection kernels).
PATHS: dict[str, dict[str, object]] = {
  "core": {},
  "aov": {"outputs": rw.Outputs.of("hdr", "depth", "seg", "normal")},
  "spp": {"aa.spp": 2},
  "refl": {},
  "glass": {"transparency.enabled": True},
  "wavefront": {"outputs": rw.Outputs.of("hdr", "depth", "seg", "shadow")},
}
MIRROR = {"core": False, "aov": False, "spp": False, "refl": True, "glass": True, "wavefront": True}


class _Recorder:
  """Records which software path renders each frame."""

  def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
    self.paths: list[str] = []
    mode = thin_fast_software.sw_fast_mode
    trace_primary = SoftwareThinTracer.trace_primary

    def sw_fast_mode(*args: object, **kw: object) -> tuple[str, bool, bool]:
      out = mode(*args, **kw)
      self.paths.append(out[0])
      return out

    def primary(tracer: SoftwareThinTracer, *args: object, **kw: object) -> None:
      self.paths.append("wavefront")
      return trace_primary(tracer, *args, **kw)

    monkeypatch.setattr(thin_fast_software, "sw_fast_mode", sw_fast_mode)
    monkeypatch.setattr(SoftwareThinTracer, "trace_primary", primary)


def renderer(host: rw.Scene, changes: Mapping[str, object], per_world: rw.PerWorld | None = None) -> rw.Renderer:
  """A software renderer of `host` on `DEVICE`, NWORLD worlds seen from EYE, no environment and no
  GI unless `changes` say otherwise."""
  base = {"outputs": rw.Outputs.of("hdr", "depth", "seg")}
  rs = rw.RenderSettings(
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
    environment=rw.settings.Environment(enabled=False),
  ).replace(**{**base, **changes})
  rs = reference_exposure(rs, changes)
  r = rw.Renderer(
    rw.upload(host, DEVICE),
    nworld=NWORLD,
    cameras=[rw.CameraSpec(fovy=50.0)],
    resolution=(RES, RES),
    settings=rs,
    per_world=per_world,
  )
  r.camera_pose.assign(np.repeat(look_at(EYE, TARGET), NWORLD, axis=0))
  return r


def frame(r: rw.Renderer) -> list[dict[str, np.ndarray]]:
  """hdr (H, W, 3), depth (H, W) and seg (H, W) of each world of a render."""
  r.render(seed=0)
  hdr = required(r.outputs.hdr).numpy()[:, 0].reshape(NWORLD, RES, RES, -1)[..., :3].astype(np.float64)
  depth = required(r.outputs.depth).numpy()[:, 0].reshape(NWORLD, RES, RES).astype(np.float64)
  seg = required(r.outputs.seg).numpy()[:, 0].reshape(NWORLD, RES, RES)
  return [{"hdr": hdr[w], "depth": depth[w], "seg": seg[w].copy()} for w in range(NWORLD)]


def static(flags: int | None, changes: Mapping[str, object], *, mirror: bool) -> list[dict[str, np.ndarray]]:
  """The worlds of the scene uploaded with the ball's `flags` (None: no ball)."""
  with renderer(scene(flags, mirror=mirror), changes) as r:
    return frame(r)


def assert_same(got: Mapping[str, np.ndarray], ref: Mapping[str, np.ndarray], what: str) -> None:
  """The camera outputs of `got` are `ref`'s: ids and depth exactly, linear RGB within 2e-5 of
  max(1, |ref|)."""
  np.testing.assert_array_equal(got["seg"], ref["seg"], err_msg=f"{what}: seg")
  np.testing.assert_array_equal(got["depth"], ref["depth"], err_msg=f"{what}: depth")
  err = np.abs(got["hdr"] - ref["hdr"]) / np.maximum(1.0, np.abs(ref["hdr"]))
  assert err.max() <= 2e-5, f"{what}: hdr differs by {err.max():.3g} (relative)"


def write(r: rw.Renderer, field: str, values: Sequence[int]) -> None:
  """Writes world w's value `values[w]` into every declared column of `field`."""
  cols = r.per_world.columns(field)
  cols.assign(np.repeat(np.asarray(values, np.int32)[:, None], cols.shape[1], axis=1))


def test_declared_columns_start_from_the_scene_flags():
  b = rw.SceneBuilder()
  red = _matte(b, (0.8, 0.1, 0.1))
  for k, flags in enumerate((FULL, UNSEEN, NO_SHADOW, BARE)):
    b.add_instance("sphere", size=(0.1, 0.0, 0.0), xform=_at((0.3 * k, 0.0, 0.2)), material=red, flags=flags, path=f"s{k}")
  b.add_instance("box", size=(1.0, 1.0, 0.05), material=red, path="floor")
  with renderer(b.build(), {}, rw.PerWorld(ray_visibility=["s*"])) as r:
    cols = r.per_world.columns("instance.ray_visibility")
    assert cols.names == ("s0", "s1", "s2", "s3")
    want = [int(V.ALL), int(V.ALL & ~V.CAMERA), int(V.ALL & ~V.SHADOW), int(V.ALL & ~V.CAMERA & ~V.SHADOW)]
    np.testing.assert_array_equal(cols.numpy(), [want] * NWORLD)
    assert "instance.ray_visibility" in set(r.per_world)
    assert r.per_world["instance.ray_visibility"].shape == (NWORLD, 4)
    np.testing.assert_array_equal(r.per_world.columns("instance.ray_visibility", "s2").numpy(), [[want[2]]] * NWORLD)
    # The declared instances stay shared scenery.
    assert not r.layout.per_world.any()
    with pytest.raises(ValueError, match=r"PerWorld\(ray_visibility=\['floor'\]\)"):
      r.per_world.columns("instance.ray_visibility", "floor")
  with renderer(b.build(), {}) as r, pytest.raises(KeyError, match="ray_visibility"):
    r.per_world["instance.ray_visibility"]


@pytest.mark.parametrize("path", list(PATHS))
def test_per_world_columns_render_as_the_matching_flags(path: str, monkeypatch: pytest.MonkeyPatch):
  """Each world's camera and shadow bits render as the scene uploaded with the matching flags:
  turned off from full flags, turned back on from flags without them, and "instance.visible"
  hiding the ball whatever its column."""
  changes, mirror = PATHS[path], MIRROR[path]
  rec = _Recorder(monkeypatch)
  cases: list[tuple[int, rw.PerWorld, Callable[[rw.Renderer], None], list[int | None]]] = [
    (
      FULL,
      rw.PerWorld(ray_visibility=["ball"]),
      lambda r: write(r, "instance.ray_visibility", [V.ALL & ~V.CAMERA, V.ALL & ~V.SHADOW]),
      [UNSEEN, NO_SHADOW],
    ),
    (
      BARE,
      rw.PerWorld(ray_visibility=["ball"]),
      lambda r: write(r, "instance.ray_visibility", [V.ALL, V.ALL & ~V.CAMERA & ~V.SHADOW]),
      [FULL, BARE],
    ),
    (
      FULL,
      rw.PerWorld(visible=["ball"], ray_visibility=["ball"]),
      lambda r: (write(r, "instance.visible", [0, 1]), write(r, "instance.ray_visibility", [V.ALL, V.ALL & ~V.CAMERA])),
      [None, UNSEEN],
    ),
  ]
  refs: dict[int | None, list[dict[str, np.ndarray]]] = {}
  for flags, per_world, writes, want in cases:
    with renderer(scene(flags, mirror=mirror), changes, per_world) as r:
      writes(r)
      got = frame(r)
    for w, ref_flags in enumerate(want):
      if ref_flags not in refs:
        refs[ref_flags] = static(ref_flags, changes, mirror=mirror)
      assert_same(got[w], refs[ref_flags][w], f"flags {flags}, world {w}")
  assert set(rec.paths) == {path}, rec.paths


def test_nearest_owners_read_the_world_camera_bit():
  host = scene(FULL)
  n = len(host.instances)
  ident = wp.array(np.arange(1, n + 1, dtype=np.int32), dtype=wp.int32, device=DEVICE)
  zeros = wp.zeros(n, dtype=wp.int32, device=DEVICE)
  with renderer(host, {}, rw.PerWorld(ray_visibility=["ball"])) as r:
    # OptiX traces no per-world ray visibility: "auto" picks the software traversal.
    assert OptixBackend.scene_reason(r.scene) is None
    assert "ray visibility" in (OptixBackend.scene_reason(r.scene, r.layout) or "")
    write(r, "instance.ray_visibility", [V.CAMERA, V.ALL & ~V.CAMERA])
    got = [r.nearest_owners(ident, zeros, zeros, world=w).front_id.numpy() for w in range(NWORLD)]
  with renderer(scene(UNSEEN), {}) as ref:
    unseen = ref.nearest_owners(ident, zeros, zeros, world=1).front_id.numpy()
  ball = np.isin(got[0], [3, 4, 5])
  assert ball.sum() > 20, "the ball is in view in world 0"
  np.testing.assert_array_equal(got[1], unseen)


def test_register_mesh_keeps_the_columns_of_every_instance():
  points = np.array([[x - 1.0, y - 1.0, 0.0] for y in range(3) for x in range(3)], np.float32)
  tris = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7]], np.int32)
  b = rw.SceneBuilder()
  red = _matte(b, (0.8, 0.1, 0.1))
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=_at((0.0, 0.0, -1.0)), material=red, path="floor")
  ids = b.add_dynamic_mesh(0, MeshUpdate(0, points, triangles=tris), materials=[red])
  b.add_instance("mesh", mesh=ids[red], material=red, path=f"d0_m{red}")
  per_world = rw.PerWorld(visible=["floor"], ray_visibility=["floor", "d*"])
  with renderer(b.build(), {}, per_world) as r:
    write(r, "instance.visible", [1, 0])
    r.per_world.columns("instance.ray_visibility", "floor").assign([[V.ALL & ~V.SHADOW], [V.CAMERA]])
    r.per_world.columns("instance.ray_visibility", "d0_*").assign([[V.GLOSSY], [V.DIFFUSE]])
    r.register_mesh(MeshUpdate(7, points * 0.4, triangles=tris), materials=[red], owner=70, pose=np.eye(4, dtype=np.float32))
    cols = r.per_world.columns("instance.ray_visibility")
    assert cols.names == ("floor", f"d0_m{red}", f"d70_m{red}")
    np.testing.assert_array_equal(cols.numpy(), [[V.ALL & ~V.SHADOW, V.GLOSSY, V.ALL], [V.CAMERA, V.DIFFUSE, V.ALL]])
    np.testing.assert_array_equal(r.per_world.columns("instance.visible").numpy(), [[1], [0]])
