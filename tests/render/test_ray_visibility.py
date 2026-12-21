"""Per-world ray visibility (`PerWorld.ray_visibility`): the `RayVisibility` bits of the rays that
see an instance, per world and instance ("instance.ray_visibility").

A declared column starts as the instance's scene flags allow and its value replaces those flags:
a world whose column drops a kind of ray renders as the scene uploaded with the matching flags,
and a column can turn on what the flags turned off. "instance.visible" still hides the instance
from every ray. The references are the same scenes uploaded with static flags, rendered with the
same worlds and seed. The kinds no flag turns off (glossy, transmission) are checked per pixel
against the scene with the instance and the scene without it, by the surface the camera ray
meets first (a mirror, a pane).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, reference_exposure, required

import raywarp as rw
from raywarp.core.shade.ao import contact
from raywarp.core.trace.optix import thin_fast_software
from raywarp.core.trace.optix.thin_software import SoftwareThinTracer
from raywarp.core.trace.optix_backend import OptixBackend
from raywarp.scene.model.mesh_update import MeshUpdate
from raywarp.scene.model.types import AlphaMode, InstanceFlags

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


def add_panes(b: rw.SceneBuilder) -> dict[str, int]:
  """Two panes side by side between the ball and the camera, each before half of it: "thin" (a
  thin-walled transmissive pane: straight through) and "alpha" (an alpha-blended pane); their
  instance ids."""
  c, e = np.asarray(CENTRE), np.asarray(EYE)
  pos = c + (e - c) * 0.3
  clear = rw.Material(base_color=(1.0, 1.0, 1.0), specular_roughness=0.0, transmission_weight=1.0, geometry_thin_walled=True)
  blend = rw.Material(
    base_color=(0.9, 0.9, 0.9), specular_weight=0.0, geometry_opacity=0.4, ext=rw.scene.RaywarpExt(alpha_mode=AlphaMode.BLEND)
  )
  return {
    name: b.add_instance(
      "box",
      size=(0.1, 0.005, 0.225),
      xform=_at(tuple(pos + np.array((dx, 0.0, 0.0)))),
      material=b.add_material(m),
      flags=FULL | int(InstanceFlags.DOUBLE_SIDED),
      path=f"pane_{name}",
    )
    for name, m, dx in (("thin", clear, -0.1), ("alpha", blend, 0.1))
  }


def scene(flags: int | None, *, mirror: bool = True, panes: bool = False) -> rw.Scene:
  """The stage (`mirror`: its wall a mirror) and the ball of `flags` (None: no ball), behind the
  panes (`add_panes`) with `panes` (added first: the stage and the panes keep their ids without
  the ball)."""
  b = rw.SceneBuilder()
  stage(b, mirror=mirror)
  if panes:
    add_panes(b)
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


def renderer(
  host: rw.Scene, changes: Mapping[str, object], per_world: rw.PerWorld | None = None, camera: rw.CameraSpec | None = None
) -> rw.Renderer:
  """A software renderer of `host` on `DEVICE`, NWORLD worlds seen from EYE by `camera` (default: a
  50 degree pinhole), no environment and no GI unless `changes` say otherwise."""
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
    cameras=[camera or rw.CameraSpec(fovy=50.0)],
    resolution=(RES, RES),
    settings=rs,
    per_world=per_world,
  )
  r.camera_pose.assign(np.repeat(look_at(EYE, TARGET), NWORLD, axis=0))
  return r


def frame(r: rw.Renderer) -> list[dict[str, np.ndarray]]:
  """`frame_outputs` of a render."""
  r.render(seed=0)
  return frame_outputs(r)


def frame_outputs(r: rw.Renderer) -> list[dict[str, np.ndarray]]:
  """hdr (H, W, 3), depth (H, W), seg (H, W) and, when rendered, the display rgb (H, W, 3) of each
  world of the last frame."""
  hdr = required(r.outputs.hdr).numpy()[:, 0].reshape(NWORLD, RES, RES, -1)[..., :3].astype(np.float64)
  depth = required(r.outputs.depth).numpy()[:, 0].reshape(NWORLD, RES, RES).astype(np.float64)
  seg = required(r.outputs.seg).numpy()[:, 0].reshape(NWORLD, RES, RES)
  out = [{"hdr": hdr[w], "depth": depth[w], "seg": seg[w].copy()} for w in range(NWORLD)]
  if r.outputs.rgb is not None:
    rgb = r.outputs.rgb.numpy()[:, 0].reshape(NWORLD, RES, RES, -1)[..., :3].astype(np.int64)
    for w in range(NWORLD):
      out[w]["rgb"] = rgb[w]
  return out


def instance_of(host: rw.Scene, path: str) -> int:
  """The id of `host`'s instance of `path`."""
  paths = host.instances.paths.tolist()
  (gi,) = [k for k, p in enumerate(host.instances.prim) if paths[int(p)] == path]
  return gi


def static(
  flags: int | None, changes: Mapping[str, object], *, mirror: bool, panes: bool = False
) -> list[dict[str, np.ndarray]]:
  """The worlds of the scene uploaded with the ball's `flags` (None: no ball)."""
  with renderer(scene(flags, mirror=mirror, panes=panes), changes) as r:
    return frame(r)


def pick(where: np.ndarray, a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
  """`a`'s outputs at the pixels `where`, `b`'s elsewhere (a pixel is one camera ray: one sample,
  no filter across pixels)."""
  return {k: np.where(where[..., None] if a[k].ndim == 3 else where, a[k], b[k]) for k in a}


def assert_same(got: Mapping[str, np.ndarray], ref: Mapping[str, np.ndarray], what: str) -> None:
  """The camera outputs of `got` are `ref`'s: ids and depth exactly, linear RGB within 2e-5 of
  max(1, |ref|), the display rgb (which contact AO darkens) within one 8-bit step."""
  np.testing.assert_array_equal(got["seg"], ref["seg"], err_msg=f"{what}: seg")
  np.testing.assert_array_equal(got["depth"], ref["depth"], err_msg=f"{what}: depth")
  err = np.abs(got["hdr"] - ref["hdr"]) / np.maximum(1.0, np.abs(ref["hdr"]))
  assert err.max() <= 2e-5, f"{what}: hdr differs by {err.max():.3g} (relative)"
  if "rgb" in ref:
    np.testing.assert_allclose(got["rgb"], ref["rgb"], rtol=0, atol=1, err_msg=f"{what}: rgb")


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


@pytest.mark.parametrize("path", ["refl", "wavefront"])
def test_reflections_read_the_glossy_bit(path: str, monkeypatch: pytest.MonkeyPatch):
  """The mirror reflects the ball in the worlds whose column has `GLOSSY` only: without it the
  mirror shows the scene without the ball while the camera still sees it, and with `GLOSSY` alone
  the ball is in the mirror and nowhere else (no `SHADOW` in either: the ball's shadow, which the
  mirror shows too, stays out)."""
  rec = _Recorder(monkeypatch)
  changes = PATHS[path]
  host = scene(FULL)
  with renderer(host, changes, rw.PerWorld(ray_visibility=["ball"])) as r:
    write(r, "instance.ray_visibility", [V.ALL & ~V.GLOSSY & ~V.SHADOW, V.GLOSSY])
    got = frame(r)
  assert set(rec.paths) == {path}, rec.paths
  shown, gone = static(NO_SHADOW, changes, mirror=True), static(None, changes, mirror=True)
  mirror = shown[0]["seg"] == instance_of(host, "mirror")
  assert (np.abs(shown[0]["hdr"] - gone[0]["hdr"]).sum(-1) > 1e-3)[mirror].sum() > 5, "the mirror shows the ball"
  assert_same(got[0], pick(mirror, gone[0], shown[0]), "no glossy")
  assert_same(got[1], pick(mirror, shown[1], gone[1]), "glossy only")


@pytest.mark.parametrize("path", ["glass", "wavefront"])
def test_layers_pass_the_ray_kind_on(path: str, monkeypatch: pytest.MonkeyPatch):
  """Cycles' ray events behind a layer: an alpha-blended pane lets the camera ray through as one,
  a thin transmissive pane passes a transmission ray. A world without `TRANSMISSION` sees the ball
  but not through the glass, a world without `CAMERA` sees it through the glass only (no `SHADOW`
  in either: the ball's shadow, which the panes show too, stays out)."""
  rec = _Recorder(monkeypatch)
  changes = {**PATHS[path], "transparency.enabled": True}
  host = scene(FULL, mirror=False, panes=True)
  with renderer(host, changes, rw.PerWorld(ray_visibility=["ball"])) as r:
    write(r, "instance.ray_visibility", [V.ALL & ~V.TRANSMISSION & ~V.SHADOW, V.ALL & ~V.CAMERA & ~V.SHADOW])
    got = frame(r)
  assert set(rec.paths) == {path}, rec.paths
  shown = static(NO_SHADOW, changes, mirror=False, panes=True)
  gone = static(None, changes, mirror=False, panes=True)
  differs = np.abs(shown[0]["hdr"] - gone[0]["hdr"]).sum(-1) > 1e-3
  for name in ("thin", "alpha"):
    pane = shown[0]["seg"] == instance_of(host, f"pane_{name}")
    assert (differs & pane).sum() > 2, f"the ball shows through the {name} pane"
  glass = shown[0]["seg"] == instance_of(host, "pane_thin")
  assert_same(got[0], pick(glass, gone[0], shown[0]), "no transmission")
  assert_same(got[1], pick(glass, shown[1], gone[1]), "no camera")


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


# Column values per world, in the order the recorded frames see them: all off first, on, off,
# on again, then mixed kinds in no order.
SEQUENCE: list[tuple[int, int]] = [
  (0, 0),
  (V.ALL, V.ALL),
  (V.ALL & ~V.CAMERA, V.ALL & ~V.SHADOW),
  (V.ALL, V.ALL),
  (V.GLOSSY, V.CAMERA),
  (V.CAMERA | V.SHADOW, V.ALL & ~V.GLOSSY),
  (V.ALL & ~V.SHADOW, 0),
]


@pytest.fixture
def recordings(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
  """The modules loaded inside each CUDA graph capture (one list a capture, `wp.capture_begin`
  to `wp.capture_end`)."""
  module_type = type(wp.get_module(__name__))
  load, begin, end = module_type.load, wp.capture_begin, wp.capture_end
  out: list[list[str]] = []
  inside = [False]

  def counted(self, device, block_dim=None, *args, **kwargs):
    key = (wp.get_device(device).context, block_dim if block_dim is not None else self.options["block_dim"])
    before = self.execs.get(key)
    loaded = load(self, device, block_dim, *args, **kwargs)
    if inside[0] and loaded is not before:
      out[-1].append(self.name)
    return loaded

  def begin_counted(*args, **kwargs):
    out.append([])
    inside[0] = True
    return begin(*args, **kwargs)

  def end_counted(*args, **kwargs):
    try:
      return end(*args, **kwargs)
    finally:
      inside[0] = False

  monkeypatch.setattr(module_type, "load", counted)
  monkeypatch.setattr(wp, "capture_begin", begin_counted)
  monkeypatch.setattr(wp, "capture_end", end_counted)
  return out


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graphs need a GPU")
@pytest.mark.parametrize("path", ["refl", "wavefront"])
@pytest.mark.parametrize("replay", ["render", "capture"])
def test_recorded_frames_read_the_written_columns(path: str, replay: str, recordings: list[list[str]]):
  """Columns written between recorded frames (the frame `render` records and replays, a
  `capture`'s graph launched) render as the first, eager frame of a renderer with the same
  values: one recording, which loads no module, whatever the values."""
  changes = PATHS[path]
  per_world = rw.PerWorld(ray_visibility=["ball"])
  refs = {}
  for values in SEQUENCE:
    if values not in refs:
      with renderer(scene(FULL), changes, per_world) as r:
        write(r, "instance.ray_visibility", values)
        refs[values] = frame(r)
  recordings.clear()
  with renderer(scene(FULL), changes, per_world) as r:
    write(r, "instance.ray_visibility", SEQUENCE[0])
    graph = r.capture(seed=0) if replay == "capture" else None
    if graph is None:
      frame(r)  # eager: the next frames record once, then replay

    def draw() -> list[dict[str, np.ndarray]]:
      if graph is None:
        return frame(r)
      graph.launch()
      return frame_outputs(r)

    for values in SEQUENCE:
      write(r, "instance.ray_visibility", values)
      got = draw()
      for w in range(NWORLD):
        assert_same(got[w], refs[values][w], f"{replay}: {values}, world {w}")
  assert len(recordings) == 1, recordings
  assert recordings[0] == [], recordings


# Contact AO (`contact.ProxySet`): the environment's light, which the proxies of the moving
# instances darken in the display rgb, exposed to show it; the camera light off.
AO: Mapping[str, object] = {
  "outputs": rw.Outputs.of("hdr", "rgb", "depth", "seg"),
  "exposure.mode": "manual",
  "exposure.ev100": 0.0,
  "environment.enabled": True,
  "lighting.camera_light": False,
  "lighting.contact_ao": 1.0,
}
CAMERAS = {"perspective": rw.CameraSpec(fovy=50.0), "orthographic": rw.CameraSpec(projection="orthographic", fovy=2.4)}


def ao_scene(flags: Sequence[int]) -> rw.Scene:
  """A matte floor under an environment light and a small box of each of `flags` just above it,
  "dyn0", "dyn1", ... (a grid in view; one box: at its centre)."""
  b = rw.SceneBuilder()
  b.add_instance("box", size=(3.0, 3.0, 0.05), xform=_at((0.0, 0.0, -0.05)), material=_matte(b, (0.6, 0.6, 0.6)), path="floor")
  red = _matte(b, (0.8, 0.2, 0.2))
  side = math.ceil(math.sqrt(len(flags)))
  half = 0.1 if len(flags) == 1 else 0.6 / side
  for k, f in enumerate(flags):
    pos = (
      (-0.2, 0.3, half + 0.02)
      if len(flags) == 1
      else (-1.0 + 2.4 * half * (k % side), -0.3 + 2.4 * half * (k // side), half + 0.02)
    )
    b.add_instance("box", size=(half, half, half), xform=_at(pos), material=red, flags=f, path=f"dyn{k}")
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.5))
  return b.build()


def ao_frames(
  host: rw.Scene,
  per_world: rw.PerWorld,
  writes: Callable[[rw.Renderer], None] | None = None,
  camera: rw.CameraSpec | None = None,
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]]]:
  """The worlds of `host` with contact AO and without, after `writes`."""
  with renderer(host, AO, per_world, camera) as r:
    if writes is not None:
      writes(r)
    on = frame(r)
    r.update_settings(**{"lighting.contact_ao": 0.0})
    return on, frame(r)


def assert_no_ao(on: Mapping[str, np.ndarray], off: Mapping[str, np.ndarray], what: str) -> None:
  """Contact AO darkens nothing: the display rgb with it is the one without, exactly."""
  np.testing.assert_array_equal(on["rgb"], off["rgb"], err_msg=f"{what}: contact AO")


@pytest.mark.parametrize("projection", list(CAMERAS))
def test_contact_ao_reads_the_shadow_bit(projection: str):
  """Contact AO darkens around a moving instance in the worlds whose shadow rays meet it (Cycles'
  AO rays are shadow rays): its column's `SHADOW` bit where declared, which turns the AO of a
  `NO_SHADOW` instance on and that of a casting one off. A column not written keeps the flags',
  `DIFFUSE` and `CAMERA` change nothing of it and "instance.visible" 0 removes it."""
  cam = CAMERAS[projection]
  moving = rw.PerWorld(pose=["dyn0"])
  declared = rw.PerWorld(pose=["dyn0"], ray_visibility=["dyn0"])
  ref = {f: ao_frames(ao_scene([f]), moving, camera=cam) for f in (FULL, UNSEEN, NO_SHADOW, BARE)}
  floor = ref[FULL][0][0]["seg"] == 0
  dark = floor & (ref[FULL][0][0]["rgb"].sum(-1) < 0.97 * ref[FULL][1][0]["rgb"].sum(-1))
  assert dark.sum() > 3, "the box darkens the floor"
  for f in (NO_SHADOW, BARE):
    assert_no_ao(ref[f][0][0], ref[f][1][0], f"flags {f}")

  def ray(values: Sequence[int]) -> Callable[[rw.Renderer], None]:
    return lambda r: write(r, "instance.ray_visibility", values)

  cases: list[tuple[int, rw.PerWorld, Callable[[rw.Renderer], None] | None, list[int]]] = [
    (NO_SHADOW, declared, None, [NO_SHADOW, NO_SHADOW]),
    (NO_SHADOW, declared, ray([V.ALL, V.ALL & ~V.SHADOW]), [FULL, NO_SHADOW]),
    (FULL, declared, ray([V.ALL & ~V.DIFFUSE, V.ALL & ~V.SHADOW & ~V.DIFFUSE]), [FULL, NO_SHADOW]),
    (FULL, declared, ray([V.ALL & ~V.CAMERA, V.ALL & ~V.CAMERA & ~V.SHADOW]), [UNSEEN, BARE]),
  ]
  for flags, per_world, writes, want in cases:
    on, off = ao_frames(ao_scene([flags]), per_world, writes, cam)
    for w, f in enumerate(want):
      assert_same(on[w], ref[f][0][w], f"flags {flags}, world {w}, with contact AO")
      assert_same(off[w], ref[f][1][w], f"flags {flags}, world {w}, without")
      if f in (NO_SHADOW, BARE):
        assert_no_ao(on[w], off[w], f"flags {flags}, world {w}")
  hidden = rw.PerWorld(pose=["dyn0"], visible=["dyn0"], ray_visibility=["dyn0"])
  on, off = ao_frames(ao_scene([FULL]), hidden, lambda r: write(r, "instance.visible", [0, 1]), cam)
  assert_no_ao(on[0], off[0], "hidden")
  assert_same(on[1], ref[FULL][0][1], "shown")


@pytest.mark.parametrize("count", [65, contact.MAX_PROXIES + 1])
def test_contact_ao_ranks_only_casting_proxies(count: int):
  """Past the Morton order (64 proxies) and the top-`MAX_PROXIES` selection, a proxy the world's
  shadow rays pass takes no place: with every other box passed the other half is placed whole,
  and a world passing every box places none and has no contact AO."""
  values = np.full((NWORLD, count), V.ALL & ~V.SHADOW, np.int32)
  values[0, ::2] = V.ALL
  with renderer(ao_scene([FULL] * count), AO, rw.PerWorld(pose=["dyn*"], ray_visibility=["dyn*"])) as r:
    r.per_world.columns("instance.ray_visibility").assign(values)
    on = frame(r)
    proxies = r._proxies  # noqa: SLF001 (the ranking the frame used)
    assert proxies is not None
    if count > contact.MAX_PROXIES:
      ranked = proxies._hist.numpy()[:, 0].sum(-1)  # noqa: SLF001
      placed = proxies._write_idx.numpy()[:, 0]  # noqa: SLF001
      np.testing.assert_array_equal(placed, ranked)
    else:
      ranked = (np.abs(proxies.proxies.half.numpy()).sum(-1) > 0).sum(-1)
    np.testing.assert_array_equal(ranked, [(count + 1) // 2, 0])
    r.update_settings(**{"lighting.contact_ao": 0.0})
    off = frame(r)
  assert (on[0]["rgb"] < off[0]["rgb"]).any(), "the boxes darken the floor"
  assert_no_ao(on[1], off[1], "no box")
