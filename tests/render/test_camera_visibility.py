"""Instances unseen by the camera (`InstanceFlags` without `PRIMARY_VISIBLE`): camera rays pass
them, shadow, reflection, transmission and GI rays meet them.

Each case renders one scene five ways: the object fully visible (F), unseen by the camera (C),
casting no shadow (S), hidden (`VISIBLE` off, H) and absent (N). The camera-ray outputs of C (depth,
segment ids, the image inside the object's silhouette) are those of N; its image elsewhere (the
shadow, the mirror image) is F's. The cases cover the inline core, AOV, multi-sample, reflection and
glass kernels, wavefront layers and closed-medium transport.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import numpy as np
import pytest
from conftest import NO_GI, reference_exposure, required

import raywarp as rw
from raywarp.core.pipeline.gpu_scene.gpu_scene import camera_free
from raywarp.core.trace.optix import thin_fast_software
from raywarp.core.trace.optix.thin_software import SoftwareThinTracer
from raywarp.core.trace.optix.transport_run import TransportRunner
from raywarp.core.trace.optix_backend import OptixBackend
from raywarp.scene.model.types import AlphaMode, InstanceFlags

FULL = int(InstanceFlags.DEFAULT)
UNSEEN = int(InstanceFlags.VISIBLE | InstanceFlags.CAST_SHADOW)
NO_SHADOW = int(InstanceFlags.VISIBLE | InstanceFlags.PRIMARY_VISIBLE)
HIDDEN = int(InstanceFlags.CAST_SHADOW | InstanceFlags.PRIMARY_VISIBLE)
RES = 48
# The device the scenes render on (a module global: a GPU run of these checks sets it).
DEVICE = "cpu"
EYE = (0.0, -3.0, 2.2)
TARGET = (-0.2, 0.6, 0.5)
# The object's centre: high above the floor, so that its shadow (sun from +x +y, 60 degrees up)
# falls beside it in view and the floor behind it (seen from the camera) is lit.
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
  tris = []
  w = segments + 1
  for i in range(rings):
    for j in range(segments):
      a, b, c, d = i * w + j, i * w + j + 1, (i + 1) * w + j, (i + 1) * w + j + 1
      tris += [(a, c, b), (b, c, d)]
  return pts, np.array(tris, np.int32)


def _matte(b: rw.SceneBuilder, rgb: tuple[float, float, float]) -> int:
  return b.add_material(rw.Material(base_color=rgb, specular_roughness=1.0))


def stage(b: rw.SceneBuilder, *, floor: str = "box", mirror: bool = True) -> None:
  """A matte floor (a box, or an analytic plane), a mirror wall behind the object (else a matte
  wall) and a sun."""
  grey = _matte(b, (0.6, 0.6, 0.6))
  if floor == "plane":
    b.add_instance("plane", size=(3.0, 3.0, 0.0), material=grey, path="floor")
  else:
    b.add_instance("box", size=(3.0, 3.0, 0.05), xform=_at((0.0, 0.0, -0.05)), material=grey, path="floor")
  wall = (
    b.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), base_metalness=1.0, specular_roughness=0.02))
    if mirror
    else _matte(b, (0.3, 0.5, 0.3))
  )
  b.add_instance("box", size=(1.4, 0.02, 0.8), xform=_at((0.0, 1.2, 0.8)), material=wall, path="mirror")
  el, az = math.radians(60.0), math.radians(45.0)
  sun = np.array([-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)])
  # A distant light shines along its local -Z.
  z = -sun
  x = np.cross((0.0, 0.0, 1.0), z) if abs(z[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
  x /= np.linalg.norm(x)
  rot = np.c_[x, np.cross(z, x), z]
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=3.0, angle=0.0, xform=np.c_[rot, [0.0, 0.0, 3.0]]))


def add_object(b: rw.SceneBuilder, kind: str, flags: int) -> list[int]:
  """The object under test with `flags`: a sphere, a two-material mesh (two instances, one per
  material, as a mesh with material subsets loads) or a square plane; its instance ids."""
  red = _matte(b, (0.8, 0.15, 0.1))
  if kind == "sphere":
    return [b.add_instance("sphere", size=(0.2, 0.0, 0.0), xform=_at(CENTRE), material=red, flags=flags, path="ball")]
  if kind == "plane":
    return [b.add_instance("plane", size=(0.25, 0.25, 0.0), xform=_at(CENTRE), material=red, flags=flags, path="ball")]
  blue = _matte(b, (0.1, 0.2, 0.8))
  pts, tris = _sphere_mesh()
  top = pts[tris].mean(1)[:, 2] > 0.0
  ids = []
  for part, mat in ((tris[top], red), (tris[~top], blue)):
    mesh = b.add_mesh(pts, part)
    ids.append(b.add_instance("mesh", mesh=mesh, xform=_at(CENTRE, 0.2), material=mat, flags=flags, path="ball"))
  return ids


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
    render_chunk = TransportRunner.render_chunk

    def sw_fast_mode(*args: object, **kw: object) -> tuple[str, bool, bool]:
      out = mode(*args, **kw)
      self.paths.append(out[0])
      return out

    def primary(tracer: SoftwareThinTracer, *args: object, **kw: object) -> None:
      self.paths.append("wavefront")
      return trace_primary(tracer, *args, **kw)

    def transport(runner: TransportRunner, *args: object, **kw: object) -> None:
      self.paths.append("transport")
      return render_chunk(runner, *args, **kw)

    monkeypatch.setattr(thin_fast_software, "sw_fast_mode", sw_fast_mode)
    monkeypatch.setattr(SoftwareThinTracer, "trace_primary", primary)
    monkeypatch.setattr(TransportRunner, "render_chunk", transport)


def render(
  build: Callable[[rw.SceneBuilder], None],
  changes: Mapping[str, object],
  *,
  per_world: rw.PerWorld | None = None,
  before: Callable[[rw.Renderer], None] | None = None,
) -> dict[str, np.ndarray]:
  """hdr (H, W, 3), depth (H, W) and seg (H, W) of the scene `build` makes, seen from EYE on the
  `DEVICE` with the software traversal, no environment and no GI unless `changes` say otherwise."""
  b = rw.SceneBuilder()
  build(b)
  host = b.build()
  base = {"outputs": rw.Outputs.of("hdr", "depth", "seg")}
  rs = rw.RenderSettings(
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
    environment=rw.settings.Environment(enabled=False),
  ).replace(**{**base, **changes})
  rs = reference_exposure(rs, changes)
  with rw.Renderer(
    rw.upload(host, DEVICE), nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(RES, RES), settings=rs, per_world=per_world
  ) as r:
    r.camera_pose.assign(look_at(EYE, TARGET))
    if before is not None:
      before(r)
    r.render(seed=0)
    out = {
      "hdr": required(r.outputs.hdr).numpy()[0, 0].reshape(RES, RES, -1)[..., :3].astype(np.float64),
      "depth": required(r.outputs.depth).numpy()[0, 0].reshape(RES, RES).astype(np.float64),
      "seg": required(r.outputs.seg).numpy()[0, 0].reshape(RES, RES).copy(),
    }
  assert "gpu.instance.not_primary_visible" not in host.report.dropped
  return out


def five_ways(kind: str, changes: Mapping[str, object], **kw: object) -> tuple[dict[str, dict[str, np.ndarray]], list[int]]:
  """The object `kind` rendered fully visible, unseen by the camera, without shadow, hidden and
  absent; its instance ids."""
  ids: list[int] = []
  outs = {}
  for name, flags in (("F", FULL), ("C", UNSEEN), ("S", NO_SHADOW), ("H", HIDDEN), ("N", None)):

    def build(b: rw.SceneBuilder, flags: int | None = flags) -> None:
      stage(b, mirror=bool(kw.get("mirror", True)))
      if flags is not None:
        ids[:] = add_object(b, kind, flags)

    outs[name] = render(build, changes, per_world=kw.get("per_world"))  # pyrefly: ignore[bad-argument-type]
  return outs, ids


def grown(mask: np.ndarray) -> np.ndarray:
  """`mask` grown by one pixel (3 x 3): the pixels a multi-sample image may cover partly."""
  out = mask.copy()
  out[1:] |= mask[:-1]
  out[:-1] |= mask[1:]
  rows = out.copy()
  out[:, 1:] |= rows[:, :-1]
  out[:, :-1] |= rows[:, 1:]
  return out


def check_five_ways(
  outs: Mapping[str, Mapping[str, np.ndarray]], ids: list[int], *, mirror: bool, shadow: bool = True
) -> None:
  """C's camera-ray outputs are N's, its shadow and mirror image F's; S drops F's shadow only;
  H is N. The image is compared on the object's silhouette and beside it, not on the pixels around
  the silhouette (a multi-sample image mixes the object and what is behind it there)."""
  f, c, s, h, n = (outs[k] for k in "FCSHN")
  close = {"rtol": 1e-5, "atol": 1e-6}
  sil = np.isin(f["seg"], ids)
  assert sil.sum() > 20, "the object is in view"
  near = grown(sil)
  for k in ("depth", "seg"):
    np.testing.assert_array_equal(c[k], n[k], err_msg=f"C {k}")
    np.testing.assert_array_equal(h[k], n[k], err_msg=f"H {k}")
    np.testing.assert_array_equal(s[k], f[k], err_msg=f"S {k}")
  np.testing.assert_allclose(h["hdr"], n["hdr"], **close, err_msg="H")
  np.testing.assert_allclose(c["hdr"][~near], f["hdr"][~near], **close, err_msg="C beside the object")
  np.testing.assert_allclose(c["hdr"][sil], n["hdr"][sil], **close, err_msg="C behind the object")
  np.testing.assert_allclose(s["hdr"][sil], f["hdr"][sil], **close, err_msg="S on the object")
  floor = (f["seg"] == 0) & ~near
  if shadow:
    dark = floor & (f["hdr"].sum(-1) < 0.5 * n["hdr"].sum(-1))
    assert dark.sum() > 5, "the object casts a shadow in view"
  np.testing.assert_allclose(s["hdr"][floor], n["hdr"][floor], **close, err_msg="S has no shadow")
  if mirror:
    glass = (f["seg"] == 1) & ~near
    image = glass & (np.abs(f["hdr"] - n["hdr"]).sum(-1) > 1e-3)
    assert image.sum() > 5, "the mirror shows the object"


@pytest.mark.parametrize("path", list(PATHS))
@pytest.mark.parametrize("kind", ["sphere", "mesh"])
def test_unseen_object_keeps_its_shadow_and_mirror_image(kind: str, path: str, monkeypatch: pytest.MonkeyPatch) -> None:
  """Four flag combinations of a sphere and a two-material mesh on every software path."""
  rec = _Recorder(monkeypatch)
  outs, ids = five_ways(kind, PATHS[path], mirror=MIRROR[path])
  assert set(rec.paths) == {path}, rec.paths
  check_five_ways(outs, ids, mirror=MIRROR[path])


@pytest.mark.parametrize("kind", ["sphere", "plane"])
def test_unseen_object_among_analytic_planes(kind: str) -> None:
  """With shared scenery and a per-world instance the floor and a plane object are intersected
  analytically beside the BVHs (`sharing.Layout.planes`): the plane loop skips the unseen plane."""

  def objects(b: rw.SceneBuilder) -> None:
    b.add_instance("sphere", size=(0.05, 0.0, 0.0), xform=_at((2.5, 2.5, 0.05)), material=_matte(b, (1.0, 1.0, 1.0)), path="pin")

  outs: dict[str, dict[str, np.ndarray]] = {}
  ids: list[int] = []
  for name, flags in (("F", FULL), ("C", UNSEEN), ("S", NO_SHADOW), ("H", HIDDEN), ("N", None)):

    def build(b: rw.SceneBuilder, flags: int | None = flags) -> None:
      stage(b, floor="plane")
      objects(b)
      if flags is not None:
        ids[:] = add_object(b, kind, flags)

    outs[name] = render(build, PATHS["refl"], per_world=rw.PerWorld(pose=["pin"]))
  # A plane faces +Z: the sun's shadow rays meet its back face, which casts no shadow.
  check_five_ways(outs, ids, mirror=kind == "sphere", shadow=kind == "sphere")


def test_unseen_object_lights_the_scene_through_gi() -> None:
  """GI rays meet an unseen object: its bounce light is F's."""
  outs, ids = five_ways("sphere", {"gi": rw.settings.GI(enabled=True)}, mirror=False)
  f, c, n = outs["F"], outs["C"], outs["N"]
  sil = np.isin(f["seg"], ids)
  np.testing.assert_array_equal(c["seg"], n["seg"])
  np.testing.assert_allclose(c["hdr"][~sil], f["hdr"][~sil], rtol=1e-5, atol=1e-6)


def pane_scene(b: rw.SceneBuilder, flags: int, front: list[str]) -> tuple[list[int], list[int]]:
  """The object behind `front` layers, thin square panes between it and the camera: "alpha" (an
  alpha-blended pane), "thin" (a thin-walled transmissive pane: straight through), "solid" (a
  solid glass slab: refracted) or "mix" (alpha-blended and transmissive). The panes are seen by
  the camera; the object has `flags`. (object ids, pane ids). A matte wall behind: the camera rays
  past the object meet nothing the object shades or reflects in."""
  stage(b, mirror=False)
  ids = add_object(b, "sphere", flags)
  c, e = np.asarray(CENTRE), np.asarray(EYE)
  panes = []
  for k, layer in enumerate(front):
    pos = c + (e - c) * (0.25 + 0.1 * k)
    blend = rw.scene.RaywarpExt(alpha_mode=AlphaMode.BLEND)
    clear = {"base_color": (1.0, 1.0, 1.0), "specular_roughness": 0.0, "transmission_weight": 1.0}
    m = {
      "alpha": rw.Material(base_color=(0.9, 0.9, 0.9), geometry_opacity=0.4, ext=blend),
      "thin": rw.Material(**clear, geometry_thin_walled=True),
      "solid": rw.Material(**clear),
      "mix": rw.Material(**clear, geometry_thin_walled=True, geometry_opacity=0.6, ext=blend),
    }[layer]
    panes.append(
      b.add_instance(
        "box",
        size=(0.45, 0.01, 0.45),
        xform=_at(tuple(pos)),
        material=b.add_material(m),
        flags=FULL | int(InstanceFlags.DOUBLE_SIDED),
        path=f"pane{k}",
      )
    )
  return ids, panes


@pytest.mark.parametrize("path", ["glass", "wavefront"])
@pytest.mark.parametrize(
  ("front", "seen"),
  [
    (["alpha"], False),
    (["alpha", "alpha"], False),
    (["thin"], True),
    (["solid"], True),
    (["alpha", "thin"], True),
    (["mix"], True),
  ],
)
def test_camera_type_through_layers(front: list[str], seen: bool, path: str, monkeypatch: pytest.MonkeyPatch) -> None:
  """Cycles' ray types: the light an alpha-blended layer lets through keeps the camera ray's type
  (the unseen object stays unseen behind it); the light a transmissive layer passes, refracted or
  straight, is transmitted light and sees it, behind any layers after it too."""
  rec = _Recorder(monkeypatch)
  changes = {**PATHS[path], "transparency.enabled": True}
  outs = {}
  panes: list[int] = []
  for name, flags in (("F", FULL), ("C", UNSEEN), ("N", HIDDEN)):

    def build(b: rw.SceneBuilder, flags: int = flags) -> None:
      panes[:] = pane_scene(b, flags, front)[1]

    mark = len(rec.paths)
    outs[name] = render(build, changes)
    paths = rec.paths[mark:]
    if "solid" in front:
      assert paths[:1] == ["wavefront"] and set(paths) == {"wavefront", "transport"}, (name, paths)
    else:
      assert set(paths) == {path}, (name, paths)
  f, c, n = outs["F"], outs["C"], outs["N"]
  through = np.isin(f["seg"], panes) & (np.abs(f["hdr"] - n["hdr"]).sum(-1) > 1e-3)
  assert through.sum() > 5, "the object shows through the panes"
  np.testing.assert_array_equal(c["seg"], n["seg"])
  np.testing.assert_array_equal(c["depth"], n["depth"])
  want = f if seen else n
  np.testing.assert_allclose(c["hdr"][through], want["hdr"][through], rtol=1e-5, atol=1e-6)


def test_pick_pixel_passes_an_unseen_object() -> None:
  """`Renderer.pick_pixel` traces camera rays: they pass an unseen object."""
  for flags, want_object in ((FULL, True), (UNSEEN, False)):
    b = rw.SceneBuilder()
    stage(b)
    ids = add_object(b, "sphere", flags)
    rs = rw.RenderSettings(gi=NO_GI, performance=rw.settings.Performance(traversal="software"))
    with rw.Renderer(rw.upload(b.build(), DEVICE), nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(RES, RES), settings=rs) as r:
      r.camera_pose.assign(look_at(EYE, CENTRE))
      hits = r.pick_pixel(RES // 2, RES // 2)
      inst = int(hits.instance_id.numpy()[0])
    assert (inst in ids) == want_object, inst


def test_optix_refuses_unseen_instances() -> None:
  """The OptiX backend does not pass unseen instances: it declines such a scene (`traversal=
  "auto"` picks the software traversal, a named "optix" raises)."""
  for flags, refused in ((FULL, False), (UNSEEN, True), (UNSEEN & ~int(InstanceFlags.VISIBLE), False)):
    b = rw.SceneBuilder()
    stage(b)
    add_object(b, "sphere", flags)
    gpu = rw.upload(b.build(), "cpu")
    assert np.any(camera_free(gpu)) == (flags == UNSEEN or flags == UNSEEN & ~int(InstanceFlags.VISIBLE))
    reason = OptixBackend.scene_reason(gpu)
    assert (reason is not None) == refused, reason
    if refused:
      assert "PRIMARY_VISIBLE" in reason


def test_per_world_visibility_hides_an_unseen_object() -> None:
  """`PerWorld(visible=...)` still shows or hides an unseen object: hidden, its shadow goes too."""
  outs = {}
  for name, flags, shown in (("C", UNSEEN, 1), ("Ch", UNSEEN, 0), ("N", HIDDEN, 1)):

    def build(b: rw.SceneBuilder, flags: int = flags) -> None:
      stage(b)
      add_object(b, "sphere", flags)

    def before(r: rw.Renderer, shown: int = shown) -> None:
      r.per_world.columns("instance.visible", "ball").assign(np.full((1, 1), shown, np.int32))

    if name == "N":
      outs[name] = render(build, PATHS["refl"])
    else:
      outs[name] = render(build, PATHS["refl"], per_world=rw.PerWorld(visible=["ball"]), before=before)
  assert np.abs(outs["C"]["hdr"] - outs["N"]["hdr"]).max() > 1e-2
  np.testing.assert_array_equal(outs["C"]["seg"], outs["N"]["seg"])
  np.testing.assert_allclose(outs["Ch"]["hdr"], outs["N"]["hdr"], rtol=1e-5, atol=1e-6)
