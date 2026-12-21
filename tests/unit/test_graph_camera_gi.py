"""Probes whose light reads the render camera through node graphs (Camera, Window coordinates at a
probe ray's hit: `core/shade/gi/camera_watch.py`, `Baked.probes`): baked again, cold, on the frame
camera 0 of a world changes in what they read, before that frame shades, on the device (eager
frames, a renderer's own replayed graphs and an explicit capture), never cached on disk.

Each re-baked frame is checked against a new renderer's first frame at the same camera: the
volume's maps, cube texels and basis bake, and the frame's image."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline import bake_keys
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.shade.gi import camera_watch
from raywarp.scene.model.shader_graph import Binding, GraphBuilder, Op, Value, enum_value

_A = rw.Material(base_color=(0.8, 0.3, 0.1), specular_weight=0.0, specular_roughness=1.0, name="a")
_B = rw.Material(base_color=(0.1, 0.4, 0.8), specular_weight=0.0, specular_roughness=1.0, name="b")
_WALL = rw.Material(base_color=(0.7, 0.7, 0.7), specular_weight=0.0, specular_roughness=1.0, name="wall")
_GLOW = rw.Material(base_color=(1.0, 1.0, 1.0), specular_roughness=1.0, emission_luminance=100.0, name="glow")

# Camera 0's poses (position, quaternion): A, and B moved off it.
_POSE_A = (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
_POSE_B = (0.3, -0.2, 1.3, 0.0, 0.0, 0.0, 1.0)

# What the floor's Mix factor reads: (input node, component).
_READS = {"camera": (Op.CAMERA, 2), "window": (Op.WINDOW, 0), "incoming": (Op.INCOMING, 2), "position": (Op.POSITION, 0)}


def _devices() -> list[str]:
  return ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]


def _math(g: GraphBuilder, op: str, *args: Value) -> Value:
  """A Math node of `op` over `args` (the unused inputs 0)."""
  pad = [g.const(0.0)] * (3 - len(args))
  return g.node(Op.MATH, [*args, *pad], sub=enum_value("math.operation", op))


def _scene(read: str) -> rw.Scene:
  """A 2 x 2 x 2 m room with a window under a constant sky, lit by an emissive ceiling panel and a
  sphere light; its floor mixes leaves a and b (b tilted, emitting) by a factor of what `read`
  names (`_READS`) at the hit."""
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
  b.add_instance("box", size=(0.3, 0.3, 0.01), xform=np.c_[np.eye(3), [0.0, 0.0, 1.98]], material=glow)
  boxes = [((-1.1, -1.1, 2.0), (1.1, 1.1, 2.1)), ((-1.1, -1.0, 0.0), (-1.0, 1.0, 2.0)), ((1.0, -1.0, 0.0), (1.1, 1.0, 2.0))]
  boxes += [((-1.1, -1.1, 0.0), (1.1, -1.0, 2.0)), ((-1.1, 1.0, 0.0), (-0.4, 1.1, 2.0)), ((0.4, 1.0, 0.0), (1.1, 1.1, 2.0))]
  boxes += [((-0.4, 1.0, 0.0), (0.4, 1.1, 0.8)), ((-0.4, 1.0, 1.6), (0.4, 1.1, 2.0))]
  for lo, hi in boxes:
    lo, hi = np.asarray(lo), np.asarray(hi)
    b.add_instance("box", size=tuple((hi - lo) / 2), xform=np.c_[np.eye(3), (lo + hi) / 2], material=wall)
  b.add_environment(rw.scene.EnvironmentLight(intensity=50.0))
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=30.0, radius=0.05, xform=np.c_[np.eye(3), [-0.4, 0.3, 1.2]]))
  return b.build()


def _renderer(
  read: str,
  device: str,
  *,
  pose: tuple[float, ...] = _POSE_A,
  fovy: float = 90.0,
  ncam: int = 1,
  update_every: int = 1,
  basis: bool = False,
) -> rw.Renderer[None]:
  """A renderer of `_scene(read)` with GI and a per-world field of view, its cameras at `pose`
  with `fovy` (camera 1, when `ncam` is 2, at A with 60 degrees), not yet rendered."""
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    gi=rw.settings.GI(
      enabled=True, spacing=0.5, max_probes=64, rays=32, bake_updates=3, update_every=update_every, basis=basis
    ),
    lighting=rw.settings.Lights(emissive_lights=False),
  ).replace(**{"reflections.enabled": False, "exposure.mode": "manual", "exposure.ev100": 0.0})
  r = rw.Renderer(
    rw.upload(_scene(read), device),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=90.0)] * ncam,
    resolution=(12, 12),
    settings=settings,
    per_world=rw.PerWorld(camera=["fovy"]),
  )
  _pose(r, pose)
  if ncam > 1:
    _pose(r, _POSE_A, cam=1)
  _fovy(r, fovy)
  if ncam > 1:
    _fovy(r, 60.0, cam=1)
  return r


def _pose(r: rw.Renderer[None], pose: tuple[float, ...], cam: int = 0) -> None:
  """Writes camera `cam`'s pose in place."""
  poses = r.camera_pose.numpy()
  poses[0, cam] = pose
  r.camera_pose.assign(poses)


def _fovy(r: rw.Renderer[None], fovy: float, cam: int = 0) -> None:
  """Writes camera `cam`'s per-world field of view in place."""
  values = r.per_world["camera.fovy"].numpy()
  values[0, cam] = fovy
  r.per_world["camera.fovy"].assign(values)


def _state(r: rw.Renderer[None]) -> dict[str, np.ndarray]:
  """The volume's maps and cube texels (`ProbeVolume.state`), with a basis its traced light and
  cube texels."""
  vol = r.debug.gi_volume
  assert vol is not None
  out = {k: np.asarray(v, np.float64) for k, v in vol.state().items() if k not in ("box", "grid")}
  if vol.basis is not None:
    work = vol.basis._work  # noqa: SLF001 (the kept bake)
    assert work is not None and vol.basis.cube.texels is not None
    out["basis_fixed"] = work.basis_fixed.numpy().astype(np.float64)
    out["basis_texels"] = vol.basis.cube.texels.numpy().astype(np.float64)
  return out


def _rebakes(r: rw.Renderer[None]) -> int:
  watch = r._baked.camera_watch  # noqa: SLF001
  assert watch is not None
  return int(watch.rebakes.numpy()[0])


def _tolerance(device: str, x: np.ndarray) -> dict[str, float]:
  """Exact on the CPU; on CUDA the order of the bake's atomic sums (half-float maps)."""
  scale = float(np.abs(x).max())
  return {"rtol": 1e-6, "atol": 0.0} if device == "cpu" else {"rtol": 5e-3, "atol": 1e-3 * scale}


def _assert_same(got: dict[str, np.ndarray], want: dict[str, np.ndarray], device: str) -> None:
  assert got.keys() == want.keys()
  for k in want:
    np.testing.assert_allclose(got[k], want[k], **_tolerance(device, want[k]), err_msg=k)


def _assert_differs(got: dict[str, np.ndarray], want: dict[str, np.ndarray], device: str) -> None:
  """Some array differs beyond the tolerance of `_assert_same` (the cameras change the probes'
  light by more than it lets through)."""
  assert any(not np.allclose(got[k], want[k], **_tolerance(device, want[k])) for k in want)


@pytest.mark.slow  # GI bakes of two renderers per case
@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(("read", "update_every", "basis"), [("camera", 1, False), ("window", 0, False), ("camera", 0, True)])
def test_probes_reading_the_camera_are_baked_again_on_the_frame_it_moves(
  device: str, read: str, update_every: int, basis: bool
) -> None:
  """A, A, B, A, A: the frames camera 0 changed hold a new renderer's first bake at that camera and
  shade with it; the others are not re-baked (with `update_every=0` too)."""
  with _renderer(read, device, pose=_POSE_B, update_every=update_every, basis=basis) as fresh:
    hdr_b = fresh.render().hdr.numpy().astype(np.float64)
    want_b = _state(fresh)
  with _renderer(read, device, update_every=update_every, basis=basis) as r:
    hdr_a = r.render().hdr.numpy().astype(np.float64)
    want_a = _state(r)
    assert bake_keys.camera_dependence(r.context()) == (camera_watch.PROJECTION if read == "window" else camera_watch.POSE)
    r.render()
    assert _rebakes(r) == 0
    _pose(r, _POSE_B)
    hdr = r.render().hdr.numpy().astype(np.float64)
    assert _rebakes(r) == 1
    got_b = _state(r)
    _assert_same(got_b, want_b, device)
    _assert_differs(got_b, want_a, device)
    np.testing.assert_allclose(hdr, hdr_b, **_tolerance(device, hdr_b))
    _pose(r, _POSE_A)
    hdr = r.render().hdr.numpy().astype(np.float64)
    assert _rebakes(r) == 2
    _assert_same(_state(r), want_a, device)
    np.testing.assert_allclose(hdr, hdr_a, **_tolerance(device, hdr_a))
    r.render()
    assert _rebakes(r) == 2


@pytest.mark.slow  # GI bakes of two or three renderers
@pytest.mark.parametrize("device", _devices())
def test_a_field_of_view_change_re_bakes_only_probes_reading_the_window(device: str) -> None:
  with _renderer("camera", device, update_every=0) as r:
    r.render()
    before = _state(r)
    _fovy(r, 60.0)
    r.render()
    assert _rebakes(r) == 0
    _assert_same(_state(r), before, device)
  with _renderer("window", device, fovy=60.0, update_every=0) as fresh:
    fresh.render()
    want = _state(fresh)
  with _renderer("window", device, update_every=0) as r:
    r.render()
    _fovy(r, 60.0)
    r.render()
    assert _rebakes(r) == 1
    _assert_same(_state(r), want, device)


@pytest.mark.slow  # GI bakes of three renderers on the CPU
def test_only_camera_0_moves_and_only_graphs_reading_it_re_bake_and_none_is_cached(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A second camera's pose and an unchanged camera 0 re-bake nothing; graphs reading only the
  hit (Position) or the ray (Incoming) watch no camera and have a disk cache key, those reading
  the camera have none."""
  monkeypatch.setattr(bake_cache, "cache_dir", lambda: tmp_path)
  keys: list[object] = []
  gi_key = bake_keys.gi_key

  def recorded(*args: object, **kw: object) -> object:
    keys.append(gi_key(*args, **kw))  # pyrefly: ignore[bad-argument-type]
    return keys[-1]

  monkeypatch.setattr(bake_keys, "gi_key", recorded)
  with _renderer("camera", "cpu", ncam=2) as r:
    r.render()
    r.render()
    _pose(r, _POSE_B, cam=1)
    _fovy(r, 45.0, cam=1)
    r.render()
    assert _rebakes(r) == 0
    _pose(r, _POSE_B)
    r.render()
    assert _rebakes(r) == 1
  assert keys == [None]
  for read in ("position", "incoming"):
    keys.clear()
    with _renderer(read, "cpu") as r:
      r.render()
      assert bake_keys.camera_dependence(r.context()) == camera_watch.NONE
      _pose(r, _POSE_B)
      r.render()
      assert r._baked.camera_watch is None  # noqa: SLF001
    assert len(keys) == 1 and keys[0] is not None


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graph capture")
def test_an_explicit_capture_re_bakes_on_the_replay_the_camera_moves() -> None:
  """A camera written in place between replays of `Renderer.capture`'s graph: the replay holds a
  new renderer's bake at that camera; a replay at an unchanged camera re-bakes nothing."""
  device = "cuda:0"
  with _renderer("window", device, pose=_POSE_B, update_every=0) as fresh:
    fresh.render()
    want_b = _state(fresh)
  with _renderer("window", device, update_every=0) as r:
    r.render()
    want_a = _state(r)
    g = r.capture()
    assert _rebakes(r) == 0
    _pose(r, _POSE_B)
    g.launch()
    assert _rebakes(r) == 1
    _assert_same(_state(r), want_b, device)
    g.launch()
    assert _rebakes(r) == 1
    _pose(r, _POSE_A)
    g.launch()
    assert _rebakes(r) == 2
    _assert_same(_state(r), want_a, device)
