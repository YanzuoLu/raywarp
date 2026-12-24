"""Unit and integration tests for `raywarp.session` (daemon, asset cache, oracle, CLI)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import raywarp as rw
from raywarp import cli
from raywarp.scene.model.mesh_update import MeshPeak
from raywarp.session.cache import SceneFingerprint, diff_fingerprints
from raywarp.session.client import RemoteGpuScene
from raywarp.session.daemon import SessionDaemon
from raywarp.session.oracle import oracle_from_arrays
from raywarp.session.protocol import socket_path


def _cube(scale: float = 0.15, dz_top: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  s = float(scale)
  verts = np.array(
    [
      [-s, -s, -s],
      [s, -s, -s],
      [s, s, -s],
      [-s, s, -s],
      [-s, -s, s + dz_top],
      [s, -s, s],
      [s, s, s],
      [-s, s, s],
    ],
    dtype=np.float32,
  )
  tris = np.array(
    [
      [0, 2, 1],
      [0, 3, 2],
      [4, 5, 6],
      [4, 6, 7],
      [0, 1, 5],
      [0, 5, 4],
      [2, 3, 7],
      [2, 7, 6],
      [1, 2, 6],
      [1, 6, 5],
      [3, 0, 4],
      [3, 4, 7],
    ],
    dtype=np.int32,
  )
  uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
  return verts, tris, uvs


def _tex(idx: int, salt: int = 0, size: int = 16) -> np.ndarray:
  img = np.empty((size, size, 4), dtype=np.uint8)
  yy, xx = np.mgrid[0:size, 0:size]
  img[..., 0] = (xx * 7 + idx * 23 + salt * 41) & 255
  img[..., 1] = (yy * 11 + idx * 19 + salt * 37) & 255
  img[..., 2] = ((xx ^ yy) * 5 + idx * 13 + salt * 29) & 255
  img[..., 3] = 255
  return img


def _textured_scene(
  n_objects: int = 8,
  *,
  obj0_dx: float = 0.0,
  obj0_visible: bool = True,
  mat0_color: tuple[float, float, float] = (0.8, 0.25, 0.2),
  mat0_roughness: float = 0.4,
  light0_intensity: float = 2000.0,
  extra_lights: int = 0,
  edit_mesh0: float = 0.0,
  edit_tex0: int = 0,
) -> rw.Scene:
  b = rw.SceneBuilder()
  floor_mat = b.add_material(rw.Material(base_color=(0.5, 0.52, 0.55), specular_roughness=0.8, name="floor"))
  b.add_instance("box", size=(3.0, 3.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=floor_mat, path="/World/Floor")

  for i in range(n_objects):
    x = (i - (n_objects - 1) * 0.5) * 0.45 + (obj0_dx if i == 0 else 0.0)
    tid = b.add_texture(_tex(i, salt=edit_tex0 if i == 0 else 0))
    mat = b.add_material(
      rw.Material(
        base_color=mat0_color if i == 0 else (0.7, 0.7, 0.7),
        specular_roughness=mat0_roughness if i == 0 else 0.45,
        textures=((rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(tid)),),
        name=f"mat_{i}",
      )
    )
    verts, tris, uvs = _cube(scale=0.14 + 0.002 * i, dz_top=edit_mesh0 if i == 0 else 0.0)
    mid = b.add_mesh(verts, tris, uvs=uvs)
    flags = rw.scene.InstanceFlags.VISIBLE | rw.scene.InstanceFlags.CAST_SHADOW
    if i == 0 and not obj0_visible:
      flags = rw.scene.InstanceFlags.CAST_SHADOW
    b.add_instance(
      "mesh",
      mesh=mid,
      xform=np.c_[np.eye(3), [x, 0.0, 0.16]],
      material=mat,
      flags=flags,
      path=f"/World/Obj_{i:02d}",
    )

  lx0 = np.c_[np.eye(3, dtype=np.float32), np.array([1.2, -1.8, 2.6], dtype=np.float32)]
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=light0_intensity, radius=0.15, xform=lx0))
  for k in range(extra_lights):
    lx = np.c_[np.eye(3, dtype=np.float32), np.array([-1.2 + 0.4 * k, -1.5, 2.2], dtype=np.float32)]
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=1800.0, radius=0.1, xform=lx))
  return b.build().with_lighting(rw.Lighting(envmap=np.full((8, 16, 3), 0.18, np.float32)))


def _cam_pose(x: float = 0.0, y: float = -3.0, z: float = 1.4) -> np.ndarray:
  return np.array([[[x, y, z, 0.46, 0.0, 0.0, 0.888]]], dtype=np.float32)


def _fast_settings() -> rw.RenderSettings:
  return (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(**{"gi.enabled": False, "outputs": rw.Outputs.of("rgb", "depth", "seg", "hdr")})
  )


@pytest.fixture
def live_session(tmp_path: Path) -> Iterator[str]:
  sock_str = str(tmp_path / "test_session.sock")
  daemon = SessionDaemon(device="cpu", spare_lights=4)
  thread = threading.Thread(target=daemon.serve, args=(socket_path(sock_str),), daemon=True)
  thread.start()
  deadline = time.monotonic() + 10.0
  while not socket_path(sock_str).exists() and time.monotonic() < deadline:
    time.sleep(0.01)
  assert socket_path(sock_str).exists()
  try:
    yield sock_str
  finally:
    try:
      rw.session.stop(sock_str)
    except (ConnectionError, OSError, EOFError):
      pass
    thread.join(timeout=5.0)
    assert not daemon.cache.gpu_textures and not daemon.cache.gpu_blases


def test_fingerprint_and_diff_classification() -> None:
  base = _textured_scene(6)
  fp0 = SceneFingerprint.of(base)

  d_same = diff_fingerprints(fp0, SceneFingerprint.of(_textured_scene(6)), light_capacity=5)
  assert d_same.reuse == "reused"

  d_pose = diff_fingerprints(fp0, SceneFingerprint.of(_textured_scene(6, obj0_dx=0.3)), light_capacity=5)
  assert d_pose.reuse == "updated" and d_pose.poses_changed and not d_pose.materials_changed

  d_vis = diff_fingerprints(fp0, SceneFingerprint.of(_textured_scene(6, obj0_visible=False)), light_capacity=5)
  assert d_vis.reuse == "updated" and d_vis.visible_changed

  d_mat = diff_fingerprints(
    fp0, SceneFingerprint.of(_textured_scene(6, mat0_color=(0.1, 0.9, 0.2), mat0_roughness=0.1)), light_capacity=5
  )
  assert d_mat.reuse == "updated" and d_mat.materials_changed

  d_light = diff_fingerprints(fp0, SceneFingerprint.of(_textured_scene(6, light0_intensity=5000.0)), light_capacity=5)
  assert d_light.reuse == "relit" and d_light.lights_changed

  d_spare = diff_fingerprints(fp0, SceneFingerprint.of(_textured_scene(6, extra_lights=2)), light_capacity=5)
  assert d_spare.reuse == "relit" and d_spare.lights_changed

  d_over = diff_fingerprints(fp0, SceneFingerprint.of(_textured_scene(6, extra_lights=5)), light_capacity=5)
  assert d_over.reuse == "rebuilt" and d_over.reason == "light_capacity"

  d_mesh = diff_fingerprints(fp0, SceneFingerprint.of(_textured_scene(6, edit_mesh0=0.08)), light_capacity=5)
  assert d_mesh.reuse == "rebuilt" and d_mesh.reused_meshes == 5 and d_mesh.changed_meshes == 1

  d_tex = diff_fingerprints(fp0, SceneFingerprint.of(_textured_scene(6, edit_tex0=1)), light_capacity=5)
  assert d_tex.reuse == "rebuilt" and d_tex.reused_textures == 6 and d_tex.changed_textures == 1


def test_daemon_six_iterative_scenarios_and_asset_cache(live_session: str, tmp_path: Path) -> None:
  settings = _fast_settings()
  res = (64, 48)
  with rw.session.connect(live_session) as s:
    # 0. Initial build (8 textured meshes)
    r0 = s.render(
      _textured_scene(8), fovy=50.0, resolution=res, settings=settings, camera_pose=_cam_pose(0.0), return_outputs=["rgb"], oracle=True
    )
    assert r0["reuse"] == "rebuilt"
    assert r0["cache_stats"]["texture_misses"] == 8 and r0["cache_stats"]["blas_misses"] == 8
    rgb0 = r0["outputs"]["rgb"]
    assert r0["oracle"] is not None and r0["oracle"]["ok"] is True

    # 1. Camera orbit -> reused (0 upload, 0 relight, 0 rebuild)
    r1 = s.render(
      _textured_scene(8), fovy=50.0, resolution=res, settings=settings, camera_pose=_cam_pose(0.5), return_outputs=["rgb"]
    )
    assert r1["reuse"] == "reused"
    assert not np.array_equal(r1["outputs"]["rgb"], rgb0)

    # 2. Light tweak -> relit (in-place)
    r2 = s.render(
      _textured_scene(8, light0_intensity=9000.0),
      fovy=50.0,
      resolution=res,
      settings=settings,
      camera_pose=_cam_pose(0.5),
      return_outputs=["rgb"],
    )
    assert r2["reuse"] == "relit"
    assert float(r2["outputs"]["rgb"][..., :3].mean()) > float(r1["outputs"]["rgb"][..., :3].mean())

    # 3. Material edit -> updated (in-place)
    r3 = s.render(
      _textured_scene(8, light0_intensity=9000.0, mat0_color=(0.05, 0.95, 0.1), mat0_roughness=0.1),
      fovy=50.0,
      resolution=res,
      settings=settings,
      camera_pose=_cam_pose(0.5),
      return_outputs=["rgb"],
    )
    assert r3["reuse"] == "updated"

    # 4. Move 1 of 8 objects -> updated (in-place)
    r4 = s.render(
      _textured_scene(8, light0_intensity=9000.0, mat0_color=(0.05, 0.95, 0.1), mat0_roughness=0.1, obj0_dx=0.35),
      fovy=50.0,
      resolution=res,
      settings=settings,
      camera_pose=_cam_pose(0.5),
      return_outputs=["rgb"],
    )
    assert r4["reuse"] == "updated"
    assert not np.array_equal(r4["outputs"]["rgb"], r3["outputs"]["rgb"])

    # 5. Add new light into pre-allocated spare slot -> relit (0 rebuild!)
    r5 = s.render(
      _textured_scene(
        8, light0_intensity=9000.0, mat0_color=(0.05, 0.95, 0.1), mat0_roughness=0.1, obj0_dx=0.35, extra_lights=1
      ),
      fovy=50.0,
      resolution=res,
      settings=settings,
      camera_pose=_cam_pose(0.5),
      return_outputs=["rgb"],
    )
    assert r5["reuse"] == "relit"
    assert float(r5["outputs"]["rgb"][..., :3].mean()) > float(r4["outputs"]["rgb"][..., :3].mean())

    # 6. Edit 1 mesh + 1 texture out of 8 -> rebuilt with 7/8 GPU BLAS hits & 7/8 GPU texture hits!
    out_jpg = tmp_path / "edited.jpg"
    r6 = s.render(
      _textured_scene(
        8,
        light0_intensity=9000.0,
        mat0_color=(0.05, 0.95, 0.1),
        mat0_roughness=0.1,
        obj0_dx=0.35,
        extra_lights=1,
        edit_mesh0=0.08,
        edit_tex0=1,
      ),
      fovy=50.0,
      resolution=res,
      settings=settings,
      camera_pose=_cam_pose(0.5),
      out=out_jpg,
      oracle=True,
    )
    assert r6["reuse"] == "rebuilt"
    assert r6["cache_stats"]["texture_hits"] == 7 and r6["cache_stats"]["texture_misses"] == 1
    assert r6["cache_stats"]["blas_hits"] == 7 and r6["cache_stats"]["blas_misses"] == 1
    assert out_jpg.is_file() and out_jpg.stat().st_size > 100

    # .rayw path sync + mtime/size cache hit + incremental in-place reload
    rayw_path = tmp_path / "scene.rayw"
    _textured_scene(4).save(rayw_path)
    rp0 = s.render(rayw_path, fovy=50.0, resolution=res, settings=settings, camera_pose=_cam_pose(0.0))
    assert rp0["sync"]["file_cache_hit"] is False
    rp1 = s.render(rayw_path, fovy=50.0, resolution=res, settings=settings, camera_pose=_cam_pose(0.2))
    assert rp1["sync"]["file_cache_hit"] is True and rp1["reuse"] == "reused"


def test_transparent_sdk_keeps_writable_mesh_budget_options_local(monkeypatch: pytest.MonkeyPatch) -> None:
  from raywarp.core.pipeline import renderer as local_renderer  # noqa: PLC0415

  monkeypatch.setattr(local_renderer, "Renderer", lambda scene, **kwargs: kwargs)
  local = object()
  peak = MeshPeak(4, 2, 6, 0, 0, 0)
  got = rw.Renderer(local, resolution=(8, 6), dynamic_mesh_budget_bytes=0, dynamic_mesh_peak=peak)
  assert got["dynamic_mesh_budget_bytes"] == 0 and got["dynamic_mesh_peak"] is peak
  defaults = rw.Renderer(local, resolution=(8, 6))
  assert "dynamic_mesh_budget_bytes" not in defaults and "dynamic_mesh_peak" not in defaults
  with pytest.raises(TypeError, match="unexpected keyword argument 'unknown'"):
    rw.Renderer(local, resolution=(8, 6), unknown=0)

  # Unsupported options are rejected before connecting to a session, even with explicit None.
  remote = RemoteGpuScene(Path("unused.rayw"), "unused")
  for key, value in (("dynamic_mesh_budget_bytes", 0), ("dynamic_mesh_peak", peak)):
    for given in (value, None):
      with pytest.raises(TypeError, match=rf"remote Renderer does not support {key}"):
        rw.Renderer(remote, resolution=(8, 6), **{key: given})


def test_transparent_sdk_use_queries_and_warp_free_subprocess(live_session: str, tmp_path: Path) -> None:
  settings = _fast_settings()
  sc = _textured_scene(4)
  with rw.session.use(live_session):
    gpu = rw.upload(sc, "cpu")
    with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(64, 48), settings=settings) as r:
      r.camera_pose.assign(_cam_pose())
      r.render()
      assert r.outputs.rgb is not None and r.outputs.rgb.shape == (1, 1, 48, 64, 4)
      ora = rw.oracle(r)
      assert ora["ok"] is True and ora["nan_count"] == 0 and len(ora["top_objects"]) >= 1
      assert len(json.dumps(ora)) < 750
      pick = r.pick_pixel(32, 24)
      assert pick.hit[0]
      probe = r.probe_rays([[0.0, -3.0, 1.4]], [[0.0, 1.0, -0.45]])
      assert probe.hit[0]
      boxes = r.bounding_boxes()
      assert len(boxes.object_ids) >= 1

  # Verify a fresh short-lived standard Raywarp script with RAYWARP_SESSION never imports Warp!
  script = tmp_path / "client_script.py"
  out_png = tmp_path / "out.png"
  script.write_text(
    f"""
import json, sys
import numpy as np
import raywarp as rw

b = rw.SceneBuilder()
m = b.add_material(rw.Material(base_color=(0.7, 0.2, 0.1), specular_roughness=0.4))
b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=m, path="/World/Floor")
b.add_instance("sphere", size=(0.35, 0.35, 0.35), xform=np.c_[np.eye(3), [0.0, 0.0, 0.35]], material=m, path="/World/Ball")
lx = np.c_[np.eye(3, dtype=np.float32), np.array([1.0, -1.5, 2.5], dtype=np.float32)]
b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=2500.0, radius=0.15, xform=lx))
sc = b.build()
settings = rw.RenderSettings().replace(rw.FAST).replace(**{{"gi.enabled": False, "outputs": rw.Outputs.of("rgb", "depth", "seg", "hdr")}})
gpu = rw.upload(sc)
with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(48, 48), settings=settings) as r:
    r.camera_pose.assign(np.array([[[0.0, -2.2, 1.0, 0.48, 0.0, 0.0, 0.877]]], np.float32))
    rec = r.save({str(out_png)!r}, oracle=True)
print(json.dumps({{"warp_loaded": "warp" in sys.modules, "reuse": rec["reuse"], "oracle_ok": rec["oracle"]["ok"]}}))
"""
  )
  env = {**os.environ, "RAYWARP_SESSION": live_session, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
  out = subprocess.check_output([sys.executable, str(script)], env=env, text=True)
  data = json.loads(out.strip().splitlines()[-1])
  assert data["warp_loaded"] is False
  assert data["oracle_ok"] is True
  assert out_png.is_file() and out_png.stat().st_size > 100


def test_oracle_warnings_and_occluder_detection() -> None:
  # Synthetic NaN, clipping, and crushed black detection
  rgb = np.full((16, 16, 4), 255, dtype=np.uint8)
  hdr = np.ones((16, 16, 3), dtype=np.float32)
  hdr[0, 0, 0] = np.nan
  depth = np.full((16, 16), 0.02, dtype=np.float32)
  seg = np.zeros((16, 16), dtype=np.int32)
  rep = oracle_from_arrays(rgb=rgb, hdr=hdr, depth=depth, seg=seg, instance_names=["/World/Wall"])
  assert rep["ok"] is False
  assert rep["nan_count"] == 1
  assert rep["clip_pct"] == 100.0
  assert rep["cam_clear"] == 0.02
  assert {"nan", "clipped", "cam_blocked"} <= set(rep["warnings"])

  # Real local Renderer occluder detection: foreground wall hides background target sphere
  b = rw.SceneBuilder()
  m_wall = b.add_material(rw.Material(base_color=(0.3, 0.3, 0.8)))
  m_ball = b.add_material(rw.Material(base_color=(0.9, 0.2, 0.1)))
  b.add_instance("box", size=(2.0, 0.05, 2.0), xform=np.c_[np.eye(3), [0.0, -0.5, 0.5]], material=m_wall, path="/World/Wall")
  b.add_instance("sphere", size=(0.3, 0.3, 0.3), xform=np.c_[np.eye(3), [0.0, 1.0, 0.5]], material=m_ball, path="/World/Target")
  lx = np.c_[np.eye(3, dtype=np.float32), np.array([0.0, -2.5, 2.0], dtype=np.float32)]
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=2500.0, radius=0.15, xform=lx))
  gpu = rw.upload(b.build(), "cpu")
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(32, 32), settings=_fast_settings()) as r:
    r.camera_pose.assign(np.array([[[0.0, -2.5, 0.5, 0.7071, 0.0, 0.0, 0.7071]]], np.float32))
    r.render()
    ora = rw.oracle(r, target_object="/World/Target")
    assert ora["ok"] is False
    assert "target_occluded" in ora["warnings"]
    assert ora["occluder"] is not None
    assert ora["occluder"]["blocked_by"] == "/World/Wall"


def test_cli_session_parser_and_lifecycle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
  p = cli.parser()
  a_start = p.parse_args(["session", "start", "--name", "demo", "--device", "cpu", "--spare-lights", "4"])
  assert a_start.name == "demo" and a_start.device == "cpu" and a_start.spare_lights == 4
  assert p.parse_args(["session", "status", "--name", "demo", "--json"]).json is True
  assert p.parse_args(["session", "stop", "--name", "demo"]).name == "demo"
  with pytest.raises(SystemExit):
    cli.main(["session", "start", "--spare-lights", "-1"])

  # Real detached daemon lifecycle via CLI
  sock = str(tmp_path / "cli_sess.sock")
  assert cli.main(["session", "status", "--name", sock, "--json"]) == 1
  status_down = json.loads(capsys.readouterr().out)
  assert status_down["running"] is False

  try:
    assert cli.main(["session", "start", "--name", sock, "--device", "cpu", "--spare-lights", "2"]) == 0
    assert "started" in capsys.readouterr().out
    assert cli.main(["session", "status", "--name", sock, "--json"]) == 0
    status_up = json.loads(capsys.readouterr().out)
    assert status_up["running"] is True and status_up["device"] == "cpu" and status_up["spare_lights"] == 2
  finally:
    assert cli.main(["session", "stop", "--name", sock]) == 0
    capsys.readouterr()
  assert not Path(sock).exists()
