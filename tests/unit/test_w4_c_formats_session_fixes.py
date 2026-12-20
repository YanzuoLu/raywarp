"""Fast CPU regression tests for Wave-4 Lane C (formats, session daemon, oracle, rayw hygiene)."""

from __future__ import annotations

import asyncio
import importlib
import json
import math
import socket
import struct
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import raywarp as rw
from raywarp.formats import blend
from raywarp.scene.model import rayw
from raywarp.session import client as session_client
from raywarp.session.cache import SessionAssetCache
from raywarp.session.daemon import SessionDaemon, _load_scene_file, _save_image_fast
from raywarp.session.oracle import oracle_from_arrays
from raywarp.session.protocol import (
  MAX_BLOBS,
  MAX_HEADER_BYTES,
  recv_frame,
  send_frame,
  socket_path,
)


def _fast_cpu_settings(**output_overrides: object) -> rw.RenderSettings:
  return (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(**{"gi.enabled": False, "outputs": rw.Outputs(**output_overrides)})  # type: ignore[arg-type]
  )


# ----------------------------------------------------------------------------------------------
# P1-7: Oracle mounted-camera origin (`_rig.pos`), planar RGB, and `OUT_HDR_SQRT`
# ----------------------------------------------------------------------------------------------


def test_oracle_mounted_camera_occluder_uses_rig_pos() -> None:
  """Mounted camera sits at (0, -3, 0.5) while `camera_pose` remains at origin (0, 0, 0).

  Wall at y=-1 blocks Target at y=+1 from the mounted camera, whereas a ray from (0, 0, 0) to
  (0, 1, 0.5) would miss the wall completely.
  """
  b = rw.SceneBuilder()
  m_wall = b.add_material(rw.Material(base_color=(0.3, 0.3, 0.8)))
  m_ball = b.add_material(rw.Material(base_color=(0.9, 0.2, 0.1)))
  b.add_instance("box", size=(2.0, 0.05, 2.0), xform=np.c_[np.eye(3), [0.0, -1.0, 0.5]], material=m_wall, path="/World/Wall")
  b.add_instance("sphere", size=(0.3, 0.3, 0.3), xform=np.c_[np.eye(3), [0.0, 1.0, 0.5]], material=m_ball, path="/World/Target")
  lx = np.c_[np.eye(3, dtype=np.float32), np.array([0.0, -2.5, 2.0], dtype=np.float32)]
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=2500.0, radius=0.15, xform=lx))

  # Camera looks down local -Z with +Y up -> rotate +90 deg around X to look along +Y with +Z up.
  cam_xform = np.array(
    [
      [1.0, 0.0, 0.0, 0.0],
      [0.0, 0.0, -1.0, -3.0],
      [0.0, 1.0, 0.0, 0.5],
    ],
    dtype=np.float32,
  )
  b.add_camera("MountedCam", rw.scene.Camera(xform=cam_xform, focal_length=35.0, horizontal_aperture=36.0, vertical_aperture=24.0))

  gpu = rw.upload(b.build(), "cpu")
  settings = rw.RenderSettings().replace(rw.FAST).replace(**{"gi.enabled": False, "outputs": rw.Outputs.of("rgb", "depth", "seg")})
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(mount="MountedCam")], resolution=(32, 32), settings=settings) as r:
    # Deliberately leave `r.camera_pose` untouched at identity (0, 0, 0).
    r.render()
    ora = rw.oracle(r, target_object="/World/Target")
    assert ora["ok"] is False
    assert "target_occluded" in ora["warnings"]
    assert ora["occluder"] is not None
    assert ora["occluder"]["blocked_by"] == "/World/Wall"
    assert ora["occluder"]["occluder_depth"] is not None
    assert 1.5 < ora["occluder"]["occluder_depth"] < 2.5


def test_oracle_handles_hdr_sqrt_and_planar_rgb() -> None:
  # Direct sqrt-encoded float16 HDR array: sqrt(4.0) = 2.0 -> linear luminance = 4.0.
  hdr_sqrt = np.full((8, 8, 3), 2.0, dtype=np.float16)
  rep = oracle_from_arrays(hdr=hdr_sqrt, hdr_sqrt=True)
  assert rep["nan_count"] == 0
  assert rep["Y_p50"] == pytest.approx(4.0, rel=1e-2)

  # NaN inside sqrt-encoded HDR is still counted cleanly.
  hdr_nan = hdr_sqrt.copy()
  hdr_nan[0, 0, 0] = np.nan
  rep_nan = oracle_from_arrays(hdr=hdr_nan, hdr_sqrt=True)
  assert rep_nan["nan_count"] == 1
  assert "nan" in rep_nan["warnings"]

  # Real Renderer with planar CHW float16 RGB + FloatOutput(dtype="float16", sqrt=True).
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.7, 0.5, 0.3)))
  b.add_instance("box", size=(2.0, 2.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]], material=m, path="/Floor")
  lx = np.c_[np.eye(3, dtype=np.float32), np.array([0.0, -2.0, 2.5], dtype=np.float32)]
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=2500.0, radius=0.15, xform=lx))
  gpu = rw.upload(b.build(), "cpu")
  from raywarp.settings.outputs import internal_sqrt_hdr

  settings = _fast_cpu_settings(
    rgb=rw.settings.ColorOutput(channels=3, planar=True, dtype="float16"),
    hdr=internal_sqrt_hdr(),
    depth=rw.settings.DepthOutput(),
    seg=rw.settings.IdOutput(),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(32, 24), settings=settings) as r:
    r.camera_pose.assign(np.array([[[0.0, -2.0, 1.5, 0.45, 0.0, 0.0, 0.893]]], np.float32))
    r.render()
    ora = rw.oracle(r)
    assert ora["nan_count"] == 0
    assert math.isfinite(ora["Y_p50"])
    assert len(ora["top_objects"]) >= 1


# ----------------------------------------------------------------------------------------------
# P1-8 & P1-9: Daemon planar CHW save, `.blend` dispatch, protocol bounds, timeouts, sync_path
# ----------------------------------------------------------------------------------------------


def test_save_image_fast_handles_planar_chw_uint8_and_float16(tmp_path: Path) -> None:
  h, w = 20, 32
  expected = np.zeros((h, w, 3), dtype=np.uint8)
  expected[:, :, 0] = np.linspace(10, 240, w, dtype=np.uint8)[None, :]
  expected[:, :, 1] = np.linspace(20, 200, h, dtype=np.uint8)[:, None]
  expected[:, :, 2] = 123

  chw_u8 = np.transpose(expected, (2, 0, 1))  # (3, H, W)
  variants: list[tuple[str, np.ndarray, bool | None]] = [
    ("3d_u8.png", chw_u8, None),
    ("4d_warp_u8.png", chw_u8[None, ...], True),  # (nworld*ncam, 3, H, W)
    ("5d_torch_u8.png", chw_u8[None, None, ...], None),  # (1, 1, 3, H, W)
    ("4d_warp_f16.png", (chw_u8.astype(np.float32) / 255.0).astype(np.float16)[None, ...], True),
    ("3d_f32.png", chw_u8.astype(np.float32) / 255.0, None),
  ]
  for name, arr, planar in variants:
    out_path = tmp_path / name
    _save_image_fast(arr, out_path, quality=95, planar=planar)
    loaded = np.asarray(Image.open(out_path))
    assert loaded.shape == (h, w, 3), f"wrong shape for {name}: {loaded.shape}"
    np.testing.assert_allclose(loaded, expected, atol=1, err_msg=f"pixel mismatch for {name}")


def test_load_scene_file_dispatches_blend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  fake_blend = tmp_path / "room.blend"
  fake_blend.write_bytes(b"BLENDER")
  b = rw.SceneBuilder()
  b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  expected_scene = b.build()
  called: list[tuple[Path, object]] = []

  def fake_load(path: Path, *, cache: object = True) -> rw.Scene:
    called.append((Path(path), cache))
    return expected_scene

  monkeypatch.setattr(blend, "load", fake_load)
  got = _load_scene_file(fake_blend)
  assert got is expected_scene
  assert called == [(fake_blend, True)]


def test_protocol_recv_frame_enforces_strict_bounds() -> None:
  def _send_raw_and_recv(raw: bytes, **kwargs: int) -> tuple[dict[str, object], list[bytearray]]:
    s_client, s_server = socket.socketpair()
    try:
      s_client.sendall(raw)
      s_client.shutdown(socket.SHUT_WR)
      return recv_frame(s_server, **kwargs)
    finally:
      s_client.close()
      s_server.close()

  # Zero header length rejected.
  with pytest.raises(ValueError, match="header length"):
    _send_raw_and_recv(struct.pack(">II", 0, 0))

  # Oversized header (> 16 MiB) rejected BEFORE reading payload.
  with pytest.raises(ValueError, match="header length"):
    _send_raw_and_recv(struct.pack(">II", MAX_HEADER_BYTES + 1, 0))

  # Too many blobs (> 1024) rejected BEFORE reading payload.
  with pytest.raises(ValueError, match="blob count"):
    _send_raw_and_recv(struct.pack(">II", 2, MAX_BLOBS + 1))

  # Oversized single blob rejected BEFORE allocating buffer.
  hdr = b'{"op":"put_blobs"}'
  with pytest.raises(ValueError, match="blob length"):
    _send_raw_and_recv(struct.pack(">II", len(hdr), 1) + hdr + struct.pack(">Q", 1025), max_blob_bytes=1024)

  # Cumulative total frame size across multiple blobs rejected.
  with pytest.raises(ValueError, match="total size"):
    _send_raw_and_recv(
      struct.pack(">II", len(hdr), 2) + hdr + struct.pack(">Q", 60) + b"x" * 60 + struct.pack(">Q", 60),
      max_blob_bytes=100,
      max_frame_bytes=100,
    )

  # Valid frame still round-trips cleanly.
  s_c, s_s = socket.socketpair()
  try:
    send_frame(s_c, {"op": "ping"}, [b"abc", b"defg"])
    h, blobs = recv_frame(s_s)
    assert h == {"op": "ping"}
    assert [bytes(b) for b in blobs] == [b"abc", b"defg"]
  finally:
    s_c.close()
    s_s.close()


def test_daemon_live_planar_chw_render_save_and_gpu_lru_budget(tmp_path: Path) -> None:
  """End-to-end daemon render with planar CHW RGB output saved to PNG + tight GPU LRU eviction."""
  daemon = SessionDaemon(device="cpu", spare_lights=0, max_host_bytes=64 * 1024, max_gpu_bytes=6000)
  try:
    settings = _fast_cpu_settings(rgb=rw.settings.ColorOutput(channels=3, planar=True, dtype="uint8"))
    yy, xx = np.mgrid[0:32, 0:32]
    cam_pose = np.array([[[0.0, -2.0, 1.5, 0.45, 0.0, 0.0, 0.893]]], dtype=np.float32)
    for step in range(3):
      b = rw.SceneBuilder()
      tex = np.empty((32, 32, 4), dtype=np.uint8)
      tex[..., 0] = ((xx * 7 + step * 53) & 255).astype(np.uint8)
      tex[..., 1] = ((yy * 7 + step * 37) & 255).astype(np.uint8)
      tex[..., 2] = 180
      tex[..., 3] = 255
      tid = b.add_texture(tex)
      mat = b.add_material(rw.Material(base_color=(1.0, 1.0, 1.0), textures=((rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(tid)),)))
      b.add_instance("box", size=(2.0, 2.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]], material=mat, path="/Floor")
      lx = np.c_[np.eye(3, dtype=np.float32), np.array([0.0, -2.0, 2.5], dtype=np.float32)]
      b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=2500.0, radius=0.15, xform=lx))
      sc = b.build()
      daemon._stage_scene(sc)
      out_png = tmp_path / f"planar_{step}.png"
      blobs: list[bytes | memoryview] = []
      pose_desc = {
        "shape": list(cam_pose.shape),
        "dtype": cam_pose.dtype.str,
        "blob": 0,
      }
      blobs.append(cam_pose.tobytes())
      resp, _ = daemon.dispatch(
        {
          "op": "render",
          "cameras": [{"fovy": 50.0}],
          "resolution": [32, 24],
          "settings": session_client._serialize_settings(settings),
          "camera_pose": pose_desc,
          "out": str(out_png),
        },
        [bytearray(blobs[0])],
      )
      assert resp["ok"] is True
      img = np.asarray(Image.open(out_png))
      assert img.shape == (24, 32, 3)

    # Tight `max_gpu_bytes` must evict previous scenes' unreferenced textures instead of leaking.
    assert len(daemon.cache.gpu_textures) == 1
    assert daemon.cache.summary()["gpu_evictions"] >= 2
  finally:
    daemon.close()


def test_daemon_survives_stalled_and_corrupt_clients(tmp_path: Path) -> None:
  sock_str = str(tmp_path / "resilient.sock")
  daemon = SessionDaemon(device="cpu", spare_lights=1, client_timeout=0.15)
  thread = threading.Thread(target=daemon.serve, args=(socket_path(sock_str),), daemon=True)
  thread.start()
  deadline = time.monotonic() + 5.0
  while not socket_path(sock_str).exists() and time.monotonic() < deadline:
    time.sleep(0.01)
  try:
    # 1. Stalled client sends 4 partial bytes and stops: daemon must time it out cleanly!
    stalled = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stalled.connect(str(socket_path(sock_str)))
    stalled.sendall(b"\x00\x00\x00\x10")
    try:
      with rw.session.connect(sock_str, timeout=3.0) as client:
        st = client.status()
        assert st["ok"] is True
    finally:
      stalled.close()

    # 2. Corrupt client sends bogus 32 MiB header prefix: daemon must drop it without crashing!
    corrupt = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    corrupt.connect(str(socket_path(sock_str)))
    corrupt.sendall(struct.pack(">II", 32 << 20, 0))
    corrupt.close()

    with rw.session.connect(sock_str, timeout=3.0) as client:
      assert client.status()["ok"] is True
  finally:
    try:
      rw.session.stop(sock_str)
    except (ConnectionError, OSError, EOFError):
      pass
    thread.join(timeout=5.0)


def test_daemon_sync_path_tracks_sidecar_dependencies_and_force(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  root_file = tmp_path / "scene.blend"
  sidecar_tex = tmp_path / "albedo.png"
  root_file.write_bytes(b"root-v1")
  sidecar_tex.write_bytes(b"tex-v1")
  load_count = 0

  def fake_load(path: Path) -> rw.Scene:
    nonlocal load_count
    load_count += 1
    b = rw.SceneBuilder()
    b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
    sc = b.build()
    key = rayw.CacheKey(adapter="blend", source=str(path), options={}, code="v1")
    rayw.record(sc.meta, key, [str(path), str(sidecar_tex)])
    return sc

  monkeypatch.setattr("raywarp.session.daemon._load_scene_file", fake_load)
  daemon = SessionDaemon(device="cpu", spare_lights=0)
  try:
    r0, _ = daemon.dispatch({"op": "sync_path", "path": str(root_file)}, [])
    assert r0["ok"] is True and r0["file_cache_hit"] is False and load_count == 1

    # Unchanged root + sidecar -> cache hit.
    r1, _ = daemon.dispatch({"op": "sync_path", "path": str(root_file)}, [])
    assert r1["ok"] is True and r1["file_cache_hit"] is True and load_count == 1

    # Mutate ONLY the external sidecar file (root file mtime & size untouched!) -> MUST reload!
    sidecar_tex.write_bytes(b"tex-v2-changed-size")
    r2, _ = daemon.dispatch({"op": "sync_path", "path": str(root_file)}, [])
    assert r2["ok"] is True and r2["file_cache_hit"] is False and load_count == 2

    # Explicit `force=True` bypasses cache even when nothing changed.
    r3, _ = daemon.dispatch({"op": "sync_path", "path": str(root_file), "force": True}, [])
    assert r3["ok"] is True and r3["file_cache_hit"] is False and load_count == 3
  finally:
    daemon.close()


# ----------------------------------------------------------------------------------------------
# P1-10: Byte-budgeted LRU eviction on `SessionAssetCache` (host + GPU)
# ----------------------------------------------------------------------------------------------


def test_session_asset_cache_byte_budgeted_lru_eviction() -> None:
  cache = SessionAssetCache(max_host_bytes=2000, max_gpu_bytes=2000)

  # Host blobs: 3 x 900 bytes = 2700 > 2000 budget.
  b0 = {"a": np.zeros(900, dtype=np.uint8)}
  b1 = {"a": np.zeros(900, dtype=np.uint8)}
  b2 = {"a": np.zeros(900, dtype=np.uint8)}
  cache.mesh_blobs[b"k0"] = b0
  cache.mesh_blobs[b"k1"] = b1
  # Touch k0 so k1 becomes the oldest LRU entry.
  _ = cache.mesh_blobs[b"k0"]
  cache.image_blobs[b"k2"] = b2
  assert cache.host_bytes <= 2000
  assert b"k0" in cache.mesh_blobs and b"k2" in cache.image_blobs
  assert b"k1" not in cache.mesh_blobs
  assert cache.summary()["host_evictions"] >= 1

  # Pinned live-scene entries are protected, then evicted once unpinned by a scene switch.
  cache.pin_host([b"k0"], [b"k2"])
  cache.put_host_mesh(b"k3", {"a": np.zeros(900, dtype=np.uint8)})
  # All 3 are pinned (k0, k2 from live scene, k3 in-flight) -> none dropped mid-sync.
  assert len(cache.mesh_blobs) + len(cache.image_blobs) == 3
  # Scene finishes staging with only k3 -> k0 & k2 become unpinned and are evicted under budget!
  evicted = cache.pin_host([b"k3"], [])
  assert evicted >= 1
  assert cache.host_bytes <= 2000
  assert b"k3" in cache.mesh_blobs

  # GPU textures & BLASes share `max_gpu_bytes` with global LRU ordering.
  class _FakeTex:
    def __init__(self, nbytes: int) -> None:
      self.nbytes = nbytes

  class _FakeMesh:
    def __init__(self, nbytes: int) -> None:
      self.nbytes = nbytes

  cache.gpu_textures["t0"] = (_FakeTex(900), None)  # type: ignore[assignment]
  cache.gpu_blases[("sah", False, b"m0")] = _FakeMesh(900)  # type: ignore[assignment]
  # Promote t0 so m0 is oldest, then insert t1 (900 B) -> m0 evicted!
  _ = cache.gpu_textures["t0"]
  cache.gpu_textures["t1"] = (_FakeTex(900), None)  # type: ignore[assignment]
  assert cache.gpu_bytes <= 2000
  assert "t0" in cache.gpu_textures and "t1" in cache.gpu_textures
  assert ("sah", False, b"m0") not in cache.gpu_blases
  assert cache.summary()["gpu_evictions"] >= 1


# ----------------------------------------------------------------------------------------------
# Architectural Cleanup #5: Thread-safe & async-safe ContextVar `use()` without `rw.__dict__` patch
# ----------------------------------------------------------------------------------------------


def test_session_use_is_thread_safe_and_async_safe_without_mutating_module_dict(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.delenv("RAYWARP_SESSION", raising=False)
  _ = rw.session  # ensure one-time dispatch facades are bound before measuring `use()`
  before = dict(rw.__dict__)

  with rw.session.use("check_no_mutate"):
    assert dict(rw.__dict__) == before
  assert dict(rw.__dict__) == before

  b = rw.SceneBuilder()
  b.add_material(rw.Material(base_color=(0.4, 0.5, 0.6)))
  sc = b.build()

  # Concurrent threads: A uses "sess_a", B uses "sess_b", C uses NO session!
  barrier = threading.Barrier(3)
  results: dict[str, object] = {}

  def worker_a() -> None:
    with rw.session.use("sess_a"):
      barrier.wait(timeout=5.0)
      gpu = rw.upload(sc)
      cam = rw.CameraSpec(fovy=45.0)
      results["a"] = (session_client.active_session(), getattr(gpu, "session_name", None), type(cam).__name__)
      barrier.wait(timeout=5.0)

  def worker_b() -> None:
    with rw.session.use("sess_b"):
      barrier.wait(timeout=5.0)
      gpu = rw.upload(sc)
      cam = rw.CameraSpec(fovy=55.0)
      barrier.wait(timeout=5.0)
      # Even after worker_a exits its `with` block, worker_b still sees "sess_b"!
      time.sleep(0.02)
      results["b"] = (session_client.active_session(), getattr(gpu, "session_name", None), type(cam).__name__)

  def worker_c() -> None:
    barrier.wait(timeout=5.0)
    cam = rw.CameraSpec(fovy=60.0)
    results["c"] = (session_client.active_session(), type(cam).__name__, isinstance(cam, rw.CameraSpec))
    barrier.wait(timeout=5.0)

  threads = [threading.Thread(target=fn) for fn in (worker_a, worker_b, worker_c)]
  for t in threads:
    t.start()
  for t in threads:
    t.join(timeout=5.0)

  assert results["a"] == ("sess_a", "sess_a", "SessionCameraSpec")
  assert results["b"] == ("sess_b", "sess_b", "SessionCameraSpec")
  assert results["c"] == (None, "CameraSpec", True)
  assert session_client.active_session() is None

  # Concurrent asyncio tasks share the same thread yet isolate sessions via ContextVar.
  async def run_async() -> list[str | None]:
    async def task(name: str | None) -> str | None:
      if name is None:
        await asyncio.sleep(0.01)
        return session_client.active_session()
      with rw.session.use(name):
        await asyncio.sleep(0.01)
        return session_client.active_session()

    return list(await asyncio.gather(task("async_a"), task("async_b"), task(None)))

  assert asyncio.run(run_async()) == ["async_a", "async_b", None]
  # Facade still delegates class attributes like `Renderer.warm`.
  assert callable(rw.Renderer.warm)


# ----------------------------------------------------------------------------------------------
# P1-11 & Architectural Cleanup #6: `_blend_export.py`, chunked mesh caching, area lights, LESS_THAN
# ----------------------------------------------------------------------------------------------


def test_blend_exporter_extracted_as_real_module_file() -> None:
  exporter_file = Path(blend.__file__).with_name("_blend_export.py")
  assert exporter_file.is_file()
  assert blend.BLENDER_EXPORTER_SCRIPT == exporter_file.read_text(encoding="utf-8")
  assert len(blend.converter_digest()) >= 16


def test_blend_chunked_mesh_cached_across_many_instances(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  export_dir = tmp_path / "chunk_inst"
  mesh_dir = export_dir / "meshes"
  mesh_dir.mkdir(parents=True)

  # Build a 1250-tri grid mesh (> chunk_max_tris=400) instanced 20 times.
  n = 26
  gx, gy = np.meshgrid(np.linspace(-2.0, 2.0, n, dtype=np.float32), np.linspace(-2.0, 2.0, n, dtype=np.float32))
  pts = np.stack([gx.ravel(), gy.ravel(), np.zeros_like(gx.ravel())], axis=1).astype(np.float32)
  idx = np.arange(n * n).astype(np.int32).reshape(n, n)
  t0 = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:]], axis=2).reshape(-1, 3)
  t1 = np.stack([idx[:-1, :-1], idx[1:, 1:], idx[1:, :-1]], axis=2).reshape(-1, 3)
  tris = np.concatenate([t0, t1], axis=0)
  np.savez(mesh_dir / "mesh_00000.npz", points=pts, tris=tris)

  instances = []
  for i in range(20):
    xf = np.eye(4, dtype=np.float32)
    xf[0, 3] = float(i * 5.0)
    instances.append({"name": f"Tree_{i:02d}", "mesh_id": 0, "xform": xf.tolist()})

  manifest = {
    "format": "raywarp-blend-v1",
    "materials": [{"name": "Bark", "base_color": [0.4, 0.3, 0.2]}],
    "meshes": [{"id": 0, "file": "meshes/mesh_00000.npz", "materials": [0]}],
    "instances": instances,
    "lights": [],
    "cameras": [],
  }
  (export_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

  npz_reads = 0
  orig_load = blend._load_mesh_npz

  def counted_load(p: Path) -> tuple[np.ndarray, np.ndarray, object, np.ndarray | None]:
    nonlocal npz_reads
    npz_reads += 1
    return orig_load(p)

  monkeypatch.setattr(blend, "_load_mesh_npz", counted_load)
  scene = blend.parse_export(export_dir, options=blend.BlendOptions(chunk_max_tris=400)).build()

  # Loaded & chunked ONCE into 4 meshes, shared across all 20 instances (80 instances, 4 meshes).
  assert npz_reads == 1
  assert scene.nmesh == 4
  assert scene.ninstance == 20 * 4
  assert all(int(scene.meshes.tri_num[i]) <= 400 for i in range(scene.nmesh))


def test_blend_square_and_disk_area_lights_apply_both_sx_and_sy(tmp_path: Path) -> None:
  export_dir = tmp_path / "area_scale"
  export_dir.mkdir(parents=True)
  xform = np.diag(np.array([1.0, 4.0, 1.0, 1.0])).tolist()  # sx=1.0, sy=4.0
  manifest = {
    "format": "raywarp-blend-v1",
    "materials": [],
    "meshes": [],
    "instances": [],
    "lights": [
      {
        "name": "StretchedSquare",
        "type": "AREA",
        "shape": "SQUARE",
        "xform": xform,
        "color": [1.0, 1.0, 1.0],
        "energy": 100.0,
        "normalize": True,
        "size": 2.0,
        "size_y": 99.0,  # SQUARE must use `size * sy`, not stale `size_y` or `size * sx`
      },
      {
        "name": "StretchedDisk",
        "type": "AREA",
        "shape": "DISK",
        "xform": xform,
        "color": [1.0, 1.0, 1.0],
        "energy": 100.0,
        "normalize": True,
        "size": 2.0,
        "size_y": 99.0,  # DISK must use `0.5 * sqrt((size*sx) * (size*sy))`
      },
    ],
    "cameras": [],
  }
  (export_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
  scene = blend.parse_export(export_dir).build()

  assert scene.nlight == 2
  sq = scene.lights
  # SQUARE: width = 2.0 * 1.0 = 2.0, height = 2.0 * 4.0 = 8.0, area = 16.0.
  assert float(sq.width[0]) == pytest.approx(2.0)
  assert float(sq.height[0]) == pytest.approx(8.0)
  assert float(sq.intensity[0]) == pytest.approx(100.0 / (math.pi * 16.0))
  # DISK: radius = 0.5 * sqrt(2.0 * 8.0) = 2.0, area = pi * 4.0.
  assert float(sq.radius[1]) == pytest.approx(2.0)
  assert float(sq.intensity[1]) == pytest.approx(100.0 / (math.pi * math.pi * 4.0))


def test_blend_less_than_alpha_math_node_inverts_mask_and_cutoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  fake_bpy = types.ModuleType("bpy")
  fake_bpy.path = types.SimpleNamespace(abspath=lambda p: p)  # type: ignore[attr-defined]
  fake_mathutils = types.ModuleType("mathutils")

  mask_png = tmp_path / "mask.png"
  Image.fromarray(np.full((4, 4, 4), [64, 64, 64, 255], dtype=np.uint8), mode="RGBA").save(mask_png)

  class _Link:
    def __init__(self, from_node: object, from_socket_name: str = "Color") -> None:
      self.from_node = from_node
      self.from_socket = types.SimpleNamespace(name=from_socket_name)

  class _Socket:
    def __init__(self, default_value: object, link: _Link | None = None) -> None:
      self.default_value = default_value
      self.links = [link] if link is not None else []
      self.is_linked = link is not None

  class _Node:
    def __init__(self, ntype: str, inputs: dict[object, _Socket] | None = None, **extra: object) -> None:
      self.type = ntype
      self.inputs = inputs or {}
      for k, v in extra.items():
        setattr(self, k, v)

  fake_img = types.SimpleNamespace(
    as_pointer=lambda: 12345,
    packed_file=None,
    filepath=str(mask_png),
    is_float=False,
    colorspace_settings=types.SimpleNamespace(name="Non-Color"),
  )
  tex_node = _Node("TEX_IMAGE", {}, image=fake_img, extension="REPEAT")
  math_lt = _Node("MATH", {0: _Socket(0.0, _Link(tex_node, "Color")), 1: _Socket(0.3)}, operation="LESS_THAN")
  bsdf = _Node("BSDF_PRINCIPLED", {"Alpha": _Socket(1.0, _Link(math_lt, "Value"))})
  out_mat = _Node("OUTPUT_MATERIAL", {"Surface": _Socket(None, _Link(bsdf))}, is_active_output=True)
  mat = types.SimpleNamespace(
    name="InvertedCutout",
    diffuse_color=(1, 1, 1, 1),
    use_nodes=True,
    node_tree=types.SimpleNamespace(nodes=[tex_node, math_lt, bsdf, out_mat]),
  )

  monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
  monkeypatch.setitem(sys.modules, "mathutils", fake_mathutils)
  ns: dict[str, object] = {}
  exec(compile(blend.BLENDER_EXPORTER_SCRIPT, "<_blend_export>", "exec"), ns)
  extract_mat = ns["_extract_material"]
  assert callable(extract_mat)

  extracted = extract_mat(mat, tmp_path / "textures", {})
  assert isinstance(extracted, dict)
  assert extracted["alpha_mode"] == "MASK"
  assert extracted["alpha_cutoff"] == pytest.approx(0.7)
  alpha_tex = extracted["textures"]["alpha"]
  assert alpha_tex["scale"] == [-1.0, -1.0, -1.0, -1.0]
  assert alpha_tex["bias"] == [1.0, 1.0, 1.0, 1.0]

  # Parse via `blend.parse_export` and verify host Material has scale=-1, bias=1, cutoff=0.7.
  export_dir = tmp_path / "export_lt"
  export_dir.mkdir()
  (export_dir / "manifest.json").write_text(
    json.dumps({"format": "raywarp-blend-v1", "materials": [extracted], "meshes": [], "instances": []}),
    encoding="utf-8",
  )
  scene = blend.parse_export(export_dir).build()
  assert int(scene.materials.ext_alpha_mode[0]) == int(rw.scene.AlphaMode.MASK)
  assert float(scene.materials.ext_alpha_cutoff[0]) == pytest.approx(0.7)
  slot = int(rw.scene.Slot.GEOMETRY_OPACITY)
  np.testing.assert_allclose(scene.materials.tex_scale[0, slot], [-1.0, -1.0, -1.0, -1.0])
  np.testing.assert_allclose(scene.materials.tex_bias[0, slot], [1.0, 1.0, 1.0, 1.0])

  # Swapped operands: `LESS_THAN(0.3, tex)` means `0.3 < tex` (`tex > 0.3`), so NOT inverted!
  math_swapped = _Node("MATH", {0: _Socket(0.3), 1: _Socket(0.0, _Link(tex_node, "Color"))}, operation="LESS_THAN")
  bsdf2 = _Node("BSDF_PRINCIPLED", {"Alpha": _Socket(1.0, _Link(math_swapped, "Value"))})
  out2 = _Node("OUTPUT_MATERIAL", {"Surface": _Socket(None, _Link(bsdf2))}, is_active_output=True)
  mat2 = types.SimpleNamespace(
    name="SwappedCutout",
    diffuse_color=(1, 1, 1, 1),
    use_nodes=True,
    node_tree=types.SimpleNamespace(nodes=[tex_node, math_swapped, bsdf2, out2]),
  )
  extracted2 = extract_mat(mat2, tmp_path / "textures", {})
  assert isinstance(extracted2, dict)
  assert extracted2["alpha_mode"] == "MASK"
  assert extracted2["alpha_cutoff"] == pytest.approx(0.3)
  assert "scale" not in extracted2["textures"]["alpha"]


# ----------------------------------------------------------------------------------------------
# P2-6: `_lz4_block_fns` decorated with `@functools.cache`
# ----------------------------------------------------------------------------------------------


def test_rayw_lz4_block_fns_is_cached_across_threads(monkeypatch: pytest.MonkeyPatch) -> None:
  assert hasattr(rayw._lz4_block_fns, "cache_info")
  assert hasattr(rayw._lz4_block_fns, "cache_clear")

  import_calls = 0
  orig_import = importlib.import_module

  def counted_import(name: str, package: str | None = None) -> object:
    nonlocal import_calls
    if name == "lz4.block":
      import_calls += 1
      raise ModuleNotFoundError("no lz4")
    return orig_import(name, package)

  rayw._lz4_block_fns.cache_clear()
  monkeypatch.setattr(importlib, "import_module", counted_import)
  try:
    with ThreadPoolExecutor(max_workers=8) as pool:
      results = list(pool.map(lambda _: rayw._lz4_block_fns(), range(32)))
    assert all(r is None for r in results)
    assert import_calls == 1
    assert rayw._lz4_block_fns.cache_info().hits >= 31
  finally:
    rayw._lz4_block_fns.cache_clear()
