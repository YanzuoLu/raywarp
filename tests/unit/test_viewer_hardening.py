"""Unit tests for viewer security, controls, display, WebSocket, CLI, scenes and stream."""

from __future__ import annotations

import io
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.post.grading.lut import LUT_PRESETS, lut_preset, save_cube_lut
from raywarp.viewer import command as viewer_cmd
from raywarp.viewer import controls
from raywarp.viewer import display as dsp
from raywarp.viewer import scenes as viewer_scenes
from raywarp.viewer import websocket as ws_proto
from raywarp.viewer.camera import FOV_RANGE
from raywarp.viewer.server import RenderThread
from raywarp.viewer.session import _PATH_UNAVAILABLE, Options, Session
from raywarp.viewer.stream import Stream, status_json
from raywarp.viewer.watch import WATCH


def _masked_frame(final: bool, opcode: int, payload: bytes, mask: bytes = b"\x12\x34\x56\x78") -> bytes:
  b0 = (0x80 if final else 0x00) | opcode
  n = len(payload)
  if n < 126:
    head = bytes([b0, 0x80 | n])
  elif n < 1 << 16:
    head = bytes([b0, 0x80 | 126]) + struct.pack(">H", n)
  else:
    head = bytes([b0, 0x80 | 127]) + struct.pack(">Q", n)
  return head + mask + ws_proto._unmask(payload, mask)


# 1. grading.lut security & sanitized OSError handling --------------------------------------------


def test_grading_lut_blocks_traversal_and_hides_existence(tmp_path: Path) -> None:
  wp.init()
  WATCH.install()
  allowed = tmp_path / "allowed"
  outside = tmp_path / "outside"
  allowed.mkdir()
  outside.mkdir()

  valid_cube = allowed / "valid.cube"
  save_cube_lut(valid_cube, lut_preset("identity", size=4))
  outside_cube = outside / "secret.cube"
  save_cube_lut(outside_cube, lut_preset("identity", size=4))
  escape_link = allowed / "escape.cube"
  escape_link.symlink_to(outside_cube)
  not_cube = allowed / "notes.txt"
  not_cube.write_text("SECRET_TOKEN_SHOULD_NOT_LEAK\n")

  session = Session(viewer_scenes.catalogue([], []), Options(device="cpu", size=(16, 16), base="fast", allowed_roots=(allowed,)))
  try:
    # Allowed: None, built-in presets, and .cube strictly inside allowed_roots.
    assert session._validate_lut(rw.RenderSettings()).grading.lut is None
    for preset in LUT_PRESETS:
      validated = session._validate_lut(rw.RenderSettings().replace({"grading.lut": preset}))
      assert validated.grading.lut == preset
    validated_cube = session._validate_lut(rw.RenderSettings().replace({"grading.lut": str(valid_cube)}))
    assert validated_cube.grading.lut == str(valid_cube.resolve())

    # Blocked: /etc/passwd, outside/symlink/traversal .cube, non-.cube, missing .cube, null byte.
    probes = [
      "/etc/passwd",
      str(outside_cube),
      str(escape_link),
      str(allowed / ".." / "outside" / "secret.cube"),
      str(not_cube),
      str(allowed / "missing.cube"),
      "bad\x00.cube",
    ]
    errors: set[str] = set()
    for probe in probes:
      with pytest.raises(ValueError) as exc_info:
        session.command({"type": "settings", "patch": {"grading.lut": probe}})
      msg = str(exc_info.value)
      assert "root:" not in msg and "SECRET_TOKEN" not in msg
      errors.add(msg)
    assert errors == {_PATH_UNAVAILABLE}
  finally:
    session.close()

  # With empty allowed_roots, even valid_cube is rejected; presets still allowed.
  restricted = Session(viewer_scenes.catalogue([], []), Options(device="cpu", size=(16, 16), base="fast"))
  try:
    assert restricted._validate_lut(rw.RenderSettings().replace({"grading.lut": "filmic"})).grading.lut == "filmic"
    with pytest.raises(ValueError, match=_PATH_UNAVAILABLE):
      restricted.command({"type": "settings", "patch": {"grading.lut": str(valid_cube)}})
  finally:
    restricted.close()


def test_apply_sanitizes_oserror_from_renderer() -> None:
  wp.init()
  WATCH.install()
  session = Session(viewer_scenes.catalogue([], []), Options(device="cpu", size=(16, 16), base="fast"))
  try:

    class _BoomRenderer:
      settings = rw.RenderSettings()

      def update_settings(self, **_: object) -> None:
        raise FileNotFoundError("/secret/internal/path/secret.cube")

      def close(self) -> None:
        pass

    session.renderer = cast(rw.Renderer, _BoomRenderer())
    with pytest.raises(ValueError) as exc_info:
      session.apply(rw.RenderSettings().replace({"exposure.ev100": 8.0}))
    assert "/secret/internal/path" not in str(exc_info.value)
    assert "not available" in str(exc_info.value)
  finally:
    session.renderer = None
    session.close()


# 2. display.with_outputs auto-outputs, clearing, 3-channel RGB, extra debug views ----------------


def test_with_outputs_auto_includes_depth_and_motion_and_clears_old_views() -> None:
  base = rw.RenderSettings()

  # Viewer RGB uses 3 channels directly and clears stale outputs.
  stale = rw.RenderSettings(outputs=rw.Outputs.of("depth", "seg", "albedo"))
  cleared = dsp.with_outputs(stale, ["rgb"])
  assert cleared.outputs.rgb == rw.settings.ColorOutput(channels=3)
  assert dsp.written(cleared) == ["rgb"]

  # FXAA (mode="fxaa") and sensor.depth != "off" auto-include depth.
  for patch in ({"aa.mode": "fxaa"}, {"sensor.depth": "stereo"}, {"sensor.depth": "range"}):
    out = dsp.with_outputs(base.replace(patch), ["rgb"])
    assert "depth" in dsp.written(out), patch
    out.check()

  # Rolling shutter, motion blur, and ray rolling shutter auto-include motion.
  for patch in (
    {"sensor.rolling_shutter": 0.5},
    {"sensor.motion_blur": 0.25},
    {"sensor.ray_rolling_shutter": True, "sensor.rolling_shutter": 0.5},
  ):
    out = dsp.with_outputs(base.replace(patch), ["rgb"])
    assert "motion" in dsp.written(out), patch
    out.check()


def test_display_supports_semantic_shadow_and_luminance_views() -> None:
  for name in ("semantic", "shadow", "luminance"):
    assert name in dsp.DEBUG_OUTPUTS and name in dsp.VIEWS

  settings = rw.RenderSettings()
  sem = np.array([[0, 1], [2, 3]], dtype=np.int32)
  sem_img = dsp.view_image("semantic", {"semantic": sem}, settings)
  assert sem_img.shape == (2, 2, 3) and sem_img.dtype == np.uint8
  assert tuple(sem_img[0, 0]) == (0, 0, 0) and sem_img[0, 1].max() > 0

  shd = np.array([[0.0, 0.5], [1.0, float("nan")]], dtype=np.float32)
  shd_img = dsp.view_image("shadow", {"shadow": shd}, settings)
  assert shd_img.shape == (2, 2, 3) and shd_img.dtype == np.uint8
  assert tuple(shd_img[0, 0]) == (0, 0, 0) and tuple(shd_img[1, 0]) == (255, 255, 255)

  lum_u8 = np.array([[0, 128], [255, 64]], dtype=np.uint8)
  lum_img = dsp.view_image("luminance", {"luminance": lum_u8}, settings)
  assert lum_img.shape == (2, 2, 3) and lum_img.dtype == np.uint8
  assert tuple(lum_img[0, 1]) == (128, 128, 128)

  lum_f16 = np.array([[0.0, 1.0]], dtype=np.float16)
  lum_f16_img = dsp.view_image("luminance", {"luminance": lum_f16}, settings)
  assert lum_f16_img.shape == (1, 2, 3) and tuple(lum_f16_img[0, 1]) == (255, 255, 255)


# 3. Nullable controls metadata & LUT_PRESETS options ---------------------------------------------


def test_nullable_controls_keep_metadata_and_round_trip_none() -> None:
  nullable_numbers = ("shadows.max_casters", "lighting.max_exact", "reflections.max_exact", "gi.spacing")
  settings = rw.RenderSettings()
  rows = {str(r["path"]): r for r in controls.schema(settings)}

  for path in (*nullable_numbers, "gi.bounds", "grading.lut"):
    assert rows[path].get("nullable") is True, path

  # Nullable numbers stay type="number" both when set and when cleared to None.
  for path in nullable_numbers:
    assert rows[path]["type"] == "number"
    assert "encoding" not in rows[path]
    cleared = controls.patch_settings(settings, {path: None})
    cleared_rows = {str(r["path"]): r for r in controls.schema(cleared)}
    assert cleared_rows[path]["type"] == "number"
    assert cleared_rows[path]["nullable"] is True
    assert cleared_rows[path]["value"] is None
    # Empty string from UI also decodes to None.
    assert controls.patch_settings(settings, {path: ""}) == cleared
    # Can set back to a numeric value and clear again.
    val = 0.75 if path == "gi.spacing" else 6
    restored = controls.patch_settings(cleared, {path: val})
    restored_rows = {str(r["path"]): r for r in controls.schema(restored)}
    assert restored_rows[path]["type"] == "number" and restored_rows[path]["nullable"] is True
    assert controls.patch_settings(restored, {path: None}) == cleared

  # grading.lut exposes None + LUT_PRESETS as enum options and round-trips cleanly.
  lut_row = rows["grading.lut"]
  assert lut_row["type"] == "enum"
  assert lut_row["options"] == [None, *LUT_PRESETS]
  with_lut = controls.patch_settings(settings, {"grading.lut": "filmic"})
  assert with_lut.grading.lut == "filmic"
  with_lut_row = {str(r["path"]): r for r in controls.schema(with_lut)}["grading.lut"]
  assert with_lut_row["nullable"] is True and with_lut_row["value"] == "filmic"
  assert controls.patch_settings(with_lut, {"grading.lut": None}).grading.lut is None
  assert controls.patch_settings(with_lut, {"grading.lut": ""}).grading.lut is None

  # gi.bounds stays JSON-encoded and clears cleanly via "" or None.
  assert rows["gi.bounds"]["encoding"] == "json" and rows["gi.bounds"]["nullable"] is True
  with_bounds = controls.patch_settings(settings, {"gi.bounds": "[[0,0,0],[1,1,1]]"})
  assert with_bounds.gi.bounds == ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
  assert controls.patch_settings(with_bounds, {"gi.bounds": ""}).gi.bounds is None


# 4. WebSocket fragment cap & reserved opcodes ----------------------------------------------------


def test_websocket_caps_fragments_and_rejects_reserved_opcodes() -> None:
  # Reserved data (0x3..0x7) and control (0xB..0xF) opcodes are rejected.
  for opcode in (0x3, 0x4, 0x5, 0x6, 0x7, 0xB, 0xC, 0xD, 0xE, 0xF):
    frame = _masked_frame(True, opcode, b"")
    with pytest.raises(ValueError, match="reserved"):
      ws_proto.read(io.BytesIO(frame), require_masked=True)

  # Exactly MAX_FRAGMENTS (1 initial + MAX_FRAGMENTS - 1 continuations) succeeds.
  ok_stream = (
    _masked_frame(False, ws_proto.TEXT, b"a")
    + _masked_frame(False, ws_proto.CONTINUATION, b"") * (ws_proto.MAX_FRAGMENTS - 2)
    + _masked_frame(True, ws_proto.CONTINUATION, b"b")
  )
  assert ws_proto.read(io.BytesIO(ok_stream), require_masked=True) == (ws_proto.TEXT, b"ab")

  # MAX_FRAGMENTS + 1 (0-byte fragment DoS) raises ValueError.
  dos_stream = (
    _masked_frame(False, ws_proto.TEXT, b"")
    + _masked_frame(False, ws_proto.CONTINUATION, b"") * ws_proto.MAX_FRAGMENTS
    + _masked_frame(True, ws_proto.CONTINUATION, b"")
  )
  with pytest.raises(ValueError, match="fragments"):
    ws_proto.read(io.BytesIO(dos_stream), require_masked=True)

  # Interleaved control-frame flood inside a fragmented message raises ValueError.
  ping_flood = (
    _masked_frame(False, ws_proto.TEXT, b"x")
    + _masked_frame(True, ws_proto.PING, b"") * (ws_proto.MAX_FRAGMENTS + 1)
    + _masked_frame(True, ws_proto.CONTINUATION, b"y")
  )
  with pytest.raises(ValueError, match="control frames"):
    ws_proto.read(io.BytesIO(ping_flood), require_masked=True)


# 5. Fast command.py import & IPv6 URL formatting -------------------------------------------------


def test_viewer_command_does_not_eagerly_import_session_and_formats_ipv6() -> None:
  assert viewer_cmd.BASES == ("default", "fast")
  assert viewer_cmd._format_url("127.0.0.1", 8080, "") == "http://127.0.0.1:8080/"
  assert viewer_cmd._format_url("0.0.0.0", 8080, "tok") == "http://127.0.0.1:8080/#token=tok"
  assert viewer_cmd._format_url("::1", 8080, "") == "http://[::1]:8080/"
  assert viewer_cmd._format_url("::", 8080, "tok") == "http://[::1]:8080/#token=tok"
  assert viewer_cmd._format_url("[::1]", 8080, "") == "http://[::1]:8080/"

  # Fresh interpreter: importing viewer.command does not eagerly import session/server/controls.
  code = (
    "import sys, raywarp.viewer.command\n"
    "assert not any(m in sys.modules for m in ("
    "'raywarp.viewer.session', 'raywarp.viewer.server', 'raywarp.viewer.controls', 'raywarp.viewer.display'))"
  )
  subprocess.run([sys.executable, "-c", code], check=True)


# 6. scenes.py: mjcf_views ortho/FOV clamp & _listed PermissionError resilience -------------------


def test_mjcf_views_skips_ortho_and_clamps_fov() -> None:
  mujoco = pytest.importorskip("mujoco")
  ortho = int(mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC)
  persp = int(mujoco.mjtProjection.mjPROJ_PERSPECTIVE)
  mjm = SimpleNamespace(
    ncam=4,
    cam_projection=np.array([ortho, persp, persp, persp]),
    cam_fovy=np.array([45.0, 0.0, 2.0, 200.0]),
    stat=SimpleNamespace(center=np.array([0.0, 0.0, 0.0]), extent=2.0),
  )
  data = SimpleNamespace(
    cam_xpos=np.zeros((4, 3)),
    cam_xmat=np.tile(np.eye(3).ravel(), (4, 1)),
  )
  views = viewer_scenes.mjcf_views(mjm, data)  # pyrefly: ignore[bad-argument-type]
  # Skip cam 0 (ortho) and cam 1 (fovy <= 0); clamp cam 2 to 5.0 and cam 3 to 150.0.
  assert len(views) == 2
  assert views[0][2] == FOV_RANGE[0]
  assert views[1][2] == FOV_RANGE[1]

  # Only orthographic cameras -> falls back to framing extent.
  mjm_ortho = SimpleNamespace(
    ncam=1,
    cam_projection=np.array([ortho]),
    cam_fovy=np.array([45.0]),
    stat=SimpleNamespace(center=np.array([0.0, 0.0, 0.0]), extent=2.0),
  )
  fallback = viewer_scenes.mjcf_views(mjm_ortho, data)  # pyrefly: ignore[bad-argument-type]
  assert len(fallback) == 1 and FOV_RANGE[0] <= fallback[0][2] <= FOV_RANGE[1]


def test_listed_suppresses_permission_error_per_subdirectory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  good_sub = tmp_path / "good"
  bad_sub = tmp_path / "unreadable"
  good_sub.mkdir()
  bad_sub.mkdir()
  (tmp_path / "top.rayw").touch()
  (good_sub / "child.usda").touch()

  real_iterdir = Path.iterdir

  def guarded_iterdir(self: Path):
    if self == bad_sub:
      raise PermissionError("access denied")
    return real_iterdir(self)

  monkeypatch.setattr(Path, "iterdir", guarded_iterdir)
  found = [p.name for p in viewer_scenes._listed(tmp_path)]
  assert found == ["child.usda", "top.rayw"]
  assert os.path.isdir(bad_sub)


# 7. Dead "warm" removed & fast stream teardown without 2s reader stall ---------------------------


def test_dead_warm_removed_and_stream_teardown_does_not_stall() -> None:
  wp.init()
  WATCH.install()
  session = Session(viewer_scenes.catalogue([], []), Options(device="cpu", size=(16, 16), base="fast"))
  try:
    assert "warm" not in session.state()
  finally:
    session.close()

  fake_render = cast(RenderThread, SimpleNamespace(busy=lambda: None))
  assert "warm" not in status_json(fake_render)

  # Even when the peer never closes its end, setting `stop` shuts down SHUT_RD and exits promptly.
  c1, c2 = socket.socketpair()
  try:
    rfile = c1.makefile("rb")
    wfile = c1.makefile("wb")
    stop = threading.Event()
    stream = Stream(rfile, wfile, fake_render, stop, sock=c1)
    t = threading.Thread(target=stream.run)
    t.start()
    time.sleep(0.05)
    start = time.monotonic()
    stop.set()
    t.join(timeout=2.0)
    elapsed = time.monotonic() - start
    assert not t.is_alive()
    assert elapsed < 1.0  # woke via SHUT_RD, did not stall for reader.join(timeout=2.0)
    rfile.close()
    wfile.close()
  finally:
    c1.close()
    c2.close()
