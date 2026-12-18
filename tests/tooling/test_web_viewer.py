"""The web viewer (`raywarp.viewer`): settings controls, camera, catalogue, compile watch, the
frame stream (window, back-pressure, latest camera, statuses, a long round trip) and the HTTP API
driven end to end with real CPU renders."""

import io
import json
import logging
import random
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import warp as wp

pytest.importorskip("PIL", reason="the viewer extra (Pillow) encodes the frames")

from conftest import recipe
from fixtures.delay_proxy import DelayProxy
from fixtures.viewer_client import Json, StreamClient
from PIL import Image

import raywarp as rw
from raywarp.viewer import display as dsp
from raywarp.viewer import websocket as ws_proto
from raywarp.viewer.camera import Camera, resolution, view_camera
from raywarp.viewer.controls import change_kind, changed, patch_settings, schema
from raywarp.viewer.scenes import DEMO, catalogue, file_entry
from raywarp.viewer.server import (
  RAYWARP_TOKEN_HEADER,
  TOKEN_COOKIE,
  TOKEN_HEADER,
  WS_PROTOCOL,
  WS_TOKEN_PREFIX,
  RenderThread,
  ViewerServer,
)
from raywarp.viewer.session import Options, Session
from raywarp.viewer.stream import Window
from raywarp.viewer.watch import WATCH, CompileWatch, OptixMisses

TOKEN = "test-token"
SIZE = (32, 18)

# Settings controls -------------------------------------------------------------------------------


def test_schema_covers_every_field_with_its_change_kind():
  settings = recipe("default")
  rows = {row["path"]: row for row in schema(settings)}
  assert rows["gi.enabled"]["type"] == "boolean" and rows["post.tone_mapper"]["type"] == "enum"
  assert rows["exposure.ev100"]["change"] == "runtime" and rows["gi.spacing"]["change"] == "rebake"
  assert rows["gi.enabled"]["change"] == "recompile" and rows["outputs.rgb.alpha"]["change"] == "recompile"
  for field in settings.fields_table():
    expected = "recompile" if not field.runtime else "rebake" if field.rebuild else "runtime"
    assert change_kind(field.name) == expected
    assert field.name in rows or any(str(p).startswith(field.name + ".") for p in rows)  # every field has a control
  assert all(r["group"] == str(r["path"]).split(".")[0] for r in rows.values())


def test_patch_validates_atomically():
  settings = recipe("default")
  updated = patch_settings(settings, {"gi.enabled": False, "aa.spp": 2})
  assert not updated.gi.enabled and updated.aa.spp == 2 and settings.gi.enabled
  assert changed(settings, updated).keys() == {"gi.enabled", "aa.spp"}
  for patch in [{"aa.spp": True}, {"aa.spp": -1}, {"gi.spacing": float("nan")}, {"__class__": "bad"}, {}, "x"]:
    with pytest.raises((TypeError, ValueError)):
      patch_settings(settings, patch)
  assert patch_settings(settings, {"gi.bounds": "[[0,0,0],[1,1,1]]"}).gi.bounds == ((0, 0, 0), (1, 1, 1))
  assert patch_settings(settings, {"exposure.ev100": 12}).exposure.ev100 == 12.0


# Camera, views, catalogue ------------------------------------------------------------------------


def rotate(q, v):
  """Vector v rotated by quaternion q (x, y, z, w)."""
  u, w = np.asarray(q[:3], float), float(q[3])
  return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def test_camera_pose_convention():
  for yaw, pitch, expected in [(0, 0, [0, 1, 0]), (np.pi / 2, 0, [1, 0, 0]), (0, np.pi / 4, [0, 2**-0.5, 2**-0.5])]:
    pose = Camera((1, 2, 3), yaw, pitch, 60).pose()
    np.testing.assert_allclose(pose[:3], [1, 2, 3])
    np.testing.assert_allclose(rotate(pose[3:], np.array([0, 0, -1.0])), expected, atol=1e-6)  # looks along -z
    assert rotate(pose[3:], np.array([0, 1.0, 0]))[2] > 0  # up stays up
  camera = view_camera(((0, -2, 1), (0, 0, 1), 60))
  assert camera.yaw == camera.pitch == 0 and camera.fov == 60
  back = view_camera(Camera((0, 0, 0), 0.3, -0.2, 40).view())
  assert back.yaw == pytest.approx(0.3) and back.pitch == pytest.approx(-0.2)
  for size in [(True, 24), (4000, 20), (32, -1)]:
    with pytest.raises(ValueError):
      resolution(*size)
  for bad in [{"position": [0, 0], "yaw": 0, "pitch": 0, "fov": 50}, {"position": [0, 0, 0], "yaw": 0, "pitch": 2, "fov": 50}]:
    with pytest.raises(ValueError):
      Camera.parse(bad)


def test_with_outputs_reads_exactly_the_view():
  s = dsp.with_outputs(recipe("default"), ["rgb"])
  assert s.outputs.rgb is not None and s.outputs.rgb.channels == 3 and s.outputs.hdr is None
  d = dsp.with_outputs(rw.RenderSettings(outputs=rw.Outputs.of("depth", "seg")), ["albedo"])
  assert dsp.written(d) == ["rgb", "albedo"]
  assert dsp.written(dsp.with_outputs(recipe("default"), ["ev"])) == ["rgb", "hdr"]
  with pytest.raises(ValueError):
    dsp.with_outputs(recipe("default"), ["bogus"])


def test_catalogue_files_and_directories(tmp_path):
  (tmp_path / "a.rayw").touch()
  (tmp_path / "sub").mkdir()
  (tmp_path / "sub" / "b.usda").touch()
  (tmp_path / "sub" / "notes.txt").touch()
  entries = catalogue([], [tmp_path])
  assert entries[DEMO].path is None and entries[DEMO].format == "demo"
  names = {e.name: e for e in entries.values()}
  assert names["a.rayw"].format == "rayw" and names["b.usda"].format == "usd" and "notes.txt" not in names
  assert names["b.usda"].group == tmp_path.name
  with pytest.raises(ValueError, match="no scene file"):
    file_entry(tmp_path / "missing.usd")
  with pytest.raises(ValueError, match="not a scene file"):
    file_entry(tmp_path / "sub" / "notes.txt")
  with pytest.raises(ValueError, match="no scene directory"):
    catalogue([], [tmp_path / "missing"])


# Compile watch -----------------------------------------------------------------------------------


def test_watch_counts_real_compiles_only():
  wp.init()
  WATCH.install()
  value = random.random()  # a module no cache holds

  @wp.kernel(module="unique")
  def fresh(out: wp.array[float]):
    out[0] = float(value)

  out = wp.zeros(1, dtype=float, device="cpu")
  before = WATCH.total()
  wp.launch(fresh, dim=1, inputs=[out], device="cpu")
  events = WATCH.since(before)
  assert [e.kind for e in events] == ["other"]  # this test's module: not the renderer's
  assert events[0].seconds > 0 and out.numpy()[0] == pytest.approx(value, rel=1e-6)
  wp.launch(fresh, dim=1, inputs=[out], device="cpu")  # loaded: no compile
  assert WATCH.total() == before + 1


def test_watch_records_optix_module_creations():
  watch = CompileWatch()
  log = logging.getLogger("raywarp.optix")
  handler = OptixMisses(watch)
  log.addHandler(handler)
  level = log.level
  log.setLevel(logging.INFO)
  try:
    log.info("[DISKCACHE] Cache miss for key ptx-123-key")
    log.info("[DISKCACHE] Cache hit for key ptx-456-key")
  finally:
    log.removeHandler(handler)
    log.setLevel(level)
  assert [(e.kind, e.name) for e in watch.since(0)] == [("optix_module", "ptx-123-key")]
  assert watch.counts() == {"kernel": 0, "ptx": 0, "optix_module": 1, "other": 0}


# The HTTP API with real CPU renders --------------------------------------------------------------


@pytest.fixture(scope="module")
def allowed_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
  return tmp_path_factory.mktemp("viewer_scenes")


@pytest.fixture(scope="module")
def viewer(allowed_root: Path):
  wp.init()
  WATCH.install()
  session = Session(catalogue([], []), Options(device="cpu", size=SIZE, base="fast", allowed_roots=(allowed_root,)))
  srv = ViewerServer(("127.0.0.1", 0), RenderThread(session), TOKEN)
  thread = threading.Thread(target=srv.serve_forever, daemon=True)
  thread.start()
  yield srv
  srv.stopping.set()
  srv.shutdown()
  srv.server_close()
  srv.render.close()


@pytest.fixture(scope="module")
def server(viewer):
  return f"http://127.0.0.1:{viewer.server_address[1]}"


def call(base, path, body=None, token=TOKEN, headers=None):
  """(status, headers, body bytes) of one request."""
  data = None if body is None else json.dumps(body).encode()
  req_headers = {"Content-Type": "application/json"}
  if token:
    req_headers[TOKEN_HEADER] = token
  if headers:
    req_headers.update(headers)
  request = urllib.request.Request(base + path, data=data, headers=req_headers)
  try:
    with urllib.request.urlopen(request, timeout=900) as r:
      return r.status, r.headers, r.read()
  except urllib.error.HTTPError as e:
    return e.code, e.headers, e.read()


def frame(base, camera):
  """(info, JPEG) of one frame of `camera` through a new stream."""
  with StreamClient.connect(base, TOKEN) as s:
    s.send(camera=camera, seq=1, refresh=True)
    return s.frame(900)


def field[T](message: Json, key: str, kind: type[T]) -> T:
  """`message[key]`, which must be a `kind`."""
  value = message[key]
  assert isinstance(value, kind), (key, value)
  return value


def number(message: Json, key: str) -> float:
  """`message[key]`, which must be a JSON number."""
  value = message[key]
  assert isinstance(value, int | float), (key, value)
  return value


def jpeg_image(jpeg):
  """The decoded frame."""
  return np.asarray(Image.open(io.BytesIO(jpeg)))


def test_page_and_token(server):
  status, headers, body = call(server, "/", token="")
  assert status == 200 and b"raywarp viewer" in body and headers["Content-Type"].startswith("text/html")
  assert call(server, "/app.js", token="")[0] == 200 and call(server, "/style.css", token="")[0] == 200
  assert call(server, "/api/state", token="wrong")[0] == 403
  assert call(server, "/nope")[0] == 404 and call(server, "/api/nope")[0] == 404


def test_frames_settings_views_and_errors(server):
  status, _, body = call(server, "/api/command", {"type": "scene", "id": DEMO})
  state = json.loads(body)
  assert status == 200 and state["scene"] == DEMO and state["loaded"]["extent"] > 0
  assert not any(r["path"].startswith("outputs.") for r in state["settings"])  # the view owns them
  info, jpeg = frame(server, state["camera"])
  image = jpeg_image(jpeg)
  assert image.shape == (SIZE[1], SIZE[0], 3) and image.mean() > 5 and info["seq"] == 1
  assert "wavefront" in field(info, "kernels", str) and set(field(info, "compiles", dict)) == {
    "kernel",
    "ptx",
    "optix_module",
    "other",
  }

  # A run-time setting: applied to the live renderer, reported as changed.
  status, _, body = call(
    server, "/api/command", {"type": "settings", "patch": {"exposure.mode": "manual", "exposure.ev100": 9.0}}
  )
  assert status == 200 and json.loads(body)["changed"] == ["exposure.ev100", "exposure.mode"]
  brighter = jpeg_image(frame(server, state["camera"])[1])
  assert brighter.mean() > image.mean()

  # Refused changes leave the state as it was.
  for bad in [{"exposure.ev100": "oops"}, {"aa.spp": -1}, {"no.such": 1}]:
    status, _, body = call(server, "/api/command", {"type": "settings", "patch": bad})
    assert status == 400 and "error" in json.loads(body)
  assert json.loads(call(server, "/api/state")[2])["changed"] == ["exposure.ev100", "exposure.mode"]

  # A bad scene is an error message; the demo stays.
  status, _, body = call(server, "/api/command", {"type": "path", "path": "/nonexistent/room.usd"})
  assert status == 400 and "not available" in json.loads(body)["error"]
  assert json.loads(call(server, "/api/state")[2])["scene"] == DEMO
  status, _, body = call(server, "/api/command", {"type": "settings", "patch": {"outputs.depth": "{}"}})
  assert status == 400 and "view menu" in json.loads(body)["error"]

  # Views, size, camera validation, base reset.
  status, _, body = call(server, "/api/command", {"type": "view", "name": "depth"})
  assert status == 200 and json.loads(body)["view"] == "depth"
  assert frame(server, state["camera"])[0]["view"] == "depth"
  call(server, "/api/command", {"type": "view", "name": "rgb"})
  assert json.loads(call(server, "/api/command", {"type": "size", "width": 24, "height": 16})[2])["size"] == [24, 16]
  assert jpeg_image(frame(server, state["camera"])[1]).shape == (16, 24, 3)
  with pytest.raises(RuntimeError, match="frame failed"):
    frame(server, {"position": [0, 0, 0]})
  assert call(server, "/api/command", {"type": "warp"})[0] == 400
  status, _, body = call(server, "/api/command", {"type": "base", "name": "fast"})
  assert json.loads(body)["changed"] == []
  events = json.loads(call(server, "/api/events?since=0")[2])
  assert set(events["compiles"]) == {"kernel", "ptx", "optix_module", "other"} and isinstance(events["events"], list)


def test_scene_file_opens(server, allowed_root):
  from raywarp.viewer.scenes import demo

  path = allowed_root / "demo_copy.rayw"
  demo().save(path)
  status, _, body = call(server, "/api/command", {"type": "path", "path": str(path)})
  state = json.loads(body)
  assert status == 200 and state["scene"] == str(path.resolve()) and any(s["name"] == path.name for s in state["scenes"])
  assert frame(server, state["camera"])[1]


def test_watch_owner_tells_renderer_modules_from_others():
  from types import SimpleNamespace

  from raywarp.viewer.watch import owner

  def module(name, *owners):
    kernels = {f"k{i}": SimpleNamespace(func=SimpleNamespace(__module__=o)) for i, o in enumerate(owners)}
    return SimpleNamespace(name=name, kernels=kernels)

  assert owner(module("m", "raywarp.core.kernels.megakernel")) == "kernel"
  assert owner(module("m", "warp._src.builtins")) == "kernel"  # Warp's mesh / BVH kernels the renderer launches
  assert owner(module("m", "mujoco_warp._src.forward")) == "other"
  assert owner(module("raywarp.core.pipeline.platform.cadence")) == "kernel"  # no kernels: by its name


def test_gltf_file_opens_and_renders(tmp_path, monkeypatch):
  pytest.importorskip("pygltflib", reason="the glTF adapter needs pygltflib (the gltf extra)")
  pytest.importorskip("pxr", reason="the glTF adapter reads its USD conversion (usd extra)")
  from fixtures.gltf import quad_glb

  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "cache"))  # the conversion's cache
  path = tmp_path / "quad.glb"
  quad_glb(path)
  scenes = catalogue([path], [])
  entry = file_entry(path)
  assert entry.format == "gltf" and entry.id in scenes
  wp.init()
  WATCH.install()
  session = Session(scenes, Options(device="cpu", size=SIZE, base="fast", scene=entry.id))
  try:
    state = session.command({"type": "scene", "id": entry.id})
    assert state["scene"] == entry.id and "loaded quad.glb" in str(state["message"])
    image, info = session.render(None)
    assert image.shape == (SIZE[1], SIZE[0], 3) and image.dtype == np.uint8 and info["frame"] == 1
  finally:
    session.close()


def test_a_file_that_fails_to_load_is_not_listed(server, allowed_root):
  path = allowed_root / "broken.rayw"
  path.write_bytes(b"not a scene")
  status, _, body = call(server, "/api/command", {"type": "path", "path": str(path)})
  assert status == 400 and "could not load" in json.loads(body)["error"]
  state = json.loads(call(server, "/api/state")[2])
  assert all(s["id"] != str(path.resolve()) for s in state["scenes"]) and state["scene"] != str(path.resolve())


# The frame stream --------------------------------------------------------------------------------


def opened(server):
  """The demo's state, once it is open."""
  return json.loads(call(server, "/api/command", {"type": "scene", "id": DEMO})[2])


def test_stream_needs_the_token_and_an_upgrade(server):
  for token in ["", "wrong"]:
    with pytest.raises(ConnectionError, match="403"):
      StreamClient.connect(server, token)
  assert call(server, "/api/stream")[0] == 400  # a plain GET, with the token: not a WebSocket


def test_stream_back_pressure_and_the_latest_camera(server):
  camera = opened(server)["camera"]
  with StreamClient.connect(server, TOKEN, timeout=60) as s:
    s.send(camera=camera, seq=1)
    first, _ = s.frame()
    assert first["seq"] == 1 and first["window"] == Window.START and first["inflight"] == 1
    for seq in range(2, 12):  # cameras faster than the frames: never queued
      s.send(camera={**camera, "yaw": camera["yaw"] + 0.01 * seq}, seq=seq)
      time.sleep(0.02)
    second, _ = s.frame()  # the window's second frame (a camera newer than 1), then nothing
    assert number(second, "seq") > 1 and second["inflight"] == 2
    while not s.quiet(1.0):  # statuses may come; a frame may not
      kind, *_ = s.next()
      assert kind == "status"
    s.send(ack=second["id"])  # acknowledges both
    third, _ = s.frame()
    assert third["seq"] == 11  # the newest camera, not the next one in line


def test_stream_reports_what_a_busy_render_thread_waits_for(viewer, server):
  opened(server)
  key = WATCH.begin("optix_module", "test module")  # a creation in progress (this thread's)
  try:
    with StreamClient.connect(server, TOKEN, timeout=60) as s:
      job = viewer.render.submit(lambda _: time.sleep(1.2), "scene")
      found = None
      while found is None:
        kind, message, _ = s.next()
        if kind == "status" and message["busy"]:
          found = message
      job.result()
  finally:
    WATCH.end(key)
  busy = field(found, "busy", dict)
  assert busy["what"] == "scene" and busy["seconds"] > 0.25
  running = [r for r in field(found, "running", list) if r["name"] == "test module"]
  assert running and running[0]["kind"] == "optix_module" and running[0]["estimate"] > 0 and not running[0]["background"]


def test_stream_rate_is_not_bound_by_the_round_trip(server):
  """Over a link with a 200 ms round trip the stream keeps more than one frame in flight: it
  sends the next frame before the previous one's ack is back (one frame per round trip would
  wait for it). Counted, not timed: the frames arrive with no ack sent, whatever the CPU's
  render speed (a frame rate over a fixed time was flaky on a loaded machine)."""
  camera = opened(server)["camera"]
  port = int(server.rsplit(":", 1)[1])
  proxy = DelayProxy(("127.0.0.1", port), 0.1)  # 100 ms each way: 200 ms round trip
  try:
    with StreamClient.connect(f"http://127.0.0.1:{proxy.port}", TOKEN, timeout=60) as s:
      s.send(camera=camera, seq=1, live=True)
      info, _ = s.frame()
      s.send(ack=info["id"])  # the first frame may compile (this worker's renderer)
      second, _ = s.frame()
      third, _ = s.frame()  # not waiting for `second`'s ack: two frames in flight
      s.send(ack=third["id"])
      later, _ = s.frame()
      s.send(ack=later["id"])
      last, _ = s.frame()
  finally:
    proxy.close()
  assert number(info, "id") < number(second, "id") < number(third, "id") < number(later, "id")
  assert number(third, "window") >= 2
  assert number(last, "rtt_ms") / 1e3 >= 0.19  # the proxy's delay, at least


def test_window_follows_the_link():
  """Without a queue in the link the window grows while it is full; a standing queue of more
  than `HIGH` frames shrinks it."""
  w, t, frame = Window(), 0.0, 0
  for _ in range(400):  # 100 ms round trip, nothing queued, the window always full
    while w.open():
      frame += 1
      w.sent(frame, t)
    t += 0.1
    w.acked(frame, t)
  assert w.size == Window.MAX
  for _ in range(100):  # the link slows: each round trip 0.5 s more than the smallest, queued
    while w.open():
      frame += 1
      w.sent(frame, t)
    t += 0.6
    first = frame - w.inflight + 1
    for f in range(first, frame + 1):  # one by one, 10 ms apart
      w.acked(f, t + 0.01 * (f - first))
  assert w.size == Window.MIN


def test_watch_times_an_optix_creation_and_shows_it_running(monkeypatch):
  from raywarp.core.trace.optix.context import DeviceContext
  from raywarp.viewer import watch as watch_lib

  watch = CompileWatch()
  log = logging.getLogger("raywarp.optix")
  handler = OptixMisses(watch)
  log.addHandler(handler)
  level = log.level
  log.setLevel(logging.INFO)
  seen = []

  def create(ctx, *args):
    seen.append(watch.running())
    log.info("[DISKCACHE] Cache miss for key ptx-789-key")
    time.sleep(0.05)
    return "module"

  monkeypatch.setattr(DeviceContext, "module", create)
  try:
    watch._install_optix()
    module: Callable[..., object] = DeviceContext.module  # the watched `create`
    assert module(object()) == "module"
  finally:
    log.removeHandler(handler)
    log.setLevel(level)
  assert seen[0][0]["kind"] == "optix_module" and seen[0][0]["estimate"] == watch_lib.OPTIX_ESTIMATE_S
  (event,) = watch.since(0)
  assert (event.kind, event.name) == ("optix_module", "ptx-789-key") and event.seconds >= 0.05
  assert watch.running() == [] and watch.estimate("optix_module") == event.seconds


# Security and WebSocket hardening ----------------------------------------------------------------


def _raw_ws_handshake(base: str, path: str = "/api/stream", extra_headers: dict[str, str] | None = None) -> tuple[socket.socket, str, dict[str, str]]:
  """Opens a raw TCP socket to `base` and performs a WebSocket upgrade handshake."""
  host, port_s = base.removeprefix("http://").split(":")
  sock = socket.create_connection((host, int(port_s)), timeout=10)
  key = ws_proto.new_key()
  lines = [
    f"GET {path} HTTP/1.1",
    f"Host: {host}:{port_s}",
    "Upgrade: websocket",
    "Connection: Upgrade",
    f"Sec-WebSocket-Key: {key}",
    "Sec-WebSocket-Version: 13",
  ]
  for k, v in (extra_headers or {}).items():
    lines.append(f"{k}: {v}")
  sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
  rfile = sock.makefile("rb", buffering=0)
  status = rfile.readline().decode()
  headers: dict[str, str] = {}
  while (line := rfile.readline().decode().strip()) != "":
    name, _, value = line.partition(":")
    headers[name.strip().lower()] = value.strip()
  rfile.close()
  return sock, status, headers


def test_open_path_blocks_traversal_and_hides_existence(server, allowed_root, tmp_path):
  from raywarp.viewer.scenes import demo

  outside = tmp_path / "secret.rayw"
  demo().save(outside)
  escape_link = allowed_root / "escape.rayw"
  escape_link.symlink_to(outside)
  traversal = str(allowed_root / ".." / outside.parent.name / outside.name)

  errors = set()
  for probe_path in [
    str(outside),
    str(escape_link),
    traversal,
    "/etc/passwd",
    str(allowed_root / "does_not_exist.rayw"),
    str(allowed_root / "notes.txt"),
    "",
    "bad\x00path.rayw",
  ]:
    status, _, body = call(server, "/api/command", {"type": "path", "path": probe_path})
    assert status == 400, probe_path
    errors.add(json.loads(body)["error"])
  assert len(errors) == 1  # single generic error: no file-existence oracle

  # Default Options() has no allowed_roots: open_path is disabled.
  session = Session(catalogue([], []), Options(device="cpu", size=SIZE, base="fast"))
  try:
    with pytest.raises(ValueError, match="not available"):
      session.open_path(str(outside))
  finally:
    session.close()


def test_origin_validation_blocks_cswsh_and_cross_origin_post(server):
  # Cross-origin and null-origin POST /api/command are rejected with 403.
  for bad_origin in ("http://evil.example", "https://evil.example", "null", "http://127.0.0.1:1"):
    status, _, _ = call(server, "/api/command", {"type": "state"}, headers={"Origin": bad_origin})
    assert status == 403, bad_origin
  # Same-origin POST /api/command succeeds.
  status, _, _ = call(server, "/api/command", {"type": "state"}, headers={"Origin": server})
  assert status == 200

  # Cross-origin WebSocket upgrade (CSWSH) is rejected even with valid token.
  sock, status_line, _ = _raw_ws_handshake(
    server, "/api/stream", {TOKEN_HEADER: TOKEN, "Origin": "http://evil.example"}
  )
  sock.close()
  assert " 403 " in status_line

  # Same-origin WebSocket upgrade succeeds.
  sock, status_line, _ = _raw_ws_handshake(
    server, "/api/stream", {TOKEN_HEADER: TOKEN, "Origin": server}
  )
  sock.close()
  assert " 101 " in status_line


def test_token_auth_headers_cookie_and_ws_protocol(server):
  # Authorization: Bearer sets an HttpOnly SameSite=Strict cookie on first exchange.
  status, headers, _ = call(server, "/api/state", token="", headers={"Authorization": f"Bearer {TOKEN}"})
  assert status == 200
  cookie = headers.get("Set-Cookie", "")
  assert f"{TOKEN_COOKIE}={TOKEN}" in cookie and "HttpOnly" in cookie and "SameSite=Strict" in cookie

  # X-Raywarp-Token header works.
  status, _, _ = call(server, "/api/state", token="", headers={RAYWARP_TOKEN_HEADER: TOKEN})
  assert status == 200

  # Query string ?token= is rejected on HTTP endpoints.
  status, _, _ = call(server, f"/api/state?token={TOKEN}", token="")
  assert status == 403
  status, _, _ = call(server, f"/api/command?token={TOKEN}", {"type": "state"}, token="")
  assert status == 403

  # HttpOnly cookie authenticates HTTP and WebSocket without any ?token= in URL.
  cookie_hdr = f"{TOKEN_COOKIE}={TOKEN}"
  assert call(server, "/api/state", token="", headers={"Cookie": cookie_hdr})[0] == 200
  assert call(server, "/api/command", {"type": "state"}, token="", headers={"Cookie": cookie_hdr})[0] == 200
  sock, status_line, _ = _raw_ws_handshake(server, "/api/stream", {"Cookie": cookie_hdr})
  sock.close()
  assert " 101 " in status_line

  # Sec-WebSocket-Protocol authenticates WebSocket without ?token= in URL and echoes WS_PROTOCOL.
  sock, status_line, ws_headers = _raw_ws_handshake(
    server, "/api/stream", {"Sec-WebSocket-Protocol": f"{WS_PROTOCOL}, {WS_TOKEN_PREFIX}{TOKEN}"}
  )
  sock.close()
  assert " 101 " in status_line and ws_headers.get("sec-websocket-protocol") == WS_PROTOCOL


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


def test_websocket_rfc6455_control_frames_and_client_limit(server):
  # Fast numpy unmasking across alignment boundaries.
  mask = b"\xaa\x55\x0f\xf0"
  for n in (0, 1, 2, 3, 4, 5, 17, 1024):
    raw = bytes((i * 37) % 256 for i in range(n))
    assert ws_proto._unmask(ws_proto._unmask(raw, mask), mask) == raw

  # Interleaved PING / PONG inside a fragmented TEXT message (RFC 6455 §5.4).
  stream_bytes = (
    _masked_frame(False, ws_proto.TEXT, b'{"hel')
    + _masked_frame(True, ws_proto.PING, b"ping-1")
    + _masked_frame(True, ws_proto.PONG, b"pong-1")
    + _masked_frame(True, ws_proto.CONTINUATION, b'lo": 1}')
  )
  controls: list[tuple[int, bytes]] = []
  op, data = ws_proto.read(
    io.BytesIO(stream_bytes),
    max_message=ws_proto.MAX_CLIENT_MESSAGE,
    require_masked=True,
    on_control=lambda o, p: controls.append((o, p)),
  )
  assert (op, data) == (ws_proto.TEXT, b'{"hello": 1}')
  assert controls == [(ws_proto.PING, b"ping-1"), (ws_proto.PONG, b"pong-1")]

  # Interleaved CLOSE inside a fragmented message returns CLOSE immediately.
  close_mid = _masked_frame(False, ws_proto.TEXT, b"part") + _masked_frame(True, ws_proto.CLOSE, b"\x03\xe8")
  assert ws_proto.read(io.BytesIO(close_mid), require_masked=True) == (ws_proto.CLOSE, b"\x03\xe8")

  # Oversized client frame header is rejected before reading payload.
  oversized_header = bytes([0x80 | ws_proto.TEXT, 0x80 | 127]) + struct.pack(">Q", ws_proto.MAX_CLIENT_MESSAGE + 1)
  with pytest.raises(ValueError, match="at most"):
    ws_proto.read(io.BytesIO(oversized_header), max_message=ws_proto.MAX_CLIENT_MESSAGE, require_masked=True)

  # Fragmented or oversized control frame is rejected.
  with pytest.raises(ValueError, match="fragmented"):
    ws_proto.read(io.BytesIO(_masked_frame(False, ws_proto.PING, b"hi")), require_masked=True)
  with pytest.raises(ValueError, match="control frame"):
    ws_proto.read(io.BytesIO(_masked_frame(True, ws_proto.PING, b"x" * 126)), require_masked=True)

  # End-to-end: oversized client WebSocket frame closes that stream cleanly; server stays healthy.
  sock, status_line, _ = _raw_ws_handshake(server, "/api/stream", {TOKEN_HEADER: TOKEN})
  assert " 101 " in status_line
  try:
    sock.sendall(oversized_header)
    sock.settimeout(5.0)
    # Server closes the stream without allocating or crashing.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
      try:
        chunk = sock.recv(4096)
        if not chunk:
          break
      except OSError:
        break
  finally:
    sock.close()
  assert call(server, "/api/state")[0] == 200


def test_server_connection_limit_and_clean_shutdown():
  wp.init()
  WATCH.install()
  session = Session(catalogue([], []), Options(device="cpu", size=SIZE, base="fast"))
  srv = ViewerServer(("127.0.0.1", 0), RenderThread(session), TOKEN, max_connections=1, request_timeout=2.0)
  thread = threading.Thread(target=srv.serve_forever, daemon=True)
  thread.start()
  base = f"http://127.0.0.1:{srv.server_address[1]}"
  sock1, status1, _ = _raw_ws_handshake(base, "/api/stream", {TOKEN_HEADER: TOKEN})
  assert " 101 " in status1
  try:
    # Second concurrent connection exceeds max_connections=1 and is rejected immediately.
    status2, _, _ = call(base, "/api/state")
    assert status2 == 503
  finally:
    # Shut down while sock1 is open: server_close wakes & waits for handler before render.close().
    srv.stopping.set()
    srv.shutdown()
    srv.server_close()
    srv.render.close()
    sock1.close()
    thread.join(timeout=5.0)
  with pytest.raises(RuntimeError, match="closed"):
    srv.render.submit(lambda s: s.state(), "after-close")


def test_ws_handshake_never_echoes_secret_token_subprotocol(server):
  """P0 security fix: WebSocket upgrade authenticated via `Sec-WebSocket-Protocol:
  raywarp-token.<SECRET>` must NEVER echo the secret token in the 101 response header."""
  # Token-only subprotocol list: 101 without echoing Sec-WebSocket-Protocol.
  sock, status_line, headers = _raw_ws_handshake(
    server, "/api/stream", {"Sec-WebSocket-Protocol": f"raywarp-token.{TOKEN}"}
  )
  try:
    assert " 101 " in status_line
    proto = headers.get("sec-websocket-protocol", "")
    assert TOKEN not in proto
    assert "raywarp-token." not in proto
  finally:
    sock.close()

  # Safe subprotocol + token: echoes ONLY the safe `raywarp` subprotocol.
  sock2, status_line2, headers2 = _raw_ws_handshake(
    server, "/api/stream", {"Sec-WebSocket-Protocol": f"raywarp, raywarp-token.{TOKEN}"}
  )
  try:
    assert " 101 " in status_line2
    assert headers2.get("sec-websocket-protocol") == "raywarp"
    assert TOKEN not in headers2.get("sec-websocket-protocol", "")
  finally:
    sock2.close()


def test_compile_watch_uninstall_restores_hooks():
  """`CompileWatch.uninstall()` cleanly restores wrapped compile hooks and logger handler."""
  from raywarp.viewer.watch import CompileWatch

  watch = CompileWatch()
  watch.install()
  assert watch.installed
  watch.uninstall()
  assert not watch.installed
  # Idempotent when already uninstalled.
  watch.uninstall()
  assert not watch.installed
