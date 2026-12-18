"""Targeted regression tests for codebase sweep part 2 fixes."""

from __future__ import annotations

import argparse
import math
import os
import re
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import warp as wp

import raywarp as rw


def test_rayw_pwrite_pread_fallback_and_cross_drive_dependency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Writer works without os.pwrite/os.pread and Dependency.to_json handles cross-drive relpath."""
  from raywarp.scene.model import rayw

  monkeypatch.delattr(os, "pwrite", raising=False)
  monkeypatch.delattr(os, "pread", raising=False)

  path = tmp_path / "fallback.rayw"
  arr = np.arange(32).astype(np.float32).reshape(8, 4)
  blob = np.arange(64).astype(np.uint8)
  writer = rayw.Writer(path, {"a": arr, "b": blob}, last="b")
  writer.write("a", arr)
  writer.write("b", blob)
  # Move top half of b down to offset 0 (exercises _pread + pwrite fallback).
  writer.move("b", 32, 0, 32)
  writer.shrink("b", 32)
  writer.close({"meta": {}})

  loaded, _ = rayw.load(path)
  np.testing.assert_array_equal(loaded["a"], arr)
  np.testing.assert_array_equal(loaded["b"], (np.arange(32) + 32).astype(np.uint8))

  dep = rayw.Dependency(path="/other/file.png", mtime_ns=123, size=45)

  def _cross_drive(*_args: object, **_kwargs: object) -> str:
    raise ValueError("path is on mount 'D:', start on mount 'C:'")

  monkeypatch.setattr(os.path, "relpath", _cross_drive)
  assert dep.to_json(tmp_path) == ["/other/file.png", 123, 45]


def test_video_protocol_write_exact_and_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  """write_exact loops over short writes; Encoding and recorder validate numeric bounds."""
  from raywarp.video import protocol
  from raywarp.video.encoders import Encoding
  from raywarp.video.recorder import recorder

  chunks: list[bytes] = []

  def short_write(_fd: int, buf: memoryview) -> int:
    take = min(3, len(buf))
    chunks.append(bytes(buf[:take]))
    return take

  monkeypatch.setattr(os, "write", short_write)
  payload = b"abcdefghij"
  protocol.write_exact(1, payload)
  assert b"".join(chunks) == payload
  assert len(chunks) == 4

  for bad_bpp in (0.0, -0.1, float("nan"), float("inf")):
    with pytest.raises(ValueError, match="bits_per_pixel"):
      Encoding(bits_per_pixel=bad_bpp)
  for bad_gop in (0.0, -1.0, float("nan"), float("inf")):
    with pytest.raises(ValueError, match="gop_seconds"):
      Encoding(gop_seconds=bad_gop)

  with pytest.raises(ValueError, match="nworld"):
    recorder(tmp_path / "a.mp4", (0, 1, 16, 16), device="cpu")
  with pytest.raises(ValueError, match="ncam"):
    recorder(tmp_path / "a.mp4", (1, 0, 16, 16), device="cpu")
  with pytest.raises(ValueError, match="depth"):
    recorder(tmp_path / "a.mp4", (1, 1, 16, 16), depth=0, device="cpu")


def test_newton_outputs_exposure_uses_view_index() -> None:
  """newton_outputs indexes views.exposure by view, not world."""
  from raywarp.integrations.newton.sensor import kernels

  with wp.ScopedDevice("cpu"):
    # 1 view rendering world 5 (world > nview - 1), exposure array has length 1.
    rgba = wp.array(np.full((1, 1, 1, 1, 4), 255, dtype=np.uint8), dtype=wp.vec4ub)
    albedo = wp.zeros((1, 1, 1, 1), dtype=wp.vec3)
    normal = wp.zeros((1, 1, 1, 1), dtype=wp.vec3)

    views = kernels.Views()
    views.world = wp.array([5], dtype=wp.int32)
    views.has_world = True
    views.world_count = 8
    views.exposure = wp.array([2.5], dtype=float)

    bundle = kernels.Bundle()
    bundle.origin = wp.zeros(1, dtype=wp.vec3)
    bundle.direction = wp.array([[0.0, 0.0, -1.0]], dtype=wp.vec3)
    bundle.scale = wp.array([1.0], dtype=float)
    bundle.coverage = wp.array([1.0], dtype=float)
    bundle.flags = wp.zeros(1, dtype=wp.int32)

    clear = kernels.Clear()
    want = kernels.OutputSwitches()
    want.hdr = True
    want.shaded = True
    want.pixel_pass = True

    images = kernels.ViewArrays()
    images.hdr = wp.array(np.array([[[[1.0, 2.0, 4.0]]]], dtype=np.float32).reshape(1, 1, 1, 3), dtype=wp.vec3)
    images.color = wp.zeros((1, 1, 1), dtype=wp.uint32)
    images.depth = wp.zeros((1, 1, 1), dtype=float)
    images.forward = wp.zeros((1, 1, 1), dtype=float)
    images.shape = wp.zeros((1, 1, 1), dtype=wp.uint32)
    images.normal = wp.zeros((1, 1, 1), dtype=wp.vec3)
    images.albedo = wp.zeros((1, 1, 1), dtype=wp.uint32)

    wp.launch(
      kernels.newton_outputs,
      dim=(1, 1),
      inputs=[rgba, albedo, normal, 1, views, bundle, clear, want],
      outputs=[images],
    )
    np.testing.assert_allclose(images.hdr.numpy()[0, 0, 0], [2.5, 5.0, 10.0], rtol=1e-6)


def test_gltf_supported_extensions_and_squared_sheen_roughness(tmp_path: Path) -> None:
  """Implemented KHR_materials_* extensions are supported and sheenRoughnessFactor is squared."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  from raywarp.formats.gltf.reader import SUPPORTED_EXTENSIONS

  for ext in ("KHR_materials_volume", "KHR_materials_specular", "KHR_materials_sheen", "KHR_materials_anisotropy"):
    assert ext in SUPPORTED_EXTENSIONS

  base = tmp_path / "quad.glb"
  quad_glb(base)
  doc = pygltflib.GLTF2().load(str(base))
  doc.extensionsRequired = [
    "KHR_materials_volume",
    "KHR_materials_specular",
    "KHR_materials_sheen",
    "KHR_materials_anisotropy",
  ]
  doc.materials[0].extensions = {
    "KHR_materials_sheen": {"sheenColorFactor": [0.5, 0.5, 0.5], "sheenRoughnessFactor": 0.5},
  }
  out = tmp_path / "req_mats.glb"
  doc.save_binary(str(out))

  scene = rw.formats.gltf.load(out, cache=None)
  ex_idx = int(scene.materials.extras[int(scene.instances.material[0])])
  assert scene.material_extras.fuzz_roughness[ex_idx] == pytest.approx(0.25)


def test_emissive_buried_test_skips_zero_size_and_singular_boxes() -> None:
  """Zero-thickness or singular boxes do not swallow emissive lights in _buried_test."""
  from raywarp.scene.lighting.emissive import _buried_test

  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  # Zero-thickness box at origin in XY plane.
  b.add_instance("box", material=mat, size=(5.0, 5.0, 0.0), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  # Singular linear transform box.
  singular = np.zeros((3, 4), dtype=np.float32)
  singular[0, 0] = 1.0
  b.add_instance("box", material=mat, size=(1.0, 1.0, 1.0), xform=singular)
  scene = b.build()

  buried = _buried_test(scene)
  light = rw.Light(kind=rw.scene.LightKind.RECT, xform=np.c_[np.eye(3), [0.0, 0.0, 10.0]])
  assert not buried(light, 99)


def test_displacement_all_degenerate_mesh_keeps_valid_mesh_id() -> None:
  """All-degenerate displaced mesh keeps a valid mesh id and never writes NO_MESH (-1)."""
  from raywarp.scene.build.displacement import DisplacementOptions, displaced_mesh
  from raywarp.scene.model.material import Displacement
  from raywarp.scene.model.report import LoadReport
  from raywarp.scene.model.types import NO_MESH

  b = rw.SceneBuilder(displacement_options=DisplacementOptions(mode="true", max_level=2))
  # Triangle whose vertices are within welding tolerance -> collapses to degenerate after welding.
  pts = np.array([[0.0, 0.0, 0.0], [1e-15, 0.0, 0.0], [0.0, 1e-15, 0.0]], dtype=np.float32)
  tris = np.array([[0, 1, 2]], dtype=np.int32)
  uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
  mesh_id = b.add_mesh(pts, tris, uvs=uvs)
  tex = b.add_texture(np.full((4, 4, 4), 128, dtype=np.uint8), colorspace="data")
  mat = b.add_material(
    rw.Material(
      name="disp_degen",
      displacement=Displacement(amount=rw.scene.TextureRef(tex, channel=0)),
    )
  )
  b.add_instance("mesh", mesh=mesh_id, material=mat, xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  scene = b.build()
  assert int(scene.instances.mesh[0]) == int(mesh_id)
  assert int(scene.instances.mesh[0]) != int(NO_MESH)

  # Direct displaced_mesh call also returns cleanly without crashing.
  report = LoadReport()
  out_pts, out_tris, _ = displaced_mesh(
    scene.meshes.get(0),
    rw.scene.TextureRef(tex, channel=0),
    np.full((4, 4), 0.5, dtype=np.float32),
    wrap=(0, 0),
    level=1,
    report=report,
  )
  assert len(out_pts) == 0 and len(out_tris) == 0


def test_materialx_extensions_sorts_detail_normal_texture_key(monkeypatch: pytest.MonkeyPatch) -> None:
  """materialx.extensions keeps OpenPbrExtras.textures sorted with geometry_detail_normal."""
  pxr = pytest.importorskip("pxr")
  from raywarp.formats.usd.materials import materialx
  from raywarp.scene.model.material import OpenPbrExtras
  from raywarp.scene.model.types import TextureId, TextureRef

  stage = pxr.Usd.Stage.CreateInMemory()
  shader = pxr.UsdShade.Shader.Define(stage, "/Mat/Surf")
  shader.CreateInput("geometry_detail_normal", pxr.Sdf.ValueTypeNames.Float3)

  detail_ref = TextureRef(TextureId(1))
  monkeypatch.setattr(materialx, "_detail_normal", lambda _ctx, _inp: detail_ref)

  # Existing texture key "subsurface_color" > "geometry_detail_normal".
  mat = rw.Material(extras=OpenPbrExtras(textures=(("subsurface_color", TextureRef(TextureId(0))),)))
  out = materialx.extensions(cast(object, SimpleNamespace(report=rw.scene.LoadReport())), shader, mat)  # pyrefly: ignore[bad-argument-type]
  assert out.extras is not None
  assert [k for k, _ in out.extras.textures] == ["geometry_detail_normal", "subsurface_color"]


def test_usd_point_instancer_singular_prototype_world_transform() -> None:
  """PointInstancer prototype under a zero-scaled parent loads without LinAlgError."""
  pxr = pytest.importorskip("pxr")

  stage = pxr.Usd.Stage.CreateInMemory()
  pxr.UsdGeom.SetStageUpAxis(stage, pxr.UsdGeom.Tokens.z)
  pxr.UsdGeom.SetStageMetersPerUnit(stage, 1.0)

  hidden = pxr.UsdGeom.Xform.Define(stage, "/Protos")
  hidden.AddScaleOp().Set(pxr.Gf.Vec3f(0.0, 0.0, 0.0))
  proto = pxr.UsdGeom.Xform.Define(stage, "/Protos/Item")
  cube = pxr.UsdGeom.Cube.Define(stage, "/Protos/Item/Box")
  cube.AddTranslateOp().Set(pxr.Gf.Vec3d(0.0, 0.0, 1.0))

  pi = pxr.UsdGeom.PointInstancer.Define(stage, "/Instancer")
  pi.CreatePrototypesRel().SetTargets([proto.GetPath()])
  pi.CreateProtoIndicesAttr([0, 0])
  pi.CreatePositionsAttr([pxr.Gf.Vec3f(1.0, 0.0, 0.0), pxr.Gf.Vec3f(3.0, 0.0, 0.0)])

  scene = rw.formats.usd.read(stage).build()
  assert scene.ninstance == 2
  xs = sorted(float(scene.instances.xform[i][0, 3]) for i in range(2))
  zs = [float(scene.instances.xform[i][2, 3]) for i in range(2)]
  np.testing.assert_allclose(xs, [1.0, 3.0], atol=1e-5)
  np.testing.assert_allclose(zs, [1.0, 1.0], atol=1e-5)


def test_validate_scene_checks_material_tex_fk_and_image_alignment() -> None:
  """Scene.from_arrays validates Materials.tex, MaterialExtras.tex*, and Images.offset."""
  b = rw.SceneBuilder()
  img = np.full((2, 2, 4), 1.0, dtype=np.float32)
  tex = b.add_texture(img, colorspace="linear")
  b.add_material(
    rw.Material(
      textures=((rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(tex)),),
      extras=rw.scene.OpenPbrExtras(textures=(("fuzz_color", rw.scene.TextureRef(tex)),)),
    )
  )
  scene = b.build()
  base_arrays = scene.arrays()

  # Out-of-bounds Materials.tex
  bad = {k: v.copy() for k, v in base_arrays.items()}
  bad["materials.tex"][0, 0] = 99
  with pytest.raises(ValueError, match=re.escape("Materials.tex")):
    rw.Scene.from_arrays(bad)

  # Out-of-bounds MaterialExtras.tex
  bad = {k: v.copy() for k, v in base_arrays.items()}
  bad["material_extras.tex"][0] = 99
  with pytest.raises(ValueError, match=re.escape("MaterialExtras.tex")):
    rw.Scene.from_arrays(bad)

  # Out-of-bounds MaterialExtras.tex_material
  bad = {k: v.copy() for k, v in base_arrays.items()}
  bad["material_extras.tex_material"][0] = 5
  with pytest.raises(ValueError, match=re.escape("MaterialExtras.tex_material")):
    rw.Scene.from_arrays(bad)

  # Out-of-bounds MaterialExtras.tex_input
  bad = {k: v.copy() for k, v in base_arrays.items()}
  bad["material_extras.tex_input"][0] = 999
  with pytest.raises(ValueError, match=re.escape("MaterialExtras.tex_input")):
    rw.Scene.from_arrays(bad)

  # Misaligned Images.offset (float32 image has itemsize 4; offset 1 is misaligned)
  bad = {k: v.copy() for k, v in base_arrays.items()}
  bad["images.data"] = np.concatenate([bad["images.data"], np.zeros(8, dtype=np.uint8)])
  bad["images.offset"][0] = 1
  with pytest.raises(ValueError, match="itemsize"):
    rw.Scene.from_arrays(bad)


def test_texture_float16_sanitizes_nan_inf_and_clamps() -> None:
  """to_float16 sanitizes NaN/Inf and clamps float32 values to [-65504, 65504]."""
  from raywarp.core.pipeline.textures import formats

  raw = np.array([[[float("nan"), float("inf"), float("-inf"), 1e9], [-1e9, 0.5, 65504.0, -65504.0]]], dtype=np.float32)
  f16 = formats.to_float16(raw)
  assert f16.dtype == np.float16
  assert np.all(np.isfinite(f16))
  np.testing.assert_allclose(f16[0, 0], [0.0, 65504.0, -65504.0, 65504.0])
  np.testing.assert_allclose(f16[0, 1], [-65504.0, 0.5, 65504.0, -65504.0])


def test_compose_optics_guards_invalid_specular_ior() -> None:
  """compose_optics clamps non-finite or <= 0 specular_ior to 1.0."""
  from raywarp.core.pipeline.worlds.optics import compose_optics

  with wp.ScopedDevice("cpu"):
    n = 4
    medium = wp.array([[0.0, 0.0, 0.0, 1.5]] * n, dtype=wp.vec4)
    volume = wp.zeros(n, dtype=wp.int32)
    see_alpha = wp.array([0.0] * n, dtype=float)
    transmissive = wp.array([1] * n, dtype=wp.int32)
    doubled = wp.zeros(n, dtype=wp.int32)
    closed = wp.ones(n, dtype=wp.int32)
    chord = wp.zeros(n, dtype=float)
    no_shadow = wp.zeros(n, dtype=wp.int32)
    inst_mat = wp.array([[0, 1, 2, 3]], dtype=int)
    inst_col = wp.array([[[1.0, 1.0, 1.0, 1.0]] * n], dtype=wp.vec4)
    base_col = wp.array([[[1.0, 1.0, 1.0, 0.0]] * n], dtype=wp.vec4)
    spec_ior = wp.array([[1.5, 0.0, -2.0, float("nan")]], dtype=float)
    shadow_out = wp.zeros(n, dtype=wp.vec3)
    optics_out = wp.zeros((n, 1), dtype=wp.vec4)
    twosided_out = wp.zeros(n, dtype=int)

    wp.launch(
      compose_optics,
      dim=(1, n),
      inputs=[
        medium,
        volume,
        see_alpha,
        transmissive,
        doubled,
        closed,
        chord,
        no_shadow,
        inst_mat,
        inst_col,
        base_col,
        spec_ior,
        0,
        0,
        1,
      ],
      outputs=[shadow_out, optics_out, twosided_out],
    )
    opt = optics_out.numpy()[:, 0, 3]
    sh = shadow_out.numpy()
    assert np.all(np.isfinite(opt)) and np.all(np.isfinite(sh))
    np.testing.assert_allclose(opt, [1.5, 1.0, 1.0, 1.0], rtol=1e-6)


def test_profiler_launch_counter_thread_safe_refcount() -> None:
  """Concurrent _LaunchCounter contexts restore wp.launch cleanly without leaking wrappers."""
  from raywarp.core.pipeline.profiler import _LaunchCounter

  orig = wp.launch
  barrier = threading.Barrier(4)
  errors: list[BaseException] = []

  def worker() -> None:
    try:
      barrier.wait(timeout=5.0)
      for _ in range(5):
        with _LaunchCounter() as c:
          assert c.count == 0
    except BaseException as exc:  # noqa: BLE001
      errors.append(exc)

  threads = [threading.Thread(target=worker) for _ in range(4)]
  for t in threads:
    t.start()
  for t in threads:
    t.join(timeout=5.0)
  assert not errors
  assert wp.launch is orig


def test_mujoco_rgba_texels_expands_two_channel_la() -> None:
  """2-channel (L, A) MuJoCo textures expand to (L, L, L, A)."""
  pytest.importorskip("mujoco")
  from raywarp.integrations.mujoco.textures import rgba_texels

  la = np.array([[[42, 128], [200, 10]]], dtype=np.uint8)
  rgba = rgba_texels(la)
  expected = np.array([[[42, 42, 42, 128], [200, 200, 200, 10]]], dtype=np.uint8)
  np.testing.assert_array_equal(rgba, expected)


def test_viewer_display_sanitizes_nan_inf_in_spread_normal_and_uv() -> None:
  """display.view_image handles NaN/Inf in position/motion, normal, and uv."""
  from raywarp.viewer import display

  settings = rw.RenderSettings()
  pos = np.array(
    [[[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]], [[float("nan"), float("inf"), float("-inf")], [2.0, 3.0, 4.0]]],
    dtype=np.float32,
  )
  img_pos = display.view_image("position", {"position": pos}, settings)
  assert img_pos.shape == (2, 2, 3) and img_pos.dtype == np.uint8
  # Valid pixels should span [0, 255], not all-zero from NaN percentile.
  assert img_pos[1, 1].max() > 0

  all_nan = np.full((2, 2, 2), float("nan"), dtype=np.float32)
  img_mot = display.view_image("motion", {"motion": all_nan}, settings)
  assert img_mot.shape == (2, 2, 3) and int(img_mot.max()) == 0

  nrm = np.array([[[float("nan"), float("inf"), float("-inf")], [0.0, 0.0, 1.0]]], dtype=np.float32)
  img_nrm = display.view_image("normal", {"normal": nrm}, settings)
  assert img_nrm.shape == (1, 2, 3) and tuple(img_nrm[0, 0]) == (127, 255, 0)

  uv = np.array([[[float("nan"), float("inf")], [0.25, 0.5]]], dtype=np.float32)
  img_uv = display.view_image("uv", {"uv": uv}, settings)
  assert img_uv.shape == (1, 2, 3) and tuple(img_uv[0, 0]) == (0, 0, 0)


def test_viewer_session_close_clears_loaded() -> None:
  """Session.close() releases the renderer and clears loaded."""
  from raywarp.viewer.scenes import DEMO, catalogue
  from raywarp.viewer.session import Options, Session
  from raywarp.viewer.watch import WATCH

  wp.init()
  WATCH.install()
  session = Session(catalogue([], []), Options(device="cpu", size=(16, 16), base="fast"))
  session.loaded = cast(object, SimpleNamespace())  # pyrefly: ignore[bad-assignment]
  session.close()
  assert session.loaded is None
  assert session.scene_id == DEMO


def test_viewer_stream_joins_reader_and_server_echoes_ws_protocol() -> None:
  """Stream.run joins its reader thread and ViewerServer echoes Sec-WebSocket-Protocol."""
  from raywarp.viewer import websocket as ws_proto
  from raywarp.viewer.scenes import catalogue
  from raywarp.viewer.server import TOKEN_HEADER, WS_PROTOCOL, RenderThread, ViewerServer
  from raywarp.viewer.session import Options, Session
  from raywarp.viewer.stream import Stream
  from raywarp.viewer.watch import WATCH

  wp.init()
  WATCH.install()

  # Stream.run joins reader thread before returning.
  c1, c2 = socket.socketpair()
  try:
    rfile = c1.makefile("rb")
    wfile = c1.makefile("wb")
    stop = threading.Event()
    fake_render = cast(
      RenderThread,
      SimpleNamespace(busy=lambda: None, session=SimpleNamespace(warmer=SimpleNamespace(status=lambda: {"running": False}))),
    )
    stream = Stream(rfile, wfile, fake_render, stop)
    before_names = [t.name for t in threading.enumerate() if t.name == "rw_viewer_stream_read"]
    t = threading.Thread(target=stream.run)
    t.start()
    time.sleep(0.05)
    c2.close()
    t.join(timeout=5.0)
    assert not t.is_alive()
    after_names = [th.name for th in threading.enumerate() if th.name == "rw_viewer_stream_read"]
    assert len(after_names) == len(before_names)
    rfile.close()
    wfile.close()
  finally:
    c1.close()

  # ViewerServer echoes Sec-WebSocket-Protocol for header/subprotocol auth and handles bad cookies.
  token = "test-secret-tok"
  session = Session(catalogue([], []), Options(device="cpu", size=(16, 16), base="fast"))
  srv = ViewerServer(("127.0.0.1", 0), RenderThread(session), token)
  th = threading.Thread(target=srv.serve_forever, daemon=True)
  th.start()
  try:
    host, port = str(srv.server_address[0]), srv.server_address[1]
    for path, extra in (
      ("/api/stream", {TOKEN_HEADER: token, "Sec-WebSocket-Protocol": WS_PROTOCOL}),
      ("/api/stream", {"Sec-WebSocket-Protocol": f"{WS_PROTOCOL}, raywarp-token.{token}", "Cookie": "bad[cookie=value"}),
    ):
      sock = socket.create_connection((host, port), timeout=5.0)
      try:
        req = (
          f"GET {path} HTTP/1.1\r\n"
          f"Host: {host}:{port}\r\n"
          "Upgrade: websocket\r\n"
          "Connection: Upgrade\r\n"
          f"Sec-WebSocket-Key: {ws_proto.new_key()}\r\n"
          "Sec-WebSocket-Version: 13\r\n"
          + "".join(f"{k}: {v}\r\n" for k, v in extra.items())
          + "\r\n"
        )
        sock.sendall(req.encode())
        rf = sock.makefile("rb", buffering=0)
        status_line = rf.readline().decode()
        hdrs: dict[str, str] = {}
        while (line := rf.readline().decode().strip()) != "":
          k, _, v = line.partition(":")
          hdrs[k.strip().lower()] = v.strip()
        rf.close()
        assert " 101 " in status_line
        assert hdrs.get("sec-websocket-protocol") == WS_PROTOCOL
      finally:
        sock.close()
  finally:
    srv.stopping.set()
    srv.shutdown()
    srv.server_close()
    srv.render.close()
    th.join(timeout=5.0)


def test_p2_render_settings_hdr_crlf_weld_large_coords_and_cache_cli_nan(tmp_path: Path) -> None:
  """Regression tests for settings.replace order, HDR CRLF, weld origin, cache CLI nan/inf."""
  from raywarp.cli import cache as cli_cache
  from raywarp.scene.images import hdr
  from raywarp.scene.model.geometry import weld

  # 1. RenderSettings.replace preserves explicit dotted overrides over group mappings.
  s = rw.RenderSettings().replace({"shadows": {"samples": 4, "max_casters": 2}, "shadows.samples": 8})
  assert s.shadows.samples == 8
  assert s.shadows.max_casters == 2

  s2 = rw.RenderSettings().replace({"shadows.samples": 8}, shadows={"samples": 4, "max_casters": 3})
  assert s2.shadows.samples == 8
  assert s2.shadows.max_casters == 3

  # 2. HDR parser supports CRLF line endings.
  rgbe = bytes([128, 64, 32, 129, 255, 0, 0, 128])
  crlf_hdr = b"#?RADIANCE\r\nFORMAT=32-bit_rle_rgbe\r\n\r\n-Y 1 +X 2\r\n" + rgbe
  hdr_path = tmp_path / "crlf.hdr"
  hdr_path.write_bytes(crlf_hdr)
  assert hdr.size(str(hdr_path)) == (1, 2)
  pixels = hdr.read_hdr(hdr_path)
  assert pixels.shape == (1, 2, 3) and np.all(np.isfinite(pixels))

  # 3. weld subtracts origin before quantizing so far-from-origin coordinates do not overflow.
  pts = np.array(
    [
      [1e14, 1e14, 1e14],
      [1e14 + 1e-9, 1e14, 1e14],
      [1e14 + 1.0, 1e14, 1e14],
    ],
    dtype=np.float64,
  )
  first, inverse = weld(pts)
  assert len(first) == 2
  assert inverse[0] == inverse[1] and inverse[0] != inverse[2]

  # 4. CLI cache prune rejects NaN and Inf --max-gb.
  for bad in (float("nan"), float("inf"), float("-inf"), -1.0):
    args = argparse.Namespace(action="prune", root=tmp_path, max_gb=bad)
    with pytest.raises(SystemExit, match="finite"):
      cli_cache.run(args)
  assert math.isfinite(0.0)


def test_cli_record_passes_nworld_to_load(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  """raywarp record forwards --worlds as nworld= to viewer.scenes.load."""
  from raywarp.cli import record as cli_record
  from raywarp.viewer import scenes as viewer_scenes

  seen: list[int] = []

  def fake_load(entry: object, device: object, *, nworld: int = 1) -> object:
    del entry, device
    seen.append(nworld)
    raise RuntimeError("stop-after-load")

  monkeypatch.setattr(viewer_scenes, "load", fake_load)
  scene_file = tmp_path / "model.xml"
  scene_file.write_text("<mujoco/>")
  args = argparse.Namespace(
    scene=scene_file,
    out=tmp_path / "out.mp4",
    frames=2,
    fps=10,
    size=(16, 16),
    worlds=4,
    orbit=360.0,
    settings="fast",
    backend="x264",
    device="cpu",
  )
  with pytest.raises(RuntimeError, match="stop-after-load"):
    cli_record.run(args)
  assert seen == [4]
