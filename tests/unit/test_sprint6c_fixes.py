"""Targeted regression tests for Sprint-6C USD/MaterialX, Simulator, Viewer & Hygiene fixes."""

from __future__ import annotations

import builtins
import math
import socket
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from PIL import Image

import raywarp as rw
from raywarp.core.pipeline.textures import cache as tex_cache
from raywarp.core.pipeline.textures import pool as tex_pool
from raywarp.scene.model import rayw


def _write_png(path: Path, arr: np.ndarray) -> Path:
  Image.fromarray(arr).save(path)
  return path


# 1. UsdPreviewSurface dielectric glass vs coverage alpha-blend -----------------------------------


def test_usd_preview_surface_dielectric_glass_becomes_transmissive(tmp_path: Path) -> None:
  pytest.importorskip("pxr")
  from pxr import Sdf, Usd, UsdGeom, UsdShade

  import raywarp.formats.usd

  stage = Usd.Stage.CreateNew(str(tmp_path / "glass.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  mesh = UsdGeom.Mesh.Define(stage, "/World/Pane")
  mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
  mesh.CreateFaceVertexCountsAttr([4])
  mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])

  def _make_mat(name: str, **vals: float | str | tuple[float, float, float]) -> object:
    mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    s = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/S")
    s.CreateIdAttr("UsdPreviewSurface")
    for k, v in vals.items():
      if isinstance(v, tuple):
        s.CreateInput(k, Sdf.ValueTypeNames.Color3f).Set(v)
      elif isinstance(v, str):
        s.CreateInput(k, Sdf.ValueTypeNames.Token).Set(v)
      else:
        s.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(v))
    mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return mat

  # Smooth dielectric glass (Blender export): opacity < 1, ior > 1.01, roughness < 0.5, metal 0.
  glass = _make_mat("Glass", diffuseColor=(0.9, 0.96, 1.0), opacity=0.15, ior=1.52, roughness=0.02, metallic=0.0)
  # Solid clear glass (unauthored diffuseColor or near-black) -> clear (1, 1, 1) transmission tint.
  solid = _make_mat("SolidGlass", opacity=0.0, ior=1.52, roughness=0.01, metallic=0.0)
  black_glass = _make_mat("BlackGlass", diffuseColor=(0.0, 0.0, 0.0), opacity=0.15, ior=1.5, roughness=0.05, metallic=0.0)
  # Presence mode explicitly requests alpha-coverage BLEND even for smooth dielectric.
  veil = _make_mat("Presence", diffuseColor=(1.0, 1.0, 1.0), opacity=0.3, ior=1.5, roughness=0.05, opacityMode="presence")
  # Rough translucent (default roughness=0.5) stays coverage BLEND.
  rough = _make_mat("Rough", diffuseColor=(0.8, 0.8, 0.8), opacity=0.4, ior=1.5, roughness=0.5)

  for i, m in enumerate((glass, solid, black_glass, veil, rough)):
    q = UsdGeom.Mesh.Define(stage, f"/World/Q{i}")
    q.CreatePointsAttr([(0, 0, i), (1, 0, i), (1, 1, i), (0, 1, i)])
    q.CreateFaceVertexCountsAttr([4])
    q.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(q.GetPrim()).Bind(m)

  builder = raywarp.formats.usd.read(stage)
  mats = {m.name: m for m in builder.materials}

  gm = mats["/World/Looks/Glass"]
  assert gm.transmission_weight == pytest.approx(1.0)
  assert gm.transmission_color == pytest.approx((0.9, 0.96, 1.0))
  assert gm.geometry_opacity == pytest.approx(1.0)
  assert gm.geometry_thin_walled is False
  assert gm.ext.alpha_mode == rw.scene.AlphaMode.OPAQUE

  sm = mats["/World/Looks/SolidGlass"]
  assert sm.transmission_weight == pytest.approx(1.0)
  assert sm.transmission_color == pytest.approx((1.0, 1.0, 1.0))
  assert sm.geometry_thin_walled is False
  assert sm.ext.alpha_mode == rw.scene.AlphaMode.OPAQUE

  bm = mats["/World/Looks/BlackGlass"]
  assert bm.transmission_weight == pytest.approx(1.0)
  assert bm.transmission_color == pytest.approx((1.0, 1.0, 1.0))
  assert bm.geometry_thin_walled is False
  assert bm.ext.alpha_mode == rw.scene.AlphaMode.OPAQUE

  vm = mats["/World/Looks/Presence"]
  assert vm.transmission_weight == 0.0 and vm.geometry_opacity == pytest.approx(0.3)
  assert vm.ext.alpha_mode == rw.scene.AlphaMode.BLEND

  rm = mats["/World/Looks/Rough"]
  assert rm.transmission_weight == 0.0 and rm.geometry_opacity == pytest.approx(0.4)
  assert rm.ext.alpha_mode == rw.scene.AlphaMode.BLEND


# 2. MaterialX UV aliases, MDL 1.11 clamp, UDIM & direct reader -----------------------------------


def test_materialx_uv_aliases_and_mdl_version_clamp(tmp_path: Path) -> None:
  pxr = pytest.importorskip("pxr")
  pytest.importorskip("MaterialX")
  from raywarp.formats.usd.materials import materialx
  from raywarp.scene.model.report import LoadReport

  _write_png(tmp_path / "albedo.png", np.full((2, 2, 3), 200, np.uint8))

  for uv_name, expected_idx in (("UVMap", 0), ("st0", 0), ("map1", 0), ("UVW", 0), ("st_1", 1), ("UVMap.001", 1), ("map2", 1)):
    stage = pxr.Usd.Stage.CreateNew(str(tmp_path / f"uv_{uv_name}.usda"))
    mat = pxr.UsdShade.Material.Define(stage, "/Looks/M")
    surf = pxr.UsdShade.Shader.Define(stage, "/Looks/M/S")
    surf.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
    img = pxr.UsdShade.Shader.Define(stage, "/Looks/M/Img")
    img.CreateIdAttr("ND_image_color3")
    img.CreateInput("file", pxr.Sdf.ValueTypeNames.Asset).Set("albedo.png")
    uv = pxr.UsdShade.Shader.Define(stage, "/Looks/M/UV")
    uv.CreateIdAttr("ND_geompropvalue_vector2")
    uv.CreateInput("geomprop", pxr.Sdf.ValueTypeNames.String).Set(uv_name)
    img.CreateInput("texcoord", pxr.Sdf.ValueTypeNames.Float2).ConnectToSource(
      uv.CreateOutput("out", pxr.Sdf.ValueTypeNames.Float2)
    )
    surf.CreateInput("base_color", pxr.Sdf.ValueTypeNames.Color3f).ConnectToSource(
      img.CreateOutput("out", pxr.Sdf.ValueTypeNames.Color3f)
    )
    mat.CreateSurfaceOutput("mtlx").ConnectToSource(surf.CreateOutput("out", pxr.Sdf.ValueTypeNames.Token))

    report = LoadReport()
    net = materialx.from_shader(surf, report)
    materialx.generate(net, report, surf.GetPrim())
    node = net.document.getNode("UV")
    assert node.getCategory() == "texcoord" and node.getInputValue("index") == expected_idx
    assert not any(k.startswith("mtlx.geomprop:") for k in report.dropped), (uv_name, report.dropped)

  # MDL 1.11+ generated by MaterialX 1.39.6+ clamps cleanly to vendored 1.10.
  src_111 = (
    "mdl 1.11;\n"
    "using ::materialx::stdlib_1_11 import *;\n"
    "using ::materialx::pbrlib_1_11 import *;\n"
    "export material mtlx_material() = material();\n"
  )
  clamped = materialx._clamp_mdl_version(src_111)
  assert "mdl 1.10;" in clamped
  assert "::materialx::stdlib_1_10" in clamped
  assert "::materialx::pbrlib_1_10" in clamped
  assert "1_11" not in clamped


def test_materialx_direct_standard_surface_and_udim_without_materialx_pkg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  pytest.importorskip("pxr")
  from pxr import Sdf, Usd, UsdGeom, UsdShade

  import raywarp.formats.usd

  _write_png(tmp_path / "base.1001.png", np.full((4, 4, 3), (220, 40, 40), np.uint8))
  _write_png(tmp_path / "base.1002.png", np.full((4, 4, 3), (40, 220, 40), np.uint8))

  stage = Usd.Stage.CreateNew(str(tmp_path / "blender_mtlx.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

  def _quad(name: str, mat: object) -> None:
    m = UsdGeom.Mesh.Define(stage, f"/World/{name}")
    m.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("UVMap", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)

  # Glass + SSS + Anisotropy + Sheen Standard Surface with sibling UsdPreviewSurface.
  mat_glass = UsdShade.Material.Define(stage, "/World/Looks/GlassSS")
  ss = UsdShade.Shader.Define(stage, "/World/Looks/GlassSS/SS")
  ss.CreateIdAttr("ND_standard_surface_surfaceshader")
  ss.CreateInput("transmission", Sdf.ValueTypeNames.Float).Set(1.0)
  ss.CreateInput("transmission_color", Sdf.ValueTypeNames.Color3f).Set((0.8, 0.95, 1.0))
  ss.CreateInput("specular_IOR", Sdf.ValueTypeNames.Float).Set(1.52)
  ss.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.03)
  ss.CreateInput("specular_anisotropy", Sdf.ValueTypeNames.Float).Set(0.4)
  ss.CreateInput("subsurface", Sdf.ValueTypeNames.Float).Set(0.25)
  ss.CreateInput("sheen", Sdf.ValueTypeNames.Float).Set(0.5)
  ss.CreateInput("sheen_color", Sdf.ValueTypeNames.Color3f).Set((0.9, 0.7, 0.5))
  mat_glass.CreateSurfaceOutput("mtlx").ConnectToSource(ss.CreateOutput("out", Sdf.ValueTypeNames.Token))
  # Lossy sibling UsdPreviewSurface (opacity=1.0) should NOT win over MaterialX!
  prev = UsdShade.Shader.Define(stage, "/World/Looks/GlassSS/Preview")
  prev.CreateIdAttr("UsdPreviewSurface")
  prev.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((1.0, 1.0, 1.0))
  mat_glass.CreateSurfaceOutput().ConnectToSource(prev.CreateOutput("surface", Sdf.ValueTypeNames.Token))
  _quad("GlassQ", mat_glass)

  # Textured OpenPBR with UDIM + UVMap geompropvalue.
  mat_udim = UsdShade.Material.Define(stage, "/World/Looks/UdimPBR")
  pbr = UsdShade.Shader.Define(stage, "/World/Looks/UdimPBR/PBR")
  pbr.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
  uv = UsdShade.Shader.Define(stage, "/World/Looks/UdimPBR/UV")
  uv.CreateIdAttr("ND_geompropvalue_vector2")
  uv.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set("UVMap")
  img = UsdShade.Shader.Define(stage, "/World/Looks/UdimPBR/Img")
  img.CreateIdAttr("ND_image_color3")
  img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("base.<UDIM>.png")
  img.CreateInput("texcoord", Sdf.ValueTypeNames.Float2).ConnectToSource(
    uv.CreateOutput("out", Sdf.ValueTypeNames.Float2)
  )
  pbr.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(
    img.CreateOutput("out", Sdf.ValueTypeNames.Color3f)
  )
  mat_udim.CreateSurfaceOutput("mtlx").ConnectToSource(pbr.CreateOutput("out", Sdf.ValueTypeNames.Token))
  _quad("UdimQ", mat_udim)
  stage.GetRootLayer().Save()

  # Simulate environment where MaterialX Python package is NOT installed.
  real_import = builtins.__import__

  def _no_mtlx(name: str, *args, **kwargs):
    if name == "MaterialX" or name.startswith("MaterialX.") or name == "raywarp.formats.usd.materials.materialx":
      raise ModuleNotFoundError("No module named 'MaterialX'", name="MaterialX")
    return real_import(name, *args, **kwargs)

  monkeypatch.setattr(builtins, "__import__", _no_mtlx)
  monkeypatch.delitem(sys.modules, "raywarp.formats.usd.materials.materialx", raising=False)

  builder = raywarp.formats.usd.read(str(tmp_path / "blender_mtlx.usda"))
  mats = {m.name: m for m in builder.materials}

  g = mats["/World/Looks/GlassSS"]
  assert g.transmission_weight == pytest.approx(1.0)
  assert g.transmission_color == pytest.approx((0.8, 0.95, 1.0))
  assert g.specular_ior == pytest.approx(1.52)
  assert g.specular_roughness == pytest.approx(0.03)
  assert g.extras is not None
  assert g.extras.specular_roughness_anisotropy == pytest.approx(0.4)
  assert g.extras.subsurface_weight == pytest.approx(0.25)
  assert g.extras.fuzz_weight == pytest.approx(0.5)
  assert g.extras.fuzz_color == pytest.approx((0.9, 0.7, 0.5))

  u = mats["/World/Looks/UdimPBR"]
  ref = u.texture(rw.scene.Slot.BASE_COLOR)
  assert ref is not None
  assert ref.uv_xform[0][0] == pytest.approx(0.5)  # 2-column UDIM atlas (1001, 1002)
  assert ref.uv_xform[1][1] == pytest.approx(1.0)
  assert builder.report.counts["mtlx.image.udim"] >= 1


def test_materialx_udim_scales_texcoord_in_mdl_generator(tmp_path: Path) -> None:
  pxr = pytest.importorskip("pxr")
  pytest.importorskip("MaterialX")
  from raywarp.formats.usd.materials import materialx
  from raywarp.scene.model.report import LoadReport

  _write_png(tmp_path / "tile.1001.png", np.full((2, 2, 3), 180, np.uint8))
  _write_png(tmp_path / "tile.1002.png", np.full((2, 2, 3), 90, np.uint8))

  stage = pxr.Usd.Stage.CreateNew(str(tmp_path / "udim_mtlx.usda"))
  mat = pxr.UsdShade.Material.Define(stage, "/Looks/M")
  surf = pxr.UsdShade.Shader.Define(stage, "/Looks/M/S")
  surf.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
  img = pxr.UsdShade.Shader.Define(stage, "/Looks/M/Img")
  img.CreateIdAttr("ND_image_color3")
  img.CreateInput("file", pxr.Sdf.ValueTypeNames.Asset).Set("tile.<UDIM>.png")
  surf.CreateInput("base_color", pxr.Sdf.ValueTypeNames.Color3f).ConnectToSource(
    img.CreateOutput("out", pxr.Sdf.ValueTypeNames.Color3f)
  )
  mat.CreateSurfaceOutput("mtlx").ConnectToSource(surf.CreateOutput("out", pxr.Sdf.ValueTypeNames.Token))
  stage.GetRootLayer().Save()

  report = LoadReport()
  udims: dict[tuple[str, str], object] = {}
  net = materialx.from_shader(surf, report, udims=udims)  # type: ignore[arg-type]
  assert len(net.udims) == 1
  out = materialx.generate(net, report, surf.GetPrim())
  assert len(out.inputs) == 1
  assert "mtlx.image.udim" not in report.dropped
  assert report.counts["mtlx.image.udim"] == 1


# 3. Auditor 4 P0-1: _authored_first uses _AssetCache ---------------------------------------------


def test_authored_first_uses_asset_cache_for_backslash_and_missing(tmp_path: Path) -> None:
  pytest.importorskip("pxr")
  from pxr import Sdf, Usd, UsdLux

  from raywarp.formats.usd import util

  tex_dir = tmp_path / "textures"
  tex_dir.mkdir()
  target = _write_png(tex_dir / "sky.png", np.full((2, 2, 3), 128, np.uint8))

  stage = Usd.Stage.CreateNew(str(tmp_path / "dome.usda"))
  dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
  dome.CreateTextureFileAttr(Sdf.AssetPath(r"textures\sky.png"))
  missing_dome = UsdLux.DomeLight.Define(stage, "/World/Missing")
  missing_dome.CreateTextureFileAttr(Sdf.AssetPath("textures/does_not_exist.hdr"))
  stage.GetRootLayer().Save()

  with util.asset_cache() as cache:
    resolved = util.asset_value(dome.GetPrim(), ("inputs:texture:file",), Usd.TimeCode.Default())
    missing = util.asset_value(missing_dome.GetPrim(), ("inputs:texture:file",), Usd.TimeCode.Default())
    assert Path(resolved) == target
    assert missing == ""
    assert any(p.endswith("textures/does_not_exist.hdr") for p in cache.missing)


# 4. Auditor 4 P0-2: Non-latlong DomeLight resampled under RTX_LEGACY -----------------------------


def test_non_latlong_dome_under_rtx_legacy_uses_exr_latlong_frame(tmp_path: Path) -> None:
  pxr = pytest.importorskip("pxr")
  import raywarp.formats.usd
  from raywarp.formats.usd.options import Dialect, Options
  from raywarp.formats.usd.stage.lux import _EXR_Z

  _write_png(tmp_path / "ball.png", np.full((8, 8, 3), 200, np.uint8))
  stage = pxr.Usd.Stage.CreateNew(str(tmp_path / "legacy_ball.usda"))
  pxr.UsdGeom.SetStageUpAxis(stage, pxr.UsdGeom.Tokens.z)
  dome = pxr.UsdLux.DomeLight.Define(stage, "/World/Dome")
  dome.CreateTextureFileAttr("ball.png")
  dome.CreateTextureFormatAttr("mirroredBall")
  stage.GetRootLayer().Save()

  scene = raywarp.formats.usd.read(stage, adapter=Options(lux_dialect=Dialect.RTX_LEGACY)).build()
  np.testing.assert_allclose(scene.environments.rotation[0], _EXR_Z, atol=1e-5)


# 5. Auditor 4 P0-4: rw.upload preserves usd.camera_lens ------------------------------------------


def test_upload_preserves_usd_camera_lens_distortion(tmp_path: Path) -> None:
  pxr = pytest.importorskip("pxr")
  import raywarp.formats.usd

  stage = pxr.Usd.Stage.CreateNew(str(tmp_path / "fisheye.usda"))
  pxr.UsdGeom.SetStageUpAxis(stage, pxr.UsdGeom.Tokens.z)
  cam = pxr.UsdGeom.Camera.Define(stage, "/World/FisheyeCam")
  p = cam.GetPrim()
  p.CreateAttribute("omni:lensdistortion:model", pxr.Sdf.ValueTypeNames.Token).Set("opencvFisheye")
  p.CreateAttribute("omni:lensdistortion:opencvFisheye:fx", pxr.Sdf.ValueTypeNames.Float).Set(320.0)
  p.CreateAttribute("omni:lensdistortion:opencvFisheye:fy", pxr.Sdf.ValueTypeNames.Float).Set(320.0)
  p.CreateAttribute("omni:lensdistortion:opencvFisheye:cx", pxr.Sdf.ValueTypeNames.Float).Set(320.0)
  p.CreateAttribute("omni:lensdistortion:opencvFisheye:cy", pxr.Sdf.ValueTypeNames.Float).Set(240.0)
  from pxr import Gf

  p.CreateAttribute("omni:lensdistortion:opencvFisheye:imageSize", pxr.Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(640, 480))
  p.CreateAttribute("omni:lensdistortion:opencvFisheye:k1", pxr.Sdf.ValueTypeNames.Float).Set(-0.08)
  p.CreateAttribute("omni:lensdistortion:opencvFisheye:k2", pxr.Sdf.ValueTypeNames.Float).Set(0.015)

  host = raywarp.formats.usd.read(stage).build()
  gpu = rw.upload(host, device="cpu")
  spec = gpu.cameras["/World/FisheyeCam"]
  assert spec.projection == "fisheye"
  assert spec.distortion is not None
  assert spec.distortion[0] == pytest.approx(-0.08)
  assert spec.distortion[1] == pytest.approx(0.015)


# 6. Auditor 4 P0-10: IPv6 ViewerServer & ?token= rejected on /api/stream -------------------------


def test_viewer_server_ipv6_bind_and_no_query_token_on_stream() -> None:
  from raywarp.viewer import websocket as ws_proto
  from raywarp.viewer.scenes import catalogue
  from raywarp.viewer.server import RenderThread, ViewerServer
  from raywarp.viewer.session import Options, Session
  from raywarp.viewer.watch import WATCH

  WATCH.install()
  session = Session(catalogue([], []), Options(device="cpu", size=(16, 16), base="fast"))
  token = "secret-s6c"
  try:
    srv = ViewerServer(("::1", 0), RenderThread(session), token)
  except OSError as exc:
    pytest.skip(f"IPv6 loopback unavailable in environment: {exc}")
  assert srv.address_family == socket.AF_INET6
  th = threading.Thread(target=srv.serve_forever, daemon=True)
  th.start()
  try:
    host, port = str(srv.server_address[0]), srv.server_address[1]
    # Query-string ?token= must be rejected with 403 even on /api/stream.
    sock = socket.create_connection((host, port), timeout=5.0)
    try:
      req = (
        f"GET /api/stream?token={token} HTTP/1.1\r\n"
        f"Host: [{host}]:{port}\r\n"
        "Upgrade: websocket\r\nConnection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {ws_proto.new_key()}\r\nSec-WebSocket-Version: 13\r\n\r\n"
      )
      sock.sendall(req.encode())
      status = sock.makefile("rb", buffering=0).readline().decode()
      assert " 403 " in status
    finally:
      sock.close()
  finally:
    srv.stopping.set()
    srv.shutdown()
    srv.server_close()
    srv.render.close()


# 7. Auditor 4 P0-11 & P1-3: Newton load_usd world_colors & single _matches -----------------------


def test_newton_load_usd_world_colors_and_single_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  newton = pytest.importorskip("newton")
  pxr = pytest.importorskip("pxr")
  import raywarp.integrations.newton as rw_newton
  from raywarp.integrations.newton import from_usd
  from raywarp.integrations.newton.build import WORLD_COLORS_META

  stage_path = tmp_path / "box.usda"
  stage = pxr.Usd.Stage.CreateNew(str(stage_path))
  pxr.UsdGeom.SetStageUpAxis(stage, pxr.UsdGeom.Tokens.z)
  body_xf = pxr.UsdGeom.Xform.Define(stage, "/Robot/Link")
  pxr.UsdPhysics.RigidBodyAPI.Apply(body_xf.GetPrim())
  pxr.UsdGeom.Cube.Define(stage, "/Robot/Link/Visual").CreateSizeAttr(0.2)
  stage.GetRootLayer().Save()

  builder = newton.ModelBuilder()
  for w, rgb in enumerate(((0.9, 0.1, 0.1), (0.1, 0.2, 0.9))):
    builder.begin_world()
    b = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()), label=f"/env_{w}/Robot/Link")
    builder.add_shape_box(b, hx=0.1, hy=0.1, hz=0.1, label=f"/env_{w}/Robot/Link/Visual")
    # Non-USD procedural shape with differing color per world!
    builder.add_shape_sphere(-1, radius=0.2, color=rgb, label=f"marker_{w}")
    builder.end_world()
  model = builder.finalize(device="cpu")

  match_calls = 0
  real_matches = from_usd._matches

  def _counted_matches(*args: object, **kwargs: object) -> object:
    nonlocal match_calls
    match_calls += 1
    return real_matches(*args, **kwargs)  # type: ignore[arg-type]

  monkeypatch.setattr(from_usd, "_matches", _counted_matches)

  host = rw_newton.load_usd(model, str(stage_path), cache=None)
  assert match_calls == 1
  assert WORLD_COLORS_META in host.meta
  # Non-USD procedural shape sits at index nusd * copies = 1 * 1 = 1.
  assert host.meta[WORLD_COLORS_META] == [1]


# 8. Auditor 4 P1-2: Newton SensorCamera defers GPU upload ----------------------------------------


def test_newton_sensor_camera_defers_scene_upload(monkeypatch: pytest.MonkeyPatch) -> None:
  newton = pytest.importorskip("newton")
  from raywarp.integrations.newton.sensor import SensorCamera
  from raywarp.integrations.newton.sensor import camera as cam_mod

  b = newton.ModelBuilder()
  b.add_shape_sphere(-1, radius=0.3)
  model = b.finalize(device="cpu")

  uploads = 0
  real_scene = cam_mod.newton_scene

  def _counted_scene(*args, **kwargs):
    nonlocal uploads
    uploads += 1
    return real_scene(*args, **kwargs)

  monkeypatch.setattr(cam_mod, "newton_scene", _counted_scene)
  sensor = SensorCamera(model)
  sensor.create_default_light()
  assert uploads == 0  # deferred until first update()!


# 9. Auditor 4 P0-12: OpenFly horizontal fov -> vertical fovy -------------------------------------


def test_openfly_converts_horizontal_fov_to_vertical_fovy() -> None:
  from raywarp.integrations.openfly import RaywarpOpenFlyBridge

  builder = rw.SceneBuilder()
  mat = builder.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  builder.add_instance("sphere", material=mat, size=(0.5, 0, 0), xform=np.c_[np.eye(3), [3.0, 0.0, 0.0]])
  gpu = rw.upload(builder.build().with_lighting(rw.Lighting.studio()), device="cpu")
  with RaywarpOpenFlyBridge(gpu, resolution=(640, 480), fov=90.0) as bridge:
    expected_fovy = math.degrees(2.0 * math.atan(math.tan(math.radians(45.0)) * (480.0 / 640.0)))
    assert bridge.renderer.cameras[0].fovy == pytest.approx(expected_fovy, rel=1e-5)


# 10. Auditor 4 P1-7: NvencEncoder.close aborts muxers on exception -------------------------------


def test_nvenc_encoder_close_aborts_muxers_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
  from raywarp.video import encoders

  aborted: list[object] = []
  monkeypatch.setattr(encoders, "_abort_all", lambda muxers: aborted.append(list(muxers)))

  class _BoomSession:
    def EndEncode(self) -> bytes:
      raise RuntimeError("nvenc flush failed")

  enc = object.__new__(encoders.NvencEncoder)
  enc.sessions = [_BoomSession()]
  enc.muxers = [types.SimpleNamespace(proc=None)]  # type: ignore[assignment]
  with pytest.raises(RuntimeError, match="nvenc flush failed"):
    enc.close()
  assert len(aborted) == 1 and len(aborted[0]) == 1  # type: ignore[arg-type]
  assert enc.sessions == []


# 11. Auditor 4 P1-4: bake_specular_workflow computes conversion once -----------------------------


def test_bake_specular_workflow_computes_conversion_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  pxr = pytest.importorskip("pxr")
  import raywarp.formats.usd
  from raywarp.formats.usd.materials import preview

  _write_png(tmp_path / "diff.png", np.full((4, 4, 3), 180, np.uint8))
  _write_png(tmp_path / "spec.png", np.full((4, 4, 3), 240, np.uint8))
  stage = pxr.Usd.Stage.CreateNew(str(tmp_path / "spec.usda"))
  mat = pxr.UsdShade.Material.Define(stage, "/Looks/M")
  s = pxr.UsdShade.Shader.Define(stage, "/Looks/M/S")
  s.CreateIdAttr("UsdPreviewSurface")
  s.CreateInput("useSpecularWorkflow", pxr.Sdf.ValueTypeNames.Int).Set(1)
  for name, file in (("diffuseColor", "diff.png"), ("specularColor", "spec.png")):
    t = pxr.UsdShade.Shader.Define(stage, f"/Looks/M/{name}")
    t.CreateIdAttr("UsdUVTexture")
    t.CreateInput("file", pxr.Sdf.ValueTypeNames.Asset).Set(file)
    s.CreateInput(name, pxr.Sdf.ValueTypeNames.Color3f).ConnectToSource(t.ConnectableAPI(), "rgb")
  mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
  q = pxr.UsdGeom.Mesh.Define(stage, "/Q")
  q.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
  q.CreateFaceVertexCountsAttr([4])
  q.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
  pxr.UsdShade.MaterialBindingAPI.Apply(q.GetPrim()).Bind(mat)

  calls = 0
  real_fn = preview.specular_to_metallic_arrays

  def _counted(*args: object, **kwargs: object) -> object:
    nonlocal calls
    calls += 1
    return real_fn(*args, **kwargs)  # type: ignore[arg-type]

  monkeypatch.setattr(preview, "specular_to_metallic_arrays", _counted)
  raywarp.formats.usd.read(stage).build(threads=1)
  assert calls == 1


# 12. Auditor 4 P1-6: collection-bound materials collected into shade.bound -----------------------


def test_stage_reader_collects_collection_bound_materials_for_prefetch(tmp_path: Path) -> None:
  pxr = pytest.importorskip("pxr")
  from raywarp.formats.usd.materials.mdl.baker import SdkBaker
  from raywarp.formats.usd.options import Options
  from raywarp.formats.usd.stage.reader import StageReader

  stage = pxr.Usd.Stage.CreateNew(str(tmp_path / "coll.usda"))
  world = pxr.UsdGeom.Xform.Define(stage, "/World").GetPrim()
  q = pxr.UsdGeom.Mesh.Define(stage, "/World/Q")
  q.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
  q.CreateFaceVertexCountsAttr([4])
  q.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
  mat = pxr.UsdShade.Material.Define(stage, "/World/Looks/ColMat")
  col = pxr.Usd.CollectionAPI.Apply(world, "things")
  col.CreateIncludesRel().AddTarget("/World/Q")
  pxr.UsdShade.MaterialBindingAPI.Apply(world).Bind(col, mat, "things")

  with SdkBaker(cache_dir=None) as baker:
    reader = StageReader(stage, options=Options(), baker=baker, max_texture_size=None)
    reader._scan()
    assert pxr.Sdf.Path("/World/Looks/ColMat") in reader.shade.bound


# 13. Fresh Clean-Release Hygiene: version constants reset to 1 / "sdk1" --------------------------


def test_fresh_release_version_constants() -> None:
  from raywarp.formats.usd import version as usd_version
  from raywarp.formats.usd.materials.mdl import bake as mdl_bake
  from raywarp.integrations.mujoco import textures as mj_textures

  assert rayw.VERSION == 2
  assert usd_version.CONVERTER == 4
  assert mdl_bake._KEY_VERSION == "sdk1"
  assert tex_cache.TEXEL_FORMAT == 1
  assert tex_pool._ENTRY_FORMAT == 1
  assert mj_textures._ENTRY_FORMAT == 1
  assert isinstance(SimpleNamespace(), SimpleNamespace)
