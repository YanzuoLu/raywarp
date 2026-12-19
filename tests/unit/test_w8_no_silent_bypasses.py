"""Regression tests for W8-NoBypass: core `pillow`, fail-loud MaterialX & sound `mtlx_direct`,
visible MDL/MaterialX compile errors, fail-loud missing OpenEXR/PIL, deterministic `.rayw`
compression codec, and explicit `LoadReport` drops/approximations in glTF & Blender."""

from __future__ import annotations

import base64
import builtins
import importlib.util
import json
import sys
import tomllib
import types
import zlib
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from PIL import Image

import raywarp as rw
from raywarp.formats import blend as blend_fmt
from raywarp.formats.gltf import to_scene as gltf_to_scene
from raywarp.scene.images import decode as imaging
from raywarp.scene.images import exr
from raywarp.scene.model import rayw

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Core `pillow` dependency in `pyproject.toml`
# ---------------------------------------------------------------------------


def test_pyproject_pillow_in_core_dependencies_and_extras_clean() -> None:
  cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
  core_deps = cfg["project"]["dependencies"]
  extras = cfg["project"]["optional-dependencies"]

  assert "pillow" in core_deps
  assert "numpy" in core_deps
  assert any(d.startswith("warp-lang") for d in core_deps)

  for extra_name in ("newton", "usd", "gltf", "viewer"):
    assert extra_name in extras, f"extra {extra_name!r} must stay defined for backwards compatibility"
    assert "pillow" not in extras[extra_name], f"redundant pillow in extra {extra_name!r}"

  assert "materialx==1.39.5" in extras["usd"]
  assert any(d.startswith("openexr") for d in extras["usd"])
  assert extras["gltf"] == []
  assert extras["viewer"] == []


# ---------------------------------------------------------------------------
# 2. Fail-Loud MaterialX + Sound `mtlx_direct.can_convert()` + No Silent MDL Fallback
# ---------------------------------------------------------------------------


def _block_materialx(monkeypatch: pytest.MonkeyPatch) -> None:
  real_import = builtins.__import__

  def _no_mtlx(name: str, *args: object, **kwargs: object) -> object:
    if name == "MaterialX" or name.startswith("MaterialX.") or name == "raywarp.formats.usd.materials.materialx":
      raise ModuleNotFoundError("No module named 'MaterialX'", name="MaterialX")
    return real_import(name, *args, **kwargs)  # pyrefly: ignore[bad-argument-type]

  monkeypatch.setattr(builtins, "__import__", _no_mtlx)
  monkeypatch.delitem(sys.modules, "raywarp.formats.usd.materials.materialx", raising=False)


def _write_tiny_png(path: Path) -> Path:
  Image.fromarray(np.full((4, 4, 3), 180, dtype=np.uint8), mode="RGB").save(path)
  return path


def test_select_has_no_silent_fallbacks_and_raises_import_error_without_materialx(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  pxr = pytest.importorskip("pxr")
  import raywarp.formats.usd as usd
  from raywarp.formats.usd.materials import select

  assert not hasattr(select, "_WARNED_NO_MATERIALX")
  assert not hasattr(select, "_mdl_fallback_inputs")

  stage = pxr.Usd.Stage.CreateNew(str(tmp_path / "mtlx_no_pkg.usda"))
  pxr.UsdGeom.SetStageUpAxis(stage, pxr.UsdGeom.Tokens.z)
  mesh = pxr.UsdGeom.Mesh.Define(stage, "/Q")
  mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
  mesh.CreateFaceVertexCountsAttr([4])
  mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])

  # Unsupported ND_* shader + sibling UsdPreviewSurface must NOT silently fall back to preview!
  mat = pxr.UsdShade.Material.Define(stage, "/Looks/M")
  sh = pxr.UsdShade.Shader.Define(stage, "/Looks/M/GltfPbr")
  sh.CreateIdAttr("ND_gltf_pbr_surfaceshader")
  sh.CreateInput("base_color", pxr.Sdf.ValueTypeNames.Color3f).Set((0.8, 0.2, 0.1))
  mat.CreateSurfaceOutput("mtlx").ConnectToSource(sh.CreateOutput("out", pxr.Sdf.ValueTypeNames.Token))
  prev = pxr.UsdShade.Shader.Define(stage, "/Looks/M/Preview")
  prev.CreateIdAttr("UsdPreviewSurface")
  prev.CreateInput("diffuseColor", pxr.Sdf.ValueTypeNames.Color3f).Set((0.2, 0.2, 0.2))
  mat.CreateSurfaceOutput().ConnectToSource(prev.CreateOutput("surface", pxr.Sdf.ValueTypeNames.Token))
  pxr.UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
  stage.GetRootLayer().Save()

  _block_materialx(monkeypatch)
  with pytest.raises(ImportError, match=r"ND_gltf_pbr_surfaceshader.*materialx.*raywarp\[usd\]"):
    usd.read(stage)


def test_mtlx_direct_can_convert_is_sound_for_uv_nodes_address_modes_and_unhandled_inputs(
  tmp_path: Path,
) -> None:
  pxr = pytest.importorskip("pxr")
  from raywarp.formats.usd.materials import mtlx_direct

  tex = _write_tiny_png(tmp_path / "albedo.png")
  stage = pxr.Usd.Stage.CreateInMemory()

  def _make_tex_shader(
    name: str,
    *,
    uv_node_id: str | None = None,
    uv_inputs: dict[str, tuple[object, object]] | None = None,
    img_inputs: dict[str, tuple[object, object]] | None = None,
    chain_place2d: int = 0,
  ) -> object:
    surf = pxr.UsdShade.Shader.Define(stage, f"/{name}/S")
    surf.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
    img = pxr.UsdShade.Shader.Define(stage, f"/{name}/Img")
    img.CreateIdAttr("ND_image_color3")
    img.CreateInput("file", pxr.Sdf.ValueTypeNames.Asset).Set(pxr.Sdf.AssetPath(str(tex)))
    for k, (vt, val) in (img_inputs or {}).items():
      img.CreateInput(k, vt).Set(val)
    if chain_place2d > 0:
      prev_out = None
      for i in range(chain_place2d):
        p = pxr.UsdShade.Shader.Define(stage, f"/{name}/P{i}")
        p.CreateIdAttr("ND_place2d_vector2")
        if prev_out is not None:
          p.CreateInput("texcoord", pxr.Sdf.ValueTypeNames.Float2).ConnectToSource(prev_out)
        prev_out = p.CreateOutput("out", pxr.Sdf.ValueTypeNames.Float2)
      assert prev_out is not None
      img.CreateInput("texcoord", pxr.Sdf.ValueTypeNames.Float2).ConnectToSource(prev_out)
    elif uv_node_id is not None:
      uv = pxr.UsdShade.Shader.Define(stage, f"/{name}/UV")
      uv.CreateIdAttr(uv_node_id)
      for k, (vt, val) in (uv_inputs or {}).items():
        uv.CreateInput(k, vt).Set(val)
      img.CreateInput("texcoord", pxr.Sdf.ValueTypeNames.Float2).ConnectToSource(
        uv.CreateOutput("out", pxr.Sdf.ValueTypeNames.Float2)
      )
    surf.CreateInput("base_color", pxr.Sdf.ValueTypeNames.Color3f).ConnectToSource(
      img.CreateOutput("out", pxr.Sdf.ValueTypeNames.Color3f)
    )
    return surf

  # 1. Valid UV cases remain directly convertible.
  assert mtlx_direct.can_convert(_make_tex_shader("ok_tc0", uv_node_id="ND_texcoord_vector2"))
  assert mtlx_direct.can_convert(
    _make_tex_shader("ok_tc1", uv_node_id="ND_texcoord_vector2", uv_inputs={"index": (pxr.Sdf.ValueTypeNames.Int, 1)})
  )
  assert mtlx_direct.can_convert(
    _make_tex_shader("ok_wrap", img_inputs={"uaddressmode": (pxr.Sdf.ValueTypeNames.String, "clamp")})
  )

  # 2. Exceeding _MAX_DEPTH returns False (never silently defaults to identity UV).
  assert not mtlx_direct.can_convert(_make_tex_shader("deep_uv", chain_place2d=mtlx_direct._MAX_DEPTH + 1))

  # 3. Unrecognized UV nodes return False.
  for bad_uv in (
    "ND_multiply_vector2",
    "ND_add_vector2",
    "ND_rotate2d_vector2",
    "ND_position_vector3",
    "ND_triplanarprojection_color3",
  ):
    assert not mtlx_direct.can_convert(_make_tex_shader(f"bad_{bad_uv}", uv_node_id=bad_uv)), bad_uv

  # 4. ND_texcoord with index >= 2 or < 0 returns False.
  assert not mtlx_direct.can_convert(
    _make_tex_shader("tc2", uv_node_id="ND_texcoord_vector2", uv_inputs={"index": (pxr.Sdf.ValueTypeNames.Int, 2)})
  )
  assert not mtlx_direct.can_convert(
    _make_tex_shader("tc_neg", uv_node_id="ND_texcoord_vector2", uv_inputs={"index": (pxr.Sdf.ValueTypeNames.Int, -1)})
  )

  # 5. Unrecognized geompropvalue returns False.
  assert not mtlx_direct.can_convert(
    _make_tex_shader(
      "bad_gp", uv_node_id="ND_geompropvalue_vector2", uv_inputs={"geomprop": (pxr.Sdf.ValueTypeNames.String, "UV2")}
    )
  )

  # 6. Unknown uaddressmode / vaddressmode returns False (never silently assumes REPEAT).
  assert not mtlx_direct.can_convert(
    _make_tex_shader("bad_uaddr", img_inputs={"uaddressmode": (pxr.Sdf.ValueTypeNames.String, "border_invalid")})
  )
  assert not mtlx_direct.can_convert(
    _make_tex_shader("bad_vaddr", img_inputs={"vaddressmode": (pxr.Sdf.ValueTypeNames.String, "decal")})
  )

  # 7. Unhandled authored inputs on OpenPBR / Standard Surface / Unlit return False.
  unhandled_cases = [
    ("ND_open_pbr_surface_surfaceshader", "geometry_tangent", pxr.Sdf.ValueTypeNames.Float3, (1.0, 0.0, 0.0)),
    ("ND_open_pbr_surface_surfaceshader", "coat_roughness_anisotropy", pxr.Sdf.ValueTypeNames.Float, 0.5),
    ("ND_standard_surface_surfaceshader", "coat_anisotropy", pxr.Sdf.ValueTypeNames.Float, 0.5),
    ("ND_standard_surface_surfaceshader", "coat_rotation", pxr.Sdf.ValueTypeNames.Float, 0.25),
    ("ND_standard_surface_surfaceshader", "subsurface_type", pxr.Sdf.ValueTypeNames.String, "diffusion"),
    ("ND_standard_surface_surfaceshader", "transmission_extra_roughness", pxr.Sdf.ValueTypeNames.Float, 0.2),
    ("ND_surface_unlit", "transmission_color", pxr.Sdf.ValueTypeNames.Color3f, (0.5, 0.5, 0.5)),
    ("ND_surface_unlit", "base_color", pxr.Sdf.ValueTypeNames.Color3f, (1.0, 0.0, 0.0)),
  ]
  for shader_id, inp_name, vt, val in unhandled_cases:
    st = pxr.Usd.Stage.CreateInMemory()
    sh = pxr.UsdShade.Shader.Define(st, "/S")
    sh.CreateIdAttr(shader_id)
    sh.CreateInput(inp_name, vt).Set(val)
    assert not mtlx_direct.can_convert(sh), f"{shader_id}.{inp_name} must not be silently ignored"

  # 8. Unauthored (declared-only) inputs and `ext:` / `geometry_detail_normal` still convert.
  st_ok = pxr.Usd.Stage.CreateInMemory()
  sh_ok = pxr.UsdShade.Shader.Define(st_ok, "/S")
  sh_ok.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
  sh_ok.CreateInput("base_color", pxr.Sdf.ValueTypeNames.Color3f).Set((0.5, 0.5, 0.5))
  sh_ok.CreateInput("geometry_tangent", pxr.Sdf.ValueTypeNames.Float3)  # declared without value/connection
  sh_ok.CreateInput("ext:wrap", pxr.Sdf.ValueTypeNames.Float).Set(0.25)
  assert mtlx_direct.can_convert(sh_ok)


# ---------------------------------------------------------------------------
# 3. Fail-Loud Missing `OpenEXR` / `PIL` in `exr.py` and `decode.py`
# ---------------------------------------------------------------------------


def test_missing_openexr_and_pil_raise_import_error_loudly(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  exr_path = tmp_path / "env.exr"
  exr_path.write_bytes(b"\x76\x2f\x31\x01")  # EXR magic header
  png_path = _write_tiny_png(tmp_path / "albedo.png")

  # Missing OpenEXR raises ImportError in exr._require, decode.probe, and decode.decode_base.
  real_find_spec = importlib.util.find_spec
  monkeypatch.setattr(
    importlib.util, "find_spec", lambda name, *a: None if name == "OpenEXR" else real_find_spec(name, *a)
  )
  with pytest.raises(ImportError, match=r"OpenEXR.*raywarp\[usd\]"):
    exr.read_header(str(exr_path))
  with pytest.raises(ImportError, match=r"OpenEXR.*raywarp\[usd\]"):
    exr.decode(str(exr_path))
  with pytest.raises(ImportError, match=r"OpenEXR.*raywarp\[usd\]"):
    imaging.probe(imaging.ImageSource(path=str(exr_path)))
  fake_info = imaging.ImageInfo(width=2, height=2, channels=4, pixel=rw.scene.PixelType.F32)
  with pytest.raises(ImportError, match=r"OpenEXR.*raywarp\[usd\]"):
    imaging.decode_base(imaging.ImageSource(path=str(exr_path)), fake_info)

  # Missing PIL raises ImportError (never swallowed into 1x1 mid-grey) in probe and decode_base.
  monkeypatch.undo()
  real_import = builtins.__import__

  def _no_pil(name: str, *args: object, **kwargs: object) -> object:
    if name == "PIL" or name.startswith("PIL."):
      raise ModuleNotFoundError("No module named 'PIL'", name="PIL")
    return real_import(name, *args, **kwargs)  # pyrefly: ignore[bad-argument-type]

  monkeypatch.setattr(builtins, "__import__", _no_pil)
  with pytest.raises(ImportError, match="PIL"):
    imaging.probe(imaging.ImageSource(path=str(png_path)))
  u8_info = imaging.ImageInfo(width=4, height=4, channels=4, pixel=rw.scene.PixelType.U8)
  with pytest.raises(ImportError, match="PIL"):
    imaging.decode_base(imaging.ImageSource(path=str(png_path)), u8_info, png_path.read_bytes())

  # Corrupt/missing files still degrade gracefully (OSError/ValueError) when decoders exist.
  monkeypatch.undo()
  missing_info = imaging.probe(imaging.ImageSource(path=str(tmp_path / "does_not_exist.png")))
  assert missing_info.error
  assert (missing_info.width, missing_info.height) == (1, 1)


# ---------------------------------------------------------------------------
# 4. Deterministic `.rayw` Compression Codec (`rayw.py`)
# ---------------------------------------------------------------------------


def _compressed_codec(path: Path, array_name: str) -> object:
  hdr = rayw.read_header(path)
  compressed = hdr["compressed"]
  assert isinstance(compressed, dict)
  entry = compressed[array_name]
  assert isinstance(entry, dict)
  return entry["codec"]


def test_rayw_compress_true_and_auto_always_use_portable_zlib_even_when_lz4_installed(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  def fake_compress(src: bytes | memoryview, *, store_size: bool = True) -> bytes:
    assert store_size is False
    return zlib.compress(bytes(src), level=1)

  def fake_decompress(src: bytes | memoryview, *, uncompressed_size: int = 0) -> bytes:
    out = zlib.decompress(bytes(src))
    assert len(out) == uncompressed_size
    return out

  monkeypatch.setattr(rayw, "_lz4_block_fns", lambda: (fake_compress, fake_decompress))

  arr = np.repeat(np.arange(1024).astype(np.int32), 32)
  modes: tuple[bool | Literal["auto", "zlib"], ...] = (True, "auto", "zlib")
  for mode in modes:
    p = tmp_path / f"mode_{mode}.rayw"
    rayw.save(p, {"arr": arr}, dict, compress=mode)
    assert _compressed_codec(p, "arr") == rayw.CODEC_ZLIB

  # Explicit compress="lz4" still uses CODEC_LZ4 when installed.
  p_lz4 = tmp_path / "mode_lz4.rayw"
  rayw.save(p_lz4, {"arr": arr}, dict, compress="lz4")
  assert _compressed_codec(p_lz4, "arr") == rayw.CODEC_LZ4


# ---------------------------------------------------------------------------
# 5. Explicit `LoadReport.dropped` in glTF (`to_scene.py`)
# ---------------------------------------------------------------------------


def _minimal_gltf_dict() -> dict[str, object]:
  pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32).tobytes()
  uri = "data:application/octet-stream;base64," + base64.b64encode(pos).decode("ascii")
  return {
    "asset": {"version": "2.0"},
    "buffers": [{"uri": uri, "byteLength": len(pos)}],
    "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
    "accessors": [
      {
        "bufferView": 0,
        "componentType": 5126,
        "count": 3,
        "type": "VEC3",
        "min": [0.0, 0.0, 0.0],
        "max": [1.0, 1.0, 0.0],
      }
    ],
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
    "materials": [{"name": "M0"}],
    "nodes": [{"name": "N0", "mesh": 0}],
    "scenes": [{"nodes": [0]}],
    "scene": 0,
  }


def test_gltf_reports_failed_spec_gloss_sheen_and_unsupported_optional_extensions(tmp_path: Path) -> None:
  doc = _minimal_gltf_dict()
  doc["extensionsUsed"] = [
    "KHR_materials_pbrSpecularGlossiness",
    "KHR_materials_sheen",
    "KHR_materials_dispersion",
    "KHR_materials_diffuse_transmission",
    "EXT_mesh_gpu_instancing",
  ]
  doc["images"] = [{"uri": "missing_external_tex.png"}]
  doc["textures"] = [{"source": 0}]
  materials = doc["materials"]
  assert isinstance(materials, list) and isinstance(materials[0], dict)
  materials[0]["extensions"] = {
    "KHR_materials_pbrSpecularGlossiness": {"diffuseTexture": {"index": 0}},
    "KHR_materials_sheen": {
      "sheenColorFactor": [1.0, 1.0, 1.0],
      "sheenRoughnessFactor": 0.5,
      "sheenRoughnessTexture": {"index": 0},
    },
    "KHR_materials_dispersion": {"dispersion": 0.4},
    "KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 0.5},
  }
  nodes = doc["nodes"]
  assert isinstance(nodes, list) and isinstance(nodes[0], dict)
  nodes[0]["extensions"] = {"EXT_mesh_gpu_instancing": {"attributes": {}}}
  path = tmp_path / "drops.gltf"
  path.write_text(json.dumps(doc), encoding="utf-8")

  builder = gltf_to_scene.read(path)
  dropped = builder.report.dropped
  assert dropped["gltf.KHR_materials_pbrSpecularGlossiness.bake_failed"] == 1
  assert dropped["gltf.KHR_materials_sheen.sheenRoughnessTexture"] == 1
  assert dropped["gltf.extension.unsupported:KHR_materials_dispersion"] == 1
  assert dropped["gltf.extension.unsupported:KHR_materials_diffuse_transmission"] == 1
  assert dropped["gltf.extension.unsupported:EXT_mesh_gpu_instancing"] == 1
  assert dropped["gltf.material.extension.unsupported:KHR_materials_dispersion"] == 1
  assert dropped["gltf.material.extension.unsupported:KHR_materials_diffuse_transmission"] == 1
  assert dropped["gltf.node.extension.unsupported:EXT_mesh_gpu_instancing"] == 1


# ---------------------------------------------------------------------------
# 6. Explicit `LoadReport.dropped` / `approximated` in Blender (`_blend_export.py` & `blend.py`)
# ---------------------------------------------------------------------------


def _load_blend_export_mod() -> types.ModuleType:
  fake_bpy = types.ModuleType("bpy")
  fake_bpy.path = types.SimpleNamespace(abspath=lambda p: p)  # pyrefly: ignore[missing-attribute]
  fake_mathutils = types.ModuleType("mathutils")
  prev_bpy, prev_mu = sys.modules.get("bpy"), sys.modules.get("mathutils")
  sys.modules["bpy"] = fake_bpy
  sys.modules["mathutils"] = fake_mathutils
  try:
    spec = importlib.util.spec_from_file_location("_blend_export_w8", blend_fmt._EXPORTER_PATH)  # noqa: SLF001
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
  finally:
    if prev_bpy is None:
      sys.modules.pop("bpy", None)
    else:
      sys.modules["bpy"] = prev_bpy
    if prev_mu is None:
      sys.modules.pop("mathutils", None)
    else:
      sys.modules["mathutils"] = prev_mu


class _FakeSock:
  def __init__(self, name: str, default: object = 0.0, link: object = None) -> None:
    self.name = name
    self.default_value = default
    self.links = [link] if link is not None else []
    self.is_linked = link is not None


class _FakeLink:
  def __init__(self, from_node: object, from_socket: object = None) -> None:
    self.from_node = from_node
    self.from_socket = from_socket or _FakeSock("Out")


class _FakeInputs(dict[str, _FakeSock]):
  def __getitem__(self, key: str | int) -> _FakeSock:
    if isinstance(key, int):
      return list(self.values())[key]
    return super().__getitem__(key)


class _FakeNode:
  def __init__(self, ntype: str, inputs: dict[str, _FakeSock] | None = None, **extra: object) -> None:
    self.type = ntype
    self.inputs = _FakeInputs(inputs or {})
    for k, v in extra.items():
      setattr(self, k, v)


def test_blend_export_and_parse_forward_dropped_nodes_shaders_and_colorramp_approx(tmp_path: Path) -> None:
  mod = _load_blend_export_mod()
  extract_mat = mod._extract_material
  diag: dict[str, list[dict[str, str]]] = {"dropped": [], "approximated": []}

  # Material 1: Principled BSDF with TEX_NOISE, CURVE_RGB, non-alpha MATH, and VALTORGB ColorRamp.
  noise = _FakeNode("TEX_NOISE")
  curve = _FakeNode("CURVE_RGB")
  math_mul = _FakeNode("MATH", operation="MULTIPLY")
  ramp = _FakeNode(
    "VALTORGB",
    color_ramp=types.SimpleNamespace(
      elements=[
        types.SimpleNamespace(color=(0.1, 0.2, 0.3, 1.0)),
        types.SimpleNamespace(color=(0.4, 0.5, 0.6, 1.0)),
        types.SimpleNamespace(color=(0.7, 0.8, 0.9, 1.0)),
      ]
    ),
  )
  bsdf = _FakeNode(
    "BSDF_PRINCIPLED",
    {
      "Base Color": _FakeSock("Base Color", [0.8, 0.8, 0.8, 1.0], link=_FakeLink(curve)),
      "Roughness": _FakeSock("Roughness", 0.5, link=_FakeLink(noise)),
      "Metallic": _FakeSock("Metallic", 0.0, link=_FakeLink(math_mul)),
      "Emission Color": _FakeSock("Emission Color", [0.0, 0.0, 0.0, 1.0], link=_FakeLink(ramp)),
    },
  )
  out1 = _FakeNode("OUTPUT_MATERIAL", {"Surface": _FakeSock("Surface", None, link=_FakeLink(bsdf))}, is_active_output=True)
  mat1 = types.SimpleNamespace(
    name="ProceduralMat",
    diffuse_color=(0.8, 0.8, 0.8, 1.0),
    metallic=0.0,
    roughness=0.5,
    use_nodes=True,
    node_tree=types.SimpleNamespace(nodes=[noise, curve, math_mul, ramp, bsdf, out1]),
  )

  # Material 2: Non-Principled/Emission surface shaders (BSDF_GLASS and MIX_SHADER).
  glass = _FakeNode("BSDF_GLASS", {"Color": _FakeSock("Color", [0.9, 0.95, 1.0, 1.0])})
  out2 = _FakeNode("OUTPUT_MATERIAL", {"Surface": _FakeSock("Surface", None, link=_FakeLink(glass))}, is_active_output=True)
  mat2 = types.SimpleNamespace(
    name="GlassMat",
    diffuse_color=(1.0, 1.0, 1.0, 1.0),
    use_nodes=True,
    node_tree=types.SimpleNamespace(nodes=[glass, out2]),
  )

  mix_sh = _FakeNode("MIX_SHADER")
  out3 = _FakeNode("OUTPUT_MATERIAL", {"Surface": _FakeSock("Surface", None, link=_FakeLink(mix_sh))}, is_active_output=True)
  mat3 = types.SimpleNamespace(
    name="MixMat",
    diffuse_color=(0.5, 0.5, 0.5, 1.0),
    use_nodes=True,
    node_tree=types.SimpleNamespace(nodes=[mix_sh, out3]),
  )

  m1 = extract_mat(mat1, tmp_path / "textures", {}, diag=diag)
  m2 = extract_mat(mat2, tmp_path / "textures", {}, diag=diag)
  m3 = extract_mat(mat3, tmp_path / "textures", {}, diag=diag)

  # Write synthetic manifest with the collected diagnostics and parse via `blend.parse_export`.
  export_dir = tmp_path / "export"
  export_dir.mkdir()
  manifest = {
    "format": "raywarp-blend-v1",
    "blender_version": "4.2.0",
    "materials": [m1, m2, m3],
    "meshes": [],
    "instances": [],
    "lights": [],
    "cameras": [],
    "world": None,
    "dropped": diag["dropped"],
    "approximated": diag["approximated"],
  }
  (export_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

  builder = blend_fmt.parse_export(export_dir)
  assert builder.report.dropped["blend.node.CURVE_RGB"] == 1
  assert builder.report.dropped["blend.node.TEX_NOISE"] == 1
  assert builder.report.dropped["blend.node.MATH"] == 1
  assert builder.report.dropped["blend.shader.BSDF_GLASS"] == 1
  assert builder.report.dropped["blend.shader.MIX_SHADER"] == 1
  assert builder.report.approximated["blend.node.VALTORGB(midpoint_constant)"] == 1
