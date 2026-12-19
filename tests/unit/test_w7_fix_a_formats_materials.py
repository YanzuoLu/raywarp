"""Regression tests for W7-Fix-A: OpenPBR/MaterialX direct, USD single-sided emissives,
OpenPBR transmission_depth=0 optics, IES fixtures, MDL golden/version, glTF extensions/guards/drops,
Blender export textures/bump/vertex-color/alpha-math, Render Oracle HDR/sparse-IDs, upload
ConstantFolder provenance, and RoboLab/AirSim/OpenFly integrations."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import raywarp as rw
from raywarp._base.types import MEDIUM_IOR, ROW_MEDIUM, TexRole
from raywarp.core.pipeline.upload.optics import material_optics
from raywarp.formats import blend as blend_fmt
from raywarp.formats.gltf import reader as gltf_reader
from raywarp.formats.gltf import to_scene as gltf_to_scene
from raywarp.integrations import airsim, openfly, robolab
from raywarp.scene.model.types import InstanceFlags, MaterialFlags, Slot

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "tests" / "data" / "scenes"


# ---------------------------------------------------------------------------
# 1. W7-1 P0-3: OpenPBR MaterialX direct priority over MDL distiller
# ---------------------------------------------------------------------------


def test_openpbr_mtlx_prefers_direct_and_preserves_coat_and_normal() -> None:
  pytest.importorskip("pxr")
  import raywarp.formats.usd as usd

  builder = usd.read(SCENES / "layered_coat.usda")
  assert builder.report.counts["mtlx.direct"] >= 7
  mats = {m.name: m for m in builder.materials}
  blue = mats["/World/Looks/BlueIor20"]
  assert blue.coat_ior == pytest.approx(2.0, abs=1e-4)
  assert blue.extras is not None
  assert blue.extras.coat_color == pytest.approx((0.3, 0.55, 1.0), abs=1e-3)
  assert blue.extras.coat_darkening == pytest.approx(1.0, abs=1e-4)
  assert (blue.ext.flags & int(MaterialFlags.COAT_GLTF)) == 0
  assert blue.texture(Slot.GEOMETRY_NORMAL) is not None

  d0 = mats["/World/Looks/Darkening0"]
  d1 = mats["/World/Looks/Darkening1"]
  assert d0.extras is not None and d0.extras.coat_darkening == pytest.approx(0.0, abs=1e-4)
  d1_darkening = d1.extras.coat_darkening if d1.extras is not None else 1.0
  assert d1_darkening == pytest.approx(1.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 2. W7-1 P0-4: USD single-sided emissives respect doubleSided=False
# ---------------------------------------------------------------------------


def test_usd_single_sided_emissives_do_not_force_double_sided(tmp_path: Path) -> None:
  pytest.importorskip("pxr")
  from pxr import Sdf, Usd, UsdGeom, UsdShade

  import raywarp.formats.usd as usd

  scene = usd.read(SCENES / "reflections.usda").build()
  inst_flags = {path: int(scene.instances.flags[i]) for i, path in enumerate(scene.instances.paths)}
  for glow in ("/World/Glow0", "/World/Glow1", "/World/Glow2"):
    assert not (inst_flags[glow] & int(InstanceFlags.DOUBLE_SIDED)), glow
  assert inst_flags["/World/Floor"] & int(InstanceFlags.DOUBLE_SIDED)

  # Authored doubleSided=True on an emissive or explicit Options(double_sided=True) still sets it.
  stage = Usd.Stage.CreateNew(str(tmp_path / "emissive.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  mat = UsdShade.Material.Define(stage, "/Looks/E")
  sh = UsdShade.Shader.Define(stage, "/Looks/E/S")
  sh.CreateIdAttr("UsdPreviewSurface")
  sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set((10.0, 10.0, 10.0))
  mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
  for name, ds in (("Single", False), ("Double", True)):
    m = UsdGeom.Mesh.Define(stage, f"/{name}")
    m.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    m.CreateDoubleSidedAttr(ds)
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
  stage.Save()

  s_default = usd.read(stage).build()
  f_def = {p: int(s_default.instances.flags[i]) for i, p in enumerate(s_default.instances.paths)}
  assert not (f_def["/Single"] & int(InstanceFlags.DOUBLE_SIDED))
  assert f_def["/Double"] & int(InstanceFlags.DOUBLE_SIDED)

  s_forced = usd.read(stage, adapter=usd.Options(double_sided=True)).build()
  f_forced = {p: int(s_forced.instances.flags[i]) for i, p in enumerate(s_forced.instances.paths)}
  assert f_forced["/Single"] & int(InstanceFlags.DOUBLE_SIDED)


# ---------------------------------------------------------------------------
# 3. W7-1 P0-5: OpenPBR transmission_depth == 0 is surface transmittance
# ---------------------------------------------------------------------------


def test_openpbr_transmission_depth_zero_is_surface_transmittance() -> None:
  pytest.importorskip("pxr")
  import raywarp.formats.usd as usd

  scene = usd.read(SCENES / "layered_glass.usda").build()
  optics = material_optics(scene)
  names = list(scene.materials.names)
  blue_idx = names.index("/World/Looks/BlueTransmissive")
  assert not bool(optics.volume[blue_idx])
  np.testing.assert_array_equal(optics.rows[blue_idx, ROW_MEDIUM, :3], 0.0)
  assert float(optics.rows[blue_idx, ROW_MEDIUM, MEDIUM_IOR]) == pytest.approx(1.5, abs=1e-4)


# ---------------------------------------------------------------------------
# 4. W7-1 P1-2: IES fixtures load cleanly with finite profiles & scale
# ---------------------------------------------------------------------------


def test_ies_fixtures_scene_loads_valid_profiles() -> None:
  pytest.importorskip("pxr")
  import raywarp.formats.usd as usd

  scene = usd.read(SCENES / "ies_fixtures.usda").build()
  assert len(scene.lights.kind) >= 5
  assert sum(1 for txt in scene.lights.ies if txt) >= 5
  assert len(scene.lights.ies_blob) > 0


# ---------------------------------------------------------------------------
# 5. W7-4 P0-1: CONVERTER version bumped for W5-1/W7-Fix-A changes
# ---------------------------------------------------------------------------


def test_usd_converter_version_matches_golden() -> None:
  from raywarp.formats.usd import version

  golden = json.loads((ROOT / "tests" / "data" / "converter_golden.json").read_text())
  assert version.CONVERTER >= 2
  assert golden["converter"] == version.CONVERTER


# ---------------------------------------------------------------------------
# 6. W7-4 P0-2 / P1-9 / P2-5: glTF iridescence, diffuseFactor, index guards & drops
# ---------------------------------------------------------------------------


def _minimal_gltf_dict() -> dict[str, object]:
  import base64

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


def test_gltf_iridescence_supported_and_specgloss_3elem_diffuse(tmp_path: Path) -> None:
  pytest.importorskip("pygltflib")
  assert "KHR_materials_iridescence" in gltf_reader.SUPPORTED_EXTENSIONS

  doc = _minimal_gltf_dict()
  doc["extensionsUsed"] = ["KHR_materials_iridescence", "KHR_materials_pbrSpecularGlossiness"]
  doc["extensionsRequired"] = ["KHR_materials_iridescence"]
  materials = doc["materials"]
  assert isinstance(materials, list)
  mat0 = materials[0]
  assert isinstance(mat0, dict)
  mat0["extensions"] = {
    "KHR_materials_iridescence": {"iridescenceFactor": 0.7, "iridescenceIor": 1.4, "iridescenceThicknessMaximum": 350.0},
    "KHR_materials_pbrSpecularGlossiness": {"diffuseFactor": [0.8, 0.2, 0.1], "specularFactor": [0.04, 0.04, 0.04]},
  }
  mat0["alphaMode"] = "BLEND"
  path = tmp_path / "irid_sg.gltf"
  path.write_text(json.dumps(doc))

  builder = gltf_to_scene.read(path)
  mat = builder.materials[0]
  assert mat.geometry_opacity == pytest.approx(1.0)
  assert mat.extras is not None
  assert mat.extras.thin_film_weight == pytest.approx(0.7)
  assert mat.extras.thin_film_ior == pytest.approx(1.4)
  assert mat.extras.thin_film_thickness == pytest.approx(0.35)


@pytest.mark.parametrize(
  ("patch_fn", "match"),
  [
    (lambda d: d["scenes"][0].__setitem__("nodes", [99]), "node index 99"),
    (lambda d: d["nodes"][0].__setitem__("mesh", 42), "mesh index 42"),
    (lambda d: d["meshes"][0]["primitives"][0].__setitem__("material", 7), "material index 7"),
    (lambda d: d["nodes"][0].__setitem__("camera", 3), "camera index 3"),
    (lambda d: d.__setitem__("scene", 5), "scene index 5"),
  ],
)
def test_gltf_out_of_range_indices_raise_value_error(
  tmp_path: Path, patch_fn: Callable[[dict[str, object]], object], match: str
) -> None:
  pytest.importorskip("pygltflib")
  doc = _minimal_gltf_dict()
  patch_fn(doc)
  path = tmp_path / "bad.gltf"
  path.write_text(json.dumps(doc))
  with pytest.raises(ValueError, match=match):
    gltf_to_scene.read(path)


def test_gltf_reports_dropped_skin_and_morph_targets(tmp_path: Path) -> None:
  pytest.importorskip("pygltflib")
  doc = _minimal_gltf_dict()
  nodes = doc["nodes"]
  meshes = doc["meshes"]
  assert isinstance(nodes, list) and isinstance(nodes[0], dict)
  assert isinstance(meshes, list) and isinstance(meshes[0], dict)
  prims = meshes[0]["primitives"]
  assert isinstance(prims, list) and isinstance(prims[0], dict)
  nodes[0]["skin"] = 0
  prims[0]["targets"] = [{"POSITION": 0}]
  path = tmp_path / "rigged.gltf"
  path.write_text(json.dumps(doc))
  builder = gltf_to_scene.read(path)
  assert builder.report.dropped["gltf.node.skin"] == 1
  assert builder.report.dropped["gltf.primitive.morph_targets"] == 1


# ---------------------------------------------------------------------------
# 7. W7-4 P0-3 / P1-6: Blender export textures, bump, vertex color & alpha math
# ---------------------------------------------------------------------------


def _load_blend_export_mod() -> types.ModuleType:
  fake_bpy = types.ModuleType("bpy")
  fake_bpy.path = types.SimpleNamespace(abspath=lambda p: p)  # type: ignore[attr-defined]
  fake_mathutils = types.ModuleType("mathutils")
  prev_bpy, prev_mu = sys.modules.get("bpy"), sys.modules.get("mathutils")
  sys.modules["bpy"] = fake_bpy
  sys.modules["mathutils"] = fake_mathutils
  try:
    spec = importlib.util.spec_from_file_location("_blend_export_w7", blend_fmt._EXPORTER_PATH)  # noqa: SLF001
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
  def __init__(self, from_node: object, from_socket: object) -> None:
    self.from_node = from_node
    self.from_socket = from_socket


class _FakeInputs(dict[str, _FakeSock]):
  def __getitem__(self, key: str | int) -> _FakeSock:  # type: ignore[override]
    if isinstance(key, int):
      return list(self.values())[key]
    return super().__getitem__(key)


class _FakeNode:
  def __init__(self, ntype: str, inputs: dict[str, _FakeSock] | None = None, **extra: object) -> None:
    self.type = ntype
    self.inputs = _FakeInputs(inputs or {})
    for k, v in extra.items():
      setattr(self, k, v)


class _FakeImage:
  def __init__(self, path: Path, cs: str = "Non-Color") -> None:
    self.filepath = str(path)
    self.packed_file: object = None
    self.colorspace_settings = types.SimpleNamespace(name=cs)

  def as_pointer(self) -> int:
    return id(self)


def test_blend_export_preserves_pbr_textures_bump_vcolor_and_alpha_affine(tmp_path: Path) -> None:
  mod = _load_blend_export_mod()
  tex_path = tmp_path / "map.png"
  # Gradient height map so bump normal conversion is non-flat.
  grad = np.tile(np.linspace(0, 255, 8, dtype=np.uint8)[None, :], (8, 1))
  Image.fromarray(grad, mode="L").save(tex_path)

  def tex_link(sock_name: str = "Color") -> _FakeLink:
    node = _FakeNode("TEX_IMAGE", image=_FakeImage(tex_path), extension="REPEAT")
    return _FakeLink(node, _FakeSock(sock_name))

  # MAP_RANGE [0, 1] -> [0.2, 0.8] (scale=0.6, bias=0.2) into LESS_THAN(0.5) => invert composed:
  # new_scale = -0.6, new_bias = 0.8 (NOT clobbered to -1.0 / 1.0!).
  mr_node = _FakeNode(
    "MAP_RANGE",
    {
      "Value": _FakeSock("Value", 0.0, link=tex_link()),
      "From Min": _FakeSock("From Min", 0.0),
      "From Max": _FakeSock("From Max", 1.0),
      "To Min": _FakeSock("To Min", 0.2),
      "To Max": _FakeSock("To Max", 0.8),
    },
  )
  math_node = _FakeNode(
    "MATH",
    {
      "Value": _FakeSock("Value", 0.0, link=_FakeLink(mr_node, _FakeSock("Result"))),
      "Value_001": _FakeSock("Value", 0.5),
    },
    operation="LESS_THAN",
  )
  bump_node = _FakeNode(
    "BUMP",
    {
      "Strength": _FakeSock("Strength", 0.8),
      "Distance": _FakeSock("Distance", 0.5),
      "Height": _FakeSock("Height", 0.0, link=tex_link()),
      "Normal": _FakeSock("Normal", [0.0, 0.0, 1.0]),
    },
    invert=False,
  )
  vc_node = _FakeNode("VERTEX_COLOR")
  bsdf = _FakeNode(
    "BSDF_PRINCIPLED",
    {
      "Base Color": _FakeSock("Base Color", [0.8, 0.8, 0.8, 1.0], link=_FakeLink(vc_node, _FakeSock("Color"))),
      "IOR": _FakeSock("IOR", 1.45, link=tex_link()),
      "Transmission Weight": _FakeSock("Transmission Weight", 0.0, link=tex_link()),
      "Coat Weight": _FakeSock("Coat Weight", 0.0, link=tex_link()),
      "Subsurface Weight": _FakeSock("Subsurface Weight", 0.0, link=tex_link()),
      "Sheen Weight": _FakeSock("Sheen Weight", 0.0, link=tex_link()),
      "Anisotropic": _FakeSock("Anisotropic", 0.0, link=tex_link()),
      "Alpha": _FakeSock("Alpha", 1.0, link=_FakeLink(math_node, _FakeSock("Value"))),
      "Normal": _FakeSock("Normal", [0.0, 0.0, 1.0], link=_FakeLink(bump_node, _FakeSock("Normal"))),
    },
  )
  textures: dict[str, dict[str, object]] = {}
  out: dict[str, object] = {"name": "PBR", "ior": 1.5, "textures": textures}
  mod.__dict__["_extract_principled_bsdf"](bsdf, out, tmp_path, {})

  # Unsupported scalar texture (IOR) must NOT be forced to 1.0.
  assert out["ior"] == pytest.approx(1.45)
  assert "ior" not in textures
  # Supported PBR scalar textures must be exported (not dropped).
  for key in ("transmission", "coat_weight", "subsurface_weight", "sheen_weight", "anisotropic"):
    assert key in textures, key
  # Vertex color node sets use_vertex_color=True.
  assert out.get("use_vertex_color") is True
  # Bump node exports bump texture with strength & distance.
  assert textures["normal"]["bump"] is True
  assert textures["normal"]["strength"] == pytest.approx(0.8)
  assert textures["normal"]["distance"] == pytest.approx(0.5)
  # Alpha LESS_THAN composes with upstream MAP_RANGE instead of overwriting.
  assert textures["alpha"]["scale"] == pytest.approx([-0.6, -0.6, -0.6, -0.6])
  assert textures["alpha"]["bias"] == pytest.approx([0.8, 0.8, 0.8, 0.8])

  # End-to-end into blend._parse_material: transmission, extra maps, bump normal & VERTEX_COLOR.
  builder = rw.SceneBuilder()
  mid = blend_fmt._parse_material(builder, out, tmp_path, max_size=None)  # noqa: SLF001
  mat = builder.material(mid)
  assert mat.texture(Slot.TRANSMISSION_WEIGHT) is not None
  assert mat.texture(Slot.GEOMETRY_NORMAL) is not None
  assert mat.ext.flags & int(MaterialFlags.VERTEX_COLOR)
  assert mat.extras is not None
  extra_keys = {k for k, _ in mat.extras.textures}
  assert {"coat_weight", "subsurface_weight", "fuzz_weight", "specular_roughness_anisotropy"} <= extra_keys


# ---------------------------------------------------------------------------
# 8. W7-4 P0-4 / P2-8: Oracle RGBA/CHW HDR and sparse large object IDs
# ---------------------------------------------------------------------------


def test_oracle_handles_rgba_and_chw_hdr_and_sparse_large_seg_ids() -> None:
  from raywarp.session.oracle import oracle_from_arrays

  rng = np.random.default_rng(7)
  hdr_rgb = rng.uniform(0.05, 0.9, size=(16, 20, 3)).astype(np.float32)
  hdr_rgba = np.concatenate([hdr_rgb, np.full((16, 20, 1), 1.0, dtype=np.float32)], axis=2)
  hdr_chw3 = np.ascontiguousarray(np.transpose(hdr_rgb, (2, 0, 1)))
  hdr_chw4 = np.ascontiguousarray(np.transpose(hdr_rgba, (2, 0, 1)))

  ref = oracle_from_arrays(hdr=hdr_rgb)
  for variant in (hdr_rgba, hdr_chw3, hdr_chw4):
    rep = oracle_from_arrays(hdr=variant)
    assert rep["Y_p05"] == ref["Y_p05"]
    assert rep["Y_p50"] == ref["Y_p50"]
    assert rep["Y_p95"] == ref["Y_p95"]
    assert rep["nan_count"] == 0

  # Sparse huge object ID (1e8) must not allocate dense bincount array.
  seg = np.full((16, 20), -1, dtype=np.int32)
  seg[2:6, 4:10] = 100_000_000
  seg[8:12, 12:16] = 250_000_000
  depth = np.full((16, 20), 2.5, dtype=np.float32)
  rep = oracle_from_arrays(hdr=hdr_rgba, seg=seg, depth=depth)
  assert [o["id"] for o in rep["top_objects"]] == [100_000_000, 250_000_000]
  assert rep["top_objects"][0]["depth"] == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# 9. W7-4 P1-5: Upload ConstantFolder keeps flat normal affine & folded ORM provenance
# ---------------------------------------------------------------------------


def test_upload_constant_folder_retains_flat_normal_affine_and_orm_provenance() -> None:
  b = rw.SceneBuilder()
  flat_nrm = np.full((4, 4, 4), (128, 128, 255, 255), dtype=np.uint8)
  const_r = np.full((4, 4, 4), 128, dtype=np.uint8)
  n_id = b.add_texture(flat_nrm, colorspace="linear")
  r_id = b.add_texture(const_r, colorspace="linear")
  mat = (
    rw.Material(specular_roughness=1.0, base_metalness=0.0)
    .with_texture(
      Slot.GEOMETRY_NORMAL,
      rw.scene.TextureRef(n_id, scale=(1.0, 1.0, 2.0, 1.0), bias=(-0.5, -0.5, -1.0, 0.0)),
    )
    .with_texture(Slot.SPECULAR_ROUGHNESS, rw.scene.TextureRef(r_id, channel=0))
  )
  mid = b.add_material(mat)
  b.add_instance("box", size=(0.5, 0.5, 0.5), material=mid)
  gpu = rw.upload(b.build(), "cpu")

  tex = gpu.tables["material.texture"].numpy()[0, mid]
  aff = gpu.tables["material.tex_affine"].numpy()[0, mid]
  assert int(tex[TexRole.NORMAL]) == -1
  np.testing.assert_allclose(aff[TexRole.NORMAL, :, :3], [[0.5, 0.5, 1.0], [0.25, 0.25, 0.0]], atol=1e-6)
  assert int(tex[TexRole.ORM]) == -1
  assert float(aff[TexRole.ORM, 1, 3]) == 1.0
  assert float(aff[TexRole.ORM, 1, 1]) == 1.0
  assert float(aff[TexRole.ORM, 1, 2]) == 0.0


# ---------------------------------------------------------------------------
# 10. W7-4 P1-10 / P2-1: RoboLab deep camera nesting & AirSim/OpenFly resolution validation
# ---------------------------------------------------------------------------


def test_robolab_patch_env_cfg_deep_nesting_and_cycles(monkeypatch: pytest.MonkeyPatch) -> None:
  @dataclass
  class _Cam:
    renderer_cfg: object = None

  @dataclass
  class _Sensors:
    head_cam: _Cam = field(default_factory=_Cam)

  @dataclass
  class _Robot:
    sensors: _Sensors = field(default_factory=_Sensors)
    parent: object = None

  @dataclass
  class _Scene:
    robot: _Robot = field(default_factory=_Robot)

  @dataclass
  class _Env:
    scene: _Scene = field(default_factory=_Scene)

  sentinel = object()
  monkeypatch.setattr(robolab, "_make_cfg", lambda *_args, **_kw: sentinel)
  env = _Env()
  env.scene.robot.parent = env.scene  # cycle guard test
  robolab.patch_env_cfg(env)
  assert env.scene.robot.sensors.head_cam.renderer_cfg is sentinel


@pytest.mark.parametrize("bad_res", [(0, 64), (64, 0), (-16, 64), (64, -16), (True, 64)])
def test_airsim_and_openfly_reject_non_positive_resolution(bad_res: tuple[int, int]) -> None:
  b = rw.SceneBuilder()
  b.add_instance("box", size=(1.0, 1.0, 1.0), material=b.add_material(rw.Material()))
  gpu = rw.upload(b.build(), "cpu")
  with pytest.raises(ValueError, match="resolution"):
    airsim.RaywarpAirSimClient(gpu, resolution=bad_res)
  with pytest.raises(ValueError, match="resolution"):
    openfly.RaywarpOpenFlyBridge(gpu, resolution=bad_res)
