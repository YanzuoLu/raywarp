"""Targeted regression tests for formats (glTF, USD) and scene hardening fixes."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import raywarp as rw
import raywarp.formats.gltf
import raywarp.formats.usd
from raywarp.scene.build.displacement import DisplacementOptions
from raywarp.scene.images import exr, hdr, latlong
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.lighting import emissive
from raywarp.scene.model.material import Displacement, Material
from raywarp.scene.model.tables import Images
from raywarp.scene.model.types import (
  CHANNEL_G,
  AlphaMode,
  InstanceKind,
  MaterialFlags,
  PixelType,
  Slot,
  TextureRef,
  Wrap,
)


def _write_png(path: Path, arr: np.ndarray) -> Path:
  Image.fromarray(arr).save(path)
  return path


# ---------------------------------------------------------------------------
# glTF fixes
# ---------------------------------------------------------------------------


def test_gltf_ior_zero_sets_mirror_ior(tmp_path: Path) -> None:
  """KHR_materials_ior with ior == 0.0 sets specular_ior=1e6 (F0=1) with specular_weight=1."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  doc.materials[0].extensions = {"KHR_materials_ior": {"ior": 0.0}}
  out = tmp_path / "mirror.glb"
  doc.save_binary(str(out))

  scene = rw.formats.gltf.load(out, cache=None)
  mid = int(scene.instances.material[0])
  assert scene.materials.specular_ior[mid] == pytest.approx(1e6)
  assert scene.materials.specular_weight[mid] == pytest.approx(1.0)


def test_gltf_khr_specular_sets_dielectric_specular_level_on_metal(tmp_path: Path) -> None:
  """KHR_materials_specular sets DIELECTRIC_SPECULAR_LEVEL so specularFactor leaves metals lit."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  doc.materials[0].pbrMetallicRoughness.metallicFactor = 1.0
  doc.materials[0].extensions = {"KHR_materials_specular": {"specularFactor": 0.0}}
  out = tmp_path / "metal_spec.glb"
  doc.save_binary(str(out))

  scene = rw.formats.gltf.load(out, cache=None)
  mid = int(scene.instances.material[0])
  assert int(scene.materials.ext_flags[mid]) & int(MaterialFlags.DIELECTRIC_SPECULAR_LEVEL)
  assert scene.materials.base_metalness[mid] == pytest.approx(1.0)
  assert scene.materials.specular_weight[mid] == pytest.approx(0.0)


def test_gltf_spec_gloss_opacity_not_double_applied_and_wrap_preserved(tmp_path: Path) -> None:
  """specGloss with diffuseTexture absent and sg texture present does not square diffuseFactor[3],
  and preserves the reference sampler's wrap modes."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  # Sampler 0: CLAMP_TO_EDGE (33071) on S, MIRRORED_REPEAT (33648) on T.
  doc.samplers = [pygltflib.Sampler(wrapS=33071, wrapT=33648)]
  doc.textures[0].sampler = 0
  doc.materials[0].alphaMode = "BLEND"
  doc.materials[0].extensions = {
    "KHR_materials_pbrSpecularGlossiness": {
      "diffuseFactor": [0.8, 0.4, 0.2, 0.5],
      "specularFactor": [0.2, 0.2, 0.2],
      "glossinessFactor": 0.8,
      "specularGlossinessTexture": {"index": 0},
    }
  }
  out = tmp_path / "sg.glb"
  doc.save_binary(str(out))

  scene = rw.formats.gltf.load(out, cache=None)
  mid = int(scene.instances.material[0])
  assert int(scene.materials.ext_alpha_mode[mid]) == int(AlphaMode.BLEND)
  # Alpha 0.5 was baked into base_rgba[..., 3], so scalar geometry_opacity must be reset to 1.0.
  assert scene.materials.geometry_opacity[mid] == pytest.approx(1.0)
  op_tex = int(scene.materials.tex[mid, Slot.GEOMETRY_OPACITY])
  assert op_tex >= 0
  base_tex = int(scene.materials.tex[mid, Slot.BASE_COLOR])
  assert int(scene.textures.wrap[base_tex, 0]) == int(Wrap.CLAMP)
  assert int(scene.textures.wrap[base_tex, 1]) == int(Wrap.MIRROR)
  img_id = int(scene.textures.image[op_tex])
  alpha_u8 = scene.images.level(img_id)[..., 3]
  assert int(alpha_u8[0, 0]) in (127, 128)


def test_gltf_msft_dds_missing_source_does_not_grab_last_image(tmp_path: Path) -> None:
  """MSFT_texture_dds without a valid 'source' does not index images[-1]."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  # Image 0 points to a missing external PNG; image 1 is a valid embedded PNG.
  doc.images[0] = pygltflib.Image(uri="missing.png")
  doc.textures[0].extensions = {"MSFT_texture_dds": {}}  # missing "source"
  out = tmp_path / "dds_missing.glb"
  doc.save_binary(str(out))

  scene = rw.formats.gltf.load(out, cache=None)
  assert "texture.missing_file" in scene.report.dropped


def test_gltf_bufferviewless_accessor_returns_zeros(tmp_path: Path) -> None:
  """BufferView-less accessors return all-zeros arrays per glTF 2.0 §3.6.2.1."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  from raywarp.formats.gltf.reader import Gltf

  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  doc.accessors.append(pygltflib.Accessor(bufferView=None, componentType=5126, count=5, type="VEC3"))
  doc.accessors.append(pygltflib.Accessor(bufferView=None, componentType=5121, count=4, type="SCALAR", normalized=True))
  out = tmp_path / "zeros.glb"
  doc.save_binary(str(out))

  g = Gltf(out)
  v = g.accessor(len(doc.accessors) - 2)
  assert v.shape == (5, 3) and v.dtype == np.float32
  np.testing.assert_array_equal(v, 0.0)
  s = g.accessor(len(doc.accessors) - 1)
  assert s.shape == (4,) and s.dtype == np.float32
  np.testing.assert_array_equal(s, 0.0)


def test_gltf_camera_zero_yfov_light_range_scale_and_nan_normals(tmp_path: Path) -> None:
  """Perspective camera with yfov <= 0 is dropped cleanly, punctual light range scales with node
  scale, and non-finite normals are dropped via finite_attributes."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  # Add NaN normals to mesh 0 primitive 0.
  blob = bytearray(doc.binary_blob())
  blob += b"\0" * (-len(blob) % 4)
  bad_normals = np.array([[0, 0, 1], [np.nan, 0, 1], [0, 0, 1], [0, 0, 1]], np.float32).tobytes()
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(bad_normals)))
  doc.accessors.append(pygltflib.Accessor(bufferView=len(doc.bufferViews) - 1, componentType=5126, count=4, type="VEC3"))
  doc.meshes[0].primitives[0].attributes.NORMAL = len(doc.accessors) - 1
  blob += bad_normals
  doc.buffers[0].byteLength = len(blob)
  doc.set_binary_blob(bytes(blob))
  # Add camera with yfov=0 and a scaled point light with range=4.0.
  doc.cameras = [pygltflib.Camera(type="perspective", perspective=pygltflib.Perspective(yfov=0.0, znear=0.1))]
  doc.extensions = {"KHR_lights_punctual": {"lights": [{"type": "point", "intensity": 10.0, "range": 4.0}]}}
  doc.nodes.append(
    pygltflib.Node(
      name="cam_and_light",
      scale=[2.0, 2.0, 2.0],
      camera=0,
      extensions={"KHR_lights_punctual": {"light": 0}},
    )
  )
  doc.scenes[0].nodes.append(len(doc.nodes) - 1)
  out = tmp_path / "hardened.glb"
  doc.save_binary(str(out))

  scene = rw.formats.gltf.load(out, cache=None)
  assert len(scene.cameras) == 0
  assert "camera.invalid" in scene.report.dropped
  assert "gltf.mesh.normals.non_finite" in scene.report.dropped
  assert len(scene.lights) == 1
  assert scene.lights.ext_range[0] == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# USD fixes
# ---------------------------------------------------------------------------


def test_usd_materialx_detail_normal_uvoffset_sign(tmp_path: Path) -> None:
  """MaterialX ND_tiledimage_vector3 uvoffset negates translation (-offset[0], -offset[1])."""
  pytest.importorskip("pxr")
  from pxr import Sdf, Usd, UsdGeom, UsdShade

  _write_png(tmp_path / "n.png", np.full((4, 4, 3), [128, 128, 255], np.uint8))
  stage = Usd.Stage.CreateNew(str(tmp_path / "mtlx.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  mesh = UsdGeom.Mesh.Define(stage, "/World/M")
  mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
  mesh.CreateFaceVertexCountsAttr([3])
  mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
  pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
  pv.Set([(0, 0), (1, 0), (0, 1)])

  mat = UsdShade.Material.Define(stage, "/World/Mat")
  surf = UsdShade.Shader.Define(stage, "/World/Mat/Surface")
  surf.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
  mat.CreateSurfaceOutput("mtlx").ConnectToSource(surf.ConnectableAPI(), "out")
  img = UsdShade.Shader.Define(stage, "/World/Mat/Img")
  img.CreateIdAttr("ND_tiledimage_vector3")
  img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./n.png")
  img.CreateInput("uvtiling", Sdf.ValueTypeNames.Float2).Set((2.0, 3.0))
  img.CreateInput("uvoffset", Sdf.ValueTypeNames.Float2).Set((0.25, 0.5))
  nm = UsdShade.Shader.Define(stage, "/World/Mat/NM")
  nm.CreateIdAttr("ND_normalmap")
  nm.CreateInput("in", Sdf.ValueTypeNames.Vector3f).ConnectToSource(img.ConnectableAPI(), "out")
  surf.CreateInput("geometry_detail_normal", Sdf.ValueTypeNames.Vector3f).ConnectToSource(nm.ConnectableAPI(), "out")
  UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
  stage.Save()

  builder = rw.formats.usd.read(tmp_path / "mtlx.usda")
  scene = builder.build()
  mid = int(scene.instances.material[0])
  ex_idx = int(scene.materials.extras[mid])
  assert ex_idx >= 0
  # Check uv_xform on the detail normal extra texture.
  uv_xform = scene.material_extras.uv_xform[0]
  np.testing.assert_allclose(uv_xform, [[2.0, 0.0, -0.25], [0.0, 3.0, -0.5]], atol=1e-6)


def test_usd_mirrored_light_and_dome_pole_axis_and_light_linking(tmp_path: Path) -> None:
  """Mirrored lights/domes stay right-handed, DomeLight honors inputs:poleAxis, and light linking
  uses longest-prefix specificity + safely ignores synthetic PointInstancer light paths."""
  pytest.importorskip("pxr")
  from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

  from raywarp.formats.usd.stage import lux

  stage = Usd.Stage.CreateNew(str(tmp_path / "lux.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)

  # Mirrored RectLight (negative X scale -> det < 0).
  rect = UsdLux.RectLight.Define(stage, "/World/MirroredRect")
  rect.CreateIntensityAttr(5.0)
  rect.AddScaleOp().Set(Gf.Vec3f(-1.0, 1.0, 1.0))

  # Mirrored plain DomeLight with inputs:poleAxis = "Z".
  dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
  dome.CreateIntensityAttr(1.0)
  dome.GetPrim().CreateAttribute("inputs:poleAxis", Sdf.ValueTypeNames.Token).Set("Z")
  dome.AddScaleOp().Set(Gf.Vec3f(-1.0, 1.0, 1.0))

  # Geometry for light-linking longest-prefix specificity test:
  # includeRoot=True, exclude /World/Room, re-include /World/Room/Lamp.
  UsdGeom.Xform.Define(stage, "/World/Room")
  UsdGeom.Cube.Define(stage, "/World/Room/Chair")
  UsdGeom.Cube.Define(stage, "/World/Room/Lamp")
  UsdGeom.Cube.Define(stage, "/World/Other")

  rect_prim = rect.GetPrim()
  rect_prim.CreateAttribute("collection:lightLink:includeRoot", Sdf.ValueTypeNames.Bool).Set(True)
  rect_prim.CreateRelationship("collection:lightLink:excludes").SetTargets([Sdf.Path("/World/Room")])
  rect_prim.CreateRelationship("collection:lightLink:includes").SetTargets([Sdf.Path("/World/Room/Lamp")])

  # PointInstancer emitting a light (synthetic path /World/PI[0]/Spot).
  proto_root = UsdGeom.Xform.Define(stage, "/World/Protos/SpotProto")
  spot = UsdLux.SphereLight.Define(stage, "/World/Protos/SpotProto/Spot")
  spot.CreateIntensityAttr(2.0)
  pi = UsdGeom.PointInstancer.Define(stage, "/World/PI")
  pi.CreatePrototypesRel().SetTargets([proto_root.GetPath()])
  pi.CreateProtoIndicesAttr([0])
  pi.CreatePositionsAttr([Gf.Vec3f(1, 0, 0)])
  stage.Save()

  builder = rw.formats.usd.read(tmp_path / "lux.usda")
  scene = builder.build()

  # All emitted lights & environments must be right-handed (det > 0).
  assert len(scene.lights) == 2
  for li in range(len(scene.lights)):
    assert float(np.linalg.det(scene.lights.xform[li, :, :3])) > 0.99
  assert len(scene.environments) == 1
  assert float(np.linalg.det(scene.environments.rotation[0])) > 0.99
  # DomeLight with inputs:poleAxis="Z" and X-mirror matches _EXR_Z after X-flip.
  np.testing.assert_allclose(scene.environments.rotation[0], lux._EXR_Z, atol=1e-6)  # noqa: SLF001

  # Light linking masks: Lamp and Other lit by MirroredRect, Chair excluded.
  paths = scene.instances.paths.tolist()
  inst_masks = scene.meta["light_linking"]["inst_light_link"]
  light_masks = scene.meta["light_linking"]["light_link"]
  rect_idx = next(i for i, p in enumerate(scene.lights.paths.tolist()) if p == "/World/MirroredRect")
  bit = light_masks[rect_idx]
  by_path = dict(zip(paths, inst_masks, strict=True))
  assert bool(by_path["/World/Room/Lamp"] & bit) is True
  assert bool(by_path["/World/Other"] & bit) is True
  assert bool(by_path["/World/Room/Chair"] & bit) is False


def test_usd_mdl_black_specular_gives_zero_weight() -> None:
  """MDL _specular with black tint (0, 0, 0) sets specular_weight=0.0 instead of 1.0."""
  from raywarp.formats.usd.materials.mdl import surface

  class _FakeWriter:
    def __init__(self) -> None:
      self.mat = Material()
      self.fields: dict[str, tuple[str, float]] = {}

    def const(self, path: str, n: int):
      if path == "ior":
        return (1.5, 1.5, 1.5)
      if path.endswith(".weight"):
        return (1.0,)
      if path.endswith(".grazing_reflectivity"):
        return (1.0,)
      return None

    def mean(self, path: str, n: int, default: float):
      if path.endswith(".normal_reflectivity"):
        return (0.04,)
      if path.endswith(".layer.tint"):
        return (0.0, 0.0, 0.0)
      return (default,) * n

    def set(self, **kw) -> None:
      import dataclasses

      self.mat = dataclasses.replace(self.mat, **kw)

    def field(self, field: str, slot, path: str, *, kind: str, factor: float = 1.0, extra=None) -> None:
      del slot, kind, extra
      self.fields[field] = (path, factor)

    def report(self, *args, **kwargs) -> None:
      del args, kwargs

  w = _FakeWriter()
  found = SimpleNamespace(specular="s", metal=None, transmission=None)
  surface._specular(w, found)  # type: ignore[arg-type]  # noqa: SLF001
  assert w.fields["specular_weight"][1] == pytest.approx(0.0)


def test_usd_preview_specular_workflow_uses_colorspace_decode(tmp_path: Path) -> None:
  """bake_specular_workflow converts non-sRGB color spaces via colorspace.decode."""
  pytest.importorskip("pxr")
  from pxr import Sdf, Usd, UsdGeom, UsdShade

  # 50% encoded grey: gamma 2.2 -> 0.5**2.2 ≈ 0.2176, whereas linear would leave 0.5.
  _write_png(tmp_path / "diff.png", np.full((4, 4, 3), 128, np.uint8))
  _write_png(tmp_path / "spec.png", np.full((4, 4, 3), 0, np.uint8))

  stage = Usd.Stage.CreateNew(str(tmp_path / "specwf.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  mesh = UsdGeom.Mesh.Define(stage, "/World/M")
  mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
  mesh.CreateFaceVertexCountsAttr([3])
  mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
  pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
  pv.Set([(0, 0), (1, 0), (0, 1)])

  mat = UsdShade.Material.Define(stage, "/World/Mat")
  surf = UsdShade.Shader.Define(stage, "/World/Mat/Surf")
  surf.CreateIdAttr("UsdPreviewSurface")
  surf.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
  mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")

  st = UsdShade.Shader.Define(stage, "/World/Mat/ST")
  st.CreateIdAttr("UsdPrimvarReader_float2")
  st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

  td = UsdShade.Shader.Define(stage, "/World/Mat/Diff")
  td.CreateIdAttr("UsdUVTexture")
  td_file = td.CreateInput("file", Sdf.ValueTypeNames.Asset)
  td_file.Set("./diff.png")
  td_file.GetAttr().SetColorSpace("g22_rec709_scene")
  td.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
  surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(td.ConnectableAPI(), "rgb")

  ts = UsdShade.Shader.Define(stage, "/World/Mat/Spec")
  ts.CreateIdAttr("UsdUVTexture")
  ts.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./spec.png")
  ts.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
  ts.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
  surf.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(ts.ConnectableAPI(), "rgb")

  UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
  stage.Save()

  scene = rw.formats.usd.read(tmp_path / "specwf.usda").build()
  mid = int(scene.instances.material[0])
  base_tex = int(scene.materials.tex[mid, Slot.BASE_COLOR])
  assert base_tex >= 0
  rgb_u8 = scene.images.level(int(scene.textures.image[base_tex]))[0, 0, :3]
  # 0.502**2.2 ≈ 0.2195 -> /0.96 ≈ 0.2286 -> sRGB u8 ~131 (NOT ~188 if decoded linearly).
  assert 125 <= int(rgb_u8[0]) <= 136


def test_usd_udim_caps_out_of_range_tiles(tmp_path: Path) -> None:
  """UDIM tile listing caps valid tiles to 1001..1100 so tex_9999.png cannot OOM."""
  pytest.importorskip("pxr")
  from pxr import Usd

  from raywarp.formats.usd.materials import udim

  _write_png(tmp_path / "tex_1001.png", np.full((4, 4, 3), 200, np.uint8))
  _write_png(tmp_path / "tex_9999.png", np.full((4, 4, 3), 100, np.uint8))
  stage = Usd.Stage.CreateNew(str(tmp_path / "u.usda"))
  tiles = udim.tile_set("./tex_<UDIM>.png", stage.GetRootLayer(), (0.0, 0.0, 0.0, 1.0))
  assert tiles is not None
  assert tiles.grid == (1, 1)
  assert len(tiles.tiles) == 1


def test_usd_mesh_rejects_negative_counts_and_nan_points(tmp_path: Path) -> None:
  """Negative faceVertexCounts and non-finite points are cleanly dropped instead of crashing."""
  pytest.importorskip("pxr")
  from pxr import Usd, UsdGeom

  stage = Usd.Stage.CreateNew(str(tmp_path / "bad_mesh.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

  # Negative faceVertexCounts summing to len(indices) == 3.
  m1 = UsdGeom.Mesh.Define(stage, "/World/NegCounts")
  m1.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
  m1.CreateFaceVertexCountsAttr([-3, 6])
  m1.CreateFaceVertexIndicesAttr([0, 1, 2])

  # Non-finite points.
  m2 = UsdGeom.Mesh.Define(stage, "/World/NanPoints")
  m2.CreatePointsAttr([(0, 0, 0), (float("nan"), 0, 0), (0, 1, 0)])
  m2.CreateFaceVertexCountsAttr([3])
  m2.CreateFaceVertexIndicesAttr([0, 1, 2])

  # One valid mesh so stage still produces geometry.
  m3 = UsdGeom.Mesh.Define(stage, "/World/Good")
  m3.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
  m3.CreateFaceVertexCountsAttr([3])
  m3.CreateFaceVertexIndicesAttr([0, 1, 2])
  stage.Save()

  scene = rw.formats.usd.read(tmp_path / "bad_mesh.usda").build()
  assert scene.ninstance == 1
  assert "Mesh.invalid_topology" in scene.report.dropped
  assert "Mesh.points.non_finite" in scene.report.dropped


def test_usd_invisible_instanceable_point_instancer_prototype_pruned(tmp_path: Path) -> None:
  """An invisible instanceable PointInstancer prototype does not emit instances."""
  pytest.importorskip("pxr")
  from pxr import Gf, Usd, UsdGeom

  stage = Usd.Stage.CreateNew(str(tmp_path / "pi_inv.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  src = stage.CreateClassPrim("/ClassProto")
  UsdGeom.Cube.Define(stage, "/ClassProto/Box")

  proto = stage.DefinePrim("/World/Protos/HiddenInst", "Xform")
  proto.GetReferences().AddInternalReference(src.GetPath())
  proto.SetInstanceable(True)
  UsdGeom.Imageable(proto).CreateVisibilityAttr(UsdGeom.Tokens.invisible)

  pi = UsdGeom.PointInstancer.Define(stage, "/World/PI")
  pi.CreatePrototypesRel().SetTargets([proto.GetPath()])
  pi.CreateProtoIndicesAttr([0])
  pi.CreatePositionsAttr([Gf.Vec3f(0, 0, 0)])
  stage.Save()

  scene = rw.formats.usd.read(tmp_path / "pi_inv.usda").build()
  assert scene.ninstance == 0


# ---------------------------------------------------------------------------
# Scene & Images fixes
# ---------------------------------------------------------------------------


def test_emissive_mirrored_mesh_flips_winding_and_fit_key_includes_boxes() -> None:
  """Mirrored emissive mesh panel faces outward (+Z after X-reflection of CCW quad), and
  _fit_key changes when a non-emissive BOX moves."""
  b = rw.SceneBuilder()
  pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
  tris = np.array([[0, 1, 2], [0, 2, 3]], np.int32)  # CCW normal = +Z
  mesh = b.add_mesh(pts, tris)
  emat = b.add_material(Material(emission_color=(1.0, 1.0, 1.0), emission_luminance=10.0))
  dmat = b.add_material(Material(base_color=(0.5, 0.5, 0.5)))
  # Mirror along X: det < 0. Physical outward normal of the quad is STILL +Z!
  mirror = np.array([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], np.float32)
  b.add_instance(InstanceKind.MESH, mesh=mesh, material=emat, xform=mirror, path="/World/Panel")
  b.add_instance(InstanceKind.BOX, material=dmat, size=(1.0, 1.0, 1.0), xform=np.c_[np.eye(3), [5.0, 0.0, 0.0]])
  s1 = b.build()

  with_lights = emissive.add_panel_lights(s1)
  assert len(with_lights.lights) == 1
  # Rect light emits along its -Z axis, so -xform[:, 2] must point toward +Z.
  emit_dir = -with_lights.lights.xform[0, :, 2]
  assert emit_dir[2] > 0.99

  # Moving the non-emissive box must change _fit_key.
  b2 = rw.SceneBuilder()
  m2 = b2.add_mesh(pts, tris)
  em2 = b2.add_material(Material(emission_color=(1.0, 1.0, 1.0), emission_luminance=10.0))
  dm2 = b2.add_material(Material(base_color=(0.5, 0.5, 0.5)))
  b2.add_instance(InstanceKind.MESH, mesh=m2, material=em2, xform=mirror, path="/World/Panel")
  b2.add_instance(InstanceKind.BOX, material=dm2, size=(1.0, 1.0, 1.0), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  s2 = b2.build()

  limits = emissive._Limits(min_radiance=1.0, max_thickness=0.02, min_fill=0.9, offset=2e-3)  # noqa: SLF001
  k1 = emissive._fit_key(s1, emissive._lit_instances(s1, 1.0), limits)  # noqa: SLF001
  k2 = emissive._fit_key(s2, emissive._lit_instances(s2, 1.0), limits)  # noqa: SLF001
  assert k1 != k2


def test_displacement_uses_channel_scale_bias_and_linear_transfer() -> None:
  """Displacement uses amount.scale[channel] / bias[channel] and linear transfer for linear tex."""
  b = rw.SceneBuilder(displacement_options=DisplacementOptions(mode="true", max_level=0))
  pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
  tris = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
  uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
  mesh = b.add_mesh(pts, tris, uvs=uvs, uv_idx=tris)

  # Image with R=0, G=128 (~0.502), B=0; registered with default sRGB transfer on add_image,
  # then bound as LIN_REC709 texture on CHANNEL_G with scale[0]=0, scale[1]=2.0, bias[1]=0.1!
  img_arr = np.zeros((2, 2, 4), np.uint8)
  img_arr[..., 1] = 128
  img_arr[..., 3] = 255
  img_id = b.add_image(img_arr, transfer="srgb")
  tex_id = b.add_texture(img_id, colorspace=ColorSpace.LIN_REC709)
  ref = TextureRef(tex_id, channel=CHANNEL_G, scale=(0.0, 2.0, 0.0, 0.0), bias=(0.0, 0.1, 0.0, 0.0))
  mat = b.add_material(Material(displacement=Displacement(amount=ref)))
  b.add_instance(InstanceKind.MESH, mesh=mesh, material=mat)

  scene = b.build()
  displaced = scene.meshes.get(int(scene.instances.mesh[0]))
  expected_z = (128.0 / 255.0) * 2.0 + 0.1
  np.testing.assert_allclose(displaced.points[:, 2], expected_z, atol=1e-4)


def test_exr_two_channel_rg_order() -> None:
  """2-channel EXRs with R and G keep R before G instead of alphabetical ['G', 'R']."""
  assert exr._selected(["G", "R"]) == ["R", "G"]  # noqa: SLF001
  assert exr._selected(["uv.G", "uv.R"]) == ["uv.R", "uv.G"]  # noqa: SLF001


def test_hdr_rle_roundtrip(tmp_path: Path) -> None:
  """Pre-allocated scanline RLE decoding matches exact RGBE values (both runs and literals)."""
  w, h = 16, 4
  header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode()
  body = bytearray()
  # Row pattern: 8 repeated values (RLE run) + 8 literal values per channel.
  expected_rgbe = np.zeros((h, w, 4), np.uint8)
  for y in range(h):
    body += bytes((2, 2, (w >> 8) & 0xFF, w & 0xFF))
    for c in range(4):
      run_val = (100 + 10 * y + c) if c < 3 else 128
      lits = [(120 + i + y + c) if c < 3 else 128 for i in range(8)]
      expected_rgbe[y, :8, c] = run_val
      expected_rgbe[y, 8:, c] = lits
      body += bytes((128 + 8, run_val, 8, *lits))
  p = tmp_path / "test.hdr"
  p.write_bytes(header + bytes(body))
  got = hdr.read_hdr(p)
  exp_scale = np.ldexp(1.0, expected_rgbe[..., 3].astype(np.int32) - 136).astype(np.float32)
  expected = expected_rgbe[..., :3].astype(np.float32) * exp_scale[..., None]
  np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_latlong_extract_lobes_skips_rejected_wide_peak() -> None:
  """extract_lobes masks a rejected wide bright region and still extracts a compact lobe."""
  h, w = 64, 128
  img = np.full((h, w, 3), 0.2, np.float32)
  dirs = latlong.latlong_directions(h, w)
  # Huge bright patch (radius 30 deg > LOBE_MAX_ANGLE=18 deg) with peak 80.
  wide_dir = np.array([1.0, 0.0, 0.0])
  img[dirs @ wide_dir > math.cos(math.radians(30.0))] = 80.0
  # Compact bright lobe on the opposite hemisphere (radius 4 deg, peak 60) -> qualifies!
  compact_dir = np.array([-1.0, 0.0, 0.0])
  img[dirs @ compact_dir > math.cos(math.radians(4.0))] = 60.0

  _, lobes = latlong.extract_lobes(img, max_lobes=2)
  assert len(lobes) == 1
  assert float(lobes[0].direction @ compact_dir) > 0.99


def test_images_level_slices_exact_byte_range() -> None:
  """Images.level() slices blob[offset : offset + total_nbytes] so unaligned tails don't fail."""
  arr = np.array([[[1.0, 2.0, 3.0, 4.0]]], np.float32)
  # Append 1 trailing unaligned byte to the blob.
  blob = np.concatenate([np.frombuffer(arr.tobytes(), np.uint8), np.array([0], np.uint8)])
  tbl = Images.from_columns(
    {
      "width": np.array([1], np.int32),
      "height": np.array([1], np.int32),
      "channels": np.array([4], np.uint8),
      "pixel": np.array([int(PixelType.F32)], np.uint8),
      "levels": np.array([1], np.uint8),
      "offset": np.array([0], np.int64),
      "digest": np.zeros((1, 16), np.uint8),
      "data": blob,
    },
    {"paths": ["test"]},
  )
  np.testing.assert_array_equal(tbl.level(0), arr)
