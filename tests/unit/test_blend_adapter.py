"""Unit tests for the headless `.blend -> .rayw` adapter (`raywarp.formats.blend`)."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import raywarp as rw
from raywarp.formats import blend


def _write_synthetic_export(export_dir: Path, *, world_format: str = "pfm", big_mesh: bool = False) -> Path:
  """Writes a realistic Blender export directory matching `BLENDER_EXPORTER_SCRIPT`'s schema."""
  export_dir.mkdir(parents=True, exist_ok=True)
  tex_dir = export_dir / "textures"
  tex_dir.mkdir(exist_ok=True)
  mesh_dir = export_dir / "meshes"
  mesh_dir.mkdir(exist_ok=True)

  # Base-color PNG and tangent-space normal map PNG.
  albedo_img = np.full((8, 8, 4), [200, 120, 60, 255], dtype=np.uint8)
  Image.fromarray(albedo_img, mode="RGBA").save(tex_dir / "albedo.png")
  normal_img = np.full((8, 8, 3), [128, 128, 255], dtype=np.uint8)
  Image.fromarray(normal_img, mode="RGB").save(tex_dir / "normal.png")

  # Mesh 0: multi-material quad (or larger grid when testing chunking).
  n = 26 if big_mesh else 3  # 26x26 -> 1250 tris; 3x3 -> 8 tris
  gx, gy = np.meshgrid(np.linspace(-2.0, 2.0, n, dtype=np.float32), np.linspace(-2.0, 2.0, n, dtype=np.float32))
  pts = np.stack([gx.ravel(), gy.ravel(), np.zeros_like(gx.ravel())], axis=1).astype(np.float32)
  idx = np.arange(n * n).astype(np.int32).reshape(n, n)
  t0 = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:]], axis=2).reshape(-1, 3)
  t1 = np.stack([idx[:-1, :-1], idx[1:, 1:], idx[1:, :-1]], axis=2).reshape(-1, 3)
  tris = np.concatenate([t0, t1], axis=0)
  normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(pts), 1))
  uvs = np.stack([(gx.ravel() + 2.0) * 0.25, (gy.ravel() + 2.0) * 0.25], axis=1).astype(np.float32)
  colors = np.full((len(pts), 4), [1.0, 0.9, 0.8, 1.0], dtype=np.float32)
  tri_part = (np.arange(len(tris)).astype(np.int32) >= len(tris) // 2).astype(np.int32)
  np.savez(
    mesh_dir / "mesh_00000.npz",
    points=pts,
    tris=tris,
    normals=normals,
    normal_idx=tris,
    uvs=uvs,
    uv_idx=tris,
    colors=colors,
    color_idx=tris,
    tri_part=tri_part,
  )

  # Baked procedural sky HDR environment (PFM or EXR).
  sky = np.zeros((16, 32, 3), dtype=np.float32)
  sky[:8, :, :] = [0.6, 0.8, 1.4]  # upper hemisphere sky
  sky[8:, :, :] = [0.2, 0.18, 0.15]  # ground bounce
  if world_format == "exr" and importlib.util.find_spec("OpenEXR") is not None:
    import OpenEXR

    hdr_path = export_dir / "world_env.exr"
    with OpenEXR.File({}, {"RGB": sky}) as exr_file:
      exr_file.write(str(hdr_path))
    world_entry = {"mode": "baked", "name": "NishitaWorld", "path": hdr_path.name, "strength": 1.0, "color": [1.0, 1.0, 1.0]}
  elif world_format == "constant":
    world_entry = {"mode": "constant", "name": "ConstWorld", "strength": 0.5, "color": [0.2, 0.3, 0.4]}
  else:
    hdr_path = export_dir / "world_env.pfm"
    blend.write_pfm(hdr_path, sky)
    world_entry = {"mode": "baked", "name": "NishitaWorld", "path": hdr_path.name, "strength": 1.2, "color": [1.0, 1.0, 1.0]}

  xform_a = np.eye(4, dtype=np.float32)
  xform_b = np.eye(4, dtype=np.float32)
  xform_b[0, 3] = 5.0
  cam_xform = np.eye(4, dtype=np.float32)
  cam_xform[2, 3] = 4.0

  manifest = {
    "format": "raywarp-blend-v1",
    "blender_version": "4.2.0",
    "materials": [
      {
        "name": "PaintedMetal",
        "base_color": [0.9, 0.85, 0.8],
        "metallic": 0.8,
        "roughness": 0.25,
        "ior": 1.5,
        "specular_ior_level": 0.5,
        "coat_weight": 0.4,
        "coat_roughness": 0.05,
        "double_sided": True,
        "textures": {
          "base_color": {"path": "textures/albedo.png", "colorspace": "srgb", "wrap_s": "REPEAT", "wrap_t": "REPEAT"},
          "normal": {"path": "textures/normal.png", "colorspace": "linear", "strength": 0.75},
        },
      },
      {
        "name": "EmissiveGlass",
        "base_color": [0.95, 0.98, 1.0],
        "metallic": 0.0,
        "roughness": 0.05,
        "transmission": 0.9,
        "emission_color": [0.2, 0.6, 1.0],
        "emission_strength": 3.0,
        "alpha": 0.9,
        "alpha_mode": "BLEND",
        "textures": {},
      },
    ],
    "meshes": [{"id": 0, "file": "meshes/mesh_00000.npz", "materials": [0, 1]}],
    "instances": [
      {"name": "FloorA", "mesh_id": 0, "xform": xform_a.tolist()},
      {"name": "FloorB", "mesh_id": 0, "xform": xform_b.tolist()},
    ],
    "lights": [
      {"name": "Sun", "type": "SUN", "xform": np.eye(4).tolist(), "color": [1.0, 0.95, 0.9], "energy": 5.0, "angle": 0.01},
      {"name": "Bulb", "type": "POINT", "xform": xform_b.tolist(), "color": [1.0, 0.8, 0.6], "energy": 100.0, "shadow_soft_size": 0.1},
      {"name": "Spot", "type": "SPOT", "xform": cam_xform.tolist(), "color": [1.0, 1.0, 1.0], "energy": 200.0, "spot_size": math.radians(40.0), "spot_blend": 0.2},
      {"name": "Panel", "type": "AREA", "shape": "RECTANGLE", "xform": cam_xform.tolist(), "color": [1.0, 1.0, 1.0], "energy": 50.0, "size": 2.0, "size_y": 1.0},
      {"name": "SoftDisk", "type": "AREA", "shape": "DISK", "xform": cam_xform.tolist(), "color": [1.0, 1.0, 1.0], "energy": 30.0, "size": 1.0},
    ],
    "cameras": [
      {"name": "OrthoTop", "type": "ORTHO", "xform": cam_xform.tolist(), "ortho_scale": 8.0, "is_active": False},
      {"name": "MainCam", "type": "PERSP", "xform": cam_xform.tolist(), "lens": 35.0, "sensor_width": 36.0, "sensor_height": 24.0, "use_dof": True, "aperture_fstop": 2.8, "focus_distance": 4.0, "is_active": True},
    ],
    "world": world_entry,
  }
  manifest_path = export_dir / "manifest.json"
  manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
  return manifest_path


def test_exporter_script_is_valid_python_with_zero_external_deps() -> None:
  tree = ast.parse(blend.BLENDER_EXPORTER_SCRIPT)
  allowed = {"json", "math", "os", "pathlib", "sys", "bpy", "mathutils", "numpy"}
  imported: set[str] = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      imported.update(a.name.split(".")[0] for a in node.names)
    elif isinstance(node, ast.ImportFrom) and node.module:
      imported.add(node.module.split(".")[0])
  assert imported <= allowed, f"Unexpected imports in Blender script: {imported - allowed}"


def test_find_blender_missing_gives_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.delenv(blend.BLENDER_ENV, raising=False)
  monkeypatch.setattr(shutil, "which", lambda _name: None)
  monkeypatch.setattr(blend, "_COMMON_BLENDER_PATHS", ())
  with pytest.raises(FileNotFoundError, match="Install Blender"):
    blend.find_blender()

  fake_bin = tmp_path / "blender"
  fake_bin.write_text("#!/bin/sh\nexit 0\n")
  fake_bin.chmod(0o755)
  assert blend.find_blender(fake_bin) == fake_bin
  monkeypatch.setenv(blend.BLENDER_ENV, str(fake_bin))
  assert blend.find_blender() == fake_bin


def test_pfm_roundtrip_and_validation(tmp_path: Path) -> None:
  img = np.arange(4 * 6 * 3).astype(np.float32).reshape(4, 6, 3) * 0.25 + 0.1
  pfm = tmp_path / "env.pfm"
  blend.write_pfm(pfm, img)
  loaded = blend.read_pfm(pfm)
  assert loaded.shape == (4, 6, 3) and loaded.dtype == np.float32
  np.testing.assert_allclose(loaded, img, rtol=0.0, atol=0.0)

  # Grayscale big-endian PFM (`Pf`, positive scale).
  gray_path = tmp_path / "gray.pfm"
  gray = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
  gray_path.write_bytes(b"Pf\n2 2\n2.0\n" + np.ascontiguousarray(gray[::-1], dtype=">f4").tobytes())
  out_gray = blend.read_pfm(gray_path)
  np.testing.assert_allclose(out_gray[..., 0], gray * 2.0)

  bad = tmp_path / "bad.pfm"
  bad.write_bytes(b"P6\n2 2\n-1.0\n")
  with pytest.raises(ValueError, match="magic"):
    blend.read_pfm(bad)


@pytest.mark.parametrize("world_format", ["pfm", "exr", "constant"])
def test_parse_export_builds_complete_scene(tmp_path: Path, world_format: str) -> None:
  export_dir = tmp_path / f"export_{world_format}"
  _write_synthetic_export(export_dir, world_format=world_format)
  builder = blend.parse_export(export_dir)
  scene = builder.build()

  assert scene.nmaterial == 2
  assert scene.nmesh == 2  # 2 material parts deduplicated across 2 instances
  assert scene.ninstance == 4  # 2 instances x 2 parts
  assert scene.nlight == 5
  assert scene.ncamera == 2
  assert scene.nenv == 1
  # Active camera ("MainCam") must be ordered first!
  assert scene.cameras.names.tolist() == ["MainCam", "OrthoTop"]
  assert scene.cameras.get(0).focal_length == pytest.approx(35.0)
  assert scene.cameras.get(0).fstop == pytest.approx(2.8)
  assert scene.cameras.get(1).projection == int(rw.scene.Projection.ORTHOGRAPHIC)
  assert scene.meta["blender_version"] == "4.2.0"

  if world_format != "constant":
    assert int(scene.environments.texture[0]) >= 0
    env_img_id = int(scene.textures.image[int(scene.environments.texture[0])])
    env_texels = scene.images.level(env_img_id)
    assert env_texels.shape[:2] == (16, 32)
    # Upper hemisphere brighter than ground bounce.
    assert float(env_texels[2, 16, 2]) > float(env_texels[12, 16, 2])


def test_parse_export_with_opt_in_spatial_chunking(tmp_path: Path) -> None:
  export_dir = tmp_path / "export_big"
  _write_synthetic_export(export_dir, world_format="pfm", big_mesh=True)
  opts = blend.BlendOptions(chunk_max_tris=400, weld_vertices=True)
  scene = blend.parse_export(export_dir, options=opts).build()
  # 1250 tris split with max_tris=400 -> 4 chunks per instance!
  assert scene.nmesh >= 4
  assert all(int(scene.meshes.tri_num[i]) <= 400 for i in range(scene.nmesh))


def test_bake_and_cached_load_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  src = tmp_path / "demo.blend"
  src.write_bytes(b"BLENDER-v305fake")
  out_rayw = tmp_path / "demo.rayw"
  calls = 0

  def fake_export(_source: object, out_dir: str | os.PathLike[str], **_kwargs: object) -> Path:
    nonlocal calls
    calls += 1
    return _write_synthetic_export(Path(out_dir), world_format="pfm")

  monkeypatch.setattr(blend, "export_blend", fake_export)

  # Bake compressed `.rayw` and load back.
  written = blend.bake(src, out_rayw, compress=True)
  assert written == out_rayw and out_rayw.is_file()
  assert calls == 1

  # Second load against the same cache file hits warm cache without re-invoking Blender!
  warm = blend.load(src, cache=out_rayw)
  assert calls == 1
  assert warm.ninstance == 4 and warm.nlight == 5 and warm.nenv == 1 and warm.ncamera == 2


def test_exporter_script_node_folding_and_world_bake_with_mock_bpy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Executes `BLENDER_EXPORTER_SCRIPT`'s node-folding logic against a lightweight fake `bpy`."""
  fake_bpy = types.ModuleType("bpy")
  fake_mathutils = types.ModuleType("mathutils")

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
    def __init__(self, ntype: str, inputs: dict[str | int, _Socket] | None = None, **extra: object) -> None:
      self.type = ntype
      self.inputs = inputs or {}
      for k, v in extra.items():
        setattr(self, k, v)

  # Build a Cycles node chain: RGB -> HueSat(Value=0.5) -> Reroute -> Principled BSDF Base Color.
  rgb_node = _Node("RGB", outputs=[types.SimpleNamespace(default_value=(0.8, 0.4, 0.2, 1.0))])
  hue_node = _Node("HUE_SAT", {"Color": _Socket((1, 1, 1, 1), _Link(rgb_node)), "Value": _Socket(0.5)})
  reroute = _Node("REROUTE", {0: _Socket(None, _Link(hue_node))})
  bsdf = _Node(
    "BSDF_PRINCIPLED",
    {
      "Base Color": _Socket((1, 1, 1, 1), _Link(reroute)),
      "Metallic": _Socket(0.75),
      "Roughness": _Socket(0.2),
    },
  )
  out_mat = _Node("OUTPUT_MATERIAL", {"Surface": _Socket(None, _Link(bsdf))}, is_active_output=True)
  mat = types.SimpleNamespace(
    name="FoldedMat",
    diffuse_color=(1, 1, 1, 1),
    metallic=0.0,
    roughness=0.5,
    use_nodes=True,
    node_tree=types.SimpleNamespace(nodes=[rgb_node, hue_node, reroute, bsdf, out_mat]),
  )

  monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
  monkeypatch.setitem(sys.modules, "mathutils", fake_mathutils)
  ns: dict[str, object] = {}
  exec(compile(blend.BLENDER_EXPORTER_SCRIPT, "<export_blend>", "exec"), ns)
  extract_mat = ns["_extract_material"]
  assert callable(extract_mat)
  extracted = extract_mat(mat, tmp_path / "textures", {})
  assert isinstance(extracted, dict)
  assert extracted["name"] == "FoldedMat"
  assert extracted["metallic"] == pytest.approx(0.75)
  assert extracted["roughness"] == pytest.approx(0.2)
  np.testing.assert_allclose(extracted["base_color"], [0.4, 0.2, 0.1], atol=1e-6)


def _area_light_scene(tmp_path: Path, lights: list[dict[str, object]]) -> rw.Scene:
  """The synthetic export with `lights` in place of its own."""
  export_dir = tmp_path / "export_area"
  manifest_path = _write_synthetic_export(export_dir, world_format="constant")
  manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
  manifest["lights"] = lights
  manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
  return blend.parse_export(export_dir).build()


def test_disk_and_ellipse_area_lights_keep_both_semi_axes(tmp_path: Path) -> None:
  """A Blender DISK (size on both axes) or ELLIPSE (size, size_y), the object's scale per axis,
  becomes a disk of semi-axes size_x / 2 and size_y / 2 (not the circle of the same area); its
  radiance is the power over pi x its area pi a b when normalized, over pi otherwise."""
  stretched = np.diag([1.5, 0.5, 1.0, 1.0])
  stretched[:3, 3] = (0.0, 0.0, 3.0)
  entry = {"type": "AREA", "color": [1.0, 1.0, 1.0], "energy": 40.0}
  scene = _area_light_scene(
    tmp_path,
    [
      {**entry, "name": "Circle", "shape": "DISK", "size": 1.0, "xform": np.eye(4).tolist()},
      {**entry, "name": "Squashed", "shape": "DISK", "size": 1.0, "xform": stretched.tolist()},
      {**entry, "name": "Ellipse", "shape": "ELLIPSE", "size": 2.0, "size_y": 0.5, "xform": np.eye(4).tolist()},
      {**entry, "name": "Raw", "shape": "ELLIPSE", "size": 2.0, "size_y": 0.5, "normalize": False, "xform": np.eye(4).tolist()},
    ],
  )
  lights = scene.lights
  by = {name: i for i, name in enumerate(lights.paths.tolist())}
  assert all(int(lights.kind[i]) == int(rw.scene.LightKind.DISK) for i in by.values())
  names = ("Circle", "Squashed", "Ellipse", "Raw")
  semi = [(float(lights.radius[by[name]]), float(lights.radius_y[by[name]])) for name in names]
  np.testing.assert_allclose(semi, [(0.5, 0.5), (0.75, 0.25), (1.0, 0.25), (1.0, 0.25)], rtol=1e-6)
  for name, (a, b) in zip(names, semi, strict=True):
    area = 1.0 if name == "Raw" else math.pi * a * b
    assert float(lights.intensity[by[name]]) == pytest.approx(40.0 / (math.pi * area))
