"""Targeted regression tests for P0/P2 asset parsing & malformed-input hardening."""

from __future__ import annotations

import base64
import dataclasses
import io
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from PIL import Image

import raywarp as rw
import raywarp.formats.gltf
from raywarp.core.pipeline.textures import dynamic, pool
from raywarp.core.pipeline.upload import meshes as mesh_upload
from raywarp.formats.gltf.reader import Gltf, convert_pil_image, decode_pil_array
from raywarp.integrations.airsim import Pose, Quaternionr, RaywarpAirSimClient, Vector3r
from raywarp.integrations.mujoco import cpu as mj_cpu
from raywarp.integrations.mujoco import from_gltf as mj_from_gltf
from raywarp.integrations.mujoco import hfield as mj_hfield
from raywarp.integrations.openfly import RaywarpOpenFlyBridge
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.images import decode as img_decode
from raywarp.scene.images import exr, hdr
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model.material import Material
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.scene import _validate_scene
from raywarp.scene.model.types import InstanceKind, Slot


def _png_bytes_16bit(values: np.ndarray) -> bytes:
  buf = io.BytesIO()
  Image.fromarray(values.astype(np.uint16)).save(buf, format="PNG")
  return buf.getvalue()


def _minimal_gpu_scene() -> rw.GpuScene[None]:
  sb = SceneBuilder()
  mat = sb.add_material(Material(base_color=(0.5, 0.5, 0.5)))
  sb.add_instance(InstanceKind.BOX, material=mat, size=(1.0, 1.0, 1.0), xform=np.eye(4, dtype=np.float32), path="/World/box")
  return rw.upload(sb.build(), device="cpu")


# ---------------------------------------------------------------------------
# 1. 16-bit PNG (I;16) in embedded GLB / data-URI
# ---------------------------------------------------------------------------


def test_gltf_embedded_and_data_uri_16bit_png_not_clamped_to_white(tmp_path: Path) -> None:
  """16-bit greyscale PNGs in GLB/data-URIs scale by 1/65535 instead of clamping >255 to 255."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  raw16 = np.array([[0, 16384], [32768, 65535]], dtype=np.uint16)
  png16 = _png_bytes_16bit(raw16)

  # Direct helper check
  with Image.open(io.BytesIO(png16)) as im:
    assert im.mode == "I;16"
    arr = decode_pil_array(im)
    assert arr.dtype == np.float32 and arr.shape == (2, 2, 1)
    np.testing.assert_allclose(arr[..., 0], raw16 / 65535.0, atol=1e-5)
    rgb8 = np.asarray(convert_pil_image(im, "RGB"))
    assert rgb8.dtype == np.uint8 and rgb8.shape == (2, 2, 3)
    np.testing.assert_array_equal(rgb8[..., 0], [[0, 64], [128, 255]])

  # Embedded GLB image (bufferView) through to_scene.py
  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  blob = bytearray(doc.binary_blob())
  blob += b"\0" * (-len(blob) % 4)
  bv_idx = len(doc.bufferViews)
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(png16)))
  blob += png16
  doc.buffers[0].byteLength = len(blob)
  doc.set_binary_blob(bytes(blob))
  doc.images[0] = pygltflib.Image(bufferView=bv_idx, mimeType="image/png")
  glb_out = tmp_path / "i16_embedded.glb"
  doc.save_binary(str(glb_out))

  scene = rw.formats.gltf.load(glb_out, cache=None)
  mid = int(scene.instances.material[0])
  tex_id = int(scene.materials.tex[mid, Slot.BASE_COLOR])
  img_id = int(scene.textures.image[tex_id])
  level0 = scene.images.level(img_id, 0)
  assert np.issubdtype(level0.dtype, np.floating)
  np.testing.assert_allclose(level0[..., 0], raw16 / 65535.0, atol=1e-3)

  # Data-URI through mujoco/from_gltf.py
  uri = "data:image/png;base64," + base64.b64encode(png16).decode("ascii")
  doc.images[0] = pygltflib.Image(uri=uri, mimeType="image/png")
  glb_uri = tmp_path / "i16_uri.glb"
  doc.save_binary(str(glb_uri))
  mjcf_dir = tmp_path / "mjcf"
  mj_from_gltf.convert(glb_uri, mjcf_dir, name="i16")
  saved_png = next((mjcf_dir / "textures").glob("*basecolor*.png"))
  with Image.open(saved_png) as out_im:
    got = np.asarray(out_im)[..., 0]
  np.testing.assert_array_equal(got, [[0, 64], [128, 255]])


# ---------------------------------------------------------------------------
# 2. Float EXR / float32 data & signed normal maps preserved as float16
# ---------------------------------------------------------------------------


def test_texture_pool_preserves_float16_for_float_data_and_signed_normal_maps() -> None:
  """Non-color TexturePool recipes with float sources stay float16 instead of clipping to uint8."""
  sb = SceneBuilder()
  # Signed tangent-space normal map with negative X/Y components + high precision values.
  signed_nrm = np.array(
    [
      [[-0.6, -0.8, 0.0], [0.25, -0.5, 0.829]],
      [[0.1234, 0.5678, 0.8139], [-0.9, 0.1, 0.424]],
    ],
    dtype=np.float32,
  )
  tex_id = sb.add_texture(signed_nrm, colorspace=ColorSpace.LIN_REC709)
  scene = sb.build()

  tp = pool.TexturePool(scene, LoadReport(), device=wp.get_device("cpu"))
  recipe = (
    pool.Channel(tex_id, 0),
    pool.Channel(tex_id, 1, invert=True),
    pool.Channel(tex_id, 2),
    pool.ONE,
  )
  req = pool._Request(recipe=recipe, color=False, red_range=False, normal=True)
  texels, srgb, _ = tp._texels(req)

  assert srgb is False
  assert texels.dtype == np.float16
  # Rows are vertically flipped by _resampled; verify negative X and 1 - (-0.8) = 1.8 survive.
  np.testing.assert_allclose(texels[1, 0, 0], -0.6, atol=2e-3)
  np.testing.assert_allclose(texels[1, 0, 1], 1.8, atol=2e-3)
  np.testing.assert_allclose(texels[0, 0, 0], 0.1234, atol=2e-3)

  # Full pool build/finish succeeds on CPU with float16 normal map.
  core_id = tp.get(recipe, color=False, normal=True)
  tp.finish()
  assert core_id >= 1 and len(tp.textures) > core_id


# ---------------------------------------------------------------------------
# 3. PNG L+tRNS & RGB+tRNS transparency + I;16S / I;16N
# ---------------------------------------------------------------------------


def test_png_l_and_rgb_trns_transparency_and_wide_grey_modes(tmp_path: Path) -> None:
  """L+tRNS promotes to LA, RGB+tRNS promotes to RGBA, and I;16S/I;16N are wide grey."""
  assert "I;16S" in img_decode._WIDE_GREY
  assert "I;16N" in img_decode._WIDE_GREY
  assert img_decode._pil_channels("L", True) == (2, "LA")
  assert img_decode._pil_channels("RGB", True) == (4, "RGBA")
  assert img_decode._pil_channels("L", False) == (1, "L")
  assert img_decode._pil_channels("RGB", False) == (4, "RGB")

  # L + tRNS PNG
  l_path = tmp_path / "l_trns.png"
  Image.fromarray(np.array([[10, 200], [50, 10]], dtype=np.uint8), mode="L").save(l_path, format="PNG", transparency=10)
  src_l = img_decode.ImageSource(path=str(l_path), transfer="linear")
  data_l, _ = img_decode.read_file(src_l)
  info_l = img_decode.probe(src_l, data_l)
  assert info_l.channels == 2 and info_l.error == ""
  px_l, err_l = img_decode.decode_base(src_l, info_l, data_l)
  assert err_l == "" and px_l.shape == (2, 2, 2)
  np.testing.assert_array_equal(px_l[..., 1], [[0, 255], [255, 0]])

  # RGB + tRNS PNG
  rgb_path = tmp_path / "rgb_trns.png"
  rgb = np.array([[[10, 20, 30], [40, 50, 60]], [[70, 80, 90], [10, 20, 30]]], dtype=np.uint8)
  Image.fromarray(rgb, mode="RGB").save(rgb_path, format="PNG", transparency=(10, 20, 30))
  src_rgb = img_decode.ImageSource(path=str(rgb_path), transfer="srgb")
  data_rgb, _ = img_decode.read_file(src_rgb)
  info_rgb = img_decode.probe(src_rgb, data_rgb)
  assert info_rgb.channels == 4 and info_rgb.error == ""
  px_rgb, err_rgb = img_decode.decode_base(src_rgb, info_rgb, data_rgb)
  assert err_rgb == "" and px_rgb.shape == (2, 2, 4)
  np.testing.assert_array_equal(px_rgb[..., 3], [[0, 255], [255, 0]])


# ---------------------------------------------------------------------------
# 4. Radiance .hdr edge cases
# ---------------------------------------------------------------------------


def test_hdr_trailing_format_whitespace_exposure_blank_lines_and_flat_0202(tmp_path: Path) -> None:
  """HDR reader strips FORMAT=, applies accumulated EXPOSURE=, skips extra blank lines, accepts
  multi-space resolution lines, and decodes flat scanlines starting with R=2, G=2, B<128."""
  # Flat scanline of width 8 whose first pixel is [2, 2, 10, 128] (B=10 < 128, (10<<8)|128 != 8).
  flat_scanline = np.zeros((1, 8, 4), dtype=np.uint8)
  flat_scanline[0, 0] = [2, 2, 10, 128]
  flat_scanline[0, 1:] = [128, 64, 32, 129]  # scale = 2^(129-136) = 2^-7
  header = (
    b"#?RADIANCE\r\n"
    b"FORMAT=32-bit_rle_rgbe   \r\n"
    b"EXPOSURE=2.0\r\n"
    b"EXPOSURE= 0.25 \r\n"
    b"\r\n"
    b"\r\n"
    b"-Y   1   +X   8  \r\n"
  )
  p = tmp_path / "quirky.hdr"
  p.write_bytes(header + flat_scanline.tobytes())

  assert hdr.size(str(p)) == (1, 8)
  got = hdr.read_hdr(p)
  assert got.shape == (1, 8, 3) and got.dtype == np.float32
  # Combined exposure = 2.0 * 0.25 = 0.5 -> dividing by 0.5 multiplies radiance by 2.0.
  exp0 = np.array([2, 2, 10], np.float32) * np.ldexp(1.0, 128 - 136) / 0.5
  exp1 = np.array([128, 64, 32], np.float32) * np.ldexp(1.0, 129 - 136) / 0.5
  np.testing.assert_allclose(got[0, 0], exp0, rtol=1e-6)
  np.testing.assert_allclose(got[0, 1], exp1, rtol=1e-6)


# ---------------------------------------------------------------------------
# 5. Zero-scale hidden mesh nodes
# ---------------------------------------------------------------------------


def test_zero_scale_mesh_node_stays_zero_not_inflated_to_unit() -> None:
  """A mesh instance with scale=[0,0,0] keeps zero scale in bake_stretches and instance_poses."""
  sb = SceneBuilder()
  pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
  tris = np.array([[0, 1, 2]], np.int32)
  mesh = sb.add_mesh(pts, tris)
  zero_xf = np.zeros((3, 4), np.float32)
  zero_xf[:, 3] = [1.0, 2.0, 3.0]
  flat_xf = np.array([[1, 0, 0, 4], [0, 1, 0, 5], [0, 0, 0, 6]], np.float32)
  sb.add_instance(InstanceKind.MESH, mesh=mesh, xform=zero_xf, path="/World/hidden")
  sb.add_instance(InstanceKind.MESH, mesh=mesh, xform=flat_xf, path="/World/flat")
  scene = sb.build()

  report = LoadReport()
  baked = mesh_upload.bake_stretches(scene, scaled=True, report=report, paths=scene.instances.paths.tolist())
  # Zero-scale node stays 0.0 (not inflated to 1.0!).
  np.testing.assert_array_equal(baked.instances.xform[0, :, :3], np.zeros((3, 3), np.float32))
  poses = mesh_upload.instance_poses(baked)
  np.testing.assert_array_equal(poses.rot[0], np.zeros((3, 3), np.float32))
  # Non-zero flat [1, 1, 0] node is still reported and left unscaled (unit rotation).
  assert "gpu.instance.degenerate_mesh_scale(unscaled)" in report.approximated
  np.testing.assert_allclose(baked.instances.xform[1, :, :3], np.eye(3, dtype=np.float32), atol=1e-5)


# ---------------------------------------------------------------------------
# 6. glTF sparse accessors, MAT2/MAT3, view_bytes, cyclic nodes, uint32 >= 2^31, mujoco/from_gltf
# ---------------------------------------------------------------------------


def test_gltf_sparse_accessor_mat2_mat3_and_view_bounds(tmp_path: Path) -> None:
  """Sparse accessors scatter before normalization; MAT2/MAT3 work; bad view_bytes raises."""
  pygltflib = pytest.importorskip("pygltflib")

  base = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], dtype=np.float32)
  sparse_idx = np.array([1, 3], dtype=np.uint16)
  sparse_vals = np.array([[100.0, 200.0, 300.0], [400.0, 500.0, 600.0]], dtype=np.float32)
  # Normalized uint8 sparse onto bufferView-less zero base
  norm_idx = np.array([0, 2], dtype=np.uint8)
  norm_vals = np.array([[255, 0], [0, 255]], dtype=np.uint8)
  mat2 = np.array([[[1, 2], [3, 4]]], dtype=np.float32)
  mat3 = np.array([[[1, 2, 3], [4, 5, 6], [7, 8, 9]]], dtype=np.float32)

  blob = bytearray()
  views: list[pygltflib.BufferView] = []

  def push(arr: np.ndarray) -> int:
    blob.extend(b"\0" * (-len(blob) % 4))
    raw = arr.tobytes()
    views.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(raw)))
    blob.extend(raw)
    return len(views) - 1

  bv_base = push(base)
  bv_sidx = push(sparse_idx)
  bv_sval = push(sparse_vals)
  bv_nidx = push(norm_idx)
  bv_nval = push(norm_vals)
  bv_m2 = push(mat2)
  bv_m3 = push(mat3)
  # Out-of-bounds bufferView
  bv_oob = len(views)
  views.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob) - 2, byteLength=16))

  doc = pygltflib.GLTF2(
    buffers=[pygltflib.Buffer(byteLength=len(blob))],
    bufferViews=views,
    accessors=[
      pygltflib.Accessor(
        bufferView=bv_base,
        componentType=5126,
        count=4,
        type="VEC3",
        sparse=pygltflib.Sparse(
          count=2,
          indices=pygltflib.AccessorSparseIndices(bufferView=bv_sidx, componentType=5123),
          values=pygltflib.AccessorSparseValues(bufferView=bv_sval),
        ),
      ),
      pygltflib.Accessor(
        bufferView=None,
        componentType=5121,
        count=3,
        type="VEC2",
        normalized=True,
        sparse=pygltflib.Sparse(
          count=2,
          indices=pygltflib.AccessorSparseIndices(bufferView=bv_nidx, componentType=5121),
          values=pygltflib.AccessorSparseValues(bufferView=bv_nval),
        ),
      ),
      pygltflib.Accessor(bufferView=bv_m2, componentType=5126, count=1, type="MAT2"),
      pygltflib.Accessor(bufferView=bv_m3, componentType=5126, count=1, type="MAT3"),
    ],
  )
  doc.set_binary_blob(bytes(blob))
  p = tmp_path / "sparse.glb"
  doc.save_binary(str(p))

  g = Gltf(p)
  expected_base = base.copy()
  expected_base[[1, 3]] = sparse_vals
  np.testing.assert_allclose(g.accessor(0), expected_base)
  np.testing.assert_allclose(g.accessor(1), [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]], atol=1e-6)
  assert g.accessor(2).shape == (1, 4)
  assert g.accessor(3).shape == (1, 9)
  with pytest.raises(ValueError, match="out of bounds"):
    g.view_bytes(bv_oob)


def test_gltf_cyclic_nodes_and_uint32_index_overflow_raise_value_error(tmp_path: Path) -> None:
  """Cyclic node graphs and uint32 indices >= 2^31 raise ValueError."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  src = tmp_path / "quad.glb"
  quad_glb(src)

  # Cyclic nodes: 0 -> 1 -> 0
  doc = pygltflib.GLTF2().load(str(src))
  doc.nodes = [pygltflib.Node(children=[1]), pygltflib.Node(children=[0])]
  doc.scenes = [pygltflib.Scene(nodes=[0])]
  cyclic = tmp_path / "cyclic.glb"
  doc.save_binary(str(cyclic))
  with pytest.raises(ValueError, match="cyclic node graph"):
    rw.formats.gltf.load(cyclic, cache=None)

  # uint32 index >= 2^31
  doc2 = pygltflib.GLTF2().load(str(src))
  blob = bytearray(doc2.binary_blob())
  blob += b"\0" * (-len(blob) % 4)
  huge_idx = np.array([0, 1, 1 << 31], dtype=np.uint32).tobytes()
  bv = len(doc2.bufferViews)
  doc2.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(huge_idx)))
  blob += huge_idx
  doc2.buffers[0].byteLength = len(blob)
  doc2.set_binary_blob(bytes(blob))
  acc = len(doc2.accessors)
  doc2.accessors.append(pygltflib.Accessor(bufferView=bv, componentType=5125, count=3, type="SCALAR"))
  doc2.meshes[0].primitives[0].indices = acc
  bad_idx = tmp_path / "huge_u32.glb"
  doc2.save_binary(str(bad_idx))
  with pytest.raises(ValueError, match=r"2\^31"):
    rw.formats.gltf.load(bad_idx, cache=None)


def test_mujoco_from_gltf_guards_non_multiple_3_singular_scale_and_empty_scenes(tmp_path: Path) -> None:
  """from_gltf handles non-indexed len(pos)%3!=0, zero-scale matrices, and empty doc.scenes."""
  pygltflib = pytest.importorskip("pygltflib")

  # 1. Empty doc.scenes
  empty_doc = pygltflib.GLTF2(scenes=[], nodes=[], meshes=[])
  empty_glb = tmp_path / "empty.glb"
  empty_doc.save_binary(str(empty_glb))
  xml_empty = mj_from_gltf.convert(empty_glb, tmp_path / "out_empty", name="empty")
  assert xml_empty.exists()

  # 2. Non-indexed 4 vertices (4 % 3 != 0) + normals + zero-scale singular node matrix
  pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
  nrm = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
  raw_pos, raw_nrm = pos.tobytes(), nrm.tobytes()
  blob = raw_pos + raw_nrm
  doc = pygltflib.GLTF2(
    buffers=[pygltflib.Buffer(byteLength=len(blob))],
    bufferViews=[
      pygltflib.BufferView(buffer=0, byteOffset=0, byteLength=len(raw_pos)),
      pygltflib.BufferView(buffer=0, byteOffset=len(raw_pos), byteLength=len(raw_nrm)),
    ],
    accessors=[
      pygltflib.Accessor(bufferView=0, componentType=5126, count=4, type="VEC3"),
      pygltflib.Accessor(bufferView=1, componentType=5126, count=4, type="VEC3"),
    ],
    meshes=[pygltflib.Mesh(primitives=[pygltflib.Primitive(attributes=pygltflib.Attributes(POSITION=0, NORMAL=1))])],
    nodes=[pygltflib.Node(mesh=0, scale=[0.0, 0.0, 0.0])],
    scenes=[pygltflib.Scene(nodes=[0])],
    scene=0,
  )
  doc.set_binary_blob(blob)
  p = tmp_path / "weird.glb"
  doc.save_binary(str(p))
  xml = mj_from_gltf.convert(p, tmp_path / "out_weird", name="weird")
  assert xml.exists()


# ---------------------------------------------------------------------------
# 7. .rayw levels, 0-channel EXR, _pack_f16 HDR clamp, AirSim, OpenFly, MuJoCo cpu/hfield
# ---------------------------------------------------------------------------


def test_rayw_images_validation_rejects_excessive_mip_levels() -> None:
  """validate_scene rejects malformed Images.levels > max(w, h).bit_length() immediately."""
  sb = SceneBuilder()
  sb.add_image(np.zeros((4, 4, 4), dtype=np.uint8))
  scene = sb.build()
  bad_imgs = dataclasses.replace(scene.images, levels=np.array([10_000_000], dtype=np.int32))
  bad_scene = dataclasses.replace(scene, images=bad_imgs)
  with pytest.raises(ValueError, match="invalid image metadata"):
    _validate_scene(bad_scene)


def test_exr_zero_channels_raises_clean_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
  """0-channel EXR raises clean ValueError instead of crashing inside np.stack([])."""
  monkeypatch.setattr(exr, "_require", lambda: None)

  class _FakeBox:
    min = SimpleNamespace(x=0, y=0)
    max = SimpleNamespace(x=3, y=3)

  class _FakeInputFile:
    def __init__(self, _src: object) -> None:
      pass

    def header(self) -> dict[str, object]:
      return {"dataWindow": _FakeBox(), "channels": {}}

    def close(self) -> None:
      pass

  class _FakeFile:
    def __init__(self, _src: object, separate_channels: bool = True) -> None:
      del separate_channels
      self.parts = [SimpleNamespace(channels={})]

    def __enter__(self) -> _FakeFile:
      return self

    def __exit__(self, *_: object) -> None:
      pass

  fake_mod = SimpleNamespace(InputFile=_FakeInputFile, File=_FakeFile)
  monkeypatch.setitem(__import__("sys").modules, "OpenEXR", fake_mod)
  with pytest.raises(ValueError, match="no channels"):
    exr.read_header("empty.exr")
  with pytest.raises(ValueError, match="no channels"):
    exr.decode("empty.exr")


def test_dynamic_pack_f16_clamps_hdr_values() -> None:
  """_pack_f16 clamps float32 inputs > 65504 to finite float16 instead of overflowing to +/-inf."""
  dev = wp.get_device("cpu")
  src_np = np.array([[[1e6, -1e6, 12.5, 1.0]]], dtype=np.float32)
  src = wp.array(src_np, dtype=wp.vec4, device=dev)
  dst = wp.zeros((1, 1), dtype=wp.vec4h, device=dev)
  wp.launch(dynamic._pack_f16, dim=(1, 1), inputs=[src], outputs=[dst], device=dev)
  out = dst.numpy()[0, 0]
  assert np.all(np.isfinite(out))
  np.testing.assert_allclose(out, [65504.0, -65504.0, 12.5, 1.0], rtol=1e-3)


def test_airsim_normalizes_and_validates_poses() -> None:
  """AirSim normalizes unnormalized/zero quaternions and rejects non-finite poses."""
  gpu = _minimal_gpu_scene()
  with RaywarpAirSimClient(gpu, vehicles=("d0", "d1"), resolution=(16, 16)) as client:
    # Zero quaternion -> identity (0, 0, 0, 1)
    client.simSetVehiclePose(Pose(Vector3r(1.0, 2.0, 3.0), Quaternionr(0.0, 0.0, 0.0, 0.0)), vehicle_name="d0")
    got = client.simGetVehiclePose("d0")
    np.testing.assert_allclose(
      [got.orientation.x_val, got.orientation.y_val, got.orientation.z_val, got.orientation.w_val],
      [0.0, 0.0, 0.0, 1.0],
    )
    # Unnormalized quaternion -> unit length
    client.simSetVehiclePoses([[0, 0, 0, 0, 3, 0, 4], [1, 0, 0, 0, 0, 0, 0]])
    p0 = client.simGetVehiclePose("d0").orientation
    p1 = client.simGetVehiclePose("d1").orientation
    np.testing.assert_allclose([p0.x_val, p0.y_val, p0.z_val, p0.w_val], [0.0, 0.6, 0.0, 0.8], atol=1e-6)
    np.testing.assert_allclose([p1.x_val, p1.y_val, p1.z_val, p1.w_val], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
    # Camera pose normalization + non-finite rejection
    client.simSetCameraPose("0", Pose(Vector3r(0, 0, 0), Quaternionr(0, 0, 0, 0)), vehicle_name="d0")
    with pytest.raises(ValueError, match="non-finite"):
      client.simSetVehiclePose(Pose(Vector3r(math.nan, 0.0, 0.0), Quaternionr()), vehicle_name="d0")
    with pytest.raises(ValueError, match="non-finite"):
      client.simSetVehiclePoses([[0, 0, 0, 0, 0, 0, math.inf]])
    with pytest.raises(ValueError, match="non-finite"):
      client.simSetCameraPose("0", Pose(Vector3r(0, 0, 0), Quaternionr(math.nan, 0, 0, 1)), vehicle_name="d0")


def test_openfly_rejects_negative_world_and_non_finite_poses() -> None:
  """OpenFly rejects negative/out-of-range world indices and non-finite poses."""
  gpu = _minimal_gpu_scene()
  with RaywarpOpenFlyBridge(gpu, resolution=(16, 16), nworld=2) as bridge:
    with pytest.raises(ValueError, match="world index"):
      bridge.set_camera_pose(0.0, 0.0, 0.0, 0.0, 0.0, world=-1)
    with pytest.raises(ValueError, match="world index"):
      bridge.set_camera_pose(0.0, 0.0, 0.0, 0.0, 0.0, world=2)
    with pytest.raises(ValueError, match="non-finite"):
      bridge.set_camera_pose(math.nan, 0.0, 0.0, 0.0, 0.0, world=0)
    with pytest.raises(ValueError, match="world index"):
      bridge.get_camera_data("color", world=-1)
    with pytest.raises(ValueError, match="non-finite"):
      bridge.render_batch([[0, 0, 0, math.inf, 0, 0]])


def test_mujoco_cpu_feed_mjdata_unwraps_and_rejects_non_finite() -> None:
  """feed_mjdata unwraps dm_control (.ptr) and robosuite (._data) and rejects non-finite arrays."""
  target = SimpleNamespace(
    geom_xpos=np.zeros((2, 1, 3), dtype=np.float32),
    geom_xmat=np.zeros((2, 1, 3, 3), dtype=np.float32),
  )
  raw0 = SimpleNamespace(geom_xpos=np.array([[1.0, 2.0, 3.0]]), geom_xmat=np.eye(3).reshape(1, 9))
  raw1 = SimpleNamespace(geom_xpos=np.array([[4.0, 5.0, 6.0]]), geom_xmat=np.eye(3).reshape(1, 9))
  mj_cpu.feed_mjdata(target, [SimpleNamespace(ptr=raw0), SimpleNamespace(_data=raw1)])
  np.testing.assert_allclose(target.geom_xpos[0, 0], [1.0, 2.0, 3.0])
  np.testing.assert_allclose(target.geom_xpos[1, 0], [4.0, 5.0, 6.0])

  bad = SimpleNamespace(geom_xpos=np.array([[math.nan, 0.0, 0.0]]), geom_xmat=np.eye(3).reshape(1, 9))
  with pytest.raises(ValueError, match="non-finite"):
    mj_cpu.feed_mjdata(target, [raw0, bad])


def test_mujoco_hfield_rejects_nrow_or_ncol_below_2() -> None:
  """height_fields raises ValueError when nrow < 2 or ncol < 2 instead of dividing by zero."""
  dev = wp.get_device("cpu")
  mjm = SimpleNamespace(nhfield=1, hfield_nrow=np.array([1], dtype=np.int32), hfield_ncol=np.array([4], dtype=np.int32))
  m = SimpleNamespace(hfield_data=wp.zeros(4, dtype=wp.float32, device=dev))
  with pytest.raises(ValueError, match="nrow and ncol must be >= 2"):
    mj_hfield.height_fields(mjm, m, [0])  # type: ignore[arg-type]
