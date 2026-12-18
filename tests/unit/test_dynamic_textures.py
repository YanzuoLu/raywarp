"""CPU unit and render tests for runtime GPU-tensor textures (`DynamicTexture`)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import TexRole
from raywarp.core.pipeline.textures.dynamic import DynamicTexture, DynamicTextureBank
from raywarp.core.trace import omm_sources
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model.material import Material, RaywarpExt
from raywarp.scene.model.types import AlphaMode, InstanceKind, Slot, TextureRef


def test_dynamic_texture_layouts_dtypes_and_immutable_handle() -> None:
  tex = DynamicTexture(8, 6, dtype="uint8", srgb=False, mipmaps=True, device="cpu")
  orig_handle = tex.tex_handle
  orig_mips = tex.mip_handles
  assert tex.num_mip_levels == 4  # 8x6 -> 4x3 -> 2x1 -> 1x1

  # HWC uint8 4-channel update
  hwc4 = np.zeros((6, 8, 4), dtype=np.uint8)
  hwc4[..., 0] = 200
  hwc4[..., 1] = 100
  hwc4[..., 2] = 50
  hwc4[..., 3] = 255
  tex.update(wp.array(hwc4, dtype=wp.uint8, device="cpu"))
  assert tex.tex_handle == orig_handle
  assert tex.mip_handles == orig_mips
  # Level 0 and coarsest 1x1 mip level should match uniform color
  np.testing.assert_allclose(tex._linear[0].numpy()[0, 0], [200 / 255, 100 / 255, 50 / 255, 1.0], atol=1e-4)
  np.testing.assert_allclose(tex._linear[-1].numpy()[0, 0], [200 / 255, 100 / 255, 50 / 255, 1.0], atol=1e-3)

  # CHW float32 3-channel update with flip_y
  chw3 = np.zeros((3, 6, 8), dtype=np.float32)
  chw3[0, 0, :] = 1.0  # top row red
  chw3[1, -1, :] = 1.0  # bottom row green
  tex.update(wp.array(chw3, dtype=wp.float32, device="cpu"), layout="chw", flip_y=True)
  assert tex.tex_handle == orig_handle
  lin0 = tex._linear[0].numpy()
  np.testing.assert_allclose(lin0[0, 0], [0.0, 1.0, 0.0, 1.0], atol=1e-4)
  np.testing.assert_allclose(lin0[-1, 0], [1.0, 0.0, 0.0, 1.0], atol=1e-4)

  # 2D grayscale float16 update
  gray = np.full((6, 8), 0.5, dtype=np.float16)
  tex.update(wp.array(gray, dtype=wp.float16, device="cpu"))
  assert tex.tex_handle == orig_handle
  np.testing.assert_allclose(tex._linear[0].numpy()[0, 0], [0.5, 0.5, 0.5, 1.0], atol=1e-3)

  # Vector array (vec3) update
  vec3_img = np.tile(np.array([0.2, 0.4, 0.8], dtype=np.float32), (6, 8, 1))
  tex.update(wp.array(vec3_img, dtype=wp.vec3, device="cpu"))
  assert tex.tex_handle == orig_handle
  np.testing.assert_allclose(tex._linear[0].numpy()[0, 0], [0.2, 0.4, 0.8, 1.0], atol=1e-4)


def test_dynamic_texture_odd_mips_linear_average() -> None:
  tex = DynamicTexture(5, 3, dtype="float32", srgb=False, mipmaps=True, device="cpu")
  img = np.zeros((3, 5, 4), dtype=np.float32)
  img[..., 0] = np.linspace(0.0, 1.0, 5, dtype=np.float32)[None, :]
  img[..., 3] = 1.0
  tex.update(wp.array(img, dtype=wp.float32, device="cpu"))
  # Full-extent area box filter preserves exact mean at the 1x1 mip level!
  np.testing.assert_allclose(tex._linear[-1].numpy()[0, 0, 0], float(img[..., 0].mean()), atol=1e-4)


def test_dynamic_texture_live_render_and_omm_exclusion() -> None:
  sb = SceneBuilder()
  pts = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32)
  tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
  uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
  mesh = sb.add_mesh(pts, tris, uvs=uvs)
  # Base color + opacity cutout textures (non-uniform so constant folding keeps GPU slots).
  tex_img = np.full((8, 8, 4), [255, 0, 0, 255], dtype=np.uint8)
  tex_img[0, 0] = [254, 0, 0, 255]
  tex_id = sb.add_texture(tex_img, colorspace=ColorSpace.SRGB_REC709)
  op_img = np.full((8, 8, 4), [200, 200, 200, 255], dtype=np.uint8)
  op_img[0, 0] = [199, 199, 199, 255]
  op_id = sb.add_texture(op_img, colorspace=ColorSpace.DATA)
  mat = sb.add_material(
    Material(
      base_color=(1.0, 1.0, 1.0),
      ext=RaywarpExt(alpha_mode=AlphaMode.MASK, alpha_cutoff=0.5),
    )
    .with_texture(Slot.BASE_COLOR, TextureRef(tex_id))
    .with_texture(Slot.GEOMETRY_OPACITY, TextureRef(op_id))
  )
  sb.add_instance(InstanceKind.MESH, mesh=mesh, material=mat, xform=np.eye(4, dtype=np.float32))
  host = sb.build()
  gpu = rw.upload(host, device="cpu")

  # Before marking opacity texture dynamic, OMM source is valid
  ht_static = omm_sources.host_tables(gpu)
  assert omm_sources.source_of(ht_static, 0) is not None

  mat_tex = gpu.tables["material.texture"].numpy()
  color_slot = int(mat_tex[0, 0, int(TexRole.RGB)])
  opacity_slot = int(mat_tex[0, 0, int(TexRole.OPACITY)])
  assert color_slot > 0 and opacity_slot > 0

  bank = DynamicTextureBank(gpu)
  _, dyn_color = bank.add("albedo", 8, 8, dtype="uint8", srgb=True, slot=color_slot)
  _, dyn_op = bank.add("opacity", 8, 8, dtype="uint8", srgb=False, slot=opacity_slot)

  # After registering opacity_slot as dynamic, static OMM baking must exclude it!
  ht_dyn = omm_sources.host_tables(gpu)
  assert omm_sources.source_of(ht_dyn, 0) is None

  # Seed both textures: bright red & fully opaque
  dyn_color.update(wp.array(np.full((8, 8, 4), [255, 0, 0, 255], dtype=np.uint8), dtype=wp.uint8, device="cpu"))
  dyn_op.update(wp.array(np.full((8, 8, 4), [255, 255, 255, 255], dtype=np.uint8), dtype=wp.uint8, device="cpu"))

  cam = rw.CameraSpec(fovy=60.0)
  settings = rw.RenderSettings(outputs=rw.Outputs.of("rgb"))
  settings = settings.replace(**{"surfaces.shading": "unlit"})
  with rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(16, 16), settings=settings) as r:
    # Camera at (0, 0, 2) looking down -Z at quad on z=0
    r.camera_pose.assign(np.array([[[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32))
    out1 = r.render()
    assert out1.rgb is not None
    rgb1 = out1.rgb.numpy()[0, 0, 8, 8, :3].copy()
    assert rgb1[0] > 180 and rgb1[1] < 40 and rgb1[2] < 40

    # Update live texture in place to bright green without recreating renderer or tex handle
    h_before = dyn_color.tex_handle
    bank.update("albedo", wp.array(np.full((8, 8, 4), [0, 255, 0, 255], dtype=np.uint8), dtype=wp.uint8, device="cpu"))
    assert dyn_color.tex_handle == h_before

    out2 = r.render()
    assert out2.rgb is not None
    rgb2 = out2.rgb.numpy()[0, 0, 8, 8, :3].copy()
    assert rgb2[1] > 180 and rgb2[0] < 40 and rgb2[2] < 40


def test_dynamic_texture_validation_errors() -> None:
  tex = DynamicTexture(4, 4, device="cpu")
  with pytest.raises(TypeError):
    tex.update(np.zeros((4, 4, 4), dtype=np.uint8))  # raw numpy rejected (expects wp.array or torch.Tensor)
  with pytest.raises(ValueError):
    tex.update(wp.zeros((8, 8, 4), dtype=wp.uint8, device="cpu"))
