"""`GpuScene.texture_slots`: the texture slots an uploaded Scene built from each host texture."""

from __future__ import annotations

from typing import Final

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import TexRole
from raywarp.core.pipeline.textures.formats import EXACT_STORAGE
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model.lights import EnvironmentLight
from raywarp.scene.model.material import Material, RaywarpExt
from raywarp.scene.model.types import AlphaMode, InstanceKind, Slot, TextureRef, Wrap

DEVICE: Final = wp.get_device()
QUAD: Final = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
QUAD_TRIS: Final = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
QUAD_UV: Final = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)


def _rgba(seed: int, side: int = 16) -> np.ndarray:
  """A non-constant (side, side, 4) uint8 image (constant images fold away at upload)."""
  return np.random.default_rng(seed).integers(0, 256, (side, side, 4), dtype=np.uint8)


def _builder() -> tuple[rw.SceneBuilder, int]:
  """A builder and the quad mesh its materials are put on."""
  b = rw.SceneBuilder()
  return b, b.add_mesh(QUAD, QUAD_TRIS, uvs=QUAD_UV)


def _put(b: rw.SceneBuilder, mesh: int, material: Material) -> int:
  """Adds `material` on an instance of `mesh`; returns the material id."""
  mat = b.add_material(material)
  b.add_instance(InstanceKind.MESH, mesh=mesh, material=mat, xform=np.eye(4, dtype=np.float32))
  return mat


def _role(gpu: rw.GpuScene, material: int, role: TexRole) -> int:
  """The texture slot material `material`'s `role` reads (world 0), -1 when unbound."""
  return int(gpu.tables["material.texture"].numpy()[0, material, int(role)])


def _white(**kw: object) -> Material:
  return Material(base_color=(1.0, 1.0, 1.0), **kw)


def test_host_texture_ids_are_not_slots() -> None:
  """Host texture 0 has a slot above the reserved white texture 0, and a host id equal to another
  texture's slot names its own texture's slots, not that slot."""
  b, mesh = _builder()
  t0, t1 = b.add_texture(_rgba(0)), b.add_texture(_rgba(1))
  m0 = _put(b, mesh, _white().with_texture(Slot.BASE_COLOR, TextureRef(t0)))
  m1 = _put(b, mesh, _white().with_texture(Slot.BASE_COLOR, TextureRef(t1)))
  gpu = rw.upload(b.build(), DEVICE)
  rgb0, rgb1 = _role(gpu, m0, TexRole.RGB), _role(gpu, m1, TexRole.RGB)
  assert (t0, t1) == (0, 1) and rgb0 == 1 and rgb1 == 2
  assert gpu.texture_slots(t0) == (rgb0,)
  assert gpu.texture_slots(t1) == (rgb1,)  # host id 1 is texture 0's slot: the query reads host ids
  assert 0 not in gpu.texture_slots(t0) + gpu.texture_slots(t1)


def test_out_of_range_ids_and_sources_without_a_map_raise() -> None:
  b, mesh = _builder()
  tex = b.add_texture(_rgba(2))
  _put(b, mesh, _white().with_texture(Slot.BASE_COLOR, TextureRef(tex)))
  gpu = rw.upload(b.build(), DEVICE)
  for bad in (-1, 1, 7):
    with pytest.raises(ValueError, match="out of range"):
      gpu.texture_slots(bad)
  gpu._texture_slots_by_source = None  # a scene from another adapter
  with pytest.raises(ValueError, match="uploaded from a Scene"):
    gpu.texture_slots(tex)


@pytest.mark.parametrize("fold", [True, False])
def test_constant_textures_have_slots_only_when_not_folded(fold: bool) -> None:
  b, mesh = _builder()
  tex = b.add_texture(np.full((8, 8, 4), (200, 30, 30, 255), np.uint8))
  mat = _put(b, mesh, _white().with_texture(Slot.BASE_COLOR, TextureRef(tex)))
  gpu = rw.upload(b.build(), DEVICE, options=rw.SceneOptions(fold_constant_textures=fold))
  rgb = _role(gpu, mat, TexRole.RGB)
  if fold:
    assert rgb == -1 and gpu.texture_slots(tex) == ()
  else:
    assert rgb > 0 and gpu.texture_slots(tex) == (rgb,)


def test_unread_and_environment_only_textures_have_no_slot() -> None:
  b, mesh = _builder()
  unread = b.add_texture(_rgba(3))
  sky = b.add_texture(np.random.default_rng(4).uniform(0.0, 2.0, (8, 16, 3)).astype(np.float32), colorspace="lin_rec709")
  b.add_environment(EnvironmentLight(texture=sky))
  _put(b, mesh, _white())
  gpu = rw.upload(b.build(), DEVICE)
  assert gpu.texture_slots(unread) == () and gpu.texture_slots(sky) == ()
  assert len(gpu.textures) == 1  # the reserved white texture only


def test_a_texture_shared_by_materials_has_one_rgb_slot() -> None:
  b, mesh = _builder()
  tex = b.add_texture(_rgba(5))
  m0 = _put(b, mesh, _white(name="a").with_texture(Slot.BASE_COLOR, TextureRef(tex)))
  m1 = _put(b, mesh, Material(base_color=(0.5, 0.5, 0.5), name="b").with_texture(Slot.BASE_COLOR, TextureRef(tex)))
  gpu = rw.upload(b.build(), DEVICE)
  assert _role(gpu, m0, TexRole.RGB) == _role(gpu, m1, TexRole.RGB) > 0
  assert gpu.texture_slots(tex) == (_role(gpu, m0, TexRole.RGB),)


def test_color_and_its_own_opacity_list_both_slots() -> None:
  """A blended texture's color and its alpha as opacity: two slots (the color one weighted by its
  own alpha)."""
  b, mesh = _builder()
  tex = b.add_texture(_rgba(6))
  mat = _put(
    b,
    mesh,
    _white(ext=RaywarpExt(alpha_mode=AlphaMode.BLEND))
    .with_texture(Slot.BASE_COLOR, TextureRef(tex))
    .with_texture(Slot.GEOMETRY_OPACITY, TextureRef(tex, channel=3)),
  )
  gpu = rw.upload(b.build(), DEVICE)
  rgb, opacity = _role(gpu, mat, TexRole.RGB), _role(gpu, mat, TexRole.OPACITY)
  assert rgb > 0 and opacity > 0 and rgb != opacity
  assert gpu.texture_slots(tex) == tuple(sorted((rgb, opacity)))


def test_a_coverage_source_lists_the_color_slot_it_weights() -> None:
  """An opacity texture weighting another texture's color mips (coverage) lists that color slot
  besides its own opacity slot; the color texture lists only the color slot."""
  b, mesh = _builder()
  color, alpha = b.add_texture(_rgba(7)), b.add_texture(_rgba(8), colorspace=ColorSpace.DATA)
  mat = _put(
    b,
    mesh,
    _white(ext=RaywarpExt(alpha_mode=AlphaMode.BLEND))
    .with_texture(Slot.BASE_COLOR, TextureRef(color))
    .with_texture(Slot.GEOMETRY_OPACITY, TextureRef(alpha, channel=0)),
  )
  gpu = rw.upload(b.build(), DEVICE)
  rgb, opacity = _role(gpu, mat, TexRole.RGB), _role(gpu, mat, TexRole.OPACITY)
  assert gpu.texture_slots(color) == (rgb,)
  assert gpu.texture_slots(alpha) == tuple(sorted((rgb, opacity)))


def test_packed_orm_is_a_slot_of_each_source() -> None:
  b, mesh = _builder()
  ao, rough, metal = (b.add_texture(_rgba(9 + k), colorspace=ColorSpace.DATA) for k in range(3))
  mat = _put(
    b,
    mesh,
    _white()
    .with_texture(Slot.OCCLUSION, TextureRef(ao, channel=0))
    .with_texture(Slot.SPECULAR_ROUGHNESS, TextureRef(rough, channel=1))
    .with_texture(Slot.BASE_METALNESS, TextureRef(metal, channel=2)),
  )
  gpu = rw.upload(b.build(), DEVICE)
  orm = _role(gpu, mat, TexRole.ORM)
  assert orm > 0
  assert gpu.texture_slots(ao) == gpu.texture_slots(rough) == gpu.texture_slots(metal) == (orm,)


def test_data_and_linear_textures_of_one_image_share_their_source() -> None:
  """DATA and LIN_REC709 textures of one image are stored alike (one source): each lists the slot
  its request named, here the same one."""
  b, mesh = _builder()
  image = b.add_image(_rgba(12))
  data = b.add_texture(image, colorspace=ColorSpace.DATA)
  linear = b.add_texture(image, colorspace=ColorSpace.LIN_REC709)
  assert data != linear
  m0 = _put(b, mesh, _white(name="data").with_texture(Slot.SPECULAR_ROUGHNESS, TextureRef(data, channel=0)))
  m1 = _put(b, mesh, _white(name="linear").with_texture(Slot.SPECULAR_ROUGHNESS, TextureRef(linear, channel=0)))
  gpu = rw.upload(b.build(), DEVICE)
  orm = _role(gpu, m0, TexRole.ORM)
  assert orm > 0 and _role(gpu, m1, TexRole.ORM) == orm
  assert gpu.texture_slots(data) == gpu.texture_slots(linear) == (orm,)


def test_equal_texels_of_other_textures_keep_their_own_slots() -> None:
  """Two textures of one image with other wrap modes are two slots (equal texels may share one
  GPU texture): each lists its own."""
  b, mesh = _builder()
  image = b.add_image(_rgba(13))
  repeat = b.add_texture(image)
  clamp = b.add_texture(image, wrap=(Wrap.CLAMP, Wrap.CLAMP))
  m0 = _put(b, mesh, _white(name="repeat").with_texture(Slot.BASE_COLOR, TextureRef(repeat)))
  m1 = _put(b, mesh, _white(name="clamp").with_texture(Slot.BASE_COLOR, TextureRef(clamp)))
  gpu = rw.upload(b.build(), DEVICE)
  rgb0, rgb1 = _role(gpu, m0, TexRole.RGB), _role(gpu, m1, TexRole.RGB)
  assert 0 < rgb0 != rgb1 > 0
  assert gpu.texture_slots(repeat) == (rgb0,) and gpu.texture_slots(clamp) == (rgb1,)


def test_a_light_texture_lists_the_light_slot() -> None:
  b, mesh = _builder()
  tex = b.add_texture(_rgba(14))
  _put(b, mesh, _white())
  b.add_light(rw.Light(kind=rw.scene.LightKind.RECT, intensity=10.0, width=0.5, height=0.5, texture=tex))
  gpu = rw.upload(b.build(), DEVICE)
  assert gpu.light_tex_id is not None
  light_slot = int(gpu.light_tex_id[0])
  assert light_slot > 0 and gpu.texture_slots(tex) == (light_slot,)


@pytest.mark.parametrize("storage", ["default", "exact"])
def test_slots_match_the_material_tables_cold_and_warm(storage: str) -> None:
  """Every role's slot is among its source's, the same on a cold upload and on a warm one read
  from the texture cache, block-compressed (CUDA, `"auto"` on power-of-two textures from 128) or
  not."""
  b, mesh = _builder()
  color, rough = b.add_texture(_rgba(15, 128)), b.add_texture(_rgba(16, 128), colorspace=ColorSpace.DATA)
  mat = _put(
    b,
    mesh,
    _white()
    .with_texture(Slot.BASE_COLOR, TextureRef(color))
    .with_texture(Slot.SPECULAR_ROUGHNESS, TextureRef(rough, channel=0)),
  )
  host = b.build()
  options = rw.SceneOptions() if storage == "default" else rw.SceneOptions(textures=EXACT_STORAGE)
  cold, warm = (rw.upload(host, DEVICE, options=options) for _ in range(2))
  for gpu in (cold, warm):
    assert gpu.texture_slots(color) == (_role(gpu, mat, TexRole.RGB),)
    assert gpu.texture_slots(rough) == (_role(gpu, mat, TexRole.ORM),)
  assert [cold.texture_slots(t) for t in (color, rough)] == [warm.texture_slots(t) for t in (color, rough)]


def test_slots_do_not_follow_later_bindings() -> None:
  """The slots describe the upload: appending or replacing slots through a dynamic texture bank
  leaves them as they were."""
  b, mesh = _builder()
  tex = b.add_texture(_rgba(17))
  mat = _put(b, mesh, _white().with_texture(Slot.BASE_COLOR, TextureRef(tex)))
  gpu = rw.upload(b.build(), DEVICE)
  before = gpu.texture_slots(tex)
  bank = rw.DynamicTextureBank(gpu)
  bank.add("appended", 4, 4)
  bank.add("replaced", 4, 4, slot=_role(gpu, mat, TexRole.RGB))
  assert gpu.texture_slots(tex) == before
