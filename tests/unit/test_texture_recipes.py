"""`GpuScene._texture_recipes`: the channel recipe the upload built each texture slot from."""

from __future__ import annotations

from typing import Final

import numpy as np
import warp as wp

import raywarp as rw
from raywarp._base.types import TexRole
from raywarp.core.pipeline.textures.formats import EXACT_STORAGE
from raywarp.core.pipeline.textures.pool import Channel, Coverage
from raywarp.scene.images import colorspace
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model.material import Material, RaywarpExt
from raywarp.scene.model.types import NO_TEXTURE, AlphaMode, InstanceKind, Slot, TextureRef

DEVICE: Final = wp.get_device()
QUAD: Final = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
QUAD_TRIS: Final = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
QUAD_UV: Final = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
ONE: Final = Channel(NO_TEXTURE, 0)


def _rgba(seed: int, h: int = 8, w: int = 8) -> np.ndarray:
  """A non-constant (h, w, 4) uint8 image (constant images fold away at upload)."""
  return np.random.default_rng(seed).integers(0, 256, (h, w, 4), dtype=np.uint8)


def _put(b: rw.SceneBuilder, mesh: int, material: Material) -> int:
  mat = b.add_material(material)
  b.add_instance(InstanceKind.MESH, mesh=mesh, material=mat, xform=np.eye(4, dtype=np.float32))
  return mat


def _role(gpu: rw.GpuScene, material: int, role: TexRole) -> int:
  return int(gpu.tables["material.texture"].numpy()[0, material, int(role)])


@wp.kernel
def _texel_centers(tex: wp.Texture2D, out: wp.array2d[wp.vec4]) -> None:
  """Level 0 of `tex` read at the centre of every texel (`out` has its shape)."""
  y, x = wp.tid()
  u = (wp.float32(x) + 0.5) / wp.float32(out.shape[1])
  v = (wp.float32(y) + 0.5) / wp.float32(out.shape[0])
  out[y, x] = wp.texture_sample(tex, wp.vec2(u, v), dtype=wp.vec4, lod=0.0)


def _read(gpu: rw.GpuScene, slot: int) -> np.ndarray:
  """Texture slot `slot`'s level-0 values as read by a kernel, in the core's row order."""
  w, h = (int(n) for n in gpu.tex_size.numpy()[slot])
  out = wp.zeros((h, w), dtype=wp.vec4, device=DEVICE)
  wp.launch(_texel_centers, dim=(h, w), inputs=[gpu.textures[slot]], outputs=[out], device=DEVICE)
  layout = int(gpu.tex_layout.numpy()[slot])
  stored = out.numpy().astype(np.float64)
  # Every read channel's stored channel (3 bits each; 4: the constant 1).
  fields = [(layout >> (3 * k)) & 7 for k in range(4)]
  return np.stack([np.ones(stored.shape[:2]) if f == 4 else stored[..., f] for f in fields], axis=-1)


def _srgb_decode(c: np.ndarray) -> np.ndarray:
  return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _rebuilt(scene: rw.Scene, key: tuple, images: dict[int, np.ndarray]) -> np.ndarray:
  """A slot's level-0 texels rebuilt on the host from its recipe and the host images of its
  sources: the channels selected, inverted or 1, sRGB color decoded, sources resampled (nearest)
  to the largest one and flipped to the core's row order."""
  recipe, color, _, _, _ = key
  sources = sorted({c.texture for c in recipe if c.texture >= 0})
  h = max(images[t].shape[0] for t in sources)
  w = max(images[t].shape[1] for t in sources)
  out = np.ones((h, w, 4))
  for k, (t, ch, invert) in enumerate(recipe):
    if t < 0:
      continue
    img = images[t] / 255.0
    if color and colorspace.from_code(int(scene.textures.colorspace[t])) == ColorSpace.SRGB_REC709:
      img = np.concatenate([_srgb_decode(img[..., :3]), img[..., 3:]], axis=-1)
    ys = np.arange(h) * img.shape[0] // h
    xs = np.arange(w) * img.shape[1] // w
    c = img[np.ix_(ys, xs)][::-1][..., ch]
    out[..., k] = 1.0 - c if invert else c
  return out


def _scene() -> tuple[rw.Scene, dict[str, int], dict[int, np.ndarray]]:
  """Materials covering the recipe kinds: RGB, its own alpha as opacity with coverage, packed ORM
  of three sources of two sizes, an inverted channel and a normal map."""
  b = rw.SceneBuilder()
  mesh = b.add_mesh(QUAD, QUAD_TRIS, uvs=QUAD_UV)
  images = {}

  def texture(seed: int, h: int = 8, w: int = 8, **kw: object) -> int:
    img = _rgba(seed, h, w)
    t = b.add_texture(img, **kw)
    images[t] = img
    return t

  color, opaque = texture(0), texture(1)
  ao, rough, metal = texture(2, colorspace=ColorSpace.DATA), texture(3, 4, 6, colorspace=ColorSpace.DATA), texture(4)
  normal = texture(5, colorspace=ColorSpace.DATA)
  mats = {
    "blend": _put(
      b,
      mesh,
      Material(base_color=(1.0, 1.0, 1.0), name="blend", ext=RaywarpExt(alpha_mode=AlphaMode.BLEND))
      .with_texture(Slot.BASE_COLOR, TextureRef(color))
      .with_texture(Slot.GEOMETRY_OPACITY, TextureRef(color, channel=3)),
    ),
    "orm": _put(
      b,
      mesh,
      Material(base_color=(1.0, 1.0, 1.0), name="orm")
      .with_texture(Slot.BASE_COLOR, TextureRef(opaque))
      .with_texture(Slot.OCCLUSION, TextureRef(ao, channel=0))
      .with_texture(Slot.SPECULAR_ROUGHNESS, TextureRef(rough, channel=1))
      .with_texture(Slot.BASE_METALNESS, TextureRef(metal, channel=2, scale=(-1.0,) * 4, bias=(1.0,) * 4)),
    ),
    "normal": _put(
      b,
      mesh,
      Material(base_color=(1.0, 1.0, 1.0), name="normal").with_texture(
        Slot.GEOMETRY_NORMAL, TextureRef(normal, scale=(2.0, 2.0, 2.0, 1.0), bias=(-1.0, -1.0, -1.0, 0.0))
      ),
    ),
  }
  return b.build(), mats, images


def test_every_built_slot_has_the_recipe_that_rebuilds_it() -> None:
  """Each slot but the reserved white one has a recipe naming the host textures it reads, and the
  recipe applied to those host images gives the slot's texels."""
  scene, mats, images = _scene()
  gpu = rw.upload(scene, DEVICE, options=rw.SceneOptions(textures=EXACT_STORAGE))
  recipes = gpu._texture_recipes
  assert sorted(recipes) == list(range(1, len(gpu.textures)))
  for slot, key in recipes.items():
    recipe, color, coverage, hdr, normal = key
    assert len(recipe) == 4 and all(isinstance(c, Channel) for c in recipe)
    assert isinstance(color, bool) and isinstance(hdr, bool) and isinstance(normal, bool)
    assert coverage is None or isinstance(coverage, Coverage)
    for t in {c.texture for c in recipe if c.texture >= 0}:
      assert slot in gpu.texture_slots(t)
    np.testing.assert_allclose(_read(gpu, slot), _rebuilt(scene, key, images), atol=2e-3)
  blend_rgb = _role(gpu, mats["blend"], TexRole.RGB)
  assert recipes[blend_rgb][0][3] == ONE and recipes[blend_rgb][1] is True
  assert recipes[blend_rgb][2] is not None and recipes[blend_rgb][2].channel.channel == 3
  orm = _role(gpu, mats["orm"], TexRole.ORM)
  assert [c.texture for c in recipes[orm][0][:3]] == [2, 3, 4] and recipes[orm][1] is False
  assert recipes[_role(gpu, mats["normal"], TexRole.NORMAL)][4] is True


def test_recipes_hold_host_descriptions_and_describe_the_upload() -> None:
  """The recipes are plain values (no texels, pool or scene) and stay those of the upload when a
  dynamic texture bank replaces or appends slots."""
  scene, mats, _ = _scene()
  gpu = rw.upload(scene, DEVICE)
  before = dict(gpu._texture_recipes)

  def plain(x: object) -> bool:
    if isinstance(x, tuple):
      return all(plain(y) for y in x)
    return x is None or type(x) in (int, float, bool)

  assert all(type(slot) is int and plain(key) for slot, key in before.items())
  bank = rw.DynamicTextureBank(gpu)
  bank.add("replaced", 4, 4, slot=_role(gpu, mats["blend"], TexRole.RGB))
  bank.add("appended", 4, 4)
  assert gpu._texture_recipes == before


def test_scenes_without_textures_have_no_recipes() -> None:
  b = rw.SceneBuilder()
  mesh = b.add_mesh(QUAD, QUAD_TRIS, uvs=QUAD_UV)
  _put(b, mesh, Material(base_color=(0.5, 0.5, 0.5)))
  gpu = rw.upload(b.build(), DEVICE)
  assert gpu._texture_recipes == {} and len(gpu.textures) == 1
