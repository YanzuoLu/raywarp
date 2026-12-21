"""Coverage-weighted mips of runtime textures (`DynamicTexture(weighted=True)`)."""

from __future__ import annotations

from typing import Final

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import TexRole
from raywarp.core.pipeline.textures.dynamic import DynamicTexture, DynamicTextureBank
from raywarp.core.pipeline.textures.formats import EXACT_STORAGE, level_shapes
from raywarp.scene.model.material import Material, RaywarpExt
from raywarp.scene.model.types import AlphaMode, InstanceKind, Slot, TextureRef

DEVICE: Final = wp.get_device()
QUAD: Final = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
QUAD_TRIS: Final = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
QUAD_UV: Final = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)


@wp.kernel
def _texel_centers(tex: wp.Texture2D, lod: float, out: wp.array2d[wp.vec4]) -> None:
  """`tex` read at the centre of every texel of the mip level of `out`'s shape."""
  y, x = wp.tid()
  u = (wp.float32(x) + 0.5) / wp.float32(out.shape[1])
  v = (wp.float32(y) + 0.5) / wp.float32(out.shape[0])
  out[y, x] = wp.texture_sample(tex, wp.vec2(u, v), dtype=wp.vec4, lod=lod)


def _levels(texture: wp.Texture2D, width: int, height: int, count: int) -> list[np.ndarray]:
  out = []
  for lv, (w, h, _) in enumerate(level_shapes(width, height)[:count]):
    res = wp.zeros((h, w), dtype=wp.vec4, device=DEVICE)
    wp.launch(_texel_centers, dim=(h, w), inputs=[texture, float(lv)], outputs=[res], device=DEVICE)
    out.append(res.numpy().astype(np.float64))
  return out


def _area_weights(m: int, n: int) -> np.ndarray:
  """(n, m) weights of each of n output texels over the m source texels it covers (rows sum 1)."""
  lo = np.arange(n)[:, None] * m / n
  k = np.arange(m)[None, :]
  return np.clip(np.minimum(lo + m / n, k + 1) - np.maximum(lo, k), 0.0, None) * n / m


def _mean(x: np.ndarray, w: int, h: int) -> np.ndarray:
  """The float64 area mean of (H, W, ...) `x` on (h, w) texels."""
  x = np.tensordot(_area_weights(x.shape[0], h), x, axes=1)
  return np.moveaxis(np.tensordot(_area_weights(x.shape[1], w), np.moveaxis(x, 1, 0), axes=1), 0, 1)


def _weighted_levels(linear: np.ndarray, coverage: np.ndarray) -> list[np.ndarray]:
  """Float64 reference levels: each level's color sum(rgb x w) / sum(w) over the area it covers of
  the level above (the plain mean where sum(w) = 0), its alpha and weights plain means."""
  levels, weight = [linear], coverage
  for w, h, _ in level_shapes(linear.shape[1], linear.shape[0])[1:]:
    up = levels[-1]
    plain = _mean(up, w, h)
    covered = _mean(up[..., :3] * weight[..., None], w, h)
    weight = _mean(weight, w, h)
    rgb = np.where(weight[..., None] > 0.0, covered / np.where(weight > 0.0, weight, 1.0)[..., None], plain[..., :3])
    levels.append(np.concatenate([rgb, plain[..., 3:]], axis=-1))
  return levels


def _srgb_decode(c: np.ndarray) -> np.ndarray:
  return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb_encode(x: np.ndarray) -> np.ndarray:
  x = np.clip(x, 0.0, 1.0)
  return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def _assert_stored(tex: DynamicTexture, got: np.ndarray, want: np.ndarray) -> None:
  """`got` equals linear `want` as `tex` stores it: 8-bit within one code, float16 within one
  unit in the last place, float32 within float32 rounding (plus the sampler's 1e-5)."""
  if tex.stored_dtype == "uint8":
    encode = _srgb_encode if tex.srgb else (lambda x: np.clip(x, 0.0, 1.0))
    codes = [np.rint(np.concatenate([encode(x[..., :3]), np.clip(x[..., 3:], 0.0, 1.0)], axis=-1) * 255.0) for x in (got, want)]
    assert np.abs(codes[0] - codes[1]).max() <= 1.0
  elif tex.stored_dtype == "float16":
    want16 = want.astype(np.float16)
    assert np.all(np.abs(got - want16) <= np.spacing(np.abs(want16)).astype(np.float64) + 1e-5 * np.maximum(1.0, np.abs(want)))
  else:
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def _coverage(h: int, w: int, seed: int) -> np.ndarray:
  """Random weights in [0, 1] with a fully uncovered and a fully covered block."""
  c = np.random.default_rng(seed).uniform(0.0, 1.0, (h, w)).astype(np.float32)
  c[: max(1, h // 2), : max(1, w // 2)] = 0.0
  c[h // 2 :, w // 2 :] = 1.0
  return c


@pytest.mark.parametrize("kind", ["srgb_u8", "data_u8", "float16", "float32"])
@pytest.mark.parametrize("shape", [(1, 1), (13, 37), (64, 64), (6, 8)])
def test_weighted_mips_average_color_by_coverage(kind: str, shape: tuple[int, int]) -> None:
  """Every level of two successive updates against the float64 coverage-weighted chain of that
  update's image (another image and coverage per update: nothing kept from the previous one)."""
  h, w = shape
  dtype, srgb = {
    "srgb_u8": ("uint8", True),
    "data_u8": ("uint8", False),
    "float16": ("float16", False),
    "float32": ("float32", False),
  }[kind]
  tex = DynamicTexture(w, h, dtype=dtype, srgb=srgb, mipmaps=True, device=DEVICE, weighted=True)
  handle = tex.tex_handle
  rng = np.random.default_rng(h * w)
  for seed in (1, 2):
    if dtype == "uint8":
      image = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
      unit = image / 255.0
      linear = np.concatenate([_srgb_decode(unit[..., :3]) if srgb else unit[..., :3], unit[..., 3:]], axis=-1)
    else:
      image = rng.uniform(0.0, 4.0, (h, w, 4)).astype(np.dtype(dtype))
      linear = image.astype(np.float64)
    coverage = _coverage(h, w, seed)
    tex.update(wp.array(image, device=DEVICE), coverage=wp.array(coverage, device=DEVICE))
    want = _weighted_levels(linear, coverage.astype(np.float64))
    got = _levels(tex.texture, w, h, tex.num_mip_levels)
    for g, ref in zip(got, want, strict=True):
      _assert_stored(tex, g, ref)
  assert tex.tex_handle == handle


def test_full_coverage_matches_the_unweighted_mips() -> None:
  """Coverage 1 everywhere (an opaque first frame) gives the plain area-mean mips."""
  h, w = 13, 37
  image = np.random.default_rng(3).uniform(0.0, 2.0, (h, w, 4)).astype(np.float32)
  plain = DynamicTexture(w, h, dtype="float32", device=DEVICE)
  weighted = DynamicTexture(w, h, dtype="float32", device=DEVICE, weighted=True)
  plain.update(wp.array(image, device=DEVICE))
  weighted.update(wp.array(image, device=DEVICE), coverage=wp.array(np.ones((h, w), np.float32), device=DEVICE))
  for a, b in zip(
    _levels(plain.texture, w, h, plain.num_mip_levels), _levels(weighted.texture, w, h, weighted.num_mip_levels), strict=True
  ):
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def test_flipped_coverage_follows_the_flipped_rows() -> None:
  """`flip_y` flips the coverage with the texels: the same as passing both pre-flipped."""
  h, w = 6, 8
  image = np.random.default_rng(4).uniform(0.0, 1.0, (h, w, 4)).astype(np.float32)
  coverage = _coverage(h, w, 5)
  a = DynamicTexture(w, h, dtype="float32", device=DEVICE, weighted=True)
  b = DynamicTexture(w, h, dtype="float32", device=DEVICE, weighted=True)
  a.update(wp.array(image, device=DEVICE), coverage=wp.array(coverage, device=DEVICE), flip_y=True)
  b.update(wp.array(image[::-1].copy(), device=DEVICE), coverage=wp.array(coverage[::-1].copy(), device=DEVICE))
  for x, y in zip(_levels(a.texture, w, h, a.num_mip_levels), _levels(b.texture, w, h, b.num_mip_levels), strict=True):
    np.testing.assert_array_equal(x, y)


def test_weighted_runtime_texture_matches_the_uploaded_one() -> None:
  """A blended color texture weighted by its own alpha: the upload's slot and a weighted runtime
  texture updated from the same image (host rows, `flip_y`) and alpha agree on every level."""
  h, w = 16, 24
  image = np.random.default_rng(6).integers(0, 256, (h, w, 4), dtype=np.uint8)
  image[: h // 2, : w // 2, 3] = 0
  b = rw.SceneBuilder()
  mesh = b.add_mesh(QUAD, QUAD_TRIS, uvs=QUAD_UV)
  tex = b.add_texture(image)
  mat = b.add_material(
    Material(base_color=(1.0, 1.0, 1.0), ext=RaywarpExt(alpha_mode=AlphaMode.BLEND))
    .with_texture(Slot.BASE_COLOR, TextureRef(tex))
    .with_texture(Slot.GEOMETRY_OPACITY, TextureRef(tex, channel=3))
  )
  b.add_instance(InstanceKind.MESH, mesh=mesh, material=mat, xform=np.eye(4, dtype=np.float32))
  gpu = rw.upload(b.build(), DEVICE, options=rw.SceneOptions(textures=EXACT_STORAGE))
  slot = int(gpu.tables["material.texture"].numpy()[0, mat, int(TexRole.RGB)])
  assert gpu._texture_recipes[slot][2] is not None  # the upload weighted it
  dyn = DynamicTexture(w, h, dtype="float16", srgb=True, device=DEVICE, weighted=True)
  rgb = image.copy()
  rgb[..., 3] = 255  # the RGB recipe's alpha is the constant 1
  dyn.update(
    wp.array(rgb, device=DEVICE),
    flip_y=True,
    srgb_input=True,
    coverage=wp.array((image[..., 3] / 255.0).astype(np.float32), device=DEVICE),
  )
  static = _levels(gpu.textures[slot], w, h, dyn.num_mip_levels)
  layout = int(gpu.tex_layout.numpy()[slot])
  for lv, got in enumerate(_levels(dyn.texture, w, h, dyn.num_mip_levels)):
    ref = static[lv]
    fields = [(layout >> (3 * k)) & 7 for k in range(4)]
    ref = np.stack([np.ones(ref.shape[:2]) if f == 4 else ref[..., f] for f in fields], axis=-1)
    tol = 2.0 * np.spacing(np.abs(ref).astype(np.float16)).astype(np.float64) + 1e-5
    assert np.all(np.abs(got - ref) <= tol), f"level {lv}: {np.abs(got - ref).max()}"


def test_the_weighting_flag_and_the_coverage_argument_must_agree() -> None:
  h, w = 4, 4
  image = wp.array(np.zeros((h, w, 4), np.float32), device=DEVICE)
  ones = wp.array(np.ones((h, w), np.float32), device=DEVICE)
  with pytest.raises(ValueError, match="needs mipmaps"):
    DynamicTexture(w, h, dtype="float32", mipmaps=False, device=DEVICE, weighted=True)
  weighted = DynamicTexture(w, h, dtype="float32", device=DEVICE, weighted=True)
  plain = DynamicTexture(w, h, dtype="float32", device=DEVICE)
  assert weighted.weighted and not plain.weighted and plain._weights == []
  with pytest.raises(ValueError, match="needs coverage"):
    weighted.update(image)
  with pytest.raises(ValueError, match="need a weighted"):
    plain.update(image, coverage=ones)
  for bad in (
    wp.array(np.ones((h, w + 1), np.float32), device=DEVICE),
    wp.array(np.ones((h, w), np.float16), device=DEVICE),
    wp.array(np.ones((h, w, 1), np.float32), device=DEVICE),
  ):
    with pytest.raises(ValueError, match="coverage must be float32"):
      weighted.update(image, coverage=bad)
  bank = DynamicTextureBank()
  bank.register("w", weighted)
  bank.update("w", image, coverage=ones)  # the bank passes the weights through
  with pytest.raises(ValueError, match="needs coverage"):
    bank.update("w", image)
