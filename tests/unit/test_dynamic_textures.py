"""CPU unit and render tests for runtime GPU-tensor textures (`DynamicTexture`)."""

from __future__ import annotations

import ctypes
import gc
from collections.abc import Callable
from types import SimpleNamespace
from typing import Final

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import TexRole
from raywarp.core.pipeline.textures import dynamic
from raywarp.core.pipeline.textures import uploader as tex_uploader
from raywarp.core.pipeline.textures.dynamic import DynamicTexture, DynamicTextureBank
from raywarp.core.pipeline.textures.formats import level_shapes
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


DEVICE: Final = wp.get_device()
CUDA: Final = pytest.mark.skipif(not DEVICE.is_cuda, reason="the texture unit's sRGB decode needs CUDA")
WRAP: Final = (wp.TextureAddressMode.WRAP, wp.TextureAddressMode.WRAP)
# (texture dtype, sRGB color, source dtype) of each kind of dynamic texture.
KINDS: Final = {
  "srgb_u8": ("uint8", True, np.uint8),
  "data_u8": ("uint8", False, np.uint8),
  "float16": ("float16", False, np.float16),
  "float32": ("float32", False, np.float32),
}


@wp.kernel
def _texel_centers(tex: wp.Texture2D, lod: float, out: wp.array2d[wp.vec4]) -> None:
  """`tex` read at the centre of every texel of the mip level of `out`'s shape."""
  y, x = wp.tid()
  u = (wp.float32(x) + 0.5) / wp.float32(out.shape[1])
  v = (wp.float32(y) + 0.5) / wp.float32(out.shape[0])
  out[y, x] = wp.texture_sample(tex, wp.vec2(u, v), dtype=wp.vec4, lod=lod)


def _srgb_decode(c: np.ndarray) -> np.ndarray:
  x = np.clip(c, 0.0, 1.0)
  return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb_encode(x: np.ndarray) -> np.ndarray:
  x = np.clip(x, 0.0, 1.0)
  return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def _area_mean(x: np.ndarray, w: int, h: int) -> np.ndarray:
  """A float64 (H, W, 4) level on (h, w) texels, each the mean of the source extent it covers."""
  for axis, n in ((0, h), (1, w)):
    m = x.shape[axis]
    lo = np.arange(n)[:, None] * m / n
    k = np.arange(m)[None, :]
    weights = np.clip(np.minimum(lo + m / n, k + 1) - np.maximum(lo, k), 0.0, None) * n / m
    x = np.moveaxis(np.tensordot(weights, np.moveaxis(x, axis, 0), axes=1), 0, axis)
  return x


def _linear_levels(tex: DynamicTexture, image: np.ndarray) -> list[np.ndarray]:
  """The linear float64 RGBA levels of `tex` after an update from (H, W, 4) `image`: 8-bit color
  decoded, then every mip level the area mean of the one above."""
  if image.dtype == np.uint8:
    unit = image / 255.0
    rgb = _srgb_decode(unit[..., :3]) if tex.srgb else unit[..., :3]
    levels = [np.concatenate([rgb, unit[..., 3:]], axis=-1)]
  else:
    levels = [image.astype(np.float64)]
  for w, h, _ in level_shapes(tex.width, tex.height)[1 : tex.num_mip_levels]:
    levels.append(_area_mean(levels[-1], w, h))
  return levels


def _sample_levels(tex: DynamicTexture) -> list[np.ndarray]:
  """Every mip level of `tex` read at its texel centres."""
  shapes = level_shapes(tex.width, tex.height)[: tex.num_mip_levels]
  out = []
  for lv, (w, h, _) in enumerate(shapes):
    res = wp.zeros((h, w), dtype=wp.vec4, device=tex.device)
    wp.launch(_texel_centers, dim=(h, w), inputs=[tex.texture, float(lv)], outputs=[res], device=tex.device)
    out.append(res.numpy().astype(np.float64))
  return out


def _assert_stored(tex: DynamicTexture, got: np.ndarray, want: np.ndarray) -> None:
  """`got` (read) equals linear `want` once stored as `tex` stores it: 8-bit codes within one
  code (sRGB-encoded color for an sRGB texture), float16 within one unit in the last place,
  float32 within float32 rounding, each plus the bilinear filter's error at a texel centre
  (1e-5 relative: the CPU sampler finds the centre in float32 on any side length)."""
  if tex.stored_dtype == "uint8":
    encode = _srgb_encode if tex.srgb else (lambda x: np.clip(x, 0.0, 1.0))
    want_codes = np.rint(np.concatenate([encode(want[..., :3]), np.clip(want[..., 3:], 0.0, 1.0)], axis=-1) * 255.0)
    got_codes = np.rint(np.concatenate([encode(got[..., :3]), got[..., 3:]], axis=-1) * 255.0)
    assert np.abs(got_codes - want_codes).max() <= 1.0
  elif tex.stored_dtype == "float16":
    want16 = np.clip(want, -65504.0, 65504.0).astype(np.float16)
    filter_error = 1e-5 * np.maximum(1.0, np.abs(want))
    assert np.all(np.abs(got - want16) <= np.spacing(np.abs(want16)).astype(np.float64) + filter_error)
  else:
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mipmaps", [True, False])
@pytest.mark.parametrize("shape", [(1, 1), (13, 37), (64, 64)])
@pytest.mark.parametrize("kind", list(KINDS))
def test_dynamic_texture_reads_each_frame_and_its_linear_mips(kind: str, shape: tuple[int, int], mipmaps: bool) -> None:
  """Every level of a dynamic texture reads its last update's image, filtered in linear values
  (area means on odd sides) and stored as the texture stores it, through in-order, repeated and
  reversed updates on one texture handle (8-bit sRGB color is decoded by the texture unit on
  CUDA, stored as linear float16 elsewhere)."""
  dtype, srgb, source = KINDS[kind]
  h, w = shape
  rng = np.random.default_rng(5)
  if source == np.uint8:
    frames = [rng.integers(0, 256, (h, w, 4), dtype=np.uint8) for _ in range(3)]
  else:
    frames = [rng.uniform(0.0, 4.0, (h, w, 4)).astype(source) for _ in range(3)]
  tex = DynamicTexture(w, h, dtype=dtype, srgb=srgb, mipmaps=mipmaps, device=DEVICE)
  assert tex.texture.device == DEVICE
  assert tex.num_mip_levels == (len(level_shapes(w, h)) if mipmaps else 1)
  handle, mips = tex.tex_handle, tex.mip_handles
  for i in (0, 1, 2, 2, 1, 0):
    tex.update(wp.array(frames[i], device=DEVICE))
    for got, want in zip(_sample_levels(tex), _linear_levels(tex, frames[i]), strict=True):
      _assert_stored(tex, got, want)
    assert tex.tex_handle == handle and tex.mip_handles == mips


class _FakeCudaDriver:
  """The CUDA driver calls of an 8-bit sRGB `MipTexture2D`, recorded without a GPU."""

  def __init__(self) -> None:
    self.calls: list[str] = []

  def _out(self, name: str, out_ptr: object, value: int) -> int:
    self.calls.append(name)
    out_ptr._obj.value = value  # type: ignore[attr-defined]  # ctypes.byref of the handle
    return 0

  def cuMipmappedArrayCreate(self, out_ptr: object, _desc: object, _nlevel: int) -> int:
    return self._out("cuMipmappedArrayCreate", out_ptr, 0x1000)

  def cuArray3DCreate_v2(self, out_ptr: object, _desc: object) -> int:
    return self._out("cuArray3DCreate_v2", out_ptr, 0x1000)

  def cuMipmappedArrayGetLevel(self, out_ptr: object, _arr: object, level: int) -> int:
    return self._out("cuMipmappedArrayGetLevel", out_ptr, 0x2000 + level)

  def cuMemcpy2DAsync_v2(self, _cp: object, _stream: object) -> int:
    self.calls.append("cuMemcpy2DAsync_v2")
    return 0

  def cuTexObjectCreate(self, out_ptr: object, _res: object, _tex: object, _view: object) -> int:
    return self._out("cuTexObjectCreate", out_ptr, 0x9000)

  def cuTexObjectDestroy(self, _handle: object) -> int:
    self.calls.append("cuTexObjectDestroy")
    return 0

  def cuMipmappedArrayDestroy(self, _handle: object) -> int:
    self.calls.append("cuMipmappedArrayDestroy")
    return 0

  def cuArrayDestroy(self, _handle: object) -> int:
    self.calls.append("cuArrayDestroy")
    return 0


class _Guard:
  """A device's `context_guard`, counting its entries."""

  def __init__(self) -> None:
    self.entered = 0

  def __enter__(self) -> None:
    self.entered += 1

  def __exit__(self, *_: object) -> None:
    return None


@pytest.mark.parametrize(("width", "height", "arrays"), [(5, 3, (0x3000, 0x3001, 0x3002)), (1, 1, (0x1000,))])
def test_cuda_srgb8_dynamic_texture_has_warps_texture_fields(
  monkeypatch: pytest.MonkeyPatch, width: int, height: int, arrays: tuple[int, ...]
) -> None:
  """The 8-bit sRGB texture a CUDA `DynamicTexture` allocates (made through the CUDA driver, not
  Warp's constructor) has every field Warp's constructor sets, the public `device` included: the
  dynamic texture finds its level arrays through them, and its destructor releases them through
  Warp in that device's context."""
  driver = _FakeCudaDriver()
  guard = _Guard()
  device = SimpleNamespace(is_cuda=True, context=ctypes.c_void_p(0x77), context_guard=guard)
  released: list[str] = []
  core = SimpleNamespace(
    wp_texture_get_mip_level_array_device=lambda _ctx, _arr, level: 0x3000 + level,
    wp_texture_object_destroy_device=lambda _ctx, _handle: released.append("tex"),
    wp_texture_destroy_device=lambda _ctx, _handle, _mipmapped: released.append("array"),
  )
  monkeypatch.setattr(tex_uploader, "_driver", lambda: driver)
  monkeypatch.setattr(tex_uploader, "warp_runtime", lambda **_: SimpleNamespace(core=core))
  monkeypatch.setattr(tex_uploader, "stream_handle", lambda _stream: 0)
  monkeypatch.setattr(wp, "get_stream", lambda _device: None)
  monkeypatch.setattr(dynamic, "warp_runtime", lambda **_: SimpleNamespace(core=core))
  tex = dynamic._allocate_texture(width, height, stored="uint8", srgb8=True, mipmaps=True, address=WRAP, device=device)  # type: ignore[arg-type]  # a fake CUDA device
  assert driver.calls.count("cuTexObjectCreate") == 1
  warp_fields = set(vars(wp.Texture2D(np.zeros((2, 2, 4), np.uint8), device="cpu")))
  assert warp_fields <= set(vars(tex)), sorted(warp_fields - set(vars(tex)))
  assert tex.device is device
  assert dynamic._cache_mip_handles(tex) == arrays
  entered = guard.entered
  tex.__del__()
  assert guard.entered == entered + 1
  assert released == ["tex", "array"]


@CUDA
def test_cuda_dynamic_textures_are_freed() -> None:
  """Dropping dynamic textures frees their device memory (texture arrays and staging levels),
  8-bit sRGB ones included: making and dropping them again does not grow the device's use."""

  def cycle() -> None:
    texs = [DynamicTexture(512, 512, dtype=dtype, srgb=srgb, device=DEVICE) for dtype, srgb, _ in KINDS.values()]
    for tex in texs:
      tex.update(wp.zeros((512, 512, 4), dtype=wp.uint8, device=DEVICE))
    del texs, tex
    gc.collect()
    wp.synchronize_device(DEVICE)

  cycle()
  free = DEVICE.free_memory
  for _ in range(4):
    cycle()
  assert free - DEVICE.free_memory < 8 << 20


def _captured_fill(out: wp.array, drop: Callable[[], None]) -> tuple[int, wp.ScopedCapture]:
  """Device memory freed [bytes] by capturing `out.fill_(1)` with `drop()` called during the
  capture, then replaying it (the capture is returned: its graph stays allocated)."""
  wp.synchronize_device(out.device)
  free = out.device.free_memory
  with wp.ScopedCapture(device=out.device) as capture:
    out.fill_(1.0)
    drop()
  wp.capture_launch(capture.graph)
  wp.synchronize_device(out.device)
  assert out.numpy().tolist() == [1.0] * out.shape[0]
  return out.device.free_memory - free, capture


@CUDA
@pytest.mark.skipif(
  tuple(int(x) for x in wp.__version__.split(".")[:2]) < (1, 20),
  reason="Warp defers texture releases during a capture from 1.20",
)
def test_cuda_srgb8_texture_dropped_during_a_capture_is_released_after_it() -> None:
  """An 8-bit sRGB dynamic texture dropped while a CUDA graph is captured (a garbage collection
  in the middle of a frame's recording) leaves the capture valid and is released once it ends."""
  tex = DynamicTexture(2048, 2048, dtype="uint8", srgb=True, device=DEVICE)
  texture = [tex.texture]
  assert isinstance(texture[0], tex_uploader.MipTexture2D) and texture[0]._cu_owned
  del tex
  out = wp.zeros(4, dtype=float, device=DEVICE)
  # A first capture's own allocations, a control capture, then the capture dropping the texture.
  runs = [_captured_fill(out, drop) for drop in (lambda: None, lambda: None, texture.clear)]
  assert runs[2][0] - runs[1][0] >= 16 << 20  # the 2048 x 2048 RGBA8 mip chain: 21 MiB


def _uploaded(textured: bool = True) -> tuple[rw.GpuScene, int, int]:
  """A Scene upload of a textured quad (an untextured one without `textured`): the GPU
  scene, the host texture and the slot its material's base color reads (-1 without textures)."""
  sb = SceneBuilder()
  mesh = sb.add_mesh(
    np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32),
    np.array([[0, 1, 2], [0, 2, 3]], np.int32),
    uvs=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32),
  )
  material = Material(base_color=(1.0, 1.0, 1.0))
  tex = -1
  if textured:
    tex = sb.add_texture(np.random.default_rng(21).integers(0, 256, (8, 8, 4), dtype=np.uint8))
    material = material.with_texture(Slot.BASE_COLOR, TextureRef(tex))
  sb.add_instance(InstanceKind.MESH, mesh=mesh, material=sb.add_material(material), xform=np.eye(4, dtype=np.float32))
  gpu = rw.upload(sb.build(), device="cpu")
  return gpu, tex, int(gpu.tables["material.texture"].numpy()[0, 0, int(TexRole.RGB)])


def _texture_tables(gpu: rw.GpuScene) -> tuple[object, ...]:
  """What binding a texture slot changes: the texture list and its contents, the kernel arrays and
  their values, the texture version."""
  return (
    gpu.textures,
    list(gpu.textures),
    gpu.texture_array,
    gpu.tex_size,
    gpu.tex_size.numpy().tolist(),
    gpu.tex_layout,
    gpu.tex_layout.numpy().tolist(),
    gpu.texture_version,
  )


def test_bank_refuses_the_reserved_slot_of_an_uploaded_scene(monkeypatch: pytest.MonkeyPatch) -> None:
  """Slot 0 of an uploaded Scene is its reserved white texture: `add` refuses it before making a
  texture and `register` before binding one, naming the query to use; the tables, the bank and
  the name are left as they were, and the material's own slot binds."""
  gpu, tex, rgb = _uploaded()
  assert gpu.texture_slots(tex) == (rgb,) and rgb > 0
  bank = DynamicTextureBank(gpu)
  before = _texture_tables(gpu)
  existing = DynamicTexture(8, 8, device="cpu")

  def no_texture(*_: object, **__: object) -> None:
    raise AssertionError("a refused slot made a texture")

  with monkeypatch.context() as m:
    m.setattr(dynamic, "DynamicTexture", no_texture)
    with pytest.raises(ValueError, match=r"slot 0 .*reserved white texture.*texture_slots"):
      bank.add("screen", 8, 8, slot=0)
  with pytest.raises(ValueError, match=r"slot 0 .*reserved white texture.*texture_slots"):
    bank.register("screen", existing, slot=0)
  with pytest.raises(ValueError, match="out of range"):
    bank.register("screen", existing, slot=len(gpu.textures))
  assert _texture_tables(gpu) == before and len(bank) == 0 and "screen" not in bank
  assert bank.add("screen", 8, 8, slot=rgb)[0] == rgb
  assert bank.register("other", existing) == len(before[1])  # appended


def test_bank_appends_to_a_scene_without_textures_and_keeps_its_reserved_slot() -> None:
  gpu, _, rgb = _uploaded(textured=False)
  assert rgb == -1 and len(gpu.textures) == 1 and gpu._texture_slots_by_source == ()
  bank = DynamicTextureBank(gpu)
  with pytest.raises(ValueError, match="reserved white texture"):
    bank.add("screen", 4, 4, slot=0)
  assert bank.add("screen", 4, 4)[0] == 1


def test_unattached_bank_numbers_from_zero() -> None:
  bank: DynamicTextureBank[None] = DynamicTextureBank()
  slot, _ = bank.add("screen", 4, 4, device="cpu")
  assert slot == 0 and bank.register("again", DynamicTexture(4, 4, device="cpu"), slot=0) == 0


def test_bank_binds_texture_zero_of_a_mujoco_model() -> None:
  """A MuJoCo model's texture ids are its own: texture 0 is a real texture, bindable at slot 0
  (no reserved slot, no host texture map)."""
  mujoco = pytest.importorskip("mujoco")
  mjw = pytest.importorskip("mujoco_warp")
  import raywarp.integrations.mujoco as rw_mj  # noqa: PLC0415  # needs MuJoCo

  xml = """<mujoco><asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="1 1 1" rgb2="0 0 0" width="8" height="8"/>
    <material name="grid" texture="grid"/></asset>
    <worldbody><geom type="plane" size="1 1 0.1" material="grid"/></worldbody></mujoco>"""
  mjm = mujoco.MjModel.from_xml_string(xml)
  mjd = mujoco.MjData(mjm)
  with wp.ScopedDevice("cpu"):
    gpu = rw_mj.scene(mjm, mjw.put_model(mjm), mjw.put_data(mjm, mjd))
  assert int(mjm.mat_texid[0, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)]) == 0
  assert gpu.tex_size.numpy()[0].tolist() == [8.0, 8.0]  # MuJoCo texture 0 itself
  with pytest.raises(ValueError, match="uploaded from a Scene"):
    gpu.texture_slots(0)
  slot, dyn = DynamicTextureBank(gpu).add("grid", 8, 8, slot=0)
  assert slot == 0 and gpu.textures[0] is dyn.texture
