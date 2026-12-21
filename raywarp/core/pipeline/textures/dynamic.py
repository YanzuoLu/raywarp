"""Runtime GPU-tensor textures: in-place, CUDA-graph-capturable updates to live `wp.Texture2D`
objects from `wp.array` or zero-copy `torch.Tensor` sources, with GPU linear mipmap generation.

Each `DynamicTexture` allocates its `wp.Texture2D` (and per-mip staging buffers) once, caches each
mip level's `CUarray` handle (or CPU host pointer) once, and updates all mip levels in place via
`cuMemcpy2DAsync` (`wp_texture_copy_device(..., MemoryType.DEVICE, ...)`) without recreating the
texture or changing its `CUtexObject` handle (`_tex_handle`). Repeated `update()` calls perform
zero host synchronisation and zero device allocations, making them safe inside CUDA graph capture.

`DynamicTextureBank` manages the dynamic textures of an upload's scenes (`TextureGroup`) and records
their texture slot indices so static OptiX opacity micromap baking (`trace/omm_sources.py`) excludes
them automatically; lights read its textures through the host texture ids it binds.
"""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, Literal, Protocol, cast, final

import numpy as np
import warp as wp
from warp._src.texture import MemoryType

from raywarp._base.types import TEX_LAYOUT_IDENTITY
from raywarp._warp_compat import warp_runtime
from raywarp.core.pipeline.platform.device import device_caps, host_copy, stream_handle
from raywarp.core.pipeline.textures.formats import level_shapes
from raywarp.core.pipeline.textures.uploader import Address, MipTexture2D, _srgb_object
from raywarp.scene.model.types import TextureId

if TYPE_CHECKING:
  from raywarp._base.dims import AnyDeviceArray
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

type DynamicDtype = Literal["uint8", "float16", "float32"]
type TensorLayout = Literal["auto", "hwc", "chw"]

_WRAP: Final[Address] = (wp.TextureAddressMode.WRAP, wp.TextureAddressMode.WRAP)
_VALID_CHANNELS: Final = frozenset({1, 3, 4})
_VALID_DTYPES: Final = frozenset({"uint8", "float16", "float32"})
_DIM_2D: Final = 2
_DIM_3D: Final = 3

# Warp vector types mapped to their underlying scalar dtype and channel count.
_VEC_SCALAR: Final[dict[object, tuple[type, int]]] = {
  wp.vec3ub: (wp.uint8, 3),
  wp.vec4ub: (wp.uint8, 4),
  wp.vec3h: (wp.float16, 3),
  wp.vec4h: (wp.float16, 4),
  wp.vec3: (wp.float32, 3),
  wp.vec4: (wp.float32, 4),
}


class _TextureRuntime(Protocol):
  """The Warp runtime methods read by `DynamicTexture` (`warp._src.context.runtime`)."""

  core: _TextureCore

  def get_error_string(self) -> str: ...


class _TextureCore(Protocol):
  """The native texture copy / handle functions fenced in `test_warp_private.py`."""

  def wp_texture_get_mip_level_array_device(self, context: object, array_handle: int, level: int) -> int: ...

  def wp_texture_copy_device(
    self,
    context: object,
    width_bytes: int,
    height: int,
    depth: int,
    dst_type: MemoryType,
    dst_handle: int,
    dst_pitch: int,
    dst_height: int,
    src_type: MemoryType,
    src_ptr: int,
    src_pitch: int,
    src_height: int,
    stream: object,
  ) -> bool: ...

  def wp_texture_object_destroy_device(self, context: object, tex_handle: int) -> None: ...


@wp.func
def _srgb_to_linear_scalar(c: wp.float32) -> wp.float32:
  """IEC 61966-2-1 sRGB transfer decode on [0, 1]."""
  x = wp.clamp(c, 0.0, 1.0)
  if x <= 0.04045:
    return x / 12.92
  return wp.pow((x + 0.055) / 1.055, 2.4)


@wp.func
def _linear_to_srgb_scalar(c: wp.float32) -> wp.float32:
  """IEC 61966-2-1 sRGB transfer encode on [0, 1]."""
  x = wp.clamp(c, 0.0, 1.0)
  if x <= 0.0031308:
    return x * 12.92
  return 1.055 * wp.pow(x, 1.0 / 2.4) - 0.055


@wp.func
def _decode_rgba(r: wp.float32, g: wp.float32, b: wp.float32, a: wp.float32, decode_srgb: wp.int32) -> wp.vec4:
  """Optionally sRGB-decodes the RGB channels, keeping alpha linear."""
  if decode_srgb != 0:
    return wp.vec4(_srgb_to_linear_scalar(r), _srgb_to_linear_scalar(g), _srgb_to_linear_scalar(b), a)
  return wp.vec4(r, g, b, a)


@wp.kernel
def _unpack_u8(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  nch: wp.int32,
  row_stride: wp.int32,
  col_stride: wp.int32,
  ch_stride: wp.int32,
  flip_y: wp.int32,
  decode_srgb: wp.int32,
  dst: wp.array2d[wp.vec4],
) -> None:
  """Unpacks a contiguous 1-, 3- or 4-channel uint8 HWC/CHW image into linear float32 RGBA."""
  y, x = wp.tid()
  sy = (height - 1 - y) if flip_y != 0 else y
  base = sy * row_stride + x * col_stride
  inv = wp.float32(1.0 / 255.0)
  c0 = wp.float32(src[base]) * inv
  if nch == 1:
    dst[y, x] = _decode_rgba(c0, c0, c0, 1.0, decode_srgb)
  elif nch == 3:
    c1 = wp.float32(src[base + ch_stride]) * inv
    c2 = wp.float32(src[base + 2 * ch_stride]) * inv
    dst[y, x] = _decode_rgba(c0, c1, c2, 1.0, decode_srgb)
  else:
    c1 = wp.float32(src[base + ch_stride]) * inv
    c2 = wp.float32(src[base + 2 * ch_stride]) * inv
    c3 = wp.float32(src[base + 3 * ch_stride]) * inv
    dst[y, x] = _decode_rgba(c0, c1, c2, c3, decode_srgb)


@wp.kernel
def _unpack_f16(
  src: wp.array1d[wp.float16],
  height: wp.int32,
  nch: wp.int32,
  row_stride: wp.int32,
  col_stride: wp.int32,
  ch_stride: wp.int32,
  flip_y: wp.int32,
  decode_srgb: wp.int32,
  dst: wp.array2d[wp.vec4],
) -> None:
  """Unpacks a contiguous 1-, 3- or 4-channel float16 HWC/CHW image into linear float32 RGBA."""
  y, x = wp.tid()
  sy = (height - 1 - y) if flip_y != 0 else y
  base = sy * row_stride + x * col_stride
  c0 = wp.float32(src[base])
  if nch == 1:
    dst[y, x] = _decode_rgba(c0, c0, c0, 1.0, decode_srgb)
  elif nch == 3:
    c1 = wp.float32(src[base + ch_stride])
    c2 = wp.float32(src[base + 2 * ch_stride])
    dst[y, x] = _decode_rgba(c0, c1, c2, 1.0, decode_srgb)
  else:
    c1 = wp.float32(src[base + ch_stride])
    c2 = wp.float32(src[base + 2 * ch_stride])
    c3 = wp.float32(src[base + 3 * ch_stride])
    dst[y, x] = _decode_rgba(c0, c1, c2, c3, decode_srgb)


@wp.kernel
def _unpack_f32(
  src: wp.array1d[wp.float32],
  height: wp.int32,
  nch: wp.int32,
  row_stride: wp.int32,
  col_stride: wp.int32,
  ch_stride: wp.int32,
  flip_y: wp.int32,
  decode_srgb: wp.int32,
  dst: wp.array2d[wp.vec4],
) -> None:
  """Unpacks a contiguous 1-, 3- or 4-channel float32 HWC/CHW image into linear float32 RGBA."""
  y, x = wp.tid()
  sy = (height - 1 - y) if flip_y != 0 else y
  base = sy * row_stride + x * col_stride
  c0 = src[base]
  if nch == 1:
    dst[y, x] = _decode_rgba(c0, c0, c0, 1.0, decode_srgb)
  elif nch == 3:
    c1 = src[base + ch_stride]
    c2 = src[base + 2 * ch_stride]
    dst[y, x] = _decode_rgba(c0, c1, c2, 1.0, decode_srgb)
  else:
    c1 = src[base + ch_stride]
    c2 = src[base + 2 * ch_stride]
    c3 = src[base + 3 * ch_stride]
    dst[y, x] = _decode_rgba(c0, c1, c2, c3, decode_srgb)


@wp.func
def _axis_taps(i: wp.int32, src_n: wp.int32, dst_n: wp.int32) -> tuple[wp.int32, wp.int32, float, float, float]:
  """The source texels output texel `i` of a halved axis averages along that axis: (first, count,
  three area weights). An unchanged axis copies, an even one averages pairs, an odd one integrates
  the complete source extent over three texels."""
  if src_n == dst_n:
    return i, 1, wp.float32(1.0), wp.float32(0.0), wp.float32(0.0)
  if (src_n & 1) == 0:
    return 2 * i, 2, wp.float32(0.5), wp.float32(0.5), wp.float32(0.0)
  inv = wp.float32(1.0) / wp.float32(src_n)
  return 2 * i, 3, wp.float32(dst_n - i) * inv, wp.float32(dst_n) * inv, wp.float32(i + 1) * inv


@wp.kernel
def _downsample_linear(
  src: wp.array2d[wp.vec4],
  dst: wp.array2d[wp.vec4],
) -> None:
  """Area-weighted 2x box filter in linear float32 space (exact for both even and odd sides)."""
  y, x = wp.tid()
  sh = src.shape[0]
  sw = src.shape[1]
  y0, ny, wy0, wy1, wy2 = _axis_taps(y, sh, dst.shape[0])
  x0, nx, wx0, wx1, wx2 = _axis_taps(x, sw, dst.shape[1])

  acc = wp.vec4(0.0)
  for dy in range(3):
    if dy < ny:
      wy = wy0 if dy == 0 else (wy1 if dy == 1 else wy2)
      ry = wp.min(y0 + dy, sh - 1)
      row = wp.vec4(0.0)
      for dx in range(3):
        if dx < nx:
          wx = wx0 if dx == 0 else (wx1 if dx == 1 else wx2)
          row = row + src[ry, wp.min(x0 + dx, sw - 1)] * wx
      acc = acc + row * wy
  dst[y, x] = acc


@wp.kernel
def _downsample_weighted(
  src: wp.array2d[wp.vec4],
  src_weight: wp.array2d[wp.float32],
  dst: wp.array2d[wp.vec4],
  dst_weight: wp.array2d[wp.float32],
) -> None:
  """`_downsample_linear` with the color channels averaged by coverage weights: sum(rgb x w) /
  sum(w) over the same area weights where the block is covered, the plain mean where it is not;
  alpha and the weights average plainly (`formats.weighted_halve`)."""
  y, x = wp.tid()
  sh = src.shape[0]
  sw = src.shape[1]
  y0, ny, wy0, wy1, wy2 = _axis_taps(y, sh, dst.shape[0])
  x0, nx, wx0, wx1, wx2 = _axis_taps(x, sw, dst.shape[1])

  acc = wp.vec4(0.0)
  covered = wp.vec3(0.0)
  weight = wp.float32(0.0)
  for dy in range(3):
    if dy < ny:
      wy = wy0 if dy == 0 else (wy1 if dy == 1 else wy2)
      ry = wp.min(y0 + dy, sh - 1)
      row = wp.vec4(0.0)
      row_covered = wp.vec3(0.0)
      row_weight = wp.float32(0.0)
      for dx in range(3):
        if dx < nx:
          wx = wx0 if dx == 0 else (wx1 if dx == 1 else wx2)
          rx = wp.min(x0 + dx, sw - 1)
          c = src[ry, rx]
          a = src_weight[ry, rx] * wx
          row = row + c * wx
          row_covered = row_covered + wp.vec3(c[0], c[1], c[2]) * a
          row_weight = row_weight + a
      acc = acc + row * wy
      covered = covered + row_covered * wy
      weight = weight + row_weight * wy
  if weight > 0.0:
    rgb = covered / weight
    acc = wp.vec4(rgb[0], rgb[1], rgb[2], acc[3])
  dst[y, x] = acc
  dst_weight[y, x] = weight


@wp.kernel
def _unpack_weight(
  src: wp.array1d[wp.float32],
  height: wp.int32,
  flip_y: wp.int32,
  dst: wp.array2d[wp.float32],
) -> None:
  """Copies (height, width) float32 coverage weights clamped to [0, 1], rows flipped like the
  texels."""
  y, x = wp.tid()
  sy = (height - 1 - y) if flip_y != 0 else y
  dst[y, x] = wp.clamp(src[sy * dst.shape[1] + x], 0.0, 1.0)


@wp.kernel
def _pack_u8(
  src: wp.array2d[wp.vec4],
  encode_srgb: wp.int32,
  dst: wp.array2d[wp.vec4ub],
) -> None:
  """Packs linear float32 RGBA into 8-bit RGBA (optionally sRGB-encoding RGB)."""
  y, x = wp.tid()
  v = src[y, x]
  r = _linear_to_srgb_scalar(v[0]) if encode_srgb != 0 else wp.clamp(v[0], 0.0, 1.0)
  g = _linear_to_srgb_scalar(v[1]) if encode_srgb != 0 else wp.clamp(v[1], 0.0, 1.0)
  b = _linear_to_srgb_scalar(v[2]) if encode_srgb != 0 else wp.clamp(v[2], 0.0, 1.0)
  a = wp.clamp(v[3], 0.0, 1.0)
  dst[y, x] = wp.vec4ub(
    wp.uint8(wp.rint(r * 255.0)),
    wp.uint8(wp.rint(g * 255.0)),
    wp.uint8(wp.rint(b * 255.0)),
    wp.uint8(wp.rint(a * 255.0)),
  )


@wp.kernel
def _pack_f16(
  src: wp.array2d[wp.vec4],
  dst: wp.array2d[wp.vec4h],
) -> None:
  """Packs linear float32 RGBA into linear float16 RGBA, clamped to finite float16 range."""
  y, x = wp.tid()
  v = src[y, x]
  dst[y, x] = wp.vec4h(
    wp.float16(wp.clamp(v[0], -65504.0, 65504.0)),
    wp.float16(wp.clamp(v[1], -65504.0, 65504.0)),
    wp.float16(wp.clamp(v[2], -65504.0, 65504.0)),
    wp.float16(wp.clamp(v[3], -65504.0, 65504.0)),
  )


def _as_warp_array(source: object, device: wp.Device) -> AnyDeviceArray:
  """Converts a `wp.array` or zero-copy `torch.Tensor` to a contiguous `wp.array` on `device`.

  Raises:
    TypeError: for an unsupported source object.
    ValueError: for a non-contiguous array or a device mismatch.
  """
  if isinstance(source, wp.array):
    arr = source
  elif type(source).__module__.split(".")[0] == "torch":
    arr = wp.from_torch(source)
  else:
    raise TypeError(f"DynamicTexture.update expects a wp.array or torch.Tensor, got {type(source).__name__}")
  if arr.device != device:
    raise ValueError(f"DynamicTexture source is on {arr.device}, expected {device}")
  if not arr.is_contiguous:
    raise ValueError("DynamicTexture source must be contiguous (call .contiguous() before capture/update)")
  return arr


def _coverage_array(coverage: object, *, height: int, width: int, device: wp.Device) -> AnyDeviceArray:
  """The flat float32 view of (height, width) coverage weights (`wp.array` or zero-copy
  `torch.Tensor` on `device`).

  Raises:
    TypeError: for an unsupported source object.
    ValueError: for another dtype or shape, a non-contiguous array or a device mismatch.
  """
  arr = _as_warp_array(coverage, device)
  shape = tuple(int(d) for d in arr.shape)
  if arr.dtype != wp.float32 or shape != (height, width):
    raise ValueError(
      f"DynamicTexture coverage must be float32 of shape ({height}, {width}), got {wp.types.type_repr(arr.dtype)} {shape}"
    )
  return wp.array(ptr=arr.ptr, dtype=wp.float32, shape=(height * width,), device=device, copy=False)


def _source_layout(
  arr: AnyDeviceArray,
  *,
  height: int,
  width: int,
  layout: TensorLayout,
) -> tuple[type, int, int, int, int]:
  """Resolves `(scalar_dtype, nch, row_stride, col_stride, ch_stride)` of a contiguous source array.

  Raises:
    ValueError: for an unsupported dtype, rank, channel count or spatial resolution.
  """
  dtype = arr.dtype
  shape = tuple(int(d) for d in arr.shape)
  if dtype in _VEC_SCALAR:
    if len(shape) != _DIM_2D or shape != (height, width):
      raise ValueError(f"vector texture source must have shape ({height}, {width}), got {shape}")
    scalar, nch = _VEC_SCALAR[dtype]
    return scalar, nch, width * nch, nch, 1

  if dtype not in (wp.uint8, wp.float16, wp.float32):
    raise ValueError(f"DynamicTexture source dtype must be uint8, float16 or float32, got {wp.types.type_repr(dtype)}")
  if len(shape) == _DIM_2D:
    if shape != (height, width):
      raise ValueError(f"2D texture source must have shape ({height}, {width}), got {shape}")
    return dtype, 1, width, 1, 0
  if len(shape) != _DIM_3D:
    raise ValueError(f"DynamicTexture source must be 2D or 3D, got shape {shape}")

  is_hwc = shape[0] == height and shape[1] == width and shape[2] in _VALID_CHANNELS
  is_chw = shape[0] in _VALID_CHANNELS and shape[1] == height and shape[2] == width
  if layout == "hwc" or (layout == "auto" and is_hwc):
    if not is_hwc:
      raise ValueError(f"HWC source must have shape ({height}, {width}, 1|3|4), got {shape}")
    nch = shape[2]
    return dtype, nch, width * nch, nch, 1
  if layout == "chw" or (layout == "auto" and is_chw):
    if not is_chw:
      raise ValueError(f"CHW source must have shape (1|3|4, {height}, {width}), got {shape}")
    nch = shape[0]
    return dtype, nch, width, 1, height * width
  raise ValueError(f"source shape {shape} does not match ({height}, {width}) HWC or CHW with 1, 3 or 4 channels")


def _allocate_texture(
  width: int,
  height: int,
  *,
  stored: DynamicDtype,
  srgb8: bool,
  mipmaps: bool,
  address: Address,
  device: wp.Device,
) -> wp.Texture2D:
  """Allocates the live 4-channel `wp.Texture2D` once (with optional CUDA sRGB8 decode)."""
  shapes = level_shapes(width, height) if mipmaps else [(width, height, 1)]
  if mipmaps and stored == "uint8":
    levels_u8 = [np.zeros((h, w, 4), dtype=np.uint8) for w, h, _ in shapes]
    return MipTexture2D(levels_u8, address=address, device=device, srgb8=srgb8)
  if mipmaps and stored == "float16":
    return MipTexture2D(
      [np.zeros((h, w, 4), dtype=np.float16) for w, h, _ in shapes], address=address, device=device, srgb8=False
    )

  np_dtype = np.uint8 if stored == "uint8" else (np.float16 if stored == "float16" else np.float32)
  base = np.zeros((height, width, 4), dtype=np_dtype)
  linear = wp.TextureFilterMode.LINEAR
  tex = wp.Texture2D(
    base,
    filter_mode=linear,
    address_mode_u=address[0],
    address_mode_v=address[1],
    num_mip_levels=0 if mipmaps else 1,
    mip_filter_mode=linear,
    device=device,
  )
  if srgb8:
    runtime = cast(_TextureRuntime, warp_runtime(init=True))
    addr = (int(address[0]), int(address[1]))
    with device.context_guard:
      handle = _srgb_object(
        int(tex._array_handle),  # noqa: SLF001  # Warp's allocated CUDA array
        mipmapped=tex._is_mipmapped,  # noqa: SLF001
        address=addr,
        nlevel=tex._num_mip_levels,  # noqa: SLF001
      )
      old = int(tex._tex_handle)  # noqa: SLF001
      tex._tex_handle = handle  # noqa: SLF001
      runtime.core.wp_texture_object_destroy_device(device.context, old)
  return tex


def _cache_mip_handles(texture: wp.Texture2D) -> tuple[int, ...]:
  """Caches every mip level's CUDA `CUarray` handle (or CPU host pointer) once."""
  nlevels = texture._num_mip_levels  # noqa: SLF001
  if not texture.device.is_cuda:
    return tuple(texture._mip_host_ptrs[:nlevels])  # noqa: SLF001
  if not texture._is_mipmapped:  # noqa: SLF001
    return (int(texture._array_handle),)  # noqa: SLF001
  runtime = cast(_TextureRuntime, warp_runtime(init=True))
  context = texture.device.context
  array_handle = int(texture._array_handle)  # noqa: SLF001
  handles: list[int] = []
  for level in range(nlevels):
    handle = runtime.core.wp_texture_get_mip_level_array_device(context, array_handle, level)
    if not handle:
      raise RuntimeError(f"Failed to get mip level {level} CUDA array: {runtime.get_error_string()}")
    handles.append(handle)
  return tuple(handles)


@final
class DynamicTexture:
  """A live 4-channel `wp.Texture2D` updated in place from GPU/CPU tensors without changing its
  texture handle.

  Attributes:
    texture: the live `wp.Texture2D` bound in `GpuScene.texture_array` (its handle never changes).
    width, height: base mip dimensions [texels].
    srgb: whether 8-bit inputs are treated as sRGB color (decoded to linear before filtering).
    mipmaps: whether the full mipmap chain is generated on every update.
    stored_dtype: underlying texel storage (`"uint8"`, `"float16"`, `"float32"`).
    layout: texel layout code (`TEX_LAYOUT_IDENTITY`).
    weighted: whether the color channels of the mips are averaged by coverage weights (`update`'s
      `coverage`), as a static texture of an opacity-weighted recipe is.
    device: Warp device owning the texture and staging buffers.
  """

  def __init__(
    self,
    width: int,
    height: int,
    *,
    dtype: DynamicDtype = "uint8",
    srgb: bool = False,
    mipmaps: bool = True,
    address: Address = _WRAP,
    device: wp.Device | str | None = None,
    weighted: bool = False,
  ) -> None:
    """Allocates a dynamic 2D texture and its reusable per-mip staging buffers on `device`
    (`weighted`: also a coverage weight buffer per mip level, read by every `update`).

    Raises:
      ValueError: for non-positive dimensions, an unsupported `dtype`, or `weighted` without
        `mipmaps`.
    """
    if width < 1 or height < 1:
      raise ValueError(f"DynamicTexture dimensions must be >= 1, got ({width}, {height})")
    if dtype not in _VALID_DTYPES:
      raise ValueError(f"DynamicTexture dtype must be one of {sorted(_VALID_DTYPES)}, got {dtype!r}")
    if weighted and not mipmaps:
      raise ValueError("a weighted DynamicTexture weights its mip levels: it needs mipmaps=True")
    dev = wp.get_device(device)
    has_srgb_hw = device_caps(dev).device_textures
    # On devices without hardware sRGB texture decode (CPU), store sRGB color as linear float16.
    stored: DynamicDtype = "float16" if (srgb and dtype == "uint8" and not has_srgb_hw) else dtype
    srgb8 = srgb and stored == "uint8" and has_srgb_hw

    self.device: wp.Device = dev
    self.width: int = width
    self.height: int = height
    self.srgb: bool = srgb
    self.mipmaps: bool = mipmaps
    self.stored_dtype: DynamicDtype = stored
    self._srgb8: bool = srgb8
    self.layout: int = TEX_LAYOUT_IDENTITY
    self.texture: wp.Texture2D = _allocate_texture(
      self.width, self.height, stored=stored, srgb8=srgb8, mipmaps=mipmaps, address=address, device=dev
    )
    self._mip_shapes: tuple[tuple[int, int, int], ...] = tuple(
      (int(s[0]), int(s[1]), int(s[2]))
      for s in self.texture._mip_shapes  # noqa: SLF001
    )
    self._mip_handles: tuple[int, ...] = _cache_mip_handles(self.texture)
    self._linear: list[wp.array[wp.vec4, [int, int]]] = [
      wp.empty((h, w), dtype=wp.vec4, device=dev) for w, h, _ in self._mip_shapes
    ]
    self.weighted: bool = weighted
    self._weights: list[wp.array[wp.float32, [int, int]]] = (
      [wp.empty((h, w), dtype=wp.float32, device=dev) for w, h, _ in self._mip_shapes] if weighted else []
    )
    if stored == "float32":
      self._staging: list[AnyDeviceArray] = list(self._linear)
      self._item_bytes: int = 16
    elif stored == "float16":
      self._staging = [wp.empty((h, w), dtype=wp.vec4h, device=dev) for w, h, _ in self._mip_shapes]
      self._item_bytes = 8
    else:
      self._staging = [wp.empty((h, w), dtype=wp.vec4ub, device=dev) for w, h, _ in self._mip_shapes]
      self._item_bytes = 4

  @property
  def size(self) -> tuple[float, float]:
    """Stored `(width, height)` as floats (`GpuScene.tex_size`)."""
    return (float(self.width), float(self.height))

  @property
  def num_mip_levels(self) -> int:
    """Number of mip levels owned by the texture."""
    return len(self._mip_shapes)

  @property
  def mip_handles(self) -> tuple[int, ...]:
    """Cached per-mip `CUarray` handles (CUDA) or host pointers (CPU)."""
    return self._mip_handles

  @property
  def tex_handle(self) -> int:
    """The immutable underlying texture object handle (`CUtexObject` on CUDA)."""
    return int(self.texture._tex_handle)  # noqa: SLF001

  def update(
    self,
    source: object,
    *,
    layout: TensorLayout = "auto",
    flip_y: bool = False,
    srgb_input: bool | None = None,
    coverage: object | None = None,
  ) -> None:
    """Updates all mip levels of the live texture from `source` (`wp.array` or zero-copy
    `torch.Tensor`).

    Graph-capturable on CUDA: queues only device kernels and `cuMemcpy2DAsync` calls on the
    current Warp stream, performs zero host syncs and zero device allocations, and preserves
    `tex_handle`.

    Args:
      source: contiguous `wp.array` or `torch.Tensor` on `self.device`, shaped `(H, W)`,
        `(H, W, 1|3|4)`, `(1|3|4, H, W)`, or `(H, W)` of `vec3`/`vec4`/`vec3h`/`vec4h`/`vec3ub`/
        `vec4ub`, with scalar dtype `uint8`, `float16`, or `float32`.
      layout: `"auto"`, `"hwc"`, or `"chw"` (disambiguates square 1/3/4-px textures).
      flip_y: vertically flips rows during unpack (use True when feeding top-down image tensors to
        bottom-left UV conventions).
      srgb_input: whether `source`'s RGB channels are sRGB-encoded (default: `self.srgb` for
        uint8 sources, False for float sources).
      coverage: a weighted texture's coverage weights, a contiguous float32 `(H, W)` array on
        `self.device` with `source`'s rows (`flip_y` flips both), clamped to [0, 1]: each mip
        level's color is sum(rgb x coverage) / sum(coverage) over the texels it covers (the plain
        mean where none is covered), its alpha the plain mean. Required for a weighted texture,
        refused otherwise.

    Raises:
      ValueError: for a source or coverage of another shape, dtype or device, or `coverage`
        given to an unweighted texture or missing for a weighted one.
    """
    if (coverage is not None) != self.weighted:
      raise ValueError(
        "a weighted DynamicTexture needs coverage weights"
        if self.weighted
        else "coverage weights need a weighted DynamicTexture (DynamicTexture(..., weighted=True))"
      )
    arr = _as_warp_array(source, self.device)
    scalar, nch, row_stride, col_stride, ch_stride = _source_layout(arr, height=self.height, width=self.width, layout=layout)
    weights = None if coverage is None else _coverage_array(coverage, height=self.height, width=self.width, device=self.device)
    decode = int(self.srgb if scalar is wp.uint8 else False) if srgb_input is None else int(srgb_input)
    flat = wp.array(ptr=arr.ptr, dtype=scalar, shape=(self.height * self.width * nch,), device=self.device, copy=False)
    kernel = _unpack_u8 if scalar is wp.uint8 else (_unpack_f16 if scalar is wp.float16 else _unpack_f32)
    wp.launch(
      kernel,
      dim=(self.height, self.width),
      inputs=[flat, self.height, nch, row_stride, col_stride, ch_stride, int(flip_y), decode],
      outputs=[self._linear[0]],
      device=self.device,
    )
    if weights is not None:
      wp.launch(
        _unpack_weight,
        dim=(self.height, self.width),
        inputs=[weights, self.height, int(flip_y)],
        outputs=[self._weights[0]],
        device=self.device,
      )
    for lv in range(1, len(self._linear)):
      w, h, _ = self._mip_shapes[lv]
      if weights is None:
        wp.launch(
          _downsample_linear,
          dim=(h, w),
          inputs=[self._linear[lv - 1]],
          outputs=[self._linear[lv]],
          device=self.device,
        )
      else:
        wp.launch(
          _downsample_weighted,
          dim=(h, w),
          inputs=[self._linear[lv - 1], self._weights[lv - 1]],
          outputs=[self._linear[lv], self._weights[lv]],
          device=self.device,
        )
    self._pack_and_copy()

  def _pack_and_copy(self) -> None:
    """Packs linear mip buffers into the stored format and copies them into every mip level."""
    encode = int(self._srgb8)
    for lv, (w, h, _) in enumerate(self._mip_shapes):
      if self.stored_dtype == "uint8":
        wp.launch(_pack_u8, dim=(h, w), inputs=[self._linear[lv], encode], outputs=[self._staging[lv]], device=self.device)
      elif self.stored_dtype == "float16":
        wp.launch(_pack_f16, dim=(h, w), inputs=[self._linear[lv]], outputs=[self._staging[lv]], device=self.device)
    if self.device.is_cuda:
      runtime = cast(_TextureRuntime, warp_runtime(init=True))
      core, context = runtime.core, self.device.context
      stream = stream_handle(wp.get_stream(self.device))
      for lv, (w, h, d) in enumerate(self._mip_shapes):
        src_ptr = self._staging[lv].ptr
        if src_ptr is None:
          raise RuntimeError(f"DynamicTexture staging buffer {lv} has null pointer")
        width_bytes = w * self._item_bytes
        ok = core.wp_texture_copy_device(
          context,
          width_bytes,
          h,
          d,
          MemoryType.ARRAY,
          self._mip_handles[lv],
          0,
          0,
          MemoryType.DEVICE,
          int(src_ptr),
          width_bytes,
          h,
          stream,
        )
        if not ok:
          raise RuntimeError(f"DynamicTexture copy failed for mip level {lv}: {runtime.get_error_string()}")
    else:
      for lv, (w, h, _) in enumerate(self._mip_shapes):
        src_ptr = self._staging[lv].ptr
        if src_ptr is None:
          raise RuntimeError(f"DynamicTexture staging buffer {lv} has null pointer")
        ctypes.memmove(self._mip_handles[lv], int(src_ptr), w * h * self._item_bytes)


@final
class TextureGroup:
  """The GpuScenes of one upload that share their textures: the uploaded scene and the scenes
  derived from it (`Renderer.register_mesh`'s upload again, `Renderer.update_lighting`'s own
  scene). They share one dynamic texture registry (`DynamicTextureBank`: its slots, names and the
  light textures it binds) and one current texture table, which every change publishes to every
  live member (a new table, `texture_version` bumped). Members are held weakly (by `id`).

  Attributes:
    bank: the registry's bank (None: none made yet).
    by_id, by_name: the registry's dynamic textures by slot and the slots by name.
    light_textures: the host texture ids lights read through the registry
      (`DynamicTextureBank.bind_light_texture`) -> their slots.
  """

  def __init__(self) -> None:
    """No member yet."""
    self._scenes: weakref.WeakValueDictionary[int, GpuScene] = weakref.WeakValueDictionary()
    self.bank: DynamicTextureBank | None = None
    self.by_id: dict[int, DynamicTexture] = {}
    self.by_name: dict[str, int] = {}
    self.light_textures: dict[int, int] = {}
    # Tables a publish replaced, kept until the work enqueued before it ended (event; None: CPU).
    self._retired: list[tuple[wp.Event | None, tuple[object, ...]]] = []

  @staticmethod
  def of(scene: GpuScene) -> TextureGroup:
    """The group of `scene` (made with `scene` its first member when it has none)."""
    group = scene.texture_group
    if group is None:
      group = TextureGroup()
      group.attach(scene)
    return group

  def attach(self, scene: GpuScene) -> None:
    """Makes `scene`, holding the group's current texture tables (derived from a member), a
    member: it gets the group's bank and sees every later publish."""
    scene.texture_group = self
    scene.dynamic_textures = self.bank
    self._scenes[id(scene)] = scene

  def scene(self) -> GpuScene:
    """A live member (they hold the same texture tables).

    Raises:
      RuntimeError: when no member is alive.
    """
    for scene in self._scenes.values():
      return scene
    raise RuntimeError("the scenes of this dynamic texture bank were all released")

  def adopt(self, bank: DynamicTextureBank) -> None:
    """Makes `bank` the group's bank on every member."""
    self.bank = bank
    for scene in list(self._scenes.values()):
      scene.dynamic_textures = bank

  def publish(self, slot: int | None, texture: DynamicTexture) -> int:
    """Puts `texture` at `slot` (None: appended) of new texture tables made from the current ones
    and makes them every member's, with the next `texture_version`; returns its slot. The tables
    replaced stay alive until the device's current stream ends the work enqueued so far."""
    scene = self.scene()
    textures = list(scene.textures)
    sizes = host_copy(scene.tex_size).reshape(-1, 2).copy()
    layouts = host_copy(scene.tex_layout).reshape(-1).copy()
    if slot is None:
      slot = len(textures)
      textures.append(texture.texture)
      sizes = np.vstack([sizes, np.array([texture.size], np.float32)])
      layouts = np.concatenate([layouts, np.array([texture.layout], np.int32)])
    else:
      textures[slot] = texture.texture
      sizes[slot], layouts[slot] = texture.size, texture.layout
    dev = scene.device
    old = (scene.textures, scene.texture_array, scene.tex_size, scene.tex_layout, *self.by_id.values())
    tables = (
      textures,
      wp.array(textures, dtype=wp.Texture2D, device=dev),
      wp.array(sizes, dtype=wp.vec2, device=dev),
      wp.array(layouts, dtype=int, device=dev),
    )
    members = list(self._scenes.values())
    version = max(m.texture_version for m in members) + 1
    for m in members:
      m.textures, m.texture_array, m.tex_size, m.tex_layout = tables
      m.texture_version = version
    self._retired = [(e, kept) for e, kept in self._retired if e is not None and not e.is_complete]
    self._retired.append((wp.record_event() if wp.get_device(dev).is_cuda else None, old))
    return slot


@final
class DynamicTextureBank[S]:
  """Collection of `DynamicTexture` slots registered on a `GpuScene`.

  Slots added or replaced through the bank publish new `GpuScene.textures`, `texture_array`,
  `tex_size` and `tex_layout` tables to every scene of the upload (the scene and those derived
  from it: `TextureGroup`; the renderers reading them refresh on their next render; replacing an
  existing slot's texture keeps the same slot id) and record their ids in `texture_ids` so static
  OptiX OMM baking (`trace/omm_sources.py`) skips dynamic opacity textures automatically. A bank
  made again on a scene of the same upload shares the registry. Lights read a bank texture through
  the host texture id `bind_light_texture` returns.
  """

  def __init__(self, scene: GpuScene[S] | None = None) -> None:
    """An empty dynamic texture bank, optionally attached to `scene` (the registry of its upload:
    the slots registered on it stay)."""
    self._group: TextureGroup | None = None
    self._by_id: dict[int, DynamicTexture] = {}
    self._by_name: dict[str, int] = {}
    if scene is not None:
      self._group = TextureGroup.of(scene)
      self._by_id, self._by_name = self._group.by_id, self._group.by_name
      self._group.adopt(self)

  @property
  def _scene(self) -> GpuScene[S] | None:
    """A scene of the bank's upload (None: an unattached bank)."""
    return None if self._group is None else self._group.scene()

  @property
  def texture_ids(self) -> frozenset[int]:
    """Set of `GpuScene` texture slot indices backed by dynamic textures."""
    return frozenset(self._by_id)

  def __len__(self) -> int:
    """Number of registered dynamic textures."""
    return len(self._by_id)

  def __contains__(self, key: str | int) -> bool:
    """Whether `key` (name or slot id) is registered in the bank."""
    return key in self._by_name if isinstance(key, str) else key in self._by_id

  def __getitem__(self, key: str | int) -> DynamicTexture:
    """Looks up a registered `DynamicTexture` by name or slot id."""
    slot = self._by_name[key] if isinstance(key, str) else key
    return self._by_id[slot]

  def slot_of(self, name: str) -> int:
    """The `GpuScene` texture slot index of named dynamic texture `name`."""
    return self._by_name[name]

  def add(  # noqa: PLR0913  # keyword-only texture creation options
    self,
    name: str,
    width: int,
    height: int,
    *,
    dtype: DynamicDtype = "uint8",
    srgb: bool = False,
    mipmaps: bool = True,
    address: Address = _WRAP,
    slot: int | None = None,
    device: wp.Device | str | None = None,
  ) -> tuple[int, DynamicTexture]:
    """Creates a `DynamicTexture`, registers it under `name`, and binds it into the attached
    `GpuScene` (if any) either at an existing `slot` (a texture slot, an index of
    `GpuScene.textures`: `GpuScene.texture_slots` maps a `Scene`'s host textures to theirs) or
    appended as a new texture slot.

    Returns:
      `(slot_id, dynamic_texture)`.

    Raises:
      ValueError: for a duplicate `name`, an out-of-range `slot`, slot 0 of a scene uploaded from a
        `Scene` (its reserved white texture), or an unattached bank without `device`; before
        anything is allocated or bound.
    """
    if name in self._by_name:
      raise ValueError(f"DynamicTextureBank already has a texture named {name!r}")
    self._check_slot(slot)
    scene = self._scene
    dev = wp.get_device(scene.device if device is None and scene is not None else device)
    dyn = DynamicTexture(width, height, dtype=dtype, srgb=srgb, mipmaps=mipmaps, address=address, device=dev)
    assigned = self._bind_slot(dyn, slot)
    self._by_id[assigned] = dyn
    self._by_name[name] = assigned
    return assigned, dyn

  def register(self, name: str, texture: DynamicTexture, *, slot: int | None = None) -> int:
    """Registers an existing `DynamicTexture` under `name` (binding it into the attached scene at
    texture slot `slot`, as `add`).

    Raises:
      ValueError: for a duplicate `name`, an out-of-range `slot` or slot 0 of a scene uploaded from
        a `Scene` (its reserved white texture); before anything is bound.
    """
    if name in self._by_name:
      raise ValueError(f"DynamicTextureBank already has a texture named {name!r}")
    self._check_slot(slot)
    assigned = self._bind_slot(texture, slot)
    self._by_id[assigned] = texture
    self._by_name[name] = assigned
    return assigned

  def replace(self, name: str, texture: DynamicTexture) -> None:
    """Puts `texture` (e.g. of another size) in the slot of registered texture `name`, published as
    `register` does; the slot, its name and a host texture id `bind_light_texture` gave it stay.

    Raises:
      KeyError: for a name not registered.
      ValueError: for a texture of a light texture slot that a light cannot read
        (`bind_light_texture`).
    """
    slot = self._by_name[name]
    if slot in self._group_lights().values():
      _check_light_texture(texture, self._scene)
    self._bind_slot(texture, slot)
    self._by_id[slot] = texture

  def bind_light_texture(self, name: str, *, texture_id: TextureId | None = None) -> TextureId:
    """Lets lights read registered texture `name` (linear RGB, not weighted, on the scene's device:
    a light texture's RGB, its alpha unread) as host texture `texture_id` (`Light.texture`,
    `Renderer.update_lighting`) of a scene uploaded from a `Scene`; returns the id.

    `texture_id`: a host texture of the uploaded `Scene` whose pixels the upload built no light
    slot of, or an id this registry gave; None: the slot's id when it has one, else a new one
    (after the uploaded `Scene`'s textures, one per slot, for lights only). The same id and slot
    bind again as they are; an id keeps its slot (update the texture in place, `replace` it, or
    register another texture for another id). A slot the upload built for other materials cannot
    be a light texture: register a light texture appended (`slot=None`).

    Raises:
      KeyError: for a name not registered.
      ValueError: for an unattached bank, a scene not uploaded from a `Scene`, a texture a light
        cannot read, a slot the upload built for something else than this light texture, an id
        outside the uploaded `Scene`'s textures and this registry's, or an id bound to another
        slot (by the upload or this registry).
    """
    slot = self._by_name[name]
    scene = self._scene
    host = None if scene is None else scene.host_lighting
    if scene is None or host is None:
      raise ValueError("bind_light_texture: a bank of a scene uploaded from a Scene (rw.upload) binds light textures")
    _check_light_texture(self._by_id[slot], scene)
    lights = self._group_lights()
    upload = {s: t for t, s in host.light_textures.items()}
    if slot in scene._texture_recipes and upload.get(slot) is None:  # noqa: SLF001  # an upload slot of another recipe
      raise ValueError(
        f"bind_light_texture: texture slot {slot} ({name!r}) holds another recipe of the upload: register a light "
        "texture appended (slot=None)"
      )
    if texture_id is None:
      own = next((t for t, s in lights.items() if s == slot), upload.get(slot))
      if own is None:
        own = light_texture_ids(host.ntexture, lights)
        lights[own] = slot
      return TextureId(own)
    t = int(texture_id)
    if not 0 <= t < host.ntexture and t not in lights:
      raise ValueError(f"bind_light_texture: texture id {t} is neither a texture of the uploaded Scene nor one this bank gave")
    bound = host.light_textures.get(t, lights.get(t))
    if bound is not None and bound != slot:
      raise ValueError(
        f"bind_light_texture: texture id {t} reads texture slot {bound}: update that slot, or bind {name!r} under a new id"
      )
    if bound is None:
      lights[t] = slot
    return TextureId(t)

  def _group_lights(self) -> dict[int, int]:
    """The registry's light texture ids -> slots (empty for an unattached bank)."""
    return {} if self._group is None else self._group.light_textures

  def _check_slot(self, slot: int | None) -> None:
    """Raises ValueError for an explicit `slot` the attached scene cannot take: one outside its
    textures, or slot 0 of a scene uploaded from a `Scene`, the white texture its upload reserves
    (other sources, e.g. MuJoCo, keep their own texture ids: their 0 can be a texture)."""
    scene = self._scene
    if scene is None or slot is None:
      return
    if not 0 <= slot < len(scene.textures):
      raise ValueError(f"texture slot {slot} out of range for scene with {len(scene.textures)} textures")
    if slot == 0 and scene._texture_slots_by_source is not None:  # noqa: SLF001  # an uploaded Scene's map
      raise ValueError(
        "texture slot 0 of an uploaded Scene is its reserved white texture: bind the slot a material role reads, "
        "gpu.tables['material.texture'][world, material, role], among gpu.texture_slots(texture_id) of the "
        "SceneBuilder texture it was built from (or append with slot=None)"
      )

  def _bind_slot(self, dyn: DynamicTexture, slot: int | None) -> int:
    """Puts `dyn` at `slot` (None: appended) of the upload's texture tables, published to its
    scenes (`TextureGroup.publish`); returns its slot."""
    if self._group is None:
      return len(self._by_id) if slot is None else slot
    scene = self._group.scene()
    if dyn.device != scene.device:
      raise ValueError(f"DynamicTexture is on {dyn.device}, scene is on {scene.device}")
    return self._group.publish(slot, dyn)

  def update(
    self,
    key: str | int,
    source: object,
    *,
    layout: TensorLayout = "auto",
    flip_y: bool = False,
    srgb_input: bool | None = None,
    coverage: object | None = None,
  ) -> None:
    """Updates registered dynamic texture `key` (name or slot id) in place (`coverage`: a weighted
    texture's weights, `DynamicTexture.update`)."""
    self[key].update(source, layout=layout, flip_y=flip_y, srgb_input=srgb_input, coverage=coverage)

  def update_many(
    self,
    sources: Mapping[str | int, object],
    *,
    layout: TensorLayout = "auto",
    flip_y: bool = False,
    srgb_input: bool | None = None,
  ) -> None:
    """Updates multiple dynamic textures in one graph-capturable batch."""
    for key, src in sources.items():
      self[key].update(src, layout=layout, flip_y=flip_y, srgb_input=srgb_input)


def _check_light_texture(texture: DynamicTexture, scene: GpuScene | None) -> None:
  """Raises ValueError for a texture a light cannot read as its RGB (`bind_light_texture`): one
  weighted, sRGB or of another layout than RGBA, or not on the scene's device."""
  if texture.weighted or texture.srgb or texture.layout != TEX_LAYOUT_IDENTITY:
    raise ValueError("a light texture is a linear RGBA DynamicTexture, not weighted (srgb=False, weighted=False)")
  if scene is not None and texture.device != scene.device:
    raise ValueError(f"the light texture is on {texture.device}, the scene on {scene.device}")


def light_texture_ids(ntexture: int, lights: Mapping[int, int]) -> int:
  """The host texture ids lights can name in a scene of `ntexture` uploaded textures whose
  registry bound `lights` (`TextureGroup.light_textures`): the upload's, then the registry's
  own, given in turn from `ntexture` (the next one to give)."""
  return ntexture + sum(t >= ntexture for t in lights)
