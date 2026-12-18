"""Block-compressed GPU textures (BC1, BC4, BC5, BC7) and pure-Python Warp block encoders.

Provides:
- Pure Python NVIDIA Warp kernels (`@wp.kernel`, 1 thread per 4x4 block) for BC1 (RGB,
  8 B/block), BC4 (1-ch, 8 B/block), BC5 (2-ch XY normals, 16 B/block), and BC7 Mode 6 (RGBA,
  16 B/block, 7-bit endpoints + P-bit = 8-bit effective endpoints, 4-bit indices), writing packed
  `uint32` block words directly into a device `wp.array` (zero CPU round-trip on CUDA; also runs
  directly on Warp's CPU device).
- `CompressedTexture2D(wp.Texture2D)`: uploads pre-encoded BC mip chains (host `BcBytes`, device
  `wp.array` BC blocks, or raw uncompressed uint8 levels encoded directly on GPU) into a CUDA block
  mipmapped array (`CU_AD_FORMAT_UNSIGNED_INT32`, 2 channels for 8 B BC1/BC4 or 4 channels for 16 B
  BC5/BC7 at block dimensions `(w // 4, h // 4)`) and binds a `CUtexObject` through
  `CUDA_RESOURCE_VIEW_DESC` (`CU_RES_VIEW_FORMAT_UNSIGNED_BC*` plus `CU_TRSF_SRGB` for sRGB
  BC1/BC7), with exact compressed VRAM accounting via `.compressed_bytes`. Warp's
  `wp.texture_sample` compiles to `tex2DLod<float4>` and hardware-decodes BC1/BC4/BC5/BC7.
"""

from __future__ import annotations

import ctypes
import functools
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, cast, final

import numpy as np
import warp as wp

from raywarp.core.pipeline.platform.device import host_copy, stream_handle
from raywarp.core.pipeline.textures.cache import (
  _BLOCK_BYTES,
  StoredCompression,
  bc_level_shapes,
  compressed_chain_bytes,
)
from raywarp.core.pipeline.textures.cache import (
  BC_FORMATS as BC_FORMATS,
)
from raywarp.core.pipeline.textures.cache import (
  BCFormat as BCFormat,
)
from raywarp.core.pipeline.textures.cache import (
  compressed_level_bytes as compressed_level_bytes,
)
from raywarp.core.pipeline.textures.formats import Level

if TYPE_CHECKING:
  from raywarp.core.pipeline.textures.cache import HostLevel

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "max_unroll": 0})

# Flat 1D uint8 block-compressed mip buffer.
type BcBytes = np.ndarray[[int], np.dtype[np.uint8]]
# Device-resident packed uint32 block buffer: `(by, bx * words_per_block)`.
type BcDeviceBlocks = wp.array[wp.uint32, [int, int]]
# Raw uint8 image input accepted by GPU encoders (host NumPy or device Warp array).
type RawU8Input = (
  np.ndarray[[int, int], np.dtype[np.uint8]]
  | np.ndarray[[int, int, int], np.dtype[np.uint8]]
  | wp.array[wp.uint8, [int, int]]
  | wp.array[wp.uint8, [int, int, int]]
)
# Mip level accepted by `CompressedTexture2D` (host BC bytes, device BC words, or raw uint8).
type BcLevelInput = HostLevel | BcDeviceBlocks | wp.array[wp.uint8, [int, int]] | wp.array[wp.uint8, [int, int, int]]

# CUDA Driver API CUarray_format & CUresourceViewFormat values (cuda.h, CUDA 5.0+).
CU_AD_FORMAT_UNSIGNED_INT32: Final = 0x03
CU_RES_VIEW_FORMAT_UNSIGNED_BC1: Final = 0x19
CU_RES_VIEW_FORMAT_UNSIGNED_BC4: Final = 0x1C
CU_RES_VIEW_FORMAT_UNSIGNED_BC5: Final = 0x1E
CU_RES_VIEW_FORMAT_UNSIGNED_BC7: Final = 0x22

# CUDA Driver API enums for mipmapped texture creation and 2D async copies.
_CU_MEMORYTYPE_HOST: Final = 1
_CU_MEMORYTYPE_DEVICE: Final = 2
_CU_MEMORYTYPE_ARRAY: Final = 3
_CU_RESOURCE_MIPMAPPED_ARRAY: Final = 1
_CU_FILTER_LINEAR: Final = 1
_CU_ADDRESS_CLAMP: Final = 1
_CU_TRSF_NORMALIZED_COORDINATES: Final = 0x02
_CU_TRSF_SRGB: Final = 0x10

# Warp uint8 texture dtype code (`WP_TEXTURE_DTYPE_UINT8`).
_WP_TEXTURE_DTYPE_UINT8: Final = 0

# Uint32 channels per block element for each BC format.
_BLOCK_CHANNELS: Final[dict[BCFormat, int]] = {
  "bc1": 2,
  "bc4": 2,
  "bc5": 4,
  "bc7": 4,
}

# Logical channel count exposed by hardware sampling of each BC format.
_FORMAT_CHANNELS: Final[dict[BCFormat, int]] = {
  "bc1": 4,
  "bc4": 1,
  "bc5": 2,
  "bc7": 4,
}


def cuda_res_view_format(fmt: BCFormat) -> int:
  """CUDA Driver `CUresourceViewFormat` enum for BC format `fmt`."""
  if fmt == "bc1":
    return CU_RES_VIEW_FORMAT_UNSIGNED_BC1
  if fmt == "bc4":
    return CU_RES_VIEW_FORMAT_UNSIGNED_BC4
  if fmt == "bc5":
    return CU_RES_VIEW_FORMAT_UNSIGNED_BC5
  return CU_RES_VIEW_FORMAT_UNSIGNED_BC7


def select_bc_format(
  mode: str,
  *,
  srgb: bool,
  normal: bool,
  nchannels: int,
  opaque_alpha: bool,
) -> StoredCompression:
  """Chooses the block-compressed format for a uint8 texture given `TextureStorage.compression`.

  - `"none"`: uncompressed.
  - Normal maps (`normal=True`): always `"bc5"` (two-channel XY + Z reconstruction).
  - Single-channel data (`nchannels == 1`): `"bc4"` (0.5 B/texel).
  - Two-channel data (`nchannels == 2`): `"bc5"` (1.0 B/texel).
  - `"bc1"`: `"bc1"` for opaque RGB / sRGB (0.5 B/texel), `"bc7"` if alpha varies.
  - `"bc7"`: `"bc7"` (1.0 B/texel).
  - `"auto"`: `"bc1"` for opaque sRGB/RGB when no alpha channel is needed, else `"bc7"`.
  """
  if mode == "none":
    return "none"
  if normal:
    return "bc5"
  if nchannels == 1 and not srgb:
    return "bc4"
  if nchannels == 2 and not srgb:
    return "bc5"
  if mode == "bc1":
    return "bc1" if opaque_alpha else "bc7"
  if mode == "bc7":
    return "bc7"
  # mode == "auto"
  if srgb and opaque_alpha:
    return "bc1"
  return "bc7"


# --- Pure Python Warp GPU block encoders (1 thread per 4x4 block) --------------------------------


@wp.func
def _load_rgb(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  y: wp.int32,
  x: wp.int32,
) -> wp.vec3:
  """Edge-clamped RGB texel load from contiguous `(H, W, nch)` uint8 buffer."""
  cy = wp.min(y, height - 1)
  cx = wp.min(x, width - 1)
  base = (cy * width + cx) * nch
  return wp.vec3(wp.float32(src[base]), wp.float32(src[base + 1]), wp.float32(src[base + 2]))


@wp.func
def _load_rgba(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  y: wp.int32,
  x: wp.int32,
) -> wp.vec4:
  """Edge-clamped RGBA texel load from contiguous `(H, W, >=3)` uint8 buffer (alpha=255 if 3-ch)."""
  cy = wp.min(y, height - 1)
  cx = wp.min(x, width - 1)
  base = (cy * width + cx) * nch
  a = wp.float32(src[base + 3]) if nch >= 4 else wp.float32(255.0)
  return wp.vec4(wp.float32(src[base]), wp.float32(src[base + 1]), wp.float32(src[base + 2]), a)


@wp.func
def _bc4_best_index(v: wp.int32, e0: wp.int32, e1: wp.int32) -> wp.int32:
  """Exact nearest index in `[0, 7]` of the 8-level BC4 palette (`e0 > e1`)."""
  best_i = wp.int32(0)
  best_d = wp.abs(v - e0)
  d = wp.abs(v - e1)
  if d < best_d:
    best_d = d
    best_i = wp.int32(1)
  for k in range(6):
    p = ((6 - k) * e0 + (1 + k) * e1 + 3) // 7
    d = wp.abs(v - p)
    if d < best_d:
      best_d = d
      best_i = 2 + k
  return best_i


@wp.func
def _bc4_block(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  ch: wp.int32,
  by: wp.int32,
  bx: wp.int32,
) -> wp.vec2ui:
  """Encodes one 4x4 single-channel block from channel `ch` into 2 little-endian uint32 BC4
  words."""
  e0 = wp.int32(0)
  e1 = wp.int32(255)
  for dy in range(4):
    cy = wp.min(by * 4 + dy, height - 1)
    row = cy * width
    for dx in range(4):
      cx = wp.min(bx * 4 + dx, width - 1)
      v = wp.int32(src[(row + cx) * nch + ch])
      if v > e0:
        e0 = v
      if v < e1:
        e1 = v
  if e0 == e1:
    return wp.vec2ui(wp.uint32(e0) | (wp.uint32(e1) << wp.uint32(8)), wp.uint32(0))
  bits = wp.uint64(0)
  for dy in range(4):
    cy = wp.min(by * 4 + dy, height - 1)
    row = cy * width
    for dx in range(4):
      cx = wp.min(bx * 4 + dx, width - 1)
      v = wp.int32(src[(row + cx) * nch + ch])
      idx = _bc4_best_index(v, e0, e1)
      shift = wp.uint64((dy * 4 + dx) * 3)
      bits = bits | (wp.uint64(idx) << shift)
  w0 = wp.uint32(e0) | (wp.uint32(e1) << wp.uint32(8)) | (wp.uint32(bits & wp.uint64(0xFFFF)) << wp.uint32(16))
  w1 = wp.uint32((bits >> wp.uint64(16)) & wp.uint64(0xFFFFFFFF))
  return wp.vec2ui(w0, w1)


@wp.kernel
def _encode_bc4_kernel(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  dst: wp.array2d[wp.uint32],
) -> None:
  """Encodes channel 0 of `(height, width, nch)` uint8 into `(by, bx * 2)` uint32 BC4 blocks."""
  by, bx = wp.tid()
  words = _bc4_block(src, height, width, nch, wp.int32(0), by, bx)
  dst[by, bx * 2] = words[0]
  dst[by, bx * 2 + 1] = words[1]


@wp.kernel
def _encode_bc5_kernel(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  dst: wp.array2d[wp.uint32],
) -> None:
  """Encodes channels 0..1 of `(height, width, nch)` uint8 into `(by, bx * 4)` uint32 BC5 blocks."""
  by, bx = wp.tid()
  w01 = _bc4_block(src, height, width, nch, wp.int32(0), by, bx)
  w23 = _bc4_block(src, height, width, nch, wp.int32(1), by, bx)
  base = bx * 4
  dst[by, base] = w01[0]
  dst[by, base + 1] = w01[1]
  dst[by, base + 2] = w23[0]
  dst[by, base + 3] = w23[1]


@wp.func
def _rgb8_to_565_dev(c: wp.vec3) -> wp.uint32:
  """Quantizes float32 RGB in `[0, 255]` to 16-bit RGB565 stored in a uint32."""
  r = wp.uint32(wp.clamp(wp.rint(c[0] * wp.float32(31.0 / 255.0)), 0.0, 31.0))
  g = wp.uint32(wp.clamp(wp.rint(c[1] * wp.float32(63.0 / 255.0)), 0.0, 63.0))
  b = wp.uint32(wp.clamp(wp.rint(c[2] * wp.float32(31.0 / 255.0)), 0.0, 31.0))
  return (r << wp.uint32(11)) | (g << wp.uint32(5)) | b


@wp.func
def _rgb565_to_888_dev(c: wp.uint32) -> wp.vec3:
  """Expands RGB565 uint32 to float32 RGB888 via exact bit replication."""
  r5 = (c >> wp.uint32(11)) & wp.uint32(31)
  g6 = (c >> wp.uint32(5)) & wp.uint32(63)
  b5 = c & wp.uint32(31)
  r = (r5 << wp.uint32(3)) | (r5 >> wp.uint32(2))
  g = (g6 << wp.uint32(2)) | (g6 >> wp.uint32(4))
  b = (b5 << wp.uint32(3)) | (b5 >> wp.uint32(2))
  return wp.vec3(wp.float32(r), wp.float32(g), wp.float32(b))


@wp.func
def _bc1_principal_dir(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  by: wp.int32,
  bx: wp.int32,
  base: wp.vec3,
) -> wp.vec3:
  """Principal color axis of a 4x4 RGB block via exact centered covariance and 3 power steps."""
  sum_d = wp.vec3(0.0, 0.0, 0.0)
  d_min = wp.vec3(0.0, 0.0, 0.0)
  d_max = wp.vec3(0.0, 0.0, 0.0)
  c00 = wp.float32(0.0)
  c01 = wp.float32(0.0)
  c02 = wp.float32(0.0)
  c11 = wp.float32(0.0)
  c12 = wp.float32(0.0)
  c22 = wp.float32(0.0)
  for dy in range(4):
    for dx in range(4):
      d = _load_rgb(src, height, width, nch, by * 4 + dy, bx * 4 + dx) - base
      sum_d = sum_d + d
      d_min = wp.min(d_min, d)
      d_max = wp.max(d_max, d)
      c00 = c00 + d[0] * d[0]
      c01 = c01 + d[0] * d[1]
      c02 = c02 + d[0] * d[2]
      c11 = c11 + d[1] * d[1]
      c12 = c12 + d[1] * d[2]
      c22 = c22 + d[2] * d[2]
  m = sum_d * wp.float32(1.0 / 16.0)
  cov00 = c00 - wp.float32(16.0) * m[0] * m[0]
  cov01 = c01 - wp.float32(16.0) * m[0] * m[1]
  cov02 = c02 - wp.float32(16.0) * m[0] * m[2]
  cov11 = c11 - wp.float32(16.0) * m[1] * m[1]
  cov12 = c12 - wp.float32(16.0) * m[1] * m[2]
  cov22 = c22 - wp.float32(16.0) * m[2] * m[2]
  v = d_max - d_min
  for _ in range(3):
    nv = wp.vec3(
      cov00 * v[0] + cov01 * v[1] + cov02 * v[2],
      cov01 * v[0] + cov11 * v[1] + cov12 * v[2],
      cov02 * v[0] + cov12 * v[1] + cov22 * v[2],
    )
    nrm = wp.length(nv)
    v = nv / nrm if nrm > wp.float32(1.0e-8) else wp.vec3(0.0, 0.0, 0.0)
  return v


@wp.func
def _bc1_best_index(p: wp.vec3, p0: wp.vec3, p1: wp.vec3, p2: wp.vec3, p3: wp.vec3) -> wp.int32:
  """Nearest index in `[0, 3]` for RGB texel `p` against the 4-color BC1 palette."""
  d0 = wp.dot(p - p0, p - p0)
  d1 = wp.dot(p - p1, p - p1)
  d2 = wp.dot(p - p2, p - p2)
  d3 = wp.dot(p - p3, p - p3)
  best_i = wp.int32(0)
  best_d = d0
  if d1 < best_d:
    best_d = d1
    best_i = wp.int32(1)
  if d2 < best_d:
    best_d = d2
    best_i = wp.int32(2)
  if d3 < best_d:
    best_i = wp.int32(3)
  return best_i


@wp.func
def _bc1_refine_endpoints(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  by: wp.int32,
  bx: wp.int32,
  c0: wp.uint32,
  c1: wp.uint32,
) -> wp.vec2ui:
  """One 2x2 least-squares refinement step on BC1 RGB565 endpoints `(c0, c1)` (`c0 >= c1`)."""
  p0 = _rgb565_to_888_dev(c0)
  p1 = _rgb565_to_888_dev(c1)
  p2 = (wp.float32(2.0) * p0 + p1) * wp.float32(1.0 / 3.0)
  p3 = (p0 + wp.float32(2.0) * p1) * wp.float32(1.0 / 3.0)
  aa = wp.float32(0.0)
  ab = wp.float32(0.0)
  bb = wp.float32(0.0)
  ap = wp.vec3(0.0, 0.0, 0.0)
  bp = wp.vec3(0.0, 0.0, 0.0)
  for dy in range(4):
    for dx in range(4):
      p = _load_rgb(src, height, width, nch, by * 4 + dy, bx * 4 + dx)
      idx = _bc1_best_index(p, p0, p1, p2, p3)
      a = wp.float32(1.0)
      if idx == 1:
        a = wp.float32(0.0)
      elif idx == 2:
        a = wp.float32(2.0 / 3.0)
      elif idx == 3:
        a = wp.float32(1.0 / 3.0)
      b = wp.float32(1.0) - a
      aa = aa + a * a
      ab = ab + a * b
      bb = bb + b * b
      ap = ap + a * p
      bp = bp + b * p
  det = aa * bb - ab * ab
  if det <= wp.float32(1.0e-5):
    return wp.vec2ui(c0, c1)
  inv_det = wp.float32(1.0) / det
  new0 = wp.vec3(
    wp.clamp((bb * ap[0] - ab * bp[0]) * inv_det, 0.0, 255.0),
    wp.clamp((bb * ap[1] - ab * bp[1]) * inv_det, 0.0, 255.0),
    wp.clamp((bb * ap[2] - ab * bp[2]) * inv_det, 0.0, 255.0),
  )
  new1 = wp.vec3(
    wp.clamp((aa * bp[0] - ab * ap[0]) * inv_det, 0.0, 255.0),
    wp.clamp((aa * bp[1] - ab * ap[1]) * inv_det, 0.0, 255.0),
    wp.clamp((aa * bp[2] - ab * ap[2]) * inv_det, 0.0, 255.0),
  )
  nc0 = _rgb8_to_565_dev(new0)
  nc1 = _rgb8_to_565_dev(new1)
  if nc0 < nc1:
    return wp.vec2ui(nc1, nc0)
  return wp.vec2ui(nc0, nc1)


@wp.kernel
def _encode_bc1_kernel(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  dst: wp.array2d[wp.uint32],
) -> None:
  """Encodes RGB channels of `(height, width, nch)` uint8 into `(by, bx * 2)` uint32 BC1 blocks."""
  by, bx = wp.tid()
  base = _load_rgb(src, height, width, nch, by * 4, bx * 4)
  v = _bc1_principal_dir(src, height, width, nch, by, bx, base)
  t_min = wp.float32(1.0e30)
  t_max = wp.float32(-1.0e30)
  p_min = base
  p_max = base
  for dy in range(4):
    for dx in range(4):
      p = _load_rgb(src, height, width, nch, by * 4 + dy, bx * 4 + dx)
      t = wp.dot(p - base, v)
      if t > t_max:
        t_max = t
        p_max = p
      if t < t_min:
        t_min = t
        p_min = p
  c0 = _rgb8_to_565_dev(p_max)
  c1 = _rgb8_to_565_dev(p_min)
  if c0 < c1:
    tmp = c0
    c0 = c1
    c1 = tmp
  refined = _bc1_refine_endpoints(src, height, width, nch, by, bx, c0, c1)
  c0 = refined[0]
  c1 = refined[1]
  bits = wp.uint32(0)
  if c0 > c1:
    p0 = _rgb565_to_888_dev(c0)
    p1 = _rgb565_to_888_dev(c1)
    p2 = (wp.float32(2.0) * p0 + p1) * wp.float32(1.0 / 3.0)
    p3 = (p0 + wp.float32(2.0) * p1) * wp.float32(1.0 / 3.0)
    for dy in range(4):
      for dx in range(4):
        p = _load_rgb(src, height, width, nch, by * 4 + dy, bx * 4 + dx)
        idx = _bc1_best_index(p, p0, p1, p2, p3)
        bits = bits | (wp.uint32(idx) << wp.uint32((dy * 4 + dx) * 2))
  dst[by, bx * 2] = c0 | (c1 << wp.uint32(16))
  dst[by, bx * 2 + 1] = bits


@wp.func
def _pack_ep4(ep: wp.vec4i) -> wp.uint32:
  """Packs 4 unsigned 8-bit endpoint channels into one uint32."""
  return (
    wp.uint32(ep[0])
    | (wp.uint32(ep[1]) << wp.uint32(8))
    | (wp.uint32(ep[2]) << wp.uint32(16))
    | (wp.uint32(ep[3]) << wp.uint32(24))
  )


@wp.func
def _unpack_ep4(packed: wp.uint32) -> wp.vec4i:
  """Unpacks 4 unsigned 8-bit endpoint channels from one uint32."""
  return wp.vec4i(
    wp.int32(packed & wp.uint32(0xFF)),
    wp.int32((packed >> wp.uint32(8)) & wp.uint32(0xFF)),
    wp.int32((packed >> wp.uint32(16)) & wp.uint32(0xFF)),
    wp.int32((packed >> wp.uint32(24)) & wp.uint32(0xFF)),
  )


@wp.func
def _quantize_bc7_m6_ep(ep: wp.vec4) -> wp.vec4i:
  """Quantizes float32 RGBA in `[0, 255]` to reconstructed 8-bit BC7 Mode 6 endpoint
  `(q << 1) | p` with shared 1-bit P-bit."""
  tr = wp.int32(wp.clamp(wp.rint(ep[0]), 0.0, 255.0))
  tg = wp.int32(wp.clamp(wp.rint(ep[1]), 0.0, 255.0))
  tb = wp.int32(wp.clamp(wp.rint(ep[2]), 0.0, 255.0))
  ta = wp.int32(wp.clamp(wp.rint(ep[3]), 0.0, 255.0))
  e0r = wp.clamp(tr >> 1, 0, 127) << 1
  e0g = wp.clamp(tg >> 1, 0, 127) << 1
  e0b = wp.clamp(tb >> 1, 0, 127) << 1
  e0a = wp.clamp(ta >> 1, 0, 127) << 1
  err0 = (tr - e0r) * (tr - e0r) + (tg - e0g) * (tg - e0g) + (tb - e0b) * (tb - e0b) + (ta - e0a) * (ta - e0a)
  e1r = (wp.clamp((tr - 1) >> 1, 0, 127) << 1) | 1
  e1g = (wp.clamp((tg - 1) >> 1, 0, 127) << 1) | 1
  e1b = (wp.clamp((tb - 1) >> 1, 0, 127) << 1) | 1
  e1a = (wp.clamp((ta - 1) >> 1, 0, 127) << 1) | 1
  err1 = (tr - e1r) * (tr - e1r) + (tg - e1g) * (tg - e1g) + (tb - e1b) * (tb - e1b) + (ta - e1a) * (ta - e1a)
  if err1 < err0:
    return wp.vec4i(e1r, e1g, e1b, e1a)
  return wp.vec4i(e0r, e0g, e0b, e0a)


@wp.func
def _bc7_principal_dir(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  by: wp.int32,
  bx: wp.int32,
  base: wp.vec4,
) -> wp.vec4:
  """Principal RGBA axis of a 4x4 block via exact centered 4x4 covariance and 3 power steps."""
  sum_d = wp.vec4(0.0, 0.0, 0.0, 0.0)
  d_min = wp.vec4(0.0, 0.0, 0.0, 0.0)
  d_max = wp.vec4(0.0, 0.0, 0.0, 0.0)
  c00 = wp.float32(0.0)
  c01 = wp.float32(0.0)
  c02 = wp.float32(0.0)
  c03 = wp.float32(0.0)
  c11 = wp.float32(0.0)
  c12 = wp.float32(0.0)
  c13 = wp.float32(0.0)
  c22 = wp.float32(0.0)
  c23 = wp.float32(0.0)
  c33 = wp.float32(0.0)
  for dy in range(4):
    for dx in range(4):
      d = _load_rgba(src, height, width, nch, by * 4 + dy, bx * 4 + dx) - base
      sum_d = sum_d + d
      d_min = wp.min(d_min, d)
      d_max = wp.max(d_max, d)
      c00 = c00 + d[0] * d[0]
      c01 = c01 + d[0] * d[1]
      c02 = c02 + d[0] * d[2]
      c03 = c03 + d[0] * d[3]
      c11 = c11 + d[1] * d[1]
      c12 = c12 + d[1] * d[2]
      c13 = c13 + d[1] * d[3]
      c22 = c22 + d[2] * d[2]
      c23 = c23 + d[2] * d[3]
      c33 = c33 + d[3] * d[3]
  m = sum_d * wp.float32(1.0 / 16.0)
  s16 = wp.float32(16.0)
  c00 = c00 - s16 * m[0] * m[0]
  c01 = c01 - s16 * m[0] * m[1]
  c02 = c02 - s16 * m[0] * m[2]
  c03 = c03 - s16 * m[0] * m[3]
  c11 = c11 - s16 * m[1] * m[1]
  c12 = c12 - s16 * m[1] * m[2]
  c13 = c13 - s16 * m[1] * m[3]
  c22 = c22 - s16 * m[2] * m[2]
  c23 = c23 - s16 * m[2] * m[3]
  c33 = c33 - s16 * m[3] * m[3]
  v = d_max - d_min
  for _ in range(3):
    nv = wp.vec4(
      c00 * v[0] + c01 * v[1] + c02 * v[2] + c03 * v[3],
      c01 * v[0] + c11 * v[1] + c12 * v[2] + c13 * v[3],
      c02 * v[0] + c12 * v[1] + c22 * v[2] + c23 * v[3],
      c03 * v[0] + c13 * v[1] + c23 * v[2] + c33 * v[3],
    )
    nrm = wp.length(nv)
    v = nv / nrm if nrm > wp.float32(1.0e-8) else wp.vec4(0.0, 0.0, 0.0, 0.0)
  return v


@wp.func
def _bc7_m6_color(k: wp.int32, ep0: wp.vec4i, ep1: wp.vec4i) -> wp.vec4:
  """Exact Khronos/DXGI BC7 Mode 6 palette color at 4-bit index `k`."""
  w = (k * 64 + 7) // 15
  iw = 64 - w
  return wp.vec4(
    wp.float32((iw * ep0[0] + w * ep1[0] + 32) >> 6),
    wp.float32((iw * ep0[1] + w * ep1[1] + 32) >> 6),
    wp.float32((iw * ep0[2] + w * ep1[2] + 32) >> 6),
    wp.float32((iw * ep0[3] + w * ep1[3] + 32) >> 6),
  )


@wp.func
def _bc7_m6_best_index(p: wp.vec4, ep0: wp.vec4i, ep1: wp.vec4i) -> wp.int32:
  """Nearest 4-bit BC7 Mode 6 index in `[0, 15]` via line projection + exact neighbor check."""
  e0f = wp.vec4(wp.float32(ep0[0]), wp.float32(ep0[1]), wp.float32(ep0[2]), wp.float32(ep0[3]))
  e1f = wp.vec4(wp.float32(ep1[0]), wp.float32(ep1[1]), wp.float32(ep1[2]), wp.float32(ep1[3]))
  d = e1f - e0f
  denom = wp.dot(d, d)
  if denom <= wp.float32(1.0e-6):
    return wp.int32(0)
  t = wp.clamp(wp.dot(p - e0f, d) / denom, 0.0, 1.0)
  k_mid = wp.int32(wp.clamp(wp.rint(t * wp.float32(15.0)), 0.0, 15.0))
  k_lo = wp.max(k_mid - 1, 0)
  k_hi = wp.min(k_mid + 1, 15)
  best_i = k_lo
  best_err = wp.float32(1.0e30)
  for dk in range(3):
    k = k_lo + dk
    if k <= k_hi:
      diff = p - _bc7_m6_color(k, ep0, ep1)
      err = wp.dot(diff, diff)
      if err < best_err:
        best_err = err
        best_i = k
  return best_i


@wp.func
def _bc7_m6_block_err(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  by: wp.int32,
  bx: wp.int32,
  ep0: wp.vec4i,
  ep1: wp.vec4i,
) -> wp.float32:
  """Sum of squared RGBA errors of a 4x4 block under BC7 Mode 6 endpoints `(ep0, ep1)`."""
  total = wp.float32(0.0)
  for dy in range(4):
    for dx in range(4):
      p = _load_rgba(src, height, width, nch, by * 4 + dy, bx * 4 + dx)
      idx = _bc7_m6_best_index(p, ep0, ep1)
      diff = p - _bc7_m6_color(idx, ep0, ep1)
      total = total + wp.dot(diff, diff)
  return total


@wp.func
def _bc7_m6_refine(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  by: wp.int32,
  bx: wp.int32,
  ep0: wp.vec4i,
  ep1: wp.vec4i,
) -> wp.vec2ui:
  """One 2x2 least-squares refinement step on BC7 Mode 6 endpoints, accepted only if MSE drops."""
  aa = wp.float32(0.0)
  ab = wp.float32(0.0)
  bb = wp.float32(0.0)
  ap = wp.vec4(0.0, 0.0, 0.0, 0.0)
  bp = wp.vec4(0.0, 0.0, 0.0, 0.0)
  err_before = wp.float32(0.0)
  for dy in range(4):
    for dx in range(4):
      p = _load_rgba(src, height, width, nch, by * 4 + dy, bx * 4 + dx)
      idx = _bc7_m6_best_index(p, ep0, ep1)
      diff = p - _bc7_m6_color(idx, ep0, ep1)
      err_before = err_before + wp.dot(diff, diff)
      w = wp.float32((idx * 64 + 7) // 15) * wp.float32(1.0 / 64.0)
      a = wp.float32(1.0) - w
      aa = aa + a * a
      ab = ab + a * w
      bb = bb + w * w
      ap = ap + a * p
      bp = bp + w * p
  det = aa * bb - ab * ab
  if det <= wp.float32(1.0e-5):
    return wp.vec2ui(_pack_ep4(ep0), _pack_ep4(ep1))
  inv_det = wp.float32(1.0) / det
  new0 = wp.vec4(
    wp.clamp((bb * ap[0] - ab * bp[0]) * inv_det, 0.0, 255.0),
    wp.clamp((bb * ap[1] - ab * bp[1]) * inv_det, 0.0, 255.0),
    wp.clamp((bb * ap[2] - ab * bp[2]) * inv_det, 0.0, 255.0),
    wp.clamp((bb * ap[3] - ab * bp[3]) * inv_det, 0.0, 255.0),
  )
  new1 = wp.vec4(
    wp.clamp((aa * bp[0] - ab * ap[0]) * inv_det, 0.0, 255.0),
    wp.clamp((aa * bp[1] - ab * ap[1]) * inv_det, 0.0, 255.0),
    wp.clamp((aa * bp[2] - ab * ap[2]) * inv_det, 0.0, 255.0),
    wp.clamp((aa * bp[3] - ab * ap[3]) * inv_det, 0.0, 255.0),
  )
  nep0 = _quantize_bc7_m6_ep(new0)
  nep1 = _quantize_bc7_m6_ep(new1)
  if _bc7_m6_block_err(src, height, width, nch, by, bx, nep0, nep1) < err_before:
    return wp.vec2ui(_pack_ep4(nep0), _pack_ep4(nep1))
  return wp.vec2ui(_pack_ep4(ep0), _pack_ep4(ep1))


@wp.func
def _pack_bc7_m6_lo(ep0: wp.vec4i, ep1: wp.vec4i) -> wp.uint64:
  """Packs BC7 Mode 6 header (mode bit, 8x7-bit endpoints, P-bit 0) into bits 0..63."""
  lo = wp.uint64(64)
  lo = lo | (wp.uint64(ep0[0] >> 1) << wp.uint64(7))
  lo = lo | (wp.uint64(ep1[0] >> 1) << wp.uint64(14))
  lo = lo | (wp.uint64(ep0[1] >> 1) << wp.uint64(21))
  lo = lo | (wp.uint64(ep1[1] >> 1) << wp.uint64(28))
  lo = lo | (wp.uint64(ep0[2] >> 1) << wp.uint64(35))
  lo = lo | (wp.uint64(ep1[2] >> 1) << wp.uint64(42))
  lo = lo | (wp.uint64(ep0[3] >> 1) << wp.uint64(49))
  lo = lo | (wp.uint64(ep1[3] >> 1) << wp.uint64(56))
  lo = lo | (wp.uint64(ep0[0] & 1) << wp.uint64(63))
  return lo


@wp.kernel
def _encode_bc7_kernel(
  src: wp.array1d[wp.uint8],
  height: wp.int32,
  width: wp.int32,
  nch: wp.int32,
  dst: wp.array2d[wp.uint32],
) -> None:
  """Encodes `(height, width, >=3)` uint8 RGBA into `(by, bx * 4)` uint32 BC7 Mode 6 blocks."""
  by, bx = wp.tid()
  base = _load_rgba(src, height, width, nch, by * 4, bx * 4)
  v = _bc7_principal_dir(src, height, width, nch, by, bx, base)
  t_min = wp.float32(1.0e30)
  t_max = wp.float32(-1.0e30)
  p_min = base
  p_max = base
  for dy in range(4):
    for dx in range(4):
      p = _load_rgba(src, height, width, nch, by * 4 + dy, bx * 4 + dx)
      t = wp.dot(p - base, v)
      if t > t_max:
        t_max = t
        p_max = p
      if t < t_min:
        t_min = t
        p_min = p
  ep0 = _quantize_bc7_m6_ep(p_max)
  ep1 = _quantize_bc7_m6_ep(p_min)
  refined = _bc7_m6_refine(src, height, width, nch, by, bx, ep0, ep1)
  ep0 = _unpack_ep4(refined[0])
  ep1 = _unpack_ep4(refined[1])
  idx0 = _bc7_m6_best_index(base, ep0, ep1)
  flip = wp.int32(1) if idx0 >= 8 else wp.int32(0)
  store0 = ep1 if flip != 0 else ep0
  store1 = ep0 if flip != 0 else ep1
  lo = _pack_bc7_m6_lo(store0, store1)
  out0 = (15 - idx0) if flip != 0 else idx0
  hi = wp.uint64(store1[0] & 1) | (wp.uint64(out0 & 7) << wp.uint64(1))
  for dy in range(4):
    for dx in range(4):
      k = dy * 4 + dx
      if k > 0:
        p = _load_rgba(src, height, width, nch, by * 4 + dy, bx * 4 + dx)
        idx = _bc7_m6_best_index(p, ep0, ep1)
        out_k = (15 - idx) if flip != 0 else idx
        hi = hi | (wp.uint64(out_k & 15) << wp.uint64(4 * k))
  out_base = bx * 4
  dst[by, out_base] = wp.uint32(lo & wp.uint64(0xFFFFFFFF))
  dst[by, out_base + 1] = wp.uint32((lo >> wp.uint64(32)) & wp.uint64(0xFFFFFFFF))
  dst[by, out_base + 2] = wp.uint32(hi & wp.uint64(0xFFFFFFFF))
  dst[by, out_base + 3] = wp.uint32((hi >> wp.uint64(32)) & wp.uint64(0xFFFFFFFF))


def _prepare_u8_device_flat(
  img: RawU8Input,
  min_channels: int,
  device: wp.DeviceLike,
) -> tuple[wp.array[wp.uint8, [int]], int, int, int, wp.Device]:
  """Uploads or views `(H, W)` / `(H, W, C)` uint8 input as a flat 1D `wp.uint8` array on
  `device`."""
  dev = wp.get_device(device)
  if isinstance(img, wp.array):
    if img.dtype != wp.uint8:
      raise ValueError(f"GPU BC encoder requires wp.uint8 input, got {img.dtype}")
    shape = tuple(int(d) for d in img.shape)
    if len(shape) == 2:
      h, w, c = shape[0], shape[1], 1
    elif len(shape) == 3:
      h, w, c = shape[0], shape[1], shape[2]
    else:
      raise ValueError(f"GPU BC encoder expects 2D or 3D image, got shape {shape}")
    if c < min_channels:
      raise ValueError(f"GPU BC encoder requires >= {min_channels} channels, got {c}")
    src_dev = img if (img.device == dev and img.is_contiguous) else img.contiguous().to(dev)
    flat = wp.array(ptr=src_dev.ptr, dtype=wp.uint8, shape=(h * w * c,), device=dev, copy=False)
    return flat, h, w, c, dev
  arr = np.ascontiguousarray(img, dtype=np.uint8)
  if arr.ndim == 2:
    h, w, c = int(arr.shape[0]), int(arr.shape[1]), 1
  elif arr.ndim == 3:
    h, w, c = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
  else:
    raise ValueError(f"GPU BC encoder expects 2D or 3D image, got shape {arr.shape}")
  if c < min_channels:
    raise ValueError(f"GPU BC encoder requires >= {min_channels} channels, got {c}")
  flat = cast("wp.array[wp.uint8, [int]]", wp.array(arr.reshape(-1), dtype=wp.uint8, device=dev))
  return flat, h, w, c, dev


def _blocks_to_bytes(blocks: BcDeviceBlocks) -> BcBytes:
  """Copies device-resident packed uint32 BC blocks back to a flat 1D uint8 NumPy buffer."""
  return cast("BcBytes", host_copy(blocks).view(np.uint8).reshape(-1))


def encode_bc4_gpu(channel: RawU8Input, *, device: wp.DeviceLike = None) -> BcDeviceBlocks:
  """Encodes `(H, W)` or `(H, W, >=1)` uint8 image into packed `(by, bx * 2)` uint32 BC4 blocks
  directly on `device` via Warp kernel."""
  flat, h, w, c, dev = _prepare_u8_device_flat(channel, 1, device)
  by, bx = (h + 3) // 4, (w + 3) // 4
  dst = wp.empty((by, bx * 2), dtype=wp.uint32, device=dev)
  wp.launch(_encode_bc4_kernel, dim=(by, bx), inputs=[flat, h, w, c], outputs=[dst], device=dev)
  return dst


def encode_bc5_gpu(rg: RawU8Input, *, device: wp.DeviceLike = None) -> BcDeviceBlocks:
  """Encodes `(H, W, >=2)` uint8 image into packed `(by, bx * 4)` uint32 BC5 blocks directly on
  `device` via Warp kernel."""
  flat, h, w, c, dev = _prepare_u8_device_flat(rg, 2, device)
  by, bx = (h + 3) // 4, (w + 3) // 4
  dst = wp.empty((by, bx * 4), dtype=wp.uint32, device=dev)
  wp.launch(_encode_bc5_kernel, dim=(by, bx), inputs=[flat, h, w, c], outputs=[dst], device=dev)
  return dst


def encode_bc1_gpu(rgb: RawU8Input, *, device: wp.DeviceLike = None) -> BcDeviceBlocks:
  """Encodes `(H, W, >=3)` uint8 image into packed `(by, bx * 2)` uint32 BC1 blocks directly on
  `device` via Warp kernel."""
  flat, h, w, c, dev = _prepare_u8_device_flat(rgb, 3, device)
  by, bx = (h + 3) // 4, (w + 3) // 4
  dst = wp.empty((by, bx * 2), dtype=wp.uint32, device=dev)
  wp.launch(_encode_bc1_kernel, dim=(by, bx), inputs=[flat, h, w, c], outputs=[dst], device=dev)
  return dst


def encode_bc7_gpu(rgba: RawU8Input, *, device: wp.DeviceLike = None) -> BcDeviceBlocks:
  """Encodes `(H, W, >=3)` uint8 RGBA/RGB image into packed `(by, bx * 4)` uint32 BC7 Mode 6
  blocks directly on `device` via Warp kernel."""
  flat, h, w, c, dev = _prepare_u8_device_flat(rgba, 3, device)
  by, bx = (h + 3) // 4, (w + 3) // 4
  dst = wp.empty((by, bx * 4), dtype=wp.uint32, device=dev)
  wp.launch(_encode_bc7_kernel, dim=(by, bx), inputs=[flat, h, w, c], outputs=[dst], device=dev)
  return dst


def encode_level_gpu(
  level: RawU8Input | Level[np.float16],
  fmt: BCFormat,
  *,
  device: wp.DeviceLike = None,
) -> BcDeviceBlocks:
  """Encodes one `(H, W, C)` uint8 mip level directly into packed uint32 BC blocks on `device`."""
  inp: RawU8Input = (
    level if isinstance(level, wp.array) else cast("RawU8Input", level.astype(np.uint8, copy=False))
  )
  if fmt == "bc1":
    return encode_bc1_gpu(inp, device=device)
  if fmt == "bc4":
    return encode_bc4_gpu(inp, device=device)
  if fmt == "bc5":
    return encode_bc5_gpu(inp, device=device)
  return encode_bc7_gpu(inp, device=device)


def encode_chain_gpu(
  levels: Sequence[RawU8Input | Level[np.float16]],
  fmt: BCFormat,
  *,
  device: wp.DeviceLike = None,
) -> list[BcDeviceBlocks]:
  """Encodes every mip level of `levels` directly into packed uint32 BC blocks on `device`."""
  return [encode_level_gpu(lv, fmt, device=device) for lv in levels]


def encode_bc4(channel: RawU8Input, *, device: wp.DeviceLike = "cpu") -> BcBytes:
  """Encodes `(H, W)` or `(H, W, >=1)` uint8 image into a flat 1D uint8 BC4 block buffer."""
  return _blocks_to_bytes(encode_bc4_gpu(channel, device="cpu" if device is None else device))


def encode_bc5(rg: RawU8Input, *, device: wp.DeviceLike = "cpu") -> BcBytes:
  """Encodes `(H, W, >=2)` uint8 image (channels 0 and 1) into a flat 1D uint8 BC5 block buffer."""
  return _blocks_to_bytes(encode_bc5_gpu(rg, device="cpu" if device is None else device))


def encode_bc1(rgb: RawU8Input, *, device: wp.DeviceLike = "cpu") -> BcBytes:
  """Encodes `(H, W, >=3)` uint8 image (opaque RGB) into a flat 1D uint8 BC1 block buffer."""
  return _blocks_to_bytes(encode_bc1_gpu(rgb, device="cpu" if device is None else device))


def encode_bc7(rgba: RawU8Input, *, device: wp.DeviceLike = "cpu") -> BcBytes:
  """Encodes `(H, W, >=3)` uint8 RGBA/RGB image into a flat 1D uint8 BC7 Mode 6 buffer."""
  return _blocks_to_bytes(encode_bc7_gpu(rgba, device="cpu" if device is None else device))


def encode_chain(
  levels: Sequence[Level[np.uint8] | Level[np.float16]],
  fmt: BCFormat,
  *,
  device: wp.DeviceLike = None,
) -> list[BcBytes]:
  """Encodes every mip level of `levels` into flat 1D uint8 block buffers of format `fmt`
  (queues all Warp kernels before readback)."""
  gpu_levels = encode_chain_gpu(levels, fmt, device="cpu" if device is None else device)
  return [_blocks_to_bytes(lv) for lv in gpu_levels]


# --- CUDA Driver API bindings for CompressedTexture2D --------------------------------------------


class _Array3DDesc(ctypes.Structure):
  """CUDA_ARRAY3D_DESCRIPTOR."""

  _fields_ = (
    ("Width", ctypes.c_size_t),
    ("Height", ctypes.c_size_t),
    ("Depth", ctypes.c_size_t),
    ("Format", ctypes.c_uint),
    ("NumChannels", ctypes.c_uint),
    ("Flags", ctypes.c_uint),
  )


class _Memcpy2D(ctypes.Structure):
  """CUDA_MEMCPY2D (64-bit layout)."""

  _fields_ = (
    ("srcXInBytes", ctypes.c_size_t),
    ("srcY", ctypes.c_size_t),
    ("srcMemoryType", ctypes.c_uint),
    ("srcHost", ctypes.c_void_p),
    ("srcDevice", ctypes.c_uint64),
    ("srcArray", ctypes.c_void_p),
    ("srcPitch", ctypes.c_size_t),
    ("dstXInBytes", ctypes.c_size_t),
    ("dstY", ctypes.c_size_t),
    ("dstMemoryType", ctypes.c_uint),
    ("dstHost", ctypes.c_void_p),
    ("dstDevice", ctypes.c_uint64),
    ("dstArray", ctypes.c_void_p),
    ("dstPitch", ctypes.c_size_t),
    ("WidthInBytes", ctypes.c_size_t),
    ("Height", ctypes.c_size_t),
  )


class _ResourceDesc(ctypes.Structure):
  """CUDA_RESOURCE_DESC."""

  _fields_ = (
    ("resType", ctypes.c_uint),
    ("handle", ctypes.c_void_p),
    ("reserved", ctypes.c_int * 30),
    ("flags", ctypes.c_uint),
  )


class _TextureDesc(ctypes.Structure):
  """CUDA_TEXTURE_DESC (104 bytes on x86_64 LP64)."""

  _fields_ = (
    ("addressMode", ctypes.c_uint * 3),
    ("filterMode", ctypes.c_uint),
    ("flags", ctypes.c_uint),
    ("maxAnisotropy", ctypes.c_uint),
    ("mipmapFilterMode", ctypes.c_uint),
    ("mipmapLevelBias", ctypes.c_float),
    ("minMipmapLevelClamp", ctypes.c_float),
    ("maxMipmapLevelClamp", ctypes.c_float),
    ("borderColor", ctypes.c_float * 4),
    ("reserved", ctypes.c_int * 12),
  )


class _ResourceViewDesc(ctypes.Structure):
  """CUDA_RESOURCE_VIEW_DESC (112 bytes on x86_64 LP64)."""

  _fields_ = (
    ("format", ctypes.c_uint),
    ("width", ctypes.c_size_t),
    ("height", ctypes.c_size_t),
    ("depth", ctypes.c_size_t),
    ("firstMipmapLevel", ctypes.c_uint),
    ("lastMipmapLevel", ctypes.c_uint),
    ("firstLayer", ctypes.c_uint),
    ("lastLayer", ctypes.c_uint),
    ("reserved", ctypes.c_uint * 16),
  )


@functools.cache
def _cuda_driver() -> ctypes.CDLL:
  """Loads the CUDA driver library and configures signatures for mipmapped BC texture creation."""
  lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
  ptr = ctypes.POINTER
  lib.cuGetErrorString.argtypes = (ctypes.c_int, ptr(ctypes.c_char_p))
  lib.cuMipmappedArrayCreate.argtypes = (ptr(ctypes.c_void_p), ptr(_Array3DDesc), ctypes.c_uint)
  lib.cuMipmappedArrayGetLevel.argtypes = (ptr(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint)
  lib.cuMipmappedArrayDestroy.argtypes = (ctypes.c_void_p,)
  lib.cuMemcpy2DAsync_v2.argtypes = (ptr(_Memcpy2D), ctypes.c_void_p)
  lib.cuTexObjectCreate.argtypes = (
    ptr(ctypes.c_uint64),
    ptr(_ResourceDesc),
    ptr(_TextureDesc),
    ptr(_ResourceViewDesc),
  )
  lib.cuTexObjectDestroy.argtypes = (ctypes.c_uint64,)
  return lib


def _check_cu(lib: ctypes.CDLL, result: int, op: str) -> None:
  """Raises RuntimeError with the CUDA driver's error string when `result != 0`."""
  if result == 0:
    return
  text = ctypes.c_char_p()
  lib.cuGetErrorString(result, ctypes.byref(text))
  raise RuntimeError(f"CUDA driver {op} failed with error {result}: {(text.value or b'?').decode()}")


def _upload_bc_levels(  # noqa: PLR0913  # CUDA driver upload parameters
  lib: ctypes.CDLL,
  arr_handle: ctypes.c_void_p,
  levels: Sequence[BcLevelInput],
  shapes: Sequence[tuple[int, int, int]],
  fmt: BCFormat,
  device: wp.Device,
  stream: int,
) -> None:
  """Copies every BC mip level into CUDA block mipmapped array `arr_handle` on `stream`.

  Accepts pre-encoded host 1D uint8 buffers (`_CU_MEMORYTYPE_HOST`), pre-encoded device `wp.array`
  uint32 block buffers (`_CU_MEMORYTYPE_DEVICE`, zero CPU round-trip), or raw 2D/3D uint8 texel
  levels (encoded directly on `device` via Warp kernel and copied device-to-array with zero CPU
  readback).
  """
  bbytes = _BLOCK_BYTES[fmt]
  keep_alive: list[BcDeviceBlocks] = []
  for lv, (buf, (lw, lh, _)) in enumerate(zip(levels, shapes, strict=True)):
    level_arr = ctypes.c_void_p()
    _check_cu(lib, lib.cuMipmappedArrayGetLevel(ctypes.byref(level_arr), arr_handle, lv), "cuMipmappedArrayGetLevel")
    bx = lw // 4
    by = lh // 4
    row_bytes = bx * bbytes
    expected = row_bytes * by
    if isinstance(buf, wp.array):
      words_per_block = _BLOCK_CHANNELS[fmt]
      if buf.dtype == wp.uint32 and buf.shape == (by, bx * words_per_block):
        u32_buf = cast("BcDeviceBlocks", buf)
        same_dev = not isinstance(device, wp.Device) or u32_buf.device == device
        dev_blocks: BcDeviceBlocks = u32_buf if (u32_buf.is_contiguous and same_dev) else u32_buf.contiguous().to(device)
        if dev_blocks is not u32_buf:
          keep_alive.append(dev_blocks)
      elif buf.dtype == wp.uint8 and len(buf.shape) in (2, 3) and buf.shape[:2] == (lh, lw):
        dev_blocks = encode_level_gpu(cast("RawU8Input", buf), fmt, device=device)
        keep_alive.append(dev_blocks)
      else:
        raise ValueError(
          f"BC mip level {lv} ({lw}x{lh} {fmt}): unsupported wp.array dtype={buf.dtype} shape={buf.shape}"
        )
      if dev_blocks.ptr is None:
        raise RuntimeError(f"BC mip level {lv} device buffer has null pointer")
      cp = _Memcpy2D(
        srcMemoryType=_CU_MEMORYTYPE_DEVICE,
        srcDevice=int(dev_blocks.ptr),
        srcPitch=row_bytes,
        dstMemoryType=_CU_MEMORYTYPE_ARRAY,
        dstArray=level_arr.value,
        WidthInBytes=row_bytes,
        Height=by,
      )
    elif len(buf.shape) in (2, 3) and buf.dtype == np.uint8 and buf.shape[:2] == (lh, lw):
      dev_blocks = encode_level_gpu(cast("RawU8Input", buf), fmt, device=device)
      keep_alive.append(dev_blocks)
      if dev_blocks.ptr is None:
        raise RuntimeError(f"BC mip level {lv} device buffer has null pointer")
      cp = _Memcpy2D(
        srcMemoryType=_CU_MEMORYTYPE_DEVICE,
        srcDevice=int(dev_blocks.ptr),
        srcPitch=row_bytes,
        dstMemoryType=_CU_MEMORYTYPE_ARRAY,
        dstArray=level_arr.value,
        WidthInBytes=row_bytes,
        Height=by,
      )
    else:
      src = np.ascontiguousarray(buf, dtype=np.uint8)
      if src.nbytes != expected:
        raise ValueError(f"BC mip level {lv} ({lw}x{lh} {fmt}): expected {expected} B, got {src.nbytes} B")
      cp = _Memcpy2D(
        srcMemoryType=_CU_MEMORYTYPE_HOST,
        srcHost=src.ctypes.data,
        srcPitch=row_bytes,
        dstMemoryType=_CU_MEMORYTYPE_ARRAY,
        dstArray=level_arr.value,
        WidthInBytes=row_bytes,
        Height=by,
      )
    _check_cu(lib, lib.cuMemcpy2DAsync_v2(ctypes.byref(cp), ctypes.c_void_p(stream)), "cuMemcpy2DAsync_v2")
  if keep_alive and isinstance(device, wp.Device):
    wp.synchronize_stream(wp.get_stream(device))


def _create_bc_tex_object(
  lib: ctypes.CDLL,
  arr_handle: ctypes.c_void_p,
  *,
  width: int,
  height: int,
  fmt: BCFormat,
  srgb: bool,
  address: tuple[wp.TextureAddressMode, wp.TextureAddressMode],
  nlevels: int,
) -> int:
  """Creates a linear mipmapped `CUtexObject` with a BC `CUDA_RESOURCE_VIEW_DESC` over block array
  `arr_handle` (`CU_TRSF_SRGB` enables hardware sRGB decode for BC1/BC7)."""
  tex_handle = ctypes.c_uint64()
  res = _ResourceDesc(resType=_CU_RESOURCE_MIPMAPPED_ARRAY, handle=arr_handle.value, flags=0)
  flags = _CU_TRSF_NORMALIZED_COORDINATES
  if srgb and fmt in ("bc1", "bc7"):
    flags |= _CU_TRSF_SRGB
  tex = _TextureDesc(
    filterMode=_CU_FILTER_LINEAR,
    flags=flags,
    maxAnisotropy=0,
    mipmapFilterMode=_CU_FILTER_LINEAR,
    mipmapLevelBias=0.0,
    minMipmapLevelClamp=0.0,
    maxMipmapLevelClamp=float(max(nlevels - 1, 0)),
  )
  tex.addressMode[0] = address[0]
  tex.addressMode[1] = address[1]
  tex.addressMode[2] = _CU_ADDRESS_CLAMP
  view = _ResourceViewDesc(
    format=cuda_res_view_format(fmt),
    width=width,
    height=height,
    depth=0,
    firstMipmapLevel=0,
    lastMipmapLevel=max(nlevels - 1, 0),
    firstLayer=0,
    lastLayer=0,
  )
  rc = lib.cuTexObjectCreate(ctypes.byref(tex_handle), ctypes.byref(res), ctypes.byref(tex), ctypes.byref(view))
  _check_cu(lib, rc, "cuTexObjectCreate")
  return tex_handle.value


@final
class CompressedTexture2D(wp.Texture2D):
  """A mipmapped block-compressed (BC1/BC4/BC5/BC7) 2D CUDA texture for `wp.texture_sample`.

  Allocates a CUDA block mipmapped array (`CU_AD_FORMAT_UNSIGNED_INT32`, 2 channels for 8 B BC1/BC4
  or 4 channels for 16 B BC5/BC7 at block dimensions `(width // 4, height // 4)`), uploads each
  encoded `>= 4x4` mip level asynchronously on the device's current stream, and binds a
  hardware-filtering `CUtexObject` via `CUDA_RESOURCE_VIEW_DESC` (`CU_RES_VIEW_FORMAT_UNSIGNED_BC*`
  plus `CU_TRSF_SRGB` for sRGB BC1/BC7). Exposes `.compressed_bytes` for exact VRAM accounting in
  `profiler._texture_bytes`.
  """

  def __init__(
    self,
    levels: Sequence[BcLevelInput],
    *,
    width: int,
    height: int,
    fmt: BCFormat,
    address: tuple[wp.TextureAddressMode, wp.TextureAddressMode],
    device: wp.Device,
    srgb: bool = False,
  ) -> None:
    """Creates a mipmapped BC texture on CUDA `device` from pre-encoded BC `levels` (host 1D uint8
    or device uint32 `wp.array`) or raw 2D/3D uint8 texel levels (GPU-encoded directly)."""
    if not device.is_cuda:
      raise ValueError("CompressedTexture2D requires a CUDA device")
    if width < 4 or height < 4 or width % 4 != 0 or height % 4 != 0:
      raise ValueError(f"CompressedTexture2D requires 4-aligned dimensions >= 4x4, got {width}x{height}")
    shapes = bc_level_shapes(width, height)
    if len(levels) != len(shapes):
      raise ValueError(f"expected {len(shapes)} BC mip levels for {width}x{height}, got {len(levels)}")
    self._ndim = 2
    self._width = width
    self._height = height
    self._depth = 1
    self._num_channels = _FORMAT_CHANNELS[fmt]
    self._dtype = wp.uint8
    self._dtype_code = _WP_TEXTURE_DTYPE_UINT8
    self._filter_mode = wp.TextureFilterMode.LINEAR
    self._mip_filter_mode = wp.TextureFilterMode.LINEAR
    self._address_mode_u = address[0]
    self._address_mode_v = address[1]
    self._address_mode_w = wp.TextureAddressMode.CLAMP
    self._normalized_coords = True
    self._num_mip_levels = len(levels)
    self._is_mipmapped = True
    self._mip_shapes = shapes
    self._device = device
    self._runtime = None
    self._tex_handle = 0
    self._array_handle = 0
    self._surface_handle = 0
    self._array_owner = False
    self._host_ptr = 0
    self._mip_host_ptrs = []
    self._bc_format: BCFormat = fmt
    self._compressed_bytes = compressed_chain_bytes(fmt, width, height, len(levels))

    lib = _cuda_driver()
    stream = stream_handle(wp.get_stream(device))
    arr_handle = ctypes.c_void_p()
    desc = _Array3DDesc(
      Width=width // 4,
      Height=height // 4,
      Depth=0,
      Format=CU_AD_FORMAT_UNSIGNED_INT32,
      NumChannels=_BLOCK_CHANNELS[fmt],
      Flags=0,
    )
    with device.context_guard:
      rc = lib.cuMipmappedArrayCreate(ctypes.byref(arr_handle), ctypes.byref(desc), len(levels))
      _check_cu(lib, rc, "cuMipmappedArrayCreate")
      self._array_handle = arr_handle.value or 0
      try:
        _upload_bc_levels(lib, arr_handle, levels, shapes, fmt, device, stream)
        self._tex_handle = _create_bc_tex_object(
          lib,
          arr_handle,
          width=width,
          height=height,
          fmt=fmt,
          srgb=srgb,
          address=address,
          nlevels=len(levels),
        )
      except BaseException:
        if self._array_handle:
          lib.cuMipmappedArrayDestroy(ctypes.c_void_p(self._array_handle))
          self._array_handle = 0
        raise

  @property
  def bc_format(self) -> BCFormat:
    """The block-compressed format (`"bc1"`, `"bc4"`, `"bc5"`, or `"bc7"`)."""
    return self._bc_format

  @property
  def compressed_bytes(self) -> int:
    """Exact GPU memory occupied by all block-compressed mip levels [bytes]."""
    return self._compressed_bytes

  def __del__(self) -> None:
    """Destroys the CUDA texture object and mipmapped array without invoking Warp's free."""
    tex = getattr(self, "_tex_handle", 0)
    arr = getattr(self, "_array_handle", 0)
    if not tex and not arr:
      return
    self._tex_handle = 0
    self._array_handle = 0
    try:
      dev = getattr(self, "_device", None)
      if dev is not None and dev.is_cuda:
        lib = _cuda_driver()
        with dev.context_guard:
          if tex:
            lib.cuTexObjectDestroy(tex)
          if arr:
            lib.cuMipmappedArrayDestroy(ctypes.c_void_p(arr))
    except Exception:  # noqa: BLE001  # destructor cleanup during interpreter shutdown
      pass
