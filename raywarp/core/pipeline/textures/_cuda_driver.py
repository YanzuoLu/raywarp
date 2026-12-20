"""Shared CUDA Driver API ctypes structures and library loader for GPU texture upload."""

from __future__ import annotations

import ctypes
import functools
import sys


class Array3DDesc(ctypes.Structure):
  """CUDA_ARRAY3D_DESCRIPTOR."""

  _fields_ = (
    ("Width", ctypes.c_size_t),
    ("Height", ctypes.c_size_t),
    ("Depth", ctypes.c_size_t),
    ("Format", ctypes.c_uint),
    ("NumChannels", ctypes.c_uint),
    ("Flags", ctypes.c_uint),
  )


class Memcpy2D(ctypes.Structure):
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


class ResourceDesc(ctypes.Structure):
  """CUDA_RESOURCE_DESC of a CUDA array or mipmapped array."""

  _fields_ = (
    ("resType", ctypes.c_uint),
    ("handle", ctypes.c_void_p),
    ("reserved", ctypes.c_int * 30),  # the union is 128 bytes: 8 for the handle, 120 more
    ("flags", ctypes.c_uint),
  )


class TextureDesc(ctypes.Structure):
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


class ResourceViewDesc(ctypes.Structure):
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
def cuda_driver() -> ctypes.CDLL:
  """The CUDA driver library with signatures for 2D / mipmapped / BC texture creation."""
  lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
  ptr = ctypes.POINTER
  lib.cuGetErrorString.argtypes = (ctypes.c_int, ptr(ctypes.c_char_p))
  lib.cuArray3DCreate_v2.argtypes = (ptr(ctypes.c_void_p), ptr(Array3DDesc))
  lib.cuArrayDestroy.argtypes = (ctypes.c_void_p,)
  lib.cuMipmappedArrayCreate.argtypes = (ptr(ctypes.c_void_p), ptr(Array3DDesc), ctypes.c_uint)
  lib.cuMipmappedArrayGetLevel.argtypes = (ptr(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint)
  lib.cuMipmappedArrayDestroy.argtypes = (ctypes.c_void_p,)
  lib.cuMemcpy2DAsync_v2.argtypes = (ptr(Memcpy2D), ctypes.c_void_p)
  lib.cuTexObjectCreate.argtypes = (
    ptr(ctypes.c_uint64),
    ptr(ResourceDesc),
    ptr(TextureDesc),
    ptr(ResourceViewDesc),
  )
  lib.cuTexObjectDestroy.argtypes = (ctypes.c_uint64,)
  return lib


def check_cu(lib: ctypes.CDLL, result: int, op: str) -> None:
  """Raises RuntimeError with the CUDA driver's error string when `result != 0`."""
  if result == 0:
    return
  text = ctypes.c_char_p()
  lib.cuGetErrorString(result, ctypes.byref(text))
  raise RuntimeError(f"CUDA driver {op} failed with error {result}: {(text.value or b'?').decode()}")
