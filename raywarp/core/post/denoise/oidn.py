# SPDX-License-Identifier: Apache-2.0
"""Open Image Denoise RT filter with the Cycles final-render configuration."""

import ctypes as c
from functools import cache
from pathlib import Path

import warp as wp

OIDN_VERSION = 20500
QUALITY = {"FAST": 4, "BALANCED": 5, "HIGH": 6}
CLEAN_AUX = {"NONE": True, "FAST": False, "ACCURATE": True}
CPU = 1
FLOAT3 = 3
OUT_OF_MEMORY = 4


@cache
def library(path: Path) -> c.CDLL:
  """Bind the public OIDN 2.5 C API. The supplied Blender library owns its device plugins."""
  lib = c.CDLL(str(path))
  ptr, integer, text, size, boolean = c.c_void_p, c.c_int, c.c_char_p, c.c_size_t, c.c_bool
  for name, result, args in (
    ("NewDevice", ptr, (integer,)),
    ("IsCUDADeviceSupported", boolean, (integer,)),
    ("NewCUDADevice", ptr, (c.POINTER(integer), c.POINTER(ptr), integer)),
    ("SetDeviceBool", None, (ptr, text, boolean)),
    ("CommitDevice", None, (ptr,)),
    ("GetDeviceInt", integer, (ptr, text)),
    ("GetDeviceError", integer, (ptr, c.POINTER(text))),
    ("ReleaseDevice", None, (ptr,)),
    ("NewFilter", ptr, (ptr, text)),
    ("SetFilterInt", None, (ptr, text, integer)),
    ("SetFilterBool", None, (ptr, text, boolean)),
    ("SetSharedFilterImage", None, (ptr, text, ptr, integer, size, size, size, size, size)),
    ("CommitFilter", None, (ptr,)),
    ("ExecuteFilter", None, (ptr,)),
    ("ExecuteFilterAsync", None, (ptr,)),
    ("ReleaseFilter", None, (ptr,)),
  ):
    fn = getattr(lib, f"oidn{name}")
    fn.restype, fn.argtypes = result, args
  return lib


class Oidn:
  """Owns one RT filter and, for ACCURATE, the selected guide filters bound to reusable buffers."""

  def __init__(self, path: Path, buffers: dict[str, wp.array], *, cuda_ordinal: int | None, prefilter: str, quality: str):
    self.lib = lib = library(path)
    self.gpu = cuda_ordinal is not None
    self.filters: list[int] = []
    self.memory_mb = 768  # Cycles' first memory-limit retry is half of this value.
    self.handle = (
      lib.oidnNewCUDADevice(c.byref(c.c_int(cuda_ordinal)), c.byref(c.c_void_p()), 1)
      if self.gpu else lib.oidnNewDevice(CPU)
    )
    try:
      self._check("create device")
      if not self.gpu:
        lib.oidnSetDeviceBool(self.handle, b"setAffinity", False)
      lib.oidnCommitDevice(self.handle)
      self._check("commit device")
      version = lib.oidnGetDeviceInt(self.handle, b"version")
      if version != OIDN_VERSION:
        raise RuntimeError(f"Expected Blender's OIDN 2.5.0, got encoded version {version} from {path}")
      self.version = version
      self.aux = []
      self.beauty = self._new_filter(quality)
      lib.oidnSetFilterBool(self.beauty, b"hdr", True)
      lib.oidnSetFilterInt(self.beauty, b"cleanAux", CLEAN_AUX[prefilter])
      self._image(self.beauty, "output", buffers["color"])
      for name, image in buffers.items():
        self._image(self.beauty, name, image)
        if name != "color" and prefilter == "ACCURATE":
          filt = self._new_filter(quality)
          self._image(filt, name, image)
          self._image(filt, "output", image)
          self._commit(filt)
          self.aux.append(filt)
      self._commit(self.beauty)
    except BaseException:
      self.close()
      raise

  def _error(self) -> tuple[int, str]:
    message = c.c_char_p()
    code = self.lib.oidnGetDeviceError(self.handle, c.byref(message))
    return code, (message.value or b"unspecified error").decode(errors="replace")

  def _check(self, op: str) -> None:
    code, message = self._error()
    if code:
      raise RuntimeError(f"OIDN {op} ({code}): {message}")

  def _new_filter(self, quality: str) -> int:
    filt = self.lib.oidnNewFilter(self.handle, b"RT")
    self._check("create RT filter")
    self.filters.append(filt)
    self.lib.oidnSetFilterInt(filt, b"quality", QUALITY[quality])
    self.lib.oidnSetFilterBool(filt, b"srgb", False)
    return filt

  def _image(self, filt: int, name: str, image: wp.array) -> None:
    h, w = image.shape
    row, pixel = image.strides
    self.lib.oidnSetSharedFilterImage(filt, name.encode(), image.ptr, FLOAT3, w, h, 0, pixel, row)

  def _commit(self, filt: int) -> None:
    while True:
      self.lib.oidnCommitFilter(filt)
      code, message = self._error()
      if not code:
        return
      if not self.gpu or code != OUT_OF_MEMORY or self.memory_mb < 200:
        raise RuntimeError(f"OIDN commit filter ({code}): {message}")
      self.memory_mb //= 2
      self.lib.oidnSetFilterInt(filt, b"maxMemoryMB", self.memory_mb)

  def run(self) -> None:
    execute_aux = self.lib.oidnExecuteFilterAsync if self.gpu else self.lib.oidnExecuteFilter
    for filt in self.aux:
      execute_aux(filt)
      self._check("prefilter guide")
    # Synchronous beauty also waits for the two async guide filters on the same CUDA stream.
    self.lib.oidnExecuteFilter(self.beauty)
    self._check("filter beauty")

  def close(self) -> None:
    for filt in self.filters:
      self.lib.oidnReleaseFilter(filt)
    self.filters.clear()
    if self.handle:
      self.lib.oidnReleaseDevice(self.handle)
      self.handle = None
