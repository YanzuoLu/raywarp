# SPDX-License-Identifier: Apache-2.0
"""Spatial OptiX AOV denoising, on normalized FLOAT3 images in Cycles' OptiX row order."""

from ctypes import byref
import logging

import warp as wp

from raywarp.core.trace.optix import api

log = logging.getLogger(__name__)


def _driver_error(level, tag, message, _data):
  log.log(logging.CRITICAL if level == 1 else logging.ERROR, "OptiX [%s]: %s",
          tag.decode(errors="replace"), message.decode(errors="replace").rstrip())


def _axis_tiles(size: int, tile: int, overlap: int):
  """The 1D split from optixUtilDenoiserSplitImage, without upscaling."""
  span = min(size, tile + 2 * overlap)
  start = 0
  while start < size:
    length = min(size - start, tile if start else tile + overlap)
    offset = max(overlap, span - (size - start)) if start else 0
    yield start, length, start - offset, span, offset
    start += length


def _image(a: wp.array | None, x: int, y: int, w: int, h: int) -> api.Image2D:
  if a is None:
    return api.Image2D()
  row, pixel = a.strides
  return api.Image2D(a.ptr + x * pixel + y * row, w, h, row, pixel, api.PIXEL_FORMAT_FLOAT3)


class Optix:
  """One non-temporal denoiser, configured once for the camera and guide layout."""

  def __init__(self, device: wp.Device, color: wp.array, guides: tuple[str, ...]):
    self.device = device
    self.api = t = api.denoiser_table()
    self.version = api.DENOISER_ABI_VERSION
    self.context = context = api.Handle()
    self.handle = handle = api.Handle()
    self.sizes = sizes = api.DenoiserSizes()
    params = api.DenoiserOptions(int("albedo" in guides), int("normal" in guides), 0)
    self._callback = api.LogCallback(_driver_error)
    options = api.DeviceContextOptions(logCallbackFunction=self._callback, logCallbackLevel=2)
    with wp.ScopedDevice(device):
      self._check(t.optixDeviceContextCreate(device.context, byref(options), byref(context)), "optixDeviceContextCreate")
      try:
        self._check(t.optixDenoiserCreate(context, api.DENOISER_MODEL_KIND_AOV, byref(params), byref(handle)),
                    "optixDenoiserCreate")
        h, w = color.shape
        th, tw = min(h, 4096), min(w, 4096)
        self._check(t.optixDenoiserComputeMemoryResources(handle, tw, th, byref(sizes)),
                    "optixDenoiserComputeMemoryResources")
        self.state = wp.empty(sizes.stateSizeInBytes, dtype=wp.uint8, device=device)
        self.scratch = wp.empty(sizes.withOverlapScratchSizeInBytes, dtype=wp.uint8, device=device)
        overlap = sizes.overlapWindowSizeInPixels if (th, tw) != (h, w) else 0
        # Cycles uses the default CUDA stream for initial setup, then invokes on its draw stream.
        wp.synchronize_stream(device.stream)
        self._check(t.optixDenoiserSetup(handle, None, tw + 2 * overlap, th + 2 * overlap, self.state.ptr,
                    sizes.stateSizeInBytes, self.scratch.ptr, sizes.withOverlapScratchSizeInBytes),
                    "optixDenoiserSetup")
        wp.synchronize_device(device)
        self.tiles = []
        for y, oh, sy, ih, dy in _axis_tiles(h, th, overlap):
          for x, ow, sx, iw, dx in _axis_tiles(w, tw, overlap):
            layer = api.DenoiserLayer(input=_image(color, sx, sy, iw, ih), output=_image(color, x, y, ow, oh))
            self.tiles.append((layer, (sx, sy, iw, ih), dx, dy))
      except BaseException:
        self.close()
        raise
    self.params = api.DenoiserParams()  # No temporal, alpha, blend or explicit intensity passes.

  def _check(self, result: int, op: str) -> None:
    if result != api.SUCCESS:
      message = self.api.optixGetErrorString(result).decode(errors="replace")
      raise RuntimeError(f"OptiX {op} ({result}): {message}")

  def run(self, albedo: wp.array | None, normal: wp.array | None) -> None:
    t, sizes = self.api, self.sizes
    with wp.ScopedDevice(self.device):
      stream = self.device.stream.cuda_stream
      for layer, rect, dx, dy in self.tiles:
        guides = api.DenoiserGuideLayer(albedo=_image(albedo, *rect), normal=_image(normal, *rect))
        self._check(t.optixDenoiserInvoke(self.handle, stream, byref(self.params), self.state.ptr,
                    sizes.stateSizeInBytes, byref(guides), byref(layer), 1, dx, dy, self.scratch.ptr,
                    sizes.withOverlapScratchSizeInBytes), "optixDenoiserInvoke")

  def close(self) -> None:
    if self.context:
      with wp.ScopedDevice(self.device):
        if self.handle:
          wp.synchronize_stream(self.device.stream)
          self._check(self.api.optixDenoiserDestroy(self.handle), "optixDenoiserDestroy")
          self.handle = api.Handle()
        self._check(self.api.optixDeviceContextDestroy(self.context), "optixDeviceContextDestroy")
      self.context = api.Handle()
