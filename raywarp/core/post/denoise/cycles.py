# SPDX-License-Identifier: Apache-2.0
"""Stateless Cycles-style final-frame denoising for Raywarp's scene-linear outputs."""

from dataclasses import dataclass
from pathlib import Path

import warp as wp

from raywarp.core.post.denoise import oidn

INPUTS = {"RGB": (), "RGB_ALBEDO": ("albedo",), "RGB_ALBEDO_NORMAL": ("albedo", "normal")}

wp.set_module_options({"enable_backward": False})


@wp.kernel(enable_backward=False)
def _stage(source: wp.array2d(dtype=wp.vec3), target: wp.array2d(dtype=wp.vec3), mode: int):
  y, x = wp.tid()
  if mode == 0:
    target[y, x] = source[source.shape[0] - 1 - y, x]
  else:
    rgb = source[y, x]
    # Cycles' OptiX beauty preprocessing, after its flip to top-down rows.
    target[y, x] = wp.vec3(wp.clamp(rgb[0], 0.0, 10000.0), wp.clamp(rgb[1], 0.0, 10000.0), wp.clamp(rgb[2], 0.0, 10000.0))


@dataclass(frozen=True)
class Settings:
  """Scene and view-layer RNA values. No denoiser defaults are supplied here."""

  use_denoising: bool
  layer_use_denoising: bool
  denoiser: str
  denoising_use_gpu: bool
  denoising_input_passes: str
  denoising_prefilter: str
  denoising_quality: str

  @property
  def enabled(self) -> bool:
    return self.use_denoising and self.layer_use_denoising

  @property
  def guides(self) -> tuple[str, ...]:
    return INPUTS[self.denoising_input_passes] if self.enabled else ()


class Denoiser:
  """Denoise RGB exactly once after integration, before film exposure and color management.

  Color and optional guides are top-down (height, width) vec3 arrays on the render device.
  Albedo and signed world normals are already averaged with the same weights as color.
  Inputs are unchanged, including alpha, which belongs to the caller and is never passed to a
  filter. The returned RGB buffer is owned by this object, reused on the next frame.
  Construct once per (device, dimensions, settings); no previous frame is read. Pass the Open
  Image Denoise shared library as `oidn_path`, or None for a non-OIDN backend.
  """

  def __init__(self, settings: Settings, shape: tuple[int, int], device: wp.Device, *, oidn_path: Path | None):
    self.device = device = wp.get_device(device)
    self.shape = shape
    self.guides = settings.guides
    self.native = None
    if not settings.enabled:
      self.method = "off"
      return
    self.staged = {}
    self.host = None
    self.out = wp.empty(shape, dtype=wp.vec3, device=device)
    if settings.denoiser == "OPTIX":
      from raywarp.core.post.denoise.optix import Optix

      self.method = "optix"
      self.native = Optix(device, self.out, self.guides)
      return
    if settings.denoiser != "OPENIMAGEDENOISE":
      raise ValueError(f"Unknown final-render denoiser {settings.denoiser!r}")
    if oidn_path is None:
      raise ValueError("Open Image Denoise requires an explicit oidn_path")
    use_gpu = settings.denoising_use_gpu and device.is_cuda and oidn.library(oidn_path).oidnIsCUDADeviceSupported(device.ordinal)
    self.method = "oidn_cuda" if use_gpu else "oidn_cpu"
    self.staged = {name: wp.empty(shape, dtype=wp.vec3, device=device) for name in ("color", *self.guides)}
    if device.is_cuda and not use_gpu:
      self.host = {name: wp.empty(shape, dtype=wp.vec3, device="cpu", pinned=True) for name in self.staged}
    with wp.ScopedDevice(device):
      self.native = oidn.Oidn(oidn_path, self.host if self.host is not None else self.staged,
                              cuda_ordinal=device.ordinal if use_gpu else None,
                              prefilter=settings.denoising_prefilter, quality=settings.denoising_quality)

  def run(self, color: wp.array, *, albedo: wp.array | None = None, normal: wp.array | None = None) -> wp.array:
    if self.native is None:
      return color
    inputs = {"color": color, "albedo": albedo, "normal": normal}
    for name in ("color", *self.guides):
      image = inputs[name]
      if image is None or image.shape != self.shape or image.dtype != wp.vec3 or image.device != self.device:
        raise ValueError(f"Denoising {name} requires a vec3 image of shape {self.shape} on {self.device}")
    if self.method == "optix":
      wp.launch(_stage, self.shape, inputs=[color, self.out, 1], device=self.device)
      self.native.run(albedo if "albedo" in self.guides else None, normal if "normal" in self.guides else None)
    else:
      # OIDN inside Cycles reads the Blender render buffer in bottom-up row order, including guides.
      for name, target in self.staged.items():
        wp.launch(_stage, self.shape, inputs=[inputs[name], target, 0], device=self.device)
        if self.host is not None:
          wp.copy(self.host[name], target)
      with wp.ScopedDevice(self.device):
        if self.device.is_cuda:
          wp.synchronize_stream(self.device.stream)
        self.native.run()
      result = self.staged["color"]
      if self.host is not None:
        wp.copy(result, self.host["color"])
      wp.launch(_stage, self.shape, inputs=[result, self.out, 0], device=self.device)
    return self.out

  def close(self) -> None:
    if self.native is not None:
      with wp.ScopedDevice(self.device):
        self.native.close()
      self.native = None
