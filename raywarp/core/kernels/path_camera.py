"""Pixel-filter sampling for the software path queue."""

from __future__ import annotations

import functools

import numpy as np
import warp as wp

from raywarp.core.kernels import path_rng
from raywarp.core.kernels.abi.structs import Cameras
from raywarp.core.kernels.wf_common import make_camera_dispatch
from raywarp.core.trace.rays import camera, seeds


@functools.lru_cache(maxsize=16)
def filter_table(kind: str, width: float) -> np.ndarray:
  """Inverse CDF in pixel-centred coordinates (Cycles scene/film.cpp and util/math_cdf.cpp)."""
  if kind == "BOX":
    return np.linspace(-0.5, 0.5, 1024, dtype=np.float32)
  if kind == "GAUSSIAN":
    support = 3.0 * width
  elif kind == "BLACKMAN_HARRIS":
    support = 2.0 * width
  else:
    raise ValueError(f"Unknown pixel filter {kind!r}")
  x = np.linspace(0.0, 0.5, 1023, dtype=np.float32)
  if kind == "GAUSSIAN":
    values = np.exp(-2.0 * (6.0 * x) ** 2)
  else:
    a = 2.0 * np.pi * (x + 0.5)
    values = 0.35875 - 0.48829 * np.cos(a) + 0.14128 * np.cos(2.0 * a) - 0.01168 * np.cos(3.0 * a)
  cdf = np.r_[np.float32(0.0), np.cumsum(np.abs(values), dtype=np.float32)]
  cdf /= cdf[-1]
  u = np.arange(512, dtype=np.float32) / 511.0
  indices = np.searchsorted(cdf, u, side="right")
  j = np.minimum(indices, len(cdf) - 2)
  delta = (u - cdf[j]) / np.maximum(cdf[j + 1] - cdf[j], np.finfo(np.float32).tiny)
  locations = np.where(indices < len(cdf) - 1, indices + delta, len(cdf) - 1)
  half = locations.astype(np.float32) * np.float32(support / (2.0 * 1023.0))
  table = np.zeros(1024, np.float32)
  table[:512] = -half[::-1]
  table[511:1023] = half
  table[1023] = half[-1]
  return table


@wp.func
def filter_offset(table: wp.array1d[wp.float32], u: float) -> float:
  x = u * float(table.shape[0] - 1)
  i = int(x)
  return wp.lerp(table[i], table[wp.min(i + 1, table.shape[0] - 1)], x - float(i))


@wp.func
def random(key: int, sample: int, dimension: int) -> float:
  return path_rng.pcg(key, sample, dimension)


@wp.func
def pixel_key(pix: camera.Pixel, seed: int, sampler: path_rng.Sampler) -> int:
  if sampler.mode == wp.static(path_rng.IID):
    return seeds.shading_seed(seed, pix.worldid, pix.lens.adr, pix.px, pix.py, pix.width)
  camera_seed = wp.uint32(seed) ^ (wp.uint32(pix.worldid) * wp.uint32(0xB79F3ABB)) ^ wp.uint32(pix.lens.adr)
  return path_rng.pixel_index(sampler, wp.uint32(pix.px), wp.uint32(pix.height - 1 - pix.py), camera_seed)


@wp.func
def filtered_pixel(
  pix: camera.Pixel,
  seed: int,
  key: int,
  sample: int,
  table: wp.array1d[wp.float32],
  jitter: bool,
  sampler: path_rng.Sampler,
) -> camera.Pixel:
  """Assigns film and lens random dimensions without depending on launch or queue order."""
  if not jitter:
    u = path_rng.sample2(sampler, key, sample, 0)
    pix.jitter = wp.vec2(filter_offset(table, u[0]), -filter_offset(table, u[1]))
  else:
    # Cycles' optional pixel jitter shifts the entire image, instead of sampling each pixel filter.
    pix.jitter = wp.vec2(random(seed, 0, 0) - 0.5, random(seed, 0, 1) - 0.5)
  pix.lens_key = wp.uint32(wp.rand_init(key, sample * 0x1F123BB5 + 2)) | wp.uint32(1)
  return pix


@functools.cache
def make_path_camera():
  """Returns colour-ray generation with the same projection and clipping as the centre camera."""
  ray, cone = make_camera_dispatch()

  @wp.func
  def generate(
    cams: Cameras,
    cam_model: int,
    pix: camera.Pixel,
    seed: int,
    key: int,
    sample: int,
    table: wp.array1d[wp.float32],
    jitter: bool,
    sampler: path_rng.Sampler,
  ) -> tuple[wp.vec3, wp.vec3, float, float, float]:
    p = filtered_pixel(pix, seed, key, sample, table, jitter, sampler)
    origin, direction, tmax, _depth_axis = ray(cams, cam_model, p, 1, 0, 0)
    spread, width = cone(cams, cam_model, p, 1, 0, 0)
    return origin, direction, tmax, spread, width

  return generate
