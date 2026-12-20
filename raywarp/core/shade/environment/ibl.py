"""Helpers of lighting by environment maps (image-based lighting): GGX importance sampling and
the precomputed DFG table of the split-sum approximation (Filament / Karis 2013).

`hammersley` / `importance_sample_ggx` sample the GGX lobe of the prefiltered stacks (`envmap.py`;
the offline generator of the tables uses the same sampling). The DFG and cloth tables are shipped
as package data, uploaded as textures and sampled per hit (`sample_dfg`, `sample_cloth`).
"""

from __future__ import annotations

import functools
import importlib.resources
from typing import TYPE_CHECKING, Final

import numpy as np
import warp as wp

from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.shade.materials.texture import tex2d_f1, tex2d_f4

if TYPE_CHECKING:
  from raywarp._base.dims import AnyRank

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# The DFG table shipped in the package data (`dfg_table`), its size per axis and samples per texel.
DFG_FILE: Final = "dfg_lut.npz"
DFG_LUT_SIZE: Final = 128
DFG_LUT_SAMPLES: Final = 65536
# Samples per texel of the cloth (Charlie / Neubelt) table (Filament cmgen's 4096).
CLOTH_LUT_SAMPLES: Final = 4096
# Endpoint-aligned UV mapping for `dfg_multiscatter_table`: texel 0 at 0.0, texel N-1 at 1.0.
_DFG_UV_SCALE: Final = float(DFG_LUT_SIZE - 1) / float(DFG_LUT_SIZE)
_DFG_UV_BIAS: Final = 0.5 / float(DFG_LUT_SIZE)


# Bit-reversal masks as typed constants: a bare literal above INT32_MAX would first be emitted as an
# int32 by Warp's code generator (a narrowing conversion the C++ compiler warns about).
_MASK_1: Final = wp.constant(wp.uint32(0x55555555))
_MASK_1_HI: Final = wp.constant(wp.uint32(0xAAAAAAAA))
_MASK_2: Final = wp.constant(wp.uint32(0x33333333))
_MASK_2_HI: Final = wp.constant(wp.uint32(0xCCCCCCCC))
_MASK_4: Final = wp.constant(wp.uint32(0x0F0F0F0F))
_MASK_4_HI: Final = wp.constant(wp.uint32(0xF0F0F0F0))
_MASK_8: Final = wp.constant(wp.uint32(0x00FF00FF))
_MASK_8_HI: Final = wp.constant(wp.uint32(0xFF00FF00))


@wp.func
def hammersley(
  # In:
  i: wp.int32,
  inv_n: wp.float32,
) -> wp.vec2:
  """Point `i` of the Hammersley set of 1 / inv_n points (radical inverse in base 2)."""
  bits = wp.uint32(i)
  bits = (bits << wp.uint32(16)) | (bits >> wp.uint32(16))
  bits = ((bits & _MASK_1) << wp.uint32(1)) | ((bits & _MASK_1_HI) >> wp.uint32(1))
  bits = ((bits & _MASK_2) << wp.uint32(2)) | ((bits & _MASK_2_HI) >> wp.uint32(2))
  bits = ((bits & _MASK_4) << wp.uint32(4)) | ((bits & _MASK_4_HI) >> wp.uint32(4))
  bits = ((bits & _MASK_8) << wp.uint32(8)) | ((bits & _MASK_8_HI) >> wp.uint32(8))
  return wp.vec2(wp.float32(i) * inv_n, wp.float32(bits) * wp.static(1.0 / 4294967296.0))


@wp.func
def importance_sample_ggx(
  # In:
  u: wp.vec2,
  alpha: wp.float32,
) -> wp.vec3:
  """Half vector around +z distributed as D(h) (h · n)."""
  a2 = alpha * alpha
  phi = wp.static(2.0 * wp.pi) * u[0]
  cos_theta2 = (1.0 - u[1]) / (1.0 + (a2 - 1.0) * u[1])
  cos_theta = wp.sqrt(cos_theta2)
  sin_theta = wp.sqrt(wp.max(1.0 - cos_theta2, 0.0))
  return wp.vec3(sin_theta * wp.cos(phi), sin_theta * wp.sin(phi), cos_theta)


@functools.cache
def dfg_table() -> np.ndarray[[int, int, 2], np.dtype[np.float32]]:
  """Filament's multiscatter DFG table (DFG_LUT_SIZE, DFG_LUT_SIZE, 2) indexed [perceptual
  roughness, NoV], shipped as package data (`tools/make_dfg_lut.py` computes it).

  Channel x = ∫ V·Fc, channel y = ∫ V, so the specular albedo is mix(x, y, f0) and the
  multiscatter compensation is 1 + f0 (1 / y − 1).
  """
  return _packaged("dfg")


@functools.cache
def cloth_table() -> np.ndarray[[int, int], np.dtype[np.float32]]:
  """The sheen lobe's directional albedo int D_Charlie V_Neubelt NoL (DFG_LUT_SIZE, DFG_LUT_SIZE)
  indexed [sqrt(Charlie α), NoV] (`tools/make_dfg_lut.py`): Filament's cloth DG channel,
  kept in its own texture so that kernels without the fuzz lobe sample the same two-channel
  table."""
  return _packaged("cloth")


def _packaged(name: str) -> AnyRank[np.float32]:
  """Array `name` of the package's table file (`DFG_FILE`), contiguous float32."""
  with importlib.resources.as_file(importlib.resources.files("raywarp.data") / DFG_FILE) as path:
    return np.ascontiguousarray(np.load(path)[name], np.float32)


def cloth_texture(device: wp.Device) -> wp.Texture2D:
  """The cloth DG table as a bilinear 1-channel texture on `device`, sampled at (NoV, sqrt(α))."""
  return bake_cache.table_texture("cloth_dg", cloth_table, device)


@wp.func
def sample_cloth(
  # Model:
  cloth_lut: wp.Texture2D,
  # In:
  nov: wp.float32,
  alpha: wp.float32,
) -> wp.float32:
  """The sheen lobe's directional albedo E_fuzz(NoV, α) (`cloth_table`), bilinear."""
  return tex2d_f1(cloth_lut, nov, wp.sqrt(wp.max(alpha, 0.0)))


def piecewise_linear_hemisphere_avg(row: np.ndarray[[int], np.dtype[np.float64]]) -> float:
  """Exact hemispherical cosine-weighted average `2 * int_0^1 E(mu) * mu dmu` of an
  endpoint-aligned piecewise-linear directional albedo row `row[0..N-1]` spanning `mu in [0, 1]`.

  Follows Adobe OpenPBR 1.1 / `mutracer` (`decodeOpenPbrEnergyLut.ts`): integrating each linear
  segment `[i*h, (i+1)*h]` analytically guarantees the compensation lobe's hemispherical average
  matches the linearly interpolated LUT lookup to machine precision."""
  n = int(row.shape[0])
  h = 1.0 / float(n - 1)
  a = row[:-1]
  b = row[1:]
  i = np.arange(n - 1).astype(np.float64)
  return float(np.sum(h * (i * h * (a + b) + h * (a + 2.0 * b) / 3.0)))


def _alpha1_dfg_row(nov_grid: np.ndarray[[int], np.dtype[np.float64]]) -> tuple[
  np.ndarray[[int], np.dtype[np.float64]], np.ndarray[[int], np.dtype[np.float64]]
]:
  """Exact `(dfg_x, dfg_y)` at `perceptual_roughness = 1.0` (`alpha = 1.0`) over `nov_grid`:
  at `alpha = 1`, `D = 1/pi` and `V_Smith = 0.5 / (nov + nol)`, giving closed-form
  `y(nov) = 1 - nov * ln(1 + 1/nov)` and high-accuracy quadrature for `x = int V * (1 - VoH)^5`."""
  nv_safe = np.maximum(nov_grid, 1.0e-12)
  y = np.where(nov_grid > 0.0, 1.0 - nv_safe * np.log1p(1.0 / nv_safe), 1.0)
  m_l, m_p = 64, 32
  nol_q = ((np.arange(m_l).astype(np.float64) + 0.5) / float(m_l))[:, None, None]
  sin_l = np.sqrt(1.0 - nol_q * nol_q)
  phi_q = ((np.arange(m_p).astype(np.float64) + 0.5) / float(m_p) * np.pi)[None, :, None]
  cos_p = np.cos(phi_q)
  nv = nov_grid[None, None, :]
  sv = np.sqrt(np.maximum(1.0 - nv * nv, 0.0))
  v_dot_l = sv * sin_l * cos_p + nv * nol_q
  voh = np.sqrt(np.maximum(0.5 * (1.0 + v_dot_l), 0.0))
  fc = (1.0 - voh) ** 5
  w_l = nol_q / np.maximum(nv + nol_q, 1.0e-12)
  x = np.mean(w_l * fc, axis=(0, 1))
  x[0] = float(np.mean(fc[:, :, 0]))
  return x, y


@functools.cache
def dfg_multiscatter_table() -> np.ndarray[[int, int, 4], np.dtype[np.float32]]:
  """Endpoint-aligned `(DFG_LUT_SIZE, DFG_LUT_SIZE, 4)` float32 Adobe OpenPBR 1.1 energy LUT.

  Spans exact `[0, 1]` on both `(perceptual_roughness, NoV)` axes:
  - channel 0 (`x`): single-scatter Fresnel integral `int V * (1 - VoH)^5`
  - channel 1 (`y`): single-scatter white-conductor directional albedo `E_ss = int V`
  - channel 2 (`z`): exact piecewise-linear hemispherical average `E_avg_y(pr) = 2 int E_ss mu dmu`
  - channel 3 (`w`): exact piecewise-linear hemispherical average `E_avg_x(pr) = 2 int x mu dmu`

  Built once from the shipped `dfg_table()` with exact `pr = 0` mirror and `pr = 1` closed-form
  boundary rows so white-furnace error stays < 0.5% across all roughnesses including `r = 1.0`."""
  raw = dfg_table().astype(np.float64)
  n = int(raw.shape[0])
  grid = np.linspace(0.0, 1.0, n, dtype=np.float64)
  # Resample interior `(j+0.5)/n` texels onto endpoint-aligned `0..1` coordinates cleanly.
  src_coords = grid * float(n) - 0.5
  i0 = np.clip(np.floor(src_coords).astype(np.int64), 0, n - 2)
  t = src_coords - i0.astype(np.float64)
  # Bilinear resampling (linear extrapolation by at most 0.5 texel at edges `0` and `1`).
  t_r = t[:, None, None]
  t_c = t[None, :, None]
  r0 = raw[i0][:, i0] * (1.0 - t_c) + raw[i0][:, i0 + 1] * t_c
  r1 = raw[i0 + 1][:, i0] * (1.0 - t_c) + raw[i0 + 1][:, i0 + 1] * t_c
  xy = r0 * (1.0 - t_r) + r1 * t_r
  # Exact boundary rows: pr = 0 (mirror: E_ss = 1, Fc = (1 - NoV)^5) and pr = 1 (alpha = 1).
  xy[0, :, 0] = (1.0 - grid) ** 5
  xy[0, :, 1] = 1.0
  x_r1, y_r1 = _alpha1_dfg_row(grid)
  xy[-1, :, 0] = x_r1
  xy[-1, :, 1] = y_r1
  xy = np.clip(xy, 0.0, 1.0)
  out = np.empty((n, n, 4), dtype=np.float32)
  out[..., 0] = xy[..., 0]
  out[..., 1] = xy[..., 1]
  for j in range(n):
    out[j, :, 2] = piecewise_linear_hemisphere_avg(xy[j, :, 1])
    out[j, :, 3] = piecewise_linear_hemisphere_avg(xy[j, :, 0])
  return np.ascontiguousarray(out, np.float32)


def dfg_texture(device: wp.Device) -> wp.Texture2D:
  """The 4-channel OpenPBR 1.1 multi-scattering DFG table as a bilinear texture on `device`,
  sampled at `(NoV, perceptual roughness)` via `sample_dfg_ms` / `sample_dfg` (cached)."""
  return bake_cache.table_texture("dfg_openpbr_ms_v1", dfg_multiscatter_table, device)


@wp.func
def sample_dfg_ms(
  # Model:
  dfg_lut: wp.Texture2D,
  # In:
  nov: wp.float32,
  perceptual_roughness: wp.float32,
) -> wp.vec4:
  """`(int V Fc, int V, E_avg_y, E_avg_x)` at `(NoV, perceptual roughness)` with exact `[0, 1]`
  endpoint mapping in a single 4-channel bilinear texture fetch."""
  u = wp.clamp(nov, 0.0, 1.0) * wp.static(_DFG_UV_SCALE) + wp.static(_DFG_UV_BIAS)
  v = wp.clamp(perceptual_roughness, 0.0, 1.0) * wp.static(_DFG_UV_SCALE) + wp.static(_DFG_UV_BIAS)
  return tex2d_f4(dfg_lut, u, v)


@wp.func
def sample_dfg(
  # Model:
  dfg_lut: wp.Texture2D,
  # In:
  nov: wp.float32,
  perceptual_roughness: wp.float32,
) -> wp.vec2:
  """`(int V Fc, int V)` at `(NoV, perceptual roughness)`, bilinear."""
  v = sample_dfg_ms(dfg_lut, nov, perceptual_roughness)
  return wp.vec2(v[0], v[1])
