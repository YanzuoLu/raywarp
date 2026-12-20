"""Separable screen-space Burley/Jimenez subsurface scattering (`settings.Post.sss_*`).

Applies a 2-pass (horizontal + vertical, 11-tap, bilinearly interpolated) separable
Christensen-Burley diffusion filter on scene-linear HDR diffuse radiance before bloom and tone
mapping, with a bilateral stop on planar depth and instance `seg` ID so light never bleeds across
object boundaries or depth discontinuities.

Pass 1 writes the full horizontal diffusion `H(hdr)` into a per-camera `(nworld, H * W)` scratch
buffer; Pass 2 computes `V(H(hdr))` and blends it against the original sharp `hdr` by `strength`.

Zero overhead when `strength == 0.0` (early return, zero launches). Every scratch buffer is
pre-allocated at construction so `apply` / `apply_flat` contain only fixed-shape device launches
(CUDA-graph capturable, no host readback).
"""

from __future__ import annotations

import math
from typing import Final, final

import numpy as np
import warp as wp

from raywarp.core.kernels.abi.structs import WANT_RGB, Lens
from raywarp.core.post.display.helpers import focal_length_y_px as _focal_length_y_px
from raywarp.core.post.display.helpers import unit_world as _unit_world

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# Number of taps in each 1D separable pass (symmetric around center tap 0).
SSS_TAPS: Final = 11
# Symmetric importance-sampled tap offsets (in units of the diffusion width).
_OFFSETS: Final = (-3.0, -2.0, -1.2, -0.65, -0.25, 0.0, 0.25, 0.65, 1.2, 2.0, 3.0)
# Maximum screen-space step radius [px] to bound filter footprint on extreme close-ups.
_MAX_RADIUS_PX: Final = 64.0
# Relative depth jump beyond which bilateral weight is hard-stopped.
_MAX_REL_DEPTH: Final = 0.15


def burley_profile(r: float, d: float) -> float:
  """1D separable Christensen-Burley (2015) kernel `(exp(-|r|/d) + exp(-|r|/(3d))) / (8 d)`.

  The 2D polar Jacobian `2 pi r` cancels `1 / r` in the 2D radial profile, leaving a smooth,
  unit-integral 1D diffusion lobe (`int_{-inf}^{+inf} burley_profile(r, d) dr == 1`).
  """
  r_abs = abs(r)
  d_safe = max(d, 1.0e-4)
  return float((np.exp(-r_abs / d_safe) + np.exp(-r_abs / (3.0 * d_safe))) / (8.0 * d_safe))


def burley_kernel_11(falloff: tuple[float, float, float]) -> np.ndarray[[11, 4], np.dtype[np.float32]]:
  """Computes 11-tap separable Burley diffusion weights `(w_r, w_g, w_b, offset)` normalized per
  RGB channel so energy is strictly conserved across uniform surfaces."""
  kernel = np.zeros((SSS_TAPS, 4), dtype=np.float32)
  # Trapezoidal integration spacing for non-uniform tap offsets.
  offs = np.asarray(_OFFSETS, dtype=np.float64)
  edges = np.empty(SSS_TAPS + 1, dtype=np.float64)
  edges[1:-1] = 0.5 * (offs[:-1] + offs[1:])
  edges[0] = offs[0] - 0.5 * (offs[1] - offs[0])
  edges[-1] = offs[-1] + 0.5 * (offs[-1] - offs[-2])
  widths = np.diff(edges)
  for c in range(3):
    d = max(float(falloff[c]), 1.0e-3)
    raw = np.array([burley_profile(float(o), d) * float(w) for o, w in zip(offs, widths, strict=True)], dtype=np.float64)
    raw /= max(float(raw.sum()), 1.0e-12)
    kernel[:, c] = raw.astype(np.float32)
  kernel[:, 3] = offs.astype(np.float32)
  return kernel


@wp.func(inline=True)
def _bilateral_weight(
  # In:
  z0: float,
  zn: float,
  seg0: int,
  segn: int,
  use_seg: int,
  depth_tol: float,
) -> float:
  """Bilateral stop weight in `[0, 1]`: 0 across distinct `seg` IDs or depth discontinuities."""
  if use_seg != 0 and segn != seg0:
    return 0.0
  if zn <= 0.0 or not wp.isfinite(zn):
    return 0.0
  dz = wp.abs(zn - z0)
  z_ref = wp.max(z0, 1.0e-4)
  if dz > wp.static(_MAX_REL_DEPTH) * z_ref:
    return 0.0
  sigma = wp.max(depth_tol * z_ref, 1.0e-5)
  r = dz / sigma
  return wp.exp(-0.5 * r * r)


@wp.func(inline=True)
def _mask_weight(m0: float, mn: float, use_mask: int) -> float:
  """Per-material SSS mask stop weight in `[0, 1]` for a neighbor tap.

  Returns 0 whenever the neighbor is non-SSS (`mn <= 0`), 1 on matching SSS materials
  (`mn == m0 > 0`), and `min(mn, m0) / max(mn, m0)` across differing SSS weights so non-SSS
  floors/backgrounds never bleed into SSS objects.
  """
  if use_mask == 0:
    return 1.0
  if mn <= 0.0:
    return 0.0
  return wp.min(mn, m0) / wp.max(mn, m0)


@wp.func(inline=True)
def _axis_pair(x: int, y: int, width: int, height: int, horizontal: int, off: float) -> tuple[int, int, int, int, float]:
  """Bracketing integer coords `(x0, y0, x1, y1)` and linear weight `frac` on the pass axis."""
  if horizontal != 0:
    pos = wp.clamp(float(x) + off, 0.0, float(width - 1))
    i0 = int(wp.floor(pos))
    return i0, y, wp.min(i0 + 1, width - 1), y, pos - float(i0)
  pos = wp.clamp(float(y) + off, 0.0, float(height - 1))
  j0 = int(wp.floor(pos))
  return x, j0, x, wp.min(j0 + 1, height - 1), pos - float(j0)


@wp.func(inline=True)
def _sss_fy_px(
  # In:
  fovy_deg: wp.array2d[float],
  lens: wp.array1d[Lens],
  intrinsics: wp.array2d[wp.vec4],
  w: int,
  cam: int,
  width: int,
  height: int,
  fy_fallback: float,
  use_fovy: int,
  use_lens: int,
) -> float:
  """Vertical focal length [px] from `lens`+`intrinsics`, `fovy_deg`, or `fy_fallback`."""
  if use_fovy == 0:
    return fy_fallback
  fovy = fovy_deg[w % fovy_deg.shape[0], cam]
  if use_lens != 0:
    return _focal_length_y_px(lens[cam], intrinsics[w % intrinsics.shape[0], cam % intrinsics.shape[1]], fovy, width, height)
  half_rad = wp.clamp(fovy, 1.0, 179.0) * wp.static(0.5 * math.pi / 180.0)
  return 0.5 * float(height) / wp.max(wp.tan(half_rad), 1.0e-4)


@wp.kernel
def _sss_pass_flat(  # noqa: PLR0915 (separable Burley SSS kernel with batched camera dispatch)
  # In:
  src: wp.array2d[wp.vec3],
  depth: wp.array2d[float],
  seg: wp.array2d[int],
  mask: wp.array2d[wp.uint8],
  fovy_deg: wp.array2d[float],
  lens: wp.array1d[Lens],
  intrinsics: wp.array2d[wp.vec4],
  kernel_w: wp.array1d[wp.vec4],
  worlds: wp.array1d[int],
  world_skip: wp.array1d[bool],
  src_adr: int,
  dst_adr: int,
  depth_adr: int,
  cam: int,
  width: int,
  height: int,
  horizontal: int,
  width_m: float,
  fy_fallback: float,
  depth_tol: float,
  use_seg: int,
  use_mask: int,
  use_fovy: int,
  use_lens: int,
  blend_strength: float,
  blend_orig: int,
  # Out:
  dst: wp.array2d[wp.vec3],
) -> None:
  """One separable 11-tap bilinear Burley SSS pass (H or V) on flat 2D linear HDR (`cam < 0`
  batches `-cam` uniform-resolution cameras over `(nunit * ncam, height, width)`)."""
  uc, y, x = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c_id = uc - unit * ncam
    c_adr = lens[c_id].adr
    t_adr = c_id * width * height
    s_adr = c_adr if src_adr < 0 else t_adr
    d_adr = c_adr if dst_adr < 0 else t_adr
    z_adr = c_adr
  else:
    unit = uc
    c_id = cam
    s_adr = src_adr
    d_adr = dst_adr
    z_adr = depth_adr
  w = _unit_world(worlds, unit)
  if w < 0 or (world_skip.shape[0] > 0 and world_skip[w % world_skip.shape[0]]):
    return
  if (cam < 0 or use_lens != 0) and (lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  pix = y * width + x
  sidx = s_adr + pix
  didx = d_adr + pix
  zidx = z_adr + pix
  center = src[w, sidx]
  z0 = depth[w, zidx]
  if z0 <= 0.0 or not wp.isfinite(z0):
    if blend_orig == 0:
      dst[w, didx] = center
    return
  m0 = float(1.0)
  if use_mask != 0:
    m0 = float(int(mask[w, zidx])) * wp.static(1.0 / 255.0)
    if m0 <= 0.0:
      if blend_orig == 0:
        dst[w, didx] = center
      return
  seg0 = seg[w, zidx] if use_seg != 0 else int(0)
  fy_px = _sss_fy_px(fovy_deg, lens, intrinsics, w, c_id, width, height, fy_fallback, use_fovy, use_lens)
  step_px = wp.min(width_m * fy_px / wp.max(z0, 1.0e-3), wp.static(_MAX_RADIUS_PX))
  if step_px < 0.25:
    if blend_orig == 0:
      dst[w, didx] = center
    return
  acc = wp.vec3(0.0)
  wsum = wp.vec3(0.0)
  for k in range(wp.static(SSS_TAPS)):
    kw = kernel_w[k]
    kw_rgb = wp.vec3(kw[0], kw[1], kw[2])
    if k == 5:
      acc = acc + wp.cw_mul(center, kw_rgb)
      wsum = wsum + kw_rgb
    else:
      nx0, ny0, nx1, ny1, frac = _axis_pair(x, y, width, height, horizontal, kw[3] * step_px)
      p_a = ny0 * width + nx0
      seg_a = seg[w, z_adr + p_a] if use_seg != 0 else seg0
      m_a = float(int(mask[w, z_adr + p_a])) * wp.static(1.0 / 255.0) if use_mask != 0 else 1.0
      w_a = kw_rgb * (
        (1.0 - frac)
        * _bilateral_weight(z0, depth[w, z_adr + p_a], seg0, seg_a, use_seg, depth_tol)
        * _mask_weight(m0, m_a, use_mask)
      )
      acc = acc + wp.cw_mul(src[w, s_adr + p_a], w_a)
      wsum = wsum + w_a
      if frac > 0.0:
        p_b = ny1 * width + nx1
        seg_b = seg[w, z_adr + p_b] if use_seg != 0 else seg0
        m_b = float(int(mask[w, z_adr + p_b])) * wp.static(1.0 / 255.0) if use_mask != 0 else 1.0
        w_b = kw_rgb * (
          frac
          * _bilateral_weight(z0, depth[w, z_adr + p_b], seg0, seg_b, use_seg, depth_tol)
          * _mask_weight(m0, m_b, use_mask)
        )
        acc = acc + wp.cw_mul(src[w, s_adr + p_b], w_b)
        wsum = wsum + w_b
  blurred = wp.vec3(
    acc[0] / wp.max(wsum[0], 1.0e-6),
    acc[1] / wp.max(wsum[1], 1.0e-6),
    acc[2] / wp.max(wsum[2], 1.0e-6),
  )
  if blend_orig != 0:
    orig = dst[w, didx]
    t = wp.clamp(blend_strength * m0, 0.0, 1.0)
    dst[w, didx] = orig + (blurred - orig) * t
  else:
    dst[w, didx] = blurred


FLAT_KERNELS: Final[tuple[wp.Kernel, ...]] = (_sss_pass_flat,)


@wp.kernel
def _quantize_mask_u8(
  # In:
  src: wp.array2d[float],
  # Out:
  dst: wp.array2d[wp.uint8],
):
  """Quantizes a float `[0, 1]` SSS mask to uint8 `[0, 255]` directly on-device (zero D2H sync)."""
  w, i = wp.tid()
  dst[w, i] = wp.uint8(wp.rint(wp.clamp(src[w, i], 0.0, 1.0) * 255.0))


@final
class SeparableSSS:
  """Pre-allocated, CUDA-graph-capturable 2-pass (H+V, 11-tap) separable Burley SSS filter."""

  def __init__(self, device: wp.DeviceLike, nworld: int, width: int, height: int, *, ncam: int = 1) -> None:
    """Allocates per-camera (or batched `ncam`-camera) scratch buffers on `device`."""
    if nworld < 1 or width < 1 or height < 1 or ncam < 1:
      raise ValueError(f"SSS dimensions must be positive, got ({nworld}, {height}, {width}, ncam={ncam})")
    self.device = wp.get_device(device)
    self.nworld = nworld
    self.width = width
    self.height = height
    self.ncam = ncam
    self._temp_flat: wp.array[wp.vec3, [int, int]] = wp.zeros(
      (nworld, ncam * height * width), dtype=wp.vec3, device=self.device
    )
    self._no_seg_flat: wp.array[int, [int, int]] = wp.zeros((1, 1), dtype=int, device=self.device)
    self._no_mask_flat: wp.array[wp.uint8, [int, int]] = wp.zeros((1, 1), dtype=wp.uint8, device=self.device)
    self._no_fovy: wp.array[float, [int, int]] = wp.zeros((1, 1), dtype=float, device=self.device)
    self._no_lens: wp.array[Lens, [int]] = wp.zeros(1, dtype=Lens, device=self.device)
    self._no_intrinsics: wp.array[wp.vec4, [int, int]] = wp.zeros((1, 1), dtype=wp.vec4, device=self.device)
    self._no_worlds: wp.array[int, [int]] = wp.zeros(0, dtype=int, device=self.device)
    self._no_skip: wp.array[bool, [int]] = wp.zeros(1, dtype=bool, device=self.device)
    self._falloff: tuple[float, float, float] | None = None
    self._kernel_w: wp.array[wp.vec4, [int]] = wp.zeros(SSS_TAPS, dtype=wp.vec4, device=self.device)
    self._mask_u8: wp.array[wp.uint8, [int, int]] | None = None

  def _ensure_kernel(self, falloff: tuple[float, float, float]) -> wp.array[wp.vec4, [int]]:
    """Uploads the 11-tap Burley kernel weights when `falloff` changes."""
    if self._falloff != falloff:
      self._falloff = falloff
      self._kernel_w.assign(burley_kernel_11(falloff))
    return self._kernel_w

  def apply(
    self,
    hdr: wp.array[wp.vec3, [int, int, int]],
    depth: wp.array[float, [int, int, int]],
    *,
    seg: wp.array[int, [int, int, int]] | None = None,
    mask: wp.array[float, [int, int, int]] | None = None,
    strength: float = 1.0,
    width_m: float = 0.015,
    falloff: tuple[float, float, float] = (1.0, 0.37, 0.3),
    fy_px: float | None = None,
    depth_tol: float = 0.02,
  ) -> None:
    """Applies 2-pass (H+V, 11-tap) separable Burley SSS in-place to 3D linear HDR `hdr` via
    `apply_flat`."""
    if strength <= 0.0:
      return
    flat_shape = (self.nworld, self.height * self.width)
    mask_u8: wp.array[wp.uint8, [int, int]] | None = None
    if mask is not None:
      if self._mask_u8 is None:
        self._mask_u8 = wp.empty(flat_shape, dtype=wp.uint8, device=self.device)
      src_mask = mask if mask.device == self.device else mask.to(self.device)
      wp.launch(
        _quantize_mask_u8,
        dim=flat_shape,
        inputs=[src_mask.reshape(flat_shape)],
        outputs=[self._mask_u8],
        device=self.device,
      )
      mask_u8 = self._mask_u8
    self.apply_flat(
      hdr.reshape(flat_shape),
      depth.reshape(flat_shape),
      0,
      seg=None if seg is None else seg.reshape(flat_shape),
      mask=mask_u8,
      strength=strength,
      width_m=width_m,
      falloff=falloff,
      fy_px=fy_px,
      depth_tol=depth_tol,
    )

  def apply_flat(
    self,
    hdr: wp.array[wp.vec3, [int, int]],
    depth: wp.array[float, [int, int]],
    adr: int,
    *,
    seg: wp.array[int, [int, int]] | None = None,
    mask: wp.array[wp.uint8, [int, int]] | None = None,
    fovy_deg: wp.array[float, [int, int]] | None = None,
    lens: wp.array[Lens, [int]] | None = None,
    intrinsics: wp.array[wp.vec4, [int, int]] | None = None,
    cam: int = 0,
    strength: float = 1.0,
    width_m: float = 0.015,
    falloff: tuple[float, float, float] = (1.0, 0.37, 0.3),
    fy_px: float | None = None,
    depth_tol: float = 0.02,
    worlds: wp.array[int, [int]] | None = None,
    world_skip: wp.array[bool, [int]] | None = None,
    nunit: int | None = None,
  ) -> None:
    """Applies 2-pass (H+V, 11-tap) separable Burley SSS in-place to flat 2D linear HDR `hdr`."""
    if strength <= 0.0:
      return
    kw = self._ensure_kernel(falloff)
    fy_fb = float(self.height) if fy_px is None else float(fy_px)
    seg_arr = self._no_seg_flat if seg is None else seg
    mask_arr = self._no_mask_flat if mask is None else mask
    fovy_arr = self._no_fovy if fovy_deg is None else fovy_deg
    lens_arr = self._no_lens if lens is None else lens
    intr_arr = self._no_intrinsics if intrinsics is None else intrinsics
    w_arr = self._no_worlds if worlds is None else worlds
    skip_arr = self._no_skip if world_skip is None else world_skip
    n_u = (w_arr.shape[0] or self.nworld) if nunit is None else nunit
    use_seg = 0 if seg is None else 1
    use_mask = 0 if mask is None else 1
    use_fovy = 0 if fovy_deg is None else 1
    use_lens = 1 if (lens is not None and intrinsics is not None) else 0
    n_rows = n_u * (-cam) if cam < 0 else n_u
    dim = (n_rows, self.height, self.width)
    p1_src_adr = -1 if cam < 0 else adr
    p1_dst_adr = 0
    p2_src_adr = 0
    p2_dst_adr = -1 if cam < 0 else adr
    # Pass 1: Read camera slice `adr` of `hdr`, write `H(hdr)` into `_temp_flat`.
    wp.launch(
      _sss_pass_flat,
      dim=dim,
      inputs=[
        hdr,
        depth,
        seg_arr,
        mask_arr,
        fovy_arr,
        lens_arr,
        intr_arr,
        kw,
        w_arr,
        skip_arr,
        p1_src_adr,
        p1_dst_adr,
        adr,
        cam,
        self.width,
        self.height,
        1,
        float(width_m),
        fy_fb,
        float(depth_tol),
        use_seg,
        use_mask,
        use_fovy,
        use_lens,
        1.0,
        0,
      ],
      outputs=[self._temp_flat],
      device=self.device,
    )
    # Pass 2: Read `H(hdr)` from `_temp_flat`, blend `V(H(hdr))` onto original `hdr`.
    wp.launch(
      _sss_pass_flat,
      dim=dim,
      inputs=[
        self._temp_flat,
        depth,
        seg_arr,
        mask_arr,
        fovy_arr,
        lens_arr,
        intr_arr,
        kw,
        w_arr,
        skip_arr,
        p2_src_adr,
        p2_dst_adr,
        adr,
        cam,
        self.width,
        self.height,
        0,
        float(width_m),
        fy_fb,
        float(depth_tol),
        use_seg,
        use_mask,
        use_fovy,
        use_lens,
        float(strength),
        1,
      ],
      outputs=[hdr],
      device=self.device,
    )
