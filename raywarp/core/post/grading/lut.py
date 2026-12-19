"""On-the-fly 3D Color Grading LUT post-processing (`.cube` parser, procedural presets, and
GPU tetrahedral 3D LUT interpolation).

Table layout convention:
  A 3D LUT of grid size `N` is a float32 array of shape `(N, N, N, 3)` indexed as `table[b, g, r]`
  (equivalently R varies fastest, then G, then B — matching the Adobe `.cube` 1.0 file order
  directly without transposing). A batched multi-world LUT bank has shape `(M, N, N, N, 3)` where
  world `w` indexes LUT `w % M` (or an explicit per-world index table).

GPU execution:
  `sample_lut_3d_tetrahedral` implements exact 6-tetrahedra interpolation (4 corner lookups per
  pixel). `Lut3DPass` owns persistent GPU buffers on the renderer's device so swapping LUTs of the
  same `(M, N)` or changing `strength` / domain writes in place without reallocating or
  invalidating captured CUDA graphs.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, SupportsFloat, SupportsInt, final

import numpy as np
import warp as wp

from raywarp.core.kernels.abi.output_layout import (
  OUT_CHW8,
  OUT_CHW16,
  OUT_LUMINANCE,
  OUT_RGB8,
  OUT_RGBA,
)
from raywarp.core.kernels.abi.structs import (
  WANT_RGB,
  Lens,
  OutputArrays,
  f16s,
  rgb8s,
  skipped,
  u8s,
  u32s,
)
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.pipeline.platform.device import launch_bands
from raywarp.core.post.grading import color

if TYPE_CHECKING:
  from raywarp._base.dims import AnyDeviceArray, AnyHostArray

type Lut3DTable = np.ndarray[[int, int, int, 3], np.dtype[np.float32]]
type Lut3DFlat = np.ndarray[[int, int, 3], np.dtype[np.float32]]

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# Grid edge bounds of a 3D LUT (Adobe Cube LUT Specification 1.0: 2 <= N <= 256).
MIN_LUT_SIZE: Final = 2
MAX_LUT_SIZE: Final = 256
# Default preset grid size (DaVinci Resolve / OCIO standard).
DEFAULT_LUT_SIZE: Final = 33
# Maximum `.cube` file size accepted by `load_cube_lut` (64 MiB; well above a 129^3 LUT).
MAX_CUBE_FILE_BYTES: Final = 64 * 1024 * 1024
# Fewest pixels per CPU band (`device.launch_bands`; one launch on a GPU).
_LUT_BAND: Final = 4096

# Available built-in procedural 3D LUT preset names.
LUT_PRESETS: Final[tuple[str, ...]] = (
  "identity",
  "filmic",
  "warm",
  "cool",
  "high_contrast",
  "vintage",
  "bleach_bypass",
  "robotics_night",
)

# 3D LUT input color space codes (`Lut3DParams.input_space`).
type LutInputSpace = Literal["display", "log_hdr"]
LUT_SPACE_DISPLAY: Final = 0
LUT_SPACE_LOG_HDR: Final = 1
LUT_INPUT_SPACES: Final[tuple[str, ...]] = ("display", "log_hdr")
_LUT_SPACE_CODE: Final[dict[str, int]] = {"display": LUT_SPACE_DISPLAY, "log_hdr": LUT_SPACE_LOG_HDR}


@final
@dataclasses.dataclass(frozen=True, slots=True)
class CubeLUT:
  """Parsed Adobe `.cube` 3D LUT.

  Attributes:
    table: `(N, N, N, 3)` contiguous float32 array indexed as `[b, g, r]` (R varies fastest,
      then G, then B).
    domain_min: `(r, g, b)` input domain lower bound (default `(0.0, 0.0, 0.0)`).
    domain_max: `(r, g, b)` input domain upper bound (default `(1.0, 1.0, 1.0)`).
    title: optional `TITLE` metadata from the `.cube` header.
  """

  table: Lut3DTable
  domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
  domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
  title: str = ""

  @property
  def size(self) -> int:
    """Grid edge length `N` of the `N x N x N` 3D LUT."""
    return int(self.table.shape[0])


def _validate_lut_path(path: str | Path) -> Path:
  """Validates a `.cube` file path and rejects path traversal (`..`) and NUL bytes."""
  if not isinstance(path, (str, Path)):
    raise TypeError(f"LUT path must be str or Path, got {type(path).__name__}")
  raw = str(path)
  if not raw or not raw.strip() or "\x00" in raw:
    raise ValueError(f"invalid LUT path: {path!r}")
  p = Path(path)
  if ".." in p.parts:
    raise ValueError(f"path traversal ('..') is not allowed in LUT path: {path!r}")
  return p


def _validate_size(size: object) -> int:
  """Validates a 3D LUT cube edge length `N` in `[MIN_LUT_SIZE, MAX_LUT_SIZE]`."""
  if isinstance(size, bool) or not (isinstance(size, (int, np.integer)) and isinstance(size, SupportsInt)):
    raise ValueError(f"LUT size must be an integer, got {size!r}")
  n = size if isinstance(size, int) else int(size)
  if not (MIN_LUT_SIZE <= n <= MAX_LUT_SIZE):
    raise ValueError(f"LUT size must be in [{MIN_LUT_SIZE}, {MAX_LUT_SIZE}], got {n}")
  return n


def _validate_domain(
  domain_min: tuple[float, float, float],
  domain_max: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
  """Validates `(domain_min, domain_max)` as finite RGB triples with `min < max` per channel."""
  if len(domain_min) != 3 or len(domain_max) != 3:
    raise ValueError("LUT domain_min and domain_max must be 3-tuples")
  lo = (float(domain_min[0]), float(domain_min[1]), float(domain_min[2]))
  hi = (float(domain_max[0]), float(domain_max[1]), float(domain_max[2]))
  for c in range(3):
    if not (math.isfinite(lo[c]) and math.isfinite(hi[c])):
      raise ValueError(f"LUT domain bounds must be finite, got min={lo}, max={hi}")
    if not lo[c] < hi[c]:
      raise ValueError(f"LUT domain_min must be strictly less than domain_max, got min={lo}, max={hi}")
  return lo, hi


def _parse_rgb_directive(parts: list[str], keyword: str, lineno: int) -> tuple[float, float, float]:
  """Parses a 3-float `.cube` header directive (`DOMAIN_MIN` / `DOMAIN_MAX`)."""
  if len(parts) != 4:
    raise ValueError(f"{keyword} expects 3 values at line {lineno}, got {len(parts) - 1}")
  try:
    vals = (float(parts[1]), float(parts[2]), float(parts[3]))
  except ValueError as err:
    raise ValueError(f"invalid float in {keyword} at line {lineno}") from err
  if not all(math.isfinite(v) for v in vals):
    raise ValueError(f"non-finite value in {keyword} at line {lineno}")
  return vals


def _parse_title(rest: str) -> str:
  """Extracts the title from a `TITLE` line, ignoring trailing `#` comments outside quotes."""
  if rest.startswith('"'):
    end = rest.find('"', 1)
    return rest[1:end] if end > 0 else rest[1:]
  return rest.split("#", 1)[0].strip() if "#" in rest else rest


def _parse_input_range(
  parts: list[str],
  domain_min: tuple[float, float, float] | None,
  domain_max: tuple[float, float, float] | None,
  lineno: int,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
  """Parses a Resolve/Iridas `LUT_3D_INPUT_RANGE lo hi` directive."""
  if domain_min is not None or domain_max is not None:
    raise ValueError(f"duplicate LUT_3D_INPUT_RANGE / DOMAIN at line {lineno}")
  if len(parts) != 3:
    raise ValueError(f"LUT_3D_INPUT_RANGE expects 2 floats at line {lineno}, got {len(parts) - 1}")
  try:
    lo_v, hi_v = float(parts[1]), float(parts[2])
  except ValueError as err:
    raise ValueError(f"invalid LUT_3D_INPUT_RANGE at line {lineno}") from err
  if not (math.isfinite(lo_v) and math.isfinite(hi_v)):
    raise ValueError(f"non-finite LUT_3D_INPUT_RANGE at line {lineno}")
  return (lo_v, lo_v, lo_v), (hi_v, hi_v, hi_v)


def _parse_domain_bound(
  parts: list[str],
  name: str,
  current: tuple[float, float, float] | None,
  lineno: int,
) -> tuple[float, float, float]:
  """Parses a `DOMAIN_MIN` or `DOMAIN_MAX` line, rejecting duplicates."""
  if current is not None:
    raise ValueError(f"duplicate {name} at line {lineno}")
  return _parse_rgb_directive(parts, name, lineno)


def _parse_cube_header_and_rows(
  text: str,
) -> tuple[str, int | None, tuple[float, float, float] | None, tuple[float, float, float] | None, list[str]]:
  """Splits a `.cube` file into header metadata and raw RGB data lines."""
  title = ""
  size: int | None = None
  domain_min: tuple[float, float, float] | None = None
  domain_max: tuple[float, float, float] | None = None
  data_lines: list[str] = []

  for lineno, raw in enumerate(text.splitlines(), 1):
    line = raw.strip()
    if not line or line.startswith("#"):
      continue
    if line.startswith("TITLE") and (len(line) == 5 or line[5].isspace()):
      title = _parse_title(line[5:].strip())
      continue
    if "#" in line:
      line = line.split("#", 1)[0].strip()
      if not line:
        continue
    parts = line.split()
    head = parts[0]
    if head == "LUT_1D_SIZE":
      raise ValueError(f"1D .cube LUTs (LUT_1D_SIZE) are not supported (line {lineno}); expected LUT_3D_SIZE")
    if head == "LUT_3D_SIZE":
      size = _parse_size_directive(parts, size, lineno)
    elif head == "DOMAIN_MIN":
      domain_min = _parse_domain_bound(parts, "DOMAIN_MIN", domain_min, lineno)
    elif head == "DOMAIN_MAX":
      domain_max = _parse_domain_bound(parts, "DOMAIN_MAX", domain_max, lineno)
    elif head == "LUT_3D_INPUT_RANGE":
      domain_min, domain_max = _parse_input_range(parts, domain_min, domain_max, lineno)
    elif head.lower() in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
      raise ValueError(f"non-finite RGB entry at line {lineno}")
    elif head[0].isalpha():
      raise ValueError(f"unsupported .cube directive {head!r} at line {lineno}")
    else:
      if len(parts) != 3:
        raise ValueError(f"expected 3 RGB floats at line {lineno}, got {len(parts)}")
      data_lines.append(line)
  return title, size, domain_min, domain_max, data_lines


def _parse_size_directive(parts: list[str], current: int | None, lineno: int) -> int:
  """Parses a `LUT_3D_SIZE N` header line."""
  if current is not None:
    raise ValueError(f"duplicate LUT_3D_SIZE at line {lineno}")
  if len(parts) != 2:
    raise ValueError(f"LUT_3D_SIZE expects 1 integer at line {lineno}, got {len(parts) - 1}")
  try:
    parsed = int(parts[1])
  except ValueError as err:
    raise ValueError(f"invalid LUT_3D_SIZE {parts[1]!r} at line {lineno}") from err
  return _validate_size(parsed)


def load_cube_lut(path: str | Path) -> CubeLUT:
  """Parses an Adobe `.cube` 3D LUT file into a `CubeLUT` (`(N, N, N, 3)` float32, `[b, g, r]`).

  Supports `TITLE`, `LUT_3D_SIZE`, `DOMAIN_MIN`, `DOMAIN_MAX`, `#` comments and blank lines.
  Standard Adobe `.cube` order has R varying fastest, then G, then B; the returned `table` has
  shape `(N, N, N, 3)` indexed as `table[b, g, r]`.

  Raises:
    TypeError: for a non-path argument.
    FileNotFoundError: when `path` does not exist.
    ValueError: for path traversal (`..`), 1D LUTs, invalid sizes, malformed lines, non-finite
      entries or an entry count not equal to `N^3`.
  """
  p = _validate_lut_path(path)
  if not p.exists():
    raise FileNotFoundError(f"LUT file not found: {p}")
  if not p.is_file():
    raise ValueError(f"LUT path is not a regular file: {p}")
  try:
    size_bytes = p.stat().st_size
  except OSError as err:
    raise ValueError(f"failed to stat .cube LUT {p}: {err}") from err
  if size_bytes > MAX_CUBE_FILE_BYTES:
    raise ValueError(f".cube LUT file {p} is too large ({size_bytes} bytes > limit {MAX_CUBE_FILE_BYTES} bytes)")
  try:
    raw_bytes = p.read_bytes()
  except OSError as err:
    raise ValueError(f"failed to read .cube LUT {p}: {err}") from err
  try:
    text = raw_bytes.decode("utf-8-sig")
  except UnicodeDecodeError:
    text = raw_bytes.decode("latin-1")

  title, size, domain_min, domain_max, data_lines = _parse_cube_header_and_rows(text)
  if size is None:
    raise ValueError(f"missing LUT_3D_SIZE in .cube file: {p}")
  lo, hi = _validate_domain(
    domain_min if domain_min is not None else (0.0, 0.0, 0.0),
    domain_max if domain_max is not None else (1.0, 1.0, 1.0),
  )
  expected = size * size * size
  if len(data_lines) != expected:
    raise ValueError(f"expected {expected} RGB entries for LUT_3D_SIZE {size}, got {len(data_lines)}")

  flat = np.fromstring(" ".join(data_lines), dtype=np.float32, sep=" ")
  if flat.size != expected * 3:
    raise ValueError(f"malformed numeric entry in .cube file {p}: parsed {flat.size} floats, expected {expected * 3}")
  if not np.isfinite(flat).all():
    raise ValueError(f"non-finite RGB entry in .cube file: {p}")
  table = np.ascontiguousarray(flat.reshape(size, size, size, 3), dtype=np.float32)
  return CubeLUT(table=table, domain_min=lo, domain_max=hi, title=title)


def save_cube_lut(
  path: str | Path,
  lut: AnyHostArray | CubeLUT,
  *,
  title: str | None = None,
  domain_min: tuple[float, float, float] | None = None,
  domain_max: tuple[float, float, float] | None = None,
) -> Path:
  """Writes a `(N, N, N, 3)` `[b, g, r]` 3D LUT or `CubeLUT` as a standard Adobe `.cube` file."""
  p = _validate_lut_path(path)
  if isinstance(lut, CubeLUT):
    arr = np.asarray(lut.table, dtype=np.float32)
    lo = lut.domain_min if domain_min is None else domain_min
    hi = lut.domain_max if domain_max is None else domain_max
    lbl = lut.title if title is None else title
  else:
    arr = np.asarray(lut, dtype=np.float32)
    lo = (0.0, 0.0, 0.0) if domain_min is None else domain_min
    hi = (1.0, 1.0, 1.0) if domain_max is None else domain_max
    lbl = "" if title is None else title
  if arr.ndim != 4 or arr.shape[3] != 3 or not (arr.shape[0] == arr.shape[1] == arr.shape[2]):
    raise ValueError(f"3D LUT table must have shape (N, N, N, 3), got {arr.shape}")
  n = _validate_size(arr.shape[0])
  if not np.isfinite(arr).all():
    raise ValueError("3D LUT table must contain only finite values")
  lo, hi = _validate_domain(lo, hi)

  lines: list[str] = []
  if lbl:
    lines.append(f'TITLE "{lbl}"')
  lines.append(f"LUT_3D_SIZE {n}")
  lines.append(f"DOMAIN_MIN {lo[0]:.6f} {lo[1]:.6f} {lo[2]:.6f}")
  lines.append(f"DOMAIN_MAX {hi[0]:.6f} {hi[1]:.6f} {hi[2]:.6f}")
  flat = arr.reshape(-1, 3)
  lines.extend(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}" for row in flat)
  p.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return p


def _identity_grid(size: int) -> Lut3DTable:
  """`(size, size, size, 3)` float32 identity grid indexed as `[b, g, r]` in `[0, 1]`."""
  t = np.linspace(0.0, 1.0, size, dtype=np.float32)
  b, g, r = np.meshgrid(t, t, t, indexing="ij")
  return np.ascontiguousarray(np.stack((r, g, b), axis=-1), dtype=np.float32)


def lut_preset(name: str, size: int = DEFAULT_LUT_SIZE) -> Lut3DTable:
  """Builds a procedural 3D color-grading LUT of shape `(size, size, size, 3)` float32 in `[0, 1]`.

  Indexed as `table[b, g, r]` (R varies fastest, matching `.cube` order and the GPU kernel).

  Available presets (`LUT_PRESETS`):
    - `"identity"`: exact pass-through.
    - `"filmic"`: cinema S-curve with subtle teal shadows and warm highlights.
    - `"warm"`: golden/tungsten warm shift.
    - `"cool"`: crisp blue/cyan cool shift.
    - `"high_contrast"`: strong S-curve with mild saturation boost.
    - `"vintage"`: faded lifted blacks, gentle warm roll-off and softened chroma.
    - `"bleach_bypass"`: silver-retention desaturated high-contrast look.
    - `"robotics_night"`: low-light shadow lift with cool green/blue night tint.

  Raises:
    ValueError: for an unknown preset name or invalid `size`.
  """
  n = _validate_size(size)
  if not isinstance(name, str) or name not in LUT_PRESETS:
    raise ValueError(f"unknown LUT preset {name!r}; available presets: {list(LUT_PRESETS)}")

  rgb = _identity_grid(n)
  if name == "identity":
    return rgb

  # Rec. 709 luma proxy on the [0, 1] grid.
  luma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])[..., np.newaxis]

  if name == "filmic":
    smooth = rgb * rgb * (3.0 - 2.0 * rgb)
    out = 0.72 * rgb + 0.28 * smooth
    shadow_w = (1.0 - luma) ** 2 * luma * 4.0
    high_w = luma * luma * (1.0 - luma) * 4.0
    teal = np.array([-0.045, 0.015, 0.05], dtype=np.float32)
    warm_hi = np.array([0.05, 0.015, -0.045], dtype=np.float32)
    out = out + shadow_w * teal + high_w * warm_hi
  elif name == "warm":
    gamma = np.array([0.80, 0.96, 1.24], dtype=np.float32)
    out = np.power(rgb, gamma)
  elif name == "cool":
    gamma = np.array([1.24, 0.98, 0.78], dtype=np.float32)
    out = np.power(rgb, gamma)
  elif name == "high_contrast":
    smooth = rgb * rgb * (3.0 - 2.0 * rgb)
    out = 0.32 * rgb + 0.68 * smooth
    y = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., np.newaxis]
    out = y + 1.15 * (out - y)
  elif name == "vintage":
    desat = luma + 0.72 * (rgb - luma)
    gamma = np.array([0.92, 0.98, 1.12], dtype=np.float32)
    out = np.power(np.clip(desat, 0.0, 1.0), gamma)
    shadow_tint = ((1.0 - luma) ** 2) * np.array([0.01, 0.035, 0.04], dtype=np.float32)
    out = 0.055 + 0.89 * out + shadow_tint
  elif name == "bleach_bypass":
    smooth = rgb * rgb * (3.0 - 2.0 * rgb)
    contrasted = 0.30 * rgb + 0.70 * smooth
    y = (0.2126 * contrasted[..., 0] + 0.7152 * contrasted[..., 1] + 0.0722 * contrasted[..., 2])[..., np.newaxis]
    out = y + 0.25 * (contrasted - y)
    out = out * np.array([0.99, 1.0, 1.01], dtype=np.float32)
  else:  # "robotics_night"
    lifted = np.power(rgb, 0.78)
    y = (0.2126 * lifted[..., 0] + 0.7152 * lifted[..., 1] + 0.0722 * lifted[..., 2])[..., np.newaxis]
    r_ch = 0.35 * lifted[..., 0] + 0.03 * y[..., 0]
    g_ch = 0.78 * lifted[..., 1] + 0.14 * y[..., 0]
    b_ch = 0.72 * lifted[..., 2] + 0.12 * y[..., 0]
    out = np.stack((r_ch, g_ch, b_ch), axis=-1)

  return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


# -------------------------------------------------------------------------------------------------
# GPU Tetrahedral 3D LUT Interpolation & Kernels
# -------------------------------------------------------------------------------------------------


@wp.struct
class Lut3DParams:
  """Runtime 3D LUT parameters stored in a 1-element device array for CUDA-graph-safe updates."""

  size: int
  count: int
  strength: float
  domain_min: wp.vec3
  inv_span: wp.vec3
  input_space: int


@wp.func
def log_hdr_encode(c: wp.vec3) -> wp.vec3:
  """Encodes scene-linear HDR RGB into normalized `[0, 1]` log2 shaper space (`[-10, +6]` EV)."""
  lo = wp.static(2.0**-10.0)
  inv_span = wp.static(1.0 / 16.0)
  r = wp.clamp((wp.log2(wp.max(c[0], lo)) + 10.0) * inv_span, 0.0, 1.0)
  g = wp.clamp((wp.log2(wp.max(c[1], lo)) + 10.0) * inv_span, 0.0, 1.0)
  b = wp.clamp((wp.log2(wp.max(c[2], lo)) + 10.0) * inv_span, 0.0, 1.0)
  return wp.vec3(r, g, b)


@wp.func
def _lut_at(
  # In:
  table: wp.array2d[wp.vec3],
  lut_idx: int,
  n: int,
  r: int,
  g: int,
  b: int,
) -> wp.vec3:
  """Fetches `[b, g, r]` from LUT `lut_idx` stored as flattened `(M, N*N*N)` vec3."""
  return table[lut_idx, (b * n + g) * n + r]


@wp.func
def sample_lut_3d_tetrahedral(
  # In:
  table: wp.array2d[wp.vec3],
  lut_idx: int,
  n: int,
  c: wp.vec3,
  domain_min: wp.vec3,
  inv_span: wp.vec3,
) -> wp.vec3:
  """Exact 6-tetrahedra 3D LUT interpolation (4 corner lookups per pixel)."""
  u = wp.cw_mul(c - domain_min, inv_span)
  scale = float(n - 1)
  u0 = wp.where(wp.isfinite(u[0]), wp.clamp(u[0], 0.0, 1.0), 0.0)
  u1 = wp.where(wp.isfinite(u[1]), wp.clamp(u[1], 0.0, 1.0), 0.0)
  u2 = wp.where(wp.isfinite(u[2]), wp.clamp(u[2], 0.0, 1.0), 0.0)
  rf = u0 * scale
  gf = u1 * scale
  bf = u2 * scale

  n_max = n - 1
  r0 = wp.clamp(int(rf), 0, n_max)
  g0 = wp.clamp(int(gf), 0, n_max)
  b0 = wp.clamp(int(bf), 0, n_max)
  r1 = wp.min(r0 + 1, n_max)
  g1 = wp.min(g0 + 1, n_max)
  b1 = wp.min(b0 + 1, n_max)

  dr = rf - float(r0)
  dg = gf - float(g0)
  db = bf - float(b0)

  c000 = _lut_at(table, lut_idx, n, r0, g0, b0)
  c111 = _lut_at(table, lut_idx, n, r1, g1, b1)

  if dr >= dg:
    if dg >= db:
      c100 = _lut_at(table, lut_idx, n, r1, g0, b0)
      c110 = _lut_at(table, lut_idx, n, r1, g1, b0)
      return c000 * (1.0 - dr) + c100 * (dr - dg) + c110 * (dg - db) + c111 * db
    if dr >= db:
      c100 = _lut_at(table, lut_idx, n, r1, g0, b0)
      c101 = _lut_at(table, lut_idx, n, r1, g0, b1)
      return c000 * (1.0 - dr) + c100 * (dr - db) + c101 * (db - dg) + c111 * dg
    c001 = _lut_at(table, lut_idx, n, r0, g0, b1)
    c101 = _lut_at(table, lut_idx, n, r1, g0, b1)
    return c000 * (1.0 - db) + c001 * (db - dr) + c101 * (dr - dg) + c111 * dg

  if db >= dg:
    c001 = _lut_at(table, lut_idx, n, r0, g0, b1)
    c011 = _lut_at(table, lut_idx, n, r0, g1, b1)
    return c000 * (1.0 - db) + c001 * (db - dg) + c011 * (dg - dr) + c111 * dr
  if db >= dr:
    c010 = _lut_at(table, lut_idx, n, r0, g1, b0)
    c011 = _lut_at(table, lut_idx, n, r0, g1, b1)
    return c000 * (1.0 - dg) + c010 * (dg - db) + c011 * (db - dr) + c111 * dr
  c010 = _lut_at(table, lut_idx, n, r0, g1, b0)
  c110 = _lut_at(table, lut_idx, n, r1, g1, b0)
  return c000 * (1.0 - dg) + c010 * (dg - dr) + c110 * (dr - db) + c111 * db


@wp.func
def _world_lut_index(
  # In:
  world: int,
  count: int,
  world_indices: wp.array1d[int],
) -> int:
  """Selects the LUT bank slot in `[0, count)` for `world` (`world % count` when unmapped)."""
  if count <= 1:
    return 0
  idx = world
  if world_indices.shape[0] > 1:
    idx = world_indices[world]
  elif world_indices.shape[0] == 1 and world_indices[0] >= 0:
    idx = world_indices[0]
  rem = idx % count
  if rem < 0:
    rem = rem + count
  return rem


@wp.func
def apply_fused_display_lut(
  # In:
  table: wp.array2d[wp.vec3],
  world_indices: wp.array1d[int],
  params_arr: wp.array1d[Lut3DParams],
  world: int,
  hdr_exposed: wp.vec3,
  display_linear: wp.vec3,
) -> wp.vec3:
  """Fused tetrahedral 3D LUT step for `deferred_display` (display-linear `[0, 1]` -> display-linear
  `[0, 1]`, avoiding any 8-bit quantization round-trip). Supports both `LUT_SPACE_DISPLAY` (sRGB
  display input) and `LUT_SPACE_LOG_HDR` (log2-encoded scene-linear HDR input)."""
  p = params_arr[0]
  if p.strength <= 0.0 or p.size < 2 or p.count < 1:
    return display_linear
  lut_idx = _world_lut_index(world, p.count, world_indices)
  if p.input_space == wp.static(LUT_SPACE_LOG_HDR):
    c_in = log_hdr_encode(color.sanitize_hdr(hdr_exposed))
    mapped = sample_lut_3d_tetrahedral(table, lut_idx, p.size, c_in, p.domain_min, p.inv_span)
    if p.strength >= 1.0:
      s_out = wp.min(wp.max(mapped, wp.vec3(0.0)), wp.vec3(1.0))
    else:
      base_srgb = wp.vec3(
        color.srgb_oetf(wp.clamp(display_linear[0], 0.0, 1.0)),
        color.srgb_oetf(wp.clamp(display_linear[1], 0.0, 1.0)),
        color.srgb_oetf(wp.clamp(display_linear[2], 0.0, 1.0)),
      )
      s_out = wp.min(wp.max(base_srgb + (mapped - base_srgb) * p.strength, wp.vec3(0.0)), wp.vec3(1.0))
  else:
    base_srgb = wp.vec3(
      color.srgb_oetf(wp.clamp(display_linear[0], 0.0, 1.0)),
      color.srgb_oetf(wp.clamp(display_linear[1], 0.0, 1.0)),
      color.srgb_oetf(wp.clamp(display_linear[2], 0.0, 1.0)),
    )
    mapped = sample_lut_3d_tetrahedral(table, lut_idx, p.size, base_srgb, p.domain_min, p.inv_span)
    s_out = wp.min(wp.max(base_srgb + (mapped - base_srgb) * p.strength, wp.vec3(0.0)), wp.vec3(1.0))
  return wp.vec3(color.srgb_eotf(s_out[0]), color.srgb_eotf(s_out[1]), color.srgb_eotf(s_out[2]))


@wp.kernel(enable_backward=False)
def apply_lut_3d_u8(
  # In:
  table: wp.array2d[wp.vec3],
  world_indices: wp.array1d[int],
  params_arr: wp.array1d[Lut3DParams],
  # Out:
  rgba: wp.array2d[wp.vec4ub],
) -> None:
  """In-place tetrahedral 3D LUT pass on a `(nworld, npix)` `vec4ub` RGBA display image."""
  world, i = wp.tid()
  p = params_arr[0]
  if p.strength <= 0.0 or p.size < 2 or p.count < 1:
    return
  inv255 = wp.static(1.0 / 255.0)
  px = rgba[world, i]
  c = wp.vec3(float(px[0]) * inv255, float(px[1]) * inv255, float(px[2]) * inv255)
  lut_idx = _world_lut_index(world, p.count, world_indices)
  mapped = sample_lut_3d_tetrahedral(table, lut_idx, p.size, c, p.domain_min, p.inv_span)
  graded = wp.min(wp.max(c + (mapped - c) * p.strength, wp.vec3(0.0)), wp.vec3(1.0))
  rgba[world, i] = wp.vec4ub(
    wp.uint8(wp.int32(graded[0] * 255.0 + 0.5)),
    wp.uint8(wp.int32(graded[1] * 255.0 + 0.5)),
    wp.uint8(wp.int32(graded[2] * 255.0 + 0.5)),
    px[3],
  )


@wp.kernel(enable_backward=False)
def apply_lut_3d_hdr(
  # In:
  table: wp.array2d[wp.vec3],
  world_indices: wp.array1d[int],
  params_arr: wp.array1d[Lut3DParams],
  # Out:
  rgb: wp.array2d[wp.vec3],
) -> None:
  """In-place tetrahedral 3D LUT pass on a `(nworld, npix)` float32 `vec3` RGB/HDR image."""
  world, i = wp.tid()
  p = params_arr[0]
  if p.strength <= 0.0 or p.size < 2 or p.count < 1:
    return
  c = rgb[world, i]
  lut_idx = _world_lut_index(world, p.count, world_indices)
  mapped = sample_lut_3d_tetrahedral(table, lut_idx, p.size, c, p.domain_min, p.inv_span)
  rgb[world, i] = c + (mapped - c) * p.strength


@wp.func(inline=True)
def _decode_unit_cam(row_id: int, cam: int) -> wp.vec2i:
  """Decodes `(unit, cam_id)` from `row_id` (`cam >= 0`: single; `cam < 0`: `-cam` batched)."""
  if cam < 0:
    ncam = -cam
    unit = row_id // ncam
    return wp.vec2i(unit, row_id - unit * ncam)
  return wp.vec2i(row_id, cam)


@wp.kernel(enable_backward=False)
def _apply_lut_3d_outputs(
  # In:
  table: wp.array2d[wp.vec3],
  world_indices: wp.array1d[int],
  params_arr: wp.array1d[Lut3DParams],
  lens: wp.array1d[Lens],
  worlds: wp.array1d[int],
  cam: int,
  npix: int,
  first: int,
  # Out:
  out: OutputArrays,
) -> None:
  """In-place tetrahedral 3D LUT over the renderer's display color outputs (`OUT_RGBA`, `OUT_RGB8`,
  `OUT_CHW8`, `OUT_CHW16`) and optional `OUT_LUMINANCE` (pass `cam = -ncam` to batch `ncam`
  uniform-resolution cameras over `(nunit * ncam, b - a)`)."""
  row_id, j = wp.tid()
  p = params_arr[0]
  if p.strength <= 0.0 or p.size < 2 or p.count < 1 or p.input_space == wp.static(LUT_SPACE_LOG_HDR):
    return
  uc = _decode_unit_cam(row_id, cam)
  unit, c_id = uc[0], uc[1]
  world = unit
  if worlds.shape[0] > 0:
    world = worlds[unit]
  if world < 0 or (lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  if skipped(out, world):
    return

  i = first + j
  cam_adr = lens[c_id].adr
  adr = cam_adr + i
  lut_idx = _world_lut_index(world, p.count, world_indices)
  inv255 = wp.static(1.0 / 255.0)
  graded = wp.vec3(0.0)
  has_color = False

  if out_on(out.bits, wp.static(OUT_RGBA)):
    raw = wp.int32(u32s(out, out.table.rgb)[world, adr])
    c = wp.vec3(float(raw & 255) * inv255, float((raw >> 8) & 255) * inv255, float((raw >> 16) & 255) * inv255)
    mapped = sample_lut_3d_tetrahedral(table, lut_idx, p.size, c, p.domain_min, p.inv_span)
    graded = wp.min(wp.max(c + (mapped - c) * p.strength, wp.vec3(0.0)), wp.vec3(1.0))
    out_r = wp.int32(graded[0] * 255.0 + 0.5)
    out_g = wp.int32(graded[1] * 255.0 + 0.5)
    out_b = wp.int32(graded[2] * 255.0 + 0.5)
    out_a = (raw >> 24) & 255
    u32s(out, out.table.rgb)[world, adr] = wp.uint32((out_a << 24) | (out_b << 16) | (out_g << 8) | out_r)
    has_color = True
  if out_on(out.bits, wp.static(OUT_RGB8)):
    px = rgb8s(out, out.table.rgb_hwc)[world, adr]
    c = wp.vec3(float(px[0]) * inv255, float(px[1]) * inv255, float(px[2]) * inv255)
    mapped = sample_lut_3d_tetrahedral(table, lut_idx, p.size, c, p.domain_min, p.inv_span)
    graded = wp.min(wp.max(c + (mapped - c) * p.strength, wp.vec3(0.0)), wp.vec3(1.0))
    rgb8s(out, out.table.rgb_hwc)[world, adr] = wp.vec3ub(
      wp.uint8(wp.int32(graded[0] * 255.0 + 0.5)),
      wp.uint8(wp.int32(graded[1] * 255.0 + 0.5)),
      wp.uint8(wp.int32(graded[2] * 255.0 + 0.5)),
    )
    has_color = True
  base = 2 * cam_adr + adr
  if out_on(out.bits, wp.static(OUT_CHW8)):
    c = wp.vec3(
      float(u8s(out, out.table.chw8, 3)[world, base]) * inv255,
      float(u8s(out, out.table.chw8, 3)[world, base + npix]) * inv255,
      float(u8s(out, out.table.chw8, 3)[world, base + 2 * npix]) * inv255,
    )
    mapped = sample_lut_3d_tetrahedral(table, lut_idx, p.size, c, p.domain_min, p.inv_span)
    graded = wp.min(wp.max(c + (mapped - c) * p.strength, wp.vec3(0.0)), wp.vec3(1.0))
    u8s(out, out.table.chw8, 3)[world, base] = wp.uint8(wp.int32(graded[0] * 255.0 + 0.5))
    u8s(out, out.table.chw8, 3)[world, base + npix] = wp.uint8(wp.int32(graded[1] * 255.0 + 0.5))
    u8s(out, out.table.chw8, 3)[world, base + 2 * npix] = wp.uint8(wp.int32(graded[2] * 255.0 + 0.5))
    has_color = True
  if out_on(out.bits, wp.static(OUT_CHW16)):
    c = wp.vec3(
      float(f16s(out, out.table.chw16, 3)[world, base]),
      float(f16s(out, out.table.chw16, 3)[world, base + npix]),
      float(f16s(out, out.table.chw16, 3)[world, base + 2 * npix]),
    )
    mapped = sample_lut_3d_tetrahedral(table, lut_idx, p.size, c, p.domain_min, p.inv_span)
    graded = wp.min(wp.max(c + (mapped - c) * p.strength, wp.vec3(0.0)), wp.vec3(1.0))
    f16s(out, out.table.chw16, 3)[world, base] = wp.float16(graded[0])
    f16s(out, out.table.chw16, 3)[world, base + npix] = wp.float16(graded[1])
    f16s(out, out.table.chw16, 3)[world, base + 2 * npix] = wp.float16(graded[2])
    has_color = True
  if has_color and out_on(out.bits, wp.static(OUT_LUMINANCE)):
    lin = wp.vec3(color.srgb_eotf(graded[0]), color.srgb_eotf(graded[1]), color.srgb_eotf(graded[2]))
    y = color.srgb_oetf(wp.clamp(color.luminance(lin), 0.0, 1.0))
    if out_half(out.half, wp.static(OUT_LUMINANCE)):
      f16s(out, out.table.luminance16, 1)[world, adr] = wp.float16(y)
    else:
      u8s(out, out.table.luminance, 1)[world, adr] = wp.uint8(wp.int32(y * 255.0 + 0.5))


def _resolve_warp_lut(lut: AnyDeviceArray) -> tuple[AnyDeviceArray, int, int]:
  """Validates and flattens a Warp `vec3` LUT array `(N, N, N)` or `(M, N, N, N)`."""
  if not wp.types.types_equal(lut.dtype, wp.vec3):
    raise ValueError(f"Warp LUT array must have dtype wp.vec3, got {wp.types.type_repr(lut.dtype)}")
  if not lut.is_contiguous:
    raise ValueError("Warp LUT array must be contiguous")
  shape = tuple(int(d) for d in lut.shape)
  if len(shape) == 3 and shape[0] == shape[1] == shape[2]:
    n = _validate_size(shape[0])
    return lut.reshape((1, n * n * n)), 1, n
  if len(shape) == 4 and shape[0] >= 1 and shape[1] == shape[2] == shape[3]:
    m, n = shape[0], _validate_size(shape[1])
    return lut.reshape((m, n * n * n)), m, n
  raise ValueError(f"Warp vec3 LUT array must have shape (N, N, N) or (M, N, N, N), got {shape}")


def _resolve_numpy_lut(arr: AnyHostArray) -> tuple[Lut3DFlat, int, int]:
  """Validates and flattens a `(N, N, N, 3)` or `(M, N, N, N, 3)` NumPy LUT bank."""
  if arr.ndim == 4:
    if arr.shape[3] != 3 or not (arr.shape[0] == arr.shape[1] == arr.shape[2]):
      raise ValueError(f"3D LUT array must have shape (N, N, N, 3), got {arr.shape}")
    m, n = 1, _validate_size(arr.shape[0])
  elif arr.ndim == 5:
    if arr.shape[0] < 1 or arr.shape[4] != 3 or not (arr.shape[1] == arr.shape[2] == arr.shape[3]):
      raise ValueError(f"batched 3D LUT bank must have shape (M, N, N, N, 3) with M >= 1, got {arr.shape}")
    m, n = arr.shape[0], _validate_size(arr.shape[1])
  else:
    raise ValueError(f"3D LUT array must be 4D (N, N, N, 3) or 5D (M, N, N, N, 3), got {arr.ndim}D {arr.shape}")
  if not np.isfinite(arr).all():
    raise ValueError("3D LUT array must contain only finite values")
  return np.ascontiguousarray(arr.reshape(m, n * n * n, 3), dtype=np.float32), m, n


def _resolve_lut_input(
  lut: str | Path | CubeLUT | AnyHostArray | AnyDeviceArray,
) -> tuple[Lut3DFlat | AnyDeviceArray, int, int, tuple[float, float, float], tuple[float, float, float]]:
  """Normalizes any supported LUT source to `(data, count, size, domain_min, domain_max)`.

  `data` is either a contiguous float32 `np.ndarray` of shape `(M, N*N*N, 3)` or a contiguous
  `wp.array` of dtype `wp.vec3` and shape `(M, N*N*N)`.
  """
  dmin = (0.0, 0.0, 0.0)
  dmax = (1.0, 1.0, 1.0)
  if isinstance(lut, wp.array):
    flat, m, n = _resolve_warp_lut(lut)
    return flat, m, n, dmin, dmax
  arr: AnyHostArray
  if isinstance(lut, str):
    if lut in LUT_PRESETS:
      arr = lut_preset(lut)
    else:
      parsed = load_cube_lut(lut)
      arr, dmin, dmax = parsed.table, parsed.domain_min, parsed.domain_max
  elif isinstance(lut, Path):
    parsed = load_cube_lut(lut)
    arr, dmin, dmax = parsed.table, parsed.domain_min, parsed.domain_max
  elif isinstance(lut, CubeLUT):
    arr, dmin, dmax = np.asarray(lut.table, dtype=np.float32), lut.domain_min, lut.domain_max
  elif isinstance(lut, np.ndarray):
    arr = np.asarray(lut, dtype=np.float32)
  else:
    raise TypeError(
      f"lut must be a preset name, .cube path, CubeLUT, np.ndarray, wp.array or None, got {type(lut).__name__}"
    )
  flat_np, m, n = _resolve_numpy_lut(arr)
  return flat_np, m, n, dmin, dmax


@final
class Lut3DPass:
  """Persistent GPU state for the post-display 3D LUT pass of a `Renderer`.

  Keeps a device LUT table `(M, N^3)` of `wp.vec3`, a 1-element `Lut3DParams` device struct and
  optional per-world LUT index map so on-the-fly LUT swaps of matching `(M, N)` and strength edits
  perform in-place copies with zero kernel recompilation and zero CUDA-graph invalidation.
  """

  def __init__(
    self,
    device: wp.Device,
    nworld: int,
    sizes: Sequence[tuple[int, int]],
    *,
    strength: float = 1.0,
    input_space: LutInputSpace = "display",
  ) -> None:
    """Allocates lightweight parameter and index buffers on `device` (table allocated on use)."""
    self.device = device
    self.nworld = nworld
    self.sizes = list(sizes)
    self.enabled = False
    self.strength = self._check_strength(strength)
    self.input_space: LutInputSpace = self._check_input_space(input_space)
    self.count = 0
    self.size = 0
    self.domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    self.domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
    self.table: wp.array[wp.vec3, [int, int]] | None = None
    self.world_indices: wp.array[int, [int]] = wp.array([-1], dtype=wp.int32, device=device)
    self.params: wp.array[Lut3DParams, [1]] = wp.zeros(1, dtype=Lut3DParams, device=device)

  @staticmethod
  def _check_input_space(input_space: object) -> LutInputSpace:
    if input_space not in _LUT_SPACE_CODE:
      raise ValueError(f"lut_input_space must be one of {LUT_INPUT_SPACES}, got {input_space!r}")
    return "log_hdr" if input_space == "log_hdr" else "display"

  @staticmethod
  def _check_strength(strength: object) -> float:
    if isinstance(strength, bool) or not (
      isinstance(strength, (int, float, np.floating, np.integer)) and isinstance(strength, SupportsFloat)
    ):
      raise ValueError(f"lut_strength must be a float in [0, 1], got {strength!r}")
    val = float(strength)
    if not (math.isfinite(val) and 0.0 <= val <= 1.0):
      raise ValueError(f"lut_strength must be in [0, 1], got {strength!r}")
    return val

  def _write_params(self) -> None:
    p = Lut3DParams()
    p.size = self.size
    p.count = self.count
    p.strength = self.strength if self.enabled else 0.0
    lo, hi = self.domain_min, self.domain_max
    p.domain_min = wp.vec3(lo[0], lo[1], lo[2])
    p.inv_span = wp.vec3(1.0 / (hi[0] - lo[0]), 1.0 / (hi[1] - lo[1]), 1.0 / (hi[2] - lo[2]))
    p.input_space = _LUT_SPACE_CODE[self.input_space]
    self.params.assign([p])

  def _validate_world_indices(
    self,
    world_indices: Sequence[int] | AnyHostArray | AnyDeviceArray | None,
    count: int,
  ) -> tuple[np.ndarray[[int], np.dtype[np.int32]] | None, AnyDeviceArray | None]:
    """Validates optional per-world LUT index map before mutating device buffers."""
    if world_indices is None:
      return None, None
    if isinstance(world_indices, wp.array):
      if world_indices.dtype != wp.int32 or tuple(world_indices.shape) != (self.nworld,):
        raise ValueError(
          f"world_indices must be an int32 ({self.nworld},) array, "
          f"got {wp.types.type_repr(world_indices.dtype)} {tuple(world_indices.shape)}"
        )
      if wp.get_device(world_indices.device) != self.device:
        raise ValueError(f"world_indices is on {world_indices.device}, expected {self.device}")
      return None, world_indices
    idx_host = np.asarray(world_indices, dtype=np.int32)
    if idx_host.shape != (self.nworld,):
      raise ValueError(f"world_indices must have shape ({self.nworld},), got {idx_host.shape}")
    if (idx_host < 0).any() or (idx_host >= count).any():
      lo_i, hi_i = int(idx_host.min()), int(idx_host.max())
      raise ValueError(f"world_indices entries must be in [0, {count}), got range [{lo_i}, {hi_i}]")
    return idx_host, None

  def _upload_world_indices(
    self, idx_host: np.ndarray[[int], np.dtype[np.int32]] | None, idx_dev: AnyDeviceArray | None
  ) -> bool:
    """Uploads or resets the per-world index table; returns True if reallocated."""
    if idx_dev is not None or idx_host is not None:
      reallocated = self.world_indices.shape != (self.nworld,)
      if reallocated:
        self.world_indices = wp.empty(self.nworld, dtype=wp.int32, device=self.device)
      if idx_dev is not None:
        wp.copy(self.world_indices, idx_dev)
      elif idx_host is not None:
        self.world_indices.assign(idx_host)
      return reallocated
    if self.world_indices.shape != (1,):
      self.world_indices = wp.array([-1], dtype=wp.int32, device=self.device)
      return True
    self.world_indices.fill_(-1)
    return False

  def set_strength(self, strength: float) -> None:
    """Updates LUT blend strength in place on device (zero graph invalidation)."""
    self.strength = self._check_strength(strength)
    if self.enabled:
      self._write_params()

  def set_input_space(self, input_space: LutInputSpace) -> bool:
    """Updates LUT input space (`"display"` or `"log_hdr"`) in place on device.

    Returns:
      `True` if `input_space` changed (callers must bump renderer generation / re-resolve fusion).
    """
    new_space = self._check_input_space(input_space)
    changed = new_space != self.input_space
    self.input_space = new_space
    if self.enabled:
      self._write_params()
    return changed

  def set(
    self,
    lut: str | Path | CubeLUT | AnyHostArray | AnyDeviceArray | None,
    *,
    strength: float | None = None,
    domain_min: tuple[float, float, float] | None = None,
    domain_max: tuple[float, float, float] | None = None,
    world_indices: Sequence[int] | AnyHostArray | AnyDeviceArray | None = None,
    input_space: LutInputSpace | None = None,
  ) -> bool:
    """Installs, swaps or disables the 3D LUT.

    Returns:
      `True` if the GPU buffer layout or enabled state changed (callers must bump renderer
      generation / invalidate captured graphs); `False` for an in-place update that keeps
      captured graphs valid.
    """
    new_strength = self._check_strength(strength) if strength is not None else self.strength
    new_space = self._check_input_space(input_space) if input_space is not None else self.input_space
    if lut is None:
      was_enabled = self.enabled
      self.enabled = False
      self.strength = new_strength
      self.input_space = new_space
      self.table = None
      self.count = 0
      self.size = 0
      self.world_indices = wp.array([-1], dtype=wp.int32, device=self.device)
      self._write_params()
      return was_enabled

    data, m, n, parsed_min, parsed_max = _resolve_lut_input(lut)
    lo, hi = _validate_domain(
      parsed_min if domain_min is None else domain_min,
      parsed_max if domain_max is None else domain_max,
    )
    idx_host, idx_dev = self._validate_world_indices(world_indices, m)

    changed = (not self.enabled) or (new_space != self.input_space)
    if self.table is None or self.count != m or self.size != n:
      self.table = wp.empty((m, n * n * n), dtype=wp.vec3, device=self.device)
      changed = True

    if isinstance(data, wp.array):
      wp.copy(self.table, data)
    else:
      self.table.assign(data)

    changed = self._upload_world_indices(idx_host, idx_dev) or changed
    self.count = m
    self.size = n
    self.domain_min = lo
    self.domain_max = hi
    self.strength = new_strength
    self.input_space = new_space
    self.enabled = True
    self._write_params()
    return changed

  def run(
    self,
    out: OutputArrays,
    lens: wp.array[Lens, [int]],
    worlds: wp.array[int, [int]],
  ) -> None:
    """Launches the in-place post-display tetrahedral 3D LUT pass (device work only, graph-safe)."""
    if not self.enabled or self.table is None:
      return
    if self.input_space == "log_hdr":
      raise RuntimeError(
        "log_hdr 3D LUT requires scene-linear HDR fusion (deferred_display or Sensor HDR pass) "
        "and cannot run on post-tonemap display outputs via Lut3DPass.run"
      )
    table = self.table
    nunit = worlds.shape[0] or self.nworld
    ncam = len(self.sizes)
    if ncam >= 2 and all(sz == self.sizes[0] for sz in self.sizes):
      width, height = self.sizes[0]
      npix = width * height

      def band_all(a: int, b: int) -> None:
        wp.launch(
          _apply_lut_3d_outputs,
          dim=(nunit * ncam, b - a),
          inputs=[table, self.world_indices, self.params, lens, worlds, -ncam, npix, a],
          outputs=[out],
          device=self.device,
        )

      launch_bands(_apply_lut_3d_outputs.module, device=self.device, n=npix, launch=band_all, min_band=_LUT_BAND)
    else:
      for cam, (width, height) in enumerate(self.sizes):
        npix = width * height

        def band(a: int, b: int, cam: int = cam, npix: int = npix) -> None:
          wp.launch(
            _apply_lut_3d_outputs,
            dim=(nunit, b - a),
            inputs=[table, self.world_indices, self.params, lens, worlds, cam, npix, a],
            outputs=[out],
            device=self.device,
          )

        launch_bands(_apply_lut_3d_outputs.module, device=self.device, n=npix, launch=band, min_band=_LUT_BAND)
