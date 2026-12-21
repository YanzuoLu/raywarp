"""The settings groups of the look: `surfaces` (textures, normals, culling, lit or unlit shading)
and `post` (the display transform; the exposure: `settings.Exposure`)."""

from __future__ import annotations

import dataclasses
import math
from typing import Final, Literal, final

from raywarp._base.arguments import as_int
from raywarp.settings.fields import DenoiserName, ToneMapperName, Tri, is_rgb, rgb_tuple, runtime_field, setting, validate

# How 8-bit sRGB color is stored: "float16" linear RGBA (exact), or "srgb8" 8-bit sRGB RGBA.
type ColorStorage = Literal["float16", "srgb8"]
_COLOR: Final = ("float16", "srgb8")
# Block-compression mode on CUDA GPUs ("auto": quality-first BC7/BC5/BC4 on CUDA and uncompressed
# on CPU; "bc7" / "bc1": explicit GPU compression, rejected on CPU; "none": uncompressed).
type CompressionMode = Literal["auto", "bc7", "bc1", "none"]
_COMPRESSION: Final = ("auto", "bc7", "bc1", "none")
# Largest texture side [texels] of every adapter by default.
MAX_TEXTURE_SIZE: Final = 1024


@final
@dataclasses.dataclass(frozen=True)
class TextureStorage:
  """How the material textures of `upload` are stored (`DEFAULT_STORAGE`; every texel exact:
  `EXACT_STORAGE`).

  Data textures (ORM, opacity, roughness...) and normal maps are stored exact (8-bit texels as
  uint8, float textures as float16), and so is HDR color (texels outside [0, 1]). A device
  without the texture unit's sRGB decode (the CPU) stores 8-bit color as float16
  (`TextureStorage.on`).

  Attributes:
    color: 8-bit sRGB color (base color, emissive): `ColorStorage`.
    max_size: largest stored side [texels]; larger textures are halved (area box, linear values)
      until they fit, as if their finest mip levels were dropped (default `MAX_TEXTURE_SIZE`, the
      adapters' load-time cap too; 0: no cap; any size >= 1, a power of two not required: halving
      stops at the first size within it).
    compression: GPU block compression mode (`"auto" | "bc7" | "bc1" | "none"`). `"auto"` (the
      default) uses quality-first hardware BC7/BC5/BC4 on CUDA GPUs for eligible textures (`uint8`,
      power-of-two `>= 128x128`, non-`BORDER`, excluding 1-ch greyscale sRGB, 3-ch uncorrelated
      linear ORM, and packed RGBA with varying alpha) and stores textures uncompressed on CPU
      devices. Explicit `"bc7"` and `"bc1"` require a CUDA device (`ValueError` on CPU).
  """

  color: ColorStorage = "srgb8"
  max_size: int = MAX_TEXTURE_SIZE
  compression: CompressionMode = "auto"

  def __post_init__(self) -> None:
    """Rejects an unknown color format, compression mode, or negative/non-integer size cap."""
    if self.color not in _COLOR:
      raise ValueError(f"TextureStorage.color must be one of {_COLOR}, got {self.color!r}")
    if self.compression not in _COMPRESSION:
      raise ValueError(f"TextureStorage.compression must be one of {_COMPRESSION}, got {self.compression!r}")
    size = as_int(self.max_size)
    if size is None or size < 0:
      raise ValueError(f"TextureStorage.max_size must be 0 (no cap) or a size >= 1, got {self.max_size!r}")
    if type(self.max_size) is not int:
      object.__setattr__(self, "max_size", size)

  def on(self, *, srgb8: bool) -> TextureStorage:
    """The storage used on a device with (`srgb8`) or without the texture unit's sRGB decode:
    float16 uncompressed color without it (`max_size` kept). `"auto"` compression adapts to
    `"none"` on CPU; explicit GPU compression modes (`"bc7"`, `"bc1"`) raise `ValueError`."""
    if srgb8:
      return self
    if self.compression not in ("auto", "none"):
      raise ValueError(
        f"TextureStorage.compression={self.compression!r} requires a CUDA device; use 'auto' or 'none' on CPU"
      )
    return dataclasses.replace(self, color="float16", compression="none")


DEFAULT_STORAGE: Final = TextureStorage()
EXACT_STORAGE: Final = TextureStorage(color="float16", compression="none")


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class Surfaces:
  """Surface detail.

  Attributes:
    textures: sample material textures; "auto" = on when the scene binds any (C).
    backface_culling: drop hits whose normal faces away from the ray (C).
    anisotropy: texture taps along the footprint's major axis at grazing angles, at most (1:
      one isotropic tap sized by the footprint's geometric mean; N: up to N taps, each sized by
      the minor axis, against moiré towards the horizon; 4 by default) (C).
    shading: "pbr" (lights, shadows, environment, reflections, GI) or "unlit": the base color
      (material x instance x vertex colors x base-color texture) shown as is, display-relative
      (through the tone mapper), plus the emission (lamps stay visible), no light, shadow,
      environment or reflection term: the fastest shading (1.5-13x), for policies that need
      shape and color only (C).
    foliage_mip_coverage: distance-scaled mip-coverage preservation factor for 1-SPP alpha-cutout
      foliage (`0.0`: exact LOD-0 alpha test / OMM parity; `> 0.0`, e.g. `0.5`–`1.0`: selects
      distance-scaled mip LOD with Castaño coverage boost to prevent distant foliage dropout) (R).

  Meshes with vertex normals are always shaded with them interpolated.
  """

  textures: Tri = "auto"
  backface_culling: bool = True
  anisotropy: int = setting(4, ge=1, le=16)
  shading: Literal["pbr", "unlit"] = "pbr"
  foliage_mip_coverage: float = runtime_field(0.0, ge=0.0, le=4.0)

  def __post_init__(self) -> None:
    """Validates the group (ValueError for an invalid value)."""
    validate(self, "surfaces")


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class Post:
  """The display transform (the exposure before it: `settings.Exposure`).

  Attributes:
    tone_mapper: "pbr_neutral" (Khronos PBR Neutral: keeps base colors; the default),
      "agx" (Blender 4.0+ AgX: clean highlight desaturation without blue-to-purple skew),
      "aces_rtx" (Omniverse RTX's ACES approximation: `omniverse`'s, close to RTX renders),
      "aces" or "clamp" (R: a uniform branch per pixel; changing it never recompiles).
    bloom_strength: additive HDR bloom intensity before tone mapping (0: off, zero cost) (R).
    bloom_threshold: exposed linear HDR luminance threshold for bloom extraction (R).
    bloom_knee: soft-knee transition width as a fraction of `bloom_threshold`, in [0, 1] (R).
    sss_strength: screen-space separable Burley SSS blend weight (0: off, zero cost) (R).
    sss_width: world-space Burley diffusion width [m] (R).
    sss_falloff: per-channel RGB scatter falloff for Burley diffusion (R).
    dof_aperture: thin-lens aperture radius [m] for DoF/Bokeh (0: off, zero cost) (R).
    dof_focus_distance: focal plane distance [m] for DoF/Bokeh (R).
    dof_max_coc: maximum Circle of Confusion radius [px] for gather Bokeh (R).
    dof_mode: "post" (tiled linear-HDR Karis-weighted gather Bokeh) or "ray" (thin-lens ray DoF)
      (R).
    denoiser: temporal-spatial denoiser on linear HDR before display ("off" or "svgf") (R).
    svgf_passes: number of variance-guided a-trous wavelet passes for SVGF, in [1, 5] (R).
    svgf_alpha: temporal exponential moving average floor for SVGF color accumulation (R).
    dof_blades: aperture blades of the ray DoF bokeh: 0 a disk, else a regular polygon of that
      many corners, at least 3 (R).
    dof_blade_rotation: counterclockwise rotation [rad] of the blade polygon in the camera frame
      (x right, y up); at 0 its first side faces +x (R).
    dof_aperture_ratio: anamorphic ratio of the ray DoF aperture: its height over its width, the
      disk or polygon squeezed horizontally above 1 (R).
  """

  tone_mapper: ToneMapperName = runtime_field("pbr_neutral")  # noqa: RUF009  # a dataclasses.field
  bloom_strength: float = runtime_field(0.0, ge=0, le=4)
  bloom_threshold: float = runtime_field(1.6, ge=0, lt=math.inf)
  bloom_knee: float = runtime_field(0.2, ge=0, le=1)
  sss_strength: float = runtime_field(0.0, ge=0, le=2)
  sss_width: float = runtime_field(0.015, gt=0, lt=math.inf)
  sss_falloff: tuple[float, float, float] = runtime_field((1.0, 0.37, 0.3))
  dof_aperture: float = runtime_field(0.0, ge=0, lt=math.inf)
  dof_focus_distance: float = runtime_field(2.0, gt=0, lt=math.inf)
  dof_max_coc: float = runtime_field(16.0, ge=1, le=64)
  dof_mode: Literal["post", "ray"] = runtime_field("post")  # a dataclasses.field
  denoiser: DenoiserName = runtime_field("off")  # noqa: RUF009  # a dataclasses.field
  svgf_passes: int = runtime_field(4, ge=1, le=5)
  svgf_alpha: float = runtime_field(0.05, gt=0.0, le=1.0)
  dof_blades: int = runtime_field(0, ge=0)
  dof_blade_rotation: float = runtime_field(0.0, gt=-math.inf, lt=math.inf)
  dof_aperture_ratio: float = runtime_field(1.0, gt=0, lt=math.inf)

  def __post_init__(self) -> None:
    """Validates the group (ValueError for an invalid value)."""
    validate(self, "post")
    if self.dof_blades in (1, 2):
      raise ValueError(f"post.dof_blades must be 0 (a disk) or at least 3, got {self.dof_blades}")
    if not is_rgb(self.sss_falloff):
      raise ValueError(f"post.sss_falloff must be an rgb triple, got {self.sss_falloff!r}")
    object.__setattr__(self, "sss_falloff", rgb_tuple(self.sss_falloff))
    if min(self.sss_falloff) <= 0.0:
      raise ValueError(f"post.sss_falloff channels must be positive, got {self.sss_falloff!r}")
