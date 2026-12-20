"""The display transform (device code): tone mappers, sRGB, colour science and the grading."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from raywarp.core.post.grading.lut import (
    LUT_PRESETS as LUT_PRESETS,
  )
  from raywarp.core.post.grading.lut import (
    CubeLUT as CubeLUT,
  )
  from raywarp.core.post.grading.lut import (
    Lut3DParams as Lut3DParams,
  )
  from raywarp.core.post.grading.lut import (
    Lut3DPass as Lut3DPass,
  )
  from raywarp.core.post.grading.lut import (
    apply_lut_3d_hdr as apply_lut_3d_hdr,
  )
  from raywarp.core.post.grading.lut import (
    apply_lut_3d_u8 as apply_lut_3d_u8,
  )
  from raywarp.core.post.grading.lut import (
    load_cube_lut as load_cube_lut,
  )
  from raywarp.core.post.grading.lut import (
    lut_preset as lut_preset,
  )
  from raywarp.core.post.grading.lut import (
    save_cube_lut as save_cube_lut,
  )

_LUT_EXPORTS = frozenset({
  "LUT_PRESETS",
  "CubeLUT",
  "Lut3DParams",
  "Lut3DPass",
  "apply_lut_3d_hdr",
  "apply_lut_3d_u8",
  "load_cube_lut",
  "lut_preset",
  "save_cube_lut",
})

__all__ = sorted(_LUT_EXPORTS)


def __getattr__(name: str) -> object:
  """Lazily re-exports 3D LUT symbols from `lut` on first access."""
  if name in _LUT_EXPORTS:
    from raywarp.core.post.grading import lut  # noqa: PLC0415

    return getattr(lut, name)
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
