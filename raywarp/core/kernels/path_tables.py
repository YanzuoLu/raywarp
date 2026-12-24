# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-License-Identifier: Apache-2.0
"""Cycles' path closure lookup data from fbe6228777e7, intern/cycles/scene/shader.tables."""

from __future__ import annotations

import functools
from importlib.resources import files
from typing import Final

import numpy as np
import warp as wp

GGX_E: Final = 0
GGX_EAVG: Final = 1024
GLASS_E: Final = 1056
GLASS_EAVG: Final = 5152
GLASS_INV_E: Final = 5408
GLASS_INV_EAVG: Final = 9504
SCHLICK_IOR: Final = 9760
SCHLICK: Final = 13856
SHEEN: Final = 17952


@functools.cache
def device_tables(device: str) -> wp.array:
  with (files("raywarp.data") / "path_bsdf.npz").open("rb") as stream, np.load(stream) as data:
    return wp.array(data["tables"], dtype=wp.float32, device=device)


@wp.func
def lookup1(table: wp.array1d[float], a: float, offset: int, size: int) -> float:
  u = wp.clamp(a, 0.0, 1.0) * float(size - 1)
  i = int(u)
  j = wp.min(i + 1, size - 1)
  return wp.lerp(table[offset + i], table[offset + j], u - float(i))


@wp.func
def lookup2(table: wp.array1d[float], a: float, b: float, offset: int, size: int) -> float:
  v = wp.clamp(b, 0.0, 1.0) * float(size - 1)
  i = int(v)
  j = wp.min(i + 1, size - 1)
  return wp.lerp(lookup1(table, a, offset + size * i, size), lookup1(table, a, offset + size * j, size), v - float(i))


@wp.func
def lookup3(table: wp.array1d[float], a: float, b: float, c: float, offset: int, size: int) -> float:
  w = wp.clamp(c, 0.0, 1.0) * float(size - 1)
  i = int(w)
  j = wp.min(i + 1, size - 1)
  stride = size * size
  return wp.lerp(lookup2(table, a, b, offset + stride * i, size), lookup2(table, a, b, offset + stride * j, size), w - float(i))
