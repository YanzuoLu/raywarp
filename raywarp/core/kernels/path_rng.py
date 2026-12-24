# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-License-Identifier: Apache-2.0
"""Owen-scrambled Sobol patterns from Cycles' kernel/sample and kernel/tables.h."""

from __future__ import annotations

import functools
from typing import Final

import numpy as np
import warp as wp

IID: Final = 0
SOBOL: Final = 1
BLUE_NOISE: Final = 2
BLUE_NOISE_FIRST: Final = 3


@wp.struct
class Sampler:
  mode: int
  length: wp.uint32
  mask: wp.uint32
  directions: wp.array2d[wp.uint32]


@functools.cache
def _table(device: str) -> wp.array:
  # The first dimension is the van der Corput sequence and needs no table.
  vectors = (
    (
      0x1,
      0x3,
      0x5,
      0xF,
      0x11,
      0x33,
      0x55,
      0xFF,
      0x101,
      0x303,
      0x505,
      0xF0F,
      0x1111,
      0x3333,
      0x5555,
      0xFFFF,
      0x10001,
      0x30003,
      0x50005,
      0xF000F,
      0x110011,
      0x330033,
      0x550055,
      0xFF00FF,
      0x1010101,
      0x3030303,
      0x5050505,
      0xF0F0F0F,
      0x11111111,
      0x33333333,
      0x55555555,
      0xFFFFFFFF,
    ),
    (
      0x1,
      0x3,
      0x6,
      0x9,
      0x17,
      0x3A,
      0x71,
      0xA3,
      0x116,
      0x339,
      0x677,
      0x9AA,
      0x1601,
      0x3903,
      0x7706,
      0xAA09,
      0x10117,
      0x3033A,
      0x60671,
      0x909A3,
      0x171616,
      0x3A3939,
      0x717777,
      0xA3AAAA,
      0x1170001,
      0x33A0003,
      0x6710006,
      0x9A30009,
      0x16160017,
      0x3939003A,
      0x77770071,
      0xAAAA00A3,
    ),
    (
      0x1,
      0x3,
      0x4,
      0xA,
      0x1F,
      0x2E,
      0x45,
      0xC9,
      0x11B,
      0x2A4,
      0x79A,
      0xB67,
      0x101E,
      0x302D,
      0x4041,
      0xA0C3,
      0x1F104,
      0x2E28A,
      0x457DF,
      0xC9BAE,
      0x11A105,
      0x2A7289,
      0x79E7DB,
      0xB6DBA4,
      0x100011A,
      0x30002A7,
      0x400079E,
      0xA000B6D,
      0x1F001001,
      0x2E003003,
      0x45004004,
      0xC900A00A,
    ),
  )
  return wp.array(np.asarray(vectors, dtype=np.uint32), dtype=wp.uint32, device=device)


def configuration(pattern: str, count: int, device: str) -> Sampler:
  """Resolve a Blender final-frame sampling pattern and its sequence length."""
  s = Sampler()
  s.mode = {
    "INDEPENDENT": IID,
    "TABULATED_SOBOL": IID,
    "SOBOL_BURLEY": SOBOL,
    "AUTOMATIC": BLUE_NOISE,
    "BLUE_NOISE_PURE": BLUE_NOISE,
    "BLUE_NOISE_ROUND": BLUE_NOISE,
    "BLUE_NOISE_FIRST": BLUE_NOISE_FIRST,
  }[pattern]
  length = count
  if pattern == "BLUE_NOISE_FIRST":
    length -= 1
  elif pattern == "BLUE_NOISE_ROUND":
    length = 1 << (count - 1).bit_length()
  s.length = length
  bits = max(0, count - 2).bit_length()
  s.mask = ((1 << bits) - 1) << (32 - bits)
  s.directions = _table(device)
  return s


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  return __brev(n);
  #else
  n = ((n >> 1) & 0x55555555u) | ((n & 0x55555555u) << 1);
  n = ((n >> 2) & 0x33333333u) | ((n & 0x33333333u) << 2);
  n = ((n >> 4) & 0x0f0f0f0fu) | ((n & 0x0f0f0f0fu) << 4);
  n = ((n >> 8) & 0x00ff00ffu) | ((n & 0x00ff00ffu) << 8);
  return (n >> 16) | (n << 16);
  #endif
  """
)
def reverse(n: wp.uint32) -> wp.uint32: ...


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  return __clz(n);
  #else
  int r = 0;
  while ((n & 0x80000000u) == 0) { ++r; n <<= 1; }
  return r;
  #endif
  """
)
def leading(n: wp.uint32) -> int: ...


@wp.func
def pcg(key: int, sample: int, dimension: int) -> float:
  return wp.randf(wp.rand_init(key, sample * 0x1F123BB5 + dimension))


@wp.func
def expand(n: wp.uint32) -> wp.uint32:
  n &= wp.uint32(0xFFFF)
  n = (n ^ (n << wp.uint32(8))) & wp.uint32(0x00FF00FF)
  n = (n ^ (n << wp.uint32(4))) & wp.uint32(0x0F0F0F0F)
  n = (n ^ (n << wp.uint32(2))) & wp.uint32(0x33333333)
  return (n ^ (n << wp.uint32(1))) & wp.uint32(0x55555555)


@wp.func
def hash_hp(n: wp.uint32) -> wp.uint32:
  n ^= n >> wp.uint32(16)
  n *= wp.uint32(0x21F0AAAD)
  n ^= n >> wp.uint32(15)
  n *= wp.uint32(0xD35A2D97)
  n ^= n >> wp.uint32(15)
  return n ^ wp.uint32(0xE6FE3BEB)


@wp.func
def rotate(n: wp.uint32, shift: wp.uint32) -> wp.uint32:
  return (n << shift) | (n >> (wp.uint32(32) - shift))


@wp.func
def seed_hash(n: wp.uint32) -> wp.uint32:
  a = wp.uint32(0xDEADBF00) + n
  b = wp.uint32(0xDEADBF00)
  c = wp.uint32(0xDEADBF00)
  c = (c ^ b) - rotate(b, wp.uint32(14))
  a = (a ^ c) - rotate(c, wp.uint32(11))
  b = (b ^ a) - rotate(a, wp.uint32(25))
  c = (c ^ b) - rotate(b, wp.uint32(16))
  a = (a ^ c) - rotate(c, wp.uint32(4))
  b = (b ^ a) - rotate(a, wp.uint32(14))
  return (c ^ b) - rotate(b, wp.uint32(24))


@wp.func
def owen(n: wp.uint32, seed: wp.uint32, base4: bool) -> wp.uint32:
  n ^= n * wp.uint32(0x3D20ADEA)
  if base4:
    n ^= (n >> wp.uint32(1)) & (n << wp.uint32(1)) & wp.uint32(0x55555555)
  n += seed
  n *= (seed >> wp.uint32(16)) | wp.uint32(1)
  if base4:
    n ^= (n >> wp.uint32(1)) & (n << wp.uint32(1)) & wp.uint32(0x55555555)
  n ^= n * wp.uint32(0x05526C56)
  return n ^ (n * wp.uint32(0x53A22864))


@wp.func
def pixel_index(s: Sampler, x: wp.uint32, y: wp.uint32, seed: wp.uint32) -> int:
  if s.mode == wp.static(SOBOL):
    qx = wp.uint32(1103515245) * ((x >> wp.uint32(1)) ^ y)
    qy = wp.uint32(1103515245) * ((y >> wp.uint32(1)) ^ x)
    return int((wp.uint32(1103515245) * (qx ^ (qy >> wp.uint32(3)))) ^ seed)
  z = (expand(x) << wp.uint32(1)) | expand(y)
  return int(reverse(owen(reverse(z), seed_hash(seed), True)))


@wp.func
def prepare(s: Sampler, key: int, sample: int, dimension: int, salt: wp.uint32) -> tuple[wp.uint32, wp.uint32]:
  index = wp.uint32(sample)
  seed = wp.uint32(key)
  mask = s.mask
  if s.mode != wp.static(SOBOL):
    mask = wp.uint32(0xFFFFFFFF)
    if s.mode == wp.static(BLUE_NOISE_FIRST) and sample == 0:
      index = seed
      seed = wp.uint32(0x0CD0519F)
    else:
      index = index + seed * s.length
      seed = wp.uint32(0)
      if s.mode == wp.static(BLUE_NOISE_FIRST):
        index -= wp.uint32(1)
  seed ^= hash_hp(wp.uint32(dimension))
  return owen(reverse(index), seed ^ salt, False) & mask, seed


@wp.func
def scramble(s: Sampler, index: wp.uint32, axis: int, seed: wp.uint32) -> float:
  result = wp.uint32(0)
  if axis == 0:
    result = reverse(index)
  else:
    i = int(0)
    while index != wp.uint32(0):
      j = leading(index)
      result ^= s.directions[axis - 1, i + j]
      i += j + 1
      index <<= wp.uint32(j)
      index <<= wp.uint32(1)
  return wp.float32(reverse(owen(result, seed, False))) * wp.static(1.0 / 4294967808.0)


@wp.func
def sample1(s: Sampler, key: int, sample: int, dimension: int) -> float:
  if s.mode == wp.static(IID):
    return pcg(key, sample, dimension)
  idx, seed = prepare(s, key, sample, dimension, wp.uint32(0xBFF95BFE))
  return scramble(s, idx, 0, seed ^ wp.uint32(0x635C77BD))


@wp.func
def sample2(s: Sampler, key: int, sample: int, dimension: int) -> wp.vec2:
  if s.mode == wp.static(IID):
    return wp.vec2(pcg(key, sample, dimension), pcg(key, sample, dimension + 1))
  idx, seed = prepare(s, key, sample, dimension, wp.uint32(0xF8ADE99A))
  return wp.vec2(scramble(s, idx, 0, seed ^ wp.uint32(0xE0AAAF76)), scramble(s, idx, 1, seed ^ wp.uint32(0x94964D4E)))


@wp.func
def sample3(s: Sampler, key: int, sample: int, dimension: int) -> wp.vec3:
  if s.mode == wp.static(IID):
    return wp.vec3(pcg(key, sample, dimension), pcg(key, sample, dimension + 1), pcg(key, sample, dimension + 2))
  idx, seed = prepare(s, key, sample, dimension, wp.uint32(0xCAA726AC))
  return wp.vec3(
    scramble(s, idx, 0, seed ^ wp.uint32(0x9E78E391)),
    scramble(s, idx, 1, seed ^ wp.uint32(0x67C33241)),
    scramble(s, idx, 2, seed ^ wp.uint32(0x78C395C5)),
  )


@wp.func
def sample4(s: Sampler, key: int, sample: int, dimension: int) -> wp.vec4:
  if s.mode == wp.static(IID):
    return wp.vec4(
      pcg(key, sample, dimension),
      pcg(key, sample, dimension + 1),
      pcg(key, sample, dimension + 2),
      pcg(key, sample, dimension + 3),
    )
  idx, seed = prepare(s, key, sample, dimension, wp.uint32(0xC2C1A055))
  return wp.vec4(
    scramble(s, idx, 0, seed ^ wp.uint32(0x39468210)),
    scramble(s, idx, 1, seed ^ wp.uint32(0xE9D8A845)),
    scramble(s, idx, 2, seed ^ wp.uint32(0x5F32B482)),
    scramble(s, idx, 3, seed ^ wp.uint32(0x1524CC56)),
  )
