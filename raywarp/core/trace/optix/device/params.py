"""OptiX launch-parameter storage helpers (`store_words`, `store_inputs`, `_words`).

The single fixed thin-trace OptiX module (`thin_programs.ThinLaunchParams`) stays well under
OptiX's 8192 B local-copy cliff (`PARAMS_LIMIT`), and copies its launch parameters into a device
buffer via `store_words` so both eager launches and CUDA graph captures share one code path.
"""

from __future__ import annotations

import ctypes
from typing import Final, Protocol

import warp as wp

from raywarp._base.warp_structs import struct_mirror

# Launch-parameter structs above this size [bytes] run several times slower in OptiX.
PARAMS_LIMIT: Final = 8192
# (launch-parameter byte offset, value bytes) of each bound word.
type BoundWords = tuple[tuple[int, bytes], ...]

# Launch-parameter words a store copies at most (`store_words`): 16 KiB, twice `PARAMS_LIMIT`,
# within CUDA's 32764-byte kernel parameter limit.
STORE_WORDS: Final = 2 * PARAMS_LIMIT // 4
_Words = wp.types.vector(length=STORE_WORDS, dtype=wp.uint32)


class _OffsetParams(Protocol):
  """Any Warp launch-parameter struct carrying a 64-bit chunk `offset` field."""

  offset: wp.int64


@wp.kernel(enable_backward=False, module="unique")
def store_words(
  # In:
  words: _Words,
  nword: int,
  offset_word: int,
  chunk: wp.int64,
  # Out:
  out: wp.array2d[wp.uint32],
):
  """Copy i of a struct's `nword` words (`offset_word`: a launch-parameter struct's `int64`
  `offset` field; when `chunk != 0`, set to `base_offset + i * chunk` across words `offset_word`
  and `offset_word + 1`, preserving any incoming `params.offset`; -1: none): one kernel for every
  layout, compiled once."""
  i, j = wp.tid()
  if j < nword:
    v = words[j]
    if offset_word >= 0 and chunk != wp.int64(0):
      base_lo = wp.uint64(words[offset_word])
      base_hi = wp.uint64(words[offset_word + 1])
      base = wp.int64(base_lo | (base_hi << wp.uint64(32)))
      off = wp.uint64(base + wp.int64(i) * chunk)
      if j == offset_word:
        v = wp.uint32(off & wp.uint64(0xFFFFFFFF))
      elif j == offset_word + 1:
        v = wp.uint32(off >> wp.uint64(32))
    out[i, j] = v


def store_inputs(params: _OffsetParams) -> tuple[_Words, int, int]:
  """(words, word count, word index of `offset`) of `params` for `store_words`.

  Raises:
    ValueError: for a struct above `STORE_WORDS` words or not a whole number of words.
  """
  c = struct_mirror(params)
  words, nword = _words(c)
  return words, nword, type(c).offset.offset // 4


def _words(c: ctypes.Structure) -> tuple[_Words, int]:
  """(words, word count) of the ctypes mirror `c` of a Warp struct.

  Raises:
    ValueError: for a struct above `STORE_WORDS` words or not a whole number of words.
  """
  size = ctypes.sizeof(c)
  if size > 4 * STORE_WORDS or size % 4:
    raise ValueError(f"a struct of {size} bytes: not a whole number of words up to {4 * STORE_WORDS}")
  words = _Words()
  # A Warp vector is a ctypes array of its components: the struct's bytes copied in place.
  ctypes.memmove(ctypes.addressof(words), ctypes.addressof(c), size)  # pyrefly: ignore[bad-argument-type]  # a ctypes array
  return words, size // 4
