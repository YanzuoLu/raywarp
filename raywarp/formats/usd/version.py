"""The USD converter's code version: `CONVERTER` (its output version) and the digest of raywarp's
MDL library, which the `.rayw` cache key (`api.cache_key`) and the MDL conversion cache
(`mdl.memo`) read.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Final

from raywarp.cache.code_version import code_digest
from raywarp.formats.usd.options import MDL_LIBRARY

# The converter's output version (part of the cache key): bumped by every change that changes what
# a stage converts to, wherever it is (raywarp.formats.usd / scene, the core modules the build
# imports such as `raywarp._base.types`, the MDL library); the converter golden test compares
# fixture conversions with a checked-in golden and fails until it is bumped. `converter_digest()`
# additionally AST-hashes `raywarp/formats/usd/` so converter source edits never serve stale `.rayw`
# files even before a golden bump.
CONVERTER: Final = 8
_PACKAGE: Final = Path(__file__).parent


@functools.cache
def converter_digest() -> str:
  """The AST content digest of the USD converter's Python sources (`raywarp/formats/usd/`)."""
  files = sorted(p for p in _PACKAGE.rglob("*.py") if p.is_file())
  return code_digest((p.relative_to(_PACKAGE).as_posix(), p.read_bytes()) for p in files)


@functools.cache
def mdl_library_digest() -> str:
  """The content digest of raywarp's MDL library (`MDL_LIBRARY`: modules the build reads, not
  recorded as dependencies: they sit at another path on every machine)."""
  files = sorted(p for p in MDL_LIBRARY.rglob("*") if p.is_file())
  return code_digest((p.relative_to(MDL_LIBRARY).as_posix(), p.read_bytes()) for p in files)
