"""UDIM texture sets (`<UDIM>` in a texture's file path): the tiles of a set, found once.

The set becomes one atlas image (`raywarp.scene.images.decode.UdimSet`: tile 1001 + u + 10 v at
column u, row v from the bottom; one UV scale, no per-tile lookup in the kernels), decoded at build
like any file: 8-bit and float (OpenEXR, Radiance) tiles alike, in the tiles' own pixel type.

Tiles are found from the template the USD resolver resolves (`UdimUtils.ResolveUdimPath`: the
first tile that exists): one directory listing per set on a file system, the resolver's per-tile
probes (`ResolveUdimTilePaths`, 100 per set) inside a package only, where they cost no file
system round trip (a probe per tile is a network round trip on a mounted bucket: 30+ min for a
set of 2.5k UDIM inputs).
"""

from __future__ import annotations

import os
import re
from typing import Final

from pxr import Sdf, Usd, UsdShade

from raywarp.formats.usd import util
from raywarp.scene.images import files
from raywarp.scene.images.decode import UdimSet

# Tiles per UDIM row (1001..1010 on v = 0); valid USD UDIM range (1001..1100); the UDIM token.
_ROW: Final = 10
_FIRST: Final = 1001
_LAST: Final = 1100
_TOKEN: Final = "<UDIM>"


def is_template(path: str) -> bool:
  """Whether an authored file path is a UDIM set's template."""
  return bool(UsdShade.UdimUtils.IsUdimIdentifier(path))


def template_layer(attr: Usd.Attribute, time: util.Time | None = None) -> Sdf.Layer | None:
  """The layer whose authored file value anchors attribute `attr`'s UDIM path (None: none)."""
  t = util.current_time() if time is None else time
  spec = next((s for s in attr.GetPropertyStack(t) if s.HasDefaultValue() or s.HasInfo("timeSamples")), None)
  if spec is None:
    spec = next((s for s in attr.GetPropertyStack(Usd.TimeCode.Default()) if s.HasDefaultValue()), None)
  return spec.layer if spec is not None else None


def tile_set(template: str, layer: Sdf.Layer, fill: tuple[float, float, float, float]) -> UdimSet | None:
  """The tiles of the UDIM set `template` authored in `layer` (None: no tile resolves); `fill`:
  the atlas' empty cells."""
  resolved = UsdShade.UdimUtils.ResolveUdimPath(template, layer)
  if not resolved:
    return None
  if files.is_packaged(resolved):
    pairs = [(path, int(tile)) for path, tile in UsdShade.UdimUtils.ResolveUdimTilePaths(template, layer)]
  else:
    resolved = os.path.normpath(resolved)  # one name per set, however its layers spell the path
    pairs = _listed(resolved)
  found = {((t - _FIRST) % _ROW, (t - _FIRST) // _ROW): path for path, t in pairs if _FIRST <= t <= _LAST}
  if not found:
    return None
  return UdimSet(template=resolved, tiles=tuple(sorted(found.items(), key=lambda kv: (kv[0][1], kv[0][0]))), fill=fill)


def _listed(resolved: str) -> list[tuple[str, int]]:
  """(file, tile) of the files of a resolved template's directory that match it (one listing)."""
  folder, name = os.path.split(resolved)
  head, _, tail = name.partition(_TOKEN)
  pattern = re.compile(re.escape(head) + r"(\d{4})" + re.escape(tail))
  try:
    names = os.listdir(folder)
  except OSError:
    return []
  return [
    (os.path.join(folder, n), t)
    for n in names
    if (m := pattern.fullmatch(n)) and _FIRST <= (t := int(m.group(1))) <= _LAST
  ]
