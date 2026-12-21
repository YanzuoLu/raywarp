"""Warp module binaries of a kernel cache, laid out as the asset store reads them
(`raywarp/core/build/kernel_cache/pack.py`).

  python -m tools.release.kernel_store pack OUT [--warp-cache DIR]
  python -m tools.release.kernel_store merge OUT SRC ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

from raywarp.core.build.kernel_cache import pack as pack_lib


def main(argv: list[str] | None = None) -> None:
  """The command line."""
  p = argparse.ArgumentParser(description=pack_lib.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(dest="cmd", required=True)
  s = sub.add_parser("pack")
  s.add_argument("out", type=Path)
  s.add_argument("--warp-cache", type=Path, default=None)
  s = sub.add_parser("merge")
  s.add_argument("out", type=Path)
  s.add_argument("sources", type=Path, nargs="+")
  a = p.parse_args(argv)
  if a.cmd == "pack":
    pack_lib.pack(a.out, a.warp_cache)
  else:
    pack_lib.merge(a.out, a.sources)


if __name__ == "__main__":
  main()
