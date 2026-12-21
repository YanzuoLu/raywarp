"""Warp module binaries of a kernel cache, laid out as the asset store reads them
(`raywarp/core/build/kernel_cache/store.py`).

  python -m tools.release.kernel_store pack OUT [--warp-cache DIR]
  python -m tools.release.kernel_store merge OUT SRC ...

`pack`: lays out the Warp kernel cache's module binaries (`--warp-cache`, default Warp's) under
`OUT/store/warp/<warp version>/`: each file xz-compressed beside a `files.json` (sha256 and size
decompressed). `merge`: the union of packed stores `SRC/store/` (one per GPU architecture) under
`OUT/store/`; a path two stores list with different contents fails.
"""

from __future__ import annotations

import argparse
import json
import lzma
import shutil
from pathlib import Path

from raywarp.core.build.kernel_cache import store


def pack(out: Path, warp_cache: Path | None) -> None:
  """Lays out `warp_cache`'s module binaries under `out / "store"`."""
  import warp as wp  # noqa: PLC0415

  wp.init()
  dest = out / "store"
  if warp_cache is None and wp.config.kernel_cache_dir is None:
    raise SystemExit("Warp's kernel cache is off: pass --warp-cache")
  root = warp_cache or Path(str(wp.config.kernel_cache_dir))
  mods: dict[str, Path] = {}
  for d in sorted(root.glob("wp_*")):
    meta = sorted(d.glob("*.meta"))
    # Cubins only (raywarp sets `wp.config.cuda_output = "cubin"`).
    bins = sorted(d.glob("*.cubin"))
    if meta and bins:
      mods |= {f"{d.name}/{p.name}": p for p in (*meta, *bins)}
  _layout(mods, dest / "warp" / wp.config.version)
  print(f"packed {len(mods)} Warp files into {dest}")


def _compress(src: Path, dst: Path) -> None:
  """`src` xz-compressed into `dst`."""
  dst.parent.mkdir(parents=True, exist_ok=True)
  with src.open("rb") as r, lzma.open(dst, "wb", preset=6) as w:
    shutil.copyfileobj(r, w, store.CHUNK)


def _layout(files: dict[str, Path], dest: Path) -> None:
  """`files` (store path -> local file) xz-compressed under `dest`, with their `files.json`."""
  for rel, path in files.items():
    _compress(path, dest / store.remote_name(rel))
  dest.mkdir(parents=True, exist_ok=True)
  (dest / store.FILES).write_bytes(store.Listing.encode(files))


def merge(out: Path, sources: list[Path]) -> None:
  """The union of packed stores `sources` under `out / "store"` (SystemExit: a path two list with
  different contents)."""
  dest = out / "store"
  merged: dict[str, dict[str, tuple[str, int]]] = {}
  for src in sources:
    root = src / "store"
    for path in sorted(root.rglob(store.FILES)):
      sub = path.parent.relative_to(root).as_posix()
      into = merged.setdefault(sub, {})
      for rel, entry in store.Listing.parse(path.read_bytes()).files.items():
        if into.get(rel, entry) != entry:
          raise SystemExit(f"{src}: {sub}/{rel} differs from an earlier store's ({entry} != {into[rel]})")
        if rel not in into:
          into[rel] = entry
          target = dest / sub / store.remote_name(rel)
          target.parent.mkdir(parents=True, exist_ok=True)
          shutil.copyfile(path.parent / store.remote_name(rel), target)
  for sub, files in merged.items():
    listed = {rel: [sha, size] for rel, (sha, size) in sorted(files.items())}
    (dest / sub).mkdir(parents=True, exist_ok=True)
    (dest / sub / store.FILES).write_bytes(json.dumps({"files": listed}, indent=0, sort_keys=True).encode())
    print(f"{sub}: {len(files)} files")


def main(argv: list[str] | None = None) -> None:
  """The command line."""
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(dest="cmd", required=True)
  s = sub.add_parser("pack")
  s.add_argument("out", type=Path)
  s.add_argument("--warp-cache", type=Path, default=None)
  s = sub.add_parser("merge")
  s.add_argument("out", type=Path)
  s.add_argument("sources", type=Path, nargs="+")
  a = p.parse_args(argv)
  if a.cmd == "pack":
    pack(a.out, a.warp_cache)
  else:
    merge(a.out, a.sources)


if __name__ == "__main__":
  main()
