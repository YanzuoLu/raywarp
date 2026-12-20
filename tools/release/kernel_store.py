"""The kernel store's prebuilt kernels (`raywarp/core/build/kernel_cache/remote.py`): every OptiX
PTX variant of this source tree, and the Warp module binaries a warm cache holds.

  python -m tools.release.kernel_store build-ptx OUT [--arch 89 ...] [-j N]
  python -m tools.release.kernel_store pack OUT [--warp-cache DIR]
  python -m tools.release.kernel_store merge OUT SRC ...
  python -m tools.release.kernel_store pin OUT
  python -m tools.release.kernel_store publish OUT --bucket OWNER/NAME --prefix P   # user-approved

`build-ptx`: compiles every OptiX PTX (thin, fast, fast alpha tail, and each rich kind with each
gate set: anisotropy, IES, light BVH, light linking) for each `--arch` (a PTX target, at most
`context.MAX_PTX_ARCH`) into `OUT/cache/sm<arch>/ptx/` (raywarp's PTX cache layout, one per arch: a
cache keeps `pipeline.MAX_CACHED_PTX`), N at a time. No GPU needed: NVRTC runs on the CPU. `pack`:
lays out every `OUT/cache/*/ptx/` and the Warp kernel cache's module
binaries (`--warp-cache`, default Warp's) as the store reads them, under `OUT/store/`: each file
xz-compressed beside a `files.json` (sha256 and size decompressed). `merge`: the union of packed
stores `SRC/store/` (one per GPU architecture) under `OUT/store/`; a path two stores list with
different contents fails. `pin`: writes the sha256 of each `OUT/store/` `files.json` into
`raywarp/core/build/kernel_cache/kernel_pins.py`. `publish`: uploads `OUT/store/` to the bucket
under `P`, each `files.json` last. Never run `publish` without the user's go.

A release: `build-ptx` (CPU) and `pack` (one GPU job per architecture), `merge`, `pin`, `publish`
to `kernels/<kernel_pins.RELEASE>`, then commit the pins and tag.
"""

from __future__ import annotations

import argparse
import itertools
import json
import lzma
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Final

from raywarp.core.build.kernel_cache import store

if TYPE_CHECKING:
  import warp as wp

  from raywarp.core.trace.optix.pipeline import PtxCompile


def _ptx_jobs(arch: int) -> list[tuple[str, Callable[[], wp.Module], str]]:
  """(cache key, module builder, code version) of every OptiX PTX for target `arch`."""
  from raywarp.core.build.kernel_cache import kernel_code  # noqa: PLC0415
  from raywarp.core.trace.optix import thin_optix as t  # noqa: PLC0415
  from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs, thin_programs  # noqa: PLC0415

  jobs: list[tuple[str, Callable[[], wp.Module], str]] = [
    (t.thin_ptx_key(arch), thin_programs.build_thin, kernel_code.program_digest("thin")),
    (t.fast_ptx_key(arch), thin_fast_programs.build_thin_fast, kernel_code.program_digest("fast")),
    (t.fast_ptx_key(arch, alpha_tail=True), thin_fast_programs.build_thin_fast_alpha, kernel_code.program_digest("fast")),
  ]
  bounce = (thin_fast_rich_programs.RICH_KIND_BOUNCE, thin_fast_rich_programs.RICH_KIND_GLASS_BOUNCE)
  for kind in thin_fast_rich_programs.RICH_KINDS:
    for aniso, ies, bvh, link in itertools.product((False, True), repeat=4):
      if aniso and kind in bounce:
        continue
      gates = {"aniso": aniso, "ies": ies, "light_bvh": bvh, "light_linking": link}
      jobs.append(
        (
          t.rich_ptx_key(arch, kind, **gates),
          t._rich_builder(kind, **gates),  # noqa: SLF001
          kernel_code.rich_program_digest(kind, ies=ies, light_bvh=bvh, light_linking=link),
        )
      )
  return jobs


def build_ptx(out: Path, archs: list[int], workers: int) -> None:
  """Compiles every OptiX PTX for `archs` into `out / "cache" / f"sm{arch}" / "ptx"`, `workers` at a
  time."""
  os.environ["RAYWARP_KERNEL_STORE"] = ""  # compile: never download what this builds
  import warp as wp  # noqa: PLC0415

  from raywarp.core.trace.optix.pipeline import PtxCompile  # noqa: PLC0415

  wp.init()
  todo = [(arch, *job) for arch in archs for job in _ptx_jobs(arch)]
  start = time.perf_counter()
  running: list[tuple[str, float, PtxCompile]] = []
  for i, (arch, key, build, code) in enumerate(todo):
    while len(running) >= workers:
      running = _reap(running)
    os.environ["RAYWARP_CACHE_DIR"] = str(out / "cache" / f"sm{arch}")  # read as a compile starts
    running.append((key, time.perf_counter(), PtxCompile(build, arch, key, code_version=code)))
    print(f"[{i + 1}/{len(todo)}] sm{arch} {key}", flush=True)
  while running:
    running = _reap(running)
  print(f"built {len(todo)} PTX in {time.perf_counter() - start:.0f}s", flush=True)


def _reap(running: list[tuple[str, float, PtxCompile]]) -> list[tuple[str, float, PtxCompile]]:
  """`running` without the compiles that finished (waits a moment when none did)."""
  left = []
  for key, t0, job in running:
    if job.done:
      job.result()  # raises a compile error
      print(f"  done {key} {time.perf_counter() - t0:.0f}s", flush=True)
    else:
      left.append((key, t0, job))
  if len(left) == len(running):
    time.sleep(0.5)
  return left


def pack(out: Path, warp_cache: Path | None) -> None:
  """Lays out every `out / "cache" / * / "ptx"` and `warp_cache`'s module binaries under
  `out / "store"`."""
  import warp as wp  # noqa: PLC0415

  wp.init()
  dest = out / "store"
  ptx: dict[str, Path] = {}
  for p in sorted((out / "cache").glob("*/ptx/*.ptx")):
    code = json.loads(p.with_suffix(".json").read_text())["code"]
    ptx[f"{p.stem}.{code}.ptx"] = p
  _layout(ptx, dest / "ptx")
  if warp_cache is None and wp.config.kernel_cache_dir is None:
    raise SystemExit("Warp's kernel cache is off: pass --warp-cache")
  root = warp_cache or Path(str(wp.config.kernel_cache_dir))
  mods: dict[str, Path] = {}
  for d in sorted(root.glob("wp_*")):
    meta = sorted(d.glob("*.meta"))
    # Cubins only (raywarp sets `wp.config.cuda_output = "cubin"`): a `.ptx` module is an OptiX
    # program's, which `OUT/store/ptx` carries (and NVRTC numbers its registers differently run to
    # run, so two architectures' jobs would ship two `sm89.ptx` of one module).
    bins = sorted(d.glob("*.cubin"))
    if meta and bins:
      mods |= {f"{d.name}/{p.name}": p for p in (*meta, *bins)}
  _layout(mods, dest / "warp" / wp.config.version)
  print(f"packed {len(ptx)} PTX and {len(mods)} Warp files into {dest}")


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


PINS: Final = Path(__file__).resolve().parents[2] / "raywarp" / "core" / "build" / "kernel_cache" / "kernel_pins.py"


def pin(out: Path) -> None:
  """Writes the sha256 of every `out / "store"` `files.json` into `kernel_pins.PINS`."""
  root = out / "store"
  pins = {p.parent.relative_to(root).as_posix(): store.sha256_of(p) for p in sorted(root.rglob(store.FILES))}
  text = PINS.read_text()
  head, sep, _ = text.partition("PINS: Final[dict[str, str]] = ")
  if not sep:
    raise SystemExit(f"{PINS}: no PINS assignment")
  body = "".join(f'  "{sub}": "{sha}",\n' for sub, sha in pins.items())
  PINS.write_text(f"{head}{sep}{{\n{body}}}\n")
  print(f"pinned {len(pins)} listings in {PINS}")


def publish(out: Path, bucket: str, prefix: str) -> None:
  """Uploads `out / "store"` under `bucket/prefix`, every `files.json` last."""
  src = out / "store"
  dest = f"hf://buckets/{bucket}/{prefix.strip('/')}"
  subprocess.run(["hf", "buckets", "sync", str(src), dest, "--exclude", f"*{store.FILES}"], check=True)
  for listing in sorted(src.rglob(store.FILES)):
    subprocess.run(["hf", "buckets", "cp", str(listing), f"{dest}/{listing.relative_to(src).as_posix()}"], check=True)
  print(f"published {dest}")


def main(argv: list[str] | None = None) -> None:
  """The command line."""
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(dest="cmd", required=True)
  s = sub.add_parser("build-ptx")
  s.add_argument("out", type=Path)
  s.add_argument("--arch", type=int, action="append", default=None)
  s.add_argument("-j", type=int, default=os.cpu_count() or 4)
  s = sub.add_parser("pack")
  s.add_argument("out", type=Path)
  s.add_argument("--warp-cache", type=Path, default=None)
  s = sub.add_parser("merge")
  s.add_argument("out", type=Path)
  s.add_argument("sources", type=Path, nargs="+")
  s = sub.add_parser("pin")
  s.add_argument("out", type=Path)
  s = sub.add_parser("publish")
  s.add_argument("out", type=Path)
  s.add_argument("--bucket", required=True)
  s.add_argument("--prefix", required=True)
  a = p.parse_args(argv)
  if a.cmd == "build-ptx":
    build_ptx(a.out, a.arch or [89], a.j)
  elif a.cmd == "pack":
    pack(a.out, a.warp_cache)
  elif a.cmd == "merge":
    merge(a.out, a.sources)
  elif a.cmd == "pin":
    pin(a.out)
  else:
    publish(a.out, a.bucket, a.prefix)


if __name__ == "__main__":
  main()
