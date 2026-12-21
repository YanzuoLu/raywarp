"""A process on a kernel image (`raywarp/core/build/kernel_cache/deploy.py`), on the CPU: it loads
the modules the image holds and compiles nothing; a module the image lacks raises `MissingKernel`
with its key; a damaged image, or one built for another key or other caller modules, fails at
import, before anything loads; nothing is written. The image holds a caller module
(`probe_kernels`), declared in its key."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import raywarp
from raywarp.core.build.kernel_cache import image

KERNELS = """
import warp as wp


@wp.kernel
def add_one(a: wp.array[float]):
  i = wp.tid()
  a[i] = a[i] + 1.0
"""

OTHER = """
import warp as wp


@wp.kernel
def twice(a: wp.array[float]):
  i = wp.tid()
  a[i] = 2.0 * a[i]
"""

# Compiles `probe_kernels` on the CPU into an empty cache and writes it as an image.
BUILD = """
import shutil, sys
from pathlib import Path
import warp as wp
import raywarp.core
from raywarp.core.build.kernel_cache import image, store

out = Path(sys.argv[1])
wp.config.kernel_cache_dir = str(out / "stage")
wp.init()
import probe_kernels

module = probe_kernels.add_one.module
wp.force_load(device="cpu", modules=[module])
(block_dim,) = [bd for (_, bd) in module.execs]
ident = module.get_module_identifier(block_dim=block_dim)
cache = Path(wp.config.kernel_cache_dir)
files = tuple(sorted(p.name for p in (cache / ident).iterdir() if p.suffix in (".o", ".meta")))
root = out / "image" / image.WARP_DIR / wp.config.version
shutil.copytree(cache / ident, root / ident, ignore=lambda d, names: [n for n in names if n not in files])
(root / store.FILES).write_bytes(store.Listing.of(root))
entry = image.Entry(ident, module.name, module.get_module_hash(block_dim).hex(), block_dim, files, "test", "probe_kernels")
manifest = image.Manifest(image.process_key(modules=["probe_kernels"]), {ident: entry})
(out / "image" / image.MANIFEST).write_bytes(manifest.encode())
"""

# Runs on the image: one kernel it holds, then one it lacks.
RUN = """
import json
import warp as wp
import raywarp.core
from raywarp.core.build.kernel_cache import deploy
import probe_kernels, probe_other

a = wp.zeros(4, dtype=float, device="cpu")
wp.launch(probe_kernels.add_one, dim=4, inputs=[a], device="cpu")
wp.launch(probe_kernels.add_one, dim=4, inputs=[a], device="cpu")
missing = ""
try:
  wp.launch(probe_other.twice, dim=4, inputs=[a], device="cpu")
except deploy.MissingKernel as e:
  missing = str(e)
print(json.dumps({"values": a.numpy().tolist(), "counters": deploy.counters(), "missing": missing}))
"""


def _run(code: str, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
  path = os.pathsep.join([str(cwd), str(Path(raywarp.__file__).parents[1])])
  base = {k: v for k, v in os.environ.items() if not k.startswith("RAYWARP_KERNEL_")}
  full = {**base, "PYTHONPATH": path, "RAYWARP_CACHE_DIR": "", "PYTHONDONTWRITEBYTECODE": "1", **env}
  return subprocess.run([sys.executable, "-c", code, str(cwd)], cwd=cwd, env=full, capture_output=True, text=True, check=False)


def _tree(root: Path) -> dict[str, tuple[int, int]]:
  return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(root.rglob("*"))}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
  """A one-module CPU image (`<dir>/image`) and the kernel sources beside it."""
  root = tmp_path_factory.mktemp("kernel_image")
  (root / "probe_kernels.py").write_text(KERNELS)
  (root / "probe_other.py").write_text(OTHER)
  done = _run(BUILD, root, {})
  assert done.returncode == 0, done.stderr
  return root


@pytest.mark.slow  # four interpreters import raywarp and compile one CPU kernel
def test_image_serves_and_refuses(built: Path, tmp_path: Path) -> None:
  """The held module loads from the image, a lacking one raises `MissingKernel` naming it and the
  image, nothing compiles and the image is unchanged."""
  img = tmp_path / "image"
  shutil.copytree(built / "image", img)
  before = _tree(img)
  done = _run(RUN, built, {"RAYWARP_KERNEL_IMAGE": str(img)})
  assert done.returncode == 0, done.stderr
  result = json.loads(done.stdout.strip().splitlines()[-1])
  assert result["values"] == [2.0] * 4
  assert result["counters"]["served"] == 1
  assert result["counters"]["refused"] == 1
  assert result["counters"]["compiler_calls"] == 0
  manifest = image.read(img)
  assert "'probe_other'" in result["missing"] and manifest.digest in result["missing"]
  assert _tree(img) == before


@pytest.mark.slow  # one interpreter per damage
@pytest.mark.parametrize("damage", ["delete", "change", "key", "adapter", "module"])
def test_damaged_or_foreign_image_fails_at_import(built: Path, tmp_path: Path, damage: str) -> None:
  """A deleted or changed binary, another compile setting or another adapter fails as raywarp is
  imported, before any kernel loads, writing nothing."""
  img = tmp_path / "image"
  shutil.copytree(built / "image", img)
  env = {"RAYWARP_KERNEL_IMAGE": str(img)}
  binary = next(img.rglob("*.o"))
  if damage == "delete":
    binary.unlink()
  elif damage == "change":
    data = bytearray(binary.read_bytes())
    data[len(data) // 2] ^= 0xFF
    binary.write_bytes(bytes(data))
  elif damage == "key":
    manifest = image.read(img)
    settings = {**manifest.key["settings"], "mode": "debug"}  # pyrefly: ignore[bad-unpacking]
    (img / image.MANIFEST).write_bytes(image.Manifest({**manifest.key, "settings": settings}, manifest.entries).encode())
  elif damage == "adapter":
    adapter = tmp_path / "adapter.py"
    adapter.write_text("# another adapter\n")
    env["RAYWARP_KERNEL_ADAPTER"] = str(adapter)
  else:
    # The caller module's source as another process finds it: a comment added.
    edited = tmp_path / "edited"
    shutil.copytree(built, edited, ignore=shutil.ignore_patterns("image"))
    (edited / "probe_kernels.py").write_text(KERNELS + "# edited\n")
    built = edited
  before = _tree(img)
  done = _run("import raywarp.core", built, env)
  assert done.returncode != 0
  assert "ImageError" in done.stderr
  expected = {"delete": "missing", "change": "content of", "key": "settings", "adapter": "adapter", "module": "modules"}[damage]
  assert expected in done.stderr
  assert _tree(img) == before


@pytest.mark.slow  # one interpreter imports raywarp
def test_declared_modules_must_match_the_image(built: Path, tmp_path: Path) -> None:
  """A process declaring other caller modules than the image's fails, also once the image is
  deployed; declaring the same ones passes."""
  img = tmp_path / "image"
  shutil.copytree(built / "image", img)
  code = """
import sys
from pathlib import Path
import raywarp.core
from raywarp.core.build.kernel_cache import deploy
img = Path(sys.argv[2])
deploy.deploy(img, modules=["probe_kernels"])
try:
  deploy.deploy(img, modules=["probe_kernels", "probe_other"])
except deploy.ImageError as e:
  print("REFUSED", e)
"""
  done = subprocess.run(
    [sys.executable, "-c", code, str(built), str(img)],
    cwd=built,
    env={
      **{k: v for k, v in os.environ.items() if not k.startswith("RAYWARP_KERNEL_")},
      "PYTHONPATH": os.pathsep.join([str(built), str(Path(raywarp.__file__).parents[1])]),
      "RAYWARP_CACHE_DIR": "",
      "RAYWARP_KERNEL_IMAGE": str(img),
    },
    capture_output=True,
    text=True,
    check=False,
  )
  assert done.returncode == 0, done.stderr
  assert "REFUSED" in done.stdout and "probe_other" in done.stdout
