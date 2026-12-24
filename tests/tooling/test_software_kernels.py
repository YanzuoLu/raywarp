"""The software renderer's kernel set (`raywarp/core/build/kernel_cache/software.py`) and the
kernel image files it writes (`image.py`): coverage of the source, manifest round trip, file and
key checks."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import pytest
import warp as wp

from raywarp.core.build.kernel_cache import image, store
from raywarp.core.build.kernel_cache import software as software_kernels


@pytest.mark.slow  # defines every module of the set (about a minute on the CPU)
def test_set_defines_every_kernel_of_the_source() -> None:
  """Every `@wp.kernel` of the source outside `EXCLUDED` comes out of the set, every function
  defining one is a family's, and each module variant has a full hash."""
  universe = software_kernels.define(log=lambda _: None)
  assert software_kernels.uncovered(universe) == []
  assert software_kernels.factories_without_family() == []
  rows = universe.plan()
  assert len({r["dir"] for r in rows}) == len(rows)
  assert all(len(str(r["hash"])) == 64 for r in rows)
  # Two variants of one module live side by side: the LBVH at its reduce block and at 256.
  lbvh = {r["block_dim"] for r in rows if r["module"] == "raywarp.core.trace.accel.lbvh"}
  assert lbvh == {128, 256}


def test_kernel_files_read_the_installed_package() -> None:
  """The set's sources are the installed package's modules that decorate a kernel: the generator,
  whose docstrings name the decorator, is not one of them."""
  files = software_kernels.kernel_files()
  assert all(path.is_relative_to(software_kernels.PACKAGE) for path in files.values())
  assert "raywarp.core.trace.optix.thin_software" in files
  assert "raywarp.core.build.kernel_cache.software" not in files


def test_families_cover_every_factory_by_name() -> None:
  """Each family names an importable factory and a finite domain."""
  for fam in software_kernels.families():
    assert callable(fam.function()), fam.name
    assert fam.calls(), fam.name


def _image(root: Path) -> tuple[Path, image.Manifest]:
  """A two-file image of one module variant under `root`."""
  ident = "wp_m_0123456"
  warp_dir = root / image.WARP_DIR / "1.20.1"
  (warp_dir / ident).mkdir(parents=True)
  (warp_dir / ident / f"{ident}.sm90.cubin").write_bytes(b"binary")
  (warp_dir / ident / f"{ident}.meta").write_bytes(b"{}")
  (warp_dir / store.FILES).write_bytes(store.Listing.of(warp_dir))
  entry = image.Entry(ident, "m", "0" * 64, 256, (f"{ident}.sm90.cubin", f"{ident}.meta"), "module m", "m")
  manifest = image.Manifest({"arch": "sm90", "sources": "s"}, {ident: entry})
  (root / image.MANIFEST).write_bytes(manifest.encode())
  return warp_dir / ident, manifest


def test_manifest_round_trip(tmp_path: Path) -> None:
  """A manifest reads back as written, and its digest names it."""
  _, manifest = _image(tmp_path)
  back = image.read(tmp_path)
  assert back == manifest
  assert back.digest == manifest.digest
  with pytest.raises(image.ImageError, match="format"):
    image.Manifest.parse(manifest.encode().replace(b'"format": 1', b'"format": 2'))


@pytest.mark.parametrize("damage", ["delete", "change", "add", "resize"])
def test_damaged_image_fails_its_file_check(tmp_path: Path, damage: str) -> None:
  """A missing, changed, extra or resized file fails `check_files`, naming it."""
  module_dir, manifest = _image(tmp_path)
  image.check_files(tmp_path, manifest)
  cubin = next(module_dir.glob("*.cubin"))
  if damage == "delete":
    cubin.unlink()
  elif damage == "change":
    cubin.write_bytes(b"BINARY")
  elif damage == "add":
    (module_dir / "extra.cubin").write_bytes(b"x")
  else:
    cubin.write_bytes(b"binary!")
  with pytest.raises(image.ImageError, match="damaged"):
    image.check_files(tmp_path, manifest)


def test_key_mismatches_name_the_fields() -> None:
  """`mismatches` lists the differing fields; recorded-only fields (commits) never differ."""
  built = {"arch": "sm90", "driver": "12.2", "commits": {"upstream": "a"}}
  assert image.mismatches(built, {**built, "commits": {}}) == []
  wrong = image.mismatches(built, {**built, "arch": "sm80"})
  assert len(wrong) == 1 and wrong[0].startswith("arch: image 'sm90', process 'sm80'")


@pytest.mark.parametrize(("name", "error"), [("__main__", "__main__"), ("no_such_module_x", "importable"), ("json", "no")])
def test_caller_modules_must_be_static_kernel_modules(name: str, error: str) -> None:
  """A caller module is named by its import name, imports, and defines a module-level kernel."""
  with pytest.raises(software_kernels.BuildError, match=error):
    software_kernels.resolve_modules([name])


def test_caller_module_digests_name_no_path() -> None:
  """A caller module is keyed by its import name and its source file's content."""
  digests = image.module_digests(["raywarp.core.pipeline.cameras", "raywarp.core.pipeline.cameras"])
  assert list(digests) == ["raywarp.core.pipeline.cameras"]
  assert len(digests["raywarp.core.pipeline.cameras"]) == 64
  manifest = image.Manifest({"modules": digests}, {})
  assert manifest.modules == ("raywarp.core.pipeline.cameras",)


class _Device:
  """A device stand-in whose context reads are recorded (`("context", thread)`) once they are done.
  A CUDA one makes its context on the first read, as Warp does (`fail`: that read raises it)."""

  def __init__(self, events: list[tuple[object, ...]], *, is_cuda: bool, fail: Exception | None = None) -> None:
    self.events = events
    self.is_cuda = is_cuda
    self.fail = fail

  @property
  def context(self) -> int:
    if self.fail is not None:
      raise self.fail
    self.events.append(("context", threading.get_ident()))
    return 1


class _Stop(Exception):
  """Ends a stand-in build at its first compile."""


def _stand_in(monkeypatch: pytest.MonkeyPatch, device: _Device) -> list[tuple[object, ...]]:
  """Stands in for Warp's initialization, the key and the module set of `software.build`, on
  `device`, and leaves no Warp setting changed. The real `imported` callback runs on one state 0
  variant, and its compile (`("compile", thread, device, workers, units)`) ends the build (`_Stop`).
  Returns the events: the context reads and compiles in order."""
  events = device.events
  monkeypatch.delenv("RAYWARP_KERNEL_IMAGE", raising=False)
  monkeypatch.setattr(wp.config, "kernel_cache_dir", wp.config.kernel_cache_dir)
  monkeypatch.setattr(wp, "init", lambda: None)
  monkeypatch.setattr(wp, "get_device", lambda ident=None: device)
  monkeypatch.setattr(image, "process_key", lambda **_: {"arch": "sm90"})
  state0 = [software_kernels.Variant(object(), 256, "wp_m_0123456", "0" * 64, "module m", "m")]

  def define(
    *, log: object, imported: Callable[[list[software_kernels.Variant]], None], modules: object
  ) -> software_kernels.Universe:
    imported(state0)
    raise AssertionError("the build went on past its first compile")

  def compile_units(dev: object, units: list[tuple[object, int]], workers: int, log: object) -> None:
    events.append(("compile", threading.get_ident(), dev, workers, units))
    raise _Stop

  monkeypatch.setattr(software_kernels, "define", define)
  monkeypatch.setattr(software_kernels, "_compile", compile_units)
  return events


def test_build_acquires_the_cuda_context_before_its_compile_threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """The build thread reads the CUDA device's context (Warp makes it and its streams on the first
  read) before the first compile starts its threads, on the same device and at the asked
  concurrency: no compile thread is the first to read it."""
  device = _Device([], is_cuda=True)
  events = _stand_in(monkeypatch, device)
  with pytest.raises(_Stop):
    software_kernels.build(tmp_path / "out", device="cuda:0", workers=32)
  me = threading.get_ident()
  assert [e[:2] for e in events] == [("context", me), ("compile", me)]
  _, _, dev, workers, units = events[1]
  assert dev is device and workers == 32 and len(units) == 1


def test_build_reads_no_context_of_a_cpu_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """A CPU build has no CUDA context or stream to make: it compiles without reading one."""
  device = _Device([], is_cuda=False)
  events = _stand_in(monkeypatch, device)
  with pytest.raises(_Stop):
    software_kernels.build(tmp_path / "out", device="cpu", workers=4)
  assert [e[0] for e in events] == ["compile"]


def test_build_that_cannot_acquire_the_context_compiles_and_publishes_nothing(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """The context's error is the build's: no compile thread starts and no image is published."""
  device = _Device([], is_cuda=True, fail=RuntimeError("Failed to acquire primary context"))
  events = _stand_in(monkeypatch, device)
  with pytest.raises(RuntimeError, match="primary context"):
    software_kernels.build(tmp_path / "out", device="cuda:0", workers=32)
  assert events == []
  assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["build.log"]
