"""The kernel store (`core/build/kernel_cache/remote.py`): a packed PTX downloads into the PTX cache
only for its exact key and kernel code; a Warp module's files download into Warp's cache layout."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import warp as wp

from raywarp.core.build.kernel_cache import kernel_pins, remote, store
from raywarp.core.trace.optix import pipeline
from tools.release import kernel_store

PTX = b".version 8.0\n.entry e {\n}\n"


@pytest.fixture
def store_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
  """A packed store of one PTX (key `k1`, code `c0de`) and one Warp module, served as file://."""
  out = tmp_path / "out"
  (out / "cache" / "sm89" / "ptx").mkdir(parents=True)
  (out / "cache" / "sm89" / "ptx" / "k1.ptx").write_bytes(PTX)
  (out / "cache" / "sm89" / "ptx" / "k1.json").write_text(json.dumps({"code": "c0de"}))
  mod = tmp_path / "warp" / "wp_m_abcdef1"
  mod.mkdir(parents=True)
  (mod / "wp_m_abcdef1.sm89.cubin").write_bytes(b"cubin")
  (mod / "wp_m_abcdef1.meta").write_text("{}")
  kernel_store.pack(out, tmp_path / "warp")
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "consumer"))
  monkeypatch.setenv(remote.STORE_ENV, (out / "store").as_uri())
  monkeypatch.setattr(remote, "_LISTINGS", {})
  monkeypatch.setattr(remote, "_REFRESHED", set())
  return out / "store"


def test_ptx_downloads_for_its_key_and_code(store_dir: Path, tmp_path: Path) -> None:
  ptx_dir = tmp_path / "consumer" / "ptx"
  assert pipeline.fetch_ptx(ptx_dir / "k1.ptx", "c0de") == PTX
  assert pipeline.read_ptx("k1", code_version="c0de") == PTX  # stored with its code version
  assert pipeline.fetch_ptx(ptx_dir / "k2.ptx", "c0de") is None  # another key
  (ptx_dir / "k1.ptx").unlink()
  assert pipeline.fetch_ptx(ptx_dir / "k1.ptx", "beef") is None  # another kernel code


def test_warp_files_download_into_warp_layout(store_dir: Path, tmp_path: Path) -> None:
  dest = tmp_path / "wc" / "wp_m_abcdef1"
  sub = f"warp/{wp.config.version}"
  for name in ("wp_m_abcdef1.sm89.cubin", "wp_m_abcdef1.meta"):
    assert remote._get(sub, f"wp_m_abcdef1/{name}", dest / name)  # noqa: SLF001
  assert (dest / "wp_m_abcdef1.sm89.cubin").read_bytes() == b"cubin"
  assert not remote._get(sub, "wp_m_0000000/wp_m_0000000.meta", dest / "x.meta")  # noqa: SLF001


def test_store_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  monkeypatch.setenv(remote.STORE_ENV, "")
  assert remote.url() is None
  assert pipeline.fetch_ptx(tmp_path / "k1.ptx", "c0de") is None


def test_compile_hook_fetches_into_warp_cache(store_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """A CUDA compile into Warp's cache layout finds the store's binary and metadata there first."""
  root = tmp_path / "wc"
  monkeypatch.setattr(wp.config, "kernel_cache_dir", str(root))

  class Device:
    is_cuda = True

  class Module:
    @staticmethod
    def _get_meta_name(block_dim: int | None = None) -> str:
      return "wp_m_abcdef1.meta"

  out = root / "wp_m_abcdef1"
  remote._fetch_warp(Module(), Device(), str(out), "wp_m_abcdef1.sm89.cubin", {"block_dim": 256})  # pyrefly: ignore[bad-argument-type]  # noqa: SLF001
  assert (out / "wp_m_abcdef1.sm89.cubin").read_bytes() == b"cubin"
  assert (out / "wp_m_abcdef1.meta").is_file()


def _default_store(store_dir: Path, monkeypatch: pytest.MonkeyPatch, pins: dict[str, str]) -> None:
  """`store_dir` served as the default store's release folder, pinned by `pins`."""
  monkeypatch.delenv(remote.STORE_ENV)
  release = store_dir.parent / "kernels" / kernel_pins.RELEASE
  release.parent.mkdir()
  store_dir.rename(release)
  monkeypatch.setattr(remote, "DEFAULT_STORE", release.parent.as_uri())
  monkeypatch.setattr(kernel_pins, "PINS", pins)


def test_default_store_reads_only_pinned_listings(store_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  ptx_sha = store.sha256_of(store_dir / "ptx" / store.FILES)
  _default_store(store_dir, monkeypatch, {"ptx": ptx_sha})
  ptx_dir = tmp_path / "consumer" / "ptx"
  assert pipeline.fetch_ptx(ptx_dir / "k1.ptx", "c0de") == PTX
  sub = f"warp/{wp.config.version}"  # listed by the store, not pinned: never read
  assert not remote._get(sub, "wp_m_abcdef1/wp_m_abcdef1.meta", tmp_path / "x.meta")  # noqa: SLF001


def test_default_store_listing_off_its_pin_raises(store_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  _default_store(store_dir, monkeypatch, {"ptx": "0" * 64})
  with pytest.raises(store.PinMismatch):
    pipeline.fetch_ptx(tmp_path / "consumer" / "ptx" / "k1.ptx", "c0de")


def test_pin_writes_every_listing(store_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  pins = tmp_path / "kernel_pins.py"
  shutil.copyfile(kernel_store.PINS, pins)
  monkeypatch.setattr(kernel_store, "PINS", pins)
  kernel_store.pin(store_dir.parent)
  namespace: dict[str, object] = {}
  exec(pins.read_text(), namespace)  # the module just written
  assert namespace["PINS"] == {
    "ptx": store.sha256_of(store_dir / "ptx" / store.FILES),
    f"warp/{wp.config.version}": store.sha256_of(store_dir / "warp" / wp.config.version / store.FILES),
  }


def test_merge_rejects_a_path_with_two_contents(store_dir: Path, tmp_path: Path) -> None:
  other = tmp_path / "other"
  shutil.copytree(store_dir, other / "store")
  kernel_store.merge(tmp_path / "merged", [store_dir.parent, other])
  assert (tmp_path / "merged" / "store" / "ptx" / store.FILES).read_bytes() == (store_dir / "ptx" / store.FILES).read_bytes()
  listing = other / "store" / "ptx" / store.FILES
  listing.write_bytes(listing.read_bytes().replace(b'"k1.c0de.ptx": [\n"', b'"k1.c0de.ptx": [\n"f'))
  with pytest.raises(SystemExit, match="differs"):
    kernel_store.merge(tmp_path / "merged2", [store_dir.parent, other])
