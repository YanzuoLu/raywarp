"""The kernel store (`core/build/kernel_cache/remote.py`): a packed PTX downloads into the PTX cache
only for its exact key and kernel code; a Warp module's files download into Warp's cache layout."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import warp as wp

from raywarp.core.build.kernel_cache import remote
from raywarp.core.trace.optix import pipeline
from tools.release import kernel_store

PTX = b".version 8.0\n.entry e {\n}\n"


@pytest.fixture
def store_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
  """A packed store of one PTX (key `k1`, code `c0de`) and one Warp module, served as file://."""
  out = tmp_path / "out"
  (out / "cache" / "ptx").mkdir(parents=True)
  (out / "cache" / "ptx" / "k1.ptx").write_bytes(PTX)
  (out / "cache" / "ptx" / "k1.json").write_text(json.dumps({"code": "c0de"}))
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
