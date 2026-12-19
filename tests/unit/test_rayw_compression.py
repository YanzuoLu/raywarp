"""Unit tests for optional 32 MiB block-compressed `.rayw` files (`raywarp.scene.model.rayw`)."""

from __future__ import annotations

import json
import struct
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import raywarp as rw
from raywarp.scene.model import rayw
from raywarp.scene.model.types import ALIGN, Json


def _make_synthetic_scene_builder() -> rw.SceneBuilder:
  """Builds a realistic multi-mesh + textured host scene for `.rayw` round-trip tests."""
  b = rw.SceneBuilder()
  # Smooth gradient + structured checkerboard textures (compressible like real PBR maps).
  x = np.linspace(0, 255, 128, dtype=np.uint8)
  y = np.linspace(0, 255, 128, dtype=np.uint8)
  xx, yy = np.meshgrid(x, y)
  albedo = np.stack([xx, yy, ((xx ^ yy) & 0xF0).astype(np.uint8), np.full_like(xx, 255)], axis=2)
  rough = np.stack([((xx // 8 + yy // 8) % 2 * 180 + 40).astype(np.uint8)] * 4, axis=2)
  t_alb = b.add_texture(albedo)
  t_rgh = b.add_texture(rough, colorspace="linear")
  mat = b.add_material(
    rw.Material(
      base_color=(0.9, 0.85, 0.8),
      specular_roughness=0.5,
      textures=(
        (rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(t_alb)),
        (rw.scene.Slot.SPECULAR_ROUGHNESS, rw.scene.TextureRef(t_rgh, channel=rw.scene.CHANNEL_R)),
      ),
      name="panel",
    )
  )
  # Regular 64x64 grid mesh (~8k tris) with normals and UVs.
  n = 65
  gx, gy = np.meshgrid(np.linspace(-2.0, 2.0, n, dtype=np.float32), np.linspace(-2.0, 2.0, n, dtype=np.float32))
  gz = np.sin(gx * 2.0) * np.cos(gy * 2.0) * 0.25
  pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.float32)
  uvs = np.stack([(gx.ravel() + 2.0) * 0.25, (gy.ravel() + 2.0) * 0.25], axis=1).astype(np.float32)
  idx = np.arange(n * n).astype(np.int32).reshape(n, n)
  t0 = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:]], axis=2).reshape(-1, 3)
  t1 = np.stack([idx[:-1, :-1], idx[1:, 1:], idx[1:, :-1]], axis=2).reshape(-1, 3)
  tris = np.concatenate([t0, t1], axis=0)
  normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(pts), 1))
  mid = b.add_mesh(pts, tris, normals=normals, uvs=uvs)
  b.add_instance("mesh", mesh=mid, material=mat, path="/Grid")
  b.add_light(rw.Light.sun((0.3, -0.4, -0.8), illuminance=50_000.0, path="/Sun"))
  b.add_camera("Main", rw.scene.Camera(xform=np.eye(4, dtype=np.float32)[:3]))
  return b


def test_default_uncompressed_stays_zero_copy_mmap(tmp_path: Path) -> None:
  path = tmp_path / "plain.rayw"
  arr = np.arange(8192).astype(np.float32)
  rayw.save(path, {"a": arr}, lambda: {"tag": "plain"})
  hdr = rayw.read_header(path)
  assert "compressed" not in hdr
  loaded, _ = rayw.load(path)
  assert isinstance(loaded["a"], np.memmap)
  np.testing.assert_array_equal(loaded["a"], arr)


def test_compressed_multi_block_parallel_roundtrip(tmp_path: Path) -> None:
  big = np.repeat(np.arange(1024).astype(np.float32), 256)  # 1 MiB compressible
  small = np.array([1, 2, 3, 4], dtype=np.int32)  # < MIN_COMPRESS_BYTES -> stays uncompressed mmap
  empty = np.empty((0, 3), dtype=np.float32)
  raw_path = tmp_path / "raw.rayw"
  cmp_path = tmp_path / "cmp.rayw"

  rayw.save(raw_path, {"big": big, "small": small, "empty": empty}, lambda: {"k": "v"})
  rayw.save(
    cmp_path,
    {"big": big, "small": small, "empty": empty},
    lambda: {"k": "v"},
    compress="zlib",
    block_size=64 * 1024,
    threads=4,
  )

  assert cmp_path.stat().st_size < raw_path.stat().st_size * 0.25
  hdr = rayw.read_header(cmp_path)
  compressed = hdr.get("compressed")
  assert isinstance(compressed, dict)
  assert "big" in compressed
  assert "small" not in compressed
  big_entry = compressed["big"]
  assert isinstance(big_entry, dict) and isinstance(big_entry["blocks"], list) and len(big_entry["blocks"]) == 16

  loaded, loaded_hdr = rayw.load(cmp_path, threads=4)
  assert loaded_hdr["k"] == "v"
  assert isinstance(loaded["small"], np.memmap)
  assert not loaded["big"].flags["WRITEABLE"]
  np.testing.assert_array_equal(loaded["big"], big)
  np.testing.assert_array_equal(loaded["small"], small)
  assert loaded["empty"].shape == (0, 3)


def test_incompressible_array_falls_back_to_uncompressed_mmap(tmp_path: Path) -> None:
  rng = np.random.default_rng(12345)
  noise = rng.integers(0, 256, size=32_768, dtype=np.uint8)
  path = tmp_path / "noise.rayw"
  rayw.save(path, {"noise": noise}, dict, compress="zlib", block_size=8192)
  hdr = rayw.read_header(path)
  # Random bytes do not shrink under zlib, so the array stays zero-copy uncompressed.
  assert "compressed" not in hdr
  loaded, _ = rayw.load(path)
  assert isinstance(loaded["noise"], np.memmap)
  np.testing.assert_array_equal(loaded["noise"], noise)


def test_mixed_compressible_and_incompressible_blocks_in_one_array(tmp_path: Path) -> None:
  rng = np.random.default_rng(7)
  zeros = np.zeros(16_384, dtype=np.uint8)
  noise = rng.integers(0, 256, size=16_384, dtype=np.uint8)
  mixed = np.concatenate([zeros, noise, zeros])
  path = tmp_path / "mixed.rayw"
  rayw.save(path, {"mixed": mixed}, dict, compress="zlib", block_size=16_384, threads=2)
  hdr = rayw.read_header(path)
  compressed = hdr.get("compressed")
  assert isinstance(compressed, dict)
  mixed_entry = compressed["mixed"]
  assert isinstance(mixed_entry, dict)
  blocks = mixed_entry["blocks"]
  assert isinstance(blocks, list)
  flags = [b[3] for b in blocks if isinstance(b, list)]
  assert flags == [1, 0, 1]
  loaded, _ = rayw.load(path, threads=2)
  np.testing.assert_array_equal(loaded["mixed"], mixed)


def test_scene_save_and_builder_build_compressed_bit_exact(tmp_path: Path) -> None:
  raw_path = tmp_path / "scene_raw.rayw"
  cmp_path = tmp_path / "scene_cmp.rayw"
  built_cmp_path = tmp_path / "built_cmp.rayw"

  scene_raw = _make_synthetic_scene_builder().build(raw_path)
  scene_raw.save(cmp_path, compress=True)
  scene_cmp = rw.Scene.load(cmp_path)
  scene_built_cmp = _make_synthetic_scene_builder().build(built_cmp_path, compress=True)

  assert cmp_path.stat().st_size < raw_path.stat().st_size
  assert built_cmp_path.stat().st_size < raw_path.stat().st_size

  raw_arrays = scene_raw.arrays()
  cmp_arrays = scene_cmp.arrays()
  built_arrays = scene_built_cmp.arrays()
  assert set(raw_arrays) == set(cmp_arrays) == set(built_arrays)
  for name, expected in raw_arrays.items():
    np.testing.assert_array_equal(cmp_arrays[name], expected, err_msg=f"Scene.save mismatch on {name}")
    np.testing.assert_array_equal(built_arrays[name], expected, err_msg=f"SceneBuilder.build mismatch on {name}")


def test_load_fresh_works_with_compressed_rayw(tmp_path: Path) -> None:
  src = tmp_path / "asset.usda"
  src.write_text("ok")
  key = rayw.CacheKey(adapter="test", source=str(src), options={}, code="v1")
  meta: dict[str, Json] = {}
  rayw.record(meta, key, [str(src)])
  path = tmp_path / "cached.rayw"
  data = np.tile(np.arange(256).astype(np.float32), 64)
  rayw.save(path, {"a": data}, lambda: {"meta": meta}, compress=True, block_size=16_384)
  found = rayw.load_fresh(path, key)
  assert found is not None
  np.testing.assert_array_equal(found[0]["a"], data)
  src.write_text("changed")
  assert rayw.load_fresh(path, key) is None


def test_lz4_codec_path_and_missing_install_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  import zlib

  # Verify clean ImportError with install hint when lz4 is absent.
  monkeypatch.setattr(rayw, "_lz4_block_fns", lambda: None)
  with pytest.raises(ImportError, match="pip install lz4"):
    rayw.save(tmp_path / "no_lz4.rayw", {"a": np.zeros(8192, np.uint8)}, dict, compress="lz4")

  # Verify full lz4-32m write/read path with a fake lz4.block module.
  fake_pkg = types.ModuleType("lz4")
  fake_block = types.ModuleType("lz4.block")
  calls: list[tuple[str, int]] = []

  def fake_compress(src: bytes | memoryview, *, store_size: bool = True) -> bytes:
    assert store_size is False
    calls.append(("compress", len(src)))
    return zlib.compress(bytes(src), level=1)

  def fake_decompress(src: bytes | memoryview, *, uncompressed_size: int = 0) -> bytes:
    calls.append(("decompress", uncompressed_size))
    out = zlib.decompress(bytes(src))
    assert len(out) == uncompressed_size
    return out

  fake_block.compress = fake_compress  # type: ignore[attr-defined]
  fake_block.decompress = fake_decompress  # type: ignore[attr-defined]
  fake_pkg.block = fake_block  # type: ignore[attr-defined]

  monkeypatch.setattr(rayw, "_lz4_block_fns", lambda: (fake_compress, fake_decompress))
  monkeypatch.setitem(sys.modules, "lz4", fake_pkg)
  monkeypatch.setitem(sys.modules, "lz4.block", fake_block)

  arr = np.repeat(np.arange(1024).astype(np.int32), 64)
  lz4_path = tmp_path / "lz4.rayw"
  rayw.save(lz4_path, {"arr": arr}, dict, compress="lz4", block_size=65_536, threads=2)
  hdr = rayw.read_header(lz4_path)
  lz4_cmp = hdr.get("compressed")
  assert isinstance(lz4_cmp, dict)
  arr_entry = lz4_cmp["arr"]
  assert isinstance(arr_entry, dict) and arr_entry["codec"] == rayw.CODEC_LZ4
  loaded, _ = rayw.load(lz4_path, threads=2)
  np.testing.assert_array_equal(loaded["arr"], arr)
  assert any(kind == "compress" for kind, _ in calls)
  assert any(kind == "decompress" for kind, _ in calls)

  # Loading an lz4-32m file when lz4 is not installed raises ImportError with install hint.
  monkeypatch.setattr(rayw, "_lz4_block_fns", lambda: None)
  with pytest.raises(ImportError, match="pip install lz4"):
    rayw.load(lz4_path)


def test_corrupt_compressed_metadata_rejected(tmp_path: Path) -> None:
  def write_custom(name: str, compressed_entry: Json) -> Path:
    p = tmp_path / f"{name}.rayw"
    hdr = json.dumps({"version": rayw.VERSION, "arrays": {}, "compressed": compressed_entry}).encode()
    head = rayw.MAGIC + struct.pack("<I", rayw.VERSION)
    p.write_bytes(head + bytes(2 * ALIGN - len(head)) + hdr + struct.pack("<QQ8s", 2 * ALIGN, len(hdr), rayw.END))
    return p

  bad_cases: list[tuple[str, Json]] = [
    ("bad_codec", {"a": {"dtype": "|u1", "shape": [8], "codec": "unknown", "blocks": [[ALIGN, 8, 8, 0]]}}),
    ("oob_block", {"a": {"dtype": "|u1", "shape": [8], "codec": rayw.CODEC_ZLIB, "blocks": [[2 * ALIGN, 8, 8, 0]]}}),
    ("size_mismatch", {"a": {"dtype": "|u1", "shape": [16], "codec": rayw.CODEC_ZLIB, "blocks": [[ALIGN, 8, 8, 0]]}}),
    ("raw_len_mismatch", {"a": {"dtype": "|u1", "shape": [8], "codec": rayw.CODEC_ZLIB, "blocks": [[ALIGN, 4, 8, 0]]}}),
  ]
  for name, spec in bad_cases:
    p = write_custom(name, spec)
    with pytest.raises(ValueError):
      rayw.load(p)
