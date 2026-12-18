"""Regression tests for P0/P1/P2 hardening across cache, settings, CLI, _base, and LUT loading."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import types
from fractions import Fraction
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest

from raywarp._base.arguments import check_numbers
from raywarp._base.types import TEX_IDENTITY, UV_IDENTITY
from raywarp.cache import code_digest, code_version, paths, prune
from raywarp.cli import convert, info, prepare, record
from raywarp.core.post.grading.lut import MAX_CUBE_FILE_BYTES, load_cube_lut
from raywarp.settings import (
  GI,
  Atmosphere,
  ColorOutput,
  DepthOutput,
  OpenPBR,
  Outputs,
  Post,
  RenderSettings,
)
from raywarp.settings.fields import is_numbers, is_rgb
from raywarp.settings.surfaces import TextureStorage


def _touch(path: Path, size: int, used: float) -> Path:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_bytes(b"a" * size)
  os.utime(path, (used, used))
  return path


# -------------------------------------------------------------------------------------------------
# 1. raywarp/cache/prune.py
# -------------------------------------------------------------------------------------------------


def test_prune_skips_live_tmp_files_and_gltf_tmp_dirs(tmp_path: Path) -> None:
  """`prune` skips `.tmp-<host>-<pid>-<token>` files and glTF temp dirs of concurrent writers."""
  old_bake = _touch(tmp_path / "bakes" / "old.npz", 100, 10.0)
  live_bake_tmp = _touch(tmp_path / "bakes" / "live.npz.tmp-host123-42-abcdef012345", 500, 1.0)
  live_rayw_tmp = _touch(tmp_path / "scene.rayw.tmp-host123-42-abcdef012345", 500, 1.0)
  live_ptx_tmp = _touch(tmp_path / "ptx" / "k.ptx.tmp-host123-42-abcdef012345", 500, 1.0)
  live_gltf_tmp = _touch(tmp_path / "gltf" / "duck.tmp-host123-42-abcdef012345" / "duck.usda", 500, 1.0)
  real_gltf = _touch(tmp_path / "gltf" / "duck-1" / "duck.usda", 100, 20.0)

  done = prune.prune(0, tmp_path)
  assert (done.removed, done.freed, done.kept) == (2, 200, 0)
  assert not old_bake.exists() and not real_gltf.parent.exists()
  assert live_bake_tmp.exists() and live_rayw_tmp.exists() and live_ptx_tmp.exists() and live_gltf_tmp.exists()


def test_prune_skips_symlinks_and_only_credits_successful_deletions(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Symlinks are never followed or deleted; failed deletions are not credited to `freed`."""
  outside = tmp_path / "outside"
  outside_file = _touch(outside / "secret.bin", 256, 1.0)
  outside_dir = outside / "target_dir"
  _touch(outside_dir / "keep.usda", 256, 1.0)

  cache_root = tmp_path / "cache"
  (cache_root / "bakes").mkdir(parents=True)
  (cache_root / "gltf").mkdir(parents=True)
  file_link = cache_root / "bakes" / "link.npz"
  file_link.symlink_to(outside_file)
  dir_link = cache_root / "gltf" / "link_dir"
  dir_link.symlink_to(outside_dir, target_is_directory=True)

  blocked = _touch(cache_root / "bakes" / "blocked.npz", 100, 10.0)
  ok_file = _touch(cache_root / "bakes" / "ok.npz", 100, 20.0)

  real_unlink = Path.unlink

  def flaky_unlink(self: Path, missing_ok: bool = False) -> None:
    if self == blocked:
      raise PermissionError("read-only")
    real_unlink(self, missing_ok=missing_ok)

  monkeypatch.setattr(Path, "unlink", flaky_unlink)

  done = prune.prune(0, cache_root)
  assert done.removed == 1 and done.freed == 100 and done.kept == 100
  assert blocked.exists() and not ok_file.exists()
  assert file_link.is_symlink() and outside_file.exists()
  assert dir_link.is_symlink() and (outside_dir / "keep.usda").exists()


# -------------------------------------------------------------------------------------------------
# 2. raywarp/cache/paths.py
# -------------------------------------------------------------------------------------------------


def test_write_atomic_suppresses_unlink_oserror_and_cleans_stale_lazily(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`write_atomic` runs `remove_stale` lazily per dir and suppresses `finally` unlink errors."""
  monkeypatch.setattr(paths, "_CLEANED_DIRS", set())
  calls: list[Path] = []
  monkeypatch.setattr(paths, "remove_stale", lambda p: calls.append(Path(p)) or [])

  d = tmp_path / "cache"
  paths.write_atomic(d / "a.bin", lambda f: f.write(b"1"), "test a")
  paths.write_atomic(d / "b.bin", lambda f: f.write(b"2"), "test b")
  paths.write_atomic(d / "c.bin", lambda f: f.write(b"3"), "test c")
  assert len(calls) == 1

  # Even if `unlink` fails in `finally` after a failed write, `write_atomic` warns cleanly.
  real_unlink = Path.unlink

  def failing_unlink(self: Path, missing_ok: bool = False) -> None:
    if ".tmp-" in self.name:
      raise PermissionError("cannot unlink")
    real_unlink(self, missing_ok=missing_ok)

  def failing_write(_f: object) -> None:
    raise OSError("disk full")

  monkeypatch.setattr(Path, "unlink", failing_unlink)
  with pytest.warns(RuntimeWarning, match="broken item not written"):
    paths.write_atomic(d / "bad.bin", failing_write, "broken item")


def test_pid_alive_nonpositive_and_windows_branch(monkeypatch: pytest.MonkeyPatch) -> None:
  """`_pid_alive` rejects `pid <= 0` and uses `OpenProcess`/`GetExitCodeProcess` on Windows."""
  assert not paths._pid_alive(0)
  assert not paths._pid_alive(-1)

  state = {"handle": 42, "exit_code": 259, "last_error": 0, "closed": 0}

  class FakeKernel32:
    def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
      assert access == 0x1000 and inherit is False and pid > 0
      return state["handle"]

    def GetExitCodeProcess(self, handle: int, out_ptr: object) -> int:
      assert handle == state["handle"]
      # Write exit_code into the c_ulong pointed to by `byref(code)`.
      target = ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_ulong))  # pyrefly: ignore[bad-argument-type]
      target.contents.value = state["exit_code"]
      return 1

    def CloseHandle(self, handle: int) -> int:
      assert handle == state["handle"]
      state["closed"] += 1
      return 1

  monkeypatch.setattr(os, "name", "nt")
  monkeypatch.setattr(ctypes, "WinDLL", lambda name, use_last_error=False: FakeKernel32(), raising=False)
  monkeypatch.setattr(ctypes, "get_last_error", lambda: state["last_error"], raising=False)

  assert paths._pid_alive(1234) is True
  assert state["closed"] == 1

  state["exit_code"] = 0
  assert paths._pid_alive(1234) is False
  assert state["closed"] == 2

  state["handle"] = 0
  state["last_error"] = 5  # ERROR_ACCESS_DENIED -> alive
  assert paths._pid_alive(1234) is True

  state["last_error"] = 87  # ERROR_INVALID_PARAMETER -> dead
  assert paths._pid_alive(1234) is False


# -------------------------------------------------------------------------------------------------
# 3. raywarp/cache/code_version.py
# -------------------------------------------------------------------------------------------------


def test_corrupt_cross_typed_memo_does_not_crash_code_units_or_digest(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Cross-typed or malformed `_Memo` entries are discarded instead of crashing `code_units`."""
  monkeypatch.setenv(paths.CACHE_ENV, str(tmp_path))
  monkeypatch.setattr(paths, "_CLEANED_DIRS", set())
  src = b"def f(x):\n  return x + 1\n"
  raw = code_digest.raw_digest(src)

  # Poison UNITS memo with a `str` (DIGESTS format) and non-string dict values.
  units_memo = tmp_path / code_digest.memo_name(code_digest.UNITS)
  units_memo.write_text(json.dumps({raw: "wrong_type_string", "other": {"a": 123}}))

  # Poison DIGESTS memo with a `dict` (UNITS format).
  digests_memo = tmp_path / code_digest.memo_name(code_digest.DIGESTS)
  digests_memo.write_text(json.dumps({raw: {"f": "wrong_type_dict"}}))

  units = code_version.code_units([("pkg/mod.py", src)])
  assert "pkg/mod.py:f" in units and isinstance(units["pkg/mod.py:f"], str)

  digest = code_version.code_digest([("pkg/mod.py", src)])
  assert isinstance(digest, str) and len(digest) == 24


# -------------------------------------------------------------------------------------------------
# 4. raywarp/settings/ and raywarp/_base/arguments.py
# -------------------------------------------------------------------------------------------------


def test_openpbr_layers_rejects_int_and_float_zero() -> None:
  """`OpenPBR(layers=...)` strictly separates bool from int/float choices."""
  np_false = np.array(False, dtype=np.bool_)[()]
  np_true = np.array(True, dtype=np.bool_)[()]
  assert OpenPBR(layers="auto").layers == "auto"
  assert OpenPBR(layers=False).layers is False
  assert OpenPBR(layers=cast("Literal['auto', False]", np_false)).layers is False

  for bad in (0, 0.0, 1, True, np.int64(0), np_true, "off"):
    with pytest.raises(ValueError, match=r"openpbr\.layers"):
      OpenPBR(layers=bad)  # type: ignore[arg-type]


def test_render_settings_rejects_float16_depth_with_sss_or_post_dof() -> None:
  """`RenderSettings.check()` requires float32 planar depth for screen-space SSS and post DoF."""
  f16_depth = Outputs(rgb=ColorOutput(), depth=DepthOutput(dtype="float16", convention="planar"))
  f32_depth = Outputs(rgb=ColorOutput(), depth=DepthOutput(dtype="float32", convention="planar"))

  with pytest.raises(ValueError, match="float32 planar depth"):
    RenderSettings(outputs=f16_depth, post=Post(sss_strength=0.5)).check()
  with pytest.raises(ValueError, match="float32 planar depth"):
    RenderSettings(outputs=f16_depth, post=Post(dof_aperture=0.05, dof_mode="post")).check()

  # Valid configurations pass.
  RenderSettings(outputs=f32_depth, post=Post(sss_strength=0.5)).check()
  RenderSettings(outputs=f32_depth, post=Post(dof_aperture=0.05, dof_mode="post")).check()
  # Ray DoF does not need float32 planar depth.
  RenderSettings(outputs=f16_depth, post=Post(dof_aperture=0.05, dof_mode="ray")).check()


def test_bytes_and_strings_rejected_in_rgb_numbers_and_check_numbers() -> None:
  """`bytes`, `bytearray`, `str` are rejected; 0-d ndarray is handled in `check_numbers`."""
  np_true = np.array(True, dtype=np.bool_)[()]
  for bad_color in (b"\x00\x00\x01", bytearray(b"\x00\x00\x01"), "010", [np_true, 0.0, 0.0]):
    assert not is_rgb(bad_color)
    with pytest.raises(ValueError, match=r"atmosphere\.color"):
      Atmosphere(color=bad_color)  # type: ignore[arg-type]

  for bad_seq in ("", "abc", b"", b"\x01\x02", bytearray(b"\x01")):
    assert not is_numbers(bad_seq)
    with pytest.raises(ValueError, match="finite numbers"):
      check_numbers("v", bad_seq)  # type: ignore[arg-type]

  assert check_numbers("scalar0d", cast("float", np.array(1.5))) == (1.5,)
  with pytest.raises(ValueError, match="finite numbers"):
    check_numbers("bool0d", cast("float", np.array(True)))


def test_validate_normalizes_reals_texture_storage_accepts_np_int_and_gi_bounds_strict() -> None:
  """Foreign reals normalize to float; `TextureStorage` takes `np.int64`; `GI.bounds` is strict."""
  f32_half = np.array(0.5, dtype=np.float32)[()]
  f64_quarter = np.array(0.25, dtype=np.float64)[()]
  np_true = np.array(True, dtype=np.bool_)[()]
  p = Post(bloom_strength=cast("float", f32_half), bloom_threshold=cast("float", Fraction(3, 2)))
  assert type(p.bloom_strength) is float and p.bloom_strength == 0.5
  assert type(p.bloom_threshold) is float and p.bloom_threshold == 1.5
  p64 = Post(bloom_strength=cast("float", f64_quarter))
  assert type(p64.bloom_strength) is float and p64.bloom_strength == 0.25

  ts = TextureStorage(max_size=cast("int", np.int64(512)))
  assert type(ts.max_size) is int and ts.max_size == 512
  with pytest.raises(ValueError, match=r"TextureStorage\.max_size"):
    TextureStorage(max_size=cast("int", np_true))

  assert GI(bounds=((0, 0, 0), (1, 2, 3))).bounds == ((0.0, 0.0, 0.0), (1.0, 2.0, 3.0))
  for bad_bounds in (
    ((False, 0, 0), (True, 1, 1)),
    (("0", "0", "0"), ("1", "1", "1")),
    (b"\x00\x00\x00", b"\x01\x01\x01"),
  ):
    with pytest.raises(ValueError, match=r"gi\.bounds"):
      GI(bounds=bad_bounds)  # type: ignore[arg-type]


# -------------------------------------------------------------------------------------------------
# 5. raywarp/cli/
# -------------------------------------------------------------------------------------------------


def test_cli_info_reports_gpu_and_local_caches(
  monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
  """`raywarp info` prints GPU, driver, OptiX, traversal, and local cache paths (no network I/O)."""
  import warp as wp

  from raywarp.core.build.kernel_cache import local_cache
  from raywarp.core.pipeline.platform import device as dev_mod

  fake_device = types.SimpleNamespace(alias="cuda:0", name="FakeGPU")
  monkeypatch.setattr(info, "_detect_arch", lambda _dev: 89)
  monkeypatch.setattr(wp, "get_device", lambda _dev: fake_device)
  monkeypatch.setattr(local_cache, "driver_version", lambda: "570.0")
  monkeypatch.setattr(dev_mod, "has_rt_cores", lambda _arch: True)
  monkeypatch.setattr(info, "_optix_reason", lambda: None)

  assert info.run(argparse.Namespace(device="cuda")) == 0
  out = capsys.readouterr().out
  assert "FakeGPU" in out and "570.0" in out and "auto -> optix" in out and "raywarp cache" in out


def test_cli_record_convert_prepare_validation() -> None:
  """CLI validates `--orbit`, `--scale`/`--normalize`, USD flags, `--threads`, and `.RAYW`."""
  # record: --orbit must be finite, and `record` defers `import numpy as np` out of module globals.
  assert "np" not in vars(record)
  for bad_orbit in (float("nan"), float("inf"), float("-inf")):
    with pytest.raises(SystemExit, match="--orbit"):
      record.run(
        argparse.Namespace(
          scene=Path("s.rayw"),
          out=Path("o.mp4"),
          frames=10,
          fps=30,
          size=(64, 64),
          worlds=1,
          orbit=bad_orbit,
          settings="default",
          backend="auto",
          device="cpu",
        )
      )

  # convert: --scale / --normalize validation and USD rejection.
  for bad_scale in (0.0, -1.0, float("nan"), float("inf")):
    with pytest.raises(SystemExit, match="--scale"):
      convert.run(argparse.Namespace(source=Path("a.glb"), out=Path("a.xml"), scale=bad_scale, normalize=None))
  for bad_norm in (0.0, -0.5, float("nan"), float("inf")):
    with pytest.raises(SystemExit, match="--normalize"):
      convert.run(argparse.Namespace(source=Path("a.glb"), out=Path("a.xml"), scale=1.0, normalize=bad_norm))
  with pytest.raises(SystemExit, match="MJCF"):
    convert.run(argparse.Namespace(source=Path("a.glb"), out=Path("a.usdc"), scale=2.0, normalize=None))
  with pytest.raises(SystemExit, match="MJCF"):
    convert.run(argparse.Namespace(source=Path("a.glb"), out=Path("a.usdc"), scale=1.0, normalize=0.5))

  # prepare: --threads >= 1 and case-insensitive `.rayw` suffix.
  with pytest.raises(SystemExit, match="--threads"):
    prepare.run(argparse.Namespace(source=Path("a.usd"), out=Path("a.rayw"), threads=0))
  with pytest.raises(SystemExit, match=r"\.rayw"):
    prepare.run(argparse.Namespace(source=Path("a.usd"), out=Path("a.txt"), threads=None))


def test_cli_prepare_accepts_uppercase_rayw_suffix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  """`raywarp prepare` accepts `.RAYW` (case-insensitive suffix check)."""
  fake_formats = types.ModuleType("raywarp.formats")
  fake_usd = types.ModuleType("raywarp.formats.usd")
  seen: list[tuple[Path, Path, int | None]] = []

  def fake_bake(src: Path, out: Path, *, threads: int | None = None) -> str:
    seen.append((src, out, threads))
    return "ok"

  fake_usd.bake = fake_bake  # type: ignore[attr-defined]
  fake_formats.usd = fake_usd  # type: ignore[attr-defined]
  monkeypatch.setitem(sys.modules, "raywarp.formats", fake_formats)
  monkeypatch.setitem(sys.modules, "raywarp.formats.usd", fake_usd)
  out = tmp_path / "SCENE.RAYW"
  assert prepare.run(argparse.Namespace(source=tmp_path / "scene.usd", out=out, threads=2)) == 0
  assert seen == [(tmp_path / "scene.usd", out, 2)]


# -------------------------------------------------------------------------------------------------
# 6. raywarp/_base/types.py
# -------------------------------------------------------------------------------------------------


def test_identity_matrices_are_read_only() -> None:
  """`UV_IDENTITY` and `TEX_IDENTITY` cannot be mutated in place."""
  assert not UV_IDENTITY.flags["WRITEABLE"]
  assert not TEX_IDENTITY.flags["WRITEABLE"]
  with pytest.raises(ValueError, match="read-only"):
    UV_IDENTITY[0, 0] = 2.0
  with pytest.raises(ValueError, match="read-only"):
    TEX_IDENTITY[0, 0] = 2.0


# -------------------------------------------------------------------------------------------------
# 7. raywarp/core/post/grading/lut.py
# -------------------------------------------------------------------------------------------------


def test_load_cube_lut_rejects_oversized_file(tmp_path: Path) -> None:
  """`load_cube_lut` fails fast with `ValueError` for files exceeding `MAX_CUBE_FILE_BYTES`."""
  big = tmp_path / "huge.cube"
  with big.open("wb") as f:
    f.truncate(MAX_CUBE_FILE_BYTES + 1)
  with pytest.raises(ValueError, match="too large"):
    load_cube_lut(big)
