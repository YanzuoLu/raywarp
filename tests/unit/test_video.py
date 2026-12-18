"""tools/video: the RGBA -> NV12 (BT.709 limited range) kernel against the spec, tiling and odd
sizes, and an end-to-end recording per back end decoded back (x264 on the CPU device when ffmpeg
is installed; NVENC only on a CUDA device that has one)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import warp as wp

from raywarp.video import Tiling, recorder
from raywarp.video.colour import KB, KR, convert
from raywarp.video.encoders import nvenc_status

# ITU-R BT.709 8-bit limited-range Y'CbCr of the primaries, white and black.
SPEC = {
  (255, 255, 255): (235, 128, 128),
  (0, 0, 0): (16, 128, 128),
  (255, 0, 0): (63, 102, 240),
  (0, 255, 0): (173, 42, 26),
  (0, 0, 255): (32, 240, 118),
}


def nv12_of(images: np.ndarray, tiling: Tiling) -> np.ndarray:
  """(frames, 3 H / 2, W) uint8: the kernel's output for (n, h, w, 4) uint8 images, on the CPU."""
  h, w = tiling.frame_size
  out = wp.zeros((tiling.frames, h * 3 // 2, w), dtype=wp.uint8, device="cpu")
  convert(wp.array(images[:, None], dtype=wp.vec4ub, device="cpu"), tiling, out)
  return out.numpy()


def reference(rgb: np.ndarray) -> np.ndarray:
  """(h, w, 3) R'G'B' (even h, w) -> NV12 by the BT.709 formulas in float64 (2x2 chroma mean)."""
  c = rgb.astype(np.float64) / 255
  y = KR * c[..., 0] + (1 - KR - KB) * c[..., 1] + KB * c[..., 2]
  h, w = y.shape
  m = c.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
  my = KR * m[..., 0] + (1 - KR - KB) * m[..., 1] + KB * m[..., 2]
  cb, cr = (m[..., 2] - my) / (2 * (1 - KB)), (m[..., 0] - my) / (2 * (1 - KR))
  uv = np.stack([128 + 224 * cb, 128 + 224 * cr], axis=-1).reshape(h // 2, w)
  return np.round(np.concatenate([16 + 219 * y, uv])).astype(np.uint8)


def test_spec_colours() -> None:
  colours = list(SPEC)
  images = np.zeros((len(colours), 2, 2, 4), np.uint8)
  images[..., 3] = 255
  for i, c in enumerate(colours):
    images[i, ..., :3] = c
  nv12 = nv12_of(images, Tiling(len(colours), 2, 2))
  for i, c in enumerate(colours):
    assert (int(nv12[i, 0, 0]), int(nv12[i, 2, 0]), int(nv12[i, 2, 1])) == SPEC[c], c
    assert (nv12[i, :2] == nv12[i, 0, 0]).all()


def test_matches_formulas() -> None:
  rng = np.random.default_rng(3)
  images = rng.integers(0, 256, (3, 6, 10, 4), dtype=np.uint8)
  nv12 = nv12_of(images, Tiling(3, 6, 10))
  for i in range(3):
    diff = np.abs(nv12[i].astype(int) - reference(images[i, ..., :3]))
    assert diff.max() <= 1  # float32 vs float64 at a rounding boundary


def test_mosaic_and_padding() -> None:
  rng = np.random.default_rng(4)
  images = rng.integers(0, 256, (3, 3, 5, 4), dtype=np.uint8)  # odd sizes, 3 tiles of a 2 x 2 grid
  tiling = Tiling.mosaic(3, 3, 5)
  assert (tiling.rows, tiling.cols, tiling.frames, tiling.frame_size) == (2, 2, 1, (6, 10))
  nv12 = nv12_of(images, tiling)[0]
  y = nv12[:6]
  # Tiles 0-2 hold the images' own luma (each 3 x 5 tile placed at its grid cell); tile 3 is black.
  for i, (r, c) in enumerate([(0, 0), (0, 1), (1, 0)]):
    expect = reference(np.pad(images[i, ..., :3], ((0, 1), (0, 1), (0, 0)), mode="edge"))[:3, :5]
    got = y[3 * r : 3 * r + 3, 5 * c : 5 * c + 5]
    assert np.abs(got.astype(int) - expect).max() <= 1
  assert (y[3:6, 5:10] == 16).all() and (nv12[8, 6:10] == 128).all()  # the chroma blocks inside tile 3
  # The padding row / column repeat the last image row / column.
  one = nv12_of(images[:1], Tiling(1, 3, 5))[0]
  assert one.shape == (6, 6)
  assert (one[3, :5] == one[2, :5]).all() and (one[:3, 5] == one[:3, 4]).all()


def frames(n: int, worlds: int, h: int, w: int) -> np.ndarray:
  """(n, worlds, 1, h, w, 4) smooth moving gradients (lossy-codec friendly), a tint per world."""
  t = np.arange(n)[:, None, None, None, None]
  wid = np.arange(worlds)[None, :, None, None, None]
  y, x = np.arange(h)[:, None], np.arange(w)
  out = np.full((n, worlds, 1, h, w, 4), 255, np.uint8)
  out[..., 0] = np.clip(2 * x + 3 * t, 0, 255)
  out[..., 1] = np.clip(3 * y + 40 * wid, 0, 255)
  out[..., 2] = 120 + 50 * wid
  return out


def probe(path: Path) -> dict[str, str]:
  cmd = [
    "ffprobe",
    "-v",
    "error",
    "-select_streams",
    "v:0",
    "-show_entries",
    "stream=color_range,color_space,color_primaries,color_transfer,nb_frames",
    "-of",
    "json",
  ]
  return json.loads(subprocess.run([*cmd, str(path)], capture_output=True, check=True, text=True).stdout)["streams"][0]


def decoded(path: Path, h: int, w: int) -> np.ndarray:
  """Every frame of `path`, (n, h, w, 3) RGB, as ffmpeg decodes it (exact rounding: the default
  scaler truncates, about -1 per channel)."""
  cmd = [
    "ffmpeg",
    "-nostdin",
    "-loglevel",
    "error",
    "-i",
    str(path),
    "-sws_flags",
    "accurate_rnd+full_chroma_int",
    "-f",
    "rawvideo",
    "-pix_fmt",
    "rgb24",
    "-",
  ]
  raw = subprocess.run(cmd, capture_output=True, check=True).stdout
  return np.frombuffer(raw, np.uint8).reshape(-1, h + (h & 1), w + (w & 1), 3)[:, :h, :w]


def roundtrip(tmp_path: Path, device: str, backend: Literal["nvenc", "x264"], h: int, w: int) -> None:
  n, worlds = 8, 2
  src = frames(n, worlds, h, w)
  with recorder(
    tmp_path / "w{world}.mp4", (worlds, 1, h, w), fps=10, backend=backend, device=device, bits_per_pixel=2.0
  ) as rec:
    for i in range(n):
      rec.write(wp.array(src[i], dtype=wp.vec4ub, device=device))
  assert rec.stats.backend == backend and rec.stats.frames == n
  for k in range(worlds):
    tags = probe(tmp_path / f"w{k}.mp4")
    assert (tags["color_range"], tags["color_space"], tags["color_primaries"], tags["color_transfer"]) == (
      "tv",
      "bt709",
      "bt709",
      "bt709",
    )
    err = decoded(tmp_path / f"w{k}.mp4", h, w).astype(float) - src[:, k, 0, ..., :3]
    assert len(err) == n
    assert np.abs(err).mean() < 1.5, np.abs(err).mean()
    assert np.abs(err.reshape(-1, 3).mean(0)).max() < 0.75  # a range or matrix error biases by several codes


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg CLI")
def test_x264_roundtrip(tmp_path: Path) -> None:
  roundtrip(tmp_path, "cpu", "x264", 33, 160)  # odd height: padded


def _nvenc() -> str | None:
  if not wp.is_cuda_available():
    return "no CUDA device"
  return nvenc_status(wp.get_device("cuda:0"), "h264")


@pytest.mark.skipif(shutil.which("ffmpeg") is None or _nvenc() is not None, reason="needs NVENC (PyNvVideoCodec) and ffmpeg")
def test_nvenc_roundtrip(tmp_path: Path) -> None:
  roundtrip(tmp_path, "cuda:0", "nvenc", 129, 256)  # odd height; above NVENC's minimum frame size


def test_nvenc_status_passes_device_ordinal(monkeypatch: pytest.MonkeyPatch) -> None:
  import sys
  import types

  seen: list[tuple[int, str]] = []

  def fake_get_encoder_caps(*, gpuid: int, codec: str) -> dict[str, int]:
    seen.append((gpuid, codec))
    return {"num_encoder_engines": 1}

  fake_nvc = types.ModuleType("PyNvVideoCodec")
  fake_nvc.GetEncoderCaps = fake_get_encoder_caps  # pyrefly: ignore[missing-attribute]
  monkeypatch.setitem(sys.modules, "PyNvVideoCodec", fake_nvc)

  class FakeCudaDevice:
    is_cuda = True
    ordinal = 3
    name = "Fake GPU 3"

  assert nvenc_status(FakeCudaDevice(), "hevc") is None  # pyrefly: ignore[bad-argument-type]
  assert seen == [(3, "hevc")]


def test_stream_paths_preserves_literal_braces(tmp_path: Path) -> None:
  from raywarp.video.recorder import stream_paths

  # Existing directories containing `{foo}` and even `{world}` stay untouched.
  existing_brace = tmp_path / "run_{foo}"
  existing_brace.mkdir()
  assert stream_paths(existing_brace / "out.mp4", 1, 1) == [existing_brace / "out.mp4"]
  assert stream_paths(existing_brace / "w{world:02d}_c{cam}.mp4", 2, 2) == [
    existing_brace / "w00_c0.mp4",
    existing_brace / "w00_c1.mp4",
    existing_brace / "w01_c0.mp4",
    existing_brace / "w01_c1.mp4",
  ]
  existing_world_dir = tmp_path / "{world}"
  existing_world_dir.mkdir()
  assert stream_paths(existing_world_dir / "out.mp4", 1, 1) == [existing_world_dir / "out.mp4"]

  # Non-existing directory with literal braces or unmatched brace stays untouched.
  uncreated = tmp_path / "exp_{abc}_unmatched{"
  assert stream_paths(uncreated / "s{index}.mp4", 2, 1) == [uncreated / "s0.mp4", uncreated / "s1.mp4"]
  # Non-existing directory with `{world}` placeholder still expands.
  assert stream_paths(tmp_path / "w_{world}" / "c_{cam}.mp4", 2, 1) == [
    tmp_path / "w_0" / "c_0.mp4",
    tmp_path / "w_1" / "c_0.mp4",
  ]
  with pytest.raises(ValueError, match="must name each stream"):
    stream_paths(existing_brace / "same.mp4", 2, 1)


def test_encoding_rejects_non_positive_fps() -> None:
  from raywarp.video.encoders import Encoding

  for bad_fps in (0, -1, -30):
    with pytest.raises(ValueError, match="fps"):
      Encoding(fps=bad_fps)


def test_ffmpeg_stderr_captured_on_failure_and_broken_pipe() -> None:
  import sys

  from raywarp.video.encoders import _finish, _run, _write_pipe

  # Non-zero exit captures stderr in RuntimeError.
  proc = _run([sys.executable, "-c", "import sys; sys.stderr.write('simulated_ffmpeg_error\\n'); sys.exit(3)"])
  with pytest.raises(RuntimeError, match="simulated_ffmpeg_error"):
    _finish([proc])

  # Broken pipe mid-stream captures stderr and terminates sibling subprocesses.
  dying = _run(
    [
      sys.executable,
      "-c",
      "import sys; sys.stdin.close(); sys.stderr.write('pipe_died_reason\\n'); sys.stderr.flush(); sys.exit(1)",
    ]
  )
  sibling = _run([sys.executable, "-c", "import time; time.sleep(60)"])
  dying.proc.wait(timeout=5.0)
  with pytest.raises(RuntimeError, match="pipe_died_reason"):
    _write_pipe([dying, sibling], 0, b"x" * (1 << 20))
  assert sibling.proc.poll() is not None


def test_recorder_partial_startup_and_collect_timeout_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  import importlib
  import os
  import subprocess
  import sys

  from raywarp.video import protocol
  from raywarp.video.encoders import Encoding
  from raywarp.video.recorder import Recorder, _ring, _Worker

  rec_mod = importlib.import_module("raywarp.video.recorder")
  monkeypatch.setattr(shutil, "which", lambda _cmd: "/usr/bin/ffmpeg")

  # 1. Partial startup failure terminates already-spawned workers and unlinks mapped ring file.
  spawned: list[_Worker] = []

  def tracking_init(self: _Worker, job: protocol.Job, notify: object = None) -> None:
    del job, notify
    if len(spawned) == 1:
      raise RuntimeError("boom spawning worker 1")
    # Spawn a lightweight sleeping subprocess standing in for worker 0.
    self.proc = subprocess.Popen(
      [sys.executable, "-c", "import time; time.sleep(60)"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    assert self.proc.stdin is not None and self.proc.stdout is not None
    self.fd_in, self.fd_out = self.proc.stdin.fileno(), self.proc.stdout.fileno()
    spawned.append(self)

  created_ring: list[Path] = []

  def tracking_ring(shape: tuple[int, int, int, int], device: wp.Device):
    ring, handle, mapped = _ring(shape, device)
    if mapped is not None:
      created_ring.append(mapped)
    return ring, handle, mapped

  monkeypatch.setattr(_Worker, "__init__", tracking_init)
  monkeypatch.setattr(rec_mod, "_ring", tracking_ring)
  with pytest.raises(RuntimeError, match="boom spawning worker 1"):
    Recorder(
      [tmp_path / "w0.mp4", tmp_path / "w1.mp4"],
      Tiling(2, 16, 16),
      Encoding(fps=10),
      wp.get_device("cpu"),
      "x264",
      depth=2,
      workers=2,
    )
  assert len(spawned) == 1 and spawned[0].proc.poll() is not None
  assert len(created_ring) == 1 and not created_ring[0].exists()

  # 2. POSIX unlinks ring after READY; _collect(block=True) enforces TIMEOUT_S and kills workers.
  spawned.clear()
  created_ring.clear()
  monkeypatch.setattr(rec_mod, "TIMEOUT_S", 0.05)
  monkeypatch.setattr(_Worker, "receive", lambda self: protocol.READY)
  rec = Recorder(
    [tmp_path / "t0.mp4"],
    Tiling(1, 16, 16),
    Encoding(fps=10),
    wp.get_device("cpu"),
    "x264",
    depth=1,
    workers=1,
  )
  assert len(spawned) == 1 and len(created_ring) == 1
  if os.name == "posix":
    assert not created_ring[0].exists()
  assert rec._selector is not None
  monkeypatch.setattr(rec._selector, "select", lambda timeout=None: [])
  with pytest.raises(RuntimeError, match="sent nothing for"):
    rec._collect(block=True)
  assert spawned[0].proc.poll() is not None
  assert not created_ring[0].exists()
  # Calling close() after failure cleanup is idempotent.
  rec.close()


def test_non_contiguous_4d_slices_zero_copy(tmp_path: Path) -> None:
  rng = np.random.default_rng(7)
  full_np = rng.integers(0, 256, (4, 3, 10, 14, 4), dtype=np.uint8)
  full_wp = wp.array(full_np, dtype=wp.vec4ub, device="cpu")

  # Non-contiguous camera slice: rgb[:, :1] -> (4, 1, 10, 14)
  cam_slice = full_wp[:, :1]
  assert not cam_slice.is_contiguous
  tiling = Tiling(4, 10, 14)
  out = wp.zeros((4, 15, 14), dtype=wp.uint8, device="cpu")
  convert(cam_slice, tiling, out)
  got = out.numpy()
  for w in range(4):
    assert np.abs(got[w].astype(int) - reference(full_np[w, 0, ..., :3])).max() <= 1

  # Strided world slice: rgb[::2] -> (2, 3, 10, 14)
  world_slice = full_wp[::2]
  assert not world_slice.is_contiguous
  tiling2 = Tiling(6, 10, 14)
  out2 = wp.zeros((6, 15, 14), dtype=wp.uint8, device="cpu")
  convert(world_slice, tiling2, out2)
  got2 = out2.numpy()
  for wi, w in enumerate((0, 2)):
    for c in range(3):
      assert np.abs(got2[wi * 3 + c].astype(int) - reference(full_np[w, c, ..., :3])).max() <= 1

  if shutil.which("ffmpeg") is not None:
    with recorder(tmp_path / "w{world}.mp4", (4, 1, 10, 14), fps=10, backend="x264", device="cpu") as rec:
      rec.write(cam_slice)
      rec.write(cam_slice)
    assert rec.stats.frames == 2
    mp4_bytes = (tmp_path / "w0.mp4").read_bytes()
    assert b"colr" in mp4_bytes


def test_launches_cache_is_bounded_lru(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  import os

  from raywarp.video import protocol
  from raywarp.video.encoders import Encoding
  from raywarp.video.recorder import Recorder, _Worker

  monkeypatch.setattr(shutil, "which", lambda _cmd: "/usr/bin/ffmpeg")
  pipes: list[tuple[int, int]] = []

  def init_fake(self: _Worker, job: protocol.Job, notify: object = None) -> None:
    del job, notify
    r_fd, w_fd = os.pipe()
    pipes.append((r_fd, w_fd))
    self.fd_out = r_fd
    self.fd_in = w_fd
    self._queue = None
    self._reader = None
    self._notify = None

  monkeypatch.setattr(_Worker, "__init__", init_fake)
  monkeypatch.setattr(_Worker, "receive", lambda self: protocol.READY)
  monkeypatch.setattr(_Worker, "send", lambda self, v: None)
  monkeypatch.setattr(_Worker, "terminate", lambda self: None)
  monkeypatch.setattr(_Worker, "close", lambda self: None)

  rec = Recorder([tmp_path / "a.mp4"], Tiling(1, 8, 8), Encoding(fps=10), wp.get_device("cpu"), "x264", depth=2, workers=1)
  try:
    held: list[wp.array] = []
    for _ in range(10):
      arr = wp.zeros((1, 1, 8, 8), dtype=wp.vec4ub, device="cpu")
      held.append(arr)
      rec.free = [0, 1]
      rec.write(arr)
    assert len(rec.launches) == 4
    # Reusing a cached array hits the LRU without growing past 4.
    rec.free = [0, 1]
    rec.write(held[-1])
    assert len(rec.launches) == 4
  finally:
    rec._cleanup(terminate=True)
    for r_fd, w_fd in pipes:
      os.close(r_fd)
      os.close(w_fd)


def test_upfront_validation_and_write_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  import sys
  import types

  from raywarp.video.encoders import Encoding, mux_command, x264_command

  # Shape / cols / layout / backend / codec / workers / ffmpeg validation upfront.
  with pytest.raises(ValueError, match="H and W"):
    recorder(tmp_path / "a.mp4", (1, 1, 0, 16), device="cpu")
  with pytest.raises(ValueError, match="H and W"):
    recorder(tmp_path / "a.mp4", (1, 1, 16, -4), device="cpu")
  with pytest.raises(ValueError, match="cols"):
    recorder(tmp_path / "a.mp4", (1, 1, 16, 16), layout="mosaic", cols=-1, device="cpu")
  with pytest.raises(ValueError, match="layout"):
    recorder(tmp_path / "a.mp4", (1, 1, 16, 16), layout="grid", device="cpu")  # pyrefly: ignore[bad-argument-type]
  with pytest.raises(ValueError, match="backend"):
    recorder(tmp_path / "a.mp4", (1, 1, 16, 16), backend="svt", device="cpu")  # pyrefly: ignore[bad-argument-type]
  with pytest.raises(ValueError, match="codec"):
    recorder(tmp_path / "a.mp4", (1, 1, 16, 16), codec="av1", device="cpu")  # pyrefly: ignore[bad-argument-type]
  with pytest.raises(ValueError, match="workers"):
    recorder(tmp_path / "a.mp4", (1, 1, 16, 16), workers=0, device="cpu")
  with pytest.raises(ValueError, match="fps"):
    recorder(tmp_path / "a.mp4", (1, 1, 16, 16), fps=0, device="cpu")

  # Missing ffmpeg raises before creating output directory or spawning workers.
  missing_dir = tmp_path / "never_created"
  monkeypatch.setattr(shutil, "which", lambda _cmd: None)
  with pytest.raises(RuntimeError, match="ffmpeg"):
    recorder(missing_dir / "a.mp4", (1, 1, 16, 16), device="cpu")
  assert not missing_dir.exists()

  # NVENC frame_size cap checks.
  fake_nvc = types.ModuleType("PyNvVideoCodec")
  fake_nvc.GetEncoderCaps = lambda *, gpuid, codec: {  # pyrefly: ignore[missing-attribute]
    "num_encoder_engines": 1,
    "width_min": 64,
    "width_max": 4096,
    "height_min": 64,
    "height_max": 4096,
  }
  monkeypatch.setitem(sys.modules, "PyNvVideoCodec", fake_nvc)

  class FakeCudaDevice:
    is_cuda = True
    ordinal = 0
    name = "Fake GPU"

  assert nvenc_status(FakeCudaDevice(), "h264", (1080, 1920)) is None  # pyrefly: ignore[bad-argument-type]
  reason_big = nvenc_status(FakeCudaDevice(), "h264", (1080, 4098))  # pyrefly: ignore[bad-argument-type]
  assert reason_big is not None and "width" in reason_big
  reason_small = nvenc_status(FakeCudaDevice(), "h264", (32, 128))  # pyrefly: ignore[bad-argument-type]
  assert reason_small is not None and "height" in reason_small

  # FFmpeg 8 input + output color flags and MP4 colr atom.
  enc = Encoding(fps=30, codec="h264")
  x_cmd = x264_command(tmp_path / "o.mp4", enc, (64, 64), threads=2)
  i_idx = x_cmd.index("-i")
  assert "-color_primaries" in x_cmd[:i_idx] and "-color_primaries" in x_cmd[i_idx:]
  assert "+faststart+write_colr" in x_cmd
  m_cmd = mux_command(tmp_path / "o.mp4", enc)
  assert "-color_primaries" in m_cmd and "+faststart+write_colr" in m_cmd

  # Recorder.write validates ndim, dtype, device.
  monkeypatch.undo()
  if shutil.which("ffmpeg") is not None:
    with recorder(tmp_path / "v.mp4", (1, 1, 16, 16), fps=10, backend="x264", device="cpu") as rec:
      with pytest.raises(ValueError, match="4D"):
        rec.write(wp.zeros((1, 16, 16), dtype=wp.vec4ub, device="cpu"))  # pyrefly: ignore[bad-argument-type]
      with pytest.raises(ValueError, match="vec4ub"):
        rec.write(wp.zeros((1, 1, 16, 16), dtype=wp.uint8, device="cpu"))  # pyrefly: ignore[bad-argument-type]
      bad_dev_arr = types.SimpleNamespace(ndim=4, dtype=wp.vec4ub, device="fake:9", shape=(1, 1, 16, 16))
      with pytest.raises(ValueError, match="expected"):
        rec.write(bad_dev_arr)  # pyrefly: ignore[bad-argument-type]
      rec.write(wp.zeros((1, 1, 16, 16), dtype=wp.vec4ub, device="cpu"))


def test_recorder_exit_does_not_mask_caller_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  if shutil.which("ffmpeg") is None:
    pytest.skip("needs the ffmpeg CLI")
  closed_called = False

  def fail_close(self: object) -> object:
    nonlocal closed_called
    closed_called = True
    raise RuntimeError("close should not run on exception")

  with pytest.raises(ValueError, match="caller_boom"):
    with recorder(tmp_path / "e.mp4", (1, 1, 16, 16), fps=10, backend="x264", device="cpu") as rec:
      monkeypatch.setattr(type(rec), "close", fail_close)
      rec.write(wp.zeros((1, 1, 16, 16), dtype=wp.vec4ub, device="cpu"))
      raise ValueError("caller_boom")

  assert not closed_called
  assert rec._closed
  assert all(wk.proc.poll() is not None for wk in rec.workers)


def test_contiguous_worker_slices_and_thread_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  import importlib
  import os

  from raywarp.video import protocol
  from raywarp.video.encoders import Encoding
  from raywarp.video.recorder import Recorder, _Worker

  rec_mod = importlib.import_module("raywarp.video.recorder")
  monkeypatch.setattr(shutil, "which", lambda _cmd: "/usr/bin/ffmpeg")
  monkeypatch.setattr(rec_mod, "_process_cores", lambda: 128)
  jobs: list[protocol.Job] = []
  pipes: list[tuple[int, int]] = []

  def init_fake(self: _Worker, job: protocol.Job, notify: object = None) -> None:
    del notify
    jobs.append(job)
    r_fd, w_fd = os.pipe()
    pipes.append((r_fd, w_fd))
    self.fd_out = r_fd
    self.fd_in = w_fd
    self._queue = None
    self._reader = None
    self._notify = None

  monkeypatch.setattr(_Worker, "__init__", init_fake)
  monkeypatch.setattr(_Worker, "receive", lambda self: protocol.READY)
  monkeypatch.setattr(_Worker, "terminate", lambda self: None)
  monkeypatch.setattr(_Worker, "close", lambda self: None)

  paths = [tmp_path / f"f{i}.mp4" for i in range(6)]
  rec = Recorder(paths, Tiling(6, 16, 16), Encoding(fps=10), wp.get_device("cpu"), "x264", depth=2, workers=4)
  try:
    assert [j.frames for j in jobs] == [[0], [1, 2], [3], [4, 5]]
    assert all(j.threads == 16 for j in jobs)
  finally:
    rec._cleanup(terminate=True)
    for r_fd, w_fd in pipes:
      os.close(r_fd)
      os.close(w_fd)


def test_nvenc_encode_waits_on_stream_event_and_worker_handles_sigterm() -> None:
  """`NvencEncoder.encode` synchronizes via `self.stream.wait_event(ready)` (not host-blocking
  `wp.synchronize_event`), and `video/worker.py` installs a SIGTERM handler raising `SystemExit`
  so `finally: encoder.abort()` kills child ffmpeg processes."""
  import inspect
  import signal

  from raywarp.video import encoders, worker

  src = inspect.getsource(encoders.NvencEncoder.encode)
  assert "self.stream.wait_event(ready)" in src
  assert "wp.synchronize_event" not in src

  with pytest.raises(SystemExit) as exc:
    worker._on_sigterm(signal.SIGTERM, None)
  assert exc.value.code == 128 + signal.SIGTERM
