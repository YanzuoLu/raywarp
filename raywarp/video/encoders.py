"""The two encoder back ends of `Recorder`, both fed NV12 frames from the device ring.

- `NvencEncoder`: the GPU's NVENC through PyNvVideoCodec (optional dependency): it reads the NV12
  frames in device memory (CUDA array interface), so no raw frame crosses PCIe; the compressed
  bitstream (a few kB per frame) goes to an `ffmpeg -c:v copy` muxer process per output file,
  which also writes the colour tags into the stream headers (`*_metadata` bitstream filter).
- `X264Encoder`: no NVENC (A100 / H100 / CPU device): the NV12 frames are copied on their own
  stream into pinned host buffers (1.5 bytes per pixel, not RGBA's 4), then piped to one ffmpeg
  libx264 / libx265 process per output file (a process pool: encoding runs on every CPU core,
  outside the Python process).

Both run in the Recorder's encoder processes (`raywarp/video/worker.py`): each process owns a fixed
subset of the output frames and maps the ring and its events through CUDA IPC.
"""

from __future__ import annotations

import dataclasses
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import IO, TYPE_CHECKING, Final, Literal, Protocol

import numpy as np

if TYPE_CHECKING:
  import warp as wp
  from shape_extensions import IntVar

type Codec = Literal["h264", "hevc"]
# NV12 ring: (depth, frames, 3 H / 2, W) uint8.
type Ring[D: IntVar, F: IntVar, H2: IntVar, W: IntVar] = wp.array[wp.uint8, [D, F, H2, W]]

_CODECS: Final[frozenset[str]] = frozenset({"h264", "hevc"})
# BT.709 code points (ITU-T H.273): colour_primaries, transfer_characteristics, matrix_coefficients.
BT709: Final = 1
# Chroma sample location type 1: center (the 2x2 mean of `colour.rgba_to_nv12`).
CHROMA_CENTER: Final = 1
_COLOR_FLAGS: Final = (
  "-color_primaries",
  "bt709",
  "-color_trc",
  "bt709",
  "-colorspace",
  "bt709",
  "-color_range",
  "tv",
)
_PIPE_BYTES: Final = 1024 * 1024


@dataclasses.dataclass(frozen=True)
class Encoding:
  """Encoder settings shared by both back ends.

  Attributes:
    fps: frame rate of the files.
    codec: "h264" (plays everywhere; NVENC up to 4096 px a side) or "hevc" (up to 8192: mosaics).
    bits_per_pixel: target bitrate per pixel and frame (bitrate = bpp x W x H x fps); 0.1-0.2
      keeps rendered content visually lossless at 512-1024 px.
    nvenc_preset: NVENC preset, from the fastest ("P1") to the best ("P7").
    x264_preset: libx264 / libx265 preset of the CPU path ("ultrafast" ... "veryslow").
    gop_seconds: key frame interval (seek granularity).
  """

  fps: int = 30
  codec: Codec = "h264"
  bits_per_pixel: float = 0.15
  nvenc_preset: str = "P3"
  x264_preset: str = "veryfast"
  gop_seconds: float = 2.0

  def __post_init__(self) -> None:
    """Validates encoder parameters."""
    if self.fps < 1:
      raise ValueError(f"fps must be at least 1, got {self.fps}")
    if self.codec not in _CODECS:
      raise ValueError(f"codec must be 'h264' or 'hevc', got {self.codec!r}")
    if not math.isfinite(self.bits_per_pixel) or self.bits_per_pixel <= 0:
      raise ValueError(f"bits_per_pixel must be finite and positive, got {self.bits_per_pixel}")
    if not math.isfinite(self.gop_seconds) or self.gop_seconds <= 0:
      raise ValueError(f"gop_seconds must be finite and positive, got {self.gop_seconds}")

  def bitrate(self, height: int, width: int) -> int:
    """Target bits per second of one (height, width) stream (at least 1 kbps for x264/x265)."""
    return max(1000, round(self.bits_per_pixel * height * width * self.fps))

  @property
  def gop(self) -> int:
    """Frames between key frames."""
    return max(1, round(self.gop_seconds * self.fps))


class Encoder(Protocol):
  """A back end inside an encoder process: it owns some output frames of the ring."""

  def encode(self, slot: int, ready: wp.Event | None) -> None:
    """Encodes its frames of `slot` once `ready` fired; returns when the slot may be reused."""
    ...

  def close(self) -> None:
    """Flushes and finalizes its files."""
    ...

  def abort(self) -> None:
    """Terminates subprocesses immediately on error without raising."""
    ...


_STDERR_LIMIT: Final = 8192


@dataclasses.dataclass
class _Ffmpeg:
  """An ffmpeg subprocess paired with an unlinked temp file capturing its stderr."""

  proc: subprocess.Popen[bytes]
  stderr: IO[bytes]

  def read_stderr(self, limit: int = _STDERR_LIMIT) -> str:
    """The trailing `limit` bytes of captured stderr."""
    try:
      self.stderr.flush()
      self.stderr.seek(0, os.SEEK_END)
      size = self.stderr.tell()
      self.stderr.seek(max(0, size - limit))
      return self.stderr.read().decode("utf-8", errors="replace").strip()
    except OSError:
      return ""

  def close_stderr(self) -> None:
    """Closes the stderr capture file."""
    try:
      self.stderr.close()
    except OSError:
      pass

  def terminate(self) -> None:
    """Closes stdin, terminates/kills the process if still alive, and closes stderr."""
    if self.proc.stdin is not None:
      try:
        self.proc.stdin.close()
      except OSError:
        pass
    if self.proc.poll() is None:
      self.proc.terminate()
      try:
        self.proc.wait(timeout=5.0)
      except subprocess.TimeoutExpired:
        self.proc.kill()
        self.proc.wait()
    else:
      self.proc.wait()
    self.close_stderr()


def _run(cmd: list[str]) -> _Ffmpeg:
  # stdout: the encoder process's own stdout is its reply channel; stderr goes to an unlinked file.
  err = tempfile.TemporaryFile()
  try:
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)
  except BaseException:
    err.close()
    raise
  if sys.platform == "linux" and proc.stdin is not None:
    try:
      import fcntl  # noqa: PLC0415

      fcntl.fcntl(proc.stdin.fileno(), getattr(fcntl, "F_SETPIPE_SZ", 1031), _PIPE_BYTES)
    except OSError:
      pass
  return _Ffmpeg(proc, err)


def _start_all(cmds: Sequence[list[str]]) -> list[_Ffmpeg]:
  """Starts every ffmpeg command; terminates already-started ones if any launch fails."""
  procs: list[_Ffmpeg] = []
  try:
    for cmd in cmds:
      procs.append(_run(cmd))
  except BaseException:
    _abort_all(procs)
    raise
  return procs


def _abort_all(procs: Sequence[_Ffmpeg]) -> None:
  """Terminates every ffmpeg subprocess without raising."""
  for item in procs:
    item.terminate()


def _write_pipe(procs: Sequence[_Ffmpeg], index: int, data: bytes | memoryview) -> None:
  """Writes `data` to `procs[index]`'s stdin; on OSError terminates all and reports stderr."""
  item = procs[index]
  stdin = item.proc.stdin
  assert stdin is not None
  try:
    stdin.write(data)
  except OSError as e:
    try:
      stdin.close()
    except OSError:
      pass
    try:
      item.proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
      pass
    err = item.read_stderr()
    _abort_all(procs)
    detail = f":\n{err}" if err else f" ({e})"
    raise RuntimeError(f"ffmpeg exited early ({item.proc.args}){detail}") from None


def _finish(procs: Sequence[_Ffmpeg]) -> None:
  """Closes stdin on every process, waits for exit, and raises with captured stderr on failure."""
  for item in procs:
    if item.proc.stdin is not None:
      try:
        item.proc.stdin.close()
      except OSError:
        pass
  failed: list[tuple[object, int, str]] = []
  try:
    for item in procs:
      rc = item.proc.wait()
      if rc != 0:
        failed.append((item.proc.args, rc, item.read_stderr()))
  finally:
    for item in procs:
      item.close_stderr()
  if failed:
    args, rc, err = failed[0]
    detail = f":\n{err}" if err else ""
    raise RuntimeError(f"ffmpeg failed (exit {rc}): {args}{detail}")


def mux_command(path: Path, enc: Encoding) -> list[str]:
  """Ffmpeg reading an Annex B elementary stream on stdin, writing `path` (no re-encode) with
  BT.709 limited-range tags in the stream headers and MP4 `colr` atom."""
  tags = (
    f"colour_primaries={BT709}:transfer_characteristics={BT709}:matrix_coefficients={BT709}"
    f":video_full_range_flag=0:chroma_sample_loc_type={CHROMA_CENTER}"
  )
  cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", enc.codec, "-framerate", str(enc.fps), "-i", "pipe:0"]
  cmd += ["-c:v", "copy", "-bsf:v", f"{enc.codec}_metadata={tags}", *_COLOR_FLAGS]
  cmd += ["-movflags", "+faststart+write_colr"]
  return [*cmd, *(["-tag:v", "hvc1"] if enc.codec == "hevc" else []), str(path)]


def x264_command(path: Path, enc: Encoding, size: tuple[int, int], threads: int) -> list[str]:
  """Ffmpeg encoding raw NV12 frames of `size` (height, width) from stdin with libx264 / libx265."""
  h, w = size
  rate = enc.bitrate(h, w)
  cmd = [
    "ffmpeg",
    "-nostdin",
    "-loglevel",
    "error",
    "-y",
    "-f",
    "rawvideo",
    "-pix_fmt",
    "nv12",
    "-s",
    f"{w}x{h}",
    "-framerate",
    str(enc.fps),
    *_COLOR_FLAGS,
    "-i",
    "pipe:0",
    "-c:v",
    "libx264" if enc.codec == "h264" else "libx265",
    "-preset",
    enc.x264_preset,
    "-b:v",
    str(rate),
    "-maxrate",
    str(2 * rate),
    "-bufsize",
    str(2 * rate),
    "-g",
    str(enc.gop),
    "-bf",
    "0",
    "-threads",
    str(threads),
    *_COLOR_FLAGS,
    f"-{'x264' if enc.codec == 'h264' else 'x265'}-params",
    f"chromaloc={CHROMA_CENTER}",
    "-movflags",
    "+faststart+write_colr",
  ]
  return [*cmd, *(["-tag:v", "hvc1"] if enc.codec == "hevc" else []), str(path)]


def _cap_int(caps: dict[object, object], *keys: str) -> int | None:
  for key in keys:
    val = caps.get(key)
    if isinstance(val, int) and val > 0:
      return val
  return None


def nvenc_status(
  device: wp.Device,
  codec: Codec,
  frame_size: tuple[int, int] | None = None,
) -> str | None:
  """None when NVENC can encode `codec` (and `frame_size`, if given) on `device`, else why not."""
  if not device.is_cuda:
    return "not a CUDA device"
  try:
    import PyNvVideoCodec as nvc  # noqa: PLC0415
  except ImportError as e:
    return f"PyNvVideoCodec not importable ({e})"
  except RuntimeError as e:  # its import raises when the driver's libnvidia-encode is missing
    return f"PyNvVideoCodec: {str(e).splitlines()[0]}"
  get_caps = getattr(nvc, "GetEncoderCaps", None)
  if not callable(get_caps):
    return f"PyNvVideoCodec has no GetEncoderCaps on {device.name}"
  try:
    caps = get_caps(gpuid=device.ordinal, codec=codec)
  except Exception as e:  # noqa: BLE001  (the binding raises its own types: no NVENC on this GPU)
    return f"no NVENC {codec} on {device.name} ({e})"
  if not isinstance(caps, dict) or not caps or int(caps.get("num_encoder_engines", 1)) < 1:
    return f"no NVENC {codec} on {device.name}"
  if frame_size is not None:
    h, w = frame_size
    min_w = _cap_int(caps, "width_min", "min_width")
    max_w = _cap_int(caps, "width_max", "max_width")
    min_h = _cap_int(caps, "height_min", "min_height")
    max_h = _cap_int(caps, "height_max", "max_height")
    if (min_w is not None and w < min_w) or (max_w is not None and w > max_w):
      return f"frame width {w} outside NVENC {codec} limits [{min_w or 0}, {max_w or 'inf'}]"
    if (min_h is not None and h < min_h) or (max_h is not None and h > max_h):
      return f"frame height {h} outside NVENC {codec} limits [{min_h or 0}, {max_h or 'inf'}]"
  return None


def _bitstream(packets: bytes | bytearray | memoryview | list[dict[str, bytes | memoryview]]) -> bytes:
  """The bytes of an Encode / EndEncode result: a buffer (PyNvVideoCodec < 2.1) or a list of
  packets with a "data" buffer."""
  if isinstance(packets, list):
    return b"".join(bytes(p["data"]) for p in packets)
  return bytes(packets)


class _Plane:
  """One plane of an NV12 frame in device memory (CUDA array interface v3)."""

  def __init__(self, ptr: int, shape: tuple[int, int, int], strides: tuple[int, int, int]) -> None:
    self.__cuda_array_interface__ = {"shape": shape, "strides": strides, "data": (ptr, False), "typestr": "|u1", "version": 3}


class Nv12Frame:
  """An NV12 frame of the ring as PyNvVideoCodec's device input: `cuda()` lists the Y plane
  (H, W, 1) and the interleaved CbCr plane (H / 2, W / 2, 2), both of pitch W."""

  def __init__(self, ptr: int, height: int, width: int) -> None:
    """The frame at device address `ptr` of an (height, width) image."""
    self.planes = [
      _Plane(ptr, (height, width, 1), (width, 1, 1)),
      _Plane(ptr + height * width, (height // 2, width // 2, 2), (width, 2, 1)),
    ]

  def cuda(self) -> list[_Plane]:
    """The planes."""
    return self.planes


class NvencEncoder:
  """NVENC sessions (one per output frame of `frames`) reading the device ring; `ffmpeg -c copy`
  muxers."""

  def __init__(self, ring: Ring, frames: Sequence[int], paths: Sequence[Path], enc: Encoding) -> None:
    """Opens a session and a muxer per frame of `frames` (written to `paths`)."""
    import PyNvVideoCodec as nvc  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    device = ring.device
    h, w = ring.shape[2] * 2 // 3, ring.shape[3]
    rate = enc.bitrate(h, w)
    config = {
      "codec": enc.codec,
      "preset": enc.nvenc_preset,
      "tuning_info": "high_quality",
      "rc": "vbr",
      "bitrate": rate,
      "maxbitrate": 2 * rate,
      "vbvbufsize": 2 * rate,
      "fps": enc.fps,
      "gop": enc.gop,
      "idrperiod": enc.gop,
      "bf": 0,
      "repeatspspps": 1,
    }
    self.stream = wp.Stream(device)
    self.sessions = []
    try:
      for path in paths:
        try:
          session = nvc.CreateEncoder(
            w, h, "NV12", False, cudacontext=device.context, cudastream=self.stream.cuda_stream, **config
          )
        except Exception as e:
          hint = (
            " (if opening many streams on a GeForce GPU, try layout='mosaic' or fewer streams)"
            if "session" in str(e).lower() or len(paths) > 1
            else ""
          )
          raise RuntimeError(f"NVENC {enc.codec} {w}x{h} session for {path} failed: {type(e).__name__}: {e}{hint}") from e
        self.sessions.append(session)
      self.muxers = _start_all([mux_command(p, enc) for p in paths])
    except BaseException:
      self.sessions.clear()
      raise
    frame_bytes = ring.shape[2] * w
    base = int(ring.ptr or 0)  # an allocated ring's device address
    self.inputs = [
      [Nv12Frame(base + (k * ring.shape[1] + f) * frame_bytes, h, w) for f in frames] for k in range(ring.shape[0])
    ]

  def encode(self, slot: int, ready: wp.Event | None) -> None:
    """Each session encodes its frame of the slot; the sessions' copy stream is drained before the
    slot is released."""
    import warp as wp  # noqa: PLC0415

    if ready is not None:
      self.stream.wait_event(ready)
    for i, session in enumerate(self.sessions):
      self._send(i, _bitstream(session.Encode(self.inputs[slot][i])))
    wp.synchronize_stream(self.stream)

  def _send(self, i: int, data: bytes) -> None:
    if data:
      _write_pipe(self.muxers, i, data)

  def close(self) -> None:
    """Flushes every session (EndEncode) into its muxer and waits for the files."""
    try:
      for i, session in enumerate(self.sessions):
        self._send(i, _bitstream(session.EndEncode()))
    except BaseException:
      _abort_all(self.muxers)
      raise
    finally:
      self.sessions.clear()
    _finish(self.muxers)

  def abort(self) -> None:
    """Releases sessions and terminates all muxer subprocesses."""
    self.sessions.clear()
    _abort_all(self.muxers)


class X264Encoder:
  """Device ring -> single pinned host buffer on a copy stream, then one libx264 / libx265 process
  per output frame of `frames` (a CPU-device ring is host memory already: no copy and no Warp)."""

  def __init__(
    self,
    ring: Ring | np.ndarray,
    frames: Sequence[int],
    paths: Sequence[Path],
    enc: Encoding,
    threads: int,
  ) -> None:
    """Allocates one pinned host slot (CUDA only) and starts an encoder process per frame of
    `frames` (`threads` encoder threads each)."""
    self.frames = list(frames)
    if not self.frames:
      raise ValueError("X264Encoder requires at least one frame")
    self._start = self.frames[0]
    self._stop = self._start + len(self.frames)
    if self.frames != list(range(self._start, self._stop)):
      raise ValueError(f"X264Encoder requires contiguous frame indices, got {self.frames}")
    self._ring_wp: Ring | None = None
    self.host: wp.array3d[wp.uint8] | None = None
    self.copy_stream: wp.Stream | None = None
    size = (ring.shape[2] * 2 // 3, ring.shape[3])
    if isinstance(ring, np.ndarray):
      self.host_np = ring
    else:
      import warp as wp  # noqa: PLC0415

      if ring.device.is_cuda:
        self._ring_wp = ring
        host_shape = (len(self.frames), ring.shape[2], ring.shape[3])
        self.host = wp.empty(host_shape, dtype=wp.uint8, device="cpu", pinned=True)
        self.host_np = np.asarray(self.host)
        self.copy_stream = wp.Stream(ring.device)
      else:
        self.host_np = np.asarray(ring)
    self.procs = _start_all([x264_command(p, enc, size, threads) for p in paths])

  def encode(self, slot: int, ready: wp.Event | None) -> None:
    """Copies the slot's contiguous frame slice to pinned memory after `ready` (copy stream);
    pipes each frame to ffmpeg."""
    if self._ring_wp is not None and self.host is not None and self.copy_stream is not None:
      import warp as wp  # noqa: PLC0415

      if ready is not None:
        self.copy_stream.wait_event(ready)
      wp.copy(self.host, self._ring_wp[slot, self._start : self._stop], stream=self.copy_stream)
      wp.synchronize_stream(self.copy_stream)
      for i in range(len(self.frames)):
        _write_pipe(self.procs, i, memoryview(self.host_np[i]))
    else:
      for i, f in enumerate(self.frames):
        _write_pipe(self.procs, i, memoryview(self.host_np[slot, f]))

  def close(self) -> None:
    """Closes the pipes and waits for the files."""
    _finish(self.procs)

  def abort(self) -> None:
    """Terminates all ffmpeg encoder subprocesses."""
    _abort_all(self.procs)
