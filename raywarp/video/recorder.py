"""`recorder`: render-loop-friendly MP4 recording of raywarp's `rgb` output (docs/recording.md).

The render thread only replays one small recorded kernel launch per frame (RGBA -> NV12 into a
ring slot, on the render stream), records an event and sends the slot number to the encoder
processes (`raywarp/video/worker.py`: they map the ring and the events through CUDA IPC, so
encoding never takes the render process's GIL). The render thread blocks only when every ring
slot is still being encoded (the encoders are slower than the renderer): `RecordStats.blocked_s`
says how long.

Pipeline per `write`:
  render stream:   ... render -> rgba_to_nv12 (ring[slot]) -> event ready[slot] -> next render ...
  encoder process: wait ready[slot] -> NVENC sessions read ring[slot] (or: copy stream -> pinned
                   host -> ffmpeg libx264 pipes) -> "slot done" back to the recorder
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import queue
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
import warp as wp

from raywarp.video import colour, protocol
from raywarp.video.encoders import Codec, Encoding, Ring, nvenc_status

if TYPE_CHECKING:
  from shape_extensions import IntVar

# Longest wait for an encoder process's message (start-up imports included) before it is killed.
TIMEOUT_S: Final = 120.0
_LAUNCH_CACHE_MAX: Final = 4
_LAYOUTS: Final[frozenset[str]] = frozenset({"streams", "mosaic"})
_BACKENDS: Final[frozenset[str]] = frozenset({"auto", "nvenc", "x264"})
type Layout = Literal["streams", "mosaic"]
type Backend = Literal["auto", "nvenc", "x264"]
# raywarp's default `rgb` output: (nworld, ncam, H, W) RGBA8, sRGB.
type Rgb[NWorld: IntVar, NCam: IntVar, H: IntVar, W: IntVar] = wp.array[wp.vec4ub, [NWorld, NCam, H, W]]


def _process_cores() -> int:
  """CPU cores available to this process (affinity-aware on Linux)."""
  if sys.platform == "linux":
    return max(1, len(os.sched_getaffinity(0)))
  return os.cpu_count() or 1


def _require_ffmpeg() -> None:
  if shutil.which("ffmpeg") is None:
    raise RuntimeError("ffmpeg CLI not found on PATH (required for video recording)")


@dataclasses.dataclass
class RecordStats:
  """What a recording cost.

  Attributes:
    frames: writes.
    blocked_s: render-thread seconds spent waiting for a free ring slot (0: never slowed down).
    write_s: render-thread seconds inside `write` (blocked_s included).
    close_s: seconds `close` waited for the encoders to drain and the files to finish.
    backend: "nvenc" or "x264".
    reason: why NVENC was not used ("" when it was).
  """

  frames: int = 0
  blocked_s: float = 0.0
  write_s: float = 0.0
  close_s: float = 0.0
  backend: str = ""
  reason: str = ""


class _Worker:
  """One encoder process (`raywarp/video/worker.py`) and its pipes."""

  def __init__(self, job: protocol.Job, notify: threading.Event | None = None) -> None:
    worker_script = str(Path(__file__).with_name("worker.py"))
    self.proc = subprocess.Popen([sys.executable, worker_script], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert self.proc.stdin is not None and self.proc.stdout is not None
    self.fd_in, self.fd_out = self.proc.stdin.fileno(), self.proc.stdout.fileno()
    self._notify = notify
    self._queue: queue.Queue[tuple[int, str | None] | None] | None = None
    self._reader: threading.Thread | None = None
    if sys.platform == "win32":
      self._queue = queue.Queue()
      self._reader = threading.Thread(target=self._pump, name="raywarp-video-reader", daemon=True)
      self._reader.start()
    try:
      data = protocol.encode_job(job)
      protocol.write_exact(self.fd_in, protocol.INT.pack(len(data)) + data)
    except BaseException:
      self.terminate()
      raise

  def _pump(self) -> None:
    """Reads worker replies on platforms where `selectors` does not support pipe FDs."""
    assert self._queue is not None
    try:
      while True:
        value = protocol.read_int(self.fd_out)
        text = protocol.read_exact(self.fd_out, protocol.read_int(self.fd_out)).decode() if value == protocol.ERROR else None
        self._queue.put((value, text))
        if self._notify is not None:
          self._notify.set()
    except (EOFError, OSError, ValueError):
      self._queue.put(None)
      if self._notify is not None:
        self._notify.set()

  def has_message(self) -> bool:
    """Whether a queued message is already waiting (used on platforms without pipe `selectors`)."""
    return self._queue is not None and not self._queue.empty()

  def send(self, value: int) -> None:
    """A slot to encode, or FINISH."""
    protocol.send_int(self.fd_in, value)

  def _wait_readable(self, timeout: float) -> bool:
    with selectors.DefaultSelector() as sel:
      sel.register(self.fd_out, selectors.EVENT_READ)
      return bool(sel.select(timeout))

  def receive(self) -> int:
    """The next message (blocking, at most TIMEOUT_S); raises the process's error."""
    if self._queue is not None:
      try:
        item = self._queue.get(timeout=TIMEOUT_S)
      except queue.Empty:
        self.terminate()
        raise RuntimeError(f"video encoder process sent nothing for {TIMEOUT_S} s (killed)") from None
      if item is None:
        raise RuntimeError(f"video encoder process exited with {self.proc.wait()}")
      value, text = item
      if value == protocol.ERROR:
        raise RuntimeError(f"video encoder process failed:\n{text}")
      return value
    if not self._wait_readable(TIMEOUT_S):
      self.terminate()
      raise RuntimeError(f"video encoder process sent nothing for {TIMEOUT_S} s (killed)")
    try:
      value = protocol.read_int(self.fd_out)
    except EOFError:
      raise RuntimeError(f"video encoder process exited with {self.proc.wait()}") from None
    if value == protocol.ERROR:
      text = protocol.read_exact(self.fd_out, protocol.read_int(self.fd_out)).decode()
      raise RuntimeError(f"video encoder process failed:\n{text}")
    return value

  def try_error(self) -> str | None:
    """Reads a pending error message from the worker without blocking long, if any."""
    if self._queue is not None:
      try:
        item = self._queue.get(timeout=0.2)
      except queue.Empty:
        return None
      if item is not None and item[0] == protocol.ERROR:
        return item[1]
      return None
    try:
      if not self._wait_readable(0.2):
        return None
      value = protocol.read_int(self.fd_out)
      if value == protocol.ERROR:
        return protocol.read_exact(self.fd_out, protocol.read_int(self.fd_out)).decode()
    except (OSError, EOFError, ValueError):
      return None
    return None

  def _close_pipes(self) -> None:
    proc = getattr(self, "proc", None)
    if proc is None:
      return
    for f in (proc.stdin, proc.stdout):
      if f is not None:
        try:
          f.close()
        except OSError:
          pass

  def terminate(self) -> None:
    """Closes the pipes and terminates/kills the encoder process."""
    self._close_pipes()
    if self.proc.poll() is None:
      self.proc.terminate()
      try:
        self.proc.wait(timeout=5.0)
      except subprocess.TimeoutExpired:
        self.proc.kill()
        self.proc.wait()
    else:
      self.proc.wait()

  def close(self) -> None:
    """Closes the pipes and waits briefly for exit, terminating if stuck."""
    self._close_pipes()
    try:
      self.proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
      self.terminate()


class Recorder:
  """MP4 files from successive `rgb` outputs (create with `recorder`)."""

  def __init__(
    self,
    paths: list[Path],
    tiling: colour.Tiling,
    enc: Encoding,
    device: wp.Device,
    backend: Backend,
    depth: int,
    workers: int,
  ) -> None:
    """Allocates the ring and starts `workers` encoder processes (`recorder`'s arguments; at most
    one per output frame)."""
    if depth < 1:
      raise ValueError(f"depth must be at least 1, got {depth}")
    if workers < 1:
      raise ValueError(f"workers must be at least 1, got {workers}")
    if len(paths) != tiling.frames:
      raise ValueError(f"expected {tiling.frames} output paths, got {len(paths)}")
    h, w = tiling.frame_size
    self.tiling, self.device, self.stats = tiling, device, RecordStats()
    self.stats.backend, self.stats.reason = choose(device, enc.codec, backend, (h, w))
    _require_ffmpeg()
    self.mapped: Path | None = None
    self.workers: list[_Worker] = []
    self._selector: selectors.BaseSelector | None = None
    self._notify = threading.Event()
    self._closed = False
    shape = (depth, tiling.frames, h * 3 // 2, w)
    try:
      self.ring, handle, self.mapped = _ring(shape, device)
      with wp.ScopedDevice(device):
        self.ready = [wp.Event(device, interprocess=True) for _ in range(depth)] if device.is_cuda else []
        events = [e.ipc_handle() for e in self.ready]
      self.launches: OrderedDict[tuple[int, tuple[int, ...], str], list[colour.Launch]] = OrderedDict()
      self.free = list(range(depth))
      self.pending = [0] * depth
      threads = min(16, max(1, _process_cores() // len(paths)))
      nworkers = max(1, min(workers, tiling.frames))
      if sys.platform != "win32":
        self._selector = selectors.DefaultSelector()
      for k in range(nworkers):
        start = tiling.frames * k // nworkers
        stop = tiling.frames * (k + 1) // nworkers
        frames = list(range(start, stop))
        job = protocol.Job(
          str(device), self.stats.backend, enc, frames, [paths[f] for f in frames], shape, handle,
          events, threads,
        )  # fmt: skip
        wk = _Worker(job) if sys.platform != "win32" else _Worker(job, self._notify)
        self.workers.append(wk)
        if self._selector is not None:
          self._selector.register(wk.fd_out, selectors.EVENT_READ, wk)
      for wk in self.workers:
        if wk.receive() != protocol.READY:
          raise RuntimeError("video encoder process did not start")
      if os.name == "posix" and self.mapped is not None:
        self.mapped.unlink(missing_ok=True)
        self.mapped = None
    except BaseException:
      self._cleanup(terminate=True)
      raise

  def _stop_workers(self, *, terminate: bool) -> None:
    """Signals EOF (or terminates) every worker first, then joins them on one shared deadline."""
    procs: list[subprocess.Popen[bytes]] = []
    for wk in self.workers:
      proc: subprocess.Popen[bytes] | None = getattr(wk, "proc", None)
      if proc is None:
        (wk.terminate if terminate else wk.close)()
        continue
      wk._close_pipes()  # noqa: SLF001  # signal EOF to every worker before joining concurrently
      if terminate and proc.poll() is None:
        proc.terminate()
      procs.append(proc)
    deadline = time.monotonic() + 5.0
    for proc in procs:
      try:
        proc.wait(timeout=max(0.0, deadline - time.monotonic()))
      except subprocess.TimeoutExpired:
        if proc.poll() is None:
          proc.kill()
          proc.wait()

  def _cleanup(self, *, terminate: bool = False) -> None:
    """Closes or terminates all workers and unlinks any shared-memory ring file."""
    self._closed = True
    if self._selector is not None:
      self._selector.close()
      self._selector = None
    self._stop_workers(terminate=terminate)
    if hasattr(self, "launches"):
      self.launches.clear()
    if hasattr(self, "ring"):
      ring = self.ring
      del self.ring
      ref: object = getattr(ring, "_ref", None)
      while ref is not None and not isinstance(ref, np.memmap):
        ref = getattr(ref, "base", None)
      del ring
      if isinstance(ref, np.memmap):
        mm = getattr(ref, "_mmap", None)
        if mm is not None:
          mm.close()
      del ref
    if self.mapped is not None:
      self.mapped.unlink(missing_ok=True)
      self.mapped = None

  def write[NWorld: IntVar, NCam: IntVar, H: IntVar, W: IntVar](self, rgb: Rgb[NWorld, NCam, H, W]) -> None:
    """Queues one frame of every world and camera (call after the render, on its stream; returns
    at once unless every ring slot is still being encoded)."""
    if self._closed:
      raise RuntimeError("recorder is closed")
    if rgb.ndim != 4:
      raise ValueError(f"rgb must be 4D (nworld, ncam, H, W), got {rgb.ndim}D with shape {tuple(rgb.shape)}")
    if rgb.dtype != wp.vec4ub:
      raise ValueError(f"rgb dtype must be wp.vec4ub, got {rgb.dtype}")
    if rgb.device != self.device:
      raise ValueError(f"rgb is on {rgb.device}, expected {self.device}")
    t0 = time.perf_counter()
    nworld, ncam, h, w = rgb.shape
    if (nworld * ncam, h, w) != (self.tiling.count, self.tiling.height, self.tiling.width):
      raise ValueError(f"rgb is {tuple(rgb.shape)}; the recorder was made for {self.tiling}")
    try:
      self._collect(block=False)
      while not self.free:
        self._collect(block=True)
      slot = self.free.pop()
      self.stats.blocked_s += time.perf_counter() - t0
      stream = wp.get_stream(self.device) if self.device.is_cuda else None
      self._launches(rgb)[slot].launch(stream)
      if stream is not None:
        stream.record_event(self.ready[slot])
      self.pending[slot] = len(self.workers)
      for wk in self.workers:
        try:
          wk.send(slot)
        except OSError as e:
          detail = wk.try_error()
          if detail:
            raise RuntimeError(f"video encoder process failed:\n{detail}") from None
          raise RuntimeError(f"video encoder pipe failed: {e}") from e
    except BaseException:
      self._cleanup(terminate=True)
      raise
    self.stats.frames += 1
    self.stats.write_s += time.perf_counter() - t0

  def _collect(self, block: bool) -> None:
    """Frees the slots the encoder processes finished (waits at most `TIMEOUT_S` when `block`)."""
    if sys.platform == "win32":
      deadline = time.monotonic() + TIMEOUT_S
      while True:
        self._notify.clear()
        ready_workers = [wk for wk in self.workers if wk.has_message()]
        if ready_workers or not block:
          break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
          self._cleanup(terminate=True)
          raise RuntimeError(f"video encoder process sent nothing for {TIMEOUT_S} s (killed)")
        self._notify.wait(timeout=remaining)
      for wk in ready_workers:
        while wk.has_message():
          slot = wk.receive()
          self.pending[slot] -= 1
          if self.pending[slot] == 0:
            self.free.append(slot)
      return
    assert self._selector is not None
    events = self._selector.select(TIMEOUT_S if block else 0)
    if block and not events:
      self._cleanup(terminate=True)
      raise RuntimeError(f"video encoder process sent nothing for {TIMEOUT_S} s (killed)")
    while events:
      for key, _mask in events:
        wk: _Worker = key.data
        slot = wk.receive()
        self.pending[slot] -= 1
        if self.pending[slot] == 0:
          self.free.append(slot)
      events = self._selector.select(0)

  def _launches(self, rgb: Rgb) -> list[colour.Launch]:
    """The recorded conversion of `rgb` into each ring slot (bounded LRU: a renderer reuses the
    same output arrays every frame, while fresh per-frame arrays do not leak memory)."""
    key = (int(rgb.ptr or 0), tuple(int(d) for d in rgb.shape), str(rgb.strides))
    cached = self.launches.get(key)
    if cached is not None:
      self.launches.move_to_end(key)
      return cached
    if len(self.launches) >= _LAUNCH_CACHE_MAX:
      self.launches.popitem(last=False)
    launches = [colour.record(rgb, self.tiling, self.ring[k]) for k in range(self.ring.shape[0])]
    self.launches[key] = launches
    return launches

  def close(self) -> RecordStats:
    """Lets the encoder processes drain and finish the files; raises when one failed."""
    if self._closed:
      return self.stats
    t0 = time.perf_counter()
    error: RuntimeError | None = None
    try:
      for wk in self.workers:
        try:
          wk.send(protocol.FINISH)
        except OSError as e:
          if error is None:
            detail = wk.try_error()
            error = RuntimeError(f"video encoder process failed:\n{detail}" if detail else f"video encoder pipe failed: {e}")
      if error is not None:
        raise error
      if self._selector is not None and len(self.workers) > 1:
        pending_done = set(self.workers)
        while pending_done:
          events = self._selector.select(TIMEOUT_S)
          if not events:
            raise RuntimeError(f"video encoder process sent nothing for {TIMEOUT_S} s (killed)")
          for key, _mask in events:
            wk: _Worker = key.data
            if wk in pending_done and wk.receive() == protocol.DONE:
              pending_done.discard(wk)
      else:
        for wk in self.workers:
          while wk.receive() != protocol.DONE:
            pass
    except BaseException:
      self._cleanup(terminate=True)
      raise
    self._cleanup(terminate=False)
    self.stats.close_s = time.perf_counter() - t0
    return self.stats

  def __enter__(self) -> Recorder:
    """The recorder itself."""
    return self

  def __exit__(
    self,
    exc_type: type[BaseException] | None,
    exc: BaseException | None,
    tb: object,
  ) -> None:
    """Drains and closes the recorder, or terminates workers immediately on an active exception."""
    del exc, tb
    if exc_type is not None:
      self._cleanup(terminate=True)
      return
    self.close()

  def __del__(self) -> None:
    """Best-effort cleanup if the recorder is garbage-collected without `close()`."""
    if not getattr(self, "_closed", True):
      with contextlib.suppress(Exception):
        self._cleanup(terminate=True)


def choose(
  device: wp.Device,
  codec: Codec,
  backend: Backend,
  frame_size: tuple[int, int] | None = None,
) -> tuple[str, str]:
  """(back end, why not NVENC: "" when NVENC is used)."""
  if backend not in _BACKENDS:
    raise ValueError(f"backend must be 'auto', 'nvenc', or 'x264', got {backend!r}")
  reason = nvenc_status(device, codec, frame_size) if backend != "x264" else "x264 requested"
  if backend == "nvenc" and reason is not None:
    raise RuntimeError(f"backend='nvenc' but {reason}")
  return ("nvenc", "") if reason is None else ("x264", reason)


def _ring(shape: tuple[int, int, int, int], device: wp.Device) -> tuple[Ring, bytes | str, Path | None]:
  """The NV12 ring, how an encoder process opens it (CUDA IPC handle: a plain allocation, as
  stream-ordered pool memory cannot be shared; or a memory-mapped file), and that file."""
  if device.is_cuda:
    # The device's context must be current: Warp's IPC calls only log a CUDA error otherwise.
    with wp.ScopedDevice(device), wp.ScopedMempool(device, False):
      ring = wp.empty(shape, dtype=wp.uint8, device=device)
      handle = ring.ipc_handle()
    if handle == bytes(len(handle)):
      raise RuntimeError(f"no CUDA IPC handle for the video ring on {device}")
    return ring, handle, None
  tmp = Path("/dev/shm" if Path("/dev/shm").is_dir() else tempfile.gettempdir())
  fd, name = tempfile.mkstemp(prefix="raywarp_video_", dir=tmp)
  os.close(fd)
  host = np.memmap(name, np.uint8, "w+", shape=shape)
  return wp.array(host, dtype=wp.uint8, device="cpu", copy=False), name, Path(name)


_STREAM_FIELD: Final = re.compile(r"\{(world|cam|index)(?::([^{}]*))?\}")


def _format_stream_part(part: str, world: int, cam: int, index: int) -> str:
  """Expands `{world}`, `{cam}` and `{index}` in one path part, leaving literal braces intact."""
  values = {"world": world, "cam": cam, "index": index}

  def repl(m: re.Match[str]) -> str:
    return format(values[m.group(1)], m.group(2) or "")

  return _STREAM_FIELD.sub(repl, part)


def stream_paths(path: str | Path, nworld: int, ncam: int) -> list[Path]:
  """One path per (world, camera), world-major: non-existing path parts formatted with `{world}`,
  `{cam}` and `{index}` (literal `{` / `}` in directories are preserved)."""
  p = Path(path)
  prefix = p.parent
  suffix = [p.name]
  while prefix != prefix.parent and not prefix.exists():
    suffix.append(prefix.name)
    prefix = prefix.parent
  suffix.reverse()
  paths = [
    prefix.joinpath(*(_format_stream_part(part, i // ncam, i % ncam, i) for part in suffix)) for i in range(nworld * ncam)
  ]
  if len(set(paths)) != len(paths):
    raise ValueError(f"{path!r} must name each stream: use {{world}}, {{cam}} or {{index}}")
  return paths


def recorder(
  path: str | Path,
  shape: tuple[int, int, int, int],
  *,
  fps: int = 30,
  layout: Layout = "streams",
  codec: Codec = "h264",
  backend: Backend = "auto",
  cols: int = 0,
  depth: int = 6,
  workers: int = 4,
  device: str | None = None,
  **encoding: float | str,
) -> Recorder:
  """A Recorder of `rgb` outputs of `shape` (nworld, ncam, H, W).

  Args:
    path: the MP4 file; with layout "streams" and several images, a template naming each stream
      (`"out/world{world:03d}_cam{cam}.mp4"`; `{index}` = world * ncam + cam).
    shape: the `rgb` output's (nworld, ncam, H, W).
    fps: frame rate of the files.
    layout: "streams" (one file per world and camera) or "mosaic" (all images tiled on one
      frame).
    cols: a mosaic's images per row (0: a square grid).
    codec: "h264" or "hevc" (mosaics wider than 4096 px need hevc on NVENC).
    backend: "nvenc" (GPU encoder; raises without one), "x264" (CPU encoder processes) or "auto":
      NVENC when the device has one and PyNvVideoCodec imports, else x264 (`RecordStats.reason`).
    depth: ring slots (frames in flight between the renderer and the encoders).
    workers: encoder processes (each owns a fixed subset of the output files).
    device: the device of the `rgb` arrays (None: Warp's default device).
    encoding: further `Encoding` fields (bits_per_pixel, nvenc_preset, x264_preset, gop_seconds).
  """
  nworld, ncam, h, w = shape
  if nworld <= 0 or ncam <= 0:
    raise ValueError(f"shape (nworld, ncam, H, W) must have positive nworld and ncam, got {shape}")
  if h <= 0 or w <= 0:
    raise ValueError(f"shape (nworld, ncam, H, W) must have positive H and W, got {shape}")
  if cols < 0:
    raise ValueError(f"cols must be >= 0, got {cols}")
  if layout not in _LAYOUTS:
    raise ValueError(f"layout must be 'streams' or 'mosaic', got {layout!r}")
  if backend not in _BACKENDS:
    raise ValueError(f"backend must be 'auto', 'nvenc', or 'x264', got {backend!r}")
  if depth < 1:
    raise ValueError(f"depth must be at least 1, got {depth}")
  if workers < 1:
    raise ValueError(f"workers must be at least 1, got {workers}")
  enc = Encoding(fps=fps, codec=codec, **encoding)  # pyrefly: ignore[bad-argument-type]
  _require_ffmpeg()
  count = nworld * ncam
  if layout == "mosaic":
    tiling, paths = colour.Tiling.mosaic(count, h, w, cols), [Path(path)]
  else:
    tiling, paths = colour.Tiling(count, h, w), stream_paths(path, nworld, ncam)
  for p in paths:
    p.parent.mkdir(parents=True, exist_ok=True)
  return Recorder(paths, tiling, enc, wp.get_device(device), backend, depth, max(1, min(workers, tiling.frames)))
