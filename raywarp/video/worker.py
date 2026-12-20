"""An encoder process of `Recorder` (launched directly by file path to avoid importing `raywarp`).

Encoding runs in its own processes so that it never holds the render process's GIL: an NVENC
`Encode` call or a 64-session loop in a thread of the render process slowed a host-bound render
loop by 10-20 % (RTX PRO 6000, showcase room). The process maps the recorder's NV12 ring and
its "ready" events through CUDA IPC (a CPU-device ring: a memory-mapped file opened directly with
NumPy, without importing Warp) and encodes the output frames it owns.

Its messages: `raywarp/video/protocol.py`.
"""

from __future__ import annotations

import importlib
import os
import signal
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
  import warp as wp

  from raywarp.video import encoders, protocol
  from raywarp.video.encoders import Encoder, Ring
  from raywarp.video.protocol import Job
elif __package__:
  from raywarp.video import encoders, protocol
else:
  _HERE = str(Path(__file__).resolve().parent)
  if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
  encoders = importlib.import_module("encoders")
  protocol = importlib.import_module("protocol")


def _on_sigterm(signum: int, _frame: object) -> None:
  """Converts SIGTERM into SystemExit so `serve()`'s `finally` aborts child ffmpeg processes."""
  raise SystemExit(128 + signum)


def _set_pdeathsig() -> None:
  """Asks Linux to deliver SIGTERM if the parent process dies (best-effort), closing the race
  where the parent already exited before `prctl` ran."""
  if sys.platform != "linux":
    return
  try:
    import ctypes  # noqa: PLC0415

    ppid = os.getppid()
    ctypes.CDLL("libc.so.6").prctl(1, int(signal.SIGTERM))  # PR_SET_PDEATHSIG = 1
    if os.getppid() != ppid:
      os.kill(os.getpid(), signal.SIGTERM)
  except (OSError, AttributeError):
    pass


def open_ring(job: Job) -> Ring | np.ndarray:
  """The recorder's ring in this process (`np.memmap` on CPU without importing Warp)."""
  if isinstance(job.ring, str):
    return np.memmap(job.ring, np.uint8, "r+", shape=job.shape)
  import warp as wp  # noqa: PLC0415

  ring = wp.from_ipc_handle(job.ring, wp.uint8, job.shape, device=job.device)
  if not ring.ptr:
    raise RuntimeError("could not open the recorder's ring (CUDA IPC)")
  return ring


def make_encoder(job: Job, ring: Ring | np.ndarray) -> Encoder:
  """The job's back end."""
  if job.backend == "nvenc":
    if isinstance(ring, np.ndarray):
      raise RuntimeError("NVENC backend requires a CUDA IPC device ring")
    return encoders.NvencEncoder(ring, job.frames, job.paths, job.enc)
  return encoders.X264Encoder(ring, job.frames, job.paths, job.enc, job.threads)


def serve(job: Job, fd_in: int, fd_out: int) -> None:
  """Opens the ring and the encoder, then encodes each slot read from `fd_in` until FINISH."""
  ring = open_ring(job)
  events: list[wp.Event] = []
  if job.events:
    import warp as wp  # noqa: PLC0415

    events = [wp.event_from_ipc_handle(h, device=job.device) for h in job.events]
  encoder = make_encoder(job, ring)
  closed = False
  try:
    protocol.send_int(fd_out, protocol.READY)
    while (slot := protocol.read_int(fd_in)) != protocol.FINISH:
      encoder.encode(slot, events[slot] if events else None)
      protocol.send_int(fd_out, slot)
    encoder.close()
    closed = True
    protocol.send_int(fd_out, protocol.DONE)
  finally:
    if not closed:
      encoder.abort()
    if isinstance(ring, np.memmap):
      mm = getattr(ring, "_mmap", None)
      if mm is not None:
        mm.close()


def main() -> None:
  """Reads the job and serves it; any failure is reported on stdout and ends the process."""
  signal.signal(signal.SIGTERM, _on_sigterm)
  _set_pdeathsig()
  fd_in, fd_out = sys.stdin.fileno(), sys.stdout.fileno()
  if sys.platform == "win32":
    import msvcrt  # noqa: PLC0415

    binary = getattr(os, "O_BINARY", 0)
    msvcrt.setmode(fd_in, binary)
    msvcrt.setmode(fd_out, binary)
  sys.stdout = sys.stderr  # prints go to stderr: stdout is the reply channel
  try:
    job = protocol.decode_job(protocol.read_exact(fd_in, protocol.read_int(fd_in)))
    if isinstance(job.ring, str):
      serve(job, fd_in, fd_out)
    else:
      import warp as wp  # noqa: PLC0415

      with wp.ScopedDevice(job.device):
        serve(job, fd_in, fd_out)
  except SystemExit:
    raise
  except BaseException:  # noqa: BLE001  (reported to the recorder, which raises it)
    protocol.send_error(fd_out, traceback.format_exc())


if __name__ == "__main__":
  main()
