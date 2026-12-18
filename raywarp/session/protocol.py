"""Fast binary-framed Unix-socket RPC protocol for the persistent rendering session daemon.

Wire format per message:
  * 4-byte unsigned big-endian `header_len` (`>I`)
  * 4-byte unsigned big-endian `n_blobs` (`>I`)
  * `header_len` bytes of compact UTF-8 JSON
  * `n_blobs` raw binary chunks, each preceded by an 8-byte unsigned big-endian byte length (`>Q`)

NumPy arrays travel as zero-copy raw C-contiguous bytes in the binary chunks, referenced by index
in the JSON header (`{"shape": [...], "dtype": "<f4", "blob": i}`).
"""

from __future__ import annotations

import json
import os
import socket
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import numpy as np

from raywarp.scene.model.types import Array

_HEAD_STRUCT: Final = struct.Struct(">II")
_LEN_STRUCT: Final = struct.Struct(">Q")
# Environment variable naming the active session daemon for transparent SDK acceleration.
ENV_SESSION: Final = "RAYWARP_SESSION"
# Strict wire-frame upper bounds (prevents OOM / DoS from corrupt or malicious peers).
MAX_HEADER_BYTES: Final = 16 << 20  # 16 MiB JSON header cap
MAX_BLOBS: Final = 1024  # maximum binary attachments per frame
MAX_BLOB_BYTES: Final = 1 << 30  # 1 GiB per binary attachment
MAX_FRAME_BYTES: Final = 2 << 30  # 2 GiB total frame payload
# Default per-socket I/O timeout [s] on daemon client connections (prevents stalled-client hangs).
DEFAULT_DAEMON_TIMEOUT: Final = 10.0


def socket_path(name: str = "default") -> Path:
  """Resolves the local Unix socket path for session `name`."""
  if "/" in name or name.endswith(".sock"):
    return Path(name).expanduser().resolve()
  xdg = os.environ.get("XDG_RUNTIME_DIR")
  if xdg and os.path.isdir(xdg) and os.access(xdg, os.W_OK):
    return Path(xdg) / f"raywarp-{name}.sock"
  return Path("/tmp") / f"raywarp-{os.getuid()}-{name}.sock"


def _recv_exact(sock: socket.socket, nbytes: int) -> bytearray:
  """Reads exactly `nbytes` from `sock` into a pre-allocated buffer (raises EOFError on close)."""
  buf = bytearray(nbytes)
  view = memoryview(buf)
  got = 0
  while got < nbytes:
    n = sock.recv_into(view[got:])
    if n == 0:
      raise EOFError("session daemon connection closed unexpectedly")
    got += n
  return buf


def send_frame(sock: socket.socket, header: Mapping[str, object], blobs: list[bytes | memoryview] | None = None) -> None:
  """Sends one JSON header + optional raw binary chunks over `sock` (coalesced for small frames)."""
  head_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
  chunks = blobs or []
  if len(head_bytes) > MAX_HEADER_BYTES:
    raise ValueError(f"session frame header length {len(head_bytes)} exceeds limit {MAX_HEADER_BYTES}")
  if len(chunks) > MAX_BLOBS:
    raise ValueError(f"session frame blob count {len(chunks)} exceeds limit {MAX_BLOBS}")
  parts: list[bytes | memoryview] = [_HEAD_STRUCT.pack(len(head_bytes), len(chunks)), head_bytes]
  payload_bytes = len(head_bytes)
  total = _HEAD_STRUCT.size + len(head_bytes)
  for chunk in chunks:
    mv = memoryview(chunk)
    if mv.nbytes > MAX_BLOB_BYTES:
      raise ValueError(f"session frame blob length {mv.nbytes} exceeds limit {MAX_BLOB_BYTES}")
    payload_bytes += mv.nbytes
    if payload_bytes > MAX_FRAME_BYTES:
      raise ValueError(f"session frame total size {payload_bytes} exceeds limit {MAX_FRAME_BYTES}")
    parts.append(_LEN_STRUCT.pack(mv.nbytes))
    parts.append(mv)
    total += _LEN_STRUCT.size + mv.nbytes
  if total <= 1_048_576:
    sock.sendall(b"".join(parts))
    return
  for part in parts:
    sock.sendall(part)


def recv_frame(
  sock: socket.socket,
  *,
  max_header_bytes: int = MAX_HEADER_BYTES,
  max_blobs: int = MAX_BLOBS,
  max_blob_bytes: int = MAX_BLOB_BYTES,
  max_frame_bytes: int = MAX_FRAME_BYTES,
) -> tuple[dict[str, object], list[bytearray]]:
  """Receives one JSON header + raw binary chunks from `sock` with strict size bounds."""
  head_len, n_blobs = _HEAD_STRUCT.unpack(_recv_exact(sock, _HEAD_STRUCT.size))
  if head_len == 0 or head_len > max_header_bytes:
    raise ValueError(f"session frame header length {head_len} out of bounds (1..{max_header_bytes})")
  if n_blobs > max_blobs:
    raise ValueError(f"session frame blob count {n_blobs} exceeds limit {max_blobs}")
  total_bytes = head_len
  if total_bytes > max_frame_bytes:
    raise ValueError(f"session frame total size {total_bytes} exceeds limit {max_frame_bytes}")
  header = json.loads(_recv_exact(sock, head_len).decode("utf-8"))
  if not isinstance(header, dict):
    raise ValueError("malformed session frame: expected JSON object header")
  blobs: list[bytearray] = []
  for _ in range(n_blobs):
    (blob_len,) = _LEN_STRUCT.unpack(_recv_exact(sock, _LEN_STRUCT.size))
    if blob_len > max_blob_bytes:
      raise ValueError(f"session frame blob length {blob_len} exceeds limit {max_blob_bytes}")
    total_bytes += blob_len
    if total_bytes > max_frame_bytes:
      raise ValueError(f"session frame total size {total_bytes} exceeds limit {max_frame_bytes}")
    blobs.append(_recv_exact(sock, blob_len))
  return header, blobs


def pack_array(arr: Array, blobs: list[bytes | memoryview]) -> dict[str, object]:
  """Appends `arr`'s C-contiguous bytes to `blobs` and returns its JSON descriptor."""
  c = np.ascontiguousarray(arr)
  idx = len(blobs)
  blobs.append(memoryview(c).cast("B") if c.nbytes else b"")
  return {"shape": list(c.shape), "dtype": c.dtype.str, "blob": idx}


def unpack_array(desc: object, blobs: list[bytearray]) -> Array:
  """Reconstructs a NumPy array from a JSON descriptor and received `blobs`."""
  if not isinstance(desc, dict):
    raise ValueError(f"invalid array descriptor: {desc!r}")
  idx = int(desc["blob"])
  shape = tuple(int(s) for s in desc["shape"])
  dtype = np.dtype(str(desc["dtype"]))
  return np.frombuffer(blobs[idx], dtype=dtype).reshape(shape).copy()


def pack_array_dict(arrays: Mapping[str, Array], blobs: list[bytes | memoryview]) -> dict[str, dict[str, object]]:
  """Packs a dictionary of named NumPy arrays into descriptors + binary attachments."""
  return {k: pack_array(v, blobs) for k, v in arrays.items()}


def unpack_array_dict(descs: object, blobs: list[bytearray]) -> dict[str, Array]:
  """Unpacks a dictionary of named NumPy arrays from descriptors + binary attachments."""
  if not isinstance(descs, dict):
    raise ValueError("expected dict of array descriptors")
  return {str(k): unpack_array(v, blobs) for k, v in descs.items()}
