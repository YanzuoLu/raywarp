"""The WebSocket protocol (RFC 6455), as much as the viewer's stream needs, on the standard library:
the opening handshake's accept key and the message framing of both ends (a client masks what it
sends, a server does not). Messages are text (JSON) or binary; a fragmented message is joined;
ping is answered by the reader's caller (`PING` -> `PONG`); no extension is negotiated.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import struct
from collections.abc import Callable
from typing import BinaryIO, Final

import numpy as np

# The handshake's GUID (RFC 6455 section 1.3).
_GUID: Final = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
# Opcodes (section 5.2).
CONTINUATION: Final = 0x0
TEXT: Final = 0x1
BINARY: Final = 0x2
CLOSE: Final = 0x8
PING: Final = 0x9
PONG: Final = 0xA
# Valid RFC 6455 opcodes (reserved 0x3-0x7 and 0xB-0xF are rejected).
_OPCODES: Final = frozenset({CONTINUATION, TEXT, BINARY, CLOSE, PING, PONG})
# Control frames cannot exceed 125 bytes (RFC 6455 section 5.5).
_MAX_CONTROL: Final = 125
# A byte stream of a connection: a socket file (`socket.makefile`, an HTTP handler's rfile / wfile).
type ByteStream = BinaryIO | io.BufferedIOBase
# Largest server -> client message read [bytes] (JPEG frames).
MAX_MESSAGE: Final = 64 << 20
# Largest client -> server message accepted [bytes] (small JSON control messages).
MAX_CLIENT_MESSAGE: Final = 64 << 10
# Largest number of fragments accepted for one message (prevents 0-byte fragment DoS).
MAX_FRAGMENTS: Final = 1024


class ClosedError(ConnectionError):
  """The peer closed the connection (a close message, or the socket's end)."""


def accept_key(key: str) -> str:
  """The `Sec-WebSocket-Accept` value answering the client's `Sec-WebSocket-Key` `key`."""
  return base64.b64encode(hashlib.sha1(key.encode() + _GUID).digest()).decode()


def new_key() -> str:
  """A client's random `Sec-WebSocket-Key`."""
  return base64.b64encode(os.urandom(16)).decode()


def _exactly(stream: ByteStream, n: int, *, allow_initial_timeout: bool = False) -> bytes:
  """`n` bytes of `stream`, buffered or not (ClosedError at its end)."""
  data = bytearray()
  while len(data) < n:
    try:
      more = stream.read(n - len(data))
    except TimeoutError:
      if allow_initial_timeout and not data:
        raise
      raise ClosedError("timed out reading WebSocket frame") from None
    if not more:
      raise ClosedError("the connection ended")
    data += more
  return bytes(data)


def _unmask(payload: bytes, mask: bytes) -> bytes:
  """`payload` XOR the repeated 4-byte `mask`."""
  if not payload:
    return payload
  n = len(payload)
  full = n - (n % 4)
  out = bytearray(n)
  if full:
    data = np.frombuffer(payload, dtype=np.uint8, count=full).reshape(-1, 4)
    key = np.frombuffer(mask, dtype=np.uint8, count=4)
    out[:full] = (data ^ key).tobytes()
  for i in range(full, n):
    out[i] = payload[i] ^ mask[i - full]
  return bytes(out)


def _frame(
  stream: ByteStream,
  *,
  max_message: int = MAX_MESSAGE,
  require_masked: bool = False,
  allow_initial_timeout: bool = False,
) -> tuple[bool, int, bytes]:
  """One frame of `stream`: (final, opcode, unmasked payload).

  Raises:
    ClosedError: at the stream's end.
    TimeoutError: when `allow_initial_timeout` is set and the stream times out before the frame.
    ValueError: for a frame over `max_message`, with reserved bits, or violating RFC 6455 framing.
  """
  head = _exactly(stream, 2, allow_initial_timeout=allow_initial_timeout)
  if head[0] & 0x70:
    raise ValueError("a WebSocket frame with reserved bits (no extension was negotiated)")
  final, opcode = bool(head[0] & 0x80), head[0] & 0x0F
  if opcode not in _OPCODES:
    raise ValueError(f"reserved WebSocket opcode 0x{opcode:x}")
  masked = bool(head[1] & 0x80)
  if require_masked and not masked:
    raise ValueError("unmasked client WebSocket frame")
  length = head[1] & 0x7F
  if length == 126:
    length = struct.unpack(">H", _exactly(stream, 2))[0]
  elif length == 127:
    length = struct.unpack(">Q", _exactly(stream, 8))[0]
  if opcode >= CLOSE:
    if not final:
      raise ValueError("fragmented WebSocket control frame")
    if length > _MAX_CONTROL:
      raise ValueError(f"a WebSocket control frame of {length} bytes (at most {_MAX_CONTROL})")
  if length > max_message:
    raise ValueError(f"a WebSocket frame of {length} bytes (at most {max_message})")
  mask = _exactly(stream, 4) if masked else b""
  payload = _exactly(stream, length)
  return final, opcode, _unmask(payload, mask) if mask else payload


def read(
  stream: ByteStream,
  *,
  max_message: int = MAX_MESSAGE,
  max_fragments: int = MAX_FRAGMENTS,
  require_masked: bool = False,
  on_control: Callable[[int, bytes], None] | None = None,
) -> tuple[int, bytes]:
  """The next message of `stream`: (opcode, payload); fragments joined, control frames (close,
  ping, pong) handled cleanly even inside fragmented messages (RFC 6455 section 5.4).

  Raises:
    ClosedError: at the stream's end.
    TimeoutError: when `stream` times out before the next message begins.
    ValueError: for a malformed, reserved-opcode or oversized message.
  """
  final, opcode, payload = _frame(
    stream, max_message=max_message, require_masked=require_masked, allow_initial_timeout=True
  )
  if opcode == CONTINUATION:
    raise ValueError("unexpected WebSocket continuation frame")
  if opcode >= CLOSE or final:
    return opcode, payload
  parts = [payload]
  total = len(payload)
  controls = 0
  while not final:
    frame_final, more, payload = _frame(stream, max_message=max_message, require_masked=require_masked)
    if more >= CLOSE:
      if more == CLOSE:
        return CLOSE, payload
      controls += 1
      if controls > max_fragments:
        raise ValueError(f"too many interleaved WebSocket control frames (at most {max_fragments})")
      if on_control is not None:
        on_control(more, payload)
      continue
    if more != CONTINUATION:
      raise ValueError("a new data message inside a fragmented WebSocket message")
    if len(parts) >= max_fragments:
      raise ValueError(f"a WebSocket message with more than {max_fragments} fragments")
    total += len(payload)
    if total > max_message:
      raise ValueError(f"a WebSocket message over {max_message} bytes")
    parts.append(payload)
    final = frame_final
  return opcode, b"".join(parts)


def write(stream: ByteStream, opcode: int, payload: bytes, *, masked: bool) -> None:
  """Writes one unfragmented message to `stream` and flushes (`masked`: a client's)."""
  n = len(payload)
  head = bytes([0x80 | opcode])
  bit = 0x80 if masked else 0
  if n < 126:
    head += bytes([bit | n])
  elif n < 1 << 16:
    head += bytes([bit | 126]) + struct.pack(">H", n)
  else:
    head += bytes([bit | 127]) + struct.pack(">Q", n)
  if masked:
    mask = os.urandom(4)
    head, payload = head + mask, _unmask(payload, mask)
  stream.write(head + payload)
  stream.flush()
