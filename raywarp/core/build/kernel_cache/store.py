"""Content-addressed remote asset store (`benchmarks/run.py`, `tools/release/benchmark_scenes.py`).

Plain HTTPS (urllib) with optional `HF_TOKEN`, xz decompression, sha256 verification, atomic
rename, and rate-limit retry (429 / 503).
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import errno
import hashlib
import itertools
import json
import lzma
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import IO, Final, final


def bucket_url(bucket: str) -> str:
  """The download base URL of storage bucket `bucket` (OWNER/NAME)."""
  return f"https://huggingface.co/buckets/{bucket}/resolve"


# A directory's file list.
FILES: Final = "files.json"
# Parallel downloads of one batch, the seconds a request may stall, the attempts of a file.
WORKERS: Final = 16
TIMEOUT_S: Final = 30.0
PROBE_TIMEOUT_S: Final = 5.0
ATTEMPTS: Final = 4
_NON_TRANSIENT_ERRNOS: Final = frozenset({errno.ENETUNREACH, errno.ECONNREFUSED, errno.EHOSTUNREACH})
MAX_WAIT_S: Final = 120.0
CHUNK: Final = 1 << 20
_RATE_RESET: Final = re.compile(r"t=(\d+)")
_STAGE_SEQ: Final = itertools.count()


def _stage_path(dest: Path) -> Path:
  """An NFS-safe staging path beside `dest` (unique per process, thread, and call)."""
  return dest.with_name(f".{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}.{next(_STAGE_SEQ)}")


class FetchError(OSError):
  """A file could not be fetched: absent from the remote, unreachable, or not what its listing
  names (damaged)."""


class PinMismatch(ValueError):
  """A remote `files.json` is not the file its pin names: the remote changed under a release."""


@final
@dataclasses.dataclass(frozen=True, slots=True)
class Listing:
  """A directory's `files.json`: path -> (sha256, size) of every file, as stored locally."""

  files: dict[str, tuple[str, int]]

  @staticmethod
  def parse(data: bytes) -> Listing:
    """The listing of `files.json`'s bytes (ValueError, KeyError, TypeError: damaged)."""
    raw = json.loads(data)["files"]
    return Listing({str(path): (str(sha), int(size)) for path, (sha, size) in raw.items()})

  @staticmethod
  def under(root: Path) -> dict[str, Path]:
    """Every file under directory `root` by its path there (its own `files.json` excepted)."""
    return {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file() and p.name != FILES}

  @staticmethod
  def encode(files: Mapping[str, Path]) -> bytes:
    """The `files.json` bytes listing `files` (relative path -> local file)."""
    listed = {rel: [sha256_of(p), p.stat().st_size] for rel, p in sorted(files.items())}
    return json.dumps({"files": listed}, indent=0, sort_keys=True).encode()

  @staticmethod
  def of(root: Path) -> bytes:
    """The `files.json` bytes of every file under directory `root` (its own excepted)."""
    return Listing.encode(Listing.under(root))


def sha256_of(path: Path) -> str:
  """A file's sha256 (hex)."""
  digest = hashlib.sha256()
  with path.open("rb") as f:
    while block := f.read(CHUNK):
      digest.update(block)
  return digest.hexdigest()


def remote_name(path: str) -> str:
  """The remote file of store path `path` (xz-compressed unless it already is)."""
  return path if path.endswith(".xz") else f"{path}.xz"


def listing(local: Path, url: str, sha256: str | None) -> Listing:
  """The listing of remote directory `url` cached at `local / FILES` (re-downloads automatically
  if a stale or damaged local copy fails `sha256` verification or JSON parsing)."""
  path = local / FILES
  if path.is_file():
    try:
      data = path.read_bytes()
      if sha256 is None or hashlib.sha256(data).hexdigest() == sha256:
        return Listing.parse(data)
    except (OSError, ValueError, KeyError, TypeError):
      pass
    path.unlink(missing_ok=True)
  _download(f"{url}/{FILES}", path, None, compressed=False)  # a pin is checked below
  data = path.read_bytes()
  if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
    path.unlink(missing_ok=True)
    raise PinMismatch(f"{url}/{FILES} is not the pinned file list (sha256 {sha256})")
  try:
    return Listing.parse(data)
  except (ValueError, KeyError, TypeError) as e:
    path.unlink(missing_ok=True)
    raise FetchError(f"{path} is damaged ({e})") from e


def fetch(local: Path, url: str, files: Listing, paths: Iterable[str]) -> dict[str, str]:
  """Downloads listed `paths` that `local` lacks, `WORKERS` at a time; returns `{path: error}`."""
  todo = [p for p in dict.fromkeys(paths) if not (local / p).is_file()]
  if not todo:
    return {}
  failed: dict[str, str] = {}

  def one(path: str) -> None:
    if path not in files.files:
      failed[path] = "not in the remote file list"
      return
    sha, _ = files.files[path]
    try:
      _download(f"{url}/{remote_name(path)}", local / path, sha, compressed=not path.endswith(".xz"))
    except FetchError as e:
      failed[path] = str(e)

  with concurrent.futures.ThreadPoolExecutor(min(WORKERS, len(todo)), thread_name_prefix="rw_fetch") as pool:
    list(pool.map(one, todo))
  return failed


def _download(url: str, dest: Path, sha256: str | None, *, compressed: bool) -> None:
  """Downloads `url` into `dest` (decompressing if `compressed`), checks `sha256`, renames."""
  dest.parent.mkdir(parents=True, exist_ok=True)
  partial = _stage_path(dest)
  try:
    with partial.open("wb") as out:
      digest = _copy(url, out, compressed=compressed)
    if sha256 is not None and digest != sha256:
      raise FetchError(f"{url}: sha256 {digest}, expected {sha256}")
    os.replace(partial, dest)
  except FetchError:
    raise
  except OSError as e:
    raise FetchError(f"{url}: {e}") from e
  except lzma.LZMAError as e:
    raise FetchError(f"{url}: damaged ({e})") from e
  finally:
    partial.unlink(missing_ok=True)


def _copy(url: str, out: IO[bytes], *, compressed: bool) -> str:
  """Streams `url` into `out` (decompressed when `compressed`); returns sha256 hex digest."""
  digest = hashlib.sha256()
  decompressor = lzma.LZMADecompressor() if compressed else None
  with _open(url) as response:
    while block := response.read(CHUNK):
      data = decompressor.decompress(block) if decompressor is not None else block
      digest.update(data)
      out.write(data)
  if decompressor is not None and not decompressor.eof:
    raise FetchError(f"{url}: truncated")
  return digest.hexdigest()


def _is_non_transient(error: BaseException) -> bool:
  """Whether `error` indicates an offline, unresolvable, or refused host."""
  cause = error.reason if isinstance(error, urllib.error.URLError) else error
  if isinstance(cause, socket.gaierror):
    return True
  return isinstance(cause, OSError) and cause.errno in _NON_TRANSIENT_ERRNOS


def _open(url: str) -> IO[bytes]:
  """GETs `url`, retrying transient errors and rate limits (429 / 503)."""
  probe = url.endswith(f"/{FILES}")
  timeout = PROBE_TIMEOUT_S if probe else TIMEOUT_S
  request = urllib.request.Request(url, headers=_headers(url))
  error: Exception | None = None
  for attempt in range(ATTEMPTS):
    try:
      return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as e:
      if e.code not in (429, 500, 502, 503, 504):
        raise FetchError(f"{url}: HTTP {e.code}") from e
      error, wait = e, _wait(e, attempt)
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
      cause = e.reason if isinstance(e, urllib.error.URLError) else e
      if url.startswith("file:") or _is_non_transient(e) or (probe and isinstance(cause, TimeoutError)):
        raise FetchError(f"{url}: {cause}") from e
      error, wait = e, 2.0**attempt
    if attempt + 1 < ATTEMPTS:
      time.sleep(wait)
  raise FetchError(f"{url}: {error}")


def _wait(error: urllib.error.HTTPError, attempt: int) -> float:
  """Seconds to wait before retrying a rate-limited or failed request."""
  named = error.headers.get("Retry-After") or ""
  reset = _RATE_RESET.search(error.headers.get("RateLimit") or "")
  seconds = float(named) if named.isdigit() else float(reset.group(1)) if reset else 2.0**attempt
  return min(seconds + 0.5, MAX_WAIT_S)


def _headers(url: str) -> dict[str, str]:
  """Request headers (with `HF_TOKEN` for huggingface.co when set)."""
  headers = {"User-Agent": "raywarp asset store"}
  token = os.environ.get("HF_TOKEN")
  if token and urllib.parse.urlsplit(url).hostname == "huggingface.co":
    headers["Authorization"] = f"Bearer {token}"
  return headers
