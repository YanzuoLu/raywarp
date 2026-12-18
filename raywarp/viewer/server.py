"""The viewer's HTTP server (standard library only): the page, a JSON API and the frame stream.

Frames are pushed over one WebSocket per page (`/api/stream`, `stream.py`): the page sends its
camera, the server renders the newest one and sends the JPEG, within a credit window of frames
not yet acknowledged; status messages tell what a busy render thread waits for (a scene load, a
kernel compile, an OptiX module creation). Commands (`/api/command`) and frames run on one render
thread, in arrival order: a command lands between two frames. Everything is plain HTTP on one
port: an SSH port forward carries it.

Routes: GET `/` (the page) and its static files; GET `/api/state`; GET `/api/events?since=N` (the
compile events after event N); GET `/api/stream` (the WebSocket); POST `/api/command` {type, ...}.
The API requires the session token (`Authorization: Bearer`, `X-Raywarp-Token`, `X-Viewer-Token`,
an `HttpOnly` session cookie set on first header exchange, or `Sec-WebSocket-Protocol` on the
WebSocket upgrade) unless the server was started without one, and rejects cross-origin requests.
"""

from __future__ import annotations

import concurrent.futures
import http.cookies
import http.server
import json
import secrets
import socket
import socketserver
import threading
import time
import typing
import urllib.parse
from collections.abc import Callable
from importlib import resources
from typing import Final

from raywarp.viewer import websocket
from raywarp.viewer.session import Session
from raywarp.viewer.stream import Stream
from raywarp.viewer.watch import WATCH

# Static files served, name -> content type (the page has no build step).
STATIC: Final = {
  "index.html": "text/html; charset=utf-8",
  "app.js": "text/javascript; charset=utf-8",
  "style.css": "text/css; charset=utf-8",
}
# Largest request body accepted [bytes] (a settings patch or a camera).
MAX_BODY: Final = 1 << 20
# Maximum concurrent client connections accepted by `ViewerServer`.
MAX_CONNECTIONS: Final = 64
# Socket read timeout for HTTP requests [s].
REQUEST_TIMEOUT_S: Final = 30.0
TOKEN_HEADER: Final = "X-Viewer-Token"
RAYWARP_TOKEN_HEADER: Final = "X-Raywarp-Token"
TOKEN_COOKIE: Final = "rw_viewer_token"
WS_PROTOCOL: Final = "raywarp"
WS_TOKEN_PREFIX: Final = "raywarp-token."
_TOO_BUSY: Final = b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"


class RenderThread:
  """Runs the session's work on one thread, in arrival order (one CUDA context, one renderer), and
  tells what it is busy with (`busy`, from any thread)."""

  def __init__(self, session: Session) -> None:
    """Starts the thread."""
    self.session = session
    self._pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="rw_viewer_render")
    self._lock = threading.Lock()
    self._busy: tuple[str, float] | None = None
    self._closed = False

  def submit[T](self, work: Callable[[Session], T], what: str) -> concurrent.futures.Future[T]:
    """Queues `work(session)` (`what`: what `busy` calls it); its future."""

    def run(session: Session) -> T:
      """`work`, noted as the thread's business while it runs."""
      with self._lock:
        self._busy = (what, time.monotonic())
      try:
        return work(session)
      finally:
        with self._lock:
          self._busy = None

    with self._lock:
      if self._closed:
        raise RuntimeError("viewer render thread is closed")
      return self._pool.submit(run, self.session)

  def run[T](self, work: Callable[[Session], T], what: str) -> T:
    """`work(session)` on the render thread (waits; re-raises its exception)."""
    return self.submit(work, what).result()

  def busy(self) -> tuple[str, float] | None:
    """(what the thread runs, for how many seconds), None when idle."""
    with self._lock:
      busy = self._busy
    return None if busy is None else (busy[0], time.monotonic() - busy[1])

  def close(self) -> None:
    """Releases the renderer and stops the thread (idempotent)."""
    with self._lock:
      if self._closed:
        return
      self._closed = True
      future = self._pool.submit(Session.close, self.session)
    try:
      future.result()
    finally:
      self._pool.shutdown(wait=True)


def _static(name: str) -> bytes:
  """The packaged static file `name`."""
  return resources.files("raywarp.viewer").joinpath("static", name).read_bytes()


def _events(since: int) -> list[dict[str, object]]:
  """The compile events after event `since`, as JSON objects."""
  return [e.json() for e in WATCH.since(since)]


def _same_host(origin_netloc: str, host_header: str, scheme: str) -> bool:
  """Whether `origin_netloc` and `host_header` match in host and effective port."""
  default_port = 443 if scheme == "https" else 80
  try:
    a = urllib.parse.urlsplit(f"{scheme}://{origin_netloc}")
    b = urllib.parse.urlsplit(f"{scheme}://{host_header}")
    if a.username is not None or a.password is not None or b.username is not None or b.password is not None:
      return False
    return (a.hostname or "").lower() == (b.hostname or "").lower() and (a.port or default_port) == (b.port or default_port)
  except ValueError:
    return False


class Handler(http.server.BaseHTTPRequestHandler):
  """One request (the server's `render` and `token` attributes)."""

  protocol_version = "HTTP/1.1"
  _auth_set_cookie: str | None = None
  _ws_protocol: str | None = None

  def _viewer(self) -> ViewerServer:
    """The server (a `ViewerServer`)."""
    if not isinstance(self.server, ViewerServer):
      raise TypeError("Handler serves a ViewerServer")
    return self.server

  @typing.override
  def setup(self) -> None:
    """Applies the HTTP socket timeout after initializing request streams."""
    super().setup()
    self.connection.settimeout(self._viewer().request_timeout)

  def log_message(self, format: str, *args: object) -> None:  # the base class's signature
    """Quiet: the frames would flood the terminal (errors go to the browser)."""

  def _send(self, status: int, body: bytes, content_type: str, headers: dict[str, str] | None = None) -> None:
    """One complete response. An error closes the connection: its request body may be unread."""
    self.send_response(status)
    self.send_header("Content-Type", content_type)
    if status != 204:  # a 204 has no body and no Content-Length (RFC 9110 8.6)
      self.send_header("Content-Length", str(len(body)))
    if status >= 400:
      self.send_header("Connection", "close")
      self.close_connection = True
    self.send_header("Cache-Control", "no-store")
    if status < 400 and self._auth_set_cookie:
      self.send_header("Set-Cookie", self._auth_set_cookie)
      self._auth_set_cookie = None
    for k, v in (headers or {}).items():
      self.send_header(k, v)
    self.end_headers()
    self.wfile.write(body)

  def _json(self, status: int, value: object) -> None:
    """A JSON response."""
    self._send(status, json.dumps(value).encode(), "application/json")

  def _origin_allowed(self) -> bool:
    """Rejects cross-origin browser requests; allows missing `Origin` or same-origin `Host`."""
    origin = self.headers.get("Origin")
    if origin is None:
      return True
    parsed = urllib.parse.urlsplit(origin)
    host = (self.headers.get("Host") or "").strip()
    if (
      parsed.scheme not in ("http", "https")
      or not parsed.netloc
      or parsed.path
      or parsed.query
      or parsed.fragment
      or not host
      or not _same_host(parsed.netloc, host, parsed.scheme)
    ):
      self._json(403, {"error": "cross-origin request rejected"})
      return False
    return True

  def _header_token(self) -> str:
    """The token from `Authorization: Bearer`, `X-Raywarp-Token` or `X-Viewer-Token`."""
    auth = (self.headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
      return auth[7:].strip()
    return (self.headers.get(RAYWARP_TOKEN_HEADER) or self.headers.get(TOKEN_HEADER) or "").strip()

  def _cookie_token(self) -> str:
    """The token from the `HttpOnly` session cookie, if present."""
    raw = self.headers.get("Cookie")
    if not raw:
      return ""
    jar: http.cookies.SimpleCookie = http.cookies.SimpleCookie()
    try:
      jar.load(raw)
    except http.cookies.CookieError:
      return ""
    morsel = jar.get(TOKEN_COOKIE)
    return morsel.value if morsel is not None else ""

  def _ws_protocol_token(self) -> tuple[str, str | None]:
    """(token, safe protocol to echo) extracted from `Sec-WebSocket-Protocol`.
    Never echoes a `raywarp-token.<SECRET>` subprotocol back to the client."""
    raw = self.headers.get("Sec-WebSocket-Protocol") or ""
    offered = [part.strip() for part in raw.split(",") if part.strip()]
    selected = WS_PROTOCOL if WS_PROTOCOL in offered else None
    for proto in offered:
      if proto.startswith(WS_TOKEN_PREFIX):
        return proto[len(WS_TOKEN_PREFIX) :], selected
    return "", selected

  def _authorized(self, *, websocket_upgrade: bool = False) -> bool:
    """Whether the request carries the session token via header, `HttpOnly` cookie or WebSocket
    subprotocol."""
    self._auth_set_cookie = None
    self._ws_protocol = None
    token = self._viewer().token
    if not token:
      if websocket_upgrade:
        _, self._ws_protocol = self._ws_protocol_token()
      return True
    expected = token.encode()
    header_tok = self._header_token()
    if header_tok and secrets.compare_digest(header_tok.encode(), expected):
      if websocket_upgrade:
        _, self._ws_protocol = self._ws_protocol_token()
      else:
        self._auth_set_cookie = f"{TOKEN_COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/api"
      return True
    cookie_tok = self._cookie_token()
    if cookie_tok and secrets.compare_digest(cookie_tok.encode(), expected):
      if websocket_upgrade:
        _, self._ws_protocol = self._ws_protocol_token()
      return True
    if websocket_upgrade:
      ws_tok, ws_proto = self._ws_protocol_token()
      if ws_tok and secrets.compare_digest(ws_tok.encode(), expected):
        self._ws_protocol = ws_proto
        return True
    self._json(403, {"error": "missing or wrong viewer token: open the URL the server printed"})
    return False

  def _body(self) -> object:
    """The request's JSON body.

    Raises:
      ValueError: for a missing, oversized or malformed body.
    """
    length = int(self.headers.get("Content-Length") or 0)
    if not 0 < length <= MAX_BODY:
      raise ValueError(f"a JSON body of 1 to {MAX_BODY} bytes is required")
    return json.loads(self.rfile.read(length))

  def do_GET(self) -> None:  # the base class's dispatch name
    """The page, its files, the state and the events."""
    self._auth_set_cookie = None
    self._ws_protocol = None
    url = urllib.parse.urlsplit(self.path)
    name = "index.html" if url.path == "/" else url.path.lstrip("/")
    if name in STATIC:
      self._send(200, _static(name), STATIC[name])
      return
    if name == "favicon.ico":
      self._send(204, b"", "image/x-icon")
      return
    if not url.path.startswith("/api/"):
      self._json(404, {"error": f"no such page {url.path!r}"})
      return
    if not self._origin_allowed():
      return
    is_stream = url.path == "/api/stream"
    if not self._authorized(websocket_upgrade=is_stream):
      return
    if is_stream:
      self._stream()
    elif url.path == "/api/state":
      self._reply(lambda s: s.state(), "state")
    elif url.path == "/api/events":
      query = urllib.parse.parse_qs(url.query)
      try:
        since = int(query.get("since", ["0"])[0])
      except ValueError:
        self._json(400, {"error": "since must be an integer"})
        return
      self._json(200, {"events": _events(since), "compiles": WATCH.counts()})
    else:
      self._json(404, {"error": f"no such endpoint {url.path!r}"})

  def do_POST(self) -> None:  # the base class's dispatch name
    """A command."""
    self._auth_set_cookie = None
    self._ws_protocol = None
    path = urllib.parse.urlsplit(self.path).path
    if not self._origin_allowed():
      return
    if not self._authorized():
      return
    try:
      body = self._body()
    except ValueError as e:
      self._json(400, {"error": str(e)})
      return
    if path == "/api/command":
      what = body.get("type") if isinstance(body, dict) else None
      self._reply(lambda s: s.command(body), str(what))
    else:
      self._json(404, {"error": f"no such endpoint {path!r}"})

  def _reply(self, work: Callable[[Session], dict[str, object]], what: str) -> None:
    """`work`'s JSON on the render thread (`what`: its name); a ValueError is the user's error
    (400), anything else a server error (500) that leaves the server running."""
    try:
      self._json(200, self._viewer().render.run(work, what))
    except ValueError as e:
      self._json(400, {"error": str(e)})
    except Exception as e:  # noqa: BLE001  # reported to the browser, the server keeps serving
      self._json(500, {"error": f"{type(e).__name__}: {e}"})

  def _stream(self) -> None:
    """The WebSocket handshake, then the frame stream (`stream.Stream`) until the page closes."""
    key = self.headers.get("Sec-WebSocket-Key", "")
    if self.headers.get("Upgrade", "").lower() != "websocket" or not key:
      self._json(400, {"error": "/api/stream is a WebSocket"})
      return
    self.send_response(101)
    self.send_header("Upgrade", "websocket")
    self.send_header("Connection", "Upgrade")
    self.send_header("Sec-WebSocket-Accept", websocket.accept_key(key))
    if self._ws_protocol and not self._ws_protocol.startswith(WS_TOKEN_PREFIX):
      self.send_header("Sec-WebSocket-Protocol", self._ws_protocol)
    self.end_headers()
    self.wfile.flush()
    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # acks and small frames go at once
    # Blocking WS reads avoid poisoning SocketIO on idle timeouts; `close_handlers` wakes on stop.
    self.connection.settimeout(None)
    viewer = self._viewer()
    Stream(self.rfile, self.wfile, viewer.render, viewer.stopping, sock=self.connection).run()
    self.close_connection = True


class ViewerServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
  """The HTTP server: a bounded pool of handler threads, the device work on `render`'s single
  thread."""

  daemon_threads = True
  allow_reuse_address = True

  def __init__(
    self,
    address: tuple[str, int],
    render: RenderThread,
    token: str,
    *,
    max_connections: int = MAX_CONNECTIONS,
    request_timeout: float = REQUEST_TIMEOUT_S,
  ) -> None:
    """Binds `address` (port 0: any free port; selects AF_INET6 for IPv6 hosts)."""
    if ":" in address[0]:
      self.address_family = socket.AF_INET6
    super().__init__(address, Handler)
    self.render = render
    self.token = token
    self.request_timeout = request_timeout
    self.stopping = threading.Event()  # ends the streams
    self._conn_slots = threading.BoundedSemaphore(max(1, max_connections))
    self._active_lock = threading.Lock()
    self._active_cond = threading.Condition(self._active_lock)
    self._active_count = 0
    self._active_sockets: set[socket.socket] = set()

  @typing.override
  def process_request(self, request: socket.socket | tuple[bytes, socket.socket], client_address: object) -> None:
    """Spawns a handler thread up to `max_connections`; rejects excess connections immediately."""
    if not self._conn_slots.acquire(blocking=False):
      if isinstance(request, socket.socket):
        try:
          request.setblocking(False)
          request.send(_TOO_BUSY)
        except OSError:
          pass
      self.shutdown_request(request)
      return
    sock = request if isinstance(request, socket.socket) else None
    with self._active_lock:
      if self.stopping.is_set():
        self._conn_slots.release()
        self.shutdown_request(request)
        return
      self._active_count += 1
      if sock is not None:
        self._active_sockets.add(sock)
    try:
      super().process_request(request, client_address)
    except BaseException:
      with self._active_lock:
        if sock is not None:
          self._active_sockets.discard(sock)
        self._active_count -= 1
        self._active_cond.notify_all()
      self._conn_slots.release()
      raise

  @typing.override
  def process_request_thread(self, request: socket.socket | tuple[bytes, socket.socket], client_address: object) -> None:
    """Runs the handler thread and unregisters its active socket and slot on exit."""
    sock = request if isinstance(request, socket.socket) else None
    try:
      super().process_request_thread(request, client_address)
    finally:
      with self._active_lock:
        if sock is not None:
          self._active_sockets.discard(sock)
        self._active_count -= 1
        self._active_cond.notify_all()
      self._conn_slots.release()

  def close_handlers(self, timeout: float = 5.0) -> None:
    """Signals streams to stop, wakes blocked client sockets, and waits for handler threads."""
    self.stopping.set()
    with self._active_lock:
      sockets = list(self._active_sockets)
    for sock in sockets:
      try:
        sock.shutdown(socket.SHUT_RDWR)
      except OSError:
        pass
    deadline = time.monotonic() + timeout
    with self._active_cond:
      while self._active_count > 0:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
          break
        self._active_cond.wait(remaining)

  @typing.override
  def server_close(self) -> None:
    """Stops active handlers before closing the socket so `render.close()` is race-free."""
    self.close_handlers()
    super().server_close()


def serve(server: ViewerServer, stop: threading.Event | None = None) -> None:
  """Serves until `stop` is set or the process is interrupted, then releases the renderer."""
  thread = threading.Thread(target=server.serve_forever, name="rw_viewer_http", daemon=True)
  thread.start()
  try:
    (stop or threading.Event()).wait()
  except KeyboardInterrupt:
    pass
  finally:
    server.stopping.set()
    server.shutdown()
    server.server_close()
    server.render.close()
