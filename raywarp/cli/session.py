"""`raywarp session`: manage a persistent headless rendering daemon on a local Unix socket.

  raywarp session start [--name default] [--device cuda:0|cpu] [--spare-lights 8] [--foreground]
  raywarp session status [--name default] [--json]
  raywarp session stop [--name default]

Once started, run normal Raywarp Python scripts with `RAYWARP_SESSION=<name>` (or connect via
`raywarp.session.connect(<name>)`): the daemon keeps Warp / OptiX warm and caches objects,
meshes, and textures across iterative edits.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from typing import Final

from raywarp.cli.common import Sub

_READY_TIMEOUT_S: Final = 30.0
_STOP_TIMEOUT_S: Final = 10.0


def register(sub: Sub) -> None:
  """Adds `session` (`start`, `status`, `stop`)."""
  p = sub.add_parser(
    "session",
    help="start, inspect, or stop a persistent headless rendering daemon",
    description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  actions = p.add_subparsers(dest="action", required=True, metavar="ACTION")

  start_p = actions.add_parser("start", help="start a persistent headless session daemon")
  start_p.add_argument("--name", default="default", help="session name or socket path (default: default)")
  start_p.add_argument("--device", default="cuda:0", help="Warp device: cuda:0, cuda:N, or cpu (default: cuda:0)")
  start_p.add_argument(
    "--spare-lights",
    type=int,
    default=8,
    help="disabled spare light slots pre-allocated for zero-rebuild light additions (default: 8)",
  )
  start_p.add_argument("--foreground", action="store_true", help="run the daemon in the foreground instead of detaching")
  start_p.set_defaults(run=_run_start)

  status_p = actions.add_parser("status", help="check whether a session daemon is running")
  status_p.add_argument("--name", default="default", help="session name or socket path (default: default)")
  status_p.add_argument("--json", action="store_true", help="print status as JSON")
  status_p.set_defaults(run=_run_status)

  stop_p = actions.add_parser("stop", help="stop a running session daemon")
  stop_p.add_argument("--name", default="default", help="session name or socket path (default: default)")
  stop_p.set_defaults(run=_run_stop)


def _ping(name: str) -> dict[str, object] | None:
  """Returns daemon status if reachable, else None."""
  from raywarp.session.client import SessionClient  # noqa: PLC0415

  try:
    with SessionClient(name, timeout=2.0) as client:
      return client.status()
  except (ConnectionError, OSError, EOFError, RuntimeError):
    return None


def _run_start(args: argparse.Namespace) -> int:
  """Starts the daemon (detached by default, or in the foreground with `--foreground`)."""
  from raywarp.session.protocol import socket_path  # noqa: PLC0415

  if args.spare_lights < 0:
    raise SystemExit("--spare-lights must be >= 0")

  sock = socket_path(args.name)
  if args.foreground:
    from raywarp.session.daemon import run_daemon  # noqa: PLC0415

    return run_daemon(name=args.name, device=args.device, spare_lights=args.spare_lights)

  existing = _ping(args.name)
  if existing is not None:
    print(f"session {args.name!r} already running (pid={existing['pid']}, device={existing['device']}, socket={sock})")
    return 0

  cmd = [
    sys.executable,
    "-m",
    "raywarp.cli",
    "session",
    "start",
    "--foreground",
    "--name",
    args.name,
    "--device",
    args.device,
    "--spare-lights",
    str(args.spare_lights),
  ]
  log_path = sock.with_suffix(".log")
  log_path.parent.mkdir(parents=True, exist_ok=True)
  with log_path.open("wb") as log_fp:
    proc = subprocess.Popen(
      cmd,
      stdin=subprocess.DEVNULL,
      stdout=subprocess.DEVNULL,
      stderr=log_fp,
      start_new_session=True,
    )
  deadline = time.monotonic() + _READY_TIMEOUT_S
  while time.monotonic() < deadline:
    info = _ping(args.name)
    if info is not None:
      print(f"session {args.name!r} started (pid={info['pid']}, device={info['device']}, socket={sock})")
      return 0
    if proc.poll() is not None:
      err = log_path.read_text(encoding="utf-8", errors="replace").strip() if log_path.is_file() else ""
      raise SystemExit(f"session daemon exited early (code={proc.returncode}): {err}")
    time.sleep(0.05)
  proc.terminate()
  raise SystemExit(f"timed out waiting for session {args.name!r} at {sock}")


def _run_status(args: argparse.Namespace) -> int:
  """Prints daemon status or exits with status 1 if not running."""
  from raywarp.session.protocol import socket_path  # noqa: PLC0415

  sock = socket_path(args.name)
  info = _ping(args.name)
  if info is None:
    if args.json:
      print(json.dumps({"ok": False, "running": False, "name": args.name, "socket": str(sock)}))
    else:
      print(f"session {args.name!r} is not running (socket={sock})")
    return 1
  payload = {**info, "running": True, "name": args.name, "socket": str(sock)}
  if args.json:
    print(json.dumps(payload))
  else:
    print(
      f"session {args.name!r} running (pid={info['pid']}, device={info['device']}, "
      f"rev={info['revision']}, renders={info['renders']}, socket={sock})"
    )
  return 0


def _run_stop(args: argparse.Namespace) -> int:
  """Stops a running daemon and waits for its socket to close."""
  from raywarp.session.client import SessionClient  # noqa: PLC0415
  from raywarp.session.protocol import socket_path  # noqa: PLC0415

  sock = socket_path(args.name)
  try:
    with SessionClient(args.name, timeout=5.0) as client:
      client.shutdown()
  except (ConnectionError, OSError, EOFError):
    if sock.exists():
      sock.unlink(missing_ok=True)
    print(f"session {args.name!r} is not running")
    return 0

  deadline = time.monotonic() + _STOP_TIMEOUT_S
  while time.monotonic() < deadline and sock.exists():
    time.sleep(0.05)
  print(f"session {args.name!r} stopped")
  return 0
