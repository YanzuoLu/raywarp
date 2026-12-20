"""`raywarp view [SCENE ...] [--scenes-dir DIR] [--device D] [--port P]`: serves the web viewer
and prints its URL (`raywarp.viewer`)."""

from __future__ import annotations

import argparse
import secrets
from pathlib import Path
from typing import Final

# Base settings names (`raywarp.viewer.session.BASES`), kept local so `raywarp --help` stays fast.
BASES: Final = ("default", "fast")


def _format_url(host: str, port: int, token: str) -> str:
  """The viewer URL for bind address `host` and `port` (brackets IPv6 literals)."""
  display_host = "127.0.0.1" if host in ("0.0.0.0", "") else "::1" if host == "::" else host
  if ":" in display_host and not display_host.startswith("["):
    display_host = f"[{display_host}]"
  return f"http://{display_host}:{port}/" + (f"#token={token}" if token else "")


def _size(text: str) -> tuple[int, int]:
  """A "WIDTHxHEIGHT" command-line value."""
  from raywarp.viewer.camera import resolution  # noqa: PLC0415  # imports raywarp: after --help

  try:
    width, height = (int(v) for v in text.lower().split("x"))
    return resolution(width, height)
  except ValueError as e:
    raise argparse.ArgumentTypeError(f"size {text!r}: {e}") from None


def add_arguments(p: argparse.ArgumentParser) -> None:
  """The viewer's options on parser `p` (`raywarp view`)."""
  p.add_argument("scenes", nargs="*", help="scene files: .rayw, USD (.usd/.usda/.usdc/.usdz), glTF (.gltf/.glb), MJCF (.xml)")
  p.add_argument("--scenes-dir", action="append", default=[], help="a directory of scene files (and its subdirectories)")
  p.add_argument("--open", default=None, help="the scene shown first (a file given; default: the first file, else the demo)")
  p.add_argument("--device", default="cuda", help="Warp device: cuda, cuda:N or cpu (default: cuda)")
  p.add_argument("--host", default="127.0.0.1", help="address to bind (default: loopback, for an SSH port forward)")
  p.add_argument("--port", type=int, default=8080, help="port (default: 8080; 0: any free port)")
  p.add_argument("--size", type=_size, default=(1024, 576), help="first image WIDTHxHEIGHT (default: 1024x576)")
  p.add_argument("--base", default="default", choices=list(BASES), help="first settings: default or fast (rw.FAST)")
  p.add_argument("--no-token", action="store_true", help="serve the API without the session token")


def _report(url: str, port: int, info: dict[str, object], device: str) -> None:
  """Prints where the viewer is and what device/cache serves its kernels."""
  kernels = info["kernels"] or "CPU (compiled on first use, cached locally)"
  print(f"raywarp viewer: {url}", flush=True)
  print(f"  device {device}; kernels: {kernels}", flush=True)
  print(f"  from another machine: ssh -N -L {port}:127.0.0.1:{port} <this host>, then open the URL there", flush=True)


def run(args: argparse.Namespace) -> int:
  """Serves the viewer of the parsed `args` until interrupted."""
  import warp as wp  # noqa: PLC0415  # after the command line (fast --help)

  from raywarp.viewer.scenes import DEMO, catalogue, file_entry  # noqa: PLC0415
  from raywarp.viewer.server import RenderThread, ViewerServer, serve  # noqa: PLC0415
  from raywarp.viewer.session import Options, Session, bundle_info  # noqa: PLC0415
  from raywarp.viewer.watch import WATCH  # noqa: PLC0415

  try:
    files = [*args.scenes, *([args.open] if args.open else [])]
    scenes = catalogue(files, args.scenes_dir)
    first = file_entry(args.open or args.scenes[0]).id if files else DEMO
    allowed_roots = tuple(
      dict.fromkeys(
        [
          *(Path(d).expanduser().resolve() for d in args.scenes_dir),
          *(Path(f).expanduser().resolve().parent for f in files),
        ]
      )
    )
  except ValueError as e:
    raise SystemExit(f"raywarp viewer: {e}") from None
  wp.init()
  WATCH.install()
  device = wp.get_device(args.device)
  session = Session(
    scenes, Options(device=str(device), size=args.size, base=args.base, scene=first, allowed_roots=allowed_roots)
  )
  token = "" if args.no_token else secrets.token_urlsafe(18)
  try:
    server = ViewerServer((args.host, args.port), RenderThread(session), token)
  except OSError as e:
    raise SystemExit(f"raywarp viewer: cannot listen on {args.host}:{args.port}: {e} (try --port 0)") from None
  port = server.server_address[1]
  url = _format_url(args.host, port, token)
  _report(url, port, bundle_info(device), f"{device} ({device.name})")
  serve(server)
  return 0
