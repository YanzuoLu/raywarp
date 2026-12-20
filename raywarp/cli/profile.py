"""`raywarp profile`: profile a scene file, audit OptiX PTX spills, or diff saved profile JSONs.

Usage examples:
  raywarp profile SCENE [--settings fast|default|balanced|quality] [--size 512x512] [--worlds 1]
  raywarp profile --diff BEFORE.json AFTER.json [--markdown] [--json OUT.json]
  raywarp profile --ptx
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Final

from raywarp.cli.common import SETTINGS, Sub, settings, size

_PROFILE_SETTINGS: Final = (*SETTINGS, "balanced")


def register(sub: Sub) -> None:
  """Adds `profile`."""
  p = sub.add_parser(
    "profile",
    help="profile a scene, audit PTX spills, or diff two saved profile JSONs",
    description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  p.add_argument("scene", nargs="?", type=Path, help="a scene file (.rayw, USD, glTF, or MJCF)")
  p.add_argument("--diff", nargs=2, metavar=("BEFORE_JSON", "AFTER_JSON"), type=Path, help="diff two saved profile JSON files")
  p.add_argument(
    "--settings",
    choices=_PROFILE_SETTINGS,
    default="default",
    help="default/balanced (RenderSettings()), fast (rw.FAST), or quality (rw.QUALITY)",
  )
  p.add_argument("--size", type=size, default=(512, 512), help="WIDTHxHEIGHT (default: 512x512)")
  p.add_argument("--worlds", type=int, default=1, help="worlds rendered per frame (default: 1)")
  p.add_argument("--device", default="cuda", help="Warp device (default: cuda)")
  p.add_argument("--warmup", type=int, default=1, help="warmup frames before timing (default: 1)")
  p.add_argument("--repeats", type=int, default=3, help="measured frames averaged (default: 3)")
  p.add_argument("--attribute", action="store_true", help="run controlled feature-level ablation ladder")
  p.add_argument("--utilization", action="store_true", default=None, help="collect raw scene & pixel utilization counters")
  p.add_argument("--ptx", action="store_true", help="include OptiX PTX .local spill & LaunchParams budget audit")
  p.add_argument("--graph", action="store_true", help="measure CUDA graph replay & host launch overhead (CUDA only)")
  p.add_argument("--json", dest="json_out", type=Path, default=None, help="write JSON report or diff to path")
  p.add_argument("--chrome-trace", type=Path, default=None, help="write Chrome/Perfetto traceEvents JSON to path")
  p.add_argument("--markdown", action="store_true", help="format --diff output as Markdown")
  p.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
  """Executes `raywarp profile` in diff, PTX-only, or scene-profiling mode."""
  from raywarp.core.pipeline.profiler import RenderProfile, compare_profiles, profile_ptx  # noqa: PLC0415

  if args.diff is not None:
    before_path, after_path = args.diff
    before = RenderProfile.from_json(before_path)
    after = RenderProfile.from_json(after_path)
    diff = compare_profiles(before, after, before_label=str(before_path), after_label=str(after_path))
    if args.json_out is not None:
      diff.to_json(args.json_out)
    print(diff.to_markdown() if args.markdown else diff.summary())
    return 0

  if args.scene is None:
    if args.ptx:
      audit = profile_ptx()
      if args.json_out is not None:
        import json  # noqa: PLC0415

        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(audit.to_dict(), indent=2), encoding="utf-8")
      print(audit.summary())
      return 0
    raise SystemExit("raywarp profile: provide a SCENE path, --diff BEFORE AFTER, or --ptx")

  if args.worlds < 1 or args.warmup < 0 or args.repeats < 1:
    raise SystemExit("raywarp profile: --worlds >= 1, --warmup >= 0, and --repeats >= 1 are required")

  import numpy as np  # noqa: PLC0415
  import warp as wp  # noqa: PLC0415

  import raywarp as rw  # noqa: PLC0415
  from raywarp.viewer.camera import view_camera  # noqa: PLC0415
  from raywarp.viewer.scenes import file_entry, load  # noqa: PLC0415

  width, height = args.size
  preset = "default" if args.settings == "balanced" else args.settings
  with wp.ScopedDevice(args.device):
    loaded = load(file_entry(args.scene), args.device, nworld=args.worlds)
    pose = view_camera(loaded.view).pose()
    r = rw.Renderer(
      loaded.gpu,
      nworld=args.worlds,
      cameras=[rw.CameraSpec(fovy=loaded.view[2])],
      resolution=(width, height),
      settings=settings(preset),
    )
    try:
      r.camera_pose.assign(np.tile(pose, (args.worlds, 1, 1)))
      report = r.profile(
        loaded.sim,
        warmup=args.warmup,
        repeats=args.repeats,
        attribute=args.attribute,
        utilization=args.utilization,
        ptx=args.ptx,
        graph=args.graph,
      )
    finally:
      r.close()

  if args.json_out is not None:
    report.to_json(args.json_out)
  if args.chrome_trace is not None:
    report.to_chrome_trace(args.chrome_trace)
  print(report.summary())
  return 0
