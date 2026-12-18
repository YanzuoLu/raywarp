"""Markdown tables of a renderer comparison's results JSON (`benchmarks/results/compare.json`;
method: docs/benchmark.md, "Comparison"). The charts and the before / after pairs:
`benchmarks/compare_charts.py`.

  python benchmarks/compare_table.py benchmarks/results/compare.json

Standard library only. Per scene (franka, the lab, then the Newton + USD model `g1_usd`): (1)
images/s, RGB, 1 camera per world, at every (resolution, worlds); (2) images/s at 512 px by worlds
x cameras per world; (3) the headline cell (512 px x 512 worlds x 1 camera): ms/frame RGB and RGB +
depth, VRAM, RAM, kernels per pass, FLIP against the Mitsuba reference (renderers that render the
same MJCF with the same lights only); (4) the setup of each process's first cell; (5) launches per
render pass; (6) the materials and lights each renderer used; (7) batch masking: ms per call vs the
fraction of active worlds; (8) time to first frame, cold and restarted, by phase. Then raywarp alone
on its other scenes, what each renderer cached between a cold start and a restart, and the video
encoder. A cell without a measurement says why: "err" (the renderer failed: the JSON's `error`),
"oom" (out of device memory, or bigger than a cell that was), "skip" (the stage ran out of time),
"-" (not run).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

# Renderers whose franka image is the same MJCF under the same lights as the Mitsuba reference: its
# FLIP is a quality number. The others rebuild the scene or light it differently (the JSON's
# `renderers` notes): their FLIP is not shown.
SAME_SCENE = ("raywarp", "mujoco_warp")
HEADLINE = (512, 512, 1)  # res, worlds, cameras
LAUNCH_CELL = (512, 64, 1)
CAMERA_WORLDS = (64, 512)
STATUS = {"error": "err", "skipped": "skip", "oom": "oom"}

type Row = dict
type Key = tuple[str, str, str, int, int, int, str]


def number(v: float) -> str:
  """Compact: 12.3k, 1.2M, 950."""
  if v >= 1e6:
    return f"{v / 1e6:.2f}M"
  if v >= 1e4:
    return f"{v / 1e3:.0f}k"
  if v >= 1e3:
    return f"{v / 1e3:.1f}k"
  return f"{v:.0f}" if v >= 10 else f"{v:.1f}"


def seconds(v: float) -> str:
  return f"{v:.1f} s" if v >= 0.1 else f"{v * 1e3:.0f} ms"


def gigabytes(v: float) -> str:
  return f"{v / 1024:.1f} GB"


def cell(row: Row | None, field: str, fmt: Callable[[float], str]) -> str:
  if row is None:
    return "-"
  if row.get("status") in STATUS:
    return STATUS[row["status"]]
  value = row.get(field)
  return "-" if value is None else fmt(value)


def label(data: dict, renderer: str, mode: str) -> str:
  return f"{data['renderers'].get(renderer, {}).get('label', renderer)} {mode}"


def row_key(r: Row) -> Key:
  return (r["renderer"], r["mode"], r["scene"], r["res"], r["worlds"], r.get("cameras", 1), r["outputs"])


def index(rows: list[Row]) -> dict[Key, Row]:
  return {row_key(r): r for r in rows}


def series(rows: list[Row], scene: str) -> list[tuple[str, str]]:
  """(renderer, mode) pairs of `scene` in first-seen order, raywarp first."""
  seen: list[tuple[str, str]] = []
  for r in rows:
    k = (r["renderer"], r["mode"])
    if r["scene"] == scene and k not in seen:
      seen.append(k)
  return sorted(seen, key=lambda k: k[0] != "raywarp")


def table(head: list[str], lines: list[list[str]]) -> str:
  out = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
  return "\n".join([*out, *("| " + " | ".join(line) + " |" for line in lines)])


def throughput_table(data: dict, scene: str, only: str | None = None) -> str:
  """images/s, RGB, 1 camera per world, every (res, worlds)."""
  rows = [r for r in data["rows"] if only is None or r["renderer"] == only]
  ix = index(rows)
  grid = sorted({(r["res"], r["worlds"]) for r in rows if r["scene"] == scene and r.get("cameras", 1) == 1})
  lines = [
    [label(data, *k)] + [cell(ix.get((*k, scene, res, w, 1, "rgb")), "images_per_s", number) for res, w in grid]
    for k in series(rows, scene)
  ]
  return table(["renderer", *(f"{res}² x {w}" for res, w in grid)], lines)


def cameras_table(data: dict, scene: str, only: str | None = None) -> str:
  """images/s at 512 px by worlds x cameras per world."""
  rows = [r for r in data["rows"] if only is None or r["renderer"] == only]
  ix = index(rows)
  cams = sorted({r.get("cameras", 1) for r in rows if r["scene"] == scene and r["res"] == 512})
  grid = [(w, c) for w in CAMERA_WORLDS for c in cams]
  lines = [
    [label(data, *k)] + [cell(ix.get((*k, scene, 512, w, c, "rgb")), "images_per_s", number) for w, c in grid]
    for k in series(rows, scene)
  ]
  return table(["renderer (512²)", *(f"{w} w x {c} cam" for w, c in grid)], lines)


def launch_index(data: dict) -> dict[Key, Row]:
  return index(data.get("launches") or [])


def headline_table(data: dict, scene: str) -> str:
  ix, lx = index(data["rows"]), launch_index(data)
  res, worlds, cams = HEADLINE
  flips = (data.get("quality") or {}).get("flip", {})
  lines = []
  for k in series(data["rows"], scene):
    rgb = ix.get((*k, scene, res, worlds, cams, "rgb"))
    depth = ix.get((*k, scene, res, worlds, cams, "rgb+depth"))
    launches = lx.get((*k, scene, res, worlds, cams, "rgb"))
    flip = flips.get(f"{k[0]}/{k[1]}") if k[0] in SAME_SCENE and scene == "franka" else None
    lines.append(
      [
        label(data, *k),
        cell(rgb, "ms_per_frame", lambda v: f"{v:.1f}"),
        cell(rgb, "images_per_s", number),
        cell(depth, "ms_per_frame", lambda v: f"{v:.1f}"),
        cell(rgb, "vram_peak_mb", gigabytes),
        cell(rgb, "rss_peak_mb", gigabytes),
        cell(launches, "kernels", lambda v: f"{v:.0f}"),
        "-" if flip is None else f"{flip:.3f}",
      ]
    )
  head = [f"renderer ({res}² x {worlds} x {cams} cam)", "ms/frame RGB", "images/s RGB", "ms/frame RGB+depth"]
  return table([*head, "VRAM", "RAM", "kernels / pass", "FLIP vs Mitsuba ↓"], lines)


def startup_table(data: dict, scene: str) -> str:
  """The first row of each process: launch to first image, and its split."""
  first: dict[tuple[str, str], Row] = {}
  for r in data["rows"]:
    if r["scene"] == scene and r.get("status") == "ok" and r.get("first_frame_s") is not None:
      first.setdefault((r["renderer"], r["mode"]), r)

  def compiled(r: Row) -> str:
    c = r.get("setup_compiles")
    return "-" if c is None else str(sum(c.values()))

  lines = []
  for k in series(data["rows"], scene):
    r = first.get(k)
    if r is None:
      lines.append([label(data, *k), *["-"] * 7])
      continue
    lines.append(
      [
        label(data, *k),
        f"{r['res']}² x {r['worlds']}",
        cell(r, "startup_s", seconds),
        cell(r, "import_s", seconds),
        cell(r, "load_s", seconds),
        cell(r, "scene_s", seconds),
        cell(r, "setup_s", seconds),
        compiled(r),
      ]
    )
  head = ["renderer", "first cell", "launch to first image", "imports", "scene load", "row scene build"]
  return table([*head, "renderer setup + first frame", "compiled during setup"], lines)


def launches_table(data: dict, scene: str) -> str:
  lx = launch_index(data)
  res, worlds, cams = LAUNCH_CELL
  lines = []
  for k in series(data["rows"], scene):
    r = lx.get((*k, scene, res, worlds, cams, "rgb"))
    note = data["renderers"].get(k[0], {}).get("launches", "")
    if r is not None and r.get("status") != "ok":
      note = f"n/a: {r.get('error', '')}"[:80]
    lines.append(
      [label(data, *k)] + [cell(r, f, lambda v: f"{v:.0f}") for f in ("kernels", "memcpy", "memset", "driver_calls")] + [note]
    )
  return table([f"renderer ({res}² x {worlds} x {cams} cam)", "kernels", "copies", "memsets", "driver calls", "counted"], lines)


def encode_table(data: dict) -> str:
  rows = data.get("encode") or []
  lines = []
  for r in rows:
    frame = r.get("frame") or [r["width"], r["height"]]
    status = STATUS.get(r.get("status", ""), "")
    lines.append(
      [
        f"{r['width']}x{r['height']} x {r['worlds']} ({frame[0]}x{frame[1]})",
        r["backend"],
        number(r["render_fps"]),
        status or number(r["encode_fps"]),
        status or number(r["e2e_fps"]),
        "-" if r.get("blocked_s") is None else seconds(r["blocked_s"]),
      ]
    )
  return table(["views (encoded frame)", "path", "render fps", "encode fps", "render + encode fps", "render blocked"], lines)


def features_table(data: dict, scene: str) -> str:
  """What each renderer used of the scene's materials and lights (the rows' `features`)."""
  first: dict[tuple[str, str], dict] = {}
  for r in data["rows"]:
    if r["scene"] == scene and r.get("features"):
      first.setdefault((r["renderer"], r["mode"]), r["features"])
  lines = []
  for k in series(data["rows"], scene):
    f = first.get(k, {})

    def maps(*keys: str, f: dict = f) -> str:
      v = next((f[x] for x in keys if x in f), None)
      return "-" if v is None else str(v)

    lines.append(
      [
        label(data, *k),
        str(f.get("source", "-")),
        maps("rgb_maps", "base_color_maps"),
        maps("normal_maps"),
        maps("orm_maps", "roughness_maps"),
        str(f.get("used", f.get("error", "-"))),
      ]
    )
  return table(["renderer", "loaded", "base colour maps", "normal maps", "ORM / roughness maps", "what it used"], lines)


def mask_table(data: dict, scene: str) -> str:
  """ms per call against the fraction of active worlds; renderers that cannot skip worlds: their
  headline ms (they render every world)."""
  recs = [r for r in data.get("mask") or [] if r["scene"] == scene and r.get("status") == "ok"]
  fractions = sorted({r["fraction"] for r in recs if r.get("skips")}, reverse=True) or [1.0]
  ix = index(data["rows"])
  lines = []
  for k in series(data["rows"], scene):
    mine = {r["fraction"]: r for r in recs if (r["renderer"], r["mode"]) == k}
    if any(r.get("skips") for r in mine.values()):
      lines.append([label(data, *k), *(f"{mine[f]['ms_per_frame']:.1f}" if f in mine else "-" for f in fractions), "skips"])
      continue
    note = data["renderers"].get(k[0], {}).get("mask", "none: renders every world")
    if not note.startswith("none"):  # a renderer that can skip worlds, not run here
      lines.append([label(data, *k), *["-"] * len(fractions), "not run"])
      continue
    full = ix.get((*k, scene, *HEADLINE, "rgb"))
    ms = cell(full, "ms_per_frame", lambda v: f"{v:.1f}")
    lines.append([label(data, *k), *([ms] * len(fractions)), note])
  head = [f"renderer ({HEADLINE[0]}² x {HEADLINE[1]} worlds, ms per call)", *(f"{f:.0%} active" for f in fractions), "masking"]
  return table(head, lines)


def first_frame_table(data: dict, scene: str) -> str:
  """Time to the first frame, cold and restarted, by category; the intervals each merges."""
  recs = [r for r in data.get("startup") or [] if r["scene"] == scene]
  cats = ("imports", "scene", "accel+upload", "kernels", "first render", "other")
  lines = []
  order = [k[0] for k in series(data["rows"], scene)]
  rank = {r: order.index(r) if r in order else len(order) for r in {x["renderer"] for x in recs}}
  for r in sorted(recs, key=lambda r: (rank[r["renderer"]], r["mode"], r.get("run") != "cold")):
    if r.get("status") != "ok":
      lines.append(
        [label(data, r["renderer"], r["mode"]), r.get("run", ""), "err", *["-"] * len(cats), r.get("error", "")[:60]]
      )
      continue
    merged = "; ".join(f"{iv['name']}: {iv['merged']}" for iv in r["intervals"] if iv.get("merged"))
    lines.append(
      [
        label(data, r["renderer"], r["mode"]),
        r.get("run", ""),
        seconds(r["total_s"]),
        *(seconds(r["categories"].get(c, 0.0)) for c in cats),
        merged,
      ]
    )
  return table(["renderer", "run", "total", *cats, "merged in one call (not separable)"], lines)


def cache_table(data: dict) -> str:
  """What each renderer cached between its cold run and its restart (the cold run's cache root)."""
  lines = []
  for r in data.get("startup") or []:
    if r.get("run") != "restart" or r.get("status") != "ok":
      continue
    caches = sorted(r.get("caches", {}).items(), key=lambda kv: -kv[1])
    total = sum(v for _, v in caches)
    top = ", ".join(f"{k} {v:.0f} MB" for k, v in caches[:4])
    lines.append([label(data, r["renderer"], r["mode"]), f"{total:.0f} MB", top or "-"])
  return table(["renderer", "cache size", "largest entries"], lines)


def scene_tables(data: dict, scene: str, title: str) -> list[str]:
  parts = [
    f"{title}, RGB, 1 camera per world, images/s:\n\n" + throughput_table(data, scene),
    f"{title} at 512², cameras per world, images/s:\n\n" + cameras_table(data, scene),
    f"{title} at {HEADLINE[0]}² x {HEADLINE[1]} worlds:\n\n" + headline_table(data, scene),
    f"{title}, setup of each process's first cell:\n\n" + startup_table(data, scene),
    f"{title}, launches per render pass:\n\n" + launches_table(data, scene),
  ]
  if any(r["scene"] == scene and r.get("features") for r in data["rows"]):
    parts.append(f"{title}, materials and lights each renderer used:\n\n" + features_table(data, scene))
  if any(r["scene"] == scene for r in data.get("mask") or []):
    parts.append(f"{title}, batch masking (early-stopped episodes):\n\n" + mask_table(data, scene))
  if any(r["scene"] == scene for r in data.get("startup") or []):
    parts.append(f"{title}, time to first frame (fresh processes):\n\n" + first_frame_table(data, scene))
  return parts


def tables(data: dict) -> str:
  gpu = ", ".join(data["meta"].get("gpu") or []) or "GPU not recorded"
  parts = scene_tables(data, "franka", f"Franka (MJCF) ({gpu})")
  if any(r["scene"] == "lab" for r in data["rows"]):
    parts += scene_tables(data, "lab", "Lab (the robot lab MJCF: PBR maps, sun and fixtures)")
  if any(r["scene"] == "lab_usd" for r in data["rows"]):
    parts += scene_tables(
      data, "lab_usd", "Lab, USD stage (raywarp and OVRTX on the same static USD: no simulator poses, unlike the MJCF lab)"
    )
  if any(r["scene"] == "g1_usd" for r in data["rows"]):
    parts += scene_tables(data, "g1_usd", "Newton + USD (Unitree G1 from its USD stage, replicated)")
  for s in ("showcase", "sponza", "robot_lab"):
    if any(r["scene"] == s for r in data["rows"]):
      parts += [
        f"Raywarp, {s}, RGB, images/s:\n\n" + throughput_table(data, s, only="raywarp"),
        f"Raywarp, {s} at 512², cameras per world, images/s:\n\n" + cameras_table(data, s, only="raywarp"),
      ]
  if data.get("startup"):
    parts.append("What each renderer cached between its cold start and its restart:\n\n" + cache_table(data))
  if data.get("encode"):
    parts.append("Video encoder (raywarp.video vs the naive host copy + ffmpeg loop):\n\n" + encode_table(data))
  return "\n\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("results", type=Path)
  a = p.parse_args(argv)
  print(tables(json.loads(a.results.read_text())), end="")


if __name__ == "__main__":
  main()
