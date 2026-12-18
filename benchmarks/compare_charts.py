"""Charts and before / after pairs of a renderer comparison's results JSON (`compare.json`, method:
docs/benchmark.md, "Comparison"), as SVG and PNG, light and dark.

  uv run --with matplotlib python benchmarks/compare_charts.py compare.json --out DIR [--images RUN]

Charts (DIR/<name>.svg, .png, and <name>_dark.*), every renderer in the same colour everywhere
(a fixed categorical order; modes of one renderer by line style, renderers also by marker):
  throughput_worlds_<scene>    images/s vs worlds, one panel per resolution (1 camera per world)
  throughput_cameras_<scene>   images/s vs cameras per world at 512 px, one panel per world count
  vram_worlds_<scene>          peak VRAM (device-wide) vs worlds at 512 px, 1 camera
  vram_headline_<scene>        peak VRAM per renderer at 512 px x 512 worlds (or its biggest cell)
  mask_<scene>                 ms per call vs the fraction of active worlds (batch masking)
  first_frame_<scene>          time to first frame by phase, cold and restarted (stacked bars)
  quality_speed                FLIP vs Mitsuba against images/s at 512 px x 512 worlds (franka)
  launches_<scene>             kernels per render pass at 512 px x 64 worlds x 1 camera
  encoder                      render + encode fps of raywarp.video (NVENC, x264) vs the naive loop
Pairs (DIR/pairs/<scene>_<renderer>-<mode>.png, with --images RUN: the run's OUT, where the rows'
images are): raywarp's image beside each compared renderer's, same scene, frame and camera, at
QUALITY_RES x QUALITY_RES, 1 world, labelled; franka also beside the Mitsuba reference.

Needs matplotlib (not a raywarp dependency: `uv run --with matplotlib`) and Pillow.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Final

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator

# The categorical order (dataviz reference palette, slots 1-5; validated adjacent CVD /
# normal-vision in both modes): one colour per renderer, never re-assigned when one is missing.
ORDER: Final = ("raywarp", "mujoco_warp", "newton", "maniskill", "madrona", "ovrtx")
COLOURS: Final = {
  "light": ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"),
  "dark": ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300"),
}
MARKERS: Final = ("o", "s", "D", "^", "v")
STYLES: Final = ("-", "--", ":")
THEMES: Final = {
  "light": {
    "surface": "#fcfcfb",
    "ink": "#0b0b0b",
    "ink2": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
  },
  "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a", "axis": "#383835"},
}
SAME_SCENE: Final = ("raywarp", "mujoco_warp")  # compare_table.SAME_SCENE: FLIP of the same inputs
PAIR_RES: Final = 1024
DPI: Final = 240  # a single-row chart's PNG is about 1100 px high: readable at 1080p
# The plot area's top (figure fraction) under each figure's title block (`figure` -> `save`).
TOPS: dict[int, float] = {}
PAIR_REFERENCE: Final = ("raywarp", "default")

type Row = dict
type Series = tuple[str, str]


def colour(theme: str, renderer: str) -> str:
  return COLOURS[theme][ORDER.index(renderer)] if renderer in ORDER else THEMES[theme]["muted"]


def label(data: dict, renderer: str, mode: str) -> str:
  return f"{data['renderers'].get(renderer, {}).get('label', renderer)} {mode}"


def compact(v: float, _pos: int | None = None) -> str:
  if v >= 1e6:
    return f"{v / 1e6:g}M"
  if v >= 1e3:
    return f"{v / 1e3:g}K"
  return f"{v:g}"


def series(rows: list[Row], scene: str) -> list[Series]:
  """(renderer, mode) of `scene`, in ORDER, then first-seen mode order."""
  seen: list[Series] = []
  for r in rows:
    if r["scene"] == scene and (r["renderer"], r["mode"]) not in seen:
      seen.append((r["renderer"], r["mode"]))
  return sorted(seen, key=lambda k: ORDER.index(k[0]) if k[0] in ORDER else len(ORDER))


def style(data: dict, k: Series, scene: str) -> dict[str, object]:
  """A series' line style: its renderer's marker for its first mode on `scene`, its mode's dash and
  marker by the renderer's mode order there."""
  modes = [m for r, m in series(data["rows"], scene) if r == k[0]]
  n = modes.index(k[1]) if k[1] in modes else 0
  i = ORDER.index(k[0]) if k[0] in ORDER else 0
  marker = MARKERS[i % len(MARKERS)] if n == 0 else ("P", "X")[(n - 1) % 2]
  return {"linestyle": STYLES[n % len(STYLES)], "marker": marker}


def ok(rows: list[Row], **match: object) -> list[Row]:
  return [
    r for r in rows if r.get("status") == "ok" and all(r.get(f, 1 if f == "cameras" else None) == v for f, v in match.items())
  ]


def axes_style(ax: Axes, theme: str) -> None:
  t = THEMES[theme]
  ax.set_facecolor(t["surface"])
  ax.grid(True, color=t["grid"], linewidth=0.8, linestyle="-")
  ax.set_axisbelow(True)
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  for side in ("left", "bottom"):
    ax.spines[side].set_color(t["axis"])
  ax.tick_params(colors=t["muted"], labelcolor=t["ink2"], labelsize=9)
  ax.xaxis.label.set_color(t["ink2"])
  ax.yaxis.label.set_color(t["ink2"])
  ax.title.set_color(t["ink"])


def figure(theme: str, panels: int, title: str, subtitle: str) -> tuple[Figure, list[Axes]]:
  t = THEMES[theme]
  lines = subtitle.count("\n") + 1
  height = 4.4 + 0.2 * lines
  fig, axs = plt.subplots(1, panels, figsize=(5.2 * panels + 1.6, height), squeeze=False)
  fig.patch.set_facecolor(t["surface"])
  fig.text(0.01, 1 - 0.1 / height, title, ha="left", va="top", fontsize=13, fontweight="bold", color=t["ink"])
  fig.text(0.01, 1 - 0.45 / height, subtitle, ha="left", va="top", fontsize=9.5, color=t["ink2"], linespacing=1.4)
  TOPS[id(fig)] = 1 - (0.75 + 0.22 * lines) / height
  out = list(axs[0])
  for ax in out:
    axes_style(ax, theme)
  return fig, out


def legend(fig: Figure, axs: list[Axes], theme: str) -> None:
  t = THEMES[theme]
  handles, labels = {}, {}
  for ax in axs:
    for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
      handles.setdefault(lab, h)
      labels[lab] = lab
  leg = fig.legend(
    list(handles.values()), list(labels), loc="center left", bbox_to_anchor=(0.995, 0.5), frameon=False, fontsize=9
  )
  for text in leg.get_texts():
    text.set_color(t["ink2"])


def save(fig: Figure, out: Path, name: str, theme: str) -> list[Path]:
  out.mkdir(parents=True, exist_ok=True)
  stem = name if theme == "light" else f"{name}_dark"
  fig.tight_layout(rect=(0, 0, 1, TOPS.pop(id(fig), 0.88)))
  paths = [out / f"{stem}.svg", out / f"{stem}.png"]
  for p in paths:
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
  plt.close(fig)
  return paths


def log2_worlds(ax: Axes, worlds: list[int]) -> None:
  ax.set_xscale("log", base=2)
  ax.set_xticks(worlds)
  ax.xaxis.set_minor_locator(NullLocator())
  ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))


def log_y(ax: Axes) -> None:
  """A log y axis with compact labels at the decades only."""
  ax.set_yscale("log")
  ax.yaxis.set_major_formatter(FuncFormatter(compact))
  ax.yaxis.set_minor_formatter(NullFormatter())


def end_label(ax: Axes, x: float, y: float, text: str, theme: str) -> None:
  ax.annotate(text, (x, y), xytext=(5, 0), textcoords="offset points", fontsize=8, color=THEMES[theme]["ink2"], va="center")


def throughput_worlds(data: dict, scene: str, theme: str, out: Path) -> list[Path]:
  rows = data["rows"]
  resolutions = sorted({r["res"] for r in ok(rows, scene=scene, cameras=1, outputs="rgb")})
  if not resolutions:
    return []
  sub = "RGB, 1 camera per world; higher is better. Missing points: out of memory or failed (table)."
  fig, axs = figure(theme, len(resolutions), f"{scene}: images per second vs worlds", sub)
  for ax, res in zip(axs, resolutions, strict=True):
    worlds: set[int] = set()
    for k in series(rows, scene):
      pts = sorted(
        (r["worlds"], r["images_per_s"])
        for r in ok(rows, renderer=k[0], mode=k[1], scene=scene, res=res, cameras=1, outputs="rgb")
      )
      if not pts:
        continue
      worlds |= {w for w, _ in pts}
      xs, ys = zip(*pts, strict=True)
      ax.plot(xs, ys, color=colour(theme, k[0]), linewidth=2, markersize=5, label=label(data, *k), **style(data, k, scene))
    log2_worlds(ax, sorted(worlds))
    log_y(ax)
    ax.set_title(f"{res} x {res} px", fontsize=10.5, loc="left")
    ax.set_xlabel("worlds")
    ax.set_ylabel("images / s")
  legend(fig, axs, theme)
  return save(fig, out, f"throughput_worlds_{scene}", theme)


def throughput_cameras(data: dict, scene: str, theme: str, out: Path) -> list[Path]:
  rows = data["rows"]
  worlds = [
    w for w in (64, 512) if any(r.get("cameras", 1) > 1 for r in ok(rows, scene=scene, res=512, worlds=w, outputs="rgb"))
  ]
  if not worlds:
    return []
  sub = "512 x 512 px, RGB; images = worlds x cameras. Higher is better."
  fig, axs = figure(theme, len(worlds), f"{scene}: images per second vs cameras per world", sub)
  for ax, w in zip(axs, worlds, strict=True):
    for k in series(rows, scene):
      matched = ok(rows, renderer=k[0], mode=k[1], scene=scene, res=512, worlds=w, outputs="rgb")
      pts = sorted((r.get("cameras", 1), r["images_per_s"]) for r in matched)
      if not pts:
        continue
      xs, ys = zip(*pts, strict=True)
      ax.plot(xs, ys, color=colour(theme, k[0]), linewidth=2, markersize=5, label=label(data, *k), **style(data, k, scene))
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    log_y(ax)
    ax.set_title(f"{w} world{'s' if w > 1 else ''}", fontsize=10.5, loc="left")
    ax.set_xlabel("cameras per world")
    ax.set_ylabel("images / s")
  legend(fig, axs, theme)
  return save(fig, out, f"throughput_cameras_{scene}", theme)


def vram_worlds(data: dict, scene: str, theme: str, out: Path) -> list[Path]:
  rows = data["rows"]
  sub = "Device-wide peak (NVML) minus the idle GPU, 512 x 512 px, 1 camera per world. Lower is better.\nThe GPU has 96 GB."
  fig, axs = figure(theme, 1, f"{scene}: GPU memory vs worlds", sub)
  ax, worlds = axs[0], set()
  for k in series(rows, scene):
    pts = sorted(
      (r["worlds"], r["vram_peak_mb"] / 1024)
      for r in ok(rows, renderer=k[0], mode=k[1], scene=scene, res=512, cameras=1, outputs="rgb")
      if r.get("vram_peak_mb") is not None
    )
    if not pts:
      continue
    worlds |= {w for w, _ in pts}
    xs, ys = zip(*pts, strict=True)
    ax.plot(xs, ys, color=colour(theme, k[0]), linewidth=2, markersize=5, label=label(data, *k), **style(data, k, scene))
  if not worlds:
    plt.close(fig)
    return []
  log2_worlds(ax, sorted(worlds))
  log_y(ax)
  ax.set_xlabel("worlds")
  ax.set_ylabel("peak VRAM (GB, log scale)")
  legend(fig, axs, theme)
  return save(fig, out, f"vram_worlds_{scene}", theme)


def quality_speed(data: dict, theme: str, out: Path) -> list[Path]:
  flips = (data.get("quality") or {}).get("flip", {})
  res = (data.get("quality") or {}).get("res", PAIR_RES)
  pts = []
  for k in series(data["rows"], "franka"):
    f = flips.get(f"{k[0]}/{k[1]}")
    speed = ok(data["rows"], renderer=k[0], mode=k[1], scene="franka", res=512, worlds=512, cameras=1, outputs="rgb")
    if f is not None and speed:
      pts.append((k, f, speed[0]["images_per_s"]))
  if not pts:
    return []
  sub = (
    f"FLIP vs Mitsuba 3 at {res} px, 1 world (lower is better) against images/s at 512 px x 512 worlds (higher is"
    " better).\nFilled: same MJCF and lights as the reference. Hollow: the renderer rebuilds the scene or its lights:"
    " its FLIP includes those differences."
  )
  fig, axs = figure(theme, 1, "franka: quality vs speed", sub)
  ax, t = axs[0], THEMES[theme]
  for k, f, ips in pts:
    c = colour(theme, k[0])
    same = k[0] in SAME_SCENE
    ax.scatter(
      [f],
      [ips],
      s=70,
      marker=style(data, k, "franka")["marker"],
      facecolors=c if same else "none",
      edgecolors=t["surface"] if same else c,
      linewidths=2,
      label=label(data, *k),
      zorder=3,
    )
    end_label(ax, f, ips, label(data, *k), theme)
  log_y(ax)
  ax.set_xlabel("FLIP vs Mitsuba (lower is better)")
  ax.set_ylabel("images / s")
  ax.margins(x=0.25, y=0.2)
  legend(fig, axs, theme)
  return save(fig, out, "quality_speed", theme)


def launches(data: dict, scene: str, theme: str, out: Path) -> list[Path]:
  cell = {"scene": scene, "res": 512, "worlds": 64, "cameras": 1, "outputs": "rgb"}
  recs = {(r["renderer"], r["mode"]): r for r in data.get("launches") or [] if all(r.get(f, 1) == v for f, v in cell.items())}
  ks = [k for k in series(data["rows"], scene) if k in recs]
  if not ks:
    return []
  sub = (
    "CUPTI: kernels that ran per render call (CUDA-graph nodes and OptiX launches included), 512 x 512 px x 64 worlds,"
    " 1 camera. Lower is better.\nManiSkill renders through Vulkan: only its CUDA work is visible (n/a marks a failed count)."
  )
  fig, axs = figure(theme, 1, f"{scene}: kernel launches per render pass", sub)
  ax, t = axs[0], THEMES[theme]
  ys = list(range(len(ks)))[::-1]
  top = max([recs[k].get("kernels") or 0 for k in ks] + [1])
  for y, k in zip(ys, ks, strict=True):
    r = recs[k]
    v = r.get("kernels") if r.get("status") == "ok" else None
    if v is None:
      ax.text(1, y, "  n/a", va="center", fontsize=8.5, color=t["muted"])
      continue
    ax.barh([y], [max(v, 1)], height=0.55, color=colour(theme, k[0]), label=label(data, *k))
    ax.text(max(v, 1) * 1.08, y, f"{v:.0f}", va="center", fontsize=8.5, color=t["ink2"])
  ax.set_yticks(ys, [label(data, *k) for k in ks])
  ax.set_xscale("log")
  ax.set_xlim(0.8, top * 4)
  ax.xaxis.set_major_formatter(FuncFormatter(compact))
  ax.grid(axis="y", visible=False)
  ax.set_xlabel("kernels per pass (log scale)")
  return save(fig, out, f"launches_{scene}", theme)


def encoder(data: dict, theme: str, out: Path) -> list[Path]:
  rows = [r for r in data.get("encode") or [] if r.get("status") == "ok"]
  if not rows:
    return []
  configs = list(dict.fromkeys((r["width"], r["height"], r["worlds"]) for r in rows))
  paths = ["naive", "x264", "nvenc"]
  names = {
    "render": "render only",
    "naive": "naive: .numpy() + ffmpeg",
    "x264": "raywarp.video x264",
    "nvenc": "raywarp.video NVENC",
  }
  sub = "Frames per second of the recorded loop (render + encode, until the file is finished); higher is better."
  fig, axs = figure(theme, 1, "Recording: raywarp.video vs the naive loop", sub)
  ax, t = axs[0], THEMES[theme]
  # Raywarp's two paths in its blue (NVENC) and a lighter step of it (x264); the baselines in grey.
  fills = {
    "render": t["axis"],
    "naive": t["muted"],
    "x264": "#86b6ef" if theme == "light" else "#1c5cab",
    "nvenc": colour(theme, "raywarp"),
  }
  width = 0.8 / (len(paths) + 1)
  for i, (w, h, n) in enumerate(configs):
    rec = {r["backend"]: r for r in rows if (r["width"], r["height"], r["worlds"]) == (w, h, n)}
    bars = [("render", next(iter(rec.values()))["render_fps"])] + [(p, rec[p]["e2e_fps"]) for p in paths if p in rec]
    for j, (name, fps) in enumerate(bars):
      x = i + (j - len(paths) / 2) * width
      ax.bar([x], [fps], width=width * 0.9, color=fills[name], label=names[name] if i == 0 else None)
      ax.text(x, fps * 1.03, compact(round(fps)), ha="center", fontsize=7.5, color=t["ink2"])
  ax.set_xticks(range(len(configs)), [f"{w}x{h}" + (f" x {n} worlds" if n > 1 else "") for w, h, n in configs])
  log_y(ax)
  ax.set_ylabel("frames / s")
  ax.grid(axis="x", visible=False)
  legend(fig, axs, theme)
  return save(fig, out, "encoder", theme)


def vram_headline(data: dict, scene: str, theme: str, out: Path) -> list[Path]:
  """Peak VRAM per renderer at 512 px x 512 worlds x 1 camera, or its biggest cell at 512 px that
  ran (named on the bar)."""
  rows, t = data["rows"], THEMES[theme]
  bars = []
  for k in series(rows, scene):
    fits = sorted(
      (r for r in ok(rows, renderer=k[0], mode=k[1], scene=scene, res=512, cameras=1, outputs="rgb") if r.get("vram_peak_mb")),
      key=lambda r: r["worlds"],
    )
    if fits:
      bars.append((k, fits[-1]["vram_peak_mb"] / 1024, fits[-1]["worlds"]))
  if not bars:
    return []
  sub = (
    "Device-wide peak (NVML) minus the idle GPU, 512 x 512 px, 512 worlds, 1 camera (else the biggest world count that ran)."
  )
  fig, axs = figure(theme, 1, f"{scene}: GPU memory at 512 worlds", sub)
  ax = axs[0]
  ys = list(range(len(bars)))[::-1]
  for y, (k, gb, w) in zip(ys, bars, strict=True):
    ax.barh([y], [gb], height=0.55, color=colour(theme, k[0]))
    ax.text(gb, y, f"  {gb:.1f} GB" + ("" if w == 512 else f" (at {w} worlds)"), va="center", fontsize=8.5, color=t["ink2"])
  ax.set_yticks(ys, [label(data, *k) for k, _, _ in bars])
  ax.set_xlim(0, max(gb for _, gb, _ in bars) * 1.35)
  ax.grid(axis="y", visible=False)
  ax.set_xlabel("peak VRAM (GB)")
  return save(fig, out, f"vram_headline_{scene}", theme)


def mask(data: dict, scene: str, theme: str, out: Path) -> list[Path]:
  """ms per call against the fraction of active worlds (batch masking); a renderer that renders
  every world: a dashed line at its full-batch ms."""
  recs = [r for r in data.get("mask") or [] if r["scene"] == scene and r.get("status") == "ok" and r.get("skips")]
  if not recs:
    return []
  sub = "512 x 512 px x 512 worlds, 1 camera; the inactive worlds are skipped where the renderer can. Lower is better.\n"
  sub += "Dashed: renderers that render every world whatever the episode state (their full-batch ms)."
  fig, axs = figure(theme, 1, f"{scene}: ms per call vs active worlds", sub)
  ax = axs[0]
  for k in series(data["rows"], scene):
    mine = sorted((r["fraction"] * 100, r["ms_per_frame"]) for r in recs if (r["renderer"], r["mode"]) == k)
    if mine:
      xs, ys = zip(*mine, strict=True)
      ax.plot(xs, ys, color=colour(theme, k[0]), linewidth=2, markersize=5, label=label(data, *k), **style(data, k, scene))
      continue
    full = ok(data["rows"], renderer=k[0], mode=k[1], scene=scene, res=512, worlds=512, cameras=1, outputs="rgb")
    if full:
      dash = "--" if style(data, k, scene)["linestyle"] == "-" else ":"
      ax.plot(
        [10, 100],
        [full[0]["ms_per_frame"]] * 2,
        color=colour(theme, k[0]),
        linewidth=1.5,
        linestyle=dash,
        label=f"{label(data, *k)} (every world)",
      )
  ax.set_xlim(105, 5)
  ax.set_xticks([100, 75, 50, 25, 10])
  ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0f} %"))
  log_y(ax)
  ax.set_xlabel("active worlds")
  ax.set_ylabel("ms per call")
  legend(fig, axs, theme)
  return save(fig, out, f"mask_{scene}", theme)


# Time-to-first-frame categories (common.CATEGORIES) in the categorical order (dataviz slots 1-6:
# adjacent pairs validated; a stack's neighbours are adjacent slots).
STAGES: Final = ("imports", "scene", "accel+upload", "kernels", "first render", "other")
STAGE_LABELS: Final = {
  "imports": "imports",
  "scene": "scene parse + conversion + textures",
  "accel+upload": "acceleration structures + upload",
  "kernels": "kernels (compile, download, pipelines)",
  "first render": "first render",
  "other": "other",
}
STAGE_COLOURS: Final = {
  "light": ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#898781"),
  "dark": ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#898781"),
}


def first_frame(data: dict, scene: str, theme: str, out: Path) -> list[Path]:
  """Stacked bars: each renderer's time to first frame by category, cold and restarted."""
  recs = [r for r in data.get("startup") or [] if r["scene"] == scene and r.get("status") == "ok"]
  if not recs:
    return []
  recs.sort(key=lambda r: (ORDER.index(r["renderer"]) if r["renderer"] in ORDER else 9, r["mode"], r.get("run") != "cold"))
  sub = (
    "Fresh processes: cold (empty caches; raywarp downloads its kernels) and restart (the same caches, warm). Each\n"
    "renderer's phases as far as its API separates them (the table names the merged ones). Lower is better."
  )
  fig, axs = figure(theme, 1, f"{scene}: time to first frame", sub)
  ax, t = axs[0], THEMES[theme]
  ys = list(range(len(recs)))[::-1]
  for y, r in zip(ys, recs, strict=True):
    left = 0.0
    for i, cat in enumerate(STAGES):
      v = r["categories"].get(cat, 0.0)
      if v <= 0:
        continue
      ax.barh([y], [v], left=left, height=0.6, color=STAGE_COLOURS[theme][i], edgecolor=t["surface"], linewidth=1)
      left += v
    ax.text(left, y, f"  {r['total_s']:.1f} s", va="center", fontsize=8.5, color=t["ink2"])
  ax.set_yticks(ys, [f"{label(data, r['renderer'], r['mode'])} · {r.get('run', '')}" for r in recs])
  ax.set_xlim(0, max(r["total_s"] for r in recs) * 1.2)
  ax.grid(axis="y", visible=False)
  ax.set_xlabel("seconds from process launch")
  handles = [plt.Rectangle((0, 0), 1, 1, color=STAGE_COLOURS[theme][i]) for i in range(len(STAGES))]
  leg = fig.legend(
    handles, [STAGE_LABELS[c] for c in STAGES], loc="center left", bbox_to_anchor=(0.995, 0.5), frameon=False, fontsize=9
  )
  for text in leg.get_texts():
    text.set_color(t["ink2"])
  return save(fig, out, f"first_frame_{scene}", theme)


# --- before / after -----------------------------------------------------------------------------


def pairs(data: dict, images: Path, out: Path, res: int = PAIR_RES) -> list[Path]:
  """raywarp's PAIR_REFERENCE image beside every other renderer's, per scene, at `res`."""
  from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

  made: list[Path] = []
  for scene in ("franka", "lab", "lab_usd", "g1_usd"):
    cell = {"scene": scene, "res": res, "worlds": 1, "cameras": 1, "outputs": "rgb"}
    refs = ok(data["rows"], renderer=PAIR_REFERENCE[0], mode=PAIR_REFERENCE[1], **cell)
    if not refs:
      continue
    left = (label(data, *PAIR_REFERENCE), images / refs[0]["image"])
    others = [
      (label(data, r["renderer"], r["mode"]), images / r["image"], f"{r['renderer']}-{r['mode']}")
      for r in ok(data["rows"], **cell)
      if r["renderer"] != PAIR_REFERENCE[0]
    ]
    quality = data.get("quality") or {}
    if scene == "franka" and quality.get("reference") and quality.get("res") == res:
      others.append((f"Mitsuba 3 reference ({quality.get('spp')} spp)", images / quality["reference"], "mitsuba"))
    for name, path, slug in others:
      if not path.is_file() or not left[1].is_file():
        continue
      a, b = (Image.open(p).convert("RGB") for p in (left[1], path))
      if a.size[0] < 256:  # dry runs' tiny images: enlarged, pixels kept
        a, b = (im.resize((256, 256), Image.Resampling.NEAREST) for im in (a, b))
      size = a.size[0]
      bar = max(40, size // 18)
      gap = max(4, size // 128)
      canvas = Image.new("RGB", (2 * size + gap, size + bar), "#fcfcfb")
      canvas.paste(a, (0, bar))
      canvas.paste(b.resize(a.size), (size + gap, bar))
      draw = ImageDraw.Draw(canvas)
      for x, text in ((0, left[0]), (size + gap, name)):
        px = int(bar * 0.5)
        font = ImageFont.load_default(size=px)
        while px > 8 and draw.textlength(text, font=font) > size - bar // 2:  # shrink to fit the panel
          px -= 1
          font = ImageFont.load_default(size=px)
        draw.text((x + bar // 3, bar // 2), text, fill="#0b0b0b", font=font, anchor="lm")
      target = out / "pairs" / f"{scene}_{slug}.png"
      target.parent.mkdir(parents=True, exist_ok=True)
      canvas.save(target)
      made.append(target)
  return made


def main(argv: list[str] | None = None) -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("results", type=Path)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--images", type=Path, default=None, help="the run's OUT (the rows' images): writes the pairs")
  p.add_argument("--pair-res", type=int, default=PAIR_RES, help="the pairs' resolution (the rows of 1 world, 1 camera)")
  a = p.parse_args(argv)
  data = json.loads(a.results.read_text())
  scenes = [
    s for s in ("franka", "lab", "lab_usd", "g1_usd", "showcase", "sponza") if any(r["scene"] == s for r in data["rows"])
  ]
  made: list[Path] = []
  charts: list[Callable[[str, Path], list[Path]]] = [
    lambda th, o: quality_speed(data, th, o),
    lambda th, o: encoder(data, th, o),
  ]
  for s in scenes:
    charts += [
      lambda th, o, s=s: throughput_worlds(data, s, th, o),
      lambda th, o, s=s: throughput_cameras(data, s, th, o),
      lambda th, o, s=s: vram_worlds(data, s, th, o),
      lambda th, o, s=s: launches(data, s, th, o),
      lambda th, o, s=s: vram_headline(data, s, th, o),
      lambda th, o, s=s: mask(data, s, th, o),
      lambda th, o, s=s: first_frame(data, s, th, o),
    ]
  for theme in THEMES:
    for chart in charts:
      made += chart(theme, a.out)
  if a.images is not None:
    made += pairs(data, a.images, a.out, a.pair_res)
  for path in made:
    print(path)
  print(f"{len(made)} files -> {a.out}", flush=True)


if __name__ == "__main__":
  main()
