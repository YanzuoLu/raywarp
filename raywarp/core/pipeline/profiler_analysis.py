"""Advanced profiling analysis: PTX spill & LaunchParams audit, bottleneck advisor, profile diff,
multi-scene fleet sweep, and power-law / cliff scaling reports.

Designed as an acyclic companion imported by `raywarp.core.pipeline.profiler` with zero overhead
when profiling is not active.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import re
import sys
import types
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, final

from raywarp.cache.paths import cache_dir

if TYPE_CHECKING:
  from raywarp.core.kernels.abi.features import Features
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.core.pipeline.profiler import RenderProfile
  from raywarp.core.pipeline.renderer import Renderer
  from raywarp.settings import RenderSettings

_MIB: Final[float] = 1024.0 * 1024.0
# Safety budget strictly below OptiX's 8,192 B constant-memory LaunchParams local-copy cliff.
LAUNCH_PARAMS_BUDGET_BYTES: Final[int] = 7680
OPTIX_PARAMS_HARD_LIMIT_BYTES: Final[int] = 8192

_SEVERITY_RANK: Final[dict[str, int]] = {"high": 0, "medium": 1, "low": 2}

# PTX lexical patterns (run on comment-stripped text).
_PTX_BLOCK_COMMENT: Final = re.compile(r"/\*.*?\*/", re.DOTALL)
_PTX_LINE_COMMENT: Final = re.compile(r"//[^\n]*")
_PTX_FUNC_HEADER: Final = re.compile(r"(?m)^\s*(?:\.visible\s+)?\.(?:entry|func)\b")
_PTX_ENTRY: Final = re.compile(r"(?m)^\s*(?:\.visible\s+)?\.entry\b")
_PTX_LOCAL_ARRAY: Final = re.compile(
  r"\.local(?:\s+\.align\s+\d+)?\s+\.([a-z]+\d+)\s+[\w$.]+\s*\[\s*(\d+)\s*\]"
)
_PTX_LOCAL_SCALAR: Final = re.compile(
  r"\.local(?:\s+\.align\s+\d+)?\s+\.([a-z]+\d+)\s+[\w$.]+\s*;"
)
_PTX_VPRINTF: Final = re.compile(r"\bvprintf\b")
_PTX_CALL_UNI: Final = re.compile(r"\bcall\.uni\b")
_PTX_MAXNREG: Final = re.compile(r"\.maxnreg\s+(\d+)")
_PTX_TYPE_BITS: Final = re.compile(r"^[a-z]+(\d+)$")


def _ptx_elem_bytes(ptx_type: str) -> int:
  """Byte width of a PTX scalar storage type such as `b8`, `u32`, `f64`."""
  match = _PTX_TYPE_BITS.match(ptx_type)
  if match is None:
    return 1
  return max(int(match.group(1)) // 8, 1)


def _strip_ptx_comments(text: str) -> str:
  """Removes `/* ... */` and `// ...` comments from PTX source before lexical inspection."""
  return _PTX_LINE_COMMENT.sub("", _PTX_BLOCK_COMMENT.sub("", text))


def _write_text_if_path(text: str, path: str | Path | None) -> str:
  """Writes `text` to `path` (creating parent dirs) when `path` is provided, and returns `text`."""
  if path is not None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
  return text


def ascii_bar(share: float, *, width: int = 16) -> str:
  """Formats a clamped `[0, 1]` fraction as a compact ASCII progress bar."""
  clamped = min(max(share, 0.0), 1.0)
  filled = round(clamped * width)
  return "[" + "#" * filled + "." * (width - filled) + "]"


# --- PTX / Kernel Spill / LaunchParams Audit -----------------------------------------------------


@final
@dataclasses.dataclass(frozen=True, slots=True)
class LaunchParamsEntry:
  """Byte-size audit of one OptiX `LaunchParams` struct against the constant-memory budget."""

  name: str
  size_bytes: int
  budget_bytes: int = LAUNCH_PARAMS_BUDGET_BYTES
  hard_limit_bytes: int = OPTIX_PARAMS_HARD_LIMIT_BYTES

  @property
  def within_budget(self) -> bool:
    """Whether `size_bytes <= budget_bytes`."""
    return self.size_bytes <= self.budget_bytes

  @property
  def headroom_bytes(self) -> int:
    """Remaining bytes before hitting `budget_bytes` (negative if over budget)."""
    return self.budget_bytes - self.size_bytes

  def to_dict(self) -> dict[str, object]:
    """Serialises this `LaunchParams` entry into a JSON-compatible dictionary."""
    return {
      "name": self.name,
      "size_bytes": self.size_bytes,
      "budget_bytes": self.budget_bytes,
      "hard_limit_bytes": self.hard_limit_bytes,
      "within_budget": self.within_budget,
      "headroom_bytes": self.headroom_bytes,
    }


@final
@dataclasses.dataclass(frozen=True, slots=True)
class PtxModuleReport:
  """Static spill, indirect-call, and register-hint report for one OptiX PTX module."""

  name: str
  ptx_bytes: int
  local_bytes: int
  max_func_local_bytes: int
  vprintf_count: int
  call_uni_count: int
  entry_count: int = 0
  max_registers: int | None = None
  cache_status: str = "memory_hit"

  @property
  def ptx_kb(self) -> float:
    """PTX size in KiB."""
    return self.ptx_bytes / 1024.0

  @property
  def is_clean(self) -> bool:
    """Whether the module has 0 B `.local` spill, 0 `vprintf`, and 0 `call.uni`."""
    return self.local_bytes == 0 and self.vprintf_count == 0 and self.call_uni_count == 0

  def to_dict(self) -> dict[str, object]:
    """Serialises this PTX module report into a JSON-compatible dictionary."""
    return {
      "name": self.name,
      "ptx_bytes": self.ptx_bytes,
      "ptx_kb": self.ptx_kb,
      "local_bytes": self.local_bytes,
      "max_func_local_bytes": self.max_func_local_bytes,
      "vprintf_count": self.vprintf_count,
      "call_uni_count": self.call_uni_count,
      "entry_count": self.entry_count,
      "max_registers": self.max_registers,
      "cache_status": self.cache_status,
      "is_clean": self.is_clean,
    }

  @classmethod
  def from_dict(cls, data: Mapping[str, object]) -> PtxModuleReport:
    """Reconstructs a `PtxModuleReport` from a serialised dictionary."""
    max_reg = data.get("max_registers")
    return cls(
      name=str(data["name"]),
      ptx_bytes=int(data["ptx_bytes"]),  # type: ignore[arg-type]
      local_bytes=int(data["local_bytes"]),  # type: ignore[arg-type]
      max_func_local_bytes=int(data.get("max_func_local_bytes", data["local_bytes"])),  # type: ignore[arg-type]
      vprintf_count=int(data["vprintf_count"]),  # type: ignore[arg-type]
      call_uni_count=int(data["call_uni_count"]),  # type: ignore[arg-type]
      entry_count=int(data.get("entry_count", 0)),  # type: ignore[arg-type]
      max_registers=None if max_reg is None else int(max_reg),  # type: ignore[arg-type]
      cache_status=str(data.get("cache_status", "unknown")),
    )


@final
@dataclasses.dataclass(frozen=True, slots=True)
class PtxAudit:
  """Combined OptiX PTX spill audit and `LaunchParams` constant-memory budget report."""

  available: bool
  status: str
  launch_params: tuple[LaunchParamsEntry, ...] = ()
  modules: tuple[PtxModuleReport, ...] = ()

  @property
  def total_local_bytes(self) -> int:
    """Sum of `.local` stack spill bytes across all audited PTX modules."""
    return sum(m.local_bytes for m in self.modules)

  @property
  def total_vprintf(self) -> int:
    """Total `vprintf` occurrences across all audited PTX modules."""
    return sum(m.vprintf_count for m in self.modules)

  @property
  def total_call_uni(self) -> int:
    """Total `call.uni` indirect calls across all audited PTX modules."""
    return sum(m.call_uni_count for m in self.modules)

  @property
  def all_clean(self) -> bool:
    """Whether every audited PTX module is clean and every `LaunchParams` fits its budget."""
    return all(m.is_clean for m in self.modules) and all(lp.within_budget for lp in self.launch_params)

  def to_dict(self) -> dict[str, object]:
    """Serialises this PTX audit into a JSON-compatible dictionary."""
    return {
      "available": self.available,
      "status": self.status,
      "all_clean": self.all_clean,
      "total_local_bytes": self.total_local_bytes,
      "total_vprintf": self.total_vprintf,
      "total_call_uni": self.total_call_uni,
      "launch_params": [lp.to_dict() for lp in self.launch_params],
      "modules": [m.to_dict() for m in self.modules],
    }

  @classmethod
  def from_dict(cls, data: Mapping[str, object]) -> PtxAudit:
    """Reconstructs a `PtxAudit` from a serialised dictionary."""
    raw_lps = data.get("launch_params", ())
    raw_mods = data.get("modules", ())
    lps = tuple(
      LaunchParamsEntry(
        name=str(lp["name"]),
        size_bytes=int(lp["size_bytes"]),
        budget_bytes=int(lp.get("budget_bytes", LAUNCH_PARAMS_BUDGET_BYTES)),
        hard_limit_bytes=int(lp.get("hard_limit_bytes", OPTIX_PARAMS_HARD_LIMIT_BYTES)),
      )
      for lp in raw_lps  # type: ignore[union-attr]
    )
    mods = tuple(PtxModuleReport.from_dict(m) for m in raw_mods)  # type: ignore[union-attr]
    return cls(
      available=bool(data.get("available", bool(mods))),
      status=str(data.get("status", "")),
      launch_params=lps,
      modules=mods,
    )

  def summary(self) -> str:
    """Formats a human-readable `LaunchParams` + PTX spill audit table."""
    lines = [f"PTX & LaunchParams Audit ({self.status})"]
    if self.launch_params:
      lines.append(f"{'LaunchParams Struct':<24} {'Size (B)':>10} {'Budget (B)':>11} {'Headroom':>10} {'Status':>8}")
      lines.append("-" * 67)
      for lp in self.launch_params:
        status = "OK" if lp.within_budget else "OVER"
        lines.append(
          f"{lp.name:<24} {lp.size_bytes:>10,d} {lp.budget_bytes:>11,d} {lp.headroom_bytes:>+10,d} {status:>8}"
        )
    if self.modules:
      lines.append("")
      lines.append(
        f"{'PTX Module':<26} {'Size (KiB)':>10} {'.local (B)':>10} {'vprintf':>8} {'call.uni':>9} {'Cache':>11}"
      )
      lines.append("-" * 78)
      for m in self.modules:
        lines.append(
          f"{m.name:<26} {m.ptx_kb:>10.1f} {m.local_bytes:>10,d} {m.vprintf_count:>8d} "
          f"{m.call_uni_count:>9d} {m.cache_status:>11}"
        )
    else:
      lines.append("  No compiled or cached OptiX PTX modules found.")
    return "\n".join(lines)

  def __str__(self) -> str:
    """Returns the formatted PTX & LaunchParams audit summary."""
    return self.summary()


def analyze_ptx(ptx: bytes | str, name: str, *, cache_status: str = "memory_hit") -> PtxModuleReport:
  """Statically analyses one PTX blob for `.local` spills, `vprintf`, `call.uni`, and size."""
  if isinstance(ptx, bytes):
    ptx_bytes = len(ptx)
    text = ptx.decode("utf-8", errors="ignore")
  else:
    text = ptx
    ptx_bytes = len(ptx.encode("utf-8"))
  clean = _strip_ptx_comments(text)

  def _local_bytes_in(chunk: str) -> int:
    total = 0
    for m in _PTX_LOCAL_ARRAY.finditer(chunk):
      total += _ptx_elem_bytes(m.group(1)) * int(m.group(2))
    for m in _PTX_LOCAL_SCALAR.finditer(chunk):
      total += _ptx_elem_bytes(m.group(1))
    return total

  # Split by function/entry headers to compute both module-total and max per-function spill bytes.
  starts = [m.start() for m in _PTX_FUNC_HEADER.finditer(clean)]
  if not starts:
    total_local = _local_bytes_in(clean)
    max_func_local = total_local
  else:
    total_local = _local_bytes_in(clean[: starts[0]])
    max_func_local = total_local
    for idx, start in enumerate(starts):
      end = starts[idx + 1] if idx + 1 < len(starts) else len(clean)
      fn_local = _local_bytes_in(clean[start:end])
      total_local += fn_local
      if fn_local > max_func_local:
        max_func_local = fn_local

  vprintf_count = len(_PTX_VPRINTF.findall(clean))
  call_uni_count = len(_PTX_CALL_UNI.findall(clean))
  entry_count = len(_PTX_ENTRY.findall(clean))
  reg_matches = [int(m.group(1)) for m in _PTX_MAXNREG.finditer(clean)]
  max_registers = max(reg_matches) if reg_matches else None

  return PtxModuleReport(
    name=name,
    ptx_bytes=ptx_bytes,
    local_bytes=total_local,
    max_func_local_bytes=max_func_local,
    vprintf_count=vprintf_count,
    call_uni_count=call_uni_count,
    entry_count=entry_count,
    max_registers=max_registers,
    cache_status=cache_status,
  )


def _inspect_launch_params() -> tuple[LaunchParamsEntry, ...]:
  """Measures byte sizes of all OptiX `LaunchParams` structs without requiring CUDA."""
  entries: list[LaunchParamsEntry] = []
  specs = (
    ("raywarp.core.trace.optix.device.thin_programs", "ThinLaunchParams", "thin_params_size"),
    ("raywarp.core.trace.optix.device.thin_fast_programs", "FastLaunchParams", "fast_params_size"),
    ("raywarp.core.trace.optix.device.thin_fast_rich_programs", "RichLaunchParams", "rich_params_size"),
  )
  for mod_name, struct_name, fn_name in specs:
    try:
      mod = __import__(mod_name, fromlist=[fn_name])
      fn = getattr(mod, fn_name, None)
      if callable(fn):
        size = int(fn())
        entries.append(
          LaunchParamsEntry(
            name=struct_name,
            size_bytes=size,
            budget_bytes=LAUNCH_PARAMS_BUDGET_BYTES,
            hard_limit_bytes=OPTIX_PARAMS_HARD_LIMIT_BYTES,
          )
        )
    except Exception:  # noqa: BLE001 (graceful when optional OptiX device module cannot import)
      continue
  return tuple(entries)


def profile_ptx(
  renderer: object | None = None,
  *,
  include_disk_cache: bool = True,
) -> PtxAudit:
  """Inspects loaded and cached OptiX PTX modules and `LaunchParams` struct budgets.

  Never fails on CPU or non-OptiX setups: returns `PtxAudit(available=False, ...)` with
  `LaunchParams` struct sizes still populated.
  """
  del renderer  # Reserved for future per-renderer active-module filtering.
  launch_params = _inspect_launch_params()
  reports: list[PtxModuleReport] = []
  seen_names: set[str] = set()

  # 1. Inspect in-memory OptiX PTX caches if `thin_optix` is loaded in this process.
  optix_mod = sys.modules.get("raywarp.core.trace.optix.thin_optix")
  if isinstance(optix_mod, types.ModuleType):
    cache_specs = (
      ("_THIN_PTX_CACHE", lambda k: f"thin_wavefront(sm_{k})"),
      ("_FAST_PTX_CACHE", lambda k: f"thin_fast(sm_{k})"),
      ("_FAST_ALPHA_PTX_CACHE", lambda k: f"thin_fast_alpha(sm_{k})"),
      ("_RICH_PTX_CACHE", lambda k: f"thin_fast_rich_{k[1]}(sm_{k[0]})"),
    )
    for attr, fmt in cache_specs:
      cache = getattr(optix_mod, attr, None)
      if isinstance(cache, Mapping):
        for key, ptx_bytes in cache.items():
          if isinstance(ptx_bytes, bytes) and ptx_bytes:
            label = fmt(key)
            if label not in seen_names:
              seen_names.add(label)
              reports.append(analyze_ptx(ptx_bytes, label, cache_status="memory_hit"))

  # 2. Inspect disk-cached PTX files under `$RAYWARP_CACHE_DIR/ptx/` when enabled.
  if include_disk_cache:
    root = cache_dir()
    ptx_dir = root / "ptx" if root is not None else None
    if ptx_dir is not None and ptx_dir.is_dir():
      for ptx_file in sorted(ptx_dir.glob("*.ptx")):
        label = ptx_file.stem
        if label in seen_names:
          continue
        try:
          raw = ptx_file.read_bytes()
        except OSError:
          continue
        if raw:
          seen_names.add(label)
          reports.append(analyze_ptx(raw, label, cache_status="disk_hit"))

  reports.sort(key=lambda r: (r.cache_status != "memory_hit", r.name))
  if reports:
    clean_tag = "all clean" if all(r.is_clean for r in reports) else "spills/calls detected"
    status = f"{len(reports)} PTX module(s) inspected ({clean_tag})"
    return PtxAudit(available=True, status=status, launch_params=launch_params, modules=tuple(reports))
  return PtxAudit(
    available=False,
    status="OptiX PTX unavailable on this device/cache (CPU or cold cache)",
    launch_params=launch_params,
    modules=(),
  )


# --- Actionable Bottleneck Advisor ---------------------------------------------------------------


@final
@dataclasses.dataclass(frozen=True, slots=True)
class Recommendation:
  """One ranked, actionable performance or VRAM tuning recommendation."""

  severity: Literal["high", "medium", "low"]
  category: str
  title: str
  detail: str
  action: str
  impact_estimate: str = ""

  def one_liner(self) -> str:
    """Compact single-line summary for terminal output and `profile.hints`."""
    tag = self.severity.upper()
    est = f" [{self.impact_estimate}]" if self.impact_estimate else ""
    return f"[{tag}] {self.title}: {self.detail} -> {self.action}{est}"

  def to_dict(self) -> dict[str, object]:
    """Serialises this recommendation into a JSON-compatible dictionary."""
    return {
      "severity": self.severity,
      "category": self.category,
      "title": self.title,
      "detail": self.detail,
      "action": self.action,
      "impact_estimate": self.impact_estimate,
    }

  @classmethod
  def from_dict(cls, data: Mapping[str, object]) -> Recommendation:
    """Reconstructs a `Recommendation` from a serialised dictionary."""
    sev = str(data.get("severity", "medium"))
    severity: Literal["high", "medium", "low"] = sev if sev in ("high", "medium", "low") else "medium"  # type: ignore[assignment]
    return cls(
      severity=severity,
      category=str(data.get("category", "general")),
      title=str(data["title"]),
      detail=str(data["detail"]),
      action=str(data["action"]),
      impact_estimate=str(data.get("impact_estimate", "")),
    )


def _fmt_mem(nbytes: int) -> str:
  """Human-readable MiB or GiB string."""
  mib = nbytes / _MIB
  if mib >= 1024.0:
    return f"{mib / 1024.0:.2f} GiB"
  return f"{mib:.1f} MiB"


def advise_profile(  # noqa: C901, PLR0915 (synthesises ranked tuning advice across subsystems)
  profile: RenderProfile,
  *,
  settings: RenderSettings | None = None,
  features: Features | None = None,
  scene: GpuScene[Any] | None = None,
) -> tuple[Recommendation, ...]:
  """Synthesises concrete, ranked tuning recommendations from a `RenderProfile`."""
  recs: list[Recommendation] = []
  total_ms = profile.total_ms
  attr_map = {a.name: a for a in profile.attribution}
  vram_cats = profile.memory.detailed_categories()
  vram_total = max(profile.memory.total_bytes, 1)

  # 1. Execution tier & Wavefront fallback cliffs
  disp = profile.dispatch
  if disp is not None and disp.is_wavefront_fallback and disp.fallback_reasons:
    reasons = disp.fallback_reasons
    joined = ", ".join(reasons)
    if any(r == "unlit" for r in reasons):
      recs.append(
        Recommendation(
          severity="high",
          category="dispatch",
          title="Unlit shading triggered Wavefront fallback",
          detail="surfaces.shading='unlit' currently falls back from inline fast to multi-stage Wavefront.",
          action="Compare against unshadowed PBR (shadows.enabled=False, reflections.enabled=False) on inline_fast.",
          impact_estimate="up to 2-4x faster",
        )
      )
    budget_reasons = [r for r in reasons if r.startswith("shadow_budget")]
    if budget_reasons:
      recs.append(
        Recommendation(
          severity="high",
          category="dispatch",
          title="Shadow caster budget triggered Wavefront fallback",
          detail=f"Wavefront fallback triggered by {budget_reasons[0]}.",
          action="Set shadows.max_casters=None (uncapped) or >= scene caster count to stay on inline_fast/inline_rich.",
          impact_estimate="up to 2x faster",
        )
      )
    other_fb = [r for r in reasons if r != "unlit" and not r.startswith("shadow_budget")]
    if other_fb:
      recs.append(
        Recommendation(
          severity="high" if disp.backend == "optix" else "medium",
          category="dispatch",
          title="Wavefront fallback active",
          detail=f"Inline fast/rich was disqualified by: {', '.join(other_fb)} (all reasons: {joined}).",
          action="Disable or simplify the listed feature(s) if maximum inline throughput is required.",
          impact_estimate="1.5-4x potential speedup",
        )
      )

  # 2. Feature-level frame-time hotspots (ablation or pass buckets)
  soft_pen = attr_map.get("soft_penumbra")
  if soft_pen is not None and soft_pen.share >= 0.20 and soft_pen.ms > 0.0:
    recs.append(
      Recommendation(
        severity="high" if soft_pen.share >= 0.30 else "medium",
        category="time",
        title="Soft Penumbra dominates frame time",
        detail=f"Soft Penumbra accounts for {soft_pen.share * 100.0:.1f}% ({soft_pen.ms:.2f} ms).",
        action="Set shadows.filter='off' (or shadows.samples=1) if soft contact shadows are not critical.",
        impact_estimate=f"saves ~{soft_pen.ms:.2f} ms/frame",
      )
    )

  hard_sh = attr_map.get("hard_shadows")
  if hard_sh is not None and hard_sh.share >= 0.20 and hard_sh.ms > 0.0:
    recs.append(
      Recommendation(
        severity="medium",
        category="time",
        title="Hard Shadows take a large share of frame time",
        detail=f"Hard Shadows account for {hard_sh.share * 100.0:.1f}% ({hard_sh.ms:.2f} ms).",
        action="Disable cast_shadow on secondary fill lights or set shadows.enabled=False for RL training.",
        impact_estimate=f"saves up to {hard_sh.ms:.2f} ms/frame",
      )
    )

  cao = attr_map.get("contact_ao")
  taa = attr_map.get("taa_and_display")
  cao_ms = cao.ms if cao is not None else 0.0
  taa_ms = taa.ms if taa is not None else 0.0
  cao_share = cao.share if cao is not None else 0.0
  taa_share = taa.share if taa is not None else 0.0
  if (cao_share + taa_share) >= 0.25 and (cao_ms + taa_ms) > 0.0:
    comb_pct = (cao_share + taa_share) * 100.0
    recs.append(
      Recommendation(
        severity="high" if comb_pct >= 35.0 else "medium",
        category="time",
        title="Contact AO + TAA/Display dominate frame time",
        detail=f"Contact AO + TAA/Display account for {comb_pct:.1f}% ({cao_ms + taa_ms:.2f} ms).",
        action="Set lighting.contact_ao=0.0 and/or aa.mode='none', or enable Neural TSR (aa.scale=0.5, aa.tsr='neural').",
        impact_estimate="1.5-2.3x faster",
      )
    )
  elif "imaging_and_post" in attr_map and attr_map["imaging_and_post"].share >= 0.30:
    img_a = attr_map["imaging_and_post"]
    recs.append(
      Recommendation(
        severity="medium",
        category="time",
        title="Post-processing & display take a large share",
        detail=f"Imaging/post stages account for {img_a.share * 100.0:.1f}% ({img_a.ms:.2f} ms).",
        action="Run r.profile(attribute=True) to separate Contact AO, TAA, Bloom, and SVGF costs.",
      )
    )

  refl = attr_map.get("reflections")
  glass = attr_map.get("glass_transmission")
  rg_ms = (refl.ms if refl is not None else 0.0) + (glass.ms if glass is not None else 0.0)
  rg_share = (refl.share if refl is not None else 0.0) + (glass.share if glass is not None else 0.0)
  if rg_share >= 0.25 and rg_ms > 0.0:
    recs.append(
      Recommendation(
        severity="high" if rg_share >= 0.40 else "medium",
        category="time",
        title="Reflections & Glass dominate frame time",
        detail=f"Reflections + Glass transmission account for {rg_share * 100.0:.1f}% ({rg_ms:.2f} ms).",
        action=(
          "Disable reflections.enabled=False or transparency.enabled=False when exact bounce layers are unneeded."
        ),
        impact_estimate=f"saves up to {rg_ms:.2f} ms/frame",
      )
    )

  svgf = attr_map.get("svgf")
  if svgf is not None and svgf.share >= 0.15 and svgf.ms > 0.0:
    recs.append(
      Recommendation(
        severity="high",
        category="time",
        title="SVGF denoiser adds substantial latency",
        detail=f"SVGF denoising accounts for {svgf.share * 100.0:.1f}% ({svgf.ms:.2f} ms) and forces Wavefront fallback.",
        action="Set post.denoiser='off' and rely on TAA or Neural TSR for interactive frame rates.",
        impact_estimate=f"saves ~{svgf.ms:.2f} ms/frame",
      )
    )

  # 3. Host launch overhead (eager vs CUDA graph)
  if profile.host_overhead_ms is not None and total_ms > 0.0:
    ovhd = profile.host_overhead_ms
    ovhd_share = ovhd / total_ms
    if ovhd >= 0.30 and ovhd_share >= 0.20:
      recs.append(
        Recommendation(
          severity="high" if ovhd_share >= 0.40 else "medium",
          category="launch",
          title="High eager host launch overhead",
          detail=f"Host launch overhead is {ovhd:.2f} ms ({ovhd_share * 100.0:.1f}% of eager frame time).",
          action="Capture the render (or physics+render+policy loop) with r.capture() CUDA Graphs.",
          impact_estimate=f"saves ~{ovhd:.2f} ms/frame",
        )
      )

  # 4. VRAM category hotspots
  rq_bytes = vram_cats.get("refl_glass_queues", 0)
  rq_share = rq_bytes / vram_total
  if rq_share >= 0.30 and rq_bytes >= 256 * int(_MIB):
    recs.append(
      Recommendation(
        severity="high" if rq_bytes >= 1024 * int(_MIB) else "medium",
        category="vram",
        title="Reflection/Glass queues dominate VRAM",
        detail=f"Reflection/Glass queues consume {_fmt_mem(rq_bytes)} ({rq_share * 100.0:.1f}% VRAM).",
        action="Use RenderSettings.fast() or set reflections.enabled=False and transparency.enabled=False on large batches.",
        impact_estimate=f"saves ~{_fmt_mem(rq_bytes)}",
      )
    )

  tex_bytes = vram_cats.get("textures", 0)
  tex_share = tex_bytes / vram_total
  tex_uncompressed = True
  if scene is not None:
    tex_storage = getattr(scene, "texture_storage", None)
    if tex_storage is not None and getattr(tex_storage, "compression", "none") != "none":
      tex_uncompressed = False
  if tex_uncompressed and tex_share >= 0.35 and tex_bytes >= 128 * int(_MIB):
    recs.append(
      Recommendation(
        severity="high" if tex_bytes >= 512 * int(_MIB) else "medium",
        category="vram",
        title="Uncompressed textures dominate VRAM",
        detail=f"Uncompressed textures consume {_fmt_mem(tex_bytes)} ({tex_share * 100.0:.1f}% VRAM).",
        action="Upload with SceneOptions(textures=TextureStorage(compression='auto')) for hardware BC7/BC5 compression.",
        impact_estimate=f"saves ~{_fmt_mem(int(tex_bytes * 0.70))} (~70%)",
      )
    )

  hist_bytes = vram_cats.get("taa_tsr_history", 0)
  hist_share = hist_bytes / vram_total
  if hist_share >= 0.25 and hist_bytes >= 256 * int(_MIB):
    recs.append(
      Recommendation(
        severity="medium",
        category="vram",
        title="Temporal TAA/TSR history uses significant VRAM",
        detail=f"Temporal history buffers consume {_fmt_mem(hist_bytes)} ({hist_share * 100.0:.1f}% VRAM).",
        action="Set aa.mode='none' when training RL batches that do not need temporal anti-aliasing.",
        impact_estimate=f"saves ~{_fmt_mem(hist_bytes)}",
      )
    )

  pen_bytes = vram_cats.get("penumbra_bufs", 0)
  pen_share = pen_bytes / vram_total
  if pen_share >= 0.15 and pen_bytes >= 256 * int(_MIB):
    recs.append(
      Recommendation(
        severity="medium",
        category="vram",
        title="Penumbra filter buffers use significant VRAM",
        detail=f"Penumbra buffers consume {_fmt_mem(pen_bytes)} ({pen_share * 100.0:.1f}% VRAM).",
        action="Switch shadows.filter='off' to release the 12 B/px penumbra scratch buffers.",
        impact_estimate=f"saves ~{_fmt_mem(pen_bytes)}",
      )
    )

  # 5. AOV-only outputs with shading/lighting still active
  if settings is not None:
    out = settings.outputs
    has_color = out.rgb is not None or out.hdr is not None or out.luminance is not None
    has_gbuf_aovs = any(
      getattr(out, k, None) is not None for k in ("albedo", "normal", "roughness", "metallic", "position", "uv")
    )
    lighting_on = settings.shadows.enabled or settings.reflections.enabled or settings.gi.enabled
    if not has_color and has_gbuf_aovs and lighting_on:
      recs.append(
        Recommendation(
          severity="high",
          category="time",
          title="AOV-only outputs with lighting still enabled",
          detail="G-buffer AOV outputs are requested without rgb/hdr/luminance while shadows/reflections/GI remain on.",
          action="Disable shadows.enabled=False, reflections.enabled=False, gi.enabled=False for pure G-buffer passes.",
          impact_estimate="2-10x faster AOV passes",
        )
      )

  # 6. PTX spill & LaunchParams budget checks
  if profile.ptx is not None:
    for lp in profile.ptx.launch_params:
      if not lp.within_budget:
        recs.append(
          Recommendation(
            severity="high",
            category="ptx",
            title=f"{lp.name} exceeds LaunchParams budget",
            detail=(
            f"{lp.name} is {lp.size_bytes:,d} B vs {lp.budget_bytes:,d} B budget "
            f"({lp.hard_limit_bytes:,d} B OptiX cliff)."
          ),
            action="Move cold table pointers into an indirection buffer so LaunchParams stays <= 7,680 B.",
          )
        )
    for mod in profile.ptx.modules:
      if not mod.is_clean:
        issues: list[str] = []
        if mod.local_bytes > 0:
          issues.append(f".local={mod.local_bytes} B")
        if mod.vprintf_count > 0:
          issues.append(f"vprintf={mod.vprintf_count}")
        if mod.call_uni_count > 0:
          issues.append(f"call.uni={mod.call_uni_count}")
        recs.append(
          Recommendation(
            severity="high",
            category="ptx",
            title=f"PTX spill or indirect call in {mod.name}",
            detail=f"Detected {', '.join(issues)} in {mod.name}.",
            action="Eliminate local array indexing / device prints / uninlined calls to restore 0 B .local spill.",
          )
        )

  # Suppress unused parameter warning while keeping extension point clean.
  del features
  recs.sort(key=lambda r: (_SEVERITY_RANK[r.severity], r.category, r.title))
  return tuple(recs)


# --- Before / After Profile Diff -----------------------------------------------------------------


@final
@dataclasses.dataclass(frozen=True, slots=True)
class DeltaRow:
  """One before-vs-after metric delta row."""

  name: str
  before: float
  after: float
  delta: float
  delta_pct: float | None
  unit: str = "ms"

  def to_dict(self) -> dict[str, object]:
    """Serialises this delta row into a JSON-compatible dictionary."""
    return {
      "name": self.name,
      "before": self.before,
      "after": self.after,
      "delta": self.delta,
      "delta_pct": self.delta_pct,
      "unit": self.unit,
    }


@final
@dataclasses.dataclass(frozen=True, slots=True)
class PtxDeltaRow:
  """One before-vs-after PTX `.local` spill delta row."""

  name: str
  before_local_bytes: int
  after_local_bytes: int
  delta_local_bytes: int

  def to_dict(self) -> dict[str, object]:
    """Serialises this PTX spill delta row into a JSON-compatible dictionary."""
    return {
      "name": self.name,
      "before_local_bytes": self.before_local_bytes,
      "after_local_bytes": self.after_local_bytes,
      "delta_local_bytes": self.delta_local_bytes,
    }


@final
@dataclasses.dataclass(frozen=True, slots=True)
class ProfileDiff:
  """Structured before/after comparison of two `RenderProfile` snapshots."""

  before_label: str
  after_label: str
  total_before_ms: float
  total_after_ms: float
  delta_ms: float
  delta_pct: float | None
  speedup: float
  launches_before: int
  launches_after: int
  launches_delta: int
  tier_before: str | None
  tier_after: str | None
  fallback_added: tuple[str, ...]
  fallback_removed: tuple[str, ...]
  pass_deltas: tuple[DeltaRow, ...]
  attribution_deltas: tuple[DeltaRow, ...]
  vram_deltas: tuple[DeltaRow, ...]
  ptx_spill_deltas: tuple[PtxDeltaRow, ...]

  def to_dict(self) -> dict[str, object]:
    """Serialises the profile diff into a JSON-compatible dictionary."""
    return {
      "before_label": self.before_label,
      "after_label": self.after_label,
      "total_before_ms": self.total_before_ms,
      "total_after_ms": self.total_after_ms,
      "delta_ms": self.delta_ms,
      "delta_pct": self.delta_pct,
      "speedup": self.speedup,
      "launches_before": self.launches_before,
      "launches_after": self.launches_after,
      "launches_delta": self.launches_delta,
      "tier_before": self.tier_before,
      "tier_after": self.tier_after,
      "fallback_added": list(self.fallback_added),
      "fallback_removed": list(self.fallback_removed),
      "pass_deltas": [r.to_dict() for r in self.pass_deltas],
      "attribution_deltas": [r.to_dict() for r in self.attribution_deltas],
      "vram_deltas": [r.to_dict() for r in self.vram_deltas],
      "ptx_spill_deltas": [r.to_dict() for r in self.ptx_spill_deltas],
    }

  def to_json(self, path: str | Path | None = None, *, indent: int = 2) -> str:
    """Serialises this diff to JSON and optionally writes it to `path`."""
    return _write_text_if_path(json.dumps(self.to_dict(), indent=indent), path)

  def summary(self) -> str:
    """Formats a terminal-friendly before/after delta table."""
    pct_s = f"{self.delta_pct:+.1f}%" if self.delta_pct is not None else "n/a"
    lines = [
      f"Profile Diff: {self.before_label} -> {self.after_label}",
      f"  Total frame time : {self.total_before_ms:.3f} ms -> {self.total_after_ms:.3f} ms "
      f"({self.delta_ms:+.3f} ms, {pct_s}, {self.speedup:.2f}x)",
      f"  Launches / frame : {self.launches_before} -> {self.launches_after} ({self.launches_delta:+d})",
    ]
    if self.tier_before is not None or self.tier_after is not None:
      lines.append(f"  Execution tier   : {self.tier_before or 'n/a'} -> {self.tier_after or 'n/a'}")
    if self.fallback_added:
      lines.append(f"  Fallback ADDED   : {', '.join(self.fallback_added)}")
    if self.fallback_removed:
      lines.append(f"  Fallback REMOVED : {', '.join(self.fallback_removed)}")

    def _add_rows(title: str, rows: tuple[DeltaRow, ...]) -> None:
      if not rows:
        return
      unit = rows[0].unit
      lines.append("")
      lines.append(f"{title:<22} {'Before':>10} {'After':>10} {'Delta':>10} {'Delta %':>9}  ({unit})")
      lines.append("-" * 68)
      for r in rows:
        dp = f"{r.delta_pct:+.1f}%" if r.delta_pct is not None else "n/a"
        lines.append(f"{r.name:<22} {r.before:>10.3f} {r.after:>10.3f} {r.delta:>+10.3f} {dp:>9}")

    _add_rows("Pass Stage", self.pass_deltas)
    _add_rows("Feature Attribution", self.attribution_deltas)
    _add_rows("VRAM Category", self.vram_deltas)

    if self.ptx_spill_deltas:
      lines.append("")
      lines.append(f"{'PTX Module':<26} {'Before (B)':>11} {'After (B)':>11} {'Delta (B)':>11}")
      lines.append("-" * 63)
      for p in self.ptx_spill_deltas:
        lines.append(
          f"{p.name:<26} {p.before_local_bytes:>11,d} {p.after_local_bytes:>11,d} {p.delta_local_bytes:>+11,d}"
        )
    return "\n".join(lines)

  def to_markdown(self, path: str | Path | None = None) -> str:
    """Formats a GitHub-Flavored Markdown comparison table and optionally writes it to `path`."""
    pct_s = f"{self.delta_pct:+.1f}%" if self.delta_pct is not None else "n/a"
    lines = [
      f"## Profile Diff: `{self.before_label}` -> `{self.after_label}`",
      "",
      f"- **Frame Time:** `{self.total_before_ms:.3f} ms` -> `{self.total_after_ms:.3f} ms` "
      f"(`{self.delta_ms:+.3f} ms`, `{pct_s}`, **`{self.speedup:.2f}x`**)",
      f"- **Launches:** `{self.launches_before}` -> `{self.launches_after}` (`{self.launches_delta:+d}`)",
    ]
    if self.tier_before is not None or self.tier_after is not None:
      lines.append(f"- **Tier:** `{self.tier_before or 'n/a'}` -> `{self.tier_after or 'n/a'}`")
    if self.fallback_added:
      lines.append(f"- **Fallback Added:** `{', '.join(self.fallback_added)}`")
    if self.fallback_removed:
      lines.append(f"- **Fallback Removed:** `{', '.join(self.fallback_removed)}`")

    def _md_table(heading: str, rows: tuple[DeltaRow, ...]) -> None:
      if not rows:
        return
      unit = rows[0].unit
      lines.extend(
        ["", f"### {heading} ({unit})", "", "| Name | Before | After | Delta | Delta % |", "|---|---:|---:|---:|---:|"]
      )
      for r in rows:
        dp = f"{r.delta_pct:+.1f}%" if r.delta_pct is not None else "n/a"
        lines.append(f"| `{r.name}` | {r.before:.3f} | {r.after:.3f} | {r.delta:+.3f} | {dp} |")

    _md_table("Passes", self.pass_deltas)
    _md_table("Feature Attribution", self.attribution_deltas)
    _md_table("VRAM Breakdown", self.vram_deltas)
    if self.ptx_spill_deltas:
      lines.extend(
        ["", "### PTX `.local` Spill (B)", "", "| Module | Before (B) | After (B) | Delta (B) |", "|---|---:|---:|---:|"]
      )
      for p in self.ptx_spill_deltas:
        lines.append(f"| `{p.name}` | {p.before_local_bytes:,d} | {p.after_local_bytes:,d} | {p.delta_local_bytes:+,d} |")
    return _write_text_if_path("\n".join(lines) + "\n", path)

  def __str__(self) -> str:
    """Returns the formatted terminal diff summary."""
    return self.summary()


def _delta_row(name: str, before: float, after: float, unit: str) -> DeltaRow:
  delta = after - before
  delta_pct = (delta / before * 100.0) if abs(before) > 1e-12 else None
  return DeltaRow(name=name, before=before, after=after, delta=delta, delta_pct=delta_pct, unit=unit)


def compare_profiles(
  before: RenderProfile,
  after: RenderProfile,
  *,
  before_label: str = "before",
  after_label: str = "after",
) -> ProfileDiff:
  """Computes a structured before/after delta report between two `RenderProfile` objects."""
  t0, t1 = before.total_ms, after.total_ms
  d_ms = t1 - t0
  d_pct = (d_ms / t0 * 100.0) if t0 > 1e-12 else None
  speedup = (t0 / t1) if t1 > 1e-12 else 0.0

  # Pass deltas
  b_pass = {p.name: p.ms for p in before.passes}
  a_pass = {p.name: p.ms for p in after.passes}
  pass_names = list(dict.fromkeys([*b_pass.keys(), *a_pass.keys()]))
  pass_deltas = tuple(_delta_row(k, b_pass.get(k, 0.0), a_pass.get(k, 0.0), "ms") for k in pass_names)

  # Feature attribution deltas
  b_attr = {a.name: a.ms for a in before.attribution}
  a_attr = {a.name: a.ms for a in after.attribution}
  attr_names = list(dict.fromkeys([*b_attr.keys(), *a_attr.keys()]))
  attr_deltas = tuple(_delta_row(k, b_attr.get(k, 0.0), a_attr.get(k, 0.0), "ms") for k in attr_names)

  # VRAM deltas (detailed 10 categories + TOTAL in MiB)
  b_vram = before.memory.detailed_categories()
  a_vram = after.memory.detailed_categories()
  vram_names = list(dict.fromkeys([*b_vram.keys(), *a_vram.keys()]))
  vram_rows = [_delta_row(k, b_vram.get(k, 0) / _MIB, a_vram.get(k, 0) / _MIB, "MiB") for k in vram_names]
  vram_rows.append(_delta_row("TOTAL", before.memory.total_mb, after.memory.total_mb, "MiB"))

  # Tier & fallback changes
  tier_before = before.dispatch.tier if before.dispatch is not None else None
  tier_after = after.dispatch.tier if after.dispatch is not None else None
  fb_b = set(before.dispatch.fallback_reasons) if before.dispatch is not None else set()
  fb_a = set(after.dispatch.fallback_reasons) if after.dispatch is not None else set()

  # PTX .local spill deltas
  b_ptx = {m.name: m.local_bytes for m in (before.ptx.modules if before.ptx is not None else ())}
  a_ptx = {m.name: m.local_bytes for m in (after.ptx.modules if after.ptx is not None else ())}
  ptx_names = list(dict.fromkeys([*b_ptx.keys(), *a_ptx.keys()]))
  ptx_deltas = tuple(
    PtxDeltaRow(
      name=k,
      before_local_bytes=b_ptx.get(k, 0),
      after_local_bytes=a_ptx.get(k, 0),
      delta_local_bytes=a_ptx.get(k, 0) - b_ptx.get(k, 0),
    )
    for k in ptx_names
  )

  return ProfileDiff(
    before_label=before_label,
    after_label=after_label,
    total_before_ms=t0,
    total_after_ms=t1,
    delta_ms=d_ms,
    delta_pct=d_pct,
    speedup=speedup,
    launches_before=before.total_launches,
    launches_after=after.total_launches,
    launches_delta=after.total_launches - before.total_launches,
    tier_before=tier_before,
    tier_after=tier_after,
    fallback_added=tuple(sorted(fb_a - fb_b)),
    fallback_removed=tuple(sorted(fb_b - fb_a)),
    pass_deltas=pass_deltas,
    attribution_deltas=attr_deltas,
    vram_deltas=tuple(vram_rows),
    ptx_spill_deltas=ptx_deltas,
  )


# --- Multi-Scene Fleet Sweep ---------------------------------------------------------------------


@final
@dataclasses.dataclass(frozen=True, slots=True)
class WorkloadSpec:
  """One workload definition passed to `profile_sweep`."""

  name: str
  config: str
  renderer: Renderer[Any] | Callable[[], Renderer[Any]]
  sim: Any = None
  seed: int = 0
  active: Any = None
  close_renderer: bool = False


@final
@dataclasses.dataclass(frozen=True, slots=True)
class FleetEntry:
  """One profiled workload inside a `ProfileSuite`."""

  name: str
  config: str
  profile: RenderProfile

  @property
  def label(self) -> str:
    """Combined workload and configuration label."""
    return f"{self.name} [{self.config}]" if self.config else self.name

  def dominant_feature(self) -> tuple[str, float, float]:
    """`(name, ms, share)` of the largest feature attribution (or stage) in this entry."""
    if self.profile.attribution:
      top = max(self.profile.attribution, key=lambda a: a.ms)
      return top.name, top.ms, top.share
    if self.profile.passes:
      top_p = max(self.profile.passes, key=lambda p: p.ms)
      return top_p.name, top_p.ms, top_p.share
    return ("none", 0.0, 0.0)

  def dominant_vram(self) -> tuple[str, float, float]:
    """`(category, mib, share)` of the largest VRAM category in this entry."""
    cats = self.profile.memory.detailed_categories()
    total = max(self.profile.memory.total_bytes, 1)
    if not cats:
      return ("none", 0.0, 0.0)
    top_k, top_b = max(cats.items(), key=lambda kv: kv[1])
    return top_k, top_b / _MIB, top_b / total


@final
class ProfileSuite:
  """Aggregates `RenderProfile` results across a fleet of scenes and configurations."""

  def __init__(self, entries: Sequence[FleetEntry] = ()) -> None:
    """Initialises a `ProfileSuite` with optional pre-collected `FleetEntry` items."""
    self.entries: list[FleetEntry] = list(entries)

  def add(self, name: str, config: str, profile: RenderProfile) -> None:
    """Appends one profiled workload to the suite."""
    self.entries.append(FleetEntry(name=name, config=config, profile=profile))

  def ranked_by_time(self) -> list[FleetEntry]:
    """Fleet entries sorted descending by total frame time (`ms`)."""
    return sorted(self.entries, key=lambda e: e.profile.total_ms, reverse=True)

  def ranked_by_vram(self) -> list[FleetEntry]:
    """Fleet entries sorted descending by deduplicated VRAM (`total_bytes`)."""
    return sorted(self.entries, key=lambda e: e.profile.memory.total_bytes, reverse=True)

  def fallback_cliffs(self) -> list[tuple[str, str, tuple[str, ...]]]:
    """All `(label, backend, fallback_reasons)` entries that fell back to Wavefront."""
    cliffs: list[tuple[str, str, tuple[str, ...]]] = []
    for e in self.entries:
      d = e.profile.dispatch
      if d is not None and d.is_wavefront_fallback:
        cliffs.append((e.label, d.backend, d.fallback_reasons))
    return cliffs

  def fleet_bottlenecks(self) -> list[dict[str, object]]:
    """Aggregates feature/stage time across the fleet, ranked by total `ms`."""
    totals_ms: dict[str, float] = {}
    max_share: dict[str, float] = {}
    counts: Counter[str] = Counter()
    for e in self.entries:
      items = (
        [(a.name, a.ms, a.share) for a in e.profile.attribution]
        if e.profile.attribution
        else [(p.name, p.ms, p.share) for p in e.profile.passes]
      )
      for name, ms, share in items:
        totals_ms[name] = totals_ms.get(name, 0.0) + ms
        max_share[name] = max(max_share.get(name, 0.0), share)
        if ms > 0.0:
          counts[name] += 1
    fleet_total = max(sum(e.profile.total_ms for e in self.entries), 1e-12)
    ranked = sorted(totals_ms.items(), key=lambda kv: kv[1], reverse=True)
    return [
      {
        "name": name,
        "total_ms": ms,
        "fleet_share": ms / fleet_total,
        "max_workload_share": max_share.get(name, 0.0),
        "workloads": counts[name],
      }
      for name, ms in ranked
    ]

  def fleet_recommendations(self) -> list[dict[str, object]]:
    """Deduplicates recommendations across workloads, ranked by severity and affected count."""
    grouped: dict[tuple[str, str], dict[str, object]] = {}
    for e in self.entries:
      for r in e.profile.recommendations:
        key = (r.severity, r.title)
        slot = grouped.get(key)
        if slot is None:
          grouped[key] = {
            "severity": r.severity,
            "category": r.category,
            "title": r.title,
            "action": r.action,
            "workloads": [e.label],
          }
        else:
          wl = slot["workloads"]
          assert isinstance(wl, list)
          wl.append(e.label)
    items = list(grouped.values())
    items.sort(key=lambda x: (_SEVERITY_RANK[str(x["severity"])], -len(x["workloads"]), str(x["title"])))  # type: ignore[arg-type]
    return items

  def to_dict(self) -> dict[str, object]:
    """Serialises the complete fleet sweep into a JSON-compatible dictionary."""
    return {
      "workload_count": len(self.entries),
      "workloads": [
        {
          "name": e.name,
          "config": e.config,
          "label": e.label,
          "profile": e.profile.to_dict(),
        }
        for e in self.entries
      ],
      "fleet_bottlenecks": self.fleet_bottlenecks(),
      "fallback_cliffs": [
        {"workload": lbl, "backend": be, "reasons": list(reasons)} for lbl, be, reasons in self.fallback_cliffs()
      ],
      "fleet_recommendations": self.fleet_recommendations(),
    }

  def to_json(self, path: str | Path | None = None, *, indent: int = 2) -> str:
    """Serialises the fleet suite to JSON and optionally writes it to `path`."""
    return _write_text_if_path(json.dumps(self.to_dict(), indent=indent), path)

  def summary(self) -> str:
    """Formats an aligned ASCII summary of the entire profiled fleet."""
    lines = [
      f"Raywarp Fleet Profile Suite ({len(self.entries)} workload(s))",
      f"{'Workload':<28} {'Tier':<14} {'Time (ms)':>10} {'VRAM (MiB)':>11} {'Top Feature':<20} {'Top VRAM':<18}",
      "-" * 107,
    ]
    for e in self.ranked_by_time():
      tier = e.profile.dispatch.tier if e.profile.dispatch is not None else e.profile.backend
      tf_name, _, tf_share = e.dominant_feature()
      tv_name, _, tv_share = e.dominant_vram()
      lines.append(
        f"{e.label[:28]:<28} {tier:<14} {e.profile.total_ms:>10.3f} {e.profile.memory.total_mb:>11.2f} "
        f"{f'{tf_name} ({tf_share * 100.0:.0f}%)':<20} {f'{tv_name} ({tv_share * 100.0:.0f}%)':<18}"
      )
    cliffs = self.fallback_cliffs()
    if cliffs:
      lines.append("")
      lines.append("Wavefront Fallback Cliffs:")
      for lbl, be, reasons in cliffs:
        lines.append(f"  - {lbl} ({be}): {', '.join(reasons) or 'wavefront'}")
    recs = self.fleet_recommendations()
    if recs:
      lines.append("")
      lines.append("Top Fleet Recommendations:")
      for r in recs[:8]:
        wl = r["workloads"]
        assert isinstance(wl, list)
        lines.append(f"  - [{str(r['severity']).upper()}] ({len(wl)}x) {r['title']} -> {r['action']}")
    return "\n".join(lines)

  def to_markdown(self, path: str | Path | None = None) -> str:
    """Formats a Markdown fleet summary report and optionally writes it to `path`."""
    lines = [
      f"# Raywarp Fleet Profile Suite ({len(self.entries)} workloads)",
      "",
      "| Workload | Tier | Frame Time (ms) | FPS | VRAM (MiB) | Dominant Bottleneck | Dominant VRAM |",
      "|---|---|---:|---:|---:|---|---|",
    ]
    for e in self.ranked_by_time():
      tier = e.profile.dispatch.tier if e.profile.dispatch is not None else e.profile.backend
      tf_name, tf_ms, tf_share = e.dominant_feature()
      tv_name, tv_mb, tv_share = e.dominant_vram()
      lines.append(
        f"| `{e.label}` | `{tier}` | {e.profile.total_ms:.3f} | {e.profile.fps:.1f} | "
        f"{e.profile.memory.total_mb:.2f} | `{tf_name}` ({tf_ms:.2f} ms, {tf_share * 100.0:.1f}%) | "
        f"`{tv_name}` ({tv_mb:.1f} MiB, {tv_share * 100.0:.1f}%) |"
      )
    cliffs = self.fallback_cliffs()
    if cliffs:
      lines.extend(["", "## Wavefront Fallback Cliffs", ""])
      for lbl, be, reasons in cliffs:
        lines.append(f"- **`{lbl}`** (`{be}`): `{', '.join(reasons) or 'wavefront'}`")
    recs = self.fleet_recommendations()
    if recs:
      lines.extend(["", "## Ranked Fleet Recommendations", ""])
      for r in recs:
        wl = r["workloads"]
        assert isinstance(wl, list)
        lines.append(f"- **[{str(r['severity']).upper()}]** ({len(wl)} workload(s)) **{r['title']}** — {r['action']}")
    return _write_text_if_path("\n".join(lines) + "\n", path)

  def __str__(self) -> str:
    """Returns the formatted fleet summary table."""
    return self.summary()


def profile_sweep(
  workloads: Iterable[WorkloadSpec | tuple[str, str, Renderer[Any]]],
  *,
  warmup: int = 1,
  repeats: int = 2,
  attribute: bool = False,
  attribution: Literal["none", "passes", "ablation"] | None = None,
  ptx: bool = False,
  graph: bool = False,
) -> ProfileSuite:
  """Runs `Renderer.profile(...)` across `(name, config, renderer)` workloads and aggregates."""
  suite = ProfileSuite()
  for item in workloads:
    if isinstance(item, WorkloadSpec):
      spec = item
    else:
      name, config, renderer = item
      spec = WorkloadSpec(name=name, config=config, renderer=renderer)
    created = callable(spec.renderer)
    r = spec.renderer() if callable(spec.renderer) else spec.renderer
    try:
      prof = r.profile(
        spec.sim,
        seed=spec.seed,
        active=spec.active,
        warmup=warmup,
        repeats=repeats,
        attribute=attribute,
        attribution=attribution,
        ptx=ptx,
        graph=graph,
      )
      suite.add(spec.name, spec.config, prof)
    finally:
      if created or spec.close_renderer:
        r.close()
  return suite


# --- Scaling Report (`T(N) ~ N^alpha` & Superlinear/Tier Cliff Detection) ------------------------


@final
@dataclasses.dataclass(frozen=True, slots=True)
class ScalingPoint:
  """One measured point along a parameter sweep `N` (worlds, pixels, lights, meshes, etc.)."""

  n: float
  total_ms: float
  vram_mb: float
  tier: str = ""
  fallback_reasons: tuple[str, ...] = ()
  launches: int = 0

  def to_dict(self) -> dict[str, object]:
    """Serialises this scaling point into a JSON-compatible dictionary."""
    return {
      "n": self.n,
      "total_ms": self.total_ms,
      "vram_mb": self.vram_mb,
      "tier": self.tier,
      "fallback_reasons": list(self.fallback_reasons),
      "launches": self.launches,
    }


@final
@dataclasses.dataclass(frozen=True, slots=True)
class ScalingCliff:
  """A detected tier/fallback switch or superlinear step jump between adjacent scaling points."""

  metric: Literal["time", "vram", "tier"]
  from_n: float
  to_n: float
  from_val: float
  to_val: float
  value_ratio: float
  scale_ratio: float
  reason: str

  def to_dict(self) -> dict[str, object]:
    """Serialises this detected cliff into a JSON-compatible dictionary."""
    return {
      "metric": self.metric,
      "from_n": self.from_n,
      "to_n": self.to_n,
      "from_val": self.from_val,
      "to_val": self.to_val,
      "value_ratio": self.value_ratio,
      "scale_ratio": self.scale_ratio,
      "reason": self.reason,
    }


@final
@dataclasses.dataclass(frozen=True, slots=True)
class ScalingReport:
  """Power-law scaling fit (`T(N) ~ N^alpha`, `VRAM(N) ~ N^beta`) and detected step cliffs."""

  name: str
  points: tuple[ScalingPoint, ...]
  time_exponent: float | None
  time_r2: float | None
  vram_exponent: float | None
  vram_r2: float | None
  cliffs: tuple[ScalingCliff, ...] = ()

  def to_dict(self) -> dict[str, object]:
    """Serialises the scaling report into a JSON-compatible dictionary."""
    return {
      "name": self.name,
      "points": [p.to_dict() for p in self.points],
      "time_exponent": self.time_exponent,
      "time_r2": self.time_r2,
      "vram_exponent": self.vram_exponent,
      "vram_r2": self.vram_r2,
      "cliffs": [c.to_dict() for c in self.cliffs],
    }

  def to_json(self, path: str | Path | None = None, *, indent: int = 2) -> str:
    """Serialises the scaling report to JSON and optionally writes it to `path`."""
    return _write_text_if_path(json.dumps(self.to_dict(), indent=indent), path)

  def summary(self) -> str:
    """Formats a terminal-friendly scaling table with power-law exponents and detected cliffs."""
    t_exp = (
      f"N^{self.time_exponent:.2f} (R^2={self.time_r2:.3f})"
      if self.time_exponent is not None and self.time_r2 is not None
      else "n/a"
    )
    v_exp = (
      f"N^{self.vram_exponent:.2f} (R^2={self.vram_r2:.3f})"
      if self.vram_exponent is not None and self.vram_r2 is not None
      else "n/a"
    )
    lines = [
      f"Scaling Report: {self.name}  [time ~ {t_exp}, vram ~ {v_exp}]",
      f"{'N':>10} {'Time (ms)':>11} {'VRAM (MiB)':>12} {'Launches':>10} {'Tier':<16}",
      "-" * 63,
    ]
    for p in self.points:
      n_str = f"{int(p.n)}" if p.n == int(p.n) else f"{p.n:.2f}"
      lines.append(f"{n_str:>10} {p.total_ms:>11.3f} {p.vram_mb:>12.2f} {p.launches:>10d} {p.tier:<16}")
    if self.cliffs:
      lines.append("")
      lines.append(f"Detected Scaling Cliffs ({len(self.cliffs)}):")
      for c in self.cliffs:
        lines.append(f"  - [{c.metric.upper()}] N={c.from_n:g}->{c.to_n:g}: {c.reason}")
    return "\n".join(lines)

  def to_markdown(self, path: str | Path | None = None) -> str:
    """Formats a Markdown scaling report and optionally writes it to `path`."""
    t_exp = (
      f"`N^{self.time_exponent:.2f}` (R²={self.time_r2:.3f})"
      if self.time_exponent is not None and self.time_r2 is not None
      else "n/a"
    )
    v_exp = (
      f"`N^{self.vram_exponent:.2f}` (R²={self.vram_r2:.3f})"
      if self.vram_exponent is not None and self.vram_r2 is not None
      else "n/a"
    )
    lines = [
      f"## Scaling Report: `{self.name}`",
      "",
      f"- **Time Scaling:** {t_exp}",
      f"- **VRAM Scaling:** {v_exp}",
      "",
      "| N | Time (ms) | VRAM (MiB) | Launches | Tier |",
      "|---:|---:|---:|---:|---|",
    ]
    for p in self.points:
      lines.append(f"| {p.n:g} | {p.total_ms:.3f} | {p.vram_mb:.2f} | {p.launches} | `{p.tier}` |")
    if self.cliffs:
      lines.extend(["", "### Detected Cliffs", ""])
      for c in self.cliffs:
        lines.append(f"- **`{c.metric}`** (`N={c.from_n:g} -> {c.to_n:g}`): {c.reason}")
    return _write_text_if_path("\n".join(lines) + "\n", path)

  def __str__(self) -> str:
    """Returns the formatted scaling summary."""
    return self.summary()


def _fit_power_law(xs: Sequence[float], ys: Sequence[float]) -> tuple[float | None, float | None]:
  """Fits `y ~ c * x^alpha` in log-log space and returns `(alpha, r_squared)`."""
  pairs = [(math.log(x), math.log(y)) for x, y in zip(xs, ys, strict=True) if x > 0.0 and y > 0.0]
  if len(pairs) < 2:
    return None, None
  lx = [p[0] for p in pairs]
  ly = [p[1] for p in pairs]
  mx = sum(lx) / len(lx)
  my = sum(ly) / len(ly)
  sxx = sum((x - mx) ** 2 for x in lx)
  if sxx <= 1e-18:
    return None, None
  sxy = sum((x - mx) * (y - my) for x, y in zip(lx, ly, strict=True))
  alpha = sxy / sxx
  intercept = my - alpha * mx
  syy = sum((y - my) ** 2 for y in ly)
  if syy <= 1e-18:
    return alpha, 1.0
  ss_res = sum((y - (intercept + alpha * x)) ** 2 for x, y in zip(lx, ly, strict=True))
  r2 = max(0.0, min(1.0, 1.0 - ss_res / syy))
  return alpha, r2


def analyze_scaling(
  name: str,
  points: Sequence[ScalingPoint],
  *,
  cliff_factor: float = 1.5,
) -> ScalingReport:
  """Fits power-law exponents (`T(N) ~ N^alpha`, `VRAM(N) ~ N^beta`) and detects step cliffs."""
  ordered = tuple(sorted(points, key=lambda p: p.n))
  ns = [p.n for p in ordered]
  t_exp, t_r2 = _fit_power_law(ns, [p.total_ms for p in ordered])
  v_exp, v_r2 = _fit_power_law(ns, [p.vram_mb for p in ordered])

  cliffs: list[ScalingCliff] = []
  for prev, cur in itertools.pairwise(ordered):
    scale_ratio = (cur.n / prev.n) if prev.n > 0.0 else 1.0
    if cur.tier != prev.tier or cur.fallback_reasons != prev.fallback_reasons:
      fb = f" ({', '.join(cur.fallback_reasons)})" if cur.fallback_reasons else ""
      t_ratio = (cur.total_ms / prev.total_ms) if prev.total_ms > 0.0 else 0.0
      cliffs.append(
        ScalingCliff(
          metric="tier",
          from_n=prev.n,
          to_n=cur.n,
          from_val=prev.total_ms,
          to_val=cur.total_ms,
          value_ratio=t_ratio,
          scale_ratio=scale_ratio,
          reason=(
            f"tier changed {prev.tier or 'n/a'} -> {cur.tier or 'n/a'}{fb} "
            f"(time {t_ratio:.2f}x for {scale_ratio:.2f}x N)"
          ),
        )
      )
    if scale_ratio > 1.0 and prev.total_ms > 0.0:
      t_ratio = cur.total_ms / prev.total_ms
      if t_ratio > cliff_factor * scale_ratio:
        cliffs.append(
          ScalingCliff(
            metric="time",
            from_n=prev.n,
            to_n=cur.n,
            from_val=prev.total_ms,
            to_val=cur.total_ms,
            value_ratio=t_ratio,
            scale_ratio=scale_ratio,
            reason=(
              f"superlinear jump: time grew {t_ratio:.2f}x vs {scale_ratio:.2f}x N "
              f"({prev.total_ms:.3f} -> {cur.total_ms:.3f} ms)"
            ),
          )
        )
    if scale_ratio > 1.0 and prev.vram_mb > 0.0:
      v_ratio = cur.vram_mb / prev.vram_mb
      if v_ratio > cliff_factor * scale_ratio:
        cliffs.append(
          ScalingCliff(
            metric="vram",
            from_n=prev.n,
            to_n=cur.n,
            from_val=prev.vram_mb,
            to_val=cur.vram_mb,
            value_ratio=v_ratio,
            scale_ratio=scale_ratio,
            reason=(
              f"superlinear jump: VRAM grew {v_ratio:.2f}x vs {scale_ratio:.2f}x N "
              f"({prev.vram_mb:.2f} -> {cur.vram_mb:.2f} MiB)"
            ),
          )
        )

  return ScalingReport(
    name=name,
    points=ordered,
    time_exponent=t_exp,
    time_r2=t_r2,
    vram_exponent=v_exp,
    vram_r2=v_r2,
    cliffs=tuple(cliffs),
  )


def profile_scaling[T: (int, float)](
  name: str,
  values: Sequence[T],
  build_fn: Callable[[T], Renderer[Any] | tuple[Renderer[Any], Any]],
  *,
  warmup: int = 0,
  repeats: int = 1,
  attribute: bool = False,
  attribution: Literal["none", "passes", "ablation"] | None = None,
  ptx: bool = False,
  graph: bool = False,
  cliff_factor: float = 1.5,
) -> ScalingReport:
  """Sweeps `values` through `build_fn`, profiles each point, fits power laws, and flags cliffs.

  `build_fn(value)` may return either an open `Renderer` or a `(Renderer, sim)` tuple; each built
  renderer is closed automatically after profiling.
  """
  points: list[ScalingPoint] = []
  for val in values:
    built = build_fn(val)
    if isinstance(built, tuple):
      renderer, sim = built
    else:
      renderer, sim = built, None
    try:
      prof = renderer.profile(
        sim,
        warmup=warmup,
        repeats=repeats,
        attribute=attribute,
        attribution=attribution,
        ptx=ptx,
        graph=graph,
      )
      tier = prof.dispatch.tier if prof.dispatch is not None else prof.backend
      fb = prof.dispatch.fallback_reasons if prof.dispatch is not None else ()
      points.append(
        ScalingPoint(
          n=float(val),
          total_ms=prof.total_ms,
          vram_mb=prof.memory.total_mb,
          tier=tier,
          fallback_reasons=fb,
          launches=prof.total_launches,
        )
      )
    finally:
      renderer.close()
  return analyze_scaling(name, points, cliff_factor=cliff_factor)
