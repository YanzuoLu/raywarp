"""Advanced profiling analysis: PTX spill & LaunchParams audit, profile diff,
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
from typing import TYPE_CHECKING, Final, Literal, final

from raywarp.cache.paths import cache_dir

if TYPE_CHECKING:
  import warp as wp

  from raywarp.core.pipeline.profiler import RenderProfile
  from raywarp.core.pipeline.renderer import Renderer

_MIB: Final[float] = 1024.0 * 1024.0
# Safety budget strictly below OptiX's 8,192 B constant-memory LaunchParams local-copy cliff.
LAUNCH_PARAMS_BUDGET_BYTES: Final[int] = 7680
OPTIX_PARAMS_HARD_LIMIT_BYTES: Final[int] = 8192

# PTX lexical patterns (run on comment-stripped text).
_PTX_BLOCK_COMMENT: Final = re.compile(r"/\*.*?\*/", re.DOTALL)
_PTX_LINE_COMMENT: Final = re.compile(r"//[^\n]*")
_PTX_FUNC_HEADER: Final = re.compile(r"(?m)^\s*(?:\.visible\s+)?\.(?:entry|func)\b")
_PTX_ENTRY: Final = re.compile(r"(?m)^\s*(?:\.visible\s+)?\.entry\b")
_PTX_RAYGEN_ENTRY: Final = re.compile(r"(?m)^\s*(?:\.visible\s+)?\.entry\s+__raygen__([A-Za-z0-9_]+)\b")
_PTX_PROGRAM_ENTRY: Final = re.compile(
  r"(?m)^\s*(?:\.visible\s+)?\.entry\s+__(?:closesthit|anyhit|miss|intersection)__([A-Za-z0-9_]+)\b"
)
_PTX_HASH_SUFFIX: Final = re.compile(r"_[0-9a-f]{8}$")
_HEX_HASH: Final = re.compile(r"^[0-9a-fA-F]{16,}$")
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


def _as_int(value: object, default: int = 0) -> int:
  """Strictly converts a JSON-loaded numeric value to `int`."""
  if isinstance(value, bool):
    return int(value)
  if isinstance(value, int):
    return value
  if isinstance(value, float | str):
    return int(value)
  return default


def _as_seq(value: object) -> Sequence[object]:
  """Returns `value` when it is a non-string sequence, else an empty tuple."""
  if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
    return value
  return ()


def _ptx_module_label(ptx: bytes | str, fallback_stem: str) -> str:
  """Derives a human-readable module label from PTX entry points plus a short hash tag."""
  text = ptx.decode("utf-8", errors="ignore") if isinstance(ptx, bytes) else ptx
  clean = _strip_ptx_comments(text)
  raygens = [_PTX_HASH_SUFFIX.sub("", m.group(1)) for m in _PTX_RAYGEN_ENTRY.finditer(clean)]
  base = ""
  if raygens:
    rg_set = set(raygens)
    if any(r.startswith("fast_pbr") for r in raygens):
      base = "thin_fast"
    elif "fast_alpha_tail" in rg_set:
      base = "thin_fast_alpha"
    elif "fast_refl_bounce" in rg_set:
      base = "thin_fast_bounce"
    elif "fast_glass_bounce" in rg_set:
      base = "thin_fast_glass_bounce"
    elif "fast_glass" in rg_set:
      base = "thin_fast_glass"
    elif "fast_refl" in rg_set or "fast_glass_opaque" in rg_set:
      base = "thin_fast_refl"
    elif "fast_spp" in rg_set:
      base = "thin_fast_spp"
    elif rg_set & {"primary", "primary_distortion", "primary_bundle", "trace_closest_batch", "trace_shadow_batch"}:
      base = "thin_wavefront"
    else:
      base = raygens[0]
  else:
    prog = _PTX_PROGRAM_ENTRY.search(clean)
    if prog is not None:
      base = _PTX_HASH_SUFFIX.sub("", prog.group(1))
  if not base:
    return fallback_stem
  if _HEX_HASH.match(fallback_stem):
    return f"{base} ({fallback_stem[:8]})"
  return base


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
      ptx_bytes=_as_int(data["ptx_bytes"]),
      local_bytes=_as_int(data["local_bytes"]),
      max_func_local_bytes=_as_int(data.get("max_func_local_bytes", data["local_bytes"])),
      vprintf_count=_as_int(data["vprintf_count"]),
      call_uni_count=_as_int(data["call_uni_count"]),
      entry_count=_as_int(data.get("entry_count", 0)),
      max_registers=None if max_reg is None else _as_int(max_reg),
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
    lps = tuple(
      LaunchParamsEntry(
        name=str(lp["name"]),
        size_bytes=_as_int(lp["size_bytes"]),
        budget_bytes=_as_int(lp.get("budget_bytes", LAUNCH_PARAMS_BUDGET_BYTES), LAUNCH_PARAMS_BUDGET_BYTES),
        hard_limit_bytes=_as_int(lp.get("hard_limit_bytes", OPTIX_PARAMS_HARD_LIMIT_BYTES), OPTIX_PARAMS_HARD_LIMIT_BYTES),
      )
      for lp in _as_seq(data.get("launch_params", ()))
      if isinstance(lp, Mapping)
    )
    mods = tuple(PtxModuleReport.from_dict(m) for m in _as_seq(data.get("modules", ())) if isinstance(m, Mapping))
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
      name_w = max(26, max(len(m.name) for m in self.modules) + 2)
      lines.append("")
      lines.append(
        f"{'PTX Module':<{name_w}} {'Size (KiB)':>10} {'.local (B)':>10} {'vprintf':>8} {'call.uni':>9} {'Cache':>11}"
      )
      lines.append("-" * (name_w + 52))
      for m in self.modules:
        lines.append(
          f"{m.name:<{name_w}} {m.ptx_kb:>10.1f} {m.local_bytes:>10,d} {m.vprintf_count:>8d} "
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
        try:
          raw = ptx_file.read_bytes()
        except OSError:
          continue
        if raw:
          label = _ptx_module_label(raw, ptx_file.stem)
          if label in seen_names:
            continue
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
class WorkloadSpec[S]:
  """One workload definition passed to `profile_sweep`."""

  name: str
  config: str
  renderer: Renderer[S] | Callable[[], Renderer[S]]
  sim: S | None = None
  seed: int | wp.array[wp.int32, [1]] = 0
  active: wp.array[wp.int32, [int]] | None = None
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
    return _write_text_if_path("\n".join(lines) + "\n", path)

  def __str__(self) -> str:
    """Returns the formatted fleet summary table."""
    return self.summary()


def profile_sweep[S](
  workloads: Iterable[WorkloadSpec[S] | tuple[str, str, Renderer[S]]],
  *,
  warmup: int = 1,
  repeats: int = 2,
  attribute: bool = False,
  attribution: Literal["none", "passes", "ablation"] | None = None,
  utilization: bool | None = None,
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
        utilization=utilization,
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
  graph_ms: float | None = None

  @property
  def effective_ms(self) -> float:
    """Preferred timing metric for scaling fits & cliff detection (`graph_ms` when available)."""
    return self.graph_ms if self.graph_ms is not None else self.total_ms

  def to_dict(self) -> dict[str, object]:
    """Serialises this scaling point into a JSON-compatible dictionary."""
    return {
      "n": self.n,
      "total_ms": self.total_ms,
      "graph_ms": self.graph_ms,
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
    has_graph = any(p.graph_ms is not None for p in self.points)
    lines = [
      f"Scaling Report: {self.name}  [time ~ {t_exp}, vram ~ {v_exp}]",
    ]
    if has_graph:
      lines.extend(
        [
          f"{'N':>10} {'Graph (ms)':>11} {'Eager (ms)':>11} {'VRAM (MiB)':>12} {'Launches':>10} {'Tier':<16}",
          "-" * 75,
        ]
      )
      for p in self.points:
        n_str = f"{int(p.n)}" if p.n == int(p.n) else f"{p.n:.2f}"
        g_str = f"{p.graph_ms:>11.3f}" if p.graph_ms is not None else f"{'n/a':>11}"
        lines.append(f"{n_str:>10} {g_str} {p.total_ms:>11.3f} {p.vram_mb:>12.2f} {p.launches:>10d} {p.tier:<16}")
    else:
      lines.extend(
        [
          f"{'N':>10} {'Time (ms)':>11} {'VRAM (MiB)':>12} {'Launches':>10} {'Tier':<16}",
          "-" * 63,
        ]
      )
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
    has_graph = any(p.graph_ms is not None for p in self.points)
    lines = [
      f"## Scaling Report: `{self.name}`",
      "",
      f"- **Time Scaling:** {t_exp}",
      f"- **VRAM Scaling:** {v_exp}",
      "",
    ]
    if has_graph:
      lines.extend(
        [
          "| N | Graph (ms) | Eager (ms) | VRAM (MiB) | Launches | Tier |",
          "|---:|---:|---:|---:|---:|---|",
        ]
      )
      for p in self.points:
        g_str = f"{p.graph_ms:.3f}" if p.graph_ms is not None else "n/a"
        lines.append(f"| {p.n:g} | {g_str} | {p.total_ms:.3f} | {p.vram_mb:.2f} | {p.launches} | `{p.tier}` |")
    else:
      lines.extend(
        [
          "| N | Time (ms) | VRAM (MiB) | Launches | Tier |",
          "|---:|---:|---:|---:|---|",
        ]
      )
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
  t_exp, t_r2 = _fit_power_law(ns, [p.effective_ms for p in ordered])
  v_exp, v_r2 = _fit_power_law(ns, [p.vram_mb for p in ordered])

  cliffs: list[ScalingCliff] = []
  for prev, cur in itertools.pairwise(ordered):
    scale_ratio = (cur.n / prev.n) if prev.n > 0.0 else 1.0
    prev_ms = prev.effective_ms
    cur_ms = cur.effective_ms
    if cur.tier != prev.tier or cur.fallback_reasons != prev.fallback_reasons:
      fb = f" ({', '.join(cur.fallback_reasons)})" if cur.fallback_reasons else ""
      t_ratio = (cur_ms / prev_ms) if prev_ms > 0.0 else 0.0
      cliffs.append(
        ScalingCliff(
          metric="tier",
          from_n=prev.n,
          to_n=cur.n,
          from_val=prev_ms,
          to_val=cur_ms,
          value_ratio=t_ratio,
          scale_ratio=scale_ratio,
          reason=(
            f"tier changed {prev.tier or 'n/a'} -> {cur.tier or 'n/a'}{fb} "
            f"(time {t_ratio:.2f}x for {scale_ratio:.2f}x N)"
          ),
        )
      )
    if scale_ratio > 1.0 and prev_ms > 0.0:
      t_ratio = cur_ms / prev_ms
      if t_ratio > cliff_factor * scale_ratio:
        cliffs.append(
          ScalingCliff(
            metric="time",
            from_n=prev.n,
            to_n=cur.n,
            from_val=prev_ms,
            to_val=cur_ms,
            value_ratio=t_ratio,
            scale_ratio=scale_ratio,
            reason=(
              f"superlinear jump: time grew {t_ratio:.2f}x vs {scale_ratio:.2f}x N "
              f"({prev_ms:.3f} -> {cur_ms:.3f} ms)"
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


def profile_scaling[T: (int, float), S](
  name: str,
  values: Sequence[T],
  build_fn: Callable[[T], Renderer[S] | tuple[Renderer[S], S | None]],
  *,
  warmup: int = 0,
  repeats: int = 1,
  attribute: bool = False,
  attribution: Literal["none", "passes", "ablation"] | None = None,
  utilization: bool | None = None,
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
        utilization=utilization,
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
          graph_ms=prof.graph_ms,
        )
      )
    finally:
      renderer.close()
  return analyze_scaling(name, points, cliff_factor=cliff_factor)
