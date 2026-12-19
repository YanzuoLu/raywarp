"""Built-in per-pass GPU/CPU profiler, feature attribution, deduplicated VRAM breakdown,
Wavefront fallback diagnosis, PTX spill audit, and bottleneck advisor (`Renderer.profile`).

Measures every stage of a frame with zero overhead on normal `Renderer.render()` calls:
- On CUDA devices, each stage span is bracketed by `wp.Event(enable_timing=True)` pairs and
  resolved after the measured repeats via `wp.get_event_elapsed_time` (no mid-frame sync).
- On CPU devices, each stage span is timed with `time.perf_counter()`.
- Per-stage kernel launch counts are collected only while `profile()` is active via a scoped
  wrapper around `wp.launch`, `wp.launch_tiled`, `wp.Launch.launch`, and (when loaded) OptiX
  pipeline launches.
- Device memory is deduplicated with half-open address-interval merging (`_IntervalSet`) so slice
  views inside a shared backing blob (e.g. warm-cached relocated GAS allocations) are never
  double-counted, and attributed across 10 fine-grained VRAM categories plus top-N buffers.
- Optional controlled feature ablation (`attribute=True`), CUDA Graph host-overhead measurement
  (`graph=True`), PTX `.local` spill & `LaunchParams` audit (`ptx=True`), Chrome/Perfetto trace
  export (`to_chrome_trace`), before/after diffs (`diff` / `compare_profiles`), fleet sweeps
  (`ProfileSuite` / `profile_sweep`), and power-law scaling reports (`profile_scaling`).
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import dataclasses
import functools
import json
import sys
import threading
import time
import types
from collections.abc import Callable, Generator, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast, final

import warp as wp

from raywarp import _warp_compat
from raywarp._base import arguments
from raywarp.core.pipeline.platform.device import device_caps
from raywarp.core.pipeline.platform.tuning import current as current_tuning
from raywarp.core.pipeline.profiler_analysis import (
  LAUNCH_PARAMS_BUDGET_BYTES,
  OPTIX_PARAMS_HARD_LIMIT_BYTES,
  DeltaRow,
  FleetEntry,
  LaunchParamsEntry,
  ProfileDiff,
  ProfileSuite,
  PtxAudit,
  PtxDeltaRow,
  PtxModuleReport,
  Recommendation,
  ScalingCliff,
  ScalingPoint,
  ScalingReport,
  WorkloadSpec,
  advise_profile,
  analyze_ptx,
  analyze_scaling,
  ascii_bar,
  compare_profiles,
  profile_ptx,
  profile_scaling,
  profile_sweep,
)
from raywarp.core.post.grading import transform
from raywarp.core.trace.optix.dispatch import DispatchExplanation, explain_dispatch
from raywarp.settings import (
  GI,
  AntiAliasing,
  Outputs,
  Reflections,
  RenderSettings,
  Sensor,
  Shadows,
  Transparency,
)

if TYPE_CHECKING:
  from raywarp.core.pipeline.renderer import Renderer

__all__ = [
  "LAUNCH_PARAMS_BUDGET_BYTES",
  "OPTIX_PARAMS_HARD_LIMIT_BYTES",
  "STAGES",
  "VRAM_CATEGORIES",
  "DeltaRow",
  "DispatchExplanation",
  "FeatureAttribution",
  "FleetEntry",
  "LaunchParamsEntry",
  "MemoryBreakdown",
  "PassTiming",
  "ProfileDiff",
  "ProfileSuite",
  "PtxAudit",
  "PtxDeltaRow",
  "PtxModuleReport",
  "Recommendation",
  "RenderProfile",
  "ScalingCliff",
  "ScalingPoint",
  "ScalingReport",
  "VramBufferEntry",
  "WorkloadSpec",
  "advise_profile",
  "analyze_ptx",
  "analyze_scaling",
  "compare_profiles",
  "explain_dispatch",
  "measure_memory",
  "profile_ptx",
  "profile_renderer",
  "profile_scaling",
  "profile_sweep",
]

_MIB: Final[float] = 1024.0 * 1024.0

# Canonical frame stage order reported by `RenderProfile.passes`.
STAGES: Final[tuple[str, ...]] = (
  "active_worlds",
  "device_writes",
  "lights_pack",
  "look_prepare",
  "camera_rig",
  "accel_update",
  "gi_bakes",
  "primary_trace",
  "area_shadows",
  "temporal_history",
  "imaging_display",
  "sensor_post",
  "validation",
)

# Canonical 10-category fine-grained VRAM attribution order.
VRAM_CATEGORIES: Final[tuple[str, ...]] = (
  "geometry",
  "textures",
  "optix_bvh",
  "gi_lightgrid",
  "taa_tsr_history",
  "refl_glass_queues",
  "penumbra_bufs",
  "internal_gbuf_post",
  "user_outputs",
  "other",
)

type AttributionMode = Literal["none", "passes", "ablation"]


@final
@dataclasses.dataclass(frozen=True, slots=True)
class PassTiming:
  """Timing and launch count for one frame stage.

  Attributes:
    name: stage identifier (one of `STAGES`).
    ms: mean elapsed time per frame in milliseconds (GPU event time on CUDA, wall time on CPU).
    launches: per-frame kernel / raygen launch count attributed to this stage.
    share: fraction of the frame's total time in `[0.0, 1.0]`.
  """

  name: str
  ms: float
  launches: int
  share: float = 0.0

  def to_dict(self) -> dict[str, object]:
    """Serialises this stage timing into a JSON-compatible dictionary."""
    return {
      "name": self.name,
      "ms": self.ms,
      "launches": self.launches,
      "share": self.share,
    }

  @classmethod
  def from_dict(cls, data: Mapping[str, object]) -> PassTiming:
    """Reconstructs a `PassTiming` from a serialised dictionary."""
    return cls(
      name=str(data["name"]),
      ms=float(data["ms"]),  # type: ignore[arg-type]
      launches=int(data["launches"]),  # type: ignore[arg-type]
      share=float(data.get("share", 0.0)),  # type: ignore[arg-type]
    )


@final
@dataclasses.dataclass(frozen=True, slots=True)
class FeatureAttribution:
  """Marginal frame-time attribution for one logical rendering feature."""

  name: str
  ms: float
  share: float
  enabled: bool = True
  mode: Literal["passes", "ablation"] = "passes"
  notes: str = ""

  def to_dict(self) -> dict[str, object]:
    """Serialises this feature attribution entry into a JSON-compatible dictionary."""
    return {
      "name": self.name,
      "ms": self.ms,
      "share": self.share,
      "enabled": self.enabled,
      "mode": self.mode,
      "notes": self.notes,
    }

  @classmethod
  def from_dict(cls, data: Mapping[str, object]) -> FeatureAttribution:
    """Reconstructs a `FeatureAttribution` from a serialised dictionary."""
    raw_mode = str(data.get("mode", "passes"))
    mode: Literal["passes", "ablation"] = "ablation" if raw_mode == "ablation" else "passes"
    return cls(
      name=str(data["name"]),
      ms=float(data["ms"]),  # type: ignore[arg-type]
      share=float(data.get("share", 0.0)),  # type: ignore[arg-type]
      enabled=bool(data.get("enabled", True)),
      mode=mode,
      notes=str(data.get("notes", "")),
    )


@final
@dataclasses.dataclass(frozen=True, slots=True)
class VramBufferEntry:
  """One individual device allocation surfaced in `MemoryBreakdown.top_buffers`."""

  label: str
  category: str
  nbytes: int
  shape: tuple[int, ...] = ()
  dtype: str = ""

  @property
  def mb(self) -> float:
    """Allocation size in MiB."""
    return self.nbytes / _MIB

  def to_dict(self) -> dict[str, object]:
    """Serialises this buffer record into a JSON-compatible dictionary."""
    return {
      "label": self.label,
      "category": self.category,
      "nbytes": self.nbytes,
      "mb": self.mb,
      "shape": list(self.shape),
      "dtype": self.dtype,
    }

  @classmethod
  def from_dict(cls, data: Mapping[str, object]) -> VramBufferEntry:
    """Reconstructs a `VramBufferEntry` from a serialised dictionary."""
    raw_shape = data.get("shape", ())
    return cls(
      label=str(data["label"]),
      category=str(data["category"]),
      nbytes=int(data["nbytes"]),  # type: ignore[arg-type]
      shape=tuple(int(x) for x in raw_shape),  # type: ignore[union-attr]
      dtype=str(data.get("dtype", "")),
    )


@final
@dataclasses.dataclass(frozen=True, slots=True)
class MemoryBreakdown:
  """Deduplicated, categorised device memory footprint of a `GpuScene` + `Renderer`.

  Retains the six coarse rollup fields (`geometry_bvh_bytes`, `textures_bytes`, `gi_bakes_bytes`,
  `outputs_bytes`, `per_world_tables_bytes`, `scratch_other_bytes`) alongside the fine-grained
  10-category attribution (`detailed_categories()`) and largest individual buffers (`top_buffers`).
  """

  geometry_bvh_bytes: int
  textures_bytes: int
  gi_bakes_bytes: int
  outputs_bytes: int
  per_world_tables_bytes: int
  scratch_other_bytes: int
  mempool_used_bytes: int | None = None
  mempool_reserved_bytes: int | None = None
  detailed_bytes: Mapping[str, int] | None = None
  top_buffers: tuple[VramBufferEntry, ...] = ()

  @property
  def total_bytes(self) -> int:
    """Sum of all categorised device allocations in bytes."""
    return (
      self.geometry_bvh_bytes
      + self.textures_bytes
      + self.gi_bakes_bytes
      + self.outputs_bytes
      + self.per_world_tables_bytes
      + self.scratch_other_bytes
    )

  @property
  def geometry_bvh_mb(self) -> float:
    """Geometry and BVH memory in MiB."""
    return self.geometry_bvh_bytes / _MIB

  @property
  def textures_mb(self) -> float:
    """Texture and environment map memory in MiB."""
    return self.textures_bytes / _MIB

  @property
  def gi_bakes_mb(self) -> float:
    """GI probe volume and light-grid memory in MiB."""
    return self.gi_bakes_bytes / _MIB

  @property
  def outputs_mb(self) -> float:
    """Render output buffer memory in MiB."""
    return self.outputs_bytes / _MIB

  @property
  def per_world_tables_mb(self) -> float:
    """Scene and per-world table memory in MiB."""
    return self.per_world_tables_bytes / _MIB

  @property
  def scratch_other_mb(self) -> float:
    """Camera, post-process, history, and scratch buffer memory in MiB."""
    return self.scratch_other_bytes / _MIB

  @property
  def total_mb(self) -> float:
    """Total categorised device memory in MiB."""
    return self.total_bytes / _MIB

  @property
  def mempool_used_mb(self) -> float | None:
    """Warp CUDA mempool used memory in MiB (`None` on CPU)."""
    return None if self.mempool_used_bytes is None else self.mempool_used_bytes / _MIB

  @property
  def mempool_reserved_mb(self) -> float | None:
    """Warp CUDA mempool peak/reserved memory in MiB (`None` on CPU)."""
    return None if self.mempool_reserved_bytes is None else self.mempool_reserved_bytes / _MIB

  def categories(self) -> dict[str, int]:
    """Coarse 6-category mapping from bucket name to byte count."""
    return {
      "geometry_bvh": self.geometry_bvh_bytes,
      "textures": self.textures_bytes,
      "gi_bakes": self.gi_bakes_bytes,
      "outputs": self.outputs_bytes,
      "per_world_tables": self.per_world_tables_bytes,
      "scratch_other": self.scratch_other_bytes,
    }

  def detailed_categories(self) -> dict[str, int]:
    """Fine-grained 10-category VRAM attribution mapping (`VRAM_CATEGORIES`) to byte counts."""
    if self.detailed_bytes is not None:
      return {k: int(self.detailed_bytes.get(k, 0)) for k in VRAM_CATEGORIES}
    # Synthesise a consistent 10-category mapping when constructed with only the 6 coarse fields.
    return {
      "geometry": self.geometry_bvh_bytes,
      "textures": self.textures_bytes,
      "optix_bvh": 0,
      "gi_lightgrid": self.gi_bakes_bytes,
      "taa_tsr_history": 0,
      "refl_glass_queues": 0,
      "penumbra_bufs": 0,
      "internal_gbuf_post": 0,
      "user_outputs": self.outputs_bytes,
      "other": self.per_world_tables_bytes + self.scratch_other_bytes,
    }

  def detailed_shares(self) -> dict[str, float]:
    """Fine-grained 10-category VRAM share in `[0.0, 1.0]`."""
    cats = self.detailed_categories()
    denom = float(sum(cats.values()))
    if denom <= 0.0:
      return dict.fromkeys(cats, 0.0)
    return {k: v / denom for k, v in cats.items()}

  def to_dict(self) -> dict[str, object]:
    """Serialises the VRAM breakdown into a JSON-compatible dictionary."""
    cats = self.categories()
    detailed = self.detailed_categories()
    shares = self.detailed_shares()
    return {
      "categories_bytes": cats,
      "categories_mb": {k: v / _MIB for k, v in cats.items()},
      "detailed_bytes": detailed,
      "detailed_mb": {k: v / _MIB for k, v in detailed.items()},
      "detailed_shares": shares,
      "top_buffers": [b.to_dict() for b in self.top_buffers],
      "total_bytes": self.total_bytes,
      "total_mb": self.total_mb,
      "mempool_used_bytes": self.mempool_used_bytes,
      "mempool_used_mb": self.mempool_used_mb,
      "mempool_reserved_bytes": self.mempool_reserved_bytes,
      "mempool_reserved_mb": self.mempool_reserved_mb,
    }

  @classmethod
  def from_dict(cls, data: Mapping[str, object]) -> MemoryBreakdown:
    """Reconstructs a `MemoryBreakdown` from a serialised dictionary."""
    cats = cast(Mapping[str, Any], data["categories_bytes"])
    raw_det = data.get("detailed_bytes")
    detailed = {k: int(raw_det[k]) for k in VRAM_CATEGORIES if k in raw_det} if isinstance(raw_det, Mapping) else None
    raw_top = data.get("top_buffers", ())
    top = tuple(VramBufferEntry.from_dict(b) for b in raw_top)  # type: ignore[union-attr]
    mp_used = data.get("mempool_used_bytes")
    mp_res = data.get("mempool_reserved_bytes")
    return cls(
      geometry_bvh_bytes=int(cats["geometry_bvh"]),
      textures_bytes=int(cats["textures"]),
      gi_bakes_bytes=int(cats["gi_bakes"]),
      outputs_bytes=int(cats["outputs"]),
      per_world_tables_bytes=int(cats["per_world_tables"]),
      scratch_other_bytes=int(cats["scratch_other"]),
      mempool_used_bytes=None if mp_used is None else int(mp_used),  # type: ignore[arg-type]
      mempool_reserved_bytes=None if mp_res is None else int(mp_res),  # type: ignore[arg-type]
      detailed_bytes=detailed,
      top_buffers=top,
    )


@final
@dataclasses.dataclass(frozen=True, slots=True)
class RenderProfile:
  """Complete performance, dispatch, attribution, VRAM, and PTX profile from `Renderer.profile()`.

  Attributes:
    device: Warp device string (e.g. `"cuda:0"` or `"cpu"`).
    backend: active traversal backend (`"optix"` or `"software"`).
    nworld: number of worlds rendered.
    ncam: number of cameras rendered.
    resolution: `(width, height)` default camera resolution in pixels.
    warmup: number of unmeasured warmup frames executed before timing.
    repeats: number of measured frames averaged into `passes` and `total_ms`.
    total_ms: mean full-frame time in milliseconds.
    passes: per-stage `PassTiming` entries in canonical `STAGES` order.
    memory: deduplicated, categorised device memory breakdown (`MemoryBreakdown`).
    dispatch: active execution tier and exact Wavefront fallback reasons (`DispatchExplanation`).
    attribution: feature-level frame-time attribution entries (`passes` or `ablation`).
    attribution_mode: how `attribution` was produced (`"none"`, `"passes"`, or `"ablation"`).
    eager_wall_ms: wall-clock eager frame time in ms (host overhead reference).
    graph_ms: CUDA-graph replay time in ms when `graph=True` on CUDA (`None` on CPU).
    host_overhead_ms: `eager_wall_ms - graph_ms` in ms (`None` when `graph_ms` is `None`).
    ptx: OptiX PTX spill and `LaunchParams` budget audit when `ptx=True` (`None` otherwise).
    recommendations: ranked actionable tuning suggestions synthesised from this profile.
  """

  device: str
  backend: str
  nworld: int
  ncam: int
  resolution: tuple[int, int]
  warmup: int
  repeats: int
  total_ms: float
  passes: tuple[PassTiming, ...]
  memory: MemoryBreakdown
  dispatch: DispatchExplanation | None = None
  attribution: tuple[FeatureAttribution, ...] = ()
  attribution_mode: AttributionMode = "none"
  eager_wall_ms: float | None = None
  graph_ms: float | None = None
  host_overhead_ms: float | None = None
  ptx: PtxAudit | None = None
  recommendations: tuple[Recommendation, ...] = ()

  @property
  def total_launches(self) -> int:
    """Sum of kernel / raygen launches per frame across all stages."""
    return sum(p.launches for p in self.passes)

  @property
  def fps(self) -> float:
    """Effective throughput in frames per second (`0.0` if `total_ms <= 0`)."""
    return 1000.0 / self.total_ms if self.total_ms > 0.0 else 0.0

  @property
  def images_per_sec(self) -> float:
    """Total images rendered per second (`fps * nworld * ncam`)."""
    return self.fps * self.nworld * self.ncam

  @property
  def hints(self) -> tuple[str, ...]:
    """One-line formatted strings for every recommendation in `recommendations`."""
    return tuple(r.one_liner() for r in self.recommendations)

  def pass_map(self) -> dict[str, PassTiming]:
    """Stage name -> `PassTiming` dictionary."""
    return {p.name: p for p in self.passes}

  def attribution_map(self) -> dict[str, FeatureAttribution]:
    """Feature name -> `FeatureAttribution` dictionary."""
    return {a.name: a for a in self.attribution}

  def stage(self, name: str) -> PassTiming:
    """Returns the `PassTiming` for stage `name`.

    Raises:
      KeyError: if `name` is not a known stage.
    """
    for p in self.passes:
      if p.name == name:
        return p
    raise KeyError(f"unknown profile stage {name!r}; expected one of {STAGES}")

  def diff(
    self,
    before: RenderProfile,
    *,
    before_label: str = "before",
    after_label: str = "after",
  ) -> ProfileDiff:
    """Computes a structured before/after delta report (`after.diff(before)`)."""
    return compare_profiles(before, self, before_label=before_label, after_label=after_label)

  def to_dict(self) -> dict[str, object]:
    """Serialises the full profile into a JSON-compatible dictionary."""
    return {
      "device": self.device,
      "backend": self.backend,
      "nworld": self.nworld,
      "ncam": self.ncam,
      "resolution": list(self.resolution),
      "warmup": self.warmup,
      "repeats": self.repeats,
      "total_ms": self.total_ms,
      "fps": self.fps,
      "images_per_sec": self.images_per_sec,
      "total_launches": self.total_launches,
      "eager_wall_ms": self.eager_wall_ms,
      "graph_ms": self.graph_ms,
      "host_overhead_ms": self.host_overhead_ms,
      "dispatch": None if self.dispatch is None else self.dispatch.to_dict(),
      "passes": [p.to_dict() for p in self.passes],
      "attribution_mode": self.attribution_mode,
      "attribution": [a.to_dict() for a in self.attribution],
      "memory": self.memory.to_dict(),
      "ptx": None if self.ptx is None else self.ptx.to_dict(),
      "recommendations": [r.to_dict() for r in self.recommendations],
    }

  def to_json(self, path: str | Path | None = None, *, indent: int = 2) -> str:
    """Serialises the profile to formatted JSON and optionally writes it to `path`."""
    text = json.dumps(self.to_dict(), indent=indent)
    if path is not None:
      dest = Path(path)
      dest.parent.mkdir(parents=True, exist_ok=True)
      dest.write_text(text, encoding="utf-8")
    return text

  @classmethod
  def from_dict(cls, data: Mapping[str, object]) -> RenderProfile:
    """Reconstructs a `RenderProfile` from a dictionary produced by `to_dict()`."""
    res = cast(list[int], data["resolution"])
    raw_disp = data.get("dispatch")
    dispatch: DispatchExplanation | None = None
    if isinstance(raw_disp, Mapping):
      tier_val = str(raw_disp["tier"])
      dispatch = DispatchExplanation(
        backend=str(raw_disp["backend"]),
        tier=tier_val,  # type: ignore[arg-type]
        fallback_reasons=tuple(str(x) for x in raw_disp.get("fallback_reasons", ())),  # type: ignore[union-attr]
        rich_reasons=tuple(str(x) for x in raw_disp.get("rich_reasons", ())),  # type: ignore[union-attr]
      )
    raw_passes = data.get("passes", ())
    passes = tuple(PassTiming.from_dict(p) for p in raw_passes)  # type: ignore[union-attr]
    raw_attr = data.get("attribution", ())
    attribution = tuple(FeatureAttribution.from_dict(a) for a in raw_attr)  # type: ignore[union-attr]
    raw_mode = str(data.get("attribution_mode", "none"))
    attr_mode: AttributionMode = raw_mode if raw_mode in ("none", "passes", "ablation") else "none"  # type: ignore[assignment]
    raw_ptx = data.get("ptx")
    ptx = PtxAudit.from_dict(raw_ptx) if isinstance(raw_ptx, Mapping) else None
    raw_recs = data.get("recommendations", ())
    recs = tuple(Recommendation.from_dict(r) for r in raw_recs)  # type: ignore[union-attr]
    ew = data.get("eager_wall_ms")
    gm = data.get("graph_ms")
    ho = data.get("host_overhead_ms")
    return cls(
      device=str(data["device"]),
      backend=str(data["backend"]),
      nworld=int(data["nworld"]),  # type: ignore[arg-type]
      ncam=int(data["ncam"]),  # type: ignore[arg-type]
      resolution=(int(res[0]), int(res[1])),
      warmup=int(data["warmup"]),  # type: ignore[arg-type]
      repeats=int(data["repeats"]),  # type: ignore[arg-type]
      total_ms=float(data["total_ms"]),  # type: ignore[arg-type]
      passes=passes,
      memory=MemoryBreakdown.from_dict(cast(Mapping[str, object], data["memory"])),
      dispatch=dispatch,
      attribution=attribution,
      attribution_mode=attr_mode,
      eager_wall_ms=None if ew is None else float(ew),  # type: ignore[arg-type]
      graph_ms=None if gm is None else float(gm),  # type: ignore[arg-type]
      host_overhead_ms=None if ho is None else float(ho),  # type: ignore[arg-type]
      ptx=ptx,
      recommendations=recs,
    )

  @classmethod
  def from_json(cls, source: str | Path) -> RenderProfile:
    """Loads a `RenderProfile` from a JSON file path or raw JSON string."""
    if isinstance(source, Path) or (isinstance(source, str) and not source.lstrip().startswith("{")):
      raw = Path(source).read_text(encoding="utf-8")
    else:
      raw = source
    return cls.from_dict(json.loads(raw))

  def to_chrome_trace(self, path: str | Path | None = None) -> dict[str, object]:
    """Exports the profile in Chrome Trace Event Format (`chrome://tracing` / Perfetto JSON)."""
    events: list[dict[str, object]] = [
      {"ph": "M", "pid": 1, "tid": 1, "name": "process_name", "args": {"name": "Raywarp Frame Profile"}},
      {"ph": "M", "pid": 1, "tid": 1, "name": "thread_name", "args": {"name": "Pipeline Stages"}},
      {
        "ph": "M",
        "pid": 1,
        "tid": 2,
        "name": "thread_name",
        "args": {"name": f"Feature Attribution ({self.attribution_mode})"},
      },
      {"ph": "M", "pid": 1, "tid": 3, "name": "thread_name", "args": {"name": "VRAM Footprint"}},
    ]
    ts_us = 0.0
    for p in self.passes:
      dur_us = max(p.ms * 1000.0, 0.0)
      events.append(
        {
          "ph": "X",
          "pid": 1,
          "tid": 1,
          "name": p.name,
          "cat": "stage",
          "ts": round(ts_us, 3),
          "dur": round(dur_us, 3),
          "args": {
            "ms": round(p.ms, 4),
            "share_pct": round(p.share * 100.0, 2),
            "launches": p.launches,
          },
        }
      )
      ts_us += dur_us

    attr_ts_us = 0.0
    for a in self.attribution:
      dur_us = max(a.ms * 1000.0, 0.0)
      events.append(
        {
          "ph": "X",
          "pid": 1,
          "tid": 2,
          "name": a.name,
          "cat": f"attribution:{a.mode}",
          "ts": round(attr_ts_us, 3),
          "dur": round(dur_us, 3),
          "args": {
            "ms": round(a.ms, 4),
            "share_pct": round(a.share * 100.0, 2),
            "enabled": a.enabled,
            "notes": a.notes,
          },
        }
      )
      attr_ts_us += dur_us

    detailed_mb = {k: round(v / _MIB, 3) for k, v in self.memory.detailed_categories().items()}
    events.append({"ph": "C", "pid": 1, "tid": 3, "name": "VRAM_MiB", "ts": 0, "args": detailed_mb})

    payload: dict[str, object] = {
      "displayTimeUnit": "ms",
      "traceEvents": events,
      "metadata": {
        "device": self.device,
        "backend": self.backend,
        "tier": self.dispatch.tier if self.dispatch is not None else self.backend,
        "nworld": self.nworld,
        "ncam": self.ncam,
        "resolution": list(self.resolution),
        "total_ms": self.total_ms,
        "total_launches": self.total_launches,
      },
    }
    if path is not None:
      dest = Path(path)
      dest.parent.mkdir(parents=True, exist_ok=True)
      dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload

  def summary(self) -> str:
    """Formats aligned ASCII tables with horizontal `%` bars for stages, attribution, VRAM,
    dispatch tier, PTX spill audit, and ranked recommendations."""
    w, h = self.resolution
    tier_tag = self.dispatch.tier if self.dispatch is not None else self.backend
    lines = [
      f"Raywarp Profile ({self.device}, {self.backend}/{tier_tag}, {self.nworld}w x {self.ncam}c @ {w}x{h}, "
      f"warmup={self.warmup}, repeats={self.repeats})",
    ]
    if self.dispatch is not None:
      lines.append(f"Dispatch: {self.dispatch.summary()}")
    if self.graph_ms is not None and self.host_overhead_ms is not None:
      eager_ref = self.eager_wall_ms if self.eager_wall_ms is not None else self.total_ms
      ovhd_pct = (self.host_overhead_ms / eager_ref * 100.0) if eager_ref > 0.0 else 0.0
      lines.append(
        f"Host Dispatch: eager={eager_ref:.3f} ms, cuda_graph={self.graph_ms:.3f} ms, "
        f"overhead={self.host_overhead_ms:+.3f} ms ({ovhd_pct:.1f}%)"
      )

    # 1. Pipeline Stages
    lines.extend(
      [
        "",
        f"{'Stage':<20} {'Time (ms)':>10} {'Share':>7}  {'Bar':<18} {'Launches':>9}",
        "-" * 70,
      ]
    )
    for p in self.passes:
      lines.append(
        f"{p.name:<20} {p.ms:>10.3f} {p.share * 100.0:>6.1f}%  {ascii_bar(p.share):<18} {p.launches:>9d}"
      )
    lines.append("-" * 70)
    lines.append(
      f"{'TOTAL':<20} {self.total_ms:>10.3f} {100.0:>6.1f}%  {'':<18} {self.total_launches:>9d}  "
      f"({self.fps:.1f} FPS, {self.images_per_sec:.0f} img/s)"
    )

    # 2. Feature Attribution
    if self.attribution:
      lines.extend(
        [
          "",
          f"Feature Attribution ({self.attribution_mode}):",
          f"{'Feature':<22} {'Delta (ms)':>10} {'Share':>7}  {'Bar':<18} {'Notes'}",
          "-" * 74,
        ]
      )
      for a in self.attribution:
        bar = ascii_bar(max(a.share, 0.0))
        lines.append(f"{a.name:<22} {a.ms:>10.3f} {a.share * 100.0:>6.1f}%  {bar:<18} {a.notes}")

    # 3. True Deduplicated VRAM Breakdown (10 fine categories + top buffers + coarse rollup)
    detailed = self.memory.detailed_categories()
    shares = self.memory.detailed_shares()
    lines.extend(
      [
        "",
        f"{'VRAM Category':<20} {'Size (MiB)':>10} {'Share':>7}  {'Bar':<18} {'Bytes':>14}",
        "-" * 75,
      ]
    )
    for name, nbytes in detailed.items():
      sh = shares[name]
      lines.append(f"{name:<20} {nbytes / _MIB:>10.3f} {sh * 100.0:>6.1f}%  {ascii_bar(sh):<18} {nbytes:>14,d}")
    lines.append("-" * 75)
    lines.append(f"{'TOTAL':<20} {self.memory.total_mb:>10.3f} {100.0:>6.1f}%  {'':<18} {self.memory.total_bytes:>14,d}")

    # Compact coarse rollup line preserves full compatibility with the 6-category summary names.
    coarse = self.memory.categories()
    lines.append(
      "Coarse buckets (MiB): " + ", ".join(f"{k}={v / _MIB:.2f}" for k, v in coarse.items())
    )
    if self.memory.mempool_used_bytes is not None and self.memory.mempool_reserved_bytes is not None:
      lines.append(
        f"Warp CUDA mempool: used={self.memory.mempool_used_mb:.3f} MiB, "
        f"peak={self.memory.mempool_reserved_mb:.3f} MiB"
      )
    if self.memory.top_buffers:
      lines.append("")
      lines.append("Top Device Buffers:")
      for b in self.memory.top_buffers[:8]:
        shape_s = f" {b.shape}" if b.shape else ""
        lines.append(f"  {b.mb:>8.2f} MiB  [{b.category:<18}] {b.label}{shape_s}")

    # 4. PTX Spill & LaunchParams Audit
    if self.ptx is not None:
      lines.append("")
      lines.append(self.ptx.summary())

    # 5. Actionable Recommendations
    if self.recommendations:
      lines.append("")
      lines.append("Recommendations:")
      for r in self.recommendations:
        lines.append(f"  - {r.one_liner()}")

    return "\n".join(lines)

  def __str__(self) -> str:
    """Returns the formatted multi-section profile summary."""
    return self.summary()


# --- Launch counter (active ONLY inside Renderer.profile) ----------------------------------------

_COUNTER_LOCK = threading.Lock()
_COUNTER_REFCOUNT = 0
_COUNTER_SAVED: list[tuple[object, str, object]] = []
_COUNTER_LOCAL = threading.local()


def _thread_counters() -> list[_LaunchCounter]:
  """Active `_LaunchCounter` stack for the current thread."""
  stack = getattr(_COUNTER_LOCAL, "stack", None)
  if stack is None:
    stack = []
    _COUNTER_LOCAL.stack = stack
  return stack


def _install_wrapper(target: object, attr: str, *, skip_recorded: bool = False) -> None:
  """Replaces `target.attr` once (caller holds `_COUNTER_LOCK`) if not already wrapped."""
  if any(t is target and a == attr for t, a, _ in _COUNTER_SAVED):
    return
  orig = getattr(target, attr, None)
  if not callable(orig):
    return
  fn = cast(Callable[..., object], orig)

  @functools.wraps(fn)
  def wrapped(*args: object, **kwargs: object) -> object:
    if not (skip_recorded and kwargs.get("record_cmd", False)):
      for counter in _thread_counters():
        counter.count += 1
    return fn(*args, **kwargs)

  _COUNTER_SAVED.append((target, attr, orig))
  setattr(target, attr, wrapped)


class _LaunchCounter:
  """Scoped wrapper counting Warp and OptiX launches while profiling; restored on exit."""

  def __init__(self) -> None:
    self.count = 0

  def __enter__(self) -> _LaunchCounter:
    global _COUNTER_REFCOUNT
    with _COUNTER_LOCK:
      _install_wrapper(wp, "launch", skip_recorded=True)
      _install_wrapper(wp, "launch_tiled", skip_recorded=True)
      _install_wrapper(wp.Launch, "launch")
      optix_mod = sys.modules.get("raywarp.core.trace.optix.thin_optix")
      if isinstance(optix_mod, types.ModuleType):
        for cls_name in ("OptixThinPipeline", "OptixThinFastPipeline", "OptixThinFastRichPipeline"):
          pipeline_cls = getattr(optix_mod, cls_name, None)
          if isinstance(pipeline_cls, type):
            _install_wrapper(pipeline_cls, "trace")
      _COUNTER_REFCOUNT += 1
    _thread_counters().append(self)
    return self

  def __exit__(self, *_: object) -> None:
    global _COUNTER_REFCOUNT
    stack = _thread_counters()
    for i in range(len(stack) - 1, -1, -1):
      if stack[i] is self:
        del stack[i]
        break
    with _COUNTER_LOCK:
      _COUNTER_REFCOUNT -= 1
      if _COUNTER_REFCOUNT == 0:
        for target, attr, orig in reversed(_COUNTER_SAVED):
          setattr(target, attr, orig)
        _COUNTER_SAVED.clear()


# --- Span timing (CUDA events vs CPU perf_counter) -----------------------------------------------


class _FrameTimer:
  """Records per-stage elapsed times and launch counts across `repeats` frames."""

  def __init__(self, device: wp.Device, counter: _LaunchCounter) -> None:
    self._device = device
    self._cuda = device.is_cuda
    self._counter = counter
    self._cpu_ms: dict[str, float] = dict.fromkeys(STAGES, 0.0)
    self._cuda_spans: list[tuple[str, wp.Event, wp.Event]] = []
    self._frame_cuda_spans: list[tuple[wp.Event, wp.Event]] = []
    self._frame_cpu_ms = 0.0
    self._launches: dict[str, int] = dict.fromkeys(STAGES, 0)

  @contextlib.contextmanager
  def frame(self) -> Generator[None]:
    """Times one full frame (summed across repeats)."""
    if self._cuda:
      stream = wp.get_stream(self._device)
      start = wp.Event(self._device, enable_timing=True)
      end = wp.Event(self._device, enable_timing=True)
      stream.record_event(start)
      try:
        yield
      finally:
        stream.record_event(end)
        self._frame_cuda_spans.append((start, end))
    else:
      t0 = time.perf_counter()
      try:
        yield
      finally:
        self._frame_cpu_ms += (time.perf_counter() - t0) * 1000.0

  @contextlib.contextmanager
  def stage(self, name: str) -> Generator[None]:
    """Times one named stage span and attributes its launches to `name`."""
    before = self._counter.count
    if self._cuda:
      stream = wp.get_stream(self._device)
      start = wp.Event(self._device, enable_timing=True)
      end = wp.Event(self._device, enable_timing=True)
      stream.record_event(start)
      try:
        yield
      finally:
        stream.record_event(end)
        self._launches[name] += self._counter.count - before
        self._cuda_spans.append((name, start, end))
    else:
      t0 = time.perf_counter()
      try:
        yield
      finally:
        self._cpu_ms[name] += (time.perf_counter() - t0) * 1000.0
        self._launches[name] += self._counter.count - before

  def resolve(self, repeats: int) -> tuple[float, tuple[PassTiming, ...]]:
    """Synchronises once (on CUDA) and returns `(mean_total_ms, passes)`."""
    totals = dict(self._cpu_ms)
    total_ms = self._frame_cpu_ms
    if self._cuda:
      wp.synchronize_device(self._device)
      for name, start, end in self._cuda_spans:
        totals[name] += float(wp.get_event_elapsed_time(start, end, synchronize=False))
      total_ms = sum(float(wp.get_event_elapsed_time(s, e, synchronize=False)) for s, e in self._frame_cuda_spans)
    inv = 1.0 / repeats
    mean_stage_ms = {name: totals[name] * inv for name in STAGES}
    sum_stages = sum(mean_stage_ms.values())
    mean_total = max(total_ms * inv, sum_stages)
    denom = mean_total if mean_total > 0.0 else 1.0
    passes = tuple(
      PassTiming(
        name=name,
        ms=mean_stage_ms[name],
        launches=round(self._launches[name] * inv),
        share=mean_stage_ms[name] / denom,
      )
      for name in STAGES
    )
    return mean_total, passes


# --- Interval-aware VRAM deduplicator & memory walker --------------------------------------------


class _IntervalSet:
  """Disjoint sorted half-open byte intervals `[start, end)` preventing slice double-counting.

  When warm-cached structures hold slice views into a shared contiguous `blob` (such as relocated
  OptiX GAS buffers), merging `[ptr, ptr + capacity)` guarantees every physical device byte is
  counted at most once regardless of traversal order.
  """

  def __init__(self) -> None:
    self._starts: list[int] = []
    self._ends: list[int] = []

  def claim(self, start: int, end: int) -> int:
    """Claims `[start, end)` and returns the count of newly covered (previously unclaimed) bytes."""
    if end <= start:
      return 0
    starts, ends = self._starts, self._ends
    # First interval whose end >= start (could overlap or abut on the left).
    lo = bisect.bisect_left(ends, start)
    # First interval whose start > end (strictly to the right).
    hi = bisect.bisect_right(starts, end)

    overlap = 0
    for i in range(lo, hi):
      ov_s = max(start, starts[i])
      ov_e = min(end, ends[i])
      if ov_e > ov_s:
        overlap += ov_e - ov_s

    merged_s = start if lo == hi else min(start, starts[lo])
    merged_e = end if lo == hi else max(end, ends[hi - 1])
    starts[lo:hi] = [merged_s]
    ends[lo:hi] = [merged_e]
    return (end - start) - overlap

  @property
  def total_bytes(self) -> int:
    """Total unique bytes currently covered across all disjoint intervals."""
    return sum(e - s for s, e in zip(self._starts, self._ends, strict=True))


def _texture_bytes(tex: wp.Texture) -> int:
  """Estimates allocated device bytes for a Warp texture including its mipmap chain (exact
  block-compressed size for `CompressedTexture2D`)."""
  compressed = getattr(tex, "compressed_bytes", None)
  if compressed is not None:
    return int(compressed)
  width = int(getattr(tex, "width", 0) or 0)
  height = int(getattr(tex, "height", 0) or 0)
  depth = max(int(getattr(tex, "depth", 1) or 1), 1)
  channels = max(int(getattr(tex, "num_channels", 1) or 1), 1)
  dtype = getattr(tex, "dtype", None)
  elem_size = wp.types.type_size_in_bytes(dtype) if dtype is not None else 4
  levels = max(int(getattr(tex, "num_mip_levels", 1) or 1), 1) if getattr(tex, "is_mipmapped", False) else 1
  total = 0
  for level in range(levels):
    lw = max(width >> level, 1)
    lh = max(height >> level, 1)
    ld = max(depth >> level, 1)
    total += lw * lh * ld * channels * elem_size
  return total


def _iter_named_children(label: str, obj: object) -> Iterable[tuple[str, object]]:
  """Yields `(child_label, child_obj)` pairs for VRAM traversal."""
  if isinstance(obj, Mapping):
    return [(f"{label}[{k}]", v) for k, v in obj.items()]
  if isinstance(obj, (list, tuple)):
    return [(f"{label}[{i}]", v) for i, v in enumerate(obj)]
  if isinstance(obj, (set, frozenset)):
    return [(label, v) for v in obj]
  if isinstance(obj, wp.Mesh):
    return [
      (f"{label}.points", obj.points),
      (f"{label}.indices", obj.indices),
      (f"{label}.velocities", obj.velocities),
    ]
  if isinstance(obj, wp.Bvh):
    return [(f"{label}.lowers", obj.lowers), (f"{label}.uppers", obj.uppers)]
  if wp.types.is_struct(obj):
    return [(f"{label}.{name}", getattr(obj, name, None)) for name in _warp_compat.struct_vars(obj)]
  out: list[tuple[str, object]] = []
  obj_dict = getattr(obj, "__dict__", None)
  if isinstance(obj_dict, dict):
    for k, v in obj_dict.items():
      out.append((f"{label}.{k}", v))
  for cls in type(obj).__mro__:
    slots = getattr(cls, "__slots__", ())
    if isinstance(slots, str):
      slots = (slots,)
    for slot in slots:
      if slot not in ("__dict__", "__weakref__"):
        val = getattr(obj, slot, None)
        if val is not None:
          out.append((f"{label}.{slot}", val))
  return out


def _is_leaf_skip(obj: object) -> bool:
  """Whether `obj` is a primitive, module, type, callable, or Warp device/runtime to skip."""
  if obj is None or isinstance(obj, bool | int | float | str | bytes | bytearray | memoryview | type | types.ModuleType):
    return True
  if isinstance(obj, wp.Device) or callable(obj):
    return True
  cls_mod = type(obj).__module__
  return cls_mod.startswith(("numpy", "mujoco", "pxr", "newton", "threading", "_thread", "concurrent", "weakref"))


def _collect_bytes(  # noqa: C901 (walks containers, Warp arrays, and textures with interval dedup)
  roots: Iterable[tuple[str, object] | object],
  device: wp.Device,
  seen_objs: set[int],
  intervals: _IntervalSet,
  *,
  seen_synthetic: set[int] | None = None,
  category: str = "other",
  records: list[VramBufferEntry] | None = None,
) -> int:
  """Accumulates unique, interval-deduplicated device bytes reachable from `roots` on `device`."""
  if seen_synthetic is None:
    seen_synthetic = set()
  stack: list[tuple[str, object]] = []
  for item in roots:
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
      stack.append((item[0], item[1]))
    else:
      stack.append((category, item))

  total = 0
  while stack:
    label, obj = stack.pop()
    if _is_leaf_skip(obj):
      continue
    oid = id(obj)
    if oid in seen_objs:
      continue
    seen_objs.add(oid)
    if isinstance(obj, wp.array):
      if obj.device == device and obj.capacity > 0:
        cap = int(obj.capacity)
        ptr = int(obj.ptr) if obj.ptr else 0
        if ptr != 0:
          added = intervals.claim(ptr, ptr + cap)
        elif -oid not in seen_synthetic:
          seen_synthetic.add(-oid)
          added = cap
        else:
          added = 0
        if added > 0:
          total += added
          if records is not None:
            records.append(
              VramBufferEntry(
                label=label,
                category=category,
                nbytes=added,
                shape=tuple(int(s) for s in obj.shape),
                dtype=str(obj.dtype),
              )
            )
      continue
    if isinstance(obj, wp.Texture):
      tex_dev = getattr(obj, "device", None)
      if tex_dev is None or tex_dev == device:
        tid = int(getattr(obj, "id", 0) or 0)
        key = -(tid if tid != 0 else oid)
        if key not in seen_synthetic:
          seen_synthetic.add(key)
          nbytes = _texture_bytes(obj)
          total += nbytes
          if records is not None and nbytes > 0:
            w = int(getattr(obj, "width", 0) or 0)
            h = int(getattr(obj, "height", 0) or 0)
            d = int(getattr(obj, "depth", 1) or 1)
            shape = (w, h, d) if d > 1 else (w, h)
            records.append(
              VramBufferEntry(
                label=label,
                category=category,
                nbytes=nbytes,
                shape=shape,
                dtype=str(getattr(obj, "dtype", "")),
              )
            )
      continue
    if type(obj).__module__.startswith("warp.") and not (
      isinstance(obj, wp.Mesh | wp.Bvh) or wp.types.is_struct(obj)
    ):
      continue
    stack.extend(_iter_named_children(label, obj))
  return total


def _backend_subcomponents(renderer: Renderer[Any]) -> tuple[object | None, object | None, object | None]:
  """Returns `(optix_scene, wavefront, tracer)` from `renderer._backend` without importing OptiX."""
  backend = renderer._backend  # noqa: SLF001
  optix_r = getattr(backend, "optix", None)
  if optix_r is not None:
    wf = getattr(optix_r, "wavefront", None)
    tracer = getattr(wf, "tracer", None) if wf is not None else None
    return getattr(optix_r, "scene", None), wf, tracer
  wf = getattr(backend, "_wavefront", None)
  tracer = getattr(wf, "tracer", None) if wf is not None else None
  return None, wf, tracer


def measure_memory[S](renderer: Renderer[S], *, top_n: int = 12) -> MemoryBreakdown:  # noqa: PLR0915
  """Measures the deduplicated, 10-category VRAM footprint of `renderer` and its `GpuScene`."""
  device = renderer.device
  scene = renderer.scene
  seen_objs: set[int] = {id(renderer), id(scene)}
  intervals = _IntervalSet()
  seen_synthetic: set[int] = set()
  records: list[VramBufferEntry] = []

  def collect(cat: str, roots: Iterable[tuple[str, object]]) -> int:
    return _collect_bytes(
      roots,
      device,
      seen_objs,
      intervals,
      seen_synthetic=seen_synthetic,
      category=cat,
      records=records,
    )

  # 1. Split `renderer._buffers` cleanly into user-requested outputs vs internal G-buffer outputs.
  bufs = renderer._buffers  # noqa: SLF001
  user_kinds = renderer.settings.outputs.kinds
  user_roots: list[tuple[str, object]] = []
  internal_out_roots: list[tuple[str, object]] = []
  specs = getattr(bufs, "_specs", {})
  flat = getattr(bufs, "flat", {})
  for buf_name, spec in specs.items():
    arr = flat.get(buf_name)
    if arr is None:
      continue
    view_name = getattr(spec, "view", None)
    if getattr(spec, "on", False) and view_name in user_kinds:
      user_roots.append((f"outputs.{view_name}", arr))
    else:
      internal_out_roots.append((f"internal_gbuf.{buf_name}", arr))
  motion_arr = getattr(bufs, "motion", None)
  if motion_arr is not None:
    if "motion" in user_kinds:
      user_roots.append(("outputs.motion", motion_arr))
    else:
      internal_out_roots.append(("internal_gbuf.motion", motion_arr))

  user_outputs_bytes = collect("user_outputs", user_roots)
  internal_out_roots.append(("buffers.meta", bufs))
  if renderer._lr_buffers is not None:  # noqa: SLF001
    internal_out_roots.append(("tsr.lr_buffers", renderer._lr_buffers))  # noqa: SLF001
  internal_outputs_bytes = collect("internal_gbuf_post", internal_out_roots)

  # 2. Textures & environment maps.
  textures_bytes = collect(
    "textures",
    (
      ("scene.textures", scene.textures),
      ("scene.texture_array", scene.texture_array),
      ("scene.tex_size", scene.tex_size),
      ("scene.tex_layout", scene.tex_layout),
      ("scene.environment", scene.environment),
      ("scene.ies", scene.ies),
      ("tables.dfg", renderer._tables.dfg),  # noqa: SLF001
      ("tables.cloth_lut", renderer._tables.layers[2] if renderer._tables.layers is not None else None),  # noqa: SLF001
      ("lut3d", renderer._lut),  # noqa: SLF001
    ),
  )

  optix_scene, wavefront, tracer = _backend_subcomponents(renderer)

  # 3. GI probes & light visibility grid.
  gi_roots: list[tuple[str, object]] = [
    ("baked", renderer._baked),  # noqa: SLF001
    ("tables.no_gi", renderer._tables.no_gi),  # noqa: SLF001
    ("local_probes", renderer._local_probes),  # noqa: SLF001
  ]
  if wavefront is not None:
    gi_roots.append(("wavefront.gi_buf", getattr(wavefront, "_gi_buf", None)))
  gi_lightgrid_bytes = collect("gi_lightgrid", gi_roots)

  # 4. TAA / TSR temporal history.
  taa_tsr_bytes = collect(
    "taa_tsr_history",
    (
      ("history", renderer._history),  # noqa: SLF001
      ("taa", renderer._taa),  # noqa: SLF001
      ("tsr", renderer._tsr),  # noqa: SLF001
    ),
  )

  # 5. Reflection & Glass compaction / wavefront queues.
  rq_roots: list[tuple[str, object]] = []
  if tracer is not None:
    rq_roots.extend(
      [
        ("optix.refl_queue", getattr(tracer, "_refl_queue", None)),
        ("optix.glass_queue_slots", getattr(tracer, "_glass_queue_slots", None)),
        ("optix.glass_queue_count", getattr(tracer, "_glass_queue_count", None)),
        ("optix.glass_queue_ptrs", getattr(tracer, "_glass_queue_ptrs", None)),
      ]
    )
  if wavefront is not None:
    rq_roots.extend(
      [
        ("wavefront.scratch", getattr(wavefront, "scratch", None)),
        ("software.inline_fast", getattr(wavefront, "_sw_inline_fast", None)),
      ]
    )
  refl_glass_bytes = collect("refl_glass_queues", rq_roots)

  # 6. Soft shadow penumbra & temporal compaction buffers.
  pen_roots: list[tuple[str, object]] = []
  if tracer is not None:
    pen_roots.extend(
      [
        ("optix.penumbra.soft_buf", getattr(tracer, "_soft_buf", None)),
        ("optix.penumbra.unsh_buf", getattr(tracer, "_unsh_buf", None)),
        ("optix.penumbra.soft_meta", getattr(tracer, "_soft_meta", None)),
        ("optix.shadow_compaction", getattr(tracer, "_shadow_compaction", None)),
      ]
    )
  penumbra_bytes = collect("penumbra_bufs", pen_roots)

  # 7. Post-processing & screen-space scratch (folded into `internal_gbuf_post`).
  post_roots: list[tuple[str, object]] = [
    ("imaging", renderer._imaging),  # noqa: SLF001
    ("contact_ao.proxies", renderer._proxies),  # noqa: SLF001
    ("area_shadows", renderer._area),  # noqa: SLF001
    ("rtao", renderer._rtao),  # noqa: SLF001
    ("svgf", renderer._svgf),  # noqa: SLF001
    ("decals", renderer._decals),  # noqa: SLF001
    ("sensor", renderer._sensor),  # noqa: SLF001
  ]
  if wavefront is not None:
    post_roots.append(("wavefront.sss_mask", getattr(wavefront, "_sss_mask_buf", None)))
  post_scratch_bytes = collect("internal_gbuf_post", post_roots)

  # 8. Scene Geometry (meshes, instances, deformables).
  geometry_bytes = collect(
    "geometry",
    (
      ("scene.meshes", scene.meshes),
      ("scene.mesh_instances", scene.mesh_instances),
      ("scene.deformables", scene.deformables),
      ("scene.instance_type", scene.instance_type),
      ("scene.material_uv", scene.material_uv),
      ("scene.layers", scene.layers),
    ),
  )

  # 9. Acceleration structures (OptiX BLAS/TLAS/OMM + Software BVH).
  bvh_roots: list[tuple[str, object]] = [
    ("software.bvh", renderer._software),  # noqa: SLF001
  ]
  if optix_scene is not None:
    bvh_roots.append(("optix.accel", optix_scene))
  bvh_roots.append(("backend", renderer._backend))  # noqa: SLF001
  optix_bvh_bytes = collect("optix_bvh", bvh_roots)

  # 10. Per-world tables & remaining misc buffers (grouped into `other` in 10-cat view).
  per_world_tables_bytes = collect(
    "other",
    (
      ("scene.tables", scene.tables),
      ("per_world", renderer._per_world),  # noqa: SLF001
      ("absent", renderer._absent),  # noqa: SLF001
      ("tables", renderer._tables),  # noqa: SLF001
    ),
  )
  other_misc_bytes = collect(
    "other",
    (
      ("camera_rig", renderer._rig),  # noqa: SLF001
      ("lr_camera_rig", renderer._lr_rig),  # noqa: SLF001
      ("active_worlds", renderer._active),  # noqa: SLF001
      ("watch", renderer._watch),  # noqa: SLF001
      ("seed", renderer._seed),  # noqa: SLF001
      ("scene.headlight", scene.headlight),
      ("scene.derive_inputs", scene.derive_inputs),
      ("scene.optics_inputs", scene.optics_inputs),
      ("scene.segment_id", scene.segment_id),
      ("scene.binding", scene.binding),
    ),
  )

  detailed_bytes: dict[str, int] = {
    "geometry": geometry_bytes,
    "textures": textures_bytes,
    "optix_bvh": optix_bvh_bytes,
    "gi_lightgrid": gi_lightgrid_bytes,
    "taa_tsr_history": taa_tsr_bytes,
    "refl_glass_queues": refl_glass_bytes,
    "penumbra_bufs": penumbra_bytes,
    "internal_gbuf_post": internal_outputs_bytes + post_scratch_bytes,
    "user_outputs": user_outputs_bytes,
    "other": per_world_tables_bytes + other_misc_bytes,
  }

  # Sort largest unique buffers for quick VRAM triage.
  records.sort(key=lambda r: r.nbytes, reverse=True)
  top_buffers = tuple(records[: max(top_n, 0)])

  mempool_used: int | None = None
  mempool_reserved: int | None = None
  if device.is_cuda and wp.is_mempool_enabled(device):
    mempool_used = wp.get_mempool_used_mem_current(device)
    mempool_reserved = wp.get_mempool_used_mem_high(device)

  return MemoryBreakdown(
    geometry_bvh_bytes=geometry_bytes + optix_bvh_bytes,
    textures_bytes=textures_bytes,
    gi_bakes_bytes=gi_lightgrid_bytes,
    outputs_bytes=user_outputs_bytes + internal_outputs_bytes,
    per_world_tables_bytes=per_world_tables_bytes,
    scratch_other_bytes=taa_tsr_bytes + refl_glass_bytes + penumbra_bytes + post_scratch_bytes + other_misc_bytes,
    mempool_used_bytes=mempool_used,
    mempool_reserved_bytes=mempool_reserved,
    detailed_bytes=detailed_bytes,
    top_buffers=top_buffers,
  )


# --- Profiled frame execution --------------------------------------------------------------------


def _run_profiled_frame[S](
  renderer: Renderer[S],
  sim: S | None,
  seed: wp.array[wp.int32, [1]],
  timer: _FrameTimer,
) -> None:
  """Executes one eager frame of `renderer`, recording every stage in `timer`."""
  backend = renderer._backend  # noqa: SLF001
  backend.prepare(renderer.context())
  capturing = device_caps(renderer.device).capturing()
  if not capturing:
    renderer._before_replay(sim)  # noqa: SLF001

  with timer.frame():
    with timer.stage("active_worlds"):
      if renderer._active.ids is not None:  # noqa: SLF001
        renderer._active.update()  # noqa: SLF001
        renderer._reset_worlds(renderer._active.resumed)  # noqa: SLF001

    with timer.stage("device_writes"):
      renderer._device_writes(sim)  # noqa: SLF001
      slots = renderer._scene_slots(sim)  # noqa: SLF001
      frame = renderer._per_world.frame(slots, absent=renderer._absent, env_lit=renderer.features.env_lit)  # noqa: SLF001

    with timer.stage("lights_pack"):
      renderer._pack_lights(frame)  # noqa: SLF001

    with timer.stage("look_prepare"):
      look = {name: renderer._per_world.renderer_field(name) for name in transform.PER_WORLD_FIELDS}  # noqa: SLF001
      renderer._tables.grading.prepare(look)  # noqa: SLF001

    with timer.stage("camera_rig"):
      renderer._rig.pose(  # noqa: SLF001
        slots.get("camera.pos"),
        slots.get("camera.rot"),
        frame.camera_fovy,
        frame.camera_intrinsics,
        frame.camera_distortion,
        renderer._tables.launch_worlds,  # noqa: SLF001
      )

    with timer.stage("temporal_history"):
      history = renderer._history  # noqa: SLF001
      if history is not None:
        history.begin(
          frame,
          renderer._rig.pos,  # noqa: SLF001
          renderer._rig.rot,  # noqa: SLF001
          taa=renderer.settings.taa_enabled(),
          svgf=renderer.settings.svgf_enabled(),
          rtao=renderer.settings.rtao_enabled(),
        )

    with timer.stage("accel_update"):
      ctx = renderer.context()
      backend.refit(ctx, frame)

    with timer.stage("gi_bakes"):
      ctx = renderer._bake(ctx, frame)  # noqa: SLF001
      ctx = renderer._ensure_local_probes(ctx, frame)  # noqa: SLF001

    with timer.stage("primary_trace"):
      if renderer.features.counters:
        renderer._tables.counters.zero_()  # noqa: SLF001
      backend.launch(ctx, frame, seed)

    with timer.stage("area_shadows"):
      renderer._run_area(ctx, frame, seed)  # noqa: SLF001

    with timer.stage("imaging_display"):
      renderer._run_rtao(ctx, frame, seed)  # noqa: SLF001
      renderer._run_svgf(ctx, frame)  # noqa: SLF001
      renderer._run_decals(frame)  # noqa: SLF001
      renderer._run_imaging(frame)  # noqa: SLF001

    with timer.stage("temporal_history"):
      renderer._end_frame(frame)  # noqa: SLF001

    with timer.stage("sensor_post"):
      renderer._run_sensor(frame, seed)  # noqa: SLF001
      renderer._run_lut()  # noqa: SLF001

    with timer.stage("validation"):
      every = current_tuning().validate_every
      renderer._watch.end(sim, frame, renderer.features, every=every, capturing=capturing)  # noqa: SLF001


# --- Feature Attribution (Fast Pass Grouping & Deep Controlled Ablation) -------------------------


def _passes_attribution(passes: tuple[PassTiming, ...], total_ms: float) -> tuple[FeatureAttribution, ...]:
  """Zero-overhead feature grouping directly from already-timed pipeline stages."""
  by_name = {p.name: p.ms for p in passes}
  denom = total_ms if total_ms > 0.0 else 1.0
  groups = (
    ("tlas_refit", by_name.get("accel_update", 0.0), "TLAS/BVH refit"),
    ("gi_bakes", by_name.get("gi_bakes", 0.0), "SVOPP GI & local probes"),
    ("primary_and_shading", by_name.get("primary_trace", 0.0), "trace + direct/shadow/refl/glass"),
    ("area_shadows", by_name.get("area_shadows", 0.0), "stochastic area shadow rays"),
    ("temporal_history", by_name.get("temporal_history", 0.0), "motion & temporal state"),
    (
      "imaging_and_post",
      by_name.get("imaging_display", 0.0) + by_name.get("sensor_post", 0.0),
      "TAA/TSR, Contact AO, SVGF, bloom, ISP",
    ),
    (
      "scene_prep_and_sync",
      by_name.get("active_worlds", 0.0)
      + by_name.get("device_writes", 0.0)
      + by_name.get("lights_pack", 0.0)
      + by_name.get("look_prepare", 0.0)
      + by_name.get("camera_rig", 0.0)
      + by_name.get("validation", 0.0),
      "binding, lights, cameras, validation",
    ),
  )
  return tuple(
    FeatureAttribution(name=name, ms=ms, share=ms / denom, enabled=ms > 0.0, mode="passes", notes=notes)
    for name, ms, notes in groups
  )


def _time_renderer_ms[S](
  renderer: Renderer[S],
  sim: S | None,
  seed: wp.array[wp.int32, [1]],
  *,
  warmup: int,
  repeats: int,
) -> float:
  """Times `renderer.eager_frame` over `repeats` frames (CUDA events on GPU, wall clock on CPU)."""
  for _ in range(warmup):
    renderer.eager_frame(sim, seed, polled=False)
  if renderer.device.is_cuda:
    wp.synchronize_device(renderer.device)
    stream = wp.get_stream(renderer.device)
    start = wp.Event(renderer.device, enable_timing=True)
    end = wp.Event(renderer.device, enable_timing=True)
    stream.record_event(start)
    for _ in range(repeats):
      renderer.eager_frame(sim, seed, polled=False)
    stream.record_event(end)
    wp.synchronize_device(renderer.device)
    return float(wp.get_event_elapsed_time(start, end, synchronize=False)) / repeats
  t0 = time.perf_counter()
  for _ in range(repeats):
    renderer.eager_frame(sim, seed, polled=False)
  return (time.perf_counter() - t0) * 1000.0 / repeats


def _apply_full_settings[S](renderer: Renderer[S], target: RenderSettings) -> None:
  """Applies every settings group of `target` to `renderer` via `update_settings`."""
  renderer.update_settings(**{f.name: getattr(target, f.name) for f in dataclasses.fields(target)})


def _run_ablation_attribution[S](  # noqa: C901, PLR0915 (controlled multi-step feature ladder)
  renderer: Renderer[S],
  sim: S | None,
  seed: wp.array[wp.int32, [1]],
  *,
  baseline_ms: float,
  baseline_passes: tuple[PassTiming, ...],
  warmup: int,
  repeats: int,
) -> tuple[FeatureAttribution, ...]:
  """Runs a controlled incremental ablation ladder isolating each active feature's marginal ms.

  Guaranteed to restore the caller's exact `settings`, `outputs`, bound external output arrays,
  and render counter inside `try / finally`.
  """
  orig_settings = renderer.settings
  orig_bound = dict(renderer._buffers.bound)  # noqa: SLF001
  orig_renders = renderer._renders  # noqa: SLF001
  ab_warmup = max(warmup, 1) if renderer.device.is_cuda else warmup
  ab_repeats = max(repeats, 1)

  tlas_ms = next((p.ms for p in baseline_passes if p.name == "accel_update"), 0.0)
  denom = baseline_ms if baseline_ms > 0.0 else 1.0
  entries: list[FeatureAttribution] = [
    FeatureAttribution(
      name="tlas_refit",
      ms=tlas_ms,
      share=tlas_ms / denom,
      enabled=tlas_ms > 0.0,
      mode="ablation",
      notes="direct accel_update stage",
    )
  ]

  # Minimal valid base configuration with every optional feature turned off.
  base_minimal = RenderSettings(
    outputs=Outputs.of("depth"),
    aa=AntiAliasing(spp=1, mode="none", tsr="off", scale=1.0),
    shadows=Shadows(enabled=False, filter="off", samples=1, area_rays=0),
    lighting=dataclasses.replace(orig_settings.lighting, contact_ao=0.0, rtao=False),
    environment=orig_settings.environment,
    reflections=Reflections(enabled=False),
    transparency=Transparency(enabled=False),
    gi=GI(enabled=False),
    openpbr=orig_settings.openpbr,
    surfaces=orig_settings.surfaces,
    post=dataclasses.replace(
      orig_settings.post,
      bloom_strength=0.0,
      denoiser="off",
      sss_strength=0.0,
      dof_aperture=0.0,
    ),
    atmosphere=orig_settings.atmosphere,
    exposure=dataclasses.replace(orig_settings.exposure, mode="manual"),
    grading=dataclasses.replace(orig_settings.grading, enabled=False, lut=None),
    sensor=Sensor(),
    performance=orig_settings.performance,
  )

  # Build ordered ablation ladder (only activating features that are enabled in `orig_settings`).
  steps: list[tuple[str, RenderSettings, str]] = [
    ("geometry_traversal", base_minimal, "depth-only primary traversal"),
  ]
  cur = base_minimal

  if orig_settings.outputs.shaded:
    # Step 1: Materials + Direct Lighting (unshadowed, 1-SPP RGB).
    cur = dataclasses.replace(cur, outputs=Outputs.of("rgb"))
    steps.append(("materials_and_direct", cur, "unshadowed shading + direct lights"))

    # Step 2: Hard Shadows (1-ray, filter="none").
    if orig_settings.shadows.enabled:
      hard_sh = dataclasses.replace(
        orig_settings.shadows,
        enabled=True,
        filter="off",
        samples=1,
        area_rays=0,
      )
      cur = dataclasses.replace(cur, shadows=hard_sh)
      steps.append(("hard_shadows", cur, f"1-ray hard shadows (max_casters={hard_sh.max_casters})"))

      # Step 3: Soft Penumbra / multi-sample / area shadows.
      if (
        orig_settings.shadows.filter != "off"
        or orig_settings.shadows.samples > 1
        or orig_settings.shadows.area_rays > 0
      ):
        cur = dataclasses.replace(cur, shadows=orig_settings.shadows)
        steps.append(
          (
            "soft_penumbra",
            cur,
            f"filter={orig_settings.shadows.filter}, samples={orig_settings.shadows.samples}",
          )
        )

    # Step 4: Probe GI.
    if orig_settings.gi.enabled:
      cur = dataclasses.replace(cur, gi=orig_settings.gi)
      steps.append(("gi", cur, "SVOPP GI / probe irradiance"))

    # Step 5: Reflections.
    if orig_settings.reflections.enabled:
      cur = dataclasses.replace(cur, reflections=orig_settings.reflections)
      steps.append(("reflections", cur, f"mode={orig_settings.reflections.mode}"))

    # Step 6: Glass / Transparency.
    if orig_settings.transparency.enabled:
      cur = dataclasses.replace(cur, transparency=orig_settings.transparency)
      steps.append(("glass_transmission", cur, f"max_layers={orig_settings.transparency.max_layers}"))

    # Step 7: Contact AO / RTAO.
    if orig_settings.lighting.contact_ao > 0.0 or orig_settings.lighting.rtao:
      cur = dataclasses.replace(cur, lighting=orig_settings.lighting)
      ao_tag = "RTAO + Contact AO" if orig_settings.lighting.rtao else f"contact_ao={orig_settings.lighting.contact_ao:.2f}"
      steps.append(("contact_ao", cur, ao_tag))

    # Step 8: AA (non-TSR) + Auto-Exposure + Grading + Sensor + Full Outputs.
    need_display_step = (
      orig_settings.aa.mode != "none"
      or orig_settings.aa.spp > 1
      or orig_settings.exposure != cur.exposure
      or orig_settings.grading != cur.grading
      or orig_settings.sensor != cur.sensor
      or orig_settings.outputs != cur.outputs
    )
    if need_display_step:
      aa_no_tsr = dataclasses.replace(orig_settings.aa, tsr="off", scale=1.0)
      step_outputs = orig_settings.outputs
      if aa_no_tsr.fxaa_enabled() and step_outputs.depth is None:
        step_outputs = dataclasses.replace(step_outputs, depth=orig_settings.outputs.depth)
      cur = dataclasses.replace(
        cur,
        aa=aa_no_tsr,
        exposure=orig_settings.exposure,
        grading=orig_settings.grading,
        sensor=orig_settings.sensor,
        outputs=step_outputs,
      )
      steps.append(("taa_and_display", cur, f"aa={aa_no_tsr.mode} spp={aa_no_tsr.spp}, display/grading"))

    # Step 9: Neural / Analytic TSR (can yield negative delta = net speedup!).
    if orig_settings.tsr_enabled():
      cur = dataclasses.replace(cur, aa=orig_settings.aa)
      steps.append(("tsr", cur, f"tsr={orig_settings.aa.tsr}, scale={orig_settings.aa.scale:g}"))

    # Step 10: HDR Bloom.
    if orig_settings.post.bloom_strength > 0.0:
      cur = dataclasses.replace(
        cur,
        post=dataclasses.replace(
          cur.post,
          bloom_strength=orig_settings.post.bloom_strength,
          bloom_threshold=orig_settings.post.bloom_threshold,
          bloom_knee=orig_settings.post.bloom_knee,
        ),
      )
      steps.append(("bloom", cur, f"bloom_strength={orig_settings.post.bloom_strength:.2f}"))

    # Step 11: SVGF Denoiser.
    if orig_settings.svgf_enabled():
      cur = dataclasses.replace(cur, post=dataclasses.replace(cur.post, denoiser=orig_settings.post.denoiser))
      steps.append(("svgf", cur, "SVGF temporal+spatial denoiser"))

    # Step 12: Remaining post effects (SSS, DoF) if any.
    if cur != orig_settings:
      cur = orig_settings
      steps.append(("post_other", cur, "remaining post/output settings"))

  try:
    prev_ms = tlas_ms
    for step_name, cfg, note in steps:
      try:
        cfg.check()
        _apply_full_settings(renderer, cfg)
      except ValueError:
        # Skip any intermediate combination incompatible with a custom camera/output rig.
        continue
      if cfg == orig_settings:
        step_ms = baseline_ms
      else:
        step_ms = _time_renderer_ms(renderer, sim, seed, warmup=ab_warmup, repeats=ab_repeats)
      if step_name == "geometry_traversal":
        delta = max(step_ms - tlas_ms, 0.0)
      elif step_name == "tsr":
        delta = step_ms - prev_ms  # Allow negative delta to show net TSR speedup.
      else:
        delta = max(step_ms - prev_ms, 0.0)
      prev_ms = step_ms
      entries.append(
        FeatureAttribution(
          name=step_name,
          ms=delta,
          share=delta / denom,
          enabled=True,
          mode="ablation",
          notes=note,
        )
      )
  finally:
    # Restore caller settings, outputs, external output bindings, and render count.
    _apply_full_settings(renderer, orig_settings)
    if orig_bound:
      renderer.bind_outputs(**orig_bound)
    renderer._renders = orig_renders  # noqa: SLF001

  return tuple(entries)


def _measure_cuda_graph_ms[S](
  renderer: Renderer[S],
  sim: S | None,
  seed: wp.array[wp.int32, [1]],
  active: wp.array[wp.int32, [int]] | None,
  *,
  warmup: int,
  repeats: int,
) -> float | None:
  """Measures mean CUDA-graph replay time (`ms`) on CUDA devices; returns `None` on CPU."""
  if not (renderer.device.is_cuda and device_caps(renderer.device).graphs):
    return None
  orig_renders = renderer._renders  # noqa: SLF001
  orig_disable_lock = getattr(renderer, "_capture_disable_exposure_lock", False)
  try:
    captured = renderer.capture(sim=sim, seed=seed, active=active)
    for _ in range(max(warmup, 1)):
      captured.launch(sim)
    wp.synchronize_device(renderer.device)
    t0 = time.perf_counter()
    for _ in range(repeats):
      captured.launch(sim)
    wp.synchronize_device(renderer.device)
    return (time.perf_counter() - t0) * 1000.0 / repeats
  finally:
    renderer._capture_disable_exposure_lock = orig_disable_lock  # noqa: SLF001
    renderer._renders = orig_renders  # noqa: SLF001


# --- Main profiler entry point -------------------------------------------------------------------


def profile_renderer[S](
  renderer: Renderer[S],
  sim: S | None = None,
  *,
  seed: int | wp.array[wp.int32, [1]] = 0,
  active: wp.array[wp.int32, [int]] | None = None,
  warmup: int = 0,
  repeats: int = 1,
  attribute: bool = False,
  attribution: AttributionMode | None = None,
  ptx: bool = False,
  graph: bool = False,
) -> RenderProfile:
  """Profiles `renderer` over `repeats` measured frames (after `warmup` warmup frames).

  Args:
    renderer: open `Renderer` to profile.
    sim: simulator state passed to each frame (None for static scenes).
    seed: render seed (int or 1-element int32 device array).
    active: optional active world list (as in `Renderer.render`).
    warmup: number of unmeasured warmup frames to run before profiling (>= 0).
    repeats: number of measured frames to average (>= 1).
    attribute: shorthand for `attribution="ablation"` (runs controlled incremental ablation ladder).
    attribution: `"passes"` (zero extra renders, default), `"ablation"` (marginal feature deltas),
      or `"none"`.
    ptx: when True, audits OptiX PTX `.local` stack spills, `vprintf`, `call.uni`, and
      `LaunchParams` struct sizes.
    graph: when True on CUDA, captures and times a CUDA Graph replay to measure host launch
      overhead (`eager_wall_ms - graph_ms`). Gracefully ignored (`None`) on CPU.

  Returns:
    `RenderProfile` with per-pass timings, launch counts, execution tier & fallback reasons,
    deduplicated 10-category VRAM breakdown, feature attribution, optional PTX audit, ranked
    recommendations, `.summary()`, `.to_dict()`, `.to_json()`, `.to_chrome_trace()`, and `.diff()`.
  """
  renderer._check_open("profile")  # noqa: SLF001
  warmup = arguments.check_int("warmup", warmup, low=0)
  repeats = arguments.check_int("repeats", repeats, low=1)
  if attribution is None:
    attr_mode: AttributionMode = "ablation" if attribute else "passes"
  else:
    if attribution not in ("none", "passes", "ablation"):
      raise ValueError(f"attribution must be 'none', 'passes', or 'ablation', got {attribution!r}")
    if attribute and attribution == "none":
      raise ValueError("attribute=True conflicts with attribution='none'")
    attr_mode = attribution

  seed_array = renderer._seed_array(seed)  # noqa: SLF001
  renderer._check_sim(sim)  # noqa: SLF001
  renderer._use_active(active)  # noqa: SLF001

  for _ in range(warmup):
    renderer.eager_frame(sim, seed_array, polled=False)
    renderer._renders += 1  # noqa: SLF001
  if warmup > 0 and renderer.device.is_cuda:
    wp.synchronize_device(renderer.device)

  t_wall0 = time.perf_counter()
  with _LaunchCounter() as counter:
    timer = _FrameTimer(renderer.device, counter)
    for _ in range(repeats):
      _run_profiled_frame(renderer, sim, seed_array, timer)
      renderer._renders += 1  # noqa: SLF001
    total_ms, passes = timer.resolve(repeats)
  eager_wall_ms = (time.perf_counter() - t_wall0) * 1000.0 / repeats

  # Execution tier & Wavefront fallback reasons (zero extra launches).
  dispatch = explain_dispatch(renderer.context(), backend=renderer.features.traversal)

  # True deduplicated VRAM breakdown (before ablation mutates any temporary allocations).
  memory = measure_memory(renderer)

  # Optional CUDA graph timing & host dispatch overhead.
  graph_ms = (
    _measure_cuda_graph_ms(renderer, sim, seed_array, active, warmup=warmup, repeats=repeats)
    if graph
    else None
  )
  host_overhead_ms = (eager_wall_ms - graph_ms) if graph_ms is not None else None

  # Feature-level attribution.
  if attr_mode == "ablation":
    feature_attr = _run_ablation_attribution(
      renderer,
      sim,
      seed_array,
      baseline_ms=total_ms,
      baseline_passes=passes,
      warmup=warmup,
      repeats=repeats,
    )
  elif attr_mode == "passes":
    feature_attr = _passes_attribution(passes, total_ms)
  else:
    feature_attr = ()

  # Optional PTX spill & LaunchParams audit.
  ptx_audit = profile_ptx(renderer) if ptx else None

  base_profile = RenderProfile(
    device=str(renderer.device),
    backend=renderer.features.traversal,
    nworld=renderer.nworld,
    ncam=renderer.ncam,
    resolution=(renderer.width, renderer.height),
    warmup=warmup,
    repeats=repeats,
    total_ms=total_ms,
    passes=passes,
    memory=memory,
    dispatch=dispatch,
    attribution=feature_attr,
    attribution_mode=attr_mode,
    eager_wall_ms=eager_wall_ms,
    graph_ms=graph_ms,
    host_overhead_ms=host_overhead_ms,
    ptx=ptx_audit,
  )
  recs = advise_profile(
    base_profile,
    settings=renderer.settings,
    features=renderer.features,
    scene=renderer.scene,
  )
  return dataclasses.replace(base_profile, recommendations=recs)


def _main(argv: list[str] | None = None) -> int:
  """Lightweight module CLI (`python -m raywarp.core.pipeline.profiler`)."""
  p = argparse.ArgumentParser(
    prog="python -m raywarp.core.pipeline.profiler",
    description="Inspect OptiX PTX spills/LaunchParams or diff two saved Raywarp profile JSON files.",
  )
  p.add_argument("--diff", nargs=2, metavar=("BEFORE_JSON", "AFTER_JSON"), help="diff two saved profile JSONs")
  p.add_argument("--markdown", action="store_true", help="format diff output as Markdown")
  p.add_argument("--ptx", action="store_true", help="run PTX spill & LaunchParams budget audit")
  args = p.parse_args(argv)
  if args.diff:
    before = RenderProfile.from_json(args.diff[0])
    after = RenderProfile.from_json(args.diff[1])
    diff = compare_profiles(before, after, before_label=args.diff[0], after_label=args.diff[1])
    print(diff.to_markdown() if args.markdown else diff.summary())
    return 0
  if args.ptx:
    print(profile_ptx().summary())
    return 0
  p.print_help()
  return 0


if __name__ == "__main__":
  raise SystemExit(_main())
