"""Unit tests for the built-in Raywarp profiler suite: interval VRAM deduplication, `@wp.struct`
walking, dispatch/fallback explanation, feature ablation + state restoration, PTX spill parsing,
bottleneck advisor, exports, profile diffs, fleet sweeps, scaling/cliff reports, and CLI."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp import cli
from raywarp.core.pipeline import profiler
from raywarp.core.pipeline.profiler import (
  LAUNCH_PARAMS_BUDGET_BYTES,
  STAGES,
  VRAM_CATEGORIES,
  FeatureAttribution,
  LaunchParamsEntry,
  MemoryBreakdown,
  PassTiming,
  ProfileSuite,
  PtxAudit,
  PtxModuleReport,
  RenderProfile,
  ScalingPoint,
  WorkloadSpec,
  advise_profile,
  analyze_ptx,
  analyze_scaling,
  compare_profiles,
  profile_ptx,
  profile_scaling,
  profile_sweep,
)
from raywarp.core.trace.optix.dispatch import DispatchExplanation, explain_dispatch, explain_fallback


def _demo_scene(*, with_light_count: int = 1) -> rw.Scene:
  """Small CPU test scene with textured geometry, mesh quad, lights, and a camera."""
  b = rw.SceneBuilder()
  img = np.full((16, 16, 4), 180, dtype=np.uint8)
  tex = b.add_texture(img, colorspace="srgb")
  mat = b.add_material(
    rw.Material(
      base_color=(0.7, 0.4, 0.25),
      specular_roughness=0.25,
      textures=((rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(tex)),),
    )
  )
  verts = np.array([[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]], dtype=np.float32)
  faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
  mesh = b.add_mesh(verts, faces)
  b.add_instance("mesh", material=mat, mesh=mesh, xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_instance("box", material=mat, size=(0.4, 0.4, 0.4), xform=np.c_[np.eye(3), [0.0, 0.0, 0.5]])
  for i in range(with_light_count):
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        treat_as_point=True,
        intensity=10.0,
        xform=np.c_[np.eye(3), [1.5 + 0.2 * i, -1.5, 3.0]],
      )
    )
  b.add_camera("cam", rw.scene.Camera(xform=np.c_[np.eye(3), [0.0, 0.0, 3.5]]))
  return b.build()


@pytest.fixture(scope="module")
def cpu_scene() -> rw.GpuScene[None]:
  with wp.ScopedDevice("cpu"):
    return rw.upload(_demo_scene(with_light_count=3))


# --- 1. Interval-based warm-GAS slice deduplication & @wp.struct walking -------------------------


def test_interval_dedup_eliminates_warm_gas_blob_double_counting() -> None:
  """Slice views sharing a contiguous backing `blob` (as in warm-cached `Accel.relocated`) must
  never be double-counted regardless of traversal order."""
  dev = wp.get_device("cpu")
  blob = wp.zeros(4096, dtype=wp.uint64, device=dev)  # 32,768 bytes
  assert int(blob.capacity) == 4096 * 8

  # Simulate `Accel.relocated` entries holding slice views into `blob` plus `keep=(blob,)`.
  v0 = blob[0:512]
  v1 = blob[512:1536]
  v2 = blob[1024:2048]  # intentionally overlaps v1
  v3 = blob[2048:4096]
  relocated_a = SimpleNamespace(output=v0, keep=(blob,))
  relocated_b = SimpleNamespace(output=v1, keep=(blob,))
  relocated_c = SimpleNamespace(output=v2, keep=(blob,))
  relocated_d = SimpleNamespace(output=v3, keep=(blob,))

  # Order 1: parent blob visited before slice views.
  iv1 = profiler._IntervalSet()
  bytes_blob_first = profiler._collect_bytes(
    [("blob", blob), ("g0", relocated_a), ("g1", relocated_b), ("g2", relocated_c), ("g3", relocated_d)],
    dev,
    set(),
    iv1,
    category="optix_bvh",
  )
  assert bytes_blob_first == int(blob.capacity)

  # Order 2: slice views visited before parent blob (stack pops LIFO, so put blob first in list).
  iv2 = profiler._IntervalSet()
  bytes_views_first = profiler._collect_bytes(
    [("g0", v0), ("g1", v1), ("g2", v2), ("g3", v3), ("parent", blob)],
    dev,
    set(),
    iv2,
    category="optix_bvh",
  )
  assert bytes_views_first == int(blob.capacity)
  assert iv2.total_bytes == int(blob.capacity)


@wp.struct
class _TestInnerStruct:
  buf: wp.array[wp.float32]
  alias: wp.array[wp.float32]


@wp.struct
class _TestOuterStruct:
  inner: _TestInnerStruct
  extra: wp.array[wp.int32]
  count: int


def test_collect_bytes_walks_warp_struct_arrays_and_dedups_slices() -> None:
  """`_collect_bytes` walks `@wp.struct` fields (`Temporal`, `Proxies`, etc.) so struct-held
  device arrays are counted accurately without double-counting views."""
  dev = wp.get_device("cpu")
  buf = wp.zeros(1024, dtype=wp.float32, device=dev)  # 4,096 B
  extra = wp.zeros(512, dtype=wp.int32, device=dev)  # 2,048 B
  inner = _TestInnerStruct()
  inner.buf = buf
  inner.alias = buf[256:768]  # slice inside `buf`: must add 0 B
  outer = _TestOuterStruct()
  outer.inner = inner
  outer.extra = extra
  outer.count = 7

  records: list[profiler.VramBufferEntry] = []
  nbytes = profiler._collect_bytes(
    [("history.struct", outer)],
    dev,
    set(),
    profiler._IntervalSet(),
    category="taa_tsr_history",
    records=records,
  )
  assert nbytes == int(buf.capacity) + int(extra.capacity)
  labels = {r.label for r in records}
  assert any("extra" in lbl for lbl in labels)
  assert any("buf" in lbl or "alias" in lbl for lbl in labels)


# --- 2. 10-category VRAM breakdown & % shares ----------------------------------------------------


def test_vram_10_category_breakdown_shares_and_top_buffers(cpu_scene: rw.GpuScene[None]) -> None:
  """`measure_memory` populates all 10 `VRAM_CATEGORIES` with shares summing to 1.0 and sorted
  `top_buffers`, while staying byte-identical to the 6 coarse rollup categories."""
  settings = rw.RenderSettings().replace(rw.FAST).replace(**{"performance.traversal": "software"})
  with rw.Renderer(cpu_scene, nworld=2, resolution=(16, 16), settings=settings) as r:
    r.render()
    mem = profiler.measure_memory(r)
    detailed = mem.detailed_categories()
    assert tuple(detailed.keys()) == VRAM_CATEGORIES
    assert sum(detailed.values()) == mem.total_bytes
    assert sum(mem.categories().values()) == mem.total_bytes
    assert detailed["geometry"] > 0
    assert detailed["textures"] > 0
    assert detailed["user_outputs"] > 0

    shares = mem.detailed_shares()
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(0.0 <= s <= 1.0 for s in shares.values())
    assert len(mem.top_buffers) > 0
    sizes = [b.nbytes for b in mem.top_buffers]
    assert sizes == sorted(sizes, reverse=True)


# --- 3. Execution tier & Wavefront fallback explainer --------------------------------------------


def test_explain_dispatch_and_fallback_across_major_gates(cpu_scene: rw.GpuScene[None]) -> None:
  """`explain_dispatch` and `explain_fallback` classify inline tiers and enumerate every active
  Wavefront fallback gate (`unlit`, `shadow_budget`, `ies_profiles`, `svgf`, `coat_normal`)."""
  fast_s = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(**{"performance.traversal": "software", "shadows.max_casters": None})
  )
  with rw.Renderer(cpu_scene, nworld=1, resolution=(16, 16), settings=fast_s) as r:
    base_ctx = r.context()

    # Clean inline fast (OptiX and Software).
    d_optix = explain_dispatch(base_ctx, backend="optix", has_reflective=False, max_rays_per_caster=1)
    assert d_optix.tier == "inline_fast"
    assert d_optix.fallback_reasons == ()
    assert not d_optix.is_wavefront_fallback

    d_sw = r.explain_dispatch()
    assert d_sw.tier == "software_fast"
    assert d_sw.fallback_reasons == ()

    # Rich tier trigger (reflections).
    ctx_refl = dataclasses.replace(base_ctx, effective=dataclasses.replace(base_ctx.effective, glossy=1))
    d_rich = explain_dispatch(ctx_refl, backend="optix", has_reflective=True, max_rays_per_caster=1)
    assert d_rich.tier == "inline_rich"
    assert "reflections" in d_rich.rich_reasons
    assert d_rich.fallback_reasons == ()

    # Unlit gate.
    ctx_unlit = dataclasses.replace(base_ctx, effective=dataclasses.replace(base_ctx.effective, unlit=True))
    fb_unlit = explain_fallback(ctx_unlit, backend="optix")
    assert "unlit" in fb_unlit

    # Shadow budget gate (3 casters > max=2).
    ctx_budget = dataclasses.replace(base_ctx, effective=dataclasses.replace(base_ctx.effective, shadows=True, budget=2))
    fb_budget = explain_fallback(ctx_budget, backend="optix")
    assert any(reason.startswith("shadow_budget") for reason in fb_budget)

    # IES profiles gate.
    ctx_ies = dataclasses.replace(base_ctx, effective=dataclasses.replace(base_ctx.effective, ies=True))
    assert "ies_profiles" in explain_fallback(ctx_ies, backend="optix")

    # Coat normal gate.
    ctx_coat = dataclasses.replace(base_ctx, effective=dataclasses.replace(base_ctx.effective, coat_normal=True))
    assert "coat_normal" in explain_fallback(ctx_coat, backend="optix")

    # SVGF gate.
    s_svgf = fast_s.replace(**{"post.denoiser": "svgf"})
    ctx_svgf = dataclasses.replace(base_ctx, settings=s_svgf)
    assert "svgf" in explain_fallback(ctx_svgf, backend="optix")
    assert "svgf" in explain_fallback(ctx_svgf, backend="software")

    # Multiple simultaneous gates are ALL reported together.
    ctx_multi = dataclasses.replace(
      base_ctx,
      settings=s_svgf,
      effective=dataclasses.replace(base_ctx.effective, ies=True, coat_normal=True, unlit=True),
    )
    multi = explain_fallback(ctx_multi, backend="optix")
    assert {"unlit", "svgf", "ies_profiles", "coat_normal"} <= set(multi)


# --- 4. Controlled feature ablation + strict state restoration -----------------------------------


def test_profile_ablation_end_to_end_and_restores_caller_state(cpu_scene: rw.GpuScene[None]) -> None:
  """`r.profile(attribute=True, ptx=True, graph=True)` isolates active feature costs on CPU and
  restores exact caller `settings`, `outputs`, and externally bound output arrays."""
  settings = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(
      **{
        "performance.traversal": "software",
        "shadows.enabled": True,
        "shadows.max_casters": None,
        "shadows.filter": "penumbra",
        "reflections.enabled": True,
        "aa.mode": "taa",
        "outputs": rw.Outputs.of("rgb", "depth"),
      }
    )
  )
  with rw.Renderer(cpu_scene, nworld=2, resolution=(16, 16), settings=settings) as r:
    ext_rgb = wp.zeros((2, 16, 16), dtype=wp.uint32, device=r.device)
    r.bind_outputs(rgb=ext_rgb)
    orig_settings = r.settings

    prof = r.profile(warmup=1, repeats=1, attribute=True, ptx=True, graph=True)

    # Exact state restoration after ablation ladder!
    assert r.settings == orig_settings
    assert r.outputs.rgb is not None and r.outputs.depth is not None
    assert r.outputs.rgb.ptr == ext_rgb.ptr

    # Ablation entries populated for active features.
    assert prof.attribution_mode == "ablation"
    attr_names = {a.name for a in prof.attribution}
    assert {"tlas_refit", "geometry_traversal", "materials_and_direct", "hard_shadows", "reflections"} <= attr_names
    assert all(a.mode == "ablation" for a in prof.attribution)

    # Graceful CPU handling of CUDA Graph & PTX audit.
    assert prof.graph_ms is None
    assert prof.host_overhead_ms is None
    assert prof.ptx is not None
    assert len(prof.ptx.launch_params) == 3
    assert all(lp.within_budget for lp in prof.ptx.launch_params)

    # Normal render still succeeds cleanly into the bound buffer after profiling.
    out = r.render()
    assert out.rgb is not None and out.rgb.ptr == ext_rgb.ptr


# --- 5. PTX static spill / vprintf / call.uni parser & LaunchParams audit ------------------------


def test_ptx_parser_detects_local_spills_vprintf_and_call_uni() -> None:
  """`analyze_ptx` accurately measures `.local` bytes, `vprintf`, `call.uni`, and `.maxnreg` while
  ignoring commented-out occurrences."""
  clean_ptx = """
  .version 8.5
  .target sm_120
  // .local .align 16 .b8 __local_depot0[256];
  /* vprintf call.uni .local .b64 fake; */
  .visible .entry __raygen__fast()
  .maxnreg 64
  {
    ret;
  }
  """
  rep_clean = analyze_ptx(clean_ptx, "thin_fast", cache_status="memory_hit")
  assert rep_clean.local_bytes == 0
  assert rep_clean.max_func_local_bytes == 0
  assert rep_clean.vprintf_count == 0
  assert rep_clean.call_uni_count == 0
  assert rep_clean.entry_count == 1
  assert rep_clean.max_registers == 64
  assert rep_clean.is_clean

  dirty_ptx = """
  .version 8.5
  .target sm_89
  .visible .entry __raygen__a()
  .maxnreg 96
  {
    .local .align 16 .b8 __local_depot0[128];
    .local .align 4 .u32 tmp[8];
    call.uni (retval), helper_fn, (arg0);
    call (r), vprintf, (fmt, buf);
    ret;
  }
  .visible .entry __closesthit__b()
  {
    .local .b64 spill_scalar;
    call (r2), vprintf, (fmt2, buf2);
    ret;
  }
  """
  rep_dirty = analyze_ptx(dirty_ptx, "dirty_mod", cache_status="disk_hit")
  assert rep_dirty.local_bytes == 128 + 32 + 8
  assert rep_dirty.max_func_local_bytes == 128 + 32
  assert rep_dirty.vprintf_count == 2
  assert rep_dirty.call_uni_count == 1
  assert rep_dirty.entry_count == 2
  assert rep_dirty.max_registers == 96
  assert not rep_dirty.is_clean

  audit = profile_ptx(include_disk_cache=False)
  assert isinstance(audit, PtxAudit)
  assert len(audit.launch_params) == 3
  for lp in audit.launch_params:
    assert 0 < lp.size_bytes <= LAUNCH_PARAMS_BUDGET_BYTES


# --- 6. Actionable Bottleneck Advisor, Exports, Diff, Fleet Sweep & Scaling ----------------------


def _synthetic_profile(
  *,
  total_ms: float,
  tier: str = "inline_rich",
  fallback: tuple[str, ...] = (),
  soft_pen_ms: float = 0.0,
  refl_q_mb: float = 0.0,
  tex_mb: float = 10.0,
  host_ovhd_ms: float | None = None,
  ptx_local_bytes: int = 0,
  launches: int = 8,
) -> RenderProfile:
  mib = 1024 * 1024
  detailed = {
    "geometry": 16 * mib,
    "textures": int(tex_mb * mib),
    "optix_bvh": 8 * mib,
    "gi_lightgrid": 4 * mib,
    "taa_tsr_history": 16 * mib,
    "refl_glass_queues": int(refl_q_mb * mib),
    "penumbra_bufs": 0,
    "internal_gbuf_post": 8 * mib,
    "user_outputs": 8 * mib,
    "other": 4 * mib,
  }
  mem = MemoryBreakdown(
    geometry_bvh_bytes=detailed["geometry"] + detailed["optix_bvh"],
    textures_bytes=detailed["textures"],
    gi_bakes_bytes=detailed["gi_lightgrid"],
    outputs_bytes=detailed["user_outputs"],
    per_world_tables_bytes=detailed["other"],
    scratch_other_bytes=detailed["taa_tsr_history"] + detailed["refl_glass_queues"] + detailed["internal_gbuf_post"],
    detailed_bytes=detailed,
  )
  passes = tuple(
    PassTiming(
      name=st,
      ms=total_ms if st == "primary_trace" else 0.0,
      launches=launches if st == "primary_trace" else 0,
      share=1.0 if st == "primary_trace" else 0.0,
    )
    for st in STAGES
  )
  attr = (
    FeatureAttribution(name="geometry_traversal", ms=0.2, share=0.2 / total_ms, mode="ablation"),
    FeatureAttribution(name="soft_penumbra", ms=soft_pen_ms, share=soft_pen_ms / total_ms, mode="ablation"),
  )
  ptx = PtxAudit(
    available=True,
    status="test",
    launch_params=(LaunchParamsEntry("FastLaunchParams", 7272),),
    modules=(PtxModuleReport("thin_fast", 50_000, ptx_local_bytes, ptx_local_bytes, 0, 0),),
  )
  disp = DispatchExplanation(backend="optix", tier=tier, fallback_reasons=fallback)  # type: ignore[arg-type]
  prof = RenderProfile(
    device="cuda:0",
    backend="optix",
    nworld=1,
    ncam=1,
    resolution=(1920, 1080),
    warmup=1,
    repeats=3,
    total_ms=total_ms,
    passes=passes,
    memory=mem,
    dispatch=disp,
    attribution=attr,
    attribution_mode="ablation",
    eager_wall_ms=total_ms,
    graph_ms=(total_ms - host_ovhd_ms) if host_ovhd_ms is not None else None,
    host_overhead_ms=host_ovhd_ms,
    ptx=ptx,
  )
  return dataclasses.replace(prof, recommendations=advise_profile(prof))


def test_advisor_exports_chrome_trace_and_json_roundtrip(tmp_path: Path) -> None:
  """Advisor synthesises ranked hints across time, VRAM, dispatch, launch overhead, and PTX; JSON
  and Chrome/Perfetto trace exports round-trip cleanly."""
  prof = _synthetic_profile(
    total_ms=6.0,
    tier="wavefront",
    fallback=("shadow_budget (casters=11 > max=2)", "coat_normal"),
    soft_pen_ms=2.5,
    refl_q_mb=1500.0,
    tex_mb=1800.0,
    host_ovhd_ms=2.0,
    ptx_local_bytes=64,
  )
  titles = [r.title for r in prof.recommendations]
  assert any("Shadow caster budget" in t for t in titles)
  assert any("Soft Penumbra" in t for t in titles)
  assert any("Reflection/Glass queues" in t for t in titles)
  assert any("Uncompressed textures" in t for t in titles)
  assert any("host launch overhead" in t for t in titles)
  assert any("PTX spill" in t for t in titles)
  assert len(prof.hints) == len(prof.recommendations)

  # Summary & str contain ASCII bars, VRAM categories, PTX audit, and recommendations.
  text = str(prof)
  assert "Feature Attribution (ablation):" in text
  assert "refl_glass_queues" in text
  assert "PTX & LaunchParams Audit" in text
  assert "Recommendations:" in text

  # JSON round-trip.
  json_path = tmp_path / "prof.json"
  prof.to_json(json_path)
  reloaded = RenderProfile.from_json(json_path)
  assert reloaded.total_ms == pytest.approx(prof.total_ms)
  assert reloaded.memory.detailed_categories() == prof.memory.detailed_categories()
  assert reloaded.dispatch == prof.dispatch
  assert reloaded.ptx == prof.ptx
  assert len(reloaded.recommendations) == len(prof.recommendations)

  # Chrome Trace Event Format / Perfetto export.
  trace_path = tmp_path / "trace.json"
  trace = prof.to_chrome_trace(trace_path)
  disk_trace = json.loads(trace_path.read_text(encoding="utf-8"))
  assert disk_trace == trace
  events = disk_trace["traceEvents"]
  phases = {e["ph"] for e in events}
  assert {"M", "X", "C"} <= phases
  assert all(e["dur"] >= 0.0 and e["ts"] >= 0.0 for e in events if e["ph"] == "X")


def test_profile_diff_reports_time_vram_tier_and_ptx_deltas(tmp_path: Path) -> None:
  """`after.diff(before)` computes speedup, stage/attribution/VRAM deltas, fallback changes, and
  PTX `.local` spill deltas in text, JSON, and Markdown."""
  before = _synthetic_profile(
    total_ms=10.0,
    tier="wavefront",
    fallback=("coat_normal",),
    soft_pen_ms=4.0,
    refl_q_mb=1200.0,
    ptx_local_bytes=128,
    launches=14,
  )
  after = _synthetic_profile(
    total_ms=4.0,
    tier="inline_rich",
    fallback=(),
    soft_pen_ms=1.0,
    refl_q_mb=200.0,
    ptx_local_bytes=0,
    launches=5,
  )
  diff = after.diff(before, before_label="base", after_label="opt")
  assert diff == compare_profiles(before, after, before_label="base", after_label="opt")
  assert diff.speedup == pytest.approx(2.5)
  assert diff.delta_ms == pytest.approx(-6.0)
  assert diff.delta_pct == pytest.approx(-60.0)
  assert diff.launches_delta == -9
  assert diff.tier_before == "wavefront" and diff.tier_after == "inline_rich"
  assert diff.fallback_removed == ("coat_normal",)
  assert diff.fallback_added == ()
  assert diff.ptx_spill_deltas[0].delta_local_bytes == -128

  md_path = tmp_path / "diff.md"
  md = diff.to_markdown(md_path)
  assert md_path.exists() and "2.50x" in md and "coat_normal" in md
  assert "Profile Diff: base -> opt" in str(diff)
  assert json.loads(diff.to_json())["speedup"] == pytest.approx(2.5)


def test_fleet_sweep_and_scaling_cliff_detection(cpu_scene: rw.GpuScene[None], tmp_path: Path) -> None:
  """`profile_sweep` aggregates multi-workload bottlenecks and `analyze_scaling` /
  `profile_scaling` fit power-law exponents and detect tier & superlinear cliffs."""
  fast_s = rw.RenderSettings().replace(rw.FAST).replace(**{"performance.traversal": "software"})
  with (
    rw.Renderer(cpu_scene, nworld=1, resolution=(16, 16), settings=fast_s) as r1,
    rw.Renderer(cpu_scene, nworld=2, resolution=(16, 16), settings=fast_s) as r2,
  ):
    suite = profile_sweep(
      [
        WorkloadSpec("demo", "1w", r1),
        ("demo", "2w", r2),
      ],
      warmup=0,
      repeats=1,
    )
    assert isinstance(suite, ProfileSuite)
    assert len(suite.entries) == 2
    assert len(suite.ranked_by_time()) == 2
    assert len(suite.ranked_by_vram()) == 2
    assert len(suite.fleet_bottlenecks()) > 0
    suite_json = tmp_path / "fleet.json"
    suite_md = tmp_path / "fleet.md"
    suite.to_json(suite_json)
    suite.to_markdown(suite_md)
    assert json.loads(suite_json.read_text())["workload_count"] == 2
    assert "Raywarp Fleet Profile Suite" in suite_md.read_text()
    assert "Raywarp Fleet Profile Suite" in str(suite)

  # Power-law exponent & cliff detection on synthetic scaling points.
  quad_pts = [
    ScalingPoint(n=1, total_ms=1.0, vram_mb=10.0, tier="inline_fast", launches=2),
    ScalingPoint(n=2, total_ms=4.0, vram_mb=20.0, tier="inline_fast", launches=2),
    ScalingPoint(n=4, total_ms=16.0, vram_mb=40.0, tier="inline_fast", launches=2),
  ]
  rep_quad = analyze_scaling("quadratic_time", quad_pts, cliff_factor=1.5)
  assert rep_quad.time_exponent == pytest.approx(2.0, abs=1e-4)
  assert rep_quad.time_r2 == pytest.approx(1.0, abs=1e-4)
  assert rep_quad.vram_exponent == pytest.approx(1.0, abs=1e-4)
  assert any(c.metric == "time" for c in rep_quad.cliffs)

  cliff_pts = [
    ScalingPoint(n=2, total_ms=2.0, vram_mb=100.0, tier="inline_fast"),
    ScalingPoint(n=4, total_ms=15.0, vram_mb=900.0, tier="wavefront", fallback_reasons=("shadow_budget",)),
  ]
  rep_cliff = analyze_scaling("tier_and_vram_cliff", cliff_pts, cliff_factor=1.5)
  cliff_metrics = {c.metric for c in rep_cliff.cliffs}
  assert {"tier", "time", "vram"} <= cliff_metrics
  assert "Detected Scaling Cliffs" in str(rep_cliff)
  assert "## Scaling Report" in rep_cliff.to_markdown()

  # Live CPU `profile_scaling` closes every built renderer cleanly.
  built: list[rw.Renderer[None]] = []

  def _make(nw: int) -> rw.Renderer[None]:
    r = rw.Renderer(cpu_scene, nworld=nw, resolution=(16, 16), settings=fast_s)
    built.append(r)
    return r

  live_scaling = profile_scaling("nworld", [1, 2], _make, warmup=0, repeats=1)
  assert len(live_scaling.points) == 2
  assert all(r._closed for r in built)
  assert math.isfinite(live_scaling.points[0].total_ms)


# --- 7. CLI `raywarp profile` subcommand ---------------------------------------------------------


def test_cli_profile_parser_ptx_and_diff(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
  """`raywarp profile` parses all flags, runs `--ptx` standalone, and diffs saved JSON files."""
  p = cli.parser()
  parsed = p.parse_args(
    ["profile", "scene.rayw", "--settings", "fast", "--size", "64x32", "--worlds", "2", "--attribute", "--ptx", "--graph"]
  )
  assert parsed.size == (64, 32) and parsed.worlds == 2 and parsed.attribute and parsed.ptx and parsed.graph

  # Missing scene / --diff / --ptx fails loudly.
  with pytest.raises(SystemExit, match="provide a SCENE"):
    cli.main(["profile"])

  # Standalone `--ptx` works on CPU.
  assert cli.main(["profile", "--ptx"]) == 0
  ptx_out = capsys.readouterr().out
  assert "PTX & LaunchParams Audit" in ptx_out and "FastLaunchParams" in ptx_out

  # `--diff BEFORE.json AFTER.json --markdown --json OUT.json`.
  b_path = tmp_path / "before.json"
  a_path = tmp_path / "after.json"
  d_path = tmp_path / "diff.json"
  _synthetic_profile(total_ms=8.0).to_json(b_path)
  _synthetic_profile(total_ms=4.0).to_json(a_path)
  assert cli.main(["profile", "--diff", str(b_path), str(a_path), "--markdown", "--json", str(d_path)]) == 0
  md_out = capsys.readouterr().out
  assert "## Profile Diff" in md_out and "2.00x" in md_out
  assert json.loads(d_path.read_text())["speedup"] == pytest.approx(2.0)
