# Profiling and bottleneck analysis

In short: Raywarp ships a zero-overhead built-in profiler (`Renderer.profile`) that measures per-stage GPU/CPU timings and launch counts, attributes exact marginal frame time per feature (`attribute=True`), reports true interval-deduplicated VRAM across 10 categories, explains Wavefront fallbacks and CUDA Graph host overhead, audits OptiX PTX `.local` stack spills and `LaunchParams` budgets, diffs before/after runs, sweeps multi-scene fleets, and fits power-law scaling curves with cliff detection. Normal `Renderer.render()` calls incur zero profiling overhead.

<p align="center"><img src="img/profiling.svg" alt="Raywarp Built-In Profiling, Attribution, VRAM Audit, and Diagnostics Workflow" width="100%"></p>

## Quick start

Call `r.profile(...)` on any open `Renderer` to get a `RenderProfile` with aligned ASCII `%` tables, dispatch tier diagnosis, scene/pixel utilization telemetry, and deduplicated VRAM breakdown:

```python
import numpy as np
import raywarp as rw

b = rw.SceneBuilder()
b.add_instance("plane", size=(4.0, 4.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]])
b.add_instance("box", size=(0.4, 0.4, 0.4), xform=np.c_[np.eye(3), [0.0, 0.0, 0.4]])
b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, treat_as_point=True, intensity=12.0, xform=np.c_[np.eye(3), [1.5, -1.5, 3.0]]))
b.add_camera("cam", rw.scene.Camera(xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
gpu_scene = rw.upload(b.build())

r = rw.Renderer(gpu_scene, nworld=2, resolution=(16, 16), settings=rw.RenderSettings().replace(rw.FAST))
report = r.profile(warmup=1, repeats=2, attribute=True, ptx=True)
print(report.summary())
assert report.utilization is not None and report.utilization.total_pixels == 2 * 16 * 16
```

Key flags on `Renderer.profile(...)`:

| flag | default | what it does |
| --- | --- | --- |
| `warmup`, `repeats` | `0`, `1` | unmeasured warmup frames followed by measured eager frames averaged via CUDA events (GPU) or `perf_counter` (CPU) |
| `attribute=True` | `False` | shorthand for `attribution="ablation"`; isolates marginal `ms` and `%` cost of each active feature present in the scene and restores exact caller settings/outputs in `try/finally` |
| `attribution="passes"` | `"passes"` | zero extra re-renders; groups the 13 timed pipeline stages into high-level buckets (`"none"` disables attribution) |
| `utilization=True` | `None` (`True` when `attribute=True`) | collects raw scene & per-pixel utilization counts (`sky`, `opaque`, `reflective`, `translucent`, scene caps, lights, shadow casters) without mutating caller outputs |
| `ptx=True` | `False` | audits compiled/cached OptiX PTX modules for `.local` spills, `vprintf`, `call.uni`, and `LaunchParams` struct byte budgets (`<= 7,680 B`) |
| `graph=True` | `False` | on CUDA, captures a temporary CUDA Graph to measure `graph_ms` and host dispatch overhead (`eager_wall_ms - graph_ms`); gracefully `None` on CPU |

## Reading the report

### 1. Execution tier & Wavefront fallback diagnosis

Inspect which execution tier serves your configuration (`inline_fast`, `inline_rich`, `wavefront`, `software_fast`, or `software_rich`) and every active gate that triggered a Wavefront fallback via `report.dispatch`:

```python
disp = report.dispatch
assert disp is not None
print(disp.summary())
assert disp.tier in ("inline_fast", "inline_rich", "wavefront", "software_fast", "software_rich")
```

Common silent fallback traps surfaced immediately in `disp.fallback_reasons`:

| fallback reason | cause | fix |
| --- | --- | --- |
| `shadow_budget (casters=N > max=M)` | `shadows.max_casters` is lower than scene shadow casters (e.g. `FAST` caps `max_casters=2`) | set `shadows.max_casters=None` (uncapped) or `>= N`, or disable `cast_shadow` on fill lights |
| `unlit` | `surfaces.shading="unlit"` routes to Wavefront | benchmark against unshadowed PBR (`shadows.enabled=False, reflections.enabled=False`) on `inline_fast` |
| `coat_normal` / `layered_maps` | coated/layered normal-map materials trigger Wavefront | omit coat normal maps where inline throughput matters |
| `ies_profiles` / `light_bvh` | photometric IES lights or many-light LightBVH | expected on many-light interiors; disable reflections or cap reflection lighting if bottlenecked |
| `svgf` / `rtao` | SVGF denoiser or 1-spp RTAO | disable `post.denoiser="off"` and use TAA or Neural TSR (`aa.scale=0.5, aa.tsr="neural"`) for interactive speed |

### 2. Scene & pixel utilization telemetry

Enable `utilization=True` (enabled automatically with `attribute=True`) to collect raw scene and per-pixel utilization counts (`PixelUtilization`) via a single unshadowed probe pass (zero overhead when off, zero mutation of caller outputs):

| field | meaning |
| --- | --- |
| `total_pixels` | total evaluated pixels (`active_worlds * ncam * H * W`) |
| `sky_pixels` / `sky_pct` | background miss pixels (`depth <= 0`, non-finite, or `seg < 0`) |
| `opaque_pixels` / `opaque_pct` | hit pixels on opaque instances |
| `reflective_pixels` / `reflective_pct` | hit pixels with surface roughness `<= reflections.max_roughness` |
| `translucent_pixels` / `translucent_pct` | hit pixels on translucent or transmissive materials |
| `scene_has_translucent`, `scene_has_reflective` | static/active scene feature presence flags |
| `active_lights`, `shadow_casters` | active light count and active shadow-casting light count |

This surfaces immediately when heavy features (reflections, glass transmission, shadows) are enabled on scenes with `0%` off-screen or `<1%` tiny-object pixel coverage, or when frames are mostly sky.

### 3. Feature-level frame-time attribution

With `attribution="passes"` (default), Raywarp groups the 13 timed stages at zero extra cost. With `attribute=True` (`attribution="ablation"`), Raywarp runs a controlled incremental ladder on your live scene — starting from depth-only traversal, activating only features enabled in `RenderSettings` AND present in the scene (skipping absent features like glass on 0-translucent scenes), and restoring your exact `settings`, `outputs`, and bound external buffers inside `try/finally`:

- `tlas_refit` (acceleration-structure refit from `accel_update`)
- `geometry_traversal` (depth-only primary ray traversal)
- `materials_and_direct` (unshadowed shading + direct lighting)
- `hard_shadows` (1-ray hard shadows)
- `soft_penumbra` (penumbra filter, multi-sample, or area shadows)
- `gi` (SVOPP probe GI)
- `reflections` & `glass_transmission`
- `contact_ao`, `taa_and_display`, `tsr` (negative delta = net speedup), `bloom`, and `svgf`

### 4. True deduplicated VRAM breakdown

`measure_memory(renderer)` walks all device arrays, Warp `@wp.struct` fields (`Temporal`, `Proxies`, `VisBuffer`, ...), and textures using half-open address-interval merging (`[ptr, ptr + capacity)`). Warm-cached slice views sharing a single backing blob (such as relocated OptiX GAS buffers) are never double-counted.

Allocations are split into 10 categories plus the top-N individual buffers (`report.memory.top_buffers`):

| category | what lives here |
| --- | --- |
| `geometry` | packed mesh vertices/faces/normals/UVs, instances, deformables |
| `textures` | material textures, environment maps, IES tables, DFG/cloth/3D LUTs |
| `optix_bvh` | OptiX GAS/TLAS/OMM structures and Software BVHs |
| `gi_lightgrid` | SVOPP GI probe volumes, light visibility grids, local probes |
| `taa_tsr_history` | TAA/TSR temporal history and neural upscaler tensors |
| `refl_glass_queues` | 2-pass reflection/glass compaction queues and Wavefront scratch queues |
| `penumbra_bufs` | 12 B/px soft-shadow penumbra and temporal shadow compaction buffers |
| `internal_gbuf_post` | internal-only G-buffer (`hdr`, `depth`, `motion`, `flow_status`), Contact AO proxies, imaging, bloom, SVGF, sensor |
| `user_outputs` | outputs explicitly requested in `settings.outputs` |
| `other` | per-world tables, camera rigs, active-world tables, validation |

### 5. PTX stack spill & `LaunchParams` budget audit

Check that all OptiX PTX modules remain at **`0 B .local` / `0 vprintf` / `0 call.uni`** and every `LaunchParams` struct stays within the `7,680 B` safety budget (below OptiX's `8,192 B` constant-memory cliff):

```python
ptx_audit = rw.Renderer.profile_ptx()
print(ptx_audit.summary())
assert all(lp.within_budget for lp in ptx_audit.launch_params)
```

On CPU or a cold machine without cached PTX files, `ptx_audit.available` is `False` while `LaunchParams` struct byte sizes are still verified.

## Exporting JSON & Perfetto / Chrome traces

Save profiles as JSON (round-trippable via `RenderProfile.from_json`) or export Chrome Trace Event Format (`traceEvents` JSON) to inspect stage timelines and VRAM counters in [Perfetto UI](https://ui.perfetto.dev/) or `chrome://tracing`:

```python
from raywarp.core.pipeline.profiler import RenderProfile

json_text = report.to_json("profile.json")
loaded = RenderProfile.from_json("profile.json")
assert loaded.total_ms == report.total_ms

trace = report.to_chrome_trace("frame_trace.json")
assert len(trace["traceEvents"]) > 0
```

## Comparing runs: before / after diff

Compare any two `RenderProfile` snapshots (in memory or loaded from JSON) with `after.diff(before)` or `compare_profiles(before, after)`:

```python
from raywarp.core.pipeline.profiler import compare_profiles

before = r.profile(warmup=1, repeats=1)
r.update_settings(**{"shadows.enabled": False})
after = r.profile(warmup=1, repeats=1)

diff = after.diff(before, before_label="shadows_on", after_label="shadows_off")
print(diff.summary())
md = diff.to_markdown()
assert "Profile Diff" in md
```

`ProfileDiff` reports total frame-time `Δ ms`, `%` change, speedup (`×`), launch count `Δ`, tier and Wavefront fallback changes, per-stage `Δ ms`, attribution `Δ ms`, VRAM `Δ MiB`, and PTX `.local` spill `Δ B`.

## Multi-scene fleet sweeps (`ProfileSuite`)

Benchmark and aggregate bottlenecks across many `(name, config, renderer)` workloads with `profile_sweep`:

```python
from raywarp.core.pipeline.profiler import WorkloadSpec, profile_sweep

suite = profile_sweep(
  [
    WorkloadSpec("demo", "fast", r),
  ],
  warmup=0,
  repeats=1,
)
print(suite.summary())
suite.to_json("fleet.json")
suite.to_markdown("fleet.md")
```

`ProfileSuite` ranks workloads by frame time and VRAM, aggregates cross-fleet stage/feature totals, and lists every Wavefront fallback cliff across the fleet.

## Scaling sweeps & cliff detection (`ScalingReport`)

Measure how frame time and VRAM scale across world count, resolution, or light count (`T(N) ~ N^α`, `VRAM(N) ~ N^β`) and automatically flag tier switches or superlinear step cliffs:

```python
from raywarp.core.pipeline.profiler import profile_scaling

scaling = profile_scaling(
  "worlds",
  [1, 2, 4],
  lambda nw: rw.Renderer(gpu_scene, nworld=nw, resolution=(16, 16), settings=rw.RenderSettings().replace(rw.FAST)),
  warmup=0,
  repeats=1,
)
print(scaling.summary())
r.close()
```

## Command-line interface (`raywarp profile`)

Profile scenes, inspect PTX spill budgets, or diff two saved profile JSONs straight from the terminal:

```bash
raywarp profile scene.rayw --settings balanced --size 1920x1080 --warmup 2 --repeats 5 --attribute --ptx --graph
raywarp profile scene.rayw --settings fast --worlds 64 --size 512x512 --utilization --json before.json --chrome-trace trace.json
raywarp profile --diff before.json after.json --markdown
raywarp profile --ptx
```

## Tuning cheat sheet: what to toggle when X is slow

| symptom in `r.profile(attribute=True)` | likely cause | recommended fix |
| --- | --- | --- |
| **RL batch (`512² × 512w`) slow in `BALANCED`** | `contact_ao + taa_and_display` (`30%–58%` bandwidth-bound) and `soft_penumbra` | use `RenderSettings.fast()`, or disable `lighting.contact_ao=0.0`, `aa.mode="none"`, or enable Neural TSR (`aa.scale=0.5, aa.tsr="neural"` for `~2.3×` speedup) |
| **RL batch VRAM spike (`> 4–12 GiB`)** | `refl_glass_queues` + `taa_tsr_history` + `penumbra_bufs` | switch to `RenderSettings.fast()` or turn off `reflections.enabled=False`, `transparency.enabled=False`, `shadows.filter="off"` |
| **1080p lookdev dominated by `soft_penumbra` (`25%–45%`)** | blocker-distance penumbra + multi-sample shadows | set `shadows.samples=1` or `shadows.filter="off"`, or turn on `shadows.temporal_compaction=True` |
| **Many-light interior slow in `primary_trace` / `reflections`** | Wavefront fallback from `ies_profiles` / `light_bvh` | disable `reflections.enabled=False` or cap `lighting.max_lights` / `lighting.reflection_max_lights` |
| **Large USD scene VRAM dominated by `textures` (`> 50%`)** | default uncompressed textures (`compression="none"`) | upload with `SceneOptions(textures=TextureStorage(compression="auto"))` (`~70%` VRAM reduction via BC7/BC5) |
| **Sub-millisecond 1080p scene slower eager than expected** | `host_overhead_ms` (`eager - graph`) exceeds GPU render time | wrap your loop in `r.capture()` CUDA Graphs ([robotics](robotics.md#step-and-render-in-one-cuda-graph)) |
| **AOV-only G-buffer (`albedo`/`normal`) unexpectedly slow** | lighting/shadows still active without `rgb` | set `shadows.enabled=False, reflections.enabled=False, gi.enabled=False` |
| **`FAST` slower than `BALANCED` on multi-light scene** | `shadow_budget` Wavefront fallback (`max_casters=2`) | set `shadows.max_casters=None` (uncapped) to stay on `inline_fast` |

## See also

- [Performance and kernels](performance.md): split-PTX architecture, 6-GPU tuning, and warmup caches
- [Settings](settings.md): `FAST`, `BALANCED`, `QUALITY`, Neural TSR, and every runtime toggle
- [Command line](cli.md): `raywarp profile`, `raywarp info`, and `raywarp warmup`
- [Robotics](robotics.md): CUDA graphs (`r.capture`), batch masking, and zero-copy outputs
