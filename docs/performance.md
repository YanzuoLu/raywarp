# Performance and kernels

In short: Raywarp compiles a small, fixed set of 100% pure-Python NVIDIA Warp kernels once per GPU architecture and caches them locally (`raywarp warmup` or on first use). Once cached, switching scenes, resolutions, world counts, cameras, AOVs, or settings incurs **0 steady-state recompiles** and runs with **0 host syncs** inside CUDA graphs.

## Quick start

Warm the run's configurations ahead, then render with the cheapest settings your workload needs:

```python
import mujoco
import mujoco_warp as mjw
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco

mjm = mujoco.MjModel.from_xml_string("""
<mujoco><worldbody>
  <light pos="0 0 2" dir="0 0 -1"/>
  <geom type="plane" size="2 2 0.1"/><geom type="box" pos="0 0 0.2" size="0.2 0.2 0.2"/>
  <camera name="cam" pos="0 -2 1" xyaxes="1 0 0 0 0.45 0.9"/>
</worldbody></mujoco>""")
m = mjw.put_model(mjm)
d = mjw.make_data(mjm, nworld=4)
mjw.forward(m, d)
scene = rw.integrations.mujoco.scene(mjm, m)
# Every configuration the run will use, warmed together.
warms = [
  rw.Renderer.warm(scene, nworld=4, resolution=(64, 64), settings=s, sim=d)
  for s in (rw.RenderSettings.fast(), rw.RenderSettings.balanced())
]
for w in warms:
  print(w.result())
r = rw.Renderer(scene, nworld=4, resolution=(64, 64), settings=rw.RenderSettings.fast())  # starts warm
r.render(d)  # one warm-up frame
wp.synchronize_device()
```

## How the kernels work

<p align="center"><img src="img/pipeline.svg" alt="Raywarp Scene Ingestion, Adaptive Dispatch, Linear-HDR Post, and Zero-Copy Outputs" width="100%"></p>

A frame is one `render(sim)` call. Raywarp uses an **adaptive split-PTX pure-Python Warp architecture** with four execution tiers selected automatically at runtime from your `RenderSettings`, scene capabilities, and GPU:

| tier | modules | target workload | key properties |
| --- | --- | --- | --- |
| **OptiX Inline Fast** | `thin_fast` (opaque core, `-30.8%` PTX) + lazy `thin_fast_alpha` | 1-SPP opaque & simple-alpha pinhole PBR (`FAST`, RL batches, RGB/depth/seg) | Per-arch `max_registers` (`64` on `sm_120`, `96` on `sm_89`), **0 B `.local` / 0 `vprintf` / 0 `call.uni`**, `FastLaunchParams = 7,272 B`, up to **51.6k img/s** (`512² × 512w`) / **10.43 GPix/s** and **15.9k img/s** (`32.2 ms`) on Franka `512² × 512w` (`+4.95%` arch-tuned; **`+19.1%`** on L4) |
| **OptiX Inline Rich** | `rich_refl` + `rich_bounce`, `K030` 2-launch `rich_glass_opaque` → `rich_glass`, `rich_spp` | `BALANCED` (Pre-TAA Contact AO + fused TAA-16 + `HDR_SQRT16` + 2-pass reflections), `QUALITY` (`s=2+pen` + AgX Punchy + `K007` fused bloom), fisheye/distortion, multi-SPP, opt-in Neural TSR | Lazy companion PTXs + background Pass-2 compile; `K030` opaque-first glass split (**`1.47×` sm_120 `220 FPS` / `2.08×` L4**, `99.9 dB`, `MAE=0.0`); **`thin_fast_glass` cold bound compile `1.73 s`** (down from 308–472 s, `-220.8 KB` PTX); `RichLaunchParams = 7,456 B`; **all 9 OptiX PTXs at `0 B .local` / `0 vprintf` / `0 call.uni`** |
| **Software Inline Fast** | `sw_fast_pbr_{prims,mesh,tex}` + 2-pass `sw_fast_pbr_{refl,refl_bounce,glass}` | Non-RTX GPUs (H200, H100, A100) and multi-core CPUs | Collapsed $2^{15} \to \le 3$ uber-variants/family (**`1.93×`** faster cold compile), `block_dim=256` full unified L1 (**`+26.1%`** H200 / **`+16.4%`** A100 over `b=64`), inline LightGrid, register-ABI LTC; **12.4k img/s** `FAST` (`512² × 512w`) and **7.49k img/s** `BALANCED` (`64w`) on H200 |
| **Wavefront Thin-Trace** | `thin_wavefront` (`0 B .local`) + unified `shade_primary`/`shade_layer` | General fallback (SVGF, RTAO, budgeted `shadows.max_casters`, `spp > 1` + glass, dim-1 flex curves) | Unified budgeted shading (**`-46.5%` / `1.87×`** faster compile), lazy wavefront PTX (0 s on inline-only scenes), decoupled queues chunked for **`>16.7M`-thread launches** (`512² × 128w = 33.55M` threads at **`5,071 img/s`**, `51.7 dB` parity across chunks) |

### SVOPP GI and Hardware 3D-Texture AO

Global illumination uses an irradiance probe volume resampled into a hardware-filtered ambient-cube `wp.Texture3D` with two geometric leak-prevention mechanisms baked once on the GPU:

- **SVOPP (Single-Plane Visibility Occlusion Probe Placement):** fits an oriented dual-cell separating plane (`svopp` uint32 per dual cell) from six-axis free-distance wall checks so trilinear hardware lookups clamp cleanly to the open side of thin walls, floors, and corners without light leaking.
- **Hardware 3D-Texture AO (`ao_pos` / `ao_neg`):** directional probe sky-visibility and ambient-occlusion fields stored in `wp.Texture3D` and sampled in the same hardware texture fetch path as the ambient cube, with zero extra ray budget at render time.
- **Batched Relight, Soft Shadows & Temporal Stability:** dynamic GI relighting fuses per-world probe updates under a **6-launch cap** per frame, caps diffuse GI probe shadow rays (`19.9×` faster on 48-light `QUALITY`), and skips unchanged frames on the device (`0.118–0.328 ms`, **`10.7×–30×` faster**, zero host syncs). `BALANCED` uses 1-ray `12 B/px` blocker-distance penumbra soft shadows (`shadows.samples=1, shadows.filter="penumbra"`) and contact AO (`0.35`), and `QUALITY` uses 2-ray penumbra soft shadows (`shadows.samples=2, shadows.filter="penumbra"`, **`1.21×–1.52×` faster** than legacy `s=4` with higher Frame-0 SSIM/PSNR) — saving **`1.07–4.29 GB` VRAM** vs legacy 20 B/px filter buffers. Opt-in `shadows.temporal_compaction=True` adds **`1.35×–2.18×`** shadow speedup on static/moderate-motion `QUALITY` batches.

### Kernel terminology

| term | what it means for you |
| --- | --- |
| **split-PTX modules** | Fixed pure-Python Warp OptiX modules (`fast_pbr`, lazy `rich_refl` / `rich_glass` / `rich_spp`, `thin_wavefront`) compiled once per GPU architecture and cached by source hash in `$RAYWARP_CACHE_DIR/ptx/`. |
| **OptiX modules** | Driver-compiled executable pipelines created from cached PTX (with optional bound-value specialization) and cached in `$RAYWARP_CACHE_DIR/optix/`. |
| **run-time setting** | A parameter read every frame (`Params` / `FeatureMask` bitmask). Changing it never recompiles. |
| **tier switch** | An effect gated by a runtime bit in the launch mask (`shadows.enabled`, `reflections.enabled`, `transparency.enabled`, `surfaces.textures`, etc.): zero recompile when toggled. |
| **output word** | A per-frame bitmask selecting which outputs (`rgb`, `depth`, `seg`, `normal`, `albedo`, `motion`, …) to write. Adding or removing outputs triggers zero NVRTC compiles. |
| **warm** | Compiling and caching kernels, OptiX modules, and scene bakes ahead of time (`raywarp warmup` or `Renderer.warm`), so the first real frame starts immediately. |

`Renderer.explain()` prints which features are active and why each feature is on or off for the current scene and settings.

## Max-speed checklist

1. **Put everything in one renderer.** A launch renders `nworld x ncam x H x W` pixels. Throughput saturates from about 1–4 M pixels per launch (e.g. 256 worlds at 64²). Below that, launch overhead dominates.
2. **Render at the policy's resolution.** Once the GPU is full, pixels scale linearly. A 64² observation is 16× cheaper than 256² resized down.
3. **Pick the cheapest preset that shows what the policy needs.** In order: geometry-only `Outputs` (depth / seg), unlit shading, `RenderSettings.fast()`, `RenderSettings.balanced()` (with or without `aa.mode="none"`), and `RenderSettings.quality()` ([settings](settings.md)). Turn off effects the task does not need (`reflections.enabled=False`, `shadows.enabled=False`, `transparency.enabled=False`).
4. **Use OptiX on RT-core GPUs.** `performance.traversal="auto"` (the default) selects OptiX automatically on RT-core GPUs and Software BVH on A100 / H100 / H200 / CPU.
5. **Fuse physics + render + policy in one CUDA graph.** On CUDA, `r.render(sim)` automatically captures and replays its own render graph from frame 2 with zero host syncs. To eliminate Python launch overhead across the whole RL step, fuse physics, rendering, and optional policy writeback (`after=`) into one `RenderGraph`: `graph = r.capture(lambda: mjw.step(m, d), sim=d, after=policy_step, arrays=...)`, then `graph.launch(d)` — works with both Software BVH (one monolithic graph) and OptiX (automatic segmented capture around `optixLaunch`) ([robotics](robotics.md#step-and-render-in-one-cuda-graph)). In-place writes to simulator state, `camera_pose`, `PerWorld` tables, `active` ids, and device `seed` keep the graph alive.
6. **Render only active worlds.** `r.render(d, active=ids)` takes a `(k,)` int32 device array of world ids (`-1` skips a slot). Frame time scales linearly with active worlds; skipped worlds retain their previous outputs ([robotics](robotics.md#skip-finished-episodes-with-the-batch-mask)).
7. **Write straight into the policy's tensor.** `rw.settings.ColorOutput(channels=3, planar=True)` writes `(nworld * ncam, 3, H, W)` channels-first (`uint8` or `float16`). `r.bind_outputs(rgb=tensor_as_warp_array)` renders directly into your PyTorch/JAX buffer with zero copy.
8. **Never read back per frame (or use pinned staging when you must).** Use `out.torch()` / `wp.to_torch` views rather than `.numpy()`. On PCIe Gen5 (`RTX PRO 6000` / `H200`), pageable `host_copy` at 64 MB (`64w × 512²` RGBA8) runs at `1.83 GB/s` (`36.6 ms` — slower than rendering 512 worlds!), whereas `pinned_host_copy(..., out=buf)` reaches **`56.4 GB/s` (`1.19 ms`, `30.8×` faster)** (`52.3 GB/s` / `3.37×` at 8.3 MB 1080p); `host_copy()` auto-stages through reusable pinned memory at `>= 16 MiB` (`1.43×`, zero small-array regression). For video, encode directly from device memory via NVENC ([recording](recording.md)).
9. **Share static scenery.** Static instances are stored and traced once across all worlds (`r.layout` shows what is shared). Per-world colors keep sharing intact; per-world poses, sizes, or meshes opt an instance out ([robotics](robotics.md)).
10. **Identical views.** `performance.render_order="world"` is faster when every world renders nearly the same image (fixed cameras on mostly static scenes).
11. **Compress textures & pack geometry.** On CUDA, `TextureStorage(compression="auto")` uses hardware **BC1 / BC4 / BC5 / BC7** block compression (4–8× lower texture VRAM, native texture-unit decode). Meshes automatically pack vertices at **12 B/vertex** on device.
12. **Warm caches before training** ([below](#first-frame-warmup-caches-and-warm-starts)).
13. **Big USD scenes:** bake once to `.rayw` (`raywarp prepare` or `rw.formats.usd.bake`) and keep on fast local storage.

## OptiX, 6-GPU Architecture Tuning & Non-RTX Software BVH

OptiX traces on hardware RT cores and requires an NVIDIA driver serving **OptiX 9.0** (R580 or newer). OptiX ships in the driver and Raywarp bundles the headers, so nothing extra needs to be installed.

- `performance.traversal="auto"` picks **OptiX** (`optix_inline_fast` / `optix_inline_rich` / `wavefront`) on GPUs with RT cores (`sm_75`, `sm_86`, `sm_89`, `sm_120`), and **Software BVH** (`sw_inline_fast` / `wavefront`) on `sm_80` (A100), `sm_90` (H100 / H200), CPU, and dim-1 flex curve scenes.
- **Per-Architecture OptiX Register Tuning (`device.py`):** Blackwell (`sm_120`) and Ada (`sm_89`) have opposite register optima — Raywarp selects per-arch register caps automatically:
  - **Blackwell (`sm_120`, RTX PRO 6000):** uncoated `thin_fast` at **`64` regs** (32 warps/SM = 66.7% occupancy) gives **`+4.95%`** on `Franka 512² × 512w FAST` (`33.81 → 32.22 ms`, **`15,893 img/s`**); textured `thin_fast_rich` peaks at **`96` regs**.
  - **Ada (`sm_89`, L4 / L40S):** raising `thin_fast` to **`96` regs** eliminates `optixTrace` boundary shuffles for **`+19.11%`** on `Franka 512² × 512w FAST` (`282.95 → 237.55 ms`, 4/4 ABBA, `0` pixel diff) and **`+15.26%`** on `128² × 512w FAST`; textured `thin_fast_rich` at **`128` regs** yields **`+13.38%`** on `Sponza 1080p BALANCED` (`7.39 → 6.52 ms`, `153.5 FPS`).
- **Non-RTX Software BVH (`sm_80` A100 / `sm_90` H100 & H200):** collapsed $2^{15} \to \le 3$ uber-variants per family (`1.93×` faster cold compile), running at `SW_FAST_BLOCK_DIM = 256` (`0 B` SMEM BVH stack so 100% of the 192–256 KiB unified SMEM/L1 goes to L1 cache for BVH nodes + triangles — **`+26.1%` faster on H200** and **`+16.4%` faster on A100** vs `block_dim = 64`), inline LightGrid, register-ABI LTC, and zero-sync in-place GPU `LightBVH.refit`. Delivers **12.4k img/s** `FAST` (`3.25 GPix/s` at `512² × 512w`) and **7.49k img/s** `BALANCED` (`8.54 ms` at `512² × 64w`) on H200 with zero RT cores.
- **6-GPU Multi-Architecture Snapshot** (CUDA events, `0` host syncs; [full matrix in Benchmark](benchmark.md#6-gpu-multi-architecture-profiling-matrix)):

| GPU (`SM`, Backend) | Franka `512²×512w` `FAST` | Franka `128²×512w` `FAST` | Sponza 1080p `FAST` / `BAL` | Notes |
| --- | ---: | ---: | ---: | --- |
| **RTX PRO 6000** (`sm_120`, OptiX) | **32.2 ms** (`15,893 img/s`) | **4.26 ms** (`120,261 img/s`) | **0.78 ms** (`1,290 FPS`) / **2.81 ms** (`355 FPS`, Wave-4B) | `64/96`-reg tuned; `1.40×` CUDA-graph gain at 1080p |
| **H200 SXM** (`sm_90`, SW-BVH) | **263.2 ms** (`1,945 img/s`) | **25.25 ms** (`20,281 img/s`) | **6.91 ms** (`145 FPS`) / **8.53 ms** (`117 FPS`) | Full-L1 `b=256`; beats L4 `1.81×` on 512w `BAL` (HBM3e BW) |
| **L4** (`sm_89`, OptiX, 72 W) | **186.0 ms** (`2,753 img/s`) | **23.26 ms** (`22,011 img/s`) | **4.35 ms** (`230 FPS`) / **6.52 ms** (`154 FPS`) | `96/128`-reg tuned (`+19.1%` / `+13.4%`); beats H200 at 1080p |
| **A10G** (`sm_86`, OptiX) | **153.8 ms** (`3,328 img/s`) | — | — | 80 SMs, 2nd-gen RT cores |
| **A100 SXM4** (`sm_80`, SW-BVH) | **432.0 ms** (`1,185 img/s`) | **41.94 ms** (`12,207 img/s`) | **11.41 ms** (`88 FPS`) / **13.93 ms** (`72 FPS`) | Full-L1 `b=256` (`+16.4%` vs `b=64`) |
| **Tesla T4** (`sm_75`, OptiX) | **514.7 ms** (`995 img/s`) | — | — | 40 SMs, 1st-gen RT cores |

- Both OptiX and Software paths render matching pixels (60–90 dB PSNR parity across scenes) with the full OpenPBR feature set.
- There is no silent fallback: `"optix"` raises if OptiX cannot run or cannot trace the scene (e.g. dim-1 flex segments), and `"auto"` raises on an RT-core GPU whose driver lacks OptiX 9.0. Pass `performance.traversal="software"` to force Software BVH explicitly.
- Height fields, SDFs, and flex surfaces are traced as refitted OptiX triangle structures on RT-core GPUs.

## First frame: warmup, caches, and warm starts

A configuration's cold first frame on a fresh machine performs four one-time steps:

1. **Compile pure-Python Warp kernels / split PTX** via NVRTC and write them to disk (`~/.cache/warp` and `$RAYWARP_CACHE_DIR/ptx/`).
2. **Create OptiX modules** (on RT-core GPUs) and cache them in `$RAYWARP_CACHE_DIR/optix/`.
3. **Upload the scene** (decoding & compressing textures once into `$RAYWARP_CACHE_DIR/textures/`).
4. **Bake static structures** (SVOPP GI probe volume, light visibility grid, environment prefilter into `$RAYWARP_CACHE_DIR/bakes/`).

Subsequent processes find all four in the local disk caches and start in milliseconds to a few seconds with **0 recompiles**.

### Ahead-of-time warmup (`raywarp warmup` and `Renderer.warm`)

For Docker images, CI runners, and fresh compute nodes, warm the fixed inline fast kernels from the shell:

```bash
raywarp warmup          # core 1-SPP opaque pinhole kernels (fast_pbr or sw_fast_pbr_*)
raywarp warmup --rich   # also warm rich_refl, rich_glass, rich_spp (or sw_fast_pbr_refl / glass)
```

In Python, `Renderer.warm` takes the `Renderer` constructor arguments plus the simulator state and returns a `concurrent.futures.Future` immediately. It warms kernels, OptiX modules, and scene bakes in the background so the real `Renderer(...)` starts instantaneously:

- Warm at your run's world count, cameras, resolution, and `per_world` declaration so sharing and GI groups match.
- Multiple `warm` calls overlap CPU work while serializing device steps cleanly; identical concurrent warms share one future.
- In an `asyncio` loop: `await asyncio.wrap_future(future)`.
- `Renderer.warm(..., nearby=64)` also pre-warms OptiX modules one setting change away (useful for interactive viewers).

Without `Renderer.warm`, `Renderer(...)` starts compiling required Warp modules on background threads immediately so scene setup and physics initialization overlap compilation. `Renderer.wait_compiles()` waits without touching the GPU.

### Disk caches

| cache | location | keyed by |
| --- | --- | --- |
| Warp kernels | `~/.cache/warp` | generated kernel code hash (transitive callee tracking) |
| AST-scoped OptiX PTX | `$RAYWARP_CACHE_DIR/ptx` | AST-normalized `program_digest(scope)` (`"thin"` / `"fast"` / `"rich"`) + arch + Warp version |
| OptiX driver modules | `$RAYWARP_CACHE_DIR/optix` | PTX + bound values + arch register cap + driver version (POSIX `flock`-safe) |
| Textures | `$RAYWARP_CACHE_DIR/textures` | image content, channels, color spaces, wraps, storage |
| Bakes (SVOPP GI, light grid, env) | `$RAYWARP_CACHE_DIR/bakes` | scene geometry, lights, environment, `shade/trace/kernels` code digest |

`RAYWARP_CACHE_DIR` defaults to `~/.cache/raywarp` (set it empty to disable disk caching). Inspect or bound cache size with the CLI:

```bash
raywarp cache info                # size of every cache directory
raywarp cache prune --max-gb 20   # LRU-prune bakes, textures, PTX, conversions, .rayw
```

OptiX's module cache self-bounds; clear Warp's cache with `warp.clear_kernel_cache()`.

## Zero steady-state recompiles

Because Raywarp dispatches into fixed split-PTX modules (`fast_pbr`, `rich_refl`, `rich_glass`, `rich_spp`, `thin_wavefront`) and fixed Software BVH kernels (`sw_fast_pbr_*`), **steady-state rendering triggers 0 NVRTC recompiles** across:

- **Scene changes:** swapping robots, props, triangle counts, textures, lights, environment maps, and per-world randomizations.
- **Resolution, world count, and camera count changes:** `512² × 64w`, `1024² × 128w`, `512² × 512w`, multi-camera rigs.
- **Output / AOV selection:** toggling `rgb`, `depth`, `seg`, `normal`, `albedo`, `position`, `uv`, `roughness`, `metallic`, `emission`, `motion`, or `hdr` via the runtime output word.
- **Runtime settings & tier switches:** toggling `shadows.enabled`, `reflections.enabled`, `transparency.enabled`, `surfaces.textures`, `surfaces.backface_culling`, `lighting.emissive_lights`, `aa.mode` (`none` / `fxaa` / `taa`), tone mapping (`pbr_neutral` / `agx` / `aces`), exposure, grading, bloom, fog, SSS, DoF, and camera ISP effects.

First-time lazy compilation only happens **once per machine/architecture** the first time you enter a new kernel tier (e.g., entering `rich_refl` on your first reflection/TAA scene, `rich_glass` on your first transmissive scene, `rich_spp` on your first `aa.spp > 1` scene, or `thin_wavefront` for SVGF/RTAO), and is persisted to disk immediately.

## Running on the CPU

The renderer runs unchanged on Warp's CPU device (`wp.ScopedDevice("cpu")`), matching GPU outputs within a few 1/255 (63.3 dB PSNR). Each launch fans out across all CPU cores in the process affinity mask with bit-identical results; pin separate worker processes with `taskset`.

```python
with wp.ScopedDevice("cpu"):
  d = mjw.make_data(mjm, nworld=4)
  mjw.forward(m, d)
  r = rw.Renderer(rw.integrations.mujoco.scene(mjm, mjw.put_model(mjm)), nworld=4, resolution=(32, 32))
  r.render(d)
```

The first CPU frame compiles CPU kernels once (~25 s on 32 cores), then caches them.

**Measured 8-core CPU performance** (warm cache, single-world interactive / headless eval):

| preset | `512 × 512` | `256 × 256` |
| --- | ---: | ---: |
| Raywarp `FAST` | **50.6 ms (19.8 FPS)** | **17.2 ms (58.2 FPS)** |
| Raywarp `BALANCED` | **394.7 ms (2.5 FPS)** | **112.3 ms (8.9 FPS)** |

On a 32-vCPU EPYC 7R13 (Franka in a small room, 512², images/s):

| renderer | images/s |
| --- | ---: |
| Raywarp `FAST`, 1 to 4 worlds | 22.0 to 26.2 |
| Raywarp `BALANCED`, 1 to 4 worlds | 21.0 to 24.9 |
| MuJoCo OpenGL through OSMesa (shadow maps on) | 7.7 |
| PyBullet TinyRenderer | 3.9 |
| MuJoCo Warp's renderer on the CPU | 3.3 |

## Developing kernel code

OptiX PTX cache keys use AST-normalized scoped digests (`program_digest(scope)` for `"thin"`, `"fast"`, `"rich"`): comments, docstrings, formatting edits, and edits to plain-Warp post modules (`bloom`, `dof`, `sss`, `lut`, `deferred`, `history`, `auto`) never invalidate cached OptiX PTX, while any true device-code or transitive-callee edit invalidates its exact dependent scope automatically. For fast correctness iteration, `wp.config.optimization_level = 2` before the first render compiles faster at the expense of slower GPU execution (keyed separately so debug builds never collide with optimized cache entries).

## Sensor effects and multi-GPU

Camera ISP and depth sensor effects run as a post-display pass only when enabled. On RTX PRO 6000 (Franka `FAST`, 512² × 512 worlds):

| effect | added cost |
| --- | ---: |
| shot / read noise | +3.5 ms |
| range depth noise | +1.2 ms |
| stereo depth | +2.7 ms |
| noise + ADC + response + vignette | +4.4 ms |

For multi-GPU setups, create one `Renderer` per GPU (one process or thread per device). Each GPU holds its own `GpuScene` and simulator state; nothing is shared across devices.

## Measuring and profiling (`Renderer.profile`)

Use `r.profile(sim, warmup=..., repeats=..., attribute=True, ptx=True, graph=True)` to inspect per-pass frame timings (CUDA events on GPU, `perf_counter` on CPU), launch counts, feature-level frame-time attribution, scene & pixel utilization telemetry, true interval-deduplicated 10-category VRAM, execution tier & Wavefront fallback reasons, and PTX spill budgets ([full guide in Profiling](profiling.md)). Normal `r.render()` calls incur zero profiling overhead:

```python
prof = r.profile(d, warmup=1, repeats=2)
print(prof.summary())
data = prof.to_dict()
assert data["total_ms"] >= 0.0
```

```bash
python -m benchmarks.run --scene franka --worlds 64 --res 512   # ms/frame, images/s, first frame, compiles
python -m benchmarks.run --scene franka --worlds 64 --res 512   # again: warm start
```

When timing custom scenes, warm up at least one frame and call `wp.synchronize_device()` before reading the clock. Record hardware, settings, scene, batch size, resolution, traversal backend, and cache state alongside every number.

**Per-pixel counters** (debug mode; do not use for throughput claims): create the renderer under `raywarp.core.pipeline.platform.tuning.override(counters=True)` and read `r.counters()` for per-pixel means of samples, layers, shadow/reflection rays, and light candidate/caster counts.

## Headline verified numbers

Verified on **RTX PRO 6000 Blackwell** (`sm_120`, OptiX inline fast/rich, driver 620.73.04, Warp 1.18.0) and **NVIDIA H200** (`sm_90`, Software BVH inline fast, Warp 1.18.0), 0 steady-state recompiles, 0 NaNs, 0 host syncs ([full tables in Benchmark](benchmark.md)):

| GPU & backend | benchmark | preset | steady ms | throughput |
| --- | --- | --- | ---: | ---: |
| **RTX PRO 6000** (OptiX) | 512² × 512w RL batch (`fast_512w_uncoated`) | `FAST` | **9.91 ms** | **51.6k img/s** |
| **RTX PRO 6000** (OptiX) | 1024² × 128w RL saturation (134.2 MPix/frame) | `FAST` | **12.86 ms** | **9.95k img/s (10.43 GPix/s)** |
| **RTX PRO 6000** (OptiX) | 512² × 512w RL saturation (textured) | `FAST` / `BALANCED` (TAA) | **14.16 ms** / 51.71 ms | **36.2k** / 9.9k img/s |
| **RTX PRO 6000** (OptiX) | 512² × 512w Franka MJCF (arch-tuned `64`-reg `thin_fast`) | `FAST` | **32.22 ms** | **15.9k img/s (`+4.95%`, `2.0×` `gs-madrona` rasterizer)** |
| **RTX PRO 6000** (OptiX) | Sponza 1080p (Wave-4B fused pipeline, CUDA Graph) | `BALANCED` / `QUALITY` | **2.81 ms** / **4.16 ms** | **355 FPS (`1.52×`)** / **240 FPS (`1.44×`)** |
| **RTX PRO 6000** (OptiX) | `robot_interior` 1080p glass (`K030` 2-launch opaque+glass) | `BALANCED` | **4.58 ms** | **218.5 FPS (`1.44×`)**; **`7.3×`** cleaner glass, **`1.73 s`** bound compile |
| **RTX PRO 6000** (OptiX) | End-to-end Neural TSR (`aa.scale=0.5, aa.tsr="neural"`) | `BALANCED` + TSR | **0.615 ms** / **41.3 ms** | **1,627 FPS** (1080p apt, `45.4 dB`) · **12.4k img/s** (Franka `512²×512w`, `2.39×`) |
| **RTX PRO 6000** (OptiX) | `>16.7M`-thread multi-chunk (`512² × 128w = 33.55M` threads) | `BALANCED` | **25.24 ms** | **5,071 img/s** (`51.7 dB` bit-consistent across chunks) |
| **RTX PRO 6000** (OptiX) | `K007` fused bloom turnaround · `pinned_host_copy` D2H | `QUALITY` / 64 MB | **0.233 ms** / **1.19 ms** | **`-6.8%` to `-7.0%`** bloom (`MAE=0.0`) · **`56.4 GB/s` (`30.8×`)** D2H |
| **RTX PRO 6000** (OptiX) | Compacted 2-pass OptiX reflections + coat merge (20 configs) | `BALANCED` / `QUALITY` | **1.25×–1.43×** | `0` regressions (Niagara Bistro `1.28×–1.29×`) |
| **RTX PRO 6000** (OptiX) | `12 B/px` penumbra + `QUALITY s=2+pen` (+ opt-in compaction) | `QUALITY` | **1.21×–1.52×** | **1.35×–2.18×** w/ compaction; **`-1.07 to -4.29 GB` VRAM** |
| **RTX PRO 6000** (OptiX) | Pack 3 USD/OpenPBR hero scenes (1w, TAA-16 + SVOPP GI) | `BALANCED` / `QUALITY` | **0.41–0.83 ms** | **1.2k–2.5k img/s** |
| **H200** (Software BVH) | 512² × 512w RL batch (`fast_512w_uncoated`) | `FAST` | **41.33 ms** | **12.4k img/s (3.25 GPix/s)** |
| **H200** (Software BVH) | 256² × 64w `BALANCED` / 512² × 16w `QUALITY` (SW inline unlock) | `BALANCED` / `QUALITY` | **9.75 / 11.37 ms** | **`1.89×` / `1.69×`** vs Wavefront (`49.8–50.7 dB` parity) |
| **H200** (Software BVH) | 1024² × 64w RL saturation (`rl_64w_1024`) | `FAST` | **19.93 ms** | **3.21k img/s (3.37 GPix/s)** |
| **H200** (Software BVH) | 512² × 64w glossy reflections (`balanced_64w_refl`) | `BALANCED` | **8.54 ms** | **7.49k img/s (1.96 GPix/s)** |
| **H200** (Software BVH) | 512² × 1w optical glass (`quality_1w_glass`) | `QUALITY` | **0.748 ms** | **1.34k img/s (0.35 GPix/s)** |

## See also

- [Install](install.md): extras, supported GPUs, and `raywarp warmup`
- [Settings](settings.md): `FAST`, `BALANCED`, `QUALITY` presets and every field
- [Profiling and bottleneck analysis](profiling.md): `Renderer.profile(attribute=True, ptx=True, graph=True)`, VRAM attribution, diffs, fleet sweeps, and scaling reports
- [Benchmark](benchmark.md): full RTX PRO 6000, H200, and cross-renderer comparison tables
- [Robotics](robotics.md): CUDA graphs, batch masking, and zero-copy outputs
