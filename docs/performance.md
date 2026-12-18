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
| **OptiX Inline Fast** | `fast_pbr` (2-launch opaque + tile-marked alpha tail) | 1-SPP opaque & simple-alpha pinhole PBR (`FAST`, RL batches, RGB/depth/seg) | Single opaque launch (`80–96` regs) + zero-atomic alpha tail, **0 B `.local` / 0 `call.uni`**, up to **51.6k img/s** (512² × 512w) / **10.43 GPix/s** and **15.7k img/s** on Franka `512² × 512w` (`2.0×` `gs-madrona` 0.0.11 rasterizer) on RTX PRO 6000 |
| **OptiX Inline Rich** | `rich_refl` + `rich_bounce`, `rich_glass`, `rich_spp` (lazy split PTXs) | `BALANCED` (fused TAA-16 + `HDR_SQRT16` + 2-pass reflections), `QUALITY` (`s=2+pen` + AgX Punchy + glass `cap=255` + bloom), fisheye/distortion, multi-SPP, extra AOVs | Compiles only the companion PTX you use; specialized via OptiX bound values (`0.0 s` NVRTC recompile); compacted 2-pass reflections (`1.25–1.43×`, `0` reg), **`4.80–6.49×` faster glass**, **`-768 MB` VRAM** (`HDR_SQRT16`), **all modules at 0 B `.local` & 0 `call.uni`** |
| **Software Inline Fast** | `sw_fast_pbr_{prims,mesh,tex}` + 2-pass `sw_fast_pbr_{refl,refl_bounce,glass}` | Non-RTX GPUs (A100, H100, H200) and multi-core CPUs | Zero-spill (`128 regs / 25% occ`), inline LightGrid, register-ABI LTC, Wave-3 `BALANCED`/`QUALITY` TAA + aniso unlock (**`1.89×` `BALANCED`**, **`1.69×` `QUALITY`** on H200); **12.4k img/s** `FAST` (512² × 512w) on H200 |
| **Wavefront Thin-Trace** | `thin_wavefront` (`0 B .local`) + modular Warp shade/post kernels | General fallback (SVGF, RTAO, `spp > 1` + glass, >16 lights on software, dim-1 flex curves) | Decoupled primary / shadow / reflection / layer thin-trace queues chunked to a `~256 MiB` scratch budget |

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
5. **Let CUDA graphs work.** On CUDA, `r.render(sim)` records the frame as a CUDA graph on the second frame whose inputs repeat and replays it thereafter with zero host syncs. In-place writes keep the graph alive: simulator state, `camera_pose`, per-world tables, and integer seeds. To fuse physics and rendering into a single graph: `graph = r.capture(lambda: mjw.step(m, d), sim=d)`, then `graph.launch(d)` ([robotics](robotics.md#step-and-render-in-one-cuda-graph)).
6. **Render only active worlds.** `r.render(d, active=ids)` takes a `(k,)` int32 device array of world ids (`-1` skips a slot). Frame time scales linearly with active worlds; skipped worlds retain their previous outputs ([robotics](robotics.md#skip-finished-episodes-with-the-batch-mask)).
7. **Write straight into the policy's tensor.** `rw.settings.ColorOutput(channels=3, planar=True)` writes `(nworld * ncam, 3, H, W)` channels-first (`uint8` or `float16`). `r.bind_outputs(rgb=tensor_as_warp_array)` renders directly into your PyTorch/JAX buffer with zero copy.
8. **Never read back per frame.** Use `out.torch()` / `wp.to_torch` views rather than `.numpy()`. For video, encode directly from device memory via NVENC ([recording](recording.md)).
9. **Share static scenery.** Static instances are stored and traced once across all worlds (`r.layout` shows what is shared). Per-world colors keep sharing intact; per-world poses, sizes, or meshes opt an instance out ([robotics](robotics.md)).
10. **Identical views.** `performance.render_order="world"` is faster when every world renders nearly the same image (fixed cameras on mostly static scenes).
11. **Compress textures & pack geometry.** On CUDA, `TextureStorage(compression="auto")` uses hardware **BC1 / BC4 / BC5 / BC7** block compression (4–8× lower texture VRAM, native texture-unit decode). Meshes automatically pack vertices at **12 B/vertex** on device.
12. **Warm caches before training** ([below](#first-frame-warmup-caches-and-warm-starts)).
13. **Big USD scenes:** bake once to `.rayw` (`raywarp prepare` or `rw.formats.usd.bake`) and keep on fast local storage.

## OptiX and Non-RTX Software BVH

OptiX traces on hardware RT cores and requires an NVIDIA driver serving **OptiX 9.0** (R580 or newer). OptiX ships in the driver and Raywarp bundles the headers, so nothing extra needs to be installed.

- `performance.traversal="auto"` picks **OptiX** (`optix_inline_fast` / `optix_inline_rich` / `wavefront`) on GPUs with RT cores, and **Software BVH** (`sw_inline_fast` / `wavefront`) on A100, H100, H200, CPU, and dim-1 flex curve scenes.
- **Non-RTX Software BVH (A100 / H100 / H200):** single-pass `sw_fast_pbr_*` and 2-pass zero-spill rich (`sw_fast_pbr_{refl,refl_bounce,glass}`) kernels use 256-thread blocks (`128 regs / 25% occ`), 8×4 warp-coherent pixel tiles with Barrett shift-multiply indexing, inline LightGrid, register-ABI LTC, and 12 B/v packed meshes—delivering **12.4k img/s** `FAST` (3.25 GPix/s at 512² × 512w) and **7.49k img/s** `BALANCED` (`8.54 ms` at 512² × 64w) on an H200 with zero RT cores.
- Both paths render matching pixels (60–90 dB PSNR parity across scenes) with the full OpenPBR feature set.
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
| Warp kernels | `~/.cache/warp` | generated kernel code hash |
| Source-hashed OptiX PTX | `$RAYWARP_CACHE_DIR/ptx` | kernel-code digest + architecture + Warp version |
| OptiX driver modules | `$RAYWARP_CACHE_DIR/optix` | PTX + module record + driver version |
| Textures | `$RAYWARP_CACHE_DIR/textures` | image content, channels, color spaces, wraps, storage |
| Bakes (SVOPP GI, light grid, env) | `$RAYWARP_CACHE_DIR/bakes` | scene geometry, lights, environment, bake settings |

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

Editing any file in Raywarp's PTX kernel packages invalidates the source-code digest in `$RAYWARP_CACHE_DIR/ptx/` automatically, so stale PTX is never silently reused. For fast correctness iteration, `wp.config.optimization_level = 2` before the first render compiles faster at the expense of slower GPU execution (keyed separately so debug builds never collide with optimized cache entries).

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

Use `r.profile(sim, warmup=..., repeats=...)` to inspect per-pass frame timings (CUDA events on GPU, `perf_counter` on CPU), launch counts, and VRAM breakdown across scene, scratch, outputs, and post passes. Normal `r.render()` calls incur zero profiling overhead:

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
| **RTX PRO 6000** (OptiX) | 512² × 512w Franka MJCF (2-launch `thin_fast`) | `FAST` | **32.6 ms** | **15.7k img/s (`2.0×` `gs-madrona` 0.0.11 rasterizer)** |
| **RTX PRO 6000** (OptiX) | 1920×1080 × 1w fused TAA+Display + `HDR_SQRT16` | `BALANCED` | **1.96 ms** | **511 FPS** (`-768 MB` @ 134 MPix; **`4.80–6.49×` glass**) |
| **RTX PRO 6000** (OptiX) | 1024² × 128w RL + opt-in Neural TSR (`aa.scale=0.5`) | `BALANCED` + TSR | **48.4 ms** | **2.64k img/s (`2.84×`, `-655 MB` VRAM)** |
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
- [Benchmark](benchmark.md): full RTX PRO 6000, H200, and cross-renderer comparison tables
- [Robotics](robotics.md): CUDA graphs, batch masking, and zero-copy outputs
