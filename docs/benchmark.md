# Benchmark

In short: measure Raywarp on your GPU with `python -m benchmarks.run`, or inspect the verified **6-GPU Multi-Architecture Matrix** (`sm_75` Turing → `sm_120` Blackwell), Wave-4/5 compile-time & kernel optimization results, and cross-renderer comparisons below.

## Quick start

From a checkout's root:

```bash
python -m benchmarks.run --scene franka --worlds 64 --res 512
python -m benchmarks.run --scene franka --worlds 64 --res 512   # again: the warm first frame
```

The scene downloads on first use. The script prints its numbers and saves one PNG.

## Options

| option | default | what |
| --- | --- | --- |
| `--scene franka\|showcase\|sponza` | required | MuJoCo Menagerie's Franka, Raywarp's showcase room, Intel's New Sponza |
| `--worlds N` | 64 | worlds per frame, one camera each |
| `--res R` | 512 | square image side in pixels |
| `--settings default\|fast` | `default` | `rw.RenderSettings()`, or `rw.FAST` over it |
| `--frames N` | 100 | timed frames |
| `--device D` | `cuda` | the Warp device |
| `--png PATH` | `benchmark-<scene>.png` | the saved image |

[benchmarks/README.md](../benchmarks/README.md) explains each number, the scenes' sources and
their licences.

## Verified RTX PRO 6000 Blackwell (OptiX) & H200 Hopper (Software BVH)

Measured on the pure-Python NVIDIA Warp split-PTX architecture (`raywarp warmup` / local disk caches, **0 steady-state recompiles**, **0 NaNs**, **0 host syncs**, full CUDA-graph capture):

- **RTX PRO 6000 Blackwell (`sm_120`, 95 GiB VRAM, driver 620.73.04, CUDA 13.4, Warp 1.18.0):** hardware RT-core OptiX inline fast (`fast_pbr`, `0 B .local` / `0 call.uni`), lazy split rich companions (`rich_refl`, `rich_spp`, `rich_glass`), and `thin_wavefront` (`0 B .local`).
- **NVIDIA H200 (`sm_90`, 141 GiB VRAM, CUDA 13.4, Warp 1.18.0, Software BVH — zero RT cores):** single-pass `sw_fast_pbr_*` and 2-pass zero-spill rich (`sw_fast_pbr_{refl,refl_bounce,glass}`, `128 regs / 25% occ`, inline LightGrid, register-ABI LTC) inline kernels (`import raywarp` in **4.7 ms**; cold NVRTC compile **5.9–8.8 s** for `prims`/`mesh`/`tex`, warm process reload **0.11–0.15 s**, **0.00 MB** VRAM leak across 20× cycles, **63.3 dB** CPU/GPU PSNR parity). Dynamic GI relight is capped at **6 launches/frame**; `BALANCED` defaults to `shadows.samples=1, shadows.filter="penumbra", lighting.contact_ao=0.35` and `QUALITY` to `shadows.samples=2, shadows.filter="penumbra"`.

### RTX PRO 6000 Blackwell — RL batch & high-resolution saturation

| benchmark | worlds × res | preset / AA | tier | steady ms | graph ms | throughput | GPix/s | VRAM |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `fast_64w_uncoated` | 64 × 512² | `FAST` / none | `optix_inline_fast` | 1.35 ms | 1.35 ms | **47.3k img/s** | 12.41 | 0.06 GB |
| `fast_512w_uncoated` | 512 × 512² | `FAST` / none | `optix_inline_fast` | 9.91 ms | 9.87 ms | **51.6k img/s** | 13.54 | 0.88 GB |
| `fast_64w_depth` (RGB+D) | 64 × 512² | `FAST` / none | `optix_inline_fast` | 1.36 ms | 1.36 ms | **46.9k img/s** | 12.30 | 0.88 GB |
| `fast_64w_coated` | 64 × 512² | `FAST` / none | `optix_inline_fast` | 1.70 ms | 1.70 ms | **37.6k img/s** | 9.86 | 0.06 GB |
| `fast_512w_512` (textured RL) | 512 × 512² | `FAST` / none | `optix_inline_fast` | 14.16 ms | 14.12 ms | **36.2k img/s** | 9.48 | 2.67 GB |
| `fast_128w_1024` (134 MPix) | 128 × 1024² | `FAST` / none | `optix_inline_fast` | 12.86 ms | 12.85 ms | **9.95k img/s** | **10.43** | 2.67 GB |
| `balanced_64w_refl` | 64 × 512² | `BALANCED` / TAA-16 | `optix_inline_rich` | 5.71 ms | 5.72 ms | **11.2k img/s** | 2.94 | 0.88 GB |
| `balanced_512w_512_taa` | 512 × 512² | `BALANCED` / TAA-16 | `optix_inline_rich` | 51.71 ms | 51.21 ms | **9.90k img/s** | 2.60 | 8.39 GB |
| `balanced_512w_512_aa_none` | 512 × 512² | `BALANCED` / none | `optix_inline_rich` | 32.46 ms | 32.46 ms | **15.8k img/s** | 4.14 | 2.57 GB |
| `balanced_128w_1024_taa` | 128 × 1024² | `BALANCED` / TAA-16 | `optix_inline_rich` | 46.72 ms | 46.73 ms | **2.74k img/s** | 2.87 | 8.39 GB |
| `balanced_128w_1024_aa_none` | 128 × 1024² | `BALANCED` / none | `optix_inline_rich` | 27.52 ms | 27.49 ms | **4.65k img/s** | 4.88 | 2.57 GB |
| `lights_area_ltc` | 16 × 512² | `BALANCED` / TAA-16 | `optix_inline_rich` | 1.99 ms | 1.99 ms | **8.03k img/s** | 2.10 | 0.88 GB |
| `lights_64_grid` (64 lights) | 16 × 512² | `BALANCED` / TAA-16 | `optix_inline_rich` | 2.64 ms | 2.64 ms | **6.07k img/s** | 1.59 | 0.88 GB |
| `quality_1w_glass` | 1 × 512² | `QUALITY` / TAA-16 | `optix_inline_rich` | 0.79 ms | 0.80 ms | **1.27k img/s** | 0.33 | 0.88 GB |

### RTX PRO 6000 Blackwell — Pack 3 USD/OpenPBR hero scenes (1 world, TAA-16 + SVOPP GI)

| scene | instances / tris | `BALANCED` ms | `QUALITY` ms | tier | notes |
| --- | ---: | ---: | ---: | --- | --- |
| `15_optical_glass_lab` (OpenPBR glass) | 24 / 15.3k | **1.58 ms** | **1.70 ms** | `rich_glass` | 1080p `QUALITY` 4.56 ms (`219 FPS`) |
| `16_luxury_watch_metals` | 31 / 31.0k | **0.65 ms** | **0.68 ms** | `rich_refl` | 3× RectLight + DomeLight |
| `17_robotics_workbench_clutter` | 70 / 15.0k | **0.48 ms** | **0.51 ms** | `rich_refl` | fisheye 0.39 ms; post DoF 0.85 ms |
| `18_subsurface_organic_still_life` | 34 / 47.3k | **0.83 ms** | **0.92 ms** | `rich_refl` | 5 lights (Rect + Sphere) + velvet cloth |
| `20_extreme_scale_micro_macro` | 30 / 21.7k | **0.51 ms** | **0.56 ms** | `rich_refl` | multi-scale hangar & micro props |
| `21_multicam_factory_cell` (4-cam + AOVs) | 139 / 10.3k | **4.68 ms** *(1-cam)* | **34.73 ms** *(4-cam)* | `rich_glass` | RGB + Depth + Normal + Instance Seg |

### NVIDIA H200 Hopper (Software BVH — zero RT cores)

| benchmark | worlds × res | preset | tier | steady ms | graph ms | throughput | GPix/s | cold compile | warm reload |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fast_64w_uncoated` | 64 × 512² | `FAST` | `sw_inline_fast` | 5.18 ms | 5.18 ms | **12.4k img/s** | 3.24 | 6.0 s (`prims`) | 0.14 s |
| `fast_512w_uncoated` | 512 × 512² | `FAST` | `sw_inline_fast` | 41.33 ms | 41.34 ms | **12.4k img/s** | **3.25** | 0.0 s (cached) | 0.14 s |
| `fast_64w_coated` | 64 × 512² | `FAST` | `sw_inline_fast` | 5.43 ms | 5.44 ms | **11.8k img/s** | 3.09 | 0.0 s (cached) | 0.11 s |
| `fast_64w_depth` (RGB+D) | 64 × 512² | `FAST` | `sw_inline_fast` | 5.36 ms | 5.35 ms | **12.0k img/s** | 3.13 | 0.0 s (cached) | 0.11 s |
| `fast_64w_32k_mesh` | 64 × 512² | `FAST` | `sw_inline_fast` | 7.86 ms | 7.84 ms | **8.14k img/s** | 2.13 | 5.9 s (`mesh`) | 0.11 s |
| `rl_256w_512` | 256 × 512² | `FAST` | `sw_inline_fast` | 20.66 ms | 20.66 ms | **12.4k img/s** | 3.25 | 0.0 s (cached) | 0.12 s |
| `rl_64w_1024` | 64 × 1024² | `FAST` | `sw_inline_fast` | 19.93 ms | 19.93 ms | **3.21k img/s** | **3.37** | 0.0 s (cached) | 0.15 s |
| `mat_textured_aniso1` | 16 × 512² | `FAST` | `sw_inline_fast` | 4.67 ms | 4.66 ms | **3.43k img/s** | 0.90 | 8.8 s (`tex`) | 0.11 s |
| `fast_64w_spp2` | 64 × 512² | `FAST` 2×2 spp | `sw_inline_fast` | 18.63 ms | 18.64 ms | **3.44k img/s** | 0.90 | 8.6 s (`spp`) | 0.13 s |
| `mat_glass_nested` | 1 × 512² | `QUALITY` (no AA / TAA) | `sw_inline_fast` / `wavefront` | 1.02 / 1.68 ms | 1.02 / 1.68 ms | **979 / 596 img/s** | 0.26 | 63.9 s (`glass`) | 0.11 s |
| `balanced_64w_refl` | 64 × 512² | `BALANCED` (2-pass rich) | `sw_inline_fast` | **8.54 ms** | 8.54 ms | **7.49k img/s** | 1.96 | 128 regs / 25% occ | **1.21×** vs `5bcf` |
| `lights_area_ltc` | 16 × 512² | `BALANCED` (register-ABI LTC) | `sw_inline_fast` | **3.04 ms** | 3.04 ms | **5.26k img/s** | 1.38 | 128 regs / 25% occ | **1.71×** vs `5bcf` |
| `lights_64_grid` | 16 × 512² | `BALANCED` (inline LightGrid) | `sw_inline_fast` | **4.12 ms** | 4.12 ms | **3.88k img/s** | 1.02 | 128 regs / 25% occ | 0.11 s |
| `shadows_soft_4` | 16 × 512² | `QUALITY` (`shadows.samples=4`) | `sw_inline_fast` | **4.67 ms** | 4.67 ms | **3.43k img/s** | 0.90 | 128 regs / 25% occ | 0.11 s |
| `quality_1w_glass` | 1 × 512² | `QUALITY` (2-pass glass) | `sw_inline_fast` | **0.748 ms** | 0.75 ms | **1.34k img/s** | 0.35 | 128 regs / 25% occ | **1.07×** vs `5bcf` |
| `gi_ambient_cube` | 1 × 512² | `BALANCED` (SVOPP GI) | `sw_inline_fast` | **0.288 ms** | 0.29 ms | **3.47k img/s** | 0.91 | 128 regs / 25% occ | 0.11 s |

### Wave-4 & Wave-5 Verified Speedups, Compile-Time Slashing & Readback (`sm_120` & `sm_89`)

Strict interleaved **ABBA** measurements on NVIDIA RTX PRO 6000 Blackwell (`sm_120`, Driver `620.73.04`, CUDA `13.4`, Warp `1.18.0`, OptiX `9.1`) and NVIDIA L4 (`sm_89`). All 9 OptiX PTX modules verify **`0 B .local` / `0 vprintf` / `0 external call.uni`** with `FastLaunchParams = 7,272 B` and `RichLaunchParams = 7,456 B <= 7,680 B`, and **`0` host syncs**:

| Track | Workload / Scope | Baseline | After Wave-4/5 | Gain / Parity |
| --- | --- | ---: | ---: | --- |
| **`K030` 2-Launch Opaque-First Glass** | `robot_interior` 1080p `BAL` (`sm_120` / `sm_89`) | `6.72 ms` / `116.70 ms` | **`4.56 ms` (`219 FPS`) / `56.18 ms` (`17.8 FPS`)** | **`1.47×` (`sm_120`) / `2.08×` (`sm_89`)**; `99.9 dB`, `MAE = 0.0000` |
| **`K030` + Wave-4/5 Temporal Stability** | `robot_interior` 1080p `BAL` (24f TAA + 16f std) | `6.60 ms` (`151.6 FPS`) | **`4.58 ms` (`218.5 FPS`, `1.44×`)** | **`7.3×`** cleaner glass (`0.558`), **`12.9×`** cleaner walls (`0.123`), **`15.2×`** full-frame |
| **Wave-4B Fused Pipeline (Sponza 1080p)** | `BALANCED` / `QUALITY` (CUDA Graph, `sm_120`) | `4.273 ms` / `6.001 ms` | **`2.812 ms` (`355 FPS`) / `4.161 ms` (`240 FPS`)** | **`1.52×` (`-34.2%`)** `BAL` / **`1.44×` (`-30.7%`)** `QUAL` |
| **End-to-End Neural TSR (`0.5×`)** | `apartment` 1080p `BAL` · Franka `512²×512w` `BAL` | `1.118 ms` / `98.72 ms` | **`0.615 ms` (`1,627 FPS`) / `41.30 ms` (`12,397 img/s`)** | **`1.82×` (`45.40 dB`)** / **`2.39×` (`33.65 dB`)**; `+3.5–4.5 dB` over Analytic TSR |
| **`>16.7M`-Thread Multi-Chunk `BALANCED`** | `512² × 128w` (`33.55M` threads, 2 chunks) | chunk-1 clobber | **`25.24 ms` (`5,071 img/s`)** | Chunk 0 vs Chunk 1 (`w=0 / 64 / 127`) bit-consistent (`51.7 dB` vs 1w ref) |
| **Cold first frame (kernel store)** | living room `inline_rich` glass, fresh caches, `sm_120` | `253.0 s` (NVRTC of the rich glass PTX) | **`10.4 s`** (OptiX module creation; PTX and Warp binaries downloaded) | **`24×`**; steady frame unchanged (`1.185 → 1.183 ms`), same image; per GPU: [kernel store](install.md#the-kernel-store) |
| **`thin_fast` Alpha Split & SW/WF Collapse** | `thin_fast` opaque · `sw_fast_pbr` · `wf_primary/sec` | `2,947 KB` · `47.6 s` · `57.8 s` | **`2,039 KB` (`-30.8%`) · `24.6 s` (`<=3`) · `30.9 s`** | **`1.93×`** SW cold compile ($2^{15} \to \le 3$); **`1.87×`** (`-46.5%`) WF compile |
| **`K007` Fused Bloom Bottom Turnaround** | `1080p 1w` / `4×512²` (4/4 ABBA, integrated) | `0.269 / 0.264 ms` | **`0.233 ms` / `0.224 ms`** | **`-6.81%` / `-6.97%`** (`100.0 dB`, `MAE = 0.000000`) |
| **Pinned D2H Staging (`device.py`)** | `1080p` (`8.3 MB`) · `64w×512²` (`64 MB`) | `15.5 / 1.83 GB/s` | **`52.3 GB/s` (`0.159 ms`) / `56.4 GB/s` (`1.189 ms`)** | **`3.37×` / `30.8×`** via `pinned_host_copy`; `host_copy` auto-stages `>=16 MiB` (`1.43×`) |

*(Two candidates — `K003` fused soft-shadow + motion and `K036` 16×16 tiled soft-shadow filter — regressed `+0.24%` to `+3.69%` in ABBA testing and were cleanly deleted to preserve one fast code path.)*

### 6-GPU Multi-Architecture Profiling Matrix

Measured across **6 distinct NVIDIA GPU architectures** spanning 5 hardware generations (**Turing → Ampere → Ada → Hopper → Blackwell**), CUDA events (`0` host syncs everywhere):

| Workload | Preset | RTX PRO 6000 (`sm_120`, OptiX) | H200 (`sm_90`, SW-BVH) | L4 (`sm_89`, OptiX) | A10G (`sm_86`, OptiX) | A100 (`sm_80`, SW-BVH) | T4 (`sm_75`, OptiX) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Hardware** | SMs / L2 / BW | 188 / 128 MB / 1.60 TB/s | 132 / 60 MB / 4.81 TB/s | 58 / 48 MB / 300 GB/s | 80 / 6 MB / 600 GB/s | 108 / 40 MB / 2.04 TB/s | 40 / 4 MB / 320 GB/s |
| **Franka `512²×512w`** | `FAST` | **32.22 ms** (`15,893 img/s`, tuned) | **263.19 ms** (`1,945 img/s`) | **185.98 ms** (`2,753 img/s`, tuned) | **153.83 ms** (`3,328 img/s`) | **432.02 ms** (`1,185 img/s`) | **514.66 ms** (`995 img/s`) |
| **Franka `512²×512w`** | `BALANCED` | **143.17 ms** (`3,576 img/s`) | **315.65 ms** (`1,622 img/s`) | **570.86 ms** (`897 img/s`) | — | **522.22 ms** (`980 img/s`) | **1,368.44 ms** (`374 img/s`) |
| **Franka `512²×512w`** | `QUALITY` | **191.58 ms** (`2,673 img/s`) | **432.12 ms** (`1,185 img/s`) | **816.01 ms** (`627 img/s`) | — | **702.57 ms** (`729 img/s`) | — |
| **Franka `128²×512w`** | `FAST` | **4.26 ms** (`120,261 img/s`) | **25.25 ms** (`20,281 img/s`) | **23.26 ms** (`22,011 img/s`) | — | **41.94 ms** (`12,207 img/s`) | — |
| **Franka `128²×512w`** | `BALANCED` | **16.37 ms** (`31,281 img/s`) | **29.21 ms** (`17,530 img/s`) | **63.36 ms** (`8,080 img/s`) | — | **48.77 ms** (`10,498 img/s`) | — |
| **Sponza `1080p×1w`** | `FAST` | **0.78 ms** graph (`1,287 FPS`, `1.40×`) | **6.91 ms** (`145 FPS`) | **4.35 ms** (`230 FPS`) | — | **11.41 ms** (`88 FPS`) | — |
| **Sponza `1080p×1w`** | `BALANCED` | **1.39 ms** graph (`720 FPS`, `1.34×`) | **8.53 ms** (`117 FPS`) | **6.52 ms** (`153.5 FPS`, tuned) | — | **13.93 ms** (`72 FPS`) | — |
| **Sponza `1080p×1w`** | `QUALITY` | **1.82 ms** graph (`548 FPS`, `1.20×`) | **11.26 ms** (`89 FPS`) | **10.26 ms** (`97 FPS`) | — | **18.90 ms** (`53 FPS`) | — |
| **Glass `512²×64w`** | `BALANCED` | **74.07 ms** (`863 img/s`) | **169.10 ms** (`378 img/s`) | — | — | **259.59 ms** (`246 img/s`) | — |

**Key multi-architecture takeaways:**
- **Opposite per-arch OptiX register optima (auto-selected in `device.py`):** Ada (`sm_89`, L4) wins **`+19.11%`** on `Franka 512²×512w FAST` (`4/4` ABBA, bit-exact `0` diff) at `96` regs and **`+13.38%`** on `Sponza 1080p BALANCED` at `128` regs, while Blackwell (`sm_120`, RTX PRO 6000) wins **`+4.95%`** (`15,893 img/s`) by *lowering* uncoated `thin_fast` to `64` regs (`66.7%` occupancy).
- **RT cores vs HBM3e bandwidth crossover:** A 72 W **L4** beats a 700 W **H200** (`16×` more DRAM bandwidth) on `Sponza 1080p` across all presets (`1.59×` `FAST`, `1.14×` `BALANCED`, `1.10×` `QUALITY`), whereas on heavy multi-world `Franka 512²×512w BALANCED`/`QUALITY` (`10.6–11.1 GB` TAA/HDR traffic) **H200** beats L4 by **`1.81×`–`1.89×`** and **A100** also beats L4!
- **SW-BVH L1 dominance (`sm_80` / `sm_90`):** Keeping `SW_FAST_BLOCK_DIM = 256` (zero SMEM BVH stack, returning 100% of the unified 192–256 KiB SMEM/L1 to L1 cache) beats `block_dim = 64` by **`+26.1%` on H200** and **`+16.4%` on A100**.

### Wave-3 Verified Optimization Highlights (RTX PRO 6000 `sm_120`, H200 `sm_90`, 8-Core CPU)

All GPU numbers below are strict interleaved **ABBA/BAAB** measurements on warm caches with **0 B `.local` / 0 `call.uni` / 0 `vprintf`** PTX, **0 host syncs**, and full CUDA-graph replay:

#### RTX PRO 6000 Blackwell (`sm_120`, OptiX)

| Optimization track | Workload / preset | Measured result | VRAM / quality impact |
| --- | --- | --- | --- |
| **Fused TAA+Display + `HDR_SQRT16` + Glass Reg Cap (`255`)** | 1080p `BALANCED` (`1w`) · `64w × 512²` Glass (`BAL`/`QUAL`) | **`1.957 ms` (`511 FPS`)** @ 1080p `BAL` (`1.24×`); **`4.80×`** `BAL` / **`6.49×`** `QUAL` glass (`172.6 → 36.0 ms` / `619.7 → 95.5 ms`) | **`-768 MB` VRAM** (`-20.7%`) @ 134 MPix (`128w×1024²`, `512w×512²`); `62–66 dB` parity vs FP32 |
| **Compacted 2-Pass OptiX Reflections + Coat Merge** | 20 configs (`matte20`, `glossy80`, `coated`, Niagara Bistro) | **`1.25×–1.43×`** full-frame speedup (`1.16×–1.43×`, **0 regressions**); Bistro `1.28×–1.29×` (`21.3 → 16.7 ms` `BAL`, `75.7 → 58.5 ms` `QUAL`) | Reflection cost cut **`2.2×–9.1×`**; `0.000000` MAE (`SSIM 1.0000`) on Bistro |
| **`12 B/px` Penumbra + `QUALITY s=2+pen` + Opt-In Compaction** | 18 configs (`T2/T4/T7/T10a/T11c/home_0/Sponza`) | `QUALITY s=2+pen`: **`1.21×–1.52×`** vs `s=4` (18/18 wins); opt-in `shadows.temporal_compaction=True`: **`1.35×–2.18×`** (`T11c 128w×1024²` `507.9 → 232.6 ms`) | **`-1.07 GB`** @ `512w×512²` / **`-4.29 GB`** @ `512w×1024²` (`20 → 12 B/px`); beats `s=4` Frame-0 SSIM & PSNR; `66.4–100 dB` dynamic guardrails |
| **2-Launch `thin_fast` Alpha Tail (Franka MJCF)** | `512² × 512w` `mjx_single_cube.xml` `FAST` | **`15,693 img/s` (`32.63 ms`)** — **`1.87×`** faster than prior `rich_glass` (`60.95 ms`) & **`2.0×` faster than `gs-madrona==0.0.11` Vulkan rasterizer (`7,862 img/s`)** | Within `9%` of pure-opaque floor (`29.93 ms`); `64.89 dB` parity on translucent `mocap_target` |
| **Opt-In Pure-Warp Neural TSR (`aa.scale=0.5, aa.tsr="neural"`)** | `128w × 1024²` RL · `64w × 1024²` RL · `1w 1080p` | **`2.84×`** (`2,642 img/s`, `48.4 ms`) @ `128w×1024²`; **`2.80×`** @ `64w×1024²`; **`1.87×`** (`789 FPS`, `1.27 ms`) @ 1080p | **`-655 MB` VRAM** @ `128w×1024²` (`-367 MB` @ `64w`); `2,384 B` FP16 weights; **`11/11` unseen OOD pass** (`-8.3%` to `-24.3%` `VAL_SCORE`) |
| **48-Light GI Probe Shadow Cap & Unchanged GI Relight Skip** | `S11` 48-light `QUALITY` · `64w/256w/512w` `on_change` | `S11` `QUALITY`: **`19.9×` faster** (`95.49 → 4.80 ms`); unchanged GI relight overhead: **`10.7×–30×` faster** (`3.52 → 0.118–0.328 ms`, `0` host syncs) | `4.3×–5.0×` lower moving-sun wall GI flicker (`< 0.25` sRGB); `0` moving-shadow TAA ghost trails |

#### NVIDIA H200 (`sm_90`, Software BVH — Zero RT Cores)

| Workload (stock presets, `gi=off`) | Baseline A (ms) | Wave-3 B (ms) | Speedup | Parity vs Wavefront |
| --- | ---: | ---: | ---: | ---: |
| `robot_opaque` `FAST` (`64w × 256²`) | `2.405` | **`2.410`** | `1.00×` (`0%` reg) | `87.09 dB` (`0.000000` sRGB) |
| `robot_opaque` `BALANCED` (`64w × 256²`, TAA + aniso) | `18.460` | **`9.748`** | **`1.89×` (`-47.2%`)** | `49.76 dB` (`0.000336` sRGB) |
| `robot_opaque` `QUALITY` (`16w × 512²`, TAA + aniso) | `19.221` | **`11.374`** | **`1.69×` (`-40.8%`)** | `50.67 dB` (`0.000321` sRGB) |

#### 8-Core CPU Measured Performance (Warm Cache, Single-World)

| Preset | `512 × 512` | `256 × 256` |
| --- | ---: | ---: |
| Raywarp `FAST` | **50.6 ms (19.8 FPS)** | **17.2 ms (58.2 FPS)** |
| Raywarp `BALANCED` | **394.7 ms (2.5 FPS)** | **112.3 ms (8.9 FPS)** |

## Comparison with other batch renderers

One job on one GPU (an RTX PRO 6000 Blackwell) times raywarp and the batch renderers robot-learning
stacks ship with, on the same machine, warm, in turn. The results JSON is
`benchmarks/results/compare.json`; `python benchmarks/compare_table.py benchmarks/results/compare.json`
prints the tables below, and `uv run --with matplotlib python benchmarks/compare_charts.py
benchmarks/results/compare.json --out DIR` draws the charts.

**In short** (512² images, 512 worlds, one camera per world, RGB):

- **Franka:** raywarp `FAST` renders 12.8k images/s (40.1 ms per frame), default 11.1k: 5.7x and
  5.0x MuJoCo Warp, 2.3x and 2.0x Newton's `SensorCamera`, with global illumination and
  reflections that neither has. Madrona's rasteriser (Genesis) is faster (21.9k images/s) and
  draws direct light with shadow maps only. Against a Mitsuba 3 path-traced reference, raywarp's
  image has a FLIP of 0.086; MuJoCo Warp's, same scene and lights, 0.516.
- **The lab** (a furnished robot lab: PBR materials with base colour, normal and ORM maps, the sun
  through two windows, ceiling fixtures, alpha-tested foliage): `FAST` 6.0k images/s, default 5.0k; 5.3x and 4.4x MuJoCo Warp,
  2.9x and 2.4x Newton. Madrona's rasteriser reaches 7.7k with base-colour textures and direct
  light only. raywarp holds the lab at 512 worlds in 4.2 GB of GPU memory; Madrona needs 16.7-17.3
  GB.
- **Newton + USD** (Unitree G1 from its USD stage): `FAST` 44k images/s, raywarp's drop-in
  `SensorCamera` 38k, Newton's own `SensorCamera` 10.7k (4.1x and 3.6x).
- **First frame:** with warm caches, 3.2-3.5 s from process launch on the franka, 4.8 s on the
  lab, zero kernels compiled. A cold start on the lab (empty caches) took 31.1 s; see the known
  costs below.

![Franka: images per second against worlds, at 512 and 1024 px, every renderer](assets/benchmark/throughput_worlds_franka.webp)

![The lab: images per second against worlds, at 512 and 1024 px](assets/benchmark/throughput_worlds_lab.webp)

![Newton + USD G1: images per second against worlds, raywarp and Newton's SensorCamera](assets/benchmark/throughput_worlds_g1_usd.webp)

![Franka: FLIP against Mitsuba 3 and images per second at 512 px x 512 worlds](assets/benchmark/quality_speed.webp)

![raywarp default beside the Mitsuba 3 reference, franka, 1024 px](assets/benchmark/pair_franka_mitsuba.webp)

![raywarp default beside MuJoCo Warp, the lab, 1024 px, same frame and camera](assets/benchmark/pair_lab_mujoco_warp_shadows.webp)

![The lab: peak GPU memory at 512 px x 512 worlds](assets/benchmark/vram_headline_lab.webp)

![The lab: ms per call against the fraction of active worlds (batch masking)](assets/benchmark/mask_lab.webp)

![The lab: time to first frame, cold and restarted, by phase](assets/benchmark/first_frame_lab.webp)

<!-- compare-table: generated by benchmarks/compare_table.py from benchmarks/results/compare.json -->

Franka (MJCF) (NVIDIA RTX PRO 6000 Blackwell Server Edition), RGB, 1 camera per world, images/s:

| renderer | 512² x 1 | 512² x 16 | 512² x 64 | 512² x 256 | 512² x 512 | 1024² x 1 | 1024² x 64 | 1024² x 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 1.8k | 9.3k | 12k | 13k | 13k | 1.4k | 3.5k | 3.7k |
| Raywarp default | 1.8k | 8.4k | 10k | 11k | 11k | 1.3k | 3.1k | 3.2k |
| Raywarp fast@software | - | - | - | - | 5.4k | - | - | - |
| MuJoCo Warp shadows | 915 | 2.1k | 2.2k | 2.2k | 2.2k | 624 | 804 | 807 |
| Newton SensorCamera shadows | 2.1k | 15k | 10k | 5.1k | 5.7k | 1.4k | 2.2k | 1.4k |
| Madrona (Genesis BatchRenderer) raytracer | 290 | - | 1.5k | - | 1.7k | 124 | 427 | - |
| Madrona (Genesis BatchRenderer) rasterizer | 588 | 6.6k | 16k | 20k | 22k | 570 | 8.3k | 8.9k |
| ManiSkill 3 (SAPIEN) minimal | 3.1k | 6.3k | 6.6k | 6.7k | 6.7k | 2.1k | 3.4k | 3.4k |

Franka (MJCF) (NVIDIA RTX PRO 6000 Blackwell Server Edition) at 512², cameras per world, images/s:

| renderer (512²) | 64 w x 1 cam | 64 w x 2 cam | 64 w x 4 cam | 512 w x 1 cam | 512 w x 2 cam | 512 w x 4 cam |
|---|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 12k | 12k | 13k | 13k | 13k | 13k |
| Raywarp default | 10k | 11k | 11k | 11k | 11k | 12k |
| Raywarp fast@software | - | - | - | 5.4k | - | - |
| MuJoCo Warp shadows | 2.2k | 2.3k | 2.3k | 2.2k | 2.3k | 2.3k |
| Newton SensorCamera shadows | 10k | 8.6k | 12k | 5.7k | 9.5k | 12k |
| Madrona (Genesis BatchRenderer) raytracer | 1.5k | 1.4k | 1.4k | 1.7k | - | - |
| Madrona (Genesis BatchRenderer) rasterizer | 16k | 22k | 25k | 22k | 27k | 29k |
| ManiSkill 3 (SAPIEN) minimal | 6.6k | 6.6k | 6.6k | 6.7k | 6.5k | err |

Franka (MJCF) (NVIDIA RTX PRO 6000 Blackwell Server Edition) at 512² x 512 worlds:

| renderer (512² x 512 x 1 cam) | ms/frame RGB | images/s RGB | ms/frame RGB+depth | VRAM | RAM | kernels / pass | FLIP vs Mitsuba ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 40.1 | 13k | 41.7 | 2.7 GB | 1.7 GB | 40 | 0.086 |
| Raywarp default | 46.2 | 11k | 47.3 | 2.7 GB | 4.7 GB | 40 | 0.086 |
| Raywarp fast@software | 95.0 | 5.4k | - | 2.4 GB | 1.3 GB | - | - |
| MuJoCo Warp shadows | 228.8 | 2.2k | 229.0 | 2.7 GB | 2.3 GB | 4 | 0.516 |
| Newton SensorCamera shadows | 90.5 | 5.7k | 93.4 | 1.4 GB | 1.6 GB | 4 | - |
| Madrona (Genesis BatchRenderer) raytracer | 308.9 | 1.7k | 309.1 | 13.6 GB | 3.0 GB | 16 | - |
| Madrona (Genesis BatchRenderer) rasterizer | 23.4 | 22k | 24.6 | 15.8 GB | 2.5 GB | 11 | - |
| ManiSkill 3 (SAPIEN) minimal | 76.6 | 6.7k | 78.8 | 40.7 GB | 7.2 GB | 1 | - |

Franka (MJCF) (NVIDIA RTX PRO 6000 Blackwell Server Edition), setup of each process's first cell:

| renderer | first cell | launch to first image | imports | scene load | row scene build | renderer setup + first frame | compiled during setup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 512² x 1 | 3.2 s | 0.9 s | 1.6 s | 9 ms | 0.7 s | 0 |
| Raywarp default | 512² x 1 | 3.5 s | 0.9 s | 1.6 s | 10 ms | 0.9 s | 0 |
| Raywarp fast@software | 512² x 512 | 3.7 s | 0.9 s | 1.6 s | 16 ms | 1.1 s | 0 |
| MuJoCo Warp shadows | 512² x 1 | 2.2 s | 0.9 s | 1.1 s | 11 ms | 0.2 s | 0 |
| Newton SensorCamera shadows | 512² x 1 | 5.3 s | 0.9 s | 1.3 s | 2.3 s | 0.7 s | 0 |
| Madrona (Genesis BatchRenderer) raytracer | 512² x 1 | 29.2 s | 0.2 s | 3.6 s | 0 ms | 25.4 s | - |
| Madrona (Genesis BatchRenderer) rasterizer | 512² x 1 | 10.0 s | 0.2 s | 3.6 s | 0 ms | 6.3 s | - |
| ManiSkill 3 (SAPIEN) minimal | 512² x 1 | 13.3 s | 0.2 s | 2.3 s | 0 ms | 10.8 s | - |

Franka (MJCF) (NVIDIA RTX PRO 6000 Blackwell Server Edition), launches per render pass:

| renderer (512² x 64 x 1 cam) | kernels | copies | memsets | driver calls | counted |
|---|---:|---:|---:|---:|---:|
| Raywarp fast | 40 | 3 | 1 | 24 | every kernel (OptiX launches included) |
| Raywarp default | 40 | 3 | 1 | 24 | every kernel (OptiX launches included) |
| Raywarp fast@software | - | - | - | - | every kernel (OptiX launches included) |
| MuJoCo Warp shadows | 4 | 0 | 1 | 16 | every kernel |
| Newton SensorCamera shadows | 4 | 1 | 1 | 18 | every kernel |
| Madrona (Genesis BatchRenderer) raytracer | 16 | 15 | 0 | 62 | every kernel (Madrona and Genesis' Taichi / torch kernels) |
| Madrona (Genesis BatchRenderer) rasterizer | 11 | 12 | 0 | 49 | every kernel (Madrona and Genesis' Taichi / torch kernels) |
| ManiSkill 3 (SAPIEN) minimal | 1 | 0 | 0 | 1 | CUDA work only: SAPIEN's Vulkan draws are not visible to CUPTI |

Franka (MJCF) (NVIDIA RTX PRO 6000 Blackwell Server Edition), materials and lights each renderer used:

| renderer | loaded | base colour maps | normal maps | ORM / roughness maps | what it used |
|---|---:|---:|---:|---:|---:|
| Raywarp fast | franka/bench.xml | 1 | 0 | 0 | every map the MJCF has (base colour, normal, ORM: occlusion / roughness / metalness); the MJCF lights in their units, bulb-radius soft shadows; GI probes |
| Raywarp default | franka/bench.xml | 1 | 0 | 0 | every map the MJCF has (base colour, normal, ORM: occlusion / roughness / metalness); the MJCF lights in their units, bulb-radius soft shadows; GI probes |
| Raywarp fast@software | franka/bench.xml | 1 | 0 | 0 | every map the MJCF has (base colour, normal, ORM: occlusion / roughness / metalness); the MJCF lights in their units, bulb-radius soft shadows; GI probes |
| MuJoCo Warp shadows | franka/bench.xml | 1 | 0 | 0 | base colour maps only (1 materials: MuJoCo Warp reads the rgb role; normal / ORM layers ignored); MJCF lights by their diffuse colour (no physical intensity), hard shadows; no environment map |
| Newton SensorCamera shadows | franka/bench.xml | 1 | 0 | 0 | base colour maps as Newton's importer reads them (material texture= attribute); Newton's default directional light (no MJCF light), hard shadows; no normal / roughness maps, no environment map |
| Madrona (Genesis BatchRenderer) raytracer | - | 1 | 0 | 0 | the robot MJCF; Genesis' plane and boxes; the MJCF's lights through add_light |
| Madrona (Genesis BatchRenderer) rasterizer | - | 1 | 0 | 0 | the robot MJCF; Genesis' plane and boxes; the MJCF's lights through add_light |
| ManiSkill 3 (SAPIEN) minimal | - | 1 | 0 | 0 | ManiSkill's own Panda and ground; the MJCF's boxes and lights rebuilt |

Franka (MJCF) (NVIDIA RTX PRO 6000 Blackwell Server Edition), batch masking (early-stopped episodes):

| renderer (512² x 512 worlds, ms per call) | 100% active | 75% active | 50% active | 25% active | 10% active | masking |
|---|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 40.4 | 29.7 | 20.0 | 10.3 | 4.4 | skips |
| Raywarp default | 46.1 | 33.8 | 22.8 | 11.7 | 5.1 | skips |
| Raywarp fast@software | - | - | - | - | - | not run |
| MuJoCo Warp shadows | 228.8 | 228.8 | 228.8 | 228.8 | 228.8 | none: renders every world |
| Newton SensorCamera shadows | 88.8 | 70.8 | 50.5 | 25.3 | 8.1 | skips |
| Madrona (Genesis BatchRenderer) raytracer | 308.9 | 308.9 | 308.9 | 308.9 | 308.9 | none: render_all_cameras renders every env |
| Madrona (Genesis BatchRenderer) rasterizer | 23.4 | 23.4 | 23.4 | 23.4 | 23.4 | none: render_all_cameras renders every env |
| ManiSkill 3 (SAPIEN) minimal | 76.6 | 76.6 | 76.6 | 76.6 | 76.6 | none: renders every env |

Lab (the robot lab MJCF: PBR maps, sun and fixtures), RGB, 1 camera per world, images/s:

| renderer | 512² x 1 | 512² x 64 | 512² x 512 | 1024² x 1 | 1024² x 64 |
|---|---:|---:|---:|---:|---:|
| Raywarp fast | 1.1k | 6.2k | 6.0k | 794 | 1.8k |
| Raywarp default | 965 | 5.1k | 5.0k | 714 | 1.4k |
| MuJoCo Warp shadows | 920 | 1.1k | 1.1k | 350 | 365 |
| Newton SensorCamera shadows | 1.3k | 2.2k | 2.1k | 557 | 600 |
| Madrona (Genesis BatchRenderer) raytracer | 275 | 1.2k | 1.3k | 116 | 377 |
| Madrona (Genesis BatchRenderer) rasterizer | 483 | 6.7k | 7.7k | 468 | 4.6k |
| ManiSkill 3 (SAPIEN) minimal | err | err | err | err | err |

Lab (the robot lab MJCF: PBR maps, sun and fixtures) at 512², cameras per world, images/s:

| renderer (512²) | 64 w x 1 cam | 64 w x 2 cam | 64 w x 4 cam | 512 w x 1 cam | 512 w x 2 cam | 512 w x 4 cam |
|---|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 6.2k | 6.3k | 6.4k | 6.0k | - | - |
| Raywarp default | 5.1k | 5.0k | 4.9k | 5.0k | - | - |
| MuJoCo Warp shadows | 1.1k | 1.1k | 1.1k | 1.1k | - | - |
| Newton SensorCamera shadows | 2.2k | 2.2k | 2.1k | 2.1k | - | - |
| Madrona (Genesis BatchRenderer) raytracer | 1.2k | 1.2k | 1.2k | 1.3k | - | - |
| Madrona (Genesis BatchRenderer) rasterizer | 6.7k | 9.4k | 10k | 7.7k | - | - |
| ManiSkill 3 (SAPIEN) minimal | err | err | err | err | - | - |

Lab (the robot lab MJCF: PBR maps, sun and fixtures) at 512² x 512 worlds:

| renderer (512² x 512 x 1 cam) | ms/frame RGB | images/s RGB | ms/frame RGB+depth | VRAM | RAM | kernels / pass | FLIP vs Mitsuba ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 85.4 | 6.0k | 87.8 | 4.2 GB | 4.7 GB | 40 | - |
| Raywarp default | 102.1 | 5.0k | 104.2 | 4.2 GB | 4.8 GB | 40 | - |
| MuJoCo Warp shadows | 450.9 | 1.1k | 450.7 | 6.6 GB | 5.5 GB | 4 | - |
| Newton SensorCamera shadows | 245.1 | 2.1k | 244.7 | 2.3 GB | 4.4 GB | 4 | - |
| Madrona (Genesis BatchRenderer) raytracer | 400.0 | 1.3k | 404.9 | 17.3 GB | 12.5 GB | 16 | - |
| Madrona (Genesis BatchRenderer) rasterizer | 66.8 | 7.7k | 67.8 | 16.7 GB | 9.4 GB | 11 | - |
| ManiSkill 3 (SAPIEN) minimal | err | err | err | err | err | skip | - |

Lab (the robot lab MJCF: PBR maps, sun and fixtures), setup of each process's first cell:

| renderer | first cell | launch to first image | imports | scene load | row scene build | renderer setup + first frame | compiled during setup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 512² x 1 | 4.8 s | 0.9 s | 2.9 s | 27 ms | 0.9 s | 0 |
| Raywarp default | 512² x 1 | 4.8 s | 0.9 s | 2.9 s | 27 ms | 1.0 s | 0 |
| MuJoCo Warp shadows | 512² x 1 | 4.2 s | 0.9 s | 2.3 s | 28 ms | 1.0 s | 0 |
| Newton SensorCamera shadows | 512² x 1 | 11.8 s | 0.9 s | 2.5 s | 6.2 s | 2.2 s | 0 |
| Madrona (Genesis BatchRenderer) raytracer | 512² x 1 | 97.9 s | 0.2 s | 3.6 s | 0 ms | 94.1 s | - |
| Madrona (Genesis BatchRenderer) rasterizer | 512² x 1 | 16.1 s | 0.2 s | 3.6 s | 0 ms | 12.4 s | - |
| ManiSkill 3 (SAPIEN) minimal | - | - | - | - | - | - | - |

Lab (the robot lab MJCF: PBR maps, sun and fixtures), launches per render pass:

| renderer (512² x 64 x 1 cam) | kernels | copies | memsets | driver calls | counted |
|---|---:|---:|---:|---:|---:|
| Raywarp fast | 40 | 3 | 1 | 33 | every kernel (OptiX launches included) |
| Raywarp default | 40 | 3 | 1 | 32 | every kernel (OptiX launches included) |
| MuJoCo Warp shadows | 4 | 0 | 1 | 16 | every kernel |
| Newton SensorCamera shadows | 4 | 1 | 1 | 18 | every kernel |
| Madrona (Genesis BatchRenderer) raytracer | 16 | 15 | 0 | 62 | every kernel (Madrona and Genesis' Taichi / torch kernels) |
| Madrona (Genesis BatchRenderer) rasterizer | 11 | 12 | 0 | 49 | every kernel (Madrona and Genesis' Taichi / torch kernels) |
| ManiSkill 3 (SAPIEN) minimal | skip | skip | skip | skip | n/a: no ok row |

Lab (the robot lab MJCF: PBR maps, sun and fixtures), materials and lights each renderer used:

| renderer | loaded | base colour maps | normal maps | ORM / roughness maps | what it used |
|---|---:|---:|---:|---:|---:|
| Raywarp fast | lab/scene.xml | 74 | 81 | 82 | every map the MJCF has (base colour, normal, ORM: occlusion / roughness / metalness); the MJCF lights in their units, bulb-radius soft shadows; the sky's environment map; GI probes |
| Raywarp default | lab/scene.xml | 74 | 81 | 82 | every map the MJCF has (base colour, normal, ORM: occlusion / roughness / metalness); the MJCF lights in their units, bulb-radius soft shadows; the sky's environment map; GI probes |
| MuJoCo Warp shadows | lab/scene.xml | 74 | 0 | 0 | base colour maps only (74 materials: MuJoCo Warp reads the rgb role; normal / ORM layers ignored); MJCF lights by their diffuse colour (no physical intensity), hard shadows; no environment map |
| Newton SensorCamera shadows | lab/scene_basecolor.xml | 74 | 0 | 0 | base colour maps as Newton's importer reads them (material texture= attribute); Newton's default directional light (no MJCF light), hard shadows; no normal / roughness maps, no environment map |
| Madrona (Genesis BatchRenderer) raytracer | - | 173 | 0 | 0 | the rgb-role texture Genesis keeps per material (as diffuse_texture; whether Madrona samples it shows in the image); no normal / roughness maps; the MJCF's lights through add_light; no environment map |
| Madrona (Genesis BatchRenderer) rasterizer | - | 173 | 0 | 0 | the rgb-role texture Genesis keeps per material (as diffuse_texture; whether Madrona samples it shows in the image); no normal / roughness maps; the MJCF's lights through add_light; no environment map |
| ManiSkill 3 (SAPIEN) minimal | - | - | - | - | - |

Lab (the robot lab MJCF: PBR maps, sun and fixtures), batch masking (early-stopped episodes):

| renderer (512² x 512 worlds, ms per call) | 100% active | 75% active | 50% active | 25% active | 10% active | masking |
|---|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 83.8 | 62.7 | 42.1 | 21.3 | 9.2 | skips |
| Raywarp default | 100.2 | 75.4 | 49.8 | 25.1 | 10.7 | skips |
| MuJoCo Warp shadows | 450.9 | 450.9 | 450.9 | 450.9 | 450.9 | none: renders every world |
| Newton SensorCamera shadows | 244.6 | 186.1 | 131.0 | 67.6 | 26.1 | skips |
| Madrona (Genesis BatchRenderer) raytracer | 400.0 | 400.0 | 400.0 | 400.0 | 400.0 | none: render_all_cameras renders every env |
| Madrona (Genesis BatchRenderer) rasterizer | 66.8 | 66.8 | 66.8 | 66.8 | 66.8 | none: render_all_cameras renders every env |
| ManiSkill 3 (SAPIEN) minimal | err | err | err | err | err | none: renders every env |

Lab (the robot lab MJCF: PBR maps, sun and fixtures), time to first frame (fresh processes):

| renderer | run | total | imports | scene | accel+upload | kernels | first render | other | merged in one call (not separable) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raywarp default | cold | 31.1 s | 1.7 s | 4.0 s | 85 ms | 1.3 s | 23.5 s | 0.5 s | MJCF parse (MuJoCo compiler): XML, meshes and texture decode in one call; raywarp scene: conversion, texture processing (mips, packing) and upload; Renderer(): tables, settings resolution, kernel load start |
| Raywarp default | restart | 5.0 s | 1.8 s | 1.6 s | 93 ms | 0.5 s | 0.5 s | 0.4 s | MJCF parse (MuJoCo compiler): XML, meshes and texture decode in one call; raywarp scene: conversion, texture processing (mips, packing) and upload; Renderer(): tables, settings resolution, kernel load start |
| MuJoCo Warp shadows | cold | 8.4 s | 1.6 s | 1.0 s | 1.8 s | 3.4 s | 0.1 s | 0.4 s | MJCF parse (MuJoCo compiler): XML, meshes and texture decode in one call; create_render_context: BVH build and texture upload |
| MuJoCo Warp shadows | restart | 4.0 s | 1.6 s | 1.1 s | 0.8 s | 0 ms | 0.1 s | 0.4 s | MJCF parse (MuJoCo compiler): XML, meshes and texture decode in one call; create_render_context: BVH build and texture upload |
| Newton SensorCamera shadows | cold | 17.5 s | 2.2 s | 7.3 s | 2.8 s | 4.1 s | 0.6 s | 0.5 s | MJCF parse (MuJoCo compiler): XML, meshes and texture decode in one call; add_mjcf + replicate: MJCF parse, mesh and texture load; finalize: upload and the shapes' BVH build; SensorCamera(): the sensor's tables and texture upload |
| Newton SensorCamera shadows | restart | 11.8 s | 2.1 s | 7.3 s | 1.8 s | 0 ms | 97 ms | 0.5 s | MJCF parse (MuJoCo compiler): XML, meshes and texture decode in one call; add_mjcf + replicate: MJCF parse, mesh and texture load; finalize: upload and the shapes' BVH build; SensorCamera(): the sensor's tables and texture upload |
| Madrona (Genesis BatchRenderer) rasterizer | cold | 126.9 s | 4.3 s | 4.1 s | 0 ms | 116.1 s | 15 ms | 2.4 s | gs.init: Taichi / Quadrants runtime init; add_entity: MJCF parse (MuJoCo compiler), meshes and textures; scene.build: Taichi kernel compile, Madrona init and compile, BVH build, upload: one call |
| Madrona (Genesis BatchRenderer) rasterizer | restart | 16.5 s | 3.8 s | 4.2 s | 0 ms | 6.0 s | 15 ms | 2.4 s | gs.init: Taichi / Quadrants runtime init; add_entity: MJCF parse (MuJoCo compiler), meshes and textures; scene.build: Taichi kernel compile, Madrona init and compile, BVH build, upload: one call |
| Madrona (Genesis BatchRenderer) raytracer | cold | 238.0 s | 4.3 s | 14.0 s | 0 ms | 216.9 s | 57 ms | 2.7 s | gs.init: Taichi / Quadrants runtime init; add_entity: MJCF parse (MuJoCo compiler), meshes and textures; scene.build: Taichi kernel compile, Madrona init and compile, BVH build, upload: one call |
| Madrona (Genesis BatchRenderer) raytracer | restart | 92.9 s | 3.7 s | 4.1 s | 0 ms | 82.7 s | 57 ms | 2.4 s | gs.init: Taichi / Quadrants runtime init; add_entity: MJCF parse (MuJoCo compiler), meshes and textures; scene.build: Taichi kernel compile, Madrona init and compile, BVH build, upload: one call |
| ManiSkill 3 (SAPIEN) minimal | cold | err | - | - | - | - | - | - | IndexError: list index out of range |
| ManiSkill 3 (SAPIEN) minimal | restart | err | - | - | - | - | - | - | IndexError: list index out of range |

Newton + USD (Unitree G1 from its USD stage, replicated), RGB, 1 camera per world, images/s:

| renderer | 512² x 1 | 512² x 16 | 512² x 64 | 512² x 256 | 512² x 512 | 1024² x 1 | 1024² x 64 | 1024² x 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 4.3k | 27k | 36k | 43k | 44k | 3.5k | 12k | 12k |
| Raywarp default | 4.2k | 23k | 29k | 33k | 34k | 3.2k | 9.0k | 9.4k |
| Raywarp sensor-api | 1.8k | 24k | 34k | 37k | 38k | 1.8k | 9.9k | 11k |
| Newton SensorCamera shadows | 1.8k | 10k | 11k | 11k | 11k | 1.6k | 2.9k | 2.7k |

Newton + USD (Unitree G1 from its USD stage, replicated) at 512², cameras per world, images/s:

| renderer (512²) | 64 w x 1 cam | 64 w x 2 cam | 64 w x 4 cam | 512 w x 1 cam | 512 w x 2 cam | 512 w x 4 cam |
|---|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 36k | 40k | 42k | 44k | 44k | 44k |
| Raywarp default | 29k | 31k | 33k | 34k | 35k | 35k |
| Raywarp sensor-api | 34k | 36k | 37k | 38k | 40k | 41k |
| Newton SensorCamera shadows | 11k | 11k | 10k | 11k | 11k | 10k |

Newton + USD (Unitree G1 from its USD stage, replicated) at 512² x 512 worlds:

| renderer (512² x 512 x 1 cam) | ms/frame RGB | images/s RGB | ms/frame RGB+depth | VRAM | RAM | kernels / pass | FLIP vs Mitsuba ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 11.6 | 44k | 11.9 | 3.4 GB | 2.8 GB | 21 | - |
| Raywarp default | 14.9 | 34k | 15.4 | 3.4 GB | 2.9 GB | 21 | - |
| Raywarp sensor-api | 13.4 | 38k | 13.8 | 2.7 GB | 2.7 GB | 29 | - |
| Newton SensorCamera shadows | 47.6 | 11k | 48.3 | 2.0 GB | 2.5 GB | 5 | - |

Newton + USD (Unitree G1 from its USD stage, replicated), setup of each process's first cell:

| renderer | first cell | launch to first image | imports | scene load | row scene build | renderer setup + first frame | compiled during setup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 512² x 1 | 8.9 s | 0.9 s | 1 ms | 5.5 s | 2.4 s | 0 |
| Raywarp default | 512² x 1 | 9.1 s | 0.9 s | 1 ms | 5.5 s | 2.7 s | 0 |
| Raywarp sensor-api | 512² x 1 | 8.9 s | 0.9 s | 1 ms | 5.5 s | 2.5 s | 0 |
| Newton SensorCamera shadows | 512² x 1 | 8.1 s | 0.9 s | 1 ms | 5.5 s | 1.6 s | 0 |

Newton + USD (Unitree G1 from its USD stage, replicated), launches per render pass:

| renderer (512² x 64 x 1 cam) | kernels | copies | memsets | driver calls | counted |
|---|---:|---:|---:|---:|---:|
| Raywarp fast | 21 | 3 | 1 | 46 | every kernel (OptiX launches included) |
| Raywarp default | 21 | 3 | 1 | 46 | every kernel (OptiX launches included) |
| Raywarp sensor-api | 29 | 5 | 3 | 66 | every kernel (OptiX launches included) |
| Newton SensorCamera shadows | 5 | 2 | 1 | 21 | every kernel |

Raywarp, showcase, RGB, images/s:

| renderer | 512² x 1 | 512² x 16 | 512² x 64 | 512² x 256 | 512² x 512 | 1024² x 1 | 1024² x 64 | 1024² x 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 3.2k | 8.2k | 8.7k | 9.1k | 9.4k | 1.6k | 2.4k | 2.4k |
| Raywarp default | 2.2k | 5.8k | 6.1k | 6.3k | 6.4k | 1.2k | 1.7k | 1.7k |

Raywarp, showcase at 512², cameras per world, images/s:

| renderer (512²) | 64 w x 1 cam | 64 w x 2 cam | 64 w x 4 cam | 512 w x 1 cam | 512 w x 2 cam | 512 w x 4 cam |
|---|---:|---:|---:|---:|---:|---:|
| Raywarp fast | 8.7k | 9.0k | 9.3k | 9.4k | 9.4k | 9.4k |
| Raywarp default | 6.1k | 6.2k | 6.3k | 6.4k | 6.1k | 6.2k |

What each renderer cached between its cold start and its restart:

| renderer | cache size | largest entries |
|---|---:|---:|
| Raywarp default | 1049 MB | .cache/raywarp/textures 781 MB, .cache/raywarp/kernels 91 MB, .cache/warp/1.18.0 89 MB, .cache/raywarp/bakes 77 MB |
| MuJoCo Warp shadows | 179 MB | .cache/warp/1.18.0 90 MB, .cache/raywarp/kernels 89 MB, .nv/ComputeCache/51 0 MB, .nv/ComputeCache/52 0 MB |
| Newton SensorCamera shadows | 4 MB | .cache/warp/1.18.0 2 MB, .nv/ComputeCache/58 0 MB, .nv/ComputeCache/71 0 MB, .nv/ComputeCache/6c 0 MB |
| Madrona (Genesis BatchRenderer) raytracer | 108 MB | .cache/quadrants/qdcache 27 MB, .nv/ComputeCache/07 13 MB, .nv/ComputeCache/80 7 MB, .nv/ComputeCache/01 7 MB |
| Madrona (Genesis BatchRenderer) rasterizer | 105 MB | .cache/quadrants/qdcache 27 MB, .nv/ComputeCache/07 13 MB, .nv/ComputeCache/80 7 MB, .nv/ComputeCache/01 7 MB |

Video encoder (raywarp.video vs the naive host copy + ffmpeg loop):

| views (encoded frame) | path | render fps | encode fps | render + encode fps | render blocked |
|---|---:|---:|---:|---:|---:|
| 1920x1080 x 1 (1920x1080) | naive | 978 | 136 | 129 | - |
| 1920x1080 x 1 (1920x1080) | x264 | 978 | 161 | 163 | 0.3 s |
| 1920x1080 x 1 (1920x1080) | nvenc | 978 | 227 | 230 | 0.1 s |
| 512x512 x 16 (2048x2048) | naive | 508 | 76 | 65 | - |
| 512x512 x 16 (2048x2048) | x264 | 508 | 109 | 111 | 0.5 s |
| 512x512 x 16 (2048x2048) | nvenc | 508 | 164 | 161 | 0.3 s |
| 512x512 x 64 (4096x4096) | naive | 136 | 6.5 | 6.2 | - |
| 512x512 x 64 (4096x4096) | x264 | 136 | 36 | 38 | 1.6 s |
| 512x512 x 64 (4096x4096) | nvenc | 136 | 59 | 46 | 1.6 s |

Notes on this comparison run (2026-11-19, Raywarp 0.4.0 baseline on `sm_120` with driver 620.70.06, warm local caches, zero compiles in any timed window):

- ManiSkill's `minimal` pack fails to load the lab ("IndexError: list index out of range" before
  the first frame) and to create 512 worlds x 4 cameras on the franka ("Unable to create GPU
  parallelized camera group"); those cells say "err". Its `default` pack, which failed at every size
  in the previous run, was not run.
- FLIP is measured against Mitsuba 3 path tracing the same franka MJCF with raywarp's BRDF and
  lights (1024 px, 1 world, 1024 samples per pixel), for the renderers that draw that MJCF under
  the same lights. The previous run's FLIP (0.386 / 0.661) was taken against another reference
  render (512 px); the numbers are not comparable across the two runs.
- `fast@software` is raywarp's software BVH path (no RT cores), timed at 512² x 512 worlds only.
- Blank cells ("-"): not part of the matrix (the lab's 512 worlds x 2 / 4 cameras and 1024² x 512
  worlds; Madrona's ray tracer at 16, 256 and 1024² x 512 worlds, its slowest cells).
<!-- /compare-table -->

### Known costs in this release

- **The lab's foliage is alpha-tested.** The hedges and the potted plant are now cut-outs, as
  their glTF materials ask (they were blended before, which was wrong). Every ray that hits a leaf
  runs an any-hit test, and the lab's `FAST` frame costs about 19 % more than in the previous
  release. The image is the correct one; the cost is the price of the cut-outs.
- **Newton + USD at small batches.** Static scenery that every world holds alike is now shared
  between the worlds, so the GI probes see the room (before, at more than one world, the probes saw
  an empty scene and GI had no effect). A ray then traverses two instance groups (its world's, then
  the shared one), which adds 11-22 % to the frame at 1-64 worlds: the G1 `FAST` at 512² x 64
  worlds renders 36k images/s against 44k in the previous release, at 1 world 4.3k against 4.9k. At 512 worlds sharing is as fast or faster (44k
  against 42k).
- **Cold vs warm startup.** On a fresh machine with empty caches, Raywarp compiles its fixed pure-Python Warp / OptiX split-PTX modules once (or ahead of time via `raywarp warmup`) and stores them in `~/.cache/raywarp/ptx/`, `~/.cache/raywarp/optix/`, and `~/.cache/warp`. All subsequent processes load directly from local disk caches with **0 compiles** in the timed window.

### What is measured

- **Matrix.** Scenes: `franka` (MJCF); `lab`, the release video's robot lab packed as one MJCF
  every renderer loads (Menagerie's Panda on a table in a furnished lab, Poly Haven CC0 models and
  PBR textures: base colour, normal and ORM maps, the sun through two windows and two ceiling
  fixtures in physical units, the sky's environment map for raywarp; the Panda's light-less `top`
  light left out, so every renderer gets the same lights); `g1_usd`, Newton with USD: Newton's
  Unitree G1 loaded from its USD stage (`ModelBuilder.add_usd`, 29 dof + hands, visual meshes) with
  three props, `replicate`d to N worlds on a ground plane, joint angles varied per world, the state
  stepped by Newton's MuJoCo solver (`SolverMuJoCo`) before timing, one third-person camera per
  world and Newton's default light direction for every renderer; `showcase` (raywarp's scene file:
  no other renderer here loads it, so it is a raywarp-only row). The benchmark scenes are those of
  `.rayw` format 15 and USD converter 17 (`benchmarks/v15-c17/`). Square images of 512 px (1, 16,
  64, 256 and 512 worlds) and 1024 px (1, 64 and 512 worlds); at 512 px also 64 and 512 worlds x 2
  and 4 cameras per world; outputs RGB, and RGB + depth.
- **One call** renders every world's cameras from a fixed simulator state; each renderer does its
  full per-frame work in that call (raywarp and MuJoCo Warp refit their BVH, Newton refits its
  shapes, ManiSkill updates its render bodies and reads its textures back as tensors, Genesis
  updates its poses). Physics stepping is outside every timed window.
- **Timing.** 2 warm-up calls, then the median of 3 intervals of about 0.6 s with a device
  synchronize at each end. images/s = worlds x cameras x 1000 / (ms per call).
- **Warm.** Every renderer runs once untimed before its rows so kernel and shader caches are populated. Raywarp's rows record **0** kernels compiled inside the timed window.
- **Setup of the first cell:** the process's first renderer, from the process's launch to its
  first image (warm disk caches), split into imports, the scene load, the row's own scene build
  (simulator data, replicated model) and the renderer's setup to its first image.
- **Time to first frame:** fresh processes on the lab, cold (an empty cache root) and then
  restarted (the same root), by phase, with what each renderer cached in between.
- **GPU memory (VRAM):** device-wide memory in use (NVML) at the row's peak minus the idle device:
  CUDA / Vulkan context, scene, renderer and outputs. **RAM:** the process's peak resident set.
- **Launches per pass:** CUPTI activity records of 3 render calls / 3: kernels (CUDA-graph nodes and
  OptiX launches included), copies, memsets, host driver calls.
- **Batch masking:** ms per call with a fraction of the worlds active (early-stopped episodes):
  raywarp `render(active=ids)`, Newton the active worlds' views; the others render every world.
- **Quality:** Mitsuba 3 path-traces the franka scene at 1024 px (1024 spp, 6 bounces, raywarp's
  BRDF, lights and exposure: the same inputs), shown through the same display transform; the table
  gives the mean FLIP of each 1024 px image against it (lower is closer). Only renderers that render
  the same MJCF under the same lights get a FLIP in the table; the others rebuild or relight the
  scene, so their difference would not be the renderer's (the chart shows them hollow).
- **Versions.** raywarp 0.4.0, Warp 1.18.0, MuJoCo and MuJoCo Warp 3.17.0, Newton 1.8.0, Genesis
  1.4.6 with gs-madrona 0.0.10, ManiSkill 3.0.1 with SAPIEN 3.0.3, Mitsuba 3.9.1; NVIDIA driver
  620.70.06 (CUDA 13.5). The harness is `internal/benchmarks/release_compare/` (`job.sh`), run as an
  isolated job; ManiSkill and Genesis run as an unprivileged user in their own environments.

### What each renderer computes

The numbers are only comparable with this in mind: a rasteriser with shadow maps and a ray tracer
with GI do different amounts of work per pixel.

| Renderer | Kind | Lighting and shadows | GI, reflections | AA | Scene in this benchmark |
|---|---|---|---|---|---|
| Raywarp default | ray tracer, OptiX on RT cores | OpenPBR materials with every map the MJCF has; the MJCF lights in their units; area lights through LTC; ray-traced shadows, bulb-radius soft, up to 4 casters per pixel; the lab's sky as an environment map | diffuse GI from irradiance probes (baked on the first frame, relit when lights change); mirror and glossy reflection rays | none (1 spp) | the scene files as published |
| Raywarp FAST (`rw.FAST`) | same | as default, area lights point-form, 2 shadow casters per pixel, no translucent shadows | GI probes; no reflection rays | none | same |
| Raywarp `fast@software` | ray tracer, Warp BVH on CUDA cores (the A100 / H100 path) | as FAST | as FAST | none | franka, 512² x 512 worlds |
| MuJoCo Warp `shadows` | ray tracer, Warp BVH on CUDA cores | MuJoCo's Phong-style lighting of the MJCF lights (diffuse colour, no physical intensity), headlight ambient, base colour maps only; ray-traced hard shadows | none | none (`samples_per_pixel` 1) | the same franka and lab MJCF |
| Raywarp `sensor-api` (g1_usd) | as default, OptiX | raywarp's drop-in for Newton's `SensorCamera` (`from raywarp.integrations.newton.sensor import SensorCamera`): Newton's calls and default light | as default | none | the Newton model |
| Newton `SensorCamera` | ray tracer, Warp BVH on CUDA cores | Lambert; Newton's default directional light (it reads no MJCF light); ray-traced hard shadows; base colour maps | none | none | the same franka MJCF (`add_mjcf`); the lab's base-colour variant; the Newton USD model |
| ManiSkill 3 / SAPIEN `minimal` | rasteriser (Vulkan), batched GPU render system | SAPIEN's `minimal` shader pack (ManiSkill's camera default); shadow maps | none | none | rebuilt with ManiSkill's API: its own Panda, its ground, the MJCF's boxes, lights and camera; the lab through its MJCF loader (failed) |
| Madrona (Genesis `BatchRenderer`) `raytracer`, `rasterizer` | Madrona's ray tracer or rasteriser, CUDA | the MJCF's lights added with `scene.add_light`, their shadows; the base colour texture Genesis keeps per material | none | none | the same robot MJCF with Genesis' plane and boxes; the lab MJCF |

Not in the table:

- **madrona-mjx** (MJX's Madrona renderer): no wheel; its source build needs CUDA <= 12.5 and
  jax < 0.6, which have no sm_120 (Blackwell) target. Madrona appears through Genesis'
  `gs-madrona` wheel instead.
- **Isaac Lab tiled camera**: needs Isaac Sim (`isaacsim` on PyPI: a ~15 GB install, the NVIDIA
  Omniverse EULA to accept, Kit's RTX shader compilation on first start), beyond one batch job.
- **Mitsuba 3** is the quality reference, not timed: it is an offline path tracer.
- **On the Newton + USD model**, the renderers a Newton user has are Newton's `SensorCamera`
  (batched) and raywarp. Newton's GL viewer renders one view (no batch); its RTX viewer goes
  through Omniverse RTX, as does Isaac Lab; MuJoCo Warp, ManiSkill and Genesis do not load a Newton
  model or a USD physics stage.

### Clips

For the side-by-side montage, each renderer mode also renders a 1280 x 720, 30 fps clip of one
world of the lab (232 frames): every renderer plays the same scripted pick-and-place. The job encodes them (H.264) beside a still of their first frame;
`compare.json`'s `clips` lists them with the renderer, mode, the render time of a clip frame and
the mode's images/s at 512 px x 512 worlds. ManiSkill has no lab clip (it fails to load the lab).

raywarp is the only renderer here with global illumination and reflections; the others render
direct light only. RGB + depth rows request both outputs from each renderer in the same call.

## See also

- [Performance and kernels](performance.md): split-PTX architecture, `raywarp warmup`, and profiling
- [Performance: measuring](performance.md#measuring-and-profiling-rendererprofile): timing your own scene
- [Install: supported GPUs](install.md#supported-gpus): supported architectures, OptiX, and Software BVH
