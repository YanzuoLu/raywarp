# Raywarp

Batched, physically based ray tracing in pure-Python NVIDIA Warp: thousands of simulated worlds per launch on one GPU, with zero steady-state recompiles across scenes, settings, and outputs.

<!-- SHOWCASE: docs/assets/readme/hero.webp, see docs/assets/SHOTS.md -->
[![Raywarp: photorealistic sunlit Franka atelier, multi-robot interior, 64-world domain randomisation, and OpenPBR glass](docs/assets/readme/hero.webp)](docs/assets/gallery/hero_showcase_reel.mp4)

<p align="center">
  <a href="docs/assets/gallery/hero_showcase_reel.mp4"><strong>Watch the 1080p Studio Showcase Reel (MP4)</strong></a> ·
  <a href="docs/gallery.md">Demo Gallery &amp; Action Reels</a> ·
  <a href="docs/benchmark.md">6-GPU Benchmarks</a> ·
  <a href="docs/quickstart.md">Quickstart</a>
</p>

## Performance

Verified across **6 NVIDIA GPU architectures** (`sm_75` Turing → `sm_120` Blackwell) and CPU, warm local caches, **0 steady-state recompiles**, **0 host syncs**, **`0 B .local` / `0 call.uni`** across all 9 OptiX PTX modules ([full 6-GPU & cross-renderer tables in docs/benchmark.md](docs/benchmark.md)):

| Hardware & Backend | Workload | **Raywarp `FAST`** | Raywarp `BALANCED` | Highlights |
| --- | --- | ---: | ---: | --- |
| **RTX PRO 6000** (`sm_120`, OptiX) | 512² × 512w RL batch | **51.6k img/s** (9.91 ms) | 11.2k img/s (64w, TAA-16) | **10.43 GPix/s** @ 1024²×128w; 0.88 GB VRAM |
| **RTX PRO 6000** (`sm_120`, OptiX) | Franka MJCF (512² × 512w) | **15.9k img/s** (32.2 ms) | **12.4k img/s** (+ Neural TSR 0.5×) | `+4.95%` arch-tuned; `2.0×` `gs-madrona` rasterizer |
| **RTX PRO 6000** (`sm_120`, OptiX) | Sponza / Apartment / Glass 1080p | **1,290 FPS** (0.78 ms) | **355 FPS** Sponza / **219 FPS** Glass | **1,627 FPS** Apartment w/ Neural TSR 0.5×; cold first frame **~10 s** with the kernel store |
| **NVIDIA L4** (`sm_89`, OptiX, 72 W) | Franka 128²×512w / Sponza 1080p | **22.0k img/s** / **230 FPS** | **153.5 FPS** Sponza (`+13.4%`) | `+19.1%` arch-tuned `512²×512w`; faster than 700 W H200 SW-BVH at 1080p |
| **NVIDIA H200** (`sm_90`, SW-BVH) | 512² × 512w RL batch (no RT cores) | **12.4k img/s** (41.3 ms) | **7.49k img/s** (64w, 8.54 ms) | **3.25 GPix/s**; `+26.1%` full-L1 `block_dim=256`; `<=3` uber-variants |
| **NVIDIA A100** (`sm_80`, SW-BVH) | Franka 128²×512w / 512²×512w | **12.2k** / **1.19k img/s** | **10.5k** / **980 img/s** | `+16.4%` full-L1 `block_dim=256`; beats L4 on heavy 512w `BAL`/`QUAL` |
| **8-Core CPU** / **GPU LiDAR** | CPU 256² (512²) / `LidarSensor` | **58.2 FPS** (19.8 FPS) | **1.38–1.53 B rays/s** (LiDAR) | **63.3 dB** CPU/GPU parity; Ouster/Velodyne/Hesai/Livox presets |

## How it works

<p align="center"><img src="docs/img/pipeline.svg" alt="Raywarp Scene Ingestion, Adaptive Zero-Recompile Dispatch, Pre-TAA Contact AO, Neural TSR / TAA-16, and Zero-Copy Outputs" width="100%"></p>

- **100% Pure-Python Warp Split-PTX JIT & 6-GPU Arch Tuning:** compiles fixed OptiX (`fast_pbr` + lazy `thin_fast_alpha`, `K030` 2-launch opaque-first `rich_glass` at **`1.47–2.08×`**, `rich_{refl,spp}`, `thin_wavefront`) and Software BVH (`sw_fast_pbr_*`, collapsed $2^{15} \to \le 3$ uber-variants) into AST-scoped disk caches (`~/.cache/raywarp`, `~/.cache/warp`). A fresh machine's first frame takes **~10 s** (living room, RTX PRO 6000): prebuilt PTX and Warp binaries download from the kernel store and only the OptiX modules compile; without the store it takes ~260 s (NVRTC of the rich glass PTX); all 9 OptiX PTX modules verify **`0 B .local` / `0 vprintf` / `0 call.uni`**; multi-chunk dispatch scales past **`>16.7M` threads** (`512² × 128w` at `5,071 img/s`); pinned D2H staging hits **`56.4 GB/s`** (`30.8×`).
- **Three Presets + Opt-In Pure-Warp Neural TSR:** `RenderSettings.fast()` (max RL throughput), `RenderSettings.balanced()` (OpenPBR 1.1.1 + LTC area lights + 1-ray `penumbra` soft shadows + Pre-TAA Contact AO + compacted 2-pass glossy reflections + fused **TAA-16** & `HDR_SQRT16` + **SVOPP GI & HW-3D AO** + zero-sync GPU `LightBVH.refit`), and `RenderSettings.quality()` (**AgX Punchy** + 2-ray `penumbra` + sun-shadowed reflections + **`K007` fused HDR bloom**), plus opt-in pure-Warp **Neural TSR** (`aa.scale=0.5`, `aa.tsr="neural"`, **`2,384 B`** FP16, zero PyTorch/ONNX dependency).
- **End-to-End CUDA Graph Capture (`physics + render + policy`):** `r.capture(step, sim, after=policy_step)` fuses simulator physics, batched rendering, and zero-copy PyTorch/Warp policy writeback into a single graph replay with **0 host syncs** — monolithic on Software BVH and automatically segmented around `optixLaunch` on OptiX ([CUDA graph guide](docs/robotics.md#step-and-render-in-one-cuda-graph)).
- **Direct Scene & Simulator Ecosystem:** native adapters for **Newton + USD**, **MuJoCo Warp** (plus `mujoco.from_usd`), **mjlab**, **Isaac Lab & NVIDIA RoboLab**, **AirSim**, **OpenFlyV2**, and **CPU MuJoCo / `robosuite` / `dm_control`**, plus direct stdlib **glTF 2.0 / GLB** (Pillow only), direct **MaterialX** & **MDL** readers, batched liquid meshing, and 18 perception/material AOVs + point clouds + 2D/3D boxes ([quickstart](docs/quickstart.md), [scenes](docs/scenes.md)).

## Install & Quickstart

```bash
pip install "raywarp[newton,usd]"    # or [mujoco], [gltf], [all]
raywarp warmup                       # optional: compile & cache inline fast kernels once (--rich for refl/glass/spp)
```

**MuJoCo Warp, 64 worlds in one launch:**

```python
import mujoco
import mujoco_warp as mjw

import raywarp as rw
import raywarp.integrations.mujoco

mjm = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
  <light pos="0 0 2" dir="0 0 -1"/><geom type="plane" size="2 2 0.1"/>
  <body pos="0 0 0.3"><freejoint/><geom type="sphere" size="0.2" rgba="0.8 0.3 0.2 1"/></body>
  <camera name="front" pos="0 -2 1" xyaxes="1 0 0 0 0.45 0.9"/>
</worldbody></mujoco>""")  # or MjModel.from_xml_path("robot.xml")
m, d = mjw.put_model(mjm), mjw.make_data(mjm, nworld=64)
r = rw.Renderer(rw.integrations.mujoco.scene(mjm, m), nworld=64, cameras=["front"], resolution=(512, 512), settings=rw.RenderSettings.fast())
mjw.step(m, d)
rgb = r.render(d).rgb  # (64, 1, 512, 512) RGBA on GPU; zero-copy .torch() / wp.to_torch()
```

**Newton + USD, 16 worlds:**

```python
import newton
import newton.examples
import warp as wp

import raywarp as rw
import raywarp.integrations.newton

robot = newton.ModelBuilder()
robot.add_usd(newton.examples.get_asset("ant.usda"))
builder = newton.ModelBuilder()
builder.add_ground_plane()
builder.replicate(robot, 16)
model = builder.finalize()
scene = rw.integrations.newton.scene(model, lighting=rw.Lighting.studio())
r = rw.Renderer(scene, nworld=16, cameras=[rw.CameraSpec(fovy=60)], resolution=(512, 512), settings=rw.RenderSettings.balanced())
r.camera_pose.fill_(wp.transformf((0.0, -3.0, 1.2), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 1.35)))
rgb = r.render(model.state()).rgb  # (16, 1, 512, 512)
```

## Documentation

- [Documentation hub](docs/README.md) · [Demo gallery & 1080p reels](docs/gallery.md) · [Install & `raywarp warmup`](docs/install.md) · [Quickstart](docs/quickstart.md)
- [Settings (`FAST` / `BALANCED` / `QUALITY` / Neural TSR)](docs/settings.md) · [Scenes, Materials & SVOPP GI](docs/scenes.md) · [Features](docs/features.md) · [Command line](docs/cli.md)
- [Robotics, LiDAR & Adapters](docs/robotics.md) · [Domain Randomisation](docs/domain_randomisation.md) · [Performance & Kernels](docs/performance.md) · [Profiling](docs/profiling.md) · [6-GPU Benchmarks](docs/benchmark.md)

Apache-2.0. Citation, credits, and third-party licences: [docs/about.md](docs/about.md).
