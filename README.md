# Raywarp

Batched, physically based ray tracing in pure-Python NVIDIA Warp: thousands of simulated worlds per launch on one GPU, with zero steady-state recompiles across scenes, settings, and outputs.

<!-- SHOWCASE: docs/assets/readme/hero.webp, see docs/assets/SHOTS.md -->
![Raywarp: many randomised worlds of one scene, rendered in one launch](docs/assets/readme/hero.webp)

## Performance

Verified on **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, OptiX inline fast/rich) and **NVIDIA H200** (`sm_90`, Software BVH — zero RT cores), warm local caches, **0 steady-state recompiles**, **0 host syncs**, full CUDA-graph capture ([full tables in docs/benchmark.md](docs/benchmark.md)):

| Benchmark | **Raywarp `FAST`** | Raywarp `BALANCED` | Notes |
| --- | ---: | ---: | --- |
| RTX PRO 6000 · 512² × 512w RL batch (OptiX) | **51.6k img/s** (9.91 ms) | 11.2k img/s (64w, TAA-16) | `0 B .local` / `0 call.uni`, 0.88 GB VRAM |
| RTX PRO 6000 · 1024² × 128w RL saturation (134 MPix) | **9.95k img/s** (12.86 ms) | 4.65k img/s (no AA) / 2.74k (TAA) | **10.43 GPix/s**, 2.67 GB VRAM |
| RTX PRO 6000 · Newton + USD Unitree G1 (512² × 512w) | **44.0k img/s** (11.6 ms) | 34.4k img/s (14.9 ms) | 4.1× Newton `SensorCamera` (10.7k img/s) |
| RTX PRO 6000 · Franka MJCF (512² × 512w) | **15.7k img/s** (32.6 ms) | 11.1k img/s (46.2 ms) | 2.0× `gs-madrona` 0.0.11 Vulkan rasterizer (7.86k); 5.7× MuJoCo Warp |
| **H200** · 512² × 512w RL batch (Software BVH, no RT) | **12.4k img/s** (41.3 ms) | **7.49k img/s** (64w, 8.54 ms) | **3.25 GPix/s** (`FAST`); 1.89× `BALANCED` / 1.69× `QUALITY` SW inline unlock |
| Batched GPU LiDAR (`LidarSensor`) | **1.38–1.53 B rays/s** | — | Ouster / Velodyne / Hesai / Livox presets, graph-capturable |

## How it works

<p align="center"><img src="docs/img/pipeline.svg" alt="Raywarp Scene Ingestion, Adaptive Dispatch, Linear-HDR Post, and Zero-Copy Outputs" width="100%"></p>

- **100% Pure-Python Warp Split-PTX JIT:** compiles fixed OptiX (`fast_pbr`, lazy `rich_{refl,glass,spp}`, `thin_wavefront`) and Software BVH (`sw_fast_pbr_*`) kernels locally into source-hashed disk caches (`~/.cache/raywarp`, `~/.cache/warp`). Run `raywarp warmup` once per GPU architecture; steady-state rendering triggers **0 recompiles**.
- **Three Built-In Presets:** `RenderSettings.fast()` (max RL throughput, 2-launch opaque+alpha tail), `RenderSettings.balanced()` (full OpenPBR 1.1.1 + LTC area lights + 1-ray `penumbra` soft shadows + contact AO `0.35` + compacted 2-pass glossy reflections + fused **TAA-16** & `HDR_SQRT16` + **SVOPP GI & HW-3D AO**), and `RenderSettings.quality()` (**AgX Punchy** tone mapping + TAA-16 + 2-ray `penumbra` soft shadows + sun-shadowed reflections + analytic contact AO + super-white HDR bloom), plus opt-in pure-Warp **Neural TSR** (`aa.scale`, `aa.tsr="neural"`, `2,384 B` FP16).
- **Direct Scene & Simulator Ecosystem:** native adapters for **Newton + USD**, **MuJoCo Warp** (plus `mujoco.from_usd`), **mjlab**, **Isaac Lab & NVIDIA RoboLab**, **AirSim**, **OpenFlyV2**, and **CPU MuJoCo / `robosuite` / `dm_control`**, plus direct stdlib **glTF 2.0 / GLB** (Pillow only), direct **MaterialX** USD reader, and geometric displacement ([quickstart](docs/quickstart.md), [scenes](docs/scenes.md)).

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

- [Documentation hub](docs/README.md) · [Install & `raywarp warmup`](docs/install.md) · [Quickstart](docs/quickstart.md) · [Features](docs/features.md)
- [Settings (`FAST` / `BALANCED` / `QUALITY`)](docs/settings.md) · [Scenes, Materials & SVOPP GI](docs/scenes.md) · [Command line](docs/cli.md)
- [Robotics, LiDAR & Adapters](docs/robotics.md) · [Domain Randomisation](docs/domain_randomisation.md) · [Performance & Kernels](docs/performance.md) · [Benchmarks](docs/benchmark.md)

Apache-2.0. Citation, credits, and third-party licences: [docs/about.md](docs/about.md).
