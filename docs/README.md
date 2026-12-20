# Raywarp documentation

In short: Raywarp renders thousands of simulated worlds in one call, physically based, across 6 NVIDIA GPU architectures (OptiX RT cores and compute-only Software BVH) and CPU, with zero steady-state recompiles.

## Quick start

```bash
pip install "raywarp[newton,usd]"   # or [mujoco], [gltf], [all]
raywarp warmup                      # optional: compile & cache kernels once (--rich for refl/glass/spp)
```

Pick your simulator or format:

| integration | what you get | minimal example |
| --- | --- | --- |
| **Newton + USD** | a USD stage loaded into Newton, every world rendered with its materials and lights | [quickstart](quickstart.md#quick-start), [stage materials](quickstart.md#newton-with-the-stages-own-materials-and-lights) |
| Newton drop-ins | `SensorCamera` and a headless viewer with Newton's own API, PBR shaded | [SensorCamera](quickstart.md#newtons-camera-sensor-sensorcamera), [examples/newton_sensor.py](../examples/newton_sensor.py) |
| MuJoCo Warp & `from_usd` | an MJCF model + `mjw.Data`, drop-in `render_context`, or OpenUSD visuals on MuJoCo physics | [quickstart](quickstart.md#mujoco-warp), [from_usd](quickstart.md#openusd-visual-fidelity-on-mujoco-warp-mujocofrom_usd) |
| CPU MuJoCo, `robosuite`, `dm_control` | `CpuMujocoRenderer`, `patch_robosuite`, `patch_dm_control` (RoboCasa365, LIBERO-Plus, VLA-Arena, VLABench, RoboEval, MolmoSpaces, SIMPLE) | [quickstart](quickstart.md#cpu-mujoco-robosuite--dm_control-cpumujocorenderer), [robotics](robotics.md#cpu-mujoco-robosuite--dm_control-raywarpintegrationsmujococpu) |
| Isaac Lab & NVIDIA RoboLab | `RaywarpRendererCfg`, `robolab.patch_env_cfg`, `robolab.with_raywarp` | [quickstart](quickstart.md#isaac-lab--nvidia-robolab), [robotics](robotics.md#nvidia-robolab-raywarpintegrationsrobolab) |
| mjlab | `RaywarpCameraSensorCfg` (with `raywarp_usd_stage`) or 5-line stock-`mjlab` wrapper | [quickstart](quickstart.md#mjlab) |
| AirSim & OpenFlyV2 | `RaywarpAirSimClient` (NED multi-vehicle + LiDAR) and `RaywarpOpenFlyBridge` (FLU trajectories + LiDAR) | [AirSim](robotics.md#airsim-raywarpintegrationsairsim), [OpenFlyV2](robotics.md#openflyv2-raywarpintegrationsopenfly) |
| USD / glTF files | a static stage or asset, rendered as authored (direct stdlib glTF 2.0 + MaterialX/MDL) | [quickstart](quickstart.md#usd-and-gltf-without-a-simulator), [examples/usd_scene.py](../examples/usd_scene.py) |

See it first: the [Demo gallery](gallery.md) features 1080p photorealistic studio reels, multi-robot action videos, preset comparisons, and runnable demo clips.

## Concepts

| page | read it for |
| --- | --- |
| [Concepts](concepts.md) | the mental model: scene, renderer, worlds, cameras, presets, per-world randomisation |
| [Features](features.md) | a visual tour of Raywarp's presets, AOVs, LiDAR, materials, ISP, and adapters |
| [Demo gallery](gallery.md) | 1080p studio photorealism reels, multi-robot action clips, real-scene showcases, and runnable demos |

## How-to

| page | read it for |
| --- | --- |
| [Quickstart](quickstart.md) | render a first batch with Newton + USD, MuJoCo Warp, mjlab, Isaac Lab, or a USD / glTF file |
| [Robotics recipes](robotics.md) | zero-copy torch, 18 AOVs, point clouds, LiDAR, 2D/3D boxes, sensor ISP, CUDA graphs, batch masking |
| [Domain randomisation](domain_randomisation.md) | give every world its own look, per simulator, with a cookbook |
| [Data generation](datagen.md) | switch between many scenes and save frames via pinned readback without stalling |
| [Dataset generation: every knob and ground truth](randomization.md) | every knob with its granularity; export NOCS, normals, cameras, bounding boxes, and flow |
| [Recording video](recording.md) | record one view or a whole batch to MP4 on GPU NVENC at render speed |
| [Scenes](scenes.md) | lights, IES, environments, OpenPBR 1.1.1, MDL/MaterialX, liquid meshing, SVOPP & Basis GI, cameras |

## Reference

| page | read it for |
| --- | --- |
| [Settings](settings.md) | `FAST` / `BALANCED` / `QUALITY` presets, Opt-In Neural TSR, Pre-TAA Contact AO, `shadows.max_casters`, and every field |
| [Outputs](robotics.md#outputs-what-you-can-request-and-what-it-costs) | all 18 AOVs: layout, dtype, meaning, cost |
| [Cameras](scenes.md#cameras) | pinhole, orthographic, OpenCV, fisheye, F-Theta, Double Sphere, thin-lens DoF, mounts |
| [Performance and kernels](performance.md) | 6-GPU arch tuning, `K030` 2-launch glass, AST-scoped PTX caches, pinned D2H, `raywarp warmup` |
| [Profiling & bottleneck analysis](profiling.md) | `r.profile(attribute=True, ptx=True, graph=True)`, deduplicated VRAM, fallback reasons, diffs, fleet & scaling sweeps |
| [Install](install.md) | extras, all 6 supported GPU architectures (`sm_75..120`), `raywarp warmup`, CPU, offline setups |
| [Command line](cli.md) | `raywarp`: `info`, `warmup`, `view`, `record`, `convert`, `prepare`, `cache` |
| [Benchmark](benchmark.md) | `python -m benchmarks.run`, 6-GPU architecture matrix, Wave-4/5 speedups, and cross-renderer comparisons |
| [Troubleshooting](faq.md) | dark images, missing textures, first-frame compiles, `StaleBinding`, OptiX errors |
| [About](about.md) | citation, licence, acknowledgements, asset credits |

Contributors: the [developer guide](DEVELOPMENT.md), the [deferred work & restart blueprint](future_work_deferred.md), the [changelog](../CHANGELOG.md), and the [shot list](assets/SHOTS.md).

## See also

- Every Python block of these pages runs in the test suite (`tests/tooling/test_docs.py`) on the CPU, with tiny scenes. Blocks marked `# docs: requires ...` run where their dependencies are installed.
- Performance numbers name the GPU, driver, and settings they were measured with. Measure your own hardware with `python -m benchmarks.run`.
