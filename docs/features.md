# Features

In short: a visual tour of Raywarp — batched multi-world ray tracing, 3 presets + opt-in Neural TSR, 18 AOVs, GPU LiDAR, OpenPBR 1.1.1 materials & liquid meshing, camera models & ISP, and native simulator adapters. See the [Demo gallery](gallery.md) for 1080p photorealistic studio & multi-robot action reels.

![Raywarp takes scenes from Newton, USD, MuJoCo Warp, mjlab, Isaac Lab and glTF and renders them into device arrays](img/integrations.svg)

## Quick start

Four worlds of a USD robot simulated by Newton, rendered in one call:

```python
import newton
import newton.examples
import warp as wp

import raywarp as rw
import raywarp.integrations.newton

robot = newton.ModelBuilder()
robot.add_usd(newton.examples.get_asset("ant.usda"))  # any USD stage
builder = newton.ModelBuilder()
builder.add_ground_plane()
builder.replicate(robot, 4)
model = builder.finalize()
scene = rw.integrations.newton.scene(model, lighting=rw.Lighting.studio())
r = rw.Renderer(scene, nworld=4, cameras=[rw.CameraSpec(fovy=60)], resolution=(64, 48))
r.camera_pose.fill_(wp.transformf((0.0, -3.0, 1.2), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 1.35)))
out = r.render(model.state())
assert out.rgb.shape == (4, 1, 48, 64)  # (worlds, cameras, height, width)
```

MuJoCo Warp, mjlab, Isaac Lab and plain USD / glTF files have a snippet like this one in the
[quickstart](quickstart.md).

## Why Raywarp

- **Batched.** One call renders every world and camera. Static scenery is stored once for all
  worlds (12 B/v packed verts, optional HW CUDA BC1/4/5/7 textures). Only what moves or is
  randomised gets a copy per world.
- **Fast & zero steady-state recompile.** 100% pure-Python NVIDIA Warp split-PTX JIT (`thin_fast` +
  lazy alpha, `K030` 2-launch opaque-first `rich_glass` at **`1.47–2.08×`** and **`1.73 s`** cold
  bound compile, `rich_{refl,spp}`, collapsed `<=3` `sw_fast_pbr_*`, unified `thin_wavefront`)
  compiles once into AST-scoped disk caches (`raywarp warmup`) with **0 recompiles** across scenes,
  resolutions, `>16.7M`-thread multi-chunk batches, 18 AOVs, and runtime settings. OptiX with
  per-arch register tuning on `sm_75..120` (up to **51.6k img/s** RL / **15.9k img/s** Franka at
  512² × 512w, **1,627 FPS** 1080p Neural TSR), full-L1 Software BVH on A100 / H100 / H200
  (**12.4k img/s** at 512² × 512w). Physics + render fit in one CUDA graph with **`56.4 GB/s`**
  pinned D2H staging when readback is needed.
- **Three built-in presets, Opt-In Neural TSR & two rendering tiers.** `RenderSettings.fast()`,
  `RenderSettings.balanced()` (OpenPBR 1.1.1 + **TAA-16** + Pre-TAA Contact AO + **SVOPP GI & HW-3D
  AO** + Linear Basis GI `gi.basis=True` with 0 relight rays + zero-sync GPU `LightBVH.refit` +
  Local Probes + Multi-Lobe HDRI + PBR Neutral), and `RenderSettings.quality()` (**AgX Punchy** +
  TAA-16 + 2-ray `penumbra` + sun-shadowed reflections + **`K007` fused HDR bloom**), plus opt-in
  pure-Warp **Neural TSR** (`2,384 B` FP16) and an **Opt-In Stochastic + SVGF Tier** (RTAO, VNDF
  glossy reflections, Thin-Lens Ray DoF) with per-world `r.reset_worlds(ids)` determinism.
- **Physically based.** OpenPBR Surface 1.1.1 (F82 conductor Fresnel, `coat_darkening`, anisotropic
  spec AA, nested & submerged dielectrics, thin-walled & volumetric SSS, multi-UV, procedural
  weathering, geometric displacement, batched liquid meshing) across MJCF, UsdPreviewSurface, MDL,
  MaterialX (with direct pxr reader), and direct stdlib glTF 2.0 / GLB.
- **Broad robotics ecosystem.** Native adapters for Newton + USD, MuJoCo Warp (plus
  `mujoco.from_usd`), mjlab, Isaac Lab & NVIDIA RoboLab (`patch_env_cfg`), AirSim, OpenFlyV2, and
  CPU MuJoCo / `robosuite` / `dm_control` (unlocking RoboCasa365, LIBERO-Plus, VLA-Arena,
  VLABench, RoboEval, MolmoSpaces, SIMPLE).

## One call, many worlds

Every world and camera of a batch renders together, into `(nworld, ncam, H, W)` arrays.
`r.render(d, active=ids)` renders only the listed worlds, and the frame time follows their number
([selected worlds](robotics.md#selected-worlds-only)).

<!-- SHOWCASE: features/batch_mosaic.webp (docs/assets/SHOTS.md) -->
[![64 worlds of one simulation, one launch](assets/features/batch_mosaic.webp)](assets/features/batch_mosaic.mp4)

## Outputs, LiDAR & 2D/3D bounding boxes

Ask for any combination in one call: rgb, depth, instance and semantic segmentation, normals,
albedo, HDR radiance, position, UV, material id, roughness, metallic, direct and indirect light,
motion vectors, NOCS, point clouds, **2D/3D bounding boxes with occlusion & truncation**
(`r.bounding_boxes(sim)`), camera parameters, and **batched GPU LiDAR** (`rw.LidarSensor`,
Ouster / Velodyne / Hesai / Livox presets at **1.38–1.53 billion rays/s**). Channels-first and
float16 layouts for training are written directly by the renderer
([outputs](robotics.md#outputs-what-you-can-request-and-what-it-costs),
[ground truth](randomization.md#ground-truth)).

<!-- SHOWCASE: features/outputs.webp (docs/assets/SHOTS.md) -->
![One frame's outputs: rgb, depth, segmentation, normals, NOCS, motion](assets/features/outputs.webp)

## Per-world randomisation

Materials, textures, live GPU `DynamicTexture` feeds, projected OBB decals (`set_decals`),
multi-world 3D LUT banks (`set_lut`), procedural weathering, lights, environment maps, Linear Basis
GI (`gi.basis=True`, 0 relight rays), exposure, height fog, cameras, lens distortion, visibility
and prop poses vary per world. Nothing recompiles, and a captured CUDA graph keeps replaying
([domain randomisation](domain_randomisation.md)).

<!-- SHOWCASE: features/randomisation.webp (docs/assets/SHOTS.md) -->
![One scene, eight worlds, eight looks](assets/features/randomisation.webp)

## Cameras, lenses, ISP & sensors

Pinhole, orthographic, OpenCV, 180°/220° fisheye, F-Theta, and Double Sphere cameras (all supporting
thin-lens DoF), per-pixel rays, and cameras mounted on a robot ([cameras](scenes.md#cameras)). Full
camera ISP (shot/read noise, PRNU/DSNU fixed-pattern noise, Bayer CFA + 5x5 Malvar-He-Cutler
demosaic, batched 8x8 DCT JPEG, vignette, PPISP response, per-scanline ray rolling shutter,
linear-HDR motion blur) and stereo/ToF depth models
([camera ISP & sensor effects](robotics.md#sensor-effects-noise-vignette-response-stereo-depth-rolling-shutter-motion-blur)).

## Lighting, materials & linear-HDR post

Point, spot (with IES & gobos), textured rect/area lights, window portals, zero-sync GPU
`LightBVH.refit`, light/shadow linking, multi-lobe HDRI, Ambient Cube (`gi.basis=False`) & Linear
Basis GI (`gi.basis=True`), local parallax probes and height fog ([scenes](scenes.md)). OpenPBR
Surface 1.1.1 (F82 Fresnel, `coat_darkening`, nested & submerged dielectrics, thin-walled &
volumetric SSS, multi-UV, clear coat, glass, procedural weathering, batched liquid meshing).
Linear-HDR post-processing (Pre-TAA Contact AO, AgX Punchy / PBR Neutral tone mapping, `K007` fused
Bloom, Masked Burley SSS, Post/Ray DoF, 3D LUTs) and FXAA / TAA-16 / Neural TSR / SVGF denoising.
Default frames are completely noise-free and deterministic; opt-in temporal passes reset cleanly per
world via `r.reset_worlds(ids)` ([settings](settings.md)).

## Recording and tools

MP4 files of one view or a whole batch, encoded on the GPU at render speed
([recording](recording.md)). A web viewer (`raywarp view`) and commands to record, convert,
warm caches, and inspect your GPU ([command line](cli.md)).

## See also

- [Demo gallery](gallery.md): looping clips of runnable demos.
- [Quickstart](quickstart.md): a first render with each integration.
- [Concepts](concepts.md): the model behind the API.
