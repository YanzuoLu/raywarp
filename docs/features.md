# Features

A short tour of what Raywarp does, with pictures. Each section links to the page with the details.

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
- **Fast & zero steady-state recompile.** 100% pure-Python NVIDIA Warp split-PTX JIT (`fast_pbr`,
  lazy `rich_{refl,glass,spp}`, `sw_fast_pbr_*`, and `thin_wavefront`) compiles once into local
  source-hashed disk caches (`raywarp warmup`) with **0 recompiles** across scenes, resolutions,
  AOVs, and runtime settings. OptiX on RT-core GPUs (up to 51.6k img/s at 512² × 512w), optimized
  Software BVH on A100 / H100 / H200 (12.3k img/s at 512² × 512w). Physics + render fit in one CUDA
  graph.
- **Three built-in presets & two rendering tiers.** `RenderSettings.fast()`,
  `RenderSettings.balanced()` (default noise-free PBR + **TAA-16** + **SVOPP GI & HW-3D AO** +
  Linear Basis GI with 0 relight rays + Local Probes + Multi-Lobe HDRI + Contact AO + PBR Neutral),
  and `RenderSettings.quality()` (**AgX** + TAA-16 + sun-shadowed reflections + Contact AO + HDR
  bloom), plus an **Opt-In Stochastic + SVGF Tier** (RTAO, VNDF glossy reflections, Ray DoF, >32-light
  BVH RIS) with per-world `reset_history(mask)` determinism.
- **Physically based.** OpenPBR Surface 1.1.1 (F82 conductor Fresnel, nested dielectrics,
  thin-walled foliage, multi-UV, procedural weathering, geometric displacement) across MJCF,
  UsdPreviewSurface, MDL, MaterialX (with direct pxr reader), and direct stdlib glTF 2.0 / GLB.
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

Pinhole, orthographic and fisheye cameras, OpenCV and Kannala-Brandt distortion, per-pixel rays,
and cameras mounted on a robot ([cameras](scenes.md#cameras)). Full camera ISP (shot/read noise,
PRNU/DSNU fixed-pattern noise, Bayer CFA + 5x5 Malvar-He-Cutler demosaic, batched 8x8 DCT JPEG,
vignette, PPISP response, per-scanline ray rolling shutter, linear-HDR motion blur) and stereo/ToF
depth models ([camera ISP & sensor effects](robotics.md#sensor-effects-noise-vignette-response-stereo-depth-rolling-shutter-motion-blur)).

## Lighting, materials & linear-HDR post

Point, spot (with IES & gobos), textured rect/area lights, window portals, Light BVH (>32 lights),
light/shadow linking, multi-lobe HDRI, Ambient Cube & Linear Basis GI, local parallax
probes and height fog ([scenes](scenes.md)). OpenPBR Surface 1.1.1 (F82 Fresnel, nested
dielectrics, thin-walled foliage, multi-UV, clear coat, glass, procedural weathering). Linear-HDR
post-processing (AgX / PBR Neutral tone mapping, Bloom, Masked Burley SSS, Post/Ray DoF, 3D LUTs)
and FXAA / TAA / SVGF denoising. Default frames are completely noise-free and deterministic; opt-in
temporal passes reset cleanly per world via `r.reset_history(mask)` ([settings](settings.md)).

## Recording and tools

MP4 files of one view or a whole batch, encoded on the GPU at render speed
([recording](recording.md)). A web viewer (`raywarp view`) and commands to record, convert,
warm caches, and inspect your GPU ([command line](cli.md)).

## See also

- [Demo gallery](gallery.md): looping clips of runnable demos.
- [Quickstart](quickstart.md): a first render with each integration.
- [Concepts](concepts.md): the model behind the API.
