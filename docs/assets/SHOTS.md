# Shot list: the docs' images and clips

Every image or clip the docs reference, for the SHOWCASE lane to record in one GPU job. Paths are
under `docs/assets/`. Nothing below 1080 px (user, 2026-11-17): a still is rendered at k x the size
listed here, k = ceil(1080 / height) (a 1920x270 strip is 7680x1080, every tile rendered at that
size), lossy WebP (quality 85, under 1.5 MB); the size column keeps the layout's proportions. Clips:
1920x1080 H.264 MP4 (CRF 28, no audio, under 4 MB) plus an animated WebP preview of the same name
(12 fps, 640 px wide, under 1 MB) that the page shows and links to the MP4. Tiles are separated by
4 px (x k) of white and
labelled in the caption, not in the image. Scenes: the `benchmarks/run.py` scenes (franka, showcase,
sponza), the fixtures in `tests/data/scenes/` and Poly Haven CC0 HDRIs; no NVIDIA assets.
Every image is looked at before it is committed. The pages already reference each file under a
`<!-- SHOWCASE: <file> -->` comment; a clip's WebP preview links to its MP4. "front" is the scene's
benchmark view (`benchmarks/run.py`) or its MJCF camera `cam`.

| file | kind | page, section | scene | settings | camera | size |
| --- | --- | --- | --- | --- | --- | --- |
| `readme/hero.webp` | still | README.md, Raywarp | franka (benchmarks/run.py scene, MuJoCo Menagerie) + showcase (benchmarks/run.py scene) | quality recipe, per-world material / light / environment randomisation | the scene's front view, one per world | 1600x600 (a 4 x 2 mosaic of 400x300 worlds) |
| `features/batch_mosaic.mp4` + `features/batch_mosaic.webp` | clip | features.md, One call, many worlds | franka (benchmarks/run.py scene, MuJoCo Menagerie), each world its own pick-and-place episode | default, per-world randomisation of materials and lights | front view per world | 8 s, 1280x720 (8 x 8 tiles of 160x90), mp4 + webp preview |
| `features/outputs.webp` | still | features.md, Outputs | franka (benchmarks/run.py scene, MuJoCo Menagerie) (arm in motion) | default; outputs rgb, depth, seg, normal, motion; r.nocs() | front | 1920x320 (6 tiles of 320x320) |
| `features/randomisation.webp` | still | features.md, Per-world randomisation | franka (benchmarks/run.py scene, MuJoCo Menagerie) | default; PerWorld material / light / env, random per world | front | 1920x270 (8 tiles of 240x270) |
| `quickstart/mujoco.webp` | still | quickstart.md, MuJoCo Warp | the snippet's MJCF | the snippet's | front and side | 960x360 (rgb / depth / seg rows; columns worlds 0-1 x front, side) |
| `quickstart/usd.webp` | still | quickstart.md, USD and glTF without a simulator | the snippet's demo.usda | default | the stage's camera | 960x540 |
| `quickstart/newton.webp` | still | quickstart.md, Quick start | the snippet's Newton ant (ant.usda), 4 worlds | default + rw.Lighting.studio() | the snippet's pose | 960x540 (2 x 2 worlds) |
| `concepts/worlds.webp` | still | concepts.md, Worlds | franka (benchmarks/run.py scene, MuJoCo Menagerie) | default, per-world materials | front | 960x540 (4 x 4 worlds) |
| `concepts/recipes.webp` | still | concepts.md, Settings | showcase (benchmarks/run.py scene) | FAST / default / quality | the scene's view | 1440x270 (3 tiles of 480x270) |
| `scenes/lights.webp` | still | scenes.md, Light types | tests/data/scenes/lights_punctual.usda, lights_area.usda, ies_fixtures.usda | default | View0 | 1920x270 (4 tiles) |
| `scenes/envmaps.webp` | still | scenes.md, Environment maps (HDRI) | tests/data/scenes/environment.usda with sky.hdr / studio.hdr + a Poly Haven CC0 HDRI | default | View0 | 1440x270 (3 tiles) |
| `scenes/exposure.webp` | still | scenes.md, Light units and exposure | showcase (benchmarks/run.py scene) | exposure.mode auto, manual ev100 8, 12, 15 | the scene's view | 1920x270 (4 tiles) |
| `scenes/materials.webp` | still | scenes.md, Materials and textures | tests/data/scenes/materials_hdri.usda | quality | View0 | 960x540 |
| `scenes/glass.webp` | still | scenes.md, The material: OpenPBR Surface | tests/data/scenes/glass.usda | default / default with shadows.translucent='clear' | View0 | 960x270 (2 tiles) |
| `scenes/camera_models.webp` | still | scenes.md, Cameras | showcase (benchmarks/run.py scene) | default | one mount, four CameraSpec projections (the orthographic one half-way to the target) | 1920x270 (4 tiles of 480x270) |
| `scenes/lens_distortion.mp4` + `scenes/lens_distortion.webp` | clip | scenes.md, Use fisheye and OpenCV cameras | franka (benchmarks/run.py scene, MuJoCo Menagerie) | default, PerWorld(camera=['distortion']) | front, k1 swept over the clip | 6 s, 1280x720, mp4 + webp preview |
| `scenes/segmentation.webp` | still | scenes.md, Segmentation | franka (benchmarks/run.py scene, MuJoCo Menagerie) | outputs rgb, seg, semantic (set_semantics) | front | 1440x270 (3 tiles) |
| `settings/recipes.webp` | still | settings.md, Recipes | showcase (benchmarks/run.py scene) | the four recipes | the scene's view | 1920x270 (4 tiles of 480x270) |
| `settings/aa.webp` | still | settings.md, What each group does | franka (benchmarks/run.py scene, MuJoCo Menagerie) | default, outputs rgb + depth (aa.post needs the depth); aa.spp 1 / aa.post True / aa.spp 2 | front, closer, aimed at the arm (whole arm in the tile), nearest upscale x2 | 1440x360 (3 tiles) |
| `settings/shadows.webp` | still | settings.md, What each group does | showcase (benchmarks/run.py scene) | FAST / default / shadows.samples 8 | the scene's view | 1440x270 (3 tiles) |
| `settings/contact_ao.webp` | still | settings.md, What each group does | franka (benchmarks/run.py scene, MuJoCo Menagerie) | default; lighting.contact_ao 0 / 1 | close-up of the cubes on the floor | 960x270 (2 tiles) |
| `settings/reflections.webp` | still | settings.md, What each group does | tests/data/scenes/reflections.usda | default; reflections.enabled False / True | View0 | 960x270 (2 tiles) |
| `settings/gi.webp` | still | settings.md, What each group does | tests/data/scenes/gi_window.usda and showcase (benchmarks/run.py scene) | default; gi.enabled False / True | View0 / the scene's view | 960x540 (2 x 2 tiles) |
| `settings/tone_mapper.webp` | still | settings.md, What each group does | showcase (benchmarks/run.py scene) | default; post.tone_mapper pbr_neutral / aces_rtx / aces | the scene's view | 1440x270 (3 tiles) |
| `settings/fog.webp` | still | settings.md, What each group does | franka (benchmarks/run.py scene, MuJoCo Menagerie) | default; atmosphere off / start 0, end 8 / haze 0.25 | front | 1440x270 (3 tiles) |
| `robotics/outputs.webp` | still | robotics.md, Outputs: what you can request and what it costs | franka (benchmarks/run.py scene, MuJoCo Menagerie) (arm in motion) | default; rgb, depth, seg, semantic, normal, albedo, roughness, metallic, direct, indirect, motion, shadow | front | 1920x540 (6 x 2 tiles of 320x270) |
| `robotics/point_cloud.webp` | still | robotics.md, Get point clouds and per-world labels | franka (benchmarks/run.py scene, MuJoCo Menagerie) | default; r.point_cloud over front + side, 64k points | a third view of the points (matplotlib 3D scatter) | 960x540 |
| `robotics/rolling_shutter.mp4` + `robotics/rolling_shutter.webp` | clip | robotics.md, Add camera sensor effects | franka (benchmarks/run.py scene, MuJoCo Menagerie) | default, outputs rgb + motion (both effects resample along it); sensor.rolling_shutter 1 / sensor.motion_blur 0.5 / both | front aimed at the arm, panning fast (+-30 degrees) | 6 s, 1280x360 (3 tiles), mp4 + webp preview |
| `robotics/sensor_noise.webp` | still | robotics.md, Add camera sensor effects | showcase (benchmarks/run.py scene) | sensor off / sensor.noise / vignette + response / sensor.depth stereo (depth tile; outputs rgb + depth) | the scene's view | 1920x270 (4 tiles) |
| `robotics/batch_mask.mp4` + `robotics/batch_mask.webp` | clip | robotics.md, Skip finished episodes with the batch mask | franka (benchmarks/run.py scene, MuJoCo Menagerie), each world its own pick-and-place episode | FAST; active = even worlds after 2 s | front per world | 8 s, 1280x720 (4 x 4 worlds), mp4 + webp preview |
| `domain_randomisation/grid.mp4` + `domain_randomisation/grid.webp` | clip | domain_randomisation.md, How it works | franka (benchmarks/run.py scene, MuJoCo Menagerie), each world its own pick-and-place episode | default; PerWorld material / light / env / camera fovy | front per world | 8 s, 1280x720 (4 x 4 worlds), mp4 + webp preview |
| `domain_randomisation/materials.webp` | still | domain_randomisation.md, Randomise materials per world | franka (benchmarks/run.py scene, MuJoCo Menagerie) | default | front | 1920x270 (8 worlds) |
| `domain_randomisation/lights.webp` | still | domain_randomisation.md, Randomise lights: count, intensity, colour | showcase (benchmarks/run.py scene) | default | the scene's view | 1920x270 (8 worlds) |
| `domain_randomisation/environment.webp` | still | domain_randomisation.md, Randomise exposure and sensor noise | tests/data/scenes/environment.usda (its HDRI) | default; PerWorld env yaw / intensity | View0 | 1920x270 (8 worlds) |
| `domain_randomisation/camera.webp` | still | domain_randomisation.md, Jitter the camera | franka (benchmarks/run.py scene, MuJoCo Menagerie) | default | front, per-world offsets | 1920x270 (8 worlds) |
| `randomization/ground_truth.webp` | still | randomization.md, Export ground truth for a dataset | franka (benchmarks/run.py scene, MuJoCo Menagerie) | default; r.nocs(), r.camera_normals(), MotionOutput(status=True), r.camera_info() | front | 1600x270 (5 tiles) |
| `recording/mosaic.mp4` + `recording/mosaic.webp` | clip | recording.md, Every view on one frame: 8 x 8 tiles of 512² = 4096², so HEVC (NVENC's H.264 stops at 4096 px): | franka (benchmarks/run.py scene, MuJoCo Menagerie), each world its own pick-and-place episode | FAST; Recorder mosaic 8 x 8 | front per world | 10 s, 1280x720, mp4 + webp preview |
| `datagen/scene_switch.mp4` + `datagen/scene_switch.webp` | clip | datagen.md, What a switch costs | franka (benchmarks/run.py scene, MuJoCo Menagerie), showcase (benchmarks/run.py scene), sponza (benchmarks/run.py scene, Intel CC-BY 4.0), tests/data/scenes/ materials_hdri, cornell_box, glass, textures, open_plan, layered_coat, reflections | default, 16 worlds, mild per-world material colours, 1 s per scene | each scene's view | 10 s, 1280x720 (4 x 4 worlds), mp4 + webp preview |
| `faq/dark_interior.webp` | still | faq.md, Light a dark interior | tests/data/scenes/gi_window.usda | gi off / lighting.fill 0.05 / gi on | View0 | 1440x270 (3 tiles) |
| `performance/traversal.webp` | still | performance.md, OptiX | showcase (benchmarks/run.py scene) | default; performance.traversal 'optix' / 'software' / abs difference x10 | the scene's view | 1440x270 (3 tiles) |
| `cli/viewer.webp` | still | cli.md, Web viewer | showcase (benchmarks/run.py scene) | the viewer's default | the viewer page (screenshot) | 1280x720 |

## Demo gallery

The clips of [docs/gallery.md](../gallery.md), recorded by the scripts of `examples/demos/` in one GPU job on an RTX
GPU (OptiX: RT cores, NVENC) from a repository checkout with `pip install "raywarp[all,video]"`. Per demo:
`gallery/<name>.mp4` (6-8 s, recorded at >= 1920 px wide (`docshots.hi_res`), the page copy at 1920x1080 unless noted, H.264 CRF 28, no audio, under ~2 MB) and `gallery/<name>.webp`
(animated preview, 640 px wide, 12 fps, looping, under ~1 MB). The demos record with `raywarp.video.recorder`
(NVENC at its default bitrate): re-encode each MP4 to CRF 28 before committing. Look at every clip (first, middle
and last frame at native size) before it is committed. Order: Newton and USD first, as in the gallery.

| files | recording command (GPU) | scene, credits, licence | notes |
| --- | --- | --- | --- |
| `gallery/newton_usd_robots.mp4` + `.webp` | `python examples/demos/newton_usd_robots.py --worlds 16 --size 1280x720 --out newton_usd_robots.mp4` | Newton example asset `cartpole.usda`, Newton project, Apache-2.0; sky `rw.scene.sun_sky` | 4 x 4 worlds (64 made the poles specks), stage materials and lights (`load_usd`), per-world colours and start poses; Newton SolverMuJoCo |
| `gallery/newton_falling_objects.mp4` + `.webp` | `python examples/demos/newton_falling_objects.py --worlds 16 --size 1280x720 --out newton_falling_objects.mp4` | Stanford Bunny from Newton's example assets (`bunny.usd`), Newton project, Apache-2.0 package | 4 x 4 worlds, Newton SolverMuJoCo, per-world `shape_color` and drop layout |
| `gallery/newton_headless_viewer.mp4` + `.webp` | `python examples/demos/newton_headless_viewer.py --size 1280x720 --out newton_headless_viewer.mp4` | Newton example `basic_shapes` and its assets, Newton project, Apache-2.0 | `ViewerRaywarpHeadless`, aa.spp 2; needs pyglet |
| `gallery/usd_stages.mp4` + `.webp` | `python examples/demos/scene_tour.py --scenes materials_hdri,layered_coat,instancing,textures --size 1280x720 --out usd_stages.mp4` | Raywarp fixtures, Apache-2.0 | 2 s per stage, quality recipe |
| `gallery/parallel_worlds.mp4` + `.webp` | `python examples/demos/parallel_worlds.py --worlds 256 --size 1280x720 --out parallel_worlds.mp4` | franka: MuJoCo Menagerie `franka_emika_panda`, Apache-2.0 | 16 x 16 tiles of 80x44; each world's camera on its own orbit phase |
| `gallery/domain_randomisation.mp4` + `.webp` | `python examples/demos/domain_randomisation.py --worlds 16 --size 1280x720 --out domain_randomisation.mp4` | franka: MuJoCo Menagerie `franka_emika_panda`, Apache-2.0 | re-drawn every 15 frames (0.5 s) |
| `gallery/batch_mask.mp4` + `.webp` | `python examples/demos/batch_mask.py --worlds 16 --size 1280x720 --out batch_mask.mp4` | franka: MuJoCo Menagerie `franka_emika_panda`, Apache-2.0 | thirds: all worlds, even worlds, a sweeping band |
| `gallery/robot_multicam.mp4` + `.webp` | `python examples/demos/robot_multicam.py --worlds 4 --size 1280x720 --out robot_multicam.mp4` | franka: MuJoCo Menagerie `franka_emika_panda`, Apache-2.0 | 4 worlds x (front, side, top, wrist), one row per world; each world's arm on its own pick-and-place (`_pick_place.py`) |
| `gallery/material_studio.mp4` + `.webp` | `python examples/demos/material_studio.py --size 1280x720 --out material_studio.mp4` | Raywarp fixture `tests/data/scenes/textures/studio.hdr`, Apache-2.0 | SceneBuilder sphere wall; the HDRI turns once (`env.yaw`) |
| `gallery/daylight_timelapse.mp4` + `.webp` | `python examples/demos/daylight_timelapse.py --size 1280x720 --out daylight_timelapse.mp4` | sponza: Intel New Sponza, Intel Corporation, CC BY 4.0 | 36 `sun_sky` maps, `env.id` per frame, exposure.adaptation continuous |
| `gallery/lights_tour.mp4` + `.webp` | `python examples/demos/scene_tour.py --scenes cornell_rect,cornell_sphere,many_lights --size 1280x720 --out lights_tour.mp4` | Raywarp fixtures, Apache-2.0 | quality recipe |
| `gallery/before_after_gi.mp4` + `.webp` | `python examples/demos/before_after.py --setting gi --size 1280x360 --out before_after_gi.mp4` | Raywarp fixture `gi_window`, Apache-2.0 | 1280x360 (two 638x360 panels); also writes `before_after_gi_before.mp4` / `_after.mp4` |
| `gallery/sponza_flythrough.mp4` + `.webp` | `python examples/demos/sponza_flythrough.py --size 1280x720 --out sponza_flythrough.mp4` | sponza: Intel New Sponza, Intel Corporation, CC BY 4.0 | quality recipe (aa.spp 2, shadows.samples 2, 16 casters), exposure continuous at -0.5 EV; candles left out |
| `gallery/scene_tour.mp4` + `.webp` | `python examples/demos/scene_tour.py --size 1280x720 --out scene_tour.mp4` | Intel New Sponza, Intel Corporation, CC BY 4.0; Raywarp showcase room, fixtures `open_plan`, `cornell_rect`, Apache-2.0 | 2 s per scene |
| `gallery/gltf_asset.mp4` + `.webp` | `python examples/demos/gltf_asset.py --size 1280x720 --out gltf_asset.mp4` | Khronos glTF sample `ToyCar`, Guido Odendahl, CC0 1.0 (downloaded at run time, sha256 pinned) | full turntable turn under studio.hdr, aa.spp 2 |
| `gallery/ground_truth.mp4` + `.webp` | `python examples/demos/ground_truth.py --size 1280x720 --out ground_truth.mp4` | franka: MuJoCo Menagerie `franka_emika_panda`, Apache-2.0 | 3 x 2: rgb, depth, seg, camera normals, NOCS, motion |
| `gallery/camera_models.mp4` + `.webp` | `python examples/demos/camera_models.py --size 1280x720 --out camera_models.mp4` | showcase: Raywarp showcase room, Apache-2.0 | 2 x 2: pinhole, ortho, fisheye 200 degrees, OpenCV k1 sweep; lens cameras compile once |
| `gallery/sensor_effects.mp4` + `.webp` | `python examples/demos/sensor_effects.py --worlds 4 --size 1280x720 --out sensor_effects.mp4` | showcase: Raywarp showcase room, Apache-2.0 | 2 x 2 per-world sensor variants; rolling shutter + motion blur from 4 s |
| `gallery/compare.mp4` + `.webp` | `MUJOCO_GL=egl python examples/demos/compare_renderers.py --size 1920x360 --out compare.mp4` | franka: MuJoCo Menagerie `franka_emika_panda`, Apache-2.0 | 1920x360 (3 panels); raw clips `compare_raywarp.mp4`, `compare_mujoco_warp.mp4`, `compare_mujoco_opengl.mp4` |
| `gallery/web_viewer.mp4` + `.webp` | manual screen capture of `raywarp view` on the showcase room (no script) | showcase: Raywarp showcase room, Apache-2.0 | 8 s, 1280x720: orbit, a settings toggle, a scene switch |

Previews from the MP4s, one shot each (palette per clip, 640 px, 12 fps, looping):

```bash
ffmpeg -i gallery/NAME.mp4 -vf "fps=12,scale=640:-2:flags=lanczos" -c:v libwebp -lossless 0 -q:v 60 -compression_level 6 -loop 0 -an gallery/NAME.webp
```

(If a preview exceeds ~1 MB, lower `-q:v` to 45 or cut to 6 s with `-t 6`.) Re-encode a recorder MP4 for the
docs with `ffmpeg -i NAME.mp4 -c:v libx264 -crf 28 -preset slow -pix_fmt yuv420p -movflags +faststart -an gallery/NAME.mp4`.

### Montages

Cut by `internal/tools/video/montage.py` from the release video's footage (`PHASE=final` of
`internal/tools/video/job_cpu.sh`): 1920x1080, H.264 CRF 28, preview `gallery/montage_<name>.webp` (640 px,
12 fps). Labels and data lines are drawn in the frames.

| file | what it shows | illustrates (page, section) | raw clips | scene, credits, licence | edit notes |
| --- | --- | --- | --- | --- | --- |
| `gallery/montage_renderers.mp4` | the comparison lab in six renderers, each one's images/s at 512² × 512 | gallery.md, Montages; benchmark.md | benchmark clips `<renderer>_<mode>_lab.mp4` + compare.json `clips` | comparison lab: Poly Haven CC0, MuJoCo Menagerie `franka_emika_panda` Apache-2.0 | 3 x 2 grid, 640x540 cells, labels + rates (`compare_grid`) |
| `gallery/montage_batch_zoom.mp4` | a 4K frame splitting into 4, 16, 64, 512 worlds | features.md, One launch, many worlds | video clips `hero`, `batch_4` ... `batch_512` | Newton + USD lab: Poly Haven CC0, Menagerie Panda Apache-2.0 | 2 bars hero, half a bar per stage, the measured rate (`hook`) |
| `gallery/montage_multicam.mp4` | six cameras of one world | robotics.md, cameras | video clips `multicam_0..5` | video robot lab: Poly Haven CC0, Menagerie Panda Apache-2.0 | 3 x 2 grid, camera labels (`multicam`) |
| `gallery/montage_ground_truth.mp4` | rgb, depth, instance masks, normals, motion, point cloud | randomization.md, Ground truth; features.md, Outputs | video clips `truth_*` | video robot lab: Poly Haven CC0, Menagerie Panda Apache-2.0 | 3 x 2 grid, output labels (`truth`) |
| `gallery/montage_before_after.mp4` | probe GI, glass layers, FXAA off / on | settings.md, The groups | video clips `gi_*`, `glass_*`, `fxaa_*` | fixture `cornell_rect`, video scenes, Apache-2.0; Poly Haven CC0 | a wipe per pair, 16 s (`before_after`) |
| `gallery/montage_randomisation.mp4` | nine worlds re-randomised every 2 s | domain_randomisation.md, How it works | video clip `dr` | Newton + USD lab: Poly Haven CC0, Menagerie Panda Apache-2.0 | draws and recompiles counted (`dr`) |
| `gallery/montage_batch_mask.mp4` | 64 worlds, finished episodes dimmed, the speed-up curve | robotics.md, Selected worlds only | video clip `mask` (+ its `mask_curve`) | Newton + USD lab: Poly Haven CC0, Menagerie Panda Apache-2.0 | `mask` |
| `gallery/montage_scene_tours.mp4` | Classroom, Old Attic, Lobby, ALab, one cut per bar | scenes.md, top; datagen.md | showcase clips `<scene>_master.mp4` + `<scene>.json` | Classroom: Christophe Seux CC0; Old Attic, Residential Lobby: NVIDIA; Canary Wharf: Poly Haven CC0; Netflix Animation Studios ALab Copyright 2025 Netflix, Inc. All rights reserved. | lower third per cut: name, ms per 4K frame, images/s at 512² × 64 (`scenes`) |
| `gallery/montage_daylight.mp4` | sunrise to sunset, shadows sweeping | scenes.md, Environment maps | `python examples/demos/daylight_timelapse.py --out daylight_sponza.mp4`; `--scene shadows --out daylight_shadows.mp4` | Intel New Sponza, CC BY 4.0; fixture `shadows`, Apache-2.0 | the two clips back to back, 12 s (`daylight`) |
| `gallery/montage_robotics.mp4` | G1, Go2, ANYmal C walking in the scenes, then 16 worlds | robotics.md, top | robot clips `<shot>_master.mp4` + `<shot>_record.json` | Unitree G1 / Go2: Unitree Robotics BSD-3-Clause; ANYmal C: ANYbotics AG BSD-3-Clause; policies: Newton Apache-2.0 | lower third per cut (`robots`) |

## Wave-6 Studio Photorealistic Showcase (`docs_v2`)

Rendered on NVIDIA RTX PRO 6000 Blackwell (`sm_120`) from `core-refactor @ 5c5bbd996` (+ `maps.py:681` `FastCoatMaterials` fix). Full-resolution lossless PNG masters and high-bitrate CRF-16 1080p MP4 masters are archived at:

- **Master Archive Bucket:** `hf://buckets/blanchon/raywarp-assets/docs_v2/` (`masters/stills/*.png`, `masters/videos/*.mp4`, `final_head_benchmarks.json`)

Committed copies under `docs/assets/` are web-optimized for instant GitHub rendering: WebP stills `< 350 KB`, H.264 `yuv420p +faststart` MP4s `< 2.5 MB`, and looping animated WebP previews `< 650 KB`.

### Upgraded Studio Stills (`12` stills)

| file | size (px) | web size | master (`docs_v2/masters/stills/`) | scene, lighting & credits |
| --- | --- | ---: | --- | --- |
| `readme/hero.webp` | 1920×1080 | 325 KB | `readme__hero.png` (2.9 MB) | 2×2 flagship showcase: Franka Panda sunlit atelier (`robot_interior`), Unitree G1 + Go2 in Blender Classroom (CC0), 64-world parallel RL DR batch, OpenPBR 1.1 optical glass studio |
| `concepts/recipes.webp` | 1920×540 | 283 KB | `concepts__recipes.png` (1.8 MB) | Intel New Sponza (CC BY 4.0): `FAST` (`1.50 ms · 665 FPS`), `BALANCED` (`3.56 ms · 281 FPS`), `BALANCED + Neural TSR 0.5×` (`1.56 ms · 641 FPS`), `QUALITY` (`5.40 ms · 185 FPS`) |
| `settings/recipes.webp` | 1920×540 | 213 KB | `settings__recipes.png` (1.6 MB) | Blender Classroom (Christophe Seux, CC0): 4-preset strip with measured `ms / FPS / VRAM` badges |
| `settings/tsr_compare_zoom.webp` | 1920×1080 | 307 KB | `settings__tsr_compare_zoom.png` (1.4 MB) | Intel New Sponza 1080p + 4× nearest-neighbor detail crops: `Native BALANCED TAA-16` (`281 FPS`) vs `Neural TSR 0.5×` (`641 FPS, 2.28×, 27.7 dB`) vs `Analytic TSR 0.5×` (`666 FPS, 2.37×, 23.7 dB`) |
| `settings/aa.webp` | 1920×820 | 111 KB | `settings__aa.png` (662 KB) | Sunlit Franka Panda atelier close-up + 3× zoom: `1 SPP (No AA)` \| `TAA-16` \| `Neural TSR 0.5×` \| `2×2 SPP` |
| `settings/gi.webp` | 1920×540 | 202 KB | `settings__gi.png` (1.5 MB) | Blender Classroom (CC0) at locked fixed EV 8.9: `Direct Only (GI Off)` vs `SVOPP Global Illumination On` |
| `settings/reflections.webp` | 1920×540 | 71 KB | `settings__reflections.png` (1.0 MB) | Poly Haven `marble_01` floor + chrome sphere, satin copper cylinder, cobalt torus (`canary_wharf_4k.hdr`): `Reflections Off` vs `2-Pass Compacted Reflections On` |
| `scenes/materials.webp` | 1920×1080 | 173 KB | `scenes__materials.png` (2.4 MB) | OpenPBR 1.1 studio gallery on Poly Haven `wood_table_001` & `concrete_floor_02` (`brown_photostudio_02_1k.hdr`): Brushed Gold, Anodized Titanium, Car-Paint Clearcoat, Royal Velvet Fuzz, Burley SSS Jade, Cobalt Ceramic, Satin Copper (F82), Oiled Oak (2K PBR) |
| `scenes/glass.webp` | 1920×1080 | 164 KB | `scenes__glass.png` (2.3 MB) | OpenPBR 1.1 optical glass on Poly Haven `oak_veneer_01` & `painted_plaster_wall` (`kloofendal_48d_partly_cloudy_puresky_1k.hdr`): Crystal IOR 1.52 orb & carafe, nested Amber Liquid IOR 1.36, Frosted GGX cylinder, Emerald/Ruby/Cobalt Beer-Lambert tumblers |
| `scenes/lights.webp` | 1920×420 | 42 KB | `scenes__lights.png` (714 KB) | 4-panel Poly Haven plaster & parquet architectural gallery: Golden-Hour Sun & Sky \| Soft LTC Rect & Disk Lights \| Real IES Architectural Sconces (`wallwash_2002.ies`, `bilateral_2019.ies`, `downlight_1995.ies`) \| Multi-Light Colored Gallery |
| `scenes/camera_models.webp` | 1920×420 | 159 KB | `scenes__camera_models.png` (1.2 MB) | Intel New Sponza from one camera mount: `Pinhole (60°)` \| `OpenCV Distortion` \| `180° Fisheye` \| `Double Sphere` |
| `robotics/outputs.webp` | 1920×1080 | 178 KB | `robotics__outputs.png` (1.0 MB) | 4×3 12-AOV perception & material showcase on moving Franka Panda sunlit atelier: `RGB`, `Depth`, `Normals`, `Instance Seg`, `Semantic`, `Albedo`, `Roughness`, `Metallic`, `Direct`, `Indirect GI`, `Shadow`, `Motion` |

### New Wave-6 1080p Edited Showcase Videos (`7` videos + animated WebPs)

| files (`docs/assets/gallery/`) | length | web MP4 | web WebP | master (`docs_v2/masters/videos/`) | content & credits |
| --- | ---: | ---: | ---: | --- | --- |
| `hero_showcase_reel.mp4` + `.webp` | 10.6 s | 2.36 MB | 481 KB | `hero_showcase_reel.mp4` (18.8 MB) | Flagship 5-cut montage reel: Franka sunlit atelier, Unitree G1 + Go2 locomotion, 16-world DR grid, dynamic Sponza daylight & SVOPP GI, 3×2 perception AOVs |
| `robot_atelier_action.mp4` + `.webp` | 8.0 s | 2.41 MB | 540 KB | `robot_atelier_action.mp4` (7.9 MB) | Articulated 7-DOF Franka Emika Panda (Apache-2.0) minimum-jerk pick-and-place on sunlit walnut-and-glass workbench with OpenPBR glass carafe/liquid, orbiting camera, and live SVOPP GI relight |
| `multi_robot_showcase.mp4` + `.webp` | 8.8 s | 2.35 MB | 474 KB | `multi_robot_showcase.mp4` (14.5 MB) | 3-scene crossfaded locomotion reel: Unitree G1 + Go2 in Blender Classroom (CC0), Unitree G1 + dual Go2 in Residential Lobby, ANYmal C + dual Go2 in Attic (Unitree/ANYbotics BSD-3-Clause; Newton policies Apache-2.0) |
| `configs_compare_1080p.mp4` + `.webp` | 7.0 s | 2.41 MB | 526 KB | `configs_compare_1080p.mp4` (32.1 MB) | Synchronized 2×2 Intel New Sponza flythrough comparing `FAST` (`644 FPS`), `BALANCED` (`274 FPS`), `BALANCED + Neural TSR 0.5×` (`617 FPS`), and `QUALITY` (`182 FPS`) |
| `dynamic_lighting_gi_1080p.mp4` + `.webp` | 7.0 s | 2.03 MB | 546 KB | `dynamic_lighting_gi_1080p.mp4` (17.1 MB) | Intel New Sponza sweeping golden-hour daylight + orbiting warm/cool practical lights with real-time SVOPP GI relight and zero-boiling soft shadows |
| `multicam_outputs_1080p.mp4` + `.webp` | 7.0 s | 0.91 MB | 456 KB | `multicam_outputs_1080p.mp4` (6.2 MB) | Synchronized 3×2 moving Franka Panda perception grid: `RGB Main` \| `Depth` \| `Normals` \| `Instance Seg` \| `Optical Flow` \| `RGB Overhead Cam` |
| `domain_randomisation_hq.mp4` + `.webp` | 7.0 s | 2.39 MB | 564 KB | `domain_randomisation_hq.mp4` (9.3 MB) | 4×4 (16-world) parallel photorealistic sunlit ateliers with live per-world material, roughness/metalness, HDRI yaw, light color/strength, and camera jitter randomization (`Recompiles: 0`) |
