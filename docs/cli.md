# Command line

In short: `raywarp` provides shell commands to inspect the machine (`info`), pre-warm local kernel caches (`warmup`), manage disk caches (`cache`), convert or bake scenes (`convert`, `prepare`), record video (`record`), and launch the interactive browser viewer (`view`). The Python API remains the primary interface.

## Quick start

```bash
raywarp info                                                    # GPU, driver, OptiX, Warp, caches
raywarp warmup --rich                                           # compile & cache inline fast + rich kernels
raywarp record robot/scene.xml robot.mp4 --worlds 16 --size 512x512
raywarp convert helmet.glb helmet.usdc && raywarp prepare helmet.usdc
raywarp view helmet.rayw                                        # prints the viewer's URL
```

`raywarp COMMAND --help` lists every option. In a source checkout without the console script installed, run `python -m raywarp.cli COMMAND`. Each subcommand imports only the extras needed for the format it reads (`mujoco` for MJCF, `usd` for USD, `gltf` for glTF; [install](install.md)).

## Commands

| command | what |
| --- | --- |
| `raywarp info [--device cuda]` | prints the GPU, compute capability, RT cores, NVIDIA driver, OptiX status, Warp version, the traversal `"auto"` picks, and cache paths |
| `raywarp warmup [--device cuda:0 --backend auto\|optix\|software --rich]` | compiles and caches `thin_wavefront`, `thin_fast`, post kernels (`fxaa`, `tsr`, `decals`), and (with `--rich`) `rich_refl` / `K030` `rich_glass` / `rich_spp` (or parallelized `sw_fast_pbr_*`) with canonical bound words and per-arch register caps into `~/.cache/raywarp` and `~/.cache/warp` |
| `raywarp profile [SCENE \| --diff A.json B.json \| --ptx]` | profiles per-stage timings, feature attribution (`--attribute`), deduplicated VRAM, PTX spills (`--ptx`), CUDA graph host overhead (`--graph`), Chrome/Perfetto traces (`--chrome-trace`), and before/after diffs ([profiling](profiling.md)) |
| `raywarp view [SCENE ...] [--scenes-dir DIR]` | launches the [web viewer](#web-viewer) for `.rayw`, USD, glTF, and MJCF files |
| `raywarp record SCENE OUT.mp4 [--frames 150 --fps 30 --size 1024x576 --worlds 1 --orbit 360 --settings default\|fast]` | renders an MP4 with the camera orbiting the scene's opening view; multiple worlds render as a mosaic ([recording](recording.md)) |
| `raywarp convert IN.gltf OUT.usdc` | converts a glTF 2.0 asset (`.gltf` / `.glb`) to a USD stage (`.usd` / `.usda` / `.usdc`) for external USD tools (needs `raywarp[gltf,usd]`; direct loading via `rw.formats.gltf.load` reads glTF directly without USD) |
| `raywarp convert IN.glb OUT_DIR/NAME.xml [--scale S --normalize SIZE]` | converts a glTF asset to a visual-only MJCF model with meshes and textures beside it (needs `raywarp[gltf,mujoco]`) |
| `raywarp prepare IN.usd [-o OUT.rayw]` | bakes a USD stage into a `.rayw` binary scene file that `rw.Scene.load` maps in milliseconds |
| `raywarp cache info` | prints `$RAYWARP_CACHE_DIR` and the size of each local cache |
| `raywarp cache prune --max-gb N` | LRU-prunes bakes, textures, PTX, conversions, `.rayw`, `mdl/*.npy`, and `code-*.json` until the cache fits ([disk caches](performance.md#disk-caches)) |

## `raywarp warmup`

`raywarp warmup` compiles the fixed inline fast kernels ahead of time and prints per-kernel and total compile duration. This is designed for Docker images (`RUN raywarp warmup`), CI runners, and fresh GPU nodes so the first training run starts immediately from disk caches:

```bash
raywarp warmup                        # core 1-SPP opaque pinhole kernels (thin_fast or sw_fast_pbr_*)
raywarp warmup --rich                 # also compiles rich_refl / rich_glass / rich_spp (or sw_fast_pbr_refl / glass)
raywarp warmup --backend software     # force Software BVH warmup on an RT-core GPU or H100/H200
```

## Web viewer

`raywarp view` serves an interactive viewer from the GPU machine. Pick a scene, change any setting live, fly around, and inspect frame times and kernel activity.

```bash
pip install "raywarp[viewer,usd,gltf,mujoco]"
raywarp view office.usd robot/scene.xml helmet.glb --scenes-dir ~/scenes   # any .rayw / USD / glTF / MJCF
# raywarp viewer: http://127.0.0.1:8080/?token=...
#   device cuda:0 (NVIDIA RTX PRO 6000 ..., sm_120), Warp 1.18.0, traversal optix
```

The server listens on loopback and prints a URL containing a session token. From a laptop, forward the port over SSH and open that URL locally:

```bash
ssh -N -L 8080:127.0.0.1:8080 user@gpu-host     # then open http://127.0.0.1:8080/?token=... on the laptop
```

What the viewer provides:

- **Scenes.** The built-in demo, any files or directories passed on the command line, or any path typed into the UI. Failed loads are reported cleanly while keeping the current scene active.
- **Settings.** Every `RenderSettings` field, grouped identically to `rw.RenderSettings`, starting from `BALANCED` (default) or `rw.FAST` (`--base fast`). Changed fields are highlighted with their kind: `R` (runtime), `B` (runtime, re-bakes GI/light grid), or `K` (kernel dispatch change). Changes apply cleanly between frames.
- **Views.** Switch live between `rgb`, `depth`, `normal`, `albedo`, `seg`, `roughness`, `metallic`, `motion`, and more without recompiling.
- **Camera.** Drag to orbit/look, `W A S D` to move, `Q` / `E` down / up, `Shift` to sprint, scroll wheel to adjust speed, `H` to reset to the scene's opening view. FOV and resolution live in the side panel.
- **Live compile & module status.** The status bar reports kernel compiles, OptiX PTX builds, and OptiX module instantiations live. Once warm, steady-state frame rendering and setting tweaks show `0` compiles. First-time lazy module loads (e.g. entering a glass scene for the first time on a cold machine) show progress in the status bar while streaming resumes automatically once ready.
- **Background warm.** After opening a scene, the viewer warms nearby configurations in the background (`Renderer.warm(..., nearby=...)`) while frames keep streaming.

| flag | effect |
| --- | --- |
| `--device cuda:1` | target Warp device |
| `--port 0` | bind any free port (default `8080`) |
| `--size 1280x720` | initial viewport resolution |
| `--base fast` | start from `rw.FAST` instead of default |
| `--warm N` | maximum background modules to warm ahead (`0` disables) |
| `--host 0.0.0.0` | listen on all interfaces (prefer SSH port forwarding) |
| `--no-token` | disable the session token |

Frames stream as JPEGs over one WebSocket on the same port. Throughput tracks the renderer and link bandwidth rather than round-trip latency.

## See also

- [Install](install.md): extras, supported GPUs, and `raywarp warmup`
- [Recording video](recording.md): `raywarp record` and GPU NVENC recording from Python
- [Performance and kernels](performance.md): split-PTX architecture, caches, and first frames
- [Profiling and bottleneck analysis](profiling.md): `Renderer.profile`, `raywarp profile`, attribution, VRAM, and diffs
- [Scenes](scenes.md): supported scene formats and material mapping
