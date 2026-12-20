# Install

In short: install Raywarp with the extras for your simulator or scene format, check the GPU with `raywarp info`, and optionally warm the local kernel cache once with `raywarp warmup`. Every GPU kernel is 100% pure-Python NVIDIA Warp compiled locally and cached on disk—there are no external kernel downloads or opaque binary packs.

## Quick start

```bash
pip install "raywarp[newton,usd]"   # Python >= 3.12; Newton models and USD stages
raywarp info                        # GPU, driver, OptiX, Warp and local cache paths
raywarp warmup                      # optional: compile & cache core inline fast kernels ahead of time
```

`raywarp info` ([CLI](cli.md)) prints the GPU, compute capability, RT cores, NVIDIA driver, OptiX availability, Warp release, the traversal `"auto"` picks, and the local cache directories (`~/.cache/raywarp` and `~/.cache/warp`).

## Extras

| command | adds |
| --- | --- |
| `pip install raywarp` | the core (`warp-lang>=1.18,<1.21` and `numpy`) |
| `pip install "raywarp[newton]"` | Newton scenes (`newton[sim]>=1.8`), Pillow, and `SensorCamera` / headless viewer drop-ins |
| `pip install "raywarp[usd]"` | USD stages (`usd-core`, `pillow`, `materialx==1.39.5`, `openexr>=3.3`) |
| `pip install "raywarp[mujoco]"` | MuJoCo Warp scenes (`mujoco>=3.17`, `mujoco-warp>=3.17`) and mjlab |
| `pip install "raywarp[gltf]"` | Direct glTF 2.0 / GLB loading (`pillow` only—no `usd-core` required unless calling `gltf.stage`) |
| `pip install "raywarp[viewer]"` | the web viewer's image encoding (`pillow`) |
| `pip install "raywarp[video]"` | NVENC recording from device memory (`pynvvideocodec`; Linux, Windows) |
| `pip install "raywarp[meshopt]"` | load-time mesh simplification (`fast-simplification>=0.1.7` for `MeshLod`) |
| `pip install "raywarp[all]"` | all of the above |

The wheel bundles the NVIDIA OptiX SDK headers and the MDL SDK (`cp312-abi3` wheels: Linux x86_64 manylinux_2_28, Linux aarch64 manylinux_2_31, macOS arm64). MaterialX publishes no Linux aarch64 wheel, so there `raywarp[usd]` builds it from source: a C++ compiler, the X11 / OpenGL headers and Doxygen (`apt install build-essential libx11-dev libxt-dev libgl-dev doxygen`), about 3 minutes. Recording also uses the `ffmpeg` CLI on `PATH` ([recording](recording.md)).

## Supported GPUs

Any NVIDIA GPU with a driver serving **OptiX 9.0** (R580 or newer) runs the hardware RT-core path (`optix`). Data-center GPUs without RT cores and CPUs run the optimized **Software BVH** inline-fast + wavefront path (`software`). Both paths are pure-Python NVIDIA Warp kernels compiled on first use and cached locally.

| architecture | GPUs | traversal (`"auto"`) | kernel cache & arch tuning |
| --- | --- | --- | --- |
| `sm_75` | Tesla T4, RTX 20 | OptiX (1st-gen RT) | AST-scoped PTX + OptiX cache (`~/.cache/raywarp`) |
| `sm_80` | A100 | Software BVH (no RT cores) | Warp cache (`~/.cache/warp`), `block_dim=256` full L1 |
| `sm_86` | A10G, A40, RTX 30 | OptiX (2nd-gen RT) | AST-scoped PTX + OptiX cache (`~/.cache/raywarp`) |
| `sm_89` | L4, L40S, RTX 40 | OptiX (3rd-gen RT) | AST-scoped PTX + `96/128`-reg arch tuning (`+19.1%` / `+13.4%`) |
| `sm_90` | H100, H200 | Software BVH (no RT cores) | Warp cache (`~/.cache/warp`), `block_dim=256` full L1 (`+26.1%`) |
| `sm_120` | RTX PRO 6000 Blackwell, RTX 50 | OptiX (4th-gen RT) | AST-scoped PTX + `64/96`-reg arch tuning (`+4.95%`) |

`performance.traversal="auto"` (the default) picks OptiX on GPUs with RT cores and Software BVH everywhere else (A100, H100, H200, CPU, and dim-1 flex curve scenes). Both paths support the full feature set. There is no silent fallback: if OptiX cannot run on an RT-core GPU, the renderer raises and names the cause ([OptiX and Software BVH](performance.md#optix-and-non-rtx-software-bvh)). OptiX ships inside the NVIDIA driver, so nothing extra needs to be installed.

## Pure-Python Warp JIT & `raywarp warmup`

![Pure-Python Warp JIT compilation and source-hashed PTX caching](img/kernels.svg)

Raywarp compiles its fixed split-PTX OptiX modules and Software BVH kernels directly from Python using NVIDIA Warp's JIT (`NVRTC`), then caches them on disk keyed by a source-code content hash:

- **OptiX PTX & modules:** `$RAYWARP_CACHE_DIR/ptx/` (AST-scoped `program_digest(scope)` keys — comments, formatting, and plain-Warp post edits never bust PTX) and `$RAYWARP_CACHE_DIR/optix/` (POSIX `flock`-safe OptiX driver module cache).
- **Warp device kernels:** `~/.cache/warp` (`wp.config.kernel_cache_dir`, transitive callee tracking).
- **Zero steady-state recompile:** once cached, switching scenes, resolutions, `>16.7M`-thread multi-chunk world counts, cameras, `PerWorld` tables, 18 AOVs, or settings within a tier triggers **0 recompiles**.

### The kernel store

A cold compile is slow: NVRTC takes 50–265 s on each rich OptiX PTX (single-threaded), and the first
frame's Warp modules 25–40 s. So each release publishes its prebuilt kernels: every OptiX PTX variant
(`sm_75`, `sm_80`, `sm_86`, `sm_89`; newer GPUs use `sm_89` PTX) and the Warp module binaries of the
common scenes on T4, A10G, L4, A100, H200 and RTX PRO 6000, for the Warp version the release pins
(1.20.1 for 0.4.1; another Warp version compiles its modules locally).
On a cache miss raywarp downloads a kernel's exact build from the store into the local caches
instead of compiling it; whatever the store lacks (another Warp version, a scene's own modules, an
edited kernel) compiles locally as before. Only the OptiX modules, which the driver builds, always
compile on a fresh machine.

First frame of the living room (1080p, `BALANCED`) in fresh caches, Warp 1.20.1, raywarp 0.4.1
(`Renderer()` + first frame; the steady frame and the image are unchanged):

| GPU | path | without the store | with the store |
| --- | --- | --- | --- |
| T4 (`sm_75`) | OptiX | 16.6 s + 337.0 s | 4.7 s + 12.2 s |
| A10G (`sm_86`) | OptiX | 16.5 s + 303.5 s | 4.5 s + 9.9 s |
| L4 (`sm_89`) | OptiX | 18.8 s + 229.8 s | 4.0 s + 9.2 s |
| RTX PRO 6000 (`sm_120`) | OptiX | 13.3 s + 253.0 s | 3.7 s + 10.4 s |
| A100 (`sm_80`) | Software BVH | 5.4 s + 568.6 s | 6.5 s + 6.7 s |
| H200 (`sm_90`) | Software BVH | 4.0 s + 528.6 s | 4.3 s + 3.7 s |

What remains on OptiX GPUs is the driver's OptiX module creation. The store holds the Warp modules
of the living room, coffee shop, kitchen, classroom and ALab scenes; another scene may need a few
modules of its own (Software BVH GPUs specialise their trace kernels per scene: minutes each).

- **Default:** `https://huggingface.co/buckets/blanchon/raywarp-assets/resolve/kernels/<release>`.
  The package pins the sha256 of each of the release's file lists and every file's sha256 is
  checked, so a store that changed under a release raises an error instead of loading.
- **`RAYWARP_KERNEL_STORE=<url>`:** another store with the same layout (a mirror, an internal
  bucket); it is not pinned.
- **`RAYWARP_KERNEL_STORE=""`:** off, every kernel compiles locally.
- **Offline:** one `raywarp: the kernel store is unreachable` notice, then every kernel compiles
  locally.

### Warming a machine, container, or CI runner

Run `raywarp warmup` once per GPU architecture (for example in a container image build step or cluster bootstrap) so training jobs start immediately from warm caches:

```bash
raywarp warmup                        # warms core 1-SPP inline fast kernels for cuda:0 (auto backend)
raywarp warmup --rich                 # also warms rich reflection / glass / multi-SPP companion kernels
raywarp warmup --backend software     # explicitly warm Software BVH kernels (e.g. on H100 / H200)
raywarp warmup --device cpu           # warm CPU kernels for headless CI / debugging
```

For offline or air-gapped compute nodes, run `raywarp warmup --rich` on a node with the same GPU architecture and driver, then mount or copy `$RAYWARP_CACHE_DIR` (default `~/.cache/raywarp`) and `~/.cache/warp` onto the workers. No network access is ever required at render time.

## CPU

Every feature runs unchanged on Warp's CPU device (`wp.ScopedDevice("cpu")`), with images within a few 1/255 of the GPU (63+ dB PSNR). It is meant for debugging and tests rather than high-throughput training ([performance](performance.md#running-on-the-cpu)).

## From source

```bash
git clone https://github.com/julien-blanchon/raywarp && cd raywarp
uv sync --all-extras   # the native build hook fetches the pinned OptiX headers and MDL SDK
```

## See also

- [Quickstart](quickstart.md): render your first batch
- [Performance and kernels](performance.md): split-PTX architecture, warm starts, and disk caches
- [Command line](cli.md): `raywarp info`, `raywarp warmup`, `raywarp cache`, `raywarp view`
- [Developer guide](DEVELOPMENT.md): repo layout, tests, and kernel architecture
