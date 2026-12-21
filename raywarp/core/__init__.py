"""The GPU core, by pipeline stage (packages only). Device code (the kernel-code packages,
`build.kernel_cache.kernel_code`): `trace.rays`, `trace.accel`, `trace.optix.device` (getting
hits), `shade` (lighting a hit: materials, lights, shadows, GI, AO, environment), `post.exposure`,
`post.grading`, `post.display`, `post.temporal` (the image after the hit), `kernels` (the
megakernel assembly and its ABI). Host code: `trace` (the trace backends, OptiX's host side),
`post.aa`, `post.sensor` (plain Warp passes), `outputs` (render outputs, ground truth, point
clouds, camera export), `pipeline` (`Renderer`, frames, bakes, the GPU scene and its upload,
textures, per-world tables, Warp platform), `build` (kernel variants, the prebuilt kernel cache).
Modules are imported by path; the public names are re-exported by `raywarp`.
"""

from __future__ import annotations

import warp as wp

from raywarp.core.build.kernel_cache import deploy as _deploy

# Prefer precompiled `.cubin` over `.ptx` for regular Warp CUDA modules unless the caller already
# configured `wp.config.cuda_output`: Warp 1.18 otherwise defaults to `.ptx` when driver >= toolkit
# (e.g. Blackwell sm_120), forcing ~57 s of driver `ptxas` JIT on fresh-process warm `(cached)`
# loads (e.g. `wf_primary_full`). OptiX AOT PTX explicitly passes `use_ptx=True`, and Warp falls
# back to PTX automatically on any GPU without cubin support.
if wp.config.cuda_output is None:
  wp.config.cuda_output = "cubin"
# Before any kernel module is imported: a kernel image named by `RAYWARP_KERNEL_IMAGE` serves
# every module load, and nothing compiles (`build/kernel_cache/deploy.py`).
_deploy.deploy_from_environment()

from raywarp.core.pipeline.platform import module_lock as _module_lock  # noqa: E402 (after the image)

# Before any kernel of the core loads: Warp's module loads are made safe across threads.
_module_lock.install()
