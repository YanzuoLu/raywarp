"""`raywarp warmup`: compile and cache fixed inline fast kernels ahead of time.

  raywarp warmup [--device cuda:0] [--backend auto|optix|software] [--rich]

Compiles the fixed inline fast kernels into the local Warp and raywarp disk caches
(`~/.cache/warp`, `~/.cache/raywarp`) with timing output, useful for Docker images (`RUN raywarp
warmup`) or CI runners. Without `--rich`, warms the core 1-SPP opaque PBR kernels (`thin_fast` or
`sw_fast_pbr_*`); with `--rich`, also warms the reflection/glass/AOV companion kernels
(`thin_fast_rich` or `sw_fast_pbr_refl` + `sw_fast_pbr_glass` + `sw_fast_pbr_aov`).
"""

from __future__ import annotations

import argparse
import time
from typing import TYPE_CHECKING, Final

from raywarp.cli.common import Sub

if TYPE_CHECKING:
  import warp as wp

BACKENDS: Final = ("auto", "optix", "software")


def register(sub: Sub) -> None:
  """Adds `warmup`."""
  p = sub.add_parser(
    "warmup",
    help="compile and cache fixed inline fast kernels locally",
    description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  p.add_argument("--device", default="cuda:0", help="Warp device: cuda:0, cuda:N, or cpu (default: cuda:0)")
  p.add_argument(
    "--backend",
    default="auto",
    choices=list(BACKENDS),
    help="kernel backend to warm: auto, optix, or software (default: auto)",
  )
  p.add_argument(
    "--rich",
    action="store_true",
    help="also compile rich reflection/glass/AOV inline companion kernels",
  )
  p.set_defaults(run=run)


def _resolve_backend(backend: str, dev: wp.Device) -> str:
  """Resolves `backend` (`auto`, `optix`, `software`) for Warp device `dev`."""
  from raywarp.core.pipeline.platform.device import device_caps  # noqa: PLC0415

  caps = device_caps(dev)
  if backend == "auto":
    return "optix" if dev.is_cuda and caps.rt_cores and caps.optix.available else "software"
  if backend == "optix":
    if not dev.is_cuda:
      raise SystemExit(f"--backend optix requires a CUDA device, got {dev.alias!r}")
    if not caps.optix.available:
      reason = caps.optix.reason or "OptiX unavailable"
      raise SystemExit(f"--backend optix unavailable on {dev.alias}: {reason}")
  return backend


def _canonical_fast_bound() -> tuple[tuple[int, str], ...]:
  """Canonical bound-value words for a typical 1-SPP opaque pinhole `FAST` frame so `raywarp warmup`
  populates the exact OptiX module cache entry frame 1 uses (never `bound=()`)."""
  from raywarp.core.kernels.abi import toggles  # noqa: PLC0415
  from raywarp.core.kernels.wf_common import THIN_MESH, THIN_SINGLE_CAM, THIN_WORLD  # noqa: PLC0415
  from raywarp.core.trace.optix.device import thin_fast_programs  # noqa: PLC0415

  p = thin_fast_programs.FastLaunchParams()
  p.trace_flags = THIN_MESH | THIN_WORLD | THIN_SINGLE_CAM
  p.geo.bits = toggles.SHADOWS
  p.geo.bits2 = toggles.SHADOWS
  p.geo.rt.flags = toggles.SHADOWS
  p.geo.rt.shadow_samples = 1
  return thin_fast_programs.fast_bound_entries(p)


def _canonical_rich_bound(kind: str) -> tuple[tuple[int, str], ...]:
  """Canonical bound-value words for split lazy rich OptiX companion `kind`."""
  from raywarp.core.kernels.abi import toggles  # noqa: PLC0415
  from raywarp.core.kernels.wf_common import THIN_MESH, THIN_REFLECT, THIN_SINGLE_CAM, THIN_WORLD  # noqa: PLC0415
  from raywarp.core.trace.optix.device import thin_fast_rich_programs as tfrp  # noqa: PLC0415

  p = tfrp.RichLaunchParams()
  flags = THIN_MESH | THIN_WORLD | THIN_SINGLE_CAM | tfrp.RICH_TAA_MOTION
  if kind != tfrp.RICH_KIND_SPP:
    flags |= THIN_REFLECT
  p.trace_flags = flags
  p.spp = 2 if kind == tfrp.RICH_KIND_SPP else 1
  p.geo.bits = toggles.SHADOWS
  p.geo.bits2 = toggles.SHADOWS
  p.geo.rt.flags = toggles.SHADOWS
  p.geo.rt.shadow_samples = 1
  return tfrp.rich_bound_entries(p)


def _warm_optix(dev: wp.Device, *, rich: bool) -> list[tuple[str, float]]:
  """Compiles & caches the fixed OptiX PTX + modules (`thin_wavefront`, `thin_fast`, and
  optionally `--rich` companions) using real arch register caps and canonical bound words."""
  from raywarp.core.pipeline.platform.device import device_caps  # noqa: PLC0415
  from raywarp.core.trace.optix import context, thin_optix  # noqa: PLC0415
  from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs  # noqa: PLC0415

  ctx = context.device_context(dev)
  arch = device_caps(dev).arch
  timings: list[tuple[str, float]] = []

  # Overlap NVRTC PTX compilations across modules before creating OptiX driver modules.
  thin_optix.precompile_ptx(dev, "thin")
  thin_optix.precompile_ptx(dev, "fast")
  if rich:
    for kind in thin_fast_rich_programs.RICH_KINDS:
      thin_optix.precompile_ptx(dev, "rich", kind=kind)

  t0 = time.perf_counter()
  thin_optix._get_thin_ptx_and_module(ctx, dev)  # noqa: SLF001
  elapsed = time.perf_counter() - t0
  print(f"  thin_wavefront   {elapsed:6.2f}s", flush=True)
  timings.append(("thin_wavefront", elapsed))

  t0 = time.perf_counter()
  ptx = thin_optix._get_thin_fast_ptx(dev)  # noqa: SLF001
  fast_regs = thin_fast_programs.fast_max_registers(coated=False, arch=arch)
  thin_optix._get_thin_fast_module(  # noqa: SLF001
    ctx, dev, ptx, max_registers=fast_regs, bound=_canonical_fast_bound()
  )
  elapsed = time.perf_counter() - t0
  print(f"  thin_fast        {elapsed:6.2f}s", flush=True)
  timings.append(("thin_fast", elapsed))

  if rich:
    for kind in thin_fast_rich_programs.RICH_KINDS:
      t0 = time.perf_counter()
      rich_ptx = thin_optix._get_thin_fast_rich_ptx(dev, kind)  # noqa: SLF001
      prog = thin_fast_rich_programs.RICH_RAYGEN_BY_KIND[kind]
      rich_regs = thin_fast_rich_programs.rich_max_registers(
        program=prog,
        coated=False,
        reflections=kind != thin_fast_rich_programs.RICH_KIND_SPP,
        arch=arch,
      )
      thin_optix._get_thin_fast_rich_module(  # noqa: SLF001
        ctx, dev, rich_ptx, kind=kind, max_registers=rich_regs, bound=_canonical_rich_bound(kind)
      )
      elapsed = time.perf_counter() - t0
      label = f"thin_fast_{kind}"
      print(f"  {label:<16s} {elapsed:6.2f}s", flush=True)
      timings.append((label, elapsed))

  return timings


def _warm_software(dev: wp.Device, *, rich: bool) -> list[tuple[str, float]]:
  """Compiles & caches the fixed inline fast software Warp kernels for `dev` in parallel (a CUDA
  device's context is acquired on this thread first)."""
  from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

  import warp as wp  # noqa: PLC0415

  from raywarp.core.pipeline.platform.device import process_cores  # noqa: PLC0415
  from raywarp.core.trace.optix import thin_fast_software as tfs  # noqa: PLC0415
  from raywarp.core.trace.optix import thin_fast_software_rich as tfs_rich  # noqa: PLC0415
  from raywarp.core.trace.optix.thin_software import SW_FAST_BLOCK_DIM  # noqa: PLC0415

  targets: list[tuple[str, wp.Kernel]] = [
    ("sw_fast_pbr_prims", tfs.make_sw_fast_pbr(textures=False, has_meshes=False)),
    ("sw_fast_pbr_mesh", tfs.make_sw_fast_pbr(textures=False, has_meshes=True)),
    ("sw_fast_pbr_tex", tfs.make_sw_fast_pbr(textures=True, has_meshes=True)),
  ]
  if rich:
    targets.extend([
      ("sw_fast_pbr_refl", tfs_rich.make_sw_fast_pbr_refl()),
      ("sw_fast_pbr_glass", tfs_rich.make_sw_fast_pbr_glass()),
      ("sw_fast_pbr_aov", tfs_rich.make_sw_fast_pbr_aov()),
    ])

  def _compile_one(item: tuple[str, wp.Kernel]) -> tuple[str, float]:
    label, kernel = item
    t0 = time.perf_counter()
    wp.force_load(device=dev, modules=[kernel.module], block_dim=SW_FAST_BLOCK_DIM, max_workers=0)
    elapsed = time.perf_counter() - t0
    print(f"  {label:<18s} {elapsed:6.2f}s", flush=True)
    return (label, elapsed)

  if dev.is_cuda:
    # Warp acquires a device's primary context and makes its streams on the first read of its
    # context, without a lock: compile threads that each read it first at once could corrupt the
    # driver's state and abort the process. This thread reads it before any compile thread starts.
    _ = dev.context
  workers = max(1, min(len(targets), process_cores()))
  with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rw_warmup_sw") as pool:
    return list(pool.map(_compile_one, targets))


def run(args: argparse.Namespace) -> int:
  """Runs the kernel warmup and prints per-kernel and total timing."""
  import warp as wp  # noqa: PLC0415

  from raywarp.cache.paths import cache_dir  # noqa: PLC0415

  if str(args.device).startswith("cuda") and not wp.get_cuda_device_count():
    raise SystemExit(f"device {args.device!r} requested, but no CUDA GPU is available (use --device cpu)")
  dev = wp.get_device(args.device)
  backend = _resolve_backend(args.backend, dev)
  t_total = time.perf_counter()
  print(f"raywarp warmup: device={dev.alias} backend={backend} rich={args.rich}", flush=True)
  if backend == "optix":
    _warm_optix(dev, rich=args.rich)
  else:
    _warm_software(dev, rich=args.rich)
  total = time.perf_counter() - t_total
  print(f"done in {total:.2f}s (warp cache: {wp.config.kernel_cache_dir or 'off'}, raywarp cache: {cache_dir() or 'off'})")
  return 0
