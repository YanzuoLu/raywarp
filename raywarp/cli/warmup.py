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


def _warm_optix(dev: wp.Device, *, rich: bool) -> list[tuple[str, float]]:
  """Compiles & caches the fixed inline fast OptiX PTX + module(s) for `dev`."""
  from raywarp.core.trace.optix import context, thin_optix  # noqa: PLC0415

  ctx = context.device_context(dev)
  timings: list[tuple[str, float]] = []

  t0 = time.perf_counter()
  ptx = thin_optix._get_thin_fast_ptx(dev)  # noqa: SLF001
  thin_optix._get_thin_fast_module(ctx, dev, ptx)  # noqa: SLF001
  elapsed = time.perf_counter() - t0
  print(f"  thin_fast        {elapsed:6.2f}s", flush=True)
  timings.append(("thin_fast", elapsed))

  if rich:
    from raywarp.core.trace.optix.device import thin_fast_rich_programs  # noqa: PLC0415

    for kind in thin_fast_rich_programs.RICH_KINDS:
      t0 = time.perf_counter()
      rich_ptx = thin_optix._get_thin_fast_rich_ptx(dev, kind)  # noqa: SLF001
      thin_optix._get_thin_fast_rich_module(ctx, dev, rich_ptx, kind=kind)  # noqa: SLF001
      elapsed = time.perf_counter() - t0
      label = f"thin_fast_{kind}"
      print(f"  {label:<16s} {elapsed:6.2f}s", flush=True)
      timings.append((label, elapsed))

  return timings


def _warm_software(dev: wp.Device, *, rich: bool) -> list[tuple[str, float]]:
  """Compiles & caches the fixed inline fast software Warp kernels for `dev`."""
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

  timings: list[tuple[str, float]] = []
  for label, kernel in targets:
    t0 = time.perf_counter()
    kernel.module.load(dev, block_dim=SW_FAST_BLOCK_DIM)
    elapsed = time.perf_counter() - t0
    print(f"  {label:<18s} {elapsed:6.2f}s", flush=True)
    timings.append((label, elapsed))
  return timings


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
