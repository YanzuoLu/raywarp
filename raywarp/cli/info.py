"""`raywarp info`: the environment check: the GPU (name, compute capability, RT cores), the NVIDIA
driver, OptiX, the Warp release, the traversal `traversal="auto"` picks, and the local cache
directories.
"""

from __future__ import annotations

import argparse

from raywarp.cli.common import Sub


def register(sub: Sub) -> None:
  """Adds `info`."""
  p = sub.add_parser("info", help="check the environment: GPU, driver, OptiX, Warp, caches", description=__doc__)
  p.add_argument("--device", default="cuda", help="Warp device (default: cuda)")
  p.set_defaults(run=run)


def _detect_arch(device: str) -> int:
  """The SM version of Warp device `device` (0: CPU or no CUDA device)."""
  import warp as wp  # noqa: PLC0415

  if device.startswith("cuda") and not wp.get_cuda_device_count():
    return 0
  found = wp.get_device(device)
  return int(found.arch) if found.is_cuda else 0


def run(args: argparse.Namespace) -> int:
  """Prints the environment check."""
  import warp as wp  # noqa: PLC0415

  from raywarp.cache.paths import cache_dir  # noqa: PLC0415
  from raywarp.core.build.kernel_cache.local_cache import driver_version  # noqa: PLC0415
  from raywarp.core.pipeline.platform.device import has_rt_cores  # noqa: PLC0415

  arch = _detect_arch(args.device)
  print(f"warp           {wp.config.version}")
  if not arch:
    print("device         CPU (no CUDA device): the software traversal; kernels compile on first use")
    return 0
  device = wp.get_device(args.device)
  rt = has_rt_cores(arch)
  optix = _optix_reason()
  print(f"device         {device.alias}: {device.name}, compute capability {arch // 10}.{arch % 10} (sm_{arch})")
  print(f"driver         {driver_version() or 'unknown'}")
  print(f"RT cores       {'yes' if rt else 'no'}")
  print(f"OptiX          {'available' if optix is None else f'unavailable: {optix}'}")
  print(f"traversal      auto -> {'optix' if rt and optix is None else 'software'}")
  print(f"raywarp cache  {cache_dir() or 'off (caching disabled)'}")
  print(f"warp cache     {wp.config.kernel_cache_dir or 'off'}")
  return 0


def _optix_reason() -> str | None:
  """Why OptiX cannot run on this machine (None: it can): a software-only install, the driver's
  OptiX ABI and the bundled headers."""
  from raywarp import _native as native  # noqa: PLC0415

  if not native.NATIVE:
    return native.SOFTWARE_ONLY
  from raywarp.core.trace.optix import api  # noqa: PLC0415
  from raywarp.core.trace.optix.device import intrinsics  # noqa: PLC0415

  reason = api.unavailable_reason()
  if reason is not None:
    return reason
  inc = intrinsics.include_dir()
  return (
    f"the bundled OptiX SDK headers are missing ({intrinsics.INCLUDE_DIR})" if inc is None else intrinsics.headers_reason(inc)
  )
