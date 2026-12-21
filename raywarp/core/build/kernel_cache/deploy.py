"""Running a process on a kernel image (`image.py`) and never compiling.

`deploy(image)` checks the image's key against this process and every file against its listing
(a missing, extra or changed file fails), points Warp's kernel cache at the image, turns the
driver's PTX JIT off, and replaces Warp's module compile (`Module._compile`) and its compilers: a
module variant the image holds loads from it, any other raises `MissingKernel` naming the module,
its hash, block size and the image. Nothing is written, and nothing loads until a launch needs it.

A caller that built the image with its own kernel modules (`software.build(modules=...)`) declares
them: `deploy(image, modules=...)` checks the names against the image's and each one's source
against the key, and that the image holds each one's kernels. `raywarp.core` deploys the image
`RAYWARP_KERNEL_IMAGE` names, with the adapter files `RAYWARP_KERNEL_ADAPTER` lists
(os.pathsep-separated) and the image's own module names, before any kernel module is imported.
`counters`, `loaded` and `capture_loads` report what the image served.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Final, final

from raywarp.core.build.kernel_cache import image as image_lib
from raywarp.core.build.kernel_cache.image import ImageError, Manifest

IMAGE_ENV: Final = "RAYWARP_KERNEL_IMAGE"
ADAPTER_ENV: Final = "RAYWARP_KERNEL_ADAPTER"
# Set before CUDA initializes: no PTX JIT, no JIT cache writes.
DRIVER_ENV: Final = {"CUDA_DISABLE_PTX_JIT": "1", "CUDA_CACHE_DISABLE": "1"}


class MissingKernel(ImageError):
  """A Warp module variant the deployed kernel image lacks (the process would compile it)."""


@final
class _Deployed:
  """The image this process runs on, and what it served."""

  def __init__(self, image: Path, manifest: Manifest, warp_dir: Path) -> None:
    self.image = image
    self.manifest = manifest
    self.warp_dir = warp_dir
    self.lock = threading.Lock()
    self.counts = {"served": 0, "refused": 0, "compiler_calls": 0, "loads": 0, "loads_capturing": 0, "deploy_ms": 0}
    self.loaded: list[str] = []
    self.capture_loads: list[str] = []


_DEPLOYED: list[_Deployed] = []


def deployed() -> Manifest | None:
  """The manifest of the image this process runs on (None: it compiles as usual)."""
  return _DEPLOYED[0].manifest if _DEPLOYED else None


def _current() -> _Deployed:
  if not _DEPLOYED:
    raise ImageError("no kernel image is deployed")
  return _DEPLOYED[0]


def counters() -> dict[str, int]:
  """What the deployed image did so far: module variants `served` from it, `refused` (raised
  `MissingKernel`), Warp `compiler_calls` reached (always refused), CUDA module `loads`, the loads
  while the device was capturing a graph (`loads_capturing`), and the milliseconds `deploy` took
  (`deploy_ms`: the key and file checks)."""
  d = _current()
  with d.lock:
    return dict(d.counts)


def loaded() -> list[str]:
  """The module directories loaded from the deployed image so far, in load order."""
  d = _current()
  with d.lock:
    return list(d.loaded)


def capture_loads() -> list[str]:
  """The module directories loaded while the device was capturing a graph, in load order."""
  d = _current()
  with d.lock:
    return list(d.capture_loads)


def adapter_files() -> list[Path]:
  """The adapter files `ADAPTER_ENV` lists."""
  return [Path(p) for p in os.environ.get(ADAPTER_ENV, "").split(os.pathsep) if p]


def deploy(image: Path, *, adapter: Sequence[Path] = (), modules: Sequence[str] = ()) -> Manifest:
  """Runs this process on kernel image `image` (see the module doc); call before any Warp module
  loads and before Warp initializes CUDA. `modules`: the caller kernel modules the process
  declares (none: the image's own, as recorded).

  Raises:
    ImageError: the image is damaged or built for another key or other caller modules, CUDA was
      initialized first, or another image is deployed.
  """
  import warp as wp  # noqa: PLC0415
  from warp._src import build as warp_build  # noqa: PLC0415
  from warp._src import context as warp_context  # noqa: PLC0415

  start = time.perf_counter()
  image = image.resolve()
  if _DEPLOYED:
    if _DEPLOYED[0].image != image:
      raise ImageError(f"kernel image {_DEPLOYED[0].image} is deployed already; cannot switch to {image}")
    _check_declared(_DEPLOYED[0].manifest, modules)
    return _DEPLOYED[0].manifest
  if warp_context.runtime is not None and any(os.environ.get(k) != v for k, v in DRIVER_ENV.items()):
    raise ImageError("Warp initialized CUDA before the kernel image was deployed: the driver's PTX JIT stays on")
  os.environ.update(DRIVER_ENV)
  manifest = image_lib.read(image)
  _check_declared(manifest, modules)
  image_lib.check_files(image, manifest)
  wp.config.kernel_cache_dir = str(image / image_lib.WARP_DIR)
  if warp_context.runtime is None:
    wp.init()
  else:
    warp_build.init_kernel_cache(wp.config.kernel_cache_dir)
  wrong = image_lib.mismatches(manifest.key, image_lib.process_key(adapter=adapter, modules=manifest.modules))
  if wrong:
    raise ImageError(f"kernel image {image} ({manifest.digest}) was built for another key: " + "; ".join(wrong))
  warp_dir = Path(str(wp.config.kernel_cache_dir))
  if warp_dir != image_lib.warp_root(image):
    raise ImageError(f"Warp's kernel cache resolved to {warp_dir}, not the image's {image_lib.warp_root(image)}")
  deployed_image = _Deployed(image, manifest, warp_dir)
  deployed_image.counts["deploy_ms"] = round((time.perf_counter() - start) * 1000)
  _DEPLOYED.append(deployed_image)
  _install(warp_context, warp_build)
  return manifest


def _check_declared(manifest: Manifest, modules: Sequence[str]) -> None:
  """Checks declared caller `modules` (none: nothing declared) against `manifest`'s, and that it
  holds kernels of each of its own.

  Raises:
    ImageError: other names, or a module without entries.
  """
  if modules and tuple(sorted(set(modules))) != manifest.modules:
    raise ImageError(
      f"kernel image ({manifest.digest}) holds the caller modules {list(manifest.modules)}, "
      f"this process declares {sorted(set(modules))}"
    )
  sources = {e.source for e in manifest.entries.values()}
  absent = [name for name in manifest.modules if name not in sources]
  if absent:
    raise ImageError(f"kernel image ({manifest.digest}) declares modules {absent} without their kernels")


def deploy_from_environment() -> Manifest | None:
  """Deploys the image `IMAGE_ENV` names with the adapter files `ADAPTER_ENV` lists (None: unset or
  empty, the process compiles as usual)."""
  name = os.environ.get(IMAGE_ENV)
  if not name:
    return None
  return deploy(Path(name), adapter=adapter_files())


def _install(warp_context: ModuleType, warp_build: ModuleType) -> None:
  """Replaces Warp's module compile, its compilers and its CUDA module loader (see `deploy`)."""
  module_cls = warp_context.Module
  warp_compile = module_cls._compile  # noqa: SLF001
  warp_load_cuda = warp_build.load_cuda
  d = _DEPLOYED[0]

  def _compile(  # noqa: PLR0913  # Warp's `Module._compile`
    self: warp_context.Module,
    device: object = None,
    output_dir: str | os.PathLike[str] | None = None,
    output_name: str | None = None,
    output_arch: int | None = None,
    use_ptx: bool | None = None,
    options: dict[str, object] | None = None,
  ) -> bool:
    del device, output_arch, use_ptx
    block_dim = int((options or self.options)["block_dim"])
    ident = self.get_module_identifier(block_dim=block_dim)
    full = self.get_module_hash(block_dim).hex()
    entry = d.manifest.entries.get(ident)
    served = (
      entry is not None
      and entry.hash == full
      and output_name in entry.files
      and output_dir is not None
      and Path(output_dir) == d.warp_dir / ident
    )
    with d.lock:
      d.counts["served" if served else "refused"] += 1
    if not served:
      raise MissingKernel(
        f"kernel image {d.image} ({d.manifest.digest}, {d.manifest.key.get('arch')}) has no Warp module "
        f"{self.name!r} at block_dim={block_dim} with hash {full} ({ident}/{output_name}): rebuild the image "
        "for this raywarp"
      )
    return False

  def _refuse(*_args: object, **_kwargs: object) -> None:
    with d.lock:
      d.counts["compiler_calls"] += 1
    raise ImageError(f"Warp's compiler was called with kernel image {d.image} deployed")

  def _load_cuda(binary_path: str, device: warp_context.Device) -> object:
    name = Path(binary_path).parent.name
    with d.lock:
      d.counts["loads"] += 1
      d.loaded.append(name)
      if device.is_capturing:
        d.counts["loads_capturing"] += 1
        d.capture_loads.append(name)
    return warp_load_cuda(binary_path, device)

  _compile.__doc__ = warp_compile.__doc__
  module_cls._compile = _compile  # noqa: SLF001
  warp_build.build_cuda = _refuse
  warp_build.build_cpu = _refuse
  warp_build.load_cuda = _load_cuda
