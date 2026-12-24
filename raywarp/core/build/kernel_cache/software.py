"""Every Warp kernel of raywarp's software renderer, compiled ahead of time into a kernel image
(`image.py`). The installed package is the source: its root is `raywarp.__file__`'s directory, and
nothing else (a repository, the current directory, a remote store) is read.

  python -m raywarp.core.build.kernel_cache.software plan [--out PLAN.json] [--reverse]
  python -m raywarp.core.build.kernel_cache.software build OUT [--device cuda:0] [-j N]
      [--adapter FILE]... [--commit NAME=SHA]...
  python -m raywarp.core.build.kernel_cache.software verify IMAGE

(`tools/release/software_kernels.py` is the same command line.)

The set: every Warp module raywarp defines outside `EXCLUDED`, each at the block sizes its
kernels launch with, in two states. After importing every module that defines kernels (state 0:
the shared modules as their module-level kernels make them), and after calling every kernel
factory of `FAMILIES` over its domain (state 1: the `module="unique"` modules the factories make,
and the shared modules a factory adds a kernel to). A factory's domain is the product of its
parameters' values, its arguments legalized as at run time: the inline software fast kernels
through `thin_fast_software.sw_fast_keys`, the key the dispatch itself selects with
(`sw_fast_key`). Block sizes (`block_dims`): a module="unique" module launches at its module
option's; a shared module at its default (a warm-up or `wp.load_module` loads that one) and at
Warp's launch default 256. Counts, frame numbers, image sizes, material values and topology are
launch arguments: no kernel is specialized on them. `uncovered` lists the kernels of the source
(read with `ast`) that the set does not define.

`modules`: a caller's own static Warp modules, by import name (each must import and define a
kernel at module level), added to the set at the same block sizes and recorded in the key with
their source files' digests (`image.process_key`); a process running on the image declares the
same names (`deploy.deploy`).

`plan`: the set, its module hashes and origins, without compiling (any device: a hash is device
independent); `--reverse` calls the factories in reverse order (a stability check). `build`:
acquires the CUDA device's context, defines the modules on one thread, then compiles them `-j` at
a time (each compile thread finds the context and its streams made) into an empty Warp kernel
cache (`wp.force_load` at each block size), packs them (`pack.pack`: `files.json`),
writes the manifest with this process's key (`image.process_key`: `--adapter` files, `--commit`
labels, `--module` names) and publishes `OUT/image-<digest>`: written beside, made read-only, then
renamed into place. `verify`: checks an image's files against its listing.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import importlib
import importlib.util
import itertools
import json
import os
import resource
import shutil
import stat
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Final

import raywarp
from raywarp.core.build.kernel_cache import pack as pack_lib

if TYPE_CHECKING:
  import warp as wp

# The installed package and the directory holding it (module names are relative to it).
PACKAGE: Final = Path(raywarp.__file__).resolve().parent
ROOT: Final = PACKAGE.parent
WARP_LAUNCH_BLOCK_DIM: Final = 256
BOOL: Final = (False, True)
_OPTIX: Final = (
  "OptiX acceleration structures, instances and launch parameters: launched only by the OptiX "
  "backend (core/trace/optix_backend.py, optix/launch.py, optix/thin_optix.py), never on the "
  "software traversal"
)
# Python modules (or packages) whose kernels the software renderer never launches, and why.
EXCLUDED: Final = {
  "raywarp.integrations": "simulator bindings (MuJoCo, Newton, Isaac Lab): not the host Scene interface",
  "raywarp.core.trace.optix.accel": _OPTIX,
  "raywarp.core.trace.optix.instances": _OPTIX,
  "raywarp.core.trace.optix.dynamic": _OPTIX,
  "raywarp.core.trace.optix.omm": _OPTIX,
  "raywarp.core.trace.optix.device.params": _OPTIX,
  "raywarp.core.trace.optix.mesh_inputs": _OPTIX,
}


@dataclasses.dataclass(frozen=True)
class Family:
  """A kernel factory and its domain.

  Attributes:
    name: `module:function`, the factory called.
    domain: each parameter's values (none: called once).
    covers: the factories (`module:function`) whose kernels it makes, called directly or through
      `name`.
  """

  name: str
  domain: Mapping[str, Sequence[object]] = dataclasses.field(default_factory=dict)
  covers: tuple[str, ...] = ()

  def function(self) -> Callable[..., object]:
    """The factory."""
    module, _, attr = self.name.partition(":")
    return getattr(importlib.import_module(module), attr)

  def calls(self) -> list[dict[str, object]]:
    """Every argument combination of the domain."""
    names = list(self.domain)
    return [dict(zip(names, values, strict=True)) for values in itertools.product(*self.domain.values())]


def _no_args(module: str, *functions: str) -> list[Family]:
  return [Family(f"{module}:{f}") for f in functions]


def families() -> list[Family]:
  """Every kernel factory of the software renderer, with its domain (`calls`)."""
  from raywarp.core.shade.lights.punctual import Light  # noqa: PLC0415
  from raywarp.core.trace.optix import thin_fast_software  # noqa: PLC0415
  from raywarp.core.trace.rays import primary  # noqa: PLC0415

  wf_gi = "raywarp.core.kernels.wf_gi"
  thin = "raywarp.core.trace.optix.thin_software"
  media = {"alpha_cutout": BOOL, "world_optics": BOOL, "graphs": BOOL}
  return [
    # Inline software fast path: the dispatch's own keys (core, aov, spp, refl, glass, bounce,
    # queue reset, resolve, motion, penumbra filter).
    Family(
      "raywarp.core.trace.optix.thin_fast_software:sw_fast_kernels",
      {"key": thin_fast_software.sw_fast_keys()},
      covers=(
        "raywarp.core.trace.optix.thin_software:_make_sw_fast_pbr_cached",
        "raywarp.core.trace.optix.thin_fast_software_rich:make_sw_fast_spp_resolve",
        "raywarp.core.trace.optix.thin_fast_software_rich:_make_sw_fast_pbr_spp_cached",
        "raywarp.core.trace.optix.thin_fast_software_rich:make_sw_fast_pbr_refl",
        "raywarp.core.trace.optix.thin_fast_software_rich:make_sw_fast_pbr_refl_bounce",
        "raywarp.core.trace.optix.thin_fast_software_rich:make_sw_fast_pbr_glass",
      ),
    ),
    # Software thin tracer (Wavefront primary, closest-hit and shadow batches).
    Family("raywarp.core.trace.optix.thin_software:_make_primary_kernel", {"alpha_cutout": BOOL, "world_optics": BOOL}),
    Family("raywarp.core.trace.optix.thin_software:_make_closest_kernel", {"alpha_cutout": BOOL, "world_optics": BOOL}),
    Family(
      "raywarp.core.trace.optix.thin_software:_make_shadow_kernel",
      {"alpha_cutout": BOOL, "translucent": BOOL, "world_optics": BOOL},
    ),
    # Wavefront media: camera stacks and shadow walks with and without parent paths.
    Family(f"{thin}:_make_camera_stack_kernel", {**media, "path": (False,)}),
    Family(f"{thin}:_make_camera_stack_kernel", {**media, "alpha_cutout": (False,), "path": (True,)}),
    Family(f"{thin}:_make_ordered_shadow_kernel", media),
    Family(f"{thin}:_make_path_shadow_kernel", {"world_optics": BOOL}),
    Family(f"{thin}:_make_path_occlusion_kernel", {"world_optics": BOOL}),
    Family(f"{thin}:_make_parentless_kernels", media),
    *_no_args("raywarp.core.kernels.transport", "make_advance_transport"),
    *_no_args("raywarp.core.kernels.path_wavefront", "make_kernels"),
    # Per-pixel owner queries (`Renderer.nearest_owners`), one kernel per camera model.
    Family("raywarp.core.trace.optix.thin_software:_make_owners_kernel", {"model": (primary.PINHOLE, *primary.LENS_MODELS)}),
    # Wavefront stages (`wavefront.active_kernels`).
    Family("raywarp.core.kernels.wf_finalize:_make_finalize_chunk", {"fog": BOOL}),
    *_no_args("raywarp.core.kernels.wf_finalize", "make_write_motion"),
    *_no_args(
      "raywarp.core.kernels.wf_primary",
      "make_shade_primary_fast",
      "make_shade_center_obs",
      "make_shade_geometry_only",
    ),
    Family(
      "raywarp.core.kernels.wf_primary:make_shade_primary", covers=("raywarp.core.kernels.wf_primary:_build_shade_primary",)
    ),
    Family("raywarp.core.kernels.wf_secondary:_make_shade_reflection", {"fast": BOOL}),
    Family(
      "raywarp.core.kernels.wf_secondary:make_shade_layer", covers=("raywarp.core.kernels.wf_secondary:_build_shade_layer",)
    ),
    *_no_args(
      "raywarp.core.kernels.wf_secondary",
      "make_resolve_budget",
      "make_area_primary_emit",
      "make_area_shade_emit",
      "make_area_reduce",
      "make_linked_shadow_init",
      "make_linked_shadow_emit",
      "make_linked_shadow_step",
    ),
    # GI placement, probes, relight and basis.
    *_no_args(
      wf_gi,
      "make_backface_emit",
      "make_backface_merge",
      "make_grid_emit",
      "make_grid_finish",
      "make_survey_emit",
      "make_survey_finish",
      "make_free_step",
      "make_free_emit",
      "make_static_init",
      "make_static_finish",
      "make_walls_init",
      "make_walls_finish",
      "make_ao_init",
      "make_ao_finish",
      "make_probe_init",
      "make_probe_emit",
      "make_probe_shade_step",
      "make_probe_write_out",
      "make_relight_init",
      "make_relight_emit",
      "make_relight_shade_step",
      "make_relight_reduce",
      "make_relight_base_emit",
      "make_relight_base_shadows",
      "make_relight_shade_shared_ray",
      "make_relight_shade_from_base",
      "make_basis_init",
      "make_basis_state_init",
      "make_basis_emit",
      "make_basis_shade_step",
      "make_basis_bounce_step",
      "make_basis_scatter",
    ),
    # Rich post passes shared by the inline paths.
    *_no_args(
      "raywarp.core.trace.optix.rich_post",
      "make_zero_optix_refl_queue",
      "make_resolve_glass_refl",
      "make_precompute_rolling_shutter",
      "make_finalize_spp_accum",
      "make_write_rich_motion",
      "make_filter_soft_shadows",
    ),
    # Display, temporal and sensor passes.
    Family("raywarp.core.post.display.deferred:make_display", {"ao": BOOL}),
    *_no_args("raywarp.core.post.aa.taa", "make_resolve_ao"),
    *_no_args("raywarp.core.post.denoise.svgf", "make_atrous_display"),
    *_no_args(
      "raywarp.core.post.sensor.effects", "_make_refresh", "_make_refresh_hdr", "_make_color_hdr", "_make_color", "make_stereo"
    ),
    # Light BVH refit (adds its kernel to the shared `lights.bvh` module) and pick queries.
    Family("raywarp.core.shade.lights.bvh:_make_refit_leaves_kernel", {"packed_dtype": (Light,)}),
    Family("raywarp.core.trace.queries:_make_pick_pack_kernel", {"model": (primary.PINHOLE, *primary.LENS_MODELS)}),
  ]


def _excluded(module: str) -> str | None:
  """Why `module`'s kernels are outside the set (None: inside)."""
  for prefix, why in EXCLUDED.items():
    if module == prefix or module.startswith(prefix + "."):
      return why
  return None


def kernel_files() -> dict[str, Path]:
  """Every Python module of the package that defines a Warp kernel (a function decorated with
  `wp.kernel` in its syntax tree, not the text: docstrings naming the decorator do not count), by
  name."""
  out = {}
  for path in sorted(PACKAGE.rglob("*.py")):
    text = path.read_text()
    if "wp.kernel" in text and _defines_kernel(ast.parse(text)):
      out[".".join(path.relative_to(ROOT).with_suffix("").parts)] = path
  return out


def _defines_kernel(tree: ast.AST) -> bool:
  return any(isinstance(node, ast.FunctionDef) and any(_is_kernel(d) for d in node.decorator_list) for node in ast.walk(tree))


@dataclasses.dataclass(frozen=True)
class Variant:
  """One module variant of the set, as defined when it was snapshotted.

  Attributes:
    module: the Warp module.
    block_dim: the block size it loads with.
    dir: its kernel cache directory (`Module.get_module_identifier`).
    hash: its full module hash (hex).
    origin: what defines it.
    source: the Python module its kernels come from.
  """

  module: wp.Module
  block_dim: int
  dir: str
  hash: str
  origin: str
  source: str


@dataclasses.dataclass
class Universe:
  """The set: module variants by directory, in the two states (see the module doc)."""

  variants: dict[str, Variant]
  state0: list[str]
  state1: list[str]
  kernels: list[wp.Kernel]

  def plan(self) -> list[dict[str, object]]:
    """One row per module variant: directory, module, block size, full hash, origin, state."""
    s0 = set(self.state0)
    return [
      {
        "dir": v.dir,
        "module": v.module.name,
        "block_dim": v.block_dim,
        "hash": v.hash,
        "origin": v.origin,
        "state": 0 if v.dir in s0 else 1,
      }
      for _, v in sorted(self.variants.items())
    ]


def block_dims(module: wp.Module) -> tuple[int, ...]:
  """The block sizes `module` loads with (see the module doc)."""
  default = int(module.options["block_dim"])
  return (default,) if _unique(module) else tuple(sorted({default, WARP_LAUNCH_BLOCK_DIM}))


def _unique(module: wp.Module) -> bool:
  return any(k.func.__module__ != module.name for k in module.kernels.values())


def _origin_module(module: wp.Module) -> str:
  return next(iter(module.kernels.values())).func.__module__


class BuildError(RuntimeError):
  """The set cannot be built as asked: a caller module that is not a static kernel module, or a
  kernel cache that does not match the set."""


def resolve_modules(names: Sequence[str]) -> tuple[str, ...]:
  """Caller modules `names` imported, sorted and without repeats.

  Raises:
    BuildError: `__main__`, a module that cannot be found, or one defining no module-level kernel.
  """
  from warp._src import context as warp_context  # noqa: PLC0415

  out = tuple(sorted(set(names)))
  for name in out:
    if name == "__main__":
      raise BuildError("a kernel image cannot hold __main__'s kernels: name the module by its import name")
    if importlib.util.find_spec(name) is None:
      raise BuildError(f"kernel module {name!r} is not importable")
    importlib.import_module(name)
    if not any(_origin_module(m) == name for m in list(warp_context.user_modules.values()) if m.kernels):
      raise BuildError(f"module {name!r} defines no module-level Warp kernel")
  return out


def _snapshot(origins: Mapping[str, str], modules: Sequence[str] = ()) -> dict[str, Variant]:
  """Every module variant of the set defined so far, by directory: raywarp's outside `EXCLUDED`
  and those of caller `modules`."""
  from warp._src import context as warp_context  # noqa: PLC0415

  out = {}
  for module in list(warp_context.user_modules.values()):
    if not module.kernels:
      continue
    source = _origin_module(module)
    if source not in modules and (not source.startswith("raywarp.") or _excluded(source)):
      continue
    for bd in block_dims(module):
      origin = origins.get(module.name) or (f"kernel {source}" if _unique(module) else f"module {source}")
      ident = module.get_module_identifier(block_dim=bd)
      out[ident] = Variant(module, bd, ident, module.get_module_hash(bd).hex(), origin, source)
  return out


def define(
  *,
  reverse: bool = False,
  log: Callable[[str], None] = print,
  imported: Callable[[list[Variant]], None] | None = None,
  modules: Sequence[str] = (),
) -> Universe:
  """Imports every kernel module (and caller `modules`, `resolve_modules`) and calls every factory
  over its domain, on this thread; `imported(state 0)` runs in between (a factory call changes the
  shared modules it adds to)."""
  start = time.perf_counter()
  caller = resolve_modules(modules)
  own = [name for name in kernel_files() if not _excluded(name)]
  for name in own:
    importlib.import_module(name)
  variants = _snapshot({}, caller)
  state0 = sorted(variants)
  log(
    f"imported {len(own)} kernel modules and {len(caller)} caller modules: {len(state0)} module variants "
    f"({time.perf_counter() - start:.1f} s)"
  )
  if imported is not None:
    imported([variants[i] for i in state0])
  origins: dict[str, str] = {}
  kernels: list[wp.Kernel] = []
  fams = families()
  for fam in reversed(fams) if reverse else fams:
    fn = fam.function()
    for call in fam.calls():
      made = fn(**call)
      all_of = getattr(made, "all", None)
      for k in all_of() if callable(all_of) else made if isinstance(made, list | tuple) else [made]:
        kernels.append(k)
        args = ", ".join(f"{a}={_label(v)}" for a, v in call.items())
        origins.setdefault(k.module.name, f"{fam.name}({args})")
  after = _snapshot(origins, caller)
  state1 = sorted(after)
  variants.update(after)
  log(
    f"called {len(fams)} factories: {len(state1)} module variants, {len(variants)} in all ({time.perf_counter() - start:.1f} s)"
  )
  return Universe(variants, state0, state1, kernels)


def _label(value: object) -> str:
  """A factory argument as the manifest records it: by name for types and Warp structs (never an
  object's address), fields for keys, repr otherwise."""
  if isinstance(value, type):
    return value.__name__
  key = getattr(value, "key", None)
  if isinstance(key, str):
    return key
  return repr(value) if not dataclasses.is_dataclass(value) else _key_label(value)


def _key_label(value: object) -> str:
  fields = dataclasses.asdict(value)  # pyrefly: ignore[bad-argument-type]
  return f"{type(value).__name__}({', '.join(f'{k}={v!r}' for k, v in fields.items())})"


def uncovered(universe: Universe) -> list[str]:
  """The `@wp.kernel` definitions of the set's modules that no kernel of `universe` comes from
  (`file:line`; empty: the set defines every kernel of the source outside `EXCLUDED`)."""
  from warp._src import context as warp_context  # noqa: PLC0415

  made = set()
  for module in list(warp_context.user_modules.values()):
    for k in [*module.kernels.values(), *getattr(module, "_live_kernels", ())]:
      code = getattr(k.func, "__code__", None)
      if code is not None:
        made.add((Path(code.co_filename).resolve(), code.co_firstlineno))
  for k in universe.kernels:
    made.add((Path(k.func.__code__.co_filename).resolve(), k.func.__code__.co_firstlineno))
  out = []
  for name, path in kernel_files().items():
    if _excluded(name):
      continue
    for node in ast.walk(ast.parse(path.read_text())):
      if isinstance(node, ast.FunctionDef) and any(_is_kernel(d) for d in node.decorator_list):
        first = min(d.lineno for d in node.decorator_list)
        if (path.resolve(), first) not in made:
          out.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.name}")
  return out


def _is_kernel(node: ast.expr) -> bool:
  target = node.func if isinstance(node, ast.Call) else node
  return isinstance(target, ast.Attribute) and target.attr == "kernel" and isinstance(target.value, ast.Name)


def factories_without_family() -> list[str]:
  """Functions of the set's modules that define a kernel and no `Family` calls or covers."""
  named = {f.name for f in families()} | {c for f in families() for c in f.covers}
  out = []
  for name, path in kernel_files().items():
    if _excluded(name):
      continue
    tree = ast.parse(path.read_text())
    for fn in tree.body:
      if isinstance(fn, ast.FunctionDef) and any(
        isinstance(n, ast.FunctionDef) and any(_is_kernel(d) for d in n.decorator_list) for n in ast.walk(fn) if n is not fn
      ):
        if f"{name}:{fn.name}" not in named:
          out.append(f"{name}:{fn.name}")
  return out


def _compile(device: wp.Device, units: Iterable[tuple[wp.Module, int]], workers: int, log: Callable[[str], None]) -> None:
  """Loads `units` on `device` (compiling each into the kernel cache), `workers` at a time."""
  from raywarp.core.pipeline import warmup  # noqa: PLC0415

  todo = list(units)
  start = time.perf_counter()

  def one(unit: tuple[wp.Module, int]) -> None:
    t0 = time.perf_counter()
    warmup._load_module(device, unit[0], unit[1])  # noqa: SLF001
    log(f"  {unit[0].name} block_dim={unit[1]} {time.perf_counter() - t0:.1f} s")

  with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="rw_build") as pool:
    list(pool.map(one, todo))
  log(f"compiled {len(todo)} module variants in {time.perf_counter() - start:.1f} s")


def _rehash(module: wp.Module, block_dim: int) -> str:
  """`module`'s hash at `block_dim`, computed anew."""
  import warp as wp  # noqa: PLC0415
  from warp._src import context as warp_context  # noqa: PLC0415

  options = module.resolve_options(wp.config, block_dim=block_dim)
  return warp_context.ModuleHasher(module._get_live_kernels(), options).get_hash().hex()  # noqa: SLF001


def build(  # noqa: PLR0913 (the build's inputs)
  out: Path,
  *,
  device: str,
  workers: int = 1,
  adapter: Sequence[Path] = (),
  commits: Mapping[str, str] | None = None,
  modules: Sequence[str] = (),
) -> Path:
  """Builds and publishes the kernel image of raywarp and caller `modules` under `out` (see the
  module doc); returns the published image directory.

  Raises:
    BuildError: see `resolve_modules`; a kernel cache that does not match the set.
  """
  if os.environ.get("RAYWARP_KERNEL_IMAGE"):
    raise BuildError("RAYWARP_KERNEL_IMAGE is set: a build compiles, unset it")
  out.mkdir(parents=True, exist_ok=True)
  stage = out / "stage"
  if stage.exists():
    raise BuildError(f"{stage} exists: a build starts from an empty kernel cache")
  log = _logger(out / "build.log")
  started = time.perf_counter()
  import warp as wp  # noqa: PLC0415

  import raywarp.core  # noqa: F401, PLC0415  # its Warp settings (cubin output) before the build
  from raywarp.core.build.kernel_cache import image, store  # noqa: PLC0415

  wp.config.kernel_cache_dir = str(stage)
  wp.init()
  cache = Path(str(wp.config.kernel_cache_dir))
  dev = wp.get_device(device)
  if dev.is_cuda:
    # Warp acquires a device's primary context and makes its streams on the first read of its
    # context, without a lock: compile threads that each read it first at once could corrupt the
    # driver's state and abort the process. This thread reads it before any compile thread starts.
    _ = dev.context
  key = image.process_key(adapter=adapter, commits=commits, modules=modules)
  log(f"key {json.dumps(key, sort_keys=True)}")

  # State 0 compiles before the factories run: the shared modules as importing makes them.
  universe = define(
    log=log,
    imported=lambda state0: _compile(dev, [(v.module, v.block_dim) for v in state0], workers, log),
    modules=modules,
  )
  later = [universe.variants[i] for i in universe.state1 if i not in set(universe.state0)]
  _compile(dev, [(v.module, v.block_dim) for v in later], workers, log)
  changed = [
    i
    for i in universe.state1
    if _rehash(universe.variants[i].module, universe.variants[i].block_dim) != universe.variants[i].hash
  ]
  if changed:
    raise BuildError(f"module hashes changed during the build: {changed}")
  arch = dev.arch
  entries = {}
  missing = []
  for ident, v in universe.variants.items():
    names = (f"{ident}.sm{arch}.cubin", f"{ident}.meta")
    if not all((cache / ident / n).is_file() for n in names):
      missing.append(ident)
    entries[ident] = image.Entry(
      dir=ident, name=v.module.name, hash=v.hash, block_dim=v.block_dim, files=names, origin=v.origin, source=v.source
    )
  extra = sorted({p.name for p in cache.glob("wp_*")} - set(universe.variants))
  if missing or extra:
    raise BuildError(f"kernel cache does not match the set: missing {missing}, extra {extra}")
  pack_lib.pack(out, cache)
  listing_path = out / "store" / "warp" / wp.config.version / store.FILES
  manifest = image.Manifest(key, entries)
  published = _publish(out, cache, listing_path, manifest)
  peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  peak_mib = peak / (1 << 20) if sys.platform == "darwin" else peak / 1024
  size = sum(p.stat().st_size for p in published.rglob("*") if p.is_file())
  log(
    f"published {published.name}: {len(entries)} module variants "
    f"({len({e.name for e in entries.values()})} modules), {size / 1e6:.1f} MB, "
    f"{time.perf_counter() - started:.0f} s, peak RSS {peak_mib:.0f} MiB"
  )
  return published


def _publish(out: Path, cache: Path, listing_path: Path, manifest: object) -> Path:
  """Writes the image beside its final place, checks it, makes it read-only and renames it in."""
  import warp as wp  # noqa: PLC0415

  from raywarp.core.build.kernel_cache import image, store  # noqa: PLC0415

  assert isinstance(manifest, image.Manifest)
  final = out / f"image-{manifest.digest}"
  if final.exists():
    raise BuildError(f"{final} exists")
  tmp = out / f".{final.name}.tmp-{os.getpid()}"
  root = tmp / image.WARP_DIR / wp.config.version
  listing = store.Listing.parse(listing_path.read_bytes()).files
  for rel in listing:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cache / rel, root / rel)
  shutil.copyfile(listing_path, root / store.FILES)
  (tmp / image.MANIFEST).write_bytes(manifest.encode())
  image.check_files(tmp, manifest)
  for path in sorted(tmp.rglob("*"), key=lambda p: len(p.parts), reverse=True):
    path.chmod(
      stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH | (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH if path.is_dir() else 0)
    )
  for path in [*tmp.rglob("*"), tmp]:
    fd = os.open(path, os.O_RDONLY)
    try:
      os.fsync(fd)
    finally:
      os.close(fd)
  tmp.chmod(0o555)
  os.rename(tmp, final)
  return final


def _logger(path: Path) -> Callable[[str], None]:
  stream = path.open("a")

  def log(line: str) -> None:
    print(line, flush=True)
    stream.write(line + "\n")
    stream.flush()

  return log


def plan(out: Path | None, *, reverse: bool, modules: Sequence[str] = ()) -> None:
  """Prints (or writes) the set and the coverage checks without compiling."""
  universe = define(reverse=reverse, modules=modules)
  rows = universe.plan()
  result = {
    "variants": rows,
    "modules": len({r["module"] for r in rows}),
    "uncovered": uncovered(universe),
    "factories_without_family": factories_without_family(),
    "excluded": EXCLUDED,
    "families": [{"name": f.name, "calls": len(f.calls()), "covers": list(f.covers)} for f in families()],
  }
  text = json.dumps(result, indent=1, sort_keys=True)
  if out is None:
    print(text)
  else:
    out.write_text(text)
  print(
    f"{len(rows)} module variants of {result['modules']} modules; uncovered {len(result['uncovered'])}, "
    f"factories without a family {len(result['factories_without_family'])}",
    file=sys.stderr,
  )


def verify(path: Path) -> None:
  """Checks image `path`'s files against its listing and prints its key."""
  from raywarp.core.build.kernel_cache import image  # noqa: PLC0415

  manifest = image.read(path)
  image.check_files(path, manifest)
  print(
    json.dumps({"digest": manifest.digest, "variants": len(manifest.entries), "key": manifest.key}, indent=1, sort_keys=True)
  )


def main(argv: list[str] | None = None) -> None:
  """The command line."""
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(dest="cmd", required=True)
  s = sub.add_parser("plan")
  s.add_argument("--out", type=Path, default=None)
  s.add_argument("--reverse", action="store_true")
  s.add_argument("--module", action="append", default=[], help="a caller module's import name")
  s = sub.add_parser("build")
  s.add_argument("out", type=Path)
  s.add_argument("--device", default="cuda:0")
  s.add_argument("-j", type=int, default=min(16, os.cpu_count() or 1))
  s.add_argument("--adapter", type=Path, action="append", default=[])
  s.add_argument("--commit", action="append", default=[], help="NAME=SHA, recorded in the key")
  s.add_argument("--module", action="append", default=[], help="a caller module's import name")
  s = sub.add_parser("verify")
  s.add_argument("image", type=Path)
  a = p.parse_args(argv)
  if a.cmd == "plan":
    plan(a.out, reverse=a.reverse, modules=a.module)
  elif a.cmd == "build":
    commits = dict(c.split("=", 1) for c in a.commit)
    print(build(a.out, device=a.device, workers=a.j, adapter=a.adapter, commits=commits, modules=a.module))
  else:
    verify(a.image)


if __name__ == "__main__":
  main()
