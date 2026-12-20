"""Hardware OptiX thin-trace pipelines (`OptixThinPipeline`, `OptixThinFastPipeline`,
`OptixThinFastRichPipeline`) and `ThinTracer` implementation (`OptixThinTracer`) backed by
unified process-cached PTX & OptiX module caches (`_PtxModuleCache`).

Modules specialize to actual scene capabilities (`has_curves`, `has_custom`, `opacity_micromaps`)
so triangle-only scenes unlock pure-triangle OptiX RT-core traversal, while curve/custom/OMM scenes
compile lazily on demand. `OptixThinTracer` caches steady-state `FastLaunchParams` and
`RichLaunchParams` across unchanged eager frames to eliminate per-frame host struct reconstruction.
"""

from __future__ import annotations

import concurrent.futures
import copy
import ctypes
import dataclasses
import functools
import hashlib
import sys
import threading
import warnings
from typing import TYPE_CHECKING, Final, Literal, final

import numpy as np
import warp as wp

from raywarp.core.build.kernel_cache import kernel_code
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.output_layout import OUT_DEPTH, OUT_HDR, OUT_HDR_SQRT
from raywarp.core.kernels.wf_common import (
  CAM_PINHOLE,
  THIN_DIRECT_SHADOW,
  THIN_LIGHT_LINKING,
  THIN_REFLECT,
  THIN_SINGLE_CAM,
  ClosestBatch,
  ShadowBatch,
  VisBuffer,
  WavefrontChunk,
  WavefrontGeo,
)
from raywarp.core.pipeline.platform.device import device_caps, stream_handle
from raywarp.core.pipeline.platform.launches import struct_bytes
from raywarp.core.shade.shadows.compaction import ShadowCompactionState
from raywarp.core.trace.optix import api, modules
from raywarp.core.trace.optix.context import OptixObject, address, ptx_arch, set_stack_size
from raywarp.core.trace.optix.device import intrinsics as device_intrinsics
from raywarp.core.trace.optix.device import params as params_lib
from raywarp.core.trace.optix.device import thin_fast_common as _tf_common
from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs, thin_programs
from raywarp.core.trace.optix.device.thin_fast_programs import (
  FAST_ALPHA_BLEND,
  FAST_ALPHA_TAIL,
  FAST_CORE_RAYGENS,
  FAST_FLEX,
  FAST_MAX_REGISTERS,
  FAST_UNIFORM_MULTICAM,
  FastLaunchParams,
  barrett_params,
  fast_anyhit_programs,
  fast_bound_entries,
  fast_geo_from,
  fast_max_registers,
  fast_module_record,
  fast_ptx_key,
  fast_raygen_name,
)
from raywarp.core.trace.optix.device.thin_fast_rich_programs import (
  AUX_PTRS_LEN,
  GQ_CAPACITY,
  GQ_COUNT,
  GQ_PTRS_LEN,
  GQ_SLOTS,
  RICH_ANISO,
  RICH_BOUNCE,
  RICH_BUILDERS,
  RICH_CENTRED_FIRST,
  RICH_COATED,
  RICH_F_LIGHT_BVH,
  RICH_F_LIGHT_LINKING,
  RICH_GLASS_BOUNCE,
  RICH_GLASS_OPAQUE,
  RICH_KIND_BOUNCE,
  RICH_KIND_GLASS_BOUNCE,
  RICH_KIND_REFL,
  RICH_LIGHT_CAP,
  RICH_LIGHT_GRID,
  RICH_LIGHT_PANELS,
  RICH_MAX_REGISTERS,
  RICH_RAY_DOF,
  RICH_RAYGEN_BY_KIND,
  RICH_ROLLING_SHUTTER,
  RICH_SOFT_SHADOWS,
  RICH_SVGF,
  RICH_TAA_MOTION,
  RICH_TEXTURED,
  RICH_VISIBLE_LIGHTS,
  RQ_CAPACITY,
  RQ_COAT_DIR,
  RQ_COAT_OPEN,
  RQ_COAT_WEIGHT,
  RQ_COUNT,
  RQ_GLASS_ACCUM,
  RQ_GLASS_RES_CAP,
  RQ_GLASS_RESOLVE,
  RQ_NORMALS_HEAD,
  RQ_OPEN_SPR,
  RQ_ORIGIN_CONE,
  RQ_PIX_ID,
  RQ_PRIM_RAD,
  RQ_PTRS_LEN,
  RQ_RAY_DIR,
  RQ_WT_CSPR,
  RichKind,
  RichLaunchParams,
  build_thin_fast_rich_kind,
  rich_anyhit_programs,
  rich_bound_entries,
  rich_geo_from,
  rich_kind_for_program,
  rich_max_registers,
  rich_module_record,
  rich_ptx_key,
  rich_raygen_name,
  rich_variant_suffix,
)
from raywarp.core.trace.optix.device.thin_programs import (
  THIN_CLOSEST_BATCH,
  THIN_RAYGENS,
  THIN_SHADOW_BATCH,
  ThinGeo,
  ThinLaunchParams,
  intersection_name,
  thin_anyhit_programs,
  thin_geo_from,
  thin_module_record,
  thin_ptx_key,
  thin_raygen_name,
  thin_shadow_batch_from,
)
from raywarp.core.trace.optix.group import CURVES, HitGroups
from raywarp.core.trace.optix.pipeline import (
  MAX_LAUNCH,
  CompileOptions,
  PtxCompile,
  _hitgroup,
  _records,
  _single,
  curves_module,
  entry_names,
  record_options,
)
from raywarp.core.trace.optix.rich_post import (
  launch_filter_soft_shadows,
  make_finalize_spp_accum,
  make_precompute_rolling_shutter,
  make_resolve_glass_refl,
  make_write_rich_motion,
  make_zero_optix_refl_queue,
)

if TYPE_CHECKING:
  from collections.abc import Callable

  from raywarp.core.build.kernel_cache.local_cache import ModuleRecord
  from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.shade.lights.punctual import Lights
  from raywarp.core.shade.materials.material import LayeredMaterials
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.optix import accel
  from raywarp.core.trace.optix.context import DeviceContext

# Compacted 2-pass OptiX reflection & unified world-chunk ceiling (`AR-1` C3: 4M threads =
# 1 single chunk on 1080p, 16 worlds/chunk on 512^2x512w, 100% SM saturation & 100% L2 residency).
OPTIX_REFL_CHUNK_THREADS: Final = 4_194_304


@final
@dataclasses.dataclass
class _OptixReflQueueBufs:
  """Device backing arrays and flat `uint64[15]` pointer table for compact `AR-1` C3 2-pass OptiX
  reflections (`52 B/ray` glass, `60 B/ray` no-glass, `+16 B/ray` coat, `r_slot` `glass_accum`)."""

  capacity: int
  res_cap: int
  coated: bool
  glass: bool
  has_prim_rad: bool
  glass_accum_floats: int
  count: wp.array1d[int]
  pix_id: wp.array1d[wp.vec2ui]
  prim_rad: wp.array1d[wp.vec4h]
  origin_cone: wp.array1d[wp.vec4]
  ray_dir: wp.array1d[wp.uint32]
  open_spr: wp.array1d[wp.vec4h]
  wt_cspr: wp.array1d[wp.vec4h]
  normals_head: wp.array1d[wp.vec2ui]
  coat_dir: wp.array1d[wp.uint32]
  coat_open: wp.array1d[wp.vec4h]
  coat_weight: wp.array1d[wp.uint32]
  glass_accum: wp.array1d[wp.float32]
  glass_resolve: wp.array1d[wp.vec2ui]
  ptrs: wp.array1d[wp.uint64]


type ThinPipelineLike = OptixThinPipeline | OptixThinFastPipeline | OptixThinFastRichPipeline
type BoundEntries = tuple[tuple[int, str], ...]
type SceneCaps = tuple[bool, bool, bool]  # (has_curves, has_custom, opacity_micromaps)
type PtxTarget = Literal["thin", "fast", "fast_alpha", "rich"]

# Process-wide PTX, in-flight compile job, and OptiX module caches. Kept as module-level dicts so
# `profiler_analysis.py` and test monkeypatches inspect/reset them directly.
_THIN_CACHE_LOCK: Final = threading.Lock()
_THIN_PTX_CACHE: dict[object, bytes] = {}
_THIN_PTX_JOBS: dict[object, PtxCompile] = {}
_THIN_MODULE_CACHE: dict[object, OptixObject] = {}
_THIN_COMPILE_COUNT: list[int] = [0]

_FAST_CACHE_LOCK: Final = threading.Lock()
_FAST_PTX_CACHE: dict[object, bytes] = {}
_FAST_PTX_JOBS: dict[object, PtxCompile] = {}
_FAST_ALPHA_PTX_CACHE: dict[object, bytes] = {}
_FAST_ALPHA_PTX_JOBS: dict[object, PtxCompile] = {}
_FAST_MODULE_CACHE: dict[object, OptixObject] = {}
_FAST_COMPILE_COUNT: list[int] = [0]
_FAST_PTX_COMPILE_COUNT: list[int] = [0]

_RICH_CACHE_LOCK: Final = threading.Lock()
_RICH_PTX_CACHE: dict[object, bytes] = {}
_RICH_PTX_JOBS: dict[object, PtxCompile] = {}
_RICH_MODULE_CACHE: dict[object, OptixObject] = {}
_RICH_COMPILE_COUNT: list[int] = [0]
_RICH_PTX_COMPILE_COUNT: list[int] = [0]


def _scene_caps(scene: object) -> SceneCaps:
  """Actual `(has_curves, has_custom, opacity_micromaps)` capabilities of `scene`."""
  has_curves = bool(getattr(scene, "has_world_curves", False) or getattr(scene, "has_shared_curves", False))
  has_custom = bool(getattr(scene, "primitive_types", ()) or getattr(scene, "shared_primitive_types", ()))
  has_omm = bool(getattr(scene, "has_omm", False))
  return (has_curves, has_custom, has_omm)


@final
class _PtxModuleCache:
  """Unified lock-free-compile PTX and OptiX module cache operating over module-level dicts."""

  __slots__ = ("_jobs_attr", "_lock", "_mod_attr", "_mod_counter", "_ptx_attr", "_ptx_counter")

  def __init__(
    self,
    lock: threading.Lock,
    ptx_attr: str,
    jobs_attr: str,
    mod_attr: str,
    mod_counter: list[int],
    ptx_counter: list[int] | None = None,
  ) -> None:
    self._lock = lock
    self._ptx_attr = ptx_attr
    self._jobs_attr = jobs_attr
    self._mod_attr = mod_attr
    self._mod_counter = mod_counter
    self._ptx_counter = ptx_counter

  def _ptx_dict(self) -> dict[object, bytes]:
    return globals()[self._ptx_attr]

  def _jobs_dict(self) -> dict[object, PtxCompile]:
    return globals()[self._jobs_attr]

  def _mod_dict(self) -> dict[object, OptixObject]:
    return globals()[self._mod_attr]

  def start_ptx(
    self,
    pkey: object,
    build: Callable[[], wp.Module],
    arch: int,
    key_str: str,
    code_version: str,
  ) -> PtxCompile | None:
    """Starts compiling PTX for `pkey` in the background (idempotent; None if cached or disk hit).
    Evicts failed background jobs so subsequent attempts retry cleanly."""
    with self._lock:
      cache = self._ptx_dict()
      if pkey in cache:
        return None
      jobs = self._jobs_dict()
      job = jobs.get(pkey)
      if job is not None and getattr(job, "failed", False):
        jobs.pop(pkey, None)
        job = None
      if job is None:
        job = PtxCompile(build, arch, key_str, code_version=code_version)
        ready = getattr(job, "ready", None)
        if ready is not None:
          cache[pkey] = ready
          if self._ptx_counter is not None:
            self._ptx_counter[0] += 1
          return None
        jobs[pkey] = job
      return job

  def get_ptx(
    self,
    pkey: object,
    build: Callable[[], wp.Module],
    arch: int,
    key_str: str,
    code_version: str,
  ) -> bytes:
    """Returns cached PTX for `pkey`, reusing any in-flight `PtxCompile` without holding lock."""
    job: PtxCompile | None = None
    with self._lock:
      ptx = self._ptx_dict().get(pkey)
      if ptx is None:
        jobs = self._jobs_dict()
        job = jobs.get(pkey)
        if job is not None and getattr(job, "failed", False):
          jobs.pop(pkey, None)
          job = None
        if job is None:
          job = PtxCompile(build, arch, key_str, code_version=code_version)
          jobs[pkey] = job
    if ptx is None:
      assert job is not None
      try:
        ptx = job.result()
      except BaseException:
        with self._lock:
          jobs = self._jobs_dict()
          if jobs.get(pkey) is job:
            jobs.pop(pkey, None)
        raise
      with self._lock:
        cache = self._ptx_dict()
        existing = cache.get(pkey)
        if existing is not None:
          ptx = existing
        else:
          cache[pkey] = ptx
          if self._ptx_counter is not None:
            self._ptx_counter[0] += 1
        jobs = self._jobs_dict()
        if jobs.get(pkey) is job:
          jobs.pop(pkey, None)
    return ptx

  def get_module(
    self,
    mod_key: object,
    ctx: DeviceContext,
    ptx: bytes,
    record: ModuleRecord,
  ) -> OptixObject:
    """Returns cached OptiX module for `mod_key`, creating it outside the cache lock on miss."""
    with self._lock:
      mod = self._mod_dict().get(mod_key)
    if mod is not None:
      return mod
    created = modules.create(ctx, ptx, record)
    with self._lock:
      mcache = self._mod_dict()
      existing = mcache.get(mod_key)
      if existing is not None:
        mod = existing
      else:
        mcache[mod_key] = created
        self._mod_counter[0] += 1
        mod = created
    if mod is not created:
      created.destroy()
    return mod


_THIN_CACHE: Final = _PtxModuleCache(
  _THIN_CACHE_LOCK, "_THIN_PTX_CACHE", "_THIN_PTX_JOBS", "_THIN_MODULE_CACHE", _THIN_COMPILE_COUNT
)
_FAST_CACHE: Final = _PtxModuleCache(
  _FAST_CACHE_LOCK,
  "_FAST_PTX_CACHE",
  "_FAST_PTX_JOBS",
  "_FAST_MODULE_CACHE",
  _FAST_COMPILE_COUNT,
  _FAST_PTX_COMPILE_COUNT,
)
_FAST_ALPHA_CACHE: Final = _PtxModuleCache(
  _FAST_CACHE_LOCK,
  "_FAST_ALPHA_PTX_CACHE",
  "_FAST_ALPHA_PTX_JOBS",
  "_FAST_MODULE_CACHE",
  _FAST_COMPILE_COUNT,
)
_RICH_CACHE: Final = _PtxModuleCache(
  _RICH_CACHE_LOCK,
  "_RICH_PTX_CACHE",
  "_RICH_PTX_JOBS",
  "_RICH_MODULE_CACHE",
  _RICH_COMPILE_COUNT,
  _RICH_PTX_COMPILE_COUNT,
)


def thin_compile_count() -> int:
  """Number of times the fixed thin OptiX module was compiled in this process."""
  return _THIN_COMPILE_COUNT[0]


def reset_thin_compile_count() -> None:
  """Resets the thin OptiX module compile counter (for tests)."""
  _THIN_COMPILE_COUNT[0] = 0


def thin_fast_compile_count() -> int:
  """Number of times an inline fast-path OptiX module was created in this process."""
  return _FAST_COMPILE_COUNT[0]


def reset_thin_fast_compile_count() -> None:
  """Resets the inline fast-path OptiX module creation counter (for tests)."""
  _FAST_COMPILE_COUNT[0] = 0


def thin_fast_ptx_compile_count() -> int:
  """Number of times the fixed inline fast-path OptiX PTX was compiled/loaded in this process."""
  return _FAST_PTX_COMPILE_COUNT[0]


def reset_thin_fast_ptx_compile_count() -> None:
  """Resets the inline fast-path OptiX PTX compile counter (for tests)."""
  _FAST_PTX_COMPILE_COUNT[0] = 0


def thin_fast_rich_compile_count() -> int:
  """Number of times a lazy rich companion OptiX module was created in this process."""
  return _RICH_COMPILE_COUNT[0]


def reset_thin_fast_rich_compile_count() -> None:
  """Resets the lazy rich companion OptiX module creation counter (for tests)."""
  _RICH_COMPILE_COUNT[0] = 0


def thin_fast_rich_ptx_compile_count() -> int:
  """Number of times the lazy rich companion OptiX PTX was compiled/loaded in this process."""
  return _RICH_PTX_COMPILE_COUNT[0]


def reset_thin_fast_rich_ptx_compile_count() -> None:
  """Resets the lazy rich companion OptiX PTX compile counter (for tests)."""
  _RICH_PTX_COMPILE_COUNT[0] = 0


def _rich_ptx_cache_key(
  arch: int,
  kind: RichKind,
  *,
  aniso: bool = False,
  ies: bool = False,
  light_bvh: bool = False,
  light_linking: bool = False,
) -> tuple[object, ...]:
  """Cache key for `_RICH_PTX_CACHE` (`k[0] == arch`, `k[1] == kind` for `profiler_analysis.py`)."""
  use_aniso = aniso and kind not in (RICH_KIND_BOUNCE, RICH_KIND_GLASS_BOUNCE)
  if not (use_aniso or ies or light_bvh or light_linking):
    return (arch, kind)
  return (arch, kind, use_aniso, ies, light_bvh, light_linking)


def _rich_builder(
  kind: RichKind,
  *,
  aniso: bool = False,
  ies: bool = False,
  light_bvh: bool = False,
  light_linking: bool = False,
) -> Callable[[], wp.Module]:
  """Returns the module builder for `(kind, aniso, ies, light_bvh, light_linking)`."""
  if not (aniso or ies or light_bvh or light_linking):
    return RICH_BUILDERS[kind]

  def _build_variant() -> wp.Module:
    return build_thin_fast_rich_kind(kind, aniso=aniso, ies=ies, light_bvh=light_bvh, light_linking=light_linking)

  _build_variant.rich_kind = kind  # pyrefly: ignore[missing-attribute]  # metadata for test stubs
  return _build_variant


def precompile_ptx(
  device: wp.Device,
  target: PtxTarget,
  *,
  kind: RichKind = RICH_KIND_REFL,
  aniso: bool = False,
  ies: bool = False,
  light_bvh: bool = False,
  light_linking: bool = False,
  caps: SceneCaps | None = None,
) -> PtxCompile | None:
  """Unified background NVRTC PTX pre-compiler for `target` (`"thin"`, `"fast"`, `"fast_alpha"`,
  or `"rich"`). Threads exact rich compile-time gates `(aniso, ies, light_bvh, light_linking)` so
  background compiles match Frame 1's exact lookup key with zero wasted mismatches.

  `caps` (`(has_curves, has_custom, opacity_micromaps)`) is accepted for callers forwarding scene
  capabilities alongside the PTX gates (OptiX specializes `caps` at `optixModuleCreate` time).
  """
  _ = caps
  arch = ptx_arch(device)
  if target == "thin":
    return _THIN_CACHE.start_ptx(
      arch, thin_programs.build_thin, arch, thin_ptx_key(arch), kernel_code.program_digest("thin")
    )
  if target == "fast":
    return _FAST_CACHE.start_ptx(
      arch, thin_fast_programs.build_thin_fast, arch, fast_ptx_key(arch), kernel_code.program_digest("fast")
    )
  if target == "fast_alpha":
    return _FAST_ALPHA_CACHE.start_ptx(
      arch,
      thin_fast_programs.build_thin_fast_alpha,
      arch,
      fast_ptx_key(arch, alpha_tail=True),
      kernel_code.program_digest("fast"),
    )
  if target == "rich":
    use_aniso = aniso and kind not in (RICH_KIND_BOUNCE, RICH_KIND_GLASS_BOUNCE)
    return _RICH_CACHE.start_ptx(
      _rich_ptx_cache_key(arch, kind, aniso=use_aniso, ies=ies, light_bvh=light_bvh, light_linking=light_linking),
      _rich_builder(kind, aniso=use_aniso, ies=ies, light_bvh=light_bvh, light_linking=light_linking),
      arch,
      rich_ptx_key(arch, kind, aniso=use_aniso, ies=ies, light_bvh=light_bvh, light_linking=light_linking),
      kernel_code.rich_program_digest(kind, ies=ies, light_bvh=light_bvh, light_linking=light_linking),
    )
  raise ValueError(f"unknown OptiX PTX target: {target!r}")


def _get_thin_fast_rich_ptx(
  device: wp.Device,
  kind: RichKind = RICH_KIND_REFL,
  *,
  aniso: bool = False,
  ies: bool = False,
  light_bvh: bool = False,
  light_linking: bool = False,
) -> bytes:
  """Returns process-cached split lazy rich PTX for `(device, kind, aniso, ies, bvh, link)`."""
  arch = ptx_arch(device)
  use_aniso = aniso and kind not in (RICH_KIND_BOUNCE, RICH_KIND_GLASS_BOUNCE)
  return _RICH_CACHE.get_ptx(
    _rich_ptx_cache_key(arch, kind, aniso=use_aniso, ies=ies, light_bvh=light_bvh, light_linking=light_linking),
    _rich_builder(kind, aniso=use_aniso, ies=ies, light_bvh=light_bvh, light_linking=light_linking),
    arch,
    rich_ptx_key(arch, kind, aniso=use_aniso, ies=ies, light_bvh=light_bvh, light_linking=light_linking),
    kernel_code.rich_program_digest(kind, ies=ies, light_bvh=light_bvh, light_linking=light_linking),
  )


def _get_thin_fast_rich_module(
  ctx: DeviceContext,
  device: wp.Device,
  ptx: bytes,
  *,
  kind: RichKind = RICH_KIND_REFL,
  aniso: bool = False,
  ies: bool = False,
  light_bvh: bool = False,
  light_linking: bool = False,
  caps: SceneCaps = (True, True, True),
  max_registers: int = RICH_MAX_REGISTERS,
  bound: BoundEntries = (),
) -> OptixObject:
  """Returns cached split lazy rich OptiX module for `(ctx, arch, kind, gates, caps, bound)`."""
  arch = ptx_arch(device)
  use_aniso = aniso and kind not in (RICH_KIND_BOUNCE, RICH_KIND_GLASS_BOUNCE)
  mod_key = (
    getattr(ctx, "handle", id(ctx)),
    arch,
    kind,
    use_aniso,
    ies,
    light_bvh,
    light_linking,
    caps,
    max_registers,
    bound,
  )
  record = rich_module_record(
    max_registers=max_registers, bound=bound, has_curves=caps[0], has_custom=caps[1], opacity_micromaps=caps[2]
  )
  return _RICH_CACHE.get_module(mod_key, ctx, ptx, record)


def _get_thin_fast_ptx(device: wp.Device) -> bytes:
  """Returns the ONE process-cached inline fast-path PTX for `device`."""
  arch = ptx_arch(device)
  return _FAST_CACHE.get_ptx(
    arch, thin_fast_programs.build_thin_fast, arch, fast_ptx_key(arch), kernel_code.program_digest("fast")
  )


def _get_thin_fast_alpha_ptx(device: wp.Device) -> bytes:
  """Returns the process-cached lazy `FAST_ALPHA_TAIL` companion PTX for `device`."""
  arch = ptx_arch(device)
  return _FAST_ALPHA_CACHE.get_ptx(
    arch,
    thin_fast_programs.build_thin_fast_alpha,
    arch,
    fast_ptx_key(arch, alpha_tail=True),
    kernel_code.program_digest("fast"),
  )


def _get_thin_fast_module(
  ctx: DeviceContext,
  device: wp.Device,
  ptx: bytes,
  *,
  is_alpha: bool = False,
  caps: SceneCaps = (True, True, True),
  max_registers: int = FAST_MAX_REGISTERS,
  bound: BoundEntries = (),
) -> OptixObject:
  """Returns the cached OptiX module for `(ctx, arch, is_alpha, caps, max_registers, bound)`."""
  arch = ptx_arch(device)
  mod_key = (getattr(ctx, "handle", id(ctx)), arch, is_alpha, caps, max_registers, bound)
  record = fast_module_record(
    max_registers=max_registers, bound=bound, has_curves=caps[0], has_custom=caps[1], opacity_micromaps=caps[2]
  )
  return _FAST_CACHE.get_module(mod_key, ctx, ptx, record)


def _get_thin_fast_ptx_and_module(
  ctx: DeviceContext,
  device: wp.Device,
  *,
  caps: SceneCaps = (True, True, True),
  max_registers: int = FAST_MAX_REGISTERS,
  bound: BoundEntries = (),
) -> tuple[bytes, OptixObject]:
  """Returns the process-cached `(ptx, OptixObject)` for the inline fast-path OptiX module."""
  ptx = _get_thin_fast_ptx(device)
  mod = _get_thin_fast_module(ctx, device, ptx, caps=caps, max_registers=max_registers, bound=bound)
  return ptx, mod


def _get_thin_ptx_and_module(
  ctx: DeviceContext, device: wp.Device, *, caps: SceneCaps = (True, True, True)
) -> tuple[bytes, OptixObject]:
  """Returns the process-cached `(ptx, OptixObject)` for the fixed thin OptiX module."""
  arch = ptx_arch(device)
  ptx = _THIN_CACHE.get_ptx(
    arch, thin_programs.build_thin, arch, thin_ptx_key(arch), kernel_code.program_digest("thin")
  )
  mod_key = (getattr(ctx, "handle", id(ctx)), arch, caps)
  record = thin_module_record(has_curves=caps[0], has_custom=caps[1], opacity_micromaps=caps[2])
  return ptx, _THIN_CACHE.get_module(mod_key, ctx, ptx, record)


@functools.cache
def _dummy_int(device_str: str) -> wp.array1d[int]:
  return wp.empty(0, dtype=int, device=wp.get_device(device_str))


@functools.cache
def _dummy_int2d(device_str: str) -> wp.array2d[int]:
  return wp.empty((0, 0), dtype=int, device=wp.get_device(device_str))


@functools.cache
def _dummy_u32(device_str: str) -> wp.array1d[wp.uint32]:
  return wp.empty(0, dtype=wp.uint32, device=wp.get_device(device_str))


@functools.cache
def _dummy_f32(device_str: str) -> wp.array1d[wp.float32]:
  return wp.empty(0, dtype=wp.float32, device=wp.get_device(device_str))


@final
@dataclasses.dataclass(slots=True)
class _FastModuleBundle:
  """Per-`(kind/alpha, regs, bound)` miss & hitgroup program groups and SBT tables for a scene."""

  module: OptixObject
  pco: api.PipelineCompileOptions
  misses: list[OptixObject]
  hitgroups: list[OptixObject]
  miss_record: wp.array[wp.uint8, [int]]
  hitgroup_records: wp.array[wp.uint8, [int]]


def _locked_exposure_bound(
  params: FastLaunchParams | RichLaunchParams,
  bound_fn: Callable[..., BoundEntries],
) -> BoundEntries:
  """Computes the bound-value entries for the locked inline auto-exposure transition
  (`skip_display: 1 -> 2`, clearing `OUT_HDR | OUT_HDR_SQRT`) without mutating `params`."""
  old_skip = params.env.params.skip_display
  old_bits = params.out.bits
  try:
    params.env.params.skip_display = 2
    params.out.bits = old_bits & ~(OUT_HDR | OUT_HDR_SQRT)
    return bound_fn(params)
  finally:
    params.env.params.skip_display = old_skip
    params.out.bits = old_bits


class _OptixPipelineBase:
  """Shared OptiX program-group, SBT, pipeline-link, launch-chunk, and teardown base."""

  _destroy_label: str = "thin OptiX"

  def __init__(self, scene: accel.OptixScene, device: wp.Device, params_size: int) -> None:
    self.device = device
    self.scene = scene
    self._ctx = scene.ctx
    self._caps = _scene_caps(scene)
    self._destroyed = False
    self._owned: list[OptixObject] = []
    self.pipelines: dict[str, OptixObject] = {}
    self.sbts: dict[str, api.ShaderBindingTable] = {}
    self._raygen_records: dict[str, wp.array[wp.uint8, [int]]] = {}
    self._params_size = params_size
    self._params_buf: dict[object, wp.array[wp.uint32, [int, int]]] = {}
    self._stored: dict[object, tuple[bytes, int] | None] = {}
    self._eager_slot: object = None

  def _group(self, ctx: DeviceContext, desc: api.ProgramGroupDesc, payload: api.PayloadType | None = None) -> OptixObject:
    g = ctx.program_group(desc, payload)
    self._owned.append(g)
    return g

  def _build_miss_and_hitgroups(
    self,
    ctx: DeviceContext,
    scene: accel.OptixScene,
    mod: OptixObject,
    options: CompileOptions,
    entries: dict[str, str],
    anyhit: frozenset[str],
    *,
    has_shadow_custom_is: bool,
  ) -> tuple[list[OptixObject], list[OptixObject]]:
    """Builds the 2 miss groups + triangle/curve/custom hit-group pairs for `scene`."""
    mod_h = mod.handle
    types = options.module.payloadTypes
    misses = [
      self._group(ctx, _single(api.PROGRAM_GROUP_KIND_MISS, mod, entries["__miss__render"]), types[k])
      for k in range(device_intrinsics.RAY_TYPES)
    ]

    def ah(name: str):
      return (mod_h, entries[name]) if name in anyhit else None

    def pair(ch, *, base: str | None, is_=None):
      cam_ah, sh_ah = (None, None) if base is None else (ah(base), ah(base + "_shadow"))
      return [
        self._group(ctx, _hitgroup(ch, ah=cam_ah, is_=is_[0] if is_ else None), types[0]),
        self._group(ctx, _hitgroup(None, ah=sh_ah, is_=is_[1] if is_ else None), types[1]),
      ]

    hitgroups = pair((mod_h, entries["__closesthit__triangle"]), base="__anyhit__triangle")
    curve_mod = curves_module(ctx, options) if scene.has_world_curves or scene.has_shared_curves else 0
    for shared, hkind in HitGroups.of(scene).members():
      suffix = "_shared" if shared else ""
      if hkind == CURVES:
        builtin = (curve_mod, None)
        ch_curve = (mod_h, entries["__closesthit__curve" + suffix])
        hitgroups += pair(ch_curve, base="__anyhit__curve" + suffix, is_=(builtin, builtin))
      else:
        cam_is = (mod_h, entries[intersection_name(hkind, shared=shared, shadow=False)])
        sh_is = (mod_h, entries[intersection_name(hkind, shared=shared, shadow=True)]) if has_shadow_custom_is else None
        hitgroups += pair((mod_h, entries["__closesthit__custom"]), base=None, is_=(cam_is, sh_is))
    return misses, hitgroups

  def _link_pipeline(self, pco: api.PipelineCompileOptions, groups: list[OptixObject]) -> OptixObject:
    """Links a `maxTraceDepth=1` OptiX pipeline and sets its stack size."""
    pipe = self._ctx.pipeline(pco, api.PipelineLinkOptions(maxTraceDepth=1), groups)
    self._owned.append(pipe)
    stack = api.accumulate_stack_sizes([g.handle for g in groups], pipe.handle)
    dc_t, dc_s, cont = api.compute_stack_sizes(stack, 1, 0, 0)
    set_stack_size(pipe, dc_t, dc_s, cont, 2)
    return pipe

  @staticmethod
  def _make_sbt(
    rg_rec: wp.array[wp.uint8, [int]],
    miss_rec: wp.array[wp.uint8, [int]],
    n_miss: int,
    hg_rec: wp.array[wp.uint8, [int]],
    n_hg: int,
  ) -> api.ShaderBindingTable:
    header = api.SBT_RECORD_HEADER_SIZE
    return api.ShaderBindingTable(
      raygenRecord=address(rg_rec),
      missRecordBase=address(miss_rec),
      missRecordStrideInBytes=header,
      missRecordCount=n_miss,
      hitgroupRecordBase=address(hg_rec),
      hitgroupRecordStrideInBytes=header,
      hitgroupRecordCount=n_hg,
    )

  def _dispatch_chunks(
    self, stream: wp.Stream, key: str, count: int, buf: wp.array[wp.uint32, [int, int]]
  ) -> None:
    """Issues 1D `optixLaunch` chunks for `key` over `count` threads on `stream`."""
    launch_fn = api.table().optixLaunch
    pipe_h = self.pipelines[key].handle
    sbt_ref = ctypes.byref(self.sbts[key])
    cu_stream = stream_handle(stream)
    assert buf.ptr is not None
    base_ptr = int(buf.ptr)
    for c, first in enumerate(range(0, count, MAX_LAUNCH)):
      n = min(MAX_LAUNCH, count - first)
      ptr = base_ptr + c * self._params_size
      api.check(launch_fn(pipe_h, cu_stream, ptr, self._params_size, sbt_ref, n, 1, 1), "optixLaunch")

  @property
  def destroyed(self) -> bool:
    """Whether this pipeline has been destroyed."""
    return self._destroyed

  def _clear_extra_state(self) -> None:
    """Hook for subclasses to clear extra caches on `destroy()`."""

  def destroy(self) -> None:
    """Releases owned pipelines and program groups (process-cached OptiX modules stay cached)."""
    if self._destroyed:
      return
    self._destroyed = True
    owned, self._owned = self._owned, []
    for obj in reversed(owned):
      try:
        obj.destroy()
      except Exception as e:  # noqa: BLE001
        warnings.warn(f"destroying a {self._destroy_label} object failed: {e}", stacklevel=2)
    self.pipelines.clear()
    self.sbts.clear()
    self._raygen_records.clear()
    self._params_buf.clear()
    self._stored.clear()
    self._clear_extra_state()

  def __del__(self) -> None:
    """Shutdown-safe fallback cleanup if the owner did not call `destroy()` explicitly."""
    if sys is None or sys.is_finalizing():
      return
    if not getattr(self, "_destroyed", True):
      try:
        self.destroy()
      except Exception:  # noqa: BLE001
        pass


@final
class OptixThinPipeline(_OptixPipelineBase):
  """Lightweight OptiX pipeline lazily linking thin raygens + scene hit groups from the shared
  thin OptiX module (`_get_thin_ptx_and_module`), with embedded `__constant__` launch parameters
  and cached parameter stores."""

  _destroy_label = "thin OptiX"

  def __init__(self, scene: accel.OptixScene, device: wp.Device) -> None:
    """Creates thin OptiX program groups and SBT records for `scene` on `device`."""
    super().__init__(scene, device, thin_programs.thin_params_size())
    self._ptx, self._module = _get_thin_ptx_and_module(scene.ctx, device, caps=self._caps)
    try:
      self._build(scene.ctx, scene)
    except BaseException:
      self.destroy()
      raise

  def _build(self, ctx: DeviceContext, scene: accel.OptixScene) -> None:
    record = thin_module_record(has_curves=self._caps[0], has_custom=self._caps[1], opacity_micromaps=self._caps[2])
    options = record_options(record, calls=())
    anyhit = thin_anyhit_programs()
    required = [
      *THIN_RAYGENS,
      "__miss__render",
      "__closesthit__triangle",
      "__closesthit__custom",
    ]
    for shared, kind in HitGroups.of(scene).members():
      if kind == CURVES:
        required.append("__closesthit__curve" + ("_shared" if shared else ""))
      else:
        required += [intersection_name(kind, shared=shared, shadow=s) for s in (False, True)]
    required += sorted(anyhit)
    entries = entry_names(self._ptx, required)

    raygens = {
      name: self._group(ctx, _single(api.PROGRAM_GROUP_KIND_RAYGEN, self._module, entries[name])) for name in THIN_RAYGENS
    }
    misses, hitgroups = self._build_miss_and_hitgroups(
      ctx, scene, self._module, options, entries, anyhit, has_shadow_custom_is=True
    )
    self._pco = options.pipeline
    self._raygens = raygens
    self._misses = misses
    self._hitgroups = hitgroups
    self._miss_record = _records(misses, self.device)
    self._hitgroup_records = _records(hitgroups, self.device)
    self._raygen_records = {name: _records([rg], self.device) for name, rg in raygens.items()}
    self.sbts = {
      name: self._make_sbt(rec, self._miss_record, len(misses), self._hitgroup_records, len(hitgroups))
      for name, rec in self._raygen_records.items()
    }

  def _ensure_pipeline(self, program: str) -> OptixObject:
    """Lazily links `program`'s OptiX pipeline on first use."""
    pipe = self.pipelines.get(program)
    if pipe is None:
      if device_caps(self.device).capturing():
        raise RuntimeError(f"thin OptiX pipeline {program} must be linked outside a capture first")
      pipe = self._link_pipeline(self._pco, [self._raygens[program], *self._misses, *self._hitgroups])
      self.pipelines[program] = pipe
      cap_slot = (program, 1, -1, -1)
      if cap_slot not in self._params_buf:
        self._params_buf[cap_slot] = wp.zeros((1, self._params_size // 4), dtype=wp.uint32, device=self.device)
    return pipe

  def prepare(self, program: str, max_count: int = 1) -> None:
    """Eagerly links `program`'s OptiX pipeline and allocates its capture parameter buffer outside
    a CUDA graph capture (used by disk-cached periodic/dynamic GI before Frame 1 capture)."""
    self._ensure_pipeline(program)
    nchunk = max(1, (max(max_count, 1) + MAX_LAUNCH - 1) // MAX_LAUNCH)
    cap_slot = (program, nchunk, -1, -1)
    if cap_slot not in self._params_buf:
      self._params_buf[cap_slot] = wp.zeros((nchunk, self._params_size // 4), dtype=wp.uint32, device=self.device)
    wp.load_module(params_lib.store_words.module, device=self.device)

  def launch(
    self,
    program: str,
    params: ThinLaunchParams,
    count: int,
    cut_fn: Callable[[ThinPipelineLike, str, int], None] | None = None,
  ) -> None:
    """Stores `params` (cached when unchanged) and launches `program` over `count` 1D indices."""
    if count <= 0:
      return
    self._ensure_pipeline(program)
    nchunk = (count + MAX_LAUNCH - 1) // MAX_LAUNCH
    capturing = device_caps(self.device).capturing()
    if not capturing:
      cap_slot = (program, nchunk, -1, -1)
      if cap_slot not in self._params_buf:
        self._params_buf[cap_slot] = wp.zeros((nchunk, self._params_size // 4), dtype=wp.uint32, device=self.device)
    slot = (program, nchunk, -1, -1) if capturing else (program, nchunk, params.world_offset, params.ray_offset)
    buf = self._params_buf.get(slot)
    key = None if capturing else (struct_bytes(params), count)
    if key is not None and buf is not None and self._stored.get(slot) == key:
      self._eager_slot = slot
    else:
      words, nword, offset_word = params_lib.store_inputs(params)
      if buf is None:
        if not capturing and len(self._params_buf) >= 64:
          # Drain in-flight optixLaunch reads on this stream before freeing cached param buffers.
          wp.synchronize_stream(wp.get_stream(self.device))
          for k in [k for k in self._params_buf if isinstance(k, tuple) and k[2] != -1]:
            self._params_buf.pop(k, None)
            self._stored.pop(k, None)
        buf = self._params_buf[slot] = wp.zeros((nchunk, nword), dtype=wp.uint32, device=self.device)
      per = MAX_LAUNCH if nchunk > 1 else 0
      wp.launch(
        params_lib.store_words,
        dim=(nchunk, nword),
        inputs=[words, nword, offset_word, wp.int64(per)],
        outputs=[buf],
        device=self.device,
      )
      self._stored[slot] = key
      self._eager_slot = None if capturing else slot
    if cut_fn is not None and capturing:
      cut_fn(self, program, count)
    else:
      self._trace_slot(wp.get_stream(self.device), program, count, slot)

  def trace(self, stream: wp.Stream, program: str, count: int) -> None:
    """Enqueues `optixLaunch` for `program` over `count` indices on `stream` (graph replay)."""
    if count <= 0:
      return
    nchunk = (count + MAX_LAUNCH - 1) // MAX_LAUNCH
    self._trace_slot(stream, program, count, (program, nchunk, -1, -1))

  def _trace_slot(
    self, stream: wp.Stream, program: str, count: int, slot: tuple[str, int, int, int]
  ) -> None:
    """Enqueues `optixLaunch` using the device parameter buffer at `slot`."""
    buf = self._params_buf[slot]
    if buf.ptr is None:
      raise RuntimeError(f"Thin OptiX launch of {program} before params buffer allocation")
    if self._eager_slot == slot:
      self._eager_slot = None
    else:
      self._stored[slot] = None
    self._dispatch_chunks(stream, program, count, buf)


class _OptixBoundPipelineBase(_OptixPipelineBase):
  """Shared bound-value specialization, steady-state graph-capture skip, and replay base for
  `OptixThinFastPipeline` and `OptixThinFastRichPipeline`."""

  _label: str = "bound OptiX"

  def __init__(self, scene: accel.OptixScene, device: wp.Device, params_size: int) -> None:
    super().__init__(scene, device, params_size)
    self._mod_bundles: dict[object, _FastModuleBundle] = {}
    self._raygens: dict[str, OptixObject] = {}
    self._captured_key: dict[tuple[str, int], tuple[bytes, int]] = {}
    self._captured_words: dict[tuple[str, int], tuple[object, int, int]] = {}
    self._rec_base: dict[str, str] = {}
    self.last_token: str | None = None

  @staticmethod
  def variant_token(program: str, max_registers: int, bound: BoundEntries, *, suffix: str = "") -> str:
    """Deterministic collision-free string token for `(program, max_registers, bound, suffix)`."""
    digest = hashlib.blake2b(repr((max_registers, bound, suffix)).encode(), digest_size=8).hexdigest()
    return f"{program}#{max_registers}#{digest}"

  def _build_bound_bundle(
    self,
    mod: OptixObject,
    record: ModuleRecord,
    entries: dict[str, str],
    anyhit: frozenset[str],
    *,
    has_shadow_custom_is: bool,
  ) -> _FastModuleBundle:
    options = record_options(record, calls=())
    misses, hitgroups = self._build_miss_and_hitgroups(
      self._ctx,
      self.scene,
      mod,
      options,
      entries,
      anyhit,
      has_shadow_custom_is=has_shadow_custom_is,
    )
    return _FastModuleBundle(
      module=mod,
      pco=options.pipeline,
      misses=misses,
      hitgroups=hitgroups,
      miss_record=_records(misses, self.device),
      hitgroup_records=_records(hitgroups, self.device),
    )

  def _link_bound_token(self, token: str, program: str, bundle: _FastModuleBundle, entries: dict[str, str]) -> None:
    rg = self._group(self._ctx, _single(api.PROGRAM_GROUP_KIND_RAYGEN, bundle.module, entries[program]))
    self._raygens[token] = rg
    self.pipelines[token] = self._link_pipeline(bundle.pco, [rg, *bundle.misses, *bundle.hitgroups])
    rg_rec = _records([rg], self.device)
    self._raygen_records[token] = rg_rec
    self.sbts[token] = self._make_sbt(
      rg_rec, bundle.miss_record, len(bundle.misses), bundle.hitgroup_records, len(bundle.hitgroups)
    )
    slot = (token, 1)
    if slot not in self._params_buf:
      self._params_buf[slot] = wp.zeros((1, self._params_size // 4), dtype=wp.uint32, device=self.device)

  def _launch_bound(
    self,
    program: str,
    params: FastLaunchParams | RichLaunchParams,
    count: int,
    cut_fn: Callable[[ThinPipelineLike, str, int], None] | None,
    *,
    max_registers: int,
    eff_bound: BoundEntries,
    bound_fn: Callable[..., BoundEntries],
    ensure_fn: Callable[[str, int, BoundEntries], str],
    prelink_locked_exposure: bool,
  ) -> None:
    token = ensure_fn(program, max_registers, eff_bound)
    self.last_token = token
    capturing = device_caps(self.device).capturing()
    nchunk = (count + MAX_LAUNCH - 1) // MAX_LAUNCH
    if not capturing and prelink_locked_exposure and params.env.params.skip_display == 1:
      locked_bound = _locked_exposure_bound(params, bound_fn)
      locked_token = ensure_fn(program, max_registers, locked_bound)
      locked_slot = (locked_token, nchunk)
      if locked_slot not in self._params_buf:
        self._params_buf[locked_slot] = wp.zeros((nchunk, self._params_size // 4), dtype=wp.uint32, device=self.device)
    slot = (token, nchunk)
    buf = self._params_buf.get(slot)
    if buf is None:
      if capturing:
        raise RuntimeError(f"{self._label} params buffer for {slot} must be allocated outside a capture first")
      buf = self._params_buf[slot] = wp.zeros((nchunk, self._params_size // 4), dtype=wp.uint32, device=self.device)

    key = (struct_bytes(params), count)
    launch_token = token
    if not capturing:
      if self._stored.get(slot) == key:
        self._eager_slot = slot
      else:
        words, nword, offset_word = params_lib.store_inputs(params)
        per = MAX_LAUNCH if nchunk > 1 else 0
        wp.launch(
          params_lib.store_words,
          dim=(nchunk, nword),
          inputs=[words, nword, offset_word, wp.int64(per)],
          outputs=[buf],
          device=self.device,
        )
        self._stored[slot] = key
        self._eager_slot = slot
    elif nchunk == 1 and self._stored.get(slot) == key and self._captured_key.get(slot) in (None, key):
      self._captured_key[slot] = key
      self._captured_words[slot] = params_lib.store_inputs(params)
      self._eager_slot = None
    else:
      words, nword, offset_word = params_lib.store_inputs(params)
      per = MAX_LAUNCH if nchunk > 1 else 0
      wp.launch(
        params_lib.store_words,
        dim=(nchunk, nword),
        inputs=[words, nword, offset_word, wp.int64(per)],
        outputs=[buf],
        device=self.device,
      )
      self._stored[slot] = None
      self._eager_slot = None
      if slot in self._captured_key:
        rec_token = f"{token}#rec"
        self.pipelines[rec_token] = self.pipelines[token]
        self.sbts[rec_token] = self.sbts[token]
        self._params_buf[(rec_token, nchunk)] = buf
        self._rec_base[rec_token] = token
        launch_token = rec_token

    if cut_fn is not None and capturing:
      cut_fn(self, launch_token, count)  # pyrefly: ignore[bad-argument-type]
    else:
      self._trace_slot(wp.get_stream(self.device), launch_token, count, (launch_token, nchunk))

  def trace(self, stream: wp.Stream, program: str, count: int) -> None:
    """Enqueues `optixLaunch` for variant token `program` over `count` threads on `stream`."""
    if count <= 0:
      return
    nchunk = (count + MAX_LAUNCH - 1) // MAX_LAUNCH
    self._trace_slot(stream, program, count, (program, nchunk))

  def _trace_slot(self, stream: wp.Stream, token: str, count: int, slot: tuple[str, int]) -> None:
    nchunk = (count + MAX_LAUNCH - 1) // MAX_LAUNCH
    buf = self._params_buf[slot]
    if buf.ptr is None:
      raise RuntimeError(f"{self._label} launch of {token} before params buffer allocation")
    if self._eager_slot == slot:
      self._eager_slot = None
    elif slot in self._captured_key:
      cap_key = self._captured_key[slot]
      if self._stored.get(slot) != cap_key:
        words, nword, offset_word = self._captured_words[slot]
        wp.launch(
          params_lib.store_words,
          dim=(1, nword),
          inputs=[words, nword, offset_word, wp.int64(0)],
          outputs=[buf],
          device=self.device,
          stream=stream,
        )
        self._stored[slot] = cap_key
    else:
      base_token = self._rec_base.get(token, token)
      self._stored[(base_token, nchunk)] = None
    self._dispatch_chunks(stream, token, count, buf)

  def _clear_extra_state(self) -> None:
    self._mod_bundles.clear()
    self._raygens.clear()
    self._captured_key.clear()
    self._captured_words.clear()
    self._rec_base.clear()
    self.last_token = None


@final
class OptixThinFastPipeline(_OptixBoundPipelineBase):
  """Zero-NVRTC-recompile inline fast-path OptiX pipeline backed by the fixed
  `raywarp_optix_thin_fast` PTX and per-`(caps, max_registers, bound)` bound-value modules."""

  _destroy_label = "inline fast OptiX"
  _label = "Inline fast OptiX"

  def __init__(self, scene: accel.OptixScene, device: wp.Device) -> None:
    """Loads the fixed inline fast-path PTX and parses its entry table for `scene`."""
    super().__init__(scene, device, thin_fast_programs.fast_params_size())
    self._ptx = _get_thin_fast_ptx(device)
    self._alpha_ptx: bytes | None = None
    self._alpha_entries: dict[str, str] | None = None
    self._anyhit = fast_anyhit_programs()
    self._shared_required = ["__miss__render", "__closesthit__triangle", "__closesthit__custom"]
    for shared, kind in HitGroups.of(scene).members():
      if kind == CURVES:
        self._shared_required.append("__closesthit__curve" + ("_shared" if shared else ""))
      else:
        self._shared_required += [intersection_name(kind, shared=shared, shadow=s) for s in (False, True)]
    self._shared_required += sorted(self._anyhit)
    self._entries = entry_names(self._ptx, [*FAST_CORE_RAYGENS, *self._shared_required])

  def _ensure_alpha(self) -> tuple[bytes, dict[str, str]]:
    """Lazily compiles and parses the `FAST_ALPHA_TAIL` companion PTX on first alpha-blend use."""
    if self._alpha_ptx is None or self._alpha_entries is None:
      if device_caps(self.device).capturing():
        raise RuntimeError("lazy fast alpha-tail OptiX PTX must be compiled outside a capture first")
      ptx = _get_thin_fast_alpha_ptx(self.device)
      self._alpha_ptx = ptx
      self._alpha_entries = entry_names(ptx, [FAST_ALPHA_TAIL, *self._shared_required])
    return self._alpha_ptx, self._alpha_entries

  def _ensure_module_bundle(
    self, max_registers: int, bound: BoundEntries, *, is_alpha: bool = False
  ) -> _FastModuleBundle:
    mkey = (is_alpha, max_registers, bound)
    bundle = self._mod_bundles.get(mkey)
    if bundle is not None:
      return bundle
    if device_caps(self.device).capturing():
      raise RuntimeError("inline fast OptiX module bundle must be built outside a capture first")
    ptx, entries = self._ensure_alpha() if is_alpha else (self._ptx, self._entries)
    mod = _get_thin_fast_module(
      self._ctx, self.device, ptx, is_alpha=is_alpha, caps=self._caps, max_registers=max_registers, bound=bound
    )
    record = fast_module_record(
      max_registers=max_registers,
      bound=bound,
      has_curves=self._caps[0],
      has_custom=self._caps[1],
      opacity_micromaps=self._caps[2],
    )
    bundle = self._build_bound_bundle(
      mod, record, entries, self._anyhit, has_shadow_custom_is=True
    )
    self._mod_bundles[mkey] = bundle
    return bundle

  def _ensure_pipeline(self, program: str, max_registers: int, bound: BoundEntries) -> str:
    token = self.variant_token(program, max_registers, bound)
    if token not in self.pipelines:
      if device_caps(self.device).capturing():
        raise RuntimeError(f"inline fast OptiX pipeline {program} must be linked outside a capture first")
      is_alpha = program == FAST_ALPHA_TAIL
      bundle = self._ensure_module_bundle(max_registers, bound, is_alpha=is_alpha)
      entries = self._alpha_entries if is_alpha else self._entries
      assert entries is not None
      self._link_bound_token(token, program, bundle, entries)
    return token

  def launch(
    self,
    program: str,
    params: FastLaunchParams,
    count: int,
    cut_fn: Callable[[ThinPipelineLike, str, int], None] | None = None,
    *,
    max_registers: int = FAST_MAX_REGISTERS,
    bound: BoundEntries | None = None,
    prelink_locked_exposure: bool = False,
  ) -> None:
    """Stores direct `__constant__` `FastLaunchParams` (cached when unchanged) and launches."""
    if count <= 0:
      return
    eff_bound = fast_bound_entries(params) if bound is None else bound
    self._launch_bound(
      program,
      params,
      count,
      cut_fn,
      max_registers=max_registers,
      eff_bound=eff_bound,
      bound_fn=fast_bound_entries,
      ensure_fn=self._ensure_pipeline,
      prelink_locked_exposure=prelink_locked_exposure,
    )


@final
class OptixThinFastRichPipeline(_OptixBoundPipelineBase):
  """Zero-NVRTC-recompile LAZY rich companion OptiX pipeline backed by split per-kind PTXs
  (`refl`/`glass`/`glass_opaque`/`spp`/`bounce`/`glass_bounce`, isotropic by default; 16-tap
  anisotropic compiled lazily when `aniso=True`) and per-`(caps, regs, bound)` modules."""

  _destroy_label = "lazy rich OptiX"
  _label = "Lazy rich OptiX"

  def __init__(self, scene: accel.OptixScene, device: wp.Device) -> None:
    """Initializes the lazy per-kind rich companion pipeline (compiles ZERO PTX until launched)."""
    super().__init__(scene, device, thin_fast_rich_programs.rich_params_size())
    self._ptx_by_kind: dict[tuple[RichKind, bool, bool, bool, bool], bytes] = {}
    self._entries_by_kind: dict[tuple[RichKind, bool, bool, bool, bool], dict[str, str]] = {}

  def _ensure_kind(
    self,
    kind: RichKind,
    *,
    aniso: bool = False,
    ies: bool = False,
    light_bvh: bool = False,
    light_linking: bool = False,
  ) -> tuple[bytes, dict[str, str]]:
    """Lazily compiles/caches split PTX and entry names for `(kind, aniso, ies, bvh, link)`."""
    use_aniso = aniso and kind not in (RICH_KIND_BOUNCE, RICH_KIND_GLASS_BOUNCE)
    kkey = (kind, use_aniso, ies, light_bvh, light_linking)
    ptx = self._ptx_by_kind.get(kkey)
    entries = self._entries_by_kind.get(kkey)
    if ptx is not None and entries is not None:
      return ptx, entries
    if device_caps(self.device).capturing():
      raise RuntimeError(f"lazy rich OptiX PTX ({kind}) must be compiled outside a capture first")
    ptx = _get_thin_fast_rich_ptx(
      self.device, kind, aniso=use_aniso, ies=ies, light_bvh=light_bvh, light_linking=light_linking
    )
    custom_shadows = (False, True)
    required = [RICH_RAYGEN_BY_KIND[kind], "__miss__render", "__closesthit__triangle", "__closesthit__custom"]
    for shared, hkind in HitGroups.of(self.scene).members():
      if hkind == CURVES:
        required.append("__closesthit__curve" + ("_shared" if shared else ""))
      else:
        required += [intersection_name(hkind, shared=shared, shadow=s) for s in custom_shadows]
    required += sorted(rich_anyhit_programs(kind))
    entries = entry_names(ptx, required)
    self._ptx_by_kind[kkey] = ptx
    self._entries_by_kind[kkey] = entries
    return ptx, entries

  def _ensure_module_bundle(
    self,
    kind: RichKind,
    max_registers: int,
    bound: BoundEntries,
    *,
    aniso: bool = False,
    ies: bool = False,
    light_bvh: bool = False,
    light_linking: bool = False,
  ) -> _FastModuleBundle:
    use_aniso = aniso and kind not in (RICH_KIND_BOUNCE, RICH_KIND_GLASS_BOUNCE)
    mkey = (kind, use_aniso, ies, light_bvh, light_linking, max_registers, bound)
    bundle = self._mod_bundles.get(mkey)
    if bundle is not None:
      return bundle
    if device_caps(self.device).capturing():
      raise RuntimeError("lazy rich OptiX module bundle must be built outside a capture first")
    ptx, entries = self._ensure_kind(
      kind, aniso=use_aniso, ies=ies, light_bvh=light_bvh, light_linking=light_linking
    )
    mod = _get_thin_fast_rich_module(
      self._ctx,
      self.device,
      ptx,
      kind=kind,
      aniso=use_aniso,
      ies=ies,
      light_bvh=light_bvh,
      light_linking=light_linking,
      caps=self._caps,
      max_registers=max_registers,
      bound=bound,
    )
    record = rich_module_record(
      max_registers=max_registers,
      bound=bound,
      has_curves=self._caps[0],
      has_custom=self._caps[1],
      opacity_micromaps=self._caps[2],
    )
    bundle = self._build_bound_bundle(
      mod,
      record,
      entries,
      rich_anyhit_programs(kind),
      has_shadow_custom_is=True,
    )
    self._mod_bundles[mkey] = bundle
    return bundle

  def _ensure_pipeline(
    self,
    program: str,
    max_registers: int,
    bound: BoundEntries,
    *,
    aniso: bool = False,
    ies: bool = False,
    light_bvh: bool = False,
    light_linking: bool = False,
  ) -> str:
    kind = rich_kind_for_program(program)
    use_aniso = aniso and kind not in (RICH_KIND_BOUNCE, RICH_KIND_GLASS_BOUNCE)
    suffix = rich_variant_suffix(kind, aniso=use_aniso, ies=ies, light_bvh=light_bvh, light_linking=light_linking)
    token = self.variant_token(program, max_registers, bound, suffix=suffix)
    if token not in self.pipelines:
      if device_caps(self.device).capturing():
        raise RuntimeError(f"lazy rich OptiX pipeline {program} must be linked outside a capture first")
      bundle = self._ensure_module_bundle(
        kind,
        max_registers,
        bound,
        aniso=use_aniso,
        ies=ies,
        light_bvh=light_bvh,
        light_linking=light_linking,
      )
      self._link_bound_token(token, program, bundle, self._entries_by_kind[(kind, use_aniso, ies, light_bvh, light_linking)])
    return token

  def prepare(
    self,
    passes: list[tuple[str, int]],
    params: RichLaunchParams,
    *,
    prelink_locked_exposure: bool,
    aniso: bool,
    ies: bool,
    light_bvh: bool,
    light_linking: bool,
  ) -> None:
    """Creates the OptiX modules of a frame's `passes` (`(program, max_registers)`, launched with
    `params`) that are missing, all at once on threads: a cold compile is one OptiX task per raygen
    (a core each), so one module after the other would wait for their sum."""
    bounds = [rich_bound_entries(params)]
    if prelink_locked_exposure and params.env.params.skip_display == 1:
      bounds.append(_locked_exposure_bound(params, rich_bound_entries))
    todo: dict[tuple[object, ...], tuple[RichKind, bool, int, BoundEntries]] = {}
    for program, regs in passes:
      kind = rich_kind_for_program(program)
      use_aniso = aniso and kind not in (RICH_KIND_BOUNCE, RICH_KIND_GLASS_BOUNCE)
      for bound in bounds:
        if (kind, use_aniso, ies, light_bvh, light_linking, regs, bound) not in self._mod_bundles:
          todo[(kind, use_aniso, regs, bound)] = (kind, use_aniso, regs, bound)
    if len(todo) < 2 or device_caps(self.device).capturing():
      return
    ptxs = {
      (kind, use_aniso): self._ensure_kind(kind, aniso=use_aniso, ies=ies, light_bvh=light_bvh, light_linking=light_linking)[0]
      for kind, use_aniso, _, _ in todo.values()
    }

    def create(job: tuple[RichKind, bool, int, BoundEntries]) -> None:
      kind, use_aniso, regs, bound = job
      _get_thin_fast_rich_module(
        self._ctx,
        self.device,
        ptxs[(kind, use_aniso)],
        kind=kind,
        aniso=use_aniso,
        ies=ies,
        light_bvh=light_bvh,
        light_linking=light_linking,
        caps=self._caps,
        max_registers=regs,
        bound=bound,
      )

    with concurrent.futures.ThreadPoolExecutor(len(todo), thread_name_prefix="rw_optix_module") as pool:
      list(pool.map(create, todo.values()))

  def launch(
    self,
    program: str,
    params: RichLaunchParams,
    count: int,
    cut_fn: Callable[[ThinPipelineLike, str, int], None] | None = None,
    *,
    max_registers: int = RICH_MAX_REGISTERS,
    bound: BoundEntries | None = None,
    prelink_locked_exposure: bool = False,
    aniso: bool = False,
    ies: bool = False,
    light_bvh: bool = False,
    light_linking: bool = False,
  ) -> None:
    """Stores direct `__constant__` `RichLaunchParams` (cached when unchanged) and launches."""
    if count <= 0:
      return
    eff_bound = rich_bound_entries(params) if bound is None else bound
    self._launch_bound(
      program,
      params,
      count,
      cut_fn,
      max_registers=max_registers,
      eff_bound=eff_bound,
      bound_fn=rich_bound_entries,
      ensure_fn=lambda prog, regs, bnd: self._ensure_pipeline(
        prog,
        regs,
        bnd,
        aniso=aniso,
        ies=ies,
        light_bvh=light_bvh,
        light_linking=light_linking,
      ),
      prelink_locked_exposure=prelink_locked_exposure,
    )


def _can_lock_inline_exposure(ctx: FrameContext) -> bool:
  """Whether inline locked auto-exposure can flip `skip_display: 1 -> 2` before Frame 1 enters
  `FrameGraphs.render()` CUDA graph capture (preserves `prelink_locked_exposure=False` for manual
  exposure and TAA presets where `ctx.history is not None`)."""
  s = ctx.settings
  return (
    s.auto_exposure()
    and s.exposure.adaptation == "locked"
    and not s.deferred_without_auto()
    and ctx.history is None
    and s.outputs.hdr is None
  )


@final
class OptixThinTracer:
  """Hardware OptiX implementation of `ThinTracer` backed by `OptixThinPipeline` (Wavefront),
  `OptixThinFastPipeline` (core 1-SPP inline fast path), and `OptixThinFastRichPipeline` (lazy
  companion for reflections, glass, thread-per-sample multi-SPP, distortion, AOVs, TAA)."""

  def __init__(
    self,
    scene: accel.OptixScene,
    device: wp.Device,
    cut_fn: Callable[[ThinPipelineLike, str, int], None] | None = None,
  ) -> None:
    """Wraps `scene` on `device` with lazy pipeline creation, optional `cut_fn`, and overlapped
    background PTX compilation."""
    self.scene = scene
    self.device = device
    self.cut_fn = cut_fn
    self._pipeline: OptixThinPipeline | None = None
    self._fast_pipeline: OptixThinFastPipeline | None = None
    self._rich_pipeline: OptixThinFastRichPipeline | None = None
    self._spp_accum: wp.array1d[wp.float32] | None = None
    self._rich_vis_inst: wp.array1d[wp.int32] | None = None
    self._alpha_tile: wp.array1d[wp.uint8] | None = None
    self._rich_vis_t: wp.array1d[wp.float32] | None = None
    self._rs_pos: wp.array1d[wp.vec3] | None = None
    self._rs_rot: wp.array1d[wp.mat33] | None = None
    self._soft_buf: wp.array1d[wp.uint32] | None = None
    self._unsh_buf: wp.array1d[wp.uint32] | None = None
    self._soft_meta: wp.array1d[wp.uint32] | None = None
    self._shadow_compact: ShadowCompactionState | None = None
    self._refl_queue: _OptixReflQueueBufs | None = None
    self._glass_queue_count: wp.array1d[int] | None = None
    self._glass_queue_slots: wp.array1d[wp.int32] | None = None
    self._glass_queue_ptrs: wp.array1d[wp.uint64] | None = None
    self._glass_queue_key: tuple[int, int, int] | None = None
    self._rich_aux_ptrs: wp.array1d[wp.uint64] | None = None
    self._rich_aux_key: tuple[int, ...] | None = None
    dev_str = str(wp.get_device(device))
    self._dummy_i = _dummy_int(dev_str)
    self._dummy_i2 = _dummy_int2d(dev_str)
    self._dummy_u32 = _dummy_u32(dev_str)
    self._dummy_f32 = _dummy_f32(dev_str)
    self._dummy_rs_pos = wp.zeros(1, dtype=wp.vec3, device=device)
    self._dummy_rs_rot = wp.zeros(1, dtype=wp.mat33, device=device)
    self._thin_geo_cache: tuple[int, int, int, int, int, ThinGeo] | None = None
    # Steady-state eager `LaunchParams` caches (AR-5 #10: skips ~475-537 us/frame struct rebuild).
    self._fast_params_cache: tuple[tuple[object, ...], FastLaunchParams, BoundEntries, int, tuple[object, ...]] | None = None
    self._rich_params_cache: tuple[tuple[object, ...], RichLaunchParams, BoundEntries, int, tuple[object, ...]] | None = None

  def pipeline(self) -> OptixThinPipeline:
    """Returns (lazily building if needed) the thin OptiX pipeline."""
    if self._pipeline is None:
      if device_caps(self.device).capturing():
        raise RuntimeError("a wavefront OptiX pipeline is needed inside a capture: render once outside it first")
      self._pipeline = OptixThinPipeline(self.scene, self.device)
    return self._pipeline

  def fast_pipeline(self) -> OptixThinFastPipeline:
    """Returns (lazily building if needed) the core 1-SPP inline fast-path OptiX pipeline."""
    if self._fast_pipeline is None:
      if device_caps(self.device).capturing():
        raise RuntimeError("an inline fast OptiX pipeline is needed inside a capture: render once outside it first")
      self._fast_pipeline = OptixThinFastPipeline(self.scene, self.device)
    return self._fast_pipeline

  def rich_pipeline(self) -> OptixThinFastRichPipeline:
    """Returns (lazily building if needed) the lazy rich companion OptiX pipeline."""
    if self._rich_pipeline is None:
      if device_caps(self.device).capturing():
        raise RuntimeError("a lazy rich OptiX pipeline is needed inside a capture: render once outside it first")
      self._rich_pipeline = OptixThinFastRichPipeline(self.scene, self.device)
    return self._rich_pipeline

  def _ensure_spp_accum(self, need: int) -> wp.array1d[wp.float32]:
    buf = self._spp_accum
    if buf is None or int(buf.shape[0]) < need:
      if device_caps(self.device).capturing():
        raise RuntimeError("multi-SPP accumulation buffer must be allocated outside a capture first")
      buf = wp.zeros(need, dtype=wp.float32, device=self.device)
      self._spp_accum = buf
    return buf

  def _ensure_alpha_tile(self, need: int) -> wp.array1d[wp.uint8]:
    arr = self._alpha_tile
    if arr is None or int(arr.shape[0]) < need:
      if device_caps(self.device).capturing():
        raise RuntimeError("fast alpha-tile buffer must be allocated outside a capture first")
      arr = wp.zeros(need, dtype=wp.uint8, device=self.device)
      self._alpha_tile = arr
    return arr

  def _ensure_rich_vis_inst(self, need: int) -> wp.array1d[wp.int32]:
    vi = self._rich_vis_inst
    if vi is None or int(vi.shape[0]) < need:
      if device_caps(self.device).capturing():
        raise RuntimeError("rich primary-visibility instance buffer must be allocated outside a capture first")
      vi = wp.zeros(need, dtype=wp.int32, device=self.device)
      self._rich_vis_inst = vi
    return vi

  def _ensure_rich_vis_t(self, need: int) -> wp.array1d[wp.float32]:
    vt = self._rich_vis_t
    if vt is None or int(vt.shape[0]) < need:
      if device_caps(self.device).capturing():
        raise RuntimeError("rich primary-visibility depth buffer must be allocated outside a capture first")
      vt = wp.zeros(need, dtype=wp.float32, device=self.device)
      self._rich_vis_t = vt
    return vt

  def _ensure_rs_poses(self, need: int) -> tuple[wp.array1d[wp.vec3], wp.array1d[wp.mat33]]:
    rp, rr = self._rs_pos, self._rs_rot
    if rp is None or rr is None or int(rp.shape[0]) < need:
      if device_caps(self.device).capturing():
        raise RuntimeError("rolling-shutter pose buffer must be allocated outside a capture first")
      rp = wp.zeros(need, dtype=wp.vec3, device=self.device)
      rr = wp.zeros(need, dtype=wp.mat33, device=self.device)
      self._rs_pos = rp
      self._rs_rot = rr
    return rp, rr

  def _ensure_soft_filter_bufs(
    self, need: int
  ) -> tuple[wp.array1d[wp.uint32], wp.array1d[wp.uint32], wp.array1d[wp.uint32]]:
    sb, ub, sm = self._soft_buf, self._unsh_buf, self._soft_meta
    if sb is None or ub is None or sm is None or int(sm.shape[0]) < need:
      if device_caps(self.device).capturing():
        raise RuntimeError("soft-shadow filter buffers must be allocated outside a capture first")
      sb = wp.zeros(need, dtype=wp.uint32, device=self.device)
      ub = wp.zeros(need, dtype=wp.uint32, device=self.device)
      sm = wp.zeros(need, dtype=wp.uint32, device=self.device)
      self._soft_buf = sb
      self._unsh_buf = ub
      self._soft_meta = sm
    return sb, ub, sm

  def _ensure_shadow_compaction(self, ctx: FrameContext, frame: Frame, ncam: int, nlight: int) -> ShadowCompactionState:
    comp = self._shadow_compact
    sizes = list(ctx.cameras.sizes[:ncam])
    if comp is None or not comp.matches(nworld=ctx.nworld, nray=ctx.nray, sizes=sizes, nlight=nlight):
      if device_caps(self.device).capturing():
        raise RuntimeError("shadow compaction buffers must be allocated outside a capture first")
      comp = ShadowCompactionState(
        scene=ctx.scene,
        layout=ctx.layout,
        frame=frame,
        nworld=ctx.nworld,
        nray=ctx.nray,
        sizes=sizes,
        nlight=nlight,
        device=self.device,
      )
      self._shadow_compact = comp
    return comp

  def _ensure_refl_queue(
    self,
    needed_rays: int,
    needed_res: int,
    *,
    coated: bool,
    glass: bool,
    glass_accum_floats: int,
  ) -> _OptixReflQueueBufs:
    """Returns reusable compacted `AR-1` C3 2-pass OptiX reflection queue buffers (`52/60/68 B/ray`,
    dead `prim_rad` skipped when `glass=True`, `r_slot`-indexed chunked `glass_accum`)."""
    cap = max(needed_rays, 1)
    res_cap = max(needed_res, 1)
    need_prim_rad = not glass
    g_floats = max(glass_accum_floats, 4) if glass else 4
    rq = self._refl_queue
    capturing = device_caps(self.device).capturing()
    if (
      rq is not None
      and rq.capacity >= cap
      and rq.res_cap >= res_cap
      and (not coated or rq.coated)
      and (not need_prim_rad or rq.has_prim_rad)
      and (not glass or (rq.glass and rq.glass_accum_floats >= g_floats))
      and (
        capturing
        or (
          cap >= rq.capacity // 2
          and res_cap >= rq.res_cap // 2
          and (coated or not rq.coated)
          and (glass or not rq.glass)
        )
      )
    ):
      return rq
    if capturing:
      raise RuntimeError("2-pass OptiX reflection queue must be allocated outside a capture first")
    has_prim_rad = need_prim_rad
    dev = self.device
    count = wp.zeros(3, dtype=int, device=dev)
    pix_id = wp.empty(cap, dtype=wp.vec2ui, device=dev)
    prim_rad = wp.empty(cap if has_prim_rad else 1, dtype=wp.vec4h, device=dev)
    origin_cone = wp.empty(cap, dtype=wp.vec4, device=dev)
    ray_dir = wp.empty(cap, dtype=wp.uint32, device=dev)
    open_spr = wp.empty(cap, dtype=wp.vec4h, device=dev)
    wt_cspr = wp.empty(cap, dtype=wp.vec4h, device=dev)
    normals_head = wp.empty(cap, dtype=wp.vec2ui, device=dev)
    coat_n = cap if coated else 1
    coat_dir = wp.empty(coat_n, dtype=wp.uint32, device=dev)
    coat_open = wp.empty(coat_n, dtype=wp.vec4h, device=dev)
    coat_weight = wp.zeros(coat_n, dtype=wp.uint32, device=dev)
    glass_accum = wp.zeros(g_floats, dtype=wp.float32, device=dev)
    glass_resolve = wp.empty(res_cap if glass else 1, dtype=wp.vec2ui, device=dev)
    table = [0] * RQ_PTRS_LEN
    table[RQ_COUNT] = int(count.ptr or 0)
    table[RQ_CAPACITY] = cap
    table[RQ_PIX_ID] = int(pix_id.ptr or 0)
    table[RQ_PRIM_RAD] = int(prim_rad.ptr or 0)
    table[RQ_ORIGIN_CONE] = int(origin_cone.ptr or 0)
    table[RQ_RAY_DIR] = int(ray_dir.ptr or 0)
    table[RQ_OPEN_SPR] = int(open_spr.ptr or 0)
    table[RQ_WT_CSPR] = int(wt_cspr.ptr or 0)
    table[RQ_NORMALS_HEAD] = int(normals_head.ptr or 0)
    table[RQ_COAT_DIR] = int(coat_dir.ptr or 0)
    table[RQ_COAT_OPEN] = int(coat_open.ptr or 0)
    table[RQ_COAT_WEIGHT] = int(coat_weight.ptr or 0)
    table[RQ_GLASS_ACCUM] = int(glass_accum.ptr or 0)
    table[RQ_GLASS_RESOLVE] = int(glass_resolve.ptr or 0)
    table[RQ_GLASS_RES_CAP] = res_cap if glass else 1
    ptrs = wp.array(table, dtype=wp.uint64, device=dev)
    rq = _OptixReflQueueBufs(
      capacity=cap,
      res_cap=res_cap,
      coated=coated,
      glass=glass,
      has_prim_rad=has_prim_rad,
      glass_accum_floats=g_floats,
      count=count,
      pix_id=pix_id,
      prim_rad=prim_rad,
      origin_cone=origin_cone,
      ray_dir=ray_dir,
      open_spr=open_spr,
      wt_cspr=wt_cspr,
      normals_head=normals_head,
      coat_dir=coat_dir,
      coat_open=coat_open,
      coat_weight=coat_weight,
      glass_accum=glass_accum,
      glass_resolve=glass_resolve,
      ptrs=ptrs,
    )
    self._refl_queue = rq
    return rq

  def _ensure_glass_queue(
    self, needed: int, *, shared_count: wp.array1d[int] | None = None
  ) -> tuple[wp.array1d[int], wp.array1d[wp.uint64]]:
    """Returns `(count_arr, ptrs_arr)` for K030 compacted glass continuation."""
    cap = max(needed, 1)
    slots = self._glass_queue_slots
    if slots is None or int(slots.shape[0]) < cap:
      if device_caps(self.device).capturing():
        raise RuntimeError("K030 glass queue must be allocated outside a capture first")
      slots = wp.empty(cap, dtype=wp.int32, device=self.device)
      self._glass_queue_slots = slots
    if shared_count is not None:
      cnt_arr = shared_count
      cnt_ptr = int(shared_count.ptr or 0) + 8
    else:
      if self._glass_queue_count is None:
        if device_caps(self.device).capturing():
          raise RuntimeError("K030 glass queue counter must be allocated outside a capture first")
        self._glass_queue_count = wp.zeros(3, dtype=int, device=self.device)
      cnt_arr = self._glass_queue_count
      cnt_ptr = int(cnt_arr.ptr or 0) + 8
    key = (cnt_ptr, int(slots.shape[0]), int(slots.ptr or 0))
    if self._glass_queue_ptrs is None or self._glass_queue_key != key:
      if device_caps(self.device).capturing():
        raise RuntimeError("K030 glass queue pointer table changed during CUDA graph capture")
      table = [0] * GQ_PTRS_LEN
      table[GQ_COUNT] = cnt_ptr
      table[GQ_CAPACITY] = int(slots.shape[0])
      table[GQ_SLOTS] = int(slots.ptr or 0)
      self._glass_queue_ptrs = wp.array(table, dtype=wp.uint64, device=self.device)
      self._glass_queue_key = key
    return cnt_arr, self._glass_queue_ptrs

  def _thin_geo(self, geo: WavefrontGeo) -> ThinGeo:
    key = (id(geo), geo.bits, geo.bits2, int(geo.rt_handle), int(geo.rt_shared))
    cached = self._thin_geo_cache
    if cached is not None and cached[:5] == key:
      return cached[5]
    tg = thin_geo_from(geo)
    self._thin_geo_cache = (*key, tg)
    return tg

  def _make_params(
    self,
    geo: WavefrontGeo,
    chunk: WavefrontChunk,
    spp: int,
    *,
    cams: Cameras | None = None,
    vis: VisBuffer | None = None,
    cb: ClosestBatch | None = None,
    sq: ShadowBatch | None = None,
    lit: Lights | None = None,
    shadow_light_idx: wp.array1d[wp.int32] | None = None,
    extra_flags: int = 0,
    launch_stride: int = 0,
  ) -> ThinLaunchParams:
    sc = self.scene
    p = ThinLaunchParams()
    p.geo = self._thin_geo(geo)
    if cams is not None:
      p.cams = cams
    p.prev_camera_ptr = wp.uint64(chunk.prev_camera.ptr or 0) if chunk.prev_camera.shape[0] > 0 else wp.uint64(0)
    p.prev_count_ptr = wp.uint64(chunk.prev_count.ptr or 0) if chunk.prev_count.shape[0] > 0 else wp.uint64(0)
    p.jitter_ptr = wp.uint64(chunk.jitter.ptr or 0) if chunk.jitter.shape[0] > 0 else wp.uint64(0)
    p.light_extras_ptr = (
      wp.uint64(lit.extras.ptr or 0) if (lit is not None and lit.extras.shape[0] > 0) else wp.uint64(0)
    )
    p.shadow_light_idx_ptr = (
      wp.uint64(shadow_light_idx.ptr or 0)
      if (shadow_light_idx is not None and shadow_light_idx.shape[0] > 0)
      else wp.uint64(0)
    )
    p.shadow_light_idx_len = int(shadow_light_idx.shape[0]) if shadow_light_idx is not None else 0
    p.curve_instance = sc.worlds.curve_instance if sc.has_world_curves else self._dummy_i
    p.prim_code = sc.worlds.prim_code if sc.primitive_types else self._dummy_i2
    p.shared_curve_instance = sc.shared.curve_instance if sc.has_shared_curves else self._dummy_i
    p.shared_prim_code = sc.shared.prim_code if sc.shared_primitive_types else self._dummy_i2
    p.face_normal = sc.tables.meshes.face_normal if sc.has_mesh else self._dummy_u32
    if vis is not None:
      p.vis = vis
    if cb is not None:
      p.closest_batch = cb
    if sq is not None:
      p.shadow_batch = thin_shadow_batch_from(sq)
    p.offset = wp.int64(0)
    p.world_offset = chunk.world_offset
    p.chunk_worlds = chunk.chunk_worlds
    p.ray_offset = chunk.ray_offset
    p.chunk_nray = chunk.chunk_nray
    p.nworld = chunk.nunit
    p.spp = spp
    p.trace_flags = chunk.trace_flags | extra_flags
    p.launch_stride = launch_stride
    return p

  def trace_primary(
    self,
    ctx: FrameContext,
    frame: Frame,  # noqa: ARG002
    geo: WavefrontGeo,
    cams: Cameras,
    chunk: WavefrontChunk,
    vis: VisBuffer,
    spp: int,
  ) -> None:
    """Traces Stage 1 primary visibility rays via OptiX into `vis`."""
    pipe = self.pipeline()
    p = self._make_params(geo, chunk, spp, cams=cams, vis=vis)
    prog = thin_raygen_name(ctx.camera_model)
    pipe.launch(prog, p, chunk.chunk_worlds * chunk.chunk_nray * spp * spp, self.cut_fn)

  def trace_closest_batch(
    self,
    ctx: FrameContext,  # noqa: ARG002
    frame: Frame,  # noqa: ARG002
    geo: WavefrontGeo,
    cams: Cameras,  # noqa: ARG002
    chunk: WavefrontChunk,
    cb: ClosestBatch,
    *,
    max_count: int | None = None,
  ) -> None:
    """Traces Stage 3B/3C/GI/Area closest-hit ray batch `cb` via OptiX (1 ray/thread)."""
    pipe = self.pipeline()
    n = cb.capacity if max_count is None else min(cb.capacity, max_count)
    p = self._make_params(geo, chunk, chunk.spp, cb=cb, launch_stride=n)
    pipe.launch(THIN_CLOSEST_BATCH, p, n, self.cut_fn)

  def trace_shadow_batch(
    self,
    ctx: FrameContext,  # noqa: ARG002
    frame: Frame,  # noqa: ARG002
    geo: WavefrontGeo,
    cams: Cameras,  # noqa: ARG002
    chunk: WavefrontChunk,
    sq: ShadowBatch,
    *,
    max_count: int | None = None,
    direct: bool = False,
    lit: Lights | None = None,
    shadow_light_idx: wp.array1d[wp.int32] | None = None,
    light_linking: bool = False,
  ) -> None:
    """Traces Stage 3A/GI/Grid/Area shadow batch `sq` via OptiX (1 ray/thread, including single-pass
    hardware any-hit `shadowLink` when `light_linking=True`)."""
    pipe = self.pipeline()
    n = sq.capacity if max_count is None else min(sq.capacity, max_count)
    extra = (THIN_DIRECT_SHADOW if direct else 0) | (THIN_LIGHT_LINKING if light_linking else 0)
    p = self._make_params(
      geo,
      chunk,
      chunk.spp,
      sq=sq,
      lit=lit if light_linking else None,
      shadow_light_idx=shadow_light_idx if light_linking else None,
      extra_flags=extra,
      launch_stride=n,
    )
    pipe.launch(THIN_SHADOW_BATCH, p, n, self.cut_fn)

  def trim(
    self,
    *,
    need_refl: bool = False,
    need_soft: bool = False,
    need_glass: bool = False,
    need_vis: bool = False,
    need_vis_t: bool = False,
    need_spp: bool = False,
    need_compact: bool = False,
    need_rs: bool = False,
    need_alpha_tile: bool = False,
  ) -> None:
    """Releases unused inline-tier companion buffers outside CUDA graph capture."""
    if device_caps(self.device).capturing():
      return
    freed = False
    if not need_refl and self._refl_queue is not None:
      self._refl_queue = None
      freed = True
    if not need_soft and (self._soft_buf is not None or self._unsh_buf is not None or self._soft_meta is not None):
      self._soft_buf = None
      self._unsh_buf = None
      self._soft_meta = None
      freed = True
    if not need_glass and (
      self._glass_queue_slots is not None
      or self._glass_queue_count is not None
      or self._glass_queue_ptrs is not None
    ):
      self._glass_queue_slots = None
      self._glass_queue_count = None
      self._glass_queue_ptrs = None
      self._glass_queue_key = None
      freed = True
    if not need_vis and self._rich_vis_inst is not None:
      self._rich_vis_inst = None
      freed = True
    if not need_vis_t and self._rich_vis_t is not None:
      self._rich_vis_t = None
      freed = True
    if not need_spp and self._spp_accum is not None:
      self._spp_accum = None
      freed = True
    if not need_compact and self._shadow_compact is not None:
      self._shadow_compact = None
      freed = True
    if not need_rs and (self._rs_pos is not None or self._rs_rot is not None):
      self._rs_pos = None
      self._rs_rot = None
      freed = True
    if not need_alpha_tile and self._alpha_tile is not None:
      self._alpha_tile = None
      freed = True
    if freed:
      self._fast_params_cache = None
      self._rich_params_cache = None

  def render_inline_fast(  # noqa: PLR0915 (populates/caches direct __constant__ FastLaunchParams)
    self,
    ctx: FrameContext,
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    out: OutputArrays,
    trace_flags: int,
    *,
    textured: bool,
    coated: bool,
    has_flex: bool = False,
    alpha_blend: bool = False,
  ) -> None:
    """Renders one core 1-SPP pinhole PBR (opaque or simple non-refractive alpha-blend, or
    geometry-only depth/seg) frame in ONE single bound `optixLaunch` via `raywarp_optix_thin_fast`
    (never touches `thin_fast_rich`). Caches steady-state `FastLaunchParams` across eager frames."""
    self.trim(need_alpha_tile=alpha_blend)
    pipe = self.fast_pipeline()
    sc = self.scene
    ncam = cams.nrender
    uniform_tiled = ncam >= 1 and len(ctx.cameras.sizes) == ncam and len(set(ctx.cameras.sizes)) == 1
    flags = trace_flags
    if uniform_tiled:
      flags |= THIN_SINGLE_CAM
      if ncam > 1:
        flags |= FAST_UNIFORM_MULTICAM
    if has_flex:
      flags |= FAST_FLEX
    if alpha_blend:
      flags |= FAST_ALPHA_BLEND

    if uniform_tiled:
      w, h = ctx.cameras.sizes[0]
      tiles_x = (w + 7) // 8
      tiles_y = (h + 3) // 4
      tiles_per_world = tiles_x * tiles_y
      total_threads = ctx.nunit * ncam * tiles_per_world * 32
    else:
      w = h = tiles_x = tiles_per_world = 0
      total_threads = ctx.nunit * ctx.nray

    alpha_ptr = 0
    alpha_len = 0
    if alpha_blend:
      need_tiles = max((total_threads + 31) // 32, 1)
      alpha_tile = self._ensure_alpha_tile(need_tiles)
      alpha_tile.zero_()
      alpha_ptr = int(alpha_tile.ptr or 0)
      alpha_len = int(alpha_tile.shape[0])

    curve_arr = sc.worlds.curve_instance if sc.has_world_curves else self._dummy_i
    prim_arr = sc.worlds.prim_code if sc.primitive_types else self._dummy_i2
    shared_curve_arr = sc.shared.curve_instance if sc.has_shared_curves else self._dummy_i
    shared_prim_arr = sc.shared.prim_code if sc.shared_primitive_types else self._dummy_i2
    fn_arr = sc.tables.meshes.face_normal if sc.has_mesh else self._dummy_u32

    fast_key = (
      id(geo),
      id(mats),
      id(lit),
      id(cams),
      id(env),
      id(out),
      int(geo.rt_handle),
      int(geo.rt_shared),
      geo.bits,
      geo.bits2,
      geo.rt.flags,
      geo.rt.budget,
      lit.nlight,
      lit.bits,
      ncam,
      ctx.nunit,
      ctx.nray,
      env.bits,
      env.params.skip_display,
      env.params.lighting_flags,
      env.params.rt.flags,
      out.bits,
      out.half,
      flags,
      uniform_tiled,
      w,
      h,
      alpha_ptr,
      alpha_len,
      int(curve_arr.ptr or 0),
      int(prim_arr.ptr or 0),
      int(shared_curve_arr.ptr or 0),
      int(shared_prim_arr.ptr or 0),
      int(fn_arr.ptr or 0),
    )
    cached = self._fast_params_cache
    if cached is not None and cached[0] == fast_key:
      p, bound, total_threads = cached[1], cached[2], cached[3]
    else:
      p = FastLaunchParams()
      p.geo = fast_geo_from(geo, mats)
      p.lit = _tf_common.fast_lights_from(lit)
      p.cams = _tf_common.inline_cameras_from(cams)
      p.env = _tf_common.fast_env_from(env)
      p.out = _tf_common.fast_out_from(out)
      p.curve_instance = curve_arr
      p.prim_code = prim_arr
      p.shared_curve_instance = shared_curve_arr
      p.shared_prim_code = shared_prim_arr
      p.face_normal = fn_arr
      p.offset = wp.int64(0)
      p.nunit = ctx.nunit
      p.nray = ctx.nray
      p.trace_flags = flags
      if uniform_tiled:
        m_tiles, s_tiles = barrett_params(max(tiles_per_world, 1))
        m_ncam, s_ncam = barrett_params(max(ncam, 1))
        m_tx, s_tx = barrett_params(max(tiles_x, 1))
        p.single_cam_w = w
        p.single_cam_h = h
        p.tiles_x = tiles_x
        p.tiles_per_world = tiles_per_world
        p.tile_ncam = ncam
        p.total_threads = total_threads
        p.barrett_m_tiles = wp.uint32(m_tiles)
        p.barrett_s_tiles = wp.uint32(s_tiles)
        p.barrett_m_ncam = wp.uint32(m_ncam)
        p.barrett_s_ncam = wp.uint32(s_ncam)
        p.barrett_m_tx = wp.uint32(m_tx)
        p.barrett_s_tx = wp.uint32(s_tx)
        p.barrett_m_nray = wp.uint32(0)
        p.barrett_s_nray = wp.uint32(0)
      else:
        m_nray, s_nray = barrett_params(max(ctx.nray, 1))
        p.single_cam_w = 0
        p.single_cam_h = 0
        p.tiles_x = 1
        p.tiles_per_world = 1
        p.tile_ncam = 1
        p.total_threads = total_threads
        p.barrett_m_tiles = wp.uint32(0)
        p.barrett_s_tiles = wp.uint32(0)
        p.barrett_m_ncam = wp.uint32(0)
        p.barrett_s_ncam = wp.uint32(0)
        p.barrett_m_tx = wp.uint32(0)
        p.barrett_s_tx = wp.uint32(0)
        p.barrett_m_nray = wp.uint32(m_nray)
        p.barrett_s_nray = wp.uint32(s_nray)
      p.alpha_tile_ptr = wp.uint64(alpha_ptr)
      p.alpha_tile_len = alpha_len
      bound = fast_bound_entries(p)
      self._fast_params_cache = (fast_key, p, bound, total_threads, (geo, mats, lit, cams, env, out))

    prog = fast_raygen_name(textured=textured, coated=coated)
    arch = int(getattr(device_caps(self.device), "arch", 0))
    max_regs = fast_max_registers(coated=coated, arch=arch)
    # Pre-link `skip_display=2` outside capture ONLY when inline locked auto-exposure can flip
    # `1 -> 2` before Frame 1 enters `FrameGraphs.render()` capture (e.g. `RenderSettings.fast()`
    # with `exposure.mode="auto"`), while keeping `False` for manual exposure and TAA presets.
    prelink_locked = _can_lock_inline_exposure(ctx)
    pipe.launch(
      prog,
      p,
      total_threads,
      self.cut_fn,
      max_registers=max_regs,
      bound=bound,
      prelink_locked_exposure=prelink_locked,
    )
    if alpha_blend:
      pipe.launch(
        FAST_ALPHA_TAIL,
        p,
        total_threads,
        self.cut_fn,
        max_registers=112,
        bound=bound,
        prelink_locked_exposure=prelink_locked,
      )

  def render_inline_rich(  # noqa: C901, PLR0915 (populates/caches direct __constant__ RichLaunchParams)
    self,
    ctx: FrameContext,
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    out: OutputArrays,
    trace_flags: int,
    *,
    textured: bool,
    coated: bool,
    spp: int = 1,
    reflections: bool = False,
    glass: bool = False,
    has_primary_glass: bool | None = None,
    has_reflective_translucent: bool = True,
    area_lights: bool = False,
    cam_model: int = CAM_PINHOLE,
    centred_first: bool = False,
    has_flex: bool = False,
    light_grid: bool = False,
    light_cap: bool = False,
    hit_light_cap: bool = False,
    light_panels: bool = False,
    light_linking: bool = False,
    light_bvh: bool = False,
    ies: bool | None = None,
    aniso: bool = False,
    soft_shadows: bool = False,
    soft_filter: bool = False,
    shadow_compact: bool = False,
    rolling_shutter: bool = False,
    svgf: bool = False,
    frame: Frame | None = None,
    seed: wp.array1d[wp.int32] | None = None,
  ) -> None:
    """Renders one eligible rich frame via the split LAZY `raywarp_optix_thin_fast_{refl,glass,spp}`
    module. Caches steady-state `RichLaunchParams` across unchanged eager frames."""
    pipe = self.rich_pipeline()
    sc = self.scene
    ncam = cams.nrender
    uniform_tiled = ncam >= 1 and len(ctx.cameras.sizes) == ncam and len(set(ctx.cameras.sizes)) == 1
    need_motion = ctx.history is not None
    use_svgf = svgf and spp == 1 and ctx.history is not None
    use_rs = rolling_shutter and ctx.history is not None and ncam > 0
    ray_dof = ctx.settings.post.dof_mode == "ray" and ctx.settings.post.dof_aperture > 0.0
    flags = trace_flags
    if uniform_tiled:
      flags |= THIN_SINGLE_CAM
      if ncam > 1:
        flags |= FAST_UNIFORM_MULTICAM
    if has_flex:
      flags |= FAST_FLEX
    if reflections:
      flags |= THIN_REFLECT
    if textured:
      flags |= RICH_TEXTURED
    if coated:
      flags |= RICH_COATED
    if need_motion:
      flags |= RICH_TAA_MOTION
    if spp > 1 and centred_first:
      flags |= RICH_CENTRED_FIRST
    if light_grid:
      flags |= RICH_LIGHT_GRID
    if light_cap:
      flags |= RICH_LIGHT_CAP
    if light_panels:
      flags |= RICH_LIGHT_PANELS
    if aniso:
      flags |= RICH_ANISO
    if soft_shadows:
      flags |= RICH_SOFT_SHADOWS
    if use_rs:
      flags |= RICH_ROLLING_SHUTTER
    if use_svgf:
      flags |= RICH_SVGF
    if lit.nvisible > 0:
      flags |= RICH_VISIBLE_LIGHTS
    if ray_dof:
      flags |= RICH_RAY_DOF
    rich_flags = (RICH_F_LIGHT_LINKING if light_linking else 0) | (RICH_F_LIGHT_BVH if light_bvh else 0)

    curve_arr = sc.worlds.curve_instance if sc.has_world_curves else self._dummy_i
    prim_arr = sc.worlds.prim_code if sc.primitive_types else self._dummy_i2
    shared_curve_arr = sc.shared.curve_instance if sc.has_shared_curves else self._dummy_i
    shared_prim_arr = sc.shared.prim_code if sc.shared_primitive_types else self._dummy_i2
    fn_arr = sc.tables.meshes.face_normal if sc.has_mesh else self._dummy_u32

    use_soft_filter = soft_filter and spp == 1 and ncam > 0
    sf_samples = 2 if ctx.settings.shadows.samples == 2 else 1
    p_soft_filter = sf_samples if use_soft_filter else 0
    use_compact = shadow_compact and spp == 1 and ncam > 0 and ctx.history is not None and frame is not None
    p_shadow_compact = 1 if use_compact else 0

    spp2 = spp * spp
    use_spp_accum = spp > 1
    spp_thread_mult = spp2 if use_spp_accum else 1
    if uniform_tiled:
      w, h = ctx.cameras.sizes[0]
      tiles_x = (w + 7) // 8
      tiles_y = (h + 3) // 4
      tiles_per_world = tiles_x * tiles_y
      threads_per_world = ncam * tiles_per_world * spp_thread_mult * 32
      total_threads = ctx.nunit * threads_per_world
    else:
      w = h = tiles_x = tiles_per_world = 0
      threads_per_world = ctx.nray * spp_thread_mult
      total_threads = ctx.nunit * threads_per_world

    primary_glass = glass if has_primary_glass is None else has_primary_glass
    use_k030 = primary_glass and spp == 1 and total_threads > 0
    use_glass_opaque_only = glass and (not primary_glass) and spp == 1 and total_threads > 0
    use_2pass_refl = reflections and spp == 1 and total_threads > 0
    can_use_out_depth = bool(out.bits & OUT_DEPTH) and ncam > 0 and all(
      (wt & kernel_structs.WANT_DEPTH) != 0 for wt in ctx.cameras.wants[:ncam]
    )
    need_vis_t = need_motion and ctx.history is not None and not can_use_out_depth
    self.trim(
      need_refl=use_2pass_refl,
      need_soft=use_soft_filter,
      need_glass=use_k030,
      need_vis=need_motion,
      need_vis_t=need_vis_t,
      need_spp=use_spp_accum,
      need_compact=use_compact,
      need_rs=use_rs,
    )

    accum_arr = self._dummy_f32
    spp_accum_ptr = 0
    if use_spp_accum:
      need_accum = max(ctx.nworld * ctx.nray * 4, 4)
      accum_arr = self._ensure_spp_accum(need_accum)
      spp_accum_ptr = int(accum_arr.ptr or 0)

    # Whole-world aligned chunking (`AR-1` C3): keeps every world intact across Penumbra +
    # `_rich_vis_inst` + reflection queues (100% L2-resident, 0 cross-world dependencies).
    chunk_lim = OPTIX_REFL_CHUNK_THREADS
    if spp == 1 and threads_per_world > 0 and threads_per_world <= chunk_lim:
      chunk_worlds = max(1, min(ctx.nunit, chunk_lim // threads_per_world))
      chunk_threads = chunk_worlds * threads_per_world
    else:
      chunk_worlds = 1 if ctx.nunit > 0 else 0
      chunk_threads = min(total_threads, chunk_lim) if total_threads > 0 else 0
    chunk_pix = min(total_threads, chunk_threads) if total_threads > 0 else 0
    chunk_buf_npix = max(chunk_worlds * ctx.nray, 1) if spp == 1 else max(ctx.nworld * ctx.nray, 1)

    vis_inst: wp.array1d[wp.int32] | None = None
    vis_t_arr = self._dummy_f32
    vis_inst_ptr = 0
    vis_t_ptr = 0
    jitter_ptr = 0
    if need_motion and ctx.history is not None:
      tmp = ctx.history.struct
      vis_inst = self._ensure_rich_vis_inst(chunk_buf_npix)
      vis_inst_ptr = int(vis_inst.ptr or 0)
      if need_vis_t:
        vis_t_arr = self._ensure_rich_vis_t(chunk_buf_npix)
        vis_t_ptr = int(vis_t_arr.ptr or 0)
      jitter_ptr = int(tmp.jitter.ptr or 0) if ctx.settings.taa_enabled() else 0

    seed_ptr = 0
    temporal_frame_ptr = 0
    if soft_shadows or use_soft_filter or use_compact:
      seed_ptr = int(seed.ptr or 0) if seed is not None else 0
      temporal_frame_ptr = int(ctx.history.struct.frame.ptr or 0) if ctx.history is not None else 0

    soft_buf: wp.array1d[wp.uint32] | None = None
    unsh_buf: wp.array1d[wp.uint32] | None = None
    soft_meta: wp.array1d[wp.uint32] | None = None
    soft_buf_ptr = 0
    unsh_buf_ptr = 0
    soft_meta_ptr = 0
    if use_soft_filter:
      soft_buf, unsh_buf, soft_meta = self._ensure_soft_filter_bufs(chunk_buf_npix)
      soft_buf_ptr = int(soft_buf.ptr or 0)
      unsh_buf_ptr = int(unsh_buf.ptr or 0)
      soft_meta_ptr = int(soft_meta.ptr or 0)

    comp: ShadowCompactionState | None = None
    sh_compact_ptr = 0
    if use_compact and ctx.history is not None and frame is not None:
      comp = self._ensure_shadow_compaction(ctx, frame, ncam, lit.nlight)
      tmp_c = ctx.history.struct
      comp.prepare(cams=cams, tmp=tmp_c, lit_lights=lit.lights, frame=frame, static_poses=ctx.static_poses)
      sh_compact_ptr = int(comp.ptrs.ptr or 0)

    rs_pos_arr = self._dummy_rs_pos
    rs_rot_arr = self._dummy_rs_rot
    rs_stride = 0
    rs_pos_ptr = 0
    rs_rot_ptr = 0
    rs_ncam = 0
    if use_rs and ctx.history is not None:
      tmp_rs = ctx.history.struct
      max_h = max(h for _w, h in ctx.cameras.sizes)
      need_rs = max(ctx.nworld * ncam * max_h, 1)
      rs_pos_arr, rs_rot_arr = self._ensure_rs_poses(need_rs)
      wp.launch(
        make_precompute_rolling_shutter(),
        dim=ctx.nunit * ncam * max_h,
        inputs=[cams, tmp_rs.prev_camera, tmp_rs.count, ctx.nunit, ncam, max_h],
        outputs=[rs_pos_arr, rs_rot_arr],
        device=self.device,
      )
      rs_stride = max_h
      rs_pos_ptr = int(rs_pos_arr.ptr or 0)
      rs_rot_ptr = int(rs_rot_arr.ptr or 0)
      rs_ncam = ncam

    rq: _OptixReflQueueBufs | None = None
    refl_queue_ptr = 0
    if use_2pass_refl:
      ray_cap_chunk = ((chunk_pix * 5 + 3) // 4) if (glass and has_reflective_translucent) else chunk_pix
      rq = self._ensure_refl_queue(
        needed_rays=ray_cap_chunk,
        needed_res=chunk_pix,
        coated=coated,
        glass=glass,
        glass_accum_floats=chunk_pix * 4 if glass else 4,
      )
      refl_queue_ptr = int(rq.ptrs.ptr or 0)
    gq_count_arr: wp.array1d[int] | None = None
    glass_queue_ptr = 0
    if use_k030:
      gq_count_arr, gq_ptrs = self._ensure_glass_queue(
        chunk_pix, shared_count=rq.count if rq is not None else None
      )
      glass_queue_ptr = int(gq_ptrs.ptr or 0)

    svgf_diff_irrad_ptr = 0
    svgf_spec_rad_ptr = 0
    svgf_diff_albedo_ptr = 0
    svgf_refl_dist_ptr = 0
    if use_svgf and ctx.history is not None:
      tmp_s = ctx.history.struct
      svgf_diff_irrad_ptr = int(tmp_s.diffuse_irrad.ptr or 0)
      svgf_spec_rad_ptr = int(tmp_s.specular_rad.ptr or 0)
      svgf_diff_albedo_ptr = int(tmp_s.diffuse_albedo.ptr or 0)
      svgf_refl_dist_ptr = int(tmp_s.refl_dist.ptr or 0)
    trans_aabb_ptr = int(sc.translucent_aabb.ptr or 0) if (glass and sc.translucent_aabb is not None) else 0

    aux_vals = (
      int(fn_arr.ptr or 0),
      int(fn_arr.shape[0]),
      spp_accum_ptr,
      jitter_ptr,
      vis_inst_ptr,
      vis_t_ptr,
      seed_ptr,
      temporal_frame_ptr,
      rs_pos_ptr,
      rs_rot_ptr,
      rs_stride,
      rs_ncam,
      soft_buf_ptr,
      unsh_buf_ptr,
      soft_meta_ptr,
      sh_compact_ptr,
      refl_queue_ptr,
      int(curve_arr.ptr or 0),
      int(curve_arr.shape[0]),
      int(prim_arr.ptr or 0),
      int(prim_arr.shape[1]),
      int(shared_curve_arr.ptr or 0),
      int(shared_curve_arr.shape[0]),
      int(shared_prim_arr.ptr or 0),
      int(shared_prim_arr.shape[1]),
      glass_queue_ptr,
      svgf_diff_irrad_ptr,
      svgf_spec_rad_ptr,
      svgf_diff_albedo_ptr,
      svgf_refl_dist_ptr,
      trans_aabb_ptr,
    )
    if self._rich_aux_ptrs is None:
      if device_caps(self.device).capturing():
        raise RuntimeError("rich aux pointer table must be allocated outside a capture first")
      self._rich_aux_ptrs = wp.zeros(AUX_PTRS_LEN, dtype=wp.uint64, device=self.device)
      self._rich_aux_key = None
    if self._rich_aux_key != aux_vals:
      if device_caps(self.device).capturing():
        raise RuntimeError("rich aux pointer table changed during CUDA graph capture")
      wp.copy(self._rich_aux_ptrs, wp.array(np.array(aux_vals, dtype=np.uint64), dtype=wp.uint64, device="cpu"))
      self._rich_aux_key = aux_vals
    aux_ptrs_addr = int(self._rich_aux_ptrs.ptr or 0)

    rich_key = (
      id(geo),
      id(mats),
      id(lit),
      id(cams),
      id(env),
      id(out),
      int(geo.rt_handle),
      int(geo.rt_shared),
      geo.bits,
      geo.bits2,
      geo.rt.flags,
      geo.rt.budget,
      geo.rt.hit_light_cap,
      hit_light_cap,
      lit.nlight,
      lit.bits,
      lit.nvisible,
      ncam,
      ctx.nunit,
      ctx.nray,
      env.bits,
      env.params.skip_display,
      env.params.lighting_flags,
      env.params.rt.flags,
      env.params.rt.glossy,
      out.bits,
      out.half,
      flags,
      rich_flags,
      cam_model,
      spp,
      p_soft_filter,
      p_shadow_compact,
      uniform_tiled,
      w,
      h,
      aux_ptrs_addr,
    )
    cached_r = self._rich_params_cache
    if cached_r is not None and cached_r[0] == rich_key:
      p, bound, total_threads = cached_r[1], cached_r[2], cached_r[3]
      p.offset = wp.int64(0)
      p.unit_offset = 0
    else:
      p = RichLaunchParams()
      p.geo = rich_geo_from(geo, mats)
      if not hit_light_cap and p.geo.rt.hit_light_cap != 0:
        rt_copy = copy.copy(p.geo.rt)
        rt_copy.hit_light_cap = 0
        p.geo.rt = rt_copy
      p.lit = _tf_common.rich_lights_from(lit)
      p.cams = _tf_common.inline_cameras_from(cams)
      p.env = _tf_common.rich_env_from(env)
      p.out = _tf_common.rich_out_from(out)
      p.aux_ptrs = wp.uint64(aux_ptrs_addr)
      p.offset = wp.int64(0)
      p.nunit = ctx.nunit
      p.unit_offset = 0
      p.nray = ctx.nray
      p.trace_flags = flags
      p.rich_flags = rich_flags
      p.cam_model = cam_model
      p.spp = spp
      p.soft_filter = p_soft_filter
      p.shadow_compact = p_shadow_compact
      if use_spp_accum:
        m_spp2, s_spp2 = barrett_params(spp2)
        m_spp, s_spp = barrett_params(spp)
        p.barrett_m_spp2 = wp.uint32(m_spp2)
        p.barrett_m_spp = wp.uint32(m_spp)
        p.barrett_s_sub = wp.uint32((s_spp2 & 0xFF) | ((s_spp & 0xFF) << 8))
      else:
        p.barrett_m_spp2 = wp.uint32(0)
        p.barrett_m_spp = wp.uint32(0)
        p.barrett_s_sub = wp.uint32(0)
      if uniform_tiled:
        m_tiles, s_tiles = barrett_params(max(tiles_per_world, 1))
        m_ncam, s_ncam = barrett_params(max(ncam, 1))
        m_tx, s_tx = barrett_params(max(tiles_x, 1))
        p.single_cam_w = w
        p.single_cam_h = h
        p.tiles_x = tiles_x
        p.tiles_per_world = tiles_per_world
        p.tile_ncam = ncam
        p.total_threads = total_threads
        p.barrett_m_tiles = wp.uint32(m_tiles)
        p.barrett_m_ncam = wp.uint32(m_ncam)
        p.barrett_m_tx = wp.uint32(m_tx)
        p.barrett_m_nray = wp.uint32(0)
        p.barrett_s_tile = wp.uint32((s_tiles & 0xFF) | ((s_ncam & 0xFF) << 8) | ((s_tx & 0xFF) << 16))
      else:
        m_nray, s_nray = barrett_params(max(ctx.nray, 1))
        p.single_cam_w = 0
        p.single_cam_h = 0
        p.tiles_x = 1
        p.tiles_per_world = 1
        p.tile_ncam = 1
        p.total_threads = total_threads
        p.barrett_m_tiles = wp.uint32(0)
        p.barrett_m_ncam = wp.uint32(0)
        p.barrett_m_tx = wp.uint32(0)
        p.barrett_m_nray = wp.uint32(m_nray)
        p.barrett_s_tile = wp.uint32((s_nray & 0xFF) << 24)
      bound = rich_bound_entries(p)
      self._rich_params_cache = (rich_key, p, bound, total_threads, (geo, mats, lit, cams, env, out))

    use_ies = bool(lit.bits & toggles.CLASS_IES) if ies is None else ies
    prelink_locked = _can_lock_inline_exposure(ctx)
    prog = RICH_GLASS_OPAQUE if use_glass_opaque_only else rich_raygen_name(spp=spp, glass=glass)
    arch = int(getattr(device_caps(self.device), "arch", 0))
    textured = ctx.effective.textures
    max_regs = rich_max_registers(
      program=prog,
      coated=coated,
      reflections=reflections,
      area_lights=area_lights,
      light_grid=light_grid,
      arch=arch,
      textured=textured,
    )
    sw0 = ctx.cameras.sizes[0][0] if uniform_tiled else 0
    sh0 = ctx.cameras.sizes[0][1] if uniform_tiled else 0
    k_motion = make_write_rich_motion() if (need_motion and ctx.history is not None) else None
    if spp == 1 and total_threads > 0 and chunk_worlds > 0:
      k_zero_rq = make_zero_optix_refl_queue() if (use_2pass_refl or use_k030) else None
      opaque_regs = (
        rich_max_registers(
          program=RICH_GLASS_OPAQUE,
          coated=coated,
          reflections=reflections,
          area_lights=area_lights,
          light_grid=light_grid,
          arch=arch,
          textured=textured,
        )
        if use_k030
        else max_regs
      )
      bounce_prog = RICH_GLASS_BOUNCE if glass else RICH_BOUNCE
      bounce_regs = (
        rich_max_registers(
          program=bounce_prog,
          coated=coated,
          reflections=True,
          area_lights=area_lights,
          light_grid=light_grid,
          arch=arch,
          textured=textured,
        )
        if use_2pass_refl
        else 0
      )
      k_res_glass = make_resolve_glass_refl() if (use_2pass_refl and glass) else None
      passes = [(prog, max_regs)]
      if use_k030:
        passes.append((RICH_GLASS_OPAQUE, opaque_regs))
      if use_2pass_refl:
        passes.append((bounce_prog, bounce_regs))
      pipe.prepare(
        passes,
        p,
        prelink_locked_exposure=prelink_locked,
        aniso=aniso,
        ies=use_ies,
        light_bvh=light_bvh,
        light_linking=light_linking,
      )
      for u0 in range(0, ctx.nunit, chunk_worlds):
        u_cnt = min(chunk_worlds, ctx.nunit - u0)
        world_chunk_threads = u_cnt * threads_per_world
        world_base_off = u0 * threads_per_world
        p.unit_offset = u0
        sub_off = 0
        while sub_off < world_chunk_threads:
          n_chunk = min(chunk_lim, world_chunk_threads - sub_off)
          p.offset = wp.int64(world_base_off + sub_off)
          if use_2pass_refl or use_k030:
            assert k_zero_rq is not None
            cnt_zero = rq.count if rq is not None else gq_count_arr
            assert cnt_zero is not None
            wp.launch(k_zero_rq, dim=1, inputs=[cnt_zero], device=self.device)
          if use_k030:
            pipe.launch(
              RICH_GLASS_OPAQUE,
              p,
              n_chunk,
              self.cut_fn,
              max_registers=opaque_regs,
              bound=bound,
              prelink_locked_exposure=prelink_locked,
              aniso=aniso,
              ies=use_ies,
              light_bvh=light_bvh,
              light_linking=light_linking,
            )
          pipe.launch(
            prog,
            p,
            n_chunk,
            self.cut_fn,
            max_registers=max_regs,
            bound=bound,
            prelink_locked_exposure=prelink_locked,
            aniso=aniso,
            ies=use_ies,
            light_bvh=light_bvh,
            light_linking=light_linking,
          )
          if use_2pass_refl:
            assert rq is not None
            ray_mult_cap = ((n_chunk * 5 + 3) // 4) if (glass and has_reflective_translucent) else n_chunk
            bounce_dim = min(rq.capacity, ray_mult_cap)
            pipe.launch(
              bounce_prog,
              p,
              bounce_dim,
              self.cut_fn,
              max_registers=bounce_regs,
              bound=bound,
              prelink_locked_exposure=prelink_locked,
              ies=use_ies,
              light_bvh=light_bvh,
              light_linking=light_linking,
            )
            if glass:
              assert k_res_glass is not None
              wp.launch(
                k_res_glass,
                dim=min(rq.res_cap, n_chunk),
                inputs=[cams, env, rq.count, rq.glass_resolve, rq.glass_accum, rq.res_cap],
                outputs=[out],
                device=self.device,
              )
          sub_off += n_chunk
        if use_soft_filter:
          assert soft_buf is not None and unsh_buf is not None and soft_meta is not None
          launch_filter_soft_shadows(
            ctx,
            cams,
            out,
            soft_buf,
            unsh_buf,
            soft_meta,
            sf_samples,
            self.device,
            unit_offset=u0,
            nunit=u_cnt,
          )
        if k_motion is not None and ctx.history is not None:
          assert vis_inst is not None
          wp.launch(
            k_motion,
            dim=(u_cnt, ctx.nray),
            inputs=[geo, cams, vis_inst, vis_t_arr, rs_pos_arr, rs_rot_arr, rs_stride, ncam, ctx.nray, sw0, sh0, cam_model, u0],
            outputs=[out, ctx.history.struct],
            device=self.device,
          )
      p.offset = wp.int64(0)
      p.unit_offset = 0
    else:
      pipe.launch(
        prog,
        p,
        total_threads,
        self.cut_fn,
        max_registers=max_regs,
        bound=bound,
        prelink_locked_exposure=prelink_locked,
        aniso=aniso,
        ies=use_ies,
        light_bvh=light_bvh,
        light_linking=light_linking,
      )
      if use_spp_accum:
        wp.launch(
          make_finalize_spp_accum(),
          dim=(ctx.nunit, ctx.nray),
          inputs=[cams, env, accum_arr, ctx.nray, sw0, sh0, ncam],
          outputs=[out],
          device=self.device,
        )
      if k_motion is not None and ctx.history is not None:
        assert vis_inst is not None
        wp.launch(
          k_motion,
          dim=(ctx.nunit, ctx.nray),
          inputs=[geo, cams, vis_inst, vis_t_arr, rs_pos_arr, rs_rot_arr, rs_stride, ncam, ctx.nray, sw0, sh0, cam_model, 0],
          outputs=[out, ctx.history.struct],
          device=self.device,
        )

    if use_compact and comp is not None and ctx.history is not None:
      comp.classify(
        cams=cams,
        tmp=ctx.history.struct,
        out=out,
        lit_lights=lit.lights,
        nunit=ctx.nunit,
        sizes=ctx.cameras.sizes[:ncam],
        adrs=ctx.cameras.adr[:ncam],
        uniform_tiled=uniform_tiled,
      )

  def close(self) -> None:
    """Destroys owned OptiX pipelines and scratch buffers, if created."""
    if self._pipeline is not None:
      self._pipeline.destroy()
      self._pipeline = None
    if self._fast_pipeline is not None:
      self._fast_pipeline.destroy()
      self._fast_pipeline = None
    if self._rich_pipeline is not None:
      self._rich_pipeline.destroy()
      self._rich_pipeline = None
    self._spp_accum = None
    self._rich_vis_inst = None
    self._alpha_tile = None
    self._rich_vis_t = None
    self._rs_pos = None
    self._rs_rot = None
    self._soft_buf = None
    self._unsh_buf = None
    self._soft_meta = None
    self._shadow_compact = None
    self._refl_queue = None
    self._glass_queue_count = None
    self._glass_queue_slots = None
    self._glass_queue_ptrs = None
    self._glass_queue_key = None
    self._rich_aux_ptrs = None
    self._rich_aux_key = None
    self._thin_geo_cache = None
    self._fast_params_cache = None
    self._rich_params_cache = None
