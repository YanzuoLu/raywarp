"""Hardware OptiX thin-trace pipeline (`OptixThinPipeline`) and `ThinTracer` implementation
(`OptixThinTracer`) backed by ONE process-cached fixed OptiX module per `(DeviceContext, arch)`.

One PTX and one `ModuleRecord` (zero bound values, `maxTraceDepth=1`, `numPayloadTypes=2`) serve
every scene, setting, output layout, `aa.spp`, camera model, GI bake, light grid, area-shadow, and
RTAO pass with zero OptiX recompiles. PTX compilation can be started in the background ahead of
first launch via `start_thin_ptx_compile` so it overlaps scene acceleration-structure builds.
"""

from __future__ import annotations

import copy
import ctypes
import dataclasses
import functools
import hashlib
import sys
import threading
import warnings
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp.core.build.kernel_cache import kernel_code
from raywarp.core.kernels.abi.output_layout import OUT_HDR, OUT_HDR_SQRT
from raywarp.core.kernels.wf_common import (
  CAM_PINHOLE,
  THIN_DIRECT_SHADOW,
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
  RICH_GLASS_BOUNCE,
  RICH_GLASS_OPAQUE,
  RICH_KIND_GLASS,
  RICH_KIND_GLASS_BOUNCE,
  RICH_KIND_GLASS_OPAQUE,
  RICH_KIND_REFL,
  RICH_LIGHT_CAP,
  RICH_LIGHT_GRID,
  RICH_LIGHT_PANELS,
  RICH_MAX_REGISTERS,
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
  RQ_COAT_SPREAD,
  RQ_COAT_WEIGHT,
  RQ_CONE_SPREAD,
  RQ_COUNT,
  RQ_GLASS_ACCUM,
  RQ_GLASS_RES_CAP,
  RQ_GLASS_RESOLVE,
  RQ_NORMALS_HEAD,
  RQ_OPEN_RGB,
  RQ_ORIGIN,
  RQ_PIX_ID,
  RQ_PRIM_RAD,
  RQ_PTRS_LEN,
  RQ_RAY_DIR,
  RQ_WEIGHT,
  RichKind,
  RichLaunchParams,
  make_filter_soft_shadows,
  make_finalize_spp_accum,
  make_precompute_rolling_shutter,
  make_resolve_glass_refl,
  make_write_rich_motion,
  make_zero_optix_refl_queue,
  rich_anyhit_programs,
  rich_bound_entries,
  rich_geo_from,
  rich_kind_for_program,
  rich_max_registers,
  rich_module_record,
  rich_ptx_key,
  rich_raygen_name,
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
)
from raywarp.core.trace.optix.group import CURVES, HitGroups
from raywarp.core.trace.optix.pipeline import (
  MAX_LAUNCH,
  PtxCompile,
  _hitgroup,
  _records,
  _single,
  curves_module,
  entry_names,
  record_options,
)

if TYPE_CHECKING:
  from collections.abc import Callable

  from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.shade.lights.punctual import Lights
  from raywarp.core.shade.materials.material import LayeredMaterials
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.optix import accel
  from raywarp.core.trace.optix.context import DeviceContext

# Compacted 2-pass OptiX reflection chunk ceiling (16M threads = 1 chunk for 1w 1080p / 4K /
# 64w x 512^2; chunks 128w x 1024^2 cleanly to bound queue VRAM; Pass 2 launches 1 thread/slot
# straight-line so OptiX hardware raygen scheduling runs without grid-stride tail stalls).
OPTIX_REFL_CHUNK_THREADS: Final = 16_777_216


@final
@dataclasses.dataclass
class _OptixReflQueueBufs:
  """Device backing arrays and flat `uint64[17]` pointer table for 2-pass OptiX reflections."""

  capacity: int
  res_cap: int
  coated: bool
  glass: bool
  glass_accum_floats: int
  count: wp.array1d[int]
  pix_id: wp.array1d[wp.vec3i]
  prim_rad: wp.array1d[wp.vec3]
  origin: wp.array1d[wp.vec3]
  ray_dir: wp.array1d[wp.vec3]
  open_rgb: wp.array1d[wp.vec3]
  weight: wp.array1d[wp.vec3]
  cone_spread: wp.array1d[wp.vec2]
  normals_head: wp.array1d[wp.vec2ui]
  coat_dir: wp.array1d[wp.vec3]
  coat_spread: wp.array1d[wp.float32]
  coat_open: wp.array1d[wp.vec3]
  coat_weight: wp.array1d[wp.vec3]
  glass_accum: wp.array1d[wp.float32]
  glass_resolve: wp.array1d[wp.vec3i]
  ptrs: wp.array1d[wp.uint64]


type ThinPipelineLike = OptixThinPipeline | OptixThinFastPipeline | OptixThinFastRichPipeline
type BoundEntries = tuple[tuple[int, str], ...]

# Process-wide cache of the ONE fixed thin OptiX module per (device_context_id, arch) so switching
# scenes, settings, outputs, `aa.spp`, or camera models triggers zero OptiX recompiles.
_THIN_CACHE_LOCK: Final = threading.Lock()
_THIN_PTX_CACHE: Final[dict[int, bytes]] = {}
_THIN_PTX_JOBS: Final[dict[int, PtxCompile]] = {}
_THIN_MODULE_CACHE: Final[dict[tuple[int, int], OptixObject]] = {}
_THIN_COMPILE_COUNT: list[int] = [0]

# Process-wide cache of the ONE fixed core 1-SPP inline fast-path PTX per `arch` and bound OptiX
# modules per `(device_context_id, arch, max_registers, bound_entries)` (0.0 s NVRTC recompile).
_FAST_CACHE_LOCK: Final = threading.Lock()
_FAST_PTX_CACHE: Final[dict[int, bytes]] = {}
_FAST_PTX_JOBS: Final[dict[int, PtxCompile]] = {}
_FAST_ALPHA_PTX_CACHE: Final[dict[int, bytes]] = {}
_FAST_ALPHA_PTX_JOBS: Final[dict[int, PtxCompile]] = {}
_FAST_MODULE_CACHE: Final[dict[tuple[int, int, bool, int, BoundEntries], OptixObject]] = {}
_FAST_COMPILE_COUNT: list[int] = [0]
_FAST_PTX_COMPILE_COUNT: list[int] = [0]

# Process-wide cache of the 3 split LAZY rich companion PTXs (`refl` / `glass` / `spp`) per
# `(arch, kind)` and bound OptiX modules per `(ctx, arch, kind, max_registers, bound)`.
# NEVER populated when running core 1-SPP opaque pinhole `FAST`, and only compiles the specific
# kind actually executed by the scene (4-6x faster cold compile!).
_RICH_CACHE_LOCK: Final = threading.Lock()
_RICH_PTX_CACHE: Final[dict[tuple[int, RichKind], bytes]] = {}
_RICH_PTX_JOBS: Final[dict[tuple[int, RichKind], PtxCompile]] = {}
_RICH_MODULE_CACHE: Final[dict[tuple[int, int, RichKind, int, BoundEntries], OptixObject]] = {}
_RICH_COMPILE_COUNT: list[int] = [0]
_RICH_PTX_COMPILE_COUNT: list[int] = [0]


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


def start_thin_fast_rich_ptx_compile(device: wp.Device, kind: RichKind = RICH_KIND_REFL) -> PtxCompile | None:
  """Starts compiling split lazy rich companion OptiX PTX `kind` (`refl` / `glass` / `spp`) for
  `device` in the background (idempotent; returns None if PTX is already cached)."""
  arch = ptx_arch(device)
  pkey = (arch, kind)
  with _RICH_CACHE_LOCK:
    if pkey in _RICH_PTX_CACHE:
      return None
    job = _RICH_PTX_JOBS.get(pkey)
    if job is None:
      job = PtxCompile(
        RICH_BUILDERS[kind], arch, rich_ptx_key(arch, kind), code_version=kernel_code.program_digest("rich")
      )
      _RICH_PTX_JOBS[pkey] = job
    return job


def _get_thin_fast_rich_ptx(device: wp.Device, kind: RichKind = RICH_KIND_REFL) -> bytes:
  """Returns the process-cached split lazy rich companion PTX for `(device, kind)`, reusing any
  in-flight background `PtxCompile` without holding `_RICH_CACHE_LOCK`."""
  arch = ptx_arch(device)
  pkey = (arch, kind)
  job: PtxCompile | None = None
  with _RICH_CACHE_LOCK:
    ptx = _RICH_PTX_CACHE.get(pkey)
    if ptx is None:
      job = _RICH_PTX_JOBS.get(pkey)
      if job is None:
        job = PtxCompile(
          RICH_BUILDERS[kind], arch, rich_ptx_key(arch, kind), code_version=kernel_code.program_digest("rich")
        )
        _RICH_PTX_JOBS[pkey] = job
  if ptx is None:
    assert job is not None
    try:
      ptx = job.result()
    except BaseException:
      with _RICH_CACHE_LOCK:
        if _RICH_PTX_JOBS.get(pkey) is job:
          _RICH_PTX_JOBS.pop(pkey, None)
      raise
    with _RICH_CACHE_LOCK:
      existing_ptx = _RICH_PTX_CACHE.get(pkey)
      if existing_ptx is not None:
        ptx = existing_ptx
      else:
        _RICH_PTX_CACHE[pkey] = ptx
        _RICH_PTX_COMPILE_COUNT[0] += 1
      if _RICH_PTX_JOBS.get(pkey) is job:
        _RICH_PTX_JOBS.pop(pkey, None)
  return ptx


def _get_thin_fast_rich_module(
  ctx: DeviceContext,
  device: wp.Device,
  ptx: bytes,
  *,
  kind: RichKind = RICH_KIND_REFL,
  max_registers: int = RICH_MAX_REGISTERS,
  bound: BoundEntries = (),
) -> OptixObject:
  """Returns cached split lazy rich OptiX module for `(ctx, arch, kind, max_registers, bound)`."""
  arch = ptx_arch(device)
  mod_key = (getattr(ctx, "handle", id(ctx)), arch, kind, max_registers, bound)
  with _RICH_CACHE_LOCK:
    mod = _RICH_MODULE_CACHE.get(mod_key)
  if mod is not None:
    return mod
  created = modules.create(ctx, ptx, rich_module_record(max_registers=max_registers, bound=bound))
  with _RICH_CACHE_LOCK:
    existing = _RICH_MODULE_CACHE.get(mod_key)
    if existing is not None:
      mod = existing
    else:
      _RICH_MODULE_CACHE[mod_key] = created
      _RICH_COMPILE_COUNT[0] += 1
      mod = created
  if mod is not created:
    created.destroy()
  return mod


def start_thin_fast_ptx_compile(device: wp.Device) -> PtxCompile | None:
  """Starts compiling the single fixed inline fast-path OptiX PTX for `device` in the background
  (idempotent; returns None if PTX is already cached)."""
  arch = ptx_arch(device)
  with _FAST_CACHE_LOCK:
    if arch in _FAST_PTX_CACHE:
      return None
    job = _FAST_PTX_JOBS.get(arch)
    if job is None:
      job = PtxCompile(
        thin_fast_programs.build_thin_fast, arch, fast_ptx_key(arch), code_version=kernel_code.program_digest("fast")
      )
      _FAST_PTX_JOBS[arch] = job
    return job


def _get_thin_fast_ptx(device: wp.Device) -> bytes:
  """Returns the ONE process-cached inline fast-path PTX for `device`, reusing any in-flight
  background `PtxCompile` without holding `_FAST_CACHE_LOCK`."""
  arch = ptx_arch(device)
  job: PtxCompile | None = None
  with _FAST_CACHE_LOCK:
    ptx = _FAST_PTX_CACHE.get(arch)
    if ptx is None:
      job = _FAST_PTX_JOBS.get(arch)
      if job is None:
        job = PtxCompile(
          thin_fast_programs.build_thin_fast, arch, fast_ptx_key(arch), code_version=kernel_code.program_digest("fast")
        )
        _FAST_PTX_JOBS[arch] = job
  if ptx is None:
    assert job is not None
    try:
      ptx = job.result()
    except BaseException:
      with _FAST_CACHE_LOCK:
        if _FAST_PTX_JOBS.get(arch) is job:
          _FAST_PTX_JOBS.pop(arch, None)
      raise
    with _FAST_CACHE_LOCK:
      existing_ptx = _FAST_PTX_CACHE.get(arch)
      if existing_ptx is not None:
        ptx = existing_ptx
      else:
        _FAST_PTX_CACHE[arch] = ptx
        _FAST_PTX_COMPILE_COUNT[0] += 1
      if _FAST_PTX_JOBS.get(arch) is job:
        _FAST_PTX_JOBS.pop(arch, None)
  return ptx


def start_thin_fast_alpha_ptx_compile(device: wp.Device) -> PtxCompile | None:
  """Starts compiling the lazy `FAST_ALPHA_TAIL` companion OptiX PTX for `device` in the
  background (never called for 100% opaque `FAST` scenes)."""
  arch = ptx_arch(device)
  with _FAST_CACHE_LOCK:
    if arch in _FAST_ALPHA_PTX_CACHE:
      return None
    job = _FAST_ALPHA_PTX_JOBS.get(arch)
    if job is None:
      job = PtxCompile(
        thin_fast_programs.build_thin_fast_alpha,
        arch,
        fast_ptx_key(arch, alpha_tail=True),
        code_version=kernel_code.program_digest("fast"),
      )
      _FAST_ALPHA_PTX_JOBS[arch] = job
    return job


def _get_thin_fast_alpha_ptx(device: wp.Device) -> bytes:
  """Returns the process-cached lazy `FAST_ALPHA_TAIL` companion PTX for `device`."""
  arch = ptx_arch(device)
  job: PtxCompile | None = None
  with _FAST_CACHE_LOCK:
    ptx = _FAST_ALPHA_PTX_CACHE.get(arch)
    if ptx is None:
      job = _FAST_ALPHA_PTX_JOBS.get(arch)
      if job is None:
        job = PtxCompile(
          thin_fast_programs.build_thin_fast_alpha,
          arch,
          fast_ptx_key(arch, alpha_tail=True),
          code_version=kernel_code.program_digest("fast"),
        )
        _FAST_ALPHA_PTX_JOBS[arch] = job
  if ptx is None:
    assert job is not None
    try:
      ptx = job.result()
    except BaseException:
      with _FAST_CACHE_LOCK:
        if _FAST_ALPHA_PTX_JOBS.get(arch) is job:
          _FAST_ALPHA_PTX_JOBS.pop(arch, None)
      raise
    with _FAST_CACHE_LOCK:
      existing_ptx = _FAST_ALPHA_PTX_CACHE.get(arch)
      if existing_ptx is not None:
        ptx = existing_ptx
      else:
        _FAST_ALPHA_PTX_CACHE[arch] = ptx
      if _FAST_ALPHA_PTX_JOBS.get(arch) is job:
        _FAST_ALPHA_PTX_JOBS.pop(arch, None)
  return ptx


def _get_thin_fast_module(
  ctx: DeviceContext,
  device: wp.Device,
  ptx: bytes,
  *,
  is_alpha: bool = False,
  max_registers: int = FAST_MAX_REGISTERS,
  bound: BoundEntries = (),
) -> OptixObject:
  """Returns the process-cached OptiX module for `(ctx, arch, is_alpha, max_registers, bound)`
  specialized from `ptx` via OptiX bound values (0.0 s NVRTC recompile)."""
  arch = ptx_arch(device)
  mod_key = (getattr(ctx, "handle", id(ctx)), arch, is_alpha, max_registers, bound)
  with _FAST_CACHE_LOCK:
    mod = _FAST_MODULE_CACHE.get(mod_key)
  if mod is not None:
    return mod
  created = modules.create(ctx, ptx, fast_module_record(max_registers=max_registers, bound=bound))
  with _FAST_CACHE_LOCK:
    existing = _FAST_MODULE_CACHE.get(mod_key)
    if existing is not None:
      mod = existing
    else:
      _FAST_MODULE_CACHE[mod_key] = created
      _FAST_COMPILE_COUNT[0] += 1
      mod = created
  if mod is not created:
    created.destroy()
  return mod


def _get_thin_fast_ptx_and_module(
  ctx: DeviceContext,
  device: wp.Device,
  *,
  max_registers: int = FAST_MAX_REGISTERS,
  bound: BoundEntries = (),
) -> tuple[bytes, OptixObject]:
  """Returns the process-cached `(ptx, OptixObject)` for the inline fast-path OptiX module."""
  ptx = _get_thin_fast_ptx(device)
  mod = _get_thin_fast_module(ctx, device, ptx, max_registers=max_registers, bound=bound)
  return ptx, mod


def start_thin_ptx_compile(device: wp.Device) -> PtxCompile | None:
  """Starts compiling the single fixed thin OptiX PTX for `device` in the background (idempotent;
  returns None if PTX is already cached)."""
  arch = ptx_arch(device)
  with _THIN_CACHE_LOCK:
    if arch in _THIN_PTX_CACHE:
      return None
    job = _THIN_PTX_JOBS.get(arch)
    if job is None:
      job = PtxCompile(
        thin_programs.build_thin, arch, thin_ptx_key(arch), code_version=kernel_code.program_digest("thin")
      )
      _THIN_PTX_JOBS[arch] = job
    return job


def _get_thin_ptx_and_module(ctx: DeviceContext, device: wp.Device) -> tuple[bytes, OptixObject]:
  """Returns the process-cached `(ptx, OptixObject)` for the ONE fixed thin OptiX module,
  reusing any in-flight background `PtxCompile` without holding `_THIN_CACHE_LOCK` during build
  or OptiX module creation."""
  arch = ptx_arch(device)
  job: PtxCompile | None = None
  with _THIN_CACHE_LOCK:
    ptx = _THIN_PTX_CACHE.get(arch)
    if ptx is None:
      job = _THIN_PTX_JOBS.get(arch)
      if job is None:
        job = PtxCompile(
          thin_programs.build_thin, arch, thin_ptx_key(arch), code_version=kernel_code.program_digest("thin")
        )
        _THIN_PTX_JOBS[arch] = job
  if ptx is None:
    assert job is not None
    try:
      ptx = job.result()
    except BaseException:
      with _THIN_CACHE_LOCK:
        if _THIN_PTX_JOBS.get(arch) is job:
          _THIN_PTX_JOBS.pop(arch, None)
      raise
    with _THIN_CACHE_LOCK:
      _THIN_PTX_CACHE[arch] = ptx
      if _THIN_PTX_JOBS.get(arch) is job:
        _THIN_PTX_JOBS.pop(arch, None)
  mod_key = (getattr(ctx, "handle", id(ctx)), arch)
  with _THIN_CACHE_LOCK:
    mod = _THIN_MODULE_CACHE.get(mod_key)
  if mod is not None:
    return ptx, mod
  created = modules.create(ctx, ptx, thin_module_record())
  with _THIN_CACHE_LOCK:
    existing = _THIN_MODULE_CACHE.get(mod_key)
    if existing is not None:
      mod = existing
    else:
      _THIN_MODULE_CACHE[mod_key] = created
      _THIN_COMPILE_COUNT[0] += 1
      mod = created
  if mod is not created:
    created.destroy()
  return ptx, mod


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
class OptixThinPipeline:
  """Lightweight OptiX pipeline lazily linking thin raygens + scene hit groups from the ONE shared
  thin OptiX module (`_get_thin_ptx_and_module`), with embedded `__constant__` launch parameters
  and cached parameter stores."""

  def __init__(self, scene: accel.OptixScene, device: wp.Device) -> None:
    """Creates thin OptiX program groups and SBT records for `scene` on `device`."""
    self.device = device
    self.scene = scene
    self._destroyed = False
    self._owned: list[OptixObject] = []
    self.pipelines: dict[str, OptixObject] = {}
    self.sbts: dict[str, api.ShaderBindingTable] = {}
    self._raygen_records: dict[str, wp.array[wp.uint8, [int]]] = {}
    self._params_size = thin_programs.thin_params_size()
    self._params_buf: dict[tuple[str, int, int, int], wp.array[wp.uint32, [int, int]]] = {}
    self._stored: dict[tuple[str, int, int, int], tuple[bytes, int] | None] = {}
    self._eager_slot: tuple[str, int, int, int] | None = None
    self._ptx, self._module = _get_thin_ptx_and_module(scene.ctx, device)
    try:
      self._build(scene.ctx, scene)
    except BaseException:
      self.destroy()
      raise

  def _group(self, ctx: DeviceContext, desc: api.ProgramGroupDesc, payload: api.PayloadType | None = None) -> OptixObject:
    g = ctx.program_group(desc, payload)
    self._owned.append(g)
    return g

  def _build(self, ctx: DeviceContext, scene: accel.OptixScene) -> None:
    record = thin_module_record()
    options = record_options(record, calls=())
    anyhit = thin_anyhit_programs()
    required = [
      *THIN_RAYGENS,
      "__miss__render",
      "__closesthit__triangle",
      "__closesthit__custom",
      "__closesthit__shadow_t",
    ]
    for shared, kind in HitGroups.of(scene).members():
      if kind == CURVES:
        required.append("__closesthit__curve" + ("_shared" if shared else ""))
      else:
        required += [intersection_name(kind, shared=shared, shadow=s) for s in (False, True)]
    required += sorted(anyhit)
    entries = entry_names(self._ptx, required)

    mod_h = self._module.handle
    types = options.module.payloadTypes
    raygens = {
      name: self._group(ctx, _single(api.PROGRAM_GROUP_KIND_RAYGEN, self._module, entries[name])) for name in THIN_RAYGENS
    }
    misses = [
      self._group(ctx, _single(api.PROGRAM_GROUP_KIND_MISS, self._module, entries["__miss__render"]), types[k])
      for k in range(device_intrinsics.RAY_TYPES)
    ]

    def ah(name: str):
      return (mod_h, entries[name]) if name in anyhit else None

    sh_ch = (mod_h, entries["__closesthit__shadow_t"])

    def pair(ch, *, base: str | None, is_=None):
      cam_ah, sh_ah = (None, None) if base is None else (ah(base), ah(base + "_shadow"))
      return [
        self._group(ctx, _hitgroup(ch, ah=cam_ah, is_=is_[0] if is_ else None), types[0]),
        self._group(ctx, _hitgroup(sh_ch, ah=sh_ah, is_=is_[1] if is_ else None), types[1]),
      ]

    hitgroups = pair((mod_h, entries["__closesthit__triangle"]), base="__anyhit__triangle")
    curve_mod = curves_module(ctx, options) if scene.has_world_curves or scene.has_shared_curves else 0
    for shared, kind in HitGroups.of(scene).members():
      suffix = "_shared" if shared else ""
      if kind == CURVES:
        builtin = (curve_mod, None)
        ch_curve = (mod_h, entries["__closesthit__curve" + suffix])
        hitgroups += pair(ch_curve, base="__anyhit__curve" + suffix, is_=(builtin, builtin))
      else:
        cam_is, sh_is = (entries[intersection_name(kind, shared=shared, shadow=s)] for s in (False, True))
        hitgroups += pair((mod_h, entries["__closesthit__custom"]), base=None, is_=((mod_h, cam_is), (mod_h, sh_is)))

    self._ctx = ctx
    self._pco = options.pipeline
    self._raygens = raygens
    self._misses = misses
    self._hitgroups = hitgroups
    # Pipelines are linked lazily on first launch of each raygen program.
    self.pipelines: dict[str, OptixObject] = {}

    self._miss_record = _records(misses, self.device)
    self._hitgroup_records = _records(hitgroups, self.device)
    self._raygen_records = {name: _records([rg], self.device) for name, rg in raygens.items()}
    header = api.SBT_RECORD_HEADER_SIZE
    self.sbts = {
      name: api.ShaderBindingTable(
        raygenRecord=address(rec),
        missRecordBase=address(self._miss_record),
        missRecordStrideInBytes=header,
        missRecordCount=len(misses),
        hitgroupRecordBase=address(self._hitgroup_records),
        hitgroupRecordStrideInBytes=header,
        hitgroupRecordCount=len(hitgroups),
      )
      for name, rec in self._raygen_records.items()
    }

  def _ensure_pipeline(self, program: str) -> OptixObject:
    """Lazily links `program`'s OptiX pipeline on first use."""
    pipe = self.pipelines.get(program)
    if pipe is None:
      if device_caps(self.device).capturing():
        raise RuntimeError(f"thin OptiX pipeline {program} must be linked outside a capture first")
      groups = [self._raygens[program], *self._misses, *self._hitgroups]
      pipe = self._ctx.pipeline(self._pco, api.PipelineLinkOptions(maxTraceDepth=1), groups)
      self._owned.append(pipe)
      stack = api.accumulate_stack_sizes([g.handle for g in groups], pipe.handle)
      dc_t, dc_s, cont = api.compute_stack_sizes(stack, 1, 0, 0)
      set_stack_size(pipe, dc_t, dc_s, cont, 2)
      self.pipelines[program] = pipe
      # Pre-allocate the single-chunk capture params slot outside capture so the first CUDA-graph
      # capture never calls `wp.zeros` mid-capture.
      cap_slot = (program, 1, -1, -1)
      if cap_slot not in self._params_buf:
        self._params_buf[cap_slot] = wp.zeros((1, self._params_size // 4), dtype=wp.uint32, device=self.device)
    return pipe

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
    chunks = [(first, min(MAX_LAUNCH, count - first)) for first in range(0, count, MAX_LAUNCH)]
    capturing = device_caps(self.device).capturing()
    if not capturing:
      cap_slot = (program, len(chunks), -1, -1)
      if cap_slot not in self._params_buf:
        self._params_buf[cap_slot] = wp.zeros(
          (len(chunks), self._params_size // 4), dtype=wp.uint32, device=self.device
        )
    slot = (
      (program, len(chunks), -1, -1)
      if capturing
      else (program, len(chunks), params.world_offset, params.ray_offset)
    )
    buf = self._params_buf.get(slot)
    key = None if capturing else (struct_bytes(params), count)
    if key is not None and buf is not None and self._stored.get(slot) == key:
      self._eager_slot = slot
    else:
      words, nword, offset_word = params_lib.store_inputs(params)
      if buf is None:
        if not capturing and len(self._params_buf) >= 64:
          # Evict stale non-capture chunk slots (e.g. after resolution changes) so VRAM stays O(1).
          for k in [k for k in self._params_buf if k[2] != -1]:
            self._params_buf.pop(k, None)
            self._stored.pop(k, None)
        buf = self._params_buf[slot] = wp.zeros((len(chunks), nword), dtype=wp.uint32, device=self.device)
      per = MAX_LAUNCH if len(chunks) > 1 else 0
      wp.launch(
        params_lib.store_words,
        dim=(len(chunks), nword),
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
    chunks = [(first, min(MAX_LAUNCH, count - first)) for first in range(0, count, MAX_LAUNCH)]
    self._trace_slot(stream, program, count, (program, len(chunks), -1, -1))

  def _trace_slot(
    self, stream: wp.Stream, program: str, count: int, slot: tuple[str, int, int, int]
  ) -> None:
    """Enqueues `optixLaunch` using the device parameter buffer at `slot`."""
    chunks = [(first, min(MAX_LAUNCH, count - first)) for first in range(0, count, MAX_LAUNCH)]
    buf = self._params_buf[slot]
    if buf.ptr is None:
      raise RuntimeError(f"Thin OptiX launch of {program} before params buffer allocation")
    if self._eager_slot == slot:
      self._eager_slot = None
    else:
      # Graph replay (no preceding eager `launch`): captured copies overwrote device buffers.
      self._stored[slot] = None
    launch_fn = api.table().optixLaunch
    pipe_h = self.pipelines[program].handle
    sbt_ref = ctypes.byref(self.sbts[program])
    cu_stream = stream_handle(stream)
    for c, (_first, n) in enumerate(chunks):
      ptr = int(buf.ptr) + c * self._params_size
      api.check(launch_fn(pipe_h, cu_stream, ptr, self._params_size, sbt_ref, n, 1, 1), "optixLaunch")

  @property
  def destroyed(self) -> bool:
    """Whether this pipeline has been destroyed."""
    return self._destroyed

  def destroy(self) -> None:
    """Releases pipeline and program groups (the shared thin OptiX module stays cached)."""
    if self._destroyed:
      return
    self._destroyed = True
    owned, self._owned = self._owned, []
    for obj in reversed(owned):
      try:
        obj.destroy()
      except Exception as e:  # noqa: BLE001
        warnings.warn(f"destroying a thin OptiX object failed: {e}", stacklevel=2)
    self.pipelines.clear()
    self.sbts.clear()
    self._raygen_records.clear()
    self._params_buf.clear()
    self._stored.clear()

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
@dataclasses.dataclass(slots=True)
class _FastModuleBundle:
  """Per-`(max_registers, bound)` miss & hitgroup program groups and SBT tables for a scene."""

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
  (`skip_display: 1 -> 2`, `out.bits` clearing `OUT_HDR | OUT_HDR_SQRT` as in
  `FrameContext.output_tables` / `RenderOutputs.struct`) without mutating `params`."""
  old_skip = params.env.params.skip_display
  old_bits = params.out.bits
  try:
    params.env.params.skip_display = 2
    params.out.bits = old_bits & ~(OUT_HDR | OUT_HDR_SQRT)
    return bound_fn(params)
  finally:
    params.env.params.skip_display = old_skip
    params.out.bits = old_bits


@final
class OptixThinFastPipeline:
  """Zero-NVRTC-recompile inline fast-path OptiX pipeline backed by the ONE process-cached fixed
  `raywarp_optix_thin_fast` PTX (`_get_thin_fast_ptx`) and per-`(max_registers, bound)` OptiX
  bound-value modules (`_get_thin_fast_module`).

  Stores `FastLaunchParams` (`<= 7,800 B`, strictly below OptiX's `8,192 B` `PARAMS_LIMIT` cliff)
  directly into broadcast `__constant__` launch parameters (zero global-memory struct indirection),
  executing each eligible frame in ONE single `optixLaunch`.
  """

  def __init__(self, scene: accel.OptixScene, device: wp.Device) -> None:
    """Loads the ONE fixed inline fast-path PTX and parses its entry table for `scene`."""
    self.device = device
    self.scene = scene
    self._ctx = scene.ctx
    self._destroyed = False
    self._owned: list[OptixObject] = []
    self._mod_bundles: dict[tuple[bool, int, BoundEntries], _FastModuleBundle] = {}
    self._raygens: dict[str, OptixObject] = {}
    self.pipelines: dict[str, OptixObject] = {}
    self.sbts: dict[str, api.ShaderBindingTable] = {}
    self._raygen_records: dict[str, wp.array[wp.uint8, [int]]] = {}
    self._params_size = thin_fast_programs.fast_params_size()
    self._params_buf: dict[tuple[str, int], wp.array[wp.uint32, [int, int]]] = {}
    self._stored: dict[tuple[str, int], tuple[bytes, int] | None] = {}
    self._captured_key: dict[tuple[str, int], tuple[bytes, int]] = {}
    self._captured_words: dict[tuple[str, int], tuple[object, int, int]] = {}
    self._rec_base: dict[str, str] = {}
    self._eager_slot: tuple[str, int] | None = None
    self.last_token: str | None = None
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

  @staticmethod
  def variant_token(program: str, max_registers: int, bound: BoundEntries) -> str:
    """Deterministic collision-free string token for `(program, max_registers, bound)` (passed
    through `cut_fn` to `trace(stream, token, count)` for exact CUDA-graph replay)."""
    digest = hashlib.blake2b(repr((max_registers, bound)).encode(), digest_size=8).hexdigest()
    return f"{program}#{max_registers}#{digest}"

  def _group(self, ctx: DeviceContext, desc: api.ProgramGroupDesc, payload: api.PayloadType | None = None) -> OptixObject:
    g = ctx.program_group(desc, payload)
    self._owned.append(g)
    return g

  def _ensure_module_bundle(
    self, max_registers: int, bound: BoundEntries, *, is_alpha: bool = False
  ) -> _FastModuleBundle:
    """Lazily builds miss & hit-group program groups and SBT for `(is_alpha, regs, bound)`."""
    mkey = (is_alpha, max_registers, bound)
    bundle = self._mod_bundles.get(mkey)
    if bundle is not None:
      return bundle
    if device_caps(self.device).capturing():
      raise RuntimeError("inline fast OptiX module bundle must be built outside a capture first")
    ctx = self._ctx
    scene = self.scene
    if is_alpha:
      ptx, entries = self._ensure_alpha()
    else:
      ptx, entries = self._ptx, self._entries
    mod = _get_thin_fast_module(
      ctx, self.device, ptx, is_alpha=is_alpha, max_registers=max_registers, bound=bound
    )
    record = fast_module_record(max_registers=max_registers, bound=bound)
    options = record_options(record, calls=())
    anyhit = self._anyhit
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
    for shared, kind in HitGroups.of(scene).members():
      suffix = "_shared" if shared else ""
      if kind == CURVES:
        builtin = (curve_mod, None)
        ch_curve = (mod_h, entries["__closesthit__curve" + suffix])
        hitgroups += pair(ch_curve, base="__anyhit__curve" + suffix, is_=(builtin, builtin))
      else:
        cam_is, sh_is = (entries[intersection_name(kind, shared=shared, shadow=s)] for s in (False, True))
        hitgroups += pair((mod_h, entries["__closesthit__custom"]), base=None, is_=((mod_h, cam_is), (mod_h, sh_is)))

    miss_record = _records(misses, self.device)
    hitgroup_records = _records(hitgroups, self.device)
    bundle = _FastModuleBundle(
      module=mod,
      pco=options.pipeline,
      misses=misses,
      hitgroups=hitgroups,
      miss_record=miss_record,
      hitgroup_records=hitgroup_records,
    )
    self._mod_bundles[mkey] = bundle
    return bundle

  def _ensure_pipeline(self, program: str, max_registers: int, bound: BoundEntries) -> str:
    """Lazily links the bound OptiX pipeline & SBT for `(program, max_registers, bound)` and
    returns its variant token."""
    token = self.variant_token(program, max_registers, bound)
    if token not in self.pipelines:
      if device_caps(self.device).capturing():
        raise RuntimeError(f"inline fast OptiX pipeline {program} must be linked outside a capture first")
      is_alpha = program == FAST_ALPHA_TAIL
      bundle = self._ensure_module_bundle(max_registers, bound, is_alpha=is_alpha)
      entries = self._alpha_entries if is_alpha else self._entries
      assert entries is not None
      rg = self._group(
        self._ctx, _single(api.PROGRAM_GROUP_KIND_RAYGEN, bundle.module, entries[program])
      )
      self._raygens[token] = rg
      groups = [rg, *bundle.misses, *bundle.hitgroups]
      pipe = self._ctx.pipeline(bundle.pco, api.PipelineLinkOptions(maxTraceDepth=1), groups)
      self._owned.append(pipe)
      stack = api.accumulate_stack_sizes([g.handle for g in groups], pipe.handle)
      dc_t, dc_s, cont = api.compute_stack_sizes(stack, 1, 0, 0)
      set_stack_size(pipe, dc_t, dc_s, cont, 2)
      self.pipelines[token] = pipe

      rg_rec = _records([rg], self.device)
      self._raygen_records[token] = rg_rec
      header = api.SBT_RECORD_HEADER_SIZE
      self.sbts[token] = api.ShaderBindingTable(
        raygenRecord=address(rg_rec),
        missRecordBase=address(bundle.miss_record),
        missRecordStrideInBytes=header,
        missRecordCount=len(bundle.misses),
        hitgroupRecordBase=address(bundle.hitgroup_records),
        hitgroupRecordStrideInBytes=header,
        hitgroupRecordCount=len(bundle.hitgroups),
      )
      slot = (token, 1)
      if slot not in self._params_buf:
        self._params_buf[slot] = wp.zeros((1, self._params_size // 4), dtype=wp.uint32, device=self.device)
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
    prelink_locked_exposure: bool = True,
  ) -> None:
    """Stores direct `__constant__` `FastLaunchParams` (cached when unchanged) and launches the
    bound `(program, max_registers, bound)` variant over `count` threads in one `optixLaunch`."""
    if count <= 0:
      return
    eff_bound = fast_bound_entries(params) if bound is None else bound
    token = self._ensure_pipeline(program, max_registers, eff_bound)
    self.last_token = token
    capturing = device_caps(self.device).capturing()

    chunks = [(first, min(MAX_LAUNCH, count - first)) for first in range(0, count, MAX_LAUNCH)]
    if not capturing and prelink_locked_exposure and int(params.env.params.skip_display) == 1:
      locked_bound = _locked_exposure_bound(params, fast_bound_entries)
      locked_token = self._ensure_pipeline(program, max_registers, locked_bound)
      locked_slot = (locked_token, len(chunks))
      if locked_slot not in self._params_buf:
        self._params_buf[locked_slot] = wp.zeros(
          (len(chunks), self._params_size // 4), dtype=wp.uint32, device=self.device
        )
    slot = (token, len(chunks))
    buf = self._params_buf.get(slot)
    if buf is None:
      if capturing:
        raise RuntimeError(f"inline fast OptiX params buffer for {slot} must be allocated outside a capture first")
      buf = self._params_buf[slot] = wp.zeros((len(chunks), self._params_size // 4), dtype=wp.uint32, device=self.device)

    key = (struct_bytes(params), count)
    launch_token = token
    if not capturing:
      if self._stored.get(slot) == key:
        self._eager_slot = slot
      else:
        words, nword, offset_word = params_lib.store_inputs(params)
        per = MAX_LAUNCH if len(chunks) > 1 else 0
        wp.launch(
          params_lib.store_words,
          dim=(len(chunks), nword),
          inputs=[words, nword, offset_word, wp.int64(per)],
          outputs=[buf],
          device=self.device,
        )
        self._stored[slot] = key
        self._eager_slot = slot
    elif len(chunks) == 1 and self._stored.get(slot) == key and self._captured_key.get(slot) in (None, key):
      # Single-chunk steady-state capture: `buf` already holds exact `params` from the eager frame
      # before capture — skip recording `store_words` into the CUDA graph!
      self._captured_key[slot] = key
      self._captured_words[slot] = params_lib.store_inputs(params)
      self._eager_slot = None
    else:
      words, nword, offset_word = params_lib.store_inputs(params)
      per = MAX_LAUNCH if len(chunks) > 1 else 0
      wp.launch(
        params_lib.store_words,
        dim=(len(chunks), nword),
        inputs=[words, nword, offset_word, wp.int64(per)],
        outputs=[buf],
        device=self.device,
      )
      self._stored[slot] = None
      self._eager_slot = None
      if slot in self._captured_key:
        # A second graph with distinct params shares this slot: alias its replay token so its
        # recorded `store_words` is never overwritten by the first graph's restore path.
        rec_token = f"{token}#rec"
        self.pipelines[rec_token] = self.pipelines[token]
        self.sbts[rec_token] = self.sbts[token]
        self._params_buf[(rec_token, len(chunks))] = buf
        self._rec_base[rec_token] = token
        launch_token = rec_token

    if cut_fn is not None and capturing:
      cut_fn(self, launch_token, count)
    else:
      self._trace_slot(wp.get_stream(self.device), launch_token, count, (launch_token, len(chunks)))

  def trace(self, stream: wp.Stream, program: str, count: int) -> None:
    """Enqueues `optixLaunch` for variant token `program` over `count` threads on `stream`
    (CUDA-graph replay)."""
    if count <= 0:
      return
    chunks = [(first, min(MAX_LAUNCH, count - first)) for first in range(0, count, MAX_LAUNCH)]
    self._trace_slot(stream, program, count, (program, len(chunks)))

  def _trace_slot(self, stream: wp.Stream, token: str, count: int, slot: tuple[str, int]) -> None:
    chunks = [(first, min(MAX_LAUNCH, count - first)) for first in range(0, count, MAX_LAUNCH)]
    buf = self._params_buf[slot]
    if buf.ptr is None:
      raise RuntimeError(f"Inline fast OptiX launch of {token} before params buffer allocation")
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
      self._stored[(base_token, len(chunks))] = None
    launch_fn = api.table().optixLaunch
    pipe_h = self.pipelines[token].handle
    sbt_ref = ctypes.byref(self.sbts[token])
    cu_stream = stream_handle(stream)
    for c, (_first, n) in enumerate(chunks):
      ptr = int(buf.ptr) + c * self._params_size
      api.check(launch_fn(pipe_h, cu_stream, ptr, self._params_size, sbt_ref, n, 1, 1), "optixLaunch")

  @property
  def destroyed(self) -> bool:
    """Whether this pipeline has been destroyed."""
    return self._destroyed

  def destroy(self) -> None:
    """Releases pipelines and program groups (the shared bound OptiX modules stay cached)."""
    if self._destroyed:
      return
    self._destroyed = True
    owned, self._owned = self._owned, []
    for obj in reversed(owned):
      try:
        obj.destroy()
      except Exception as e:  # noqa: BLE001
        warnings.warn(f"destroying an inline fast OptiX object failed: {e}", stacklevel=2)
    self._mod_bundles.clear()
    self._raygens.clear()
    self.pipelines.clear()
    self.sbts.clear()
    self._raygen_records.clear()
    self._params_buf.clear()
    self._stored.clear()
    self._captured_key.clear()
    self._captured_words.clear()
    self._rec_base.clear()
    self.last_token = None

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
class OptixThinFastRichPipeline:
  """Zero-NVRTC-recompile LAZY rich companion OptiX pipeline backed by the ONE process-cached
  `raywarp_optix_thin_fast_rich` PTX (`_get_thin_fast_rich_ptx`) and per-`(max_registers, bound)`
  OptiX bound-value modules (`_get_thin_fast_rich_module`).

  NEVER instantiated or compiled when running core 1-SPP opaque pinhole `FAST`. Serves `BALANCED`
  1-bounce dominant reflections, `QUALITY` glass/translucent layers, thread-per-sample multi-SPP,
  non-pinhole cameras (`DISTORTION`/fisheye), extra AOVs, and TAA motion with full `RenderGraph`
  capture & replay.
  """

  def __init__(self, scene: accel.OptixScene, device: wp.Device) -> None:
    """Initializes the lazy per-kind (`refl` / `glass` / `spp`) rich companion pipeline (compiles
    ZERO PTX until a specific raygen kind is launched)."""
    self.device = device
    self.scene = scene
    self._ctx = scene.ctx
    self._destroyed = False
    self._owned: list[OptixObject] = []
    self._mod_bundles: dict[tuple[RichKind, int, BoundEntries], _FastModuleBundle] = {}
    self._raygens: dict[str, OptixObject] = {}
    self.pipelines: dict[str, OptixObject] = {}
    self.sbts: dict[str, api.ShaderBindingTable] = {}
    self._raygen_records: dict[str, wp.array[wp.uint8, [int]]] = {}
    self._params_size = thin_fast_rich_programs.rich_params_size()
    self._params_buf: dict[tuple[str, int], wp.array[wp.uint32, [int, int]]] = {}
    self._stored: dict[tuple[str, int], tuple[bytes, int] | None] = {}
    self._captured_key: dict[tuple[str, int], tuple[bytes, int]] = {}
    self._captured_words: dict[tuple[str, int], tuple[object, int, int]] = {}
    self._rec_base: dict[str, str] = {}
    self._eager_slot: tuple[str, int] | None = None
    self.last_token: str | None = None
    self._ptx_by_kind: dict[RichKind, bytes] = {}
    self._entries_by_kind: dict[RichKind, dict[str, str]] = {}

  def _ensure_kind(self, kind: RichKind) -> tuple[bytes, dict[str, str]]:
    """Lazily compiles/caches the split PTX and parses its entry names for `kind` only."""
    ptx = self._ptx_by_kind.get(kind)
    entries = self._entries_by_kind.get(kind)
    if ptx is not None and entries is not None:
      return ptx, entries
    if device_caps(self.device).capturing():
      raise RuntimeError(f"lazy rich OptiX PTX ({kind}) must be compiled outside a capture first")
    ptx = _get_thin_fast_rich_ptx(self.device, kind)
    has_shadow_ray = kind in (RICH_KIND_GLASS, RICH_KIND_GLASS_OPAQUE, RICH_KIND_GLASS_BOUNCE)
    custom_shadows = (False, True) if has_shadow_ray else (False,)
    required = [RICH_RAYGEN_BY_KIND[kind], "__miss__render", "__closesthit__triangle", "__closesthit__custom"]
    if has_shadow_ray:
      required.append("__closesthit__shadow_t")
    for shared, hkind in HitGroups.of(self.scene).members():
      if hkind == CURVES:
        required.append("__closesthit__curve" + ("_shared" if shared else ""))
      else:
        required += [intersection_name(hkind, shared=shared, shadow=s) for s in custom_shadows]
    required += sorted(rich_anyhit_programs(kind))
    entries = entry_names(ptx, required)
    self._ptx_by_kind[kind] = ptx
    self._entries_by_kind[kind] = entries
    return ptx, entries

  @staticmethod
  def variant_token(program: str, max_registers: int, bound: BoundEntries) -> str:
    """Deterministic collision-free string token for `(program, max_registers, bound)`."""
    digest = hashlib.blake2b(repr((max_registers, bound)).encode(), digest_size=8).hexdigest()
    return f"{program}#{max_registers}#{digest}"

  def _group(self, ctx: DeviceContext, desc: api.ProgramGroupDesc, payload: api.PayloadType | None = None) -> OptixObject:
    g = ctx.program_group(desc, payload)
    self._owned.append(g)
    return g

  def _ensure_module_bundle(self, kind: RichKind, max_registers: int, bound: BoundEntries) -> _FastModuleBundle:
    """Lazily builds miss & hit-group program groups and SBT for `(kind, max_registers, bound)`."""
    mkey = (kind, max_registers, bound)
    bundle = self._mod_bundles.get(mkey)
    if bundle is not None:
      return bundle
    if device_caps(self.device).capturing():
      raise RuntimeError("lazy rich OptiX module bundle must be built outside a capture first")
    ctx = self._ctx
    scene = self.scene
    ptx, entries = self._ensure_kind(kind)
    mod = _get_thin_fast_rich_module(ctx, self.device, ptx, kind=kind, max_registers=max_registers, bound=bound)
    record = rich_module_record(max_registers=max_registers, bound=bound)
    options = record_options(record, calls=())
    anyhit = rich_anyhit_programs(kind)
    has_shadow_ray = kind in (RICH_KIND_GLASS, RICH_KIND_GLASS_OPAQUE, RICH_KIND_GLASS_BOUNCE)
    mod_h = mod.handle
    types = options.module.payloadTypes

    misses = [
      self._group(ctx, _single(api.PROGRAM_GROUP_KIND_MISS, mod, entries["__miss__render"]), types[k])
      for k in range(device_intrinsics.RAY_TYPES)
    ]

    def ah(name: str):
      return (mod_h, entries[name]) if name in anyhit else None

    sh_ch = (mod_h, entries["__closesthit__shadow_t"]) if has_shadow_ray else None

    def pair(ch, *, base: str | None, is_=None):
      cam_ah, sh_ah = (None, None) if base is None else (ah(base), ah(base + "_shadow"))
      return [
        self._group(ctx, _hitgroup(ch, ah=cam_ah, is_=is_[0] if is_ else None), types[0]),
        self._group(ctx, _hitgroup(sh_ch, ah=sh_ah, is_=is_[1] if is_ else None), types[1]),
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
        sh_is = (mod_h, entries[intersection_name(hkind, shared=shared, shadow=True)]) if has_shadow_ray else None
        hitgroups += pair((mod_h, entries["__closesthit__custom"]), base=None, is_=(cam_is, sh_is))

    miss_record = _records(misses, self.device)
    hitgroup_records = _records(hitgroups, self.device)
    bundle = _FastModuleBundle(
      module=mod,
      pco=options.pipeline,
      misses=misses,
      hitgroups=hitgroups,
      miss_record=miss_record,
      hitgroup_records=hitgroup_records,
    )
    self._mod_bundles[mkey] = bundle
    return bundle

  def _ensure_pipeline(self, program: str, max_registers: int, bound: BoundEntries) -> str:
    """Lazily links the bound OptiX pipeline & SBT for `(program, max_registers, bound)`."""
    token = self.variant_token(program, max_registers, bound)
    if token not in self.pipelines:
      if device_caps(self.device).capturing():
        raise RuntimeError(f"lazy rich OptiX pipeline {program} must be linked outside a capture first")
      kind = rich_kind_for_program(program)
      bundle = self._ensure_module_bundle(kind, max_registers, bound)
      entries = self._entries_by_kind[kind]
      rg = self._group(self._ctx, _single(api.PROGRAM_GROUP_KIND_RAYGEN, bundle.module, entries[program]))
      self._raygens[token] = rg
      groups = [rg, *bundle.misses, *bundle.hitgroups]
      pipe = self._ctx.pipeline(bundle.pco, api.PipelineLinkOptions(maxTraceDepth=1), groups)
      self._owned.append(pipe)
      stack = api.accumulate_stack_sizes([g.handle for g in groups], pipe.handle)
      dc_t, dc_s, cont = api.compute_stack_sizes(stack, 1, 0, 0)
      set_stack_size(pipe, dc_t, dc_s, cont, 2)
      self.pipelines[token] = pipe

      rg_rec = _records([rg], self.device)
      self._raygen_records[token] = rg_rec
      header = api.SBT_RECORD_HEADER_SIZE
      self.sbts[token] = api.ShaderBindingTable(
        raygenRecord=address(rg_rec),
        missRecordBase=address(bundle.miss_record),
        missRecordStrideInBytes=header,
        missRecordCount=len(bundle.misses),
        hitgroupRecordBase=address(bundle.hitgroup_records),
        hitgroupRecordStrideInBytes=header,
        hitgroupRecordCount=len(bundle.hitgroups),
      )
      slot = (token, 1)
      if slot not in self._params_buf:
        self._params_buf[slot] = wp.zeros((1, self._params_size // 4), dtype=wp.uint32, device=self.device)
    return token

  def launch(
    self,
    program: str,
    params: RichLaunchParams,
    count: int,
    cut_fn: Callable[[ThinPipelineLike, str, int], None] | None = None,
    *,
    max_registers: int = RICH_MAX_REGISTERS,
    bound: BoundEntries | None = None,
    prelink_locked_exposure: bool = True,
  ) -> None:
    """Stores direct `__constant__` `RichLaunchParams` (cached when unchanged) and launches the
    bound `(program, max_registers, bound)` variant over `count` threads."""
    if count <= 0:
      return
    eff_bound = rich_bound_entries(params) if bound is None else bound
    token = self._ensure_pipeline(program, max_registers, eff_bound)
    self.last_token = token
    capturing = device_caps(self.device).capturing()

    chunks = [(first, min(MAX_LAUNCH, count - first)) for first in range(0, count, MAX_LAUNCH)]
    if not capturing and prelink_locked_exposure and int(params.env.params.skip_display) == 1:
      locked_bound = _locked_exposure_bound(params, rich_bound_entries)
      locked_token = self._ensure_pipeline(program, max_registers, locked_bound)
      locked_slot = (locked_token, len(chunks))
      if locked_slot not in self._params_buf:
        self._params_buf[locked_slot] = wp.zeros(
          (len(chunks), self._params_size // 4), dtype=wp.uint32, device=self.device
        )
    slot = (token, len(chunks))
    buf = self._params_buf.get(slot)
    if buf is None:
      if capturing:
        raise RuntimeError(f"lazy rich OptiX params buffer for {slot} must be allocated outside a capture first")
      buf = self._params_buf[slot] = wp.zeros((len(chunks), self._params_size // 4), dtype=wp.uint32, device=self.device)

    key = (struct_bytes(params), count)
    launch_token = token
    if not capturing:
      if self._stored.get(slot) == key:
        self._eager_slot = slot
      else:
        words, nword, offset_word = params_lib.store_inputs(params)
        per = MAX_LAUNCH if len(chunks) > 1 else 0
        wp.launch(
          params_lib.store_words,
          dim=(len(chunks), nword),
          inputs=[words, nword, offset_word, wp.int64(per)],
          outputs=[buf],
          device=self.device,
        )
        self._stored[slot] = key
        self._eager_slot = slot
    elif len(chunks) == 1 and self._stored.get(slot) == key and self._captured_key.get(slot) in (None, key):
      self._captured_key[slot] = key
      self._captured_words[slot] = params_lib.store_inputs(params)
      self._eager_slot = None
    else:
      words, nword, offset_word = params_lib.store_inputs(params)
      per = MAX_LAUNCH if len(chunks) > 1 else 0
      wp.launch(
        params_lib.store_words,
        dim=(len(chunks), nword),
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
        self._params_buf[(rec_token, len(chunks))] = buf
        self._rec_base[rec_token] = token
        launch_token = rec_token

    if cut_fn is not None and capturing:
      cut_fn(self, launch_token, count)
    else:
      self._trace_slot(wp.get_stream(self.device), launch_token, count, (launch_token, len(chunks)))

  def trace(self, stream: wp.Stream, program: str, count: int) -> None:
    """Enqueues `optixLaunch` for variant token `program` over `count` threads on `stream`
    (CUDA-graph replay)."""
    if count <= 0:
      return
    chunks = [(first, min(MAX_LAUNCH, count - first)) for first in range(0, count, MAX_LAUNCH)]
    self._trace_slot(stream, program, count, (program, len(chunks)))

  def _trace_slot(self, stream: wp.Stream, token: str, count: int, slot: tuple[str, int]) -> None:
    chunks = [(first, min(MAX_LAUNCH, count - first)) for first in range(0, count, MAX_LAUNCH)]
    buf = self._params_buf[slot]
    if buf.ptr is None:
      raise RuntimeError(f"Lazy rich OptiX launch of {token} before params buffer allocation")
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
      self._stored[(base_token, len(chunks))] = None
    launch_fn = api.table().optixLaunch
    pipe_h = self.pipelines[token].handle
    sbt_ref = ctypes.byref(self.sbts[token])
    cu_stream = stream_handle(stream)
    for c, (_first, n) in enumerate(chunks):
      ptr = int(buf.ptr) + c * self._params_size
      api.check(launch_fn(pipe_h, cu_stream, ptr, self._params_size, sbt_ref, n, 1, 1), "optixLaunch")

  @property
  def destroyed(self) -> bool:
    """Whether this pipeline has been destroyed."""
    return self._destroyed

  def destroy(self) -> None:
    """Releases pipelines and program groups (the shared bound OptiX modules stay cached)."""
    if self._destroyed:
      return
    self._destroyed = True
    owned, self._owned = self._owned, []
    for obj in reversed(owned):
      try:
        obj.destroy()
      except Exception as e:  # noqa: BLE001
        warnings.warn(f"destroying a lazy rich OptiX object failed: {e}", stacklevel=2)
    self._mod_bundles.clear()
    self._raygens.clear()
    self.pipelines.clear()
    self.sbts.clear()
    self._raygen_records.clear()
    self._params_buf.clear()
    self._stored.clear()
    self._captured_key.clear()
    self._captured_words.clear()
    self._rec_base.clear()
    self.last_token = None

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

  def _ensure_rich_vis(self, need: int) -> tuple[wp.array1d[wp.int32], wp.array1d[wp.float32]]:
    vi, vt = self._rich_vis_inst, self._rich_vis_t
    if vi is None or vt is None or int(vi.shape[0]) < need:
      if device_caps(self.device).capturing():
        raise RuntimeError("rich primary-visibility buffer must be allocated outside a capture first")
      vi = wp.zeros(need, dtype=wp.int32, device=self.device)
      vt = wp.zeros(need, dtype=wp.float32, device=self.device)
      self._rich_vis_inst = vi
      self._rich_vis_t = vt
    return vi, vt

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
    """Returns reusable compacted 2-pass OptiX reflection queue buffers (zero steady-state
    allocations; CUDA-graph safe)."""
    cap = max(needed_rays, 1)
    res_cap = max(needed_res, 1)
    g_floats = max(glass_accum_floats, 4) if glass else 4
    rq = self._refl_queue
    if (
      rq is not None
      and rq.capacity >= cap
      and rq.res_cap >= res_cap
      and (not coated or rq.coated)
      and (not glass or (rq.glass and rq.glass_accum_floats >= g_floats))
    ):
      return rq
    if device_caps(self.device).capturing():
      raise RuntimeError("2-pass OptiX reflection queue must be allocated outside a capture first")
    if rq is not None:
      cap = max(cap, rq.capacity)
      res_cap = max(res_cap, rq.res_cap)
      coated = coated or rq.coated
      glass = glass or rq.glass
      g_floats = max(g_floats, rq.glass_accum_floats) if glass else 4
    dev = self.device
    count = wp.zeros(3, dtype=int, device=dev)
    pix_id = wp.empty(cap, dtype=wp.vec3i, device=dev)
    prim_rad = wp.empty(cap, dtype=wp.vec3, device=dev)
    origin = wp.empty(cap, dtype=wp.vec3, device=dev)
    ray_dir = wp.empty(cap, dtype=wp.vec3, device=dev)
    open_rgb = wp.empty(cap, dtype=wp.vec3, device=dev)
    weight = wp.empty(cap, dtype=wp.vec3, device=dev)
    cone_spread = wp.empty(cap, dtype=wp.vec2, device=dev)
    normals_head = wp.empty(cap, dtype=wp.vec2ui, device=dev)
    coat_n = cap if coated else 1
    coat_dir = wp.empty(coat_n, dtype=wp.vec3, device=dev)
    coat_spread = wp.empty(coat_n, dtype=wp.float32, device=dev)
    coat_open = wp.empty(coat_n, dtype=wp.vec3, device=dev)
    coat_weight = wp.zeros(coat_n, dtype=wp.vec3, device=dev)
    glass_accum = wp.zeros(g_floats, dtype=wp.float32, device=dev)
    glass_resolve = wp.empty(res_cap if glass else 1, dtype=wp.vec3i, device=dev)
    table = [0] * RQ_PTRS_LEN
    table[RQ_COUNT] = int(count.ptr or 0)
    table[RQ_CAPACITY] = cap
    table[RQ_PIX_ID] = int(pix_id.ptr or 0)
    table[RQ_PRIM_RAD] = int(prim_rad.ptr or 0)
    table[RQ_ORIGIN] = int(origin.ptr or 0)
    table[RQ_RAY_DIR] = int(ray_dir.ptr or 0)
    table[RQ_OPEN_RGB] = int(open_rgb.ptr or 0)
    table[RQ_WEIGHT] = int(weight.ptr or 0)
    table[RQ_CONE_SPREAD] = int(cone_spread.ptr or 0)
    table[RQ_NORMALS_HEAD] = int(normals_head.ptr or 0)
    table[RQ_COAT_DIR] = int(coat_dir.ptr or 0)
    table[RQ_COAT_SPREAD] = int(coat_spread.ptr or 0)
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
      glass_accum_floats=g_floats,
      count=count,
      pix_id=pix_id,
      prim_rad=prim_rad,
      origin=origin,
      ray_dir=ray_dir,
      open_rgb=open_rgb,
      weight=weight,
      cone_spread=cone_spread,
      normals_head=normals_head,
      coat_dir=coat_dir,
      coat_spread=coat_spread,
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
    """Returns `(count_arr, ptrs_arr)` for K030 compacted glass continuation (zero steady-state
    allocations; CUDA-graph safe)."""
    cap = max(needed, 1)
    slots = self._glass_queue_slots
    if slots is None or int(slots.shape[0]) < cap:
      if device_caps(self.device).capturing():
        raise RuntimeError("K030 glass queue must be allocated outside a capture first")
      slots = wp.empty(cap, dtype=wp.int32, device=self.device)
      self._glass_queue_slots = slots
    if shared_count is not None:
      cnt_arr = shared_count
      cnt_ptr = int(shared_count.ptr or 0) + 8  # count[2]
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
      p.shadow_batch = sq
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
  ) -> None:
    """Traces Stage 3A/GI/Grid/Area shadow batch `sq` via OptiX (1 ray/thread)."""
    pipe = self.pipeline()
    n = sq.capacity if max_count is None else min(sq.capacity, max_count)
    p = self._make_params(
      geo, chunk, chunk.spp, sq=sq, extra_flags=THIN_DIRECT_SHADOW if direct else 0, launch_stride=n
    )
    pipe.launch(THIN_SHADOW_BATCH, p, n, self.cut_fn)

  def render_inline_fast(  # noqa: PLR0915 (populates direct __constant__ FastLaunchParams)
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
    (never touches `thin_fast_rich`)."""
    pipe = self.fast_pipeline()
    sc = self.scene
    ncam = int(cams.nrender)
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

    p = FastLaunchParams()
    p.geo = fast_geo_from(geo, mats)
    p.lit = lit
    p.cams = cams
    p.env = env
    p.out = out
    p.curve_instance = sc.worlds.curve_instance if sc.has_world_curves else self._dummy_i
    p.prim_code = sc.worlds.prim_code if sc.primitive_types else self._dummy_i2
    p.shared_curve_instance = sc.shared.curve_instance if sc.has_shared_curves else self._dummy_i
    p.shared_prim_code = sc.shared.prim_code if sc.shared_primitive_types else self._dummy_i2
    p.face_normal = sc.tables.meshes.face_normal if sc.has_mesh else self._dummy_u32
    p.offset = wp.int64(0)
    p.nunit = ctx.nunit
    p.nray = ctx.nray
    p.trace_flags = flags

    if uniform_tiled:
      w, h = ctx.cameras.sizes[0]
      tiles_x = (w + 7) // 8
      tiles_y = (h + 3) // 4
      tiles_per_world = tiles_x * tiles_y
      total_threads = ctx.nunit * ncam * tiles_per_world * 32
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
      total_threads = ctx.nunit * ctx.nray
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

    if alpha_blend:
      need_tiles = max((total_threads + 31) // 32, 1)
      alpha_tile = self._ensure_alpha_tile(need_tiles)
      alpha_tile.zero_()
      p.alpha_tile_ptr = wp.uint64(alpha_tile.ptr or 0)
      p.alpha_tile_len = int(alpha_tile.shape[0])
    else:
      p.alpha_tile_ptr = wp.uint64(0)
      p.alpha_tile_len = 0

    prog = fast_raygen_name(textured=textured, coated=coated)
    arch = int(getattr(device_caps(self.device), "arch", 0))
    max_regs = fast_max_registers(coated=coated, arch=arch)
    bound = fast_bound_entries(p)
    prelink_locked = bool(
      ctx.settings.auto_exposure()
      and ctx.settings.exposure.adaptation == "locked"
      and not ctx.settings.deferred_without_auto()
      and ctx.settings.outputs.hdr is None
    )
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

  def render_inline_rich(  # noqa: C901, PLR0915 (populates direct __constant__ RichLaunchParams)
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
    area_lights: bool = False,
    cam_model: int = CAM_PINHOLE,
    centred_first: bool = False,
    has_flex: bool = False,
    light_grid: bool = False,
    light_cap: bool = False,
    hit_light_cap: bool = False,
    light_panels: bool = False,
    aniso: bool = False,
    soft_shadows: bool = False,
    soft_filter: bool = False,
    shadow_compact: bool = False,
    rolling_shutter: bool = False,
    svgf: bool = False,
    frame: Frame | None = None,
    seed: wp.array1d[wp.int32] | None = None,
  ) -> None:
    """Renders one eligible rich frame (`BALANCED` 1-bounce reflections, `QUALITY` glass/layers,
    thread-per-sample multi-SPP, ray-traced DoF, rolling shutter / motion blur, inline soft shadows,
    distortion/fisheye/ftheta/double-sphere, light grid, alpha cutout, emissive light panels,
    anisotropic textures, deformables, extra AOVs, or TAA motion) via the split LAZY
    `raywarp_optix_thin_fast_{refl,glass,spp}` module."""
    pipe = self.rich_pipeline()
    sc = self.scene
    ncam = int(cams.nrender)
    uniform_tiled = ncam >= 1 and len(ctx.cameras.sizes) == ncam and len(set(ctx.cameras.sizes)) == 1
    need_motion = ctx.history is not None
    use_svgf = svgf and spp == 1 and ctx.history is not None
    use_rs = rolling_shutter and ctx.history is not None and ncam > 0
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

    p = RichLaunchParams()
    p.geo = rich_geo_from(geo, mats)
    if not hit_light_cap and p.geo.rt.hit_light_cap != 0:
      rt_copy = copy.copy(p.geo.rt)
      rt_copy.hit_light_cap = 0
      p.geo.rt = rt_copy
    p.lit = lit
    p.cams = cams
    p.env = env
    p.out = out
    curve_arr = sc.worlds.curve_instance if sc.has_world_curves else self._dummy_i
    prim_arr = sc.worlds.prim_code if sc.primitive_types else self._dummy_i2
    shared_curve_arr = sc.shared.curve_instance if sc.has_shared_curves else self._dummy_i
    shared_prim_arr = sc.shared.prim_code if sc.shared_primitive_types else self._dummy_i2
    fn_arr = sc.tables.meshes.face_normal if sc.has_mesh else self._dummy_u32
    p.offset = wp.int64(0)
    p.nunit = ctx.nunit
    p.nray = ctx.nray
    p.trace_flags = flags
    p.cam_model = cam_model
    p.spp = spp
    use_soft_filter = soft_filter and spp == 1 and ncam > 0
    sf_samples = 2 if ctx.settings.shadows.samples == 2 else 1
    p.soft_filter = sf_samples if use_soft_filter else 0
    use_compact = shadow_compact and spp == 1 and ncam > 0 and ctx.history is not None and frame is not None
    p.shadow_compact = 1 if use_compact else 0

    spp2 = spp * spp
    use_spp_accum = spp > 1
    spp_thread_mult = spp2 if use_spp_accum else 1
    accum_arr = self._dummy_f32
    spp_accum_ptr = 0
    if use_spp_accum:
      need_accum = max(ctx.nworld * ctx.nray * 4, 4)
      accum_arr = self._ensure_spp_accum(need_accum)
      spp_accum_ptr = int(accum_arr.ptr or 0)
      m_spp2, s_spp2 = barrett_params(spp2)
      m_spp, s_spp = barrett_params(spp)
      p.barrett_m_spp2 = wp.uint32(m_spp2)
      p.barrett_m_spp = wp.uint32(m_spp)
      p.barrett_s_sub = wp.uint32((s_spp2 & 0xFF) | ((s_spp & 0xFF) << 8))
    else:
      p.barrett_m_spp2 = wp.uint32(0)
      p.barrett_m_spp = wp.uint32(0)
      p.barrett_s_sub = wp.uint32(0)

    vis_inst: wp.array1d[wp.int32] | None = None
    vis_t: wp.array1d[wp.float32] | None = None
    vis_inst_ptr = 0
    vis_t_ptr = 0
    jitter_ptr = 0
    if need_motion and ctx.history is not None:
      tmp = ctx.history.struct
      need_vis = max(ctx.nworld * ctx.nray, 1)
      vis_inst, vis_t = self._ensure_rich_vis(need_vis)
      vis_inst_ptr = int(vis_inst.ptr or 0)
      vis_t_ptr = int(vis_t.ptr or 0)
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
      need_sf = max(ctx.nworld * ctx.nray, 1)
      soft_buf, unsh_buf, soft_meta = self._ensure_soft_filter_bufs(need_sf)
      soft_buf_ptr = int(soft_buf.ptr or 0)
      unsh_buf_ptr = int(unsh_buf.ptr or 0)
      soft_meta_ptr = int(soft_meta.ptr or 0)

    comp: ShadowCompactionState | None = None
    sh_compact_ptr = 0
    if use_compact and ctx.history is not None and frame is not None:
      comp = self._ensure_shadow_compaction(ctx, frame, ncam, int(lit.nlight))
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

    if uniform_tiled:
      w, h = ctx.cameras.sizes[0]
      tiles_x = (w + 7) // 8
      tiles_y = (h + 3) // 4
      tiles_per_world = tiles_x * tiles_y
      total_threads = ctx.nunit * ncam * tiles_per_world * spp_thread_mult * 32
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
      total_threads = ctx.nunit * ctx.nray * spp_thread_mult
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

    prog = rich_raygen_name(spp=spp, glass=glass)
    arch = int(getattr(device_caps(self.device), "arch", 0))
    textured = bool(ctx.effective.textures)
    max_regs = rich_max_registers(
      program=prog,
      coated=coated,
      reflections=reflections,
      area_lights=area_lights,
      light_grid=light_grid,
      arch=arch,
      textured=textured,
    )
    use_k030 = glass and spp == 1 and total_threads > 0
    use_2pass_refl = reflections and spp == 1 and total_threads > 0
    rq: _OptixReflQueueBufs | None = None
    refl_queue_ptr = 0
    chunk_lim = OPTIX_REFL_CHUNK_THREADS
    chunk_pix = min(total_threads, chunk_lim)
    if use_2pass_refl:
      rq = self._ensure_refl_queue(
        needed_rays=chunk_pix * (2 if glass else 1),
        needed_res=chunk_pix,
        coated=coated,
        glass=glass,
        glass_accum_floats=ctx.nworld * ctx.nray * 4 if glass else 4,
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
    p.aux_ptrs = wp.uint64(self._rich_aux_ptrs.ptr or 0)

    bound = rich_bound_entries(p)
    prelink_locked = bool(
      ctx.settings.auto_exposure()
      and ctx.settings.exposure.adaptation == "locked"
      and not ctx.settings.deferred_without_auto()
      and ctx.settings.outputs.hdr is None
    )
    if use_2pass_refl or use_k030:
      k_zero_rq = make_zero_optix_refl_queue()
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
      chunk_off = 0
      while chunk_off < total_threads:
        n_chunk = min(OPTIX_REFL_CHUNK_THREADS, total_threads - chunk_off)
        p.offset = wp.int64(chunk_off)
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
          )
        pipe.launch(
          prog,
          p,
          n_chunk,
          self.cut_fn,
          max_registers=max_regs,
          bound=bound,
          prelink_locked_exposure=prelink_locked,
        )
        if use_2pass_refl:
          assert rq is not None
          bounce_dim = min(rq.capacity, n_chunk * (2 if glass else 1))
          pipe.launch(
            bounce_prog,
            p,
            bounce_dim,
            self.cut_fn,
            max_registers=bounce_regs,
            bound=bound,
            prelink_locked_exposure=prelink_locked,
          )
          if glass:
            assert k_res_glass is not None
            wp.launch(
              k_res_glass,
              dim=min(rq.res_cap, n_chunk),
              inputs=[cams, env, rq.count, rq.glass_resolve, rq.glass_accum, rq.res_cap, ctx.nray],
              outputs=[out],
              device=self.device,
            )
        chunk_off += n_chunk
      p.offset = wp.int64(0)
    else:
      pipe.launch(
        prog,
        p,
        total_threads,
        self.cut_fn,
        max_registers=max_regs,
        bound=bound,
        prelink_locked_exposure=prelink_locked,
      )

    if use_soft_filter:
      assert soft_buf is not None and unsh_buf is not None and soft_meta is not None
      k_filt = make_filter_soft_shadows()
      if uniform_tiled:
        w0, h0 = ctx.cameras.sizes[0]
        tx0 = (w0 + 7) // 8
        ty0 = (h0 + 3) // 4
        wp.launch(
          k_filt,
          dim=(ctx.nunit * ncam, ty0, tx0, 32),
          inputs=[cams, soft_buf, unsh_buf, soft_meta, -ncam, 0, w0, h0, ctx.nray, sf_samples],
          outputs=[out],
          device=self.device,
        )
      else:
        for ci, (wc, hc) in enumerate(ctx.cameras.sizes[:ncam]):
          txc = (wc + 7) // 8
          tyc = (hc + 3) // 4
          wp.launch(
            k_filt,
            dim=(ctx.nunit, tyc, txc, 32),
            inputs=[cams, soft_buf, unsh_buf, soft_meta, ci, ctx.cameras.adr[ci], wc, hc, ctx.nray, sf_samples],
            outputs=[out],
            device=self.device,
          )

    if use_spp_accum:
      sw0 = ctx.cameras.sizes[0][0] if uniform_tiled else 0
      sh0 = ctx.cameras.sizes[0][1] if uniform_tiled else 0
      wp.launch(
        make_finalize_spp_accum(),
        dim=(ctx.nunit, ctx.nray),
        inputs=[cams, env, accum_arr, ctx.nray, sw0, sh0, ncam],
        outputs=[out],
        device=self.device,
      )

    if need_motion and ctx.history is not None:
      assert vis_inst is not None and vis_t is not None
      sw0 = ctx.cameras.sizes[0][0] if uniform_tiled else 0
      sh0 = ctx.cameras.sizes[0][1] if uniform_tiled else 0
      wp.launch(
        make_write_rich_motion(),
        dim=(ctx.nunit, ctx.nray),
        inputs=[geo, cams, vis_inst, vis_t, rs_pos_arr, rs_rot_arr, rs_stride, ncam, ctx.nray, sw0, sh0, cam_model],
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
