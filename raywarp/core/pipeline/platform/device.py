"""What a Warp device can do (CUDA graphs, pinned memory, OptiX, ...) and how CPU launches use
every core: the one place that tells a CPU device from a CUDA one.

Contract: no module tests `device.is_cuda`, `device.arch` or a stream's capture state itself; it
asks `device_caps(device)` what the device can do, by capability (`graphs`, `pinned`,
`device_textures`, ...), not by kind. `DeviceCaps` is a frozen record built once per Warp device
(`functools.cache` on the device alias); only `capturing()` reads live state (the current
stream). A new device kind (e.g. Metal) adds a `kind` and fills the same fields, and the code
that reads them does not change.

The OptiX traversal's device-level requirements (a CUDA device, the driver's OptiX, the bundled SDK
headers) are `DeviceCaps.optix`, probed on first access (it loads the driver's OptiX library); a
scene's own requirements are the trace backend's (`core/trace/backend.py`).

`launch_bands` is the one way to run a launch over all the CPU's cores (a CPU launch runs on one
thread): bands of the launch's range on the process's band threads, one per core of its affinity
and shared by every caller. That is the CPU budget of the bakes: worker threads of one process
share those cores (no oversubscription), and worker processes get theirs by pinning
(`taskset`, `os.sched_setaffinity`).
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import dataclasses
import functools
import os
import sys
import threading
from collections.abc import Callable
from typing import Final, Literal, final

import numpy as np
import warp as wp

from raywarp import _native as native
from raywarp.core.pipeline.platform import module_lock

# Guard concurrent Warp module loads and modifications (`module_lock.install`): imported before any
# of raywarp's kernels.
module_lock.install()

# First SM version of the Blackwell RTX GPUs (RTX 50xx, RTX PRO 6000): its measured defaults differ
# (`resolve._tuning`: block size, ordered traversal).
_BLACKWELL_RTX_ARCH: Final = 120
# First SM version with RT cores (Turing), and the later SM versions of GPUs without them: GA100
# (8.0: A100 / A30), Jetson Orin (8.7), GH100 (9.0: H100 / H200 / GH200), GB100 / GB200 (10.0),
# Jetson Thor (10.1 before CUDA 13, 11.0 after; its published spec lists no RT cores) and GB300
# (10.3). CUDA exposes no RT-core attribute: the SM version is the only device-level record of the
# hardware (NVIDIA's architecture specs). An SM version not listed here (a future one) counts as
# having RT cores: OptiX then runs or raises, never a silent choice.
_FIRST_RT_ARCH: Final = 75
_COMPUTE_ONLY_ARCHS: Final = frozenset({80, 87, 90, 100, 101, 103, 110})

# CUDA Driver API `CUdevice_attribute` enum values (cuda.h).
_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: Final = 16
_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: Final = 38
_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: Final = 81

# Wavefront L2-cache-resident & VRAM-scaled chunking bounds (`DeviceCaps.wavefront_chunk_pixels`).
DEFAULT_WAVEFRONT_CHUNK_PIXELS: Final = 1 << 20
MIN_AUTO_VRAM_BUDGET: Final = 512 << 20
MAX_AUTO_VRAM_BUDGET: Final = 2 << 30
MAX_AUTO_WAVEFRONT_SAMPLES: Final = 16 << 20
MIN_L2_CHUNKING_BYTES: Final = 24 << 20
L2_CHUNK_FRACTION: Final = 0.65
MIN_L2_CHUNK_SAMPLES: Final = 65_536
SM_SATURATION_SAMPLES: Final = 2048

# Per-architecture CUDA block-size defaults (`DeviceCaps.default_block_dim`).
DEFAULT_BLOCK_DIM: Final = 64
LARGE_SMEM_BLOCK_DIM: Final = 128
PRIMITIVE_BLOCK_DIM: Final = 256
_LARGE_SMEM_THRESHOLD: Final = 164 << 10
_LARGE_SMEM_COMPUTE_ARCHS: Final = frozenset({90, 100, 103})

# Per-architecture OptiX register-cap profiles (`optix_fast_max_registers` /
# `optix_rich_max_registers`), hardware-measured across 6 GPU architectures (Wave-4 Lane D):
# - Blackwell RTX (`sm_120`, RTX PRO 6000): 64 regs uncoated unlocks 32 warps/SM (66.7% vs 50.0%
#   at 80) without spilling on Blackwell's uniform register file (+4.95% Franka 512^2x512w FAST).
# - Ada (`sm_89`, L4/L40S): 80 regs spills across `optixTrace` call boundaries on the Ada
#   compiler; 96 regs eliminates spills (+19.11% 4/4 ABBA on Franka 512^2x512w FAST, +15.26% on
#   128^2x512w FAST, pixel-exact), and textured rich shading gains +13.4% at 128 regs.
_ADA_ARCH: Final = 89


def optix_fast_max_registers(arch: int, *, coated: bool) -> int:
  """Architecture-tuned OptiX register cap for the core 1-SPP inline fast-path module (`thin_fast`).

  Args:
    arch: CUDA SM version (e.g. `89` for Ada, `120` for Blackwell RTX, `0` for generic default).
    coated: Whether the active scene has clearcoat materials.
  """
  if arch >= _BLACKWELL_RTX_ARCH:
    return 96 if coated else 64
  if arch == _ADA_ARCH:
    return 96
  return 96 if coated else 80


def optix_rich_max_registers(
  arch: int,
  *,
  program: str,
  coated: bool,
  reflections: bool,
  area_lights: bool = False,
  light_grid: bool = False,
  textured: bool = False,
) -> int:
  """Architecture-tuned OptiX register cap for lazy rich companion modules (`thin_fast_rich`).

  Args:
    arch: CUDA SM version (`0` for generic default).
    program: OptiX raygen entrypoint name (`__raygen__fast_refl`, `__raygen__fast_glass`, etc.).
    coated: Whether clearcoat materials are active.
    reflections: Whether reflections are enabled.
    area_lights: Whether LTC area lights are active.
    light_grid: Whether the light culling grid is active.
    textured: Whether material textures are active in the scene.
  """
  if program == "__raygen__fast_glass":
    return 255
  if program == "__raygen__fast_spp":
    if reflections or area_lights or light_grid:
      return 128
    return 96 if coated else 80
  if program == "__raygen__fast_glass_opaque":
    if area_lights or light_grid or coated or (arch == _ADA_ARCH and textured):
      return 128
    return 96
  if program in ("__raygen__fast_refl_bounce", "__raygen__fast_glass_bounce"):
    if area_lights or light_grid or coated or program == "__raygen__fast_glass_bounce":
      return 128
    if arch == _ADA_ARCH and textured:
      return 128
    return 96
  # `__raygen__fast_refl` (Pass 1 primary + direct lighting):
  if area_lights or light_grid:
    return 128
  if arch == _ADA_ARCH and textured:
    return 128
  if arch >= _BLACKWELL_RTX_ARCH and textured:
    return 96
  return 96 if coated else 80


def _query_cuda_hardware(device: wp.Device) -> tuple[int, int, int, int]:
  """Queries `(l2_cache_bytes, sm_count, max_smem_per_sm, total_vram_bytes)` for a CUDA device
  via Warp properties and CUDA driver attributes (`cuDeviceGetAttribute` / `cuDeviceTotalMem_v2`),
  returning `(0, 0, 0, 0)` on CPU or when the driver attribute is unavailable."""
  if not device.is_cuda:
    return (0, 0, 0, 0)
  l2_bytes = max(int(getattr(device, "l2_cache_size", 0) or 0), 0)
  sm_count = max(int(getattr(device, "sm_count", 0) or 0), 0)
  max_smem = max(int(getattr(device, "max_shared_memory_per_multiprocessor", 0) or 0), 0)
  total_vram = max(int(getattr(device, "total_memory", 0) or 0), 0)
  ordinal = int(getattr(device, "ordinal", -1))
  if ordinal < 0 or (l2_bytes > 0 and sm_count > 0 and max_smem > 0 and total_vram > 0):
    return (l2_bytes, sm_count, max_smem, total_vram)
  try:
    lib_name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
    libcuda = ctypes.CDLL(lib_name)

    def _attr(code: int) -> int:
      val = ctypes.c_int(0)
      res = libcuda.cuDeviceGetAttribute(ctypes.byref(val), code, ordinal)
      return val.value if res == 0 and val.value > 0 else 0

    if l2_bytes <= 0:
      l2_bytes = _attr(_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
    if sm_count <= 0:
      sm_count = _attr(_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    if max_smem <= 0:
      max_smem = _attr(_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)
    if total_vram <= 0:
      mem = ctypes.c_size_t(0)
      res = libcuda.cuDeviceTotalMem_v2(ctypes.byref(mem), ordinal)
      if res == 0 and mem.value > 0:
        total_vram = mem.value
  except Exception:  # noqa: BLE001
    pass
  return (l2_bytes, sm_count, max_smem, total_vram)


def has_rt_cores(arch: int) -> bool:
  """Whether a CUDA GPU of SM version `arch` (e.g. 89 for 8.9) has ray-tracing (RT) cores; 0 (the
  CPU) has none."""
  return arch >= _FIRST_RT_ARCH and arch not in _COMPUTE_ONLY_ARCHS


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class OptixSupport:
  """Whether this device can run the OptiX traversal at all (before any scene requirement).

  Attributes:
    available: a CUDA device whose driver serves the OptiX ABI of the binding
      (`trace.optix.api.unavailable_reason`), with the bundled OptiX SDK headers of that release.
    reason: why not (None when available), worded to follow "OptiX cannot run: ".
  """

  available: bool
  reason: str | None


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class DeviceCaps:
  """What a Warp device can do, resolved once (`device_caps`). Not slotted: `optix` is a
  `functools.cached_property` (it needs the instance `__dict__`).

  Attributes:
    alias: the Warp device alias ("cpu", "cuda:0", ...).
    kind: "cpu" or "cuda".
    arch: SM version of a CUDA device (e.g. 89, 120); 0 on the CPU.
    rt_cores: a GPU with ray-tracing cores (`has_rt_cores`): `traversal="auto"` traces with OptiX
      there and with the software traversal elsewhere (`trace.backend.select`).
    graphs: CUDA graph capture (`Renderer.capture`, `SensorCamera.capture`).
    conditional_graphs: CUDA graphs with conditional nodes (`wp.capture_if`): Warp built with and
      a driver of CUDA 12.4 or newer (`wp.is_conditional_graph_supported`). Without them a
      captured frame records periodic work ungated by the host and each of its kernels reads the
      device gate itself (`trace/accel/lbvh.py`, `worlds/watch.py`).
    pinned: page-locked host memory, so device -> host copies need no synchronisation.
    device_textures: textures are built on the device (sRGB decode and mip chain as kernels,
      device -> CUDA-array copies) and the texture unit decodes 8-bit sRGB color before filtering
      (`TextureStorage` "srgb8"); otherwise textures are built on the host and color is float16.
    parallel_launch: a kernel launch runs on many threads; a CPU launch runs on one, so host-side
      NumPy or launches split in bands on host threads are faster there.
    blackwell_rtx: a Blackwell RTX GPU (`arch` >= 120), whose tuned defaults differ.
    l2_cache_bytes: GPU L2 cache size in bytes (0 on CPU or when unavailable).
    sm_count: GPU streaming multiprocessor count (0 on CPU or when unavailable).
    max_smem_per_sm: maximum shared memory per SM in bytes (0 on CPU or when unavailable).
    total_vram_bytes: total GPU device memory in bytes (0 on CPU or when unavailable).
  """

  alias: str
  kind: Literal["cpu", "cuda"]
  arch: int
  rt_cores: bool
  graphs: bool
  conditional_graphs: bool = False
  pinned: bool
  device_textures: bool
  parallel_launch: bool
  blackwell_rtx: bool
  l2_cache_bytes: int = 0
  sm_count: int = 0
  max_smem_per_sm: int = 0
  total_vram_bytes: int = 0

  def wavefront_vram_budget(self) -> int:
    """Auto-sized Wavefront scratch VRAM budget: 1/12 of CUDA total VRAM clamped to
    `[512 MiB, 2 GiB]` (`512 MiB` on CPU or when `total_vram_bytes` is unavailable)."""
    if self.kind != "cuda" or self.total_vram_bytes <= 0:
      return MIN_AUTO_VRAM_BUDGET
    return min(MAX_AUTO_VRAM_BUDGET, max(MIN_AUTO_VRAM_BUDGET, self.total_vram_bytes // 12))

  def l2_chunk_cap(self, *, bytes_per_sample: int = 68, samples_per_world: int = 0) -> int | None:
    """L2-cache-resident Wavefront sample chunk cap, or `None` when L2 chunking should not shrink
    the batch.

    Returns `None` on CPU, on small-L2 GPUs (`l2_cache_bytes < 24 MiB`, e.g. 6 MiB Ampere A10G
    where L2-sized ~60K chunks multiply launch overhead 256x and starve SMs), or whenever
    `0.65 * L2 / bytes_per_sample` cannot keep at least one full world (`samples_per_world`) while
    saturating all SMs (`max(sm_count * 2048, 65536)`).
    """
    if self.kind != "cuda" or self.l2_cache_bytes < MIN_L2_CHUNKING_BYTES:
      return None
    bps = max(bytes_per_sample, 1)
    l2_samples = int((L2_CHUNK_FRACTION * self.l2_cache_bytes) // bps)
    min_sat = max(self.sm_count * SM_SATURATION_SAMPLES, MIN_L2_CHUNK_SAMPLES, max(samples_per_world, 0))
    if l2_samples < min_sat:
      return None
    return l2_samples

  def wavefront_chunk_pixels(
    self,
    *,
    bytes_per_sample: int = 68,
    spp2: int = 1,
    samples_per_world: int = 0,
  ) -> int:
    """L2-cache-resident and VRAM-bounded Wavefront sample chunk size.

    On large-L2 GPUs (`l2_cache_bytes >= 24 MiB`, e.g. Ada 48 MiB L4, Hopper 50 MiB H100,
    Blackwell 96 MiB RTX PRO 6000), sizes chunks to `65%` of L2 when that keeps at least one full
    world (`samples_per_world`) and saturates all SMs (`l2_chunk_cap`). On small-L2 GPUs (e.g.
    6 MiB A10G) or heavy frames where L2 cannot hold an SM-saturating full-world chunk, uses the
    full VRAM-bounded batch (up to `MAX_AUTO_WAVEFRONT_SAMPLES`). On CPU, caps at
    `DEFAULT_WAVEFRONT_CHUNK_PIXELS` (1M samples) bounded by the VRAM budget.
    """
    bps = max(bytes_per_sample, 1)
    unit = max(spp2, 1)
    vram_samples = max(unit, self.wavefront_vram_budget() // bps)
    auto_cap = min(vram_samples, MAX_AUTO_WAVEFRONT_SAMPLES)
    if self.kind != "cuda":
      auto_cap = min(auto_cap, DEFAULT_WAVEFRONT_CHUNK_PIXELS)
    else:
      l2_cap = self.l2_chunk_cap(bytes_per_sample=bps, samples_per_world=samples_per_world)
      if l2_cap is not None:
        auto_cap = min(auto_cap, l2_cap)
    return max(unit, (auto_cap // unit) * unit)

  def default_block_dim(self, *, has_meshes: bool = True) -> int:
    """Per-architecture CUDA block-size default: 64 on Blackwell RTX or standard mesh scenes,
    128 on wide-SMEM compute-only Hopper / Blackwell datacenter GPUs (`>= 164 KiB` SMEM/SM) for
    mesh scenes, and 256 for primitive-only scenes on non-Blackwell devices."""
    if self.blackwell_rtx:
      return DEFAULT_BLOCK_DIM
    if has_meshes:
      if self.kind == "cuda" and self.arch in _LARGE_SMEM_COMPUTE_ARCHS and self.max_smem_per_sm >= _LARGE_SMEM_THRESHOLD:
        return LARGE_SMEM_BLOCK_DIM
      return DEFAULT_BLOCK_DIM
    return PRIMITIVE_BLOCK_DIM

  def optix_fast_max_registers(self, *, coated: bool) -> int:
    """Architecture-tuned OptiX register cap for the core 1-SPP inline fast-path module."""
    return optix_fast_max_registers(self.arch if self.kind == "cuda" else 0, coated=coated)

  def optix_rich_max_registers(
    self,
    *,
    program: str,
    coated: bool,
    reflections: bool,
    area_lights: bool = False,
    light_grid: bool = False,
    textured: bool = False,
  ) -> int:
    """Architecture-tuned OptiX register cap for lazy rich companion OptiX modules."""
    return optix_rich_max_registers(
      self.arch if self.kind == "cuda" else 0,
      program=program,
      coated=coated,
      reflections=reflections,
      area_lights=area_lights,
      light_grid=light_grid,
      textured=textured,
    )

  @functools.cached_property
  def optix(self) -> OptixSupport:
    """The OptiX traversal's device-level requirements (probed on first access: loads the driver's
    OptiX function table)."""
    if self.kind != "cuda":
      return OptixSupport(available=False, reason="it needs a CUDA device")
    if not native.NATIVE:
      return OptixSupport(available=False, reason=native.SOFTWARE_ONLY)
    from raywarp.core.trace.optix import api  # noqa: PLC0415  # the OptiX stack: on first probe
    from raywarp.core.trace.optix.device import intrinsics as optix_device

    reason = api.unavailable_reason()
    if reason is not None:
      return OptixSupport(available=False, reason=reason)
    inc = optix_device.include_dir()
    if inc is None:
      return OptixSupport(available=False, reason=f"the bundled OptiX SDK headers are missing ({optix_device.INCLUDE_DIR})")
    reason = optix_device.headers_reason(inc)
    return OptixSupport(available=reason is None, reason=reason)

  def capturing(self) -> bool:
    """Whether the device's current stream is recording a CUDA graph (never on the CPU)."""
    return self.graphs and wp.get_stream(self.alias).is_capturing


def device_caps(device: wp.DeviceLike) -> DeviceCaps:
  """The capabilities of `device` (resolved once per device; None: Warp's default device)."""
  return _resolve(wp.get_device(device).alias)


# Reusable pinned D2H staging bounds for `host_copy` / `pinned_host_copy`:
# Measured on PCIe Gen5 RTX PRO 6000: at 8.3 MB (1080p RGBA8), staging + host memcpy is 0.65x vs
# direct pageable (page-fault + memcpy dominates), while direct `pinned_host_copy(..., out=buf)` is
# 3.24x (52.2 GB/s). At 64 MB, staging beats pageable by 1.41x; direct pinned is 30.93x (56.3 GB/s).
# So `host_copy` stages at >= 16 MiB; callers wanting zero-copy 50+ GB/s at any size pass `out=`.
_PINNED_STAGE_MIN_BYTES: Final = 16 << 20
_PINNED_STAGE_MAX_BYTES: Final = 128 << 20
_PINNED_STAGE_LOCK: Final = threading.Lock()
_PINNED_STAGE_BUF: list[wp.array | None] = [None]


def _get_pinned_stage(nbytes: int) -> wp.array:
  """Returns a reusable page-locked host `uint8` buffer of at least `nbytes` bytes (caller holds
  `_PINNED_STAGE_LOCK`)."""
  buf = _PINNED_STAGE_BUF[0]
  if buf is None or int(buf.shape[0]) < nbytes:
    cap = min(_PINNED_STAGE_MAX_BYTES, max(nbytes, _PINNED_STAGE_MIN_BYTES))
    buf = wp.empty(cap, dtype=wp.uint8, device="cpu", pinned=True)
    _PINNED_STAGE_BUF[0] = buf
  return buf


def host_copy(a: wp.array) -> np.ndarray:
  """`a`'s values on the host, as `a.numpy()` returns them (a CPU array: its alias), without
  touching the device's current stream.

  `array.numpy()` copies a CUDA array on the device's null stream by making it the device's
  current stream for the copy (`wp.ScopedStream`). The current stream is process-wide: two
  threads doing that at once can leave the null stream current for good, and every later launch
  runs there (an OptiX launch then failed). This copy names the null stream instead (`wp.copy`'s
  `stream`): the same order (after the earlier work of the device's blocking streams). For large
  contiguous CUDA arrays (`>= 256 KiB`), stages through a reusable page-locked (pinned) host
  buffer so PCIe DMA runs at full pinned bandwidth (~54 GB/s on PCIe Gen5 vs ~1.8 GB/s pageable)
  while still returning a fresh, owned NumPy array.
  """
  device = wp.get_device(a.device)
  if not device.is_cuda or not a.ptr:
    return a.numpy()
  nbytes = int(a.capacity) if a.is_contiguous else 0
  if (
    a.is_contiguous
    and _PINNED_STAGE_MIN_BYTES <= nbytes <= _PINNED_STAGE_MAX_BYTES
    and not device_caps(device).capturing()
  ):
    return pinned_host_copy(a, copy_out=True)
  out = wp.empty(a.shape, dtype=a.dtype, device="cpu")
  wp.copy(out, a, stream=device.null_stream)
  return out.numpy()


def pinned_host_copy(
  a: wp.array,
  *,
  out: wp.array | None = None,
  stream: wp.Stream | None = None,
  copy_out: bool = False,
) -> np.ndarray:
  """Fast page-locked (pinned) CUDA -> host DMA readback of `a` (up to ~31x faster than pageable
  `host_copy` on PCIe Gen5: ~54 GB/s vs ~1.8 GB/s).

  Args:
    a: Source Warp array (CPU arrays return `a.numpy()` directly).
    out: Optional caller-owned pinned CPU `wp.array` of matching shape and dtype (reused across
      frames for zero-extra-copy full DMA bandwidth). When `None`, stages through a reusable
      process-wide pinned buffer (chunked if `> 128 MiB`) and returns a fresh owned NumPy array.
    stream: CUDA stream to order the D2H copy on (default: `device.null_stream`).
    copy_out: When `out` is provided, return an owned `.copy()` instead of a view into `out`.
  """
  device = wp.get_device(a.device)
  if not device.is_cuda or not a.ptr:
    res = a.numpy()
    return res.copy() if copy_out else res
  s = device.null_stream if stream is None else stream
  if out is not None:
    wp.copy(out, a, stream=s)
    wp.synchronize_stream(s)
    arr = out.numpy()
    return arr.copy() if copy_out else arr
  if not a.is_contiguous:
    tmp = wp.empty(a.shape, dtype=a.dtype, device="cpu", pinned=True)
    wp.copy(tmp, a, stream=s)
    wp.synchronize_stream(s)
    return tmp.numpy().copy()
  nbytes = int(a.capacity)
  if nbytes == 0:
    return wp.empty(a.shape, dtype=a.dtype, device="cpu").numpy()
  # Allocate via Warp CPU array so vectors (`vec3`), matrices (`mat33`), and `@wp.struct` dtypes
  # get their exact NumPy shape/structured dtype and byte size (`result.nbytes == a.capacity`).
  result = wp.empty(a.shape, dtype=a.dtype, device="cpu").numpy()
  if result.nbytes != nbytes or not result.flags["C_CONTIGUOUS"]:
    tmp = wp.empty(a.shape, dtype=a.dtype, device="cpu", pinned=True)
    wp.copy(tmp, a, stream=s)
    wp.synchronize_stream(s)
    return tmp.numpy().copy()
  dst_u8 = result.view(np.uint8).reshape(-1)
  src_u8 = wp.array(ptr=int(a.ptr), dtype=wp.uint8, shape=(nbytes,), device=device, copy=False)
  with _PINNED_STAGE_LOCK:
    chunk = min(nbytes, _PINNED_STAGE_MAX_BYTES)
    stage = _get_pinned_stage(chunk)
    offset = 0
    while offset < nbytes:
      take = min(chunk, nbytes - offset)
      wp.copy(stage[:take], src_u8[offset : offset + take], stream=s)
      wp.synchronize_stream(s)
      dst_u8[offset : offset + take] = stage[:take].numpy()
      offset += take
  return result


def stream_handle(stream: wp.Stream) -> int:
  """The CUDA handle of `stream` for a native call (OptiX, CUDA): 0 for the device's null stream,
  whose Warp handle is None (a thread of the caller's may hold it current: `host_copy`)."""
  return int(stream.cuda_stream or 0)


@functools.cache
def _resolve(alias: str) -> DeviceCaps:
  """Builds the record of the device `alias` (cached: devices do not change in a process)."""
  device = wp.get_device(alias)
  cuda = device.is_cuda
  arch = int(device.arch) if cuda else 0
  l2_bytes, sm_count, max_smem, total_vram = _query_cuda_hardware(device)
  return DeviceCaps(
    alias=alias,
    kind="cuda" if cuda else "cpu",
    arch=arch,
    rt_cores=cuda and has_rt_cores(arch),
    graphs=cuda,
    conditional_graphs=cuda and wp.is_conditional_graph_supported(),
    pinned=cuda,
    device_textures=cuda,
    parallel_launch=cuda,
    blackwell_rtx=cuda and arch >= _BLACKWELL_RTX_ARCH,
    l2_cache_bytes=l2_bytes,
    sm_count=sm_count,
    max_smem_per_sm=max_smem,
    total_vram_bytes=total_vram,
  )


# launch(a, b): the kernels of one band, over [a, b) of the launch's range.
type BandLaunch = Callable[[int, int], None]


def launch_bands(
  module: wp.Module, *, device: wp.DeviceLike, n: int, launch: BandLaunch, min_band: int, per_core: int = 1
) -> None:
  """Runs `launch(a, b)` (kernels of `module` launched on `device` over [a, b) of a range of `n`)
  over [0, n).

  One call where launches run in parallel; on the CPU (one thread per launch) `per_core` bands of
  at least `min_band` per core (more than one balances bands of uneven cost: a core that ends
  first takes the next), run on the shared band threads (`_POOL`): a launch releases the
  GIL, and each band writes its own outputs, so the result is that of the single launch.
  Concurrent callers (worker threads) queue their bands on the same threads; a call from a band
  itself runs as one launch. `module` is loaded first (one compile, not one per thread).
  `launch` passes `device=` to its launches: the bands set no default device (Warp's default
  device is process-wide: a `wp.ScopedDevice` per band thread raced, and its last restore could
  leave the caller's process on the CPU device).

  Raises:
    ValueError: for `min_band` or `per_core` < 1.
    Exception: the first failing band's, noting how many bands failed.
  """
  if min_band < 1:
    raise ValueError(f"launch_bands: min_band must be >= 1, got {min_band}")
  if per_core < 1:
    raise ValueError(f"launch_bands: per_core must be >= 1, got {per_core}")
  dev = wp.get_device(device)
  serial = device_caps(dev).parallel_launch or _BAND.inside or wp.config.mode == "debug"
  nband = 1 if serial else min(process_cores() * per_core, n // min_band)
  if nband <= 1:
    launch(0, n)
    return
  wp.load_module(module, device=dev)

  def run(k: int) -> None:
    """Band k of `nband`."""
    launch(n * k // nband, n * (k + 1) // nband)

  # Every band ends before this returns, also when one raises (`Executor.map` would cancel the
  # pending bands and leave the running ones writing the caller's arrays after it raised).
  bands = [_POOL.get().submit(run, k) for k in range(nband)]
  concurrent.futures.wait(bands)
  errors = [e for band in bands if (e := band.exception()) is not None]
  if errors:
    errors[0].add_note(f"launch_bands: {len(errors)} of {nband} bands failed (this is the first)")
    raise errors[0]


@final
class _BandThread(threading.local):
  """Per-thread flag of the band threads (`launch_bands` from inside a band runs as one launch:
  no nested waits)."""

  inside = False


_BAND: Final = _BandThread()


def _band_thread(mask: set[int] | None) -> None:
  """Initialiser of a band thread: marks it and gives it the process's affinity `mask` (a new
  thread inherits its creator's, which may be a narrower-pinned worker thread)."""
  _BAND.inside = True
  if mask is not None and sys.platform == "linux":
    os.sched_setaffinity(0, mask)


@final
class _BandPool:
  """The process's band threads, one per core of its affinity, created on first use by any
  thread (sized and pinned by the process's mask, not the caller's) under a lock: concurrent
  first callers share one pool (an unlocked cache let each build its own, whose threads then
  idled for the process's life)."""

  def __init__(self) -> None:
    """No threads yet."""
    self._lock = threading.Lock()
    self._pool: concurrent.futures.ThreadPoolExecutor | None = None

  def get(self) -> concurrent.futures.ThreadPoolExecutor:
    """The pool (created by the first call)."""
    with self._lock:
      if self._pool is None:
        mask = _process_mask()
        self._pool = concurrent.futures.ThreadPoolExecutor(
          process_cores(), thread_name_prefix="rw_band", initializer=_band_thread, initargs=(mask,)
        )
      return self._pool

  def forget(self) -> None:
    """After a fork, in the child: none of the parent's threads (nor its lock state) exist there."""
    self._lock = threading.Lock()
    self._pool = None


# The band threads live as long as the process (`concurrent.futures` joins them at exit).
_POOL: Final = _BandPool()

# A forked child has none of the parent's threads (and maybe other cores): it makes its own pool
# (POSIX; Windows has no fork). A later `os.fork()` from a multi-threaded process gets Python's
# (3.12+) DeprecationWarning; the child does not deadlock: it never waits on the parent's band
# threads, nor on a lock a parent thread held while forking.
if sys.platform != "win32":
  os.register_at_fork(after_in_child=_POOL.forget)


def _process_mask() -> set[int] | None:
  """The process's CPU affinity (its main thread's on Linux: `sched_getaffinity(0)` would be the
  calling thread's); None where the OS has none."""
  if sys.platform == "linux":
    return os.sched_getaffinity(os.getpid())
  return None


def process_cores() -> int:
  """The cores this process may run on (its affinity mask where the OS has one: Linux)."""
  mask = _process_mask()
  return len(mask) if mask is not None else os.cpu_count() or 1
