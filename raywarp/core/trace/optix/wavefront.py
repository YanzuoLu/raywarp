"""3-stage thin-trace / wavefront renderer (`WavefrontRenderer`), plus wavefront GI bake,
light-grid visibility, and soft area-shadow passes routed through `OptixThinTracer`.

Executes frames in world/pixel chunks auto-sized to a ~256 MiB scratch VRAM budget (or an explicit
`tuning.wavefront_chunk_pixels` override), with zero host-device syncs on GPU and full
`Renderer.capture` CUDA-graph compatibility:
- Stage 1 (OptiX thin module or CPU software stub): primary rays -> 16 B/sample `vec4ui` `VisBuffer`
- Stage 2 (Warp CUDA kernel `shade_primary`): L2 `same_surface` multisampling with co-planar mesh
  shortcut, surface/ambient/emission/unshadowed lights, AOV writes, direct-indexed 1-caster or
  warp-aggregated compacted `ShadowBatch` / `ReflectQueue` / `LayerQueue`
- Stage 3A: batched shadow traces (gated on `need_shadows`) + optional `resolve_budget`
- Stage 3C: iterative ping-pong translucent layers (skipped on opaque scenes)
- Stage 3B: batched glossy/clearcoat reflections (skipped when no reflective material is active)
- Stage 4 (`finalize_chunk` + optional `write_motion`): uniform or exponential height fog,
  lean `aa.spp` downsample skipping `vis` reads on `SHARED`/no-fog, tone map, and `OutputArrays`.
"""

from __future__ import annotations

import ctypes
import sys
import weakref
from collections.abc import Iterator
from typing import TYPE_CHECKING, Final, Protocol, final

import numpy as np
import warp as wp

from raywarp.core.kernels import layer, wf_common, wf_finalize, wf_gi, wf_primary, wf_secondary
from raywarp.core.kernels.abi.output_layout import OUT_DEPTH, OUT_DIRECT, OUT_FIRST, OUT_INDIRECT, OUT_SEG, OUT_SHADOW
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
from raywarp.core.kernels.queue_fault import STAGE_AREA, STAGE_LAYER, STAGE_PRIMARY, STAGE_REFLECTION, SoftwareQueueFault
from raywarp.core.kernels.wf_common import (
  SHADOW_COUNT,
  SHADOW_FULL,
  SHADOW_REPLAY,
  WAVEFRONT_FEATURES,
  BudgetQueue,
  ClosestBatch,
  LayerQueue,
  PartialPixel,
  ReflectQueue,
  ShadowBatch,
  ShadowEvent,
  VisBuffer,
  WavefrontChunk,
  WavefrontGeo,
  layer_count,
  magic_u32,
  reset_counter_kernel,
  reset_layer_counters_kernel,
  reset_queues_kernel,
  shading_outputs,
  zero_float_kernel,
  zero_soft_chunk_kernel,
  zero_vec3_kernel,
)
from raywarp.core.pipeline.platform import tuning
from raywarp.core.pipeline.platform.device import (
  MIN_L2_CHUNKING_BYTES,
  device_caps,
  host_copy,
  launch_bands,
)
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials.material import LayeredMaterials, Materials
from raywarp.core.trace.optix import rich_post
from raywarp.core.trace.optix.dispatch import (
  _INLINE_SPLIT_AOV_BITS as _INLINE_SPLIT_AOV_BITS,
)
from raywarp.core.trace.optix.dispatch import (
  _REFLECTIVE_FIELDS as _REFLECTIVE_FIELDS,
)
from raywarp.core.trace.optix.dispatch import (
  _RICH_EXTRA_AOV_BITS as _RICH_EXTRA_AOV_BITS,
)
from raywarp.core.trace.optix.dispatch import (
  _alloc_closest_batch as _alloc_closest_batch,
)
from raywarp.core.trace.optix.dispatch import (
  _alloc_linked_shadow_state as _alloc_linked_shadow_state,
)
from raywarp.core.trace.optix.dispatch import (
  _alloc_vis as _alloc_vis,
)
from raywarp.core.trace.optix.dispatch import (
  _camera_model_id as _camera_model_id,
)
from raywarp.core.trace.optix.dispatch import (
  _copy_struct as _copy_struct,
)
from raywarp.core.trace.optix.dispatch import (
  _count_casters as _count_casters,
)
from raywarp.core.trace.optix.dispatch import (
  _count_dir_casters as _count_dir_casters,
)
from raywarp.core.trace.optix.dispatch import (
  _derive_scene_caps as _derive_scene_caps,
)
from raywarp.core.trace.optix.dispatch import (
  _dummy_f32_1d as _dummy_f32_1d,
)
from raywarp.core.trace.optix.dispatch import (
  _dummy_u8_2d as _dummy_u8_2d,
)
from raywarp.core.trace.optix.dispatch import (
  _has_reflective as _has_reflective,
)
from raywarp.core.trace.optix.dispatch import (
  _materials_from_layered as _materials_from_layered,
)
from raywarp.core.trace.optix.dispatch import (
  _max_rays_per_caster as _max_rays_per_caster,
)
from raywarp.core.trace.optix.dispatch import (
  _new_chunk as _new_chunk,
)
from raywarp.core.trace.optix.dispatch import (
  _rich_cam_model_id as _rich_cam_model_id,
)
from raywarp.core.trace.optix.dispatch import (
  _SceneCaps as _SceneCaps,
)
from raywarp.core.trace.optix.dispatch import (
  _static_scene_caps as _static_scene_caps,
)
from raywarp.core.trace.optix.dispatch import (
  _StaticSceneCaps as _StaticSceneCaps,
)
from raywarp.core.trace.optix.dispatch import (
  _wavefront_trace_flags as _wavefront_trace_flags,
)
from raywarp.core.trace.optix.dispatch import (
  _wavefront_word as _wavefront_word,
)
from raywarp.core.trace.optix.dispatch import (
  build_wavefront_structs as build_wavefront_structs,
)
from raywarp.core.trace.optix.dispatch import (
  can_use_inline_fast as can_use_inline_fast,
)
from raywarp.core.trace.optix.dispatch import (
  can_use_sw_inline_fast as can_use_sw_inline_fast,
)
from raywarp.core.trace.optix.dispatch import (
  inline_fast_tier as inline_fast_tier,
)
from raywarp.core.trace.optix.gi_rays import (
  WavefrontGiRays as WavefrontGiRays,
)
from raywarp.core.trace.optix.gi_rays import (
  WavefrontPlacement as WavefrontPlacement,
)
from raywarp.core.trace.optix.gi_rays import (
  _GiScratch as _GiScratch,
)
from raywarp.core.trace.optix.gi_rays import (
  _set_count_kernel as _set_count_kernel,
)
from raywarp.core.trace.optix.legacy_scratch import (
  DEFAULT_LEGACY_ARENA_BYTES,
  DEFAULT_LEGACY_LANES,
  ScratchLayout,
  ScratchPlan,
  ScratchTable,
  plan_legacy_scratch,
  soa_tables,
)
from raywarp.core.trace.optix.thin_fast_software import (
  SoftwareInlineFastRenderer,
  _is_lean_shared_core,
  sw_fast_kernels_for_mode,
  sw_fast_mode,
)
from raywarp.core.trace.optix.thin_fast_software import (
  reset_sw_fast_compile_count as reset_sw_fast_compile_count,
)
from raywarp.core.trace.optix.thin_fast_software import (
  sw_fast_compile_count as sw_fast_compile_count,
)
from raywarp.core.trace.optix.thin_optix import (
  _THIN_COMPILE_COUNT as _THIN_COMPILE_COUNT,
)
from raywarp.core.trace.optix.thin_optix import (
  OptixThinFastPipeline as OptixThinFastPipeline,
)
from raywarp.core.trace.optix.thin_optix import (
  OptixThinFastRichPipeline as OptixThinFastRichPipeline,
)
from raywarp.core.trace.optix.thin_optix import (
  OptixThinPipeline as OptixThinPipeline,
)
from raywarp.core.trace.optix.thin_optix import (
  OptixThinTracer as OptixThinTracer,
)
from raywarp.core.trace.optix.thin_optix import (
  _get_thin_fast_ptx_and_module as _get_thin_fast_ptx_and_module,
)
from raywarp.core.trace.optix.thin_optix import (
  _get_thin_ptx_and_module as _get_thin_ptx_and_module,
)
from raywarp.core.trace.optix.thin_optix import (
  precompile_ptx as precompile_ptx,
)
from raywarp.core.trace.optix.thin_optix import (
  reset_thin_compile_count as reset_thin_compile_count,
)
from raywarp.core.trace.optix.thin_optix import (
  reset_thin_fast_compile_count as reset_thin_fast_compile_count,
)
from raywarp.core.trace.optix.thin_optix import (
  reset_thin_fast_ptx_compile_count as reset_thin_fast_ptx_compile_count,
)
from raywarp.core.trace.optix.thin_optix import (
  reset_thin_fast_rich_compile_count as reset_thin_fast_rich_compile_count,
)
from raywarp.core.trace.optix.thin_optix import (
  reset_thin_fast_rich_ptx_compile_count as reset_thin_fast_rich_ptx_compile_count,
)
from raywarp.core.trace.optix.thin_optix import (
  thin_compile_count as thin_compile_count,
)
from raywarp.core.trace.optix.thin_optix import (
  thin_fast_compile_count as thin_fast_compile_count,
)
from raywarp.core.trace.optix.thin_optix import (
  thin_fast_ptx_compile_count as thin_fast_ptx_compile_count,
)
from raywarp.core.trace.optix.thin_optix import (
  thin_fast_rich_compile_count as thin_fast_rich_compile_count,
)
from raywarp.core.trace.optix.thin_optix import (
  thin_fast_rich_ptx_compile_count as thin_fast_rich_ptx_compile_count,
)
from raywarp.core.trace.optix.thin_software import (
  SoftwareThinTracer as SoftwareThinTracer,
)
from raywarp.core.trace.optix.thin_software import (
  reset_software_thin_compile_count as reset_software_thin_compile_count,
)
from raywarp.core.trace.optix.thin_software import (
  software_thin_compile_count as software_thin_compile_count,
)
from raywarp.core.trace.rays import camera

if TYPE_CHECKING:
  from collections.abc import Callable

  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.shade.lights import flood
  from raywarp.core.shade.shadows.area import AreaLaunch
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.optix import accel

# Shading AOV bits that require sample 0 to shoot the pixel centre ray when `aa.spp > 1`.
_SHADING_AOV_BITS: Final = shading_outputs(WAVEFRONT_FEATURES)

# Default auto-sized scratch VRAM & L2-cache chunking bounds.
_DEFAULT_CHUNK_TARGET: Final = 1 << 20
_MIN_AUTO_VRAM_BUDGET: Final = 512 << 20
_MAX_AUTO_VRAM_BUDGET: Final = 2 << 30
_MAX_AUTO_SAMPLES: Final = 16 << 20
_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: Final = 38
_L2_CHUNK_FRACTION: Final = 0.65
_MIN_L2_CHUNK_SAMPLES: Final = 65_536
_SM_SATURATION_SAMPLES: Final = 2048
# Grid-stride launch width cap for compacted secondary/shadow batches (saturates every SM without
# dispatching millions of idle threads on sparse reflection/layer/shadow queues).
_BATCH_LAUNCH_CAP: Final = 524_288
# Minimum work items per CPU band and bands per core for multi-core CPU Wavefront shading passes
# (`device.launch_bands`; single launch on CUDA with zero overhead).
_WF_CPU_BAND: Final = 1024
_WF_CPU_BANDS_PER_CORE: Final = 4


def _auto_vram_budget(device: wp.Device) -> int:
  """Auto-sized Wavefront scratch VRAM budget for `device`: 1/12 of CUDA total VRAM clamped to
  `[512 MiB, 2 GiB]` (`512 MiB` on CPU or when total VRAM is unavailable)."""
  if device_caps(device).kind != "cuda":
    return _MIN_AUTO_VRAM_BUDGET
  total_mem = int(getattr(device, "total_memory", 0) or 0)
  if total_mem <= 0:
    return _MIN_AUTO_VRAM_BUDGET
  return min(_MAX_AUTO_VRAM_BUDGET, max(_MIN_AUTO_VRAM_BUDGET, total_mem // 12))


def _query_l2_cache_bytes(device: wp.Device) -> int:
  """Queries CUDA GPU L2 cache size in bytes (0 on CPU or when the CUDA driver attribute is
  unavailable)."""
  if device_caps(device).kind != "cuda":
    return 0
  attr = int(getattr(device, "l2_cache_size", 0) or 0)
  if attr > 0:
    return attr
  ordinal = int(getattr(device, "ordinal", -1))
  if ordinal < 0:
    return 0
  try:
    lib_name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
    libcuda = ctypes.CDLL(lib_name)
    val = ctypes.c_int(0)
    res = libcuda.cuDeviceGetAttribute(ctypes.byref(val), _CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, ordinal)
    return val.value if res == 0 and val.value > 0 else 0
  except Exception:  # noqa: BLE001
    return 0


def _l2_chunk_cap(
  l2_bytes: int,
  sm_count: int,
  bytes_per_sample: int,
  samples_per_world: int = 0,
) -> int | None:
  """L2-cache-resident sample cap `~0.65 * L2_bytes / bytes_per_sample`.

  Returns `None` (falling back to the VRAM / `_MAX_AUTO_SAMPLES` cap) when L2 size is unavailable,
  when L2 cannot hold even the SM saturation floor `max(sm_count * 2048, 65536)` (e.g. 6 MiB L2
  on A10G, where clamping up to `min_sat` loses L2 residency while shattering frames), or when
  `samples_per_world > 0` and L2 cannot hold a single full world (preventing sub-world tail-chunk
  shattering).
  """
  if l2_bytes < MIN_L2_CHUNKING_BYTES:
    return None
  min_sat = max(sm_count * _SM_SATURATION_SAMPLES, _MIN_L2_CHUNK_SAMPLES)
  l2_samples = int((_L2_CHUNK_FRACTION * l2_bytes) // max(bytes_per_sample, 1))
  if l2_samples < min_sat:
    return None
  if samples_per_world > 0 and l2_samples < samples_per_world:
    return None
  return l2_samples


_CLOSEST_COLUMNS: Final = {"ray0": 16, "direction": 12, "meta": 8, "vis": 16}
_SHADOW_COLUMNS: Final = {"ray0": 16, "weight": 12, "meta": 12}


def _camera_scratch_tables(  # noqa: PLR0913
  *,
  direct: bool,
  indirect: bool,
  center: bool,
  shadow_aov: bool,
  svgf: bool,
  reflect: bool,
  layer_queue: bool,
  budget: bool,
  linked: bool,
  soft: bool,
  ordered_shadows: bool,
  ordered_reflections: bool,
) -> tuple[ScratchTable, ...]:
  """All allocations retained by the camera chunk, excluding aliases held by its structs."""
  tables = list(soa_tables("shadow", "shadow", _SHADOW_COLUMNS, minimum=1))
  tables.extend(soa_tables("primary", "root", {"vis": 16, "hdr": 12}))
  tables.append(ScratchTable("primary.direct", "root" if direct else "fixed", 12))
  tables.append(ScratchTable("primary.indirect", "root" if indirect else "fixed", 12))
  tables.append(ScratchTable("primary.scale", "pixel" if direct or indirect else "fixed", 4))
  tables.append(ScratchTable("primary.shadow_aov", "pixel" if shadow_aov else "fixed", 4))
  tables.append(ScratchTable("primary.center_vis", "pixel" if center else "fixed", 16))
  tables.append(ScratchTable("primary.refl_distance", "root" if svgf else "fixed", 4))
  tables.extend(soa_tables("reflection", "reflection" if reflect else "fixed", {
    "weight": 12, "unoccluded": 12, "cone_spread": 8, "world_flags": 4, "dst_slot": 4,
    "normal_packed": 4, "head_packed": 4, "seed_stream": 8,
  }))
  tables.extend(soa_tables("reflection_hit", "reflection" if reflect else "fixed", _CLOSEST_COLUMNS))
  for side in ("layer_a", "layer_b"):
    axis = "root" if layer_queue else "fixed"
    tables.extend(soa_tables(side, axis, {
      "origin": 12, "direction": 12, "max_dist": 4, "travelled": 4, "throughput": 4, "tint": 12,
      "cone_spread": 8, "head_packed": 4, "seed_stream": 8, "world_flags": 4, "dst_slot": 4,
      "inside": 4, "layers_counted": 4, "medium": ctypes.sizeof(layer.MediumStack.ctype),
    }))
    tables.extend(soa_tables(f"{side}.hit", axis, _CLOSEST_COLUMNS))
  tables.extend(soa_tables("budget", "budget" if budget else "fixed", {
    "dst_slot": 4, "mode_flags": 4, "total": 12, "casters": 12, "traced": 12, "next_c": 12,
    "layer_scale": 12, "weakest_y": 4, "next_y": 4,
  }))
  tables.append(ScratchTable("budget.vis", "budget_route" if budget else "fixed", 12, minimum=2))
  link_axis = "shadow" if linked else "fixed"
  tables.extend(soa_tables("linked", link_axis, {
    "light": 4, "origin": 12, "direction": 12, "remaining": 4, "vis": 12, "active": 4, "last_inst": 8,
  }, minimum=1))
  tables.extend(soa_tables("linked.hit", link_axis, _CLOSEST_COLUMNS, minimum=1))
  tables.extend(soa_tables("soft", "shadow" if soft else "fixed", {"pen_param": 16, "pix_dst": 4}, minimum=1))
  tables.extend(soa_tables("soft.chunk", "pixel" if soft else "fixed", {
    "accum": 12, "unsh": 12, "pen_acc": 8, "state_bits": 4, "geom": 4, "pix_info": 16,
  }))
  tables.extend(soa_tables("soft.frame", "world_pixels" if soft else "fixed", {"soft": 4, "unsh": 4, "meta": 4}))
  for q in ("shadow", "reflection", "layer_a", "layer_b", "budget", "linked.hit"):
    tables.append(ScratchTable(f"{q}.count", "fixed", 4))
  if ordered_shadows:
    tables.extend(soa_tables("shadow.links", "producer", {"first": 4, "last": 4}))
    tables.append(ScratchTable("shadow.links.next", "shadow", 4))
    tables.extend(soa_tables("shadow.events", "producer", {
      "inputs": ctypes.sizeof(ShadowEvent.ctype), "budget": 4, "emitted": 8, "prefix": 8, "cursor": 8,
    }, window_only=True))
    if budget:
      tables.extend(soa_tables("budget.links", "root", {"first": 4, "last": 4}))
      tables.append(ScratchTable("budget.links.next", "budget", 4))
  if ordered_reflections:
    tables.extend(soa_tables("reflection.links", "root", {"first": 4, "last": 4}))
    tables.append(ScratchTable("reflection.links.next", "reflection", 4))
  return tuple(tables)


def _sample_chunks(nray: int, width: int, spp2: int, split: int) -> Iterator[tuple[int, int, int, int]]:
  """Whole-pixel bands, or consecutive slices of one pixel's samples when only those fit."""
  for first in range(0, nray, width):
    count = min(width, nray - first)
    if split == 0:
      yield first, count, 0, 0
    else:
      for sub in range(0, spp2, split):
        yield first, 1, sub, min(split, spp2 - sub)


def _area_scratch_plan(total: int, requested: int, items: int, samples: int, available: int | None) -> ScratchPlan:
  tables = (
    *soa_tables("area.pixel", "root", {"world_adr": 8, "pixel_info": 12, "origin": 12, "direction": 12,
                                        "cone": 8, "range": 8}),
    *soa_tables("area.hit", "root", _CLOSEST_COLUMNS),
    *soa_tables("area.window", "root", {"inputs": ctypes.sizeof(wf_secondary.AreaRoot.ctype),
                                         "sums": ctypes.sizeof(wf_secondary.AreaPixelSum.ctype)}, window_only=True),
    *soa_tables("area.item", "item", {"c_fade": 12, "v_weight": 4, "first": 4, "last": 4}),
    *soa_tables("area.visibility", "item", {"hdr": 12}, scale=2),
    *soa_tables("area.shadow", "shadow", {**_SHADOW_COLUMNS, "next": 4}),
    *soa_tables("area.replay", "item", {"samples": ctypes.sizeof(wf_secondary.AreaItemShadow.ctype),
                                          "emitted": 8, "prefix": 8, "cursor": 8}, ray_window_only=True),
    *soa_tables("area.fixed", "fixed", {"pixel_count": 4, "item_count": 4, "shadow_count": 4, "direct": 12,
                                         "indirect": 12, "budget": 12, "shadow_aov": 4, "primary_scale": 4,
                                         "soft_pen": 16, "soft_pix": 4, "soft_accum": 12, "soft_unsh": 12,
                                         "soft_pen_acc": 8, "soft_state": 4, "soft_geom": 4, "soft_info": 16}),
  )
  return plan_legacy_scratch(
    ScratchLayout("software area", "soft and hard shadows", total, requested, tables,
                  items_per_root=items, shadows_per_item=samples),
    lane_cap=DEFAULT_LEGACY_LANES, arena_bytes=DEFAULT_LEGACY_ARENA_BYTES, available_bytes=available,
  )


def _alloc_reflect_queue(cap: int, device: wp.Device) -> ReflectQueue:
  """Allocates a fixed-capacity `ReflectQueue` SoA."""
  rq = ReflectQueue()
  rq.weight = wp.zeros(cap, dtype=wp.vec3, device=device)
  rq.unoccluded = wp.zeros(cap, dtype=wp.vec3, device=device)
  rq.cone_spread = wp.zeros(cap, dtype=wp.vec2, device=device)
  rq.world_flags = wp.zeros(cap, dtype=wp.int32, device=device)
  rq.dst_slot = wp.zeros(cap, dtype=wp.int32, device=device)
  rq.normal_packed = wp.zeros(cap, dtype=wp.uint32, device=device)
  rq.head_packed = wp.zeros(cap, dtype=wp.uint32, device=device)
  rq.seed_stream = wp.zeros(cap, dtype=wp.vec2i, device=device)
  rq.count = wp.zeros(1, dtype=wp.int32, device=device)
  rq.capacity = cap
  return rq


def _alloc_layer_queue(cap: int, device: wp.Device) -> LayerQueue:
  """Allocates a fixed-capacity `LayerQueue` SoA."""
  lq = LayerQueue()
  lq.origin = wp.zeros(cap, dtype=wp.vec3, device=device)
  lq.direction = wp.zeros(cap, dtype=wp.vec3, device=device)
  lq.max_dist = wp.zeros(cap, dtype=wp.float32, device=device)
  lq.travelled = wp.zeros(cap, dtype=wp.float32, device=device)
  lq.throughput = wp.zeros(cap, dtype=wp.float32, device=device)
  lq.tint = wp.zeros(cap, dtype=wp.vec3, device=device)
  lq.cone_spread = wp.zeros(cap, dtype=wp.vec2, device=device)
  lq.head_packed = wp.zeros(cap, dtype=wp.uint32, device=device)
  lq.seed_stream = wp.zeros(cap, dtype=wp.vec2i, device=device)
  lq.world_flags = wp.zeros(cap, dtype=wp.int32, device=device)
  lq.dst_slot = wp.zeros(cap, dtype=wp.int32, device=device)
  lq.inside = wp.zeros(cap, dtype=wp.int32, device=device)
  lq.layers_counted = wp.zeros(cap, dtype=wp.int32, device=device)
  lq.medium = wp.zeros(cap, dtype=layer.MediumStack, device=device)
  lq.count = wp.zeros(1, dtype=wp.int32, device=device)
  lq.capacity = cap
  return lq


def _alloc_budget_queue(cap: int, device: wp.Device) -> BudgetQueue:
  """Allocates a fixed-capacity `BudgetQueue` SoA."""
  bq = BudgetQueue()
  bq.dst_slot = wp.zeros(cap, dtype=wp.int32, device=device)
  bq.mode_flags = wp.zeros(cap, dtype=wp.int32, device=device)
  bq.total = wp.zeros(cap, dtype=wp.vec3, device=device)
  bq.casters = wp.zeros(cap, dtype=wp.vec3, device=device)
  bq.traced = wp.zeros(cap, dtype=wp.vec3, device=device)
  bq.next_c = wp.zeros(cap, dtype=wp.vec3, device=device)
  bq.layer_scale = wp.zeros(cap, dtype=wp.vec3, device=device)
  bq.weakest_y = wp.zeros(cap, dtype=wp.float32, device=device)
  bq.next_y = wp.zeros(cap, dtype=wp.float32, device=device)
  bq.count = wp.zeros(1, dtype=wp.int32, device=device)
  bq.capacity = cap
  return bq


@final
class WavefrontScratch:
  """O(1) per-chunk scratch buffers lazily sized to `(p_batch, pix_1x)` and active features."""

  def __init__(self, device: wp.Device) -> None:
    """Initializes empty 1-element scratch arrays on `device` (grown lazily by `ensure`)."""
    self.device = device
    self.p_batch = 0
    self.pix_1x = 0
    self.sh_cap = 0
    self.rq_cap = 0
    self.lq_cap = 0
    self.bq_cap = 0
    self.link_cap = 0
    self.has_direct = False
    self.has_indirect = False
    self.has_primary_scale = False
    self.has_shadow_aov = False
    self.has_center = False
    self.has_svgf = False
    self.has_soft = False
    self.soft_sh_cap = 0
    self.soft_frame_cap = 0

    self.primary_vis = _alloc_vis(1, device)
    self.center_vis = _alloc_vis(1, device)
    self.accum_hdr = wp.zeros(1, dtype=wp.vec3, device=device)
    self.accum_direct = wp.zeros(1, dtype=wp.vec3, device=device)
    self.accum_indirect = wp.zeros(1, dtype=wp.vec3, device=device)
    self.svgf_refl_dist_slot = wp.zeros(1, dtype=wp.float32, device=device)
    self.primary_scale = wp.zeros(1, dtype=wp.float32, device=device)
    self.shadow_aov = wp.zeros(1, dtype=wp.float32, device=device)
    self.budget_vis = wp.zeros(2, dtype=wp.vec3, device=device)
    self.soft_pen_param = wp.zeros(1, dtype=wp.vec4, device=device)
    self.soft_pix_dst = wp.zeros(1, dtype=wp.int32, device=device)
    self.soft_accum = wp.zeros(1, dtype=wp.vec3, device=device)
    self.soft_unsh = wp.zeros(1, dtype=wp.vec3, device=device)
    self.soft_pen_acc = wp.zeros(1, dtype=wp.vec2, device=device)
    self.soft_state_bits = wp.zeros(1, dtype=wp.uint32, device=device)
    self.soft_geom = wp.zeros(1, dtype=wp.uint32, device=device)
    self.soft_pix_info = wp.zeros(1, dtype=wp.vec4, device=device)
    self.soft_buf = wp.zeros(1, dtype=wp.uint32, device=device)
    self.unsh_buf = wp.zeros(1, dtype=wp.uint32, device=device)
    self.soft_meta = wp.zeros(1, dtype=wp.uint32, device=device)
    self.shadow_batch = self._make_shadow_batch(1)
    self.reflect_queue = _alloc_reflect_queue(1, device)
    self.reflect_cb = _alloc_closest_batch(1, device, count=self.reflect_queue.count)
    self.layer_queue_a = _alloc_layer_queue(1, device)
    self.layer_cb_a = _alloc_closest_batch(1, device, count=self.layer_queue_a.count)
    self.layer_queue_b = _alloc_layer_queue(1, device)
    self.layer_cb_b = _alloc_closest_batch(1, device, count=self.layer_queue_b.count)
    self.budget_queue = _alloc_budget_queue(1, device)
    self.shadow_light_idx = wp.zeros(1, dtype=wp.int32, device=device)
    self.linked_st = _alloc_linked_shadow_state(1, device)
    self.linked_cb = _alloc_closest_batch(1, device)

  def _make_shadow_batch(self, cap: int) -> ShadowBatch:
    dev = self.device
    sq = ShadowBatch()
    sq.ray0 = wp.zeros(cap, dtype=wp.vec4, device=dev)
    sq.weight = wp.zeros(cap, dtype=wp.vec3, device=dev)
    sq.meta = wp.zeros(cap, dtype=wp.vec3i, device=dev)
    sq.count = wp.zeros(1, dtype=wp.int32, device=dev)
    sq.capacity = cap
    sq.accum_hdr = self.accum_hdr
    sq.accum_direct = self.accum_direct
    sq.accum_indirect = self.accum_indirect
    sq.budget_vis = self.budget_vis
    sq.shadow_aov = self.shadow_aov
    sq.primary_scale = self.primary_scale
    sq.soft_filter = 0
    sq.soft_pen_param = self.soft_pen_param
    sq.soft_pix_dst = self.soft_pix_dst
    sq.soft_accum = self.soft_accum
    sq.soft_unsh = self.soft_unsh
    sq.soft_pen_acc = self.soft_pen_acc
    sq.soft_state_bits = self.soft_state_bits
    sq.soft_geom = self.soft_geom
    sq.soft_pix_info = self.soft_pix_info
    return sq

  def trim(  # noqa: PLR0915 (resets optional feature scratch buffers when toggled off)
    self,
    *,
    need_reflect: bool,
    need_layers: bool,
    need_budget: bool,
    need_direct: bool,
    need_indirect: bool,
    need_shadow_aov: bool,
    need_center: bool,
    need_svgf: bool = False,
    need_linking: bool = False,
    need_soft: bool = False,
  ) -> None:
    """Frees optional feature scratch buffers when those features are toggled off (outside CUDA
    graph capture)."""
    dev = self.device
    if device_caps(dev).capturing():
      return
    if not need_direct and self.has_direct:
      self.accum_direct = wp.zeros(1, dtype=wp.vec3, device=dev)
      self.has_direct = False
    if not need_indirect and self.has_indirect:
      self.accum_indirect = wp.zeros(1, dtype=wp.vec3, device=dev)
      self.has_indirect = False
    if not (need_direct or need_indirect) and self.has_primary_scale:
      self.primary_scale = wp.zeros(1, dtype=wp.float32, device=dev)
      self.has_primary_scale = False
    if not need_shadow_aov and self.has_shadow_aov:
      self.shadow_aov = wp.zeros(1, dtype=wp.float32, device=dev)
      self.has_shadow_aov = False
    if not need_center and self.has_center:
      self.center_vis = _alloc_vis(1, dev)
      self.has_center = False
    if not need_svgf and self.has_svgf:
      self.svgf_refl_dist_slot = wp.zeros(1, dtype=wp.float32, device=dev)
      self.has_svgf = False
    if not need_reflect and self.rq_cap > 0:
      self.rq_cap = 0
      self.reflect_queue = _alloc_reflect_queue(1, dev)
      self.reflect_cb = _alloc_closest_batch(1, dev, count=self.reflect_queue.count)
    if not need_layers and self.lq_cap > 0:
      self.lq_cap = 0
      self.layer_queue_a = _alloc_layer_queue(1, dev)
      self.layer_cb_a = _alloc_closest_batch(1, dev, count=self.layer_queue_a.count)
      self.layer_queue_b = _alloc_layer_queue(1, dev)
      self.layer_cb_b = _alloc_closest_batch(1, dev, count=self.layer_queue_b.count)
    if not need_budget and self.bq_cap > 0:
      self.bq_cap = 0
      self.budget_queue = _alloc_budget_queue(1, dev)
      self.budget_vis = wp.zeros(2, dtype=wp.vec3, device=dev)
    if not need_linking and self.link_cap > 0:
      self.link_cap = 0
      self.shadow_light_idx = wp.zeros(1, dtype=wp.int32, device=dev)
      self.linked_st = _alloc_linked_shadow_state(1, dev)
      self.linked_cb = _alloc_closest_batch(1, dev)
    if not need_soft and (self.has_soft or self.soft_sh_cap > 0 or self.soft_frame_cap > 0):
      self.has_soft = False
      self.soft_sh_cap = 0
      self.soft_frame_cap = 0
      self.soft_pen_param = wp.zeros(1, dtype=wp.vec4, device=dev)
      self.soft_pix_dst = wp.zeros(1, dtype=wp.int32, device=dev)
      self.soft_accum = wp.zeros(1, dtype=wp.vec3, device=dev)
      self.soft_unsh = wp.zeros(1, dtype=wp.vec3, device=dev)
      self.soft_pen_acc = wp.zeros(1, dtype=wp.vec2, device=dev)
      self.soft_state_bits = wp.zeros(1, dtype=wp.uint32, device=dev)
      self.soft_geom = wp.zeros(1, dtype=wp.uint32, device=dev)
      self.soft_pix_info = wp.zeros(1, dtype=wp.vec4, device=dev)
      self.soft_buf = wp.zeros(1, dtype=wp.uint32, device=dev)
      self.unsh_buf = wp.zeros(1, dtype=wp.uint32, device=dev)
      self.soft_meta = wp.zeros(1, dtype=wp.uint32, device=dev)
    self.shadow_batch.accum_direct = self.accum_direct
    self.shadow_batch.accum_indirect = self.accum_indirect
    self.shadow_batch.budget_vis = self.budget_vis
    self.shadow_batch.shadow_aov = self.shadow_aov
    self.shadow_batch.primary_scale = self.primary_scale
    self.shadow_batch.soft_pen_param = self.soft_pen_param
    self.shadow_batch.soft_pix_dst = self.soft_pix_dst
    self.shadow_batch.soft_accum = self.soft_accum
    self.shadow_batch.soft_unsh = self.soft_unsh
    self.shadow_batch.soft_pen_acc = self.soft_pen_acc
    self.shadow_batch.soft_state_bits = self.soft_state_bits
    self.shadow_batch.soft_geom = self.soft_geom
    self.shadow_batch.soft_pix_info = self.soft_pix_info

  def release(self) -> None:
    """Releases all scratch VRAM back to minimal 1-element placeholders (called on `close`)."""
    dev = self.device
    self.p_batch = 0
    self.pix_1x = 0
    self.sh_cap = 0
    self.rq_cap = 0
    self.lq_cap = 0
    self.bq_cap = 0
    self.link_cap = 0
    self.has_direct = False
    self.has_indirect = False
    self.has_primary_scale = False
    self.has_shadow_aov = False
    self.has_center = False
    self.has_svgf = False
    self.has_soft = False
    self.soft_sh_cap = 0
    self.soft_frame_cap = 0
    self.primary_vis = _alloc_vis(1, dev)
    self.center_vis = _alloc_vis(1, dev)
    self.accum_hdr = wp.zeros(1, dtype=wp.vec3, device=dev)
    self.accum_direct = wp.zeros(1, dtype=wp.vec3, device=dev)
    self.accum_indirect = wp.zeros(1, dtype=wp.vec3, device=dev)
    self.svgf_refl_dist_slot = wp.zeros(1, dtype=wp.float32, device=dev)
    self.primary_scale = wp.zeros(1, dtype=wp.float32, device=dev)
    self.shadow_aov = wp.zeros(1, dtype=wp.float32, device=dev)
    self.budget_vis = wp.zeros(2, dtype=wp.vec3, device=dev)
    self.soft_pen_param = wp.zeros(1, dtype=wp.vec4, device=dev)
    self.soft_pix_dst = wp.zeros(1, dtype=wp.int32, device=dev)
    self.soft_accum = wp.zeros(1, dtype=wp.vec3, device=dev)
    self.soft_unsh = wp.zeros(1, dtype=wp.vec3, device=dev)
    self.soft_pen_acc = wp.zeros(1, dtype=wp.vec2, device=dev)
    self.soft_state_bits = wp.zeros(1, dtype=wp.uint32, device=dev)
    self.soft_geom = wp.zeros(1, dtype=wp.uint32, device=dev)
    self.soft_pix_info = wp.zeros(1, dtype=wp.vec4, device=dev)
    self.soft_buf = wp.zeros(1, dtype=wp.uint32, device=dev)
    self.unsh_buf = wp.zeros(1, dtype=wp.uint32, device=dev)
    self.soft_meta = wp.zeros(1, dtype=wp.uint32, device=dev)
    self.shadow_batch = self._make_shadow_batch(1)
    self.reflect_queue = _alloc_reflect_queue(1, dev)
    self.reflect_cb = _alloc_closest_batch(1, dev, count=self.reflect_queue.count)
    self.layer_queue_a = _alloc_layer_queue(1, dev)
    self.layer_cb_a = _alloc_closest_batch(1, dev, count=self.layer_queue_a.count)
    self.layer_queue_b = _alloc_layer_queue(1, dev)
    self.layer_cb_b = _alloc_closest_batch(1, dev, count=self.layer_queue_b.count)
    self.budget_queue = _alloc_budget_queue(1, dev)
    self.shadow_light_idx = wp.zeros(1, dtype=wp.int32, device=dev)
    self.linked_st = _alloc_linked_shadow_state(1, dev)
    self.linked_cb = _alloc_closest_batch(1, dev)

  def ensure(  # noqa: C901, PLR0915  # monotonically grows Wavefront per-chunk scratch buffers
    self,
    *,
    p_batch: int,
    pix_1x: int,
    need_reflect: bool,
    need_layers: bool,
    need_budget: bool,
    need_direct: bool,
    need_indirect: bool,
    need_shadow_aov: bool,
    need_center: bool,
    need_svgf: bool = False,
    need_linking: bool = False,
    need_soft: bool = False,
    soft_frame_npix: int = 0,
    shadow_mult: int = 2,
    refl_mult: int = 1,
    planned: bool = False,
  ) -> None:
    """Ensures all required scratch arrays fit the current chunk (grows monotonically, trims
    disabled optional feature buffers outside capture)."""
    self.trim(
      need_reflect=need_reflect,
      need_layers=need_layers,
      need_budget=need_budget,
      need_direct=need_direct,
      need_indirect=need_indirect,
      need_shadow_aov=need_shadow_aov,
      need_center=need_center,
      need_svgf=need_svgf,
      need_linking=need_linking,
      need_soft=need_soft,
    )
    dev = self.device
    capturing = device_caps(dev).capturing()

    def resize(need: int, current: int) -> bool:
      return need > current or (not capturing and need < (current if planned else current // 2))

    if resize(p_batch, self.p_batch):
      self.p_batch = p_batch
      self.primary_vis = _alloc_vis(p_batch, dev)
      self.accum_hdr = wp.zeros(p_batch, dtype=wp.vec3, device=dev)
      self.has_direct = False
      self.has_indirect = False
      self.has_svgf = False
    if resize(pix_1x, self.pix_1x):
      self.pix_1x = pix_1x
      self.has_center = False
      self.has_primary_scale = False
      self.has_shadow_aov = False
      self.has_soft = False

    want_sh = max(p_batch * shadow_mult, 1 if planned else 4096)
    if resize(want_sh, self.sh_cap):
      self.sh_cap = want_sh
      self.shadow_batch = self._make_shadow_batch(want_sh)

    if need_direct and not self.has_direct:
      self.accum_direct = wp.zeros(self.p_batch, dtype=wp.vec3, device=dev)
      self.has_direct = True
    if need_indirect and not self.has_indirect:
      self.accum_indirect = wp.zeros(self.p_batch, dtype=wp.vec3, device=dev)
      self.has_indirect = True
    if (need_direct or need_indirect) and not self.has_primary_scale:
      self.primary_scale = wp.zeros(self.pix_1x, dtype=wp.float32, device=dev)
      self.has_primary_scale = True
    if need_shadow_aov and not self.has_shadow_aov:
      self.shadow_aov = wp.zeros(self.pix_1x, dtype=wp.float32, device=dev)
      self.has_shadow_aov = True
    if need_center and not self.has_center:
      self.center_vis = _alloc_vis(self.pix_1x, dev)
      self.has_center = True
    if need_svgf and not self.has_svgf:
      self.svgf_refl_dist_slot = wp.zeros(self.p_batch, dtype=wp.float32, device=dev)
      self.has_svgf = True

    floor = 1 if planned else 1024
    want_rq = max(p_batch * max(refl_mult, 1), floor)
    if need_reflect and resize(want_rq, self.rq_cap):
      self.rq_cap = want_rq
      self.reflect_queue = _alloc_reflect_queue(want_rq, dev)
      self.reflect_cb = _alloc_closest_batch(want_rq, dev, count=self.reflect_queue.count)
    want_lq = max(p_batch, floor)
    if need_layers and resize(want_lq, self.lq_cap):
      self.lq_cap = want_lq
      self.layer_queue_a = _alloc_layer_queue(want_lq, dev)
      self.layer_cb_a = _alloc_closest_batch(want_lq, dev, count=self.layer_queue_a.count)
      self.layer_queue_b = _alloc_layer_queue(want_lq, dev)
      self.layer_cb_b = _alloc_closest_batch(want_lq, dev, count=self.layer_queue_b.count)
    want_bq = max(p_batch, floor)
    if need_budget and resize(want_bq, self.bq_cap):
      self.bq_cap = want_bq
      self.budget_queue = _alloc_budget_queue(want_bq, dev)
      self.budget_vis = wp.zeros(2 * want_bq, dtype=wp.vec3, device=dev)
    want_link = max(self.sh_cap, 1 if planned else 4096)
    if need_linking and resize(want_link, self.link_cap):
      self.link_cap = want_link
      self.shadow_light_idx = wp.zeros(want_link, dtype=wp.int32, device=dev)
      self.linked_st = _alloc_linked_shadow_state(want_link, dev)
      self.linked_cb = _alloc_closest_batch(want_link, dev)
    if need_soft:
      if not self.has_soft:
        self.soft_accum = wp.zeros(self.pix_1x, dtype=wp.vec3, device=dev)
        self.soft_unsh = wp.zeros(self.pix_1x, dtype=wp.vec3, device=dev)
        self.soft_pen_acc = wp.zeros(self.pix_1x, dtype=wp.vec2, device=dev)
        self.soft_state_bits = wp.zeros(self.pix_1x, dtype=wp.uint32, device=dev)
        self.soft_geom = wp.zeros(self.pix_1x, dtype=wp.uint32, device=dev)
        self.soft_pix_info = wp.zeros(self.pix_1x, dtype=wp.vec4, device=dev)
        self.has_soft = True
      want_soft_sh = max(self.sh_cap, 1 if planned else 4096)
      if resize(want_soft_sh, self.soft_sh_cap):
        self.soft_sh_cap = want_soft_sh
        self.soft_pen_param = wp.zeros(want_soft_sh, dtype=wp.vec4, device=dev)
        self.soft_pix_dst = wp.zeros(want_soft_sh, dtype=wp.int32, device=dev)
      want_frame = max(soft_frame_npix, 1)
      if resize(want_frame, self.soft_frame_cap):
        self.soft_frame_cap = want_frame
        self.soft_buf = wp.zeros(want_frame, dtype=wp.uint32, device=dev)
        self.unsh_buf = wp.zeros(want_frame, dtype=wp.uint32, device=dev)
        self.soft_meta = wp.zeros(want_frame, dtype=wp.uint32, device=dev)

    # Refresh accumulator aliases inside `shadow_batch`.
    self.shadow_batch.accum_hdr = self.accum_hdr
    self.shadow_batch.accum_direct = self.accum_direct
    self.shadow_batch.accum_indirect = self.accum_indirect
    self.shadow_batch.budget_vis = self.budget_vis
    self.shadow_batch.shadow_aov = self.shadow_aov
    self.shadow_batch.primary_scale = self.primary_scale
    self.shadow_batch.soft_pen_param = self.soft_pen_param
    self.shadow_batch.soft_pix_dst = self.soft_pix_dst
    self.shadow_batch.soft_accum = self.soft_accum
    self.shadow_batch.soft_unsh = self.soft_unsh
    self.shadow_batch.soft_pen_acc = self.soft_pen_acc
    self.shadow_batch.soft_state_bits = self.soft_state_bits
    self.shadow_batch.soft_geom = self.soft_geom
    self.shadow_batch.soft_pix_info = self.soft_pix_info

  def bind_ordered(
    self, *, shadow_producers: int, reflect: bool, budget: bool, roots: int, windows: bool
  ) -> None:
    """Bind per-call software emission chains before launching or recording any stage."""
    for queue, heads, enabled in (
      (self.shadow_batch, shadow_producers, shadow_producers > 0),
      (self.reflect_queue, roots, reflect),
      (self.budget_queue, roots, budget),
    ):
      queue.ordered = int(enabled)
      rows = queue.capacity if enabled else 0
      heads = heads if enabled else 0
      if queue.first is None or queue.first.shape[0] != heads:
        queue.first = wp.empty(heads, dtype=wp.int32, device=self.device)
        queue.last = wp.empty(heads, dtype=wp.int32, device=self.device)
      if queue.next is None or queue.next.shape[0] != rows:
        queue.next = wp.empty(rows, dtype=wp.int32, device=self.device)
    sq = self.shadow_batch
    events = shadow_producers if windows else 0
    if sq.event is None or sq.event.shape[0] != events:
      sq.event = wp.empty(events, dtype=ShadowEvent, device=self.device)
      sq.event_budget = wp.empty(events, dtype=wp.int32, device=self.device)
      sq.emitted = wp.empty(events, dtype=wp.int64, device=self.device)
      sq.prefix = wp.empty(events, dtype=wp.int64, device=self.device)
      sq.cursor = wp.empty(events, dtype=wp.int64, device=self.device)

  def vram_bytes(self) -> int:
    """Total allocated scratch memory in bytes (deduplicating aliased arrays)."""
    seen: dict[int, int] = {}

    def _add(val: object) -> None:
      if isinstance(val, wp.array) and val.ptr:
        ptr = int(val.ptr)
        seen[ptr] = max(seen.get(ptr, 0), int(val.capacity))

    for obj in (
      self.primary_vis,
      self.center_vis,
      self.shadow_batch,
      self.reflect_queue,
      self.reflect_cb,
      self.reflect_cb.vis,
      self.layer_queue_a,
      self.layer_cb_a,
      self.layer_cb_a.vis,
      self.layer_queue_b,
      self.layer_cb_b,
      self.layer_cb_b.vis,
      self.budget_queue,
      self.linked_st,
      self.linked_cb,
      self.linked_cb.vis,
    ):
      cls = getattr(obj, "_cls", None)
      for name in getattr(cls, "vars", ()):
        _add(getattr(obj, name))
    for arr in (
      self.accum_hdr,
      self.accum_direct,
      self.accum_indirect,
      self.svgf_refl_dist_slot,
      self.primary_scale,
      self.shadow_aov,
      self.budget_vis,
      self.shadow_light_idx,
      self.soft_buf,
      self.unsh_buf,
      self.soft_meta,
    ):
      _add(arr)
    return sum(seen.values())


class ThinTracer(Protocol):
  """Stage 1 / Stage 3 ray tracing interface (OptiX hardware or CPU software stub)."""

  def trace_primary(
    self,
    ctx: FrameContext,
    frame: Frame,
    geo: WavefrontGeo,
    cams: Cameras,
    chunk: WavefrontChunk,
    vis: VisBuffer,
    spp: int,
  ) -> None:
    """Traces Stage 1 primary visibility rays for `chunk` at `spp` into `vis`."""

  def trace_closest_batch(
    self,
    ctx: FrameContext,
    frame: Frame,
    geo: WavefrontGeo,
    cams: Cameras,
    chunk: WavefrontChunk,
    cb: ClosestBatch,
    *,
    max_count: int | None = None,
  ) -> None:
    """Traces a Stage 3B/3C/GI/Area closest-hit ray batch `cb` into `cb.vis`."""

  def trace_shadow_batch(
    self,
    ctx: FrameContext,
    frame: Frame,
    geo: WavefrontGeo,
    cams: Cameras,
    chunk: WavefrontChunk,
    sq: ShadowBatch,
    *,
    max_count: int | None = None,
    direct: bool = False,
  ) -> None:
    """Traces Stage 3A/GI/Grid/Area shadow rays in `sq` and scatters visibility."""

  def close(self) -> None:
    """Releases tracer-owned pipelines and device buffers."""


# ---------------------------------------------------------------------------
# Wavefront GI Bake & Light-Grid Visibility Tracers (via `ThinTracer`)
# ---------------------------------------------------------------------------
# WavefrontRenderer Orchestrator (shared by OptiX GPU & Software CPU)
# ---------------------------------------------------------------------------


@final
class WavefrontRenderer:
  """World-chunked 3-stage thin-trace / wavefront renderer with O(1) scratch VRAM, lazy on-demand
  split Warp shading kernels, and zero OptiX/Warp recompiles across scenes, settings, outputs,
  `aa.spp`, and camera models."""

  def __init__(
    self,
    device: wp.Device,
    tracer: ThinTracer,
    scene: accel.OptixScene | None = None,
  ) -> None:
    """Initializes chunked scratch buffers (all shading kernels compile lazily on first use)."""
    self.device = device
    self.tracer = tracer
    self.scene = scene
    self._device_caps = device_caps(device)
    self._auto_vram_budget = self._device_caps.wavefront_vram_budget()
    self._l2_cache_bytes = self._device_caps.l2_cache_bytes
    self._sm_count = self._device_caps.sm_count
    self.scratch = WavefrontScratch(device)
    self.camera_available_bytes: int | None = None
    self.inline_available_bytes: int | None = None
    self.area_available_bytes: int | None = None
    self._partial_pixel: wp.array1d[PartialPixel] | None = None
    self._k_geometry_only: wp.Kernel | None = None
    self._k_primary_fast: wp.Kernel | None = None
    self._k_primary: wp.Kernel | None = None
    self._k_center_obs: wp.Kernel | None = None
    self._k_resolve: wp.Kernel | None = None
    self._k_reflect_fast: wp.Kernel | None = None
    self._k_reflect: wp.Kernel | None = None
    self._k_layer: wp.Kernel | None = None
    self._k_finalize_fast: wp.Kernel | None = None
    self._k_finalize: wp.Kernel | None = None
    self._k_motion: wp.Kernel | None = None
    self._k_link_init: wp.Kernel | None = None
    self._k_link_emit: wp.Kernel | None = None
    self._k_link_step: wp.Kernel | None = None
    self._queue_fault = SoftwareQueueFault(device) if isinstance(tracer, SoftwareThinTracer) else None
    self._sw_inline_fast = SoftwareInlineFastRenderer(device, fault=self._queue_fault) if self._queue_fault else None
    self._struct_cache: (
      tuple[
        Frame,
        tuple[tuple[int, int], int, int, int, int],
        tuple[WavefrontGeo, LayeredMaterials, Lights, Cameras, EnvironmentArrays, OutputArrays],
        Materials,
      ]
      | None
    ) = None
    self._caps_cache: tuple[tuple[int, int], _SceneCaps] | None = None
    self._static_caps_cache: tuple[tuple[int, int, frozenset[str], frozenset[str]], _StaticSceneCaps] | None = None
    self._gi_buf: _GiScratch | None = None
    self._sss_mask_buf: wp.array[wp.uint8, [int, int]] | None = None
    self.sss_mask: wp.array[wp.uint8, [int, int]] | None = None
    self._mat_sss_cache: (
      tuple[weakref.ref[object], np.ndarray, wp.array[wp.float32, [int]]] | None
    ) = None
    self._is_cpu: bool = self._device_caps.kind == "cpu"

  def _launch_1d(
    self,
    kernel: wp.Kernel,
    n: int,
    *,
    inputs: list[object],
    outputs: list[object],
  ) -> None:
    """Launches a 1D Wavefront kernel whose last input is `start_offset`: single launch on CUDA,
    banded across all CPU cores via `device.launch_bands` on CPU."""
    if n <= 0:
      return
    dev = self.device
    if not self._is_cpu or n < _WF_CPU_BAND:
      wp.launch(kernel, dim=n, inputs=[*inputs, 0], outputs=outputs, device=dev)
      return

    def band(a: int, b: int) -> None:
      wp.launch(kernel, dim=b - a, inputs=[*inputs, a], outputs=outputs, device=dev)

    launch_bands(
      kernel.module,
      device=dev,
      n=n,
      launch=band,
      min_band=_WF_CPU_BAND,
      per_core=_WF_CPU_BANDS_PER_CORE,
    )

  def _launch_compacted(
    self,
    kernel: wp.Kernel,
    count_arr: wp.array[wp.int32, [1]],
    capacity: int,
    max_dim: int,
    *,
    inputs_before_stride: list[object],
    inputs_after_stride: list[object] = (),  # type: ignore[assignment]
    outputs: list[object],
  ) -> None:
    """Launches a compacted grid-stride Stage 3 kernel (`stride`, ..., `start_offset`):
    - On CUDA: single fixed-shape `wp.launch` with zero host syncs (CUDA-graph-safe).
    - On CPU: reads active item count, skips empty queues, honors `_BATCH_LAUNCH_CAP` grid-stride,
      and fans active work across all CPU cores via `device.launch_bands`."""
    dev = self.device
    after = list(inputs_after_stride)
    if not self._is_cpu:
      launch_dim = min(max_dim, _BATCH_LAUNCH_CAP)
      if launch_dim <= 0:
        return
      wp.launch(
        kernel,
        dim=launch_dim,
        inputs=[*inputs_before_stride, launch_dim, *after, 0],
        outputs=outputs,
        device=dev,
      )
      return
    active = min(int(host_copy(count_arr)[0]), capacity)
    if active <= 0:
      return
    launch_dim = min(active, _BATCH_LAUNCH_CAP)
    if launch_dim < _WF_CPU_BAND:
      wp.launch(
        kernel,
        dim=launch_dim,
        inputs=[*inputs_before_stride, launch_dim, *after, 0],
        outputs=outputs,
        device=dev,
      )
      return

    def band(a: int, b: int) -> None:
      wp.launch(
        kernel,
        dim=b - a,
        inputs=[*inputs_before_stride, launch_dim, *after, a],
        outputs=outputs,
        device=dev,
      )

    launch_bands(
      kernel.module,
      device=dev,
      n=launch_dim,
      launch=band,
      min_band=_WF_CPU_BAND,
      per_core=_WF_CPU_BANDS_PER_CORE,
    )

  def _gi_scratch(self) -> _GiScratch:
    if self._gi_buf is None:
      self._gi_buf = _GiScratch(self.device)
    return self._gi_buf

  def _cached_caps(self, ctx: FrameContext) -> _SceneCaps:
    cached = self._caps_cache
    if cached is not None and cached[0] == ctx.generation:
      return cached[1]
    skey = (id(ctx.scene), ctx.scene.nlight, frozenset(ctx.per_world_fields), frozenset(ctx.scene.binding.slots(None)))
    scached = self._static_caps_cache
    if scached is not None and scached[0] == skey:
      static = scached[1]
    else:
      static = _static_scene_caps(ctx)
      self._static_caps_cache = (skey, static)
    caps = _derive_scene_caps(ctx, static)
    self._caps_cache = (ctx.generation, caps)
    return caps

  def _get_structs(
    self, ctx: FrameContext, frame: Frame
  ) -> tuple[WavefrontGeo, LayeredMaterials, Lights, Cameras, EnvironmentArrays, OutputArrays]:
    if self.scene is not None:
      handles = (self.scene.worlds.handle, self.scene.shared.handle)
    elif ctx.software.bvh is not None:
      handles = (int(ctx.software.bvh.deformables.parts.ptr or 0), 0)
    else:
      handles = (0, 0)
    tex_ptr = int(ctx.scene.texture_array.ptr or 0)
    tex_ver = int(getattr(ctx.scene, "texture_version", 0))
    key = (ctx.generation, handles[0], handles[1], tex_ptr, tex_ver)
    cached = self._struct_cache
    if cached is not None and cached[1] == key and frame.same(cached[0]):
      return cached[2]
    built = build_wavefront_structs(ctx, frame, self.scene)
    fast_mats = _materials_from_layered(built[1])
    self._struct_cache = (frame, key, built, fast_mats)
    return built

  def _fast_materials(self) -> Materials:
    assert self._struct_cache is not None
    return self._struct_cache[3]

  def _geometry_only_kernel(self) -> wp.Kernel:
    if self._k_geometry_only is None:
      self._k_geometry_only = wf_primary.make_shade_geometry_only()
    return self._k_geometry_only

  def _primary_fast_kernel(self) -> wp.Kernel:
    if self._k_primary_fast is None:
      self._k_primary_fast = wf_primary.make_shade_primary_fast()
    return self._k_primary_fast

  def _primary_kernel(self) -> wp.Kernel:
    if self._k_primary is None:
      self._k_primary = wf_primary.make_shade_primary()
    return self._k_primary

  def _center_obs_kernel(self) -> wp.Kernel:
    if self._k_center_obs is None:
      self._k_center_obs = wf_primary.make_shade_center_obs()
    return self._k_center_obs

  def _resolve_kernel(self) -> wp.Kernel:
    if self._k_resolve is None:
      self._k_resolve = wf_secondary.make_resolve_budget()
    return self._k_resolve

  def _reflect_fast_kernel(self) -> wp.Kernel:
    if self._k_reflect_fast is None:
      self._k_reflect_fast = wf_secondary.make_shade_reflection_fast()
    return self._k_reflect_fast

  def _reflect_kernel(self) -> wp.Kernel:
    if self._k_reflect is None:
      self._k_reflect = wf_secondary.make_shade_reflection()
    return self._k_reflect

  def _layer_kernel(self) -> wp.Kernel:
    if self._k_layer is None:
      self._k_layer = wf_secondary.make_shade_layer()
    return self._k_layer

  def _finalize_fast_kernel(self) -> wp.Kernel:
    if self._k_finalize_fast is None:
      self._k_finalize_fast = wf_finalize.make_finalize_chunk_fast()
    return self._k_finalize_fast

  def _finalize_kernel(self) -> wp.Kernel:
    if self._k_finalize is None:
      self._k_finalize = wf_finalize.make_finalize_chunk()
    return self._k_finalize

  def _motion_kernel(self) -> wp.Kernel:
    if self._k_motion is None:
      self._k_motion = wf_finalize.make_write_motion()
    return self._k_motion

  def _linked_shadow_kernels(self) -> tuple[wp.Kernel, wp.Kernel, wp.Kernel]:
    if self._k_link_init is None:
      self._k_link_init = wf_secondary.make_linked_shadow_init()
    if self._k_link_emit is None:
      self._k_link_emit = wf_secondary.make_linked_shadow_emit()
    if self._k_link_step is None:
      self._k_link_step = wf_secondary.make_linked_shadow_step()
    return self._k_link_init, self._k_link_emit, self._k_link_step

  def _trace_linked_shadow_batch(
    self,
    ctx: FrameContext,
    frame: Frame,
    geo: WavefrontGeo,
    cams: Cameras,
    lit: Lights,
    chunk: WavefrontChunk,
    sq: ShadowBatch,
    shadow_light_idx: wp.array1d[wp.int32],
    linked_st: wf_secondary.LinkedShadowState,
    linked_cb: ClosestBatch,
    *,
    max_count: int,
  ) -> None:
    """Traces 64-bit `shadowLink`-filtered shadows via up to 8 `ClosestBatch` walks (0 OptiX
    recompiles, zero `ThinLaunchParams` changes)."""
    k_init, k_emit, k_step = self._linked_shadow_kernels()
    dev = self.device
    stride = min(max_count, _BATCH_LAUNCH_CAP)
    wp.launch(k_init, dim=stride, inputs=[sq, stride], outputs=[linked_st, linked_cb], device=dev)
    max_steps = 8
    for step in range(max_steps):
      if step > 0:
        wp.launch(k_emit, dim=stride, inputs=[sq, linked_st, stride], outputs=[linked_cb], device=dev)
      self.tracer.trace_closest_batch(ctx, frame, geo, cams, chunk, linked_cb, max_count=max_count)
      wp.launch(
        k_step,
        dim=stride,
        inputs=[geo, lit, linked_cb, shadow_light_idx, stride, int(step + 1 == max_steps)],
        outputs=[linked_st, sq],
        device=dev,
      )

  def _trace_camera_shadows(  # noqa: PLR0913 (one existing trace backend call)
    self, ctx: FrameContext, frame: Frame, geo: WavefrontGeo, cams: Cameras, lit: Lights, chunk: WavefrontChunk,
    *, max_count: int, linking: bool, direct: bool = False,
  ) -> None:
    sc = self.scratch
    if linking and isinstance(self.tracer, OptixThinTracer):
      self.tracer.trace_shadow_batch(
        ctx, frame, geo, cams, chunk, sc.shadow_batch, max_count=max_count, direct=direct,
        lit=lit, shadow_light_idx=sc.shadow_light_idx, light_linking=True,
      )
    elif linking:
      self._trace_linked_shadow_batch(
        ctx, frame, geo, cams, lit, chunk, sc.shadow_batch, sc.shadow_light_idx, sc.linked_st, sc.linked_cb,
        max_count=max_count,
      )
    else:
      self.tracer.trace_shadow_batch(ctx, frame, geo, cams, chunk, sc.shadow_batch, max_count=max_count, direct=direct)

  def _consume_shadow_windows(  # noqa: PLR0913 (same inputs and logical extent as the first pass)
    self, ctx: FrameContext, frame: Frame, geo: WavefrontGeo, cams: Cameras, lit: Lights, chunk: WavefrontChunk,
    *, roots: int, producers: int, aov_producers: int, span: int, upper: int, linking: bool, reflections: bool = False,
  ) -> None:
    """Trace consecutive ordinal windows and append every result directly to its root's sum."""
    sc = self.scratch
    sq = sc.shadow_batch
    dev = self.device
    sq.phase = SHADOW_REPLAY
    self._launch_1d(
      wf_secondary.make_shadow_prefix(), roots if reflections else producers,
      inputs=[sc.reflect_queue, roots, chunk.spp * chunk.spp, int(reflections)], outputs=[sq],
    )
    k_clear = wf_secondary.make_clear_shadow_window()
    k_emit = wf_secondary.make_replay_shadows(reflections=reflections)
    k_reduce = wf_secondary.make_reduce_reflections() if reflections else wf_secondary.make_reduce_shadows()
    for base in range(0, upper, span):
      sq.window_first = wp.int64(base)
      sq.window_width = min(span, upper - base)
      wp.launch(k_clear, dim=producers, inputs=[sc.reflect_queue, int(reflections)], outputs=[sq], device=dev)
      self._launch_1d(
        k_emit, producers, inputs=[geo, lit, sc.reflect_queue, sc.budget_queue, chunk.shadow_light_idx], outputs=[sq],
      )
      self._trace_camera_shadows(ctx, frame, geo, cams, lit, chunk, max_count=roots * sq.window_width, linking=linking)
      if reflections:
        self._launch_1d(k_reduce, roots, inputs=[sc.reflect_queue, 0, 1], outputs=[sq])
      else:
        self._launch_1d(
          k_reduce, roots, inputs=[sc.budget_queue, roots, aov_producers, int(base + span >= upper)], outputs=[sq],
        )
    sq.phase = SHADOW_FULL


  def grid_tracer(
    self,
    ctx: FrameContext,
    frame: Frame,
    *,
    prepare: Callable[[], None] | None = None,
  ):
    """Returns a `GridTracer` closure executing light-grid visibility via `self.tracer`."""
    prepared: list[bool] = []
    dev = self.device

    def tracer(lit: Lights, g: flood.Pass, npair: int) -> None:
      if npair <= 0:
        return
      if not prepared:
        if prepare is not None:
          prepare()
        prepared.append(True)
      geo, _mats, _lit0, cams, _env, _out = build_wavefront_structs(ctx, frame, self.scene)
      chunk = _new_chunk(dev)
      chunk.spp = 1
      chunk.trace_flags = _wavefront_trace_flags(ctx, self.scene, centred=False, bake=True)
      gs = self._gi_scratch()
      batch_pairs = min(npair, 1 << 17)
      gs.ensure(batch_pairs, batch_pairs * 5)
      k_emit = wf_gi.make_grid_emit()
      k_fin = wf_gi.make_grid_finish()
      for first in range(0, npair, batch_pairs):
        cnt = min(batch_pairs, npair - first)
        wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[gs.sq.count], device=dev)
        wp.launch(k_emit, dim=cnt, inputs=[lit, g, first, cnt], outputs=[gs.sq], device=dev)
        self.tracer.trace_shadow_batch(ctx, frame, geo, cams, chunk, gs.sq, max_count=cnt * 5)
        wp.launch(k_fin, dim=cnt, inputs=[g, first, cnt, gs.sq], device=dev)

    return tracer

  def gi_tracer(
    self,
    ctx: FrameContext,
    frame: Frame,
    *,
    prepare_structures: Callable[[Frame, wp.array[wp.vec4, [int, int]]], None] | None = None,
  ) -> WavefrontGiRays:
    """Returns a `WavefrontGiRays` routing GI placement and probe bake through `self.tracer`."""
    return WavefrontGiRays(self, ctx, frame, prepare_structures=prepare_structures)

  def area_shadows(self, ctx: FrameContext, frame: Frame, launch: AreaLaunch) -> None:  # noqa: PLR0915
    """Executes the soft area-shadow pass (`shadows.area_rays`) in chunks via `self.tracer`."""
    total_units = ctx.nworld * launch.npix
    if total_units <= 0:
      return
    geo, mats, lit, cams, env, out = self._get_structs(ctx, frame)
    chunk = _new_chunk(self.device, ctx)
    chunk.spp = 1
    chunk.trace_flags = _wavefront_trace_flags(ctx, self.scene, centred=False)
    dev = self.device

    n_casters = max(1, self._cached_caps(ctx)[0])
    ordered = isinstance(self.tracer, SoftwareThinTracer)
    rays_per_item = max(launch.rays, 1) + max(ctx.effective.shadow_samples, 1)
    # Ties at the area selection threshold can qualify more lights than its nominal budget.
    max_items_per_pix = n_casters if ordered or launch.casters <= 0 else min(n_casters, launch.casters)
    batch_pix = max(1, min(total_units, (1 << 18) // max(1, max_items_per_pix * rays_per_item)))
    if ordered:
      plan = _area_scratch_plan(total_units, batch_pix, max_items_per_pix, rays_per_item, self.area_available_bytes)
      batch_pix = plan.roots
      item_cap = batch_pix * plan.item_width
      sh_cap = plan.capacities["area.shadow.ray0"]
      shadow_span = sh_cap // batch_pix
      split_items = plan.shadow_rounds > 1
      item_width = plan.item_width
    else:
      item_cap = max(batch_pix * max_items_per_pix, 1024)
      sh_cap = max(item_cap * rays_per_item, 4096)
      shadow_span = rays_per_item
      split_items = False
      item_width = max_items_per_pix
    item_windows = item_width < max_items_per_pix or split_items

    gs = self._gi_scratch()
    sq = gs.ensure_area(batch_pix, item_cap, sh_cap, ordered=ordered, item_windows=item_windows, shadow_windows=split_items)
    pq = gs.area_pq
    cb = gs.area_cb
    iq = gs.area_iq

    if self._queue_fault is not None:
      sq.fault = self._queue_fault.view(STAGE_AREA)
      pq.fault = sq.fault
    k_prim = wf_secondary.make_area_primary_emit()
    k_shade = wf_secondary.make_area_shade_emit()
    k_red = wf_secondary.make_area_reduce()
    k_item = wf_secondary.make_area_emit_items() if item_windows else None
    k_replay = wf_secondary.make_replay_area_shadows() if split_items else None
    k_clear = wf_secondary.make_clear_area_window() if split_items else None

    for first in range(0, total_units, batch_pix):
      sq.phase = SHADOW_FULL
      cnt = min(batch_pix, total_units - first)
      wp.launch(reset_layer_counters_kernel, dim=1, inputs=[], outputs=[pq.count, iq.count, sq.count], device=dev)
      wp.launch(
        k_prim,
        dim=cnt,
        inputs=[geo, lit, cams, out, chunk, first, cnt, launch.npix],
        outputs=[launch, pq, cb],
        device=dev,
      )
      self.tracer.trace_closest_batch(ctx, frame, geo, cams, chunk, cb, max_count=cnt)
      wp.launch(
        k_shade,
        dim=cnt,
        inputs=[geo, mats, lit, cams, env, cb],
        outputs=[launch, pq, iq, sq],
        device=dev,
      )
      if k_item is None:
        self.tracer.trace_shadow_batch(ctx, frame, geo, cams, chunk, sq, max_count=sh_cap)
        wp.launch(k_red, dim=cnt, inputs=[pq, iq, sq, 0, 1], outputs=[launch], device=dev)
        continue
      for item_first in range(0, max_items_per_pix, item_width):
        wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[iq.count], device=dev)
        wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[sq.count], device=dev)
        sq.phase = SHADOW_COUNT if split_items else SHADOW_FULL
        wp.launch(k_item, dim=cnt, inputs=[geo, lit, item_first, item_width, launch.rays],
                  outputs=[pq, iq, sq], device=dev)
        if split_items:
          assert k_replay is not None and k_clear is not None
          sq.phase = SHADOW_REPLAY
          for base in range(0, rays_per_item, shadow_span):
            sq.window_first = wp.int64(base)
            sq.window_width = min(shadow_span, rays_per_item - base)
            wp.launch(k_clear, dim=item_cap, inputs=[iq], outputs=[sq], device=dev)
            wp.launch(k_replay, dim=item_cap, inputs=[iq], outputs=[sq], device=dev)
            self.tracer.trace_shadow_batch(ctx, frame, geo, cams, chunk, sq, max_count=cnt * sq.window_width)
            wp.launch(k_red, dim=cnt, inputs=[pq, iq, sq, item_first, int(base + shadow_span >= rays_per_item)],
                      outputs=[launch], device=dev)
        else:
          self.tracer.trace_shadow_batch(ctx, frame, geo, cams, chunk, sq, max_count=sh_cap)
          wp.launch(k_red, dim=cnt, inputs=[pq, iq, sq, item_first, 1], outputs=[launch], device=dev)

  def render(  # noqa: C901, PLR0915 (chunked multi-stage Wavefront orchestrator)
    self, ctx: FrameContext, frame: Frame, seed: wp.array[wp.int32, [1]]
  ) -> None:
    """Renders one frame in bounded world/pixel Wavefront chunks (zero D2H syncs on GPU)."""
    self.sss_mask = None
    geo, mats, lit, cams, env, out = self._get_structs(ctx, frame)
    caps = self._cached_caps(ctx)
    out_bits = out.bits
    eff = ctx.effective
    capturing = self._device_caps.capturing()
    if not capturing and not eff.gi and self._gi_buf is not None:
      self._gi_buf = None
    if self._sw_inline_fast is not None and can_use_sw_inline_fast(ctx, caps, out_bits):
      if not capturing and self.scratch.p_batch > 0:
        self.scratch.release()
      self._sw_inline_fast.available_bytes = self.inline_available_bytes
      self._sw_inline_fast.render(
        ctx,
        frame,
        mats,
        lit,
        cams,
        env,
        out,
        has_reflective=caps.has_reflective,
        has_soft_casters=caps.has_soft_casters,
        seed=seed,
        wf_geo=geo,
      )
      return
    geometry_only = not eff.any_rgb
    spp = ctx.settings.aa.spp if eff.any_rgb else 1
    spp2 = spp * spp

    n_casters = caps.n_casters
    has_reflective = caps.has_reflective
    max_rays_per_caster = caps.max_rays_per_caster

    # 2-module zero-NVRTC-recompile OptiX inline fast path:
    # - "fast": lean 1-SPP core (`raywarp_optix_thin_fast`, 4.0 B/px DRAM, never loads `rich`)
    # - "rich": lazy companion (`raywarp_optix_thin_fast_rich`) for reflections, glass, multi-SPP,
    #           distortion/fisheye, extra AOVs, and 1-SPP TAA/motion.
    if isinstance(self.tracer, OptixThinTracer):
      tier = inline_fast_tier(
        ctx,
        out_bits=out_bits,
        has_reflective=has_reflective,
        max_rays_per_caster=max_rays_per_caster,
        has_optix_tracer=True,
      )
      if tier == "fast":
        if not capturing and self.scratch.p_batch > 0:
          self.scratch.release()
        trace_flags = _wavefront_trace_flags(ctx, self.scene, centred=False)
        self.tracer.render_inline_fast(
          ctx,
          geo,
          mats,
          lit,
          cams,
          env,
          out,
          trace_flags,
          textured=eff.any_rgb and (eff.textures or eff.vertex_colors),
          coated=eff.any_rgb and (eff.clearcoat or eff.coat_layer),
          has_flex=ctx.scene.deformables.count > 0,
          alpha_blend=eff.transparency,
        )
        return
      if tier == "rich":
        if not capturing and self.scratch.p_batch > 0:
          self.scratch.release()
        centred_first = spp > 1 and bool(out_bits & (_SHADING_AOV_BITS | OUT_FIRST | OUT_DEPTH | OUT_SEG))
        trace_flags = _wavefront_trace_flags(ctx, self.scene, centred=centred_first)
        has_primary_glass = eff.any_rgb and (
          eff.transparency or eff.transmissive or eff.refraction or eff.glass_shapes
        )
        has_glass = has_primary_glass or (eff.any_rgb and eff.shadows and (eff.translucent_shadows or eff.tinted_shadows))
        has_light_grid = eff.any_rgb and not eff.unlit and eff.culling and ctx.light_grid is not None
        has_light_bvh = eff.any_rgb and not eff.unlit and ctx.light_bvh is not None
        has_light_cap = (
          eff.any_rgb
          and not eff.unlit
          and eff.light_cap > 0
          and (has_light_grid or has_light_bvh or ctx.scene.nlight > eff.light_cap)
        )
        has_hit_light_cap = (
          eff.any_rgb
          and not eff.unlit
          and eff.hit_light_cap > 0
          and eff.glossy > 0
          and has_reflective
          and (has_light_grid or has_light_bvh or ctx.scene.nlight > eff.hit_light_cap)
        )
        has_soft_filter = (
          ctx.settings.soft_shadow_filter()
          and eff.any_rgb
          and not eff.unlit
          and eff.shadows
          and caps.has_soft_casters
          and spp == 1
        )
        has_shadow_compact = (
          ctx.settings.shadow_temporal_compaction()
          and eff.any_rgb
          and not eff.unlit
          and eff.shadows
          and spp == 1
          and ctx.history is not None
        )
        has_soft_shadows = (
          (not has_soft_filter)
          and eff.any_rgb
          and not eff.unlit
          and eff.shadows
          and caps.has_soft_casters
          and (eff.shadow_samples > 1 or max_rays_per_caster > 1)
        )
        has_ray_rs = ctx.settings.sensor.ray_rolling_shutter and ctx.settings.sensor.rolling_shutter > 0.0
        self.tracer.render_inline_rich(
          ctx,
          geo,
          mats,
          lit,
          cams,
          env,
          out,
          trace_flags,
          textured=eff.any_rgb and (eff.textures or eff.vertex_colors),
          coated=eff.any_rgb and not eff.unlit and (eff.clearcoat or eff.coat_layer),
          spp=spp,
          reflections=eff.any_rgb and not eff.unlit and eff.glossy > 0 and has_reflective,
          glass=has_glass,
          has_primary_glass=has_primary_glass,
          has_reflective_translucent=caps.has_reflective_translucent,
          area_lights=eff.any_rgb and not eff.unlit and eff.area_lights,
          cam_model=_rich_cam_model_id(ctx),
          centred_first=centred_first,
          has_flex=ctx.scene.deformables.count > 0,
          light_grid=has_light_grid,
          light_cap=has_light_cap,
          hit_light_cap=has_hit_light_cap,
          light_panels=eff.any_rgb and not eff.unlit and eff.light_panels,
          light_linking=eff.any_rgb and not eff.unlit and (eff.light_linking or ctx.tables.linking_active),
          light_bvh=has_light_bvh,
          ies=eff.any_rgb and not eff.unlit and eff.ies,
          aniso=eff.any_rgb and eff.textures and eff.anisotropy > 1,
          soft_shadows=has_soft_shadows,
          soft_filter=has_soft_filter,
          shadow_compact=has_shadow_compact,
          rolling_shutter=has_ray_rs,
          svgf=eff.any_rgb and not eff.unlit and ctx.settings.svgf_enabled() and ctx.history is not None,
          frame=frame,
          seed=seed,
        )
        return
      self.tracer.trim()

    centred = spp > 1 and bool(out_bits & _SHADING_AOV_BITS)
    need_motion = ctx.history is not None
    need_svgf = eff.any_rgb and ctx.settings.svgf_enabled() and ctx.history is not None
    need_sss = eff.any_rgb and ctx.settings.post.sss_strength > 0.0
    need_obs = bool(
      (out.table.wants & (camera.WANT_DEPTH | camera.WANT_SEG))
      or (out_bits & OUT_FIRST)
      or need_motion
      or need_sss
    )
    need_center = spp > 1 and not centred and need_obs
    need_direct = eff.any_rgb and (bool(out_bits & OUT_DIRECT) or need_svgf)
    need_indirect = eff.any_rgb and (bool(out_bits & OUT_INDIRECT) or need_svgf)
    need_shadow_aov = eff.any_rgb and bool(out_bits & OUT_SHADOW)
    need_shadows = (
      eff.any_rgb
      and not eff.unlit
      and eff.shadows
      and (n_casters > 0 or (need_shadow_aov and ctx.scene.nlight > 0))
    )
    need_linking = eff.any_rgb and ctx.tables.linking_active
    has_rem_queue = (eff.light_cap > 0 and ctx.scene.nlight > eff.light_cap) or (
      ctx.light_grid is not None and ctx.light_grid.far.shape[0] > 0
    )
    software = isinstance(self.tracer, SoftwareThinTracer)
    need_reflect = has_reflective
    need_layers = eff.any_rgb and eff.transparency and ctx.params.max_layers > 1
    # A layer can use the budgeted loop even when the primary uses the lean loop. The device's
    # top-K storage can be narrower than an upper bound supplied by the settings.
    layer_budget = min(int(geo.rt.budget), wf_common._BUDGET_CAP) if software and need_layers else eff.budget
    need_budget = need_shadows and ((layer_budget > 0 and n_casters > layer_budget) or has_rem_queue)
    use_soft_filter = (
      ctx.settings.soft_shadow_filter()
      and eff.any_rgb
      and not eff.unlit
      and need_shadows
      and caps.has_soft_casters
      and spp == 1
      and cams.nrender > 0
    )
    sf_samples = ctx.settings.shadows.samples if use_soft_filter else 0
    direct_shadow = (
      need_shadows
      and n_casters <= 1
      and max_rays_per_caster <= 1
      and not need_shadow_aov
      and not need_budget
      and not need_linking
      and not use_soft_filter
    )

    n_layer_iters = (2 * ctx.params.max_layers if eff.refraction else ctx.params.max_layers) if need_layers else 0
    layers_max = 1 + n_layer_iters
    if software and need_layers:
      runtime_layers = layer_count(int(env.params.rt.flags), int(env.params.max_layers), int(mats.bits), int(geo.bits2))
      layers_max = max(layers_max, runtime_layers)
    elif not software:
      layers_max = max(ctx.params.max_layers, 1) if need_layers else 1
    refl_mult = (2 if eff.clearcoat else 1) * layers_max if need_reflect else 1
    need_refl_shadows = eff.reflection_shadows != 0 and need_shadows and caps.n_dir_casters > 0
    primary_ordered = software and need_shadows and not direct_shadow
    reflection_ordered = software and need_reflect and refl_mult > 1

    # Exact upper bound on shadow rays per sample so ShadowBatch never silently drops rays.
    samples_per_caster = max(max_rays_per_caster, min(sf_samples, 2)) if software else max_rays_per_caster
    if direct_shadow or not need_shadows:
      shadow_mult = 1
    else:
      if eff.budget > 0:
        eff_casters = min(n_casters, eff.budget + 1)
      elif not software and eff.light_cap > 0 and (eff.culling or ctx.light_bvh is not None):
        eff_casters = min(n_casters, eff.light_cap)
      else:
        eff_casters = max(n_casters, 1)
      shadow_mult = max(1, (eff_casters + int(need_shadow_aov)) * samples_per_caster)
    primary_shadow_mult = shadow_mult
    layer_shadow_mult = max(1, primary_shadow_mult - (samples_per_caster if need_shadow_aov else 0))
    refl_shadow_mult = refl_mult * caps.n_dir_casters * max_rays_per_caster
    refl_shadow_ordered = software and need_refl_shadows and refl_shadow_mult > 1
    reflection_ordered = reflection_ordered or refl_shadow_ordered
    if need_refl_shadows:
      shadow_mult = max(shadow_mult, refl_shadow_mult)

    # Auto-size chunk pixels to L2-resident & VRAM-scaled budget (explicit overrides win).
    if geometry_only:
      bytes_per_sample = 16
    else:
      bytes_per_sample = (
        28
        + 40 * shadow_mult
        + (120 * refl_mult if need_reflect else 0)
        + (400 if need_layers else 0)
        + (112 if need_budget else 0)
        + (12 if need_direct else 0)
        + (12 if need_indirect else 0)
        + (4 * shadow_mult + 8 * max(2, refl_mult) if primary_ordered or refl_shadow_ordered else 0)
        + (4 * refl_mult + 8 if reflection_ordered else 0)
        + (12 if software and need_budget else 0)
      )
    samples_per_world = ctx.nray * spp2
    total_frame_samples = max(ctx.nunit * samples_per_world, spp2)
    cfg_chunk = tuning.current().wavefront_chunk_pixels
    if cfg_chunk == _DEFAULT_CHUNK_TARGET:
      auto_cap = self._device_caps.wavefront_chunk_pixels(
        bytes_per_sample=bytes_per_sample,
        spp2=spp2,
        samples_per_world=samples_per_world,
      )
      target = max(spp2, min(total_frame_samples, auto_cap))
    else:
      target = max(cfg_chunk, spp2)

    split = 0
    if software:
      tables = _camera_scratch_tables(
        direct=need_direct, indirect=need_indirect, center=need_center, shadow_aov=need_shadow_aov,
        svgf=need_svgf, reflect=need_reflect, layer_queue=need_layers, budget=need_budget,
        linked=need_linking, soft=use_soft_filter, ordered_shadows=primary_ordered or refl_shadow_ordered,
        ordered_reflections=reflection_ordered,
      )

      def plan_camera(columns: tuple[ScratchTable, ...]) -> ScratchPlan:
        return plan_legacy_scratch(
          ScratchLayout(
            "software wavefront", "camera", total_frame_samples, target, columns,
            samples_per_pixel=spp2, pixels_per_world=ctx.nray,
            reflections_per_root=refl_mult if need_reflect else 0,
            budgets_per_root=int(need_budget),
            producers_per_root=max(int(primary_ordered), refl_mult if refl_shadow_ordered else 0),
            center_producer=primary_ordered and need_shadow_aov,
            shadows_per_root=shadow_mult if need_shadows else 0,
          ),
          lane_cap=DEFAULT_LEGACY_LANES, arena_bytes=DEFAULT_LEGACY_ARENA_BYTES,
          available_bytes=self.camera_available_bytes,
        )

      plan = plan_camera(tables)
      if plan.roots < spp2:
        plan = plan_camera((*tables, ScratchTable("partial_pixel", "fixed", ctypes.sizeof(PartialPixel.ctype))))
        split = plan.roots
        if self._partial_pixel is None:
          self._partial_pixel = wp.empty(1, dtype=PartialPixel, device=self.device)
      else:
        self._partial_pixel = None
      target = plan.roots
      shadow_mult = min(shadow_mult, plan.shadow_width * plan.windows_per_launch)

    if samples_per_world <= target:
      max_chunk_worlds = max(1, min(ctx.nunit, target // max(samples_per_world, 1)))
      max_chunk_nray = ctx.nray
    else:
      max_chunk_worlds = 1
      max_chunk_nray = max(1, target // spp2)

    p_batch = split or max_chunk_worlds * max_chunk_nray * spp2
    pix_1x = max_chunk_worlds * max_chunk_nray

    self.scratch.ensure(
      p_batch=p_batch,
      pix_1x=pix_1x,
      need_reflect=need_reflect,
      need_layers=need_layers,
      need_budget=need_budget,
      need_direct=need_direct,
      need_indirect=need_indirect,
      need_shadow_aov=need_shadow_aov,
      need_center=need_center,
      need_svgf=need_svgf,
      need_linking=need_linking,
      need_soft=use_soft_filter,
      soft_frame_npix=max_chunk_worlds * ctx.nray if use_soft_filter else 0,
      shadow_mult=shadow_mult,
      refl_mult=refl_mult,
      planned=software,
    )

    primary_windowed = primary_ordered and primary_shadow_mult > shadow_mult
    layer_windowed = primary_ordered and layer_shadow_mult > shadow_mult
    reflection_windowed = refl_shadow_ordered and refl_shadow_mult > shadow_mult
    if software:
      self.scratch.bind_ordered(
        shadow_producers=max(
          p_batch + (pix_1x if need_shadow_aov else 0) if primary_ordered else 0,
          p_batch * refl_mult if refl_shadow_ordered else 0,
        ),
        reflect=reflection_ordered,
        budget=primary_ordered and need_budget,
        roots=p_batch,
        windows=primary_windowed or layer_windowed or reflection_windowed,
      )
      self.scratch.budget_queue.capacity = self.scratch.bq_cap if need_budget else 0

    trace_flags = _wavefront_trace_flags(ctx, self.scene, centred=centred)
    cam_model = _camera_model_id(ctx.camera_model)
    need_compacted_queues = (need_shadows and not direct_shadow) or need_reflect or need_layers or need_budget
    use_budget_primary = int(need_shadows and eff.budget > 0 and n_casters > eff.budget)
    use_fast_primary = (
      eff.any_rgb
      and not eff.unlit
      and not use_budget_primary
      and not need_layers
      and not need_shadow_aov
      and ctx.light_grid is None
      and ctx.light_bvh is None
      and not need_linking
      and not eff.light_linking
      and not eff.textured_lights
      and not (eff.light_cap > 0 and ctx.scene.nlight > eff.light_cap)
      and ctx.scene.deformables.count == 0
      and not eff.ies
      and not eff.area_lights
      and not eff.diffuse_roughness
      and not eff.diffuse_roughness_map
      and not eff.specular_weight
      and not eff.light_panels
      and not eff.visible_lights
      and not eff.unlit_emission
      and not eff.flex_materials
      and not eff.transparency
      and not eff.transmissive
      and not eff.refraction
      and not eff.glass_shapes
      and not eff.specular_anisotropy
      and not eff.fuzz
      and not eff.coat_normal
      and not eff.coat_normal_map
      and not eff.layered_maps
      and not eff.world_optics
      and ctx.tables.surface_ext is None
      and not need_svgf
      and not use_soft_filter
      and ctx.settings.reflections.mode != "vndf"
    )
    fused_display = (
      eff.any_rgb
      and not use_budget_primary
      and spp == 1
      and not need_shadows
      and not use_soft_filter
      and not need_reflect
      and not need_layers
      and not eff.transparency
      and not eff.fog
      and not (need_direct or need_indirect or need_shadow_aov or need_svgf)
    )
    fog_falloff = float(ctx.settings.atmosphere.height_falloff)
    fog_base = float(ctx.settings.atmosphere.base_height)
    dev = self.device
    dev_str = str(wp.get_device(dev))
    if need_sss:
      if self._sss_mask_buf is None or self._sss_mask_buf.shape != (ctx.nworld, ctx.nray):
        self._sss_mask_buf = wp.zeros((ctx.nworld, ctx.nray), dtype=wp.uint8, device=dev)
      self.sss_mask = self._sss_mask_buf
      weights = np.ascontiguousarray(ctx.scene.derive_inputs.subsurface_weight, dtype=np.float32)
      if (
        self._mat_sss_cache is None
        or self._mat_sss_cache[0]() is not ctx.scene
        or self._mat_sss_cache[2].shape != weights.shape
      ):
        self._mat_sss_cache = (weakref.ref(ctx.scene), weights.copy(), wp.array(weights, dtype=wp.float32, device=dev))
      elif not np.array_equal(self._mat_sss_cache[1], weights):
        self._mat_sss_cache[2].assign(weights)
        self._mat_sss_cache = (self._mat_sss_cache[0], weights.copy(), self._mat_sss_cache[2])
      sss_mask_arr = self._sss_mask_buf
      mat_sss_arr = self._mat_sss_cache[2]
    else:
      self.sss_mask = None
      sss_mask_arr = _dummy_u8_2d(dev_str)
      mat_sss_arr = _dummy_f32_1d(dev_str)
    sc = self.scratch
    if geometry_only:
      k_primary = self._geometry_only_kernel()
      fast_mats = self._fast_materials()
    elif use_fast_primary:
      k_primary = self._primary_fast_kernel()
      fast_mats = self._fast_materials()
    else:
      k_primary = self._primary_kernel()
      fast_mats = None
    use_fast_reflect = (
      use_fast_primary
      and not eff.fog
      and not eff.light_panels
      and not (eff.hit_light_cap > 0 and ctx.scene.nlight > eff.hit_light_cap)
    )
    k_finalize = (
      None
      if (geometry_only or fused_display)
      else (self._finalize_fast_kernel() if not eff.fog else self._finalize_kernel())
    )
    k_resolve = self._resolve_kernel() if need_budget and not primary_ordered else None
    reset_ordered = wf_secondary.make_reset_ordered() if primary_ordered or reflection_ordered else None
    reduce_shadows = wf_secondary.make_reduce_shadows() if primary_ordered else None
    reduce_reflections = wf_secondary.make_reduce_reflections() if reflection_ordered else None
    k_layer = self._layer_kernel() if need_layers else None
    k_reflect = (
      (self._reflect_fast_kernel() if use_fast_reflect else self._reflect_kernel())
      if need_reflect
      else None
    )
    k_center_obs = self._center_obs_kernel() if need_center else None
    k_motion = self._motion_kernel() if need_motion else None

    for w0 in range(0, ctx.nunit, max_chunk_worlds):
      w_cnt = min(max_chunk_worlds, ctx.nunit - w0)
      for r0, r_cnt, sample_start, sample_count in _sample_chunks(ctx.nray, max_chunk_nray, spp2, split):
        chunk = _new_chunk(
          dev,
          ctx,
          refl_dist_slot=sc.svgf_refl_dist_slot,
          shadow_light_idx=sc.shadow_light_idx if need_linking else None,
        )
        chunk.world_offset = w0
        chunk.chunk_worlds = w_cnt
        chunk.ray_offset = r0
        chunk.chunk_nray = r_cnt
        chunk.chunk_nray_mul, chunk.chunk_nray_shift = magic_u32(r_cnt)
        chunk.nunit = ctx.nunit
        chunk.spp = spp
        chunk.spp_mul, chunk.spp_shift = magic_u32(spp)
        chunk.spp2_mul, chunk.spp2_shift = magic_u32(spp2)
        chunk.sample_start = sample_start
        chunk.sample_count = sample_count
        if sample_count > 0:
          chunk.partial = self._partial_pixel
        chunk.cam_model = cam_model
        chunk.trace_flags = trace_flags
        chunk.has_center_vis = int(need_center)
        chunk.use_budget = use_budget_primary
        chunk.direct_shadow = int(direct_shadow)
        chunk.fused_display = int(fused_display)
        chunk.fog_height_falloff = fog_falloff
        chunk.fog_base_height = fog_base
        chunk.soft_filter = sf_samples
        chunk.nray_world = ctx.nray
        if use_soft_filter:
          chunk.soft_buf = sc.soft_buf
          chunk.unsh_buf = sc.unsh_buf
          chunk.soft_meta = sc.soft_meta
        sc.shadow_batch.soft_filter = sf_samples
        sc.shadow_batch.track_lights = int(need_linking)

        n_samples = sample_count or w_cnt * r_cnt * spp2
        n_pix = w_cnt * r_cnt
        n_center_shadows = n_pix if need_shadow_aov and sample_start == 0 else 0
        n_primary_producers = n_samples + n_center_shadows
        if software:
          sc.shadow_batch.ordered = int(primary_ordered)
          sc.shadow_batch.phase = SHADOW_COUNT if primary_windowed else SHADOW_FULL
        if self._queue_fault is not None:
          fault = self._queue_fault.view(STAGE_PRIMARY, offset=r0, nray=r_cnt, spp2=spp2, sample_start=sample_start)
          sc.shadow_batch.fault = fault
          sc.reflect_queue.fault = fault
          sc.layer_queue_a.fault = fault

        # Reset compacted queue counters and optional AOV / budget accumulators only when needed.
        if need_compacted_queues:
          wp.launch(
            reset_queues_kernel,
            dim=1,
            inputs=[sc.shadow_batch.fault, int(w0 == 0 and r0 == 0 and sample_start == 0)],
            outputs=[
              sc.shadow_batch.count,
              sc.reflect_queue.count,
              sc.layer_queue_a.count,
              sc.layer_queue_b.count,
              sc.budget_queue.count,
            ],
            device=dev,
          )
        if reset_ordered is not None:
          wp.launch(
            reset_ordered, dim=n_primary_producers, inputs=[n_samples, n_primary_producers, 1],
            outputs=[sc.shadow_batch, sc.budget_queue, sc.reflect_queue], device=dev,
          )
        if need_budget and k_resolve is not None:
          wp.launch(zero_vec3_kernel, dim=2 * min(sc.bq_cap, n_samples), inputs=[], outputs=[sc.budget_vis], device=dev)
        if need_direct:
          wp.launch(zero_vec3_kernel, dim=n_samples, inputs=[], outputs=[sc.accum_direct], device=dev)
        if need_indirect:
          wp.launch(zero_vec3_kernel, dim=n_samples, inputs=[], outputs=[sc.accum_indirect], device=dev)
        if need_direct or need_indirect:
          wp.launch(zero_float_kernel, dim=n_pix, inputs=[], outputs=[sc.primary_scale], device=dev)
        if need_shadow_aov:
          wp.launch(zero_float_kernel, dim=n_pix, inputs=[], outputs=[sc.shadow_aov], device=dev)
        if use_soft_filter:
          wp.launch(
            zero_soft_chunk_kernel,
            dim=n_pix,
            inputs=[],
            outputs=[sc.soft_accum, sc.soft_unsh, sc.soft_pen_acc, sc.soft_state_bits, sc.soft_geom],
            device=dev,
          )

        # Stage 1: Primary visibility rays (+ optional 1x center ray for obs/motion).
        self.tracer.trace_primary(ctx, frame, geo, cams, chunk, sc.primary_vis, spp)
        if need_center and sample_start == 0:
          self.tracer.trace_primary(ctx, frame, geo, cams, chunk, sc.center_vis, 1)
          assert k_center_obs is not None
          self._launch_1d(
            k_center_obs,
            n_pix,
            inputs=[geo, mats, lit, cams, env, seed, chunk, sc.center_vis, mat_sss_arr],
            outputs=[out, sc.shadow_batch, sss_mask_arr],
          )

        # Stage 2: Primary shading & queue compaction (or ultra-lean geometry-only LiDAR pass).
        if geometry_only:
          assert fast_mats is not None
          self._launch_1d(
            k_primary,
            n_samples,
            inputs=[geo, fast_mats, cams, chunk, sc.primary_vis],
            outputs=[out],
          )
        elif use_fast_primary:
          self._launch_1d(
            k_primary,
            n_samples,
            inputs=[geo, mats, lit, cams, env, seed, chunk, sc.primary_vis, mat_sss_arr],
            outputs=[out, sc.shadow_batch, sc.reflect_queue, sc.reflect_cb, sss_mask_arr],
          )
        else:
          self._launch_1d(
            k_primary,
            n_samples,
            inputs=[geo, mats, lit, cams, env, seed, chunk, sc.primary_vis, mat_sss_arr],
            outputs=[
              out,
              sc.shadow_batch,
              sc.reflect_queue,
              sc.reflect_cb,
              sc.layer_queue_a,
              sc.layer_cb_a,
              sc.budget_queue,
              sss_mask_arr,
            ],
          )

        # Stage 3A: Primary shadow batch (gated on `need_shadows`) + shadow budget resolve.
        if primary_windowed:
          self._consume_shadow_windows(
            ctx, frame, geo, cams, lit, chunk, roots=n_samples, producers=n_primary_producers,
            aov_producers=n_center_shadows, span=shadow_mult, upper=primary_shadow_mult, linking=need_linking,
          )
        else:
          if need_shadows:
            sh_dim = n_samples if direct_shadow else n_samples * (primary_shadow_mult if software else shadow_mult)
            self._trace_camera_shadows(ctx, frame, geo, cams, lit, chunk, max_count=sh_dim,
                                       linking=need_linking, direct=direct_shadow)
          if reduce_shadows is not None:
            self._launch_1d(
              reduce_shadows, n_samples, inputs=[sc.budget_queue, n_samples, n_center_shadows, 1],
              outputs=[sc.shadow_batch],
            )
        if need_budget and k_resolve is not None:
          self._launch_compacted(
            k_resolve,
            sc.budget_queue.count,
            sc.budget_queue.capacity,
            min(sc.bq_cap, n_samples),
            inputs_before_stride=[sc.budget_queue],
            outputs=[sc.shadow_batch],
          )

        # Stage 3C: Iterative translucent layers (ping-pong A/B; skipped on opaque scenes).
        lq_in, cb_in = sc.layer_queue_a, sc.layer_cb_a
        lq_out, cb_out = sc.layer_queue_b, sc.layer_cb_b
        layer_dim = min(lq_in.capacity, n_samples)
        for _step in range(n_layer_iters):
          if software:
            sc.shadow_batch.phase = SHADOW_COUNT if layer_windowed else SHADOW_FULL
          if self._queue_fault is not None:
            fault = self._queue_fault.view(STAGE_LAYER, offset=r0, nray=r_cnt, spp2=spp2, sample_start=sample_start)
            sc.shadow_batch.fault = fault
            sc.reflect_queue.fault = fault
            lq_out.fault = fault
          assert k_layer is not None
          self.tracer.trace_closest_batch(ctx, frame, geo, cams, chunk, cb_in, max_count=layer_dim)
          wp.launch(
            reset_layer_counters_kernel,
            dim=1,
            inputs=[],
            outputs=[sc.shadow_batch.count, lq_out.count, sc.budget_queue.count],
            device=dev,
          )
          if primary_ordered:
            wp.launch(
              reset_ordered, dim=n_samples, inputs=[n_samples, n_samples, 0],
              outputs=[sc.shadow_batch, sc.budget_queue, sc.reflect_queue], device=dev,
            )
          if need_budget and k_resolve is not None:
            wp.launch(zero_vec3_kernel, dim=2 * min(sc.bq_cap, n_samples), inputs=[], outputs=[sc.budget_vis], device=dev)
          self._launch_compacted(
            k_layer,
            lq_in.count,
            lq_in.capacity,
            layer_dim,
            inputs_before_stride=[geo, mats, lit, cams, env, chunk, lq_in, cb_in],
            inputs_after_stride=[chunk.shadow_light_idx, int(_step == n_layer_iters - 1)],
            outputs=[out, sc.shadow_batch, sc.reflect_queue, sc.reflect_cb, lq_out, cb_out, sc.budget_queue],
          )
          if layer_windowed:
            self._consume_shadow_windows(
              ctx, frame, geo, cams, lit, chunk, roots=n_samples, producers=n_samples,
              aov_producers=0, span=shadow_mult, upper=layer_shadow_mult, linking=need_linking,
            )
          else:
            if need_shadows:
              layer_sh_dim = n_samples * (layer_shadow_mult if software else shadow_mult)
              self._trace_camera_shadows(ctx, frame, geo, cams, lit, chunk, max_count=layer_sh_dim, linking=need_linking)
            if reduce_shadows is not None:
              self._launch_1d(
                reduce_shadows, n_samples, inputs=[sc.budget_queue, n_samples, 0, 1], outputs=[sc.shadow_batch]
              )
          if need_budget and k_resolve is not None:
            self._launch_compacted(
              k_resolve,
              sc.budget_queue.count,
              sc.budget_queue.capacity,
              min(sc.bq_cap, n_samples),
              inputs_before_stride=[sc.budget_queue],
              outputs=[sc.shadow_batch],
            )
          lq_in, cb_in, lq_out, cb_out = lq_out, cb_out, lq_in, cb_in

        # Stage 3B: Batched glossy/clearcoat reflections (from primary + all translucent layers).
        if need_reflect and k_reflect is not None:
          if software:
            sc.shadow_batch.ordered = int(refl_shadow_ordered)
            sc.shadow_batch.phase = SHADOW_COUNT if reflection_windowed else SHADOW_FULL
          if self._queue_fault is not None:
            fault = self._queue_fault.view(STAGE_REFLECTION, offset=r0, nray=r_cnt, spp2=spp2, sample_start=sample_start)
            sc.shadow_batch.fault = fault
            sc.reflect_queue.fault = fault
          refl_dim = min(sc.reflect_queue.capacity, n_samples * refl_mult)
          self.tracer.trace_closest_batch(ctx, frame, geo, cams, chunk, sc.reflect_cb, max_count=refl_dim)
          if need_refl_shadows:
            wp.launch(reset_counter_kernel, dim=1, inputs=[], outputs=[sc.shadow_batch.count], device=dev)
          self._launch_compacted(
            k_reflect,
            sc.reflect_queue.count,
            sc.reflect_queue.capacity,
            refl_dim,
            inputs_before_stride=[geo, mats, lit, env, chunk, sc.reflect_queue, sc.reflect_cb],
            outputs=[sc.shadow_batch],
          )
          if reflection_windowed:
            assert reduce_reflections is not None
            self._launch_1d(reduce_reflections, n_samples, inputs=[sc.reflect_queue, 1, 0], outputs=[sc.shadow_batch])
            self._consume_shadow_windows(
              ctx, frame, geo, cams, lit, chunk, roots=n_samples, producers=refl_dim, aov_producers=0,
              span=shadow_mult, upper=refl_shadow_mult, linking=need_linking, reflections=True,
            )
          else:
            if need_refl_shadows:
              refl_sh_dim = refl_dim * caps.n_dir_casters * max_rays_per_caster
              self._trace_camera_shadows(ctx, frame, geo, cams, lit, chunk, max_count=refl_sh_dim, linking=need_linking)
            if reduce_reflections is not None:
              self._launch_1d(
                reduce_reflections, n_samples, inputs=[sc.reflect_queue, 1, int(refl_shadow_ordered)],
                outputs=[sc.shadow_batch],
              )

        # Stage 4: Finalize chunk (skipped when fused into `shade_primary*`).
        if k_finalize is not None:
          self._launch_1d(
            k_finalize,
            n_pix,
            inputs=[cams, env, chunk, sc.primary_vis, sc.shadow_batch],
            outputs=[out],
          )

        # Optional dedicated motion output pass when `outputs.motion` is requested.
        if k_motion is not None and ctx.history is not None and sample_start == 0:
          self._launch_1d(
            k_motion,
            n_pix,
            inputs=[geo, cams, chunk, sc.primary_vis, sc.center_vis, sc.shadow_batch],
            outputs=[out, ctx.history.struct],
          )

      if use_soft_filter:
        rich_post.launch_filter_soft_shadows(
          ctx,
          cams,
          out,
          sc.soft_buf,
          sc.unsh_buf,
          sc.soft_meta,
          sf_samples,
          dev,
          unit_offset=w0,
          nunit=w_cnt,
        )

  def queue_error(self) -> RuntimeError | None:
    """Read a completed software queue fault without waiting for the device."""
    return self._queue_fault.error() if self._queue_fault is not None else None

  def close(self) -> None:
    """Releases tracer pipelines, scratch VRAM, and drops references."""
    if self._sw_inline_fast is not None:
      self._sw_inline_fast.close()
    self.tracer.close()
    self.scratch.release()
    self.scene = None
    self._struct_cache = None
    self._caps_cache = None
    self._static_caps_cache = None
    self._gi_buf = None
    self._sss_mask_buf = None
    self.sss_mask = None
    self._mat_sss_cache = None


def active_kernels(  # noqa: C901, PLR0915  # matches WavefrontRenderer.render + GI predicates
  ctx: FrameContext,
  *,
  gi: bool,
  culling: bool,
  need_relight: bool,
) -> list[wp.Kernel]:
  """Returns all Wavefront Warp kernels active for `ctx`'s first frame (matching
  `WavefrontRenderer.render`, `area_shadows`, and
  `WavefrontGiRays` predicates) so `warmup.start` compiles them in parallel."""
  eff = ctx.effective
  out: list[wp.Kernel] = [
    *wp.get_module(wf_common.__name__).kernels.values(),
    _set_count_kernel,
  ]
  if ctx.features.traversal == "software" and can_use_sw_inline_fast(ctx):
    mode, use_tex, has_meshes = sw_fast_mode(ctx, has_reflective=_has_reflective(ctx))
    spp = max(ctx.settings.aa.spp, 1) if eff.any_rgb else 1
    out.extend(
      sw_fast_kernels_for_mode(
        mode,
        textures=use_tex,
        has_meshes=has_meshes,
        spp=spp,
        lean_shared=_is_lean_shared_core(ctx),
        ctx=ctx,
      )
    )
    if ctx.history is not None or ctx.features.history:
      out.append(rich_post.make_write_rich_motion())
    if ctx.settings.soft_shadow_filter() and ctx.settings.aa.spp == 1:
      out.append(rich_post.make_filter_soft_shadows())
    if culling:
      out.extend((wf_gi.make_grid_emit(), wf_gi.make_grid_finish()))
    if gi:
      out.extend(
        (
          wf_gi.make_survey_emit(),
          wf_gi.make_survey_finish(),
          wf_gi.make_free_emit(),
          wf_gi.make_free_step(),
          wf_gi.make_static_init(),
          wf_gi.make_static_finish(),
          wf_gi.make_walls_init(),
          wf_gi.make_walls_finish(),
          wf_gi.make_ao_init(),
          wf_gi.make_ao_finish(),
          wf_gi.make_probe_init(),
          wf_gi.make_probe_emit(),
          wf_gi.make_probe_shade_step(),
          wf_gi.make_probe_write_out(),
        )
      )
      if need_relight:
        out.extend(
          (
            wf_gi.make_relight_init(),
            wf_gi.make_relight_emit(),
            wf_gi.make_relight_shade_step(),
            wf_gi.make_relight_reduce(),
          )
        )
    return out
  geometry_only = not eff.any_rgb
  n_casters = _count_casters(ctx)
  has_reflective = _has_reflective(ctx)
  max_rays = _max_rays_per_caster(ctx)
  if ctx.features.traversal == "optix":
    tier = inline_fast_tier(
      ctx,
      out_bits=ctx.buffers.layout.bits,
      has_reflective=has_reflective,
      max_rays_per_caster=max_rays,
      has_optix_tracer=True,
    )
    if tier != "none":
      if tier == "rich":
        if ctx.settings.aa.spp > 1:
          out.append(rich_post.make_finalize_spp_accum())
        if ctx.history is not None or ctx.features.history:
          out.append(rich_post.make_write_rich_motion())
        if ctx.settings.sensor.ray_rolling_shutter and ctx.settings.sensor.rolling_shutter > 0.0:
          out.append(rich_post.make_precompute_rolling_shutter())
        if ctx.settings.soft_shadow_filter() and ctx.settings.aa.spp == 1:
          out.append(rich_post.make_filter_soft_shadows())
        if eff.any_rgb and eff.glossy > 0 and has_reflective and ctx.settings.aa.spp == 1:
          out.append(rich_post.make_zero_optix_refl_queue())
          if (
            eff.transparency
            or eff.transmissive
            or eff.refraction
            or eff.glass_shapes
            or eff.translucent_shadows
            or eff.tinted_shadows
          ):
            out.append(rich_post.make_resolve_glass_refl())
      if eff.any_rgb and ctx.settings.area_rays():
        out.extend(
          (
            wf_secondary.make_area_primary_emit(),
            wf_secondary.make_area_shade_emit(),
            wf_secondary.make_area_reduce(),
          )
        )
      if culling:
        out.extend((wf_gi.make_grid_emit(), wf_gi.make_grid_finish()))
      if gi:
        out.extend(
          (
            wf_gi.make_survey_emit(),
            wf_gi.make_survey_finish(),
            wf_gi.make_free_emit(),
            wf_gi.make_free_step(),
            wf_gi.make_static_init(),
            wf_gi.make_static_finish(),
            wf_gi.make_walls_init(),
            wf_gi.make_walls_finish(),
            wf_gi.make_ao_init(),
            wf_gi.make_ao_finish(),
            wf_gi.make_probe_init(),
            wf_gi.make_probe_emit(),
            wf_gi.make_probe_shade_step(),
            wf_gi.make_probe_write_out(),
          )
        )
        if need_relight:
          out.extend(
            (
              wf_gi.make_relight_init(),
              wf_gi.make_relight_emit(),
              wf_gi.make_relight_shade_step(),
              wf_gi.make_relight_reduce(),
            )
          )
      return out
  need_motion = ctx.history is not None or ctx.features.history
  need_svgf = eff.any_rgb and ctx.settings.svgf_enabled() and need_motion
  need_shadow_aov = eff.any_rgb and ctx.settings.outputs.shadow is not None
  need_shadows = (
    eff.any_rgb
    and not eff.unlit
    and eff.shadows
    and (n_casters > 0 or (need_shadow_aov and ctx.scene.nlight > 0))
  )
  gi_s = ctx.settings.gi
  need_linking = eff.any_rgb and ctx.tables.linking_active
  has_rem_queue = (
    (eff.light_cap > 0 and ctx.scene.nlight > eff.light_cap)
    or (ctx.light_grid is not None and ctx.light_grid.far.shape[0] > 0)
    or culling
  )
  need_budget = need_shadows and ((eff.budget > 0 and n_casters > eff.budget) or has_rem_queue)
  need_reflect = has_reflective
  need_layers = eff.any_rgb and eff.transparency and ctx.params.max_layers > 1
  use_budget_primary = need_shadows and eff.budget > 0 and n_casters > eff.budget
  use_fast_primary = (
    eff.any_rgb
    and not eff.unlit
    and not use_budget_primary
    and not need_layers
    and not need_shadow_aov
    and ctx.light_grid is None
    and not culling
    and ctx.light_bvh is None
    and not need_linking
    and not eff.light_linking
    and not eff.textured_lights
    and not (eff.light_cap > 0 and ctx.scene.nlight > eff.light_cap)
    and ctx.scene.deformables.count == 0
    and not eff.ies
    and not eff.area_lights
    and not eff.diffuse_roughness
    and not eff.diffuse_roughness_map
    and not eff.specular_weight
    and not eff.light_panels
    and not eff.visible_lights
    and not eff.unlit_emission
    and not eff.flex_materials
    and not eff.transparency
    and not eff.transmissive
    and not eff.refraction
    and not eff.glass_shapes
    and not eff.specular_anisotropy
    and not eff.fuzz
    and not eff.coat_normal
    and not eff.coat_normal_map
    and not eff.layered_maps
    and not eff.world_optics
    and ctx.tables.surface_ext is None
    and not need_svgf
    and not (ctx.settings.soft_shadow_filter() and ctx.settings.aa.spp == 1)
    and ctx.settings.reflections.mode != "vndf"
  )
  if ctx.settings.soft_shadow_filter() and ctx.settings.aa.spp == 1:
    out.append(rich_post.make_filter_soft_shadows())
  if geometry_only:
    out.append(wf_primary.make_shade_geometry_only())
  elif use_fast_primary:
    out.append(wf_primary.make_shade_primary_fast())
  else:
    out.append(wf_primary.make_shade_primary())
  if not geometry_only:
    out.append(wf_finalize.make_finalize_chunk_fast() if not eff.fog else wf_finalize.make_finalize_chunk())
  if eff.any_rgb and ctx.settings.aa.spp > 1:
    out_struct = ctx.buffers.struct(ctx.output_tables())
    centred = bool(out_struct.bits & _SHADING_AOV_BITS)
    need_sss = ctx.settings.post.sss_strength > 0.0
    need_obs = bool(
      (out_struct.table.wants & (camera.WANT_DEPTH | camera.WANT_SEG))
      or (out_struct.bits & OUT_FIRST)
      or need_motion
      or need_sss
    )
    if not centred and need_obs:
      out.append(wf_primary.make_shade_center_obs())
  if need_motion:
    out.append(wf_finalize.make_write_motion())
  software = ctx.features.traversal == "software"
  soft_filter = ctx.settings.soft_shadow_filter() and n_casters > 0 and ctx.settings.aa.spp == 1
  primary_ordered = software and need_shadows and (
    n_casters > 1 or max_rays > 1 or need_shadow_aov or need_budget or need_linking or soft_filter
  )
  reflect_ordered = software and need_reflect and (
    need_layers or eff.clearcoat
    or (need_shadows and eff.reflection_shadows != 0 and _count_dir_casters(ctx, n_casters) * max_rays > 1)
  )
  if primary_ordered or reflect_ordered:
    out.append(wf_secondary.make_reset_ordered())
  if primary_ordered:
    out.append(wf_secondary.make_reduce_shadows())
  elif need_budget:
    out.append(wf_secondary.make_resolve_budget())
  if reflect_ordered:
    out.append(wf_secondary.make_reduce_reflections())
  if need_layers:
    out.append(wf_secondary.make_shade_layer())
  if need_reflect:
    use_fast_reflect = (
      use_fast_primary
      and not eff.fog
      and not eff.light_panels
      and not (eff.hit_light_cap > 0 and ctx.scene.nlight > eff.hit_light_cap)
    )
    out.append(wf_secondary.make_shade_reflection_fast() if use_fast_reflect else wf_secondary.make_shade_reflection())
  if need_linking:
    out.extend(
      (
        wf_secondary.make_linked_shadow_init(),
        wf_secondary.make_linked_shadow_emit(),
        wf_secondary.make_linked_shadow_step(),
      )
    )
  if eff.any_rgb and ctx.settings.area_rays():
    out.extend(
      (
        wf_secondary.make_area_primary_emit(),
        wf_secondary.make_area_shade_emit(),
        wf_secondary.make_area_reduce(),
      )
    )
  if culling:
    out.extend((wf_gi.make_grid_emit(), wf_gi.make_grid_finish()))
  if gi:
    out.extend(
      (
        wf_gi.make_survey_emit(),
        wf_gi.make_survey_finish(),
        wf_gi.make_free_emit(),
        wf_gi.make_free_step(),
        wf_gi.make_static_init(),
        wf_gi.make_static_finish(),
        wf_gi.make_walls_init(),
        wf_gi.make_walls_finish(),
        wf_gi.make_ao_init(),
        wf_gi.make_ao_finish(),
        wf_gi.make_probe_init(),
        wf_gi.make_probe_emit(),
        wf_gi.make_probe_shade_step(),
        wf_gi.make_probe_write_out(),
      )
    )
    if need_relight:
      out.extend(
        (
          wf_gi.make_relight_init(),
          wf_gi.make_relight_emit(),
          wf_gi.make_relight_shade_step(),
          wf_gi.make_relight_reduce(),
        )
      )
    if gi_s.basis:
      out.extend(
        (
          wf_gi.make_basis_init(),
          wf_gi.make_basis_emit(),
          wf_gi.make_basis_shade_step(),
          wf_gi.make_basis_scatter(),
        )
      )
  return out
