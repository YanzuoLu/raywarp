"""Unit tests for hardware-adaptive `DeviceCaps` CUDA attribute queries, L2-resident Wavefront
chunk sizing across GPU profiles (A10G / L4 / H100 / RTX PRO 6000), and per-arch `block_dim`."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import cast

import pytest
import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.build.variants import resolve
from raywarp.core.pipeline.platform import device as device_lib
from raywarp.core.pipeline.platform import tuning
from raywarp.core.pipeline.platform.device import DeviceCaps, device_caps


def _mock_gpu_caps(
  *,
  arch: int,
  l2_mib: int,
  sm_count: int,
  smem_kib: int,
  vram_gib: int,
) -> DeviceCaps:
  return DeviceCaps(
    alias="cuda:0",
    kind="cuda",
    arch=arch,
    rt_cores=device_lib.has_rt_cores(arch),
    graphs=True,
    pinned=True,
    device_textures=True,
    parallel_launch=True,
    blackwell_rtx=arch >= 120,
    l2_cache_bytes=l2_mib << 20,
    sm_count=sm_count,
    max_smem_per_sm=smem_kib << 10,
    total_vram_bytes=vram_gib << 30,
  )


def test_cpu_device_caps_safe_defaults() -> None:
  """CPU `DeviceCaps` exposes safe zero hardware defaults and bounded 1M sample chunking."""
  caps = device_caps("cpu")
  assert caps.kind == "cpu"
  assert caps.arch == 0
  assert caps.l2_cache_bytes == 0
  assert caps.sm_count == 0
  assert caps.max_smem_per_sm == 0
  assert caps.total_vram_bytes == 0
  assert caps.wavefront_vram_budget() == device_lib.MIN_AUTO_VRAM_BUDGET
  assert caps.wavefront_chunk_pixels(bytes_per_sample=68) == device_lib.DEFAULT_WAVEFRONT_CHUNK_PIXELS
  assert caps.default_block_dim(has_meshes=True) == 64
  assert caps.default_block_dim(has_meshes=False) == 256


def test_l2_wavefront_chunk_sizing_across_gpu_profiles() -> None:
  """Small-L2 GPUs (`L2 < 24 MiB`, e.g. 6 MiB Ampere A10G) skip L2 chunk shrinking (`l2_chunk_cap()
  is None`) and run full VRAM-bounded batches so 64w `512^2` is never shattered into ~60K slivers.
  Large-L2 GPUs (`L2 >= 24 MiB`: Ada L4 48 MiB, Hopper H100 50 MiB, Blackwell RTX PRO 6000 96 MiB)
  keep `VisBuffer + ShadowQueue` (68 B/sample) L2-resident with monotonic chunk scaling, >= 1 full
  world, SM saturation, and per-arch `block_dim` defaults."""
  a10g = _mock_gpu_caps(arch=86, l2_mib=6, sm_count=80, smem_kib=100, vram_gib=24)
  l4 = _mock_gpu_caps(arch=89, l2_mib=48, sm_count=58, smem_kib=100, vram_gib=24)
  h100 = _mock_gpu_caps(arch=90, l2_mib=50, sm_count=132, smem_kib=228, vram_gib=80)
  rtx6000 = _mock_gpu_caps(arch=120, l2_mib=96, sm_count=188, smem_kib=128, vram_gib=96)

  bps = 68  # VisBuffer (16B) + accum_hdr (12B) + 1-caster ShadowBatch (40B)
  # Small-L2 A10G (6 MiB < 24 MiB) MUST NOT apply an L2 cap (full VRAM-bounded 8M batch).
  assert a10g.l2_chunk_cap(bytes_per_sample=bps) is None
  assert a10g.wavefront_chunk_pixels(bytes_per_sample=bps, samples_per_world=512 * 512) == (
    device_lib.MAX_AUTO_WAVEFRONT_SAMPLES
  )

  # Large-L2 GPUs (>= 24 MiB) keep chunks L2-resident while saturating all SMs and >= 1 full world.
  chunks = {
    "l4": l4.wavefront_chunk_pixels(bytes_per_sample=bps, samples_per_world=512 * 512),
    "h100": h100.wavefront_chunk_pixels(bytes_per_sample=bps, samples_per_world=512 * 512),
    "rtx6000": rtx6000.wavefront_chunk_pixels(bytes_per_sample=bps, samples_per_world=512 * 512),
  }

  for name, caps in (("l4", l4), ("h100", h100), ("rtx6000", rtx6000)):
    c = chunks[name]
    assert caps.l2_chunk_cap(bytes_per_sample=bps, samples_per_world=512 * 512) == c
    assert c * bps <= int(device_lib.L2_CHUNK_FRACTION * caps.l2_cache_bytes) + bps
    assert c * bps < caps.l2_cache_bytes
    assert c >= caps.sm_count * device_lib.SM_SATURATION_SAMPLES
    assert c >= 512 * 512

  assert chunks["l4"] < chunks["h100"] < chunks["rtx6000"]

  # When 1 full world exceeds L2 residency (e.g. 1024^2 on 48 MiB L4), `l2_chunk_cap` returns None
  # rather than splitting a single world into sub-world L2 slivers.
  assert l4.l2_chunk_cap(bytes_per_sample=bps, samples_per_world=1024 * 1024) is None
  assert l4.wavefront_chunk_pixels(bytes_per_sample=bps, samples_per_world=1024 * 1024) == (
    device_lib.MAX_AUTO_WAVEFRONT_SAMPLES
  )

  # VRAM budget scaling: 1/12 total VRAM clamped to [512 MiB, 2 GiB].
  assert a10g.wavefront_vram_budget() == 2 << 30
  assert h100.wavefront_vram_budget() == 2 << 30
  small_vram = _mock_gpu_caps(arch=86, l2_mib=4, sm_count=28, smem_kib=100, vram_gib=4)
  assert small_vram.wavefront_vram_budget() == 512 << 20
  assert small_vram.l2_chunk_cap(bytes_per_sample=bps) is None

  # Per-architecture block_dim defaults.
  assert a10g.default_block_dim(has_meshes=True) == 64
  assert a10g.default_block_dim(has_meshes=False) == 256
  assert l4.default_block_dim(has_meshes=True) == 64
  assert l4.default_block_dim(has_meshes=False) == 256
  assert h100.default_block_dim(has_meshes=True) == 128
  assert h100.default_block_dim(has_meshes=False) == 256
  assert rtx6000.default_block_dim(has_meshes=True) == 64
  assert rtx6000.default_block_dim(has_meshes=False) == 64

  # `resolve._tuning` routes through `DeviceCaps.default_block_dim`.
  with tuning.override(block_dim=None):
    assert resolve._tuning((int(ShapeType.MESH),), h100, shaded=True, nflexprim=0)["block_dim"] == 128
    assert resolve._tuning((int(ShapeType.MESH),), l4, shaded=True, nflexprim=0)["block_dim"] == 64
    assert resolve._tuning((int(ShapeType.SPHERE),), rtx6000, shaded=True, nflexprim=0)["block_dim"] == 64
    assert resolve._tuning((int(ShapeType.SPHERE),), l4, shaded=True, nflexprim=0)["block_dim"] == 256


def test_wavefront_chunk_pixels_spp_alignment_and_heavy_layers() -> None:
  """`wavefront_chunk_pixels` aligns down to `spp2` and never shrinks below SM saturation on heavy
  frames."""
  l4 = _mock_gpu_caps(arch=89, l2_mib=48, sm_count=58, smem_kib=100, vram_gib=24)
  for spp in (1, 2, 4):
    spp2 = spp * spp
    c = l4.wavefront_chunk_pixels(bytes_per_sample=68, spp2=spp2)
    assert c >= spp2
    assert c % spp2 == 0

  # Heavy translucent + multi-caster frame (`bytes_per_sample = 1200`): L2 cannot fit an
  # SM-saturating chunk on A10G or L4, so `l2_chunk_cap` returns None and uses VRAM-bounded batch.
  a10g = _mock_gpu_caps(arch=86, l2_mib=6, sm_count=80, smem_kib=100, vram_gib=24)
  assert a10g.l2_chunk_cap(bytes_per_sample=1200) is None
  heavy_a10g = a10g.wavefront_chunk_pixels(bytes_per_sample=1200, spp2=1)
  assert heavy_a10g == a10g.wavefront_vram_budget() // 1200
  assert heavy_a10g >= 80 * device_lib.SM_SATURATION_SAMPLES

  assert l4.l2_chunk_cap(bytes_per_sample=1200) is None
  heavy_l4 = l4.wavefront_chunk_pixels(bytes_per_sample=1200, spp2=1)
  assert heavy_l4 == l4.wavefront_vram_budget() // 1200
  assert heavy_l4 >= 58 * device_lib.SM_SATURATION_SAMPLES


def test_query_cuda_hardware_driver_attributes(monkeypatch: pytest.MonkeyPatch) -> None:
  """`_query_cuda_hardware` queries `cuDeviceGetAttribute` & `cuDeviceTotalMem_v2` cleanly."""
  expected_attrs = {
    device_lib._CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: 48 << 20,
    device_lib._CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: 58,
    device_lib._CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: 100 << 10,
  }

  class _FakeLibCuda:
    def cuDeviceGetAttribute(self, out_ptr, code: int, ordinal: int) -> int:
      assert ordinal == 0
      out_ptr._obj.value = expected_attrs[code]
      return 0

    def cuDeviceTotalMem_v2(self, out_ptr, ordinal: int) -> int:
      assert ordinal == 0
      out_ptr._obj.value = 24 << 30
      return 0

  monkeypatch.setattr(ctypes, "CDLL", lambda _name: _FakeLibCuda())
  fake_dev = cast(wp.Device, SimpleNamespace(is_cuda=True, ordinal=0))
  l2, sms, smem, vram = device_lib._query_cuda_hardware(fake_dev)
  assert (l2, sms, smem, vram) == (48 << 20, 58, 100 << 10, 24 << 30)

  # Driver error / missing libcuda falls back cleanly to zeros.
  monkeypatch.setattr(ctypes, "CDLL", lambda _name: (_ for _ in ()).throw(OSError("no libcuda")))
  assert device_lib._query_cuda_hardware(fake_dev) == (0, 0, 0, 0)


def test_per_arch_optix_register_caps() -> None:
  """Architecture-specific OptiX register caps (`optix_fast_max_registers` /
  `optix_rich_max_registers`) tune Blackwell RTX (`sm_120`) for 32-warp occupancy (64 uncoated)
  and Ada (`sm_89`) against spills (96 fast, 128 textured rich) while keeping generic defaults."""
  from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs

  t4 = _mock_gpu_caps(arch=75, l2_mib=4, sm_count=40, smem_kib=64, vram_gib=16)
  a10g = _mock_gpu_caps(arch=86, l2_mib=6, sm_count=80, smem_kib=100, vram_gib=24)
  l4 = _mock_gpu_caps(arch=89, l2_mib=48, sm_count=58, smem_kib=100, vram_gib=24)
  rtx6000 = _mock_gpu_caps(arch=120, l2_mib=128, sm_count=188, smem_kib=100, vram_gib=96)

  # Core 1-SPP inline fast path (`thin_fast`)
  assert device_caps("cpu").optix_fast_max_registers(coated=False) == 80
  assert t4.optix_fast_max_registers(coated=False) == 80
  assert a10g.optix_fast_max_registers(coated=False) == 80
  assert l4.optix_fast_max_registers(coated=False) == 96
  assert l4.optix_fast_max_registers(coated=True) == 96
  assert rtx6000.optix_fast_max_registers(coated=False) == 64
  assert rtx6000.optix_fast_max_registers(coated=True) == 96
  assert thin_fast_programs.fast_max_registers(coated=False, arch=89) == 96
  assert thin_fast_programs.fast_max_registers(coated=False, arch=120) == 64

  # Lazy rich path (`thin_fast_rich`)
  refl = thin_fast_rich_programs.RICH_REFL
  bounce = thin_fast_rich_programs.RICH_BOUNCE
  glass = thin_fast_rich_programs.RICH_GLASS
  assert l4.optix_rich_max_registers(program=refl, coated=False, reflections=True, textured=False) == 80
  assert l4.optix_rich_max_registers(program=refl, coated=False, reflections=True, textured=True) == 128
  assert l4.optix_rich_max_registers(program=bounce, coated=False, reflections=True, textured=True) == 128
  assert rtx6000.optix_rich_max_registers(program=refl, coated=False, reflections=True, textured=False) == 80
  assert rtx6000.optix_rich_max_registers(program=refl, coated=False, reflections=True, textured=True) == 96
  assert l4.optix_rich_max_registers(program=glass, coated=False, reflections=True, textured=True) == 255
  assert rtx6000.optix_rich_max_registers(program=glass, coated=False, reflections=True, textured=True) == 255
  assert thin_fast_rich_programs.rich_max_registers(
    program=refl, coated=False, reflections=True, arch=89, textured=True
  ) == 128
