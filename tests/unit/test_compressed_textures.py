"""Tests for pure-Python Warp GPU BC1/BC4/BC5/BC7 encoders, PSNR parity, CUDA codegen/NVRTC,
zero-round-trip `CompressedTexture2D` uploads, and `uploader.host_texture` device wiring."""

from __future__ import annotations

import contextlib
import math
import os
import tempfile
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import warp as wp
from fixtures import bc_decode
from warp._src.build import build_cuda
from warp._src.context import ModuleBuilder

from raywarp.core.pipeline.platform.device import DeviceCaps
from raywarp.core.pipeline.textures import compressed as bc
from raywarp.core.pipeline.textures import uploader as tex_uploader
from raywarp.core.pipeline.textures.formats import TextureStorage


def _psnr(ref: np.ndarray, test: np.ndarray) -> float:
  mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
  return 99.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)


def _blocks_bytes(blocks: bc.BcDeviceBlocks) -> bc.BcBytes:
  return cast("bc.BcBytes", blocks.numpy().view(np.uint8).reshape(-1))


def _test_textures(h: int = 64, w: int = 64) -> dict[str, np.ndarray]:
  yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
  xx /= max(w - 1, 1)
  yy /= max(h - 1, 1)

  rgb = np.stack(
    [
      0.5 + 0.45 * np.sin(2.0 * np.pi * xx),
      0.5 + 0.45 * np.cos(2.0 * np.pi * yy),
      0.2 + 0.7 * (0.5 * xx + 0.5 * yy),
    ],
    axis=-1,
  )
  smooth = np.clip(np.round(np.concatenate([rgb, (0.3 + 0.6 * xx)[..., None]], axis=-1) * 255.0), 0, 255).astype(np.uint8)

  corr = np.stack([xx, 0.8 * xx + 0.1, 0.5 * xx + 0.2, 0.2 + 0.7 * xx], axis=-1)
  corr_u8 = np.clip(np.round(corr * 255.0), 0, 255).astype(np.uint8)

  iy, ix = np.mgrid[0:h, 0:w]
  chk2 = np.zeros((h, w, 4), dtype=np.uint8)
  m2 = ((iy // 2) + (ix // 2)) % 2 == 0
  chk2[m2] = [230, 40, 20, 255]
  chk2[~m2] = [20, 180, 240, 128]

  chk1 = np.zeros((h, w, 4), dtype=np.uint8)
  m1 = (iy + ix) % 2 == 0
  chk1[m1] = [240, 200, 30, 255]
  chk1[~m1] = [30, 50, 220, 255]

  alpha_cutout = smooth.copy()
  alpha_cutout[..., 3] = np.where((xx - 0.5) ** 2 + (yy - 0.5) ** 2 < 0.15, 255, 0).astype(np.uint8)

  nx = 0.6 * np.sin(2.0 * np.pi * xx)
  ny = 0.6 * np.cos(2.0 * np.pi * yy)
  nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.0))
  norm_ref = np.stack([nx, ny, nz], axis=-1)
  norm_u8 = np.clip(np.round((norm_ref * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

  return {
    "smooth": smooth,
    "corr": corr_u8,
    "chk2": chk2,
    "chk1": chk1,
    "alpha": alpha_cutout,
    "norm_u8": norm_u8,
    "norm_ref": norm_ref,
  }


def test_warp_bc_encoders_parity_and_psnr_vs_numpy() -> None:
  """Warp BC1/BC4/BC5/BC7 kernels match or beat the NumPy encoder across gradients, checkers,
  normal maps, and alpha textures."""
  h, w = 64, 64
  tex = _test_textures(h, w)
  smooth = tex["smooth"]
  corr = tex["corr"]
  chk2 = tex["chk2"]
  chk1 = tex["chk1"]
  alpha_tex = tex["alpha"]
  norm_u8 = tex["norm_u8"]
  norm_ref = tex["norm_ref"]

  # BC4: exact bit parity between wrapper and GPU kernel, and > 48 dB PSNR.
  gray = smooth[..., 0]
  bc4_np = bc.encode_bc4(gray)
  bc4_wp = _blocks_bytes(bc.encode_bc4_gpu(gray, device="cpu"))
  np.testing.assert_array_equal(bc4_wp, bc4_np)
  assert _psnr(gray, bc_decode.decode_bc4(bc4_wp, h, w)) > 48.0

  # BC5: exact bit parity between wrapper and GPU kernel, and < 0.5 deg mean normal angular error.
  bc5_np = bc.encode_bc5(norm_u8[..., :2])
  bc5_wp = _blocks_bytes(bc.encode_bc5_gpu(norm_u8[..., :2], device="cpu"))
  np.testing.assert_array_equal(bc5_wp, bc5_np)
  dec_xy = bc_decode.decode_bc5(bc5_wp, h, w)
  dec_n = bc_decode.reconstruct_bc5_normal(dec_xy)
  mean_deg = float(np.degrees(np.arccos(np.clip(np.sum(norm_ref * dec_n, axis=-1), -1.0, 1.0))).mean())
  assert mean_deg < 0.5

  # BC1: high PSNR across smooth gradients and high-frequency checkerboards.
  for img, min_psnr in ((smooth[..., :3], 34.0), (chk2[..., :3], 40.0), (chk1[..., :3], 41.0)):
    b_np = bc.encode_bc1(img)
    b_wp = _blocks_bytes(bc.encode_bc1_gpu(img, device="cpu"))
    np.testing.assert_array_equal(b_wp, b_np)
    p_wp = _psnr(img, bc_decode.decode_bc1(b_wp, h, w))
    assert p_wp >= min_psnr

  # BC7 Mode 6 + LS refinement: high PSNR across all RGBA patterns.
  for img, min_psnr in ((smooth, 36.0), (corr, 53.0), (chk2, 57.0), (chk1, 54.0), (alpha_tex, 35.0)):
    b_np = bc.encode_bc7(img)
    b_wp = _blocks_bytes(bc.encode_bc7_gpu(img, device="cpu"))
    np.testing.assert_array_equal(b_wp, b_np)
    p_wp = _psnr(img, bc_decode.decode_bc7(b_wp, h, w))
    assert p_wp >= min_psnr


def test_warp_bc_edge_cases_and_device_array_inputs() -> None:
  """Warp BC encoders handle constant blocks, non-4-aligned edge clamping, 3-ch BC7, direct
  `wp.array` inputs, and > 4096-block chains identically to host inputs."""
  rng = np.random.default_rng(7)

  # Constant blocks are bit-exact across all 4 formats.
  for val in (0, 1, 127, 128, 254, 255):
    c = np.full((8, 8, 4), val, dtype=np.uint8)
    np.testing.assert_array_equal(_blocks_bytes(bc.encode_bc1_gpu(c, device="cpu")), bc.encode_bc1(c))
    np.testing.assert_array_equal(_blocks_bytes(bc.encode_bc4_gpu(c, device="cpu")), bc.encode_bc4(c[..., 0]))
    np.testing.assert_array_equal(_blocks_bytes(bc.encode_bc5_gpu(c, device="cpu")), bc.encode_bc5(c))
    np.testing.assert_array_equal(_blocks_bytes(bc.encode_bc7_gpu(c, device="cpu")), bc.encode_bc7(c))

  # Non-4-aligned dimensions edge-clamp cleanly.
  for h, w in ((1, 1), (2, 3), (5, 7), (13, 19)):
    img = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    np.testing.assert_array_equal(_blocks_bytes(bc.encode_bc4_gpu(img[..., 0], device="cpu")), bc.encode_bc4(img[..., 0]))
    np.testing.assert_array_equal(_blocks_bytes(bc.encode_bc5_gpu(img[..., :2], device="cpu")), bc.encode_bc5(img[..., :2]))
    assert _blocks_bytes(bc.encode_bc1_gpu(img, device="cpu")).size == bc.compressed_level_bytes("bc1", w, h)
    assert _blocks_bytes(bc.encode_bc7_gpu(img, device="cpu")).size == bc.compressed_level_bytes("bc7", w, h)

  # 3-channel input to BC7 implicitly supplies alpha = 255.
  img3 = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
  dec3 = bc_decode.decode_bc7(_blocks_bytes(bc.encode_bc7_gpu(img3, device="cpu")), 32, 32)
  assert int(dec3[..., 3].min()) >= 254

  # Direct wp.array input matches NumPy input bit-for-bit across encode_chain_gpu.
  levels_np = [rng.integers(0, 256, size=(s, s, 4), dtype=np.uint8) for s in (32, 16, 8, 4)]
  levels_wp = [wp.array(lv, dtype=wp.uint8, device="cpu") for lv in levels_np]
  for fmt in bc.BC_FORMATS:
    out_np = bc.encode_chain_gpu(levels_np, fmt, device="cpu")
    out_wp = bc.encode_chain_gpu(levels_wp, fmt, device="cpu")
    for a, b in zip(out_np, out_wp, strict=True):
      np.testing.assert_array_equal(a.numpy(), b.numpy())

  # Large > 4096-block image (256x288 = 4608 blocks) encodes in a single 2D launch.
  ch, cw = 256, 288
  yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
  xx /= cw - 1
  yy /= ch - 1
  big = np.clip(np.round(np.stack([xx, yy, 0.5 * (xx + yy), 0.25 + 0.75 * xx], axis=-1) * 255.0), 0, 255).astype(np.uint8)
  big_blocks = bc.encode_bc7_gpu(big, device="cpu")
  assert big_blocks.shape == (ch // 4, (cw // 4) * 4)
  assert _psnr(big, bc_decode.decode_bc7(_blocks_bytes(big_blocks), ch, cw)) > 37.0


def test_warp_bc_cuda_codegen_and_nvrtc() -> None:
  """All 4 BCn Warp kernels generate valid CUDA C++ and compile to sm_89 PTX via NVRTC."""
  wp.init()
  mod = wp.get_module(bc.__name__)
  opts = mod.resolve_options(wp.config, block_dim=256) | {"output_arch": 89, "block_dim": 256}
  cu_src = ModuleBuilder(mod, opts).codegen("cuda")
  for name in ("_encode_bc1_kernel", "_encode_bc4_kernel", "_encode_bc5_kernel", "_encode_bc7_kernel"):
    assert name in cu_src

  # NVRTC compiles PTX even on CPU-only hosts when CUDA Toolkit is bundled with Warp.
  with tempfile.TemporaryDirectory() as td:
    cu_path = os.path.join(td, "bc.cu")
    ptx_path = os.path.join(td, "bc.ptx")
    with open(cu_path, "w", encoding="utf-8") as f:
      f.write(cu_src)
    build_cuda(cu_path, arch=89, output_path=ptx_path, pch_dir=None, config="release", use_precompiled_headers=False)
    assert os.path.getsize(ptx_path) > 10_000


def test_compressed_texture_device_and_raw_upload_paths(monkeypatch: pytest.MonkeyPatch) -> None:
  """`CompressedTexture2D` copies pre-encoded GPU `wp.array` blocks and raw uncompressed uint8
  levels via `_CU_MEMORYTYPE_DEVICE` with zero CPU readback, has the fields of a Warp texture, and
  releases its texture object and array through Warp's own texture release."""
  recorded: list[tuple[int, int, int, int]] = []

  class _MockDriver:
    def cuMipmappedArrayCreate(self, out_ptr: object, _desc: object, _nlevels: int) -> int:
      out_ptr._obj.value = 0x1000  # type: ignore[attr-defined]
      return 0

    def cuMipmappedArrayGetLevel(self, out_ptr: object, _arr: object, lv: int) -> int:
      out_ptr._obj.value = 0x2000 + lv  # type: ignore[attr-defined]
      return 0

    def cuMemcpy2DAsync_v2(self, cp_ptr: object, _stream: object) -> int:
      c = cp_ptr._obj  # type: ignore[attr-defined]
      recorded.append((int(c.srcMemoryType), int(c.srcDevice), int(c.WidthInBytes), int(c.Height)))
      return 0

    def cuTexObjectCreate(self, out_ptr: object, _res: object, _tex: object, _view: object) -> int:
      out_ptr._obj.value = 0x9000  # type: ignore[attr-defined]
      return 0

  released: list[tuple[object, ...]] = []
  core = SimpleNamespace(
    wp_texture_object_destroy_device=lambda ctx, handle: released.append(("tex", ctx, handle)),
    wp_texture_destroy_device=lambda ctx, handle, mipmapped: released.append(("array", ctx, handle, mipmapped)),
  )
  monkeypatch.setattr(bc, "_cuda_driver", lambda: _MockDriver())
  monkeypatch.setattr(bc, "warp_runtime", lambda **_: SimpleNamespace(core=core))
  monkeypatch.setattr(wp, "get_stream", lambda _d: SimpleNamespace(cuda_stream=0))
  fake_dev = SimpleNamespace(is_cuda=True, context=0x77, context_guard=contextlib.nullcontext())

  rng = np.random.default_rng(11)
  raw_levels = [rng.integers(0, 256, size=(s, s, 4), dtype=np.uint8) for s in (16, 8, 4)]

  # Path A: pre-encoded `wp.array` BC7 blocks -> `_CU_MEMORYTYPE_DEVICE` copy with exact ptrs.
  gpu_blocks = bc.encode_chain_gpu(raw_levels, "bc7", device="cpu")
  tex_a = bc.CompressedTexture2D(
    gpu_blocks,
    width=16,
    height=16,
    fmt="bc7",
    address=(wp.TextureAddressMode.WRAP, wp.TextureAddressMode.WRAP),
    device=fake_dev,  # type: ignore[arg-type]
    srgb=True,
  )
  # Every field Warp's own constructor sets, the public `device` included.
  warp_fields = set(vars(wp.Texture2D(np.zeros((4, 4, 4), np.uint8), device="cpu")))
  assert warp_fields <= set(vars(tex_a)), sorted(warp_fields - set(vars(tex_a)))
  assert tex_a.device is fake_dev
  assert recorded == [
    (bc._CU_MEMORYTYPE_DEVICE, int(gpu_blocks[0].ptr or 0), 64, 4),
    (bc._CU_MEMORYTYPE_DEVICE, int(gpu_blocks[1].ptr or 0), 32, 2),
    (bc._CU_MEMORYTYPE_DEVICE, int(gpu_blocks[2].ptr or 0), 16, 1),
  ]
  assert tex_a.compressed_bytes == 64 * 4 + 32 * 2 + 16 * 1
  del tex_a
  assert released == [("tex", 0x77, 0x9000), ("array", 0x77, 0x1000, True)]

  # Path B: raw uncompressed uint8 levels -> encodes on device and copies `_CU_MEMORYTYPE_DEVICE`.
  recorded.clear()
  orig_encode_gpu = bc.encode_level_gpu
  monkeypatch.setattr(bc, "encode_level_gpu", lambda lv, fmt, *, device=None: orig_encode_gpu(lv, fmt, device="cpu"))
  tex_b = bc.CompressedTexture2D(
    raw_levels,
    width=16,
    height=16,
    fmt="bc1",
    address=(wp.TextureAddressMode.WRAP, wp.TextureAddressMode.WRAP),
    device=fake_dev,  # type: ignore[arg-type]
    srgb=False,
  )
  assert [(mt, wb, h) for mt, _ptr, wb, h in recorded] == [
    (bc._CU_MEMORYTYPE_DEVICE, 32, 4),
    (bc._CU_MEMORYTYPE_DEVICE, 16, 2),
    (bc._CU_MEMORYTYPE_DEVICE, 8, 1),
  ]
  assert all(ptr != 0 for _, ptr, _, _ in recorded)
  assert tex_b.compressed_bytes == 32 * 4 + 16 * 2 + 8 * 1
  del tex_b


def test_uploader_forwards_device_to_bc_encode_chain_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
  """`uploader.host_texture` passes `device` to `compressed.encode_chain_gpu` and keeps
  device-resident `wp.array` BC blocks with zero GPU->CPU->GPU round-trip."""
  fake_cuda_caps = DeviceCaps(
    alias="cuda:0",
    kind="cuda",
    arch=89,
    rt_cores=True,
    graphs=True,
    pinned=True,
    device_textures=True,
    parallel_launch=True,
    blackwell_rtx=False,
  )
  monkeypatch.setattr(tex_uploader, "device_caps", lambda _dev: fake_cuda_caps)
  seen_devices: list[object] = []
  orig_encode_chain_gpu = bc.encode_chain_gpu

  def _spy_encode_chain_gpu(levels: object, fmt: bc.BCFormat, *, device: wp.DeviceLike = None) -> list[bc.BcDeviceBlocks]:
    seen_devices.append(device)
    return orig_encode_chain_gpu(levels, fmt, device="cpu")  # type: ignore[arg-type]

  monkeypatch.setattr(bc, "encode_chain_gpu", _spy_encode_chain_gpu)
  dev = wp.get_device("cpu")
  rng = np.random.default_rng(19)
  img = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
  img[..., 3] = 255
  ht = tex_uploader.host_texture(img, srgb=True, storage=TextureStorage(compression="auto"), device=dev)
  assert ht.texels.compression == "bc7"
  assert seen_devices == [dev]
  assert all(isinstance(lv, wp.array) and lv.dtype == wp.uint32 for lv in ht.levels)


@pytest.mark.skipif(not wp.get_device().is_cuda, reason="block-compressed textures need CUDA")
@pytest.mark.skipif(
  tuple(int(x) for x in wp.__version__.split(".")[:2]) < (1, 20),
  reason="Warp defers texture releases during a capture from 1.20",
)
def test_compressed_texture_dropped_during_a_capture_is_released_after_it() -> None:
  """A block-compressed texture dropped while a CUDA graph is captured (a garbage collection in
  the middle of a frame's recording) leaves the capture valid and is released once it ends."""
  device = wp.get_device()
  rng = np.random.default_rng(13)
  levels = [rng.integers(0, 256, size=(4096 >> k, 4096 >> k, 4), dtype=np.uint8) for k in range(11)]
  wrap = (wp.TextureAddressMode.WRAP, wp.TextureAddressMode.WRAP)
  texture = [bc.CompressedTexture2D(levels, width=4096, height=4096, fmt="bc7", address=wrap, device=device)]
  del levels
  out = wp.zeros(4, dtype=float, device=device)
  freed = []
  graphs = []
  # A first capture's own allocations, a control capture, then the capture dropping the texture.
  for drop in (lambda: None, lambda: None, texture.clear):
    wp.synchronize_device(device)
    free = device.free_memory
    with wp.ScopedCapture(device=device) as capture:
      out.fill_(1.0)
      drop()
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    graphs.append(capture)
    freed.append(device.free_memory - free)
  assert out.numpy().tolist() == [1.0] * 4
  assert freed[2] - freed[1] >= 16 << 20  # the 4096 x 4096 BC7 mip chain: 21 MiB
