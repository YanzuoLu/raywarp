"""Regression tests for W8 AR-2 Candidate A: quality-first default BC7/BC5/BC4 texture
compression, `EXACT_STORAGE` parity, Zero-Silent-Bypass on CPU, single-sync locked batch
cache readback, bounded `TextureUploader` device staging, and MuJoCo cache-key invalidation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import TEX_LAYOUT_BC5_NORMAL
from raywarp.core.pipeline.platform.device import DeviceCaps
from raywarp.core.pipeline.textures import cache as tex_cache
from raywarp.core.pipeline.textures import compressed as bc
from raywarp.core.pipeline.textures import uploader as tex_uploader
from raywarp.core.pipeline.textures.formats import DEFAULT_STORAGE, EXACT_STORAGE, TextureStorage
from raywarp.integrations.mujoco import textures as mj_textures

CPU = wp.get_device("cpu")

FAKE_CUDA_CAPS = DeviceCaps(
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


def _mock_cuda_uploader(monkeypatch: pytest.MonkeyPatch) -> None:
  """Routes `uploader.host_texture` through CUDA storage selection while executing Warp BC
  encoders on CPU so every codec decision is exercised end-to-end on CPU-only machines."""
  monkeypatch.setattr(tex_uploader, "device_caps", lambda _dev: FAKE_CUDA_CAPS)
  orig_encode = bc.encode_chain_gpu
  monkeypatch.setattr(
    bc,
    "encode_chain_gpu",
    lambda levels, fmt, *, device=None: orig_encode(levels, fmt, device="cpu"),
  )


def test_storage_defaults_and_exact_storage_contract(monkeypatch: pytest.MonkeyPatch) -> None:
  """`DEFAULT_STORAGE` uses quality-first `"auto"` compression; `EXACT_STORAGE` stays strictly
  uncompressed on both CPU and CUDA."""
  assert TextureStorage().compression == "auto"
  assert DEFAULT_STORAGE.compression == "auto"
  assert EXACT_STORAGE.color == "float16"
  assert EXACT_STORAGE.compression == "none"
  assert EXACT_STORAGE.on(srgb8=True).compression == "none"
  assert EXACT_STORAGE.on(srgb8=False).compression == "none"

  _mock_cuda_uploader(monkeypatch)
  rng = np.random.default_rng(1)
  img = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
  img[..., 3] = 255
  ht_exact = tex_uploader.host_texture(img, srgb=True, storage=EXACT_STORAGE, device=CPU)
  assert ht_exact.texels.compression == "none"
  assert ht_exact.texels.dtype == "float16"

  ht_exact_data = tex_uploader.host_texture(img, srgb=False, normal=True, storage=EXACT_STORAGE, device=CPU)
  assert ht_exact_data.texels.compression == "none"


def test_auto_select_bc_format_quality_first_matrix() -> None:
  """`select_bc_format("auto")` selects BC7 for opaque multi-ch sRGB, BC5 for normals and 2-ch
  linear, BC4 for 1-ch linear/opacity, and keeps 1-ch sRGB, 3+/4-ch linear ORM, and packed RGBA
  cutouts uncompressed."""
  # Opaque multi-channel sRGB -> BC7 (upgraded from BC1).
  assert bc.select_bc_format("auto", srgb=True, normal=False, nchannels=4, opaque_alpha=True) == "bc7"
  assert bc.select_bc_format("auto", srgb=True, normal=False, nchannels=3, opaque_alpha=True) == "bc7"
  assert bc.select_bc_format("auto", srgb=True, normal=False, nchannels=2, opaque_alpha=True) == "bc7"

  # Normals -> BC5; 1-ch linear/opacity -> BC4; 2-ch linear (RM) -> BC5.
  assert bc.select_bc_format("auto", srgb=False, normal=True, nchannels=4, opaque_alpha=True) == "bc5"
  assert bc.select_bc_format("auto", srgb=False, normal=True, nchannels=2, opaque_alpha=True) == "bc5"
  assert bc.select_bc_format("auto", srgb=False, normal=False, nchannels=1, opaque_alpha=True) == "bc4"
  assert bc.select_bc_format("auto", srgb=False, normal=False, nchannels=1, opaque_alpha=False) == "bc4"
  assert bc.select_bc_format("auto", srgb=False, normal=False, nchannels=2, opaque_alpha=True) == "bc5"

  # Quality guards in `"auto"`:
  # 1-ch greyscale sRGB (R8_SRGB is already 1 B/tx lossless -> 0% savings as BC7).
  assert bc.select_bc_format("auto", srgb=True, normal=False, nchannels=1, opaque_alpha=True) == "none"
  # 3-ch / 4-ch linear ORM (uncorrelated channels bleed in BC7 Mode 6).
  assert bc.select_bc_format("auto", srgb=False, normal=False, nchannels=3, opaque_alpha=True) == "none"
  assert bc.select_bc_format("auto", srgb=False, normal=False, nchannels=4, opaque_alpha=True) == "none"
  # Packed RGBA with varying alpha (sharp cutout RGB bleeds in BC7 Mode 6).
  assert bc.select_bc_format("auto", srgb=True, normal=False, nchannels=4, opaque_alpha=False) == "none"
  assert bc.select_bc_format("auto", srgb=True, normal=False, nchannels=2, opaque_alpha=False) == "none"

  # Explicit modes still honor caller intent.
  assert bc.select_bc_format("bc1", srgb=True, normal=False, nchannels=4, opaque_alpha=True) == "bc1"
  assert bc.select_bc_format("bc7", srgb=False, normal=False, nchannels=4, opaque_alpha=True) == "bc7"
  assert bc.select_bc_format("bc7", srgb=True, normal=False, nchannels=4, opaque_alpha=False) == "bc7"
  assert bc.select_bc_format("none", srgb=True, normal=False, nchannels=4, opaque_alpha=True) == "none"


def test_auto_host_texture_selection_and_size_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
  """End-to-end `uploader.host_texture` under `"auto"` compresses `>= 128x128` PoT opaque sRGB
  (BC7), normals (BC5), 2-ch RM (BC5), and 1-ch opacity/roughness (BC4), while leaving `< 128x128`,
  non-PoT, 1-ch greyscale sRGB, 3-ch uncorrelated ORM, packed RGBA cutouts, HDR float16, and
  `BORDER` textures uncompressed."""
  _mock_cuda_uploader(monkeypatch)
  rng = np.random.default_rng(42)
  auto = TextureStorage(compression="auto")

  # 1. >= 128x128 PoT opaque sRGB albedo -> BC7.
  albedo = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
  albedo[..., 3] = 255
  ht_albedo = tex_uploader.host_texture(albedo, srgb=True, storage=auto, device=CPU)
  assert ht_albedo.texels.compression == "bc7"
  assert ht_albedo.texels.srgb8 is True

  # 2. >= 128x128 PoT tangent-space normal map -> BC5 + TEX_LAYOUT_BC5_NORMAL.
  normal_img = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
  normal_img[..., 3] = 255
  ht_norm = tex_uploader.host_texture(normal_img, srgb=False, normal=True, storage=auto, device=CPU)
  assert ht_norm.texels.compression == "bc5"
  assert (ht_norm.layout & TEX_LAYOUT_BC5_NORMAL) != 0

  # 3. >= 128x128 PoT 1-ch opacity / roughness -> BC4.
  opacity = np.full((128, 128, 4), 255, dtype=np.uint8)
  opacity[..., 0] = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  ht_op = tex_uploader.host_texture(opacity, srgb=False, storage=auto, device=CPU)
  assert ht_op.texels.compression == "bc4"

  # 4. >= 128x128 PoT 2-ch RM (AO=1, R & M vary) -> BC5.
  rm = np.full((128, 128, 4), 255, dtype=np.uint8)
  rm[..., 1] = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  rm[..., 2] = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  ht_rm = tex_uploader.host_texture(rm, srgb=False, storage=auto, device=CPU)
  assert ht_rm.texels.compression == "bc5"

  # 5. < 128x128 (64x64, 128x64) -> uncompressed under `"auto"`, compressed under explicit `"bc7"`.
  for h, w in ((64, 64), (128, 64), (16, 16)):
    tiny = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    tiny[..., 3] = 255
    assert tex_uploader.host_texture(tiny, srgb=True, storage=auto, device=CPU).texels.compression == "none"
    explicit = tex_uploader.host_texture(tiny, srgb=True, storage=TextureStorage(compression="bc7"), device=CPU)
    assert explicit.texels.compression == "bc7"

  # 6. Non-PoT >= 128 -> uncompressed.
  non_pot = rng.integers(0, 256, size=(192, 192, 4), dtype=np.uint8)
  non_pot[..., 3] = 255
  assert tex_uploader.host_texture(non_pot, srgb=True, storage=auto, device=CPU).texels.compression == "none"

  # 7. 1-ch greyscale sRGB (R==G==B, A==255) -> uncompressed under `"auto"`.
  gray_ch = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  gray_srgb = np.stack([gray_ch, gray_ch, gray_ch, np.full_like(gray_ch, 255)], axis=-1)
  ht_gray = tex_uploader.host_texture(gray_srgb, srgb=True, storage=auto, device=CPU)
  assert ht_gray.texels.compression == "none"
  assert ht_gray.texels.shape == (128, 128, 1)

  # 8. 3-ch uncorrelated linear ORM -> uncompressed under `"auto"`.
  orm = np.full((128, 128, 4), 255, dtype=np.uint8)
  orm[..., 0] = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  orm[..., 1] = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  orm[..., 2] = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  assert tex_uploader.host_texture(orm, srgb=False, storage=auto, device=CPU).texels.compression == "none"

  # 9. Packed RGBA with varying alpha cutout -> uncompressed under `"auto"`.
  cutout = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
  cutout[..., 3] = np.where(cutout[..., 3] > 128, 255, 0).astype(np.uint8)
  assert tex_uploader.host_texture(cutout, srgb=True, storage=auto, device=CPU).texels.compression == "none"

  # 10. HDR float16 -> uncompressed under `"auto"` and explicit `"bc7"`.
  hdr = (rng.random((128, 128, 4)) * 4.0).astype(np.float16)
  assert tex_uploader.host_texture(hdr, srgb=False, storage=auto, device=CPU).texels.compression == "none"
  assert (
    tex_uploader.host_texture(hdr, srgb=False, storage=TextureStorage(compression="bc7"), device=CPU).texels.compression
    == "none"
  )

  # 11. BORDER address mode -> uncompressed.
  border = (wp.TextureAddressMode.BORDER, wp.TextureAddressMode.BORDER)
  assert (
    tex_uploader.host_texture(albedo, srgb=True, address=border, storage=auto, device=CPU).texels.compression == "none"
  )


def test_zero_silent_bypass_explicit_bc_fails_loudly_on_cpu() -> None:
  """`"auto"` cleanly adapts to uncompressed on CPU, while explicit `"bc7"`/`"bc1"` raises
  `ValueError` across `TextureStorage.on`, `host_texture`, and `rw.upload`."""
  # `"auto"` and `"none"` succeed cleanly on CPU.
  assert TextureStorage(compression="auto").on(srgb8=False).compression == "none"
  assert TextureStorage(compression="none").on(srgb8=False).compression == "none"

  rng = np.random.default_rng(5)
  img = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
  img[..., 3] = 255
  ht_auto = tex_uploader.host_texture(img, srgb=True, storage=TextureStorage(compression="auto"), device=CPU)
  assert ht_auto.texels.compression == "none"

  # Explicit GPU compression modes MUST fail loudly on CPU.
  for mode in ("bc7", "bc1"):
    ts = TextureStorage(compression=mode)
    with pytest.raises(ValueError, match="requires a CUDA device"):
      ts.on(srgb8=False)
    with pytest.raises(ValueError, match="requires a CUDA device"):
      tex_uploader.host_texture(img, srgb=True, storage=ts, device=CPU)

  # `rw.upload` on CPU fails loudly even on a 0-texture scene when explicit BC is requested.
  b = rw.SceneBuilder()
  verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
  tris = np.array([[0, 1, 2]], dtype=np.int32)
  b.add_instance("mesh", mesh=b.add_mesh(verts, tris), material=b.add_material(rw.Material()))
  scene = b.build()
  with pytest.raises(ValueError, match="requires a CUDA device"):
    rw.upload(scene, "cpu", options=rw.SceneOptions(textures=TextureStorage(compression="bc7")))
  # `"auto"` upload on CPU succeeds cleanly.
  gpu = rw.upload(scene, "cpu", options=rw.SceneOptions(textures=TextureStorage(compression="auto")))
  assert gpu.textures


def test_save_levels_single_locked_batch_sync_and_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """`cache.save_levels` reads back a multi-level CUDA BC mip chain with ONE single
  `wp.synchronize_stream` under `BC_STREAM_LOCK`, releases the lock before disk I/O, and
  round-trips bit-exact through `cache.load_levels`."""
  rng = np.random.default_rng(29)
  # Build a 4-level BC7 chain (32, 16, 8, 4) encoded as uint32 wp.arrays on CPU, then
  # wrap with a mock CUDA device check to exercise the CUDA batch readback path.
  raw_levels = [rng.integers(0, 256, size=(s, s, 4), dtype=np.uint8) for s in (32, 16, 8, 4)]
  cpu_blocks = bc.encode_chain_gpu(raw_levels, "bc7", device="cpu")
  expected_bytes = [lv.numpy().view(np.uint8).reshape(-1).copy() for lv in cpu_blocks]

  fake_cuda_dev = SimpleNamespace(is_cuda=True)
  fake_stream = object()
  events: list[str] = []
  orig_copy = wp.copy
  orig_write_atomic = tex_cache.write_atomic

  monkeypatch.setattr(wp, "get_device", lambda _d: fake_cuda_dev)
  monkeypatch.setattr(wp, "get_stream", lambda _d: fake_stream)

  def _spy_copy(dest: wp.array, src: wp.array, **kwargs: object) -> None:
    assert tex_cache.BC_STREAM_LOCK.locked(), "wp.copy must hold BC_STREAM_LOCK"
    assert kwargs.get("stream") is fake_stream
    events.append("copy")
    # Execute real CPU copy (omitting fake stream).
    kwargs.pop("stream", None)
    orig_copy(dest, src, **kwargs)  # type: ignore[arg-type]

  def _spy_sync(stream: object) -> None:
    assert tex_cache.BC_STREAM_LOCK.locked(), "wp.synchronize_stream must hold BC_STREAM_LOCK"
    assert stream is fake_stream
    events.append("sync")

  def _spy_write_atomic(path: Path, write_fn: object, label: str) -> None:
    assert not tex_cache.BC_STREAM_LOCK.locked(), "disk I/O must happen outside BC_STREAM_LOCK"
    events.append("write")
    orig_write_atomic(path, write_fn, label)  # type: ignore[arg-type]

  monkeypatch.setattr(wp, "copy", _spy_copy)
  monkeypatch.setattr(wp, "synchronize_stream", _spy_sync)
  monkeypatch.setattr(tex_cache, "write_atomic", _spy_write_atomic)

  texels = tex_cache.TexelFile(
    digest="abcdef0123456789",
    shape=(32, 32, 4),
    dtype="uint8",
    srgb8=True,
    address=(0, 0),
    compression="bc7",
  )
  tex_cache.save_levels(tmp_path, cpu_blocks, texels)

  # 4 mip copies queued first, then EXACTLY ONE stream sync, then unlocked atomic disk write.
  assert events == ["copy", "copy", "copy", "copy", "sync", "write"]

  # Round-trip bit-exact verification.
  loaded = tex_cache.load_levels(tmp_path, texels)
  assert loaded is not None
  assert len(loaded) == len(expected_bytes)
  for got, want in zip(loaded, expected_bytes, strict=True):
    np.testing.assert_array_equal(got, want)


def test_texture_uploader_bounds_pending_device_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
  """`TextureUploader` only retains device-backed BC blocks (never host arrays) and drains oldest
  entries via `wp.synchronize_event` as soon as `_MAX_PENDING_DEVICE_BYTES` is exceeded."""
  recorded_events: list[int] = []
  synced_events: list[int] = []
  counter = [0]

  class _FakeStream:
    def record_event(self) -> int:
      assert tex_uploader._BC_ENCODE_LOCK.locked(), "record_event must hold _BC_ENCODE_LOCK"  # noqa: SLF001
      counter[0] += 1
      recorded_events.append(counter[0])
      return counter[0]

  fake_stream = _FakeStream()
  fake_cuda_dev = SimpleNamespace(is_cuda=True)

  def _spy_sync_event(ev: int) -> None:
    assert not tex_uploader._BC_ENCODE_LOCK.locked(), "synchronize_event must run outside _BC_ENCODE_LOCK"  # noqa: SLF001
    synced_events.append(ev)

  monkeypatch.setattr(wp, "get_stream", lambda _d: fake_stream)
  monkeypatch.setattr(wp, "synchronize_event", _spy_sync_event)
  monkeypatch.setattr(wp, "synchronize_stream", lambda _s: None)
  monkeypatch.setattr(tex_uploader, "_texture", lambda levels, texels, dev: SimpleNamespace(levels=levels, texels=texels))
  monkeypatch.setattr(tex_uploader.bake_cache, "register_texture", lambda tex, _digest: tex)
  # Set a tight budget so 2 textures stay in-flight and the 3rd drains the 1st.
  per_tex_bytes = tex_cache.compressed_chain_bytes("bc7", 16, 16)  # 336 B
  monkeypatch.setattr(tex_uploader, "_MAX_PENDING_DEVICE_BYTES", per_tex_bytes * 2)

  uploader = tex_uploader.TextureUploader(cast("wp.Device", fake_cuda_dev))

  # Warm-cache host `np.ndarray` BC levels must NOT enter `_pending_device` or record events.
  host_bc = [np.zeros(tex_cache.compressed_level_bytes("bc7", s, s), dtype=np.uint8) for s in (16, 8, 4)]
  host_tex = tex_uploader.HostTexture(
    host_bc,
    tex_cache.TexelFile("aaaa0000", (16, 16, 4), "uint8", True, (0, 0), "bc7"),
    0,
  )
  uploader.add(host_tex)
  assert len(uploader._pending_device) == 0  # noqa: SLF001
  assert recorded_events == []

  # Cold-cache device `wp.array` BC blocks drain promptly once budget is exceeded.
  for i in range(4):
    dev_bc = [wp.zeros((s // 4, (s // 4) * 4), dtype=wp.uint32, device="cpu") for s in (16, 8, 4)]
    ht = tex_uploader.HostTexture(
      dev_bc,
      tex_cache.TexelFile(f"bbbb000{i}", (16, 16, 4), "uint8", True, (0, 0), "bc7"),
      0,
    )
    uploader.add(ht)

  assert recorded_events == [1, 2, 3, 4]
  # After 4 additions with budget = 2 textures, events 1 and 2 were drained immediately!
  assert synced_events == [1, 2]
  assert len(uploader._pending_device) == 2  # noqa: SLF001
  assert uploader._pending_device_bytes == per_tex_bytes * 2  # noqa: SLF001

  uploader.finish()
  assert len(uploader._pending_device) == 0  # noqa: SLF001
  assert uploader._pending_device_bytes == 0  # noqa: SLF001


def test_mujoco_entry_code_includes_compressed_py(monkeypatch: pytest.MonkeyPatch) -> None:
  """`mujoco.textures._entry_code()` hashes `compressed.py` so codec changes invalidate stale
  MuJoCo disk cache entries."""
  mj_textures._entry_code.cache_clear()  # noqa: SLF001
  baseline = mj_textures._entry_code()  # noqa: SLF001

  orig_read_bytes = Path.read_bytes
  seen_compressed = False

  def _perturbed_read_bytes(self: Path) -> bytes:
    nonlocal seen_compressed
    data = orig_read_bytes(self)
    if self.name == "compressed.py":
      seen_compressed = True
      return data + b"\n_CODEC_BUMP = 1\n"
    return data

  monkeypatch.setattr(Path, "read_bytes", _perturbed_read_bytes)
  mj_textures._entry_code.cache_clear()  # noqa: SLF001
  try:
    bumped = mj_textures._entry_code()  # noqa: SLF001
  finally:
    mj_textures._entry_code.cache_clear()  # noqa: SLF001

  assert seen_compressed, "mujoco._entry_code() must read compressed.py"
  assert bumped != baseline
