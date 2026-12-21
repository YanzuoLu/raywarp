"""Regression & parity tests for Large OpenUSD / warm `.rayw` load performance wins:
1. Constant 1x1 image folding at `.rayw` build time + O(1) warm upload (zero mmap reads on
   non-1x1 images).
2. Morton pre-reordering at `.rayw` build time + warm upload skip + single `split_transforms` SVD
   + precomputed `.rayw` `mesh_digests` & `mesh_radii`.
3. Shared 65,536-entry 16-bit sRGB LUT exact parity (`mips.linear_to_srgb_u8` &
   `formats.encode_srgb8`).
4. Reusable pinned `Staging` pool + single sRGB `CUtexObject` creation (`MipTexture2D`).
5. Zero-D2H `gi_key()` host-digest registration & direct warm `CubeTexture` restore skipping all
   34 dilation/settle passes with bit-exact parity.
6. Lock-free parallel USDZ `os.pread` parity + pre-decode byte-hash image deduplication.
7. OpenUSD collection-binding `ComputeBoundMaterials` batching & vectorized `viewer.camera.bounds`.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import struct
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from conftest import required

import raywarp as rw
from raywarp._base.types import TexRole
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.textures import formats as tex_formats
from raywarp.core.pipeline.textures import pool as tex_pool
from raywarp.core.pipeline.textures import uploader as tex_uploader
from raywarp.core.pipeline.upload import meshes as mesh_upload
from raywarp.scene.images import blob, files, mips
from raywarp.scene.model.types import Slot, TextureRef, Wrap
from raywarp.viewer import camera as viewer_camera

QUAD = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], np.float32)
QUAD_TRIS = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
QUAD_UV = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], np.float32)


def _uv_sphere(n: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  th, ph = np.meshgrid(np.linspace(0.08, np.pi - 0.08, n), np.linspace(0.0, 2.0 * np.pi, 2 * n), indexing="ij")
  pts = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3).astype(np.float32)
  uv = np.stack([ph / (2.0 * np.pi), 1.0 - th / np.pi], -1).reshape(-1, 2).astype(np.float32)
  w = 2 * n
  tris = []
  for i in range(n - 1):
    for j in range(w - 1):
      a, b_, c, d = i * w + j, i * w + j + 1, (i + 1) * w + j, (i + 1) * w + j + 1
      tris += [(c, b_, a), (c, d, b_)]
  return pts, np.array(tris, np.int32), pts.copy(), uv


# ---------------------------------------------------------------------------------------------
# 1. Constant 1x1 folding at `.rayw` build time + O(1) warm upload check
# ---------------------------------------------------------------------------------------------


def test_rayw_constant_image_folding_and_zero_mmap_reads_on_warm_upload(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Constant non-BORDER images fold to 1x1 at `.rayw` build time, BORDER constant images stay
  HxW, and warm `constant_image_texel()` returns None in O(1) without faulting in non-1x1 mmap
  pages."""
  rng = np.random.default_rng(123)
  const_img = np.broadcast_to(np.array([[[180, 90, 45, 255]]], np.uint8), (64, 64, 4)).copy()
  varied_img = rng.integers(0, 256, (32, 32, 4), dtype=np.uint8)
  varied_img[..., 3] = 255
  border_const = np.full((16, 16, 4), 128, np.uint8)

  b = rw.SceneBuilder()
  t_const = b.add_texture(const_img, colorspace="srgb", wrap=(Wrap.REPEAT, Wrap.REPEAT))
  t_varied = b.add_texture(varied_img, colorspace="srgb", wrap=(Wrap.REPEAT, Wrap.REPEAT))
  t_border = b.add_texture(border_const, colorspace="linear", wrap=(Wrap.BLACK, Wrap.BLACK))

  m0 = rw.Material(base_color=(1.0, 1.0, 1.0)).with_texture(Slot.BASE_COLOR, TextureRef(t_const))
  m1 = rw.Material(base_color=(1.0, 1.0, 1.0)).with_texture(Slot.BASE_COLOR, TextureRef(t_varied))
  m2 = rw.Material(base_color=(1.0, 1.0, 1.0)).with_texture(Slot.BASE_COLOR, TextureRef(t_border))
  mesh = b.add_mesh(QUAD, QUAD_TRIS, uvs=QUAD_UV)
  for mat in (m0, m1, m2):
    b.add_instance("mesh", mesh=mesh, material=b.add_material(mat))

  rayw_path = tmp_path / "folded.rayw"
  built = b.build(rayw_path, mips=True)
  assert built.meta.get("constant_images_folded") is True
  assert (int(built.images.width[0]), int(built.images.height[0]), int(built.images.levels[0])) == (1, 1, 1)
  assert (int(built.images.width[1]), int(built.images.height[1])) == (32, 32)
  assert (int(built.images.width[2]), int(built.images.height[2])) == (16, 16)
  assert built.images.level(0, 0).shape == (1, 1, 4)
  np.testing.assert_array_equal(built.images.level(0, 0)[0, 0], [180, 90, 45, 255])

  loaded = rw.Scene.load(rayw_path)
  orig_level = type(loaded.images).level
  touched: list[int] = []

  def guarded_level(self: object, i: int, level: int = 0) -> np.ndarray:
    touched.append(i)
    return orig_level(self, i, level)  # type: ignore[arg-type]

  monkeypatch.setattr(type(loaded.images), "level", guarded_level)
  cache: dict[int, np.ndarray | None] = {}
  # Non-1x1 varied image must return None in O(1) without touching `images.level()`!
  assert tex_pool.constant_image_texel(loaded, 1, cache) is None
  assert 1 not in touched
  # Folded 1x1 image resolves directly to its (1, 1, 4) RGBA texel.
  px0 = tex_pool.constant_image_texel(loaded, 0, cache)
  assert px0 is not None and px0.shape == (1, 1, 4)
  np.testing.assert_array_equal(px0[0, 0], [180, 90, 45, 255])

  # Restore level and confirm upload folds m0 (constant), keeps m1 (varied) & m2 (BORDER).
  monkeypatch.setattr(type(loaded.images), "level", orig_level)
  gpu = rw.upload(loaded, "cpu")
  texids = gpu.tables["material.texture"].numpy()[0, :, int(TexRole.RGB)]
  assert int(texids[0]) == -1
  assert int(texids[1]) >= 1
  assert int(texids[2]) >= 1


# ---------------------------------------------------------------------------------------------
# 2. Morton pre-reordering `.rayw` flag skip + single `split_transforms` + precomputed metadata
# ---------------------------------------------------------------------------------------------


def test_rayw_morton_preordered_and_warm_upload_skips_reorder_and_duplicate_svd(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`.rayw` build pre-reorders meshes with Morton Z-order, stores `mesh_radii` & `mesh_digests`,
  and warm `rw.upload()` skips `morton_reorder_meshes()` and runs `split_transforms()` only once."""
  pts, tris, nrm, uv = _uv_sphere(16)
  rng = np.random.default_rng(7)
  shuffled_tris = tris[rng.permutation(len(tris))]

  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  mesh = b.add_mesh(pts, shuffled_tris, normals=nrm, uvs=uv)
  b.add_instance("mesh", mesh=mesh, material=mat, xform=np.c_[np.diag(np.array([2.0, 2.0, 2.0], np.float32)), [1.0, 0.0, 0.0]])
  rayw_path = tmp_path / "morton.rayw"
  built = b.build(rayw_path)

  assert built.meta.get("morton_reordered") is True
  assert isinstance(built.meta.get("mesh_radii"), list) and len(built.meta["mesh_radii"]) == 1
  assert isinstance(built.meta.get("mesh_digests"), dict)
  assert set(built.meta["mesh_digests"]) == {"points", "tris"}

  # Verify Morton locality improved vs shuffled input.
  c_before = (pts[shuffled_tris[:, 0]] + pts[shuffled_tris[:, 1]] + pts[shuffled_tris[:, 2]]) / 3.0
  p_after, t_after = built.meshes.points, built.meshes.tris
  c_after = (p_after[t_after[:, 0]] + p_after[t_after[:, 1]] + p_after[t_after[:, 2]]) / 3.0
  assert float(np.linalg.norm(np.diff(c_after, axis=0), axis=1).mean()) < 0.25 * float(
    np.linalg.norm(np.diff(c_before, axis=0), axis=1).mean()
  )

  # On warm upload: morton_reorder_meshes MUST NOT run, and split_transforms MUST run only once.
  loaded = rw.Scene.load(rayw_path)
  monkeypatch.setattr(mesh_upload, "morton_reorder_meshes", lambda *a, **kw: pytest.fail("should skip Morton on warm .rayw"))
  svd_calls = 0
  orig_split = mesh_upload.split_transforms

  def counted_split(xform: np.ndarray) -> mesh_upload.Transforms:
    nonlocal svd_calls
    svd_calls += 1
    return orig_split(xform)

  monkeypatch.setattr(mesh_upload, "split_transforms", counted_split)
  gpu = rw.upload(loaded, "cpu", options=rw.SceneOptions(morton_reorder=True))
  assert svd_calls == 1
  expected_r = float(np.sqrt((pts.astype(np.float64) ** 2).sum(axis=1).max())) * 2.0
  np.testing.assert_allclose(gpu.bound_radius[0], expected_r, rtol=1e-5)
  assert bake_cache._registered(gpu.meshes.vert) == built.meta["mesh_digests"]["points"]
  assert bake_cache._registered(gpu.meshes.face) == built.meta["mesh_digests"]["tris"]


# ---------------------------------------------------------------------------------------------
# 3. 16-bit sRGB LUT exact parity
# ---------------------------------------------------------------------------------------------


def test_srgb_16bit_lut_exact_parity() -> None:
  """The shared 65,536-entry uint8 sRGB LUT matches the exact IEC 61966-2-1 float64 formula with
  0 error on all 65,536 grid points and exact 0-error round-trip for all 256 8-bit sRGB codes."""
  grid = np.linspace(0.0, 1.0, 65536, dtype=np.float64)
  exact_s = np.where(grid <= 0.0031308, grid * 12.92, 1.055 * np.power(np.maximum(grid, 0.0031308), 1.0 / 2.4) - 0.055)
  ref = (exact_s * 255.0 + 0.5).astype(np.uint8)
  got = mips.linear_to_srgb_u8(grid)
  np.testing.assert_array_equal(got, ref)
  got_f32 = mips.linear_to_srgb_u8(grid.astype(np.float32))
  assert int(np.max(np.abs(got_f32.astype(np.int32) - ref.astype(np.int32)))) == 0
  # Exact round-trip of every 8-bit sRGB code through SRGB_TO_LINEAR -> linear_to_srgb_u8.
  codes = np.arange(256).astype(np.uint8)
  np.testing.assert_array_equal(mips.linear_to_srgb_u8(mips.SRGB_TO_LINEAR), codes)
  # `textures.formats.encode_srgb8` matches `mips.linear_to_srgb_u8` identically.
  rgb = np.stack([mips.SRGB_TO_LINEAR, mips.SRGB_TO_LINEAR, mips.SRGB_TO_LINEAR, np.linspace(0, 1, 256, dtype=np.float32)], -1)
  encoded = tex_formats.encode_srgb8(rgb[None], lambda c: c < 3)[0]
  np.testing.assert_array_equal(encoded[:, 0], codes)
  np.testing.assert_array_equal(encoded[:, 3], codes)


# ---------------------------------------------------------------------------------------------
# 4. Reusable pinned Staging pool & single sRGB CUtexObject creation
# ---------------------------------------------------------------------------------------------


def test_staging_pool_reuses_caps_oversized_and_clears(monkeypatch: pytest.MonkeyPatch) -> None:
  """Process-level `Staging` pool reuses idle instances per device, drops oversized buffers above
  `_MAX_CACHED_SLOT_BYTES`, and frees all buffers on `clear_staging_pool()`."""
  tex_uploader.clear_staging_pool()
  dev = wp.get_device("cpu")
  s1 = tex_uploader.acquire_staging(2, dev)
  s1._buffers[0] = wp.empty(1024, dtype=wp.uint8, device="cpu")
  s1._buffers[1] = wp.empty(tex_uploader._MAX_CACHED_SLOT_BYTES + 4096, dtype=wp.uint8, device="cpu")
  tex_uploader.release_staging(s1)

  s2 = tex_uploader.acquire_staging(2, dev)
  assert s2 is s1
  assert s2._buffers[0] is not None and s2._buffers[0].shape[0] == 1024
  assert s2._buffers[1] is None  # oversized slot dropped on return
  tex_uploader.release_staging(s2)

  tex_uploader.clear_staging_pool()
  assert s1._buffers == [None, None]
  s3 = tex_uploader.acquire_staging(2, dev)
  assert s3 is not s1
  tex_uploader.clear_staging_pool()


def test_mip_texture_srgb8_creates_single_cuda_tex_object(monkeypatch: pytest.MonkeyPatch) -> None:
  """`MipTexture2D(srgb8=True)` on CUDA creates the sRGB `CUtexObject` ONCE (with `CU_TRSF_SRGB`)
  without invoking Warp's linear create-then-destroy path, and releases it and its array through
  Warp's own release (deferred by Warp during a CUDA graph capture)."""
  calls: list[tuple[str, int]] = []

  class _FakeDriver:
    def cuMipmappedArrayCreate(self, out_ptr: ctypes.c_void_p | int, _desc: object, nlevel: int) -> int:
      ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x1111
      calls.append(("cuMipmappedArrayCreate", nlevel))
      return 0

    def cuMipmappedArrayGetLevel(self, out_ptr: ctypes.c_void_p | int, _arr: object, level: int) -> int:
      ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x2000 + level
      return 0

    def cuMemcpy2DAsync_v2(self, _cp: object, _stream: object) -> int:
      calls.append(("cuMemcpy2DAsync_v2", 1))
      return 0

    def cuTexObjectCreate(self, out_ptr: ctypes.c_void_p | int, _res: object, tex_ptr: ctypes.c_void_p | int, _view: object) -> int:
      tex_desc = ctypes.cast(tex_ptr, ctypes.POINTER(tex_uploader._TextureDesc)).contents
      calls.append(("cuTexObjectCreate", int(tex_desc.flags)))
      ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint64)).contents.value = 0x9999
      return 0

    def cuTexObjectDestroy(self, handle: ctypes.c_uint64 | int) -> int:
      val = handle.value if isinstance(handle, ctypes.c_uint64) else handle
      calls.append(("cuTexObjectDestroy", val))
      return 0

    def cuMipmappedArrayDestroy(self, handle: ctypes.c_void_p | int) -> int:
      val = handle.value if isinstance(handle, ctypes.c_void_p) else handle
      calls.append(("cuMipmappedArrayDestroy", val or 0))
      return 0

  class _NullGuard:
    def __enter__(self) -> None:
      return None

    def __exit__(self, *_: object) -> None:
      return None

  released: list[tuple[object, ...]] = []
  core = SimpleNamespace(
    wp_texture_object_destroy_device=lambda ctx, handle: released.append(("tex", ctx, handle)),
    wp_texture_destroy_device=lambda ctx, handle, mipmapped: released.append(("array", ctx, handle, mipmapped)),
  )
  fake_dev = SimpleNamespace(is_cuda=True, context=0x77, context_guard=_NullGuard())
  monkeypatch.setattr(tex_uploader, "_driver", _FakeDriver)
  monkeypatch.setattr(tex_uploader, "warp_runtime", lambda **_: SimpleNamespace(core=core))
  monkeypatch.setattr(tex_uploader, "stream_handle", lambda _s: 0)
  monkeypatch.setattr(wp, "get_stream", lambda _d: None)

  lv0 = np.full((4, 4, 4), 128, dtype=np.uint8)
  lv1 = np.full((2, 2, 4), 128, dtype=np.uint8)
  lv2 = np.full((1, 1, 4), 128, dtype=np.uint8)
  tex = tex_uploader.MipTexture2D(
    [lv0, lv1, lv2],
    address=(wp.TextureAddressMode.WRAP, wp.TextureAddressMode.WRAP),
    device=fake_dev,  # type: ignore[arg-type]
    srgb8=True,
  )
  tex_creates = [c for c in calls if c[0] == "cuTexObjectCreate"]
  assert len(tex_creates) == 1
  assert (tex_creates[0][1] & tex_uploader._TRSF_SRGB) != 0
  assert tex._tex_handle == 0x9999
  tex.__del__()
  assert released == [("tex", 0x77, 0x9999), ("array", 0x77, 0x1111, True)]
  assert not [c for c in calls if c[0] in ("cuTexObjectDestroy", "cuMipmappedArrayDestroy")]


# ---------------------------------------------------------------------------------------------
# 5. Lock-free USDZ `os.pread` parity + pre-decode byte-hash deduplication
# ---------------------------------------------------------------------------------------------


def test_usdz_lockfree_pread_parallel_parity_and_deflated_fallback(tmp_path: Path) -> None:
  """`ZIP_STORED` USDZ members (including local extra alignment bytes) read identically via
  lock-free parallel `os.pread`, while `ZIP_DEFLATED` members fall back cleanly to `zip.open`."""
  rng = np.random.default_rng(99)
  payloads = {f"tex/img_{i}.bin": rng.bytes(4096 + i * 137) for i in range(16)}
  compressed_data = b"compressed-entry-" * 500
  pkg = tmp_path / "assets.usdz"
  with zipfile.ZipFile(pkg, "w") as zf:
    for name, data in payloads.items():
      info = zipfile.ZipInfo(name)
      info.compress_type = zipfile.ZIP_STORED
      # Mimic USDZ 64-byte alignment extra field in the local header.
      info.extra = struct.pack("<HH", 0x1986, 12) + b"\x00" * 12
      zf.writestr(info, data)
    zf.writestr("notes/compressed.txt", compressed_data, compress_type=zipfile.ZIP_DEFLATED)

  files.close_archives()
  try:

    def read_one(item: tuple[str, bytes]) -> None:
      name, expected = item
      p = f"{pkg}[{name}]"
      assert files.read(p) == expected
      assert files.read(p, limit=64) == expected[:64]
      assert files.read(p, limit=0) == b""

    with concurrent.futures.ThreadPoolExecutor(16) as pool:
      list(pool.map(read_one, list(payloads.items()) * 3))
    # Compressed entry fallback matches too.
    assert files.read(f"{pkg}[notes/compressed.txt]") == compressed_data
    assert files.read(f"{pkg}[notes/compressed.txt]", limit=32) == compressed_data[:32]
  finally:
    files.close_archives()


def test_predecode_byte_hash_deduplication_decodes_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Four distinct file paths with identical compressed PNG bytes decode only once, share one
  blob offset without post-write compaction moves, and read back identically."""
  Image = pytest.importorskip("PIL.Image")
  rng = np.random.default_rng(314)
  pixels = rng.integers(0, 256, (16, 16, 4), dtype=np.uint8)
  p0 = tmp_path / "copy0.png"
  Image.fromarray(pixels).save(p0)
  raw = p0.read_bytes()
  paths = [p0]
  for k in range(1, 4):
    pk = tmp_path / f"copy{k}.png"
    pk.write_bytes(raw)
    paths.append(pk)

  # Disable ahead decoding so decode_all's pre-decode dedup is exercised directly.
  monkeypatch.setattr(blob, "AHEAD_BYTES", 0)
  decode_calls: list[str] = []
  orig_decode = blob.decode_base

  def counted_decode(src: object, *args: object, **kwargs: object) -> tuple[np.ndarray, str]:
    decode_calls.append(getattr(src, "path", ""))
    return orig_decode(src, *args, **kwargs)  # type: ignore[arg-type]

  monkeypatch.setattr(blob, "decode_base", counted_decode)
  b = rw.SceneBuilder()
  ids = [b.add_image(p) for p in paths]
  scene = b.build(tmp_path / "dedup.rayw", mips=True)
  assert len(decode_calls) == 1
  offsets = [int(scene.images.offset[i]) for i in ids]
  assert len(set(offsets)) == 1
  for i in ids:
    np.testing.assert_array_equal(scene.images.level(i, 0), pixels)


# ---------------------------------------------------------------------------------------------
# 6. Zero-D2H `gi_key()` & direct warm `CubeTexture` restore parity
# ---------------------------------------------------------------------------------------------


def test_gi_warm_cube_texture_restore_skips_dilation_and_matches_bit_exact(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Warm GI bake cache hits restore `cube_texels` directly without re-running `vol.refresh()`
  (34 dilation/settle passes), matching the cold-baked HDR render bit-exact, while uploaded scene
  tables stay registered for zero-D2H `gi_key()` hashing."""
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path))
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.75, 0.7, 0.65), specular_roughness=0.8))
  b.add_instance("plane", material=mat, size=(3.0, 3.0, 0.0))
  b.add_instance("mesh", mesh=b.add_mesh(QUAD, QUAD_TRIS, uvs=QUAD_UV), material=mat, xform=np.c_[np.eye(3), [0.0, 0.0, 1.0]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=500.0, radius=0.05, xform=np.c_[np.eye(3), [0.0, 0.0, 2.0]]))
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.6))
  host = b.build()

  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    environment=rw.settings.Environment(enabled=True),
    gi=rw.settings.GI(enabled=True, max_probes=16, rays=16, bake_updates=2),
    performance=rw.settings.Performance(traversal="software"),
  )

  # Cold bake: writes `cube_texels` into the GI cache entry.
  with wp.ScopedDevice("cpu"):
    gpu1 = rw.upload(host, "cpu")
    # Verify uploaded immutable tables are registered in bake_cache (zero D2H on gi_key).
    assert bake_cache._registered(gpu1.texture_array) is not None
    assert bake_cache._registered(gpu1.tex_size) is not None
    assert bake_cache._registered(gpu1.tex_layout) is not None
    assert bake_cache._registered(gpu1.instance_type) is not None
    assert bake_cache._registered(gpu1.tables["material.base_color"]) is not None
    assert bake_cache._registered(gpu1.tables["material.texture"]) is not None
    r1 = rw.Renderer(gpu1, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(12, 12), settings=settings)
    try:
      r1.camera_pose.assign(np.array([[[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
      r1.render(seed=1)
      hdr_cold = required(r1.outputs.hdr).numpy()[0, 0].copy()
    finally:
      r1.close()

  # Verify the saved cache entry contains `cube_texels`.
  npz_files = list((tmp_path / "bakes" / "gi").glob("*.npz"))
  assert len(npz_files) == 1
  with np.load(npz_files[0]) as z:
    assert "cube_texels" in z.files

  # Warm restore: monkeypatch `CubeTexture.finish` and `ProbeVolume.refresh` to fail if called!
  from raywarp.core.shade.gi.cube import CubeTexture
  from raywarp.core.shade.gi.volume import ProbeVolume

  monkeypatch.setattr(CubeTexture, "finish", lambda *a, **kw: pytest.fail("warm restore must skip 34 dilation/settle passes"))
  monkeypatch.setattr(ProbeVolume, "refresh", lambda *a, **kw: pytest.fail("warm restore must skip ProbeVolume.refresh"))

  with wp.ScopedDevice("cpu"):
    gpu2 = rw.upload(host, "cpu")
    r2 = rw.Renderer(gpu2, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(12, 12), settings=settings)
    try:
      r2.camera_pose.assign(np.array([[[0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
      r2.render(seed=1)
      hdr_warm = required(r2.outputs.hdr).numpy()[0, 0].copy()
    finally:
      r2.close()

  np.testing.assert_array_equal(hdr_warm, hdr_cold)


# ---------------------------------------------------------------------------------------------
# 7. OpenUSD collection bindings batching & vectorized `viewer.camera.bounds`
# ---------------------------------------------------------------------------------------------


def test_usd_collection_binding_batch_resolution(tmp_path: Path) -> None:
  """Collection-based material bindings resolve identically via batched C++
  `ComputeBoundMaterials` in `Gprims.precompute_bindings`."""
  pytest.importorskip("pxr")
  from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

  import raywarp.formats.usd as rw_usd

  stage = Usd.Stage.CreateNew(str(tmp_path / "coll.usda"))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  root = UsdGeom.Xform.Define(stage, "/World").GetPrim()
  m_red = UsdShade.Material.Define(stage, "/Looks/Red")
  s_red = UsdShade.Shader.Define(stage, "/Looks/Red/S")
  s_red.CreateIdAttr("UsdPreviewSurface")
  s_red.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.9, 0.1, 0.1))
  m_red.CreateSurfaceOutput().ConnectToSource(s_red.ConnectableAPI(), "surface")

  grp = UsdGeom.Xform.Define(stage, "/World/Group").GetPrim()
  for k in range(3):
    q = UsdGeom.Mesh.Define(stage, f"/World/Group/Q{k}")
    q.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    q.CreateFaceVertexCountsAttr([4])
    q.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
  coll = Usd.CollectionAPI.Apply(root, "red_things")
  coll.CreateIncludesRel().AddTarget(grp.GetPath())
  UsdShade.MaterialBindingAPI.Apply(root).Bind(coll, m_red, "red_bind")
  stage.Save()

  scene = rw_usd.read(stage).build()
  assert scene.ninstance == 3
  for i in range(3):
    mid = int(scene.instances.material[i])
    assert mid >= 0
    np.testing.assert_allclose(scene.materials.base_color[mid], [0.9, 0.1, 0.1], atol=1e-5)


def test_viewer_camera_bounds_vectorized_matches_scalar() -> None:
  """Vectorized `viewer.camera.bounds` matches per-instance scalar reference across all kinds."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material())
  mesh = b.add_mesh(QUAD * 2.0, QUAD_TRIS)
  b.add_instance("plane", material=mat, size=(10.0, 10.0, 0.0))  # excluded
  b.add_instance("mesh", mesh=mesh, material=mat, xform=np.c_[np.diag(np.array([1.5, 0.5, 2.0])), [3.0, -2.0, 1.0]])
  b.add_instance("box", material=mat, size=(0.5, 1.0, 2.0), xform=np.c_[np.eye(3), [-4.0, 1.0, 0.5]])
  b.add_instance("sphere", material=mat, size=(0.75, 0.0, 0.0), xform=np.c_[np.eye(3), [0.0, 5.0, -1.0]])
  b.add_instance("cylinder", material=mat, size=(0.3, 1.2, 0.0), xform=np.c_[np.eye(3), [2.0, 2.0, 3.0]])
  b.add_instance("capsule", material=mat, size=(0.25, 0.8, 0.0), xform=np.c_[np.eye(3), [-1.0, -4.0, 2.0]])
  host = b.build()

  got = viewer_camera.bounds(host)
  assert got is not None
  # Scalar reference
  lows, highs = [], []
  inst = host.instances
  for kind, size, mid, matrix in zip(inst.kind, inst.size, inst.mesh, inst.xform, strict=True):
    if kind == rw.scene.InstanceKind.PLANE:
      continue
    if mid >= 0:
      box = host.meshes.aabb[mid]
      c, h = (box[0] + box[1]) * 0.5, (box[1] - box[0]) * 0.5
    else:
      c, h = np.zeros(3), viewer_camera.primitive_half(int(kind), size)
    lows.append(matrix[:, :3] @ c + matrix[:, 3] - np.abs(matrix[:, :3]) @ h)
    highs.append(matrix[:, :3] @ c + matrix[:, 3] + np.abs(matrix[:, :3]) @ h)
  np.testing.assert_allclose(got[0], np.min(lows, axis=0), atol=1e-6)
  np.testing.assert_allclose(got[1], np.max(highs, axis=0), atol=1e-6)
