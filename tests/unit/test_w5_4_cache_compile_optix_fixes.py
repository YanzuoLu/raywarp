"""Wave-5 Lane 4 (`W5-4`) unit tests: kernel cache, compile-time slashing, warmup, prune,
bake_cache, resolve zero-sync, pinned D2H, and Audit-2 OptiX P0/P1 fixes."""

from __future__ import annotations

import gc
import hashlib
import inspect
import os
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from warp._src import context as warp_context

import raywarp as rw
from raywarp.cache import code_version, prune
from raywarp.cli import warmup as cli_warmup
from raywarp.core.build.kernel_cache import kernel_code, local_cache, module_hash, store
from raywarp.core.build.variants import resolve
from raywarp.core.pipeline import warmup as pipeline_warmup
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.platform import device as device_lib
from raywarp.core.trace.optix import dispatch
from raywarp.core.trace.optix import modules as optix_modules
from raywarp.core.trace.optix import pipeline as optix_pipeline
from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs
from raywarp.scene import Camera, InstanceKind, Light, Material, SceneBuilder


def _tx(pos: tuple[float, float, float]) -> np.ndarray:
  m = np.zeros((3, 4), dtype=np.float32)
  m[0, 0] = m[1, 1] = m[2, 2] = 1.0
  m[:, 3] = pos
  return m


def _look_xform(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  fwd = t - e
  fwd /= np.linalg.norm(fwd)
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right /= np.linalg.norm(right)
  up = np.cross(right, fwd)
  m = np.zeros((3, 4), dtype=np.float32)
  m[:, 0], m[:, 1], m[:, 2], m[:, 3] = right, up, -fwd, e
  return m


def _scene_with_lights(nlight: int) -> rw.Scene:
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.6, 0.6, 0.6), specular_roughness=0.7))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_floor)
  for k in range(nlight):
    b.add_light(Light.point((float(k) * 0.5 - 1.0, -1.0, 2.5), intensity=20.0))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.5), (0.0, 0.0, 0.5)), focal_length=24.0))
  return b.build()


# ---------------------------------------------------------------------------
# 1. Kernel code: AST-normalized scoped digests, dead Reach removed, post excluded
# ---------------------------------------------------------------------------


def test_kernel_code_scopes_exclude_post_and_dead_reach_removed() -> None:
  assert not hasattr(kernel_code, "Reach")
  assert not hasattr(kernel_code, "units")
  assert not hasattr(kernel_code, "scope")
  assert not hasattr(kernel_code, "digest")

  all_srcs = set(kernel_code.sources("all"))
  for excluded in ("bloom.py", "auto.py", "history.py", "deferred.py", "dof.py", "sss.py", "lut.py"):
    assert not any(k.endswith(excluded) for k in all_srcs), f"{excluded} must not bust OptiX PTX"

  thin_srcs = set(kernel_code.sources("thin"))
  fast_srcs = set(kernel_code.sources("fast"))
  rich_srcs = set(kernel_code.sources("rich"))
  assert not any(k.endswith("thin_fast_programs.py") for k in thin_srcs)
  assert not any(k.endswith("thin_fast_rich_programs.py") for k in thin_srcs)
  assert not any(k.endswith("thin_fast_rich_programs.py") for k in fast_srcs)
  assert any(k.endswith("thin_fast_rich_programs.py") for k in rich_srcs)
  for scope_srcs in (thin_srcs, fast_srcs, rich_srcs):
    for wf in ("wf_primary.py", "wf_secondary.py", "wf_finalize.py", "wf_gi.py"):
      assert not any(k.endswith(wf) for k in scope_srcs)

  d_thin = kernel_code.program_digest("thin")
  d_fast = kernel_code.program_digest("fast")
  d_rich = kernel_code.program_digest("rich")
  assert len({d_thin, d_fast, d_rich}) == 3
  assert thin_fast_programs.optix_device_source_digest("fast") == d_fast
  assert thin_fast_programs.optix_device_source_digest("rich") == d_rich


def test_ast_normalized_digest_ignores_comments() -> None:
  src_a = b"def foo(x: int) -> int:\n  return x + 1\n"
  src_b = b'"""Docstring edit."""\ndef foo(x: int) -> int:\n  # Comment edit\n  return x + 1\n\n'
  src_c = b"def foo(x: int) -> int:\n  return x + 2\n"
  assert code_version.code_digest([("m.py", src_a)]) == code_version.code_digest([("m.py", src_b)])
  assert code_version.code_digest([("m.py", src_a)]) != code_version.code_digest([("m.py", src_c)])


# ---------------------------------------------------------------------------
# 2. module_hash: transitive callee overload invalidation
# ---------------------------------------------------------------------------


def test_module_hash_invalidates_caller_when_transitive_callee_gains_overload() -> None:
  module_hash.install()
  mod_a = wp.Module("rw_test_w5_4_trans_a", None)
  mod_b = wp.Module("rw_test_w5_4_trans_b", None)

  @wp.func(module=mod_a)
  def _w5_4_leaf(x: float) -> float:
    return x + 1.0

  @wp.func(module=mod_a)
  def _w5_4_mid(x: float) -> float:
    return _w5_4_leaf(x) * 2.0

  @wp.kernel(module=mod_b)
  def _w5_4_top(out: wp.array[float]):
    out[0] = _w5_4_mid(1.0)

  opts = {"enable_backward": False}
  h_before = warp_context.ModuleHasher([_w5_4_top], opts).hash

  # Add a new overload to the transitive leaf callee without touching `_w5_4_mid` or `_w5_4_top`.
  @wp.func(module=mod_a)
  def _w5_4_leaf(x: int) -> int:
    return x + 3

  h_memo_after = warp_context.ModuleHasher([_w5_4_top], opts).hash
  # Verify exact match with Warp's unmemoized hasher.
  orig = warp_context.ModuleHasher.hash_function
  try:
    warp_context.ModuleHasher.hash_function = module_hash._WARP_HASH_FUNCTION  # noqa: SLF001
    h_warp_after = warp_context.ModuleHasher([_w5_4_top], opts).hash
  finally:
    warp_context.ModuleHasher.hash_function = orig

  assert h_memo_after == h_warp_after
  assert h_memo_after != h_before


# ---------------------------------------------------------------------------
# 3. store.py: stale local files.json re-downloads automatically
# ---------------------------------------------------------------------------


def test_store_listing_redownloads_stale_files_json(tmp_path: Path) -> None:
  remote = tmp_path / "remote"
  local = tmp_path / "local"
  remote.mkdir()
  local.mkdir()
  (remote / "a.bin").write_bytes(b"hello")
  valid_bytes = store.Listing.of(remote)
  expected_sha = hashlib.sha256(valid_bytes).hexdigest()
  (remote / store.FILES).write_bytes(valid_bytes)

  # Pre-populate a stale local files.json with mismatched sha256.
  (local / store.FILES).write_bytes(b'{"files": {"stale": ["00", 1]}}')
  lst = store.listing(local, remote.as_uri(), expected_sha)
  assert "a.bin" in lst.files
  assert hashlib.sha256((local / store.FILES).read_bytes()).hexdigest() == expected_sha


# ---------------------------------------------------------------------------
# 4. optix/pipeline.py: lock preservation, concurrent FileNotFoundError, daemon thread
# ---------------------------------------------------------------------------


def test_optix_pipeline_store_preserves_lock_and_tolerates_missing(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setattr(optix_pipeline, "MAX_CACHED_PTX", 2)
  ptx_dir = tmp_path / "ptx"
  ptx_dir.mkdir()
  old_ptx = ptx_dir / "old0.ptx"
  old_json = ptx_dir / "old0.json"
  old_lock = ptx_dir / "old0.lock"
  old_ptx.write_bytes(b".version 8.0\n}")
  old_json.write_text('{"code":"x"}')
  old_lock.write_bytes(b"")
  os.utime(old_ptx, (1000.0, 1000.0))

  mid_ptx = ptx_dir / "mid1.ptx"
  mid_ptx.write_bytes(b".version 8.0\n}")
  os.utime(mid_ptx, (2000.0, 2000.0))

  new_ptx = ptx_dir / "new2.ptx"
  optix_pipeline._store(new_ptx, b".version 8.0\n}", code_version="cv_test")  # noqa: SLF001

  assert not old_ptx.exists()
  assert not old_json.exists()
  assert old_lock.exists(), ".lock file must NEVER be unlinked (breaks POSIX flock)"
  assert optix_pipeline._read(new_ptx, code_version="cv_test") == b".version 8.0\n}"  # noqa: SLF001
  assert optix_pipeline._read(new_ptx, code_version="other_cv") is None  # noqa: SLF001

  # Simulate concurrent unlink racing between glob() and stat() inside _store().
  orig_stat = Path.stat
  raced = [False]

  def flaky_stat(self: Path, *args, **kwargs):
    if self.name == "mid1.ptx" and not raced[0]:
      raced[0] = True
      raise FileNotFoundError(self)
    return orig_stat(self, *args, **kwargs)

  monkeypatch.setattr(Path, "stat", flaky_stat)
  optix_pipeline._store(ptx_dir / "new3.ptx", b".version 8.0\n}", code_version="cv_test")  # noqa: SLF001
  assert raced[0]


def test_ptx_compile_uses_daemon_thread_and_cleans_up_on_error(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path))

  def bad_build() -> wp.Module:
    return wp.Module("rw_test_bad_ptx", None)

  monkeypatch.setattr(
    optix_pipeline.wp,
    "compile_aot_module",
    lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
  )
  job = optix_pipeline.PtxCompile(bad_build, 89, "bad_key_w5_4", code_version="v1")
  assert job._thread is None or job._thread.daemon  # noqa: SLF001
  with pytest.raises(RuntimeError, match="boom"):
    job.result()
  assert job._thread is None  # noqa: SLF001
  job.join()  # idempotent after failure


# ---------------------------------------------------------------------------
# 5. local_cache, cache/prune, cache/code_version, optix/modules weak locks
# ---------------------------------------------------------------------------


def test_local_cache_expanduser_and_prune_mdl_code_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv(local_cache.OPTIX_CACHE_ENV, "~/optix_w5_4_test")
  resolved = local_cache.optix_cache_dir(tmp_path)
  assert "~" not in str(resolved)
  assert resolved == Path("~/optix_w5_4_test").expanduser()

  mdl = tmp_path / "mdl" / "a.npy"
  mdl.parent.mkdir(parents=True)
  mdl.write_bytes(b"1" * 100)
  os.utime(mdl, (1000.0, 1000.0))
  memo = tmp_path / "code-digests-ast-1-py313.json"
  memo.write_bytes(b"{}" * 50)
  os.utime(memo, (2000.0, 2000.0))

  done = prune.prune(0, tmp_path)
  assert done.removed == 2
  assert not mdl.exists() and not memo.exists()


def test_code_version_memo_bounds_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path))
  monkeypatch.setattr(code_version, "_MAX_MEMO_ENTRIES", 4)
  memo = code_version._Memo("test-cap", lambda b: b.decode(), lambda v: isinstance(v, str))  # noqa: SLF001
  for i in range(10):
    memo.get(f"item-{i}".encode())
  memo.save()
  assert len(memo.known) == 4


def test_optix_modules_creating_locks_are_weak() -> None:
  with optix_modules._exclusive("w5_4_ephemeral_digest", None):  # noqa: SLF001
    assert "w5_4_ephemeral_digest" in optix_modules._CREATING  # noqa: SLF001
  gc.collect()
  assert "w5_4_ephemeral_digest" not in optix_modules._CREATING  # noqa: SLF001


# ---------------------------------------------------------------------------
# 6. bake_cache: narrow CODE_PACKAGES + uint64 data vs handle hashing
# ---------------------------------------------------------------------------


def test_bake_cache_narrow_packages_and_uint64_data_hashing() -> None:
  assert "raywarp.core" not in bake_cache.CODE_PACKAGES
  assert "raywarp.core.shade" in bake_cache.CODE_PACKAGES
  assert "raywarp.core.trace" in bake_cache.CODE_PACKAGES

  @wp.struct
  class _LinkAndHandleStruct:
    light_link: wp.array1d[wp.uint64]
    mesh_bvh_id: wp.array1d[wp.uint64]

  s1 = _LinkAndHandleStruct()
  s1.light_link = wp.array([0x1], dtype=wp.uint64, device="cpu")
  s1.mesh_bvh_id = wp.array([111], dtype=wp.uint64, device="cpu")

  s2 = _LinkAndHandleStruct()
  s2.light_link = wp.array([0x1], dtype=wp.uint64, device="cpu")
  s2.mesh_bvh_id = wp.array([999], dtype=wp.uint64, device="cpu")  # handle change must NOT change digest

  s3 = _LinkAndHandleStruct()
  s3.light_link = wp.array([0x3], dtype=wp.uint64, device="cpu")  # data mask change MUST change digest
  s3.mesh_bvh_id = wp.array([111], dtype=wp.uint64, device="cpu")

  d1 = bake_cache.Digest("t", None).struct(s1).hexdigest()
  d2 = bake_cache.Digest("t", None).struct(s2).hexdigest()
  d3 = bake_cache.Digest("t", None).struct(s3).hexdigest()
  assert d1 == d2
  assert d1 != d3


# ---------------------------------------------------------------------------
# 7. resolve.py zero redundant host_copy + warmup completeness
# ---------------------------------------------------------------------------


def test_resolve_avoids_redundant_host_copy(monkeypatch: pytest.MonkeyPatch) -> None:
  sc = _scene_with_lights(2)
  gpu = rw.upload(sc, device="cpu")
  calls = [0]
  orig = resolve.host_copy

  def counted(a: wp.array) -> np.ndarray:
    calls[0] += 1
    return orig(a)

  monkeypatch.setattr(resolve, "host_copy", counted)
  r = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(16, 16),
    per_world=rw.PerWorld(material=["tex_variation"]),
    settings=rw.RenderSettings.fast(gi=rw.settings.GI(enabled=False)),
  )
  try:
    first_calls = calls[0]
    r.update_settings(**{"post.tone_mapper": "aces"})
    r.update_settings(**{"post.tone_mapper": "pbr_neutral"})
    assert calls[0] == first_calls, "repeated resolve_features must not re-run host_copy"
  finally:
    r.close()


def test_pipeline_warmup_includes_fxaa_tsr_decals_and_cli_warmup_uses_real_bounds() -> None:
  sc = _scene_with_lights(1)
  gpu = rw.upload(sc, device="cpu")
  # FXAA
  r_fxaa = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(16, 16),
    settings=rw.RenderSettings.fast(
      gi=rw.settings.GI(enabled=False),
      aa=rw.settings.AntiAliasing(mode="fxaa"),
      outputs=rw.Outputs.of("rgb", "depth"),
    ),
  )
  try:
    names = {k.key for k in pipeline_warmup._post_kernels(r_fxaa.context())}  # noqa: SLF001
    assert any("aa" in n or "fxaa" in n for n in names)
  finally:
    r_fxaa.close()

  # TSR
  r_tsr = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(32, 32),
    settings=rw.RenderSettings.balanced(
      gi=rw.settings.GI(enabled=False),
      aa=rw.settings.AntiAliasing(mode="taa", scale=0.5, tsr="analytic"),
    ),
  )
  try:
    names = {k.key for k in pipeline_warmup._post_kernels(r_tsr.context())}  # noqa: SLF001
    assert any("tsr" in n for n in names)
  finally:
    r_tsr.close()

  # Decals (when hdr + position + normal are enabled)
  r_dec = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(16, 16),
    settings=rw.RenderSettings.fast(
      gi=rw.settings.GI(enabled=False),
      outputs=rw.Outputs.of("rgb", "hdr", "position", "normal"),
    ),
  )
  try:
    names = {k.key for k in pipeline_warmup._post_kernels(r_dec.context())}  # noqa: SLF001
    assert any("decal" in n for n in names)
  finally:
    r_dec.close()

  # CLI warmup canonical bound entries must be non-empty.
  fast_b = cli_warmup._canonical_fast_bound()  # noqa: SLF001
  assert len(fast_b) > 0
  for kind in thin_fast_rich_programs.RICH_KINDS:
    assert len(cli_warmup._canonical_rich_bound(kind)) > 0  # noqa: SLF001


# ---------------------------------------------------------------------------
# 8. Pinned D2H helper + Audit-2 OptiX P0-4, P0-5, P1-8
# ---------------------------------------------------------------------------


def test_pinned_host_copy_cpu_exactness() -> None:
  arr_f = wp.array(np.arange(24, dtype=np.float32).reshape(4, 6), device="cpu")
  np.testing.assert_array_equal(device_lib.pinned_host_copy(arr_f), arr_f.numpy())
  arr_v = wp.array(np.arange(12, dtype=np.float32).reshape(4, 3), dtype=wp.vec3, device="cpu")
  np.testing.assert_array_equal(device_lib.pinned_host_copy(arr_v), arr_v.numpy())


def test_p0_5_shadows_max_casters_enforced_in_dispatch() -> None:
  sc6 = _scene_with_lights(6)
  gpu = rw.upload(sc6, device="cpu")
  # AR-3 Gate 1: budget <= 4 (`max_casters=2`) runs inline on OptiX (`fast`/`rich`), while
  # software inline still rejects `budget > 0`, and `budget > 4` (`max_casters=5`) routes to WF.
  r_bud = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(16, 16),
    settings=rw.RenderSettings.fast(gi=rw.settings.GI(enabled=False)).replace(
      {"shadows.max_casters": 2, "lighting.max_exact": None}
    ),
  )
  try:
    ctx = r_bud.context()
    assert ctx.effective.shadows and ctx.effective.budget == 2
    assert dispatch.inline_fast_tier(ctx, out_bits=ctx.buffers.layout.bits) == "fast"
    assert not dispatch.can_use_sw_inline_fast(ctx)
  finally:
    r_bud.close()

  # budget > 4 (`max_casters=5` on 6 casters) -> must route to Wavefront!
  r_over = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(16, 16),
    settings=rw.RenderSettings.fast(gi=rw.settings.GI(enabled=False)).replace(
      {"shadows.max_casters": 5, "lighting.max_exact": None}
    ),
  )
  try:
    ctx = r_over.context()
    assert ctx.effective.shadows and ctx.effective.budget == 5
    assert dispatch.inline_fast_tier(ctx, out_bits=ctx.buffers.layout.bits) == "none"
    assert not dispatch.can_use_sw_inline_fast(ctx)
  finally:
    r_over.close()

  # With max_casters=None -> eff.budget == 0 -> eligible for inline fast!
  r_unb = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(16, 16),
    settings=rw.RenderSettings.fast(gi=rw.settings.GI(enabled=False)).replace(
      {"shadows.max_casters": None, "lighting.max_exact": None}
    ),
  )
  try:
    ctx = r_unb.context()
    assert ctx.effective.budget == 0
    assert dispatch.inline_fast_tier(ctx, out_bits=ctx.buffers.layout.bits) == "fast"
    assert dispatch.can_use_sw_inline_fast(ctx)
  finally:
    r_unb.close()


def test_p0_4_p1_8_and_abi_ceiling_in_thin_fast_rich() -> None:
  src = inspect.getsource(thin_fast_rich_programs)
  # P0-4: horizon_fallback_point on hard s=1 area-light shadows.
  assert "if wp.dot(to_c, normal) <= 0.0:" in src
  # P1-8: hit_light_cap uses RICH_LIGHT_CAP_MAX (8) + light_ranking.rank_top (not clamped to 4).
  assert "wp.min(p.geo.rt.hit_light_cap, wp.static(RICH_LIGHT_CAP_MAX))" in src
  assert "r_top, r_ntop, r_rem, _r_nli, _r_wy, _r_ny = light_ranking.rank_top(" in src
  # P1-8: two-sided and curved panel reflection double-counting guard.
  assert "emits_toward = (not is_planar) or wp.dot(sh_origin - panel.pos, panel.dir) > 0.0" in src
  assert "wp.dot(prev_panel.dir, panel.dir) < -0.99" in src
  # ABI ceiling strictly <= 7,680 B.
  assert thin_fast_rich_programs.rich_params_size() <= 7680
  assert thin_fast_programs.fast_params_size() <= 7680
  # Glass compile slashing: static gate on soft shadow filter/compaction inside raygen_fast_glass.
  assert "wp.static((not is_spp) and (not is_glass))" in src
  # K003 lost ABBA 0/4 and must remain cleanly deleted (one code path).
  assert not hasattr(thin_fast_rich_programs, "make_filter_soft_shadows_and_motion")


def test_k007_bloom_bottom_turnaround_registered_and_cpu_safe() -> None:
  from raywarp.core.post.display import bloom as bloom_lib

  assert bloom_lib._bottom_turnaround in bloom_lib.PYRAMID_KERNELS  # noqa: SLF001
  rng = np.random.default_rng(11)
  hdr = wp.array(rng.uniform(0.0, 6.0, size=(2, 64, 64, 3)).astype(np.float32), dtype=wp.vec3, device="cpu")
  before = hdr.numpy().copy()
  bl = bloom_lib.Bloom("cpu", nworld=2, width=64, height=64)
  bl.apply(hdr, strength=0.2, threshold=1.0, knee=0.5)
  after = hdr.numpy()
  assert np.isfinite(after).all()
  assert float(np.mean(after - before)) > 0.01


def test_optix_fast_core_and_alpha_cuda_codegen_with_fast_coat_materials() -> None:
  """Guards `make_sample_maps` against referencing `Materials`-only fields (e.g. `surface_ext`)
  that `FastCoatMaterials` intentionally omits in `thin_fast` / `thin_fast_alpha` OptiX programs."""
  from warp._src.context import ModuleBuilder

  from raywarp.core.trace.optix.device import intrinsics, thin_fast_programs

  if intrinsics.include_dir() is None:
    pytest.skip("OptiX SDK headers not installed")
  for build in (thin_fast_programs.build_thin_fast, thin_fast_programs.build_thin_fast_alpha):
    mod = build()
    opts = mod.resolve_options(wp.config, block_dim=256)
    mb = ModuleBuilder(mod, opts | {"output_arch": None, "block_dim": 256})
    mb.codegen("cuda")
    assert len(mb.functions) > 100
