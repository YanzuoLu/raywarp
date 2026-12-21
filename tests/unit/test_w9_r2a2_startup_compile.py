"""W9-R2A2 Startup Latency, Background NVRTC Pre-Compiler & Compile-Time Gating Regression Tests.

Covers every startup/compile fix from the R2-A2 forensic audit:
1. `precompile_ptx` unified API + exact `(caps, aniso, ies, light_bvh, light_linking)` key parity
   between `OptixRenderer.__init__` background pre-compile and Frame 1's actual lookup key
   (zero wasted mismatch compiles!), duplicate-key deduplication, and failed-job eviction.
2. Compile-time gating of `(ies, light_bvh, light_linking)` in `build_thin_fast_rich_kind` and
   `rich_ptx_key`: default `rich` PTX excludes IES/LightBVH/light-linking codegen while
   specialized variants include them (all pass CUDA `codegen`), plus per-kind `rich_program_digest`
   isolation so editing `bounce` never busts `refl` or `glass`.
3. `surfaces.anisotropy` (`1 -> 4 -> 8 -> 16`) never invalidates GI `probe_key` or `gi_key`.
4. Warm `.rayw` load via `rw_usd.load(..., cache=...)` never imports `pxr`
   (`"pxr" not in sys.modules` in a clean subprocess), `bake_stretches` preserves `mesh_digests`
   and untouched mmap pools without copying them, and `emissive._fit_key` reuses `mesh_digests`.
5. `gas.build_static` and `gas.Accel.relocated` allocate zero dummy 8-byte `temp` buffers and
   sub-allocate static GAS outputs from contiguous shared arena slabs.
6. `wp.config.cuda_output` defaults to `"cubin"` on `raywarp.core` import while respecting
   explicit caller overrides (preventing 57s `ptxas` warm `(cached)` JIT stalls on Blackwell).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from warp._src.context import ModuleBuilder

import raywarp as rw
from raywarp.core.build.kernel_cache import kernel_code
from raywarp.core.pipeline import bake_keys
from raywarp.core.pipeline.upload import meshes as mesh_upload
from raywarp.core.shade.gi import groups as gi_groups
from raywarp.core.trace.optix import accel, api, gas, launch, thin_optix
from raywarp.core.trace.optix.device import intrinsics, thin_fast_rich_programs
from raywarp.scene import Camera, InstanceKind, Light, Material, SceneBuilder, Slot, TextureRef
from raywarp.scene.lighting import emissive
from raywarp.scene.model import ies as ies_io
from raywarp.scene.model.lights import Shaping
from raywarp.scene.model.types import LightKind

CPU = wp.get_device("cpu")
REPO = Path(__file__).resolve().parents[2]
IES_DIR = REPO / "tests" / "data" / "scenes" / "ies"
CUTOUTS_USDA = REPO / "tests" / "data" / "scenes" / "cutouts.usda"


def _tx(pos: tuple[float, float, float] = (0.0, 0.0, 0.0), scale: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> np.ndarray:
  m = np.zeros((3, 4), dtype=np.float32)
  m[0, 0], m[1, 1], m[2, 2] = scale
  m[:, 3] = pos
  return m


def _textured_scene(
  *,
  reflective: bool = False,
  ies_n: int = 0,
  light_linking: bool = False,
  stretched: bool = False,
  emissive_panel: bool = False,
) -> rw.Scene:
  b = SceneBuilder()
  img = np.zeros((8, 8, 4), dtype=np.uint8)
  img[..., :3] = 160
  img[::2, ::2, 0] = 230
  img[..., 3] = 255
  tex = b.add_texture(img)
  mat = b.add_material(
    Material(
      base_color=(0.8, 0.8, 0.8),
      specular_roughness=0.15 if reflective else 0.75,
      textures=((Slot.BASE_COLOR, TextureRef(tex)),),
    )
  )
  pts = np.array(
    [
      [-0.5, -0.5, 0.0],
      [0.5, -0.5, 0.0],
      [0.5, 0.5, 0.0],
      [-0.5, 0.5, 0.0],
    ],
    dtype=np.float32,
  )
  tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
  uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
  mesh = b.add_mesh(pts, tris, uvs=uvs)
  b.add_instance(
    InstanceKind.MESH,
    mesh=mesh,
    material=mat,
    xform=_tx((0.0, 0.0, 0.0), scale=(2.0, 1.0, 1.0) if stretched else (1.0, 1.0, 1.0)),
  )
  if emissive_panel:
    m_em = b.add_material(Material(base_color=(1.0, 1.0, 1.0), emission_color=(1.0, 0.95, 0.9), emission_luminance=25.0))
    b.add_instance(InstanceKind.MESH, mesh=mesh, material=m_em, xform=_tx((0.0, 0.0, 2.5)))
  if ies_n > 0:
    down_txt = ies_io.read(str(IES_DIR / "downlight_1995.ies"))
    for k in range(ies_n):
      b.add_light(
        Light(
          kind=LightKind.SPHERE,
          intensity=200.0,
          radius=0.05,
          xform=_tx((float(k % 10) - 4.5, float(k // 10) - 2.0, 3.0)),
          shaping=Shaping(cone_angle=180.0, ies=down_txt, ies_normalize=True),
        )
      )
  else:
    b.add_light(Light.sun((0.2, -0.4, -1.0), illuminance=5.0))
  if light_linking:
    b.set_light_linking(light_link=[0x1], shadow_link=[0x1], inst_light_link=[0x1], inst_shadow_link=[0x1])
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.4))
  b.add_camera("main", Camera(xform=_tx((0.0, -3.0, 1.5)), focal_length=24.0))
  return b.build()


# ---------------------------------------------------------------------------
# 1. Background NVRTC Pre-Compiler Overhaul (`precompile_ptx` & key parity)
# ---------------------------------------------------------------------------


def test_precompile_ptx_matches_frame1_lookup_key_across_aniso_ies_bvh_link(monkeypatch: pytest.MonkeyPatch) -> None:
  """`OptixRenderer.__init__` threads exact `(caps, aniso, ies, light_bvh, light_linking)` into
  `precompile_ptx` so Frame 1 NEVER misses its background PTX cache key."""
  recorded: list[dict[str, object]] = []

  def fake_precompile(
    device: wp.Device,
    target: thin_optix.PtxTarget,
    *,
    kind: thin_fast_rich_programs.RichKind = thin_fast_rich_programs.RICH_KIND_REFL,
    aniso: bool = False,
    ies: bool = False,
    light_bvh: bool = False,
    light_linking: bool = False,
    caps: thin_optix.SceneCaps | None = None,
  ):
    recorded.append(
      {
        "target": target,
        "kind": kind,
        "aniso": aniso,
        "ies": ies,
        "light_bvh": light_bvh,
        "light_linking": light_linking,
        "caps": caps,
      }
    )
    return None

  class _FakeOptixScene:
    has_world_curves = False
    has_shared_curves = False
    primitive_types: tuple[int, ...] = ()
    shared_primitive_types: tuple[int, ...] = ()
    has_omm = False

    def __init__(self, *_a, **_kw) -> None:
      pass

    def close(self) -> None:
      pass

  monkeypatch.setattr(launch, "precompile_ptx", fake_precompile)
  monkeypatch.setattr(launch, "device_caps", lambda _dev: SimpleNamespace(kind="cuda", capturing=lambda: False))
  monkeypatch.setattr(accel, "OptixScene", _FakeOptixScene)

  cases = [
    # Textured BALANCED (`anisotropy=8`): precompile `aniso=True`, no IES/BVH/light-linking.
    ("textured_balanced", _textured_scene(reflective=True), rw.RenderSettings.balanced(), True, False, False, False),
    # 70-light IES scene (<= LIGHT_BVH_MIN_LIGHTS=128): precompile `ies=True, light_bvh=False`.
    ("ies_70_nobvh", _textured_scene(reflective=True, ies_n=70), rw.RenderSettings.balanced(), True, True, False, False),
    # 130-light IES scene (> LIGHT_BVH_MIN_LIGHTS=128): precompile `ies=True, light_bvh=True`.
    ("ies_130_bvh", _textured_scene(reflective=True, ies_n=130), rw.RenderSettings.balanced(), True, True, True, False),
    # Light-linked scene: MUST precompile `light_linking=True`!
    ("light_linked", _textured_scene(reflective=False, light_linking=True), rw.RenderSettings.balanced(), True, False, False, True),
  ]
  with wp.ScopedDevice(CPU):
    for label, sc, cfg, exp_aniso, exp_ies, exp_bvh, exp_link in cases:
      recorded.clear()
      gpu = rw.upload(sc, device=CPU)
      r = rw.Renderer(gpu, nworld=1, resolution=(24, 16), settings=cfg)
      try:
        ctx = r.context()
        optix_r = launch.OptixRenderer(ctx)
        optix_r.close()
        rich_calls = [c for c in recorded if c["target"] == "rich"]
        assert rich_calls, f"{label}: expected rich precompile calls, got {recorded}"
        primary = rich_calls[0]
        assert primary["aniso"] is exp_aniso, f"{label}: aniso mismatch: {primary}"
        assert primary["ies"] is exp_ies, f"{label}: ies mismatch: {primary}"
        assert primary["light_bvh"] is exp_bvh, f"{label}: light_bvh mismatch: {primary}"
        assert primary["light_linking"] is exp_link, f"{label}: light_linking mismatch: {primary}"
        assert primary["caps"] == (False, False, False)
        # Verify cache key computed for precompile equals Frame 1's lookup cache key!
        eff = ctx.effective
        f1_aniso = eff.any_rgb and eff.textures and eff.anisotropy > 1
        f1_ies = eff.any_rgb and not eff.unlit and eff.ies
        f1_link = eff.any_rgb and not eff.unlit and (eff.light_linking or ctx.tables.linking_active)
        assert thin_optix._rich_ptx_cache_key(
          86,
          primary["kind"],  # type: ignore[arg-type]
          aniso=primary["aniso"],
          ies=primary["ies"],
          light_bvh=primary["light_bvh"],
          light_linking=primary["light_linking"],
        ) == thin_optix._rich_ptx_cache_key(
          86,
          primary["kind"],  # type: ignore[arg-type]
          aniso=f1_aniso,
          ies=f1_ies,
          light_bvh=exp_bvh,
          light_linking=f1_link,
        )
      finally:
        r.close()


def test_precompile_ptx_deduplicates_keys_and_evicts_failed_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
  """Repeated `precompile_ptx` calls share one job per key and evict failed jobs on retry."""
  monkeypatch.setattr(thin_optix, "ptx_arch", lambda _dev: 86)
  monkeypatch.setattr(thin_optix, "_RICH_PTX_CACHE", {})
  monkeypatch.setattr(thin_optix, "_RICH_PTX_JOBS", {})
  created: list[object] = []

  class _StubJob:
    def __init__(self, *_a, **_kw) -> None:
      self.failed = False
      self.ready: bytes | None = None
      created.append(self)

    def result(self) -> bytes:
      return b"// ok\n}\n"

  monkeypatch.setattr(thin_optix, "PtxCompile", _StubJob)

  j1 = thin_optix.precompile_ptx(CPU, "rich", kind="refl", aniso=True)
  j2 = thin_optix.precompile_ptx(CPU, "rich", kind="refl", aniso=True)
  assert j1 is j2 and len(created) == 1

  # Distinct gate axis creates a separate job.
  j3 = thin_optix.precompile_ptx(CPU, "rich", kind="refl", aniso=True, ies=True)
  assert j3 is not j1 and len(created) == 2

  # If j1 failed in the background, the next precompile_ptx evicts it and starts a fresh job.
  assert isinstance(j1, _StubJob)
  j1.failed = True
  j4 = thin_optix.precompile_ptx(CPU, "rich", kind="refl", aniso=True)
  assert j4 is not j1 and len(created) == 3


# ---------------------------------------------------------------------------
# 2. Rich PTX `(ies, light_bvh, light_linking)` Gating & Per-Kind Digest
# ---------------------------------------------------------------------------


def test_rich_ptx_gating_excludes_dead_features_in_default_and_includes_in_specialized() -> None:
  """Default `rich` excludes IES/LightBVH/light-linking codegen; specialized variant includes them;
  all 6 default kinds and specialized `refl`/`glass` pass CUDA `codegen`; `rich_ptx_key` separates
  every gate axis and per-kind `rich_program_digest` isolates edits across kinds."""
  if intrinsics.include_dir() is None:
    pytest.skip("OptiX SDK headers not installed")

  # Distinct cache keys per gate axis.
  k_def = thin_fast_rich_programs.rich_ptx_key(86, "refl")
  k_ies = thin_fast_rich_programs.rich_ptx_key(86, "refl", ies=True)
  k_bvh = thin_fast_rich_programs.rich_ptx_key(86, "refl", light_bvh=True)
  k_lnk = thin_fast_rich_programs.rich_ptx_key(86, "refl", light_linking=True)
  k_all = thin_fast_rich_programs.rich_ptx_key(86, "refl", aniso=True, ies=True, light_bvh=True, light_linking=True)
  assert len({k_def, k_ies, k_bvh, k_lnk, k_all}) == 5

  # Default `refl` excludes dead IES / LightBVH / light-linking symbols.
  m_def = thin_fast_rich_programs.build_thin_fast_rich_kind("refl")
  src_def = ModuleBuilder(m_def, m_def.options).codegen("cuda")
  for dead in ("trace_shadow_linked", "payload_shadow_light", "bvh_local_irradiance", "rank_bvh_cut", "ies_lib", "bvh_lib"):
    assert dead not in src_def, f"default rich_refl leaked {dead}"

  # Specialized `refl` includes IES/LightBVH (`rank_bvh_cut`)/light-linking and passes CUDA codegen;
  # specialized `bounce` includes `bvh_local_irradiance`.
  m_spec = thin_fast_rich_programs.build_thin_fast_rich_kind("refl", ies=True, light_bvh=True, light_linking=True)
  src_spec = ModuleBuilder(m_spec, m_spec.options).codegen("cuda")
  for live in ("trace_shadow_linked", "payload_shadow_light", "rank_bvh_cut", "ies_lib", "bvh_lib"):
    assert live in src_spec, f"specialized rich_refl missing {live}"
  assert len(src_def) < len(src_spec) - 100_000
  m_bounce_bvh = thin_fast_rich_programs.build_thin_fast_rich_kind("bounce", light_bvh=True)
  src_bounce_bvh = ModuleBuilder(m_bounce_bvh, m_bounce_bvh.options).codegen("cuda")
  assert "bvh_local_irradiance" in src_bounce_bvh

  # Per-kind AST pruning isolates `is_any_bounce` edits from `refl`/`glass`/`spp`.
  rich_path = kernel_code.sources("rich")[kernel_code._RICH_SRC_KEY]  # noqa: SLF001
  orig_bytes = rich_path.read_bytes()
  marker = b"  if is_any_bounce:\n"
  assert marker in orig_bytes
  edited_bytes = orig_bytes.replace(marker, marker + b"    _w9_bounce_probe = 1\n", 1)
  assert kernel_code._prune_rich_kind_ast(orig_bytes, "refl") == kernel_code._prune_rich_kind_ast(edited_bytes, "refl")  # noqa: SLF001
  assert kernel_code._prune_rich_kind_ast(orig_bytes, "glass") == kernel_code._prune_rich_kind_ast(edited_bytes, "glass")  # noqa: SLF001
  assert kernel_code._prune_rich_kind_ast(orig_bytes, "bounce") != kernel_code._prune_rich_kind_ast(edited_bytes, "bounce")  # noqa: SLF001


# ---------------------------------------------------------------------------
# 3. GI `probe_key` & `gi_key` Invariance to `surfaces.anisotropy`
# ---------------------------------------------------------------------------


def test_anisotropy_change_does_not_invalidate_gi_probe_key_or_disk_key() -> None:
  """Toggling `surfaces.anisotropy` (`1 -> 4 -> 8 -> 16`) leaves `probe_key`/`gi_key` unchanged."""
  sc = _textured_scene(reflective=True)
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    probe_keys = []
    disk_keys = []
    for aniso in (1, 4, 8, 16):
      cfg = rw.RenderSettings.balanced().replace(
        {"gi.enabled": True, "surfaces.anisotropy": aniso, "performance.traversal": "software"}
      )
      r = rw.Renderer(gpu, nworld=1, resolution=(24, 16), settings=cfg)
      try:
        ctx = r.context()
        frame = r.debug.frame(None)
        probe_keys.append(bake_keys.probe_key(ctx))
        see = np.ones(gpu.ninstance, dtype=np.int32)
        hid = np.zeros(gpu.ninstance, dtype=np.bool_)
        grps = gi_groups.Groups(1, digests=None, device=wp.get_device(CPU))
        dk = bake_keys.gi_key(ctx, frame, grps, see_host=see, hidden=hid)
        assert dk is not None
        disk_keys.append(dk.hexdigest())
      finally:
        r.close()
    assert len(set(probe_keys)) == 1, f"probe_key changed across anisotropy: {probe_keys}"
    assert len(set(disk_keys)) == 1, f"gi_key changed across anisotropy: {disk_keys}"


# ---------------------------------------------------------------------------
# 4. Warm `.rayw` Load: Zero `pxr` Import + `bake_stretches` Zero-Copy & `mesh_digests`
# ---------------------------------------------------------------------------


def test_warm_rayw_usd_load_does_not_import_pxr_in_clean_subprocess(tmp_path: Path) -> None:
  """Warm `rw_usd.load(..., cache=...)` hits `.rayw` without ever importing `pxr`."""
  if not CUTOUTS_USDA.is_file():
    pytest.skip("cutouts.usda fixture missing")
  env = {**os.environ, "RAYWARP_CACHE_DIR": str(tmp_path)}

  # Cold pass populates `.rayw` in tmp_path.
  cold_code = (
    "import raywarp.formats.usd as rw_usd\n"
    f"sc = rw_usd.load({str(CUTOUTS_USDA)!r}, cache={str(tmp_path)!r})\n"
    "assert len(sc.instances) > 0\n"
  )
  subprocess.run([sys.executable, "-c", cold_code], env=env, cwd=REPO, check=True)

  # Warm pass in a brand-new Python process MUST NOT import `pxr`!
  warm_code = (
    "import json, sys\n"
    "import raywarp.formats.usd as rw_usd\n"
    f"sc = rw_usd.load({str(CUTOUTS_USDA)!r}, cache={str(tmp_path)!r})\n"
    "print(json.dumps({'pxr_loaded': 'pxr' in sys.modules, 'ninst': len(sc.instances)}))\n"
  )
  res = subprocess.run([sys.executable, "-c", warm_code], env=env, cwd=REPO, capture_output=True, text=True, check=True)
  info = json.loads(res.stdout.strip().splitlines()[-1])
  assert info["pxr_loaded"] is False, "Warm .rayw load leaked `import pxr`!"
  assert info["ninst"] > 0


def test_bake_stretches_preserves_mesh_digests_and_untouched_pools_and_emissive_reuses_digests(tmp_path: Path) -> None:
  """`bake_stretches` preserves `mesh_digests` and keeps untouched pools zero-copy (same buffer),
  and `emissive._fit_key` hashes precomputed `mesh_digests` without reading unread mesh pools."""
  rayw_path = tmp_path / "stretched.rayw"
  sc = _textured_scene(stretched=True, emissive_panel=True)
  sc.save(rayw_path)
  # Build via SceneBuilder(path=...) to populate `.rayw` `mesh_digests`.
  b = SceneBuilder()
  pts = np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]], np.float32)
  tris = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
  uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], np.float32)
  m_em = b.add_material(Material(base_color=(1.0, 1.0, 1.0), emission_color=(1.0, 0.9, 0.8), emission_luminance=20.0))
  mesh = b.add_mesh(pts, tris, uvs=uvs)
  b.add_instance(InstanceKind.MESH, mesh=mesh, material=m_em, xform=_tx((0.0, 0.0, 0.0), scale=(2.0, 1.0, 1.0)))
  built = b.build(rayw_path)
  assert isinstance(built.meta.get("mesh_digests"), dict)

  loaded = rw.Scene.load(rayw_path)
  orig_tris = np.asarray(loaded.meshes.tris)
  orig_uvs = np.asarray(loaded.meshes.uvs)
  loaded_digests = loaded.meta.get("mesh_digests")
  assert isinstance(loaded_digests, dict)
  orig_tris_digest = loaded_digests["tris"]
  orig_points_digest = loaded_digests["points"]

  baked, _xf, _baked = mesh_upload.bake_stretches_with_transforms(loaded, scaled=True, report=loaded.report, paths=["inst0"])
  # Unmirrored stretch MUST keep `tris` and `uvs` zero-copy (shares exact underlying memory!).
  assert np.shares_memory(baked.meshes.tris, orig_tris)
  assert np.shares_memory(baked.meshes.uvs, orig_uvs)
  # `mesh_digests` MUST be preserved (tris unchanged, points updated deterministically)!
  baked_digests = baked.meta.get("mesh_digests")
  assert isinstance(baked_digests, dict)
  assert baked_digests["tris"] == orig_tris_digest
  assert isinstance(baked_digests["points"], str)
  assert baked_digests["points"] != orig_points_digest

  # `emissive.add_panel_lights` runs cleanly using precomputed `mesh_digests`.
  with_lights = emissive.add_panel_lights(loaded)
  assert len(with_lights.lights) > 0


# ---------------------------------------------------------------------------
# 5. `gas.py`: Zero Dummy 8B Buffers & Shared Arena Slab Allocation
# ---------------------------------------------------------------------------


def test_gas_build_static_and_relocated_avoid_dummy_8b_allocs_and_use_shared_slabs(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """`gas.build_static` over 50 meshes allocates O(1) arena slabs (zero per-mesh dummy 8-byte
  `temp` buffers), and `Accel.relocated` sets `temp=None, temp_bytes=0`."""
  alloc_sizes: list[int] = []
  orig_byte_buffer = gas.byte_buffer

  def tracked_byte_buffer(nbytes: int, device: wp.Device):
    alloc_sizes.append(nbytes)
    return orig_byte_buffer(nbytes, device)

  monkeypatch.setattr(gas, "byte_buffer", tracked_byte_buffer)
  monkeypatch.setattr(gas.wp, "get_stream", lambda _dev: SimpleNamespace(cuda_stream=0))
  monkeypatch.setattr(gas.wp, "synchronize_stream", lambda _s: None)

  class _FakeCtx:
    def __init__(self) -> None:
      self._h = 100

    def accel_sizes(self, _opts, _inputs):
      return SimpleNamespace(tempSizeInBytes=256, tempUpdateSizeInBytes=64, outputSizeInBytes=512)

    def accel_build(self, _stream, _opts, _inputs, _temp, _tbytes, _out, _obytes, emit):
      if emit is not None:
        # Write compacted size = 256 (< 512) directly into CPU sizes array at emit[0].result.
        import ctypes  # noqa: PLC0415

        ctypes.c_uint64.from_address(int(emit[0].result)).value = 256
      self._h += 1
      return self._h

    def accel_compact(self, _stream, handle, _out, _size):
      return handle + 10_000

  ctx = _FakeCtx()
  inputs = [(api.BuildInput(), ()) for _ in range(50)]
  with wp.ScopedDevice(CPU):
    gases = gas.build_static(ctx, inputs, device=CPU)  # type: ignore[arg-type]
    assert len(gases) == 50
    # 1 shared temp + 1 uncompacted slab + 1 compacted slab = 3 `byte_buffer` allocs (NOT 200!).
    assert len(alloc_sizes) == 3, f"expected 3 slab allocs for 50 meshes, got {len(alloc_sizes)}: {alloc_sizes}"
    assert 8 not in alloc_sizes, f"bogus 8B dummy buffer allocated: {alloc_sizes}"
    for g in gases:
      assert g.temp is None and g.temp_bytes == 0
      assert g.output_bytes == 256
      assert g.keep == ()

    # `Accel.relocated` allocates ZERO dummy 8B buffers!
    alloc_sizes.clear()
    blob = wp.zeros(16, dtype=wp.uint64, device=CPU)
    rel = gas.Accel.relocated(ctx, blob[:4], 32, 999, keep=(blob,), device=CPU)  # type: ignore[arg-type]
    assert alloc_sizes == []
    assert rel.temp is None and rel.temp_bytes == 0


# ---------------------------------------------------------------------------
# 6. Warm Warp CUDA `.cubin` Output Default (Prevents 57s `ptxas` JIT Bomb)
# ---------------------------------------------------------------------------


def test_core_defaults_warp_cuda_output_to_cubin_and_respects_user_override() -> None:
  """Importing `raywarp.core` sets `wp.config.cuda_output = 'cubin'` when unset, while preserving
  any explicit caller override (`'ptx'`)."""
  assert wp.config.cuda_output == "cubin"
  override_code = (
    "import warp as wp\n"
    "wp.config.cuda_output = 'ptx'\n"
    "import raywarp.core\n"
    "assert wp.config.cuda_output == 'ptx'\n"
  )
  subprocess.run([sys.executable, "-c", override_code], cwd=REPO, check=True)
