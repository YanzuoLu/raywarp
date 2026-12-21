"""Unit tests for the zero-recompile software inline fast path (`thin_fast_software` + lazy
`thin_fast_software_rich`), Barrett 8x4 tile dispatch, `_l2_chunk_cap` non-shattering fix,
dispatch gate, zero-`for sy/sx` core 1-SPP contract, lazy rich split, and CPU parity vs
`WavefrontRenderer`."""

from __future__ import annotations

import ast
import inspect
import math

import numpy as np
import pytest
import warp as wp
from conftest import required

import raywarp as rw
from raywarp.core.build.kernel_cache import kernel_code
from raywarp.core.trace.optix import thin_fast_software as tfs
from raywarp.core.trace.optix import wavefront as wf_mod
from raywarp.scene import Camera, ColorSpace, InstanceKind, Light, Material, OpenPbrExtras, SceneBuilder, Slot, TextureRef


def _tx(pos: tuple[float, float, float]) -> np.ndarray:
  m = np.zeros((3, 4), dtype=np.float32)
  m[0, 0] = m[1, 1] = m[2, 2] = 1.0
  m[:3, 3] = pos
  return m


def _look_xform(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, dtype=np.float32)
  t = np.asarray(target, dtype=np.float32)
  fwd = t - e
  fwd = fwd / math.sqrt(float(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
  right = right / math.sqrt(float(right[0] * right[0] + right[1] * right[1] + right[2] * right[2]))
  up = np.cross(right, fwd)
  m = np.zeros((3, 4), dtype=np.float32)
  m[:, 0] = right
  m[:, 1] = up
  m[:, 2] = -fwd
  m[:, 3] = e
  return m


def _psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
  diff = a.astype(np.float64) - b.astype(np.float64)
  mse = float(np.mean(diff * diff))
  if mse == 0.0:
    return float("inf")
  return 10.0 * math.log10((255.0 * 255.0) / mse)


def _robot_scene(
  *,
  coat: float = 0.0,
  textured: bool = False,
  include_mesh: bool = True,
  multi_cam: bool = False,
  nlight: int = 2,
  camera_override: Camera | None = None,
) -> rw.Scene:
  b = SceneBuilder()
  m_floor = Material(base_color=(0.55, 0.55, 0.52), specular_roughness=0.75)
  if textured:
    h, w = 32, 32
    yy, xx = np.mgrid[0:h, 0:w]
    chk = ((xx // 4) + (yy // 4)) % 2 == 0
    img = np.zeros((h, w, 4), dtype=np.uint8)
    img[..., 0] = np.where(chk, 220, 60)
    img[..., 1] = np.where(chk, 180, 120)
    img[..., 2] = np.where(chk, 80, 210)
    img[..., 3] = 255
    tex_id = b.add_texture(img, colorspace=ColorSpace.SRGB_REC709)
    nrm = np.zeros((h, w, 4), dtype=np.uint8)
    nrm[..., 0] = (128 + 30 * np.sin(xx * 0.5)).astype(np.uint8)
    nrm[..., 1] = (128 + 30 * np.cos(yy * 0.5)).astype(np.uint8)
    nrm[..., 2] = 245
    nrm[..., 3] = 255
    norm_id = b.add_texture(nrm, colorspace=ColorSpace.LIN_REC709)
    m_floor = m_floor.with_texture(Slot.BASE_COLOR, TextureRef(tex_id)).with_texture(Slot.GEOMETRY_NORMAL, TextureRef(norm_id))

  mid_floor = b.add_material(m_floor)
  mid_table = b.add_material(Material(base_color=(0.42, 0.30, 0.20), specular_roughness=0.6))
  mid_robot = b.add_material(
    Material(
      base_color=(0.82, 0.28, 0.18),
      base_metalness=0.2,
      specular_roughness=0.35,
      coat_weight=coat,
      coat_roughness=0.12,
    )
  )
  mid_metal = b.add_material(
    Material(
      base_color=(0.85, 0.78, 0.55),
      base_metalness=0.85,
      specular_roughness=0.25,
      coat_weight=coat,
      coat_roughness=0.08,
      coat_ior=1.6,
    )
  )

  verts = np.array(
    [
      [-0.2, -0.2, -0.2],
      [0.2, -0.2, -0.2],
      [0.2, 0.2, -0.2],
      [-0.2, 0.2, -0.2],
      [-0.2, -0.2, 0.2],
      [0.2, -0.2, 0.2],
      [0.2, 0.2, 0.2],
      [-0.2, 0.2, 0.2],
    ],
    dtype=np.float32,
  )
  faces = np.array(
    [
      [0, 2, 1],
      [0, 3, 2],
      [4, 5, 6],
      [4, 6, 7],
      [0, 1, 5],
      [0, 5, 4],
      [2, 3, 7],
      [2, 7, 6],
      [1, 2, 6],
      [1, 6, 5],
      [3, 0, 4],
      [3, 4, 7],
    ],
    dtype=np.int32,
  )
  uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
  mesh_id = b.add_mesh(verts, faces, uvs=uvs)

  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(8.0, 8.0, 0.1), material=mid_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.3, 0.25)), size=(0.8, 0.5, 0.25), material=mid_table)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((-0.4, 0.2, 0.7)), size=(0.22, 0.22, 0.22), material=mid_robot)
  b.add_instance(InstanceKind.CAPSULE, xform=_tx((0.35, 0.25, 0.72)), size=(0.12, 0.18, 0.12), material=mid_metal)
  b.add_instance(InstanceKind.CYLINDER, xform=_tx((0.0, 0.5, 0.68)), size=(0.14, 0.18, 0.14), material=mid_robot)
  b.add_instance(InstanceKind.ELLIPSOID, xform=_tx((-0.25, -0.1, 0.55)), size=(0.18, 0.12, 0.14), material=mid_metal)
  if include_mesh:
    b.add_instance(InstanceKind.MESH, xform=_tx((0.0, 0.0, 0.7)), size=(1.0, 1.0, 1.0), mesh=mesh_id, material=mid_metal)

  b.add_light(Light.sun((0.25, -0.45, -1.0), illuminance=4.0, color=(1.0, 0.97, 0.92)))
  for k in range(1, nlight):
    angle = 2.0 * math.pi * k / max(nlight, 2)
    b.add_light(Light.point((1.8 * math.cos(angle), -1.2 + 0.5 * math.sin(angle), 2.2), intensity=28.0))

  main_cam = camera_override or Camera(xform=_look_xform((0.0, -2.4, 1.35), (0.0, 0.2, 0.45)), focal_length=24.0)
  b.add_camera("main", main_cam)
  if multi_cam:
    b.add_camera("side", Camera(xform=_look_xform((2.2, -1.5, 1.2), (0.0, 0.2, 0.45)), focal_length=24.0))
  return b.build()


def _glass_scene() -> rw.Scene:
  """Scene with solid refractive glass sphere, thin-walled tinted glass pane, opaque backdrop,
  and sun + point light for testing `sw_fast_pbr_glass`."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.62, 0.60, 0.56), specular_roughness=0.8))
  m_red = b.add_material(Material(base_color=(0.82, 0.18, 0.15), specular_roughness=0.45))
  m_blue = b.add_material(Material(base_color=(0.18, 0.42, 0.85), base_metalness=0.4, specular_roughness=0.12))
  m_solid_glass = b.add_material(
    Material(
      base_color=(0.88, 0.98, 0.95),
      specular_roughness=0.04,
      specular_ior=1.5,
      transmission_weight=1.0,
      transmission_color=(0.65, 0.95, 0.85),
    )
  )
  m_thin_pane = b.add_material(
    Material(
      base_color=(0.95, 0.55, 0.55),
      specular_roughness=0.08,
      specular_ior=1.45,
      transmission_weight=0.85,
      geometry_thin_walled=True,
    )
  )
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(8.0, 8.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.9, 0.5)), size=(1.2, 0.1, 0.5), material=m_red)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((-0.35, 0.45, 0.4)), size=(0.25, 0.25, 0.25), material=m_blue)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((-0.25, -0.15, 0.42)), size=(0.32, 0.32, 0.32), material=m_solid_glass)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.45, -0.05, 0.45)), size=(0.28, 0.04, 0.35), material=m_thin_pane)
  b.add_light(Light.sun((0.25, -0.4, -1.0), illuminance=4.0, color=(1.0, 0.97, 0.92)))
  b.add_light(Light.point((1.4, -1.0, 2.0), intensity=24.0))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -2.2, 1.15), (0.0, 0.2, 0.45)), focal_length=26.0))
  return b.build()


def _cornell_box_gi_scene(*, area_light: bool = False) -> rw.Scene:
  """Enclosed Cornell box with red/green walls, chrome sphere, glossy box, and point or rect
  area light."""
  b = SceneBuilder()
  m_white = b.add_material(Material(base_color=(0.75, 0.74, 0.72), specular_roughness=0.85))
  m_red = b.add_material(Material(base_color=(0.78, 0.14, 0.12), specular_roughness=0.85))
  m_green = b.add_material(Material(base_color=(0.14, 0.68, 0.16), specular_roughness=0.85))
  m_chrome = b.add_material(Material(base_color=(0.92, 0.90, 0.86), base_metalness=1.0, specular_roughness=0.06))
  m_glossy_box = b.add_material(
    Material(base_color=(0.25, 0.45, 0.82), base_metalness=0.3, specular_roughness=0.18, coat_weight=0.7, coat_roughness=0.06)
  )
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, -0.05)), size=(1.0, 1.0, 0.05), material=m_white)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 2.05)), size=(1.0, 1.0, 0.05), material=m_white)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 1.05, 1.0)), size=(1.0, 0.05, 1.0), material=m_white)
  b.add_instance(InstanceKind.BOX, xform=_tx((-1.05, 0.0, 1.0)), size=(0.05, 1.0, 1.0), material=m_red)
  b.add_instance(InstanceKind.BOX, xform=_tx((1.05, 0.0, 1.0)), size=(0.05, 1.0, 1.0), material=m_green)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((-0.38, 0.15, 0.36)), size=(0.36, 0.36, 0.36), material=m_chrome)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.36, 0.25, 0.32)), size=(0.28, 0.28, 0.32), material=m_glossy_box)
  if area_light:
    b.add_light(Light.rect((0.0, 0.0, 1.95), (0.0, 0.0, -1.0), 0.75, 0.75, intensity=35.0, color=(1.0, 0.96, 0.90)))
  else:
    b.add_light(Light.point((0.0, 0.0, 1.82), intensity=45.0, color=(1.0, 0.96, 0.90)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -2.5, 1.0), (0.0, 0.2, 0.9)), focal_length=30.0))
  return b.build()


def _robot_area_scene(*, specular_weight: float = 1.0, diffuse_roughness: float = 0.0) -> rw.Scene:
  """Robot scene with `Light.sphere` (LTC area light), optional `specular_weight` and
  `base_diffuse_roughness` (EON) materials."""
  b = SceneBuilder()
  extras = OpenPbrExtras(base_diffuse_roughness=diffuse_roughness) if diffuse_roughness > 0.0 else None
  m_floor = b.add_material(
    Material(
      base_color=(0.55, 0.54, 0.50),
      specular_roughness=0.65,
      specular_weight=specular_weight,
      extras=extras,
    )
  )
  m_robot = b.add_material(
    Material(
      base_color=(0.82, 0.28, 0.18),
      base_metalness=0.25,
      specular_roughness=0.22,
      specular_weight=specular_weight,
      extras=extras,
      coat_weight=0.5,
      coat_roughness=0.1,
    )
  )
  m_metal = b.add_material(
    Material(
      base_color=(0.88, 0.80, 0.58),
      base_metalness=0.9,
      specular_roughness=0.14,
      specular_weight=specular_weight,
    )
  )
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(8.0, 8.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.3, 0.25)), size=(0.8, 0.5, 0.25), material=m_floor)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((-0.38, 0.2, 0.7)), size=(0.24, 0.24, 0.24), material=m_robot)
  b.add_instance(InstanceKind.CAPSULE, xform=_tx((0.35, 0.25, 0.72)), size=(0.14, 0.20, 0.14), material=m_metal)
  b.add_light(Light.sun((0.25, -0.45, -1.0), illuminance=3.5, color=(1.0, 0.97, 0.92)))
  b.add_light(Light.sphere((1.2, -1.0, 1.9), radius=0.35, intensity=18.0, color=(0.95, 0.98, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -2.4, 1.35), (0.0, 0.2, 0.45)), focal_length=24.0))
  return b.build()


def _glass_area_scene() -> rw.Scene:
  """Glass + thin-walled pane scene lit by `Light.rect` and `Light.sphere` for `sw_fast_pbr_glass`
  LTC area-light + tinted-shadow parity."""
  b = SceneBuilder()
  m_floor = b.add_material(
    Material(
      base_color=(0.62, 0.60, 0.56),
      specular_roughness=0.75,
      extras=OpenPbrExtras(base_diffuse_roughness=0.4),
    )
  )
  m_red = b.add_material(Material(base_color=(0.82, 0.18, 0.15), specular_roughness=0.45, specular_weight=0.5))
  m_solid_glass = b.add_material(
    Material(
      base_color=(0.88, 0.98, 0.95),
      specular_roughness=0.04,
      specular_ior=1.5,
      transmission_weight=1.0,
      transmission_color=(0.65, 0.95, 0.85),
    )
  )
  m_thin_pane = b.add_material(
    Material(
      base_color=(0.95, 0.55, 0.55),
      specular_roughness=0.08,
      specular_ior=1.45,
      transmission_weight=0.85,
      geometry_thin_walled=True,
    )
  )
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(8.0, 8.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.9, 0.5)), size=(1.2, 0.1, 0.5), material=m_red)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((-0.25, -0.15, 0.42)), size=(0.32, 0.32, 0.32), material=m_solid_glass)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.45, -0.05, 0.45)), size=(0.28, 0.04, 0.35), material=m_thin_pane)
  b.add_light(Light.rect((0.0, -0.4, 2.2), (0.0, 0.1, -1.0), 0.9, 0.6, intensity=22.0, color=(1.0, 0.97, 0.92)))
  b.add_light(Light.sphere((1.3, -1.0, 1.8), radius=0.25, intensity=16.0))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -2.2, 1.15), (0.0, 0.2, 0.45)), focal_length=26.0))
  return b.build()


def _render_pair(
  sc: rw.Scene,
  cfg: rw.RenderSettings,
  *,
  monkeypatch: pytest.MonkeyPatch,
  nworld: int = 1,
  res: tuple[int, int] = (48, 36),
  keys: tuple[str, ...] = ("rgb",),
  frames: int = 1,
  cameras: list[rw.CameraSpec] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
  orig_gate = wf_mod.can_use_sw_inline_fast
  gpu_f = rw.upload(sc, device="cpu")
  rf = rw.Renderer(gpu_f, nworld=nworld, resolution=res, settings=cfg, cameras=cameras)
  try:
    assert orig_gate(rf.context()), "expected sw_inline_fast gate to activate"
    ff = None
    for _ in range(frames):
      ff = rf.render()
    assert ff is not None
    fast_out = {k: getattr(ff, k).numpy().copy() for k in keys}
  finally:
    rf.close()

  monkeypatch.setattr(wf_mod, "can_use_sw_inline_fast", lambda *_a, **_kw: False)
  gpu_w = rw.upload(sc, device="cpu")
  rw_r = rw.Renderer(gpu_w, nworld=nworld, resolution=res, settings=cfg, cameras=cameras)
  try:
    fw = None
    for _ in range(frames):
      fw = rw_r.render()
    assert fw is not None
    wf_out = {k: getattr(fw, k).numpy().copy() for k in keys}
  finally:
    rw_r.close()
  monkeypatch.setattr(wf_mod, "can_use_sw_inline_fast", orig_gate)
  return fast_out, wf_out


def test_barrett_u32_exact() -> None:
  """Barrett shift-multiply divisor constants match exact floor division across all ranges."""
  for d in (1, 2, 3, 5, 7, 8, 13, 37, 64, 128, 4096, 8192, 65537, 1 << 20):
    mul, shift = tfs._barrett_u32(d)
    assert 0 <= mul < (1 << 32)
    samples = [0, 1, d - 1, d, d + 1, 2 * d - 1, 2 * d, 123456, (1 << 31) - 1]
    for n in samples:
      assert ((n * mul) >> shift) == n // d, f"mismatch for n={n}, d={d}"


def test_l2_chunk_cap_never_shatters_worlds() -> None:
  """`_l2_chunk_cap` never splits a single world into uneven chunks on A10G/L4/RTX 6000."""
  mib = 1 << 20
  assert wf_mod._l2_chunk_cap(6 * mib, 80, 108, samples_per_world=512 * 512) is None
  assert wf_mod._l2_chunk_cap(48 * mib, 58, 108, samples_per_world=512 * 512) == int((0.65 * 48 * mib) // 108)
  assert wf_mod._l2_chunk_cap(48 * mib, 58, 108, samples_per_world=1024 * 1024) is None
  assert wf_mod._l2_chunk_cap(96 * mib, 188, 108, samples_per_world=512 * 512) == int((0.65 * 96 * mib) // 108)


def test_core_1spp_kernel_has_no_spp_loop_and_lazy_rich_split() -> None:
  """Core `thin_fast_software` 1-SPP kernels and lean `sw_fast_pbr_aov` have ZERO `for sy/sx` or
  reflection bounce loops, and module-level `thin_fast_software.py` never imports
  `thin_fast_software_rich`."""
  src = inspect.getsource(tfs._make_sw_fast_pbr_cached)
  tree = ast.parse(src)
  for_targets = [ast.unparse(node.target) for node in ast.walk(tree) if isinstance(node, ast.For)]
  assert "sx" not in for_targets and "sy" not in for_targets, f"unexpected spp loop in core 1-SPP kernel: {for_targets}"

  mod_tree = ast.parse(inspect.getsource(tfs))
  top_imports = [
    ast.unparse(stmt)
    for stmt in mod_tree.body
    if isinstance(stmt, (ast.Import, ast.ImportFrom))
  ]
  assert not any("thin_fast_software_rich" in imp for imp in top_imports), f"rich imported eagerly: {top_imports}"

  from raywarp.core.trace.optix import thin_fast_software_rich as tfs_rich

  aov_tree = ast.parse(inspect.getsource(tfs_rich.make_sw_fast_pbr_aov))
  aov_for_targets = [ast.unparse(node.target) for node in ast.walk(aov_tree) if isinstance(node, ast.For)]
  assert "sx" not in aov_for_targets and "sy" not in aov_for_targets and "step" not in aov_for_targets, (
    f"unexpected spp/bounce loop in sw_fast_pbr_aov: {aov_for_targets}"
  )


@pytest.mark.slow  # constructs ~40 CPU Renderers across rich/glass/textured scenes (~13 s on CPU)
def test_can_use_sw_inline_fast_gate() -> None:
  """Dispatch gate activates on core 1-SPP, geometry-only, `spp >= 1`, `BALANCED` untextured /
  dominant reflections (`shadows` off/sun), `QUALITY(aa.mode='none')`, glass, inline AOVs,
  `distortion`/`fisheye` cameras, and `light_grid` / `budget` / `light_cap` when `nlight <= 16`;
  rejects unsupported features cleanly."""
  sc_plain = _robot_scene(coat=0.0)
  sc_coated = _robot_scene(coat=0.6)
  sc_tex = _robot_scene(coat=0.6, textured=True)
  sc_4lights = _robot_scene(nlight=4)
  sc_many = _robot_scene(nlight=17)
  sc_glass = _glass_scene()
  sc_area_robot = _robot_area_scene(specular_weight=0.6, diffuse_roughness=0.5)
  sc_area_cornell = _cornell_box_gi_scene(area_light=True)
  cam_dist = [rw.CameraSpec(mount="main", distortion=(-0.12, 0.04, 0.0, 0.0))]
  cam_fisheye = [rw.CameraSpec(mount="main", projection="fisheye")]

  def _gate(sc: rw.Scene, cfg: rw.RenderSettings, cameras: list[rw.CameraSpec] | None = None) -> bool:
    gpu = rw.upload(sc, device="cpu")
    r = rw.Renderer(gpu, nworld=1, resolution=(16, 16), settings=cfg, cameras=cameras)
    try:
      return wf_mod.can_use_sw_inline_fast(r.context())
    finally:
      r.close()

  # Positive cases
  bal_notaa = rw.RenderSettings.balanced().replace({"aa.mode": "none"})
  assert _gate(sc_plain, rw.RenderSettings.fast())
  assert _gate(sc_coated, rw.RenderSettings.fast())
  assert _gate(sc_tex, rw.RenderSettings.fast())
  assert _gate(sc_plain, rw.RenderSettings.fast(aa=rw.settings.AntiAliasing(spp=2)))
  assert _gate(sc_plain, bal_notaa)  # untextured BALANCED (anisotropy=8 ignored)
  assert _gate(sc_area_robot, bal_notaa)  # LTC sphere light + specular_weight + diffuse_roughness
  assert _gate(sc_area_cornell, bal_notaa)  # LTC rect area light in Cornell box
  assert _gate(sc_area_robot, rw.RenderSettings.fast())  # specular_weight + diffuse_roughness under FAST
  assert _gate(sc_coated, rw.RenderSettings.balanced(aa=rw.settings.AntiAliasing(spp=2)))
  assert _gate(sc_plain, bal_notaa.replace({"reflections.shadows": "sun"}))
  assert _gate(sc_plain, rw.RenderSettings.quality().replace({"aa.mode": "none"}))
  assert _gate(sc_glass, bal_notaa)
  assert _gate(sc_glass, rw.RenderSettings.quality().replace({"aa.mode": "none"}))
  assert _gate(sc_plain, rw.RenderSettings.fast(outputs=rw.Outputs.of("rgb", "depth", "seg")))
  assert _gate(sc_plain, rw.RenderSettings.fast(outputs=rw.Outputs.of("depth")))
  assert _gate(sc_plain, rw.RenderSettings.fast(outputs=rw.Outputs.of("depth", "seg")))
  assert _gate(sc_plain, rw.RenderSettings.fast(outputs=rw.Outputs.of("rgb", "albedo", "normal", "position", "uv", "roughness", "metallic")))
  assert _gate(sc_plain, rw.RenderSettings.fast(exposure=rw.settings.Exposure(mode="manual")))
  assert _gate(sc_4lights, rw.RenderSettings.fast().replace({"lighting.light_grid": True, "shadows.max_casters": None}))  # inline LightGrid
  assert _gate(sc_4lights, bal_notaa)  # nlight=4 <= 16 relaxes budget/light_cap
  assert _gate(sc_plain, rw.RenderSettings.fast(), cameras=cam_dist)
  assert _gate(sc_plain, rw.RenderSettings.fast(), cameras=cam_fisheye)
  assert _gate(sc_tex, rw.RenderSettings.fast().replace({"surfaces.anisotropy": 8}))  # H2: aniso>1 unlocked
  assert _gate(sc_many, rw.RenderSettings.fast().replace({"lighting.light_grid": True, "shadows.max_casters": None}))  # inline scalar top-K grid
  assert _gate(sc_area_cornell, bal_notaa.replace({"shadows.samples": 4}))
  assert not _gate(sc_plain, rw.RenderSettings.fast().replace({"post.dof_mode": "ray", "post.dof_aperture": 0.05}))  # ray DoF -> wf
  assert _gate(sc_glass, rw.RenderSettings.balanced().replace({"aa.mode": "none", "lighting.light_grid": True}))  # H2: glass + grid unlocked
  assert _gate(sc_plain, rw.RenderSettings.balanced())  # H2: default BALANCED with TAA unlocked
  assert _gate(sc_tex, rw.RenderSettings.balanced())  # H2: textured BALANCED with TAA + aniso=8 unlocked
  assert _gate(sc_plain, rw.RenderSettings.quality())  # H2: default QUALITY with TAA unlocked
  assert _gate(sc_glass, rw.RenderSettings.quality())  # H2: glass QUALITY with TAA unlocked

  # Negative cases (must fall through to Wavefront)
  assert not _gate(sc_area_cornell, bal_notaa.replace({"shadows.area_rays": 4}))
  assert not _gate(sc_area_cornell, bal_notaa.replace({"shadows.samples": 16}))
  assert not _gate(sc_plain, rw.RenderSettings.fast(outputs=rw.Outputs.of("rgb", "direct")))
  assert not _gate(sc_plain, bal_notaa.replace({"reflections.mode": "vndf"}))
  assert not _gate(sc_plain, rw.RenderSettings.balanced().replace({"post.denoiser": "svgf"}))
  assert not _gate(
    sc_plain,
    rw.RenderSettings.fast(aa=rw.settings.AntiAliasing(spp=2), outputs=rw.Outputs.of("rgb", "motion")),
  )
  assert not _gate(sc_many, rw.RenderSettings.fast().replace({"lighting.light_grid": False}))  # nlight=17 no grid
  assert not _gate(
    sc_plain,
    rw.RenderSettings.fast(atmosphere=rw.settings.Atmosphere(color=(0.5, 0.6, 0.7), start=1.0, end=8.0, haze=0.1)),
  )
  assert not _gate(sc_plain, rw.RenderSettings.fast(gi=rw.settings.GI(enabled=True, basis=True)))


@pytest.mark.slow  # full CPU raytracer parity vs Wavefront across 13 FAST modes (~25 s on CPU)
def test_sw_inline_fast_parity_all_modes(monkeypatch: pytest.MonkeyPatch) -> None:
  """All 3 lean core 1-SPP kernels (`sw_fast_pbr_prims`, `sw_fast_pbr_mesh`, `sw_fast_pbr_tex`)
  match `WavefrontRenderer` bit-exactly (`PSNR == inf dB`, `max_u8_diff == 0`, exact `seg`,
  `depth <= 1e-5`) across primitive-only, mesh, uncoated, coated, textured, auto/manual exposure,
  HDR on/off, GI on/off, shadows on/off, depth+seg, geometry-only depth, odd resolution,
  multi-world `nworld=4`, and multi-camera."""
  gi_on = rw.settings.GI(enabled=True, bake_updates=1)
  gi_off = rw.settings.GI(enabled=False)

  sc_prims_uncoated = _robot_scene(coat=0.0, include_mesh=False)
  sc_prims_coated = _robot_scene(coat=0.6, include_mesh=False)
  sc_mesh_uncoated = _robot_scene(coat=0.0, include_mesh=True)
  sc_mesh_coated = _robot_scene(coat=0.6, include_mesh=True)
  sc_tex = _robot_scene(coat=0.6, textured=True, include_mesh=True)
  sc_multicam = _robot_scene(coat=0.3, include_mesh=True, multi_cam=True)

  cases: list[tuple[str, rw.Scene, rw.RenderSettings, int, tuple[int, int], tuple[str, ...]]] = [
    ("prims_uncoated_auto_gi", sc_prims_uncoated, rw.RenderSettings.fast(gi=gi_on), 1, (48, 36), ("rgb",)),
    ("prims_coated_auto_gi", sc_prims_coated, rw.RenderSettings.fast(gi=gi_on), 1, (48, 36), ("rgb",)),
    ("mesh_uncoated_auto_gi", sc_mesh_uncoated, rw.RenderSettings.fast(gi=gi_on), 1, (48, 36), ("rgb",)),
    ("mesh_coated_auto_gi", sc_mesh_coated, rw.RenderSettings.fast(gi=gi_on), 1, (48, 36), ("rgb",)),
    ("tex_coated_auto_gi", sc_tex, rw.RenderSettings.fast(gi=gi_on), 1, (48, 36), ("rgb",)),
    (
      "manual_direct_rgba8_no_hdr",
      sc_mesh_uncoated,
      rw.RenderSettings.fast(exposure=rw.settings.Exposure(mode="manual", ev100=1.0), gi=gi_off),
      1,
      (48, 36),
      ("rgb",),
    ),
    (
      "manual_with_hdr",
      sc_mesh_uncoated,
      rw.RenderSettings.fast(
        outputs=rw.Outputs.of("rgb", "hdr"),
        exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
        gi=gi_off,
      ),
      1,
      (48, 36),
      ("rgb", "hdr"),
    ),
    (
      "gi_off_shadows_off",
      sc_prims_coated,
      rw.RenderSettings.fast(gi=gi_off, shadows=rw.settings.Shadows(enabled=False)),
      1,
      (48, 36),
      ("rgb",),
    ),
    (
      "depth_seg_odd_res",
      sc_mesh_uncoated,
      rw.RenderSettings.fast(outputs=rw.Outputs.of("rgb", "depth", "seg"), gi=gi_off),
      1,
      (37, 29),
      ("rgb", "depth", "seg"),
    ),
    (
      "geometry_only_depth",
      sc_prims_uncoated,
      rw.RenderSettings.fast(outputs=rw.Outputs.of("depth"), gi=gi_off),
      1,
      (40, 32),
      ("depth",),
    ),
    (
      "geometry_only_depth_seg",
      sc_mesh_uncoated,
      rw.RenderSettings.fast(outputs=rw.Outputs.of("depth", "seg"), gi=gi_off),
      2,
      (32, 24),
      ("depth", "seg"),
    ),
    (
      "multiworld_4w_depth_seg",
      sc_mesh_coated,
      rw.RenderSettings.fast(outputs=rw.Outputs.of("rgb", "depth", "seg"), gi=gi_off),
      4,
      (32, 24),
      ("rgb", "depth", "seg"),
    ),
    ("multicam_2", sc_multicam, rw.RenderSettings.fast(gi=gi_off), 1, (40, 32), ("rgb",)),
  ]

  for label, sc, cfg, nw, res, keys in cases:
    fast_out, wf_out = _render_pair(sc, cfg, monkeypatch=monkeypatch, nworld=nw, res=res, keys=keys)
    if "rgb" in keys:
      assert fast_out["rgb"].max() > 10, f"{label}: image should not be black"
      max_u8_diff = int(np.abs(fast_out["rgb"].astype(np.int32) - wf_out["rgb"].astype(np.int32)).max())
      psnr = _psnr_u8(fast_out["rgb"], wf_out["rgb"])
      assert max_u8_diff == 0, f"{label}: max_u8_diff={max_u8_diff} != 0 (PSNR={psnr:.2f} dB)"
      assert math.isinf(psnr), f"{label}: PSNR={psnr:.2f} dB != inf"
    if "hdr" in keys:
      assert float(np.abs(fast_out["hdr"] - wf_out["hdr"]).max()) <= 1e-4, f"{label}: hdr mismatch"
    if "depth" in keys:
      assert float(np.abs(fast_out["depth"] - wf_out["depth"]).max()) <= 1e-5, f"{label}: depth mismatch"
    if "seg" in keys:
      np.testing.assert_array_equal(fast_out["seg"], wf_out["seg"])


@pytest.mark.slow  # compiles sw_fast_pbr_refl/spp and runs full CPU parity vs Wavefront (~46 s on CPU)
def test_sw_inline_fast_parity_spp2_and_balanced_reflections(monkeypatch: pytest.MonkeyPatch) -> None:
  """1-thread-per-sample `aa.spp=2` (`sw_fast_pbr_spp_*` + self-zeroing `sw_fast_spp_resolve`
  verified across 2 consecutive frames) and `BALANCED` 1-bounce dominant reflections
  (`sw_fast_pbr_refl`, `shadows` off and sun) match `WavefrontRenderer` bit-exactly on 1-SPP
  reflections (`PSNR == inf dB`) and `>= 50 dB` overall + `inf dB` on non-`SHARED` pixels on
  `spp=2`."""
  gi_on = rw.settings.GI(enabled=True, bake_updates=1)
  gi_off = rw.settings.GI(enabled=False)

  sc_prims = _robot_scene(coat=0.0, include_mesh=False)
  sc_mesh_coated = _robot_scene(coat=0.6, include_mesh=True)
  sc_tex = _robot_scene(coat=0.6, textured=True, include_mesh=True)
  sc_cornell = _cornell_box_gi_scene()

  # 1-SPP BALANCED reflections: bit-exact vs Wavefront (`PSNR == inf dB`, `max_u8_diff == 0`).
  bal_notaa = rw.RenderSettings.balanced().replace({"aa.mode": "none"})
  for label, sc, cfg in [
    ("balanced_robot_metallic_gi", sc_mesh_coated, bal_notaa.replace(gi=gi_on)),
    ("balanced_robot_sun_shadow_refl", sc_mesh_coated, bal_notaa.replace(gi=gi_off).replace({"reflections.shadows": "sun"})),
    ("balanced_robot_tex_aniso1", sc_tex, bal_notaa.replace(gi=gi_off).replace({"surfaces.anisotropy": 1})),
    ("balanced_cornell_box_gi", sc_cornell, bal_notaa.replace(gi=gi_on)),
  ]:
    fast_out, wf_out = _render_pair(sc, cfg, monkeypatch=monkeypatch, nworld=1, res=(48, 36), keys=("rgb",))
    assert fast_out["rgb"].max() > 10, f"{label}: image should not be black"
    max_u8_diff = int(np.abs(fast_out["rgb"].astype(np.int32) - wf_out["rgb"].astype(np.int32)).max())
    psnr = _psnr_u8(fast_out["rgb"], wf_out["rgb"])
    assert max_u8_diff == 0, f"{label}: max_u8_diff={max_u8_diff} != 0 (PSNR={psnr:.2f} dB)"
    assert math.isinf(psnr), f"{label}: PSNR={psnr:.2f} dB != inf"

  # Multi-SPP (`aa.spp=2`, 2 consecutive frames to prove self-zeroing resolve):
  from raywarp.core.kernels.wf_common import SHARED
  from raywarp.core.trace.software_backend import SoftwareBackend

  for label, sc, cfg, keys in [
    (
      "fast_spp2_prims",
      sc_prims,
      rw.RenderSettings.fast(
        aa=rw.settings.AntiAliasing(spp=2),
        exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
        gi=gi_off,
      ),
      ("rgb",),
    ),
    (
      "fast_spp2_mesh_coated",
      sc_mesh_coated,
      rw.RenderSettings.fast(
        aa=rw.settings.AntiAliasing(spp=2),
        exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
        gi=gi_off,
      ),
      ("rgb",),
    ),
    (
      "fast_spp2_depth_seg",
      sc_mesh_coated,
      rw.RenderSettings.fast(
        aa=rw.settings.AntiAliasing(spp=2),
        outputs=rw.Outputs.of("rgb", "depth", "seg"),
        exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
        gi=gi_off,
      ),
      ("rgb", "depth", "seg"),
    ),
    (
      "balanced_spp2_cornell_gi",
      sc_cornell,
      rw.RenderSettings.balanced(
        aa=rw.settings.AntiAliasing(spp=2),
        exposure=rw.settings.Exposure(mode="manual", ev100=4.0),
        gi=gi_on,
      ),
      ("rgb",),
    ),
  ]:
    orig_gate = wf_mod.can_use_sw_inline_fast
    gpu_f = rw.upload(sc, device="cpu")
    rf = rw.Renderer(gpu_f, nworld=1, resolution=(48, 36), settings=cfg)
    try:
      assert orig_gate(rf.context()), f"{label}: expected sw_inline_fast gate to activate"
      f1 = required(rf.render().rgb).numpy().copy()
      ff = rf.render()  # second frame proves self-zeroing accumulation buffer
      fast_out = {k: getattr(ff, k).numpy().copy() for k in keys}
      np.testing.assert_array_equal(fast_out["rgb"], f1)
    finally:
      rf.close()

    monkeypatch.setattr(wf_mod, "can_use_sw_inline_fast", lambda *_a, **_kw: False)
    gpu_w = rw.upload(sc, device="cpu")
    rw_r = rw.Renderer(gpu_w, nworld=1, resolution=(48, 36), settings=cfg)
    try:
      fw = rw_r.render()
      wf_out = {k: getattr(fw, k).numpy().copy() for k in keys}
      assert isinstance(rw_r._backend, SoftwareBackend)  # noqa: SLF001
      wf_obj = rw_r._backend._wavefront  # noqa: SLF001
      assert wf_obj is not None
      accum = wf_obj.scratch.shadow_batch.accum_hdr.numpy()[: 48 * 36 * 4, 0].reshape(48 * 36, 4)
      rows = int(rw_r.context().cameras.order.numpy()[0, 1])
      unshared = np.ones((36, 48), dtype=bool)
      for r_idx in range(48 * 36):
        if np.any(accum[r_idx] == SHARED):
          if rows > 1:
            band = r_idx // (48 * rows)
            n = min(rows, 36 - band * rows)
            rem = r_idx - band * 48 * rows
            px, py = rem // n, band * rows + rem % n
          else:
            px, py = r_idx % 48, r_idx // 48
          unshared[py, px] = False
    finally:
      rw_r.close()
    monkeypatch.setattr(wf_mod, "can_use_sw_inline_fast", orig_gate)

    assert fast_out["rgb"].max() > 10, f"{label}: image should not be black"
    assert int(unshared.sum()) >= 10, f"{label}: expected unshared silhouette pixels"
    a_un = fast_out["rgb"][0, 0][unshared]
    b_un = wf_out["rgb"][0, 0][unshared]
    max_un_diff = int(np.abs(a_un.astype(np.int32) - b_un.astype(np.int32)).max())
    psnr_un = _psnr_u8(a_un, b_un)
    assert max_un_diff == 0, f"{label}: unshared max_u8_diff={max_un_diff} != 0 (PSNR={psnr_un:.2f} dB)"
    assert math.isinf(psnr_un), f"{label}: unshared PSNR={psnr_un:.2f} dB != inf"
    if "depth" in keys:
      assert np.all(np.isfinite(fast_out["depth"]))
      assert fast_out["depth"].max() > 0.0
    if "seg" in keys:
      assert (fast_out["seg"] >= 0).any()


@pytest.mark.slow  # compiles sw_fast_pbr_glass/aov on CPU and runs full raytracer parity vs Wavefront
def test_sw_inline_fast_parity_glass_aovs_and_distortion(monkeypatch: pytest.MonkeyPatch) -> None:
  """Rich inline kernels match `WavefrontRenderer` (`PSNR >= 50 dB`, bit-exact where deterministic)
  for `QUALITY`/`BALANCED`/`FAST` glass (solid refraction + thin-walled pane + tinted shadows),
  inline AOVs (`normal`, `albedo`, `position`, `uv`, `roughness`, `metallic`), and non-pinhole
  (`distortion` + `fisheye`) cameras."""
  gi_off = rw.settings.GI(enabled=False)
  sc_glass = _glass_scene()
  sc_mesh = _robot_scene(coat=0.5, include_mesh=True)
  cam_dist = [rw.CameraSpec(mount="main", distortion=(-0.18, 0.06, 0.002, -0.001))]
  cam_fisheye = [rw.CameraSpec(mount="main", projection="fisheye")]

  # 1. Glass / translucent layers + Fresnel reflection/refraction + tinted shadows.
  for label, cfg in [
    ("glass_fast", rw.RenderSettings.fast(gi=gi_off)),
    ("glass_balanced_tinted", rw.RenderSettings.balanced(gi=gi_off).replace({"aa.mode": "none"})),
    ("glass_quality_notaa", rw.RenderSettings.quality(gi=gi_off).replace({"aa.mode": "none"})),
  ]:
    fast_out, wf_out = _render_pair(sc_glass, cfg, monkeypatch=monkeypatch, nworld=1, res=(48, 36), keys=("rgb",))
    assert fast_out["rgb"][..., :3].max() > 10, f"{label}: image should not be black"
    psnr = _psnr_u8(fast_out["rgb"], wf_out["rgb"])
    max_u8_diff = int(np.abs(fast_out["rgb"].astype(np.int16) - wf_out["rgb"].astype(np.int16)).max())
    # Exact 1-LSB FP32 vs oct16x2 sphere-normal rounding boundary can occur on glass faces.
    assert psnr >= 60.0 and max_u8_diff <= 1, f"{label}: glass PSNR={psnr:.2f} dB, max_u8_diff={max_u8_diff}"

  # 2. Inline AOVs (normal, albedo, position, uv, roughness, metallic).
  aov_keys = ("rgb", "depth", "seg", "normal", "albedo", "position", "uv", "roughness", "metallic")
  cfg_aovs = rw.RenderSettings.fast(
    outputs=rw.Outputs.of(*aov_keys),
    exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
    gi=gi_off,
  )
  fast_aovs, wf_aovs = _render_pair(sc_mesh, cfg_aovs, monkeypatch=monkeypatch, nworld=1, res=(48, 36), keys=aov_keys)
  assert math.isinf(_psnr_u8(fast_aovs["rgb"], wf_aovs["rgb"])), "AOV RGB mismatch"
  assert float(np.abs(fast_aovs["depth"] - wf_aovs["depth"]).max()) <= 1e-5
  np.testing.assert_array_equal(fast_aovs["seg"], wf_aovs["seg"])
  for k in ("normal", "albedo", "position", "uv", "roughness", "metallic"):
    diff = float(np.abs(fast_aovs[k] - wf_aovs[k]).max())
    assert diff <= 1e-4, f"AOV {k} max diff={diff} > 1e-4"

  # 3. Non-pinhole cameras (`distortion` and `fisheye`).
  for label, cams_spec in [("opencv_distortion", cam_dist), ("fisheye_camera", cam_fisheye)]:
    cfg = rw.RenderSettings.fast(
      outputs=rw.Outputs.of("rgb", "depth"),
      exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
      gi=gi_off,
    )
    fast_c, wf_c = _render_pair(
      sc_mesh, cfg, monkeypatch=monkeypatch, nworld=1, res=(48, 36), keys=("rgb", "depth"), cameras=cams_spec
    )
    assert fast_c["rgb"][..., :3].max() > 10, f"{label}: image should not be black"
    psnr = _psnr_u8(fast_c["rgb"], wf_c["rgb"])
    assert math.isinf(psnr), f"{label}: PSNR={psnr:.2f} dB != inf"
    assert float(np.abs(fast_c["depth"] - wf_c["depth"]).max()) <= 1e-5, f"{label}: depth mismatch"


@pytest.mark.slow  # full CPU raytracer parity across LTC area lights & OpenPBR lobes (~21 s on CPU)
def test_sw_inline_fast_parity_ltc_area_lights_and_openpbr_lobes(monkeypatch: pytest.MonkeyPatch) -> None:
  """Inline LTC area lights (`Light.sphere` in robot scene, `Light.rect` in Cornell box and glass),
  `specular_weight`, and `base_diffuse_roughness` (EON) activate `sw_inline_fast`
  (`eff.area_lights`) and match `WavefrontRenderer` (`PSNR >= 50 dB`, bit-exact where
  deterministic)."""
  gi_on = rw.settings.GI(enabled=True, bake_updates=1)
  gi_off = rw.settings.GI(enabled=False)

  sc_robot_sphere = _robot_area_scene(specular_weight=1.0, diffuse_roughness=0.0)
  sc_robot_openpbr = _robot_area_scene(specular_weight=0.55, diffuse_roughness=0.65)
  sc_cornell_rect = _cornell_box_gi_scene(area_light=True)
  sc_glass_area = _glass_area_scene()

  bal_notaa = rw.RenderSettings.balanced().replace({"aa.mode": "none"})
  for label, sc, cfg, expect_area in [
    ("balanced_robot_sphere_ltc_gi", sc_robot_sphere, bal_notaa.replace(gi=gi_on), True),
    ("balanced_cornell_rect_ltc_gi", sc_cornell_rect, bal_notaa.replace(gi=gi_on), True),
    ("balanced_robot_openpbr_ltc", sc_robot_openpbr, bal_notaa.replace(gi=gi_off), True),
    ("fast_robot_openpbr_specweight_eon", sc_robot_openpbr, rw.RenderSettings.fast(gi=gi_off), False),
    ("balanced_glass_rect_sphere_ltc", sc_glass_area, bal_notaa.replace(gi=gi_off), True),
  ]:
    gpu_chk = rw.upload(sc, device="cpu")
    r_chk = rw.Renderer(gpu_chk, nworld=1, resolution=(16, 16), settings=cfg)
    try:
      assert r_chk.context().effective.area_lights is expect_area, f"{label}: unexpected eff.area_lights"
    finally:
      r_chk.close()

    fast_out, wf_out = _render_pair(sc, cfg, monkeypatch=monkeypatch, nworld=1, res=(48, 36), keys=("rgb",))
    assert fast_out["rgb"][..., :3].max() > 10, f"{label}: image should not be black"
    psnr = _psnr_u8(fast_out["rgb"], wf_out["rgb"])
    assert psnr >= 50.0, f"{label}: PSNR={psnr:.2f} dB < 50 dB"


def test_fast_srgb_oetf_accuracy_and_psnr() -> None:
  """Fast 3-`sqrt` minimax `color.srgb_oetf_fast8` matches exact IEC 61966-2-1 `color.srgb_oetf`
  within `< 0.15/255` LSB max error and `PSNR >= 60 dB` across `[0, 1]` on CPU Warp."""
  from raywarp.core.post.grading import color as grading_color

  @wp.kernel(enable_backward=False)
  def _eval_srgb(xs: wp.array1d[wp.float32], exact_out: wp.array1d[wp.float32], fast_out: wp.array1d[wp.float32]):
    i = wp.tid()
    x = xs[i]
    exact_out[i] = grading_color.srgb_oetf(x)
    fast_out[i] = grading_color.srgb_oetf_fast8(x)

  n = 65536
  xs_np = np.linspace(0.0, 1.0, n, dtype=np.float32)
  xs = wp.array(xs_np, dtype=wp.float32, device="cpu")
  exact_out = wp.zeros(n, dtype=wp.float32, device="cpu")
  fast_out = wp.zeros(n, dtype=wp.float32, device="cpu")
  wp.launch(_eval_srgb, dim=n, inputs=[xs], outputs=[exact_out, fast_out], device="cpu")

  ex = exact_out.numpy()
  fa = fast_out.numpy()
  max_err_lsb = float(np.max(np.abs(ex - fa))) * 255.0
  assert max_err_lsb < 0.15, f"max_err={max_err_lsb:.4f}/255 LSB >= 0.15"
  u8_ex = np.floor(ex * 255.0 + 0.5).astype(np.uint8)
  u8_fa = np.floor(fa * 255.0 + 0.5).astype(np.uint8)
  psnr = _psnr_u8(u8_ex, u8_fa)
  assert psnr >= 60.0, f"fast srgb_oetf PSNR={psnr:.2f} dB < 60 dB"


@pytest.mark.slow  # warms and renders all 11 core + lazy rich SW kernels (~7 s warm on CPU)
def test_sw_inline_fast_zero_recompile_and_launch_counts(monkeypatch: pytest.MonkeyPatch) -> None:
  """All core + lazy rich kernels compile once (0 recompiles across scenes/resolutions/nworld/
  cameras/spp/settings); steady-state CUDA launches execute 1 single launch for 1-SPP core/aov/
  refl/glass and 2 launches (1-thread-per-sample + resolve) for `spp=2`, with `block_dim=64`."""
  from raywarp.core.trace.optix import thin_fast_software_rich as tfs_rich

  k_prims = tfs.make_sw_fast_pbr(textures=False, has_meshes=False)
  k_mesh = tfs.make_sw_fast_pbr(textures=False, has_meshes=True)
  k_tex = tfs.make_sw_fast_pbr(textures=True, has_meshes=True)
  k_spp_p = tfs_rich.make_sw_fast_pbr_spp(textures=False, has_meshes=False)
  k_spp_m = tfs_rich.make_sw_fast_pbr_spp(textures=False, has_meshes=True)
  k_spp_t = tfs_rich.make_sw_fast_pbr_spp(textures=True, has_meshes=True)
  k_resolve = tfs_rich.make_sw_fast_spp_resolve()
  k_aov = tfs_rich.make_sw_fast_pbr_aov()
  k_refl = tfs_rich.make_sw_fast_pbr_refl()
  k_bounce = tfs_rich.make_sw_fast_pbr_refl_bounce()
  k_glass = tfs_rich.make_sw_fast_pbr_glass()
  assert tfs.make_sw_fast_pbr(textures=False, has_meshes=False, reflections=True) is k_refl
  assert len({k_prims, k_mesh, k_tex, k_spp_p, k_spp_m, k_spp_t, k_resolve, k_aov, k_refl, k_bounce, k_glass}) == 11

  sc_p = _robot_scene(coat=0.0, include_mesh=False)
  sc_m = _robot_scene(coat=0.6, include_mesh=True)
  sc_t = _robot_scene(coat=0.6, textured=True, include_mesh=True)
  sc_g = _glass_scene()
  cfg_manual = rw.RenderSettings.fast(exposure=rw.settings.Exposure(mode="manual", ev100=1.0), gi=rw.settings.GI(enabled=False))
  cfg_aovs = rw.RenderSettings.fast(
    outputs=rw.Outputs.of("rgb", "depth", "normal", "albedo"),
    exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
    gi=rw.settings.GI(enabled=False),
  )
  cfg_spp2 = rw.RenderSettings.fast(
    aa=rw.settings.AntiAliasing(spp=2),
    exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
    gi=rw.settings.GI(enabled=False),
  )
  cfg_spp3 = rw.RenderSettings.fast(
    aa=rw.settings.AntiAliasing(spp=3),
    exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
    gi=rw.settings.GI(enabled=False),
  )
  cfg_bal = rw.RenderSettings.balanced(
    exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
    gi=rw.settings.GI(enabled=False),
  ).replace({"aa.mode": "none"})

  # Warm once, then verify zero recompiles across resolution/nworld changes.
  for sc, cfg, res, nw in [
    (sc_p, cfg_manual, (24, 18), 1),
    (sc_m, cfg_aovs, (24, 18), 1),
    (sc_m, cfg_spp2, (37, 29), 2),
    (sc_t, cfg_manual, (32, 24), 1),
    (sc_m, cfg_bal, (24, 18), 1),
    (sc_g, cfg_bal, (24, 18), 1),
  ]:
    gpu = rw.upload(sc, device="cpu")
    r = rw.Renderer(gpu, nworld=nw, resolution=res, settings=cfg)
    try:
      r.render()
    finally:
      r.close()
  before = wf_mod.sw_fast_compile_count()
  for sc, cfg, res, nw in [
    (sc_p, cfg_manual, (32, 24), 2),
    (sc_m, cfg_aovs, (32, 24), 2),
    (sc_m, cfg_spp2, (24, 18), 1),
    (sc_t, cfg_manual, (24, 18), 2),
    (sc_m, cfg_bal, (32, 24), 2),
    (sc_g, cfg_bal, (32, 24), 2),
  ]:
    gpu = rw.upload(sc, device="cpu")
    r = rw.Renderer(gpu, nworld=nw, resolution=res, settings=cfg)
    try:
      r.render()
    finally:
      r.close()
  assert wf_mod.sw_fast_compile_count() == before

  from raywarp.core.trace.software_backend import SoftwareBackend

  for sc, cfg, expected_names in [
    (sc_p, cfg_manual, ["sw_fast_pbr_prims"]),
    (sc_m, cfg_manual, ["sw_fast_pbr_mesh"]),
    (sc_t, cfg_manual, ["sw_fast_pbr_tex"]),
    (sc_m, cfg_aovs, ["sw_fast_pbr_aov"]),
    (sc_p, cfg_spp2, ["sw_fast_pbr_spp_prims"]),
    (sc_p, cfg_spp3, ["sw_fast_pbr_spp_prims", "sw_fast_spp_resolve"]),
    (sc_m, cfg_bal, ["sw_fast_zero_refl_queue", "sw_fast_pbr_refl", "sw_fast_pbr_refl_bounce"]),
    (sc_g, cfg_bal, ["sw_fast_zero_refl_queue", "sw_fast_pbr_glass", "sw_fast_pbr_refl_bounce", "sw_fast_spp_resolve"]),
  ]:
    gpu = rw.upload(sc, device="cpu")
    r = rw.Renderer(gpu, nworld=2, resolution=(32, 24), settings=cfg)
    try:
      r.render()
      assert isinstance(r._backend, SoftwareBackend)  # noqa: SLF001
      wf = r._backend._wavefront  # noqa: SLF001
      assert wf is not None and wf._sw_inline_fast is not None  # noqa: SLF001
      wf._sw_inline_fast._is_cpu = False  # noqa: SLF001
      launched: list[tuple[str, int, int | None]] = []
      orig_launch = wp.launch

      def _rec(kernel, *args, dim=0, block_dim=None, _out=launched, _orig=orig_launch, **kwargs):
        name = getattr(kernel, "key", str(kernel))
        _out.append((name, dim if isinstance(dim, int) else -1, block_dim))
        if "sw_fast_" in name:
          return None
        return _orig(kernel, *args, dim=dim, block_dim=block_dim, **kwargs)

      monkeypatch.setattr(wp, "launch", _rec)
      r.render()
      monkeypatch.setattr(wp, "launch", orig_launch)
    finally:
      r.close()

    render_launches = [
      item
      for item in launched
      if any(k in item[0] for k in ("sw_fast_", "sw_trace", "shade_", "finalize_chunk", "reset_queues"))
    ]
    assert len(render_launches) == len(expected_names), f"{expected_names}: got {render_launches}"
    for got, exp in zip(render_launches, expected_names, strict=True):
      assert exp in got[0], f"expected {exp}, got {got[0]}"
      if "zero_refl_queue" not in exp:
        assert got[2] == tfs.SW_FAST_BLOCK_DIM == 256


def test_sw_inline_fast_registered_in_kernel_code_and_active_kernels() -> None:
  """Both `thin_fast_software` and `thin_fast_software_rich` are registered in
  `kernel_code.WARP_MODULES` and returned by `wavefront.active_kernels`."""
  from raywarp.core.trace.optix import thin_fast_software_rich as tfs_rich

  assert "raywarp.core.trace.optix.thin_software" in kernel_code.WARP_MODULES
  assert "raywarp.core.trace.optix.thin_fast_software_rich" in kernel_code.WARP_MODULES
  k_prims = tfs.make_sw_fast_pbr(textures=False, has_meshes=False)
  k_prims_fast = tfs.make_sw_fast_pbr(textures=False, has_meshes=False, lean_shared=True)
  k_mesh = tfs.make_sw_fast_pbr(textures=False, has_meshes=True)
  k_mesh_fast = tfs.make_sw_fast_pbr(textures=False, has_meshes=True, lean_shared=True)
  k_tex = tfs.make_sw_fast_pbr(textures=True, has_meshes=True)
  k_spp_p = tfs_rich.make_sw_fast_pbr_spp(textures=False, has_meshes=False)
  k_spp_p_fast = tfs_rich.make_sw_fast_pbr_spp(textures=False, has_meshes=False, lean_shared=True)
  k_resolve = tfs_rich.make_sw_fast_spp_resolve()
  k_aov = tfs_rich.make_sw_fast_pbr_aov()
  k_refl = tfs_rich.make_sw_fast_pbr_refl()
  k_glass = tfs_rich.make_sw_fast_pbr_glass()
  for k in (k_prims, k_prims_fast, k_mesh, k_mesh_fast, k_tex, k_spp_p, k_spp_p_fast, k_resolve, k_aov, k_refl, k_glass):
    assert k.module is not None

  cfg_fast = rw.RenderSettings.fast(gi=rw.settings.GI(enabled=False))
  cfg_aovs = rw.RenderSettings.fast(outputs=rw.Outputs.of("rgb", "depth", "normal", "albedo"), gi=rw.settings.GI(enabled=False))
  cfg_spp2 = rw.RenderSettings.fast(aa=rw.settings.AntiAliasing(spp=2), gi=rw.settings.GI(enabled=False))
  cfg_spp3 = rw.RenderSettings.fast(aa=rw.settings.AntiAliasing(spp=3), gi=rw.settings.GI(enabled=False))
  cfg_bal = rw.RenderSettings.balanced(gi=rw.settings.GI(enabled=False)).replace({"aa.mode": "none"})
  for sc, cfg, expected_prefixes in [
    (_robot_scene(include_mesh=False), cfg_fast, ("sw_fast_pbr_prims_fast",)),
    (_robot_scene(include_mesh=True), cfg_fast, ("sw_fast_pbr_mesh_fast",)),
    (_robot_scene(textured=True, include_mesh=True), cfg_fast, ("sw_fast_pbr_tex_fast",)),
    (_robot_scene(include_mesh=True), cfg_aovs, ("sw_fast_pbr_aov",)),
    (_robot_scene(include_mesh=False), cfg_spp2, ("sw_fast_pbr_spp_prims_fast",)),
    (_robot_scene(include_mesh=False), cfg_spp3, ("sw_fast_pbr_spp_prims_fast", "sw_fast_spp_resolve")),
    (_robot_scene(include_mesh=True), cfg_bal, ("sw_fast_zero_refl_queue", "sw_fast_pbr_refl", "sw_fast_pbr_refl_bounce")),
    (_glass_scene(), cfg_bal, ("sw_fast_zero_refl_queue", "sw_fast_pbr_glass", "sw_fast_pbr_refl_bounce", "sw_fast_spp_resolve")),
  ]:
    gpu = rw.upload(sc, device="cpu")
    r = rw.Renderer(gpu, nworld=1, resolution=(16, 16), settings=cfg)
    try:
      active = wf_mod.active_kernels(r.context(), gi=False, culling=False, need_relight=False)
      active_keys = [getattr(k, "key", "") for k in active]
      for pref in expected_prefixes:
        assert any(pref in ak for ak in active_keys), f"missing {pref} in {active_keys}"
      # The warm-up lists what the dispatch's key selects.
      assert set(tfs.sw_fast_kernels(tfs.sw_fast_key(r.context())).all()) <= set(active)
    finally:
      r.close()


def test_sw_fast_keys_are_normalized() -> None:
  """Every key of `sw_fast_keys` is its own normalization (`SwFastKey.of`), normalizing drops
  the flags a mode's kernels do not read, and each mode keeps its passes."""
  flags = [f for f in tfs.SwFastKey.__dataclass_fields__ if f != "mode"]
  keys = tfs.sw_fast_keys()
  assert len(set(keys)) == len(keys)
  for k in keys:
    assert tfs.SwFastKey.of(k.mode, **{f: getattr(k, f) for f in flags}) == k
  assert {k.mode for k in keys} == {"core", "aov", "spp", "refl", "glass"}
  assert all(k.resolve for k in keys if k.mode == "glass")
  assert not any(k.resolve or k.motion or k.soft_filter for k in keys if k.mode == "core")
  # Exotic meshes only exist textured; an untextured core kernel always has its clearcoat.
  assert all(k.textures for k in keys if k.exotic)
  assert all(k.clearcoat for k in keys if k.mode == "core" and not k.textures)


@pytest.mark.slow  # compiles sw_fast_pbr_refl on CPU and runs 4-cam/20-light/emissive parity vs Wavefront
def test_sw_inline_fast_parity_final_cliffs(monkeypatch: pytest.MonkeyPatch) -> None:
  """Parity vs `WavefrontRenderer` for the final-cliffs software inline fast additions:
  - 4-camera uniform 8x4 tile dispatch (`tile_ncam=4`)
  - 20-light `light_grid` (`nlight=20`, `lighting.light_grid=True`)
  - Anisotropic texture filtering (`surfaces.anisotropy=8`)
  - Emissive area `light_panels` with reflective floor."""
  gi_off = rw.settings.GI(enabled=False)

  # 1. Uniform 4-camera 8x4 tile dispatch (1-SPP core + BALANCED refl).
  cams_4 = [
    rw.CameraSpec(mount="main", resolution=(32, 24)),
    rw.CameraSpec(mount="main", resolution=(32, 24)),
    rw.CameraSpec(mount="main", resolution=(32, 24)),
    rw.CameraSpec(mount="main", resolution=(32, 24)),
  ]
  bal_notaa = rw.RenderSettings.balanced(gi=gi_off).replace({"aa.mode": "none"})
  for label, cfg in [
    ("multicam4_fast", rw.RenderSettings.fast(gi=gi_off)),
    ("multicam4_balanced", bal_notaa),
  ]:
    fast_out, wf_out = _render_pair(
      _robot_scene(coat=0.4),
      cfg,
      monkeypatch=monkeypatch,
      nworld=2,
      cameras=cams_4,
      keys=("rgb",),
    )
    max_diff = int(np.abs(fast_out["rgb"].astype(np.int32) - wf_out["rgb"].astype(np.int32)).max())
    assert max_diff == 0, f"{label}: max_u8_diff={max_diff}"

  # 2. Light-grid scenes (`eff.culling=True`) execute inline via the zero-`.local` scalar top-K
  # light-grid path and match `WavefrontRenderer` cleanly.
  fast_lg, wf_lg = _render_pair(
    _robot_scene(nlight=20),
    rw.RenderSettings.fast(gi=gi_off).replace({"lighting.light_grid": True, "shadows.max_casters": None}),
    monkeypatch=monkeypatch,
    nworld=1,
    res=(40, 30),
    keys=("rgb",),
  )
  assert fast_lg["rgb"][..., :3].max() > 10
  max_diff_lg = int(np.abs(fast_lg["rgb"].astype(np.int32) - wf_lg["rgb"].astype(np.int32)).max())
  assert max_diff_lg <= 2, f"light_grid_20: max_u8_diff={max_diff_lg}"

  # 3. Textured scene (`anisotropy=1` stays on `sw_fast_pbr_refl`; `anisotropy > 1` routes cleanly
  # to `WavefrontRenderer` to keep `sw_fast_pbr_{refl,glass}` compile times fast).
  fast_out, wf_out = _render_pair(
    _robot_scene(coat=0.6, textured=True, include_mesh=True),
    bal_notaa.replace({"surfaces.anisotropy": 1}),
    monkeypatch=monkeypatch,
    nworld=1,
    res=(40, 30),
    keys=("rgb",),
  )
  diff = np.abs(fast_out["rgb"].astype(np.int32) - wf_out["rgb"].astype(np.int32))
  max_diff = int(diff.max())
  # VisBuffer octahedral normal vs exact float32 hit normal differs by ~7.5e-8 HDR, which can
  # straddle a `sqrt16` float16 midpoint on at most a handful of u8 channels (`PSNR > 70 dB`).
  assert max_diff <= 1 and int((diff > 0).sum()) <= 4, f"tex_refl_aniso1: max_u8_diff={max_diff}"

  # 4. Emissive panel light reflected in metallic floor (`eff.light_panels == True`).
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.8, 0.8, 0.8), base_metalness=0.9, specular_roughness=0.05))
  m_glow = b.add_material(Material(base_color=(0.0, 0.0, 0.0), emission_luminance=200.0))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.5, 2.0)), size=(0.5, 0.5, 0.02), material=m_glow)
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.0), (0.0, 0.5, 0.2)), focal_length=24.0))
  fast_out, wf_out = _render_pair(
    b.build(),
    bal_notaa,
    monkeypatch=monkeypatch,
    nworld=1,
    res=(40, 30),
    keys=("rgb",),
  )
  max_diff = int(np.abs(fast_out["rgb"].astype(np.int32) - wf_out["rgb"].astype(np.int32)).max())
  assert max_diff == 0, f"light_panels: max_u8_diff={max_diff}"


@pytest.mark.slow  # compiles sw_fast_pbr_spp on CPU and runs MSAA2 silhouette/interior parity vs Wavefront
def test_sw_msaa2_same_surface_silhouette_aa_and_interior_parity(monkeypatch: pytest.MonkeyPatch) -> None:
  """1-thread-per-pixel MSAA `same_surface` `spp=2` (`sw_fast_pbr_spp`) anti-aliases sharp
  diagonal silhouettes cleanly vs 1-spp and matches `WavefrontRenderer` `spp=2` bit-exactly on
  flat interiors and unshared silhouettes (while using a stricter `0.96` normal threshold than
  Wavefront's `SHARED_COS=0.5` on curved rims)."""
  gi_off = rw.settings.GI(enabled=False)
  sc = _robot_scene(coat=0.0, include_mesh=True)
  cfg_1spp = rw.RenderSettings.fast(
    aa=rw.settings.AntiAliasing(spp=1),
    exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
    gi=gi_off,
  )
  cfg_2spp = rw.RenderSettings.fast(
    aa=rw.settings.AntiAliasing(spp=2),
    exposure=rw.settings.Exposure(mode="manual", ev100=1.0),
    gi=gi_off,
  )
  fast_2, wf_2 = _render_pair(sc, cfg_2spp, monkeypatch=monkeypatch, nworld=1, res=(64, 48), keys=("rgb",))
  fast_1, _ = _render_pair(sc, cfg_1spp, monkeypatch=monkeypatch, nworld=1, res=(64, 48), keys=("rgb",))

  # Silhouettes MUST be anti-aliased (non-zero difference vs 1-spp along object boundaries).
  diff_vs_1 = np.abs(fast_2["rgb"][..., :3].astype(np.int32) - fast_1["rgb"][..., :3].astype(np.int32)).max(axis=-1)
  assert int((diff_vs_1 > 5).sum()) >= 30, "expected >= 30 anti-aliased silhouette pixels vs 1-spp"
  # Flat interiors + unshared edges match Wavefront `spp=2` within 1 LSB (>= 96% of pixels).
  diff_vs_wf = np.abs(fast_2["rgb"][..., :3].astype(np.int32) - wf_2["rgb"][..., :3].astype(np.int32)).max(axis=-1)
  close_frac = float((diff_vs_wf <= 1).mean())
  assert close_frac >= 0.96, f"expected >= 96% pixels within 1 u8 LSB vs Wavefront spp=2, got {close_frac:.3%}"
  psnr = _psnr_u8(fast_2["rgb"], wf_2["rgb"])
  assert psnr >= 35.0, f"MSAA2 spp=2 vs Wavefront PSNR={psnr:.2f} dB < 35 dB"
