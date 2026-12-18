"""Targeted regression tests for integrations audit hardening across all 7 integrations."""

from __future__ import annotations

import ast
import dataclasses
import pathlib
import sys
import warnings
from collections.abc import Iterator
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.integrations import airsim, openfly, robolab
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.material import Material
from raywarp.scene.model.tables import Meshes
from raywarp.scene.model.types import InstanceKind


def _simple_scene() -> rw.GpuScene[None]:
  """Tiny lit scene on CPU for AirSim / OpenFly regression tests."""
  sb = SceneBuilder()
  mat = sb.add_material(Material(base_color=(0.8, 0.2, 0.2), specular_roughness=0.8))
  xf = np.eye(4, dtype=np.float32)
  xf[:3, 3] = [3.0, 0.0, 0.0]
  sb.add_instance(InstanceKind.BOX, material=mat, size=(0.5, 1.0, 1.0), xform=xf, path="/World/box")
  scene = sb.build().with_lighting(rw.Lighting(ambient=(0.6, 0.6, 0.6)))
  return rw.upload(scene, device="cpu")


# ---------------------------------------------------------------------------
# 1. Newton: _concat_meshes -1 sentinels, Hemisphere.envmap clamp, deformables, fisheye coverage
# ---------------------------------------------------------------------------


def test_newton_concat_meshes_preserves_negative_sentinels() -> None:
  """P0 #1: `_concat_meshes` keeps -1 sentinels intact instead of shifting them OOB."""
  from raywarp.integrations.newton.from_usd import _concat_meshes

  base = Meshes.from_arrays(
    {
      "points": np.zeros((4, 3), np.float32),
      "tris": np.array([[0, 1, 2], [0, 2, 3]], np.int32),
      "normals": np.tile([0.0, 0.0, 1.0], (4, 1)).astype(np.float32),
      "normal_idx": np.array([[0, 1, 2], [0, 2, 3]], np.int32),
      "uvs": np.zeros((4, 2), np.float32),
      "uv_idx": np.array([[0, 1, 2], [0, 2, 3]], np.int32),
      "uv1_idx": np.array([[0, 1, 2], [0, 2, 3]], np.int32),
      "colors": np.ones((4, 4), np.float32),
      "color_idx": np.array([[0, 1, 2], [0, 2, 3]], np.int32),
      "aabb": np.zeros((1, 2, 3), np.float32),
      "vert_adr": np.array([0], np.int32),
      "vert_num": np.array([4], np.int32),
      "tri_adr": np.array([0], np.int32),
      "tri_num": np.array([2], np.int32),
      "normal_adr": np.array([0], np.int32),
      "normal_num": np.array([4], np.int32),
      "uv_adr": np.array([0], np.int32),
      "uv_num": np.array([4], np.int32),
      "uv1_adr": np.array([0], np.int32),
      "uv1_num": np.array([4], np.int32),
      "color_adr": np.array([0], np.int32),
      "color_num": np.array([4], np.int32),
    }
  )
  # Second mesh has points/tris only: normal_adr, uv_adr, uv1_adr, color_adr are -1 sentinels.
  extra = Meshes.from_arrays(
    {
      "points": np.ones((3, 3), np.float32),
      "tris": np.array([[0, 1, 2]], np.int32),
      "normals": np.zeros((0, 3), np.float32),
      "normal_idx": np.zeros((0, 3), np.int32),
      "uvs": np.zeros((0, 2), np.float32),
      "uv_idx": np.zeros((0, 3), np.int32),
      "uv1_idx": np.zeros((0, 3), np.int32),
      "colors": np.zeros((0, 4), np.float32),
      "color_idx": np.zeros((0, 3), np.int32),
      "aabb": np.ones((1, 2, 3), np.float32),
      "vert_adr": np.array([0], np.int32),
      "vert_num": np.array([3], np.int32),
      "tri_adr": np.array([0], np.int32),
      "tri_num": np.array([1], np.int32),
      "normal_adr": np.array([-1], np.int32),
      "normal_num": np.array([0], np.int32),
      "uv_adr": np.array([-1], np.int32),
      "uv_num": np.array([0], np.int32),
      "uv1_adr": np.array([-1], np.int32),
      "uv1_num": np.array([0], np.int32),
      "color_adr": np.array([-1], np.int32),
      "color_num": np.array([0], np.int32),
    }
  )
  merged = _concat_meshes(base, extra)
  assert merged.vert_adr.tolist() == [0, 4]
  assert merged.tri_adr.tolist() == [0, 2]
  assert merged.normal_adr.tolist() == [0, -1]
  assert merged.uv_adr.tolist() == [0, -1]
  assert merged.uv1_adr.tolist() == [0, -1]
  assert merged.color_adr.tolist() == [0, -1]


def test_newton_hemisphere_envmap_non_negative_clamping() -> None:
  """P0 #19: `Hemisphere.envmap` never emits negative radiance texels when `sky > 5 * ground`."""
  pytest.importorskip("newton")
  from raywarp.integrations.newton.types import Hemisphere

  for up_axis in (0, 1, 2):
    env = Hemisphere(sky=(1.0, 1.0, 1.0), ground=(0.0, 0.0, 0.0)).envmap(up_axis, height=16)
    assert env.dtype == np.float32
    assert float(env.min()) >= 0.0
    assert float(env.max()) > 1.0  # sky hemisphere stays bright


def test_newton_deformables_copies_tri_color_once(monkeypatch: pytest.MonkeyPatch) -> None:
  """P2 #8: `particle_meshes` downloads `model.tri_color` once per model, not per component."""
  pytest.importorskip("newton")
  from raywarp.integrations.newton import deformables
  from raywarp.scene.model.report import LoadReport

  # Three disconnected triangles -> 3 components
  tris = wp.array(np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], np.int32), device="cpu")
  q = wp.array(np.zeros((9, 3), np.float32), device="cpu")
  colors = wp.array(np.full((3, 3), 0.5, np.float32), device="cpu")
  opacities = wp.array(np.ones(3, np.float32), device="cpu")
  model = SimpleNamespace(
    tri_count=3,
    tri_indices=tris,
    particle_q=q,
    particle_count=9,
    world_count=1,
    particle_world=None,
    particle_radius=None,
    tri_color=colors,
    tri_opacity=opacities,
  )

  orig = deformables.host_copy
  copied_ids: list[int] = []

  def spy(arr: wp.array) -> np.ndarray:
    copied_ids.append(id(arr))
    return orig(arr)

  monkeypatch.setattr(deformables, "host_copy", spy)
  pm = deformables.particle_meshes(model, LoadReport(), merge_worlds=False)  # type: ignore[arg-type]
  assert pm is not None and len(pm.parts) == 3
  assert copied_ids.count(id(colors)) == 1
  assert copied_ids.count(id(opacities)) == 1


def test_newton_sensor_fisheye_single_sample_zero_coverage_uses_clear_color() -> None:
  """P2 #9: Single-sample outside-lens pixels (`coverage == 0.0`) get `clear.color`."""
  pytest.importorskip("newton")
  from raywarp.integrations.newton.sensor import kernels as sk

  @wp.kernel(enable_backward=False)
  def _probe(clear: sk.Clear, want: sk.OutputSwitches, out: wp.array1d[wp.uint32]):
    # Background-shaded pixel (opaque white) with coverage=0.0 outside fisheye lens
    out[0] = sk.color_pixel(wp.uint32(0xFFFFFFFF), False, 0.0, clear, want)
    # Inside lens (coverage=1.0) with background keeps background color
    out[1] = sk.color_pixel(wp.uint32(0xFF112233), False, 1.0, clear, want)

  clear = sk.Clear()
  clear.color = wp.uint32(0xFF445566)
  want = sk.OutputSwitches()
  want.background = True
  want.multisample = False
  want.linear = False

  out = wp.zeros(2, dtype=wp.uint32, device="cpu")
  wp.launch(_probe, dim=1, inputs=[clear, want], outputs=[out], device="cpu")
  vals = out.numpy().tolist()
  assert vals[0] == 0xFF445566
  assert vals[1] == 0xFF112233


# ---------------------------------------------------------------------------
# 2. MuJoCo: meshless body light/cam, mjx.feed 0 D2H syncs, cpu.feed_mjdata,
#            from_gltf, render_context, skybox
# ---------------------------------------------------------------------------


def test_mujoco_from_usd_binds_light_and_camera_on_meshless_body(tmp_path: pathlib.Path) -> None:
  """P0 #18: USD cameras & lights under a meshless rigid body follow the body."""
  mujoco = pytest.importorskip("mujoco")
  mjw = pytest.importorskip("mujoco_warp")
  pytest.importorskip("pxr")
  from pxr import Gf, Usd, UsdGeom, UsdLux

  import raywarp.integrations.mujoco as mjr

  usd_path = tmp_path / "meshless.usda"
  stage = Usd.Stage.CreateNew(str(usd_path))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  UsdGeom.Xform.Define(stage, "/World")

  # Meshless wrist body with a camera and a light (no mesh geometry underneath)
  wrist = UsdGeom.Xform.Define(stage, "/World/wrist_mount")
  wrist.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.0))
  cam = UsdGeom.Camera.Define(stage, "/World/wrist_mount/wrist_cam")
  cam.AddTranslateOp().Set(Gf.Vec3d(0.1, 0.0, 0.0))
  light = UsdLux.SphereLight.Define(stage, "/World/wrist_mount/flashlight")
  light.CreateIntensityAttr(20.0)
  light.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.2, 0.0))

  # Static floor so the scene has at least one mesh
  floor = UsdGeom.Cube.Define(stage, "/World/floor")
  floor.CreateSizeAttr(2.0)
  stage.GetRootLayer().Save()

  mjcf = """
  <mujoco>
    <worldbody>
      <body name="wrist_mount" pos="0 0 1.0">
        <freejoint/>
        <geom type="sphere" size="0.05"/>
      </body>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(mjcf)
  wrist_bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "wrist_mount")
  _host, bridge = mjr.load_usd(mjm, usd_path, cache=None)
  assert bridge.matched_bodies["/World/wrist_mount"] == wrist_bid
  assert int(bridge.light_body[0]) == wrist_bid
  assert int(bridge.usd_camera_body[0]) == wrist_bid

  m = mjw.put_model(mjm)
  d = mjw.make_data(mjm, nworld=2)
  mjw.forward(m, d)
  gpu = mjr.scene(mjm, m, d, usd_stage=usd_path)
  assert isinstance(gpu.binding, mjr.MjwUsdBinding)
  xpos = d.xpos.numpy()
  xpos[1, wrist_bid] = np.array([2.5, -1.0, 1.0], dtype=np.float32)
  d.xpos.assign(xpos)
  gpu.binding.write_tables(d)
  slots = gpu.binding.slots(d)
  np.testing.assert_allclose(slots["light.pos"].numpy()[1, 0] - slots["light.pos"].numpy()[0, 0], [2.5, -1.0, 0.0], atol=1e-4)
  np.testing.assert_allclose(slots["camera.pos"].numpy()[1, 0] - slots["camera.pos"].numpy()[0, 0], [2.5, -1.0, 0.0], atol=1e-4)


def test_mujoco_mjx_feed_zero_d2h_syncs_on_steady_state(monkeypatch: pytest.MonkeyPatch) -> None:
  """P1 #1: `mjx.feed(d, state, model=m)` does ZERO `host_copy()` D2H syncs on step 2+."""
  mujoco = pytest.importorskip("mujoco")
  mjw = pytest.importorskip("mujoco_warp")
  from raywarp.integrations.mujoco import mjx

  # Stand-in for wp.from_jax so this test runs cleanly whether or not jax is installed.
  monkeypatch.setattr(mjx.wp, "from_jax", lambda arr, dtype=None: wp.array(np.asarray(arr), dtype=dtype, device="cpu"))

  xml = """
  <mujoco>
    <worldbody>
      <light pos="0 0 3" dir="0 0 -1"/>
      <body pos="0 0 0.5"><freejoint/><geom type="sphere" size="0.2"/></body>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)
  m = mjw.put_model(mjm)
  d = mjw.put_data(mjm, mjd, nworld=1)
  state = SimpleNamespace(
    geom_xpos=d.geom_xpos.numpy().copy(),
    geom_xmat=d.geom_xmat.numpy().copy(),
  )

  calls = 0
  orig = mjx.host_copy

  def counting_host_copy(arr: wp.array) -> np.ndarray:
    nonlocal calls
    calls += 1
    return orig(arr)

  monkeypatch.setattr(mjx, "host_copy", counting_host_copy)

  # Step 1 populates the per-model cache.
  mjx.feed(d, state, model=m)
  assert calls > 0

  # Steps 2..5 must perform ZERO host_copy() syncs.
  calls = 0
  for _ in range(4):
    mjx.feed(d, state, model=m)
  assert calls == 0

  # Moving light warns once on step 1, never on step 2+, and does 0 syncs on step 2+.
  moving_xml = """
  <mujoco>
    <worldbody>
      <body pos="0 0 1"><freejoint/><light pos="0 0 0" dir="0 0 -1"/><geom type="sphere" size="0.2"/></body>
    </worldbody>
  </mujoco>
  """
  mjm2 = mujoco.MjModel.from_xml_string(moving_xml)
  mjd2 = mujoco.MjData(mjm2)
  mujoco.mj_forward(mjm2, mjd2)
  m2 = mjw.put_model(mjm2)
  d2 = mjw.put_data(mjm2, mjd2, nworld=1)
  state2 = SimpleNamespace(
    geom_xpos=d2.geom_xpos.numpy().copy(),
    geom_xmat=d2.geom_xmat.numpy().copy(),
  )
  with warnings.catch_warnings(record=True) as w1:
    warnings.simplefilter("always")
    mjx.feed(d2, state2, model=m2)
  assert any("light_xpos" in str(w.message) for w in w1)

  calls = 0
  with warnings.catch_warnings(record=True) as w2:
    warnings.simplefilter("always")
    mjx.feed(d2, state2, model=m2)
  assert calls == 0
  assert not w2


def test_mujoco_cpu_feed_mjdata_skips_unused_fields() -> None:
  """P1 #3: `cpu.feed_mjdata` copies only `binding.DATA_SLOTS` and skips empty `flexvert_xpos`."""
  from raywarp.integrations.mujoco import cpu

  assert set(cpu.FIELDS) == {"geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat", "light_xpos", "light_xdir", "flexvert_xpos"}
  target = SimpleNamespace(
    geom_xpos=wp.zeros((1, 1), dtype=wp.vec3f, device="cpu"),
    geom_xmat=wp.zeros((1, 1), dtype=wp.mat33f, device="cpu"),
    flexvert_xpos=wp.zeros((1, 0), dtype=wp.vec3f, device="cpu"),
    qpos=wp.zeros((1, 7), dtype=wp.float32, device="cpu"),
    site_xpos=wp.zeros((1, 1), dtype=wp.vec3f, device="cpu"),
  )
  src = SimpleNamespace(
    geom_xpos=np.array([[1.0, 2.0, 3.0]], np.float64),
    geom_xmat=np.eye(3, dtype=np.float64).reshape(1, 9),
    flexvert_xpos=np.zeros((0, 3), np.float64),
    qpos=np.ones(7, np.float64),
    site_xpos=np.ones((1, 3), np.float64),
  )
  cpu.feed_mjdata(target, src)
  np.testing.assert_allclose(target.geom_xpos.numpy()[0, 0], [1.0, 2.0, 3.0])
  # Unused qpos & site_xpos were untouched (still zero).
  np.testing.assert_array_equal(target.qpos.numpy(), np.zeros((1, 7), np.float32))
  np.testing.assert_array_equal(target.site_xpos.numpy(), np.zeros((1, 1, 3), np.float32))


def test_mujoco_render_context_tuple_of_tuples_and_depth_scale() -> None:
  """P2 #5: `create_render_context` accepts tuple-of-tuples and `get_depth` checks `scale > 0`."""
  mujoco = pytest.importorskip("mujoco")
  mjw = pytest.importorskip("mujoco_warp")
  from raywarp.integrations.mujoco import render_context as rc_mod

  xml = """
  <mujoco>
    <worldbody>
      <camera name="c0" pos="0 -2 1" xyaxes="1 0 0 0 0 1"/>
      <camera name="c1" pos="2 0 1" xyaxes="0 1 0 0 0 1"/>
      <geom type="sphere" size="0.3"/>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  rc = rc_mod.create_render_context(mjm, nworld=1, cam_res=((32, 24), (48, 36)), render_depth=True)
  assert rc.cam_res == [(32, 24), (48, 36)]

  # Single (w, h) tuple broadcasts to both cameras.
  rc_single = rc_mod.create_render_context(mjm, nworld=1, cam_res=(32, 24), render_depth=True)
  assert rc_single.cam_res == [(32, 24), (32, 24)]

  m = mjw.put_model(mjm)
  d = mjw.make_data(mjm, nworld=1)
  mjw.forward(m, d)
  rc_mod.render(m, d, rc)
  depth_out = wp.zeros((1, 24, 32), dtype=float, device="cpu")
  for bad in (0.0, -2.0, float("nan"), float("inf")):
    with pytest.raises(ValueError, match="depth_scale"):
      rc_mod.get_depth(rc, 0, bad, depth_out)
  rc_mod.get_depth(rc, 0, 10.0, depth_out)
  assert rc.renderer is not None
  rc.renderer.close()


def test_mujoco_from_gltf_range_scale_opacity_clip_and_untextured_mask(tmp_path: pathlib.Path) -> None:
  """P2 #3: `from_gltf` scales `light.range`, clips opacity, and keeps untextured `MASK` alpha."""
  mujoco = pytest.importorskip("mujoco")
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  from raywarp.integrations.mujoco.from_gltf import convert

  # 1. Punctual light range scaled by scale * normalize factor
  quad_glb(tmp_path / "quad.glb")
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc.extensions = {"KHR_lights_punctual": {"lights": [{"type": "point", "intensity": 10.0, "range": 4.0}]}}
  doc.nodes.append(pygltflib.Node(translation=[0.0, 1.0, 0.0], extensions={"KHR_lights_punctual": {"light": 0}}))
  doc.scenes[0].nodes.append(len(doc.nodes) - 1)
  doc.extensionsUsed = ["KHR_lights_punctual"]
  doc.save_binary(str(tmp_path / "ranged.glb"))
  xml_path = convert(tmp_path / "ranged.glb", tmp_path / "out_range", scale=2.0, normalize=0.5)
  # 1x1 quad * 2.0 -> extent 2.0 -> normalize=0.5 -> factor 0.25 -> net scale 0.5 -> range 2.0
  assert 'range="2"' in xml_path.read_text()

  # 2. Opacity bake clips factor_alpha > 1.0 instead of wrapping uint8
  doc2 = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc2.materials[0].alphaMode = "MASK"
  doc2.materials[0].pbrMetallicRoughness.baseColorFactor = [1.0, 1.0, 1.0, 2.0]
  doc2.save_binary(str(tmp_path / "clip.glb"))
  m_clip = mujoco.MjModel.from_xml_path(str(convert(tmp_path / "clip.glb", tmp_path / "out_clip")))
  op_tex = int(m_clip.mat_texid[0][int(mujoco.mjtTextureRole.mjTEXROLE_OPACITY)])
  assert op_tex >= 0
  adr = int(m_clip.tex_adr[op_tex])
  w, h, c = int(m_clip.tex_width[op_tex]), int(m_clip.tex_height[op_tex]), int(m_clip.tex_nchannel[op_tex])
  assert int(m_clip.tex_data[adr : adr + w * h * c].max()) == 255

  # 3. Untextured MASK with baseColorFactor[3] < alphaCutoff becomes invisible (alpha = 0.0)
  doc3 = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc3.materials[0].alphaMode = "MASK"
  doc3.materials[0].alphaCutoff = 0.5
  doc3.materials[0].pbrMetallicRoughness.baseColorTexture = None
  doc3.materials[0].pbrMetallicRoughness.baseColorFactor = [1.0, 0.5, 0.2, 0.2]
  doc3.save_binary(str(tmp_path / "untex_mask.glb"))
  m_mask = mujoco.MjModel.from_xml_path(str(convert(tmp_path / "untex_mask.glb", tmp_path / "out_mask")))
  assert float(m_mask.mat_rgba[0, 3]) == 0.0


def test_mujoco_skybox_uses_clamp_address_mode(monkeypatch: pytest.MonkeyPatch) -> None:
  """P2 #6: `skybox.cube_equirect` configures `wp.Texture2D` with `CLAMP` address mode."""
  pytest.importorskip("mujoco")
  from raywarp.integrations.mujoco import skybox

  seen_address_modes: list[object] = []
  orig_tex = wp.Texture2D

  def spy_tex(*args: object, **kwargs: object) -> wp.Texture2D:
    seen_address_modes.append(kwargs.get("address_mode"))
    return orig_tex(*args, **kwargs)  # type: ignore[arg-type]

  monkeypatch.setattr(skybox.wp, "Texture2D", spy_tex)
  pixels = np.full((24, 4, 4), 128, dtype=np.uint8)
  env = skybox.cube_equirect(pixels, srgb=False, device=wp.get_device("cpu"), width=16)
  assert env.shape == (8, 16, 3)
  assert seen_address_modes == [wp.TextureAddressMode.CLAMP]


# ---------------------------------------------------------------------------
# 3. Isaac Lab & RoboLab: _clone_frames memoization & nested dict/list/tuple _patch
# ---------------------------------------------------------------------------


def test_isaaclab_clone_frames_memoizes_parent_transforms(monkeypatch: pytest.MonkeyPatch) -> None:
  """P1 #6: `_clone_frames` queries each shared parent transform once across clone roots."""
  pytest.importorskip("pxr")
  from pxr import Usd, UsdGeom

  from raywarp.formats.usd.stage import reader as usd_reader
  from raywarp.integrations.isaaclab.usd_source import _clone_frames, _private_view

  stage = Usd.Stage.CreateInMemory()
  UsdGeom.Xform.Define(stage, "/World/envs/env_0")
  view = _private_view(stage)

  calls: list[list[str]] = []
  orig = usd_reader.prim_transforms

  def spy(s: Usd.Stage, paths: list[str], time: float | None = None) -> np.ndarray:
    calls.append(list(paths))
    return orig(s, paths, time)

  monkeypatch.setattr(usd_reader, "prim_transforms", spy)
  roots = tuple(f"/World/envs/env_{i}" for i in range(16))
  origins = np.zeros((16, 3), dtype=np.float32)
  _clone_frames(view, stage, roots, origins)
  # Only 2 calls: 1 for prototype root_0 + 1 for shared parent "/World/envs" (NOT 15 calls!).
  assert len(calls) == 2
  assert calls[1] == ["/World/envs"]


@pytest.fixture
def _fake_isaaclab(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
  @dataclasses.dataclass
  class _RendererCfg:
    class_type: type | str = ""
    renderer_type: str = ""

  def _cfgclass(cls: type) -> type:
    for name, val in list(vars(cls).items()):
      if not name.startswith("_") and isinstance(val, dict | list | set):
        setattr(cls, name, dataclasses.field(default_factory=val.copy))
    return dataclasses.dataclass(cls)

  defs: dict[str, dict[str, object]] = {
    "isaaclab": {},
    "isaaclab.renderers": {"RenderBufferKind": str, "RenderBufferSpec": lambda c, d: (c, d)},
    "isaaclab.renderers.renderer_cfg": {"RendererCfg": _RendererCfg},
    "isaaclab.utils": {"configclass": _cfgclass},
  }
  with monkeypatch.context() as patch:
    for mod_name in list(sys.modules):
      if mod_name == "raywarp.integrations.isaaclab.cfg" or mod_name.startswith("isaaclab"):
        patch.delitem(sys.modules, mod_name, raising=False)
    for name, attrs in defs.items():
      mod = ModuleType(name)
      mod.__dict__.update(attrs)
      patch.setitem(sys.modules, name, mod)
    yield


def test_robolab_patch_recurses_into_dict_list_tuple_containers(_fake_isaaclab: None) -> None:
  """P2 #12: `robolab._patch` reaches cameras nested inside `dict`, `list`, and `tuple`."""
  del _fake_isaaclab

  @dataclasses.dataclass
  class CamCfg:
    name: str
    renderer_cfg: object = None

  @dataclasses.dataclass
  class RobotCfg:
    cam_dict: dict[str, CamCfg] = dataclasses.field(default_factory=lambda: {"a": CamCfg("a"), "b": CamCfg("b")})
    cam_list: list[CamCfg] = dataclasses.field(default_factory=lambda: [CamCfg("c")])
    cam_tuple: tuple[CamCfg, ...] = dataclasses.field(default_factory=lambda: (CamCfg("d"),))

  @dataclasses.dataclass
  class SceneCfg:
    robot: RobotCfg = dataclasses.field(default_factory=RobotCfg)
    extra_cams: list[dict[str, CamCfg]] = dataclasses.field(default_factory=lambda: [{"e": CamCfg("e")}])

  @dataclasses.dataclass
  class EnvCfg:
    scene: SceneCfg = dataclasses.field(default_factory=SceneCfg)

  env = EnvCfg()
  robolab.patch_env_cfg(env, fast=True)
  patched = [
    env.scene.robot.cam_dict["a"],
    env.scene.robot.cam_dict["b"],
    env.scene.robot.cam_list[0],
    env.scene.robot.cam_tuple[0],
    env.scene.extra_cams[0]["e"],
  ]
  for cam in patched:
    assert getattr(cam.renderer_cfg, "renderer_type", None) == "raywarp"
  # Every camera receives its own RaywarpRendererCfg instance.
  assert len({id(cam.renderer_cfg) for cam in patched}) == len(patched)


# ---------------------------------------------------------------------------
# 4. AirSim & OpenFlyV2: single-vehicle device slice download, yaw_in_radians, thread-safety AST
# ---------------------------------------------------------------------------


def test_airsim_sim_get_images_downloads_only_requested_vehicle_and_camera(monkeypatch: pytest.MonkeyPatch) -> None:
  """P1 #2: `simGetImages` slices `[vid, cid]` on device before `host_copy` and caches per call."""
  gpu = _simple_scene()
  shapes_copied: list[tuple[int, ...]] = []
  orig = airsim.host_copy

  def spy(arr: wp.array) -> np.ndarray:
    shapes_copied.append(tuple(arr.shape))
    return orig(arr)

  monkeypatch.setattr(airsim, "host_copy", spy)
  res = (24, 16)
  with airsim.RaywarpAirSimClient(gpu, vehicles=("d0", "d1", "d2"), cameras=("c0", "c1"), resolution=res) as client:
    reqs = [
      airsim.ImageRequest("c1", airsim.ImageType.Scene, pixels_as_float=False, compress=False),
      airsim.ImageRequest("c1", airsim.ImageType.Scene, pixels_as_float=False, compress=True),
      airsim.ImageRequest("c1", airsim.ImageType.DepthPlanar, pixels_as_float=True, compress=False),
      airsim.ImageRequest("c1", airsim.ImageType.DepthPerspective, pixels_as_float=True, compress=False),
    ]
    resps = client.simGetImages(reqs, vehicle_name="d2")
    assert len(resps) == 4
  # Only 2 single-(H, W) device slices downloaded (Scene once + Depth once), not (3, 2, H, W).
  assert len(shapes_copied) == 2
  assert shapes_copied[0] == (16, 24)
  assert shapes_copied[1] == (16, 24)


def test_openfly_yaw_in_radians_only_scales_yaw() -> None:
  """P2 #11: `render_trajectory(..., yaw_in_radians=True)` only scales `yaw` (pitch/roll in deg)."""
  gpu = _simple_scene()
  res = (24, 24)
  with openfly.RaywarpOpenFlyBridge(gpu, resolution=res, fov=90.0, nworld=2) as bridge:
    # Pitch down -26.5 deg from z=+1.5 sees the red box at (+3, 0, 0) regardless of yaw units.
    img_deg = bridge.render_trajectory([{"pos": [0.0, 0.0, 1.5], "pitch": -26.5, "yaw": 0.0}], yaw_in_radians=False)
    img_rad = bridge.render_trajectory([{"pos": [0.0, 0.0, 1.5], "pitch": -26.5, "yaw": 0.0}], yaw_in_radians=True)
    np.testing.assert_array_equal(img_deg, img_rad)


def test_integrations_leave_current_stream_and_device_alone() -> None:
  """No file in `raywarp/integrations/` calls bare `.numpy()` or process-wide device/stream APIs."""
  root = pathlib.Path(rw.__file__).parent / "integrations"
  forbidden = {"ScopedStream", "ScopedDevice", "set_stream", "set_device"}
  found: list[str] = []
  for path in root.rglob("*.py"):
    rel = path.relative_to(root.parent).as_posix()
    for node in ast.walk(ast.parse(path.read_text())):
      if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        continue
      name = node.func.attr
      if name == "numpy" and not node.args:
        receiver = ast.unparse(node.func.value)
        if "device='cpu'" not in receiver:
          found.append(f"{rel}:{node.lineno} {receiver}.numpy()")
      elif name in forbidden:
        found.append(f"{rel}:{node.lineno} {name}")
  assert not found, found
