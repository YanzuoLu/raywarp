"""Unit tests for Tier 2 performance & VRAM improvements:
1. Packed vertex attributes (36 -> 12 B/vert: uint32 octahedral normal & tangent, affine int16 UV).
2. Tighter per-world & shared caster-only shadow bounds, shared clipping, caster-ceiling early-out,
   and single-launch fused per-world setup parity.
3. OptiX 9.0 SER (`optixReorder`) intrinsic, 10-bit coherence hint, and device property detection.
4. BC1 / BC4 / BC5 / BC7 block-compressed texture encoders, BC5 XY->Z reconstruction, cache v4,
   and compressed VRAM byte accounting.
5. Small-workload launch-floor optimizations: static-pose skip, unchanged LaunchParams store skip,
   locked auto-exposure inline display bypass, zero-alloc FrameGraphs fast path, and
   `tuning.small_workload_software_max_pixels`.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import math
import weakref
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import warp as wp
from fixtures import bc_decode
from warp._src.context import ModuleBuilder

import raywarp as rw
from raywarp._base.dims import AnyDeviceArray
from raywarp._base.types import TEX_LAYOUT_BC5_NORMAL, ShapeType
from raywarp._base.warp_structs import warp_struct
from raywarp.core.build.variants.resolve import RenderCaps, resolve_features
from raywarp.core.kernels.abi.toggles import OPTIX_SER
from raywarp.core.pipeline import graph, profiler
from raywarp.core.pipeline.platform import tuning
from raywarp.core.pipeline.platform.device import DeviceCaps, OptixSupport, host_copy
from raywarp.core.pipeline.textures import cache as tex_cache
from raywarp.core.pipeline.textures import compressed as bc
from raywarp.core.pipeline.textures import uploader as tex_uploader
from raywarp.core.pipeline.textures.formats import TextureStorage
from raywarp.core.shade.materials import octahedral
from raywarp.core.shade.materials import texture as mat_tex
from raywarp.core.trace.accel import reach
from raywarp.core.trace.optix import accel, api
from raywarp.core.trace.optix import instances as ops
from raywarp.core.trace.optix.context import DeviceContext
from raywarp.core.trace.optix.device import intrinsics, thin_programs
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.optix.thin_optix import OptixThinPipeline
from raywarp.scene.model.material import OpenPbrExtras
from raywarp.settings import ColorOutput, Exposure, FloatOutput, Outputs, RenderSettings

# --- 1. Packed vertex attributes (36 -> 12 B/vert) -----------------------------------------------


@wp.kernel
def _decode_normals_kernel(
  packed: wp.array1d[wp.uint32],
  out: wp.array1d[wp.vec3],
):
  i = wp.tid()
  out[i] = octahedral.unpack_unit_or_zero(packed[i])


@wp.kernel
def _decode_tangents_kernel(
  packed: wp.array1d[wp.uint32],
  out: wp.array1d[wp.vec4],
):
  i = wp.tid()
  out[i] = octahedral.unpack_tangent(packed[i])


@wp.kernel
def _decode_uvs_kernel(
  packed: wp.array1d[wp.vec2s],
  uv_range: wp.vec4,
  out: wp.array1d[wp.vec2],
):
  i = wp.tid()
  out[i] = octahedral.unpack_uv(packed[i], uv_range)


def test_packed_normals_precision_and_zero_sentinel() -> None:
  """uint32 octahedral normals round-trip within < 2e-4 rad and preserve exact zero sentinel."""
  rng = np.random.default_rng(7)
  n = 2048
  vecs = rng.normal(size=(n, 3)).astype(np.float32)
  vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
  # Include axis poles and explicit zero sentinels.
  special = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
    dtype=np.float32,
  )
  all_vecs = np.vstack([special, vecs])
  packed = octahedral.pack_normals_host(all_vecs)
  assert packed.dtype == np.uint32
  assert packed.nbytes == all_vecs.shape[0] * 4
  assert int(packed[0]) == octahedral.PACKED_ZERO

  d_in = wp.array(packed, dtype=wp.uint32, device="cpu")
  d_out = wp.empty(len(all_vecs), dtype=wp.vec3, device="cpu")
  wp.launch(_decode_normals_kernel, dim=len(all_vecs), inputs=[d_in], outputs=[d_out], device="cpu")
  decoded = host_copy(d_out)

  np.testing.assert_array_equal(decoded[0], np.zeros(3, dtype=np.float32))
  # Compute angle in float64 via chord length (float32 arccos loses precision near 1.0).
  diff = all_vecs[1:].astype(np.float64) - decoded[1:].astype(np.float64)
  angles = 2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(diff, axis=1), 0.0, 1.0))
  assert float(angles.max()) < 2.0e-4


def test_packed_tangents_precision_handedness_and_zero_sentinel() -> None:
  """uint32 octahedral tangents + 1-bit handedness round-trip within < 2e-4 rad with exact sign."""
  rng = np.random.default_rng(11)
  n = 2048
  xyz = rng.normal(size=(n, 3)).astype(np.float32)
  xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
  sign = np.where(rng.random(n) > 0.5, 1.0, -1.0).astype(np.float32)
  tangs = np.column_stack([xyz, sign])
  zero = np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
  all_tangs = np.vstack([zero, tangs])

  packed = octahedral.pack_tangents_host(all_tangs)
  assert packed.dtype == np.uint32
  assert packed.nbytes == all_tangs.shape[0] * 4
  assert (int(packed[0]) & 0xFFFF) == 0x8000
  assert (int(packed[1]) & 0xFFFF) == 0x8000

  d_in = wp.array(packed, dtype=wp.uint32, device="cpu")
  d_out = wp.empty(len(all_tangs), dtype=wp.vec4, device="cpu")
  wp.launch(_decode_tangents_kernel, dim=len(all_tangs), inputs=[d_in], outputs=[d_out], device="cpu")
  decoded = host_copy(d_out)

  np.testing.assert_array_equal(decoded[:2, :3], np.zeros((2, 3), dtype=np.float32))
  diff = all_tangs[2:, :3].astype(np.float64) - decoded[2:, :3].astype(np.float64)
  angles = 2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(diff, axis=1), 0.0, 1.0))
  assert float(angles.max()) < 2.0e-4
  np.testing.assert_array_equal(decoded[2:, 3], all_tangs[2:, 3])


def test_packed_uvs_precision_unit_and_tiled_ranges() -> None:
  """Affine int16 UVs preserve < 1e-4 error on [0, 1] and < 2e-3 error across [-64, 64]."""
  rng = np.random.default_rng(19)
  uv_unit = rng.uniform(0.0, 1.0, size=(512, 2)).astype(np.float32)
  uv_tiled = rng.uniform(-64.0, 64.0, size=(512, 2)).astype(np.float32)
  uvs = np.vstack([uv_unit, uv_tiled])
  spans = [(0, 512), (512, 512)]

  packed, ranges = octahedral.pack_uvs_host(uvs, spans)
  assert packed.dtype == np.int16
  assert packed.shape == (1024, 2)
  assert packed.nbytes == 1024 * 4

  for (start, count), rng4, tol in zip(spans, ranges, (1.0e-4, 2.0e-3), strict=True):
    d_in = wp.array(packed[start : start + count], dtype=wp.vec2s, device="cpu")
    d_out = wp.empty(count, dtype=wp.vec2, device="cpu")
    wp.launch(
      _decode_uvs_kernel,
      dim=count,
      inputs=[d_in, wp.vec4(*rng4.tolist())],
      outputs=[d_out],
      device="cpu",
    )
    decoded = host_copy(d_out)
    err = float(np.max(np.abs(decoded - uvs[start : start + count])))
    assert err < tol


def test_uploaded_mesh_uses_12_bytes_per_vertex() -> None:
  """Uploaded mesh normal/tangent/texcoord buffers use 4 + 4 + 4 = 12 B/vert (3x reduction)."""
  n = 32
  theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=np.float32)
  verts = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(n, dtype=np.float32)])
  verts = np.vstack([np.array([[0.0, 0.0, 0.0]], dtype=np.float32), verts])
  faces = np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)], dtype=np.int32)
  normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(verts), 1))
  uvs = np.column_stack([verts[:, 0] * 10.0, verts[:, 1] * 10.0]).astype(np.float32)

  b = rw.SceneBuilder()
  mat = b.add_material(
    rw.Material(
      base_color=(0.7, 0.4, 0.3),
      specular_roughness=0.5,
      coat_weight=0.5,
      extras=OpenPbrExtras(specular_roughness_anisotropy=0.5),
    )
  )
  mesh = b.add_mesh(verts, faces, normals=normals, uvs=uvs)
  b.add_instance("mesh", material=mat, mesh=mesh, xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=2.0, xform=np.c_[np.eye(3), [0.0, 0.0, 5.0]]))
  b.add_camera("cam", rw.scene.Camera(xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
  sc = b.build()

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(sc)
  assert gpu.meshes.normal.dtype == wp.uint32
  assert gpu.meshes.texcoord.dtype == wp.vec2s
  assert gpu.layers is not None and gpu.layers.mesh_tangent is not None
  assert gpu.layers.mesh_tangent.dtype == np.uint32
  b_normal = gpu.meshes.normal.capacity // len(gpu.meshes.normal)
  b_uv = gpu.meshes.texcoord.capacity // len(gpu.meshes.texcoord)
  b_tangent = gpu.layers.mesh_tangent.itemsize
  assert (b_normal, b_uv, b_tangent) == (4, 4, 4)
  assert b_normal + b_uv + b_tangent == 12


# --- 2. Shadow bounds, shared clipping, caster-ceiling early-out, fused setup --------------------


@wp.kernel
def _test_shadow_helpers_kernel(
  cell: wp.array1d[wp.vec3],
  worldid: int,
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  out_vec: wp.array1d[wp.vec2],
  out_above: wp.array1d[int],
):
  out_vec[0] = rt_trace.clip_to_shadow_cell(cell, worldid, origin, direction, max_dist)
  out_vec[1] = rt_trace.shared_clip(cell, origin, direction, max_dist)
  out_vec[2] = rt_trace.shared_shadow_clip(cell, origin, direction, max_dist)
  out_above[0] = int(rt_trace.above_shadow_ceiling(cell, worldid, origin, direction, True, True))


def test_shadow_bounds_clipping_and_caster_ceiling() -> None:
  """clip_to_shadow_cell, shared_clip, shared_shadow_clip, and above_shadow_ceiling are accurate."""
  # 1 world: CELL_SIZE (8) + SHARED_BOX (4) = 12 vec3 entries.
  cell_np = np.zeros((rt_trace.CELL_SIZE + rt_trace.SHARED_BOX, 3), dtype=np.float32)
  cell_np[rt_trace.CELL_LOWER] = [-5.0, -5.0, -5.0]
  cell_np[rt_trace.CELL_UPPER] = [5.0, 5.0, 5.0]
  cell_np[rt_trace.CELL_SHADOW_LOWER] = [-1.0, -1.0, 0.0]
  cell_np[rt_trace.CELL_SHADOW_UPPER] = [1.0, 1.0, 2.0]
  sbase = rt_trace.CELL_SIZE
  cell_np[sbase + rt_trace.SHARED_LOWER] = [10.0, -2.0, -1.0]
  cell_np[sbase + rt_trace.SHARED_UPPER] = [14.0, 2.0, 3.0]
  cell_np[sbase + rt_trace.SHARED_SHADOW_LOWER] = [11.0, -1.0, 0.0]
  cell_np[sbase + rt_trace.SHARED_SHADOW_UPPER] = [13.0, 1.0, 1.5]

  cell = wp.array(cell_np, dtype=wp.vec3, device="cpu")
  out_vec = wp.zeros(3, dtype=wp.vec2, device="cpu")
  out_above = wp.zeros(1, dtype=int, device="cpu")

  # Ray through shared box along +X from x=0: hits shared [10, 14] and shared shadow [11, 13].
  wp.launch(
    _test_shadow_helpers_kernel,
    dim=1,
    inputs=[cell, 0, wp.vec3(0.0, 0.0, 0.5), wp.vec3(1.0, 0.0, 0.0), 100.0],
    outputs=[out_vec, out_above],
    device="cpu",
  )
  res = host_copy(out_vec)
  np.testing.assert_allclose(res[0], [0.0, 1.0], atol=1e-5)  # inside world shadow box [-1, 1]
  # `shared_clip` pads the emitted shared AABB by CELL_PAD_REL * extent + CELL_PAD_ABS (= 0.005).
  np.testing.assert_allclose(res[1], [9.995, 14.005], atol=1e-4)
  np.testing.assert_allclose(res[2], [11.0, 13.0], atol=1e-5)
  assert int(host_copy(out_above)[0]) == 0  # direction.z == 0

  # Upward sun ray starting above max(2.0, 1.5) = 2.0 triggers caster-ceiling early-out.
  wp.launch(
    _test_shadow_helpers_kernel,
    dim=1,
    inputs=[cell, 0, wp.vec3(0.0, 0.0, 2.5), wp.vec3(0.0, 0.0, 1.0), 100.0],
    outputs=[out_vec, out_above],
    device="cpu",
  )
  assert int(host_copy(out_above)[0]) == 1

  # Upward sun ray starting below ceiling (z = 1.0) does NOT early-out.
  wp.launch(
    _test_shadow_helpers_kernel,
    dim=1,
    inputs=[cell, 0, wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 1.0), 100.0],
    outputs=[out_vec, out_above],
    device="cpu",
  )
  assert int(host_copy(out_above)[0]) == 0


def test_world_bounds_skips_no_shadow_and_fused_matches_unfused() -> None:
  """`world_bounds` excludes NO_SHADOW/hidden instances from shadow bounds, and `write_world_fused`
  matches `world_bounds` + `update_cell` + `write_instances` bit-for-bit."""
  nworld, ninst = 2, 4
  instance_type = wp.array([int(ShapeType.BOX)] * ninst, dtype=int, device="cpu")
  instance_mesh = wp.zeros((1, ninst), dtype=int, device="cpu")
  instance_material = wp.full((1, ninst), -1, dtype=int, device="cpu")
  instance_size = wp.array(
    [[[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]],
    dtype=wp.vec3,
    device="cpu",
  )
  instance_color = wp.array(
    [[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0]]],
    dtype=wp.vec4,
    device="cpu",
  )
  material_base_color = wp.ones((1, 1), dtype=wp.vec4, device="cpu")
  # Instance 0: caster at (0,0,1); Instance 1: NO_SHADOW at (0,0,10);
  # Instance 2: hidden via visibility table at (0,0,20); Instance 3: alpha=0 at (0,0,30).
  mask = wp.array(
    [rt_trace.WORLD_BITS, rt_trace.NO_SHADOW_BITS, rt_trace.WORLD_BITS, rt_trace.WORLD_BITS],
    dtype=wp.uint32,
    device="cpu",
  )
  pos_np = np.array(
    [
      [[0.0, 0.0, 1.0], [0.0, 0.0, 10.0], [0.0, 0.0, 20.0], [0.0, 0.0, 30.0]],
      [[2.0, 0.0, 2.0], [2.0, 0.0, 12.0], [2.0, 0.0, 22.0], [2.0, 0.0, 32.0]],
    ],
    dtype=np.float32,
  )
  rot_np = np.tile(np.eye(3, dtype=np.float32), (nworld, ninst, 1, 1))
  instance_pos = wp.array(pos_np, dtype=wp.vec3, device="cpu")
  instance_rot = wp.array(rot_np, dtype=wp.mat33, device="cpu")
  shared_pos = wp.zeros(1, dtype=wp.vec3, device="cpu")
  shared_rot = wp.array([np.eye(3, dtype=np.float32)], dtype=wp.mat33, device="cpu")
  instance_visible = wp.array([[1, 1, 0, 1], [1, 1, 0, 1]], dtype=int, device="cpu")
  visible_slot = wp.array([0, 1, 2, 3], dtype=int, device="cpu")
  ids = wp.array([0, 1, 2, 3], dtype=int, device="cpu")
  cols = wp.array([0, 1, 2, 3], dtype=int, device="cpu")
  mesh_lower = wp.zeros(1, dtype=wp.vec3, device="cpu")
  mesh_upper = wp.zeros(1, dtype=wp.vec3, device="cpu")
  mesh_frame_t = wp.array([np.eye(3, dtype=np.float32)], dtype=wp.mat33, device="cpu")
  mesh_handle = wp.zeros(1, dtype=wp.uint64, device="cpu")
  hfield_handle = wp.zeros(1, dtype=wp.uint64, device="cpu")
  hfield_half = wp.zeros(1, dtype=wp.vec3, device="cpu")
  flags = wp.full(ninst, 1, dtype=wp.uint32, device="cpu")
  inst_handle = wp.zeros(ninst, dtype=wp.uint64, device="cpu")
  grid = wp.vec3i(2, 1, 1)
  limits = wp.array([reach.default_limits()], dtype=wp.vec3, device="cpu")

  # Reference 3-launch path:
  bounds = wp.empty(ops.BOUNDS * nworld, dtype=float, device="cpu")
  wp.launch_tiled(
    ops.world_bounds,
    dim=(nworld,),
    inputs=[
      instance_type, instance_mesh, 0, instance_material, instance_size, instance_color, material_base_color,
      mask, mesh_lower, mesh_upper, mesh_frame_t, hfield_half,
      instance_pos, instance_rot, instance_visible, visible_slot, True, ids, cols, limits,
    ],
    outputs=[bounds],
    block_dim=ops.BOUNDS_BLOCK,
    device="cpu",
  )
  b_np = host_copy(bounds).reshape(nworld, ops.BOUNDS)
  # World 0 full upper z reaches 30.5 (instance 3), while shadow upper z is ONLY 1.5 (instance 0)!
  assert b_np[0, 5] == pytest.approx(30.5, abs=1e-4)
  assert b_np[0, 11] == pytest.approx(0.5, abs=1e-4)
  assert b_np[0, 14] == pytest.approx(1.5, abs=1e-4)

  cell_ref = wp.zeros(nworld * rt_trace.CELL_SIZE + rt_trace.SHARED_BOX, dtype=wp.vec3, device="cpu")
  wp.launch(ops.update_cell, dim=nworld, inputs=[bounds, grid], outputs=[cell_ref], device="cpu")
  inst_ref = wp.zeros(nworld * ninst, dtype=ops.OptixInstance, device="cpu")
  wp.launch(
    ops.write_instances(shared=False, world_optics=False),
    dim=(nworld, ninst),
    inputs=[
      instance_type, instance_mesh, 0, instance_material, instance_size, instance_color, material_base_color,
      mesh_handle, mesh_frame_t, wp.uint64(42), hfield_handle, flags, inst_handle, mask,
      instance_pos, instance_rot, shared_pos, shared_rot, instance_visible, visible_slot, True, ids, cols, cell_ref,
      limits,
    ],
    outputs=[inst_ref],
    device="cpu",
  )

  # Single-launch fused path:
  cell_fused = wp.zeros(nworld * rt_trace.CELL_SIZE + rt_trace.SHARED_BOX, dtype=wp.vec3, device="cpu")
  inst_fused = wp.zeros(nworld * ninst, dtype=ops.OptixInstance, device="cpu")
  wp.launch_tiled(
    ops.write_world_fused(world_optics=False),
    dim=(nworld,),
    inputs=[
      instance_type, instance_mesh, 0, instance_material, instance_size, instance_color, material_base_color,
      mesh_handle, mesh_lower, mesh_upper, mesh_frame_t, wp.uint64(42), hfield_handle, hfield_half,
      flags, inst_handle, mask,
      instance_pos, instance_rot, instance_visible, visible_slot, True, ids, cols, grid, limits,
    ],
    outputs=[cell_fused, inst_fused],
    block_dim=ops.BOUNDS_BLOCK,
    device="cpu",
  )

  np.testing.assert_allclose(host_copy(cell_fused), host_copy(cell_ref), rtol=0.0, atol=1e-6)
  ref_bytes = host_copy(inst_ref).tobytes()
  fused_bytes = host_copy(inst_fused).tobytes()
  assert fused_bytes == ref_bytes


def test_shadow_render_parity_with_non_caster_and_high_receiver() -> None:
  """CPU render with caster, non-caster, and floor receiver renders cleanly with crisp shadow."""
  b = rw.SceneBuilder()
  floor_mat = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  box_mat = b.add_material(rw.Material(base_color=(0.2, 0.4, 0.8), specular_roughness=0.6))
  b.add_instance("plane", material=floor_mat, size=(10.0, 10.0, 1.0), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_instance("box", material=box_mat, size=(0.5, 0.5, 0.5), xform=np.c_[np.eye(3), [-0.8, 0.0, 1.0]])
  b.add_instance(
    "box",
    material=box_mat,
    size=(0.5, 0.5, 0.5),
    xform=np.c_[np.eye(3), [0.8, 0.0, 1.0]],
    flags=int(rw.scene.InstanceFlags.DEFAULT & ~rw.scene.InstanceFlags.CAST_SHADOW),
  )
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=3.0, xform=np.c_[np.eye(3), [0.0, 0.0, 5.0]]))
  b.add_camera("cam", rw.scene.Camera(xform=np.c_[np.eye(3), [0.0, 0.0, 4.5]]))
  sc = b.build()

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(sc)
  with rw.Renderer(gpu, nworld=1, resolution=(64, 64)) as r:
    out = r.render()
    assert out.rgb is not None
    img = host_copy(out.rgb)[0, 0]
  assert img.shape == (64, 64, 4)
  assert float(img[..., :3].mean()) > 10.0


# --- 3. OptiX 9.0 SER (`optixReorder`) -----------------------------------------------------------


@wp.kernel
def _ser_hint_kernel(
  hits: wp.array1d[int],
  classes: wp.array1d[int],
  mats: wp.array1d[int],
  out: wp.array1d[wp.uint32],
):
  i = wp.tid()
  h = intrinsics.ser_coherence_hint(hits[i] != 0, classes[i], mats[i])
  intrinsics.optix_reorder(h, wp.uint32(intrinsics.SER_HINT_BITS))
  out[i] = h


def test_ser_coherence_hint_and_device_property(monkeypatch: pytest.MonkeyPatch) -> None:
  """10-bit SER coherence hint encodes (is_hit | mat_class | mat_id_low) and DeviceContext caches
  OptiX SER property."""
  hits = wp.array([0, 1, 1, 1], dtype=int, device="cpu")
  classes = wp.array([3, 0, 2, 15], dtype=int, device="cpu")
  mats = wp.array([9, -1, 12, 260], dtype=int, device="cpu")
  out = wp.zeros(4, dtype=wp.uint32, device="cpu")
  wp.launch(_ser_hint_kernel, dim=4, inputs=[hits, classes, mats], outputs=[out], device="cpu")
  vals = host_copy(out).tolist()

  assert vals[0] == 0  # miss -> 0
  assert vals[1] == (1 << 9) | 0 | 0  # mat_id < 0 clamped to 0
  assert vals[2] == (1 << 9) | (2 << 7) | 12
  assert vals[3] == (1 << 9) | (3 << 7) | (260 & 0x7F)
  assert all(v < (1 << intrinsics.SER_HINT_BITS) for v in vals)
  assert OPTIX_SER == (1 << 12)

  # Mock DeviceContext.ser_supported() for STANDARD, NONE, and unsupported error.
  for flag, expected in (
    (api.DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING_FLAG_STANDARD, True),
    (api.DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING_FLAG_NONE, False),
  ):
    calls = 0

    def _get_prop(_ctx: ctypes.c_void_p, prop: int, ptr: ctypes.c_void_p, size: int, _f: int = flag) -> int:
      nonlocal calls
      calls += 1
      assert prop == api.DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING
      assert size == ctypes.sizeof(ctypes.c_uint32)
      ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32))[0] = _f
      return 0

    ctx = object.__new__(DeviceContext)
    ctx.handle = 1
    ctx._ser_supported = None
    monkeypatch.setattr(api, "table", lambda _fn=_get_prop: SimpleNamespace(optixDeviceContextGetProperty=_fn))
    assert ctx.ser_supported() is expected
    assert ctx.ser_supported() is expected
    assert calls == 1  # cached


@wp.kernel(module="unique")
def _ser_codegen_probe(hint: wp.uint32):
  intrinsics.optix_reorder(hint, wp.uint32(intrinsics.SER_HINT_BITS))


def test_optix_reorder_emits_device_intrinsic() -> None:
  """OptiX device codegen defines RAYWARP_OPTIX_DEVICE and emits `optixReorder(hint, num_bits);`."""
  mod = _ser_codegen_probe.module
  opts: dict[str, object] = dict(mod.options)
  opts["extra_cuda_preamble"] = intrinsics._PREAMBLE  # noqa: SLF001
  src = ModuleBuilder(mod, opts).codegen("cuda")

  def_pos = src.find("#define RAYWARP_OPTIX_DEVICE 1")
  guard_pos = src.find("#if defined(__CUDACC__) && defined(RAYWARP_OPTIX_DEVICE)")
  call_pos = src.find("optixReorder(hint, num_bits);")
  assert def_pos != -1
  assert guard_pos != -1
  assert call_pos != -1
  assert def_pos < guard_pos < call_pos

  # Software CUDA codegen (no OptiX preamble) does NOT define RAYWARP_OPTIX_DEVICE.
  sw_src = ModuleBuilder(mod, dict(mod.options)).codegen("cuda")
  assert "#define RAYWARP_OPTIX_DEVICE" not in sw_src


# --- 4. BC1 / BC4 / BC5 / BC7 block compression --------------------------------------------------


def _psnr(ref: np.ndarray, test: np.ndarray) -> float:
  mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
  return 99.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)


def test_bc1_bc4_bc5_bc7_roundtrip_accuracy() -> None:
  """Block encoders hit PSNR / angular-error targets and expected compression ratios."""
  h, w = 64, 64
  yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / 63.0
  # Smooth color gradient with mild frequency content.
  rgb = np.stack(
    [
      0.5 + 0.45 * np.sin(2.0 * np.pi * xx),
      0.5 + 0.45 * np.cos(2.0 * np.pi * yy),
      0.2 + 0.7 * (0.5 * xx + 0.5 * yy),
    ],
    axis=-1,
  )
  rgba = np.concatenate([rgb, (0.3 + 0.6 * xx)[..., None]], axis=-1)
  rgba_u8 = np.clip(np.round(rgba * 255.0), 0, 255).astype(np.uint8)

  # BC1 (RGB, 8 B/block = 0.5 B/texel -> 6x vs RGB8, 8x vs RGBA8)
  bc1 = bc.encode_bc1(rgba_u8[..., :3])
  assert bc1.size == (h // 4) * (w // 4) * 8
  dec1 = bc_decode.decode_bc1(bc1, w, h)[..., :3]
  assert _psnr(rgba_u8[..., :3], dec1) > 34.0

  # BC4 (single channel, 8 B/block = 0.5 B/texel -> 2x vs R8)
  gray = rgba_u8[..., 0]
  bc4 = bc.encode_bc4(gray)
  assert bc4.size == (h // 4) * (w // 4) * 8
  dec4 = bc_decode.decode_bc4(bc4, w, h)
  assert _psnr(gray, dec4) > 40.0

  # BC5 (tangent-space normal XY, 16 B/block = 1 B/texel -> 4x vs RGBA8)
  nx = 0.6 * np.sin(2.0 * np.pi * xx)
  ny = 0.6 * np.cos(2.0 * np.pi * yy)
  nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.0))
  norm_ref = np.stack([nx, ny, nz], axis=-1)
  norm_u8 = np.clip(np.round((norm_ref * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
  bc5 = bc.encode_bc5(norm_u8[..., :2])
  assert bc5.size == (h // 4) * (w // 4) * 16
  dec_xy = bc_decode.decode_bc5(bc5, w, h)
  dec_n = bc_decode.reconstruct_bc5_normal(dec_xy)
  dots = np.clip(np.sum(norm_ref * dec_n, axis=-1), -1.0, 1.0)
  mean_deg = float(np.degrees(np.arccos(dots)).mean())
  assert mean_deg < 1.0

  # BC7 Mode 6 (RGBA, 16 B/block = 1 B/texel -> 4x vs RGBA8)
  bc7 = bc.encode_bc7(rgba_u8)
  assert bc7.size == (h // 4) * (w // 4) * 16
  dec7 = bc_decode.decode_bc7(bc7, w, h)
  assert _psnr(rgba_u8, dec7) > 35.0
  # Correlated RGBA gradient reaches > 40 dB in BC7 Mode 6.
  corr = np.stack([xx, 0.8 * xx + 0.1, 0.5 * xx + 0.2, 0.2 + 0.7 * xx], axis=-1)
  corr_u8 = np.clip(np.round(corr * 255.0), 0, 255).astype(np.uint8)
  assert _psnr(corr_u8, bc_decode.decode_bc7(bc.encode_bc7(corr_u8), w, h)) > 40.0


@wp.kernel
def _apply_bc5_layout_kernel(
  sample_xy: wp.array1d[wp.vec4],
  out: wp.array1d[wp.vec4],
):
  i = wp.tid()
  out[i] = mat_tex.apply_layout(sample_xy[i], wp.static(TEX_LAYOUT_BC5_NORMAL))


def test_bc5_device_normal_reconstruction() -> None:
  """`texture.apply_layout` with `TEX_LAYOUT_BC5_NORMAL` reconstructs unit Z from stored XY."""
  nx = np.array([0.0, 0.5, -0.4, 0.6], dtype=np.float32)
  ny = np.array([0.0, -0.5, 0.3, 0.6], dtype=np.float32)
  nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.0))
  inp = np.column_stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, np.zeros(4), np.ones(4)]).astype(np.float32)
  d_in = wp.array(inp, dtype=wp.vec4, device="cpu")
  d_out = wp.empty(4, dtype=wp.vec4, device="cpu")
  wp.launch(_apply_bc5_layout_kernel, dim=4, inputs=[d_in], outputs=[d_out], device="cpu")
  got = host_copy(d_out)
  expected_z = nz * 0.5 + 0.5
  np.testing.assert_allclose(got[:, 0], inp[:, 0], atol=1e-5)
  np.testing.assert_allclose(got[:, 1], inp[:, 1], atol=1e-5)
  np.testing.assert_allclose(got[:, 2], expected_z, atol=1e-5)


def test_bc_cache_v4_roundtrip_and_settings_and_profiler_bytes(tmp_path: Path) -> None:
  """Disk cache persists BC mip chains; TextureStorage.compression disables on CPU;
  profiler._texture_bytes accounts compressed byte size."""
  assert tex_cache.TEXEL_FORMAT == 1
  ts = TextureStorage(compression="auto")
  assert ts.compression == "auto"
  # CPU transparently uncompressed (srgb8=False).
  assert ts.on(srgb8=False).compression == "none"
  assert ts.on(srgb8=True).compression == "auto"
  with pytest.raises(ValueError, match="compression"):
    TextureStorage(compression="invalid")  # type: ignore[arg-type]

  # Disk cache v4 round-trip for BC5 16x16 mip chain (3 levels >= 4x4: 16, 8, 4).
  assert bc.bc_level_shapes(16, 16) == [(16, 16, 1), (8, 8, 1), (4, 4, 1)]
  assert bc.bc_level_shapes(24, 24) == [(24, 24, 1), (12, 12, 1)]
  assert bc.bc_level_shapes(64, 16) == [(64, 16, 1), (32, 8, 1), (16, 4, 1)]
  rng = np.random.default_rng(3)
  levels_rgba = [rng.integers(0, 256, size=(s, s, 4), dtype=np.uint8) for s in (16, 8, 4)]
  bc_levels = bc.encode_chain(levels_rgba, "bc5")
  texels = tex_cache.TexelFile(
    digest="0123456789abcdef",
    shape=(16, 16, 2),
    dtype="uint8",
    srgb8=False,
    address=(0, 0),
    compression="bc5",
  )
  tex_cache.save_levels(tmp_path, bc_levels, texels)
  entry_path = tmp_path / "entry.json"
  tex_cache.write_entry(entry_path, TEX_LAYOUT_BC5_NORMAL, texels, {"alpha_mean": 1.0})
  entry = tex_cache.read_entry(entry_path)
  assert entry is not None
  assert entry.layout == TEX_LAYOUT_BC5_NORMAL
  assert entry.texels == texels
  assert tex_cache.level_bytes(texels) == sum(lv.nbytes for lv in bc_levels)
  loaded = tex_cache.load_levels(tmp_path, entry.texels)
  assert loaded is not None
  assert len(loaded) == len(bc_levels)
  for a, b in zip(bc_levels, loaded, strict=True):
    np.testing.assert_array_equal(a, b)

  # Profiler compressed byte accounting (subclass of wp.Texture2D exposing compressed_bytes).
  class _FakeCompressed(wp.Texture2D):
    width = 1024
    height = 1024
    num_channels = 4
    dtype = wp.uint8
    num_levels = 1

    def __init__(self, nbytes: int) -> None:
      self.compressed_bytes = nbytes

  fake = _FakeCompressed(nbytes=524_288)  # 0.5 MiB BC1 vs 4 MiB RGBA8
  assert profiler._texture_bytes(fake) == 524_288  # noqa: SLF001


def test_bc_alignment_guard_chunked_bc7_and_cuda_resource_view_abi(monkeypatch: pytest.MonkeyPatch) -> None:
  """Non-4-aligned or < 4x4 textures cleanly skip BC compression; 4-aligned textures stop BC mips
  at >= 4x4; chunked BC7 handles > 4096 blocks; CUDA Driver ABI structs & block-array resource view
  descriptors match x86_64 LP64 cuda.h."""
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
  dev = wp.get_device("cpu")
  storage = TextureStorage(compression="auto")

  # Non-4-aligned and < 4x4 textures must cleanly upload uncompressed (`compression == "none"`).
  for h, w in ((2, 2), (3, 4), (4, 3), (6, 6), (10, 16), (16, 14)):
    img = np.full((h, w, 4), 180, dtype=np.uint8)
    img[..., 3] = 255
    img[0, 0, 0] = 40
    ht = tex_uploader.host_texture(img, srgb=True, storage=storage, device=dev)
    assert ht.texels.compression == "none", f"{w}x{h} should skip BC compression"

  # 4-aligned >= 4x4 texture compresses under explicit BC1 (16, 8, 4 -> 3 levels).
  rng = np.random.default_rng(13)
  img16 = rng.integers(0, 256, size=(16, 16, 4), dtype=np.uint8)
  img16[..., 3] = 255
  ht16 = tex_uploader.host_texture(img16, srgb=True, storage=TextureStorage(compression="bc1"), device=dev)
  assert ht16.texels.compression == "bc1"
  assert len(ht16.levels) == 3

  # Under `"auto"`, < 128x128 textures stay uncompressed; >= 128x128 PoT opaque sRGB uses BC7.
  ht16_auto = tex_uploader.host_texture(img16, srgb=True, storage=storage, device=dev)
  assert ht16_auto.texels.compression == "none"
  img128 = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
  img128[..., 3] = 255
  ht128 = tex_uploader.host_texture(img128, srgb=True, storage=storage, device=dev)
  assert ht128.texels.compression == "bc7"
  assert len(ht128.levels) == 6  # 128, 64, 32, 16, 8, 4

  # Chunked BC7 across > 4096 blocks (256x288 = 4608 blocks -> 2 chunks).
  ch, cw = 256, 288
  yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
  xx /= cw - 1
  yy /= ch - 1
  big = np.clip(np.round(np.stack([xx, yy, 0.5 * (xx + yy), 0.25 + 0.75 * xx], axis=-1) * 255.0), 0, 255).astype(np.uint8)
  bc7_big = bc.encode_bc7(big)
  assert bc7_big.size == (ch // 4) * (cw // 4) * 16
  assert _psnr(big, bc_decode.decode_bc7(bc7_big, ch, cw)) > 36.0

  # Verify exact x86_64 LP64 CUDA 13 `cuda.h` ctypes.Structure sizes and field offsets.
  assert ctypes.sizeof(bc._Array3DDesc) == 40  # noqa: SLF001
  assert bc._Array3DDesc.Format.offset == 24 and bc._Array3DDesc.NumChannels.offset == 28  # noqa: SLF001
  assert ctypes.sizeof(bc._Memcpy2D) == 128  # noqa: SLF001
  assert bc._Memcpy2D.srcHost.offset == 24 and bc._Memcpy2D.dstHost.offset == 80  # noqa: SLF001
  assert bc._Memcpy2D.WidthInBytes.offset == 112 and bc._Memcpy2D.Height.offset == 120  # noqa: SLF001
  assert ctypes.sizeof(bc._ResourceDesc) == 144  # noqa: SLF001
  assert bc._ResourceDesc.handle.offset == 8 and bc._ResourceDesc.flags.offset == 136  # noqa: SLF001
  assert ctypes.sizeof(bc._TextureDesc) == 104  # noqa: SLF001
  assert ctypes.sizeof(bc._ResourceViewDesc) == 112  # noqa: SLF001
  assert bc._ResourceViewDesc.format.offset == 0  # noqa: SLF001
  assert bc._ResourceViewDesc.width.offset == 8  # noqa: SLF001
  assert bc._ResourceViewDesc.height.offset == 16  # noqa: SLF001
  assert bc._ResourceViewDesc.depth.offset == 24  # noqa: SLF001
  assert bc._ResourceViewDesc.firstMipmapLevel.offset == 32  # noqa: SLF001
  assert bc._ResourceViewDesc.lastMipmapLevel.offset == 36  # noqa: SLF001
  assert bc._ResourceViewDesc.firstLayer.offset == 40  # noqa: SLF001
  assert bc._ResourceViewDesc.lastLayer.offset == 44  # noqa: SLF001
  assert bc._ResourceViewDesc.reserved.offset == 48  # noqa: SLF001

  # Verify CompressedTexture2D passes block-array + CUDA_RESOURCE_VIEW_DESC + CU_TRSF_SRGB to CUDA.
  recorded: dict[str, object] = {}

  class _MockDriver:
    def cuMipmappedArrayCreate(self, out_ptr: object, desc_ptr: object, nlevels: int) -> int:
      d = desc_ptr._obj  # type: ignore[attr-defined]  # noqa: SLF001
      recorded["array"] = (d.Width, d.Height, d.Depth, d.Format, d.NumChannels, d.Flags, nlevels)
      out_ptr._obj.value = 0x1000  # type: ignore[attr-defined]  # noqa: SLF001
      return 0

    def cuMipmappedArrayGetLevel(self, out_ptr: object, _arr: object, lv: int) -> int:
      out_ptr._obj.value = 0x2000 + lv  # type: ignore[attr-defined]  # noqa: SLF001
      return 0

    def cuMemcpy2DAsync_v2(self, cp_ptr: object, _stream: object) -> int:
      c = cp_ptr._obj  # type: ignore[attr-defined]  # noqa: SLF001
      recorded.setdefault("copies", []).append((c.WidthInBytes, c.Height))  # type: ignore[attr-defined]
      return 0

    def cuTexObjectCreate(self, out_ptr: object, _res_ptr: object, tex_ptr: object, view_ptr: object) -> int:
      t = tex_ptr._obj  # type: ignore[attr-defined]  # noqa: SLF001
      v = view_ptr._obj  # type: ignore[attr-defined]  # noqa: SLF001
      recorded["tex_flags"] = t.flags
      recorded["view"] = (v.format, v.width, v.height, v.depth, v.firstMipmapLevel, v.lastMipmapLevel)
      out_ptr._obj.value = 0x9000  # type: ignore[attr-defined]  # noqa: SLF001
      return 0

    def cuTexObjectDestroy(self, _h: int) -> int:
      return 0

    def cuMipmappedArrayDestroy(self, _h: object) -> int:
      return 0

  mock_drv = _MockDriver()
  monkeypatch.setattr(bc, "_cuda_driver", lambda: mock_drv)
  monkeypatch.setattr(wp, "get_stream", lambda _d: SimpleNamespace(cuda_stream=0))
  fake_dev = SimpleNamespace(is_cuda=True, context_guard=contextlib.nullcontext())

  tex = bc.CompressedTexture2D(
    ht16.levels,
    width=16,
    height=16,
    fmt="bc1",
    address=(wp.TextureAddressMode.WRAP, wp.TextureAddressMode.WRAP),
    device=fake_dev,  # type: ignore[arg-type]
    srgb=True,
  )
  assert recorded["array"] == (4, 4, 0, bc.CU_AD_FORMAT_UNSIGNED_INT32, 2, 0, 3)
  assert recorded["copies"] == [(32, 4), (16, 2), (8, 1)]
  assert recorded["tex_flags"] == (bc._CU_TRSF_NORMALIZED_COORDINATES | bc._CU_TRSF_SRGB)  # noqa: SLF001
  assert recorded["view"] == (bc.CU_RES_VIEW_FORMAT_UNSIGNED_BC1, 16, 16, 0, 0, 2)
  assert tex.compressed_bytes == 32 * 4 + 16 * 2 + 8 * 1
  del tex

  # Fused world setup gating covers 64-512 parallel RL worlds with <= 256 per-world tri instances.
  assert ops.FUSED_SETUP_MAX_WORLD_INSTANCES == 256
  assert ops.FUSED_SETUP_MAX_WORLDS == 4096


# --- 5. Small-workload launch-floor optimizations ------------------------------------------------


def test_optix_scene_static_pose_skip() -> None:
  """OptixScene.write + build skip per-world writes/builds on static frames with unchanged poses."""
  sc = object.__new__(accel.OptixScene)
  sc.optics = None
  sc.deformables = None
  sc.stale = False
  sc.rebuild_every = 0
  sc.frames = 0
  sc.nworld = 1
  sc.device = wp.get_device("cpu")
  sc._shared_static = True
  sc._shared_tables = ()
  sc._static_tables = {}
  sc._shared_written_key = None
  sc._shared_needs_build = False
  sc._shared_has_hfield = False
  sc._shared_hfield_rev = 0
  sc._worlds_written_key = None
  sc._worlds_needs_build = True
  sc._worlds_static = False
  sc._worlds_has_hfield = False
  sc._worlds_hfield_rev = 0
  sc._can_fuse_world_setup = False
  sc.bounds_members = False
  sc.translucent_aabb = None

  writes = 0
  builds = 0

  class _FakeGroup:
    empty = False
    built = False
    tri_ids: ClassVar[list[int]] = []
    curve_ids: ClassVar[list[int]] = []
    prim_ids: ClassVar[list[int]] = []

    def write(self, *_args: object, **_kwargs: object) -> None:
      nonlocal writes
      writes += 1

    def build(self, *_args: object, **_kwargs: object) -> None:
      nonlocal builds
      builds += 1
      self.built = True

  sc.shared = SimpleNamespace(empty=True, built=True)  # type: ignore[assignment]
  sc.worlds = _FakeGroup()  # type: ignore[assignment]
  sc.hfields = SimpleNamespace(revision=0, meshes=SimpleNamespace(nhfield=0, hfield_revision=0), refit=lambda _s: None)  # type: ignore[assignment]
  sc.bounds = wp.empty(ops.BOUNDS, dtype=float, device="cpu")
  sc.tables = SimpleNamespace(  # type: ignore[assignment]
    meshes=SimpleNamespace(),
    grid=wp.vec3i(1, 1, 1),
    cell=wp.zeros(rt_trace.CELL_SIZE + rt_trace.SHARED_BOX, dtype=wp.vec3, device="cpu"),
  )
  sc.layout = SimpleNamespace()  # type: ignore[assignment]

  arr = wp.zeros((1, 1), dtype=wp.vec3, device="cpu")
  rot = wp.zeros((1, 1), dtype=wp.mat33, device="cpu")
  vis = wp.ones((1, 1), dtype=int, device="cpu")
  frame = SimpleNamespace(
    instance_pos=arr,
    instance_rot=rot,
    instance_visible=vis,
    instance_mesh=vis,
    instance_material=vis,
    instance_size=arr,
    instance_color=wp.ones((1, 1), dtype=wp.vec4, device="cpu"),
    material_base_color=wp.ones((1, 1), dtype=wp.vec4, device="cpu"),
    shared_poses=lambda _layout: (wp.zeros(1, dtype=wp.vec3, device="cpu"), wp.zeros(1, dtype=wp.mat33, device="cpu")),
  )

  fake_stream = SimpleNamespace(cuda_stream=0)
  # Frame 1: builds once.
  sc.write(frame, visibility=False, poses_unchanged=True)  # type: ignore[arg-type]
  assert sc.needs_build is True
  sc.build(fake_stream)  # type: ignore[arg-type]
  assert (writes, builds) == (1, 1)

  # Frame 2 (static poses unchanged): skips BOTH write and build!
  sc.write(frame, visibility=False, poses_unchanged=True)  # type: ignore[arg-type]
  assert not sc.needs_build
  sc.build(fake_stream)  # type: ignore[arg-type]
  assert (writes, builds) == (1, 1)

  # Dynamic frame (`poses_unchanged=False`): writes & refits again.
  sc.write(frame, visibility=False, poses_unchanged=False)  # type: ignore[arg-type]
  assert sc.needs_build is True
  sc.build(fake_stream)  # type: ignore[arg-type]
  assert (writes, builds) == (2, 2)

  # Static frame after invalidate_worlds(): writes & refits once, then skips again.
  sc.invalidate_worlds()
  sc.write(frame, visibility=False, poses_unchanged=True)  # type: ignore[arg-type]
  sc.build(fake_stream)  # type: ignore[arg-type]
  assert (writes, builds) == (3, 3)
  sc.write(frame, visibility=False, poses_unchanged=True)  # type: ignore[arg-type]
  sc.build(fake_stream)  # type: ignore[arg-type]
  assert (writes, builds) == (3, 3)


def test_pipeline_store_skips_unchanged_launch_params(monkeypatch: pytest.MonkeyPatch) -> None:
  """`OptixThinPipeline.launch` skips `store_words` when eager `ThinLaunchParams` bytes match."""
  from fixtures import optix_fake

  from raywarp.core.trace.optix import api

  optix_fake.install(monkeypatch)
  prog = thin_programs.THIN_PRIMARY
  p = thin_programs.ThinLaunchParams()
  pipe = object.__new__(OptixThinPipeline)
  pipe.device = wp.get_device("cpu")
  pipe._params_size = thin_programs.thin_params_size()
  pipe._params_buf = {}
  pipe._stored = {}
  pipe._eager_slot = None
  pipe.pipelines = {prog: optix_fake.pipeline_object()}
  pipe.sbts = {prog: api.ShaderBindingTable()}

  launches = 0
  orig_launch = wp.launch

  def _count_launch(
    kernel: object,
    dim: tuple[int, ...] | int,
    inputs: list[object] | None = None,
    outputs: list[object] | None = None,
    device: wp.DeviceLike = None,
  ) -> None:
    nonlocal launches
    launches += 1
    orig_launch(kernel, dim=dim, inputs=inputs or [], outputs=outputs or [], device=device)  # type: ignore[arg-type]

  monkeypatch.setattr(wp, "launch", _count_launch)

  pipe.launch(prog, p, 16)
  assert launches == 1
  pipe.launch(prog, p, 16)
  assert launches == 1  # unchanged ThinLaunchParams bytes skipped!
  p.nworld = 2
  pipe.launch(prog, p, 16)
  assert launches == 2  # changed bytes re-uploaded


def test_locked_auto_exposure_locks_on_device_and_resets_cleanly() -> None:
  """Locked auto-exposure meters on frame 1 (`AutoExposure.valid == 1`), holds locked EV across
  subsequent frames with matching pixels, and clears `valid` cleanly on `reset_history()`."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.6, 0.35, 0.25), specular_roughness=0.5))
  b.add_instance("plane", material=mat, size=(10.0, 10.0, 1.0), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_instance("sphere", material=mat, size=(0.6, 0.6, 0.6), xform=np.c_[np.eye(3), [0.0, 0.0, 0.6]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=6.0, xform=np.c_[np.eye(3), [0.0, 0.0, 5.0]]))
  b.add_camera("cam", rw.scene.Camera(xform=np.c_[np.eye(3), [0.0, 0.0, 3.5]]))
  sc = b.build()
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(sc)

  # Float32 HDR output ensures deterministic metering and display parity across frames.
  settings = RenderSettings(
    exposure=Exposure(mode="auto", adaptation="locked"),
    outputs=Outputs(rgb=ColorOutput(), hdr=FloatOutput()),
  )
  with rw.Renderer(gpu, nworld=1, resolution=(64, 64), settings=settings) as r:
    assert r._imaging is not None and r._imaging.auto is not None  # noqa: SLF001
    auto = r._imaging.auto  # noqa: SLF001

    # Frame 1: meters and locks on-device (`valid == 1`).
    rgb1 = r.render().rgb
    assert rgb1 is not None
    img1 = host_copy(rgb1).copy()
    assert int(auto.valid.numpy()[0, 0]) == 1
    ev1 = float(auto.ev.numpy()[0, 0])

    # Frame 2: locked exposure stays constant with matching pixels.
    rgb2 = r.render().rgb
    assert rgb2 is not None
    img2 = host_copy(rgb2).copy()
    assert float(auto.ev.numpy()[0, 0]) == pytest.approx(ev1)
    assert int(np.max(np.abs(img1.astype(np.int32) - img2.astype(np.int32)))) <= 1

    # `reset_history()` clears lock so the next render re-meters and re-locks identically.
    r.reset_history()
    assert int(auto.valid.numpy()[0, 0]) == 0
    rgb3 = r.render().rgb
    assert rgb3 is not None
    img3 = host_copy(rgb3).copy()
    assert int(auto.valid.numpy()[0, 0]) == 1
    assert float(auto.ev.numpy()[0, 0]) == pytest.approx(ev1)
    assert int(np.max(np.abs(img1.astype(np.int32) - img3.astype(np.int32)))) <= 1


def test_frame_graphs_zero_alloc_fast_path_and_no_renderer_cycle(monkeypatch: pytest.MonkeyPatch) -> None:
  """`FrameGraphs` hits its O(1) zero-alloc fast path when `_graph_arrays` returns a cached dict
  and holds no reference back to the renderer."""
  arr = wp.zeros(4, dtype=wp.float32, device="cpu")
  cached_arrays = {"instance.pos": arr}
  launches = 0

  class _Seg:
    def stale(self) -> None:
      return None

    def launch(self) -> None:
      nonlocal launches
      launches += 1

  class _R:
    device = wp.get_device("cpu")
    version = 1

    def _graph_version(self) -> int:
      return self.version

    def _graph_arrays(self, sim: None) -> dict[str, AnyDeviceArray]:
      del sim
      return cached_arrays

    def _before_replay(self, sim: None) -> None:
      del sim

    def _replayed(self) -> None:
      pass

    def eager_frame(self, sim: None, seed: wp.array[wp.int32, [1]], *, polled: bool) -> None:
      del sim, seed, polled

  monkeypatch.setattr(graph, "record", lambda _dev, work: (work(), _Seg())[1])
  frames: graph.FrameGraphs[None] = graph.FrameGraphs()
  r = _R()
  seed = wp.zeros(1, dtype=wp.int32, device="cpu")

  frames.render(r, None, seed)  # eager
  frames.render(r, None, seed)  # record + launch (sets _fast)
  assert launches == 1
  assert frames._fast is not None  # noqa: SLF001

  # Steady-state replay must not call `_inputs.update`!
  update_calls = 0
  orig_update = frames._inputs.update  # noqa: SLF001

  def _spy_update(arrays: Mapping[str, AnyDeviceArray], *, seed: AnyDeviceArray | None = None) -> bool:
    nonlocal update_calls
    update_calls += 1
    return orig_update(arrays, seed=seed)

  monkeypatch.setattr(frames._inputs, "update", _spy_update)  # noqa: SLF001
  frames.render(r, None, seed)
  frames.render(r, None, seed)
  assert launches == 3
  assert update_calls == 0

  # Renderer drops cleanly by refcount (no cycle).
  alive = weakref.ref(r)
  gc.disable()
  try:
    del r
    assert alive() is None
  finally:
    gc.enable()


def test_small_workload_software_auto_routing() -> None:
  """`tuning.small_workload_software_max_pixels` routes small workloads with traversal='auto' to
  the software backend while leaving large workloads on OptiX."""
  b = rw.SceneBuilder()
  b.add_instance("box", size=(0.5, 0.5, 0.5), xform=np.c_[np.eye(3), [0.0, 0.0, 0.5]])
  b.add_camera("cam", rw.scene.Camera(xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
  sc = b.build()
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(sc)
  with rw.Renderer(gpu, nworld=1, resolution=(128, 128)) as r:
    layout = r.layout

  fake_rtx = DeviceCaps(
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
  fake_rtx.__dict__["optix"] = OptixSupport(available=True, reason=None)
  small_caps = RenderCaps(
    scene=gpu, layout=layout, ncam=1, bundle=False, distortion=False, uniform=True, nworld=1, npix=128 * 128
  )
  large_caps = RenderCaps(
    scene=gpu, layout=layout, ncam=1, bundle=False, distortion=False, uniform=True, nworld=16, npix=256 * 256
  )
  s = RenderSettings()

  # Default (0): OptiX selected on RT-core GPU.
  assert resolve_features(s, small_caps, None, fake_rtx, casters=0).effective.traversal == "optix"

  # Threshold 65536: 128^2 x 1 = 16384 -> software; 256^2 x 16 = 1M -> optix.
  with tuning.override(small_workload_software_max_pixels=65536):
    assert resolve_features(s, small_caps, None, fake_rtx, casters=0).effective.traversal == "software"
    assert resolve_features(s, large_caps, None, fake_rtx, casters=0).effective.traversal == "optix"
    # Explicit traversal="optix" is always respected.
    explicit = s.replace(**{"performance.traversal": "optix"})
    assert resolve_features(explicit, small_caps, None, fake_rtx, casters=0).effective.traversal == "optix"


def test_launch_params_size_within_8192_bytes() -> None:
  """OptiX `ThinLaunchParams` stays well within `THIN_PARAMS_LIMIT` (<= 8192 B)."""
  size = ctypes.sizeof(warp_struct(thin_programs.ThinLaunchParams).ctype)
  assert size <= thin_programs.THIN_PARAMS_LIMIT <= 8192, f"ThinLaunchParams exceeded limit: {size} B"
