"""Unit and regression tests for SVOPP dual-cell GI, closed-solid detection, HW-3D AO, and
directional leak-free dilation."""

from __future__ import annotations

import numpy as np
import warp as wp

from raywarp.core.shade.gi import cube as gi_cube
from raywarp.core.shade.gi import kernels as gi_kernels


def _pack_wall_ch(d_pos: float, d_neg: float) -> int:
  sp = int(np.clip(np.floor(d_pos * gi_cube.WALL_STEPS), 0, gi_cube.WALL_STEPS))
  sn = int(np.clip(np.floor(d_neg * gi_cube.WALL_STEPS), 0, gi_cube.WALL_STEPS))
  return (sp << 8) | sn


@wp.kernel
def _eval_ambient_batch(
  c: gi_cube.Cube,
  pts: wp.array1d[wp.vec3],
  nrms: wp.array1d[wp.vec3],
  outs: wp.array1d[wp.vec3],
  res: wp.array1d[wp.vec4],
):
  i = wp.tid()
  res[i] = gi_cube.ambient(c, 0, pts[i], nrms[i], outs[i])


@wp.kernel
def _eval_ao_batch(
  ao_vol: wp.array4d[wp.uint8],
  c: gi_cube.Cube,
  qs: wp.array1d[wp.vec3],
  dirs: wp.array1d[wp.vec3],
  out: wp.array1d[float],
):
  i = wp.tid()
  out[i] = gi_cube.directional_ao_at(ao_vol, c, qs[i], dirs[i])


def test_svopp_1cm_thin_wall_zero_leak_and_c0_continuous() -> None:
  """SVOPP fits exact planar separation for a 1 cm wall at u_x=0.37 and gives 0.0000 leak even at
  u_x=0.45 (< 0.50 where naive nearest-corner BFS leaks 100%)."""
  dev = wp.get_device("cpu")
  ct = gi_cube.CubeTexture((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 2, 2), 6, dev, cell=0.5)
  nx, ny, nz = ct.struct.counts
  walls = np.full((nz, ny, nx, 4), 0xFFFF, dtype=np.uint16)
  walls[..., 3] = 0x00FF  # open sight, not inside, not compact
  # Thin wall between i=1 (bright=100) and i=2 (dark=0) at x_wall = 1.5 + 0.37 = 1.87.
  walls[:, :, 1, 0] = _pack_wall_ch(0.37, 1.0)
  walls[:, :, 2, 0] = _pack_wall_ch(1.0, 0.63)
  ct.wall_array().assign(walls)
  ct.set_walls()

  svopp = ct.svopp.numpy()
  desc = int(svopp[1, 1, 1])
  assert (desc >> 31) == 1, f"Expected planar SVOPP on 1 cm wall, got 0x{desc:08x}"
  assert (desc & 0xFFF) == 0xFF0, f"Expected 4 X-edges blocked, got 0x{desc & 0xFFF:03x}"

  # Fill cube texels: bright (100.0) for i <= 1, pitch black (0.0) for i >= 2.
  tex = np.zeros(ct.staging().shape, dtype=np.float16)
  tiles = ct.struct.tiles
  for face in range(6):
    y0, z0 = (face // tiles) * ny, (face % tiles) * nz
    tex[z0 : z0 + nz, y0 : y0 + ny, :2, :3] = 100.0
  ct.staging().assign(tex)
  ct.struct.texture.copy_from(ct.staging())

  # Query on dark side of wall (x_q = 1.95 -> u_x = 0.45 < 0.50, tangent outward = +z)
  cell_size = 1.0 / float(ct.struct.inv_cell[0])
  pts = np.array([[1.95 * cell_size, 2.0 * cell_size, 1.0 * cell_size]], dtype=np.float32)
  nrms = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
  res = wp.zeros(1, dtype=wp.vec4, device=dev)
  wp.launch(
    _eval_ambient_batch,
    dim=1,
    inputs=[
      ct.struct,
      wp.array(pts, dtype=wp.vec3, device=dev),
      wp.array(nrms, dtype=wp.vec3, device=dev),
      wp.array(nrms, dtype=wp.vec3, device=dev),
    ],
    outputs=[res],
    device=dev,
  )
  val = res.numpy()[0, :3]
  assert float(val.max()) == 0.0, f"Expected exact 0.0 leak on dark side of 1 cm wall, got {val}"


def test_svopp_45deg_sloped_wall_exact_plane_zero_leak() -> None:
  """SVOPP recovers an exact 45-degree plane across a dual cell and guarantees 0.0000 leak."""
  dev = wp.get_device("cpu")
  ct = gi_cube.CubeTexture((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 2, 2), 6, dev, cell=0.5)
  nx, ny, nz = ct.struct.counts
  walls = np.full((nz, ny, nx, 4), 0xFFFF, dtype=np.uint16)
  walls[..., 3] = 0x00FF
  # 45-degree wall x + y = 3.5 separating bright (i+j <= 2, value=100) from dark (i+j >= 3, value=0)
  # Inside dual cell (i0=1, j0=1): corners (1,1)=bright, (2,1),(1,2),(2,2)=dark!
  # Cut edges from (1,1) along +x at 0.5 and +y at 0.5.
  walls[:, 1, 1, 0] = _pack_wall_ch(0.5, 1.0)
  walls[:, 1, 2, 0] = _pack_wall_ch(1.0, 0.5)
  walls[:, 1, 1, 1] = _pack_wall_ch(0.5, 1.0)
  walls[:, 2, 1, 1] = _pack_wall_ch(1.0, 0.5)
  ct.wall_array().assign(walls)
  ct.set_walls()

  desc = int(ct.svopp.numpy()[1, 1, 1])
  assert (desc >> 31) == 1, f"Expected planar SVOPP on 45-degree wall, got 0x{desc:08x}"

  tex = np.zeros(ct.staging().shape, dtype=np.float16)
  tiles = ct.struct.tiles
  for face in range(6):
    y0, z0 = (face // tiles) * ny, (face % tiles) * nz
    for j in range(ny):
      for i in range(nx):
        if i + j <= 2:
          tex[z0 : z0 + nz, y0 + j, i, :3] = 100.0
  ct.staging().assign(tex)
  ct.struct.texture.copy_from(ct.staging())

  # Sample along the dark side of the 45-degree plane inside dual cell (1, 1, 1).
  cell_size = 1.0 / float(ct.struct.inv_cell[0])
  pts = np.array(
    [
      [1.85 * cell_size, 1.85 * cell_size, 1.0 * cell_size],
      [2.10 * cell_size, 1.65 * cell_size, 1.0 * cell_size],
      [1.65 * cell_size, 2.10 * cell_size, 1.0 * cell_size],
    ],
    dtype=np.float32,
  )
  nrms = np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32)
  res = wp.zeros(3, dtype=wp.vec4, device=dev)
  wp.launch(
    _eval_ambient_batch,
    dim=3,
    inputs=[
      ct.struct,
      wp.array(pts, dtype=wp.vec3, device=dev),
      wp.array(nrms, dtype=wp.vec3, device=dev),
      wp.array(nrms, dtype=wp.vec3, device=dev),
    ],
    outputs=[res],
    device=dev,
  )
  assert float(res.numpy()[:, :3].max()) == 0.0, f"45-deg wall leaked: {res.numpy()}"


def test_svopp_l_corner_subvoxel_anchor_zero_leak() -> None:
  """Non-planar L-corner (has_plane=0) uses sub-voxel wall-aware anchor flip so dark-side
  queries with u_x=0.34 (< 0.50) past a wall at u_x=0.25 have exact 0.0000 leak."""
  dev = wp.get_device("cpu")
  ct = gi_cube.CubeTexture((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 2, 2), 6, dev, cell=0.5)
  nx, ny, nz = ct.struct.counts
  walls = np.full((nz, ny, nx, 4), 0xFFFF, dtype=np.uint16)
  walls[..., 3] = 0x00FF
  # Vertical 1 cm wall at u_x = 0.25 between i=1 (bright) and i=2 (dark) + ceiling at u_z = 0.80
  walls[:, :, 1, 0] = _pack_wall_ch(0.25, 1.0)
  walls[:, :, 2, 0] = _pack_wall_ch(1.0, 0.75)
  walls[1, :, :, 2] = _pack_wall_ch(0.80, 1.0)
  walls[2, :, :, 2] = _pack_wall_ch(1.0, 0.20)
  ct.wall_array().assign(walls)
  ct.set_walls()

  desc = int(ct.svopp.numpy()[1, 1, 1])
  assert (desc >> 31) == 0, f"Expected non-planar L-corner (has_plane=0), got 0x{desc:08x}"

  tex = np.zeros(ct.staging().shape, dtype=np.float16)
  tiles = ct.struct.tiles
  for face in range(6):
    y0, z0 = (face // tiles) * ny, (face % tiles) * nz
    tex[z0 : z0 + nz, y0 : y0 + ny, :2, :3] = 100.0
  ct.staging().assign(tex)
  ct.struct.texture.copy_from(ct.staging())

  # Point on dark ceiling just below z=2.30, at x = 1.5 + 0.34 = 1.84 (< 2.0 midpoint!).
  # Bias along -z lands at (1.84, 2.0, 1.60) -> dual cell (1,1,1), t=(0.34, 0.5, 0.10).
  cell_size = 1.0 / float(ct.struct.inv_cell[0])
  pts = np.array([[1.84 * cell_size, 2.0 * cell_size, 2.25 * cell_size]], dtype=np.float32)
  nrms = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
  res = wp.zeros(1, dtype=wp.vec4, device=dev)
  wp.launch(
    _eval_ambient_batch,
    dim=1,
    inputs=[
      ct.struct,
      wp.array(pts, dtype=wp.vec3, device=dev),
      wp.array(nrms, dtype=wp.vec3, device=dev),
      wp.array(nrms, dtype=wp.vec3, device=dev),
    ],
    outputs=[res],
    device=dev,
  )
  assert float(res.numpy()[0, :3].max()) == 0.0, f"L-corner leaked: {res.numpy()}"


def test_compact_solids_rejects_45deg_wall_and_accepts_sofa() -> None:
  """`compact_solids` rejects a 45-degree diagonal wall (via face-diagonal runs) while accepting
  a long horizontal sofa / bathtub (1 long axis, short height)."""
  dev = wp.get_device("cpu")
  nz, ny, nx = 20, 24, 24
  walls = np.full((nz, ny, nx, 4), 0xFFFF, dtype=np.uint16)
  walls[..., 3] = 0x00FF
  inside_flag = 0x00FF | (1 << gi_cube.INSIDE_BIT)
  # 1. 45-degree diagonal wall: i + j in {22, 23}, all z in [0, 19] (long in Z and along (1,-1,0))
  for k in range(nz):
    for j in range(ny):
      for i in range(nx):
        if i + j in (22, 23):
          walls[k, j, i, 3] = inside_flag
  # 2. Horizontal sofa: x in [2, 16] (15 texels > 10), y in [2, 6], z in [1, 5]
  walls[1:6, 2:7, 2:17, 3] = inside_flag

  w_arr = wp.array(walls, dtype=wp.uint16, device=dev)
  wp.launch(gi_kernels.compact_solids, dim=(nz, ny, nx), outputs=[w_arr], device=dev)
  out = w_arr.numpy()[..., 3]
  cmp_mask = (np.right_shift(out, gi_cube.COMPACT_BIT) & 1) != 0
  # Sofa centre must be compact; 45-degree wall centre must NOT be compact!
  assert cmp_mask[3, 4, 9], "Expected horizontal sofa to be marked COMPACT_BIT=1"
  assert not cmp_mask[10, 11, 11], "45-degree diagonal wall was falsely marked COMPACT_BIT=1!"
  assert not cmp_mask[10, 12, 11], "45-degree diagonal wall was falsely marked COMPACT_BIT=1!"


def test_hw3d_directional_ao_matches_cpu_trilinear() -> None:
  """2-fetch HW-3D RGBA8 `ao_pos`/`ao_neg` directional AO matches `ao_vol` trilinear."""
  dev = wp.get_device("cpu")
  ct = gi_cube.CubeTexture((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 2, 2), 6, dev, cell=0.5)
  nz, ny, nx = ct.ao.shape[:3]
  rng = np.random.default_rng(42)
  ao_np = np.full((nz, ny, nx, 8), 255, dtype=np.uint8)
  ao_np[..., :6] = rng.integers(40, 256, size=(nz, ny, nx, 6), dtype=np.uint8)
  ct.ao.assign(ao_np)

  qs = rng.uniform(0.5, nx - 0.5, size=(16, 3)).astype(np.float32)
  dirs = rng.normal(size=(16, 3)).astype(np.float32)
  dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
  q_arr = wp.array(qs, dtype=wp.vec3, device=dev)
  d_arr = wp.array(dirs, dtype=wp.vec3, device=dev)

  ref = wp.zeros(16, dtype=float, device=dev)
  assert ct.struct.has_ao_tex == 0
  wp.launch(_eval_ao_batch, dim=16, inputs=[ct.ao, ct.struct, q_arr, d_arr], outputs=[ref], device=dev)

  ct.set_ao()
  assert ct.struct.has_ao_tex == 1
  got = wp.zeros(16, dtype=float, device=dev)
  wp.launch(_eval_ao_batch, dim=16, inputs=[ct.ao, ct.struct, q_arr, d_arr], outputs=[got], device=dev)
  np.testing.assert_allclose(got.numpy(), ref.numpy(), atol=1.5e-2)


def test_svopp_never_self_clamps_curved_wall_or_curtain() -> None:
  """`_svopp_clamp_desc` requires `|s0| > min_s0` (`0.12` near compact, `0.18` otherwise), so a
  surface point lying slightly behind a cell-averaged wall plane (`|s0| = 0.08`) is NEVER
  self-clamped onto the wrong side even when a neighbour has `SOLID_SHIFT` set (`T3` regression)."""
  dev = wp.get_device("cpu")
  ct = gi_cube.CubeTexture((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 2, 2), 6, dev, cell=0.5)
  nx, ny, nz = ct.struct.counts
  walls = np.full((nz, ny, nx, 4), 0xFFFF, dtype=np.uint16)
  walls[..., 3] = 0x00FF
  # Wall plane at x = 2.0 (between i=1 bright=100 and i=2 dark=0); set SOLID_SHIFT on i=1.
  walls[:, :, 1, 0] = _pack_wall_ch(0.50, 1.0)
  walls[:, :, 2, 0] = _pack_wall_ch(1.0, 0.50)
  walls[:, :, 1, 3] = 0x00FF | (1 << gi_cube.SOLID_SHIFT)
  ct.wall_array().assign(walls)
  ct.set_walls()

  tex = np.zeros(ct.staging().shape, dtype=np.float16)
  tiles = ct.struct.tiles
  for face in range(6):
    y0, z0 = (face // tiles) * ny, (face % tiles) * nz
    tex[z0 : z0 + nz, y0 : y0 + ny, :2, :3] = 100.0
  ct.staging().assign(tex)
  ct.struct.texture.copy_from(ct.staging())

  # Surface point at x = 1.92 (0.08 texels behind x=2.0), outward = (+1, 0, 0) into dark side (0.0).
  cell_size = 1.0 / float(ct.struct.inv_cell[0])
  pts = np.array([[1.92 * cell_size, 2.0 * cell_size, 2.0 * cell_size]], dtype=np.float32)
  nrms = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
  res = wp.zeros(1, dtype=wp.vec4, device=dev)
  wp.launch(
    _eval_ambient_batch,
    dim=1,
    inputs=[
      ct.struct,
      wp.array(pts, dtype=wp.vec3, device=dev),
      wp.array(nrms, dtype=wp.vec3, device=dev),
      wp.array(nrms, dtype=wp.vec3, device=dev),
    ],
    outputs=[res],
    device=dev,
  )
  assert float(res.numpy()[0, :3].max()) == 0.0, f"Curved wall self-clamped onto bright side: {res.numpy()}"


def test_svopp_nonplanar_never_flips_backward_against_outward() -> None:
  """In non-planar curtain-pleat cells (`has_plane=0`), the sub-voxel anchor flip must not jump
  backward against `outward` into the bright exterior (`01_loft` regression)."""
  dev = wp.get_device("cpu")
  ct = gi_cube.CubeTexture((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 2, 2), 6, dev, cell=0.5)
  nx, ny, nz = ct.struct.counts
  walls = np.full((nz, ny, nx, 4), 0xFFFF, dtype=np.uint16)
  walls[..., 3] = 0x00FF
  # Non-planar cell (1, 1, 1): wall along +X from i=1 at dx=0.12 and along +Y from j=1 at dy=0.50.
  walls[:, :, 1, 0] = _pack_wall_ch(0.12, 1.0)
  walls[:, :, 2, 0] = _pack_wall_ch(1.0, 0.88)
  walls[:, 1, :, 1] = _pack_wall_ch(0.50, 1.0)
  walls[:, 2, :, 1] = _pack_wall_ch(1.0, 0.50)
  ct.wall_array().assign(walls)
  ct.set_walls()
  assert (int(ct.svopp.numpy()[1, 1, 1]) >> 31) == 0

  tex = np.zeros(ct.staging().shape, dtype=np.float16)
  tiles = ct.struct.tiles
  for face in range(6):
    y0, z0 = (face // tiles) * ny, (face % tiles) * nz
    # Exterior i >= 2 is bright (100.0); room i <= 1 is dark (0.0).
    tex[z0 : z0 + nz, y0 : y0 + ny, 2:, :3] = 100.0
  ct.staging().assign(tex)
  ct.struct.texture.copy_from(ct.staging())

  # Surface in room pleat trough at (1.92, 2.75, 2.0), outward = (-0.28, -0.96, 0) -> q_end
  # lands in dual cell (1, 1, 1) with t_x=0.14 > dx=0.12; backward flip (+X) must be blocked!
  cell_size = 1.0 / float(ct.struct.inv_cell[0])
  pts = np.array([[1.92 * cell_size, 2.75 * cell_size, 2.0 * cell_size]], dtype=np.float32)
  nrms = np.array([[-0.28, -0.96, 0.0]], dtype=np.float32)
  nrms /= np.linalg.norm(nrms, axis=1, keepdims=True)
  res = wp.zeros(1, dtype=wp.vec4, device=dev)
  wp.launch(
    _eval_ambient_batch,
    dim=1,
    inputs=[
      ct.struct,
      wp.array(pts, dtype=wp.vec3, device=dev),
      wp.array(nrms, dtype=wp.vec3, device=dev),
      wp.array(nrms, dtype=wp.vec3, device=dev),
    ],
    outputs=[res],
    device=dev,
  )
  assert float(res.numpy()[0, :3].max()) == 0.0, f"Pleat flipped backward into bright exterior: {res.numpy()}"
