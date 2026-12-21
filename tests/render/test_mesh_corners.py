"""The device corner values of writable mesh sub-slots (`core/kernels/mesh_corners.py`) against the
host bake and packers they replace (`writable.bake_parts`, `octahedral.pack_*_host`,
`dynamic_meshes.corner_tangents`): every written row bit for bit, every other row untouched."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import warp as wp

from raywarp.core.kernels import mesh_corners
from raywarp.core.kernels.mesh_corners import CHUNK, CornerPools, CornerWork
from raywarp.core.pipeline.gpu_scene.dynamic_meshes import corner_tangents
from raywarp.core.pipeline.gpu_scene.writable import Geometry, bake_parts, bake_positions, normal_transform
from raywarp.core.shade.materials import octahedral

_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]
_WIDTHS = {"normals": 3, "uv0": 2, "uv1": 2, "colors": 4}
_ALL = frozenset(_WIDTHS)
_EYE = np.eye(3)
_MIRROR = np.diag([0.5, 0.5, -0.5])
_STRETCH = np.array([[1.0, 0.3, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.5]])
_FLAT = np.diag([1.0, 1.0, 0.0])
# Rows kept by the pools where nothing is written (sentinels).
_NONE = {"normal": 0xDEADBEEF, "texcoord": (12345, -12345), "color": (-7.0, -7.0, -7.0, -7.0)}
_SPARE = 2  # rows past each segment's triangles


def _geometry(ntri: int, nparts: int, rng: np.random.Generator, *, names: frozenset[str] = _ALL) -> Geometry:
  """`ntri` random triangles of `nparts` sub-slots (all but the last used when there are more than
  two: a sparse grouping), random corner values (a fifth of the normals zero)."""
  nvert = max(3, ntri // 2 + 3)
  positions = rng.normal(size=(nvert, 3)).astype(np.float32)
  triangles = rng.integers(0, nvert, (ntri, 3)).astype(np.int32)
  part = rng.integers(0, max(1, nparts - (nparts > 2)), ntri).astype(np.int32)
  corners = {
    "normals": (rng.normal(size=(ntri, 3, 3)) * (rng.random((ntri, 1, 1)) > 0.2)).astype(np.float32),
    "uv0": rng.uniform(-1.5, 2.5, (ntri, 3, 2)).astype(np.float32),
    "uv1": rng.uniform(0.0, 1.0, (ntri, 3, 2)).astype(np.float32),
    "colors": rng.random((ntri, 3, 4)).astype(np.float32),
  }
  return Geometry(positions, triangles, part, {n: v for n, v in corners.items() if n in names}, nparts)


@dataclasses.dataclass
class _Run:
  """A workspace over one asset's sub-slots (copy-major), its pools and segments."""

  work: CornerWork
  pools: CornerPools
  table: np.ndarray
  vert: np.ndarray
  face: np.ndarray
  corner: dict[str, np.ndarray]


def _setup(geo: Geometry, shapes: list[np.ndarray], device: str, *, chunk: int = CHUNK, tangents: bool = True) -> _Run:
  """The pools of every copy (`shapes`) of `geo` laid out like `writable.layout` (sub-slots of
  their triangles and `_SPARE` more), its baked points and triangles written as the registry
  writes them, the corner pools at `_NONE`."""
  nparts, ncopy = geo.nparts, len(shapes)
  counts = np.asarray(geo.counts)
  vert = np.arange(ncopy) * geo.nvert
  fcap = np.tile(counts + _SPARE, ncopy)
  face = np.concatenate([[0], np.cumsum(fcap)[:-1]])
  corner = {name: 3 * face + (3 * int(fcap.sum()) if name == "uv1" else 0) for name in _WIDTHS}
  for name in _WIDTHS:
    if name not in geo.corners:
      corner[name] = np.full(len(fcap), -1)
  points = np.zeros((max(ncopy * geo.nvert, 1), 3), np.float32)
  tris = np.zeros((max(int(fcap.sum()), 1), 3), np.int32)
  for c, shape in enumerate(shapes):
    positions = bake_positions(geo, shape)
    points[vert[c] : vert[c] + geo.nvert] = positions
    for p, part in enumerate(bake_parts(geo, shape, positions, read_by_part=[frozenset()] * nparts)):
      k = c * nparts + p
      tris[face[k] : face[k] + len(part.triangles)] = part.triangles
  rows = 3 * int(fcap.sum()) + 1
  pools = CornerPools(
    normal=wp.array(np.full(rows, _NONE["normal"], np.uint32), dtype=wp.uint32, device=device),
    texcoord=wp.array(np.tile(np.array(_NONE["texcoord"], np.int16), (2 * rows, 1)), dtype=wp.vec2s, device=device),
    color=wp.array(np.tile(np.array(_NONE["color"], np.float32), (rows, 1)), dtype=wp.vec4, device=device),
    tangent=wp.array(np.full(rows if tangents else 0, _NONE["normal"], np.uint32), dtype=wp.uint32, device=device),
    vert=wp.array(points, dtype=wp.vec3, device=device),
    face=wp.array(tris, dtype=wp.vec3i, device=device),
  )
  transforms = np.stack([normal_transform(s) for s in shapes])
  work = CornerWork(device, fields=frozenset(geo.corners), chunk=chunk, nslot=ncopy * nparts, transforms=transforms)
  return _Run(work, pools, work.table, vert, face, corner)


def _write(run: _Run, geo: Geometry, shapes: list[np.ndarray], write: frozenset[str], tangent: bool) -> tuple[int, int]:
  """Writes every sub-slot's attributes `write` (and its tangents) through the workspace and reads
  its UV ranges back; returns `CornerWork.write`'s (bytes, launches)."""
  nparts = geo.nparts
  write = write & frozenset(geo.corners)
  tangent = tangent and {"normals", "uv0"} <= set(geo.corners)
  for c, shape in enumerate(shapes):
    identity = bool(np.array_equal(shape, _EYE))
    flags = mesh_corners.slot_flags(
      write, tangent, mirrored=not identity and np.linalg.det(shape) < 0.0, transformed=not identity
    )
    for p in range(nparts):
      k = c * nparts + p
      run.table[k] = (
        run.corner["normals"][k],
        run.corner["uv0"][k],
        run.corner["uv1"][k],
        run.corner["colors"][k],
        run.vert[c],
        run.face[k],
        flags,
        c,
      )
  run.work.send_table()
  read = write | (frozenset({"normals", "uv0"}) if tangent else frozenset())
  out = run.work.write(
    geo.corners,
    geo.part,
    geo.rank(),
    first=0,
    nparts=nparts,
    ncopy=len(shapes),
    read=read,
    uv=write & {"uv0", "uv1"},
    pools=run.pools,
  )
  run.work.read_ranges()
  return out


def _check(run: _Run, geo: Geometry, shapes: list[np.ndarray], write: frozenset[str], tangent: bool) -> None:
  """Every sub-slot holds the host bake's packed rows of `write` and tangents, every other row
  of the pools its sentinel; the UV ranges equal `pack_uvs_host`'s."""
  write = write & frozenset(geo.corners)
  tangent = tangent and {"normals", "uv0"} <= set(geo.corners)
  normal = run.pools.normal.numpy()
  texcoord = run.pools.texcoord.numpy()
  color = run.pools.color.numpy()
  tangents = run.pools.tangent.numpy()
  ranges = run.work.ranges()
  pools = {"normal": normal, "texcoord": texcoord, "color": color, "tangent": tangents}
  seen = {name: np.zeros(len(a), bool) for name, a in pools.items()}
  for c, shape in enumerate(shapes):
    positions = bake_positions(geo, shape)
    for p, part in enumerate(bake_parts(geo, shape, positions)):
      k = c * geo.nparts + p
      t = len(part.triangles)
      where = f"copy {c} sub-slot {p}"
      if "normals" in write:
        base = run.corner["normals"][k]
        want = octahedral.pack_normals_host(part.corners["normals"].reshape(-1, 3))
        np.testing.assert_array_equal(normal[base : base + 3 * t], want, err_msg=f"{where} normals")
        seen["normal"][base : base + 3 * t] = True
      if tangent:
        base = run.corner["normals"][k]
        want = octahedral.pack_tangents_host(corner_tangents(positions, part))
        np.testing.assert_array_equal(tangents[base : base + 3 * t], want, err_msg=f"{where} tangents")
        seen["tangent"][base : base + 3 * t] = True
      for s, name in enumerate(("uv0", "uv1")):
        if name not in write:
          continue
        base = run.corner[name][k]
        codes, want_range = octahedral.pack_uvs_host(part.corners[name].reshape(-1, 2), [(0, 3 * t)])
        np.testing.assert_array_equal(texcoord[base : base + 3 * t], codes, err_msg=f"{where} {name}")
        if geo.ntri:  # without triangles nothing runs: the registry keeps the default range
          np.testing.assert_array_equal(ranges[k, s], want_range[0], err_msg=f"{where} {name} range")
        seen["texcoord"][base : base + 3 * t] = True
      if "colors" in write:
        base = run.corner["colors"][k]
        np.testing.assert_array_equal(
          color[base : base + 3 * t], part.corners["colors"].reshape(-1, 4), err_msg=f"{where} colors"
        )
        seen["color"][base : base + 3 * t] = True
  for name, values in pools.items():
    assert np.all(values[~seen[name]] == _NONE["normal" if name == "tangent" else name]), f"{name}: a row not written changed"


def _roundtrip(
  geo: Geometry,
  shapes: list[np.ndarray],
  device: str,
  *,
  write: frozenset[str] = _ALL,
  tangent: bool = True,
  chunk: int = CHUNK,
) -> tuple[int, int]:
  run = _setup(geo, shapes, device, chunk=chunk)
  out = _write(run, geo, shapes, write, tangent)
  _check(run, geo, shapes, write, tangent)
  return out


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ntri", [0, 1, CHUNK - 1, CHUNK, CHUNK + 1])
def test_ranges_of_any_size_pack_as_the_host_does(device, ntri):
  geo = _geometry(ntri, 2, np.random.default_rng(ntri))
  sent, launches = _roundtrip(geo, [_EYE, _MIRROR], device)
  spans = -(-ntri // CHUNK)
  assert launches == (2 + 2 * spans if ntri else 0)  # clear, reduce and pack per range, finish
  per = sum(mesh_corners.STAGED_BYTES.values())
  assert sent == ntri * per + (
    0 if spans < 2 else ntri * (mesh_corners.STAGED_BYTES["uv0"] + mesh_corners.STAGED_BYTES["uv1"] + 4)
  )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("nparts", [1, 2, 5])
def test_copies_mirrors_stretches_and_singular_rests(device, nparts):
  # Ranges of 7 triangles: each sub-slot's UV extremes sit in other ranges than its first.
  geo = _geometry(61, nparts, np.random.default_rng(nparts))
  geo.corners["uv0"][3, 1] = (-40.0, 9.0)
  geo.corners["uv0"][58, 2] = (3.0, 55.0)
  _roundtrip(geo, [_EYE, _MIRROR, _STRETCH, _FLAT, -_STRETCH], device, chunk=7)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
  ("write", "tangent"),
  [
    (frozenset({"uv1"}), False),
    (frozenset({"colors"}), False),
    (frozenset({"normals"}), False),
    (frozenset(), True),
    (frozenset({"uv0"}), True),
  ],
)
def test_one_attribute_writes_its_rows_alone(device, write, tangent):
  geo = _geometry(40, 2, np.random.default_rng(5))
  _roundtrip(geo, [_EYE, _STRETCH], device, write=write, tangent=tangent, chunk=16)


@pytest.mark.parametrize("device", _DEVICES)
def test_nothing_to_read_launches_nothing(device):
  geo = _geometry(30, 2, np.random.default_rng(6), names=frozenset())
  assert _roundtrip(geo, [_EYE, _MIRROR], device, tangent=True) == (0, 0)
  geo = _geometry(30, 2, np.random.default_rng(6), names=frozenset({"colors"}))
  run = _setup(geo, [_EYE], device)
  assert _write(run, geo, [_EYE], frozenset(), False) == (0, 0)
  _check(run, geo, [_EYE], frozenset(), False)


@pytest.mark.parametrize("device", _DEVICES)
def test_uv_edges_half_codes_and_degenerate_tangents(device):
  rng = np.random.default_rng(7)
  geo = _geometry(48, 4, rng)
  geo.part[:] = np.repeat(np.arange(4), 12)
  uv0, uv1, normals = geo.corners["uv0"], geo.corners["uv1"], geo.corners["normals"]
  # Sub-slot 0: a seam (u near 0 and near 1 in one triangle), negative UVs.
  uv0[:12] = rng.uniform(-3.0, -1.0, (12, 3, 2))
  uv0[0] = [(0.001, 0.5), (0.999, 0.5), (0.5, 0.9)]
  # Sub-slot 1: constant UVs, then a range narrower than the smallest half extent.
  uv0[12:24] = 0.25
  uv1[12:24] = np.float32(0.5) + rng.uniform(0.0, 1.0e-7, (12, 3, 2)).astype(np.float32)
  # Sub-slot 2: codes on exact halves (range [-32767, 32767]: unit inverse scale), halves to even.
  halves = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 32766.5, -32766.5], np.float32)
  uv0[24:36] = rng.choice(halves, (12, 3, 2))
  uv0[24, 0], uv0[24, 1] = (-32767.0, -32767.0), (32767.0, 32767.0)
  # Normals whose float32 codes land on halves too, zero normals and normals along the edges.
  odd = (np.arange(1, 40, 2, dtype=np.float32) * 0.5) / np.float32(32767.0)
  normals[24:36, :, 0] = rng.choice(odd, (12, 3))
  normals[24:36, :, 1] = rng.choice(odd, (12, 3))
  normals[24:36, :, 2] = 1.0 - normals[24:36, :, 0] - normals[24:36, :, 1]
  normals[36:40] = 0.0
  # Sub-slot 3: degenerate UVs (no tangent), and tangents along the normal.
  uv0[36:40] = 0.75
  p = geo.positions[geo.triangles[40:48]]
  normals[40:48] = (p[:, 1] - p[:, 0])[:, None, :]
  uv0[40:48] = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
  _roundtrip(geo, [_EYE, _MIRROR, _STRETCH, _FLAT], device, chunk=13)


def test_rank_inverts_the_stable_order():
  part = np.array([2, 0, 2, 1, 0, 0, 2], np.int32)
  geo = Geometry(np.zeros((3, 3), np.float32), np.zeros((7, 3), np.int32), part, {}, 4)
  order, rank = geo.order(), geo.rank()
  assert rank.dtype == np.int32
  starts = np.cumsum(geo.counts) - geo.counts
  np.testing.assert_array_equal(order[starts[part] + rank], np.arange(7))
  assert geo.rank() is rank
