"""Linear Light-Group Basis GI: full-resolution additive lighting basis cubes for domain
randomisation with zero per-world relight rays.

Light transport is linear in source emission: for any per-world change of light colour, intensity,
on/off activity or environment intensity (including lights that were dark at bake time and pure
hue rotations such as red -> blue), the indirect irradiance is the exact linear combination

  E_w(x, n) = sum_{k=0}^{K-1} c_{w,k} * B_k(x, n)

where each `B_k(x, n)` is an ambient-cube slab baked for light group `k` at unit-white `(1, 1, 1)`
intensity (up to 7 light groups plus a sky and an emissive-mesh basis, `K <= MAX_BASIS_GROUPS = 9`).

Bake cost: ONE shared geometry trace over the probe rays (`make_basis_trace_kernel`) records hit
geometry (`RayHits`) and per-group direct illumination (`basis_fixed[k]`) simultaneously, then
runs `updates - 1` multi-bounce iterations per group (`bounce_basis_hits`) with zero extra ray
traces. Every basis slab shares `Volume.cube.walls` and `Volume.cube.ao` (one wall-aware
`lookup_point` per pixel; inactive groups with `c_{w,k} == (0, 0, 0)` perform zero texture
fetches).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp._base.records import record_field
from raywarp.core.kernels.abi.tables import batched1d
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.platform.device import host_copy, launch_bands
from raywarp.core.shade.gi import cube as cube_lib
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.gi.atlas import Atlas
from raywarp.core.shade.gi.cube import FACES, VISIBLE_MIN, Cube, CubeTexture
from raywarp.core.shade.gi.probes import IRR_TEXELS, MISS_DISTANCE, Volume, lookup, probe_position
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import pack as light_pack
from raywarp.core.shade.lights.portals import empty_portals
from raywarp.core.shade.lights.punctual import Light, Lights
from raywarp.core.shade.materials.octahedral import unpack_unit

if TYPE_CHECKING:
  from collections.abc import Callable

  from raywarp.core.shade.gi.volume import Page, ProbeInputs, ProbeVolume

wp.set_module_options({"enable_backward": False, "max_unroll": 0})

# Maximum basis groups (up to 7 light groups + 1 sky group + 1 emissive-mesh group).
MAX_LIGHT_BASES: Final = 7
MAX_BASIS_GROUPS: Final = MAX_LIGHT_BASES + 2
# Minimum rows per CPU launch band.
_CUBE_ROW_BAND: Final = 8


def assign_basis_groups(
  nlight: int,
  power: np.ndarray[[int], np.dtype[np.float32]],
  dynamic: tuple[int, ...] = (),
) -> tuple[np.ndarray[[int], np.dtype[np.int32]], int, np.ndarray[[int], np.dtype[np.int32]]]:
  """Assigns each non-dynamic light to a basis group in `[0, nlight_groups)` (at most
  `MAX_LIGHT_BASES = 7`), reserving `nlight_groups` for sky/env and `nlight_groups + 1` for
  emissive-mesh bounce.

  Returns `(group_of, nbasis, group_is_unit)`:
  - `group_of`: `(nlight,)` int32 group index (`-1` for dynamic lights).
  - `nbasis`: total basis groups (`nlight_groups + 2 <= MAX_BASIS_GROUPS`).
  - `group_is_unit`: `(nbasis,)` int32: 1 for single-light groups baked at unit-white `(1, 1, 1)`
    with intensity 1 (exact for dark-at-bake lights and arbitrary hue rotations), 0 for aggregated
    groups, sky, or emissive-mesh groups.
  """
  group_of = np.full(max(nlight, 1), -1, dtype=np.int32)
  skipped = set(dynamic)
  live = np.array([i for i in range(nlight) if i not in skipped], dtype=np.int64)
  if not len(live):
    return group_of[:nlight], 2, np.array([0, 0], dtype=np.int32)
  p = power[:nlight] if len(power) >= nlight else np.zeros(nlight, np.float32)
  order = live[np.argsort(-p[live], kind="stable")]
  n_light_groups = min(len(order), MAX_LIGHT_BASES)
  counts = np.zeros(n_light_groups, dtype=np.int32)
  for rank, li in enumerate(order.tolist()):
    g = min(rank, n_light_groups - 1)
    group_of[li] = g
    counts[g] += 1
  nbasis = n_light_groups + 2
  is_unit = np.zeros(nbasis, dtype=np.int32)
  for g in range(n_light_groups):
    if counts[g] == 1:
      is_unit[g] = 1
  return group_of[:nlight], nbasis, is_unit


@wp.struct
class BasisTraceLaunch:
  """Launch parameters for the single-trace multi-basis bake (`make_basis_trace_kernel`)."""

  dirs: wp.array1d[wp.vec3]
  group_of: wp.array1d[wp.int32]
  group_is_unit: wp.array1d[wp.int32]
  nbasis: int
  sky_group: int
  nray: int
  spread: float
  first: int
  nprobe: int
  # The world whose camera 0, materials, lights and environment shade the hits (0 for a basis
  # every world shares; the probe rays trace the static geometry every world shares).
  world: int
  # The bake's gate flag (`volume.Gate`): no ray traced and no output written while it is 0.
  gate: wp.array1d[int]
  # Outputs:
  basis_fixed: wp.array3d[wp.vec3]  # (nbasis, nprobe, nray)
  ray_dist: wp.array2d[float]  # (nprobe, nray)
  ray_sky: wp.array2d[float]  # (nprobe, nray)
  hits: gi_kernels.RayHits


class BasisWork:
  """The arrays of a basis bake (`BasisVolume.bake`, kept for `rebake`): the trace's outputs, the
  per-basis irradiance maps and their atlas, the rays' radiance and the bounces' indirect light
  (`bounces`); the scratch the bases of a volume's pages bake over one page at a time
  (`BasisVolume.bake_row`)."""

  def __init__(self, nbasis: int, vol: ProbeVolume, *, bounces: bool) -> None:
    """Allocates the arrays of `nbasis` basis groups over the probes and rays of `vol`."""
    dev = vol.device
    nprobe, nray = vol.nprobe, vol.rays
    self.basis_fixed = wp.zeros((nbasis, nprobe, nray), dtype=wp.vec3, device=dev)
    self.ray_dist = wp.full((nprobe, nray), MISS_DISTANCE, dtype=float, device=dev)
    self.ray_sky = wp.zeros((nprobe, nray), dtype=float, device=dev)
    self.hits = vol._hits(nprobe)  # noqa: SLF001 (the volume's ray-hit layout)
    self.basis_irrad = wp.zeros((nbasis * nprobe, IRR_TEXELS * IRR_TEXELS), dtype=wp.vec4h, device=dev)
    self.unfiltered = wp.empty_like(self.basis_irrad)
    self.basis_atlas = Atlas(nbasis * nprobe, IRR_TEXELS, 4, dev)
    self.ray_radiance = wp.zeros((nprobe, nray), dtype=wp.vec4, device=dev)
    self.indirect = wp.empty_like(self.basis_fixed) if bounces else None
    self.rep_all = wp.array(np.arange(nbasis).astype(np.int32), dtype=wp.int32, device=dev)
    self.no_portals = empty_portals(dev)
    self.world_group = wp.zeros(1, dtype=wp.int32, device=dev)

  def view(self, struct: Volume, cube: Cube) -> Volume:
    """A `Volume` over the basis maps sharing `struct`'s distances and placement, resampled into
    `cube`."""
    bvol = Volume()
    bvol.origin = struct.origin
    bvol.spacing = struct.spacing
    bvol.counts = struct.counts
    bvol.normal_bias = struct.normal_bias
    bvol.max_distance = struct.max_distance
    bvol.scale = struct.scale
    bvol.nprobe = struct.nprobe
    bvol.world_group = self.world_group
    bvol.irradiance = self.basis_irrad
    bvol.distance = struct.distance
    bvol.offset = struct.offset
    bvol.active = struct.active
    bvol.irradiance_atlas = self.basis_atlas.texture
    bvol.irradiance_tiles = self.basis_atlas.tiles
    bvol.distance_atlas = struct.distance_atlas
    bvol.distance_tiles = struct.distance_tiles
    bvol.cube = cube
    bvol.relight = struct.relight
    bvol.extras = struct.extras
    return bvol


def _copy_struct[S](s: S, **changes: object) -> S:
  """Shallow copy of Warp struct `s` with fields `changes` replaced."""
  out = type(s)()
  for name, value in bake_cache.fields(s).items():
    setattr(out, name, changes.get(name, value))
  return out


def _unit_area_radiance_host(shape: int, radius: float, half: tuple[float, float]) -> tuple[float, float, float]:
  """Host equivalent of `pack.area_radiance(shape, radius, half, (1, 1, 1), 1.0)`."""
  r = max(radius, area_lights.MIN_AREA_RADIUS)
  if shape == area_lights.SHAPE_RECT:
    if half[0] <= 0.0 or half[1] <= 0.0:
      return (0.0, 0.0, 0.0)
    area = 4.0 * half[0] * half[1]
  elif shape == area_lights.SHAPE_TUBE:
    if half[0] <= 0.0:
      return (0.0, 0.0, 0.0)
    area = 4.0 * r * half[0]
  else:
    area = r * r * math.pi
  rad = 1.0 / max(area, area_lights.MIN_AREA)
  return (rad, rad, rad)


@wp.kernel
def _copy_basis_fixed(
  # In:
  basis_fixed: wp.array3d[wp.vec3],
  ray_dist: wp.array2d[float],
  basis_k: int,
  # Out:
  ray_radiance: wp.array2d[wp.vec4],
):
  """Copies basis group `basis_k`'s direct ray results into `ray_radiance` for blending."""
  probe, r = wp.tid()
  c = basis_fixed[basis_k, probe, r]
  ray_radiance[probe, r] = wp.vec4(c[0], c[1], c[2], ray_dist[probe, r])


@wp.kernel
def _add_basis_indirect(
  # In:
  basis_fixed: wp.array3d[wp.vec3],
  indirect: wp.array3d[wp.vec3],
  ray_dist: wp.array2d[float],
  basis_k: int,
  # Out:
  ray_radiance: wp.array2d[wp.vec4],
):
  """Basis group `basis_k`'s ray results: its traced light plus a bounce traced again."""
  probe, r = wp.tid()
  c = basis_fixed[basis_k, probe, r] + indirect[basis_k, probe, r]
  ray_radiance[probe, r] = wp.vec4(c[0], c[1], c[2], ray_dist[probe, r])


@wp.kernel
def bounce_basis_hits(
  # Model:
  vol: Volume,
  basis_cube: Cube,
  # Data in:
  dirs: wp.array1d[wp.vec3],
  hits: gi_kernels.RayHits,
  basis_fixed: wp.array3d[wp.vec3],
  ray_dist: wp.array2d[float],
  # In:
  basis_k: int,
  # Out:
  ray_radiance: wp.array2d[wp.vec4],
):
  """Adds one bounce of indirect light to basis group `basis_k`'s hits from its own basis cube
  slab (0 RT rays)."""
  probe, r = wp.tid()
  light = basis_fixed[basis_k, probe, r]
  at = hits.at[probe, r]
  if at >= 0.0:
    n = hits.normals[probe, r]
    p = probe_position(vol, probe) + dirs[r] * at
    e = cube_lib.ambient(basis_cube, basis_k, p, unpack_unit(n[0]), unpack_unit(n[1]))
    inv = 1.0 / vol.scale
    light += wp.cw_mul(wp.vec3(hits.weight[probe, r]), wp.vec3(e[0] * inv, e[1] * inv, e[2] * inv))
  ray_radiance[probe, r] = wp.vec4(light[0], light[1], light[2], ray_dist[probe, r])


@wp.kernel
def _resample_basis_cube(
  # Model:
  vol: Volume,
  basis_cube: Cube,
  # Data in:
  ao: wp.array4d[wp.uint8],
  # In:
  gate: wp.array1d[int],
  nbasis: int,
  row0: int,
  # Out:
  texels: wp.array4d[wp.float16],
):
  """Resamples all `nbasis` basis irradiance maps into `basis_cube` sharing `vol.cube.walls` and
  `ao` (none while `gate[0]` is 0)."""
  k_basis, r, i = wp.tid()
  if k_basis >= nbasis or gate[0] == 0:
    return
  k, j = (row0 + r) // basis_cube.counts[1], (row0 + r) % basis_cube.counts[1]
  p = gi_kernels.texel_centre(basis_cube, i, j, k)
  sight = cube_lib.wall_channel(basis_cube, i, j, k, 3)
  row = k_basis * vol.nprobe
  nfaces = int(FACES)
  for face in range(nfaces):
    axis = gi_kernels._face_axis(face)
    p_back = p - axis * basis_cube.bias
    v, seen = lookup(vol, row, p_back, p, p, axis, sight)
    c_open = gi_kernels.contact_open(ao, i, j, k, face)
    v = wp.vec4(v[0] * c_open, v[1] * c_open, v[2] * c_open, v[3])
    cube_lib.write_texel(
      basis_cube,
      k_basis * wp.static(FACES) + face,
      k,
      j,
      i,
      cube_lib.store_texel(v, seen >= wp.static(VISIBLE_MIN), 3),
      texels,
    )


@wp.func
def _write_weights(
  # In:
  packed: wp.array2d[Light],
  row: int,
  group_of: wp.array1d[wp.int32],
  group_is_unit: wp.array1d[wp.int32],
  authored_power: wp.array1d[wp.vec3],
  e: float,
  authored_env: float,
  vol_scale: float,
  nbasis: int,
  sky_group: int,
  w: int,
  # Out:
  weights: wp.array2d[wp.vec3],
):
  """Row w of `weights` from row `row` of the packed lights and environment intensity `e`
  (`update_basis_weights`)."""
  for k in range(nbasis):
    weights[w, k] = wp.vec3(0.0)
  if packed.shape[0] > 0:
    n = wp.min(group_of.shape[0], packed.shape[1])
    for li in range(n):
      g = group_of[li]
      if g >= 0 and g < sky_group:
        light = packed[row, li]
        if light.active:
          weights[w, g] = weights[w, g] + light.color * light.intensity
  for k in range(sky_group):
    if group_is_unit[k] != 0:
      weights[w, k] = weights[w, k] * vol_scale
    else:
      a = authored_power[k]
      cur = weights[w, k]
      ratio = wp.vec3(0.0)
      for ch in range(3):
        if a[ch] > 1.0e-30:
          ratio[ch] = cur[ch] / a[ch]
      weights[w, k] = ratio
  sky_w = wp.where(authored_env > 1.0e-30, e / authored_env, e)
  weights[w, sky_group] = wp.vec3(sky_w, sky_w, sky_w)
  if sky_group + 1 < nbasis:
    weights[w, sky_group + 1] = wp.vec3(1.0, 1.0, 1.0)


@wp.kernel
def update_basis_weights(
  # In:
  packed: wp.array2d[Light],
  group_of: wp.array1d[wp.int32],
  group_is_unit: wp.array1d[wp.int32],
  authored_power: wp.array1d[wp.vec3],
  env_intensity: wp.array1d[float],
  authored_env: float,
  vol_scale: float,
  nbasis: int,
  sky_group: int,
  # Out:
  weights: wp.array2d[wp.vec3],
):
  """Computes exact per-world linear basis weights `weights[w, k]` on device (0 relight rays,
  graph-capturable):
  - Single-light unit groups (`group_is_unit[k] == 1`): `light.color * light.intensity * vol_scale`
    when active else `(0, 0, 0)` (unit-white slabs are baked at scale 1.0 to avoid float16
    subnormal underflow at high EV100, and `_unscale` divides by `vol_scale` at lookup).
  - Aggregated light groups (`group_is_unit[k] == 0`): per-channel ratio of current summed power
    to authored power.
  - Sky group (`sky_group`): `env_intensity[w] / authored_env` when authored sky > 0 else `1.0`.
  - Emissive-mesh group (`sky_group + 1`): constant `1.0` (unaffected by `env_intensity`).
  """
  w = wp.tid()
  row = w % wp.max(packed.shape[0], 1)
  e = batched1d(env_intensity, w) if env_intensity.shape[0] > 0 else float(0.0)
  _write_weights(
    packed, row, group_of, group_is_unit, authored_power, e, authored_env, vol_scale, nbasis, sky_group, w, weights
  )


@wp.kernel
def update_row_weights(
  # In:
  packed: wp.array2d[Light],
  group_of: wp.array1d[wp.int32],
  group_is_unit: wp.array1d[wp.int32],
  authored_power: wp.array1d[wp.vec3],
  env_intensity: wp.array1d[float],
  authored_env: wp.array1d[float],
  vol_scale: float,
  nbasis: int,
  sky_group: int,
  world: int,
  # Out:
  weights: wp.array2d[wp.vec3],
):
  """`update_basis_weights` of world `world` alone into row 0 of `weights`, against the authored
  powers and sky the basis of its page was baked with (`record_row`)."""
  row = world % wp.max(packed.shape[0], 1)
  e = batched1d(env_intensity, world) if env_intensity.shape[0] > 0 else float(0.0)
  _write_weights(
    packed, row, group_of, group_is_unit, authored_power, e, authored_env[0], vol_scale, nbasis, sky_group, 0, weights
  )


@wp.func
def _group_power(
  # In:
  packed: wp.array2d[Light],
  row: int,
  group_of: wp.array1d[wp.int32],
  n: int,
  g: int,
) -> float:
  """Summed power (largest channel x intensity, active lights) of group g's lights in a row."""
  power = float(0.0)
  for li in range(n):
    if group_of[li] == g:
      light = packed[row, li]
      if light.active:
        c = light.color
        power += wp.max(wp.max(wp.max(c[0], c[1]), c[2]) * light.intensity, 0.0)
  return power


@wp.kernel
def reference_row(
  # In:
  gate: wp.array1d[int],
  packed: wp.array2d[Light],
  group_of: wp.array1d[wp.int32],
  group_is_unit: wp.array1d[wp.int32],
  world: int,
  sky_group: int,
  # Out:
  ref: wp.array2d[Light],
):
  """When the gate is set: world `world`'s packed lights as its own basis bakes them, into row 0 of
  `ref`: an aggregated group (`group_is_unit` 0) dark in that world is baked unit-white (a group
  lit in it keeps its lights' states: no dark sibling lit; no light from another world)."""
  if gate[0] == 0:
    return
  row = world % packed.shape[0]
  n = wp.min(wp.min(group_of.shape[0], packed.shape[1]), ref.shape[1])
  for li in range(n):
    ref[0, li] = packed[row, li]
  for g in range(sky_group):
    if group_is_unit[g] != 0 or _group_power(packed, row, group_of, n, g) > 1.0e-12:
      continue
    for li in range(n):
      if group_of[li] == g:
        light = ref[0, li]
        light.active = True
        light.color = wp.vec3(1.0, 1.0, 1.0)
        light.intensity = 1.0
        light.color_intensity = wp.vec3(1.0, 1.0, 1.0)
        light.range = 0.0
        light.inv_range_sq = 0.0
        if light.shape != wp.static(area_lights.SHAPE_NONE):
          light.radiance = light_pack.area_radiance(light.shape, light.radius, light.half, wp.vec3(1.0, 1.0, 1.0), 1.0)
        ref[0, li] = light


@wp.kernel
def record_row(
  # In:
  gate: wp.array1d[int],
  ref: wp.array2d[Light],
  group_of: wp.array1d[wp.int32],
  env_intensity: wp.array1d[float],
  world: int,
  sky_group: int,
  # Out:
  authored_power: wp.array1d[wp.vec3],
  authored_env: wp.array1d[float],
):
  """When the gate is set: the powers (colour x intensity of the active lights) of the light
  groups of `ref` (`reference_row`) and world `world`'s environment intensity, which its basis is
  baked with (a dark or absent sky: unit intensity, its weight then the intensity itself)."""
  if gate[0] == 0:
    return
  for k in range(authored_power.shape[0]):
    authored_power[k] = wp.vec3(0.0)
  n = wp.min(group_of.shape[0], ref.shape[1])
  for li in range(n):
    g = group_of[li]
    if g >= 0 and g < sky_group:
      light = ref[0, li]
      if light.active:
        authored_power[g] = authored_power[g] + light.color * light.intensity
  e = batched1d(env_intensity, world) if env_intensity.shape[0] > 0 else float(0.0)
  authored_env[0] = wp.where(e > 1.0e-30, e, 1.0)


@final
class BasisVolume:
  """Full-resolution additive light-group basis GI attached to a `ProbeVolume` (`gi.basis=True`).

  Stores `nbasis <= MAX_BASIS_GROUPS` basis ambient-cube slabs in one `CubeTexture` sharing
  `vol.cube.walls` plus per-world `(nworld, nbasis)` RGB weights (`~48 KB` at 512 worlds).

  The basis of a fixed world's page (`world`: `ProbeVolume.pages`, `nworld` 1) bakes that world
  alone (`bake_row`): its camera 0, materials, lights and environment, the reference lights and
  authored powers and sky of its own row (`reference_row`, `record_row`), on the device at every
  bake of the page; its weights are that world's (`update_weights`).
  """

  def __init__(
    self,
    vol: ProbeVolume,
    nworld: int,
    nlight: int,
    power: np.ndarray[[int], np.dtype[np.float32]],
    dynamic: tuple[int, ...] = (),
    *,
    world: int | None = None,
  ) -> None:
    """Allocates basis cube slabs sharing `vol.cube.walls` and per-world RGB weights (`world`:
    the basis of that world's page, see the class doc)."""
    self.device = vol.device
    self.nworld = nworld
    self.world = world
    self.vol_scale = float(vol.struct.scale)
    group_of, nbasis, is_unit = assign_basis_groups(nlight, power, dynamic)
    self.nbasis = nbasis
    self.sky_group = nbasis - 2
    self.emissive_group = nbasis - 1
    self._group_of_host = group_of.copy()
    self._is_unit_host = is_unit.copy()
    self.group_of = wp.array(group_of if len(group_of) else np.full(1, -1, np.int32), dtype=wp.int32, device=self.device)
    self.group_is_unit = wp.array(is_unit, dtype=wp.int32, device=self.device)
    self.authored_power = wp.zeros(nbasis, dtype=wp.vec3, device=self.device)
    self.authored_env = 1.0
    # The unit sky the trace reads when the authored one was dark (`bake`; None: the frame's).
    self._unit_env: wp.array[float, [int]] | None = None
    # The bake's arrays (`BasisWork`), kept for `rebake` (`bake(keep=True)`), and the view over
    # them its resamples read.
    self._work: BasisWork | None = None
    self._bvol: Volume | None = None
    # A page's basis: its reference lights (one row) and authored sky, written at its bakes.
    self.reference: wp.array[Light, [int, int]] | None = None
    self.authored_row = wp.ones(1, dtype=float, device=self.device)
    self.weights: wp.array[wp.vec3, [int, int]] = wp.ones((max(nworld, 1), nbasis), dtype=wp.vec3, device=self.device)
    # Allocate basis CubeTexture matching `vol.cube` counts exactly and sharing `vol.cube.walls`
    # without allocating duplicate walls or AO textures.
    lo_v = vol.box[0].tolist()
    step_v = vol.spacing.tolist()
    lo = (float(lo_v[0]), float(lo_v[1]), float(lo_v[2]))
    step = (float(step_v[0]), float(step_v[1]), float(step_v[2]))
    self.cube = CubeTexture(
      lo,
      step,
      vol.counts,
      FACES * nbasis,
      self.device,
      passes=vol.cube.passes,
      shared_walls=vol.cube.struct,
    )

  @property
  def nbytes(self) -> int:
    """Device memory of the basis cube slabs and per-world weight table (and a page's reference
    lights)."""
    reference = int(self.reference.capacity) if self.reference is not None else 0
    return self.cube.nbytes + int(self.weights.capacity) + reference

  def _prepare_reference_lights(self, lit: Lights, all_lights: wp.array[Light, [int, int]] | None) -> None:
    """Ensures an aggregated group (`group_is_unit[g] == 0`, i.e., `nlight > 7`) that is completely
    dark in world 0 gets a reference pose from a world where the group is lit (or unit-white only
    if dark across every world), WITHOUT activating dark sibling lights in an already-lit group
    (preventing cross-light leakage between lights in the aggregated bucket)."""
    has_agg = any(int(self._is_unit_host[g]) == 0 for g in range(self.sky_group))
    if not has_agg or lit.nlight <= 0:
      return
    src_arr = lit.lights if all_lights is None else all_lights
    packed_all = host_copy(src_arr)
    n = min(lit.nlight, len(self._group_of_host), packed_all.shape[1])
    if n <= 0:
      return
    ref = packed_all[:1].copy()
    col_all = np.asarray(record_field(packed_all[:, :n], "color"), np.float32).reshape(packed_all.shape[0], n, 3)
    int_all = np.asarray(record_field(packed_all[:, :n], "intensity"), np.float32).reshape(packed_all.shape[0], n)
    act_all = np.asarray(record_field(packed_all[:, :n], "active"), bool).reshape(packed_all.shape[0], n)
    pwr_all = np.where(act_all, np.maximum(np.max(col_all, axis=2) * int_all, 0.0), 0.0)
    modified = False
    for g in range(self.sky_group):
      if int(self._is_unit_host[g]) != 0:
        continue
      members = [li for li in range(n) if int(self._group_of_host[li]) == g]
      if not members:
        continue
      group_pwr = pwr_all[:, members].sum(axis=1)
      if float(group_pwr[0]) > 1.0e-12:
        # World 0 is already lit: keep exact world-0 active states (no dark-light leak).
        continue
      best_w = int(np.asarray(np.argmax(group_pwr)).tolist())
      if float(group_pwr[best_w]) > 1.0e-12:
        for li in members:
          ref[0, li] = packed_all[best_w, li]
      else:
        for li in members:
          record_field(ref, "active")[0, li] = True
          record_field(ref, "color")[0, li] = (1.0, 1.0, 1.0)
          record_field(ref, "intensity")[0, li] = 1.0
          record_field(ref, "color_intensity")[0, li] = (1.0, 1.0, 1.0)
          record_field(ref, "range")[0, li] = 0.0
          record_field(ref, "inv_range_sq")[0, li] = 0.0
          shape = int(record_field(ref, "shape")[0, li])
          if shape != area_lights.SHAPE_NONE:
            radius = float(record_field(ref, "radius")[0, li])
            half_v = record_field(ref, "half")[0, li]
            record_field(ref, "radiance")[0, li] = _unit_area_radiance_host(
              shape, radius, (float(half_v[0]), float(half_v[1]))
            )
      modified = True
    if modified:
      lit.lights = wp.array(ref, dtype=Light, device=self.device)

  def bake(
    self,
    vol: ProbeVolume,
    inputs: ProbeInputs,
    updates: int,
    *,
    env_intensity: wp.array[float, [int]],
    trace_fn: Callable[[BasisTraceLaunch, ProbeInputs, Lights], None],
    all_lights: wp.array[Light, [int, int]] | None = None,
    bounce_fn: Callable[[BasisTraceLaunch, ProbeInputs, Cube, float, wp.array3d[wp.vec3]], None] | None = None,
    keep: bool = False,
  ) -> None:
    """Bakes all `nbasis` basis cubes in 1 shared geometry trace + `updates - 1` 0-ray bounces,
    and attaches the result to `vol.struct.extras`. With `bounce_fn` (`GiRays.retraces_bounces`)
    a bounce traces the rays again: each group's light is its traced one plus the bounce
    `bounce_fn` adds over the cubes then baked. `keep`: the bake's arrays and the cube's staging
    texels stay for `rebake`."""
    # Ensure directions and lobe lists are prepared.
    vol.directions(vol.always)
    # Record authored power for any aggregated groups and authored env intensity.
    lit = inputs.lights()
    self._prepare_reference_lights(lit, all_lights)
    self._record_authored(lit, env_intensity)
    self._unit_env = None
    if self.authored_env <= 1.0e-30:
      # Sky was dark at bake time: bake the sky basis slab at unit env_intensity = 1.0
      # so turning the sky on in other worlds or via DR scales accurately from it.
      self.authored_env = 1.0
      self._unit_env = wp.ones(max(inputs.env.env_intensity.shape[0], 1), dtype=float, device=self.device)
    self._work = BasisWork(self.nbasis, vol, bounces=bounce_fn is not None)
    self._bvol = self._work.view(vol.struct, self.cube.struct)
    self._run(vol, vol.page(), inputs, lit, updates, vol.always, trace_fn, bounce_fn)
    if not keep:
      # Release staging arrays: keep only the GPU 3D texture + weights!
      self._work = None
      self.cube.release()
    # Attach to `vol`'s `GiExtras` 1-element device array.
    vol.attach_basis(self)

  def rebake(
    self,
    vol: ProbeVolume,
    inputs: ProbeInputs,
    updates: int,
    *,
    gate: wp.array[int, [1]],
    trace_fn: Callable[[BasisTraceLaunch, ProbeInputs, Lights], None],
    bounce_fn: Callable[[BasisTraceLaunch, ProbeInputs, Cube, float, wp.array3d[wp.vec3]], None] | None = None,
  ) -> None:
    """`bake` again over the arrays it kept (`keep`), the authored powers and sky kept, when
    `gate`'s flag is set: every launch tests it, the texture uploads copy what they hold (the
    unchanged maps and staging texels otherwise). No allocation, no host read. Runs after `vol`'s
    own gated bake, along the directions of its count then (as `bake`)."""
    vol.directions(gate)
    self._run(vol, vol.page(), inputs, inputs.lights(), updates, gate, trace_fn, bounce_fn)

  def prepare_row(self, page: Page, work: BasisWork) -> None:
    """A page's basis (`world`): the scratch it bakes over (`work`, shared by the pages' bases),
    its view of `page`, and its reference lights' row; allocated once, outside any capture."""
    self._work = work
    self._bvol = work.view(page.struct, self.cube.struct)
    if self.reference is None:
      self.reference = wp.zeros((1, max(int(self.group_of.shape[0]), 1)), dtype=Light, device=self.device)

  def bake_row(
    self,
    vol: ProbeVolume,
    page: Page,
    inputs: ProbeInputs,
    updates: int,
    *,
    trace_fn: Callable[[BasisTraceLaunch, ProbeInputs, Lights], None],
    bounce_fn: Callable[[BasisTraceLaunch, ProbeInputs, Cube, float, wp.array3d[wp.vec3]], None] | None = None,
  ) -> None:
    """When `page`'s gate is set: the basis of world `world`'s page baked as `bake` bakes that
    world's alone, after the page's own bake (along the directions of its count then): the
    reference lights and the authored powers and sky of the world's row now (`reference_row`,
    `record_row`), its hits shaded in that world. Device launches only (`prepare_row` first)."""
    work, reference, world = self._work, self.reference, self.world
    assert work is not None and reference is not None and world is not None, "a page's basis is prepared first"
    gate = page.gate if page.gate is not None else vol.always
    lit = inputs.lights()
    dev = self.device
    wp.launch(
      reference_row,
      dim=1,
      inputs=[gate, lit.lights, self.group_of, self.group_is_unit, world, self.sky_group],
      outputs=[reference],
      device=dev,
    )
    wp.launch(
      record_row,
      dim=1,
      inputs=[gate, reference, self.group_of, inputs.env.env_intensity, world, self.sky_group],
      outputs=[self.authored_power, self.authored_row],
      device=dev,
    )
    lit.lights = reference
    row_inputs = inputs._replace(env=_copy_struct(inputs.env, env_intensity=self.authored_row))
    vol.directions(gate, page=page)
    self._run(vol, page, row_inputs, lit, updates, gate, trace_fn, bounce_fn, trace_inputs=row_inputs)

  def _run(  # noqa: PLR0913  # the bake's inputs, gate and ray functions
    self,
    vol: ProbeVolume,
    page: Page,
    inputs: ProbeInputs,
    lit: Lights,
    updates: int,
    gate: wp.array[int, [1]],
    trace_fn: Callable[[BasisTraceLaunch, ProbeInputs, Lights], None],
    bounce_fn: Callable[[BasisTraceLaunch, ProbeInputs, Cube, float, wp.array3d[wp.vec3]], None] | None,
    *,
    trace_inputs: ProbeInputs | None = None,
  ) -> None:
    """The bake's trace, bounces and cube resamples over `self._work`, gated by `gate`, of the
    maps of `page` (its counter seeds the blends; `trace_inputs`: what the rays read, else
    `inputs` with the unit sky of a dark authored one)."""
    work, bvol = self._work, self._bvol
    assert work is not None and bvol is not None, "a basis rebake needs a kept bake"
    dev = self.device
    nprobe = vol.nprobe
    nray = vol.rays
    nbasis = self.nbasis
    if trace_inputs is None:
      trace_inputs = inputs
      if self._unit_env is not None:
        trace_inputs = inputs._replace(env=_copy_struct(inputs.env, env_intensity=self._unit_env))
    # Single shared geometry trace across all basis groups.
    q = BasisTraceLaunch()
    q.dirs = vol.dirs
    q.group_of = self.group_of
    q.group_is_unit = self.group_is_unit
    q.nbasis = nbasis
    q.sky_group = self.sky_group
    q.nray = nray
    q.spread = math.sqrt(4.0 * math.pi / nray)
    q.first = 0
    q.nprobe = nprobe
    q.world = 0 if self.world is None else self.world
    q.gate = gate
    q.basis_fixed = work.basis_fixed
    q.ray_dist = work.ray_dist
    q.ray_sky = work.ray_sky
    q.hits = work.hits
    trace_fn(q, trace_inputs, lit)
    nirr = IRR_TEXELS * IRR_TEXELS
    rep_all = work.rep_all
    runs = (gate, rep_all, nbasis)

    def _scale_for(k_basis: int) -> float:
      # Unit-white slabs keep scale=1.0 so high EV100 exposures never underflow float16.
      return 1.0 if int(self._is_unit_host[k_basis]) != 0 else float(page.struct.scale)

    def blend_and_filter(k_basis: int) -> None:
      bvol.scale = _scale_for(k_basis)
      wp.launch(
        gi_kernels.blend_irradiance,
        dim=(1, nprobe, nirr),
        inputs=[
          bvol,
          work.ray_radiance,
          work.ray_sky,
          vol.irradiance_lobes,
          work.no_portals,
          vol.dirs,
          page.updates,
          gate,
          rep_all,
          nbasis,
          nray,
          k_basis,
          0,
          0.0,
        ],
        outputs=[work.basis_irrad],
        device=dev,
      )
      wp.copy(work.unfiltered, work.basis_irrad)
      wp.launch(
        gi_kernels.filter_irradiance,
        dim=(1, nprobe, nirr),
        inputs=[bvol, work.unfiltered, gate, rep_all, nbasis, k_basis],
        outputs=[work.basis_irrad],
        device=dev,
      )

    def resample_all() -> None:
      work.basis_atlas.refresh(work.basis_irrad)
      c = self.cube.struct.counts
      staging = self.cube.staging()

      def run_rows(a: int, b: int) -> None:
        wp.launch(
          _resample_basis_cube,
          dim=(nbasis, b - a, c[0]),
          inputs=[bvol, self.cube.struct, vol.cube.ao, gate, nbasis, a],
          outputs=[staging],
          device=dev,
        )

      launch_bands(wp.get_module(__name__), device=dev, n=c[2] * c[1], launch=run_rows, min_band=_CUBE_ROW_BAND)
      self.cube.finish(runs)

    # First bounce (direct only).
    for k_basis in range(nbasis):
      wp.launch(
        _copy_basis_fixed,
        dim=(nprobe, nray),
        inputs=[work.basis_fixed, work.ray_dist, k_basis],
        outputs=[work.ray_radiance],
        device=dev,
      )
      blend_and_filter(k_basis)
    resample_all()

    # Subsequent bounces (0 extra RT rays, or one trace of all groups with `bounce_fn`).
    indirect = work.indirect if bounce_fn is not None else None
    for _ in range(max(updates - 1, 0)):
      if bounce_fn is not None and indirect is not None:
        indirect.zero_()
        bounce_fn(q, trace_inputs, self.cube.struct, float(page.struct.scale), indirect)
      for k_basis in range(nbasis):
        bvol.scale = _scale_for(k_basis)
        if indirect is not None:
          wp.launch(
            _add_basis_indirect,
            dim=(nprobe, nray),
            inputs=[work.basis_fixed, indirect, work.ray_dist, k_basis],
            outputs=[work.ray_radiance],
            device=dev,
          )
        else:
          wp.launch(
            bounce_basis_hits,
            dim=(nprobe, nray),
            inputs=[bvol, self.cube.struct, vol.dirs, work.hits, work.basis_fixed, work.ray_dist, k_basis],
            outputs=[work.ray_radiance],
            device=dev,
          )
        blend_and_filter(k_basis)
      resample_all()

  def _record_authored(self, lit: Lights, env_intensity: wp.array[float, [int]]) -> None:
    """Records world-0 authored group powers (for aggregated groups) and authored env intensity."""
    # Evaluate on device with a quick 1-world launch into a scratch (1, nbasis) buffer.
    if env_intensity.size > 0:
      self.authored_env = float(host_copy(env_intensity[:1])[0])
    else:
      self.authored_env = 1.0
    if lit.nlight <= 0:
      return
    scratch = wp.zeros((1, self.nbasis), dtype=wp.vec3, device=self.device)
    ones_unit = wp.ones(self.nbasis, dtype=wp.int32, device=self.device)
    wp.launch(
      update_basis_weights,
      dim=1,
      inputs=[
        lit.lights,
        self.group_of,
        ones_unit,
        self.authored_power,
        env_intensity,
        self.authored_env,
        1.0,
        self.nbasis,
        self.sky_group,
      ],
      outputs=[scratch],
      device=self.device,
    )
    wp.copy(self.authored_power, scratch[0])

  def update_weights(self, packed: wp.array[Light, [int, int]], env_intensity: wp.array[float, [int]]) -> None:
    """Updates per-world basis weights on device (0 relight rays, graph-capturable); a page's
    basis: its world's, against what its last bake recorded (`record_row`)."""
    if self.world is not None:
      wp.launch(
        update_row_weights,
        dim=1,
        inputs=[
          packed,
          self.group_of,
          self.group_is_unit,
          self.authored_power,
          env_intensity,
          self.authored_row,
          self.vol_scale,
          self.nbasis,
          self.sky_group,
          self.world,
        ],
        outputs=[self.weights],
        device=self.device,
      )
      return
    wp.launch(
      update_basis_weights,
      dim=max(self.nworld, 1),
      inputs=[
        packed,
        self.group_of,
        self.group_is_unit,
        self.authored_power,
        env_intensity,
        self.authored_env,
        self.vol_scale,
        self.nbasis,
        self.sky_group,
      ],
      outputs=[self.weights],
      device=self.device,
    )
