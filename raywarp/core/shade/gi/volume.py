"""Host side of the GI feature: the probe volume (`ProbeVolume`), the grid of light probes whose
maps give indirect light to the shading, placed over the scene and updated on the device (its bake
/ update policy is `schedule.Schedule`).

`ProbeVolume` owns the maps (one set of irradiance maps per group of worlds, `groups.Groups`;
the placement and the distance maps are shared), the ray buffers and the update state, all
persistent: an update allocates nothing and reads nothing back. The ray rotation of update k is
entry k of a table drawn once from a seeded generator (`ROTATIONS` entries, then it repeats),
indexed on the device by the update counter, so a CUDA graph's replays keep rotating the rays.
Its probe launches run in bands over the CPU's cores (`device.launch_bands`).

Placement (`place`, static geometry only, once): relocation and classification of the probes,
the ambient cube's walls (`kernels.walls_kernel`) and contact occlusion (`kernels.ao_kernel`),
and the static bake (`bake_static`):
STATIC_RAYS geometry-only rays per probe give the distance moments (then frozen: the updates
trace the same static geometry). The updates' own rays (gi.rays) only carry radiance.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol, final

import numpy as np
import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi import rays as trace
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.platform.device import host_copy, launch_bands
from raywarp.core.shade.gi import cube as cube_lib
from raywarp.core.shade.gi import kernels
from raywarp.core.shade.gi.atlas import Atlas
from raywarp.core.shade.gi.atlas import layout as atlas_layout
from raywarp.core.shade.gi.cube import FACES, MAX_TEXELS, SUBDIV, CubeTexture
from raywarp.core.shade.gi.groups import Groups
from raywarp.core.shade.gi.probes import DIST_TEXELS, IRR_TEXELS, GiExtras, Volume, attach, no_relight
from raywarp.core.shade.lights import portals as portals_lib
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials.material import MaterialTables
from raywarp.settings import GI

if TYPE_CHECKING:
  from shape_extensions import IntVar

  from raywarp._base.dims import AnyDeviceArray, AnyHostArray, Floats
  from raywarp.core.kernels.abi.structs import EnvironmentArrays
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.shade.gi.basis import BasisVolume
  from raywarp.core.shade.gi.relight import Relight, RelightTracer

# Relocation iterations before the classification pass.
RELOCATE_ITERATIONS: Final = 4
# Geometry-only rays per probe of the static bake (distance moments): about ten
# rays in each distance texel's power-50 lobe (~0.12 sr of 4 pi: N / 105 rays), where the
# updates' gi.rays left < 1 and the Chebyshev test became a random step.
STATIC_RAYS: Final = 1024
# Default bounds: minimum absolute cutoff [m] and scale-relative outlier ratio for unbounded
# backdrops (skyboxes, infinite terrain). Normal metre-scale scenes keep `UNBOUNDED_EXTENT_M`,
# while km-scale scenes (where legitimate walls are 10-50 km) only drop instances exceeding
# `_UNBOUNDED_EXTENT_RATIO` times the lower-median scene instance extent.
UNBOUNDED_EXTENT_M: Final = 1.0e4
_UNBOUNDED_EXTENT_RATIO: Final = 100.0
# Ray rotations drawn per volume (update k uses entry k % ROTATIONS).
ROTATIONS: Final = 256
# Fewest probes per CPU band of a launch (`device.launch_bands`).
PROBE_BAND: Final = 64
# Fewest ambient-cube texel rows per CPU band of the cube's resample (`ProbeVolume.refresh`).
CUBE_ROW_BAND: Final = 8
# Most ray results held at once (20 B each: 80 MB); the groups of an update are traced in chunks.
RAY_BUDGET: Final = 1 << 22
# Survey points per axis of the free-path survey (`free_path`), and the fewest enclosed ones that
# give the scene an interior scale.
SURVEY_CELLS: Final = 8
MIN_ENCLOSED: Final = 8
# Probe spacings per median instance diagonal at most, in an open scene (`target_spacing`).
OPEN_CELLS: Final = 2.0
# Probe spacings per free distance of the derived spacing (`target_spacing`): 0.5 m in the
# furnished room the fixed 0.5 m spacing was validated on (the diag corner room, 4 x 3 x 2.5 m
# with a table: free distance 0.81 m).
FREE_PATH_CELLS: Final = 1.6
# Smallest extent of the probe box per axis, relative to its largest (a flat scene still gets one
# layer of probes).
_MIN_EXTENT: Final = 1.0e-6
# Growth of the probe spacing per step until the grid fits gi.max_probes.
_SPACING_GROWTH: Final = 1.1
# Contact occlusion reach [cube texels] (`kernels.ao_kernel`): geometry within one texel of a
# texel face shades it (contacts, corners). Two texels over-darkened shelf edges and corners
# (the gi_stress shelves case against its Mitsuba reference at 512 px: blotch 0.48 -> 1.25); one
# keeps the contacts and corners.
CONTACT_AO_TEXELS: Final = 1.0
# Dilation passes of the cube (outside, then inside solids: `cube.Stage`): the crevice under a
# curved object resting on a floor holds no probe in sight for up to about a probe spacing
# (cube.SUBDIV texels) per side.
CONTACT_PASSES: Final = 2 * SUBDIV
# Distance maps clamp hit distances to this many probe-cell diagonals (`Volume.max_distance`).
_MAX_DISTANCE_CELLS: Final = 1.5

# A host point (box corner); a (1,) device gate flag.
type Point = Floats[[3]]
type Gate = wp.array[int, [1]]


# probe_rays(launch, n, lit, env): `n` units of a probe-ray launch on the backend's hardware
# (`GiRays.probe` over the inputs' frame), lit by `lit` in environment `env`.
type ProbeRays = Callable[[kernels.ProbeLaunch, int, Lights, EnvironmentArrays], None]


class PlacementRays(Protocol):
  """The placement's geometry-only rays on a backend's hardware (`GiRays.placement`): `n` units of
  a launch of the software kernels' bodies (`kernels.make_static_ray`, `make_survey_ray`,
  `make_walls_texel`, `make_ao_texel`) over its traversal."""

  def static(self, launch: kernels.StaticLaunch, n: int) -> None:
    """`n` (ray, probe) units of the static bake."""
    ...

  def survey(self, launch: kernels.SurveyLaunch, n: int) -> None:
    """`n` (ray, point) units of a survey."""
    ...

  def walls(self, launch: kernels.WallsLaunch, n: int) -> None:
    """`n` texels of the walls (x fastest)."""
    ...

  def ao(self, launch: kernels.AoLaunch, n: int) -> None:
    """`n` listed texels of the contact occlusion."""
    ...


class GiRays(Protocol):
  """The GI's rays on a backend's hardware (`TraceBackend.gi_tracer`: OptiX's
  `launch.OptixGiRays`), with the probe geometry's colors (`colors`: the moving instances
  hidden; the deformables are never traced, as in the software bake): the probe rays
  (`kernels.make_probe_ray`) with the materials of frame `source`, and the placement's rays."""

  def probe(
    self,
    launch: kernels.ProbeLaunch,
    n: int,
    *,
    source: Frame,
    colors: wp.array[wp.vec4, [int, int]],
    lit: Lights,
    env: EnvironmentArrays,
  ) -> None:
    """`n` (group, ray, probe) units of a probe-ray launch."""
    ...

  def placement(self, colors: wp.array[wp.vec4, [int, int]]) -> PlacementRays:
    """The placement's rays over geometry of these colors."""
    ...

  @property
  def has_relight(self) -> bool:
    """Whether this hardware GI tracer also traces per-world relight rays (`relight_tracer`)."""
    ...

  @property
  def retraces_bounces(self) -> bool:
    """Whether a bake's later bounces trace their rays again instead of lighting the first
    update's hits (`kernels.RayHits`): a ray can reach several live node-graph leaves, whose
    normals one hit does not keep."""
    ...

  def relight_tracer(
    self,
    *,
    source: Frame,
    colors: wp.array[wp.vec4, [int, int]],
  ) -> RelightTracer | None:
    """Hardware `RelightTracer` for `source` with probe geometry `colors`, or None."""
    ...


class ProbeInputs(NamedTuple):
  """The frame for the probe rays (each group reads its representative world's rows).

  `lights()` / `environment()` return a new light / environment struct of the frame each call
  (callers may modify them). `worlds`: a relit volume's (`relight.Relight`) frame of the worlds
  themselves, whose tints it computes (these inputs are then the authored ones the shared maps
  are baked with); None: these. `rays`: the probe rays on the backend's hardware (None: the
  software kernel). `relit`: a relit volume's inputs as its relight kernel reads them (its own
  build's material carrier and word, `baked._relit_inputs`); None: not relit. `relight_tracer`:
  optional hardware `RelightTracer` bypassing the software relight kernel. `retrace`: a bake's
  later bounces trace the rays again (`GiRays.retraces_bounces`).
  """

  geo: trace.SoftwareGeometry
  mats: MaterialTables
  env: EnvironmentArrays
  lights: Callable[[], Lights]
  environment: Callable[[], EnvironmentArrays]
  worlds: ProbeInputs | None = None
  rays: ProbeRays | None = None
  relit: ProbeInputs | None = None
  relight_tracer: RelightTracer | None = None
  retrace: bool = False


def random_rotations(count: int) -> np.ndarray[[int, 3, 3], np.dtype[np.float32]]:
  """(count, 3, 3) float32 low-discrepancy SO(3) rotations (Alexa 2022 Super-Fibonacci spiral on
  S^3, ordered by van der Corput radical inverse so every short window of consecutive updates
  covers SO(3) uniformly without random clumping)."""
  phi = math.sqrt(2.0)
  psi = 1.533751168755204288118041
  out = np.empty((count, 3, 3), np.float32)
  # Radical-inverse permutation for power-of-two counts (e.g. ROTATIONS=256),
  # golden stride otherwise.
  is_pow2 = count > 0 and (count & (count - 1)) == 0
  bits = count.bit_length() - 1
  for k in range(count):
    if is_pow2 and bits > 0:
      idx = int(f"{k:0{bits}b}"[::-1], 2)
    else:
      idx = (k * 97) % count
    s = idx + 0.5
    t = s / float(count)
    d = 2.0 * math.pi * s
    r = math.sqrt(t)
    rr = math.sqrt(max(0.0, 1.0 - t))
    alpha = d / phi
    beta = d / psi
    w = r * math.sin(alpha)
    x = r * math.cos(alpha)
    y = rr * math.sin(beta)
    z = rr * math.cos(beta)
    out[k] = np.array(
      [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
      ],
      dtype=np.float32,
    )
  return out


def scene_bounds[N: IntVar](
  lower: np.ndarray[[N, 3], np.dtype[np.float32]],
  upper: np.ndarray[[N, 3], np.dtype[np.float32]],
  types: np.ndarray[[N], np.dtype[np.int32]],
  *,
  spacing: float,
  max_probes: int,
) -> tuple[Point, Point]:
  """Default probe box: the bounds of world 0's instances, or of their largest cluster when
  those need more than `max_probes` probes at `spacing`.

  Planes and unbounded instances (larger than UNBOUNDED_EXTENT_M: skyboxes, terrain) are
  ignored. Instances whose boxes are more than two spacings apart along an axis (they share no
  probe cell) belong to different clusters (`_cluster`): far-away scenery (surrounding
  buildings hundreds of metres out) would otherwise stretch the grid over empty space; every
  instance of the kept cluster is inside (a percentile trim left perimeter walls outside the box,
  where their lookups read texels computed elsewhere). Points outside the box read its boundary
  texels.
  """
  lo_all, hi_all = _bounded(lower, upper, types)
  if not len(lo_all):
    return np.full(3, -1.0), np.full(3, 1.0)
  lo, hi = lo_all.min(0), hi_all.max(0)
  if np.prod(np.maximum(np.ceil((hi - lo) / spacing), 1.0)) > max_probes:
    main = _cluster(lo_all, hi_all, 2.0 * spacing)
    lo, hi = lo_all[main].min(0), hi_all[main].max(0)
  return lo, np.maximum(hi, lo + _MIN_EXTENT * float(np.max(hi - lo)))


def cluster_bounds[N: IntVar](
  lower: np.ndarray[[N, 3], np.dtype[np.float32]],
  upper: np.ndarray[[N, 3], np.dtype[np.float32]],
  types: np.ndarray[[N], np.dtype[np.int32]],
  *,
  gap: float,
) -> tuple[Point, Point]:
  """The bounds of the main cluster (`_cluster`, boxes `gap` apart) of the instances
  `scene_bounds` keeps."""
  lo_all, hi_all = _bounded(lower, upper, types)
  if not len(lo_all):
    return np.full(3, -1.0), np.full(3, 1.0)
  main = _cluster(lo_all, hi_all, gap)
  lo, hi = lo_all[main].min(0), hi_all[main].max(0)
  return lo, np.maximum(hi, lo + _MIN_EXTENT * float(np.max(hi - lo)))


def _bounded[N: IntVar](
  lower: np.ndarray[[N, 3], np.dtype[np.float32]],
  upper: np.ndarray[[N, 3], np.dtype[np.float32]],
  types: np.ndarray[[N], np.dtype[np.int32]],
) -> tuple[np.ndarray[[int, 3], np.dtype[np.float32]], np.ndarray[[int, 3], np.dtype[np.float32]]]:
  """(lower, upper) of the instances that bound the probes: planes, ground planes authored as
  meshes (`_ground_meshes`) and unbounded backdrops (exceeding both `UNBOUNDED_EXTENT_M` and
  `_UNBOUNDED_EXTENT_RATIO` times the lower-median non-plane instance extent) left out, unless
  nothing else is left."""
  finite = np.all(np.isfinite(lower), axis=1) & np.all(np.isfinite(upper), axis=1)
  non_plane = finite & (types != int(ShapeType.PLANE))
  cand = non_plane & ~_ground_meshes(lower, upper, non_plane)
  cutoff = UNBOUNDED_EXTENT_M
  if np.any(cand):
    ext = np.max(upper[cand] - lower[cand], axis=1)
    pos_ext = ext[ext > 0.0]
    if len(pos_ext):
      ref_ext = float(np.sort(pos_ext)[(len(pos_ext) - 1) // 2])
      cutoff = max(UNBOUNDED_EXTENT_M, _UNBOUNDED_EXTENT_RATIO * ref_ext)
  ok = finite & np.all(upper - lower < cutoff, axis=1)
  keep = ok & (types != int(ShapeType.PLANE))
  keep &= ~_ground_meshes(lower, upper, keep)
  if not np.any(keep):
    keep = ok
  return lower[keep], upper[keep]


def _ground_meshes[N: IntVar](
  lower: np.ndarray[[N, 3], np.dtype[np.float32]],
  upper: np.ndarray[[N, 3], np.dtype[np.float32]],
  keep: np.ndarray[[N], np.dtype[np.bool_]],
) -> np.ndarray[[N], np.dtype[np.bool_]]:
  """(N,) the kept instances that are planes in all but name: flat (no thickness) and reaching
  past the bounds of every other kept instance (a 222 m floor quad under a classroom, a ground
  quad under a robot); the walls and floors of a room lie within the bounds of the others."""
  ext = upper - lower
  flat = keep & (ext.min(1) <= _MIN_EXTENT * ext.max(1))
  if not np.any(flat) or keep.sum() < 2:
    return np.zeros(len(lower), bool)
  # The others' bounds per instance: the kept extremes, or the second ones for the instance that
  # holds an extreme.
  lo_k = np.where(keep[:, None], lower, np.inf)
  hi_k = np.where(keep[:, None], upper, -np.inf)
  lo_sorted, hi_sorted = np.sort(lo_k, axis=0), np.sort(hi_k, axis=0)
  lo_other = np.where(lo_k == lo_sorted[0], lo_sorted[1], lo_sorted[0])
  hi_other = np.where(hi_k == hi_sorted[-1], hi_sorted[-2], hi_sorted[-1])
  beyond = np.any((lower < lo_other) | (upper > hi_other), axis=1)
  return flat & beyond


def _cluster[N: IntVar](
  lower: np.ndarray[[N, 3], np.dtype[np.float32]], upper: np.ndarray[[N, 3], np.dtype[np.float32]], gap: float
) -> np.ndarray[[N], np.dtype[np.bool_]]:
  """(N,) the boxes of the cluster with the most boxes: per axis, the sorted intervals split
  where one starts more than `gap` past the end of all before it, the largest part kept, until
  no axis splits it."""
  keep = np.ones(len(lower), bool)
  changed = True
  while changed:
    changed = False
    for a in range(3):
      idx = np.flatnonzero(keep)
      order = idx[np.argsort(lower[idx, a], kind="stable")]
      ends = np.maximum.accumulate(upper[order, a])
      cuts = np.flatnonzero(lower[order[1:], a] > ends[:-1] + gap) + 1
      if len(cuts):
        part = max(np.split(order, cuts.tolist()), key=len)
        keep[:] = False
        keep[part] = True
        changed = True
  return keep


def free_path[NInstance: IntVar](
  see_through: wp.array[wp.int32, [NInstance]],
  lo: Point,
  hi: Point,
  *,
  device: wp.Device,
  rays: PlacementRays,
) -> float | None:
  """The scene's free distance [m] via Wavefront `PlacementRays`: over the enclosed points of
  SURVEY_CELLS^3 cell centres of [lo, hi], the median of each point's harmonic mean distance to
  the static geometry along `kernels.RELOCATE_RAYS` fixed directions; None with fewer than
  MIN_ENCLOSED enclosed points (an open scene: no interior scale)."""
  n = SURVEY_CELLS
  step = (np.asarray(hi, np.float64) - np.asarray(lo, np.float64)) / n
  k, j, i = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
  centres = np.asarray(lo, np.float64) + (np.stack([i, j, k], -1).reshape(-1, 3) + 0.5) * step
  shape = (n**3, kernels.RELOCATE_RAYS)
  q = kernels.SurveyLaunch()
  q.see_through, q.first, q.npoint = see_through, 0, n**3
  q.origins = wp.array(centres.astype(np.float32), dtype=wp.vec3, device=device)
  q.moving = wp.ones(n**3, dtype=wp.int32, device=device)
  q.kinds = kinds = wp.empty(shape, dtype=wp.int32, device=device)
  q.dists = dists = wp.empty(shape, dtype=float, device=device)
  rays.survey(q, kernels.RELOCATE_RAYS * n**3)
  kind_raw, dist = host_copy(kinds), host_copy(dists)
  kind = kind_raw & 3
  front = (kind == kernels.SURVEY_FRONT) | (kind == kernels.SURVEY_TWOSIDED_BACK)
  fronts = front.sum(1)
  # Enclosed: front faces in at least ENCLOSED_FRACTION of the directions and not inside geometry
  # (back faces above BACKFACE_FRACTION): a room's interior, not the open air around the scenery.
  enclosed = ((kind == kernels.SURVEY_BACK).sum(1) <= kernels.BACKFACE_FRACTION * kernels.RELOCATE_RAYS) & (
    fronts >= kernels.ENCLOSED_FRACTION * kernels.RELOCATE_RAYS
  )
  if int(enclosed.sum()) < MIN_ENCLOSED:
    return None
  inverse = np.where(front, 1.0 / np.maximum(dist, 1.0e-30), 0.0).sum(1)[enclosed] / fronts[enclosed]
  return float(np.median(1.0 / inverse))


def target_spacing(free: float | None, lo: Point, hi: Point, *, max_probes: int, diagonal: float) -> float:
  """The derived probe spacing [m] of a scene of free distance `free` (`free_path`) in [lo, hi]:
  free / FREE_PATH_CELLS. An open scene (None: no interior scale) gets the spacing that fills
  `max_probes` over the box, but no finer than its median instance `diagonal` / OPEN_CELLS (a
  robot over a ground plane: a few probes per object, not the whole budget around it)."""
  if free is None:
    volume = float(np.prod(np.maximum(np.asarray(hi) - np.asarray(lo), 1.0e-30)))
    return max((volume / max_probes) ** (1.0 / 3.0), diagonal / OPEN_CELLS)
  return free / FREE_PATH_CELLS


def grid_counts(extent: Point, *, spacing: float, max_probes: int) -> tuple[tuple[int, int, int], Point]:
  """(probes per axis, probe spacing per axis [m]) of a box of size `extent` [m]: cells of about
  `spacing`, grown by _SPACING_GROWTH until at most `max_probes` (>= 1) probes."""
  while True:
    counts = np.maximum(np.ceil(extent / spacing).astype(int), 1)
    if int(np.prod(counts)) <= max_probes:
      break
    spacing *= _SPACING_GROWTH
  nx, ny, nz = (int(c) for c in counts)
  return (nx, ny, nz), extent / counts


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Page:
  """Maps an update or a bake writes: the irradiance maps of the groups of `rep` (`struct`: a
  `Volume` over them, with their atlas `atlas` and ambient cube `cube`), the counter whose value
  rotates and seeds the update's rays, and which groups run (`groups.group_used`: group g when
  the gate is open and rep[g] < nworld; its rays read world rep[g]), traced `chunk` at a time.

  A volume's page holds every group (`ProbeVolume.page`), run by each operation's gate; a volume
  of fixed worlds has one page per world (`ProbeVolume.pages`): its own maps, atlas, cube slabs and
  counter, one group (its row 0) run by its own `gate`, both its row of the groups' work table
  (`groups.Groups.row`).
  """

  struct: Volume
  atlas: Atlas
  cube: CubeTexture
  updates: wp.array[int, [1]]
  rep: wp.array[wp.int32, [int]]
  nworld: int
  chunk: int
  gate: Gate | None = None

  @property
  def ngroup(self) -> int:
    """Groups of the page."""
    return self.rep.shape[0]


def _copy_struct[S](s: S) -> S:
  """Shallow copy of Warp struct `s`."""
  out = type(s)()
  for name, value in bake_cache.fields(s).items():
    setattr(out, name, value)
  return out


def _available(device: wp.Device) -> int | None:
  """Free memory of `device` [B] as reported (None: it does not report it)."""
  free = int(device.free_memory)
  return free if free > 0 else None


@final
class ProbeVolume:
  """Probe grid, maps, ray buffers and update state of a renderer (host side of the GI feature).

  Args:
    lo, hi: box covered by the probes (probes at the centres of cells of about `spacing`).
    spacing: target probe spacing [m] (gi.spacing, or `target_spacing`); it grows until the grid
      has at most gi.max_probes probes.
    cell: largest ambient-cube texel [m] (`cube.subdivision`): the derived spacing / SUBDIV.
    settings: the renderer's GI settings: max_probes, rays (per probe per update), normal_bias
      (lookup offset along the normal, as a fraction of the smallest probe spacing).
    scale: map units per radiance unit (`Volume.scale`): the exposure, so the float16 maps hold
      display-relative values.
    device: where the maps and buffers live and the launches run.
    groups: the world -> group table (`groups.Groups`); None: one group shared by every world.

  Fixed worlds (`groups.Groups.fixed_worlds`): one page of maps per world (`pages`), each laid out
  as a one-world volume's (its six cube slabs, sharing the placement, the walls, the contact
  occlusion and the distance maps) and baked on its own; the probe rays, the filters and the hits
  of a bake run one page at a time over one page's scratch.
  """

  def __init__(
    self,
    lo: Point,
    hi: Point,
    *,
    spacing: float,
    cell: float,
    settings: GI,
    scale: float,
    device: wp.Device,
    groups: Groups | None = None,
    portals: portals_lib.PortalTable | None = None,
    basis_groups: int = 0,
  ) -> None:
    """Sizes the grid over [lo, hi] and allocates every buffer of the volume."""
    lo = np.asarray(lo, dtype=np.float64)
    self.box = np.stack([lo, np.asarray(hi, dtype=np.float64)])
    extent = self.box[1] - lo
    extent = np.maximum(extent, _MIN_EXTENT * float(np.max(extent)))
    self.target = spacing
    self.cell = cell
    self.counts, step = grid_counts(extent, spacing=spacing, max_probes=settings.max_probes)
    self.nprobe: int = math.prod(self.counts)  # math.prod is typed Literal[1] | int
    self.spacing = step
    self.rays = settings.rays
    self.device = device
    self.groups = groups if groups is not None else Groups(1, digests=None, device=device)
    self.ngroup = self.groups.ngroup
    self.fixed = self.groups.fixed_worlds
    # Groups of a page's maps (`Page`): every group, or one per world's page.
    self._page_groups = 1 if self.fixed else self.ngroup
    # Budget ambient-cube subdivision for `FACES * nbasis` when `gi.basis=True` so `BasisVolume`
    # shares `vol.cube.walls` 1:1 without exceeding `MAX_TEXELS` or `MAX_SIDE`.
    self._basis_groups = basis_groups if basis_groups > 0 else (9 if settings.basis else 0)
    # Groups traced per launch: their ray results fit RAY_BUDGET rays (a page at a time).
    self.chunk = max(1, min(self._page_groups, RAY_BUDGET // max(self.nprobe * self.rays, 1)))
    # The pages of fixed worlds (`_link_pages`, once placed).
    self.pages: tuple[Page, ...] = ()
    self.struct = self._volume(lo, step, normal_bias=settings.normal_bias, scale=scale)
    # Ray results of an update (one chunk of groups) and lazy 2-cascade filter buffers.
    self.ray_radiance: wp.array[wp.vec4, [int, int]] | None = None
    self.ray_sky: wp.array[float, [int, int]] | None = None
    self._near_buf: wp.array[wp.vec4h, [int, int]] | None = None
    self._far_buf: wp.array[wp.vec4h, [int, int]] | None = None
    # Update state (device): rotation table, update counter, this update's ray directions and
    # lobe weights, the gate of host-driven updates (always open).
    self.rotations = wp.array(random_rotations(ROTATIONS), dtype=wp.mat33, device=device)
    self.updates = wp.zeros(1, dtype=int, device=device)
    self.dirs = wp.zeros(self.rays, dtype=wp.vec3, device=device)
    self.irradiance_lobes = self._lobes(IRR_TEXELS * IRR_TEXELS)
    self.distance_lobes = self._lobes(DIST_TEXELS * DIST_TEXELS)
    self.always = wp.ones(1, dtype=int, device=device)
    # The periodic updates record no ray hits (`kernels.RayHits`, empty; allocated once: an update
    # allocates nothing).
    self.no_hits = self._hits(0)
    # The hits of a gated bake (`bake` with a gate: kept, allocated by `prepare_rebake`).
    self.kept_hits: kernels.RayHits | None = None
    # The per-world tint of a relit volume (`relight.Relight`, set by the renderer's bake).
    self.relight: Relight | None = None
    # Linear light-group basis GI (`basis.BasisVolume`, set when `gi.basis=True`); fixed worlds:
    # one per world's page (`attach_bases`).
    self.basis: BasisVolume | None = None
    self.bases: tuple[BasisVolume, ...] = ()
    # Rectangular light portals for 25% MIS sampling in GI probe updates.
    self.portals: portals_lib.PortalTable = portals if portals is not None else portals_lib.empty_portals(device)

  def _lobes(self, ntexel: int) -> kernels.LobeRays:
    """Lobe lists of `ntexel` texels over this volume's rays (`kernels.lobe_rays`)."""
    lobes = kernels.LobeRays()
    lobes.ray = wp.zeros((ntexel, self.rays), dtype=wp.int32, device=self.device)
    lobes.weight = wp.zeros((ntexel, self.rays), dtype=float, device=self.device)
    lobes.count = wp.zeros(ntexel, dtype=wp.int32, device=self.device)
    return lobes

  def _volume(self, lo: Point, step: Point, *, normal_bias: float, scale: float) -> Volume:
    """The `Volume` struct of the grid (probe (0, 0, 0) at the centre of the first cell, `step`
    [m] from `lo`): zeroed maps (one set of irradiance maps per group), no offsets, every probe
    active."""
    dev = self.device
    vol = Volume()
    vol.origin = wp.vec3(*(lo + 0.5 * step))
    vol.spacing = wp.vec3(*step)
    vol.counts = wp.vec3i(*self.counts)
    smallest = min(step.tolist())
    vol.normal_bias = normal_bias * smallest
    vol.max_distance = _MAX_DISTANCE_CELLS * math.hypot(*step.tolist())
    vol.scale = scale
    vol.nprobe = self.nprobe
    vol.world_group = self.groups.world_group
    vol.distance = wp.zeros((self.nprobe, DIST_TEXELS * DIST_TEXELS), dtype=wp.vec2h, device=dev)
    vol.offset = wp.zeros(self.nprobe, dtype=wp.vec3, device=dev)
    vol.active = wp.ones(self.nprobe, dtype=wp.int32, device=dev)
    self.distance_atlas = Atlas(self.nprobe, DIST_TEXELS, 2, dev)
    # The cube's slabs: every group's, or the six of a page (fixed worlds: a one-world volume's
    # layout, world 0's page; the others' share its walls, `_link_pages`).
    self.cube = CubeTexture(
      tuple(lo.tolist()),
      tuple(step.tolist()),
      self.counts,
      FACES * self._page_groups,
      dev,
      budget=MAX_TEXELS,
      cell=self.cell,
      passes=(CONTACT_PASSES, CONTACT_PASSES),
      slab_budget=FACES * self._basis_groups if self._basis_groups > 0 else None,
    )
    if self.fixed:
      self._check_pages(vol)
    vol.irradiance = wp.zeros((self.ngroup * self.nprobe, IRR_TEXELS * IRR_TEXELS), dtype=wp.vec4h, device=dev)
    self.irradiance_atlas = Atlas(self._page_groups * self.nprobe, IRR_TEXELS, 4, dev)
    attach(vol, self.irradiance_atlas, self.distance_atlas)
    vol.cube = self.cube.struct
    vol.relight = no_relight(dev)
    self._extras = self._new_extras(self.cube)
    self._extras_buf: wp.array[GiExtras, [int]] = wp.array([self._extras], dtype=GiExtras, device=dev)
    vol.extras = self._extras_buf
    if self.fixed:
      # The fixed pages' storage: world w's maps are rows [w nprobe, (w + 1) nprobe) of the
      # volume's, its atlas and counter its own (`_link_pages` adds the cubes once placed).
      self._atlases = (self.irradiance_atlas, *(Atlas(self.nprobe, IRR_TEXELS, 4, dev) for _ in range(1, self.ngroup)))
      self._page_updates = wp.zeros(self.ngroup, dtype=int, device=dev)
      self._page_group = wp.zeros(1, dtype=wp.int32, device=dev)
    return vol

  def _new_extras(self, cube: CubeTexture) -> GiExtras:
    """The `GiExtras` of a page whose ambient cube is `cube`, without a basis."""
    ex = GiExtras()
    ex.ao = self.cube.ao
    ex.has_ao = 1
    ex.camera_texture = cube.struct.texture
    ex.camera_tiles = cube.struct.tiles
    texels = wp.zeros((1, 1, 1, 4), dtype=wp.float16, device=self.device)
    ex.basis_texture = bake_cache.register_texture(cube_lib.texture3d(texels, linear=True), "gi-basis:placeholder")
    ex.basis_tiles = 1
    ex.basis_weights = wp.zeros((1, 1), dtype=wp.vec3, device=self.device)
    ex.nbasis = 0
    ex.basis_active = 0
    return ex

  def _check_pages(self, vol: Volume) -> None:
    """Fixed worlds: raises MemoryError, before the pages are allocated, when the device's free
    memory cannot hold them and a page's bake scratch (the least a bake needs: one page at a
    time). A page holds its maps, its atlas (staging texels and texture), its cube slabs (staging
    texels and texture: the six slabs of a one-world volume, `cube.layout`) and its counter; with
    gi.basis its basis's slabs (six per basis group), weights and authored powers too."""
    nirr = IRR_TEXELS * IRR_TEXELS
    nray_all = self.nprobe * self.rays
    _tiles, width, height = atlas_layout(self.nprobe, IRR_TEXELS)
    maps, atlas = self.nprobe * nirr * 8, 2 * width * height * 4 * 2
    cube = 2 * math.prod(self.cube.texel_shape[:3]) * 8
    page = maps + atlas + cube + 8
    # The update's ray results, its 2-cascade buffers and a gated bake's kept hits.
    scratch = nray_all * (16 + 4) + 2 * maps + nray_all * (12 + 6 + 4 + 8)
    k = self._basis_groups
    if k > 0:
      counts = self.cube.struct.counts
      _t, slab_height, slab_depth = cube_lib.layout((counts[0], counts[1], counts[2]), FACES * k)
      page += 2 * counts[0] * slab_height * slab_depth * 8 + 2 * k * 12 + 4
      # `basis.BasisWork`: traced light and indirect light per group, distances, sky, hits, maps
      # (and their unfiltered copy and atlas), ray radiance.
      _tiles, bwidth, bheight = atlas_layout(k * self.nprobe, IRR_TEXELS)
      scratch += 2 * k * nray_all * 12 + nray_all * (4 + 4 + 30 + 16) + 2 * k * maps + 2 * bwidth * bheight * 4 * 2
    # The placement: distance maps and atlas, offsets, flags, walls and contact occlusion.
    shared = vol.distance.capacity + vol.offset.capacity + vol.active.capacity + self.distance_atlas.nbytes
    shared += self.cube.nbytes - cube
    nworld = self.ngroup
    resident = nworld * page + shared
    available = _available(self.device)
    # Allocated already: the placement and world 0's cube slabs.
    need = resident - shared - cube + scratch
    if available is not None and need > available:
      raise MemoryError(
        f"GI of {nworld} worlds whose probes read their render camera: {nworld} pages of {self.counts} probes, "
        f"{self.cube.texel_shape[:3]} cube texels and {self._basis_groups} basis groups hold {resident} B "
        f"({page} B a page, {shared} B shared) plus {scratch} B of bake scratch; {need} B are still to allocate "
        f"and the device has {available} B free (a texture holds at most {MAX_TEXELS} texels, {cube_lib.MAX_SIDE} "
        "a side): lower gi.max_probes or the number of worlds"
      )

  def page(self) -> Page:
    """The volume's page: every group's maps (the groups as they are now)."""
    g = self.groups
    return Page(
      struct=self.struct,
      atlas=self.irradiance_atlas,
      cube=self.cube,
      updates=self.updates,
      rep=g.rep,
      nworld=g.nworld,
      chunk=self.chunk,
    )

  def _runs(self, gate: Gate | None) -> list[tuple[Page, Gate]]:
    """The pages an operation gated by `gate` (None: always) writes, each with its gate: the
    volume's page; fixed worlds: every world's page, each gated by its row of the work table, which
    the caller wrote for this round (`groups.Groups.open_rows`, `mark_rows`)."""
    if not self.fixed:
      return [(self.page(), self.always if gate is None else gate)]
    if not self.pages:
      raise RuntimeError("a volume of fixed worlds is placed (ProbeVolume.place) before its pages run")
    return [(page, page.gate) for page in self.pages if page.gate is not None]

  def refresh(self, gate: Gate | None = None, *, passes: tuple[int, int] | None = None) -> None:
    """Copies the maps into the probe lookup's texture atlases, then resamples the groups that
    ran (`gate`: this update's gate, before the groups' ages count it; None: every used group)
    into the ambient cube, dilated (after every blend or restore); fixed worlds: every page (all
    of them when the gate is set)."""
    if self.fixed:
      self.groups.open_rows(self.always if gate is None else gate)
    for page, g in self._runs(gate):
      self._refresh(page, g, passes=passes)

  def _refresh(self, page: Page, gate: Gate, *, passes: tuple[int, int] | None = None) -> None:
    """`refresh` of `page` (fixed worlds: the distance atlas is the placement's, `_link_pages`)."""
    page.atlas.refresh(page.struct.irradiance)
    if not self.fixed:
      self.distance_atlas.refresh(self.struct.distance)
    c = page.cube.struct.counts
    staging = page.cube.staging()
    ao = self.cube.ao

    def run(a: int, b: int) -> None:
      """The cube's texel rows [a, b) (row k * ny + j; each texel is written once: the bands'
      results are the single launch's)."""
      wp.launch(
        kernels.resample_cube,
        dim=(page.ngroup, b - a, c[0]),
        inputs=[page.struct, gate, page.rep, ao, page.nworld, a],
        outputs=[staging],
        device=self.device,
      )

    launch_bands(wp.get_module(kernels.__name__), device=self.device, n=c[2] * c[1], launch=run, min_band=CUBE_ROW_BAND)
    page.cube.finish((gate, page.rep, page.nworld), passes=passes)

  def _link_pages(self) -> None:
    """Fixed worlds, once placed: each world's page over the volume's placement (`Page`): world
    0's the volume's own cube, the others' six slabs sharing its walls and contact occlusion; the
    lookups' `GiExtras`, an element per world."""
    dev = self.device
    lo, step = self.box[0].tolist(), self.spacing.tolist()
    pages: list[Page] = []
    extras: list[GiExtras] = []
    for w in range(self.ngroup):
      cube = self.cube
      if w > 0:
        cube = CubeTexture(
          (lo[0], lo[1], lo[2]),
          (step[0], step[1], step[2]),
          self.counts,
          FACES,
          dev,
          passes=self.cube.passes,
          shared_walls=self.cube.struct,
        )
      atlas = self._atlases[w]
      view = _copy_struct(self.struct)
      view.irradiance = self.struct.irradiance[w * self.nprobe : (w + 1) * self.nprobe]
      attach(view, atlas, self.distance_atlas)
      view.world_group = self._page_group
      view.cube = cube.struct
      gate, rep = self.groups.row(w)
      updates = self._page_updates[w : w + 1]
      pages.append(Page(struct=view, atlas=atlas, cube=cube, updates=updates, rep=rep, nworld=self.ngroup, chunk=1, gate=gate))
      extras.append(self._new_extras(cube))
    self.pages = tuple(pages)
    self._page_extras = extras
    self._extras_buf = wp.array(extras, dtype=GiExtras, device=dev)
    self.struct.extras = self._extras_buf
    for page in self.pages:
      page.struct.extras = self._extras_buf
    self.distance_atlas.refresh(self.struct.distance)

  def attach_bases(self, bases: tuple[BasisVolume, ...]) -> None:
    """Fixed worlds: binds the basis of each world's page (`BasisVolume.world`) into its
    `GiExtras` element, not read until its page's bake turns it on (`rebake_rows`)."""
    self.bases = bases
    for w, basis in enumerate(bases):
      ex = self._page_extras[w]
      ex.basis_texture = basis.cube.struct.texture
      ex.basis_tiles = basis.cube.struct.tiles
      ex.basis_weights = basis.weights
      ex.nbasis = basis.nbasis
      ex.basis_active = 0
    self._extras_buf.assign(self._page_extras)

  def attach_basis(self, basis: BasisVolume) -> None:
    """Binds `basis`'s ambient-cube slabs and per-world weights into `Volume.extras`."""
    self.basis = basis
    self._extras.basis_texture = basis.cube.struct.texture
    self._extras.basis_tiles = basis.cube.struct.tiles
    self._extras.basis_weights = basis.weights
    self._extras.nbasis = basis.nbasis
    self._extras.basis_active = 1
    self._extras_buf.assign([self._extras])

  @property
  def nbytes(self) -> int:
    """Device memory of the volume (maps, offsets, flags, groups) and of the ray buffers."""
    vol = self.struct
    arrays = (vol.irradiance, vol.distance, vol.offset, vol.active, self.ray_radiance, self.ray_sky)
    atlases = self.irradiance_atlas.nbytes + self.distance_atlas.nbytes + self.cube.nbytes
    if self.fixed:
      atlases += sum(a.nbytes for a in self._atlases[1:]) + sum(p.cube.nbytes for p in self.pages[1:])
    relight = self.relight.nbytes if self.relight is not None else 0
    basis = (self.basis.nbytes if self.basis is not None else 0) + sum(b.nbytes for b in self.bases)
    return int(sum(a.capacity for a in arrays if a is not None)) + self.groups.nbytes + atlases + relight + basis

  def ray_buffers(self) -> tuple[wp.array[wp.vec4, [int, int]], wp.array[float, [int, int]]]:
    """The per-ray results of a chunk of groups (radiance + hit distance, sky weight): update
    scratch, allocated on first use and freed by `release`."""
    if self.ray_radiance is None or self.ray_sky is None:
      shape = (self.chunk * self.nprobe, self.rays)
      self.ray_radiance = wp.zeros(shape, dtype=wp.vec4, device=self.device)
      self.ray_sky = wp.zeros(shape, dtype=float, device=self.device)
    return self.ray_radiance, self.ray_sky

  def cascade_buffers(self) -> tuple[wp.array[wp.vec4h, [int, int]], wp.array[wp.vec4h, [int, int]]]:
    """Persistent near/far 2-cascade filter staging buffers (allocated lazily once,
    freed by `release`)."""
    if self._near_buf is None or self._far_buf is None:
      shape = (self._page_groups * self.nprobe, IRR_TEXELS * IRR_TEXELS)
      self._near_buf = wp.empty(shape, dtype=wp.vec4h, device=self.device)
      self._far_buf = wp.empty(shape, dtype=wp.vec4h, device=self.device)
    return self._near_buf, self._far_buf

  def prepare_update(self) -> None:
    """Eagerly allocates periodic-update scratch buffers and loads GI update Warp modules
    outside a CUDA graph capture (needed when a disk-cached GI bake skips `bake()` on Frame 0)."""
    self.ray_buffers()
    self.cascade_buffers()
    self.cube.staging()
    wp.load_module(kernels.rotate_rays.module, device=self.device)
    wp.load_module(cube_lib.build_svopp.module, device=self.device)

  def _persistent(self) -> dict[str, AnyDeviceArray]:
    """The placed, baked device state by name: maps, relocation offsets, active flags, update
    counter, the cube's walls."""
    vol = self.struct
    return {
      "irradiance": vol.irradiance,
      "distance": vol.distance,
      "offset": vol.offset,
      "active": vol.active,
      "updates": self.updates,
      "walls": self.cube.wall_array(),
      "ao": self.cube.ao,
    }

  def state(self) -> dict[str, AnyHostArray]:
    """The placed, baked state as host arrays, with the box and pre-dilated ambient-cube texels:
    the bake cache's entry (`restore`)."""
    if self.cube.walls is None or self.cube.texels is None:
      raise RuntimeError("the volume's staging arrays were released (a frozen bake): its state is in the bake cache")
    return {
      "box": self.box,
      "grid": np.asarray([self.target, self.cell]),
      "cube_texels": host_copy(self.cube.texels),
    } | {k: host_copy(a) for k, a in self._persistent().items()}

  def page_state(self, w: int) -> dict[str, AnyHostArray]:
    """Fixed worlds: world w's page as host arrays, as `state` holds a one-world volume's (its
    maps, cube texels and counter, with the placement every page shares)."""
    page = self.pages[w]
    if page.cube.texels is None:
      raise RuntimeError("the page's staging texels were released")
    own = {"irradiance": page.struct.irradiance, "cube_texels": page.cube.texels, "updates": page.updates}
    return self.state() | {k: host_copy(a) for k, a in own.items()}

  def restore(self, state: Mapping[str, AnyHostArray]) -> None:
    """Copies a `state` of a volume over the same box into this one (bit-identical); when
    pre-dilated `cube_texels` are present, restores the 3D ambient-cube texture directly without
    re-running the 34 dilation/settle passes."""
    for name, dst in self._persistent().items():
      dst.assign(state[name])
    self.cube.set_walls()
    self.cube.set_ao()
    self.struct.cube = self.cube.struct
    cube_texels = state.get("cube_texels")
    if cube_texels is not None and self.cube.restore_texels(cube_texels):
      self.irradiance_atlas.refresh(self.struct.irradiance)
      self.distance_atlas.refresh(self.struct.distance)
      return
    self.refresh()

  @property
  def released(self) -> bool:
    """Whether the cube's staging arrays were released (`release`)."""
    return self.cube.walls is None

  def release(self) -> None:
    """Frees the update scratch (ray buffers) and the cube's staging arrays: a frozen bake (no
    update, no tracked group) keeps what the lookups read. An explicit update allocates the
    scratch and staging texels again (and keeps them); periodic updates re-place the volume
    (`baked.Baked.probes`)."""
    self.ray_radiance = None
    self.ray_sky = None
    self._near_buf = None
    self._far_buf = None
    self.cube.release()

  def bands(self, module: wp.Module, launch: Callable[[int, int], None]) -> None:
    """`launch(a, b)` (kernels of `module`) over the probes [a, b) (`device.launch_bands`)."""
    launch_bands(module, device=self.device, n=self.nprobe, launch=launch, min_band=PROBE_BAND)

  def place[NInstance: IntVar](
    self,
    see_through: wp.array[wp.int32, [NInstance]],
    open_to: wp.array[wp.int32, [NInstance]],
    *,
    walls_see_through: wp.array[wp.int32, [NInstance]] | None = None,
    rays: PlacementRays,
  ) -> None:
    """Relocation (at most RELOCATE_ITERATIONS moves), then classification (probes still inside
    geometry: inactive) (`_relocate`); the cube's walls, compact solids (`kernels.compact_solids`)
    and contact occlusion (`_contact`); the static bake (`bake_static`), via Wavefront `rays`;
    fixed worlds: then the pages (`_link_pages`)."""
    self._relocate(see_through, rays)
    c = self.cube.struct.counts
    wall_array = self.cube.wall_array()
    w = kernels.WallsLaunch()
    w.vol, w.see_through, w.walls = self.struct, see_through if walls_see_through is None else walls_see_through, wall_array
    dim = (c[2], c[1], c[0])
    rays.walls(w, c[0] * c[1] * c[2])
    wp.launch(kernels.compact_solids, dim=dim, outputs=[wall_array], device=self.device)
    wp.launch(kernels.compact_neighbours, dim=dim, outputs=[wall_array], device=self.device)
    self._contact(open_to, rays)
    self.cube.set_walls()
    self.cube.set_ao()
    self.struct.cube = self.cube.struct
    self.bake_static(see_through, rays)
    if self.fixed:
      self._link_pages()

  def _contact[NInstance: IntVar](
    self,
    open_to: wp.array[wp.int32, [NInstance]],
    rays: PlacementRays,
  ) -> None:
    """The contact occlusion of the texels near a wall, listed first (`kernels.near_walls`,
    `kernels.list_cells`: dense threads, the open space skipped)."""
    dev = self.device
    walls = self.cube.wall_array()
    nz, ny, nx = walls.shape[:3]
    flags = wp.empty(nz * ny * nx, dtype=wp.int32, device=dev)
    wp.launch(kernels.near_walls, dim=(nz, ny, nx), inputs=[walls], outputs=[self.cube.ao, flags], device=dev)
    index = wp.empty_like(flags)
    wp.utils.array_scan(flags, index, inclusive=False)
    last = np.concatenate([host_copy(index[-1:]), host_copy(flags[-1:])])
    count = int(last.sum())
    if count == 0:
      return
    cells = wp.empty(count, dtype=wp.vec3i, device=dev)
    wp.launch(kernels.list_cells, dim=nz * ny * nx, inputs=[flags, index, nx, ny], outputs=[cells], device=dev)
    q = kernels.AoLaunch()
    q.cube, q.see_through, q.cells, q.ao = self.cube.struct, open_to, cells, self.cube.ao
    q.reach = CONTACT_AO_TEXELS * float(np.max(1.0 / np.asarray(self.cube.struct.inv_cell, np.float64)))
    rays.ao(q, count)

  def _relocate[NInstance: IntVar](
    self,
    see_through: wp.array[wp.int32, [NInstance]],
    rays: PlacementRays,
  ) -> None:
    """At most RELOCATE_ITERATIONS moves of every probe, then its classification: per step a
    survey of the probes still moving and their move (`kernels.relocate_step`)."""
    dev = self.device
    moving = wp.ones(self.nprobe, dtype=wp.int32, device=dev)
    origins = wp.empty(self.nprobe, dtype=wp.vec3, device=dev)
    wp.launch(kernels.probe_positions, dim=self.nprobe, inputs=[self.struct], outputs=[origins], device=dev)
    shape = (self.nprobe, kernels.RELOCATE_RAYS)
    kinds = wp.empty(shape, dtype=wp.int32, device=dev)
    dists = wp.empty(shape, dtype=float, device=dev)
    for step in range(RELOCATE_ITERATIONS + 1):
      last = int(step == RELOCATE_ITERATIONS)
      q = kernels.SurveyLaunch()
      q.see_through, q.origins, q.moving, q.first, q.npoint = see_through, origins, moving, 0, self.nprobe
      q.kinds, q.dists = kinds, dists
      rays.survey(q, kernels.RELOCATE_RAYS * self.nprobe)
      wp.launch(
        kernels.relocate_step,
        dim=self.nprobe,
        inputs=[kinds, dists, last, 0],
        outputs=[moving, origins, self.struct],
        device=dev,
      )

  def bake_static[NInstance: IntVar](
    self,
    see_through: wp.array[wp.int32, [NInstance]],
    rays: PlacementRays,
  ) -> None:
    """STATIC_RAYS geometry-only rays per probe via Wavefront `rays`, in rotated sets of gi.rays,
    pooled into the distance moments."""
    dev = self.device
    ndist = DIST_TEXELS * DIST_TEXELS
    distance_sum = wp.zeros((self.nprobe, ndist), dtype=wp.vec3, device=dev)
    ray_radiance, _ray_sky = self.ray_buffers()
    length = self.struct.max_distance
    for _ in range(math.ceil(STATIC_RAYS / self.rays)):
      self.directions()
      q = kernels.StaticLaunch()
      vol = self.struct
      q.origin, q.spacing, q.counts, q.offset, q.active = vol.origin, vol.spacing, vol.counts, vol.offset, vol.active
      q.see_through, q.dirs, q.length = see_through, self.dirs, length
      q.first, q.nprobe, q.nray, q.ray_radiance = 0, self.nprobe, self.rays, ray_radiance
      rays.static(q, self.rays * self.nprobe)
      wp.launch(
        kernels.accumulate_static,
        dim=(self.nprobe, ndist),
        inputs=[self.struct, ray_radiance, self.distance_lobes, 0],
        outputs=[distance_sum],
        device=dev,
      )
      wp.launch(kernels.advance, dim=1, inputs=[self.always, 1], outputs=[self.updates], device=dev)
    wp.launch(
      kernels.resolve_static,
      dim=(self.nprobe, ndist),
      inputs=[distance_sum],
      outputs=[self.struct],
      device=dev,
    )

  def directions(self, gate: Gate | None = None, *, page: Page | None = None) -> None:
    """This update's ray directions and lobe lists (`kernels.rotate_rays`, `kernels.lobe_rays`),
    by the counter of `page` (None: the volume's)."""
    gate = self.always if gate is None else gate
    updates = self.updates if page is None else page.updates
    dev = self.device
    wp.launch(
      kernels.rotate_rays,
      dim=self.rays,
      inputs=[self.rotations, updates, gate, self.rays],
      outputs=[self.dirs],
      device=dev,
    )
    ntexel = IRR_TEXELS * IRR_TEXELS + DIST_TEXELS * DIST_TEXELS
    wp.launch(
      kernels.lobe_rays,
      dim=ntexel,
      inputs=[self.dirs, gate, self.rays],
      outputs=[self.irradiance_lobes, self.distance_lobes],
      device=dev,
    )

  def reset_irradiance(self, gate: Gate | None = None) -> None:
    """Resets irradiance maps, irradiance atlas, ambient cube texture, and update counter to
    their post-placement cold state so an in-place re-bake matches a fresh cold bake. With `gate`,
    only when its flag is set (the atlas and the cube's texture copy what they hold otherwise:
    the maps and the cube's staging texels, unchanged); fixed worlds: every page."""
    if self.fixed:
      self.groups.open_rows(self.always if gate is None else gate)
    for page, g in self._runs(gate):
      self._reset(page, None if gate is None and not self.fixed else g)

  def _reset(self, page: Page, gate: Gate | None) -> None:
    """`reset_irradiance` of `page` (`gate` None: unconditionally)."""
    cold = math.ceil(STATIC_RAYS / self.rays)
    irradiance = page.struct.irradiance
    staging = page.cube.staging()
    if gate is None:
      irradiance.zero_()
      staging.zero_()
      page.updates.fill_(cold)
    else:
      dev = self.device
      wp.launch(kernels.clear_maps, dim=irradiance.shape, inputs=[gate], outputs=[irradiance], device=dev)
      wp.launch(kernels.clear_texels, dim=staging.shape[:3], inputs=[gate], outputs=[staging], device=dev)
      wp.launch(kernels.restart, dim=1, inputs=[gate, cold], outputs=[page.updates], device=dev)
    page.atlas.refresh(irradiance)
    page.cube.struct.texture.copy_from(staging)

  def basis_lookup(self, gate: Gate, *, active: bool, row: int = 0) -> None:
    """When `gate`'s flag is set, whether probe lookups (`probes.irradiance`) read the attached
    basis slabs (`active`) or the volume's own cube: a gated cold re-bake reads its own cube, as a
    fresh bake does before `attach_basis`, and the slabs again once the basis is baked again
    (`row`: fixed worlds, world `row`'s page)."""
    wp.launch(kernels.set_basis_active, dim=1, inputs=[gate, int(active), row], outputs=[self._extras_buf], device=self.device)

  def prepare_rebake(self) -> None:
    """Allocates what a gated bake (`bake` with a gate) uses, outside a CUDA graph capture: the
    update scratch and the kept hits."""
    self.prepare_update()
    if self.kept_hits is None:
      self.kept_hits = self._hits(self.chunk * self.nprobe)
    for page in self.pages:
      page.cube.staging()

  def update(
    self,
    inputs: ProbeInputs,
    lit: Lights,
    *,
    step: UpdateStep,
    gate: Gate | None = None,
    counted: bool = True,
  ) -> None:
    """One update of the groups that run (`groups.group_used`): trace the probe rays via
    Wavefront `inputs.rays` one chunk of groups at a time, blend the maps; fixed worlds: every
    page (all of them when the gate is set)."""
    if self.fixed:
      self.groups.open_rows(self.always if gate is None else gate)
    for page, g in self._runs(gate):
      self.directions(g, page=page)
      near_buf, far_buf = self.cascade_buffers()
      for first_group in range(0, page.ngroup, page.chunk):
        n = min(page.chunk, page.ngroup - first_group)
        self._trace_chunk(inputs, lit, g, first_group, n, self.no_hits, page=page)
        self._cascade_filter_chunk(
          near_buf,
          far_buf,
          first_group,
          n,
          hysteresis=step.hysteresis,
          hysteresis_buf=step.hysteresis_buf,
          gate=g,
          page=page,
        )
      if counted:
        self._count(page, g)

  def bake(self, inputs: ProbeInputs, lit: Lights, updates: int, *, gate: Gate | None = None) -> None:
    """The initial bake: `updates` updates of every group, each adding a bounce (the maps
    replaced). The first traces the rays via Wavefront `inputs.rays` and keeps their hits
    (`kernels.RayHits`); the others light the same hits again from the previous update's
    irradiance (`kernels.bounce_hits`), or with `inputs.retrace` trace the same rays again.
    `gate`: only when its flag is set, on the kept hits (`prepare_rebake`; every launch tests
    it, as `count`); fixed worlds: every page (all of them when the gate is set)."""
    if self.fixed:
      self.groups.open_rows(self.always if gate is None else gate)
    for page, g in self._runs(gate):
      self._bake(page, g, inputs, lit, updates, kept=gate is not None or self.fixed)

  def rebake_rows(self, inputs: ProbeInputs, lit: Lights, updates: int) -> None:
    """Fixed worlds: the pages this round's work table runs (`groups.Groups.mark_rows`), each
    reset and baked again as a fresh bake of its world (`reset_irradiance`, `bake`: `updates`
    updates, on the kept hits; a page's basis is off meanwhile, its bake reading its own cube as a
    fresh one does: `BasisVolume.bake_row` bakes the basis next); the others keep every byte."""
    for w, (page, g) in enumerate(self._runs(None)):
      self._reset(page, g)
      if self.bases:
        self.basis_lookup(g, active=False, row=w)
      self._bake(page, g, inputs, lit, updates, kept=True)

  def _bake(self, page: Page, gate: Gate, inputs: ProbeInputs, lit: Lights, updates: int, *, kept: bool) -> None:
    """`bake` of `page` (`kept`: on the kept hits, else on hits of its own)."""
    hits = self.no_hits
    if not inputs.retrace:
      hits = self.kept_hits if kept else self._hits(self.chunk * self.nprobe)
    assert hits is not None, "a gated bake needs prepare_rebake"
    self.directions(gate, page=page)
    near_buf, far_buf = self.cascade_buffers()
    inter_passes = (min(4, page.cube.passes[0]), min(4, page.cube.passes[1]))
    for first_group in range(0, page.ngroup, page.chunk):
      n = min(page.chunk, page.ngroup - first_group)
      self._trace_chunk(inputs, lit, gate, first_group, n, hits, page=page)
      self._cascade_filter_chunk(near_buf, far_buf, first_group, n, hysteresis=0.0, gate=gate, page=page)
      for b_idx in range(updates - 1):
        self._refresh(page, gate, passes=inter_passes)
        if inputs.retrace:
          self._trace_chunk(inputs, lit, gate, first_group, n, hits, page=page)
        else:
          self._bounce_chunk(hits, gate, first_group, n, page=page)
        if b_idx == updates - 2:
          self._cascade_filter_chunk(near_buf, far_buf, first_group, n, hysteresis=0.0, gate=gate, page=page)
        else:
          self._blend_chunk(first_group, n, 0.0, gate=gate, page=page)
    self._count(page, gate)

  def _cascade_filter_chunk(
    self,
    near_buf: wp.array[wp.vec4h, [int, int]],
    far_buf: wp.array[wp.vec4h, [int, int]],
    first_group: int,
    n: int,
    *,
    hysteresis: float = 0.0,
    hysteresis_buf: wp.array[float, [1]] | None = None,
    gate: Gate,
    page: Page | None = None,
  ) -> None:
    """2-Cascade RC distance-split blend + far-field filter (`E = J_0 + beta_0 * E_1`) with
    optional adaptive DDGI temporal hysteresis (`hysteresis > 0` or `hysteresis_buf`), of the
    groups of `page` (None: the volume's)."""
    page = self.page() if page is None else page
    irradiance = page.struct.irradiance
    nirr = IRR_TEXELS * IRR_TEXELS
    ray_radiance, ray_sky = self.ray_buffers()

    def run_split(a: int, b: int) -> None:
      wp.launch(
        kernels.blend_irradiance_cascade,
        dim=(n, b - a, nirr),
        inputs=[
          page.struct,
          ray_radiance,
          ray_sky,
          self.irradiance_lobes,
          self.portals,
          self.dirs,
          page.updates,
          gate,
          page.rep,
          page.nworld,
          self.rays,
          first_group,
          a,
        ],
        outputs=[near_buf, far_buf],
        device=self.device,
      )

    self.bands(wp.get_module(kernels.__name__), run_split)
    if hysteresis_buf is not None:
      wp.launch(
        kernels.filter_irradiance_cascade_dev,
        dim=(n, self.nprobe, nirr),
        inputs=[page.struct, near_buf, far_buf, gate, page.rep, hysteresis_buf, page.nworld, first_group],
        outputs=[irradiance],
        device=self.device,
      )
    else:
      wp.launch(
        kernels.filter_irradiance_cascade,
        dim=(n, self.nprobe, nirr),
        inputs=[page.struct, near_buf, far_buf, gate, page.rep, page.nworld, first_group, hysteresis],
        outputs=[irradiance],
        device=self.device,
      )

  def _hits(self, rows: int) -> kernels.RayHits:
    """`rows` rows of ray hits (0: none recorded)."""
    shape = (rows, self.rays if rows else 0)
    hits = kernels.RayHits()
    hits.fixed = wp.empty(shape, dtype=wp.vec3, device=self.device)
    hits.weight = wp.empty(shape, dtype=wp.vec3h, device=self.device)
    hits.at = wp.empty(shape, dtype=float, device=self.device)
    hits.normals = wp.empty(shape, dtype=wp.vec2ui, device=self.device)
    return hits

  def _trace_chunk(
    self,
    inputs: ProbeInputs,
    lit: Lights,
    gate: Gate,
    first_group: int,
    n: int,
    hits: kernels.RayHits,
    *,
    page: Page | None = None,
  ) -> None:
    """Traces the rays of groups [first_group, first_group + n) of `page` (None: the volume's)
    into the ray buffers (and `hits` unless empty) via Wavefront `inputs.rays`."""
    page = self.page() if page is None else page
    if inputs.rays is None:
      raise RuntimeError("ProbeVolume._trace_chunk requires Wavefront ProbeInputs.rays")
    ray_radiance, ray_sky = self.ray_buffers()
    q = kernels.ProbeLaunch()
    q.dirs, q.updates, q.gate, q.rep, q.nworld = self.dirs, page.updates, gate, page.rep, page.nworld
    q.nray, q.spread = self.rays, math.sqrt(4.0 * math.pi / self.rays)
    q.first_group, q.first, q.nprobe = first_group, 0, self.nprobe
    q.ray_radiance, q.ray_sky, q.hits, q.portals = ray_radiance, ray_sky, hits, self.portals
    inputs.rays(q, n * self.rays * self.nprobe, lit, inputs.env)

  def _bounce_chunk(self, hits: kernels.RayHits, gate: Gate, first_group: int, n: int, *, page: Page | None = None) -> None:
    """Lights the hits of groups [first_group, first_group + n) of `page` (None: the volume's)
    again (`kernels.bounce_hits`)."""
    page = self.page() if page is None else page
    ray_radiance, _ = self.ray_buffers()

    def run(a: int, b: int) -> None:
      """The rays of probes [a, b)."""
      wp.launch(
        kernels.bounce_hits,
        dim=(n, b - a, self.rays),
        inputs=[
          page.struct,
          self.dirs,
          hits,
          self.portals,
          page.updates,
          gate,
          page.rep,
          page.nworld,
          self.rays,
          first_group,
          a,
        ],
        outputs=[ray_radiance],
        device=self.device,
      )

    self.bands(wp.get_module(kernels.__name__), run)

  def _blend_chunk(self, first_group: int, n: int, hysteresis: float, *, gate: Gate, page: Page | None = None) -> None:
    """Blends the ray results of groups [first_group, first_group + n) of `page` (None: the
    volume's) into their irradiance maps."""
    page = self.page() if page is None else page
    irradiance = page.struct.irradiance
    nirr = IRR_TEXELS * IRR_TEXELS
    ray_radiance, ray_sky = self.ray_buffers()

    def run(a: int, b: int) -> None:
      """The maps of probes [a, b)."""
      wp.launch(
        kernels.blend_irradiance,
        dim=(n, b - a, nirr),
        inputs=[
          page.struct,
          ray_radiance,
          ray_sky,
          self.irradiance_lobes,
          self.portals,
          self.dirs,
          page.updates,
          gate,
          page.rep,
          page.nworld,
          self.rays,
          first_group,
          a,
          hysteresis,
        ],
        outputs=[irradiance],
        device=self.device,
      )

    self.bands(wp.get_module(kernels.__name__), run)

  def count(self, gate: Gate) -> None:
    """Ends a gated update: the maps resampled (`refresh`), the update counted (the next one
    uses the next rotation and seed); fixed worlds: every page (all of them when the gate is set).
    Every launch tests `gate`; the texture uploads (CUDA array copies) run whatever it holds, so
    this may not go in a CUDA graph's conditional body (CUDA rejects array copies there: the graph
    does not instantiate)."""
    if self.fixed:
      self.groups.open_rows(gate)
    for page, g in self._runs(gate):
      self._count(page, g)

  def _count(self, page: Page, gate: Gate) -> None:
    """`count` of `page`."""
    self._refresh(page, gate)
    wp.launch(kernels.advance, dim=1, inputs=[gate, 1], outputs=[page.updates], device=self.device)


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class UpdateStep:
  """The parameters of one probe update (`ProbeVolume.update`).

  hysteresis: weight of the previous irradiance (the maps are read by the probe hits: each update
  adds a bounce).
  hysteresis_buf: optional (1,) device array overriding `hysteresis` on device (zero host syncs).
  """

  hysteresis: float
  hysteresis_buf: wp.array[float, [1]] | None = None
