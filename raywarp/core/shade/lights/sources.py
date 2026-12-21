"""The lights a shading point evaluates exactly: every light of its cell, or the K strongest (caps).

A light loop (`loop.py`, `shadows/budget.py`) asks its `Source` for the lights to evaluate:

* uncapped: the point's light-grid cell (every light without the grid), each light exactly, plus
  the cell's far field (`grid`: its weak distant lights' unshadowed irradiance, through the
  lobes' albedo as `remainder`: `lobe_remainder`); with the light tree (`lighting.light_bvh`, which
  replaces the grid) every light of the tree, each once and exactly, in the tree's fixed order
  (`bvh.tree_entries`: its directional lights, then its leaves'), with no remainder;
* capped (`lighting.max_exact` / `reflections.max_exact`, every light form): the
  cell's lights are ranked by a cheap estimate of their irradiance, the punctual form's
  `eval_light` x NoL (no BRDF, no LTC, no shadow ray; an area light's punctual form is its
  Lambertian point-light equivalent), the K strongest are evaluated exactly (LTC for area lights,
  shadow rays per the loop), the others' estimated irradiance reaches the point through the
  diffuse lobe and the specular lobe's albedo spread over the hemisphere, unshadowed
  (`remainder`: `lobe_remainder`), with the cell's far field.

`begin(geo, lit, worldid, point, normal) -> (slots, first, last, rest)`: the loop runs entries
first..last-1 (`light_of(lit, slots, j)` -> light id); `rest` is the irradiance left to
`remainder(rest, lobes)` (the far field; capped, plus the capped-out lights'); `Source.rest`
says whether the loop adds it (capped or culled).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final, NamedTuple, final

import warp as wp

from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import RUNTIME_LIGHTS, Features
from raywarp.core.kernels.abi.rays import GeometryFields
from raywarp.core.kernels.generic import concrete, device_generic, specialize
from raywarp.core.post.grading import color
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.shade.lights import ies as ies_lib
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights.punctual import Light, Lights, RichLightFields
from raywarp.core.shade.materials import brdf, material
from raywarp.core.shade.materials.material import Lobes

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Counters columns of a source: (evaluator candidate entries, lights ranked cheaply); -1: none.
type Columns = tuple[int, int]
# Barnes-Hut opening-angle criteria (`dist > theta_inv * radius`, stored as `inv_theta2`):
# primary hits keep <3% cluster error (`1.9^2 = 3.61`), secondary reflection hits use a coarser
# cut (`1.2^2 = 1.44`) with a tighter leaf budget (`_rank_bvh_cut`, `make_bvh_local_irradiance`).
BVH_PRIMARY_INV_THETA2: Final = 3.61
BVH_REFLECTION_INV_THETA2: Final = 1.44

# cell_range(lit, worldid, point, normal) -> (cell, first, last, far field); cell_light(lit, cell,
# j) -> light id (`make_cell`).
type CellRange = Callable[[Lights, int, wp.vec3, wp.vec3], tuple[int, int, int, wp.vec3]]
type CellLight = Callable[[Lights, int, int], int]
# estimate(lit, worldid, li, point, normal) -> cheap irradiance (`_make_estimate`); with IES
# profiles (ranking, remainder) irradiance (`_make_ies_estimate`).
type Estimate = Callable[[Lights, int, int, wp.vec3, wp.vec3], wp.vec3]
# A `Source`'s functions (module doc): begin, light_of, remainder.
type Begin[S] = Callable[[GeometryFields, Lights, int, wp.vec3, wp.vec3], tuple[S, int, int, wp.vec3]]
type BeginFor[S] = Callable[[GeometryFields, Lights, int, wp.vec3, wp.vec3, int], tuple[S, int, int, wp.vec3]]
type LightOf[S] = Callable[[Lights, S, int], int]
type Remainder = Callable[[wp.vec3, Lobes], wp.vec3]


@wp.func
def far_always(
  # Model:
  _lit: Lights,
) -> bool:
  """A source whose `rest` is always added (`Source.far`)."""
  return True


@final
class Source[S](NamedTuple):
  """The lights of a shading point (module doc): `begin`, `light_of`, `remainder`; `capped`: K >
  0; `rest`: the loop adds `remainder(rest, lobes)` (capped, or a light grid's far fields) where
  `far(lit)` (an uncapped source: the light grid's lookup on, its build-word bit,
  `make_source(bound=...)`; a capped one: always)."""

  begin: Begin[S]
  light_of: LightOf[S]
  remainder: Remainder
  capped: bool
  rest: bool
  # A counted build's source (`Counts.dual`): capped at the run-time cap, every light
  # of the cell at cap 0; `is_capped(slots)` tells which (`capped` is True: the loops' capped form).
  dual: bool = False
  is_capped: Callable[..., bool] | None = None
  far: Callable[[Lights], bool] = far_always
  begin_for: BeginFor[S] | None = None


type Sources = Source[int] | Source[wp.Vector[int, int]]

# The last slot of a counted source's slots (`Counts.dual`): CAPPED_SLOTS when the slots hold the
# strongest lights, TREE_WALK when the loop walks every light of the light tree (a run-time cap 0
# with the tree), else the light-grid cell whose entries the loop runs (`make_cell`).
CAPPED_SLOTS: Final = -3
TREE_WALK: Final = -4


# `Counts.toggle`: the run-time cap of the camera rays / of the glossy-reflection hits
# (`Toggles.light_cap` / `hit_light_cap`); STATIC_CAP: the compiled cap alone (the GI probe rays).
STATIC_CAP: Final = -1
CAMERA_CAP: Final = 0
HIT_CAP: Final = 1


@final
class Counts(NamedTuple):
  """How a capped source reads its cap (`make_source`).

  Attributes:
    toggle: STATIC_CAP (the compiled cap alone), CAMERA_CAP or HIT_CAP (the `Toggles` cap read).
    dual: a counted build's: the run-time cap as is, 0 every light.
    run: a tier build's: the run-time cap within the compiled one, where `toggles.RUN_COUNTS` is on.
    switches: the build's run-time switches (`toggles.switches_of`; the bit's `toggles.setting`).
  """

  toggle: int = STATIC_CAP
  dual: bool = False
  run: bool = False
  switches: int = 0

  def reads(self) -> bool:
    """Whether the source reads a run-time cap at all."""
    return self.toggle != STATIC_CAP and (self.dual or self.run)


STATIC: Final = Counts()


def counts_of(f: Features, toggle: int) -> Counts:
  """How the capped sources of build `f` read their cap `toggle` at run time: a counted tier
  build as is (`Features.run_counts`), a build reading `toggles.RUN_COUNTS` within its
  compiled cap, else not."""
  run = toggles.reads(f, toggles.RUN_COUNTS)
  return Counts(toggle=toggle, dual=f.run_counts, run=run, switches=toggles.switches_of(f))


# entries(lit, head) -> the loop's entries after the source's lights (the headlight: 0 or 1);
# is_head(lit, j, last) -> whether entry `j` of a loop over the source's entries first..last-1 is
# the headlight's; light_at(lit, worldid, li, head_dir, head) -> the light of entry `li`;
# with_head(lit, total, head_c) -> a loop's result plus the headlight's term (`make_entries`).
type Entries = Callable[[Lights, wp.vec3], int]
type IsHead = Callable[[Lights, int, int], bool]
type LightAt = Callable[[Lights, int, int, wp.vec3, wp.vec3], Light]
type WithHead = Callable[[Lights, wp.vec3, wp.vec3], wp.vec3]


@final
class HeadEntries(NamedTuple):
  """A light loop's entries past the source's lights (`make_entries`)."""

  entries: Entries
  is_head: IsHead
  light_at: LightAt
  with_head: WithHead


@specialize
def _make_run_cap(cap: int, *, toggle: int, dual: bool, switches: int, bound: int):
  """run_cap(rt, bits2) -> the cap a source of compiled cap `cap` ranks with (`make_source`; not
  STATIC_CAP): the run-time cap of `toggle` (`dual`: as is, 0 every light), else, where the build
  word or switch `toggles.RUN_COUNTS` is on (`switches`, `bound`: `toggles.setting`), that cap
  when it is below `cap`, else `cap`."""
  setting = toggles.setting(switches, bound)

  @wp.func
  def run_cap(
    # In:
    rt: toggles.Toggles,
    bits2: int,
  ) -> int:
    """The cap of the shading point's ranking."""
    k = rt.light_cap
    if wp.static(toggle == HIT_CAP):
      k = rt.hit_light_cap
    if wp.static(dual):
      return k
    if setting(rt.flags, bits2, wp.static(toggles.RUN_COUNTS)):
      if k > 0 and k < wp.static(cap):
        return k
    return wp.static(cap)

  return run_cap


@specialize
def make_entries(*, headlight: bool, bound: int = 0):
  """The entries of a light loop past the source's lights: the camera headlight as one more entry
  (`headlight`, Features.headlight; light id `punctual.HEADLIGHT`, `punctual.light_at`) or none (the
  loop's code is the plain fetch). The loop picks entry j's id: the source's `light_of` unless
  `is_head` (j past `last`). `bound` (Features.bound): the entry reads the build word's headlight
  bit (`toggles.CLASS_HEADLIGHT`), off: the loop is the headlight-free one."""
  gate = toggles.bound_on(bound)

  @wp.func(inline=True)
  def on(
    # Model:
    lit: Lights,
  ) -> bool:
    """Whether the headlight's entry is compiled in and its class bit on."""
    if wp.static(headlight):
      return gate(lit.bits, wp.static(toggles.CLASS_HEADLIGHT))
    return False

  @wp.func(inline=True)
  def entries(
    # Model:
    lit: Lights,
    # In:
    head: wp.vec3,
  ) -> int:
    """1 for the headlight's entry when it is on (`head` nonzero), else 0."""
    if on(lit):
      if wp.length_sq(head) > 0.0:
        return 1
    return 0

  @wp.func(inline=True)
  def is_head(
    # Model:
    lit: Lights,
    # In:
    j: int,
    last: int,
  ) -> bool:
    """Whether entry `j` (of first..last-1 and the `entries` past them) is the headlight's."""
    if on(lit):
      return j >= last
    return False

  @wp.func(inline=True)
  def light_at(
    # Model:
    lit: Lights,
    # In:
    worldid: int,
    li: int,
    head_dir: wp.vec3,
    head: wp.vec3,
  ) -> Light:
    """Light `li` (`punctual.light_at`; without the headlight: `punctual.fetch`)."""
    if on(lit):
      return punctual.light_at(lit, worldid, li, head_dir, head)
    return punctual.fetch(lit, worldid, li)

  @wp.func(inline=True)
  def with_head(
    # Model:
    lit: Lights,
    # In:
    total: wp.vec3,
    head_c: wp.vec3,
  ) -> wp.vec3:
    """`total` plus the headlight's term `head_c` (without the headlight: `total`)."""
    if on(lit):
      return total + head_c
    return total

  return HeadEntries(entries, is_head, light_at, with_head)


def make_source(
  *,
  nlight: int,
  culling: bool,
  cap: int,
  has_spot: bool,
  ies: bool = False,
  counts: Counts = STATIC,
  bound: int = 0,
):
  """The source of a light loop: the cell's lights (`cap` 0: `resolve` zeroes a cap not below the
  light count), else the `cap` strongest of them (`has_spot`: Features.has_spot for the
  cheap estimate; `ies`: Features.ies, profiled lights ranked by their coarse profile's bound and
  their remainder by its azimuthal mean, `_make_ies_estimate`). `counts` (`Counts`): with `toggle`
  CAMERA_CAP / HIT_CAP and `dual` (a counted tier build, `Features.run_counts`)
  `cap` is the capacity, the cap read at run time (`Toggles`), 0 every light of the cell (with the
  light tree, every light of the tree: TREE_WALK); with
  `run` (a tier build reading `toggles.RUN_COUNTS`, `switches`: its run-time switches) a run-time
  cap below `cap` ranks with it where the bit is on (0 or above: `cap`, whose slots then hold
  every light a configuration's cap at or above the scene's light count selects). `bound`
  (Features.bound): the IES ranking, the spot cones of the cheap estimate and the grid's lookup
  read the build word's bits (`toggles.CLASS_IES`, `SCENE_SPOT`, `CLASS_CULLING`)."""
  cell_range, cell_light = make_cell(nlight, culling=culling, bound=bound)
  if cap <= 0:
    return _uncapped(cell_range, cell_light, culling=culling, has_spot=has_spot, ies=ies, bound=bound)
  return _capped(cell_range, cell_light, cap=cap, has_spot=has_spot, ies=ies, counts=counts, bound=bound)


@specialize
def make_exact_test(  # noqa: C901, PLR0915 (specializes grid + BVH exact-cut test)
  *,
  nlight: int,
  culling: bool,
  cap: int,
  has_spot: bool,
  ies: bool = False,
  counts: Counts = STATIC,
  bound: int = 0,
):
  """exact(geo, lit, worldid, li, point, normal): whether the light loop of `make_source`'s
  arguments shades light `li` exactly at (`point`, `normal`): uncapped, every light of the cell
  is (with the light tree every light); capped, `li` is in the cell and fewer than the cap of its
  lights rank strictly above it (the same cheap estimate as `_capped`'s ranking; a tie counts as
  exact), or with the light tree, the same test over the tree's lights. For the reflection
  hits' emissive panels (`reflections.panel_light`): a panel's emission is seen in a mirror
  unless the shading point's exact light term already integrates it. One pass over the cell,
  only where a reflection ray meets a panel light under a cap."""
  cell_range, cell_light = make_cell(nlight, culling=culling, bound=bound)
  estimate = _make_estimate(has_spot=has_spot, bound=bound)
  ies_estimate = _make_ies_estimate(has_spot=has_spot, bound=bound)
  reads = counts.reads()
  run_cap = _make_run_cap(max(cap, 0), toggle=counts.toggle, dual=counts.dual, switches=counts.switches, bound=bound)
  gate = toggles.bound_on(bound)  # the IES class bit (`bound`: Features.bound)

  @wp.func(inline=True)
  def rank_y(
    # Model:
    lit: Lights,
    # In:
    worldid: int,
    li: int,
    point: wp.vec3,
    normal: wp.vec3,
  ) -> float:
    """The ranking luminance of light `li` at the point (`_capped`'s)."""
    if wp.static(ies):
      if gate(lit.bits, wp.static(toggles.CLASS_IES)):
        rank, _e = ies_estimate(lit, worldid, li, point, normal)
        return color.luminance(rank)
    rank, _e = estimate(lit, worldid, li, point, normal)
    return color.luminance(rank)

  @wp.func
  @device_generic
  def exact[G: GeometryFields](  # noqa: C901, PLR0915 (stackless LightBVH + grid exact test)
    # Model:
    geo: G,
    lit: Lights,
    # In:
    worldid: int,
    li: int,
    point: wp.vec3,
    normal: wp.vec3,
  ) -> bool:
    """Whether light `li` is shaded exactly at the point (see `make_exact_test`)."""
    k_cap = int(wp.static(max(cap, 0)))  # pyrefly: ignore[unnecessary-type-conversion]  # a variable (reassigned below), not a constant
    if wp.static(reads):
      k_cap = run_cap(geo.rt, geo.bits2)
    tree = lit.extras.shape[0] > 0 and lit.extras[0].bvh_active != 0
    if tree and k_cap == 0:
      # Uncapped, the loop walks every light of the tree (`_capped`: TREE_WALK).
      return True
    if tree and lit.nlight > wp.static(bvh_lib.RIS_MIN_LIGHTS):
      # A cap through the light tree: whether `li` ranks within the cut's top `k_cap` (matching
      # `_rank_bvh_cut`, which ranks the tree's lights, not a grid cell's).
      y = rank_y(lit, worldid, li, point, normal)
      if y <= 0.0:
        return False
      above = int(0)
      extras = lit.extras[0]
      for di in range(extras.bvh_ndir):
        other = extras.bvh_dir_lights[di]
        if other != li and rank_y(lit, worldid, other, point, normal) > y:
          above += 1
          if above >= k_cap:
            return False
      if extras.bvh_nnode > 0:
        idx = int(0)
        while idx >= 0:
          node = extras.bvh_nodes[idx]
          mn = extras.bvh_miss_next[idx]
          if node.left_or_first < 0:
            first = -(node.left_or_first + 1)
            count = wp.max(node.right_or_count, 1)
            for k in range(count):
              other = extras.bvh_order[first + k]
              if other != li and rank_y(lit, worldid, other, point, normal) > y:
                above += 1
                if above >= k_cap:
                  return False
            idx = mn
            continue
          if node.flux <= 0.0:
            idx = mn
            continue
          center = (node.bounds_min + node.bounds_max) * 0.5
          half = (node.bounds_max - node.bounds_min) * 0.5
          radius = wp.sqrt(wp.length_sq(half))
          to_c = center - point
          dist = wp.sqrt(wp.length_sq(to_c))
          nrange = extras.bvh_node_range[idx]
          max_r = nrange[0]
          if max_r > 0.0 and dist >= max_r + radius:
            idx = mn
            continue
          d_min = wp.max(dist - radius, 0.0)
          min_d2 = wp.max(d_min * d_min, lit.falloff_floor)
          if nrange[1] >= 0.0 and (nrange[2] / min_d2) <= y:
            idx = mn
            continue
          idx = idx + 1
      return True
    cell, first, last, _far = cell_range(lit, worldid, point, normal)
    found = bool(False)
    # A cell within the cap shades every light exactly (`_capped`); past it, only lights of a
    # positive estimate take a slot, ranked until `k_cap` of them rank above `li`.
    ranked = k_cap > 0 and last - first > k_cap
    y = float(0.0)
    if ranked:
      y = rank_y(lit, worldid, li, point, normal)
    above = int(0)
    for j in range(first, last):
      other = cell_light(lit, cell, j)
      if other == li:
        found = True
      elif ranked and above < k_cap:
        if rank_y(lit, worldid, other, point, normal) > y:
          above += 1
    return found and (not ranked or (y > 0.0 and above < k_cap))

  return exact


@wp.func
def grid_free(
  # Model:
  lit: Lights,
  # In:
  worldid: int,
) -> bool:
  """Whether world `worldid` shades without the light grid: none built (`Grid.valid` empty), its
  light row changed since the build (`Grid.valid` 0), or baked far-field members changed power
  after being dropped from per-cell lists. Every point then takes the whole table (`make_cell`)."""
  rows = lit.grid_valid.shape[0] // 2
  if rows == 0:
    return True
  row = worldid % rows
  if lit.grid_valid[row] == 0:
    return True
  return lit.grid_far.shape[0] > 0 and lit.grid_valid[rows + row] == 0


# The factories below are cached: a megakernel builds its camera rays' and its reflection hits'
# sources from the same arguments, and Warp emits one copy per wp.func object (no deduplication).
@specialize
def make_cell(nlight: int, *, culling: bool, bound: int = 0):
  """The point's light-grid entries and entry-to-light lookup (all lights without culling).

  `cell_range(lit, worldid, point, normal)` returns (cell, first, last, the cell's far-field
  irradiance at `normal`, `far_field`); `cell_light(lit, cell, j)` returns its light id. `nlight`:
  the light count compiled in, or RUNTIME_LIGHTS (the light table's, `Lights.nlight`). `bound`
  (Features.bound): the grid's lookup reads the build word's culling bit (`toggles.CLASS_CULLING`).
  """
  table = _table_count(nlight)
  gate = toggles.bound_on(bound)

  @wp.func
  def cell_range(
    # Model:
    lit: Lights,
    # In:
    worldid: wp.int32,
    point: wp.vec3,
    normal: wp.vec3,
  ) -> tuple[int, int, int, wp.vec3]:
    """(cell id, first, last, far-field irradiance): cell -1 the whole light table (entry j is
    light j), -2 a cell without movable lights (entries first..last-1 of `grid_lights`), else the
    cell's static lights then the movable ones (entries 0..last-1, `cell_light`)."""
    zero = wp.vec3(0.0)
    if wp.static(culling):
      if gate(lit.bits, wp.static(toggles.CLASS_CULLING)):
        if grid_free(lit, worldid):
          return -1, 0, table(lit), zero
        q = (point - lit.grid_origin) * lit.grid_inv_cell
        if q[0] < 0.0 or q[1] < 0.0 or q[2] < 0.0:
          return -1, 0, table(lit), zero
        if q[0] >= float(lit.grid_dims[0]) or q[1] >= float(lit.grid_dims[1]) or q[2] >= float(lit.grid_dims[2]):
          return -1, 0, table(lit), zero
        c = punctual.cell_of(lit.grid_origin, lit.grid_inv_cell, lit.grid_dims, point, normal)
        far = far_field(lit, worldid, c, normal)
        # The movable lights: the list after the last cell's (`Grid.start`).
        ncell = lit.grid_dims[0] * lit.grid_dims[1] * lit.grid_dims[2]
        ndynamic = lit.grid_start[ncell + 1] - lit.grid_start[ncell]
        if ndynamic == 0:
          return -2, lit.grid_start[c], lit.grid_start[c + 1], far
        count = lit.grid_start[c + 1] - lit.grid_start[c]
        return c, 0, count + ndynamic, far
    return -1, 0, table(lit), zero

  @wp.func
  def cell_light(
    # Model:
    lit: Lights,
    # In:
    cell: int,
    j: int,
  ) -> int:
    """Light of slot `j`: static cell lights, then the movable list exactly once."""
    if wp.static(culling):
      if gate(lit.bits, wp.static(toggles.CLASS_CULLING)):
        if cell == -2:
          return lit.grid_lights[j]
        if cell >= 0:
          start = lit.grid_start[cell]
          count = lit.grid_start[cell + 1] - start
          if j >= count:
            return lit.grid_lights[lit.grid_start[lit.grid_dims[0] * lit.grid_dims[1] * lit.grid_dims[2]] + j - count]
          return lit.grid_lights[start + j]
    return j

  return cell_range, cell_light


@specialize
def _table_count(nlight: int):
  """count(lit): the light table's entries: `nlight`, a constant, or with RUNTIME_LIGHTS
  `lit.nlight`."""

  @wp.func
  def count(
    # Model:
    lit: Lights,
  ) -> int:
    """The light table's entry count."""
    if wp.static(nlight == RUNTIME_LIGHTS):
      return lit.nlight
    return wp.static(nlight)

  return count


@wp.func
@device_generic
def far_field[L: RichLightFields](
  # Model:
  lit: L,
  # In:
  worldid: int,
  cell: int,
  normal: wp.vec3,
) -> wp.vec3:
  """Irradiance of light-grid cell `cell`'s far field (`grid.Grid.far`) on a surface of
  normal `normal`: its ambient cube, sum of n_i^2 x the luminance on the axis normal of n_i's sign
  (exact on the axis normals: floors, walls, ceilings), in the far field's color; zero without far
  fields or when the world's lights differ from the build's (`Grid.valid`'s second half)."""
  if lit.grid_far.shape[0] == 0:
    return wp.vec3(0.0)
  rows = lit.grid_valid.shape[0] // 2
  if lit.grid_valid[rows + worldid % rows] == 0:
    return wp.vec3(0.0)
  rgb = lit.grid_far[3 * cell]
  y = color.luminance(rgb)
  if y <= 0.0:
    return wp.vec3(0.0)
  pos = lit.grid_far[3 * cell + 1]
  neg = lit.grid_far[3 * cell + 2]
  e = float(0.0)
  for i in range(3):
    e += normal[i] * normal[i] * wp.where(normal[i] > 0.0, pos[i], neg[i])
  return rgb * (e / y)


@wp.func
def no_remainder(
  # In:
  rest: wp.vec3,
  _lobes: Lobes,
) -> wp.vec3:
  """Nothing is left over (uncapped without a light grid: `rest` is zero)."""
  return rest


@wp.func
def lobe_remainder(
  # In:
  rest: wp.vec3,
  lobes: Lobes,
) -> wp.vec3:
  """The irradiance left over (the capped-out lights', the light grid's far field) through the
  diffuse lobe (the coupled diffuse albedo) and the specular one spread over the hemisphere, under
  any coat (`coat_base_scale` + `coat_albedo`) and fuzz (`under_fuzz` + `fuzz_albedo`) layers:
  returned as uniform radiance E x albedo / pi."""
  albedo = lobes.diffuse_color + wp.cw_mul(lobes.spec_albedo, lobes.energy_comp)
  if lobes.coat > 0.0:
    albedo = wp.cw_mul(albedo, material.coat_base_scale(lobes, lobes.coat_nov)) + wp.vec3(lobes.coat_albedo)
  if lobes.fuzz_weight > 0.0:
    albedo = albedo * lobes.under_fuzz + lobes.fuzz_color * (lobes.fuzz_weight * lobes.fuzz_albedo)
  return wp.cw_mul(wp.max(rest, wp.vec3(0.0)), albedo) * brdf.diffuse_lambert()


@wp.func(inline=True)
def _node_cone_culls(
  # In:
  axis_cone: wp.vec3,
  to_c: wp.vec3,
  radius: float,
  dist_sq: float,
  inv_dist: float,
) -> bool:
  """Whether every light in a node sphere `(center, radius)` with encoded emission cone
  `axis_cone` (`len = 0.5 + 0.5 * cos(theta_o)` in `[0.5, 1]`) misses `point`
  (`to_c = center - point`)."""
  ax_sq = wp.length_sq(axis_cone)
  if ax_sq <= 1.0e-8 or dist_sq <= radius * radius:
    return False
  ax_len = wp.sqrt(ax_sq)
  axis = axis_cone / ax_len
  cos_o = wp.clamp(2.0 * ax_len - 1.0, 0.0, 1.0)
  sin_o = wp.sqrt(wp.max(0.0, 1.0 - cos_o * cos_o))
  sin_u = wp.min(radius * inv_dist, 1.0)
  cos_u = wp.sqrt(wp.max(0.0, 1.0 - sin_u * sin_u))
  cos_e = wp.dot(axis, -to_c) * inv_dist
  return cos_e <= cos_o * cos_u - sin_o * sin_u


@wp.func(inline=True)
def _can_collapse_node(
  # Model:
  extras: bvh_lib.LightExtras,
  # In:
  node: bvh_lib.LightBVHNode,
) -> bool:
  """Whether an internal LightBVH node may collapse into `cluster_irradiance`: returns False if
  its orientation cone collapsed to omnidirectional (`length_sq <= 1e-8`) while either child is
  still directional (e.g. a top-level merge of downward IES + omnidirectional lights or diverging
  wallwash subtrees), keeping cone culling tight and preventing upward ceiling bleed."""
  if wp.length_sq(node.axis_cone) > 1.0e-8:
    return True
  l_ch = node.left_or_first
  r_ch = node.right_or_count
  if l_ch >= 0 and wp.length_sq(extras.bvh_nodes[l_ch].axis_cone) > 1.0e-8:
    return False
  if r_ch >= 0 and wp.length_sq(extras.bvh_nodes[r_ch].axis_cone) > 1.0e-8:
    return False
  return True


@specialize
def make_bvh_local_irradiance(  # noqa: C901, PLR0915 (stackless LightBVH Barnes-Hut traversal)
  *,
  has_spot: bool = False,
  ies: bool = False,
  bound: int = 0,
  inv_theta2: float = BVH_PRIMARY_INV_THETA2,
):
  """Returns `_bvh_local_irradiance(lit, worldid, point, normal, profiled) -> (irradiance, n_eval)`
  for O(log N) stackless cone-culled Barnes-Hut local-light irradiance over the Light BVH."""
  estimate = _make_estimate(has_spot=has_spot, bound=bound)
  ies_estimate = _make_ies_estimate(has_spot=has_spot, bound=bound)

  @wp.func
  def _bvh_local_irradiance(
    # Model:
    lit: Lights,
    # In:
    worldid: int,
    point: wp.vec3,
    normal: wp.vec3,
    profiled: bool,
    inst_id: int,
  ) -> tuple[wp.vec3, int]:
    """`(irradiance, n_leaf_evals)` via O(log N) stackless Barnes-Hut over the Light BVH."""
    extras = lit.extras[0]
    if extras.bvh_nnode <= 0:
      return wp.vec3(0.0), 0
    total = wp.vec3(0.0)
    n_eval = int(0)
    back_ok = (lit.bits & wp.static(toggles.CLASS_LAYERS | toggles.CLASS_GLASS)) != 0
    use_link = extras.linking_active != 0 and inst_id >= 0
    can_cluster = (extras.bvh_rgb_exact != 0) and (not use_link)
    theta2 = float(wp.static(inv_theta2))
    idx = int(0)
    while idx >= 0:
      node = extras.bvh_nodes[idx]
      mn = extras.bvh_miss_next[idx]
      if node.left_or_first < 0:
        first = -(node.left_or_first + 1)
        count = wp.max(node.right_or_count, 1)
        for k in range(count):
          li = extras.bvh_order[first + k]
          if use_link and not bvh_lib.light_linked(extras, li, inst_id):
            continue
          if wp.static(ies) and profiled:
            _r, e = ies_estimate(lit, worldid, li, point, normal)
          else:
            _r, e = estimate(lit, worldid, li, point, normal)
          total += e
          n_eval += 1
        idx = mn
        continue
      if node.flux <= 0.0:
        idx = mn
        continue
      center = (node.bounds_min + node.bounds_max) * 0.5
      half = (node.bounds_max - node.bounds_min) * 0.5
      radius_sq = wp.length_sq(half)
      radius = wp.sqrt(radius_sq)
      to_c = center - point
      dist_sq = wp.length_sq(to_c)
      nrange = extras.bvh_node_range[idx]
      max_r = nrange[0]
      if max_r > 0.0:
        lim = max_r + radius
        if dist_sq >= lim * lim:
          idx = mn
          continue
      if not back_ok and dist_sq > radius_sq:
        if wp.dot(normal, to_c) <= -radius:
          idx = mn
          continue
      if dist_sq > radius_sq:
        inv_dist = 1.0 / wp.sqrt(dist_sq)
        if _node_cone_culls(node.axis_cone, to_c, radius, dist_sq, inv_dist):
          idx = mn
          continue
      if (
        can_cluster
        and nrange[1] >= 0.0
        and dist_sq > radius_sq * theta2
        and _can_collapse_node(extras, node)
      ):
        total += bvh_lib.cluster_irradiance(extras, idx, point, normal, lit.falloff_floor)
        idx = mn
        continue
      idx = idx + 1
    return total, n_eval

  return _bvh_local_irradiance


@specialize
def _uncapped(  # stackless LightBVH Barnes-Hut fallback for large light tables
  cell_range: CellRange,
  cell_light: CellLight,
  *,
  culling: bool,
  has_spot: bool = False,
  ies: bool = False,
  bound: int = 0,
) -> Source[int]:
  """Every light of the cell, exactly, and its far field (`culling`; `bound`: Features.bound, the
  far field added with the build word's culling bit on, `Source.far`). When a large scene uses
  the SAOH Light BVH (`nlight > LIGHT_BVH_MIN_LIGHTS`, bypassing the light grid), the sources of
  cap 0 (the GI probes' estimate, the area-shadow pass's survey) evaluate directional lights
  exactly and accumulate all local lights in O(log N) via stackless Barnes-Hut cluster irradiance
  into `rest` instead of looping over 10,000+ lights brute-force; the lighting settings' uncapped
  loops are a counted source's (`_capped`: TREE_WALK), which walks every light."""
  gate = toggles.bound_on(bound)
  _bvh_local_irradiance = make_bvh_local_irradiance(
    has_spot=has_spot, ies=ies, bound=bound, inv_theta2=BVH_PRIMARY_INV_THETA2
  )

  @wp.func
  def far_on(
    # Model:
    lit: Lights,
  ) -> bool:
    """Whether the light grid's lookup or large-scene LightBVH remainder is on."""
    if wp.static(culling):
      if (
        lit.extras.shape[0] > 0
        and lit.extras[0].bvh_active != 0
        and lit.nlight > wp.static(bvh_lib.LIGHT_BVH_MIN_LIGHTS)
      ):
        return True
    return gate(lit.bits, wp.static(toggles.CLASS_CULLING))

  @wp.func
  @device_generic
  def begin_for[G: GeometryFields](
    # Model:
    _geo: G,
    lit: Lights,
    # In:
    worldid: int,
    point: wp.vec3,
    normal: wp.vec3,
    inst_id: int,
  ) -> tuple[int, int, int, wp.vec3]:
    """(cell id, the cell's [first, last), its far field), filtered by `light_linked`."""
    if wp.static(culling):
      if (
        lit.extras.shape[0] > 0
        and lit.extras[0].bvh_active != 0
        and lit.nlight > wp.static(bvh_lib.LIGHT_BVH_MIN_LIGHTS)
      ):
        extras = lit.extras[0]
        profiled = bool(False)
        if wp.static(ies):
          profiled = gate(lit.bits, wp.static(toggles.CLASS_IES))
        local_e, _n_eval = _bvh_local_irradiance(lit, worldid, point, normal, profiled, inst_id)
        return -3, 0, extras.bvh_ndir, local_e
    cell, first, last, far = cell_range(lit, worldid, point, normal)
    return cell, first, last, far

  @wp.func
  @device_generic
  def begin[G: GeometryFields](
    # Model:
    geo: G,
    lit: Lights,
    # In:
    worldid: int,
    point: wp.vec3,
    normal: wp.vec3,
  ) -> tuple[int, int, int, wp.vec3]:
    """(cell id, the cell's [first, last), its far field)."""
    return begin_for(geo, lit, worldid, point, normal, -1)

  @wp.func
  def light_of(
    # Model:
    lit: Lights,
    # In:
    slots: int,
    j: int,
  ) -> int:
    """Light of cell entry `j` (`slots == -3`: LightBVH directional light `j`)."""
    if wp.static(culling):
      if slots == -3:
        return lit.extras[0].bvh_dir_lights[j]
    return cell_light(lit, slots, j)

  return Source(
    begin=begin,
    light_of=light_of,
    remainder=lobe_remainder if culling else no_remainder,
    capped=False,
    rest=culling,
    far=far_on,
    begin_for=begin_for,
  )


@specialize
def _make_estimate(*, has_spot: bool, bound: int):
  """estimate(lit, worldid, li, point, normal) -> `(ranking irradiance, front remainder irradiance)`
  that ranks the lights of `_capped`, from the lights' hot records (`punctual.LightHot`; `bound`:
  Features.bound, the spot cones' bit).

  Back-lit lights (`nol < 0`) keep `remainder = 0` (no back-side leak on opaque surfaces) while
  receiving a small positive ranking weight (`1e-4 * (-nol)`) so thin-walled foliage and wrapped
  cloth still select the strongest back-lit lights instead of dropping them as zero."""
  gate = toggles.bound_on(bound)

  @wp.func
  def estimate(
    # Model:
    lit: Lights,
    # In:
    worldid: int,
    li: int,
    point: wp.vec3,
    normal: wp.vec3,
  ) -> tuple[wp.vec3, wp.vec3]:
    """`(ranking irradiance, front-hemisphere remainder irradiance)` of light `li`."""
    hot = punctual.fetch_hot(lit, worldid, li)
    # Evaluated whatever the active bit (selected after): no branch between the record's loads.
    spotted = False
    if wp.static(has_spot):
      spotted = gate(lit.bits, wp.static(toggles.SCENE_SPOT))
    l, _dist, scale = punctual.eval_hot(lit, worldid, li, hot, spotted, point)
    active = (hot.flags & wp.static(punctual.HOT_ACTIVE)) != 0
    nol = wp.dot(normal, l)
    front_e = wp.where(active, scale * wp.max(nol, 0.0), wp.vec3(0.0))
    back_ok = (lit.bits & wp.static(toggles.CLASS_LAYERS | toggles.CLASS_GLASS)) != 0
    rank_cos = wp.where(nol > 0.0, nol, wp.where(back_ok, -nol * 1.0e-4, 0.0))
    rank_e = wp.where(active, scale * rank_cos, wp.vec3(0.0))
    return rank_e, front_e

  return estimate


@specialize
def _make_ies_estimate(*, has_spot: bool, bound: int):
  """estimate(lit, worldid, li, point, normal) -> (ranking irradiance, remainder irradiance) of
  `_capped` with IES profiles: the hot record's estimate times the light's coarse profile toward
  the point (`ies.coarse`: a bound of the profile for the ranking, never below it, and its
  azimuthal mean for the remainder), not the exact profile (acos, atan2 and four loads per cell
  light): the exact set evaluates it exactly. `bound`: Features.bound (the spot cones' bit)."""
  gate = toggles.bound_on(bound)

  @wp.func(inline=True)
  def estimate(
    # Model:
    lit: Lights,
    # In:
    worldid: int,
    li: int,
    point: wp.vec3,
    normal: wp.vec3,
  ) -> tuple[wp.vec3, wp.vec3]:
    """`(ranking, front remainder)` unshadowed irradiance of light `li` (IES-weighted)."""
    hot = punctual.fetch_hot(lit, worldid, li)
    spotted = False
    if wp.static(has_spot):
      spotted = gate(lit.bits, wp.static(toggles.SCENE_SPOT))
    l, _dist, scale = punctual.eval_hot(lit, worldid, li, hot, spotted, point)
    active = (hot.flags & wp.static(punctual.HOT_ACTIVE)) != 0
    nol = wp.dot(normal, l)
    front_e = wp.where(active, scale * wp.max(nol, 0.0), wp.vec3(0.0))
    back_ok = (lit.bits & wp.static(toggles.CLASS_LAYERS | toggles.CLASS_GLASS)) != 0
    rank_cos = wp.where(nol > 0.0, nol, wp.where(back_ok, -nol * 1.0e-4, 0.0))
    rank_e = wp.where(active, scale * rank_cos, wp.vec3(0.0))
    instance = hot.flags >> wp.static(punctual.HOT_IES_SHIFT)
    # A tube's nadir is not in the hot record: its peak bounds it (and estimates its remainder).
    if instance == 0 or (hot.flags & wp.static(punctual.HOT_TYPE_MASK)) == wp.static(punctual.LIGHT_TUBE):
      return rank_e, front_e
    w = ies_lib.coarse(lit.ies, instance, wp.dot(-l, hot.dir))
    return rank_e * w[0], front_e * w[1]

  return estimate


@specialize
def _capped[N: int](  # noqa: C901, PLR0915  # the IES ranking and the run-time cap are compile-time branches
  cell_range: CellRange,
  cell_light: CellLight,
  *,
  cap: N,
  has_spot: bool,
  ies: bool = False,
  counts: Counts = STATIC,
  bound: int = 0,
) -> Source[wp.Vector[int, N]]:
  """The `cap` strongest lights of the cell by cheap irradiance, the rest diffuse (a cell within the
  cap: every light, in order, as uncapped). `counts` (`make_source`): at most `cap`, the run-time
  cap's strongest (slots past it never take a light); `dual`: every light of the cell at a run-time
  cap 0 (the slots then hold the cell, `Ids[cap]`, and `top[0]` is -1), with the light tree every
  light of the tree (`Ids[cap]` TREE_WALK). With the light tree a cap ranks through its cut
  (`_rank_bvh_cut`)."""
  dual, reads = counts.dual, counts.reads()
  is_reflection = counts.toggle == HIT_CAP
  run_cap = _make_run_cap(cap, toggle=counts.toggle, dual=dual, switches=counts.switches, bound=bound)
  gate = toggles.bound_on(bound)  # the IES class bit (`bound`: Features.bound)
  Ids = wp.types.vector(length=cap + 1 if dual else cap, dtype=int)
  Lums = wp.types.vector(length=cap, dtype=float)
  estimate = _make_estimate(has_spot=has_spot, bound=bound)
  ies_estimate = _make_ies_estimate(has_spot=has_spot, bound=bound)

  @wp.func
  def rank_light(
    # Model:
    lit: Lights,
    # In:
    worldid: int,
    li: int,
    point: wp.vec3,
    normal: wp.vec3,
    profiled: bool,
  ) -> tuple[float, wp.vec3]:
    """`(ranking luminance, remainder irradiance)` for light `li`."""
    if profiled:
      rank, e = ies_estimate(lit, worldid, li, point, normal)
      return color.luminance(rank), e
    rank, e = estimate(lit, worldid, li, point, normal)
    return color.luminance(rank), e

  @wp.func
  @concrete(
    top=Ids,
    top_y=Lums,
    top_r=Lums,
    top_g=Lums,
    top_b=Lums,
    **{"return": tuple[Ids, Lums, Lums, Lums, Lums, int, float]},
  )
  def insert_top[M: int](
    # In:
    top: wp.Vector[int, M],
    top_y: wp.Vector[float, N],
    top_r: wp.Vector[float, N],
    top_g: wp.Vector[float, N],
    top_b: wp.Vector[float, N],
    weakest: int,
    li: int,
    y: float,
    e: wp.vec3,
  ) -> tuple[
    wp.Vector[int, M],
    wp.Vector[float, N],
    wp.Vector[float, N],
    wp.Vector[float, N],
    wp.Vector[float, N],
    int,
    float,
  ]:
    """Replaces slot `weakest` with `(li, y, e)` and finds the new weakest slot and luminance."""
    for k in range(wp.static(cap)):
      if k == weakest:
        top_y[k] = y
        top[k] = li
        top_r[k] = e[0]
        top_g[k] = e[1]
        top_b[k] = e[2]
    next_weak = int(0)
    next_y = top_y[0]
    for k in range(1, wp.static(cap)):
      if top_y[k] < next_y:
        next_weak = k
        next_y = top_y[k]
    return top, top_y, top_r, top_g, top_b, next_weak, next_y

  @wp.func
  @concrete(**{"return": tuple[Ids, int, wp.vec3, int]})
  def _rank_bvh_cut(  # noqa: C901, PLR0915  # stackless Barnes-Hut LightBVH cut (0 B .local)
    # Model:
    lit: Lights,
    # In:
    worldid: int,
    k_cap: int,
    point: wp.vec3,
    normal: wp.vec3,
    profiled: bool,
    inst_id: int,
  ) -> tuple[wp.Vector[int, N], int, wp.vec3, int]:
    """Deterministic stackless Barnes-Hut / Lightcuts traversal over the pre-order Light BVH
    (`nlight > RIS_MIN_LIGHTS`): selects exact top-`k_cap` near lights and accumulates all
    remaining lights smoothly via analytic cluster irradiance (0 noise, 0 B `.local`)."""
    top = Ids(-1)
    top_y = Lums(0.0)
    top_r, top_g, top_b = Lums(0.0), Lums(0.0), Lums(0.0)
    weakest = int(0)
    weak_y = float(0.0)
    k_eff = wp.clamp(k_cap, 1, wp.static(cap))
    if wp.static(reads):
      for k in range(1, wp.static(cap)):
        if k >= k_eff:
          top_y[k] = 3.4e38
    extras = lit.extras[0]
    use_link = extras.linking_active != 0 and inst_id >= 0
    total = wp.vec3(0.0)
    n_cheap = int(0)
    for di in range(extras.bvh_ndir):
      li = extras.bvh_dir_lights[di]
      if use_link and not bvh_lib.light_linked(extras, li, inst_id):
        continue
      y, e = rank_light(lit, worldid, li, point, normal, profiled)
      n_cheap += 1
      if y > 0.0:
        total += e
        if y > weak_y:
          top, top_y, top_r, top_g, top_b, weakest, weak_y = insert_top(top, top_y, top_r, top_g, top_b, weakest, li, y, e)

    if extras.bvh_nnode > 0:
      # 1. Greedy O(log N) descent to the highest-importance leaf to seed `weak_y` immediately
      #    before the stackless pass so distant clusters collapse on first touch.
      seed_leaf = int(0)
      for _depth in range(wp.static(bvh_lib._MAX_DEPTH)):
        snode = extras.bvh_nodes[seed_leaf]
        if snode.left_or_first < 0:
          break
        l_ch = snode.left_or_first
        r_ch = snode.right_or_count
        if l_ch == r_ch:
          seed_leaf = l_ch
        else:
          wl = bvh_lib._node_importance(extras.bvh_nodes[l_ch], point, normal)
          wr = bvh_lib._node_importance(extras.bvh_nodes[r_ch], point, normal)
          seed_leaf = wp.where(wl >= wr, l_ch, r_ch)

      sleaf = extras.bvh_nodes[seed_leaf]
      if sleaf.left_or_first < 0:
        s_first = -(sleaf.left_or_first + 1)
        s_count = wp.max(sleaf.right_or_count, 1)
        for k in range(s_count):
          li = extras.bvh_order[s_first + k]
          if use_link and not bvh_lib.light_linked(extras, li, inst_id):
            continue
          y, e = rank_light(lit, worldid, li, point, normal, profiled)
          n_cheap += 1
          if y > 0.0:
            total += e
            if y > weak_y:
              top, top_y, top_r, top_g, top_b, weakest, weak_y = insert_top(top, top_y, top_r, top_g, top_b, weakest, li, y, e)
      else:
        seed_leaf = -1

      # 2. Single stackless pre-order pass using `bvh_miss_next` (0 stack array, 0 B .local).
      #    Ancestors of `seed_leaf` never collapse (preventing double-counting); `seed_leaf` itself
      #    is skipped when encountered. Every light is partitioned exactly once.
      back_ok = (lit.bits & wp.static(toggles.CLASS_LAYERS | toggles.CLASS_GLASS)) != 0
      can_cluster = (extras.bvh_rgb_exact != 0) and (not use_link)
      inv_theta2 = float(wp.static(BVH_REFLECTION_INV_THETA2 if is_reflection else BVH_PRIMARY_INV_THETA2))
      if wp.static(is_reflection):
        leaf_budget = wp.where(k_eff <= 2, 6, wp.where(k_eff <= 4, 10, 16))
      else:
        leaf_budget = wp.where(k_eff <= 2, 16, wp.where(k_eff <= 4, 32, 48))
      tie_mult = float(wp.static(2.0 if is_reflection else 1.25))
      n_leaf_evals = int(0)
      idx = int(0)
      while idx >= 0:
        if idx == seed_leaf:
          idx = extras.bvh_miss_next[idx]
          continue
        node = extras.bvh_nodes[idx]
        mn = extras.bvh_miss_next[idx]
        if node.left_or_first < 0:
          first = -(node.left_or_first + 1)
          count = wp.max(node.right_or_count, 1)
          for k in range(count):
            li = extras.bvh_order[first + k]
            if use_link and not bvh_lib.light_linked(extras, li, inst_id):
              continue
            y, e = rank_light(lit, worldid, li, point, normal, profiled)
            n_cheap += 1
            n_leaf_evals += 1
            if y > 0.0:
              total += e
              if y > weak_y:
                top, top_y, top_r, top_g, top_b, weakest, weak_y = insert_top(
                  top, top_y, top_r, top_g, top_b, weakest, li, y, e
                )
          idx = mn
          continue

        if node.flux <= 0.0:
          idx = mn
          continue

        contains_seed = seed_leaf >= 0 and idx <= seed_leaf and (mn < 0 or seed_leaf < mn)
        if not contains_seed:
          center = (node.bounds_min + node.bounds_max) * 0.5
          half = (node.bounds_max - node.bounds_min) * 0.5
          radius_sq = wp.length_sq(half)
          radius = wp.sqrt(radius_sq)
          to_c = center - point
          dist_sq = wp.length_sq(to_c)
          nrange = extras.bvh_node_range[idx]
          max_r = nrange[0]
          if max_r > 0.0:
            lim = max_r + radius
            if dist_sq >= lim * lim:
              idx = mn
              continue
          if not back_ok and dist_sq > radius_sq:
            if wp.dot(normal, to_c) <= -radius:
              idx = mn
              continue
          dist = wp.sqrt(dist_sq)
          inv_dist = 1.0 / wp.max(dist, 1.0e-12)
          if _node_cone_culls(node.axis_cone, to_c, radius, dist_sq, inv_dist):
            idx = mn
            continue
          if (
            can_cluster
            and nrange[1] >= 0.0
            and dist_sq > radius_sq * inv_theta2
            and _can_collapse_node(extras, node)
          ):
            d_min = wp.max(dist - radius, 0.0)
            min_d2 = wp.max(d_min * d_min, lit.falloff_floor)
            cos_surf_max = float(1.0)
            if not back_ok and dist_sq > radius_sq:
              sin_u = wp.min(radius * inv_dist, 1.0)
              cos_u = wp.sqrt(wp.max(0.0, 1.0 - sin_u * sin_u))
              cos_i = wp.dot(normal, to_c) * inv_dist
              if cos_i < cos_u:
                sin_i = wp.sqrt(wp.max(0.0, 1.0 - cos_i * cos_i))
                cos_surf_max = wp.max(0.0, cos_i * cos_u + sin_i * sin_u)
            max_y = (nrange[2] * cos_surf_max) / min_d2
            # Exact symmetric collapse when no light in cluster can beat `weak_y`; soft tie-break
            # valve only when `weak_y > 0` and cluster bound is close to `weak_y` (never starves
            # bright right-subtree lights).
            collapse = max_y <= weak_y or (weak_y > 0.0 and n_leaf_evals >= leaf_budget and max_y <= weak_y * tie_mult)
            if collapse:
              total += bvh_lib.cluster_irradiance(extras, idx, point, normal, lit.falloff_floor)
              idx = mn
              continue
        idx = idx + 1

    n = int(0)
    top_sum = wp.vec3(0.0)
    for k in range(wp.static(cap)):
      if top[k] >= 0:
        top_sum += wp.vec3(top_r[k], top_g[k], top_b[k])
        n += 1
    rem = wp.max(total - top_sum, wp.vec3(0.0))
    return top, n, rem, n_cheap  # pyrefly: ignore[bad-return]  # a dual source: cap + 1 slots

  @wp.func
  @concrete(**{"return": tuple[Ids, int, wp.vec3, int]})
  def _rank_capped(
    # Model:
    lit: Lights,
    # In:
    worldid: int,
    cell: int,
    first: int,
    last: int,
    k_cap: int,
    far: wp.vec3,
    point: wp.vec3,
    normal: wp.vec3,
    profiled: bool,
    inst_id: int,
  ) -> tuple[wp.Vector[int, N], int, wp.vec3, int]:
    """Out-of-line capped light ranking + deterministic Light-BVH cut dispatch (isolates the
    80-reg `Lums` arrays from the hot uncapped path)."""
    if lit.extras.shape[0] > 0 and lit.extras[0].bvh_active != 0 and lit.nlight > wp.static(bvh_lib.RIS_MIN_LIGHTS):
      return _rank_bvh_cut(lit, worldid, k_cap, point, normal, profiled, inst_id)
    top = Ids(-1)
    top_y = Lums(0.0)
    top_r, top_g, top_b = Lums(0.0), Lums(0.0), Lums(0.0)
    weakest = int(0)
    weak_y = float(0.0)
    total = far
    use_link = lit.extras.shape[0] > 0 and lit.extras[0].linking_active != 0 and inst_id >= 0
    if wp.static(reads):
      for k in range(1, wp.static(cap)):
        if k >= k_cap:
          top_y[k] = 3.4e38
    for j in range(first, last):
      li = cell_light(lit, cell, j)
      if use_link and not bvh_lib.light_linked(lit.extras[0], li, inst_id):
        continue
      y, e = rank_light(lit, worldid, li, point, normal, profiled)
      if y > 0.0:
        total += e
        if y > weak_y:
          top, top_y, top_r, top_g, top_b, weakest, weak_y = insert_top(top, top_y, top_r, top_g, top_b, weakest, li, y, e)
    n = int(0)
    for k in range(wp.static(cap)):
      if top[k] >= 0:
        total -= wp.vec3(top_r[k], top_g[k], top_b[k])
        n += 1
    return top, n, total, last - first  # pyrefly: ignore[bad-return]  # a dual source: cap + 1 slots

  @wp.func
  @device_generic
  @concrete(**{"return": tuple[Ids, int, int, wp.vec3]})
  def begin_for[G: GeometryFields](
    # Model:
    geo: G,
    lit: Lights,
    # In:
    worldid: int,
    point: wp.vec3,
    normal: wp.vec3,
    inst_id: int,
  ) -> tuple[wp.Vector[int, N], int, int, wp.vec3]:
    """(slots' light ids, 0, occupied slots, remainder irradiance), filtered by `light_linked`; a
    dual source at run-time cap 0: (its entries' marker, first, last, the far field), every light
    of the cell exactly, or with the light tree every light of the tree (TREE_WALK)."""
    top = Ids(-1)
    k_cap = int(wp.static(cap))
    if wp.static(reads):
      k_cap = run_cap(geo.rt, geo.bits2)
    tree = lit.extras.shape[0] > 0 and lit.extras[0].bvh_active != 0
    if wp.static(dual):
      if k_cap == 0 and tree:
        # Uncapped with the light tree (which replaces the grid: no far field): each light of the
        # tree once, exactly, with its own shadow rays; never a cut into the slots.
        top[wp.static(cap)] = wp.static(TREE_WALK)
        return top, 0, bvh_lib.tree_entries(lit.extras[0]), wp.vec3(0.0)  # pyrefly: ignore[bad-return]  # a dual source: cap + 1 slots
    if tree and k_cap > 0 and lit.nlight > wp.static(bvh_lib.RIS_MIN_LIGHTS):
      # A cap through the light tree: its deterministic Barnes-Hut cut over every light (bypassing
      # light-grid cells and far fields: no grid seams, no double counting).
      profiled = bool(False)
      if wp.static(ies):
        profiled = gate(lit.bits, wp.static(toggles.CLASS_IES))
      top, n, rem, _n_cheap = _rank_bvh_cut(lit, worldid, k_cap, point, normal, profiled, inst_id)
      if wp.static(dual):
        top[wp.static(cap)] = wp.static(CAPPED_SLOTS)
      return top, 0, n, rem
    cell, first, last, far = cell_range(lit, worldid, point, normal)
    if wp.static(dual):
      if k_cap == 0:
        top[wp.static(cap)] = cell
        return top, first, last, far  # pyrefly: ignore[bad-return]  # a dual source: cap + 1 slots
    if last - first <= k_cap:
      n = last - first
      for k in range(wp.static(cap)):
        if k < n:
          top[k] = cell_light(lit, cell, first + k)
      if wp.static(dual):
        top[wp.static(cap)] = wp.static(CAPPED_SLOTS)
      return top, 0, n, far  # pyrefly: ignore[bad-return]  # a dual source: cap + 1 slots
    profiled = bool(False)
    if wp.static(ies):
      profiled = gate(lit.bits, wp.static(toggles.CLASS_IES))
    top, n, rem, _n_cheap = _rank_capped(lit, worldid, cell, first, last, k_cap, far, point, normal, profiled, inst_id)
    if wp.static(dual):
      top[wp.static(cap)] = wp.static(CAPPED_SLOTS)
    return top, 0, n, rem

  @wp.func
  @device_generic
  @concrete(**{"return": tuple[Ids, int, int, wp.vec3]})
  def begin[G: GeometryFields](
    # Model:
    geo: G,
    lit: Lights,
    # In:
    worldid: int,
    point: wp.vec3,
    normal: wp.vec3,
  ) -> tuple[wp.Vector[int, N], int, int, wp.vec3]:
    """(the slots' light ids, 0, occupied slots, the others' estimated irradiance)."""
    return begin_for(geo, lit, worldid, point, normal, -1)

  @wp.func
  @device_generic
  @concrete(slots=Ids)
  def light_of(
    # Model:
    lit: Lights,
    # In:
    slots: wp.Vector[int, N],
    j: int,
  ) -> int:
    """Light of slot `j` (picked by constant indices, as `begin`'s; a dual source at cap 0: cell
    entry `j`, or entry `j` of the walk over the light tree)."""
    if wp.static(dual):
      marker = slots[wp.static(cap)]
      if marker == wp.static(TREE_WALK):
        return bvh_lib.tree_light(lit.extras[0], j)
      if marker != wp.static(CAPPED_SLOTS):
        return cell_light(lit, marker, j)
    li = slots[0]
    for i in range(1, wp.static(cap)):
      if j == i:
        li = slots[i]
    return li

  @wp.func
  @concrete(slots=Ids)
  def is_capped(
    # In:
    slots: wp.Vector[int, N],
  ) -> bool:
    """Whether the slots hold the strongest lights (else every light of the cell or of the light
    tree, or none)."""
    return slots[wp.static(cap)] == wp.static(CAPPED_SLOTS)

  return Source(
    begin=begin,
    light_of=light_of,
    remainder=lobe_remainder,
    capped=True,
    rest=True,
    dual=dual,
    is_capped=is_capped if dual else None,
    begin_for=begin_for,
  )
