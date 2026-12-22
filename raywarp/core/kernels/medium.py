"""Homogeneous participating media on the device: the medium table, the closed shells that bound
them, each ray's priority stack of the shells it is inside, the Henyey-Greenstein phase function
and free-flight sampling (PBRT v4, Volume Scattering Integrators; Phase Functions).

Medium rows (`MediumTable`): one per material (the medium inside a closed solid of that material,
`pipeline/upload/media.py`) and the world's last (the medium outside every shell; zero for
vacuum). Coefficients are per metre: absorption `sigma_a`, scattering `sigma_s`, emitted radiance
per metre `emission`, the Henyey-Greenstein asymmetry `g`, the refraction index `ior` and the
nesting `priority`.

Shells (`Shells`): a closed, consistently wound component of one source object's surface (its
instances split by material share it), numbered at upload. A hit names its shell by its instance
and, for meshes, its face (`shell_of`).

Stack (`MediumStack`): each ray lane keeps the shells it is inside, slot by slot (shell, medium
row) with the leaf it entered through and the refraction index it entered with (S slots, S the
shell count of one world: a ray is inside each shell at most once), its size apart. The entries
live in a flat word pool at a runtime base and lane count, so a pool resized for another lane
count keeps the same arrays (a recorded CUDA graph replays unchanged). Entries are
kept in ascending (priority, entry order): the top (size - 1) is the medium the ray travels in,
the world's when empty. Entering a shell inserts it above every entry
of lower or equal priority; leaving one removes it by shell id wherever it is. An interface is
real (refracts, reflects) only where the top medium changes: entering a lower-priority shell, or
leaving one that is not on top, changes nothing along the ray.
"""

from __future__ import annotations

import math
from typing import Final

import warp as wp

from raywarp.core.kernels.abi.rays import GeometryFields
from raywarp.core.kernels.abi.tables import batched
from raywarp.core.kernels.generic import device_generic

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Asymmetry from which a Henyey-Greenstein lobe is sampled as a direction delta (|g| = 1 limits).
DELTA_ASYMMETRY: Final = 1.0 - 1.0e-4
# Asymmetry below which the isotropic sampling formula is used (the HG inversion divides by g).
ISOTROPIC_ASYMMETRY: Final = 1.0e-3
# Extinction below which a channel is treated as clear in the truncated free-flight sampling.
CLEAR_SIGMA: Final = 1.0e-9
# The largest float32 below 1: the top of a stratified draw.
BELOW_ONE: Final = 1.0 - 2.0**-24
_INV_4PI: Final = 1.0 / (4.0 * math.pi)
_TWO_PI: Final = 2.0 * math.pi
# A stack entry's words: the encoded shell/entry-instance pair, medium row, leaf and entry IOR.
ENTRY_WORDS: Final = 4
_ENTRY: Final = 0
_MEDIUM: Final = 1
_LEAF: Final = 2
_IOR: Final = 3
# The error words (`MediaView.error`, `report`): code, world, pixel, sample, leaf, shell, event
# count, the queue lane, the submission the first failure came in (latched from ERROR_FRAME, the
# count of submitted frames: `transport.count_frame`).
ERROR_WORDS: Final = 10
ERROR_CODE: Final = 0
ERROR_WORLD: Final = 1
ERROR_PIXEL: Final = 2
ERROR_SAMPLE: Final = 3
ERROR_LEAF: Final = 4
ERROR_SHELL: Final = 5
ERROR_COUNT: Final = 6
ERROR_LANE: Final = 7
ERROR_SEQUENCE: Final = 8
ERROR_FRAME: Final = 9
# Error codes: a path crossed more boundary events than `MediaView.guard`, a branching tree more
# continuation events than its own limit, a shadow ray more than the guard, a branching tree
# needed more pending parents than one lane of the transport's budget holds (the count: the depth
# it needed).
ERROR_PATH_EVENTS: Final = 1
ERROR_TREE_EVENTS: Final = 2
ERROR_SHADOW_EVENTS: Final = 3
ERROR_PENDING_DEPTH: Final = 4
ERROR_ENTRY_IDENTITY: Final = 5


@wp.struct
class MediumTable:
  """Per-medium coefficients (module doc); rows: materials, then the world's (`world`).

  Attributes:
    sigma_a: (M,) absorption [1/m] (inf: a channel absorbed at once).
    sigma_s: (M,) scattering [1/m].
    emission: (M,) emitted radiance per metre.
    g: (M,) Henyey-Greenstein asymmetry.
    ior: (M,) refraction index; <= 0 for a material that bounds no medium (its surface is no
      shell's, in a world that gives a shell such a material).
    priority: (M,) nesting priority (higher stays on top).
    world: the world medium's row.
    specular_ior: (1 or nworld, materials) each world's `specular_ior` of the material rows (the
      frame's table, `row_ior`; (1, 0) outside a frame).
  """

  sigma_a: wp.array1d[wp.vec3]
  sigma_s: wp.array1d[wp.vec3]
  emission: wp.array1d[wp.vec3]
  g: wp.array1d[wp.float32]
  ior: wp.array1d[wp.float32]
  priority: wp.array1d[wp.int32]
  world: wp.int32
  specular_ior: wp.array2d[wp.float32]


@wp.struct
class Shells:
  """The closed shells of the scene (module doc).

  Attributes:
    instance_shell: (n,) the first shell id of an instance's object (-1: bounds no medium).
    instance_faces: (n,) where an instance's face components start in `face_component` (-1: one
      component, the instance's first shell).
    face_component: per face, its component within the object's shells.
    flip: (S,) -1 for a shell wound inward (its geometric normals point inside), else 1.
    owner: (S,) the instance a shell's medium receives light as (light linking inside the shell).
    entry_pairs: (P, 2) sorted (shell, entry instance) pairs other than the shell's owner.
    count: S, the stack capacity of a ray.
  """

  instance_shell: wp.array1d[wp.int32]
  instance_faces: wp.array1d[wp.int32]
  face_component: wp.array1d[wp.int32]
  flip: wp.array1d[wp.int32]
  owner: wp.array1d[wp.int32]
  entry_pairs: wp.array2d[wp.int32]
  count: wp.int32


@wp.func
def shell_of(
  # Model:
  shells: Shells,
  # In:
  instance: int,
  face: int,
) -> int:
  """The shell a hit of instance `instance` (mesh face `face`, -1 for a primitive) lies on, -1 for
  none."""
  if instance < 0 or instance >= shells.instance_shell.shape[0]:
    return -1
  first = shells.instance_shell[instance]
  if first < 0:
    return -1
  base = shells.instance_faces[instance]
  if base < 0 or face < 0:
    return first
  if face >= shells.face_component.shape[0] - base:
    return -1
  component = shells.face_component[base + face]
  if component < 0:
    return -1
  return first + component


@wp.func(inline=True)
def entry_pair(shells: Shells, entry: int) -> wp.vec2i:
  """The shell and actual entrance instance of an encoded entry, (-1, -1) for no entry."""
  if entry < 0:
    return wp.vec2i(-1, -1)
  if entry < shells.count:
    return wp.vec2i(entry, shells.owner[entry])
  row = entry - shells.count
  if row < shells.entry_pairs.shape[0]:
    return wp.vec2i(shells.entry_pairs[row, 0], shells.entry_pairs[row, 1])
  return wp.vec2i(-1, -1)


@wp.func
def entry_code(shells: Shells, shell: int, gi: int) -> int:
  """The stable code of a shell and its actual entrance instance (-1 if not a valid pair)."""
  if shell < 0 or shell >= shells.count or gi < 0 or gi >= shells.instance_shell.shape[0]:
    return -1
  if gi == shells.owner[shell]:
    return shell
  first = int(0)
  last = shells.entry_pairs.shape[0]
  while first < last:
    mid = first + (last - first) // 2
    s = shells.entry_pairs[mid, 0]
    instance = shells.entry_pairs[mid, 1]
    if s == shell and instance == gi:
      return shells.count + mid
    if s < shell or (s == shell and instance < gi):
      first = mid + 1
    else:
      last = mid
  return -1


@wp.func
def entering(
  # Model:
  shells: Shells,
  # In:
  shell: int,
  normal: wp.vec3,
  direction: wp.vec3,
) -> bool:
  """Whether a ray along `direction` hitting shell `shell` (geometric normal `normal`) enters it."""
  side = wp.dot(normal, direction) * float(shells.flip[shell])
  return side < 0.0


@wp.struct
class MediumStack:
  """Every lane's stack of the shells it is inside (module doc): slot i of lane q is the
  ENTRY_WORDS words at `base + ENTRY_WORDS * (i * lanes + q)` of `words`, its shell, its medium
  row, the material graph leaf it was entered through (-1: a material without a graph) and the
  refraction index it was entered with (`reals`: the same memory as floats). The four move
  together; a lane's size is kept apart (`make_stack`)."""

  words: wp.array1d[wp.int32]
  reals: wp.array1d[wp.float32]
  base: wp.int32
  lanes: wp.int32


def make_stack(words: wp.array, base: int, lanes: int) -> MediumStack:
  """The stacks of `lanes` lanes in the int32 pool `words` from word `base` on (S slots take
  ENTRY_WORDS * S * lanes words)."""
  stack = MediumStack()
  stack.words, stack.reals = words, words.view(wp.float32)
  stack.base, stack.lanes = base, lanes
  return stack


@wp.func
def _entry(
  # Model:
  stack: MediumStack,
  # In:
  slot: int,
  lane: int,
) -> int:
  """The first word of entry `slot` of lane `lane`."""
  return stack.base + wp.static(ENTRY_WORDS) * (slot * stack.lanes + lane)


@wp.func(inline=True)
def slot_entry(stack: MediumStack, slot: int, lane: int) -> int:
  """The encoded shell and entrance instance of a slot."""
  return stack.words[_entry(stack, slot, lane) + wp.static(_ENTRY)]


@wp.func(inline=True)
def set_slot_entry(stack: MediumStack, slot: int, lane: int, entry: int):
  """Sets a slot's previously validated entrance without rewriting its material or index."""
  stack.words[_entry(stack, slot, lane) + wp.static(_ENTRY)] = entry


@wp.func
def top_medium(
  # Model:
  table: MediumTable,
  stack: MediumStack,
  # In:
  size: int,
  lane: int,
) -> int:
  """The medium row lane `lane` travels in: its stack's top, the world's when empty."""
  if size <= 0:
    return table.world
  return stack.words[_entry(stack, size - 1, lane) + wp.static(_MEDIUM)]


@wp.func
def top_shell(
  # Model:
  shells: Shells,
  stack: MediumStack,
  # In:
  size: int,
  lane: int,
) -> int:
  """The shell on top of lane `lane`'s stack (-1 when empty: the world's medium)."""
  if size <= 0:
    return -1
  return entry_pair(shells, slot_entry(stack, size - 1, lane))[0]


@wp.func
def row_ior(
  # Model:
  table: MediumTable,
  # In:
  worldid: int,
  row: int,
) -> float:
  """The refraction index of medium row `row` in world `worldid`: a material row's current
  `specular_ior` (`MediumTable.specular_ior`), the world's own."""
  if row >= 0 and row < table.world and row < table.specular_ior.shape[1]:
    return batched(table.specular_ior, worldid, row)
  return table.ior[row]


@wp.func
def top_ior(
  # Model:
  table: MediumTable,
  stack: MediumStack,
  # In:
  size: int,
  lane: int,
) -> float:
  """The refraction index lane `lane` travels in (its top shell's entry index, the world's when
  empty)."""
  if size <= 0:
    return table.ior[table.world]
  return stack.reals[_entry(stack, size - 1, lane) + wp.static(_IOR)]


@wp.func
def slot_medium(
  # Model:
  stack: MediumStack,
  # In:
  slot: int,
  lane: int,
) -> int:
  """The medium row of entry `slot` of lane `lane`'s stack."""
  return stack.words[_entry(stack, slot, lane) + wp.static(_MEDIUM)]


@wp.func
def slot_leaf(
  # Model:
  stack: MediumStack,
  # In:
  slot: int,
  lane: int,
) -> int:
  """The graph leaf entry `slot` of lane `lane`'s stack was entered through (-1: a material
  without a graph)."""
  return stack.words[_entry(stack, slot, lane) + wp.static(_LEAF)]


@wp.func
def slot_ior(
  # Model:
  stack: MediumStack,
  # In:
  slot: int,
  lane: int,
) -> float:
  """The refraction index entry `slot` of lane `lane`'s stack was entered with."""
  return stack.reals[_entry(stack, slot, lane) + wp.static(_IOR)]


@wp.func
def find_shell(
  # Model:
  shells: Shells,
  stack: MediumStack,
  # In:
  size: int,
  lane: int,
  shell: int,
) -> int:
  """The slot of shell `shell` in lane `lane`'s stack, -1 if absent."""
  for i in range(size):
    if entry_pair(shells, slot_entry(stack, i, lane))[0] == shell:
      return i
  return -1


@wp.func
def copy_slot(
  # Model:
  src: MediumStack,
  dst: MediumStack,
  # In:
  i: int,
  src_lane: int,
  j: int,
  dst_lane: int,
):
  """Copies slot `i` of lane `src_lane` of `src` to slot `j` of lane `dst_lane` of `dst` (word by
  word: the index bits move unchanged)."""
  a = _entry(src, i, src_lane)
  b = _entry(dst, j, dst_lane)
  for k in range(wp.static(ENTRY_WORDS)):
    dst.words[b + k] = src.words[a + k]


@wp.func
def push_shell(
  # Model:
  table: MediumTable,
  shells: Shells,
  stack: MediumStack,
  # In:
  size: int,
  lane: int,
  entry: int,
  medium: int,
  leaf: int,
  ior: float,
) -> int:
  """Inserts the shell of `entry` above every entry of lower or equal priority. A shell
  already on the stack keeps its entrance instance, medium, leaf and refraction index."""
  shell = entry_pair(shells, entry)[0]
  if find_shell(shells, stack, size, lane, shell) >= 0:
    return size
  p = table.priority[medium]
  pos = size
  while pos > 0 and table.priority[stack.words[_entry(stack, pos - 1, lane) + wp.static(_MEDIUM)]] > p:
    copy_slot(stack, stack, pos - 1, lane, pos, lane)
    pos = pos - 1
  set_slot_entry(stack, pos, lane, entry)
  e = _entry(stack, pos, lane)
  stack.words[e + wp.static(_MEDIUM)] = medium
  stack.words[e + wp.static(_LEAF)] = leaf
  stack.reals[e + wp.static(_IOR)] = ior
  return size + 1


@wp.func
def remove_slot(
  # Model:
  stack: MediumStack,
  # In:
  size: int,
  lane: int,
  slot: int,
) -> int:
  """Removes stack entry `slot` (the ones above move down); returns the new size."""
  for i in range(slot, size - 1):
    copy_slot(stack, stack, i + 1, lane, i, lane)
  return size - 1


@wp.func
def copy_stack(
  # Model:
  src: MediumStack,
  dst: MediumStack,
  # In:
  size: int,
  src_lane: int,
  dst_lane: int,
):
  """Copies lane `src_lane`'s `size` entries of `src` to lane `dst_lane` of `dst` (a snapshot, a
  shadow ray's own stack, a restored parent)."""
  for i in range(size):
    copy_slot(src, dst, i, src_lane, i, dst_lane)


@wp.struct
class Interface:
  """A shell boundary a ray reaches (`interface_at`).

  Attributes:
    real: the medium along the ray changes there (it refracts and reflects).
    enter: the ray enters the shell.
    slot: the shell's current stack slot (-1: not on the stack).
    n1: the refraction index on the ray's side.
    n2: the refraction index past the interface.
    after: the medium row past the interface.
  """

  real: bool
  enter: bool
  slot: int
  n1: float
  n2: float
  after: int


@wp.func
def interface_at(
  # Model:
  table: MediumTable,
  shells: Shells,
  stack: MediumStack,
  # In:
  size: int,
  lane: int,
  shell: int,
  medium: int,
  ior: float,
  normal: wp.vec3,
  direction: wp.vec3,
) -> Interface:
  """The interface a ray of lane `lane` along `direction` meets at shell `shell` (geometric normal
  `normal`) whose surface there bounds medium row `medium` with refraction index `ior`, without
  changing the stack (`cross` commits it).

  Entering: real when the shell's medium will be on top (its priority is at least the top's) and
  it is not already on the stack. Leaving: real when the shell is the top, between the index it
  was entered with and the one below it. A shell left but not on the stack (a missed entry) is
  real between `ior` and the top's."""
  it = Interface()
  it.enter = entering(shells, shell, normal, direction)
  it.slot = find_shell(shells, stack, size, lane, shell)
  current = top_medium(table, stack, size, lane)
  it.n1 = top_ior(table, stack, size, lane)
  it.n2 = it.n1
  it.after = current
  if it.enter:
    if it.slot >= 0:
      it.real = False
      return it
    on_top = size <= 0 or table.priority[medium] >= table.priority[current]
    it.real = on_top
    if on_top:
      it.after = medium
      it.n2 = ior
    return it
  if it.slot < 0:
    it.real = True
    it.n1 = ior
    return it
  it.real = it.slot == size - 1
  if it.real:
    it.after = table.world
    it.n2 = table.ior[table.world]
    if size >= 2:
      e = _entry(stack, size - 2, lane)
      it.after = stack.words[e + wp.static(_MEDIUM)]
      it.n2 = stack.reals[e + wp.static(_IOR)]
  return it


@wp.func
def cross(
  # Model:
  table: MediumTable,
  shells: Shells,
  stack: MediumStack,
  # In:
  size: int,
  lane: int,
  entry: int,
  medium: int,
  leaf: int,
  ior: float,
  it: Interface,
) -> int:
  """Commits a ray passing an interface. Only a new entry uses the supplied entrance code."""
  if it.enter:
    if it.slot >= 0:
      return size
    return push_shell(table, shells, stack, size, lane, entry, medium, leaf, ior)
  if it.slot >= 0:
    return remove_slot(stack, size, lane, it.slot)
  return size


@wp.struct
class MediaView:
  """What the medium functions of a kernel read and write: the medium rows, the shells, the
  lanes' stacks, the shadow rays' own stacks (see `transport.start_shadow`), the execution
  guard and the error words.

  Attributes:
    guard: the boundary events one straight or bent path may cross before the frame fails
      (`report`).
    error: (ERROR_WORDS,) the first failure of the frame (`report`; code 0: none).
    error_dist: (1,) its remaining ray distance [m].
  """

  table: MediumTable
  shells: Shells
  stack: MediumStack
  shadow: MediumStack
  guard: wp.int32
  error: wp.array1d[wp.int32]
  error_dist: wp.array1d[wp.float32]


@wp.func
@device_generic
def shell_hit[G: GeometryFields](
  # Model:
  table: MediumTable,
  shells: Shells,
  geo: G,
  # In:
  worldid: int,
  instance: int,
  face: int,
) -> wp.vec2i:
  """(shell, medium row) of a hit of instance `instance` (mesh face `face`) in world `worldid`:
  shell -1 where it lies on no shell, or the instance's material there bounds no medium."""
  shell = shell_of(shells, instance, face)
  if shell < 0:
    return wp.vec2i(-1, -1)
  m = batched(geo.instance_material, worldid, instance)
  if m < 0 or m >= table.world or table.ior[m] <= 0.0:
    return wp.vec2i(-1, -1)
  return wp.vec2i(shell, m)


@wp.func
@device_generic
def on_shells[G: GeometryFields](
  # Model:
  table: MediumTable,
  shells: Shells,
  geo: G,
  # In:
  worldid: int,
  instance: int,
) -> bool:
  """Whether instance `instance`'s surface bounds a medium in world `worldid`: its faces are shell
  boundaries (or, enclosing no volume, pass rays straight)."""
  if instance < 0 or instance >= shells.instance_shell.shape[0] or shells.instance_shell[instance] < 0:
    return False
  m = batched(geo.instance_material, worldid, instance)
  return m >= 0 and m < table.world and table.ior[m] > 0.0


@wp.func
def report(
  # Model:
  view: MediaView,
  # In:
  code: int,
  world: int,
  pixel: int,
  sample: int,
  leaf: int,
  shell: int,
  count: int,
  lane: int,
  remaining: float,
):
  """Records failure `code` of a path (its world, pixel, sample, leaf, last shell, event count,
  lane and remaining distance, the submission it came in) in the error words unless one is
  recorded already: the first failure stays until the words are released."""
  if wp.atomic_cas(view.error, wp.static(ERROR_CODE), 0, code) != 0:
    return
  view.error[wp.static(ERROR_SEQUENCE)] = view.error[wp.static(ERROR_FRAME)]
  view.error[wp.static(ERROR_WORLD)] = world
  view.error[wp.static(ERROR_PIXEL)] = pixel
  view.error[wp.static(ERROR_SAMPLE)] = sample
  view.error[wp.static(ERROR_LEAF)] = leaf
  view.error[wp.static(ERROR_SHELL)] = shell
  view.error[wp.static(ERROR_COUNT)] = count
  view.error[wp.static(ERROR_LANE)] = lane
  view.error_dist[0] = remaining


@wp.func
def checked_entry(
  view: MediaView, shell: int, gi: int, world: int, pixel: int, sample: int, lane: int, remaining: float
) -> int:
  """Encodes the physical entrance or records the first identity error before publishing."""
  entry = entry_code(view.shells, shell, gi)
  if entry < 0:
    report(view, wp.static(ERROR_ENTRY_IDENTITY), world, pixel, sample, -1, shell, gi, lane, remaining)
  return entry


@wp.func
def cross_hit(  # noqa: PLR0913 (the interface, its hit identity and its error location)
  view: MediaView,
  stack: MediumStack,
  size: int,
  lane: int,
  shell: int,
  gi: int,
  row: int,
  leaf: int,
  ior: float,
  it: Interface,
  world: int,
  pixel: int,
  sample: int,
  remaining: float,
) -> int:
  """Crosses an interface using the actual hit as the entrance of a newly encountered shell."""
  entry = int(-1)
  if it.enter and it.slot < 0:
    entry = checked_entry(view, shell, gi, world, pixel, sample, lane, remaining)
    if entry < 0:
      return -1
  return cross(view.table, view.shells, stack, size, lane, entry, row, leaf, ior, it)


@wp.func
def fresnel_dielectric(
  # In:
  cos_i: float,
  n1: float,
  n2: float,
) -> float:
  """Unpolarised dielectric Fresnel reflectance from index `n1` into `n2` at incidence cosine
  `cos_i` (1 past the critical angle)."""
  c = wp.clamp(wp.abs(cos_i), 0.0, 1.0)
  eta = n1 / n2
  sin_t2 = eta * eta * (1.0 - c * c)
  if sin_t2 >= 1.0:
    return 1.0
  cos_t = wp.sqrt(1.0 - sin_t2)
  rs = (n1 * c - n2 * cos_t) / (n1 * c + n2 * cos_t)
  rp = (n2 * c - n1 * cos_t) / (n2 * c + n1 * cos_t)
  return 0.5 * (rs * rs + rp * rp)


@wp.func
def segment_transmittance(
  # Model:
  table: MediumTable,
  # In:
  medium: int,
  dist: float,
) -> wp.vec3:
  """The unscattered transmittance exp(-(sigma_a + sigma_s) dist) of `dist` metres of medium row
  `medium` (an infinite distance of an extinguishing medium: 0)."""
  return attenuation(table.sigma_a[medium] + table.sigma_s[medium], dist)


@wp.func
def attenuation(
  # In:
  sigma: wp.vec3,
  dist: float,
) -> wp.vec3:
  """exp(-sigma dist) per channel (1 at dist <= 0, also for an infinite sigma; 1 for a clear
  channel over an infinite distance)."""
  if dist <= 0.0:
    return wp.vec3(1.0)
  out = wp.vec3(1.0)
  for c in range(3):
    if sigma[c] > 0.0:
      out[c] = wp.exp(-sigma[c] * dist)
  return out


@wp.func
def _emitted(
  # In:
  sigma_t: float,
  emission: float,
  dist: float,
) -> float:
  """The radiance a depth `dist` of a medium of extinction `sigma_t` emitting `emission` per metre
  adds: emission (1 - exp(-sigma_t dist)) / sigma_t (emission dist when clear)."""
  if emission <= 0.0 or dist <= 0.0:
    return 0.0
  x = sigma_t * dist
  if x < 1.0e-4:
    return emission * dist * (1.0 - 0.5 * x)
  return emission * (1.0 - wp.exp(-x)) / sigma_t


@wp.func
def segment_emission(
  # In:
  sigma_t: wp.vec3,
  emission: wp.vec3,
  dist: float,
) -> wp.vec3:
  """Per channel `_emitted`: the radiance a segment of length `dist` emits toward its start."""
  return wp.vec3(
    _emitted(sigma_t[0], emission[0], dist),
    _emitted(sigma_t[1], emission[1], dist),
    _emitted(sigma_t[2], emission[2], dist),
  )


@wp.func
def _opacity(
  # In:
  sigma_t: float,
  dist: float,
) -> float:
  """1 - exp(-sigma_t dist) (0 for an empty segment)."""
  if dist <= 0.0 or sigma_t <= 0.0:
    return 0.0
  return 1.0 - wp.exp(-sigma_t * dist)


@wp.func
def single_scatter_albedo(
  # In:
  sigma_s: wp.vec3,
  sigma_t: wp.vec3,
  dist: float,
) -> wp.vec3:
  """Per channel the share of the light entering a segment of length `dist` that scatters in it
  before leaving: sigma_s / sigma_t (1 - exp(-sigma_t dist)) (0 where nothing scatters)."""
  out = wp.vec3(0.0)
  for c in range(3):
    if sigma_s[c] > 0.0:
      out[c] = sigma_s[c] / sigma_t[c] * _opacity(sigma_t[c], dist)
  return out


@wp.func
def hg_phase(
  # In:
  g: float,
  cos_theta: float,
) -> float:
  """Henyey-Greenstein phase function [1/sr] between the travel directions before and after
  scattering (`cos_theta` their dot product): (1 - g^2) / (4 pi (1 + g^2 - 2 g cos)^1.5); 0 for
  the delta lobes of |g| >= DELTA_ASYMMETRY."""
  if wp.abs(g) >= wp.static(DELTA_ASYMMETRY):
    return 0.0
  denom = 1.0 + g * g - 2.0 * g * cos_theta
  return wp.static(_INV_4PI) * (1.0 - g * g) / (denom * wp.sqrt(denom))


@wp.func
def _frame(
  # In:
  n: wp.vec3,
) -> tuple[wp.vec3, wp.vec3]:
  """An orthonormal tangent pair of unit `n` (Duff et al. 2017)."""
  sign = wp.where(n[2] >= 0.0, 1.0, -1.0)
  a = -1.0 / (sign + n[2])
  b = n[0] * n[1] * a
  return wp.vec3(1.0 + sign * n[0] * n[0] * a, sign * b, -sign * n[0]), wp.vec3(b, sign + n[1] * n[1] * a, -n[1])


@wp.func
def sample_hg(
  # In:
  g: float,
  direction: wp.vec3,
  u0: float,
  u1: float,
) -> tuple[wp.vec3, float]:
  """(new travel direction, its density [1/sr]) sampled from the Henyey-Greenstein lobe about the
  travel direction `direction`; a delta lobe (|g| >= DELTA_ASYMMETRY) returns +-`direction` and
  density 0 (its weight is 1)."""
  if wp.abs(g) >= wp.static(DELTA_ASYMMETRY):
    return wp.where(g > 0.0, direction, -direction), 0.0
  if wp.abs(g) < wp.static(ISOTROPIC_ASYMMETRY):
    cos_theta = 1.0 - 2.0 * u0
  else:
    sq = (1.0 - g * g) / (1.0 + g - 2.0 * g * u0)
    cos_theta = (1.0 + g * g - sq * sq) / (2.0 * g)
  cos_theta = wp.clamp(cos_theta, -1.0, 1.0)
  sin_theta = wp.sqrt(wp.max(1.0 - cos_theta * cos_theta, 0.0))
  phi = wp.static(_TWO_PI) * u1
  t, b = _frame(direction)
  out = wp.normalize(t * (sin_theta * wp.cos(phi)) + b * (sin_theta * wp.sin(phi)) + direction * cos_theta)
  return out, hg_phase(g, cos_theta)


@wp.func
def channel_of(
  # In:
  u: float,
) -> int:
  """A color channel picked uniformly by `u` in [0, 1)."""
  return wp.min(int(u * 3.0), 2)


@wp.func
def sample_free_flight(
  # In:
  sigma_t: wp.vec3,
  u_channel: float,
  u: float,
) -> float:
  """A free-flight distance of the uniform mixture of the channels' exponentials (the channel
  picked by `u_channel`; inf for a clear one)."""
  s = sigma_t[channel_of(u_channel)]
  if s <= 0.0:
    return wp.inf
  return -wp.log(1.0 - u) / s


@wp.func
def free_flight_density(
  # In:
  sigma_t: wp.vec3,
  dist: float,
) -> float:
  """The density at `dist` of `sample_free_flight`'s mixture: mean of sigma_c exp(-sigma_c t)."""
  total = float(0.0)
  for c in range(3):
    s = sigma_t[c]
    if s > 0.0 and s < wp.inf:
      total += s * wp.exp(-s * dist)
  return total * wp.static(1.0 / 3.0)


@wp.func
def free_flight_survival(
  # In:
  sigma_t: wp.vec3,
  dist: float,
) -> float:
  """The probability `sample_free_flight` passes `dist`: mean of exp(-sigma_c t)."""
  a = attenuation(sigma_t, dist)
  return (a[0] + a[1] + a[2]) * wp.static(1.0 / 3.0)


@wp.func
def scattering_channel(
  # In:
  sigma_s: wp.vec3,
  u: float,
) -> int:
  """A channel that scatters (sigma_s > 0) picked uniformly by `u` in [0, 1) (-1: none does)."""
  n = int(0)
  for c in range(3):
    if sigma_s[c] > 0.0:
      n += 1
  if n == 0:
    return -1
  pick = wp.min(int(u * float(n)), n - 1)
  for c in range(3):
    if sigma_s[c] > 0.0:
      if pick == 0:
        return c
      pick -= 1
  return -1


@wp.func
def stratum(
  # In:
  j: int,
  n: int,
  jitter: float,
) -> float:
  """A draw in stratum `j` of `n` equal strata of [0, 1), `jitter` in [0, 1) across it, held at
  BELOW_ONE: (j + jitter) / n rounds up to 1 in float32 at the top of the last stratum."""
  return wp.min((float(j) + jitter) / float(n), wp.static(BELOW_ONE))


@wp.func
def sample_truncated(
  # In:
  sigma: float,
  dist: float,
  u: float,
) -> float:
  """A distance in [0, dist) of the exponential of extinction `sigma` truncated at `dist`
  (uniform when clear)."""
  if sigma <= wp.static(CLEAR_SIGMA):
    return u * dist
  if sigma == wp.inf:
    return 0.0
  return -wp.log(1.0 - u * (1.0 - wp.exp(-sigma * dist))) / sigma


@wp.func
def _truncated_density(
  # In:
  sigma: float,
  dist: float,
  t: float,
) -> float:
  """The density at `t` of `sample_truncated` (0 for an infinite sigma: it samples only t = 0)."""
  if sigma <= wp.static(CLEAR_SIGMA):
    return 1.0 / dist
  if sigma == wp.inf:
    return 0.0
  return sigma * wp.exp(-sigma * t) / (1.0 - wp.exp(-sigma * dist))


@wp.func
def truncated_density(
  # In:
  sigma_t: wp.vec3,
  sigma_s: wp.vec3,
  dist: float,
  t: float,
) -> float:
  """The density at `t` of `sample_truncated` with the extinction of a `scattering_channel`: the
  mean of the scattering channels' truncated densities (0 when none scatters)."""
  total = float(0.0)
  n = int(0)
  for c in range(3):
    if sigma_s[c] > 0.0:
      total += _truncated_density(sigma_t[c], dist, t)
      n += 1
  if n == 0:
    return 0.0
  return total / float(n)


@wp.func
def power_heuristic(
  # In:
  pdf_a: float,
  pdf_b: float,
) -> float:
  """Veach's power heuristic (beta = 2) weight of a sample of density `pdf_a` against `pdf_b`."""
  a = pdf_a * pdf_a
  b = pdf_b * pdf_b
  if a + b <= 0.0:
    return 0.0
  return a / (a + b)


@wp.func
def path_key(
  # In:
  seed: int,
  pixel: int,
  sample: int,
  bounce: int,
) -> wp.uint32:
  """The random key of a medium path vertex: frame seed, pixel, sample and bounce hashed in turn
  (independent of the queue slot or batch that holds the path)."""
  k = wp.rand_init(seed, pixel)
  k = wp.rand_init(int(k), sample)
  return wp.rand_init(int(k), bounce)


@wp.func
def path_rand(
  # In:
  key: wp.uint32,
  counter: int,
) -> float:
  """Draw `counter` of a vertex key, uniform in [0, 1)."""
  return wp.randf(wp.rand_init(int(key), counter))
