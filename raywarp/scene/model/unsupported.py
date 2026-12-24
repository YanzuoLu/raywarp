"""OpenPBR inputs the core does not render yet, refused while they are active.

A material may carry every OpenPBR input (`material.Material`, `OpenPbrExtras`); `openpbr.COVERAGE`
marks the ones without shading MISSING. The inputs of `UNSUPPORTED` would change the image, so an
active one raises `UnsupportedInputError` (naming the instance, the material and the input) instead
of rendering as if it were absent. An input is active on a material that sets it (a value off its
default, or a texture bound to it, whatever its constant) while every one of its gates is on (> 0).

What is checked is what can reach an image, nothing more:

* `upload` (`core/pipeline/upload/build.py`): the materials the instances reference, before any
  upload work. A material no instance uses, and an input whose gate is off, pass.
* `Renderer` (`core/pipeline/renderer.py`): what its per-world tables and the binding's slots can
  put on an instance (`MATERIAL_SELECTORS`: every material of the scene) and the gates they can
  switch on (`GATE_WRITERS`), plus the deformables' materials. Writes into those tables cannot
  make an input active later: the declaration was checked against every value they can take.

`DEPENDENT` inputs only shape the lobe of an `UNSUPPORTED` one (a film's thickness, a scattering
direction); they are never refused on their own. A change that renders an input removes its entry
together with a test of the image it renders; a variant still without shading keeps an entry.

A caller whose materials take inputs from elsewhere than their own fields (another table that drives
them) resolves those uses itself and hands them over as `InputUse` rows (`MaterialUse.resolved`, a
host snapshot): a material with rows is checked by its rows alone, the others by their fields.
"""

from __future__ import annotations

import dataclasses
import itertools
import operator
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from typing import Final, NoReturn, final

import numpy as np

from raywarp.scene.model.material import GEOMETRY_INPUTS, INPUTS, Material, OpenPbrExtras
from raywarp.scene.model.tables import MaterialExtras, Materials
from raywarp.scene.model.types import Column, MaterialFlags


class UnsupportedInputError(ValueError):
  """An OpenPBR input the core does not render is active on a material an instance can show.

  Attributes:
    instance: the instance (its prim path, else "instance <i>"; "deformable <i>" for a deformable).
    material: the material's name (else "material <id>").
    field: the OpenPBR input.
  """

  def __init__(self, *, instance: str, material: str, field: str, message: str) -> None:
    """The error of `field` on `material` shown by `instance`; `message` says why and the fix."""
    super().__init__(message)
    self.instance = instance
    self.material = material
    self.field = field


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Unsupported:
  """An OpenPBR input without shading.

  Attributes:
    field: the input (`material.INPUTS`).
    gates: the inputs that switch its lobe on: it is active only while each is > 0 (none: always).
    reason: what the core lacks.
    fix: what a scene does instead.
  """

  field: str
  gates: tuple[str, ...]
  reason: str
  fix: str


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class InputUse:
  """One use of an unsupported input that a caller resolved for a material (`MaterialUse.resolved`).

  Attributes:
    rule: the input without shading (its field, reason and fix; any `Unsupported`, not only one of
      `UNSUPPORTED`).
    pending: the gates of `rule` still closed, which only a declared writer (`GATE_WRITERS`) can
      open; empty: active now.
    detail: where the use comes from, named in the error (not part of the decision).

  Raises:
    ValueError: for a pending gate that is not one of `rule.gates`.
  """

  rule: Unsupported
  pending: tuple[str, ...] = ()
  detail: str = ""

  def __post_init__(self) -> None:
    """Checks that the pending gates are gates of the rule."""
    extra = [g for g in self.pending if g not in self.rule.gates]
    if extra:
      raise ValueError(f"InputUse of {self.rule.field}: pending gates {extra} are not among its gates {self.rule.gates}")


# The inputs refused while active, in the order the errors name them.
UNSUPPORTED: Final = (
  Unsupported(
    field="thin_film_weight",
    gates=(),
    reason="no thin-film iridescence",
    fix="set thin_film_weight to 0 and unbind its texture",
  ),
  Unsupported(
    field="transmission_scatter",
    gates=("transmission_weight",),
    reason="no volume scattering",
    fix="set transmission_scatter to (0, 0, 0) and unbind its texture, or transmission_weight to 0",
  ),
  Unsupported(
    field="transmission_dispersion_scale",
    gates=("transmission_weight",),
    reason="no dispersion",
    fix="set transmission_dispersion_scale to 0 and unbind its texture, or transmission_weight to 0",
  ),
  Unsupported(
    field="coat_roughness_anisotropy",
    gates=("coat_weight",),
    reason="the coat is isotropic",
    fix="set coat_roughness_anisotropy to 0 and unbind its texture, or coat_weight to 0",
  ),
  Unsupported(
    field="subsurface_scatter_anisotropy",
    gates=("subsurface_weight",),
    reason="no subsurface transport",
    fix="set subsurface_scatter_anisotropy to 0 and unbind its texture, or subsurface_weight to 0",
  ),
  Unsupported(
    field="geometry_tangent",
    gates=(),
    reason="anisotropy follows the mesh's UV tangent, not a tangent map",
    fix="unbind the geometry_tangent texture",
  ),
  Unsupported(
    field="geometry_coat_tangent",
    gates=("coat_weight",),
    reason="the coat is isotropic and reads no tangent",
    fix="unbind the geometry_coat_tangent texture, or set coat_weight to 0",
  ),
)
# Constant Principled inputs that survive upload while the realtime backend displays the
# underlying lobes without these effects. Graph bindings are resolved separately.
PRINCIPLED_FALLBACKS: Final = frozenset({
  "subsurface_scatter_anisotropy", "thin_film_weight", "thin_film_thickness", "thin_film_ior",
})

# Inputs read only by the lobe of an `UNSUPPORTED` input -> that input: never refused on their own.
DEPENDENT: Final = {
  "thin_film_thickness": "thin_film_weight",
  "thin_film_ior": "thin_film_weight",
  "transmission_scatter_anisotropy": "transmission_scatter",
  "transmission_dispersion_abbe_number": "transmission_dispersion_scale",
}
# Per-world fields and binding slots that put any material of the scene on any instance.
MATERIAL_SELECTORS: Final = frozenset({"instance.material"})
# Gate input -> the per-world fields and binding slots that can switch it on for any material
# (`instance.shading` holds the coat bytes and the transmissive bit).
GATE_WRITERS: Final = {
  "coat_weight": frozenset({"material.coat_weight", "instance.shading"}),
  "transmission_weight": frozenset({"instance.shading"}),
}

_DEFAULT_MATERIAL: Final = Material()
_DEFAULT_EXTRAS: Final = OpenPbrExtras()


def _values(mats: Materials, extras: MaterialExtras, name: str) -> np.ndarray:
  """(m,) or (m, 3) every material's float32 value of input `name` (an extras input's default for
  a material without extras)."""
  if name in Materials.SCHEMA:
    return np.asarray(getattr(mats, name), np.float32)
  rows = np.asarray(mats.extras, np.intp)
  default = np.asarray(operator.attrgetter(name)(_DEFAULT_EXTRAS), np.float32)
  out = np.broadcast_to(default, (len(rows), *default.shape)).copy()
  out[rows >= 0] = np.asarray(getattr(extras, name), np.float32)[rows[rows >= 0]]
  return out


def _bound(mats: Materials, extras: MaterialExtras, name: str) -> Column[np.bool_]:
  """(m,) the materials with a texture bound to input `name` (`OpenPbrExtras.textures`)."""
  out = np.zeros(len(mats), bool)
  rows = np.asarray(extras.tex_input, np.int64) == INPUTS.index(name)
  out[np.asarray(extras.tex_material, np.intp)[rows]] = True
  return out


def _sets(mats: Materials, extras: MaterialExtras, name: str) -> Column[np.bool_]:
  """(m,) the materials that set input `name`: a texture bound to it, or a value off its default."""
  bound = _bound(mats, extras, name)
  if name in GEOMETRY_INPUTS:
    return bound
  default = np.asarray(operator.attrgetter(name)(_DEFAULT_EXTRAS if name in MaterialExtras.SCHEMA else _DEFAULT_MATERIAL))
  values = _values(mats, extras, name)
  off = values != np.asarray(default, np.float32)
  return bound | (off if off.ndim == 1 else off.any(axis=1))


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class MaterialUse:
  """Which materials set the `UNSUPPORTED` inputs, and which instances show which material: what
  `check` refuses from (`of`; kept on the GpuScene for the Renderer).

  Attributes:
    materials: (m,) the materials' names.
    sets: field -> (m,) the materials that set it (only fields some material sets).
    gates: gate input -> (m,) the materials whose value is > 0.
    instances: (n,) the instances' names (prim paths, "instance <i>" without one).
    instance_material: (n,) each instance's material (-1: none).
    resolved: material -> its uses resolved by the caller, in the order they are checked; such a
      material's `sets` are not read (an empty tuple: nothing to refuse).
  """

  materials: tuple[str, ...] = ()
  sets: Mapping[str, Column[np.bool_]] = dataclasses.field(default_factory=dict)
  gates: Mapping[str, Column[np.bool_]] = dataclasses.field(default_factory=dict)
  instances: tuple[str, ...] = ()
  instance_material: Column[np.int32] = dataclasses.field(default_factory=lambda: np.zeros(0, np.int32))
  resolved: Mapping[int, tuple[InputUse, ...]] = dataclasses.field(default_factory=dict)

  @staticmethod
  def of(mats: Materials, extras: MaterialExtras, instances: Sequence[str], instance_material: Iterable[int]) -> MaterialUse:
    """The record of the materials `mats` (their `extras` rows), shown by the named `instances`
    through `instance_material`."""
    m = len(mats)
    matid = np.fromiter(instance_material, np.int32)
    principled = (mats.ext_flags & int(MaterialFlags.PRINCIPLED_BSDF)) != 0
    sets = {}
    for rule in UNSUPPORTED:
      field = rule.field
      active = _sets(mats, extras, field)
      if field in PRINCIPLED_FALLBACKS:
        active &= ~principled | _bound(mats, extras, field)
      if active.any():
        sets[field] = active
    gates = {g: _values(mats, extras, g) > 0.0 for u in UNSUPPORTED if u.field in sets for g in u.gates}
    names = mats.names.tolist()
    return MaterialUse(
      materials=tuple(name or f"material {i}" for i, name in enumerate(names)),
      sets=sets,
      gates=gates,
      instances=tuple(name or f"instance {i}" for i, name in enumerate(instances)),
      instance_material=np.where((matid >= 0) & (matid < m), matid, -1).astype(np.int32),
    )

  def check(
    self,
    *,
    dynamic: Collection[str] = (),
    deformables: Sequence[int] = (),
  ) -> None:
    """Raises `UnsupportedInputError` for the first active `UNSUPPORTED` input of a material an
    instance can show: the instances' materials in instance order (every material, on the first
    instance, when a `dynamic` field selects materials), then the `deformables`' materials, each
    material's inputs in `UNSUPPORTED` order. A material in `resolved` is checked by its rows in
    order instead: a row is active once each of its pending gates is written by a `dynamic` field.

    Args:
      dynamic: the per-world fields and binding slots written after the upload (qualified names):
        material selectors and the gates they can switch on (`MATERIAL_SELECTORS`, `GATE_WRITERS`).
      deformables: each deformable's material (-1: none).

    Raises:
      UnsupportedInputError: for an active input, with the instance, the material and the input.
    """
    if not self.sets and not self.resolved:
      return
    written = set(dynamic)
    opened = frozenset(g for g, fields in GATE_WRITERS.items() if written & fields)
    selector = sorted(written & MATERIAL_SELECTORS)
    via = ""
    if selector and self.instances:
      shown: Iterator[tuple[str, int]] = ((self.instances[0], k) for k in range(len(self.materials)))
      via = f" (any material through the per-world or binding table {selector[0]!r})"
    else:
      shown = zip(self.instances, self.instance_material.tolist(), strict=True)
    flex = ((f"deformable {i}", int(k)) for i, k in enumerate(deformables))
    for instance, k in itertools.chain(shown, flex):
      if not 0 <= k < len(self.materials):
        continue
      if k in self.resolved:
        for use in self.resolved[k]:
          if all(g in opened for g in use.pending):
            _refuse(instance, self.materials[k], use.rule, [f"{g} written per world" for g in use.pending], via, use.detail)
        continue
      for u in UNSUPPORTED:
        if u.field in self.sets and self.sets[u.field][k] and all(g in opened or self.gates[g][k] for g in u.gates):
          _refuse(
            instance, self.materials[k], u, [f"{g} written per world" if g in opened else f"{g} > 0" for g in u.gates], via
          )


def _refuse(instance: str, material: str, rule: Unsupported, gates: Sequence[str], via: str, detail: str = "") -> NoReturn:
  """Raises the `UnsupportedInputError` of `rule` on `material` shown by `instance`, naming the open
  `gates`, how the material is reached (`via`) and where the use comes from (`detail`)."""
  on = f" with {' and '.join(gates)}" if gates else ""
  source = f" [{detail}]" if detail else ""
  raise UnsupportedInputError(
    instance=instance,
    material=material,
    field=rule.field,
    message=(
      f"{instance}: material {material!r} sets {rule.field}{on}{via}{source}; raywarp does not render it "
      f"({rule.reason}). Fix: {rule.fix}"
    ),
  )
