"""The host side of `Renderer.update_lighting`: a renderer's own GpuScene with other explicit
lights (`with_lights`), derived from what the upload kept (`GpuScene.host_lighting`) as the upload
derives its lights (`build.scene_lights`).

The explicit physical lights (`EXPLICIT_KINDS` without an instance: the authored lights) are
replaced; the other rows of the host light table stay: the camera headlight, the ambient, the
portals and the emissive instances' lights (`scene.lighting.emissive`). The new table holds the new
lights first, then the kept rows in their order. Nothing is written to the scene given (other
renderers can share it): the new scene has its own light tables and its other fields are the
given scene's.
"""

from __future__ import annotations

import collections
import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, cast, final

import numpy as np

from raywarp.core.pipeline.textures.dynamic import light_texture_ids
from raywarp.core.pipeline.upload import lights as light_upload
from raywarp.core.pipeline.upload.build import light_textures, scene_lights
from raywarp.core.pipeline.upload.capabilities import light_capabilities
from raywarp.core.shade.lights.bvh import DEFAULT_LINK_MASK
from raywarp.scene.lighting.checks import check_light
from raywarp.scene.model.lights import Light, Lights
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.types import NO_INSTANCE, Column, LightKind, TextureId

if TYPE_CHECKING:
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene

# The kinds of the explicit physical lights, the rows `with_lights` replaces (with no instance).
EXPLICIT_KINDS: Final = frozenset({LightKind.DISTANT, LightKind.SPHERE, LightKind.RECT, LightKind.DISK, LightKind.CYLINDER})

# The columns of `HostPortals`.
_PORTAL_FIELDS: Final = ("center", "axis_x", "axis_y", "normal", "half")


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Relit[S]:
  """A scene with other lights (`with_lights`).

  Attributes:
    scene: the new GpuScene.
    source: (new `source_lights`,) the light of the old scene each new one continues, -1 for a
      new light: a kept row continues itself, an explicit light the old explicit light of the same
      path.
  """

  scene: GpuScene[S]
  source: Column[np.int32]


def with_lights[S](scene: GpuScene[S], lights: Sequence[Light], *, bound: frozenset[str] = frozenset()) -> Relit[S]:
  """`scene` with `lights`, every explicit physical light of the new scene, in place of its own,
  the lights derived as the upload derives them (light tables, display lights, visible lights, IES
  profiles, light textures, emissive panels, capabilities; the environment's suns after the
  emitters), its light and shadow linking masks following each light that stays (a new light links
  everything), its load report with the new lights' counters.

  The new lights come first, in their order, then the kept rows. `bound`: the light tables a
  binding supplies (`Binding.light_slots`) by the source lights, whose count and columns then stay:
  a light that stays keeps its row, the new ones take the freed rows in their order.

  A light's texture is a host texture the upload built a light texture of
  (`HostLighting.light_textures`), or one its upload's dynamic texture bank bound
  (`DynamicTextureBank.bind_light_texture`).

  Raises:
    TypeError: for a record that is not a `Light`.
    ValueError: for a scene not uploaded from a `Scene`, a light that is not an explicit physical
      light (`EXPLICIT_KINDS`, no instance), a texture without a light slot, a light not valid
      (`lighting.checks.check_light`), two lights of the same path, or, with `bound`, another
      source-light count.
  """
  host = scene.host_lighting
  if host is None:
    raise ValueError("update_lighting: only a scene uploaded from a Scene (rw.upload) keeps the host lights it replaces")
  group = scene.texture_group
  registry = {} if group is None else group.light_textures
  ntexture = light_texture_ids(host.ntexture, registry)

  def slot_of(texture: TextureId) -> int | None:
    return host.light_textures.get(int(texture), registry.get(int(texture)))

  records = tuple(lights)
  for light in records:
    if not isinstance(light, Light):
      raise TypeError(f"update_lighting: lights are Light records, got {type(light).__name__}")
    where = f"update_lighting {light.path!r}"
    if light.kind not in EXPLICIT_KINDS or light.instance != NO_INSTANCE:
      raise ValueError(
        f"{where}: update_lighting replaces the explicit physical lights (DISTANT, SPHERE, RECT, DISK, CYLINDER, "
        f"without an instance), got a {LightKind(light.kind).name} light of instance {light.instance}"
      )
    if light.texture >= 0 and slot_of(light.texture) is None:
      raise ValueError(
        f"update_lighting: light {light.path!r} texture {int(light.texture)} has no light RGB slot. Register its "
        "pixels and use the TextureId returned by bank.bind_light_texture(name)."
      )
    check_light(light, ntexture=ntexture, ninstance=scene.ninstance, where=where)
  paths = [light.path for light in records]
  if len(set(paths)) != len(paths):
    repeated = sorted({p for p in paths if paths.count(p) > 1})
    raise ValueError(f"update_lighting: every light has a path of its own, repeated: {repeated}")
  old = host.lights
  explicit = explicit_rows(old)
  if bound and int(explicit.sum()) != len(records):
    nold = scene.source_lights
    raise ValueError(
      f"update_lighting: binding supplies {', '.join(sorted(bound))} for {nold} source lights, but the replacement "
      f"has {nold - int(explicit.sum()) + len(records)}. Keep the source-light count fixed or rebuild the scene and "
      "binding together."
    )
  table, row_of = _table(old, explicit, records, bound=bool(bound))
  report = _without_lights(scene.report)
  lit = scene_lights(table, scene.environment, report, ninstance=scene.ninstance, device=scene.device)
  source = _columns(len(old), emitter_rows(old), row_of, lit.emitter_indices)
  caps = scene.capabilities
  new = dataclasses.replace(
    scene,
    nlight=lit.nlight,
    tables={**{k: v for k, v in scene.tables.items() if not k.startswith("light.")}, **lit.slots},
    capabilities=dataclasses.replace(
      caps, **light_capabilities(lit.info, lit.is_panel, scene.rendered, has_light_linking=caps.has_light_linking)
    ),
    light_instance=lit.panel_of,
    light_visible=lit.visible,
    ies=lit.ies,
    portals=lit.portals,
    headlight=lit.headlight,
    environment=lit.environment,
    light_tex_id=light_textures(lit, lambda t: cast("int", slot_of(t))),
    light_link_mask=_relinked(scene.light_link_mask, source, lit.nlight),
    shadow_link_mask=_relinked(scene.shadow_link_mask, source, lit.nlight),
    report=report,
    host_lighting=dataclasses.replace(host, lights=table),
  )
  return Relit(scene=new, source=source)


def _table(
  old: Lights, explicit: Column[np.bool_], records: Sequence[Light], *, bound: bool
) -> tuple[Lights, Column[np.int64]]:
  """(the host light table of `records` in place of the explicit rows of `old`, the row of `old`
  each of its rows continues, -1 for a new light): a kept row itself, an explicit light the old
  explicit light of its path (a path `old` repeats continues none). The records first, then the
  kept rows; `bound`: the rows of `old` in place, an explicit light that stays at its row, the
  other records in the freed rows in turn (as many records as explicit rows)."""
  paths = old.paths.tolist()
  rows = np.flatnonzero(explicit).tolist()
  repeats = collections.Counter(paths[i] for i in rows)
  of_path = {paths[i]: i for i in rows if repeats[paths[i]] == 1}
  continued = [of_path.get(light.path, -1) for light in records]
  added = Lights.from_records(records, bodies=[-1] * len(records)) if records else old.take(np.zeros(0, np.intp))
  if not bound:
    kept = np.flatnonzero(~explicit)
    return added.concat(old.take(kept)), np.concatenate([np.asarray(continued, np.int64), kept.astype(np.int64)])
  stays = {r: k for k, r in enumerate(continued) if r >= 0}
  fresh = iter(k for k, r in enumerate(continued) if r < 0)
  order = [stays[r] if r in stays else next(fresh) for r in rows]
  # Each row of `old` from the records (explicit rows) or from `old` (kept rows), in place.
  both = added.concat(old)
  take = np.arange(len(old)) + len(records)
  take[rows] = order
  row_of = np.arange(len(old), dtype=np.int64)
  row_of[rows] = [continued[k] for k in order]
  return both.take(take), row_of


def explicit_rows(lights: Lights) -> Column[np.bool_]:
  """(n,) the explicit physical lights of a host light table (`EXPLICIT_KINDS`, no instance)."""
  kind = np.asarray(lights.kind, np.int64)
  return np.isin(kind, [int(k) for k in EXPLICIT_KINDS]) & (np.asarray(lights.instance, np.int64) < 0)


def emitter_rows(lights: Lights) -> Column[np.int64]:
  """(nemitter,) the host light of each emitter of a host light table (the light tables'
  columns: no CAMERA, AMBIENT or PORTAL row; `build.scene_lights`)."""
  kind = np.asarray(lights.kind, np.int64)
  return np.flatnonzero(np.isin(kind, [int(LightKind.CAMERA), int(LightKind.AMBIENT), int(LightKind.PORTAL)], invert=True))


def same_layout(a: GpuScene, b: GpuScene) -> bool:
  """Whether the lights of `b` differ from those of `a` in the values of their light tables only:
  the same tables and shapes, emitters, visible lights, IES profiles, light textures, linking
  masks, display lights, environment suns and capabilities (`Renderer.update_lighting` then
  writes the values in place)."""
  ta = {k: v for k, v in a.tables.items() if k.startswith("light.")}
  tb = {k: v for k, v in b.tables.items() if k.startswith("light.")}
  return (
    a.nlight == b.nlight
    and ta.keys() == tb.keys()
    and all(ta[k].shape == tb[k].shape and ta[k].dtype == tb[k].dtype for k in ta)
    and np.array_equal(a.light_instance, b.light_instance)
    and np.array_equal(a.light_visible, b.light_visible)
    and _same(a.light_tex_id, b.light_tex_id)
    and _same(a.light_link_mask, b.light_link_mask)
    and _same(a.shadow_link_mask, b.shadow_link_mask)
    and a.ies.instances == b.ies.instances
    and len(a.ies.grids) == len(b.ies.grids)
    and all(x is y for x, y in zip(a.ies.grids, b.ies.grids, strict=True))
    and np.array_equal(a.ies.light_profile, b.ies.light_profile)
    and all(np.array_equal(getattr(a.portals, f), getattr(b.portals, f)) for f in _PORTAL_FIELDS)
    and a.headlight == b.headlight
    and a.environment.ambient == b.environment.ambient
    and a.environment.suns is b.environment.suns
    and a.capabilities == b.capabilities
  )


def _same(a: np.ndarray | None, b: np.ndarray | None) -> bool:
  """Whether two optional host arrays are equal (both None, or the same values)."""
  return (a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b))


def _columns(
  nold: int, old_emitters: Column[np.int64], row_of: Column[np.int64], new_emitters: Column[np.int32]
) -> Column[np.int32]:
  """(new emitters,) the old emitter each new one continues (-1: none), from the old row each new
  row continues (`row_of`) and the rows of each table's emitters."""
  column_of = np.full(nold, -1, np.int64)
  column_of[old_emitters] = np.arange(len(old_emitters))
  rows = row_of[new_emitters]
  return np.where(rows >= 0, column_of[np.maximum(rows, 0)] if nold else -1, -1).astype(np.int32)


def _relinked(mask: np.ndarray | None, source: Column[np.int32], nlight: int) -> np.ndarray | None:
  """(max(nlight, 1),) a light / shadow linking mask of the new lights: each continued light's,
  the default (links everything) for a new light and the environment suns; None: no mask."""
  if mask is None:
    return None
  out = np.full(max(nlight, 1), DEFAULT_LINK_MASK, np.uint64)
  kept = np.flatnonzero(source >= 0)
  out[kept] = mask[source[kept]]
  return out


def _without_lights(report: LoadReport) -> LoadReport:
  """A copy of `report` without the counters of its lights (`light_upload.report_lights`)."""
  out = LoadReport(
    source=report.source,
    counts=report.counts.copy(),
    dropped=report.dropped.copy(),
    approximated=report.approximated.copy(),
    examples=dict(report.examples),
    timings=dict(report.timings),
    describe=report.describe,
  )
  for name in light_upload.REPORTED:
    out.dropped.pop(name, None)
    out.examples.pop(name, None)
  return out
