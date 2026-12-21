"""Active OpenPBR inputs the core does not render stop the upload and the Renderer
(`scene.model.unsupported`); inputs at their default, behind a closed gate or on a material
nothing shows pass."""

from __future__ import annotations

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.pipeline.gpu_scene.gpu_scene import camera_free
from raywarp.scene.model.material import INPUTS
from raywarp.scene.model.openpbr import COVERAGE, Status
from raywarp.scene.model.types import InstanceFlags
from raywarp.scene.model.unsupported import (
  DEPENDENT,
  GATE_WRITERS,
  UNSUPPORTED,
  InputUse,
  MaterialUse,
  Unsupported,
  UnsupportedInputError,
)

E = rw.scene.OpenPbrExtras


def _at(z: float) -> np.ndarray:
  return np.c_[np.eye(3), [0.0, 0.0, z]]


def _texture(b: rw.SceneBuilder) -> rw.scene.TextureRef:
  return rw.scene.TextureRef(b.add_texture(np.full((4, 4, 4), 200, np.uint8), colorspace="linear"))


def _scene(*materials: rw.Material, shown: tuple[int, ...] = (0,), textures: tuple[str, ...] = ()) -> rw.Scene:
  """A floor and one ball per entry of `shown` (an index into `materials`); `materials[0]` gets a
  texture bound to each input of `textures`."""
  b = rw.SceneBuilder()
  if textures:
    ref = _texture(b)
    first = materials[0]
    extras = first.extras or E()
    bound = tuple(sorted((*extras.textures, *((name, ref) for name in textures))))
    materials = (rw.Material(**{**vars(first), "extras": E(**{**_fields(extras), "textures": bound})}), *materials[1:])
  ids = [b.add_material(m) for m in materials]
  floor = b.add_material(rw.Material(name="floor"))
  b.add_instance("box", size=(2.0, 2.0, 0.05), material=floor, xform=_at(-0.05), path="/World/floor")
  for k, i in enumerate(shown):
    b.add_instance("sphere", size=(0.4, 0.0, 0.0), material=ids[i], xform=_at(0.4 + k), path=f"/World/ball{k}")
  return b.build()


def _fields(extras: rw.scene.OpenPbrExtras) -> dict[str, object]:
  return {name: getattr(extras, name) for name in type(extras).__dataclass_fields__}


def _active(field: str) -> rw.Material:
  """A material on which `field` is active (its gates on)."""
  values: dict[str, object] = {
    "thin_film_weight": E(thin_film_weight=1.0, thin_film_thickness=0.4),
    "transmission_scatter": E(transmission_scatter=(0.6, 0.6, 0.6), transmission_depth=0.5),
    "transmission_dispersion_scale": E(transmission_dispersion_scale=1.0),
    "coat_roughness_anisotropy": E(coat_roughness_anisotropy=0.5),
    "subsurface_scatter_anisotropy": E(subsurface_weight=1.0, subsurface_scatter_anisotropy=0.5),
    "geometry_tangent": E(),
    "geometry_coat_tangent": E(),
  }
  core = {"transmission_weight": 1.0} if "transmission_weight" in _gates(field) else {}
  if "coat_weight" in _gates(field):
    core["coat_weight"] = 1.0
  return rw.Material(extras=values[field], name="effect", **core)


def _gates(field: str) -> tuple[str, ...]:
  return next(u.gates for u in UNSUPPORTED if u.field == field)


def test_every_missing_input_is_refused_or_follows_a_refused_one():
  missing = {name for name, c in COVERAGE.items() if c.status is Status.MISSING}
  refused = {u.field for u in UNSUPPORTED}
  assert missing == refused | set(DEPENDENT)
  assert set(DEPENDENT.values()) <= refused and not refused & set(DEPENDENT)
  assert all(g in INPUTS for u in UNSUPPORTED for g in u.gates)


@pytest.mark.parametrize("field", [u.field for u in UNSUPPORTED])
def test_an_active_input_stops_the_upload_before_any_upload_work(field):
  textures = (field,) if field.startswith("geometry_") else ()
  scene = _scene(_active(field), textures=textures)
  with pytest.raises(UnsupportedInputError) as caught:
    rw.upload(scene, "cpu")
  e = caught.value
  assert (e.instance, e.material, e.field) == ("/World/ball0", "effect", field)
  assert isinstance(e, ValueError) and field in str(e) and "Fix:" in str(e)
  assert "gpu.upload" not in scene.report.timings


@pytest.mark.parametrize("field", ["thin_film_weight", "transmission_scatter", "coat_roughness_anisotropy"])
def test_a_texture_drives_an_input_whose_constant_is_zero(field):
  core = {"transmission_weight": 1.0, "coat_weight": 1.0}
  with pytest.raises(UnsupportedInputError, match=field):
    rw.upload(_scene(rw.Material(name="effect", **core), textures=(field,)), "cpu")


@pytest.mark.parametrize(
  ("material", "textures"),
  [
    (rw.Material(), ()),  # no extras at all
    (rw.Material(extras=E(thin_film_weight=0.0)), ()),  # zero weight
    (rw.Material(extras=E(thin_film_thickness=0.5)), ()),  # the default thickness alone
    (rw.Material(extras=E(thin_film_thickness=0.9, thin_film_ior=2.0)), ()),  # a film's shape without a film
    (rw.Material(extras=E(transmission_scatter=(0.6, 0.6, 0.6))), ()),  # transmission off
    (rw.Material(transmission_weight=1.0, extras=E(transmission_scatter_anisotropy=0.6)), ()),  # no scattering
    (rw.Material(transmission_weight=1.0, extras=E(transmission_dispersion_abbe_number=30.0)), ()),  # no dispersion
    (rw.Material(extras=E(coat_roughness_anisotropy=0.5)), ()),  # coat off
    (rw.Material(extras=E(subsurface_scatter_anisotropy=0.5)), ()),  # subsurface off
    (rw.Material(), ("geometry_coat_tangent",)),  # coat off
    (rw.Material(), ("thin_film_thickness", "transmission_scatter_anisotropy")),  # dependents only
  ],
)
def test_inactive_inputs_pass(material, textures):
  gpu = rw.upload(_scene(material, textures=textures), "cpu")
  gpu.material_use.check()


def test_an_instance_without_material_and_an_unused_material_pass():
  b = rw.SceneBuilder()
  b.add_material(rw.Material(extras=E(thin_film_weight=1.0), name="unused"))
  b.add_instance("sphere", size=(0.4, 0.0, 0.0), xform=_at(0.4), path="/World/bare")
  gpu = rw.upload(b.build(), "cpu")
  gpu.material_use.check()
  assert gpu.report.dropped["gpu.material.thin_film_weight"] == 1  # still reported, never shown


def test_a_material_selector_makes_every_material_a_candidate():
  scene = _scene(rw.Material(name="plain"), _active("thin_film_weight"), shown=(0,))
  gpu = rw.upload(scene, "cpu")
  gpu.material_use.check(dynamic={"material.base_color"})
  with pytest.raises(UnsupportedInputError, match=r"instance\.material") as caught:
    gpu.material_use.check(dynamic={"instance.material"})
  assert (caught.value.material, caught.value.field) == ("effect", "thin_film_weight")


def test_a_gate_written_per_world_activates_its_inputs():
  gpu = rw.upload(_scene(rw.Material(extras=E(coat_roughness_anisotropy=0.5), name="coat")), "cpu")
  gpu.material_use.check(dynamic={"material.specular_roughness"})
  for writer in ("material.coat_weight", "instance.shading"):
    with pytest.raises(UnsupportedInputError, match="coat_weight written per world"):
      gpu.material_use.check(dynamic={writer})


def test_a_deformable_material_is_checked():
  gpu = rw.upload(_scene(rw.Material(name="plain"), _active("thin_film_weight"), shown=(0,)), "cpu")
  gpu.material_use.check(deformables=[0, -1])
  with pytest.raises(UnsupportedInputError) as caught:
    gpu.material_use.check(deformables=[0, 1])
  assert caught.value.instance == "deformable 1"


def test_the_first_instance_then_the_table_order_is_reported():
  glass = rw.Material(transmission_weight=1.0, extras=E(transmission_dispersion_scale=1.0), name="glass")
  both = rw.Material(transmission_weight=1.0, extras=E(thin_film_weight=1.0, transmission_scatter=(0.5, 0.5, 0.5)), name="both")
  with pytest.raises(UnsupportedInputError) as caught:
    rw.upload(_scene(glass, both, shown=(1, 0)), "cpu")
  assert (caught.value.instance, caught.value.material, caught.value.field) == ("/World/ball0", "both", "thin_film_weight")


def test_the_renderer_refuses_before_building_anything():
  gpu = rw.upload(_scene(rw.Material(name="plain"), _active("thin_film_weight"), shown=(0,)), "cpu")
  with pytest.raises(UnsupportedInputError, match="thin_film_weight"):
    rw.Renderer(
      gpu,
      nworld=1,
      cameras=[rw.CameraSpec(fovy=60.0)],
      resolution=(8, 8),
      per_world=rw.PerWorld(material=["instance.material"]),
    )


def test_a_camera_invisible_instance_is_rendered_not_refused():
  """An instance without `InstanceFlags.PRIMARY_VISIBLE` is rendered for the other rays (camera
  rays pass it: `camera_free`), and nothing is dropped."""
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(extras=E(thin_film_thickness=0.9), name="plain"))
  flags = InstanceFlags.VISIBLE | InstanceFlags.CAST_SHADOW
  b.add_instance("sphere", size=(0.4, 0.0, 0.0), material=m, xform=_at(0.4), flags=flags, path="/World/shadow")
  gpu = rw.upload(b.build(), "cpu")
  assert camera_free(gpu)[gpu.rendered].tolist() == [True]
  assert dict(gpu.report.dropped) == {}


def test_a_scene_without_materials_passes():
  b = rw.SceneBuilder()
  b.add_instance("sphere", size=(0.4, 0.0, 0.0), xform=_at(0.4), path="/World/bare")
  rw.upload(b.build(), "cpu").material_use.check(dynamic={"instance.material", "material.coat_weight"})


# Uses a caller resolved itself (`MaterialUse.resolved`): hand-made rows on a hand-made record.
COAT_RULE = Unsupported(field="graph coat input", gates=("coat_weight",), reason="not wired", fix="disconnect it")
FREE_RULE = Unsupported(field="graph film input", gates=(), reason="not wired yet", fix="disconnect it")


def _use(
  *rows: dict[int, tuple[InputUse, ...]], shown: tuple[int, ...] = (0,), sets: dict[str, list[bool]] | None = None
) -> MaterialUse:
  """Three materials a, b, c (`sets`: their own fields), instances /i<k> showing `shown`, `rows` as
  `resolved`."""
  resolved = rows[0] if rows else {}
  fields = {k: np.array(v) for k, v in (sets or {}).items()}
  return MaterialUse(
    materials=("a", "b", "c"),
    sets=fields,
    gates={g: np.array([True, True, True]) for u in UNSUPPORTED if u.field in fields for g in u.gates},
    instances=tuple(f"/i{k}" for k in range(len(shown))),
    instance_material=np.array(shown, np.int32),
    resolved=resolved,
  )


def test_a_resolved_use_is_refused_without_any_field_set():
  use = _use({0: (InputUse(rule=FREE_RULE, detail="node 3"),)})
  with pytest.raises(UnsupportedInputError) as caught:
    use.check()
  assert (caught.value.instance, caught.value.material, caught.value.field) == ("/i0", "a", "graph film input")
  assert str(caught.value) == (
    "/i0: material 'a' sets graph film input [node 3]; raywarp does not render it (not wired yet). Fix: disconnect it"
  )


def test_resolved_rows_replace_the_material_fields_and_leave_the_others():
  film = [True, False, True]
  _use({0: ()}, sets={"thin_film_weight": film}).check()  # an empty row hides a's own fields
  with pytest.raises(UnsupportedInputError) as caught:
    _use({0: ()}, shown=(0, 2), sets={"thin_film_weight": film}).check()
  assert (caught.value.instance, caught.value.material, caught.value.field) == ("/i1", "c", "thin_film_weight")
  assert str(caught.value) == (
    "/i1: material 'c' sets thin_film_weight; raywarp does not render it (no thin-film iridescence). "
    "Fix: set thin_film_weight to 0 and unbind its texture"
  )


def test_a_closed_row_does_not_hide_the_next_row():
  rows = {0: (InputUse(rule=COAT_RULE, pending=("coat_weight",)), InputUse(rule=FREE_RULE, detail="node 7"))}
  with pytest.raises(UnsupportedInputError, match=r"graph film input \[node 7\]"):
    _use(rows).check()


def test_a_pending_gate_opens_only_with_its_writer():
  use = _use({0: (InputUse(rule=COAT_RULE, pending=("coat_weight",), detail="node 2"),)})
  use.check()
  use.check(dynamic={"material.base_color", "instance.material"})
  for writer in sorted(GATE_WRITERS["coat_weight"]):
    with pytest.raises(UnsupportedInputError) as caught:
      use.check(dynamic={writer})
    assert str(caught.value) == (
      "/i0: material 'a' sets graph coat input with coat_weight written per world [node 2]; raywarp does not render "
      "it (not wired). Fix: disconnect it"
    )


def test_a_material_selector_reaches_resolved_rows_of_unused_materials():
  use = _use({1: (InputUse(rule=FREE_RULE),)})
  use.check()
  with pytest.raises(UnsupportedInputError, match=r"through the per-world or binding table 'instance\.material'") as caught:
    use.check(dynamic={"instance.material"})
  assert (caught.value.instance, caught.value.material) == ("/i0", "b")


def test_a_deformable_reaches_resolved_rows_without_instances():
  use = _use({2: (InputUse(rule=FREE_RULE),)}, shown=())
  use.check()
  use.check(dynamic={"instance.material"})
  with pytest.raises(UnsupportedInputError) as caught:
    use.check(deformables=[-1, 2])
  assert (caught.value.instance, caught.value.material) == ("deformable 1", "c")


def test_resolved_rows_follow_the_instance_order():
  rows = {0: (InputUse(rule=FREE_RULE, detail="first"),), 1: (InputUse(rule=FREE_RULE, detail="second"),)}
  with pytest.raises(UnsupportedInputError, match=r"\[second\]") as caught:
    _use(rows, shown=(1, 0)).check()
  assert caught.value.instance == "/i0"
  _use(rows, shown=(-1, 2)).check()


def test_a_pending_gate_must_be_a_gate_of_its_rule():
  with pytest.raises(ValueError, match="not among its gates"):
    InputUse(rule=FREE_RULE, pending=("coat_weight",))
