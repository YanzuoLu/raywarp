"""SceneBuilder: what adapters and tests fill with meshes, images, materials, instances and lights
to make a `Scene`.

Format-neutral (numpy only): the USD and Newton adapters and the tests use it. Every `add_*`
validates its values (`checks`: finite, in range, ids of rows added before) and fails there with
a clear message. Meshes are deduplicated by content hash (`mesh_pool`), images by (source, size
cap, transfer), textures by (image, color space, wrap) and materials by value. Images are read and
decoded on a thread pool as they are registered, while the adapter still reads its source
(`blob.Ahead`); `build` writes them (and decodes the rest) straight into the texel blob (in
memory, or in the `.rayw` file).
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
from collections.abc import Callable, Sequence
from typing import Unpack, final

import numpy as np
import numpy.typing as npt

from raywarp.scene.build import displacement
from raywarp.scene.build.image_pool import ImagePool
from raywarp.scene.build.instance_pool import InstanceChunk, InstancePool
from raywarp.scene.build.mesh_pool import MeshAttributes, MeshPool
from raywarp.scene.images import blob, mips
from raywarp.scene.images import decode as imaging
from raywarp.scene.images.colorspace import ColorSpace, code, texel_transfer, texture_space
from raywarp.scene.images.mips import Transfer
from raywarp.scene.lighting import checks as light_checks
from raywarp.scene.model import checks, geometry, lights, rayw
from raywarp.scene.model.lights import Cameras, Environments, Lights
from raywarp.scene.model.material import Displacement, Material, OpenPbrExtras
from raywarp.scene.model.medium import Medium
from raywarp.scene.model.mesh_update import MeshCapacity, MeshUpdate, dynamic_parts, encode_parts, materials_of
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.shader_graph import BINDING_TEXTURE, LEAF_MATERIAL, GraphProgram, concatenate
from raywarp.scene.model.table import record_columns
from raywarp.scene.model.tables import Images, Instances, MaterialExtras, Materials, Textures, texel_digest
from raywarp.scene.model.types import (
  NO_MATERIAL,
  NO_MESH,
  NO_TEXTURE,
  Array,
  Camera,
  CameraId,
  EnvironmentId,
  ImageId,
  InstanceFlags,
  InstanceId,
  InstanceKind,
  Json,
  LightId,
  MaterialId,
  MeshId,
  Texels,
  TextureId,
  TextureRef,
  Wrap,
)
from raywarp.scene.model.xform import XformLike, as_xform


@final
class SceneBuilder:
  """Host-side scene assembly; `build()` returns the `Scene`.

  Attributes:
    report: load report shared with the adapter filling the builder.
    meta: metadata stored with the scene (and in its cache file).
    dependencies: the files the scene is read from (missing ones included); an adapter adds its
      own (layers, modules), the builder the image files.
    displacement_options: the limits of the displacement preparation at `build`.
  """

  def __init__(
    self, report: LoadReport | None = None, *, displacement_options: displacement.DisplacementOptions | None = None
  ) -> None:
    """An empty builder recording into `report` (a new one by default)."""
    self.report = LoadReport() if report is None else report
    self.meta: dict[str, Json] = {}
    self.dependencies: set[str] = set()
    self.displacement_options = displacement.DisplacementOptions() if displacement_options is None else displacement_options
    self._meshes = MeshPool()
    self._images = ImagePool(self.report, self.dependencies)
    # (image, color space code, wrap s, wrap t) of each texture.
    self._textures: list[tuple[ImageId, int, int, int]] = []
    self._texture_keys: dict[tuple[ImageId, int, int, int], TextureId] = {}
    self._materials: list[Material] = []
    self._material_keys: dict[Material, MaterialId] = {}
    self._graphs: dict[int, GraphProgram] = {}
    self._instances = InstancePool()
    self._lights: list[lights.Light] = []
    self._light_bodies: list[int] = []  # `Instances.bodies` index of each light's body (-1: static)
    self._envs: list[lights.EnvironmentLight] = []
    self._cameras: list[tuple[str, Camera]] = []
    # The writable meshes (`add_dynamic_mesh`), as `scene.meta["dynamic_meshes"]` stores them.
    self._dynamic: list[dict[str, Json]] = []

  # Meshes ---------------------------------------------------------------------------------------

  def add_mesh(self, points: npt.ArrayLike, tris: npt.ArrayLike, **attributes: Unpack[MeshAttributes]) -> MeshId:
    """Adds a triangle mesh (deduplicated by content); returns its mesh id.

    Args:
      points: (V, 3) finite vertex positions (local frame).
      tris: (T, 3) vertex indices, counter-clockwise front faces; at least one triangle.
      **attributes: normals, UVs, colors, two tangent layers and the optional original
        object-space and undisplaced corner normals (`mesh_pool.MeshAttributes`).

    Raises:
      ValueError: for a mesh without triangles, non-finite values or out-of-range indices.
    """
    (mesh,) = self._meshes.add(points, tris, attributes, report=self.report)
    if mesh == NO_MESH:
      raise ValueError("add_mesh: a mesh needs at least one triangle (add_mesh_parts allows empty parts)")
    return mesh

  def add_mesh_parts(
    self,
    points: npt.ArrayLike,
    tris: npt.ArrayLike,
    *,
    tri_part: npt.ArrayLike | None = None,
    nparts: int = 1,
    **attributes: Unpack[MeshAttributes],
  ) -> list[MeshId]:
    """Adds a mesh split into `nparts` meshes by `tri_part` (per-face materials).

    The parts share vertex, normal, UV, color and Generated ranges, but have their own triangles.
    Returns one mesh id per part (NO_MESH for a part without triangles). Attributes as `add_mesh`.
    Without `tri_part`, all triangles belong to part 0 and the remaining parts are empty.

    Raises:
      ValueError: for `nparts` below 1, a `tri_part` outside [0, nparts), non-finite values or
        out-of-range indices.
    """
    if nparts < 1:
      raise ValueError(f"add_mesh_parts: nparts must be at least 1, got {nparts}")
    return self._meshes.add(points, tris, attributes, report=self.report, tri_part=tri_part, nparts=nparts)

  def add_dynamic_mesh(
    self, asset: int, initial: MeshUpdate, *, materials: Sequence[int], capacity: MeshCapacity | None = None
  ) -> dict[int, MeshId]:
    """Declares writable mesh `asset` (`scene.model.mesh_update`), starting from `initial`;
    returns material row -> mesh id, one mesh (sub-slot) per row of `materials`.

    A Renderer rewrites the asset each frame (`Renderer.update_meshes`): every sub-slot holds the
    asset's triangles of its material, in their order, and shares its vertex range. An instance
    shows a sub-slot like any mesh (`add_instance("mesh", mesh=..., material=...)`, the sub-slot's
    material); an empty sub-slot is never hit. Instances of one asset share its deformation; an
    asset of the same content as another still keeps its own meshes. `capacity`: the asset's
    largest geometry over the frames (its slots are sized once, updates beyond it fail); None:
    the slots grow with the updates. The corner attributes of `initial` are the ones the asset
    carries in every frame. Include `initial.generated` to declare source coordinates (an empty
    (0, 3) array for a mesh that starts empty).

    Raises:
      ValueError: for an asset declared before or another than `initial.asset`, `initial` without
        triangles, without materials for several declared ones, a triangle material outside
        `materials`, or a `capacity` of another material count or below `initial`.
    """
    if not isinstance(initial, MeshUpdate):
      raise TypeError(f"add_dynamic_mesh: initial must be a MeshUpdate, got {type(initial).__name__}")
    rows = materials_of(materials)
    if initial.asset != asset or any(d["asset"] == asset for d in self._dynamic):
      raise ValueError(f"add_dynamic_mesh: asset {asset} is declared once, by its initial MeshUpdate (asset {initial.asset})")
    if initial.triangles is None:
      raise ValueError("add_dynamic_mesh: the initial MeshUpdate gives its triangles (an empty (0, 3) array: none)")
    part = dynamic_parts(initial, rows, where="add_dynamic_mesh")
    if capacity is not None:
      counts = np.bincount(part, minlength=len(rows))
      if (
        len(capacity.triangles) != len(rows)
        or capacity.vertices < len(initial.positions)
        or any(int(c) > n for c, n in zip(counts, capacity.triangles, strict=True))
      ):
        raise ValueError(
          f"add_dynamic_mesh: capacity {capacity} must give one triangle count per material {list(rows)} and "
          f"hold the initial {len(initial.positions)} vertices and {counts.tolist()} triangles"
        )
    meshes = self._meshes.add_dynamic(initial, part, len(rows))
    self._dynamic.append(
      {
        "asset": int(asset),
        "materials": list(rows),
        "meshes": [int(m) for m in meshes],
        "attributes": sorted(initial.attributes()),
        "generated": initial.generated is not None,
        "parts": encode_parts(part),
        "capacity": None if capacity is None else {"vertices": capacity.vertices, "triangles": list(capacity.triangles)},
      }
    )
    return dict(zip(rows, meshes, strict=True))

  # Images, textures, materials ----------------------------------------------------------------

  def add_image(
    self,
    source: str | os.PathLike[str] | Array | imaging.UdimSet,
    *,
    max_size: int | None = None,
    transfer: Transfer = "srgb",
  ) -> ImageId:
    """Registers an image (decoded at `build`); returns its id, NO_IMAGE if the file (a UDIM
    set: any tile) is unusable.

    Keyed by its 8-bit `transfer` too ("linear", "srgb" or a pure gamma's exponent): mips filter
    in linear space. An array is (h, w) or (h, w, 1-4) uint8 or floating point (finite), at
    least 1 x 1. A UDIM set (`images.decode.UdimSet`) is one atlas of its tiles, `max_size`
    capping the whole atlas.

    Raises:
      ValueError: for a `max_size` below 1 or an array of another shape, dtype or a NaN / inf.
    """
    mips.check_transfer(transfer, "add_image")
    return self._images.add(source, max_size=max_size, transfer=transfer)

  def add_derived_image(self, derived: imaging.Derived) -> ImageId:
    """Registers an image computed at build time from image files (`images.Derived`); returns its
    id, NO_IMAGE if a source file is missing or unsupported (reported).

    Raises:
      ValueError: for a source that is not an image file (an array or a derived image).
    """
    return self._images.add_derived(derived)

  def add_texture(
    self,
    image: str | os.PathLike[str] | Array | imaging.UdimSet | ImageId,
    *,
    colorspace: ColorSpace | str = ColorSpace.SRGB_REC709,
    wrap: tuple[int | str, int | str] = (Wrap.REPEAT, Wrap.REPEAT),
    max_size: int | None = None,
  ) -> TextureId:
    """A sampler over an image (a path, an array, a UDIM set or an `add_image` id); NO_TEXTURE if
    unusable.

    Raises:
      ValueError: for an unknown color space or wrap mode, a wrap that is not an (s, t) pair, an
        image id not added (-1 gives NO_TEXTURE) or a bad `max_size` / array (`add_image`).
    """
    cs = texture_space(colorspace, where="add_texture")
    if isinstance(wrap, str | int) or len(wrap) != 2:  # (s, t)
      raise ValueError(f"add_texture: wrap is the (s, t) pair of wrap modes, got {wrap!r}")
    ws, wt = (checks.named("wrap", w, Wrap, where="add_texture") for w in wrap)
    if isinstance(image, (int, np.integer)):
      image_id = ImageId(checks.index("image", image, len(self._images), where="add_texture"))
    else:
      image_id = self.add_image(image, max_size=max_size, transfer=texel_transfer(cs))
    if image_id < 0:
      return NO_TEXTURE
    key = (image_id, code(cs), int(ws), int(wt))
    if key not in self._texture_keys:
      self._texture_keys[key] = TextureId(len(self._textures))
      self._textures.append(key)
    return self._texture_keys[key]

  def add_material(self, material: Material) -> MaterialId:
    """Adds an OpenPBR material (deduped by value, its `name` included: two source materials of
    equal values stay two rows, so a per-material write by name reaches only its own instances;
    all-default extras become None); returns its id.

    Raises:
      ValueError: for a value out of its range or a texture not added (`checks.material`).
    """
    if material.displacement is not None:
      checks.material(material, len(self._textures))
      amount = material.displacement.amount
      if isinstance(amount, TextureRef) and amount.scale[amount.channel] == 0.0:
        amount = amount.bias[amount.channel]
      material = dataclasses.replace(material, displacement=None if amount == 0.0 else Displacement(amount=amount))
    if material.extras == OpenPbrExtras():  # no extras: one table row less, dedup with `extras=None`
      material = dataclasses.replace(material, extras=None)
    try:
      hash(material)
    except TypeError:  # a list / array where a tuple goes: the check names the field
      checks.material(material, len(self._textures))
      raise
    if material not in self._material_keys:
      checks.material(material, len(self._textures))
      self._material_keys[material] = MaterialId(len(self._materials))
      self._materials.append(material)
    return self._material_keys[material]

  def set_material_graph(self, material: int, program: GraphProgram) -> None:
    """Shades material `material` through the node graph `program` (one root row, e.g. from
    `shader_graph.GraphBuilder.build`), replacing its earlier graph. Its leaves name materials
    added without a graph, its IMAGE bindings textures added; the scene's graph tables relocate
    every material's program (`shader_graph.concatenate`).

    Raises:
      ValueError: for a material not added, a program of several roots, or a leaf material or
        texture not added (a leaf material with a graph of its own: when the scene is built).
    """
    m = checks.index("material", material, len(self._materials), where="set_material_graph", optional=False)
    if program.nmaterial != 1:
      raise ValueError(f"set_material_graph: a material's program has one root row, has {program.nmaterial}")
    for base in program.leaves[:, LEAF_MATERIAL].tolist():
      checks.index("leaf material", base, len(self._materials), where="set_material_graph", optional=False)
    for texture in program.bindings[:, BINDING_TEXTURE].tolist():
      if texture >= len(self._textures):
        raise ValueError(f"set_material_graph: texture {texture} not added ({len(self._textures)} textures)")
    self._graphs[m] = program

  @property
  def materials(self) -> tuple[Material, ...]:
    """The materials added so far (material id = index)."""
    return tuple(self._materials)

  def material(self, material: MaterialId) -> Material:
    """Material `material` (an id `add_material` returned), without copying the list.

    Raises:
      ValueError: for an id not added (NO_MATERIAL included).
    """
    return self._materials[checks.index("material", material, len(self._materials), where="material", optional=False)]

  # Instances, lights, environments, cameras ----------------------------------------------------

  def add_instance(  # noqa: PLR0913 (keyword-only instance columns)
    self,
    kind: int | str,
    *,
    mesh: MeshId = NO_MESH,
    material: MaterialId = NO_MATERIAL,
    size: Sequence[float] = (0.0, 0.0, 0.0),
    xform: XformLike = None,
    color: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    flags: int = InstanceFlags.DEFAULT,
    segment: int | None = None,
    path: str | None = None,
    body: str | None = None,
    source: int = -1,
    label: str | None = None,
  ) -> InstanceId:
    """Adds one instance; returns its index. `segment` defaults to the instance index; `source` is
    its id in what the adapter binds (`Instances.source`: a Newton shape; -1 none); `label` its
    semantic class (`Instances.label`). `xform` is None (identity), (3, 4) or homogeneous (4, 4),
    never a batch. A fourth row must be (0, 0, 0, 1). Validated as `add_instances`."""
    return InstanceId(
      self.add_instances(
        kind,
        xforms=as_xform(xform)[None],
        mesh=mesh,
        material=material,
        size=size,
        color=color,
        flags=flags,
        segment=segment,
        paths=None if path is None else [path],
        body=body,
        source=source,
        labels=None if label is None else [label],
      ).start
    )

  def _instance_kind(self, kind: int | str, mesh: MeshId, material: MaterialId) -> InstanceKind:
    """The validated kind of instances of `mesh` (required by mesh instances) and `material`.

    Raises:
      ValueError: for an unknown kind, or a mesh / material id not added.
    """
    k = checks.named("kind", kind, InstanceKind, where="add_instances")
    where = f"add_instances {k.name.lower()}"
    checks.index("mesh", mesh, len(self._meshes), where=where, optional=k != InstanceKind.MESH)
    checks.index("material", material, len(self._materials), where=where)
    return k

  def add_instances(  # noqa: PLR0913 (keyword-only instance columns)
    self,
    kind: int | str,
    *,
    xforms: npt.ArrayLike,
    mesh: MeshId = NO_MESH,
    material: MaterialId = NO_MATERIAL,
    size: Sequence[float] = (0.0, 0.0, 0.0),
    color: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    flags: int = InstanceFlags.DEFAULT,
    segment: int | None = None,
    paths: Sequence[str] | None = None,
    body: str | None = None,
    source: int = -1,
    labels: Sequence[str] | None = None,
  ) -> range:
    """Adds N instances of one shape at `xforms` (N, 3|4, 4) (vectorised PointInstancer path);
    `labels`: each one's semantic class ("" or None: none). Fourth rows must be (0, 0, 0, 1).

    Raises:
      ValueError: for an unknown kind or flag, a mesh instance without a mesh, a mesh / material
        id not added, transforms with another shape, non-affine or non-finite float32 values,
        a negative or non-finite size or color, a `segment` / `source` below -1, or
        `paths` / `labels` not holding one entry per instance.
    """
    k = self._instance_kind(kind, mesh, material)
    where = f"add_instances {k.name.lower()}"
    for name, value in (("segment", -1 if segment is None else segment), ("source", source)):
      checks.in_range(name, value, where, low=-1)
    transforms = checks.finite_array("xforms", xforms, where)
    if transforms.ndim != 3 or transforms.shape[1:] not in ((3, 4), (4, 4)):
      raise ValueError(f"{where}: xforms must have shape (N, 3, 4) or (N, 4, 4), got {transforms.shape}")
    if transforms.shape[1] == 4 and not np.allclose(transforms[:, 3, :], (0.0, 0.0, 0.0, 1.0), atol=1e-5, rtol=0.0):
      raise ValueError(f"{where}: xforms must have affine last rows (0, 0, 0, 1)")
    with np.errstate(over="ignore"):
      stored = transforms[:, :3, :].astype(np.float32)
    if not np.all(np.isfinite(stored)):
      raise ValueError(f"{where}: xforms must contain finite float32 values")
    chunk = InstanceChunk(
      kind=k,
      xforms=stored,
      mesh=mesh,
      material=material,
      size=checks.color("size", size, where),
      color=checks.color("color", color, where, size=4),
      flags=checks.flags("flags", flags, InstanceFlags, where=where),
      segment=segment,
      source=source,
    )
    return self._instances.add(chunk, paths=paths, body=body, labels=labels)

  def add_light(self, light: lights.Light) -> LightId:
    """Adds a canonical UsdLux light; ValueError for an invalid one (`light_checks.check_light`)."""
    light_checks.check_light(
      light, ntexture=len(self._textures), ninstance=len(self._instances), where=f"add_light {light.path!r}"
    )
    self._lights.append(light)
    self._light_bodies.append(self._instances.bodies.add(light.body))
    return LightId(len(self._lights) - 1)

  def add_environment(self, env: lights.EnvironmentLight) -> EnvironmentId:
    """Adds a canonical UsdLux environment; ValueError for an invalid one (`check_environment`)."""
    light_checks.check_environment(env, ntexture=len(self._textures), where=f"add_environment {env.path!r}")
    self._envs.append(env)
    return EnvironmentId(len(self._envs) - 1)

  def add_camera(self, name: str, camera: Camera) -> CameraId:
    """Adds a named camera; returns its index.

    Raises:
      ValueError: for a camera value out of range (`checks.camera`).
    """
    checks.camera(camera, f"add_camera {name!r}")
    self._cameras.append((name, camera))
    return CameraId(len(self._cameras) - 1)

  # Build ----------------------------------------------------------------------------------------

  @property
  def nmesh(self) -> int:
    """Number of meshes."""
    return len(self._meshes)

  @property
  def ninstance(self) -> int:
    """Number of instances."""
    return len(self._instances)

  def read_states(self) -> dict[str, rayw.Dependency]:
    """The state of every image file read so far (fstat when read: `rayw.record` reuses them),
    once the reads ahead are done."""
    return self._images.read_states()

  def instance_xforms(self) -> np.ndarray[[int, 3, 4], np.dtype[np.float32]]:
    """The (N, 3, 4) transforms of the instances added so far (float32, as stored)."""
    return self._instances.xforms()

  def instance_paths(self) -> list[str]:
    """Source prim paths of all instances added so far ("" for unnamed)."""
    table = self._instances.table()
    paths = table.paths.tolist()
    return [paths[int(i)] if int(i) >= 0 else "" for i in table.prim]

  def set_light_linking(
    self,
    *,
    light_link: Sequence[int] | None = None,
    shadow_link: Sequence[int] | None = None,
    inst_light_link: Sequence[int] | None = None,
    inst_shadow_link: Sequence[int] | None = None,
  ) -> None:
    """Sets 64-bit lightLink / shadowLink bitmasks on lights and instances (stored in `meta`)."""
    data: dict[str, Json] = {}
    if light_link is not None:
      data["light_link"] = [v & 0xFFFFFFFFFFFFFFFF for v in light_link]
    if shadow_link is not None:
      data["shadow_link"] = [v & 0xFFFFFFFFFFFFFFFF for v in shadow_link]
    if inst_light_link is not None:
      data["inst_light_link"] = [v & 0xFFFFFFFFFFFFFFFF for v in inst_light_link]
    if inst_shadow_link is not None:
      data["inst_shadow_link"] = [v & 0xFFFFFFFFFFFFFFFF for v in inst_shadow_link]
    if data:
      self.meta["light_linking"] = data

  def set_world_medium(self, medium: Medium | None) -> None:
    """Sets the homogeneous medium filling the world outside every closed solid (stored in
    `meta`; None: vacuum). A medium that extinguishes light makes the environment behind an
    unbounded distance of it black, as an infinite slab does."""
    if medium is None:
      self.meta.pop("world_medium", None)
    else:
      self.meta["world_medium"] = medium.as_json()  # pyrefly: ignore[bad-assignment]

  def set_material_medium(self, material: MaterialId, medium: Medium | None) -> None:
    """Sets the homogeneous medium inside the closed solids of `material` in place of its OpenPBR
    transmission volume, e.g. a Blender volume closure (`scene.model.medium`; stored in `meta`;
    None: the OpenPBR volume again). The upload raises unless the material is a solid
    (transmission_weight 1, not thin-walled)."""
    media = dict(self.meta.get("material_media") or {})  # pyrefly: ignore[no-matching-overload]
    if medium is None:
      media.pop(str(int(material)), None)
    else:
      media[str(int(material))] = medium.as_json()
    if media:
      self.meta["material_media"] = media  # pyrefly: ignore[bad-assignment]
    else:
      self.meta.pop("material_media", None)

  def _scene(self, images: Images, probed: Sequence[blob.Probed]) -> Scene:
    """The scene of every table (`images`: the image rows; its texel blob comes later)."""
    tex = np.asarray(self._textures, dtype=np.int64).reshape(-1, 4)
    cameras = [c for _, c in self._cameras]
    instances = self._instances.table()
    if self._dynamic:
      self._check_dynamic(instances)
      self.meta["dynamic_meshes"] = list(self._dynamic)
    with self.report.timer("build.displacement"):
      displacement.prepare(
        self._meshes,
        instances,
        self._materials,
        self._textures,
        self._images.sources,
        probed,
        self.displacement_options,
        self.report,
      )
    return Scene(
      meshes=self._meshes.table(),
      instances=instances,
      materials=Materials.from_materials(self._materials),
      material_extras=MaterialExtras.from_materials(self._materials),
      textures=Textures.from_columns({"image": tex[:, 0], "colorspace": tex[:, 1], "wrap": tex[:, 2:4]}),
      images=images,
      lights=Lights.from_records(self._lights, bodies=self._light_bodies),
      environments=Environments.from_records(self._envs),
      cameras=Cameras.from_columns(record_columns(cameras, Cameras.SCHEMA), {"names": [n for n, _ in self._cameras]}),
      graph=concatenate(self._graphs, len(self._materials)) if self._graphs else None,
      report=self.report,
      meta=self.meta,
    )

  def _check_dynamic(self, instances: Instances) -> None:
    """Checks the writable meshes against the scene: their materials exist, and no instance
    displaces one (displacement refines a mesh once, at build).

    Raises:
      ValueError: for a declared material row beyond the materials or a displaced writable mesh.
    """
    nmat = len(self._materials)
    writable = {m for d in self._dynamic for m in d["meshes"]}  # type: ignore[union-attr]
    for d in self._dynamic:
      rows = d["materials"]
      if max(rows) >= nmat:  # type: ignore[arg-type]
        raise ValueError(f"add_dynamic_mesh: asset {d['asset']} declares material rows {rows}, the scene has {nmat}")
    mesh, mat = np.asarray(instances.mesh), np.asarray(instances.material)
    for i in np.flatnonzero(np.isin(mesh, list(writable))).tolist():
      m = int(mat[i])
      spec = self._materials[m].displacement if 0 <= m < nmat else None
      if spec is not None and spec.amount != 0.0:
        raise ValueError(
          f"instance {i}: writable mesh {int(mesh[i])} with displaced material {m}: displacement refines static meshes only"
        )

  def _prepare_rayw_meshes(self, scene: Scene) -> Scene:
    """Runs Morton mesh reordering once and precomputes exact per-mesh bound radii and raw array
    digests into `self.meta` so warm `.rayw` uploads skip copying, sorting and rehashing."""
    with self.report.timer("build.morton_reorder"):
      writable = frozenset(int(m) for d in self._dynamic for m in d["meshes"])  # type: ignore[union-attr]
      reordered, n_morton = geometry.morton_reorder_table(scene.meshes, skip=writable)
    if n_morton:
      scene = dataclasses.replace(scene, meshes=reordered)
      self.report.count("build.meshes_morton_reordered", n_morton)
    self.meta["morton_reordered"] = True
    hm = scene.meshes
    if len(hm):
      pts_all = hm.points
      radii: list[Json] = [
        _mesh_radius(pts_all[int(hm.vert_adr[i]) : int(hm.vert_adr[i]) + int(hm.vert_num[i])]) for i in range(len(hm))
      ]
      self.meta["mesh_radii"] = radii
      self.meta["mesh_digests"] = {
        "points": _array_digest(np.ascontiguousarray(hm.points, np.float32).reshape(-1, 3)),
        "tris": _array_digest(np.ascontiguousarray(hm.tris, np.int32).reshape(-1, 3)),
        **({name: _array_digest(np.ascontiguousarray(getattr(hm, name))) for name in ("generated", "generated_adr")}
           if len(hm.generated) else {}),
      }
    return scene

  def _unfoldable_images(self) -> set[int]:
    """Image ids whose dimensions must stay intact (Wrap.BLACK border or environment maps)."""
    border = {int(img_id) for img_id, _cs, ws, wt in self._textures if ws == Wrap.BLACK or wt == Wrap.BLACK}
    envs = {int(self._textures[e.texture][0]) for e in self._envs if e.texture >= 0}
    return border | envs

  def build(
    self,
    path: str | os.PathLike[str] | None = None,
    *,
    mips: bool = False,
    threads: int | None = None,
    compress: bool | rayw.Compression = False,
  ) -> Scene:
    """Assembles the scene and decodes its images.

    Args:
      path: write the scene to this `.rayw` file while decoding (images are decoded straight
        into the file) and return it memory-mapped from there.
      mips: store full mip chains (box filter; sRGB filtered in linear space).
      threads: image decode threads, at least 1 (None: the CPU count, at most 32).
      compress: False (default, zero-copy mmap) or True / "auto" / "lz4" / "zlib" for
        block-compressed `.rayw` output when `path` is given.

    Raises:
      ValueError: for `threads` below 1.
    """
    blob.worker_count(threads)  # validated before any work
    report = self.report
    fold_constant = path is not None
    unfoldable = self._unfoldable_images() if fold_constant else set()
    fold_flags = [i not in unfoldable for i in range(len(self._images))] if fold_constant else None
    # Images: the reads ahead (probed, some decoded), then the blob layout (pre-decode deduped).
    layout, images, probed, canonical = self._images.layout(mips=mips, fold_constant=fold_flags)
    with report.timer("build.tables"):
      scene = self._scene(images, probed)
    self.meta["mips"] = mips
    if fold_constant:
      scene = self._prepare_rayw_meshes(scene)

    digests = scene.images.digest
    actual_sizes = [0] * len(scene.images) if fold_constant else None
    folded_orig: list[tuple[int, int] | None] = [None] * len(scene.images) if fold_constant else []

    def decode(sink: blob.Sink) -> None:
      """Decodes every canonical image into `sink`, recording its content digest (`Images.digest`),
      and propagates digests/dimensions to pre-decode byte-hash duplicates."""

      def digested(i: int, levels: list[Texels]) -> None:
        """Records image `i`'s content digest, then hands its levels to `sink`."""
        digests[i] = texel_digest(levels)
        if actual_sizes is not None:
          actual_sizes[i] = sum(lv.nbytes for lv in levels)
        if fold_flags is not None and fold_flags[i] and len(levels) == 1 and levels[0].shape[:2] == (1, 1):
          ow, oh = int(scene.images.width[i]), int(scene.images.height[i])
          if ow > 1 or oh > 1:
            folded_orig[i] = (ow, oh)
            scene.images.width[i] = 1
            scene.images.height[i] = 1
            scene.images.levels[i] = 1
        sink(i, levels)

      self._images.decode(layout, probed, digested, threads=threads, fold_constant=fold_flags, canonical=canonical)
      _propagate_duplicates(scene.images, canonical, digests, actual_sizes, folded_orig)

    def compact(move: Callable[[int, int, int], None]) -> int:
      """Stores each image content once (`blob.compaction`: `move(source, destination, bytes)`
      in blob order, the offsets rewritten); the compacted blob's size."""
      plan = blob.compaction(layout, digests, sizes=actual_sizes)
      for source, destination, nbytes in plan.moves:
        move(source, destination, nbytes)
      scene.images.offset[:] = plan.offsets
      if plan.shared:
        report.count("images.shared_content", plan.shared)
      return plan.total

    if path is None:
      return _build_in_memory(scene, layout, digests, decode, compact)

    if compress is not False and compress != "none":
      built = _build_in_memory(scene, layout, digests, decode, compact)
      _record_folded_images(self.meta, report, built.images, unfoldable, folded_orig)
      built.save(path, compress=compress, threads=threads)
      return Scene.load(path)

    def write_blob(writer: rayw.Writer) -> None:
      """Decodes the images straight into the file's blob, then stores each content once."""
      decode(layout.sink(lambda offset, level: writer.write("images.data", level, offset)))
      _record_folded_images(self.meta, report, scene.images, unfoldable, folded_orig)
      writer.shrink("images.data", compact(lambda s, d, n: writer.move("images.data", s, d, n)))

    # The blob is written while decoding: the scene holds a zero-stride placeholder of its size.
    scene.images.data = np.broadcast_to(np.zeros(1, np.uint8), (layout.total,))
    scene.save(path, {"images.data": write_blob})
    return Scene.load(path)


def _record_folded_images(
  meta: dict[str, Json],
  report: LoadReport,
  images: Images,
  unfoldable: set[int],
  folded_orig: list[tuple[int, int] | None],
) -> None:
  """Records constant-image folding metadata in `meta` and `report`."""
  meta["constant_images_folded"] = True
  meta["constant_images_count"] = len(images)
  if unfoldable:
    unfoldable_list: list[Json] = [*sorted(unfoldable)]
    meta["constant_images_unfoldable"] = unfoldable_list
  folded_map: dict[str, Json] = {str(i): [sz[0], sz[1]] for i, sz in enumerate(folded_orig) if sz is not None}
  if folded_map:
    meta["folded_image_sizes"] = folded_map
    report.count("images.constant_folded", len(folded_map))


def _mesh_radius(points: Array) -> float:
  """Exact `max |p|` over a mesh's local `(V, 3)` vertices (0 for an empty slice)."""
  if not len(points):
    return 0.0
  r2 = float(np.einsum("ij,ij->i", points, points).max())
  if np.isfinite(r2):
    return float(np.sqrt(r2))
  p64 = points.astype(np.float64)
  return float(np.sqrt((p64 * p64).sum(axis=1).max()))


def _propagate_duplicates(
  images: Images,
  canonical: Sequence[int],
  digests: np.ndarray[[int, int], np.dtype[np.uint8]],
  actual_sizes: list[int] | None,
  folded_orig: list[tuple[int, int] | None],
) -> None:
  """Copies decoded digests, sizes and folded dimensions from canonical entries to duplicates."""
  for i, canon in enumerate(canonical):
    if canon == i:
      continue
    digests[i] = digests[canon]
    if actual_sizes is not None:
      actual_sizes[i] = actual_sizes[canon]
    if folded_orig and folded_orig[canon] is not None:
      folded_orig[i] = folded_orig[canon]
      images.width[i] = images.width[canon]
      images.height[i] = images.height[canon]
      images.levels[i] = images.levels[canon]


def _build_in_memory(
  scene: Scene,
  layout: blob.BlobLayout,
  digests: np.ndarray[[int, int], np.dtype[np.uint8]],
  decode: Callable[[blob.Sink], None],
  compact: Callable[[Callable[[int, int, int], None]], int],
) -> Scene:
  """Decodes and compacts `scene`'s images into an in-memory read-only texel blob."""
  data = np.zeros(layout.total, np.uint8)  # the alignment padding stays 0 (deterministic files)

  def copy(offset: int, level: Texels) -> None:
    """Copies a decoded level into the in-memory blob."""
    data[offset : offset + level.nbytes] = level.reshape(-1).view(np.uint8)

  def move(source: int, destination: int, nbytes: int) -> None:
    """Moves bytes of the in-memory blob down."""
    data[destination : destination + nbytes] = data[source : source + nbytes]

  decode(layout.sink(copy))
  total = compact(move)
  data = data if total == len(data) else data[:total].copy()
  # Read-only, as a loaded scene's: an in-place edit would silently differ from the digests.
  data.setflags(write=False)
  digests.setflags(write=False)
  scene.images.data = data
  return scene


def _array_digest(host: Array) -> str:
  """Content digest matching `core.pipeline.platform.bake_cache.array_digest` (NumPy-only)."""
  a = np.ascontiguousarray(host)
  h = hashlib.blake2b(digest_size=16)
  h.update(repr((a.dtype.str, a.shape)).encode())
  h.update(a.data)
  return h.hexdigest()
