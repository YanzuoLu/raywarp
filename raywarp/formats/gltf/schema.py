"""Fast stdlib JSON / GLB parser and lightweight typed glTF 2.0 document classes.

Parses `.gltf` (UTF-8 JSON) and `.glb` (glTF 2.0 binary container: 12-byte header + JSON chunk +
optional lazy BIN chunk) directly with `json.loads()` into `__slots__` dataclasses, eliminating the
multi-minute `dataclasses_json` reflection stall on large assets (6,000+ nodes, 500+ meshes) and
requiring zero third-party glTF libraries at runtime.
"""

from __future__ import annotations

import dataclasses
import json
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Final, cast, final

# GLB container header & chunk constants (glTF 2.0 §4.4).
_GLB_MAGIC: Final = b"glTF"
_GLB_VERSION: Final = 2
_CHUNK_JSON: Final = 0x4E4F534A  # b"JSON"
_CHUNK_BIN: Final = 0x004E4942  # b"BIN\0"
_GLB_HEADER_SIZE: Final = 12
_CHUNK_HEADER_SIZE: Final = 8
# Default glTF 2.0 primitive mode (TRIANGLES) and sampler wrap (REPEAT).
_DEFAULT_MODE: Final = 4
_DEFAULT_WRAP: Final = 10497
# Standard primitive attribute names kept as slots on `Attributes`.
_STANDARD_ATTRS: Final = frozenset(
  {
    "POSITION",
    "NORMAL",
    "TANGENT",
    "TEXCOORD_0",
    "TEXCOORD_1",
    "COLOR_0",
    "JOINTS_0",
    "WEIGHTS_0",
  }
)

type RawDict = dict[str, object]


def _ext(d: RawDict) -> dict[str, object]:
  """Returns `d["extensions"]` as a dict, or `{}` when absent."""
  v = d.get("extensions")
  return v if isinstance(v, dict) else {}


def _opt_int(v: object) -> int | None:
  """Returns `v` as an int when present (else None)."""
  return None if v is None else int(cast("int | float", v))


def _opt_float(v: object) -> float | None:
  """Returns `v` as a float when present (else None)."""
  return None if v is None else float(cast("int | float", v))


def _opt_str(v: object) -> str | None:
  """Returns `v` as a str when present (else None)."""
  return None if v is None else str(v)


def _opt_float_list(v: object) -> list[float] | None:
  """Returns `v` as a list of floats when present (else None)."""
  if v is None:
    return None
  return cast("list[float]", v)


def _opt_int_list(v: object) -> list[int] | None:
  """Returns `v` as a list of ints when present (else None)."""
  if v is None:
    return None
  return cast("list[int]", v)


def _raw_list(d: RawDict, key: str) -> list[RawDict]:
  """Returns `d[key]` as a list of JSON objects (or `[]` when absent)."""
  v = d.get(key)
  return cast("list[RawDict]", v) if isinstance(v, list) else []


def _str_list(d: RawDict, key: str) -> list[str]:
  """Returns `d[key]` as a list of strings (or `[]` when absent)."""
  v = d.get(key)
  return cast("list[str]", v) if isinstance(v, list) else []


@final
@dataclasses.dataclass(slots=True)
class TextureInfo:
  """glTF 2.0 `textureInfo` object (§5.29)."""

  index: int | None = None
  texCoord: int | None = 0
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class NormalMaterialTexture:
  """glTF 2.0 `material.normalTextureInfo` object (§5.20)."""

  index: int | None = None
  texCoord: int | None = 0
  scale: float | None = 1.0
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class OcclusionTextureInfo:
  """glTF 2.0 `material.occlusionTextureInfo` object (§5.21)."""

  index: int | None = None
  texCoord: int | None = 0
  strength: float | None = 1.0
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class PbrMetallicRoughness:
  """glTF 2.0 `material.pbrMetallicRoughness` object (§5.22)."""

  baseColorFactor: list[float] | None = None
  baseColorTexture: TextureInfo | None = None
  metallicFactor: float | None = 1.0
  roughnessFactor: float | None = 1.0
  metallicRoughnessTexture: TextureInfo | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class Material:
  """glTF 2.0 `material` object (§5.19)."""

  name: str | None = None
  pbrMetallicRoughness: PbrMetallicRoughness | None = None
  normalTexture: NormalMaterialTexture | None = None
  occlusionTexture: OcclusionTextureInfo | None = None
  emissiveTexture: TextureInfo | None = None
  emissiveFactor: list[float] | None = None
  alphaMode: str | None = "OPAQUE"
  alphaCutoff: float | None = 0.5
  doubleSided: bool = False
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class Texture:
  """glTF 2.0 `texture` object (§5.28)."""

  sampler: int | None = None
  source: int | None = None
  name: str | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class GltfImage:
  """glTF 2.0 `image` object (§5.18)."""

  uri: str | None = None
  mimeType: str | None = None
  bufferView: int | None = None
  name: str | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class Sampler:
  """glTF 2.0 `sampler` object (§5.26)."""

  magFilter: int | None = None
  minFilter: int | None = None
  wrapS: int | None = _DEFAULT_WRAP
  wrapT: int | None = _DEFAULT_WRAP
  name: str | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class AccessorSparseIndices:
  """glTF 2.0 `accessor.sparse.indices` object (§5.3)."""

  bufferView: int = 0
  byteOffset: int | None = 0
  componentType: int = 0
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class AccessorSparseValues:
  """glTF 2.0 `accessor.sparse.values` object (§5.4)."""

  bufferView: int = 0
  byteOffset: int | None = 0
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class AccessorSparse:
  """glTF 2.0 `accessor.sparse` object (§5.2)."""

  count: int | None = None
  indices: AccessorSparseIndices | None = None
  values: AccessorSparseValues | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class Accessor:
  """glTF 2.0 `accessor` object (§5.1)."""

  bufferView: int | None = None
  byteOffset: int | None = 0
  componentType: int = 0
  normalized: bool = False
  count: int = 0
  type: str = ""
  max: list[float] | None = None
  min: list[float] | None = None
  sparse: AccessorSparse | None = None
  name: str | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class BufferView:
  """glTF 2.0 `bufferView` object (§5.11)."""

  buffer: int = 0
  byteOffset: int | None = 0
  byteLength: int | None = None
  byteStride: int | None = None
  target: int | None = None
  name: str | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class Buffer:
  """glTF 2.0 `buffer` object (§5.10)."""

  uri: str | None = None
  byteLength: int = 0
  name: str | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class Attributes:
  """glTF 2.0 `mesh.primitive.attributes` map (standard slots plus dynamic `TEXCOORD_2+` etc.)."""

  POSITION: int | None = None
  NORMAL: int | None = None
  TANGENT: int | None = None
  TEXCOORD_0: int | None = None
  TEXCOORD_1: int | None = None
  COLOR_0: int | None = None
  JOINTS_0: int | None = None
  WEIGHTS_0: int | None = None
  _extra: dict[str, int] | None = None

  def __getattr__(self, name: str) -> int:
    """Looks up non-standard attribute keys such as `TEXCOORD_2` or `COLOR_1`."""
    extra = self._extra
    if extra is not None and name in extra:
      return extra[name]
    raise AttributeError(name)


@final
@dataclasses.dataclass(slots=True)
class Primitive:
  """glTF 2.0 `mesh.primitive` object (§5.24)."""

  attributes: Attributes = dataclasses.field(default_factory=Attributes)
  indices: int | None = None
  material: int | None = None
  mode: int | None = _DEFAULT_MODE
  targets: list[Attributes] = dataclasses.field(default_factory=list)
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class Mesh:
  """glTF 2.0 `mesh` object (§5.23)."""

  primitives: list[Primitive] = dataclasses.field(default_factory=list)
  name: str | None = None
  weights: list[float] | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class Node:
  """glTF 2.0 `node` object (§5.25)."""

  mesh: int | None = None
  camera: int | None = None
  children: list[int] | None = None
  matrix: list[float] | None = None
  translation: list[float] | None = None
  rotation: list[float] | None = None
  scale: list[float] | None = None
  name: str | None = None
  skin: int | None = None
  weights: list[float] | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class Scene:
  """glTF 2.0 `scene` object (§5.27)."""

  nodes: list[int] | None = None
  name: str | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class Perspective:
  """glTF 2.0 `camera.perspective` object (§5.14)."""

  aspectRatio: float | None = None
  yfov: float = 0.0
  zfar: float | None = None
  znear: float | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class Orthographic:
  """glTF 2.0 `camera.orthographic` object (§5.13)."""

  xmag: float = 0.0
  ymag: float = 0.0
  zfar: float | None = None
  znear: float | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class Camera:
  """glTF 2.0 `camera` object (§5.12)."""

  type: str = ""
  perspective: Perspective | None = None
  orthographic: Orthographic | None = None
  name: str | None = None
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None


@final
@dataclasses.dataclass(slots=True)
class GltfDocument:
  """Parsed glTF 2.0 root document with lazy GLB binary chunk access (`binary_blob()`)."""

  extensionsUsed: list[str] = dataclasses.field(default_factory=list)
  extensionsRequired: list[str] = dataclasses.field(default_factory=list)
  extensions: dict[str, object] = dataclasses.field(default_factory=dict)
  extras: object = None
  scene: int | None = None
  scenes: list[Scene] = dataclasses.field(default_factory=list)
  nodes: list[Node] = dataclasses.field(default_factory=list)
  meshes: list[Mesh] = dataclasses.field(default_factory=list)
  materials: list[Material] = dataclasses.field(default_factory=list)
  textures: list[Texture] = dataclasses.field(default_factory=list)
  images: list[GltfImage] = dataclasses.field(default_factory=list)
  samplers: list[Sampler] = dataclasses.field(default_factory=list)
  accessors: list[Accessor] = dataclasses.field(default_factory=list)
  bufferViews: list[BufferView] = dataclasses.field(default_factory=list)
  buffers: list[Buffer] = dataclasses.field(default_factory=list)
  cameras: list[Camera] = dataclasses.field(default_factory=list)
  _bin_blob: bytes | None = None
  _bin_path: Path | None = None
  _bin_offset: int = -1
  _bin_length: int = 0

  def binary_blob(self) -> bytes | None:
    """Returns the GLB BIN chunk bytes (loaded lazily on first access), or None if absent."""
    if self._bin_blob is not None:
      return self._bin_blob
    if self._bin_path is None or self._bin_offset < 0:
      return None
    with self._bin_path.open("rb") as fh:
      fh.seek(self._bin_offset)
      data = fh.read(self._bin_length)
    if len(data) != self._bin_length:
      raise ValueError(f"{self._bin_path}: truncated GLB BIN chunk ({len(data)} < {self._bin_length} B)")
    self._bin_blob = data
    return data


def _parse_tex_info(v: object) -> TextureInfo | None:
  """Parses a JSON `textureInfo` object."""
  if not isinstance(v, dict):
    return None
  d = cast("RawDict", v)
  return TextureInfo(
    index=_opt_int(d.get("index")),
    texCoord=_opt_int(d.get("texCoord")) if "texCoord" in d else 0,
    extensions=_ext(d),
    extras=d.get("extras"),
  )


def _parse_normal_tex(v: object) -> NormalMaterialTexture | None:
  """Parses a JSON `normalTextureInfo` object."""
  if not isinstance(v, dict):
    return None
  d = cast("RawDict", v)
  return NormalMaterialTexture(
    index=_opt_int(d.get("index")),
    texCoord=_opt_int(d.get("texCoord")) if "texCoord" in d else 0,
    scale=_opt_float(d.get("scale")) if "scale" in d else 1.0,
    extensions=_ext(d),
    extras=d.get("extras"),
  )


def _parse_occlusion_tex(v: object) -> OcclusionTextureInfo | None:
  """Parses a JSON `occlusionTextureInfo` object."""
  if not isinstance(v, dict):
    return None
  d = cast("RawDict", v)
  return OcclusionTextureInfo(
    index=_opt_int(d.get("index")),
    texCoord=_opt_int(d.get("texCoord")) if "texCoord" in d else 0,
    strength=_opt_float(d.get("strength")) if "strength" in d else 1.0,
    extensions=_ext(d),
    extras=d.get("extras"),
  )


def _parse_pbr(v: object) -> PbrMetallicRoughness | None:
  """Parses a JSON `pbrMetallicRoughness` object."""
  if not isinstance(v, dict):
    return None
  d = cast("RawDict", v)
  return PbrMetallicRoughness(
    baseColorFactor=_opt_float_list(d.get("baseColorFactor")),
    baseColorTexture=_parse_tex_info(d.get("baseColorTexture")),
    metallicFactor=_opt_float(d.get("metallicFactor")) if "metallicFactor" in d else 1.0,
    roughnessFactor=_opt_float(d.get("roughnessFactor")) if "roughnessFactor" in d else 1.0,
    metallicRoughnessTexture=_parse_tex_info(d.get("metallicRoughnessTexture")),
    extensions=_ext(d),
    extras=d.get("extras"),
  )


def _parse_attributes(v: object) -> Attributes:
  """Parses a JSON `mesh.primitive.attributes` dict into an `Attributes` instance."""
  if not isinstance(v, dict):
    return Attributes()
  d = cast("RawDict", v)
  pos = _opt_int(d.get("POSITION"))
  nrm = _opt_int(d.get("NORMAL"))
  tan = _opt_int(d.get("TANGENT"))
  uv0 = _opt_int(d.get("TEXCOORD_0"))
  uv1 = _opt_int(d.get("TEXCOORD_1"))
  col0 = _opt_int(d.get("COLOR_0"))
  j0 = _opt_int(d.get("JOINTS_0"))
  w0 = _opt_int(d.get("WEIGHTS_0"))
  std_count = (
    (pos is not None)
    + (nrm is not None)
    + (tan is not None)
    + (uv0 is not None)
    + (uv1 is not None)
    + (col0 is not None)
    + (j0 is not None)
    + (w0 is not None)
  )
  extra: dict[str, int] | None = None
  if len(d) > std_count:
    extra = {k: int(cast("int | float", val)) for k, val in d.items() if k not in _STANDARD_ATTRS and val is not None}
  return Attributes(pos, nrm, tan, uv0, uv1, col0, j0, w0, extra)


def _parse_primitive(d: RawDict) -> Primitive:
  """Parses one JSON `mesh.primitive` object."""
  raw_targets = d.get("targets")
  targets = [_parse_attributes(t) for t in raw_targets] if isinstance(raw_targets, list) else []
  return Primitive(
    attributes=_parse_attributes(d.get("attributes")),
    indices=_opt_int(d.get("indices")),
    material=_opt_int(d.get("material")),
    mode=_opt_int(d.get("mode")) if "mode" in d else _DEFAULT_MODE,
    targets=targets,
    extensions=_ext(d),
    extras=d.get("extras"),
  )


def _parse_sparse(v: object) -> AccessorSparse | None:
  """Parses a JSON `accessor.sparse` block."""
  if not isinstance(v, dict):
    return None
  d = cast("RawDict", v)
  raw_idx = d.get("indices")
  indices: AccessorSparseIndices | None = None
  if isinstance(raw_idx, dict):
    id_d = cast("RawDict", raw_idx)
    indices = AccessorSparseIndices(
      bufferView=int(cast("int | float", id_d.get("bufferView", 0))),
      byteOffset=_opt_int(id_d.get("byteOffset")) if "byteOffset" in id_d else 0,
      componentType=int(cast("int | float", id_d.get("componentType", 0))),
      extensions=_ext(id_d),
      extras=id_d.get("extras"),
    )
  raw_val = d.get("values")
  values: AccessorSparseValues | None = None
  if isinstance(raw_val, dict):
    vd = cast("RawDict", raw_val)
    values = AccessorSparseValues(
      bufferView=int(cast("int | float", vd.get("bufferView", 0))),
      byteOffset=_opt_int(vd.get("byteOffset")) if "byteOffset" in vd else 0,
      extensions=_ext(vd),
      extras=vd.get("extras"),
    )
  return AccessorSparse(
    count=_opt_int(d.get("count")),
    indices=indices,
    values=values,
    extensions=_ext(d),
    extras=d.get("extras"),
  )


def _parse_camera(d: RawDict) -> Camera:
  """Parses one JSON `camera` object."""
  persp: Perspective | None = None
  raw_p = d.get("perspective")
  if isinstance(raw_p, dict):
    pd = cast("RawDict", raw_p)
    persp = Perspective(
      aspectRatio=_opt_float(pd.get("aspectRatio")),
      yfov=float(cast("int | float", pd.get("yfov", 0.0))),
      zfar=_opt_float(pd.get("zfar")),
      znear=_opt_float(pd.get("znear")),
      extensions=_ext(pd),
      extras=pd.get("extras"),
    )
  ortho: Orthographic | None = None
  raw_o = d.get("orthographic")
  if isinstance(raw_o, dict):
    od = cast("RawDict", raw_o)
    ortho = Orthographic(
      xmag=float(cast("int | float", od.get("xmag", 0.0))),
      ymag=float(cast("int | float", od.get("ymag", 0.0))),
      zfar=_opt_float(od.get("zfar")),
      znear=_opt_float(od.get("znear")),
      extensions=_ext(od),
      extras=od.get("extras"),
    )
  return Camera(
    type=str(d.get("type", "")),
    perspective=persp,
    orthographic=ortho,
    name=_opt_str(d.get("name")),
    extensions=_ext(d),
    extras=d.get("extras"),
  )


def _build_document(
  raw: RawDict,
  *,
  bin_path: Path | None = None,
  bin_offset: int = -1,
  bin_length: int = 0,
) -> GltfDocument:
  """Builds a `GltfDocument` from a parsed root JSON dict."""
  scenes = [
    Scene(nodes=_opt_int_list(s.get("nodes")), name=_opt_str(s.get("name")), extensions=_ext(s), extras=s.get("extras"))
    for s in _raw_list(raw, "scenes")
  ]
  nodes = [
    Node(
      mesh=_opt_int(n.get("mesh")),
      camera=_opt_int(n.get("camera")),
      children=_opt_int_list(n.get("children")),
      matrix=_opt_float_list(n.get("matrix")),
      translation=_opt_float_list(n.get("translation")),
      rotation=_opt_float_list(n.get("rotation")),
      scale=_opt_float_list(n.get("scale")),
      name=_opt_str(n.get("name")),
      skin=_opt_int(n.get("skin")),
      weights=_opt_float_list(n.get("weights")),
      extensions=_ext(n),
      extras=n.get("extras"),
    )
    for n in _raw_list(raw, "nodes")
  ]
  meshes = [
    Mesh(
      primitives=[_parse_primitive(p) for p in _raw_list(m, "primitives")],
      name=_opt_str(m.get("name")),
      weights=_opt_float_list(m.get("weights")),
      extensions=_ext(m),
      extras=m.get("extras"),
    )
    for m in _raw_list(raw, "meshes")
  ]
  materials = [
    Material(
      name=_opt_str(m.get("name")),
      pbrMetallicRoughness=_parse_pbr(m.get("pbrMetallicRoughness")),
      normalTexture=_parse_normal_tex(m.get("normalTexture")),
      occlusionTexture=_parse_occlusion_tex(m.get("occlusionTexture")),
      emissiveTexture=_parse_tex_info(m.get("emissiveTexture")),
      emissiveFactor=_opt_float_list(m.get("emissiveFactor")),
      alphaMode=_opt_str(m.get("alphaMode")) if "alphaMode" in m else "OPAQUE",
      alphaCutoff=_opt_float(m.get("alphaCutoff")) if "alphaCutoff" in m else 0.5,
      doubleSided=bool(m.get("doubleSided", False)),
      extensions=_ext(m),
      extras=m.get("extras"),
    )
    for m in _raw_list(raw, "materials")
  ]
  textures = [
    Texture(
      sampler=_opt_int(t.get("sampler")),
      source=_opt_int(t.get("source")),
      name=_opt_str(t.get("name")),
      extensions=_ext(t),
      extras=t.get("extras"),
    )
    for t in _raw_list(raw, "textures")
  ]
  images = [
    GltfImage(
      uri=_opt_str(im.get("uri")),
      mimeType=_opt_str(im.get("mimeType")),
      bufferView=_opt_int(im.get("bufferView")),
      name=_opt_str(im.get("name")),
      extensions=_ext(im),
      extras=im.get("extras"),
    )
    for im in _raw_list(raw, "images")
  ]
  samplers = [
    Sampler(
      magFilter=_opt_int(s.get("magFilter")),
      minFilter=_opt_int(s.get("minFilter")),
      wrapS=_opt_int(s.get("wrapS")) if "wrapS" in s else _DEFAULT_WRAP,
      wrapT=_opt_int(s.get("wrapT")) if "wrapT" in s else _DEFAULT_WRAP,
      name=_opt_str(s.get("name")),
      extensions=_ext(s),
      extras=s.get("extras"),
    )
    for s in _raw_list(raw, "samplers")
  ]
  accessors = [
    Accessor(
      bufferView=_opt_int(a.get("bufferView")),
      byteOffset=_opt_int(a.get("byteOffset")) if "byteOffset" in a else 0,
      componentType=int(cast("int | float", a.get("componentType", 0))),
      normalized=bool(a.get("normalized", False)),
      count=int(cast("int | float", a.get("count", 0))),
      type=str(a.get("type", "")),
      max=_opt_float_list(a.get("max")),
      min=_opt_float_list(a.get("min")),
      sparse=_parse_sparse(a.get("sparse")),
      name=_opt_str(a.get("name")),
      extensions=_ext(a),
      extras=a.get("extras"),
    )
    for a in _raw_list(raw, "accessors")
  ]
  buffer_views = [
    BufferView(
      buffer=int(cast("int | float", bv.get("buffer", 0))),
      byteOffset=_opt_int(bv.get("byteOffset")) if "byteOffset" in bv else 0,
      byteLength=_opt_int(bv.get("byteLength")),
      byteStride=_opt_int(bv.get("byteStride")),
      target=_opt_int(bv.get("target")),
      name=_opt_str(bv.get("name")),
      extensions=_ext(bv),
      extras=bv.get("extras"),
    )
    for bv in _raw_list(raw, "bufferViews")
  ]
  buffers = [
    Buffer(
      uri=_opt_str(b.get("uri")),
      byteLength=int(cast("int | float", b.get("byteLength", 0))),
      name=_opt_str(b.get("name")),
      extensions=_ext(b),
      extras=b.get("extras"),
    )
    for b in _raw_list(raw, "buffers")
  ]
  cameras = [_parse_camera(c) for c in _raw_list(raw, "cameras")]
  return GltfDocument(
    extensionsUsed=_str_list(raw, "extensionsUsed"),
    extensionsRequired=_str_list(raw, "extensionsRequired"),
    extensions=_ext(raw),
    extras=raw.get("extras"),
    scene=_opt_int(raw.get("scene")),
    scenes=scenes,
    nodes=nodes,
    meshes=meshes,
    materials=materials,
    textures=textures,
    images=images,
    samplers=samplers,
    accessors=accessors,
    bufferViews=buffer_views,
    buffers=buffers,
    cameras=cameras,
    _bin_path=bin_path,
    _bin_offset=bin_offset,
    _bin_length=bin_length,
  )


def _read_glb(path: Path) -> tuple[bytes, int, int]:
  """Reads a GLB file's JSON chunk bytes and locates its optional BIN chunk `(offset, length)`.

  Raises:
    ValueError: for a malformed or truncated GLB header/chunk or missing JSON chunk.
  """
  with path.open("rb") as fh:
    header = fh.read(_GLB_HEADER_SIZE)
    if len(header) < _GLB_HEADER_SIZE:
      raise ValueError(f"{path}: truncated GLB header ({len(header)} B)")
    magic, version, total_length = struct.unpack("<4sII", header)
    if magic != _GLB_MAGIC:
      raise ValueError(f"{path}: invalid GLB magic {magic!r}")
    if version != _GLB_VERSION:
      raise ValueError(f"{path}: unsupported GLB version {version} (expected {_GLB_VERSION})")
    file_size = path.stat().st_size
    if total_length < _GLB_HEADER_SIZE or total_length > file_size:
      raise ValueError(f"{path}: invalid GLB length {total_length} for {file_size} B file")
    chunk_hdr = fh.read(_CHUNK_HEADER_SIZE)
    if len(chunk_hdr) < _CHUNK_HEADER_SIZE:
      raise ValueError(f"{path}: GLB missing JSON chunk")
    json_len, json_type = struct.unpack("<II", chunk_hdr)
    if json_type != _CHUNK_JSON:
      raise ValueError(f"{path}: GLB first chunk is not JSON (type 0x{json_type:08x})")
    if _GLB_HEADER_SIZE + _CHUNK_HEADER_SIZE + json_len > total_length:
      raise ValueError(f"{path}: truncated GLB JSON chunk ({json_len} B)")
    json_bytes = fh.read(json_len)
    if len(json_bytes) != json_len:
      raise ValueError(f"{path}: truncated GLB JSON chunk ({len(json_bytes)} < {json_len} B)")
    bin_offset, bin_length = -1, 0
    pos = _GLB_HEADER_SIZE + _CHUNK_HEADER_SIZE + json_len
    while pos + _CHUNK_HEADER_SIZE <= total_length:
      fh.seek(pos)
      hdr = fh.read(_CHUNK_HEADER_SIZE)
      if len(hdr) < _CHUNK_HEADER_SIZE:
        break
      c_len, c_type = struct.unpack("<II", hdr)
      if pos + _CHUNK_HEADER_SIZE + c_len > total_length:
        raise ValueError(f"{path}: truncated GLB chunk at offset {pos} ({c_len} B)")
      if c_type == _CHUNK_BIN and bin_offset < 0:
        bin_offset = pos + _CHUNK_HEADER_SIZE
        bin_length = c_len
        break
      pos += _CHUNK_HEADER_SIZE + c_len
  return json_bytes, bin_offset, bin_length


def load_gltf_document(path: Path) -> GltfDocument:
  """Parses `.gltf` (UTF-8 JSON) or `.glb` (binary glTF 2.0) into a `GltfDocument`.

  Raises:
    ValueError: for malformed JSON/GLB, a non-object root, or a GLB without a JSON chunk.
  """
  with path.open("rb") as fh:
    head = fh.read(4)
  if head == _GLB_MAGIC:
    json_bytes, bin_offset, bin_length = _read_glb(path)
    raw = json.loads(json_bytes.decode("utf-8"))
    if not isinstance(raw, Mapping):
      raise ValueError(f"{path}: glTF root must be a JSON object")
    return _build_document(cast("RawDict", raw), bin_path=path, bin_offset=bin_offset, bin_length=bin_length)
  with path.open("r", encoding="utf-8-sig") as fh:
    raw = json.load(fh)
  if not isinstance(raw, Mapping):
    raise ValueError(f"{path}: glTF root must be a JSON object")
  return _build_document(cast("RawDict", raw))
