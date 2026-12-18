"""Headless Blender (`.blend`) -> Raywarp `Scene` / `.rayw` adapter.

Launches a headless `blender --background -noaudio <file.blend> --python <exporter>` subprocess
(zero external dependencies inside Blender's embedded Python) to evaluate
`depsgraph.object_instances` (Geometry Nodes, modifiers, collection/particle instancing),
extract Principled BSDF materials (with Cycles node constant-folding), lights, and cameras, and
bake procedural Blender Worlds (Nishita Sky Texture, procedural node graphs) into an
equirectangular HDR EXR or PFM environment map.

The host parser (`parse_export`) turns the exported directory into a canonical OpenPBR
`SceneBuilder` / `Scene` (with optional 64k spatial mesh chunking and optional block-compressed
`.rayw` caching).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import typing
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, final

import numpy as np

from raywarp.cache import paths as cache_paths
from raywarp.cache.code_version import code_digest
from raywarp.core.pipeline.upload.build import upload
from raywarp.core.pipeline.upload.options import DEFAULT_SCENE_OPTIONS, SceneOptions
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.build.chunk import add_chunked_mesh
from raywarp.scene.build.mesh_pool import MeshAttributes
from raywarp.scene.images import blob
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model import normal_map, rayw
from raywarp.scene.model.lights import EnvironmentLight, Light, Shaping
from raywarp.scene.model.material import Material, OpenPbrExtras, RaywarpExt
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.types import (
  CHANNEL_A,
  CHANNEL_R,
  CHANNEL_RGB,
  NO_MATERIAL,
  NO_MESH,
  NO_TEXTURE,
  AlphaMode,
  Camera,
  EnvFormat,
  Json,
  LightKind,
  MaterialFlags,
  MaterialId,
  MeshId,
  Projection,
  Slot,
  TextureId,
  TextureRef,
  Wrap,
)
from raywarp.scene.model.xform import orthonormalize

if TYPE_CHECKING:
  import warp as wp

  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.scene.lighting.rig import Lighting

# Environment variable pointing to an explicit Blender binary.
BLENDER_ENV: Final = "RAYWARP_BLENDER"
# Standard install locations searched if `blender` is not on PATH.
_COMMON_BLENDER_PATHS: Final = (
  "/usr/bin/blender",
  "/usr/local/bin/blender",
  "/snap/bin/blender",
  "/Applications/Blender.app/Contents/MacOS/Blender",
)
_MANIFEST_NAME: Final = "manifest.json"
_EXPORTER_FILENAME: Final = "_raywarp_export_blend.py"
_WRAP_MAP: Final[dict[str, Wrap]] = {
  "REPEAT": Wrap.REPEAT,
  "EXTEND": Wrap.CLAMP,
  "CLAMP": Wrap.CLAMP,
  "CLIP": Wrap.BLACK,
  "MIRROR": Wrap.MIRROR,
}

type WorldBakeFormat = Literal["exr", "pfm"]


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class BlendOptions:
  """Options controlling headless `.blend` export and host scene assembly.

  Attributes:
    world_bake_width: equirectangular width [px] for baked procedural Blender worlds.
    world_bake_height: equirectangular height [px] for baked procedural Blender worlds.
    world_bake_samples: CPU Cycles SPP used when baking a procedural world.
    world_bake_format: output HDR format ("exr" or "pfm") for baked procedural worlds.
    max_texture_size: optional max texture dimension cap passed to `SceneBuilder`.
    chunk_max_tris: when set (e.g. 65536), split static meshes exceeding this triangle count into
      tight-AABB spatial chunks (`raywarp.scene.build.chunk`).
    weld_vertices: weld duplicate positions when spatial chunking is enabled.
    timeout_s: subprocess timeout [s] for headless Blender export (None: no timeout).
  """

  world_bake_width: int = 1024
  world_bake_height: int = 512
  world_bake_samples: int = 64
  world_bake_format: WorldBakeFormat = "exr"
  max_texture_size: int | None = None
  chunk_max_tris: int | None = None
  weld_vertices: bool = False
  timeout_s: float | None = 600.0

  def to_json(self) -> dict[str, Json]:
    """Serializable dict passed to the Blender exporter and `.rayw` cache key."""
    return {
      "world_bake_width": self.world_bake_width,
      "world_bake_height": self.world_bake_height,
      "world_bake_samples": self.world_bake_samples,
      "world_bake_format": self.world_bake_format,
      "max_texture_size": self.max_texture_size,
      "chunk_max_tris": self.chunk_max_tris,
      "weld_vertices": self.weld_vertices,
    }


DEFAULT_BLEND_OPTIONS: Final = BlendOptions()


# Portable FloatMap (.pfm) pure-NumPy HDR I/O -------------------------------------------------


def read_pfm(path: str | os.PathLike[str]) -> np.ndarray[[int, int, 3], np.dtype[np.float32]]:
  """Reads a Portable FloatMap (`.pfm`) HDR image as `(H, W, 3)` linear float32 (top-down)."""
  raw = Path(path).read_bytes()
  idx0 = raw.find(b"\n")
  if idx0 < 0:
    raise ValueError(f"{path}: truncated PFM header")
  magic = raw[:idx0].strip()
  if magic not in (b"PF", b"Pf"):
    raise ValueError(f"{path}: invalid PFM magic {magic!r} (expected b'PF' or b'Pf')")
  channels = 3 if magic == b"PF" else 1
  idx1 = raw.find(b"\n", idx0 + 1)
  idx2 = raw.find(b"\n", idx1 + 1) if idx1 >= 0 else -1
  if idx1 < 0 or idx2 < 0:
    raise ValueError(f"{path}: truncated PFM header")
  dims = raw[idx0 + 1 : idx1].split()
  if len(dims) != 2:
    raise ValueError(f"{path}: malformed PFM dimensions {raw[idx0 + 1 : idx1]!r}")
  width, height = int(dims[0]), int(dims[1])
  scale = float(raw[idx1 + 1 : idx2].strip())
  if width <= 0 or height <= 0 or not math.isfinite(scale) or scale == 0.0:
    raise ValueError(f"{path}: invalid PFM dimensions ({width}x{height}) or scale ({scale})")
  dtype = np.dtype("<f4" if scale < 0.0 else ">f4")
  expected = width * height * channels * 4
  payload = raw[idx2 + 1 :]
  if len(payload) < expected:
    raise ValueError(f"{path}: truncated PFM pixels ({len(payload)} < {expected} bytes)")
  arr = np.frombuffer(payload, dtype=dtype, count=width * height * channels).astype(np.float32)
  # PFM scanlines are stored bottom-to-top; flip vertically to standard top-down layout.
  if channels == 1:
    gray = arr.reshape(height, width)[::-1]
    img = np.repeat(gray[..., None], 3, axis=2)
  else:
    img = arr.reshape(height, width, 3)[::-1]
  mag = abs(scale)
  if mag != 1.0:
    img = img * mag
  return np.ascontiguousarray(img, dtype=np.float32)


def write_pfm(path: str | os.PathLike[str], image: np.ndarray) -> Path:
  """Writes a top-down `(H, W, 3)` linear float32 array as a little-endian `.pfm` file."""
  arr = np.ascontiguousarray(image, dtype=np.float32)
  if arr.ndim != 3 or arr.shape[2] != 3:
    raise ValueError(f"write_pfm: expected (H, W, 3) float32 image, got shape {arr.shape}")
  height, width = int(arr.shape[0]), int(arr.shape[1])
  dst = Path(path)
  dst.parent.mkdir(parents=True, exist_ok=True)
  header = f"PF\n{width} {height}\n-1.0\n".encode("ascii")
  pixels = np.ascontiguousarray(arr[::-1], dtype="<f4").tobytes()
  dst.write_bytes(header + pixels)
  return dst


# Blender binary discovery & headless invocation -----------------------------------------------


def find_blender(blender_bin: str | os.PathLike[str] | None = None) -> Path:
  """Locates the `blender` executable via `blender_bin`, `$RAYWARP_BLENDER`, `PATH` or common
  install locations.

  Raises:
    FileNotFoundError: with installation instructions when no Blender executable is found.
  """
  if blender_bin is not None:
    candidate = Path(blender_bin).expanduser()
    if candidate.is_file() and os.access(candidate, os.X_OK):
      return candidate
    raise FileNotFoundError(
      f"Blender executable not found at {candidate}. Verify `blender_bin=` points to an executable `blender` binary."
    )
  env_bin = os.environ.get(BLENDER_ENV, "").strip()
  if env_bin:
    candidate = Path(env_bin).expanduser()
    if candidate.is_file() and os.access(candidate, os.X_OK):
      return candidate
    raise FileNotFoundError(f"${BLENDER_ENV}={env_bin!r} does not point to an executable Blender binary.")
  found = shutil.which("blender")
  if found is not None:
    return Path(found)
  for loc in _COMMON_BLENDER_PATHS:
    p = Path(loc)
    if p.is_file() and os.access(p, os.X_OK):
      return p
  raise FileNotFoundError(
    "Blender executable not found on PATH. Install Blender (https://www.blender.org/download/) "
    f"or pass `blender_bin=/path/to/blender` (or set ${BLENDER_ENV})."
  )


def _check_blend_source(source: str | os.PathLike[str]) -> Path:
  """Validates that `source` is an existing `.blend` file."""
  path = Path(source).expanduser()
  if path.suffix.lower() != ".blend":
    raise ValueError(f"{path}: expected a .blend file")
  if not path.is_file():
    raise FileNotFoundError(f"{path}: .blend file not found")
  return path


def export_blend(
  source: str | os.PathLike[str],
  out_dir: str | os.PathLike[str],
  *,
  blender_bin: str | os.PathLike[str] | None = None,
  options: BlendOptions = DEFAULT_BLEND_OPTIONS,
) -> Path:
  """Runs headless Blender on `source` to export meshes, materials, lights, cameras and world HDR
  into `out_dir`; returns `out_dir / 'manifest.json'`.

  Raises:
    FileNotFoundError: when `source` or the Blender binary cannot be found.
    ValueError: when `source` is not a `.blend` file.
    RuntimeError: when Blender exits non-zero or produces no manifest.
  """
  blend_path = _check_blend_source(source)
  exe = find_blender(blender_bin)
  dst = Path(out_dir)
  dst.mkdir(parents=True, exist_ok=True)
  script_path = dst / _EXPORTER_FILENAME
  script_path.write_text(BLENDER_EXPORTER_SCRIPT, encoding="utf-8")
  cmd = [
    os.fspath(exe),
    "--background",
    "--factory-startup",
    "-noaudio",
    os.fspath(blend_path),
    "--python",
    os.fspath(script_path),
    "--",
    os.fspath(dst),
    json.dumps(options.to_json()),
  ]
  proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=options.timeout_s)
  manifest = dst / _MANIFEST_NAME
  if proc.returncode != 0 or not manifest.is_file():
    tail = (proc.stderr or proc.stdout or "").strip()[-2000:]
    raise RuntimeError(
      f"Blender headless export failed for {blend_path} (exit code {proc.returncode}).\n{tail}"
    )
  return manifest


# Host manifest parser -> SceneBuilder ---------------------------------------------------------


def _as_float(value: object, default: float) -> float:
  """Extracts a finite float or returns `default`."""
  if isinstance(value, (int, float)) and not isinstance(value, bool):
    v = float(value)
    return v if math.isfinite(v) else default
  return default


def _as_rgb(value: object, default: tuple[float, float, float]) -> tuple[float, float, float]:
  """Extracts a finite RGB 3-tuple or returns `default`."""
  if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) >= 3:
    r, g, b = _as_float(value[0], default[0]), _as_float(value[1], default[1]), _as_float(value[2], default[2])
    return (max(0.0, r), max(0.0, g), max(0.0, b))
  return default


def _as_uv_xform(value: object) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
  """Extracts a 2x3 affine UV transform or returns the identity."""
  if (
    isinstance(value, Sequence)
    and not isinstance(value, (str, bytes))
    and len(value) == 2
    and all(isinstance(row, Sequence) and not isinstance(row, (str, bytes)) and len(row) == 3 for row in value)
  ):
    r0, r1 = value[0], value[1]
    return (
      (_as_float(r0[0], 1.0), _as_float(r0[1], 0.0), _as_float(r0[2], 0.0)),
      (_as_float(r1[0], 0.0), _as_float(r1[1], 1.0), _as_float(r1[2], 0.0)),
    )
  return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))


def _resolve_asset_path(raw_path: str, export_root: Path) -> Path:
  """Resolves an exported asset path (relative to `export_root` or absolute)."""
  p = Path(raw_path)
  return p if p.is_absolute() else (export_root / p)


def _add_exported_texture(
  builder: SceneBuilder,
  spec: Mapping[str, object],
  export_root: Path,
  *,
  default_colorspace: ColorSpace,
  max_size: int | None,
) -> TextureId:
  """Registers one texture entry from the Blender manifest into `builder`."""
  raw_path = spec.get("path")
  if not isinstance(raw_path, str) or not raw_path:
    return NO_TEXTURE
  file_path = _resolve_asset_path(raw_path, export_root)
  if not file_path.is_file():
    builder.report.drop("blend.texture.missing", str(file_path))
    return NO_TEXTURE
  cs_name = spec.get("colorspace")
  cs = ColorSpace.LIN_REC709 if cs_name == "linear" else (
    ColorSpace.SRGB_REC709 if cs_name == "srgb" else default_colorspace
  )
  wrap_s = _WRAP_MAP.get(str(spec.get("wrap_s", "REPEAT")).upper(), Wrap.REPEAT)
  wrap_t = _WRAP_MAP.get(str(spec.get("wrap_t", "REPEAT")).upper(), Wrap.REPEAT)
  if file_path.suffix.lower() == ".pfm":
    builder.dependencies.add(os.path.abspath(os.fspath(file_path)))
    return builder.add_texture(
      read_pfm(file_path), colorspace=ColorSpace.LIN_REC709, wrap=(wrap_s, wrap_t), max_size=max_size
    )
  return builder.add_texture(file_path, colorspace=cs, wrap=(wrap_s, wrap_t), max_size=max_size)


def _bind_material_textures(
  builder: SceneBuilder,
  spec: Mapping[str, object],
  export_root: Path,
  *,
  max_size: int | None,
) -> tuple[tuple[tuple[Slot, TextureRef], ...], bool]:
  """Builds sorted `(Slot, TextureRef)` bindings for a Blender material spec; returns
  `(bindings, has_alpha_tex)`."""
  tex_map = spec.get("textures")
  if not isinstance(tex_map, Mapping):
    return (), False
  bindings: list[tuple[Slot, TextureRef]] = []
  has_alpha = False
  slot_table: tuple[tuple[str, Slot, ColorSpace, int], ...] = (
    ("base_color", Slot.BASE_COLOR, ColorSpace.SRGB_REC709, CHANNEL_RGB),
    ("metallic", Slot.BASE_METALNESS, ColorSpace.LIN_REC709, CHANNEL_R),
    ("roughness", Slot.SPECULAR_ROUGHNESS, ColorSpace.LIN_REC709, CHANNEL_R),
    ("emission", Slot.EMISSION_COLOR, ColorSpace.SRGB_REC709, CHANNEL_RGB),
    ("alpha", Slot.GEOMETRY_OPACITY, ColorSpace.LIN_REC709, CHANNEL_A),
    ("normal", Slot.GEOMETRY_NORMAL, ColorSpace.LIN_REC709, CHANNEL_RGB),
  )
  for key, slot, default_cs, default_ch in slot_table:
    entry = tex_map.get(key)
    if not isinstance(entry, Mapping):
      continue
    tid = _add_exported_texture(builder, entry, export_root, default_colorspace=default_cs, max_size=max_size)
    if tid == NO_TEXTURE:
      continue
    uv_xform = _as_uv_xform(entry.get("uv_xform"))
    uv_set = int(_as_float(entry.get("uv_set"), 0.0))
    if slot == Slot.GEOMETRY_NORMAL:
      strength = max(0.0, _as_float(entry.get("strength"), 1.0))
      scale, bias = normal_map.unpack((strength, strength))
      bindings.append((slot, TextureRef(tid, channel=CHANNEL_RGB, scale=scale, bias=bias, uv_xform=uv_xform, uv_set=uv_set)))
    else:
      ch = int(_as_float(entry.get("channel"), float(default_ch)))
      if slot == Slot.GEOMETRY_OPACITY:
        has_alpha = True
      bindings.append((slot, TextureRef(tid, channel=ch, uv_xform=uv_xform, uv_set=uv_set)))
  bindings.sort(key=lambda item: int(item[0]))
  return tuple(bindings), has_alpha


def _parse_material(
  builder: SceneBuilder, spec: Mapping[str, object], export_root: Path, *, max_size: int | None
) -> MaterialId:
  """Converts one exported Principled BSDF material dictionary into a canonical OpenPBR Material."""
  name = str(spec.get("name", ""))
  tex_raw = spec.get("textures")
  tex_keys = set(tex_raw.keys()) if isinstance(tex_raw, Mapping) else set()
  base_default = (1.0, 1.0, 1.0) if "base_color" in tex_keys else (0.8, 0.8, 0.8)
  base_color = _as_rgb(spec.get("base_color"), base_default)
  base_color = (min(1.0, base_color[0]), min(1.0, base_color[1]), min(1.0, base_color[2]))
  metalness = min(1.0, max(0.0, _as_float(spec.get("metallic"), 1.0 if "metallic" in tex_keys else 0.0)))
  roughness = min(1.0, max(0.0, _as_float(spec.get("roughness"), 1.0 if "roughness" in tex_keys else 0.5)))
  ior = max(1.0, _as_float(spec.get("ior"), 1.5))
  spec_level = max(0.0, _as_float(spec.get("specular_ior_level"), 0.5))
  spec_weight = min(2.0, 2.0 * spec_level)
  transmission = min(1.0, max(0.0, _as_float(spec.get("transmission"), 0.0)))
  coat_weight = min(1.0, max(0.0, _as_float(spec.get("coat_weight"), 0.0)))
  coat_roughness = min(1.0, max(0.0, _as_float(spec.get("coat_roughness"), 0.03)))
  coat_ior = max(1.0, _as_float(spec.get("coat_ior"), 1.5))
  em_default = (1.0, 1.0, 1.0) if "emission" in tex_keys else (0.0, 0.0, 0.0)
  emission_color = _as_rgb(spec.get("emission_color"), em_default)
  emission_strength = max(0.0, _as_float(spec.get("emission_strength"), 0.0))
  opacity = min(1.0, max(0.0, _as_float(spec.get("alpha"), 1.0)))
  textures, has_alpha_tex = _bind_material_textures(builder, spec, export_root, max_size=max_size)

  alpha_mode_str = str(spec.get("alpha_mode", "OPAQUE")).upper()
  alpha_cutoff = min(1.0, max(1e-4, _as_float(spec.get("alpha_cutoff"), 0.5)))
  if alpha_mode_str == "MASK":
    alpha_mode = AlphaMode.MASK
  elif alpha_mode_str == "BLEND" or opacity < 1.0 or has_alpha_tex:
    alpha_mode = AlphaMode.BLEND
  else:
    alpha_mode = AlphaMode.OPAQUE

  flags = 0
  if bool(spec.get("double_sided", True)):
    flags |= int(MaterialFlags.TWO_SIDED)
  if bool(spec.get("use_vertex_color", False)):
    flags |= int(MaterialFlags.VERTEX_COLOR)

  aniso = min(1.0, max(0.0, _as_float(spec.get("anisotropic"), 0.0)))
  aniso_rot = _as_float(spec.get("anisotropic_rotation"), 0.0) * 2.0 * math.pi
  sss_w = min(1.0, max(0.0, _as_float(spec.get("subsurface_weight"), 0.0)))
  sheen_w = min(1.0, max(0.0, _as_float(spec.get("sheen_weight"), 0.0)))
  sheen_r = min(1.0, max(0.0, _as_float(spec.get("sheen_roughness"), 0.5)))
  sheen_tint = _as_rgb(spec.get("sheen_tint"), (1.0, 1.0, 1.0))
  sheen_tint = (min(1.0, sheen_tint[0]), min(1.0, sheen_tint[1]), min(1.0, sheen_tint[2]))

  extras = OpenPbrExtras(
    specular_roughness_anisotropy=aniso,
    subsurface_weight=sss_w,
    subsurface_color=base_color,
    fuzz_weight=sheen_w,
    fuzz_roughness=sheen_r,
    fuzz_color=sheen_tint,
  )
  mat = Material(
    base_color=base_color,
    base_metalness=metalness,
    specular_weight=spec_weight,
    specular_roughness=roughness,
    specular_ior=ior,
    transmission_weight=transmission,
    transmission_color=base_color if transmission > 0.0 else (1.0, 1.0, 1.0),
    coat_weight=coat_weight,
    coat_roughness=coat_roughness,
    coat_ior=coat_ior,
    emission_color=emission_color,
    emission_luminance=emission_strength,
    geometry_opacity=opacity,
    textures=textures,
    extras=extras,
    ext=RaywarpExt(alpha_mode=alpha_mode, alpha_cutoff=alpha_cutoff, flags=flags, anisotropy_rotation=aniso_rot),
    name=name,
  )
  return builder.add_material(mat)


def _load_mesh_npz(
  npz_path: Path,
) -> tuple[np.ndarray, np.ndarray, MeshAttributes, np.ndarray | None]:
  """Reads a mesh `.npz` exported by `BLENDER_EXPORTER_SCRIPT`."""
  with np.load(npz_path, allow_pickle=False) as data:
    points = np.ascontiguousarray(data["points"], dtype=np.float32).reshape(-1, 3)
    tris = np.ascontiguousarray(data["tris"], dtype=np.int32).reshape(-1, 3)
    attrs = MeshAttributes()
    if "normals" in data and len(data["normals"]):
      attrs["normals"] = np.ascontiguousarray(data["normals"], dtype=np.float32).reshape(-1, 3)
      if "normal_idx" in data:
        attrs["normal_idx"] = np.ascontiguousarray(data["normal_idx"], dtype=np.int32).reshape(-1, 3)
    if "uvs" in data and len(data["uvs"]):
      attrs["uvs"] = np.ascontiguousarray(data["uvs"], dtype=np.float32).reshape(-1, 2)
      if "uv_idx" in data:
        attrs["uv_idx"] = np.ascontiguousarray(data["uv_idx"], dtype=np.int32).reshape(-1, 3)
    if "uvs1" in data and len(data["uvs1"]):
      attrs["uvs1"] = np.ascontiguousarray(data["uvs1"], dtype=np.float32).reshape(-1, 2)
      if "uv1_idx" in data:
        attrs["uv1_idx"] = np.ascontiguousarray(data["uv1_idx"], dtype=np.int32).reshape(-1, 3)
    if "colors" in data and len(data["colors"]):
      attrs["colors"] = np.ascontiguousarray(data["colors"], dtype=np.float32)
      if "color_idx" in data:
        attrs["color_idx"] = np.ascontiguousarray(data["color_idx"], dtype=np.int32).reshape(-1, 3)
    tri_part = np.ascontiguousarray(data["tri_part"], dtype=np.int32).reshape(-1) if "tri_part" in data else None
  return points, tris, attrs, tri_part


def _parse_light(builder: SceneBuilder, spec: Mapping[str, object]) -> None:
  """Converts one Blender light entry (`SUN`, `POINT`, `SPOT`, `AREA`) into a Raywarp `Light`."""
  kind_str = str(spec.get("type", "POINT")).upper()
  name = str(spec.get("name", ""))
  raw_mat = np.asarray(spec.get("xform", np.eye(4)), dtype=np.float64).reshape(4, 4)
  frame, scales = orthonormalize(raw_mat)
  color = _as_rgb(spec.get("color"), (1.0, 1.0, 1.0))
  exposure = _as_float(spec.get("exposure"), 0.0)
  energy = max(0.0, _as_float(spec.get("energy"), 10.0)) * (2.0 ** exposure)
  normalize = bool(spec.get("normalize", True))
  shadows = bool(spec.get("use_shadow", True))
  if kind_str == "SUN":
    angle = min(180.0, max(0.0, math.degrees(_as_float(spec.get("angle"), 0.00918))))
    builder.add_light(
      Light(kind=LightKind.DISTANT, intensity=energy, color=color, angle=angle, shadow_enable=shadows, xform=frame, path=name)
    )
    return
  if kind_str in ("POINT", "SPOT"):
    radius = max(0.0, _as_float(spec.get("shadow_soft_size"), 0.0))
    area = math.pi * radius * radius if (radius > 0.0 and normalize) else 1.0
    intensity = energy / (4.0 * math.pi * area)
    shaping = None
    if kind_str == "SPOT":
      cone_half = min(180.0, max(0.1, 0.5 * math.degrees(_as_float(spec.get("spot_size"), math.radians(45.0)))))
      softness = min(1.0, max(0.0, _as_float(spec.get("spot_blend"), 0.15)))
      shaping = Shaping(cone_angle=cone_half, cone_softness=softness)
    builder.add_light(
      Light(
        kind=LightKind.SPHERE,
        intensity=intensity,
        color=color,
        radius=radius,
        treat_as_point=radius == 0.0,
        shaping=shaping,
        shadow_enable=shadows,
        xform=frame,
        path=name,
      )
    )
    return
  if kind_str == "AREA":
    shape = str(spec.get("shape", "SQUARE")).upper()
    sx, sy = float(scales[0]), float(scales[1])
    size_x = max(1e-4, _as_float(spec.get("size"), 1.0) * sx)
    size_y = max(1e-4, _as_float(spec.get("size_y"), _as_float(spec.get("size"), 1.0)) * sy)
    if shape in ("DISK", "ELLIPSE"):
      radius = 0.5 * math.sqrt(size_x * size_y) if shape == "ELLIPSE" else 0.5 * size_x
      area_den = (math.pi * radius * radius) if normalize else 1.0
      intensity = energy / (math.pi * area_den)
      builder.add_light(
        Light(
          kind=LightKind.DISK,
          intensity=intensity,
          color=color,
          radius=radius,
          shadow_enable=shadows,
          xform=frame,
          path=name,
        )
      )
    else:
      width, height = size_x, (size_y if shape == "RECTANGLE" else size_x)
      area_den = (width * height) if normalize else 1.0
      intensity = energy / (math.pi * area_den)
      builder.add_light(
        Light(
          kind=LightKind.RECT,
          intensity=intensity,
          color=color,
          width=width,
          height=height,
          shadow_enable=shadows,
          xform=frame,
          path=name,
        )
      )
    return
  builder.report.drop("blend.light.unsupported_type", f"{name}:{kind_str}")


def _parse_camera(builder: SceneBuilder, spec: Mapping[str, object]) -> None:
  """Converts one Blender camera entry into a Raywarp `Camera`."""
  name = str(spec.get("name", "Camera"))
  raw_mat = np.asarray(spec.get("xform", np.eye(4)), dtype=np.float64).reshape(4, 4)
  frame, _ = orthonormalize(raw_mat)
  cam_type = str(spec.get("type", "PERSP")).upper()
  projection = Projection.ORTHOGRAPHIC if cam_type == "ORTHO" else Projection.PERSPECTIVE
  sensor_w = max(1e-3, _as_float(spec.get("sensor_width"), 36.0))
  sensor_h = max(1e-3, _as_float(spec.get("sensor_height"), 24.0))
  if projection == Projection.ORTHOGRAPHIC:
    ortho = max(1e-4, _as_float(spec.get("ortho_scale"), 6.0))
    h_ap = ortho
    v_ap = ortho * (sensor_h / sensor_w)
    focal = 1.0
  else:
    h_ap, v_ap = sensor_w, sensor_h
    focal = max(1e-3, _as_float(spec.get("lens"), 50.0))
  near = max(1e-4, _as_float(spec.get("clip_start"), 0.01))
  far = max(0.0, _as_float(spec.get("clip_end"), 1000.0))
  if far > 0.0 and far <= near:
    far = near + 1.0
  use_dof = bool(spec.get("use_dof", False))
  fstop = max(0.0, _as_float(spec.get("aperture_fstop"), 0.0)) if use_dof else 0.0
  focus_dist = max(0.0, _as_float(spec.get("focus_distance"), 10.0)) if use_dof else 0.0
  builder.add_camera(
    name,
    Camera(
      xform=frame.astype(np.float32),
      projection=int(projection),
      focal_length=focal,
      horizontal_aperture=h_ap,
      vertical_aperture=v_ap,
      horizontal_offset=_as_float(spec.get("shift_x"), 0.0) * h_ap,
      vertical_offset=_as_float(spec.get("shift_y"), 0.0) * v_ap,
      near=near,
      far=far,
      fstop=fstop,
      focus_distance=focus_dist,
    ),
  )


def _parse_world(builder: SceneBuilder, world: Mapping[str, object], export_root: Path, *, max_size: int | None) -> None:
  """Converts an exported Blender world (HDR image, baked procedural EXR/PFM, or constant)."""
  mode = str(world.get("mode", "none")).lower()
  if mode == "none":
    return
  strength = max(0.0, _as_float(world.get("strength"), 1.0))
  color = _as_rgb(world.get("color"), (1.0, 1.0, 1.0))
  rot_z = _as_float(world.get("rotation_z"), 0.0)
  cz, sz = math.cos(rot_z), math.sin(rot_z)
  rotation = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
  path_str = str(world.get("name", "World"))
  if mode == "constant":
    if strength > 0.0 and any(c > 0.0 for c in color):
      builder.add_environment(
        EnvironmentLight(
          texture=NO_TEXTURE, intensity=strength, color=color, rotation=rotation, format=EnvFormat.LATLONG, path=path_str
        )
      )
    return
  raw_path = world.get("path")
  if not isinstance(raw_path, str) or not raw_path:
    return
  env_path = _resolve_asset_path(raw_path, export_root)
  if not env_path.is_file():
    builder.report.drop("blend.world.missing", str(env_path))
    return
  if env_path.suffix.lower() == ".pfm":
    builder.dependencies.add(os.path.abspath(os.fspath(env_path)))
    tex_id = builder.add_texture(
      read_pfm(env_path), colorspace=ColorSpace.LIN_REC709, wrap=(Wrap.REPEAT, Wrap.CLAMP), max_size=max_size
    )
  else:
    tex_id = builder.add_texture(
      env_path, colorspace=ColorSpace.LIN_REC709, wrap=(Wrap.REPEAT, Wrap.CLAMP), max_size=max_size
    )
  if tex_id != NO_TEXTURE:
    builder.add_environment(
      EnvironmentLight(
        texture=tex_id, intensity=strength, color=color, rotation=rotation, format=EnvFormat.LATLONG, path=path_str
      )
    )


def _index_mesh_entries(
  meshes_raw: Sequence[object], mat_ids: Sequence[MaterialId], export_root: Path
) -> dict[int, tuple[Path, list[MaterialId]]]:
  """Maps exported mesh ids to `(npz_path, slot_material_ids)`."""
  mesh_entries: dict[int, tuple[Path, list[MaterialId]]] = {}
  for entry in meshes_raw:
    if not isinstance(entry, Mapping):
      continue
    mid = int(_as_float(entry.get("id"), -1.0))
    raw_file = entry.get("file")
    if mid < 0 or not isinstance(raw_file, str):
      continue
    slot_raw = entry.get("materials")
    slot_mats: list[MaterialId] = []
    if isinstance(slot_raw, Sequence) and not isinstance(slot_raw, (str, bytes)):
      for s in slot_raw:
        si = int(_as_float(s, -1.0))
        slot_mats.append(mat_ids[si] if 0 <= si < len(mat_ids) else NO_MATERIAL)
    mesh_entries[mid] = (_resolve_asset_path(raw_file, export_root), slot_mats)
  return mesh_entries


def _add_chunked_export_mesh(
  builder: SceneBuilder,
  npz_path: Path,
  slot_mats: Sequence[MaterialId],
  xform: np.ndarray,
  inst_path: str | None,
  *,
  options: BlendOptions,
) -> bool:
  """If the mesh exceeds `options.chunk_max_tris`, chunks and registers it; returns True when
  handled."""
  threshold = options.chunk_max_tris
  if threshold is None:
    return False
  points, tris, attrs, tri_part = _load_mesh_npz(npz_path)
  if not len(tris):
    return True
  if len(tris) <= threshold:
    return False
  if len(slot_mats) > 1 and tri_part is not None:
    clamped = np.clip(tri_part, 0, len(slot_mats) - 1)
    add_chunked_mesh(
      builder,
      points,
      tris,
      attrs,
      materials=slot_mats,
      tri_part=clamped,
      xform=xform,
      max_tris=threshold,
      weld=options.weld_vertices,
      path=inst_path,
    )
  else:
    add_chunked_mesh(
      builder,
      points,
      tris,
      attrs,
      material=slot_mats[0] if slot_mats else NO_MATERIAL,
      xform=xform,
      max_tris=threshold,
      weld=options.weld_vertices,
      path=inst_path,
    )
  return True


def _add_mesh_instances(
  builder: SceneBuilder,
  meshes_raw: Sequence[object],
  instances_raw: Sequence[object],
  mat_ids: Sequence[MaterialId],
  export_root: Path,
  *,
  options: BlendOptions,
) -> None:
  """Loads exported `.npz` meshes (optionally 64k-chunked) and registers every instance."""
  mesh_entries = _index_mesh_entries(meshes_raw, mat_ids, export_root)
  loaded_parts: dict[int, tuple[list[MeshId], list[MaterialId]]] = {}

  for inst in instances_raw:
    if not isinstance(inst, Mapping):
      continue
    mid = int(_as_float(inst.get("mesh_id"), -1.0))
    if mid not in mesh_entries:
      continue
    npz_path, slot_mats = mesh_entries[mid]
    if not npz_path.is_file():
      builder.report.drop("blend.mesh.missing", str(npz_path))
      continue
    xform = np.asarray(inst.get("xform", np.eye(4)), dtype=np.float32).reshape(4, 4)
    inst_path = str(inst.get("name", "")) or None
    if _add_chunked_export_mesh(builder, npz_path, slot_mats, xform, inst_path, options=options):
      continue
    if mid not in loaded_parts:
      points, tris, attrs, tri_part = _load_mesh_npz(npz_path)
      if not len(tris):
        loaded_parts[mid] = ([], [])
      elif len(slot_mats) > 1 and tri_part is not None:
        clamped = np.clip(tri_part, 0, len(slot_mats) - 1)
        part_ids = builder.add_mesh_parts(points, tris, tri_part=clamped, nparts=len(slot_mats), **attrs)
        loaded_parts[mid] = (part_ids, slot_mats)
      else:
        one_id = builder.add_mesh(points, tris, **attrs)
        loaded_parts[mid] = ([one_id], [slot_mats[0] if slot_mats else NO_MATERIAL])
    part_ids, part_mats = loaded_parts[mid]
    for pi, (mesh_id, mat_id) in enumerate(zip(part_ids, part_mats, strict=True)):
      if mesh_id == NO_MESH:
        continue
      part_path = inst_path if len(part_ids) == 1 else (None if inst_path is None else f"{inst_path}/part_{pi}")
      builder.add_instance("mesh", mesh=mesh_id, material=mat_id, xform=xform, path=part_path)


def parse_export(
  export_dir: str | os.PathLike[str],
  *,
  options: BlendOptions = DEFAULT_BLEND_OPTIONS,
  source: Path | None = None,
) -> SceneBuilder:
  """Parses a headless Blender export directory into a populated `SceneBuilder`.

  This function requires no Blender installation and can be invoked directly on any directory
  matching the `manifest.json` + `meshes/*.npz` schema produced by `export_blend`.
  """
  root = Path(export_dir)
  manifest_path = root / _MANIFEST_NAME
  if not manifest_path.is_file():
    raise FileNotFoundError(f"{manifest_path}: Blender export manifest not found")
  manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
  if not isinstance(manifest, dict):
    raise ValueError(f"{manifest_path}: malformed Blender export manifest")

  builder = SceneBuilder()
  if source is not None:
    builder.dependencies.add(os.path.abspath(os.fspath(source)))
    builder.meta["source"] = os.path.abspath(os.fspath(source))
  if isinstance(manifest.get("blender_version"), str):
    builder.meta["blender_version"] = manifest["blender_version"]

  materials_raw = manifest.get("materials", [])
  mat_ids: list[MaterialId] = []
  if isinstance(materials_raw, list):
    for m_spec in materials_raw:
      if isinstance(m_spec, Mapping):
        mat_ids.append(_parse_material(builder, m_spec, root, max_size=options.max_texture_size))

  meshes_raw = manifest.get("meshes", [])
  instances_raw = manifest.get("instances", [])
  if isinstance(meshes_raw, list) and isinstance(instances_raw, list):
    _add_mesh_instances(builder, meshes_raw, instances_raw, mat_ids, root, options=options)

  lights_raw = manifest.get("lights", [])
  if isinstance(lights_raw, list):
    for l_spec in lights_raw:
      if isinstance(l_spec, Mapping):
        _parse_light(builder, l_spec)

  cameras_raw = manifest.get("cameras", [])
  if isinstance(cameras_raw, list):
    ordered = sorted(
      (c for c in cameras_raw if isinstance(c, Mapping)),
      key=lambda c: not bool(c.get("is_active", False)),
    )
    for c_spec in ordered:
      _parse_camera(builder, c_spec)

  world_raw = manifest.get("world")
  if isinstance(world_raw, Mapping):
    _parse_world(builder, world_raw, root, max_size=options.max_texture_size)

  return builder


# High-level `.blend -> Scene / .rayw / GpuScene` API ------------------------------------------


@functools.cache
def converter_digest() -> str:
  """Content digest of this adapter for `.rayw` cache invalidation."""
  return code_digest([("blend.py", Path(__file__).read_bytes())])


def _blend_cache_key(source: Path, *, options: BlendOptions, mips: bool) -> rayw.CacheKey:
  """`.rayw` cache key for `.blend` source `source`."""
  return rayw.CacheKey(
    adapter="blend",
    source=os.path.abspath(os.fspath(source)),
    options={**options.to_json(), "mips": mips},
    code=f"blend-{converter_digest()[:16]}",
    libraries=rayw.installed_versions("numpy", "Pillow", "OpenEXR"),
  )


def _check_verify(verify: rayw.Verify, threads: int | None) -> None:
  """Validates `verify` and `threads` arguments before starting Blender."""
  blob.worker_count(threads)
  if verify not in typing.get_args(rayw.Verify.__value__):
    raise ValueError(f"verify must be one of {list(typing.get_args(rayw.Verify.__value__))}, got {verify!r}")


def load(  # noqa: PLR0913  # source and keyword-only adapter/cache options
  source: str | os.PathLike[str],
  *,
  blender_bin: str | os.PathLike[str] | None = None,
  blend_options: BlendOptions = DEFAULT_BLEND_OPTIONS,
  lighting: Lighting | None = None,
  cache: str | os.PathLike[str] | bool | None = True,
  compress: bool | rayw.Compression = False,
  mips: bool = False,
  threads: int | None = None,
  verify: rayw.Verify = "files",
) -> Scene:
  """Loads a Blender `.blend` file into a canonical host `Scene` (with optional `.rayw` cache).

  Args:
    source: path to the `.blend` file.
    blender_bin: optional path to the `blender` binary (defaults to `$RAYWARP_BLENDER` / `PATH`).
    blend_options: world baking, texture cap, and optional 64k spatial chunking settings.
    lighting: optional lighting rig added via `Scene.with_lighting`.
    cache: cache directory, `.rayw` file path, True (default cache dir) or None (no cache).
    compress: False (default, zero-copy mmap) or True / "auto" / "lz4" / "zlib" when caching.
    mips: store full mip chains in the scene.
    threads: decode / compression worker count.
    verify: freshness check mode ("files" or "source").
  """
  path = _check_blend_source(source)
  _check_verify(verify, threads)
  start = time.perf_counter()
  cache_loc = cache_paths.location(cache)
  if cache_loc is not None:
    key = _blend_cache_key(path, options=blend_options, mips=mips)
    rayw_path = rayw.cache_file(key, cache_loc)
    cache_paths.remove_stale(rayw_path)
    found = Scene.load_fresh(rayw_path, key, verify=verify)
    if found is not None:
      found.report.timings["warm_load"] = time.perf_counter() - start
      return found if lighting is None else found.with_lighting(lighting)
  else:
    key = None
    rayw_path = None

  started = time.time_ns()
  with tempfile.TemporaryDirectory(prefix="raywarp-blend-") as tmp_dir:
    export_blend(path, tmp_dir, blender_bin=blender_bin, options=blend_options)
    builder = parse_export(tmp_dir, options=blend_options, source=path)
    if rayw_path is not None and key is not None:
      # Only record persistent source files outside the temporary staging directory.
      tmp_prefix = os.path.abspath(tmp_dir) + os.sep
      persistent = [d for d in builder.dependencies if not os.path.abspath(d).startswith(tmp_prefix)]
      rayw.record(builder.meta, key, persistent, since_ns=started)
      host = builder.build(rayw_path, mips=mips, threads=threads, compress=compress)
    else:
      host = builder.build(mips=mips, threads=threads)
  host.report.timings["total"] = time.perf_counter() - start
  return host if lighting is None else host.with_lighting(lighting)


def bake(  # noqa: PLR0913  # source, destination and keyword-only options
  source: str | os.PathLike[str],
  out: str | os.PathLike[str],
  *,
  blender_bin: str | os.PathLike[str] | None = None,
  blend_options: BlendOptions = DEFAULT_BLEND_OPTIONS,
  compress: bool | rayw.Compression = False,
  mips: bool = False,
  threads: int | None = None,
) -> Path:
  """Converts a `.blend` file headlessly to a `.rayw` file at `out` and returns `Path(out)`."""
  dst = Path(out)
  if dst.suffix.lower() != rayw.SUFFIX:
    raise ValueError(f"{dst}: expected a {rayw.SUFFIX} output path")
  load(
    source,
    blender_bin=blender_bin,
    blend_options=blend_options,
    cache=dst,
    compress=compress,
    mips=mips,
    threads=threads,
  )
  return dst


def scene(  # noqa: PLR0913  # source and keyword-only load/upload options
  source: str | os.PathLike[str],
  *,
  options: SceneOptions = DEFAULT_SCENE_OPTIONS,
  blender_bin: str | os.PathLike[str] | None = None,
  blend_options: BlendOptions = DEFAULT_BLEND_OPTIONS,
  lighting: Lighting | None = None,
  device: wp.DeviceLike = None,
  cache: str | os.PathLike[str] | bool | None = True,
  compress: bool | rayw.Compression = False,
  mips: bool = False,
  threads: int | None = None,
  verify: rayw.Verify = "files",
) -> GpuScene[None]:
  """Loads a `.blend` file via headless Blender and uploads it to `device` as a `GpuScene`."""
  host = load(
    source,
    blender_bin=blender_bin,
    blend_options=blend_options,
    lighting=lighting,
    cache=cache,
    compress=compress,
    mips=mips,
    threads=threads,
    verify=verify,
  )
  return upload(host, device, options=options)


# Self-contained Blender embedded-Python exporter script (zero external dependencies) ----------

BLENDER_EXPORTER_SCRIPT: Final = r'''"""Self-contained Blender headless exporter for Raywarp (zero external dependencies)."""
import json
import math
import os
import pathlib
import sys

import bpy
import mathutils
import numpy as np


def _argv_after_dash():
  if "--" not in sys.argv:
    raise RuntimeError("Missing '-- <out_dir> <options_json>' arguments")
  idx = sys.argv.index("--")
  args = sys.argv[idx + 1 :]
  if len(args) < 1:
    raise RuntimeError("Missing <out_dir> argument")
  out_dir = pathlib.Path(args[0])
  opts = json.loads(args[1]) if len(args) > 1 else {}
  return out_dir, opts


def _mat4_list(m):
  return [[float(m[r][c]) for c in range(4)] for r in range(4)]


def _save_image_file(image, tex_dir, exported_images):
  if image is None:
    return None
  key = image.as_pointer()
  if key in exported_images:
    return exported_images[key]
  if not image.packed_file and image.filepath:
    abs_path = bpy.path.abspath(image.filepath)
    if os.path.isfile(abs_path):
      exported_images[key] = abs_path
      return abs_path
  tex_dir.mkdir(parents=True, exist_ok=True)
  is_hdr = bool(getattr(image, "is_float", False))
  ext = ".exr" if is_hdr else ".png"
  out_path = tex_dir / f"tex_{len(exported_images):04d}{ext}"
  prev_raw = image.filepath_raw
  prev_fmt = image.file_format
  try:
    image.filepath_raw = str(out_path)
    image.file_format = "OPEN_EXR" if is_hdr else "PNG"
    image.save()
  finally:
    image.filepath_raw = prev_raw
    image.file_format = prev_fmt
  rel = os.path.relpath(out_path, tex_dir.parent)
  exported_images[key] = rel
  return rel


def _uv_xform_from_mapping(node):
  if node is None or node.type != "MAPPING":
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
  loc = node.inputs.get("Location")
  rot = node.inputs.get("Rotation")
  scl = node.inputs.get("Scale")
  tx, ty = (float(loc.default_value[0]), float(loc.default_value[1])) if loc else (0.0, 0.0)
  rz = float(rot.default_value[2]) if rot else 0.0
  sx, sy = (float(scl.default_value[0]), float(scl.default_value[1])) if scl else (1.0, 1.0)
  c, s = math.cos(rz), math.sin(rz)
  return [[sx * c, -sy * s, tx], [sx * s, sy * c, ty]]


def _trace_socket(socket, tex_dir, exported_images, depth=0):
  """Walks upstream Cycles nodes (Reroute, Group, ColorRamp, Mix, HueSat, Math, TexImage)."""
  if socket is None or depth > 16:
    return None, None
  if not socket.is_linked:
    val = socket.default_value
    if hasattr(val, "__len__"):
      return [float(x) for x in val], None
    return float(val), None
  link = socket.links[0]
  node = link.from_node
  ntype = node.type
  if ntype == "REROUTE":
    return _trace_socket(node.inputs[0], tex_dir, exported_images, depth + 1)
  if ntype == "TEX_IMAGE":
    path = _save_image_file(node.image, tex_dir, exported_images)
    if path is None:
      return None, None
    cs_raw = str(getattr(getattr(node.image, "colorspace_settings", None), "name", "sRGB")).lower()
    cs = "linear" if ("non-color" in cs_raw or "linear" in cs_raw or "raw" in cs_raw) else "srgb"
    ext = str(getattr(node, "extension", "REPEAT"))
    uv_xform = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    vec_in = node.inputs.get("Vector")
    if vec_in and vec_in.is_linked:
      uv_xform = _uv_xform_from_mapping(vec_in.links[0].from_node)
    from_sock = getattr(link.from_socket, "name", "Color")
    return None, {"path": path, "colorspace": cs, "wrap_s": ext, "wrap_t": ext, "uv_xform": uv_xform, "from_socket": from_sock}
  if ntype == "VALTORGB":
    elems = list(node.color_ramp.elements)
    if elems:
      mid = elems[len(elems) // 2].color
      return [float(mid[0]), float(mid[1]), float(mid[2]), float(mid[3])], None
    return None, None
  if ntype in ("MIX", "MIX_RGB"):
    a_sock = node.inputs.get("A") or node.inputs.get("Color1") or (node.inputs[6] if len(node.inputs) > 6 else None)
    b_sock = node.inputs.get("B") or node.inputs.get("Color2") or (node.inputs[7] if len(node.inputs) > 7 else None)
    f_sock = node.inputs.get("Factor") or node.inputs.get("Fac") or (node.inputs[0] if len(node.inputs) > 0 else None)
    va, ta = _trace_socket(a_sock, tex_dir, exported_images, depth + 1)
    vb, tb = _trace_socket(b_sock, tex_dir, exported_images, depth + 1)
    if ta is not None:
      return va, ta
    if tb is not None:
      return vb, tb
    fac, _ = _trace_socket(f_sock, tex_dir, exported_images, depth + 1)
    fac = float(fac) if isinstance(fac, (int, float)) else 0.5
    if isinstance(va, list) and isinstance(vb, list) and len(va) == len(vb):
      return [a * (1.0 - fac) + b * fac for a, b in zip(va, vb)], None
    if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
      return float(va) * (1.0 - fac) + float(vb) * fac, None
    return va if va is not None else vb, None
  if ntype == "HUE_SAT":
    col_in = node.inputs.get("Color")
    val, tex = _trace_socket(col_in, tex_dir, exported_images, depth + 1)
    if tex is not None:
      return val, tex
    if isinstance(val, list) and len(val) >= 3:
      v_fac = float(node.inputs["Value"].default_value) if "Value" in node.inputs else 1.0
      return [val[0] * v_fac, val[1] * v_fac, val[2] * v_fac], None
    return val, None
  if ntype == "NORMAL_MAP":
    col_in = node.inputs.get("Color")
    _, tex = _trace_socket(col_in, tex_dir, exported_images, depth + 1)
    if tex is not None:
      s_in = node.inputs.get("Strength")
      tex["strength"] = float(s_in.default_value) if s_in else 1.0
    return None, tex
  if ntype == "GROUP" and getattr(node, "node_tree", None) is not None:
    out_name = link.from_socket.name
    for inner in node.node_tree.nodes:
      if inner.type == "GROUP_OUTPUT":
        sock = inner.inputs.get(out_name)
        if sock is not None:
          return _trace_socket(sock, tex_dir, exported_images, depth + 1)
  if ntype == "VALUE":
    return float(node.outputs[0].default_value), None
  if ntype == "RGB":
    c = node.outputs[0].default_value
    return [float(c[0]), float(c[1]), float(c[2]), float(c[3])], None
  return None, None


def _get_input(node, *names):
  for n in names:
    if n in node.inputs:
      return node.inputs[n]
  return None


def _extract_material(mat, tex_dir, exported_images):
  bm = getattr(mat, "blend_method", None)
  srm = getattr(mat, "surface_render_method", None)
  alpha_mode_init = (
    "MASK" if bm == "CLIP" else ("BLEND" if (bm == "BLEND" or srm == "BLENDED") else "OPAQUE")
  )
  out = {
    "name": mat.name,
    "base_color": [float(mat.diffuse_color[0]), float(mat.diffuse_color[1]), float(mat.diffuse_color[2])],
    "metallic": float(getattr(mat, "metallic", 0.0)),
    "roughness": float(getattr(mat, "roughness", 0.5)),
    "ior": 1.5,
    "specular_ior_level": 0.5,
    "transmission": 0.0,
    "coat_weight": 0.0,
    "coat_roughness": 0.03,
    "coat_ior": 1.5,
    "emission_color": [0.0, 0.0, 0.0],
    "emission_strength": 0.0,
    "alpha": 1.0,
    "alpha_mode": alpha_mode_init,
    "alpha_cutoff": float(getattr(mat, "alpha_threshold", 0.5)),
    "double_sided": not bool(getattr(mat, "use_backface_culling", False)),
    "textures": {},
  }
  if not mat.use_nodes or mat.node_tree is None:
    return out
  surf_node = None
  for n in mat.node_tree.nodes:
    if n.type == "OUTPUT_MATERIAL" and getattr(n, "is_active_output", True):
      s_in = n.inputs.get("Surface")
      if s_in and s_in.is_linked:
        surf_node = s_in.links[0].from_node
        break
  if surf_node is None:
    for n in mat.node_tree.nodes:
      if n.type == "BSDF_PRINCIPLED":
        surf_node = n
        break
  if surf_node is None:
    return out
  if surf_node.type == "EMISSION":
    val, tex = _trace_socket(surf_node.inputs.get("Color"), tex_dir, exported_images)
    if isinstance(val, list) and len(val) >= 3:
      out["emission_color"] = val[:3]
    elif tex is not None:
      out["emission_color"] = [1.0, 1.0, 1.0]
    if tex:
      out["textures"]["emission"] = tex
    sv, _ = _trace_socket(surf_node.inputs.get("Strength"), tex_dir, exported_images)
    out["emission_strength"] = float(sv) if isinstance(sv, (int, float)) else 1.0
    out["base_color"] = [0.0, 0.0, 0.0]
    return out
  if surf_node.type != "BSDF_PRINCIPLED":
    val, tex = _trace_socket(surf_node.inputs.get("Color"), tex_dir, exported_images)
    if isinstance(val, list) and len(val) >= 3:
      out["base_color"] = val[:3]
    elif tex is not None:
      out["base_color"] = [1.0, 1.0, 1.0]
    if tex:
      out["textures"]["base_color"] = tex
    return out

  scalar_fields = (
    ("metallic", ("Metallic",)),
    ("roughness", ("Roughness",)),
    ("ior", ("IOR",)),
    ("specular_ior_level", ("Specular IOR Level", "Specular")),
    ("transmission", ("Transmission Weight", "Transmission")),
    ("coat_weight", ("Coat Weight", "Clearcoat")),
    ("coat_roughness", ("Coat Roughness", "Clearcoat Roughness")),
    ("coat_ior", ("Coat IOR",)),
    ("emission_strength", ("Emission Strength",)),
    ("alpha", ("Alpha",)),
    ("subsurface_weight", ("Subsurface Weight", "Subsurface")),
    ("sheen_weight", ("Sheen Weight", "Sheen")),
    ("sheen_roughness", ("Sheen Roughness",)),
    ("anisotropic", ("Anisotropic",)),
    ("anisotropic_rotation", ("Anisotropic Rotation",)),
  )
  for field, names in scalar_fields:
    sock = _get_input(surf_node, *names)
    if sock is None:
      continue
    if field == "alpha" and sock.is_linked and sock.links[0].from_node.type == "MATH":
      mnode = sock.links[0].from_node
      if getattr(mnode, "operation", "") in ("GREATER_THAN", "LESS_THAN", "ROUND"):
        out["alpha_mode"] = "MASK"
        if len(mnode.inputs) > 1 and not mnode.inputs[1].is_linked:
          out["alpha_cutoff"] = float(mnode.inputs[1].default_value)
        val, tex = _trace_socket(mnode.inputs[0], tex_dir, exported_images)
      else:
        val, tex = _trace_socket(sock, tex_dir, exported_images)
    else:
      val, tex = _trace_socket(sock, tex_dir, exported_images)
    if isinstance(val, (int, float)):
      out[field] = float(val)
    elif tex is not None:
      out[field] = 1.0
    if tex is not None and field in ("metallic", "roughness", "alpha"):
      if field == "alpha":
        tex = dict(tex)
        tex["channel"] = 3 if tex.get("from_socket") == "Alpha" else 0
      out["textures"][field] = tex

  for field, names in (
    ("base_color", ("Base Color",)),
    ("emission_color", ("Emission Color", "Emission")),
    ("sheen_tint", ("Sheen Tint",)),
  ):
    sock = _get_input(surf_node, *names)
    if sock is None:
      continue
    val, tex = _trace_socket(sock, tex_dir, exported_images)
    if isinstance(val, list) and len(val) >= 3:
      out[field] = val[:3]
    elif tex is not None:
      out[field] = [1.0, 1.0, 1.0]
    if tex is not None and field in ("base_color", "emission_color"):
      out["textures"]["emission" if field == "emission_color" else "base_color"] = tex

  norm_sock = surf_node.inputs.get("Normal")
  if norm_sock is not None and norm_sock.is_linked:
    _, tex = _trace_socket(norm_sock, tex_dir, exported_images)
    if tex is not None:
      out["textures"]["normal"] = tex
  return out


def _write_pfm(path, img_rgb):
  arr = np.ascontiguousarray(img_rgb, dtype=np.float32)
  h, w = int(arr.shape[0]), int(arr.shape[1])
  header = f"PF\n{w} {h}\n-1.0\n".encode("ascii")
  pixels = np.ascontiguousarray(arr[::-1], dtype="<f4").tobytes()
  pathlib.Path(path).write_bytes(header + pixels)


def _bake_procedural_world(world, out_dir, opts):
  width = int(opts.get("world_bake_width", 1024))
  height = int(opts.get("world_bake_height", 512))
  samples = int(opts.get("world_bake_samples", 64))
  fmt = str(opts.get("world_bake_format", "exr")).lower()
  tmp_scene = bpy.data.scenes.new("__raywarp_world_bake")
  cam_data = bpy.data.cameras.new("__raywarp_world_cam")
  cam_obj = bpy.data.objects.new("__raywarp_world_cam", cam_data)
  try:
    tmp_scene.collection.objects.link(cam_obj)
    tmp_scene.camera = cam_obj
    tmp_scene.world = world
    cam_data.type = "PANO"
    if hasattr(cam_data, "panorama_type"):
      cam_data.panorama_type = "EQUIRECTANGULAR"
    if hasattr(cam_data, "cycles") and hasattr(cam_data.cycles, "panorama_type"):
      cam_data.cycles.panorama_type = "EQUIRECTANGULAR"
    # Align equirectangular center column with +X and row 0 with +Z (Raywarp LATLONG).
    cam_obj.rotation_euler = mathutils.Euler((math.pi * 0.5, 0.0, -math.pi * 0.5), "XYZ")
    tmp_scene.render.engine = "CYCLES"
    tmp_scene.cycles.device = "CPU"
    tmp_scene.cycles.samples = samples
    tmp_scene.cycles.use_denoising = False
    tmp_scene.render.resolution_x = width
    tmp_scene.render.resolution_y = height
    tmp_scene.render.resolution_percentage = 100
    tmp_scene.render.image_settings.file_format = "OPEN_EXR"
    tmp_scene.render.image_settings.color_depth = "32"
    tmp_scene.render.image_settings.color_mode = "RGB"
    exr_path = out_dir / "world_env.exr"
    tmp_scene.render.filepath = str(exr_path)
    bpy.ops.render.render(write_still=True, scene=tmp_scene.name)
    if fmt == "pfm":
      img = bpy.data.images.load(str(exr_path))
      try:
        px = np.empty(width * height * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        rgb = px.reshape(height, width, 4)[::-1, :, :3]
      finally:
        bpy.data.images.remove(img)
      pfm_path = out_dir / "world_env.pfm"
      _write_pfm(pfm_path, rgb)
      exr_path.unlink(missing_ok=True)
      return {"mode": "baked", "name": world.name, "path": pfm_path.name, "strength": 1.0, "color": [1.0, 1.0, 1.0]}
    return {"mode": "baked", "name": world.name, "path": exr_path.name, "strength": 1.0, "color": [1.0, 1.0, 1.0]}
  finally:
    bpy.data.scenes.remove(tmp_scene, do_unlink=True)
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data, do_unlink=True)


def _extract_world(scene, out_dir, tex_dir, exported_images, opts):
  world = scene.world
  if world is None:
    return None
  if not world.use_nodes or world.node_tree is None:
    c = list(world.color)
    return {"mode": "constant", "name": world.name, "color": [float(c[0]), float(c[1]), float(c[2])], "strength": 1.0}
  bg_node = None
  for n in world.node_tree.nodes:
    if n.type == "OUTPUT_WORLD" and getattr(n, "is_active_output", True):
      s_in = n.inputs.get("Surface")
      if s_in and s_in.is_linked:
        bg_node = s_in.links[0].from_node
        break
  if bg_node is None:
    return None
  if bg_node.type == "BACKGROUND":
    col_in = bg_node.inputs.get("Color")
    str_in = bg_node.inputs.get("Strength")
    strength = float(str_in.default_value) if (str_in and not str_in.is_linked) else 1.0
    if col_in is not None and not col_in.is_linked and (str_in is None or not str_in.is_linked):
      c = col_in.default_value
      return {
        "mode": "constant",
        "name": world.name,
        "color": [float(c[0]), float(c[1]), float(c[2])],
        "strength": strength,
      }
    if col_in is not None and col_in.is_linked and col_in.links[0].from_node.type == "TEX_ENVIRONMENT":
      env_node = col_in.links[0].from_node
      path = _save_image_file(env_node.image, tex_dir, exported_images)
      if path is not None and (str_in is None or not str_in.is_linked):
        rot_z = 0.0
        vec_in = env_node.inputs.get("Vector")
        if vec_in and vec_in.is_linked and vec_in.links[0].from_node.type == "MAPPING":
          rot = vec_in.links[0].from_node.inputs.get("Rotation")
          if rot is not None:
            rot_z = float(rot.default_value[2])
        return {"mode": "image", "name": world.name, "path": path, "strength": strength, "rotation_z": rot_z}
  return _bake_procedural_world(world, out_dir, opts)


def _export_mesh_npz(mesh, npz_path):
  mesh.calc_loop_triangles()
  n_verts = len(mesh.vertices)
  n_tris = len(mesh.loop_triangles)
  if n_verts == 0 or n_tris == 0:
    return False
  pts = np.empty(n_verts * 3, dtype=np.float32)
  mesh.vertices.foreach_get("co", pts)
  pts = pts.reshape(n_verts, 3)

  tris = np.empty(n_tris * 3, dtype=np.int32)
  mesh.loop_triangles.foreach_get("vertices", tris)
  tris = tris.reshape(n_tris, 3)

  loops = np.empty(n_tris * 3, dtype=np.int32)
  mesh.loop_triangles.foreach_get("loops", loops)
  loops = loops.reshape(n_tris, 3)

  tri_part = np.empty(n_tris, dtype=np.int32)
  mesh.loop_triangles.foreach_get("material_index", tri_part)

  payload = {"points": pts, "tris": tris, "tri_part": tri_part}
  split_n = np.empty(n_tris * 9, dtype=np.float32)
  mesh.loop_triangles.foreach_get("split_normals", split_n)
  payload["normals"] = split_n.reshape(n_tris * 3, 3)
  payload["normal_idx"] = np.arange(n_tris * 3, dtype=np.int32).reshape(n_tris, 3)

  uv_layers = list(mesh.uv_layers)
  if uv_layers:
    uv0 = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    uv_layers[0].data.foreach_get("uv", uv0)
    payload["uvs"] = uv0.reshape(-1, 2)
    payload["uv_idx"] = loops
  if len(uv_layers) > 1:
    uv1 = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    uv_layers[1].data.foreach_get("uv", uv1)
    payload["uvs1"] = uv1.reshape(-1, 2)
    payload["uv1_idx"] = loops

  color_attrs = getattr(mesh, "color_attributes", None)
  if color_attrs and color_attrs.active_color is not None:
    ca = color_attrs.active_color
    if ca.domain == "CORNER" and len(ca.data) == len(mesh.loops):
      col = np.empty(len(mesh.loops) * 4, dtype=np.float32)
      ca.data.foreach_get("color", col)
      payload["colors"] = col.reshape(-1, 4)
      payload["color_idx"] = loops
    elif ca.domain == "POINT" and len(ca.data) == n_verts:
      col = np.empty(n_verts * 4, dtype=np.float32)
      ca.data.foreach_get("color", col)
      payload["colors"] = col.reshape(-1, 4)
      payload["color_idx"] = tris

  npz_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(npz_path, **payload)
  return True


def main():
  out_dir, opts = _argv_after_dash()
  out_dir.mkdir(parents=True, exist_ok=True)
  mesh_dir = out_dir / "meshes"
  tex_dir = out_dir / "textures"
  scene = bpy.context.scene
  depsgraph = bpy.context.evaluated_depsgraph_get()

  exported_images = {}
  mat_index_by_ptr = {}
  materials_out = []

  def _reg_material(mat):
    if mat is None:
      return -1
    ptr = mat.as_pointer()
    if ptr not in mat_index_by_ptr:
      mat_index_by_ptr[ptr] = len(materials_out)
      materials_out.append(_extract_material(mat, tex_dir, exported_images))
    return mat_index_by_ptr[ptr]

  mesh_id_by_key = {}
  meshes_out = []
  instances_out = []
  lights_out = []
  cameras_out = []
  active_cam = scene.camera

  for inst in depsgraph.object_instances:
    obj = inst.instance_object if inst.is_instance else inst.object
    if obj is None:
      continue
    if obj.type in ("MESH", "CURVE", "SURFACE", "META", "FONT"):
      mat_slots = [_reg_material(slot.material) for slot in obj.material_slots]
      data_ptr = obj.data.as_pointer() if obj.data is not None else obj.as_pointer()
      key = (data_ptr, tuple(mat_slots))
      if key not in mesh_id_by_key:
        eval_mesh = obj.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
        try:
          if eval_mesh is None:
            mesh_id_by_key[key] = -1
          else:
            mid = len(meshes_out)
            rel_file = f"meshes/mesh_{mid:05d}.npz"
            ok = _export_mesh_npz(eval_mesh, out_dir / rel_file)
            if ok:
              mesh_id_by_key[key] = mid
              meshes_out.append({"id": mid, "file": rel_file, "materials": mat_slots})
            else:
              mesh_id_by_key[key] = -1
        finally:
          obj.to_mesh_clear()
      mid = mesh_id_by_key[key]
      if mid >= 0:
        instances_out.append({"name": obj.name, "mesh_id": mid, "xform": _mat4_list(inst.matrix_world)})
    elif obj.type == "LIGHT":
      ld = obj.data
      lights_out.append({
        "name": obj.name,
        "type": ld.type,
        "xform": _mat4_list(inst.matrix_world),
        "color": [float(ld.color[0]), float(ld.color[1]), float(ld.color[2])],
        "energy": float(ld.energy),
        "exposure": float(getattr(ld, "exposure", 0.0)),
        "normalize": bool(getattr(ld, "normalize", True)),
        "shadow_soft_size": float(getattr(ld, "shadow_soft_size", 0.0)),
        "angle": float(getattr(ld, "angle", 0.00918)),
        "spot_size": float(getattr(ld, "spot_size", math.radians(45.0))),
        "spot_blend": float(getattr(ld, "spot_blend", 0.15)),
        "shape": str(getattr(ld, "shape", "SQUARE")),
        "size": float(getattr(ld, "size", 1.0)),
        "size_y": float(getattr(ld, "size_y", getattr(ld, "size", 1.0))),
        "use_shadow": bool(getattr(ld, "use_shadow", True)),
      })
    elif obj.type == "CAMERA" and not inst.is_instance:
      cd = obj.data
      dof = getattr(cd, "dof", None)
      cameras_out.append({
        "name": obj.name,
        "type": cd.type,
        "xform": _mat4_list(inst.matrix_world),
        "lens": float(cd.lens),
        "sensor_width": float(cd.sensor_width),
        "sensor_height": float(cd.sensor_height),
        "ortho_scale": float(cd.ortho_scale),
        "shift_x": float(cd.shift_x),
        "shift_y": float(cd.shift_y),
        "clip_start": float(cd.clip_start),
        "clip_end": float(cd.clip_end),
        "use_dof": bool(dof.use_dof) if dof else False,
        "aperture_fstop": float(dof.aperture_fstop) if dof else 0.0,
        "focus_distance": float(dof.focus_distance) if dof else 10.0,
        "is_active": bool(active_cam is not None and obj.original == active_cam),
      })

  world_out = _extract_world(scene, out_dir, tex_dir, exported_images, opts)
  manifest = {
    "format": "raywarp-blend-v1",
    "blender_version": ".".join(str(v) for v in bpy.app.version),
    "materials": materials_out,
    "meshes": meshes_out,
    "instances": instances_out,
    "lights": lights_out,
    "cameras": cameras_out,
    "world": world_out,
  }
  (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
  main()
'''
