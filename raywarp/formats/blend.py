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
from raywarp.scene.build.chunk import chunk_mesh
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
_EXPORTER_PATH: Final = Path(__file__).with_name("_blend_export.py")
BLENDER_EXPORTER_SCRIPT: Final[str] = _EXPORTER_PATH.read_text(encoding="utf-8")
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
  cmd = [
    os.fspath(exe),
    "--background",
    "--factory-startup",
    "-noaudio",
    os.fspath(blend_path),
    "--python",
    os.fspath(_EXPORTER_PATH),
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


def _as_vec4(value: object, default: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
  """Extracts a finite 4-tuple or returns `default`."""
  if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) >= 4:
    return (
      _as_float(value[0], default[0]),
      _as_float(value[1], default[1]),
      _as_float(value[2], default[2]),
      _as_float(value[3], default[3]),
    )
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


def _add_bump_texture(
  builder: SceneBuilder,
  spec: Mapping[str, object],
  export_root: Path,
  *,
  max_size: int | None,
) -> TextureId:
  """Converts a Cycles `BUMP` height map texture into a tangent-space normal map."""
  from PIL import Image

  raw_path = spec.get("path")
  if not isinstance(raw_path, str) or not raw_path:
    return NO_TEXTURE
  file_path = _resolve_asset_path(raw_path, export_root)
  if not file_path.is_file():
    builder.report.drop("blend.texture.missing", str(file_path))
    return NO_TEXTURE
  wrap_s = _WRAP_MAP.get(str(spec.get("wrap_s", "REPEAT")).upper(), Wrap.REPEAT)
  wrap_t = _WRAP_MAP.get(str(spec.get("wrap_t", "REPEAT")).upper(), Wrap.REPEAT)
  builder.dependencies.add(os.path.abspath(os.fspath(file_path)))
  with Image.open(file_path) as img:
    raw = np.asarray(img.convert("F"), dtype=np.float32)
    h_map = (raw / 255.0).astype(np.float32) if img.mode not in ("F", "I") else raw
  strength = max(0.0, _as_float(spec.get("strength"), 1.0))
  distance = _as_float(spec.get("distance"), 1.0)
  scale = float(strength * distance * (-1.0 if bool(spec.get("invert", False)) else 1.0))
  if wrap_s == Wrap.REPEAT:
    dh_du = 0.5 * (np.roll(h_map, -1, axis=1) - np.roll(h_map, 1, axis=1))
  else:
    p = np.pad(h_map, ((0, 0), (1, 1)), mode="edge")
    dh_du = 0.5 * (p[:, 2:] - p[:, :-2])
  if wrap_t == Wrap.REPEAT:
    dh_dv = 0.5 * (np.roll(h_map, -1, axis=0) - np.roll(h_map, 1, axis=0))
  else:
    p = np.pad(h_map, ((1, 1), (0, 0)), mode="edge")
    dh_dv = 0.5 * (p[2:, :] - p[:-2, :])
  nx = (-dh_du * scale).astype(np.float32)
  ny = (dh_dv * scale).astype(np.float32)
  nz = np.ones_like(h_map, dtype=np.float32)
  inv_len = (1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)).astype(np.float32)
  nrm = np.stack([nx * inv_len, ny * inv_len, nz * inv_len], axis=-1)
  nrm_u8 = np.ascontiguousarray(np.clip((0.5 * nrm + 0.5) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8))
  return builder.add_texture(nrm_u8, colorspace=ColorSpace.LIN_REC709, wrap=(wrap_s, wrap_t), max_size=max_size)


def _bind_material_textures(
  builder: SceneBuilder,
  spec: Mapping[str, object],
  export_root: Path,
  *,
  max_size: int | None,
) -> tuple[tuple[tuple[Slot, TextureRef], ...], tuple[tuple[str, TextureRef], ...], bool]:
  """Builds sorted `(Slot, TextureRef)` and extra OpenPBR texture bindings for a Blender material
  spec; returns `(bindings, extra_bindings, has_alpha_tex)`."""
  tex_map = spec.get("textures")
  if not isinstance(tex_map, Mapping):
    return (), (), False
  bindings: list[tuple[Slot, TextureRef]] = []
  extra_bindings: list[tuple[str, TextureRef]] = []
  has_alpha = False
  slot_table: tuple[tuple[str, Slot, ColorSpace, int], ...] = (
    ("base_color", Slot.BASE_COLOR, ColorSpace.SRGB_REC709, CHANNEL_RGB),
    ("metallic", Slot.BASE_METALNESS, ColorSpace.LIN_REC709, CHANNEL_R),
    ("roughness", Slot.SPECULAR_ROUGHNESS, ColorSpace.LIN_REC709, CHANNEL_R),
    ("transmission", Slot.TRANSMISSION_WEIGHT, ColorSpace.LIN_REC709, CHANNEL_R),
    ("emission", Slot.EMISSION_COLOR, ColorSpace.SRGB_REC709, CHANNEL_RGB),
    ("alpha", Slot.GEOMETRY_OPACITY, ColorSpace.LIN_REC709, CHANNEL_A),
    ("normal", Slot.GEOMETRY_NORMAL, ColorSpace.LIN_REC709, CHANNEL_RGB),
  )
  for key, slot, default_cs, default_ch in slot_table:
    entry = tex_map.get(key)
    if not isinstance(entry, Mapping):
      continue
    is_bump = slot == Slot.GEOMETRY_NORMAL and bool(entry.get("bump", False))
    tid = (
      _add_bump_texture(builder, entry, export_root, max_size=max_size)
      if is_bump
      else _add_exported_texture(builder, entry, export_root, default_colorspace=default_cs, max_size=max_size)
    )
    if tid == NO_TEXTURE:
      continue
    uv_xform = _as_uv_xform(entry.get("uv_xform"))
    uv_set = int(_as_float(entry.get("uv_set"), 0.0))
    if slot == Slot.GEOMETRY_NORMAL:
      strength = 1.0 if is_bump else max(0.0, _as_float(entry.get("strength"), 1.0))
      scale, bias = normal_map.unpack((strength, strength))
      bindings.append((slot, TextureRef(tid, channel=CHANNEL_RGB, scale=scale, bias=bias, uv_xform=uv_xform, uv_set=uv_set)))
    else:
      ch = int(_as_float(entry.get("channel"), float(default_ch)))
      scale = _as_vec4(entry.get("scale"), (1.0, 1.0, 1.0, 1.0))
      bias = _as_vec4(entry.get("bias"), (0.0, 0.0, 0.0, 0.0))
      if slot == Slot.GEOMETRY_OPACITY:
        has_alpha = True
      bindings.append((slot, TextureRef(tid, channel=ch, scale=scale, bias=bias, uv_xform=uv_xform, uv_set=uv_set)))
  extra_table: tuple[tuple[str, str, ColorSpace, int], ...] = (
    ("coat_weight", "coat_weight", ColorSpace.LIN_REC709, CHANNEL_R),
    ("coat_roughness", "coat_roughness", ColorSpace.LIN_REC709, CHANNEL_R),
    ("subsurface_weight", "subsurface_weight", ColorSpace.LIN_REC709, CHANNEL_R),
    ("sheen_weight", "fuzz_weight", ColorSpace.LIN_REC709, CHANNEL_R),
    ("sheen_roughness", "fuzz_roughness", ColorSpace.LIN_REC709, CHANNEL_R),
    ("sheen_tint", "fuzz_color", ColorSpace.SRGB_REC709, CHANNEL_RGB),
    ("anisotropic", "specular_roughness_anisotropy", ColorSpace.LIN_REC709, CHANNEL_R),
  )
  for key, extra_name, default_cs, default_ch in extra_table:
    entry = tex_map.get(key)
    if not isinstance(entry, Mapping):
      continue
    tid = _add_exported_texture(builder, entry, export_root, default_colorspace=default_cs, max_size=max_size)
    if tid == NO_TEXTURE:
      continue
    uv_xform = _as_uv_xform(entry.get("uv_xform"))
    uv_set = int(_as_float(entry.get("uv_set"), 0.0))
    ch = int(_as_float(entry.get("channel"), float(default_ch)))
    scale = _as_vec4(entry.get("scale"), (1.0, 1.0, 1.0, 1.0))
    bias = _as_vec4(entry.get("bias"), (0.0, 0.0, 0.0, 0.0))
    extra_bindings.append(
      (extra_name, TextureRef(tid, channel=ch, scale=scale, bias=bias, uv_xform=uv_xform, uv_set=uv_set))
    )
  bindings.sort(key=lambda item: int(item[0]))
  extra_bindings.sort(key=lambda item: item[0])
  return tuple(bindings), tuple(extra_bindings), has_alpha


def _forward_diagnostics(builder: SceneBuilder, spec: Mapping[str, object]) -> None:
  """Forwards exported `dropped` / `approximated` diagnostic entries into `builder.report`."""
  for field, record in (("dropped", builder.report.drop), ("approximated", builder.report.approx)):
    items = spec.get(field)
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
      continue
    for entry in items:
      if isinstance(entry, Mapping):
        key = entry.get("key")
        if isinstance(key, str) and key:
          where = entry.get("where")
          record(key, str(where) if where is not None else None)


def _parse_material(
  builder: SceneBuilder, spec: Mapping[str, object], export_root: Path, *, max_size: int | None
) -> MaterialId:
  """Converts one exported Principled BSDF material dictionary into a canonical OpenPBR Material."""
  _forward_diagnostics(builder, spec)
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
  transmission = min(1.0, max(0.0, _as_float(spec.get("transmission"), 1.0 if "transmission" in tex_keys else 0.0)))
  coat_weight = min(1.0, max(0.0, _as_float(spec.get("coat_weight"), 1.0 if "coat_weight" in tex_keys else 0.0)))
  coat_roughness = min(1.0, max(0.0, _as_float(spec.get("coat_roughness"), 1.0 if "coat_roughness" in tex_keys else 0.03)))
  coat_ior = max(1.0, _as_float(spec.get("coat_ior"), 1.5))
  em_default = (1.0, 1.0, 1.0) if "emission" in tex_keys else (0.0, 0.0, 0.0)
  emission_color = _as_rgb(spec.get("emission_color"), em_default)
  emission_strength = max(0.0, _as_float(spec.get("emission_strength"), 0.0))
  opacity = min(1.0, max(0.0, _as_float(spec.get("alpha"), 1.0)))
  textures, extra_textures, has_alpha_tex = _bind_material_textures(builder, spec, export_root, max_size=max_size)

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
    textures=extra_textures,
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


def _right_handed_frame(raw_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Orthonormalizes a 4x4 transform and flips X if `det < 0` so camera/light frames stay det=+1."""
  frame, scales = orthonormalize(raw_mat)
  if float(np.linalg.det(frame[:3, :3])) < 0.0:
    frame = frame.copy()
    frame[:3, 0] = -frame[:3, 0]
  return frame, scales


def _parse_light(builder: SceneBuilder, spec: Mapping[str, object]) -> None:
  """Converts one Blender light entry (`SUN`, `POINT`, `SPOT`, `AREA`) into a Raywarp `Light`."""
  kind_str = str(spec.get("type", "POINT")).upper()
  name = str(spec.get("name", ""))
  raw_mat = np.asarray(spec.get("xform", np.eye(4)), dtype=np.float64).reshape(4, 4)
  frame, scales = _right_handed_frame(raw_mat)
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
    sx, sy = abs(float(scales[0])), abs(float(scales[1]))
    base_size = _as_float(spec.get("size"), 1.0)
    base_size_y = _as_float(spec.get("size_y"), base_size) if shape in ("RECTANGLE", "ELLIPSE") else base_size
    size_x = max(1e-4, base_size * sx)
    size_y = max(1e-4, base_size_y * sy)
    if shape in ("DISK", "ELLIPSE"):
      # Semi-axes along the light's X and Y (a DISK's size is both; the object's scale per axis).
      a, b = 0.5 * size_x, 0.5 * size_y
      area_den = (math.pi * a * b) if normalize else 1.0
      intensity = energy / (math.pi * area_den)
      builder.add_light(
        Light(
          kind=LightKind.DISK,
          intensity=intensity,
          color=color,
          radius=a,
          radius_y=b,
          shadow_enable=shadows,
          xform=frame,
          path=name,
        )
      )
    else:
      width, height = size_x, size_y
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
  frame, _ = _right_handed_frame(raw_mat)
  cam_type = str(spec.get("type", "PERSP")).upper()
  projection = Projection.ORTHOGRAPHIC if cam_type == "ORTHO" else Projection.PERSPECTIVE
  sensor_w = max(1e-3, _as_float(spec.get("sensor_width"), 36.0))
  sensor_h = max(1e-3, _as_float(spec.get("sensor_height"), 24.0))
  sensor_fit = str(spec.get("sensor_fit", "AUTO")).upper()
  res_x = _as_float(spec.get("res_x"), 0.0)
  res_y = _as_float(spec.get("res_y"), 0.0)
  aspect = (res_x / res_y) if (res_x > 0.0 and res_y > 0.0) else (sensor_w / sensor_h)
  if projection == Projection.ORTHOGRAPHIC:
    ortho = max(1e-4, _as_float(spec.get("ortho_scale"), 6.0))
    if sensor_fit == "VERTICAL" or (sensor_fit == "AUTO" and aspect < 1.0):
      v_ap = ortho
      h_ap = ortho * aspect
    else:
      h_ap = ortho
      v_ap = ortho / aspect
    focal = 1.0
  else:
    if sensor_fit == "VERTICAL":
      v_ap = sensor_h
      h_ap = sensor_h * aspect
    elif sensor_fit == "HORIZONTAL":
      h_ap = sensor_w
      v_ap = sensor_w / aspect
    elif res_x > 0.0 and res_y > 0.0:
      # Blender AUTO fits `sensor_width` along the larger image dimension.
      if aspect >= 1.0:
        h_ap = sensor_w
        v_ap = sensor_w / aspect
      else:
        v_ap = sensor_w
        h_ap = sensor_w * aspect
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
  # Blender defines both shift_x and shift_y as fractions of max(h_ap, v_ap).
  shift_scale = max(h_ap, v_ap)
  builder.add_camera(
    name,
    Camera(
      xform=frame.astype(np.float32),
      projection=int(projection),
      focal_length=focal,
      horizontal_aperture=h_ap,
      vertical_aperture=v_ap,
      horizontal_offset=_as_float(spec.get("shift_x"), 0.0) * shift_scale,
      vertical_offset=_as_float(spec.get("shift_y"), 0.0) * shift_scale,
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


def _register_export_mesh(
  builder: SceneBuilder,
  npz_path: Path,
  slot_mats: Sequence[MaterialId],
  *,
  options: BlendOptions,
) -> list[tuple[MeshId, MaterialId, str]]:
  """Loads and registers one exported mesh (with optional spatial chunking) once for reuse across
  all instances; returns `[(mesh_id, material_id, path_suffix), ...]`."""
  points, tris, attrs, tri_part = _load_mesh_npz(npz_path)
  if not len(tris):
    return []
  use_parts = len(slot_mats) > 1 and tri_part is not None
  threshold = options.chunk_max_tris
  if threshold is not None and len(tris) > threshold:
    clamped = np.clip(tri_part, 0, len(slot_mats) - 1) if use_parts and tri_part is not None else None
    chunks = chunk_mesh(
      points,
      tris,
      attrs,
      tri_part=clamped,
      max_tris=threshold,
      weld=options.weld_vertices,
    )
    entries: list[tuple[MeshId, MaterialId, str]] = []
    for ci, ch in enumerate(chunks):
      chunk_suffix = "" if len(chunks) == 1 else f"/chunk_{ci}"
      if use_parts and ch.tri_part is not None:
        part_ids = builder.add_mesh_parts(ch.points, ch.tris, tri_part=ch.tri_part, nparts=len(slot_mats), **ch.attributes)
        for pi, (mesh_id, mat_id) in enumerate(zip(part_ids, slot_mats, strict=True)):
          if mesh_id != NO_MESH:
            entries.append((mesh_id, mat_id, f"{chunk_suffix}/part_{pi}"))
      else:
        mesh_id = builder.add_mesh(ch.points, ch.tris, **ch.attributes)
        entries.append((mesh_id, slot_mats[0] if slot_mats else NO_MATERIAL, chunk_suffix))
    return entries

  if use_parts and tri_part is not None:
    clamped = np.clip(tri_part, 0, len(slot_mats) - 1)
    part_ids = builder.add_mesh_parts(points, tris, tri_part=clamped, nparts=len(slot_mats), **attrs)
    return [
      (mesh_id, mat_id, "" if len(part_ids) == 1 else f"/part_{pi}")
      for pi, (mesh_id, mat_id) in enumerate(zip(part_ids, slot_mats, strict=True))
      if mesh_id != NO_MESH
    ]
  one_id = builder.add_mesh(points, tris, **attrs)
  return [(one_id, slot_mats[0] if slot_mats else NO_MATERIAL, "")]


def _add_mesh_instances(
  builder: SceneBuilder,
  meshes_raw: Sequence[object],
  instances_raw: Sequence[object],
  mat_ids: Sequence[MaterialId],
  export_root: Path,
  *,
  options: BlendOptions,
) -> None:
  """Loads exported `.npz` meshes (caching both unchunked and 64k-chunked meshes) and registers
  every instance."""
  mesh_entries = _index_mesh_entries(meshes_raw, mat_ids, export_root)
  loaded_parts: dict[tuple[str, tuple[MaterialId, ...]], list[tuple[MeshId, MaterialId, str]]] = {}

  for inst in instances_raw:
    if not isinstance(inst, Mapping):
      continue
    mid = int(_as_float(inst.get("mesh_id"), -1.0))
    if mid not in mesh_entries:
      continue
    npz_path, slot_mats = mesh_entries[mid]
    cache_key = (str(npz_path), tuple(slot_mats))
    if cache_key not in loaded_parts:
      if not npz_path.is_file():
        builder.report.drop("blend.mesh.missing", str(npz_path))
        continue
      loaded_parts[cache_key] = _register_export_mesh(builder, npz_path, slot_mats, options=options)
    xform = np.asarray(inst.get("xform", np.eye(4)), dtype=np.float32).reshape(4, 4)
    inst_path = str(inst.get("name", "")) or None
    for mesh_id, mat_id, suffix in loaded_parts[cache_key]:
      part_path = None if inst_path is None else f"{inst_path}{suffix}"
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
  _forward_diagnostics(builder, manifest)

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
  """Content digest of this adapter (host parser + Blender exporter) for `.rayw` invalidation."""
  return code_digest([
    ("blend.py", Path(__file__).read_bytes()),
    ("_blend_export.py", _EXPORTER_PATH.read_bytes()),
  ])


@functools.cache
def _blender_version_str(exe: str) -> str:
  """Queries `<exe> --version` once per Blender binary path for `.rayw` cache invalidation."""
  try:
    proc = subprocess.run([exe, "--version"], capture_output=True, text=True, check=False, timeout=10.0)
    first = (proc.stdout or "").splitlines()
    if proc.returncode == 0 and first:
      return first[0].strip()
  except (OSError, subprocess.SubprocessError):
    pass
  return "unknown"


def _blend_cache_key(
  source: Path, *, options: BlendOptions, mips: bool, blender_bin: str | os.PathLike[str] | None = None
) -> rayw.CacheKey:
  """`.rayw` cache key for `.blend` source `source` (includes Blender executable version)."""
  libs = dict(rayw.installed_versions("numpy", "Pillow", "OpenEXR"))
  try:
    exe = find_blender(blender_bin)
    libs["blender"] = _blender_version_str(os.fspath(exe))
  except FileNotFoundError:
    libs["blender"] = "missing"
  return rayw.CacheKey(
    adapter="blend",
    source=os.path.abspath(os.fspath(source)),
    options={**options.to_json(), "mips": mips},
    code=f"blend-{converter_digest()[:16]}",
    libraries=libs,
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
    key = _blend_cache_key(path, options=blend_options, mips=mips, blender_bin=blender_bin)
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
