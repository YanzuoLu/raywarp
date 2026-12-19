"""Direct glTF 2.0 (.gltf / .glb) -> `SceneBuilder` loader with full canonical OpenPBR fidelity.

Loads meshes (`TRIANGLES`, `TRIANGLE_STRIP`, `TRIANGLE_FAN`), all glTF 2.0 PBR materials and
KHR extensions (`KHR_materials_transmission`, `KHR_materials_volume`, `KHR_materials_ior`,
`KHR_materials_specular`, `KHR_materials_clearcoat` with factor/roughness/normal maps,
`KHR_materials_sheen`, `KHR_materials_anisotropy`, `KHR_materials_emissive_strength`,
`KHR_materials_unlit`, `KHR_materials_pbrSpecularGlossiness`, `KHR_texture_transform`,
`MSFT_texture_dds`), punctual lights (`KHR_lights_punctual` including `range`), and both
perspective and orthographic cameras directly into Raywarp's format-neutral `SceneBuilder`
(Z-up, metres) without lossy UsdPreviewSurface conversion.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import io
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, final

import numpy as np
from PIL import Image

if TYPE_CHECKING:
  from shape_extensions import IntVar

from raywarp.core.pipeline.upload.options import DEFAULT_SCENE_OPTIONS, SceneOptions
from raywarp.formats.gltf import schema
from raywarp.formats.gltf.reader import (
  SUPPORTED_EXTENSIONS,
  TRIANGLES,
  Gltf,
  convert_pil_image,
  decode_pil_array,
  format_extension_hint,
)
from raywarp.formats.gltf.values import Object, TextureInfo, num, nums, obj
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.build.mesh_pool import MeshAttributes, finite_attributes
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model import openpbr
from raywarp.scene.model.lights import Light, LightExt, Shaping
from raywarp.scene.model.material import Material, OpenPbrExtras
from raywarp.scene.model.types import (
  CHANNEL_A,
  CHANNEL_B,
  CHANNEL_G,
  CHANNEL_R,
  CHANNEL_RGB,
  NO_MATERIAL,
  NO_TEXTURE,
  AlphaMode,
  Camera,
  InstanceFlags,
  InstanceKind,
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

type Matrix4 = np.ndarray[[4, 4], np.dtype[np.float64]]
type UvRows = tuple[tuple[float, float, float], tuple[float, float, float]]

# glTF primitive modes (glTF 2.0 §3.7.2.1).
TRIANGLE_STRIP: Final = 5
TRIANGLE_FAN: Final = 6
_SUPPORTED_MODES: Final = (TRIANGLES, TRIANGLE_STRIP, TRIANGLE_FAN)

# glTF sampler wrap modes (glTF 2.0 §5.26) -> core Wrap.
_WRAPS: Final = {33071: Wrap.CLAMP, 33648: Wrap.MIRROR, 10497: Wrap.REPEAT}
_REPEAT: Final = 10497
# glTF Y-up -> Raywarp Z-up rotation (matches `formats/usd/stage/reader.stage_root`).
_Y_TO_Z: Final = np.array(
  [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64
)
# Camera defaults (matching `to_usd.py`).
_ASPECT: Final = 1.5
_APERTURE_MM: Final = 24.0
_NEAR_M: Final = 0.1
_DIELECTRIC_F0: Final = 0.04
_DIRECT_IMAGE_SUFFIXES: Final = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".tga", ".webp", ".exr", ".hdr")


def _index(value: int | None, what: str) -> int:
  """A required glTF index (raises ValueError when missing)."""
  if value is None:
    raise ValueError(f"glTF: {what} has no index")
  return value


def _texture_info(o: Object) -> schema.TextureInfo:
  """A textureInfo JSON object from an extension."""
  if "index" not in o:
    raise ValueError(f"glTF: textureInfo without an index: {o!r}")
  return schema.TextureInfo(
    index=int(num(o, "index", 0)), texCoord=int(num(o, "texCoord", 0)), extensions=dict(obj(o, "extensions"))
  )


def triangulate_indices(
  mode: int, raw: np.ndarray[tuple[int, ...], np.dtype[np.int32]]
) -> np.ndarray[[int, 3], np.dtype[np.int32]]:
  """Converts raw vertex indices of a glTF primitive (`TRIANGLES`, `TRIANGLE_STRIP`, or
  `TRIANGLE_FAN`) into `(T, 3)` triangle vertex indices."""
  flat = raw.reshape(-1)
  if mode == TRIANGLES:
    n = (len(flat) // 3) * 3
    return np.ascontiguousarray(flat[:n].reshape(-1, 3), np.int32)
  if mode == TRIANGLE_STRIP:
    n = len(flat) - 2
    if n <= 0:
      return np.zeros((0, 3), np.int32)
    idx = np.arange(n)
    odd = (idx & 1) == 1
    v0 = np.where(odd, flat[idx + 1], flat[idx])
    v1 = np.where(odd, flat[idx], flat[idx + 1])
    v2 = flat[idx + 2]
    tris = np.stack([v0, v1, v2], axis=1)
    keep = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    return np.ascontiguousarray(tris[keep], np.int32)
  if mode == TRIANGLE_FAN:
    n = len(flat) - 2
    if n <= 0:
      return np.zeros((0, 3), np.int32)
    idx = np.arange(n) + 1
    v0 = np.full(n, flat[0], np.int32)
    tris = np.stack([v0, flat[idx], flat[idx + 1]], axis=1)
    keep = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    return np.ascontiguousarray(tris[keep], np.int32)
  raise ValueError(f"unsupported glTF primitive mode {mode}")


def _uv_transform(t: Object) -> UvRows:
  """`KHR_texture_transform` (top-left UV space) conjugated into Raywarp's bottom-left space."""
  ox, oy = nums(t, "offset", (0.0, 0.0))
  rot = num(t, "rotation", 0.0)
  sx, sy = nums(t, "scale", (1.0, 1.0))
  c, s = math.cos(rot), math.sin(rot)
  a = np.array([[c * sx, s * sy, ox], [-s * sx, c * sy, oy], [0.0, 0.0, 1.0]])
  f = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 1.0], [0.0, 0.0, 1.0]])
  m = f @ a @ f
  return (
    (float(m[0, 0]), float(m[0, 1]), float(m[0, 2])),
    (float(m[1, 0]), float(m[1, 1]), float(m[1, 2])),
  )


def _specular_to_metallic(
  diffuse: tuple[float, float, float], specular: tuple[float, float, float]
) -> tuple[float, tuple[float, float, float]]:
  """Khronos KHR_materials_pbrSpecularGlossiness -> metallic-roughness conversion."""
  d = np.clip(np.asarray(diffuse, np.float64), 0.0, 1.0)
  sp = np.clip(np.asarray(specular, np.float64), 0.0, 1.0)
  f0 = _DIELECTRIC_F0

  def brightness(c: np.ndarray[[3], np.dtype[np.float64]]) -> float:
    return math.sqrt(float(0.299 * c[0] ** 2 + 0.587 * c[1] ** 2 + 0.114 * c[2] ** 2))

  one_minus = float(1.0 - sp.max())
  bd, bs = brightness(d), brightness(sp)
  b = bd * one_minus / (1.0 - f0) + bs - 2.0 * f0
  c = f0 - bs
  disc = max(b * b - 4.0 * f0 * c, 0.0)
  metallic = float(np.clip((-b + math.sqrt(disc)) / (2.0 * f0), 0.0, 1.0)) if bs >= f0 else 0.0
  from_diffuse = d * (one_minus / (1.0 - f0) / max(1.0 - metallic, 1e-6))
  from_specular = (sp - f0 * (1.0 - metallic)) / max(metallic, 1e-6)
  t = metallic * metallic
  base = np.clip(from_diffuse * (1.0 - t) + from_specular * t, 0.0, 1.0)
  return metallic, (float(base[0]), float(base[1]), float(base[2]))


_SRGB_TO_LIN_U8_LUT: Final = np.where(
  (np.arange(256, dtype=np.float32) / 255.0) <= 0.04045,
  (np.arange(256, dtype=np.float32) / 255.0) / 12.92,
  (((np.arange(256, dtype=np.float32) / 255.0) + 0.055) / 1.055) ** 2.4,
).astype(np.float32)


def _specular_to_metallic_arrays[H: IntVar, W: IntVar](
  diffuse: np.ndarray[[H, W, 3], np.dtype[np.float32]],
  specular: np.ndarray[[H, W, 3], np.dtype[np.float32]],
) -> tuple[np.ndarray[[H, W], np.dtype[np.float32]], np.ndarray[[H, W, 3], np.dtype[np.float32]]]:
  """Per-texel Khronos KHR_materials_pbrSpecularGlossiness -> (metallic, base_color)."""
  d = np.clip(diffuse, np.float32(0.0), np.float32(1.0))
  sp = np.clip(specular, np.float32(0.0), np.float32(1.0))
  f0 = np.float32(_DIELECTRIC_F0)
  inv_one_minus_f0 = np.float32(1.0 / (1.0 - _DIELECTRIC_F0))
  bd = np.sqrt(np.float32(0.299) * d[..., 0] ** 2 + np.float32(0.587) * d[..., 1] ** 2 + np.float32(0.114) * d[..., 2] ** 2)
  bs = np.sqrt(np.float32(0.299) * sp[..., 0] ** 2 + np.float32(0.587) * sp[..., 1] ** 2 + np.float32(0.114) * sp[..., 2] ** 2)
  one_minus = np.float32(1.0) - sp.max(axis=-1)
  b = bd * one_minus * inv_one_minus_f0 + bs - np.float32(2.0) * f0
  c = f0 - bs
  root = (-b + np.sqrt(np.maximum(b * b - np.float32(4.0) * f0 * c, np.float32(0.0)))) / (np.float32(2.0) * f0)
  metallic = np.where(bs >= f0, np.clip(root, np.float32(0.0), np.float32(1.0)), np.float32(0.0))
  from_diffuse = d * (one_minus * inv_one_minus_f0 / np.maximum(np.float32(1.0) - metallic, np.float32(1e-6)))[..., None]
  from_specular = (sp - f0 * (np.float32(1.0) - metallic)[..., None]) / np.maximum(metallic, np.float32(1e-6))[..., None]
  t = (metallic * metallic)[..., None]
  base = np.clip(from_diffuse * (np.float32(1.0) - t) + from_specular * t, np.float32(0.0), np.float32(1.0))
  return metallic, base


def _srgb_to_linear_u8[H: IntVar, W: IntVar, C: IntVar](
  arr: np.ndarray[[H, W, C], np.dtype[np.uint8]],
) -> np.ndarray[[H, W, C], np.dtype[np.float32]]:
  """Decodes uint8 sRGB texels to linear [0, 1] float32 via 256-entry LUT."""
  return _SRGB_TO_LIN_U8_LUT[arr]


def _linear_to_srgb_u8[H: IntVar, W: IntVar, C: IntVar](
  arr: np.ndarray[[H, W, C], np.dtype[np.float32]],
) -> np.ndarray[[H, W, C], np.dtype[np.uint8]]:
  """Encodes linear [0, 1] float32 texels to uint8 sRGB."""
  x = np.clip(arr, np.float32(0.0), np.float32(1.0))
  enc = np.where(
    x <= np.float32(0.0031308),
    x * np.float32(12.92),
    np.float32(1.055) * (x ** np.float32(1.0 / 2.4)) - np.float32(0.055),
  )
  return np.clip(enc * np.float32(255.0) + np.float32(0.5), np.float32(0.0), np.float32(255.0)).astype(np.uint8)


@final
@dataclasses.dataclass
class _PrimEntry:
  """One built primitive of a glTF mesh."""

  mesh: MeshId
  material: MaterialId
  double_sided: bool


@final
class _SceneReader:
  """Reads one `Gltf` document directly into a `SceneBuilder`."""

  def __init__(self, gltf: Gltf, builder: SceneBuilder, *, max_texture_size: int | None) -> None:
    self.gltf = gltf
    self.doc = gltf.doc
    self.builder = builder
    self.report = builder.report
    self.max_texture_size = max_texture_size
    self._decoded_images: dict[int, Path | np.ndarray[[int, int, int], np.dtype[np.uint8 | np.float32]]] = {}
    self._spec_gloss_baked: dict[
      int, tuple[np.ndarray[[int, int, 4], np.dtype[np.uint8]], np.ndarray[[int, int], np.dtype[np.uint8]]]
    ] = {}
    self._materials: dict[tuple[int, bool], MaterialId] = {}
    self._meshes: dict[int, list[_PrimEntry]] = {}

  def _checked_index(self, index: int, size: int, kind: str) -> int:
    """Validates `0 <= index < size`, raising `ValueError` instead of `IndexError`."""
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < size:
      raise ValueError(f"{self.gltf.path}: {kind} index {index} out of range [0, {size})")
    return index

  def _rgba4(self, values: list[float], name: str) -> list[float]:
    """Normalizes a 3- or 4-element color factor to `[r, g, b, a]` (alpha defaults to 1.0)."""
    if len(values) == 4:
      return values
    if len(values) == 3:
      return [values[0], values[1], values[2], 1.0]
    raise ValueError(f"{self.gltf.path}: {name} needs 3 or 4 components, got {len(values)}")

  def _rgb3(self, values: list[float], name: str) -> list[float]:
    """Validates an RGB factor has at least 3 components."""
    if len(values) < 3:
      raise ValueError(f"{self.gltf.path}: {name} needs at least 3 components, got {len(values)}")
    return values[:3]

  def _spec_gloss_jobs(self) -> tuple[list[tuple[int, int | None, int | None, list[float], list[float]]], set[int]]:
    """Collects textured `KHR_materials_pbrSpecularGlossiness` jobs and their image indices."""
    jobs: list[tuple[int, int | None, int | None, list[float], list[float]]] = []
    sources: set[int] = set()
    for m_idx, m in enumerate(self.doc.materials):
      sg = obj(m.extensions or {}, "KHR_materials_pbrSpecularGlossiness")
      if not sg:
        continue
      d_idx = int(num(obj(sg, "diffuseTexture"), "index", -1)) if "diffuseTexture" in sg else -1
      s_idx = int(num(obj(sg, "specularGlossinessTexture"), "index", -1)) if "specularGlossinessTexture" in sg else -1
      if d_idx < 0 and s_idx < 0:
        continue
      d_src: int | None = None
      if d_idx >= 0:
        try:
          d_src = self.gltf.texture_source(d_idx)
        except ValueError:
          d_src = None
      s_src: int | None = None
      if s_idx >= 0:
        try:
          s_src = self.gltf.texture_source(s_idx)
        except ValueError:
          s_src = None
      if d_src is not None:
        sources.add(d_src)
      if s_src is not None:
        sources.add(s_src)
      df = self._rgba4(nums(sg, "diffuseFactor", (1.0, 1.0, 1.0, 1.0)), f"material {m_idx} diffuseFactor")
      sf = self._rgb3(nums(sg, "specularFactor", (1.0, 1.0, 1.0)), f"material {m_idx} specularFactor")
      jobs.append((m_idx, d_src, s_src, df, sf))
    return jobs, sources

  def _to_rgba_cached(self, src_idx: int) -> np.ndarray[[int, int, 4], np.dtype[np.uint8]]:
    """Converts a prefetched image source to contiguous RGBA uint8."""
    arr = self._decoded_images[src_idx]
    if isinstance(arr, Path):
      with Image.open(arr) as img:
        return np.ascontiguousarray(np.asarray(convert_pil_image(img, "RGBA"), np.uint8))
    if arr.dtype == np.uint8:
      u8 = np.ascontiguousarray(arr, np.uint8)
    else:
      u8 = np.clip(arr * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    if u8.shape[2] == 4:
      return cast("np.ndarray[[int, int, 4], np.dtype[np.uint8]]", u8)
    rgb = np.repeat(u8[..., :1], 3, axis=2) if u8.shape[2] == 1 else u8[..., :3]
    alpha = np.full((*u8.shape[:2], 1), 255, np.uint8)
    return np.ascontiguousarray(np.concatenate([rgb, alpha], axis=2), np.uint8)

  def _bake_spec_gloss_job(
    self,
    job: tuple[int, int | None, int | None, list[float], list[float]],
  ) -> tuple[int, np.ndarray[[int, int, 4], np.dtype[np.uint8]], np.ndarray[[int, int], np.dtype[np.uint8]]] | None:
    """Bakes one `KHR_materials_pbrSpecularGlossiness` material's `(base_rgba, metal_u8)`."""
    m_idx, d_src, s_src, diffuse, spec = job
    if (d_src is not None and d_src not in self._decoded_images) or (
      s_src is not None and s_src not in self._decoded_images
    ):
      return None
    d_arr = self._to_rgba_cached(d_src) if d_src is not None else None
    s_arr = self._to_rgba_cached(s_src) if s_src is not None else None
    h = max(d_arr.shape[0] if d_arr is not None else 1, s_arr.shape[0] if s_arr is not None else 1)
    w = max(d_arr.shape[1] if d_arr is not None else 1, s_arr.shape[1] if s_arr is not None else 1)
    if d_arr is not None:
      if d_arr.shape[:2] != (h, w):
        d_arr = np.asarray(Image.fromarray(d_arr).resize((w, h), Image.Resampling.BILINEAR), np.uint8)
      d_lin = _srgb_to_linear_u8(d_arr[..., :3]) * np.asarray(diffuse[:3], np.float32)
      alpha = d_arr[..., 3:4]
    else:
      d_lin = np.broadcast_to(np.asarray(diffuse[:3], np.float32), (h, w, 3)).copy()
      alpha = np.full((h, w, 1), round(np.clip(diffuse[3], 0.0, 1.0) * 255.0), np.uint8)
    if s_arr is not None:
      if s_arr.shape[:2] != (h, w):
        s_arr = np.asarray(Image.fromarray(s_arr).resize((w, h), Image.Resampling.BILINEAR), np.uint8)
      s_lin = _srgb_to_linear_u8(s_arr[..., :3]) * np.asarray(spec[:3], np.float32)
    else:
      s_lin = np.broadcast_to(np.asarray(spec[:3], np.float32), (h, w, 3)).copy()
    metallic, base = _specular_to_metallic_arrays(d_lin, s_lin)
    base_rgba = np.ascontiguousarray(np.concatenate([_linear_to_srgb_u8(base), alpha], axis=2), np.uint8)
    metal_u8 = np.ascontiguousarray(
      np.clip(metallic * np.float32(255.0) + np.float32(0.5), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
    )
    return m_idx, base_rgba, metal_u8

  def _prefetch_images_and_spec_gloss(self) -> None:
    """Prefetches eager glTF images in parallel via `Gltf.decode_images`, then bakes textured
    `pbrSpecularGlossiness` materials in parallel."""
    sg_jobs, sg_tex_sources = self._spec_gloss_jobs()
    eager: set[int] = set()
    for t_idx in range(len(self.doc.textures)):
      try:
        source = self.gltf.texture_source(t_idx)
      except ValueError:
        continue
      if source in self._decoded_images or source in eager:
        continue
      path = self.gltf.uri_path(self.doc.images[source].uri)
      if path is None:
        eager.add(source)
      elif path.exists():
        if path.suffix.lower() in _DIRECT_IMAGE_SUFFIXES and source not in sg_tex_sources:
          self._decoded_images[source] = path
        else:
          self.builder.dependencies.add(str(path))
          eager.add(source)
      else:
        continue
    if eager:
      try:
        self._decoded_images.update(self.gltf.decode_images(eager))
      except (OSError, ValueError):
        for src in sorted(eager):
          try:
            self._decoded_images[src] = self.gltf.decode_image(src)
          except (OSError, ValueError):
            pass
    if len(sg_jobs) >= 2:
      workers = min(32, os.cpu_count() or 4, len(sg_jobs))
      with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gltf-sg") as pool:
        for res in pool.map(self._bake_spec_gloss_job, sg_jobs):
          if res is not None:
            self._spec_gloss_baked[res[0]] = (res[1], res[2])

  # Images & textures -------------------------------------------------------------------------

  def _image_source(self, texture_index: int) -> Path | np.ndarray[[int, int, int], np.dtype[np.uint8 | np.float32]] | None:
    """Resolves glTF texture `texture_index`'s image to a file `Path` or decoded image array
    (returns `None` and reports `gltf.image.decode_failed` if Pillow cannot decode it)."""
    source = self._checked_index(self.gltf.texture_source(texture_index), len(self.doc.images), "image")
    if source in self._decoded_images:
      return self._decoded_images[source]
    raw_uri = self.doc.images[source].uri
    path = self.gltf.uri_path(raw_uri)
    if path is not None:
      if path.exists():
        if path.suffix.lower() in _DIRECT_IMAGE_SUFFIXES:
          self._decoded_images[source] = path
          return path
        try:
          with Image.open(path) as img:
            arr = decode_pil_array(img)
        except (OSError, ValueError):
          self.report.drop("gltf.image.decode_failed", f"texture{texture_index}")
          return None
        self._decoded_images[source] = arr
        return arr
      self.builder.dependencies.add(str(path))
      self._decoded_images[source] = path
      return path
    try:
      with Image.open(io.BytesIO(self.gltf.image_bytes(source))) as img:
        arr = decode_pil_array(img)
    except (OSError, ValueError):
      self.report.drop("gltf.image.decode_failed", f"texture{texture_index}")
      return None
    self._decoded_images[source] = arr
    return arr

  def _sampler_wrap(self, texture_index: int) -> tuple[Wrap, Wrap]:
    """`(wrapS, wrapT)` of glTF texture `texture_index`."""
    texture = self.doc.textures[self._checked_index(texture_index, len(self.doc.textures), "texture")]
    sampler = (
      self.doc.samplers[self._checked_index(texture.sampler, len(self.doc.samplers), "sampler")]
      if texture.sampler is not None
      else schema.Sampler()
    )
    ws = _WRAPS.get(sampler.wrapS if sampler.wrapS is not None else _REPEAT, Wrap.REPEAT)
    wt = _WRAPS.get(sampler.wrapT if sampler.wrapT is not None else _REPEAT, Wrap.REPEAT)
    return ws, wt

  def _uv_props(self, info: TextureInfo, *, where: str) -> tuple[int, UvRows]:
    """Extracts `(uv_set, uv_xform)` from a glTF `textureInfo` (with `KHR_texture_transform`)."""
    uv_set = info.texCoord or 0
    uv_xform: UvRows = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    transform = obj(info.extensions or {}, "KHR_texture_transform")
    if transform:
      uv_xform = _uv_transform(transform)
      if transform.get("texCoord") is not None:
        uv_set = int(num(transform, "texCoord", 0))
    if uv_set > 1:
      self.report.drop(f"gltf.uv_set{uv_set}(set 0 used)", where)
      uv_set = 0
    return uv_set, uv_xform

  def _texture_ref(
    self,
    info: TextureInfo,
    *,
    colorspace: ColorSpace,
    channel: int = CHANNEL_RGB,
    scale: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    bias: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    where: str,
  ) -> TextureRef | None:
    """Builds a `TextureRef` for glTF `textureInfo` (returns None if texture is unusable)."""
    index = _index(info.index, f"{where} textureInfo")
    src = self._image_source(index)
    if src is None:
      return None
    ws, wt = self._sampler_wrap(index)
    tex_id: TextureId = self.builder.add_texture(src, colorspace=colorspace, wrap=(ws, wt), max_size=self.max_texture_size)
    if tex_id == NO_TEXTURE:
      return None
    uv_set, uv_xform = self._uv_props(info, where=where)
    return TextureRef(tex_id, channel=channel, scale=scale, bias=bias, uv_xform=uv_xform, uv_set=uv_set)

  # Materials ---------------------------------------------------------------------------------

  def material(self, index: int | None, *, vertex_color: bool = False) -> MaterialId:
    """Canonical OpenPBR `MaterialId` for glTF material `index` keyed by `(index, vertex_color)`."""
    if index is None:
      return NO_MATERIAL
    index = self._checked_index(index, len(self.doc.materials), "material")
    key = (index, vertex_color)
    if key in self._materials:
      return self._materials[key]
    m = self.doc.materials[index]
    ext = m.extensions or {}
    name = m.name or f"mat{index}"
    alpha_mode_str = m.alphaMode or "OPAQUE"
    mat = Material(
      base_color=(1.0, 1.0, 1.0),
      base_metalness=0.0,
      specular_roughness=1.0,
      specular_ior=1.5,
      name=name,
    )
    extras = OpenPbrExtras()
    extra_textures: list[tuple[str, TextureRef]] = []
    flags = MaterialFlags(0)
    if m.doubleSided:
      flags |= MaterialFlags.TWO_SIDED
    if vertex_color:
      flags |= MaterialFlags.VERTEX_COLOR
    if "KHR_materials_unlit" in ext:
      flags |= MaterialFlags.UNLIT

    sg = obj(ext, "KHR_materials_pbrSpecularGlossiness")
    if sg:
      mat = self._read_specular_glossiness(mat, sg, alpha_mode_str, m.alphaCutoff, name, material_index=index)
    else:
      mat = self._read_metallic_roughness(mat, m, alpha_mode_str, name)

    mat, flags = self._read_maps(mat, m, flags, name)
    mat, extras, extra_textures, flags, aniso_rot = self._read_extensions(mat, extras, extra_textures, flags, ext, name)
    if extra_textures:
      extras = dataclasses.replace(extras, textures=tuple(sorted(extra_textures, key=lambda kv: kv[0])))
    raywarp_ext = dataclasses.replace(mat.ext, flags=mat.ext.flags | int(flags), anisotropy_rotation=aniso_rot)
    mat = dataclasses.replace(mat, extras=None if extras == OpenPbrExtras() else extras, ext=raywarp_ext)
    mat = openpbr.clamp_material(mat, report=self.report, where=name)
    mat_id = self.builder.add_material(mat)
    self._materials[key] = mat_id
    self.report.count("materials")
    return mat_id

  def _alpha_ext(self, mat: Material, alpha_mode_str: str, alpha_cutoff: float | None) -> Material:
    """Applies glTF `alphaMode` and `alphaCutoff` to `mat.ext`."""
    if alpha_mode_str == "MASK":
      cutoff = float(alpha_cutoff if alpha_cutoff is not None else 0.5)
      return dataclasses.replace(mat, ext=dataclasses.replace(mat.ext, alpha_mode=AlphaMode.MASK, alpha_cutoff=cutoff))
    if alpha_mode_str == "BLEND":
      return dataclasses.replace(mat, ext=dataclasses.replace(mat.ext, alpha_mode=AlphaMode.BLEND))
    return dataclasses.replace(mat, geometry_opacity=1.0)

  def _read_metallic_roughness(self, mat: Material, m: schema.Material, alpha_mode_str: str, name: str) -> Material:
    """Reads glTF metallic-roughness base color, alpha, metalness and roughness."""
    pbr = m.pbrMetallicRoughness or schema.PbrMetallicRoughness()
    factor = self._rgba4(list(pbr.baseColorFactor or [1.0, 1.0, 1.0, 1.0]), f"{name}.baseColorFactor")
    metallic = 1.0 if pbr.metallicFactor is None else float(pbr.metallicFactor)
    roughness = 1.0 if pbr.roughnessFactor is None else float(pbr.roughnessFactor)
    mat = dataclasses.replace(
      mat,
      base_color=(float(factor[0]), float(factor[1]), float(factor[2])),
      geometry_opacity=float(factor[3]) if alpha_mode_str != "OPAQUE" else 1.0,
      base_metalness=metallic,
      specular_roughness=roughness,
    )
    if pbr.baseColorTexture is not None:
      ref = self._texture_ref(pbr.baseColorTexture, colorspace=ColorSpace.SRGB_REC709, where=f"{name}.baseColor")
      if ref is not None:
        mat = mat.with_texture(Slot.BASE_COLOR, ref)
        if alpha_mode_str != "OPAQUE":
          mat = mat.with_texture(Slot.GEOMETRY_OPACITY, dataclasses.replace(ref, channel=CHANNEL_A))
    if pbr.metallicRoughnessTexture is not None:
      mr = self._texture_ref(pbr.metallicRoughnessTexture, colorspace=ColorSpace.LIN_REC709, where=f"{name}.metallicRoughness")
      if mr is not None:
        mat = mat.with_texture(Slot.BASE_METALNESS, dataclasses.replace(mr, channel=CHANNEL_B))
        mat = mat.with_texture(Slot.SPECULAR_ROUGHNESS, dataclasses.replace(mr, channel=CHANNEL_G))
    return self._alpha_ext(mat, alpha_mode_str, m.alphaCutoff)

  def _read_specular_glossiness(  # noqa: PLR0913
    self,
    mat: Material,
    sg: Object,
    alpha_mode_str: str,
    alpha_cutoff: float | None,
    name: str,
    *,
    material_index: int = -1,
  ) -> Material:
    """Converts `KHR_materials_pbrSpecularGlossiness` to canonical metallic-roughness."""
    diffuse = self._rgba4(nums(sg, "diffuseFactor", (1.0, 1.0, 1.0, 1.0)), f"{name}.diffuseFactor")
    spec = self._rgb3(nums(sg, "specularFactor", (1.0, 1.0, 1.0)), f"{name}.specularFactor")
    gloss = num(sg, "glossinessFactor", 1.0)
    diff_info = _texture_info(obj(sg, "diffuseTexture")) if "diffuseTexture" in sg else None
    sg_info = _texture_info(obj(sg, "specularGlossinessTexture")) if "specularGlossinessTexture" in sg else None
    mat = dataclasses.replace(
      mat,
      geometry_opacity=float(diffuse[3]) if alpha_mode_str != "OPAQUE" else 1.0,
      specular_roughness=1.0 - gloss,
    )
    if sg_info is not None:
      gloss_ref = self._texture_ref(
        sg_info,
        colorspace=ColorSpace.SRGB_REC709,
        channel=CHANNEL_A,
        scale=(-gloss, -gloss, -gloss, -gloss),
        bias=(1.0, 1.0, 1.0, 1.0),
        where=f"{name}.specGloss",
      )
      if gloss_ref is not None:
        mat = dataclasses.replace(mat, specular_roughness=1.0).with_texture(Slot.SPECULAR_ROUGHNESS, gloss_ref)
    if diff_info is None and sg_info is None:
      metallic, base = _specular_to_metallic((diffuse[0], diffuse[1], diffuse[2]), (spec[0], spec[1], spec[2]))
      mat = dataclasses.replace(mat, base_metalness=metallic, base_color=base, specular_ior=1.5)
      if metallic == 0.0:
        peak = max(spec)
        tint = (1.0, 1.0, 1.0) if peak <= 0.0 else (spec[0] / peak, spec[1] / peak, spec[2] / peak)
        mat = dataclasses.replace(
          mat, base_color=(diffuse[0], diffuse[1], diffuse[2]), specular_weight=peak / _DIELECTRIC_F0, specular_color=tint
        )
    else:
      mat = self._bake_spec_gloss(mat, diff_info, sg_info, diffuse, spec, alpha_mode_str, name, material_index=material_index)
    return self._alpha_ext(mat, alpha_mode_str, alpha_cutoff)

  def _load_rgba_array(self, info: TextureInfo) -> np.ndarray[[int, int, 4], np.dtype[np.uint8]]:
    """Loads a glTF texture image as an RGBA uint8 array for per-texel spec-gloss baking."""
    idx = _index(info.index, "specGloss texture")
    src = self._image_source(idx)
    if src is None:
      raise ValueError(f"texture {idx} failed to decode")
    if isinstance(src, Path):
      with Image.open(src) as img:
        return np.ascontiguousarray(np.asarray(convert_pil_image(img, "RGBA"), np.uint8))
    if src.dtype == np.uint8:
      u8 = np.ascontiguousarray(src, np.uint8)
    else:
      u8 = np.clip(src * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    if u8.shape[2] == 4:
      return cast("np.ndarray[[int, int, 4], np.dtype[np.uint8]]", u8)
    rgb = np.repeat(u8[..., :1], 3, axis=2) if u8.shape[2] == 1 else u8[..., :3]
    alpha = np.full((*u8.shape[:2], 1), 255, np.uint8)
    return np.ascontiguousarray(np.concatenate([rgb, alpha], axis=2), np.uint8)

  def _bake_spec_gloss(  # noqa: PLR0913  # specular-glossiness conversion inputs
    self,
    mat: Material,
    diff_info: schema.TextureInfo | None,
    sg_info: schema.TextureInfo | None,
    diffuse: list[float],
    spec: list[float],
    alpha_mode_str: str,
    name: str,
    *,
    material_index: int = -1,
  ) -> Material:
    """Per-texel bake of textured `KHR_materials_pbrSpecularGlossiness` -> baseColor + metalness."""
    ref_info = diff_info if diff_info is not None else sg_info
    assert ref_info is not None
    ref_index = _index(ref_info.index, f"{name}.specGloss")
    prebaked = self._spec_gloss_baked.get(material_index)
    if prebaked is not None:
      base_rgba, metal_u8 = prebaked
      has_diff = diff_info is not None
    else:
      try:
        d_arr = self._load_rgba_array(diff_info) if diff_info is not None else None
        s_arr = self._load_rgba_array(sg_info) if sg_info is not None else None
      except (OSError, ValueError):
        self.report.drop("gltf.KHR_materials_pbrSpecularGlossiness.bake_failed", name)
        return mat
      has_diff = d_arr is not None
      h = max(d_arr.shape[0] if d_arr is not None else 1, s_arr.shape[0] if s_arr is not None else 1)
      w = max(d_arr.shape[1] if d_arr is not None else 1, s_arr.shape[1] if s_arr is not None else 1)
      if d_arr is not None:
        if d_arr.shape[:2] != (h, w):
          d_arr = np.asarray(Image.fromarray(d_arr).resize((w, h), Image.Resampling.BILINEAR), np.uint8)
        d_lin = _srgb_to_linear_u8(d_arr[..., :3]) * np.asarray(diffuse[:3], np.float32)
        alpha = d_arr[..., 3:4]
      else:
        d_lin = np.broadcast_to(np.asarray(diffuse[:3], np.float32), (h, w, 3)).copy()
        alpha = np.full((h, w, 1), round(np.clip(diffuse[3], 0.0, 1.0) * 255.0), np.uint8)
      if s_arr is not None:
        if s_arr.shape[:2] != (h, w):
          s_arr = np.asarray(Image.fromarray(s_arr).resize((w, h), Image.Resampling.BILINEAR), np.uint8)
        s_lin = _srgb_to_linear_u8(s_arr[..., :3]) * np.asarray(spec[:3], np.float32)
      else:
        s_lin = np.broadcast_to(np.asarray(spec[:3], np.float32), (h, w, 3)).copy()
      metallic, base = _specular_to_metallic_arrays(d_lin, s_lin)
      base_rgba = np.ascontiguousarray(np.concatenate([_linear_to_srgb_u8(base), alpha], axis=2), np.uint8)
      metal_u8 = np.ascontiguousarray(
        np.clip(metallic * np.float32(255.0) + np.float32(0.5), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
      )
    uv_set, uv_xform = self._uv_props(ref_info, where=f"{name}.specGloss")
    wrap = self._sampler_wrap(ref_index)
    base_tex = self.builder.add_texture(base_rgba, colorspace=ColorSpace.SRGB_REC709, wrap=wrap, max_size=self.max_texture_size)
    metal_tex = self.builder.add_texture(metal_u8, colorspace=ColorSpace.LIN_REC709, wrap=wrap, max_size=self.max_texture_size)
    opacity = 1.0 if not has_diff and base_tex != NO_TEXTURE else mat.geometry_opacity
    mat = dataclasses.replace(
      mat,
      base_color=(1.0, 1.0, 1.0),
      geometry_opacity=opacity,
      base_metalness=1.0,
      specular_ior=1.5,
      specular_weight=1.0,
    )
    if base_tex != NO_TEXTURE:
      mat = mat.with_texture(
        Slot.BASE_COLOR, TextureRef(base_tex, channel=CHANNEL_RGB, uv_xform=uv_xform, uv_set=uv_set)
      )
      if alpha_mode_str != "OPAQUE":
        mat = mat.with_texture(
          Slot.GEOMETRY_OPACITY, TextureRef(base_tex, channel=CHANNEL_A, uv_xform=uv_xform, uv_set=uv_set)
        )
    if metal_tex != NO_TEXTURE:
      mat = mat.with_texture(
        Slot.BASE_METALNESS, TextureRef(metal_tex, channel=CHANNEL_R, uv_xform=uv_xform, uv_set=uv_set)
      )
    return mat

  def _read_maps(self, mat: Material, m: schema.Material, flags: MaterialFlags, name: str) -> tuple[Material, MaterialFlags]:
    """Reads normal, occlusion and emissive (with `KHR_materials_emissive_strength`) maps."""
    if m.normalTexture is not None:
      k = float(m.normalTexture.scale if m.normalTexture.scale is not None else 1.0)
      nref = self._texture_ref(
        m.normalTexture,
        colorspace=ColorSpace.LIN_REC709,
        scale=(2.0 * k, 2.0 * k, 2.0, 1.0),
        bias=(-k, -k, -1.0, 0.0),
        where=f"{name}.normal",
      )
      if nref is not None:
        mat = mat.with_texture(Slot.GEOMETRY_NORMAL, nref)
    if m.occlusionTexture is not None:
      s = float(m.occlusionTexture.strength if m.occlusionTexture.strength is not None else 1.0)
      oref = self._texture_ref(
        m.occlusionTexture,
        colorspace=ColorSpace.LIN_REC709,
        channel=CHANNEL_R,
        scale=(s, s, s, 1.0),
        bias=(1.0 - s, 1.0 - s, 1.0 - s, 0.0),
        where=f"{name}.occlusion",
      )
      if oref is not None:
        mat = mat.with_texture(Slot.OCCLUSION, oref)
    emissive = np.array(m.emissiveFactor or [0.0, 0.0, 0.0], np.float64)
    emissive *= num(obj(m.extensions or {}, "KHR_materials_emissive_strength"), "emissiveStrength", 1.0)
    if emissive.any():
      flags |= MaterialFlags.DISPLAY_EMISSION
      peak = float(np.max(emissive))
      if peak > 1.0:
        color = (float(emissive[0] / peak), float(emissive[1] / peak), float(emissive[2] / peak))
        lum = peak
      else:
        color = (float(emissive[0]), float(emissive[1]), float(emissive[2]))
        lum = 1.0
      mat = dataclasses.replace(mat, emission_color=color, emission_luminance=lum)
      if m.emissiveTexture is not None:
        eref = self._texture_ref(m.emissiveTexture, colorspace=ColorSpace.SRGB_REC709, where=f"{name}.emissive")
        if eref is not None:
          mat = mat.with_texture(Slot.EMISSION_COLOR, eref)
    return mat, flags

  def _read_extensions(  # noqa: PLR0913  # material state and extension dict
    self,
    mat: Material,
    extras: OpenPbrExtras,
    extra_textures: list[tuple[str, TextureRef]],
    flags: MaterialFlags,
    ext: Object,
    name: str,
  ) -> tuple[Material, OpenPbrExtras, list[tuple[str, TextureRef]], MaterialFlags, float]:
    """Maps glTF KHR material extensions to canonical OpenPBR inputs and `OpenPbrExtras`."""
    aniso_rot = 0.0
    for ext_name in ext:
      if ext_name not in SUPPORTED_EXTENSIONS:
        self.report.drop(f"gltf.material.extension.unsupported:{ext_name}", name)
    if "KHR_materials_ior" in ext:
      ior = num(obj(ext, "KHR_materials_ior"), "ior", 1.5)
      if ior == 0.0:
        mat = dataclasses.replace(mat, specular_ior=1e6)
      else:
        mat = dataclasses.replace(mat, specular_ior=ior)

    if "KHR_materials_specular" in ext:
      mat, flags = self._read_khr_specular(mat, extra_textures, flags, obj(ext, "KHR_materials_specular"), name)

    if "KHR_materials_transmission" in ext:
      mat, flags = self._read_khr_transmission(mat, flags, obj(ext, "KHR_materials_transmission"), name)

    if "KHR_materials_volume" in ext:
      mat, extras = self._read_khr_volume(mat, extras, obj(ext, "KHR_materials_volume"), name)

    if "KHR_materials_clearcoat" in ext:
      mat, extras, flags = self._read_khr_clearcoat(
        mat, extras, extra_textures, flags, obj(ext, "KHR_materials_clearcoat"), name
      )

    if "KHR_materials_sheen" in ext:
      extras = self._read_khr_sheen(extras, extra_textures, obj(ext, "KHR_materials_sheen"), name)

    if "KHR_materials_anisotropy" in ext:
      extras, aniso_rot = self._read_khr_anisotropy(extras, extra_textures, obj(ext, "KHR_materials_anisotropy"), name)

    if "KHR_materials_iridescence" in ext:
      extras = self._read_khr_iridescence(extras, extra_textures, obj(ext, "KHR_materials_iridescence"), name)

    return mat, extras, extra_textures, flags, aniso_rot

  def _read_khr_specular(
    self,
    mat: Material,
    extra_textures: list[tuple[str, TextureRef]],
    flags: MaterialFlags,
    spec: Object,
    name: str,
  ) -> tuple[Material, MaterialFlags]:
    """`KHR_materials_specular` -> `specular_weight`, `specular_color` and their textures."""
    weight = num(spec, "specularFactor", 1.0)
    color = nums(spec, "specularColorFactor", (1.0, 1.0, 1.0))
    mat = dataclasses.replace(mat, specular_weight=weight, specular_color=(color[0], color[1], color[2]))
    flags |= MaterialFlags.DIELECTRIC_SPECULAR_LEVEL
    if "specularTexture" in spec:
      ref = self._texture_ref(
        _texture_info(obj(spec, "specularTexture")),
        colorspace=ColorSpace.LIN_REC709,
        channel=CHANNEL_A,
        where=f"{name}.specular",
      )
      if ref is not None:
        mat = mat.with_texture(Slot.SPECULAR_WEIGHT, ref)
    if "specularColorTexture" in spec:
      ref = self._texture_ref(
        _texture_info(obj(spec, "specularColorTexture")),
        colorspace=ColorSpace.SRGB_REC709,
        where=f"{name}.specularColor",
      )
      if ref is not None:
        extra_textures.append(("specular_color", ref))
    return mat, flags

  def _read_khr_transmission(
    self, mat: Material, flags: MaterialFlags, trans: Object, name: str
  ) -> tuple[Material, MaterialFlags]:
    """`KHR_materials_transmission` -> OpenPBR transmission (thin-walled unless volume adds it)."""
    factor = num(trans, "transmissionFactor", 0.0)
    has_tex = "transmissionTexture" in trans
    if factor > 0.0 or has_tex:
      mat = dataclasses.replace(mat, transmission_weight=factor, geometry_thin_walled=True)
      flags |= MaterialFlags.TRANSMISSION_TINT
      if has_tex:
        ref = self._texture_ref(
          _texture_info(obj(trans, "transmissionTexture")),
          colorspace=ColorSpace.LIN_REC709,
          channel=CHANNEL_R,
          where=f"{name}.transmission",
        )
        if ref is not None:
          mat = mat.with_texture(Slot.TRANSMISSION_WEIGHT, ref)
    return mat, flags

  def _read_khr_volume(
    self, mat: Material, extras: OpenPbrExtras, vol: Object, name: str
  ) -> tuple[Material, OpenPbrExtras]:
    """`KHR_materials_volume` -> solid refractive volume + Beer-Lambert absorption depth & color."""
    thickness = num(vol, "thicknessFactor", 0.0)
    if "thicknessTexture" in vol:
      self.report.drop("gltf.KHR_materials_volume.thicknessTexture", name)
    if thickness > 0.0:
      mat = dataclasses.replace(mat, geometry_thin_walled=False)
      dist = num(vol, "attenuationDistance", math.inf)
      color = nums(vol, "attenuationColor", (1.0, 1.0, 1.0))
      if math.isfinite(dist) and dist > 0.0:
        mat = dataclasses.replace(mat, transmission_color=(color[0], color[1], color[2]))
        extras = dataclasses.replace(extras, transmission_depth=dist)
    return mat, extras

  def _read_khr_clearcoat(  # noqa: PLR0913  # material state and extension dict
    self,
    mat: Material,
    extras: OpenPbrExtras,
    extra_textures: list[tuple[str, TextureRef]],
    flags: MaterialFlags,
    cc: Object,
    name: str,
  ) -> tuple[Material, OpenPbrExtras, MaterialFlags]:
    """`KHR_materials_clearcoat` -> OpenPBR coat + clearcoat factor, roughness and normal maps."""
    weight = num(cc, "clearcoatFactor", 0.0)
    rough = num(cc, "clearcoatRoughnessFactor", 0.0)
    has_tex = "clearcoatTexture" in cc
    mat = dataclasses.replace(mat, coat_weight=weight, coat_roughness=rough, coat_ior=1.5)
    if weight > 0.0 or has_tex:
      flags |= MaterialFlags.COAT_GLTF
      extras = dataclasses.replace(extras, coat_darkening=0.0)
    if has_tex:
      ref = self._texture_ref(
        _texture_info(obj(cc, "clearcoatTexture")),
        colorspace=ColorSpace.LIN_REC709,
        channel=CHANNEL_R,
        where=f"{name}.clearcoat",
      )
      if ref is not None:
        extra_textures.append(("coat_weight", ref))
    if "clearcoatRoughnessTexture" in cc:
      ref = self._texture_ref(
        _texture_info(obj(cc, "clearcoatRoughnessTexture")),
        colorspace=ColorSpace.LIN_REC709,
        channel=CHANNEL_G,
        where=f"{name}.clearcoatRoughness",
      )
      if ref is not None:
        extra_textures.append(("coat_roughness", ref))
    if "clearcoatNormalTexture" in cc:
      cn_obj = obj(cc, "clearcoatNormalTexture")
      k = num(cn_obj, "scale", 1.0)
      ref = self._texture_ref(
        _texture_info(cn_obj),
        colorspace=ColorSpace.LIN_REC709,
        scale=(2.0 * k, 2.0 * k, 2.0, 1.0),
        bias=(-k, -k, -1.0, 0.0),
        where=f"{name}.clearcoatNormal",
      )
      if ref is not None:
        extra_textures.append(("geometry_coat_normal", ref))
    return mat, extras, flags

  def _read_khr_sheen(
    self, extras: OpenPbrExtras, extra_textures: list[tuple[str, TextureRef]], sheen: Object, name: str
  ) -> OpenPbrExtras:
    """`KHR_materials_sheen` -> OpenPBR fuzz (`fuzz_weight`, `fuzz_color`, `fuzz_roughness`)."""
    color = nums(sheen, "sheenColorFactor", (0.0, 0.0, 0.0))
    rough = num(sheen, "sheenRoughnessFactor", 0.0)
    fuzz_rough = rough * rough
    has_color_tex = "sheenColorTexture" in sheen
    peak = max(color)
    if has_color_tex:
      extras = dataclasses.replace(
        extras, fuzz_weight=1.0, fuzz_color=(color[0], color[1], color[2]), fuzz_roughness=fuzz_rough
      )
      ref = self._texture_ref(
        _texture_info(obj(sheen, "sheenColorTexture")),
        colorspace=ColorSpace.SRGB_REC709,
        where=f"{name}.sheenColor",
      )
      if ref is not None:
        extra_textures.append(("fuzz_color", ref))
    elif peak > 0.0:
      extras = dataclasses.replace(
        extras,
        fuzz_weight=min(peak, 1.0),
        fuzz_color=(color[0] / peak, color[1] / peak, color[2] / peak),
        fuzz_roughness=fuzz_rough,
      )
    if "sheenRoughnessTexture" in sheen:
      sr_info = _texture_info(obj(sheen, "sheenRoughnessTexture"))
      sr_idx = _index(sr_info.index, f"{name}.sheenRoughness textureInfo")
      try:
        rgba = self._load_rgba_array(sr_info)
      except (OSError, ValueError):
        self.report.drop("gltf.KHR_materials_sheen.sheenRoughnessTexture", name)
        rgba = None
      if rgba is not None:
        # glTF stores perceptual sheenRoughness in alpha; square to Charlie roughness alpha.
        a_f = rgba[..., 3].astype(np.float32) * np.float32(1.0 / 255.0)
        sq_u8 = np.ascontiguousarray(
          np.clip((a_f * a_f) * np.float32(255.0) + np.float32(0.5), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
        )
        ws, wt = self._sampler_wrap(sr_idx)
        tex_id = self.builder.add_texture(
          sq_u8, colorspace=ColorSpace.LIN_REC709, wrap=(ws, wt), max_size=self.max_texture_size
        )
        if tex_id != NO_TEXTURE:
          uv_set, uv_xform = self._uv_props(sr_info, where=f"{name}.sheenRoughness")
          extra_textures.append(("fuzz_roughness", TextureRef(tex_id, channel=CHANNEL_R, uv_xform=uv_xform, uv_set=uv_set)))
    return extras

  def _read_khr_anisotropy(
    self, extras: OpenPbrExtras, extra_textures: list[tuple[str, TextureRef]], aniso: Object, name: str
  ) -> tuple[OpenPbrExtras, float]:
    """`KHR_materials_anisotropy` -> OpenPBR anisotropy and `ext.anisotropy_rotation`."""
    strength = num(aniso, "anisotropyStrength", 0.0)
    rotation = num(aniso, "anisotropyRotation", 0.0)
    extras = dataclasses.replace(extras, specular_roughness_anisotropy=strength)
    if "anisotropyTexture" in aniso:
      self.report.approx("gltf.KHR_materials_anisotropy.direction_map", name)
      ref = self._texture_ref(
        _texture_info(obj(aniso, "anisotropyTexture")),
        colorspace=ColorSpace.LIN_REC709,
        channel=CHANNEL_B,
        where=f"{name}.anisotropy",
      )
      if ref is not None:
        extra_textures.append(("specular_roughness_anisotropy", ref))
    return extras, rotation

  def _read_khr_iridescence(
    self, extras: OpenPbrExtras, extra_textures: list[tuple[str, TextureRef]], irid: Object, name: str
  ) -> OpenPbrExtras:
    """`KHR_materials_iridescence` -> OpenPBR thin-film (`thin_film_weight`, `thin_film_ior`,
    `thin_film_thickness` in micrometres)."""
    factor = max(0.0, min(1.0, num(irid, "iridescenceFactor", 0.0)))
    ior = max(1.0, num(irid, "iridescenceIor", 1.3))
    tmin_nm = max(0.0, num(irid, "iridescenceThicknessMinimum", 100.0))
    tmax_nm = max(tmin_nm, num(irid, "iridescenceThicknessMaximum", 400.0))
    has_thick_tex = "iridescenceThicknessTexture" in irid
    thickness_um = 1.0 if has_thick_tex else (tmax_nm * 1.0e-3)
    extras = dataclasses.replace(
      extras,
      thin_film_weight=factor,
      thin_film_ior=ior,
      thin_film_thickness=thickness_um,
    )
    if "iridescenceTexture" in irid:
      ref = self._texture_ref(
        _texture_info(obj(irid, "iridescenceTexture")),
        colorspace=ColorSpace.LIN_REC709,
        channel=CHANNEL_R,
        where=f"{name}.iridescence",
      )
      if ref is not None:
        extra_textures.append(("thin_film_weight", ref))
    if has_thick_tex:
      s = (tmax_nm - tmin_nm) * 1.0e-3
      b = tmin_nm * 1.0e-3
      ref = self._texture_ref(
        _texture_info(obj(irid, "iridescenceThicknessTexture")),
        colorspace=ColorSpace.LIN_REC709,
        channel=CHANNEL_G,
        scale=(s, s, s, 1.0),
        bias=(b, b, b, 0.0),
        where=f"{name}.iridescenceThickness",
      )
      if ref is not None:
        extra_textures.append(("thin_film_thickness", ref))
    return extras

  # Meshes, lights, cameras & nodes -----------------------------------------------------------

  def _read_prim_attributes(
    self,
    attr: schema.Attributes,
    n_pos: int,
    tris: np.ndarray[[int, int], np.dtype[np.int32]],
    where: str,
  ) -> MeshAttributes:
    """Reads and validates per-vertex primitive attributes (`NORMAL`, `TEXCOORD_0/1`, `COLOR_0`)."""
    attrs: MeshAttributes = {}
    if attr.NORMAL is not None:
      normals = self.gltf.accessor(attr.NORMAL).astype(np.float32)
      if len(normals) != n_pos:
        raise ValueError(f"{self.gltf.path}: {where} NORMAL count ({len(normals)}) != POSITION count ({n_pos})")
      if self.doc.accessors[attr.NORMAL].componentType != 5126:
        norms = np.linalg.norm(normals, axis=-1, keepdims=True)
        normals = np.where(norms > 1.0e-8, normals / np.maximum(norms, 1.0e-8), normals).astype(np.float32)
      attrs["normals"] = normals
      attrs["normal_idx"] = tris
    if attr.TEXCOORD_0 is not None:
      uv0 = self.gltf.accessor(attr.TEXCOORD_0).astype(np.float32).copy()
      if len(uv0) != n_pos:
        raise ValueError(f"{self.gltf.path}: {where} TEXCOORD_0 count ({len(uv0)}) != POSITION count ({n_pos})")
      uv0[:, 1] = 1.0 - uv0[:, 1]
      attrs["uvs"] = uv0
      attrs["uv_idx"] = tris
    if attr.TEXCOORD_1 is not None:
      uv1 = self.gltf.accessor(attr.TEXCOORD_1).astype(np.float32).copy()
      if len(uv1) != n_pos:
        raise ValueError(f"{self.gltf.path}: {where} TEXCOORD_1 count ({len(uv1)}) != POSITION count ({n_pos})")
      uv1[:, 1] = 1.0 - uv1[:, 1]
      attrs["uvs1"] = uv1
      attrs["uv1_idx"] = tris
    if attr.TANGENT is not None:
      tangents = self.gltf.accessor(attr.TANGENT).astype(np.float32)
      if len(tangents) != n_pos:
        raise ValueError(f"{self.gltf.path}: {where} TANGENT count ({len(tangents)}) != POSITION count ({n_pos})")
      # Validate MikkTSpace tangent frame & handedness (renderer derives tangent frame from UVs).
      if tangents.ndim != 2 or tangents.shape[1] != 4 or not np.all(np.isfinite(tangents)):
        self.report.drop("gltf.mesh.tangent.invalid", where)
      else:
        self.report.approx("gltf.mesh.tangent", where)
    if attr.COLOR_0 is not None:
      c = self.gltf.accessor(attr.COLOR_0).astype(np.float32)
      if len(c) != n_pos:
        raise ValueError(f"{self.gltf.path}: {where} COLOR_0 count ({len(c)}) != POSITION count ({n_pos})")
      if c.shape[1] == 3:
        c = np.concatenate([c, np.ones((len(c), 1), np.float32)], axis=1)
      attrs["colors"] = np.ascontiguousarray(c[:, :4], np.float32)
      attrs["color_idx"] = tris
    return finite_attributes(attrs, self.report, where, source="gltf.mesh")

  def _build_mesh(self, mesh_index: int) -> list[_PrimEntry]:
    """Builds all triangle primitives of glTF mesh `mesh_index` once (cached across instances)."""
    mesh_index = self._checked_index(mesh_index, len(self.doc.meshes), "mesh")
    if mesh_index in self._meshes:
      return self._meshes[mesh_index]
    entries: list[_PrimEntry] = []
    mesh_obj = self.doc.meshes[mesh_index]
    for p, prim in enumerate(mesh_obj.primitives):
      where = f"mesh{mesh_index}/prim{p}"
      if prim.targets:
        self.report.drop("gltf.primitive.morph_targets", where)
      mode = TRIANGLES if prim.mode is None else prim.mode
      if mode not in _SUPPORTED_MODES:
        self.report.drop(f"gltf.primitive.mode:{mode}", where)
        continue
      if "KHR_draco_mesh_compression" in (prim.extensions or {}):
        raise ValueError(
          f"{self.gltf.path}: mesh {mesh_index} primitive {p} uses unsupported extension: "
          f"{format_extension_hint('KHR_draco_mesh_compression')}"
        )
      attr = prim.attributes
      pos = self.gltf.accessor(_index(attr.POSITION, "a primitive's POSITION")).astype(np.float32)
      if not np.all(np.isfinite(pos)):
        self.report.drop("gltf.mesh.points.non_finite", where)
        continue
      if prim.indices is not None:
        raw_idx = self.gltf.accessor(prim.indices).reshape(-1)
        if raw_idx.dtype == np.uint32 and raw_idx.size and int(raw_idx.max()) >= (1 << 31):
          raise ValueError(f"{self.gltf.path}: {where} has uint32 vertex index >= 2^31 ({int(raw_idx.max())})")
        raw = raw_idx.astype(np.int32)
        if raw.size and (int(raw.min()) < 0 or int(raw.max()) >= len(pos)):
          raise ValueError(
            f"{self.gltf.path}: {where} has vertex index out of range [0, {len(pos)}) "
            f"(min={int(raw.min())}, max={int(raw.max())})"
          )
      else:
        raw = np.arange(len(pos)).astype(np.int32)
      tris = triangulate_indices(mode, raw)
      if not len(tris):
        continue
      attrs = self._read_prim_attributes(attr, len(pos), tris, where)
      colored = attrs.get("colors") is not None
      mesh_id = self.builder.add_mesh(pos, tris, **attrs)
      mat_id = self.material(prim.material, vertex_color=colored)
      double_sided = bool(self.doc.materials[prim.material].doubleSided) if prim.material is not None else False
      entries.append(_PrimEntry(mesh=mesh_id, material=mat_id, double_sided=double_sided))
    self._meshes[mesh_index] = entries
    return entries

  def _add_light(self, index: int, world: Matrix4, path: str) -> None:
    """Adds a `KHR_lights_punctual` light at `world` (Z-up, metres)."""
    lights = obj(self.doc.extensions or {}, "KHR_lights_punctual").get("lights")
    if not isinstance(lights, list) or not 0 <= index < len(lights) or not isinstance(lights[index], Mapping):
      raise ValueError(f"glTF: KHR_lights_punctual has no light {index}")
    spec = cast("Object", lights[index])
    kind = spec.get("type")
    intensity = num(spec, "intensity", 1.0)
    rgb = nums(spec, "color", (1.0, 1.0, 1.0))
    color = (rgb[0], rgb[1], rgb[2])
    xform, scales = orthonormalize(world)
    if float(np.linalg.det(xform[:, :3])) < 0.0:
      xform[:, 0] *= -1.0
    scale = float(np.cbrt(np.prod(scales))) or 1.0
    light_range = num(spec, "range", 0.0)
    ext = LightExt(range=light_range * scale if light_range > 0.0 else None)
    if kind == "directional":
      self.builder.add_light(
        Light(kind=LightKind.DISTANT, intensity=intensity, color=color, angle=0.53, xform=xform, path=path)
      )
    elif kind == "spot":
      spot = obj(spec, "spot")
      outer = num(spot, "outerConeAngle", math.pi / 4)
      inner = num(spot, "innerConeAngle", 0.0)
      softness = 1.0 - inner / outer if outer > 0.0 else 0.0
      shaping = Shaping(cone_angle=math.degrees(outer), cone_softness=min(max(softness, 0.0), 1.0))
      self.builder.add_light(
        Light(
          kind=LightKind.SPHERE,
          intensity=intensity,
          color=color,
          radius=0.0,
          treat_as_point=True,
          shaping=shaping,
          xform=xform,
          path=path,
          ext=ext,
        )
      )
    else:
      self.builder.add_light(
        Light(
          kind=LightKind.SPHERE,
          intensity=intensity,
          color=color,
          radius=0.0,
          treat_as_point=True,
          xform=xform,
          path=path,
          ext=ext,
        )
      )
    self.report.count("lights")

  def _add_camera(self, index: int, world: Matrix4, path: str) -> None:
    """Adds a perspective or orthographic glTF camera at `world` (Z-up, metres)."""
    spec = self.doc.cameras[self._checked_index(index, len(self.doc.cameras), "camera")]
    xform, scales = orthonormalize(world)
    if float(np.linalg.det(xform[:, :3])) < 0.0:
      self.report.approx("Camera.xform.mirrored(image not mirrored)", path)
      xform[:, 0] *= -1.0
    scale = float(np.cbrt(np.prod(scales))) or 1.0
    if spec.type == "perspective" and spec.perspective is not None:
      p = spec.perspective
      aspect = float(p.aspectRatio or _ASPECT)
      yfov = float(p.yfov)
      if not math.isfinite(yfov) or not 0.0 < yfov < math.pi:
        self.report.drop("camera.invalid", f"{path}: perspective yfov must be in (0, pi), got {yfov}")
        return
      focal = 0.5 * _APERTURE_MM / math.tan(0.5 * yfov)
      near = float(p.znear if p.znear is not None else _NEAR_M) * scale
      far = float(p.zfar) * scale if p.zfar is not None and math.isfinite(p.zfar) and p.zfar > 0.0 else 0.0
      cam = Camera(
        xform=xform.astype(np.float32),
        projection=Projection.PERSPECTIVE,
        focal_length=focal,
        horizontal_aperture=_APERTURE_MM * aspect,
        vertical_aperture=_APERTURE_MM,
        near=near,
        far=far,
      )
    elif spec.type == "orthographic" and spec.orthographic is not None:
      o = spec.orthographic
      near = float(o.znear if o.znear is not None else _NEAR_M) * scale
      far = float(o.zfar) * scale if o.zfar is not None and math.isfinite(o.zfar) and o.zfar > 0.0 else 0.0
      cam = Camera(
        xform=xform.astype(np.float32),
        projection=Projection.ORTHOGRAPHIC,
        focal_length=50.0,
        horizontal_aperture=2.0 * float(o.xmag) * scale,
        vertical_aperture=2.0 * float(o.ymag) * scale,
        near=near,
        far=far,
      )
    else:
      self.report.drop(f"gltf.camera.type:{spec.type}", path)
      return
    try:
      self.builder.add_camera(path, cam)
    except ValueError as e:
      self.report.drop("camera.invalid", f"{path}: {e}")
      return
    self.report.count("cameras")

  def _visit_node(self, index: int, parent: Matrix4, prefix: str, visiting: set[int]) -> None:
    """Visits node `index` and its subtree, emitting mesh instances, lights and cameras."""
    index = self._checked_index(index, len(self.doc.nodes), "node")
    if index in visiting:
      raise ValueError(f"{self.gltf.path}: cyclic node graph at node {index}")
    visiting.add(index)
    try:
      node = self.doc.nodes[index]
      world = parent @ self.gltf.node_matrix(node)
      clean = "".join(c if c.isalnum() or c == "_" else "_" for c in (node.name or ""))[:48]
      path = f"{prefix}/node{index}" + (f"_{clean}" if clean else "")
      if node.skin is not None:
        self.report.drop("gltf.node.skin", path)
      if node.mesh is not None:
        for p, entry in enumerate(self._build_mesh(node.mesh)):
          flags = InstanceFlags.DEFAULT | (InstanceFlags.DOUBLE_SIDED if entry.double_sided else InstanceFlags(0))
          self.builder.add_instance(
            InstanceKind.MESH,
            mesh=entry.mesh,
            material=entry.material,
            xform=world[:3].astype(np.float32),
            flags=int(flags),
            path=f"{path}/mesh/prim{p}",
          )
      for ext_name in node.extensions or {}:
        if ext_name not in SUPPORTED_EXTENSIONS:
          self.report.drop(f"gltf.node.extension.unsupported:{ext_name}", path)
      light = obj(node.extensions or {}, "KHR_lights_punctual")
      if light:
        self._add_light(int(num(light, "light", -1)), world, f"{path}/light")
      if node.camera is not None:
        self._add_camera(node.camera, world, f"{path}/camera")
      for child in node.children or []:
        self._visit_node(child, world, path, visiting)
    finally:
      visiting.discard(index)

  def run(self) -> SceneBuilder:
    """Reads the default scene (or first scene) of `self.gltf` into `self.builder`."""
    for ext_name in self.doc.extensionsUsed or []:
      if ext_name not in SUPPORTED_EXTENSIONS:
        self.report.drop(f"gltf.extension.unsupported:{ext_name}", str(self.gltf.path))
    if not self.doc.scenes:
      return self.builder
    self._prefetch_images_and_spec_gloss()
    scene_index = self._checked_index(self.doc.scene if self.doc.scene is not None else 0, len(self.doc.scenes), "scene")
    scene = self.doc.scenes[scene_index]
    for index in scene.nodes or []:
      self._visit_node(index, _Y_TO_Z, "/World", set())
    for file in self.gltf.files():
      self.builder.dependencies.add(str(file))
    self.builder.meta.update(
      source=str(self.gltf.path),
      adapter="gltf",
      meters_per_unit=1.0,
      up_axis="Y",
    )
    self.report.source = str(self.gltf.path)
    self.report.count("instances", self.builder.ninstance)
    self.report.count("meshes", self.builder.nmesh)
    return self.builder


def read(
  source: str | os.PathLike[str],
  builder: SceneBuilder | None = None,
  *,
  options: SceneOptions = DEFAULT_SCENE_OPTIONS,
) -> SceneBuilder:
  """Reads glTF 2.0 file `source` directly into `builder` (new by default) with full OpenPBR
  fidelity."""
  gltf = Gltf(Path(source))
  target = SceneBuilder() if builder is None else builder
  return _SceneReader(gltf, target, max_texture_size=options.max_texture_size).run()
