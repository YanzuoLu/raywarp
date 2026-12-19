"""A glTF 2.0 document (.gltf / .glb) and its binary data: accessors as arrays, images, node
transforms, and the files it references (`Gltf`)."""

from __future__ import annotations

import base64
import concurrent.futures
import io
import os
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, final

import numpy as np
from PIL import Image

from raywarp.formats.gltf import schema
from raywarp.scene.model.types import itemsize
from raywarp.scene.model.xform import quat_to_matrix

if TYPE_CHECKING:
  from collections.abc import Iterable

type Matrix4 = np.ndarray[[4, 4], np.dtype[np.float64]]
type Accessor = np.ndarray[tuple[int, ...], np.dtype[np.number]]

# glTF accessor component types and element sizes (glTF 2.0 §3.6.2).
_COMPONENT_DTYPE: Final = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
# The integer component types' largest value (`normalized` accessors; glTF 2.0 3.6.2.3).
_COMPONENT_MAX: Final = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0, 5125: 4294967295.0}
_SPARSE_INDEX_DTYPE: Final = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32}
_TYPE_SIZE: Final = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
# Pillow grey modes wider than 8 bits -> scale to [0, 1] (avoids .convert("RGB") clamping >255).
_WIDE_GREY_SCALE: Final = {
  "I;16": 1.0 / 65535.0,
  "I;16B": 1.0 / 65535.0,
  "I;16L": 1.0 / 65535.0,
  "I;16S": 1.0 / 65535.0,
  "I;16N": 1.0 / 65535.0,
  "I": 1.0 / 65535.0,
  "F": 1.0,
}
# Primitive mode TRIANGLES (glTF 2.0 §3.7.2.1): the only one rendered.
TRIANGLES: Final = 4
# glTF extensions supported by the Raywarp converter.
SUPPORTED_EXTENSIONS: Final[frozenset[str]] = frozenset({
  "EXT_texture_webp",
  "KHR_lights_punctual",
  "KHR_materials_anisotropy",
  "KHR_materials_clearcoat",
  "KHR_materials_emissive_strength",
  "KHR_materials_ior",
  "KHR_materials_iridescence",
  "KHR_materials_pbrSpecularGlossiness",
  "KHR_materials_sheen",
  "KHR_materials_specular",
  "KHR_materials_transmission",
  "KHR_materials_unlit",
  "KHR_materials_volume",
  "KHR_mesh_quantization",
  "KHR_texture_transform",
  "MSFT_texture_dds",
})
# Actionable hints for common unsupported glTF extensions.
_EXTENSION_HINTS: Final[dict[str, str]] = {
  "KHR_draco_mesh_compression": "decompress meshes to standard glTF buffers before loading (e.g. gltf-transform copy)",
  "KHR_texture_basisu": "transcode KTX2/BasisU textures to PNG/JPEG before loading (e.g. gltf-transform png)",
}


def format_extension_hint(name: str) -> str:
  """An unsupported extension name paired with its actionable hint when known."""
  hint = _EXTENSION_HINTS.get(name)
  return f"{name} ({hint})" if hint else name


def _decode_data_uri(uri: str, where: str) -> bytes:
  """Decodes an RFC 2397 `data:` URI (any MIME type, base64 or percent-encoded)."""
  if not uri.startswith("data:") or "," not in uri:
    raise ValueError(f"{where}: malformed data URI")
  header, payload = uri[5:].split(",", 1)
  if ";base64" in header.lower():
    try:
      return base64.b64decode(payload, validate=False)
    except ValueError as e:
      raise ValueError(f"{where}: invalid base64 in data URI: {e}") from None
  return urllib.parse.unquote_to_bytes(payload)


def decode_pil_array(img: Image.Image) -> np.ndarray[[int, int, int], np.dtype[np.uint8 | np.float32]]:
  """Decodes a Pillow image to a contiguous `(H, W, C)` array without clamping wide greyscale
  modes to 255 (wide-grey returns `(H, W, 1)` float32 in `[0, 1]`; others return uint8 RGB/RGBA)."""
  scale = _WIDE_GREY_SCALE.get(img.mode)
  if scale is not None:
    if scale == 1.0:
      grey = np.asarray(img, np.float32)
    else:
      grey = np.clip(np.asarray(img, np.float64) * scale, 0.0, 1.0).astype(np.float32)
    return np.ascontiguousarray(grey[..., None], np.float32)
  mode = "RGBA" if img.mode in ("RGBA", "RGBa", "LA", "La", "PA") or "transparency" in img.info else "RGB"
  converted = img if img.mode == mode else img.convert(mode)
  return np.ascontiguousarray(np.asarray(converted, np.uint8))


def convert_pil_image(img: Image.Image, mode: str) -> Image.Image:
  """Converts a Pillow image to 8-bit `mode` (`"RGB"` / `"RGBA"` / `"L"`), properly rescaling
  16-bit/wide greyscale modes instead of Pillow's `.convert()` clamping values > 255 to 255."""
  scale = _WIDE_GREY_SCALE.get(img.mode)
  if scale is not None:
    arr = np.asarray(img, np.float64) * scale
    u8 = np.clip(arr * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    grey = Image.fromarray(u8, mode="L")
    return grey if mode == "L" else grey.convert(mode)
  return img.convert(mode)


def texture_extension_error(path: Path, texture_index: int, texture: schema.Texture) -> str | None:
  """An actionable error message when a sourceless texture relies on an unsupported extension."""
  ext = texture.extensions or {}
  unsupported = [name for name in ext if name not in SUPPORTED_EXTENSIONS]
  if not unsupported:
    return None
  details = ", ".join(format_extension_hint(name) for name in unsupported)
  return f"{path}: texture {texture_index} uses unsupported extension(s): {details}"


@final
class Gltf:
  """A loaded glTF document and its buffers.

  Attributes:
    path: the .gltf / .glb file.
    doc: the parsed glTF 2.0 document (`schema.GltfDocument`).
  """

  def __init__(self, path: Path) -> None:
    """Loads the document and validates `extensionsRequired` (buffers are read on first use).

    Raises:
      ValueError: for a binary glTF without a JSON chunk or an unsupported required extension.
    """
    self.path = path
    self.doc = schema.load_gltf_document(path)
    self._buffers: dict[int, bytes] = {}
    self._check_extensions()

  def _check_extensions(self) -> None:
    """Rejects assets whose `extensionsRequired` lists an unsupported extension (glTF 2.0 §3.12)."""
    missing = [ext for ext in (self.doc.extensionsRequired or []) if ext not in SUPPORTED_EXTENSIONS]
    if missing:
      details = ", ".join(format_extension_hint(ext) for ext in missing)
      raise ValueError(f"{self.path}: unsupported required glTF extension(s): {details}")

  def uri_path(self, uri: str | None) -> Path | None:
    """The file an external (not data:) URI names, strictly inside the document's directory;
    None otherwise.

    Raises:
      ValueError: if `uri` uses a scheme/host, is absolute, or escapes the asset root directory.
    """
    if not uri or uri.startswith("data:"):
      return None
    parsed = urllib.parse.urlsplit(uri)
    if parsed.scheme or parsed.netloc:
      raise ValueError(f"{self.path}: external URI {uri!r} with a scheme or host is not allowed")
    decoded = urllib.parse.unquote(parsed.path)
    if "\x00" in decoded:
      raise ValueError(f"{self.path}: external URI {uri!r} contains a null byte")
    rel = Path(decoded)
    root = self.path.parent.resolve()
    if rel.is_absolute():
      raise ValueError(f"{self.path}: external URI {uri!r} escapes asset root {root}")
    target = (root / rel).resolve()
    if not target.is_relative_to(root):
      raise ValueError(f"{self.path}: external URI {uri!r} escapes asset root {root}")
    return target

  def files(self) -> list[Path]:
    """The document and every external file it references (buffers, images), existing or not."""
    uris = [b.uri for b in self.doc.buffers] + [i.uri for i in self.doc.images]
    return [self.path, *(p for p in (self.uri_path(u) for u in uris) if p is not None)]

  def _buffer(self, index: int) -> bytes:
    """Buffer `index`'s bytes (GLB chunk, data URI or file)."""
    if index not in self._buffers:
      buf = self.doc.buffers[index]
      if buf.uri is None:
        blob = self.doc.binary_blob()
        if blob is None:
          raise ValueError(f"{self.path}: buffer {index} has no URI and the file no binary chunk")
        self._buffers[index] = blob
      elif buf.uri.startswith("data:"):
        self._buffers[index] = _decode_data_uri(buf.uri, f"{self.path}: buffer {index}")
      else:
        external = self.uri_path(buf.uri)
        if external is None:
          raise ValueError(f"{self.path}: buffer {index} has an empty URI")
        self._buffers[index] = external.read_bytes()
    return self._buffers[index]

  def view_bytes(self, view_index: int) -> bytes:
    """The bytes of buffer view `view_index`."""
    view = self.doc.bufferViews[view_index]
    data = self._buffer(view.buffer)
    offset = view.byteOffset or 0
    length = view.byteLength
    if offset < 0 or length is None or length < 0 or offset + length > len(data):
      raise ValueError(
        f"{self.path}: bufferView {view_index} range [{offset}, {offset + (length or 0)})"
        f" out of bounds for buffer {view.buffer} ({len(data)} B)"
      )
    return data[offset : offset + length]

  def accessor(self, index: int) -> Accessor:
    """Accessor `index` as (count,) or (count, n) values (normalised integers as floats: unsigned
    in [0, 1], signed in [-1, 1], glTF 2.0 §3.11), including sparse overrides (glTF 2.0 §3.6.2.3).

    Raises:
      ValueError: for an accessor whose elements or sparse overrides are out of bounds or malformed.
    """
    acc = self.doc.accessors[index]
    dtype = np.dtype(_COMPONENT_DTYPE[acc.componentType])
    ncomp = _TYPE_SIZE[acc.type]
    element = itemsize(dtype) * ncomp
    if acc.bufferView is None:
      out = np.zeros((acc.count, ncomp), dtype=dtype)
    else:
      view = self.doc.bufferViews[acc.bufferView]
      data = self.view_bytes(acc.bufferView)
      stride, offset = view.byteStride or element, acc.byteOffset or 0
      if offset < 0 or stride < 0:
        raise ValueError(f"{self.path}: accessor {index} has negative byteOffset ({offset}) or byteStride ({stride})")
      # `as_strided` does not check bounds: a malformed accessor would read past the view's bytes.
      if acc.count and offset + (acc.count - 1) * stride + element > len(data):
        raise ValueError(f"{self.path}: accessor {index} ({acc.count} x {element} B) overruns its buffer view ({len(data)} B)")
      rows = np.lib.stride_tricks.as_strided(
        np.frombuffer(data, dtype=np.uint8, offset=offset), shape=(acc.count, element), strides=(stride, 1)
      )
      out = np.ascontiguousarray(rows).view(dtype).reshape(acc.count, ncomp)
    if acc.sparse is not None:
      sparse = acc.sparse
      if sparse.count is None or sparse.count < 0 or sparse.count > acc.count:
        raise ValueError(f"{self.path}: accessor {index} sparse count {sparse.count} invalid for count {acc.count}")
      if sparse.count > 0:
        if sparse.indices is None or sparse.values is None:
          raise ValueError(f"{self.path}: accessor {index} sparse block missing indices or values")
        idx_ct = sparse.indices.componentType
        if idx_ct not in _SPARSE_INDEX_DTYPE:
          raise ValueError(f"{self.path}: accessor {index} sparse indices componentType {idx_ct} unsupported")
        idx_dtype = np.dtype(_SPARSE_INDEX_DTYPE[idx_ct])
        idx_data = self.view_bytes(sparse.indices.bufferView)
        idx_off = sparse.indices.byteOffset or 0
        idx_bytes = sparse.count * itemsize(idx_dtype)
        if idx_off < 0 or idx_off + idx_bytes > len(idx_data):
          raise ValueError(f"{self.path}: accessor {index} sparse indices overrun bufferView ({len(idx_data)} B)")
        sparse_idx = np.frombuffer(idx_data, dtype=idx_dtype, count=sparse.count, offset=idx_off)
        if int(sparse_idx.max()) >= acc.count:
          raise ValueError(f"{self.path}: accessor {index} sparse index {int(sparse_idx.max())} >= count {acc.count}")
        val_data = self.view_bytes(sparse.values.bufferView)
        val_off = sparse.values.byteOffset or 0
        val_bytes = sparse.count * element
        if val_off < 0 or val_off + val_bytes > len(val_data):
          raise ValueError(f"{self.path}: accessor {index} sparse values overrun bufferView ({len(val_data)} B)")
        sparse_vals = np.frombuffer(val_data, dtype=dtype, count=sparse.count * ncomp, offset=val_off).reshape(
          sparse.count, ncomp
        )
        out = out.copy()
        out[sparse_idx] = sparse_vals
    if acc.normalized:
      # Signed: max(c / max, -1) (the most negative value is -1 too).
      top = _COMPONENT_MAX.get(acc.componentType)
      if top is None:
        raise ValueError(f"{self.path}: accessor {index} normalizes {dtype} components (integers only)")
      out = np.maximum(out.astype(np.float32) / top, -1.0)
    return cast("Accessor", out if ncomp > 1 else out[:, 0])

  def image_bytes(self, source: int) -> bytes:
    """The encoded bytes of image `source` (buffer view, data URI or file)."""
    image = self.doc.images[source]
    if image.bufferView is not None:
      return self.view_bytes(image.bufferView)
    if image.uri is None:
      raise ValueError(f"{self.path}: image {source} has neither bufferView nor URI")
    if image.uri.startswith("data:"):
      return _decode_data_uri(image.uri, f"{self.path}: image {source}")
    external = self.uri_path(image.uri)
    if external is None:
      raise ValueError(f"{self.path}: image {source} has an empty URI")
    return external.read_bytes()

  def _image_available(self, source: int) -> bool:
    """Whether image index `source` is in range and has a valid bufferView, data URI, or existing
    external file on disk."""
    if not 0 <= source < len(self.doc.images):
      return False
    image = self.doc.images[source]
    if image.bufferView is not None:
      return 0 <= image.bufferView < len(self.doc.bufferViews)
    if image.uri is None:
      return False
    if image.uri.startswith("data:"):
      return True
    external = self.uri_path(image.uri)
    return external is not None and external.exists()

  def texture_source(self, texture_index: int) -> int:
    """Resolves the image index of texture `texture_index`, prioritizing `EXT_texture_webp`, then a
    valid/existing `texture.source`, and falling back to `MSFT_texture_dds` when `texture.source` is
    absent or missing on disk (e.g. Niagara Bistro DDS-only assets).

    Raises:
      ValueError: for an out-of-range texture/image index or a sourceless texture using an
        unsupported extension.
    """
    if not 0 <= texture_index < len(self.doc.textures):
      raise ValueError(f"{self.path}: texture index {texture_index} out of range ({len(self.doc.textures)} textures)")
    texture = self.doc.textures[texture_index]
    ext = texture.extensions or {}

    def _ext_source(ext_name: str) -> int | None:
      ext_obj = ext.get(ext_name)
      if isinstance(ext_obj, dict) and ext_obj.get("source") is not None:
        raw_src = ext_obj["source"]
        if isinstance(raw_src, bool) or not isinstance(raw_src, int):
          raise ValueError(f"{self.path}: texture {texture_index} {ext_name}.source must be an int, got {raw_src!r}")
        return raw_src
      return None

    source = _ext_source("EXT_texture_webp")
    if source is None:
      dds_source = _ext_source("MSFT_texture_dds")
      if texture.source is not None and (dds_source is None or self._image_available(texture.source)):
        source = texture.source
      elif dds_source is not None:
        source = dds_source
    if source is None:
      ext_error = texture_extension_error(self.path, texture_index, texture)
      if ext_error is not None:
        raise ValueError(ext_error)
      raise ValueError(f"{self.path}: texture {texture_index} without an image source")
    if not 0 <= source < len(self.doc.images):
      raise ValueError(
        f"{self.path}: texture {texture_index} image index {source} out of range ({len(self.doc.images)} images)"
      )
    return source

  def decode_image(self, source: int) -> np.ndarray[[int, int, int], np.dtype[np.uint8 | np.float32]]:
    """Decodes image `source` to a contiguous `(H, W, C)` array (`decode_pil_array`)."""
    image = self.doc.images[source]
    if image.bufferView is None and image.uri is not None and not image.uri.startswith("data:"):
      external = self.uri_path(image.uri)
      if external is None:
        raise ValueError(f"{self.path}: image {source} has an empty URI")
      with Image.open(external) as img:
        return decode_pil_array(img)
    with Image.open(io.BytesIO(self.image_bytes(source))) as img:
      return decode_pil_array(img)

  def decode_images(
    self,
    sources: Iterable[int],
    *,
    max_workers: int | None = None,
  ) -> dict[int, np.ndarray[[int, int, int], np.dtype[np.uint8 | np.float32]]]:
    """Decodes multiple glTF image indices in parallel using a thread pool (Pillow C codecs
    release the GIL, cutting multi-hundred-texture scenes like Bistro from minutes to seconds)."""
    unique = sorted(set(sources))
    if not unique:
      return {}
    # Pre-load referenced GLB/external buffers on the main thread so `_buffers` stays read-only.
    for src in unique:
      if not 0 <= src < len(self.doc.images):
        raise ValueError(f"{self.path}: image index {src} out of range ({len(self.doc.images)} images)")
      bv = self.doc.images[src].bufferView
      if bv is not None:
        if not 0 <= bv < len(self.doc.bufferViews):
          raise ValueError(f"{self.path}: image {src} bufferView {bv} out of range ({len(self.doc.bufferViews)} views)")
        buf_idx = self.doc.bufferViews[bv].buffer
        if not 0 <= buf_idx < len(self.doc.buffers):
          raise ValueError(f"{self.path}: bufferView {bv} buffer {buf_idx} out of range ({len(self.doc.buffers)} buffers)")
        self._buffer(buf_idx)
    if len(unique) == 1 or max_workers == 1:
      return {src: self.decode_image(src) for src in unique}
    workers = min(32, os.cpu_count() or 4, len(unique)) if max_workers is None else max(1, min(max_workers, len(unique)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gltf-img") as pool:
      decoded = list(pool.map(self.decode_image, unique))
    return dict(zip(unique, decoded, strict=True))

  def image(self, texture_index: int | None) -> Image.Image:
    """The decoded image of texture `texture_index`.

    Raises:
      ValueError: for a missing index or a texture without an image source.
    """
    if texture_index is None:
      raise ValueError(f"{self.path}: texture reference without an index")
    return Image.open(io.BytesIO(self.image_bytes(self.texture_source(texture_index))))

  @staticmethod
  def node_matrix(node: schema.Node) -> Matrix4:
    """The node's local (4, 4) column-vector matrix (its matrix, else T R S)."""
    if node.matrix is not None:
      return np.array(node.matrix, dtype=np.float64).reshape(4, 4).T  # glTF is column-major.
    t = np.eye(4)
    t[:3, 3] = node.translation or [0.0, 0.0, 0.0]
    r = np.eye(4)
    r[:3, :3] = quat_to_matrix(node.rotation or (0.0, 0.0, 0.0, 1.0))  # glTF's (x, y, z, w)
    s = np.diag(np.array([*(node.scale or [1.0, 1.0, 1.0]), 1.0]))
    return t @ r @ s
