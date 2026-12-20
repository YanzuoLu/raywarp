"""OpenEXR images (`scene/images/exr.py`, the OpenEXR package) against files written by an
independent writer (`rw_helpers.write_exr`) and by the package itself (PIZ), and Radiance header
checks."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from rw_helpers import bind, new_stage, preview_material, quad, write_exr

import raywarp as rw
import raywarp.formats.usd
from raywarp.scene.images import colorspace, exr, hdr
from raywarp.scene.images import decode as imaging
from raywarp.scene.model.types import PixelType

pytest.importorskip("OpenEXR")


@pytest.mark.parametrize(("compression", "half"), [(0, True), (1, False), (2, False), (3, True)])
def test_exr_decodes_linear_hdr(tmp_path, compression, half):
  rng = np.random.default_rng(0)
  px = rng.uniform(0.0, 40.0, (37, 21, 4)).astype(np.float32)  # HDR values, odd sizes
  if half:
    px = px.astype(np.float16).astype(np.float32)
  path = write_exr(tmp_path / "t.exr", px, compression=compression, half=half)
  np.testing.assert_allclose(exr.decode(str(path)), px, rtol=1e-6)
  info = imaging.probe(imaging.ImageSource(path=str(path)))
  assert (info.width, info.height, info.channels) == (21, 37, 4)
  assert info.pixel == (PixelType.F16 if half else PixelType.F32)
  # Through the builder: an emissive EXR is linear ("auto" color space) and keeps its range.
  pytest.importorskip("pxr")
  stage = new_stage(tmp_path)
  mat, shader = preview_material(stage, "/Looks/M")
  from pxr import Sdf, UsdShade

  tex = UsdShade.Shader.Define(stage, "/Looks/M/E")
  tex.CreateIdAttr("UsdUVTexture")
  tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("t.exr")
  shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
  bind(quad(stage, "/Q"), mat)
  builder = rw.formats.usd.read(stage)
  s = builder.build()
  assert colorspace.from_code(int(s.textures.colorspace[0])) == rw.scene.ColorSpace.LIN_REC709
  np.testing.assert_allclose(s.images.level(0).astype(np.float32), px, rtol=1e-3)
  assert not builder.report.dropped


def test_exr_grey_channel(tmp_path):
  y = np.linspace(0, 5, 12, dtype=np.float32).reshape(3, 4)
  path = write_exr(tmp_path / "y.exr", y, compression=3, names="Y")
  assert exr.read_header(str(path)).channels == ("Y",)
  np.testing.assert_allclose(exr.decode(str(path))[..., 0], y.astype(np.float16).astype(np.float32))


def test_exr_without_the_openexr_package_is_rejected_at_probe(tmp_path, monkeypatch):
  """Without OpenEXR: probing an EXR raises ImportError loudly naming OpenEXR and raywarp[usd]
  (never silently turns the texture into a 1x1 mid-grey fallback)."""
  path = write_exr(tmp_path / "y.exr", np.ones((2, 2), np.float32), compression=3, names="Y")
  find_spec = importlib.util.find_spec
  monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "OpenEXR" else find_spec(name, *a))
  with pytest.raises(ImportError, match=r"OpenEXR.*raywarp\[usd\]"):
    imaging.probe(imaging.ImageSource(path=str(path)))


def _openexr_piz(path, pixels: np.ndarray) -> None:
  """A PIZ-compressed RGBA half file written by the OpenEXR package."""
  import OpenEXR

  header = {"compression": OpenEXR.PIZ_COMPRESSION, "type": OpenEXR.scanlineimage}
  with OpenEXR.File(header, {"RGBA": pixels.astype(np.float16)}) as f:
    f.write(str(path))


def test_exr_piz_from_a_file_and_a_usdz_package(tmp_path):
  """PIZ (the HDRIs UF found), from a file and from inside a `.usdz` package (its bytes); the
  texels are the file's."""
  import zipfile

  px = np.random.default_rng(1).uniform(0.0, 20.0, (9, 13, 4)).astype(np.float16).astype(np.float32)
  path = tmp_path / "piz.exr"
  _openexr_piz(path, px)
  np.testing.assert_array_equal(exr.decode(str(path)), px)
  with zipfile.ZipFile(tmp_path / "p.usdz", "w", zipfile.ZIP_STORED) as z:
    z.write(path, "env/piz.exr")
  source = imaging.ImageSource(path=f"{tmp_path / 'p.usdz'}[env/piz.exr]", transfer="linear")
  info = imaging.probe(source)
  assert info.pixel == PixelType.F16
  base, error = imaging.decode_base(source, info)
  assert not error, error
  np.testing.assert_array_equal(base.astype(np.float32), px)


def test_a_truncated_exr_is_a_reported_failure(tmp_path: Path) -> None:
  """A file cut after its header probes or decodes to a reported failure (mid-grey), never to
  uninitialised texels."""
  path = write_exr(tmp_path / "cut.exr", np.ones((32, 8, 3), np.float32), compression=0, names="RGB")
  path.write_bytes(path.read_bytes()[:-64])
  source = imaging.ImageSource(path=str(path), transfer="linear")
  info = imaging.probe(source)
  base, error = imaging.decode_base(source, info)
  assert error or info.error
  assert np.all(base.astype(np.float32) == 0.5)


# ---------------------------------------------------------------------------------------------
# Reject unsupported Radiance color encodings before probing or allocating pixels.


@pytest.mark.parametrize(
  ("header", "message"),
  [
    (b"#?RADIANCE\n\n-Y 1 +X 1\n", "FORMAT"),
    (b"#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n", "FORMAT"),
    (b"#?RADIANCE\nFORMAT=unknown\n\n-Y 1 +X 1\n", "FORMAT"),
    (b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n", "FORMAT"),
    (b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 0 +X 1\n", "positive"),
    (b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 0\n", "positive"),
    (b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1garbage\n", "oriented"),
  ],
)
def test_probe_and_decode_reject_invalid_header(tmp_path: Path, header: bytes, message: str) -> None:
  """Metadata and pixel decoding share validation; XYZE must never silently become RGB."""
  path = tmp_path / "bad.hdr"
  path.write_bytes(header + bytes([128, 64, 32, 129]))
  with pytest.raises(ValueError, match=message):
    hdr.size(str(path))
  with pytest.raises(ValueError, match=message):
    hdr.read_hdr(path)


def test_layered_exr_channels_come_from_one_layer():
  """Layered channel names pick one layer holding every wanted component, never a mix (R and G
  of one layer, B of another)."""
  names = ["a.R", "a.G", "a.B", "b.R", "b.G"]
  assert exr._selected(names) == ["a.R", "a.G", "a.B"]
  assert exr._selected(["diffuse.R", "diffuse.G", "diffuse.B", "diffuse.A"]) == [f"diffuse.{c}" for c in "RGBA"]


def test_derived_image_rejects_a_source_that_is_not_a_file():
  """A derived image is computed from image files: an array source is rejected by name, not
  reported as a missing file "" (and dropped)."""
  array = imaging.ImageSource(array=np.zeros((2, 2, 4), np.uint8))
  derived = imaging.Derived(sources=(array,), fn=lambda inputs: inputs[0], channels=4, encoding="srgb", key=("k",))
  b = rw.SceneBuilder()
  with pytest.raises(ValueError, match="every source must be an image file"):
    b.add_derived_image(derived)
  assert not b.report.dropped


def test_decode_linear_resamples_by_box_or_nearest():
  """`decode_linear`: an integer factor on both axes box-filters, any other size takes the nearest
  texels."""
  values = np.arange(16).astype(np.float32).reshape(4, 4) / 16.0
  source = imaging.ImageSource(array=values, transfer="linear")
  box = imaging.decode_linear(source, 2, 2)
  np.testing.assert_allclose(box[..., 0], values.reshape(2, 2, 2, 2).mean(axis=(1, 3)), atol=1e-3)
  nearest = imaging.decode_linear(source, 3, 2)
  np.testing.assert_allclose(nearest[..., 0], values[np.ix_([0, 2], [0, 1, 2])], atol=1e-3)


def test_16bit_greyscale_png_preserves_precision(tmp_path: Path) -> None:
  """A 16-bit greyscale PNG decodes as float32 in [0, 1], keeping >256 distinct levels (no 8-bit
  quantization)."""
  Image = pytest.importorskip("PIL.Image")
  levels = np.linspace(0, 65535, 1024, dtype=np.uint16).reshape(32, 32)
  path = tmp_path / "height16.png"
  Image.fromarray(levels).save(path)
  src = imaging.ImageSource(path=str(path), transfer="linear")
  info = imaging.probe(src)
  assert (info.width, info.height, info.channels, info.pixel) == (32, 32, 1, PixelType.F32)
  base, error = imaging.decode_base(src, info)
  assert not error and base.dtype == np.float32
  assert len(np.unique(base)) == 1024
  np.testing.assert_allclose(base[..., 0], levels.astype(np.float64) / 65535.0, atol=1e-6)
  # Downscaling a 16-bit PNG also stays float32 and averages properly.
  capped = imaging.ImageSource(path=str(path), max_size=16, transfer="linear")
  cinfo = imaging.probe(capped)
  assert (cinfo.width, cinfo.height, cinfo.pixel) == (16, 16, PixelType.F32)
  cbase, cerror = imaging.decode_base(capped, cinfo)
  assert not cerror and cbase.dtype == np.float32
  np.testing.assert_allclose(cbase[..., 0], (levels / 65535.0).reshape(16, 2, 16, 2).mean(axis=(1, 3)), atol=1e-5)


def test_udim_mixed_uint8_and_float_tiles_rescale_properly(tmp_path: Path) -> None:
  """Mixing uint8 and float tiles in a UDIM set rescales by 1/255 or 255 instead of raw casting."""
  Image = pytest.importorskip("PIL.Image")
  p_u8 = tmp_path / "mix.1001.png"
  p_u16 = tmp_path / "mix.1002.png"
  Image.fromarray(np.full((4, 4), 128, np.uint8), "L").save(p_u8)
  Image.fromarray(np.full((4, 4), 32768, np.uint16)).save(p_u16)
  # Float atlas (tile 0 is 16-bit -> float32): uint8 tile 128 becomes 128/255 (~0.502), not 128.0.
  udim_f = imaging.UdimSet(template=str(tmp_path / "mix.<UDIM>.png"), tiles=(((0, 0), str(p_u16)), ((1, 0), str(p_u8))), fill=(0, 0, 0, 1))
  src_f = imaging.ImageSource(udim=udim_f, transfer="linear")
  info_f = imaging.probe(src_f)
  assert info_f.pixel == PixelType.F32
  atlas_f, err_f = imaging.decode_base(src_f, info_f)
  assert not err_f and atlas_f.dtype == np.float32
  np.testing.assert_allclose(atlas_f[:, :4, 0], 32768.0 / 65535.0, atol=1e-5)
  np.testing.assert_allclose(atlas_f[:, 4:, 0], 128.0 / 255.0, atol=1e-5)
  # Uint8 atlas (first tile is 8-bit -> uint8): float tile 0.5 becomes 128, not 0.
  udim_u = imaging.UdimSet(template=str(tmp_path / "mix.<UDIM>.png"), tiles=(((0, 0), str(p_u8)), ((1, 0), str(p_u16))), fill=(0, 0, 0, 1))
  src_u = imaging.ImageSource(udim=udim_u, transfer="linear")
  info_u = imaging.probe(src_u)
  assert info_u.pixel == PixelType.U8
  atlas_u, err_u = imaging.decode_base(src_u, info_u)
  assert not err_u and atlas_u.dtype == np.uint8
  np.testing.assert_array_equal(atlas_u[:, :4, 0], 128)
  np.testing.assert_array_equal(atlas_u[:, 4:, 0], 128)


def test_udim_probe_decode_work_and_bilinear_resize(tmp_path: Path) -> None:
  """`_probe_udim` scales `decode_work` by the full atlas grid (`cols * rows`), and mismatched tile
  sizes resample bilinearly instead of nearest-neighbor."""
  Image = pytest.importorskip("PIL.Image")
  t0 = tmp_path / "t.1001.png"
  t1 = tmp_path / "t.1012.png"  # (u=1, v=1) -> 2 x 2 grid
  Image.fromarray(np.full((4, 4, 3), 200, np.uint8), "RGB").save(t0)
  # 2x2 tile with sharp 0|255 step: bilinear upscaling to 4x4 yields [0, 64, 191, 255].
  step = np.zeros((2, 2, 3), np.uint8)
  step[:, 1] = 255
  Image.fromarray(step, "RGB").save(t1)
  single = imaging.probe(imaging.ImageSource(path=str(t0), transfer="linear"))
  udim = imaging.UdimSet(template=str(tmp_path / "t.<UDIM>.png"), tiles=(((0, 0), str(t0)), ((1, 1), str(t1))), fill=(0, 0, 0, 1))
  src = imaging.ImageSource(udim=udim, transfer="linear")
  info = imaging.probe(src)
  assert (info.width, info.height) == (8, 8)
  assert info.decode_work >= 4 * single.decode_work
  atlas, err = imaging.decode_base(src, info)
  assert not err
  # Tile (1, 1) sits at top-right: rows [0:4], cols [4:8].
  np.testing.assert_array_equal(atlas[0, 4:8, 0], [0, 64, 191, 255])
