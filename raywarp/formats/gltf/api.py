"""`rw.formats.gltf.scene` / `load` / `stage`: glTF 2.0 (.gltf / .glb) -> GpuScene / Scene / USD
stage.

`load` and `scene` read the glTF directly into Raywarp's OpenPBR `SceneBuilder` (`to_scene.read`),
preserving OpenPBR transmission/volume/sheen/specular/anisotropy, orthographic cameras and
strip/fan meshes without a lossy USD round-trip. With a cache, `load` writes a `.rayw` file under
`<cache dir>/<stem>-<key>.rayw` keyed by the source path, options, converter code and library
versions (matching `rw.formats.usd.load`, with freshness checked by parallel stat on dependencies).
`stage` exports a content-addressed USD stage under `<cache dir>/gltf/<name>-<digest>/` via
`to_usd.convert` for USD workflows.
"""

from __future__ import annotations

import errno
import functools
import hashlib
import os
import shutil
import tempfile
import time
import typing
from pathlib import Path
from typing import TYPE_CHECKING, Final

from raywarp.cache import paths as cache_paths
from raywarp.cache.code_version import code_digest
from raywarp.core.pipeline.upload.build import upload
from raywarp.core.pipeline.upload.options import DEFAULT_SCENE_OPTIONS, SceneOptions
from raywarp.scene.images import blob
from raywarp.scene.model import rayw
from raywarp.scene.model.scene import Scene

if TYPE_CHECKING:
  import warp as wp

  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.scene.lighting.rig import Lighting

# Third-party libraries whose versions enter the direct glTF `.rayw` cache key.
_GLTF_LIBRARIES: Final = ("Pillow", "numpy")

# The converted stage's file name inside its directory (textures/ next to it).
STAGE_FILE: Final = "scene.usdc"
_PACKAGE: Final = Path(__file__).parent


# The file suffixes of a glTF 2.0 asset (JSON or binary).
_SUFFIXES: Final = (".gltf", ".glb")
# Streaming read chunk size [bytes] for `content_digest`.
_DIGEST_CHUNK: Final = 1 << 20


def _source(source: str | os.PathLike[str]) -> Path:
  """The path of glTF file `source`.

  Raises:
    ValueError: for a file that is not a .gltf / .glb (another format's would fail as bad JSON).
  """
  path = Path(source)
  if path.suffix.lower() not in _SUFFIXES:
    raise ValueError(f"{path}: not a glTF file (.gltf / .glb; a USD stage loads with rw.formats.usd.load)")
  return path


@functools.cache
def converter_digest() -> str:
  """The digest of the converter's code (this package)."""
  return code_digest((p.name, p.read_bytes()) for p in sorted(_PACKAGE.glob("*.py")))


def content_digest(source: str | os.PathLike[str]) -> str:
  """The digest of a glTF's content: the document, every file it references (missing ones by name)
  and the converter's code."""
  from raywarp.formats.gltf.reader import Gltf  # noqa: PLC0415  # defer Pillow import on use

  path = Path(source)
  digest = hashlib.blake2b(converter_digest().encode(), digest_size=16)
  for file in Gltf(path).files():
    name = os.path.relpath(file, path.parent)
    digest.update(f"{name}\0".encode())
    if file.is_file():
      with file.open("rb") as fh:
        while chunk := fh.read(_DIGEST_CHUNK):
          digest.update(chunk)
    else:
      digest.update(b"\0missing")
  return digest.hexdigest()


def stage(
  source: str | os.PathLike[str],
  *,
  cache: str | os.PathLike[str] | bool = True,  # a location or True (the default one)
) -> Path:
  """The USD stage of a glTF in the cache (converted on a miss): `<cache>/gltf/<name>-<digest>/`.

  Raises:
    ValueError: for cache=False (use `load(cache=None)`), or a file that is not a .gltf / .glb.
  """
  path = _source(source)
  if cache is False:
    raise ValueError("gltf.stage needs a cache directory (cache=True or a path)")
  root = (cache_paths.cache_dir() or Path(cache_paths.DEFAULT_DIR).expanduser()) if cache is True else Path(cache).expanduser()
  folder = root / "gltf" / f"{path.stem}-{content_digest(path)}"
  if not (folder / STAGE_FILE).is_file():
    folder.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{folder.name}-", dir=folder.parent))
    try:
      _convert(path, work / STAGE_FILE)
      work.rename(folder)  # atomic: readers see a complete conversion or none
    except OSError as e:
      shutil.rmtree(work, ignore_errors=True)
      # Another process renamed its conversion in first (ENOTEMPTY / EEXIST): use that one.
      if e.errno not in (errno.ENOTEMPTY, errno.EEXIST) or not (folder / STAGE_FILE).is_file():
        raise
    except BaseException:
      shutil.rmtree(work, ignore_errors=True)
      raise
  return folder / STAGE_FILE


def _convert(source: Path, out: Path) -> None:
  """The glTF -> USD conversion (pxr imported on use)."""
  from raywarp.formats.gltf.to_usd import convert  # noqa: PLC0415

  convert(source, out)


def _read_direct(source: Path, *, options: SceneOptions):
  """Direct glTF -> SceneBuilder read (`to_scene.read`)."""
  from raywarp.formats.gltf.to_scene import read  # noqa: PLC0415

  return read(source, options=options)


def _gltf_cache_key(source: Path, *, options: SceneOptions, mips: bool) -> rayw.CacheKey:
  """The `.rayw` cache key for direct glTF loading of `source`."""
  return rayw.CacheKey(
    adapter="gltf",
    source=os.path.abspath(os.fspath(source)),
    options={"max_texture_size": options.max_texture_size, "mips": mips},
    code=f"gltf-{converter_digest()[:16]}",
    libraries=rayw.installed_versions(*_GLTF_LIBRARIES),
  )


def _check_arguments(options: SceneOptions, *, threads: int | None, verify: rayw.Verify) -> None:
  """Validates `load` / `scene` arguments before reading."""
  if not isinstance(options, SceneOptions):
    raise TypeError(f"options must be a rw.SceneOptions, got {type(options).__module__}.{type(options).__name__}")
  blob.worker_count(threads)
  if verify not in typing.get_args(rayw.Verify.__value__):
    raise ValueError(f"verify must be one of {list(typing.get_args(rayw.Verify.__value__))}, got {verify!r}")


def load(  # noqa: PLR0913  # the source and keyword-only options
  source: str | os.PathLike[str],
  *,
  options: SceneOptions = DEFAULT_SCENE_OPTIONS,
  lighting: Lighting | None = None,
  cache: str | os.PathLike[str] | bool | None = True,  # a location, True (the cache directory) or None
  mips: bool = False,
  threads: int | None = None,
  verify: rayw.Verify = "files",
) -> Scene:
  """Loads a glTF 2.0 file directly into a canonical OpenPBR host `Scene` (with `.rayw` caching
  matching `rw.formats.usd.load`).

  Args:
    source: the .gltf / .glb file.
    options: the options every adapter shares (`rw.SceneOptions`).
    lighting: lights, ambient, environment maps and headlight added to the asset's.
    cache: cache directory, a `.rayw` file path, True (the default: the cache directory, as
      `rw.formats.usd.load`; no cache when $RAYWARP_CACHE_DIR is empty) or None (no cache).
    mips: store full mip chains in the scene.
    threads: image decode threads.
    verify: what a cached scene's freshness compares besides its key ("files" or "source").

  Raises:
    TypeError, ValueError: for invalid options, threads or verify.
    ValueError: for a file that is not a .gltf / .glb.
  """
  path = _source(source)
  _check_arguments(options, threads=threads, verify=verify)  # before any read
  start = time.perf_counter()
  cache_loc = cache_paths.location(cache)
  if cache_loc is None:
    host = _read_direct(path, options=options).build(mips=mips, threads=threads)
    host.report.timings["total"] = time.perf_counter() - start
  else:
    key = _gltf_cache_key(path, options=options, mips=mips)
    rayw_path = rayw.cache_file(key, cache_loc)
    cache_paths.remove_stale(rayw_path)
    found = Scene.load_fresh(rayw_path, key, verify=verify)
    if found is not None:
      found.report.timings["warm_load"] = time.perf_counter() - start
      host = found
    else:
      started = time.time_ns()
      builder = _read_direct(path, options=options)
      rayw.record(builder.meta, key, builder.dependencies, known=builder.read_states(), since_ns=started)
      host = builder.build(rayw_path, mips=mips, threads=threads)
      host.report.timings["total"] = time.perf_counter() - start
  return host if lighting is None else host.with_lighting(lighting)


def scene(  # noqa: PLR0913  # the source and keyword-only options
  source: str | os.PathLike[str],
  *,
  options: SceneOptions = DEFAULT_SCENE_OPTIONS,
  lighting: Lighting | None = None,
  device: wp.DeviceLike = None,
  cache: str | os.PathLike[str] | bool | None = True,  # a location, True (the cache directory) or None
  mips: bool = False,
  threads: int | None = None,
  verify: rayw.Verify = "files",
) -> GpuScene[None]:
  """A glTF 2.0 file as a GpuScene on `device`: `load` (see its arguments), then `rw.upload` with
  `options` (the asset's poses are static)."""
  host = load(source, options=options, lighting=lighting, cache=cache, mips=mips, threads=threads, verify=verify)
  return upload(host, device, options=options)
