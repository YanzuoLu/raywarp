"""Centralised isolation boundary for Warp private internal APIs (validated on 1.18 / 1.20).

Every private Python symbol raywarp or its build tooling reads from `warp-lang` is wrapped here
with explicit types, runtime checks, and documentation of the Warp contract it depends on.
`tests/contracts/test_warp_private.py` validates every fenced dependency against the installed
`warp-lang` package so an incompatible Warp upgrade fails loudly in one place.

Warp 1.18 / 1.20 private dependencies encapsulated here:
  - `warp._src.types.array_t._fields_`: ctypes struct layout of Warp's device array descriptor
    (`shape` / `strides` int32 words), checked by OptiX launch-parameter codegen.
  - `type(struct_instance)._cls.vars`: ordered field table of a `@wp.struct` instance, used by
    the bake-cache digest walker (`raywarp/core/pipeline/platform/bake_cache.py`).
  - `dtype._shape_`: trailing element shape tuple of Warp vector / matrix types (`vec3` -> `(3,)`,
    `mat33` -> `(3, 3)`), used when allocating host-mirrored per-world tables.
  - `wp.Module._detach_references()` and `warp._src.context.user_modules`: removes an unloaded
    unique module from every referenced module's `dependents` set and from Warp's global module
    registry so dynamic modules can be reclaimed during prebuilt fills and backend teardowns.
  - `warp._src.codegen._codegen_lock._is_owned()`: checks whether the calling thread currently
    holds Warp's re-entrant codegen lock so per-module locking avoids lock-order inversion.
  - `warp._src.context.runtime`: Warp's active `Runtime` singleton exposing `.core` (native C
    library handle) and `.toolkit_version` (CUDA major/minor tuple).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Final, Protocol, cast

import warp as wp
import warp._src.codegen as _warp_codegen
import warp._src.context as _warp_context
import warp._src.types as _warp_types

# The Warp release families (major.minor) whose private contracts were verified; pyproject.toml
# caps warp-lang below the family after the last entry.
# 1.19 is excluded: its float32 texture sampling is 36-46 % slower on sm_120 (warp#2258).
VALIDATED_WARP: Final[tuple[str, ...]] = ("1.18", "1.20")


class StructVar(Protocol):
  """A field descriptor of a `@wp.struct` type (`warp._src.codegen.Var`)."""

  type: object


class WarpRuntime(Protocol):
  """The subset of Warp's private `Runtime` singleton read by raywarp and its fill tooling."""

  core: object
  toolkit_version: tuple[int, ...] | None


class _RLockOwned(Protocol):
  """CPython re-entrant lock exposing `_is_owned()`."""

  def _is_owned(self) -> bool: ...


class _StructClass(Protocol):
  """Private class descriptor attached to a `@wp.struct` instance's class."""

  vars: Mapping[str, StructVar]


def require_compatible() -> None:
  """Raises RuntimeError when the installed `warp-lang` is outside `VALIDATED_WARP`.

  Raises:
    RuntimeError: if the installed `warp.__version__` major.minor is not in `VALIDATED_WARP`.
  """
  version = str(getattr(wp, "__version__", ""))
  family = ".".join(version.split(".")[:2])
  if family not in VALIDATED_WARP:
    families = ", ".join(f"{s}.x" for s in VALIDATED_WARP)
    raise RuntimeError(
      f"raywarp requires a validated warp-lang ({families}); found {version}. "
      "Install a validated Warp version (pip install raywarp resolves one)."
    )


def array_t_fields() -> tuple[tuple[str, type], ...]:
  """Field `(name, ctype)` pairs of Warp's private `warp._src.types.array_t` descriptor.

  Warp 1.18 contract: `array_t` is a `ctypes.Structure` whose `_fields_` declares 32-bit
  `shape` and `strides` arrays alongside `data`, `grad`, `ndim`, and `flags`.

  Raises:
    RuntimeError: if `warp._src.types.array_t._fields_` is missing or malformed.
  """
  raw = getattr(_warp_types.array_t, "_fields_", None)
  if not isinstance(raw, list | tuple):
    raise RuntimeError(f"Warp {wp.__version__}: warp._src.types.array_t._fields_ is missing")
  out: list[tuple[str, type]] = []
  for entry in raw:
    if not isinstance(entry, tuple) or len(entry) < 2 or not isinstance(entry[0], str) or not isinstance(entry[1], type):
      raise RuntimeError(f"Warp {wp.__version__}: unexpected array_t field descriptor {entry!r}")
    out.append((entry[0], entry[1]))
  return tuple(out)


def struct_vars(instance: object) -> Mapping[str, StructVar]:
  """Field name -> descriptor mapping of a `@wp.struct` instance, in declaration order.

  Warp 1.18 contract: every `@wp.struct` instance's Python class carries `_cls.vars`, mapping
  each declared field name to its `Var` descriptor.

  Raises:
    TypeError: if `instance` is not a Warp `@wp.struct` instance.
  """
  cls_meta = getattr(type(instance), "_cls", None)
  if cls_meta is None or not hasattr(cls_meta, "vars"):
    raise TypeError(f"{type(instance).__name__} is not a Warp @wp.struct instance (missing _cls.vars)")
  meta = cast(_StructClass, cls_meta)
  return meta.vars


def dtype_shape(dtype: object) -> tuple[int, ...]:
  """Trailing element shape of a Warp scalar / vector / matrix dtype (`()` for scalars).

  Warp 1.18 contract: vector and matrix dtypes store their dimensions in `_shape_`; scalars omit
  it or set it to empty.
  """
  raw = getattr(dtype, "_shape_", None)
  if raw is None:
    return ()
  if isinstance(raw, list | tuple):
    return tuple(int(d) for d in raw)
  raise TypeError(f"unexpected Warp dtype _shape_ {raw!r} on {dtype!r}")


def detach_module_references(module: wp.Module) -> None:
  """Removes `module` from the `dependents` sets of every Warp module it references.

  Warp 1.18 contract: `wp.Module._detach_references()` breaks the back-reference edges kept by
  referenced modules so dynamically created unique modules can be reclaimed.

  Raises:
    RuntimeError: if `wp.Module._detach_references` is absent.
  """
  detach = getattr(module, "_detach_references", None)
  if not callable(detach):
    raise RuntimeError(f"Warp {wp.__version__}: wp.Module._detach_references is missing")
  cast(Callable[[], None], detach)()


def user_modules() -> dict[str, wp.Module]:
  """Returns Warp's global `user_modules` registry (`warp._src.context.user_modules`).

  Warp 1.18 contract: every `@wp.kernel(module="unique")` inserts its generated `wp.Module` into
  this dictionary keyed by `module.name`.
  """
  registry = getattr(_warp_context, "user_modules", None)
  if not isinstance(registry, dict):
    raise RuntimeError(f"Warp {wp.__version__}: warp._src.context.user_modules is missing")
  return cast(dict[str, wp.Module], registry)


def drop_user_module(module: wp.Module) -> None:
  """Evicts `module` from Warp's global `user_modules` table when registered under its name.

  Warp 1.18 contract: `wp.kernel(module="unique")` inserts the new `wp.Module` into
  `warp._src.context.user_modules[module.name]`, which otherwise retains it for the process life.
  """
  registry = user_modules()
  if registry.get(module.name) is module:
    registry.pop(module.name, None)


def release_module(module: wp.Module) -> None:
  """Unloads `module`, detaches its module-graph back-references, and evicts it from
  `user_modules`."""
  module.unload()
  detach_module_references(module)
  drop_user_module(module)


def codegen_lock_owned() -> bool:
  """Whether the current thread owns Warp's internal codegen lock (`_codegen_lock`).

  Warp 1.18 contract: `warp._src.codegen._codegen_lock` is a CPython `threading.RLock` exposing
  `_is_owned()`.

  Raises:
    RuntimeError: if `warp._src.codegen._codegen_lock._is_owned` is unavailable.
  """
  lock = getattr(_warp_codegen, "_codegen_lock", None)
  is_owned = getattr(lock, "_is_owned", None)
  if not callable(is_owned):
    raise RuntimeError(f"Warp {wp.__version__}: warp._src.codegen._codegen_lock._is_owned is missing")
  return cast(_RLockOwned, lock)._is_owned()


def warp_runtime(*, init: bool = False) -> WarpRuntime:
  """Returns Warp's initialised `Runtime` singleton (`warp._src.context.runtime`).

  Args:
    init: when True, calls `wp.init()` first if the runtime has not been initialised yet.

  Raises:
    RuntimeError: if Warp has not been initialised (`wp.init()` not yet called).
  """
  if init and getattr(_warp_context, "runtime", None) is None:
    wp.init()
  runtime = getattr(_warp_context, "runtime", None)
  if runtime is None:
    raise RuntimeError("Warp runtime is not initialised; call wp.init() first")
  return cast(WarpRuntime, runtime)


def warp_toolkit_version() -> tuple[int, ...]:
  """Returns Warp's CUDA toolkit `(major, minor)` version tuple (empty when unavailable)."""
  rt = warp_runtime(init=True)
  version = rt.toolkit_version
  return tuple(version) if version else ()
