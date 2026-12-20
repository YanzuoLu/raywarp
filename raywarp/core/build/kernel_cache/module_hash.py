"""One content hash per Warp function per process.

Warp names every module's kernel-cache entry by a deep content hash: each kernel's source plus,
recursively, every function it calls (`ModuleHasher`). Warp memoises a function's hash inside one
module's hasher only, so every module that reaches the same shading functions hashes the whole
tree again: on a warm start, where every module loads from the kernel cache, that hashing is most
of the time spent creating a Renderer. `install` keeps the function hashes for the process
(`ModuleHasher.hash_function`): the hash is the same value Warp computes (the function's own
overloads and their sources), keyed by the function object and its overload signatures, so a
function that gains an overload is hashed again. It assumes what Warp hashes besides the sources
(the module constants and `wp.static` values a device function reads) is fixed once a function was
first hashed: raywarp's device functions read only constants of their factories' closures (a new
function per value) and `Final` module constants.
"""

from __future__ import annotations

import threading
import weakref
from typing import Final

from warp._src import context as warp_context

# Function -> (own overload signatures, transitive callee (weakref, signatures) tuple, hash).
type _DepSnapshot = tuple[tuple[weakref.ref[warp_context.Function], frozenset[str]], ...]
_HASHES: Final[weakref.WeakKeyDictionary[warp_context.Function, tuple[frozenset[str], _DepSnapshot, bytes]]] = (
  weakref.WeakKeyDictionary()
)
_LOCK: Final = threading.Lock()
_ACTIVE: Final = threading.local()
_WARP_HASH_FUNCTION: Final = warp_context.ModuleHasher.hash_function


def _signatures(func: warp_context.Function) -> frozenset[str]:
  """The overload signatures Warp's function hash covers."""
  return frozenset(func.user_overloads) | frozenset(func.user_templates)


def _deps_valid(deps: _DepSnapshot) -> bool:
  """Whether every transitive callee still has the exact overload signatures it had when hashed."""
  for ref, sigs in deps:
    dep = ref()
    if dep is None or _signatures(dep) != sigs:
      return False
  return True


def _dep_stack() -> list[dict[warp_context.Function, frozenset[str]]]:
  stack: list[dict[warp_context.Function, frozenset[str]]] | None = getattr(_ACTIVE, "stack", None)
  if stack is None:
    stack = []
    _ACTIVE.stack = stack
  return stack


def _record_caller_deps(
  stack: list[dict[warp_context.Function, frozenset[str]]],
  func: warp_context.Function,
  signatures: frozenset[str],
  deps: _DepSnapshot,
) -> None:
  """Propagates `func` and its transitive callees up to the enclosing caller frame."""
  if not stack:
    return
  parent = stack[-1]
  parent[func] = signatures
  for ref, dep_sigs in deps:
    dep = ref()
    if dep is not None:
      parent[dep] = dep_sigs


def _hash_function(self: warp_context.ModuleHasher, func: warp_context.Function) -> bytes:
  """`ModuleHasher.hash_function` (installed as the method: `self` is the hasher), memoised for
  the process with transitive callee overload-signature invalidation."""
  stack = _dep_stack()
  own = self.function_hashes.get(func)
  if own is not None:
    if stack:
      stack[-1][func] = _signatures(func)
    return own
  signatures = _signatures(func)
  with _LOCK:
    known = _HASHES.get(func)
  if known is not None and known[0] == signatures and _deps_valid(known[1]):
    self.function_hashes[func] = known[2]
    _record_caller_deps(stack, func, signatures, known[1])
    return known[2]
  frame: dict[warp_context.Function, frozenset[str]] = {}
  stack.append(frame)
  try:
    h = _WARP_HASH_FUNCTION(self, func)
  finally:
    stack.pop()
  frame.pop(func, None)
  deps: _DepSnapshot = tuple((weakref.ref(dep), dep_sigs) for dep, dep_sigs in frame.items())
  with _LOCK:
    _HASHES[func] = (signatures, deps, h)
  _record_caller_deps(stack, func, signatures, deps)
  return h


def install() -> None:
  """Makes Warp's module hashing memoise function hashes for the process (idempotent)."""
  warp_context.ModuleHasher.hash_function = _hash_function
