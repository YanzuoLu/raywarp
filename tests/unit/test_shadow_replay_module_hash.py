"""Replay kernels have the same identity before and after host-side code generation."""

import pytest
import warp as wp
from warp._src import context as warp_context

from raywarp.core.kernels import queue_fault, wf_common, wf_secondary


@pytest.mark.parametrize("mode", ["surface", "reflection", "area", "area_shade", "area_emit"])
def test_shadow_emission_module_hash_stable(mode: str) -> None:
  # Bypass the factory cache so a preceding render cannot warm this kernel's adjoint.
  if mode in ("surface", "reflection"):
    kernel = wf_secondary.make_replay_shadows.__wrapped__(reflections=mode == "reflection")
  elif mode == "area":
    kernel = wf_secondary.make_replay_area_shadows.__wrapped__()
  else:
    # Both first-pass area kernels use the same item-input helper.
    shade, emit = wf_secondary._make_area_shaders.__wrapped__()  # noqa: SLF001
    kernel = shade if mode == "area_shade" else emit

  def dependencies() -> set[warp_context.Function]:
    modules = (wf_common.__name__, wf_secondary.__name__, queue_fault.__name__)
    return {f for f in kernel.adj.get_references()[2] if f.adj is not None and f.adj.func.__module__ in modules}

  module = kernel.module
  block_dim = int(module.options["block_dim"])
  before = module.get_module_hash(block_dim)
  options = module.resolve_options(wp.config, block_dim=block_dim)
  cold = warp_context.ModuleHasher(module._get_live_kernels(), options)  # noqa: SLF001
  references = {f: cold.hash_function(f) for f in dependencies()}
  assert references

  module._run_codegen(options | {"output_arch": None}, is_cpu=True)  # noqa: SLF001
  fresh = warp_context.ModuleHasher(module._get_live_kernels(), options)  # noqa: SLF001
  assert fresh.get_hash() == before == cold.get_hash()
  assert {f: fresh.hash_function(f) for f in dependencies()} == references
