"""Render kernels and shared shading device-func factories.

  abi            the kernel ABI: `Features`, the output word, the kernel input structs, tables,
                 toggles
  generic        the general-kernel specialisation; `native`: the native builtins (BVH node reads,
                 OptiX intrinsics)
  lighting       direct lighting: one light's BRDF, the light loops (shadow rays:
                 `shade.shadows.visibility`)
  ambient        the light from everything but the lights (environment, fill, GI probes)
  reflections    traced glossy reflections
  surface        a hit's shading: ambient, glossy reflection, lights, emission
  layer          one camera-ray layer shaded, its mirror reflection blended in
  first_hit      the first-hit outputs beyond depth / seg (hit and surface outputs)
  display        the display color's writes (packed RGBA, channels-first layouts)
  mesh_corners   the writable meshes' corner values rearranged into their sub-slots and packed
  wf_common      shared Wavefront structs, queues, visibility encoding, and direct-light helpers
  wf_primary     Stage 2 Wavefront primary shading and geometry-only kernels
  wf_secondary   Stage 3 Wavefront reflection, translucent layer, and soft area-shadow kernels
  wf_finalize    Stage 4 Wavefront tone-map / fog / motion finalize kernels
  wf_gi          Wavefront GI probe shading kernels

Modules are imported by path, like the other core packages.
"""

from __future__ import annotations
