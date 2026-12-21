"""Every Warp kernel of raywarp's software renderer, compiled ahead of time into a kernel image: the
command line of `raywarp/core/build/kernel_cache/software.py`.

  python -m tools.release.software_kernels plan [--out PLAN.json] [--reverse]
  python -m tools.release.software_kernels build OUT [--device cuda:0] [-j N] [--adapter FILE]...
      [--commit NAME=SHA]...
  python -m tools.release.software_kernels verify IMAGE
"""

from raywarp.core.build.kernel_cache.software import main

if __name__ == "__main__":
  main()
