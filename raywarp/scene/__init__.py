"""Format-neutral host scene description (no USD, MuJoCo or Warp imports)."""

import importlib as _importlib
from typing import TYPE_CHECKING as _TYPE_CHECKING

from raywarp.scene.build.builder import SceneBuilder as SceneBuilder
from raywarp.scene.build.displacement import DisplacementOptions as DisplacementOptions
from raywarp.scene.images.colorspace import ColorSpace as ColorSpace
from raywarp.scene.images.hdr import read_hdr as read_hdr
from raywarp.scene.lighting.sky import sun_sky as sun_sky
from raywarp.scene.model.lights import EnvironmentLight as EnvironmentLight
from raywarp.scene.model.lights import Ies as Ies
from raywarp.scene.model.lights import Light as Light
from raywarp.scene.model.lights import LightExt as LightExt
from raywarp.scene.model.lights import Shaping as Shaping
from raywarp.scene.model.material import Displacement as Displacement
from raywarp.scene.model.material import Material as Material
from raywarp.scene.model.material import OpenPbrExtras as OpenPbrExtras
from raywarp.scene.model.material import RaywarpExt as RaywarpExt
from raywarp.scene.model.medium import Medium as Medium
from raywarp.scene.model.report import LoadReport as LoadReport
from raywarp.scene.model.scene import Scene as Scene
from raywarp.scene.model.table import StringTable as StringTable
from raywarp.scene.model.types import CHANNEL_A as CHANNEL_A
from raywarp.scene.model.types import CHANNEL_B as CHANNEL_B
from raywarp.scene.model.types import CHANNEL_G as CHANNEL_G
from raywarp.scene.model.types import CHANNEL_R as CHANNEL_R
from raywarp.scene.model.types import CHANNEL_RGB as CHANNEL_RGB
from raywarp.scene.model.types import AlphaMode as AlphaMode
from raywarp.scene.model.types import Camera as Camera
from raywarp.scene.model.types import EnvFormat as EnvFormat
from raywarp.scene.model.types import InstanceFlags as InstanceFlags
from raywarp.scene.model.types import InstanceKind as InstanceKind
from raywarp.scene.model.types import LightFlags as LightFlags
from raywarp.scene.model.types import LightKind as LightKind
from raywarp.scene.model.types import MaterialFlags as MaterialFlags
from raywarp.scene.model.types import PixelType as PixelType
from raywarp.scene.model.types import Projection as Projection
from raywarp.scene.model.types import Slot as Slot
from raywarp.scene.model.types import TextureRef as TextureRef
from raywarp.scene.model.types import Wrap as Wrap
from raywarp.scene.model.unsupported import UnsupportedInputError as UnsupportedInputError

if _TYPE_CHECKING:
  from raywarp.scene.liquid import BatchedLiquidMesh as BatchedLiquidMesh
  from raywarp.scene.liquid import LiquidMesh as LiquidMesh
  from raywarp.scene.liquid import LiquidMesher as LiquidMesher
  from raywarp.scene.liquid import LiquidMesherConfig as LiquidMesherConfig
  from raywarp.scene.liquid import add_liquid_mesh as add_liquid_mesh
  from raywarp.scene.liquid import water_material as water_material

# Liquid meshing uses Warp kernels; load it lazily so `import raywarp.scene` stays Warp-free.
_LAZY_LIQUID = frozenset({
  "BatchedLiquidMesh",
  "LiquidMesh",
  "LiquidMesher",
  "LiquidMesherConfig",
  "add_liquid_mesh",
  "water_material",
})


def __getattr__(name: str) -> object:
  """Lazily resolves liquid meshing exports without importing Warp on `import raywarp.scene`."""
  if name in _LAZY_LIQUID:
    mod = _importlib.import_module("raywarp.scene.liquid")
    value = getattr(mod, name)
    globals()[name] = value
    return value
  raise AttributeError(f"module 'raywarp.scene' has no attribute {name!r}")


def __dir__() -> list[str]:
  """Lists eager and lazy exports of `raywarp.scene`."""
  return sorted({*globals(), *_LAZY_LIQUID})
