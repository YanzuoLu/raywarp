"""`RendererTables.extras_for`: the light extras hold the scene's current texture table, rebuilt
when a dynamic texture bank replaces it (appending a slot), not only when the light BVH changes."""

from __future__ import annotations

import raywarp as rw


def test_light_extras_follow_a_replaced_texture_table():
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  b.add_instance("box", material=grey, size=(1.0, 1.0, 1.0), path="box")
  gpu = rw.upload(b.build(), "cpu")
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8)) as r:
    tables = r.context().tables
    first = tables.extras_for(None, gpu.texture_array)
    assert tables.extras_for(None, gpu.texture_array) is first  # unchanged: reused
    before = gpu.texture_array
    rw.DynamicTextureBank(gpu).add("live", 4, 4)
    assert gpu.texture_array is not before
    assert tables.extras_for(None, gpu.texture_array) is not first
