"""CPU render tests for 2D/3D bounding boxes, truncation, occlusion and groups."""

from __future__ import annotations

import numpy as np

import raywarp as rw
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.material import Material
from raywarp.scene.model.types import InstanceKind


def _two_box_scene() -> rw.GpuScene[None]:
  """Front small box partially occluding a larger back box, plus a third box off to the edge."""
  sb = SceneBuilder()
  m_red = sb.add_material(Material(base_color=(0.9, 0.1, 0.1)))
  m_blue = sb.add_material(Material(base_color=(0.1, 0.1, 0.9)))
  m_green = sb.add_material(Material(base_color=(0.1, 0.9, 0.1)))

  # Instance 0: back target box centered at (0, 0, -4), half extents (0.6, 0.6, 0.2)
  xf0 = np.eye(4, dtype=np.float32)
  xf0[:3, 3] = [0.0, 0.0, -4.0]
  sb.add_instance(InstanceKind.BOX, material=m_blue, size=(0.6, 0.6, 0.2), xform=xf0, path="/World/target_box")

  # Instance 1: front occluder box centered at (0, 0, -2.5), half extents (0.25, 0.25, 0.1)
  xf1 = np.eye(4, dtype=np.float32)
  xf1[:3, 3] = [0.0, 0.0, -2.5]
  sb.add_instance(InstanceKind.BOX, material=m_red, size=(0.25, 0.25, 0.1), xform=xf1, path="/World/occluder_box")

  # Instance 2: truncated box straddling the right viewport border at (2.2, 0, -3)
  xf2 = np.eye(4, dtype=np.float32)
  xf2[:3, 3] = [2.2, 0.0, -3.0]
  sb.add_instance(InstanceKind.BOX, material=m_green, size=(0.6, 0.5, 0.2), xform=xf2, path="/World/edge_box")

  # Instance 3: completely behind camera at (0, 0, +2)
  xf3 = np.eye(4, dtype=np.float32)
  xf3[:3, 3] = [0.0, 0.0, 2.0]
  sb.add_instance(InstanceKind.BOX, material=m_green, size=(0.3, 0.3, 0.3), xform=xf3, path="/World/behind_box")
  return rw.upload(sb.build(), device="cpu")


def test_bboxes_tight_loose_obb_truncation_and_exact_occlusion() -> None:
  gpu = _two_box_scene()
  cam = rw.CameraSpec(fovy=60.0)
  settings = rw.RenderSettings(outputs=rw.Outputs.of("seg", "semantic"))

  with rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(64, 64), settings=settings) as r:
    # Camera at origin looking along -Z (identity transform)
    r.render()
    assert r.outputs.seg is not None
    seg = r.outputs.seg.numpy()[0, 0]

    # Projected-box occlusion mode
    bb_proj = r.bounding_boxes(source="seg", occlusion="projected_box")
    assert bb_proj.object_ids == (0, 1, 2, 3)

    tight = bb_proj.bbox_2d_tight.numpy()[0, 0]
    loose = bb_proj.bbox_2d_loose.numpy()[0, 0]
    vis = bb_proj.visible_pixels.numpy()[0, 0]
    trunc = bb_proj.truncation.numpy()[0, 0]
    occ_proj = bb_proj.occlusion.numpy()[0, 0]

    # Verify tight 2D bbox and visible pixel counts match raw `seg` exactly!
    for o, sid in enumerate(bb_proj.object_ids):
      ys, xs = np.nonzero(seg == sid)
      assert int(vis[o]) == len(xs)
      if len(xs) > 0:
        np.testing.assert_allclose(tight[o], [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], atol=1e-5)
        # Loose bbox must enclose tight bbox (within 1 pixel)
        assert loose[o, 0] <= tight[o, 0] + 1.0 and loose[o, 1] <= tight[o, 1] + 1.0
        assert loose[o, 2] >= tight[o, 2] - 1.0 and loose[o, 3] >= tight[o, 3] - 1.0
      else:
        np.testing.assert_allclose(tight[o], [0, 0, 0, 0])

    # Object 0 & 1 are fully inside frustum -> truncation == 0
    assert trunc[0] < 1e-4 and trunc[1] < 1e-4
    # Object 2 straddles right viewport edge -> partial truncation in (0, 1)
    assert 0.05 < trunc[2] < 0.95
    # Object 3 is completely behind camera -> truncation == 1, loose bbox zero
    assert trunc[3] == 1.0 and np.all(loose[3] == 0.0)

    # Verify 3D OBBs in world and OpenCV camera frame (x right, y down, z forward!)
    cw = bb_proj.obb_center_world.numpy()[0]
    ext = bb_proj.obb_extents.numpy()[0]
    cc = bb_proj.obb_center_cam.numpy()[0, 0]
    np.testing.assert_allclose(cw[0], [0.0, 0.0, -4.0], atol=1e-4)
    np.testing.assert_allclose(ext[0], [1.2, 1.2, 0.4], atol=1e-4)
    np.testing.assert_allclose(cc[0], [0.0, 0.0, 4.0], atol=1e-4)  # OpenCV +Z is forward!

    # Exact isolated raycast occlusion mode
    bb_exact = r.bounding_boxes(source="seg", occlusion="exact")
    occ_exact = bb_exact.occlusion.numpy()[0, 0]
    unocc_exact = bb_exact.unoccluded_pixels.numpy()[0, 0]

    # Front occluder (obj 1) is completely unoccluded -> exact occlusion == 0
    assert occ_exact[1] == 0.0
    assert unocc_exact[1] == vis[1]
    # Back target (obj 0) is partially occluded by obj 1 -> exact occlusion matches ratio.
    assert 0.1 < occ_exact[0] < 0.9
    assert unocc_exact[0] > vis[0]
    assert occ_proj[0] > 0.05

    # In-place `out=` reuse keeps identical device pointers
    ptr_tight = bb_exact.bbox_2d_tight.ptr
    bb_reused = r.bounding_boxes(source="seg", occlusion="exact", out=bb_exact)
    assert bb_reused is bb_exact and bb_reused.bbox_2d_tight.ptr == ptr_tight


def test_bboxes_groups_and_semantic_mode() -> None:
  gpu = _two_box_scene()
  cam = rw.CameraSpec(fovy=60.0)
  settings = rw.RenderSettings(outputs=rw.Outputs.of("seg", "semantic"))

  with rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(48, 48), settings=settings) as r:
    r.set_semantics({"pair": ["/World/target_box", "/World/occluder_box"], "edge": ["/World/edge_box"]})
    r.render()

    # Multi-geom groups by pattern mapping
    grouped = r.bounding_boxes(
      source="seg",
      occlusion="exact",
      groups={"pair": ["/World/target_box", "/World/occluder_box"], "edge": ["/World/edge_box"]},
    )
    assert grouped.group_names == ("pair", "edge")
    assert grouped.visible_pixels.numpy()[0, 0, 0] > 0
    # Combined pair OBB spans z in [-4.2, -2.4] -> z extent ~ 1.8 m
    assert grouped.obb_extents.numpy()[0, 0, 2] > 1.7

    # Semantic source mode
    sem_bb = r.bounding_boxes(source="semantic", occlusion="projected_box")
    assert len(sem_bb.object_ids) >= 2
    assert sem_bb.visible_pixels.numpy()[0, 0].sum() > 0


def test_bboxes_scaled_sphere_exact_occlusion() -> None:
  # Uniformly scaled sphere (size=0.25, scale=2.0 -> r=0.5) must have 0 exact occlusion.
  sb = SceneBuilder()
  m_blue = sb.add_material(Material(base_color=(0.1, 0.2, 0.9)))
  xf = np.eye(4, dtype=np.float32)
  xf[:3, :3] = 2.0 * np.eye(3, dtype=np.float32)
  xf[:3, 3] = [0.0, 0.0, -3.0]
  sb.add_instance(InstanceKind.SPHERE, material=m_blue, size=(0.25, 0.25, 0.25), xform=xf, path="/World/scaled_sphere")
  gpu = rw.upload(sb.build(), device="cpu")

  cam = rw.CameraSpec(fovy=60.0)
  settings = rw.RenderSettings(outputs=rw.Outputs.of("seg"))
  with rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(64, 64), settings=settings) as r:
    r.render()
    bb = r.bounding_boxes(source="seg", occlusion="exact")
    vis = int(bb.visible_pixels.numpy()[0, 0, 0])
    unocc = int(bb.unoccluded_pixels.numpy()[0, 0, 0])
    assert vis > 50
    assert unocc == vis
    assert bb.occlusion.numpy()[0, 0, 0] == 0.0
    # Reusing `out=` on a primitive-only scene (nmesh == 0) keeps identical placeholder buffer.
    bb2 = r.bounding_boxes(source="seg", occlusion="exact", out=bb)
    assert bb2 is bb and bb2._empty_u64.ptr == bb._empty_u64.ptr
