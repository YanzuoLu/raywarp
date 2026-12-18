"""End-to-end rendering test for `Renderer.set_decals` (16x16 tile-binned OBB projected decals)."""

from __future__ import annotations

import numpy as np
import warp as wp

import raywarp as rw
from raywarp.scene import Camera, InstanceKind, Light, Material, SceneBuilder


def _look_xform(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  """4x4 camera transform looking from `eye` toward `target` (+Z up)."""
  e = np.asarray(eye, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  fwd = t - e
  fwd = fwd / np.sqrt(np.sum(fwd * fwd))
  up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
  if abs(float(np.sum(fwd * up))) > 0.99:
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
  right = np.cross(fwd, up)
  right = right / np.sqrt(np.sum(right * right))
  cam_up = np.cross(right, fwd)
  m = np.zeros((3, 4), dtype=np.float32)
  m[:3, 0] = right
  m[:3, 1] = cam_up
  m[:3, 2] = -fwd
  m[:3, 3] = e
  return m


def _flat_floor_scene() -> rw.Scene:
  """White matte floor under overhead camera and sun light for crisp decal projection checks."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  b.add_instance(InstanceKind.PLANE, xform=np.eye(4, dtype=np.float32)[:3], size=(10.0, 10.0, 0.1), material=m_floor)
  b.add_light(Light.sun((0.0, 0.0, -1.0), illuminance=4.0, color=(1.0, 1.0, 1.0)))
  b.add_camera("main", Camera(xform=_look_xform((0.0, 0.0, 3.0), (0.0, 0.0, 0.0)), focal_length=24.0))
  return b.build()


def test_renderer_set_decals_e2e_and_disable() -> None:
  """`Renderer.set_decals([...])` visibly projects a decal onto rendered RGB/HDR outputs, supports
  in-place updates, per-world Warp arrays, and cleanly restores the original image on `None`."""
  sc = _flat_floor_scene()
  gpu = rw.upload(sc, device="cpu")
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "hdr", "position", "normal"),
    shadows=rw.settings.Shadows(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )

  with rw.Renderer(gpu, nworld=2, resolution=(32, 32), settings=settings) as r:
    base_out = r.render()
    assert base_out.rgb is not None and base_out.hdr is not None
    base_rgb = base_out.rgb.numpy().copy()
    base_hdr = base_out.hdr.numpy().copy()

    # Center pixel is neutral gray before decals.
    cy, cx = 16, 16
    assert abs(float(base_hdr[0, 0, cy, cx, 0]) - float(base_hdr[0, 0, cy, cx, 1])) < 1e-3

    # 1. Shared 1D list of decals: vivid red square centered at origin.
    red = rw.make_decal(pos=(0.0, 0.0, 0.0), size=(1.0, 1.0, 0.5), color=(2.0, 0.0, 0.0, 1.0), fade_edge=0.05)
    r.set_decals([red])
    out_red = r.render()
    assert out_red.rgb is not None and out_red.hdr is not None
    red_rgb = out_red.rgb.numpy().copy()
    red_hdr = out_red.hdr.numpy().copy()

    # Center pixel is strongly red in both HDR and RGB; corner outside decal stays unchanged.
    for w in range(2):
      assert red_hdr[w, 0, cy, cx, 0] > 1.5
      assert red_hdr[w, 0, cy, cx, 1] < 0.05
      assert red_hdr[w, 0, cy, cx, 2] < 0.05
      assert int(red_rgb[w, 0, cy, cx, 0]) > int(red_rgb[w, 0, cy, cx, 1]) + 100
      assert np.allclose(red_hdr[w, 0, 0, 0], base_hdr[w, 0, 0, 0], atol=1e-5)

    # 2. In-place update with same (1, 1) shape (blue decal) preserves graph generation.
    gen_before = r._generation
    blue = rw.make_decal(pos=(0.0, 0.0, 0.0), size=(1.0, 1.0, 0.5), color=(0.0, 0.0, 2.0, 1.0), fade_edge=0.05)
    r.set_decals([blue])
    assert r._generation == gen_before
    out_blue = r.render()
    assert out_blue.hdr is not None
    blue_hdr = out_blue.hdr.numpy().copy()
    assert blue_hdr[0, 0, cy, cx, 2] > 1.5
    assert blue_hdr[0, 0, cy, cx, 0] < 0.05

    # 3. Per-world (2, 1) Warp Decal array: world 0 gets red, world 1 gets green.
    from raywarp.core.post.decals import Decal

    green = rw.make_decal(pos=(0.0, 0.0, 0.0), size=(1.0, 1.0, 0.5), color=(0.0, 2.0, 0.0, 1.0), fade_edge=0.05)
    dev_decals = wp.array([red, green], dtype=Decal, device=r.device).reshape((2, 1))
    r.set_decals(dev_decals)
    out_pw = r.render()
    assert out_pw.hdr is not None
    pw_hdr = out_pw.hdr.numpy().copy()
    assert pw_hdr[0, 0, cy, cx, 0] > 1.5 and pw_hdr[0, 0, cy, cx, 1] < 0.05
    assert pw_hdr[1, 0, cy, cx, 1] > 1.5 and pw_hdr[1, 0, cy, cx, 0] < 0.05

    # 4. Disabling decals cleanly restores the original un-decaled image.
    r.set_decals(None)
    out_off = r.render()
    assert out_off.rgb is not None and out_off.hdr is not None
    assert np.allclose(out_off.hdr.numpy(), base_hdr, atol=1e-5)
    assert np.array_equal(out_off.rgb.numpy(), base_rgb)


def test_renderer_set_decals_default_rgb_only_settings() -> None:
  """`Renderer.set_decals([...])` also works with default `Outputs.of('rgb')` settings by
  automatically enabling internal HDR/position/normal buffers and deferred display."""
  sc = _flat_floor_scene()
  gpu = rw.upload(sc, device="cpu")
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    shadows=rw.settings.Shadows(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    transparency=rw.settings.Transparency(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )

  with rw.Renderer(gpu, nworld=1, resolution=(24, 24), settings=settings) as r:
    base_rgb = r.render().rgb
    assert base_rgb is not None
    base_np = base_rgb.numpy().copy()

    red = rw.make_decal(pos=(0.0, 0.0, 0.0), size=(1.0, 1.0, 0.5), color=(2.0, 0.0, 0.0, 1.0), fade_edge=0.05)
    r.set_decals([red])
    dec_rgb = r.render().rgb
    assert dec_rgb is not None
    dec_np = dec_rgb.numpy().copy()
    assert int(dec_np[0, 0, 12, 12, 0]) > int(dec_np[0, 0, 12, 12, 1]) + 100

    r.set_decals(None)
    off_rgb = r.render().rgb
    assert off_rgb is not None
    assert np.array_equal(off_rgb.numpy(), base_np)
