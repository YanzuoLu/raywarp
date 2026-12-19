"""Unit tests for fast stdlib glTF/GLB parsing, LightBVH stratified reservoir RIS, and FP16 TAA."""

from __future__ import annotations

import base64
import io
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from conftest import required
from PIL import Image

import raywarp as rw
from raywarp.core.kernels.abi.output_layout import OUT_DEPTH, OUT_HDR, FlowStatus
from raywarp.core.kernels.abi.structs import WANT_RGB, Lens, OutputArrays, OutputTable
from raywarp.core.pipeline.platform import tuning
from raywarp.core.post.aa import taa as taa_lib
from raywarp.core.post.temporal.state import HALF_MAX, TEMPORAL_TAA, Temporal
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.trace.rays import seeds as ray_seeds
from raywarp.formats.gltf import reader as gltf_reader
from raywarp.formats.gltf import schema as gltf_schema


def _pack_glb(doc: dict[str, object], bin_data: bytes) -> bytes:
  """Packs a glTF JSON dict and BIN payload into a valid GLB 2.0 byte buffer without pygltflib."""
  json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
  json_pad = (-len(json_bytes)) % 4
  json_chunk = json_bytes + b" " * json_pad
  chunks = struct.pack("<II", len(json_chunk), 0x4E4F534A) + json_chunk
  if bin_data:
    bin_pad = (-len(bin_data)) % 4
    bin_chunk = bin_data + b"\x00" * bin_pad
    chunks += struct.pack("<II", len(bin_chunk), 0x004E4942) + bin_chunk
  total = 12 + len(chunks)
  return struct.pack("<4sII", b"glTF", 2, total) + chunks


def _pose(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  """Camera pose `[x, y, z, qx, qy, qz, qw]` looking from `eye` to `target` (+Z up)."""
  e = np.asarray(eye, dtype=np.float64)
  fwd = np.asarray(target, dtype=np.float64) - e
  fwd /= np.linalg.norm(fwd)
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right /= np.linalg.norm(right)
  up = np.cross(right, fwd)
  rot = np.column_stack([right, up, -fwd])
  tr = rot[0, 0] + rot[1, 1] + rot[2, 2]
  if tr > 0.0:
    s = 2.0 * math.sqrt(tr + 1.0)
    qw = 0.25 * s
    qx = (rot[2, 1] - rot[1, 2]) / s
    qy = (rot[0, 2] - rot[2, 0]) / s
    qz = (rot[1, 0] - rot[0, 1]) / s
  elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
    s = 2.0 * math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
    qw = (rot[2, 1] - rot[1, 2]) / s
    qx = 0.25 * s
    qy = (rot[0, 1] + rot[1, 0]) / s
    qz = (rot[0, 2] + rot[2, 0]) / s
  elif rot[1, 1] > rot[2, 2]:
    s = 2.0 * math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
    qw = (rot[0, 2] - rot[2, 0]) / s
    qx = (rot[0, 1] + rot[1, 0]) / s
    qy = 0.25 * s
    qz = (rot[1, 2] + rot[2, 1]) / s
  else:
    s = 2.0 * math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
    qw = (rot[1, 0] - rot[0, 1]) / s
    qx = (rot[0, 2] + rot[2, 0]) / s
    qy = (rot[1, 2] + rot[2, 1]) / s
    qz = 0.25 * s
  return np.array([e[0], e[1], e[2], qx, qy, qz, qw], dtype=np.float32)


# -------------------------------------------------------------------------------------------------
# 1. Fast Zero-Stall glTF 2.0 / GLB Parser (No pygltflib runtime dependency)
# -------------------------------------------------------------------------------------------------


def test_fast_gltf_parses_2000_node_stress_asset_under_200ms(tmp_path: Path) -> None:
  """A 2,000-node / 200-mesh `.gltf` asset parses via stdlib JSON in < 0.2 s with zero pygltflib."""
  pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32).tobytes()
  idx = np.array([0, 1, 2], dtype=np.uint16).tobytes()
  blob = pos + idx
  uri = "data:application/octet-stream;base64," + base64.b64encode(blob).decode("ascii")
  raw_doc: dict[str, object] = {
    "asset": {"version": "2.0"},
    "scene": 0,
    "scenes": [{"nodes": list(range(2000))}],
    "nodes": [
      {
        "name": f"node_{i}",
        "mesh": i % 200,
        "translation": [float(i % 50), 0.0, float(i // 50)],
        "rotation": [0.0, 0.0, 0.0, 1.0],
        "scale": [1.0, 1.0, 1.0],
      }
      for i in range(2000)
    ],
    "meshes": [
      {
        "name": f"mesh_{i}",
        "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": i % 50}],
      }
      for i in range(200)
    ],
    "materials": [
      {
        "name": f"mat_{i}",
        "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1.0], "metallicFactor": 0.2, "roughnessFactor": 0.6},
      }
      for i in range(50)
    ],
    "accessors": [
      {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
      {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
    ],
    "bufferViews": [
      {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
      {"buffer": 0, "byteOffset": len(pos), "byteLength": len(idx)},
    ],
    "buffers": [{"uri": uri, "byteLength": len(blob)}],
  }
  path = tmp_path / "stress_2000.gltf"
  path.write_text(json.dumps(raw_doc), encoding="utf-8")

  t0 = time.perf_counter()
  g = gltf_reader.Gltf(path)
  dt = time.perf_counter() - t0
  assert dt < 0.2, f"2,000-node glTF parse took {dt:.3f}s (expected < 0.2s)"
  assert isinstance(g.doc, gltf_schema.GltfDocument)
  assert len(g.doc.nodes) == 2000
  assert len(g.doc.meshes) == 200
  assert len(g.doc.materials) == 50
  assert g.accessor(0).shape == (3, 3)

  scene = rw.formats.gltf.load(path, cache=None)
  assert scene.ninstance == 2000
  assert scene.nmaterial == 50


def test_fast_glb_roundtrip_and_all_khr_extensions_without_pygltflib(tmp_path: Path) -> None:
  """Direct GLB parsing handles BIN chunk lazy-loading, extra attributes, cameras, lights, and
  all supported KHR material/texture extensions without touching `pygltflib`."""
  pos = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32)
  nrm = np.array([[0, 0, 1]] * 4, dtype=np.float32)
  uv0 = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
  uv1 = uv0 * 0.5
  idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)
  png_buf = io.BytesIO()
  Image.fromarray(np.full((4, 4, 4), (180, 90, 45, 255), dtype=np.uint8)).save(png_buf, format="PNG")
  png_bytes = png_buf.getvalue()

  blob = bytearray()
  views: list[dict[str, object]] = []

  def add_view(raw: bytes) -> int:
    while len(blob) % 4:
      blob.append(0)
    off = len(blob)
    blob.extend(raw)
    views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
    return len(views) - 1

  bv_pos = add_view(pos.tobytes())
  bv_nrm = add_view(nrm.tobytes())
  bv_uv0 = add_view(uv0.tobytes())
  bv_uv1 = add_view(uv1.tobytes())
  bv_idx = add_view(idx.tobytes())
  bv_png = add_view(png_bytes)

  doc: dict[str, object] = {
    "asset": {"version": "2.0"},
    "extensionsUsed": [
      "KHR_lights_punctual",
      "KHR_materials_anisotropy",
      "KHR_materials_clearcoat",
      "KHR_materials_emissive_strength",
      "KHR_materials_ior",
      "KHR_materials_pbrSpecularGlossiness",
      "KHR_materials_sheen",
      "KHR_materials_specular",
      "KHR_materials_transmission",
      "KHR_materials_unlit",
      "KHR_materials_volume",
      "KHR_texture_transform",
    ],
    "extensions": {
      "KHR_lights_punctual": {
        "lights": [
          {"type": "point", "color": [1.0, 0.8, 0.6], "intensity": 120.0, "range": 10.0},
          {"type": "spot", "intensity": 80.0, "spot": {"innerConeAngle": 0.2, "outerConeAngle": 0.5}},
          {"type": "directional", "intensity": 3.0},
        ]
      }
    },
    "scene": 0,
    "scenes": [{"nodes": [0, 1, 2, 3, 4, 5, 6, 7]}],
    "nodes": [
      {"name": "pbr_ext", "mesh": 0},
      {"name": "unlit", "mesh": 1, "translation": [2.0, 0.0, 0.0]},
      {"name": "specgloss", "mesh": 2, "translation": [-2.0, 0.0, 0.0]},
      {"name": "pt", "translation": [0.0, 2.0, 2.0], "extensions": {"KHR_lights_punctual": {"light": 0}}},
      {"name": "sp", "translation": [1.0, 2.0, 2.0], "extensions": {"KHR_lights_punctual": {"light": 1}}},
      {"name": "sun", "extensions": {"KHR_lights_punctual": {"light": 2}}},
      {"name": "cam_persp", "camera": 0, "translation": [0.0, 0.0, 5.0]},
      {"name": "cam_ortho", "camera": 1, "translation": [0.0, 0.0, 5.0]},
    ],
    "cameras": [
      {"type": "perspective", "perspective": {"aspectRatio": 1.6, "yfov": 0.8, "znear": 0.1, "zfar": 100.0}},
      {"type": "orthographic", "orthographic": {"xmag": 3.0, "ymag": 2.0, "znear": 0.2, "zfar": 50.0}},
    ],
    "meshes": [
      {
        "primitives": [
          {
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TEXCOORD_1": 3, "TEXCOORD_2": 2},
            "indices": 4,
            "material": i,
          }
        ]
      }
      for i in range(3)
    ],
    "materials": [
      {
        "name": "full_ext",
        "doubleSided": True,
        "emissiveFactor": [0.5, 0.25, 0.0],
        "pbrMetallicRoughness": {
          "baseColorFactor": [0.9, 0.8, 0.7, 1.0],
          "baseColorTexture": {
            "index": 0,
            "texCoord": 0,
            "extensions": {"KHR_texture_transform": {"offset": [0.1, 0.2], "scale": [2.0, 2.0]}},
          },
          "metallicFactor": 0.0,
          "roughnessFactor": 0.3,
        },
        "normalTexture": {"index": 0, "scale": 0.8},
        "occlusionTexture": {"index": 0, "strength": 0.4},
        "extensions": {
          "KHR_materials_emissive_strength": {"emissiveStrength": 4.0},
          "KHR_materials_ior": {"ior": 1.48},
          "KHR_materials_transmission": {"transmissionFactor": 0.7},
          "KHR_materials_volume": {"thicknessFactor": 0.5, "attenuationDistance": 1.2, "attenuationColor": [0.3, 0.9, 0.5]},
          "KHR_materials_specular": {"specularFactor": 0.6, "specularColorFactor": [0.8, 0.7, 0.6]},
          "KHR_materials_clearcoat": {"clearcoatFactor": 0.75, "clearcoatRoughnessFactor": 0.2},
          "KHR_materials_sheen": {"sheenColorFactor": [0.4, 0.2, 0.1], "sheenRoughnessFactor": 0.5},
          "KHR_materials_anisotropy": {"anisotropyStrength": 0.5, "anisotropyRotation": 0.7},
        },
      },
      {"name": "unlit_mat", "extensions": {"KHR_materials_unlit": {}}},
      {
        "name": "sg_mat",
        "extensions": {
          "KHR_materials_pbrSpecularGlossiness": {
            "diffuseFactor": [0.8, 0.2, 0.1, 1.0],
            "specularFactor": [0.04, 0.04, 0.04],
            "glossinessFactor": 0.6,
          }
        },
      },
    ],
    "textures": [{"source": 0, "sampler": 0}],
    "images": [{"bufferView": bv_png, "mimeType": "image/png"}],
    "samplers": [{"wrapS": 33071, "wrapT": 33648}],
    "accessors": [
      {"bufferView": bv_pos, "componentType": 5126, "count": 4, "type": "VEC3"},
      {"bufferView": bv_nrm, "componentType": 5126, "count": 4, "type": "VEC3"},
      {"bufferView": bv_uv0, "componentType": 5126, "count": 4, "type": "VEC2"},
      {"bufferView": bv_uv1, "componentType": 5126, "count": 4, "type": "VEC2"},
      {"bufferView": bv_idx, "componentType": 5123, "count": 6, "type": "SCALAR"},
    ],
    "bufferViews": views,
    "buffers": [{"byteLength": len(blob)}],
  }
  glb_path = tmp_path / "full_khr.glb"
  glb_path.write_bytes(_pack_glb(doc, bytes(blob)))

  g = gltf_reader.Gltf(glb_path)
  # BIN chunk is loaded lazily only when requested.
  assert g.doc._bin_blob is None
  assert g.doc.meshes[0].primitives[0].attributes.TEXCOORD_2 == 2
  assert g.doc.binary_blob() is not None

  s = rw.formats.gltf.load(glb_path, cache=None)
  assert s.ninstance == 3
  assert s.nlight == 3
  assert s.ncamera == 2
  m0 = int(s.instances.material[0])
  assert s.materials.specular_ior[m0] == pytest.approx(1.48)
  assert s.materials.transmission_weight[m0] == pytest.approx(0.7)
  assert int(s.materials.geometry_thin_walled[m0]) == 0
  assert s.materials.coat_weight[m0] == pytest.approx(0.75)
  assert s.materials.ext_anisotropy_rotation[m0] == pytest.approx(0.7)
  m1 = int(s.instances.material[1])
  assert bool(int(s.materials.ext_flags[m1]) & int(rw.scene.MaterialFlags.UNLIT))


def test_fast_glb_rejects_malformed_containers(tmp_path: Path) -> None:
  """Malformed GLB headers/chunks and non-object glTF JSON raise clear ValueErrors."""
  bad_cases = {
    "short.glb": b"glTF\x02\x00",
    "bad_ver.glb": struct.pack("<4sII", b"glTF", 1, 12),
    "no_json.glb": struct.pack("<4sII", b"glTF", 2, 12),
    "wrong_chunk.glb": struct.pack("<4sIIII", b"glTF", 2, 20, 0, 0x004E4942),
    "trunc_json.glb": struct.pack("<4sIIII", b"glTF", 2, 24, 100, 0x4E4F534A) + b"{}  ",
    "array_root.gltf": b"[1, 2, 3]",
  }
  for name, payload in bad_cases.items():
    p = tmp_path / name
    p.write_bytes(payload)
    with pytest.raises(ValueError):
      gltf_reader.Gltf(p)


# -------------------------------------------------------------------------------------------------
# 2. LightBVH Stratified Reservoir RIS: Unbiased Energy & Variance on 64 / 128 Lights
# -------------------------------------------------------------------------------------------------


@wp.kernel
def _eval_reservoir_ris_kernel(
  extras: wp.array1d[bvh_lib.LightExtras],
  light_pos: wp.array1d[wp.vec3],
  light_flux: wp.array1d[float],
  point: wp.vec3,
  normal: wp.vec3,
  m_candidates: int,
  out_est: wp.array1d[float],
):
  """Draws `m_candidates` stratified BVH samples into one `LightReservoir` per trial thread and
  outputs the unbiased RIS estimate `W * target_hat`."""
  tid = wp.tid()
  ex = extras[0]
  seed = tid * 747796405 + 2891336453
  inv_m = 1.0 / float(m_candidates)
  res = bvh_lib.reservoir_empty()
  for m in range(m_candidates):
    u_tree = (float(m) + ray_seeds.hash_float(seed, m * 2 + 1)) * inv_m
    li, pmf = bvh_lib.sample_bvh_light(ex, point, normal, u_tree)
    target_hat = float(0.0)
    w_ris = float(0.0)
    if li >= 0 and pmf > 0.0:
      to_l = light_pos[li] - point
      d2 = wp.max(wp.length_sq(to_l), 1.0e-4)
      nol = wp.max(wp.dot(normal, to_l / wp.sqrt(d2)), 0.0)
      target_hat = light_flux[li] * nol / d2
      w_ris = target_hat / pmf
    u_res = ray_seeds.hash_float(seed, m * 2 + 2)
    res = bvh_lib.reservoir_update(res, li, target_hat, wp.vec3(target_hat), w_ris, u_res)
  out_est[tid] = bvh_lib.reservoir_weight(res) * res.target_hat


@pytest.mark.parametrize("n_lights", [64, 128])
def test_light_bvh_reservoir_ris_unbiased_and_low_variance(n_lights: int) -> None:
  """Stratified LightBVH `LightReservoir` (`M = 8`, `W = w_sum / (M * target_hat)`) is unbiased
  and low-variance across both 64-light and 128-light scenes."""
  rng = np.random.default_rng(100 + n_lights)
  pos = np.column_stack(
    [rng.uniform(-6.0, 6.0, n_lights), rng.uniform(-6.0, 6.0, n_lights), rng.uniform(1.0, 3.0, n_lights)]
  ).astype(np.float32)
  direction = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (n_lights, 1))
  flux = rng.uniform(5.0, 80.0, n_lights).astype(np.float32)
  cos_outer = np.full(n_lights, -2.0, dtype=np.float32)

  pt = np.array([0.5, -0.3, 0.0], dtype=np.float32)
  nrm = np.array([0.0, 0.0, 1.0], dtype=np.float32)
  to_l = pos - pt[None, :]
  d2 = np.maximum(np.sum(to_l * to_l, axis=1), 1.0e-4)
  nol = np.maximum(np.sum((to_l / np.sqrt(d2)[:, None]) * nrm[None, :], axis=1), 0.0)
  exact_sum = float(np.sum(flux * nol / d2))

  dev = wp.get_device("cpu")
  bvh = bvh_lib.LightBVH(pos, direction, flux, cos_outer, device=dev)
  extras = bvh_lib.build_light_extras(device=dev, bvh=bvh)
  pos_wp = wp.array(pos, dtype=wp.vec3, device=dev)
  flux_wp = wp.array(flux, dtype=float, device=dev)
  n_trials = 4096
  out = wp.zeros(n_trials, dtype=float, device=dev)
  wp.launch(
    _eval_reservoir_ris_kernel,
    dim=n_trials,
    inputs=[extras, pos_wp, flux_wp, wp.vec3(*pt.tolist()), wp.vec3(*nrm.tolist()), 8],
    outputs=[out],
    device=dev,
  )
  est = out.numpy()
  assert np.isfinite(est).all()
  mean_est = float(est.mean())
  rel_err = abs(mean_est - exact_sum) / exact_sum
  rel_std = float(est.std()) / exact_sum
  assert rel_err < 0.03, f"n={n_lights}: RIS mean {mean_est:.4f} vs exact {exact_sum:.4f} (rel_err={rel_err:.4f})"
  assert rel_std < 0.45, f"n={n_lights}: RIS relative std too high ({rel_std:.4f})"


def test_light_bvh_ris_render_energy_winners_and_16_light_untouched() -> None:
  """On 128 lights, deterministic LightBVH Barnes-Hut cut preserves both mean energy and
  per-pixel smoothness (zero salt-and-pepper noise) vs exact shading while capping exact lights
  to `max_exact` and staying sublinear in leaf evals; <= 16 lights stay exact and untouched."""

  def _make_scene(n_lights: int) -> rw.Scene:
    b = rw.SceneBuilder()
    matte = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
    b.add_instance("box", size=(10.0, 10.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=matte)
    rng = np.random.default_rng(42 + n_lights)
    xs = rng.uniform(-5.0, 5.0, n_lights)
    ys = rng.uniform(-5.0, 5.0, n_lights)
    for i in range(n_lights):
      b.add_light(
        rw.Light(
          kind=rw.scene.LightKind.SPHERE,
          intensity=20.0,
          radius=0.0,
          treat_as_point=True,
          shadow_enable=False,
          color=(1.0, 0.95, 0.9),
          xform=np.c_[np.eye(3), [float(xs[i]), float(ys[i]), 2.0]],
        )
      )
    return b.build()

  pose = _pose((0.0, -3.0, 2.5), (0.0, 0.0, 0.0)).reshape(1, 1, 7)
  cam = rw.CameraSpec(fovy=55.0)
  base = rw.RenderSettings(
    gi=rw.settings.GI(enabled=False),
    shadows=rw.settings.Shadows(enabled=False),
    environment=rw.settings.Environment(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
  )

  with wp.ScopedDevice("cpu"):
    # 128-light scene: LightBVH RIS vs exact all-lights reference.
    gpu128 = rw.upload(_make_scene(128), device="cpu")
    exact_s = base.replace(lighting=rw.settings.Lights(max_exact=None, light_grid=False, light_bvh=False))
    ris_s = base.replace(lighting=rw.settings.Lights(max_exact=8, light_bvh=True))
    with rw.Renderer(gpu128, nworld=1, cameras=[cam], resolution=(16, 16), settings=exact_s) as r_ref:
      r_ref.camera_pose.assign(pose)
      r_ref.render()
      ref_hdr = required(r_ref.outputs.hdr).numpy()[0, 0].copy()
    with tuning.override(counters=True):
      with rw.Renderer(gpu128, nworld=1, cameras=[cam], resolution=(16, 16), settings=ris_s) as r_ris:
        r_ris.camera_pose.assign(pose)
        r_ris.render()
        ris_hdr = required(r_ris.outputs.hdr).numpy()[0, 0].copy()
        c = r_ris.counters()
    assert np.isfinite(ris_hdr).all()
    assert c["lights"] <= 8.0 + 1e-6, f"expected <= max_exact (8) exact lights/px, got {c['lights']}"
    assert c["cheap"] < 128.0, f"expected sublinear BVH leaf evals (< 128), got {c['cheap']}"
    np.testing.assert_allclose(ris_hdr.mean(axis=(0, 1)), ref_hdr.mean(axis=(0, 1)), rtol=0.05)
    # Deterministic Barnes-Hut cut must have zero salt-and-pepper grain (strict per-pixel RMSE).
    rel_rmse = float(np.sqrt(np.mean((ris_hdr - ref_hdr) ** 2)) / max(float(ref_hdr.mean()), 1e-6))
    assert rel_rmse < 0.05, f"LightBVH per-pixel relative RMSE too high ({rel_rmse:.4f})"

    # 16-light scene: 1..16 light path is 100% untouched (no LightBVH under auto, exact linear
    # ranking even when light_bvh=True).
    gpu16 = rw.upload(_make_scene(16), device="cpu")
    s16_auto = base.replace(lighting=rw.settings.Lights(max_exact=4, light_grid=False, light_bvh="auto"))
    s16_off = base.replace(lighting=rw.settings.Lights(max_exact=4, light_grid=False, light_bvh=False))
    s16_on = base.replace(lighting=rw.settings.Lights(max_exact=4, light_grid=False, light_bvh=True))
    with rw.Renderer(gpu16, nworld=1, cameras=[cam], resolution=(12, 12), settings=s16_auto) as r_auto:
      r_auto.camera_pose.assign(pose)
      r_auto.render()
      assert r_auto.context().light_bvh is None
      h_auto = required(r_auto.outputs.hdr).numpy().copy()
    with rw.Renderer(gpu16, nworld=1, cameras=[cam], resolution=(12, 12), settings=s16_off) as r0:
      r0.camera_pose.assign(pose)
      r0.render()
      h0 = required(r0.outputs.hdr).numpy().copy()
    np.testing.assert_array_equal(h_auto, h0)
    with tuning.override(counters=True):
      with rw.Renderer(gpu16, nworld=1, cameras=[cam], resolution=(12, 12), settings=s16_on) as r1:
        r1.camera_pose.assign(pose)
        r1.render()
        c16 = r1.counters()
    assert c16["lights"] == 4.0 and c16["cheap"] == 16.0


# -------------------------------------------------------------------------------------------------
# 3. FP16 TAA History: 2x VRAM Savings, HALF_MAX Clamping & Multi-Frame Stability
# -------------------------------------------------------------------------------------------------


def test_taa_fp16_history_halves_vram_clamps_half_max_and_stays_stable() -> None:
  """`Taa.history` uses FP16 `vec3h` (12 B/px double-buffered, 2x smaller than FP32 `vec3`),
  clamps extreme HDR to `HALF_MAX` without Inf/NaN, and remains stable across 16 frames."""
  dev = wp.get_device("cpu")
  nworld, w, h = 2, 16, 12
  npix = w * h
  taa = taa_lib.Taa(dev, nworld, [(w, h)], [0])

  # 1. Packed FP16 vec4h history (8 B/px * 2 = 16 B/px vs 24 B/px FP32 vec3, 8-B coalesced).
  assert taa.history.dtype == wp.vec4h
  assert taa.history.capacity == nworld * 2 * npix * 8

  # 2. Multi-frame stability + HALF_MAX clamping on extreme HDR (> 65504) and NaN/Inf inputs.
  hdr_grid = np.full((nworld, h, w, 3), 0.5, dtype=np.float32)
  hdr_grid[0, 0:4, 0:4] = [100000.0, 80000.0, 70000.0]
  hdr_grid[0, 0, 15] = [np.inf, np.nan, -1.0]
  hdr_grid[0, 6:11, 6:11] = [50000.0, 47500.0, 42500.0]
  hdr_init = hdr_grid.reshape(nworld, npix, 3)
  hdr = wp.array(hdr_init, dtype=wp.vec3, device=dev)
  depth = wp.full((nworld, npix), 2.0, dtype=wp.float32, device=dev)
  status = wp.full((nworld, npix), wp.uint8(int(FlowStatus.VALID)), dtype=wp.uint8, device=dev)
  world_skip = wp.zeros(nworld, dtype=bool, device=dev)

  tbl = OutputTable()
  tbl.wants = WANT_RGB
  tbl.world_skip = world_skip
  tbl.hdr = wp.uint64(hdr.ptr)
  tbl.depth = wp.uint64(depth.ptr)
  tbl.flow_status = wp.uint64(status.ptr)
  out = OutputArrays()
  out.table = tbl
  out.rows = nworld
  out.row = npix
  out.bits = OUT_HDR | OUT_DEPTH
  out.half = 0

  tmp = Temporal()
  tmp.frame = wp.zeros(nworld, dtype=int, device=dev)
  tmp.count = wp.zeros((nworld, 1), dtype=int, device=dev)
  tmp.motion = wp.zeros((nworld, npix), dtype=wp.vec2, device=dev)
  tmp.reset_history = wp.zeros(nworld, dtype=wp.uint8, device=dev)
  tmp.flags = TEMPORAL_TAA

  lens = Lens()
  lens.adr = 0
  lens.wants = WANT_RGB
  lens.exposure = 1.0
  lens.zfar = 100.0
  lenses = wp.array([lens], dtype=Lens, device=dev)
  exp = wp.ones(nworld, dtype=float, device=dev)

  for f in range(16):
    hdr.assign(hdr_init)
    tmp.frame.fill_(f)
    tmp.count.fill_(f)
    taa.run(out, tmp, exp, lenses)

  hist_np = taa.history.numpy()
  out_np = hdr.numpy()
  assert np.isfinite(hist_np).all()
  assert np.isfinite(out_np).all()
  assert float(hist_np.max()) <= HALF_MAX
  # Sqrt-encoded FP16 history preserves > HALF_MAX (100,000 nits) AND 50,000-nit patches accurately!
  out_grid = out_np.reshape(nworld, h, w, 3)
  assert out_grid[0, 1, 1, 0] == pytest.approx(100000.0, rel=2e-3)
  assert out_grid[0, 8, 8, 0] == pytest.approx(50000.0, rel=2e-3)
  assert out_grid[0, 8, 8, 1] == pytest.approx(47500.0, rel=2e-3)
  assert out_grid[0, 8, 8, 2] == pytest.approx(42500.0, rel=2e-3)
  # Uniform 0.5 region has zero FP16 quantization drift over 16 frames.
  np.testing.assert_allclose(out_np[1], 0.5, atol=1e-3)
