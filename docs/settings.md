# Settings

In short: `rw.RenderSettings` holds every rendering knob, grouped by subsystem (`outputs`, `aa`, `shadows`, `lighting`, `gi`, `reflections`, `post`, `sensor`, …), with three built-in presets (`RenderSettings.fast()`, `RenderSettings.balanced()`, `RenderSettings.quality()`) plus opt-in pure-Warp **Neural TSR** (`aa.scale=0.5`, `aa.tsr="neural"`). Every entry point (Newton, Isaac Lab, MuJoCo Warp, mjlab, the viewer) shares the exact same defaults.

## Quick start

```python
import raywarp as rw
import raywarp.integrations.mujoco
import raywarp.formats.usd

s = rw.RenderSettings(aa=rw.settings.AntiAliasing(spp=2), shadows=rw.settings.Shadows(samples=4))  # whole groups
s = s.replace(**{"shadows.samples": 4, "exposure.mode": "manual", "exposure.ev100": 12.0})  # or "group.field" keys
fast = rw.RenderSettings().replace(rw.FAST).replace(outputs=rw.Outputs.of("rgb", "depth"))
print(rw.RenderSettings().diff(fast))  # the fields that differ, as "group.field" -> value
```

- `RenderSettings` is frozen: `replace` returns a new value.
- `settings.flat()` lists every field as `"group.field" -> value`.
- An invalid value raises `ValueError` at construction, naming the field and the allowed values.
- Settings that need another group's field (an effect and the output it reads, such as `aa.post`
  and `depth`) are checked when the `Renderer` takes them (construction, `update_settings`), not
  by `replace`. A chain of `replace` calls may request the output after the effect.
  `settings.check()` runs the same check on its own.
- Color fields take any three numbers (tuple, list or (3,) array); they are stored as a tuple.

> **Two rendering tiers:** By default, Raywarp runs in its **Noise-Free Fast Robotics Tier** —
> deterministic per pixel and seed, zero Monte Carlo noise, zero frame-to-frame temporal carry-over.
> For 1-spp stochastic effects, opt into the **Stochastic + SVGF Tier**
> (`post.denoiser="svgf"`, `aa.mode="taa"`, `lighting.rtao=True`,
> `reflections.mode="vndf"`, `post.dof_mode="ray"`) and call per-world
> `r.reset_worlds(ids)` (or `r.reset_history(mask)`) on episode resets to keep reset worlds
> bit-deterministic.

## Two rendering tiers

| Tier | Features | Determinism & noise | Best for |
| --- | --- | --- | --- |
| **Noise-Free Fast Robotics Tier** (default) | Ambient Cube GI (`gi.basis=False`), Linear Basis GI (`gi.basis=True`), Local Parallax Probes, Multi-Lobe HDRI, Pre-TAA Contact AO, FXAA / TAA-16 / Neural TSR, AgX Punchy & PBR Neutral tone mapping, `K007` Fused HDR Bloom, Height Fog, Masked Burley SSS, Thin-Walled Foliage, OpenPBR 1.1.1 (F82 + `coat_darkening`), Nested Dielectrics, Procedural Weathering & OBB Decals, Post DoF, Linear-HDR Motion Blur, 3D LUTs, HW CUDA BCn textures, LiDAR, 2D/3D BBoxes, `DynamicTexture` | Deterministic, noise-free (0 temporal bleed when `aa.mode!="taa"`) | RL / VLA training, high-FPS sim-to-real, batched data gen |
| **Opt-In Stochastic + SVGF Tier** | 1-spp RTAO (`lighting.rtao=True`), VNDF Glossy Reflections (`reflections.mode="vndf"`), Thin-Lens Ray DoF (`post.dof_mode="ray"`), SVGF temporal-spatial denoiser (`post.denoiser="svgf"`) | Per-world `r.reset_worlds(ids)` resets SVGF, TAA/TSR, RTAO, exposure, GI relight & sensor noise cleanly | Cinematic evals, photoreal demos |

## Choose settings for your task

Start from the observation the policy needs:

| task | settings |
| --- | --- |
| depth / segmentation only | any settings with `outputs=rw.Outputs.of("depth", "seg")`: one closest hit per pixel, no shading |
| shape and color, no lighting cues | the [unlit recipe](#recipes), at the policy's resolution |
| RGB for RL training | `rw.RenderSettings.fast()` (`rw.FAST`), then add back only what the task must see (mirrors: `reflections.enabled=True`; soft area lights: `lighting.area_lights="ltc"`) |
| RGB for rollouts, video, evaluation | `rw.RenderSettings.balanced()` (`rw.BALANCED`: full OpenPBR + reflections + **TAA-16** + SVOPP GI) |
| noise-free lookdev & synthetic datasets | `rw.RenderSettings.quality()` (`rw.QUALITY`: **AgX** + TAA-16 + sun-shadowed reflections + contact AO + bloom) |
| matching an Omniverse RTX render | the RTX look recipe |

`FAST`, `BALANCED`, `QUALITY`, the base default `RenderSettings()`, and every recipe dispatch onto
Raywarp's fixed split-PTX / Software BVH kernels with **0 steady-state recompiles**
([how the kernels work](performance.md#how-the-kernels-work)). `Renderer.explain()` prints what a
settings object resolves to on a scene: its cost class and each feature with the setting that
turned it on or off.

### Presets & default

Raywarp ships three first-class presets (`RenderSettings.fast()`, `RenderSettings.balanced()`,
`RenderSettings.quality()`) built over the base default `rw.RenderSettings()`:

| preset / base | `aa.mode` | `lighting` / `shadows` | `reflections` | `post` / extras |
| --- | --- | --- | --- | --- |
| **`rw.RenderSettings.fast()`** (`FAST`) | `"none"` | point lights, `max_exact=None`, `max_casters=2`, opaque shadows | off | PBR Neutral, isotropic textures, 2 layers — max RL throughput |
| **`rw.RenderSettings.balanced()`** (`BALANCED`) | **`"taa"`** (16-tap Halton TAA, fused display + `HDR_SQRT16`) | LTC area lights, `max_exact=4`, `max_casters=4`, `samples=1`, `filter="penumbra"`, `contact_ao=0.35`, translucent shadows | on (`max_exact=2`, `shadows="off"`, compacted 2-pass) | PBR Neutral, 8× anisotropy, 4 layers, SVOPP GI |
| **`rw.RenderSettings.quality()`** (`QUALITY`) | **`"taa"`** (16-tap Halton TAA) | LTC area lights, `max_exact=8`, `max_casters=8`, `samples=2`, `filter="penumbra"`, `contact_ao=0.5` | on (`shadows="sun"`, compacted 2-pass) | **`"agx"`** (AgX Punchy), `bloom_strength=0.08` (`threshold=1.6, knee=0.2`), SVOPP GI |
| **`rw.RenderSettings()`** (base default) | `"none"` | same shading defaults as `BALANCED` (light grid auto from **17 lights**) | on (`max_exact=2`, `shadows="off"`) | PBR Neutral, auto exposure (`adaptation="locked"`), SVOPP GI |

Why the base defaults were chosen by measurement:

| group | base default | why |
| --- | --- | --- |
| `lighting` | `area_lights="ltc"`, `max_exact=4`, `light_grid="auto"` | LTC area lights. The 4 strongest lights of a point are shaded exactly, the others diffusely (large interior, L4, 16 × 256²: -44 % frame time, FLIP 0.06 vs every light exact). The light grid activates automatically from **17 lights** (`GRID_MIN_LIGHTS = 17`). |
| `shadows` | `max_casters=4`, `samples=1`, `translucent="transmittance"` | one fixed shadow ray to each of the 4 strongest casters; tinted sun shadows through glass |
| `reflections` | `enabled=True`, `max_exact=2`, `shadows="off"` | glossy reflections, 2 unshadowed lights at reflection hits (`shadows="sun"` keeps sunlight out of indoor reflections) |
| `transparency` | `max_layers=4` | 4 translucent layers |
| `surfaces` | `anisotropy=8` | anisotropic texture filtering, 8 taps at grazing angles (+2–5 % on an L4) |
| `aa` | `spp=1`, `mode="none"` (`"taa"` in `BALANCED` & `QUALITY`) | 1 sample per pixel; `BALANCED` and `QUALITY` enable 1-spp TAA-16 for crisp rollouts and video |
| `gi` | on | SVOPP irradiance probe GI + HW-3D AO (~0.5 m, 256 rays, 8 updates). Mean FLIP vs Mitsuba at 512 px: window-lit room 0.70 → 0.12, closed workcell 0.55 → 0.14, sunlit tabletop 0.071 → 0.038. |
| `post` | `tone_mapper="pbr_neutral"` (`"agx"` in `QUALITY`) | keeps base colors (RTX's ACES approximation turned HDRI-lit tabletops milky: +0.3 to +0.9 EV) |
| `exposure` | `mode="auto"`, `adaptation="locked"` | automatic exposure, locked after the first metered frame per world and camera |

An environment map's sun is a shadowed directional light by default (`rw.SceneOptions(env_sun=...)`,
an upload option). Frame time against `FAST` (RTX PRO 6000, 512 worlds x 512^2): Office 2.4x,
other interiors 2.7-3.1x, the showcase room 1.6x, Sponza 1.4x, robot / HDRI tabletops 1.2-1.3x.

### Fast field set

`rw.FAST` is the field set for maximum training throughput, still PBR:

```python
fast = rw.RenderSettings().replace(rw.FAST)
print(dict(rw.FAST))
```

| field | `FAST` | default |
| --- | --- | --- |
| `lighting.area_lights` | `"point"` | `"ltc"` |
| `lighting.max_exact` | `None` (every light exact: cheaper than the cap's ranking for point lights) | 4 |
| `lighting.visible_lights` | `False` (area lights show no emitting surface; -1.4 to -2.2 % on RTX) | `True` |
| `shadows.max_casters` | 2 | 4 |
| `shadows.translucent` | `"off"` (opaque shadows) | `"transmittance"` |
| `reflections.enabled` | `False` (a MuJoCo `reflectance` stays a specular F0) | `True` |
| `reflections.max_exact` | `None` | 2 |
| `transparency.max_layers` | 2 | 4 |
| `surfaces.anisotropy` | 1 (isotropic filtering) | 8 |

Against the default (RTX PRO 6000, 512 worlds x 512^2): Office -58 % frame time (70.7 vs 169.7
ms), other interiors -63 to -67 %, the showcase room -38 %, Sponza -29 %, robot / HDRI tabletops
about -20 %.

Two run-time speed knobs:

- `reflections.enabled=False` on the default: Office -29 % (169.7 -> 119.8 ms). Only the
  reflections change.
- `gi.enabled=False`: on `FAST` it saves 3.5-3.8 % (Office, showcase room) to 12.7 % (Franka). On
  the default it is within run-to-run drift on static scenes. Keep GI on indoors
  ([dark interiors](faq.md#dark-interiors)); turn it off for open outdoor scenes:

```python
outdoor_fast = rw.RenderSettings().replace(rw.FAST).replace(gi={"enabled": False})
assert rw.RenderSettings().replace(rw.FAST).diff(outdoor_fast) == {"gi.enabled": False}
```

### Recipes

Additional looks are plain field overrides over the defaults:

<!-- SHOWCASE: settings/recipes.webp (docs/assets/SHOTS.md) -->
![Four-preset showcase with live FPS/ms: FAST, BALANCED, BALANCED + Neural TSR 0.5x, QUALITY](assets/settings/recipes.webp)

For side-by-side 1080p motion across all four presets, see the [4-Preset Comparison Reel (1080p MP4)](assets/gallery/configs_compare_1080p.mp4) ([preview](assets/gallery/configs_compare_1080p.webp)).

```python
# Shape and color, no lighting cues: base color x texture x instance color, plus emission.
# No lights, shadows, environment, reflections or GI (1.5-13x faster than PBR); isotropic filtering.
unlit = rw.RenderSettings().replace({"surfaces.shading": "unlit", "surfaces.anisotropy": 1})

# Evaluation, dataset generation, high-resolution policies: 2 x 2 samples per pixel, 2 soft-shadow
# rays for 16 casters, 8 lights exact (4 at reflection hits), sun shadows in reflections.
quality = rw.RenderSettings().replace(
  {
    "aa.spp": 2,
    "shadows.samples": 2,
    "shadows.max_casters": 16,
    "lighting.max_exact": 8,
    "reflections.max_exact": 4,
    "reflections.shadows": "sun",
    "transparency.max_layers": 8,
  }
)

# Per-frame comparison target (a finite-sample approximation, not ground truth): 2 x 2 samples
# per pixel, 8 soft-shadow rays for every caster, every light exact.
reference = rw.RenderSettings().replace(
  {
    "aa.spp": 2,
    "shadows.samples": 8,
    "shadows.max_casters": 16,
    "lighting.max_exact": None,
    "reflections.max_exact": None,
    "reflections.shadows": "sun",
    "transparency.max_layers": 8,
  }
)

# Side by side with Omniverse RTX RealTimePathTracing (Isaac Sim, Newton ViewerRTX): RTX's ACES
# approximation, clear glass shadows; the base of the USD settings mapping.
rtx_look = rw.RenderSettings().replace(
  {
    "gi.normal_bias": 0.3,
    "lighting.max_exact": None,
    "lighting.light_grid_cell": 0.5,
    "reflections.max_exact": None,
    "reflections.shadows": "sun",
    "shadows.max_casters": 8,
    "shadows.translucent": "clear",
    "post.tone_mapper": "aces_rtx",
  }
)
```

All built-in presets (`FAST`, `BALANCED`, `QUALITY`) and recipes dispatch onto the cached
split-PTX / Software BVH kernels with zero steady-state recompiles
([Zero steady-state recompiles](performance.md#zero-steady-state-recompiles)).

## Compiled in or runtime

Change settings on a live renderer with `Renderer.update_settings(**changes)`. It takes the same
keys as `replace`.

```python
import mujoco
import mujoco_warp as mjw

mjm = mujoco.MjModel.from_xml_string("""
<mujoco><worldbody>
  <light pos="0 0 2" dir="0 0 -1"/>
  <geom type="plane" size="2 2 0.1"/><geom type="sphere" pos="0 0 0.3" size="0.3" rgba="0.8 0.3 0.2 1"/>
  <camera name="cam" pos="0 -2 1" xyaxes="1 0 0 0 0.45 0.9"/>
</worldbody></mujoco>""")
m = mjw.put_model(mjm)
d = mjw.make_data(mjm, nworld=2)
mjw.forward(m, d)
r = rw.Renderer(rw.integrations.mujoco.scene(mjm, m), nworld=2, cameras=["cam"], resolution=(32, 24))
r.render(d)
before = r.features
r.update_settings(**{"exposure.compensation": 0.5, "reflections.max_roughness": 0.3})  # runtime: same kernel
assert r.features == before
r.update_settings(**{"shadows.enabled": False})  # tier switch: zero recompile
assert r.features != before
```

Each field has a kind, shown in the [field table](#all-fields):

| kind | changing it |
| --- | --- |
| runtime | a value read every frame: never recompiles |
| output word | picks which outputs a frame writes via a runtime bitmask: never recompiles |
| tier switch | an effect gated by a runtime bit in the launch mask: zero recompile |
| compiled in | updates `Features` and selects the appropriate cached split-PTX / Software BVH tier (lazy companion PTX compiles once on first use per architecture) |
| "rebuilds ..." | also re-bakes the SVOPP GI probes or the light grid on the next render |

The terms are explained once in [how the kernels work](performance.md#how-the-kernels-work).

- After `update_settings`, a captured CUDA graph is stale: `RenderGraph.launch` raises
  `rw.StaleBinding`, and `render` runs one eager frame and records again.
- Values a kernel cannot see collapse to one canonical feature set: shading fields of a depth-only
  render, shadow fields with shadows off, a shadow budget covering every light, and so on.
- `"auto"` values resolve against the scene. `environment.enabled="auto"` is on when an environment
  map lights the scene; `transparency.enabled="auto"` when something is translucent;
  `surfaces.textures="auto"` when a material binds a texture.

Also run time, outside `RenderSettings`: camera clip planes (`Renderer.set_clip`), camera rays
(`set_camera_rays`), the semantic table (`set_semantics`), the rendered worlds
(`render(active=...)`), every per-world table (`Renderer.per_world`, [robotics](robotics.md)) and
the MuJoCo model's aliased arrays (`m.geom_rgba`, `m.geom_matid`, ...).

## What each group does

Costs are relative to the same frame without the feature.

**`outputs`.** One field per output, each a typed spec or None. Only requested outputs are
allocated and written. `rw.Outputs.of("rgb", "depth")` requests by name; `rw.Outputs.parse`
reads plain data (JSON, a command line). The specs carry the conventions:

| spec | options |
| --- | --- |
| `DepthOutput` | `convention="planar" \| "radial"`, `miss="zero" \| "inf" \| "far"` (MuJoCo Warp / Isaac Lab / `mujoco.Renderer`) |
| `ColorOutput` | `channels=3, planar=True, dtype="float16"`: channels-first for a policy, written by the kernel (-0.3 to +1.9 % frame time, RTX PRO 6000) |
| `NormalOutput` | `frame="shading" \| "geometric"` |
| `ShadowOutput` | `light=` |
| every float output | `dtype="float16"` |

Without a shaded output (only depth, seg, semantic, position, uv, material, a geometric normal,
motion), the render takes the geometry-only kernel. What each output holds and costs:
[robotics](robotics.md#outputs-what-you-can-request-and-what-it-costs).

**`aa`** (anti-aliasing).

- `aa.spp=2`: 2 x 2 samples per pixel everywhere. The best quality of every variant studied at
  128 x 128.
- Specular anti-aliasing is always on. It widens roughness by the normal variance in the pixel,
  which keeps glints from flickering.
- `aa.mode` (run time, default `"none"`): selects post or temporal anti-aliasing:
  - `"fxaa"` (or `aa.post=True`, off by default): runs FXAA 3.11 on geometric edges only
    (silhouettes, sky edge, thin wires, cut-outs, creases). Texture and shadow edges stay as
    rendered. Needs a `depth` output (float32 finds shallower creases than float16) and `rgb` or
    `luminance`. Off, it costs nothing.
  - `"taa"`: 1-spp temporal anti-aliasing with 16-tap Halton(2, 3) sub-pixel jitter and
    Catmull-Rom + YCoCg variance clipping on linear HDR (`HDR_SQRT16` internal buffer, fused into
    one `TAA -> Exposure -> Contact AO -> Grading -> Tone-Map -> LUT -> sRGB` display launch when
    no HDR/bloom/SSS/DoF/aberration pass intervenes). Mutually exclusive with `aa.post=True`.
    Call per-world `r.reset_worlds(ids)` on episode resets to clear TAA history deterministically;
    hard camera cuts (`>=90°` flip or `>2×` `fovy` jump) are also detected and reset automatically
    on the GPU with zero host syncs.
- **Opt-in Temporal Super-Resolution (`aa.scale`, `aa.tsr`, run time):** wired end-to-end inside
  `Renderer` (`aa.mode="taa"` and `aa.spp=1` required). Native `1:1` (`aa.scale=1.0, aa.tsr="off"`)
  remains the untouched default in every preset (`FAST`, `BALANCED`, `QUALITY`, and
  `RenderSettings()`).
  - `aa.scale: float = 1.0` (in `(0, 1]`): internal render-scale factor. `0.67` (`720p -> 1080p`)
    is the crisp quality sweet spot (`1.44×` faster @ 1080p); `0.5` (`540p -> 1080p` or
    `512² -> 1024²`) gives maximum speed — end-to-end on RTX PRO 6000 (`BALANCED`):
    **`1,627 FPS` (`0.615 ms`, `1.82×` faster, `45.40 dB`)** on `apartment` 1080p,
    **`12,397 img/s` (`41.30 ms`, `2.39×` faster, `33.65 dB`)** on Franka `512² × 512w`, and
    **`2.84×` / `-655 MB` VRAM** at `128w × 1024²` RL.
  - `aa.tsr: "off" | "analytic" | "neural"` (default `"off"`):
    - `"analytic"` (`0 B` weights): pure-math `V0` analytic TSR (`0.134 ms` pass @ `540p -> 1080p`).
    - `"neural"` (**`2,384 B`** FP16 `V2-half` weights): pure-Warp Arm-NSS-Lite half-LR recurrent
      TSR trained from scratch under Apache-2.0 — **zero PyTorch or ONNX dependency**, `0 B .local`
      / `0 call.uni` PTX, CUDA-graph safe, `0.179 ms` pass @ `540p -> 1080p`. Delivers
      **`+3.53` to `+4.54 dB`** sharper silhouettes than `"analytic"` end-to-end and passes
      **11/11 strictly unseen OOD domains** (`-8.3%` to `-24.3%` `VAL_SCORE`, `+2.36` to `+4.30 dB`
      `tPSNR`), including ~155° Double-Sphere fisheye, 216-light night halls, 2M-tri CAD, cutout
      forest canopies, moving lights on static geometry, and partial RL episode resets (bit-exact
      `0.0` isolation of unreset worlds).
  - **Honest trade-offs:** opt-in only (native `1:1` stays default in every preset); needs ~4–8
    frames to converge temporally after hard camera cuts or `r.reset_worlds(...)` episode resets;
    and fine sub-pixel text or 1-px wires at `0.5×` are softer than native `1:1` TAA due to `4×`
    fewer primary rays (prefer `aa.scale=0.67` when micro-text legibility matters).

```python
tsr_neural = rw.RenderSettings.balanced().replace(**{"aa.scale": 0.5, "aa.tsr": "neural"})
tsr_quality = rw.RenderSettings.balanced().replace(**{"aa.scale": 0.67, "aa.tsr": "neural"})
tsr_neural.check()
tsr_quality.check()
assert tsr_neural.aa.mode == "taa" and tsr_neural.aa.scale == 0.5 and tsr_neural.aa.tsr == "neural"
```

<!-- SHOWCASE: settings/aa.webp (docs/assets/SHOTS.md) -->
![Anti-aliasing comparison: 1 SPP, TAA-16, Neural TSR 0.5x, 2x2 SPP](assets/settings/aa.webp)

<!-- SHOWCASE: settings/tsr_compare_zoom.webp (docs/assets/SHOTS.md) -->
![Native TAA vs Neural TSR 0.5x vs Analytic TSR 0.5x with 4x zoom crops](assets/settings/tsr_compare_zoom.webp)

**`shadows`.** One shadow ray per light per sample, for the `max_casters` strongest casters of each
point. The others are scaled by the traced ones' visibility.

- `shadows.max_casters` (`int | None`, default `4`, `2` in `FAST`, `8` in `QUALITY`): strictly
  enforced across both OptiX and Software BVH backends (multi-light budgeted scenes route cleanly
  to Wavefront when `max_casters` caps the active lights, while unbudgeted 1–4 light scenes stay on
  inline fast/rich). Set `shadows.max_casters=None` to trace every shadow-casting light.
- `samples > 1` samples soft shadows over the light's size. Ray cost grows with the count.
- Area lights, sized suns and bulbs use fixed targets: the light's center at one sample (a hard
  shadow), else points of one low-discrepancy sequence, each pixel taking its own run of it. Next
  pixels sample complementary parts of the light, so the leftover noise is fine-grained and a
  downsample or the eye averages it away. Hard `s=1` area-light shadows handle horizon-straddling
  lights cleanly with no self-shadow banding.
- Instances marked `primvars:doNotCastShadows` (USD) cast no shadow, and lights with
  `inputs:shadow:enable = 0` are never shadowed.
- `enabled=False` is the largest single saving of a lit render after reflections.

<!-- SHOWCASE: settings/shadows.webp (docs/assets/SHOTS.md) -->
![Shadows: hard (FAST), soft LTC area light, shadows.samples=8](assets/settings/shadows.webp)

`shadows.area_rays` (0 = off, the default) softens the shadows of large, near area lights in a pass
after the render. For each area light that matters at a pixel, it traces `area_rays` shadow rays
to points of the light. They replace the render's own shadow of that light (hard, or its
`samples` rays). Lights the render approximates (beyond `lighting.max_exact`, or untraced under
`max_casters`) keep the render's term.

- It needs `lighting.area_lights="ltc"` and `aa.spp=1` (`ValueError` otherwise).
- On, the render also writes the position and normal outputs.
- Off, it costs nothing. On, about 2.5-3x the frame where near area lights light most pixels
  (RTX PRO 6000, 512 worlds x 512^2, default, 4 rays).

`shadows.filter` (`"off"` default, `"penumbra"` in `BALANCED` and `QUALITY`, run time) runs a
compact `12 B/px` (`-40%` VRAM, saving `1.07 GB` @ `512w × 512²` and `4.29 GB` @ `512w × 1024²`)
blocker-distance penumbra soft-shadow filter with tangent-plane depth rejection and full opaque
blocker distance (`t_blk`) contact-hardening even in glass scenes (while keeping refractive glass
layers free of 1-SPP blue-noise stipple). Promoting `QUALITY` to `samples=2` + `filter="penumbra"`
beats legacy `samples=4` in both speed (`1.21×–1.52×` across 18 configs, zero regressions) and
Frame-0 SSIM/PSNR.

`shadows.temporal_compaction` (`bool = False`, run time, opt-in) classifies pixels into
`AWAY / EDGE / SETTLED` shadow states using 3-consecutive-frame `vec2ui` hysteresis, per-pixel
phase jitter, and zero-lag dynamic guardrails covering moving lights, deformables, visibility
toggles, and light-range changes (`66.4–100 dB`). On static and moderate-motion `QUALITY` workloads
it delivers **`1.35×–2.18×`** shadow/frame speedup (`1.55×–2.18×` with `samples=2 + penumbra`,
`1.08×–1.63×` with `samples=4`). It remains `False` by default because compaction state allocates
`32 B/px` when enabled and simple 1-ray `BALANCED` scenes can add `+2–6%` memory-traffic overhead.

`shadows.translucent` lets shadow rays through translucent casters, attenuated by each caster's
transmittance once. It is free where a ray meets none.

**`lighting`.**

| field | what |
| --- | --- |
| `area_lights` | `"ltc"`: rect, disk, sphere and tube lights as area lights (soft highlights and shadows). `"point"` (`FAST`): as points, cheaper. |
| `max_exact` | shade only the strongest lights of a point exactly, the rest diffusely. Default 4; `None` (`FAST`): every light; 8 in the quality recipe. Office, L4, 16 x 256^2: -44 % frame time, FLIP 0.06. |
| `light_grid` | limits each point to the lights its cell can see; built on the first render, cached. `"auto"` builds it from **17 lights** (`GRID_MIN_LIGHTS = 17`; below that its lookup costs more than it culls); `True` always. |
| `light_bvh` | deterministic stackless Barnes-Hut / Lightcuts hierarchical light BVH (`"auto"` activates from `LIGHT_BVH_MIN_LIGHTS = 128` lights; zero salt-and-pepper grain on 216–500 light scenes) |
| `emissive_lights` | flat emissive panels become rect lights |
| `camera_light` | MuJoCo's headlight, a camera-attached light (`"auto"`: as the model says) |
| `fill`, `fill_color` | a run-time ambient fill ([dark interiors](faq.md#dark-interiors)) |
| `contact_ao` | analytic, noise-free contact shadows under moving objects (below) |
| `rtao`, `rtao_radius`, `rtao_strength` | opt-in 1-spp ray-traced ambient occlusion modulating indirect light (pair with `post.denoiser="svgf"` and `r.reset_worlds(ids)`) |
| `multi_bounce_ao`, `directional_specular_ao` | energy-preserving multi-bounce diffuse AO and bent-normal specular occlusion (on by default) |

<!-- SHOWCASE: settings/contact_ao.webp (docs/assets/SHOTS.md) -->
![lighting.contact_ao off / on](assets/settings/contact_ao.webp)

`lighting.contact_ao` (`0` = off, up to `1`; `0.35` in `BALANCED`, `0.5` in `QUALITY`) darkens the
static scenery's indirect light around moving objects: a robot's links, grasped or randomised
objects. The GI probes do not see those objects.

- **Pre-TAA linear-HDR execution:** Contact AO runs *before* TAA-16 / Neural TSR in linear HDR
  space so dynamic contact shadows under moving robot fingers and wheels stay rock-solid without
  temporal shimmer or ghosting.
- Each moving instance is a box proxy (spheres stay spheres), posed every frame.
- The occlusion is analytic: deterministic, no noise, no history.
- It adds a planar depth output if none is requested. The moving objects themselves are not darkened.
- Off, it costs nothing. On, RTX PRO 6000, 512 worlds x 512^2: +0.6-0.8 ms where nothing moves.
  The cost grows with the moving parts near what the pixels see.
- Orthographic, fisheye and distorted cameras get an approximate occlusion.
- Request a depth output yourself to avoid an output change on first use.

**`environment`.** Image-based lighting from the scene's environment map (`enabled`), and the map
as background (`background`, else `background_color`). Without GI the environment lights every
surface unoccluded; the GI probes keep the sky out of rooms.

**`reflections`.** One traced ray for surfaces smoother than `max_roughness`. On by default, off in
`FAST` (a run-time switch).

- `mode="dominant"` (default): deterministic, noise-free ray along the GGX dominant direction.
  `mode="vndf"`: opt-in 1-spp stochastic spherical-cap GGX VNDF sampling (pair with
  `post.denoiser="svgf"`).
- `local_probes` (`False`, `True`, or `"auto"`): Lagarde (2012) parallax-corrected local box
  reflection probes (`Renderer.set_local_probes(...)`, ~640 KB per probe) for noise-free indoor
  glossy reflections ([scenes](scenes.md#local-reflection-probes)).
- `shadows="sun"` keeps sunlight out of indoor reflections. `max_exact` caps lights at hits.
- The traced ray stands for the lobe's sharp core only (99.8 % of chrome at roughness 0.05, 39 %
  at 0.25). The rest is the blurred environment / GI term, so rough metals do not read as mirrors.
- A MuJoCo `reflectance` is a specular F0, reflected like any glossy surface. MuJoCo's default
  shininess 0.5 is roughness 0.5: no ray. A mirror needs a low roughness.

<!-- SHOWCASE: settings/reflections.webp (docs/assets/SHOTS.md) -->
![Reflections Off vs Compacted 2-Pass Reflections On](assets/settings/reflections.webp)

**`transparency`.** Translucent layers composited front to back, up to `max_layers` (run time; a
change re-bakes GI). Compiled in only when the scene has something translucent. On OptiX,
transmissive scenes use the **`K030` 2-launch opaque-first glass split** (`1.47×` sm_120 / `2.08×`
L4, bit-exact `MAE = 0.0000`), shading all opaque pixels at lean register pressure and compacting
only glass pixels into Pass 1B.

- `enabled=False` renders every surface opaque with the same kernels.
- Past the budget, the last surface shows the background along the ray through its
  transmittance. So stacked panes stay see-through at 2 layers (`FAST`).
- A closed pane's exit face is no layer: two layers see through a glass block.

**`gi`.** Global illumination provides two noise-free modes for fast robotics and lighting
domain randomisation:

![Global illumination modes: Ambient Cube vs Linear Basis GI](img/gi_modes.svg)

- **Ambient Cube (`gi.basis=False`, default, noise-free):** shared SVOPP irradiance probes + HW-3D
  AO baked from static scenery (~0.5 m spacing, 256 rays, 8 bake updates). Worlds with equal
  lights, materials and environment share one probe set; a few variants get one set each;
  continuous randomisation shares one set, tinted per world. Memory: +0.3 GiB for 512 worlds.
- **Linear Basis GI (`gi.basis=True`, noise-free):** pre-bakes unit per-light and environment basis
  slabs once (respecting the probe VRAM budget) and combines per-world light intensities, colours,
  on/off states and skies via `O(nbasis)` GPU FMA ops with **zero relight rays per frame** (ideal
  for 64+ world lighting DR).

<!-- SHOWCASE: settings/gi.webp (docs/assets/SHOTS.md) -->
![Photorealistic sunlit interior: GI Off vs SVOPP GI On](assets/settings/gi.webp)

`gi.relight` (run time) decides when a continuously randomised world is re-lit by rays:

- `"on_change"` (the default): on the frame its GI inputs change.
- `"on_request"`: only when `Renderer.request_gi_relight(worlds)` names it (a (nworld,) bool device
  mask; captured graphs stay valid). Use it once per episode reset of a generator that randomises
  materials every frame.

In both modes, changes of light colours, intensities, on / off and environment intensity need no
rays. Material, light-position and environment-map changes do. Exposure is not a GI input.

**`surfaces`.** `textures` (`"auto"`), `backface_culling`, `anisotropy` (8 texture taps at grazing
angles against moire, +2-5 % on an L4), `shading="unlit"` (the unlit recipe).

**`post`** (all run time; zero cost when off). Linear-HDR post-processing runs before the display
transform:

| field | what |
| --- | --- |
| `tone_mapper` | `"pbr_neutral"` (default, keeps base colors), `"agx"` (Blender 4.0+ **AgX Punchy** look: crisp contrast & clean highlight desaturation without blue-to-purple skew, 0 extra FLOPs), `"aces_rtx"` (Omniverse RTX ACES approximation), `"aces"`, `"clamp"` |
| `bloom_strength`, `bloom_threshold`, `bloom_knee` | additive soft-knee HDR bloom pyramid before tone mapping with **`K007` fused bottom-mip turnaround** (`-6.8%` to `-7.0%`, `0.233 ms` @ 1080p, `MAE=0.0`; `bloom_strength=0.0` off by default; `0.08` in `QUALITY`). Defaults `bloom_threshold=1.6, bloom_knee=0.2` extract zero energy below `1.28` exposed linear HDR — eliminating haze on diffuse surfaces and normal skyboxes (`-7.6×` global haze) while keeping crisp halos on super-white HDR emitters |
| `sss_strength`, `sss_width`, `sss_falloff` | screen-space masked separable Burley subsurface scattering (`0.0`: off; masked in Stage 2 to SSS materials only) |
| `dof_aperture`, `dof_focus_distance`, `dof_max_coc`, `dof_mode` | thin-lens Depth of Field / Bokeh (`0.0`: off). `dof_mode="post"` runs noise-free tiled linear-HDR Karis-weighted gather Bokeh; `dof_mode="ray"` traces thin-lens primary rays (opt-in stochastic tier) |
| `denoiser`, `svgf_passes`, `svgf_alpha` | `"off"` (default) or `"svgf"` (temporal-spatial variance-guided a-trous wavelet denoiser on linear HDR; 1–5 passes). Reset per world with `r.reset_worlds(ids)` |

<!-- SHOWCASE: settings/tone_mapper.webp (docs/assets/SHOTS.md) -->
![post.tone_mapper: pbr_neutral, aces_rtx, aces](assets/settings/tone_mapper.webp)

**`exposure`.** `mode="auto"` (the default) meters each camera image: middle grey 0.18 on the
10-90 % histogram band, highlights protected. `mode="manual"` uses `ev100` (higher is darker;
per world: `"exposure"`). Switching never recompiles. Light units: [scenes](scenes.md#light-units-and-exposure).

**`grading` & 3D LUTs.** White balance, the ASC CDL (`lift`, `gamma`, `gain`), saturation, and
on-the-fly **3D color-grading LUTs** (tetrahedral interpolation after tone mapping, zero
recompilation). Set `grading.lut` to a built-in preset (`"identity"`, `"filmic"`, `"warm"`,
`"cool"`, `"high_contrast"`, `"vintage"`, `"bleach_bypass"`, `"robotics_night"`) or an Adobe
`.cube` path, blended by `grading.lut_strength` in `[0, 1]`.

Use `Renderer.set_lut(...)` to hot-swap `.cube` files (`rw.load_cube_lut`), presets
(`rw.lut_preset`), or `(M, N, N, N, 3)` multi-world LUT banks (with optional `world_indices`) in
place with zero CUDA-graph invalidation when `(M, N)` stays fixed:

```python
import numpy as np

lut_bank = np.stack([rw.lut_preset("warm", size=17), rw.lut_preset("cool", size=17)], axis=0)
r.set_lut(lut_bank, strength=0.8)  # world 0 gets "warm", world 1 gets "cool"
r.render(d)
r.set_lut(None)  # disable again with zero recompile
```

**`sensor` & Camera ISP** (all run time, all off by default; off runs no pass and allocates
nothing). Linear-HDR `motion_blur` runs before tone mapping; display/ISP effects (`vignette`,
`noise`, `prnu_sigma`, `dsnu_sigma`, `bayer`, `bits`, `response`, `jpeg_quality`) and depth sensor
models run after display. Scene-referred AOVs stay clean. Per world:
`env=["sensor.noise", "sensor.vignette", "sensor.response", "sensor.aberration"]`. Costs:
[performance](performance.md#sensor-effects-and-multi-gpu).

| fields | effect |
| --- | --- |
| `rolling_shutter`, `ray_rolling_shutter` | CMOS row readout skew (`0..1`). Default warps along `outputs.motion`; `ray_rolling_shutter=True` traces true per-scanline SLERP camera poses |
| `motion_blur` | linear-HDR velocity motion blur along `outputs.motion` (McGuire tile-max) |
| `vignette`, `aberration` | lens vignetting, lateral chromatic aberration |
| `noise`, `full_well`, `read_noise` | Poisson shot noise and Gaussian read noise, seeded per world, pixel and frame |
| `prnu_sigma`, `dsnu_sigma` | fixed-pattern photo-response gain (PRNU) and dark-signal offset (DSNU) noise, locked across frames |
| `bayer` | Bayer CFA mosaic + 5x5 Malvar-He-Cutler demosaic (`"off"`, `"rggb"`, `"bggr"`, `"grbg"`, `"gbrg"`) |
| `bits`, `response`, `jpeg_quality` | ADC quantisation (1–16 bits), PPISP camera response curve, batched 8x8 DCT JPEG artefacts (`1..100`) |
| `depth="stereo"`, `baseline`, `disparity_noise`, `disparity_step` | active-stereo depth: disparity noise, quantisation, occlusion band (RealSense D400-like defaults) |
| `depth="range"`, `range_noise` | time of flight / structured light: noise sigma0 + k (z - z0)^2 m (Kinect v1's fit) |
| `min_depth`, `max_depth`, `dropout`, `edge_dropout`, `edge_threshold` | depth range, random dropout, flying pixels at depth jumps |

**`atmosphere`.** Distance fog, Beer-Lambert exponential haze, and **exponential height fog**
(`height_falloff > 0`, decaying vertically above `base_height` [m]). On where `end > start` or
`haze > 0`, or where `fog.range` is declared per world. Color, range and haze are run time and per
world (a domain-randomisation knob). Off, it is free.

<!-- SHOWCASE: settings/fog.webp (docs/assets/SHOTS.md) -->
![atmosphere off / fog / haze](assets/settings/fog.webp)

**`performance`** (never changes pixels).

| field | what |
| --- | --- |
| `traversal` | `"auto"`: OptiX on GPUs with RT cores, Software BVH elsewhere ([OptiX and Software BVH](performance.md#optix-and-non-rtx-software-bvh)) |
| `render_order` | `"world"` helps when every world renders nearly the same image |
| `rebuild_every` | rebuild per-world trees every N frames (default 64) instead of refitting forever; `0`: refit only |

Launch tuning (block sizes, register caps, the BVH builder) is not a setting: it never changes
pixels.

## Store textures in less GPU memory

Material textures are the largest GPU allocation of big scenes. Each texture stores only its
distinct channels. Textures with equal texels are stored once. A one-value texture is stored as a
single texel.

```python
host = rw.SceneBuilder().build()
gpu = rw.upload(host, options=rw.SceneOptions(textures=raywarp.core.pipeline.textures.formats.EXACT_STORAGE))
```

`rw.SceneOptions(textures=TextureStorage(...))` (from `raywarp.core.pipeline.textures.formats`)
picks how 8-bit sRGB color is stored and caps the resolution:

| option | values |
| --- | --- |
| `color` | `"srgb8"` (default on CUDA): 4 bytes per texel, 1 for grey without alpha; filtered in linear values, mip 0 exact. `"float16"`: linear, 8 bytes per texel, exact. |
| `max_size` | textures larger than N texels are halved until they fit. Default `MAX_TEXTURE_SIZE` (1024), applied by every adapter; 0 keeps every level. |
| `compression` | GPU hardware block compression on CUDA: `"none"` (default), `"auto"` (BC7 color/RGBA, BC5 2-ch normal maps, BC4 1-ch scalar maps), `"bc7"`, or `"bc1"` (4 bpp opaque RGB). Transparently uncompressed on CPU. |

- Hardware CUDA **BC1 / BC4 / BC5 / BC7** block compression cuts large-scene texture VRAM by 4–8x
  with native GPU texture-unit decoding (cached on disk alongside uncompressed mips).
- HDR color is always float16. On the CPU, 8-bit color is float16 uncompressed.
- `EXACT_STORAGE` keeps every texel uncompressed float16, with the same size cap.
- Built textures are cached on disk ([caches](performance.md#disk-caches)).
- The option is `upload`'s, and `rw.integrations.mujoco.scene`'s `options=`.

## USD stages

`rw.formats.usd.settings(stage)` maps a stage's Omniverse render settings onto a
`RenderSettings`. It is explicit: a stage's settings never apply by themselves.

```python
# docs: requires pxr
from pxr import Usd

stage = Usd.Stage.CreateInMemory()
stage.GetRootLayer().customLayerData = {"renderSettings": {"rtx:rendermode": "RaytracedLighting"}}
assert rw.formats.usd.settings(stage) == rw.RenderSettings()
```

- It reads `rtx:*` in the layer's `renderSettings` metadata and `omni:rtx:*` on RenderSettings /
  RenderProduct prims.
- The base comes from `rtx:rendermode`: RealTimePathTracing and PathTracing (or unset) -> the RTX
  look recipe; RaytracedLighting -> the default; MinimalRendering -> `FAST`; or your own `base=`.
- Then it applies the authored shadows, reflections, translucency, GI, sampled lighting, tone
  mapper, face culling, background and camera exposure (f-stop, shutter, ISO -> a manual `ev100`).
- Ignored keys (AA, DLSS, denoiser, caches) go to `report=` (a `rw.scene.LoadReport`). It never
  touches `outputs` or `performance`.

## All fields

The table is generated from the field metadata, so it is the source of truth. Kinds:
[above](#compiled-in-or-runtime).

<!-- settings-table:begin (generated by tools/settings_table.py from RenderSettings.fields_table(); do not edit) -->
| setting | default | kind | a change also |
| --- | --- | --- | --- |
| `outputs.rgb` | `ColorOutput(channels=4, dtype='uint8', planar=False, alpha=False)` | output word |  |
| `outputs.depth` | `None` | output word |  |
| `outputs.seg` | `None` | output word |  |
| `outputs.semantic` | `None` | output word |  |
| `outputs.hdr` | `None` | output word |  |
| `outputs.albedo` | `None` | output word |  |
| `outputs.normal` | `None` | output word |  |
| `outputs.position` | `None` | output word |  |
| `outputs.uv` | `None` | output word |  |
| `outputs.material` | `None` | output word |  |
| `outputs.roughness` | `None` | output word |  |
| `outputs.metallic` | `None` | output word |  |
| `outputs.emission` | `None` | output word |  |
| `outputs.direct` | `None` | output word |  |
| `outputs.indirect` | `None` | output word |  |
| `outputs.shadow` | `None` | output word |  |
| `outputs.luminance` | `None` | output word |  |
| `outputs.motion` | `None` | compiled in |  |
| `aa.spp` | `1` | runtime |  |
| `aa.mode` | `'none'` | runtime |  |
| `aa.scale` | `1.0` | runtime |  |
| `aa.tsr` | `'off'` | runtime |  |
| `shadows.enabled` | `True` | tier switch |  |
| `shadows.samples` | `1` | compiled in |  |
| `shadows.max_casters` | `4` | compiled in |  |
| `shadows.translucent` | `'transmittance'` | compiled in |  |
| `shadows.area_rays` | `0` | runtime |  |
| `shadows.filter` | `'off'` | runtime |  |
| `shadows.temporal_compaction` | `False` | runtime |  |
| `lighting.area_lights` | `'ltc'` | compiled in |  |
| `lighting.light_grid` | `'auto'` | compiled in |  |
| `lighting.light_grid_cell` | `1.0` | runtime | rebuilds the light grid |
| `lighting.camera_light` | `'auto'` | compiled in |  |
| `lighting.fill` | `0.0` | runtime |  |
| `lighting.fill_color` | `(1.0, 1.0, 1.0)` | runtime |  |
| `lighting.emissive_lights` | `True` | tier switch |  |
| `lighting.max_exact` | `4` | compiled in |  |
| `lighting.visible_lights` | `True` | runtime |  |
| `lighting.contact_ao` | `0.0` | runtime |  |
| `lighting.rtao` | `False` | runtime |  |
| `lighting.rtao_radius` | `0.5` | runtime |  |
| `lighting.rtao_strength` | `1.0` | runtime |  |
| `lighting.multi_bounce_ao` | `True` | runtime |  |
| `lighting.directional_specular_ao` | `True` | runtime |  |
| `lighting.light_bvh` | `'auto'` | compiled in |  |
| `environment.enabled` | `'auto'` | compiled in |  |
| `environment.background` | `True` | tier switch |  |
| `environment.background_color` | `(0.0, 0.0, 0.0)` | runtime |  |
| `reflections.enabled` | `True` | tier switch |  |
| `reflections.max_roughness` | `0.5` | runtime |  |
| `reflections.shadows` | `'off'` | compiled in |  |
| `reflections.max_exact` | `2` | compiled in |  |
| `reflections.mode` | `'dominant'` | runtime |  |
| `reflections.local_probes` | `False` | runtime |  |
| `transparency.enabled` | `'auto'` | tier switch |  |
| `transparency.max_layers` | `4` | runtime | rebuilds the GI probe volume |
| `gi.enabled` | `True` | compiled in | rebuilds the GI probe volume |
| `gi.basis` | `False` | runtime | rebuilds the GI probe volume |
| `gi.spacing` | `None` | runtime | rebuilds the GI probe volume |
| `gi.max_probes` | `32768` | runtime | rebuilds the GI probe volume |
| `gi.bounds` | `None` | runtime | rebuilds the GI probe volume |
| `gi.rays` | `256` | runtime | rebuilds the GI probe volume |
| `gi.normal_bias` | `0.1` | runtime | rebuilds the GI probe volume |
| `gi.update_every` | `0` | runtime |  |
| `gi.bake_updates` | `8` | runtime | rebuilds the GI probe volume |
| `gi.relight` | `'on_change'` | runtime |  |
| `openpbr.diffuse_roughness` | `'auto'` | compiled in |  |
| `openpbr.layers` | `'auto'` | compiled in |  |
| `surfaces.textures` | `'auto'` | tier switch |  |
| `surfaces.backface_culling` | `True` | tier switch |  |
| `surfaces.anisotropy` | `8` | compiled in |  |
| `surfaces.shading` | `'pbr'` | compiled in |  |
| `surfaces.foliage_mip_coverage` | `0.0` | runtime |  |
| `post.tone_mapper` | `'pbr_neutral'` | runtime |  |
| `post.bloom_strength` | `0.0` | runtime |  |
| `post.bloom_threshold` | `1.6` | runtime |  |
| `post.bloom_knee` | `0.2` | runtime |  |
| `post.sss_strength` | `0.0` | runtime |  |
| `post.sss_width` | `0.015` | runtime |  |
| `post.sss_falloff` | `(1.0, 0.37, 0.3)` | runtime |  |
| `post.dof_aperture` | `0.0` | runtime |  |
| `post.dof_focus_distance` | `2.0` | runtime |  |
| `post.dof_max_coc` | `16.0` | runtime |  |
| `post.dof_mode` | `'post'` | runtime |  |
| `post.denoiser` | `'off'` | runtime |  |
| `post.svgf_passes` | `4` | runtime |  |
| `post.svgf_alpha` | `0.05` | runtime |  |
| `atmosphere.color` | `(0.5, 0.5, 0.5)` | runtime |  |
| `atmosphere.start` | `0.0` | runtime |  |
| `atmosphere.end` | `0.0` | runtime |  |
| `atmosphere.haze` | `0.0` | runtime |  |
| `atmosphere.height_falloff` | `0.0` | runtime |  |
| `atmosphere.base_height` | `0.0` | runtime |  |
| `exposure.mode` | `'auto'` | runtime |  |
| `exposure.ev100` | `14.96578428466209` | runtime |  |
| `exposure.metering` | `'average'` | runtime |  |
| `exposure.key` | `0.18` | runtime |  |
| `exposure.compensation` | `0.0` | runtime |  |
| `exposure.min_ev` | `-6.0` | runtime |  |
| `exposure.max_ev` | `20.0` | runtime |  |
| `exposure.adaptation` | `'locked'` | runtime |  |
| `exposure.frame_time` | `0.03333333333333333` | runtime |  |
| `grading.enabled` | `False` | runtime |  |
| `grading.kelvin` | `6504.0` | runtime |  |
| `grading.tint` | `0.0` | runtime |  |
| `grading.lift` | `(0.0, 0.0, 0.0)` | runtime |  |
| `grading.gamma` | `(1.0, 1.0, 1.0)` | runtime |  |
| `grading.gain` | `(1.0, 1.0, 1.0)` | runtime |  |
| `grading.saturation` | `1.0` | runtime |  |
| `grading.lut` | `None` | runtime |  |
| `grading.lut_strength` | `1.0` | runtime |  |
| `grading.lut_input_space` | `'display'` | runtime |  |
| `sensor.rolling_shutter` | `0.0` | runtime |  |
| `sensor.motion_blur` | `0.0` | runtime |  |
| `sensor.vignette` | `(0.0, 0.0, 0.0)` | runtime |  |
| `sensor.noise` | `False` | runtime |  |
| `sensor.full_well` | `4000.0` | runtime |  |
| `sensor.read_noise` | `3.0` | runtime |  |
| `sensor.bits` | `0` | runtime |  |
| `sensor.response` | `(1.0, 1.0, 0.5, 1.0)` | runtime |  |
| `sensor.aberration` | `0.0` | runtime |  |
| `sensor.depth` | `'off'` | runtime |  |
| `sensor.baseline` | `0.05` | runtime |  |
| `sensor.disparity_noise` | `0.08` | runtime |  |
| `sensor.disparity_step` | `0.03125` | runtime |  |
| `sensor.range_noise` | `(0.0012, 0.4, 0.0019)` | runtime |  |
| `sensor.min_depth` | `0.1` | runtime |  |
| `sensor.max_depth` | `10.0` | runtime |  |
| `sensor.dropout` | `0.0` | runtime |  |
| `sensor.edge_dropout` | `0.0` | runtime |  |
| `sensor.edge_threshold` | `0.05` | runtime |  |
| `sensor.ray_rolling_shutter` | `False` | runtime |  |
| `sensor.prnu_sigma` | `0.0` | runtime |  |
| `sensor.dsnu_sigma` | `0.0` | runtime |  |
| `sensor.bayer` | `'off'` | runtime |  |
| `sensor.jpeg_quality` | `0` | runtime |  |
| `performance.traversal` | `'auto'` | compiled in |  |
| `performance.render_order` | `'auto'` | runtime |  |
| `performance.rebuild_every` | `64` | runtime |  |
<!-- settings-table:end -->

The runtime fields, by group:

<!-- runtime-fields:begin (generated by tools/settings_table.py; do not edit) -->
- `aa`: `spp`, `mode`, `scale`, `tsr`
- `shadows`: `area_rays`, `filter`, `temporal_compaction`
- `lighting`: `light_grid_cell` (rebuilds), `fill`, `fill_color`, `visible_lights`, `contact_ao`, `rtao`, `rtao_radius`, `rtao_strength`, `multi_bounce_ao`, `directional_specular_ao`
- `environment`: `background_color`
- `reflections`: `max_roughness`, `mode`, `local_probes`
- `transparency`: `max_layers` (rebuilds)
- `gi`: `basis` (rebuilds), `spacing` (rebuilds), `max_probes` (rebuilds), `bounds` (rebuilds), `rays` (rebuilds), `normal_bias` (rebuilds), `update_every`, `bake_updates` (rebuilds), `relight`
- `surfaces`: `foliage_mip_coverage`
- `post`: `tone_mapper`, `bloom_strength`, `bloom_threshold`, `bloom_knee`, `sss_strength`, `sss_width`, `sss_falloff`, `dof_aperture`, `dof_focus_distance`, `dof_max_coc`, `dof_mode`, `denoiser`, `svgf_passes`, `svgf_alpha`
- `atmosphere`: `color`, `start`, `end`, `haze`, `height_falloff`, `base_height`
- `exposure`: `mode`, `ev100`, `metering`, `key`, `compensation`, `min_ev`, `max_ev`, `adaptation`, `frame_time`
- `grading`: `enabled`, `kelvin`, `tint`, `lift`, `gamma`, `gain`, `saturation`, `lut`, `lut_strength`, `lut_input_space`
- `sensor`: `rolling_shutter`, `motion_blur`, `vignette`, `noise`, `full_well`, `read_noise`, `bits`, `response`, `aberration`, `depth`, `baseline`, `disparity_noise`, `disparity_step`, `range_noise`, `min_depth`, `max_depth`, `dropout`, `edge_dropout`, `edge_threshold`, `ray_rolling_shutter`, `prnu_sigma`, `dsnu_sigma`, `bayer`, `jpeg_quality`
- `performance`: `render_order`, `rebuild_every`
<!-- runtime-fields:end -->

## See also

- [Performance and kernels](performance.md): the max-speed checklist, what compiles
- [Scenes](scenes.md): lights, exposure, materials, cameras
- [Robotics](robotics.md): outputs and per-world tables
- [Troubleshooting](faq.md): dark images, changes that did not show
