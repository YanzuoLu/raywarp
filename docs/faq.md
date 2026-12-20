# Troubleshooting

In short: find your symptom below for its cause, fix, and links. The final section explains why Raywarp ray-traces instead of rasterising or path-tracing.

## Quick start

| symptom | try first | section |
| --- | --- | --- |
| black or dark images | `lighting=rw.Lighting.studio()` | [My images are black or dark](#my-images-are-black-or-dark) |
| a dark interior | keep GI on, add `lighting.fill` | [Light a dark interior](#light-a-dark-interior) |
| too dark or washed out | `exposure.mode="auto"`, or lower `exposure.ev100` | [Too dark or too bright](#too-dark-or-too-bright) |
| something compiles | `raywarp warmup --rich` | [It compiles on the first frame](#it-compiles-on-the-first-frame) |
| the first frame is slow | `raywarp warmup` / `Renderer.warm` | [The first frame is slow](#the-first-frame-is-slow) |
| out of GPU memory | fewer worlds, smaller textures | [Out of memory](#out-of-memory) |
| not like Isaac Sim / Blender / MuJoCo | `QUALITY` or RTX look recipe, `rw.formats.usd.settings` | [It looks different](#it-looks-different-from-isaac-sim--blender--mujoco) |
| a texture or material is wrong | `print(host.report)` | [Textures are missing](#textures-are-missing--a-material-looks-wrong) |
| a change did not show | `r.update_settings(...)` | [A change did not take effect](#a-change-did-not-take-effect) |
| `StaleBinding` | capture the graph again | [`StaleBinding`](#stalebinding) |
| an OptiX error | `performance.traversal="software"` | [OptiX errors](#optix-errors) |
| dotted soft shadows | more `shadows.samples` | [Soft shadows look dotted](#soft-shadows-look-dotted) |

<a id="my-scene-is-dark-why"></a>

## My images are black or dark

**Quickest fix:** add the studio rig, `rw.Lighting.studio()`. It is a sky dome plus a key and a fill light, exposed for the default exposure. Where it goes:

| scene | how |
| --- | --- |
| USD, Newton, Isaac Lab | `lighting=rw.Lighting.studio()` on `rw.formats.usd.scene`, `rw.integrations.newton.scene`, the Newton front ends or `RaywarpRendererCfg` |
| a built host scene | `host.with_lighting(rw.Lighting.studio())` |
| MuJoCo | `rest = rw.integrations.mujoco.add_lights(spec, rw.Lighting.studio())` before `spec.compile()`, then `rw.integrations.mujoco.scene(mjm, m, lighting=rest)` |

More in [Lighting a scene](scenes.md#lighting-a-scene). The causes, with their fixes:

1. **No light reaches the camera.** A scene needs lights, an ambient fill, or an environment map.
   - MuJoCo: a model without `<light>` keeps its headlight unless `visual/headlight` turns it off.
   - USD: a stage without UsdLux lights or a DomeLight is dark.
   - Newton: a model carries no lights. `SensorCamera` / `ViewerRaywarpHeadless` add a default rig; `rw.integrations.newton.scene` does not.

   Fix: `lighting=rw.Lighting(lights=..., envmap=...)` on the adapter, `scene.with_lighting(...)` on a built scene, or the fills of [dark interiors](#light-a-dark-interior).
2. **Exposure.** See [dark interiors](#light-a-dark-interior), item 5.
3. **You read an output that is off.** Every output not requested is `None`. A geometry-only `Outputs` (depth, seg) writes no color at all.
4. **Metals with nothing to reflect.** A metal shows the environment. Without an environment map it is dark except for highlights. `lighting.fill` lights only the diffuse part.

<a id="dark-interiors"></a>

## Light a dark interior

A room lit through a window, a ceiling above downlights, the inside of a cabinet: places no light reaches directly. Raywarp never adds hidden light. These are your knobs, from the most physical to the plainest. They combine.

<!-- SHOWCASE: faq/dark_interior.webp (docs/assets/SHOTS.md) -->
![A dark interior: no fill, lighting.fill, GI](assets/faq/dark_interior.webp)

1. **GI** (`gi.enabled`, on by default and in `FAST`, off under unlit shading). Light from windows and lamps bounces around the room via SVOPP irradiance probes baked on the first frame. This is the physically right answer for interiors.
2. **An ambient fill** (`lighting.fill`, run time, default `0`). A constant diffuse term on every lit surface. A white surface shows `lighting.fill` × `lighting.fill_color` of display white, whatever the light units. It adds to GI, the environment, and the lights; it never recompiles or re-bakes. `0.03–0.1` keeps shadows readable; more flattens the image.
3. **A headlight** (`lighting.camera_light=True`). An unshadowed light along each camera's view, as in MuJoCo's default viewer. Set its color with `Lighting(headlight=rw.Headlight(ambient=..., diffuse=...))` (MuJoCo: `visual/headlight`); `0.4` grey without one.
4. **Fill lights** (`rw.Lighting.fill_lights(n)`). `n` unshadowed directional lights from every side and above, sharing `brightness`. Use `Lighting(lights=rw.Lighting.fill_lights(3))` (MuJoCo: through `rw.integrations.mujoco.add_lights(spec, ...)`). Unlike the ambient fill they have a direction, give highlights, and GI bounces them.
5. **Exposure.** Exposure is automatic by default (`exposure.mode="auto"`). Photometric lights are in physical units (lux, candela, nits). With a manual `exposure.ev100` of 14.97 (a sunny-day camera), a 3 lux MJCF light or a 100 nit USD rect light is nearly black. Lower `ev100` (each -1 doubles the brightness) or keep auto. Display-relative light (MuJoCo's classic lights, the ambient, headlight, fill lights, envmaps without an intensity) is calibrated for `Lighting.ev100`: keep `exposure.ev100` equal to it.

Keep GI on indoors. Without GI, the sky lights every room as if it had no roof: the Isaac Office comes out +2.6 EV, washed out. GI off only suits open scenes, where it changes little.

```python
import mujoco
import mujoco_warp as mjw

import raywarp as rw
import raywarp.integrations.mujoco

spec = mujoco.MjSpec.from_string("""
<mujoco><visual><headlight active="0"/></visual><worldbody>
  <light pos="0 0 3" dir="0 0 -1" castshadow="true"/>
  <geom type="plane" size="2 2 0.1"/><geom type="box" pos="0 0 0.6" size="0.6 0.6 0.05"/>
  <camera name="cam" pos="0 -2 0.3" xyaxes="1 0 0 0 0.2 1"/>
</worldbody></mujoco>""")  # a table-top in shadow from below, one lamp above
fill = rw.integrations.mujoco.add_lights(spec, rw.Lighting(lights=rw.Lighting.fill_lights(3, brightness=0.2)))
mjm = spec.compile()
m = mjw.put_model(mjm)
d = mjw.make_data(mjm, nworld=1)
mjw.forward(m, d)
settings = rw.RenderSettings().replace(rw.FAST).replace(**{"lighting.fill": 0.05, "lighting.camera_light": True})
r = rw.Renderer(
  rw.integrations.mujoco.scene(mjm, m, lighting=fill), nworld=1, cameras=["cam"], resolution=(32, 24), settings=settings
)
lit = r.render(d).rgb.numpy()[..., :3].mean()
r.update_settings(**{"lighting.fill": 0.1})  # runtime: no recompilation, no re-bake
assert r.render(d).rgb.numpy()[..., :3].mean() > lit
```

To estimate a manual exposure from the HDR output:

```python
import mujoco
import mujoco_warp as mjw
import numpy as np

import raywarp as rw
import raywarp.integrations.mujoco

mjm = mujoco.MjModel.from_xml_string("""
<mujoco><worldbody>
  <light type="directional" dir="0 0 -1" intensity="2"/>
  <geom type="plane" size="2 2 0.1"/><geom type="sphere" pos="0 0 0.3" size="0.3" rgba="0.8 0.3 0.2 1"/>
  <camera name="cam" pos="0 -2 1" xyaxes="1 0 0 0 0.45 0.9"/>
</worldbody></mujoco>""")
m = mjw.put_model(mjm)
d = mjw.make_data(mjm, nworld=1)
mjw.forward(m, d)
settings = rw.RenderSettings(outputs=rw.Outputs.of("rgb", "hdr"))
r = rw.Renderer(rw.integrations.mujoco.scene(mjm, m), nworld=1, cameras=["cam"], resolution=(32, 24), settings=settings)
hdr = r.render(d).hdr.numpy()  # linear radiance before exposure, (nworld, ncam, H, W, 3)
luminance = float((hdr @ np.array([0.2126, 0.7152, 0.0722])).mean())
ev100 = float(np.log2(luminance * 100.0 / 12.5))  # the reflected-light meter equation
r.update_settings(**{"exposure.mode": "manual", "exposure.ev100": ev100})  # runtime: no recompilation
assert r.render(d).rgb.numpy()[..., :3].mean() > 20
```

## Too dark or too bright

- `exposure.ev100` is the manual exposure (`exposure.mode="manual"`). Higher is darker. Per world: `PerWorld(env=["exposure"])`.
- `post.tone_mapper` shapes the highlights. `"pbr_neutral"` (default / `BALANCED`) keeps base colors; `"agx"` (`QUALITY`), `"aces"`, and `"aces_rtx"` are filmic.
- An environment map that is too bright or dark: `rw.Lighting(envmap_intensity=...)`, or the per-world `"env.intensity"`.
- To compare with Omniverse RTX, use the RTX look recipe ([settings](settings.md#recipes)).
- A moving camera that enters brighter or darker views: the default `exposure.adaptation="locked"` keeps frame 0's exposure. Use `"continuous"` for fly-throughs.
- Keep the lights in one unit system: a `Light.sun(color=...)` without `illuminance` is display-relative, while `envmap_intensity=k` reads the sky in nits. Mixed, the sky can sit many stops below the sun and every shadow goes dark; `rw.Lighting` warns ([scenes](scenes.md)).
- Every tone mapper uses the USD / RTX convention: linear radiance times `2 ** -exposure.ev100`.

The first frame is checked once (outside a graph capture). A `RuntimeWarning` names each camera whose first image is black or has more than 20 % of its pixels clipped to white. The check reads back up to 16 worlds once; later frames are not read back.

## It compiles on the first frame

**Cause.** Raywarp compiles its pure-Python NVIDIA Warp kernels locally once per GPU architecture and caches them on disk (`~/.cache/raywarp/ptx` keyed by AST-scoped `program_digest(scope)`, `~/.cache/raywarp/optix`, and `~/.cache/warp`). A cold machine (or a fresh container / cleared cache) compiles the fixed kernel tier the first time you enter it (`thin_fast` + lazy `thin_fast_alpha` for `FAST`, or lazy `rich_refl` / `K030` `rich_glass` / `rich_spp` / `thin_wavefront` on first use). The rich PTX alone takes NVRTC 50–265 s per variant, so by default raywarp downloads the release's prebuilt PTX and Warp binaries from the [kernel store](install.md#the-kernel-store) and only creates the OptiX modules (a fresh machine's first frame: ~10 s instead of ~260 s).

**Fix.**

- Check that the kernel store is reachable (a `raywarp: the kernel store is unreachable` notice means everything compiles locally) and that `RAYWARP_KERNEL_STORE` is not set to an empty string.
- Run `raywarp warmup` (or `raywarp warmup --rich`) once per machine or container image build step to populate the local disk caches ahead of time ([install](install.md#pure-python-warp-jit--raywarp-warmup)).
- Keep `~/.cache/raywarp` (`$RAYWARP_CACHE_DIR`) and `~/.cache/warp` mounted across container restarts so every subsequent process starts warm with **0 compiles**.
- Use `print(r.explain())` to inspect which settings and features are active on your scene.

## The first frame is slow

The first render on a fresh machine compiles the required Warp / OptiX modules (once), uploads & compresses textures, and runs the scene's SVOPP GI and light-grid bakes. Everything is cached on disk, so the second run starts in milliseconds to a few seconds. Warm ahead of training with `raywarp warmup --rich` or `Renderer.warm` at your run's world count, cameras, and resolution ([first frame](performance.md#first-frame-warmup-caches-and-warm-starts)).

- On the CPU, kernels compile once (tens of seconds), then load from `~/.cache/warp`.
- A large USD stage spends its first load parsing. Its `.rayw` binary cache is saved automatically (`cache=True`, the default); `raywarp prepare` or `rw.formats.usd.bake` builds it ahead of time.
- Make sure `RAYWARP_CACHE_DIR` is not set to an empty string (empty disables caching).
- A stage on a network or bucket mount (FUSE, NFS) pays a round trip for every file the loader opens or checks: thousands for a production set. Copy the stage to local disk first, or load a prepared cache with `verify="source"` (it checks the stage file only, not every file the scene came from).

## Out of memory

**Cause.** GPU memory grows with `worlds × cameras × pixels × outputs`, plus scene textures.

**Fix.**

- Request only the outputs you read: unrequested outputs are not allocated. Use `dtype="float16"` on float outputs and `ColorOutput(channels=3)` where alpha is not needed.
- Cap texture size: `rw.SceneOptions(textures=TextureStorage(max_size=512))` ([texture storage](settings.md#store-textures-in-less-gpu-memory)). The default caps at 1024 px and uses HW BC1/4/5/7 block compression on CUDA (`compression="auto"`).
- Render fewer worlds per renderer, or one renderer per GPU.
- Lower the GI probe budget, `gi.max_probes` (default 32768), or turn GI off for open scenes.
- `CameraSpec(outputs=...)` saves time, not memory: buffers stay `(nworld, ncam, H, W)`.

## It looks different from Isaac Sim / Blender / MuJoCo

**Isaac Sim / Omniverse RTX.** Use the RTX look recipe ([settings](settings.md#recipes)) for RTX's ACES curve and glass shadows. `rw.formats.usd.settings(stage)` maps a stage's authored RTX settings ([USD stages](settings.md#usd-stages)). Kit-saved lights use RTX's legacy units ([USD light dialects](scenes.md#usd-light-dialects)).

**Blender, Mitsuba, and other path tracers.** Raywarp is a real-time ray tracer, not a path tracer ([why](#why-ray-tracing-and-not-rasterisation-or-path-tracing)). `RenderSettings.quality()` (AgX + TAA-16 + sun-shadowed reflections + contact AO) or the reference recipe is the closest comparison. Keep GI on for interiors.

**MuJoCo.** A geom with a material and a non-default `rgba` shows the `rgba` (MuJoCo's rule). MuJoCo's classic lights are display-relative, calibrated for `Lighting.ev100` (14.97). Shininess 0.5 is roughness 0.5: no mirror reflection ([how MuJoCo lights are read](scenes.md#how-each-formats-lights-are-read)).

### Newton colors look darker than the MuJoCo adapter's

Newton defines `shape_color` as sRGB, but its MJCF importer stores MuJoCo's linear `rgba` unchanged. So an MJCF loaded through Newton renders its colors sRGB-decoded (darker). The Newton adapter follows Newton to match Newton's own sensor.

### The GPU and CPU images differ slightly

They are within a few 1/255 per channel (63+ dB PSNR). Fast-math and fused-multiply-add change the last bits, which can flip an edge pixel (a depth or segmentation tie on a box edge). The regression suite keeps references per platform for that reason.

## Textures are missing / a material looks wrong

Print the load report: `host.report` for USD, glTF, and host scenes ([load report](scenes.md#the-load-report)). It counts every dropped or approximated attribute, with the first prim path that hit it. Common causes:

- a texture path that does not resolve (`DomeLight.texture:file.unresolved`, …);
- an MDL module that was not downloaded beside the stage;
- a UV set beyond the supported 4 sets (`0..3`).

`surfaces.textures="auto"` turns textures on only when a material binds one. In MuJoCo, a geom with a material and a non-default `rgba` shows the `rgba` (MuJoCo's rule).

## A change did not take effect

- **`RenderSettings` is frozen.** `replace` returns a new value. Pass it to a new `Renderer`, or call `r.update_settings(**changes)`.
- **Per-world tables win.** Once a field is declared in `PerWorld`, its table wins over the MuJoCo model's array: `m.geom_rgba` changes no longer show for that field.
- **Live vs read once (MuJoCo).** The arrays of `mjw.Model` (geom colors, sizes, material ids, light poses, camera tables) are re-read every frame. What MuJoCo Warp does not hold (material metallic / roughness, light intensity / range / bulb radius, textures) is read from `mjm` once. Rebuild the scene after changing those, or declare them per world.
- **Baked structures.** The light grid, LightBVH, and SVOPP GI probes are built on the first render.
  - Dynamic lights refit `LightBVH` in place on the GPU with zero host syncs; lights outside a cached light grid fall back cleanly in the same frame (`r.rebuild_light_grid()` restores culling; `PerWorld(dynamic_lights=[...])` declares a known movable subset).
  - For 64+ world lighting or sky DR, enable Linear Basis GI (`gi.basis=True`) for exact multi-bounce updates with **0 relight rays per frame**; call `r.reset_worlds(ids)` on episode resets to clear temporal state cleanly.
  - After changing what the probes saw (`lighting.area_lights`, `lighting.emissive_lights`, envmap intensity, …), call `r.rebuild_gi()`. `update_settings` re-bakes automatically for GI fields themselves.
  - Shared scenery is static: moving it by hand raises. Moving shared walls needs refreshed bakes.
  - Instances that move or change per world never block the light grid's rays (only their shadow rays).
- **Per-world alpha.** Written without `PerWorld(alpha=True)` it renders opaque: colors are RGB tints by default. Hide instances with `PerWorld(visible=[...])`.
- `r.features` holds the resolved feature set serving the current renderer.

## `StaleBinding`

`RenderGraph.launch` checks that it reads the captured arrays. It raises when you:

- pass another simulator state (Newton swaps `state_0` / `state_1` every substep: capture an even number of substeps);
- re-bind outputs;
- change the renderer (`update_settings`, `set_camera_rays`, a new per-world table).

Capture again after such a change.

## OptiX errors

There is no silent fallback. `performance.traversal="optix"` raises when:

- the driver does not serve OptiX 9.0 (R580 or newer);
- the bundled OptiX headers are missing (reinstall raywarp);
- the scene has geometry OptiX does not trace (dim-1 flex segments).

`"auto"` (the default) raises on an RT-core GPU where OptiX cannot run. Elsewhere it picks Software BVH (CPU, A100, H100, H200). Set `performance.traversal="software"` to run without OptiX; the images match.

<a id="why-do-soft-shadows-look-dotted"></a>

## Soft shadows look dotted

Along a soft shadow's edge, the light is partly visible. Each shadow ray samples one point on the light. At low sample counts, neighbouring pixels estimate different visible fractions: grain. Glossy reflections and antialiasing can add their own noise.

To reduce grain, enable `aa.mode="taa"` (default in `BALANCED` and `QUALITY`), raise `shadows.samples`, or enable the soft area-shadow pass (`shadows.area_rays`). `shadows.samples` adds shadow rays at the shaded surface only, without re-tracing the camera ray.

## Why ray tracing (and not rasterisation or path tracing)?

**What Raywarp is:** a batched real-time ray tracer, not an offline path tracer and not a rasteriser.

- Every pixel traces a camera ray (more with AA), shades the hit with OpenPBR 1.1.1, and casts shadow rays to the selected lights.
- LTC approximates area lights. Image-based lighting, single-bounce reflections, and SVOPP irradiance probe GI approximate indirect light.
- More samples (the reference recipe) converge these approximations; they do not turn it into a recursive path tracer.

**Why rays fit many-world rendering:**

- One shared, instanced BVH / OptiX IAS serves every world and camera. A step refits it once with no per-view setup.
- One launch renders every `(world, camera, pixel)`. A rasteriser re-processes every triangle for each view.
- Depth, segmentation, shadows, and reflections come from the same rays: no shadow-map or G-buffer pass per view and per light.
- Cost is nearly flat in triangle count (OptiX: 0.53 → 0.66 ms from 10k to 10M triangles).

**What research and industry use:**

| system | approach |
| --- | --- |
| bps3d (Shacklett et al., ICLR 2021) | Vulkan raster, the batch as one tiled frame |
| Madrona batch renderer (SIGGRAPH Asia 2024) | raster and a software ray tracer; the ray tracer wins beyond a few views on dense scenes |
| MuJoCo Playground / MuJoCo Warp, Newton `SensorCamera` | software ray tracers |
| Isaac Lab `TiledCamera` | Omniverse RTX, hardware ray tracing with a large fixed cost per step |
| ManiSkill3 / SAPIEN, Habitat, Genesis, PyBatchRender | GL / Vulkan rasterisers; ray-traced modes render one environment at a time |

The field moved from raster batching (bps3d) to ray tracing (Madrona, MJWarp, Newton).

**Measured** on one RTX PRO 6000 against MuJoCo's OpenGL rasteriser (EGL on the GPU), in camera-frames/s:

| scene | cameras × res | ours unlit | ours `FAST` | MuJoCo EGL (no readback) |
| --- | --- | ---: | ---: | ---: |
| Unitree G1 (393k triangles) | 1 × 1024² | 8.3k | 5.6k | 3.2k |
| Unitree G1 | 256 × 512² | 110k | 43.7k | 3.7k |
| Unitree G1 | 256 × 1024² | 30.7k | 12.1k | 3.2k |
| ALOHA clutter (1.19M triangles) | 256 × 1024² | 18.3k | 5.8k | 0.59k |

The rasteriser draws one view at a time. Eight processes sharing the GPU give at most 1.3× one; on ALOHA it stays near 660 views/s. See [Benchmark](benchmark.md#comparison-with-other-batch-renderers) for comparisons with MuJoCo Warp, Newton, Madrona, and ManiSkill3.

**Where a rasteriser still wins:** one camera at very high resolution (2048² and up) on a low-poly scene, where fill rate dominates over per-view setup.

## See also

- [Scenes](scenes.md): lights, environments, materials, and the load report
- [Settings](settings.md): `FAST`, `BALANCED`, `QUALITY`, every field, and recipes
- [Performance and kernels](performance.md): split-PTX architecture, `raywarp warmup`, and speed
