# Deferred Work & Restart Blueprint

In short: two Wave-3 research tracks (`W3-2` SmartImposter / Blackwell OptiX 9.0 CLAS / Distance Mesh LODs and `W3-1B` `V4b` Half-Res Secondary) were prototype-verified on RTX PRO 6000 (`sm_120`) and L4 (`sm_89`) and intentionally deferred rather than merged into `core-refactor` — while OptiX 9.0 SER, `idTech 8` specular probe refit, and `V4a` half-res primary KPCN+TSR were benchmarked and explicitly ruled out. This page records exact commits, verified measurements, ruled-out dead ends, and concrete resume steps.

---

## 1. `W3-2`: Parallax Hemi-Octahedral `SmartImposter`, Blackwell OptiX 9.0 CLAS & Locked-Border Distance Mesh LODs

- **Reference commit:** `a9372aade` (branch `subagent-W3-2-SmartImposter--LOD-CLAS---SER-Engineer-self-472b5b1d`, off `core-refactor`)
- **Hardware verified:** NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`, 95 GiB VRAM, Driver `620.73.04`, CUDA `13.4`, OptiX `9.0.0` ABI `105`, Warp `1.18.0`) at `1920×1080`
- **Status:** Deferred as opt-in scene/geometry infrastructure pending `.rayw` offline baking, SAH meshlet clustering, and BC3/BC5 atlas compression.

### What worked (verified measurements)

| Component | Key files on `a9372aade` | Verified RTX PRO 6000 (`sm_120`) result | Caveats |
| --- | --- | --- | --- |
| **1. `SmartImposter`** (Parallax Hemi-Octahedral Foliage) | `raywarp/scene/impostor.py`, `raywarp/core/trace/impostor.py` | `171–187 ms/species` GPU bake (`12×12` hemi-octahedral atlas, `128×128`/tile, 3×3 SSAA, 8-ray canopy AO); **`3.6×` smaller BVH VRAM** at 500k trees (`47.5` vs `169.2 MiB`); `596 FPS` (`1.68 ms`) stochastic `w^4` / `391 FPS` (`2.56 ms`) hybrid (`<48 m` real mesh, `39.3 dB` close); **`O(1)` per-tree trace cost** (`283 KB` PTX, `0 .local / 0 call.uni`). | Slower than fixed-function hardware triangle RT (`0.46 ms` / `2,167 FPS`) on opaque low-poly instanced meshes (`1k–7k` tris). Wins specifically on dense alpha-cutout leaf-card forests, high-poly hero trees (`>50k` tris), and million-tree UAV landscapes. Uncompressed atlas is `27 MiB/species` (`~4.5 MiB` with BC3/BC5). |
| **2A. Blackwell OptiX 9.0 CLAS** (`optixClusterAccelBuild`) | `raywarp/core/trace/optix/api.py`, `context.py`, `clas.py` | Verified live (`OPTIX_DEVICE_PROPERTY_CLUSTER_ACCEL=True`, ABI `105`, `58 KB` PTX, `0 .local / 0 call.uni`). On 2.39M-tri CAD: **`2.8×–3.0×` faster GPU build** (`1.41–1.48 ms` vs `4.22 ms` compacted GAS), **`1.31×–1.81×` less VRAM** (`39.8 MiB` lossless `99.0 dB` / `28.9 MiB` `trunc8` `52.3 dB` vs `52.3 MiB` compacted / `140.9 MiB` uncompacted), **`0.43 ms` dynamic 50% cluster-LOD GAS rebuild**. On 4.21M-tri Bistro: `2.67–3.07 ms` build vs `7.82 ms`, `61.2–87.2 MiB` vs `95.9 MiB`. | Blackwell (`sm_120+`) + OptiX 9.0+ only (needs standard GAS fallback on Ada/Ampere). Trace speed is highly sensitive to cluster spatial tightness: simple Morton centroid sorting gave `0.30 ms` vs `0.22 ms` on uniform CAD, but `1.71 ms` vs `0.39 ms` (`4.3×` slower) on multi-scale Bistro due to loose overlapping cluster AABBs. |
| **2B. Locked-Border Distance Mesh LODs** | `raywarp/scene/build/lod.py` | Works on **every GPU and CPU**. Watertight boundary locking prevents cracks across parts (`38.6 dB`, `MAE=0.0011` at `49.5%` active tris); **`4,590–4,688 FPS`** (slightly faster than LOD0 `4,498 FPS`); VRAM drops to `17.5 / 6.4 / 2.0 MiB` for LOD1–3 on 2.39M-tri CAD. | Discrete LOD switches need hysteresis or dithered cross-fade; offline simplification (`3.4 s` CPU for 2.4M tris) belongs in `.rayw` asset baking. |

### Already ruled out on `W3-2` (do not retry on the current inline architecture)

1. **OptiX 9.0 Shader Execution Reordering (`optixReorder` / SER) in inline rich raygen:**
   - Uncollided 4-scene ABBA (`workshop_15mat`, `polyhaven_apartment`, `blender_classroom`, `bistro` at `1920×1080`) **regressed `-6%` to `-21%`**: `SER_mat` (10-bit post-primary) dropped `-10.3%` to `-20.9%` on `fast_refl`; `SER_refl` (2-bit pre-reflection) dropped `-6.1%` on `fast_refl` and **`-12.9%` to `-17.1%`** on `fast_glass`.
   - *Why:* primary rays are already `8×4` tile-coherent (shuffling breaks `2×2` quad MIP & L1/L2 locality), Raywarp uses bound-folded inline PBR rather than indirect SBT hit/callable shader tables, and migrating `80–128` live registers across lanes stalls warps. Revisit SER *only* if Raywarp ever introduces true multi-bounce path tracing with divergent SBT callable material graphs.
2. **`idTech 8` SVOPP Specular Probe Refit:**
   - Uncollided 4-scene ABBA **degraded visual quality across all 4 scenes** (`27.1–34.8 dB` vs `37.0–52.0 dB` for Raywarp's existing N-Cube + directional prefiltered IBL fallback) with zero FPS gain.
   - *Why:* Raywarp's `_rich_lobe_ambient_bounce` already samples directional prefiltered sky IBL along `R = reflect(-V, N)` and uses the 6-axis Ambient Cube strictly for hemisphere sky visibility and diffuse bounce. Re-evaluating the cosine-convolved irradiance cube along `r_dom` double-counts window sky visibility on grazing angles. True directional specular probe refit requires radiance-storing directional probes (spherical harmonics / radiance cache), not irradiance cubes. Meanwhile, lowering `reflections.max_roughness` from `0.50` to `0.25` with the existing fallback already gives `+16%–18%` FPS at `40.6–52.0 dB`.

### Next steps to pick up `W3-2`

1. Rebase or cherry-pick `a9372aade` onto `core-refactor` (confirming `tests/contracts/test_optix_abi.py` stays byte-exact against OptiX 9.0 ABI `105`).
2. Replace the prototype NumPy Morton clusterizer in `clas.py` with a SAH-bounded / `meshoptimizer` meshlet partitioner (fixing the multi-scale Bistro cluster-AABB overlap so CLAS trace matches or beats standard compacted GAS).
3. Bake Distance Mesh LOD chains and CLAS cluster buffers offline into `.rayw` (`raywarp prepare`) with automatic GPU capability fallback (`OPTIX_DEVICE_PROPERTY_CLUSTER_ACCEL` -> standard GAS).
4. Add BC3/BC5 hardware block compression for `SmartImposter` atlases (`~6×` smaller VRAM) and wire opt-in foliage archetype flags + hybrid near-mesh switching into `SceneBuilder` / `Renderer`.

---

## 2. `W3-1B`: `V4b` Half-Res Secondary (Full-Res Primary + Half-Res Reflections/Shadows/GI)

- **Reference commit:** `0010345ab` (branch `subagent-W3-1B-Joint-KPCN-TSR--V4a----Half-Res-Secondary--V4b--Engineer-self-80ca730d`, off `core-refactor`)
- **Hardware verified:** NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 95 GiB) and NVIDIA L4 Ada Lovelace (`sm_89`, 23 GiB)
- **Status:** `V4a` explicitly reverted; `V4b` (`post.half_res_secondary: "off" | "bilateral" | "kpcn"`) deferred in favor of Wave-3's full-res optimizations (`W3-4A/B/C`) + opt-in Neural TSR (`W3-1A`).

### Why `V4a` was reverted (do not revisit as-is)

- `V4a` (6,632 B FP16 Demodulated 3-Bank KPCN + Recurrent TSR at `0.5×→1.0×` primary resolution) passed bit-level PyTorch↔Warp CUDA parity (`1.71e-8` sRGB L1) and `0 B .local` PTX, **but failed on quality, VRAM, and light-scene speed**:
  - Lost **`-6` to `-15 dB`** on Frame-0/1 RL reset sharpness (`13.41–47.60 dB` vs `26.38–53.61 dB` for `V4b`), producing blocky `2×2` mullions and speckled reflections.
  - Consumed **`2.67×` VRAM** (`9.91 GiB` vs `3.71 GiB` native / `5.25 GiB` `V4b` at `64w×1024²`).
  - Regressed speed (`0.48×–0.58×`) on lightweight scenes (`kitchen`, `material_grid`) due to Wavefront + SVGF queue overhead.

### What worked in `V4b` and why it was deferred

- **Architecture (`0010345ab`):** `Alan Wake 2`-style three-pass opt-in pipeline on a lazy OptiX module `raywarp_optix_thin_fast_v4b` (`0 B .local` PTX, `0` host syncs, CUDA-graph safe, `RichLaunchParams` unchanged at `7,792 B`):
  1. `__raygen__fast_v4b_primary`: traces 100% full-resolution (`W × H`) primary rays, textures, diffuse GI, and unshadowed direct BRDF with 0 shadow/reflection rays (`max_regs = 80/96`), packing compact guidance metadata (`24 B/px`).
  2. `__raygen__fast_v4b_secondary`: traces `4×` fewer threads (`ceil(W/2) × ceil(H/2)`) for multi-sample soft shadows and glossy/clearcoat reflections.
  3. `raywarp/core/post/denoise/half_res_secondary.py`: pure-Warp 3×3 bilateral (`0 B`) or scratch-trained `1,416 B` FP16 Micro-KPCN (`16 → 24 → 12`, `6.57e-9` PyTorch↔Warp parity, `+0.71 dB` held-out / `+0.95 dB` glossy over bilateral).
- **Verified ABBA gains (against pre-Wave-3 `QUALITY s=4`):**
  - **RTX PRO 6000 (`sm_120`, 1080p):** `1.57×–1.75×` on `QUALITY` (`polyhaven_apartment` `6.25 → 3.57 ms`, `mujoco_lab` `5.16 → 3.29 ms`), `1.13×–1.30×` on `BALANCED`.
  - **L4 (`sm_89`):** `1.81×–3.73×` on heavy 1080p `QUALITY` scenes; **`2.08×` (`82.5 → 171.4 FPS`)** on `64w×1024² QUALITY` RL (`v4b_bilateral`) and **`1.90×`** (`v4b_kpcn`), matching or beating Native 1-SPP Frame-0 sharpness (`26.38–53.61 dB`).
- **Why deferred after Wave-3:**
  - Wave-3's full-res optimizations (`W3-4A` compacted 2-pass reflections `1.25–1.43×`, `W3-4B` fused TAA+Display + `HDR_SQRT16` `-768 MB`, `W3-4C` `QUALITY s=2+pen` `1.21–1.52×` + `12 B/px` penumbra + opt-in `shadows.temporal_compaction` `1.35–2.18×`) plus opt-in `W3-1A` Neural TSR (`2.84×` & `-655 MB` VRAM) already delivered equal or larger speedups *without* `V4b`'s `+24 B/px` guidance VRAM (`+1.54 GiB` at `64w×1024²`, `+3.0 GiB` at `128w×1024²`) or maintaining an extra `3.86 MB` OptiX PTX module.

### When to revisit `V4b` & next steps

- **Best fit:** heavy multi-sample secondary workloads (`shadows.samples >= 4`, glossy multi-bounce, or future path-traced secondary GI) on mid-range/edge GPUs (L4, RTX 4090, Jetson) or single-world lookdev where Frame-0 primary silhouette/text sharpness is mandatory (making `0.5×` primary TSR undesirable) and `+24 B/px` VRAM fits comfortably.
- **Resume steps:**
  1. Rebase `0010345ab` onto post-Wave-3 `core-refactor` and re-benchmark ABBA against the new `W3-4A/B/C` baseline (`QUALITY s=2+pen` + compacted 2-pass reflections).
  2. Reuse Wave-3's `12 B/px` packed soft-filter buffers (`RGB9E5` + `RGB8` + `oct12|logz10|pen8|st2`) to cut `V4b`'s guidance buffer footprint from `24 B/px` down to `~12–16 B/px`.
  3. Extend `V4b` beyond opaque `rich` frames to support refractive glass and dynamic `shadows.temporal_compaction` cleanly.

---

## 3. Completed Wave-4 & Wave-5 Tracks + Remaining Future Opportunities

All four post-Wave-3 tracks **shipped** in Waves 4 & 5:

1. **Kernel Fusion, Split & ABBA Program (`K030`, `K007`, `K065`/`K047`/`K046`/`K045`/`K004`/`K055`):** `K030` 2-launch opaque-first glass split (`1.47×` sm_120 `220 FPS` / `2.08×` L4, `99.9 dB`), `K007` fused bloom turnaround (`-6.8%` to `-7.0%`, `MAE=0.0`), Wave-4B Sponza 1080p `BAL 2.812 ms (355 FPS, 1.52×)` & `QUAL 4.161 ms (240 FPS, 1.44×)`, Pre-TAA Contact AO, zero-sync GPU `LightBVH.refit`, and pinned D2H staging (`56.4 GB/s`, `30.8×` at 64 MB). (`K003` and `K036` failed ABBA and were cleanly deleted.)
2. **Cold Compile Slashing & AST-Scoped PTX Keys:** `thin_fast_glass` bound cold compile slashed `308–472 s → 1.73 s` (`-220.8 KB` PTX, all 9 OptiX PTX `0 B .local / 0 vprintf / 0 call.uni`), `thin_fast` opaque-only `-30.8%` + lazy alpha tail, `sw_fast_pbr` $2^{15} \to \le 3$ (`1.93×`), unified `wf_primary`/`wf_secondary` (`1.87×`), and AST-scoped `program_digest(scope)`.
3. **6-GPU Multi-Architecture Profiling & Tuning (`sm_75`..`sm_120`):** per-arch `max_registers` (`+19.11%` L4 Franka `FAST`, `+13.38%` L4 Sponza `BAL`, `+4.95%` RTX PRO 6000 → `15,893 img/s`) and full-L1 `SW_FAST_BLOCK_DIM = 256` (`+26.1%` H200 / `+16.4%` A100).
4. **End-to-End `Renderer(aa.scale, aa.tsr)` Wiring:** pure-Warp Neural TSR (`2,384 B` FP16) hitting `1,627 FPS` (`45.40 dB`) on `apartment` 1080p and `12,397 img/s` (`2.39×`) on Franka `512² × 512w`.

### Remaining follow-up candidates (post-Wave-5)

1. **Inline SVGF guide-buffer export from `thin_fast_refl`:** emitting `albedo`/`normal`/`depth` directly from `thin_fast_refl` would keep `QUALITY+SVGF` off the multi-kernel Wavefront fallback (~`7.4 ms` vs `9.9 ms` on `sm_120` and skipping `~3.9 min` cold Wavefront compile).
2. **`K049` FP16 Motion Vectors (`vec2h`):** halving `outputs.motion` bandwidth across `buffers.py`, `tsr.py`, and `svgf.py`.
3. **Compact / FP16 TAA history for bandwidth-limited GPUs (`L4`, `T4`):** reducing the `10.6–11.1 GB` multi-world `BALANCED`/`QUALITY` footprint on `512w × 512²`.

## See also

- [Performance and kernels](performance.md): current split-PTX tiers and Wave-3 speedups
- [Benchmark](benchmark.md): verified RTX PRO 6000, H200, and CPU numbers
- [Developer guide](DEVELOPMENT.md): architecture, standards, and testing gates
