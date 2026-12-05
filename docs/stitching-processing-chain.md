# Stitching processing chain — order of operations

**Status:** current as of flamingo-stitcher v0.10.1 (2026-08-11).
**Companion diagram:** [`stitching-processing-chain.svg`](stitching-processing-chain.svg)
This document covers **ordering only**: what runs when, and why the order is what it is.

## Why this document exists

Every option in the stitching dialog operates on the same voxels, and several of them are
*not* commutative. Destriping a downsampled tile is not the same as downsampling a destriped
one. Deconvolving after illumination fusion is not the same as deconvolving before. Flat-field
applied post-fusion corrects the wrong thing entirely.

As more restoration steps land (deconvolution now, Leonardo FUSE next), "which order?" stops
being an implementation detail and becomes a correctness question a user has to be able to
answer. This is that answer.

---

## The one chain

There is exactly **one** per-tile preprocessing function —
`StitchingPipeline._preprocess_single_tile()` — and both execution modes call it. That is
deliberate and load-bearing: the two modes once had separate copies and drifted, with the
streaming copy dropping the frame-size arguments and loading cropped tiles at the wrong
2048² default. Scrambled data, blank Imaris output. They must never diverge again.

### Per-tile chain (native resolution unless noted)

| # | Step | Function | Gated by | Frame |
|---|------|----------|----------|-------|
| 1 | Load one volume per illumination side | `load_tile_volume` → `load_raw_volume` | always | raw camera |
| 2 | **Destripe (quality)** | `destripe_volume` | `destripe and not destripe_fast` | raw camera |
| 3 | Fuse illumination sides (optionally after aligning them: `side_align.measure`, applied plane by plane) | `fuse_illumination_sides` | >1 side and not `split_illumination`; alignment: `illumination_align` | raw camera |
| 4 | Flat-field correction | `_apply_flatfield_volume` | `flat_field_correction` | raw camera |
| 5 | Depth attenuation | `correct_depth_attenuation` | `depth_attenuation` *(no GUI — see below)* | raw camera |
| 6 | **Deconvolution (quality)** | `_deconvolve_tile` | `deconvolution_enabled and not deconvolution_fast` | raw camera |
| 7 | Downsample | `downsample_volume` | `downsample_xy > 1 or downsample_z > 1` | raw camera |
| 8 | **Destripe (fast)** | `destripe_volume` | `destripe and destripe_fast` | raw camera, downsampled |
| 9 | **Deconvolution (fast)** | `_deconvolve_tile` | `deconvolution_enabled and deconvolution_fast` | raw camera, downsampled |
| 10 | Per-tile orientation | `MosaicOrientation.apply_volume_xy` | always | **→ stage frame** |

### Mosaic chain

| # | Step | Function | Gated by |
|---|------|----------|----------|
| 11 | Overlap gate | `_registration_overlap_gate` | always (refuses registration below `min_registration_overlap_frac`) |
| 11a | Registration, or stage positions | `_register_tiles` / metadata affine | `not skip_registration` |
| 11b | Per-axis shift clamp, relative to the mosaic | `_clamp_registration_shifts` + `_consensus_reference_shift` | **switched off 2026-12-02**: not called (`_unclamped_result` stands in). The pairwise bound (`_pairwise_shift_reject`) is off too. Both stay in the code. |
| 11c | Z-refinement pass | `_refine_z_shifts` | `registration_z_refine` |
| 12 | Multi-view rotation placement | `_tile_metadata_affine` → `_rotation_affine_zyx` | `multiview_fusion` |
| 13 | Border QC (diagnostic) | `_run_border_qc_streaming` | `border_qc_enabled` |
| 13a | Tile brightness matching (per-tile `a * v + b`, BigStitcher's method) | `_intensity_adjust_sims` → `intensity_adjust.py` | `intensity_adjustment` = `measure` (log only; 'Measure only' in the GUI) or `apply` ('Active' in the GUI) |
| 14 | Tile-overlap fusion | `_fuse_channel` (multiview-stitcher) | `tile_overlap_fusion`, `content_based_fusion` |
| 15 | Background zeroing | in the dask graph | `background_zero_enabled` |
| 16 | Write + pyramid | format writers | `output_format` |

---

## Why the order is what it is

**Destripe runs in the raw camera frame (step 2), before orientation (step 10).**
The underlying `filter_streaks` is axis-fixed — it removes *horizontal* stripes only. The
per-tile rot/flip in step 10 can swap which image axis the stripes run along, so destriping
after orientation would filter the wrong axis and remove nothing. The direction is *derived*
from the tile orientation, not detected from image content — see
`_resolve_destripe_direction`. This was the v0.9.5 silent-no-op bug.

**Destripe runs per illumination side, before fusion (step 2 before step 3).**
Stripe artifacts originate independently in each light-sheet path. Fusing first and
destriping the combined tile mixes two different stripe patterns, and neither gets removed
cleanly.

**Light paths are aligned inside the fusion step (step 3), after per-side destripe.**
The server images each tile with the left sheet as a full stack, then again with the right
(`WorkflowBase.cpp`), so the two are one stack-time apart and a sample that moves is imaged in
two places: Max, Mean and Content show it doubled. (Split on a mosaic gives each tile one path
whole, so there is nothing to align and the measurement is skipped; a single-FOV Split still shows
a step at the midline.) With
'Align light paths' (`illumination_align`) each tile's second path is measured against the
first on the central half of the frame (where both sheets light it), over a 128-plane window
placed on the tissue, binned 2 in XY. Each path's mean over the window is subtracted first:
it holds the camera's fixed pattern, identical in both paths, which otherwise pins the
correlation at dy = dx = 0 with any dz (runs 35-36 applied false Z shifts of 32-75 µm, one of
them to a tissue tile under Content). The shift is kept only if the band-passed cells (seam
selection's band-pass and cells r) line up at least 0.025 better with it than without it
(`side_align.MIN_R_GAIN`: false shifts gained at most 0.01, real ones at least 0.04) and clear
`registration_min_cell_r`, and only within a quarter of the window. It is applied in whole
planes and whole camera pixels, so nothing is interpolated; the merged tile stays in the first
path's frame, so tile registration, Z snapping and the tile's Z range are unchanged. Voxels the
shifted path does not cover keep the first path's values. Shifts of many planes are fine (the
window measures up to 32). Not used with Leonardo or 'Separate'.

**Flat-field runs after fusion, before downsample (step 4).**
It corrects an illumination profile of the *fused* tile at native resolution, per plane.
Applying it post-downsample would correct a profile that no longer matches the optics.

**Downsample sits between the "quality" and "fast" variants (step 7).**
This is the whole reason both variants exist:

- *Quality* (steps 2, 6) run at native resolution: correct, expensive.
- *Fast* (steps 8, 9) run after downsample: far cheaper — fewer voxels, and for
  deconvolution a smaller PSF — but lower quality, because the blur being removed was
  introduced at full resolution and the downsample has already mixed it.

Choosing "fast" is a deliberate speed/quality trade. It is not a different implementation.
Fast destripe converts the filter settings for the smaller frame (sigma divided by the XY
downsample, wavelet level lowered by log2 of it), because they are defined on the
full-resolution frame the destripe preview shows. Unconverted, the same sigma filters twice
as wide a band per 2x of downsampling.

**What the destripe settings do to the data.** The filter (pystripe dual band) splits each
plane at 'Threshold', filters the two parts with their own sigma, and blends them:
`out = f * sample_filtered + (1 - f) * background_filtered`, with
`f = sigmoid((value - threshold) / crossover)`. The background part is the image capped at
'Threshold', so it is flat wherever there is tissue.
- 'Crossover' (counts): a pixel 1x 'Crossover' above 'Threshold' keeps 73% of its own value,
  3x above keeps 95%. Large values dim the tissue toward 'Threshold' and cut its contrast.
  Threshold 110 with Crossover 900 (Ket_Trial1 run 32, 2026-10-27): tissue at 400 counts
  comes out at about 280; on a synthetic test tissue fell 30% and contrast above background
  41%. The default, 10, leaves tissue unchanged.
- 'Sigma' (camera px): a horizontal feature that runs straight for more than
  (frame size / sigma) times its own thickness is mostly removed (about 60% at that length,
  about 90% at twice it). On a 2048 px frame, 128 means 16x, 256 means 8x. Larger sigma also
  removes real horizontal edges.
- 'Wavelet level': level L reaches stripes up to about 2^L px thick; deeper levels also
  flatten broad horizontal brightness bands.
- 'Threshold' (counts): below it a pixel is filtered with the background sigma, above it
  with the foreground sigma. Set just above the background.

The dialogs open on the settings saved for the selected acquisition's microscope, because
those are what the run uses; before 0.13.20 they showed the last values edited in the
window, while the run silently used the microscope's saved set.

**Orientation is per tile, not per mosaic (step 10).**
Each tile's pixels must be aligned to the stage axes *before* placement. Rotating the
finished mosaic cannot fix tiles that don't connect. This was the v0.8.13 finding — the
whole-mosaic approach was wrong.

**Tile-overlap fusion is not illumination fusion (step 14 vs step 3).**
Two distinct controls that are easy to confuse:
- `illumination_fusion` (`max` / `mean` / `split` / `blend` / `content` / `leonardo`) combines the **left/right light-sheet
  paths of one tile**.
- `tile_overlap_fusion` (`max` / `blend` / `brightest`) combines **adjacent tiles** where
  they overlap.

---

## The three stitching modes

All three share the entire chain above. They differ only where noted.

### 1. Multi-Acquisition — `StitchingDialog`

The default. Folder-per-tile discovery (`discover_tiles`), and a batch queue so several
acquisitions run back to back. Everything above applies unchanged.

### 2. Single Workflow — `NativeStitchingDialog`

Subclass of the above. **Only** `_discover_tiles_for_path` changes — it uses
`discover_flat_tiles`, which scans a flat directory of `.raw` files with integer tile
indices (`X000_Y000`) instead of a subfolder per tile. The processing chain is identical.

### 3. Multi-View — `MultiViewStitchingDialog`

Subclass of the base dialog with the same folder-per-tile discovery. Forces
`multiview_fusion = True` and exposes the rotation controls. The only chain difference is
**step 12**: tiles carrying a non-zero rotation-stage angle get a rotation affine about the
vertical Y axis baked into their placement transform, so several angles fuse into one frame.

> ⚠ The rotation sign and centre conventions are validated on synthetic data but **not
> confirmed on the instrument**. Verify with a two-angle test acquisition and flip
> `rotation_sign` if the views come out mirrored.

---

## Execution mode — orthogonal to all of the above

**In-memory** vs **streaming** is chosen by `estimate_memory_usage` (or forced by
`streaming_mode`). It changes *where tiles live*, never what is done to them:

- **In-memory** — all preprocessed tiles held in RAM, then fused.
- **Streaming** — each tile preprocessed once and spilled to a per-tile memmap under
  `.stitch_tmp/<run>/` (one folder per run from 0.14.0); fusion reads chunks from
  those files.

`split_illumination` forces streaming, because the split path is only implemented in the
streaming fuse loop.

### Preprocess passes

A run makes **one pass per output unit**, plus possibly one for registration or QC. Watch
this — it is the single biggest driver of runtime:

| Configuration | Passes over every tile |
|---|---|
| Registration on, sides fused | 1 (registration spill is reused for fusion) |
| Registration skipped, QC off, sides fused | 1 |
| Registration skipped, QC on, sides fused | 1 (QC spill reused) |
| Registration skipped, QC on, **sides separate** | **2** (QC spill = first side, reused) |
| *(before v0.9.15)* same, sides separate | 3 — QC's fused spill matched no unit and was discarded |

---

## Performance characteristics worth knowing

**Destriping dominates.** On a 98-tile, 1600-plane, 1024² run it was ~97% of per-tile
preprocessing time (~740 s of ~762 s).

**Destriping does not parallelise.** Measured ~1.5× on 1024² planes, flat past two workers,
with processes no better than threads — it is allocation/memory bound, not CPU bound. So
running *several tiles at once* actively hurts: one tile on 24 threads managed 25.6 planes/s
while four tiles on 6 threads each managed 8.4 in aggregate. Since v0.9.13,
`_pick_preprocess_workers` returns 1 whenever destriping is on. Compare the **aggregate**
throughput line, never the per-tile rate.

---

## Option status

| Option | Config field | Status |
|---|---|---|
| Illumination fusion (max/mean/split/blend/content) | `illumination_fusion` | Shipped. `max` keeps the brighter side, so on a scattering sample it prefers bright out-of-focus blur over the in-focus signal; `content` weights each side by local high-frequency energy (two Gaussian filters per plane); `mean` averages the sides |
| Low-end illumination side | `illumination_low_side` | Shipped, per microscope (Options tab). Split and Blend refuse to run while it is -1. A backward value fails silently: each tile keeps the far, blurred half of each sheet and the output still looks smooth, which is why the run checks the value against the data and stops on a confident contradiction. On n7 it is 1 |
| Split illumination | `split_illumination` | Shipped (forces streaming). GUI 'Illum. fusion' = 'Separate (keep light paths)': each side is stitched on its own and written as its own output channel (`Channel_<ch>_I0`, `Channel_<ch>_I1`), doubling the channel count, so a per-side artifact can be told apart from one introduced by fusing |
| Flat-field (BaSiCPy) | `flat_field_correction` | Shipped — runs in an isolated env |
| Destripe (pystripe) | `destripe`, `destripe_fast` | Shipped — vendored `_pystripe_core`. The 'Wavelet' box accepts any PyWavelets wavelet name, not only the listed ones |
| Downsample | `downsample_xy`, `downsample_z` | Shipped. Factors XY 1/2/4/8/16/32, Z 1/2/4/8/16. GUI `iso` picks, per acquisition from its own Z step, the pair whose output voxel is closest to cubic; ties go to less data loss (smaller XY x Z). At 0.406 µm pixels: Z 0.5 µm gives 1x/1x, 1.0 µm 2x/1x, 2.5 µm 8x/1x (3.25 x 2.50 µm), 5.0 µm 16x/1x (6.50 x 5.00 µm) |
| Per-tile orientation | `tile_orientation` | Shipped — per microscope, remembered. 'Orientation Preview…' builds its 8 candidate mosaics from the per-tile `*_MP.tif` maximum projections the microscope writes |
| Skip registration | `skip_registration` | Shipped. **Check this first when tiles do not line up** — with it on, placement is stage metadata alone and no correction is attempted |
| Registration report | `registration_report_enabled` | Shipped, ON by default — per-tile and per-seam CSVs + text next to `stitching_configuration.json` |
| Registration map | `registration_map_enabled` | ON by default — `<name>_registration_map.png` beside the report: the microscope's per-tile `*_MP.tif` projections placed exactly as fused, each tile tinted by its Z correction (blue at the run's most negative dz, white at 0, orange at its most positive; opacity grows with |dz|) and labelled with its grid name, dz and how it was placed (carried, clamped), each overlap filled by registration's verdict (agrees / dropped by the solve / below quality / empty) with its quality and, for links the solve did not use, the largest disagreement (measured minus placed, e.g. `Δy -52`). A red X marks every link the solve did not use (dropped, below quality, beyond the bound). A dashed line runs along any row or column join held by one link (red) or by under half of its measured links (amber); the legend lists every join with links kept / measured and its disagreement range. Tile size is set from the label text so it stays legible. CLI `--no-registration-map` |
| Min-overlap registration gate | `min_registration_overlap_frac` | Shipped (5%). Below it, registration is refused rather than attempted: phase correlation on a sliver returns a confident wrong shift |
| Minimum tile structure | `min_tile_structure` | Shipped (0.15). The score is texture relative to noise, so bright featureless agarose scores the same as empty air (about 0.09) and an intensity threshold cannot do this job; real structure crosses it at a contrast-to-noise ratio near 1 (calibration table in `tile_content.py`). The same threshold decides which seams the empty-overlap gate skips and which Z sub-range of each stack registration runs on |
| Empty-overlap seam gate | `registration_seam_content_gate` | Shipped, on. Phase correlation on an empty shared strip does not fail loudly; it returns a confident peak drawn from noise. The gate is not applied when it would leave no seams at all (the log says so) |
| Seam quality threshold | `quality_threshold` | Shipped (0.4). The score is a Spearman rank correlation over the overlap. It stays high when an elongated structure slides along its own axis, which is why the shift bounds exist |
| Lateral shift bound | `max_registration_shift_um` | **Switched off 2026-12-02: kept in the code, not called.** Shipped. 0 = Auto: the narrowest measured tile overlap width, or 10% of the frame when no overlap is measurable. Never below 2 registration pixels |
| Axial shift bound | `max_registration_shift_z_um` | **Switched off 2026-12-02: kept in the code, not called.** On the 2026-11-30 Ket run the 25 µm auto Z bound dropped four Y001|Y000 seams that agreed (Z 25.1, 30.2, 30.2, 35.2 µm; cells r 0.59 to 0.65), leaving the bottom row unconnected. Shipped. Separate from the lateral bound — an XY mosaic has no Z overlap to derive one from. 0 = Auto: the largest of 8 Z steps, 25 µm and 2.5% of the stack depth, capped at 25% of the depth, and never below 2 binned registration Z steps |
| Shift bound reference | — | **Switched off 2026-12-02: kept in the code, not called.** Shipped. Bounds are applied to a tile's disagreement with the mosaic's median correction, not to its displacement from the stage position: a shared offset opens no seam |
| Seam shift choice | `registration_seam_choice`, `registration_min_cell_r` | Shipped 0.13.15, default `cells`: of the shifts one correlation peak stands for (sign flips, overlap-width wraps), keep the one whose band-passed (2-8 µm XY, 5-15 µm Z) overlaps correlate best, instead of multiview-stitcher's SSIM. Seams whose best `cells r` is under 0.1 are dropped before the solve. Falls back to SSIM when the registration voxel is coarser than 8.4 µm XY (checked on four Ket_Trial1 seams at 2.1, 4.19, 6.29 and 8.38 µm, 2026-11-04; was 4 µm until 0.13.24, which sent XY 4x runs to SSIM). Measured ~10x faster per seam, 100 vs 107 B per compared voxel. YAML `registration.seam_choice` / `min_cell_r`; no GUI control yet |
| Phase-correlation upsampling | `registration_upsample_factor` | Shipped; GUI **Peak refinement**. 0 = leave multiview-stitcher's default, which is **2 for 3-D** (~half a binned voxel): at a 10 µm Z spacing every seam's Z moved in 5 µm steps. 10 resolves 1 µm; measured 1.07-1.18x registration time and no extra memory |
| Global-solve tolerance | `global_opt_abs_tol` | Shipped; GUI **Solve tolerance** (registration px; the log and the dialog give µm). Seams disagreeing with the placement by more are pruned. Higher keeps more seams and averages their disagreement. Too low can leave a row held by one seam: on one 2026-10-18 run the bottom row kept 1 of 4 Y-seams, all of which had passed the quality threshold |
| Global-solve model | `registration_solve_transform` | Shipped, **experimental**, off: GUI **Solve model** = Shift + rotation (rigid). Rotations are inferred from where neighbours' overlaps sit; clamp, carry, Z snap and the report work on each tile's CENTRE shift and the rotation goes back on afterwards. Clamped tiles stay shift-only. From 0.13.16 carried tiles follow their neighbours' rotation (each neighbour's whole transform applied to the tile's stage position, averaged); before, they were shift-only at the neighbours' mean shift, 20-40 µm out on Ket_Trial1's rotated rows. Not yet validated across datasets |
| Registration Z spacing | `registration_z_spacing_um` | Shipped (20 µm; 0 = every plane). A physical spacing: planes are averaged in groups of round(spacing / the acquisition's Z voxel), so it means the same at any Z step. Sets the Z precision floor (about half the spacing per seam). Time and RAM scale with the planes compared, and the dialog's cost line, memory estimate and queue time include it. Older configs' `registration_binning.z` is read as N x 10 µm |
| Registration binning XY | `registration_binning` | Shipped (4x). A ceiling applied after the XY downsample: the run lowers it so the downsampled tile overlap keeps at least `REGISTRATION_OVERLAP_TARGET_PX` (32) px, and logs the value used. X and Y share one value because a lateral peak comes from one joint correlation, so binning them differently buys nothing |
| Z refinement pass | `registration_z_refine` | Shipped, opt-in — a second pairwise pass on every plane (XY binned 4x, Z unbinned, peak refined to a tenth of a plane) that keeps only its Z result; costed in the estimates |
| Z snap | `registration_z_snap_to_plane` | Shipped, on. Rounds every tile's Z placement to the output plane grid, so no plane is interpolated from two acquired planes (fusion interpolates linearly). Measured on a single-bright-plane phantom at a 10 µm step: a 0.96 µm shift keeps 91% of the peak and bleeds 12% into the next plane, 2.72 µm keeps 73%, half a plane 51%; a whole-plane shift is exact. Costs at most half a plane of placement accuracy |
| Tile-overlap fusion | `tile_overlap_fusion` | Shipped |
| Content-based blending | `content_based_fusion` | Shipped. Preibisch-style local-variance weights (as in BigStitcher), multiview-stitcher `content_based` with its defaults sigma_1 = 5, sigma_2 = 11. Only shapes Blend: with Maximum or Brightest tile it is ignored, and the GUI grays it out. Adds two Gaussian filters per output chunk on float32, so fusion becomes CPU-bound; one 66-tile TB-scale run fused in hours instead of about 10 min (a single observation, not a benchmark) |
| Blend width | `blending_width_overlap_fraction` | Default 1.0: Blend cross-fades over the whole tile overlap MEASURED from the stage positions in X/Y (0.5 = its middle half, 0 = the fixed `blending_widths`); Z keeps `blending_widths["z"]`. GUI: the fade list beside Tile overlap; CLI `--blend-width-overlap`. Logged as `Blend width: X ... µm (1 x the measured ... µm overlap)`. On Ket_Trial1 the measured overlap was 214 µm, so the fixed 100 µm fade used about half of it |
| Tile brightness matching (was 'Intensity adjustment') | `intensity_adjustment` + `intensity_adjust_*` | Shipped, off by default. A port of BigStitcher's Intensity Adjustment, checked stage by stage against BigStitcher's own code (`tools/bigstitcher_intensity/`). Fits `output = a * input + b` per tile from the intensities overlapping tiles share, after registration and before tile-overlap fusion. **Measure only** logs every tile's `a` and `b` and fuses unchanged. Parameters and defaults are BigStitcher's, set per microscope in the Options tab. Like BigStitcher it uses every shared voxel, background included, and works on the tiles after the two illumination sides were merged, so it does not match one side against the other. From 0.13.15 **Keep the input brightness range** (on by default) divides out the scale and offset every tile shares after the fit: BigStitcher's fit scales all tiles down together on noisy overlaps (a = 0.3-0.5 on n7, 2026-10-22, turning raw 100-170 into ~40-80), which BigStitcher hides by rescaling at export and we would write straight to uint16. Seams match exactly as fitted; the median tile stays as acquired. The shared scale sinks because each tile's scale is a least-squares slope, and noise in its own values biases that slope low (regression dilution), every tile alike, with no tile held at a = 1. Thinning keeps exactly `intensity_adjust_max_matches - 1` samples per tile pair, drawn with BigStitcher's fixed Java RNG seed (344), so a run repeats |
| Background zeroing | `background_zero_enabled` | Shipped |
| Border QC | `border_qc_enabled` | Shipped (diagnostic only). Its seam-alignment search is bounded by `border_qc_max_shift_px` (default 8); a shift AT the limit is a floor, not a measurement, and the report says so since v0.9.17 |
| Deconvolution | `deconvolution_enabled` | Shipped, GPU Richardson-Lucy |
| Multi-view rotation | `multiview_fusion` | Shipped, **rig validation pending** |
| Depth attenuation | `depth_attenuation` | **Backend + CLI only — no GUI.** Removed 2026-04-23 as geometry-unaware (wrong axis for TSPIM). Decide: delete or redesign. |
| Leonardo FUSE | `illumination_fusion = "leonardo"` | **Partial** — accepted as a value; the isolated-env integration is not finished |
| Interest-point registration | — | **Planned** — design only. `registration_seams.csv` is the measurement that would justify starting it: many `below_quality` seams on textured data is the signal |
| Global tile-position optimisation | — | **Planned** |

---

## Where to add a new processing step

Decide these three things, in this order:

1. **Which frame does it need?** Raw camera (before step 10) or stage-aligned (after)?
   Anything axis-sensitive — like destriping — must state this explicitly, and derive its
   axis rather than detect it.
2. **Before or after downsample?** If it removes an artefact introduced at full resolution,
   it belongs before (and probably wants a `_fast` variant for people who accept the
   trade).
3. **Per tile or per mosaic?** Per-tile steps go in `_preprocess_single_tile` and cost RAM
   × concurrent tiles. Per-mosaic steps go in the fuse loop and cost RAM × concurrent
   chunks.

Then add it to `build_timing_key` — a step that changes runtime but not the ETA cache key
makes the estimator average incompatible configurations together, which is exactly how the
ETA went 2× wrong in v0.9.12.
