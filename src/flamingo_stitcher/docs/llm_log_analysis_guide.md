# Flamingo Stitcher — Run-Log Analysis Guide (for LLM assistants)

**Purpose.** This document gives a language model everything it needs to read a
Flamingo Stitcher run log and advise the user, with no prior context. The
intended use is:

> Paste this guide into a fresh chat, then paste the run log below it and ask
> "what happened / what should I change?"

Be concrete and cite the specific log lines you're reasoning from. When the log
doesn't contain something you need (GPU, total RAM, drive types, whether the
sample fills the field of view), **ask** rather than guess — see
[§9 What to ask](#9-what-to-ask-the-user-when-the-log-is-not-enough).

---

## 1. What Flamingo Stitcher is

A standalone tool that turns a grid of overlapping light-sheet microscope tiles
(a raw Flamingo acquisition) into one large stitched 3-D volume (OME-Zarr,
OME-TIFF, or Imaris). It runs a fixed pipeline and logs each phase. It can run
**in-memory** (fast, needs RAM ≳ output size) or **streaming** (spills tiles and
the fused output to an on-disk scratch folder, bounded RAM, slower). It auto-
selects streaming when the in-memory estimate exceeds ~60% of system RAM.

## 2. The pipeline phases (and the log lines that mark them)

| Phase | What it does | Marker lines |
|---|---|---|
| **Discover** | Find tiles, read the stage grid, frame size, pixel size, channels | `Step 1: … tiles in ~AxB grid`, `Frame size (AOI)`, `Pixel size basis: objective …x (file), NxN binning (file), sensor … µm` (older logs: `Objective (ScopeSettings.txt)`), `Effective XY pixel size: … µm/px (the value stitching will use)` |
| **Preprocess / materialize** | Per tile: fuse L/R illumination sides, optional destripe/flat-field/deconv/downsample; in streaming mode each tile is written once to a scratch memmap | `Materializing N tiles for channel … → …\.stitch_tmp\chNN`, `Ch3: fusing 2 illumination sides (max)`, `Preprocessed N tiles in …s` |
| **Register** | Align tiles. **Often skipped** (stage positions only) | `Step 3: Registering …` **or** `Step 3: Skipping registration — using stage positions only`; then `Registration shift clamp: bounds z=… xy=…`, `Registration SKIPPED: measured tile overlap is only …`, `Z refinement: adjusted N/M tiles`, and the whole `REGISTRATION SHIFT REPORT` block |
| **Border QC** (optional) | Diagnostic pass that flags sharp seams; does not change output | `Running tile-border artifact QC …`, `Border QC: N/M seams flagged` |
| **Fuse** | Combine overlapping tiles into the output volume; in streaming mode fused into an on-disk `fused.dat` memmap in super-block regions | `Step 4: Fusing channel …`, `Auto super-block: fusing in K×K×K-chunk regions`, `Channel …: shape=… — R super-block region(s)` |
| **Write** | Stream the fused volume into the chosen output format (+ pyramid) | `Step 6: Writing multi-channel output …`, `Writing pyramidal OME-TIFF: …`, `.ims write complete`, `Releasing Imaris converter (Destroy)…` / `Imaris converter released.`, `Wrote …\stitching_configuration.json` |
| **Done** | Summary + per-phase time breakdown | `=== Pipeline complete …`, `=== Time breakdown ===` |

## 3. Reading the configuration echo (top of every run)

The header echoes the settings and provenance. From 0.14.0 every queued
acquisition carries its own settings (the queue's 'Settings' column groups
them as Set A, B, ...), so in a multi-acquisition log read the echo of EACH
`Processing i/N` block; before 0.14.0 one set applied to the whole queue.
Also from 0.14.0, `Scratch: N other folder(s) in ...` lists scratch folders of
another stitch, running or crashed, on the same drive (each run now has its
own `.stitch_tmp/<run>` folder; only one run at a time is allowed per app).
Lines worth checking first:

- `Downsample: XY=?x Z=?x` — 1×/1× is full resolution (biggest, slowest).
- `Illumination fusion: max|mean|split|blend|content|leonardo` — combines the
  two light-sheet sides
  **within** a tile (not tile-to-tile). `separate (...)` instead means the sides
  were NOT combined: each light path becomes its own output channel, so the
  output has twice the channels and each one still carries that side's
  illumination falloff across the mosaic.
  `max` takes the brighter sample of the two, which on a scattering sample
  prefers out-of-focus blur (bright and smooth) over the in-focus signal
  beneath it. `split` gives each sheet its own half of the ACQUISITION: on a
  mosaic (from 0.13.23) every tile takes one sheet whole, the one whose half
  holds the tile's centre, so the handover is an ordinary tile seam; a single
  FOV is cut at its midline. Up to 0.13.22 the one cut fell inside the
  overlap of the two middle columns, and on dim tissue registration locked
  onto it: run 35 measured exactly `0.00` dy and dx on those seams and placed
  their Z arbitrarily. `blend` hands over with a smoothstep band
  (`illumination_pure_frac`, default 0.35); `content` weights each sheet by
  local high-frequency energy, which rejects blur however bright it is.
  `split` and `blend` need `illumination_low_side` (which side lights the low
  end of the illumination axis; -1 = unset) and fall back to `max` without it,
  saying so at the START of the run. CLI: `--illumination-fusion`,
  `--illum-low-side`, `--illum-pure-frac`, `--illum-axis`.
- `Tile overlap fusion: max|blend` — combines **adjacent tiles**. See [§7](#7-tile-overlap-fusion-max-vs-blend-and-why-seams-look-the-way-they-do).
- `Flat-field correction: True|False` — BaSiC shading + baseline correction.
- `Output format`, `Frame size (AOI)`, `Objective … → effective pixel ~X µm`.
  `Frame size (AOI): W×H px (from data)` is the GUI's 'Auto (from file)': the
  side is the square root of `bytes / (planes × 2)` for each 16-bit file.
  `(manual override)` means a fixed 1024 or 2048 frame was chosen, and
  `tiles disagree [...]` means the acquisition mixes frame sizes.
- `Memory estimate: in-memory ~A GB, streaming ~B GB, output ~C GB → <mode>`.
- `Input data on disk: ~X GB across N raw files`.

`Flamingo Stitcher: <version>` and `Key deps:` tell you the code version — some
behaviours below changed across versions; note it.

## 4. The memory estimate and the watchdog — **read this carefully**

This is the most common place to misdiagnose. Two different numbers exist and
they measure different things:

- **The projected number** (`Memory estimate: … streaming ~B GB`) in streaming
  mode is essentially the **preprocess-phase** working set:
  `≈ preprocess_workers × per-tile working set`. A tile's working set is roughly
  `native_tile_uint16 × 1.5`, plus one extra tile-sized buffer each for
  flat-field, non-fast destripe, and (bigger) deconvolution / Z-downsample.
  For a 1024×1024×1662 tile with flat-field and 4 workers that's ~32 GB — and
  that is what the badge/log shows.

- **The watchdog** samples live process memory and warns once if it exceeds
  `projected × 1.5`. It reports the **phase** it fired in.

**What the watchdog measures (changed 2026-08-13):** *private commit* — memory
this process allocated. Memory-mapped FILES are excluded, so the tile spill
(`.stitch_tmp\chNN`) and the fused output (`fused.dat`) no longer inflate it.
That makes the two numbers comparable for the first time: the projection
excludes those memmaps by construction, so the measurement has to as well.

Its message now reads:

```
[memory watchdog] private allocation 6.1 GB exceeded projected 4.0 GB × 1.5
(threshold 6.0 GB) during phase 'fuse' (streaming). ... Separately, 127.7 GB of
memory-mapped scratch (tile spill + fused output) is resident; that is
disk-backed and reclaimable, and is not part of this threshold.
```

**If you are reading an OLDER log** (before 2026-08-13) the watchdog sampled
USS, which on Windows counts modified file-mapped pages — a memmap owned by one
process is not "shared". A 97-tile run reported **127.7 GB against a 9.4 GB
projection** and completed comfortably in 13h15m: that figure was the resident
pages of a 407 GB `fused.dat` plus a 675 GB spill being read back, not
allocation. Flushing per region does **not** fix it — `flush()` writes pages
back and makes them CLEAN, it does not evict them, so they stay resident and
stay counted.

Signs it is the benign mapped-file case (in an old log, or in the "Separately…"
clause of a new one):

- The warning phase is **`fuse` (streaming)** and the run **kept going /
  finished** (a real allocation OOM aborts with `MemoryError` / `Unable to
  allocate …`).
- Output ≫ RAM and a large `fused.dat` / spill is in play.
- The figure is a few× the projection but well under total RAM.

Real allocation pressure to take seriously instead:

- **In-memory mode** watchdog fires — that IS heap; lower resolution or switch
  to streaming.
- The run actually **crashes** with `MemoryError` / `Unable to allocate N GiB`.
- Watchdog fires in **preprocess/register** (not backed by the big memmaps).
- The mapped figure is huge AND the machine becomes unresponsive: that is
  write-back backing up on a slow scratch disk, which is the documented way this
  pipeline freezes a box. Move scratch to fast local NVMe.

## 5. The time breakdown

`=== Time breakdown ===` lists per-phase wall time and share. Use it to find the
bottleneck. Known quirks:

- **`Write output 0s (0.0%)` is usually wrong.** In streaming mode the final
  OME-TIFF/Zarr write reads back the `fused.dat` memmap; that time is often
  attributed to **Fuse** instead of Write. If the log shows `Writing pyramidal …`
  at time T1 and `Wrote …stitching_configuration.json` at T2, the real write took T2−T1
  even if the breakdown says 0s.
  (Version 0.14.1 and earlier named this file `stitch_metadata.json`, so older logs say that.)
- **Fuse dominating (>70%)** on a full-resolution job is expected but points at
  I/O — see [§6](#6-long-run--long-fuse--io-bound).

## 6. Long run / long fuse = I/O-bound

A multi-hour fuse at full resolution is almost always disk-bound, not
compute-bound. In streaming mode the fuse **reads** the whole per-tile spill and
**writes** the whole `fused.dat`, and the final step **re-reads** `fused.dat` to
write the output — a large double-write. Aggravators to look for:

- `Downsample: XY=1x Z=1x` (full res → hundreds of GB output).
- Scratch and output on the **same** or a **slow** drive (`Scratch drive (F:\)`,
  output on `G:\` — check whether they're the same physical disk).
- `Tile overlap fusion: blend` (+ content-based) is heavier than `max`.

Levers (most effective first): put `.stitch_tmp` scratch on a **fast local NVMe**
separate from the output drive; raise **XY/Z downsample** one step (the only lever
that reduces resolution — everything else keeps it); prefer **`max`** overlap
fusion for sparse samples; disable content-based blending. Adding fuse workers
does **not** help an I/O bottleneck.

## 7. Tile-overlap fusion (`max` vs `blend`) and why seams look the way they do

- **`max`** = per-pixel maximum of overlapping tiles → the overlap keeps the
  brighter tile. Good for sparse / sub-field-of-view samples (blend would dilute
  signal against a neighbour's background). Side effect: because `max` of two
  noisy backgrounds is biased upward, empty overlaps can read slightly **bright**.
  A genuinely dimmer tile therefore shows up as a band **narrower than the tile**
  with hard step edges — `max` hands both of that tile's overlaps to its brighter
  neighbours. `max` can never return less than the dimmest tile covering a voxel
  (it is a plain `np.nanmax`, and `fuse_field` builds blending weights only for a
  fusion func that declares a `blending_weights` kwarg, which `max_fusion` does
  not), so **a dark band is never `max` mixing something in** — it is a dim tile.
- **`blend`** = cosine-weighted average, and the weights are **normalized to sum
  to 1** across overlapping tiles. So on truly identical tiles blend is
  mathematically flat (no seam). A **dim band with blend therefore means the two
  tiles genuinely disagree in the overlap** — a per-tile brightness/offset
  difference — which blend renders as a graded dip and `max` renders as a ridge.

**Key diagnostic: seams visible in signal-free background, hard-edged, the same
regardless of overlap %.** That is **not** illumination fall-off and **not** a
blend-geometry artifact — it is a **per-tile intensity offset** (each tile a
slightly different background/gain). No overlap mode fixes it; they only decide
how the mismatch is drawn. Fix hierarchy:

1. **Flat-field correction with darkfield** — removes shading + additive pedestal
   so tiles agree. (Note: a single shared flat-field/darkfield does **not** remove
   a *per-tile* offset that varies tile-to-tile, e.g. from bleaching/laser drift.)
2. **Registration on** — if the mismatch is really structure misaligned at the
   seam (see §8), not brightness.
3. **Per-tile intensity equalization from the overlaps** — the proper fix for a
   residual per-tile offset. *(Not built into the tool as of v0.7.1; if the user
   needs it, say so rather than implying a setting exists.)*

## 7b. Black rectangles at the top or bottom of the stack — the ragged Z edge

The fused stack is the **union** bounding box of the registered tiles
(multiview-stitcher `mode="union"`). Registration shifts each tile in Z, so the
union is taller than any one tile, and in the extra planes only the tiles shifted
that way have data. multiview-stitcher transforms with `cval=np.nan` and ends
`fuse_field` with `np.nan_to_num`, so an **uncovered voxel is a hard 0** — whole
tile-shaped black rectangles, which read exactly like missing or failed tiles.

The run tells you where the edge is:

    Z coverage: the fused stack is 164 planes (the union of the registered
    tiles), but only planes 4-159 (156) are covered by every tile. ...

Check the viewed plane against that range **before** investigating anything else.
The 2026-09-03 3x3 run looked broken at `z:162/164`; the tiles were 160 planes and
registration spread them over 38.3 um (dz -26.0 .. +12.3 at a 10 um Z step), so
planes 0-3 and 160-163 were partially covered and 162 was two planes into the
ragged top. Cross-check against `|dz| ... max` in the registration report: a Z
spread of N steps costs you ~N planes at each end.

This is geometry, not fusion. It appears now because registration is on by
default (v0.11.0); a skip-registration run leaves every tile at the same Z and
has no ragged edge at all.

## 7c. Sub-plane Z shifts blur the data (`Z snap` lines)

Fusion uses `interpolation_order=1`. A tile whose Z origin does not land on the
output plane grid is therefore **linear-interpolated from two acquired planes** —
and the whole tile shifts together, so that mixes two planes across the entire XY
field. At a 10 um Z step with ~1 um pixels a plane is the unit the data arrives
in, so this is not benign resampling. Measured on a single-bright-plane phantom:

| Z shift | lit planes out | peak retained |
|---|---|---|
| 0 | 1 | 100% |
| 0.96 um | 2 | 91% |
| 2.72 um | 2 | 73% |
| 5.0 um (half plane) | 2 | 51% |
| 10.0 um (whole plane) | 1 | 100% |

The **Z refinement pass makes sub-plane shifts on purpose**
(`registration_z_refine_upsample=10`), so `Z refinement: adjusted N/M tiles
(|dz| median ...)` is a direct count of tiles that would be resampled.

`registration_z_snap_to_plane` (**on by default**, GUI "Snap Z shifts to whole
planes", CLI `--no-z-snap` to disable) puts every tile on the grid, so no tile is
interpolated between planes. It snaps the TOTAL Z origin — metadata plus
registration — because per-tile Z stacks can start off-grid on their own. Cost:
at most half a plane of placement accuracy per tile. Look for:

    Z snap: moved 8/9 tiles by up to 2.72 um (< half a 10.0 um plane) onto
    whole planes, ...

`Z snap OFF: tiles keep their sub-plane Z shifts` means someone disabled it — if
the user is complaining about axial blur or lost intensity in single planes, that
is the line to find.

## 7d. Downsample x registration binning (`Registration binning ... ->` lines)

`registration_binning` (default `z=2, y=4, x=4`) is expressed against NATIVE
tiles, but registration runs on the already-downsampled spill. Before v0.11.4 the
two MULTIPLIED. At `Downsample: XY=8x` the default xy=4 meant registering at 32x:
a 2048 px frame became 64 px and a 15% overlap became a **9.6 px strip**. Phase
correlation on ten pixels returns a confident wrong shift rather than failing.

That is what a run looks like when it happens — all from one 7x7 log:

    Downsample: XY=8x Z=1x
    Seams: 37 registered · 16 pruned · 31 below quality
    ... below_quality  quality 0.12 / 0.14 / 0.18 / 0.19 / 0.20 / 0.33 / 0.34
    Registration NOT APPLIED: ... 44% of seams, below the 50% needed

Many seams *just* below a 0.4 quality threshold, on a heavily downsampled run,
is this — not a bad sample. Compare against a 2x run of the same specimen, which
registered 11 of 12 seams.

The pipeline now picks the binning from the OVERLAP STRIP: bin as hard as the
configured value allows while keeping ~32 registration pixels of overlap. The
configured value stays a ceiling, so this never registers on more pixels than the
setting asks for.

    ds= 1x  strip 307 px  ->  bin 4 (capped)  ->  77 px
    ds= 2x  strip 154 px  ->  bin 4 (capped)  ->  38 px
    ds= 4x  strip  77 px  ->  bin 2           ->  38 px
    ds= 8x  strip  38 px  ->  bin 1           ->  38 px

Binning purely by the downsample would be wrong in the other direction: at 2x it
would leave a 77 px strip where 38 px already registered 11 of 12 seams — 4x the
registration cost for margin the evidence says is not needed.

    Registration XY binning 4 -> 1: XY lowered to keep about 32 px of tile
    overlap to correlate on; ...

If even unbinned is under 16 px the run warns and names the number. That means
**lower the XY downsample** — no binning setting can recover overlap the
downsample already threw away. Z follows its own rule (section 7h) and always
gets its own line: `Registration Z: 4 planes averaged of 2.5 µm = 10 µm
(Reg. Z spacing: 10 µm)`.

**Note on `pruned`.** It does NOT mean the seam failed: `STATUS_PRUNED` is
"survived quality, dropped by edge pruning" — measured fine (0.89-0.95 in the run
above), then dropped by the global optimiser as redundant. `mosaic_coverage`
still counts pruned seams in the denominator of the coverage gate, so 37/84 = 44%
where 37/68 = 54% would have passed. Read the gate percentage with that in mind.

## 7e. Approach: Default vs Center XY Start

`Approach:` (config `registration.approach`, CLI `--approach`) chooses how the
mosaic is assembled from the seams that registered.

**`default`** is multiview-stitcher's behaviour: each connected component of the
seam graph is solved independently, and a tile with NO registered seam keeps its
raw stage position while its neighbours move. `_bind_unconstrained_tiles` then
gives each stranded component the mosaic's MEDIAN correction so nothing tears —
but a median ignores where a tile sits, so on a mosaic whose corrections vary
across the grid a rim tile still opens a gap against the tiles it touches.

Both approaches solve all seams at once; neither places tiles one at a time,
which could not satisfy an L-shaped set of neighbors. Tiles whose seams still
disagree after the solve are logged as ERROR.

**`center_xy`** ("Center XY Start") is for a rectangular collection around a
round sample — a default single-workflow acquisition, where the rim of empty
tiles can never register:

1. The solve is ANCHORED at the centre-most tile (`reference_view`), so error
   accumulates outward from the middle of the sample rather than from whichever
   view the solver picked. Look for `Anchoring the solve at the centre tile ...`.
2. Every tile outside the registered core is CARRIED to the mean correction of
   its adjacent placed tiles, spreading one ring per pass, so it keeps exactly
   the overlap the stage gave it and no black gap opens:

       Centre-out: 9 of 25 tiles placed by registration; 16 carried by their
       neighbours (2 pass(es), largest move 10.0 um)

   With Solve model = rigid (from 0.13.16) each neighbour predicts the carried
   tile's place by applying its whole transform, rotation included, and the
   carried tile takes the neighbours' rotation; the line then ends "N of those
   following their neighbours' rotation (largest X°)". Before 0.13.16 carried
   tiles were shift-only at the neighbours' mean shift, which on a sample that
   turned between rows (Ket_Trial1, up to ~1°) put edge tiles 20-40 um out:
   a doubled or stepped tissue edge at a carried tile is that.

3. The seam-fraction guard is REPLACED, not dropped. An unregisterable rim is
   the expected shape of this data, and the tearing that guard prevents is what
   carrying removes. Carried and orphan counts are logged either way.

Both approaches solve every seam SIMULTANEOUSLY. Neither places tiles one at a
time, and that is deliberate: a greedy outward walk commits each tile from
whichever neighbour it visited first, so a tile whose left and bottom neighbours
disagree can never satisfy both. BigStitcher's answer to that is to optimise all
links at once and drop the worst link when its residual exceeds tolerance (only
when removing it keeps the graph connected), and multiview-stitcher implements
the same thing as `global_optimization`.

Tiles whose overlaps could not all be honoured are named, non-fatally:

    ERROR   not able to resolve all overlaps for tile X004 Y001 — 1 of its
    measured overlaps could not be honoured alongside the 2 that were. ...

The trigger is a tile with at least one REGISTERED seam and at least one
MEASURED-BUT-UNUSED one (`pruned` or `implausible_shift`). It is deliberately
not "a registered seam with a large residual": `global_optimization` loops until
`max_residuals[-1] < abs_tol`, dropping the worst edge each round
(global_optimization.py:423), so every surviving edge is under that tolerance BY
CONSTRUCTION and thresholding kept edges cannot fire. The 49-tile run of
2026-09-06 had 11 pruned seams and 1 implausible and printed nothing under the
old rule. A residual test is kept as a second trigger for `shortest_paths`,
which has no such tolerance loop.

`X### Y###` comes from the flat filename's grid index; folder-layout
(multi-acquisition) tiles have no index and are named by stage position instead.
A tile with no registered seam is never reported — nothing was honoured for it,
so nothing was traded off; that is the rim, and carrying handles it.

**Units trap:** the seam CSV's `residual_px` column is in MICROMETRES, not
pixels — it comes straight from multiview-stitcher's `edge_residuals`, which are
physical units. The name is wrong; the numbers are µm.

## 7f. The verbose alignment tables

On by default (`registration.verbose_alignment_log`, GUI "Verbose alignment
log", CLI `--no-verbose-alignment` to suppress). Two tables, printed the moment
REGISTRATION finishes — before fusion, not with the end-of-run report, because
these are written for someone deciding whether a run is worth its remaining
hours. (On the 2026-09-06 run, emitting them with the report would have put the
evidence at hour 17, eight hours after the fuse it should have informed.)
Nothing is elided — the summary shows five worst corrections and ten
unused seams and then says "... and N more (see registration_seams.csv)", which
is the wrong length exactly when a run needs explaining.

    TILE PLACEMENT (25 tiles)
      tile            stage X  stage Y    dz µm    dy µm    dx µm   dz fr   dy px   dx px  how        tissue planes note
      X001 Y001         0.100    0.100    10.00    -1.00     7.00    2.00   -0.50    3.50  registered 1277-2399
      X000 Y000         0.000    0.000    10.00    -1.00     7.00    2.00   -0.50    3.50  carried r2 no band

    SEAM MEASUREMENTS (40 adjacent pairs)
      tile A         tile B         axis   status               qual    dz µm    dy µm    dx µm  resid µm   ovl  shared pl  note
      X002 Y001      X003 Y001      x      registered           0.58    10.00    -5.00     3.00      0.00   14%       1122
      X001 Y001      X002 Y001      x      below_quality       -0.10                                        22%        310  below quality threshold 0.4

How to read them:

- **`how`** is where the placement came from: `registered`, `carried rN` (N is
  how many rings out from registered ground — bigger means less evidence), or
  `no neighbour` (moved with the mosaic, placement unmeasured). Only the
  `center_xy` approach produces the carried/no-neighbour values.
- **A clamped axis says so on its own row** (`clamped ZX (kept stage position)`).
  A clamped axis was NOT measured — do not read its dz/dy/dx as a shift.
- **`resid µm` is micrometres.** The seam CSV column is named `residual_px`,
  which is a misnomer: multiview-stitcher's `edge_residuals` are physical units.
- **`status`** is the seam's fate — see §7e for why `pruned` is not a failure.
- **`tissue planes`** (from 0.13.14) is where each tile has structure down Z, in
  processing planes, margin included. It is reported whether or not the Z crop
  was taken. `no band` means no distinct band: tissue in more than ~80% of the
  planes, or in none; the `Tile content` line says which.
- **`shared pl`** (from 0.13.14) is how many planes the two registered stacks
  have in common at their stage Z: the volume the seam was measured over. A
  seam between a tile with tissue only deep in the stack and one with tissue
  only shallow compares few planes, and a decent `qual` on few planes can
  still be a wrong shift. The count is before the measured dz, and the
  structure is judged over the whole tile, not only the shared strip.
- **`cells r`** (from 0.13.15, when the `Seam choice: by cell match` line is
  in the log) is the correlation of the two overlaps after a band-pass that
  removes smooth brightness, at the chosen shift. Each phase-correlation peak
  stands for several shifts (either sign per axis, or one overlap-width over);
  the run keeps the candidate with the highest `cells r`. A wrong shift scores
  ~0 even at high `qual` (Ket_Trial1, 2026-10-22: right 0.32-0.68, wrong
  0.00-0.23). It runs up to an 8.4 µm XY registration voxel (XY 8x at
  1.05 µm pixels; checked on four Ket_Trial1 seams, 2026-11-04); before
  0.13.24 the limit was 4 µm, so XY 4x runs (4.19 µm) fell back to SSIM with
  `Seam choice: multiview-stitcher's (SSIM)` and could show sign-flipped
  Y-seams (run 36). Seams below `min_cell_r` (default 0.1) show as
  `implausible_shift` with a note naming their `cells r`. Before 0.13.15 the
  choice was multiview-stitcher's SSIM, which picked a sign-flipped or
  overlap-width-wrapped shift on 3 of 4 checked Ket_Trial1 seams: a seam `dy`
  or `dx` close to the overlap width, or a sign opposite to its neighbours, in
  an older log is that failure.
- A whole column of `no_content` down one edge of the grid is an empty rim, not
  a registration problem. That is what `center_xy` exists for.

## 7g. STAGE GEOMETRY — measured, never applied

Printed with the verbose alignment tables. Regresses each tile's registration
correction against its grid position, so a per-step disagreement between where
the stage went and where the image says it went shows up as a slope:

    correction   vs      µm/step  % of pitch     R²   RMS µm  verdict
    dy           row      -30.16      -1.65%   0.98     6.94  systematic
    dx           row      +18.11      +0.99%   0.83    15.24  systematic
    dz           col      +13.37      +0.73%   0.68    13.82  systematic
    dx           col       +7.97      +0.44%   0.11    34.45  scattered
    Implied Y overlap  16.4% (the layout assumes 15.0%)

How to read it:

- **`R²` decides, not the slope.** Below 0.5 the row says `scattered` and the
  slope means nothing. On the 2026-09-06 7x7, reading ONE ROW of the tile table
  suggested a clean 0.60% X scale error; fitted over all 34 registered tiles,
  dx-vs-col came out at R² 0.11. A slope through scatter is not a finding.
- **`dy` vs `row` / `dx` vs `col`** are scale (pitch) errors — the stage step and
  the image disagree about how far a tile moved.
- **`dx` vs `row` / `dy` vs `col`** are shear — the grid is not square to the
  camera.
- **`dz` vs col/row** is tilt — the stage is not level across the mosaic.
- Carried tiles are excluded: a carried tile's correction IS its neighbours'
  average, so including it would fit the model to its own output.

**Nothing is applied.** One acquisition cannot separate a stage property from a
sample-shaped effect. The numbers have to reproduce across several runs on the
SAME microscope before anyone corrects with them — a model fitted to one slice
and applied to the next is how registration made a mosaic worse in v0.11.2.

If it does reproduce, it is worth fixing at the source: 1.65% of a 1823 µm pitch
is ~400 px of drift across a 14x14 grid, and registration currently spends hours
per run rediscovering it.

## 7h. Registration Z is a spacing in µm

`registration_z_spacing_um` (GUI **Z spacing**, CLI `--reg-z-spacing-um`, YAML
`registration.z_spacing_um`) is the Z spacing registration compares on; 0 =
every plane. Planes are averaged in groups of round(spacing / the
acquisition's Z voxel after the Z downsample), so the same setting means the
same Z resolution at any step:

    10.0 µm step, 20 µm -> 2 planes averaged,  ~321 planes compared  1.0x
     2.5 µm step, 20 µm -> 8 planes averaged,  ~375 planes compared  1.0x
     2.5 µm step, every plane ->  1 plane,    2999 planes compared  8.0x

The log line `Registration Z: ... (source)` names where the value came from.
Older configs carry only `registration_binning.z`; it is read as it was
meant, N x 10 µm (`from the Z binning setting N, read as 10 µm per step`).
Before 2026-10-19 that was the only form, and its finest value, 1, meant
10 µm, so a 2.5 µm stack could not be registered on every plane, and
**Refine Z alignment**'s "every plane" pass ran on 4 planes averaged.

Registration time AND memory scale with the planes compared. The run logs
`Registration working set: ~N GB` at the start and `Registration, measured:`
at the end; the ETA cache key gains `|rz=<µm>` for any spacing other than
20 µm, and the live ETA's progress bands follow the modelled phase shares
(`Stitching ETA phase shares (...)`), so a registration-heavy run does not
send the estimate running away mid-phase.

**Checking the ETA (from 2026-10-27).** `Stitching ETA: cold start, rough prior
~Ns` or `seeded from cache (total ~Ns)` is the opening estimate.
`Stitching ETA at the start of <phase>: ... (total ~H:MM:SS, done ~HH:MM)` is
the live estimate the user saw as each phase began, and the last ETA line,
`Stitching ETA check: actual total ...; predicted at start ... (actual/predicted
r), preprocess ...`, compares every one of them with what the run took. A
ratio far from 1 at `start` with a cold prior means the rough model is off
for that configuration. A cache seed is only as good as the earlier run it
came from. Before 0.13.20 the flat-field step reported 45% progress, which
locked the live estimate's progress fraction at the end of preprocessing a few
seconds in: the estimate then fell to ~65% and ~42% of the prior within two
updates (run 32: 12:10 prior, 7:55 and 5:09 live, 11:13 actual). The phases
also logged out of order (`register` before `preprocess`, `preprocess` again
at fusion), so the check line repeated labels. A ratio near 0.65 or 0.42 at
the first two live lines of an older log is that bug, not the model.

**ETA during fusion (from 0.13.23).** Each fused region logs one line,
`Channel 3 (640 nm): region 72/90 fused in 58:12 (average 59:03 per region);
fusion ~17:42:00 left at this pace; whole run ...`. From the first region on,
the whole-run ETA is fusion's own pace (its clock starts at the first region)
plus the modelled write, instead of the whole-run fraction. Before 0.13.23
the log said nothing during fusion but watchdog stacks, and the displayed
finish slid later for the whole phase whenever fusion ran longer than its
modelled share (run 35: 98 h of fusion against a 16 h prior). The cold prior
now carries content-based blending (8x on the fuse term, from run 35 alone)
and writing as its own term (~74 MB/s of tile data as OME-TIFF).

**Destripe on the downsampled frame (from 0.13.20).** With 'Fast',
`Destripe on the 2x-downsampled frame: sigma 228/456 -> 114/228, level 7 -> 6`
records the conversion. Sigma and level are defined on the full-resolution
frame (where the preview shows them); before 0.13.20 fast mode used them
unconverted, which filtered twice as wide a band per 2x of downsampling.
In `Destripe params: ...`, a `crossover` that is not small next to the
tissue's brightness above `threshold` dims the tissue: every sample pixel is
blended with a flat image at the threshold, weight on its own value
sigmoid((value - threshold) / crossover). Run 32 logged crossover 900 with
threshold 110; the user saw a washed-out, "brightfield"-looking mosaic.

**Align light paths (from 0.13.22, off by default).** Per tile and channel during
preprocessing: `Ch3: light path 1 vs 0: dz +4 planes (+10.0 µm), dy +2 px, dx -5 px (...);
cells r 0.21 without, 0.48 with; applied (planes 1200-1328)`, then after preprocessing one
table, `Align light paths: N of M tile-channels shifted (in acquisition order ...)`. The
acquisition order is X000 Y000 first (the server tiles row by row from the highest stage X and
Y), so a sample settling under the laser shows as shifts shrinking down the table. `not
applied: ...` gives the gate that refused it: no structure, cells r below the floor, less
than 0.025 better than no shift (0.13.24; before, any gain counted), or beyond a quarter of the
measured window. Before 0.13.24 the camera's fixed pattern was not removed, so a row with
dy = dx = 0 exactly, an arbitrary dz and r unchanged (0.14 -> 0.14) is that artifact; under
Content or Max fusion such a tile mixes two depths. From 0.13.23 it is not measured
under `split` on a mosaic (each tile is one light path whole): `Align light paths: not
measured under split on a mosaic`.

**Kept seams left visibly off (from 2026-10-27).** The solve tolerance is in
LATERAL registration pixels, so it grows with the XY downsample while Z planes
do not (XY 4x, Z 1x: 25 px = 105 µm = 42 planes of Z). `Kept seams left visibly
off: N of M (Z more than ... µm = 2 output planes, or XY more than ... µm)`
lists each kept seam the placement leaves off, with its Z and XY offsets
separately; the map draws them yellow ("Registered, but left visibly off").
A "registered" status alone does not mean the seam lines up. Under a rigid
solve before 0.13.23 this list is NOT reliable: it compared tile CENTRE
shifts and left out what the rotation does where the tiles meet, so a mosaic
that turned as one body read as off by about angle x tile pitch on every
seam, all Z offsets one sign (run 35: 52 of 54, 35-49 µm XY on the 1.2-1.3°
tiles). Read the solve's `resid µm` in the seam table instead for those logs.

**`Window not responding for N s`** (ERROR, from 2026-10-27) is the GUI's
freeze watchdog: the stack of every thread follows, the window's thread marked.
It means the window froze, not the stitch; check the lines before it for
whether the pipeline had finished. Before 0.13.25, the usual cause during
streaming fusion was the flush of `fused.dat` after each region (run 35: 84-95 s
per region, stack in `stacked.flush()`): numpy's memmap flush held Python's GIL
for the whole write. From 0.13.25 the flush goes through `memmap_flush`, which
releases the GIL, so a freeze with `memmap_flush` or `stacked.flush()` in the
stack on 0.13.25 or later is a new problem, not this one.

## 7i. The registration map

Every run writes `<name>_registration_map.png` beside `registration_report.txt`
(log line: `Wrote ... (registration map: ...)`). It is the seam table and the
tile placement table drawn on the mosaic: tiles where they were fused, tinted
by dz, overlaps coloured by seam status with quality (and residual for seams
the solve dropped). Ask for it first when a user reports a misaligned row:
a row held by a single green seam among orange ones is the signature of the
solve keeping one of several disagreeing links.

## 8. Reading the Border-QC report

If enabled, the QC prints flagged seams worst-first. Each line looks like:

```
 1. <tileA>  <->  <tileB>   [Y-seam]
       border length: 198 px (208 um)   median step: 44 counts   overlap: 103 px
       aligned shift: (dz=0, ds=8)
```

Interpretation:

- **`median step` (counts)** — the intensity jump across the seam. Small
  (tens of counts) on **well-aligned** seams = the per-tile **intensity offset**
  from §7. Large (hundreds) usually means structure is misaligned.
- **`aligned shift: (dz, ds)`** — the lateral offset the detector had to apply to
  line the two tiles up. **A recurring non-zero `ds` means systematic
  misregistration.** The search is capped (roughly `±max(8, 6µm/pixel)` px); if
  many seams report `ds` exactly at that cap (e.g. `ds=8` when the cap is 8), the
  true offset is **≥ that value, railed at the limit** — a real placement error.
- **Directional skew** — if flagged seams are overwhelmingly **Y-seams** (or
  X-seams), suspect a systematic axis problem (stage pitch or camera angle on
  that axis), not random noise.
- **Registration context** — if the header shows registration was **skipped**,
  those `ds` offsets are **uncorrected**; turning registration on may remove the
  worst seams. If registration was on and offsets persist, it's a harder
  geometry/rotation issue. **Do not guess which** — read
  `registration_report.txt` in the output folder, which says outright whether
  registration ran and what it did (§7b).
- **Sensitivity caveat** — heavy `downsample_xy` softens a true 1-native-pixel
  step; QC is most sensitive at `downsample_xy ≤ 2`. Few flags at `xy=4` doesn't
  prove clean seams.

So a typical mixed report reads as: the **big-step, `ds`-railed** seams are a
**placement** problem (fix with registration / stage-pitch / camera-angle), while
the **small-step, aligned** seams are the **per-tile intensity offset** (fix with
flat-field / 'Tile brightness matching').

## 8b. Reading the registration report

Written into the **output folder** (beside `stitching_configuration.json`), not next to
the log, because it describes that store and travels with it. Also echoed into
the run log in full, so an old log still has it.

- **`registration_report.txt`** — the summary. Read the header first: it has
  **three** states, not two. *DID NOT RUN* (registration was never attempted),
  *RAN but its result was NOT APPLIED* (it was measured and refused — the seam
  table is the evidence for why), and a normal applied run. `tiles_registered`
  says how many tiles actually entered the graph, which is **not** the tile
  count when the content gate held some out.

  **Brightness is not content.** The gate scores texture relative to noise
  precisely because a bright, featureless volume — agarose, mounting medium —
  is exactly what an intensity threshold mistakes for sample, and it gives
  phase correlation nothing to lock onto. A straight edge (an FEP tube wall)
  is the opposite trap: it scores as structure and is still a poor alignment
  target, because it slides along its own length without changing the
  correlation. That one is caught by the shift bound, not by the content gate.
- **`registration_report.csv`** — one row per tile: `dz/dy/dx` in µm and in
  frames/pixels, per-axis `clamped_*` flags, and `*_before_clamp`.
- **`registration_seams.csv`** — one row per **expected** neighbour pair from
  the stage grid, so a pair registration rejected appears as a row rather than
  as an absence. `status` is one of `registered`, `pruned` (survived quality,
  dropped by global-optimization edge pruning), `below_quality`, `dropped` (no
  edge, and multiview-stitcher does not report why), `not_run`.

**Read it in this order:**

1. **Did it run at all?** `DID NOT RUN` means placement was stage metadata
   alone. Any tile-to-tile offset in that output is stage placement error and
   nothing tried to correct it. This is the first thing to check when tiles do
   not line up.
2. **How many tiles were clamped?** A clamped axis was **not measured** — the
   tile kept its stage position and the true shift is unknown and larger. The
   summary statistics exclude clamped tiles for exactly this reason. A large
   clamped fraction is itself the diagnosis: read `*_before_clamp` and check
   whether the rejected shifts **scale with distance** (pixel-size error), are
   **constant** (overlap error), or **alternate by row** (tile ordering). None
   of those are registration problems.
3. **How many seams were used?** Many `below_quality` on a visibly textured
   sample means the overlap does not correlate — sparse data, or too little
   shared content.
4. **Empty cells are unknown, never zero.** A `quality` of 0.0 means the
   overlap did not correlate; an empty cell means nobody could recover the
   number. They are not the same finding.

## 9. What to ask the user when the log is not enough

The log rarely contains these; ask before committing to a diagnosis:

- Is the sample **dense (fills the field)** or **sparse**? (Decides `max` vs
  `blend`, and whether background bands are dilution vs offset.)
- Was **flat-field** on, and does a **single raw tile** look flat, or does it have
  a bright-centre/dim-edge shading or a nonzero background pedestal?
- **Total system RAM**, and whether **scratch and output are the same physical
  drive** (for I/O diagnosis).
- Was **registration** intentionally skipped?
- **GPU** present? (Relevant only for deconvolution / Leonardo fusion.)
- What does the **artifact actually look like** (a screenshot beats prose):
  bright vs dim seams, in background vs only under signal, one axis vs both.

## 10. Quick symptom → likely cause → advice

| Symptom in the log / image | Most likely cause | Advice |
|---|---|---|
| **Tiles render spaced apart like pips on dice** (not a connected mosaic) | Wrong XY pixel size — tiles are placed by stage µm but drawn at the wrong scale | Read the `Effective XY pixel size: …` line. If it's wrong, check the `Pixel size basis:` line: a missing objective means the metadata wasn't found, so **select the folder that contains `ScopeSettings.txt` or (servers from 2026-10 on) `SystemMetaData.txt`** (or its parent — discovery descends into dated subfolders), or set a per-microscope `objective_magnification`. A binning factor (`2x2 binning`) multiplies the pixel size; data from servers before 2026-10 has none. A ⚠ "could not read objective" line confirms the fallback was used. `Cannot stitch …: The camera binned 2x4` means unequal binning, which is refused. |
| **`⚠ Y tiles do not overlap …` / `X tiles do not overlap …`** (full-width or full-height bands with regular blank gaps between rows/columns) | The acquisition stepped that axis farther than one frame covers — usually a **non-square AOI** whose tile step was computed from a square (width-only) field of view during acquisition (the message says "stepped as if the frame were square"). | The gaps are **missing acquired data**, not a stitching error — no setting closes them. If the message says the step ≈ the other axis's coverage, the frame was stepped transposed: try a **90°/transpose tile orientation** (does the tissue go continuous?). If not, re-acquire with a square AOI, or with explicit per-tile geometry. Pixel size in the same log is unrelated here. |
| **Log ends at `.ims write complete` / `Releasing Imaris converter…` and the run never finishes** (GUI keeps spinning) | PyImarisWriter `Destroy()` blocked while closing the file | The `.ims` is already complete and usable. Fixed in v0.9.1+ (Destroy runs under a 20s watchdog, then the run continues) — update; on older builds, the written `.ims` can be opened despite the hang. |
| Watchdog fires in **fuse (streaming)**, run **finishes** | Dirty/resident pages of `fused.dat` + tile spill (write-back lag), not allocation | Usually benign; move scratch to fast local NVMe; recent builds flush per region. Not a resolution problem. |
| Watchdog fires in **in-memory** mode, or run **crashes** with `MemoryError` | Real allocation over RAM | Switch to streaming (or it already is) and/or raise XY/Z downsample; reduce workers; disable content-based. |
| **Fuse = most of the runtime**, hours | I/O-bound full-res double-write | Fast separate scratch disk; downsample a step; `max` over `blend`; don't add fuse workers. |
| **`Write output 0s`** but obvious write time between `Writing …` and `Wrote …` | Phase-timing attributes write to fuse | Cosmetic; compute real write time from the two timestamps. |
| **Preprocess/materialize appears twice** (`qc_chNN` then `chNN`) with border QC on + registration skipped | Border QC materialized a throwaway spill (fixed after v0.7.1) | Update; or disable border QC / enable registration to avoid the double pass on old builds. |
| Border QC: many seams, big `median step`, `ds` railed at the cap, one axis | Systematic misregistration (stage pitch / camera angle), uncorrected because registration skipped | Turn registration on; check that axis's pitch/camera-angle calibration. |
| `Registration SKIPPED: measured tile overlap is only …%` | Tiles overlap less than `min_registration_overlap_frac` (5%). Registration was refused rather than attempted | Not a bug — phase correlation on a sliver returns a confident wrong shift. Re-acquire with ~10% tile overlap. Lower the gate only to diagnose. |
| `REGISTRATION SHIFT REPORT` says **RAN but its result was NOT APPLIED** | Too few seams registered to trust the result, or the registered seams did not connect the mosaic. multiview-stitcher solves each connected group of tiles **independently**, so applying a partly-registered mosaic slides whole blocks past the tiles that stayed at their stage position — output visibly worse than not registering. | Not a bug, and not something to force. Read `registration_seams.csv`: if whole rows/columns are `below_quality` the sample only covers part of the grid, so restrict the run to the tiles that contain it, or lower **Minimum share of seams that must register** for this microscope in the GUI's Options tab (`--min-registered-seams`). |
| `Registration: N tiles had no registered seam and were moved with the mosaic` | Those tiles registered against nothing. Rather than leave them at their stage position while their neighbours moved — which opens a seam by the full size of the correction — they were given the mosaic's consensus shift. | Informational. Their own placement is **not measured**; a shared shift simply opens no seam. If N is large, the sample covers little of the grid. |
| `REGISTRATION SHIFT REPORT` says **DID NOT RUN** | `Skip registration` is on, or the run fell back | Uncheck it. This is the first thing to check when tiles do not line up: placement was stage metadata alone. |
| Many seams `below_quality` in `registration_seams.csv` | The overlap does not correlate: sparse/dim sample, or too little shared content | Lower `quality_threshold` (0.4 default; 0.2 was abandoned as too permissive), or accept stage placement. Many below-quality seams on visibly textured data is the case that would justify interest-point registration. |
| `Tile content: N of M tiles have nothing to register against` / seams with status `no_content` | Those tiles scored below `min_tile_structure` and were held out of the registration graph, then placed with the mosaic. Their seams are excluded from the trust threshold, because there is no visible content there to be discontinuous. | Normal on a sparse mosaic. Check `tile_structure_range` in the report: featureless material scores ~0.09 whatever its brightness, so a range like 0.08–0.85 is a clean separation. If **dim real sample** is being held out, lower **Minimum tile structure** for this microscope (`--min-tile-structure`); 0 registers every tile. |
| `Z sub-range: N of M tiles register on a Z sub-range` | The sample occupies a slab and the rest of the stack is medium, so registration runs on the slab. **This does not change the measured shift** — phase correlation locates the peak from structure and ignores flat regions. It stops empty planes diluting the rank-correlation quality score, and reads far fewer planes. | Informational. Measured: content at 25/10/5% of the stack gives seam quality 0.72/0.52/0.43 uncropped and 0.99/0.91/0.76 cropped, with the shift exactly right in every case. At 5% the uncropped seam fails a 0.4 threshold for a reason unrelated to its alignment. Disable with `--no-z-content-crop` if you suspect the band is being found wrongly. |
| Many `below_quality` seams AND the stacks are deep with a thin sample | Quality is a rank correlation over the **whole** overlap, so a sample occupying a few percent of Z drags it toward the noise floor. | Check whether the Z sub-range crop fired (`Z sub-range:` in the log). If it did not, the band was not distinct enough to find — the seams may be genuinely unregisterable, or the sample may span the whole stack. |
| Sample is present but `tiles_without_structure` counts it as empty | The score is texture relative to noise, and it falls to the featureless floor at a contrast-to-noise ratio near 1 — at which point there is genuinely nothing for phase correlation to find either. | Not a threshold problem; the tile is too dim to register on. Fix the acquisition (exposure/laser) rather than the threshold, or accept stage placement for those tiles. |
| `below_quality` seams cluster by **grid position** (whole outer columns/rows near 0.0 while the middle scores 0.3+) | Not a registration fault — the sample only covers part of the mosaic and the outer tiles are background. This is the shape that produces a disconnected registration graph. | Restrict the run to the tiles containing sample. Averaging seam quality per tile onto the grid makes this obvious in one glance. |
| Seams with status `implausible_shift`, and `N seams passed the quality threshold but proposed a shift the geometry forbids` | **Switched off 2026-12-02:** this version prints `Shift limits: none` and drops no seam for a shift that is too large; `implausible_shift` now appears only for `no candidate shift lines the cells up`, and no tile is clamped. Older logs: The seam correlated well and proposed a shift larger than the tiles' overlap — at which point they do not overlap at all, so it cannot be a measurement of their relative position. Dropped **before** the global solve so it could not move every tile in its component. | Usually nothing: the guard did its job. A high count means the overlaps are correlating on something repetitive or elongated. Note the fix is **not** lowering `quality_threshold` — a confident wrong peak scores *well*, so that makes it worse. Tighten **Maximum lateral correction** for this microscope (Options tab / `--max-reg-shift`) instead; the automatic bound is one whole overlap. |
| Many tiles `clamped_z`/`clamped_x` in `registration_report.csv` | **Switched off 2026-12-02:** this version prints `Shift limits: none` and drops no seam for a shift that is too large; `implausible_shift` now appears only for `no candidate shift lines the cells up`, and no tile is clamped. Older logs: Corrections exceeded the plausible bound and were reverted to the mosaic's consensus placement — those tiles are **NOT measured** (they are not at their stage position either; a clamped tile keeps the shift the whole mosaic agreed on, which opens no seam) | Read `*_before_clamp`: shifts scaling with distance ⇒ pixel-size error; constant ⇒ overlap error; alternating by row ⇒ tile ordering. None of those are fixed by registration. |
| Z disagreement in `registration_seams.csv` while X/Y is clean | The main pass compares planes at the Z spacing (default 20 µm) and multiview-stitcher upsamples 3-D by only 2 | Lower the Z spacing (`--reg-z-spacing-um`, down to 0 = every plane; time and RAM scale with the planes compared, shown before Start), or turn on `registration_z_refine` (every plane, XY binned 4x, Z only). |
| `Z refinement: N corrections came back at the ±… µm search limit` | Those are floors, not measurements; they were rejected | Widen `--z-refine-range-um`, or check tile order — a large fraction usually means a placement error, not a Z error. |
| Border QC: small `median step` on aligned seams | Per-tile intensity offset | Flat-field (with darkfield); then 'Tile brightness matching' set to 'Active' (`intensity_adjustment = apply`; the log line starts `Tile brightness matching (`). Older logs call it `Intensity adjustment (`. |
| **Hard seams in signal-free background**, same at any overlap %, `blend`=dim / `max`=bright | Per-tile intensity offset (§7) | Flat-field first; no overlap mode fixes it. |
| Blend gives a **dark dip** at seams on a **sparse** sample | Averaging signal against a neighbour's background | Use `max` (default) for sparse / sub-FOV samples. |

## 11. Key knobs (and what they trade)

| Knob | Effect | When to change |
|---|---|---|
| `Downsample XY / Z` | Only lever that lowers resolution → far less RAM, disk, time | When I/O/RAM-bound and full res isn't required |
| `Tile overlap fusion` (`max`/`blend`) | `max` for sparse (avoids dilution); `blend` for dense, well-corrected | Match to sample density |
| `Flat-field correction` | Removes per-tile shading + baseline (BaSiC) | Seams/shading; leave on for quantitative work |
| `Content-based fusion` | Local-variance overlap weighting; 5–10× slower, more RAM (halo) | Only if seams persist after flat-field and you've confirmed it helps |
| `Fuse workers` / `Preprocess workers` | Parallelism vs RAM; capped auto | Lower on tight RAM; raising won't fix I/O |
| `Fusion super-block chunks` | Region size that bounds streaming fuse memory | Rarely; auto-sized to ~4 GB/region |
| Scratch dir (`.stitch_tmp`) | Where spill + `fused.dat` live | Put on a fast local NVMe, separate from output |

---

*Companion docs shipped alongside this one:*
`stitching_hardware_troubleshooting.md` (RAM/disk requirements, stuck-run
diagnostics, symptom→fix index). This guide is versioned with the tool; some
behaviours noted above changed across releases, so always note the
`Flamingo Stitcher: <version>` line in the log.
