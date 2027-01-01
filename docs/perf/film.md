# Film engine speed (interactive path)

Scope: `src/film`, `src/film/shaders`, the film glue in `src/develop/film.blood`.
Machine: Apple M3 (10-core GPU, about 100 GB/s), other jobs on the machine
(load average 7-170 during the work). Base for all A/B numbers: b105bed
(the tree before these fixes, with the same test modes).

## Method

These numbers are from the Odin version. Its test program `tools/film_test` is not
in this repository; `./build.sh test film` and `./build.sh test develop` have its checks.

- GPU timestamps per encoder: `film.profile_begin` / `profile_end`
  (stage boundary counters). Film passes open their
  encoders with `film.encoder(cmd, label)`.
- `tools/film_test` modes (build with `-o:speed`):
  - `profile`: develop.render through the whole pipeline, a stock switch and
    a drag of every film control, at the fit view (1792x1344), the whole
    window (2880x1864) and 1:1. Frame GPU time, per-encoder ms, CPU encode.
    `FT_PHOTO=<path>` uses a photo.
  - `kbench`: each fine pass 20 times per command buffer, best of 5; coarse
    field parts.
  - `cpubench`: CPU encode time of develop.render per control, stage cache
    on and off.
  - `cache`: a render after each control change equals a fresh render (bit
    for bit).
  - `dump`: develop output of 5 looks x 3 formats x 2 views to a file
    (`FT_DUMP`), to compare two builds.
- A/B: base and head binaries run in turn (3-5 rounds), best frame of each.
  End to end: offscreen app screenshots of the 8 film presets and 1:1, base
  vs head, byte compare.

## Findings and fixes (by impact)

Frame GPU ms, best of 3 alternating rounds, synthetic 2560x1600 raw, Portra
400 -> Endura unless named (`film_test profile`).

### 1. Every film control re-ran the whole chain

Cause: `encode_film` keyed the film result on all of `Film_Params`; any
change re-ran the scene pass, expose, stage 2+4, develop, stage 7+8, grain
mean and output. Print and scan controls need only the output.

Fix (0014e8b): `film.encode` keeps h (stages 3-4), the developed density
(5-6, in `Work.d0`) and d (7-8), each with a key of its inputs (params,
uniforms, tables, coarse field, geometry). `negative_params` removes the
print, scan and view fields; a new `Film_Params` field acts on every stage
unless it is put there. Develop skips the scene pass when its uniforms and
canvas are the same (`Work.scene_key`). Stage 3 writes into d and stage 2+4
reads it into h (no in-place copy). The coarse field splits its key: h and
the spatial field (`Coarse.ekey`) do not depend on DIR, curves or
reciprocity; bleach bypass is only in the frame analysis key.

| Control (examples) | Reruns | 2880x1864 base -> head | 1792x1344 base -> head |
|---|---|---|---|
| printer lights, print EV, contrast, preflash, black, flare, neutralize, auto balance, scanner, grade | output | 13.9-18.2 -> 4.5-4.9 | 5.4 -> 1.7-2.1 |
| bleach bypass | output, analysis | 17.6 -> 5.3 | 8.2 -> 2.2 |
| grain (all), acutance | 7-8, output | 12.9-13.4 -> 7.8-8.2 | 5.4 -> 2.7 |
| interlayer, inhibitor radius, negative contrast | 5-8, DIR tail | 15.7-15.9 -> 9.5-11.1 | 8.1-8.5 -> 4.0-4.5 |

`cache` test: cached = fresh, max diff 0, every control, fit and 1:1.

### 2. Stage 2+4 tile kernel (fit view)

Cause: at the fit view the PSFs are sub-pixel (radius 3 taps, rank 1-2);
the tile kernel ran its taps in loops with runtime radius and rank: 3.2 ms
at 2880x1864, 3x its memory traffic.

Fix (57f4b32, f9fd8d5): radius 3 unrolled per rank (template), taps with
explicit `fma` in the original order: bit-exact. 3.22 -> 1.31-1.46 ms
(2880x1864), 1.30 -> 0.62 ms (1792x1344). More unrolled radii in the same
kernel made radius 3 slow again (2.6 ms, register pressure), so only
radius 3.

### 3. Coarse field (stock switch and every exposure-side drag)

Causes: the halation horizontal pass kept 8 accumulators with runtime rank
checks (1.3-1.7 ms on a 945x709 grid, the vertical pass 0.13 ms); the
spatial coarse field also built a DIR tail and an `hv` texture that nothing
read (the engine builds its own tail).

Fixes (473355c, 397abb4, ac9aa34): rank template for the halation pass,
unused tail and `hv` removed. Coarse rebuild from a 1024x768 scene: 5.4-6.2
-> 3.3-3.7 ms (spatial field 3.7-4.8 -> 2.3-2.6). A row-tile variant of the
halation pass (397abb4) was faster in the test tool but made seams in the
app (256 px steps); ac9aa34 replaced it, app screenshots are equal to base
again.

### 4. Develop (DIR) tile kernels

The fused develop tile and the half-resolution inhibitor tile now unroll
their radius (2-5, 2-6). Bit-exact. Develop at 2880x1864 2.37 -> 2.04 ms,
1792x1344 about 1.7 -> 1.06 ms.

### 5. CPU per frame

| Cause | Fix | CPU per frame before -> after |
|---|---|---|
| grain: `spatial_grain_kappa` / `box_tap` integrals (8 calls per frame) | memo of the last 16 inputs, cosine table (19c3a7f) | grain drags 2.6-3.2 -> 0.03-0.4 ms |
| halation: `bounce_energy` (2000 steps x bounces) on every coarse rebuild; 2 kernel cache entries | memo; 8 kernels (8f2e942) | halation radius 2-7 -> 0.6-0.8 ms |
| neutralize: neutral print curve recomputed for every strength | kept per calibration and print contrast (6a14a1d) | 3.5 -> 0.5 ms |
| stock switch back: CPU prepare and LUT builds | tables of the last 4 stocks kept, about 7 MB each (fc26387) | 2-4 ms CPU + 1-3 ms GPU -> 0.1-0.4 ms CPU, no builds |
| print-side controls | stage cache | 1.5 -> 0.03-0.1 ms |

### 6. GPU waits on the UI thread

None in the film path. The frame analysis buffer is read only by tests
(`film_scan_stats`, `film_print_timing`); the histogram reads the last
finished slot. Pipelines with fixed group sizes are checked at init
(f4d9dee).

## Per pass now (kbench, Portra 400, min of rounds)

| | expose | 2+4 | develop | 7+8 | grain mean | output | sum |
|---|---|---|---|---|---|---|---|
| 2880x1864 before | 1.03 | 3.22 + copy ~0.9 | 2.37 | 2.36 | 1.02 | 1.15 | 12.1 |
| 2880x1864 after | 0.93 | 1.31 | 2.04 | 1.89 | 0.83 | 0.99 | 7.98 |
| 1792x1344 after | 0.42 | 0.62 | 1.06 | 0.85 | 0.40 | 0.44 | 3.79 |

## Stock switch

| | base | head |
|---|---|---|
| 1792x1344 frame GPU | 8.3 | 4.8 |
| 2880x1864 frame GPU | 15.9 | 11.4 |
| 1:1 2880x1864 frame GPU | 16.7 | 9.3 |
| CPU, new stock (cpubench median, 6 stocks in turn) | | 2.7-3.4 |
| CPU, one of the last 4 stocks | as a new stock | 0.1-0.4 |

## Results

- `film_test all`: every quality check passes. Timing checks ("colour
  stages under 4 ms", "stock change CPU under 5 ms") fail on and off in base
  and head alike when the load average is high; they pass at low load.
- `dump`: head vs base kernels, 220 M values: 0 differ.
- App (offscreen, release, 1440x932): the 8 film presets at fit and one at
  1:1 on Big Sur, Manhattan, Niagara and Autumn Dock: screenshots byte-equal
  to base (final tree: Big Sur and Autumn Dock).
- Idle frames with film on (fit and 1:1): 0 tiles painted.
- `film_spatial_test`: same numbers (only times differ).

## Zoomed view (docs/perf/viewport.md)

The film passes support anchored regions (`Frame.anchored`, `FF_ANCHORED`):
the zoomed view renders strips that agree bit for bit with any other region.
`region_reach` is the margin for that (sum of the fine pass reaches);
`encode` can stop after stages 3-4 and 7-8 too (`split34`). The coarse
field ignores the anchored flag.

## Remaining gaps

- Exposure-side drags at the whole window (scene exposure, film exposure,
  push, halation, scatter, bloom, vignette, sharpness) are 12-16 ms GPU:
  coarse field about 4 ms (halation field 2.3, frame analysis 0.9-1.3 ms in
  one threadgroup) + fine passes 8 ms + develop scene and post passes about
  2.5 ms. The 8 ms goal is not met there.
- Stock switch to a new stock at the whole window: 11.4 ms GPU + about 3 ms
  CPU in one frame. Now (c92fab7, docs/perf/viewport.md "Renders in parts")
  the view renders it in parts over 3-4 frames while the last image stays:
  frames 5-9 ms (script `stock`, 11 stocks, Manhattan and Phase One). CPU of
  `film.prepare` for a new stock: 1.5-2.1 ms (prepare_stock 0.2, lights and
  calibration 0.8-1.2, negative curves 0.3-0.4, print curves 0.15); it stays
  on the main thread (it fits the part budget).
- Ideas not done: fuse stage 3 into the stage 2+4 tile load (about 0.9 ms
  at 2880x1864; needs shared shader code with film.metal, which other work
  changes now), a parallel block reduction for the grain mean (changes float
  rounding), a multi-group frame analysis (owned by the scanner work).
- The spatial coarse field lives in a 2-slot cache shared by the view,
  exports and thumbnails. The view now looks its slot up by key on every
  render and rebuilds it when it was taken; an export on the aux queue can
  still write a slot that an in-flight view frame reads.
- Seen in the app, not film: undo / redo of a film preset changes the panel
  but not the image (offscreen run, base and head).
