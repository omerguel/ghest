# Zoom and pan (zoomed view)

Goal: every frame under 8 ms at 120 Hz where possible, never over 16 ms,
while the user zooms and pans, with film on and off, and the image always
at full device resolution and full quality. A zoomed frame must be the same,
pixel for pixel, as a fresh render of the same view.

Scope: `src/develop/viewport.blood` (the cache), `src/develop/develop.blood`
(`render_step`, anchored regions), `src/develop/passes.blood`,
`src/develop/film.blood`, the anchored paths of `develop.metal` and
`film.metal`, `src/film/engine.blood` (render parts), `src/app/viewer.blood`.

## Method

- Offscreen app runs at the whole window, 1440x932 pt at 2x (2880x1864 px),
  `GHEST_PACE=120`, frame profiler stages (`GHEST_PROF=1`, script `mark`).
- Script `pan`: Z at the cursor (1:1), a mouse drag pan of 60 frames, a
  trackpad scroll pan of 60 frames, 6 wheel notches of zoom (2.3x), a drag
  pan at 2.3x, a pinch zoom out, 30 idle frames. Film on (default stock and
  print) and off.
- Photos: PhotoTraces 01 Manhattan (3456x2304 raw), Phase One IQ3 JPEG
  11608x8708, iPhone HEIC (IMG_8776).
- `GHEST_PANLOG=1` prints each strip and recenter of the cache;
  `GHEST_NOPANCACHE=1` turns the cache off (A/B of the cache alone).
- `tools/film_test pan` (exactness, below), `panbench` (GPU ms and film
  encoders per pan step, `FT_ZOOM`, `FT_STEP`, `FT_PHOTO`). This program of the Odin version is
  not in this repository; the exactness checks are tests of `src/develop`.
- The machine ran other heavy jobs (load, 6.6 of 8 GB swap in use), so the
  tables give medians of alternating rounds (main, new, main, new).

## Findings (before)

1. **Every pan step re-rendered the whole visible region.** The canvas
   region was the visible part plus a margin, so a 1 px pan gave a new
   region: resample, noise reduction, sharpening, texture base, the film
   scene pass and all fine film stages (3-11), the develop pass and the
   histogram ran again. Film 6-20 ms GPU per step (Phase One at 2.3x:
   Film 20 ms), canvas 1-5 ms, develop 1.5-2 ms, painter 2 ms. The coarse
   field, the frame analysis and the tables did not rebuild (they do not
   depend on the region). No texture reallocation per pan step (same
   region size), no synchronous decode (full resolution loads async).
2. **The zoomed image depended on the pan position.** The canvas origin was
   folded into float maps (`c2p`, `c2o`, `c2v`, resample rows, film
   `origin_px`), so float rounding changed with the pan; the color noise
   reduction blocks, the texture pyramid and the film half-resolution
   fields were aligned to the canvas origin, not the frame. Two pans gave
   different values in almost every overlap pixel: up to 0.001 (film off)
   and 0.009 (film on, linear) on a synthetic photo. The image shimmered
   while panning, and no cache could be exact.
3. **Zoom steps** (wheel, pinch) rendered the whole view at the new scale in
   one frame: 25-60 ms GPU with film on the Phase One file.
4. With film on, a drag used a half-size draft (docs/perf/edit.md); at zoom
   too.

## Fixes

### 1. Anchored regions (56949bc)

A zoomed render uses an anchored region (`Region.anchored`,
`canvas_affine`):

- The maps are in frame px; the shaders add the integer region origin
  (`anchor`) to the canvas pixel first (`float2(int2(gid) + anchor) + 0.5`),
  so a frame pixel sees the same float math in every region. Resample rows
  and film `c2p` carry the anchor in their free `w` column.
- Film origins are whole 1/256 px plus the integer anchor, so the
  `origin + gid` sums of the film passes are exact.
- Region origin and size on a 64 px frame grid (`REGION_ALIGN`): the 2^k
  block stages (color NR, texture base, film half-resolution fields) see the
  same blocks in every region.
- Canvas-sized textures are read in texel units with exact weights
  (`sample_bspline_px`, `bilinear_px`) instead of the sampler (the sampler's
  normalized coordinates depend on the texture size). Two fast-math
  divisions that depended on the region size became exact products (the
  inhibitor half-resolution scale, the grain mean block).
- Margin = canvas reach (`canvas_reach`: NR, sharpening, texture base) +
  film reach (`film.region_reach`: stages 2+4, DIR, 7-8, grain mean).
- The coarse field does not see the anchored flag (it covers the whole
  frame): a field built by a zoomed render equals one built at fit.
- Fit view and exports keep their old kernels: the anchored code paths are
  separate template instances (`develop_anchored`,
  `develop_scene_anchored`) and flag branches. Fit screenshots are byte
  equal to main.

### 2. Zoomed view cache (e6c3d1a, e53f2bd)

The strips below are the first design; a grid of cells replaced them (see
"Cell grid" below).

`develop.render_view` keeps the develop output of a zoomed view in a cache
texture: the view plus `PAN_AHEAD` (384 px) on each side, in frame px of one
content key (source, params, zoom, look generation). New content renders the
visible part on the view canvas (its stage caches serve the next step of an
edit drag). A pan step:

- renders only the strips the view uncovers, to the view edge plus
  `PAN_STEP` in the pan direction (the next frames need no strip), on a strip
  canvas with sizes on a `STRIP_ALIGN` (64 px) grid;
- in frames without a missing strip, renders one strip ahead of `PAN_STEP`
  (256 px): pan direction first, then the largest gap. The strip ahead
  renders in tiles of `STRIP_TILE` (1024 px) along its length, one tile a
  frame; its band joins the valid rect after the last tile. The schedule
  depends on the view only, not on GPU timing;
- recenters the cache (a GPU copy of the rendered part, about 0.5 ms) when
  the view comes within `RECENTER_PX` (128 px) of the edge it moves to.

The app draws the visible part of the cache texture (`ViewResult.offset`).
The histogram runs on the visible part when it changes. The clipping
overlay takes the plain path (it writes into the output).

### 3. Renders in parts (e6c3d1a, 6596047, a024a39)

A film render that costs more than a frame runs in parts over frames
(`split`, from c92fab7); the app shows the last finished image until the
last part is done, and a render keeps the inputs it started with, so every
render finishes (`Pending` in viewer.blood). Zoomed views take smaller
parts: new canvas + scene pass; stages 3-4; stages 5-6; stages 7-8; output
and develop pass. Zoom steps on the Phase One file: 40 ms GPU in one frame
-> parts of 4-9 ms.

## Proof of pixel identity

`tools/film_test pan` (synthetic detail image, Manhattan raw, Big Sur,
Autumn Dock, iPhone ProRAW DNG, iPhone HEIC, Phase One JPEG):

- 9 looks (film off, NR + texture + clarity, digital grain, film, grain +
  bloom, texture with CineStill, slide with halation and wide DIR, B&W scan
  with strong sharpening, border + crop) x zoom 1, 2.3, 0.77 and 4: two
  pans, overlap max diff 0 (before: up to 0.009 in all pixels).
- The app's view (`render_view`, split as in the app) after 279 steps (pan
  steps of 1 to 90 px with strips ahead and recenters, a zoom step, an
  exposure change): visible pixels equal a fresh `render` of the same view,
  max diff 0.
- A coarse field built by a zoomed render equals one built at fit.

In the app (offscreen screenshots, image area):

- Pan path with the cache vs `GHEST_NOPANCACHE=1`: byte equal.
- After a pan, the view vs a fresh render of the same view (forced by a
  value round trip): 0 px differ (Manhattan, Phase One, HEIC).
- Fit view, film off / on / grain + halation + texture + sharpening / B&W:
  byte equal to main.

## Results

Frame ms (max of CPU and GPU per frame), p95 = median of 2 alternating
rounds, max = worst of the rounds. Main = 8c95fb5 (before this work), new =
e53f2bd. Script `pan`, whole window 2880x1864.

| photo | film | case | main p95 | main max | new p95 | new max |
|---|---|---|---|---|---|---|
| Manhattan raw | on | pan 1:1 drag | 14.0 | 19.5 | 4.5 | 6.2 |
| Manhattan raw | on | pan 1:1 scroll | 14.1 | 16.9 | 4.4 | 11.2 |
| Manhattan raw | on | wheel zoom 1:1 -> 2.3x | 26.0 | 73.2 | 6.8 | 9.1 |
| Manhattan raw | on | pan 2.3x drag | 18.8 | 75.0 | 6.8 | 16.7 |
| Manhattan raw | on | pinch zoom out | 22.8 | 44.2 | 5.1 | 8.7 |
| Manhattan raw | off | pan 1:1 drag | 6.2 | 11.3 | 5.1 | 6.3 |
| Manhattan raw | off | pan 2.3x drag | 6.9 | 12.4 | 5.2 | 6.9 |
| Manhattan raw | off | pinch zoom out | 6.6 | 8.3 | 7.2 | 14.3 |
| Phase One 100 MP | on | pan 1:1 drag | 16.4 | 20.9 | 5.1 | 12.1 |
| Phase One 100 MP | on | pan 1:1 scroll | 15.7 | 24.9 | 7.5 | 16.0 |
| Phase One 100 MP | on | wheel zoom 1:1 -> 2.3x | 41.4 | 134.7 | 8.3 | 11.2 |
| Phase One 100 MP | on | pan 2.3x drag | 37.2 | 57.6 | 11.5 | 15.0 |
| Phase One 100 MP | on | pinch zoom out | 42.6 | 62.0 | 5.6 | 7.2 |
| Phase One 100 MP | off | pan 1:1 drag | 6.1 | 7.4 | 4.2 | 6.3 |
| Phase One 100 MP | off | pan 2.3x drag | 6.5 | 7.2 | 4.4 | 6.7 |
| Phase One 100 MP | off | wheel zoom 1:1 -> 2.3x | 5.6 | 7.3 | 5.8 | 6.4 |
| iPhone HEIC | on | pan 1:1 drag | 10.6 | 15.0 | 4.3 | 26.6 |
| iPhone HEIC | on | pan 1:1 scroll | 10.4 | 15.0 | 4.2 | 24.3 |
| iPhone HEIC | on | wheel zoom 1:1 -> 2.3x | 30.7 | 38.8 | 5.4 | 8.4 |
| iPhone HEIC | on | pan 2.3x drag | 46.9 | 107.9 | 5.8 | 18.4 |
| iPhone HEIC | on | pinch zoom out | 32.6 | 50.5 | 5.3 | 8.6 |
| iPhone HEIC | off | pan 1:1 drag | 5.9 | 9.1 | 4.3 | 6.8 |
| iPhone HEIC | off | pan 2.3x drag | 6.1 | 7.6 | 4.6 | 5.1 |

Idle frames: 0 tiles painted, frame 0.1-0.5 ms (main and new). Film off
rows not in the table are within 1 ms of main (p95 4-7 ms).

Strips ahead, policy A/B (3 rounds, film on, pan 2.3x drag p95 / max):
always in parts 11.2-11.5 / 14-18 ms (the cache fills slowly and urgent
strips come in the pan); always whole 6.6-11.1 / 13-18 ms (a whole strip on
the Phase One file at 2.3x takes 13-15 ms); whole unless such frames take
over 11 ms (final) 6.7-7.2 / 12-23 ms.

Zoomed slider drags at 1:1 (script `zdrag`, film on, 60-frame sweep, 2
rounds). Main renders these drags as a half-size draft; new is full
resolution:

| photo | control | main p95 | main max | new p95 | new max |
|---|---|---|---|---|---|
| Manhattan raw | exposure | 6.6 | 18.5 | 7.0 | 10.7 |
| Manhattan raw | film exposure | 6.1 | 17.3 | 7.8 | 11.2 |
| Manhattan raw | film grain | 6.4 | 10.2 | 7.0 | 10.4 |
| Manhattan raw | halation | 6.5 | 18.7 | 7.3 | 9.6 |
| Manhattan raw | print exposure | 5.5 | 8.3 | 6.4 | 7.5 |
| Phase One 100 MP | exposure | 6.9 | 22.7 | 7.5 | 10.5 |
| Phase One 100 MP | film exposure | 6.9 | 22.1 | 7.6 | 13.6 |
| Phase One 100 MP | film grain | 6.9 | 17.4 | 7.3 | 10.8 |
| Phase One 100 MP | halation | 6.5 | 22.5 | 6.9 | 9.8 |
| Phase One 100 MP | print exposure | 4.9 | 8.4 | 6.6 | 7.7 |

After the release the new build renders the strips ahead again for the new
value: p95 4-6 ms for about 60 frames (main 0.2-0.8 ms).

Stock switch at fit (script `stock`, 11 stocks, 2 rounds): main worst
p95 4.8 / max 23.9 ms (Manhattan), 3.6 / 19.4 ms (Phase One); new 7.8 /
10.4 ms and 7.0 / 10.6 ms (the switch runs in 3-4 parts while the last image
stays).

## Large view (window 2718x1138 pt, 5436x2276 px)

Problems on this view (before): a strip ahead was 128 x 2578 px (region
384 x 2816, 1.1 Mpx) in one frame, and ran in parts when a frame was slow
(the same strip logged 4-5 times). An urgent strip 27 px wide rendered 256
px wide (margins and alignment). A diagonal drag uncovered a band 20 px tall
and 4800 px long each frame (region 5120 x 384).

Changes: `PAN_STEP` 128 -> 256 px and `STRIP_ALIGN` 128 -> 64 px (less margin
per px); urgent strips reach `PAN_STEP` past the view in the pan direction;
strips ahead in tiles of `STRIP_TILE` (1024 px), one a frame; the strip
timer (frame GPU time, painter included) is gone; `RECENTER_PX` keeps the
old recenter distance (with `PAN_STEP` at 256 the cache recentered 5 times
per run, now 3, as before).

Script: user script (window centre, wheel zoom, slow drag 60 frames, fast
drag 30 frames, scroll 60 frames), film on, `GHEST_PROF=1`. Render = Canvas +
Film + Develop GPU ms, stage max = worst frame of the mark. Frame = max of
CPU and GPU per frame, painter included. Two rounds on a machine under load
(load 9-11, other builds running); base = 49b756c.

| photo | round | mark | base frame p95 / max | new frame p95 / max | base render max | new render max |
|---|---|---|---|---|---|---|
| Manhattan | 5 | settle | 17.3 / 21.2 | 12.0 / 32.5 | 10.6 | 4.4 |
| Manhattan | 5 | drag slow | 21.5 / 31.0 | 26.8 / 33.7 | 10.8 | 8.3 |
| Manhattan | 5 | drag fast | 12.8 / 13.3 | 13.6 / 15.4 | 5.4 | 4.3 |
| Manhattan | 6 | settle | 20.3 / 33.3 | 9.5 / 14.2 | 9.7 | 2.9 |
| Manhattan | 6 | drag slow | 63.2 / 81.4 | 12.5 / 13.0 | 11.3 | 4.2 |
| Manhattan | 6 | drag fast | 29.2 / 39.3 | 6.1 / 6.9 | 10.9 | 2.4 |
| IMG_0073 | 4 | settle | 13.5 / 17.6 | 9.1 / 19.6 | 6.3 | 2.5 |
| IMG_0073 | 4 | drag slow | 35.4 / 39.2 | 14.9 / 18.7 | 11.8 | 10.6 |
| IMG_0073 | 4 | drag fast | 7.8 / 12.3 | 7.2 / 7.4 | 4.9 | 2.9 |
| 1440x932 | 5 | settle | 4.5 / 5.5 | 5.4 / 6.7 | - | - |
| 1440x932 | 5 | drag slow | 3.7 / 4.5 | 3.7 / 3.7 | - | - |
| 1440x932 | 5 | drag fast | 4.1 / 4.6 | 3.3 / 3.3 | - | - |

Round 5 settle frame max (32.5 ms) is above its render max (4.4 ms): the
frame spike is not from the cache render. The machine was busy in that run.
At 1440 the render stages are sparse (p95 0), so only frame numbers are
shown.

Strip area per drag (Manhattan, deduplicated parts): drag slow 11-14 Mpx
(base 13-15), drag fast 3.4-4.6 Mpx (base 12-16). At 1440, settle strip area
7.5 Mpx (base 9.7); its frame p95 is about 1 ms higher because the work is
spread over more frames.

Largest strip canvas region (one call): Manhattan 2.02 -> 1.20 Mpx (a strip
ahead, 448 x 2688), 1440 0.98 -> 0.54 Mpx, IMG_0073 2.02 -> 1.99 Mpx (still a
full-width band, see the gaps). No texture was added; `PAN_AHEAD` is
unchanged.

Exactness:

- `tools/film_test pan`: all checks pass. Overlapping renders max diff 0;
  the cache equals fresh renders in 279 steps (494 frames), max diff 0; the
  coarse field is equal. Run on the final constants.
- App, 2718x1138, Manhattan and IMG_0073: viewer rows (the view, not the
  filmstrip) are byte equal between the cache and `GHEST_NOPANCACHE=1`, and
  between the cache and a fresh render after an exposure round trip. The
  filmstrip rows differ between the no-cache run and the cache run; base
  shows the same difference.

Remaining gaps:

- IMG_0073 (margin 64-92 px) still renders a full-width urgent band in a
  diagonal drag (region 5184 x 384, about 2 Mpx, one frame). Peak 10.6 ms.
  A band ahead of the view must span the whole valid width, and valid is a
  rectangle. Fix idea: a valid set of two rects, so the visible part of a
  band renders first and the rest in tiles.
- The painter adds 3-8 ms GPU per frame (docs/perf/ui.md). Frame p95 in a
  drag stays above 8.3 ms even when the render stages stay under 4 ms.

## Cell grid (window 2718x1138 pt, 5436x2276 px)

Problems of the strips (before, 17cd68e): IMG_0073, cmd+wheel 6 notches,
slow diagonal drag: frames with two urgent full-length strips at once (after
a recenter: 384 x 2496 + 5056 x 512 regions, 13 ms). The margins (67-92 px
film + canvas reach) and the 64 px grid made a 1024 x 256 tile render a 1280
x 512 region (2.5x). A recenter dropped the strip in progress and its done
tiles, and left both leading sides empty at once. The valid area was one
rect, so a band ahead had to span the whole valid width.

Changes (`src/develop/viewport.blood`):

- The cache box is a grid of `CELL` (64 px) cells, each rendered or not.
  Cells start at frame px `margin mod 64`: a cell rect minus the margin
  starts on the region grid, so a job adds `ceil64(2 * margin)` px per axis
  (192 for 67-92 px margins; the strips added 256).
- Urgent work (missing cells of the view) renders only those cells, as
  maximal rects; a thin rect on the leading edge of a pan reaches
  `max(12 frames of speed, 128)` px ahead.
- Jobs ahead: the missing cells of one 512 px square (`CHUNK`) per job,
  within a cost budget per frame (px of the job regions, margins included:
  300k + 2 px per px of view the pan uncovers a frame, at most 700k; 1M when
  the view is still). Order: frames until the pan at its speed shows the
  square; squares not on the way of the pan (or a still view) after those,
  nearest first. A job that does not fit is halved down to 256 px; a thin
  rect (the edge of the first render) takes the next square outward.
- The box moves in whole squares on a grid set by the first render of the
  content, so jobs stay whole squares. On a pan axis it steps once the room
  ahead is under 12 frames of speed + 128 px and a step leaves the view
  inside (a fast pan gets all the room ahead, a still view keeps its box); a
  step that gains under 256 px of frame waits until the room is under 128 px.
  Both axes step in one copy when the second is near too. The copy keeps all
  rendered cells that fit; a frame with a copy (3-4 ms GPU at this size)
  renders no cells ahead.
- A cell sliver under 32 px at a frame edge belongs to the next cell; the
  texture keeps 32 px around the box for it, so the px of a cell never change
  when the box moves.
- New content (zoom, edit) renders the cells of the view on the view canvas,
  as before (stage caches for edit drags).

Zoom with film (`src/app/zoom.blood`, `src/app/viewer.blood`): the wheel goes
to its target at once (each eased step started a 5-part render that was
never seen for long), and a render in parts that has done one part starts
again when the zoom moves by 10% or more (a wheel notch; a pinch moves 3-4%
a frame, so its renders finish).

Not done: new-scale tiles shown over the old image. Without a scaled copy
of the old image, the tiles meet the old scale at their edges (the content
jumps by the zoom ratio at each tile edge, a mosaic during a pinch); with a
scaled copy, the user sees a resampled, lower-resolution image (rule: never
a draft). A zoomed film render here is about 75 ms GPU (canvas 16-24, film
stages 3-8 and output 40-50, develop 5): with the whole view in 5 parts,
the parts of 10-28 ms are the frame times of a zoom step. Smaller parts need
splits in `src/film/engine.blood` (stages 7-8, output) and the canvas.

Script `pan` (one command per line): wait, film on, wheel 6 notches at
(1359, 560), 30 frames (mark zoom), 60 frames (settle), drag 300 x 200 pt
in 60 frames (diag-slow), back in 30 (diag-back), 700 x 400 pt in 20
(diag-fast), 60 frames (idle). Script `pinch`: +0.5 and -0.5 in 20 frames,
20 frames each. Script `zoom`: wheel +6, -3, +1 notches, 30-40 frames each.
Frame = max of CPU and GPU per frame (painter included), p95 = median of 2
alternating rounds (base, new, base, new), max = worst. Fresh = frames that
render new content (to the last frame of the new zoom). Base = 17cd68e,
new = 554e488. Release build:

| photo | mark | base p95 / max | new p95 / max | base / new Paint p95 | fresh base / new |
|---|---|---|---|---|---|
| IMG_0073 | diag-slow | 11.0 / 26.5 | 7.4 / 10.4 | 6.8 / 6.9 | |
| IMG_0073 | diag-back | 5.6 / 6.5 | 5.0 / 5.4 | 3.0 / 3.4 | |
| IMG_0073 | diag-fast | 11.0 / 21.4 | 6.6 / 7.3 | 4.0 / 4.4 | |
| IMG_0073 | settle | 3.0 / 4.0 | 0.4 / 0.5 | 0 / 0 | |
| IMG_0073 | idle | 1.3 / 2.7 | 0.5 / 2.4 | 0 / 0 | |
| IMG_0073 | wheel +6 | 15.3 / 19.7 | 12.2 / 18.6 | 4.0 / 1.4 | 30 / 12 |
| IMG_0073 | wheel -3 | 20.8 / 23.6 | 11.4 / 16.1 | 5.2 / 1.0 | 25 / 7 |
| IMG_0073 | wheel +1 | 13.9 / 18.4 | 11.5 / 14.4 | 3.3 / 0.7 | 20 / 5 |
| IMG_0073 | pinch in | 25.2 / 29.5 | 20.4 / 23.5 | 4.7 / 5.0 | 55 / 37 |
| IMG_0073 | pinch out | 23.5 / 27.0 | 23.6 / 33.3 | 5.1 / 5.4 | 25 / 25 |
| Manhattan | diag-slow | 6.7 / 12.4 | 7.0 / 12.3 | 6.0 / 6.0 | |
| Manhattan | diag-back | 8.3 / 10.5 | 7.3 / 7.5 | 5.3 / 5.8 | |
| Manhattan | diag-fast | 14.5 / 24.4 | 6.2 / 7.3 | 4.0 / 3.0 | |
| Manhattan | settle | 5.0 / 9.0 | 0.6 / 1.1 | 0 / 0 | |
| Manhattan | wheel +6 | 18.8 / 27.8 | 12.8 / 21.0 | 4.1 / 1.3 | 30 / 10 |
| Manhattan | wheel -3 | 13.4 / 16.5 | 13.2 / 17.4 | 3.4 / 1.0 | 25 / 7 |
| Manhattan | wheel +1 | 16.4 / 18.2 | 13.2 / 16.3 | 4.5 / 0.9 | 20 / 5 |
| Manhattan | pinch in | 24.9 / 29.6 | 29.4 / 37.0 | 6.5 / 5.7 | 55 / 35 |
| Manhattan | pinch out | 28.4 / 41.1 | 33.7 / 60.6 | 5.8 / 5.7 | 25 / 25 |

Debug build, pan marks (same rounds): IMG_0073 diag-slow 8.4 / 16.6 -> 6.5 /
8.7, diag-back 8.2 / 10.1 -> 4.6 / 5.5, diag-fast 11.5 / 18.1 -> 5.7 / 7.1;
Manhattan 7.2 / 17.0 -> 6.6 / 10.5, 9.1 / 11.5 -> 6.6 / 7.6, 17.8 / 23.3 ->
7.0 / 9.9.

Render stages (Canvas + Film + Develop, worst frame of each stage summed),
release: diag-fast 21-25 ms -> 3-7 ms, diag-slow 7-8 -> 5. In the new runs
no urgent cell rect on IMG_0073, one 382 x 479 px on Manhattan (diag-fast,
the frame corner). The frames over 8.3 ms in pans are painter frames
(Ui 3-5 + Paint 5-7 ms GPU, no render) or a recenter copy (3-4 ms) or one job
ahead (2-4 ms) plus the painter. Film off (IMG_0073, 2 rounds): equal to
base (p95 6.5-7.3 both, painter 5-7 ms).

Pinch at this size is GPU bound by the 5-part renders (p95 20-34 ms in
both). Three more alternating rounds of the Manhattan pinch: median p95 in
21.8 -> 22.4, out 21.4 -> 21.4; the cell-rounded first render adds about 2%
region. The wheel reaches the final image in 5-12 frames instead of 20-30.

Memory: two cache textures of the box (view + 768 px, up to a 512 multiple,
+ 64 px edge): 5184 x 3136 x 8 B = 130 MB each for IMG_0073 here (base
4924 x 2648, 104 MB); the strip canvas is smaller (jobs up to 704 x 704 px
regions; base strips up to 5184 x 384).

Exactness (final build):

- `tools/film_test pan`: the app's view path now also checks every rendered
  cell of the cache (not only the visible part) against fresh renders of
  views that tile the cache, every 4th step; new moves: a slow and a fast
  diagonal and a reversal without idle frames. 549 steps, about 1360 frames,
  97860 cells (synthetic) and 101290 cells (Manhattan raw): max diff 0. The
  overlap and coarse field checks pass.
- App, 2718x1138, IMG_0073 and Manhattan, film on: 5 screenshots each (after
  the zoom, after each drag, after an exposure round trip) are byte equal
  over the whole window between the cache and `GHEST_NOPANCACHE=1`.

## 1:1 view of the panels

`Develop.render_side` renders a second view into its own target, with the film
tables, the analysis and the coarse film field of the main view. So it renders
the edit that the main view shows, and never between two parts of a main render:
there the field is the one of the next edit, and both views would build it again.

In a drag:

- A main render in parts (film) gives the frame after its last part to the view.
  No frame has both.
- A drag of a row beside the view: one render of the view for each image of the
  photo. Any other drag (Basic, Geometry, wheels, curves): one each 0.1 s.

New images of the photo in a drag of 1.5 s. Window 3416x1400 at 1x, photo
1313x877 px, view 844x588 px, `GHEST_PACE=120`:

| Drag             | View off | View on |
|------------------|---------:|--------:|
| Exposure         |      182 |     182 |
| Sharpen          |      102 |     102 |
| Exposure, film   |       37 |      35 |
| Rotate, film     |       37 |      34 |
| Sharpen, film    |       37 |      31 |

A drag in the view itself renders in each frame (GPU 2.2 ms p50, no film). Idle
frames paint nothing. Held arrow keys decode the same photos as without the view.

## Remaining gaps

- Single frames of 15-27 ms remain at the start of a fast pan right after a
  zoom, film on (HEIC 1:1, Phase One and Manhattan 2.3x, one round of two):
  the cache is not full yet in the pan direction, so cells must render at
  once. (Strips; not measured again with the cell grid at 1440x932.)
- A zoom step with film renders in up to 6 parts: on the large photos the
  image follows a pinch or the wheel at about 20-30 updates per second
  (each frame stays short at 2880x1864; 10-28 ms at 5436x2276, see "Cell
  grid"). The brief's "old image for one frame only" is not met for film at
  zoom; a full zoomed film render is 20-40 ms of GPU on this machine (75 ms
  at 5436x2276).
- A recenter copy of the cache costs 3-4 ms GPU at 5436x2276 (a 512 px step,
  about 13 Mpx). Fix idea: copy the visible cells in the step frame and the
  rest over the next frames (cells "in the old texture").
- The painter repaints all image tiles on each pan step: 2-5 ms GPU at the
  whole window (docs/perf/ui.md).
- After each change at zoom, the cache renders its cells ahead again (GPU
  work for about 20-60 frames, no repaint). Memory: two cache textures of
  the box (the view plus 768 px, up to a 512 px multiple, plus a 64 px edge:
  about 104 MB each at 2880x1864, base 77 MB) and a strip canvas; they are freed at fit.
- Zoomed screenshots differ from main by float rounding (main's zoomed
  image changed with the pan by up to 0.009); fit and exports are byte
  equal.
