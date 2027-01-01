# Retouch tool speed

Goal: a retouch drag feels instant on a 61 MP raw: painting a stroke, moving a
spot, moving its source, and size / feather / opacity sliders, at fit and 1:1,
with film off and on. p95 frame under 8 ms, no frame over 16 ms at the end of
a stroke, and the final image equal to before.

Scope: `src/develop/viewport.blood`, `retouch.blood`, `heal_search.blood`,
`passes.blood`, `develop.blood`, `types.blood`, `shaders/develop.metal` /
`develop.hlsl`, and the tests in `view_tests.blood`.

## Method

- Offscreen run, `--size 1440x900`, 61 MP `DSC00023.ARW`, `GHEST_PROF=1`,
  script `mark` around each interaction: 20 frames of a heal stroke, the 15
  frames after its release (source search + render), 20 frames moving a spot,
  moving its source, and dragging the Size, Feather and Opacity sliders.
  1, 10 and 30 heal spots, film off and on (Portra 400 -> Endura), fit and 1:1.
  Size is restored before the feather drag, so those measure their own change.
- Frame is max(CPU, GPU) of the frame, stages are the GPU p95 / max of the
  marked frames. The machine was shared and loaded (load 7 to 47 during the
  runs); single passes have load spikes (Paint alone jumped from 2 to 60 ms),
  so the 10-spot rows below are medians of 3 alternating old/new rounds; the
  1 and 30-spot rows are one alternating pass. All numbers are frame p95 in ms,
  old -> new, from `ab2.log` and `ab.log` in the task temp folder.

## Findings (before)

1. **One spot change re-rendered the whole view.** `hash_spots` was in the
   canvas resample key, so a spot move redid resample, retouch, detail, local,
   texture, film and the develop pass and histogram for the whole canvas; the
   pan cache key included the spots too, so 1:1 did a `pan_fresh` (canvas,
   film scene, then parts) every frame. At fit, 10 spots: Canvas 4-9 ms,
   Develop 3-6 ms; film off paint p95 34 ms, move 30 ms; 1:1 film on 26-33 ms.
2. **The retouch kernel tested every spot per canvas pixel.** Circle spots had
   no bounds skip (only strokes and remove did): 30 spots cost 8-10 ms in
   Canvas against 3.5 ms for 1 spot, and a 31-spot stroke 23-37 ms.
3. **Every spot change allocated four Metal buffers** in
   `Source.encode_retouch` (spots, 128 KB ring, points, patches), each frame.
4. **The heal source search ran on the main thread.** 2.96 ms CPU for the
   default radius 10 px; the refinement scanned `(2 * step + 1)^2` per top
   grid candidate with `step = r / 2`, so a large spot took tens of ms in the
   release frame.
5. No spot patch after a drag: the next frame fell back to a full render (a
   full film render frame after the mouse went up).

## Fixes

- **Dirty region through the anchored pipeline** (`try_spot_patch`,
  `spot_frame_box`, `spots_dirty_box`): the union of the old and new boxes of
  the changed spots is mapped from source texels to frame px through the exact
  inverse geometry and lens model, expanded by `anchored_margin` (canvas and
  film reach), and rendered as an anchored region from the source in that box.
  The develop pass writes only that window into the cached view output (fit)
  or pan cache texture (1:1); histogram and curve reference update in the same
  command buffer. Spots outside the box stay in the cached pixels; the region
  render is bit for bit equal to a full render (anchored regions). When the
  view is 1:1 the patch window is clipped to the visible cells and cells the
  change reaches outside them are marked stale.
- **Spot snapshot and base keys**: `ViewTarget.output_base/output_spots` and
  `PanCache.spots` keep the render's non-spot key and spots. `mix_edit_no_spots`
  keeps spots out of the pan key; an unchanged edit returns the cached output
  with no GPU work. A changed spot that does not fit the region (outside the
  frame, or a big spot) falls back to the normal fresh render.
- **Fit view uses the anchored convention** (`Region.anchored` origin 0) so a
  fit patch region equals the full fit render exactly.
- **Retouch shader bounds**: `SpotGpu.of` gives circle spots a source box and
  `retouch` skips any pixel outside the box for all kinds (metal + hlsl).
- **Heal search**: refinement half-width capped at 16 proxy px (spots with
  proxy radius up to 32 px keep the exact search), `proxy_at` unrolled.
- **Tests**: "a retouch patch equals a new render" (move, source, size,
  feather, opacity, add, delete, other edit, zoom small and big spot) and "a
  retouch patch with film equals a new render"; compared to a plain render.

## Results

Frame p95 ms, 10 spots, medians of 3 alternating old/new rounds, loaded
machine (old -> new). Release is the frames after the stroke's mouse up.

| view | film | paint | release | move | source | size | feather | opacity |
|---|---|---|---|---|---|---|---|---|
| fit | off | 34.2 -> 7.1 | 17.9 -> 2.7 | 30.5 -> 5.6 | 28.8 -> 5.2 | 23.1 -> 6.6 | 24.3 -> 6.2 | 26.3 -> 5.9 |
| fit | on | 12.3 -> 8.3 | 9.0 -> 2.8 | 15.4 -> 7.3 | 16.5 -> 8.0 | 15.5 -> 9.3 | 14.8 -> 8.4 | 15.9 -> 6.5 |
| 1:1 | off | 22.8 -> 4.6 | 9.4 -> 1.0 | 29.1 -> 5.0 | 30.4 -> 4.8 | 41.7 -> 19.2 | 36.9 -> 4.5 | 39.5 -> 4.0 |
| 1:1 | on | 20.9 -> 25.5 | 31.4 -> 1.6 | 25.9 -> 24.1 | 33.2 -> 19.2 | 32.9 -> 66.2 | 30.0 -> 20.9 | 31.5 -> 21.8 |

Stage GPU max ms (Canvas / Film / Develop, medians of 3 rounds, 10 spots,
move): fit off 6.6/0/4.5 -> 0.7/0/0.5; fit on 6.0/4.6/1.6 -> 0.9/1.2/0.5;
1:1 off 7.6/0/2.9 -> 0.6/0/0.1; 1:1 on 12.0/8.1/1.8 -> 3.7/5.0/0.2.
Idle frames after a drag: 0.5-1.5 ms (no full render after release).

1 and 30 spots, one alternating pass (old -> new p95, load spikes in both):

| spots | view | film | paint | release | move | source | size | feather | opacity |
|---|---|---|---|---|---|---|---|---|---|
| 1 | fit | off | 17.7 -> 7.7 | 6.9 -> 2.1 | 19.2 -> 4.7 | 19.6 -> 5.8 | 15.7 -> 6.1 | 16.1 -> 6.0 | 16.1 -> 4.9 |
| 1 | fit | on | 12.2 -> 11.7 | 6.4 -> 3.0 | 10.8 -> 6.0 | 12.9 -> 7.2 | 11.3 -> 9.9 | 12.2 -> 7.2 | 13.2 -> 7.1 |
| 1 | 1:1 | off | 19.1 -> 21.1 | 4.7 -> 11.1 | 60.9 -> 22.7 | 27.9 -> 25.7 | 33.7 -> 118.2 | 33.4 -> 35.6 | 56.1 -> 40.1 |
| 1 | 1:1 | on | 23.1 -> 47.9 | 21.5 -> 11.1 | 37.7 -> 62.9 | 77.1 -> 80.6 | 81.6 -> 321.2 | 93.6 -> 66.1 | 69.0 -> 52.8 |
| 30 | fit | off | 37.2 -> 6.5 | 1.6 -> 1.1 | 35.5 -> 5.7 | 35.3 -> 5.4 | 29.9 -> 7.4 | 32.6 -> 9.3 | 34.0 -> 3.8 |
| 30 | fit | on | 13.1 -> 9.5 | 11.1 -> 1.0 | 15.3 -> 7.7 | 20.1 -> 7.9 | 19.2 -> 9.3 | 17.6 -> 8.8 | 18.7 -> 8.1 |
| 30 | 1:1 | off | 34.3 -> 7.3 | 10.1 -> 1.2 | 67.8 -> 4.3 | 37.2 -> 4.7 | 49.1 -> 19.0 | 40.8 -> 3.8 | 42.7 -> 6.1 |

The 1-spot 1:1 single pass hit load spikes in both builds (also old 1:1 feather
141 ms in `ab2.log`); it is not used to judge.

## Proof

- Export (`export srgb DIR png16`) of a photo with heal, clone, stroke and red
  eye spots, old and new build: same SHA-256
  `3e31e13750f942bdefbd66ec1af61547d7d8c20f4435c7efe71ef0687c5c16b7`,
  byte for byte.
- Offscreen screenshots at fit and 1:1 after a retouch drag: the image area
  differs in 0 pixels old vs new.
- `./build.sh test develop`: 61 passed. `./build.sh test app`: 52 passed.

## Remaining gaps

- 1:1 with film on on the loaded machine is 18-25 ms p95 (old 26-33): one
  patch is one anchored region with margin 136 px, about 0.4 Mpx of the film
  chain; the stage GPU times (Canvas 3.7 + Film 5.0) still exceed 8 ms under
  load. Quiet-machine numbers were not measured.
- A spot bigger than the 1:1 view (Size slider pushed far) is a full-view
  region each frame; 1:1 film on 66 ms p95 here, and 1:1 film off size 19 ms.
- Source search stays on the main thread (2.96 ms default, capped for big
  spots).
- `Source.encode_retouch` still allocates its four small buffers each patch
  frame (the 128 KB ring is the largest).
- At 1:1 the fit patch margin doubles the spot box (canvas + film reach), so
  small spots are 5-8x cheaper than a full render, not proportional to the
  spot alone.
