# Edit path performance

Goal: when a value changes (slider drag, toggle, preset, history), every
frame is under 8 ms at 120 Hz and no frame is over 16 ms.

## Update: full resolution drags (no draft)

The user saw the drag image get softer: with film on, a drag (7cec911) and
quick value steps (ef843a4) rendered a half-size draft with a 512 px coarse
field. Both are gone (`View.draft`, `DRAFT_SCALE`, `DRAFT_HOLD`,
`Source.film_draft` removed). Every frame of a drag now renders at device
resolution with the same pipeline as the rest frame:

- A film render that costs more than a frame runs in parts over frames
  (`develop.render_view` with `split`, from c92fab7): new tables or canvas;
  coarse field; stages 3-6; stages 7-8 and the output. The zoomed view takes
  smaller parts (docs/perf/viewport.md). The app keeps the last finished
  image on screen until the last part is done, and a render keeps the inputs
  it started with (`Pending`, viewer.blood), so every render finishes and the
  image follows a drag at 30-60 updates per second with every frame short.
- No other place shows less than the final render: the view is device px at
  fit and zoomed, the analysis proxy and the coarse field sizes do not
  change with a drag, sharpening and noise reduction run on every render.
  Only while a photo loads, the preview (at least display size at fit) shows
  before the full resolution.

Proof: offscreen screenshots of a frame during a held drag (film exposure,
exposure; fit and 1:1) and of the frame at rest with the same value are
byte equal (Manhattan, Phase One, HEIC); fit screenshots at rest are byte
equal to main.

Edit bench (`tools/edit_bench/ab.sh`, EXTRA "--size 1440x932 --dpi 2",
2880x1864 px, Manhattan raw, 2 alternating rounds, median), frame ms, main
(half-size draft with film) vs new (full resolution):

| control | main p95 | main max | new p95 | new max |
|---|---|---|---|---|
| exposure | 5.8 | 6.7 | 6.1 | 7.5 |
| sharpen | 6.5 | 7.3 | 6.7 | 7.8 |
| exposure, film on | 6.9 | 17.1 | 7.0 | 8.3 |
| sharpen, film on | 6.4 | 13.4 | 8.3 | 9.4 |
| film exposure | 7.0 | 15.7 | 6.2 | 10.5 |
| film push | 6.8 | 16.3 | 7.6 | 11.1 |
| inhibitor radius | 5.5 | 7.8 | 8.5 | 9.5 |
| halation | 6.4 | 15.3 | 7.0 | 8.4 |
| film grain | 4.5 | 8.4 | 6.8 | 7.4 |
| printer lights | 4.8 | 7.9 | 6.6 | 7.4 |
| print exposure | 5.1 | 10.6 | 6.2 | 8.4 |
| border | 7.7 | 23.8 | 8.5 | 14.1 |

All 83 controls (dev, film, devfilm): p95 at most 9.0 (main) and 8.5
(new); frames over 16 ms: 10 controls (main, the full render after the
release) and 0 (new); max over 12 ms: 23 and 1. With film on, a drag costs
more GPU than the draft did (p95 +1 to +3 ms on print and grain controls),
in exchange for the full image.

Zoomed drags at 1:1 (script `zdrag`, film on, 2 rounds): see
docs/perf/viewport.md.

## Method

- Frame profiler `src/app/perf.blood`, on with `GHEST_PROF=1` or the script
  command `mark`. It records the CPU time of each frame and of each develop
  stage, and the GPU time of each part of the frame: the frame command
  buffer is split at the stage ends (`develop.stage_hook`,
  `gpu.split_frame`). Stages: Pre (uploads, film previews), Analysis,
  Canvas, Film_Tables (film `prepare`), Film_Scene (coarse scene),
  Film_Field (coarse field and frame analysis), Film (film chain on the
  canvas), Develop (develop pass, histogram), Ui (text atlas), Paint
  (painter, present). A window prints the frames over 8 ms.
- Edit bench `tools/edit_bench`: every control is swept over its range in
  60 frames at 120 Hz with the mouse held (script `sweep`), then 100
  frames run after the release. Groups: dev (develop sliders, film off),
  film (film controls, default stock and print), devfilm (develop sliders
  with film on), scan, slide, bw. Photo: PhotoTraces 01 Manhattan Skyline
  (3456x2304 raw), offscreen 1440x900 pt at 2x.
- The machine ran other heavy GPU and CPU jobs during all runs. The two
  builds ran in turn (A B A B) on the same load. One load spike can make a
  full round 3 to 10 times slower (in one round the painter alone took
  39 ms GPU per frame; it normally takes 1 ms), so the tables give the
  median of the rounds and the best round.

"frame" = max(CPU, GPU) time of the frame. p95 and max are over the 62
frames of a sweep.

## Findings (by impact)

1. **Film on: every drag step runs the full film chain at view size.**
   Film-on drags cost 12-35 ms GPU per frame on a quiet machine (40-80 ms
   under load). Per step: Film (fine chain on the canvas) 8-15 ms, and for
   controls that change the scene-referred input (exposure, tone, WB,
   clarity, dehaze, push, contrast, interlayer, halation, bloom, boost,
   scatter, vignette, bleach) also Film_Field (1024 px coarse field)
   8-13 ms. Develop 1-2 ms, Paint 1-3 ms. No pass ran without need: the
   caches already skip the field for grain, print and output controls, and
   the film for curve, HSL, grading and vignette (develop-only) controls.
   The cost is the full-size work itself.
   Fix: draft render during a drag (below).
2. **Coarse field slots were too few, and an evicted field was still used.**
   The film engine has a small LRU of coarse field slots shared by the
   view, thumbnails and exports. A `film.Coarse` kept using its field after
   another field took the slot (wrong field, or a crash in `film::encode`
   when the slot textures were resized). The draft field made this happen
   in 2 of 3 runs. With 2 slots, the thumbnail export after each edit also
   evicted the view field, and the next view frame rebuilt it (13.5 ms GPU
   for nothing).
3. **One frame of input latency.** The center view rendered before the
   panels, so a slider value set in frame N showed in frame N+1.
4. **A held, still drag ran frames with no change at full speed.** While a
   widget holds the mouse, `ui.wants_redraw` is true, and frames with no
   change do not present (no vsync wait), so the loop spun on the CPU.
5. **Quick single steps (preset hover, wheel, arrow keys, undo repeat) with
   film on** each rendered the full film chain.
6. Smaller items, measured and left as they are (all in budget):
   - Sidecar save (JSON, atomic write) 0.4-1.6 ms on the UI thread, once,
     0.6 s after the last change. Thumbnail refresh with film: 3.5-5 ms
     CPU (its export builds its own film tables); without film 0.5 ms.
   - Catalog save: 2.3 ms for the 11 047-photo catalog, 1 s after a change.
   - History push per drag step: one struct compare, merges into one step.
   - Edit_Params hashing per frame: under 0.1 ms CPU (Develop stage CPU).
   - Histogram: GPU in the develop pass, read back without a wait.
   - No `waitUntilCompleted` on the UI thread in the edit path.

## Fixes

| commit | change |
|---|---|
| 32e1082 | film: a coarse field records its build number; `encode_coarse` rebuilds a field whose slot went to another field |
| 7cec911 | draft render while an edit is dragged with film on: half view size, own canvas and output (`View.draft`, `View_Target`), own coarse field at 512 px (`Source.film_draft`); the release renders full; a held drag renders full after 0.25 s. Finer film stages in the profiler |
| b13be73 | Develop panels build before the center view: a drag value shows in the same frame; the viewer opens the current photo before the panels |
| 655db2f | film: 3 coarse slots (view, draft, one export or thumbnail) |
| ef843a4 | draft render for quick value steps: a second change within 0.25 s (not a drag) renders a draft, then full after a 0.25 s rest |
| 105456e | a still drag waits for input instead of running frames that change nothing; timers still end the wait |

The draft is the same pipeline at half size, drawn into the same image
rect (checked with a forced draft: same geometry, softer, same tone and
colour). The full render after the release is the same as before.

## Before / after

Frame p95 / max in ms, median of 2 rounds / best round (final A/B, A =
merge base, B = all fixes).

| control | A p95 med/best | A max best | B p95 med/best | B max best |
|---|---|---|---|---|
| film exposure | 29.7 / 27.5 | 34.8 | 17.1 / 7.5 | 24.8 |
| film push | 33.7 / 33.2 | 37.8 | 18.4 / 6.5 | 21.1 |
| film halation | 45.6 / 40.4 | 45.7 | 19.3 / 15.0 | 17.3 |
| film bloom | 76.2 / 44.1 | 120.4 | 20.0 / 12.2 | 20.6 |
| film grain | 39.8 / 23.2 | 28.2 | 9.1 / 6.0 | 9.1 |
| film grain size | 34.8 / 20.6 | 23.2 | 7.9 / 5.6 | 8.7 |
| film acutance | 19.1 / 17.9 | 23.0 | 7.8 / 5.2 | 8.6 |
| print exposure | 60.2 / 27.6 | 36.5 | 27.3 / 4.2 | 8.5 |
| printer lights | 55.4 / 52.1 | 78.6 | 25.7 / 3.4 | 11.7 |
| neutralize | 51.1 / 28.6 | 71.1 | 13.9 / 5.6 | 8.9 |
| exposure, film on | 58.1 / 55.4 | 58.4 | 18.3 / 13.1 | 28.7 |
| contrast, film on | 50.5 / 46.9 | 49.6 | 7.3 / 6.7 | 19.6 |
| clarity, film on | 78.9 / 42.1 | 48.7 | 11.6 / 5.2 | 18.3 |
| texture, film on | 46.3 / 33.1 | 36.0 | 7.1 / 5.5 | 9.1 |
| sharpen, film on | 40.5 / 23.1 | 24.8 | 7.2 / 5.4 | 11.8 |
| scan exposure | 81.3 / 32.7 | 37.5 | 7.9 / 7.8 | 12.9 |
| slide exposure | 25.3 / 21.1 | 21.3 | 8.8 / 7.7 | 15.9 |
| B&W exposure | 23.3 / 19.2 | 23.1 | 7.3 / 6.5 | 11.2 |
| exposure, film off | 5.8 / 5.7 | 8.2 | 5.3 / 5.2 | 7.3 |
| clarity, film off | 6.1 / 5.7 | 6.3 | 5.8 / 5.7 | 6.9 |

Film off: no change (no draft; the same passes run). On a quiet machine
(first B run) film-on drags were 3-5 ms p95.

Release frame (one full render after a drag; in the sweep max above):
Film_Field 8-13 ms (field controls only) + Film 8-15 ms + Develop 1-2 ms
+ Paint 1-3 ms of GPU. The CPU does not wait for it.

Thumbnail export eviction (655db2f), GPU max of the 98 frames after the
save: 13.5 ms before, 0.5 ms after.

Quick steps (ef843a4), film on, undo twice 16 ms apart: first undo 17.5 ms
GPU (full), second 3.9 ms (draft), then one full render after the rest.

## Per-pass film GPU, ms

Full size (view 2880x1800 px, canvas about 2200x1470 px, coarse field
1024 px), max of 5 full renders, quiet / loaded round:

| control | Film_Tables | Film_Field | Film | Develop | Paint |
|---|---|---|---|---|---|
| film exposure | - | 9.9 / 27.9 | 9.2 / 14.5 | 1.3 | 1.3 |
| film push | 2.5 | 7.8 / 10.7 | 7.5 / 8.2 | 1.1 | 2.2 |
| film contrast | 2.5 | 8.1 / 10.5 | 12.5 / 13.8 | 1.5 | 2.5 |
| interlayer | 1.2 / 2.4 | 10.0 / 8.5 | 10.8 / 9.2 | 1.1 | 2.0 |
| halation | - | 12.4 / 7.5 | 14.9 / 7.4 | 1.4 | 2.5 |
| bloom | - | 8.7 / 7.8 | 9.4 / 8.2 | 1.5 | 2.0 |
| grain | - | - | 12.4 / 9.9 | 1.5 | 2.8 |
| grain size | - | - | 13.7 / 12.4 | 1.2 | 2.1 |
| acutance | - | - | 10.1 / 11.0 | 1.1 | 3.4 |
| print exposure | - | - | 15.1 / 13.5 | 1.8 | 3.2 |
| printer lights | - | - | 8.6 / 20.2 | 1.8 | 2.1 |
| neutralize | - | - | 9.9 / 27.4 | 1.5 | 2.5 |
| exposure, film on | Scene 0.5 | 12.9 / 18.2 | 11.5 / 17.4 | 1.1 | 2.6 |
| clarity, film on | Scene 1.6 | 9.6 / 14.1 | 10.9 / 15.4 | 2.0 | 2.2 |
| texture, film on | Canvas 1.0 | - | 13.1 / 30.4 | 1.7 | 3.1 |
| sharpen, film on | Canvas 4.1 | - | 11.0 / 40.6 | 2.3 | 2.6 |

Draft (half size, 512 px coarse field), p95 per drag step, quiet machine:
Film_Field 2-4 ms, Film 1.6-3.5 ms, Develop 0.4-0.7 ms, Paint 1-2 ms.

CPU per drag step in the film engine: neutralize 3.8 ms (Film_Tables),
viewing light 1.8 ms (Film_Tables), format 4.0 ms (Film_Field), push /
contrast / interlayer 0.4-0.5 ms (Film_Tables).

## Remaining gaps

(Older notes below; the draft is gone.)

- A few release frames reach 13-18 ms in main and new alike (hsl hue, sharpen
  radius, grade with film): the thumbnail refresh after the save renders on
  the aux queue at the same time (thumbnail code, not this path).
- Inhibitor radius, border, format and sharpen with film: p95 8-8.5 ms (one
  render part is 6-8 ms of GPU at the whole window).

- The release frame after a film drag is one full render: 18-30 ms of GPU
  on a quiet machine. The CPU does not wait, but the sharp image comes one
  or two frames late. Faster film kernels (Film, Film_Field) fix this; the
  work could also be split over two frames.
- Under heavy machine load, draft drags of field controls still reach
  10-25 ms p95 (Film_Field at 512 px is 2-4 ms quiet, 10-30 ms loaded).
- Up to 3 frames can wait for presentation (`FRAMES_IN_FLIGHT` 3,
  `maximumDrawableCount` 3) when a fast mouse makes every frame present;
  pacing frames to the display (one presented frame in flight) would cut
  the input-to-photon time by up to 2 frames. Not changed (src/gpu).
- Film CPU per step: neutralize, viewing light and format (above) are
  0.2-0.5x of the 8 ms budget per step.
- The thumbnail refresh builds its own film tables (3.5-5 ms CPU, 0.6 s
  after the last change).
- A film stock switch (hover in the stock list) rebuilds all film tables;
  the draft does not make that faster.
