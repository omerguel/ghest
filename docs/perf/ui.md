# UI, painter and browsing performance

Goal: every frame under 8 ms at 120 Hz, never over 16 ms. Scope: UI build,
painter tiles, text, thumbnails, grid and filmstrip, popups, photo switch,
resize. Measured 2026-10-24 on a loaded machine (other agents ran builds and
GPU jobs), so all comparisons are alternating A/B runs of two binaries.

## How to measure

`GHEST_PERF=1` adds per-frame numbers. Offscreen runs print them at each
script `stats LABEL` (since the last `stats`); a window prints every 2 s.
No UI text.

```
GHEST_PERF=1 GHEST_PACE=1 build/ghest --root /tmp/x/root --open PHOTO \
  --module develop --script run.txt
```

Per label:

- `ms p50 p95 max`, `>8`, `>16`: CPU frame time (begin to end of frame).
- `ui`: shortcuts, `build_ui`, `ui.end`. `track`: `edit_track` (history, save).
- `pre`: work before the UI (catalog, decode results, sources, io results,
  thumbnail uploads, film previews). `wait`: `gpu.begin_frame` (drawable and
  frames in flight; high values here are GPU contention).
- `painter`: frames, skipped frames, tiles per painted frame, painter GPU ms,
  flat commands, shape cache misses, new glyphs, texture uploads.

`GHEST_FULL_REPAINT=1` paints every tile of every frame (whole-window painter
cost). Script command `size W H [N]` resizes the offscreen window over N frames.
Slow frames (> 16 ms) still print their phase marks.

## Baseline (quiet machine)

| Interaction | CPU ms p50 / p95 | Tiles per frame |
| --- | --- | --- |
| Idle, Develop | 0.22 / 0.29 | 0 (all frames skipped) |
| Exposure drag | 0.28 / 0.38 | 8.8k (image region + slider row) |
| Panel scroll | 0.37 / 1.1 | 1.9k |
| Filmstrip scroll | 0.28 / 0.52 | 1.8k |
| Resize | 0.5 / 0.8 | 17-20k (full window, GPU 2.6-4 ms) |
| Grid scroll, thumbnails loaded | 0.17 / 1.8 | 16k (GPU 2.4-4.3 ms) |
| Module switch | 0.16-0.26 / 1.2 | 18-19k for about 15 frames |

Full-window repaint at 2880x1800 costs 3-6 ms GPU. The painter keeps slider
drags to the image region and the slider row; idle frames paint 0 tiles.

## Findings and fixes, by impact

### 1. Photo switch: scene points on the main thread

`develop.set_source` computed `scene_points` (30k strided samples of the
decoded buffer) on the main thread: 2-15 ms per call, for the current photo
and each prefetched neighbor. Fix: the decode worker computes them through
`decode.post_decode` and stores them in `core.Pixel_Buffer`; `set_source`
uses them.

16 switches, two A/B pairs:

| | pre max ms | frames > 8 ms (with GPU wait) |
| --- | --- | --- |
| before | 17.7, 20.3 | 11, 13 |
| after | 2.7, 3.3 | 6, 6 |

### 2. Film stock picker: two preview renders in one frame

Each preview (`develop.render_thumb`) costs 2-18 ms CPU, nearly all in
`film.prepare` for a new stock. The 4 ms budget was checked only after a
render, so frames often did two renders. Fix: a running average of the render
cost; a second render runs only if it fits the budget.

Picker fill, 3 fills per run, two A/B pairs:

| | p50 ms | p95 ms | frames > 8 ms | fill frames |
| --- | --- | --- | --- | --- |
| before | 6.3-7.6 | 9.7-26.8 | 11-14 | 36 |
| after | 3.2-4.2 | 6.8-9.5 | 0-7 | 40-41 |

### 3. Thumbnails: texture upload on the main thread

`thumbs_update` made each thumbnail texture on the main thread
(`replaceRegion`, budget 6 ms a frame). Fix: the io worker makes the texture
(`gpu.make_texture`) and frees the pixels; the main thread only adds it
(`gpu.add_texture`).

Grid scroll of 20000 pt (about 700 cached thumbnails), three A/B pairs:

| | p50 ms | p95 ms | pre p95 ms |
| --- | --- | --- | --- |
| before | 3.8-5.4 | 6.4-9.1 | 4.5-5.7 |
| after | 1.7-2.9 | 2.5-4.5 | 0.03-0.9 |

### 4. Grid: relayout of all photos for each new thumbnail

In rows mode the grid layout key had `thumbs.next_rev`, so each new thumbnail
ran `photo_aspect` (two hash lookups) for all photos: about 1 ms a frame with
11k photos, more with bigger catalogs. Fix: the grid keeps an aspect per
index; thumbnail changes update only their photos (`thumbs.aspect_ids`), and
only a query, size or catalog change takes all aspects again.

Same scroll, three A/B pairs:

| | p50 ms | p95 ms | ui p50 ms |
| --- | --- | --- | --- |
| before | 2.2-3.1 | 4.4-5.5 | 1.6-2.5 |
| after | 0.84-0.91 | 1.9-2.4 | 0.23-0.31 |

Screenshots before and after each fix are identical (md5 of offscreen PNGs).

## Frame pacing (src/gpu/pace.blood)

Before the app reads the input of a frame, `gpu.wait_for_display` waits
until the GPU has finished the frame that presented last and the presented
frame before it is on the display (presented handler; 50 ms timeout for a
hidden window). The CPU work of a frame then runs while the last frame
waits for its refresh, as with the frame latency waitable (latency 1) of
the Windows swap chain. Frames that present nothing never wait.

The first version (c92fab7) waited until the last presented frame was on
the display. CPU, GPU and the window server composite then had to fit in
one refresh: on the 120 Hz Odyssey G85SD (5436x2276 px) a Develop pan with
film (about 7 ms GPU, 27,800 tiles repainted per frame) ran at 40-60 Hz.
This was the main reason the same pan felt smoother on Windows.

Window runs, M3 10-core GPU, film on, window 2600x1080 pt, 3 runs each
(`GHEST_LIVE=1 GHEST_PERF=1`; old = `GHEST_EDR=1 GHEST_PACE_MODE=glass`):

| | present interval ms p50 / p95 / max | missed refreshes per 100 frames | input to display ms p50 / p95 |
| --- | --- | --- | --- |
| pan, old | 16.7 / 25.0 / 33-42 | 123-144 | 16.3 / 24.6 |
| pan, new | 8.3 / 16.7 / 17-25 | 6-11 | 16.2 / 24.6 |
| wheel zoom, old | 25.0 / 41.7 / 42-58 | 230-250 | 24.6 / 41.3 |
| wheel zoom, new | 16.7 / 25-33 / 25-33 | 97-107 | 24.5-28.4 / 37-43 |

Wheel zoom stays GPU bound (develop renders 14-16 ms p50 per zoom step).
`GHEST_PACE_MODE=overlap` (no GPU wait, the CPU runs a frame ahead) gave
the same pan rate but 8-25 ms more latency at wheel zoom.

## Window layer (src/gpu/renderer.blood)

The layer is RGBA16Float, extended linear Display P3, opaque. EDR
(`wantsExtendedDynamicRangeContent`) was always on, but the view renders
SDR (`hdr_headroom` 1) and the display reports no EDR headroom; it is now
off unless `gpu.set_edr(true)` (or `GHEST_EDR=1`). Screen captures of the
window are identical to main (0 of 5.46 M pixels differ). WindowServer GPU
time (ioreg AGX `accumulatedGPUTime`) with the window presenting at 120 Hz
did not differ between EDR, float without EDR and BGR10A2 (13-37 ms/s,
the same as with no Ghest window). A BGR10A2Unorm sRGB-encoded layer is
within 0.5 of a 10-bit code of the float drawable, but on the 8-bit
display composite 13.5% of the window pixels differ by one code, so it was
not used. `GHEST_DUMP_DRAWABLE=PATH` writes each presented drawable and
`GHEST_PRESENT_ALL=1` presents every frame, for such tests.

## Painter during a pan

A pan step changed every image tile, so the painter repainted the image
area each frame: 2-3 ms GPU at the whole window on a quiet machine, 4-5 ms
under load.

Fix: the viewer draws the photo with `Draw_Image.under`. In a tile where
the photo is the top command, the tile hash and the paint leave it out and
the composite paints its pixels with the same steps as the paint
(ARCHITECTURE.md, Painter, step 7). A pan step now repaints only the tiles
with UI over the photo (about 460 of 48.6k at 5436x2276 px: the navigator),
not about 31k. The composite is a full-window pass on both sides.

Painter command buffer alone, then composite alone (each waited on, so other
GPU work in this process does not add to it), 90 pan frames, two rounds each
(machine under load from other jobs):

| Window, film | before: painter / composite p50 ms | after: painter / composite p50 ms |
| --- | --- | --- |
| 2718x1138, on | 2.7-2.9 / 1.7-1.8 | 0.38-0.45 / 1.7 |
| 2718x1138, off | 2.4-2.5 / 1.4-1.5 | 0.40-0.41 / 1.5 |
| 1440x932, on | 1.4-1.6 / 0.75-0.77 | 0.42-0.66 / 1.0-1.4 |

The composite now samples the photo in most of its pixels instead of copying
the UI texture, so it costs a little more at the small window.

Presented pixels are bit-identical to a full repaint of the same draw list
(raw RGBA16F, 19 views at two window sizes: fit, zoom, pan, film on/off,
clipping, before/after, crop, modal, Library loupe and grid).
`./build.sh test gpu` checks it for pans, revisions and overlay changes.

## Panel drags and window resize (2026-12-22)

A panel that changes its size changed the bytes of its background command, thus
the hash of every tile it covers. A window resize also made a new tile grid and
a new texture for each size. The hash now covers only what shows in the tile,
and the allocation stays while the size fits (ARCHITECTURE.md, Painter, step 3).

Tiles painted, 3440x1410, 90 or 60 frames:

| Action | before | after |
| --- | --- | --- |
| drag a vertical panel edge | 1,020k | 612k |
| drag a horizontal panel edge | 1,521k | 871k |
| window resize | 944k | 608k |

Pixels are equal to a full repaint in 12 states (mid drag, after drags, four
window sizes, Library, scroll).

## CPU per frame (2026-12-22)

Frame times in ms change by a factor of 4 between runs on this machine (Low
Power Mode, clock). Compare retired instructions (`/usr/bin/time -l`): a script
with drags minus the same script without them. 3200 frames of slider and panel
drags:

| Build | instructions per frame |
| --- | --- |
| before | 6.10 M |
| ThinLTO | 4.92 M |
| and XXH3 for cache keys of 256 bytes or more, defaults once per frame | 4.48 M |

`Edit_Params` has 22 KB, so a byte-by-byte key of it is slow. Small values keep
FNV: the grain seed of a photo comes from one.

## Photo arrival: colors of the auto brush

`develop.set_source` made an Oklab grid of the photo for Auto Mask on the main
thread: 26-77 ms for each decoded photo. The io worker makes it now
(`Io_Job.brush_colors`). It is made at once only when the photo has an Auto Mask
stroke, because the first render needs it.

## Memory (2026-12-22)

Browse 54 raws in Develop, then 20 s idle, live window (`GHEST_PERF=1` prints
`memory:`):

| | before | after |
| --- | --- | --- |
| footprint | 4529 MB | 619 MB |
| peak | 4771 MB | 1744 MB |

- `io_worker` cleared a job before it counted the end of a preview write. After
  the first writes no more ran: each waiting job kept its decoded photo, and
  three threads polled every 4 ms. Few preview files were written.
- The bundle sets `MallocLargeCache=0` (`tools/build/plist.blood`). malloc keeps freed
  large blocks otherwise, and `malloc_zone_pressure_relief` does not return them.
- Sources: budget is 1/16 of the memory (512 MB to 2 GB), the Preview source goes
  when Full shows, and after 20 s at rest only the photos near the view stay.
- Temp memory of a worker thread starts at 256 KB, not 4 MB.

## Remaining gaps

- `film.prepare` CPU cost per new stock (2-18 ms) is the floor of a picker
  preview and of the main view when a picker cell is hovered. A per-stock
  cache of the prepared tables, or preparation on a worker, would remove it
  (src/film).
- First Develop frame after start: `film_section` waits for the stock list
  (`film.wait_stocks`): 23-540 ms, once (src/film stock parse).
- `catalog.update` 5-8 ms on the first frame and on some frames after edits
  (catalog and sidecar I/O; develop edit path).
- GPU contention from other processes shows as `wait` of 20-120 ms; the
  painter itself stays at 1-6 ms GPU.
