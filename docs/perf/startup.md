# Startup and image loading

Measured on Apple silicon (8 cores), external SSD library, 9566x6374 ARW
files with film edits. Headless runs use `--root <copy of catalog and cache>`
and `--open PHOTO --module develop --script wait.txt`; `GHEST_TIMING=1`
prints `switch` marks, `GHEST_THUMBLOG=1` prints thumbnail stages.

## Startup

- ONNX Runtime is about 100 ms to load. `prefs_load` called `ai.available()`
  through `retouch_defaults` to pick the default Retouch tab, and Develop's
  first `ai_sync` called it every frame whether AI work existed or not. Both
  now wait for actual AI or Retouch use. `available()` also runs its load under
  a `sync.Once`: concurrent decode workers previously saw `state = Missing`
  while the first thread was loading and skipped the person matte.
- The first `platform.poll_input` costs about 57 ms (SDL pumps keyboard and
  window setup on the first `PollEvent`). A real window now skips event
  pumping on frame 0, draws and shows the first frame, and handles the queued
  events on frame 1.
- `platform.init` stays about 110 ms: `sdl.Init` ~70 ms, `CreateWindow`
  ~28 ms, Metal view ~13 ms.

## Film previews

- `fill_scene_points` spent 61 ms of every film preview decode, almost all in
  `noise_profile`'s unoptimized block loops. Pointer indexing with bounds
  checks off takes 20 ms at 3440x2292. The sampled grid and arithmetic are
  unchanged, so the noise profile is bit-identical.
- The person matte and film input (about 35 ms with no faces, plus the 100 ms
  runtime load on the first film photo) are cached in `<cache>/ai/film-*.bin`
  with the same file identity and versions as the memory cache. A preview file
  hit for a film photo drops from 147-224 ms to 67 ms after its first analysis.
  The memory-only path stays for tests and tools without a cache folder.

## Thumbnails

- Preview cache writes were already deferred while decodes run, but each
  `write_preview` encodes four strips on its own threads; several writes at
  once could saturate the CPU while the next thumbnail batch decoded. One
  preview write runs at a time now.

With a cold preview/thumb cache, all 8 visible ARW thumbnails are ready in
about 2.4 s (two batches of four half-size RAW decodes, about 1 s each). With a
warm thumbnail cache the grid is ready in about 30 ms.

## Full resolution

- Source geometry takes the full-resolution dimensions from metadata, not the
  decoded texture size. Previews (`unit` > 1) map into the same frame; the
  film detail, noise and grain scales use `unit` so a preview renders like the
  original. Zooming before the full decode arrives keeps the zoom amount, the
  point under the cursor and the image rect bit for bit when the full source
  replaces the preview (`wheel`/`pan` script: same `zoom` and `rect` before
  and after `wait`).
- A Full RAW decode runs LibRaw's OpenMP team on one job at a time (macOS,
  `physical_cores`, at most 8); preview/thumbnail workers and a second
  concurrent Full stay single-threaded, so the P/E core livelock does not
  return. For a 9566x6374 ARW the full decode went from ~4.2-4.5 s single
  threaded to about 1.6-1.8 s on a quiet machine (1.8-1.9 s with system load):
  unpack ~0.65-0.8 s, LibRaw process 3.47 s -> ~0.9-1.1 s. The raw image copy
  into the page-aligned result is split across four threads.
- In Develop a single photo change requests Full in the same frame as Preview,
  so both start together (the urgent pool runs the Preview on one thread and
  Full's team beside it); quick filmstrip steps still wait `FULL_SETTLE`.
  Neighbor preview decodes wait until the Full job finishes, so they do not
  take cores from it. Time to the full image is ~1.8 s from a warm preview
  cache and ~1.9 s from a cold one (it used to wait for the preview decode
  and then decode sequentially: ~4-5 s cold).

## GPU raw pipeline (macOS)

- LibRaw now stops after unpack + black subtraction + camera white balance +
  green merge in the Develop Full path (`params.no_interpolation = 1`,
  `highlight = 1`, `output_color = 0`), which takes ~0.25-0.3 s instead of
  ~0.9-1.1 s for CPU AHD. The result is a page-aligned 16-bit Bayer buffer
  (122 MB for 9566x6374, extracted on four threads).
- Metal (`shaders/raw.metal`, `develop/raw_gpu.blood`) ports LibRaw's AHD
  algorithm in bands (512 rows + 8-row halo): green directional estimates,
  R/B directional interpolation + CIE Lab, homogeneity map, then combine with
  LibRaw's highlight blend and camera -> ProPhoto -> Rec.2020 color matrix. It
  writes the existing linear Rec.2020 RGBA16Float source texture and mips
  directly; there is no 488 MB CPU RGBA image, copy or ingest pass.
- A 1:1 Develop screenshot of the GPU path and the CPU path on a film-enabled
  9566x6374 ARW differs by dE00 mean 0.001 (median 0.000, p99 0.000, 0.01 %
  of pixels above 1 dE00, from rounding near the 16-bit clip).
- Full image ready time is about 1.1 s on a quiet machine: LibRaw unpack +
  prep ~0.95 s, Metal AHD ~0.09-0.10 s, upload/mips included. `GHEST_GPU_RAW=0`
  forces the CPU decode for comparison/fallback.
- Analysis (scene points, noise profile, film input, person matte) is copied
  from the Preview source: the GPU full source waits for the Preview texture
  and copies the matte on the same command buffer. Film-enabled photos keep
  the same skin/meter behavior as the CPU path.

## Sony ARW fast path

`decode/raw_frame.blood`, `decode/sony_ljpeg.blood`. Before, Preview and Full of
one photo each read the file and unpacked it on one thread, and a 24 MP preview
ran the full CPU AHD because half size does not cover the preview edge.

- Preview and Full share one raw frame: the second job waits for the first and
  takes its data.
- Lossless compressed files (512x512 LJPEG tiles) decode their tiles in
  parallel. A tile that does not decode sends the file to LibRaw.
- Lossy compressed files (ARW2, `decode/sony_arw2.blood`) unpack their rows in
  parallel, with the curve of LibRaw. Bit-exact for the 97 files of a 24 MP
  a6300 (`rawcheck quick`): 367 -> 48 ms per file from the page cache.
- Black level, white balance and clip are one table per colour, with the values
  of LibRaw. The Bayer frame is bit-exact; the half-size preview differs by at
  most 1/65535.
- Previews and thumbnails that half size does not cover use the Metal AHD
  kernels. At most 0.025 % of the values differ from LibRaw, 0.0009 % by more
  than 64/65535.
- Metadata scan: the XMP packet is read on the io worker, not on the main thread.

Check: `./build.sh test decode`.

Old and new build in turn, files in the page cache, Low Power Mode on:

| photo | first image | full resolution |
|---|---|---|
| 24 MP ARW (a6300) | 3634 -> 975 ms | 4164 -> 1137 ms |
| 61 MP ARW (A7R V) | 3642 -> 637 ms | 4286 -> 1247 ms |

A cold file adds the disk time: 2.1 s for an 84 MB file at 40 MB/s.

## Photo steps, Film and tools (2026-12-31)

Window 3062x1252 at 1x, full caches, `steps` script (`GHEST_TIMING=1`), time until the photo
shows at the final sharpness:

| Step | Before | After |
|---|---|---|
| Next photo, 61 MP ARW | 115 to 159 ms | 5 to 15 ms |
| Next photo, 24 MP ARW | 4 ms | 4 ms |
| Next photo, 24 MP JPG | 79 to 87 ms | 2.5 ms |
| Any other photo, 61 MP ARW | 171 to 270 ms | 45 to 81 ms |
| Any other photo, 24 MP JPG | 137 ms | 46 to 53 ms |
| Film on for the first time | 253 ms, empty view | 40 ms, the photo stays |
| First Retouch key | 99 ms stop | none |
| Background files, 233 photos | 133 in 50 s | all in 43 s |

- Previews had a fixed size and were scaled in two ways, so the viewer waited for full
  resolution. Now they are a mip level near the size of the view and match it at fit.
- A thumbnail decode that the viewer took over scaled an exact preview down again.
- ONNX Runtime loaded on the main thread with the first Retouch key. A job loads it after the
  first photo (`Job.AiStart`).
- The background waited for each write before the next decode.
- Open: single frames of 17 to 71 ms remain in the script, most of them a wait for the GPU while a
  61 MP photo uploads.
