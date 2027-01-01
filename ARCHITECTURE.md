# Ghest architecture

Ghest is a Lightroom-like photo editor for macOS (Apple silicon) and Windows
(x64), written in Blood. Both systems build from the same source with the same
build tool. Code for one system is only in `mtl`, `platform` and the C files
that they link.

Target photos: iPhone 14 Pro HEIC and JPEG, iPhone ProRAW DNG,
Phase One IQ3 100MP (11608x8708) files, plus PNG screenshots. Large files must
open at once (from files of the cache, see "Full resolution files").

## Stack

- Language: Blood. `workspace.blood` pins the version; the build scripts install
  it when it is missing. No third-party UI packages.
- Window and input: SDL3.
- GPU: the service `mtl.Gpu` has the resource and command API of Metal. The layer
  `Gpu.Metal` is for macOS, `Gpu.D3d11` for Windows. All other packages use only
  this service, so the painter, text, develop and film host code is the same.
- Shaders: `.metal` files, compiled at build time with `xcrun metal` / `xcrun metallib`,
  and their HLSL ports. A shader library has the name of its file. Windows compiles
  each kernel on first use, with a disk cache for later runs.
- Assets: shaders, film data, lens data and the model list are files in one folder
  (`core.Assets`): `build/assets` in development, `Contents/Resources/assets` in the
  bundle, `assets` beside `Ghest.exe`.
- Text: `kb_text_shape` for shaping and `stb_truetype` for the outlines. Glyphs are
  rasterized on the GPU (coverage from quadratic curves) into an atlas.
- Decode: libjpeg-turbo for JPEG, LibRaw for RAW and DNG. PNG, TIFF, HEIC/HEIF, WebP,
  AVIF and the rare kinds of JPEG go through the decoders of macOS (ImageIO,
  `decode/imageio.c`), or FFmpeg on Windows (`decode/ffmpeg.blood`). Both give the values
  of the file without a color conversion. On macOS the Develop Full RAW path
  gets only the prepared scaled Bayer frame from LibRaw (`no_interpolation`,
  no demosaic); Metal runs AHD demosaic, highlight blend and camera ->
  linear Rec.2020 directly into the source texture (`develop/raw_gpu.blood`,
  `shaders/raw.metal`). Sony ARW files take a fast path
  (`decode/raw_frame.blood`): one read and one unpack for Preview and Full, frame
  prep on several threads, the same AHD kernels for previews and thumbnails. Of a
  file with lossless compressed tiles LibRaw gets only the first MB (`sony_load`);
  the tiles decode on other threads while the job reads the rest
  (`decode/sony_ljpeg.blood`), and the large JPEG in the file is not read. The
  values are bit for bit those of LibRaw. Exports use the same tile decoder, then
  the CPU LibRaw AHD path, as do other RAW previews and Windows. Homebrew libs in `/opt/homebrew`.
- Color: decode gives 16-bit RGBA (`core.PixelBuffer`). The develop pipeline works
  in linear Rec.2020, RGBA16Float textures. The display layer is
  `CAMetalLayer` RGBA16Float with extended linear Display P3, opaque. EDR
  (`gpu.set_edr`) is off while the view renders SDR (`hdr_headroom` 1).

## Packages (`src/`)

Each package has a `package.blood` with its dependencies and the libraries it
links per system. A package outside of this list never calls C.

| Package    | Purpose |
|------------|---------|
| `core`     | Contract types: geometry, `DrawList`, `Input`, `PixelBuffer`, `EditParams`, and the services `Assets` and `Trace`. Change only with care. |
| `mtl`      | The GPU service, with one layer for Metal and one for Direct3D 11. |
| `platform` | SDL3 window, title bar, menus, event pump to `core.Input`, dialogs, system calls. |
| `gpu`      | Frame, textures and painter of `core.DrawList`: compute tiles with a hash cache on macOS, quads on Windows. |
| `text`     | Fonts, shaping, GPU glyph rasterization. |
| `profile`  | ICC and DCP profiles. |
| `cubelut`  | Parser and evaluation of LUT files. |
| `decode`   | Queue of cancelable decode jobs, LibRaw, TurboJPEG and system decoders, metadata, preview files. |
| `lens`     | lensfun database (`data/lensfun`): EXIF match, calibration interpolation, lens model coefficients (CPU). |
| `ai`       | ONNX Runtime (C API, loaded at first use), model list and download, inference. |
| `film`     | Film simulation: stock data, calibration, GPU stages. See `docs/film`. |
| `develop`  | Pipeline from a source texture and `EditParams` to the display texture; histogram, masks, retouch, export. |
| `ui`       | Immediate-mode UI that writes `core.DrawList`. |
| `catalog`  | Library, edits and sidecars, thumbnail files, presets, LUT store, export files. |
| `merge`    | HDR and panorama (CPU, no UI). |
| `colorinspect` | Numbers of the color picker. |
| `cli`      | `ghest-cli`, the client of the control server. |
| `app`      | Main program. |

## Services and state

There are no globals. The main thread has one `App` value that owns all of its
state, and its functions are methods (`pub fn App.viewer_open(mut a: App, ..)`).
What threads share is a service: an interface, and a layer that gives its
functions and holds its state (`shareable service`). A function names the services
it uses in `needs`; `main` makes all layers once. So a test can give another layer
(`Font.Fixed`, a fake disk), and a function without `needs` is pure.

- `AppSys` (`app/services.blood`): all services of the main thread.
- `JobSys`, `IoSys`: what a worker may use. A worker never sees the `App`.
- `main` forks all workers at the start (`app/main.blood`): decode, files, jobs,
  catalog writer, folder scanner, film start, control server. They end when their
  queue is closed.

## Cross-package contracts

### gpu (renderer)

```blood
let g = gpu.Renderer.new(surface, options)?
let cmd = g.begin_frame(size, dpi_scale)     // compute work (text, develop) encodes here first
g.render_draw_list(dl)                       // repaints only what changed
g.end_frame()                                // present and commit
g.create_texture(w, h, format, data, bytes_per_row) -> core.TextureId
g.update_texture(id, x, y, w, h, data, bytes_per_row)
g.register_texture(tex: mtl.Texture) -> core.TextureId   // text atlas, develop output
g.destroy_texture(id)
```

`TextureFormat`: `RGBA8Srgb`, `RGBA8SrgbP3`, `RGBA16Unorm`, `RGBA16Float`, `R8Unorm`, `R16Float`.

Draw list rules: logical points, top-left origin; `Color` is straight sRGB and
the renderer converts it to linear Display P3. An image of an RGBA16Float
texture is treated as linear Display P3 (develop output) and drawn without
conversion. Glyphs sample a single-channel coverage atlas.

Opacity groups are an alpha barrier. Caching is done by the painter (see
"Painter"). Extra API: `frame_changed()`, `set_debug(..)`,
`ui_texture()`, `wait_idle()`.
`render_draw_list` commits the frame command buffer, so encode text and
develop work before it. Code that ends the command buffer of the frame gives the
new one back with `set_frame_commands`.

### text

```blood
let t = text.Text.new()?
t.measure(font, size, string) -> core.Vec2
t.layout(font, size, string, pos, mut quads)
t.flush(cmd)   // rasterize new glyphs on the GPU, after begin_frame, before render
```

Glyph quads use logical points. The atlas stores glyphs at the current
`dpi_scale`; `set_dpi_scale(s)` resets the atlas when the scale changes.
Fonts: the system fonts (SF Pro and SF Mono, Segoe UI and Consolas), with fallbacks.

### decode

```blood
decode.Pool.request(path, kind, max_size, priority, options) -> JobId
decode.Pool.batch_begin(), batch_end()       // requests between them wake no thread, so the newest runs first
decode.Pool.set_priority(id, priority)       // queued jobs only
decode.Pool.cancel(id)
decode.Pool.poll() -> Vec<Decoded>           // main thread, does not wait
decode.worker(urgent_only)                   // the body of a decode thread
decode.read_metadata(path) -> Option<core.PhotoMetadata>   // fast, on the calling thread
decode.load_sync(path, kind, max_size, post_process) -> Decoded   // the same decode on the calling thread
decode.write_preview(..)                     // screen-size preview file, any thread
```

`RequestKind`: `Thumbnail` (scaled to max_size, fast),
`Preview` (best quick image up to max_size). For RAW both come from the raw
data (half size when that covers max_size), never from the embedded JPEG,
`Full` (full resolution, 16-bit, demosaiced RAW; LibRaw highlight blend, so
clipped channels are rebuilt; the decoder keeps them below 1 and reports the
EV it took off in `PixelBuffer.scale_ev`, which develop adds to the raw
baseline). Results carry the job id,
path, kind, `core.PixelBuffer`, metadata, and error. Orientation is not
applied to pixels; metadata carries it. Cancel stops queued jobs and asks running
jobs to stop at the next check point. Decoder preroll: a `Preview` result is
posted before the `Full` result of the same file when both are requested.
Jobs at `URGENT_PRIORITY` (90) or above also run on two reserved threads, so
the photo on screen (preview 100, full resolution 90-95) never waits behind
prefetch or thumbnail work. While such a job reads its file, other RAW and JPEG
reads and the metadata scan wait (`decode.Disks.urgent()`): photo disks can be
slow. On a disk below 150 MB/s (measured per device) the other jobs read one file
at a time, the highest priority first (`decode/disk.blood`): the total time stays,
the first photos come sooner. `file_analysis = false` passes no path to
`Hooks.post_decode`, so develop skips the person matte of the original (a second
640 px decode and two models under one lock); only film reads it.

Preview files (`.gpv`, like Lightroom's standard previews): a header and four
horizontal JPEG strips (4:4:4, q95) that decode on parallel threads; a 3200 px
preview loads in ~10 ms. Display-referred images use 8-bit strips; linear raw
data uses 12-bit strips (1/2.4 power curve, decoded back to linear, with
scale_ev and BaselineExposure in the header), so a raw preview renders
through develop like the raw. The option `cache` of a request reads the file instead of
the original when it is large enough (`Decoded.cache` is `Hit` or `Miss`). A
`Preview` close to the requested size (at most 1.5x) skips the CPU resample. All decoders
use one size rule (`decode/resize.blood`, `output_size`): a preview is a mip level of the
photo (1/2, 1/4) when one is near the requested size, so it looks the same as full
resolution at fit. `Decoded.draft` marks a quick preview (byte 26 of the header); the
background makes the exact one later (`best`).

Full resolution files (`.gfl`, `decode/full_cache.blood`, in `<cache>/full`): the
photo at full resolution on the system disk, so a click does not read a slow
original. Raw photos: the Bayer values after the LibRaw unpack, which the GPU
demosaics in tiles (`raw_gpu.blood`). JPEGs from 12 MP: strips that decode on
parallel threads. An empty file says that the photo needs none. The option `full` of
a request makes a missing preview or thumbnail from this file (`CacheStatus.Full`,
no EXIF). The folder keeps the newest files up to a quarter of the free space, at
most 24 GB.

Linear TIFF (`decode/linear_tiff.blood`): a 16-bit RGB TIFF whose ImageDescription
starts with `ghest linear ev=<f> primaries=<n>`. The decoder reads it as scene
linear light with `is_raw = true` and `scale_ev = ev`, so develop adds the EV
back. The merge tools write these files (HDR and panorama results); other TIFFs
are unaffected.

### merge

```blood
merge.hdr(paths, out, HdrOptions { .. }, tick)?     // 2 to 9 photos
merge.pano(paths, out, PanoOptions { .. }, tick)?   // 2 to 20 photos
```

Both decode the inputs themselves, write `out` as a linear TIFF
(`write_linear_tiff`, EV chosen so the brightest value is at most 1.0,
orientation copied from the sources), and report through
`tick(stage, done, total)`; false cancels. The app adds the output with
`open_path`, which selects it when the scan finds it. Output name:
`<first name>-HDR.tif` or `<first name>-Pano.tif`, next to the first photo.

- HDR: preview decodes (4096 px long edge) for alignment (median threshold
  bitmap pyramid, translation only) and a 4 px grid for exposure and ghosts.
  Exposure is shutter * ISO / aperture^2 from the metadata; without it, the
  median pixel ratio. Ghost weight per frame and cell: deviation from the median
  of at least three frames that do not clip. Full decodes are averaged in linear
  light with a per-channel hat weight (noise and clipping ends) times the ghost
  weight. Deghost levels set the smoothstep thresholds.
- Panorama: 2000 px preview features (Harris corners, 256-bit BRIEF,
  ratio test, mutual check), RANSAC homography per pair, one focal length from
  the homographies (median; falls back to the long edge), rotations chained by
  breadth first search from the middle photo. Projections: spherical,
  cylindrical, planar. Blend: Laplacian pyramid, weights from the distance to
  each photo edge, normalized per level. Canvas is capped at 48 Mpx; larger
  canvases are scaled down. Auto crop is the largest rectangle with full coverage.

### develop

```blood
let d = develop.Develop.new()?
d.set_source(cmd, image, metadata, options) -> SourceId      // uploads the pixels and makes the mips
d.render(mut cmd, id, params, strokes, view) -> mtl.Texture  // RGBA16Float, linear Display P3
d.render_view(mut cmd, id, params, strokes, view, split) -> ViewResult   // the view of the app: in parts, with a cache for zoomed views
d.histogram() -> [[u32; 256]; 4]                             // the latest finished one: R G B luma
d.export(id, params, strokes, options) -> core.PixelBuffer   // full resolution, 16-bit
d.export_async(id, params, strokes, options) -> PendingExport
d.set_look(id, SourceLook { .. })    // default raw rendering, not an edit
d.trim_source(id)                    // frees the analysis textures of a source not on screen
d.placed(id, params, view) -> Option<Placed>   // maps between view, image and mask coordinates
d.cube_generation() -> u64           // for keys that live outside develop
```

`strokes` are the brush strokes of the masks (`core.BrushStore`); they are not in
`EditParams`, which is a plain value. Services that the app gives: `CubeFiles` (LUT
tables), `StageHook` (GPU time per stage), `People` (person mattes for film).

Creative LUT (`EditParams.lut`, `develop/cube.blood`, parser in `cubelut`, store in
`catalog/luts.blood`): after the local colors and before the curves, at 1.0 = SDR white,
exact tetrahedral reads from a raw buffer at index 6. Colors outside the cube domain go
through a residual matrix, fitted per table, so an identity table changes nothing. Camera
log inputs (LogC3, S-Log3, V-Log, C-Log3, F-Log, Rec.709 scene) run in the scene stage
instead: they read the scene values and replace the base tone. With film on they are
skipped. A LUT is named by the hash of its table, so a missing one renders as no LUT and
the edit keeps its reference.

Nodes (`core/graph.blood`, `develop/graph_render.blood`): an edit has up to 12
nodes. A Grade node has its own `Grade` and an amount; a Parallel mixer adds the
changes of its inputs to their common base; a Layer mixer blends its inputs over
each other by their keys. The masks of a node make its key, and a key wire gives
that key to another node, inverted for an Outside node. The flat fields of
`EditParams` are the grade of the active node (`EditParams.node`);
`select_node(k)` changes it and `whole()` gives the edit with node 0 in the fields,
the form for files, keys and renders. Node 0 also has the Kelvin white balance and
the local adjustments of the masks. Crop, lens, detail, film, profile, lens blur and
retouch belong to the photo. An edit with one node takes the direct path and
renders bit for bit as before nodes. Images between nodes are linear Rec.2020
RGBA16F; the first node that reads the Source runs the raw and film stages.
The view keeps up to 4 node images that the active node does not change
(`NodeImageCache`), so a drag renders only the nodes after it. A new field that
changes a node must be in `node_upstream_key`; a test changes every field at every node.

Grading tools: contrast pivot, density (subtractive saturation: the largest channel
stays), highlight and shadow fade, and the color curves hue/hue, hue/sat, hue/lum,
lum/sat, sat/sat (`EditParams.color_curves`, one table per node in the curve
buffer). `View.false_color` and `View.show_clipping` are written over the output by
the histogram pass.

Source geometry uses the photo's full-resolution dimensions from metadata:
a preview or thumbnail texture (`unit` > 1) maps into the same frame, so zoom
and pan do not change when a full-resolution decode replaces a preview.

Large Metal objects (textures, upload buffers over 1 MB) are released on a
short-lived thread: freeing a 1 GB texture can take tens of milliseconds.

`set_source` reads page-aligned pixels in place (`mtl.buffer_over_u16`);
decode allocates Full and Preview pixels page-aligned, so keep the decode
result until `cmd` has completed. The app uploads on its own queue
(`App.aux_queue`) and shows the new source when that command buffer is done;
exports and edited thumbnails render with `export_async` on the same queue and
an io worker waits for the GPU before it writes the file.

`View` holds output size in pixels, zoom, pan, and flags such as `show_full_for_crop`.
Render only reprocesses when params or view change. The view always renders at
device pixel resolution and full quality, during drags too. At fit the canvas
is the whole frame at view scale. A zoomed view renders anchored regions
(frame px grid, `canvas_affine`): any two regions agree bit for bit where they
overlap, so `render_view` keeps the output in a cache larger than the view and
a pan step renders only the strips it uncovers (docs/perf/viewport.md). With
`split`, a film render that costs more than a frame runs in parts (canvas or
tables, coarse field, film stages) over frames; the app shows the last finished
image meanwhile.

### ui

Immediate-mode. One `ui.Ui` per window: `begin()`, widgets, `end()`; input in
`Ui.input`, the result in `Ui.dl`. Text and the clipboard are the services
`ui.Font` and `ui.Clipboard`.

Widgets return interaction results. IDs are hashed from labels + id stack.
Layout: rows/columns with fixed, fraction, and fill sizes; scroll panels.
Widgets: button, toggle, slider (Lightroom style: double-click resets, drag,
Shift for fine, label + value), collapsible section, tab bar, text field,
image, tone curve editor, color wheel, histogram, grid (virtualized),
tooltip, context menu. Sections opened with the option `revert` keep a
right gutter: sliders, dropdowns, tabs (option `default`),
toggles (`default`), tone curve channels and color wheels show a revert icon
there while not at the default, and the header shows one for the whole
section. `Ui.reverted` marks a frame with a reset, so the history step is
named "Reset <attribute>". Every panel that does not change emits a cached layer
with a content hash so the renderer reuses its pixels.

### ai (local AI tools)

Runtime: ONNX Runtime 1.22.0 through its C API (`ai/ort.blood` and a small C
file). The library loads at first use: `onnxruntime.dll` beside the exe on
Windows (the build fetches the pinned zip into `build/deps`),
`../Frameworks/libonnxruntime.dylib` in the bundle or the Homebrew dylib on
macOS. When it is missing, `Models.available()` is false and the AI controls do
nothing. CPU execution provider only.

Models are not in the repo. `data/ai_models.json` lists the URL,
size, SHA-256 and license of each file. First use downloads them into
`<support>/models` (curl, progress in the status bar, cancel in the masks panel).
A file is used only when its size matches; its hash is checked once, at first load.

| Kind | Model | License |
|------|-------|---------|
| subject (Subject, Background) | U-2-Net `u2netp` | Apache-2.0 |
| people (People) | MODNet | Apache-2.0 |
| depth (lens blur) | Depth Anything V2 Small | Apache-2.0 |
| inpaint (retouch Remove) | LaMa big-lama, ONNX `lama_fp32` (Carve), 512 px | Apache-2.0 |

Sky and denoise have no model: no permissive ONNX file was found.

Generative remove (`app/ai_remove.blood`): a Remove spot runs LaMa on a square crop
of the source texture (at least 512 texels, the model's own size, so it is not
resampled; read back by `develop.read_region`). The hole is the stroke grown by 4
texels, the blend is feathered by 3, and the fill is shifted by the mean color
difference on the ring around the hole. The patch is cached per photo and stroke
geometry in `<cache>/ai`, given to the develop source (`develop.set_remove`) and
blended by the retouch pass (kind Remove, patch in buffer 4).

Masks (`catalog/ai.blood` cache, `app/ai_masks.blood` jobs): a job runs on a
worker, on the photo's preview (1024 px long edge), then the mask is refined with a
guided filter against the photo's luminance at the tile size (`ai/guided.blood`).
The result is R8 at the develop tile size (the brush atlas tile, stored normalized
coordinates) and cached per photo and model in `<cache>/ai`. Background is 255 minus
the subject mask. The edit keeps only the component kind and uid.

Depth (`develop/depth.blood`): the depth map (R8, same tile size) is sampled by the
develop kernels through the mask map (`lens_depth_q`). Lens blur is a
stage of the canvas between detail and film (`develop/depth.blood`), so the view, film,
thumbnails and exports have it. What stays sharp (`BlurFocus`) is a range of the depth
map, an ellipse or a band; the last two need no model and have handles on the photo
(`app/blur_photo.blood`). `lens_coc` writes the blur radius of each px, `lens_blur`
gathers small radii at full resolution, and large ones come from a copy at 1/2 to 1/8
(`lens_down`, `lens_gather`).

## Build

One build tool for both systems, `tools/build`, written in Blood. `build.sh` and
`build.ps1` only install or update Blood and start it with the
same modes:

```sh
./build.sh                  # debug build
./build.sh run              # build and run; run-release is optimized
./build.sh check app        # type check of one package, or of all
./build.sh test develop     # tests of one package, or of all
./build.sh bundle           # build/Ghest.app; build/Ghest-windows-x64.zip on Windows
./build.sh bundle --windows # the Windows zip, made on macOS
./build.sh help
```

It makes `build/assets` (shaders, data, icons, version) and then the programs
`build/ghest` and `build/ghest-cli`, or `build/windows/Ghest/Ghest.exe`. Both steps do
only what changed. The libraries come from Homebrew on macOS. On Windows, and with
`--windows`, the first build downloads them into `build/deps`; their versions and
hashes are in `tools/build/deps.blood`. See [Windows](docs/windows.md).

`EditParams` is a plain value of about 22 KB. Do not copy it in a loop over photos or rows.

`./build.sh bundle` makes the signed `build/Ghest.app` (`tools/build/bundle.blood`):
assets and the icon in `Contents/Resources`, every Homebrew dylib in
`Contents/Frameworks` with load paths rewritten to `@executable_path/../Frameworks`,
hardened runtime with the first "Apple Development" identity (else ad-hoc).
`./build.sh install` copies it to `/Applications`.

Other Macs block that app. `./build.sh notarize` (`tools/build/notarize.blood`) makes the
app for them: signed with the Developer ID of the paid account, checked by Apple, and packed
as `build/Ghest-macos-arm64.zip`. It needs the "Developer ID Application" certificate in the
keychain, and one time `xcrun notarytool store-credentials ghest`.

The icon is `assets/AppIcon.icon`, a document of Icon Composer that `actool` compiles.
macOS draws its glass, also in the dark, clear and tinted styles. `uv run tools/icon/make.py`
makes the document from the geometry of the logo, and then `assets/icon.ico` and
`assets/icon.png` from it.

Native app behavior (`src/platform/menu.blood`, `src/app/menu.blood`): the menu
bar items with a shortcut send that key press to the app, so they share the
code of the keyboard shortcuts. Finder "Open With" and drops on the Dock icon
arrive as `Input.dropped_paths`. The window frame is kept in the user defaults.
A second process of the bundle activates the first and exits.

## Undo history and moved files (`src/catalog`)

Undo histories and snapshots are in `<support>/history/<photo id>.txt`, one file per
photo (`history_file.blood`): each step has only the lines of the sidecar text that
differ from the step before. The background writer writes the file with the sidecar. An
edit that changed without its history becomes a new step at the next open.

The id of a photo comes from its path. When a scan finds a new file with the name, size
and time of a photo whose file is gone, the photo record, edit, history and collections
move to the new path (`follow_moved_files` in `scan.blood`).

## Agent control (`src/app/control.blood`, `src/cli`, `tools/mcp`)

The app runs a loopback TCP control server (random port, per-session token) in
`<support>/control.json`. Requests are applied on the main thread between
frames, so edits go through `edit_set`, history, `edit_flush`, the sidecar and
the same `EditParams` the UI renders. `catalog.edit_apply_patch_json` accepts
partial sidecar JSON, validates keys, types and slider ranges before writing;
`catalog.edit_to_full_json` returns every current value; `edit_schema_json`
lists controls, ranges and defaults. `ghest-cli` speaks the protocol and
`tools/mcp/ghest_mcp.py` wraps it as an MCP server.

The app validates an ordered patch list on one copy of the edit. A revision
binds a read, trial or commit to the photo and its edit values. `render` uses
the Develop export pipeline on that copy and returns sRGB pixels in memory.
The MCP process holds trial patches, encodes previews, computes scopes and
reference matches, and manages opt-in preferences. Model masks use the AI
cache. Region masks use compressed raster tiles in the brush sidecar. See
[docs/agent-control.md](docs/agent-control.md).

## Rules for contributors

- Keep each package inside its folder. Do not edit `core` without a clear need;
  if you must, keep changes additive.
- Tests are in the package (`*_tests.blood`): `./build.sh test <package>`.
- macOS and Windows share all code outside `mtl` and `platform`. Use `std.os.target()`
  elsewhere only for a value that must differ, such as a folder or the name of a key.
- UI text: no subheaders, short labels, no explanation text.
- For paths, use the functions of `core/path.blood` (`join_path`, `parent_path`, `file_name`).
  `std.path.join` and the like have the rules of macOS on Windows too.

## Painter (UI caching, after blickeditor.com/blog/caching-an-immediate-mode-ui)

The UI rebuilds its full description every frame. The painter, not the UI,
finds what changed:

1. Commands are flattened to fixed-size GPU commands (64 bytes): analytic shapes
   (rect, rounded rect, circle, line, triangle, polyline segments, area fill),
   textured shapes (image, glyph coverage), clip, and alpha-barrier begin/end.
2. Binning (compute): each command's bounds (incl. AA/border spill) set bits in
   coarse-region bitsets; fine tiles (16x16 px) collect their command indices in
   draw order. Fixed capacity per tile with a fallback.
3. Per-tile hash (GPU) over the tile's commands in order, incl. contents and
   texture revisions. Equal to last frame: the tile in the persistent UI texture
   stays. Else: the tile goes on the repaint list; the GPU writes the indirect
   dispatch count. The hash covers what a command shows in the tile (Metal): a
   clip or a rect with no edge near the tile hashes as if it had none, and
   commands below the last opaque fill are left out of the hash and the paint.
   The grid and the texture cover whole regions and stay while the window fits,
   so a resize or a panel drag repaints the edges, not the panels.
4. Paint (compute): one thread per pixel of dirty tiles walks the tile list, SDF
   coverage, front-to-back with early exit when opaque. Alpha barriers keep a
   second accumulator in registers (one active barrier; nested groups collapse).
5. Whole-painter skip when the command bytes, texture revisions and window size
   equal the last frame.
6. The persistent UI texture is composited to the drawable. The develop image is
   a textured command like any other (its revision changes on each re-render).
7. Underlay (`DrawImage.under`, the viewer's photo, Metal only). In a tile where
   it is the top command, the tile hash and the paint leave it out, and the
   composite paints its pixels with the same steps as the paint (the photo, then
   the commands under it in the tile list, then the clear color). A pan changes
   only its uv, so it repaints only tiles with UI over the photo. The persistent
   UI texture then lacks the photo in those tiles.

Validation: a debug flag forces full repaint; the test compares cached vs.
forced frames pixel by pixel, and presented frames with an underlay vs. a full
repaint bit for bit.

## App (`src/app`)

One `App` value (`app.blood`) with the state of each area, one file per area: `library.blood`, `develop_view.blood`,
`viewer.blood` (best ready source, develop.render, zoom), `zoom.blood`
(wheel notches eased by a fixed step, trackpad and pinch exp(delta * k),
cursor-anchored, 100% detent), `sources.blood` (see below), `crop.blood`,
`edit.blood` (history, debounced save, thumbnail refresh), `thumbs.blood`
(cache read, decode by visibility, LRU textures; see Thumbnails below), `io.blood` (worker threads for
file and pixel work), `export.blood`, `shortcuts.blood`, `script.blood`.

Develop is a dock (`dock.blood`): a tree of splits and leaves with tabs. Built-in
layouts: Grade, Nodes, Edit; the user's own and all changes are in
`<support dir>/layouts.txt`. `panels.blood` has the panel bodies (the rows are the
ones of the inspector) and the scopes. A tool (crop, masks, retouch) is the first
tab of the leaf that holds the Inspector or Basic. `nodes.blood` and
the `node_*.blood` files are the node editor: cards, pins and wires on a free canvas;
a picture of a card is a thumbnail with the graph output at that node. The canvas draws
and hit tests `Nodes.shown`, a copy of the graph in which the cards glide to their
places (`nodes_place`); `node_view.blood` has all sizes. The first input and the output
of each card are at one height, so a row has straight wires. A card without a name says
what its node changes (`catalog.grade_labels`).
`EditParams.bypass` is resolved to neutral values at the start of each render, so
view, thumbnails and export agree. The
scopes render on the frame queue after `develop.analysis_ready`: a render on
another queue can read the photo analysis before it is made.

Window layout: a unified title bar (`platform/titlebar.blood`: transparent
title bar, full-size content view, empty compact toolbar so the window
buttons sit centered in a 40 pt row). The app draws the title row itself:
grid tools in Library, file name otherwise, module switch at the right.
Widgets there call `title_claim`; a press on unclaimed space starts a native
window drag, a double click does the system title bar action. The Library
info panel shows only with a selection, the filmstrip only in loupe and
Develop. Panel widths, cell size and grid mode (squares or justified rows)
persist in `<support>/ui.prefs`, with the photo and the module of the last session
(`session_restore`). A right-click on a photo opens one menu everywhere
(`photo_menu.blood`): grid, filmstrip, Loupe and Develop.

Sources (`sources.blood`): develop sources of the photo on screen and its
filmstrip neighbors (next 3 and previous 1 in the step direction) in an LRU
within a GPU budget (memory / 8, at most 2 GB). Decodes read the preview file
first (`<cache>/previews`, 5 GB, pruned by mtime at start); a miss writes it
after the upload. The current photo decodes on the urgent threads and its
preview uploads in the frame command buffer; neighbors wait until it is in and
upload on the aux queue (large images in bands, so frames run in between). Full resolution loads only for the current photo: at once beside the preview
for a single photo change (quick steps wait for the preview and the 0.3 s
settle), or at once for zoom and crop; jobs of photos left behind are canceled
or lowered. While the current photo's Full decode runs, neighbor previews
wait so it gets the cores. While keys repeat, only photos with a preview file
load. After 1.5 s on a photo, the cache files of the photos within 20 steps are
written, then those of the whole library (`fill_next`): one low-priority decode
beside one write, about 6 photos per second. The preview has the size of the photo
view (`preview_edge`). The photo under the mouse and the selected photo of the grid
load before the click (`sources_next`), when they have a cache file. A photo without
Film gets its film analysis after 0.6 s (`analyse_current`), so Film turns on at once;
the last picture stays while the photo loads again (`viewer_hold`). `<cache>` is in Application Support, because
cleaner apps empty `~/Library/Caches`; Time Machine skips it. Photos in view come first:
while one decodes for its thumbnail (`Thumbs.screen_decodes`), decodes next to the view
and background files do not start, and those that run are canceled. A photo that comes
into view raises the priority of its decode. The viewer holds the
last photo for at most 0.25 s when the Full of the new one comes from the cache and will
not look the same as the preview (`sources_wait_full`). The time of a cache file changes
at most twice a day (`core.cache_file_used`): a write with each read slows the reads.

Photos removed from the catalog go into a persisted exclusion set that scans
skip; adding the folder again (`open_path`) clears it for that folder. Raw
photos get a default look (`look.blood`): a neutral camera rendering, the DNG
BaselineExposure plus the scene meter of the raw data (median at
`develop.METER_Y`), shadows +30, highlights -20 and the raw tone curve. It
never copies the embedded preview (the camera's or a converter's edit). The
first source of a photo stores the meter in the catalog, so thumbnail, preview
and full resolution render alike; `develop.set_look` applies it. Capture-time sorting keeps the
mtime order while metadata loads and sorts once when it is done.

Thumbnails (`thumbs.blood`, `catalog/thumbs.blood`) look like the Develop view
of the photo with its edit, only smaller: the decode (preview size, the
preview file when there is one) goes through `develop.export_async` with the
photo's edit, default look and scene points, at the size of the Develop view
(develop resamples before its tone curve, so the render size matters), and an
io worker filters it down to 512 px in linear light. Decodes of edits
without film skip the file analysis (film alone reads it; a render that finds
film on after such a decode decodes again). The grid and the filmstrip
request in one batch, prefetch first and the cells in view last from the
bottom, so the screen loads first in reading order. Thumbnail and scopes renders keep
their film tables for the next one (`develop.ExportTables`). `GHEST_THUMBLOG=1`
prints a line per stage. The files are 8-bit
Display P3 with the sRGB curve (`gpu.TextureFormat.RGBA8SrgbP3`, drawn
like the develop output), lossless JPEG (lossy JPEG moved colours by 0.6 to
1.4 dE00), pruned by LRU to 1 GB at start. The script command `match`
(`match.blood`) measures thumbnail and previews against the Develop image.

Pixel view (Loupe and Develop, zoom up to 32): from `View.nearest_zoom` (2 to 4)
the shown view blends to the develop output at the center of each source
texel (`develop.pixel_view`, after `render_view`). The develop output itself
(sharpening, noise reduction, film) is the smooth render, and exports and
thumbnails never take this pass. The grid (`K`, or Settings) is UI lines on
the texel edges (`Placed.texel_to_view`), fading in from 8 to 24. Both
need texels that are photo pixels: full resolution, not a preview or a
texture reduced to `MAX_TEXTURE_SIZE`.

Offscreen test runs never open a window:

    ./build/ghest --root /tmp/t --open <path> --module develop \
        --script steps.txt --screenshot out.png [--size 1440x900 --dpi 2]

The script format is documented at the top of `script.blood`. Offscreen runs print
photo switch times (first pixels, sharp at fit, full resolution, with decode
and upload notes; also in a window with `GHEST_TIMING=1`; `GHEST_PACE=1` runs
offscreen frames at 60 Hz; `GHEST_LIVE=1` runs the script in the real window,
with present intervals and input-to-display times under `GHEST_PERF=1`), frame time statistics at exit, phase times of frames over 16 ms, and painter
numbers for the script command `stats` (frames skipped, tiles painted, frames a
window would stay awake). With `GHEST_DIFF=1` they print the draw commands that
differ from the previous frame.

Performance window (Window menu, Cmd+Alt+P; macOS only; `perf_window.blood`,
`perf_window_view.blood`, `perf_report.blood`): display intervals, CPU and GPU time per frame, a
timeline of threads, GPU stages and jobs, a summary by self time and a waterfall
of file and decode jobs. It records only while it is open. It is a second SDL
window (`platform.aux_*`) with its own painter (`gpu.aux_*`); its events and draws
make no main frames. Its layer keeps display sync on: without it each present
doubles the missed refreshes of the main window. To show new work, put
`core.Trace.begin` and its end around it. The script command `perf` drives it; `perf shot PATH`
saves its picture in offscreen runs, `perf print` writes the thread time by name.
Reads inside a decode job are shown as Files, waits for the disk as Wait
(`Trace.part_as`); Disk is the last measured read speed of originals, without reads from the
file cache of the system. A step that reads a file tells its size with `Trace.bytes`.
Spans of frames and spans of jobs have their own limits (`PerfWindow.prune`), so the jobs of
a load stay when many frames come. Copy report (`Cmd+C` in the window, script
`perf report PATH`) gives the recording as Markdown for an AI: what limits a load, times by
step, jobs with their file and steps, the slowest frames. It has file names, but no folders.

A frame that changes nothing on screen does not wait for the display. After some of them the
loop waits itself (`App.refresh_wait`). An animation sets `ui.animating` only while something
moves, and uses `request_wake` for a later change, as the messages do.

Cold load (`cold_load.blood`, `Shift+Cmd+B`, button in the Performance window, script
`perf cold`): drops the previews, full resolution files, thumbnails and film analysis of
the photos on screen, in memory and on disk, and their originals from the file cache of
the system (`decode.uncache_file`, macOS only), then measures how they load again. A
message gives the time. A new cache file of a photo must be in `ColdFile`. Nothing
starts a load between (`cold_holding`). The time ends when all thumbnails on
screen are there. The files of other photos, edits, metadata, AI masks and remove
patches stay.
