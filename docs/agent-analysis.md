# Agent image analysis

`tools/mcp/ghest_analysis.py` holds pure-Python (standard library only) image
analysis, scope and reference-matching tools for Ghest agents. It does not read
pixels from disk and does not change any edit or history.

## Interface

```python
import ghest_analysis

TOOLS                       # standard MCP tool definitions, names prefixed ghest_
result = ghest_analysis.handle(name, args, render, reference)
result = ghest_analysis.match_edit(args, call, render, reference)  # MCP ghest_match_palette
```

- `render(**kwargs)` returns `(width, height, rgb_bytes)` for the current photo
  or a preview. Accepted kwargs: `max_size`, `region` (`[x, y, w, h]`
  normalized 0..1 of the final image), `before`, `patch`, `photo`, `revision`.
- `reference(path, max_size)` returns the same `(width, height, rgb_bytes)` for
  a reference image file.
- `rgb_bytes` is tightly packed RGB8 sRGB.
- `call(method, params)` returns the result of a native control method. Only
  `match_edit` uses it (`get`, `validate`, `schema`).
- Results are dicts. Invalid arguments, unknown tools or bad provider output
  raise `ValueError`.
- `handle` passes `max_size` to `render`, always. It passes the other render
  options only when the caller supplies them.

Tools that inspect the current photo accept `max_size`, `region`, `before`,
`patch`, `photo` and `revision`, plus the tool-specific arguments below.
Default `max_size`: analyze 512, palette 384, histogram 512, sample 1024,
waveform 320, vectorscope 320, reference compare/match 384, analyze_reference
512. Allowed `max_size`: 16..2048.

Reference tools take `path` (a string). The MCP server returns scope images
as PNG content alongside the JSON text.

## Tools

### `ghest_analyze`

Analyze the current render. Returns one image-analysis object:

| Field | Meaning |
| --- | --- |
| `width`, `height`, `pixels` | Rendered size. |
| `mean_rgb` | Mean R, G, B, 0..255. |
| `mean_lab` | Mean CIE Lab (D65), L 0..100. |
| `mean_luma` | Mean Rec.709 luma on sRGB-encoded RGB, 0..255. |
| `median_luma`, `std_luma` | Luma median and standard deviation, 0..255. |
| `mean_linear` | Mean linearized luma, 0..1. |
| `luma` | Percentiles `p005, p01, p05, p10, p25, p50, p75, p90, p95, p99, p995`, 0..255. |
| `contrast` | Luma spread `p95 - p05`, 0..255. |
| `dynamic_range_stops` | `log2` linear luma ratio from `p005` (or first usable dark percentile) to `p995`, stops 0..20. 0 for flat images. |
| `saturation` | Mean HSV saturation, percent 0..100. |
| `chroma` | Mean Lab chroma, 0..~140. |
| `chroma_relations` | `mean_a`, `mean_b`, `lab_hue_deg`; `mean_cb`, `mean_cr`; chroma `p90`; `neutral_pct` (chroma < 5), `vivid_pct` (chroma >= 25); `by_luma` mean chroma for `shadows`, `midtones`, `highlights`. |
| `saturation_by_hue` | 12 hue bins (30 degrees, `centers_deg` 15, 45, ...): `share_pct` of sampled pixels with HSV saturation >= 0.10, `mean_saturation_pct`, and `mean_chroma` per bin. |
| `sharpness` | Mean absolute luma step per pixel, 0..255. |
| `grain` | `sigma` (luma units), `amount` 0..100, `size` 0..100, `roughness` 0..100. Estimates from the smoothest parts of the image, not exact slider values. |
| `rolloff` | 0..1 highlight shoulder softness (0 = hard clip/weak shoulder, 1 = long gradual rolloff into white). |
| `clipping` | `black_pct` (luma <= 2), `white_pct` (luma >= 253), `channel_black_pct`, `channel_white_pct` (per channel sample percentages). |
| `zones` | `shadows`, `midtones`, `highlights`: mean `rgb`, mean `lab`, `share_pct` of pixels (luma zones < 85, 85..169, >= 170). |

### `ghest_palette`

Arguments: `k` (1..16, default 6).

Returns `{width, height, k, colors}`. Each colour: `hex`, `rgb`, `lab`,
`share_pct`. Colours are sorted by share, use a deterministic seeded k-means
over at most 4096 pixels, and may number fewer than `k` for flat images.

### `ghest_histogram`

Arguments: `bins` (4..256, default 64).

Returns `{width, height, pixels, bins, channels, clipped}`. `channels` has
`r`, `g`, `b`, `luma`; each is a list of `bins` values in percent of pixels
(about 100 total). `clipped` matches the analysis clipping fields.
`handle` also accepts the legacy plural spelling `ghest_histograms` as an
internal alias; only `ghest_histogram` is exposed in `TOOLS`.

### `ghest_sample`

Arguments: `x`, `y` (0..1, required), `radius` (0..64 pixels, default 0).
`x`, `y` index the rendered image; `1.0` clamps to the last pixel. `radius`
averages a square box around that pixel.

Returns `x`, `y`, `px` (pixel index), `radius`, `box` (`[x, y, w, h]` pixels),
`rgb` (0..255 floats), `hex`, `lab` (`[L, a, b]`), `luma` (0..255), `hsv`
(`h` 0..360, `s` and `v` percent).

### `ghest_waveform`

Arguments: `cols` (8..128, default 48), `levels` (8..64, default 24),
`channels` (`luma`, `rgb` or `all`, default `all`), `include_grid` (boolean,
default false).

Compact default result: `{width, height, cols, levels, channel_names,
channel_stats, column_mean, _images}`. `channel_stats` has per channel
`mean`, `p05`, `p50`, `p95` and `spread` (luma units 0..255, derived from the
level grid). `column_mean` is mean luma per column (0..255). `_images` holds
one scope image as `(width, height, rgb_bytes)`.

Density grids are omitted by default. With `include_grid: true` the result
also has `channels`: each grid is `levels` rows (row 0 = darkest, last =
brightest) by `cols` columns, values 0..99 normalized per channel.

### `ghest_vectorscope`

Arguments: `grid` (16..128 cells per axis, default 64), `include_grid`
(boolean, default false).

Uses full-range Rec.709 Cb/Cr with range +/-0.55. Compact default result:
`{width, height, grid, range, mean_chroma, p95_chroma, max_chroma,
hue_histogram_pct, _images}`. `hue_histogram_pct` has 12 bins of 30 degrees
starting at red (0..30, 30..60, ...), percent of sampled pixels with HSV
saturation >= 0.10. Chroma values are in Cb/Cr units (neutral 0). `_images`
holds one scope image.

The density grid is omitted by default. With `include_grid: true` the result
also has `density`: `grid` rows top to bottom (high Cr at top) by `grid`
columns left to right (low Cb at left), values 0..99 normalized.

### `ghest_analyze_reference`

Arguments: `path`, `max_size` (default 512), `k` (1..16, default 6).

Returns `{path, width, height, analysis, palette, luma_histogram}`.
`analysis` is the `ghest_analyze` object, `palette` is `{k, colors}`, and
`luma_histogram` is 32 percent bins.

### `ghest_compare_reference`

Arguments: `path`, render options, `k` (default 6).

Returns `{path, reference, render, delta, tonal_mapping, suggestions}`.
`reference` and `render` are summaries with the same fields as analysis (minus
`pixels`). `tonal_mapping` (also inside `delta`) maps current to reference
luma: `percentiles`, `current`, `reference`, `target` (0..255 arrays) and
`points` (`[current, reference]` pairs). `delta` contains:

- `mean_rgb`, `mean_lab`, `mean_luma`, `median_luma` (reference minus render)
- `exposure_ev` (`log2` of linear mean ratio)
- `contrast`, `std_ratio`, `dynamic_range_stops`, `saturation`, `chroma_ratio`, `sharpness`
- `grain_sigma`, `grain_amount`, `rolloff`
- `clipping` (`black_pct`, `white_pct`)
- `luma_percentiles` (per-percentile delta)
- `histogram_distance` (0..1 total variation on 64 luma bins)
- `palette_distance` (share-weighted Lab delta E of nearest palette colours)
- `zones`: for `shadows`, `midtones`, `highlights`: `delta_rgb`, `delta_lab`,
  `wheel_hue`, `wheel_saturation`, `wheel_luminance`

`suggestions` gives rough slider hints: `exposure`, `contrast`,
`saturation`, `vibrance`, `grain_amount`, `grade_global`, `grade_shadows`,
`grade_midtones`, `grade_highlights`.

### `ghest_match_palette`

Arguments: `path`, render options, `strength` (0..1, default 1), `k` (palette
size for diagnostics, default 6).

The MCP tool (`match_edit`) is a closed loop. Each step changes a control
toward a statistic of the target, renders the candidate and measures it. A
step is kept only when the measured distance to the target gets smaller (the
HSL step: when its hue bands come nearer to the reference). The target is
between the render and the reference by `strength`.

Returns `{path, photo, revision, strength, patch, diagnostics, match}`.
`patch` is a partial edit with absolute values for `ghest_set_edit` and the
returned `revision`. `strength: 0` returns an empty patch and no `match`.

- tonal: `exposure`, `contrast`, `highlights`, `shadows`, `whites`, `blacks`
- white balance: `temperature` (kelvin for a raw photo), `tint`
- colour: `saturation`, `grade_shadows`, `grade_midtones`, `grade_highlights`
- `hsl`: only the hue bands with at least 5 % of the pixels in the two images
- a target with almost no colour: `saturation` and `grade_global` in place of
  the white balance, the zone wheels and `hsl`

Each control has a limit for its change from the value before the match:
exposure 2, contrast 30, highlights and shadows 40, whites and blacks 30,
temperature 35 (raw: 50 mired), tint 25, saturation 35 (a target without
colour: -100), wheel saturation 18, HSL hue 12, saturation 20, luminance 8.
The patch has no tone curve, vibrance or grain.

`match` has `renders`, `target` and `achieved` (`luma` percentiles, `mean_a`,
`mean_b`, `chroma`), `distance` (`before` and `after`: `tone`, `cast`,
`chroma`, `zones`, `total`) and `limited` (the controls that came to their
limit). `diagnostics` has `exposure_ev`, `rolloff` and `grain` (each with
`reference` and `render`), `histogram_distance` and `palette_distance`.

`handle` still gives the estimate from one render for this name: relative
changes with `curve_rgb`, `vibrance`, `grade_global` and grain keys, plus
`reference`, `render` and `tonal_mapping`.

## Units and conventions

- RGB values are sRGB-encoded 0..255 unless stated.
- Luma is Rec.709 `0.2126 R + 0.7152 G + 0.0722 B` on encoded values.
- Lab uses D65 sRGB. Chroma is Lab `sqrt(a^2 + b^2)`.
- Dynamic range is the `log2` linear luma ratio between the dark (0.5%)
  and bright (99.5%) percentiles.
- Saturation-by-hue bins use HSV saturation and Lab chroma, split at 30
  degree hue steps starting at red.
- Tonal mapping arrays use luma 0..255 at percentiles 0.5, 1, 5, 10, 25,
  50, 75, 90, 95, 99 and 99.5.
- Waveform and vectorscope numerical grids are opt-in with
  `include_grid: true`; default results stay small and carry summary values
  plus the scope image.
- Grain, sharpness and rolloff are deterministic image estimates. Grain reads
  the high-pass luma noise in 8-pixel blocks and uses the blocks with the
  least noise, so fine texture does not read as grain. Clipped blocks are
  left out. Grain slider values are approximate mappings from that noise.
- All results are JSON-serializable except `_images` pixel bytes.

## Tests

```sh
python3 tools/mcp/test_analysis.py
```

Tests use synthetic RGB images only (gradients, solids, quadrants, seeded
noise) and fake `render`/`reference` providers. They cover tool schemas, input
validation, colour maths, scopes, reference comparison, patch validity,
option forwarding and the closed-loop match (a fake editor renders each
candidate).
