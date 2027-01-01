# Ghest film engine: design decisions

Read first: `science.md` (model, data, architecture, sections 5 and 6) and
`engine.md` (what is built). This file fixes the decisions and the
contracts between the parts.

## Decisions

1. Hybrid engine (science.md 5.1 option C). Spectral precompute into LUTs on
   the GPU at stock change; per-layer spatial passes in film units (µm); a
   per-pixel spectral "reference" kernel for validation and max-quality export.
2. Stage order exactly as science.md 5.2. When `film.enabled`, stages 6-11
   replace the develop tone map and the old grain. Basic tone sliders and WB act
   before the film (scene edits). Curves, HSL, colour grading act after it.
3. Precision: RGBA32F for stages 3-9 at export, RGBA16F allowed for the
   interactive proxy.
4. View independence: every kernel size is µm on the film. Long-range effects
   come from a cached coarse field of the whole frame; short-range ones run at
   working resolution with a margin. Grain is a deterministic field in film
   coordinates of the uncropped oriented frame: crop, zoom and tiles never
   change the pattern.
5. Data: one JSON per stock in `data/film/stocks`, schema in
   `src/film/stock.blood`, part of the assets. Spectral grid
   380-780 nm, 5 nm. Layer order B, G, R; dye order Y, M, C.
6. Licences: our code is original. Do not copy GPL code (spektrafilm is GPLv3).
   Reading papers and datasheets is fine. Data derived from spektrafilm profiles
   (CC BY-SA 4.0) may be used with attribution in its provenance block and in
   `data/film/LICENSE-CC-BY-SA-4.0.md`; such files keep that licence.
7. Parameters: `core.FilmParams` (`src/core/film.blood`). Additive only.

## Packages and ownership

| Part | Files | Owner task |
|---|---|---|
| Contract | `src/core/film.blood`, `src/film/stock.blood` | parent |
| Stock data + tooling | `data/film/**`, `tools/filmdata/**` | data |
| Colour engine (stages 3, 5, 6, 9-11 + scan, reversal, B&W) | `src/film/*.blood` (except stock, spatial*), `src/film/shaders/film.metal`, integration in `src/develop` | engine |
| Spatial passes (stages 2, 4, 7, 8, borders) | `src/film/spatial*.blood`, `src/film/shaders/spatial.metal` | spatial |
| UI, presets, catalog serialization | `src/app/film_panel.blood`, `src/catalog` | ui |

The build compiles `src/film/shaders/film.metal` and `spatial.metal` into the assets.

## Spatial pass interface (engine calls, spatial implements)

`Spatial` (`src/film/spatial*.blood`) owns the pipelines and the cached coarse fields. All of
its passes take the command buffer, the stock, `core.FilmParams` and the place of the working
image on the film:

```blood
pub struct FilmGeometry {
    um_per_px: f32         // film µm per working pixel
    origin_px: [f32; 2]    // region origin in oriented uncropped source pixels (working scale)
    scale: f32             // working pixels per source pixel
    frame_px: [f32; 2]     // uncropped oriented frame size in source pixels
    seed: u32              // photo seed (catalog id hash) ^ FilmParams.grain_seed
}

// Coarse field: whole frame at about 1024-2048 px long side, cached by a key of (source,
// stock, spatial params). Its textures are what the fine passes sample.
s.prepare_coarse(cmd, exposure_coarse, stock, p, key, exporting) -> CoarseField

// Stage 2 and 4, in place on linear layer exposure h (B, G, R in xyz, RGBA).
s.exposure(cmd, h, coarse, stock, p, g)

// Stage 7 and 8, in place on layer density d (B, G, R in xyz). sub carries the
// fast/mid/slow share of the density (from the curve sublayers) for grain.
s.density(cmd, d, sub, stock, p, g)

// Borders: unexposed rebate run through the same chain (engine renders it as
// zero exposure); spatial provides the mask and edge print coverage.
s.border_mask(cmd, out, stock, p, g)
```

The DIR pass (stage 6) lives in the engine; the engine builds its 200 µm
tail from its own coarse exposure (`engine.blood` `encode_coarse`).

## Validation (science.md 6)

`./build.sh test film`: step wedge through each stock, compare densities with the
datasheet curves (max error target 0.03 D on the straight line); gray ramp
neutrality through negative + print; colour checker renders; grain RMS at 48 µm
equivalent vs datasheet; zoom/tile invariance of grain and halation
(bit-equal across tiles, statistically equal across zoom); cost per pass at
2560x1600 and 100 MP export.
