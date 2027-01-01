# Film stock data

One JSON file per stock in `stocks/`, schema in `src/film/stock.blood`
(JSON keys = field names). Shared spectra in `common.json`, schema in
`src/film/common.blood`. The build copies both into the assets of the app.

Built by `tools/filmdata/build.py` (stocks) and `tools/filmdata/build_common.py`
(common). Do not edit the JSON by hand: change the tools or the digitized
tables in `tools/filmdata/digitized/` and rebuild. Validation: `REPORT.md`
(`tools/filmdata/report.py`) and `./build.sh test film`.

Licences: see `NOTICE`, `LICENSE-CC-BY-SA-4.0.md`, `CHANGELOG.txt`. Files with
spektrafilm-derived data are CC BY-SA 4.0 (their `provenance.licence` says so).

## Validation at load

`film.load_stocks` runs `film.parse_stock` on every embedded file. It checks
the JSON, then the decoded values, and skips a file with any
problem. Messages name the file and the path, e.g.
`film: x.json: spectral.dye_density[1]: has 80 values, want 81`. Checks:

- required keys; enum names (`kind`, `process`, `densitometry`) and string
  sets (`base.antihalation`, `spectral.masking_mode`, `curves.model.type`,
  `log_h_ref_source`); `id` = file name;
- fixed lengths: spectral rows 81, `[3]` / `[3][3]` blocks, curve, sublayer
  and push rows the same length (at least 16), RMS and MTF rows as long as
  their x axis;
- sampling: `log_h_step` in (0, 0.5], x axes (`rms48_density`, `freq_cpmm`,
  `reciprocity.t_s`, `push_pull.stops`, `grades.grade`) increasing;
  characteristic curves monotone (rising, falling for reversal) within
  0.01 D; cdf3 sigma sign matches the curve direction;
- ranges: dye peak 1, dmin >= 0, log sensitivity within +-20, MTF 0..2,
  halation amount, DIR tail weight and clumping 0..1, base thickness
  0..400 um, refractive index 1.3..1.8, `layers` 0 / 1 / 3 and consistent
  with the kind.

`common.json` gets the same structural check (`cmf_xyz` 3 x 81, every
`spd`, `response` and `transmittance` 81 samples).

## Schema additions (2026-10-23)

All additive. A field that is absent or zero keeps the old meaning.

| Field | Type | Meaning |
|---|---|---|
| `densitometry: "Visual"` | enum value | ISO 5-3 visual density: `common.json` densitometer `visual` (CIE illuminant A x y-bar, peak 1, same row in B, G, R). All B&W stocks use it. |
| `layers` | u8 | 1 = one silver layer (B&W; the three rows are copies, use row 1), 3 = colour. 0 = file older than this field: treat as 3 copies for B&W kinds. |
| `log_h_ref_abs` | f32 | absolute log10 lux·s of curve log H 0 (the normal mid-gray exposure), for exposure from EXIF and scene luminance: `logH_rel = log10(H_lux_s) - log_h_ref_abs`. Valid only when `log_h_ref_source` is not empty. |
| `log_h_ref_source` | string | `"datasheet"` (printed Log H Ref, Kodak still films), `"sheet_axis"` (our curve fitted to the datasheet curves on their lux·s axis), `"iso_estimate"` (relative datasheet axis: log10(q K / ISO), q 0.65, K 12.5), `""` unknown. |
| `process: "K14"` | enum value | Kodachrome (dyes formed in processing, no couplers in the film). |
| `scan_process` | enum value | lab scanner profile of the emulsion when it is not the process's (CineStill 800T: `"ECN2"`, a Vision3 emulsion developed in C-41). Absent = the process. |
| `grades` | list of Grade | B&W papers: one row per multigrade filter grade, grade 2 included. `grade` (00 = -0.5, half grades x.5), `iso_p` (ISO paper speed P), `iso_r` (ISO range R), `log_h_min`, `log_h_step`, `samples` (one layer). Same curves as the `push_pull` grade rows, which stay for old readers. |

## Grids and orders

- Spectral: 380-780 nm, 5 nm, 81 samples, everywhere.
- Layer order B, G, R (blue-sensitive first). Dye order Y, M, C.
- Curves: `samples[layer][k]` at log H = `log_h_min + k * log_h_step`
  (step 0.025). Outside the table, hold the end values.

## Units and meaning

### Exposure axis (`curves`)

`log H` is log10 exposure relative to the normal exposure:

- Camera films: 0 = a mid-gray (18 %) card exposed at box ISO under the
  balance illuminant. For Kodak still films this is the datasheet "Log H
  Ref". Where the sheet prints no reference it is spektrafilm's mid-gray
  anchor, or, for our own digitized sheets, it is derived from the ISO
  speed point (B&W: speed point + 1.00; colour negative: + 0.76;
  reversal: - 0.09; meter K = 12.5, lens q = 0.65).
- The engine normalizes layer exposure per layer: H_i = (integral of
  E(l) S_i(l)) / (integral of 0.18 E_balance(l) S_i(l)), with
  S_i = 10^log_sensitivity_i. So the absolute level of `log_sensitivity` is
  free; only its shape matters.
- Print film and colour paper: 0 = the print exposure that a mid-gray negative
  (camera log H = 0) gives at nominal printer lights (25/25/25). The engine
  normalizes per print layer so. Spektrafilm's convention; it puts a
  midscale neutral of about 0.75-0.8 Status A density at 0.
- B&W paper: 0 = the exposure that gives Dmin + 0.6 on the grade-2 curve.

### Density (`curves.samples`, `push_pull.samples`, `sublayers`, `model`)

Samples are analytical dye densities in units of the dye's peak: the
spectral density of the processed film is

    D(l) = dmin(l) + sum_i samples_i(log H) * dye_density_i(l)

with `dye_density` peak-normalized (max = 1). `dmin_included` is false: Dmin
is in `spectral.dmin`. Integral (Status M/A) densities are not stored; compute
them from D(l) with `common.json` densitometers (as `REPORT.md` does).

The curves are the datasheet curves of a uniform gray scale. They include
the self-inhibition of DIR couplers. The engine must pre-invert its DIR model
so that a gray ramp still reproduces these curves (science.md 4.1).

`sublayers[layer][fast, mid, slow]`: density share of each emulsion speed,
same sampling; they sum to the layer curve (within 0.01). Grain uses them.

`model` (`type: "cdf3"`): per layer `D = sum_k a_k Phi((logH - c_k) / s_k)`,
k = fast, mid, slow, Phi the normal CDF. Reversal stocks store s_k < 0 (the
curve falls). Same units as the samples. For spektrafilm stocks this is the
spektrafilm model; for digitized sheets it is our fit.

### Spectral

- `log_sensitivity`: log10 spectral sensitivity per layer (1 / exposure in
  erg/cm^2 for `sensitivity_density_ref` over Dmin, as on the datasheets).
- `dye_density`: peak-normalized spectral density per dye. Colour negatives
  have small negative lobes where the coloured masking couplers are used up
  (`masking_mode: "negative_lobes"`, spektrafilm's model). With this mode the
  orange mask is part of `dmin` and of the dye spectra; nothing else to add.
- `dmin`: spectral density of the unexposed processed film (base + fog + mask).
- `midscale_neutral`: spectral density of a midscale neutral patch (check
  value, from the datasheet).

### B&W conventions

- `kind` BW_Negative / BW_Paper: the three layers are copies. The engine
  uses layer 1 (G) only. Exception: multigrade papers may store the
  high-contrast emulsion sensitivity in row 0 and the low-contrast one in
  row 2, with their sum in row 1 (provenance says so).
- `dye_density` is the spectral density of developed silver (estimated,
  nearly flat; warm-tone paper absorbs more blue).
- Ilford `log_sensitivity` comes from wedge spectrograms "to tungsten light
  (2850K)": the 2850 K Planck spectrum is divided out (log10 subtracted,
  relative to 560 nm) to give equal-energy sensitivity.
- `densitometry` is `Visual` for B&W (ISO visual density, `common.json`
  densitometer `visual`); `layers` is 1.
- B&W negative push rows: one row per developer time of the datasheet family
  of the normal curve, `stops = log2(t / t_normal)`. The datasheet EI table
  for push processing is in `tools/filmdata/digitized/<id>/meta.json`.
- B&W paper grades: `grades` rows (with ISO P and R), and for old readers
  the same curves as `push_pull` rows, one per multigrade filter grade,
  `stops` = grade (00 is stored as -0.5, half grades as x.5). The base
  `curves` are grade 2. All rows share the base log H axis (the datasheet
  relative exposures, so grade speed differences are kept). The engine
  interpolates rows by `Film_Params.bw_grade`.

### Push / pull

`push_pull[i]`: `stops` (positive = push). Either full `samples` (same grid as
`curves`, same log H axis: 0 = normal exposure at box ISO, not at the push
EI; rating at a higher EI is a separate exposure shift of -0.301 * stops), or
a morph when `samples` are empty:

    D_push(log H) = fog + gamma * D_base(log H - toe_shift)   (per layer, curve units)

Rows with samples may carry the fitted morph too (Portra 800); use the
samples. Colour negatives without push data get estimated morph rows (-1, +1,
+2) fitted to the Portra 800 push curves. Rows are sorted by `stops`.

### Other blocks

- `granularity`: `rms48_density` = integral density of the RMS rows;
  `rms48[layer]` = RMS granularity x 1000 at a 48 um circular aperture;
  `rms48_at_1` = single diffuse RMS at D = 1 when only that is published;
  `pgi` = Kodak Print Grain Index (4x6 in print from 135) when published.
- `mtf`: `freq_cpmm` (cycles/mm), `response[layer]` as a fraction (1 = 100 %,
  values above 1 are the adjacency bump).
- `reciprocity`: rows `t_s` (exposure time, s) and `dlog_h[layer]`: change of
  effective log exposure. From the datasheet table:
  `dlog_h_i = -0.301 * stops + filter density in the layer band` (a CC xR filter
  adds x/100 in B and G, xM in G, xY in B, xC in R, xG in B and R, xB in G and
  R). Between rows interpolate in log t; below the first row 0.
- `dir`: `matrix[k][i]` = log exposure reduction of layer i per unit
  density of layer k (donor row). Spatial spread: Gaussian `radius_um` plus an
  exponential tail `tail_um` with weight `tail_weight`.
- `grain`: `cloud_um[layer][fast, mid, slow]` dye cloud / grain diameter,
  `clumping` (0 = Poisson), `seed` (0 = derive from the photo). The fitted
  `cloud_um` is the Nutting equivalent grain size (0.25-2.4 um). Since
  2026-10-24 the engine does not read it: correlation sizes come from the
  literature (src/film/spatial_grain.blood), the amplitude from the rms48
  data. `clumping` > 0 still sets the clump share.
- `halation`: `amount` = energy fraction of the exposure that comes back by
  reflection at the back of the base (before the layer share); `color` = share
  per layer B, G, R. Kernel radius from `base.thickness_um` and
  `base.refractive_index` (science.md 1.11).
- `base`: `antihalation` "remjet" | "ahu" | "gray" | "none";
  `ah_density` = density of the AH layer at the halation wavelengths.
- `provenance.notes` starts with `quality: A|B|C` and lists every
  conversion and estimate.

## Estimates (used where no data exists)

All estimates are named in `provenance.notes`. Formulas are in
`tools/filmdata/estimates.py` and `sheets.py`.

- DIR (colour camera films): fitted per stock to the datasheet MTF by
  `tools/filmdata/dirfit.py`, a CPU copy of the engine's development step.
  Linearized for a small neutral sinusoid at mid-gray the model gives
  MTF_i(f) = O_i(f) (1 - a_i G(f)) / (1 - a_i), with a_i = sum_k M_ki C_k'(0)
  the self-inhibition of layer i, G the inhibitor spread (Gaussian sigma
  `radius_um` + the 200 um tail, weight 0.06) and O_i = exp(-(f/fc_i)^beta)
  the optical MTF. The bump above 100 % fixes a_i, its position the radius.
  M = M0 diag(d): spektrafilm's published default coupler matrix (divided by
  the donor dye peak) with each receiver column scaled by the fitted d_i, so
  the interlayer structure is kept and its strength follows the measured
  self-inhibition. Bounds: sigma 8-40 um, a_i <= 0.6 (no fold of the
  pre-coupler curve). Each stock notes d, a, sigma, the fit rms and the
  ColorChecker interimage saturation gain (chroma of the Status densities
  with / without DIR). Stocks whose MTF is copied from another stock get
  that stock's fit (grade C). Silver B&W films have no DIR (adjacency is a
  spatial parameter).
- Halation: `amount = A0 * 10^(-2 * ah_density / cos 45)`, A0 = 0.10 colour
  (red light reaching the base ~0.4 x forward-scattered share beyond the
  42.5 deg critical angle ~0.25), 0.05 B&W; rem-jet = 0. Colour share 0, 0.3,
  1 (B, G, R): mostly red light reaches the base and re-exposes the red layer
  next to it, a little the green layer above: the red to red-orange halo of
  CineStill 800T. Ring radius = 2 t tan(asin(1/n)) = 1.83 t (acetate):
  about 247 um for the 135 um Vision3 / CineStill base. No published halation
  PSF exists for any stock; amounts are estimates.
- AH densities (red, `estimates.AH_DENSITY`): AHU "strong" 0.7, "weak" 0.35
  (colloidal silver AHU at 6-8 mg/ft^2, US5318885; the strength is the tag
  of the spektrafilm profile: Kodak Gold / UltraMax, Fuji C200 / Superia are
  "weak"), gray base 0.3, B&W AHU 0.5, rem-jet 2.0 (amount 0), none 0.
  Vision3 (2026 AHU that replaces rem-jet) counts as strong.
- Grain cloud size (`estimates.grain_fit`): per layer
  sigma^2 A48 = kappa sum_s a_s D_s, with D_s the own-layer net Status density
  times the sublayer share at the exposure where the neutral scale reads the
  RMS row density, kappa = 0.4343 (silver, Nutting) or 0.4343 / 4 (dye
  clouds; Poisson clouds of peak density d_c give sigma^2 A = a d_c D).
  Diameters fast, mid, slow = q d, d, d / q. With RMS rows vs density (the
  Selwyn-Nutting check: one size would give sigma ~ sqrt(D); Kodak cine rows
  fall slower, the sublayers explain it) d and q (1-2.5) are fitted; with one
  RMS at D = 1, q = 1.4. A Gaussian cloud (FWHM = diameter) may not cut the
  datasheet MTF at its last frequency; fast clouds above that bound are
  clamped (noted per stock).
- RMS from PGI (Kodak still negatives): RMS = 3 x 10^((PGI - 25) / 73).
  PGI is logarithmic in print granularity (Bartleson grain ruler
  G = 80 log10 sigma + c, US5629769; Kodak's tables add 22 PGI per doubling
  of print magnification: k = 22 / log10 2 = 73; 4 PGI = 1 JND). Anchor PGI
  25 (Kodak's finest colour negative, visual threshold) = RMS 3. Check: Portra
  400 (PGI 37) gives 4.3, Fuji Pro 400H (same class) prints RMS 4. No Kodak
  colour negative sheet gives both numbers.
- MTF: when the sheet has none, the MTF of a stock of the same class.
- Base thickness: typical value for the base type when the sheet has none
  (Kodak still 135: 0.13 mm as printed on the Portra / Ektar / Gold sheets;
  Vision3: 0.135 mm, secondary source; 2393: 119 um ESTAR, secondary source).
- Silver spectral density: `1 + k (560 - l) / 180`, k = 0.06 neutral,
  0.25 warm, normalized.

## common.json

| Key | Type | Meaning |
|---|---|---|
| `cmf_xyz` | [3][81] | CIE 1931 2 degree x, y, z |
| `illuminants` | list of {id, name, spd[81], notes} | relative SPD, 100 at 560 nm |
| `densitometers` | list of {id, name, response[3][81]} | linear spectral products B, G, R, peak 1 |
| `filters` | list of {id, name, transmittance[81]} | full-filter transmittance |
| `upsampling` | string | spectral upsampling method of the engine |
| `provenance` | as in stocks | sources and notes |

Illuminant ids: `D50`, `D55`, `D65`, `A`, `3200K`, `3400K` (Planck),
`xenon` (Kinoton 75P projector lamp), `enlarger` (3200 K Planck x Schott KG3
2 mm heat filter). Stocks reference these ids in `balance_illuminant` and
`viewing_illuminant` (camera films: D55 or 3200K; papers: enlarger / D50;
print films: enlarger / xenon; reversal viewing: D50 light table).

Densitometer ids: `status_a`, `status_m` (ISO 5-3:1995 tables 3 and 4,
interpolated in log10 to 5 nm, table slopes outside the listed range),
`visual` (ISO 5-3 visual: CIE A x y-bar, peak 1, same row in B, G, R).
APD needs a print film sensitivity and is not a table here.

Filter ids: `kg3_2mm` (Schott KG3), `dichroic_yellow`, `dichroic_magenta`,
`dichroic_cyan` (estimated shapes, edges at 500 / 505-585 / 600 nm, stop band
T = 0.01). A dichroic head at u CC units covers the fraction
`c = (1 - 10^(-u/100)) / (1 - 0.01)` of the beam, so
`T_u(l) = 1 - c (1 - T_full(l))`; the stop band then has density u/100.

Spectral upsampling (`upsampling: "otsu2018_prior_jakob_hanika_2019"`): a
natural reflectance prior from `reflectance_prior.json` (Otsu et al. 2018
basis of measured reflectances, soft cluster tree, made by
`tools/filmdata/build_prior.py`), flat near white, with a Jakob-Hanika 2019
sigmoid correction fitted on top so the colour is exact (src/film/upsample.blood).
