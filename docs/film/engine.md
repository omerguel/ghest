# Film colour engine: as built

Companion of `DESIGN.md`. Code: `src/film` (engine, prepare, spectra, upsample,
multigrade), `src/film/shaders/film.metal`, glue in `src/develop/film.blood`,
tests in `src/film/*_tests.blood` (`./build.sh test film`).

## Chain

| Stage | Where | Encoding |
|---|---|---|
| 1 scene edits | `develop_scene` (develop.metal): WB, exposure, dehaze, local tone; contrast / whites / blacks as scene luminance gains. Whites / Blacks act relative to the frame (`Source.scene_pts`, the 1 %, median and 99 % luminance points of the source from a histogram at load): Whites from 40 % of the way median -> 99 % point up, Blacks from the 1 % point to 60 % of the way to the median; the fixed windows (+0.5..+2.5 / -6..-2 stops) only without points (PQ / HLG sources). Raw sources: exposure from the scene meter of the raw data (`develop.blood` `scene_meter`: median at 0.125 after BaselineExposure, +-3 EV), not the default look (which copies the embedded preview) and without the look's local tone. JPEG / HEIC sources (display-referred, peak <= 1) get their highlights and toe partly reopened first (white -> 3, log slope 0.85 below mid gray) | RGBA16F, canvas |
| 1' film base | `develop/film.blood` film base: raws with visible sensor noise (`develop/noise.blood` profile, sigma^2 = a Y + b, gate 4 % at the frame median) go into the film without it (luminance sigma filter at 2 sigma, low resolution chroma); after stage 11 `film_restore` puts the noise back per channel at gain 1, capped at the film-off display level, so the per-layer curves and DIR do not amplify it or turn luminance noise into colour noise (`film_test chroma`) | canvas |
| 3 exposure | `film_expose`: barycentric Rec.2020 chromaticity (soft knee at the edges) -> exposure table T x rgb sum x 2^EV (negatives: x 2^`neg_rating_ev`, below); with a border: x gate opening (mask y) + edge print pre-exposure (mask z). T integrates a natural reflectance per chromaticity (below) | H, relative exposure (1 = gray card), RGBA16F proxy / RGBA32F export |
| 2, 4 | `Spatial.exposure` | in place on H |
| 5, 6 | `film_develop*`: logH = log10 H + reciprocity; Q = C(logH) (Dmax - C for reversal); fine blur of Q + coarse tail (200 um, weight 0.06); D = C0(logH - M^T Q) | D, dye amounts Y M C in x y z, w = coverage |
| 7, 8 | `Spatial.density` | in place on D; `sub` = RGBA8, xyz = fast share per layer (grain) |
| 8' grain mean | `film_grain_bias`: output at the 8 px block mean density and at +-sigma per layer (grain model sigma at this pixel size); the second-order shift, subtracted in `film_output` | RGBA16F, 1/8 size, output units |
| 9-11 print | `film_output`: print LUT -> + printer offsets, lights, print EV, auto timing, silver, preflash -> print curves (multigrade: two emulsions summed) -> view LUT -> white matrix, black lift, flare -> display adaptation | display-linear Rec.2020, 1 = paper white (EDR: up to the film peak) |
| 11' scan | scan LUT (scanner density above base) -> per channel log exposure from the process profile (B&W: unmixing, own gray scale) + auto balance + first-pick meter -> colour matrix of the process + skin tune in log space -> preset tone (half max / min channel, half per channel) -> saturation | same |
| 11'' slide | view LUT of the slide on the light table -> display adaptation | same |
| 12 | `develop` with `F_FILM`: curves, HSL, grading, vignette, output gamut; white = film peak | existing |

## Data conventions (data/film/README.md)

- Curve samples are dye amounts in units of the peak-normalized dye. The dye
  curve C is the samples, no solve. B&W: layer 1 carries the data; three
  slots of dye / 3. Density readings (tests, LAD) use the stock's
  densitometer; B&W uses ISO 5-3 visual (illuminant A x y-bar) in every
  channel (`common.json` "visual" when present).
- Camera log H 0 = gray card at box speed (`logh_ref = 0`).
- Print stocks: log H 0 = print exposure of the gray negative at nominal
  lights (`cal.print_zero`). The engine times prints itself (below).
- B&W lens filters (`bw_filter`: Wratten 8, 15, 21, 25, 11, 58, 47): the
  filter's transmittance (`common.json`, estimated shapes placed on Kodak's
  Tri-X filter factors) multiplies the scene and balance light of a B&W
  negative, so the gray card calibration opens up by the filter factor and
  only colours move (Tri-X No. 25: clear sky -34 L*, red +41 L* against the
  unfiltered print). Rebuilds the calibration and exposure table only.
- Push: `D' = fog + gamma * D(logH - toe_shift)`; rows with samples are used
  as they are (colour negatives: per-layer rows from
  `tools/filmdata/push_estimates.py`, the gray card neutral at the rated
  speed); beyond the last row a generic morph per stop (gamma x1.08,
  toe -0.09, fog +0.01; pull x0.88, +0.07). A push of n stops is a rated
  speed of EI x 2^n: the engine exposes the film n stops less (`u.gain`), and
  the gray card exposed at that EI reaches the normal gray density. B&W
  developer-time rows: the developer time where that happens (bisection over
  the row family). Other stocks: the gamma and fog of the rows or the morph,
  and a common shift along log H solved on the green (B&W: visual) layer.
- Reciprocity `dlog_h` is added to logH; 0 below the first row; log-t
  interpolation; last row held.
- Paper grades: push_pull rows with stops = grade, base curve = grade 2.
- Spectra (`common.json`, read by `common.blood`): CMFs, Status A / M, visual,
  all illuminants by id (D50, D55, D65, A, 3200K, 3400K, xenon, enlarger),
  filters. No analytic stand-ins. The CIE daylight basis is solved per
  wavelength from the D50 / D55 / D65 tables (CIE 015 M factors), for the
  Film balance at any colour temperature. Printing light = the print stock's
  `balance_illuminant` (enlarger).

## Borders

`Spatial.border_mask` writes an RGBA16F mask: x film present, y exposed
image area (gate), z edge print, w opaque carrier. Exposure is H x y + z x
(0.7, 2.0, 4.5) (B, G, R: orange on the positive). In the output,
perforations and air take the thinnest density of the tables (the base
stays), the carrier the densest, and the alpha is 1. Develop widens the
frame by `border_extent` around the crop (whole pixels on each side,
so the image stays on the pixel grid at 1:1; export too) and passes the crop
as the border frame (`Frame.border`). Outside the frame the coarse fields
(halation, filters) fade out over 1.5 % of the long side.

## Spectral upsampling

Each chromaticity of the exposure table gets a natural reflectance: the
Otsu et al. (2018) basis of measured reflectances (8 clusters, mean + 3
components, selected by a tree on xy; `data/film/reflectance_prior.json`).
The tree splits are logistic (width 0.04 in xy), so clusters blend and the
table has no seams. Near white (barycentric distance 0.02-0.1) the white
cluster's own shape is divided out, so grays are flat as the calibration
assumes. The prior is clamped to (0, 1) and its logit z0 carries a
Jakob-Hanika correction `S(z0 + c0 x^2 + c1 x + c2)` fitted per texel (GPU,
`coef_fit`, continuation from the prior's colour), so the colour is exact
also outside the natural gamut. The plain sigmoid (z0 = 0) put too much
energy at 380-420 and 650-700 nm for blues, purples and magentas: B&W
ColorChecker vs real spectra mean 0.11-0.19 / max 0.39-0.63
stop before, 0.03-0.05 / 0.06-0.13 after. Colour stocks: ColorChecker dE76
lower for every negative path (e.g. Portra 400 scan 10.3 -> 7.0), chroma
x0.05-0.13 lower (broader real spectra overlap more).

Skin: the Otsu set has no human skin, and its metamer of a skin colour lacks
the haemoglobin shape (low 540-580 nm, steep rise above 590 nm), so a film's
red layer (630-660 nm) saw about 0.1 log less than on real skin and slides
rendered skin yellow. A ninth cluster from the NIST human skin reflectance
set (100 subjects, mean + 3 components) takes over near skin chromaticities:
full weight within Mahalanobis distance 3 of the NIST xy cloud, none from 6,
and only as saturated as skin (barycentric distance from white 0.063 -> 0.093,
the least saturated NIST skin), so grays, beige and warm walls keep the Otsu
prior.

## Development model

DIR: `D = C0(L - M^T Q)` with C0 the pre-coupler curves (uniform field
inversion, so a gray scale reproduces the stock curve: wedge errors
<= 0.0007 D without grain). The stock matrix is scaled by `dir_gain`:

- matrices fitted to the datasheet MTF (`tools/filmdata/dirfit.py`, every
  colour stock of the current data) are used as fitted;
- matrices marked "dir: estimated" in the provenance (spektrafilm's default
  coupler parameters, older data) get 0.4: at full strength they raise the
  ColorChecker chroma by x1.45 (prints x1.5, scans x1.6 in total);
- the warp `x = L - M q(L)` must not fold: the matrix is limited so that
  `sum_k M_ki dq_k/dL <= 0.6` over the whole curve (Kodachrome 64: 0.89;
  dirfit bounds the same sum at mid gray only).

Fine blur: Gaussian of the stock radius, truncated at 2.5 sigma. Below 2 px
a fused tiled kernel (16 px tiles, radius <= 8); from 2 px the inhibitor is
built and blurred at half resolution in one tiled pass (radius <= 8 there,
else inhibitor + two separable passes) and sampled bilinearly.

## Negative rating

Negatives (colour and B&W, not slides) are exposed like a photographer
exposes them: the scene meter (median half a stop under the gray card) plus
`neg_rating_ev` = 1 stop (box speed with an incident meter plus the common
1/3-2/3 stop extra; negatives hold +3 stops and more but only 2-3 under), so
dark foliage sits on the straight line of the negative, not on its toe. The
lab is set up on the gray card as the negatives come in: `calibrate` takes
the rating (`Calibration.rating`) and puts the printer offsets, the
multigrade zero, the printing gamma, the scanner gray point, the unmixing and
the skin tune on the gray card exposed at the rating; the stock's own
inversion (frame analysis, print timing, B&W scans) reads the exposure
relative to it (`meter.w`). So mid gray prints and scans as before and every
gray ramp stays neutral. Sensitometry tests (`wedge`, `lad`) set the rating to
0. Highlights get one stop closer to the negative's shoulder (Portra holds
+5 stops; gray ramp max C* above L* 65 moves -3.4..+1.0, Gold 200 scan
4.2 -> 0.8, Pro 160NS scan 4.9 -> 5.9).

## Print path

- Calibration: the gray card (exposed at the rating) prints as a visual
  neutral at 0.745 above paper white (paper) or 0.95 above base (print film,
  LAD 1.0). UI lights 25/25/25 = this neutral timing.
- Printer's dodge and burn (`develop/film.blood` `film_dodge`, `develop.metal`
  `develop_scene`): a paper print holds about 2 stops under its gray card
  before its toe and D-max (system gamma 1.7-1.9, the published paper
  curves), a film-off render or a lab scan 4-5. A good lab printer times a
  high-range frame for the subject, holds back light from its large dark
  areas (dodge) and gives the large bright areas more (burn in the sky).
  Per frame, from the scene points, one set per medium (`DodgeSet` in `film_lab.blood`: range
  / strength cap / soft cap / flat): colour paper 0.8 / 0.9 / 4 / 0.4, B&W
  paper 0.5 / 0.97 / 6 / 0, print film 1.6 / 0.9 / 4 / 0.15, negative
  scan 4.5 / 0.9 / 4 / 0, slide (the slide scan) 2 / 0.6 / 3 / 0.8. The
  dodge strength maps the 1 % point to the range under the median, the lift
  starts 0.3 stop under the median (soft start over half a stop); the burn
  (paper only) maps the 99 % point to 2.5 stops over the median, starting
  1 stop over it, soft cap 1 stop. Strengths stay under 1, so a darker large
  area never prints lighter than a less dark one. Both scale with
  `auto_balance` x `dodge` (Dodge & Burn, 0-200 %, default 100 %) x (1 - the
  low-key weight, see Frame analysis 6): Auto Balance 0 or Dodge & Burn 0
  is a straight print (slides: the light table). The local base is the
  local tone's edge-aware model at the local mean log luminance (8 x 8
  proxy blocks, `pyramid[3]`), not at the pixel; the base stays at most
  0.25 stop under and 1 stop over the pixel's own base, so the mask does
  not cross an edge (a margin of 0.5-1 stop lit the sea along the Big Sur
  tree line). Flat: on top of its lift a dodged area prints at the paper's
  full gamma, 2.3x the local contrast of film off (colour paper, Big Sur;
  1.5x after the edge clamp), a crisp, HDR-like texture. Each pixel's
  deviation from the local base (soft limit 2 stops) gets flat x the mask's
  slope there, so the area keeps about the scene's own contrast (colour
  paper fine / mid x1.12 / 1.00 of film off in the fit view). B&W paper
  keeps the paper's slope but dodges deeper (its dodged shadows sat on the
  RC paper's toe). Slides: a slide is seen today as
  a scan, and slide scanners open the deep shadows of high-range slides
  with a local shadow lift (Nikon Coolscan Digital DEE); the default is
  that scan. The frame analysis reads the scene without the mask, so the
  printer timing and the first-pick meter do not change; the median does
  not move.
- Grade selection (B&W paper, `film_auto_grade`, part of auto balance): a
  darkroom printer times for the highlights and picks the grade for the
  shadows. Here the first-pick meter holds the median and the burn the sky,
  so the grade follows the shadow depth: a frame whose 1 % point lies more
  than 3.5 stops under its median (counted to at most 6) gets one grade
  softer per 1.5 stops, at most 1 grade, never harder; a frame whose 1 %
  point is clipped black (the meter floor, a low-key portrait) keeps the
  grade: no shadow detail to hold. It acts as the Grade
  control does (the print curves, the print system gray scale, the keys).
  Big Sur (4.75 stops): grade 2 -> 1.2; the ProRAW dusk (5.7): 1; Autumn
  Dock, Spring Tree, Manhattan, Niagara (3.0-3.5): 2. A grade from the full
  1-99 % range made Spring Tree and Autumn Dock flat (their range is the
  sky, which the burn holds).
- Auto timing (`auto_balance`, default 1), like the LATD analyzer of an
  optical printer: colour from the frame analysis (below, the colour part of
  `stats[0]`), density from `print_timing` (`stats[5].x`): the mean
  transmittance of the negative per channel -> integrated density -> log
  exposure through the negative's own inversion; an average frame
  (log-uniform 3-90 % reflectance) integrates to -0.15, the correction is
  0.65 of the difference (soft 0.05 dead zone, max +-0.6 log). A mostly thin
  (dark) frame prints lighter, a mostly dense one darker; highlights are not
  protected (that is the scanner's density term, `stats[1].w`, scan path
  only). Times the negative's printing gamma at the gray card
  (`cal.print_gamma`) it becomes printer-light offsets. 0 = fixed timing.
- Neutralize (`neutralize_amount` 0-1, `neutralize_mode`, default 0; the old
  `neutralize` switch = 1 over the whole scale): per print layer, the neutral
  curve makes a gray scale on the negative print as a visual neutral of its
  uncorrected visual density at every density (crossover removed); the
  strength blends the stock curve toward it. Highlights (default mode)
  weights the blend from 0 at the gray card's dye amount to 1 at paper white
  (smoothstep), so whites go neutral and the shadows keep the stock's
  crossover. Exact at nominal lights; lights still act per channel. A new
  stock starts without it (`film_panel.blood`).
- Multigrade (`multigrade.blood`): the print curve of a grade interpolates
  the paper's grade rows (log H per density level, both neighbours aligned
  at the gray card aim; rows lightly smoothed, sigma 0.05 log H), so every
  datasheet grade prints with its own ISO R and half grades blend their
  neighbours. The gray card keeps its aim at every grade. The two-emulsion
  model (high contrast H and low contrast W, 3 normal-CDF terms each; a grade
  is a filtration, `D_g = H(L + a_g) + W(L + b_g)`, fitted by
  Levenberg-Marquardt) stays as the filtration model for tests; it cannot go
  harder than R ~70-80, which made grade 5 = grade 4 when it drew the curve.
  Fits run in the background init (~30 ms for both papers). Papers without
  grade rows use the old contrast stretch.
- Toning of B&W prints (`toning` selenium / sepia / gold, `toning_amount`):
  the paper's silver is split per pixel into plain and toned silver by
  density (selenium shadows first, +12 % density at Dmax; sepia all tones,
  -5 %; gold all tones, highlights a little more, +3 %), and the view LUT
  sees the toned silver in its own dye slot with an estimated spectral tilt
  of the silver shape at the same visual density (prepare.blood toned_dyes).
  Tri-X on RC grade 2: selenium shadows a* +8 b* +3, black L* 12.5 -> 9.4;
  sepia mid a* +5 b* +19; gold mid b* -7. Estimates, not measured prints.
- Paper viewing flare 0.35 % (glossy print in a lit room; the display and its room add their own flare, so 1 % made print blacks milky: Portra on Endura floor L* 12.2 -> 7.1, Tri-X on RC grade 2 16.1 -> 12.5), print film 0.2 %.

## Scan path (lab scanner)

Colour negatives (C-41, ECN-2) go through the lab scanner's own profile,
not the stock's curves: a Frontier or Noritsu does not know the film, it
sets a gray point per channel (the film-type setting) and inverts every film
of a process the same way, so the stock's contrast, toe, shoulder,
crossover and colour rendering stay in the scan.

1. Scanner densities above base (LUT), preset offsets.
2. Inversion with the process profile (`SCAN_PROFILES`, prepare.blood):
   `L = (d - d_gray) / gamma` per channel, `d_gray` the stock's gray card
   density, gamma the mean gray-card slope of the process's stocks (C-41
   0.636 / 0.597 / 0.641 B / G / R, ECN-2 0.543 / 0.589 / 0.508). CineStill
   800T takes the ECN-2 profile (`scan_process` in its stock file: Vision3
   emulsion). B&W negatives keep the gray-balanced inversion through their
   own curve (scan table row 0 after the unmixing `scan_u`).
3. Auto balance: + `auto_balance` x frame correction (log exposure, below),
   converted to profile units (stock scanner gamma / profile gamma per
   channel, `scan_rel`); + the first-pick meter offset (below); preset
   shadow tint (Frontier: cyan-blue below the gray card).
4. Colour matrix in log space (rows sum to 1): one per process, fitted by
   `negative_analysis scanfit` (least squares, then Gauss-Newton on the
   CIELAB error) over the 61 calibration colours and three skin colours
   (weight 3) of all stocks of the process, developed with their DIR (a
   real profile is made on real film). Then the film-type skin tune
   (`scan_skin_tune`): a hue rotation of the matrix output around the gray
   axis that takes 70 % of the stock's light / medium skin hue error out
   (at the skin's own level, with the stock's DIR); the rest stays as stock
   character.
5. Frame white point (with `auto_balance`, like a Frontier / Noritsu
   operator): the frame analysis maps the frame's 99 % point to L* 96
   through the preset's own tone. It scales the log exposure above the gray
   card by 1..2.2 (never a compression), one gain from the luminance so the
   chroma stays (`stats[4]`, y = 1). The points come from the stock's own
   gray scale, so the same scene gets the same stretch on every stock and a
   contrastier stock stays contrastier. The black stays at the film base, as
   an operator sets it: the old 1 % point -> L* 5 stretch (1..1.5 below the
   gray card) pulled the shadows of soft frames to black (Oahu scan p1 6.0,
   film off 19.9; now 14.4).
6. Tone: the preset's print-like curve, half on the largest and smallest
   channel (hue preserving) and half per channel (`scan_channel_tone`, a
   lab scanner's RGB curves), then saturation. B&W keeps the negative's
   average toe and shoulder (row 1) before the preset curve.
7. B&W negatives: white point from the frame, as a lab scanner sets it: the
   frame analysis highlight point (97 %) goes to 0.94 (gain 1-1.5, times the
   auto balance; soft shoulder above 0.9). XP2 / Delta 3200 scans, whose long
   shoulders never reached white, now do (ramp with auto: white L* 91.7 ->
   98.7; photos p99 68-91 -> 77-98).

Presets (over the shared profile, whose matrix takes out the average
interimage saturation): Neutral (contrast 1.22, saturation 1.15), Frontier
(1.30, black 0.001, saturation 1.15, cool offsets B +0.010 G +0.004 R
-0.006, cyan-blue shadows 0.04 log), Noritsu (1.28, black 0.0006, saturation
1.2, warm offsets B -0.006 G -0.003 R +0.006), Flextight (1.12, 1.1, white
1.06). The black point is a soft toe, `y^2 (1 + b) / (y + b)` (about y - b
above b, quadratic into 0 below), not a clipping offset. The preset contrast
is the log slope of the curve input and fades to 1 (linear light, as the
film-off tone) from 1 to 4 stops under the gray card (`scan_toe_log`): the
mid tones keep the preset contrast, the deep shadows stay open (-5 EV,
Portra true wedge: Neutral L* 3.6 -> 5.0, Frontier 1.0 -> 3.6, film off 4.1).

## Frame analysis (scanner auto balance and printer auto timing)

Input: the coarse scene as the camera exposed it (`develop/film.blood`
`analysis_params`): no user Exposure, tone, Whites / Blacks, local contrast,
and with the As Shot balance no WB edit. The analysis inverts every negative
through its own gray scale (also on the scan path, where the image uses the
process profile). It has its own texture and cache key
(`Coarse.stats_key`), so these edits act on top of the lab correction and do
not rebuild the analysis; it is the scene texture itself while the edits are
at 0.

`film_scan_stats`, one threadgroup on the coarse field, about 16k pixels on a regular grid:
per pixel the coarse negative is developed with the DIR model (as a uniform
area), the retained silver of a negative bleach bypass is added to its scanner
density, and it is inverted to layer log exposure. Luminance l = 0.2 B + 0.5 G + 0.3 R,
chroma split along the illuminant axis (amber - blue, `cal.scan_axis`, from
3200 K -> 8000 K on this film) and across it (green - magenta).

1. Histogram: shadow (5 %), median, highlight (97 %) points.
2. Weights: mid tones x reliability of the channels (local gamma over peak
   gamma; the toe loses colour).
3. Colour: mean chroma of pixels near the axis, then near that mean, once for
   mid tones and once for near-white tones; where they disagree the smaller
   common cast is used (a yellow wall does not tint the white shirt). Cast
   along the axis corrected 90 % (max 0.8 log), across it 60 % (max 0.15); few
   near-axis pixels fade it (subject failure guard). Raw sources with the As
   Shot balance (`Frame.camera_wb`: raws, and JPEG / HEIC files with a camera
   make in EXIF): the camera has measured the light, so the axis cast and
   the green-magenta cast are limited to 0.04 log and pixels far out on the
   axis (weight `exp(-a^2 / (2 0.1^2))`: blue sky, sea, sand) do not vote.
   The Film balance and files without camera EXIF keep the full correction.
4. Density (scan path): half median toward -0.2, half highlight point toward +0.65;
   80 % of that error near normal, smoothly limited to +-0.6 log
   (`-0.6 tanh(0.8 e / 0.6)`, no dead zone).
5. Printer density (print path, `print_timing`): integrated transmittance of
   the negative without retained silver, see Print path. The silver of a
   bleach bypass on the negative is processing density: the printer takes
   its shift of the median log exposure out in full (a second histogram
   without the silver, up to 1.5 log), so a bypass frame prints 3-5 L*
   lighter than normal with its higher contrast (was 2 stops light).
   `stats[5]` = (correction, integrated log exposure, the same without
   silver, silver); `print_exposure` uses `stats[0].xyz - stats[1].w +
   stats[5].x`.
6. First-pick meter (raws): develop passes the film-off render's median
   luminance (`Source.film_meter`: scene median at the default look's
   exposure through the raw display tone, no local tone) as
   `Frame.meter_y`. The analysis finds one camera log H offset that puts the
   median gray there, solved for film exposure 0 so the film exposure keeps
   its lab-corrected effect. Scan path: solved through the scan tone for
   auto 0 (`stats[3].w`) and auto 1 (`stats[5].z`), blended in the output.
   Print path: `stats[3].w` holds the printer correction at film exposure 0
   and the output pass inverts the print system's gray scale
   (`print_gray_scale`, 13 points at nominal lights, built with the print
   curves; flare and display adaptation taken out per frame), because auto
   balance, flare and the display mode are not in the analysis key. The
   user's Exposure acts on top (monotonic). First pick on the six DNGs:
   within -4.1..+2.0 L* of film off (was -24.7..+33.6).
   Rendered JPEG / HEIC files (peak 1) get the meter too: film off shows
   the file, so the target is the file's own median (the film input's toe
   reopening undone). Low-key frames (`film_meter`): a film-off median
   under L* 12 lies in a black ground, under the black of every print,
   where a median meter has no hold; from L* 12 to L* 6 the metered point
   moves to the highlight point (the frame analysis' 97 % point against the
   film-off 99 % point; `Frame.meter_key`, uniform `meter_key`), the lit
   subject, and the dodge and burn fade out. Night portrait IMG_5690 on
   paper: face L* 53 (burned) / 74 (no burn) -> 39-41, film off 36.

Synthetic checks: a 3200 K cast on daylight film goes from C* 45 to 7, a 70 %
grass frame keeps its gray neutral, +-1.5 stop frames come back to L* 39-50.

## Display adaptation and EDR

`display` (Viewing / Absolute) for transmitted media (print film projected,
slides on a light table). Viewing has two parts: an exposure gain that puts
the medium's gray card at a fixed level (projection L* 47.6, Y 0.165; slides
L* 54, Y 0.22, the slide films' own colorimetric gray), and a surround
exponent on luminance that is the same for every stock (projection 0.8,
Bartleson-Breneman dark -> dim; light table 1, the bright table is the
surround). So a denser stock is a darker exposure, not a softer image: the
mid-tone log slope of every slide is the same as in Absolute (ratio 1.000).
Above one stop over the gray card the highlights move smoothly to the medium's
white at display white. On EDR displays (`Frame.hdr_headroom`, from
`develop.View.hdr_headroom`) the white goes to the clear film's peak instead:
slides up to 3x, projection up to 2x, never above the headroom. SDR and
reflection prints are unchanged; `output_white` tells develop the peak so its
output clip follows.

## Calibration (CPU, float64)

- k per layer: 18 % gray under the balance light -> relative exposure 1.
- Printer offsets: neutral visual aim as above.
- Slides: the gray scale of the data curves is balanced to a visual neutral
  on the light table at every density (`neutral_slide`; Provia +2 stops C*
  5.3 cyan-blue -> 0.0, all slide ramps max C* <= 0.8). As_Shot then adds
  per-layer exposure offsets (camera CC filtration through the DIR model) so
  the gray card is a visual neutral under the scene light.
- Scanner: unmixing, inversion tables (B&W and the frame analysis), illuminant axis; colour negatives on the scan path: the process profile and the skin tune.
- Negatives on a print: printing gamma at the gray card (auto timing).
- Negatives: all lab quantities on the gray card exposed at the rating
  (Negative rating).

## Tables and cache keys

| Table | Size | Format (view / export) | Key |
|---|---|---|---|
| coefficients | 128^2 | RGBA32F | spectral tables version |
| exposure T | 128^2 | RGBA32F | stocks, balance (+ scene kelvin in Film mode) |
| neg curves C, C0, shares | 4096 x 5 | RGBA16F / RGBA32F | stocks, push, contrast, interlayer |
| print curves | 4096 x 1 | same | + viewing light, print contrast, grade, neutralize |
| print LUT | 65^3 | same | negative + print stock |
| view LUT | 65^3 | same | stocks, viewing light |
| scan LUT | 65^3 | same | stocks (scan and print paths) |
| scan tables | 4096 x 3 | same | stocks, viewing light |
| reference weights | 4 x 81 bands | buffer | as the spectra |

Rows 2..4 of the negative curves hold per layer (B, G, R) the fast / mid /
slow shares; the develop pass writes the fast share of each layer (the grain
pass derives mid and slow from its own table).

Coarse field (stock switch, scene edits): exposure at the analysis size
(1024 px), the spatial coarse field (halation on a grid where the ring radius
is 4 cells, area resampled), the DIR tail source and its 200 um blur (at half
resolution from 4 px), the frame analysis. 3.3-3.7 ms GPU. The exposure and
the spatial field have their own key (`Coarse.exposure_key`, no DIR, curves or
reciprocity), so DIR and contrast drags rebuild only the tail and the
analysis; the spatial field is looked up by that key on every render.

Stage cache (interactive renders, `film.encode`): h (stages 3-4), the
developed density (5-6, `Work.d0`) and d (7-8) are kept with keys of their
inputs; a control re-runs the stages from the first one it reaches.
`negative_params` lists the fields that act only on print, scan and view;
other fields act on every stage. Develop skips the scene pass when its
uniforms and canvas are the same (`Work.scene_key`). Export and the
reference path run every stage. The tables of the last 4 stocks are kept
(`CachedLuts`, interactive only). Costs: `docs/perf/film.md`.

Not in any key (free per frame): printer lights, print exposure, bleach
bypass, preflash, paper white, paper black, flare, display, film exposure,
scanner preset and auto balance, reciprocity time. Exception: when the
printer's dodge or burn acts, it is part of the scene (develop's scene keys
hash it), so the path (print / scan / slide), auto balance and Dodge & Burn rebuild the
scene pass and the coarse scene, and the frame analysis gets its own coarse
scene without the mask. On B&W paper auto balance also sets the grade
(print curves).

Coarse field key: the coarse scene (no Texture) and only the film parameters
that change it (grain, acutance, sharpness, print-side and display controls
excluded). A bleach bypass on the negative is only in the frame analysis
key (the analysis sees its retained silver). Grain drags rebuild nothing.

## Init

`film.load_worker` has its own thread. It parses the stocks (first, ~25 ms;
`film.read` waits for it), loads the pipelines, the
common.json tables, the calibration colours and the multigrade fits, and runs
the coefficient fit (~27 ms GPU). `is_ready` / `wait_ready`; `film_active`
waits, so a film render right after launch blocks until init (about 110 ms in
release). After that the same thread fits the spatial MTF model of every
stock (2-7 ms each, ~100 ms), so a stock switch does not pay for it; the fit
cache has a lock, the fits run outside it.

## Reference kernels

`film_expose_ref` / `film_output_ref` read compact per-band tables
(`Ref_Tables`: dye x log2(10), weights with Dmin and normalization folded in,
band ranges where the weights matter) and use exp2: print / view 25 -> 8 ms at
2560x1600. LUT path vs reference on a 100 MP export: mean 0.01, max 2.2 8-bit
codes.

## Merge notes

- Stocks outside `data/film/stocks` (tests) register with `film.add_stock`;
  lookups go through `System.find_stock`.
