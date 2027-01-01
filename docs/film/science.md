# Film emulation for Ghest: science, data, open implementations, engine design

Status: research document, October 2026.
Scope: the physics and chemistry of the film chain, the data we can use, the best open implementations,
and a recommended GPU engine for Ghest (Metal, linear Rec.2020, RGBA16Float, 100 MP with proxies).

Tags used in this document:

- **[F]** fact. A citation follows (reference numbers point to section 9).
- **[I]** inference or derivation by the author of this document. Check it before you depend on it.
- **[V]** value that we did not verify against a primary source. Verify it before you ship it.

All numbers read from datasheet plots are approximate ("≈"). Digitize the plots before you use the values in code.

---

## 0. Summary

1. The look of film comes from a chain of separate physical stages: spectral exposure of three layers,
   development into dye densities with coupler chemistry, spatial effects in the emulsion (scatter,
   halation, adjacency, grain), and a second stage (print or scan) that reads the negative with its own
   spectral sensitivities and curves. Most of the "film colour" comes from the second stage and from the
   interaction of the dye spectra with the print sensitivities [F: 48, 49].
2. The best open reference is **spektrafilm** (formerly *agx-emulsion*) by Andrea Volpato [F: 48]. It is a
   full spectral model in Python (GPLv3 code, CC BY-SA 4.0 profile data). **vkdt filmsim** by hanatos is a
   real-time Vulkan port of the same model [F: 49]. Both show that per-pixel spectral evaluation is
   practical on a GPU.
3. Recommendation for Ghest: a **hybrid engine**. Do the spectral work once per stock selection (bake small
   LUTs on the GPU in < 5 ms). Do all spatial effects per pixel, per layer, in physical units (µm on the
   film), in exposure or density space. This is exact for all per-pixel stages and keeps the spatial physics.
   Cost: about 3–6 ms per frame at 2560×1600 and about 0.15–0.3 s for a 100 MP export (section 5.7) [I].
4. Grain must be defined in film coordinates (µm), with a granularity taken from datasheets (RMS at 48 µm
   aperture, Selwyn scaling), band-limited to the pixel footprint. Then it is deterministic per photo and
   statistically identical at all zoom levels and at export [I, based on F: 40, 41, 61, 62].
5. Halation has a clear geometric cause: total internal reflection at the back of the base. It gives a halo
   with radius ≈ 2·t·tan(θc) ≈ 0.18–0.29 mm for common bases, mostly in the red layer [I from F: 59, 1, 21].

---

## 1. The photochemical imaging chain

### 1.1 Scene to film plane

- The scene gives spectral radiance L(λ). The lens transmits T_lens(λ) (glass and coatings absorb in the UV
  below ≈ 400 nm) [I]. Spektrafilm models optional UV and IR cut filters (erf edges at 410 nm and 675 nm by
  default, off) [F: 48, `CameraParams`].
- Lens effects before the film: vignetting (cos⁴ falloff plus mechanical), veiling glare (a low, wide
  flare that lifts shadows), diffusion filters (Pro-Mist and similar). Spektrafilm has a detailed diffusion
  filter model with "core / halo / bloom" groups of exponential PSFs per filter family (Glimmerglass, Black
  Pro-Mist, Pro-Mist, CineBloom) [F: 48, `model/diffusion.py`].
- Exposure H (lux·s) is irradiance × time. Each layer integrates the spectrum with its own sensitivity:

```
H_i = t · ∫ E(λ) · S_i(λ) dλ        i ∈ {blue/yellow-forming, green/magenta-forming, red/cyan-forming}
```

  Datasheets give log10 S_i(λ) as "log sensitivity", the reciprocal of the exposure (erg/cm²) that gives a
  stated density (often 0.2 above Dmin for negatives, 1.0 for prints and slides) [F: 1, 14, 15, 21].

### 1.2 Layer structure

| Material | Order from the exposed side | Source |
|---|---|---|
| Colour negative (Portra, Vision3) | protective coat, blue-sensitive (yellow dye), yellow filter, green-sensitive (magenta dye), red-sensitive (cyan dye), antihalation, base | [F: 1, 14; general structure: 63] |
| Reversal (Velvia 50) | protective, blue (yellow coupler), yellow filter layer, green (magenta), red (cyan), interlayers, antihalation layer (colourless after processing), base, backing (not in 135) | [F: 21, section 16] |
| Print film 2383 | protective SOC, **green**-sensitive (magenta), interlayer, red-sensitive (cyan), interlayer, **blue**-sensitive (yellow), antihalation dye layer (solid particle dyes), subbing, 120 µm ESTAR base | [F: 15] |

Consequences [I]:

- In camera films the red-sensitive layer is next to the base. Light that reflects at the back of the base
  re-enters the red layer first. This is the main reason halation is red-orange [F: 59; I].
- Each colour record is often split into 2–3 sub-layers (fast, mid, slow) of different grain size to extend
  latitude. Fast layers have larger grains and more noise [F: 49 readme; I].

### 1.3 Spectral sensitivity (typical shapes)

Read from datasheet plots [F: 1, 14, 15, 21; values ≈]:

| Stock | Blue layer | Green layer | Red layer |
|---|---|---|---|
| Portra 400 | ≈ 400–500 nm, flat top | ≈ 500–600 nm, peak ≈ 550 | ≈ 590–690 nm, peak ≈ 650–660, cutoff ≈ 690 |
| Vision3 500T | ≈ 400–500 nm | ≈ 500–600 nm, peak ≈ 550 | ≈ 590–680 nm |
| Velvia 50 | ≈ 400–480 nm | ≈ 520–590 nm | ≈ 600–680 nm, narrow, peak ≈ 650 |
| 2383 print | ≈ 380–480 nm, peak ≈ 450–470 | sharp, peak ≈ 545–550 | far red, peak ≈ 690–700 |

Design intent [I]: print sensitivities sit near the absorption peaks of the negative dyes (for example the
cyan dye of 5219 peaks ≈ 690 nm [F: 14]) and away from their crossovers. This lowers crosstalk and is a key
source of the saturation of the negative–print system.

### 1.4 Latent image and reciprocity

- The latent image is a few silver atoms per developable grain. The developability probability rises with
  absorbed photons. This gives the S-shaped characteristic curve. The Boolean/Poisson grain models in
  section 1.12 build on this [F: 41, 42].
- **Reciprocity law failure** (Schwarzschild): for long (and very short) exposures, the effective exposure
  is lower than I·t. A common model is H_eff = I · t^p with p < 1 at long times [F: 63 James]. Datasheet data:
  - Portra 400: no correction from 1/10 000 s to 1 s [F: 1].
  - Vision3 500T: no correction from 1/1000 s to 1 s [F: 14].
  - Ektachrome E100: no correction from 1/10 000 s to 10 s; at 120 s add CC10R [F: 5].
  - Velvia 50: none from 1/4000 s to 1 s; 4 s: +1/3 stop, 5M; 8 s: +1/2 stop, 7.5M; 16 s: +2/3 stop, 10M;
    32 s: +1 stop, 12.5M; 64 s: not recommended [F: 21].
  - Provia 100F: no compensation up to about 2 minutes [F: 65].
  - Derivation [I]: Velvia 50 needs +1 stop (0.30 logH) at 32 s, that is over 1.5 decades of time, so the
    effective slope is ≈ 0.2 and p ≈ 0.8. The magenta CC filters mean the green layer loses more speed than
    the others. Model this as a per-layer log-exposure loss table ΔlogH_i(t), fitted to these tables.

### 1.5 Development and the characteristic (H&D) curve

- Development converts exposed grains to silver. In chromogenic films the oxidized developer reacts with a
  coupler in the same layer and forms dye. Bleach and fix then remove the silver [F: 63; 34].
- The characteristic curve D_i(logH) is measured with a standard densitometer: **Status M** for negatives
  (made for the orange mask) and **Status A** for prints and slides [F: 39]. Printing density for motion
  picture is standardized as **APD** (Academy Printing Density, SMPTE ST 2065-2) [F: 35, 36].
- Typical slopes (gamma) read from plots [I, ≈]:

| Material | Gamma (slope of straight part) | Dmin / Dmax | Source plot |
|---|---|---|---|
| Portra 400 (Status M) | ≈ 0.55–0.65 | B ≈ 0.85, G ≈ 0.65, R ≈ 0.25 at Dmin | [1] |
| Vision3 500T (Status M) | ≈ 0.5–0.6 | B ≈ 0.85, G ≈ 0.6, R ≈ 0.2 | [14] |
| Kodak 2383 print film (Status A) | ≈ 2.6–3.0 | Dmax ≈ 4.0 | [15] |
| Velvia 50 (Status A) | ≈ 1.5–1.8 | Dmax ≈ 3.3 (R) to 3.8 (B), Dmin ≈ 0.1 | [21] |

- Exposure anchors from datasheets [F]:
  - Portra 400: a gray card that gets the same light as the subject reads 0.77–0.87 Status M red density;
    the lightest patch of a Kodak paper gray scale reads 1.13–1.23 [F: 1].
  - Portra 800: gray card 0.75–0.95 (EI 800), 0.85–1.05 (push 1, EI 1600), 0.95–1.15 (push 2, EI 3200)
    [F: 3].
  - "Log H Ref" values on the plots: Portra 160 −1.051, Portra 400 −1.44, Portra 800 −1.74, Ektar 100 −0.84
    [F: 2, 1, 3, 4]. [I]: these are probably the log exposure of a normal gray-card exposure at box speed.
    Verify before use.
  - LAD (Laboratory Aim Density) for cine negative: Status M 0.80 R, 1.20 G, 1.60 B. It prints to a neutral
    1.0 visual density on Vision print film; the print aim is Status A 1.09 R, 1.06 G, 1.03 B [F: 30, 31, 14].
- Use these anchors to place the scene: scene-linear 0.18 at "Exposure 0" must give the datasheet gray-card
  density on the negative [I].

### 1.6 Dye formation and spectral dye density

- Each layer forms one dye. Real dyes have **unwanted absorptions**: magenta absorbs some blue (secondary
  band ≈ 420–450 nm), cyan absorbs some green and blue, yellow is the cleanest [F: 14 plot; 63 Hunt].
- The spectral density of the developed film is (Beer–Lambert, densities add):

```
D(λ) = c·ε_C(λ) + m·ε_M(λ) + y·ε_Y(λ) + D_base(λ)        T(λ) = 10^(−D(λ))
```

  where c, m, y are dye amounts (scaled so that the "midscale neutral" curve is reproduced) [F: 48, 49].
- Data availability [F]: Kodak cine datasheets publish **isolated, peak-normalized** C, M, Y dye curves plus
  midscale neutral and Dmin [F: 14, 15]. Kodak still-film sheets (Portra, Ektar) publish only midscale
  neutral and Dmin [F: 1]. Spektrafilm notes that its CMY diffuse densities for such stocks are "generic
  because they are usually not published" and it "unmixes" them [F: 48 README].

### 1.7 Orange mask (coloured couplers)

- In colour negatives the magenta-forming coupler is yellow coloured and the cyan-forming coupler is
  orange/red coloured. Where dye forms, the coloured coupler is used up. The mask is therefore a positive
  image of the unwanted absorptions. The sum "dye unwanted absorption + remaining mask" is nearly constant,
  so it acts like a uniform offset (the orange base) that the printer filters remove [F: 63 Hunt ch. 15; 48].
- Portra 400 Dmin spectral density: ≈ 0.8 at 450 nm, ≈ 0.75 at 500–530 nm, falls to ≈ 0.2 above 620 nm
  [F: 1 plot, ≈].
- Spektrafilm models masking couplers as a **negative absorption contribution** inside the isolated dye
  spectra [F: 48 README]. This is an elegant way to keep the model linear in dye amounts.

### 1.8 DIR couplers and interlayer interimage effects

- DIR (development-inhibitor-releasing) couplers release an inhibitor where dye forms. The inhibitor
  diffuses. In the same layer it lowers gamma and gives edge effects (sharper edges). In other layers it
  suppresses development; this increases colour saturation ("interimage effect") [F: 60; 63 Hunt ch. 15].
- Interimage strength depends on coupling speed, inhibitor diffusibility and layer speeds; film patents give
  target interimage percentages per colour region [F: 60].
- Kodak lists "proprietary DIR couplers" with the benefit "optimized sharpness, distinct edges" for Portra
  400 [F: 1].
- The interimage effect is why datasheet neutral curves alone do not give a convincing film look. Spektrafilm
  states: "datasheet curves are really not enough ... couplers ... are very important for achieving the
  desired saturation" [F: 48 README].

### 1.9 Development adjacency (edge effects, acutance)

- Local developer exhaustion and by-product diffusion give the Eberhard effect (small dense areas get denser),
  border and fringe effects, and Mackie lines at strong edges [F: 63 James].
- Evidence in datasheet MTF curves: response rises above 100 % at low frequencies, ≈ 105–115 % near
  5–20 cycles/mm (Portra 400, Velvia 50) [F: 1, 21 plots, ≈]. An MTF above 100 % is only possible with a
  chemical (non-optical) edge effect [I].
- Filmulator simulates this directly (section 4.6).

### 1.10 Light scatter in the emulsion (irradiation) and MTF

- Silver halide crystals scatter light. The point spread function inside the emulsion has a narrow core and
  an exponential tail [F: 48 `HalationParams` comments; 63]. The line spread function of an emulsion is close
  to an exponential, which gives an MTF of the form 1/(1 + (f/f_c)²) [F: 63 James, classic result].
- Datasheet MTF (≈, read from plots): Portra 400 holds ≈ 100 % to 10–20 c/mm, red falls faster than green and
  blue [F: 1]. Vision3 500T: red is the sharpest, blue the softest [F: 14]. Velvia 50: ≈ 115 % peak near 10
  c/mm, ≈ 35 % at 70 c/mm [F: 21]. 2383: flat to ≈ 20 c/mm, then at 100 c/mm ≈ 65 % G, ≈ 50 % R,
  ≈ 35 % B [F: 15, ≈].
- Velvia 50 resolving power: 80 lines/mm at 1.6:1 contrast, 160 lines/mm at 1000:1 [F: 21].
- Spektrafilm default in-emulsion scatter: Gaussian core σ = 2.2 / 2.0 / 1.6 µm (R/G/B), exponential tail
  λ = 9.3 / 9.7 / 9.1 µm, tail weight 0.78 / 0.65 / 0.67 [F: 48 `HalationParams`].

### 1.11 Halation

Mechanism [F: 59, 15]: light passes through the emulsion into the base. At the back surface of the base
(base–air) it reflects, strongly by total internal reflection (TIR) for angles above the critical angle,
and re-exposes the emulsion around the source. Antihalation layers absorb this light: rem-jet (carbon
backing on cine film), a dyed gray base, or an antihalation undercoat (AHU) between emulsion and base. Kodak
2383 uses a solid-particle dye AH layer under the emulsion against "colored fringes in titles" and
"automobile headlights" [F: 15]. The March 2026 Vision3 500T sheet says an **antihalation undercoat now
replaces the rem-jet** [F: 14]. CineStill 800T is Vision3 500T with the rem-jet removed, so it shows strong
red halos [F: 64; secondary source].

Geometric derivation [I] (point source, Lambertian scatter from the emulsion into the base, base thickness t,
refractive index n, critical angle θc = asin(1/n)):

```
r(θ)  = 2 · t · tan θ                       radius where the reflected ray re-enters the emulsion
E(r) ∝ R(θ) · T_AH(θ) · cos⁴θ / (4 t²)      irradiance per unit area, θ = atan(r / 2t)
R(θ) ≈ 0.04 (Fresnel) for θ < θc,  ≈ 1 (TIR) for θ ≥ θc
T_AH(θ) = 10^(−2 · D_AH / cos θ)            if the AH layer sits between emulsion and base (2 passes)
```

So the kernel is a **ring with a sharp inner edge at r_c = 2·t·tan θc** and a (1 + (r/2t)²)^−2 falloff,
plus weak higher-order rings (more bounces). Values:

| Base | t (µm) | n [V] | θc | r_c |
|---|---|---|---|---|
| Portra 135 acetate | 130 [F: 1] | 1.48 | 42.5° | ≈ 238 µm |
| Portra 120 acetate | 110 [F: 1] | 1.48 | 42.5° | ≈ 202 µm |
| Velvia 120 triacetate | 98 [F: 21] | 1.48 | 42.5° | ≈ 180 µm |
| 2383 ESTAR (PET) | 120 [F: 15] | 1.65 | 37.3° | ≈ 183 µm |
| Sheet film ESTAR | 190 [F: 1] | 1.65 | 37.3° | ≈ 290 µm |

On a 36 mm wide 135 frame, r_c ≈ 238 µm is 0.66 % of the width: ≈ 40 px at 6000 px, ≈ 77 px at 11 608 px
(100 MP), ≈ 17 px on a 2560 px proxy [I].

Strength [I]: an AH layer with density 1 attenuates a 45° ray by 10^(−2·1/cos 45°) ≈ 0.0015. Halation is
then visible only around sources ≈ 9–10 stops above mid gray (2^9.4 · 0.0015 ≈ 1 × mid-gray exposure). This
explains why halation appears around lamps and the sun but not around normal highlights. It also means the
model **needs unclipped scene-linear highlights** (raw or HDR input, highlight reconstruction).

Colour [I]: the red layer is next to the base; blue light is absorbed by the yellow filter and upper layers
before it reaches the base. So halation is mostly red, some green (amber), almost no blue. Spektrafilm
default strength per channel R/G/B = 0.05 / 0.015 / 0.0 [F: 48].

Spektrafilm's model [F: 48]: E2 = E1 + a · Σ_k w_k G(σ_h √k) E1, with σ_h = 65 µm, 3 bounces, decay 0.5,
energy renormalized by 1/(1 + a). This is a centred blob (sum of Gaussians cannot make a ring).

### 1.12 Grain

Physics [F: 40, 41, 42, 63]:

- Developed silver grains (B&W) or dye clouds around developed grains (colour) form a random pattern.
  Grains are 0.2–2 µm in diameter in consumer films (area 0.03–3.2 µm²) [F: 49 readme].
- **RMS granularity**: the standard deviation σ_D of density measured with a 48 µm circular aperture at a
  mean density of 1.0 (often quoted × 1000) [F: 40, 14, 5, 21].
- **Selwyn's law**: σ_D · √A is nearly constant for apertures much larger than the grains. So
  σ_D(A) = σ_48 · √(A_48 / A), with A_48 = π · 24² = 1809.6 µm² [F: 40]. It fails for apertures near the
  grain size [F: 40].
- **Nutting** relation for random opaque grains of projected area a, n grains per area: D = 0.4343 · n · a
  (Poisson coverage). Then σ_D² ≈ 0.4343 · a · D / A [I: standard derivation, see 63 James and Dainty & Shaw].
  So granularity grows like √D for silver images. Colour films have flatter or non-monotonic σ(D) because of
  fast/slow sub-layers (see the 5219 granularity curves) [F: 14].
- **Wiener (noise power) spectrum**: film grain is roughly white at low spatial frequency and falls off
  above ≈ 1/(cloud size); clumping adds low-frequency power [F: 63 Dainty & Shaw]. Film grain is **not** blue
  noise. A "crisp" high-frequency look usually comes from scanner sharpening [I].
- Grain in the negative is seen through the print. The print curve amplifies negative density fluctuations
  by the print gamma in the mid-tones and compresses them in toe and shoulder [I]. So add grain in negative
  density before printing; the tonal distribution of visible grain then follows automatically.

Datasheet granularity values:

| Stock | Value | Source |
|---|---|---|
| Ektachrome E100 | RMS 8 ("extremely fine"), D = 1.0, 48 µm | [F: 5] |
| Provia 100F | RMS 8 | [F: 65] |
| Velvia 50 | RMS 9, at 1.0 above Dmin, 48 µm | [F: 21] |
| Tri-X 400 / Tri-X 320 | RMS 17 / 16 ("fine") | [F: 6] |
| Vision3 500T | σ_D curves per layer vs log exposure, ≈ 0.005–0.02 (×1000 = 5–20) | [F: 14, ≈] |
| 2383 | σ_D curves per layer (Status A), read values from the plot | [F: 15] |
| Portra 160 (135) | Print Grain Index 28 / 50 / 79 at 4×6 / 8×10 / 16×20 in | [F: 2] |
| Portra 400 (135) | PGI 37 / 59 / 89; 120: 25 / 37 / 59; 4×5: <25 / <25 / 36 | [F: 1] |
| Portra 800 (135) | PGI 48 / 70 / 99; 120: 36 / 48 / 70 | [F: 3] |

Print Grain Index (Kodak) [F: 1]: perceptual scale, 4 units = one just-noticeable difference for 90 % of
observers, 25 ≈ visual threshold, viewing distance 14 in, diffuse printing light. It "cannot be compared to
rms granularity". So for Kodak still negatives we must calibrate grain by eye or from real scans [I].

Derived quantities [I] (Selwyn constant G = σ_48 · √A_48, effective grain area a from Nutting at D = 1):

| Stock | G (D·µm) | a (µm²) | Equivalent diameter | σ per pixel at 14.06 µm (135, 2560 px) | at 3.10 µm (135, 100 MP) |
|---|---|---|---|---|---|
| E100 (RMS 8) | 0.340 | 0.27 | 0.58 µm | 0.024 D | 0.11 D (Selwyn invalid here) |
| Velvia 50 (RMS 9) | 0.383 | 0.34 | 0.66 µm | 0.027 D | 0.12 D (Selwyn invalid here) |
| Tri-X (RMS 17) | 0.723 | 1.20 | 1.24 µm | 0.051 D | 0.23 D (Selwyn invalid here) |

These grain areas agree in order of magnitude with spektrafilm's default particle area 0.2 µm² × layer
scales 1.6–3.2 [F: 48] [I]. At 3 µm pixels Selwyn's law no longer holds; there we need a particle or
correlated-noise model (section 5.5).

Format and magnification [I]: film-plane size of one image pixel = format width / image width.

| Format (long side) | 2560 px proxy | 6000 px | 11 608 px (100 MP) |
|---|---|---|---|
| Super 16 (12.52 mm) | 4.89 µm | 2.09 µm | 1.08 µm |
| Half frame (24 mm) | 9.38 µm | 4.00 µm | 2.07 µm |
| Super 35 (24.89 mm) | 9.72 µm | 4.15 µm | 2.14 µm |
| 135 (36 mm) | 14.06 µm | 6.00 µm | 3.10 µm |
| 645 / 6×6 (56 mm) | 21.88 µm | 9.33 µm | 4.82 µm |
| 6×7 (69.5 mm) | 27.15 µm | 11.58 µm | 5.99 µm |
| 4×5 (≈ 121 mm) | 47.27 µm | 20.17 µm | 10.42 µm |

### 1.13 Push and pull processing

- Push = longer first development (or more active developer). Effects: higher gamma, more fog, more grain,
  a small real speed gain in the shadows (less than the nominal stops) [F: 63; 5 "push to slightly increase
  contrast"]. Pull is the reverse.
- Portra 800 datasheet publishes separate characteristic curves for EI 1600 (push 1) and EI 3200 (push 2),
  with Log H Ref −1.74 and the gray-card aims in section 1.5 [F: 3]. Spektrafilm ships `kodak_portra_800_push1`
  and `_push2` profiles from these curves [F: 48].
- Ektachrome E100: push by longer first developer; "push 1" = 8 minutes in the first developer [F: 5].
- Velvia 50: "minimum colour balance variation over −1/2 to +1 stop" push/pull [F: 21].
- Delta 3200 has a measured ISO speed of 1000/31° in daylight, nominal EI 3200, recommended EI 1600–6400,
  up to EI 25 000 with tests [F: 28]. HP5 Plus: good results from EI 400 to EI 3200 [F: 27]. XP2 Super:
  EI 50–800 with normal C-41 [F: 29].
- Model [I]: per-layer curve morph = gamma scale k_γ(push), toe shift, fog raise, grain gain. Fit k_γ and fog
  to the Portra 800 push curves; for B&W use developer-time vs contrast-index data in the Tri-X, T-Max and
  Ilford sheets [F: 6, 7, 8, 27].

### 1.14 Bleach bypass (skip bleach, silver retention, ENR)

- Bleach is skipped or weakened, so developed silver stays with the dyes. The silver adds a near-neutral
  black-and-white image on top of the colour image. Effects: higher contrast, darker shadows, lower
  saturation [F: 58, 34]. ENR (Technicolor) is a partial, adjustable variant; prints of *Evita* used ≈ 30 %,
  *The Game* ≈ 60 %, *Saving Private Ryan* ≈ 90 % [F: 58, secondary].
- On the negative, retained silver is densest in the highlights (dense negative). On a print it is densest in
  the shadows [I].
- Model [I]: D(λ) += β · κ · Σ_i s_i · D_i · σ_Ag(λ), where β ∈ [0, 1] is the amount, s_i the silver-to-dye
  ratio per layer and σ_Ag(λ) a nearly flat silver spectral density. If σ_Ag is flat, the effect on printing
  is a per-pixel neutral log-exposure offset, so it can stay outside the spectral LUT (section 5.3).

### 1.15 Summary of where each effect acts

| Effect | Physical domain | Spatial? |
|---|---|---|
| Spectral sensitivity, filters, colour temperature | spectrum → layer exposure | no |
| Lens vignette, flare, diffusion filter | scene irradiance | yes (large) |
| In-emulsion scatter (irradiation), MTF | layer exposure | yes (µm) |
| Halation | layer exposure | yes (0.1–1 mm) |
| Reciprocity | layer log exposure | no |
| Characteristic curve, push/pull | log exposure → density | no |
| DIR couplers | density → log exposure feedback | yes (≈ 20 µm + 200 µm tail) |
| Adjacency (Eberhard, Mackie) | density | yes (10–100 µm) |
| Grain | density, per layer, per sub-layer | yes (µm, stochastic) |
| Dye spectra, masking couplers, bleach bypass | density → spectral density | no |

---

## 2. From negative to positive

### 2.1 Printing density and printer lights

- Print exposure per print layer j:

```
H_j = ∫ L_lamp(λ) · F_filters(λ) · 10^(−D_neg(λ)) · S_print,j(λ) dλ
```

- **Printer points** (additive printers, cine): 1 point = 0.025 log exposure = 1/12 stop; 12 points ≈ a
  factor of 2. Lights run on a 1–50 scale with 25 as the nominal centre [F: 38].
  Higher numbers give more light and a denser (darker) print [F: 38; I].
- Check [I]: one stop on the negative changes negative density by γ_neg · 0.301 ≈ 0.6 · 0.301 = 0.18, that is
  0.18 / 0.025 ≈ 7 points. Wikipedia gives 6–8 points per negative stop [F: 38].
- A latent-image delay on 2383 is corrected by "a neutral increase of 1 to 2 printer points" [F: 15].
- Subtractive printers and still enlargers use CC filters (Kodak CC values). Spektrafilm's neutral enlarger
  filtration is Y 55, M 65, C 0 with a 3400 K tungsten-halogen lamp plus Schott KG3 heat filter, and it
  includes dichroic filter spectra (Durst, Edmund, Thorlabs) [F: 48].
- In an additive printer each channel is a narrow band, so printer points are an exact per-channel offset of
  log H_j. This makes printer lights free, real-time controls after a spectral LUT (section 5.3) [I].

### 2.2 Motion picture print films (2383, 2393, 3513)

- Kodak VISION 2383: ECP-2D/2E, ESTAR 120 µm, layer order green/red/blue from the top, AH dye layer under
  the emulsion, Dmax ≈ 4.0 Status A, steep curves (≈ 2.6–3.0), spectral sensitivity and peak-normalized dye
  curves for "a visual neutral density of 1.0 for a xenon-arc viewing illuminant" [F: 15].
- 2393 (Premier) is the higher-saturation, higher-Dmax version [V]. We did not find a current 2393 PDF;
  spektrafilm ships a `kodak_2393` profile [F: 48].
- Fujifilm Eterna-CP 3513DI is a high-contrast positive for DI workflows; the Fujifilm motion picture film
  manual (KB-0707E) has data for Eterna-CP [F: 20]. Fuji motion picture film is discontinued [V].
- Projection viewing [I, 63 Hunt]: dark surround and projector flare. Cine systems use an overall system
  gamma ≈ 1.5–1.7 (≈ 0.6 × 2.7) and place mid gray at ≈ 1.0 visual density (LAD aim) [F: 31 for the aim].

### 2.3 RA-4 colour papers

- Kodak Endura Premier (E-4070): for prints from digital files and negatives, "larger colour gamut",
  "improved D-min, higher D-max" [F: 17]. Older Portra / Supra Endura (E-4021) [F: 18]. Portra 400 is
  "optimized for printing to Endura Premier" [F: 1].
- Fujicolor Crystal Archive Type II: optimized for laser exposure in Frontier printers and for optical
  printing [F: 19].
- Reflection viewing [I]: surface reflection (≈ 0.5–4 % depending on gloss) limits the black; paper Dmax
  ≈ 2.0–2.4 reflection density [V]. 18 % reflectance = reflection density 0.745. Viewing illuminant D50
  (ISO 3664) [F: 21 §10 for the ISO 3664 viewer spec].
- Spektrafilm includes `remove_viewing_glare_comp`, which removes the shadow compensation that paper
  curves contain for viewing glare, and a stochastic glare term (0.03 % lognormal) added in XYZ [F: 48].

### 2.4 Black-and-white papers and multigrade

- Graded papers are specified by ISO range R (log exposure range × 100) per ISO 6846 [F: 70]. Multigrade
  papers mix emulsions of different contrast with different spectral sensitivity (blue-sensitive high
  contrast, green-sensitive low contrast); yellow/magenta filtration selects the grade [I, 63; verify with
  the Ilford Multigrade datasheet].
- Model [I]: two (or three) sub-emulsions with their own spectral sensitivity and curve; their densities add.
  The filter changes the exposure ratio and so the effective curve. This needs the paper sensitivities and the
  negative silver spectral density (nearly flat).

### 2.5 Scanning negatives

- Physics: a scanner measures transmittance through RGB channels (LEDs or filtered light and a sensor).
  Narrow-band channels near the dye peaks measure something close to printing density [I]. Kodak:
  "Spectral dye density curves ... are useful for adjusting or optimizing any device that scans or prints the
  film" [F: 14].
- Inversion: D_c = −log10(T_c / T_base,c) (Dmin subtraction removes the orange mask), then a print-like
  curve. Darktable negadoctor does exactly this (section 4.4) [F: 51].
- Lab scanners (Fuji Frontier, Noritsu, Hasselblad/Imacon Flextight) apply per-frame automatic density and
  colour balance and their own proprietary print-like curves [I; no primary source found]. Treat "scanner
  looks" as presets of (auto balance strength, curve, saturation, sharpening), not as physics.
- Encodings for scanned film:
  - **Cineon** [F: 37]: 10-bit code values, printing density = 0.002 · CV above Dmin, conventional black 95 and
    white 685 (90 % white card). colour-science encodes as CV/1023 = (685 + 300 · log10(x · (1 − b) + b)) / 1023
    with b = 10^((95 − 685)/300); 300 = 0.6/0.002 contains the negative gamma 0.6 [F: 46 Cineon module].
  - **ADX** (SMPTE ST 2065-3:2020) [F: 35], exact:

```
ADX10_R = clamp(round(1.00 · (APD_R − APD_R,Dmin) · 500 + 95), 0, 1023)
ADX10_G = clamp(round(0.92 · (APD_G − APD_G,Dmin) · 500 + 95), 0, 1023)
ADX10_B = clamp(round(0.95 · (APD_B − APD_B,Dmin) · 500 + 95), 0, 1023)
ADX16   = same with · 8000 + 1520, range [0, 65535];  ADX16 = ADX10 · 16
```

  - 10-bit encodings can clip the extended highlight range of Vision3 ("up to two stops more") [F: 14].

### 2.6 Reversal (slide) films, E-6

- Single-stage positive: first developer forms a B&W negative; reversal exposure/fogging; colour developer
  forms dyes where silver did not form; bleach and fix [F: 63]. The curve descends: more exposure → less dye.
- High gamma (≈ 1.5–1.8), Dmax ≈ 3.5–3.8, narrow latitude, very saturated [F: 21, 5; I].
- Interimage effects in reversal act during the first (B&W) development; spektrafilm models the inhibitor
  source as silver = Dmax − D for positives [F: 48 `couplers.py`].
- Viewing: on a D50 light table (ISO 3664: 5000 K, 1270 ± 320 cd/m²) or projected [F: 21 §10].

---

## 3. Data sources

### 3.1 Datasheets (verified URLs return a PDF unless noted)

| Stock | Doc | URL | Contents |
|---|---|---|---|
| Kodak Portra 160 | E-4051 | https://imaging.kodakalaris.com/sites/default/files/files/products/e4051_portra_160.pdf | curves, spectral sens., dye density (neutral + Dmin), MTF, PGI |
| Kodak Portra 400 | E-4050 | https://imaging.kodakalaris.com/sites/default/files/files/products/e4050_portra_400.pdf | same |
| Kodak Portra 800 | E-4040 | https://imaging.kodakalaris.com/sites/default/files/files/products/e4040_portra_800.pdf | same + push 1/2 curves |
| Kodak Ektar 100 | E-4046 | https://imaging.kodakalaris.com/sites/default/files/files/products/e4046_ektar_100.pdf | same |
| Kodak Gold 200 | E-7022 | mirror: https://www.macodirect.de/media/pdf/84/ea/4e/KG2001P_Datenblatt_d.pdf | consumer sheet (not verified by us) |
| Kodak Ultramax 400 | E-7023 | not found; index: https://125px.com/techdocs/kodak/ | — |
| Kodak Ektachrome E100 | E-4000 | https://imaging.kodakalaris.com/sites/default/files/files/products/e4000_ektachrome_100.pdf | curves, RMS 8, MTF, push, reciprocity |
| Kodak Tri-X 320/400 | F-4017 | https://kodakprofessional.com/sites/default/files/wysiwyg/film/f4017_trix_320400.pdf | RMS 17/16, curves, dev. data |
| Kodak T-Max 100 | F-4016 | https://imaging.kodakalaris.com/sites/default/files/files/products/f4016_tmax_100.pdf | B&W data |
| Kodak T-Max 400 | F-4043 | https://imaging.kodakalaris.com/sites/default/files/files/products/f4043_tmax_400.pdf | B&W data |
| Kodak Vision3 50D 5203 | H-1-5203 | https://www.kodak.com/content/products-brochures/motion-picture/KODAK-VISION3-50D-5203-7203-technical-information.pdf | isolated dyes, RMS curves, MTF |
| Kodak Vision3 250D 5207 | H-1-5207 | https://www.kodak.com/content/products-brochures/motion-picture/KODAK-VISION3-250D-5207-7207-technical-information.pdf | link from Kodak resources page |
| Kodak Vision3 200T 5213 | H-1-5213 | https://www.kodak.com/content/products-brochures/motion-picture/KODAK-VISION3-200T-5213-7213-technical-information.pdf | link from Kodak resources page |
| Kodak Vision3 500T 5219 | H-1-5219 (3/2026) | https://www.kodak.com/content/products-brochures/motion-picture/KODAK-VISION3-5219-7219-technical-information.pdf | isolated dyes, RMS curves, MTF, AHU note |
| Kodak Vision 2383 | H-1-2383 (8/2026) | https://www.kodak.com/content/products-brochures/motion-picture/KODAK-VISION-Color-Print-Film-2383-3383-technical-information.pdf | print curves, sens., dyes, RMS, MTF, structure |
| Kodak 2393 | — | not found | use spektrafilm profile as interim reference |
| Kodak Endura Premier | E-4070 | https://business.kodakmoments.com/sites/default/files/files/products/e4070.pdf | paper |
| Kodak Portra/Supra Endura | E-4021 | mirror: https://125px.com/docs/unsorted/kodak/e4021.pdf | paper curves, sensitivity |
| Kodak LAD | H-61a, H-61b | https://www.kodak.com/content/products-brochures/Film/LAD-for-KODAK-Color-Negative-Film-H-61a.pdf, https://www.kodak.com/content/products-brochures/Film/LAD-for-KODAK-VISION-Color-Print-Film-H-61b.pdf | LAD aims |
| Kodak ECP processing | Module 9A | https://www.kodak.com/content/products-brochures/Film/Processing-KODAK-Motion-Picture-Films-Module-9A.pdf | process |
| Fujifilm Pro 400H (disc.) | — | https://asset.fujifilm.com/www/uk/files/2019-09/d68b00b13f1b6234629342317be9cf2b/films_pro-400h_datasheet_01.pdf | curves, sens., dyes |
| Fujicolor Superia X-TRA 400 | — | https://asset.fujifilm.com/www/uk/files/2019-09/af234c58ab3d3b67b41cde22b1155309/films_superia-xtra400_datasheet_01.pdf | |
| Fujicolor C200 | — | https://asset.fujifilm.com/www/uk/files/2019-09/cce1e1943550fc3e76c22411066f0100/films_c200_datasheet_01.pdf | |
| Fujichrome Provia 100F | — | https://asset.fujifilm.com/www/uk/files/2019-09/4ca5dfc19ecbea6b26c635b5079d6ff3/films_provia-100f_datasheet_01.pdf | |
| Fujichrome Velvia 50 | AF3-0221E2 | https://asset.fujifilm.com/www/uk/files/2019-09/3d88b84d7cbd43d8c3a32ca72d107ae4/films_velvia-50_datasheet_01.pdf | curves, sens., dyes, MTF, RMS 9, reciprocity, structure |
| Fujichrome Velvia 100 | — | https://asset.fujifilm.com/www/uk/files/2019-09/0eb6f2c8057e9e186e6975edf8d493ae/films_velvia-100_datasheet_01.pdf | |
| Fujicolor Crystal Archive II | brochure | https://www.freestylephoto.com/static/pdf/product_pdf/fujifilm/Fujicolor_Crystal_Archive_RA-_Color_Print_Paper_Type_II-Manual-brochure.pdf | check for curves |
| Fujifilm Eterna-CP | KB-0707E | https://www.theodoropoulos.info/attachments/076_fujifilm_motion_picture_film_manual.pdf | manual (third-party host) |
| Ilford HP5 Plus | tech sheet | https://www.ilfordphoto.com/amfile/file/download/file/1903/product/691 | (site blocks scripts; open in browser) |
| Ilford Delta 3200 | tech sheet | https://www.ilfordphoto.com/amfile/file/download/file/1913/product/682 | same |
| Ilford XP2 Super | tech sheet | https://www.ilfordphoto.com/amfile/file/download/file/1909/product/703 | same |
| CineStill 800T | none | no curves published; use Vision3 500T data + no-AH halation | [F: 64] |

Index pages: Fujifilm datasheets https://www.fujifilm.com/uk/en/consumer/support/films/negative-and-reversal ;
Kodak motion picture resources (per product) https://www.kodak.com/en/motion/product/camera-films/500t-5219-7219/resources/ .

Notes on the data:

- Datasheet curves are "representative of production coatings" and "do not apply directly to a particular
  box or roll" [F: 14]. Sensitometric and RMS curves come from different equipment [F: 14].
- Units: log sensitivity in log10(1/(erg/cm²)) at a stated density; curves in log lux·s; dye density as
  diffuse spectral density; MTF in % vs cycles/mm; granularity σ_D at 48 µm.
- Gaps: still films have no isolated dye curves and no RMS; papers often lack published spectral dye data.

### 3.2 Digitized datasets

- **spektrafilm profiles** (28 JSON files, 380–780 nm at 5 nm, 81 samples; log exposure −3…+4 at 256 samples):
  films Portra 160/400/800 (+push 1/2), Ektar 100, Gold 200, Ultramax 400, Vision3 50D/250D/200T/500T,
  Verita 200D, Fuji Pro 400H, C200, X-TRA 400, Ektachrome 100, Kodachrome 64, Velvia 100, Provia 100F;
  papers Endura Premier, Portra/Supra/Ultra Endura, Ektacolor Edge, Crystal Archive II, 2383, 2393
  [F: 48 `data/profiles`, `model/stocks.py`]. Licence: CC BY-SA 4.0 (see 3.3).
- **Spectral reflectance sets** used by spektrafilm for fitting: Otsu 2018, Munsell, NIST human skin, forest
  colours, Japan colours (Zenodo) [F: 48 metadata; 47].
- **CIE data** (CMFs, illuminants) via colour-science (BSD-3) [F: 46].
- **Filter spectra**: Schott KG1/KG3/KG5 heat glass, dichroic CMY sets, lens transmission in spektrafilm
  [F: 48 `data/filters`].
- Standard observer and illuminant data: CIE publishes them freely [I].

### 3.3 Licensing notes (not legal advice)

- **Datasheets**: the PDFs and plots are copyrighted. The measured values are facts about a product. Our own
  digitization (for example with WebPlotDigitizer), stored as our own tables with a source note, is the
  cleanest path. Do not redistribute the PDFs [I]. EU database rights may apply to systematic copies of
  whole databases [I].
- **spektrafilm code**: GPLv3. Ghest must not include it unless Ghest is GPLv3 [F: 48]. The README also says
  that "any ... tool that incorporates spektrafilm code or is directly inspired by its methods" is a
  derivative. Copyright normally protects code, not methods, but to stay on good terms: implement from the
  primary literature and our own derivations, credit spektrafilm as an inspiration, and contact the author if
  we want to use the data or code [F: 48; I]. The author says he is "very open to collaboration".
- **spektrafilm profiles**: CC BY-SA 4.0. We can ship them as separate data files with attribution, a link,
  a "modifications noted" record, and the same licence for the data and for LUTs derived from it [F: 48
  metadata]. LUTs released by spektrafilm have a separate "commercial use, free share, no resale" licence
  [F: 48 SPEKTRAFILM_LICENSE.txt].
- **vkdt**: BSD-2-Clause repository [F: 49, GitHub licence API]; its `filmsim.lut` is a modified spektrafilm
  data set and stays CC BY-SA [F: 49 readme].
- **darktable, Filmulator, spektrafilm-rs**: GPLv3 [F: 51, 54, 50]. Read for understanding only.
- **colour-science, rgb2spec (Jakob–Hanika)**: BSD-3 [F: 46, 44]. Safe for build-time tools.
- **RawTherapee HaldCLUT collection**: licence not clear [F: 53]. Do not use.

---

## 4. Open implementations

### 4.1 spektrafilm (formerly agx-emulsion), Andrea Volpato

Read at commit `3bb2c2d` (2026-06-07) [F: 48]. Python, numpy/scipy/numba, colour-science, opt_einsum,
napari GUI, and a LUT creator.

**Pipeline** (`runtime/pipeline.py`, taps): `rgb_in → preprocess (auto exposure, crop/resize) → filming.expose
→ filming.develop → [printing.expose → printing.develop] → scanning.scan → rgb_out`. With `scan_film` the
print stage is skipped [F].

**Exposure** (`stages/filming.py`):

1. Input RGB (any colour space, default ProPhoto, linear) → film "raw" exposure per layer by spectral
   upsampling with one of two methods [F]:
   - `hanatos2025` (default): RGB → XYZ (CAT16 to the stock's reference illuminant, e.g. D55 for Portra,
     "T" for 500T) → chromaticity xy → "triangular" coordinates → a precomputed 2D LUT of **emission**
     spectra over chromaticity (from hanatos, coefficients of the Jakob–Hanika sigmoid with a 4th
     normalization coefficient) → integrate against the film sensitivities. The result is a 2D table
     `tc → (raw_B, raw_G, raw_R)` multiplied by the brightness b = X+Y+Z. Input gamut compression pulls
     chromaticities outside the spectral locus inside and is baked into the table [F: `utils/spectral_upsampling.py`].
     Optional per-stock "adaptation" (a band-pass window and a degree-4 polynomial surface in log exposure,
     bounded to ±2 stops) corrects sensitivities so that white balance is kept [F].
   - `mallett2019`: linear combination of three basis spectra (sRGB primaries) → a pure 3×3 linear mapping
     from linear sRGB to layer exposure [F].
2. Normalization: midgray 0.184 under the reference illuminant → exposure 1 (green). Then
   `exposure_compensation_ev` [F].
3. `boost_highlights` (reconstruct pre-clip energy, optional), diffusion filter, lens blur, **halation**
   (scatter then multi-bounce, section 1.11), black/white correction, then log10 [F].

**Development** (`model/develop.py`, `couplers.py`, `density_curves.py`) [F]:

- Density curves are normalized (Dmin subtracted). Profiles store both sampled curves and a parametric model
  `cdfs`: per channel a sum of 3 normal CDFs (`centers`, `sigmas`, `amplitudes`). `density_curves_layers`
  holds the 3 sub-layer contributions (for grain) [F: profile JSON].
- **DIR couplers**: matrix M (3×3) = diag(γ_same · inhibition_same) + interlayer terms (donor row, receiver
  column). Defaults: γ_same = (0.341, 0.324, 0.273); R→(G,B) = (0.355, 0.305); G→(R,B) = (0.154, 0.358);
  B→(R,G) = (0.171, 0.225); amount 1.0. Inhibitor source = density (negative) or Dmax − density (positive),
  optional `high_exposure_couplers_shift · D²`. Correction field = D_silver · M, blurred by a Gaussian of
  20 µm plus an exponential tail of 200 µm with weight 0.06. Then log_raw' = log_raw − correction, and
  density = curve₀(log_raw'). The curves **before** couplers (curve₀) are solved by inversion so that a uniform
  gray ramp still gives the datasheet curve [F: `couplers.py`]. This is the key trick: saturation and edge
  effects without breaking the neutral scale.
- **Grain** (`model/grain.py`): per layer and per sub-layer a particle model. Number of particles per pixel
  = pixel area / particle area (particle area 0.2 µm² × scale (1.6, 1.6, 3.2) per colour × (2.0, 1.0, 0.5) per
  sub-layer). Developed particle count ~ Binomial(Poisson(n / saturation), p = D / Dmax), optical density per
  particle = Dmax / n. Then dye-cloud blur 1 µm, lognormal "micro structure" clumping (0.2 µm, 30 nm), and a
  final blur of 0.65 **pixels** [F]. Comment in code: "Grain (very simple model)", "TODO: make grain
  parameter with RMS granularity" [F].

**Printing** (`stages/printing.py`) [F]: spectral density of the negative = dye amounts × channel dye
spectra + base density → transmitted light under the enlarger lamp (TH-KG3 3400 K with KG3) through CMY
dichroic filters → integrate with paper log sensitivity → normalize so that the midgray negative gives a
fixed print exposure (geometric mean) → print exposure factor → optional preflash (lamp through the base
density) → optional enlarger diffusion → log10 → paper curves (optional curve morph).

**Scanning** (`stages/scanning.py`) [F]: spectral density of print (or film) → light under the viewing
illuminant (D50 for paper, K75P projector for print film) → XYZ (CIE 1931 2°) → black/white correction →
glare (lognormal noise in XYZ) → XYZ → output RGB with chromatic adaptation → output gamut compression
(perceptual, OkLCh / CAM16-UCS) → lens blur, unsharp mask (default σ 0.7, amount 0.7) → transfer function.

**LUT creator and QA** [F]: bakes `.cube`/`.3dl`/Hald bundles in 1- to 4-LUT topologies, emits OCIO 2
configs. QA: off-grid ΔE00 (max ≤ 2.0, p99 ≤ 1.0, trilinear and tetrahedral), monotonicity, Jacobian
condition, total variation, gamut folds, Planckian sweep bend ≤ 30°, OkLab hue twist ≤ 30°. Spatial and
stochastic effects are off in LUT mode [F: `spektrafilm_lut_creator/qa/README.md`, `DebugParams.lut_mode`].

**Quality assessment** [I]:

- Strengths: the most complete physical model available; DIR coupler model with neutral-scale inversion;
  masking couplers; real enlarger with dichroics and preflash; reversal handling; good test and QA culture;
  data for 20 films and 8 papers.
- Weaknesses for Ghest: CPU Python, "full resolution export is very slow" [F: README]. Grain is not
  deterministic in film space (fixed per-channel seeds over the pixel grid, final blur in pixels), so the
  pattern changes with resolution and crop, although its variance scales correctly with pixel area
  (Selwyn-consistent) [I from code]. Halation is a centred blob, not the TIR ring. Still-film dye spectra are
  partly generic.

### 4.2 vkdt `filmsim` (hanatos), GPU implementation

Read at the current `master` (`src/pipe/modules/filmsim`) [F: 49]:

- Vulkan compute. Spectral math **per pixel** at 10 nm: 41 bands (380–780) for printing and scanning,
  36 bands for exposure, packed as `vec4` groups. Exposure uses sigmoid spectral coefficients from a
  `spectra-em.lut` (emission upsampling) [F: `filmsim.glsl`, `head.glsl`].
- `SPECTRAL_DYE_LIGHT`: for each band, D = c·dyeR + m·dyeG + y·dyeB, light = exp2(−D) (densities pre-scaled
  by log2 10), dot with precomputed factors (lamp × filters × paper sensitivity, or viewing illuminant × CMF)
  [F]. About 41 × (3 MAD + 1 exp2 + 3 MAD) per stage [I].
- Density curves are evaluated analytically (normal CDF approximation, optional Gumbel mix) from a parametric
  model in a LUT row per stock: log sensitivity, dye density, curve model, each 256 wide [F: readme].
- DIR couplers: blur the exposure-derived coupler field (`cp rad`, µm), plus a once-per-frame 512-entry
  "inverse DIR warp" LUT with fold detection [F: `dirlut.comp`].
- Halation: blurs of the exposure at σ_h·√(k+1) for up to 6 bounces, weighted by ρ^k, plus midtone
  protection; scatter as 3 Gaussians fitted to an exponential (σ_k = {0.536, 1.524, 2.768} · λ) [F: `main.c`,
  `halation.glsl`].
- Grain: sparse-convolution noise on a jittered lattice (4×4 cells, up to 12 particles per cell, Gaussian
  kernels, PCG hash), amplitude from a 3 sub-layer binomial variance model, seed from grain size to avoid a
  "shower door" effect [F: `develop.glsl`]. Lattice size in µm comes from a 35 000 µm frame width
  (`FILMSIM_FRAME_WIDTH_UM`) [F: `constants.h`].
- Parameters (names and defaults) [F: `params`]: `ev film 0`, `g film 1`, `couplers 1`, `cp amt 0.5`,
  `cp rad 20 µm`, `halation 1`, `radius 65 µm`, `hal amt 1`, `hal bnc 3`, `hal dec 0.5`, `scat amt 0.2`,
  `grain 1`, `size 1`, `uniform 1`, `filter c −1 (auto neutral)`, `filter m/y 0`, `preflash`, `glare 0`,
  `scan ill 5000 K`, `enlarge` (up to 4×).
- Quality [I]: proves that a full spectral negative–print–scan chain runs in real time on a GPU. Its grain is
  in film units. It still uses the Gaussian halation.

### 4.3 Other ports

- spektrafilm-rs (Rust, GPLv3) [F: 50]; spektrafilm OFX plugin for Resolve (https://spektrafilm.114c.de/)
  [F: 48]; ART raw editor uses spektrafilm LUTs as a bridge [F: 48].

### 4.4 darktable negadoctor (and filmic)

Pixel kernel (`src/iop/negadoctor.c`) [F: 51]:

```
density   = −log10(Dmin_c / max(in_c, 2^−32))                 transmission → density, Dmin as fulcrum
corrected = wb_high_c / D_max · density + offset_c             offset_c = wb_high_c · offset · wb_low_c
print     = max(−(exposure · 10^corrected − exposure · (1 + black)), 0) ^ gamma   ("paper grade")
out       = soft_clip highlight roll-off (exponential above soft_clip)
```

Defaults: paper grade (gamma) 4.0 (range 1–8), paper black 0.0755, print exposure 0.9245, scan exposure bias
−0.05 [F]. The manual: work in linear Rec.2020, disable filmic/base curve, measure Dmin on unexposed film
[F: 51 docs]. Value for Ghest [I]: a compact, good "scan" inversion for real negatives (a feature in its own
right), and a reference for the "Scan" path. darktable filmic rgb is a display transform, not film emulation
[I].

### 4.5 RawTherapee film simulation

HaldCLUT images applied as 3D LUTs; the collection was made by users from other software's looks [F: 53].
No physics, no spatial effects, unclear licence [F: 53; I]. Not useful as a model.

### 4.6 Filmulator (Carlo Vaccari)

Simulates B&W-style development on the image [F: 54]: per pixel and per channel a crystal radius grows with
developer concentration × remaining silver salt (`develop.cpp`); the developer in the active layer is used up;
the developer diffuses (Gaussian per time step, `diffuse.cpp`); the active layer exchanges developer with a
reservoir; "agitation" resets the active layer to the reservoir mean (`agitate.cpp`); about tens of time
steps (`development_steps`). Results [F: README]: large bright areas get darker (dynamic range compression),
small bright areas darken their surroundings (local contrast), saturation rises in bright areas.
Value for Ghest [I]: a physical model of adjacency (Eberhard effect, Mackie lines) and of "development
compensation". An iterative diffusion PDE is costly at 100 MP; approximate it with one or two
exhaustion-weighted blurs in density space (section 5.4).

### 4.7 Spectral upsampling (colour-science and papers)

- **Jakob & Hanika 2019** [F: 44]: reflectance = S(c0 λ² + c1 λ + c2), S(x) = ½ + x / (2√(1 + x²)). Smooth,
  bounded in [0, 1], three coefficients from a precomputed 3D table (rgb2spec, BSD-3). Code form confirmed in
  spektrafilm: `x = (c0·λ + c1)·λ + c2; y = 1/√(x² + 1); s = 0.5·x·y + 0.5` [F: 48].
- **Mallett & Yuksel 2019** [F: 45]: any sRGB reflectance = r·B_r(λ) + g·B_g(λ) + b·B_b(λ). Exact round trip
  under D65 within sRGB, simple, but lower-quality (less smooth) spectra and limited to the sRGB gamut [F: 45].
- **hanatos emission upsampling** (2025, in spektrafilm/vkdt) [F: 48, 49]: a 2D table over chromaticity of
  sigmoid spectra with a brightness scale. It handles unbounded scene-linear (emissive, HDR) values. The
  exposure is linear in brightness, so the film response to the spectrum reduces to a **2D table over
  chromaticity × luminance** [I].
- colour-science implements Smits 1999, Meng 2015, Otsu 2018, Jakob 2019, Mallett 2019 under
  `colour.recovery` [F: 46].
- Choice for Ghest [I]: hanatos-style emission table (Jakob–Hanika sigmoid family, fitted over xy inside the
  locus with gamut compression outside). Rec.2020 scene data from Ghest can be outside the spectral locus
  after camera matrices; compress first.

### 4.8 Grain synthesis literature

- **Newson, Delon, Galerne 2017** [F: 41, 42]: Boolean model. Grain centres follow a Poisson process; each
  grain is a disk (radius constant or lognormal). Local mean coverage u(x) relates to intensity λ by
  u = 1 − exp(−λ π E[r²]). The image is the union of disks, filtered by a Gaussian (the optical blur of
  print/scan), evaluated by Monte Carlo at any resolution ("resolution-free"). IPOL has a reference
  implementation (C++, CPU, slow at high resolution) [F: 42].
- **Zhang et al. 2023**, "Film grain rendering and parameter estimation", ACM TOG, DOI 10.1145/3592127
  [F: 43]: builds a real-time rendering from the same Boolean model and estimates parameters from scans.
- **Gabor noise** (Lagae et al. 2009) [F: 62]: sparse convolution noise with direct control of the power
  spectrum and analytic (anisotropic) filtering. **Wavelet noise** (Cook & DeRose 2005) [F: 61]: band-limited
  octaves that can be removed below the pixel footprint without aliasing.
- **AV1 film grain synthesis**: autoregressive per-plane noise with intensity-dependent scaling, deterministic
  per frame [V: 69]. A good example of a fast, deterministic grain in a production standard.

### 4.9 Commercial tools (public descriptions only)

- **Dehancer** [F: 55]: 60+ film profiles, print films, grain that "rebuilds an image with little granules"
  from colour and brightness (not a scanned overlay), grain presets for 8/16/35/65 mm × ISO 50/250/500 with
  shadow/mid/highlight amounts, halation with a "No Remjet" variant, bloom, film damage. Colour negatives
  are "optically printed" on Kodak Endura glossy for its print emulation [F: 55]. Model is not public.
- **DaVinci Resolve Film Look Creator** (Resolve 19) [F: 56]: contrast, saturation, hue, exposure,
  halation, bloom, grain, gate, flicker, weave, vignette; effects are removed in "3D LUT compatibility" mode.

### 4.10 Standards and encodings

- APD/ADX: SMPTE ST 2065-2 / ST 2065-3:2020 (equations in section 2.5) [F: 35, 36].
- Cineon: 0.002 D per code value, 95/685, negative gamma 0.6 in the usual conversion [F: 37, 46].
- Densitometry: ISO 5-3:2009 defines Status A, M, T, E, I spectral conditions [F: 39]. The Status M and A
  weighting tables are in the standard; digitize them or take them from a licensed source [I].
- Kodak H-845 "The Essential Reference Guide for Filmmakers" (printer points, LAD, image structure) [F: 32].

---

## 5. Recommended architecture for the Ghest film engine

### 5.1 Decision: hybrid spectral precompute + per-layer spatial passes

Options [I]:

| Option | Fidelity | Cost per frame (4.1 MP) | Cost 100 MP | Notes |
|---|---|---|---|---|
| A. One 3D LUT (scene → output) | colour/tone only | ≈ 0.3 ms | ≈ 8 ms | no grain, halation, DIR spatial; like LUT exports |
| B. Full per-pixel spectral on GPU (vkdt style) | full | ≈ 1.5–3 ms for spectral stages | ≈ 40–80 ms | exact; more ALU; easy to validate |
| C. **Hybrid**: spectral LUTs baked at stock change + per-layer spatial passes | full (exact per-pixel stages; spatial ops per layer) | ≈ 3–6 ms total | ≈ 150–300 ms total | recommended |

Reason for C [I]: every non-spatial stage is a smooth function of 1–3 variables that change only when the
user changes stock, illuminant or filters. Spatial effects act per layer in the physical domain (exposure or
density), exactly where a spectral model also applies them, so the hybrid loses nothing against B. Keep B as
a "reference mode" kernel for validation and for the "Max quality" export option.

### 5.2 Stage order, encodings and where each parameter acts

All images: oriented source pixel grid; film coordinates in µm = pixel · (format width µm / image width px).

| # | Stage | Input → output | Encoding / texture | User parameters here |
|---|---|---|---|---|
| 0 | Ghest ingest, raw WB, lens corrections | camera → scene-linear Rec.2020 D65 | RGBA16F | (existing) |
| 1 | Pre-film scene edits | scene-linear → scene-linear | RGBA16F | Exposure (scene), Temperature/Tint mode, highlight reconstruction; local scene edits |
| 2 | Camera optics | scene → film-plane irradiance | RGBA16F | Lens vignette, diffusion filter (type, strength), lens flare/veil |
| 3 | Spectral exposure | Rec.2020 → layer exposure H_B, H_G, H_R (linear) | RGBA32F (or 16F with scale) | Stock, Exposure (EV), shooting illuminant vs film balance, camera filters (UV, 80A/85) |
| 4 | Irradiation + halation | H → H′ (per layer) | RGBA16F, coarse pyramid | Halation amount/radius/colour, Remjet/AH off, Scatter (bloom) amount |
| 5 | Log + reciprocity | H′ → logH (per layer) | RGBA32F | Shutter time (EXIF), reciprocity on/off |
| 6 | Development + DIR | logH → layer density D_i | RGBA32F | Push/pull, Interlayer (DIR amount), DIR radius, Contrast (gamma scale) |
| 7 | Adjacency + MTF | D → D′ | RGBA32F | Acutance (amount, radius), Sharpness (MTF scale) |
| 8 | Grain | D′ → D″ | RGBA32F | Grain amount, size, softness, colour, per-layer, seed |
| 9 | Negative spectral density → print exposure | (c, m, y) → print logH_j | 3D LUT 65³ RGBA32F | Print stock, enlarger lamp, filters; **Printer lights R/G/B** and **Print exposure** as log offsets after the LUT; Bleach bypass (negative) as offset; Preflash |
| 10 | Print development | print logH → print density | 1D curves | Print contrast (gamma), print stock |
| 11 | View / scan | print density → display-referred linear XYZ → Rec.2020 | 3D LUT 65³ | Viewing illuminant, paper white (relative/absolute), viewing flare, Bleach bypass (print) |
| 11′ | Scan path (no print) | negative density → scanner RGB → inversion | 3D LUT + 1D | Scanner preset, auto balance, Dmin pick, black/white clip |
| 11″ | Reversal path | slide density → view | 3D LUT | Light table illuminant |
| 12 | Post-film edits | display-referred | RGBA16F | Ghest curves, HSL, grading (as "after scan" grading), output sharpening |
| 13 | Output | → Display P3 EDR / export space | existing | (existing) |

Integration rules [I]:

- When film is on, stage 6–11 replaces Ghest's tone mapping. Keep Lightroom-style tone sliders as pre-film
  scene edits (they act like lighting and exposure), and keep curves/HSL/grading as post-film edits.
- Ghest's current grain (`develop.metal`, sRGB-encoded gradient noise at the end) is replaced by stage 8 when
  film is on. Reuse its canvas → oriented-image affine (`c2o`) for film coordinates.
- `core.Edit_Params` changes must be additive: add one `Film_Params` struct (section 5.9).
- White point: map the print's paper white (or the projector white through the print base) to the display
  white `tone_t`; offer "Absolute" to keep the paper tint.

Key formulas [I]:

```
stage 3:  H_i = k_i · Y · T_i(x, y)            T_i = 2D table over chromaticity (unit luminance), Y = luminance
          k_i from: 18 % gray at Exposure 0 → datasheet gray-card density (e.g. Portra 400 R ≈ 0.82 Status M)
stage 5:  logH_i = log10(H′_i) + ΔlogH_i,recip(t)
stage 6:  D_i = C⁰_i( logH_i − Σ_k M_ki · (G_dir ∗ D_k^silver) )   with C⁰ solved so a gray ramp gives C_i
stage 9:  logH_print_j = L_j(c, m, y) + 0.025 · (P_j − 25) + 0.30103 · EV_print − S_bypass + preflash_j
stage 10: D_print_j = C_print_j(logH_print_j)
stage 11: XYZ = V(D_print)  (spectral: T(λ) = 10^−(Σ dyes + base), × viewing illuminant, × CMF)
```

### 5.3 LUT design

| LUT | Domain | Size | Format | Build when | Build cost [I] |
|---|---|---|---|---|---|
| Exposure table T | chromaticity (Hanika triangular coords) | 128 × 128 × 3 | RGBA32F 2D texture | stock, camera filters, illuminant | 16 k spectra × 81 bands: < 1 ms GPU, ≈ 5 ms CPU |
| Film curves C⁰_i, C_i | logH ∈ [−5, +3] | 4096 × 3 (0.002 logH step) | R32F 1D | stock, push/pull, contrast | trivial |
| DIR inverse warp | logH grid | 512–4096 × 3 | R32F | stock, DIR amount | fold-safe inversion (see vkdt) |
| Grain variance σ_i(D) | density | 256 × 3 | R32F | stock | trivial |
| Print table L | negative (c, m, y) ∈ [−0.1, Dmax + 0.2] | 65³ | RGBA32F 3D (4.4 MB) | neg stock, print stock, lamp, enlarger filters | 274 625 × 81 × ≈ 10 flops = 0.22 GFLOP: < 1 ms GPU |
| Print curves | print logH | 4096 × 3 | R32F | print stock, print contrast | trivial |
| View table V | print density (c, m, y) | 65³ | RGBA32F 3D | print stock, viewing illuminant | as above |
| Scan table | negative density | 65³ | RGBA32F 3D | stock, scanner preset | as above |

Notes [I]:

- Densities are already logarithmic, so uniform grids are well conditioned. Use tetrahedral interpolation in
  the shader (better than trilinear on diagonals) or trilinear hardware filtering on RGBA32F.
- Build all LUTs in a compute kernel on the GPU with the same spectral code as reference mode B. Keep a
  float64 CPU version in `tools/` for tests.
- Cache LUTs by a hash of their inputs (stock ids, illuminants, filters). Changing printer lights, print
  exposure, bleach-bypass amount or preflash amount does not rebuild anything.
- Precision: half float has a step of ≈ 0.002 between 2 and 4 (one Cineon code value). That is enough for
  final colour but not for density arithmetic with grain and DIR. Use 32-bit floats for stages 3–9 at export;
  16-bit is acceptable for the interactive proxy.

### 5.4 Spatial passes and units

Rule [I]: every kernel size is in µm on the film. Convert with µm_per_px = format_width_µm / image_width_px
× (proxy scale). Then the effect looks the same at every zoom and at export.

Two-level scheme for view independence [I]:

- **Coarse field** (long-range: halation, DIR 200 µm tail, diffusion filter bloom, veiling glare): compute
  once per edit on a fixed-scale "analysis" image of the whole frame (for example 2048 px long side,
  ≈ 17.6 µm/px for 135), cache it by a parameter hash, and sample it with bilinear filtering from any view
  or export tile. Ghest already has this pattern (`ensure_analysis`, airlight/guided-filter coefficients).
- **Fine field** (short-range: irradiation core 2–10 µm, DIR 20 µm, adjacency 10–50 µm, MTF): compute at the
  working resolution, inside the tile, with a margin of 3σ. At 100 MP for 135: 20 µm = 6.5 px; 50 µm = 16 px.

Halation kernel implementation [I]:

- Target radial profile from section 1.11 (ring with inner edge r_c, cos⁴ falloff, AH attenuation, 2nd
  bounce at 2·r_c with weight ρ ≈ 0.1–0.3). Sum the per-layer weights (R ≫ G > B).
- Evaluate on the coarse field at ≈ 35 µm/px (1024 px for 135): r_c ≈ 7 px, kernel radius ≈ 20 px. Use a
  rank-4 separable approximation (SVD of the 2D kernel): 4 × 2 × 41 taps per pixel at 0.7 MP ≈ 0.25 G tap
  ≈ 0.3 ms [I]. Or a direct 41 × 41 kernel at half that resolution.
- Offer "Profile: Ring | Soft": Soft = sum of Gaussians (spektrafilm/vkdt style) for users who prefer it.
- Add the result to linear layer exposure **before** the log and the curve, with energy renormalization
  1/(1 + a) as in spektrafilm [F: 48]. Feed it from unclipped scene values; when the source is clipped, use a
  highlight boost (spektrafilm `boost_ev`) [F: 48].

DIR implementation [I]: correction field Q_k = s_k(D_k) (density or Dmax − D) → fine blur G(20 µm) at
working resolution + coarse tail (200 µm, weight 0.06) from the coarse field → logH′ = logH − Mᵀ Q →
second curve lookup. Two passes. Strong amounts can fold the inverse curve; use vkdt's fold detection
[F: 49 `dirlut.comp`].

Adjacency / acutance [I]: D′ = D + k_a · (D − G(σ_a) ∗ D) per layer, σ_a ≈ 10–50 µm, k_a ≈ 0.1–0.2 by
default. MTF effect: |M(f)| = M_irr(f) · (1 + k_a · (1 − e^(−2π² σ_a² f²))). Fit k_a, σ_a and the irradiation
parameters per layer to the datasheet MTF (which already contains the >100 % adjacency bump).

### 5.5 Grain design

Goals: physically plausible, fast, deterministic per photo, the same at every zoom and at export.

Model [I]:

1. **Amplitude from data**: per layer i and density D, the Selwyn constant G_i(D) = σ_48,i(D) · √A_48, from
   datasheet RMS curves (Vision3, 2383), single RMS values (E100, Velvia, Tri-X) with a Nutting √D shape, or
   from PGI by visual calibration (Portra, Ektar).
2. **Structure**: per layer, 3 sub-layers (fast, mid, slow) with grain sizes in ratio ≈ 2 : 1 : 0.5
   (spektrafilm default) [F: 48]. Each sub-layer contributes where its density is forming (its share of
   D_i from `density_curves_layers`). The fast sub-layer dominates the toe of the negative (shadows on the
   print). This gives the classic "grain is coarser in the shadows of the print" [I].
3. **Field**: a zero-mean random field n_{i,s}(x) in film µm, with the Wiener spectrum of a disk/Gaussian dye
   cloud of diameter d_s plus a weak low-frequency clumping term (spektrafilm "micro structure"). Implement as
   sparse-convolution (Gabor/Gaussian-kernel) noise on a jittered lattice with cell size ≈ d_s, like vkdt
   [F: 49], hashed with PCG from (photo seed, layer, sub-layer, cell). Independent per layer → colour grain in
   the print; a "Colour" control blends toward a shared field (monochrome grain).
4. **Band limit to the pixel footprint**: the pixel samples the field averaged over its footprint w (µm).
   For each lattice octave, multiply the kernel by the footprint filter (Gaussian prefilter
   σ² = σ_cloud² + (w/√12)²) and keep the normalization so that the variance follows
   σ_px² = G² / A_px when w ≫ d (Selwyn) and approaches the particle variance when w ≲ d. Cheap version: 2–3
   octaves of lattice noise in film coordinates; drop octaves whose cell size is < 0.5 w and add their variance
   to the next octave only if w < their cell size (statistical consistency) [I; method from 61, 62].
5. **Apply**: D″_i = D′_i + G_i(D′_i) / √A_ref · n_i, where n_i has unit variance at reference area A_ref of
   the field, then clamp D″ ≥ −Dmin. Then printing transforms it physically.
6. **Determinism**: seed = hash(photo id or content hash, stock grain seed, user "Seed"); coordinates in the
   uncropped oriented source frame. Then crop, zoom and tile size do not change the pattern. Re-render at any
   tile boundary gives bitwise equal results (no state across tiles).
7. **Above-resolution option**: at 1:1 on 100 MP 135 (3.1 µm/px) the dye clouds (0.5–1.5 µm) are still below
   a pixel; with "Grain detail: High" (or for Super 16 / Super 8) use the Boolean model (Newson) with
   Gaussian-filtered disks [F: 41], evaluated by stratified sampling per pixel, for output that resolves
   individual clouds.

Controls map to the model [I]: Amount → scale of G; Size → scale of d_s (and of the grain area a, so G also
grows as √a, Nutting); Softness → extra dye-cloud blur (µm); Roughness → clumping weight; per-layer R/G/B →
per-layer G; Colour → layer independence.

### 5.6 Halation and bloom: model and parameters

| Parameter | Unit | Default (from stock) | Range | Physics |
|---|---|---|---|---|
| Halation amount | ×stock | 1.0 | 0–4 | a in E2 = (E1 + a K∗E1)/(1 + a) |
| Antihalation | enum | stock (Remjet, AHU, Gray base, None) | — | D_AH: high / high / medium / 0 |
| Radius | ×base | 1.0 (t from format) | 0.5–3 | scales t (r_c = 2 t tan θc) |
| Colour R/G/B | weights | ≈ 1 / 0.3 / 0.02 [I] | 0–2 each | per-layer share (red layer next to base) |
| Profile | enum | Ring | Ring, Soft | TIR ring vs sum of Gaussians |
| Bounces | count | 2 | 1–4 | higher-order rings, weight ρ^k |
| Highlight boost | EV | 0 | 0–6 | reconstruct pre-clip energy for clipped sources |
| Scatter (irradiation) | ×stock | 1.0 | 0–3 | in-emulsion PSF (µm core + exponential tail) |
| Bloom (diffusion filter) | stops | 0 | 0–2 | optical filter before film (Glimmerglass / BPM / Pro-Mist / CineBloom families) |

### 5.7 Cost estimates

Assumptions [I]: Apple M-class GPU with ≈ 200 GB/s memory bandwidth and ≈ 5–7 TFLOPS FP32 (M1 Pro/M2 Pro
class; faster chips scale down the times). One RGBA16F texture: 32.8 MB at 2560 × 1600 (4.10 MP), 809 MB at
11 608 × 8708 (101.1 MP); RGBA32F doubles that. A memory-bound pass that reads and writes one RGBA16F
image costs ≈ 0.33 ms at 4.1 MP and ≈ 8.1 ms at 100 MP.

| Pass | 2560 × 1600 | 100 MP export | Notes |
|---|---|---|---|
| 3 Exposure (2D table + luminance + gamut compress) | 0.3–0.5 ms | 8–12 ms | memory bound |
| 4a Coarse field build (downsample, halation ring, DIR tail, bloom) | 0.5–1 ms | 1–2 ms (+ one full-res read ≈ 4–8 ms) | fixed 1–2 MP analysis image, cached |
| 4b Fine irradiation + halation add | 0.4–0.7 ms | 10–20 ms | separable µm-scale blur |
| 5–6 Log, reciprocity, curves, DIR (2 passes) | 0.7–1.2 ms | 20–35 ms | RGBA32F at export |
| 7 Adjacency + MTF | 0.4–0.8 ms | 10–20 ms | separable, σ ≤ 16 px at 100 MP |
| 8 Grain (sparse convolution, 3 layers × 2–3 octaves) | 0.8–2 ms | 40–100 ms | ALU bound (≈ 1–4 kflop/px) |
| 9–11 Print LUT, curves, view LUT | 0.4–0.7 ms | 10–20 ms | 2 × 3D fetch + 1D |
| Total | ≈ 3–6 ms | ≈ 0.15–0.3 s | plus existing Ghest passes |
| Reference mode B (per-pixel spectral, 41 bands × 2 stages + 36) | +1.5–3 ms | +40–80 ms | ≈ 1–1.5 kflop/px |

Memory at 100 MP [I]: do not hold full-resolution RGBA32F intermediates. Export in tiles (for example
2048 × 2048 + margin 64 px for fine kernels); sample long-range effects from the cached coarse field. Ghest
export already works in tiles (`Encode_U16`).

### 5.8 Stock data format and tooling

Authoring format [I]: one JSON file per stock (git-diffable), compiled by a tool into a compact binary blob
that the app loads. Spectral grid fixed for all data: 380–780 nm, 5 nm, 81 samples (same as
spektrafilm [F: 48]); the GPU may resample to 10 nm.

```
stock {
  id, name, maker, kind: negative | reversal | print_film | paper | bw_negative | bw_paper
  process: C-41 | ECN-2 | E-6 | RA-4 | ECP-2 | BW
  iso, balance_illuminant ("D55", "3200K"), viewing_illuminant ("D50", "xenon", "K75P")
  densitometry: status_M | status_A | APD
  base: { thickness_um, refractive_index, antihalation: remjet|ahu|gray|none, ah_density }
  spectral: { log_sensitivity[3][81], sensitivity_density_ref,
              dye_density[3][81] (peak-normalized), dmin[81], midscale_neutral[81],
              masking: { mode: "negative_lobes" | "separate", data… } }
  curves: { logH_min, logH_step, samples[3][N],            // datasheet, Dmin subtracted or not (flag)
            model: { type: "cdf3", centers[3][3], sigmas[3][3], amplitudes[3][3] },
            sublayers[3][3][N] }                           // fast/mid/slow split for grain
  push_pull: [ { stops, curves | morph{gamma, toe_shift, fog} } ]
  granularity: { rms48_vs_D[3][M] | rms48_at_1 | pgi_table }
  mtf: { freq_cpmm[K], response[3][K] }
  reciprocity: [ { t_s, dlogH[3] } ]
  dir: { matrix[3][3], radius_um, tail_um, tail_weight }   // fitted, not from datasheet
  grain: { cloud_um[3][3], clumping, seed }
  provenance: { source_urls[], digitized_by, date, licence, notes }
}
```

Tooling [I]:

1. Digitize datasheet plots (WebPlotDigitizer CSV) → `tools/filmdata/` scripts (Python with colour-science,
   BSD-3) resample, smooth, fit the `cdf3` curve model, unmix still-film dyes from midscale neutral (bounded
   least squares with smooth Gaussian-mixture dye shapes), and fit DIR, MTF and grain parameters.
2. The tool validates (section 6) and writes JSON + binary.
3. At stock selection the app uploads the spectral arrays and builds the LUTs on the GPU (section 5.3).

### 5.9 Parameter list for a pro UI

Labels follow Ghest UI rules: short labels, no subheaders, no explanatory text. Stock presets fill the
defaults; each control is an offset or multiplier relative to the stock where marked "×stock".

| Label | Range | Default | Stage | Physical meaning |
|---|---|---|---|---|
| Film | on/off | off | — | engine on |
| Stock | list | Portra 400 | 3–8 | negative / reversal / B&W stock |
| Format | Super 8, 16, Super 16, 35 cine, Half, 135, 645, 6×6, 6×7, 6×9, 4×5, 8×10 | 135 (stills) | 4–8 | film width → µm per pixel |
| Exposure | −5…+5 EV | 0 | 3 | over/under-exposure of the negative |
| Push | −2…+3 stops | 0 | 6 | development (gamma, fog, grain); option "Rate" links EI |
| Balance | As shot / Film | As shot | 3 | neutralize to stock balance, or keep the colour of the scene light |
| Reciprocity | on/off | on | 5 | uses EXIF shutter time |
| Interlayer | 0–200 % | 100 % | 6 | DIR interimage amount (saturation) |
| Inhibitor radius | 5–100 µm | 20 µm | 6 | DIR diffusion (local contrast) |
| Contrast | 0.5–1.5 ×stock | 1.0 | 6 | negative gamma scale |
| Acutance | 0–200 % | 100 % | 7 | adjacency amount |
| Acutance radius | 5–100 µm | stock | 7 | adjacency σ |
| Sharpness | 0–200 % | 100 % | 7 | MTF scale (100 = datasheet) |
| Halation | 0–400 % | 100 % | 4 | see 5.6 |
| Halation radius | 50–300 % | 100 % | 4 | base thickness scale |
| Halation colour | R/G/B 0–200 % | stock | 4 | per-layer share |
| Antihalation | stock / none | stock | 4 | "none" = CineStill-like |
| Scatter | 0–300 % | 100 % | 4 | in-emulsion irradiation |
| Bloom | 0–2 | 0 | 2 | diffusion filter strength (with filter type) |
| Grain | 0–300 % | 100 % | 8 | amplitude (100 = datasheet granularity) |
| Grain size | 50–200 % | 100 % | 8 | dye cloud / grain area scale |
| Grain softness | 0–100 | stock | 8 | cloud blur |
| Grain roughness | −100…+100 | 0 | 8 | clumping |
| Grain colour | 0–100 % | 100 % | 8 | layer independence |
| Grain R/G/B | 0–200 % each | 100 % | 8 | per-layer amplitude |
| Seed | integer | per photo | 8 | new pattern |
| Bleach bypass | 0–100 % | 0 | 9/11 | retained silver; target Negative / Print |
| Print | list (None/Scan, 2383, 2393, 3513, Endura Premier, Portra Endura, Crystal Archive, Ektacolor Edge, B&W grades) | stock target print | 9–11 | |
| Printer lights R / G / B | 1–50 points | 25 / 25 / 25 | 9 | 0.025 logH per point, per print layer |
| Density | −25…+25 points | 0 | 9 | neutral offset of all three lights |
| Print exposure | −3…+3 EV | 0 | 9 | = 12 neutral points per EV |
| Print contrast | 0.5–1.5 | 1.0 | 10 | print gamma; B&W: grade 00–5 |
| Preflash | 0–5 % | 0 | 9 | uniform paper exposure (highlight detail) |
| Paper white | Relative / Absolute | Relative | 11 | map Dmin to display white or show paper tint |
| Paper black | ×stock 0.5–1.0 | 1.0 | 11 | limit of Dmax (viewing flare) |
| Flare | 0–5 % | 0.5 % paper, 0 film | 11 | viewing glare (surface reflection / projector) |
| Viewing light | D50 / D65 / Projector / Light table | per print | 11 | viewing illuminant |
| Scanner | Neutral, Frontier-like, Noritsu-like, Flextight-like | Neutral | 11′ | scan path preset |
| Auto balance | 0–100 % | 100 % in scanner presets | 11′ | per-frame density/colour balance |
| Vignette | −100…+100 | 0 | 2 | optical falloff before the film |
| Border | None / Rebate 135 / 120 / 4×5 notch / Filed carrier | None | 3–11 | unexposed film area run through the same chain (gives the correct black border and orange-mask colour) |
| Edge print | on/off | off | 3–11 | stock name and frame numbers as exposed rebate marks |

Per-stock defaults (initial values; tune them in validation) [F where cited; I otherwise]:

| Stock | Process / EI | Balance | Base (135) | AH | Grain data | Default print | Notes |
|---|---|---|---|---|---|---|---|
| Portra 160 | C-41 / 160 | daylight | 0.13 mm acetate [F: 2] | gray/AH | PGI 28 (4×6 from 135) [F: 2] | Endura Premier | |
| Portra 400 | C-41 / 400 | daylight | 0.13 mm acetate [F: 1] | gray/AH | PGI 37 [F: 1] | Endura Premier [F: 1] | gray card R 0.77–0.87 [F: 1] |
| Portra 800 | C-41 / 800 (push data 1600, 3200) | daylight | 0.13 mm [F: 3] | gray/AH | PGI 48 [F: 3] | Endura Premier | push curves [F: 3] |
| Ektar 100 | C-41 / 100 | daylight | 0.13 mm [F: 4] | gray/AH | PGI see [F: 4] | Endura Premier | Log H Ref −0.84 [F: 4] |
| Gold 200, Ultramax 400 | C-41 | daylight | — | gray/AH | calibrate | Crystal Archive / Endura | consumer saturation |
| Pro 400H, Superia 400, C200 | C-41 | daylight | — | gray/AH | calibrate | Crystal Archive | Fuji 4th layer (400H) [V] |
| Vision3 50D / 250D | ECN-2 / 50, 250 | daylight | acetate | rem-jet | RMS curves [F: 11, 12] | 2383 | |
| Vision3 200T / 500T | ECN-2 / 200, 500 (500T: 320 with 85) [F: 14] | 3200 K | acetate | rem-jet; 500T: AHU in the 2026 sheet [F: 14] | RMS curves [F: 13, 14] | 2383 | |
| CineStill 800T | C-41 / 800 | 3200 K | acetate | none | as 500T | Endura / scan | strong red halation [F: 64] |
| Ektachrome E100 | E-6 / 100 | daylight | — | AH | RMS 8 [F: 5] | none (light table) | reciprocity to 10 s [F: 5] |
| Provia 100F | E-6 / 100 | daylight | — | AH | RMS 8 [F: 65] | none | |
| Velvia 50 | E-6 / 50 | daylight | 127 µm triacetate [F: 21] | AH layer [F: 21] | RMS 9 [F: 21] | none | reciprocity table [F: 21] |
| Tri-X 400 | B&W / 400 | — | — | gray base [V] | RMS 17 [F: 6] | B&W paper grade 2 | |
| HP5 Plus | B&W / 400 (to 3200) [F: 27] | — | — | AH | calibrate | B&W paper | |
| T-Max 100 / 400 | B&W | — | — | AH | from sheets [F: 7, 8] | B&W paper | |
| Delta 3200 | B&W / ISO 1000, EI 3200 [F: 28] | — | — | AH | calibrate | B&W paper | |
| XP2 Super | C-41 B&W / 400 (50–800) [F: 29] | — | — | AH | calibrate | B&W paper or colour paper (tint) | dye image |

### 5.10 Integration notes for the current Ghest code

- `src/develop/develop.blood` renders a proxy for interactive edits and uses the full texture at 1:1;
  `encode_canvas` already works with a region and a margin, and `ensure_analysis` already caches coarse
  analysis data. The film engine fits this: coarse field = analysis; fine passes = canvas region with a
  margin of 3σ of the largest fine kernel [I].
- New kernels in a `film.metal` (exposure, coarse field, fine spatial, develop+grain, print/view), plus a
  LUT-build kernel. One `Film_Params` in `core.Edit_Params` (additive), hashed into the existing render key.
- Pass the format width and the oriented source size to compute µm per pixel at every region scale.
- Test data: iPhone HEIC/ProRAW, Phase One 100 MP, screenshots. Treat them as read-only fixtures.

---

## 6. Validation strategy

### 6.1 Reference implementation

- Build a float64 CPU reference (in `tools/film_ref/`) of every per-pixel stage, with the same data files.
  Optional: use spektrafilm as an independent oracle in a local test environment (GPL code for testing only,
  not shipped) [I].

### 6.2 Sensitometry (step wedge)

1. Render a 21-step neutral wedge (0.15 logH steps over −3…+0, a 1/2-stop wedge) as flat patches, spatial and
   stochastic effects off.
2. Compute Status M (negative) or Status A (print/slide) densities of the simulated film from its spectral
   transmittance with the ISO 5-3 weightings.
3. Compare with the digitized datasheet curves. Tolerance [I]: |ΔD| ≤ 0.02 on the straight line, ≤ 0.05 in toe
   and shoulder. DIR on must give the same neutral curve (inversion check).
4. LAD check: a negative patch of Status M 0.80 / 1.20 / 1.60 printed on 2383 at nominal lights must give
   Status A 1.09 / 1.06 / 1.03 ± 0.02 [F: 30, 31 for aims].
5. Printer-light check: +12 points on all lights must change print density by γ_print × 0.30 within 2 %.
6. Gray-card check: scene 0.18 at Exposure 0 must give the datasheet gray-card density (Portra 400:
   0.77–0.87 R; Portra 800 push: section 1.5) [F: 1, 3].

### 6.3 Colour

1. Spectral ColorChecker 24 reflectances (published spectral data) under D55 / 3200 K through the reference
   and the GPU path: ΔE00 p99 ≤ 0.5, max ≤ 1.5 between GPU and reference [I] (spektrafilm's LUT QA uses
   max ≤ 2.0, p99 ≤ 1.0 [F: 48]).
2. Planckian sweep (2500–10 000 K) through the full chain: smooth, no hue folds; OkLab hue twist ≤ 30°
   [F: 48 QA criteria].
3. Monotonicity of LUT diagonals; no gamut folds.
4. Real film ground truth: shoot a ColorChecker, a gray scale and a few scenes on real rolls (Portra 400,
   Ektar, Vision3 500T, E100, Tri-X), with the same scenes on the Phase One and iPhone. Measure prints with a
   spectrophotometer and scan negatives with a calibrated scanner (raw, linear, known LED spectra). Compare
   ΔE00 per patch and density per patch [I].

### 6.4 Grain

1. Uniform patches at D = 0.5, 1.0, 1.5, 2.0: measure σ_D with a simulated 48 µm circular aperture. Target the
   datasheet RMS (Velvia 9, E100 8, Tri-X 17, Vision3 curves) within ± 10 % [I].
2. Selwyn test: σ · √A constant within ± 10 % for apertures 24–200 µm.
3. Resolution independence: render at 100 % and at the proxy scale. Downsample the 100 % render to the proxy
   scale. Local variance ratio within ± 5 %; radially averaged power spectra match below the proxy Nyquist
   frequency [I].
4. Determinism: identical bits for the same seed across tile sizes, crop changes and repeated exports.
5. PGI calibration for Kodak still films: match grain visibility at 4×6 in / 14 in viewing distance with real
   scans; verify that the 8×10 and 16×20 rows of the PGI table follow [F: 1, 2, 3 for the tables].

### 6.5 Sharpness and halation

1. Slanted-edge (ISO 12233 method) on the simulated negative per layer: MTF at 5, 10, 20, 40, 80 c/mm within ± 5
   points of the datasheet curve, including the > 100 % bump [F: 1, 14, 21 for the curves].
2. Point and line sources 6–14 stops above mid gray on black: radial profile, inner ring radius vs 2·t·tan θc,
   colour ratio, and growth with source brightness. Compare with real photographs of street lights on
   CineStill 800T and on Vision3 with rem-jet (near zero) [I].
3. View independence: the halation and DIR results at 25 %, 50 %, 100 % zoom and at export agree within 1 %
   after resampling.

### 6.6 Performance and visual regression

- GPU timestamps per pass at 2560 × 1600 and 100 MP; fail the test if a pass exceeds its budget in 5.7 by
  more than 50 %.
- Offscreen Ghest runs (`./build/ghest --open <photo> --module develop --script steps.txt --screenshot out.png`)
  on test photos and a synthetic chart set, with golden images and a perceptual image diff (for
  example NVIDIA FLIP) [I].
- Expert review with side-by-side real scans for each stock.

---

## 7. Open questions and risks

1. Still-film isolated dye spectra are not published. Unmixing is under-determined; validate against real
   scans [F: 48; I].
2. PGI cannot be converted to RMS. Kodak still-film grain needs visual calibration [F: 1].
3. Kodak 2393 and Fuji 3513 primary datasheets were not found [F: section 3.1].
4. Scanner "looks" (Frontier, Noritsu) have no public model; treat them as presets [I].
5. Ring halation is our derivation. Verify it on real photographs before it becomes the default [I].
6. Status M/A weighting tables need a licensed source (ISO 5-3) or careful digitization [I].
7. spektrafilm licence statements about "methods": agree the approach with the author if Ghest uses its data
   [F: 48].
8. Vision3 changed to an antihalation undercoat in 2026; CineStill stock may change too [F: 14; I].

---

## 8. Glossary (short)

- **logH**: log10 of exposure in lux·s. **Density**: −log10(transmittance).
- **Status M / A**: standard densitometer responses for negatives / prints and slides [F: 39].
- **APD / ADX**: Academy Printing Density and its 10/16-bit encoding [F: 35].
- **LAD**: Laboratory Aim Density, the mid-gray control patch [F: 30].
- **DIR**: development-inhibitor-releasing coupler. **Interimage**: one layer's development changes another's.
- **RMS granularity**: σ of density × 1000 at 48 µm aperture [F: 40]. **PGI**: Kodak Print Grain Index [F: 1].
- **AH / AHU / rem-jet**: antihalation layer / undercoat / carbon backing.

---

## 9. References

Datasheets and manufacturer documents

1. Kodak Portra 400, E-4050 (2016). https://imaging.kodakalaris.com/sites/default/files/files/products/e4050_portra_400.pdf
2. Kodak Portra 160, E-4051. https://imaging.kodakalaris.com/sites/default/files/files/products/e4051_portra_160.pdf
3. Kodak Portra 800, E-4040. https://imaging.kodakalaris.com/sites/default/files/files/products/e4040_portra_800.pdf
4. Kodak Ektar 100, E-4046. https://imaging.kodakalaris.com/sites/default/files/files/products/e4046_ektar_100.pdf
5. Kodak Ektachrome E100, E-4000. https://imaging.kodakalaris.com/sites/default/files/files/products/e4000_ektachrome_100.pdf
6. Kodak Tri-X 320/400, F-4017 (2021). https://kodakprofessional.com/sites/default/files/wysiwyg/film/f4017_trix_320400.pdf
7. Kodak T-Max 100, F-4016. https://imaging.kodakalaris.com/sites/default/files/files/products/f4016_tmax_100.pdf
8. Kodak T-Max 400, F-4043. https://imaging.kodakalaris.com/sites/default/files/files/products/f4043_tmax_400.pdf
9. Kodak Gold 200, E-7022 (third-party mirror). https://www.macodirect.de/media/pdf/84/ea/4e/KG2001P_Datenblatt_d.pdf
10. Kodak technical documents index (third party). https://125px.com/techdocs/kodak/
11. Kodak Vision3 50D 5203/7203. https://www.kodak.com/content/products-brochures/motion-picture/KODAK-VISION3-50D-5203-7203-technical-information.pdf
12. Kodak Vision3 250D 5207/7207. https://www.kodak.com/content/products-brochures/motion-picture/KODAK-VISION3-250D-5207-7207-technical-information.pdf
13. Kodak Vision3 200T 5213/7213. https://www.kodak.com/content/products-brochures/motion-picture/KODAK-VISION3-200T-5213-7213-technical-information.pdf
14. Kodak Vision3 500T 5219/7219, H-1-5219 (March 2026). https://www.kodak.com/content/products-brochures/motion-picture/KODAK-VISION3-5219-7219-technical-information.pdf
15. Kodak VISION Color Print Film 2383/3383, H-1-2383 (August 2026). https://www.kodak.com/content/products-brochures/motion-picture/KODAK-VISION-Color-Print-Film-2383-3383-technical-information.pdf
16. (reserved: Kodak 2393, not found)
17. Kodak Endura Premier paper, E-4070. https://business.kodakmoments.com/sites/default/files/files/products/e4070.pdf
18. Kodak Portra/Supra Endura, E-4021 (mirror). https://125px.com/docs/unsorted/kodak/e4021.pdf
19. Fujicolor Crystal Archive Type II brochure. https://www.freestylephoto.com/static/pdf/product_pdf/fujifilm/Fujicolor_Crystal_Archive_RA-_Color_Print_Paper_Type_II-Manual-brochure.pdf
20. Fujifilm motion picture film manual KB-0707E (third-party host). https://www.theodoropoulos.info/attachments/076_fujifilm_motion_picture_film_manual.pdf
21. Fujichrome Velvia 50, AF3-0221E2. https://asset.fujifilm.com/www/uk/files/2019-09/3d88b84d7cbd43d8c3a32ca72d107ae4/films_velvia-50_datasheet_01.pdf
22. Fujichrome Velvia 100. https://asset.fujifilm.com/www/uk/files/2019-09/0eb6f2c8057e9e186e6975edf8d493ae/films_velvia-100_datasheet_01.pdf
23. Fujichrome Provia 100F. https://asset.fujifilm.com/www/uk/files/2019-09/4ca5dfc19ecbea6b26c635b5079d6ff3/films_provia-100f_datasheet_01.pdf
24. Fujicolor Superia X-TRA 400. https://asset.fujifilm.com/www/uk/files/2019-09/af234c58ab3d3b67b41cde22b1155309/films_superia-xtra400_datasheet_01.pdf
25. Fujicolor C200. https://asset.fujifilm.com/www/uk/files/2019-09/cce1e1943550fc3e76c22411066f0100/films_c200_datasheet_01.pdf
26. Fujicolor Pro 400H. https://asset.fujifilm.com/www/uk/files/2019-09/d68b00b13f1b6234629342317be9cf2b/films_pro-400h_datasheet_01.pdf (JP: https://asset.fujifilm.com/www/jp/files/2024-04/198fe31ee57628013d29171770b28218/datasheet_pro400h_01.pdf)
27. Ilford HP5 Plus technical information. https://www.ilfordphoto.com/amfile/file/download/file/1903/product/691
28. Ilford Delta 3200 technical information. https://www.ilfordphoto.com/amfile/file/download/file/1913/product/682
29. Ilford XP2 Super technical information. https://www.ilfordphoto.com/amfile/file/download/file/1909/product/703
30. Kodak H-61a, LAD for Kodak color negative film. https://www.kodak.com/content/products-brochures/Film/LAD-for-KODAK-Color-Negative-Film-H-61a.pdf
31. Kodak H-61b, LAD for Kodak VISION color print film. https://www.kodak.com/content/products-brochures/Film/LAD-for-KODAK-VISION-Color-Print-Film-H-61b.pdf
32. Kodak H-845, The Essential Reference Guide for Filmmakers. http://www.kodak.com/go/referenceguide
33. Kodak, Processing Kodak Motion Picture Films, Module 9A. https://www.kodak.com/content/products-brochures/Film/Processing-KODAK-Motion-Picture-Films-Module-9A.pdf
34. Kodak, Processing techniques (bleach bypass etc.). https://www.kodak.com/en/motion/page/processing-techniques/

Standards and encodings

35. SMPTE ST 2065-3:2020, Academy Density Exchange Encoding (ADX). https://pub.smpte.org/doc/st2065-3/20200909-pub/st2065-3-2020.pdf
36. SMPTE ST 2065 family (incl. ST 2065-2, APD). https://pub.smpte.org/doc/2065/
37. Cineon. https://en.wikipedia.org/wiki/Cineon ; Kodak Digital LAD user's guide (copy): https://www.scribd.com/document/48054826/kodak-digital-lad-users-guide
38. Printer point. https://en.wikipedia.org/wiki/Printer_point ; B. Pritchard, sight grading: https://brianpritchard.com/wp/motion-picture-technology/sight-grading/
39. ISO 5-3:2009, density measurements, spectral conditions. https://www.iso.org/standard/20036.html ; Imatest densitometry note: https://www.imatest.com/wp-content/uploads/2018/01/ST-53_spec.pdf
40. Film grain (RMS granularity, 48 µm, Selwyn). https://en.wikipedia.org/wiki/Film_grain

Papers

41. A. Newson, J. Delon, B. Galerne, "A Stochastic Film Grain Model for Resolution-Independent Rendering", Computer Graphics Forum 36(8), 2017. https://diglib.eg.org/handle/10.1111/cgf13159 ; HAL: https://hal.archives-ouvertes.fr/hal-01358392
42. A. Newson et al., "Realistic Film Grain Rendering", IPOL 2017. https://www.ipol.im/pub/art/2017/192/
43. "Film grain rendering and parameter estimation", ACM TOG 2023, DOI 10.1145/3592127. https://doi.org/10.1145/3592127
44. W. Jakob, J. Hanika, "A Low-Dimensional Function Space for Efficient Spectral Upsampling", CGF 38(2), 2019, DOI 10.1111/cgf.13626. Code: https://github.com/mitsuba-renderer/rgb2spec
45. I. Mallett, C. Yuksel, "Spectral Primary Decomposition for Rendering with sRGB Reflectance", EGSR 2019, DOI 10.2312/sr.20191216. https://diglib.eg.org/items/bbffa865-e99c-4c1f-bd33-70102dc8af78/full
46. colour-science (BSD-3). https://github.com/colour-science/colour ; Cineon module: https://colour.readthedocs.io/en/v0.3.15/_modules/colour/models/rgb/transfer_functions/cineon.html
47. H. Otsu et al. 2018 reflectance dataset (code). https://github.com/enneract/otsu2018

Open implementations

48. A. Volpato, spektrafilm (formerly agx-emulsion), commit 3bb2c2d, 2026-06-07. https://github.com/andreavolpato/spektrafilm ; write-up: https://discuss.pixls.us/t/spectral-film-simulations-from-scratch/48209
49. J. Hanika (hanatos), vkdt `filmsim`. https://github.com/hanatos/vkdt/tree/master/src/pipe/modules/filmsim ; docs: https://jo.dreggn.org/vkdt/src/pipe/modules/filmsim/readme.html
50. spektrafilm-rs. https://github.com/turbasvin/spektrafilm-rs ; OFX: https://spektrafilm.114c.de/ ; ART: https://artraweditor.github.io/SpectralFilmSimHowto
51. darktable negadoctor: https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/negadoctor/ ; source: https://github.com/darktable-org/darktable/blob/master/src/iop/negadoctor.c
52. (reserved)
53. RawTherapee Film Simulation. https://rawpedia.rawtherapee.com/Film_Simulation
54. Filmulator (C. Vaccari). https://github.com/CarVac/filmulator-gui
55. Dehancer features: https://www.dehancer.com/features ; profiles: https://blog.dehancer.com/articles/dehancer-tool-profiles/
56. Resolve Film Look Creator: https://mixinglight.com/color-grading-tutorials/film-look-creator-resolvefx-overview-workflow ; https://www.cined.com/davinci-resolve-19-explained-film-look-creator-ai-powered-tools-and-more/

Effects and secondary sources

58. Bleach bypass. https://en.wikipedia.org/wiki/Bleach_bypass ; American Cinematographer 1998: https://theasc.com/magazine/nov98/soupdujour/pg3.htm
59. Halation explained: https://www.analog.cafe/r/halation-in-film-photography-i3q4 ; reflex halation simulation paper: https://dlibra.kdm.wcss.pl/Content/40635/download
60. DIR coupler patents: https://patents.google.com/patent/US5273870 , https://patents.google.com/patent/US4729943 , https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6515766
61. R. Cook, T. DeRose, "Wavelet Noise", SIGGRAPH 2005. https://graphics.pixar.com/library/WaveletNoise/paper.pdf
62. A. Lagae, S. Lefebvre, G. Drettakis, P. Dutré, "Procedural Noise using Sparse Gabor Convolution", ACM TOG 28(3), 2009. https://lirias.kuleuven.be/retrieve/104878
63. Books: T. H. James (ed.), *The Theory of the Photographic Process*, 4th ed., 1977; R. W. G. Hunt, *The Reproduction of Colour*, 6th ed., Wiley 2004 (ch. 15 couplers, masking); E. Giorgianni, T. Madden, *Digital Color Management*, 2nd ed., Wiley 2008; J. C. Dainty, R. Shaw, *Image Science*, 1974 (granularity, Wiener spectra).
64. CineStill 800T (secondary): https://www.photographytalk.com/cinestill-800t-kodak-vision3-explained/
65. Provia. https://en.wikipedia.org/wiki/Provia
66. Kodak scanning recommendations for extended range films. http://www.kodak.com/go/scanning
67. Fujifilm datasheet index. https://www.fujifilm.com/uk/en/consumer/support/films/negative-and-reversal
68. (reserved)
69. AV1 bitstream specification, film grain synthesis. https://aomediacodec.github.io/av1-spec/ [V]
70. ISO 6846:1992, B&W papers, ISO speed and ISO range. https://www.iso.org/standard/13355.html
