# Fujichrome Velvia 50 (AF3-0221E2): check notes

Made with `python -I tools/filmdata/digitize_print.py fujifilm_velvia_50`.
The page 8 plots are 1-bit image masks at about 600 dpi. Axes from grid line
pixels: residuals log H 0.005, D 0.008, nm 0.6 / 0.2, log S 0.004, MTF x 0.004
log10. The MTF y grid lines are not on exact log positions (70 and 30 lines are
7-12 px off), so y is mapped piecewise through the printed lines.

Characteristic curves
- Line styles: R solid, G dash-dot, B dashed. Order between crossings checked
  on 2x zoom sheets: shoulder G > B > R; they cross near -1.62 / D 3.0; then R
  is on the high side; G and B coincide within the line width (about 0.02 D)
  from about -1.25; from +0.06 to +0.47 all three are one line; toe G/B 0.165
  above R 0.14.
- No reading from -1.68 to -1.46 (crossing).
- Overlay: values on the lines; Dmax G 3.80, B 3.70, R 3.34 match the plot.

Sensitivity
- Text glyphs removed as small components before grid removal; columns read
  by order (B; B over G; G over B after the crossing at 490 nm; G; G over R;
  R over G after 586 nm; R).
- Overlay on the lines. Peaks: B 0.58 at 452 nm, G 0.56 at 548, R 0.55 at 650.

Dye
- Order between crossings from column scans (C/M at 412 nm, Y/M 495, Y/C 535,
  M/C 590). Peaks touch the 1.0 grid line, so 1-2 nm at each peak have no
  reading (values there are interpolated from both sides up to 6 nm gaps).
- Short-wave identity: magenta has the minimum at 397 nm and bump at 440 nm;
  cyan falls smoothly from 0.35 at 380 nm (continuity at the 412 nm crossing,
  zoom checked).

MTF: one curve; overlay on the line; 1-65 c/mm.

Doubts
- The sheet's sensitivity unit is J/cm2 (Kodak uses erg/cm2).
- Base thickness per format read from the size table: 135/120 TAC 127 um,
  220 TAC 98 um, sheets polyester 175 um (table layout is loose).
