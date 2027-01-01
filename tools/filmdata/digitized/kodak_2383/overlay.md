# Kodak VISION 2383 (H-1-2383, 2026): check notes

Made with `python -I tools/filmdata/digitize_print.py kodak_2383`.
All H-1-2383 plots are low resolution bitmaps (about 150 dpi). Axes from tick
or grid pixel positions (residuals below 0.005 D, 0.6 nm, 0.004 log10).
Overlays are the bitmaps enlarged about 2x with the read values drawn on top.

Sensitometric curves (curves.csv)
- Column tracking from seeds at D 2.0. Overlay: on the lines from toe to
  shoulder. Toe zoom checked: B toe drawn to -1.0, G and R start at -0.72.
- At the top B and G merge into the shared 4.11 plateau; B and G are cut where
  they join it (B dips 0.02 at 1.86 where the tracker meets G).
- Toe readings (D < 0.06) sit 2-3 px above the axis line: +-0.01 D.

Dye (dye.csv)
- Column tracking with seeds at each peak; the magenta short-wave lobe (bump
  0.30 at 390 nm) is traced in two pieces because yellow crosses it at 390 nm.
- Identity at 350-450 nm checked on a zoom: the curve with the 390 nm bump runs
  into the magenta main lobe (V minimum at 447 nm), the curve with the 430 nm
  bump runs into the cyan lobe.
- Y and M tails above 620 nm (< 0.02) merge with each other and with the axis.

Sensitivity (sensitivity.csv, sensitivity_uv_pieces.csv)
- Waypoints placed on 4x zoom sheets, snapped to the line centre. Grid lines
  removed where nothing crosses; where a curve runs on a grid line (G peak at
  550 nm, B minimum at 400 nm) the raw image is read.
- The G apex reads -0.20; the drawn apex top is about -0.15 (centreline of a
  2 px line at a sharp peak, 2 nm sampling).
- G vertical rise on the 450 nm grid line (-3.0 to -1.75) not traced.
- Two UV pieces (368-399 nm) cannot be assigned to a layer from the sheet; in
  the 1998 2393 colour sheet a similar piece is green (G).

MTF (mtf.csv)
- Waypoints + snap. Below 10 c/mm the three curves overlap within 2-3 px
  (about 5 %); identity there is by order (G top, R, B) and is not sure.

RMS (rms.csv, rms_curves.csv)
- Right sigma-D axis: decade ticks .100/.010/.001 are exactly 73 px apart; the
  in-between ticks are 1-2 px off log positions and are not used.
- R and G granularity curves run 3-4 px apart and touch twice; taken as not
  crossing (R upper, as labelled at the right end).
- Density curves on the RMS plot: G and R nearly coincide above D 1.5.

curves_end.csv: vector, from H-61B; overlay on the lines.
