# Kodak T-Max 100: checks

Method: vector paths read with pymupdf `get_drawings()`. Axes: each numeric tick label next to the plot frame is snapped to its tick mark or grid line and a linear map (log10 for MTF axes) is fitted; the residuals are in `meta.json` `calibration`. Curves are told apart by dash pattern + line width (legend), or by curve height where the sheet labels curves in the plot. Points are the path vertices (Bezier segments sampled at 6 points); no smoothing or resampling.

Checks: every chart was re-plotted as points over a 200 dpi render of the page, with the fitted grid values drawn as lines (overlay PNGs in /tmp only). Fitted grid lines fall on the printed grid lines.

- Characteristic curves (p8: D-76 small tank 6/7.5/10, T-MAX RS large tank 8/10.5/13/15, T-MAX small tank 6/7/10/12): residual 0.0001. Overlays checked for D-76 and T-MAX families. The T-MAX 12 min curve runs out of the top of the frame at D 3.0; the data stops there.
- Contrast index (p9, four charts): residual < 0.001; small-tank chart has 7 developers, D-76 and XTOL 1:1 share a dash and differ in width (0.72 vs 1.08 pt). Each CI line is a 9-vertex polyline in the PDF, so 9 points per developer is all the sheet holds.
- Sensitivity (p8): y axis printed -2.0 .. 2.0 in bar notation; upper curve = 0.3 above D-min, lower = 1.0 above D-min (labels printed next to the curves; overlay confirms). Wavelength residual 0.74 nm.
- MTF (p8): residual 0.011 log10, same old grid as Tri-X.
