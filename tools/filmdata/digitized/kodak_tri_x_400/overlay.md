# Kodak Tri-X 400: checks

Method: vector paths read with pymupdf `get_drawings()`. Axes: each numeric tick label next to the plot frame is snapped to its tick mark or grid line and a linear map (log10 for MTF axes) is fitted; the residuals are in `meta.json` `calibration`. Curves are told apart by dash pattern + line width (legend), or by curve height where the sheet labels curves in the plot. Points are the path vertices (Bezier segments sampled at 6 points); no smoothing or resampling.

Checks: every chart was re-plotted as points over a 200 dpi render of the page, with the fitted grid values drawn as lines (overlay PNGs in /tmp only). Fitted grid lines fall on the printed grid lines.

- Characteristic curves (p8 T-MAX dev 35 mm + 120, p9 D-76 35 mm + 120): axis residual 0.0001 log H / D. Overlays checked by eye for 35 mm T-MAX and D-76: all four curves on the lines, legend dash styles match. The 120 charts use the same code and the same calibration result.
- Contrast index (p9): 7 developers, residual < 0.001. T-MAX and D-76 curves overlap in the middle of the plot; told apart by dash style. HC-110 (B) and D-76 (1:1) have the same dash and differ only in line width (0.72 vs 0.43 pt).
- MTF (p8): residual about 0.011 in log10 (about 2.5 %). The printed log grid itself is not exactly uniform (decades 71.7 vs 73.2 pt apart), so this is the limit of the chart, not of the read.
- Spectral sensitivity (p8): wavelength residual 0.74 nm (label centring). Both curves end at the frame bottom (log S 0.0); the cut-off below that is not printed.
- Bar notation on the log H axis (4-bar.0 etc.) read as negative values; checked against the -4..+1 tick spacing (36.9 pt per unit).
- Doubts: none for the curves. curves.csv choice (D-76 8 min, large tank) is ours; see meta notes.
