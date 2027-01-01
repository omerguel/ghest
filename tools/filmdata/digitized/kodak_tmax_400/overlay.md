# Kodak T-Max 400: checks

Method: vector paths read with pymupdf `get_drawings()`. Axes: each numeric tick label next to the plot frame is snapped to its tick mark or grid line and a linear map (log10 for MTF axes) is fitted; the residuals are in `meta.json` `calibration`. Curves are told apart by dash pattern + line width (legend), or by curve height where the sheet labels curves in the plot. Points are the path vertices (Bezier segments sampled at 6 points); no smoothing or resampling.

Checks: every chart was re-plotted as points over a 200 dpi render of the page, with the fitted grid values drawn as lines (overlay PNGs in /tmp only). Fitted grid lines fall on the printed grid lines.

- Characteristic curves (p8): curves are labelled at their ends, not in a legend; assigned by mean height (longest time highest), which matches the end labels on the overlay. x labels use a real minus sign (-4.0); the minus is excluded when centring the label. Residual 0.0004 log H, 0.0006 D.
- Contrast index (p8 small tank 20 C, p9 large tank, rotary tube, small tank 24 C, tray): residual <= 0.008 min. Rotary tube and tray charts have no legend; curve names were assigned from the in-plot labels (XTOL solid, D-76 dashed, XTOL 1:1 fine dots, D-76 1:1 sparse dots), checked on the overlay.
- Sensitivity (p7): upper solid = D 0.3 above D-min, lower dotted = 1.0 (labels under each curve). y residual 0.005, x 0.72 nm.
- MTF (p7): new-style chart, residual 0.0004 log10.
