# Kodak Ektacolor Edge (E-7020): check notes

Made with `python -I tools/filmdata/digitize_print.py kodak_ektacolor_edge`.
Method: vector paths. The characteristic curves are drawn as many short line
pieces (width 1.5); they are chained end to end into three polylines.

Checks
- Axes residuals: log H 0.004, D 0.004, dye nm 0.04, sensitivity nm 0.74 (labels
  not on grid lines), log S 0.0001.
- Sensitivity y labels print as "1.0" and "2.0" with a bar (log notation) below
  0.0; they are -1.0 and -2.0. Checked on the render.
- Curve identity: right-end densities 2.37 / 2.28 / 2.15 match the G / R / B
  labels (G on top, then R, then B).
- Overlays: all curves on the drawn lines.

Doubts
- Exposure time for the curves and the sensitivity density are not printed.
