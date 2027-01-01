# Ilford Delta 3200: checks

Method: raster trace of embedded bitmaps (see ilford_hp5_plus/overlay.md). Four curves per chart are tracked from the right end, where they are apart, to the left. Where fewer dark runs than curves exist (toe), the curves share the run and are spread inside it in order with a 4.5 px line width.

- DD-X and MICROPHEN curves (p5, about 110 px per log E, 108 px per D): axis residual 0.005. Overlay: the four traces sit on the four lines from log E 1 to the end. In the toe (log E < 1) the lines merge into one 12-15 px band; the per-curve fog there is uncertain by about 0.03 D, the mean fog is good.
- Curves stop at x pixel 462 to avoid the printed time labels (16, 12, 9, 7); the lines end at about log E 4.2 so little is lost.
- Contrast (G-bar) vs time (p5, two charts): x residual 0.06 min, y 0.003. The DD-X chart x axis starts at 3 min at the frame edge.
- Spectrogram (p1): ticks 1.0 (row 54) and 0.5 (row 116); zero lies 15 px above the frame bottom, so the ends of the trace read about -0.1. Wavelength residual 0.32 nm.
- Not digitized: temperature charts, reciprocity graph (formula used).
