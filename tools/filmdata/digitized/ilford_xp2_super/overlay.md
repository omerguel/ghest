# Ilford XP2 Super: checks

Method: raster trace of embedded bitmaps (see ilford_hp5_plus/overlay.md). Min run 2 px because the line is only 2 px thick in this small bitmap.

- Characteristic curve (p3, 292 x 210 px, about 54 px per log E and per D): residual 0.013 log E, 0.010 D. Overlay shows the trace on the line. Expected accuracy about +-0.02.
- Spectrogram (p2): byte-identical bitmap to HP5 Plus p1 (checked with md5), so the same calibration and the same data.
- Not in the sheet: spectral dye density, MTF, granularity. Reciprocity graph not traced (formula used).
