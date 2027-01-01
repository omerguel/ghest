# Ilford HP5 Plus: checks

Method: raster trace of the bitmaps embedded in the PDF (read at native resolution). Grid lines found as rows / columns that are dark over > 45 % of the image; values given from the printed labels. Curve = centre of dark runs >= 3 px in each pixel column; columns on vertical grid lines skipped. Overlays (2x, traced points + computed grid in blue) checked by eye; /tmp only.

- Characteristic curve (p5, 488 x 344 px, about 90 px per log E and 88 px per D): axis fit residual 0.007 log E, 0.009 D. Trace sits on the line centre along its full length. Expected accuracy about +-0.01.
- Spectrogram (p1, 515 x 264 px): x from the six wavelength tick marks (400..650, residual 0.34 nm); y from ticks 1.0 and 0.5 (57 px apart), zero = frame bottom. The two ends of the curve meet the frame bottom and are cut 2 px above it.
- Not digitized: temperature conversion charts (p4, generic nomogram) and the reciprocity graph (p2; the printed formula Ta = Tm^1.31 was used instead).
- Doubt: 'Sensitivity' scale is relative and its meaning (log or linear) is not stated.
