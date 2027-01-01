# Kodak VISION Premier 2393: check notes

Made with `python -I tools/filmdata/digitize_print.py kodak_2393`.
Source: the 1998 brochure (cinematography.net copy); no current H-1-2393 found.
Method: vector paths, one coloured path per layer (purple B, green G, orange R).

Checks
- Axes residuals: curves log H 0.0001, D 0.0002; sensitivity nm 0.76 (labels not
  snapped), log S 0.0000; MTF 0.011 and 0.009 log10 (small labels on log ticks,
  about 2.5 %); RMS density axis 0.0001.
- RMS right axis (sigma D): its tick marks are not on exact log positions (for
  example .030 is 1.7 pt off). Mapped piecewise through the decade ticks .001,
  .010, .100. Other ticks then read up to 0.07 decade (about 17 %) off their
  labels, so RMS values carry that much axis doubt.
- Dashed (granularity) and solid (density) curves told apart by the PDF dash
  pattern.
- Overlays: all on the drawn lines (curves, sensitivity, MTF, RMS).
- curves_end.csv (H-61B) overlay: on the lines; LAD dots read at END 1.009.

Doubts
- Densitometry and exposure conditions are not printed on the 1998 plots.
- The green sensitivity curve has a separate short piece near 358-385 nm; it is
  in the G column with an empty gap between the pieces.
- No spectral dye density plot exists in this sheet.
