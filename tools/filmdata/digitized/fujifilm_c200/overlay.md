# fujifilm_c200 overlay check

Method: raster tracing of the plot area rendered at 400 dpi (each plot is several image pieces) (column tracer for gentle curves, arc tracer for steep spectral curves, seeds placed by hand, curve centre taken from the pixels). Axes from frame / grid pixels. Every CSV was plotted over the image (overlay PNGs in /tmp only) and checked by eye at 2x zoom.
- curves, mtf, dye on the lines (thick lines, centre within ~1 px = 0.005 D / 0.004 log H).
- sensitivity: B/G/R split at the two crossings; ~5 nm holes there. Relative scale (1.0 bar).
- dye x grid lines are uneven (~2 nm); least-squares fit.
