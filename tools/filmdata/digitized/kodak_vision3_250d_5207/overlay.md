# kodak_vision3_250d_5207 overlay check

Method: raster tracing of the embedded plot images (column tracer for gentle curves, arc tracer for steep spectral curves, seeds placed by hand, curve centre taken from the pixels). Axes from frame / grid pixels. Every CSV was plotted over the image (overlay PNGs in /tmp only) and checked by eye at 2x zoom.
- mtf: G split in two pieces at a crossing with B; checked against the image.
- rms: grain curves are dashed; B grain runs on the B density line near 0-0.7 and 1.3-1.6.
- curves: top axis labels every 2 stops, evenly spaced (residual 0.004).
- sensitivity/dye: pieces split at crossings; gaps <= 36 nm left empty.
