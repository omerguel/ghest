# kodak_vision3_200t_5213 overlay check

Method: raster tracing of the embedded plot images (column tracer for gentle curves, arc tracer for steep spectral curves, seeds placed by hand, curve centre taken from the pixels). Axes from frame / grid pixels. Every CSV was plotted over the image (overlay PNGs in /tmp only) and checked by eye at 2x zoom.
- rms: no B grain curve on the sheet (only a 'B' label stub), B column empty.
- curves_granularity: G density line traced with data-space seeds because the grain curves cross it.
- mtf: R arc traced with a narrow band to stay off G/B where they touch (6-15 c/mm).
- dye: magenta rising edge between 450 and 520 nm traced with the column tracer (crossings with Y and D-min).
