# kodak_vision3_50d_5203 overlay check

Method: raster tracing of the embedded plot images (column tracer for gentle curves, arc tracer for steep spectral curves, seeds placed by hand, curve centre taken from the pixels). Axes from frame / grid pixels. Every CSV was plotted over the image (overlay PNGs in /tmp only) and checked by eye at 2x zoom.
- mtf: R/G/B traced separately with arc tracer; overlap below ~10 c/mm.
- rms: G and R grain lines coincide below log rel. exposure 3.0 (same values).
- curves: top axis has only 3 labels (-3.03, -0.515, 2.006); used as printed. Red curve is dotted.
- sensitivity: printed y labels sit ~0.8 below the grid lines; the grid (4 at frame top) was used. THIS IS A JUDGEMENT; if the labels are right, add ~0.8 to all values.
- dye: D-min is dashed and was traced with the column tracer; Y/M/C/midscale arc traced.
