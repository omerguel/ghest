# kodak_vision3_500t_5219 overlay check

Method: raster tracing of the embedded plot images (column tracer for gentle curves, arc tracer for steep spectral curves, seeds placed by hand, curve centre taken from the pixels). Axes from frame / grid pixels. Every CSV was plotted over the image (overlay PNGs in /tmp only) and checked by eye at 2x zoom.
- mtf: below ~15 c/mm the three lines overlap within one line width; values there are not separable (+/-3 %). Above, R > G > B clearly separated and traced.
- rms: grain curves traced on the log sigma-D scale (residual 0.003 decades); values x1000.
- curves: frame-end calibration; intermediate printed ticks uneven by up to 0.05 log H (see meta notes).
- sensitivity: B/G/R traced with pieces split at curve crossings; checked peaks against spektrafilm shape (R peak ~655 nm, G ~550, B ~405 rise).
- dye: Y, M, C, midscale, dashed D-min; holes left where lines cross.
