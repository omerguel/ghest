# kodak_portra_400vc overlay check

Method: vector paths read from the PDF (E-4040 p11). Axes fitted to the tick marks / grid lines with the label values; fit residual < 0.001 in data units on every axis except sensitivity x (0.05 nm) and dye x (0.05 nm). Each CSV was plotted on a 300 dpi render of the plot (overlay PNGs kept in /tmp only) and checked by eye: points sit on the printed lines everywhere.
- curves: B/G/R on the lines from -3.40 to 0.55.
- sensitivity: same figure (E4040G) and same paths as 400NC; chained pieces confirmed.
- dye: midscale and D-min (dashed) on the lines, 400-700 nm.
- mtf: B/G/R end at their printed labels.
