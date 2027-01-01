# kodak_portra_400nc overlay check

Method: vector paths read from the PDF (E-4040 p10). Axes fitted to the tick marks / grid lines with the label values; fit residual < 0.001 in data units on every axis except sensitivity x (0.05 nm), dye x (0.04 nm) and dye y (0.004 D). Each CSV was plotted on a 300 dpi render of the plot (overlay PNGs kept in /tmp only) and checked by eye: points sit on the printed lines everywhere.
- curves: B/G/R on the lines from -3.40 to 0.55.
- sensitivity: chained path pieces confirmed (yellow 375-515 nm, magenta incl. blue plateau 385-595 nm, cyan 485-660 nm).
- dye: midscale and D-min (dashed) on the lines, 400-700 nm.
- mtf: B/G/R end at their printed labels (B highest, R lowest at 80 cycles/mm).
- curves and mtf equal the kodak_portra_400 (E-4050, 2016) tables within 0.001 D / 0.2 %.
