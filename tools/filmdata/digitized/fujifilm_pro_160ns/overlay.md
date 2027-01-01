# fujifilm_pro_160ns overlay check

Method: vector paths read from the PDF (p8). Axes set from the grid lines with label values read from a render (most labels are outlined glyphs). Fit residuals: curves x 0.002, y < 0.001; sensitivity x 0.6 nm (grid lines printed unevenly); mtf x 0.008 and y 0.006 log10; dye x 0.3 nm, y 0.002 D. Each CSV was plotted on a 300 dpi render of the plot (overlay PNGs kept in /tmp only) and checked by eye: points sit on the printed lines everywhere.
- curves: B/G/R on the lines from -3.60 to 0.45.
- sensitivity: B/G/R and the dashed 4th layer (C4) on the lines; y relative, 0.0 at the lower end of the 1.0 bar.
- mtf: single curve (S), 2.5-94 cycles/mm.
- dye: midscale and D-min on the lines, 400-718 nm.
