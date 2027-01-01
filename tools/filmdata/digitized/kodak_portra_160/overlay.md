# kodak_portra_160 overlay check

Method: vector paths read from the PDF. Axes fitted to the tick marks / grid lines with the label values; fit residual < 0.002 in data units on every axis unless noted. Each CSV was plotted on a 300 dpi render of the plot (overlay PNGs kept in /tmp only) and checked by eye: points sit on the printed lines everywhere.
- curves: B/G/R on the printed lines; exported every 0.05 log H from the flattened Bezier paths.
- sensitivity: y label printed as '20' (misprint of 2.0) dropped from the fit; ticks uniform, residual < 0.001.
- mtf: on this sheet G is above B past 20 c/mm (path order checked against the B/G/R labels at the curve ends).
- dye: midscale and D-min match the plot; 2 nm grid 400-700.
Doubts: none on geometry. Log H Ref -1.051 printed; plot spans ref +/- 2.0.
