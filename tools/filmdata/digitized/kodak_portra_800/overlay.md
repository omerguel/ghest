# kodak_portra_800 overlay check

Method: vector paths read from the PDF. Axes fitted to the tick marks / grid lines with the label values; fit residual < 0.002 in data units on every axis unless noted. Each CSV was plotted on a 300 dpi render of the plot (overlay PNGs kept in /tmp only) and checked by eye: points sit on the printed lines everywhere.
- EI 800 plot: printed x labels are out of order (-4, -2, -3, -1, 0, 1). Ticks are uniform, so the axis was set from the ticks (-4..1). Checked: curve range then equals Log H Ref +/- 2 like the push plots.
- push1 / push2 curves on the lines; same axis and Log H Ref -1.74.
- dye: midscale curve is dashed; gaps bridged linearly (max ~3 nm).
Doubt: the EI 800 label swap is a sheet error; the tick-based axis is the only consistent reading.
