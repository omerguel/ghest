# Fujifilm Eterna-CP 3513DI: check notes

Made with `python -I tools/filmdata/digitize_print.py fujifilm_eterna_cp_3513di`.
Source: Fujifilm Motion Picture Film Manual KB-0707E, PDF pages 27-28.
Method: vector paths (blue, green, red, one path each).

Checks
- y: labels 0.5-4.0 snapped to grid lines (residual 0.0000); 0.0 = bottom frame.
- x: no absolute labels. Two arrows mark the gap between the grid lines at
  335.6 pt and 349.6 pt as "0.5" (one grid step = 0.5 log H). Grid residual
  0.0002.
- Overlay: all three curves on the drawn lines.
- Gamma check: R rises 0.5 to 3.5 over about 0.9 log H (about 3.3), normal for
  a print film, so 0.5 per grid step is consistent.

Doubts
- "Curves G and B are shifted 1.0 Log H to avoid overlapping": not undone.
  As drawn G sits 1.1 and B 2.0 log H left of R at D 2.0.
- G is cut by the top frame at D 4.0.
- No sensitivity, dye, MTF or RMS data found for this stock.
