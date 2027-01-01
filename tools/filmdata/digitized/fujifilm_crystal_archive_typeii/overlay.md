# Fujicolor Crystal Archive Type II: check notes

Made with `python -I tools/filmdata/digitize_print.py fujifilm_crystal_archive_typeii`.
The brochure from science.md has no plots; data from bulletin AF3-190U2.
Both plots are colour bitmaps (JPEG-like scans). Curves traced by hue,
column by column.

Checks
- Grid line pixels: dye x lines at 95, 233.5, 375, 515.5 (not evenly spaced),
  so x is piecewise linear between them; sensitivity x 100.5 / 230 / 360 / 487.5.
- Overlays: all six curves on the drawn lines.
- Sensitivity y: bottom axis = 0.0, and a bracket marks one grid step (rows 266
  to 143) as 1.0. Values are relative log sensitivity.

Doubts
- No characteristic curves in any Crystal Archive sheet found (Type II, DPII,
  CA, Supreme).
- Near-zero dye tails overlap; short gaps at colour crossings.
