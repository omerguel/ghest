# Ilford Multigrade RC Deluxe: check notes

Made with `python -I tools/filmdata/digitize_print.py ilford_multigrade_rc`.

curves_grade*.csv (NEW MG RC DELUXE, Oct 2020 sheet, raster)
- Grey grid every 0.5 found by pixel scan; light grid removed where no curve
  crosses.
- D 0.95-2.0: each row has five runs, read left to right as 3 2 1 0 00
  (labels 3 and 00 on the plot; middle grades by order). Stray rows dropped
  with a local line fit.
- Shoulder: column order with the faster grades already on the plateau.
- Below D 0.9 the five curves touch (crossing near log H 2.1, D 0.65, and the
  toe): all grades get the bundle centre per row. So grade-specific toes are
  lost and the read ISO ranges (154 132 121 106 92 / 58 53) differ from the
  printed (160 130 110 90 70 / 60 50).
- Grades 4/5: two runs per row, left = 4 (as labelled); read ranges 58 / 53.
- Overlays: on the lines; Dmax 2.09, base 0.05.

curves_mg4_grade*.csv (MULTIGRADE IV RC DELUXE, 1996, vector)
- One path per grade; identity by read ISO range (151 120 100 86 76 / 60 36 vs
  printed 180 160 130 110 90 / 60 40).
- The 00-3 panel plateau reads D 2.54 against its own labels; the 4-5 panel
  and the 2020 sheet give about 2.05 for this paper. The 00-3 density labels
  look one grid step too low. Values are as printed; use with care.

sensitivity.csv: page 1 raster outline, ticks 400-650 nm every 58 px; overlay
on the line. No y scale: S is normalised height.
