# Ilford Multigrade FB Warmtone: check notes

Made with `python -I tools/filmdata/digitize_print.py ilford_multigrade_fb_warmtone`.
Method: vector paths, one path per grade (5 + 2). Grid: 0.5 per step (20.46 pt
in x, 20.4 pt in y); labels 1-4 and 1.0/2.0 checked on a render.

Checks
- Grade identity by the ISO range read from each curve (softest = widest),
  checked against the label leaders: at D 2.04 the leaders for 3, 2, 1, 0, 00
  are at log H 2.78, 2.90, 3.09, 3.33, 3.58; read 2.78, 2.90, 3.09, 3.32, 3.58.
- Lower panel: the "5 ---- 4" leader crosses both curves; the steeper curve
  (range 49, left) is 5, the other (66) is 4. Printed ranges 50 and 70.
- Ranges read (Dmin+0.04 to 0.9 Dmax): 170 140 126 103 85 66 49; printed 170
  160 130 110 90 70 50. Close; grade 0 is the largest gap.
- Overlays: all curves on the drawn lines. Dmax 2.22-2.23 on both panels.
- Spectral: wedge spectrogram outline (vector); overlay on the line.

Doubts
- Relative log H; shared origin of the two panels not stated.
- Spectrogram has no y scale: S is normalised height, not log sensitivity.
