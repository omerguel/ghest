# Kodak Endura Premier (E-4070): check notes

Made with `python -I tools/filmdata/digitize_print.py kodak_endura_premier`.
Method: vector paths (each curve is one PDF path), so the readings are exact to
the drawing.

Checks
- Axes: tick labels snapped to tick lines. Max fit residual: log H 0.0005,
  D 0.0008, nm 0.04, log S 0.0004.
- Overlays (300 dpi page renders with the read grid values drawn on top):
  curves, sensitivity and dye all lie on the drawn lines; no visible offset.
- Curve identity: R/G/B labels at the right end; read Dmax R 2.76 > G 2.53 >
  B 2.45, same order.

Doubts
- The density used for the spectral sensitivity is not printed.
- The dye plot looks the same as in E-7020 (Ektacolor Edge); maybe a shared
  drawing.
- Curves stop at log H -0.15 (end of the drawn line), not at the frame (0.0).
