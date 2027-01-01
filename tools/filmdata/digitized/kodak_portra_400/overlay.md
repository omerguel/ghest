# kodak_portra_400 overlay check

Method: vector paths read from the PDF. Axes fitted to the tick marks / grid lines with the label values; fit residual < 0.002 in data units on every axis unless noted. Each CSV was plotted on a 300 dpi render of the plot (overlay PNGs kept in /tmp only) and checked by eye: points sit on the printed lines everywhere.
- curves, sensitivity, dye, mtf all on the lines.
- The page figure codes read E4040C/E4040P (Portra 800 codes) but the data differ from the 800 sheet.
- Sensitivity x axis fit first picked up the '2' superscript of erg/cm2; the outlier filter removed it (residual 0.05 nm).
