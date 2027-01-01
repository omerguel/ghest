# Digitized datasheet data

Raw tables read from manufacturer datasheets. `tools/filmdata/build.py` reads
these files, resamples them and writes `data/film/stocks/*.json`.

Do not store datasheet PDFs or page renders in the repository (copyright).
Store only our own numeric tables and the helper code that made them.

## Layout

One directory per stock, named by the stock id (`kodak_tri_x_400`):

```
digitized/<stock_id>/
  meta.json
  curves[_<label>].csv     characteristic curves
  sensitivity.csv          spectral sensitivity
  dye.csv                  spectral dye density
  mtf.csv                  modulation transfer
  rms.csv                  granularity
  overlay.md               how the data was checked (text only)
```

All files are optional except `meta.json`. Leave a cell empty when a curve
has no value at that x. Rows sorted by x. Use the values as read; do not
smooth, shift or resample (the builder does that). Keep 3-4 significant
digits.

### CSV files

| File | Header | Notes |
|---|---|---|
| `curves.csv` | `log_h,B,G,R` (colour) or `log_h,D` (B&W) | log_h = the datasheet x axis as printed (log lux·s, or relative log exposure); density as printed (Dmin included unless the plot excludes it). One file per curve family: `curves.csv` = normal process; `curves_dev<min>.csv` = B&W developer time family; `curves_push1.csv`, `curves_push2.csv`, `curves_pull1.csv`; papers: `curves_grade0.csv` .. `curves_grade5.csv` (half grades `curves_grade2.5.csv`). |
| `sensitivity.csv` | `nm,B,G,R` or `nm,S` | log10 sensitivity as printed. Multigrade papers may use `nm,S_low,S_high` for the two emulsions if the sheet shows them. |
| `dye.csv` | `nm,Y,M,C,midscale,dmin` | any subset of the columns; diffuse spectral density as printed. |
| `mtf.csv` | `cpmm,B,G,R` or `cpmm,S` | response in percent as printed. |
| `rms.csv` | `x,B,G,R` or `x,S` | `x` is density or log_h, say which in `meta.json` (`rms_x`). Values = RMS granularity x 1000 at 48 µm unless `meta.json` says otherwise. |

### meta.json

```json
{
  "stock_id": "kodak_tri_x_400",
  "name": "Kodak Tri-X 400",
  "maker": "Kodak",
  "documents": [{"title": "F-4017", "url": "https://...", "revision": "2016-05", "pages": [8, 9]}],
  "method": "vector paths from the PDF" ,
  "log_h_axis": "log lux-seconds",
  "log_h_ref": -2.2,
  "facts": {
    "iso": 400,
    "base_thickness_um": 127,
    "antihalation": "gray base",
    "rms48_at_1": 17,
    "pgi": null,
    "gray_card_density": [0.7, 0.8],
    "reciprocity": [{"t_s": 1, "stops": 1.0, "dev_change_pct": -10, "filter": ""}],
    "dev_times": {"curves_dev5.csv": {"developer": "D-76", "temp_c": 20, "minutes": 5, "contrast_index": 0.5}},
    "other": "free text for any value that has no field"
  },
  "rms_x": "density",
  "notes": "what is uncertain, how it was checked"
}
```

`facts` holds every scalar the datasheet prints that we may need, each with
the units in the key name. Put a page reference in `notes` for each.
