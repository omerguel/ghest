# tools/filmdata

Offline tools that make `data/film/` (stock JSON, common.json, report).
Python, run in a venv outside the repo. Our own code; no spektrafilm code
(GPLv3) is used, only its CC BY-SA profile data.

```sh
uv venv /tmp/filmdata_venv --python 3.12
uv pip install --python /tmp/filmdata_venv/bin/python -r tools/filmdata/requirements.txt
git clone https://github.com/andreavolpato/spektrafilm /tmp/filmdata_src/spektrafilm   # profiles, commit 3bb2c2d
# (or set SPEKTRAFILM_PROFILES to its src/spektrafilm/data/profiles)

P=/tmp/filmdata_venv/bin/python
$P tools/filmdata/build_common.py        # data/film/common.json
$P tools/filmdata/build.py               # data/film/stocks/*.json (or: build.py <stock_id> ...)
$P tools/filmdata/interimage.py          # per-stock DIR inter-layer scale and split (idempotent; build.py applies it too)
$P tools/filmdata/ca_balance.py --weight 0.5 --out data/film/stocks/fujifilm_crystal_archive_typeii.json   # once, after build.py
$P tools/filmdata/report.py              # data/film/REPORT.md (--plots DIR for PNG overlays)
./build.sh test film                     # loads and checks every stock through src/film
```

| File | Role |
|---|---|
| `stocks.py` | stock list: identity, process, pairing, main source |
| `sfprofile.py` | reads spektrafilm profile JSON, converts order, units, NaNs |
| `sheets.py` | datasheet parts: facts, MTF, granularity, reciprocity, push, axis fit, stocks built from digitized sheets |
| `estimates.py` | documented estimates (halation, AH density, grain cloud fit, PGI -> RMS, ISO speed point) |
| `interimage.py` | per-stock DIR inter-layer scale (colour rank) and blue-donor split (printing crosstalk) |
| `ca_balance.py` | gray balance of the Crystal Archive B and R highlight curves for the Fuji system (not idempotent: run once on the built file) |
| `dirfit.py` | per-stock DIR fit to the datasheet MTF; CPU copy of the engine's development step; ColorChecker saturation check |
| `build.py` | assembles and writes the stock JSON |
| `build_common.py` | observer, illuminants, densitometers, filters |
| `densitometry.py` | ISO 5-3:1995 Status A / M tables |
| `jsonfmt.py` | stable JSON writer |
| `report.py` | validation report |
| `digitize_bw.py`, `digitize_color.py`, `digitize_print.py` | datasheet digitizers (vector paths or raster traces) |
| `digitized/` | our digitized datasheet tables, format in `digitized/README.md` |

The digitizers read the manufacturer PDFs (not stored here; URLs in each
`digitized/<id>/meta.json`). Re-run one with
`python -I tools/filmdata/digitize_<group>.py <stock_id> <pdf> [--overlay DIR]`
(`digitize_print.py <stock_id> --dl DIR`, `digitize_color.py --pdf-dir DIR <stock_id>`)
and check the overlays by eye. Ilford film spectrograms come from the older
vector sheets: after the stock job run
`digitize_bw.py spectrogram <stock_id> <old pdf>` (writes sensitivity.csv;
the 2018 raster trace stays as sensitivity_raster2018.csv).

`./build.sh test film` parses every file in `data/film/stocks` with
`film.parse_stock` (the strict validator of the app), then checks cross
references (prints, illuminants, densitometers) and the new fields (layers,
log_h_ref_abs on camera stocks, grades on B&W papers, Visual densitometry on
B&W).
