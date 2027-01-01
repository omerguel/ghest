"""Validation report: data/film/REPORT.md.

For each stock JSON: integral Status densities of our spectral model along the
curve (Status M for colour negatives, Status A otherwise; ISO 5-3 tables in
densitometry.py) against the digitized datasheet curves, gray-card density at
log H = 0 against the datasheet aim, sensitivity and dye shape agreement, and
what is measured, digitized or estimated.

Run: /tmp/filmdata_venv/bin/python tools/filmdata/report.py [--plots DIR]
--plots writes PNG overlays (ours vs datasheet) to DIR for visual checks.
"""
import glob
import json
import os
import sys

import numpy as np

import densitometry as dm
import digitized as dg
import sheets
from stocks import BY_ID

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STOCKS = os.path.join(ROOT, "data", "film", "stocks")
WL = dm.WL


def load(path):
    with open(path) as f:
        return json.load(f)


def status_along(s, samples=None):
    st = "M" if s["densitometry"] == "Status_M" else "A"  # Visual: handled below (B&W)
    dye = np.array(s["spectral"]["dye_density"])
    dmin = np.array(s["spectral"]["dmin"])
    smp = np.array(s["curves"]["samples"] if samples is None else samples)
    if s["kind"] in ("BW_Negative", "BW_Paper"):
        dye = dye[1:2]
        smp = smp[1:2]
        spec = dmin[None, :] + smp.T @ dye
        return np.array([sheets.visual_density(x) for x in spec])[None, :].repeat(3, 0), "visual"
    return sheets.status_curves(dye, dmin, smp, st), f"Status {st}"


def axis(s):
    n = len(s["curves"]["samples"][0])
    return s["curves"]["log_h_min"] + s["curves"]["log_h_step"] * np.arange(n)


def ref_of(s):
    """Absolute log H of our 0, as used by the build (parsed from provenance)."""
    m = dg.meta(s["id"])
    r = sheets.datasheet_ref(m)
    notes = s["provenance"]["notes"]
    if r is None and "log H relative to" in notes:
        r = float(notes.split("log H relative to ")[1].split(" ")[0])
    return r


def compare_curves(s, le, dens, tab, ref, chans):
    out = {}
    unshift = BY_ID.get(s["id"], {}).get("unshift", {})
    for c, ch in enumerate(chans):
        key = ch if ch in tab else ("D" if "D" in tab else None)
        if key is None:
            continue
        x, y = dg.series(tab, "log_h", key)
        x = x - ref + unshift.get(ch, 0.0)
        inside = (x >= le[0]) & (x <= le[-1])
        x, y = x[inside], y[inside]
        yi = np.interp(x, le, dens[c])
        straight = (y > np.min(y) + 0.15) & (y < np.max(y) - 0.15)
        e = yi - y
        out[ch] = (float(np.mean(np.abs(e[straight]))) if straight.any() else np.nan,
                   float(np.max(np.abs(e))) if len(e) else np.nan)
    return out


def iso_range(logh, d, lo=0.04, hi_frac=0.9):
    """ISO paper range R: 100 x log H span from Dmin + 0.04 to Dmin + 0.9 (Dmax - Dmin)."""
    dmin, dmax = float(np.min(d)), float(np.max(d))
    o = np.argsort(d)
    a = np.interp(dmin + lo, d[o], logh[o])
    b = np.interp(dmin + hi_frac * (dmax - dmin), d[o], logh[o])
    return 100.0 * (b - a)


def print_shifts(s):
    """Per-layer log H offsets the build kept for a print material (from provenance), or None."""
    import re
    m = re.search(r"filtration of the sheet, B,G,R \[([^\]]*)\]", s["provenance"]["notes"])
    return np.array([float(v) for v in m.group(1).split(",")]) if m else None


def spectral_shape_err(ours, tab, col, log=True):
    if tab is None or col not in tab:
        return None
    x, y = dg.series(tab, "nm", col)
    yi = np.interp(x, WL, ours)
    d = yi - y
    if log:
        d = d - np.median(d)  # absolute level of log sensitivity is free (engine normalizes)
    return float(np.sqrt(np.mean(d ** 2)))


def main(argv):
    plots = None
    if "--plots" in argv:
        plots = argv[argv.index("--plots") + 1]
        os.makedirs(plots, exist_ok=True)
    rows, details, dir_rows = [], [], []
    for path in sorted(glob.glob(os.path.join(STOCKS, "*.json"))):
        s = load(path)
        sid = s["id"]
        cfg = BY_ID.get(sid, {})
        dsid = sid if dg.has(sid) else cfg.get("derived_from", sid)
        m = dg.meta(dsid)
        le = axis(s)
        dens, dname = status_along(s)
        grade = s["provenance"]["notes"].split("quality: ")[1].split(" ")[0]
        lines = [f"### {s['name']} (`{sid}`)", ""]
        lines.append(f"- Quality: **{grade}**. Sources: " + "; ".join(s["provenance"]["source_urls"]) + ".")
        g0 = [float(np.interp(0.0, le, dens[c])) for c in range(3)]
        lines.append(f"- Our {dname} density at log H = 0 (B, G, R): {g0[0]:.2f} / {g0[1]:.2f} / {g0[2]:.2f}.")
        gray_ok = ""
        facts = (m.get("facts") or {}) if m else {}
        aim = facts.get("gray_card_density")
        tab0 = dg.table(dsid, "curves.csv") if m else None
        ref0 = sheets.datasheet_ref(m)
        if isinstance(aim, list) and len(aim) == 2 and s["kind"] == "Negative":
            ok = aim[0] - 0.02 <= g0[2] <= aim[1] + 0.02
            gray_ok = "ok" if ok else "off"
            txt = f"- Gray card (datasheet aim R {aim[0]:.2f}-{aim[1]:.2f} Status M): ours R {g0[2]:.2f} -> **{gray_ok}**"
            if tab0 is not None and ref0 is not None and "R" in tab0:
                sheet_r = float(np.interp(ref0, *dg.series(tab0, "log_h", "R")))
                txt += f"; the datasheet curve itself reads R {sheet_r:.2f} at its Log H Ref"
                gray_ok += f" (sheet {sheet_r:.2f})"
            lines.append(txt + ".")
        for i, p in enumerate(s["push_pull"]):
            if p["samples"] and p["samples"][0] and s["kind"] == "Negative":
                dp, _ = status_along(s, p["samples"])
                gp = float(np.interp(-0.30103 * p["stops"], le, dp[2]))
                pa = ((facts.get("push") or {}).get(f"curves_push{int(p['stops'])}.csv") or {}).get("gray_card_density")
                txt = f"- Push {p['stops']:+g}: gray card exposed at EI x{2 ** p['stops']:g} (log H {-0.301 * p['stops']:+.2f}) reads R {gp:.2f}"
                if pa:
                    txt += f" (aim {pa[0]:.2f}-{pa[1]:.2f}: {'ok' if pa[0] - 0.02 <= gp <= pa[1] + 0.02 else 'off'})"
                tp = dg.table(dsid, f"curves_push{int(p['stops'])}.csv")
                if tp is not None and ref0 is not None:
                    txt += f"; datasheet push curve there: R {float(np.interp(ref0 - 0.30103 * p['stops'], *dg.series(tp, 'log_h', 'R'))):.2f}"
                lines.append(txt + ".")
        cmp_txt = "-"
        tab = dg.table(dsid, "curves.csv") if m else None
        ref = ref_of(s) if tab is not None else None
        if tab is not None and ref is None and s["kind"] not in ("BW_Paper",):
            # no Log H Ref: align by the best shift and report it
            dd = dens if s["kind"] != "BW_Negative" else dens
            sh, rms = sheets.best_shift(le, dd, tab, 0.0, chans="BGR" if "B" in tab else "D", window=3.5)
            ref = sh
            lines.append(f"- No datasheet Log H Ref: best alignment of the datasheet x axis is log H_sheet = ours {ref:+.3f} (rms {rms:.3f}).")
        if tab is not None and ref is not None:
            chans = "BGR" if "B" in tab else "DDD"
            c = compare_curves(s, le, dens, tab, ref, chans)
            parts = [f"{k} {v[0]:.3f}/{v[1]:.3f}" for k, v in c.items()]
            cmp_txt = ", ".join(parts)
            lines.append(f"- Curves vs datasheet ({dname}; mean abs error on the straight part / max abs error): {cmp_txt}.")
            shifts = print_shifts(s)
            if s["kind"] in ("Print_Film", "Paper") and "B" in tab and shifts is not None:
                # the sheet strip: one exposure x, layer i at log H x - ref - shift_i (printer filtration)
                x = np.arange(le[0] + ref + shifts.max(), le[-1] + ref + shifts.min(), 0.01)
                amt = np.array([np.interp(x - ref - shifts[i], le, np.array(s["curves"]["samples"][i])) for i in range(3)])
                dd = sheets.status_curves(np.array(s["spectral"]["dye_density"]), np.array(s["spectral"]["dmin"]), amt, "A")
                shp = []
                for ci, ch in enumerate("BGR"):
                    xx, yy = dg.series(tab, "log_h", ch)
                    e = np.interp(xx, x, dd[ci]) - yy
                    st_ = (yy > yy.min() + 0.15) & (yy < yy.max() - 0.15)
                    shp.append(f"{ch} {np.mean(np.abs(e[st_])):.3f}/{np.max(np.abs(e)):.3f}")
                shape_txt = ", ".join(shp)
                lines.append(f"- Sheet strip with per-layer log H offsets (printer filtration; B,G,R "
                             f"{', '.join(f'{v:+.2f}' for v in shifts)}): {shape_txt}.")
                cmp_txt += f"; with filtration offsets: {shape_txt}"
            elif s["kind"] in ("Print_Film", "Paper") and "B" in tab and cfg.get("source", "").startswith("sf:"):
                # per-layer log H offsets are printer filtration; compare shapes
                shp, offs = [], []
                for ci, ch in enumerate("BGR"):
                    sh, _ = sheets.best_shift(le, dens[ci:ci + 1], {"log_h": tab["log_h"], ch: tab[ch]}, ref, chans=ch, window=1.5)
                    cc = compare_curves(s, le + sh, dens[ci:ci + 1], {"log_h": tab["log_h"], ch: tab[ch]}, ref, ch)
                    v = list(cc.values())[0] if cc else (np.nan, np.nan)
                    shp.append(f"{ch} {v[0]:.3f}/{v[1]:.3f}")
                    offs.append(f"{ch} {sh:+.2f}")
                shape_txt = ", ".join(shp)
                lines.append(f"- Shape after a per-layer log H offset (filtration; offsets {', '.join(offs)}): {shape_txt}.")
                cmp_txt += f"; shape: {shape_txt}"
            if plots:
                plot(plots, s, le, dens, tab, ref, dname)
        sens = dg.table(dsid, "sensitivity.csv") if m else None
        if sens is not None:
            ls = s["spectral"]["log_sensitivity"]
            errs = {ch: spectral_shape_err(ls[i], sens, ch) for i, ch in enumerate("BGR")}
            errs = {k: v for k, v in errs.items() if v is not None}
            if errs:
                lines.append("- Spectral sensitivity shape vs datasheet (rms log10, level removed): "
                             + ", ".join(f"{k} {v:.2f}" for k, v in errs.items()) + ".")
        dye = dg.table(dsid, "dye.csv") if m else None
        if dye is not None:
            sp = s["spectral"]
            parts = []
            for col, ours in (("midscale", sp["midscale_neutral"]), ("dmin", sp["dmin"])):
                e = spectral_shape_err(ours, dye, col, log=False)
                if e is not None:
                    parts.append(f"{col} {e:.3f} D")
            if parts:
                lines.append("- Spectral density vs datasheet (rms): " + ", ".join(parts) + ".")
        if s.get("log_h_ref_source"):
            lines.append(f"- Normal exposure (log H 0) = {s['log_h_ref_abs']:+.3f} log10 lux·s ({s['log_h_ref_source']}).")
        for g in s.get("grades", []):
            gl = g["log_h_min"] + g["log_h_step"] * np.arange(len(g["samples"]))
            vd = np.array([sheets.visual_density(np.array(s["spectral"]["dmin"]) + v * np.array(s["spectral"]["dye_density"][1]))
                           for v in g["samples"]])
            r_read = iso_range(gl, vd)
            key = "00" if g["grade"] == -0.5 else f"{g['grade']:g}"
            lines.append(f"- Grade {key}: ISO P {g['iso_p']:g}, ISO R {g['iso_r']:g} (datasheet); our curve: R {r_read:.0f}, "
                         f"Dmax {vd.max():.2f}.")
        d = s["dir"]
        if any(any(abs(v) > 0 for v in row) for row in d["matrix"]):
            lines.append(f"- DIR: radius {d['radius_um']:g} um, matrix rows (donor B, G, R) "
                         + "; ".join(", ".join(f"{v:.3f}" for v in row) for row in d["matrix"])
                         + f". Halation amount {s['halation']['amount']:.3g} (AH '{s['base']['antihalation']}' "
                         f"{s['base']['ah_density']:g}, base {s['base']['thickness_um']:g} um). Grain clouds mid "
                         + ", ".join(f"{row[1]:.2f}" for row in s["grain"]["cloud_um"]) + " um.")
        lines.append(f"- MTF points {len(s['mtf']['freq_cpmm'])}, granularity: "
                     + (f"{len(s['granularity']['rms48_density'])} RMS rows" if s['granularity']['rms48_density'] else f"RMS {s['granularity']['rms48_at_1']:g} at D=1")
                     + (f", PGI {s['granularity']['pgi']:g}" if s['granularity']['pgi'] else "")
                     + f", reciprocity rows {len(s['reciprocity'])}, push rows {len(s['push_pull'])}.")
        est_parts = [p.split(":")[0] for p in s["provenance"]["notes"].split(". ") if "estimated" in p]
        lines.append("- Estimated parts: " + (", ".join(sorted(set(est_parts))) or "none") + ".")
        lines.append("")
        details.append("\n".join(lines))
        rows.append((sid, s["kind"], grade, gray_ok or "-", cmp_txt))
        if s["kind"] in ("Negative", "Reversal"):
            import dirfit
            gain, chroma = dirfit.saturation_gain(s, np.array(s["dir"]["matrix"]).T)
            a = [p_ for p_ in s["provenance"]["notes"].split(". ") if "self-inhibition at mid-gray a" in p_]
            a = a[0].split("self-inhibition at mid-gray a ")[1].split(";")[0] if a else "-"
            dir_rows.append((s["kind"], sid, a, s["dir"]["radius_um"], chroma, gain))

    out = [HEADER, "| Stock | Kind | Grade | Gray card | Curves vs sheet (mean/max abs, D) |", "|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| `{r[0]}` | {r[1]} | {r[2]} | {r[3]} | {r[4]} |")
    out += ["", "## DIR fit and interimage saturation", "", DIR_TEXT, "",
            "| Stock | Self-inhibition a (B, G, R) | Sigma um | Saturation gain | Chroma | Maker's claim |",
            "|---|---|---|---|---|---|"]
    for row in sorted(dir_rows, key=lambda r: (r[0], -r[4])):
        out.append(f"| `{row[1]}` | {row[2]} | {row[3]:g} | {row[5]:.2f} | {row[4]:.3f} | {CLAIMS.get(row[1], '-')} |")
    out += ["", "## Per stock", ""] + details + [GAPS]
    with open(os.path.join(ROOT, "data", "film", "REPORT.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote data/film/REPORT.md")


def plot(d, s, le, dens, tab, ref, dname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    cols = {"B": "tab:blue", "G": "tab:green", "R": "tab:red", "D": "k"}
    for c, ch in enumerate("BGR"):
        ax.plot(le, dens[c], color=cols[ch], lw=1)
    unshift = BY_ID.get(s["id"], {}).get("unshift", {})
    for ch in ("B", "G", "R", "D"):
        if ch in tab:
            x, y = dg.series(tab, "log_h", ch)
            ax.plot(x - ref + unshift.get(ch, 0.0), y, ".", ms=2, color=cols[ch])
    ax.set_title(f"{s['id']} ({dname}); lines ours, dots datasheet")
    ax.set_xlabel("log H relative to normal exposure")
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(d, s["id"] + ".png"), dpi=110, bbox_inches="tight")
    plt.close(fig)


DIR_TEXT = """Fitted per stock to the datasheet MTF (tools/filmdata/dirfit.py, README
"Estimates"). Saturation gain = chroma of the Status densities of the 18
ColorChecker colour patches (BabelColor average, balance light) with the
fitted DIR / without DIR, uniform patches; chroma = with DIR. The ranking
was not tuned; it is compared with the makers' words (Kodak and Fujifilm
sheets and product pages)."""

CLAIMS = {
    "kodak_ektar_100": "high saturation, ultra-vivid colour",
    "kodak_portra_160": "smooth, natural skin tones",
    "kodak_portra_400": "exceptional colour saturation (natural skin)",
    "kodak_portra_800": "balanced colour saturation",
    "kodak_portra_400nc": "natural colour (NC)",
    "kodak_portra_400vc": "vivid colour (VC)",
    "kodak_gold_200": "saturated colours",
    "kodak_ultramax_400": "vivid, saturated colours",
    "fujifilm_pro_400h": "4th colour layer, optimized interlayer effect",
    "fujifilm_pro_160ns": "4th colour layer, natural",
    "fujifilm_superia_xtra_400": "vivid colour",
    "fujifilm_c200": "natural, vivid colour",
    "fujifilm_velvia_50": "highest colour saturation",
    "fujifilm_provia_100f": "natural colour",
    "kodak_ektachrome_e100": "neutral colour, low contrast",
    "kodak_kodachrome_64": "reproduces subtle colour naturally (no couplers: first-developer interimage only)",
}

HEADER = """# Film stock data: validation report

Generated by `tools/filmdata/report.py`. Do not edit by hand.

Method: for each stock, our spectral model (curve samples x peak-normalized
dyes + dmin) is read with ISO 5-3 Status M (colour negatives) or Status A
(reversal, print film, paper) responsivities, or a CIE y visual weighting for
B&W, and compared with our digitized datasheet curves. Log H = 0 is the normal
exposure of a mid-gray card (datasheet Log H Ref when printed). Status A/M
here are the ISO 5-3:1995 tables, not the manufacturer's densitometer, so
offsets of a few hundredths are expected.

Quality grades:

- **A**: manufacturer data for spectral sensitivity, dyes and curves (via the
  spektrafilm profiles, which are processed datasheet data) plus datasheet MTF
  and granularity.
- **B**: datasheet data with some parts digitized from raster plots or missing
  (MTF or granularity copied or estimated), or curves digitized by us.
- **C**: large parts estimated (no published spectral data or curves).

## Summary
"""

GAPS = """## Datasheet discrepancies: resolutions

- Fujifilm negatives (C200, Superia X-TRA 400, Pro 400H): two separate
  causes. (1) The sheets' spectral D-min plot reads 0.03-0.14 D (Status M)
  above the toe of their own characteristic curves, nearly the same in B, G
  and R (a neutral calibration offset between the two plots, not a
  densitometer-band difference; a curve below its own D-min is impossible
  under one densitometer). The curves agree with Fuji's Status M gray-card
  aim, so the curves win: dmin and midscale were lowered. (2) The spektrafilm
  curves place B and R up to 0.3 log H from the sheet (Pro 400H: different
  slope). All colour camera stocks now take their curve shape from the
  digitized sheet (dye amounts re-solved; max error < 0.06 D).
- Portra 400: the gray-card aim (R 0.77-0.87 Status M) is 0.02 below the
  sheet's own curve at Log H Ref (0.89). The characteristic curve wins (it
  is the measured sensitometry; the aim is a field guide that includes meter
  and flare practice). Ektar 100: same case (curve 0.93 vs aim 0.77-0.87).
- Portra 800 push 2: all three plots share Log H Ref -1.74 and one x axis;
  a gray card exposed at EI 3200 reads R 0.82 on the sheet's own push-2
  curve, the aim says 0.95-1.15 (push 1: 0.89 vs 0.85-1.05, ok). The aims
  rise 0.1 D per stop, the curves do not. The curves win; the push-2 aim
  would need about +0.2 log H (2/3 stop) more exposure than EI 3200 gives.
- Kodak 2393: the 1998 brochure (VISPREM) and the H-1-2393t technical sheet
  give the same curves (traced independently, max difference 0.001 D). The
  0.3-0.5 D differences were in the spektrafilm profile, not in our
  tracing. Print films and papers (2383, 2393, Ektacolor Edge, Endura) now
  take their curve shape from the sheet, each layer at its own log H
  (printer filtration); Ektacolor Edge's shoulder is now the sheet's
  (0.2-0.3 D lower than the profile).
- Kodak Vision3: the sheets print a "Camera Stops" scale whose 0 is the
  normal exposure; it is now the log H reference (it moves 0 by -0.02 to
  +0.2 log H against spektrafilm's mid-gray anchor).

## Known gaps (all stocks)

- DIR matrices are fitted to the datasheet MTF bump only (dirfit.py); the
  interlayer structure is spektrafilm's default coupler matrix. No per-stock
  interimage measurement (ColorChecker shots) exists. Kodak Gold 200 and
  UltraMax 400 have no MTF on their sheets: their MTF and DIR are Portra
  400's. Kodachrome has no couplers: its fit stands for first-developer
  effects.
- Halation: no published halation PSF or intensity for any stock; amounts,
  antihalation densities and colour shares are estimates (README).
- Kodak still negatives publish Print Grain Index only; RMS is mapped from
  PGI (log scale, anchor PGI 25 = RMS 3). Ilford HP5 Plus, Delta 3200 and
  XP2 Super publish neither RMS nor MTF: RMS from related Kodak stocks
  (sqrt ISO), MTF copied from Tri-X.
- Ilford wedge spectrograms have no y scale: read as log sensitivity with
  1.0 = 2 log10 units (assumed), source spectrum (2850 K) removed.
- B&W silver spectral density and paper base tint are estimated shapes.
- Vision3 base thickness (135 um) is from a secondary source; no Vision3
  sheet prints it.
- Eterna-CP 3513DI: spectral sensitivity and dyes from the 2005 KB-505E
  brochure (no D-min curve: estimated base + residual dyes); no MTF or
  granularity for this stock (MTF copied from 2383).
- Ilford Multigrade RC Deluxe: the 2020 sheet draws the grade curves together
  below D 0.9, so all grades share one toe. Grades are placed by their ISO P
  speeds.
- No push curves for E-6 stocks (E100 push 1 = 8 min first developer only).
- Reciprocity rows for Ilford stocks are computed from the sheet formula
  (Ta = Tm^1.31, 1.33 for Delta 3200).

## Stocks not added

- Kodak ColorPlus 200: no Kodak datasheet found (kodak.com,
  kodakprofessional.com, 125px.com archive; E-7024 is UltraMax 800).
- Fujifilm Instax: only a 2000 Instax Wide sheet exists (characteristic
  curves, relative spectral sensitivity, peak-normalized reflection dye
  densities); no D-min / neutral, MTF, granularity or reciprocity, and no
  Instax Mini sheet. It is a reflection positive, which the engine has no
  kind for.
- Polaroid (600, SX-70, current Polaroid B.V. films): Polaroid Corp sheets
  (1999-2003) give H&D curves, spectral sensitivity and MTF but no dye
  densities, base data or granularity; Polaroid B.V. publishes no
  sensitometry.
"""

if __name__ == "__main__":
    main(sys.argv[1:])
