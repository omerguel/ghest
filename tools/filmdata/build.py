"""Builds data/film/stocks/*.json from spektrafilm profiles, our digitized
datasheet tables and documented estimates.

Run: /tmp/filmdata_venv/bin/python tools/filmdata/build.py [stock_id ...]
Conventions: data/film/README.md. Requirements: tools/filmdata/requirements.txt.
"""
import math
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

import densitometry
import digitized as dg
import dirfit
import interimage
import estimates as est
import sfprofile
import sheets
from jsonfmt import dump_json, r
from stocks import BY_ID, STOCKS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "data", "film", "stocks")
WL = densitometry.WL
DATE = "2026-10-23"
LOG_H_STEP = 0.025


def resample(x, y, grid):
    """PCHIP inside the data, constant outside."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    f = PchipInterpolator(x, y, extrapolate=False)
    out = f(np.clip(grid, x[0], x[-1]))
    return out


def grid_for(x0, x1):
    n = int(round((x1 - x0) / LOG_H_STEP)) + 1
    return x0 + LOG_H_STEP * np.arange(n)


class Build:
    def __init__(self, cfg):
        self.cfg = cfg
        self.notes = []
        self.urls = []
        self.grades = {}  # part -> A/B/C
        self.licence_sf = False
        self.ref_abs = None  # (absolute log10 lux·s of our log H 0, source)
        self.paper_grades = []  # B&W paper grade rows

    def note(self, s):
        self.notes.append(s)


def from_spektrafilm(b, prof):
    p = sfprofile.load(prof)
    b.licence_sf = True
    b.urls.append(f"{sfprofile.SF_REPO} (profile {prof}.json, commit {sfprofile.SF_COMMIT[:7]})")
    nan = {k: v for k, v in p["nan_counts"].items() if v}
    b.note(
        f"spectral, curves, sublayers, curve model: spektrafilm profile {prof} v{p['metadata'].get('version')} "
        f"(CC BY-SA 4.0, Andrea Volpato). Changes: B,G,R / Y,M,C order; dyes peak-normalized and curves, sublayers "
        f"and model amplitudes multiplied by the dye peaks {np.round(p['dye_peak'], 4).tolist()} (Y,M,C); "
        f"curves resampled from 256 samples to a {LOG_H_STEP} log H grid (PCHIP); NaN spectral samples filled "
        f"({nan}; edge hold, dye tails faded to 0 over 40 nm); model sigmas negative for positive stocks; "
        f"hanatos2025 adaptation data dropped")
    sid = b.cfg["id"] if dg.has(b.cfg["id"]) else b.cfg.get("derived_from", b.cfg["id"])
    shift, rms = sheets.sf_axis_shift(sid, p, b.cfg["kind"])
    if rms is not None:
        m = dg.meta(sid)
        what = "Log H Ref" if sheets._num(m.get("log_h_ref")) is not None else "0 of the 'Camera Stops' scale"
        b.note(f"log H axis shifted by {shift:+.4f} so that 0 = the datasheet {what} (fit of our Status densities "
               f"to the digitized datasheet curves, rms {rms:.3f} D)")
        b.ref_abs = (sheets.datasheet_ref(m), "datasheet")
        if b.cfg.get("derived_from") and b.cfg["iso"] != BY_ID[b.cfg["derived_from"]]["iso"]:
            d = math.log10(b.cfg["iso"] / BY_ID[b.cfg["derived_from"]]["iso"])
            b.ref_abs = (b.ref_abs[0] - d, "datasheet")
            b.note(f"log_h_ref_abs: {b.cfg['derived_from']} reference minus log10({b.cfg['iso']:g} / "
                   f"{BY_ID[b.cfg['derived_from']]['iso']:g}) = {d:.3f}: gray metered at the box EI lands on curve 0 "
                   f"(the same assumption as the unchanged curves)")
    else:
        b.note("log H axis: spektrafilm's (0 = mid-gray normal exposure); no datasheet Log H Ref to check")
    le = p["log_h"] + shift
    grid = grid_for(-3.0, 4.0)
    curves = [resample(le, c, grid) for c in p["curves"]]
    sub = [[resample(le, s, grid) for s in layer] for layer in p["sublayers"]]
    p["model"]["centers"] = p["model"]["centers"] + shift
    ls, change = sheets.splice_sensitivity(p["log_sensitivity"], b.cfg["id"])
    if change is not None:
        b.note(f"log_sensitivity: replaced inside the plotted range by our vector extraction of the datasheet curve "
               f"(level matched to the profile, profile tails kept; max rms change {change:.3f} log10)")
    spectral = {
        "log_sensitivity": ls,
        "sensitivity_density_ref": p["sensitivity_density_ref"],
        "dye_density": p["dye"],
        "dmin": p["dmin"],
        "midscale_neutral": p["midscale"],
        "masking_mode": "negative_lobes" if (p["dye"].min() < -1e-4 and b.cfg["kind"] == "Negative") else "",
    }
    curves_out = {
        "log_h_min": float(grid[0]),
        "log_h_step": LOG_H_STEP,
        "dmin_included": False,
        "samples": curves,
        "model": {"type": "cdf3", **p["model"]},
        "sublayers": sub,
    }
    return p, spectral, curves_out, grid


def push_rows_spektrafilm(b, cfg, base_grid):
    rows = []
    for stops, src in cfg.get("push", []):
        prof = src.split(":", 1)[1]
        p = sfprofile.load(prof)
        shift, how = sheets.push_axis_shift(cfg["id"], stops, p)
        x = p["log_h"] + shift
        g, t, fo = sheets.fit_push_morph()[stops] if cfg["id"] == "kodak_portra_800" else (0.0, 0.0, 0.0)
        rows.append({
            "stops": float(stops),
            "samples": [resample(x, c, base_grid) for c in p["curves"]],
            "gamma": g, "toe_shift": t, "fog": fo,
        })
        b.urls.append(f"{sfprofile.SF_REPO} (profile {prof}.json)")
        b.note(f"push {stops:+g}: full curves from spektrafilm {prof}, same unit changes; log H axis shift {shift:+.3f} ({how})")
    return rows


def build_stock(cfg):
    b = Build(cfg)
    kind = cfg["kind"]
    src = cfg["source"]
    meta = dg.meta(cfg["id"])
    if cfg.get("derived_from"):
        meta = meta or dg.meta(cfg["derived_from"])

    if src.startswith("sf:"):
        prof, spectral, curves, grid = from_spektrafilm(b, src[3:])
        if cfg.get("dmin_to_toe"):
            sheets.dmin_to_sheet_toe(b, cfg["id"], spectral, "A" if kind == "Reversal" else "M")
        dye_peak = prof["dye_peak"]
        push = push_rows_spektrafilm(b, cfg, grid)
        b.grades["spectral"] = "A"
        b.grades["curves"] = "A"
    else:
        res = sheets.build_from_sheet(b, cfg)
        if res is None:
            return None
        spectral, curves, push, dye_peak = res

    # facts from the digitized datasheet (also for spektrafilm stocks)
    sid = cfg["id"] if dg.has(cfg["id"]) else cfg.get("derived_from", cfg["id"])
    facts = dg.facts(sid)
    for d in meta.get("documents", []) if meta else []:
        u = d.get("url")
        if u and u not in b.urls:
            b.urls.append(u)

    base = sheets.base_from_facts(b, cfg, facts)
    gran = sheets.granularity(b, cfg, sid, facts)
    mtf = sheets.mtf(b, cfg, sid)
    recip = sheets.reciprocity(b, cfg, facts)
    if not push:
        push = sheets.push_rows_generic(b, cfg, sid, curves)

    if kind in ("Negative", "Reversal"):
        dir_, n = est.dir_colour(dye_peak)
    elif kind == "BW_Negative":
        dir_, n = est.dir_none("silver B&W film, no DIR couplers; adjacency is a spatial-pass parameter")
    else:
        dir_, n = est.dir_none("print material, no interimage model")
    b.note(n)

    rms_layers = sheets.rms_at_1_per_layer(gran)
    if rms_layers is not None:
        st = "V" if kind in ("BW_Negative", "BW_Paper") else ("M" if cfg["densitometry"] == "Status_M" else "A")
        cloud, n = est.grain_fit(gran, curves, spectral["dye_density"], spectral["dmin"], st,
                                 chromogenic=(cfg["process"] != "BW"), mtf=mtf)
        b.note(n)
    else:
        cloud = [[0.0] * 3 for _ in range(3)]
        b.note("grain.cloud_um: no granularity data; zeros (engine default)")
    hal, n = est.halation(kind, base["antihalation"], base["ah_density"])
    b.note(n)

    if cfg.get("derived_from"):
        b.note(f"derived from {cfg['derived_from']}: same emulsion data; rem-jet removed (antihalation none), "
               f"rated EI {cfg['iso']} in C-41 (CineStill box speed). C-41 instead of ECN-2 changes contrast a little; "
               f"curves are not corrected for this (no published data)")
        b.grades["base"] = "C"

    if b.ref_abs is None:
        ref, rms = sheets.sheet_axis_ref(sid, kind, spectral["dye_density"], spectral["dmin"], curves["samples"],
                                         curves["log_h_min"], curves["log_h_step"])
        if ref is not None:
            b.ref_abs = (ref, "sheet_axis")
            b.note(f"log_h_ref_abs {ref:+.3f}: absolute log H of our 0 from the best fit of our densities to the "
                   f"datasheet curves on their lux-s axis (rms {rms:.3f} D)")
    if (src.startswith("sf:") and b.ref_abs is not None
            and dg.table(sid, "curves.csv") is not None and sheets.axis_is_absolute(dg.meta(sid))):
        sheets.fit_curves_to_sheet(b, sid, kind, spectral, curves, b.ref_abs[0],
                                   per_layer_shift=kind in ("Print_Film", "Paper"))
    ref_abs, ref_src = b.ref_abs if b.ref_abs is not None else (0.0, "")

    # log sensitivity: floor 10 log10 units under the peak (far tails carry no exposure)
    ls_out = np.array(spectral["log_sensitivity"], dtype=float)
    ls_out = np.maximum(ls_out, ls_out.max(axis=1, keepdims=True) - 10.0)

    bw = kind in ("BW_Negative", "BW_Paper")
    grade = sheets.overall_grade(b)
    stock = {
        "id": cfg["id"],
        "name": cfg["name"],
        "maker": cfg["maker"],
        "kind": kind,
        "process": cfg["process"],
        "iso": float(cfg["iso"]),
        "balance_illuminant": cfg["balance_illuminant"],
        "viewing_illuminant": cfg["viewing_illuminant"],
        "densitometry": cfg["densitometry"],
        "layers": 1 if bw else 3,
        "log_h_ref_abs": r(ref_abs, 3),
        "log_h_ref_source": ref_src,
        "default_print": cfg["default_print"],
        "base": {
            "thickness_um": r(base["thickness_um"], 1),
            "refractive_index": r(base["refractive_index"], 3),
            "antihalation": base["antihalation"],
            "ah_density": r(base["ah_density"], 2),
        },
        "spectral": {
            "log_sensitivity": [r(x, 4) for x in ls_out],
            "sensitivity_density_ref": r(spectral["sensitivity_density_ref"], 2),
            "dye_density": [r(x, 4) for x in spectral["dye_density"]],
            "dmin": r(spectral["dmin"], 4),
            "midscale_neutral": r(spectral["midscale_neutral"], 4),
            "masking_mode": spectral["masking_mode"],
        },
        "curves": {
            "log_h_min": r(curves["log_h_min"], 3),
            "log_h_step": r(curves["log_h_step"], 3),
            "dmin_included": curves["dmin_included"],
            "samples": [r(x, 4) for x in curves["samples"]],
            "model": {
                "type": curves["model"]["type"],
                "centers": [r(x, 4) for x in curves["model"]["centers"]],
                "sigmas": [r(x, 4) for x in curves["model"]["sigmas"]],
                "amplitudes": [r(x, 4) for x in curves["model"]["amplitudes"]],
            },
            "sublayers": [[r(s, 4) for s in layer] for layer in curves["sublayers"]],
        },
        "push_pull": [
            {
                "stops": r(p["stops"], 2),
                "samples": [r(x, 4) for x in p["samples"]] if p.get("samples") is not None else [[], [], []],
                "gamma": r(p["gamma"], 3),
                "toe_shift": r(p["toe_shift"], 3),
                "fog": r(p["fog"], 3),
            }
            for p in push
        ],
        "grades": [
            {
                "grade": r(g["grade"], 2),
                "iso_p": r(g["iso_p"], 1),
                "iso_r": r(g["iso_r"], 1),
                "log_h_min": r(g["log_h_min"], 3),
                "log_h_step": r(g["log_h_step"], 3),
                "samples": r(g["samples"], 4),
            }
            for g in b.paper_grades
        ],
        "granularity": {
            "rms48_density": r(gran["rms48_density"], 2),
            "rms48": [r(x, 2) for x in gran["rms48"]],
            "rms48_at_1": r(gran["rms48_at_1"], 2),
            "pgi": r(gran["pgi"], 1),
        },
        "mtf": {
            "freq_cpmm": r(mtf["freq_cpmm"], 2),
            "response": [r(x, 3) for x in mtf["response"]],
        },
        "reciprocity": [{"t_s": r(x["t_s"], 7), "dlog_h": r(x["dlog_h"], 3)} for x in recip],
        "dir": {
            "matrix": [r(x, 4) for x in dir_["matrix"]],
            "radius_um": r(dir_["radius_um"], 1),
            "tail_um": r(dir_["tail_um"], 1),
            "tail_weight": r(dir_["tail_weight"], 3),
        },
        "grain": {
            "cloud_um": [r(x, 3) for x in cloud],
            "clumping": r(0.0, 2),
            "seed": 0,
        },
        "halation": {"color": r(hal["color"], 2), "amount": r(hal["amount"], 7)},
        "provenance": {
            "source_urls": b.urls,
            "digitized_by": "tools/filmdata (build.py, digitize_*.py)",
            "date": DATE,
            "licence": (
                "CC BY-SA 4.0. Contains data derived from spektrafilm profiles by Andrea Volpato "
                "(https://github.com/andreavolpato/spektrafilm), modified as noted. See data/film/LICENSE-CC-BY-SA-4.0.md and NOTICE."
                if b.licence_sf else
                "Our own digitization of manufacturer datasheets (facts) and our estimates. No third-party data files."
            ),
            "notes": f"quality: {grade} ({sheets.grade_text(b)}). " + ". ".join(b.notes) + ".",
        },
    }
    if not stock["push_pull"]:
        stock["push_pull"] = []
    if kind in ("Negative", "Reversal"):
        m0 = np.asarray(dir_["matrix"], float)
        if sid in COLOUR_TARGET_DIR:
            m0 = np.asarray(COLOUR_TARGET_DIR[sid][0])
            b.note(COLOUR_TARGET_DIR[sid][1])
        elif cfg["process"] == "K14":
            m0 = np.diag(np.diag(m0))
            b.note("dir: Process K-14 adds the dyes in processing; the film has no couplers, so no DIR couplers. Only "
                   "the self terms of the start matrix are kept (interlayer terms 0): the fit stands for the "
                   "first-developer adjacency that the MTF bump shows")
        fit_dir(stock, m0, b)
        stock["provenance"]["notes"] = f"quality: {grade} ({sheets.grade_text(b)}). " + ". ".join(b.notes) + "."
    return stock, grade, b


# Slide interimage shapes fitted on the light table to a colour target with
# `./build/rbw dirfit <stock> <chroma>` (tools/film_analysis/reversal_bw of the Odin version,
# 2026-10-24): six interlayer terms free, self terms set so that the mid-gray
# self-inhibition of the MTF fit is kept; ColorChecker + landscape patches
# through the engine (natural reflectance prior, neutral gray scale, Viewing).
# Donor rows B, G, R; receiver columns. The MTF fit below then scales the
# receiver columns (about 1). [I]
COLOUR_TARGET_DIR = {
    "kodak_kodachrome_64": (
        [[0.0, 0.1749, 0.0], [0.1848, 0.0, 0.1136], [0.0751, 0.15, 0.1557]],
        "dir: Process K-14 adds the dyes in processing, so there are no DIR couplers; the interimage comes from "
        "the first (B&W) developer, which develops all three layers and exchanges iodide / inhibitor between "
        "them. Start matrix = interlayer shape fitted on the light table to a colour target (rbw dirfit "
        "kodak_kodachrome_64 1.2, SKYW=8: ColorChecker chroma x0.72 -> x1.10, blue sky hue -8 -> -5 deg); "
        "the self-only matrix of earlier versions had no interimage at all [I]",
    ),
    "fujifilm_velvia_50": (
        [[0.1039, 0.1747, 0.0], [0.1582, 0.0, 0.2634], [0.0411, 0.1061, 0.0]],
        "dir: start matrix = interlayer shape fitted on the light table to a colour target (rbw dirfit "
        "fujifilm_velvia_50 1.35, GREENW=400, greens keep their hue: ColorChecker chroma x1.10 -> x1.15, greens "
        "x1.15 -> x1.21 at hue -19 -> -11 deg, reds x1.36 -> x1.37; Velvia's signature is greens near the reds' "
        "boost) [I]",
    ),
}


def fit_dir(stock, m0, b):
    """Per-stock DIR from the datasheet MTF (tools/filmdata/dirfit.py)."""
    res = dirfit.fit_stock(stock, m0)
    if res is None:
        b.note("dir: no MTF to fit; start matrix kept (estimated)")
        return
    m, r_um, info = res
    sg0, _ = dirfit.saturation_gain(stock, np.asarray(m0).T)
    sg, chroma = dirfit.saturation_gain(stock, m.T)
    stock["dir"]["matrix"] = [r(x, 4) for x in m]
    stock["dir"]["radius_um"] = r(r_um, 1)
    copied = "copied from" in " ".join(n for n in b.notes if n.startswith("mtf"))
    b.notes = [n for n in b.notes if not n.startswith("dir: estimated. Start values")]
    start = "the colour-target shape above" if stock["id"] in COLOUR_TARGET_DIR else "spektrafilm default couplers (per donor dye peak)"
    b.note(f"dir: fitted to the {'copied (estimated) ' if copied else ''}datasheet MTF (dirfit.py): start matrix = "
           f"{start}, receiver columns scaled by d B,G,R "
           f"{np.round(info['d'], 3).tolist()}; self-inhibition at mid-gray a {np.round(info['a'], 3).tolist()}; "
           f"Gaussian sigma {r_um:.1f} um (bounds {dirfit.R_MIN:g}-{dirfit.R_MAX:g}); optical MTF exp(-(f/fc)^beta), "
           f"fc {np.round(info['fc'], 0).tolist()} c/mm, beta {info['beta']:.2f}; MTF rms {info['rms']:.3f}; "
           f"tail 200 um, weight 0.06 (start values); ColorChecker interimage saturation gain {sg:.2f} "
           f"(start matrix {sg0:.2f}), Status density chroma {chroma:.3f}")
    b.grades["dir"] = "C" if copied else "B"
    interimage.apply_scale(stock, b.notes)
    stock["dir"]["matrix"] = [r(x, 4) for x in stock["dir"]["matrix"]]



def main(ids):
    os.makedirs(OUT, exist_ok=True)
    todo = [BY_ID[i] for i in ids] if ids else STOCKS
    summary = []
    for cfg in todo:
        try:
            res = build_stock(cfg)
        except SystemExit as e:
            print(f"skip {cfg['id']}: {e}")
            continue
        if res is None:
            print(f"skip {cfg['id']}: no data")
            continue
        stock, grade, b = res
        path = os.path.join(OUT, cfg["id"] + ".json")
        with open(path, "w") as f:
            f.write(dump_json(stock))
        summary.append((cfg["id"], grade, b.grades))
        print(f"{cfg['id']:34s} {grade} {b.grades}")
    return summary


if __name__ == "__main__":
    main(sys.argv[1:])
