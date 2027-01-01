"""Datasheet parts of the build: facts, MTF, granularity, reciprocity, push,
axis alignment, and full stocks built from digitized sheets (B&W films,
Velvia 50, B&W papers, print films without a spektrafilm profile).
"""
import math
import re

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

import densitometry as dm
import digitized as dg
import estimates as est
import sfprofile

WL = dm.WL
LOG_H_STEP = 0.025


# --- small helpers ----------------------------------------------------------

def _resample(x, y, grid):
    from build import resample
    return resample(x, y, grid)


def _grid(x0, x1):
    n = int(round((x1 - x0) / LOG_H_STEP)) + 1
    return x0 + LOG_H_STEP * np.arange(n)


def _num(v):
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        m = re.search(r"-?\d+(\.\d+)?", str(v))
        return float(m.group(0)) if m else None


def _first_format_value(v, prefer=("135", "35mm", "35 mm")):
    """Facts may be a number or {format: number}. Prefer 135."""
    if isinstance(v, dict):
        for k in prefer:
            for kk, vv in v.items():
                if k in str(kk) and _num(vv) is not None:
                    return _num(vv), kk
        for kk, vv in v.items():
            if _num(vv) is not None:
                return _num(vv), kk
        return None, None
    return _num(v), None


def spectrum_on_grid(nm, y, kind="log"):
    """Resample a digitized spectrum to WL.

    Outside the digitized range: log sensitivities continue with the edge slope
    of the last 15 nm but never rise (they fall at least 0.02 per nm); densities
    are held at short wavelengths and faded to 0 over 40 nm at long ones.
    """
    nm = np.asarray(nm, float)
    y = np.asarray(y, float)
    ok = np.isfinite(nm) & np.isfinite(y)
    nm, y = nm[ok], y[ok]
    o = np.argsort(nm)
    nm, y = nm[o], y[o]
    out = np.interp(WL, nm, y)
    lo, hi = WL < nm[0], WL > nm[-1]
    if kind == "log":
        k = nm <= nm[0] + 15
        s_lo = np.polyfit(nm[k], y[k], 1)[0] if k.sum() > 1 else 0.0
        s_lo = max(s_lo, 0.02)
        out[lo] = y[0] - s_lo * (nm[0] - WL[lo])
        k = nm >= nm[-1] - 15
        s_hi = np.polyfit(nm[k], y[k], 1)[0] if k.sum() > 1 else 0.0
        s_hi = min(s_hi, -0.02)
        out[hi] = y[-1] + s_hi * (WL[hi] - nm[-1])
    else:
        out[lo] = y[0]
        out[hi] = y[-1] * np.clip(1 - (WL[hi] - nm[-1]) / 40.0, 0, 1)
    return out


def status_of(spec, st):
    return dm.density(spec, st)


def status_curves(dye, dmin, samples, st):
    """Integral Status densities (B, G, R) along the curve samples (3, n)."""
    spec = dmin[None, :] + np.asarray(samples).T @ dye
    r = dm.responsivity(st)
    t = 10.0 ** (-spec)
    return (-np.log10((t @ r.T) / r.sum(1))).T


def splice_sensitivity(ls, sid):
    """Replace log sensitivity inside the digitized datasheet range.

    Used when the datasheet curves were extracted from vector paths (exact).
    The datasheet curve is moved to the level of the profile (median offset;
    the engine normalizes exposure per layer, so the level is free) and the
    profile shape is kept outside the plotted range, joined without a step.
    Returns (new ls, rms change) or (ls, None).
    """
    m = dg.meta(sid)
    t = dg.table(sid, "sensitivity.csv")
    if t is None or "vector" not in str(m.get("method", "")).lower():
        return ls, None
    out = np.array(ls, dtype=float)
    changes = []
    for i, ch in enumerate("BGR"):
        if ch not in t:
            continue
        x, y = dg.series(t, "nm", ch)
        if len(x) < 5:
            continue
        off = float(np.median(np.interp(x, WL, out[i]) - y))
        y = y + off
        inside = (WL >= x[0]) & (WL <= x[-1])
        new = out[i].copy()
        new[inside] = np.interp(WL[inside], x, y)
        lo, hi = WL < x[0], WL > x[-1]
        new[lo] = out[i][lo] + (y[0] - np.interp(x[0], WL, out[i]))
        new[hi] = out[i][hi] + (y[-1] - np.interp(x[-1], WL, out[i]))
        changes.append(float(np.sqrt(np.mean((new - out[i])[inside] ** 2))))
        out[i] = new
    return out, (max(changes) if changes else None)


# --- curve model ------------------------------------------------------------

def fit_cdf3(x, y, descending=False):
    """Fit y = sum_k a_k Phi((x - c_k)/s_k), k = 3, y without Dmin."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ymax = max(float(np.nanmax(y)), 1e-3)
    if descending:
        xm = x[np.argmin(np.abs(y - ymax / 2))]
    else:
        xm = x[np.argmin(np.abs(y - ymax / 2))]
    c0 = [xm - 0.8, xm, xm + 0.8]
    p0 = np.array([ymax / 3] * 3 + c0 + [0.4, 0.4, 0.4])
    sgn = -1.0 if descending else 1.0

    def f(p):
        a, c, s = p[:3], p[3:6], np.abs(p[6:]) + 1e-3
        return sum(a[k] * ndtr((x - c[k]) / (sgn * s[k])) for k in range(3))

    res = least_squares(lambda p: f(p) - y, p0,
                        bounds=([0] * 3 + [x[0] - 2] * 3 + [0.05] * 3, [ymax * 2] * 3 + [x[-1] + 2] * 3 + [3.0] * 3))
    p = res.x
    a, c, s = p[:3], p[3:6], np.abs(p[6:])
    o = np.argsort(c)
    err = float(np.max(np.abs(f(p) - y)))
    return a[o], c[o], sgn * s[o], err


def model_and_sublayers(grid, samples, descending):
    centers, sigmas, amps, subs, errs = [], [], [], [], []
    for y in samples:
        a, c, s, e = fit_cdf3(grid, y, descending)
        centers.append(c)
        sigmas.append(s)
        amps.append(a)
        subs.append([a[k] * ndtr((grid - c[k]) / s[k]) for k in range(3)])
        errs.append(e)
    model = {"type": "cdf3", "centers": np.array(centers), "sigmas": np.array(sigmas), "amplitudes": np.array(amps)}
    return model, subs, max(errs)


# --- axis alignment ---------------------------------------------------------

def best_shift(le, status, sheet_tab, ref, chans="BGR", window=0.4):
    """Log H shift that best maps our curves onto the datasheet curves."""
    best = None
    for sh in np.arange(-window, window + 1e-9, 0.0025):
        errs = []
        for c, ch in enumerate(chans):
            if ch not in sheet_tab:
                continue
            x, y = dg.series(sheet_tab, "log_h", ch)
            x = x - ref
            yi = np.interp(x, le + sh, status[c])
            sel = (y > np.nanmin(y) + 0.1) & (y < np.nanmax(y) - 0.1)
            errs.append(yi[sel] - y[sel])
        e = np.concatenate(errs)
        rms = float(np.sqrt(np.mean(e ** 2)))
        if best is None or rms < best[1]:
            best = (float(sh), rms)
    return best


def axis_is_absolute(m):
    """True when the digitized curves.csv x axis is absolute log10 lux·s."""
    a = str((m or {}).get("log_h_axis") or "").lower()
    return "lux" in a and not a.startswith("relative")


def sheet_axis_ref(sid, kind, dye, dmin, samples, log_h_min, log_h_step):
    """Absolute log10 lux·s of our log H 0, by aligning our densities to the
    digitized datasheet curves (absolute axis only). Returns (ref, rms) or (None, None)."""
    m = dg.meta(sid)
    tab = dg.table(sid, "curves.csv") if m else None
    if tab is None or not axis_is_absolute(m):
        return None, None
    samples = np.asarray(samples, float)
    le = log_h_min + log_h_step * np.arange(samples.shape[1])
    if kind in ("BW_Negative", "BW_Paper"):
        spec = np.asarray(dmin)[None, :] + samples[1:2].T @ np.asarray(dye)[1:2]
        d = np.array([visual_density(x) for x in spec])
        dens, chans = d[None, :], "D"
    else:
        st = "A" if kind in ("Reversal", "Print_Film", "Paper") else "M"
        dens, chans = status_curves(np.asarray(dye), np.asarray(dmin), samples, st), "BGR"
    sh, rms = best_shift(le, dens, tab, 0.0, chans=chans, window=3.5)
    return sh, rms


def iso_gray_log_h(iso):
    """log10 lux·s of a metered mid-gray at box speed: H = q K / S, K = 12.5, q = 0.65."""
    return math.log10(0.65 * 12.5 / iso)


def dmin_to_sheet_toe(b, sid, spectral, st="M"):
    """Fujifilm negatives: move the spectral Dmin onto the toe of the sheet's own
    characteristic curves (README "Fujifilm Dmin"). Correction = neutral k plus
    small dye amounts a (regularized), solved so that Status M(dmin) = curve toe.
    The midscale neutral (same spectrophotometric plot) gets the same correction."""
    c = dg.table(sid, "curves.csv")
    toe = np.array([np.nanmin(c[ch]) for ch in "BGR"])
    d0, dye = np.asarray(spectral["dmin"], float), np.asarray(spectral["dye_density"], float)
    before = dm.density(d0, st)

    def f(q):
        return np.concatenate([dm.density(d0 - q[0] - q[1:] @ dye, st) - toe, 0.3 * q[1:]])
    q = least_squares(f, np.zeros(4)).x
    corr = q[0] + q[1:] @ dye
    spectral["dmin"] = np.maximum(d0 - corr, 0.0)
    spectral["midscale_neutral"] = np.maximum(np.asarray(spectral["midscale_neutral"], float) - corr, 0.0)
    after = dm.density(spectral["dmin"], st)
    neutral = np.max(np.abs(q[1:])) < 0.05
    b.note(f"dmin: the sheet's spectral D-min reads Status {st} {np.round(before, 3).tolist()} (B,G,R) but its "
           f"characteristic curves start at {np.round(toe, 3).tolist()}; correction = neutral k {q[0]:.3f} D + dye residues "
           f"Y,M,C {np.round(q[1:], 3).tolist()}"
           + (" (nearly neutral: a calibration offset between the two plots, not a densitometer band difference)" if neutral else "")
           + f". dmin and midscale_neutral corrected (floored at 0) so that Status {st} D-min = {np.round(after, 3).tolist()}: "
             f"the curves win (they and the sheet's Status M gray-card aim are one system)")
    b.grades["dmin"] = "B"


def fit_curves_to_sheet(b, sid, kind, spectral, curves, ref_abs, per_layer_shift=False):
    """Dye amounts that reproduce the datasheet's integral Status densities.

    spektrafilm curves are fitted per channel; read back through our spectral
    model with ISO Status M / A they differ from the sheet by up to 0.3 D
    (Fujifilm: layer offsets of 0.1-0.3 log H; Pro 400H: slope; print films and
    papers: shoulder). Inside the plotted range we solve
    Status(dmin + sum a_i dye_i) = D_sheet at each sheet exposure (as for our
    own digitized sheets); outside it the profile curve is kept, joined without
    a step. Print materials (per_layer_shift): the sheet's layer offsets are
    printer filtration, which the engine normalizes per layer, so each layer
    keeps its own log H position (best per-layer offset) and only the shape is
    taken from the sheet. Sublayers keep their shares; the cdf3 model is refitted.
    """
    tab = dg.table(sid, "curves.csv")
    st = "A" if kind in ("Reversal", "Print_Film", "Paper") else "M"
    grid = curves["log_h_min"] + curves["log_h_step"] * np.arange(len(curves["samples"][0]))
    old = np.array(curves["samples"], float)
    dye, dmin = np.asarray(spectral["dye_density"], float), np.asarray(spectral["dmin"], float)
    xs = [dg.series(tab, "log_h", c) for c in "BGR"]
    shifts = np.zeros(3)
    if per_layer_shift:
        sc = status_curves(dye, dmin, old, st)
        for i, ch in enumerate("BGR"):
            shifts[i] = best_shift(grid, sc[i:i + 1], {"log_h": tab["log_h"], ch: tab[ch]}, ref_abs, chans=ch, window=1.5)[0]
    step = curves["log_h_step"]
    xg = np.arange(min(x[0] for x, _ in xs) + 0.05, max(x[-1] for x, _ in xs) - 0.05 + 1e-9, step)
    # per channel: sheet value where the channel is plotted, else NaN (channel kept from the profile)
    target = np.array([np.where((xg >= x[0] + 0.05) & (xg <= x[-1] - 0.05), np.interp(xg, x, y), np.nan) for x, y in xs])
    r = dm.responsivity(st)
    amounts = np.array([np.interp(xg - ref_abs - shifts[k], grid, old[k]) for k in range(3)])
    for k in range(len(xg)):
        known = np.isfinite(target[:, k])
        if not known.any():
            continue
        a0 = amounts[:, k].copy()

        def f(x):
            a = a0.copy()
            a[known] = x
            spec = dmin + a @ dye
            return (-np.log10((r * 10.0 ** (-spec)).sum(1) / r.sum(1)) - target[:, k])[known]
        amounts[known, k] = least_squares(f, np.maximum(a0[known], 0), bounds=(-0.05, 10)).x
    new = old.copy()
    falling = kind == "Reversal"
    span = []
    for i in range(3):
        kn = np.isfinite(target[i])
        Li, ai = xg[kn] - ref_abs - shifts[i], amounts[i][kn]
        y = old[i].copy()
        ins = (grid >= Li[0]) & (grid <= Li[-1])
        y[ins] = np.interp(grid[ins], Li, ai)
        i0, i1 = np.where(ins)[0][[0, -1]]
        y[:i0] = old[i][:i0] + (y[i0] - old[i][i0])
        y[i1 + 1:] = old[i][i1 + 1:] + (y[i1] - old[i][i1])
        y = np.minimum.accumulate(y) if falling else np.maximum.accumulate(y)
        new[i] = np.maximum(y, 0.0)
        span.append((Li[0], Li[-1]))
    change = np.abs(new - old).max(1)
    sub = np.array(curves["sublayers"], float)
    tot = np.where(old > 1e-4, old, np.nan)
    share = np.nan_to_num(sub / tot[:, None, :], nan=1.0 / 3.0)
    curves["sublayers"] = [[share[i, j] * new[i] for j in range(3)] for i in range(3)]
    curves["samples"] = [new[i] for i in range(3)]
    model, _, err = model_and_sublayers(grid, curves["samples"], falling)
    curves["model"] = model
    b.note(f"curves: dye amounts re-solved inside the datasheet plot (log H {min(a for a, _ in span):+.2f} .. "
           f"{max(z for _, z in span):+.2f}) so that our Status {st} densities equal the digitized datasheet curves "
           f"(max change B,G,R {np.round(change, 3).tolist()} in dye peak units)"
           + (f"; per-layer log H offsets kept (printer filtration of the sheet, B,G,R {np.round(shifts, 3).tolist()})"
              if per_layer_shift else "")
           + f"; outside the plot the profile curve, joined without a step; made monotone; sublayers keep their "
             f"shares; cdf3 model refitted (max err {err:.3f})")


def datasheet_ref(m):
    """Printed normal exposure (absolute log10 lux·s): Kodak still "Log H Ref", or
    the 0 of the "Camera Stops" scale of Kodak Vision3 sheets. None if not printed."""
    if not m:
        return None
    ref = _num(m.get("log_h_ref"))
    if ref is None:
        ref = _num((m.get("facts") or {}).get("camera_stops_zero_log_h"))
    return ref


def sf_axis_shift(stock_id, prof, kind):
    """Shift of a spektrafilm profile axis to the datasheet Log H Ref, if the sheet prints one."""
    m = dg.meta(stock_id)
    ref = datasheet_ref(m)
    tab = dg.table(stock_id, "curves.csv") if m else None
    if ref is None or tab is None:
        return 0.0, None
    st = "A" if kind in ("Reversal", "Print_Film", "Paper") else "M"
    sc = status_curves(prof["dye"], prof["dmin"], prof["curves"], st)
    sh, rms = best_shift(prof["log_h"], sc, tab, ref)
    return sh, rms


def push_axis_shift(stock_id, stops, prof):
    m = dg.meta(stock_id)
    name = f"curves_push{int(stops)}.csv"
    tab = dg.table(stock_id, name)
    ref = None
    if m:
        ref = _num(((m.get("facts") or {}).get("push") or {}).get(name, {}).get("log_h_ref")) or _num(m.get("log_h_ref"))
    if tab is None or ref is None:
        return 0.0, "not aligned: no digitized push curve"
    sc = status_curves(prof["dye"], prof["dmin"], prof["curves"], "M")
    sh, rms = best_shift(prof["log_h"], sc, tab, ref, window=0.8)
    return sh, f"fitted to the datasheet {name} on the base Log H Ref axis, rms {rms:.3f} D"


# --- base, MTF, granularity, reciprocity ------------------------------------

def base_from_facts(b, cfg, facts):
    base = dict(cfg["base"])
    t, fmt = _first_format_value(facts.get("base_thickness_um"))
    if t:
        base["thickness_um"] = t
        b.note(f"base thickness {t:g} um from the datasheet ({fmt or 'all formats'})")
        b.grades.setdefault("base", "B")
        bt = facts.get("base_type")
        bt = bt.get(fmt) if isinstance(bt, dict) and fmt else bt
        if isinstance(bt, str) and "estar" in bt.lower():
            base["refractive_index"] = 1.65
            b.note("base: ESTAR (PET) per the datasheet, refractive index 1.65")
    elif base["thickness_um"] and cfg.get("thickness_note"):
        b.note(f"base thickness {base['thickness_um']:g} um: {cfg['thickness_note']}")
        b.grades["base"] = "C"
    elif base["thickness_um"]:
        b.note(f"base thickness {base['thickness_um']:g} um: estimated (typical for the base type; not in the datasheet)")
        b.grades["base"] = "C"
    else:
        base["thickness_um"] = 0.0
    ah = facts.get("antihalation")
    if isinstance(ah, str) and ah:
        low = ah.lower()
        if "undercoat" in low or "ahu" in low or "antihalation layer" in low:
            base["antihalation"] = "ahu"
            if base.get("ah_density", 0) > 1.5:  # was rem-jet default
                base["ah_density"] = 1.0
        elif "rem" in low:
            base["antihalation"] = "remjet"
        elif "gray" in low or "grey" in low:
            base["antihalation"] = "gray"
        b.note(f"antihalation from the datasheet: '{ah}'")
    if cfg.get("derived_from"):
        base["antihalation"], base["ah_density"] = cfg["base"]["antihalation"], cfg["base"]["ah_density"]
    if cfg.get("ah_note"):
        b.note(f"antihalation: {cfg['ah_note']}")
    strength = ""
    if base["antihalation"] == "ahu":
        strength = "strong"
        if cfg["source"].startswith("sf:"):
            strength = sfprofile.info(cfg["source"][3:]).get("antihalation", "strong")
        elif cfg.get("ah_strength"):
            strength = cfg["ah_strength"]
    if (base["antihalation"], strength) in est.AH_DENSITY and base["antihalation"] != "remjet" and \
            not (cfg["kind"] == "BW_Negative" and base["antihalation"] == "ahu"):
        base["ah_density"] = est.AH_DENSITY[(base["antihalation"], strength)]
    b.note(f"antihalation '{base['antihalation']}'{' (' + strength + ', spektrafilm profile tag)' if strength and cfg['source'].startswith('sf:') else ''}, "
           f"ah_density {base['ah_density']:g}: density estimated (estimates.AH_DENSITY) [I]; "
           f"refractive index {base['refractive_index']:g} (acetate 1.48 / PET 1.65, science.md 1.11)")
    return base


def mtf(b, cfg, sid):
    t = dg.table(sid, "mtf.csv")
    out = {"freq_cpmm": [], "response": [[], [], []]}
    if t is None:
        b.note("mtf: no datasheet MTF")
        b.grades["mtf"] = "C"
        return mtf_fallback(b, cfg) or out
    f = t["cpmm"]
    cols = [c for c in ("B", "G", "R") if c in t] or (["S"] if "S" in t else [])
    if not cols:
        return out
    # common frequency grid in log spacing over the range covered by all curves
    lo = max(np.nanmin(f[np.isfinite(t[c])]) for c in cols)
    hi = min(np.nanmax(f[np.isfinite(t[c])]) for c in cols)
    freq = np.unique(np.round(np.geomspace(lo, hi, 16), 2))
    resp = []
    for c in cols:
        x, y = dg.series(t, "cpmm", c)
        resp.append(np.interp(np.log(freq), np.log(x), y) / 100.0)
    if len(resp) == 1:
        resp = resp * 3
    b.note(f"mtf: datasheet curve(s) {','.join(cols)}, {lo:.1f}-{hi:.1f} c/mm, resampled to 16 log-spaced points, fraction (1 = 100 %)")
    b.grades["mtf"] = "B"
    return {"freq_cpmm": freq, "response": resp}


MTF_FALLBACK = {
    # class -> stock id whose datasheet MTF is used
    "Negative": "kodak_portra_400",
    "Reversal": "kodak_ektachrome_e100",
    "BW_Negative": "kodak_tri_x_400",
    "Print_Film": "kodak_2383",
}


def mtf_fallback(b, cfg):
    src = MTF_FALLBACK.get(cfg["kind"])
    if not src or src == cfg["id"] or dg.table(src, "mtf.csv") is None:
        return None
    from types import SimpleNamespace
    tmp = SimpleNamespace(note=lambda s: None, grades={})
    m = mtf(tmp, {"kind": cfg["kind"], "id": src}, src)
    b.note(f"mtf: estimated, copied from {src} (same class; no datasheet MTF for this stock)")
    return m


def granularity(b, cfg, sid, facts):
    g = {"rms48_density": [], "rms48": [[], [], []], "rms48_at_1": 0.0, "pgi": 0.0}
    r1 = _num(facts.get("rms48_at_1"))
    if r1:
        g["rms48_at_1"] = r1
        b.note(f"granularity: datasheet RMS {r1:g} at D=1, 48 um")
        b.grades["grain"] = "B"
    pgi = facts.get("pgi")
    if isinstance(pgi, dict):
        byf = pgi.get("by_format", pgi)
        v, fmt = _first_format_value({k: (vv.get("4x6") if isinstance(vv, dict) else vv) for k, vv in byf.items()}
                                     if isinstance(byf, dict) else byf)
        if v:
            g["pgi"] = v
            b.note(f"granularity: Kodak Print Grain Index {v:g} (4x6 in print from {fmt})")
    elif _num(pgi):
        g["pgi"] = _num(pgi)
    t = dg.table(sid, "rms.csv")
    m = dg.meta(sid)
    rx = str(m.get("rms_x") or "").lower()
    xs = None
    if t is not None:
        cols = [c for c in ("B", "G", "R") if c in t and len(dg.series(t, "x", c)[0]) > 3] or ["S"]
        xs = [dg.series(t, "x", c) for c in cols]
        if max(np.nanmax(y) for _, y in xs) < 0.2:  # sigma D, not x1000
            xs = [(x, y * 1000.0) for x, y in xs]
        if rx.startswith("log"):
            dc = dg.table(sid, "rms_curves.csv") or dg.table(sid, "curves_granularity.csv") or dg.table(sid, "curves.csv")
            conv = []
            for (x, y), c in zip(xs, cols):
                if dc is None or c not in dc:
                    conv = None
                    break
                lx, ld = dg.series(dc, "log_h", c)
                # Net density of this layer: the plot curves include D-min, the
                # engine indexes rms48 by density above D-min per layer.
                dens = np.interp(x, lx, ld) - np.nanmin(ld)
                o = np.argsort(dens)
                keep = np.concatenate([[True], np.diff(dens[o]) > 1e-4])
                conv.append((dens[o][keep], y[o][keep]))
            xs = conv
            if xs:
                b.note("granularity: datasheet RMS vs log H mapped to net density (above the layer's D-min) with the datasheet curve of the same plot")
        elif not rx.startswith("dens"):
            xs = None
    if xs:
        lo = max(x[0] for x, _ in xs)
        hi = min(x[-1] for x, _ in xs)
        dens = np.round(np.linspace(lo, hi, 9), 2)
        got = {c: np.interp(dens, x, y) for (x, y), c in zip(xs, cols)}
        if "S" in got:
            rows = [got["S"]] * 3
        else:
            missing = [c for c in "BGR" if c not in got]
            fill = got.get("G", next(iter(got.values())))
            rows = [got.get(c, fill) for c in "BGR"]
            if missing:
                b.note(f"granularity: no datasheet RMS curve for layer(s) {''.join(missing)}; copied from "
                       f"{'G' if 'G' in got else cols[0]} (estimated)")
        g["rms48_density"], g["rms48"] = dens, rows
        b.note(f"granularity: datasheet RMS curves vs density {lo:.2f}-{hi:.2f}")
        b.grades["grain"] = "B"
    if not g["rms48_at_1"] and not len(g["rms48_density"]):
        est_r, how = rms_estimate(cfg, g["pgi"])
        if est_r:
            g["rms48_at_1"] = est_r
            b.note(f"granularity: estimated RMS {est_r:g} ({how})")
            b.grades["grain"] = "C"
        else:
            b.grades["grain"] = "C"
    return g


RMS_RELATED = {
    # stock: (related stock, its datasheet RMS, its ISO); RMS ~ sqrt(ISO) for the same grain technology [I]
    "ilford_hp5_plus": ("kodak_tri_x_400", 17.0, 400.0),
    "ilford_delta_3200": ("kodak_tmax_400", 10.0, 400.0),
}
RMS_FIXED = {
    "ilford_xp2_super": (6.0, "as a 400-speed C-41 dye-image negative (our PGI-based estimates for Kodak 400-800 colour negatives are 4.6-6)"),
}


def rms_estimate(cfg, pgi):
    """RMS at D=1 for stocks without an RMS figure. See README 'Grain estimates'."""
    if cfg["id"] in RMS_RELATED:
        rel, r0, iso0 = RMS_RELATED[cfg["id"]]
        iso = 1000.0 if cfg["id"] == "ilford_delta_3200" else float(cfg["iso"])
        r = round(r0 * math.sqrt(iso / iso0), 1)
        return r, f"from {rel} (RMS {r0:g}, ISO {iso0:g}) scaled by sqrt(ISO {iso:g} / {iso0:g})"
    if cfg["id"] in RMS_FIXED:
        return RMS_FIXED[cfg["id"]]
    if pgi:
        r = est.pgi_to_rms(pgi)
        return round(max(r, 2.0), 1), (f"from PGI {pgi:g} by RMS = 3 x 10^((PGI - 25) / 73) (PGI is logarithmic in "
                                       f"print granularity: +22 per doubling of magnification in Kodak's tables; "
                                       f"anchor PGI 25 = RMS 3) [I]")
    return None, ""


def rms_at_1_per_layer(g):
    if len(g["rms48_density"]):
        d = np.asarray(g["rms48_density"], float)
        return [float(np.interp(1.0, d, np.asarray(r, float))) for r in g["rms48"]]
    if g["rms48_at_1"]:
        return [g["rms48_at_1"]] * 3
    return None


_CC = re.compile(r"(?:CC)?\s*(\d+(?:\.\d+)?)\s*([RGBCMY])", re.I)
# filter colour -> densities added in the B, G, R bands per 0.01 (1 CC unit)
_CC_BANDS = {"R": (1, 1, 0), "G": (1, 0, 1), "B": (0, 1, 1), "C": (0, 0, 1), "M": (0, 1, 0), "Y": (1, 0, 0)}


def reciprocity(b, cfg, facts):
    rows = []
    tab = facts.get("reciprocity") or []
    if not isinstance(tab, list):
        return rows
    for x in tab:
        t = _num(x.get("t_s"))
        if t is None:
            continue
        stops = _num(x.get("stops"))
        if stops is None:
            stops = _num(x.get("exposure_increase_stops"))
        filt = str(x.get("filter") or "")
        d = np.zeros(3)
        for amt, col in _CC.findall(filt):
            d += np.array(_CC_BANDS[col.upper()]) * float(amt) / 100.0
        if stops is None and not d.any():
            continue
        dl = -0.30103 * (stops or 0.0) + d
        rows.append({"t_s": t, "dlog_h": dl})
    if rows:
        b.note("reciprocity: datasheet table; dlog_h_i = -0.301 * stops + filter density in the layer band "
               "(CC xR adds x/100 to B and G, xM to G, etc.)")
    return sorted(rows, key=lambda r: r["t_s"])


_MORPH = {}


def fit_push_morph():
    """Fit D_push(x) = fog + gamma * D_base(x - toe_shift) to the Portra 800 push 1 and 2 curves.

    Same log H axis handling as the build (datasheet Log H Ref). Returns
    {stops: (gamma, toe_shift, fog)} averaged over the three layers.
    """
    if _MORPH:
        return _MORPH
    base = sfprofile.load("kodak_portra_800")
    sh0, _ = sf_axis_shift("kodak_portra_800", base, "Negative")
    grid = np.arange(-3.0, 4.0 + 1e-9, LOG_H_STEP)
    b0 = [np.interp(grid, base["log_h"] + sh0, c) for c in base["curves"]]
    sel = (grid > -2.0) & (grid < 2.0)
    for stops in (1, 2):
        p = sfprofile.load(f"kodak_portra_800_push{stops}")
        sh, _ = push_axis_shift("kodak_portra_800", stops, p)
        pc = [np.interp(grid, p["log_h"] + sh, c) for c in p["curves"]]
        fits = []
        for c in range(3):
            def f(q):
                g, t, fo = q
                return fo + g * np.interp(grid[sel] - t, grid, b0[c]) - pc[c][sel]
            fits.append(least_squares(f, [1.1, 0.0, 0.0]).x)
        _MORPH[stops] = tuple(float(x) for x in np.mean(fits, 0))
    return _MORPH


def push_rows_generic(b, cfg, sid, curves):
    """Estimated push/pull morph rows for colour negatives without push data."""
    if cfg["kind"] != "Negative" or cfg["process"] not in ("C41", "ECN2"):
        return []
    m = fit_push_morph()
    g1, t1, _ = m[1]
    rows = [{"stops": -1.0, "samples": None, "gamma": 1.0 / g1, "toe_shift": -t1, "fog": 0.0}]
    for stops in (1, 2):
        g, t, _ = m[stops]
        rows.append({"stops": float(stops), "samples": None, "gamma": g, "toe_shift": t, "fog": 0.0})
    b.note(f"push_pull: estimated morph rows D'(x) = fog + gamma * D(x - toe_shift), fitted to the Portra 800 "
           f"push 1/2 datasheet curves (push +1: gamma {m[1][0]:.3f}, toe_shift {m[1][1]:+.3f}; "
           f"push +2: gamma {m[2][0]:.3f}, toe_shift {m[2][1]:+.3f}; fog set to 0); pull -1 = inverse of push +1")
    return rows


# --- quality grade ----------------------------------------------------------

def overall_grade(b):
    g = b.grades
    core = [g.get("spectral", "C"), g.get("curves", "C")]
    if "C" in core:
        return "C"
    if b.cfg["kind"] in ("Paper", "BW_Paper"):  # paper grain and MTF are not visible at print scale
        return "A" if all(x == "A" for x in core) else "B"
    if all(x == "A" for x in core) and g.get("mtf") in ("A", "B") and g.get("grain") in ("A", "B"):
        return "A"
    return "B"


def grade_text(b):
    return ", ".join(f"{k} {v}" for k, v in sorted(b.grades.items()))


# --- stocks from digitized sheets -------------------------------------------

def silver_shape(warm=False):
    """Estimated spectral density of developed silver, peak 1.

    Neutral silver is nearly flat with a slight rise to the blue; warm-tone
    papers (finer silver) absorb more blue. Linear in wavelength:
    D(l) ∝ 1 + k (560 - l) / 180, k = 0.06 neutral, 0.25 warm [I].
    """
    k = 0.25 if warm else 0.06
    s = 1.0 + k * (560.0 - WL) / 180.0
    return s / s.max()


_VISUAL = []


def visual_response():
    """ISO 5-3 visual spectral product (CIE A x y-bar, peak 1), from common.json."""
    if not _VISUAL:
        import json
        import os
        p = os.path.join(os.path.dirname(__file__), "..", "..", "data", "film", "common.json")
        c = json.load(open(p))
        d = next((x for x in c["densitometers"] if x["id"] == "visual"), None)
        if d is not None:
            w = np.array(d["response"][1])
        else:
            a = np.array(next(i["spd"] for i in c["illuminants"] if i["id"] == "A"))
            w = np.array(c["cmf_xyz"][1]) * a
            w = w / w.max()
        _VISUAL.append(w)
    return _VISUAL[0]


def visual_density(spec):
    """ISO 5-3 diffuse visual density (CIE illuminant A x V(lambda))."""
    w = visual_response()
    return float(-np.log10((w * 10.0 ** (-np.asarray(spec))).sum() / w.sum()))


def build_from_sheet(b, cfg):
    sid = cfg["id"]
    if not dg.has(sid) or dg.table(sid, "curves.csv") is None and not dg.curve_files(sid, "curves_grade"):
        if cfg.get("optional"):
            return None
        raise SystemExit(f"{sid}: no digitized data")
    kind = cfg["kind"]
    if kind == "BW_Negative":
        return sheet_bw(b, cfg, paper=False)
    if kind == "BW_Paper":
        return sheet_bw(b, cfg, paper=True)
    return sheet_colour(b, cfg)


def _abs_ref(cfg, m, x, d, kind):
    ref = datasheet_ref(m)
    if ref is not None:
        return ref, "datasheet Log H Ref"
    if kind in ("BW_Negative", "Negative", "Reversal"):
        dmin = np.nanmin(d)
        if kind == "Reversal":
            # ISO 2240: geometric mean of H at D = Dmin + 0.2 and D = Dmin + 2.0 (approx.)
            xs = x[np.argsort(d)]
            ds = np.sort(d)
            h1 = np.interp(dmin + 0.2, ds, xs)
            h2 = np.interp(min(dmin + 2.0, np.nanmax(d) - 0.05), ds, xs)
            sp = 0.5 * (h1 + h2)
        else:
            k = np.argmax(d > dmin + 0.1)
            sp = x[k]
        return est.log_h_ref_from_speed_point(kind, sp), "estimated from the ISO speed point of the curve"
    return None, ""


def sheet_bw(b, cfg, paper):
    sid = cfg["id"]
    m = dg.meta(sid)
    kind = cfg["kind"]
    b.urls += [d["url"] for d in m.get("documents", []) if d.get("url")]
    warm = "warm" in sid
    eps = silver_shape(warm)
    v = visual_density(eps)  # visual density of one peak unit
    files = ["curves.csv"] if not paper else _grade_files(sid)
    base_file = files[0] if not paper else _base_grade(files)
    tab = dg.table(sid, base_file)
    x, d = dg.series(tab, "log_h", "D" if "D" in tab else [c for c in tab if c != "log_h"][0])
    if paper:
        x = _toe_to_iso_r(b, sid, base_file, x, d)
        dmin = float(np.nanmin(d))
        ref = float(np.interp(dmin + 0.6, d, x))  # 0 = exposure giving reflection density Dmin + 0.6 (~18 % grey)
        how = "paper: 0 = exposure that gives Dmin + 0.6 on the grade-2 curve"
        p2 = _iso_p(sid, base_file)
    else:
        ref, how = _abs_ref(cfg, m, x, d, kind)
        iso_meas = _num((m.get("facts") or {}).get("iso"))
        if iso_meas and cfg["iso"] and abs(iso_meas - cfg["iso"]) > 1 and "speed point" in how:
            ref -= math.log10(cfg["iso"] / iso_meas)
            how += f", moved by -log10({cfg['iso']:g} / {iso_meas:g}) so that 0 = gray at the nominal EI {cfg['iso']:g} (measured ISO {iso_meas:g})"
    grid = _grid(-3.0, 4.0) if not paper else _grid(-2.0, 2.0)
    if not paper:
        if axis_is_absolute(m):
            b.ref_abs = (ref, "datasheet" if datasheet_ref(m) is not None else "sheet_axis")
        else:
            b.ref_abs = (iso_gray_log_h(cfg["iso"]), "iso_estimate")
            b.note(f"log_h_ref_abs: estimated {b.ref_abs[0]:+.3f} = log10(q K / ISO), q 0.65, K 12.5 "
                   f"(relative datasheet axis: our 0 = gray at box speed by the same meter equation)")

    def to_samples(xx, dd, ref=ref):
        rel = xx - ref
        y = _resample(rel, dd, grid)
        # beyond the plotted range: hold below; above continue with the slope of the last 0.3 log H
        top = rel[-1]
        k = rel >= top - 0.3
        slope = max(np.polyfit(rel[k], dd[k], 1)[0], 0.0) if k.sum() > 1 and not paper else 0.0
        over = grid > top
        y[over] = dd[-1] + slope * (grid[over] - top)
        if not paper:
            y = np.minimum(y, dd[-1] + 1.2)  # soft cap: at most +1.2 D beyond the plot [I]
        return np.maximum.accumulate(y)  # remove digitizing dips (curves rise with exposure)

    y = to_samples(x, d)
    fog = float(np.nanmin(y))
    samples = (y - fog) / v
    model, subs, err = model_and_sublayers(grid, [samples], descending=False)
    curves = {
        "log_h_min": float(grid[0]), "log_h_step": LOG_H_STEP, "dmin_included": False,
        "samples": [samples] * 3,
        "model": {k: (np.repeat(vv, 3, 0) if k != "type" else vv) for k, vv in model.items()},
        "sublayers": [subs[0]] * 3,
    }
    b.note(f"curves: digitized {base_file} (made monotone non-decreasing); log H relative to {ref:+.3f} ({how}); base+fog {fog:.3f} removed; "
           f"divided by {v:.3f} (visual density of one peak unit of silver); beyond the plot: held below, "
           f"straight-line extension above (max +1.2 D) [I]; cdf3 model fitted (max err {err:.3f}), sublayers = model terms; "
           f"B&W: the three layers are copies, the engine uses layer 1")
    b.grades["curves"] = "B"

    sens = dg.table(sid, "sensitivity.csv")
    if sens is not None:
        cols = [c for c in sens if c != "nm"]
        rel_axis = "ilford" in sid and np.nanmax(np.abs(sens[cols[0]])) <= 1.5
        scale = WEDGE_LOG_UNITS if rel_axis else 1.0
        rows = [spectrum_on_grid(nm_, y_ * scale) for nm_, y_ in (dg.series(sens, "nm", c) for c in cols)]
        if rel_axis:
            # a wedge spectrogram records log(S(l) E(l)) of its source: remove the 2850 K tungsten spectrum
            src = np.log10(planck_rel(WEDGE_SOURCE_K))
            rows = [r_ - src for r_ in rows]
            b.note(f"log_sensitivity: Ilford wedge spectrogram to tungsten light ({WEDGE_SOURCE_K:g} K) on a relative 0-1 "
                   f"axis; read as log sensitivity with 1.0 = {WEDGE_LOG_UNITS} log10 units (estimated scale; the sheet "
                   f"gives none), minus log10 of the {WEDGE_SOURCE_K:g} K Planck spectrum (relative to 560 nm: "
                   f"{src[4]:+.2f} at 400 nm, {src[54]:+.2f} at 650 nm) to give equal-energy sensitivity")
        if paper and len(rows) == 2:
            comp = np.log10(10 ** rows[0] + 10 ** rows[1])
            ls = [rows[1], comp, rows[0]] if cols[0].lower().endswith("low") else [rows[0], comp, rows[1]]
            b.note("log_sensitivity: rows B = high-contrast emulsion, G = sum, R = low-contrast emulsion (multigrade)")
        else:
            ls = [rows[0]] * 3
        b.note(f"log_sensitivity: digitized datasheet curve, extended outside its range with the edge slope "
               f"(falling at least 0.02 per nm) [I]")
        b.grades["spectral"] = "B"
        sref = _num((m.get("facts") or {}).get("sensitivity_density_ref")) or _num(m.get("sensitivity_density_ref")) or (0.6 if not paper else 1.0)
    else:
        ls = [panchromatic_estimate()] * 3 if not paper else [paper_estimate()] * 3
        b.note("log_sensitivity: estimated generic shape (no datasheet curve)")
        b.grades["spectral"] = "C"
        sref = 0.6
    if paper and fog < 0.02:
        # sheet plots density above the paper base: estimated base white, cream for warm-tone papers [I]
        base_white = 0.05 + (0.04 * np.clip((600.0 - WL) / 200.0, 0, 1) if warm else 0.0)
        dmin_spec = base_white + eps * max(fog, 0.0) / v
        b.note(f"dmin: paper base estimated ({'cream: 0.05 + up to 0.04 below 600 nm' if warm else 'neutral 0.05'}); the sheet curves start at D {fog:.3f}")
    else:
        dmin_spec = eps * (fog / v)
    spectral = {
        "log_sensitivity": ls,
        "sensitivity_density_ref": sref,
        "dye_density": [eps] * 3,
        "dmin": dmin_spec,
        "midscale_neutral": dmin_spec + eps * float(np.interp(0.0, grid, samples)),
        "masking_mode": "",
    }
    b.note(f"dye_density: {'warm' if warm else 'neutral'} silver shape, estimated (silver_shape in sheets.py)")
    if b.grades.get("spectral") == "B":
        b.grades["spectral"] = "B"

    push = []
    if paper:
        for f in files:
            g = _grade_of(f)
            if f == base_file:
                continue
            t2 = dg.table(sid, f)
            x2, d2 = dg.series(t2, "log_h", "D" if "D" in t2 else [c for c in t2 if c != "log_h"][0])
            x2 = _toe_to_iso_r(b, sid, f, x2, d2)
            pg = _iso_p(sid, f)
            if p2 and pg:
                # ISO paper speed P = 1000 / H(Dmin + 0.6): place each grade by its printed speed
                ref_g = float(np.interp(float(np.nanmin(d2)) + 0.6, d2, x2)) - math.log10(p2 / pg)
            else:
                ref_g = ref
            s2 = (to_samples(x2, d2, ref_g) - fog) / v
            push.append({"stops": g, "samples": [s2] * 3, "gamma": 0.0, "toe_shift": 0.0, "fog": 0.0})
        push.sort(key=lambda p: p["stops"])
        gfacts = dg.facts(sid).get(PAPER_CURVES.get(sid, (None, "grades"))[1]) or {}
        rows = [(2.0, samples)] + [(p["stops"], p["samples"][1]) for p in push]
        for g, smp in sorted(rows, key=lambda t: t[0]):
            key = "00" if g == -0.5 else f"{g:g}"
            gf = gfacts.get(key) or {}
            b.paper_grades.append({"grade": g, "iso_p": _num(gf.get("iso_p")) or 0.0, "iso_r": _num(gf.get("iso_r")) or 0.0,
                                   "log_h_min": float(grid[0]), "log_h_step": LOG_H_STEP, "samples": smp})
        b.note("grades: one row per filter grade incl. grade 2 (= curves), same samples as the push_pull grade rows, "
               "with the datasheet ISO P and ISO R per grade")
        b.note(f"push_pull: B&W paper convention: one row per multigrade filter grade ({', '.join(_grade_key(f) for f in files)}; "
               f"stops = grade, 00 = -0.5); base curve = grade 2 ({base_file}); each grade placed on the log H axis by its "
               f"datasheet ISO P speed (P = 1000 / H at Dmin + 0.6), because the sheet panels share no exposure origin")
    else:
        push = bw_push_rows(b, cfg, m, ref, to_samples, fog, v)
    return spectral, curves, push, np.ones(3)


PAPER_CURVES = {}  # stock -> (curve file prefix, facts key with ISO P per grade); default ("curves_grade", "grades")


def _grade_files(sid):
    prefix = PAPER_CURVES.get(sid, ("curves_grade",))[0]
    return dg.curve_files(sid, prefix)


def _grade_of(f):
    g = f.split("grade", 1)[1][:-4]
    return -0.5 if g == "00" else float(g)


def _grade_key(f):
    return f.split("grade", 1)[1][:-4]


def _iso_p(sid, f):
    key = PAPER_CURVES.get(sid, (None, "grades"))[1]
    grades = (dg.facts(sid).get(key) or {})
    return _num((grades.get(_grade_key(f)) or {}).get("iso_p"))


def _iso_r(sid, f):
    key = PAPER_CURVES.get(sid, (None, "grades"))[1]
    grades = (dg.facts(sid).get(key) or {})
    return _num((grades.get(_grade_key(f)) or {}).get("iso_r"))


def _read_iso_r(x, d):
    """ISO 6846 range R of a digitized paper curve: 100 x log H from Dmin + 0.04 to 0.9 Dmax."""
    lo, top = float(np.nanmin(d)), float(np.nanmax(d))
    return 100 * (float(np.interp(0.9 * top, d, x)) - float(np.interp(lo + 0.04, d, x)))


def _toe_to_iso_r(b, sid, f, x, d, tol=3.0):
    """Paper grade toe consistent with the printed ISO R.

    Where the grade curves of a sheet touch (Multigrade RC 2020: below about
    D 0.9 the five curves of grades 00-3 are one bundle), the digitizer gives
    every grade the bundle centre, so the toes and the read R are the same
    for all of them. The speed point (Dmin + 0.6, common to grades 00-3 by
    their equal ISO P) and the curve above it are kept; below it the log H
    distance to the speed point is scaled by s (smoothly from 1 at the speed
    point to s_t 0.25 D lower) so that R equals the printed value [I].
    """
    r_print = _iso_r(sid, f)
    if not r_print:
        return x
    x = np.asarray(x, float)
    d = np.maximum.accumulate(np.asarray(d, float))
    r_read = _read_iso_r(x, d)
    if abs(r_read - r_print) <= tol:
        return x
    dx = float(np.nanmin(d)) + 0.6
    lx = float(np.interp(dx, d, x))

    def warp(st):
        t = np.clip((dx - d) / 0.25, 0, 1)
        w = t * t * (3 - 2 * t)
        sc = 1 + (st - 1) * w
        return np.where(d < dx, lx - (lx - x) * sc, x)

    lo, hi = 0.1, 4.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _read_iso_r(np.maximum.accumulate(warp(mid)), d) > r_print:
            hi = mid
        else:
            lo = mid
    st = 0.5 * (lo + hi)
    xn = np.maximum.accumulate(warp(st))
    b.note(f"grade {_grade_key(f)}: toe below the speed point (D {dx:.2f}) scaled x{st:.2f} in log H so that ISO R = "
           f"{_read_iso_r(xn, d):.0f} (printed {r_print:g}, read {r_read:.0f}; the sheet's grade curves touch there) [I]")
    return xn


def _base_grade(files):
    for f in files:
        if _grade_of(f) == 2.0:
            return f
    return files[len(files) // 2]


_DEV_PREFIX = ("kodakprofessional", "kodak", "ilford", "ilfotec", "developer", "and", "replenisher")


def _dev_key(name):
    k = re.sub(r"[^a-z0-9]", "", str(name).lower())
    changed = True
    while changed:
        changed = False
        for p in _DEV_PREFIX:
            if k.startswith(p) and len(k) > len(p):
                k, changed = k[len(p):], True
            if k.endswith(p) and len(k) > len(p):
                k, changed = k[: -len(p)], True
    return k


def _push_points(facts, dev_key, temp_c, iso):
    """(minutes, stops) per table group for one developer, dilution and temperature."""
    groups = {}
    for gname, src in (("push", facts.get("push_table")), ("normal", facts.get("normal_dev_times"))):
        tab = src or {}
        lists = {k: v for k, v in tab.items() if isinstance(v, list)} if isinstance(tab, dict) else {"": tab}
        for lname, lst in lists.items():
            for e in lst:
                if not isinstance(e, dict):
                    continue
                key = _dev_key(str(e.get("developer", "")) + str(e.get("dilution", "") if "(" not in str(e.get("developer", "")) else ""))
                if key != dev_key and _dev_key(e.get("developer", "")) != dev_key:
                    continue
                if temp_c is not None and _num(e.get("temp_c")) not in (None, temp_c):
                    continue
                t = _num(e.get("minutes"))
                ei = _num(e.get("ei")) or (iso if gname == "normal" else None)
                if t and ei:
                    groups.setdefault(lname, set()).add((t, round(math.log2(ei / iso), 3)))
    return {k: sorted(v) for k, v in groups.items()}


def bw_push_rows(b, cfg, m, ref, to_samples, fog, v):
    """Developer-time families -> push rows (see README, B&W push convention)."""
    facts = m.get("facts") or {}
    dev = facts.get("dev_times") or {}
    files = [f for f in dg.curve_files(cfg["id"], "curves_dev") if "_120" not in f]
    if not files:
        return []
    tab0 = dg.table(cfg["id"], "curves.csv")
    same = None
    for f in files:
        t = dg.table(cfg["id"], f)
        if t is not None and len(t["log_h"]) == len(tab0["log_h"]) and np.allclose(np.nan_to_num(t["D"]), np.nan_to_num(tab0["D"])):
            same = f
    if same is None:
        return []
    fam = same[len("curves_dev"):-4].split("_", 1)
    t0 = float(fam[0])
    token = fam[1] if len(fam) > 1 else ""
    info = dev.get(same, {})
    dkey = _dev_key(info.get("developer", token.split("_")[0]))
    temp = _num(info.get("temp_c"))
    iso = float(cfg["iso"])
    groups = _push_points(facts, dkey, temp, iso)
    best = None
    normals = {g: [t for t, st in pts if st == 0] for g, pts in groups.items()}
    for gname, pts in groups.items():
        up = [(t, st) for t, st in pts if st > 0]
        tn = normals.get(gname) or next((v for g, v in normals.items() if v and g.split("_")[0] == gname.split("_")[0]), None) \
            or next((v for v in normals.values() if v), None)
        if tn and up and (best is None or len(up) > len(best[2])):
            best = (gname, min(tn), up)
    if best:
        gname, tn, up = best
        us = np.array([0.0] + [math.log2(t / tn) for t, _ in up])
        ss = np.array([0.0] + [st for _, st in up])
        o = np.argsort(us)
        us, ss = us[o], ss[o]
        keep = np.concatenate([[True], np.diff(us) > 1e-6])
        us, ss = us[keep], ss[keep]
        slope_hi = (ss[-1] - ss[-2]) / (us[-1] - us[-2]) if len(us) > 1 else 1.0
        slope_lo = (ss[1] - ss[0]) / (us[1] - us[0]) if len(us) > 1 else 1.0

        def to_stops(t):
            u = math.log2(t / t0)
            if u < us[0]:
                return slope_lo * u
            if u > us[-1]:
                return ss[-1] + slope_hi * (u - us[-1])
            return float(np.interp(u, us, ss))
        how = (f"stops from the datasheet push table ({gname}, {dkey}, {temp:g} C; normal {tn:g} min; "
               + ", ".join(f"{t:g} min = {st:+g}" for t, st in up)
               + f"), applied to the time ratio t / {t0:g} min of the curve family, linear in log2 time")
    else:
        def to_stops(t):
            return math.log2(t / t0)
        how = f"stops = log2(t / {t0:g} min) (no push table entry for this developer)"
    rows = []
    for f in files:
        p = f[len("curves_dev"):-4].split("_", 1)
        if (p[1] if len(p) > 1 else "") != token or f == same:
            continue
        t = float(p[0])
        tab = dg.table(cfg["id"], f)
        x, d = dg.series(tab, "log_h", "D")
        stops = round(to_stops(t), 3)
        s = (to_samples(x, d) - fog) / v
        rows.append({"stops": stops, "samples": [s] * 3, "gamma": 0.0, "toe_shift": 0.0, "fog": 0.0})
    rows.sort(key=lambda r: r["stops"])
    if rows:
        b.note(f"push_pull: datasheet developer-time family {info.get('developer', token)} {temp or ''} C, normal "
               f"{t0:g} min = curves; one row per other time; {how}; curves on the base log H axis")
    return rows


WEDGE_LOG_UNITS = 2.0  # assumed log10 range of a 0-1 Ilford wedge spectrogram axis [I]
WEDGE_SOURCE_K = 2850.0  # "Wedge spectrogram to tungsten light (2850K)" (Ilford sheets)


def planck_rel(t_k):
    """Planck spectral radiance on WL, 1 at 560 nm."""
    lam = WL * 1e-9
    e = 1.0 / (lam ** 5 * (np.exp(1.4387769e-2 / (lam * t_k)) - 1.0))
    return e / np.interp(560.0, WL, e)


def panchromatic_estimate():
    return spectrum_on_grid([400, 450, 500, 550, 600, 650, 680, 700], [1.8, 2.0, 1.9, 1.9, 2.0, 1.9, 1.2, 0.2])


def paper_estimate():
    return spectrum_on_grid([380, 420, 450, 480, 520, 560, 580], [1.6, 2.0, 2.0, 1.8, 1.5, 0.5, -1.0])


def _bridge_gaps(nm, y, gap_nm=20.0, depth=2.0):
    """A log sensitivity curve drawn in pieces (it leaves the plot at the bottom
    between them): fill each gap wider than gap_nm with a floor `depth` log
    units under the lower edge, so the interpolation does not invent
    sensitivity there [I]."""
    nm, y = np.asarray(nm, float), np.asarray(y, float)
    out_x, out_y = [nm[0]], [y[0]]
    for k in range(1, len(nm)):
        if nm[k] - nm[k - 1] > gap_nm:
            floor = min(y[k - 1], y[k]) - depth
            out_x += [nm[k - 1] + 5.0, nm[k] - 5.0]
            out_y += [floor, floor]
        out_x.append(nm[k]); out_y.append(y[k])
    return np.array(out_x), np.array(out_y)


def sheet_colour(b, cfg):
    """Colour stock from digitized sheet: sensitivity, isolated dyes, Status curves."""
    sid = cfg["id"]
    m = dg.meta(sid)
    kind = cfg["kind"]
    b.urls += [d["url"] for d in m.get("documents", []) if d.get("url")]
    st = "A" if kind in ("Reversal", "Print_Film", "Paper") else "M"
    dyes = dg.table(sid, "dye.csv")
    sens = dg.table(sid, "sensitivity.csv")
    curv = dg.table(sid, "curves.csv")
    donor = None
    if cfg.get("dye_from"):
        # the sheet prints sensitivity, midscale and D-min but no isolated dyes
        dn = sfprofile.load(cfg["dye_from"].split(":", 1)[1])
        dye, peak = dn["dye"], np.ones(3)
        ls = np.array([spectrum_on_grid(*_bridge_gaps(*dg.series(sens, "nm", c))) for c in ("B", "G", "R")])
        dmin = spectrum_on_grid(*dg.series(dyes, "nm", "dmin"), kind="dens") if dyes is not None and "dmin" in dyes else None
        b.urls.append(f"{sfprofile.SF_REPO} (profile {dn['name']}.json, dye spectra only)")
        b.licence_sf = True
        b.note(f"dye_density: spektrafilm {dn['name']} dyes (same maker and generation; this sheet prints no isolated "
               f"dye spectra), peak-normalized; sensitivity, D-min and midscale from the sheet")
        dyes = dyes or {}
    elif cfg.get("spectral_from"):
        donor = sfprofile.load(cfg["spectral_from"].split(":", 1)[1])
        dye, peak, dmin, ls = donor["dye"], np.ones(3), donor["dmin"], donor["log_sensitivity"]
        dyes = {}
        b.urls.append(f"{sfprofile.SF_REPO} (profile {donor['name']}.json, spectral data only)")
        b.licence_sf = True
        b.note(f"spectral: estimated, taken from spektrafilm {donor['name']} (no published spectral data for this stock)")
    else:
        if dyes is None or not all(c in dyes for c in ("Y", "M", "C")):
            raise SystemExit(f"{sid}: needs isolated dye curves")
        dye = np.array([spectrum_on_grid(*dg.series(dyes, "nm", c), kind="dens") for c in ("Y", "M", "C")])
        peak = dye.max(1)
        dye = dye / peak[:, None]
        ls = np.array([spectrum_on_grid(*_bridge_gaps(*dg.series(sens, "nm", c))) for c in ("B", "G", "R")])
        dmin = spectrum_on_grid(*dg.series(dyes, "nm", "dmin"), kind="dens") if "dmin" in dyes else None
    unshift = cfg.get("unshift", {})
    xs = [dg.series(curv, "log_h", c) for c in ("B", "G", "R")]
    xs = [(x + unshift.get(c, 0.0), y) for (x, y), c in zip(xs, "BGR")]
    if unshift:
        b.note(f"curves: datasheet shift of the plotted curves removed ({unshift} log H, as the sheet states)")
    lo = max(x[0] for x, _ in xs)
    hi = min(x[-1] for x, _ in xs)
    if kind == "Print_Film":
        anchor = donor if donor is not None else sfprofile.load("kodak_2383")
        g0 = status_curves(anchor["dye"], anchor["dmin"], anchor["curves"], "A")[1]
        target = float(np.interp(0.0, anchor["log_h"], g0))
        ref = float(np.interp(target, xs[1][1], xs[1][0]))
        how = f"print film: 0 = where G reaches {target:.3f} Status A, the G density of {anchor['name']} at its 0"
    elif kind == "Reversal" and datasheet_ref(m) is None:
        # The ISO 2240 speed point is not the gray card of a slide (Velvia: G
        # 1.16, 0.46 D denser than Provia). 0 = where G reads Provia's gray
        # card (0.70 Status A, REPORT.md) + 0.1 D: about 1/3 stop dense at box
        # speed, the common EI 40 rating of Velvia 50 [I].
        target = 0.80
        ref = float(np.interp(-target, -xs[1][1], xs[1][0]))  # reversal: density falls with exposure
        how = f"reversal: 0 = where G reaches {target:.2f} Status A, Provia's gray card + 0.1 D"
        if axis_is_absolute(m):
            b.ref_abs = (ref, "sheet_axis")
    else:
        ref, how = _abs_ref(cfg, m, xs[1][0], xs[1][1], kind)
        if axis_is_absolute(m) and ref is not None:
            b.ref_abs = (ref, "datasheet" if datasheet_ref(m) is not None else "sheet_axis")
    grid_abs = np.arange(lo, hi + 1e-9, LOG_H_STEP)
    D = np.array([np.interp(grid_abs, x, y) for x, y in xs])  # B, G, R Status densities
    if dmin is None:
        # flat base 0.08 [I] plus residual dyes solved to give the toe Status densities of the sheet
        toe = D.min(axis=1)
        base0 = np.full(81, 0.08)
        r_ = dm.responsivity(st)

        def ft(aa):
            spec = base0 + aa @ dye
            return -np.log10((r_ * 10.0 ** (-spec)).sum(1) / r_.sum(1)) - toe
        a0 = least_squares(ft, np.full(3, 0.03), bounds=(0, 2)).x
        dmin = base0 + a0 @ dye
        b.note(f"dmin: estimated = flat 0.08 base + residual dyes {np.round(a0, 3).tolist()} (Y,M,C) solved to give the "
               f"sheet's toe Status {st} densities {np.round(toe, 3).tolist()} (B,G,R)")
    elif cfg.get("dye_from"):
        toe = D.min(axis=1)
        if np.any(status_of(dmin, st) > toe + 0.01):
            spec_tmp = {"dmin": dmin, "dye_density": dye, "midscale_neutral": np.zeros(81)}
            dmin_to_sheet_toe(b, sid, spec_tmp, st)
            dmin = spec_tmp["dmin"]
            b.midscale_corr = -spec_tmp["midscale_neutral"]
    # solve dye amounts per log H so that Status densities match the sheet
    amounts = np.zeros_like(D)
    a = np.maximum(D - status_of(dmin, st)[:, None], 0.0)[:, 0]
    r = dm.responsivity(st)
    for k in range(D.shape[1]):
        target = D[:, k]

        def f(aa):
            spec = dmin + aa @ dye
            return -np.log10((r * 10.0 ** (-spec)).sum(1) / r.sum(1)) - target

        sol = least_squares(f, np.maximum(a, 0), bounds=(0, 10))
        a = sol.x
        amounts[:, k] = a
    rel = grid_abs - ref
    grid = _grid(math.floor((rel[0]) / LOG_H_STEP) * LOG_H_STEP, math.ceil(rel[-1] / LOG_H_STEP) * LOG_H_STEP)
    samples = [_resample(rel, amounts[i], grid) for i in range(3)]
    descending = kind == "Reversal"
    model, subs, err = model_and_sublayers(grid, samples, descending)
    curves = {"log_h_min": float(grid[0]), "log_h_step": LOG_H_STEP, "dmin_included": False,
              "samples": samples, "model": model, "sublayers": subs}
    mid = dyes.get("midscale")
    if mid is not None and np.isfinite(mid).sum() > 10:
        midscale = spectrum_on_grid(*dg.series(dyes, "nm", "midscale"), kind="dens") - getattr(b, "midscale_corr", 0.0)
    else:
        midscale = dmin + np.array([np.interp(0.0, grid, s) for s in samples]) @ dye
    spectral = {"log_sensitivity": ls, "sensitivity_density_ref": _num(m.get("sensitivity_density_ref")) or 1.0,
                "dye_density": dye, "dmin": dmin, "midscale_neutral": midscale, "masking_mode": ""}
    if donor is None:
        b.note(f"spectral: digitized datasheet sensitivity and isolated dyes (peak-normalized; peaks {np.round(peak, 3).tolist()})")
    b.note(f"spectral data and dyes as above; "
           f"curves: datasheet Status {st} densities converted to dye amounts per log H by solving "
           f"Status{st}(dmin + sum a_i dye_i) = D_sheet; log H relative to {ref:+.3f} ({how}); cdf3 fit max err {err:.3f}")
    b.grades["spectral"] = "C" if donor is not None else "B"
    b.grades["curves"] = "B"
    return spectral, curves, [], np.ones(3)
