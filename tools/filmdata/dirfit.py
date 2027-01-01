"""Per-stock DIR coupler fit (matrix scale per receiver layer and radius).

Our own CPU model of the development step of the engine (docs/film/engine.md,
"Chain" stages 5-6; same equations as DevModel in src/film/calibrate.blood):

    Q_k = C_k(L_k)            (reversal: Dmax_k - C_k(L_k)), blurred in space
    D_i = C0_i(L_i - sum_k M_ki Q_k)

with C0 the pre-coupler curves that keep the neutral scale on the datasheet
curve C. matrix[k][i] = M_ki (donor k, receiver i), curve units.

Fit target: the datasheet MTF. For a neutral sinusoid of small amplitude around
the mid-gray exposure the model gives, per layer i,

    MTF_i(f) = O_i(f) * (1 - a_i G(f)) / (1 - a_i),   a_i = sum_k M_ki C_k'(0)

G = (1 - w) exp(-2 pi^2 r^2 f^2) + w / (1 + (2 pi t f)^2)^1.5 (Gaussian sigma r
plus the 2D exponential tail t = 200 um, weight w = 0.06), O_i = exp(-(f / fc_i)^beta)
the optical (scatter) MTF. The bump above 100 % fixes a_i, its position fixes
r. M = M0 * diag(d): the receiver columns of the start matrix (spektrafilm's
published default couplers) are scaled by d_i, so the interlayer structure is
kept and its strength follows the measured self-inhibition.

Saturation check: ColorChecker (BabelColor average) under the balance light,
layer exposures from our spectral sensitivities, developed with and without the
fitted DIR; ratio of the chroma of the Status densities (density minus its
mean, relative to a gray of the same mean) = interimage saturation gain.

Run: /tmp/filmdata_venv/bin/python tools/filmdata/dirfit.py   (prints a table)
build.py imports fit_stock().
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import least_squares

import densitometry as dm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WL = dm.WL
TAIL_UM, TAIL_W = 200.0, 0.06
R_MIN, R_MAX = 8.0, 40.0  # um, plausible inhibitor diffusion (sigma) range [I]
A_MAX = 0.6  # self-inhibition at mid-gray; above it the pre-coupler curve folds


# --- development model ------------------------------------------------------

class Dev:
    """Uniform-field development with DIR couplers (no spatial blur)."""

    def __init__(self, samples, log_h_min, step, m, reversal):
        self.C = np.asarray(samples, float)  # (3, n) dye amounts on the neutral scale
        self.n = self.C.shape[1]
        self.L = log_h_min + step * np.arange(self.n)
        self.m = np.asarray(m, float)  # m[i][k]: from layer k onto layer i
        self.rev = reversal
        self.qmax = self.C.max(axis=1)
        q = self.q(self.C)
        x = self.L[None, :] - self.m @ q
        self.X = np.maximum.accumulate(x, axis=1)  # pre-coupler exposure, monotone (fold safety)

    def q(self, c):
        return np.maximum(self.qmax[:, None] - c, 0) if self.rev else c

    def curve(self, i, L):
        return np.interp(L, self.L, self.C[i])

    def dye(self, L):
        """L: (3, ...) per-layer log H -> dye amounts (3, ...)."""
        L = np.asarray(L, float)
        c = np.array([self.curve(i, L[i]) for i in range(3)])
        q = self.q(c.reshape(3, -1)).reshape(c.shape)
        x = L - np.tensordot(self.m, q, axes=(1, 0))
        out = np.empty_like(c)
        for i in range(3):
            pos = np.interp(x[i], self.X[i], np.arange(self.n))
            out[i] = np.interp(pos, np.arange(self.n), self.C[i])
        return out


def slopes(samples, log_h_min, step, at=0.0, reversal=False):
    """dC_k/dL at log H `at` (curve units per log H); reversal: dQ/dL (positive)."""
    C = np.asarray(samples, float)
    L = log_h_min + step * np.arange(C.shape[1])
    g = np.array([np.interp(at, L, np.gradient(c, L)) for c in C])
    return -g if reversal else g


# --- MTF model --------------------------------------------------------------

def g_of_f(f, r_um):
    f_mm = np.asarray(f) / 1000.0  # cycles per um
    gauss = np.exp(-2.0 * math.pi ** 2 * r_um ** 2 * f_mm ** 2)
    tail = 1.0 / (1.0 + (2.0 * math.pi * TAIL_UM * f_mm) ** 2) ** 1.5
    return (1.0 - TAIL_W) * gauss + TAIL_W * tail


def mtf_model(f, a, r_um, fc, beta):
    o = np.exp(-(np.asarray(f) / fc) ** beta)
    return o * (1.0 - a * g_of_f(f, r_um)) / (1.0 - a)


def fit_mtf(freq, resp, gam, m0, single):
    """Fit d (3 receiver scales), r, fc (3), beta to the datasheet MTF rows.

    gam: C_k'(0); m0[i][k] start matrix; a_i = d_i * sum_k m0[i][k] gam_k.
    single: one published curve (same in all rows) -> one d and one fc.
    """
    freq = np.asarray(freq, float)
    resp = np.asarray(resp, float)
    base = m0 @ gam  # a_i at d = 1
    rows = [1] if single else [0, 1, 2]

    def unpack(p):
        if single:
            d = np.full(3, p[0])
            r, fc, beta = p[1], np.full(3, p[2]), p[3]
        else:
            d, r, fc, beta = p[0:3], p[3], p[4:7], p[7]
        return d, r, fc, beta

    def res(p):
        d, r, fc, beta = unpack(p)
        out = []
        for i in rows:
            a = min(d[i] * base[i], A_MAX)
            out.append(mtf_model(freq, a, r, fc[i], beta) - resp[i])
        return np.concatenate(out)

    dmax = A_MAX / max(base.max(), 1e-6)
    if single:
        p0, lo, hi = [min(1.0, dmax), 15.0, 60.0, 1.5], [0.0, R_MIN, 5.0, 0.8], [dmax, R_MAX, 400.0, 2.5]
    else:
        p0 = [min(1.0, dmax)] * 3 + [15.0, 60.0, 60.0, 60.0, 1.5]
        lo = [0.0, 0.0, 0.0, R_MIN, 5.0, 5.0, 5.0, 0.8]
        hi = [A_MAX / max(b, 1e-6) for b in base] + [R_MAX, 400.0, 400.0, 400.0, 2.5]
    best = None
    for r0 in (10.0, 20.0, 35.0):
        p0[1 if single else 3] = r0
        s = least_squares(res, p0, bounds=(lo, hi))
        if best is None or s.cost < best.cost:
            best = s
    d, r, fc, beta = unpack(best.x)
    rms = float(np.sqrt(np.mean(best.fun ** 2)))
    return d, r, fc, beta, rms, base * d


# --- saturation check ---------------------------------------------------------

_CC = []


def colorchecker():
    if not _CC:
        import colour
        sds = colour.SDS_COLOURCHECKERS["BabelColor Average"]
        refl = np.array([[sd[w] for w in WL] for sd in sds.values()])
        _CC.append((list(sds.keys()), refl))
    return _CC[0]


def common():
    with open(os.path.join(ROOT, "data", "film", "common.json")) as f:
        return json.load(f)


def layer_logh(stock, illum):
    """log10 relative layer exposure of the 24 ColorChecker patches (gray 18 % -> 0)."""
    names, refl = colorchecker()
    s = 10.0 ** np.asarray(stock["spectral"]["log_sensitivity"], float)
    e = illum[None, :] * s  # (3, 81)
    h = refl @ e.T  # (24, 3)
    h0 = 0.18 * e.sum(1)
    return np.log10(np.maximum(h / h0, 1e-6)).T, names  # (3, 24)


def status(stock, amounts, st):
    dye = np.asarray(stock["spectral"]["dye_density"], float)
    dmin = np.asarray(stock["spectral"]["dmin"], float)
    spec = dmin[None, :] + np.asarray(amounts).T @ dye
    r = dm.responsivity(st)
    return (-np.log10((10.0 ** (-spec)) @ r.T / r.sum(1))).T  # (3, N)


def saturation_gain(stock, m, illum_id=None):
    c = common()
    ill = {i["id"]: np.array(i["spd"]) for i in c["illuminants"]}
    illum = ill[illum_id or stock["balance_illuminant"]]
    L, names = layer_logh(stock, illum)
    cu = stock["curves"]
    rev = stock["kind"] == "Reversal"
    st = "M" if stock["densitometry"] == "Status_M" else "A"
    with_dir = Dev(cu["samples"], cu["log_h_min"], cu["log_h_step"], m, rev).dye(L)
    no_dir = Dev(cu["samples"], cu["log_h_min"], cu["log_h_step"], np.zeros((3, 3)), rev).dye(L)
    chroma = []
    for amt in (with_dir, no_dir):
        D = status(stock, amt, st)
        # gray reference: neutral scale at the same mean exposure
        Lg = np.repeat(L.mean(0, keepdims=True), 3, 0)
        Dg = status(stock, Dev(cu["samples"], cu["log_h_min"], cu["log_h_step"], np.zeros((3, 3)), rev).dye(Lg), st)
        diff = (D - D.mean(0)) - (Dg - Dg.mean(0))
        chroma.append(np.sqrt((diff[:, :18] ** 2).sum(0)))  # 18 chromatic patches
    return float(np.mean(chroma[0]) / np.mean(chroma[1])), float(np.mean(chroma[0]))


# --- per stock ---------------------------------------------------------------

def fit_stock(stock, m0_ki):
    """Fit the DIR of one stock from its MTF. m0_ki: start matrix[k][i].

    Returns (matrix[k][i], radius_um, info) or None when the MTF has no bump
    (nothing to fit) or is copied from another stock.
    """
    mt = stock["mtf"]
    if not len(mt["freq_cpmm"]):
        return None
    cu = stock["curves"]
    rev = stock["kind"] == "Reversal"
    gam = slopes(cu["samples"], cu["log_h_min"], cu["log_h_step"], 0.0, rev)
    resp = np.array(mt["response"], float)
    single = bool(np.allclose(resp[0], resp[1]) and np.allclose(resp[1], resp[2]))
    m0 = np.asarray(m0_ki, float).T  # m0[i][k]
    d, r, fc, beta, rms, a = fit_mtf(mt["freq_cpmm"], resp, gam, m0, single)
    m_ki = (m0 * d[:, None]).T
    info = {"d": d, "r": r, "fc": fc, "beta": beta, "rms": rms, "a": a, "gamma": gam, "single": single,
            "bump": resp.max(1)}
    return m_ki, r, info


def main(ids):
    import glob

    import estimates as est
    import sfprofile
    from stocks import BY_ID
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "data", "film", "stocks", "*.json"))):
        s = json.load(open(path))
        if s["kind"] not in ("Negative", "Reversal") or (ids and s["id"] not in ids):
            continue
        cfg = BY_ID[s["id"]]
        peak = sfprofile.load(cfg["source"][3:])["dye_peak"] if cfg["source"].startswith("sf:") else np.ones(3)
        m0 = np.asarray(est.dir_colour(peak)[0]["matrix"])
        res = fit_stock(s, m0)
        sg0, _ = saturation_gain(s, m0.T)
        if res is None:
            print(f"{s['id']:28s} no MTF")
            continue
        m, r, info = res
        sg, ch = saturation_gain(s, m.T)
        rows.append((s["id"], info, sg, sg0))
        print(f"{s['id']:28s} d {np.round(info['d'], 2)} a {np.round(info['a'], 3)} r {info['r']:5.1f} um "
              f"fc {np.round(info['fc'], 0)} beta {info['beta']:.2f} rms {info['rms']:.3f} "
              f"bump {np.round(info['bump'], 2)} sat gain {sg:.3f} (start {sg0:.3f}) chroma {ch:.3f}")
    return rows


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")])
