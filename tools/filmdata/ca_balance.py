"""Gray balance of Crystal Archive Type II curves for the Fuji negative system.

Crystal Archive has no characteristic curves in any Fujifilm sheet; its
curves are the spektrafilm profile (CC BY-SA). Its spectral sensitivity and
dye density follow bulletin AF3-190U2 (checked). With these curves a camera
gray scale of the Fuji negatives (Pro 400H, Pro 160NS, Superia X-TRA 400,
C200) prints with yellow highlights (gray ramp C* 6.8-9.2); a lab would not
accept that from one maker's negative-paper system.

This tool replaces the B and R paper curves (G kept, gray card kept) so that
the mean camera gray scale of the Fuji negatives prints as a visual neutral
(D50, Bradford to paper white): per negative, the print log exposure of each
layer at nominal lights (enlarger lamp, gray card at the 0.745 aim), the B and
R dye amounts that view neutral with the G dye of the paper's own G curve,
mapped back to print log H and averaged over the negatives. Outside the range
the negatives reach, the paper-alone gray balance (a neutral log exposure
step on all layers views neutral) joins. --half highlights changes only print
log H below the gray card aim (paper white side), --weight blends with the
profile curve. --mode paper uses the paper-alone gray balance everywhere.

    python -I tools/filmdata/ca_balance.py                       # report only
    python -I tools/filmdata/ca_balance.py --out <file.json>     # write a stock JSON
"""

import argparse
import copy
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from jsonfmt import dump_json, r  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PAPER = "fujifilm_crystal_archive_typeii"
FUJI = ["fujifilm_pro_400h", "fujifilm_pro_160ns", "fujifilm_superia_xtra_400", "fujifilm_c200"]
AIM = 0.745  # visual density of the gray card above paper white (src/film PAPER_AIM)
BRAD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])

COMMON = json.load(open(os.path.join(ROOT, "data/film/common.json")))
ILL = {i["id"]: np.array(i["spd"], float) for i in COMMON["illuminants"]}
DEN = {i["id"]: np.array(i["response"], float) for i in COMMON["densitometers"]}
CMF = np.array(COMMON["cmf_xyz"], float)


class Stock:
    def __init__(self, d):
        self.d = d
        sp = d["spectral"]
        ls = np.array(sp["log_sensitivity"], float)
        self.sens = np.where(ls < -20, 0, 10 ** (ls - ls.max(axis=1, keepdims=True)))
        self.dye = np.array(sp["dye_density"], float)
        self.dmin = np.array(sp["dmin"], float)
        c = d["curves"]
        self.net = np.maximum(np.array(c["samples"], float), 0)
        self.x = c["log_h_min"] + c["log_h_step"] * np.arange(self.net.shape[1])
        self.dens = DEN["status_a" if d["densitometry"] == "Status_A" else "status_m"]

    @staticmethod
    def load(sid):
        return Stock(json.load(open(os.path.join(ROOT, "data/film/stocks", sid + ".json"))))

    def net3(self, L):
        return np.stack([np.interp(L, self.x, self.net[i]) for i in range(3)], -1)

    def spec(self, c):
        return c @ self.dye + self.dmin

    def density(self, c):
        return -np.log10((10 ** -self.spec(c)) @ self.dens.T / self.dens.sum(1))

    def logh_for(self, j, t):
        return np.interp(t, self.net[j], self.x)


def view_xyz(p, light, c):
    return (light * 10 ** -p.spec(c)) @ CMF.T


def newton(res, x, n):
    for _ in range(50):
        f = res(x)
        J = np.zeros((n, n))
        for m in range(n):
            e = x.copy()
            e[m] += 1e-5
            J[:, m] = (res(e) - f) / 1e-5
        dx = np.linalg.solve(J, f)
        x = x - dx
        if np.abs(dx).sum() < 1e-10:
            break
    return x


class View:
    def __init__(self, prt, view="D50"):
        self.prt = prt
        self.light = ILL[view] / (ILL[view] @ CMF[1])
        self.wl = BRAD @ view_xyz(prt, self.light, np.zeros(3))

    def cone(self, c):
        return BRAD @ view_xyz(self.prt, self.light, c) / self.wl

    def gray(self, d):
        t = np.log10(10 ** -d)
        return newton(lambda c: np.log10(np.maximum(self.cone(c), 1e-12)) - t, np.full(3, 0.9 * d), 3)

    def neutral_br(self, g):
        """B and R dye amounts that view neutral with G dye amount g."""
        def res(br):
            l = self.cone(np.array([br[0], g, br[1]]))
            return np.log10(np.maximum(l[[0, 2]], 1e-12)) - np.log10(max(l[1], 1e-12))
        return np.maximum(newton(res, np.array([g, g]), 2), 0)


def paper_alone(prt, v, aim):
    """B, R curves for which a neutral log exposure step from the aim views neutral."""
    t = prt.x - aim[1]
    br = np.array([v.neutral_br(g) if g > 1e-4 else np.zeros(2) for g in prt.net[1]])
    out = prt.net.copy()
    out[0] = np.interp(prt.x - aim[0], t, br[:, 0])
    out[2] = np.interp(prt.x - aim[2], t, br[:, 1])
    return np.maximum.accumulate(np.maximum(out, 0), axis=1)


def system(prt, v, aim, negs, lamp):
    """B, R curves for which the mean camera gray scale of negs views neutral."""
    alone = paper_alone(prt, v, aim)
    w = lamp * prt.sens
    req = {0: [], 2: []}
    for neg in negs:
        L = np.log10(2) * np.arange(-9, 6.01, 0.05)
        pe = np.log10((10 ** -neg.spec(neg.net3(L))) @ w.T / w.sum(1))
        pe = pe - np.log10((10 ** -neg.spec(neg.net3(0.0))) @ w.T / w.sum(1)) + aim
        g = np.interp(pe[:, 1], prt.x, prt.net[1])
        keep = g > 2e-3
        pe, g = pe[keep], g[keep]
        br = np.array([v.neutral_br(gi) for gi in g])
        for jj, j in ((0, 0), (1, 2)):
            tj = pe[:, j] - aim[j]
            o = np.argsort(tj)
            tj, val = tj[o], np.maximum.accumulate(br[o, jj])
            tt = prt.x - aim[j]
            y = np.interp(tt, tj, val)
            a_lo, a_hi = np.interp(tj[0], tt, alone[j]), np.interp(tj[-1], tt, alone[j])
            lo = alone[j] + (val[0] - a_lo) * np.clip(alone[j] / max(a_lo, 1e-6), 0, 1)
            y = np.where(tt < tj[0], np.maximum(lo, 0), y)
            y = np.where(tt > tj[-1], alone[j] + val[-1] - a_hi, y)
            req[j].append(y)
    out = alone.copy()
    for j in (0, 2):
        out[j] = np.maximum.accumulate(np.maximum(np.mean(req[j], 0), 0))
    return out


def balance(d, mode="fuji", half="highlights", weight=1.0, negs=None):
    prt = Stock(d)
    v = View(prt)
    gray = v.gray(AIM)
    aim = np.array([prt.logh_for(j, gray[j]) for j in range(3)])
    if mode == "paper":
        tgt = paper_alone(prt, v, aim)
    else:
        lamp = ILL[d.get("balance_illuminant") or "enlarger"]
        tgt = system(prt, v, aim, [Stock.load(n) for n in (negs or FUJI)], lamp)
    out = prt.net.copy()
    for j in (0, 2):
        m = prt.x < aim[j] if half == "highlights" else np.ones_like(prt.x, bool)
        out[j] = np.where(m, (1 - weight) * prt.net[j] + weight * tgt[j], prt.net[j])
        out[j] = np.maximum.accumulate(out[j])
    return out, prt, aim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fuji", "paper"], default="fuji")
    ap.add_argument("--half", choices=["highlights", "both"], default="highlights")
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--out", help="write the balanced stock JSON here")
    a = ap.parse_args()
    d = json.load(open(os.path.join(ROOT, "data/film/stocks", PAPER + ".json")))
    out, prt, aim = balance(d, a.mode, a.half, a.weight)
    new = Stock(copy.deepcopy(d))
    new.net = out
    print("gray-card aim, print log H B G R:", np.round(aim, 4))
    print("print log H - aim: Status A old -> new, dye amount change B G R")
    for t in [-0.6, -0.45, -0.3, -0.15, 0, 0.15, 0.3, 0.6, 1.2]:
        c0 = np.array([np.interp(aim[j] + t, prt.x, prt.net[j]) for j in range(3)])
        c1 = np.array([np.interp(aim[j] + t, prt.x, out[j]) for j in range(3)])
        print(f"  {t:+.2f}  {np.round(prt.density(c0), 3)} -> {np.round(new.density(c1), 3)}  {np.round(c1 - c0, 3)}")
    if not a.out:
        return
    d["curves"]["samples"] = [r(x, 4) for x in out]
    sl = np.array(d["curves"]["sublayers"], float)
    tot = sl.sum(1)
    for j in range(3):
        sl[j] = np.where(tot[j] > 1e-6, sl[j] / np.maximum(tot[j], 1e-6), 1 / 3) * out[j]
    d["curves"]["sublayers"] = [[r(s, 4) for s in layer] for layer in sl]
    what = "highlight half (print log H below the gray-card aim)" if a.half == "highlights" else "whole curve"
    src = "the mean camera gray scale of " + ", ".join(FUJI) if a.mode == "fuji" else "a neutral exposure step"
    d["provenance"]["notes"] += (
        f" curves B, R: gray balanced (tools/filmdata/ca_balance.py, {what}, weight {a.weight:g}) so that {src} "
        "prints a visual neutral under D50 at nominal lights; G and the gray card kept; the cdf3 model is the profile's.")
    with open(a.out, "w") as f:
        f.write(dump_json(d))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
