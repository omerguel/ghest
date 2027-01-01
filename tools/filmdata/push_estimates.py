"""Per-stock push / pull rows of the colour negatives without push curves.

Only Kodak Portra 800 (E-4040) publishes push 1 / push 2 curves (digitized,
tools/filmdata/digitized/kodak_portra_800). The other colour negatives had one
template row set for every stock. This
tool writes full per-layer push curves (D'_j(x) = fog_j + gamma_j * D_j(x -
toe_j) of the stock's own curves, samples on the stock grid) from:

- C-41, Kodak (Portra 160 / 400 / 400NC / 400VC, Ektar 100, Gold 200,
  UltraMax 400) and Fuji: the per-layer morph fitted to the Portra 800 push
  curves in its stock file. Kodak Z-131 gives the Portra films the same push
  times (+30 s per stop on 3:15); the other C-41 stocks have no published
  push data and share that process. Pull 1 = the inverse of push 1.
- ECN-2, Vision3: Kodak's push / pull page for its colour negatives
  (https://www.kodak.com/en/motion/page/push-pull-processing): development
  180 s normal, 150 s pull 1, 220 s push 1, 280 s push 2; ER speed gain
  "less than 1/3 stop" (push 1), "around 1/2 stop" (push 2); push makes
  red-to-blue and green-to-blue contrast mismatches (yellow highlights, blue
  shadows), pull the opposite. Gamma is not published: the Portra 800 C-41
  gain (green / red) times the square root of the development time ratio
  (C-41 push 1 / 2 = +15 / +31 % time; ECN-2 +22 / +56 %), blue rising 40 %
  less.
- CineStill 800T (Vision3 500T emulsion in C-41): the C-41 push times and
  gammas, with the Vision3 blue mismatch.

The engine still applies its push semantics on top (rated speed EI x 2^n,
the gray card kept by a common shift, prepare.blood push_morph).

python -I tools/filmdata/push_estimates.py      # rewrites push_pull + note (idempotent)
"""

import json
import os
import re

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STOCKS = os.path.join(ROOT, "data", "film", "stocks")

C41 = ["kodak_portra_160", "kodak_portra_400", "kodak_portra_400nc", "kodak_portra_400vc", "kodak_ektar_100",
       "kodak_gold_200", "kodak_ultramax_400", "fujifilm_pro_400h", "fujifilm_pro_160ns",
       "fujifilm_superia_xtra_400", "fujifilm_c200"]
ECN2 = ["kodak_vision3_50d_5203", "kodak_vision3_250d_5207", "kodak_vision3_200t_5213", "kodak_vision3_500t_5219"]
CINESTILL = ["cinestill_800t"]

NOTE_RE = re.compile(r"push_pull: estimated morph rows.*?(?:pull -1 = inverse of push \+1|\(tools/filmdata/push_estimates\.py\))\.?")


def load(sid):
    path = os.path.join(STOCKS, sid + ".json")
    return path, open(path).read()


def curves(d):
    c = d["curves"]
    s = np.array(c["samples"], float)
    x = c["log_h_min"] + c["log_h_step"] * np.arange(s.shape[1])
    return x, s


def fit_portra800():
    """Per-layer (gamma, toe_shift, fog) of the Portra 800 push rows against its base curves."""
    _, text = load("kodak_portra_800")
    d = json.loads(text)
    x, s = curves(d)
    out = {}
    sel = (x > -2.0) & (x < 2.0)
    for r in d["push_pull"]:
        rs = np.array(r["samples"], float)
        par = []
        for j in range(3):
            best = None
            for t in np.arange(-0.4, 0.2001, 0.0025):
                b = np.interp(x[sel] - t, x, s[j])
                g = float(b @ rs[j][sel] / max(b @ b, 1e-12))  # fog 0, as the rows are written
                e = float(np.sum((g * b - rs[j][sel]) ** 2))
                if best is None or e < best[0]:
                    best = (e, g, t, 0.0)
            par.append(best[1:])
        out[int(r["stops"])] = par
    return out


def table():
    p8 = fit_portra800()
    c41 = {s: [(g, t, 0.0) for g, t, _ in p8[s]] for s in (1, 2)}
    c41[-1] = [(1 / g, -t, 0.0) for g, t, _ in c41[1]]
    # ECN-2: the C-41 gamma gain (green / red) times the square root of the
    # development time ratio (the gain per second falls with time), blue 40 % less.
    gm = {st: float(np.mean([p[0] for p in c41[st][1:]])) for st in (1, 2)}

    def ecn(st, dt_ecn, dt_c41, toe, sign=1):
        g = 1 + sign * (gm[st] - 1) * np.sqrt(dt_ecn / dt_c41)
        gb = 1 + 0.6 * (g - 1)
        return [(gb, toe, 0.0), (g, toe, 0.0), (g, toe, 0.0)]
    # Push 1 / 2: 220 / 280 s for 180 s (C-41: +30 / +60 s on 195 s); pull 1:
    # 150 s, contrast down, blue less (yellow shadows, blue highlights).
    ecn2 = {1: ecn(1, 40 / 180, 30 / 195, -0.09), 2: ecn(2, 100 / 180, 60 / 195, -0.15), -1: ecn(1, 30 / 180, 30 / 195, 0.07, -1)}
    # CineStill: C-41 times and green / red gammas, the Vision3 blue mismatch.
    cs = {}
    for s in (1, 2, -1):
        g = float(np.mean([p[0] for p in c41[s][1:]]))
        t = float(np.mean([p[1] for p in c41[s]]))
        gb = 1 + 0.6 * (g - 1)
        cs[s] = [(gb, t, 0.0), (g, t, 0.0), (g, t, 0.0)]
    return c41, ecn2, cs


def fmt(v):
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def balance(x, s, stops, par):
    """Per-layer toe shifts that keep the gray card neutral at the rated speed.

    The engine exposes a push of n stops n stops less and shifts every layer
    by one common amount solved on green (prepare.blood push_morph); here blue
    and red get their own toe so that they reach their normal gray density
    there too. The push then changes contrast per layer above and below the
    gray card (the published mismatch) without a cast at the gray card,
    which the lab would take out anyway.
    """
    lp = -0.30103 * stops

    def solve(j, g, target, t_fixed):
        lo, hi = -3.0, 3.0
        for _ in range(60):
            m = (lo + hi) / 2
            if g * np.interp(lp - t_fixed - m, x, s[j]) > target:
                lo = m
            else:
                hi = m
        return (lo + hi) / 2
    g1, t1, _ = par[1]
    shift = solve(1, g1, np.interp(0.0, x, s[1]), t1)  # the engine's common shift
    out = []
    for j in range(3):
        g, t, fo = par[j]
        if j != 1:
            t = solve(j, g, np.interp(0.0, x, s[j]), shift)  # g_j D_j(lp - t_j - shift) = D_j(0)
        out.append((g, t, fo))
    return out


def rows_text(d, par):
    x, s = curves(d)
    out = []
    for stops in (-1, 1, 2):
        lines = []
        bal = balance(x, s, stops, par[stops])
        for j in range(3):
            g, t, fo = bal[j]
            y = fo + g * np.interp(x - t, x, s[j])
            lines.append("\t\t\t\t[" + ", ".join(fmt(v) for v in y) + "]")
        gm = float(np.mean([p[0] for p in bal]))
        tm = float(np.mean([p[1] for p in bal]))
        out.append("\t\t{\n\t\t\t\"stops\": %d,\n\t\t\t\"samples\": [\n%s\n\t\t\t],\n\t\t\t\"gamma\": %s,\n\t\t\t\"toe_shift\": %s,\n\t\t\t\"fog\": 0\n\t\t}"
                   % (stops, ",\n".join(lines), fmt(gm), fmt(tm)))
    return "\t\"push_pull\": [\n" + ",\n".join(out) + "\n\t],"


def note(kind, par):
    def p(s):
        return "/".join(f"{g:.3f}" for g, _, _ in par[s]) + f" toe {par[s][1][1]:+.3f}"
    src = {
        "c41": "per-layer morph of the Portra 800 push curves (E-4040; Kodak Z-131: same push times for Portra), C-41 process data, no push data of this stock",
        "ecn2": "Kodak push / pull page for ECN-2 colour negatives: push 1 / 2 = 220 / 280 s for 180 s, ER speed gain < 1/3 / ~1/2 stop, blue contrast rises less (yellow highlights, blue shadows); gamma: the Portra 800 C-41 gain times the square root of the development time ratio",
        "cinestill": "Vision3 500T emulsion in C-41: C-41 push gammas (Portra 800 data) with the Vision3 blue mismatch (Kodak ECN-2 push page)",
    }[kind]
    return (f"push_pull: estimated morph rows, full per-layer curves D'(x) = gamma * D(x - toe_shift) of this stock "
            f"(gamma B/G/R, green toe log H): push +1 {p(1)}; push +2 {p(2)}; pull -1 {p(-1)}; from {src}; blue and red "
            f"toes set so the gray card at the rated speed keeps its normal density in every layer "
            f"(tools/filmdata/push_estimates.py).")


def apply(sid, kind, par):
    path, text = load(sid)
    d = json.loads(text)
    m = re.search(r'\t"push_pull": \[\n.*?\n\t\],', text, re.S)
    text = text[:m.start()] + rows_text(d, par) + text[m.end():]
    notes = d["provenance"]["notes"]
    new = note(kind, par)
    nn = NOTE_RE.sub(new, notes) if NOTE_RE.search(notes) else notes.rstrip(" .") + ". " + new
    text = text.replace(json.dumps(notes, ensure_ascii=False)[1:-1], json.dumps(nn, ensure_ascii=False)[1:-1])
    json.loads(text)
    open(path, "w").write(text)


def main():
    c41, ecn2, cs = table()
    for sid in C41:
        apply(sid, "c41", c41)
    for sid in ECN2:
        apply(sid, "ecn2", ecn2)
    for sid in CINESTILL:
        apply(sid, "cinestill", cs)
    for name, par in (("C-41", c41), ("ECN-2", ecn2), ("CineStill", cs)):
        print(name, {s: [tuple(round(v, 3) for v in q) for q in par[s]] for s in (-1, 1, 2)})


if __name__ == "__main__":
    main()
