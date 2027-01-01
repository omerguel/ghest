"""Per-stock interimage (DIR inter-layer) scale.

dirfit.py fits the DIR matrix to the datasheet MTF. An MTF constrains the
self terms (adjacency, gamma) but not the inter-layer terms, so the fitted
matrices give almost the same interimage saturation to every Kodak stock.
This table scales the off-diagonal
terms M_ki (k != i) of the fitted matrix so the stocks follow their known
colour rank (manufacturer descriptions and lab / reviewer consensus): Ektar 100 most saturated,
then Gold 200, Portra 400VC, UltraMax 400, Portra 800, Portra 400, Portra
160 / 400NC; Fuji C200 and Superia saturated consumer stocks, Pro 400H soft,
Pro 160NS the least saturated. The factors are a rank, not a measurement (no ColorChecker
captures per stock exist). The gray scale is unchanged: the engine inverts
the pre-coupler curves for the whole matrix (engine.md, Development model).

python -I tools/filmdata/interimage.py            # apply to data/film/stocks (idempotent)
build.py calls apply_scale() after the DIR fit.

FIT (2026-10-29, negative skin) replaces SCALE and SPLIT for
the stocks in it: with the skin cluster of the reflectance prior the scaled
matrices about doubled skin chroma on the print (their red-receiver terms
G->R and B->R saturate skin most). The six interlayer terms are refitted
through the engine to a colour target (tools/film_test/imfit.odin of the Odin version): each
receiver keeps the mid-gray inhibition of the MTF fit, fold limit 0.6;
ColorChecker hue (skin x3) on measured and upsampled spectra, the 16 non-skin
patches at the stock's present chroma ratio (the rank above), each skin patch
at that ratio, the dark yellows of the split's purpose; the scan path at half
weight. SCALE and SPLIT stay as the record of the rank the fit keeps.
"""

import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STOCKS = os.path.join(ROOT, "data", "film", "stocks")

SCALE = {
    "kodak_ektar_100": 1.35,
    "kodak_gold_200": 1.15,
    "kodak_ultramax_400": 0.95,
    "kodak_portra_400vc": 1.1,
    "kodak_portra_800": 0.9,
    "kodak_portra_400": 0.8,
    "kodak_portra_160": 0.75,
    "kodak_portra_400nc": 0.8,
    "fujifilm_c200": 1.25,
    "fujifilm_superia_xtra_400": 1.15,
    "fujifilm_pro_400h": 1.0,
    "fujifilm_pro_160ns": 0.85,
}

# Blue-donor split: the paper's green layer sees the
# long-wave edge of the negative's yellow dye (Endura G sensitivity is 40 % of
# its peak at 500 nm, E-4070), about 5 % of the green diagonal of the printing
# crosstalk at the gray card. The fitted matrices give the blue donor the same
# weight on G and R (Portra 400: B->G 0.0989, B->R 0.0979), so this crosstalk
# is never corrected and every low-blue colour (dark yellow, dry grass,
# orange) prints about 0.05 log too magenta: dark yellows go orange. A real
# negative's interimage is designed against its printing crosstalk. The split
# moves d from B->R to B->G (row sum, i.e. saturation, kept) so that the
# blue donor's net effect on paper G equals that on paper R at the gray card
# on Endura (solved with tools/film_analysis/negative_yellow; values for the
# matrices after SCALE). Gray scales are unchanged.
SPLIT = {
    "kodak_portra_400": 0.034,
    "kodak_portra_160": 0.048,
    "kodak_portra_400nc": 0.035,
    "kodak_portra_400vc": 0.037,
    "kodak_portra_800": 0.021,
    "kodak_ektar_100": 0.049,
    "kodak_gold_200": 0.034,
    "kodak_ultramax_400": 0.042,
}

# Fitted matrices, JSON order (donor rows B, G, R; receiver columns).
FIT = {
    "cinestill_800t": [[0.258, 0.2808, 0.0], [0.214, 0.0, 0.0], [0.0, 0.2299, 0.4128]],
    "fujifilm_c200": [[0.0, 0.2149, 0.0], [0.3509, 0.0, 0.0], [0.0924, 0.1836, 0.2868]],
    "fujifilm_pro_160ns": [[0.0969, 0.1267, 0.0], [0.2587, 0.2081, 0.0], [0.0, 0.0103, 0.2094]],
    "fujifilm_pro_400h": [[0.0673, 0.2153, 0.0], [0.2914, 0.1708, 0.0], [0.0214, 0.0047, 0.2219]],
    "fujifilm_superia_xtra_400": [[0.0396, 0.1898, 0.0], [0.2205, 0.0, 0.0], [0.1427, 0.1911, 0.2844]],
    "kodak_ektar_100": [[0.0, 0.3691, 0.0], [0.3596, 0.0, 0.0], [0.0539, 0.1529, 0.4765]],
    "kodak_gold_200": [[0.0, 0.3063, 0.0], [0.4, 0.1149, 0.0], [0.0, 0.037, 0.4094]],
    "kodak_portra_160": [[0.2378, 0.3386, 0.0], [0.1255, 0.1567, 0.0], [0.0175, 0.0441, 0.4999]],
    "kodak_portra_400": [[0.2304, 0.2929, 0.0], [0.1184, 0.069, 0.0], [0.0, 0.0802, 0.4073]],
    "kodak_portra_400nc": [[0.2747, 0.3745, 0.0], [0.0716, 0.0, 0.0], [0.0, 0.0661, 0.4161]],
    "kodak_portra_400vc": [[0.1864, 0.3666, 0.0], [0.1372, 0.0, 0.0], [0.0351, 0.1195, 0.4609]],
    "kodak_portra_800": [[0.0729, 0.2614, 0.0], [0.1866, 0.1349, 0.0], [0.0, 0.081, 0.321]],
    "kodak_ultramax_400": [[0.1016, 0.2598, 0.0], [0.2693, 0.1157, 0.0], [0.0, 0.0825, 0.4103]],
    "kodak_vision3_200t_5213": [[0.141, 0.2349, 0.0], [0.325, 0.0175, 0.0], [0.0, 0.2692, 0.6027]],
    "kodak_vision3_250d_5207": [[0.2116, 0.2191, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0799, 0.3215]],
    "kodak_vision3_500t_5219": [[0.3007, 0.295, 0.0], [0.154, 0.0, 0.0], [0.0, 0.2787, 0.4556]],
    "kodak_vision3_50d_5203": [[0.0, 0.2338, 0.0], [0.2871, 0.1306, 0.0], [0.0, 0.1618, 0.7773]],
}

FIT_NOTE = ("dir: interlayer terms refitted through the engine to a colour target on the print path "
            "(2026-10-29, tools/film_test/imfit.odin): six cross terms free, each receiver keeps the mid-gray "
            "inhibition of the MTF fit, fold limit 0.6; ColorChecker hue (skin x3) on measured and upsampled "
            "spectra, non-skin chroma at the stock's colour rank, skin chroma at the same ratio, dark yellows "
            "not orange; scan path at half weight. Replaces the rank scale and blue-donor split "
            "(tools/filmdata/interimage.py FIT)")
FIT_RE = re.compile(r"dir: interlayer terms refitted through the engine.*?interimage\.py FIT\)\.?")

NOTE = "dir: interimage scale x{:.2f} on the inter-layer terms, blue donor split {:+.3f} (added to B->G, taken from B->R) (tools/filmdata/interimage.py: published colour rank and printing crosstalk, not fitted)"
NOTE_RE = re.compile(r"dir: interimage scale x([0-9.]+) on the inter-layer terms(?:, blue donor split ([-+0-9.]+))?.*?not fitted\)\.?")


def scaled(m, f):
    return [[m[k][i] * (f if k != i else 1.0) for i in range(3)] for k in range(3)]


def split(m, d):
    m = [list(r) for r in m]
    m[0][1] += d
    m[0][2] -= d
    return m


def apply_scale(stock, notes):
    """build.py: scale and split stock["dir"]["matrix"] in place and add the note."""
    if stock["id"] in FIT:
        stock["dir"]["matrix"] = [list(r) for r in FIT[stock["id"]]]
        notes.append(FIT_NOTE)
        return
    f, d = SCALE.get(stock["id"], 1.0), SPLIT.get(stock["id"], 0.0)
    if f == 1.0 and d == 0.0:
        return
    stock["dir"]["matrix"] = split(scaled(stock["dir"]["matrix"], f), d)
    notes.append(NOTE.format(f, d))


def fmt(x):
    s = f"{x:.4f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def write_matrix(text, m):
    block = re.search(r'("dir": \{\n\t\t"matrix": \[\n)(.*?)(\n\t\t\])', text, re.S)
    rows = ",\n".join("\t\t\t[" + ", ".join(fmt(v) for v in row) + "]" for row in m)
    return text[:block.start(2)] + rows + text[block.end(2):]


def apply_fit(sid, path, text, data):
    notes = data["provenance"]["notes"]
    m = FIT[sid]
    if [list(r) for r in data["dir"]["matrix"]] == [list(r) for r in m] and FIT_RE.search(notes):
        return False
    text = write_matrix(text, m)
    new_notes = FIT_RE.sub("", NOTE_RE.sub("", notes)).replace("  ", " ").rstrip(" .") + ". " + FIT_NOTE + "."
    text = text.replace(json.dumps(notes, ensure_ascii=False)[1:-1], json.dumps(new_notes, ensure_ascii=False)[1:-1])
    json.loads(text)
    open(path, "w").write(text)
    return True


def apply_file(sid):
    path = os.path.join(STOCKS, sid + ".json")
    text = open(path).read()
    data = json.loads(text)
    if sid in FIT:
        return apply_fit(sid, path, text, data)
    notes = data["provenance"]["notes"]
    if FIT_RE.search(notes):
        print(sid, "has a refitted matrix but is not in FIT: rebuild it with build.py")
        return False
    old = NOTE_RE.search(notes)
    f0 = float(old.group(1)) if old else 1.0
    d0 = float(old.group(2)) if old and old.group(2) else 0.0
    f, d = SCALE.get(sid, 1.0), SPLIT.get(sid, 0.0)
    if abs(f - f0) < 1e-9 and abs(d - d0) < 1e-9:
        return False
    m = data["dir"]["matrix"]
    m = split(scaled(scaled(split(m, -d0), 1.0 / f0), f), d)
    text = write_matrix(text, m)
    new_notes = NOTE_RE.sub("", notes).replace("  ", " ").rstrip(" .")
    if f != 1.0 or d != 0.0:
        new_notes += ". " + NOTE.format(f, d) + "."
    else:
        new_notes += "."
    text = text.replace(json.dumps(notes, ensure_ascii=False)[1:-1], json.dumps(new_notes, ensure_ascii=False)[1:-1])
    json.loads(text)
    open(path, "w").write(text)
    return True


def main():
    for sid in sorted(set(SCALE) | set(FIT) | {s[:-5] for s in os.listdir(STOCKS) if s.endswith(".json")}):
        path = os.path.join(STOCKS, sid + ".json")
        if os.path.exists(path) and (sid in SCALE or sid in SPLIT or sid in FIT or NOTE_RE.search(open(path).read())):
            if apply_file(sid):
                print("fitted" if sid in FIT else "scaled", sid, SCALE.get(sid, 1.0), "split", SPLIT.get(sid, 0.0))


if __name__ == "__main__":
    main()
