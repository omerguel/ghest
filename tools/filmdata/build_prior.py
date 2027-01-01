"""data/film/reflectance_prior.json: natural reflectance prior of the RGB -> spectrum step.

Source: the Otsu, Yamamoto & Hachisuka (2018) reflectance basis ("Reproducing
spectral reflectances from tristimulus colours", Computer Graphics Forum 37(6)):
a tree on CIE xy (D65) that selects one of 8 clusters of measured reflectances,
each with a mean and 3 principal components. Read as text from colour-science's
colour/recovery/datasets/otsu2018.py (BSD-3-Clause, Colour Developers; the file
is never imported). Resampled from 380-730 nm / 10 nm to our 380-780 nm / 5 nm
grid (linear; the last value held above 730 nm).

Skin: the Otsu training set has no human skin, and its reconstruction of a
skin colour lacks the haemoglobin shape (low 540-580 nm, steep rise above
590 nm): the film's red layer (630-660 nm) then sees ~0.1 log less than on
real skin. A ninth cluster from the NIST reference set of human skin
reflectance (Cooksey, Allen and Tsai 2017, J. Res. NIST 122:26; 100 subjects,
the mean of R1-R3 per subject) adds the mean and the first 3 principal
components of the 100 spectra, and the mean and covariance of their xy
(D65), so the engine can weight it by the Mahalanobis distance to the skin
cloud. Read as text (the published CSV file).

    python -I tools/filmdata/build_prior.py <otsu2018.py> [<1832_Data_JResNIST_skinrefl v3.txt>]

How the engine uses it: src/film/upsample.blood (Prior).
"""
import ast
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jsonfmt  # noqa: E402

WL = [380 + 5 * i for i in range(81)]
WL10 = [380 + 10 * i for i in range(36)]


def array(txt, name):
    a = txt.index(name + ": NDArrayFloat = np.array(") + len(name + ": NDArrayFloat = np.array(")
    depth, i = 0, a
    while True:
        c = txt[i]
        if c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                break
        i += 1
    return ast.literal_eval(txt[a:i + 1].strip())


def to5(v):
    out = []
    for l in WL:
        if l >= WL10[-1]:
            out.append(v[-1])
            continue
        k = (l - 380) // 10
        f = (l - WL10[k]) / 10
        out.append(v[k] + (v[k + 1] - v[k]) * f)
    return [jsonfmt.r(x, 6) for x in out]


def skin(path):
    """NIST skin reflectance: mean + 3 principal components on our grid, xy statistics."""
    data = {}
    for line in open(path, encoding="latin-1"):
        f = line.rstrip("\n").split(",")
        try:
            wl = float(f[0])
        except ValueError:
            continue
        data[wl] = [float(f[4 + 4 * k]) for k in range(100)]  # columns R1, R2, R3, Average per subject
    wls = np.array(sorted(data))
    refl = np.array([data[w] for w in wls]).T  # subjects x wavelengths
    S = np.array([np.interp(WL, wls, r) for r in refl])
    common = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/film/common.json")))
    cmf = np.array(common["cmf_xyz"])
    d65 = np.array(next(i["spd"] for i in common["illuminants"] if i["id"] == "D65"))
    xyz = (S * d65) @ cmf.T
    xy = xyz[:, :2] / xyz.sum(axis=1, keepdims=True)
    # Distance from white of each skin's chromaticity (white-normalized Rec.2020
    # barycentric, as the engine's coefficient table): no skin is near neutral.
    m2020 = np.array([[1.7166512, -0.3556708, -0.2533663], [-0.6666844, 1.6164812, 0.0157685], [0.0176399, -0.0427706, 0.9421031]])
    rgb = xyz @ m2020.T / (m2020 @ (cmf @ d65))
    bary = np.linalg.norm(rgb / rgb.sum(axis=1, keepdims=True) - 1 / 3, axis=1)
    mean = S.mean(axis=0)
    _, sv, vt = np.linalg.svd(S - mean, full_matrices=False)
    basis = vt[:3] * np.sign(vt[:3].sum(axis=1, keepdims=True))
    share = (sv[:3] ** 2).sum() / (sv ** 2).sum()
    return {
        "mean": jsonfmt.r(mean, 6),
        "basis": [jsonfmt.r(b, 6) for b in basis],
        "xy_mean": jsonfmt.r(xy.mean(axis=0), 6),
        "xy_cov": [jsonfmt.r(c, 9) for c in np.cov(xy.T)],
        "inner": 3,
        "outer": 6,
        "chroma": [jsonfmt.r(bary.min() - 0.03, 3), jsonfmt.r(bary.min(), 3)],
        "provenance": {
            "source_urls": [
                "https://opendata.nist.gov/1832_Data_JResNIST_skinrefl%20v3.txt",
                "https://doi.org/10.6028/jres.122.026",
                "https://doi.org/10.18434/M38597",
            ],
            "digitized_by": "tools/filmdata/build_prior.py",
            "date": "2026-10-29",
            "licence": "NIST public data (https://www.nist.gov/director/licensing). "
                       "Cooksey, Allen and Tsai (2017), Reference Data Set of Human Skin Reflectance, "
                       "J. Res. Natl. Inst. Stand. Technol. 122:26. See data/film/NOTICE.",
            "notes": f"100 subjects (inside of the right forearm, mean of R1-R3), 250-2500 nm resampled to 380-780 nm / 5 nm "
                     f"(linear). mean and the first 3 principal components ({share * 100:.1f} % of the variance); "
                     f"xy (D65, CIE 1931 2 deg) mean and covariance of the 100 spectra. The engine gives the "
                     f"cluster full weight up to a Mahalanobis distance of inner, falling smoothly to 0 at outer, and only "
                     f"away from white: chroma = distance from white (white-normalized Rec.2020 barycentric) where "
                     f"the weight starts and where it is full; the full point is the least saturated of the 100 "
                     f"skins ({bary.min():.3f}, median {np.median(bary):.3f}), so beige and warm grays keep the "
                     f"Otsu prior.",
        },
    }


def main():
    txt = open(sys.argv[1]).read()
    basis = array(txt, "BASIS_FUNCTIONS_OTSU2018")
    means = array(txt, "CLUSTER_MEANS_OTSU2018")
    sel = array(txt, "SELECTOR_ARRAY_OTSU2018")
    out = {
        "method": "otsu2018",
        "illuminant": "D65",
        "selector": [[jsonfmt.r(r[0], 9), int(r[1]), int(r[2]), int(r[3])] for r in sel],
        "means": [to5(m) for m in means],
        "basis": [[to5(b) for b in c] for c in basis],
        "provenance": {
            "source_urls": [
                "https://github.com/colour-science/colour/blob/develop/colour/recovery/datasets/otsu2018.py",
                "https://doi.org/10.1111/cgf.13332",
            ],
            "digitized_by": "tools/filmdata/build_prior.py",
            "date": "2026-10-24",
            "licence": "BSD-3-Clause, Copyright 2013 Colour Developers (colour-science). Data of Otsu, Yamamoto and "
                       "Hachisuka (2018), Reproducing Spectral Reflectances From Tristimulus Colours, Computer Graphics "
                       "Forum 37(6). See data/film/NOTICE.",
            "notes": "selector rows: xy threshold, axis (0 = x, 1 = y), child if <= threshold, child if > threshold; "
                     "a negative child is the node -child, else a cluster index. Spectra resampled from 380-730 nm "
                     "at 10 nm to 380-780 nm at 5 nm (linear, last value held above 730 nm).",
        },
    }
    if len(sys.argv) > 2:
        out["skin"] = skin(sys.argv[2])
    open("data/film/reflectance_prior.json", "w").write(jsonfmt.dump_json(out))


main()
