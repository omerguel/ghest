"""Writes data/film/common.json: observer, illuminants, densitometry, filters.

Run: /tmp/filmdata_venv/bin/python tools/filmdata/build_common.py
Sources are listed in the provenance block of the output and in
data/film/README.md. All spectra on 380-780 nm, 5 nm (81 samples).
"""
import os

import colour
import numpy as np

import densitometry
from jsonfmt import dump_json, r

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WL = densitometry.WL

# Schott KG3, internal transmittance at d = 2 mm (reference values), from the
# Schott data sheet as reproduced by UQG Optics:
# https://www.uqgoptics.com/wp-content/uploads/2019/08/Schott-KG3.pdf
KG3_NM = np.arange(370, 791, 10)
KG3_T = np.array([
    0.946, 0.951, 0.938, 0.922, 0.908, 0.899, 0.904, 0.911, 0.916, 0.911, 0.917,
    0.925, 0.929, 0.928, 0.926, 0.919, 0.916, 0.920, 0.930, 0.930, 0.927, 0.919,
    0.906, 0.890, 0.864, 0.838, 0.805, 0.770, 0.730, 0.689, 0.645, 0.599, 0.550,
    0.498, 0.448, 0.399, 0.354, 0.308, 0.265, 0.226, 0.190, 0.158, 0.130,
])


def on_grid(sd):
    """Sample a colour SpectralDistribution on WL (interpolate, no extrapolation needed)."""
    return np.array([sd[w] for w in WL], dtype=float)


def norm560(spd):
    return spd * (100.0 / np.interp(560.0, WL, spd))


def planck(t_k):
    return norm560(colour.colorimetry.planck_law(WL * 1e-9, t_k))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def dichroic():
    """Estimated full-filter transmittance of Y, M, C dichroic enlarger filters.

    Smooth step model, stop-band transmittance 0.01, edge width 6 nm (logistic
    scale). Edges at typical dichroic values: Y cuts below 500 nm, M blocks
    505-585 nm, C cuts above 600 nm. Not measured data.
    """
    t0, w = 0.01, 6.0
    y = t0 + (1 - t0) * sigmoid((WL - 500) / w)
    m = 1 - (1 - t0) * sigmoid((WL - 505) / w) * sigmoid((585 - WL) / w)
    c = 1 - (1 - t0) * sigmoid((WL - 600) / w)
    return np.array([y, m, c])


def wratten():
    """Estimated transmittance of Kodak Wratten camera filters for B&W.

    Shapes, not measured data: long-pass filters are logistic edges (pass 0.9)
    at the 50 % points of the Kodak curves (No. 8 470, No. 15 515, No. 21 557,
    No. 25 598 nm); band filters are Gaussians with the red leak of the gels
    above 690-700 nm (No. 11 yellow-green, No. 58 green, No. 47 blue). Placed so
    that the Tri-X daylight filter factors from our sensitivity data match
    Kodak's published factors: 8: 1.9 (2), 15: 2.5 (2.5), 21: 3.7 (4),
    25: 8.0 (8), 11: 4.1 (4), 58: 5.9 (6), 47: 6.2 (6).
    """
    def g(c, s):
        return np.exp(-0.5 * ((WL - c) / s) ** 2)
    return [
        ("wratten_8", "Kodak Wratten No. 8 yellow (estimated shape)", 0.9 * sigmoid((WL - 470) / 7)),
        ("wratten_15", "Kodak Wratten No. 15 deep yellow (estimated shape)", 0.9 * sigmoid((WL - 515) / 7)),
        ("wratten_21", "Kodak Wratten No. 21 orange (estimated shape)", 0.9 * sigmoid((WL - 557) / 6)),
        ("wratten_25", "Kodak Wratten No. 25 red (estimated shape)", 0.9 * sigmoid((WL - 598) / 5)),
        ("wratten_11", "Kodak Wratten No. 11 yellow-green (estimated shape)", 0.03 + 0.62 * g(540, 40) + 0.6 * sigmoid((WL - 690) / 10)),
        ("wratten_58", "Kodak Wratten No. 58 green (estimated shape)", 0.6 * g(535, 33) + 0.6 * sigmoid((WL - 700) / 10)),
        ("wratten_47", "Kodak Wratten No. 47 blue (estimated shape)", 0.5 * g(445, 28) + 0.6 * sigmoid((WL - 700) / 10)),
    ]


def main():
    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"]
    cmf = np.array([[cmfs[w][i] for w in WL] for i in range(3)])

    ill = colour.SDS_ILLUMINANTS
    visual = cmf[1] * on_grid(ill["A"])
    visual = visual / visual.max()
    kg3 = np.interp(WL, KG3_NM, KG3_T)
    xenon = colour.SDS_LIGHT_SOURCES["Kinoton 75P"].copy()
    xenon_spd = norm560(np.interp(WL, xenon.wavelengths, xenon.values))

    illuminants = [
        ("D50", "CIE D50", norm560(on_grid(ill["D50"])), "CIE 015, via colour-science"),
        ("D55", "CIE D55", norm560(on_grid(ill["D55"])), "CIE 015, via colour-science; daylight balance of camera films"),
        ("D65", "CIE D65", norm560(on_grid(ill["D65"])), "CIE 015, via colour-science"),
        ("A", "CIE A (2856 K)", norm560(on_grid(ill["A"])), "CIE 015, via colour-science"),
        ("3200K", "Planck 3200 K", planck(3200.0), "Planck law; tungsten balance of T films"),
        ("3400K", "Planck 3400 K", planck(3400.0), "Planck law; tungsten-halogen lamp"),
        ("xenon", "Xenon projector (Kinoton 75P)", xenon_spd,
         "Kinoton 75P measured SPD from colour-science (BSD-3), 2 nm data interpolated to 5 nm; viewing light of print films"),
        ("enlarger", "Tungsten-halogen 3200 K + Schott KG3 2 mm", norm560(planck(3200.0) * kg3),
         "Planck 3200 K times Schott KG3 internal transmittance at 2 mm; printing light of papers"),
    ]

    filters = [
        ("kg3_2mm", "Schott KG3 heat absorbing glass, 2 mm, internal", kg3),
    ]
    for name, t in zip(("yellow", "magenta", "cyan"), dichroic()):
        filters.append((f"dichroic_{name}", f"Dichroic {name}, full insertion (estimated shape)", t))
    filters += wratten()

    out = {
        "cmf_xyz": [r(c, 6) for c in cmf],
        "illuminants": [
            {"id": i, "name": n, "spd": r(s, 4), "notes": nt} for i, n, s, nt in illuminants
        ],
        "densitometers": [
            {"id": "status_a", "name": "ISO 5-3 Status A", "response": [r(x, 6) for x in densitometry.responsivity("A")]},
            {"id": "status_m", "name": "ISO 5-3 Status M", "response": [r(x, 6) for x in densitometry.responsivity("M")]},
            {"id": "visual", "name": "ISO 5-3 visual (CIE A x V(lambda))", "response": [r(visual, 6)] * 3},
        ],
        "filters": [{"id": i, "name": n, "transmittance": r(t, 4)} for i, n, t in filters],
        "upsampling": "otsu2018_prior_jakob_hanika_2019",
        "provenance": {
            "source_urls": [
                "https://github.com/colour-science/colour (BSD-3-Clause): CIE 1931 2 deg CMFs, CIE D50/D55/D65/A, Kinoton 75P",
                "https://law.resource.org/pub/us/cfr/ibr/001/aimm.it2.18.1996.pdf (ANSI/ISO 5-3-1995 tables 3 and 4)",
                "https://www.uqgoptics.com/wp-content/uploads/2019/08/Schott-KG3.pdf (Schott KG3 reference values)",
            ],
            "digitized_by": "tools/filmdata/build_common.py",
            "date": "2026-10-23",
            "licence": "CIE data and ISO tables are facts; colour-science data BSD-3-Clause. Dichroic and Wratten filter shapes are our estimate.",
            "notes": (
                "Spectra on 380-780 nm at 5 nm. Illuminant SPDs relative, 100 at 560 nm. "
                "Densitometer responses are linear spectral products (influx x filter x detector), B, G, R rows, peak 1, "
                "from the 10 nm log10 tables of ISO 5-3:1995 interpolated in log10 to 5 nm, with the table slopes outside the listed range. "
                "Visual density (ISO 5-3 ISO visual spectral product): CIE illuminant A times CIE 1931 y-bar (V(lambda)), peak 1, "
                "the same row in B, G, R; used for B&W stocks. "
                "Dichroic filters: estimated logistic shapes (edge 500 / 505-585 / 600 nm, stop band T 0.01); "
                "a head set to u CC units covers a fraction c = (1 - 10^(-u/100)) / (1 - 0.01) of the beam, "
                "so T(u) = 1 - c (1 - T_full). Wratten camera filters (B&W): estimated shapes placed so that the Tri-X daylight "
                "filter factors match Kodak's (build_common.py wratten). Upsampling: natural reflectance prior "
                "(reflectance_prior.json) under a Jakob-Hanika 2019 sigmoid; no table here."
            ),
        },
    }
    path = os.path.join(ROOT, "data", "film", "common.json")
    with open(path, "w") as f:
        f.write(dump_json(out))
    print("wrote", path)


if __name__ == "__main__":
    main()
