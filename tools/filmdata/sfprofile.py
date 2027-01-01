"""Reader for spektrafilm profile JSON files (CC BY-SA 4.0 data).

Our own code: reads the profile data (not the spektrafilm Python code) and
converts it to the Ghest conventions:

- spektrafilm channel order is R, G, B (cyan, magenta, yellow dye); ours is
  B, G, R (layers) and Y, M, C (dyes). Arrays are reversed.
- spektrafilm `channel_density` is scaled so that each dye alone reads about
  1.0 in its own Status channel and `density_curves` are dye amounts in that
  scale. We peak-normalize each dye (max of the spectrum = 1) and multiply the
  curves, sublayers and model amplitudes by the same peak, so that
  D(lambda) = sum_i curve_i(logH) * dye_i(lambda) + dmin(lambda) is unchanged.
- NaN samples outside the datasheet range are filled: at short wavelengths the
  first valid value is held; at long wavelengths the last valid value is held
  and faded linearly to zero over 40 nm for dyes and for the dye part of the
  midscale neutral (dyes stop absorbing in the near IR); base density is held.
- spektrafilm log exposure axis: 0 = the normal exposure of a mid-gray card
  (the datasheet Log H Ref for Kodak still films). Kept.
- The curve model ("cdfs", per channel 3 normal CDFs) is kept; for positive
  stocks spektrafilm uses Phi((c - logH)/s); we store s < 0 so that one formula
  Phi((logH - c)/s) serves all kinds. Sublayers are sorted fast to slow
  (lowest centre first for negatives, the same for positives).
- Dropped: hanatos2025 adaptation parameters (specific to spektrafilm's
  upsampling LUT).
"""
import json
import os

import numpy as np

SF_ROOT = os.environ.get(
    "SPEKTRAFILM_PROFILES",
    "/tmp/filmdata_src/spektrafilm/src/spektrafilm/data/profiles",
)
SF_REPO = "https://github.com/andreavolpato/spektrafilm"
SF_COMMIT = "3bb2c2d2801ff68b92019cf1dbcbb133d60832bc"
WL = np.arange(380, 781, 5, dtype=float)


def fill_spectrum(y, fade_nm=0.0):
    y = np.array(y, dtype=float)
    ok = np.isfinite(y)
    if ok.all():
        return y
    if not ok.any():
        raise ValueError("spectrum has no valid samples")
    i0, i1 = np.argmax(ok), len(y) - 1 - np.argmax(ok[::-1])
    y[:i0] = y[i0]
    mid = np.arange(i0, i1 + 1)
    bad = ~np.isfinite(y[mid])
    if bad.any():  # interior gaps: linear
        y[mid[bad]] = np.interp(mid[bad], mid[~bad], y[mid][~bad])
    tail = np.arange(i1 + 1, len(y))
    if len(tail):
        if fade_nm > 0:
            w = np.clip(1.0 - (WL[tail] - WL[i1]) / fade_nm, 0.0, 1.0)
            y[tail] = y[i1] * w
        else:
            y[tail] = y[i1]
    return y


def info(name):
    """The profile's info block (stock type, antihalation strength, ...)."""
    with open(os.path.join(SF_ROOT, name + ".json")) as f:
        return json.load(f)["info"]


def load(name):
    path = os.path.join(SF_ROOT, name + ".json")
    with open(path) as f:
        p = json.load(f)
    info, d = p["info"], p["data"]
    assert np.allclose(d["wavelengths"], WL)
    positive = info["type"] == "positive"

    ls = np.array(d["log_sensitivity"], dtype=float)[:, ::-1].T  # B, G, R
    ls = np.array([fill_spectrum(x) for x in ls])

    dye_raw = np.array(d["channel_density"], dtype=float)[:, ::-1].T  # Y, M, C
    dye_raw = np.array([fill_spectrum(x, fade_nm=40.0) for x in dye_raw])
    peak = dye_raw.max(axis=1)
    dye = dye_raw / peak[:, None]

    base = fill_spectrum(d["base_density"])
    # midscale = base + dye excess; fill the excess like the dyes
    mid = base + fill_spectrum(np.array(d["midscale_neutral_density"], dtype=float) - base, fade_nm=40.0)

    le = np.array(d["log_exposure"], dtype=float)
    curves = np.array(d["density_curves"], dtype=float)[:, ::-1].T * peak[:, None]  # (3, n)
    layers = np.array(d["density_curves_layers"], dtype=float)  # (n, layer, ch rgb)
    layers = layers[:, :, ::-1].transpose(2, 1, 0) * peak[:, None, None]  # (ch bgr, layer, n)

    m = d["density_curves_model"]
    c = np.array(m["centers"], dtype=float)[::-1]
    a = np.array(m["amplitudes"], dtype=float)[::-1] * peak[:, None]
    s = np.array(m["sigmas"], dtype=float)[::-1]
    if positive:
        s = -s
    order = np.argsort(c, axis=1)
    c = np.take_along_axis(c, order, 1)
    a = np.take_along_axis(a, order, 1)
    s = np.take_along_axis(s, order, 1)
    layers = np.array([layers[i, order[i]] for i in range(3)])

    return {
        "name": name,
        "info": info,
        "metadata": p["metadata"],
        "positive": positive,
        "log_sensitivity": ls,
        "sensitivity_density_ref": float(info["log_sensitivity_density_over_min"]),
        "dye": dye,
        "dye_peak": peak,
        "dmin": base,
        "midscale": mid,
        "log_h": le,
        "curves": curves,
        "sublayers": layers,
        "model": {"centers": c, "sigmas": s, "amplitudes": a},
        "nan_counts": {
            "channel_density": int(np.isnan(np.array(d["channel_density"], dtype=float)).sum()),
            "base_density": int(np.isnan(np.array(d["base_density"], dtype=float)).sum()),
            "midscale_neutral_density": int(np.isnan(np.array(d["midscale_neutral_density"], dtype=float)).sum()),
        },
    }
