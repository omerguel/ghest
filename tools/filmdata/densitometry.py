"""ISO 5-3:1995 Status A and Status M densitometry.

Source: ANSI/ISO 5-3-1995, ANSI/NAPM IT2.18-1996, tables 3 and 4, "log10
spectral products, normalized to 5.000 peak", 10 nm. Public copy (US CFR
incorporation by reference): https://law.resource.org/pub/us/cfr/ibr/001/aimm.it2.18.1996.pdf
Values outside the tabulated range follow the slopes printed in the tables.
ISO 5-3:2009 adds 1 nm weighting factors that differ slightly; we use the 1995
10 nm products, interpolated in log10 to 5 nm.
"""
import numpy as np

WL = np.arange(380, 781, 5, dtype=float)

# channel: (first_nm, values every 10 nm, slope below (per nm, rising), slope above (per nm))
_STATUS_A = {
    "B": (420, [3.602, 4.819, 5.000, 4.912, 4.620, 4.040, 2.989, 1.566, 0.165], 0.380, -0.140),
    "G": (500, [1.650, 3.822, 4.782, 5.000, 4.906, 4.644, 4.221, 3.609, 2.766, 1.579], 0.220, -0.170),
    "R": (600, [2.568, 4.638, 5.000, 4.871, 4.604, 4.286, 3.900, 3.551, 3.165, 2.776,
                2.383, 1.970, 1.551, 1.141, 0.741, 0.341], 0.270, -0.040),
}
_STATUS_M = {
    "B": (410, [2.103, 4.111, 4.632, 4.871, 5.000, 4.955, 4.743, 4.343, 3.743, 2.990, 1.852], 0.250, -0.220),
    "G": (470, [1.152, 2.207, 3.156, 3.804, 4.272, 4.626, 4.872, 5.000, 4.995, 4.818,
                4.458, 3.915, 3.172, 2.239, 1.070], 0.106, -0.120),
    "R": (620, [2.109, 4.479, 5.000, 4.899, 4.578, 4.252, 3.875, 3.491, 3.099, 2.687,
                2.269, 1.859, 1.449, 1.054, 0.654, 0.254], 0.260, -0.040),
}


def _log_product(entry, wl=WL):
    start, vals, s_lo, s_hi = entry
    vals = np.asarray(vals)
    x = start + 10.0 * np.arange(len(vals))
    end = x[-1]
    out = np.interp(wl, x, vals)
    lo = wl < start
    hi = wl > end
    out[lo] = vals[0] - s_lo * (start - wl[lo])
    out[hi] = vals[-1] + s_hi * (wl[hi] - end)
    return out


def responsivity(status, wl=WL):
    """Linear spectral products (B, G, R rows), peak 1, on wl."""
    table = {"A": _STATUS_A, "M": _STATUS_M}[status]
    rows = [10.0 ** (_log_product(table[c], wl) - 5.0) for c in ("B", "G", "R")]
    return np.array(rows)


def density(spectral_density, status, wl=WL):
    """Integral densities (B, G, R) of a spectral density curve."""
    r = responsivity(status, wl)
    t = 10.0 ** (-np.asarray(spectral_density))
    return -np.log10((r * t).sum(-1) / r.sum(-1))
