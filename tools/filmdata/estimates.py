"""Documented estimates for values that no datasheet or profile gives.

Every function returns (value, note). Notes go into the stock provenance so a
reader can see what is estimated and how. Formulas follow docs/film/science.md.
"""
import math

import numpy as np


A48_UM2 = math.pi * 24.0 ** 2  # 48 um circular aperture


# --- DIR couplers -----------------------------------------------------------

# Starting matrix for colour films, in spektrafilm's R, G, B order and dye
# amount units (donor row, receiver column). These are the published default
# parameters of spektrafilm's coupler model (science.md 4.1), tuned there by
# eye for all stocks. They are not stock data. We convert them to our order and
# density units; the engine scales them with Film_Params.interlayer.
_SF_DIR_SELF_RGB = (0.341, 0.324, 0.273)
_SF_DIR_INTER = {(0, 1): 0.355, (0, 2): 0.305, (1, 0): 0.154, (1, 2): 0.358, (2, 0): 0.171, (2, 1): 0.225}


def dir_colour(dye_peak_ymc):
    m_rgb = np.diag(_SF_DIR_SELF_RGB).astype(float)
    for (k, i), v in _SF_DIR_INTER.items():
        m_rgb[k, i] = v
    m = m_rgb[::-1, ::-1].copy()  # B, G, R
    # donor density in our units = spektrafilm amount * peak of the donor dye
    m /= np.asarray(dye_peak_ymc, dtype=float)[:, None]
    note = ("dir: estimated. Start values = spektrafilm default coupler parameters "
            "(self R,G,B 0.341/0.324/0.273; R->G,B 0.355/0.305; G->R,B 0.154/0.358; B->R,G 0.171/0.225; "
            "20 um Gaussian, 200 um exponential tail, weight 0.06), reordered to B,G,R and divided by the "
            "donor dye peak so that they act on our curve units. Not fitted to this stock")
    return {"matrix": m, "radius_um": 20.0, "tail_um": 200.0, "tail_weight": 0.06}, note


def dir_none(reason):
    z = np.zeros((3, 3))
    return {"matrix": z, "radius_um": 0.0, "tail_um": 0.0, "tail_weight": 0.0}, f"dir: none ({reason})"


# --- Halation ---------------------------------------------------------------

HAL_A0 = {"colour": 0.10, "bw": 0.05}

# Antihalation density at the halation (red) wavelengths, by type and strength [I]:
# AHU of colloidal blue/gray silver at the preferred 6-8 mg/ft^2 (US5318885: blue
# silver at 25 mg/ft^2 reads R 2.44, so ~7 mg/ft^2 -> ~0.7); "weak" = half.
# spektrafilm profiles tag each stock "strong" or "weak". Gray base: gray silver
# at 25 mg/ft^2 reads 0.33-0.39 (same patent) -> 0.3.
AH_DENSITY = {("ahu", "strong"): 0.7, ("ahu", "weak"): 0.35, ("gray", ""): 0.3, ("remjet", ""): 2.0, ("none", ""): 0.0}


def halation(kind, antihalation, ah_density):
    """Energy share of the exposure that comes back by reflection at the base back.

    amount = A0 * 10^(-2 * D_ah / cos 45 deg) (science.md 1.11: two passes of
    the AH layer at the typical TIR angle). A0 [I]: red light that reaches the
    base (~0.4-0.6 of the red layer's exposure: the layer absorbs ~half, B and G
    layers pass red) times the forward-scattered part beyond the critical angle
    (~0.25; asin(1/1.48) = 42.5 deg) -> ~0.10 for colour films without AH; 0.05
    for B&W (thicker, more absorbing single emulsion). Colour share B, G, R =
    0, 0.3, 1: the reflected light is mostly red (blue and most green are
    absorbed or scattered out above), it re-exposes the red layer next to the
    base and a little of the green layer above it; this gives the red to
    red-orange halo of films without antihalation (CineStill 800T samples).
    A sensitivity-only estimate without emulsion scatter gives G/R 0.4-0.98, an
    upper bound. rem-jet removes the base-air interface: amount 0.
    """
    if kind in ("Paper", "BW_Paper"):
        return {"color": [0.0, 0.0, 0.0], "amount": 0.0}, "halation: none (reflection print)"
    bw = kind in ("BW_Negative",)
    color = [1.0, 1.0, 1.0] if bw else [0.0, 0.3, 1.0]
    if antihalation == "remjet":
        return {"color": color, "amount": 0.0}, "halation: rem-jet backing, amount 0"
    a0 = HAL_A0["bw" if bw else "colour"]
    amount = a0 * 10.0 ** (-2.0 * ah_density / math.cos(math.radians(45.0)))
    note = (f"halation: estimated, amount = A0 {a0} * 10^(-2 * {ah_density} / cos 45) = {amount:.3g} "
            f"(A0 = red light at the base ~0.4 x TIR share ~0.25, estimates.halation); colour share B,G,R = "
            f"{color[0]}, {color[1]}, {color[2]}; ring radius 2 t tan(asin(1/n)) from base.thickness_um "
            f"(science.md 1.11)")
    return {"color": color, "amount": amount}, note


# --- Grain ------------------------------------------------------------------

SUBLAYER_SIZE = (1.4, 1.0, 0.7)  # fast, mid, slow relative grain diameter [I]


def nutting_diameter_um(rms48, density=1.0):
    """Equivalent opaque grain diameter from RMS granularity (x1000) at a density.

    Selwyn G = sigma * sqrt(A48); Nutting sigma^2 A = 0.4343 a D (science.md 1.12).
    """
    g = rms48 / 1000.0 * math.sqrt(A48_UM2)
    a = g * g / (0.4343 * density)
    return 2.0 * math.sqrt(a / math.pi)


def grain_cloud(rms48_per_layer, chromogenic):
    """cloud_um[layer][fast, mid, slow] from per-layer RMS at D = 1."""
    k = 2.0 if chromogenic else 1.0
    out = []
    for r in rms48_per_layer:
        d = nutting_diameter_um(r) * k
        out.append([d * s for s in SUBLAYER_SIZE])
    note = ("grain.cloud_um: estimated from RMS granularity at D=1 with Selwyn + Nutting "
            "(equivalent opaque grain diameter), x2 for dye clouds of chromogenic films, "
            "sublayer factors fast/mid/slow 1.4/1.0/0.7")
    return out, note


# Dye clouds are not opaque. For Poisson clouds of area a and peak density d_c
# (small d_c) inside an aperture A: mean D = n a d_c, var = n a^2 d_c^2 / A, so
# sigma^2 A = a d_c D; opaque silver (Nutting): sigma^2 A = 0.4343 a D.
# d_c = 0.4343 / 4 keeps the old "x2 diameter for dye clouds" convention [I].
KAPPA = {"silver": 0.4343, "dye": 0.4343 / 4.0}


def grain_fit(gran, curves, dye, dmin, st, chromogenic, mtf):
    """cloud_um[layer][fast, mid, slow] from the datasheet granularity.

    Model per layer i: sigma_i^2 A48 = kappa * sum_s a_s D_s, D_s = own-layer net
    Status density x sublayer share at the exposure where the neutral scale reads
    the row density. Diameters (q d, d, d / q). With RMS rows (density series):
    d and q in [1, 2.5] fitted in log sigma. With one RMS at D = 1: q = 1.4.
    Check: a Gaussian cloud with FWHM = diameter must not cut the datasheet MTF at
    its highest frequency; larger fast clouds are clamped to that bound.
    Returns (cloud, note).
    """
    kappa = KAPPA["dye" if chromogenic else "silver"]
    samples = np.asarray(curves["samples"], float)
    sub = np.asarray(curves["sublayers"], float) if len(curves["sublayers"][0][0]) else None
    L = curves["log_h_min"] + curves["log_h_step"] * np.arange(samples.shape[1])
    dye, dmin = np.asarray(dye, float), np.asarray(dmin, float)
    r = _resp(st)

    def chan(spec):
        return -np.log10((10.0 ** (-spec)) @ r.T / r.sum(1))  # (..., 3)

    base = chan(dmin)
    neutral = chan(dmin[None, :] + samples.T @ dye) - base  # (n, 3) net per channel
    rows = gran["rms48_density"]
    out, parts = [], []
    fmax, mmin = None, None
    if len(mtf["freq_cpmm"]):
        fmax = float(mtf["freq_cpmm"][-1])
        mmin = float(min(rr[-1] for rr in mtf["response"]))
    dmax_mtf = None
    if fmax and 0 < mmin < 1:
        sig = math.sqrt(-math.log(mmin) / (2 * math.pi ** 2 * (fmax / 1000.0) ** 2))
        dmax_mtf = 2.355 * sig
    for i in range(3):
        own = chan(dmin[None, :] + np.outer(samples[i], dye[i]))[:, i] - base[i]
        if sub is not None:
            tot = np.where(samples[i] > 1e-4, samples[i], np.nan)
            share = np.nan_to_num(sub[i] / tot[None, :], nan=1.0 / 3.0)
        else:
            share = np.full((3, len(L)), 1.0 / 3.0)
        mono = np.maximum.accumulate(neutral[:, i]) if neutral[-1, i] > neutral[0, i] else np.maximum.accumulate(neutral[::-1, i])[::-1]

        def at(dnet):
            k = np.interp(dnet, mono, np.arange(len(L))) if neutral[-1, i] > neutral[0, i] else \
                np.interp(dnet, mono[::-1], np.arange(len(L))[::-1])
            j = int(round(k))
            return own[j] * share[:, j]

        if len(rows):
            dens = np.asarray(rows, float) - base[i] if np.min(rows) > base[i] - 0.05 else np.asarray(rows, float)
            sig = np.asarray(gran["rms48"][i], float) / 1000.0
            ok = (dens > 0.05) & (sig > 0)
            Ds = np.array([at(x) for x in dens[ok]])  # (m, 3)

            def res(p):
                d, q = p
                a = math.pi * (d / 2) ** 2 * np.array([q * q, 1.0, 1.0 / (q * q)])
                pred = np.sqrt(np.maximum(kappa * (Ds @ a), 1e-12) / A48_UM2)
                return np.log(pred) - np.log(sig[ok])
            from scipy.optimize import least_squares
            best = None
            for d0 in (1.0, 3.0, 8.0):
                f = least_squares(res, [d0, 1.4], bounds=([0.05, 1.0], [60.0, 2.5]))
                best = f if best is None or f.cost < best.cost else best
            d, q = best.x
            rms = float(np.sqrt(np.mean(best.fun ** 2)))
            parts.append(f"{'BGR'[i]} mid {d:.2f} um q {q:.2f} (log rms {rms:.2f}, {ok.sum()} rows)")
        else:
            r1 = gran["rms48_at_1"] / 1000.0
            q = 1.4
            Ds = at(1.0)
            a_rel = np.array([q * q, 1.0, 1.0 / (q * q)]) * math.pi / 4
            d = math.sqrt(r1 * r1 * A48_UM2 / (kappa * float(Ds @ a_rel)))
            parts.append(f"{'BGR'[i]} mid {d:.2f} um")
        cl = [q * d, d, d / q]
        if dmax_mtf and cl[0] > dmax_mtf:
            parts[-1] += f" (fast clamped {cl[0]:.2f} -> {dmax_mtf:.2f} um by the MTF)"
            cl[0] = dmax_mtf
        out.append(cl)
    src = "datasheet RMS rows vs density" if len(rows) else f"RMS {gran['rms48_at_1']:g} at D = 1"
    note = (f"grain.cloud_um: fitted to the {src} with sublayer shares (estimates.grain_fit): "
            f"sigma^2 A48 = kappa sum_s a_s D_s, kappa {kappa:.4f} ({'dye clouds' if chromogenic else 'silver, Nutting'}), "
            f"diameters fast/mid/slow = q d, d, d/q; " + "; ".join(parts)
            + (f"; MTF bound for one cloud (FWHM) {dmax_mtf:.1f} um at {fmax:g} c/mm" if dmax_mtf else ""))
    return out, note


_R = {}


def _resp(st):
    if st not in _R:
        import densitometry as dm
        if st == "V":
            import sheets
            w = sheets.visual_response()
            _R[st] = np.array([w, w, w])
        else:
            _R[st] = dm.responsivity(st)
    return _R[st]


def pgi_to_rms(pgi):
    """Kodak Print Grain Index (4x6 in from 135) -> diffuse RMS x1000 at 48 um.

    PGI is a perceptual scale logarithmic in print granularity (Bartleson grain
    ruler G = 80 log10 sigma + c, US5629769; Kodak tables add 22 PGI per doubling
    of print magnification, so k = 22 / log10 2 = 73). RMS = 3 * 10^((PGI - 25) / 73),
    anchor PGI 25 (visual threshold, Kodak's finest colour negative) = RMS 3 [I].
    Check: Portra 400 PGI 37 -> 4.3 vs Fuji Pro 400H (same class) RMS 4.
    """
    return 3.0 * 10.0 ** ((pgi - 25.0) / 73.0)


# --- ISO speed point -> normal exposure -------------------------------------

def log_h_ref_from_speed_point(kind, log_h_speed):
    """Log H of a normal mid-gray exposure from the ISO speed point.

    Meter calibration K = 12.5, lens factor q = 0.65: H_gray = 8.1 / S lux s.
    B&W (ISO 6): S = 0.8 / H_m (D = 0.1 over base+fog)  -> +1.00
    Colour neg (ISO 5800): S = sqrt(2) / H_m             -> +0.76
    Reversal (ISO 2240): S = 10 / H_m                    -> -0.09
    """
    off = {"BW_Negative": 1.00, "Negative": 0.76, "Reversal": -0.09}[kind]
    return log_h_speed + off
