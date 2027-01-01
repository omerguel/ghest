#!/usr/bin/env python3
"""Image analysis, scopes and reference matching for Ghest agents.

Python 3 standard library only. No pixels are read from disk here: every
analysis tool asks the injected ``render(**kwargs)`` callable for the current
photo (or an edit preview) and reference tools ask ``reference(path, max_size)``
for a reference file. Both return ``(width, height, rgb_bytes)`` where
``rgb_bytes`` is tightly packed RGB8 sRGB.

Public surface:
    TOOLS                      standard MCP tool definitions, prefixed ghest_
    handle(name, args, render, reference) -> result dict

Invalid input raises ValueError.
"""

import math
import random

# ---------------------------------------------------------------------------
# Constants

_PCT_KEYS = ["p005", "p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "p995"]
_HSL_BANDS = [
    ("red", 0.0),
    ("orange", 30.0),
    ("yellow", 60.0),
    ("green", 120.0),
    ("aqua", 180.0),
    ("blue", 240.0),
    ("purple", 280.0),
    ("magenta", 320.0),
]
_PCT_SPECS = [
    ("p005", 0.5),
    ("p01", 1.0),
    ("p05", 5.0),
    ("p10", 10.0),
    ("p25", 25.0),
    ("p50", 50.0),
    ("p75", 75.0),
    ("p90", 90.0),
    ("p95", 95.0),
    ("p99", 99.0),
    ("p995", 99.5),
]
_WHEEL_KEYS = ("grade_global", "grade_shadows", "grade_midtones", "grade_highlights")
_REVISION_DESC = "Optional revision string from ghest_get_edit."

# ---------------------------------------------------------------------------
# Validation

def _clamp(v, lo, hi):
    if v < lo:
        v = lo
    elif v > hi:
        v = hi
    if v == 0.0:
        return 0.0
    return v


def _r(v, nd=2):
    x = round(float(v), nd)
    if x == 0.0:
        return 0.0
    return x


def _finite_number(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError("%s: expected a finite number" % name)
    try:
        f = float(v)
    except (OverflowError, ValueError):
        raise ValueError("%s: expected a finite number" % name)
    if not math.isfinite(f):
        raise ValueError("%s: expected a finite number" % name)
    return f


def _num_arg(v, name, lo=None, hi=None):
    f = _finite_number(v, name)
    if lo is not None and f < lo:
        raise ValueError("%s: must be >= %s" % (name, lo))
    if hi is not None and f > hi:
        raise ValueError("%s: must be <= %s" % (name, hi))
    return f


def _int_arg(v, name, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError("%s: expected an integer" % name)
    if lo is not None and v < lo:
        raise ValueError("%s: must be >= %s" % (name, lo))
    if hi is not None and v > hi:
        raise ValueError("%s: must be <= %s" % (name, hi))
    return v


def _opt_int(args, key, default, lo, hi):
    if key not in args:
        return default
    return _int_arg(args[key], key, lo, hi)


def _validate_region(v):
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        raise ValueError("region: expected [x, y, w, h]")
    x, y, w, h = (_finite_number(c, "region[%d]" % i) for i, c in enumerate(v))
    if x < 0 or y < 0 or x > 1 or y > 1:
        raise ValueError("region: x and y must be in 0..1")
    if w <= 0 or h <= 0:
        raise ValueError("region: w and h must be > 0")
    if x + w > 1.0 + 1e-9 or y + h > 1.0 + 1e-9:
        raise ValueError("region: x + w and y + h must be <= 1")
    return [x, y, min(w, 1.0 - x), min(h, 1.0 - y)]


def _check_args(args, allowed, tool):
    if not isinstance(args, dict):
        raise ValueError("args: expected an object")
    extra = sorted(k for k in args if k not in allowed)
    if extra:
        raise ValueError("%s: unknown argument(s): %s" % (tool, ", ".join(extra)))


def _as_image(img, label):
    if not isinstance(img, (tuple, list)) or len(img) != 3:
        raise ValueError("%s: expected (width, height, rgb_bytes)" % label)
    w, h, data = img
    if isinstance(w, bool) or not isinstance(w, int) or w <= 0:
        raise ValueError("%s: width must be a positive integer" % label)
    if isinstance(h, bool) or not isinstance(h, int) or h <= 0:
        raise ValueError("%s: height must be a positive integer" % label)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("%s: pixel data must be bytes" % label)
    data = bytes(data)
    if len(data) != w * h * 3:
        raise ValueError("%s: pixel data length %d does not match %dx%dx3" % (label, len(data), w, h))
    return w, h, data


def _render_kwargs(args, default_max_size):
    """The arguments of a render call from the render options of a tool."""
    max_size = _opt_int(args, "max_size", default_max_size, 16, MAX_SIZE)
    kwargs = {"max_size": max_size}
    if "region" in args:
        kwargs["region"] = _validate_region(args["region"])
    if "before" in args:
        if not isinstance(args["before"], bool):
            raise ValueError("before: expected true or false")
        kwargs["before"] = args["before"]
    if "patch" in args:
        p = args["patch"]
        if not isinstance(p, dict):
            raise ValueError("patch: expected an object")
        kwargs["patch"] = p
    if "photo" in args:
        ph = args["photo"]
        if not isinstance(ph, str) or not ph.strip():
            raise ValueError("photo: expected a non-empty string")
        kwargs["photo"] = ph
    if "revision" in args:
        rv = args["revision"]
        if isinstance(rv, bool) or not isinstance(rv, (int, str)):
            raise ValueError("revision: expected an integer or non-empty string")
        if isinstance(rv, str) and not rv.strip():
            raise ValueError("revision: expected an integer or non-empty string")
        kwargs["revision"] = rv
    return kwargs


def _render_image(render, args, default_max_size):
    if not callable(render):
        raise ValueError("render is not available")
    kwargs = _render_kwargs(args, default_max_size)
    try:
        img = render(**kwargs)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("render failed: %s" % exc) from exc
    return _as_image(img, "render")


def _reference_path(args):
    if "path" in args and "reference" in args:
        raise ValueError("path / reference: provide only one")
    path = args.get("path", args.get("reference"))
    if not isinstance(path, str) or not path.strip():
        raise ValueError("path: expected a non-empty string")
    return path


def _load_reference(reference, path, max_size):
    if not callable(reference):
        raise ValueError("reference is not available")
    try:
        img = reference(path, max_size)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("reference failed: %s" % exc) from exc
    return _as_image(img, "reference")


# ---------------------------------------------------------------------------
# Colour maths

def _srgb_to_linear(v):
    if v <= 0.04045:
        return v / 12.92
    return ((v + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(v):
    if v <= 0.0:
        return 0.0
    if v >= 1.0:
        return 1.0
    if v <= 0.0031308:
        return v * 12.92
    return 1.055 * (v ** (1.0 / 2.4)) - 0.055


_LIN_LUT = [_srgb_to_linear(v / 255.0) for v in range(256)]


def _lab_f(t):
    if t > 0.008856451679:
        return t ** (1.0 / 3.0)
    return 7.787037037 * t + 16.0 / 116.0


def _lab_from_linear(rl, gl, bl):
    x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047
    y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl
    z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883
    fx = _lab_f(x)
    fy = _lab_f(y)
    fz = _lab_f(z)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def _lab_from_rgb(r, g, b):
    """Lab (D65) from sRGB values in 0..255 (floats accepted)."""
    rf = _clamp(r, 0.0, 255.0) / 255.0
    gf = _clamp(g, 0.0, 255.0) / 255.0
    bf = _clamp(b, 0.0, 255.0) / 255.0
    return _lab_from_linear(_srgb_to_linear(rf), _srgb_to_linear(gf), _srgb_to_linear(bf))


def _hue_from_rgb_values(r, g, b):
    """HSV hue 0..360 for any real RGB vector (works on difference vectors)."""
    mx = max(r, g, b)
    mn = min(r, g, b)
    d = mx - mn
    if d <= 1e-12:
        return 0.0
    if mx == r:
        h = 60.0 * (((g - b) / d) % 6.0)
    elif mx == g:
        h = 60.0 * (((b - r) / d) + 2.0)
    else:
        h = 60.0 * (((r - g) / d) + 4.0)
    return h % 360.0


def _hex_from_rgb(r, g, b):
    ri = int(_clamp(round(r), 0, 255))
    gi = int(_clamp(round(g), 0, 255))
    bi = int(_clamp(round(b), 0, 255))
    return "#%02x%02x%02x" % (ri, gi, bi)


def _ycbcr(r, g, b):
    """r, g, b in 0..255 -> (Y 0..1, Cb, Cr) full-range Rec.709."""
    rf = r / 255.0
    gf = g / 255.0
    bf = b / 255.0
    y = 0.2126 * rf + 0.7152 * gf + 0.0722 * bf
    cb = (bf - y) / 1.8556
    cr = (rf - y) / 1.5748
    return y, cb, cr


# ---------------------------------------------------------------------------
# Pixel helpers

def _luma_bytes(w, h, data):
    n = w * h
    r = data[0::3]
    g = data[1::3]
    b = data[2::3]
    lb = bytearray(n)
    for i in range(n):
        v = int(0.2126 * r[i] + 0.7152 * g[i] + 0.0722 * b[i] + 0.5)
        if v > 255:
            v = 255
        elif v < 0:
            v = 0
        lb[i] = v
    return r, g, b, lb


def _hist_luma(lb):
    hist = [0] * 256
    for v in lb:
        hist[v] += 1
    return hist


def _percentile(hist, total, p):
    if total <= 0:
        return 0.0
    target = (total - 1) * (p / 100.0)
    cum = 0
    for v, c in enumerate(hist):
        if c:
            cum += c
            if cum > target:
                return float(v)
    return 255.0


_GRAIN_BLOCK = 8  # pixels: the side of the blocks that the grain estimate reads


def _grain_stats(lb, w, h):
    """Grain of a luma image: the noise of its smoothest parts.

    Grain is in every part of a photo; texture (leaves, cloth, hair) is not. The residual of each pixel
    against its four neighbours is measured in blocks, and the estimate comes from the blocks with the
    least residual, so fine texture does not read as grain. Clipped blocks have no grain and are left out.
    """
    none = {"sigma": 0.0, "amount": 0.0, "size": 25.0, "roughness": 50.0}
    if w < 3 or h < 3:
        return dict(none)
    rw = w - 2
    rh = h - 2
    nres = rw * rh
    res = [0.0] * nres
    k = 0
    for y in range(1, h - 1):
        base = y * w
        for x in range(1, w - 1):
            i = base + x
            res[k] = lb[i] - (lb[i - 1] + lb[i + 1] + lb[i - w] + lb[i + w]) * 0.25
            k += 1
    size = _GRAIN_BLOCK
    blocks = []  # (sigma, x, y)
    for by in range(0, rh - size + 1, size):
        for bx in range(0, rw - size + 1, size):
            level = 0
            vals = []
            for y in range(by, by + size):
                row = y * rw + bx
                vals.extend(res[row:row + size])
                level += lb[(y + 1) * w + bx + 1 + size // 2]
            level /= size
            if level < 6.0 or level > 249.0:
                continue
            vals = sorted(abs(v) for v in vals)
            blocks.append((1.4826 * vals[len(vals) // 2], bx, by))
    if len(blocks) >= 16:
        blocks.sort()
        sigma = blocks[len(blocks) // 5][0]
        # The blocks near that level give the shape of the grain.
        used = [(bx, by, size) for s, bx, by in blocks if s <= sigma * 1.5 + 0.05]
    else:
        absres = sorted(abs(v) for v in res)
        sigma = 1.4826 * absres[nres // 2]
        used = [(0, 0, 0)]  # the whole image
    if sigma <= 1e-6:
        return dict(none)
    amount = _clamp(round((sigma - 0.3) * 14.0), 0, 100)
    if amount <= 0:
        return {"sigma": _r(sigma, 3), "amount": 0.0, "size": 25.0, "roughness": 50.0}
    count = 0
    sum2 = sum4 = pair1 = pair2 = 0.0
    for bx, by, side in used:
        x1, y1 = (bx + side, by + side) if side else (rw, rh)
        for y in range(by, y1):
            off = y * rw
            prev = None
            for x in range(bx, x1):
                e = res[off + x]
                e2 = e * e
                sum2 += e2
                sum4 += e2 * e2
                count += 1
                if prev is not None:
                    pair2 += prev * prev
                    pair1 += prev * e
                prev = e
    var = sum2 / count if count else 0.0
    kurt = (sum4 / count) / (var * var) if var > 0 else 3.0
    corr = pair1 / pair2 if pair2 > 0 else 0.0
    grain_size = _clamp(round(25.0 + (corr + 0.4) * 70.0), 0, 100)
    roughness = _clamp(round(50.0 + (kurt - 3.0) * 12.0), 0, 100)
    return {
        "sigma": _r(sigma, 2),
        "amount": float(amount),
        "size": float(grain_size),
        "roughness": float(roughness),
    }


def _sharpness(lb, w, h):
    if w < 2 or h < 2:
        return 0.0
    n = w * h
    step = max(1, int(math.sqrt(n / 40000.0)))
    total = 0.0
    count = 0
    for y in range(0, h - 1, step):
        base = y * w
        for x in range(0, w - 1, step):
            i = base + x
            total += abs(lb[i + 1] - lb[i]) + abs(lb[i + w] - lb[i])
            count += 1
    if count == 0:
        return 0.0
    return total / (2.0 * count)


# ---------------------------------------------------------------------------
# Image analysis

def _dynamic_range_stops(pct, lhist):
    hi_v = pct["p995"]
    if hi_v <= 0:
        return 0.0
    lo_v = pct["p005"]
    if lo_v <= 0:
        lo_v = pct["p05"]
    if lo_v <= 0:
        lo_v = pct["p10"]
    if lo_v <= 0:
        for v in range(1, 256):
            if lhist[v] > 0:
                lo_v = float(v)
                break
    if lo_v <= 0:
        return 0.0
    lo_lin = _LIN_LUT[int(_clamp(round(lo_v), 0, 255))]
    hi_lin = _LIN_LUT[int(_clamp(round(hi_v), 0, 255))]
    if lo_lin <= 0 or hi_lin <= lo_lin:
        return 0.0
    return _clamp(math.log2(hi_lin / lo_lin), 0.0, 20.0)


def _analyze_image(w, h, data):
    n = w * h
    r = data[0::3]
    g = data[1::3]
    b = data[2::3]
    lb = bytearray(n)
    lhist = [0] * 256
    sum_l2 = 0
    for i in range(n):
        v = int(0.2126 * r[i] + 0.7152 * g[i] + 0.0722 * b[i] + 0.5)
        if v > 255:
            v = 255
        elif v < 0:
            v = 0
        lb[i] = v
        lhist[v] += 1
        sum_l2 += v * v
    mean_r = sum(r) / n
    mean_g = sum(g) / n
    mean_b = sum(b) / n
    mean_luma = 0.2126 * mean_r + 0.7152 * mean_g + 0.0722 * mean_b
    std_luma = math.sqrt(max(sum_l2 / n - mean_luma * mean_luma, 0.0))

    pct = {key: _percentile(lhist, n, p) for key, p in _PCT_SPECS}
    dr_stops = _dynamic_range_stops(pct, lhist)

    step = max(1, n // 40000)
    samples = 0
    sl = sa = sb = 0.0
    s_sat = 0.0
    s_chroma = 0.0
    s_lin = 0.0
    s_cb = 0.0
    s_cr = 0.0
    neutral = 0
    vivid = 0
    chroma_vals = []
    chroma_zone = [0.0, 0.0, 0.0]
    hue_cnt = [0] * 12
    hue_sat = [0.0] * 12
    hue_chroma = [0.0] * 12
    z_rgb = [[0.0, 0.0, 0.0] for _ in range(3)]
    z_lab = [[0.0, 0.0, 0.0] for _ in range(3)]
    z_cnt = [0, 0, 0]
    for i in range(0, n, step):
        ri = r[i]
        gi = g[i]
        bi = b[i]
        L, a, bb = _lab_from_linear(_LIN_LUT[ri], _LIN_LUT[gi], _LIN_LUT[bi])
        mx = ri if ri >= gi else gi
        if bi > mx:
            mx = bi
        mn = ri if ri <= gi else gi
        if bi < mn:
            mn = bi
        sat = (mx - mn) / mx if mx > 0 else 0.0
        chroma = math.hypot(a, bb)
        chroma_vals.append(chroma)
        if chroma < 5.0:
            neutral += 1
        if chroma >= 25.0:
            vivid += 1
        _y, cb, cr = _ycbcr(ri, gi, bi)
        s_cb += cb
        s_cr += cr
        if sat >= 0.10 and mx > 0:
            hue = _hue_from_rgb_values(ri, gi, bi)
            hbin = int(hue // 30.0) % 12
            hue_cnt[hbin] += 1
            hue_sat[hbin] += sat
            hue_chroma[hbin] += chroma
        lv = lb[i]
        zone = 0 if lv < 85 else (1 if lv < 170 else 2)
        z_rgb[zone][0] += ri
        z_rgb[zone][1] += gi
        z_rgb[zone][2] += bi
        z_lab[zone][0] += L
        z_lab[zone][1] += a
        z_lab[zone][2] += bb
        z_cnt[zone] += 1
        chroma_zone[zone] += chroma
        sl += L
        sa += a
        sb += bb
        s_sat += sat
        s_chroma += chroma
        s_lin += _LIN_LUT[lv]
        samples += 1

    mean_lab = [sl / samples, sa / samples, sb / samples]
    mean_sat = 100.0 * s_sat / samples
    mean_chroma = s_chroma / samples
    mean_linear = s_lin / samples

    zones = {}
    names = ("shadows", "midtones", "highlights")
    for zi, zname in enumerate(names):
        c = z_cnt[zi]
        if c > 0:
            rgb = [z_rgb[zi][j] / c for j in range(3)]
            lab = [z_lab[zi][j] / c for j in range(3)]
        else:
            rgb = [0.0, 0.0, 0.0]
            lab = [0.0, 0.0, 0.0]
        zones[zname] = {
            "rgb": [_r(x, 2) for x in rgb],
            "lab": [_r(x, 2) for x in lab],
            "share_pct": _r(100.0 * c / samples, 1),
        }

    chroma_sorted = sorted(chroma_vals)
    chroma_p90 = chroma_sorted[int(0.9 * (len(chroma_sorted) - 1))] if chroma_sorted else 0.0
    cast_chroma = math.hypot(mean_lab[1], mean_lab[2])
    lab_hue = (math.degrees(math.atan2(mean_lab[2], mean_lab[1])) % 360.0) if cast_chroma >= 0.1 else 0.0
    by_luma = {}
    for zi, zname in enumerate(names):
        by_luma[zname] = _r(chroma_zone[zi] / z_cnt[zi], 2) if z_cnt[zi] > 0 else 0.0
    chroma_relations = {
        "mean_a": _r(mean_lab[1], 2),
        "mean_b": _r(mean_lab[2], 2),
        "lab_hue_deg": _r(lab_hue, 1),
        "mean_cb": _r(s_cb / samples, 4),
        "mean_cr": _r(s_cr / samples, 4),
        "p90": _r(chroma_p90, 2),
        "neutral_pct": _r(100.0 * neutral / samples, 2),
        "vivid_pct": _r(100.0 * vivid / samples, 2),
        "by_luma": by_luma,
    }
    hue_centers = [15.0 + 30.0 * i for i in range(12)]
    saturation_by_hue = {
        "bins": 12,
        "centers_deg": hue_centers,
        "share_pct": [_r(100.0 * hue_cnt[i] / samples, 2) for i in range(12)],
        "mean_saturation_pct": [
            _r(100.0 * hue_sat[i] / hue_cnt[i], 2) if hue_cnt[i] > 0 else 0.0 for i in range(12)
        ],
        "mean_chroma": [
            _r(hue_chroma[i] / hue_cnt[i], 2) if hue_cnt[i] > 0 else 0.0 for i in range(12)
        ],
    }

    grain = _grain_stats(lb, w, h)
    sharp = _sharpness(lb, w, h)

    black_pct = 100.0 * sum(lhist[:3]) / n
    white_pct = 100.0 * sum(lhist[253:]) / n
    ch_black = 100.0 * (r.count(0) + g.count(0) + b.count(0)) / (3.0 * n)
    ch_white = 100.0 * (r.count(255) + g.count(255) + b.count(255)) / (3.0 * n)

    p95 = pct["p95"]
    p995 = pct["p995"]
    rolloff = (p995 - p95) / max(255.0 - p95, 4.0)
    rolloff = _clamp(rolloff, 0.0, 1.0) * (1.0 - min(1.0, white_pct / 20.0))

    luma_out = {key: _r(pct[key], 1) for key in _PCT_KEYS}
    return {
        "width": w,
        "height": h,
        "pixels": n,
        "mean_rgb": [_r(mean_r, 2), _r(mean_g, 2), _r(mean_b, 2)],
        "mean_lab": [_r(mean_lab[0], 2), _r(mean_lab[1], 2), _r(mean_lab[2], 2)],
        "mean_luma": _r(mean_luma, 2),
        "median_luma": _r(pct["p50"], 1),
        "std_luma": _r(std_luma, 2),
        "mean_linear": _r(mean_linear, 4),
        "luma": luma_out,
        "contrast": _r(pct["p95"] - pct["p05"], 1),
        "dynamic_range_stops": _r(dr_stops, 2),
        "saturation": _r(mean_sat, 2),
        "chroma": _r(mean_chroma, 2),
        "chroma_relations": chroma_relations,
        "saturation_by_hue": saturation_by_hue,
        "sharpness": _r(sharp, 2),
        "grain": grain,
        "rolloff": _r(rolloff, 3),
        "clipping": {
            "black_pct": _r(black_pct, 2),
            "white_pct": _r(white_pct, 2),
            "channel_black_pct": _r(ch_black, 2),
            "channel_white_pct": _r(ch_white, 2),
        },
        "zones": zones,
    }


def _summary(a):
    return {
        "width": a["width"],
        "height": a["height"],
        "mean_rgb": a["mean_rgb"],
        "mean_lab": a["mean_lab"],
        "mean_luma": a["mean_luma"],
        "median_luma": a["median_luma"],
        "mean_linear": a["mean_linear"],
        "luma": a["luma"],
        "contrast": a["contrast"],
        "dynamic_range_stops": a["dynamic_range_stops"],
        "saturation": a["saturation"],
        "chroma": a["chroma"],
        "chroma_relations": a["chroma_relations"],
        "saturation_by_hue": a["saturation_by_hue"],
        "sharpness": a["sharpness"],
        "grain": a["grain"],
        "rolloff": a["rolloff"],
        "clipping": a["clipping"],
        "zones": a["zones"],
    }


# ---------------------------------------------------------------------------
# Palette

def _palette_from_image(w, h, data, k):
    n = w * h
    r = data[0::3]
    g = data[1::3]
    b = data[2::3]
    m = min(n, 4096)
    rng = random.Random(0x9E3779B9)
    if m < n:
        idxs = rng.sample(range(n), m)
    else:
        idxs = list(range(n))
    pts = []
    for i in idxs:
        ri = r[i]
        gi = g[i]
        bi = b[i]
        L, a, bb = _lab_from_linear(_LIN_LUT[ri], _LIN_LUT[gi], _LIN_LUT[bi])
        pts.append((float(ri), float(gi), float(bi), L, a, bb))
    rng = random.Random(0xA11CE)
    centers = []
    first = rng.randrange(len(pts))
    centers.append((pts[first][3], pts[first][4], pts[first][5]))
    while len(centers) < k:
        best_i = -1
        best_d = 0.0
        dists = []
        total = 0.0
        for p in pts:
            L, a, bb = p[3], p[4], p[5]
            dmin = 1e30
            for c in centers:
                d = (L - c[0]) ** 2 + (a - c[1]) ** 2 + (bb - c[2]) ** 2
                if d < dmin:
                    dmin = d
            dists.append(dmin)
            total += dmin
        if total <= 1e-12:
            break
        pick = rng.random() * total
        cum = 0.0
        for i, d in enumerate(dists):
            cum += d
            if cum >= pick:
                best_i = i
                break
        if best_i < 0:
            best_i = len(pts) - 1
        p = pts[best_i]
        centers.append((p[3], p[4], p[5]))

    for _ in range(12):
        sums = [[0.0, 0.0, 0.0] for _ in centers]
        counts = [0] * len(centers)
        for p in pts:
            L, a, bb = p[3], p[4], p[5]
            best = 0
            bd = 1e30
            for ci, c in enumerate(centers):
                d = (L - c[0]) ** 2 + (a - c[1]) ** 2 + (bb - c[2]) ** 2
                if d < bd:
                    bd = d
                    best = ci
            sums[best][0] += L
            sums[best][1] += a
            sums[best][2] += bb
            counts[best] += 1
        new_centers = []
        moved = 0.0
        for ci, c in enumerate(centers):
            if counts[ci] <= 0:
                continue
            nc = (sums[ci][0] / counts[ci], sums[ci][1] / counts[ci], sums[ci][2] / counts[ci])
            moved = max(moved, abs(nc[0] - c[0]) + abs(nc[1] - c[1]) + abs(nc[2] - c[2]))
            new_centers.append(nc)
        if not new_centers:
            break
        centers = new_centers
        if moved < 0.02:
            break

    # Final assignment using RGB means.
    sums_rgb = [[0.0, 0.0, 0.0] for _ in centers]
    counts = [0] * len(centers)
    for p in pts:
        L, a, bb = p[3], p[4], p[5]
        best = 0
        bd = 1e30
        for ci, c in enumerate(centers):
            d = (L - c[0]) ** 2 + (a - c[1]) ** 2 + (bb - c[2]) ** 2
            if d < bd:
                bd = d
                best = ci
        sums_rgb[best][0] += p[0]
        sums_rgb[best][1] += p[1]
        sums_rgb[best][2] += p[2]
        counts[best] += 1
    clusters = []
    for ci in range(len(centers)):
        c = counts[ci]
        if c <= 0:
            continue
        mr = sums_rgb[ci][0] / c
        mg = sums_rgb[ci][1] / c
        mb = sums_rgb[ci][2] / c
        L, a, bb = _lab_from_rgb(mr, mg, mb)
        clusters.append({
            "hex": _hex_from_rgb(mr, mg, mb),
            "rgb": [int(round(mr)), int(round(mg)), int(round(mb))],
            "lab": [_r(L, 2), _r(a, 2), _r(bb, 2)],
            "share_pct": 100.0 * c / len(pts),
            "_mr": mr, "_mg": mg, "_mb": mb, "_L": L, "_a": a, "_b": bb,
        })
    clusters.sort(key=lambda c: (-c["share_pct"], c["hex"]))
    out = []
    for c in clusters:
        out.append({
            "hex": c["hex"],
            "rgb": c["rgb"],
            "lab": c["lab"],
            "share_pct": _r(c["share_pct"], 2),
        })
    return out


def _palette_distance(ref_colors, cur_colors):
    if not ref_colors or not cur_colors:
        return 0.0
    total = 0.0
    wsum = 0.0
    for rc in ref_colors:
        rl = rc["lab"]
        best = 1e30
        for cc in cur_colors:
            cl = cc["lab"]
            d = math.sqrt((rl[0] - cl[0]) ** 2 + (rl[1] - cl[1]) ** 2 + (rl[2] - cl[2]) ** 2)
            if d < best:
                best = d
        w = rc["share_pct"]
        total += w * best
        wsum += w
    return total / wsum if wsum > 0 else 0.0


# ---------------------------------------------------------------------------
# Histograms, sample, scopes

def _histograms(w, h, data, bins):
    n = w * h
    r = data[0::3]
    g = data[1::3]
    b = data[2::3]
    lb = bytearray(n)
    for i in range(n):
        v = int(0.2126 * r[i] + 0.7152 * g[i] + 0.0722 * b[i] + 0.5)
        lb[i] = 255 if v > 255 else (0 if v < 0 else v)

    def channel_hist(plane):
        hist = [0] * 256
        for v in plane:
            hist[v] += 1
        out = [0] * bins
        for v, c in enumerate(hist):
            if c:
                out[v * bins // 256] += c
        return [100.0 * c / n for c in out]

    lhist = _hist_luma(lb)
    chans = {
        "r": channel_hist(r),
        "g": channel_hist(g),
        "b": channel_hist(b),
        "luma": channel_hist(lb),
    }
    black_pct = 100.0 * sum(lhist[:3]) / n
    white_pct = 100.0 * sum(lhist[253:]) / n
    ch_black = 100.0 * (r.count(0) + g.count(0) + b.count(0)) / (3.0 * n)
    ch_white = 100.0 * (r.count(255) + g.count(255) + b.count(255)) / (3.0 * n)
    return {
        "width": w,
        "height": h,
        "pixels": n,
        "bins": bins,
        "channels": {k: [_r(v, 2) for v in arr] for k, arr in chans.items()},
        "clipped": {
            "black_pct": _r(black_pct, 2),
            "white_pct": _r(white_pct, 2),
            "channel_black_pct": _r(ch_black, 2),
            "channel_white_pct": _r(ch_white, 2),
        },
    }


def _sample_image(w, h, data, x, y, radius):
    cx = int(x * w)
    if cx >= w:
        cx = w - 1
    if cx < 0:
        cx = 0
    cy = int(y * h)
    if cy >= h:
        cy = h - 1
    if cy < 0:
        cy = 0
    x0 = max(0, cx - radius)
    x1 = min(w - 1, cx + radius)
    y0 = max(0, cy - radius)
    y1 = min(h - 1, cy + radius)
    sr = sg = sb = 0
    count = 0
    for yy in range(y0, y1 + 1):
        base = yy * w
        for xx in range(x0, x1 + 1):
            i = base + xx
            j = i * 3
            sr += data[j]
            sg += data[j + 1]
            sb += data[j + 2]
            count += 1
    rr = sr / count
    gg = sg / count
    bb = sb / count
    L, a, b = _lab_from_rgb(rr, gg, bb)
    luma = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb
    mx = max(rr, gg, bb)
    mn = min(rr, gg, bb)
    hsv_s = (mx - mn) / mx if mx > 0 else 0.0
    return {
        "x": _r(x, 4),
        "y": _r(y, 4),
        "px": [cx, cy],
        "radius": radius,
        "box": [x0, y0, x1 - x0 + 1, y1 - y0 + 1],
        "rgb": [_r(rr, 2), _r(gg, 2), _r(bb, 2)],
        "hex": _hex_from_rgb(rr, gg, bb),
        "lab": [_r(L, 2), _r(a, 2), _r(b, 2)],
        "luma": _r(luma, 2),
        "hsv": {
            "h": _r(_hue_from_rgb_values(rr, gg, bb), 1),
            "s": _r(100.0 * hsv_s, 2),
            "v": _r(100.0 * mx / 255.0, 2),
        },
    }


def _new_canvas(w, h, bg=(14, 14, 16)):
    row = bytes(bg) * w
    return bytearray(row * h)


def _fill_rect(canvas, cw, ch, x0, y0, rw, rh, color):
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(cw, x0 + rw)
    y1 = min(ch, y0 + rh)
    if x1 <= x0 or y1 <= y0:
        return
    pixel = bytes(color)
    for yy in range(y0, y1):
        start = (yy * cw + x0) * 3
        end = (yy * cw + x1) * 3
        canvas[start:end] = pixel * (x1 - x0)


def _put_px(canvas, cw, ch, x, y, color):
    if 0 <= x < cw and 0 <= y < ch:
        i = (y * cw + x) * 3
        canvas[i] = color[0]
        canvas[i + 1] = color[1]
        canvas[i + 2] = color[2]


def _draw_line(canvas, cw, ch, x0, y0, x1, y1, color):
    x0 = int(round(x0))
    y0 = int(round(y0))
    x1 = int(round(x1))
    y1 = int(round(y1))
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        _put_px(canvas, cw, ch, x0, y0, color)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _draw_circle(canvas, cw, ch, cx, cy, rad, color):
    steps = max(24, int(rad * 6))
    prev = None
    for i in range(steps + 1):
        a = 2.0 * math.pi * i / steps
        p = (cx + rad * math.cos(a), cy + rad * math.sin(a))
        if prev is not None:
            _draw_line(canvas, cw, ch, prev[0], prev[1], p[0], p[1], color)
        prev = p


def _grid_level_pct(grid, levels, p):
    total = 0
    for row in grid:
        total += sum(row)
    if total <= 0:
        return 0.0
    target = (total - 1) * (p / 100.0)
    cum = 0
    for lv, row in enumerate(grid):
        c = sum(row)
        if c:
            if cum + c > target:
                return (lv + 0.5) / levels * 255.0
            cum += c
    return (levels - 0.5) / levels * 255.0


def _waveform(w, h, data, cols, levels, channels, include_grid=False):
    n = w * h
    r = data[0::3]
    g = data[1::3]
    b = data[2::3]
    need_luma = channels in ("luma", "all")
    need_rgb = channels in ("rgb", "all")
    grids = {}
    if need_luma:
        grids["luma"] = [[0] * cols for _ in range(levels)]
    if need_rgb:
        for key in ("r", "g", "b"):
            grids[key] = [[0] * cols for _ in range(levels)]
    xbins = [x * cols // w for x in range(w)]
    col_sum = [0.0] * cols
    col_cnt = [0] * cols
    for y in range(h):
        base = y * w
        for x in range(w):
            i = base + x
            xb = xbins[x]
            ri = r[i]
            gi = g[i]
            bi = b[i]
            lv = int(0.2126 * ri + 0.7152 * gi + 0.0722 * bi + 0.5)
            if lv > 255:
                lv = 255
            col_sum[xb] += lv
            col_cnt[xb] += 1
            if need_luma:
                grids["luma"][lv * levels // 256][xb] += 1
            if need_rgb:
                grids["r"][ri * levels // 256][xb] += 1
                grids["g"][gi * levels // 256][xb] += 1
                grids["b"][bi * levels // 256][xb] += 1
    out_channels = {}
    for key, grid in grids.items():
        mx = 0
        for row in grid:
            m = max(row)
            if m > mx:
                mx = m
        if mx <= 0:
            norm = [[0] * cols for _ in range(levels)]
        else:
            norm = [[int(round(99.0 * c / mx)) for c in row] for row in grid]
        out_channels[key] = norm
    column_mean = []
    for c in range(cols):
        column_mean.append(_r(col_sum[c] / col_cnt[c], 1) if col_cnt[c] else 0.0)
    channel_stats = {}
    for key, grid in grids.items():
        total = 0
        for row in grid:
            total += sum(row)
        if total > 0:
            mean_level = sum(
                (lv + 0.5) / levels * 255.0 * sum(grid[lv]) for lv in range(levels)
            ) / total
        else:
            mean_level = 0.0
        p05 = _grid_level_pct(grid, levels, 5.0)
        p50 = _grid_level_pct(grid, levels, 50.0)
        p95 = _grid_level_pct(grid, levels, 95.0)
        channel_stats[key] = {
            "mean": _r(mean_level, 1),
            "p05": _r(p05, 1),
            "p50": _r(p50, 1),
            "p95": _r(p95, 1),
            "spread": _r(p95 - p05, 1),
        }

    # Scope image: luma panel (when present) plus RGB parade.
    panels = []
    if "luma" in out_channels:
        panels.append(("luma", out_channels["luma"], (226, 226, 232)))
    if need_rgb:
        panels.append(("r", out_channels["r"], (255, 72, 72)))
        panels.append(("g", out_channels["g"], (72, 232, 96)))
        panels.append(("b", out_channels["b"], (80, 132, 255)))
    scale = 2
    margin = 6
    gap = 5
    panel_w = cols * scale
    panel_h = levels * scale
    iw = 2 * margin + len(panels) * panel_w + (len(panels) - 1) * gap
    ih = 2 * margin + panel_h
    canvas = _new_canvas(iw, ih)
    for pi, (_name, grid, color) in enumerate(panels):
        x0 = margin + pi * (panel_w + gap)
        y0 = margin
        for frac in (0.25, 0.5, 0.75):
            gy = y0 + int(frac * panel_h)
            _fill_rect(canvas, iw, ih, x0, gy, panel_w, 1, (34, 34, 40))
        gx = x0 + panel_w // 2
        _fill_rect(canvas, iw, ih, gx, y0, 1, panel_h, (26, 26, 31))
        for lv in range(levels):
            row_y = y0 + panel_h - (lv + 1) * scale
            row = grid[lv]
            for col in range(cols):
                v = row[col]
                if v <= 0:
                    continue
                a = min(1.0, (v / 99.0) ** 0.55)
                pr = int(14 + (color[0] - 14) * a)
                pg = int(14 + (color[1] - 14) * a)
                pb = int(16 + (color[2] - 16) * a)
                _fill_rect(canvas, iw, ih, x0 + col * scale, row_y, scale, scale, (pr, pg, pb))

    result = {
        "width": w,
        "height": h,
        "cols": cols,
        "levels": levels,
        "channel_names": list(out_channels.keys()),
        "channel_stats": channel_stats,
        "column_mean": column_mean,
        "_images": [(iw, ih, bytes(canvas))],
    }
    if include_grid:
        result["channels"] = out_channels
    return result


def _vectorscope(w, h, data, grid, include_grid=False):
    n = w * h
    r = data[0::3]
    g = data[1::3]
    b = data[2::3]
    crange = 0.55
    counts = [[0] * grid for _ in range(grid)]
    stride = max(1, n // 100000)
    chromas = []
    hue_counts = [0] * 12
    samples = 0
    for i in range(0, n, stride):
        ri = r[i]
        gi = g[i]
        bi = b[i]
        y, cb, cr = _ycbcr(ri, gi, bi)
        if cb < -crange:
            cb = -crange
        elif cb > crange:
            cb = crange
        if cr < -crange:
            cr = -crange
        elif cr > crange:
            cr = crange
        col = int((cb + crange) / (2.0 * crange) * grid)
        row = int((crange - cr) / (2.0 * crange) * grid)
        if col < 0:
            col = 0
        elif col >= grid:
            col = grid - 1
        if row < 0:
            row = 0
        elif row >= grid:
            row = grid - 1
        counts[row][col] += 1
        chroma = math.hypot(cb, cr)
        chromas.append(chroma)
        mx = max(ri, gi, bi)
        mn = min(ri, gi, bi)
        if mx > 0 and (mx - mn) / mx >= 0.10:
            hue = _hue_from_rgb_values(ri, gi, bi)
            bi_idx = int(hue // 30.0) % 12
            hue_counts[bi_idx] += 1
        samples += 1
    mx_count = 0
    for row in counts:
        m = max(row)
        if m > mx_count:
            mx_count = m
    if mx_count > 0:
        density = [[int(round(99.0 * c / mx_count)) for c in row] for row in counts]
    else:
        density = [[0] * grid for _ in range(grid)]
    chromas.sort()
    mean_chroma = sum(chromas) / samples if samples else 0.0
    p95 = chromas[int(0.95 * (len(chromas) - 1))] if chromas else 0.0
    max_chroma = chromas[-1] if chromas else 0.0
    hue_pct = [_r(100.0 * c / samples, 2) if samples else 0.0 for c in hue_counts]

    # Vectorscope image.
    scale = max(1, 192 // grid)
    plot = grid * scale
    margin = 8
    iw = plot + 2 * margin
    ih = plot + 2 * margin
    canvas = _new_canvas(iw, ih)
    plot_px = float(plot)

    def to_px(cb, cr):
        px = margin + (cb + crange) / (2.0 * crange) * plot_px
        py = margin + (crange - cr) / (2.0 * crange) * plot_px
        return px, py

    cx = margin + plot * 0.5
    cy = margin + plot * 0.5
    # Graticule axes, circles and skin tone line.
    _fill_rect(canvas, iw, ih, margin, int(cy), plot, 1, (38, 38, 44))
    _fill_rect(canvas, iw, ih, int(cx), margin, 1, plot, (38, 38, 44))
    for rr in (0.4, 0.8):
        _draw_circle(canvas, iw, ih, cx, cy, plot * 0.5 * rr, (44, 44, 52))
    sx, sy = to_px(-0.10, 0.32)
    _draw_line(canvas, iw, ih, cx, cy, sx, sy, (130, 96, 70))
    # Density cloud coloured by its own chroma at mid luma.
    for row in range(grid):
        for col in range(grid):
            v = density[row][col]
            if v <= 0:
                continue
            cb = ((col + 0.5) / grid * 2.0 - 1.0) * crange
            cr = (1.0 - (row + 0.5) / grid * 2.0) * crange
            yy = 0.5
            rf = yy + 1.5748 * cr
            bf = yy + 1.8556 * cb
            gf = (yy - 0.2126 * rf - 0.0722 * bf) / 0.7152
            cr8 = int(_clamp(rf, 0, 1) * 255)
            cg8 = int(_clamp(gf, 0, 1) * 255)
            cb8 = int(_clamp(bf, 0, 1) * 255)
            a = min(1.0, (v / 99.0) ** 0.55)
            pr = int(14 + (cr8 - 14) * a)
            pg = int(14 + (cg8 - 14) * a)
            pb = int(16 + (cb8 - 16) * a)
            _fill_rect(canvas, iw, ih, margin + col * scale, margin + row * scale, scale, scale, (pr, pg, pb))
    # 75% colour bar targets.
    for rgb_t, name in (
        ((191, 0, 0), "r"), ((191, 191, 0), "y"), ((0, 191, 0), "g"),
        ((0, 191, 191), "c"), ((0, 0, 191), "b"), ((191, 0, 191), "m"),
    ):
        _y, cb, cr = _ycbcr(*rgb_t)
        if cb < -crange:
            cb = -crange
        elif cb > crange:
            cb = crange
        if cr < -crange:
            cr = -crange
        elif cr > crange:
            cr = crange
        px, py = to_px(cb, cr)
        ix = int(round(px))
        iy = int(round(py))
        colr = (255, 255, 255) if name == "y" else (rgb_t[0] if rgb_t[0] else 90, rgb_t[1] if rgb_t[1] else 90, rgb_t[2] if rgb_t[2] else 90)
        _fill_rect(canvas, iw, ih, ix - 2, iy, 5, 1, colr)
        _fill_rect(canvas, iw, ih, ix, iy - 2, 1, 5, colr)

    result = {
        "width": w,
        "height": h,
        "grid": grid,
        "range": crange,
        "mean_chroma": _r(mean_chroma, 4),
        "p95_chroma": _r(p95, 4),
        "max_chroma": _r(max_chroma, 4),
        "hue_histogram_pct": hue_pct,
        "_images": [(iw, ih, bytes(canvas))],
    }
    if include_grid:
        result["density"] = density
    return result


# ---------------------------------------------------------------------------
# Comparison helpers

def _tv_hist_distance(lb_ref, lb_cur, bins=64):
    def hist(lb):
        out = [0] * bins
        n = len(lb)
        for v in lb:
            out[v * bins // 256] += 1
        return [c / n for c in out]

    h1 = hist(lb_ref)
    h2 = hist(lb_cur)
    return 0.5 * sum(abs(a - b) for a, b in zip(h1, h2))


def _wheel_delta(ref_rgb, ref_lab, cur_rgb, cur_lab, strength=1.0, sat_gain=6.0, lum_gain=0.5,
                 max_sat=60.0, max_lum=40.0):
    dl = ref_lab[0] - cur_lab[0]
    da = ref_lab[1] - cur_lab[1]
    db = ref_lab[2] - cur_lab[2]
    dr = ref_rgb[0] - cur_rgb[0]
    dg = ref_rgb[1] - cur_rgb[1]
    dbv = ref_rgb[2] - cur_rgb[2]
    mean = (dr + dg + dbv) / 3.0
    cr = dr - mean
    cg = dg - mean
    cb = dbv - mean
    delta = max(cr, cg, cb) - min(cr, cg, cb)
    chroma_delta = math.hypot(da, db)
    sat = _clamp(chroma_delta * sat_gain, 0.0, max_sat) * strength
    if delta < 0.2 or chroma_delta < 0.12 or sat < 0.5:
        hue = 0.0
        sat = 0.0
    else:
        hue = _hue_from_rgb_values(cr, cg, cb)
        hue = round(hue, 1) % 360.0
    lum = _clamp(dl * lum_gain, -max_lum, max_lum) * strength
    return {
        "hue": _r(hue, 1),
        "saturation": _r(_clamp(sat, 0.0, 100.0), 1),
        "luminance": _r(_clamp(lum, -100.0, 100.0), 1),
    }


def _zone_report(zref, zcur):
    return {
        "delta_rgb": [_r(zref["rgb"][i] - zcur["rgb"][i], 2) for i in range(3)],
        "delta_lab": [_r(zref["lab"][i] - zcur["lab"][i], 2) for i in range(3)],
        "wheel_hue": _wheel_delta(zref["rgb"], zref["lab"], zcur["rgb"], zcur["lab"])["hue"],
        "wheel_saturation": _wheel_delta(zref["rgb"], zref["lab"], zcur["rgb"], zcur["lab"])["saturation"],
        "wheel_luminance": _wheel_delta(zref["rgb"], zref["lab"], zcur["rgb"], zcur["lab"])["luminance"],
    }


def _sat_adjust(ref_chroma, cur_chroma):
    if max(ref_chroma, cur_chroma) < 1.5:
        return 0.0
    return _clamp((ref_chroma - cur_chroma) / max(cur_chroma, 2.0) * 40.0, -50.0, 50.0)


def _vib_adjust(ref_sat, cur_sat):
    if max(ref_sat, cur_sat) < 3.0:
        return 0.0
    return _clamp((ref_sat - cur_sat) / max(cur_sat, 3.0) * 25.0, -30.0, 30.0)


def _tonal_mapping(a_ref, a_cur, strength=1.0):
    pct = [p for _key, p in _PCT_SPECS]
    cur = [_r(a_cur["luma"][key], 1) for key in _PCT_KEYS]
    ref = [_r(a_ref["luma"][key], 1) for key in _PCT_KEYS]
    tgt = [_r((1.0 - strength) * c + strength * r, 1) for c, r in zip(cur, ref)]
    return {
        "percentiles": pct,
        "current": cur,
        "reference": ref,
        "target": tgt,
        "points": [[c, r] for c, r in zip(cur, ref)],
    }


def _compare_analyses(a_ref, a_cur, pal_ref, pal_cur, lb_ref, lb_cur):
    ev = math.log2(max(a_ref["mean_linear"], 1e-5) / max(a_cur["mean_linear"], 1e-5))
    cur_std = max(a_cur["std_luma"], 1.0)
    cur_chroma = max(a_cur["chroma"], 0.5)
    zones = {}
    for zname in ("shadows", "midtones", "highlights"):
        zones[zname] = _zone_report(a_ref["zones"][zname], a_cur["zones"][zname])
    delta = {
        "mean_rgb": [_r(a_ref["mean_rgb"][i] - a_cur["mean_rgb"][i], 2) for i in range(3)],
        "mean_lab": [_r(a_ref["mean_lab"][i] - a_cur["mean_lab"][i], 2) for i in range(3)],
        "mean_luma": _r(a_ref["mean_luma"] - a_cur["mean_luma"], 2),
        "median_luma": _r(a_ref["median_luma"] - a_cur["median_luma"], 1),
        "exposure_ev": _r(ev, 3),
        "contrast": _r(a_ref["contrast"] - a_cur["contrast"], 1),
        "std_ratio": _r(a_ref["std_luma"] / cur_std, 3),
        "dynamic_range_stops": _r(a_ref["dynamic_range_stops"] - a_cur["dynamic_range_stops"], 2),
        "saturation": _r(a_ref["saturation"] - a_cur["saturation"], 2),
        "chroma_ratio": _r(a_ref["chroma"] / cur_chroma, 3),
        "sharpness": _r(a_ref["sharpness"] - a_cur["sharpness"], 2),
        "grain_sigma": _r(a_ref["grain"]["sigma"] - a_cur["grain"]["sigma"], 2),
        "grain_amount": _r(a_ref["grain"]["amount"] - a_cur["grain"]["amount"], 1),
        "rolloff": _r(a_ref["rolloff"] - a_cur["rolloff"], 3),
        "clipping": {
            "black_pct": _r(a_ref["clipping"]["black_pct"] - a_cur["clipping"]["black_pct"], 2),
            "white_pct": _r(a_ref["clipping"]["white_pct"] - a_cur["clipping"]["white_pct"], 2),
        },
        "luma_percentiles": {
            key: _r(a_ref["luma"][key] - a_cur["luma"][key], 1) for key in _PCT_KEYS
        },
        "histogram_distance": _r(_tv_hist_distance(lb_ref, lb_cur, 64), 3),
        "palette_distance": _r(_palette_distance(pal_ref, pal_cur), 2),
        "zones": zones,
    }
    ev_s = _clamp(ev, -5.0, 5.0)
    sat_slider = _sat_adjust(a_ref["chroma"], a_cur["chroma"])
    vib_slider = _vib_adjust(a_ref["saturation"], a_cur["saturation"])
    contrast_slider = _clamp((a_ref["std_luma"] / cur_std - 1.0) * 35.0, -60.0, 60.0)
    grade_global = _wheel_delta(
        a_ref["mean_rgb"], a_ref["mean_lab"], a_cur["mean_rgb"], a_cur["mean_lab"],
        strength=1.0, sat_gain=5.0, lum_gain=0.0, max_sat=60.0, max_lum=40.0,
    )
    suggestions = {
        "exposure": _r(ev_s, 2),
        "contrast": _r(contrast_slider, 1),
        "saturation": _r(sat_slider, 1),
        "vibrance": _r(vib_slider, 1),
        "grain_amount": _r(a_ref["grain"]["amount"], 1),
        "grade_global": grade_global,
        "grade_shadows": {
            "hue": zones["shadows"]["wheel_hue"],
            "saturation": zones["shadows"]["wheel_saturation"],
            "luminance": zones["shadows"]["wheel_luminance"],
        },
        "grade_midtones": {
            "hue": zones["midtones"]["wheel_hue"],
            "saturation": zones["midtones"]["wheel_saturation"],
            "luminance": zones["midtones"]["wheel_luminance"],
        },
        "grade_highlights": {
            "hue": zones["highlights"]["wheel_hue"],
            "saturation": zones["highlights"]["wheel_saturation"],
            "luminance": zones["highlights"]["wheel_luminance"],
        },
    }
    return delta, suggestions


# ---------------------------------------------------------------------------
# match_palette

def _band_stats(w, h, data):
    n = w * h
    r = data[0::3]
    g = data[1::3]
    b = data[2::3]
    step = max(1, n // 50000)
    bands = [{"count": 0, "off": 0.0, "s": 0.0, "v": 0.0} for _ in _HSL_BANDS]
    samples = 0
    for i in range(0, n, step):
        ri = r[i]
        gi = g[i]
        bi = b[i]
        mx = max(ri, gi, bi)
        mn = min(ri, gi, bi)
        samples += 1
        if mx <= 0:
            continue
        v = mx / 255.0
        d = mx - mn
        s = d / mx
        if s < 0.12 or v < 0.08:
            continue
        hue = _hue_from_rgb_values(ri, gi, bi)
        best = 0
        best_abs = 1e9
        best_off = 0.0
        for bi_idx, (_name, center) in enumerate(_HSL_BANDS):
            off = (hue - center + 180.0) % 360.0 - 180.0
            ao = abs(off)
            if ao < best_abs:
                best_abs = ao
                best = bi_idx
                best_off = off
        bd = bands[best]
        bd["count"] += 1
        bd["off"] += best_off
        bd["s"] += s
        bd["v"] += v
    out = {}
    for bi_idx, (name, _center) in enumerate(_HSL_BANDS):
        bd = bands[bi_idx]
        c = bd["count"]
        if c > 0:
            out[name] = {
                "count": c,
                "share_pct": 100.0 * c / samples,
                "hue_offset": bd["off"] / c,
                "s": bd["s"] / c,
                "v": bd["v"] / c,
            }
        else:
            out[name] = {"count": 0, "share_pct": 0.0, "hue_offset": 0.0, "s": 0.0, "v": 0.0}
    return out


def _hsl_patch(ref_img, cur_img, strength):
    rw, rh, rdata = ref_img
    cw, ch, cdata = cur_img
    ref_b = _band_stats(rw, rh, rdata)
    cur_b = _band_stats(cw, ch, cdata)
    out = {}
    for name, _center in _HSL_BANDS:
        rb = ref_b[name]
        cb = cur_b[name]
        if rb["count"] == 0 or cb["count"] == 0:
            continue
        if rb["share_pct"] < 0.5 or cb["share_pct"] < 0.5:
            continue
        d_hue = rb["hue_offset"] - cb["hue_offset"]
        hue_s = _clamp(d_hue * 1.6, -50.0, 50.0) * strength
        ratio = rb["s"] / max(cb["s"], 0.05)
        sat_s = _clamp((ratio - 1.0) * 45.0, -50.0, 50.0) * strength
        lum_s = _clamp((rb["v"] - cb["v"]) * 80.0, -40.0, 40.0) * strength
        if max(abs(hue_s), abs(sat_s), abs(lum_s)) < 1.0:
            continue
        out[name] = {
            "hue": _r(hue_s, 1),
            "saturation": _r(sat_s, 1),
            "luminance": _r(lum_s, 1),
        }
    return out


def _tone_model(x, exposure, contrast, shadows, highlights, whites, blacks):
    x = _clamp(x, 0.0, 1.0)
    y = _srgb_to_linear(x) * (2.0 ** exposure)
    y = _linear_to_srgb(_clamp(y, 0.0, 1.0))
    c = 1.0 + contrast / 100.0 * 0.5
    y = 0.45 + (y - 0.45) * c
    y = _clamp(y, 0.0, 1.0)
    y = (
        y
        + shadows / 100.0 * 0.35 * (1.0 - y) ** 2
        + highlights / 100.0 * 0.35 * y * y
        + whites / 100.0 * 0.25 * y ** 3
        + blacks / 100.0 * 0.25 * (1.0 - y) ** 3
    )
    return _clamp(y, 0.0, 1.0)


def _build_tone_curve(a_ref, a_cur, strength, exposure, contrast, shadows, highlights, whites, blacks):
    ref_l = a_ref["luma"]
    cur_l = a_cur["luma"]
    anchors = [(0.0, ref_l["p005"] / 255.0), (1.0, ref_l["p995"] / 255.0)]
    for key in _PCT_KEYS:
        anchors.append((cur_l[key] / 255.0, ref_l[key] / 255.0))
    pairs = []
    for x0, ytarget in anchors:
        target = _clamp((1.0 - strength) * x0 + strength * ytarget, 0.0, 1.0)
        xc = _tone_model(x0, exposure, contrast, shadows, highlights, whites, blacks)
        pairs.append((xc, target))
    pairs.sort(key=lambda p: p[0])
    pts = []
    for xc, target in pairs:
        if pts and xc - pts[-1][0] < 0.002:
            continue
        pts.append((xc, _clamp(target, 0.0, 1.0)))
    if len(pts) < 2:
        y0 = _clamp(strength * ref_l["p005"] / 255.0, 0.0, 1.0)
        y1 = _clamp((1.0 - strength) + strength * ref_l["p995"] / 255.0, 0.0, 1.0)
        pts = [(0.0, y0), (1.0, y1)]
    clean = []
    for xc, yc in pts:
        rx = round(_clamp(xc, 0.0, 1.0), 4)
        ry = round(_clamp(yc, 0.0, 1.0), 4)
        if clean and rx <= clean[-1][0]:
            continue
        clean.append([rx, ry])
        if len(clean) >= 16:
            break
    if len(clean) < 2:
        clean = [[0.0, round(_clamp(strength * ref_l["p005"] / 255.0, 0.0, 1.0), 4)],
                 [1.0, round(_clamp((1.0 - strength) + strength * ref_l["p995"] / 255.0, 0.0, 1.0), 4)]]
        if clean[0][0] >= clean[1][0]:
            clean = [[0.0, 0.0], [1.0, 1.0]]
    return clean


def _match_palette(ref_img, cur_img, strength, k):
    rw, rh, rdata = ref_img
    cw, ch, cdata = cur_img
    a_ref = _analyze_image(rw, rh, rdata)
    a_cur = _analyze_image(cw, ch, cdata)
    pal_ref = _palette_from_image(rw, rh, rdata, k)
    pal_cur = _palette_from_image(cw, ch, cdata, k)
    _, _, _, lb_ref = _luma_bytes(rw, rh, rdata)
    _, _, _, lb_cur = _luma_bytes(cw, ch, cdata)
    delta, _suggest = _compare_analyses(a_ref, a_cur, pal_ref, pal_cur, lb_ref, lb_cur)
    s = strength

    ev_raw = math.log2(max(a_ref["mean_linear"], 1e-5) / max(a_cur["mean_linear"], 1e-5))
    exposure = _clamp(round(ev_raw * s, 2), -5.0, 5.0)
    cur_std = max(a_cur["std_luma"], 1.0)
    contrast = _clamp(round((a_ref["std_luma"] / cur_std - 1.0) * 35.0, 1), -60.0, 60.0) * s
    contrast = _clamp(round(contrast, 1), -100.0, 100.0)

    # Base model after exposure + contrast, used to estimate zone sliders.
    def base_x(key):
        x0 = a_cur["luma"][key] / 255.0
        return _tone_model(x0, exposure, contrast, 0.0, 0.0, 0.0, 0.0)

    def target_y(key):
        x0 = a_cur["luma"][key] / 255.0
        return _clamp((1.0 - s) * x0 + s * (a_ref["luma"][key] / 255.0), 0.0, 1.0)

    xb_sh = base_x("p10")
    xb_hi = base_x("p90")
    xb_wh = base_x("p99")
    xb_bl = base_x("p005")
    shadows = _clamp((target_y("p10") - xb_sh) / max(0.35 * (1.0 - xb_sh) ** 2, 0.02) * 100.0, -100.0, 100.0)
    highlights = _clamp((target_y("p90") - xb_hi) / max(0.35 * xb_hi * xb_hi, 0.02) * 100.0, -100.0, 100.0)
    whites = _clamp((target_y("p99") - xb_wh) / max(0.25 * xb_wh ** 3, 0.02) * 100.0, -100.0, 100.0)
    blacks = _clamp((target_y("p005") - xb_bl) / max(0.25 * (1.0 - xb_bl) ** 3, 0.02) * 100.0, -100.0, 100.0)
    shadows = _clamp(round(shadows, 1), -100.0, 100.0)
    highlights = _clamp(round(highlights, 1), -100.0, 100.0)
    whites = _clamp(round(whites, 1), -100.0, 100.0)
    blacks = _clamp(round(blacks, 1), -100.0, 100.0)

    curve = _build_tone_curve(
        a_ref, a_cur, s, exposure, contrast, shadows, highlights, whites, blacks
    )

    saturation = _clamp(round(_sat_adjust(a_ref["chroma"], a_cur["chroma"]), 1), -50.0, 50.0) * s
    vibrance = _clamp(round(_vib_adjust(a_ref["saturation"], a_cur["saturation"]), 1), -30.0, 30.0) * s
    saturation = _clamp(round(saturation, 1), -100.0, 100.0)
    vibrance = _clamp(round(vibrance, 1), -100.0, 100.0)

    grade_global = _wheel_delta(
        a_ref["mean_rgb"], a_ref["mean_lab"], a_cur["mean_rgb"], a_cur["mean_lab"],
        strength=s, sat_gain=5.0, lum_gain=0.0, max_sat=60.0, max_lum=40.0,
    )
    zones_patch = {}
    for cname, zname, gain, lum_gain in (
        ("grade_shadows", "shadows", 6.0, 0.5),
        ("grade_midtones", "midtones", 6.0, 0.5),
        ("grade_highlights", "highlights", 6.0, 0.45),
    ):
        zr = a_ref["zones"][zname]
        zc = a_cur["zones"][zname]
        zones_patch[cname] = _wheel_delta(
            zr["rgb"], zr["lab"], zc["rgb"], zc["lab"],
            strength=s, sat_gain=gain, lum_gain=lum_gain, max_sat=60.0, max_lum=40.0,
        )
    hsl = _hsl_patch(ref_img, cur_img, s)

    rgrain = a_ref["grain"]
    cgrain = a_cur["grain"]
    grain_amount = _clamp(round((1.0 - s) * cgrain["amount"] + s * rgrain["amount"], 1), 0.0, 100.0)
    grain_size = _clamp(round((1.0 - s) * cgrain["size"] + s * rgrain["size"], 1), 0.0, 100.0)
    grain_roughness = _clamp(round((1.0 - s) * cgrain["roughness"] + s * rgrain["roughness"], 1), 0.0, 100.0)

    patch = {
        "exposure": exposure,
        "contrast": contrast,
        "highlights": highlights,
        "shadows": shadows,
        "whites": whites,
        "blacks": blacks,
        "vibrance": vibrance,
        "saturation": saturation,
        "curve_rgb": curve,
        "grade_global": grade_global,
        "grade_shadows": zones_patch["grade_shadows"],
        "grade_midtones": zones_patch["grade_midtones"],
        "grade_highlights": zones_patch["grade_highlights"],
        "grain_amount": grain_amount,
        "grain_size": grain_size,
        "grain_roughness": grain_roughness,
    }
    if hsl:
        patch["hsl"] = hsl

    tonal_mapping = _tonal_mapping(a_ref, a_cur, s)
    diagnostics = {
        "exposure_ev": delta["exposure_ev"],
        "rolloff": {"reference": a_ref["rolloff"], "render": a_cur["rolloff"]},
        "grain": {
            "reference": rgrain,
            "render": cgrain,
        },
        "histogram_distance": delta["histogram_distance"],
        "palette_distance": delta["palette_distance"],
        "zones": delta["zones"],
        "tonal_mapping": tonal_mapping,
    }
    return {
        "reference": _summary(a_ref),
        "render": _summary(a_cur),
        "patch": patch,
        "strength": _r(s, 2),
        "tonal_mapping": tonal_mapping,
        "diagnostics": diagnostics,
    }


def _match_inputs(args, render, reference):
    """Checks the arguments of a match and loads its two images. view: the arguments of the render."""
    name = "ghest_match_palette"
    _check_args(args, {"max_size", "region", "before", "patch", "photo", "revision", "path", "reference", "k",
                       "strength"}, name)
    path = _reference_path(args)
    max_size = _opt_int(args, "max_size", 384, 16, MAX_SIZE)
    k = _opt_int(args, "k", 6, 1, 16)
    strength = _num_arg(args.get("strength", 1.0), "strength", 0.0, 1.0)
    view = {key: value for key, value in args.items() if key not in ("path", "reference", "k", "strength")}
    ref_img = _load_reference(reference, path, max_size)
    cur_img = _render_image(render, view, 384)
    return path, strength, k, ref_img, cur_img, _render_kwargs(view, 384)


# ---------------------------------------------------------------------------
# Closed-loop match: render the candidate, measure it, correct it.
#
# The estimate of _match_palette comes from one render and a model of the
# sliders, so its result can be far from the target. The loop needs no model:
# each stage moves one control toward one statistic of the target, renders,
# and keeps the step only when the measured distance to the target gets
# smaller.
#
# The two photos show different things, so their statistics are not the same
# when the look is the same. A match that makes them equal (a free tone curve
# through all luma percentiles) gives flat or posterized pictures. The loop
# uses the controls of a normal edit, and each one has a limit: the result
# stays a photo, and the report names the controls that came to their limit.

_LOOP_SAMPLES = 24000  # pixels that a measurement reads
_WHEEL_PRIOR = (-35.0, 3.0)  # wheel hue minus Lab angle (degrees); wheel saturation per unit of Lab chroma
_ZONE_NAMES = ("shadows", "midtones", "highlights")
_ZONE_WHEELS = ("grade_shadows", "grade_midtones", "grade_highlights")
_PCT = {key: index for index, key in enumerate(_PCT_KEYS)}
# Largest change of each control from its value before the match.
_LIMITS = {"exposure": 2.0, "contrast": 30.0, "highlights": 40.0, "shadows": 40.0, "whites": 30.0, "blacks": 30.0,
           "temperature": 35.0, "mired": 50.0, "tint": 25.0, "saturation": 35.0, "wheel": 18.0}
_HSL_LIMITS = {"hue": 12.0, "saturation": 20.0, "luminance": 8.0}
_HSL_SHARE = 5.0  # percent of the pixels that a hue band has in the two images


def _loop_stats(img):
    """Tone and colour of an image for the loop: luma percentiles, mean Lab a and b, mean chroma, zones."""
    w, h, data = img
    n = w * h
    step = max(1, n // _LOOP_SAMPLES) * 3
    hist = [0] * 256
    zones = [[0, 0.0, 0.0] for _ in _ZONE_NAMES]
    sum_a = sum_b = sum_c = 0.0
    count = 0
    lin = _LIN_LUT
    for i in range(0, n * 3, step):
        r = data[i]
        g = data[i + 1]
        b = data[i + 2]
        v = int(0.2126 * r + 0.7152 * g + 0.0722 * b + 0.5)
        if v > 255:
            v = 255
        hist[v] += 1
        _l, a, bb = _lab_from_linear(lin[r], lin[g], lin[b])
        zone = zones[0 if v < 85 else (1 if v < 170 else 2)]
        zone[0] += 1
        zone[1] += a
        zone[2] += bb
        sum_a += a
        sum_b += bb
        sum_c += math.hypot(a, bb)
        count += 1
    return {
        "pct": [_percentile(hist, count, p) for _key, p in _PCT_SPECS],
        "a": sum_a / count,
        "b": sum_b / count,
        "chroma": sum_c / count,
        # share of the pixels, mean a, mean b
        "zones": [(z[0] / count, z[1] / z[0], z[2] / z[0]) if z[0] else (0.0, 0.0, 0.0) for z in zones],
    }


def _loop_target(cur, ref, strength):
    """The statistics that the match aims for: between the render and the reference by strength."""
    def mix(c, r):
        return (1.0 - strength) * c + strength * r

    zones = []
    for (c_share, ca, cb), (r_share, ra, rb) in zip(cur["zones"], ref["zones"]):
        # A zone that one of the images does not have gives no target.
        if c_share < 0.03 or r_share < 0.03:
            zones.append((0.0, 0.0, 0.0))
        else:
            zones.append((r_share, mix(ca, ra), mix(cb, rb)))
    return {
        "pct": [mix(c, r) for c, r in zip(cur["pct"], ref["pct"])],
        "a": mix(cur["a"], ref["a"]),
        "b": mix(cur["b"], ref["b"]),
        "chroma": mix(cur["chroma"], ref["chroma"]),
        "zones": zones,
    }


def _loop_distance(stats, target):
    """Distance of a measurement to the target, in units near one Lab step.

    tone: mean difference of the luma percentiles (percent of the range). cast: difference of the mean
    colour. chroma: difference of the mean chroma. zones: difference of the mean colour of each zone.
    """
    tone = sum(abs(m - t) for m, t in zip(stats["pct"], target["pct"])) / len(target["pct"]) / 2.55
    cast = math.hypot(stats["a"] - target["a"], stats["b"] - target["b"])
    chroma = abs(stats["chroma"] - target["chroma"])
    weight = total = 0.0
    for (share, a, b), (t_share, ta, tb) in zip(stats["zones"], target["zones"]):
        if share >= 0.03 and t_share > 0.0:
            weight += share
            total += share * math.hypot(a - ta, b - tb)
    zones = total / weight if weight > 0.0 else 0.0
    return {"tone": tone, "cast": cast, "chroma": chroma, "zones": zones,
            "total": tone + cast + chroma + 0.5 * zones}


def _deep_merge(base, patch):
    """patch over base, object by object (a partial edit over a partial edit)."""
    out = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _wheel_add(wheel, hue, amount, limit=100.0):
    """A colour wheel value with (hue, amount) added as a vector, so opposite hues cancel."""
    x = y = 0.0
    for h, sat in ((wheel.get("hue", 0.0), wheel.get("saturation", 0.0)), (hue, amount)):
        x += sat * math.cos(math.radians(h))
        y += sat * math.sin(math.radians(h))
    sat = min(limit, math.hypot(x, y))
    return {"hue": round(math.degrees(math.atan2(y, x)) % 360.0, 2) if sat >= 0.05 else 0.0,
            "saturation": round(sat, 2), "luminance": wheel.get("luminance", 0.0)}


def _angle(dy, dx):
    return math.degrees(math.atan2(dy, dx))


def _turn(a):
    """An angle difference in -180..180."""
    return (a + 180.0) % 360.0 - 180.0


def _median_ev(stats):
    return math.log2(max(_srgb_to_linear(stats["pct"][_PCT["p50"]] / 255.0), 1e-4))


class _MatchLoop:
    """Holds the accepted patch (absolute values) with its render, statistics and distance."""

    def __init__(self, shoot, base, target, image, stats, as_shot=0.0):
        self.shoot = shoot
        self.base = base
        self.target = target
        self.image = image
        self.stats = stats
        self.distance = _loop_distance(stats, target)
        self.start = self.distance
        self.as_shot = as_shot  # kelvin of a raw photo as shot; 0: temperature is -100..100
        self.patch = {}
        self.renders = 0
        self.steps = []
        self.limited = []
        # How the wheels act on this photo: learned from the first wheel step.
        self.wheel_turn, self.wheel_rate = _WHEEL_PRIOR

    def value(self, key, default=0.0):
        value = self.patch[key] if key in self.patch else self.base.get(key, default)
        return default if value is None else value

    def attempt(self, stage, change):
        """Renders the accepted patch with change, and accepts it when the total distance gets smaller.

        Returns (accepted, statistics of the render): a refused step still shows how the control acts.
        """
        trial = dict(self.patch)
        trial.update(change)
        image = self.shoot(trial)
        self.renders += 1
        stats = _loop_stats(image)
        distance = _loop_distance(stats, self.target)
        accepted = distance["total"] < self.distance["total"] - 1e-6
        if accepted:
            self.patch, self.image, self.stats, self.distance = trial, image, stats, distance
        self.steps.append({"stage": stage, "accepted": accepted, "distance": _r(distance["total"], 2)})
        return accepted, stats

    def scalar(self, key, measure, goal, guess, tolerance, low=-100.0, high=100.0, least=1.0, digits=1,
               limit=None, decode=None, encode=None):
        """Two steps of one control toward measure(statistics) == goal.

        The first step is a guess and shows how much the control acts; the second step uses that rate.
        decode and encode change between the value of the edit and the value that the steps use.
        """
        decode = decode or (lambda v: v)
        encode = encode or (lambda v: round(v, digits))
        limit = _LIMITS[key] if limit is None else limit
        origin = decode(self.base.get(key) or 0.0)
        low, high = max(low, origin - limit), min(high, origin + limit)
        m0 = measure(self.stats)
        if abs(goal - m0) < tolerance:
            return
        u0 = decode(self.value(key))
        u1 = _clamp(u0 + guess(goal - m0, m0), low, high)
        last, left = u0, goal - m0
        if abs(u1 - u0) >= least:
            accepted, stats = self.attempt(key, {key: encode(u1)})
            m1 = measure(stats)
            if accepted:
                last, left = u1, goal - m1
            rate = (m1 - m0) / (u1 - u0)
            if abs(goal - m1) >= tolerance and abs(rate) > 1e-9:
                u2 = _clamp(u1 + (goal - m1) / rate, low, high)
                if abs(u2 - u1) >= least:
                    accepted, stats = self.attempt(key, {key: encode(u2)})
                    if accepted:
                        last, left = u2, goal - measure(stats)
        if abs(left) >= tolerance and (last - low < least or high - last < least) and key not in self.limited:
            self.limited.append(key)

    # -- tone: the controls of a normal edit, each toward one luma level ----

    def level(self, key, name, gain):
        """A tone control toward one luma percentile of the target."""
        index = _PCT[name]
        self.scalar(key, lambda st: st["pct"][index], self.target["pct"][index], lambda gap, _m: gap * gain, 3.0)

    def tone(self):
        goal = math.log2(max(_srgb_to_linear(self.target["pct"][_PCT["p50"]] / 255.0), 1e-4))

        def exposure():
            self.scalar("exposure", _median_ev, goal, lambda gap, _m: gap, 0.06, -5.0, 5.0, 0.02, 3)

        def spread(st):
            return st["pct"][_PCT["p90"]] - st["pct"][_PCT["p10"]]

        exposure()
        self.scalar("contrast", spread, spread(self.target), lambda gap, m: gap / max(m, 8.0) * 70.0, 4.0)
        self.level("highlights", "p90", 0.7)
        self.level("shadows", "p10", 0.9)
        self.level("whites", "p99", 0.6)
        self.level("blacks", "p01", 0.8)
        exposure()  # the other controls move the median

    # -- white balance: the mean colour ------------------------------------

    def balance(self):
        def mean_b(st):
            return st["b"]

        if self.as_shot > 0.0:
            # Kelvin of a raw photo. The steps use mired: equal steps look equal.
            def decode(kelvin):
                return 1e6 / (kelvin if kelvin and kelvin > 0.0 else self.as_shot)

            def encode(mired):
                return float(int(_clamp(round(1e6 / mired / 10.0) * 10.0, 2000.0, 12000.0)))

            self.scalar("temperature", mean_b, self.target["b"], lambda gap, _m: -3.0 * gap, 0.5, 1e6 / 12000.0,
                        1e6 / 2000.0, 1.0, limit=_LIMITS["mired"], decode=decode, encode=encode)
        else:
            self.scalar("temperature", mean_b, self.target["b"], lambda gap, _m: 2.0 * gap, 0.5)
        self.scalar("tint", lambda st: st["a"], self.target["a"], lambda gap, _m: 2.0 * gap, 0.5, -150.0, 150.0)

    # -- saturation: the mean chroma ---------------------------------------

    def saturation(self):
        goal = self.target["chroma"]
        if max(goal, self.stats["chroma"]) < 1.5:
            return
        if goal < 0.3:
            # A target without colour.
            if self.value("saturation") > -100.0:
                self.attempt("saturation", {"saturation": -100.0})
            return
        self.scalar("saturation", lambda st: st["chroma"], goal, lambda gap, m: gap / max(m, 0.5) * 60.0, 0.4)

    # -- colour wheels: the mean colour of the photo and of each zone -------

    def _wheel_gaps(self, stats, keys):
        """For each wheel: (a, b) of the target minus (a, b) of the measurement, or None when there is no target."""
        gaps = {}
        for key in keys:
            if key == "grade_global":
                gaps[key] = (self.target["a"] - stats["a"], self.target["b"] - stats["b"])
                continue
            index = _ZONE_NAMES.index(key[len("grade_"):])
            share, a, b = stats["zones"][index]
            t_share, ta, tb = self.target["zones"][index]
            gaps[key] = (ta - a, tb - b) if share >= 0.03 and t_share > 0.0 else None
        return gaps

    def wheels(self, stage, keys, least):
        """Two steps for the wheels in keys: the first also measures how a wheel acts on this photo."""
        for _ in range(2):
            before = self.stats
            gaps = self._wheel_gaps(before, keys)
            change, moves = {}, {}
            for key, gap in gaps.items():
                if gap is None or math.hypot(*gap) < least:
                    continue
                hue = (_angle(gap[1], gap[0]) + self.wheel_turn) % 360.0
                amount = _clamp(math.hypot(*gap) * self.wheel_rate, 0.0, _LIMITS["wheel"])
                old = self.value(key, {}) or {}
                # The limit is for the change: a wheel of the edit keeps its part.
                top = min(100.0, (self.base.get(key) or {}).get("saturation", 0.0) + _LIMITS["wheel"])
                change[key] = _wheel_add(old, hue, amount, top)
                moves[key] = (hue, amount)
            if not change:
                return
            _, stats = self.attempt(stage, change)
            after = self._wheel_gaps(stats, keys)
            # What the step did: the direction and the size of the colour change.
            turns, rates = [], []
            for key, (hue, amount) in moves.items():
                if after[key] is None:
                    continue
                da, db = gaps[key][0] - after[key][0], gaps[key][1] - after[key][1]
                if math.hypot(da, db) < 0.15 or amount < 0.5:
                    continue
                turns.append(_turn(hue - _angle(db, da)))
                rates.append(amount / math.hypot(da, db))
            if not turns:
                return  # the wheels do not act (a monochrome edit): stop
            mean_x = sum(math.cos(math.radians(t)) for t in turns)
            mean_y = sum(math.sin(math.radians(t)) for t in turns)
            self.wheel_turn = _angle(mean_y, mean_x)
            self.wheel_rate = _clamp(sum(rates) / len(rates), 0.3, 30.0)

    # -- HSL: hue and saturation of each hue band --------------------------

    def hsl(self, ref_img, strength):
        """One step for the hue bands that the two images share. A band that only one of them has gives no target."""
        ref_bands = _band_stats(*ref_img)

        def shared(bands):
            return [name for name, _center in _HSL_BANDS
                    if min(ref_bands[name]["share_pct"], bands[name]["share_pct"]) >= _HSL_SHARE]

        def band_gap(bands, names):
            weight = total = 0.0
            for name in names:
                rb, cb = ref_bands[name], bands[name]
                share = min(rb["share_pct"], cb["share_pct"])
                weight += share
                total += share * (abs(rb["hue_offset"] - cb["hue_offset"]) / 15.0 + abs(rb["s"] - cb["s"]) * 10.0)
            return total / weight if weight > 0.0 else 0.0

        bands = _band_stats(*self.image)
        names = shared(bands)
        start = band_gap(bands, names)
        if start < 0.15:
            return
        delta = _hsl_patch(ref_img, self.image, strength * 0.6)
        used = self.value("hsl", {}) or {}
        origin = self.base.get("hsl") or {}
        change = {}
        for band in names:
            if band not in delta:
                continue
            old, first = used.get(band, {}), origin.get(band, {})
            change[band] = {}
            for key, value in delta[band].items():
                limit = _HSL_LIMITS[key]
                start_value = first.get(key, 0.0)
                change[band][key] = round(_clamp(old.get(key, 0.0) + value, max(-100.0, start_value - limit),
                                                 min(100.0, start_value + limit)), 1)
        if not change:
            return
        trial = dict(self.patch)
        trial["hsl"] = _deep_merge(self.patch.get("hsl", {}), change)
        image = self.shoot(trial)
        self.renders += 1
        stats = _loop_stats(image)
        distance = _loop_distance(stats, self.target)
        # The bands must come nearer, and the photo as a whole must not go away.
        accepted = (band_gap(_band_stats(*image), names) < start - 0.02
                    and distance["total"] <= self.distance["total"] + 0.15)
        self.steps.append({"stage": "hsl", "accepted": accepted, "distance": _r(distance["total"], 2)})
        if accepted:
            self.patch, self.image, self.stats, self.distance = trial, image, stats, distance


def _loop_report(stats):
    return {
        "luma": {key: _r(v, 1) for key, v in zip(_PCT_KEYS, stats["pct"])},
        "mean_a": _r(stats["a"], 2),
        "mean_b": _r(stats["b"], 2),
        "chroma": _r(stats["chroma"], 2),
    }


def _closed_loop(ref_img, cur_img, strength, base, shoot, as_shot=0.0):
    """Finds the patch (absolute values over base) that brings the render to the look of the reference.

    shoot(patch) renders the edit with patch. as_shot: kelvin of a raw photo as shot, else 0. Returns
    (patch, report). The patch is never worse than no change: a step that does not bring the render
    nearer to the target is not kept.
    """
    ref = _loop_stats(ref_img)
    cur = _loop_stats(cur_img)
    target = _loop_target(cur, ref, strength)
    loop = _MatchLoop(shoot, base, target, cur_img, cur, as_shot)
    loop.tone()
    if target["chroma"] < 2.0:
        # A target without colour: take the colour away, then tint what is left.
        loop.saturation()
        loop.wheels("cast", ("grade_global",), 1.0)
    else:
        # Where the colour is (white balance, the zone wheels) before how much
        # of it (saturation): a tint adds chroma, so saturation first would
        # take the part of the wheels.
        loop.balance()
        loop.wheels("zones", _ZONE_WHEELS, 2.0)
        loop.saturation()
        if loop.distance["cast"] >= 1.0:
            # Saturation moves the mean colour with the chroma, and a new balance moves the chroma.
            loop.balance()
            if loop.distance["chroma"] >= 1.0:
                loop.saturation()
        loop.hsl(ref_img, strength)
    report = {
        "renders": loop.renders,
        "target": _loop_report(target),
        "achieved": _loop_report(loop.stats),
        "distance": {
            "before": {key: _r(value, 2) for key, value in loop.start.items()},
            "after": {key: _r(value, 2) for key, value in loop.distance.items()},
        },
        "limited": loop.limited,
        "steps": loop.steps,
    }
    return loop.patch, report


def match_edit(args, call, render, reference):
    """Match the render to a reference image and give the patch as absolute settings.

    The estimate of one render gives the diagnostics and the grain; the tone and colour settings come
    from the closed loop, which renders each candidate and measures it.
    """
    state = call("get", {"photo": args["photo"]} if "photo" in args else {})
    rev = state["revision"]
    if args.get("revision", rev) != rev:
        raise ValueError("revision conflict")
    target = {"photo": state["photo"]["id"], "revision": rev}
    path, strength, k, ref_img, cur_img, view = _match_inputs({**args, **target}, render, reference)
    estimate = _match_palette(ref_img, cur_img, strength, k)
    # ghest_compare_reference gives the full statistics of the two images: not here again.
    diagnostics = {key: estimate["diagnostics"][key]
                   for key in ("exposure_ev", "histogram_distance", "palette_distance", "rolloff", "grain")}
    result = {"path": path, **target, "strength": estimate["strength"], "patch": {}, "diagnostics": diagnostics}
    if strength == 0:
        return result
    base = state["edit"]
    if args.get("patch") and not args.get("before"):
        base = call("validate", {**target, "patch": args["patch"]})["edit"]
    if args.get("before"):
        base = args.get("patch", {})
    own = view.get("patch") or {}

    def shoot(patch):
        kwargs = dict(view)
        merged = _deep_merge(own, patch)
        if merged:
            kwargs["patch"] = merged
        try:
            return _as_image(render(**kwargs), "render")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("render failed: %s" % exc) from exc

    # A raw photo has its temperature in kelvin; 0 is the value as shot.
    as_shot = 0.0
    if state["photo"].get("is_raw"):
        field = call("schema", {"photo": target["photo"]}).get("fields", {}).get("temperature", {})
        as_shot = float(field.get("as_shot") or 0.0)
    patch, report = _closed_loop(ref_img, cur_img, strength, base, shoot, as_shot)
    # Grain is not in the patch: a render of this size shows fine texture
    # (leaves, gravel) as grain, and the loop cannot measure the result. The
    # two estimates are in the diagnostics.
    report.pop("steps")
    result["patch"] = patch
    result["match"] = report
    return result


# ---------------------------------------------------------------------------
# Tool schemas

# The render arguments are those of ghest_preview (the server instructions
# say so): no description here, so eight tools do not repeat one text. An
# analysis needs no more than 2048 pixels: at 4096 it takes about 15 seconds.
MAX_SIZE = 2048


def _render_props():
    return {
        "max_size": {"type": "integer", "minimum": 16, "maximum": MAX_SIZE},
        "region": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
        "before": {"type": "boolean"},
        "patch": {"type": "object"},
        "photo": {"type": "string"},
        "revision": {"type": "string"},
    }


def _reference_props(include_render=True):
    props = {}
    if include_render:
        props.update(_render_props())
    else:
        props["max_size"] = {"type": "integer", "minimum": 16, "maximum": MAX_SIZE}
    props["path"] = {"type": "string", "description": "Reference image path."}
    return props


TOOLS = [
    {
        "name": "ghest_analyze",
        "description": (
            "Analyze the current render: mean RGB/Lab/luma, luma percentiles, exposure, "
            "contrast, saturation, chroma, clipping, sharpness, grain estimate, highlight "
            "rolloff and shadow/midtone/highlight colour zones. Read-only."
        ),
        "inputSchema": {"type": "object", "properties": _render_props()},
    },
    {
        "name": "ghest_palette",
        "description": "Extract the dominant colour palette (hex, RGB, Lab, share) of the current render.",
        "inputSchema": {
            "type": "object",
            "properties": dict(_render_props(), k={
                "type": "integer",
                "description": "Number of colours (1..16, default 6).",
                "minimum": 1,
                "maximum": 16,
            }),
        },
    },
    {
        "name": "ghest_histogram",
        "description": "Return normalized R, G, B and luma histogram bins and clipping percentages of the current render.",
        "inputSchema": {
            "type": "object",
            "properties": dict(_render_props(), bins={
                "type": "integer",
                "description": "Histogram bins (4..256, default 64).",
                "minimum": 4,
                "maximum": 256,
            }),
        },
    },
    {
        "name": "ghest_sample",
        "description": (
            "Sample one point (or a square box with radius) of the current render and return "
            "RGB, hex, Lab, luma and HSV. x and y are normalized 0..1."
        ),
        "inputSchema": {
            "type": "object",
            "properties": dict(
                _render_props(),
                x={"type": "number", "description": "Normalized x, 0..1.", "minimum": 0, "maximum": 1},
                y={"type": "number", "description": "Normalized y, 0..1.", "minimum": 0, "maximum": 1},
                radius={"type": "integer", "description": "Box radius in rendered pixels (0..64, default 0).",
                        "minimum": 0, "maximum": 64},
            ),
            "required": ["x", "y"],
        },
    },
    {
        "name": "ghest_waveform",
        "description": (
            "Compute a waveform scope (luma and/or RGB): per-channel level statistics, "
            "column mean luma, a scope image in _images, and optionally the density grids "
            "(include_grid=true)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": dict(
                _render_props(),
                cols={"type": "integer", "description": "Horizontal bins (8..128, default 48).",
                      "minimum": 8, "maximum": 128},
                levels={"type": "integer", "description": "Luma level bins (8..64, default 24).",
                        "minimum": 8, "maximum": 64},
                channels={"type": "string", "enum": ["luma", "rgb", "all"],
                          "description": "Channels to include (default all)."},
                include_grid={"type": "boolean",
                              "description": "Return full density grids in channels (default false)."},
            ),
        },
    },
    {
        "name": "ghest_vectorscope",
        "description": (
            "Compute a Cb/Cr vectorscope: chroma statistics, hue histogram, a scope image in "
            "_images, and optionally the density grid (include_grid=true)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": dict(
                _render_props(),
                grid={"type": "integer", "description": "Grid cells per axis (16..128, default 64).",
                      "minimum": 16, "maximum": 128},
                include_grid={"type": "boolean",
                              "description": "Return the full density grid (default false)."},
            ),
        },
    },
    {
        "name": "ghest_analyze_reference",
        "description": "Analyze a reference image file: image analysis, palette and luma histogram.",
        "inputSchema": {
            "type": "object",
            "properties": dict(_reference_props(False), k={
                "type": "integer",
                "description": "Palette colours (1..16, default 6).",
                "minimum": 1,
                "maximum": 16,
            }),
            "required": ["path"],
        },
    },
    {
        "name": "ghest_compare_reference",
        "description": (
            "Compare the current render with a reference image: tonal mapping, colour, "
            "saturation, rolloff, grain, histogram and palette deltas, plus slider suggestions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": dict(_reference_props(True), k={
                "type": "integer",
                "description": "Palette colours for palette distance (1..16, default 6).",
                "minimum": 1,
                "maximum": 16,
            }),
            "required": ["path"],
        },
    },
    {
        "name": "ghest_match_palette",
        "description": (
            "Bring the current photo to the look of a reference image. Renders each candidate and "
            "measures it; returns the patch for ghest_set_edit (tone sliders, white balance, "
            "saturation, zone wheels, HSL) with the target, the achieved values, the distance "
            "before and after, and the controls that came to their limit. Changes nothing."
        ),
        "inputSchema": {
            "type": "object",
            "properties": dict(
                _reference_props(True),
                strength={"type": "number", "description": "Match strength 0..1 (default 1).",
                          "minimum": 0, "maximum": 1},
                k={"type": "integer", "description": "Palette colours for diagnostics (1..16, default 6).",
                     "minimum": 1, "maximum": 16},
            ),
            "required": ["path"],
        },
    },
]

_TOOL_NAMES = {t["name"] for t in TOOLS}


# ---------------------------------------------------------------------------
# Dispatcher

def handle(name, args, render=None, reference=None):
    """Run one analysis tool.

    name: tool name (one of TOOLS).
    args: dict of tool arguments.
    render: callable render(**kwargs) -> (width, height, rgb_bytes).
    reference: callable reference(path, max_size) -> (width, height, rgb_bytes).
    Returns a JSON-serializable result dict (scopes also carry _images).
    Raises ValueError on invalid input or bad provider output.
    """
    if name == "ghest_histograms":
        name = "ghest_histogram"
    if not isinstance(name, str) or name not in _TOOL_NAMES:
        raise ValueError("unknown tool: %s" % (name,))
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ValueError("args: expected an object")
    render_keys = {"max_size", "region", "before", "patch", "photo", "revision"}
    ref_keys = render_keys | {"path", "reference", "k"}

    if name == "ghest_analyze":
        _check_args(args, render_keys, name)
        img = _render_image(render, args, 512)
        return _analyze_image(*img)

    if name == "ghest_palette":
        _check_args(args, render_keys | {"k"}, name)
        k = _opt_int(args, "k", 6, 1, 16)
        img = _render_image(render, args, 384)
        w, h, data = img
        return {
            "width": w,
            "height": h,
            "k": k,
            "colors": _palette_from_image(w, h, data, k),
        }

    if name == "ghest_histogram":
        _check_args(args, render_keys | {"bins"}, name)
        bins = _opt_int(args, "bins", 64, 4, 256)
        img = _render_image(render, args, 512)
        return _histograms(*img, bins=bins)

    if name == "ghest_sample":
        _check_args(args, render_keys | {"x", "y", "radius"}, name)
        if "x" not in args:
            raise ValueError("x: required")
        if "y" not in args:
            raise ValueError("y: required")
        x = _num_arg(args["x"], "x", 0.0, 1.0)
        y = _num_arg(args["y"], "y", 0.0, 1.0)
        radius = _opt_int(args, "radius", 0, 0, 64)
        img = _render_image(render, args, 1024)
        w, h, data = img
        return _sample_image(w, h, data, x, y, radius)

    if name == "ghest_waveform":
        _check_args(args, render_keys | {"cols", "levels", "channels", "include_grid"}, name)
        cols = _opt_int(args, "cols", 48, 8, 128)
        levels = _opt_int(args, "levels", 24, 8, 64)
        channels = args.get("channels", "all")
        if not isinstance(channels, str) or channels not in ("luma", "rgb", "all"):
            raise ValueError("channels: expected luma, rgb or all")
        include_grid = args.get("include_grid", False)
        if not isinstance(include_grid, bool):
            raise ValueError("include_grid: expected true or false")
        img = _render_image(render, args, 320)
        w, h, data = img
        return _waveform(w, h, data, cols, levels, channels, include_grid)

    if name == "ghest_vectorscope":
        _check_args(args, render_keys | {"grid", "include_grid"}, name)
        grid = _opt_int(args, "grid", 64, 16, 128)
        include_grid = args.get("include_grid", False)
        if not isinstance(include_grid, bool):
            raise ValueError("include_grid: expected true or false")
        img = _render_image(render, args, 320)
        w, h, data = img
        return _vectorscope(w, h, data, grid, include_grid)

    if name == "ghest_analyze_reference":
        _check_args(args, {"max_size", "path", "reference", "k"}, name)
        path = _reference_path(args)
        max_size = _opt_int(args, "max_size", 512, 16, MAX_SIZE)
        k = _opt_int(args, "k", 6, 1, 16)
        w, h, data = _load_reference(reference, path, max_size)
        analysis = _analyze_image(w, h, data)
        palette = _palette_from_image(w, h, data, k)
        lhist = _hist_luma(_luma_bytes(w, h, data)[3])
        bins = 32
        hist = [0] * bins
        for v, c in enumerate(lhist):
            if c:
                hist[v * bins // 256] += c
        n = w * h
        return {
            "path": path,
            "width": w,
            "height": h,
            "analysis": analysis,
            "palette": {"k": k, "colors": palette},
            "luma_histogram": {
                "bins": bins,
                "values": [_r(100.0 * c / n, 2) for c in hist],
            },
        }

    if name == "ghest_compare_reference":
        _check_args(args, ref_keys, name)
        path = _reference_path(args)
        max_size = _opt_int(args, "max_size", 384, 16, MAX_SIZE)
        k = _opt_int(args, "k", 6, 1, 16)
        ref_args = dict(args)
        ref_args.pop("path", None)
        ref_args.pop("reference", None)
        ref_args.pop("k", None)
        ref_img = _load_reference(reference, path, max_size)
        cur_img = _render_image(render, ref_args, 384)
        rw, rh, rdata = ref_img
        cw, ch, cdata = cur_img
        a_ref = _analyze_image(rw, rh, rdata)
        a_cur = _analyze_image(cw, ch, cdata)
        pal_ref = _palette_from_image(rw, rh, rdata, k)
        pal_cur = _palette_from_image(cw, ch, cdata, k)
        lb_ref = _luma_bytes(rw, rh, rdata)[3]
        lb_cur = _luma_bytes(cw, ch, cdata)[3]
        delta, suggestions = _compare_analyses(a_ref, a_cur, pal_ref, pal_cur, lb_ref, lb_cur)
        mapping = _tonal_mapping(a_ref, a_cur, 1.0)
        delta["tonal_mapping"] = mapping
        return {
            "path": path,
            "reference": _summary(a_ref),
            "render": _summary(a_cur),
            "delta": delta,
            "tonal_mapping": mapping,
            "suggestions": suggestions,
        }

    if name == "ghest_match_palette":
        path, strength, k, ref_img, cur_img, _view = _match_inputs(args, render, reference)
        result = _match_palette(ref_img, cur_img, strength, k)
        result["path"] = path
        return result

    raise ValueError("unknown tool: %s" % (name,))
