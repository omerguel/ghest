"""Digitize print film, paper and reversal datasheet plots into the tables of
tools/filmdata/digitized/ (format: tools/filmdata/digitized/README.md).

Requirements: numpy, scipy, pymupdf, matplotlib (no other pip packages).

Methods, chosen per plot:

* vector: the plot is drawn as PDF paths. `vector_paths()` collects the
  stroked pieces in a page rectangle (filter by stroke colour, width, dash),
  samples Bezier segments, and `chain()` joins pieces end to end. Axes come
  from the numeric tick labels (`numeric_labels()`, text positions) snapped
  to tick or grid lines (`straight_lines()`), or from the grid lines alone.
  Exact to the drawing.
* raster: the plot is an embedded bitmap (`embedded_image()`, native
  resolution; 1-bit stencil masks are supported). Axes come from grid or tick
  pixel positions, assigned to values by hand after looking at a render.
  Curves are read by
    - `columns_by_order()`: per column (or per row on the transposed mask),
      runs of dark pixels are given to curves by their known vertical order
      between crossings; columns with the wrong run count are skipped,
    - `track_mask()`: column tracking from a seed (follows the run nearest a
      linear prediction, so crossing curves keep their identity),
    - `refine_waypoints()`: points placed by eye on `zoom_sheet()` images,
      snapped to the line centre along the normal (for crossings at peaks
      and lines that run on grid lines),
    - `hue_mask()` + `trace_columns()` for coloured curves.
  Helpers: `suppress_grid()` removes grid lines where no curve crosses,
  `drop_small()` removes text glyphs, `despike()` drops stray points.

Readings are taken at a regular x grid inside each curve's own range
(`at_grid()`: linear interpolation between dense traced points, no
smoothing, no extrapolation), so one CSV shares an x column. Every reading is
re-plotted over a render of the page (`overlay*()`, PNGs go to --png, keep
them out of the repository: datasheets are copyrighted).

Usage:
    python -I tools/filmdata/digitize_print.py <stock_id|all> [--dl DIR] [--out DIR] [--png DIR]
    python -I tools/filmdata/digitize_print.py probe --pdf F --page N [--clip x0,y0,x1,y1]

--dl holds the downloaded PDFs under the file names used in SOURCES (the
URL of each file is in SOURCES). The stock functions at the end of this file
hold the per-sheet calibration; they are the record of how each table was
made.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys

import numpy as np
import pymupdf

# ---------------------------------------------------------------- vector


def _bezier(p0, p1, p2, p3, n):
    t = np.linspace(0.0, 1.0, n)[:, None]
    a = np.array([p0.x, p0.y])
    b = np.array([p1.x, p1.y])
    c = np.array([p2.x, p2.y])
    d = np.array([p3.x, p3.y])
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t**2 * c + t**3 * d


def vector_paths(page, clip, colour=None, colour_tol=0.12, width=None, width_tol=0.15,
                 bezier_n=16, dashed=None):
    """Stroked path pieces inside clip as a list of (N,2) arrays in page coords.

    colour: RGB 0..1 to keep (None = any). width: stroke width to keep.
    Each drawing item (line or Bezier) becomes one piece; consecutive items
    of one drawing are joined when they touch.
    """
    clip = pymupdf.Rect(clip)
    out = []
    for d in page.get_drawings():
        if d.get("type") not in ("s", "fs") or d.get("color") is None:
            continue
        if not clip.contains(pymupdf.Rect(d["rect"])):
            continue
        if colour is not None and max(abs(a - b) for a, b in zip(d["color"], colour)) > colour_tol:
            continue
        if width is not None and abs((d.get("width") or 0) - width) > width_tol:
            continue
        if dashed is not None and dashed != (str(d.get("dashes") or "[] 0").strip() not in ("[] 0", "[]")):
            continue
        cur = []
        for it in d["items"]:
            if it[0] == "l":
                seg = np.array([[it[1].x, it[1].y], [it[2].x, it[2].y]])
            elif it[0] == "c":
                seg = _bezier(it[1], it[2], it[3], it[4], bezier_n)
            else:
                continue
            if cur and np.hypot(*(cur[-1][-1] - seg[0])) < 0.05:
                cur[-1] = np.vstack([cur[-1], seg[1:]])
            else:
                cur.append(seg)
        out.extend(cur)
    return out


def chain(pieces, tol=0.35, reverse=False):
    """Join pieces whose ends touch (within tol points) into polylines.
    Only tail-to-head joins unless reverse=True (curves that share a start
    point must not be joined into one)."""
    pieces = [np.asarray(p, float) for p in pieces if len(p) >= 2]
    used = [False] * len(pieces)
    lines = []
    for i in range(len(pieces)):
        if used[i]:
            continue
        used[i] = True
        line = pieces[i]
        grown = True
        while grown:
            grown = False
            for j in range(len(pieces)):
                if used[j]:
                    continue
                p = pieces[j]
                if np.hypot(*(line[-1] - p[0])) < tol:
                    line = np.vstack([line, p[1:]])
                elif reverse and np.hypot(*(line[-1] - p[-1])) < tol:
                    line = np.vstack([line, p[::-1][1:]])
                elif np.hypot(*(line[0] - p[-1])) < tol:
                    line = np.vstack([p[:-1], line])
                elif reverse and np.hypot(*(line[0] - p[0])) < tol:
                    line = np.vstack([p[::-1][:-1], line])
                else:
                    continue
                used[j] = True
                grown = True
        lines.append(line)
    return lines


def is_straight(poly, tol=0.2):
    poly = np.asarray(poly)
    return np.ptp(poly[:, 0]) < tol or np.ptp(poly[:, 1]) < tol


def straight_lines(page, clip, orient):
    """Positions of straight horizontal ('h', returns y) or vertical ('v', x)
    stroked lines (ticks, grid lines, frame) inside clip."""
    clip = pymupdf.Rect(clip)
    pos = []
    for d in page.get_drawings():
        if d.get("color") is None or not clip.intersects(pymupdf.Rect(d["rect"]) + (-0.5, -0.5, 0.5, 0.5)):
            continue
        for it in d["items"]:
            if it[0] == "l":
                a, b = it[1], it[2]
                if orient == "h" and abs(a.y - b.y) < 0.05 and clip.y0 <= a.y <= clip.y1 \
                        and min(a.x, b.x) <= clip.x1 and max(a.x, b.x) >= clip.x0:
                    pos.append(a.y)
                if orient == "v" and abs(a.x - b.x) < 0.05 and clip.x0 <= a.x <= clip.x1 \
                        and min(a.y, b.y) <= clip.y1 and max(a.y, b.y) >= clip.y0:
                    pos.append(a.x)
            elif it[0] == "re":
                r = it[1]
                if orient == "h":
                    pos += [r.y0, r.y1] if r.height > 0.3 else [(r.y0 + r.y1) / 2]
                else:
                    pos += [r.x0, r.x1] if r.width > 0.3 else [(r.x0 + r.x1) / 2]
    return sorted(set(round(p, 2) for p in pos))


_NUM = re.compile(r"^[−–-]?\d+([.·]\d+)?$")


def numeric_labels(page, clip):
    """Numeric words in clip: list of (value, x_center, y_center, text)."""
    clip = pymupdf.Rect(clip)
    out = []
    for w in page.get_text("words"):
        r = pymupdf.Rect(w[:4])
        t = w[4].strip()
        if not clip.contains(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)) or not _NUM.match(t):
            continue
        v = float(t.replace("−", "-").replace("–", "-").replace("·", "."))
        out.append((v, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, t))
    return out


class PiecewiseAxis:
    """Map through a sorted list of (pos, value) references, linear between
    neighbours (in log10 when log=True); for hand-drawn axes whose ticks are
    not evenly spaced. Extrapolates with the end segments."""

    def __init__(self, pairs, log=False, name=""):
        pairs = sorted(pairs)
        self.p = np.array([a for a, _ in pairs], float)
        v = np.array([b for _, b in pairs], float)
        self.v = np.log10(v) if log else v
        self.log = log
        self.name = name
        self.pairs = pairs

    def _lin(self, x, xs, ys):
        x = np.asarray(x, float)
        if xs[0] > xs[-1]:
            xs, ys = xs[::-1], ys[::-1]
        y = np.interp(x, xs, ys)
        lo = x < xs[0]
        hi = x > xs[-1]
        y = np.where(lo, ys[0] + (x - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0]), y)
        y = np.where(hi, ys[-1] + (x - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]), y)
        return y

    def __call__(self, pos):
        y = self._lin(pos, self.p, self.v)
        return 10**y if self.log else y

    def inv(self, val):
        y = np.log10(val) if self.log else np.asarray(val, float)
        o = np.argsort(self.v)
        return self._lin(y, self.v[o], self.p[o])

    def report(self):
        return f"{self.name}: piecewise through {len(self.pairs)} refs"


class Axis:
    """Linear (or log10) map from a pixel/page coordinate to a data value."""

    def __init__(self, pairs, log=False, name=""):
        pos = np.array([p for p, _ in pairs], float)
        val = np.array([v for _, v in pairs], float)
        self.log = log
        self.name = name
        y = np.log10(val) if log else val
        self.a, self.b = np.polyfit(pos, y, 1)
        self.resid = y - (self.a * pos + self.b)
        self.pairs = list(zip(pos, val))

    def __call__(self, pos):
        y = self.a * np.asarray(pos, float) + self.b
        return 10**y if self.log else y

    def inv(self, val):
        y = np.log10(val) if self.log else np.asarray(val, float)
        return (y - self.b) / self.a

    def report(self):
        r = np.max(np.abs(self.resid)) if len(self.resid) else 0
        return f"{self.name}: {len(self.pairs)} refs, max resid {r:.4f} {'log10 ' if self.log else ''}units"


def snap(pairs, lines, tol):
    """Move each (pos, value) to the nearest line position within tol."""
    out = []
    lines = np.asarray(lines, float)
    for p, v in pairs:
        if len(lines):
            k = np.argmin(np.abs(lines - p))
            if abs(lines[k] - p) < tol:
                p = lines[k]
        out.append((p, v))
    return out


# ---------------------------------------------------------------- raster


def embedded_image(doc, xref):
    """RGB uint8 array of an embedded image at native resolution."""
    pix = pymupdf.Pixmap(doc, xref)
    if pix.colorspace is None:  # stencil mask: painted where alpha is set
        a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
        g = 255 - a
        return np.repeat(g[:, :, None], 3, axis=2).copy()
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if pix.colorspace is None or pix.colorspace.n != 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    return a[:, :, :3].copy()


def render_clip(page, clip, dpi):
    """Render a page rectangle; returns (RGB array, scale px per point, clip)."""
    clip = pymupdf.Rect(clip)
    pix = page.get_pixmap(dpi=dpi, clip=clip, alpha=False)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
    return a, pix.width / clip.width, clip


def gray(img):
    return img.astype(float).mean(axis=2)


def grid_positions(img, orient, dark=140, min_frac=0.5, lo=0, hi=None):
    """Centres of rows ('h') or columns ('v') whose dark fraction >= min_frac,
    measured over the index range lo..hi of the other axis."""
    g = gray(img) < dark
    if orient == "h":
        frac = g[:, lo:hi].mean(axis=1)
    else:
        frac = g[lo:hi, :].mean(axis=0)
    idx = np.where(frac >= min_frac)[0]
    groups = []
    for i in idx:
        if groups and i - groups[-1][-1] <= 1:
            groups[-1].append(i)
        else:
            groups.append([i])
    return [(float(np.mean(gp)), len(gp)) for gp in groups]


def _runs(col):
    idx = np.where(col)[0]
    if len(idx) == 0:
        return []
    br = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[br + 1]]
    ends = np.r_[idx[br], idx[-1]]
    return list(zip(starts, ends))


def colour_mask(img, rgb, tol):
    d = np.abs(img.astype(int) - np.array(rgb, int)[None, None, :]).max(axis=2)
    return d <= tol


def hue_mask(img, hue_deg, hue_tol=20, min_sat=0.35, min_val=0.25):
    """Mask of pixels with HSV hue near hue_deg (0 red, 120 green, 240 blue)."""
    f = img.astype(float) / 255.0
    mx = f.max(axis=2)
    mn = f.min(axis=2)
    c = mx - mn
    sat = np.where(mx > 0, c / np.maximum(mx, 1e-6), 0)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    h = np.zeros_like(mx)
    m = c > 1e-6
    rr = m & (mx == r)
    gg = m & (mx == g) & ~rr
    bb = m & ~rr & ~gg
    h[rr] = (60 * ((g - b)[rr] / c[rr])) % 360
    h[gg] = 60 * ((b - r)[gg] / c[gg]) + 120
    h[bb] = 60 * ((r - g)[bb] / c[bb]) + 240
    dh = np.abs((h - hue_deg + 180) % 360 - 180)
    return (dh <= hue_tol) & (sat >= min_sat) & (mx >= min_val)


def track_mask(mask, seed, x_stop, max_jump=6, max_gap=40, window=6, step=1, gap_grow=0.5):
    """Follow a curve in a boolean mask column by column from seed (x, y)
    towards x_stop. In each column the run whose centre is nearest the
    linear prediction (fit of the last `window` points) is taken if within
    max_jump pixels; else the column is a gap. Stops after max_gap empty
    columns. Returns arrays (x, y) of found centres."""
    x, y = seed
    runs0 = _runs(mask[:, int(round(x))])
    if runs0:  # start on the centre of the run nearest the seed
        s0, e0 = min(runs0, key=lambda r: abs((r[0] + r[1]) / 2 - y))
        y = (s0 + e0) / 2.0
    xs, ys = [float(x)], [float(y)]
    slope = 0.0
    d = 1 if x_stop > x else -1
    gap = 0
    cx = int(round(x))
    while (cx - x_stop) * d < 0:
        cx += d * step
        if cx < 0 or cx >= mask.shape[1]:
            break
        if len(xs) >= 3:
            k = min(window, len(xs))
            a, b = np.polyfit(xs[-k:], ys[-k:], 1)
            pred = a * cx + b
            slope = abs(a)
        else:
            pred = ys[-1]
        runs = _runs(mask[:, cx])
        best = None
        for s, e in runs:
            c = (s + e) / 2.0
            # a long vertical run containing the prediction: use the prediction clipped to it
            if s - 1 <= pred <= e + 1 and e - s > 4 * max_jump + 2 * slope:
                c = float(np.clip(pred, s, e))
            dist = abs(c - pred)
            if best is None or dist < best[0]:
                best = (dist, c)
        if best is not None and best[0] <= max_jump + 0.5 * slope + gap * gap_grow:
            xs.append(float(cx))
            ys.append(best[1])
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break
    o = np.argsort(xs)
    return np.array(xs)[o], np.array(ys)[o]


def suppress_grid(dark, rows=(), cols=(), half=2, clear=4):
    """Remove grid line pixels from a darkness image (0..1) where the grid
    line is alone: a pixel on a vertical grid column is cleared when the
    pixels `clear` px left and right of the line are light (so a curve that
    crosses the line keeps its pixels). Same for grid rows."""
    out = dark.copy()
    h, w = dark.shape
    for c in cols:
        c0, c1 = int(math.floor(c - half)), int(math.ceil(c + half))
        l, r = max(0, c0 - clear), min(w - 1, c1 + clear)
        lone = (dark[:, l] < 0.35) & (dark[:, r] < 0.35)
        out[lone, max(0, c0):c1 + 1] = 0
    for rr in rows:
        r0, r1 = int(math.floor(rr - half)), int(math.ceil(rr + half))
        t, b = max(0, r0 - clear), min(h - 1, r1 + clear)
        lone = (dark[t, :] < 0.35) & (dark[b, :] < 0.35)
        out[max(0, r0):r1 + 1, lone] = 0
    return out


def darkness(img):
    return 1.0 - gray(img) / 255.0


def refine_waypoints(dark, waypoints, search=4.0, min_dark=0.35, step=0.5, fallback=None, fallback_search=1.5):
    """Snap a hand-placed polyline to the centre of the drawn line.

    waypoints: (x, y) pixel points placed by eye along one curve (dense
    enough to fix its identity at crossings and peaks). The polyline is
    sampled every `step` px; at each sample the darkness profile along the
    normal (+-search px) is read, and the centroid of the dark run nearest
    the sample is taken. Samples with no dark pixel (gaps, masked grid
    lines) give no point. Returns refined x, y arrays."""
    from scipy.ndimage import map_coordinates

    wp = np.asarray(waypoints, float)
    seg = np.diff(wp, axis=0)
    seglen = np.hypot(seg[:, 0], seg[:, 1])
    pts, nrm = [], []
    for p, v, L in zip(wp[:-1], seg, seglen):
        if L == 0:
            continue
        t = v / L
        n = np.array([-t[1], t[0]])
        for s in np.arange(0, L, step):
            pts.append(p + t * s)
            nrm.append(n)
    pts.append(wp[-1])
    nrm.append(nrm[-1])
    pts = np.array(pts)
    nrm = np.array(nrm)
    offs = np.arange(-search, search + 1e-9, 0.25)
    sx = pts[:, 0:1] + nrm[:, 0:1] * offs[None, :]
    sy = pts[:, 1:2] + nrm[:, 1:2] * offs[None, :]
    prof = map_coordinates(dark, [sy.ravel(), sx.ravel()], order=1, mode="constant").reshape(sx.shape)
    if fallback is not None:
        fprof = map_coordinates(fallback, [sy.ravel(), sx.ravel()], order=1, mode="constant").reshape(sx.shape)
        fprof[:, np.abs(offs) > fallback_search] = 0
    out_x, out_y = [], []
    for i in range(len(pts)):
        pr = prof[i]
        on = pr >= min_dark
        if not on.any() and fallback is not None:
            # e.g. the curve runs on a suppressed grid line: read the raw
            # image close to the waypoint path
            pr = fprof[i]
            on = pr >= min_dark
        if not on.any():
            continue
        runs = _runs(on)
        c0 = len(offs) // 2
        s, e = min(runs, key=lambda r: 0 if r[0] <= c0 <= r[1] else min(abs(r[0] - c0), abs(r[1] - c0)))
        wgt = pr[s:e + 1]
        o = float(np.sum(offs[s:e + 1] * wgt) / np.sum(wgt))
        out_x.append(pts[i, 0] + nrm[i, 0] * o)
        out_y.append(pts[i, 1] + nrm[i, 1] * o)
    return np.array(out_x), np.array(out_y)


def zoom_sheet(img, box, path, scale=6, every=10):
    """Save an enlarged crop with a labelled pixel grid (for placing
    waypoints by eye). box = (x0, y0, x1, y1) in image pixels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x0, y0, x1, y1 = box
    crop = img[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    fig = plt.figure(figsize=(w * scale / 100 + 0.6, h * scale / 100 + 0.4), dpi=100)
    ax = fig.add_axes([0.5 / (w * scale / 100 + 0.6), 0.3 / (h * scale / 100 + 0.4), w * scale / 100 / (w * scale / 100 + 0.6), h * scale / 100 / (h * scale / 100 + 0.4)])
    ax.imshow(crop, extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5), interpolation="nearest")
    xt = np.arange((x0 // every + 1) * every, x1, every)
    yt = np.arange((y0 // every + 1) * every, y1, every)
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    ax.tick_params(labelsize=7)
    for v in xt:
        ax.axvline(v, color="c", lw=0.4, alpha=0.6)
    for v in yt:
        ax.axhline(v, color="c", lw=0.4, alpha=0.6)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def columns_by_order(mask, rules, min_run=2, y_lo=0, y_hi=None):
    """Read several curves column by column using their known vertical order.

    rules: list of (x0, x1, order) where order lists, top to bottom, the
    curve names of each run expected in those columns, e.g.
    [["G"], ["B"], ["R"]] or [["R"], ["G", "B"]] (a run shared by curves
    that coincide). A column is used only when its run count equals
    len(order); a single run is given to every curve when order has one
    entry. Returns {name: (x array, y array)} of run centres."""
    out = {}
    for x0, x1, order in rules:
        for c in range(int(x0), int(x1) + 1):
            runs = [(s, e) for s, e in _runs(mask[y_lo:y_hi, c]) if e - s + 1 >= min_run]
            if len(runs) != len(order):
                continue
            for (s, e), names in zip(runs, order):
                for n in names:
                    xs, ys = out.setdefault(n, ([], []))
                    xs.append(float(c))
                    ys.append(y_lo + (s + e) / 2.0)
    return {n: (np.array(v[0]), np.array(v[1])) for n, v in out.items()}


def drop_small(mask, max_px):
    """Remove connected components with at most max_px pixels (text glyphs)."""
    from scipy.ndimage import label

    lab, n = label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())
    small = sizes <= max_px
    small[0] = False
    return mask & ~small[lab]


def despike(x, y, win=15, tol=4.0):
    """Drop points that sit more than tol px from a robust line fitted to
    their neighbours within +-win px in x (stray runs from text, dash dots
    or frame remnants), and isolated points."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    keep = np.ones(len(x), bool)
    for i in range(len(x)):
        nb = (np.abs(x - x[i]) <= win)
        nb[i] = False
        if nb.sum() < 4:
            if nb.sum() == 0:
                keep[i] = False  # isolated point
            continue
        # robust local line: fit, drop the worst half, refit
        a, b = np.polyfit(x[nb], y[nb], 1)
        r = np.abs(y[nb] - (a * x[nb] + b))
        sel = r <= np.median(r) + 1e-9
        if sel.sum() >= 2 and np.ptp(x[nb][sel]) > 0:
            a, b = np.polyfit(x[nb][sel], y[nb][sel], 1)
        if abs(y[i] - (a * x[i] + b)) > tol:
            keep[i] = False
    return x[keep], y[keep]


def track_both(mask, seed, x_lo, x_hi, **kw):
    a = track_mask(mask, seed, x_lo, **kw)
    b = track_mask(mask, seed, x_hi, **kw)
    x = np.r_[a[0], b[0][1:]]
    y = np.r_[a[1], b[1][1:]]
    o = np.argsort(x)
    return x[o], y[o]


def trace_columns(mask, x_lo, x_hi, pick="centre"):
    """Per column centre (or 'top' / 'bottom') of all mask pixels; for
    curves that are the only ones of their colour."""
    xs, ys = [], []
    for cx in range(int(x_lo), int(x_hi) + 1):
        idx = np.where(mask[:, cx])[0]
        if len(idx) == 0:
            continue
        if pick == "top":
            runs = _runs(mask[:, cx])
            ys.append((runs[0][0] + runs[0][1]) / 2)
        elif pick == "bottom":
            runs = _runs(mask[:, cx])
            ys.append((runs[-1][0] + runs[-1][1]) / 2)
        else:
            ys.append(idx.mean())
        xs.append(float(cx))
    return np.array(xs), np.array(ys)


# ---------------------------------------------------------------- output


def at_grid(x, y, grid, max_gap=None):
    """Read curve (x, y) at grid values inside its x range (linear between
    traced points). Points closer than max_gap in x on both sides only."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    keep = np.r_[True, np.diff(x) > 1e-9]
    x, y = x[keep], y[keep]
    g = np.asarray(grid, float)
    out = np.full(len(g), np.nan)
    inside = (g >= x[0] - 1e-9) & (g <= x[-1] + 1e-9)
    out[inside] = np.interp(g[inside], x, y)
    if max_gap is not None:
        i = np.searchsorted(x, g[inside])
        i = np.clip(i, 1, len(x) - 1)
        span = x[i] - x[i - 1]
        bad = span > max_gap
        tmp = out[inside]
        tmp[bad] = np.nan
        out[inside] = tmp
    return out


def fmt(v, sig=4):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if v == 0:
        return "0"
    d = sig - int(math.floor(math.log10(abs(v)))) - 1
    d = max(0, min(d, 6))
    s = f"{v:.{d}f}"
    return s


def write_csv(path, header, x, cols, xsig=4, sig=4, drop_empty=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for i, xv in enumerate(x):
            vals = [c[i] for c in cols]
            if drop_empty and all(isinstance(v, float) and math.isnan(v) for v in vals):
                continue
            w.writerow([fmt(float(xv), xsig)] + [fmt(float(v), sig) for v in vals])


def write_meta(path, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")


def grid(lo, hi, step):
    n = int(round((hi - lo) / step))
    return np.round(lo + step * np.arange(n + 1), 6)


# ---------------------------------------------------------------- overlays


def overlay(img, curves, path, title="", extent=None):
    """Plot traced curves (list of (label, px_x, px_y, colour)) over img."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = img.shape[:2]
    k = max(1.0, 1000.0 / w)  # enlarge small images so the dots can be judged
    fig = plt.figure(figsize=(w * k / 100, h * k / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, interpolation="nearest")
    for lab, xs, ys, col in curves:
        ax.plot(xs, ys, ".", ms=2.0, color=col, alpha=0.8)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    if title:
        ax.text(5, 15, title, color="m", fontsize=8)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def overlay_vector(page, clip, curves, path, dpi=300):
    """curves: list of (label, page_x array, page_y array, colour)."""
    img, s, c = render_clip(page, clip, dpi)
    cv = [(lab, (np.asarray(x) - c.x0) * s, (np.asarray(y) - c.y0) * s, col) for lab, x, y, col in curves]
    overlay(img, cv, path)


# ---------------------------------------------------------------- probe


def probe(pdf, pageno, clip=None):
    doc = pymupdf.open(pdf)
    page = doc[pageno - 1]
    clip = pymupdf.Rect(clip) if clip else page.rect
    print("labels:")
    for v, x, y, t in numeric_labels(page, clip):
        print(f"  {t:>8} x={x:7.2f} y={y:7.2f}")
    print("stroke groups (colour, width): count, bbox")
    groups = {}
    for d in page.get_drawings():
        if d.get("color") is None or not clip.intersects(d["rect"]):
            continue
        k = (tuple(round(c, 2) for c in d["color"]), round(d.get("width") or 0, 2))
        g = groups.setdefault(k, [0, pymupdf.Rect(d["rect"])])
        g[0] += 1
        g[1] |= d["rect"]
    for k, (n, r) in sorted(groups.items(), key=lambda kv: -kv[1][0]):
        print(f"  {k}: {n} {tuple(round(v, 1) for v in r)}")
    for im in page.get_images(full=True):
        print("image", im[0], im[2], im[3], page.get_image_rects(im[0]))


# ---------------------------------------------------------------- helpers for stock functions


def label_axis(page, label_clip, orient, line_clip=None, snap_tol=2.5, log=False, name="", drop=()):
    """Axis from numeric labels in label_clip. orient 'x' uses label x
    centres, 'y' label y centres. With line_clip, each label is snapped to the
    nearest straight tick/grid line of the matching direction."""
    labs = [l for l in numeric_labels(page, label_clip) if l[3] not in drop]
    pairs = [((x if orient == "x" else y), v) for v, x, y, _ in labs]
    if line_clip is not None:
        lines = straight_lines(page, line_clip, "v" if orient == "x" else "h")
        pairs = snap(pairs, lines, snap_tol)
    return Axis(pairs, log=log, name=name)


def curves_in(page, clip, min_span=10.0, reverse=False, tol=0.35, **kw):
    """Chained, non-straight polylines in clip with x span >= min_span pt."""
    lines = chain(vector_paths(page, clip, **kw), tol=tol, reverse=reverse)
    return [l for l in lines if np.ptp(l[:, 0]) >= min_span and not is_straight(l)]


def to_data(poly, ax, ay):
    poly = np.asarray(poly)
    return ax(poly[:, 0]), ay(poly[:, 1])


class Ctx:
    def __init__(self, dl, out, png):
        self.dl, self.out, self.png = dl, out, png
        self.log = []

    def pdf(self, name):
        return pymupdf.open(os.path.join(self.dl, name))

    def path(self, stock, fname):
        return os.path.join(self.out, stock, fname)

    def png_path(self, name):
        os.makedirs(self.png, exist_ok=True)
        return os.path.join(self.png, name)

    def note(self, s):
        print(s)
        self.log.append(s)


COL = {"B": "#0050ff", "G": "#00b000", "R": "#ff2020", "Y": "#d0a000", "M": "#e000e0", "C": "#00c0c0",
       "S": "#ff6000", "midscale": "#ff8000", "dmin": "#804000"}


# ---------------------------------------------------------------- stocks
# One function per stock: stock_<stock_id>(ctx). Each writes its tables,
# meta.json and overlays, and records the calibration it used.

SOURCES = {
    "e4070.pdf": "https://business.kodakmoments.com/sites/default/files/files/products/e4070.pdf",
    "e7020.pdf": "https://business.kodakmoments.com/sites/default/files/wysiwyg/pro/paper/E7020.pdf",
    "visprem.pdf": "https://www.cinematography.net/Files/VISPREM.PDF",
    "k2383.pdf": "https://www.kodak.com/content/products-brochures/motion-picture/KODAK-VISION-Color-Print-Film-2383-3383-technical-information.pdf",
    "h61b.pdf": "https://www.kodak.com/content/products-brochures/Film/LAD-for-KODAK-VISION-Color-Print-Film-H-61b.pdf",
    "h1_2393.pdf": "https://raw.githubusercontent.com/JanLohse/spectral_film_lut/4639d121253324a91b64daac5ccda5b4f825d945/datasheets/Kodak_2393.pdf",
    "fuji_mp_manual.pdf": "https://www.theodoropoulos.info/attachments/076_fujifilm_motion_picture_film_manual.pdf",
}


def _read_family(ctx, sid, page, ax, ay, polys, names, g, fname, header, ov_clip, ov_name, max_gap=None):
    """Read named polylines (page coords) at grid g, write CSV and overlay."""
    cols = {}
    for n, l in zip(names, polys):
        x, y = to_data(l, ax, ay)
        cols[n] = at_grid(x, y, g, max_gap=max_gap)
    write_csv(ctx.path(sid, fname), header, g, [cols[h] for h in header[1:]])
    ovg = [(n, ax.inv(g), ay.inv(cols[n]), COL.get(n, "#ff00ff")) for n in names]
    overlay_vector(page, ov_clip, ovg, ctx.png_path(f"{sid}_{ov_name}.png"))
    return cols


def _neg_labels(page, clip, neg_below_y=None, neg_left_x=None, orient="y"):
    """Pairs from labels whose minus sign is drawn as a separate bar: labels
    below neg_below_y (y axis) are negated."""
    pairs = []
    for v, x, y, t in numeric_labels(page, clip):
        if orient == "y":
            pairs.append((y, -abs(v) if (neg_below_y is not None and y > neg_below_y) else v))
        else:
            pairs.append((x, -abs(v) if (neg_left_x is not None and x < neg_left_x) else v))
    return pairs


def _trace_raster_family(img, mask, seeds, x_lo, x_hi, ax, ay, g, names, png, max_gap_data=None, log_x=False, log_y=False, **kw):
    """Track each seed in mask, read at grid g (data units), overlay on img."""
    cols, ov = {}, []
    for i, (n, sd) in enumerate(zip(names, seeds)):
        lo = x_lo[i] if isinstance(x_lo, (list, tuple)) else x_lo
        hi = x_hi[i] if isinstance(x_hi, (list, tuple)) else x_hi
        # a seed may be a list of (seed, lo, hi) pieces traced separately and merged
        parts = sd if isinstance(sd, list) else [(sd, lo, hi)]
        xs, ys = np.array([]), np.array([])
        for psd, plo, phi in parts:
            a, b = track_both(mask, psd, plo, phi, **kw)
            keep = ~np.isin(a, xs)
            xs, ys = np.r_[xs, a[keep]], np.r_[ys, b[keep]]
        xd, yd = ax(xs), ay(ys)
        if log_x:
            xd = np.log10(xd)
        if log_y:
            yd = np.log10(yd)
        gg = np.log10(g) if log_x else g
        v = at_grid(xd, yd, gg, max_gap=max_gap_data)
        cols[n] = 10**v if log_y else v
        ov.append((n, ax.inv(g), ay.inv(cols[n]), COL.get(n, "#ff00ff")))
    overlay(img, ov, png)
    return cols


H61_COL = {"B": (1.0, 0.95, 0.0), "G": (0.93, 0.0, 0.55), "R": (0.0, 0.68, 0.94)}  # yellow, magenta, cyan curves


def _h61b_end(ctx, sid, which):
    """E.N.D. curves from Kodak H-61B (LAD for VISION print film), page 1.
    which = '2383' (left plot) or '2393' (right plot). Yellow / magenta /
    cyan dye curves are written as B / G / R layers. Returns the LAD dots
    (log_h, END) per layer."""
    doc = ctx.pdf("h61b.pdf")
    p = doc[0]
    if which == "2383":
        frame, xl, yl = (244, 535, 380, 674), (240, 676, 385, 686), (230, 530, 243, 678)
        ovc = (225, 520, 400, 700)
    else:
        frame, xl, yl = (425, 455, 560, 595), (420, 596, 562, 606), (412, 450, 424, 598)
        ovc = (405, 445, 580, 615)
    ax = label_axis(p, xl, "x", line_clip=(frame[0], frame[3] - 6, frame[2], frame[3] + 1), name="logH")
    ay = label_axis(p, yl, "y", line_clip=(frame[0] - 1, frame[1], frame[0] + 6, frame[3]), name="END")
    ctx.note(ax.report()); ctx.note(ay.report())
    polys, names, lad = [], [], {}
    for n, c in H61_COL.items():
        cs = curves_in(p, frame, colour=c, colour_tol=0.03, width=2.1, width_tol=0.1)
        assert len(cs) == 1, (n, len(cs))
        polys.append(cs[0]); names.append(n)
        dots = [d for d in p.get_drawings() if d.get("color") and max(abs(a - b) for a, b in zip(d["color"], c)) < 0.03
                and abs((d.get("width") or 0) - 0.7) < 0.05 and pymupdf.Rect(frame).contains(d["rect"])]
        if dots:
            r = dots[0]["rect"]
            lad[n] = (round(float(ax((r.x0 + r.x1) / 2)), 3), round(float(ay((r.y0 + r.y1) / 2)), 3))
    g = grid(-0.2, 3.0, 0.02)
    _read_family(ctx, sid, p, ax, ay, polys, names, g, "curves_end.csv", ["log_h", "B", "G", "R"], ovc, "end")
    return lad


VP_COL = {"B": (0.59, 0.25, 0.59), "G": (0.61, 0.80, 0.35), "R": (0.95, 0.39, 0.20)}


def stock_kodak_2393(ctx):
    sid = "kodak_2393"
    doc = ctx.pdf("visprem.pdf")
    p = doc[2]
    # sensitometric curves: x labels -1.0 (minus not in text), 0.0 .. 3.0; y 0.0 .. 6.0
    cclip = (243.0, 252.0, 364.0, 373.0)
    pairs = _neg_labels(p, (240, 372, 366, 382), neg_left_x=250, orient="x")
    ax = Axis(snap(pairs, straight_lines(p, (243, 360, 364, 373), "v"), 2.0), name="logH")
    ay = label_axis(p, (232, 250, 244, 375), "y", line_clip=(243, 250, 364, 375), name="D")
    ctx.note(ax.report()); ctx.note(ay.report())
    polys, names = [], []
    for n, c in VP_COL.items():
        cs = curves_in(p, cclip, colour=c, colour_tol=0.03, width=1.2)
        assert len(cs) == 1, (n, len(cs))
        polys.append(cs[0]); names.append(n)
    _read_family(ctx, sid, p, ax, ay, polys, names, grid(-1.0, 3.0, 0.02), "curves.csv", ["log_h", "B", "G", "R"], (225, 245, 375, 395), "curves")
    # spectral sensitivity: y labels 1.0, 0.0, then 1.0 2.0 3.0 below zero are negative
    sclip = (243.0, 430.0, 364.0, 528.0)
    ax = label_axis(p, (240, 528, 366, 537), "x", line_clip=sclip, name="nm")
    ay = Axis(snap(_neg_labels(p, (232, 432, 244, 532), neg_below_y=470), straight_lines(p, sclip, "h"), 2.0), name="logS")
    ctx.note(ax.report()); ctx.note(ay.report())
    polys, names = [], []
    for n, c in VP_COL.items():
        pieces = vector_paths(p, sclip, colour=c, colour_tol=0.03, width=1.0)
        allpts = np.vstack(pieces)
        polys.append(allpts); names.append(n)
        ctx.note(f"2393 sens {n}: {len(pieces)} pieces, x {ax(allpts[:, 0].min()):.0f}-{ax(allpts[:, 0].max()):.0f} nm")
    _read_family(ctx, sid, p, ax, ay, polys, names, grid(250, 750, 2), "sensitivity.csv", ["nm", "B", "G", "R"], (225, 425, 375, 545), "sens", max_gap=4.0)
    # MTF: log-log; x labels 1..600, y labels 1..200
    mclip = (243.0, 68.0, 364.0, 161.0)
    ax = label_axis(p, (240, 161, 366, 170), "x", line_clip=mclip, log=True, name="cpmm")
    ay = label_axis(p, (232, 66, 244, 162), "y", line_clip=mclip, log=True, name="resp")
    ctx.note(ax.report()); ctx.note(ay.report())
    polys, names = [], []
    for n, c in VP_COL.items():
        cs = curves_in(p, mclip, colour=c, colour_tol=0.03, width=1.0)
        assert len(cs) == 1, (n, len(cs))
        polys.append(cs[0]); names.append(n)
    fg = np.round(10 ** np.arange(0.0, np.log10(600) + 1e-9, 0.05), 3)
    cols = {}
    for n, l in zip(names, polys):
        x, y = to_data(l, ax, ay)
        cols[n] = 10 ** at_grid(np.log10(x), np.log10(y), np.log10(fg))
    write_csv(ctx.path(sid, "mtf.csv"), ["cpmm", "B", "G", "R"], fg, [cols["B"], cols["G"], cols["R"]])
    overlay_vector(p, (225, 60, 375, 172), [(n, ax.inv(fg), ay.inv(cols[n]), COL[n]) for n in names], ctx.png_path(f"{sid}_mtf.png"))
    # RMS granularity: left axis density (curves), right axis sigma D (log) for dashed curves
    rclip = (243.0, 620.0, 364.0, 733.0)
    ax = label_axis(p, (240, 734, 366, 742), "x", line_clip=(243, 725, 364, 733), name="logH")
    ay = label_axis(p, (230, 618, 243, 736), "y", line_clip=(243, 618, 250, 736), name="D")
    # right sigma-D axis: tick lines at x 354.5-355.9; the ticks are not evenly
    # log spaced (hand drawn), so map piecewise through the decade ticks
    # .001 / .010 / .100 (their labels are unambiguous)
    sig_pairs = []
    ticks = straight_lines(p, (354, 670, 356.5, 736), "h")
    for w in p.get_text("words"):
        if 355 < w[0] < 362 and 670 < w[1] < 740 and w[4] in (".001", ".010", ".100"):
            yc = (w[1] + w[3]) / 2
            t = min(ticks, key=lambda v: abs(v - yc))
            sig_pairs.append((t, float(w[4])))
    asig = PiecewiseAxis(sig_pairs, log=True, name="sigmaD (right axis)")
    ctx.note(f"sigma ticks {ticks}; decade refs {sig_pairs}")
    ctx.note(ax.report()); ctx.note(ay.report()); ctx.note(asig.report())
    g = grid(0.0, 3.0, 0.02)
    cols_d, cols_s, ov = {}, {}, []
    for n, c in VP_COL.items():
        solid = curves_in(p, rclip, colour=c, colour_tol=0.03, width=1.2, dashed=False)
        dash = curves_in(p, rclip, colour=c, colour_tol=0.03, width=1.2, dashed=True)
        assert len(solid) == 1 and len(dash) == 1, (n, len(solid), len(dash))
        x, y = to_data(solid[0], ax, ay)
        cols_d[n] = at_grid(x, y, g)
        xs = ax(dash[0][:, 0])
        ys = np.log10(asig(dash[0][:, 1]))
        cols_s[n] = 1000 * 10 ** at_grid(xs, ys, g)
        ov.append((n, ax.inv(g), ay.inv(cols_d[n]), COL[n]))
        ov.append((n, ax.inv(g), asig.inv(cols_s[n] / 1000), COL[n]))
    write_csv(ctx.path(sid, "rms.csv"), ["x", "B", "G", "R"], g, [cols_s["B"], cols_s["G"], cols_s["R"]])
    write_csv(ctx.path(sid, "rms_curves.csv"), ["log_h", "B", "G", "R"], g, [cols_d["B"], cols_d["G"], cols_d["R"]])
    overlay_vector(p, (225, 605, 375, 745), ov, ctx.png_path(f"{sid}_rms.png"))
    lad = _h61b_end(ctx, sid, "2393")
    write_meta(ctx.path(sid, "meta.json"), {
        "stock_id": sid,
        "name": "Kodak VISION Premier Color Print Film 2393",
        "maker": "Kodak",
        "documents": [{"title": "KODAK VISION Premier Color Print Film / 2393 (technical brochure, 1998, no publication number printed; PDF created 1998-09-08)",
                       "url": SOURCES["visprem.pdf"], "revision": "1998", "pages": [2, 3]},
                      {"title": "H-61B LAD for KODAK VISION Color Print Film", "url": SOURCES["h61b.pdf"], "revision": "PDF dated 2001-12, artwork (c) 1992", "pages": [1]},
                      {"title": "H-1-2393t KODAK VISION Premier Color Print Film / 2393 (technical data, September 1998)", "url": SOURCES["h1_2393.pdf"], "revision": "1998-09", "pages": [2, 5]}],
        "method": "vector paths from the PDF (coloured curves: purple = B / yellow-forming, green = G, orange = R); axes from tick label positions snapped to grid/tick lines",
        "log_h_axis": "log lux-seconds (printed 'LOG EXPOSURE (lux-seconds)')",
        "log_h_ref": None,
        "densitometry": "not printed on the plots (ECP print film data are normally Status A)",
        "facts": {
            "process": "ECP-2B",
            "lad_status_a": {"R": 1.09, "G": 1.06, "B": 1.03},
            "base": "ESTAR (polyester), no rem-jet; ESTAR prints are 20 um thinner than triacetate prints",
            "base_thickness_um": 120,
            "antihalation": "solid-particle antihalation layer, removed in processing (H-1-2393t p3)",
            "reciprocity": [],
            "printer_point_log_h": 0.025,
            "printer_point_density_at_lad": 0.07,
            "other": "LAD point positions on the H-61B E.N.D. curves (log_h, END): " + json.dumps(lad) + ". Printing exposure times 1/10 s to 1/3000 s; no filter correction needed for fades and dissolves. Printing at the same timing lights as EXR 2386 gives optimum prints. Soundtrack: dye plus silver IR density 1.1-1.8 (800 nm); 2393 print density is about 0.1 higher than 2383 from the same soundtrack negative. Sensitivity reference density not printed.",
        },
        "rms_x": "log_h (log lux-s); rms.csv = RMS granularity x1000 read from the dashed curves on the right sigma-D axis; rms_curves.csv = the solid density curves on the same plot (left axis) to map log_h to density; aperture not printed",
        "notes": "No current H-1-2393 found (URLs tried: kodak.com motion picture print film pages list only 2383/3383; a 'Kodak 2393 User Manual' on manualsdir.com/manuals/161262/kodak-2393 was not opened; by the search snippet it is the same 1998 brochure; Kodak's Module 9A refers to an H-1-2393 that we could not find online). Used the 1998 sheet mirrored at cinematography.net. Later found the technical sheet H-1-2393t (Sept 1998, 6 pages, vector; copy in github.com/JanLohse/spectral_film_lut datasheets/Kodak_2393.pdf): its p5 sensitometric curves (black lines) trace to the same values as curves.csv within 0.001 D (checked 2026-10-23), so the brochure data are kept; p2 prints the base: 120 um (0.0047 in) ESTAR. No spectral dye density plot in this sheet. Page 3: MTF (log-log, %), sensitometric curves (x -1.0..3.0, y 0..6.0), spectral sensitivity (log, -3..1, 250-750 nm; curves drawn to the bottom of the plot at -3.0 are cut off there), diffuse rms granularity curves. The -1.0 / -2.0 / -3.0 labels print without minus signs in the text layer; signs are from the plot layout. The green sensitivity curve has two separate pieces in the PDF (a short one near 360-380 nm and the main one); they are kept separate (gap in the CSV between them). Sigma-D right axis: its tick marks are not evenly log spaced (hand drawn), so it is mapped piecewise through the decade ticks .001/.010/.100 (the other ticks are off by up to 0.07 decade). curves_end.csv: H-61B 'Typical Characteristic Curves' for 2393/3393 in Equivalent Neutral Density vs log lux-s; footnote: 'Yellow and cyan curves have been adjusted for clarity. The yellow curve was shifted -.05; the cyan curve was shifted +.05' (axis of the shift not stated); values as drawn. LAD aims 1.09/1.06/1.03 Status A are printed in both the 1998 sheet and H-61B.",
    })


def stock_kodak_2383(ctx):
    sid = "kodak_2383"
    doc = ctx.pdf("k2383.pdf")
    # --- sensitometric curves: page 4 image xref 15 (490 x 496 px). No grid;
    # ticks every 64 px found by pixel inspection: x -3..3 at columns
    # 69.5..453.5, y 0..6 at rows 438.5..54.
    img = embedded_image(doc, 15)
    ax = Axis([(69.5 + 64 * i, -3.0 + i) for i in range(7)], name="logH")
    ay = Axis([(438.5, 0), (374.5, 1), (310.5, 2), (246.5, 3), (182, 4), (118.5, 5), (54, 6)], name="D")
    ctx.note(ax.report()); ctx.note(ay.report())
    mask = gray(img) < 170
    mask[436:, :] = False  # x axis line and ticks
    mask[:, :81] = False  # y axis line and ticks
    mask[:160, :] = False  # legend text block above the curves
    for (x0, y0, x1, y1) in [(325, 205, 336, 224), (325, 293, 336, 312), (325, 371, 336, 390)]:  # B G R letters
        mask[y0:y1, x0:x1] = False
    seeds = [(301, 310), (322, 310), (341, 310)]
    # the B toe runs on to -1.0; the G and R toes start at column 216 (-0.72).
    # At the top B and G run into the shared 4.1 plateau (B at column 385,
    # G at about 395); only R is drawn on to 2.6, so B and G stop there.
    cols = _trace_raster_family(img, mask, seeds, [81, 216, 216], [385, 395, 452], ax, ay, grid(-1.2, 2.7, 0.02), ["B", "G", "R"],
                                ctx.png_path(f"{sid}_curves.png"), max_gap_data=0.1, max_jump=5, max_gap=8, gap_grow=0.1)
    write_csv(ctx.path(sid, "curves.csv"), ["log_h", "B", "G", "R"], grid(-1.2, 2.7, 0.02), [cols["B"], cols["G"], cols["R"]])

    # --- spectral dye density: page 5 image xref 24 (577 x 593 px). Frame
    # ticks: x 250..750 nm at columns 97..549.5 (every 50 nm), y 0.0..1.4 at
    # rows 529.5..76.5 (every 0.2).
    img = embedded_image(doc, 24)
    ax = Axis([(97.0, 250), (142, 300), (187, 350), (232.5, 400), (277.5, 450), (323, 500), (368.5, 550),
               (413.5, 600), (459, 650), (504, 700), (549.5, 750)], name="nm")
    ay = Axis([(529.5, 0.0), (465, 0.2), (400.5, 0.4), (335.5, 0.6), (271, 0.8), (206.5, 1.0), (142, 1.2), (76.5, 1.4)], name="D")
    ctx.note(ax.report()); ctx.note(ay.report())
    mask = gray(img) < 170
    mask[527:, :] = False
    mask[:, :185] = False
    mask[:, 548:] = False
    for c in (232, 277, 323, 368, 413, 459, 504):  # x ticks inside the axis
        mask[516:527, c - 3:c + 4] = False
    for (x0, y0, x1, y1) in [(105, 78, 510, 128), (105, 128, 255, 146), (310, 146, 410, 163), (446, 205, 486, 225),
                             (248, 343, 300, 362), (331, 376, 390, 395)]:  # note text and curve names
        mask[y0:y1, x0:x1] = False
    # magenta: the main lobe, and its short-wave part (bump 0.3 at 390 nm,
    # minimum at about 447 nm where it touches the cyan curve) traced apart;
    # the yellow curve crosses this part at column 225, so it is two pieces
    seeds = [(275, 268), [((364, 245), 280, 548), ((210, 442), 185, 224), ((243, 451), 227, 279)], (464, 177), (323, 248)]
    g = grid(350, 750, 2)
    cols = _trace_raster_family(img, mask, seeds, 185, 548, ax, ay, g, ["Y", "M", "C", "midscale"],
                                ctx.png_path(f"{sid}_dye.png"), max_gap_data=6, max_jump=4, max_gap=12, gap_grow=0.2)
    write_csv(ctx.path(sid, "dye.csv"), ["nm", "Y", "M", "C", "midscale"], g, [cols["Y"], cols["M"], cols["C"], cols["midscale"]])

    # --- spectral sensitivity: page 5 image xref 23 (428 x 397 px). Grid:
    # x 250..750 nm at columns 58.5..392.5 (every 50 nm), y +1..-3 at rows
    # 39.5, 103, 166.5, 229.5, 292.5.
    img = embedded_image(doc, 23)
    gx = [58.5, 91.5, 125.5, 158.5, 192, 225.5, 258.5, 292.5, 325.5, 359.5, 392.5]
    gy = [39.5, 103, 166.5, 229.5, 292.5]
    ax = Axis([(c, 250 + 50 * i) for i, c in enumerate(gx)], name="nm")
    ay = Axis([(r, 1.0 - i) for i, r in enumerate(gy)], name="logS")
    ctx.note(ax.report()); ctx.note(ay.report())
    raw_dark = darkness(img)
    dark = suppress_grid(raw_dark, rows=gy, cols=gx)
    g = grid(250, 750, 2)
    # waypoints placed by eye on 4x zoom sheets (zoom_sheet), snapped to the
    # line centre by refine_waypoints. Peaks of G (550 nm) and the B minimum
    # (400 nm) sit on grid lines.
    wps = {
        "B": [(132, 101), (140, 105), (148, 112), (154, 120), (158, 126), (163, 123), (170, 113), (176, 102),
              (182, 96), (188, 88), (193, 79), (198, 69), (203, 63), (206, 64), (209, 74), (212, 92), (215, 115),
              (218, 140), (221, 170), (224, 200), (227, 230), (229, 255), (231, 280), (232, 291)],
        "G": [(193, 211), (196, 207), (202, 201), (208, 194), (214, 186), (220, 175), (225, 168), (230, 163),
              (240, 161), (246, 159), (250, 153), (254, 140), (256, 128), (258, 114), (260, 118), (263, 135),
              (267, 155), (271, 175), (275, 195), (279, 215), (281, 230), (283, 247), (284, 265), (285, 280), (286, 291)],
        "R": [(282, 291), (283, 278), (285, 262), (289, 254), (293, 252), (300, 245), (310, 228), (320, 215),
              (326, 214), (330, 210), (335, 200), (340, 188), (345, 178), (350, 172), (355, 171), (360, 175),
              (365, 190), (370, 205), (373, 220), (376, 250), (378, 275), (380, 291)],
    }
    cols, ov = {}, []
    for n, wp in wps.items():
        x, y = refine_waypoints(dark, wp, search=3.0, fallback=raw_dark)
        cols[n] = at_grid(ax(x), ay(y), g, max_gap=4)
        ov.append((n, ax.inv(g), ay.inv(cols[n]), COL[n]))
    # two short UV pieces (370-400 nm) that start together at -0.75 and end
    # at -3.0 near 389 and 399 nm; the sheet does not say which layer they
    # belong to. Kept apart in sensitivity_uv_pieces.csv.
    uv = {"piece_a": [(138, 150), (142, 153), (145, 159), (147, 168), (148, 185), (149, 210), (150, 240), (151, 270), (152, 291)],
          "piece_b": [(138, 150), (142, 153), (146, 161), (150, 166), (153, 171), (155, 182), (156, 200), (157, 230), (158, 260), (158, 291)]}
    for n, wp in uv.items():
        x, y = refine_waypoints(dark, wp, search=2.0)
        cols[n] = at_grid(ax(x), ay(y), g, max_gap=4)
        ov.append((n, ax.inv(g), ay.inv(cols[n]), "#ff00ff" if n == "piece_a" else "#00a0a0"))
    overlay(img, ov, ctx.png_path(f"{sid}_sens.png"))
    write_csv(ctx.path(sid, "sensitivity.csv"), ["nm", "B", "G", "R"], g, [cols["B"], cols["G"], cols["R"]])
    write_csv(ctx.path(sid, "sensitivity_uv_pieces.csv"), ["nm", "piece_a", "piece_b"], g, [cols["piece_a"], cols["piece_b"]])

    # --- MTF: page 4 image xref 17 (525 x 488 px), log-log grid
    img = embedded_image(doc, 17)
    ax = Axis([(78.5, 1), (123.5, 2), (150.5, 3), (169.5, 4), (183.5, 5), (229.5, 10), (274.5, 20), (335.5, 50),
               (380.5, 100), (426, 200), (498.5, 600)], log=True, name="cpmm")
    ay = Axis([(398.5, 1), (357.5, 2), (333, 3), (302.5, 5), (282.5, 7), (260.5, 10), (219.5, 20), (194.5, 30),
               (164.5, 50), (144.5, 70), (122.5, 100), (81.5, 200)], log=True, name="resp")
    ctx.note(ax.report()); ctx.note(ay.report())
    raw_dark = darkness(img)
    dark = suppress_grid(raw_dark, rows=[81.5, 122.5, 144.5, 164.5, 194.5, 219.5], cols=[123.5, 150.5, 169.5, 183.5, 229.5, 274.5, 335.5, 380.5])
    wps = {
        "G": [(140, 117), (150, 119), (160, 121), (170, 123), (180, 124.5), (190, 126.5), (200, 128), (210, 130), (220, 131.5),
              (230, 132.5), (240, 133.5), (250, 134.5), (260, 135), (270, 135.5), (280, 136), (290, 136), (300, 135.5),
              (310, 135.5), (320, 136), (330, 136), (340, 136), (348, 137), (356, 139.5)],
        "R": [(140, 118), (150, 120.5), (160, 123), (170, 125), (180, 127), (190, 129), (200, 130.5), (210, 131.5), (220, 132.5),
              (230, 133), (240, 134.5), (250, 136.5), (260, 138), (270, 139.5), (280, 140.5), (292, 140.5), (300, 142.5),
              (310, 144), (316, 145), (324, 147.5), (332, 149), (340, 151), (348, 153), (356, 155), (364, 158)],
        "B": [(140, 119), (150, 121.5), (160, 124), (170, 126.5), (180, 128.5), (190, 130), (200, 131.5), (210, 132), (220, 133),
              (230, 134), (240, 136), (252, 138), (260, 142.5), (268, 146), (276, 150), (284, 153), (292, 157), (300, 161),
              (308, 165), (316, 169), (324, 174), (332, 178), (340, 182), (348, 186), (356, 189.5), (362, 192)],
    }
    fg = np.round(10 ** np.arange(0.4, 1.9 + 1e-9, 0.025), 3)
    cols, ov = {}, []
    for n, wp in wps.items():
        x, y = refine_waypoints(dark, wp, search=1.5, fallback=raw_dark)
        v = at_grid(np.log10(ax(x)), np.log10(ay(y)), np.log10(fg), max_gap=0.03)
        cols[n] = 10**v
        ov.append((n, ax.inv(fg), ay.inv(cols[n]), COL[n]))
    overlay(img, ov, ctx.png_path(f"{sid}_mtf.png"))
    write_csv(ctx.path(sid, "mtf.csv"), ["cpmm", "B", "G", "R"], fg, [cols["B"], cols["G"], cols["R"]])

    # --- RMS granularity: page 4 image xref 18 (412 x 402 px). Left axis
    # density 0..4 (rows 345.5..37.5), x log H 0..3 (columns 36.5..344.5),
    # right axis sigma D log scale: decade ticks .100 / .010 / .001 at rows
    # 200.5 / 273.5 / 346.5 (73 px per decade; the in-between ticks are
    # drawn 1-2 px off the log positions, so only the decade ticks are used).
    img = embedded_image(doc, 18)
    ax = Axis([(36.5, 0.0), (139, 1.0), (241.5, 2.0), (344.5, 3.0)], name="logH")
    ay = Axis([(345.5, 0.0), (268.5, 1.0), (191.5, 2.0), (114.5, 3.0), (37.5, 4.0)], name="D")
    asig = PiecewiseAxis([(200.5, 0.1), (273.5, 0.01), (346.5, 0.001)], log=True, name="sigmaD")
    ctx.note(ax.report()); ctx.note(ay.report())
    dark = darkness(img)
    gran = {  # granularity curves; R above G at the right end (labels). The two
              # run 3-4 px apart and touch near columns 80-86 and 110-116;
              # traced as not crossing.
        "B": [(54, 282.5), (62, 281.5), (68, 280.5), (74, 278.5), (80, 276.5), (86, 274.5), (92, 271.5), (98, 269), (104, 266.5),
              (110, 263.5), (116, 260.5), (122, 257), (130, 250), (140, 242), (150, 235), (160, 230), (170, 226), (180, 223),
              (190, 221), (200, 219), (210, 217), (222, 216), (230, 217), (236, 219)],
        "R": [(54, 318), (62, 318), (68, 318.5), (74, 317.5), (80, 317), (86, 316), (92, 315.5), (98, 313.5), (104, 312), (110, 310.5),
              (116, 308.5), (122, 305.5), (128, 303.5), (134, 300.5), (140, 297.5), (146, 294), (152, 290), (158, 286.5),
              (164, 282.5), (170, 279), (176, 275.5), (182, 272), (188, 268.5), (194, 265.5), (200, 263), (210, 259),
              (222, 257.5), (236, 257)],
        "G": [(54, 320.5), (62, 321.5), (68, 321.5), (74, 320.5), (80, 319.5), (86, 318), (92, 318.5), (98, 317), (104, 315.5),
              (110, 312.5), (116, 310.5), (122, 308.5), (128, 306.5), (134, 304.5), (140, 301.5), (146, 298.5), (152, 295),
              (158, 291), (164, 286.5), (170, 282.5), (176, 279), (182, 277), (188, 273.5), (194, 271), (200, 269), (210, 266),
              (222, 263.5), (236, 260)],
    }
    dens = {  # density curves on the same plot: B leads; G and R nearly coincide in the upper part
        "B": [(40, 340.5), (80, 339.5), (100, 338), (120, 333), (130, 328), (140, 322.5), (146, 317), (152, 312), (158, 306),
              (164, 299), (170, 290), (176, 280), (180, 271), (184, 260), (188, 248), (192, 236), (196, 223), (200, 211.5),
              (204, 199.5), (208, 188.5), (212, 177), (216, 165.5), (220, 153), (224, 140), (228, 123.5), (232, 108.5), (236, 94)],
        "G": [(40, 340.5), (80, 340), (100, 339), (120, 335), (128, 331), (134, 327), (140, 324.5), (146, 321), (152, 316),
              (158, 310), (164, 303), (170, 295), (176, 284), (180, 276), (184, 272), (188, 262), (192, 249), (196, 236),
              (200, 222), (204, 209), (208, 198), (212, 186), (216, 174), (220, 160), (224, 146), (228, 133), (232, 118), (236, 105)],
        "R": [(40, 341), (80, 340.5), (100, 339.5), (120, 336.5), (128, 333), (134, 329.5), (140, 327), (146, 326.5),
              (152, 322.5), (158, 318), (164, 312), (170, 305), (176, 295), (180, 285.5), (184, 276), (188, 264), (192, 251),
              (196, 238), (200, 224), (204, 211), (208, 199.5), (212, 187.5), (216, 176), (220, 162), (224, 148), (228, 136),
              (232, 121), (236, 110)],
    }
    g = grid(0.0, 2.0, 0.02)
    cs, cd, ov = {}, {}, []
    for n in "BGR":
        x, y = refine_waypoints(dark, gran[n], search=1.5)
        cs[n] = 1000 * 10 ** at_grid(ax(x), np.log10(asig(y)), g, max_gap=0.1)
        ov.append((n, ax.inv(g), asig.inv(cs[n] / 1000), COL[n]))
        x, y = refine_waypoints(dark, dens[n], search=1.5)
        cd[n] = at_grid(ax(x), ay(y), g, max_gap=0.05)
        ov.append((n, ax.inv(g), ay.inv(cd[n]), COL[n]))
    overlay(img, ov, ctx.png_path(f"{sid}_rms.png"))
    write_csv(ctx.path(sid, "rms.csv"), ["x", "B", "G", "R"], g, [cs["B"], cs["G"], cs["R"]])
    write_csv(ctx.path(sid, "rms_curves.csv"), ["log_h", "B", "G", "R"], g, [cd["B"], cd["G"], cd["R"]])

    lad = _h61b_end(ctx, sid, "2383")
    write_meta(ctx.path(sid, "meta.json"), {
        "stock_id": sid,
        "name": "Kodak VISION Color Print Film 2383 / 3383",
        "maker": "Kodak",
        "documents": [
            {"title": "H-1-2383 KODAK VISION Color Print Film 2383 / 3383 technical data", "url": SOURCES["k2383.pdf"], "revision": "2026-08 (Revised 8-26)", "pages": [2, 3, 4, 5]},
            {"title": "H-61B LAD for KODAK VISION Color Print Film", "url": SOURCES["h61b.pdf"], "revision": "PDF dated 2001-12, artwork (c) 1992", "pages": [1]},
        ],
        "method": "raster: the H-1-2383 plots are embedded bitmaps (curves 490x496 px, MTF 525x488, RMS 412x402, sensitivity 428x397, dye 577x593). Axes from tick/grid pixel positions; curves traced by column tracking (sensitometric, dye) or by hand-placed waypoints snapped to the line centre (sensitivity, MTF, RMS). curves_end.csv: vector paths from H-61B.",
        "log_h_axis": "log lux-seconds (printed 'LOG EXPOSURE (lux-seconds)')",
        "log_h_ref": None,
        "densitometry": "Status A",
        "facts": {
            "process": "ECP-2D (plots); text says Process ECP-2E",
            "base_thickness_um": 120,
            "base": "ESTAR (polyester) 120 um (0.0047 in), no rem-jet, antistatic layer, scratch-resistant backing",
            "antihalation": "AH layer with solid particle dyes coated under the emulsion (decolorized in processing)",
            "layer_order_top_to_bottom": ["SOC", "green-sensitive / magenta", "interlayer", "red-sensitive / cyan", "interlayer", "blue-sensitive / yellow", "antihalation layer", "ESTAR base"],
            "lad_status_a": {"R": 1.09, "G": 1.06, "B": 1.03},
            "lad_visual_density": 1.0,
            "printer_point_log_h": 0.025,
            "printer_point_density_at_lad": 0.07,
            "dmax_status_a_read": 4.11,
            "curves_exposure": "1/500 s tungsten plus KODAK Heat Absorbing Glass No. 2043 (plus Series 1700 filter)",
            "sensitivity_exposure": "tungsten, 1/50 s",
            "sensitivity_density_ref": 1.0,
            "mtf_conditions": "tungsten 3200 K, ECP-2D, Status A, 35% modulation target",
            "reciprocity": [],
            "other": "Printing exposure times 1/10 s to about 1/3000 s with little or no change in tone scale. Latent image: a long delay between printing and processing is compensated by a neutral increase of 1 to 2 printer points (TRIMS). One printer light of TRIM = 0.025 log exposure gives about 0.07 density change near LAD (H-61B). Use a UV-absorbing filter (Wratten 2B) in the printer. LAD point positions on the H-61B E.N.D. curves (log_h, END): " + json.dumps(lad) + ".",
        },
        "rms_x": "log_h (log lux-s). rms.csv = diffuse RMS granularity x1000 read from the right sigma-D axis; rms_curves.csv = the density curves drawn on the RMS plot (left axis) to map log_h to density. The sheet says these use 'modified measuring techniques'; aperture not printed.",
        "notes": "Pages: structure p2, LAD/reciprocity p3, sensitometric curves + MTF + RMS p4, sensitivity + dye p5. Sensitometric: the B toe is drawn to -1.0, the G and R toes start at -0.72; at the top B and G merge into the shared 4.1 plateau (B cut at log_h 1.93, G at 2.08), only R is drawn to 2.6. Toe values below D 0.06 sit 2-3 px above the x axis line and are less sure (+-0.01). Dye plot: dyes are NOT peak-normalized on the plot (Y 0.81, M 0.88, C 1.09 peaks) although the text says 'peak-normalized'; the plot title says 'Normalized dyes to form a visual neutral density of 1.0 for a xenon-arc viewing illuminant', process CP-2D; midscale = the 'Visual Neutral' curve. Y and M touch at 350-356 nm and their tails above 620 nm are below 0.02 and merge with each other and the axis. Magenta has a short-wave lobe (0.30 at 390 nm). Sensitivity: log sensitivity at D=1.0 (curves cut at -3.0 at the plot bottom). The G curve has a vertical part on the 450 nm grid line from -3.0 up to -1.75 (not traced; G starts at 452 nm); the G peak sits on the 550 nm grid line, read peak -0.20 (apex of the drawn line about -0.15). Two short UV pieces (start together at 368 nm, -0.75, end at -3.0 near 389 and 399 nm) are not identified by the sheet; they are in sensitivity_uv_pieces.csv, not in sensitivity.csv. MTF: G, R, B are within 2-3 px (about 5%) of each other below 10 c/mm and overlap there. RMS plot: R and G granularity curves run 3-4 px apart and touch twice; R taken as the upper one throughout (labels at the right end). The density curves on the RMS plot: G and R nearly coincide above D 1.5; +-0.04 D. curves_end.csv: H-61B 'Typical Characteristic Curves' in Equivalent Neutral Density vs log lux-s (exposure conditions not printed); the footnote says 'Yellow and cyan curves have been adjusted for clarity. The yellow curve was shifted -.05; the cyan curve was shifted +.05' (axis of the shift not stated); values are as drawn, not corrected.",
    })


def stock_fujifilm_eterna_cp_3513di(ctx):
    sid = "fujifilm_eterna_cp_3513di"
    doc = ctx.pdf("fuji_mp_manual.pdf")
    p = doc[27]  # printed page 53
    frame = (279.0, 163.5, 420.0, 275.5)
    # x axis has no absolute labels: arrows mark one grid division = 0.5 log H.
    # Relative log H: 0 at the left frame line, 0.5 per vertical grid line.
    vl = straight_lines(p, (275, 265, 425, 285), "v")
    ax = Axis([(x, 0.5 * i) for i, x in enumerate(vl)], name="rel logH")
    ay = label_axis(p, (268, 158, 280, 266), "y", line_clip=(278, 158, 290, 280), name="D")
    ay = Axis(ay.pairs + [(274.88, 0.0)], name="D")
    ctx.note(ax.report()); ctx.note(ay.report())
    cols_ = {"B": (0.0, 0.45, 0.74), "G": (0.0, 0.65, 0.32), "R": (0.93, 0.11, 0.14)}
    polys, names = [], []
    for n, c in cols_.items():
        cs = curves_in(p, frame, colour=c, colour_tol=0.03, width=0.75)
        assert len(cs) == 1, (n, len(cs))
        polys.append(cs[0]); names.append(n)
    _read_family(ctx, sid, p, ax, ay, polys, names, grid(0.0, 5.0, 0.02), "curves.csv", ["log_h", "B", "G", "R"], (262, 155, 428, 292), "curves")
    # Spectral plots: KB-505E brochure (2005), page 1, vector. The tick labels
    # are outlined glyphs (no text layer): axes from the frames and grid lines.
    q = ctx.pdf("Fuji_3513DI.pdf")[0]
    # spectral density: frame x 70.6 (400 nm) .. 239.8 (700 nm), grid every 100 nm;
    # y frame 322.4 (0.0) .. 104.1 (2.0), grid every 0.5
    ax = Axis([(70.6, 400.0), (127.0, 500.0), (183.4, 600.0), (239.8, 700.0)], name="nm")
    ay = Axis([(322.4, 0.0), (267.8, 0.5), (213.2, 1.0), (158.7, 1.5), (104.1, 2.0)], name="D")
    ctx.note(ax.report()); ctx.note(ay.report())
    dcol = {"Y": (1.0, 0.95, 0.0), "M": (0.93, 0.0, 0.55), "C": (0.0, 0.68, 0.94), "midscale": (0.5, 0.51, 0.52)}
    polys, names = [], []
    for n, c in dcol.items():
        pcs = vector_paths(q, (69, 100, 242, 325), colour=c, colour_tol=0.03, width=0.85)
        polys.append(np.vstack(pcs)); names.append(n)
    _read_family(ctx, sid, q, ax, ay, polys, names, grid(400, 700, 2), "dye.csv", ["nm", "Y", "M", "C", "midscale"],
                 (55, 95, 255, 340), "dye")
    # spectral sensitivity: x grid every 50 nm from 351.9 (400 nm); y labels 3.0 / 2.0 / 1.0 / 0.0
    # centred at 441.0 / 478.2 / 516.6 / 554.6 (last glyph centres; no tick marks drawn)
    ax = Axis([(351.9 + 24.9 * i, 400.0 + 50.0 * i) for i in range(8)], name="nm")
    ay = Axis([(441.0, 3.0), (478.2, 2.0), (516.6, 1.0), (554.6, 0.0)], name="logS")
    ctx.note(ax.report()); ctx.note(ay.report())
    scol = {"B": (0.0, 0.44, 0.74), "G": (0.0, 0.65, 0.31), "R": (0.93, 0.11, 0.14)}
    polys, names = [], []
    for n, c in scol.items():
        pcs = vector_paths(q, (331, 437, 543, 558), colour=c, colour_tol=0.03)
        pts = np.vstack(pcs)
        polys.append(pts); names.append(n)
        ctx.note(f"3513 sens {n}: {len(pcs)} pieces, {ax(pts[:, 0].min()):.0f}-{ax(pts[:, 0].max()):.0f} nm")
    _read_family(ctx, sid, q, ax, ay, polys, names, grid(360, 760, 2), "sensitivity.csv", ["nm", "B", "G", "R"],
                 (320, 430, 550, 570), "sens", max_gap=6.0)
    write_meta(ctx.path(sid, "meta.json"), {
        "stock_id": sid,
        "name": "Fujifilm Fujicolor Positive Film ETERNA-CP 3513DI / 3613DI",
        "maker": "Fujifilm",
        "documents": [{"title": "FUJIFILM Motion Picture Film Manual, Ref. No. KB-0707E (third-party host)", "url": SOURCES["fuji_mp_manual.pdf"],
                       "revision": "PDF dated 2008-08", "pages": [27, 28]},
                      {"title": "FUJICOLOR POSITIVE FILM ETERNA-CP 3513DI / 3613DI brochure, Ref. No. KB-505E", "url": SOURCES["Fuji_3513DI.pdf"],
                       "revision": "(c) 2005, printed 2007-07", "pages": [1]}],
        "method": "vector paths from the PDF (coloured curves B blue, G green, R red); y from tick labels snapped to grid lines; x from the vertical grid lines (one division = 0.5 log H as marked by the arrows)",
        "log_h_axis": "RELATIVE log H (lux-s): no absolute values printed; 0.0 = left frame line, 0.5 per grid division. The sheet says 'Curves G and B are shifted 1.0 Log H to avoid overlapping'; values here are as drawn (not unshifted). As drawn, at D=2.0 G sits 1.1 and B 2.0 log H left of R, so the shift appears to be 1.0 for G and 2.0 for B relative to R (1.0 between neighbours).",
        "log_h_ref": None,
        "densitometry": "Status A (three color diffusion densities)",
        "facts": {
            "process": "ECP-2B (prebath and rem-jet removal steps may be omitted)",
            "base": "polyester (PET) safety base; thickness not printed",
            "aim_print_density_status_a": {"R": 1.10, "G": 1.05, "B": 1.05},
            "curves_exposure": "2854 K tungsten, 1/100 s, Fuji SC-41 UV filter plus CC-90Y and CC-60M print colour correction filters",
            "printer_settings_bell_howell_c": {"light_source": "1000 W, DC 70 V", "filters": "Fuji SC41 + heat absorbing No. 2043", "speed_m_per_min": 55,
                                               "trimmer": {"R": 13, "G": 13, "B": 13}, "tape": {"R": 25, "G": 25, "B": 25}, "nd_filter": {"R": 0.50, "G": 0.55, "B": 0.90}},
            "soundtrack_density_800nm": [1.1, 1.6],
            "other": "Aim print density: gray card (18%) exposed on the negative, printed so the positive reads R 1.10 G 1.05 B 1.05 Status A (aim based on xenon projection). Storage of processed film: 15 C 30-40% RH for about 100 years.",
        },
        "sensitivity_density_ref": 1.0,
        "notes": "KB-505E (2005) p1 adds spectral sensitivity (relative log, 1.0 above minimum density, 'arbitrary three color densities') and spectral density (Y, M, C and a gray neutral, no D-min), vector, as dye.csv (midscale = the gray) and sensitivity.csv; its axes are read from frames and grid lines because the labels are outlined glyphs (y of the sensitivity plot from the label glyph centres, +/-0.05). Its characteristic curves are the same plot as the manual's. Only characteristic curves are published for 3513DI in the manual (pages 27-28 of the PDF, printed pages 51-53): no spectral sensitivity, dye density, MTF or RMS data there. Searched: fujifilm.com cine archive pages (only ETERNA-RDS has a datasheet online), web search for an ETERNA-CP 3513DI data sheet (none found). Fujifilm motion picture film is discontinued. Curves: D 0..4.0 Status A; curves start at the left (Dmin) as drawn; B and G shoulders reach 3.93 and 4.0 (G is cut by the top frame at 4.0).",
    })


SOURCES["Fuji_3513DI.pdf"] = "https://raw.githubusercontent.com/JanLohse/spectral_film_lut/4639d121253324a91b64daac5ccda5b4f825d945/datasheets/Fuji_3513DI.pdf"
SOURCES["velvia50.pdf"] = "https://asset.fujifilm.com/www/uk/files/2019-09/3d88b84d7cbd43d8c3a32ca72d107ae4/films_velvia-50_datasheet_01.pdf"


def stock_fujifilm_velvia_50(ctx):
    sid = "fujifilm_velvia_50"
    doc = ctx.pdf("velvia50.pdf")
    # --- characteristic curves: page 8 image xref 41 (1896 x 1702 px, 1-bit).
    # Grid every 0.5 log H from -3.0 (column 226) and every 0.5 D from 0.0
    # (row 1511.5) to 4.0 (row 39).
    img = embedded_image(doc, 41)
    vx = [226, 408, 593.5, 774.5, 960.5, 1143.5, 1329, 1513, 1696, 1878.5]
    hy = [1511.5, 1327, 1142, 955, 772, 586.5, 403.5, 221, 39]
    ax = Axis([(c, -3.0 + 0.5 * i) for i, c in enumerate(vx)], name="logH")
    ay = Axis([(r, 0.5 * i) for i, r in enumerate(hy)], name="D")
    ctx.note(ax.report()); ctx.note(ay.report())
    dark = suppress_grid(darkness(img), rows=hy, cols=vx, half=4, clear=8)
    m = dark > 0.5
    m[:, :270] = False
    m[40:290, 1000:1880] = False  # legend text box and its frame
    m[1150:1340, 230:520] = False  # line-style legend
    for c in vx:  # grid columns that survive next to curves
        m[:, int(c - 5):int(c + 6)] = False
    for r in hy:
        m[int(r - 5):int(r + 6), :] = False
    # Line styles: R solid, G dash-dot, B dashed. Vertical order per range
    # (checked on 2x zoom sheets): shoulder G over B over R; the curves
    # cross at about -1.62 log H; from there R is on the high-density side,
    # G and B coincide within the line width from -1.25 on; in the toe
    # (above +0.5) the dashed G/B line lies just above the solid R line.
    # Where only one run is seen (around the crossing and from +0.05 to
    # +0.5) the three lines coincide within the line width (about 0.02 D).
    rules = [(282, 718, [["G"], ["B"], ["R"]]),
             (700, 762, [["G", "B", "R"]]),
             (762, 848, [["R"], ["G"], ["B"]]),
             (852, 1440, [["R"], ["G", "B"]]),
             (1345, 1500, [["R", "G", "B"]]),
             (1500, 1745, [["G", "B"], ["R"]])]
    tr = columns_by_order(m, rules, min_run=3, y_lo=45, y_hi=1505)
    g = grid(-2.86, 1.12, 0.02)
    cols, ov = {}, []
    for n in "BGR":
        x, y = despike(*tr[n], win=12, tol=4.0)
        cols[n] = at_grid(ax(x), ay(y), g, max_gap=0.1)
        ov.append((n, ax.inv(g), ay.inv(cols[n]), COL[n]))
    overlay(img, ov, ctx.png_path(f"{sid}_curves.png"))
    write_csv(ctx.path(sid, "curves.csv"), ["log_h", "B", "G", "R"], g, [cols["B"], cols["G"], cols["R"]])

    def clean_mask(img, gx, gy, glyph_px=1500):
        # drop text glyphs first (grid lines still join the curves), then grid lines
        m = drop_small(darkness(img) > 0.5, glyph_px)
        m = suppress_grid(m.astype(float), rows=gy, cols=gx, half=4, clear=8) > 0.5
        for c in gx:
            m[:, int(c - 5):int(c + 6)] = False
        for r in gy:
            m[int(r - 5):int(r + 6), :] = False
        return m

    # --- spectral sensitivity: image xref 42 (1843 x 1684 px). Grid x 400,
    # 500, 600, 700 nm at columns 286, 769, 1255, 1732.5 (frame 192.5 = 380
    # nm, 1819 = 718 nm); y +2, +1, 0, -1 at rows 47.5, 524.5, 1006.5, 1488.
    img = embedded_image(doc, 42)
    gx = [192.5, 286, 769, 1255, 1732.5, 1819]
    gy = [47.5, 524.5, 1006.5, 1488]
    ax = Axis([(286, 400), (769, 500), (1255, 600), (1732.5, 700)], name="nm")
    ay = Axis([(47.5, 2.0), (524.5, 1.0), (1006.5, 0.0), (1488, -1.0)], name="logS")
    ctx.note(ax.report()); ctx.note(ay.report())
    m = clean_mask(img, gx, gy)
    m[:300, 1000:] = False  # legend block
    rules = [(200, 694, [["B"]]), (696, 718, [["B"], ["G"]]), (736, 750, [["G"], ["B"]]), (752, 1144, [["G"]]),
             (1146, 1196, [["G"], ["R"]]), (1208, 1216, [["R"], ["G"]]), (1218, 1810, [["R"]])]
    tr = columns_by_order(m, rules, min_run=3, y_lo=55, y_hi=1480)
    g = grid(380, 718, 2)
    cols, ov = {}, []
    for n in "BGR":
        x, y = despike(*tr[n], win=10, tol=6.0)
        cols[n] = at_grid(ax(x), ay(y), g, max_gap=5)
        ov.append((n, ax.inv(g), ay.inv(cols[n]), COL[n]))
    overlay(img, ov, ctx.png_path(f"{sid}_sens.png"))
    write_csv(ctx.path(sid, "sensitivity.csv"), ["nm", "B", "G", "R"], g, [cols["B"], cols["G"], cols["R"]])

    # --- spectral dye density: image xref 40 (1842 x 1436 px). Grid x 400..700
    # nm at columns 286.5, 765.5, 1247.5, 1728 (frame 192 = 380 nm, 1821.5 =
    # 720 nm); y 1.0, 0.5, 0.0 at rows 260, 740, 1218.5.
    img = embedded_image(doc, 40)
    gx = [192, 286.5, 765.5, 1247.5, 1728, 1821.5]
    gy = [18.5, 260, 740, 1218.5]
    ax = Axis([(286.5, 400), (765.5, 500), (1247.5, 600), (1728, 700)], name="nm")
    ay = Axis([(260, 1.0), (740, 0.5), (1218.5, 0.0)], name="D")
    ctx.note(ax.report()); ctx.note(ay.report())
    m = clean_mask(img, gx, gy)
    m[:200, 900:1700] = False  # legend block
    # vertical order (top first) between the crossings, from column scans:
    # C/M cross at col 342, Y/M at about 742, Y/C at about 920, M/C at about
    # 1194 (on the 0.5 grid line); Y meets the axis near 600 nm.
    rules = [(198, 336, [["Y"], ["C"], ["M"]]), (350, 735, [["Y"], ["M"], ["C"]]), (748, 905, [["M"], ["Y"], ["C"]]),
             (935, 1185, [["M"], ["C"], ["Y"]]), (1210, 1240, [["C"], ["M"]]), (1250, 1815, [["C"], ["M"]])]
    tr = columns_by_order(m, rules, min_run=3, y_lo=25, y_hi=1212)
    g = grid(380, 720, 2)
    cols, ov = {}, []
    for n in "YMC":
        x, y = despike(*tr[n], win=10, tol=6.0)
        cols[n] = at_grid(ax(x), ay(y), g, max_gap=6)
        ov.append((n, ax.inv(g), ay.inv(cols[n]), COL[n]))
    overlay(img, ov, ctx.png_path(f"{sid}_dye.png"))
    write_csv(ctx.path(sid, "dye.csv"), ["nm", "Y", "M", "C"], g, [cols["Y"], cols["M"], cols["C"]])

    # --- MTF: image xref 39 (1762 x 1476 px), log-log, one curve. x grid 1
    # (frame 204.5), 5, 10, 20, 50, 100, 200 (frame 1737); y grid 150 (frame
    # 51), 100, 70, 50, 30, 20, 10, 7, 5 (the 3 and 2 lines at the bottom are
    # off the log spacing and are not used).
    img = embedded_image(doc, 39)
    gx = [204.5, 667, 872.5, 1071, 1337.5, 1536, 1737]
    gy = [51, 169, 265, 368, 541, 634, 832, 939, 1034, 1194, 1281]
    ax = Axis(list(zip(gx, [1, 5, 10, 20, 50, 100, 200])), log=True, name="cpmm")
    # the printed y grid lines are not exactly log spaced (the 70 and 30
    # lines are 7-12 px off a log fit), so map piecewise through them
    ay = PiecewiseAxis(list(zip(gy[:9], [150, 100, 70, 50, 30, 20, 10, 7, 5])), log=True, name="resp")
    ctx.note(ax.report()); ctx.note(ay.report())
    m = clean_mask(img, gx, gy)
    x, y = trace_columns(m, 210, 1500)
    x, y = despike(x, y, win=10, tol=5.0)
    fg = np.round(10 ** np.arange(0.0, np.log10(70) + 1e-9, 0.025), 3)
    v = at_grid(np.log10(ax(x)), np.log10(ay(y)), np.log10(fg), max_gap=0.03)
    mtf = 10**v
    overlay(img, [("S", ax.inv(fg), ay.inv(mtf), COL["S"])], ctx.png_path(f"{sid}_mtf.png"))
    write_csv(ctx.path(sid, "mtf.csv"), ["cpmm", "S"], fg, [mtf])

    write_meta(ctx.path(sid, "meta.json"), {
        "stock_id": sid,
        "name": "Fujichrome Velvia 50 Professional [RVP50]",
        "maker": "Fujifilm",
        "documents": [{"title": "AF3-0221E2 FUJICHROME Velvia 50 Professional [RVP50] data sheet (KAMIQ-07.3-FP)", "url": SOURCES["velvia50.pdf"], "revision": "AF3-0221E2", "pages": [1, 2, 7, 8]}],
        "method": "raster: page 8 plots are 1-bit image masks at about 600 dpi (curves 1896x1702, sensitivity 1843x1684, MTF 1762x1476, dye 1842x1436 px). Axes from grid line pixel positions. Text removed as small connected components, grid lines removed where no curve crosses, curves read column by column using their known vertical order between crossings (columns_by_order), stray runs dropped (despike).",
        "log_h_axis": "log lux-seconds (printed 'Exposure [log H (lux-seconds)]')",
        "log_h_ref": None,
        "densitometry": "Status A",
        "facts": {
            "iso": 50,
            "iso_tungsten_3200k_with_80a": 16,
            "process": "E-6, Fujifilm CR-56, Fuji Hunt PR06",
            "base_thickness_um": {"135": 127, "120": 127, "220": 98, "sheet": 175},
            "base": "cellulose triacetate for rolls (135, 120: 127 um; 220: 98 um), polyester 175 um for sheets and QuickLoad",
            "antihalation": "antihalation layer under the red-sensitive layer (colourless after processing); backing layer (not on 135)",
            "rms48_at_1": 9,
            "rms_note": "diffuse RMS granularity 9 at 48 um aperture, D 1.0 above Dmin",
            "resolving_power_lpmm": {"1.6:1": 80, "1000:1": 160},
            "reciprocity": [
                {"t_s": 1, "stops": 0.0, "filter": "none (1/4000 s to 1 s)"},
                {"t_s": 4, "stops": 0.333, "filter": "5M"},
                {"t_s": 8, "stops": 0.5, "filter": "7.5M"},
                {"t_s": 16, "stops": 0.667, "filter": "10M"},
                {"t_s": 32, "stops": 1.0, "filter": "12.5M"},
                {"t_s": 64, "stops": None, "filter": "not recommended"}],
            "push_pull": "minimum colour balance variation from -1/2 to +1 stop (push/pull processing); no push/pull curves published",
            "fluorescent_filters": {"W": "40M+10B, +1 2/3 stop", "D": "40R+10M, +1 2/3 stop", "CW": "40M+5R, +1 1/2 stop", "WW": "80C+25M, +2 stops"},
            "other": "Structure (top to bottom): protective layer; blue-sensitive layer (colourless yellow coupler); yellow filter layer; interlayer; green-sensitive layer (magenta coupler); interlayer; red-sensitive layer (cyan coupler); interlayer; antihalation layer; safety film base; backing layer (not on 135). 3 image-forming layers, 3 interlayers. Tungsten 3200 K: Wratten 80A, +1 2/3 stop; household tungsten: 80A + 82A, +2 stops total. Viewing: ISO 3664 D50 viewer.",
        },
        "notes": "Curves (p8 #19): Daylight, E-6/CR-56, Status A; reversal: density falls with exposure. Line styles R solid, G dash-dot, B dashed. Shoulder Dmax: G 3.80, B 3.70, R 3.34. The three curves cross near log H -1.62 (D 3.0); no reading in log H -1.68 to -1.46 where they cross. G and B coincide within the line width (about 0.02 D) from about -1.25 on and are given the same values there; from +0.06 to +0.47 all three coincide (one run) and are given the same values (R steps by about 0.02 D where they join). Toe: G/B 0.165, R 0.14. Sensitivity (p8 #20): log sensitivity, Status A, density 1.0 above Dmin; 'Sensitivity equals the reciprocal of the exposure (J/cm2)' (note J/cm2, not erg/cm2 as in Kodak sheets). Curves end where drawn (B 385-495, G 485-591, R 578-690 nm about). Dye (p8 #22): 'Spectral Diffuse Density', exposure 'Separated', each dye peak-normalized to 1.0 (the peaks touch the 1.0 grid line, so 1-2 nm at each peak have no reading); no neutral or Dmin curve. Dye identity at 380-420 nm from continuity at the crossing at 412 nm: magenta has the minimum 0.11 at 397 nm and a bump 0.20 at 440 nm; cyan falls smoothly from 0.35 at 380 nm. Y below 0.01 merges with the axis above about 590 nm. MTF (p8 #21): one curve only (no per-layer curves), Daylight, E-6/CR-56, %, log-log; read 1-65 c/mm.",
    })


SOURCES["ca2_tech.pdf"] = "https://www.freestylephoto.com/static/pdf/product_pdf/fujifilm/Fujicolor_Crystal_Archive_RA-_Color_Print_Paper_Type_II-Technical-Specs.pdf"
SOURCES["ca2_brochure.pdf"] = "https://www.freestylephoto.com/static/pdf/product_pdf/fujifilm/Fujicolor_Crystal_Archive_RA-_Color_Print_Paper_Type_II-Manual-brochure.pdf"


SOURCES["e55-2009_06.pdf"] = "https://www.125px.com/docs/film/kodak/e55-2009_06.pdf"


def stock_kodak_kodachrome_64(ctx):
    """Kodachrome 64 (PKR) from Kodak E-55 (June 2009) p4: characteristic
    curves (Status A) and MTF, vector. The spectral data come from the
    spektrafilm profile; the curves here check and refit it."""
    sid = "kodak_kodachrome_64"
    doc = ctx.pdf("e55-2009_06.pdf")
    p = doc[3]
    # characteristic curves: x labels 3.0 / 2.0 / 1.0 left of 0.0 are bar notation (negative)
    cclip = (72.5, 118.0, 256.5, 302.0)
    ax = Axis(snap(_neg_labels(p, (60, 306, 270, 320), neg_left_x=200, orient="x"),
                   straight_lines(p, (70, 296, 260, 303), "v"), 2.5), name="logH")
    ay = label_axis(p, (50, 110, 70, 310), "y", line_clip=(71, 110, 80, 305), name="D")
    ctx.note(ax.report()); ctx.note(ay.report())
    cs = curves_in(p, cclip, colour=(0, 0, 0), colour_tol=0.05, width=1.08)
    assert len(cs) == 3, len(cs)
    # identity: at the left (high density) end R is highest, then G, then B (labels R, G, B top to bottom)
    cs.sort(key=lambda l: l[np.argmin(l[:, 0]), 1])  # smallest page y = highest density first
    names = ["R", "G", "B"]
    ends = [ay(l[np.argmin(l[:, 0]), 1]) for l in cs]
    ctx.note(f"kodachrome 64 left-end densities R, G, B: {np.round(ends, 3)}")
    _read_family(ctx, sid, p, ax, ay, cs, names, grid(-3.0, 1.0, 0.02), "curves.csv", ["log_h", "B", "G", "R"],
                 (40, 105, 290, 330), "curves")
    # MTF: log-log, single curve (diffuse visual)
    mclip = (350.6, 385.5, 553.1, 538.5)
    ax = label_axis(p, (345, 543, 560, 553), "x", line_clip=mclip, log=True, name="cpmm")
    ay = label_axis(p, (330, 380, 349, 545), "y", line_clip=mclip, log=True, name="resp")
    ctx.note(ax.report()); ctx.note(ay.report())
    cs = curves_in(p, mclip, colour=(0, 0, 0), colour_tol=0.05, width=0.72)
    assert len(cs) == 1, len(cs)
    x, y = to_data(cs[0], ax, ay)
    fg = np.round(10 ** np.arange(np.log10(x.min()), np.log10(x.max()) + 1e-9, 0.05), 3)
    col = 10 ** at_grid(np.log10(x), np.log10(y), np.log10(fg))
    write_csv(ctx.path(sid, "mtf.csv"), ["cpmm", "S"], fg, [col])
    overlay_vector(p, (330, 375, 570, 560), [("S", ax.inv(fg), ay.inv(col), COL["S"])], ctx.png_path(f"{sid}_mtf.png"))
    write_meta(ctx.path(sid, "meta.json"), {
        "stock_id": sid,
        "name": "Kodak Kodachrome 64 Professional (PKR)",
        "maker": "Kodak",
        "documents": [{"title": "E-55 KODACHROME 25, 64, and 200 Professional Film", "url": SOURCES["e55-2009_06.pdf"],
                       "revision": "2009-06 (minor revision 6-09; (c) 2005)", "pages": [1, 2, 4]}],
        "method": "vector paths from the PDF; axes from tick label positions snapped to tick lines",
        "log_h_axis": "log lux-seconds (printed 'LOG EXPOSURE (lux-seconds)', bar notation for negative values)",
        "log_h_ref": None,
        "densitometry": "Status A",
        "facts": {
            "iso": 64,
            "process": "K-14",
            "rms48_at_1": 10,
            "rms_note": "diffuse rms granularity 10, read at a gross diffuse visual density of 1.0, 48 um aperture, 12x",
            "reciprocity": [{"t_s": 1, "stops": 0.333, "filter": "CC05R"}],
            "reciprocity_note": "p2 table: 1/10 000 to 1/10 s none; 1 s +1/3 stop, CC05R; 10 s not recommended (column alignment read from the text layer)",
            "spectral_sensitivity": "p4, effective exposure 1.4 s, densitometry E.N.D., density 1.00 (not digitized: spectral data from the spektrafilm profile)",
            "dye_density": "p4, dyes normalized to a visual density of 1.0 for a 3200 K viewing illuminant, with the visual neutral (not digitized)",
            "other": "Discontinued (2009 notice). Viewing: 5000 K. Antihalation: not stated.",
        },
        "notes": "Curves p4: Exposure daylight 1/50 s, K-14, Status A; x -3.0..1.0 log lux-s, y 0..4.0. Curve identity by the R, G, B labels at the high-density (left) end, top to bottom. MTF p4: one curve, 'Densitometry: Diffuse visual', log-log. No Log H Ref printed.",
    })


def _hue_family(img, hues, ax, ay, g, png, x_lo, x_hi, max_gap, hue_tol=22, min_sat=0.4, min_val=0.3, despike_tol=4.0):
    """Trace one curve per hue (deg) column by column; {name: hue}."""
    cols, ov = {}, []
    for n, h in hues.items():
        m = hue_mask(img, h, hue_tol, min_sat, min_val)
        m = drop_small(m, 12)
        x, y = trace_columns(m, x_lo, x_hi)
        x, y = despike(x, y, win=8, tol=despike_tol)
        cols[n] = at_grid(ax(x), ay(y), g, max_gap=max_gap)
        ov.append((n, ax.inv(g), ay.inv(cols[n]), "#000000"))
    overlay(img, ov, png)
    return cols


def stock_fujifilm_crystal_archive_typeii(ctx):
    sid = "fujifilm_crystal_archive_typeii"
    doc = ctx.pdf("ca2_tech.pdf")
    # --- dye: page 4 image xref 13 (554 x 435 px). Grid x 400..700 nm at
    # columns 95, 233.5, 375, 515.5 (not evenly spaced in the scan: piecewise);
    # y 0.0 / 0.5 / 1.0 at rows 366, 228, 88.5.
    img = embedded_image(doc, 13)
    ax = PiecewiseAxis([(95, 400), (233.5, 500), (375, 600), (515.5, 700)], name="nm")
    ay = Axis([(366, 0.0), (228, 0.5), (88.5, 1.0)], name="D")
    g = grid(376, 720, 2)
    cols = _hue_family(img, {"Y": 58, "M": 300, "C": 182}, ax, ay, g, ctx.png_path(f"{sid}_dye.png"), 64, 546, max_gap=6)
    write_csv(ctx.path(sid, "dye.csv"), ["nm", "Y", "M", "C"], g, [cols["Y"], cols["M"], cols["C"]])
    # --- sensitivity: image xrefs 11 + 12 (one plot split in two strips,
    # stacked: 535 x 518 px). Grid x 400..700 nm at columns 100.5, 230, 360,
    # 487.5; y: bottom axis 389.5 = 0.0, grid rows 266 and 143; a bracket marks
    # one grid step as 1.0.
    img = np.vstack([embedded_image(doc, 11), embedded_image(doc, 12)])
    ax = PiecewiseAxis([(100.5, 400), (230, 500), (360, 600), (487.5, 700)], name="nm")
    ay = Axis([(389.5, 0.0), (266, 1.0), (143, 2.0)], name="rel logS")
    g = grid(374, 724, 2)
    cols = _hue_family(img, {"B": 262, "G": 100, "R": 0}, ax, ay, g, ctx.png_path(f"{sid}_sens.png"), 70, 520, max_gap=6, hue_tol=25)
    write_csv(ctx.path(sid, "sensitivity.csv"), ["nm", "B", "G", "R"], g, [cols["B"], cols["G"], cols["R"]])
    write_meta(ctx.path(sid, "meta.json"), {
        "stock_id": sid,
        "name": "Fujicolor Crystal Archive Paper Type II",
        "maker": "Fujifilm",
        "documents": [
            {"title": "FUJIFILM Product Information Bulletin AF3-190U2 FUJICOLOR CRYSTAL ARCHIVE PAPER TYPE II (PDF 2012-08)", "url": SOURCES["ca2_tech.pdf"], "revision": "AF3-190U2", "pages": [3, 4, 5]},
            {"title": "Fujicolor Crystal Archive Paper Type II brochure (2008)", "url": SOURCES["ca2_brochure.pdf"], "revision": "CSD#4225.02", "pages": [1]},
        ],
        "method": "raster: colour plots (dye 554x435 px; sensitivity 535x518 px from two stacked strips), traced by hue (yellow, magenta, cyan; purple, green, red) column by column; axes from grid line pixel positions (piecewise linear in x because the scanned grid is not evenly spaced)",
        "log_h_axis": None,
        "log_h_ref": None,
        "densitometry": "Status A (sensitivity plot); dye plot is 'Spectral Reflection Density'",
        "facts": {
            "process": "CP-48S / CP-49E or RA-4 type (plots: CP-48S)",
            "dmax_aim_status_a": {"R": 2.12, "G": 2.18, "B": 2.05},
            "noritsu_cal_factor": {"R": 1.00, "G": 0.99, "B": 0.98},
            "sensitivity_density_ref": "1.0 above Dmin",
            "surfaces": "glossy, lustre, matte",
            "other": "Dmax aim and cal factor are listed for Agfa d-Lab printers on p3 (Calibration data). Frontier LUT 'Paper Type H' (3xx/5xx), 'H-1'/'H-2' (7xx). Sensitivity defined as 'the reciprocal of the exposure (J/cm2) required to produce a specified density'.",
        },
        "notes": "The brochure (science.md 3.1) has no curves. The technical bulletin AF3-190U2 has spectral dye density (p4 #12, 'Spectral Reflection Density', Y/M/C each normalized to 1.0 peak, process CP-48S) and spectral sensitivity (p4 #13, 'Relative Sensitivity*', Status A, density 1.0 above Dmin, process CP-48S). It has NO characteristic curves and no MTF/RMS. Sensitivity y axis: only '0.0' at the bottom axis and a bracket marking one grid step as '1.0' are printed, so the values are RELATIVE log sensitivity (0 = bottom axis line); the curves are as printed. Curve ends: B 375-520, G 437-572, R 612-722 nm (the R curve is cut by the right frame at 722 nm). Dye: Y and M tails below 0.02 above 600 nm, and C below 0.05 at 380-500 nm, run close to each other; colour separation keeps them apart except where antialiasing mixes colours at crossings (short gaps). No search result found a separate Crystal Archive Type II / DPII sheet with characteristic curves; related Fujifilm sheets (Type DPII, Type CA, Supreme) also show only dye density and sensitivity.",
    })


def iso_range(logh, d, lo=0.04, hi_frac=0.9):
    """ISO 6846 style range from a paper curve: log H span between the
    points at Dmin + 0.04 and at 0.9 x Dmax (returned x 100)."""
    logh = np.asarray(logh, float)
    d = np.asarray(d, float)
    ok = ~np.isnan(d)
    logh, d = logh[ok], d[ok]
    dmin, dmax = d.min(), d.max()
    dm = np.maximum.accumulate(d)  # monotone for the inverse
    a = np.interp(dmin + lo, dm, logh)
    b = np.interp(hi_frac * dmax, dm, logh)
    return 100 * (b - a), dmin, dmax


def _ilford_vector_panels(ctx, sid, pdf, pageno, panels, width, prefix="curves_grade", width_tol=0.05):
    """Ilford paper sheets with each grade as its own vector path.
    panels: list of (clip, x0, y0, step_pt_x, step_pt_y, grades) where x0 /
    y0 are the page positions of log H 0.0 and D 0.0 and one grid step is
    0.5 in both. Curves are assigned to grades by their ISO range (widest
    range = softest grade), which is checked against the sheet labels in
    overlay.md. Returns {grade: (iso_range, dmin, dmax, log_h at Dmin+0.04)}."""
    doc = ctx.pdf(pdf)
    p = doc[pageno - 1]
    info = {}
    for k, (clip, x0, y0, sx, sy, grades) in enumerate(panels):
        ax = Axis([(x0, 0.0), (x0 + sx, 0.5), (x0 + 8 * sx, 4.0)], name="rel logH")
        ay = Axis([(y0, 0.0), (y0 - sy, 0.5), (y0 - 4 * sy, 2.0)], name="D")
        cs = curves_in(p, clip, width=width, width_tol=width_tol, min_span=20)
        assert len(cs) == len(grades), (k, len(cs))
        g = grid(0.0, 4.5, 0.02)
        rows = []
        for c in cs:
            x, y = to_data(c, ax, ay)
            v = at_grid(x, y, g)
            r, dmin, dmax = iso_range(g, v)
            rows.append((r, v, dmin, dmax, x.min()))
        rows.sort(key=lambda t: -t[0])  # widest range first = softest grade
        ov = []
        for gr, (r, v, dmin, dmax, x_lo) in zip(grades, rows):
            write_csv(ctx.path(sid, f"{prefix}{gr}.csv"), ["log_h", "D"], g, [v])
            ok = ~np.isnan(v)
            toe = float(g[ok][np.argmax(v[ok] >= dmin + 0.04)])
            info[gr] = (round(float(r), 1), round(float(dmin), 3), round(float(dmax), 3), round(toe, 3))
            ov.append((gr, ax.inv(g), ay.inv(v), ["#e00000", "#00a000", "#0000e0", "#d08000", "#a000a0"][len(ov) % 5]))
        overlay_vector(p, (clip[0] - 25, clip[1] - 25, clip[2] + 35, clip[3] + 25), ov, ctx.png_path(f"{sid}_{prefix}_panel{k}.png"))
    return info


SOURCES["ilford_mgfbwt_dd.pdf"] = "https://www.darkroomdave.com/wp-content/uploads/2018/06/Multigrade_FB_Warmtone_tech_sheet.pdf"
SOURCES["ilford_contrast.pdf"] = "https://www.ilfordphoto.com/wp/wp-content/uploads/2017/03/Contrast-control-for-Ilford-Multigrade.pdf"
SOURCES["ilford_mgrc_j20.pdf"] = "https://www.ilfordphoto.com/wp/wp-content/uploads/2021/01/MULTIGRADE-RC-Papers-J20.pdf"
SOURCES["ilford_mg4rc_ec.pdf"] = "https://estudiocasanueva.com.ar/archivo/Imgivrc.pdf"

# Colour head settings for MULTIGRADE papers, from ILFORD 'Contrast control
# for ILFORD MULTIGRADE variable contrast papers' (April 2010), page 3.
ILFORD_FILTERS = {
    "source": "ILFORD Technical Information 'Contrast control' (Apr 2010) p3; same values in MULTIGRADE IV RC sheet (1996) p4",
    "single_filter": {
        "columns": ["Durst (max 170M)", "Durst (max 130M)", "Kodak", "Meopta"],
        "00": ["150Y", "120Y", "199Y", "150Y"], "0": ["90Y", "70Y", "90Y", "90Y"], "0.5": ["70Y", "50Y", "70Y", "70Y"],
        "1": ["55Y", "40Y", "50Y", "55Y"], "1.5": ["30Y", "25Y", "30Y", "30Y"], "2": ["0", "0", "0", "0"],
        "2.5": ["20M", "10M", "5M", "20M"], "3": ["45M", "30M", "25M", "40M"], "3.5": ["65M", "50M", "50M", "65M"],
        "4": ["100M", "75M", "80M", "85M"], "4.5": ["140M", "120M", "140M", "200M"], "5": ["170M", "130M", "199M", None],
        "note": "single filter settings need new exposure times when contrast is changed; Durst 170M at grade 5 is marked * on the sheet",
    },
    "dual_filter": {
        "columns": ["Durst (max 170M)", "Durst (max 130M)", "Kodak", "Leitz Focomat V35"],
        "00": ["115Y/0M", "120Y/0M", "162Y/0M", "135Y/6M"], "0": ["100Y/5M", "88Y/6M", "90Y/0M", "105Y/12M"],
        "0.5": ["88Y/7M", "78Y/8M", "78Y/5M", "77Y/11M"], "1": ["75Y/10M", "64Y/12M", "68Y/10M", "67Y/17M"],
        "1.5": ["65Y/15M", "53Y/17M", "49Y/23M", "52Y/28M"], "2": ["52Y/20M", "45Y/24M", "41Y/32M", "39Y/43M"],
        "2.5": ["42Y/28M", "35Y/31M", "32Y/42M", "32Y/51M"], "3": ["34Y/45M", "24Y/42M", "23Y/56M", "23Y/62M"],
        "3.5": ["27Y/60M", "17Y/53M", "15Y/75M", "14Y/79M"], "4": ["17Y/76M", "10Y/69M", "6Y/102M", "10Y/95M"],
        "4.5": ["10Y/105M", "6Y/89M", "0Y/150M", "15Y/154M"], "5": ["0Y/170M", "0Y/130M", None, "0Y/200M"],
        "note": "dual filtration keeps exposure more constant; Kodak column has no grade 5 equivalent",
    },
    "hand_filters": "MULTIGRADE filters 00-5 in half steps; exposure for filters 00-3.5 the same, 4-5 double (FB Warmtone sheet; RC sheet: 4-5 'increased exposure')",
}


def _wedge_spectrogram(ctx, sid, pdf, pageno, frame, ticks_nm, width):
    """Ilford wedge spectrogram outline (vector). No y scale is printed:
    S is the height above the frame bottom, normalised to its peak = 1."""
    doc = ctx.pdf(pdf)
    p = doc[pageno - 1]
    ax = Axis(ticks_nm, name="nm")
    pcs = vector_paths(p, frame, width=width, width_tol=0.05)
    pts = np.vstack(pcs)
    x = ax(pts[:, 0])
    h = frame[3] - pts[:, 1]
    g = grid(350, 700, 2)
    v = at_grid(x, h / h.max(), g)
    write_csv(ctx.path(sid, "sensitivity.csv"), ["nm", "S"], g, [v])
    overlay_vector(p, (frame[0] - 10, frame[1] - 10, frame[2] + 10, frame[3] + 25),
                   [("S", ax.inv(g), frame[3] - v * h.max(), COL["S"])], ctx.png_path(f"{sid}_sens.png"))
    return float(np.nanmax(h)), float(x[np.argmax(h)])


def stock_ilford_multigrade_fb_warmtone(ctx):
    sid = "ilford_multigrade_fb_warmtone"
    # page 2: grades 00-3 (upper panel) and 4-5 (lower panel), one vector path
    # per grade; axes: grid every 0.5 rel log H (20.46 pt) and 0.5 D (20.4 pt)
    info = _ilford_vector_panels(ctx, sid, "ilford_mgfbwt_dd.pdf", 2, [
        ((326, 89, 512, 193), 326.88, 191.76, 20.46, 20.376, ["00", "0", "1", "2", "3"]),
        ((326, 236, 512, 340), 326.46, 338.5, 20.46, 20.36, ["4", "5"])], width=1.2)
    ctx.note(f"FB WT measured: {info}")
    hmax, peak_nm = _wedge_spectrogram(ctx, sid, "ilford_mgfbwt_dd.pdf", 1, (325.7, 273.5, 510.2, 352.6),
                                       [(352.1, 400), (378.4, 450), (404.8, 500), (431.1, 550), (457.5, 600), (484.0, 650)], 1.5)
    write_meta(ctx.path(sid, "meta.json"), {
        "stock_id": sid,
        "name": "Ilford MULTIGRADE FB Warmtone",
        "maker": "Ilford (HARMAN technology)",
        "documents": [
            {"title": "ILFORD Technical Information MULTIGRADE FB WARMTONE (4 pages; PDF dated 2013-10-30)", "url": SOURCES["ilford_mgfbwt_dd.pdf"], "revision": "2013 copy", "pages": [1, 2]},
            {"title": "ILFORD Technical Information 'Contrast control for ILFORD MULTIGRADE variable contrast papers'", "url": SOURCES["ilford_contrast.pdf"], "revision": "2010-04", "pages": [3]},
        ],
        "method": "vector paths from the PDF: each grade is one path (5 in the 00-3 panel, 2 in the 4-5 panel); axes from the grid lines (0.5 per grid step; labels 1-4 and 1.0/2.0 checked on a render); spectral sensitivity from the vector wedge spectrogram outline",
        "log_h_axis": "RELATIVE log exposure (printed 'Relative log exposure'); 0.0 = left frame line. Both panels use the same relative scale as printed; whether the two panels share an exposure origin is not stated.",
        "log_h_ref": None,
        "densitometry": "reflection density (visual, type not stated)",
        "facts": {
            "grades": {g: {"iso_r": r, "iso_p": pspeed, "iso_r_read_from_curve": info[g][0], "dmin_read": info[g][1], "dmax_read": info[g][2]}
                       for g, r, pspeed in [("00", 170, 100), ("0", 160, 100), ("1", 130, 100), ("2", 110, 100), ("3", 90, 100), ("4", 70, 50), ("5", 50, 50)]},
            "unfiltered": {"iso_r": 110, "iso_p": 200},
            "filters": ILFORD_FILTERS,
            "dmax": round(max(v[2] for v in info.values()), 2),
            "base": "255 g/m2 fibre base, double weight; warm white base",
            "image_tone": "warm black image tone on a warm white base (sheet p1); warmest with MULTIGRADE or BROMOPHEN developer and washing at least 30 min; hardening fixer gives a cooler tone",
            "surfaces": "1K glossy, 24K semi-matt",
            "development": "curves: MULTIGRADE developer 1+9, 2 min, 20 C; image appears after about 35 s",
            "spectral_sensitivity_peak_nm": round(peak_nm, 1),
            "other": "ISO speed P: 100 for filters 00-3, 50 for 4 and 5 (the speed row prints '100 ---- 100 50 50'). Exposure for filters 00-3.5 is the same, for 4-5 double. Paper base tint as a number is not printed.",
        },
        "notes": "Official ilfordphoto.com URL (https://www.ilfordphoto.com/amfile/file/download/file/1881/product/741/, Jul 2018 per search snippet) returns a Cloudflare challenge to scripts; used the copy on darkroomdave.com (PDF 2013) and checked the same text against the older freestylephoto.com copy (https://www.freestylephoto.com/pdf/product_pdfs/ilford/Ilford_MGIVFBWT.pdf, 2010): ISO R / P tables identical. Curves p2: 'MULTIGRADE FB WARMTONE glossy paper exposed through filters 00, 0, 1, 2, 3, 4 and 5'. Grade identity: each path's ISO range read from the curve orders the grades, and matches the label leaders (upper panel labels 3, 2, 1, 0, 00 at D 2.04 point to log H 2.78/2.90/3.09/3.33/3.58; read 2.78/2.90/3.09/3.32/3.58); in the lower panel the leader '5 ---- 4' crosses both curves; the steeper (smaller range) curve, on the left, is 5. ISO ranges read from the curves (Dmin+0.04 to 0.9 Dmax) are 170/140/126/103/85/66/49 vs printed 170/160/130/110/90/70/50. Density zero: the curves start on the D=0 line, so density is probably above base (not stated). sensitivity.csv: 'Wedge spectrogram to tungsten light (2850K)', unfiltered paper; no y scale printed, so S = outline height above the frame bottom normalised to 1.0 at the peak (not a calibrated log sensitivity); there is a single outline (no separate emulsion curves).",
    })


def _bundle(mask, rows, cols):
    """Centre of all dark pixels of a row band per row (curves that touch)."""
    xs, ys = [], []
    for r in range(rows[0], rows[1] + 1):
        idx = np.where(mask[r, cols[0]:cols[1]])[0]
        if len(idx):
            xs.append(cols[0] + idx.mean())
            ys.append(float(r))
    return np.array(xs), np.array(ys)


def stock_ilford_multigrade_rc(ctx):
    sid = "ilford_multigrade_rc"
    doc = ctx.pdf("ilford_mgrc_j20.pdf")
    # --- NEW MULTIGRADE RC DELUXE, page 3 bottom row: left image xref 11
    # (646 x 417 px, filters 00, 0, 1, 2, 3), right image xref 12 (443 x 287
    # px, filters 4, 5). Grey grid every 0.5 rel log H and 0.5 D.
    panels = [
        (11, [3.5, 68, 132.5, 197, 261.5, 326, 390.5, 455, 519.5, 583.5], [339.5, 272.5, 206.5, 139.5, 72.5, 5.5]),
        (12, [2.5, 46.5, 90.5, 135.5, 179.5, 224.5, 268.5, 313.5, 358, 402.5], [234.5, 188.5, 142.5, 96.5, 49.5, 3.5]),
    ]
    g = grid(0.0, 4.5, 0.02)
    info = {}
    for k, (xref, gx, gy) in enumerate(panels):
        img = embedded_image(doc, xref)
        ax = Axis([(c, 0.5 * i) for i, c in enumerate(gx)], name="rel logH")
        ay = Axis([(r, 0.5 * i) for i, r in enumerate(gy)], name="D")
        d = suppress_grid(darkness(img), rows=gy, cols=gx, half=1.5, clear=3)
        m = drop_small(d > 0.45, 60)
        m[:, int(gx[-1]) - 1:] = False  # right frame and the D labels
        for r in gy:  # grid residue next to the curves
            m[int(r - 1):int(r + 2), :] &= (d[int(r - 1):int(r + 2), :] > 0.8)
        h, w = m.shape
        if k == 0:
            names = ["3", "2", "1", "0", "00"]
            # rows (D 2.0 .. 0.95): five separate runs, left to right 3 2 1 0 00
            rr = columns_by_order(m.T, [(int(gy[4]) + 3, int(gy[2]) + 8, [[n] for n in names])], min_run=1)
            pts = {}
            for n in names:  # x as a function of row; drop rows where a stray run shifted the order
                rws, cxs = despike(rr[n][0], rr[n][1], win=6, tol=2.5)
                pts[n] = (cxs, rws)
            # shoulder: columns where the faster grades already sit on the plateau
            cc = columns_by_order(m, [(380, 436, [["3", "2", "1"], ["0"], ["00"]]), (437, 456, [["3", "2", "1", "0"], ["00"]])], min_run=2, y_hi=int(gy[4]) + 8)
            # crossing and toe (D below about 0.9): the five curves touch
            # (within about 3 px); all grades get the bundle centre per row
            bx, by = _bundle(m, (int(gy[2]) + 9, int(gy[0]) - 6), (150, 330))
        else:
            names = ["4", "5"]
            rr = columns_by_order(m.T, [(int(gy[4]) + 6, int(gy[0]) - 8, [["4"], ["5"]])], min_run=1)
            pts = {n: (rr[n][1], rr[n][0]) for n in names}
            cc = {}
            bx, by = _bundle(m, (int(gy[4]) + 6, int(gy[0]) - 8), (150, 260))
            bx = by = np.array([])  # rows with one run are already shared below
            r1 = columns_by_order(m.T, [(int(gy[4]) + 6, int(gy[0]) - 8, [["4", "5"]])], min_run=1)
            for n in names:
                if "4" in r1:
                    pts[n] = (np.r_[pts[n][0], r1[n][1]], np.r_[pts[n][1], r1[n][0]])
        # flat parts (base and plateau): one run per column -> all grades
        flat = columns_by_order(m, [(0, w - 1, [names])], min_run=1)
        ov = []
        for n in names:
            x = np.r_[pts[n][0], cc.get(n, ([], []))[0], bx]
            y = np.r_[pts[n][1], cc.get(n, ([], []))[1], by]
            fx, fy = flat[names[0]]
            flat_ok = (fy < gy[4] + 4) | (fy > gy[1] + 10)  # plateau or base only
            x = np.r_[x, fx[flat_ok]]
            y = np.r_[y, fy[flat_ok]]
            v = at_grid(ax(x), ay(y), g, max_gap=0.12)
            write_csv(ctx.path(sid, f"curves_grade{n}.csv"), ["log_h", "D"], g, [v])
            r, dmin, dmax = iso_range(g, v)
            info[n] = (round(float(r), 1), round(float(np.nanmin(v)), 3), round(float(np.nanmax(v)), 3))
            ov.append((n, ax.inv(g), ay.inv(v), ["#e00000", "#00a000", "#0000e0", "#d08000", "#a000a0"][len(ov) % 5]))
        overlay(img, ov, ctx.png_path(f"{sid}_new_panel{k}.png"))
    ctx.note(f"NEW MG RC Deluxe read: {info}")

    # --- spectral sensitivity, page 1 image xref 812 (423 x 247 px): one
    # outline, ticks 400..650 nm at columns 65, 123, 181, 239, 297, 355,
    # baseline (x axis) row 179, no y scale.
    img = embedded_image(doc, 812)
    m = darkness(img) > 0.45
    m[176:, :] = False
    m[:8, :] = False
    m[:, :9] = False
    m[:, 411:] = False
    ax = Axis([(65 + 58 * i, 400 + 50 * i) for i in range(6)], name="nm")
    x, y = trace_columns(m, 9, 410, pick="top")
    hgt = 179.0 - y
    gs = grid(370, 560, 2)
    v = at_grid(ax(x), hgt / hgt.max(), gs)
    write_csv(ctx.path(sid, "sensitivity.csv"), ["nm", "S"], gs, [v])
    overlay(img, [("S", ax.inv(gs), 179.0 - v * hgt.max(), COL["S"])], ctx.png_path(f"{sid}_sens.png"))
    peak_nm = float(ax(x[np.argmax(hgt)]))

    # --- MULTIGRADE IV RC DELUXE (discontinued), 1996 sheet, page 5: vector,
    # one path per grade. Kept as curves_mg4_grade*.csv for the toe shapes.
    info4 = _ilford_vector_panels(ctx, sid, "ilford_mg4rc_ec.pdf", 5, [
        ((327, 336, 517, 464), 327.73, 462.9, 21.0, 20.99, ["00", "0", "1", "2", "3"]),
        ((327, 510, 517, 638), 327.11, 637.09, 21.0, 20.99, ["4", "5"])], width=1.0, prefix="curves_mg4_grade")
    ctx.note(f"MG IV RC read: {info4}")

    write_meta(ctx.path(sid, "meta.json"), {
        "stock_id": sid,
        "name": "Ilford MULTIGRADE RC Deluxe (new, 2020) - neutral RC variable contrast paper",
        "maker": "Ilford (HARMAN technology)",
        "documents": [
            {"title": "HARMAN technology Technical Information MULTIGRADE RC PAPERS (6 pages)", "url": SOURCES["ilford_mgrc_j20.pdf"], "revision": "Oct 2020", "pages": [1, 2, 3, 4]},
            {"title": "ILFORD Technical Information 'Contrast control for ILFORD MULTIGRADE variable contrast papers'", "url": SOURCES["ilford_contrast.pdf"], "revision": "2010-04", "pages": [3]},
            {"title": "ILFORD Technical Information MULTIGRADE IV RC DELUXE AND PORTFOLIO (US, catalog #15717, 10/96; third-party copy)", "url": SOURCES["ilford_mg4rc_ec.pdf"], "revision": "1996-10", "pages": [3, 4, 5]},
        ],
        "method": "curves_grade*.csv: raster (page 3 bottom row, images 646x417 and 443x287 px, grey grid every 0.5): rows with five separate runs give each grade (left to right 3, 2, 1, 0, 00 above the crossing); shoulder columns use the known order; base and plateau columns with one run are shared; below about D 0.9 (crossing and toe) the five curves touch and every grade gets the centre of the bundle. Grades 4/5: two runs per row, left = 4 (label). curves_mg4_grade*.csv: vector paths, one per grade, from the 1996 MULTIGRADE IV RC sheet. sensitivity.csv: raster outline from page 1.",
        "log_h_axis": "RELATIVE log exposure (printed 'Relative Log Exposure'); 0.0 = left frame line; the 00-3 and 4-5 panels are separate plots, a shared origin is not stated",
        "log_h_ref": None,
        "densitometry": "reflection density (type not stated)",
        "facts": {
            "grades": {g: {"iso_r": r, "iso_p": pp, "iso_r_read_from_curve": info[g][0], "dmax_read": info[g][2]}
                       for g, r, pp in [("00", 160, 240), ("0", 130, 240), ("1", 110, 240), ("2", 90, 240), ("3", 70, 240), ("4", 60, 220), ("5", 50, 220)]},
            "unfiltered": {"iso_r": 90, "iso_p": 500},
            "grades_mg4_rc_deluxe": {g: {"iso_r": r, "iso_p": pp, "iso_r_read_from_curve": info4[g][0], "dmax_read": info4[g][2]}
                                     for g, r, pp in [("00", 180, 200), ("0", 160, 200), ("1", 130, 200), ("2", 110, 200), ("3", 90, 200), ("4", 60, 100), ("5", 40, 100)]},
            "unfiltered_mg4_rc_deluxe": {"iso_r": 110, "iso_p": 500, "iso_r_1996_sheet": 100},
            "filters": ILFORD_FILTERS,
            "dmax": round(max(v[2] for v in info.values()), 2),
            "dmin_read": round(min(v[1] for v in info.values()), 3),
            "base": "resin coated, 190 g/m2 (M, mid weight) for DELUXE, 250 g/m2 (K) for PORTFOLIO (weights exclude the polythene and emulsion, add about 70 g/m2)",
            "base_tone": "neutral (MG RC DELUXE new); MG IV RC DELUXE: cool/neutral",
            "image_tone": "neutral/warm (MG RC DELUXE new); MG IV RC DELUXE: cool/neutral",
            "surfaces": "glossy (1), pearl (44), satin (25)",
            "development": "curves: MULTIGRADE developer 1+9, 1 min, 20 C (page 3)",
            "equivalent_film_iso": "3-6 (page 2)",
            "spectral_sensitivity_peak_nm": round(peak_nm, 1),
            "other": "Seven full grades in half grade steps with MULTIGRADE speed-matched filters. Exposure time for filters 00-3.5 typically the same, 4-5 need increased exposure. ISO R/P table also lists MG RC WARMTONE (R 190/160/130/110/90/70/50, unfiltered 110; P 100 x5, 50, 50, unfiltered 200) and MG RC COOLTONE (R 180/160/120/100/80/60/50, unfiltered 100; P 200 x5, 100, 100, unfiltered 500).",
        },
        "notes": "Official ilfordphoto.com amfile URLs (e.g. file 1956 / product 750) return a Cloudflare challenge to scripts; the Oct 2020 sheet was downloaded from the ilfordphoto.com wp-content path given above. Page 3 shows curves for four emulsions; the NEW MULTIGRADE RC DELUXE & PORTFOLIO row (bottom) is used; only '3' and '00' are labelled in the left panel, the middle curves are assigned by order (softest = right-most above the crossing). In the left panel the five curves touch from about D 0.9 down through the crossing (about log H 2.1, D 0.65) and the toe; there the grades share one value (the bundle centre), so grade-specific toe shapes are lost: ISO ranges read from these curves (154/132/121/106/92/58/53 for 00..5) differ from the printed 160/130/110/90/70/60/50 mainly because of that. curves_mg4_grade*.csv (MULTIGRADE IV RC DELUXE, discontinued, 1996 sheet) keep separate toes, but that sheet's 00-3 panel plateau reads D 2.54 against its own '2.0' label while its 4-5 panel and the 2020 sheet's MG IV panel read 2.05: the 1996 00-3 panel density labels look one grid step low; values are as printed. sensitivity.csv: page 1 'ILFORD MULTIGRADE papers all have similar spectral sensitivity'; a single outline with no y scale; S = height above the x axis normalised to 1.0 at the peak (not a calibrated log sensitivity); no separate emulsion curves are shown (the 2010 'Contrast control' sheet describes three emulsions with different green sensitisation but gives no numbers). Dmin read 0.05 (the curves sit on a base line above D 0).",
    })
    return info


def stock_kodak_ektacolor_edge(ctx):
    sid = "kodak_ektacolor_edge"
    doc = ctx.pdf("e7020.pdf")
    p3, p4 = doc[2], doc[3]
    # characteristic curves, page 3 (curves drawn as many short pieces, width 1.5)
    frame = (368.0, 86.0, 556.0, 270.0)
    ax = label_axis(p3, (360, 272, 562, 282), "x", line_clip=(365, 255, 560, 271), name="logH")
    ay = label_axis(p3, (345, 80, 362, 275), "y", line_clip=(366, 80, 380, 275), name="D")
    ctx.note(ax.report()); ctx.note(ay.report())
    cs = curves_in(p3, frame, colour=(0, 0, 0), colour_tol=0.05, width=1.5, tol=0.6)
    cs = [c for c in cs if np.ptp(c[:, 0]) > 60]
    assert len(cs) == 3, [np.ptp(c[:, 0]) for c in cs]
    cs.sort(key=lambda l: l[np.argmax(l[:, 0]), 1])  # top to bottom at the right end: G, R, B? checked on overlay
    ends = [ay(l[np.argmax(l[:, 0]), 1]) for l in cs]
    ctx.note(f"edge curve right-end densities top to bottom: {np.round(ends, 3)}")
    names = ["G", "R", "B"]
    g = grid(-4.0, 1.0, 0.02)
    _read_family(ctx, sid, p3, ax, ay, cs, names, g, "curves.csv", ["log_h", "B", "G", "R"], (330, 80, 570, 300), "curves")
    # dye density, page 3
    dclip = (366.0, 329.0, 553.0, 517.0)
    ax = label_axis(p3, (360, 520, 560, 532), "x", line_clip=(365, 505, 553, 517), name="nm")
    ay = label_axis(p3, (345, 325, 362, 520), "y", line_clip=(366, 325, 380, 520), name="D")
    ctx.note(ax.report()); ctx.note(ay.report())
    cs = curves_in(p3, dclip, colour=(0, 0, 0), colour_tol=0.05, width=0.96)
    assert len(cs) == 3, len(cs)
    cs.sort(key=lambda l: l[np.argmin(l[:, 1]), 0])
    _read_family(ctx, sid, p3, ax, ay, cs, ["Y", "M", "C"], grid(400, 700, 2), "dye.csv", ["nm", "Y", "M", "C"], (330, 320, 570, 545), "dye")
    # spectral sensitivity, page 4; minus signs of -1.0 / -2.0 are separate bars
    sclip = (72.0, 100.0, 276.0, 254.0)
    ax = label_axis(p4, (65, 256, 285, 266), "x", line_clip=sclip, name="nm")
    pairs = _neg_labels(p4, (55, 95, 70, 258), neg_below_y=190)
    pairs = snap(pairs, straight_lines(p4, (72, 95, 276, 258), "h"), 2.5)
    ay = Axis(pairs, name="logS")
    ctx.note(ax.report()); ctx.note(ay.report())
    cs = curves_in(p4, sclip, colour=(0, 0, 0), colour_tol=0.05, width=0.72)
    cs.sort(key=lambda l: l[:, 0].mean())
    assert len(cs) == 3, len(cs)
    _read_family(ctx, sid, p4, ax, ay, cs, ["B", "G", "R"], grid(250, 750, 2), "sensitivity.csv", ["nm", "B", "G", "R"], (45, 95, 360, 300), "sens")
    write_meta(ctx.path(sid, "meta.json"), {
        "stock_id": sid,
        "name": "Kodak Ektacolor Edge Paper",
        "maker": "Kodak Alaris",
        "documents": [{"title": "E-7020 KODAK EKTACOLOR EDGE Paper", "url": SOURCES["e7020.pdf"], "revision": "2019-04", "pages": [3, 4]}],
        "method": "vector paths from the PDF; axes from tick label positions snapped to tick lines",
        "log_h_axis": "log lux-seconds (printed 'Log Exposure (lux seconds)')",
        "log_h_ref": None,
        "densitometry": "Status A (reflection)",
        "facts": {
            "process": "RA-4, 100 F (38 C), 45 s (characteristic curves); RA-4 / RA-2SM listed for use",
            "surfaces": "E (fine lustre), F (glossy)",
            "other": "Exposure time for the characteristic curves is not printed. Spectral sensitivity: 'Sensitivity = reciprocal of exposure (ergs/cm2) required to produce specified density'; the density is not printed.",
        },
        "notes": "Curves p3 (Status A, log lux-s, x -4.00..1.00). Dye p3: 'Diffuse spectral density', peak-normalized to 1.0 (Y, M, C); no neutral or Dmin curve. Sensitivity p4: log sensitivity, y labels '1.0'/'2.0' below 0.0 are -1.0/-2.0 (minus drawn as a separate bar). Curve identity: the right-end order of the three curves is checked on the overlay (labels G, R, B at the right end). Sensitivity curves end where the sheet ends them (no extrapolation).",
    })


def stock_kodak_endura_premier(ctx):
    sid = "kodak_endura_premier"
    doc = ctx.pdf("e4070.pdf")
    p4, p5 = doc[3], doc[4]
    # characteristic curves, page 4
    frame = (364.0, 72.0, 550.0, 258.0)
    ax = label_axis(p4, (360, 260, 555, 270), "x", line_clip=(360, 250, 555, 259), name="logH")
    ay = label_axis(p4, (345, 65, 362, 262), "y", line_clip=(360, 65, 372, 262), name="D")
    ctx.note(ax.report()); ctx.note(ay.report())
    cs = curves_in(p4, frame, colour=(0, 0, 0), colour_tol=0.05, width=0.96)
    assert len(cs) == 3, len(cs)
    # Dmax order top to bottom is R, G, B (labels at the right end)
    cs.sort(key=lambda l: l[np.argmax(l[:, 0]), 1])
    names = ["R", "G", "B"]
    g = grid(-3.0, 0.0, 0.02)
    cols = {}
    ov = []
    for n, l in zip(names, cs):
        x, y = to_data(l, ax, ay)
        cols[n] = at_grid(x, y, g)
        ov.append((n, l[:, 0], l[:, 1], COL[n]))
    write_csv(ctx.path(sid, "curves.csv"), ["log_h", "B", "G", "R"], g, [cols["B"], cols["G"], cols["R"]])
    # check: draw read grid values back in page coords
    ovg = [(n, ax.inv(g), ay.inv(cols[n]), COL[n]) for n in names]
    overlay_vector(p4, (330, 60, 556, 285), ovg, ctx.png_path(f"{sid}_curves.png"))
    # spectral sensitivity, page 4
    sclip = (350.0, 315.0, 552.0, 468.0)
    ax = label_axis(p4, (345, 470, 556, 482), "x", line_clip=sclip, name="nm")
    ay = label_axis(p4, (330, 312, 348, 472), "y", line_clip=(350, 312, 552, 470), name="logS")
    ctx.note(ax.report()); ctx.note(ay.report())
    cs = curves_in(p4, sclip, colour=(0, 0, 0), colour_tol=0.05)
    cs.sort(key=lambda l: l[:, 0].mean())
    assert len(cs) == 3, len(cs)
    g = grid(250, 750, 2)
    cols = {}
    for n, l in zip(["B", "G", "R"], cs):
        x, y = to_data(l, ax, ay)
        cols[n] = at_grid(x, y, g)
    write_csv(ctx.path(sid, "sensitivity.csv"), ["nm", "B", "G", "R"], g, [cols["B"], cols["G"], cols["R"]])
    ovg = [(n, ax.inv(g), ay.inv(cols[n]), COL[n]) for n in "BGR"]
    overlay_vector(p4, (325, 305, 556, 515), ovg, ctx.png_path(f"{sid}_sens.png"))
    # dye density, page 5
    dclip = (88.0, 50.0, 274.0, 236.0)
    ax = label_axis(p5, (80, 240, 290, 252), "x", line_clip=(85, 228, 280, 236), name="nm")
    ay = label_axis(p5, (65, 80, 85, 240), "y", line_clip=(86, 80, 97, 240), name="D")
    ctx.note(ax.report()); ctx.note(ay.report())
    cs = curves_in(p5, dclip, colour=(0, 0, 0), colour_tol=0.05, width=0.96)
    assert len(cs) == 3, len(cs)
    cs.sort(key=lambda l: l[np.argmin(l[:, 1]), 0])  # by wavelength of the peak
    g = grid(400, 700, 2)
    cols = {}
    for n, l in zip(["Y", "M", "C"], cs):
        x, y = to_data(l, ax, ay)
        cols[n] = at_grid(x, y, g)
    write_csv(ctx.path(sid, "dye.csv"), ["nm", "Y", "M", "C"], g, [cols["Y"], cols["M"], cols["C"]])
    ovg = [(n, ax.inv(g), ay.inv(cols[n]), COL[n]) for n in "YMC"]
    overlay_vector(p5, (55, 45, 292, 262), ovg, ctx.png_path(f"{sid}_dye.png"))
    write_meta(ctx.path(sid, "meta.json"), {
        "stock_id": sid,
        "name": "Kodak Professional Endura Premier Paper",
        "maker": "Kodak Alaris",
        "documents": [{"title": "E-4070 KODAK PROFESSIONAL ENDURA Premier Paper", "url": SOURCES["e4070.pdf"], "revision": "2017-12", "pages": [4, 5]}],
        "method": "vector paths from the PDF; axes from tick label positions snapped to tick lines",
        "log_h_axis": "log lux-seconds (printed 'LOG EXPOSURE (lux-seconds)')",
        "log_h_ref": None,
        "densitometry": "Status A (reflection)",
        "facts": {
            "process": "RA-4, 95 F (35 C), 45 s",
            "exposure_time_s": 0.5,
            "surfaces": "E (fine-grained lustre), F (glossy), N (smooth matt), Y (silk)",
            "other": "Spectral sensitivity: effective exposure 0.5 s, process RA-4; 'Sensitivity = reciprocal of exposure (erg/cm2) required to produce specified density'; the density is not printed.",
        },
        "notes": "Curves p4 (exposure 0.5 s, RA-4 95F 45 s, Status A; x -3.0..0.0 log lux-s). Curve identity from the R, G, B labels at the right end (R highest Dmax). Sensitivity p4 (log sensitivity, 250-750 nm axis, curves end where the sheet ends them). Dye p5: diffuse spectral density, Y M C peak-normalized to 1.0; no neutral or Dmin curve. The dye plot is visually identical to the one in E-7020 (Ektacolor Edge).",
    })


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what")
    ap.add_argument("--dl", default="/tmp/filmdata_dl/print")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "digitized"))
    ap.add_argument("--png", default="/tmp/filmdata_work/print/overlay")
    ap.add_argument("--pdf")
    ap.add_argument("--page", type=int)
    ap.add_argument("--clip")
    a = ap.parse_args(argv)
    if a.what == "probe":
        probe(a.pdf, a.page, tuple(map(float, a.clip.split(","))) if a.clip else None)
        return
    stocks = {k[6:]: v for k, v in globals().items() if k.startswith("stock_") and callable(v)}
    names = sorted(stocks) if a.what == "all" else [a.what]
    for n in names:
        print(f"== {n}")
        stocks[n](Ctx(a.dl, a.out, a.png))


if __name__ == "__main__":
    main()
