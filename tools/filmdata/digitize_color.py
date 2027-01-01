"""Digitize colour film datasheet plots (Kodak / Fujifilm PDFs).

Writes the CSV tables in tools/filmdata/digitized/<stock_id>/ (format: see
digitized/README.md). meta.json and overlay.md are written by hand.

Requirements: Python 3.11+, pymupdf, numpy, matplotlib (for overlays),
pillow (raster tracing). No other pip packages.

Usage (the PDFs are not in the repo; download them from the URLs in each
stock's meta.json into one directory, with the file names in PDFS below):

    python -I tools/filmdata/digitize_color.py --pdf-dir /tmp/filmdata_dl/color \
        --overlay-dir /tmp/filmdata_work/color/overlay [stock_id ...]

    python -I tools/filmdata/digitize_color.py --pdf-dir DIR --dump FILE PAGE
        prints every vector drawing and text span of one page (to write specs)

Two methods:

vector  Most Kodak still-film sheets draw the curves as PDF vector paths.
        The path points are read with page.get_drawings(). Each axis is
        calibrated by a least-squares fit of the printed tick labels, after
        each label is snapped to its tick mark or grid line (fit_axis). Log
        axes are fitted in log10. Bezier segments are flattened finely.

raster  Pages where the plots are images (Vision3, Fujifilm). The page is
        rendered at high dpi, curve pixels are found by colour or darkness
        inside the plot box, and the box corners are calibrated from the
        printed grid lines (given in the spec as pixel/value pairs, found by
        locating the grid lines in the render).

Output sampling: all curves of one plot share one x column. For vector data
the x values are the union of the path vertices of all curves of the plot,
and each curve is evaluated on its own geometry (exact for straight segments,
<0.1 pt error for the flattened Beziers). A cell is empty outside the x range
of its curve. Plots with an x_grid (characteristic curves, spectra) are
instead evaluated on that fixed grid from the finely flattened path (still
exact points of the drawn line). No smoothing.

Specs for raster plots give hand-placed seed points (data or pixel units)
that only guide the tracer; the written values come from the image pixels.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pymupdf

REPO_DIGITIZED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "digitized")


# ---------------------------------------------------------------- geometry


def _pt(p):
    return (float(p.x), float(p.y))


def _bezier(p0, c1, c2, p1, n):
    t = np.linspace(0.0, 1.0, n + 1)[1:, None]
    a, b, c, d = (np.array(v) for v in (p0, c1, c2, p1))
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t**2 * c + t**3 * d


def path_points(drawing, bezier_steps=24):
    """Return a list of sub-paths, each an (N, 2) array of PDF points.

    A new sub-path starts when a segment does not begin where the previous
    one ended.
    """
    subs, cur, last = [], [], None
    for it in drawing["items"]:
        kind = it[0]
        if kind == "l":
            p0, p1 = _pt(it[1]), _pt(it[2])
            seg = [p1]
        elif kind == "c":
            p0 = _pt(it[1])
            seg = [tuple(q) for q in _bezier(p0, _pt(it[2]), _pt(it[3]), _pt(it[4]), bezier_steps)]
        else:
            continue
        if last is None or math.dist(last, p0) > 0.05:
            if cur:
                subs.append(np.array(cur))
            cur = [p0]
        cur.extend(seg)
        last = seg[-1]
    if cur:
        subs.append(np.array(cur))
    return subs


def vertices(drawing):
    """Segment end points only (no Bezier interior points)."""
    out = []
    for it in drawing["items"]:
        if it[0] == "l":
            out += [_pt(it[1]), _pt(it[2])]
        elif it[0] == "c":
            out += [_pt(it[1]), _pt(it[4])]
    return np.array(out)


# -------------------------------------------------------------------- axes


@dataclass
class Axis:
    """Linear map from a PDF/pixel coordinate to a data value (log10 if log)."""

    a: float
    b: float
    log: bool = False
    resid: float = 0.0  # max fit residual in data units (log10 units if log)

    def __call__(self, p):
        v = self.a + self.b * np.asarray(p, dtype=float)
        return 10.0**v if self.log else v

    def inv(self, v):
        v = np.asarray(v, dtype=float)
        return ((np.log10(v) if self.log else v) - self.a) / self.b

    @staticmethod
    def from_pairs(pairs, log=False):
        p = np.array([q[0] for q in pairs], float)
        v = np.array([q[1] for q in pairs], float)
        if log:
            v = np.log10(v)
        b, a = np.polyfit(p, v, 1)
        r = float(np.max(np.abs(a + b * p - v))) if len(p) > 2 else 0.0
        return Axis(float(a), float(b), log, r)


def _num(s):
    s = s.strip().replace("−", "-").replace("–", "-")
    try:
        return float(s)
    except ValueError:
        return None


def axis_lines(page):
    """Horizontal and vertical straight segments on the page (ticks, grid)."""
    hs, vs = [], []
    for d in page.get_drawings():
        if d.get("color") is None:
            continue
        for it in d["items"]:
            if it[0] == "l":
                (x0, y0), (x1, y1) = _pt(it[1]), _pt(it[2])
            elif it[0] == "re":
                r = it[1]
                for (x0, y0, x1, y1) in ((r.x0, r.y0, r.x1, r.y0), (r.x0, r.y1, r.x1, r.y1),
                                         (r.x0, r.y0, r.x0, r.y1), (r.x1, r.y0, r.x1, r.y1)):
                    (hs if abs(y0 - y1) < 0.05 else vs).append((x0, y0, x1, y1))
                continue
            else:
                continue
            if abs(y0 - y1) < 0.05 and abs(x1 - x0) > 1:
                hs.append((min(x0, x1), y0, max(x0, x1), y1))
            elif abs(x0 - x1) < 0.05 and abs(y1 - y0) > 1:
                vs.append((x0, min(y0, y1), x1, max(y0, y1)))
    return hs, vs


def fit_axis(page, frame, which, log=False, values=None, snap=3.5, label_gap=30.0, skip=()):
    """Calibrate one axis of the plot box `frame` (x0, y0, x1, y1).

    which: "x" (labels below the box) or "y" (labels left of the box).
    values: optional allow-list of label values. skip: label values to ignore.
    Each label centre is snapped to the nearest tick/grid line within `snap`
    points; labels without a line are used at their centre.
    Returns (Axis, [(coord, value, snapped)]).
    """
    x0, y0, x1, y1 = frame
    hs, vs = axis_lines(page)
    pairs = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                v = _num(s["text"])
                if v is None or v in skip or (values is not None and v not in values):
                    continue
                if log and v <= 0:
                    continue
                bx0, by0, bx1, by1 = s["bbox"]
                cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
                if which == "x":
                    if not (y1 - 2 < by0 < y1 + label_gap and x0 - 15 < cx < x1 + 15):
                        continue
                    cands = [ln[0] for ln in vs if x0 - 1 <= ln[0] <= x1 + 1 and ln[3] >= y1 - 8 and ln[1] <= y1 + 1]
                    c = cx
                else:
                    if not (x0 - label_gap < bx1 < x0 + 2 and y0 - 10 < cy < y1 + 10):
                        continue
                    cands = [ln[1] for ln in hs if y0 - 1 <= ln[1] <= y1 + 1 and ln[0] <= x0 + 1 and ln[2] >= x0 - 1]
                    c = cy
                snapped = False
                if cands:
                    near = min(cands, key=lambda q: abs(q - c))
                    if abs(near - c) <= snap:
                        c, snapped = near, True
                pairs.append((c, v, snapped))
    # one label per value (duplicates come from split spans)
    uniq = {}
    for c, v, sn in pairs:
        if v not in uniq or (sn and not uniq[v][2]):
            uniq[v] = (c, v, sn)
    pairs = sorted(uniq.values())
    # drop stray numbers (superscripts, labels of the other axis): remove the
    # worst outlier while the fit is off by more than 1 % of the axis span
    while True:
        if len(pairs) < 2:
            raise ValueError(f"axis {which}: not enough labels in {frame}")
        ax = Axis.from_pairs([(c, v) for c, v, _ in pairs], log)
        vv = np.array([math.log10(v) if log else v for _, v, _ in pairs])
        err = np.abs(ax.a + ax.b * np.array([c for c, _, _ in pairs]) - vv)
        if len(pairs) <= 3 or err.max() <= 0.01 * (vv.max() - vv.min()):
            return ax, pairs
        pairs.pop(int(err.argmax()))


# ------------------------------------------------------------------ curves


def curve_xy(drawing, ax, ay, bezier_steps=24):
    """Data-space points of one drawing, all sub-paths joined in path order."""
    subs = path_points(drawing, bezier_steps)
    pts = np.vstack(subs)
    return np.column_stack([ax(pts[:, 0]), ay(pts[:, 1])])


def monotone(xy, tol):
    """Sort by x; report the largest backwards step in x (data units)."""
    dx = np.diff(xy[:, 0])
    if np.all(dx >= 0):
        back = 0.0
    elif np.all(dx <= 0):
        xy = xy[::-1]
        back = 0.0
    else:
        s = np.sign(np.sum(dx))
        back = float(np.max(-s * dx))
        if s < 0:
            xy = xy[::-1]
    if back > tol:
        print(f"    warning: path goes back in x by {back:.4g} (> {tol})")
    order = np.argsort(xy[:, 0], kind="stable")
    return xy[order], back


def eval_on(xy, xs, tol=1e-9, max_gap=None):
    """Linear interpolation of a sorted curve at xs, NaN outside its range.

    tol: x values up to tol outside the range take the end value (the grid is
    rounded, so a rounded end vertex can fall just outside the path).
    """
    x, y = xy[:, 0], xy[:, 1]
    # drop exact duplicate x (keep the mean), np.interp needs increasing x
    ux, inv = np.unique(x, return_inverse=True)
    uy = np.bincount(inv, weights=y) / np.bincount(inv)
    out = np.interp(xs, ux, uy)
    out[(xs < ux[0] - tol) | (xs > ux[-1] + tol)] = np.nan
    if max_gap:
        # leave holes where the drawn curve has a gap (separate path pieces)
        for i in np.nonzero(np.diff(ux) > max_gap)[0]:
            out[(xs > ux[i] + tol) & (xs < ux[i + 1] - tol)] = np.nan
    return out


def write_csv(path, header, xs, cols, xfmt, yfmt):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for i, x in enumerate(xs):
            row = [xfmt.format(x)]
            empty = True
            for c in cols:
                v = c[i]
                if np.isnan(v):
                    row.append("")
                else:
                    row.append(yfmt.format(v))
                    empty = False
            if not empty:
                w.writerow(row)


def grid_from(curves, xround, extra=()):
    xs = set(extra)
    for xy, vx in curves:
        xs.update(np.round(vx, xround).tolist())
    return np.array(sorted(xs))


# ------------------------------------------------------------------ specs


@dataclass
class Plot:
    """One vector plot on one page.

    frame: plot box in PDF points (for axis labels and curve selection).
    curves: {column: drawing index}; a column may also be a list of drawing
        indices that form one curve together.
    """

    out: str  # file name, e.g. "mtf.csv"
    page: int  # 1-based
    frame: tuple
    xlog: bool
    ylog: bool
    curves: dict
    header: list
    xround: int
    xfmt: str
    yfmt: str
    xvalues: tuple | None = None
    yvalues: tuple | None = None
    xskip: tuple = ()
    yskip: tuple = ()
    label_gap: float = 30.0
    x_tol: float = 0.0  # allowed backwards step in x
    x_grid: tuple | None = None  # (start, stop, step): evaluate on this grid instead of vertices
    max_gap: float | None = None  # x gap (data units) above which a curve is left empty
    x_log_steps: int = 0  # add this many log-spaced x per decade to the vertex grid (Bezier MTF curves)
    xpairs: tuple | None = None  # manual [(pdf coord, value)] when the printed labels are wrong
    ypairs: tuple | None = None
    note: str = ""


def run_plot(doc, plot, overlay_dir, stock):
    page = doc[plot.page - 1]
    if plot.xpairs:
        ax, xp = Axis.from_pairs(plot.xpairs, plot.xlog), [(c, v, "manual") for c, v in plot.xpairs]
    else:
        ax, xp = fit_axis(page, plot.frame, "x", plot.xlog, plot.xvalues, label_gap=plot.label_gap, skip=plot.xskip)
    if plot.ypairs:
        ay, yp = Axis.from_pairs(plot.ypairs, plot.ylog), [(c, v, "manual") for c, v in plot.ypairs]
    else:
        ay, yp = fit_axis(page, plot.frame, "y", plot.ylog, plot.yvalues, label_gap=plot.label_gap, skip=plot.yskip)
    print(f"  {plot.out}: x labels {[(round(c,1),v,s) for c,v,s in xp]} resid {ax.resid:.2g}")
    print(f"  {' ' * len(plot.out)}  y labels {[(round(c,1),v,s) for c,v,s in yp]} resid {ay.resid:.2g}")
    drs = page.get_drawings()
    curves = {}
    for col, idx in plot.curves.items():
        # idx: drawing index, list of indices, or "i.k" = sub-path k of drawing i
        ids = idx if isinstance(idx, list) else [idx]
        parts, vxs = [], []
        for i in ids:
            if isinstance(i, str):
                di, k = map(int, i.split("."))
                pts = path_points(drs[di])[k]
                parts.append(np.column_stack([ax(pts[:, 0]), ay(pts[:, 1])]))
                vxs.append(pts[:, 0])
            else:
                parts.append(curve_xy(drs[i], ax, ay))
                vxs.append(vertices(drs[i])[:, 0])
        xy = np.vstack(parts)
        vx = ax(np.concatenate(vxs))
        xy, _ = monotone(xy, plot.x_tol)
        curves[col] = (xy, vx)
    if plot.x_grid:
        a, b, s = plot.x_grid
        xs = np.round(np.arange(a, b + s / 2, s), plot.xround)
    else:
        extra = ()
        if plot.x_log_steps:
            lo = min(c[0][0, 0] for c in curves.values())
            hi = max(c[0][-1, 0] for c in curves.values())
            k = np.arange(math.ceil(math.log10(lo) * plot.x_log_steps), math.floor(math.log10(hi) * plot.x_log_steps) + 1)
            extra = 10.0 ** (k / plot.x_log_steps)
            vx = grid_from(curves.values(), plot.xround)
            # skip grid points within 2 % of a path vertex
            extra = [round(e, plot.xround) for e in extra if np.min(np.abs(vx / e - 1)) > 0.02]
        xs = grid_from(curves.values(), plot.xround, extra)
    tol = 0.51 * 10.0**-plot.xround
    cols = [eval_on(curves[c][0], xs, tol, plot.max_gap) if c in curves else np.full(len(xs), np.nan) for c in plot.header[1:]]
    path = os.path.join(REPO_DIGITIZED, stock, plot.out)
    write_csv(path, plot.header, xs, cols, plot.xfmt, plot.yfmt)
    if overlay_dir:
        overlay(page, plot, ax, ay, xs, cols, os.path.join(overlay_dir, f"{stock}_{plot.out[:-4]}.png"))
    return ax, ay


def overlay(page, plot, ax, ay, xs, cols, out):
    """Render the plot area at 300 dpi and draw the CSV points on top."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x0, y0, x1, y1 = plot.frame
    pad = 30
    clip = pymupdf.Rect(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    zoom = 300 / 72
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3]
    fig = plt.figure(figsize=(pix.w / 100, pix.h / 100), dpi=100)
    a = fig.add_axes([0, 0, 1, 1])
    a.imshow(img, alpha=0.6)
    colors = {"B": "blue", "G": "green", "R": "red", "Y": "goldenrod", "M": "magenta", "C": "cyan",
              "D": "black", "S": "black", "midscale": "black", "dmin": "orange"}
    for name, c in zip(plot.header[1:], cols):
        ok = ~np.isnan(c)
        px = (ax.inv(xs[ok]) - clip.x0) * zoom
        py = (ay.inv(c[ok]) - clip.y0) * zoom
        a.plot(px, py, ".", ms=2.5, color=colors.get(name, "purple"), alpha=0.9)
    a.set_axis_off()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def dump(doc, page_no):
    page = doc[page_no - 1]
    for i, d in enumerate(page.get_drawings()):
        r = d["rect"]
        kinds = "".join(it[0] for it in d["items"])
        print(i, f"({r.x0:.1f},{r.y0:.1f},{r.x1:.1f},{r.y1:.1f})", "stroke", d.get("color"), "fill", d.get("fill"),
              "w", round(d.get("width") or 0, 2), "n", len(d["items"]), kinds[:30])
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                print("T", [round(v, 1) for v in s["bbox"]], repr(s["text"]))


# ------------------------------------------------------------------ raster


def page_image(doc, page_no, xref):
    """Embedded image of a page as a float RGB array + its rect.

    xref may also be ("render", x0, y0, x1, y1, dpi): the page area (PDF
    points) rendered at dpi, for plots built from several image pieces.
    """
    page = doc[page_no - 1]
    if isinstance(xref, tuple):
        _, x0, y0, x1, y1, dpi = xref
        clip = pymupdf.Rect(x0, y0, x1, y1)
        pix = page.get_pixmap(dpi=dpi, clip=clip, alpha=False)
        rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].astype(float) / 255
        return rgb, clip
    pix = pymupdf.Pixmap(doc, xref)
    if pix.colorspace is None or pix.colorspace.n != 3 or pix.alpha:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].astype(float) / 255
    return rgb, page.get_image_rects(xref)[0]


def _longest_run(a):
    best = cur = 0
    for v in a:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def find_grid(dark, box, frac=0.9):
    """Pixel rows/cols inside box (x0, y0, x1, y1) that are straight grid lines:
    their longest dark run covers at least frac of the box size."""
    x0, y0, x1, y1 = box
    sub = dark[y0:y1 + 1, x0:x1 + 1]
    cols = [x0 + i for i in range(sub.shape[1]) if _longest_run(sub[:, i]) >= frac * sub.shape[0]]
    rows = [y0 + i for i in range(sub.shape[0]) if _longest_run(sub[i, :]) >= frac * sub.shape[1]]
    return rows, cols


@dataclass
class Trace:
    """Guided tracing of one dark curve in a raster plot.

    seeds: rough (x, y) data points along the curve (a band of +/- band px
    around their polyline limits the search; the curve itself is found in the
    pixels). The traced centre line is returned, not the seeds.
    """

    col: str
    seeds: list
    band: float = 12.0
    x_from: float | None = None  # data x range to trace (default: seed range)
    x_to: float | None = None
    px: bool = False  # seeds given in image pixels instead of data values
    method: str | None = None  # override the plot's tracing method (e.g. "column" for dashed lines)
    color: tuple | None = None  # trace pixels near this RGB (0..1) instead of dark pixels
    color_tol: float = 0.25


def trace_curve(dark, masked_cols, masked_rows, px_of, py_of, tr, line_w, box, max_jump=4.0, seed_weight=0.3):
    if tr.px:
        xs_s = np.array([x for x, _ in tr.seeds], float)
        ys_s = np.array([y for _, y in tr.seeds], float)
    else:
        xs_s = np.array([px_of(x) for x, _ in tr.seeds])
        ys_s = np.array([py_of(y) for _, y in tr.seeds])
    order = np.argsort(xs_s)
    xs_s, ys_s = xs_s[order], ys_s[order]
    x0, y0, x1, y1 = box
    # one seed = follow mode: start there and follow the line to x_to (or the
    # box edge); the search band moves with the local extrapolation
    follow = len(xs_s) == 1
    a = px_of(tr.x_from) if tr.x_from is not None else xs_s[0]
    b = px_of(tr.x_to) if tr.x_to is not None else (x1 if follow else xs_s[-1])
    pts = []
    for x in range(int(math.ceil(min(a, b))), int(math.floor(max(a, b))) + 1):
        if x in masked_cols or x < x0 or x > x1:
            continue
        if follow and pts:
            near = pts[-6:]
            if len(near) >= 2 and near[-1][0] - near[0][0] > 0:
                k = np.polyfit([p[0] for p in near], [p[1] for p in near], 1)
                yc = float(k[0] * x + k[1])
            else:
                yc = pts[-1][1]
        else:
            yc = float(np.interp(x, xs_s, ys_s))
        lo, hi = int(max(y0, yc - tr.band)), int(min(y1, yc + tr.band))
        col = dark[lo:hi + 1, x].copy()
        # rows hidden by grid lines count as dark when they join a run
        for r in masked_rows:
            if lo <= r <= hi:
                col[r - lo] = (r - lo > 0 and col[r - lo - 1]) or (r - lo + 1 < len(col) and col[r - lo + 1])
        runs, start = [], None
        for i, v in enumerate(col):
            if v and start is None:
                start = i
            if not v and start is not None:
                runs.append((start + lo, i - 1 + lo)); start = None
        if start is not None:
            runs.append((start + lo, len(col) - 1 + lo))
        if not runs:
            continue
        # prediction: local extrapolation of the traced line, pulled towards the
        # seed polyline (seed_weight); falls back to the seeds after a long gap
        recent = [p for p in pts if x - p[0] <= 10]
        if len(recent) >= 2:
            k = np.polyfit([p[0] for p in recent], [p[1] for p in recent], 1)
            pred = (1 - seed_weight) * (k[0] * x + k[1]) + seed_weight * yc
        elif recent:
            pred = (1 - seed_weight) * recent[-1][1] + seed_weight * yc
        else:
            pred = yc
        cands = []
        for r0, r1 in runs:
            if r1 - r0 + 1 > 1.6 * line_w:  # merged lines: use the edge nearest the prediction
                cands += [r0 + (line_w - 1) / 2, r1 - (line_w - 1) / 2]
            else:
                cands.append((r0 + r1) / 2)
        c = min(cands, key=lambda v: abs(v - pred))
        if recent and abs(c - pred) > max_jump:
            continue
        if not recent and abs(c - yc) > tr.band:
            continue
        pts.append((x, c))
    return np.array(pts, float)


def _seed_px(tr, px_of, py_of):
    if tr.px:
        pts = np.array(tr.seeds, float)
    else:
        pts = np.array([(px_of(x), py_of(y)) for x, y in tr.seeds], float)
    return pts


def _nearest_on_polyline(p, poly):
    best, bd = poly[0], 1e18
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
        q = a + t * ab
        d = np.dot(p - q, p - q)
        if d < bd:
            best, bd = q, d
    return best


def trace_arc(dark, px_of, py_of, tr, line_w, box, step=1.5, half=6.0, seed_weight=0.3, max_miss=20, grid=None):
    """Follow a curve along its length (works for steep parts too).

    At each step the line is searched on a short segment perpendicular to the
    current direction; the dark run nearest to the expected position (straight
    ahead, pulled towards the seed polyline by seed_weight) is taken.
    """
    seeds = _seed_px(tr, px_of, py_of)
    x0, y0, x1, y1 = box
    h, w = dark.shape
    x_end = px_of(tr.x_to) if tr.x_to is not None else (x1 if len(seeds) == 1 else seeds[-1, 0])
    p = seeds[0].copy()
    d = (seeds[1] - seeds[0]) if len(seeds) > 1 else np.array([1.0, 0.0])
    d = d / np.linalg.norm(d)
    # snap the start onto the line (search across, both ways)
    pts, miss, hist = [], 0, [p.copy()]
    first = True
    while p[0] < x_end and miss <= max_miss:
        q = p if first else p + d * step
        n = np.array([-d[1], d[0]])
        hw = tr.band if first else half
        ts = np.arange(-hw, hw + 0.01, 0.5)
        samp, unk = [], []
        for t in ts:
            xx, yy = q + n * t
            xi, yi = int(round(xx)), int(round(yy))
            inside = 0 <= xi < w and 0 <= yi < h and x0 <= xi <= x1 and y0 <= yi <= y1
            samp.append(inside and bool(dark[yi, xi]))
            unk.append(inside and grid is not None and bool(grid[yi, xi]))
        # samples on a grid line: dark only if the known samples on both sides are dark
        known = [i for i in range(len(samp)) if not unk[i]]
        for i in range(len(samp)):
            if unk[i]:
                lo = [k for k in known if k < i]
                hi = [k for k in known if k > i]
                samp[i] = bool(lo and hi and samp[lo[-1]] and samp[hi[0]])
        runs, st = [], None
        for i, v in enumerate(samp):
            if v and st is None:
                st = i
            if not v and st is not None:
                runs.append((ts[st], ts[i - 1])); st = None
        if st is not None:
            runs.append((ts[st], ts[-1]))
        if len(seeds) > 1:
            att = _nearest_on_polyline(q, seeds)
            target = seed_weight * float(np.dot(att - q, n))
        else:
            target = 0.0
        cands = []
        for r0, r1 in runs:
            if r1 - r0 > 1.6 * line_w:
                cands += [r0 + (line_w - 1) / 2, r1 - (line_w - 1) / 2]
            else:
                cands.append((r0 + r1) / 2)
        if not cands:
            if first:  # the line may start a little after the first seed
                p = p + d * step
                miss += 1
                if miss > max_miss:
                    raise ValueError(f"trace {tr.col}: no line near the first seed")
                continue
            p = q
            miss += 1
            continue
        t = min(cands, key=lambda v: abs(v - target))
        newp = q + n * t
        if first:
            miss = 0
        first = False
        miss = 0
        pts.append(newp.copy())
        hist.append(newp.copy())
        back = hist[-5] if len(hist) >= 5 else hist[0]
        nd = newp - back
        if np.linalg.norm(nd) > 1e-6:
            nd = nd / np.linalg.norm(nd)
            d = 0.5 * d + 0.5 * nd
            d = d / np.linalg.norm(d)
        p = newp
    pts = np.array(pts, float)
    if len(pts):
        pts = pts[(pts[:, 0] >= seeds[0, 0] - 1) & (pts[:, 0] <= x_end)]
    return pts


@dataclass
class RasterPlot:
    """One plot that is an embedded image.

    xref: image xref in the PDF. box: plot frame in image pixels.
    xcal / ycal: [(pixel, value)] from grid lines (log10 fitted if *log).
    """

    out: str
    page: int
    xref: int
    box: tuple
    xcal: list
    ycal: list
    xlog: bool
    ylog: bool
    traces: list
    header: list
    xfmt: str
    yfmt: str
    xround: int
    x_grid: tuple | None = None  # (start, stop, step) linear, or per-decade count if x_log_steps
    x_log_steps: int = 0
    line_w: float = 3.0
    dark_thr: float = 0.55
    grid_frac: float = 0.9
    max_gap: float | None = None
    max_jump: float = 4.0
    seed_weight: float = 0.3
    yscale: float = 1.0  # multiply values before writing (sigma D -> x1000)
    method: str = "column"  # "arc" (trace_arc) or "column" (trace_curve)
    half: float = 6.0  # arc: half length of the perpendicular search
    max_miss: int = 20  # arc: steps without a line before the trace stops


def run_raster(doc, plot, overlay_dir, stock):
    rgb, rect = page_image(doc, plot.page, plot.xref)
    gray = rgb.mean(axis=2)
    dark = gray < plot.dark_thr
    rows, cols = find_grid(dark, plot.box, plot.grid_frac)
    masked_cols = set()
    for c in cols:
        masked_cols.update(range(c - 1, c + 2))
    masked_rows = set()
    for r in rows:
        masked_rows.update(range(r - 1, r + 2))
    ax = Axis.from_pairs(plot.xcal, plot.xlog)
    ay = Axis.from_pairs(plot.ycal, plot.ylog)
    print(f"  {plot.out}: raster {rgb.shape[1]}x{rgb.shape[0]} px, x cal resid {ax.resid:.2g}, y cal resid {ay.resid:.2g}, "
          f"grid rows {len(rows)} cols {len(cols)}")
    px_of = lambda v: float(ax.inv(v))
    py_of = lambda v: float(ay.inv(v))
    curves = {}
    grid = np.zeros_like(dark)
    for r in rows:
        grid[max(0, r - 1):r + 2, :] = True
    for c in cols:
        grid[:, max(0, c - 1):c + 2] = True
    base_dark = dark
    for tr in plot.traces:
        if tr.color is not None:
            dark = np.linalg.norm(rgb - np.array(tr.color), axis=2) < tr.color_tol
        else:
            dark = base_dark
        if (tr.method or plot.method) == "arc":
            # seeds may be split into pieces (a list of seed lists) to step over
            # junctions where curves touch; the pieces are traced separately
            pieces = tr.seeds if isinstance(tr.seeds[0][0], (list, tuple)) else [tr.seeds]
            parts = []
            for piece in pieces:
                sub = Trace(tr.col, list(piece), tr.band, None, None, tr.px, tr.method, tr.color, tr.color_tol)
                if piece is pieces[-1]:
                    sub.x_to = tr.x_to
                parts.append(trace_arc(dark, px_of, py_of, sub, plot.line_w, plot.box, half=plot.half,
                                       seed_weight=plot.seed_weight, grid=grid, max_miss=plot.max_miss))
            pts = np.vstack([q for q in parts if len(q)])
        else:
            pts = trace_curve(dark, masked_cols, masked_rows, px_of, py_of, tr, plot.line_w, plot.box, plot.max_jump, plot.seed_weight)
        if len(pts) == 0:
            print(f"    warning: nothing traced for {tr.col}")
            continue
        xy = np.column_stack([ax(pts[:, 0]), ay(pts[:, 1])])
        if tr.col in curves:  # several traces may build one curve (e.g. arc + column pieces)
            xy = np.vstack([curves[tr.col], xy])
        xy = xy[np.argsort(xy[:, 0], kind="stable")]
        curves[tr.col] = xy
        print(f"    {tr.col}: {len(pts)} columns, x {xy[0, 0]:.4g} .. {xy[-1, 0]:.4g}")
    if plot.x_log_steps:
        lo = min(c[0, 0] for c in curves.values()); hi = max(c[-1, 0] for c in curves.values())
        k = np.arange(math.ceil(math.log10(lo) * plot.x_log_steps), math.floor(math.log10(hi) * plot.x_log_steps) + 1)
        xs = np.round(10.0 ** (k / plot.x_log_steps), plot.xround)
        xs = np.unique(np.concatenate([xs, [round(lo, plot.xround), round(hi, plot.xround)]]))
    else:
        a, b, st = plot.x_grid
        xs = np.round(np.arange(a, b + st / 2, st), plot.xround)
    tol = 0.51 * 10.0**-plot.xround
    cols_out = [eval_on(curves[c], xs, tol, plot.max_gap) if c in curves else np.full(len(xs), np.nan)
                for c in plot.header[1:]]
    write_csv(os.path.join(REPO_DIGITIZED, stock, plot.out), plot.header, xs,
              [c * plot.yscale for c in cols_out], plot.xfmt, plot.yfmt)
    if overlay_dir:
        raster_overlay(rgb, plot, ax, ay, xs, cols_out, curves,
                       os.path.join(overlay_dir, f"{stock}_{plot.out[:-4]}.png"))


def raster_overlay(rgb, plot, ax, ay, xs, cols, curves, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = rgb.shape[:2]
    sc = 2
    fig = plt.figure(figsize=(w * sc / 100, h * sc / 100), dpi=100)
    a = fig.add_axes([0, 0, 1, 1])
    a.imshow(rgb, alpha=0.55, extent=(-0.5, w - 0.5, h - 0.5, -0.5))
    colors = {"B": "blue", "G": "green", "R": "red", "Y": "goldenrod", "M": "magenta", "C": "cyan",
              "D": "black", "S": "black", "midscale": "black", "dmin": "orange"}
    for name, c in zip(plot.header[1:], cols):
        ok = ~np.isnan(c)
        a.plot(ax.inv(xs[ok]), ay.inv(c[ok]), ".", ms=max(3, w / 200), color=colors.get(name, "purple"))
    a.set_xlim(-0.5, w - 0.5); a.set_ylim(h - 0.5, -0.5)
    a.set_axis_off()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


# Spec tables per stock are appended below this line.
PDFS: dict[str, str] = {}
SPECS: dict[str, list] = {}


def k_curves(page, frame, b, g, r, out="curves.csv", **kw):
    # Bezier-drawn curves have few vertices; sample the flattened path densely
    kw.setdefault("x_grid", (-5.0, 3.0, 0.05))
    return Plot(out, page, frame, False, False, {"B": b, "G": g, "R": r}, ["log_h", "B", "G", "R"],
                3, "{:.3f}", "{:.3f}", **kw)


def k_sens(page, frame, b, g, r, **kw):
    kw.setdefault("x_tol", 1.0)
    kw.setdefault("x_grid", None)
    return Plot("sensitivity.csv", page, frame, False, False, {"B": b, "G": g, "R": r}, ["nm", "B", "G", "R"],
                1, "{:.1f}", "{:.3f}", **kw)


def k_dye(page, frame, cols, **kw):
    kw.setdefault("x_tol", 1.0)
    return Plot("dye.csv", page, frame, False, False, cols, ["nm", *cols], 1, "{:.1f}", "{:.3f}", **kw)


def k_mtf(page, frame, b, g, r, **kw):
    kw.setdefault("x_log_steps", 20)
    return Plot("mtf.csv", page, frame, True, True, {"B": b, "G": g, "R": r}, ["cpmm", "B", "G", "R"],
                2, "{:.2f}", "{:.1f}", **kw)


PDFS["kodak_portra_400"] = "portra400.pdf"
SPECS["kodak_portra_400"] = [
    k_curves(4, (81.2, 102.9, 265.6, 287.4), 36, 37, 38),
    k_sens(4, (76.2, 343.1, 276.7, 494.6), 53, 55, 54, x_grid=(250, 750, 2)),
    k_dye(4, (357.1, 103.7, 541.8, 288.1), {"midscale": 68, "dmin": 69}, x_grid=(400, 700, 2)),
    k_mtf(4, (348.4, 345.4, 551.7, 511.2), 114, 115, 116),
]

PDFS["kodak_portra_160"] = "portra160.pdf"
SPECS["kodak_portra_160"] = [
    k_curves(4, (81.4, 102.1, 266.0, 286.6), 33, 34, 35),
    k_sens(4, (73.8, 348.0, 274.2, 499.6), 50, 51, 52, x_grid=(250, 750, 2)),
    k_dye(4, (355.1, 101.2, 539.5, 285.5), {"midscale": 65, "dmin": 66}, x_grid=(400, 700, 2)),
    k_mtf(4, (349.0, 350.4, 551.4, 503.5), 109, 110, 111),
]

PDFS["kodak_ektar_100"] = "ektar100.pdf"
SPECS["kodak_ektar_100"] = [
    k_curves(4, (81.2, 107.9, 265.7, 292.4), 33, 34, 35),
    k_sens(4, (74.2, 356.6, 274.7, 508.0), 49, 50, 51, x_grid=(250, 750, 2)),
    k_dye(4, (357.5, 106.0, 541.8, 290.4), {"midscale": 67, "dmin": 68}, x_grid=(400, 700, 2)),
    k_mtf(4, (347.6, 358.2, 550.1, 511.2), 111, 112, 113),
]

# EI 800 plot: the printed x labels "-2.0" and "-3.0" are swapped on the
# sheet; the ticks are evenly spaced, so the axis is set from the ticks.
PDFS["kodak_portra_800"] = "portra800.pdf"
SPECS["kodak_portra_800"] = [
    k_curves(4, (81.6, 74.5, 266.2, 258.9), 11, 12, 13,
             xpairs=((81.6, -4.0), (118.5, -3.0), (155.5, -2.0), (192.3, -1.0), (229.3, 0.0), (266.2, 1.0))),
    k_curves(4, (81.1, 314.1, 265.6, 498.5), 23, 24, 25, out="curves_push1.csv"),
    k_curves(4, (357.6, 71.0, 542.2, 255.5), 38, 39, 40, out="curves_push2.csv"),
    k_sens(4, (350.2, 313.7, 550.9, 465.4), 55, 56, 57, x_grid=(250, 750, 2)),
    k_dye(5, (81.1, 101.8, 265.4, 286.1), {"midscale": 36, "dmin": 35}, x_grid=(400, 700, 2)),
    k_mtf(5, (71.6, 345.7, 274.1, 498.7), 79, 80, 81),
]

PDFS["kodak_ektachrome_e100"] = "e100.pdf"
SPECS["kodak_ektachrome_e100"] = [
    k_mtf(3, (357.6, 126.7, 560.1, 279.7), 47, 48, 49),
    k_curves(3, (368.7, 358.6, 553.9, 543.0), 66, 65, 64),
    k_sens(4, (74.3, 107.0, 274.9, 258.5), 40, 39, 41, x_grid=(250, 750, 2)),
    k_dye(4, (70.6, 349.7, 271.1, 501.1), {"Y": [73, 74], "M": 76, "C": 77, "midscale": 78}, x_grid=(400, 700, 2)),
]

# Gold 200: the x tick labels print the minus signs as separate strokes, so the
# axis is set from the ticks. The spectral-sensitivity curves are drawn as
# one short drawing per 10 nm; the index ranges below chain them. The cyan
# layer has a separate blue lobe (390-470 nm, drawings 101-108) that meets
# the 0.0 floor; the gap to the main red lobe (from 485 nm) is left empty.
# The Kodak Alaris E-7022 print of 06-23 (E7022_Gold_tech_sheet.pdf) has the
# same p4 drawings at index +3 (curves 36-38, sensitivity 68-132, dye 138/139);
# its tables agree with these within 0.001 (see meta.json notes).
PDFS["kodak_gold_200"] = "gold200_maco.pdf"
SPECS["kodak_gold_200"] = [
    k_curves(4, (81.7, 71.9, 266.2, 256.4), 33, 34, 35,
             xpairs=((81.7, -3.0), (127.8, -2.0), (173.9, -1.0), (220.1, 0.0), (266.2, 1.0))),
    k_sens(4, (74.9, 317.9, 275.4, 469.4), list(range(65, 79)), list(range(79, 101)), list(range(101, 130)),
           x_grid=(250, 750, 2), max_gap=6.0),
    k_dye(4, (357.1, 55.4, 541.4, 239.7), {"midscale": 135, "dmin": 136}, x_grid=(400, 700, 2)),
]

PDFS["kodak_ultramax_400"] = "ultramax400.pdf"
SPECS["kodak_ultramax_400"] = [
    k_curves(4, (81.1, 112.7, 265.9, 297.4), 33, 34, 35),
    k_sens(4, (76.6, 371.0, 277.6, 522.6), 50, 51, 52, x_grid=(250, 750, 2)),
    k_dye(4, (357.2, 113.0, 541.5, 297.2), {"midscale": 66, "dmin": 65}, x_grid=(400, 700, 2)),
]

# Portra 400NC / 400VC (E-4040, 2006): p10 / p11. The three characteristic
# curves are sub-paths of one drawing. Spectral sensitivity (same figure
# E4040G on both pages) is drawn in pieces: yellow 13.0+14.0, magenta 14.1+15.0
# (blue plateau, then main lobe), cyan 15.1+16+17. MTF: G is 30.1+31.0 on p10.
PDFS["kodak_portra_400nc"] = "e4040-Portra-2006.pdf"
SPECS["kodak_portra_400nc"] = [
    k_curves(10, (81.7, 74.1, 266.1, 258.6), "5.0", "5.1", "5.2"),
    k_sens(10, (74.2, 324.8, 274.6, 476.2), ["13.0", "14.0"], ["14.1", "15.0"], ["15.1", 16, 17], x_grid=(250, 750, 2)),
    k_dye(10, (357.6, 73.4, 541.9, 258.4), {"midscale": 25, "dmin": 26}, x_grid=(400, 700, 2)),
    k_mtf(10, (348.8, 322.9, 551.3, 487.9), "30.0", ["30.1", "31.0"], "31.1"),
]
PDFS["kodak_portra_400vc"] = "e4040-Portra-2006.pdf"
SPECS["kodak_portra_400vc"] = [
    k_curves(11, (94.7, 75.3, 279.2, 259.9), "5.0", "5.1", "5.2"),
    k_sens(11, (86.2, 324.8, 286.6, 476.2), ["13.0", "14.0"], ["14.1", "15.0"], ["15.1", 16, 17], x_grid=(250, 750, 2)),
    k_dye(11, (369.6, 75.4, 553.9, 259.7), {"midscale": 24, "dmin": 25}, x_grid=(400, 700, 2)),
    k_mtf(11, (360.8, 321.9, 563.3, 485.5), "29.0", ["29.1", "30.0"], "30.1"),
]


def r_mtf(page, xref, box, xcal, ycal, traces, **kw):
    kw.setdefault("x_log_steps", 20)
    return RasterPlot("mtf.csv", page, xref, box, xcal, ycal, True, True, traces, ["cpmm", "B", "G", "R"],
                      "{:.2f}", "{:.1f}", 2, **kw)


PDFS["kodak_vision3_500t_5219"] = "v500t.pdf"
SPECS["kodak_vision3_500t_5219"] = [
    r_mtf(3, 10, (102, 78, 723, 548), [(101.5, 1), (325.0, 10), (549.0, 100), (723.0, 600)],
          [(78.0, 200), (140.0, 100), (343.5, 10), (548.0, 1)],
          [Trace("R", [(2.5, 104), (10, 107), (20, 107), (50, 58), (80, 38)]),
           Trace("G", [(2.5, 104), (10, 106), (20, 104), (50, 46), (80, 30)]),
           Trace("B", [(2.5, 103), (8, 104), (10, 100), (20, 80), (50, 33), (80, 16)])]),
]


def r_rms(page, xref, box, xcal, ycal, traces, **kw):
    kw.setdefault("x_grid", (0.0, 5.0, 0.05))
    kw.setdefault("line_w", 3.0)
    kw.setdefault("max_gap", 0.25)
    kw.setdefault("yscale", 1000.0)
    return RasterPlot("rms.csv", page, xref, box, xcal, ycal, False, True, traces, ["x", "B", "G", "R"],
                      "{:.2f}", "{:.2f}", 2, **kw)


def r_dens(out, page, xref, box, xcal, ycal, traces, **kw):
    kw.setdefault("x_grid", (0.0, 5.0, 0.05))
    kw.setdefault("max_jump", 2.5)
    kw.setdefault("max_gap", 0.12)
    return RasterPlot(out, page, xref, box, xcal, ycal, False, False, traces, ["log_h", "B", "G", "R"],
                      "{:.2f}", "{:.3f}", 2, **kw)


SPECS["kodak_vision3_500t_5219"] += [
    r_rms(3, 8, (61, 60, 507, 506), [(60.5, 0.0), (507.5, 5.0)],
          [(225.5, 0.1), (267.5, 0.05), (299, 0.03), (323.5, 0.02), (365.5, 0.01), (408.5, 0.005), (464, 0.002), (506.5, 0.001)],
          [Trace("B", [(60, 305), (120, 304), (185, 296), (240, 320), (270, 325), (300, 326), (350, 323), (395, 324), (440, 340), (505, 363)], px=True, band=8),
           Trace("G", [(60, 385), (120, 383), (160, 368), (195, 345), (240, 372), (290, 387), (370, 377), (505, 399)], px=True, band=8),
           Trace("R", [(60, 403), (120, 402), (160, 392), (195, 362), (240, 383), (290, 397), (340, 392), (400, 397), (480, 407), (505, 402)], px=True, band=8)]),
    r_dens("curves_granularity.csv", 3, 8, (61, 60, 507, 506), [(60.5, 0.0), (507.5, 5.0)], [(506.5, 0.0), (59.5, 3.0)],
           [Trace("B", [(60, 373), (150, 368), (190, 345), (250, 280), (400, 130), (505, 66)], px=True, band=14),
            Trace("G", [(60, 417), (150, 414), (210, 362), (303, 280), (420, 139), (505, 104)], px=True, band=14),
            Trace("R", [(60, 476), (150, 472), (203, 440), (260, 390), (383, 280), (450, 235), (505, 208)], px=True, band=14)]),
]

# Sensitometric curves (p3): the top axis ticks are unevenly placed in the
# image (-2.0 is 6 px left, 0.0 is 4 px right of a linear scale), so the axis
# is set from the two ends of the frame (-4.0, 1.0). See meta.json notes.
SPECS["kodak_vision3_500t_5219"] += [
    r_dens("curves.csv", 3, 9, (86, 102, 651, 667), [(85.0, -4.0), (651.5, 1.0)],
           [(667.5, 0.0), (479.5, 1.0), (290.5, 2.0), (101.5, 3.0)],
           [Trace("B", [(88, 509)], px=True, band=6), Trace("G", [(88, 558)], px=True, band=6),
            Trace("R", [(88, 632)], px=True, band=6)], x_grid=(-4.0, 1.0, 0.05)),
]


def r_sens(page, xref, box, xcal, ycal, traces, **kw):
    kw.setdefault("x_grid", (250, 750, 2))
    kw.setdefault("method", "arc")
    kw.setdefault("grid_frac", 0.3)
    kw.setdefault("max_jump", 6.0)
    kw.setdefault("max_gap", 8.0)
    return RasterPlot("sensitivity.csv", page, xref, box, xcal, ycal, False, False, traces, ["nm", "B", "G", "R"],
                      "{:.1f}", "{:.3f}", 1, **kw)


def r_dye(page, xref, box, xcal, ycal, traces, cols, **kw):
    kw.setdefault("x_grid", (350, 750, 2))
    kw.setdefault("method", "arc")
    kw.setdefault("grid_frac", 0.3)
    kw.setdefault("max_jump", 6.0)
    kw.setdefault("max_gap", 8.0)
    return RasterPlot("dye.csv", page, xref, box, xcal, ycal, False, False, traces, ["nm", *cols],
                      "{:.1f}", "{:.3f}", 1, **kw)


SPECS["kodak_vision3_500t_5219"] += [
    r_sens(4, 17, (111, 76, 750, 558), [(110.0, 250), (430.5, 500), (751.0, 750)],
           [(559.0, 0.0), (438.0, 1.0), (317.5, 2.0), (196.0, 3.0), (75.0, 4.0)],
           [Trace("B", [(264, 250), (285, 200), (309, 172), (330, 175), (385, 185), (395, 190), (405, 212), (417.5, 245), (427.5, 270),
                        (432.5, 287.5), (437.5, 310), (447.5, 345), (457.5, 400), (465, 445), (468.5, 470)], px=True),
            Trace("G", [(367.5, 432.5), (387.5, 415), (405, 355), (420, 305), (432.5, 282.5), (457.5, 255), (495, 220), (520, 242.5),
                        (532.5, 260), (540, 300), (545, 335), (552.5, 400), (558, 466)], px=True),
            Trace("R", [[(444, 485), (460, 471), (466, 468)], [(470, 469), (480, 476), (490, 484)], [(492, 483), (502.5, 465), (512.5, 425), (532.5, 365), (542.5, 330), (550, 310),
                        (570, 285), (590, 262.5), (610, 270), (630, 260), (645, 292.5), (658.5, 352.5)]], px=True)], seed_weight=0.6),
]


def crop_seeds(pts, ox, oy, k=2.0):
    """Seeds read on a zoomed crop (origin ox, oy, zoom k) -> image pixels."""
    return [(ox + x / k, oy + y / k) for x, y in pts]


SPECS["kodak_vision3_500t_5219"] += [
    r_dye(4, 16, (97, 80, 661, 644), [(96.0, 400), (662.0, 800)], [(79.0, 1.8), (645.0, -0.2)],
          [Trace("Y", [crop_seeds([(15, 750), (60, 600), (100, 500), (145, 460), (190, 520), (230, 620), (280, 790), (350, 900),
                                   (420, 960), (500, 1000), (600, 1020), (680, 1025)], 90, 75),
                        crop_seeds([(690, 1027), (900, 1030), (1140, 1025)], 90, 75)], px=True),
           Trace("M", crop_seeds([(15, 1040), (80, 1040), (100, 1035), (140, 1050), (180, 1020), (230, 930), (280, 790), (330, 620),
                                  (380, 490), (410, 460), (450, 500), (500, 670), (540, 800), (580, 910), (640, 970), (720, 990),
                                  (1140, 1020)], 90, 75), px=True),
           Trace("C", [crop_seeds([(15, 910), (80, 970), (160, 1012), (176, 1018)], 90, 75),
                       crop_seeds([(190, 1020), (250, 1018), (300, 1010), (350, 995), (420, 965), (480, 920), (528, 858)], 90, 75),
                       crop_seeds([(565, 790), (620, 700), (700, 560), (760, 480), (810, 460), (860, 480), (905, 560)], 90, 75),
                       crop_seeds([(950, 615), (990, 680), (1060, 800), (1140, 915)], 90, 75)], px=True),
           Trace("midscale", crop_seeds([(15, 400), (60, 230), (120, 95), (150, 100), (200, 190), (240, 240), (275, 250), (330, 210),
                                         (370, 235), (400, 230), (420, 290), (480, 430), (540, 560), (590, 595), (640, 560),
                                         (700, 560), (760, 525), (810, 505), (860, 520), (920, 600), (1000, 760), (1080, 870),
                                         (1140, 925)], 90, 75), px=True),
           Trace("dmin", [crop_seeds([(15, 690), (60, 610), (130, 535), (200, 570), (260, 615), (300, 620), (320, 615)], 90, 75),
                          crop_seeds([(342, 640), (380, 710), (450, 730), (500, 720), (530, 770)], 90, 75),
                          crop_seeds([(590, 880), (620, 890), (700, 940), (900, 960), (1110, 985)], 90, 75)], px=True)],
          ["Y", "M", "C", "midscale", "dmin"], seed_weight=0.6, x_grid=(400, 800, 2), grid_frac=0.9),
]


PDFS["kodak_vision3_50d_5203"] = "v50d.pdf"
SPECS["kodak_vision3_50d_5203"] = [
    r_mtf(3, 12, (113, 76, 705, 523), [(112.5, 1), (321.0, 10), (592.0, 200), (706.0, 700)],
          [(76.0, 200), (135.0, 100), (329.0, 10), (524.0, 1)],
          [Trace("B", [(200, 132), (300, 137.5), (350, 146), (380, 160), (400, 170), (420, 182), (450, 203), (480, 225), (495, 240), (510, 260)], px=True, band=8),
           Trace("G", [(200, 131), (345, 132), (380, 142), (400, 150), (420, 163), (440, 178), (460, 198), (480, 228), (495, 252), (510, 282)], px=True, band=8),
           Trace("R", [(200, 131), (350, 134), (380, 143), (390, 148), (410, 165), (425, 183), (450, 212), (465, 232), (490, 280), (507.5, 320)], px=True, band=8)], method="arc", seed_weight=0.6, grid_frac=0.5),
]


# 50D granularity: the G and R grain curves lie on top of each other from
# log rel. exposure 0 to ~3.0; there both columns get the same traced line.
_G50 = [(64, 452), (90, 449), (105, 443), (125, 443), (140, 425), (150, 400), (170, 378), (185, 382), (205, 393), (230, 400),
        (260, 400), (300, 402), (330, 400)]
SPECS["kodak_vision3_50d_5203"] += [
    r_rms(3, 10, (64, 51, 505, 493), [(63.0, 0.0), (505.5, 5.0)],
          [(214.5, 0.1), (257.0, 0.05), (287.5, 0.03), (312.0, 0.02), (353.5, 0.01), (395.5, 0.005), (451.0, 0.002), (493.0, 0.001)],
          [Trace("B", [(64, 418), (90, 413), (110, 404), (125, 390), (140, 360), (150, 346), (160, 341.5), (175, 346), (195, 359),
                       (215, 353), (235, 351), (260, 356), (280, 360), (305, 363), (330, 361.5), (360, 364), (380, 368), (400, 377),
                       (430, 383), (460, 388), (480, 401), (505, 399)], px=True, band=6),
           Trace("G", _G50 + [(360, 397), (380, 398), (400, 401), (420, 410), (440, 414), (460, 413), (480, 415), (505, 425)], px=True, band=8),
           Trace("R", _G50 + [(360, 410), (400, 424), (430, 430), (460, 433), (480, 440), (505, 438)], px=True, band=8)],
          line_w=5.0),
    r_dens("curves_granularity.csv", 3, 10, (64, 51, 505, 493), [(63.0, 0.0), (505.5, 5.0)], [(493.5, 0.0), (50.5, 3.0)],
           [Trace("B", [(64, 360), (120, 357.5), (150, 340), (210, 307.5), (260, 260), (320, 187.5), (360, 155), (410, 115),
                        (460, 80), (505, 69)], px=True, band=10),
            Trace("G", [(64, 401), (150, 400), (175, 380), (235, 330), (285, 275), (335, 215), (385, 165), (435, 125), (505, 105)],
                  px=True, band=10),
            Trace("R", [(64, 466), (145, 465), (180, 447.5), (235, 395), (280, 355), (340, 295), (390, 250), (440, 215),
                        (505, 199)], px=True, band=10)], line_w=2.0, dark_thr=0.75),
]


# 50D sensitometric plot: top axis printed with only three labels (-3.03,
# -0.515, 2.006) at the frame ends and the centre tick; the red curve is dotted.
SPECS["kodak_vision3_50d_5203"] += [
    r_dens("curves.csv", 3, 11, (111, 93, 650, 632), [(110.0, -3.03), (380.5, -0.515), (651.0, 2.006)],
           [(632.5, 0.0), (450.5, 1.0), (268.5, 2.0), (92.0, 3.0)],
           [Trace("B", [(112, 479)], px=True, band=6), Trace("G", [(112, 528)], px=True, band=6),
            Trace("R", [(112, 600)], px=True, band=6)], x_grid=(-3.03, 2.0, 0.05), max_gap=0.15),
]


# 50D spectral sensitivity: the printed y labels 3.0 / 2.0 / 1.0 / 0.0 are
# shifted down by ~0.8 against the grid lines (4.0 sits on the frame top, 0.0
# below the frame). The grid lines are evenly spaced 111 px with 4.0 at the
# top frame, so the grid is taken as 4, 3, 2, 1, 0 (see meta.json notes).
SPECS["kodak_vision3_50d_5203"] += [
    r_sens(4, 19, (127, 56, 713, 498), [(126.0, 250), (420.0, 500), (714.0, 750)],
           [(55.0, 4.0), (165.0, 3.0), (276.0, 2.0), (387.0, 1.0), (498.5, 0.0)],
           [Trace("B", [[(258, 481), (280, 420), (297, 340), (303, 330), (320, 330), (345, 322), (360, 323), (372, 310), (380, 297)],
                        [(384, 300), (390, 320), (395, 360), (400, 420), (405, 460), (417, 497)]], px=True),
            Trace("G", [(394, 497), (400, 450), (405, 425), (415, 400), (430, 385), (445, 368), (460, 350), (470, 335), (481, 322),
                        (490, 337), (500, 350), (510, 365), (515, 385), (520, 430), (526, 497)], px=True),
            Trace("R", [(505, 497), (512, 455), (518, 420), (525, 395), (535, 375), (545, 360), (555, 355), (565, 350), (575, 340),
                        (585, 330), (593, 325), (600, 330), (608, 340), (615, 400), (620, 450), (627, 497)], px=True)],
           seed_weight=0.9),
]


SPECS["kodak_vision3_50d_5203"] += [
    r_dye(4, 18, (108, 147, 643, 682), [(105.0, 400), (240.0, 500), (375.0, 600), (510.5, 700), (645.5, 800)],
          [(144.0, 1.8), (252.0, 1.4), (360.5, 1.0), (468.5, 0.6), (576.5, 0.2), (630.5, 0.0), (684.5, -0.2)],
          [Trace("Y", [crop_seeds([(30, 640), (60, 560), (100, 470), (140, 440), (180, 490), (220, 620), (262, 760), (320, 870),
                                   (360, 925)], 100, 140),
                        crop_seeds([(420, 955), (500, 966), (700, 968), (980, 977)], 100, 140)], px=True),
           Trace("M", crop_seeds([(5, 982), (140, 982), (170, 970), (200, 935), (230, 860), (262, 760), (320, 560), (385, 440),
                                  (430, 500), (470, 640), (520, 800), (560, 870), (600, 905), (700, 945), (980, 970)], 100, 140), px=True),
           Trace("C", crop_seeds([(5, 855), (100, 920), (200, 955), (270, 962), (350, 950), (450, 890), (520, 810), (560, 730),
                                  (600, 650), (700, 500), (780, 440), (880, 540), (980, 735)], 100, 140), px=True),
           Trace("midscale", crop_seeds([(5, 355), (30, 330), (70, 230), (125, 140), (160, 155), (220, 240), (250, 300), (280, 322),
                                         (310, 300), (380, 285), (420, 300), (470, 400), (520, 540), (560, 630), (580, 640),
                                         (620, 610), (700, 550), (780, 515), (850, 550), (980, 745)], 100, 140), px=True),
           Trace("dmin", crop_seeds([(8, 610), (20, 600), (40, 580), (62, 550), (90, 528), (120, 520), (160, 532), (200, 560),
                                     (240, 600), (290, 640), (350, 680), (450, 685), (490, 710), (510, 760), (535, 830), (570, 880),
                                     (620, 905), (800, 905), (960, 915)], 100, 140), px=True, band=6, method="column")],
          ["Y", "M", "C", "midscale", "dmin"], seed_weight=0.8, x_grid=(400, 800, 2), grid_frac=0.9),
]


PDFS["kodak_vision3_250d_5207"] = "v250d.pdf"
SPECS["kodak_vision3_250d_5207"] = [
    r_mtf(3, 10, (95, 73, 686, 520), [(94.0, 1), (307.0, 10), (521.0, 100), (687.0, 600)],
          [(72.0, 200), (131.0, 100), (326.0, 10), (521.0, 1)],
          [Trace("B", [(180, 128), (300, 127), (370, 128), (400, 140), (440, 160), (460, 173), (480, 195), (497, 212)], px=True, band=8),
           Trace("G", [[(180, 129), (310, 130), (370, 135), (400, 150)], [(425, 167), (430, 170), (455, 188), (480, 203), (497, 215)]],
                 px=True, band=8),
           Trace("R", [(180, 129), (300, 130), (340, 140), (370, 158), (400, 175), (430, 200), (455, 232), (475, 258), (497, 284)],
                 px=True, band=8)], method="arc", seed_weight=0.8, grid_frac=0.5, max_miss=80, half=10.0),
]


# 250D granularity: dashed grain curves; the B grain curve lies on the B
# density curve from log rel. exposure 0 to ~0.7.
SPECS["kodak_vision3_250d_5207"] += [
    r_rms(3, 8, (63, 62, 505, 505), [(62.0, 0.0), (506.0, 5.0)],
          [(226.0, 0.1), (268.0, 0.05), (299.0, 0.03), (323.5, 0.02), (365.5, 0.01), (408.0, 0.005), (463.0, 0.002), (505.5, 0.001)],
          [Trace("B", [(64, 356), (120, 355), (143, 341.7), (173, 335), (203, 338), (220, 341.7), (240, 350), (267, 352.7), (307, 350),
                       (333, 345.7), (367, 351.7), (427, 363), (473, 376.7), (504, 394)], px=True, band=5),
           Trace("G", [(64, 398), (90, 397), (110, 400), (130, 401), (150, 390), (170, 375), (200, 361), (220, 375), (260, 386.7),
                       (293, 395), (327, 393), (370, 387), (427, 395), (477, 403), (504, 411)], px=True, band=5),
           Trace("R", [(64, 408), (100, 407), (130, 404), (155, 392), (190, 363), (210, 372), (233, 378), (277, 392), (327, 402),
                       (370, 403), (393, 410), (443, 415), (493, 418), (504, 416)], px=True, band=5)], line_w=3.0),
    r_dens("curves_granularity.csv", 3, 8, (63, 62, 505, 505), [(62.0, 0.0), (506.0, 5.0)], [(505.5, 0.0), (61.5, 3.0)],
           [Trace("B", [(64, 357.5)], px=True, band=6), Trace("G", [(64, 416.7)], px=True, band=6),
            Trace("R", [(64, 471)], px=True, band=6)]),
]


SPECS["kodak_vision3_250d_5207"] += [
    r_dens("curves.csv", 3, 9, (90, 99, 630, 639),
           [(89.5, -3.7), (157.5, -3.1), (225.5, -2.5), (292.5, -1.9), (360.5, -1.3), (427.5, -0.7), (495.5, -0.1), (563.5, 0.5), (630.5, 1.1)],
           [(639.5, 0.0), (459.5, 1.0), (279.5, 2.0), (98.5, 3.0)],
           [Trace("B", [(92, 487.5)], px=True, band=6), Trace("G", [(92, 536)], px=True, band=6),
            Trace("R", [(92, 608.5)], px=True, band=6)], x_grid=(-3.7, 1.1, 0.05)),
]


SPECS["kodak_vision3_250d_5207"] += [
    r_sens(4, 17, (106, 159, 692, 602), [(105.0, 250), (399.0, 500), (693.0, 750)],
           [(158.0, 4.0), (269.0, 3.0), (380.0, 2.0), (491.0, 1.0), (602.5, 0.0)],
           [Trace("B", [[(234, 428), (245, 410), (255, 385), (265, 370), (275, 345), (282, 338), (300, 340), (315, 336), (325, 334),
                         (335, 340), (345, 335), (355, 327)],
                        [(366, 337), (370, 350), (377.5, 380), (382.5, 415), (386, 440), (390, 462), (395, 480), (405, 525),
                         (415, 565), (422.5, 592.5)]], px=True),
            Trace("G", [[(282, 532), (300, 545), (320, 560), (330, 562), (340, 553), (350, 543), (355, 540), (370, 510), (376, 485),
                         (380, 465), (384, 445), (388, 430), (390, 420), (400, 395), (420, 375), (440, 352), (455, 335)],
                        [(460, 335), (470, 345), (485, 360), (493, 375), (500, 420), (505, 470), (510, 520), (515, 565)]], px=True),
            Trace("R", [[(432, 598), (445, 600), (455, 592), (465, 575), (475, 555), (485, 525), (492, 490), (498, 440), (505, 410),
                         (512, 395), (525, 375), (535, 360), (545, 355), (560, 345), (571, 337)],
                        [(580, 337.5), (590, 355), (600, 390), (610, 425), (620, 460), (627.5, 510), (634, 582.5)]], px=True)],
           seed_weight=0.9),
]


SPECS["kodak_vision3_250d_5207"] += [
    r_dye(4, 16, (108, 133, 642, 666), [(105.0, 400), (240.0, 500), (375.0, 600), (510.0, 700), (645.0, 800)],
          [(130.0, 1.8), (238.0, 1.4), (346.0, 1.0), (453.5, 0.6), (561.0, 0.2), (616.5, 0.0), (669.5, -0.2)],
          [Trace("Y", [crop_seeds([(30, 640), (70, 540), (100, 470), (135, 440), (180, 500), (220, 620), (260, 750), (300, 850),
                                   (340, 910)], 100, 125),
                        crop_seeds([(430, 962), (520, 975), (600, 982), (800, 985), (1060, 980)], 100, 125)], px=True),
           Trace("M", crop_seeds([(14, 985), (60, 985), (90, 980), (125, 992), (160, 985), (200, 920), (260, 760), (320, 560),
                                  (385, 440), (440, 520), (480, 640), (520, 780), (570, 880), (620, 920), (800, 948), (1085, 972)],
                                 100, 125), px=True),
           Trace("C", [crop_seeds([(14, 880), (80, 920), (140, 943)], 100, 125),
                       crop_seeds([(190, 958), (240, 965), (300, 962), (360, 945), (420, 910), (480, 850), (505, 815)], 100, 125),
                       crop_seeds([(545, 740), (580, 680), (615, 625)], 100, 125),
                       crop_seeds([(665, 550), (700, 500), (770, 440), (850, 500), (920, 620), (955, 690)], 100, 125),
                       crop_seeds([(1015, 810), (1050, 860), (1088, 905)], 100, 125)], px=True),
           Trace("midscale", crop_seeds([(14, 360), (40, 280), (80, 175), (120, 130), (170, 170), (210, 215), (250, 290), (275, 312),
                                         (300, 290), (330, 295), (380, 305), (420, 350), (480, 450), (530, 580), (570, 630),
                                         (600, 620), (640, 598), (710, 560), (770, 535), (840, 570), (920, 660), (980, 760),
                                         (1050, 850), (1088, 905)], 100, 125), px=True),
           Trace("dmin", crop_seeds([(14, 615), (40, 560), (80, 515), (120, 500), (160, 520), (220, 545), (260, 600), (290, 615),
                                     (320, 610), (360, 680), (410, 695), (470, 695), (500, 720), (530, 800), (570, 850), (640, 865),
                                     (800, 865), (900, 890), (1070, 925)], 100, 125), px=True, band=6, method="column")],
          ["Y", "M", "C", "midscale", "dmin"], seed_weight=0.8, x_grid=(400, 800, 2), grid_frac=0.9),
]


PDFS["kodak_vision3_200t_5213"] = "v200t.pdf"
SPECS["kodak_vision3_200t_5213"] = [
    r_mtf(3, 10, (112, 91, 731, 560), [(111.0, 1), (334.5, 10), (558.0, 100), (732.0, 600)],
          [(90.5, 200), (152.0, 100), (357.0, 10), (561.0, 1)],
          [Trace("B", [(200, 148), (300, 145), (380, 142), (400, 145), (430, 155), (460, 170), (480, 185), (500, 205), (530, 232)], px=True, band=8),
           Trace("G", [[(200, 148), (300, 147), (380, 144), (400, 148), (420, 155), (440, 165), (465, 183)],
                       [(482, 197), (500, 212), (530, 237)]], px=True, band=8),
           Trace("R", [[(200, 149), (290, 150)],
                       [(305, 153), (320, 154), (335, 151), (350, 149), (365, 149), (380, 152.5), (400, 160), (420, 168), (440, 185),
                        (460, 210), (480, 240), (500, 260), (530, 300)]], px=True, band=3)],
          method="arc", seed_weight=0.8, grid_frac=0.5, max_miss=80, half=8.0),
]


# 200T granularity: only the G and R grain curves are drawn; the "B" label at
# the right has a short stroke but no blue grain curve. G and R overlap below
# log rel. exposure ~1.8.
_G200 = [(71, 407), (100, 407), (125, 406), (140, 400), (155, 390), (170, 370), (185, 352), (200, 341), (212, 341), (225, 348)]
SPECS["kodak_vision3_200t_5213"] += [
    r_rms(3, 8, (71, 42, 504, 475), [(69.5, 0.0), (505.5, 5.0)],
          [(201.0, 0.1), (243.0, 0.05), (273.0, 0.03), (297.5, 0.02), (338.0, 0.01), (393.0, 0.004), (433.5, 0.002), (475.0, 0.001)],
          [Trace("G", _G200 + [(245, 353), (265, 352), (305, 367), (358, 362), (398, 365), (438, 370), (472, 380), (504, 386)], px=True, band=5),
           Trace("R", _G200 + [(242, 363), (282, 369), (312, 379), (365, 377), (392, 375), (432, 381), (482, 384), (504, 386)], px=True, band=5)],
          line_w=5.0),
    r_dens("curves_granularity.csv", 3, 8, (71, 42, 504, 475), [(69.5, 0.0), (505.5, 5.0)], [(476.5, 0.0), (40.5, 3.0)],
           [Trace("B", [(72, 345.5)], px=True, band=6),
            Trace("G", [(0.03, 0.61), (1.0, 0.62), (1.2, 0.64), (1.5, 0.74), (1.7, 0.88), (2.0, 1.1), (2.5, 1.37), (3.0, 1.65),
                        (3.5, 2.0), (4.0, 2.32), (4.5, 2.53), (4.98, 2.66)], band=8),
            Trace("R", [(0.03, 0.19), (1.0, 0.2), (1.3, 0.25), (1.5, 0.33), (1.8, 0.48), (2.0, 0.6), (2.5, 0.88), (3.0, 1.12),
                        (3.5, 1.38), (4.0, 1.7), (4.5, 1.92), (4.98, 2.05)], band=8)], line_w=2.0, dark_thr=0.75),
]


# 200T sensitometric plot: top axis prints -3.684 (left frame), -1.284 (centre)
# and 1.116 (right frame); 4.8 log H over 16 camera stops.
SPECS["kodak_vision3_200t_5213"] += [
    r_dens("curves.csv", 3, 9, (110, 99, 672, 661), [(108.0, -3.684), (674.0, 1.116)],
           [(663.0, 0.0), (474.5, 1.0), (286.0, 2.0), (97.0, 3.0)],
           [Trace("B", [(111, 503)], px=True, band=6), Trace("G", [(111, 553.5)], px=True, band=6),
            Trace("R", [(111, 629.5)], px=True, band=6)], x_grid=(-3.65, 1.1, 0.05)),
]


SPECS["kodak_vision3_200t_5213"] += [
    r_sens(4, 17, (106, 54, 720, 517), [(105.0, 250), (413.0, 500), (721.0, 750)],
           [(53.0, 4.0), (169.0, 3.0), (285.0, 2.0), (401.5, 1.0), (518.0, 0.0)],
           [Trace("B", [[(266, 245), (270, 242.5), (290, 205), (300, 207.5), (320, 197.5), (340, 185), (352.5, 195), (365, 195),
                         (374, 189)],
                        [(379, 192), (382.5, 202.5), (390, 235), (397.5, 300), (405, 340), (415, 370), (425, 400), (437.5, 462.5)]], px=True),
            Trace("G", [[(389, 405), (395, 370), (405, 330), (415, 297.5), (435, 270), (455, 255), (474, 230)],
                        [(478, 232), (495, 250), (507.5, 267.5), (517.5, 310), (525, 370), (532.5, 430), (536, 485)]], px=True),
            Trace("R", [[(487.5, 480), (500, 460), (510, 400), (520, 345), (530, 325), (555, 280), (570, 272.5), (595, 262.5)],
                        [(605, 267.5), (612.5, 285), (620, 330), (627.5, 390), (635, 455)]], px=True)],
           seed_weight=0.9),
]


SPECS["kodak_vision3_200t_5213"] += [
    r_dye(4, 16, (119, 67, 682, 631), [(117.5, 400), (188.0, 450), (259.0, 500), (330.0, 550), (400.5, 600), (471.0, 650),
                                        (542.0, 700), (613.0, 750), (683.0, 800)],
          [(66.0, 1.8), (123.0, 1.6), (179.5, 1.4), (236.0, 1.2), (293.0, 1.0), (349.0, 0.8), (406.0, 0.6), (462.5, 0.4),
           (519.0, 0.2), (575.0, 0.0), (632.0, -0.2)],
          [Trace("Y", [crop_seeds([(20, 735), (60, 600), (100, 500), (145, 462), (190, 520), (230, 640), (270, 770), (310, 880),
                                   (350, 960)], 110, 60),
                        crop_seeds([(420, 1010), (500, 1025), (600, 1030), (800, 1030), (1140, 1028)], 110, 60)], px=True),
           Trace("M", [crop_seeds([(40, 1027), (60, 1025), (100, 1012), (140, 1022), (180, 1000), (230, 900), (250, 850), (262, 810)], 110, 60),
                       crop_seeds([(325, 600), (340, 560), (360, 510), (380, 480), (410, 463), (430, 480), (450, 530), (470, 600),
                                   (490, 680), (510, 760), (530, 820), (560, 880)], 110, 60),
                       crop_seeds([(600, 950), (660, 990), (760, 1012), (900, 1022), (1140, 1028)], 110, 60)], px=True),
           Trace("M", crop_seeds([(262, 810), (275, 770), (290, 720), (305, 670), (318, 625)], 110, 60), px=True, band=5,
                 method="column"),
           Trace("C", [crop_seeds([(20, 910), (80, 960), (140, 990)], 110, 60),
                       crop_seeds([(200, 1008), (260, 1012), (320, 1000), (360, 990)], 110, 60),
                       crop_seeds([(400, 975), (440, 950), (500, 890), (530, 840)], 110, 60),
                       crop_seeds([(565, 780), (600, 720), (640, 640), (670, 600)], 110, 60),
                       crop_seeds([(720, 525), (780, 475), (820, 465), (880, 500), (940, 600), (980, 680)], 110, 60),
                       crop_seeds([(1040, 800), (1100, 885), (1140, 925)], 110, 60)], px=True),
           Trace("midscale", crop_seeds([(20, 390), (60, 230), (100, 150), (135, 130), (170, 150), (220, 200), (260, 270),
                                         (290, 280), (320, 245), (360, 250), (400, 255), (440, 300), (490, 400), (540, 560),
                                         (580, 630), (610, 630), (640, 600), (690, 590), (740, 550), (810, 525), (870, 545),
                                         (940, 630), (1000, 720), (1080, 840), (1140, 930)], 110, 60), px=True),
           Trace("dmin", crop_seeds([(20, 660), (60, 610), (100, 570), (135, 550), (170, 570), (220, 580), (260, 630),
                                     (300, 650), (330, 640), (360, 680), (390, 715), (460, 722), (500, 735), (540, 800),
                                     (580, 880), (620, 905), (660, 908), (720, 940), (850, 942), (1000, 960), (1100, 980)],
                                    110, 60), px=True, band=6, method="column")],
          ["Y", "M", "C", "midscale", "dmin"], seed_weight=0.8, x_grid=(400, 800, 2), grid_frac=0.9),
]


# Fujifilm sheets: the three layer curves of a plot are sub-paths of one
# drawing ("drawing.subpath"). MTF is a single (visual / unspecified layer)
# curve -> column S. Spectral sensitivity is RELATIVE (log, with a 1.0 bar
# instead of an absolute scale): the y axis is calibrated to the bar, so
# values are relative log sensitivity with an arbitrary zero.
def f_curves(page, frame, b, g, r, **kw):
    kw.setdefault("x_grid", (-4.0, 1.0, 0.05))
    return Plot("curves.csv", page, frame, False, False, {"B": b, "G": g, "R": r}, ["log_h", "B", "G", "R"],
                2, "{:.2f}", "{:.3f}", **kw)


def f_mtf(page, frame, d, **kw):
    kw.setdefault("x_log_steps", 20)
    return Plot("mtf.csv", page, frame, True, True, {"S": d}, ["cpmm", "S"], 2, "{:.2f}", "{:.1f}", **kw)


def f_sens(page, frame, b, g, r, xpairs, ypairs, extra=None, **kw):
    cols = {"B": b, "G": g, "R": r}
    hdr = ["nm", "B", "G", "R"]
    if extra:
        cols["C4"] = extra
        hdr.append("C4")
    kw.setdefault("x_grid", (380, 720, 2))
    kw.setdefault("x_tol", 1.0)
    return Plot("sensitivity.csv", page, frame, False, False, cols, hdr, 1, "{:.1f}", "{:.3f}",
                xpairs=xpairs, ypairs=ypairs, **kw)


def f_dye(page, frame, cols, xpairs, ypairs, **kw):
    kw.setdefault("x_grid", (400, 720, 2))
    kw.setdefault("x_tol", 1.0)
    return Plot("dye.csv", page, frame, False, False, cols, ["nm", *cols], 1, "{:.1f}", "{:.3f}",
                xpairs=xpairs, ypairs=ypairs, **kw)


# Pro 400H: all labels are outlined glyphs (no text), so every axis is set
# from the grid lines and the label values read off the render.
# Spectral sensitivity: relative log scale; the "1.0" bar spans the grid
# lines at y=155.83 and 206.96, so y=206.96 is taken as 0.0 (arbitrary zero).
# C4 = the dashed "Cyan Sensitive Layer" (Fuji 4th colour layer).
_P4_LOG_Y = ((374.29, 150), (389.7, 100), (403.54, 70), (415.82, 50), (435.31, 30), (451.58, 20), (477.22, 10),
             (490.51, 7), (503.68, 5), (523.29, 3), (538.91, 2))
PDFS["fujifilm_pro_400h"] = "pro400h.pdf"
SPECS["fujifilm_pro_400h"] = [
    f_curves(8, (78.6, 105.0, 285.5, 249.6), "66.0", "66.1", "66.2",
             xpairs=tuple((78.63 + i * 20.689, -4.0 + 0.5 * i) for i in range(11)),
             ypairs=((249.57, 0.0), (228.73, 0.5), (208.24, 1.0), (187.46, 1.5), (166.67, 2.0), (146.46, 2.5),
                     (125.4, 3.0), (105.04, 3.5))),
    f_sens(8, (336.7, 104.7, 515.7, 258.1), "365.0", "365.1", "365.2",
           ((346.87, 400), (399.32, 500), (451.96, 600), (504.48, 700)), ((206.96, 0.0), (155.83, 1.0)), extra=366),
    f_mtf(8, (85.8, 374.3, 283.9, 538.9), 471,
          xpairs=((85.8, 1), (149.31, 5), (173.96, 10), (199.11, 20), (230.32, 50), (256.04, 100), (283.91, 200)),
          ypairs=_P4_LOG_Y),
    f_dye(8, (334.7, 374.4, 533.9, 538.7), {"midscale": "624.0", "dmin": "624.1"},
          ((334.67, 400), (397.23, 500), (459.76, 600), (522.71, 700)),
          ((538.69, 0.0), (502.17, 0.5), (462.58, 1.0), (424.04, 1.5), (386.04, 2.0))),
]


# Superia X-TRA 400: outlined labels as for Pro 400H; axes from grid lines.
PDFS["fujifilm_superia_xtra_400"] = "xtra400.pdf"
SPECS["fujifilm_superia_xtra_400"] = [
    f_curves(6, (85.1, 104.5, 280.8, 277.5), "40.1", "40.2", "40.0",
             xpairs=((85.07, -4.0), (106.6, -3.5), (128.49, -3.0), (150.65, -2.5), (171.95, -2.0), (193.83, -1.5),
                     (215.42, -1.0), (237.3, -0.5), (258.89, 0.0), (280.8, 0.5)),
             ypairs=tuple((277.5 - i * (277.5 - 104.47) / 8, 0.5 * i) for i in range(9))),
    f_sens(6, (339.1, 104.8, 533.6, 275.6), "48.0", "48.1", "48.2",
           ((350.42, 400), (407.95, 500), (464.9, 600), (521.85, 700)), ((219.07, 0.0), (161.86, 1.0))),
    f_mtf(6, (93.4, 389.5, 270.7, 537.3), 54,
          xpairs=((93.42, 1), (149.03, 5), (171.92, 10), (194.17, 20), (223.24, 50), (246.62, 100), (270.7, 200)),
          ypairs=((389.55, 150), (403.39, 100), (415.34, 70), (426.2, 50), (444.01, 30), (457.9, 20), (480.61, 10),
                  (494.09, 7), (505.28, 5), (523.21, 3), (537.33, 2))),
    f_dye(6, (333.5, 388.4, 538.7, 536.8), {"midscale": "60.0", "dmin": "60.1"},
          ((344.93, 400), (405.3, 500), (465.72, 600), (527.34, 700)),
          ((536.78, 0.0), (507.09, 0.5), (477.73, 1.0), (447.44, 1.5), (418.31, 2.0))),
]


# Pro 160NS (Japanese sheet 163AR109A, 2004/2005): p8. Most labels are
# outlined glyphs; every axis is set from the grid lines. Sensitivity y: the
# 1.0 bar spans the grid lines at 235.29 and 176.41 (0.0 put at 235.29).
# C4 = dashed 4th colour-sensitive layer.
PDFS["fujifilm_pro_160ns"] = "datasheet_pro160ns_01.pdf"
SPECS["fujifilm_pro_160ns"] = [
    f_curves(8, (88.4, 117.7, 287.5, 295.9), "90.0", "90.1", "90.2",
             xpairs=((88.39, -4.0), (110.74, -3.5), (132.93, -3.0), (155.13, -2.5), (177.32, -2.0), (199.51, -1.5),
                     (221.7, -1.0), (243.9, -0.5), (266.09, 0.0)),
             ypairs=((140.61, 3.5), (162.81, 3.0), (185.0, 2.5), (207.2, 2.0), (229.39, 1.5), (251.59, 1.0),
                     (273.78, 0.5))),
    f_sens(8, (332.5, 117.5, 532.8, 294.2), "115.0", "115.1", "115.2",
           ((343.94, 400), (403.26, 500), (461.51, 600), (520.29, 700)), ((235.29, 0.0), (176.41, 1.0)), extra=116),
    f_mtf(8, (87.8, 384.3, 286.2, 548.7), 45,
          xpairs=((87.8, 1), (148.46, 5), (175.09, 10), (200.61, 20), (234.46, 50), (260.23, 100), (286.19, 200)),
          ypairs=((384.34, 150), (399.17, 100), (412.99, 70), (425.8, 50), (445.26, 30), (460.95, 20), (487.12, 10),
                  (501.21, 7), (514.36, 5), (533.11, 3), (548.71, 2))),
    f_dye(8, (332.2, 384.5, 532.1, 548.9), {"midscale": "65.0", "dmin": "65.1"},
          ((332.23, 400), (394.55, 500), (456.98, 600), (519.89, 700)),
          ((548.89, 0.0), (483.53, 1.0), (417.71, 2.0))),
]


# C200: every plot is a set of raster image pieces; the page area is rendered
# at 400 dpi and traced. Axes from the grid lines in the render.
_C200 = lambda x0, y0, x1, y1: ("render", x0, y0, x1, y1, 400)
PDFS["fujifilm_c200"] = "c200.pdf"
SPECS["fujifilm_c200"] = [
    RasterPlot("curves.csv", 6, _C200(55, 110, 282, 316), (156, 44, 1237, 1000),
               [(155.0, -4.0), (273.5, -3.5), (395.5, -3.0), (517.5, -2.5), (635.5, -2.0), (876.5, -1.0), (997.5, -0.5),
                (1116.5, 0.0), (1238.5, 0.5)],
               [(1001.0, 0.0), (883.5, 0.5), (764.5, 1.0), (523.0, 2.0), (403.5, 2.5), (282.5, 3.0), (43.5, 4.0)],
               False, False,
               [Trace("B", [(-3.62, 0.74), (-3.0, 0.78), (-2.6, 0.86), (-2.0, 1.18), (-1.0, 1.85), (0.2, 2.68)], band=10),
                Trace("G", [(-3.62, 0.43), (-2.8, 0.46), (-2.5, 0.57), (-2.0, 0.85), (-1.0, 1.5), (0.35, 2.4)], band=10),
                Trace("R", [(-3.62, 0.14), (-3.0, 0.18), (-2.5, 0.3), (-2.0, 0.52), (-1.0, 1.08), (0.3, 1.9)], band=10)],
               ["log_h", "B", "G", "R"], "{:.2f}", "{:.3f}", 2, x_grid=(-4.0, 0.5, 0.05), line_w=7.0, max_jump=4.0,
               max_gap=0.1),
    RasterPlot("sensitivity.csv", 6, _C200(305, 110, 530, 288), (148, 18, 1235, 972),
               [(211.0, 400), (532.5, 500), (851.5, 600), (1169.5, 700)], [(657.0, 0.0), (336.5, 1.0)], False, False,
               [Trace("B", [[(212, 255), (250, 232), (300, 215), (350, 210), (390, 190), (430, 150), (460, 160), (490, 280),
                             (505, 340)], [(522, 490), (530, 550), (550, 650)]], px=True),
                Trace("G", [[(405, 735), (430, 640), (480, 500), (503, 445)],
                            [(527, 405), (535, 395), (600, 330), (650, 260), (715, 185), (750, 200), (775, 320), (783, 375)],
                            [(800, 500), (810, 595), (830, 710), (845, 740)]], px=True),
                Trace("R", [[(740, 650), (765, 540), (781, 460)],
                            [(800, 380), (820, 340), (860, 275), (975, 247), (1010, 270), (1030, 400), (1070, 630),
                             (1090, 675)]], px=True)],
               ["nm", "B", "G", "R"], "{:.1f}", "{:.3f}", 1, x_grid=(380, 720, 2), line_w=7.0, method="arc", half=12.0,
               seed_weight=0.6, max_gap=8.0, grid_frac=0.3),
    RasterPlot("mtf.csv", 6, _C200(57, 386, 270, 567), (141, 41, 1125, 861),
               [(140.0, 1), (576.5, 10), (700.5, 20), (861.5, 50), (991.5, 100), (1125.5, 200)],
               [(40.0, 150), (117.5, 100), (183.5, 70), (243.5, 50), (343.0, 30), (420.5, 20), (546.5, 10), (621.5, 7),
                (683.5, 5), (783.5, 3), (862.0, 2)], True, True,
               [Trace("S", [(331, 85.5), (450, 86), (600, 95), (700, 115), (825, 185), (870, 220), (925, 280), (993, 388)],
                      px=True, band=12)],
               ["cpmm", "S"], "{:.2f}", "{:.1f}", 2, x_log_steps=20, line_w=7.0, method="arc", half=10.0,
               seed_weight=0.5, grid_frac=0.5),
    RasterPlot("dye.csv", 6, _C200(305, 388, 541, 567), (153, 18, 1292, 841),
               [(216.5, 400), (551.5, 500), (887.0, 600), (1229.5, 700)],
               [(842.0, 0.0), (676.5, 0.5), (513.5, 1.0), (345.5, 1.5), (183.5, 2.0)], False, False,
               [Trace("midscale", [(400, 1.505), (417.5, 1.62), (448, 1.955), (474.8, 1.73), (500.9, 1.52), (527, 1.69),
                                   (553, 1.73), (575, 1.5), (597, 1.15), (608, 1.08), (640.7, 1.37), (684, 1.73),
                                   (703.4, 1.75), (719, 1.69)], band=10, method="arc"),
                Trace("dmin", [(400, 0.92), (416, 0.845), (440, 0.885), (466, 0.81), (500.9, 0.70), (566, 0.54), (597, 0.29),
                               (610, 0.225), (640, 0.225), (668, 0.26), (719, 0.18)], band=10)],
               ["nm", "midscale", "dmin"], "{:.1f}", "{:.3f}", 1, x_grid=(400, 720, 2), line_w=7.0, max_jump=4.0),
]


# Provia 100F: spectral sensitivity is vector (coloured paths, text labels);
# characteristic curves, MTF and dye plots are raster images (rendered at
# 400 dpi). Characteristic and dye curves are traced by colour.
_PV = lambda x0, y0, x1, y1: ("render", x0, y0, x1, y1, 400)
PDFS["fujifilm_provia_100f"] = "provia100f.pdf"
SPECS["fujifilm_provia_100f"] = [
    f_sens(6, (338.2, 172.0, 538.3, 348.9), 25, 24, 23,
           ((349.63, 400), (409.04, 500), (468.45, 600), (527.86, 700)), ((322.52, -1.0), (263.13, 0.0), (203.74, 1.0))),
    RasterPlot("curves.csv", 6, _PV(53, 162, 294, 375), (171, 55, 1290, 1047),
               [(294.0, -3.0), (418.0, -2.5), (542.0, -2.0), (667.5, -1.5), (790.0, -1.0), (917.0, -0.5), (1043.0, 0.0),
                (1167.0, 0.5), (1291.0, 1.0)],
               [(1047.5, 0.0), (923.5, 0.5), (798.0, 1.0), (675.0, 1.5), (551.0, 2.0), (427.0, 2.5), (302.5, 3.0),
                (178.5, 3.5), (54.0, 4.0)], False, False,
               [Trace("R", [(-3.4, 3.29), (-3.0, 3.29), (-2.5, 3.2), (-2.2, 3.03), (-2.0, 2.85), (-1.5, 1.9), (-1.0, 1.0),
                            (-0.5, 0.4), (0.0, 0.11), (0.2, 0.08), (0.85, 0.08)], band=10, color=(0.92, 0.18, 0.18)),
                Trace("G", [(-3.4, 3.42), (-2.8, 3.42), (-2.4, 3.3), (-2.0, 2.92), (-1.75, 2.4), (-1.5, 1.9), (-1.0, 1.0),
                            (-0.5, 0.4), (0.0, 0.11)], band=10, color=(0.0, 0.66, 0.31)),
                Trace("B", [(-3.4, 3.35), (-3.0, 3.34), (-2.5, 3.25), (-2.2, 3.04), (-2.0, 2.85)], band=10,
                      color=(0.2, 0.23, 0.59))],
               ["log_h", "B", "G", "R"], "{:.2f}", "{:.3f}", 2, x_grid=(-3.5, 1.0, 0.05), line_w=8.0, max_jump=5.0,
               max_gap=0.12),
    RasterPlot("mtf.csv", 6, _PV(59, 434, 285, 618), (182, 37, 1189, 854),
               [(180.0, 1), (490.5, 5), (618.5, 10), (756.0, 20), (923.0, 50), (1054.5, 100), (1190.0, 200)],
               [(36.0, 150), (119.0, 100), (185.0, 70), (250.5, 50), (341.5, 30), (424.0, 20), (556.0, 10), (620.0, 7),
                (686.5, 5), (778.0, 3), (855.5, 2)], True, True,
               [Trace("S", [(184, 90), (490, 91), (600, 92.5), (750, 130), (825, 175), (885, 250), (925, 310), (958, 373)],
                      px=True, band=12)],
               ["cpmm", "S"], "{:.2f}", "{:.1f}", 2, x_log_steps=20, line_w=8.0, method="arc", half=10.0,
               seed_weight=0.5, grid_frac=0.5),
    RasterPlot("dye.csv", 6, _PV(307, 437, 540, 614), (152, 20, 1269, 839),
               [(218.0, 400), (553.5, 500), (876.5, 600), (1206.5, 700)], [(840.5, 0.0), (511.0, 0.5), (172.5, 1.0)],
               False, False,
               [Trace("Y", [(390, 0.4), (410, 0.68), (430, 0.93), (445, 1.0), (460, 0.88), (480, 0.6), (500, 0.3), (520, 0.1),
                            (540, 0.04), (600, 0.02), (650, 0.02), (720, 0.01)], band=12, color=(0.99, 0.95, 0.0)),
                Trace("M", [(390, 0.14), (430, 0.2), (450, 0.19), (480, 0.35), (510, 0.7), (540, 1.0), (570, 0.75), (600, 0.35),
                            (630, 0.12), (680, 0.04), (720, 0.01)], band=12, color=(0.92, 0.0, 0.54)),
                Trace("C", [(390, 0.27), (430, 0.17), (470, 0.11), (490, 0.09), (520, 0.12), (560, 0.3), (600, 0.6),
                            (650, 0.99), (680, 0.9), (700, 0.75), (720, 0.57)], band=12, color=(0.0, 0.67, 0.93))],
               ["nm", "Y", "M", "C"], "{:.1f}", "{:.3f}", 1, x_grid=(390, 720, 2), line_w=6.0, max_jump=5.0, max_gap=8.0),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--overlay-dir", default="")
    ap.add_argument("--dump", nargs=2, metavar=("FILE", "PAGE"))
    ap.add_argument("stocks", nargs="*")
    a = ap.parse_args(argv)
    if a.dump:
        dump(pymupdf.open(os.path.join(a.pdf_dir, a.dump[0])), int(a.dump[1]))
        return
    for stock in a.stocks or list(SPECS):
        print(stock)
        doc = pymupdf.open(os.path.join(a.pdf_dir, PDFS[stock]))
        for plot in SPECS[stock]:
            if isinstance(plot, RasterPlot):
                run_raster(doc, plot, a.overlay_dir, stock)
            else:
                run_plot(doc, plot, a.overlay_dir, stock)


if __name__ == "__main__":
    main()
