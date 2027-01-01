"""Digitize black-and-white film datasheet plots into tools/filmdata/digitized/.

Requirements (pip): pymupdf, numpy, pillow. No other dependency.

Two methods:

Vector (Kodak sheets). The plots are PDF vector paths. `VectorChart` reads
the page with pymupdf, takes the plot frame (a stroked rectangle), reads the
numeric tick labels next to the frame with `page.get_text("words")`, snaps
each label to the nearest tick mark or grid line and fits a linear map from
PDF points to data units (log10 for log axes). The fit residual is printed
in data units; it shows how well labels, ticks and the map agree. Curves are
the stroked paths inside the frame. Line segments give their end points,
Bezier segments are sampled at 6 points. Curves are told apart by their
dash pattern (or, if all dashes are the same, by the position of their end
points). Points are used as read: no smoothing and no resampling.

Raster (Ilford sheets). The plots are embedded bitmaps. `RasterChart` takes
the bitmap, finds grid lines (rows / columns that are mostly dark inside the
frame), maps grid line pixels to data values that the caller gives (read
from the printed labels), and traces thick dark curves column by column.
Grid lines are thin (1-2 px), curves are thicker; runs shorter than
`min_run` px are ignored. Several curves are tracked from the end where they
are apart (the caller says which end) towards the end where they merge. In
a column where fewer runs than curves exist, the curves share the run and
keep their order inside it.

Both classes can draw an overlay (data points and computed grid values on a
render of the page) to /tmp for visual checks.

Run `python -I tools/filmdata/digitize_bw.py <stock_id> <pdf> [--overlay DIR]`.
The per-stock jobs are the functions named `job_<stock_id>` below. They hold
all chart positions and axis values used, so the data can be made again from
the official PDFs (URLs in META[...]["documents"]). Tables (times, push,
reciprocity) are typed into META from the sheets, not traced.

Extra file names (beyond digitized/README.md):
  curves_dev<min>_<developer>[_120].csv  one curve of a developer-time family
  sensitivity_d0.3.csv                    Kodak curve for density 0.3 above fog
  devtime_ci[_<process>].csv              developer,minutes,ci (Kodak contrast index)
  devtime_gbar.csv                        developer,minutes,gbar (Ilford average gradient)
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_ROOT = os.path.join(REPO, "tools", "filmdata", "digitized")


# --------------------------------------------------------------------------
# small helpers

def _num(text):
    t = text.strip().replace("−", "-").replace("·", ".").replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def _bezier(p0, p1, p2, p3, n=6):
    out = []
    for k in range(1, n + 1):
        t = k / n
        a = (1 - t) ** 3
        b = 3 * (1 - t) ** 2 * t
        c = 3 * (1 - t) * t ** 2
        d = t ** 3
        out.append((a * p0.x + b * p1.x + c * p2.x + d * p3.x,
                    a * p0.y + b * p1.y + c * p2.y + d * p3.y))
    return out


def path_points(drawing):
    """Polyline of a pymupdf drawing (lines and cubic Beziers), PDF coords."""
    pts = []
    for it in drawing["items"]:
        if it[0] == "l":
            p, q = it[1], it[2]
            if not pts or abs(pts[-1][0] - p.x) > 1e-3 or abs(pts[-1][1] - p.y) > 1e-3:
                pts.append((p.x, p.y))
            pts.append((q.x, q.y))
        elif it[0] == "c":
            p0 = it[1]
            if not pts or abs(pts[-1][0] - p0.x) > 1e-3 or abs(pts[-1][1] - p0.y) > 1e-3:
                pts.append((p0.x, p0.y))
            pts.extend(_bezier(*it[1:5]))
    return pts


def fmt(v, digits):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    s = f"{v:.{digits}f}"
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s


def write_csv(path, header, rows, digits):
    """rows: list of tuples; digits: per column decimals."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([fmt(v, d) if not isinstance(v, str) else v for v, d in zip(r, digits)])


def monotonic(points):
    """Keep points in path order but drop any point whose x is not above the last kept x."""
    out = []
    for x, y in points:
        if not out or x > out[-1][0] + 1e-9:
            out.append((x, y))
    return out


def dedupe_close(points, min_dx):
    """Drop points closer than min_dx in x to the previous kept point (keeps the last point)."""
    if not points:
        return points
    out = [points[0]]
    for p in points[1:-1]:
        if p[0] - out[-1][0] >= min_dx:
            out.append(p)
    if len(points) > 1:
        out.append(points[-1])
    return out


# --------------------------------------------------------------------------
# vector charts

def style_key(d):
    """Line style of a drawing: dash pattern, width (0.01 pt) and grey level."""
    col = d.get("color") or (0, 0, 0)
    return f"{d.get('dashes')}|w{d.get('width') or 0:.2f}|g{sum(col) / 3:.2f}"

class Axis:
    def __init__(self, coords, values, log):
        self.log = log
        v = np.log10(values) if log else np.asarray(values, float)
        c = np.asarray(coords, float)
        A = np.vstack([np.ones_like(c), c]).T
        (self.a, self.b), *_ = np.linalg.lstsq(A, v, rcond=None)
        self.resid = v - (self.a + self.b * c)

    def __call__(self, c):
        v = self.a + self.b * np.asarray(c, float)
        return 10 ** v if self.log else v

    def inv(self, v):
        v = np.log10(v) if self.log else np.asarray(v, float)
        return (v - self.a) / self.b


class VectorChart:
    """One plot on a vector PDF page.

    box: approximate (x0, y0, x1, y1) of the plot frame in PDF points; the
         stroked rectangle closest to it is used.
    xvals / yvals: tick label values in left-to-right / bottom-to-top order,
         as printed (bar notation 3-bar.0 = -3.0 is given as -3.0).
    ylabels: 'left' or 'right'.
    """

    def __init__(self, page, box, xvals, yvals, xlog=False, ylog=False, ylabels="left",
                 name="", label_gap=26.0, xlabel_skip=(), ylabel_skip=()):
        self.page = page
        self.name = name
        self.drawings = page.get_drawings()
        self.box = self._frame(box)
        self.ticks_x, self.ticks_y = self._ticks()
        words = page.get_text("words")
        bx0, by0, bx1, by1 = self.box
        xl = []
        yl = []
        for w in words:
            v = _num(w[4])
            if v is None:
                continue
            cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
            if w[4].strip()[:1] in "-\u2212":
                cx += (w[2] - w[0]) / len(w[4].strip()) / 2  # centre on the digits, not the minus sign
            if by1 - 1 <= w[1] and cy <= by1 + 18 and bx0 - 15 <= cx <= bx1 + 15:
                xl.append((cx, v, w[4]))
            if by0 - 8 <= cy <= by1 + 8:
                if ylabels == "left" and bx0 - label_gap <= w[2] <= bx0 + 1:
                    yl.append((cy, v, w[4]))
                if ylabels == "right" and bx1 - 1 <= w[0] <= bx1 + label_gap:
                    yl.append((cy, v, w[4]))
        xl.sort()
        yl.sort(reverse=True)
        xl = [l for i, l in enumerate(xl) if i not in xlabel_skip]
        yl = [l for i, l in enumerate(yl) if i not in ylabel_skip]
        if len(xl) != len(xvals) or len(yl) != len(yvals):
            raise ValueError(f"{name}: label count x {len(xl)} {[l[2] for l in xl]} vs {len(xvals)}, "
                             f"y {len(yl)} {[l[2] for l in yl]} vs {len(yvals)}")
        self.xlabels = xl
        self.ylabels = yl
        xc = [self._snap(c, self.ticks_x) for c, _, _ in xl]
        yc = [self._snap(c, self.ticks_y) for c, _, _ in yl]
        self.x = Axis(xc, xvals, xlog)
        self.y = Axis(yc, yvals, ylog)
        self.xvals, self.yvals = list(xvals), list(yvals)
        # label text must agree with the given value (bar notation and log labels aside)
        self.label_text = ([l[2] for l in xl], [l[2] for l in yl])

    def _frame(self, box):
        best = None
        for d in self.drawings:
            if d["type"] != "s" or len(d["items"]) != 1 or d["items"][0][0] != "re":
                continue
            r = d["rect"]
            if r.width < 60 or r.height < 60:
                continue
            err = abs(r.x0 - box[0]) + abs(r.y0 - box[1]) + abs(r.x1 - box[2]) + abs(r.y1 - box[3])
            if best is None or err < best[0]:
                best = (err, (r.x0, r.y0, r.x1, r.y1))
        if best is None or best[0] > 20:
            # frames drawn as four lines: fall back to the given box
            return tuple(box)
        return best[1]

    def _ticks(self):
        bx0, by0, bx1, by1 = self.box
        tx = [bx0, bx1]
        ty = [by0, by1]
        for d in self.drawings:
            if d["type"] != "s":
                continue
            for it in d["items"]:
                if it[0] != "l":
                    continue
                p, q = it[1], it[2]
                if abs(p.x - q.x) < 0.05 and bx0 - 1 <= p.x <= bx1 + 1:
                    lo, hi = sorted((p.y, q.y))
                    if lo <= by1 + 6 and hi >= by1 - 12 or lo <= by0 + 12 and hi >= by0 - 6:
                        tx.append(p.x)
                if abs(p.y - q.y) < 0.05 and by0 - 1 <= p.y <= by1 + 1:
                    lo, hi = sorted((p.x, q.x))
                    if lo <= bx0 + 12 and hi >= bx0 - 6 or lo <= bx1 + 6 and hi >= bx1 - 12:
                        ty.append(p.y)
        return np.array(sorted(set(round(v, 2) for v in tx))), np.array(sorted(set(round(v, 2) for v in ty)))

    @staticmethod
    def _snap(c, ticks, tol=4.5):
        if len(ticks) == 0:
            return c
        i = int(np.argmin(abs(ticks - c)))
        return ticks[i] if abs(ticks[i] - c) <= tol else c

    def report(self):
        return (f"{self.name}: frame {tuple(round(v, 1) for v in self.box)}; x labels {self.label_text[0]} "
                f"max resid {np.max(abs(self.x.resid)):.4f}; y labels {self.label_text[1]} "
                f"max resid {np.max(abs(self.y.resid)):.4f}")

    def curves(self, min_items=3, inside=1.5):
        """Stroked paths inside the frame that are not straight axis-parallel lines."""
        bx0, by0, bx1, by1 = self.box
        out = []
        for d in self.drawings:
            if d["type"] not in ("s", "fs") or d.get("color") is None:
                continue
            r = d["rect"]
            if r.x0 < bx0 - inside or r.x1 > bx1 + inside or r.y0 < by0 - inside or r.y1 > by1 + inside:
                continue
            if any(it[0] == "re" for it in d["items"]):
                continue
            pts = path_points(d)
            if len(pts) < 2:
                continue
            if r.width < 0.2 or r.height < 0.2:
                continue  # axis-parallel line (grid, tick, legend sample)
            if r.width < 4 and r.height < 4:
                continue  # glyph drawn as a path (degree sign)
            if len(d["items"]) < min_items and r.width < 40:
                continue
            if all(min(abs(x - bx0), abs(x - bx1), abs(y - by0), abs(y - by1)) < 0.6 for x, y in pts):
                continue  # frame drawn as a polyline
            out.append({"key": style_key(d), "rect": r, "pts": pts})
        return out

    def to_data(self, pts):
        a = np.asarray(pts, float)
        return list(zip(self.x(a[:, 0]), self.y(a[:, 1])))

    def legend(self, max_len=45.0):
        """Map dash pattern -> legend text, from short horizontal sample lines with text on their right."""
        bx0, by0, bx1, by1 = self.box
        words = self.page.get_text("words")
        out = {}
        for d in self.drawings:
            if d["type"] != "s" or len(d["items"]) != 1 or d["items"][0][0] != "l":
                continue
            p, q = d["items"][0][1], d["items"][0][2]
            if abs(p.y - q.y) > 0.05 or not (5 < abs(q.x - p.x) < max_len):
                continue
            if not (bx0 <= min(p.x, q.x) and max(p.x, q.x) <= bx1 and by0 <= p.y <= by1):
                continue
            xe = max(p.x, q.x)
            ws = [w for w in words if abs((w[1] + w[3]) / 2 - p.y) < 3.5 and xe - 1 <= w[0] <= xe + 70]
            ws.sort()
            text = " ".join(w[4] for w in ws)
            if text:
                out.setdefault(style_key(d), []).append((text, round(p.y, 1)))
        return out


# --------------------------------------------------------------------------
# raster charts

class RasterChart:
    """A plot inside an embedded bitmap.

    img: PIL image (L). xgrid / ygrid: list of (pixel, value) pairs used for
    the axis map; pixel positions are found with `grid_lines` and checked by
    eye on the overlay.
    """

    def __init__(self, img, xgrid, ygrid, xlog=False, ylog=False, name=""):
        self.img = img.convert("L")
        self.a = np.asarray(self.img, float) / 255.0
        self.name = name
        self.x = Axis([p for p, _ in xgrid], [v for _, v in xgrid], xlog)
        self.y = Axis([p for p, _ in ygrid], [v for _, v in ygrid], ylog)

    @staticmethod
    def grid_lines(img, box, frac=0.6, dark=0.6):
        """Pixel rows and columns inside box (x0,y0,x1,y1) that are dark over > frac of the box."""
        a = np.asarray(img.convert("L"), float) / 255.0
        x0, y0, x1, y1 = box
        sub = a[y0:y1, x0:x1] < dark
        cols = np.where(sub.mean(axis=0) > frac)[0] + x0
        rows = np.where(sub.mean(axis=1) > frac)[0] + y0
        return _group(cols), _group(rows)

    def runs(self, col, y0, y1, dark=0.55, min_run=3, skip_rows=()):
        c = self.a[y0:y1, col] < dark
        out = []
        i = 0
        n = len(c)
        while i < n:
            if c[i]:
                j = i
                while j < n and c[j]:
                    j += 1
                lo, hi = i + y0, j - 1 + y0
                # a grid row crossing a curve keeps the curve run long; a lone grid row is short
                if hi - lo + 1 >= min_run:
                    out.append((lo, hi))
                i = j
            else:
                i += 1
        return out

    def trace(self, ncurves, x0, x1, y0, y1, start="right", dark=0.55, min_run=3,
              thickness=None, skip_cols=(), max_jump=12):
        """Trace ncurves dark curves in pixel columns x0..x1, rows y0..y1.

        Returns list (top to bottom at the start end) of lists of (col, row_centre).
        skip_cols: column ranges (lo, hi) to skip (vertical grid lines, labels).
        """
        cols = list(range(x1, x0 - 1, -1)) if start == "right" else list(range(x0, x1 + 1))
        skip = set()
        for lo, hi in skip_cols:
            skip.update(range(lo, hi + 1))
        tracks = [[] for _ in range(ncurves)]
        last = None
        for c in cols:
            if c in skip:
                continue
            rs = self.runs(c, y0, y1, dark=dark, min_run=min_run)
            if not rs:
                continue
            if last is None:
                if len(rs) != ncurves:
                    continue
                cur = [(lo + hi) / 2 for lo, hi in rs]
            else:
                # keep runs near any track
                rs = [r for r in rs if min(abs((r[0] + r[1]) / 2 - l) for l in last) < max_jump + (r[1] - r[0])]
                if not rs:
                    continue
                if len(rs) == ncurves:
                    cur = [(lo + hi) / 2 for lo, hi in rs]
                else:
                    cur = _share(rs, last, ncurves, thickness)
                    if cur is None:
                        continue
            for k in range(ncurves):
                tracks[k].append((c, cur[k]))
            last = cur
        for t in tracks:
            t.sort()
        return tracks

    def to_data(self, track):
        a = np.asarray(track, float)
        return list(zip(self.x(a[:, 0]), self.y(a[:, 1])))


def _group(idx):
    out = []
    for i in idx:
        if out and i - out[-1][-1] <= 1:
            out[-1].append(int(i))
        else:
            out.append([int(i)])
    return [(g[0] + g[-1]) / 2 for g in out]


def _share(runs, last, n, thickness):
    """Assign n ordered curves to fewer runs: each curve goes to the run nearest its last row;
    curves in one run are spread inside it, keeping order."""
    assign = [min(range(len(runs)), key=lambda r: abs((runs[r][0] + runs[r][1]) / 2 - l)) for l in last]
    # keep order monotonic
    for k in range(1, n):
        assign[k] = max(assign[k], assign[k - 1])
    cur = [0.0] * n
    for r, (lo, hi) in enumerate(runs):
        ks = [k for k in range(n) if assign[k] == r]
        if not ks:
            continue
        if len(ks) == 1:
            cur[ks[0]] = (lo + hi) / 2
            continue
        t = thickness or (hi - lo + 1) / len(ks)
        top, bot = lo + t / 2 - 0.5, hi - t / 2 + 0.5
        if bot < top:
            top = bot = (lo + hi) / 2
        for j, k in enumerate(ks):
            cur[k] = top + (bot - top) * j / (len(ks) - 1)
    return cur


# --------------------------------------------------------------------------
# overlays (written to /tmp only)

def overlay_vector(page, chart, series, path, dpi=200, grid=True):
    pix = page.get_pixmap(dpi=dpi, clip=pymupdf.Rect(chart.box) + (-40, -30, 40, 30))
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    s = dpi / 72.0
    ox, oy = chart.box[0] - 40, chart.box[1] - 30
    dr = ImageDraw.Draw(img)
    if grid:
        for v in chart.xvals:
            px = (float(chart.x.inv(v)) - ox) * s
            dr.line([(px, (chart.box[1] - oy) * s), (px, (chart.box[3] - oy) * s)], fill=(0, 120, 255), width=1)
        for v in chart.yvals:
            py = (float(chart.y.inv(v)) - oy) * s
            dr.line([((chart.box[0] - ox) * s, py), ((chart.box[2] - ox) * s, py)], fill=(0, 120, 255), width=1)
    colors = [(255, 0, 0), (0, 170, 0), (200, 0, 200), (255, 140, 0), (0, 160, 160), (120, 60, 0), (90, 90, 255)]
    for i, pts in enumerate(series):
        col = colors[i % len(colors)]
        for x, y in pts:
            px = (float(chart.x.inv(x)) - ox) * s
            py = (float(chart.y.inv(y)) - oy) * s
            dr.ellipse([px - 2, py - 2, px + 2, py + 2], outline=col)
    img.save(path)


def overlay_raster(chart, series, path, scale=2, grid_vals=None):
    img = chart.img.convert("RGB").resize((chart.img.width * scale, chart.img.height * scale), Image.NEAREST)
    dr = ImageDraw.Draw(img)
    if grid_vals:
        xs, ys = grid_vals
        for v in xs:
            px = float(chart.x.inv(v)) * scale
            dr.line([(px, 0), (px, img.height)], fill=(0, 120, 255), width=1)
        for v in ys:
            py = float(chart.y.inv(v)) * scale
            dr.line([(0, py), (img.width, py)], fill=(0, 120, 255), width=1)
    colors = [(255, 0, 0), (0, 170, 0), (200, 0, 200), (255, 140, 0)]
    for i, pts in enumerate(series):
        col = colors[i % len(colors)]
        for x, y in pts:
            px = float(chart.x.inv(x)) * scale
            py = float(chart.y.inv(y)) * scale
            dr.point((px, py), fill=col)
            dr.point((px + 1, py), fill=col)
    img.save(path)


# --------------------------------------------------------------------------
# meta

def write_meta(stock_dir, meta):
    os.makedirs(stock_dir, exist_ok=True)
    with open(os.path.join(stock_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")


# --------------------------------------------------------------------------
# family extraction for vector charts

def family(chart, labels=None, by_height=None, keys=None):
    """Curves of one chart as {label: [(x, y), ...]} in data units, x ascending.

    labels: {style_key: label}; default = the chart legend.
    by_height: list of labels from the highest to the lowest curve (mean y), for charts
            that label curves in the plot instead of with a legend.
    keys:   only use curves with these style keys.
    """
    groups = {}
    for cv in chart.curves():
        if keys and cv["key"] not in keys:
            continue
        pts = cv["pts"]
        if pts[0][0] > pts[-1][0]:
            pts = pts[::-1]
        groups.setdefault(cv["key"], []).append(pts)
    merged = {}
    for k, parts in groups.items():
        # chain parts that touch end to start; parts that do not touch are separate curves
        parts.sort(key=lambda p: p[0][0])
        chains = []
        for p in parts:
            for ch in chains:
                if math.dist(ch[-1], p[0]) < 1.5:
                    ch.extend(p)
                    break
            else:
                chains.append(list(p))
        for n, ch in enumerate(chains):
            merged[k if len(chains) == 1 else f"{k}#{n}"] = monotonic(chart.to_data(ch))
    if by_height is not None:
        if len(merged) != len(by_height):
            raise ValueError(f"{chart.name}: {len(merged)} curves, {len(by_height)} labels")
        order = sorted(merged, key=lambda k: -float(np.mean([y for _, y in merged[k]])))
        return {lab: merged[k] for lab, k in zip(by_height, order)}
    if labels is None:
        leg = chart.legend()
        labels = {}
        for k, v in leg.items():
            if len(v) != 1:
                raise ValueError(f"{chart.name}: legend style {k} used by {v}")
            labels[k] = v[0][0]
    out = {}
    for k, pts in merged.items():
        if k not in labels:
            raise ValueError(f"{chart.name}: curve style {k} not in legend {labels}")
        out[labels[k]] = pts
    return out


class Job:
    """Collects the output of one stock and the overlay checks."""

    def __init__(self, stock_id, pdf, overlay_dir=None):
        self.stock_id = stock_id
        self.dir = os.path.join(OUT_ROOT, stock_id)
        self.doc = pymupdf.open(pdf) if pdf.lower().endswith(".pdf") else None
        self.pdf = pdf
        self.overlay_dir = overlay_dir
        self.log = []

    def chart(self, page, box, xvals, yvals, name, **kw):
        c = VectorChart(self.doc[page - 1], box, xvals, yvals, name=name, **kw)
        self.log.append(f"p{page} " + c.report())
        return c

    def overlay(self, chart, series, name):
        if self.overlay_dir:
            os.makedirs(self.overlay_dir, exist_ok=True)
            overlay_vector(chart.page, chart, series, os.path.join(self.overlay_dir, f"{self.stock_id}_{name}.png"))

    def curve_csv(self, fname, pts):
        write_csv(os.path.join(self.dir, fname), ["log_h", "D"], pts, [3, 3])

    def ci_csv(self, fname, fam):
        rows = []
        for dev, pts in fam.items():
            dev = dev.replace(", (", " (").replace(" 1:1", " (1:1)").replace("((", "(").replace("))", ")")
            dev = dev.split(",")[0]  # legend temperatures go to meta notes
            rows += [(dev, x, y) for x, y in pts]
        write_csv(os.path.join(self.dir, fname), ["developer", "minutes", "ci"], rows, [0, 2, 3])


def slug(dev):
    return (dev.lower().replace("t-max", "tmax").replace("hc-110", "hc110").replace("d-76", "d76")
            .replace(" (1:1)", "_1+1").replace(" 1:1", "_1+1").replace("(b)", "b").replace(", ", "_")
            .replace(" ", "").replace("-", ""))


KODAK_LOGH = [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0]
LOG_F = [1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 600]
LOG_R = [1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 200]
NM = [250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750]


def _minutes(label):
    return float(label.split()[0])


def kodak_common(job, mtf, sens, sens_labels):
    """MTF (one curve) and spectral sensitivity (two curves) of a Kodak B&W sheet."""
    m = family(mtf, by_height=["S"])
    write_csv(os.path.join(job.dir, "mtf.csv"), ["cpmm", "S"], m["S"], [2, 1])
    job.overlay(mtf, [m["S"]], "mtf")
    s = family(sens, labels=sens_labels) if isinstance(sens_labels, dict) else family(sens, by_height=sens_labels)
    write_csv(os.path.join(job.dir, "sensitivity.csv"), ["nm", "S"], s["1.0"], [1, 3])
    write_csv(os.path.join(job.dir, "sensitivity_d0.3.csv"), ["nm", "S"], s["0.3"], [1, 3])
    job.overlay(sens, [s["1.0"], s["0.3"]], "sensitivity")


def job_kodak_tri_x_400(job):
    D = [0, 1, 2, 3, 4]
    files = {}
    # p8: T-MAX developer, small tank, 35 mm and 120
    for box, fmt in (((354.4, 63.5, 538.9, 248.0), ""), ((355.2, 327.7, 539.6, 512.2), "_120")):
        c = job.chart(8, box, KODAK_LOGH, D, f"tmax{fmt}")
        fam = family(c)
        job.overlay(c, list(fam.values()), f"curves_tmax{fmt}")
        for lab, pts in fam.items():
            f = f"curves_dev{_minutes(lab):g}_tmax{fmt}.csv"
            job.curve_csv(f, pts)
            files[f] = {"developer": "KODAK PROFESSIONAL T-MAX Developer", "dilution": "1:4 (working solution)",
                        "temp_c": 20, "minutes": _minutes(lab), "agitation": "small tank, 30 s intervals",
                        "format": "120" if fmt else "135", "page": 8}
    # p9: D-76 large tank, 35 mm and 120
    for box, fmt in (((93.4, 66.5, 277.8, 251.0), ""), ((93.4, 334.3, 277.8, 518.8), "_120")):
        c = job.chart(9, box, KODAK_LOGH, D, f"d76{fmt}")
        fam = family(c)
        job.overlay(c, list(fam.values()), f"curves_d76{fmt}")
        for lab, pts in fam.items():
            f = f"curves_dev{_minutes(lab):g}_d76{fmt}.csv"
            job.curve_csv(f, pts)
            files[f] = {"developer": "KODAK PROFESSIONAL D-76", "dilution": "stock", "temp_c": 20,
                        "minutes": _minutes(lab), "agitation": "large tank, 1 min intervals",
                        "format": "120" if fmt else "135", "page": 9}
            if fmt == "" and _minutes(lab) == 8:
                job.curve_csv("curves.csv", pts)
    # contrast index vs time, small tank 20 C (35 mm and 120)
    c = job.chart(9, (365.9, 74.0, 550.3, 258.5), [0, 5, 10, 15, 20, 25, 30], [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2], "ci")
    fam = family(c)
    job.ci_csv("devtime_ci.csv", fam)
    job.overlay(c, list(fam.values()), "devtime_ci")
    # MTF and spectral sensitivity (p8)
    mtf = job.chart(8, (72.8, 81.0, 275.3, 233.8), LOG_F, LOG_R, "mtf", xlog=True, ylog=True)
    sens = job.chart(8, (74.9, 291.7, 275.4, 443.0), NM, [0, 1, 2, 3, 4], "sensitivity")
    leg = {k: ("1.0" if "1.0" in v[0][0] else "0.3") for k, v in sens.legend().items()}
    kodak_common(job, mtf, sens, leg)
    return files


def job_kodak_tmax_100(job):
    files = {}
    specs = [
        ((355.6, 57.0, 540.0, 241.5), [0, 1, 2, 3, 4], "d76", "KODAK PROFESSIONAL Developer D-76", "stock",
         "small tank"),
        ((354.2, 289.7, 538.6, 474.2), [0, 1, 2, 3, 4], "tmaxrs", "KODAK PROFESSIONAL T-MAX RS Developer and Replenisher",
         "working solution", "large tank"),
        ((355.8, 519.8, 540.3, 704.3), [0, 1, 2, 3], "tmax", "KODAK PROFESSIONAL T-MAX Developer", "1:4 (working solution)",
         "small tank"),
    ]
    for box, D, s, dev, dil, tank in specs:
        c = job.chart(8, box, KODAK_LOGH, D, s)
        fam = family(c)
        job.overlay(c, list(fam.values()), f"curves_{s}")
        for lab, pts in fam.items():
            f = f"curves_dev{_minutes(lab):g}_{s}.csv"
            job.curve_csv(f, pts)
            files[f] = {"developer": dev, "dilution": dil, "temp_c": 20, "minutes": _minutes(lab),
                        "agitation": tank, "exposure": "daylight", "page": 8}
            if s == "d76" and _minutes(lab) == 6:
                job.curve_csv("curves.csv", pts)
    t = [4, 6, 8, 10, 12, 14, 16, 18]
    ci = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    for box, name in (((77.4, 89.2, 261.8, 273.7), "devtime_ci.csv"), ((355.6, 91.5, 540.0, 276.0), "devtime_ci_large_tank.csv"),
                      ((77.4, 333.3, 261.8, 517.7), "devtime_ci_rotary_tube.csv"), ((352.4, 332.3, 536.8, 516.8), "devtime_ci_tray.csv")):
        c = job.chart(9, box, t, ci, name)
        fam = family(c)
        job.ci_csv(name, fam)
        job.overlay(c, list(fam.values()), name[:-4])
    mtf = job.chart(8, (71.2, 260.1, 273.7, 413.1), LOG_F, LOG_R, "mtf", xlog=True, ylog=True)
    sens = job.chart(8, (74.6, 498.5, 275.1, 650.0), NM, [-2, -1, 0, 1, 2], "sensitivity")
    kodak_common(job, mtf, sens, ["0.3", "1.0"])
    return files


def job_kodak_tmax_400(job):
    files = {}
    D = [0, 1, 2, 3, 4]
    specs = [
        ((83.9, 56.5, 268.3, 241.0), ["11 minutes", "8 minutes", "6 minutes"], "d76", "KODAK PROFESSIONAL Developer D-76",
         "stock", 20, "small tank"),
        ((356.7, 55.8, 541.2, 240.3), ["9 minutes", "7 minutes", "5 minutes"], "tmax", "KODAK PROFESSIONAL T-MAX Developer",
         "1:4 (working solution)", 24, "small tank"),
        ((83.2, 308.4, 267.7, 493.0), ["9 minutes", "7 minutes", "5 minutes"], "tmaxrs",
         "KODAK PROFESSIONAL T-MAX RS Developer and Replenisher", "working solution", 24, "large tank"),
    ]
    for box, labs, s, dev, dil, temp, tank in specs:
        c = job.chart(8, box, KODAK_LOGH, D, s)
        fam = family(c, by_height=labs)
        job.overlay(c, list(fam.values()), f"curves_{s}")
        for lab, pts in fam.items():
            f = f"curves_dev{_minutes(lab):g}_{s}.csv"
            job.curve_csv(f, pts)
            files[f] = {"developer": dev, "dilution": dil, "temp_c": temp, "minutes": _minutes(lab),
                        "agitation": tank, "exposure": "daylight", "page": 8}
            if s == "d76" and _minutes(lab) == 8:
                job.curve_csv("curves.csv", pts)
    ci = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    c = job.chart(8, (358.3, 327.2, 542.7, 511.6), [2, 4, 6, 8, 10, 12, 14, 16], ci, "ci_small_tank")
    fam = family(c)
    job.ci_csv("devtime_ci.csv", fam)
    job.overlay(c, list(fam.values()), "devtime_ci")
    c = job.chart(9, (82.5, 74.5, 266.6, 259.1), [2, 4, 6, 8, 10, 12, 14, 16], ci, "ci_large_tank")
    fam = family(c)
    job.ci_csv("devtime_ci_large_tank.csv", fam)
    job.overlay(c, list(fam.values()), "devtime_ci_large_tank")
    # rotary tube: curves are labelled in the plot, no legend
    c = job.chart(9, (359.7, 74.9, 543.9, 259.5), [4, 6, 8, 10, 12, 14, 16, 18], ci, "ci_rotary")
    keys = {"[] 0|w1.00|g0.01": "XTOL", "[ 2.8801 2.8801 ] 0|w1.00|g0.01": "D-76",
            "[ 1.4401 1.4401 ] 0|w1.00|g0.01": "XTOL (1:1)", "[ 1.4401 3.6001 ] 0|w1.00|g0.01": "D-76 (1:1)"}
    fam = family(c, labels=keys)
    job.ci_csv("devtime_ci_rotary_tube.csv", fam)
    job.overlay(c, list(fam.values()), "devtime_ci_rotary_tube")
    c = job.chart(9, (82.9, 296.7, 267.3, 481.2), [0, 2, 4, 6, 8, 10, 12, 14], ci, "ci_small_tank_24c")
    fam = family(c, labels={"[] 0|w1.00|g0.01": "T-MAX", "[ 2.8801 2.8801 ] 0|w1.00|g0.01": "T-MAX RS"})
    job.ci_csv("devtime_ci_small_tank_24c.csv", fam)
    job.overlay(c, list(fam.values()), "devtime_ci_small_tank_24c")
    c = job.chart(9, (359.0, 294.3, 543.4, 478.5), [4, 6, 8, 10, 12, 14, 16, 18], ci, "ci_tray")
    fam = family(c, labels={"[] 0|w1.00|g0.01": "XTOL", "[ 1.4401 1.4401 ] 0|w1.00|g0.01": "XTOL (1:1)"})
    job.ci_csv("devtime_ci_tray.csv", fam)
    job.overlay(c, list(fam.values()), "devtime_ci_tray")
    mtf = job.chart(7, (360.9, 248.6, 563.4, 401.6), LOG_F, LOG_R, "mtf", xlog=True, ylog=True)
    sens = job.chart(7, (361.6, 469.9, 562.1, 621.7), NM, [0, 1, 2, 3, 4], "sensitivity")
    kodak_common(job, mtf, sens, ["0.3", "1.0"])
    return files


# --------------------------------------------------------------------------
# raster jobs (Ilford)

def pdf_image(doc, page, size):
    """The embedded bitmap on a page with the given pixel size, as a PIL image (L)."""
    for img in doc[page - 1].get_images(full=True):
        if (img[2], img[3]) == size:
            pix = pymupdf.Pixmap(doc, img[0])
            if pix.colorspace is None or pix.colorspace.n not in (1, 3) or pix.alpha:
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            mode = "L" if pix.n == 1 else "RGB"
            return Image.frombytes(mode, (pix.width, pix.height), pix.samples).convert("L")
    raise ValueError(f"no {size} image on page {page}")


def grid_skip(lines, pad=1):
    return [(int(round(v)) - pad, int(round(v)) + pad) for v in lines]


def raster(job, page, size, xgrid, ygrid, area, ncurves, name, labels, start="right", min_run=3,
           thickness=None, skip=(), xlog=False):
    """Trace ncurves curves of an embedded bitmap. area = (x0, y0, x1, y1) pixels to scan;
    xgrid / ygrid = [(pixel, value)] from the grid lines and printed labels.
    labels = curve names from the top curve to the bottom curve at the start end."""
    img = pdf_image(job.doc, page, size)
    c = RasterChart(img, xgrid, ygrid, xlog=xlog, name=name)
    cols, rows = RasterChart.grid_lines(img, (0, 0, img.width, img.height), frac=0.45)
    x0, y0, x1, y1 = area
    tracks = c.trace(ncurves, x0, x1, y0, y1, start=start, min_run=min_run, thickness=thickness,
                     skip_cols=grid_skip(cols) + list(skip))
    out = {lab: monotonic(c.to_data(t)) for lab, t in zip(labels, tracks)}
    rx = np.max(abs(c.x.resid)) if len(xgrid) > 2 else 0.0
    ry = np.max(abs(c.y.resid)) if len(ygrid) > 2 else 0.0
    job.log.append(f"p{page} {name}: bitmap {size}, grid cols {cols}, rows {rows}; axis fit max resid x {rx:.4f}, y {ry:.4f}; "
                   f"points {[len(v) for v in out.values()]}")
    if job.overlay_dir:
        os.makedirs(job.overlay_dir, exist_ok=True)
        gx = sorted(set(v for _, v in xgrid))
        gy = sorted(set(v for _, v in ygrid))
        overlay_raster(c, list(out.values()), os.path.join(job.overlay_dir, f"{job.stock_id}_{name}.png"), scale=2,
                       grid_vals=(gx, gy))
    return out


def thin(pts, step):
    """Keep one point per `step` x units (traced columns are 1 px apart)."""
    return dedupe_close(pts, step)


def job_ilford_hp5_plus(job):
    # p5 characteristic curve, ILFOTEC HC 1+31, 6.5 min, 20 C; grid 0.5 log E x 0.5 D
    xg = [(8, 0.0), (53, 0.5), (98, 1.0), (144, 1.5), (189, 2.0), (234, 2.5), (279, 3.0), (324, 3.5), (370, 4.0), (414, 4.5)]
    yg = [(276, 0.0), (231, 0.5), (186, 1.0), (142, 1.5), (98, 2.0), (53, 2.5), (7, 3.0)]
    fam = raster(job, 5, (488, 344), xg, yg, (10, 9, 412, 274), 1, "curves", ["S"], start="left")
    job.curve_csv("curves.csv", thin(fam["S"], 0.02))
    job.curve_csv("curves_dev6.5_ilfotechc_1+31.csv", thin(fam["S"], 0.02))
    # p1 wedge spectrogram, tungsten 2850 K; ticks 1.0 at row 72, 0.5 at row 129; wavelength ticks below the frame
    xg = [(72, 400), (129, 450), (187, 500), (244, 550), (301, 600), (359, 650)]
    yg = [(72, 1.0), (129, 0.5)]
    fam = raster(job, 1, (515, 264), xg, yg, (15, 13, 416, 184), 1, "sensitivity", ["S"], start="left", min_run=3)
    write_csv(os.path.join(job.dir, "sensitivity_raster2018.csv"), ["nm", "S"], thin(fam["S"], 2.0), [1, 3])
    return {"curves_dev6.5_ilfotechc_1+31.csv": {"developer": "ILFORD ILFOTEC HC", "dilution": "1+31", "temp_c": 20,
                                                 "minutes": 6.5, "agitation": "intermittent", "page": 5}}


def job_ilford_delta_3200(job):
    files = {}
    xg = [(59, 0.5), (114, 1.0), (169, 1.5), (224, 2.0), (279, 2.5), (334, 3.0), (389, 3.5), (443, 4.0)]
    yg = [(334, 0.0), (280, 0.5), (226, 1.0), (172, 1.5), (118, 2.0), (64, 2.5), (11, 3.0)]
    fam = raster(job, 5, (580, 417), xg, yg, (9, 13, 462, 332), 4, "curves_ddx", ["16", "12", "9", "7"], thickness=4.5)
    for lab, pts in fam.items():
        f = f"curves_dev{lab}_ddx.csv"
        job.curve_csv(f, thin(pts, 0.02))
        if lab == "9":
            job.curve_csv("curves.csv", thin(pts, 0.02))
        files[f] = {"developer": "ILFORD ILFOTEC DD-X", "dilution": "1+4", "temp_c": 20, "minutes": float(lab),
                    "agitation": "intermittent", "page": 5}
    xg = [(58, 0.5), (113, 1.0), (168, 1.5), (223, 2.0), (278, 2.5), (333, 3.0), (388, 3.5), (442, 4.0)]
    yg = [(336, 0.0), (282, 0.5), (228, 1.0), (174, 1.5), (120, 2.0), (66, 2.5), (12, 3.0)]
    fam = raster(job, 5, (583, 417), xg, yg, (8, 14, 462, 334), 4, "curves_microphen", ["16", "12", "9", "7"], thickness=4.5)
    for lab, pts in fam.items():
        f = f"curves_dev{lab}_microphen.csv"
        job.curve_csv(f, thin(pts, 0.02))
        files[f] = {"developer": "ILFORD MICROPHEN", "dilution": "stock", "temp_c": 20, "minutes": float(lab),
                    "agitation": "intermittent", "page": 5}
    # contrast (average gradient G-bar) vs development time
    xg = [(19, 3), (72, 6), (127, 9), (182, 12), (237, 15), (291, 18), (346, 21), (401, 24), (456, 27), (511, 30)]
    yg = [(334, 0.0), (279, 0.2), (225, 0.4), (171, 0.6), (117, 0.8), (63, 1.0), (10, 1.2)]
    a = raster(job, 5, (604, 405), xg, yg, (21, 12, 509, 332), 1, "gbar_ddx", ["DD-X"], start="left")
    xg = [(8, 0), (60, 2), (115, 4), (170, 6), (225, 8), (280, 10), (335, 12), (390, 14), (444, 16), (499, 18)]
    yg = [(336, 0.0), (282, 0.2), (228, 0.4), (174, 0.6), (120, 0.8), (65, 1.0), (12, 1.2)]
    # second chart has the same pixel size as the first: pick it by xref order on the page
    b = raster_second(job, 5, (604, 405), xg, yg, (10, 14, 497, 334), "gbar_microphen", "MICROPHEN")
    rows = [("ILFOTEC DD-X 1+4", x, y) for x, y in thin(a["DD-X"], 0.25)]
    rows += [("MICROPHEN stock", x, y) for x, y in thin(b["MICROPHEN"], 0.25)]
    write_csv(os.path.join(job.dir, "devtime_gbar.csv"), ["developer", "minutes", "gbar"], rows, [0, 2, 3])
    # p1 wedge spectrogram, tungsten 2856 K; ticks 1.0 at row 54, 0.5 at row 116 (zero is above the frame bottom)
    xg = [(77, 400), (138, 450), (198, 500), (259, 550), (320, 600), (380, 650)]
    yg = [(54.3, 1.0), (115.7, 0.5)]
    fam = raster(job, 1, (542, 260), xg, yg, (16, 10, 440, 190), 1, "sensitivity", ["S"], start="left")
    write_csv(os.path.join(job.dir, "sensitivity_raster2018.csv"), ["nm", "S"], thin(fam["S"], 2.0), [1, 3])
    return files


def raster_second(job, page, size, xgrid, ygrid, area, name, label):
    """Like raster() for one curve, but uses the second bitmap of this size on the page."""
    imgs = [im for im in job.doc[page - 1].get_images(full=True) if (im[2], im[3]) == size]
    pix = pymupdf.Pixmap(job.doc, imgs[1][0])
    if pix.colorspace is None or pix.colorspace.n not in (1, 3) or pix.alpha:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    img = Image.frombytes("L" if pix.n == 1 else "RGB", (pix.width, pix.height), pix.samples).convert("L")
    c = RasterChart(img, xgrid, ygrid, name=name)
    cols, rows = RasterChart.grid_lines(img, (0, 0, img.width, img.height), frac=0.45)
    x0, y0, x1, y1 = area
    t = c.trace(1, x0, x1, y0, y1, start="left", skip_cols=grid_skip(cols))[0]
    out = {label: monotonic(c.to_data(t))}
    job.log.append(f"p{page} {name}: bitmap {size} (second), grid cols {cols}, rows {rows}; axis fit max resid "
                   f"x {np.max(abs(c.x.resid)):.4f}, y {np.max(abs(c.y.resid)):.4f}; points {len(t)}")
    if job.overlay_dir:
        overlay_raster(c, list(out.values()), os.path.join(job.overlay_dir, f"{job.stock_id}_{name}.png"), scale=2,
                       grid_vals=(sorted(v for _, v in xgrid), sorted(v for _, v in ygrid)))
    return out


def job_ilford_xp2_super(job):
    xg = [(8, 0.0), (35, 0.5), (63, 1.0), (90, 1.5), (117, 2.0), (145, 2.5), (172, 3.0), (199, 3.5), (227, 4.0), (253, 4.5)]
    yg = [(168, 0.0), (141, 0.5), (114, 1.0), (87, 1.5), (60, 2.0), (33, 2.5), (5, 3.0)]
    fam = raster(job, 3, (292, 210), xg, yg, (10, 7, 251, 166), 1, "curves", ["S"], start="left", min_run=2)
    job.curve_csv("curves.csv", thin(fam["S"], 0.03))
    # p2 wedge spectrogram: the same bitmap as HP5 Plus page 1 (identical pixels)
    xg = [(72, 400), (129, 450), (187, 500), (244, 550), (301, 600), (359, 650)]
    yg = [(72, 1.0), (129, 0.5)]
    fam = raster(job, 2, (515, 264), xg, yg, (15, 13, 416, 184), 1, "sensitivity", ["S"], start="left")
    write_csv(os.path.join(job.dir, "sensitivity_raster2018.csv"), ["nm", "S"], thin(fam["S"], 2.0), [1, 3])
    return {}


# --------------------------------------------------------------------------
# metadata transcribed from the sheets (tables are typed in, not traced)

T5 = [18, 20, 21, 22, 24]  # Kodak table columns: 65, 68, 70, 72, 75 F
NR = None  # "NR" (not recommended) or "-" (no value) in the sheet


def kodak_times(rows, temps=T5):
    """{developer: [minutes per temperature]} -> list of {developer, temp_c, minutes} rows (skips NR)."""
    out = []
    for dev, mins in rows.items():
        for t, m in zip(temps, mins):
            if m is not None:
                out.append({"developer": dev, "temp_c": t, "minutes": m})
    return out


def ilford_push(rows, temp_c, eis):
    """[(developer, dilution, [minutes per EI])] -> rows with ei (skips '-').
    An EI entry may be (ei, temp_c) when the table mixes temperatures."""
    out = []
    for dev, dil, mins in rows:
        for ei, m in zip(eis, mins):
            t = temp_c
            if isinstance(ei, tuple):
                ei, t = ei
            if m is not None:
                out.append({"ei": ei, "developer": dev, "dilution": dil, "temp_c": t, "minutes": m})
    return out


def formula_reciprocity(p, times=(1, 2, 4, 8, 15, 30, 60, 120)):
    """Ilford sheets give Ta = Tm^p for long exposures; rows computed from that formula."""
    return [{"t_s": t, "adjusted_t_s": round(t ** p, 1), "stops": round((p - 1) * math.log2(t), 2),
             "dev_change_pct": 0, "filter": "", "source": f"computed from printed formula Ta = Tm^{p}"} for t in times]


KODAK_CONTRAST_ADJ = {
    "note": "multiply the standard development time by the factor; * = add one stop exposure; diffusion enlarger",
    "columns": ["20% less contrast*", "normal", "20% more", "40% more"],
    "T-MAX and T-MAX RS": {"20": [0.9, 1.2, 1.4, None], "22": [0.8, 1.1, 1.3, 1.7], "24": [0.7, 1.0, 1.2, 1.5]},
    "D-76": {"18": [1.0, 1.2, 1.4, 1.6], "20": [0.8, 1.0, 1.2, 1.4], "21": [0.7, 0.9, 1.1, 1.3],
             "22": [0.7, 0.8, 1.0, 1.2], "24": [0.6, 0.7, 0.9, 1.0]},
    "HC-110 (B)": {"18": [0.7, 1.2, 1.6, 2.1], "20": [0.6, 1.0, 1.4, 1.8], "21": [0.6, 0.9, 1.3, 1.6],
                   "22": [0.5, 0.8, 1.2, 1.5], "24": [0.4, 0.7, 1.0, 1.3]},
}

KODAK_SENS_NOTE = ("sensitivity.csv = log10 of reciprocal exposure (erg/cm^2) giving net diffuse visual density 1.0 "
                   "above gross fog / D-min; sensitivity_d0.3.csv = same for density 0.3 above gross fog / D-min.")

META = {
    "kodak_tri_x_400": {
        "stock_id": "kodak_tri_x_400",
        "name": "Kodak Professional Tri-X 400 (400TX)",
        "maker": "Kodak Alaris",
        "documents": [{"title": "F-4017 Kodak Professional Tri-X 320 and 400 Films", "revision": "2021-10",
                       "url": "https://kodakprofessional.com/sites/default/files/wysiwyg/film/f4017_trix_320400.pdf",
                       "pages": [2, 3, 5, 6, 7, 8, 9]}],
        "method": "vector paths from the PDF (pymupdf get_drawings), axes fitted to tick labels",
        "log_h_axis": "log lux-seconds (printed in bar notation, 4-bar.0 = -4.0)",
        "log_h_ref": None,
        "densitometry": "diffuse visual",
        "facts": {
            "iso": 400,
            "ei_push": [1600, 3200],
            "base_thickness_um": None,
            "base": None,
            "antihalation": None,
            "rms48_at_1": 17,
            "rms_note": "diffuse rms granularity, net diffuse density 1.0, 48 um aperture, 12x; HC-110 (B) 20 C",
            "pgi": None,
            "gray_card_density": None,
            "contrast_index_aim": 0.56,
            "reciprocity": [
                {"t_s": 1e-5, "stops": 1.0, "adjusted_t_s": None, "dev_change_pct": 20, "filter": ""},
                {"t_s": 1e-4, "stops": 0.5, "adjusted_t_s": None, "dev_change_pct": 15, "filter": ""},
                {"t_s": 1e-3, "stops": 0.0, "adjusted_t_s": None, "dev_change_pct": 10, "filter": ""},
                {"t_s": 1e-2, "stops": 0.0, "adjusted_t_s": None, "dev_change_pct": 0, "filter": ""},
                {"t_s": 0.1, "stops": 0.0, "adjusted_t_s": None, "dev_change_pct": 0, "filter": ""},
                {"t_s": 1, "stops": 1.0, "adjusted_t_s": 2, "dev_change_pct": -10, "filter": ""},
                {"t_s": 10, "stops": 2.0, "adjusted_t_s": 50, "dev_change_pct": -20, "filter": ""},
                {"t_s": 100, "stops": 3.0, "adjusted_t_s": 1200, "dev_change_pct": -30, "filter": ""},
            ],
            "normal_dev_times": {
                "note": "400TX, starting points for contrast index 0.56; rotary tube = small tank values",
                "small_tank_30s_agitation": kodak_times({
                    "T-MAX": [6.75, 6, 5.75, 5.5, 4.75], "T-MAX RS": [4.75, 4.5, 4.25, 4, 3.5],
                    "HC-110 (B)": [4.5, 3.75, 3.5, 3, 2.5], "D-76": [8, 6.75, 6.25, 5.5, 4.75],
                    "D-76 (1:1)": [10.75, 9.75, 9, 8.5, 7.75], "XTOL": [8, 7, 6.25, 5.75, 4.75],
                    "XTOL (1:1)": [10, 9, 8.5, 8, 7.25]}),
                "large_tank_1min_agitation": kodak_times({
                    "T-MAX RS": [5.5, 5, 4.75, 4.5, 4], "HC-110 (B)": [5, 4.5, 4, 3.5, 3],
                    "D-76": [9.25, 7.75, 7, 6.5, 5.5], "D-76 (1:1)": [12.25, 11, 10.5, 9.75, 8.75],
                    "XTOL": [9.25, 8, 7.25, 6.5, 5.5], "XTOL (1:1)": [11.5, 10.5, 9.75, 9.25, 8.25]}),
                "rack_and_tank_22c": "EI 400/800: T-MAX RS 4-6 min, D-76 5-7 min, XTOL 5-7 min",
            },
            "push_table": {
                "note": "400TX. 1 stop under (EI 800) = normal processing. Rotary tube = small tank values.",
                "small_tank": [dict(r, ei=1600) for r in kodak_times({
                    "T-MAX": [9.5, 8.75, 8.25, 7.75, 7], "T-MAX RS": [8.5, 7.75, 7.25, 6.75, 6],
                    "HC-110 (B)": [7, 6, 5.5, 5, 4.25], "D-76": [11.25, 9.5, 8.75, 7.75, 6.5],
                    "D-76 (1:1)": [14.75, 13.25, 12.5, 11.75, 10.75], "XTOL": [11.25, 9.75, 8.75, 8, 6.75],
                    "XTOL (1:1)": [14.5, 13.25, 12.25, 11.5, 10.5]})]
                + [dict(r, ei=3200) for r in kodak_times({
                    "T-MAX": [NR, NR, NR, NR, 8.25], "T-MAX RS": [NR, 9.5, 9, 8.25, 7.5],
                    "D-76": [12.75, 11, 9.75, 9, 7.5], "D-76 (1:1)": [17.5, 16, 15, 14.25, 12.75],
                    "XTOL": [NR, 11.5, 10.5, 9.5, 8], "XTOL (1:1)": [NR, 15.5, 14.5, 13.75, 12.25]})],
                "large_tank": [dict(r, ei=1600) for r in kodak_times({
                    "T-MAX RS": [NR, 8.75, 8, 7.5, 7], "HC-110 (B)": [8, 6.75, 6.25, 5.5, 4.75],
                    "D-76": [12.5, 10.75, 9.75, 8.75, 7.5], "XTOL": [12.75, 11, 9.75, 9, 7.5]})]
                + [dict(r, ei=3200) for r in kodak_times({"XTOL": [15.25, 13, 11.75, 10.5, 9]})],
            },
            "sensitivity_effective_exposure_s": 0.5,
            "sensitivity_densities": [0.3, 1.0],
            "mtf_process": "D-76, large tank, diffuse visual",
            "other": ("Image structure (granularity) is for HC-110 (B) 20 C. Filter factors daylight/tungsten: "
                      "No.8 2/1.5, No.11 4/3, No.12 2.5/-, No.15 2.5/1.5, No.25 8/5, No.47 6/12, No.58 6/6, polarizer 2.5/2.5. "
                      "Tri-X 320 (320TXP) sheet data on pages 4-7, 9-10 not digitized (other stock)."),
        },
        "notes": ("p8: T-MAX developer curves 35 mm (curves_dev*_tmax.csv) and 120 (curves_dev*_tmax_120.csv), MTF, "
                  "spectral sensitivity. p9: D-76 large tank curves 35 mm (curves_dev*_d76.csv) and 120 (_120), "
                  "contrast index vs time (devtime_ci.csv, small tank 20 C). p2 reciprocity, p3 normal times, p6 push "
                  "tables, p7 granularity. curves.csv = curves_dev8_d76.csv (D-76 large tank 8 min, 35 mm): the sheet's "
                  "normal large-tank D-76 time at 20 C is 7 3/4 min; no curve is printed at exactly that time. "
                  "Base and anti-halation are not printed for 400TX. " + KODAK_SENS_NOTE +
                  " Curves end at the plot frame (log H 0.35) and sensitivity curves end at the frame bottom (0.0)."),
    },
    "kodak_tmax_100": {
        "stock_id": "kodak_tmax_100",
        "name": "Kodak Professional T-Max 100 (100TMX)",
        "maker": "Kodak Alaris",
        "documents": [{"title": "F-4016 Kodak Professional T-Max 100 Film", "revision": "2018-06",
                       "url": "https://imaging.kodakalaris.com/sites/default/files/files/products/f4016_tmax_100.pdf",
                       "pages": [1, 2, 3, 5, 6, 7, 8, 9]}],
        "method": "vector paths from the PDF (pymupdf get_drawings), axes fitted to tick labels",
        "log_h_axis": "log lux-seconds (printed in bar notation)",
        "log_h_ref": None,
        "densitometry": "diffuse visual",
        "facts": {
            "iso": 100,
            "base_thickness_um": None, "base": None, "antihalation": None,
            "rms48_at_1": 8,
            "rms_note": "diffuse rms granularity, net diffuse density 1.00, 48 um, 12x; D-76 20 C",
            "resolving_power_lpmm": {"toc_1.6": 63, "toc_1000": 200},
            "pgi": None, "gray_card_density": None,
            "reciprocity": [
                {"t_s": 1e-4, "stops": 1 / 3, "adjusted_t_s": None, "dev_change_pct": 0, "filter": ""},
                {"t_s": 1e-3, "stops": 0.0, "adjusted_t_s": None, "dev_change_pct": 0, "filter": ""},
                {"t_s": 1e-2, "stops": 0.0, "adjusted_t_s": None, "dev_change_pct": 0, "filter": ""},
                {"t_s": 0.1, "stops": 0.0, "adjusted_t_s": None, "dev_change_pct": 0, "filter": ""},
                {"t_s": 1, "stops": 1 / 3, "adjusted_t_s": None, "dev_change_pct": 0, "filter": ""},
                {"t_s": 10, "stops": 0.5, "adjusted_t_s": 15, "dev_change_pct": 0, "filter": ""},
                {"t_s": 100, "stops": 1.0, "adjusted_t_s": 200, "dev_change_pct": 0, "filter": ""},
            ],
            "normal_dev_times": {
                "note": "rolls; T-MAX (1:7), (1:9), T-MAX RS (1:7), (1:9) only at 24 C: 9.5, 13.5, 8.5, 12.5 min",
                "small_tank_30s_agitation": kodak_times({
                    "T-MAX (1:4)": [NR, 7.5, 7, 6.5, 6.25], "T-MAX RS": [NR, 8, 7.5, 7, 6.25],
                    "XTOL": [8.5, 7.5, 6.5, 6, 5], "XTOL (1:1)": [11.5, 9.5, 8.5, NR, 6.5],
                    "D-76": [7.5, 6.5, 5.5, 5, 4.25], "D-76 (1:1)": [11, 9.5, 8.5, 7.5, 6.25],
                    "HC-110 (B)": [6.5, 6, 5.5, 5, 4]}),
                "large_tank_rolls": kodak_times({
                    "T-MAX": [NR, 8.5, 8, 7.5, 7], "T-MAX RS": [NR, 8.75, 8.25, 7.75, 7],
                    "XTOL": [9.5, 8.25, 7.25, 6.5, 5.5], "D-76": [8.25, 7.25, 6.5, 5.75, 4.75],
                    "HC-110 (B)": [7.5, 6.5, 6, 5.25, 4.5]}),
                "rotary_tube_rolls": kodak_times({
                    "T-MAX (1:4)": [NR, 7.75, 7.25, 6.75, 6.25], "T-MAX RS": [NR, 7.75, 7.25, 6.75, 6.25],
                    "XTOL": [8.75, 7.25, 6.5, 5.75, 5], "XTOL (1:1)": [11.75, 9.75, 8.75, 7.75, 6.75],
                    "D-76": [7.5, 6.25, 5.75, 5.25, 4.25], "HC-110 (B)": [7, 5.75, 5.25, 4.75, 4]}),
                "rack_and_tank_22c": "EI 100/200: T-MAX RS or XTOL 6-8 min",
            },
            "push_table": {
                "note": "EI 200 = 1-stop push, EI 400 = 2-stop, EI 800 = 3-stop (all with push times)",
                "small_tank": ilford_push([
                    ("T-MAX", "", [7.5, 6.25, 12.25, 10, 11.75]), ("T-MAX RS", "", [8, 6.25, 12.25, 10, 11.75]),
                    ("XTOL", "", [7.5, 5, 9.5, 6.5, 7.25]), ("XTOL (1:1)", "", [9.5, 6.5, 12.25, 8.25, 9]),
                    ("D-76", "", [6.5, 4.25, 8.25, 5.5, NR]), ("HC-110 (B)", "", [6, 4, 11.5, 7.75, NR])],
                    None, [(200, 20), (200, 24), (400, 20), (400, 24), (800, 24)]),
                "large_tank_rolls": ilford_push([
                    ("T-MAX RS", "", [8.75, 7, NR, 11.25]), ("XTOL", "", [NR, NR, NR, 7.25])],
                    None, [(200, 20), (200, 24), (400, 20), (400, 24)]),
                "rotary_tube_rolls": ilford_push([
                    ("T-MAX", "", [7.75, 6.25, 12.25, 11.5, 10.75, 10, 11.75]),
                    ("T-MAX RS", "", [7.75, 6.25, 12.25, 11.5, 10.75, 10, 11.75]),
                    ("XTOL", "", [7.25, 5, 9.5, 8.5, 7.5, 6.5, 7.25]),
                    ("XTOL (1:1)", "", [9.75, 7.75, 12.25, NR, NR, 8.25, 9]),
                    ("D-76", "", [6.25, 4.25, 8.25, 7.5, 6.75, 5.5, NR]),
                    ("HC-110 (B)", "", [5.75, 4, 11.5, 10.25, 9.25, 7.75, NR])],
                    None, [(200, 20), (200, 24), (400, 20), (400, 21), (400, 22), (400, 24), (800, 24)]),
                "rack_and_tank_22c": "EI 200: T-MAX RS or XTOL 6-8 min; EI 400: 8-10 min",
            },
            "contrast_adjustment": KODAK_CONTRAST_ADJ,
            "sensitivity_effective_exposure_s": 1.4,
            "sensitivity_densities": [0.3, 1.0],
            "mtf_process": "D-76 small tank 20 C, tungsten exposure, diffuse visual",
            "other": "Characteristic curves: daylight exposure. Developer families on p8: D-76 small tank, T-MAX RS large tank, T-MAX small tank, all 20 C.",
        },
        "notes": ("p8: characteristic curves (3 developer families), MTF, spectral sensitivity; p9: contrast index vs "
                  "time for small tank (devtime_ci.csv), large tank, rotary tube, tray. p2 reciprocity, p3-6 times, "
                  "p7 contrast adjustment, p8 granularity. curves.csv = curves_dev6_d76.csv (sheet normal D-76 small "
                  "tank 20 C is 6 1/2 min; curves are printed at 6, 7.5, 10 min). The T-MAX developer 12 min curve "
                  "leaves the plot at D 3.0 (log H 0.39). " + KODAK_SENS_NOTE +
                  " Sensitivity y axis printed -2.0..2.0 in bar notation. Base / anti-halation not printed."),
    },
    "kodak_tmax_400": {
        "stock_id": "kodak_tmax_400",
        "name": "Kodak Professional T-Max 400 (400TMY)",
        "maker": "Kodak Alaris",
        "documents": [{"title": "F-4043 Kodak Professional T-Max 400 Film", "revision": "2016-02",
                       "url": "https://imaging.kodakalaris.com/sites/default/files/files/products/f4043_tmax_400.pdf",
                       "pages": [2, 3, 5, 6, 7, 8, 9]}],
        "method": "vector paths from the PDF (pymupdf get_drawings), axes fitted to tick labels",
        "log_h_axis": "log lux-seconds",
        "log_h_ref": None,
        "densitometry": "diffuse visual",
        "facts": {
            "iso": 400,
            "ei_by_developer": {"T-MAX": 400, "T-MAX RS": 400, "XTOL": 400, "XTOL (1:1)": 400, "D-76": 400,
                                "D-76 (1:1)": 400, "HC-110 (B)": 320},
            "ei_push": {"800": "normal processing", "1600": "2-stop push processing", "3200": "3-stop push processing"},
            "base_thickness_um": None, "base": None, "antihalation": None,
            "rms48_at_1": 10,
            "rms_note": "diffuse rms granularity, net diffuse density 1.00, 48 um, 12x; D-76 20 C",
            "resolving_power_lpmm": {"toc_1.6": 50, "toc_1000": 200},
            "pgi": None, "gray_card_density": None,
            "reciprocity": [
                {"t_s": 1e-4, "stops": 0.0, "adjusted_t_s": None, "dev_change_pct": 0, "filter": ""},
                {"t_s": 1e-3, "stops": 0.0, "adjusted_t_s": None, "dev_change_pct": 0, "filter": ""},
                {"t_s": 1e-2, "stops": 0.0, "adjusted_t_s": None, "dev_change_pct": 0, "filter": ""},
                {"t_s": 0.1, "stops": 0.0, "adjusted_t_s": None, "dev_change_pct": 0, "filter": ""},
                {"t_s": 1, "stops": 0.0, "adjusted_t_s": None, "dev_change_pct": 0, "filter": ""},
                {"t_s": 10, "stops": 1 / 3, "adjusted_t_s": None, "dev_change_pct": 0, "filter": ""},
                {"t_s": 100, "stops": 1.5, "adjusted_t_s": 300, "dev_change_pct": 0, "filter": ""},
            ],
            "normal_dev_times": {
                "note": "rolls; T-MAX (1:7), (1:9), T-MAX RS (1:7), (1:9) only at 24 C: 8.25, 13.75, 6.75, 11.25 min",
                "small_tank_30s_agitation": kodak_times({
                    "T-MAX (1:4)": [NR, 6.75, 6.25, 6, 5.5], "T-MAX RS": [NR, 5.75, 5.5, 5, 4.5],
                    "XTOL": [7.25, 6.5, 6.25, 5.75, 5.25], "XTOL (1:1)": [10.75, 9.25, 8.5, 7.75, 7],
                    "D-76": [8.25, 7.5, 6.75, 6.25, 5.5], "D-76 (1:1)": [11.25, 10.25, 9.5, 9, 8],
                    "HC-110 (B)": [6.25, 5.5, 5.25, 4.75, 4.5]}),
                "large_tank_rolls": kodak_times({
                    "T-MAX": [NR, 7.5, 7.25, 6.75, 6], "T-MAX RS": [NR, 6.5, 6, 5.75, 5],
                    "XTOL": [8.25, 7.5, 7, 6.5, 5.75], "D-76": [9.5, 8.25, 7.75, 7, 6.25],
                    "HC-110 (B)": [7, 6.25, 5.75, 5.5, 5]}),
                "rack_and_tank_22c": "EI 400/800: T-MAX RS or XTOL 6-8 min",
            },
            "push_table": {
                "note": "EI 800 needs no extra development. Rotary tube rolls = small tank values.",
                "small_tank": ilford_push([
                    ("T-MAX", "", [8.5, 7.25, 8.25]), ("T-MAX RS", "", [8.5, 6.25, 7.25]),
                    ("XTOL", "", [8.5, 6.5, 7.25]), ("XTOL (1:1)", "", [12.25, 9, 10]),
                    ("D-76", "", [9.25, 7, NR]), ("HC-110 (B)", "", [7.5, 6, NR])],
                    None, [(1600, 20), (1600, 24), (3200, 24)]),
                "large_tank": ilford_push([
                    ("T-MAX RS", "", [9.75, 7, NR, 8.25]), ("XTOL", "", [9.75, 7.5, 11, 8.25])],
                    None, [(1600, 20), (1600, 24), (3200, 20), (3200, 24)]),
                "rack_and_tank_22c": "EI 800: T-MAX RS or XTOL 6-8 min; EI 1600: 8-10 min",
            },
            "contrast_adjustment": KODAK_CONTRAST_ADJ,
            "sensitivity_effective_exposure_s": None,
            "sensitivity_densities": [0.3, 1.0],
            "mtf_process": "D-76 small tank 20 C, tungsten exposure, diffuse visual",
            "other": ("Characteristic curves: daylight exposure. Families on p8: D-76 small tank 20 C (6, 8, 11 min), "
                      "T-MAX developer small tank 24 C (5, 7, 9), T-MAX RS large tank 24 C (5, 7, 9). Sheet: blue "
                      "sensitivity slightly lower than other Kodak panchromatic films."),
        },
        "notes": ("p8: curves (labels at curve ends; assigned by curve height), CI small tank 20 C (devtime_ci.csv); "
                  "p9: CI large tank (temperatures per developer in legend), rotary tube, small tank 24 C, tray; "
                  "p7: MTF, sensitivity, granularity, contrast adjustment; p2 reciprocity and EI; p3 times; p5-6 push. "
                  "curves.csv = curves_dev8_d76.csv (normal D-76 small tank 20 C is 7 1/2 min; curves at 6, 8, 11). "
                  + KODAK_SENS_NOTE + " The sensitivity chart prints no effective exposure time. Base / "
                  "anti-halation not printed. devtime_ci_large_tank.csv: T-MAX RS at 24 C, others at 20 C."),
    },
}

ILFORD_NOTE = ("Official sheet from ilfordphoto.com (direct download returns HTTP 403 to scripts); the copy used is the "
               "Internet Archive capture of the same official URL. ")

META["ilford_hp5_plus"] = {
    "stock_id": "ilford_hp5_plus",
    "name": "Ilford HP5 Plus",
    "maker": "Harman technology (Ilford Photo)",
    "documents": [{"title": "HP5 Plus technical information", "revision": "2018-11",
                   "url": "https://www.ilfordphoto.com/amfile/file/download/file/1903/product/691",
                   "retrieved_from": "https://web.archive.org/web/2024id_/https://www.ilfordphoto.com/amfile/file/download/file/1903/product/691",
                   "pages": [1, 2, 3, 4, 5]}],
    "method": "raster trace of embedded bitmaps (column scan of dark runs), axes from grid lines and tick marks",
    "log_h_axis": "relative log exposure (no absolute exposure printed)",
    "log_h_ref": None,
    "densitometry": "not printed (density)",
    "facts": {
        "iso": 400,
        "ei_range": [400, 3200],
        "base_thickness_um": {"135": 125, "120": 110, "sheet": 180},
        "base": {"135": "acetate", "120": "clear acetate", "sheet": "polyester"},
        "antihalation": {"135": "not stated", "120": "anti-halation backing, clears in development",
                         "sheet": "anti-halation backing, clears in development"},
        "rms48_at_1": None, "pgi": None, "gray_card_density": None,
        "reciprocity_formula": "Ta = Tm^1.31 for exposures longer than 1/2 s; none from 1/2 to 1/10000 s",
        "reciprocity": formula_reciprocity(1.31),
        "push_table": {
            "note": "35 mm and roll film; spiral tank / deep tank / dip and dunk, intermittent agitation; "
                    "continuous agitation or rotary: reduce by up to 15%",
            "20c": ilford_push([
                ("ILFOTEC DD-X", "1+4", [NR, NR, NR, 9, 10, 13, 20]),
                ("ILFOSOL 3", "1+9", [5, NR, NR, 6.5, 13.5, NR, NR]),
                ("ILFOSOL 3", "1+14", [7, NR, NR, 11, 19.5, NR, NR]),
                ("ILFOTEC HC", "1+15", [NR, NR, NR, 3.5, 5, 7.5, 11]),
                ("ILFOTEC HC", "1+31", [NR, NR, NR, 6.5, 9.5, 14, NR]),
                ("ILFOTEC LC29", "1+9", [NR, NR, NR, 3.5, 5, 7.5, 11]),
                ("ILFOTEC LC29", "1+19", [NR, NR, NR, 6.5, 9.5, 14, NR]),
                ("ILFOTEC LC29", "1+29", [NR, NR, NR, 9, NR, NR, NR]),
                ("ID-11", "stock", [NR, NR, NR, 7.5, 10.5, 14, NR]),
                ("ID-11", "1+1", [NR, NR, NR, 13, 16.5, NR, NR]),
                ("ID-11", "1+3", [NR, NR, NR, 20, NR, NR, NR]),
                ("MICROPHEN", "stock", [NR, NR, NR, 6.5, 8, 11, 16]),
                ("MICROPHEN", "1+1", [NR, NR, NR, 12, 15, NR, NR]),
                ("MICROPHEN", "1+3", [NR, NR, NR, 23, NR, NR, NR]),
                ("PERCEPTOL", "stock", [NR, 13, NR, NR, NR, NR, NR]),
                ("PERCEPTOL", "1+1", [NR, NR, 18, NR, NR, NR, NR]),
                ("PERCEPTOL", "1+3", [NR, NR, 25, NR, NR, NR, NR]),
                ("Acufine", "stock", [NR, NR, NR, 4.5, 6.5, 9.5, NR]),
                ("Agfa Rodinal", "1+25", [NR, NR, NR, 6, 8, NR, NR]),
                ("Agfa Rodinal", "1+50", [NR, NR, NR, 11, NR, NR, NR]),
                ("Kodak D-76", "stock", [NR, NR, NR, 7.5, 9.5, 12.5, NR]),
                ("Kodak D-76", "1+1", [NR, NR, NR, 11, 13, NR, NR]),
                ("Kodak D-76", "1+3", [NR, NR, NR, 22, NR, NR, NR]),
                ("Kodak HC-110", "A", [NR, NR, NR, 2.5, 3.75, 5.5, 9.5]),
                ("Kodak HC-110", "B", [NR, NR, NR, 5, 7.5, 11, NR]),
                ("Kodak T-Max", "1+4", [NR, NR, NR, 6.5, 8, 9.5, 11.5]),
                ("Tetenal Ultrafin SF", "stock", [NR, NR, NR, 7.5, 10, NR, NR]),
                ("Tetenal Ultrafin SF", "1+1", [NR, NR, NR, 16, NR, NR, NR]),
                ("Tetenal Ultrafin Plus", "1+4", [NR, NR, NR, 7, 10, 13, NR]),
                ("Kodak Xtol", "stock", [NR, NR, NR, 8, 11, 14, 19]),
                ("Kodak Xtol", "1+1", [NR, NR, NR, 12, 17, NR, NR])],
                20, [200, 250, 320, 400, 800, 1600, 3200]),
            "dip_and_dunk_24c": ilford_push([
                ("ILFOTEC DD", "1+4", [7, 10, 14, 18]), ("Kodak T-Max RS", "stock", [4.5, 5, 7, NR]),
                ("Kodak Xtol", "stock", [7.5, 9.5, 12, 16])], 24, [400, 800, 1600, 3200]),
            "rt_rapid_26c_seconds": {"1+1+2": {"400": 60, "800": 75, "1600": 91, "3200": 108},
                                     "1+1+5": {"400": 70, "800": 95, "1600": 120, "3200": 166}},
            "accidental_low_ei": ilford_push([("PERCEPTOL", "stock", [9, 9, 11])], 20, [50, 100, 200]),
        },
        "other": ("Temperature conversion chart (p4) not digitized; sheet example: 6 min at 20 C -> 4 1/2 min at 23 C, "
                  "9 min at 16 C. EI range is from practical evaluation, not ISO foot speed."),
    },
    "notes": (ILFORD_NOTE + "p5: one characteristic curve, ILFOTEC HC 1+31, 6 1/2 min, 20 C, intermittent agitation "
              "(35 mm; 'also representative of roll and sheet'); written as curves.csv and "
              "curves_dev6.5_ilfotechc_1+31.csv. x axis is relative log exposure 0..4.5 (grid every 0.5); the zero "
              "is arbitrary. p1: wedge spectrogram to tungsten light 2850 K, y axis 'Sensitivity' with ticks 0.5 "
              "and 1.0 only (relative, assumed linear in the printed units; zero taken at the frame bottom which "
              "matches the tick spacing); not equal-energy log sensitivity. The spectrogram bitmap is byte-identical "
              "to the one in the XP2 Super sheet. No MTF, no granularity, no contrast-time chart, no per-time curve "
              "family in this sheet. Reciprocity rows are computed from the printed formula."),
}

META["ilford_delta_3200"] = {
    "stock_id": "ilford_delta_3200",
    "name": "Ilford Delta 3200 Professional",
    "maker": "Harman technology (Ilford Photo)",
    "documents": [{"title": "Delta 3200 Professional technical information", "revision": "2018-11",
                   "url": "https://www.ilfordphoto.com/amfile/file/download/file/1913/product/682",
                   "retrieved_from": "https://web.archive.org/web/2024id_/https://www.ilfordphoto.com/amfile/file/download/file/1913/product/682",
                   "pages": [1, 2, 3, 4, 5]}],
    "method": "raster trace of embedded bitmaps (column scan of dark runs), axes from grid lines and tick marks",
    "log_h_axis": "relative log exposure (no absolute exposure printed)",
    "log_h_ref": None,
    "densitometry": "not printed (density)",
    "facts": {
        "iso": 1000,
        "iso_note": "ISO 1000/31 to daylight, ID-11 20 C intermittent agitation; nominal EI 3200",
        "ei_nominal": 3200,
        "ei_range": [400, 6400],
        "ei_recommended": [1600, 6400],
        "ei_max_with_tests": 25000,
        "base_thickness_um": {"135": 125, "120": 125},
        "base": {"135": "acetate", "120": "clear acetate"},
        "antihalation": "not stated",
        "rms48_at_1": None, "pgi": None, "gray_card_density": None,
        "reciprocity_formula": "Ta = Tm^1.33 for exposures longer than 1 s (sheet also says none needed from 1/2 to 1/10000 s)",
        "reciprocity": formula_reciprocity(1.33),
        "push_table": {
            "note": "35 mm and roll film; * = recommended developers (DD-X, MICROPHEN)",
            "20c": ilford_push([
                ("ILFOTEC DD-X", "1+4", [6, 7, 8, 9.5, 12.5, 17]),
                ("ILFOSOL 3", "1+9", [6, 7.5, 10, 11, 18, NR]),
                ("ILFOSOL 3", "1+14", [11, 13, 15.5, 17, 23, NR]),
                ("ILFOTEC HC", "1+15", [NR, NR, 5, 8, 13, NR]),
                ("ILFOTEC HC", "1+31", [6, 7.5, 9, 14.5, NR, NR]),
                ("ILFOTEC LC29", "1+9", [NR, NR, 5, 8, 13, NR]),
                ("ILFOTEC LC29", "1+19", [6, 7.5, 9, 14.5, NR, NR]),
                ("ID-11", "stock", [7, 8, 9.5, 10.5, 13, 17]),
                ("MICROPHEN", "stock", [6, 7, 8, 9, 12, 16.5]),
                ("PERCEPTOL", "stock", [11, 13, 15, 18, NR, NR]),
                ("Rodinal", "1+25", [5.5, 7, 9, 11, 20, NR]),
                ("Kodak D-76", "stock", [7, 8, 9.5, 10.5, 13, 17]),
                ("Kodak HC-110", "A", [NR, NR, 5, 8, 13, NR]),
                ("Kodak HC-110", "B", [6, 7.5, 9, 14.5, NR, NR]),
                ("Kodak T-Max", "1+4", [5.5, 6.5, 7.5, 8.5, 11, 14]),
                ("Kodak Xtol", "stock", [5, 6, 6.5, 7.5, 10, 12.5])],
                20, [400, 800, 1600, 3200, 6400, 12500]),
            "24c": ilford_push([
                ("ILFOTEC DD-X", "1+4", [NR, 5, 6, 7, 9, 12]),
                ("ILFOSOL 3", "1+9", [5.5, 7, 8, 9, 15.5, NR]),
                ("ILFOSOL 3", "1+14", [7, 8, 10, 11, 19, NR]),
                ("ILFOTEC HC", "1+15", [NR, NR, NR, 5.5, 8.5, NR]),
                ("ILFOTEC HC", "1+31", [5, 6, 7, 10.5, NR, NR]),
                ("ILFOTEC LC29", "1+9", [NR, NR, NR, 5.5, 8.5, NR]),
                ("ILFOTEC LC29", "1+19", [5, 6, 7, 10.5, NR, NR]),
                ("ID-11", "stock", [6, 7, 8, 9, 11, 13.5]),
                ("MICROPHEN", "stock", [NR, 5, 6, 7, 9.5, 13.5]),
                ("PERCEPTOL", "stock", [9.5, 10.5, 12, 15.5, NR, NR]),
                ("Rodinal", "1+25", [NR, NR, 5.5, 7.5, 15, NR]),
                ("Kodak D-76", "stock", [6, 7, 8, 9, 11, 13.5]),
                ("Kodak HC-110", "A", [NR, NR, NR, 5.5, 8.5, NR]),
                ("Kodak HC-110", "B", [5, 6, 7, 10.5, NR, NR]),
                ("Kodak T-Max", "1+4", [NR, 5.5, 6.5, 7.5, 9.5, 13]),
                ("Kodak Xtol", "stock", [NR, 5.5, 6, 7, 9, 11])],
                24, [400, 800, 1600, 3200, 6400, 12500]),
            "dip_and_dunk_24c": ilford_push([
                ("ILFOTEC DD", "1+4", [8, 8.5, 9.5, 10.5, 13.5, 19]),
                ("Kodak T-Max RS", "stock", [4, 4.5, 5, 6.5, 8.5, 10.5]),
                ("Kodak Xtol", "stock", [8, 9, 10.5, 13.5, 17.5, 23])], 24, [400, 800, 1600, 3200, 6400, 12500]),
            "rt_rapid_26c_seconds": {"1+1+2": {"400": 54, "800": 65, "1600": 73, "3200": 84, "6400": 104},
                                     "1+1+5": {"400": 95, "800": 108, "1600": 120, "3200": 153, "6400": 176}},
            "ei_25000": ilford_push([("ILFOTEC DD-X", "1+4", [25]), ("MICROPHEN", "stock", [22])], 20, [25000])
            + ilford_push([("ILFOTEC DD-X", "1+4", [17]), ("MICROPHEN", "stock", [17.5])], 24, [25000]),
        },
        "gbar_note": "devtime_gbar.csv: contrast = average gradient G-bar (as printed) vs development time, 20 C",
        "other": ("Temperature conversion chart (p5) not digitized; sheet example: 12 min at 20 C -> 10 min at 22 C, "
                  "15 min at 18 C."),
    },
    "notes": (ILFORD_NOTE + "p5: characteristic curves in ILFOTEC DD-X 1+4 and MICROPHEN stock, 7, 9, 12, 16 min, "
              "20 C (curves_dev<min>_ddx.csv, curves_dev<min>_microphen.csv); contrast (G-bar) vs time for both "
              "(devtime_gbar.csv). curves.csv = curves_dev9_ddx.csv: the sheet's DD-X 1+4 time for EI 3200 at 20 C "
              "is 9 1/2 min; 9 min is the nearest printed curve. x = relative log exposure (0..4.5, grid every 0.5); "
              "the zero is arbitrary and the DD-X and MICROPHEN charts may not share the same zero. In the toe "
              "(log E < 1) the four curves overlap into one thick band; there they were spread inside the band in "
              "order, so the fog of each time is uncertain by about 0.03 D. p1: wedge spectrogram to tungsten "
              "2856 K, 'Sensitivity' ticks 0.5 and 1.0 only; the zero from the tick spacing is above the frame "
              "bottom, so the ends of the trace go below 0 (to about -0.1); relative units, not equal-energy log "
              "sensitivity. No MTF or granularity in the sheet. Reciprocity rows computed from the printed formula."),
}

META["ilford_xp2_super"] = {
    "stock_id": "ilford_xp2_super",
    "name": "Ilford XP2 Super",
    "maker": "Harman technology (Ilford Photo)",
    "documents": [{"title": "XP2 Super technical information", "revision": "2018-11",
                   "url": "https://www.ilfordphoto.com/amfile/file/download/file/1909/product/703",
                   "retrieved_from": "https://web.archive.org/web/2024id_/https://www.ilfordphoto.com/amfile/file/download/file/1909/product/703",
                   "pages": [1, 2, 3]}],
    "method": "raster trace of embedded bitmaps (column scan of dark runs), axes from grid lines and tick marks",
    "log_h_axis": "relative log exposure (no absolute exposure printed)",
    "log_h_ref": None,
    "densitometry": "not printed (density); dye image",
    "facts": {
        "iso": 400,
        "ei_range": [50, 800],
        "ei_guide": {"best overall": 400, "finer grain": 200, "finest grain (denser negatives)": 50, "max": 800},
        "process": "C-41 standard; replenish as an ISO 200 colour negative film",
        "push": "not recommended (no practical speed gain); EI 800 with standard processing",
        "base_thickness_um": {"135": 125, "120": 110},
        "base": {"135": "acetate", "120": "clear acetate"},
        "antihalation": {"135": "not stated", "120": "anti-halation backing, clears in development"},
        "rms48_at_1": None, "pgi": None, "gray_card_density": None,
        "reciprocity_formula": "Ta = Tm^1.31 for exposures longer than 1 s; none from 1 to 1/10000 s",
        "reciprocity": formula_reciprocity(1.31),
        "other": ("Chromogenic dye image; negatives pink / red-brown; contrast nearly the same with condenser and "
                  "diffuser enlargers. Digital ICE usable. The sheet has no spectral dye density, no MTF and no "
                  "granularity data."),
    },
    "notes": (ILFORD_NOTE + "p3: one characteristic curve, standard C-41, 35 mm and roll film (curves.csv). The "
              "bitmap is small (292 x 210 px, about 54 px per log E unit), so read accuracy is about +-0.02 in both "
              "axes. x = relative log exposure (0..4.5), arbitrary zero. p2: wedge spectrogram to tungsten 2856 K; "
              "the bitmap is byte-identical to the HP5 Plus spectrogram (which the HP5 sheet labels 2850 K), so "
              "sensitivity.csv equals the HP5 Plus file; relative 'Sensitivity' units, ticks 0.5 and 1.0 only. "
              "Spectral dye / silver density: not printed. Reciprocity rows computed from the printed formula."),
}


# --------------------------------------------------------------------------
# vector wedge spectrograms from the older Ilford sheets (2001-2004)
#
# The 2018 sheets carry the spectrograms as small bitmaps (traced above into
# sensitivity_raster2018.csv; HP5 Plus and XP2 Super are the same bitmap). The
# older sheets draw them as vector paths with tick marks: x ticks 400..650 nm,
# y ticks 0.5 and 1.0 ("Sensitivity", relative). Run after the stock job:
#   digitize_bw.py spectrogram <stock_id> <old pdf>
# It writes sensitivity.csv (nm, S) and records the source in meta.json.

SPECTRO = {
    # stock: (page, x tick positions for 400..650 nm, (y of 1.0, y of 0.5) or None, frame bottom y, doc)
    "ilford_hp5_plus": (1, [353.3, 379.5, 405.6, 431.7, 457.7, 483.9], (437.9, 463.5), 489.7,
                        {"title": "ILFORD HP5 PLUS technical information (July 2004)",
                         "url": "https://www.125px.com/docs/film/ilford/HP5+-200407.pdf", "revision": "2004-07", "pages": [1]}),
    "ilford_delta_3200": (1, [354.1, 380.1, 406.1, 432.1, 458.0, 484.0], (298.7, 325.0), 357.8,
                          {"title": "ILFORD DELTA 3200 PROFESSIONAL technical information (September 2002)",
                           "url": "https://www.125px.com/docs/film/ilford/Delta_3200-200209.pdf", "revision": "2002-09", "pages": [1]}),
    # XP2 2001: no y ticks; same frame height (79.4 pt) and layout as HP5 2004, so the HP5 scale (1.0 at 51.8 pt above
    # the frame bottom) is used
    "ilford_xp2_super": (2, [113.8, 139.9, 166.0, 192.1, 218.1, 244.2], None, 197.0,
                         {"title": "ILFORD XP2 SUPER technical information (2001)",
                          "url": "https://www.125px.com/docs/film/ilford/XP2_Super-200101.pdf", "revision": "2001", "pages": [2]}),
}


def spectrogram(stock_id, pdf, overlay_dir=None):
    page, xt, yt, bottom, doc_entry = SPECTRO[stock_id]
    doc = pymupdf.open(pdf)
    p = doc[page - 1]
    nm = np.array([400, 450, 500, 550, 600, 650], float)
    ax = np.polyfit(xt, nm, 1)
    if yt is not None:
        y1, y05 = yt
        per = (y05 - y1) / 0.5  # points per 1.0
        zero = y1 + per
    else:
        per, zero = 51.8, bottom
    pts = []
    for d in p.get_drawings():
        w = d.get("width") or 0
        r = d["rect"]
        if d.get("color") is None or abs(w - 1.5) > 0.06 or not (min(xt) - 40 < r.x0 and r.x1 < max(xt) + 40) or abs(r.y1 - bottom) > 15:
            continue
        for it in d["items"]:
            if it[0] == "l":
                pts += [(it[1].x, it[1].y), (it[2].x, it[2].y)]
            elif it[0] == "c":
                a, b, c, e = it[1], it[2], it[3], it[4]
                for t in np.linspace(0, 1, 12):
                    u = 1 - t
                    pts.append((u**3 * a.x + 3 * u * u * t * b.x + 3 * u * t * t * c.x + t**3 * e.x,
                                u**3 * a.y + 3 * u * u * t * b.y + 3 * u * t * t * c.y + t**3 * e.y))
    pts = np.array(pts)
    x = np.polyval(ax, pts[:, 0])
    y = (zero - pts[:, 1]) / per
    o = np.argsort(x)
    x, y = x[o], y[o]
    g = np.arange(math.ceil(x.min() / 2) * 2, math.floor(x.max() / 2) * 2 + 1e-9, 2.0)
    v = np.interp(g, x, y)
    rows = [(a, b) for a, b in zip(g, v)]
    sdir = os.path.join(OUT_ROOT, stock_id)
    write_csv(os.path.join(sdir, "sensitivity.csv"), ["nm", "S"], rows, [1, 3])
    mp = os.path.join(sdir, "meta.json")
    meta = json.load(open(mp))
    if not any(d.get("url") == doc_entry["url"] for d in meta["documents"]):
        meta["documents"].append(doc_entry)
    meta["sensitivity_source"] = (
        f"sensitivity.csv: vector trace of the 'Wedge spectrogram to tungsten light (2850K)' in {doc_entry['title']} p{page} "
        f"(x from the 400-650 nm tick marks, fit resid {np.max(np.abs(np.polyval(ax, xt) - nm)):.2f} nm; y in the printed "
        + ("relative 'Sensitivity' units from the 0.5 / 1.0 tick marks" if yt is not None else
           "units of the HP5 Plus 2004 sheet (same frame size; no y ticks printed)")
        + "). Still relative units and still including the 2850 K source spectrum; the 2018 raster trace is kept as "
          "sensitivity_raster2018.csv for comparison")
    write_meta(sdir, meta)
    print(stock_id, f"{len(pts)} points, S {np.nanmin(v):.3f}..{np.nanmax(v):.3f} over {g[0]:g}-{g[-1]:g} nm")
    if overlay_dir:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        old = os.path.join(sdir, "sensitivity_raster2018.csv")
        fig, axp = plt.subplots(figsize=(6, 3))
        axp.plot(g, v, label="2001-2004 vector")
        if os.path.exists(old):
            t = np.genfromtxt(old, delimiter=",", names=True)
            axp.plot(t["nm"], t["S"], ".", ms=2, label="2018 raster")
        axp.legend(); axp.set_title(stock_id)
        fig.savefig(os.path.join(overlay_dir, f"{stock_id}_spectrogram.png"), dpi=100)


def main(argv):
    """digitize_bw.py <stock_id> <pdf> [--overlay DIR] | spectrogram <stock_id> <old pdf> [--overlay DIR]"""
    if argv[0] == "spectrogram":
        spectrogram(argv[1], argv[2], argv[argv.index("--overlay") + 1] if "--overlay" in argv else None)
        return
    stock_id, pdf = argv[0], argv[1]
    ov = argv[argv.index("--overlay") + 1] if "--overlay" in argv else None
    job = Job(stock_id, pdf, ov)
    files = globals()["job_" + stock_id](job)
    meta = json.loads(json.dumps(META[stock_id]))
    if files:
        meta["facts"]["dev_times"] = files
    meta["calibration"] = job.log
    write_meta(job.dir, meta)
    print("\n".join(job.log))


if __name__ == "__main__":
    main(sys.argv[1:])
