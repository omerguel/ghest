"""Access to the digitized datasheet tables in tools/filmdata/digitized/<id>/."""
import csv
import glob
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "digitized")


def path(stock_id, name=""):
    return os.path.join(ROOT, stock_id, name)


def has(stock_id, name="meta.json"):
    return os.path.exists(path(stock_id, name))


def meta(stock_id):
    if not has(stock_id):
        return {}
    with open(path(stock_id, "meta.json")) as f:
        return json.load(f)


def facts(stock_id):
    return meta(stock_id).get("facts", {}) or {}


def table(stock_id, name):
    """CSV as {column: float array}, empty cells as NaN. None if missing."""
    p = path(stock_id, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        rows = list(csv.reader(r for r in f if r.strip() and not r.lstrip().startswith("#")))
    head = [h.strip() for h in rows[0]]
    cols = {h: [] for h in head}
    for row in rows[1:]:
        row = row + [""] * (len(head) - len(row))
        for h, v in zip(head, row):
            v = v.strip()
            try:
                cols[h].append(float(v) if v else np.nan)
            except ValueError:
                cols[h].append(np.nan)
    return {h: np.array(v, dtype=float) for h, v in cols.items()}


def curve_files(stock_id, prefix="curves"):
    return sorted(os.path.basename(p) for p in glob.glob(path(stock_id, prefix + "*.csv")))


def series(tab, xkey, ykey):
    """Valid, sorted, de-duplicated (x, y) of one column."""
    x, y = tab[xkey], tab[ykey]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    if len(x) == 0:
        return x, y
    keep = np.concatenate([[True], np.diff(x) > 1e-9])
    return x[keep], y[keep]
