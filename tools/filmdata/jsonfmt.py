"""Stable, diff-friendly JSON writer for the film data files.

Objects: one key per line. Arrays of numbers: one line. Arrays of arrays of
numbers: one inner array per line. Numbers: fixed decimals, trailing zeros
removed, so a re-run with the same input gives the same bytes.
"""
import json
import math

import numpy as np


class Num(float):
    """A float that remembers how many decimals to print."""

    def __new__(cls, v, d):
        o = float.__new__(cls, v)
        o.d = d
        return o


def r(x, d=4):
    """Round a scalar or (nested) array to d decimals for output."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v, d) for v in x]
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"non-finite value {v}")
    return Num(v, d)


def _num(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    d = getattr(v, "d", 6)
    s = f"{float(v):.{d}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s


def _is_num(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _scalar(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if _is_num(v):
        return _num(v)
    return json.dumps(v, ensure_ascii=False)


def _dump(v, ind):
    pad = "\t" * ind
    if isinstance(v, dict):
        if not v:
            return "{}"
        items = [f'{pad}\t{json.dumps(k)}: {_dump(x, ind + 1)}' for k, x in v.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(v, (list, tuple)):
        if not v:
            return "[]"
        if all(_is_num(x) for x in v):
            return "[" + ", ".join(_num(x) for x in v) + "]"
        if all(not isinstance(x, (dict, list, tuple)) for x in v):
            return "[" + ", ".join(_scalar(x) for x in v) + "]"
        items = [pad + "\t" + _dump(x, ind + 1) for x in v]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return _scalar(v)


def dump_json(v):
    return _dump(v, 0) + "\n"
