#!/usr/bin/env python3
"""Tests for tools/mcp/ghest_analysis.py. Standard library only.

Run: python3 tools/mcp/test_analysis.py
"""

import json
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ghest_analysis as ga  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic images and fake providers

def mk(w, h, fn):
    out = bytearray()
    for y in range(h):
        for x in range(w):
            out += bytes(fn(x, y))
    return (w, h, bytes(out))


def solid(w, h, rgb):
    return (w, h, bytes(rgb) * (w * h))


def gray_gradient(w, h, start=0, end=255):
    def fn(x, y):
        v = int(round(start + (end - start) * x / max(1, w - 1)))
        v = max(0, min(255, v))
        return (v, v, v)
    return mk(w, h, fn)


def color_ramp(w, h, start, end, tint=(0, 0, 0)):
    def fn(x, y):
        v = int(round(start + (end - start) * x / max(1, w - 1)))
        return tuple(max(0, min(255, v + t)) for t in tint)
    return mk(w, h, fn)


def quadrants(w, h):
    colors = [(255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 255, 0)]

    def fn(x, y):
        idx = (1 if x >= w // 2 else 0) + (2 if y >= h // 2 else 0)
        return colors[idx]
    return mk(w, h, fn)


def noise_image(w, h, sigma, seed=1, base=128):
    rng = random.Random(seed)
    out = bytearray()
    for _ in range(w * h):
        v = int(round(base + rng.gauss(0.0, sigma)))
        v = max(0, min(255, v))
        out += bytes((v, v, v))
    return (w, h, bytes(out))


class Provider:
    def __init__(self):
        self.images = {}
        self.calls = []

    def render(self, **kwargs):
        self.calls.append(dict(kwargs))
        key = kwargs.get("photo", "render")
        img = self.images.get(key, self.images.get("render"))
        if isinstance(img, Exception):
            raise img
        if img is None:
            raise KeyError("no image for %r" % key)
        return img

    def reference(self, path, max_size):
        self.calls.append(("reference", path, max_size))
        img = self.images.get(path)
        if isinstance(img, Exception):
            raise img
        if img is None:
            raise KeyError("no reference for %r" % path)
        return img


ALLOWED_PATCH_KEYS = {
    "exposure", "contrast", "highlights", "shadows", "whites", "blacks",
    "vibrance", "saturation", "curve_rgb", "grade_global", "grade_shadows",
    "grade_midtones", "grade_highlights", "grain_amount", "grain_size",
    "grain_roughness", "hsl",
}
SLIDER_RANGES = {
    "exposure": (-5, 5),
    "contrast": (-100, 100),
    "highlights": (-100, 100),
    "shadows": (-100, 100),
    "whites": (-100, 100),
    "blacks": (-100, 100),
    "vibrance": (-100, 100),
    "saturation": (-100, 100),
    "grain_amount": (0, 100),
    "grain_size": (0, 100),
    "grain_roughness": (0, 100),
}
HSL_BANDS = {"red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"}


def assert_valid_patch(tc, patch):
    tc.assertIsInstance(patch, dict)
    tc.assertTrue(set(patch) <= ALLOWED_PATCH_KEYS, msg="unknown patch keys: %s" % (set(patch) - ALLOWED_PATCH_KEYS))
    for key, (lo, hi) in SLIDER_RANGES.items():
        if key in patch:
            v = patch[key]
            tc.assertIsInstance(v, (int, float))
            tc.assertNotIsInstance(v, bool)
            tc.assertTrue(math.isfinite(v))
            tc.assertGreaterEqual(v, lo, msg=key)
            tc.assertLessEqual(v, hi, msg=key)
    curve = patch["curve_rgb"]
    tc.assertIsInstance(curve, list)
    tc.assertGreaterEqual(len(curve), 2)
    tc.assertLessEqual(len(curve), 16)
    prev_x = -1.0
    for point in curve:
        tc.assertIsInstance(point, list)
        tc.assertEqual(len(point), 2)
        x, y = point
        tc.assertTrue(0.0 <= x <= 1.0)
        tc.assertTrue(0.0 <= y <= 1.0)
        tc.assertGreater(x, prev_x, msg="curve x must increase")
        prev_x = x
    for wkey in ("grade_global", "grade_shadows", "grade_midtones", "grade_highlights"):
        wheel = patch[wkey]
        tc.assertEqual(set(wheel), {"hue", "saturation", "luminance"})
        tc.assertTrue(0.0 <= wheel["hue"] <= 360.0)
        tc.assertTrue(0.0 <= wheel["saturation"] <= 100.0)
        tc.assertTrue(-100.0 <= wheel["luminance"] <= 100.0)
        if wheel["saturation"] == 0.0:
            tc.assertEqual(wheel["hue"], 0.0)
    if "hsl" in patch:
        hsl = patch["hsl"]
        tc.assertIsInstance(hsl, dict)
        tc.assertTrue(set(hsl) <= HSL_BANDS)
        for band, vals in hsl.items():
            tc.assertEqual(set(vals), {"hue", "saturation", "luminance"})
            for v in vals.values():
                tc.assertTrue(-100.0 <= v <= 100.0)


def lin(v01):
    return v01 / 12.92 if v01 <= 0.04045 else ((v01 + 0.055) / 1.055) ** 2.4


# ---------------------------------------------------------------------------
# Tests

class ToolsContractTest(unittest.TestCase):
    def test_tools_list(self):
        names = [t["name"] for t in ga.TOOLS]
        expected = {
            "ghest_analyze", "ghest_palette", "ghest_histogram", "ghest_sample",
            "ghest_waveform", "ghest_vectorscope", "ghest_analyze_reference",
            "ghest_compare_reference", "ghest_match_palette",
        }
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), expected)
        for tool in ga.TOOLS:
            self.assertTrue(tool["name"].startswith("ghest_"))
            self.assertTrue(tool["description"])
            schema = tool["inputSchema"]
            self.assertEqual(schema["type"], "object")
            self.assertIsInstance(schema["properties"], dict)
        json.dumps(ga.TOOLS)
        by_name = {t["name"]: t for t in ga.TOOLS}
        self.assertEqual(set(by_name["ghest_sample"]["inputSchema"]["required"]), {"x", "y"})
        for name in ("ghest_analyze_reference", "ghest_compare_reference", "ghest_match_palette"):
            self.assertIn("path", by_name[name]["inputSchema"]["required"])


class ValidationTest(unittest.TestCase):
    def setUp(self):
        self.p = Provider()
        self.p.images["render"] = solid(8, 8, (100, 100, 100))
        self.p.images["ref"] = solid(8, 8, (120, 100, 80))

    def call(self, name, args, render=True, reference=True):
        return ga.handle(
            name, args,
            self.p.render if render else None,
            self.p.reference if reference else None,
        )

    def bad(self, name, args, render=True, reference=True):
        with self.assertRaises(ValueError):
            self.call(name, args, render, reference)

    def test_unknown_tools_and_args(self):
        self.bad("ghest_nope", {})
        self.bad(123, {})
        with self.assertRaises(ValueError):
            ga.handle("ghest_analyze", [], self.p.render, self.p.reference)
        with self.assertRaises(ValueError):
            ga.handle("ghest_analyze", "x", self.p.render, self.p.reference)
        self.bad("ghest_analyze", {"foo": 1})
        self.bad("ghest_palette", {"bins": 16})
        self.bad("ghest_sample", {"x": 0.5, "y": 0.5, "k": 2})

    def test_render_option_validation(self):
        for ms in ("512", True, 0, 15, 4097, 512.0):
            self.bad("ghest_analyze", {"max_size": ms})
        for region in (
            [0, 0, 1], [0, 0, 0, 1], [0.8, 0, 0.3, 1], [0, 0.9, 1, 0.2],
            [-0.1, 0, 0.5, 0.5], [0, 0, 1.0, 1.0, 1.0], "all", [0, 0, True, 1],
        ):
            self.bad("ghest_analyze", {"region": region})
        self.bad("ghest_analyze", {"before": "yes"})
        self.bad("ghest_analyze", {"before": 1})
        self.bad("ghest_analyze", {"patch": []})
        self.bad("ghest_analyze", {"photo": ""})
        self.bad("ghest_analyze", {"photo": 12})
        self.bad("ghest_analyze", {"revision": True})
        self.bad("ghest_analyze", {"revision": 1.5})
        self.bad("ghest_analyze", {"revision": ""})

    def test_tool_specific_validation(self):
        self.bad("ghest_palette", {"k": 0})
        self.bad("ghest_palette", {"k": 17})
        self.bad("ghest_palette", {"k": True})
        self.bad("ghest_histogram", {"bins": 3})
        self.bad("ghest_histogram", {"bins": 257})
        self.bad("ghest_histograms", {"bins": 3})  # plural alias stays internal
        self.bad("ghest_waveform", {"include_grid": "yes"})
        self.bad("ghest_vectorscope", {"include_grid": 1})
        self.bad("ghest_sample", {"x": 0.5})
        self.bad("ghest_sample", {"y": 0.5})
        self.bad("ghest_sample", {"x": 1.1, "y": 0.5})
        self.bad("ghest_sample", {"x": 0.5, "y": -0.1})
        self.bad("ghest_sample", {"x": "0.5", "y": 0.5})
        self.bad("ghest_sample", {"x": 0.5, "y": 0.5, "radius": -1})
        self.bad("ghest_sample", {"x": 0.5, "y": 0.5, "radius": 65})
        self.bad("ghest_sample", {"x": 0.5, "y": 0.5, "radius": 1.5})
        self.bad("ghest_waveform", {"cols": 7})
        self.bad("ghest_waveform", {"cols": 129})
        self.bad("ghest_waveform", {"levels": 7})
        self.bad("ghest_waveform", {"levels": 65})
        self.bad("ghest_waveform", {"channels": "red"})
        self.bad("ghest_vectorscope", {"grid": 15})
        self.bad("ghest_vectorscope", {"grid": 129})
        self.bad("ghest_match_palette", {"path": "ref", "strength": -0.1})
        self.bad("ghest_match_palette", {"path": "ref", "strength": 1.1})
        self.bad("ghest_match_palette", {"path": "ref", "strength": True})
        self.bad("ghest_compare_reference", {"path": "ref", "k": 0})
        self.bad("ghest_analyze_reference", {"path": "ref", "k": 17})

    def test_reference_validation(self):
        self.bad("ghest_analyze_reference", {})
        self.bad("ghest_analyze_reference", {"path": ""})
        self.bad("ghest_analyze_reference", {"path": 12})
        self.bad("ghest_analyze_reference", {"path": "ref", "reference": "ref"})
        self.bad("ghest_analyze_reference", {"path": "ref"}, reference=False)
        self.bad("ghest_compare_reference", {"path": "ref"}, render=False)
        self.bad("ghest_match_palette", {"path": "ref"}, render=False)
        self.bad("ghest_match_palette", {"path": "ref"}, reference=False)
        self.bad("ghest_analyze", {}, render=False)
        self.bad("ghest_analyze_reference", {"path": "ref", "foo": 1})
        self.bad("ghest_compare_reference", {"path": "ref", "before": "no"})

    def test_provider_errors_become_value_error(self):
        self.p.images["render"] = (8, 8, b"short")
        self.bad("ghest_analyze", {})
        self.p.images["render"] = (8, 8)
        self.bad("ghest_analyze", {})
        self.p.images["render"] = (8, 0, b"")
        self.bad("ghest_analyze", {})
        self.p.images["render"] = (8, 8, "not bytes")
        self.bad("ghest_analyze", {})
        self.p.images["render"] = RuntimeError("boom")
        self.bad("ghest_analyze", {})
        self.p.images["render"] = solid(8, 8, (1, 2, 3))
        self.p.images["ref"] = OSError("missing")
        self.bad("ghest_analyze_reference", {"path": "ref"})
        self.p.images["ref"] = ValueError("bad image")
        self.bad("ghest_analyze_reference", {"path": "ref"})
        self.p.images["ref"] = (4, 4, b"x")
        self.bad("ghest_analyze_reference", {"path": "ref"})


class AnalyzeTest(unittest.TestCase):
    def test_solid_warm_colour(self):
        p = Provider()
        p.images["render"] = solid(16, 12, (128, 64, 32))
        a = ga.handle("ghest_analyze", None, p.render, p.reference)
        self.assertEqual((a["width"], a["height"], a["pixels"]), (16, 12, 192))
        self.assertEqual(a["mean_rgb"], [128.0, 64.0, 32.0])
        exp_luma = 0.2126 * 128 + 0.7152 * 64 + 0.0722 * 32
        self.assertAlmostEqual(a["mean_luma"], exp_luma, places=1)
        for key, v in a["luma"].items():
            self.assertAlmostEqual(v, exp_luma, delta=0.6, msg=key)
        self.assertEqual(a["contrast"], 0.0)
        self.assertEqual(a["std_luma"], 0.0)
        self.assertEqual(a["sharpness"], 0.0)
        self.assertEqual(a["grain"]["amount"], 0.0)
        self.assertAlmostEqual(a["saturation"], 75.0, places=1)
        self.assertGreater(a["chroma"], 20.0)
        self.assertAlmostEqual(a["mean_lab"][0], 36.5, delta=4.0)
        self.assertAlmostEqual(a["mean_lab"][1], 21.0, delta=4.0)
        self.assertAlmostEqual(a["mean_lab"][2], 29.0, delta=4.0)
        self.assertEqual(a["clipping"]["black_pct"], 0.0)
        self.assertEqual(a["clipping"]["white_pct"], 0.0)
        self.assertEqual(a["zones"]["shadows"]["share_pct"], 100.0)
        self.assertEqual(a["zones"]["midtones"]["share_pct"], 0.0)
        self.assertEqual(a["zones"]["highlights"]["share_pct"], 0.0)
        # Dynamic range is zero for a flat colour.
        self.assertEqual(a["dynamic_range_stops"], 0.0)
        # Hue-dependent saturation breakdown: this colour has hue ~20 deg (red bin).
        sbh = a["saturation_by_hue"]
        self.assertEqual(sbh["bins"], 12)
        self.assertEqual(len(sbh["centers_deg"]), 12)
        self.assertEqual(sbh["centers_deg"][0], 15.0)
        self.assertAlmostEqual(sbh["share_pct"][0], 100.0, places=1)
        for i in range(1, 12):
            self.assertEqual(sbh["share_pct"][i], 0.0)
        self.assertAlmostEqual(sbh["mean_saturation_pct"][0], 75.0, places=1)
        self.assertGreater(sbh["mean_chroma"][0], 20.0)
        # Basic chroma relationships.
        cr = a["chroma_relations"]
        self.assertAlmostEqual(cr["mean_a"], a["mean_lab"][1], places=1)
        self.assertAlmostEqual(cr["mean_b"], a["mean_lab"][2], places=1)
        self.assertGreater(cr["mean_cr"], 0.0)   # warm: red > luma
        self.assertLess(cr["mean_cb"], 0.0)      # blue < luma
        self.assertEqual(cr["neutral_pct"], 0.0)
        self.assertAlmostEqual(cr["vivid_pct"], 100.0)
        self.assertAlmostEqual(cr["by_luma"]["shadows"], a["chroma"], places=1)
        self.assertEqual(cr["by_luma"]["midtones"], 0.0)
        self.assertTrue(0.0 <= cr["lab_hue_deg"] <= 90.0)
        json.dumps(a)

    def test_clipping_and_rolloff(self):
        p = Provider()
        p.images["render"] = solid(8, 8, (255, 255, 255))
        white = ga.handle("ghest_analyze", {}, p.render, p.reference)
        self.assertEqual(white["clipping"]["white_pct"], 100.0)
        self.assertEqual(white["clipping"]["channel_white_pct"], 100.0)
        self.assertEqual(white["rolloff"], 0.0)
        self.assertEqual(white["dynamic_range_stops"], 0.0)
        self.assertEqual(sum(white["saturation_by_hue"]["share_pct"]), 0.0)
        p.images["render"] = solid(8, 8, (0, 0, 0))
        black = ga.handle("ghest_analyze", {}, p.render, p.reference)
        self.assertEqual(black["clipping"]["black_pct"], 100.0)
        self.assertEqual(black["clipping"]["channel_black_pct"], 100.0)
        self.assertEqual(black["dynamic_range_stops"], 0.0)

        p.images["render"] = gray_gradient(256, 8, 0, 255)
        ramp = ga.handle("ghest_analyze", {}, p.render, p.reference)
        l = ramp["luma"]
        self.assertLess(l["p05"], l["p25"])
        self.assertLess(l["p25"], l["p50"])
        self.assertLess(l["p50"], l["p75"])
        self.assertLess(l["p75"], l["p95"])
        self.assertGreater(ramp["contrast"], 180.0)
        self.assertGreater(ramp["sharpness"], 0.3)
        self.assertGreater(ramp["rolloff"], 0.3)
        self.assertLess(ramp["saturation"], 0.01)
        self.assertGreater(ramp["dynamic_range_stops"], 8.0)
        self.assertLessEqual(ramp["dynamic_range_stops"], 20.0)
        self.assertEqual(ramp["chroma_relations"]["neutral_pct"], 100.0)
        self.assertEqual(ramp["chroma_relations"]["vivid_pct"], 0.0)
        self.assertEqual(sum(ramp["saturation_by_hue"]["share_pct"]), 0.0)
        self.assertAlmostEqual(
            ramp["chroma_relations"]["by_luma"]["shadows"]
            + ramp["chroma_relations"]["by_luma"]["midtones"]
            + ramp["chroma_relations"]["by_luma"]["highlights"],
            0.0, places=1,
        )

        # Half of the image is clipped pure white: highlight rolloff collapses.
        def half_clip(x, y):
            v = 255 if x >= 128 else int(round(255 * x / 127))
            return (v, v, v)
        p.images["render"] = mk(256, 8, half_clip)
        clipped = ga.handle("ghest_analyze", {}, p.render, p.reference)
        self.assertGreater(clipped["clipping"]["white_pct"], 40.0)
        self.assertLess(clipped["rolloff"], ramp["rolloff"])
        zones = ramp["zones"]
        self.assertAlmostEqual(
            zones["shadows"]["share_pct"] + zones["midtones"]["share_pct"] + zones["highlights"]["share_pct"],
            100.0, places=1,
        )
        self.assertGreater(zones["shadows"]["share_pct"], 5.0)
        self.assertGreater(zones["highlights"]["share_pct"], 5.0)

    def test_hue_saturation_breakdown_on_primaries(self):
        p = Provider()
        p.images["render"] = quadrants(32, 32)
        a = ga.handle("ghest_analyze", {}, p.render, p.reference)
        sbh = a["saturation_by_hue"]
        for idx in (0, 2, 4, 8):  # red 0, yellow 60, green 120, blue 240
            self.assertAlmostEqual(sbh["share_pct"][idx], 25.0, delta=0.2, msg=str(idx))
            self.assertAlmostEqual(sbh["mean_saturation_pct"][idx], 100.0, delta=0.5, msg=str(idx))
            self.assertGreater(sbh["mean_chroma"][idx], 50.0, msg=str(idx))
        for idx in (1, 3, 5, 6, 7, 9, 10, 11):
            self.assertEqual(sbh["share_pct"][idx], 0.0, msg=str(idx))
        cr = a["chroma_relations"]
        self.assertGreater(cr["vivid_pct"], 99.0)
        self.assertEqual(cr["neutral_pct"], 0.0)
        self.assertGreater(cr["p90"], 50.0)
        self.assertGreater(cr["by_luma"]["shadows"], 0.0)
        self.assertGreater(cr["by_luma"]["highlights"], 0.0)
        self.assertGreaterEqual(cr["by_luma"]["midtones"], 0.0)

    def test_grain_and_sharpness_estimates(self):
        p = Provider()
        p.images["render"] = solid(32, 32, (128, 128, 128))
        clean = ga.handle("ghest_analyze", {}, p.render, p.reference)
        p.images["render"] = noise_image(96, 96, 5, seed=4)
        noisy = ga.handle("ghest_analyze", {}, p.render, p.reference)
        self.assertEqual(clean["grain"]["amount"], 0.0)
        self.assertGreater(noisy["grain"]["amount"], 40.0)
        self.assertGreater(noisy["grain"]["sigma"], 3.0)
        self.assertTrue(0 <= noisy["grain"]["size"] <= 100)
        self.assertTrue(0 <= noisy["grain"]["roughness"] <= 100)

        def checker(x, y):
            return (255, 255, 255) if (x + y) % 2 == 0 else (0, 0, 0)
        p.images["render"] = mk(32, 32, checker)
        sharp = ga.handle("ghest_analyze", {}, p.render, p.reference)
        self.assertGreater(sharp["sharpness"], clean["sharpness"] + 10.0)


class SamplePaletteHistogramTest(unittest.TestCase):
    def setUp(self):
        self.p = Provider()
        self.p.images["render"] = mk(2, 2, lambda x, y: {
            (0, 0): (255, 0, 0), (1, 0): (0, 255, 0),
            (0, 1): (0, 0, 255), (1, 1): (128, 128, 128),
        }[(x, y)])

    def test_sample_colours(self):
        red = ga.handle("ghest_sample", {"x": 0.25, "y": 0.25}, self.p.render, self.p.reference)
        self.assertEqual(red["px"], [0, 0])
        self.assertEqual(red["rgb"], [255.0, 0.0, 0.0])
        self.assertEqual(red["hex"], "#ff0000")
        self.assertAlmostEqual(red["luma"], 54.21, places=1)
        self.assertEqual(red["lab"], [53.24, 80.09, 67.2])
        self.assertEqual(red["hsv"]["h"], 0.0)
        self.assertAlmostEqual(red["hsv"]["s"], 100.0)
        self.assertAlmostEqual(red["hsv"]["v"], 100.0)

        green = ga.handle("ghest_sample", {"x": 0.75, "y": 0.25}, self.p.render, self.p.reference)
        self.assertEqual(green["hex"], "#00ff00")
        self.assertAlmostEqual(green["hsv"]["h"], 120.0)
        self.assertAlmostEqual(green["luma"], 182.38, places=1)

        blue = ga.handle("ghest_sample", {"x": 0.25, "y": 0.75}, self.p.render, self.p.reference)
        self.assertEqual(blue["hex"], "#0000ff")
        self.assertLess(blue["lab"][2], -50.0)

        corner = ga.handle("ghest_sample", {"x": 1.0, "y": 1.0}, self.p.render, self.p.reference)
        self.assertEqual(corner["px"], [1, 1])
        self.assertEqual(corner["hex"], "#808080")

        box = ga.handle("ghest_sample", {"x": 0.25, "y": 0.25, "radius": 1}, self.p.render, self.p.reference)
        self.assertEqual(box["box"], [0, 0, 2, 2])
        self.assertEqual(box["rgb"], [95.75, 95.75, 95.75])
        self.assertEqual(box["hex"], "#606060")

    def test_palette_solid_and_quadrants(self):
        self.p.images["render"] = solid(10, 10, (12, 34, 56))
        one = ga.handle("ghest_palette", {"k": 6}, self.p.render, self.p.reference)
        self.assertEqual(len(one["colors"]), 1)
        self.assertEqual(one["colors"][0]["hex"], "#0c2238")
        self.assertEqual(one["colors"][0]["rgb"], [12, 34, 56])
        self.assertAlmostEqual(one["colors"][0]["share_pct"], 100.0)

        self.p.images["render"] = quadrants(64, 64)
        pal = ga.handle("ghest_palette", {"k": 4}, self.p.render, self.p.reference)
        self.assertEqual(len(pal["colors"]), 4)
        self.assertEqual({c["hex"] for c in pal["colors"]}, {"#ff0000", "#00ff00", "#0000ff", "#ffff00"})
        for c in pal["colors"]:
            self.assertAlmostEqual(c["share_pct"], 25.0, places=1)
            self.assertEqual(len(c["lab"]), 3)
        again = ga.handle("ghest_palette", {"k": 4}, self.p.render, self.p.reference)
        self.assertEqual(pal, again)
        two = ga.handle("ghest_palette", {"k": 2}, self.p.render, self.p.reference)
        self.assertEqual(len(two["colors"]), 2)
        self.assertAlmostEqual(sum(c["share_pct"] for c in two["colors"]), 100.0, places=1)
        json.dumps(pal)

    def test_histogram(self):
        self.p.images["render"] = solid(10, 10, (128, 128, 128))
        h = ga.handle("ghest_histogram", {"bins": 16}, self.p.render, self.p.reference)
        self.assertEqual(h["bins"], 16)
        for key in ("r", "g", "b", "luma"):
            arr = h["channels"][key]
            self.assertEqual(len(arr), 16)
            self.assertAlmostEqual(sum(arr), 100.0, places=1)
            self.assertEqual(arr[8], 100.0)
        self.assertEqual(h["clipped"]["white_pct"], 0.0)
        # Plural name stays as an internal alias.
        alias = ga.handle("ghest_histograms", {"bins": 16}, self.p.render, self.p.reference)
        self.assertEqual(alias, h)

        self.p.images["render"] = solid(10, 10, (255, 0, 0))
        h = ga.handle("ghest_histogram", {"bins": 16}, self.p.render, self.p.reference)
        self.assertEqual(h["channels"]["r"][15], 100.0)
        self.assertEqual(h["channels"]["g"][0], 100.0)
        self.assertEqual(h["channels"]["b"][0], 100.0)
        luma_bin = int(round(0.2126 * 255)) * 16 // 256
        self.assertEqual(h["channels"]["luma"][luma_bin], 100.0)
        self.assertAlmostEqual(h["clipped"]["channel_white_pct"], 33.33, places=1)
        self.assertAlmostEqual(h["clipped"]["channel_black_pct"], 66.67, places=1)

        self.p.images["render"] = gray_gradient(256, 1, 0, 255)
        h = ga.handle("ghest_histogram", {"bins": 256}, self.p.render, self.p.reference)
        arr = h["channels"]["luma"]
        self.assertEqual(len(arr), 256)
        self.assertAlmostEqual(sum(arr), 100.0, places=0)
        self.assertGreater(arr[255], 0.0)
        self.assertGreater(arr[0], 0.0)
        self.assertGreater(arr[128], 0.0)
        json.dumps(h)


class ScopeTest(unittest.TestCase):
    def setUp(self):
        self.p = Provider()

    def test_waveform_compact_default_and_grids_on_request(self):
        def top_black_bottom_white(x, y):
            return (0, 0, 0) if y < 4 else (255, 255, 255)
        self.p.images["render"] = mk(16, 8, top_black_bottom_white)
        w = ga.handle("ghest_waveform", {"cols": 8, "levels": 8}, self.p.render, self.p.reference)
        self.assertEqual((w["width"], w["height"], w["cols"], w["levels"]), (16, 8, 8, 8))
        self.assertNotIn("channels", w)  # no numerical grids by default
        self.assertEqual(w["channel_names"], ["luma", "r", "g", "b"])
        self.assertEqual(set(w["channel_stats"]), {"luma", "r", "g", "b"})
        for name, stats in w["channel_stats"].items():
            self.assertAlmostEqual(stats["mean"], 127.5, delta=0.5, msg=name)
            self.assertGreater(stats["spread"], 100.0, msg=name)
            self.assertTrue(stats["p05"] <= stats["p50"] <= stats["p95"], msg=name)
        self.assertEqual(w["column_mean"], [127.5] * 8)
        self.assertEqual(len(w["_images"]), 1)
        iw, ih, pixels = w["_images"][0]
        self.assertEqual(len(pixels), iw * ih * 3)
        self.assertGreater(len(set(pixels)), 10)
        json.dumps({k: v for k, v in w.items() if k != "_images"})

        wg = ga.handle("ghest_waveform", {"cols": 8, "levels": 8, "include_grid": True},
                       self.p.render, self.p.reference)
        self.assertEqual(set(wg["channels"]), {"luma", "r", "g", "b"})
        for name, grid in wg["channels"].items():
            self.assertEqual(len(grid), 8)
            for row in grid:
                self.assertEqual(len(row), 8)
                for v in row:
                    self.assertTrue(0 <= v <= 99)
            self.assertEqual(grid[0][0], 99, msg=name)
            self.assertEqual(grid[7][0], 99, msg=name)
            self.assertEqual(sum(grid[1:7][0]), 0, msg=name)

        only_luma = ga.handle("ghest_waveform", {"channels": "luma", "cols": 8, "levels": 8},
                              self.p.render, self.p.reference)
        self.assertEqual(only_luma["channel_names"], ["luma"])
        self.assertEqual(set(only_luma["channel_stats"]), {"luma"})
        self.assertNotIn("channels", only_luma)
        only_rgb = ga.handle("ghest_waveform", {"channels": "rgb", "cols": 8, "levels": 8,
                                                "include_grid": True},
                             self.p.render, self.p.reference)
        self.assertEqual(set(only_rgb["channels"]), {"r", "g", "b"})

        self.p.images["render"] = gray_gradient(24, 10, 0, 255)
        w2 = ga.handle("ghest_waveform", {"cols": 12, "levels": 10},
                       self.p.render, self.p.reference)
        self.assertNotIn("channels", w2)
        self.assertEqual(len(w2["column_mean"]), 12)
        self.assertLess(w2["column_mean"][0], w2["column_mean"][-1])
        self.assertLess(w2["channel_stats"]["luma"]["p05"], w2["channel_stats"]["luma"]["p95"])
        w2g = ga.handle("ghest_waveform", {"cols": 12, "levels": 10, "include_grid": True},
                        self.p.render, self.p.reference)
        self.assertEqual(len(w2g["channels"]["luma"]), 10)
        self.assertEqual(len(w2g["channels"]["luma"][0]), 12)
        json.dumps({k: v for k, v in w2.items() if k != "_images"})

    def test_vectorscope_compact_default_and_grid_on_request(self):
        self.p.images["render"] = solid(32, 32, (128, 128, 128))
        gray = ga.handle("ghest_vectorscope", {"grid": 16}, self.p.render, self.p.reference)
        self.assertEqual(gray["grid"], 16)
        self.assertNotIn("density", gray)  # no numerical grid by default
        self.assertAlmostEqual(gray["mean_chroma"], 0.0, places=3)
        self.assertAlmostEqual(gray["max_chroma"], 0.0, places=3)
        self.assertEqual(sum(gray["hue_histogram_pct"]), 0.0)
        self.assertEqual(len(gray["_images"]), 1)
        gray_g = ga.handle("ghest_vectorscope", {"grid": 16, "include_grid": True},
                           self.p.render, self.p.reference)
        self.assertEqual(len(gray_g["density"]), 16)
        self.assertEqual(len(gray_g["density"][0]), 16)
        mx = max(max(row) for row in gray_g["density"])
        self.assertEqual(mx, 99)
        self.assertEqual(gray_g["density"][8][8], 99)

        self.p.images["render"] = solid(32, 32, (255, 0, 0))
        red = ga.handle("ghest_vectorscope", {"grid": 16}, self.p.render, self.p.reference)
        self.assertNotIn("density", red)
        self.assertAlmostEqual(red["mean_chroma"], 0.513, delta=0.05)
        self.assertGreater(red["max_chroma"], 0.4)
        self.assertAlmostEqual(red["hue_histogram_pct"][0], 100.0, places=1)
        red_g = ga.handle("ghest_vectorscope", {"grid": 16, "include_grid": True},
                          self.p.render, self.p.reference)
        rmax = 0
        rpos = None
        for r, row in enumerate(red_g["density"]):
            for c, v in enumerate(row):
                if v > rmax:
                    rmax = v
                    rpos = (r, c)
        self.assertEqual(rmax, 99)
        self.assertIsNotNone(rpos)
        self.assertLess(rpos[0], 3)       # Cr high -> top rows
        self.assertLess(rpos[1], 8)       # Cb slightly negative -> left of centre
        iw, ih, pixels = red["_images"][0]
        self.assertEqual(len(pixels), iw * ih * 3)
        self.assertGreater(len(set(pixels)), 3)
        for row in red_g["density"]:
            for v in row:
                self.assertTrue(0 <= v <= 99)
        json.dumps({k: v for k, v in red.items() if k != "_images"})

        self.p.images["render"] = quadrants(64, 64)
        quad = ga.handle("ghest_vectorscope", {"grid": 24}, self.p.render, self.p.reference)
        self.assertNotIn("density", quad)
        self.assertGreater(quad["mean_chroma"], 0.15)
        self.assertLessEqual(sum(quad["hue_histogram_pct"]), 100.0 + 1e-6)
        self.assertGreater(quad["hue_histogram_pct"][0], 0.0)   # red
        self.assertGreater(quad["hue_histogram_pct"][4], 0.0)   # aqua/cyan/blue bins
        json.dumps({k: v for k, v in quad.items() if k != "_images"})


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        self.p = Provider()
        self.p.images["render"] = gray_gradient(64, 32, 0, 128)
        self.p.images["ref"] = gray_gradient(64, 32, 0, 128)

    def test_analyze_reference(self):
        out = ga.handle("ghest_analyze_reference", {"path": "ref", "k": 3},
                        self.p.render, self.p.reference)
        self.assertEqual(out["path"], "ref")
        self.assertEqual((out["width"], out["height"]), (64, 32))
        self.assertEqual(out["palette"]["k"], 3)
        self.assertTrue(1 <= len(out["palette"]["colors"]) <= 3)
        self.assertEqual(out["luma_histogram"]["bins"], 32)
        self.assertEqual(len(out["luma_histogram"]["values"]), 32)
        self.assertAlmostEqual(sum(out["luma_histogram"]["values"]), 100.0, places=0)
        self.assertEqual(out["analysis"]["width"], 64)
        self.assertIn("grain", out["analysis"])
        self.assertIn("dynamic_range_stops", out["analysis"])
        self.assertIn("saturation_by_hue", out["analysis"])
        self.assertIn("chroma_relations", out["analysis"])
        self.assertEqual(self.p.calls[-1], ("reference", "ref", 512))

        alias = ga.handle("ghest_analyze_reference", {"reference": "ref", "max_size": 32},
                          self.p.render, self.p.reference)
        self.assertEqual(alias["path"], "ref")
        self.assertEqual(self.p.calls[-1], ("reference", "ref", 32))
        json.dumps(out)

    def test_compare_identical(self):
        out = ga.handle("ghest_compare_reference", {"path": "ref"},
                        self.p.render, self.p.reference)
        self.assertEqual(out["reference"], out["render"])
        d = out["delta"]
        self.assertEqual(d["exposure_ev"], 0.0)
        self.assertEqual(d["mean_rgb"], [0.0, 0.0, 0.0])
        self.assertEqual(d["mean_lab"], [0.0, 0.0, 0.0])
        self.assertEqual(d["histogram_distance"], 0.0)
        self.assertEqual(d["palette_distance"], 0.0)
        self.assertEqual(d["rolloff"], 0.0)
        self.assertEqual(d["grain_sigma"], 0.0)
        self.assertEqual(d["dynamic_range_stops"], 0.0)
        tm = out["tonal_mapping"]
        self.assertEqual(tm, d["tonal_mapping"])
        self.assertEqual(len(tm["percentiles"]), 11)
        self.assertEqual(len(tm["current"]), 11)
        self.assertEqual(tm["current"], tm["reference"])
        self.assertEqual(tm["target"], tm["reference"])
        self.assertEqual(tm["points"], [[c, r] for c, r in zip(tm["current"], tm["reference"])])
        for z in d["zones"].values():
            self.assertEqual(z["delta_rgb"], [0.0, 0.0, 0.0])
            self.assertAlmostEqual(z["wheel_saturation"], 0.0)
            self.assertAlmostEqual(z["wheel_luminance"], 0.0)
        s = out["suggestions"]
        self.assertEqual(s["exposure"], 0.0)
        self.assertEqual(s["contrast"], 0.0)
        self.assertEqual(s["saturation"], 0.0)
        self.assertEqual(s["vibrance"], 0.0)
        self.assertEqual(s["grain_amount"], 0.0)
        self.assertEqual(s["grade_global"]["saturation"], 0.0)
        json.dumps(out)

    def test_compare_exposure_and_warm_cast(self):
        self.p.images["render"] = solid(16, 16, (64, 64, 64))
        self.p.images["ref"] = solid(16, 16, (128, 128, 128))
        out = ga.handle("ghest_compare_reference", {"path": "ref"},
                        self.p.render, self.p.reference)
        expected_ev = math.log2(lin(128 / 255.0) / lin(64 / 255.0))
        self.assertAlmostEqual(out["delta"]["exposure_ev"], expected_ev, places=2)
        self.assertGreater(out["suggestions"]["exposure"], 1.5)
        self.assertEqual(out["delta"]["mean_rgb"], [64.0, 64.0, 64.0])
        self.assertAlmostEqual(out["delta"]["mean_luma"], 64.0, places=1)
        self.assertEqual(out["delta"]["histogram_distance"], 1.0)
        self.assertGreater(out["delta"]["palette_distance"], 10.0)
        self.assertAlmostEqual(out["suggestions"]["saturation"], 0.0)
        tm = out["tonal_mapping"]
        self.assertGreater(tm["reference"][5], tm["current"][5])  # median luma rises
        self.assertEqual(tm["target"], tm["reference"])
        self.assertEqual(tm["points"][5], [tm["current"][5], tm["reference"][5]])
        self.assertIn("dynamic_range_stops", out["delta"])
        # New analysis fields travel through reference/render summaries.
        for key in ("dynamic_range_stops", "saturation_by_hue", "chroma_relations"):
            self.assertIn(key, out["reference"])
            self.assertIn(key, out["render"])

        self.p.images["render"] = solid(32, 32, (128, 128, 128))
        self.p.images["ref"] = solid(32, 32, (160, 120, 90))
        warm = ga.handle("ghest_compare_reference", {"path": "ref"},
                         self.p.render, self.p.reference)
        g = warm["suggestions"]["grade_global"]
        self.assertGreater(g["saturation"], 5.0)
        self.assertTrue(0.0 <= g["hue"] <= 60.0)
        self.assertGreater(warm["suggestions"]["saturation"], 0.0)
        self.assertGreater(warm["delta"]["mean_lab"][1], 0.0)   # more red
        self.assertGreater(warm["delta"]["mean_lab"][2], 0.0)   # more yellow
        self.assertGreater(warm["delta"]["zones"]["midtones"]["wheel_saturation"], 0.0)

    def test_compare_forwards_render_options(self):
        self.p.images["ref"] = solid(32, 32, (100, 120, 140))
        self.p.images["p2"] = solid(32, 32, (80, 100, 120))
        out = ga.handle(
            "ghest_compare_reference",
            {
                "path": "ref", "max_size": 64, "region": [0.1, 0.2, 0.5, 0.5],
                "before": True, "patch": {"exposure": 0.5}, "photo": "p2",
                "revision": 7, "k": 4,
            },
            self.p.render, self.p.reference,
        )
        self.assertEqual(out["path"], "ref")
        ref_calls = [c for c in self.p.calls if isinstance(c, tuple)]
        self.assertEqual(ref_calls[-1], ("reference", "ref", 64))
        render_calls = [c for c in self.p.calls if isinstance(c, dict)]
        expected = {
            "max_size": 64, "region": [0.1, 0.2, 0.5, 0.5], "before": True,
            "patch": {"exposure": 0.5}, "photo": "p2", "revision": 7,
        }
        self.assertEqual(render_calls[-1], expected)


class MatchPaletteTest(unittest.TestCase):
    def setUp(self):
        self.p = Provider()

    def match(self, cur, ref, **extra):
        self.p.images["render"] = cur
        self.p.images["ref"] = ref
        args = {"path": "ref"}
        args.update(extra)
        return ga.handle("ghest_match_palette", args, self.p.render, self.p.reference)

    def test_identical_smooth_image(self):
        img = quadrants(48, 48)
        out = self.match(img, img)
        patch = out["patch"]
        assert_valid_patch(self, patch)
        self.assertEqual(out["path"], "ref")
        self.assertEqual(out["strength"], 1.0)
        self.assertEqual(patch["exposure"], 0.0)
        self.assertEqual(patch["contrast"], 0.0)
        self.assertEqual(patch["highlights"], 0.0)
        self.assertEqual(patch["shadows"], 0.0)
        self.assertEqual(patch["whites"], 0.0)
        self.assertEqual(patch["blacks"], 0.0)
        self.assertEqual(patch["saturation"], 0.0)
        self.assertEqual(patch["vibrance"], 0.0)
        self.assertEqual(patch["grain_amount"], 0.0)
        for wkey in ("grade_global", "grade_shadows", "grade_midtones", "grade_highlights"):
            self.assertEqual(patch[wkey]["saturation"], 0.0)
            self.assertEqual(patch[wkey]["luminance"], 0.0)
        self.assertEqual(out["diagnostics"]["histogram_distance"], 0.0)
        self.assertEqual(out["diagnostics"]["palette_distance"], 0.0)
        self.assertEqual(out["diagnostics"]["rolloff"]["reference"], out["diagnostics"]["rolloff"]["render"])
        tm = out["tonal_mapping"]
        self.assertEqual(tm["current"], tm["reference"])
        self.assertEqual(tm["target"], tm["reference"])
        self.assertEqual(out["diagnostics"]["tonal_mapping"], tm)
        json.dumps(out)

    def test_strength_zero_and_strength_scaling(self):
        cur = gray_gradient(64, 32, 0, 128)
        ref = color_ramp(64, 32, 40, 230, tint=(20, 8, 0))
        zero = self.match(cur, ref, strength=0)
        patch = zero["patch"]
        assert_valid_patch(self, patch)
        self.assertEqual(zero["strength"], 0.0)
        for key in ("exposure", "contrast", "highlights", "shadows", "whites", "blacks",
                    "saturation", "vibrance", "grain_amount"):
            self.assertEqual(patch[key], 0.0, msg=key)
        for wkey in ("grade_global", "grade_shadows", "grade_midtones", "grade_highlights"):
            self.assertEqual(patch[wkey], {"hue": 0.0, "saturation": 0.0, "luminance": 0.0})
        for x, y in patch["curve_rgb"]:
            self.assertAlmostEqual(x, y, places=3)
        self.assertEqual(patch["curve_rgb"][0][0], 0.0)
        self.assertEqual(patch["curve_rgb"][-1][0], 1.0)

        full = self.match(cur, ref)
        pfull = full["patch"]
        assert_valid_patch(self, pfull)
        self.assertGreater(pfull["exposure"], 0.2)
        self.assertGreater(pfull["contrast"], 0.0)
        self.assertGreater(len(pfull["curve_rgb"]), 2)
        self.assertGreater(pfull["grade_global"]["saturation"], 0.0)
        half = self.match(cur, ref, strength=0.5)
        phalf = half["patch"]
        assert_valid_patch(self, phalf)
        self.assertAlmostEqual(phalf["exposure"], pfull["exposure"] * 0.5, delta=0.03)
        self.assertLessEqual(phalf["grade_global"]["saturation"], pfull["grade_global"]["saturation"])
        tm0 = zero["tonal_mapping"]
        self.assertEqual(tm0["target"], tm0["current"])
        tmf = full["tonal_mapping"]
        self.assertEqual(tmf["target"], tmf["reference"])
        self.assertGreater(tmf["reference"][5] + tmf["reference"][3], tmf["current"][5] + tmf["current"][3])
        tmh = half["tonal_mapping"]
        for c, r, t in zip(tmh["current"], tmh["reference"], tmh["target"]):
            self.assertAlmostEqual(t, 0.5 * c + 0.5 * r, delta=0.11)
        json.dumps(full)

    def test_hue_hsl_and_warm_cast(self):
        cur = solid(32, 32, (128, 128, 128))
        ref = solid(32, 32, (160, 120, 90))
        out = self.match(cur, ref)
        patch = out["patch"]
        assert_valid_patch(self, patch)
        g = patch["grade_global"]
        self.assertGreater(g["saturation"], 0.0)
        self.assertTrue(0.0 <= g["hue"] <= 60.0)
        self.assertGreater(patch["grade_midtones"]["saturation"], 0.0)
        self.assertTrue(0.0 <= patch["grade_midtones"]["hue"] <= 60.0)
        for wkey in ("grade_shadows", "grade_highlights"):
            self.assertTrue(0.0 <= patch[wkey]["saturation"] <= 100.0)
        self.assertGreater(patch["saturation"] + patch["vibrance"], 0.0)
        self.assertNotIn("hsl", patch)  # neutral render has no hue bands

        cur = solid(32, 32, (255, 160, 0))
        ref = solid(32, 32, (255, 120, 0))
        out = self.match(cur, ref)
        patch = out["patch"]
        assert_valid_patch(self, patch)
        self.assertIn("hsl", patch)
        self.assertIn("orange", patch["hsl"])
        self.assertLess(patch["hsl"]["orange"]["hue"], 0.0)
        self.assertGreaterEqual(patch["hsl"]["orange"]["hue"], -100.0)

    def test_grain_match(self):
        cur = noise_image(64, 64, 0, base=128)
        ref = noise_image(64, 64, 5, seed=2, base=128)
        out = self.match(cur, ref)
        patch = out["patch"]
        assert_valid_patch(self, patch)
        self.assertGreater(patch["grain_amount"], 30.0)
        self.assertTrue(0 <= patch["grain_size"] <= 100)
        self.assertTrue(0 <= patch["grain_roughness"] <= 100)
        self.assertGreater(out["diagnostics"]["grain"]["reference"]["sigma"], 2.0)
        self.assertEqual(out["diagnostics"]["grain"]["render"]["amount"], 0.0)

        # A clean reference removes grain from a noisy render.
        out2 = self.match(ref, cur)
        patch2 = out2["patch"]
        assert_valid_patch(self, patch2)
        self.assertEqual(patch2["grain_amount"], 0.0)

        out3 = self.match(cur, ref, strength=0.5)
        assert_valid_patch(self, out3["patch"])
        self.assertLess(out3["patch"]["grain_amount"], patch["grain_amount"])
        self.assertGreater(out3["patch"]["grain_amount"], 0.0)

    def test_rolloff_curve_and_render_options(self):
        # Soft, full-range reference against a harder, clipped render.
        soft = gray_gradient(64, 16, 0, 255)

        def clipped(x, y):
            v = min(255, int(round(255 * x / 40))) if x < 40 else 255
            return (v, v, v)
        hard = mk(64, 16, clipped)
        out = self.match(hard, soft)
        patch = out["patch"]
        assert_valid_patch(self, patch)
        self.assertGreater(out["diagnostics"]["rolloff"]["reference"], out["diagnostics"]["rolloff"]["render"])
        self.assertNotIn("white_pct", patch)
        self.assertIn("curve_rgb", patch)
        self.assertIn("highlights", patch)
        self.assertIn("whites", patch)
        self.assertGreater(len(patch["curve_rgb"]), 4)

        # Render options are forwarded, reference path alias works.
        self.p.images["p9"] = solid(32, 32, (120, 120, 120))
        self.p.images["ref"] = solid(32, 32, (140, 130, 110))
        out = ga.handle(
            "ghest_match_palette",
            {
                "reference": "ref", "max_size": 48, "region": [0.0, 0.0, 0.5, 0.5],
                "before": True, "patch": {"contrast": 10}, "photo": "p9",
                "revision": "r12", "strength": 0.75, "k": 3,
            },
            self.p.render, self.p.reference,
        )
        self.assertEqual(out["path"], "ref")
        self.assertEqual(out["strength"], 0.75)
        assert_valid_patch(self, out["patch"])
        ref_calls = [c for c in self.p.calls if isinstance(c, tuple)]
        self.assertEqual(ref_calls[-1], ("reference", "ref", 48))
        render_calls = [c for c in self.p.calls if isinstance(c, dict)]
        self.assertEqual(render_calls[-1], {
            "max_size": 48, "region": [0.0, 0.0, 0.5, 0.5], "before": True,
            "patch": {"contrast": 10}, "photo": "p9", "revision": "r12",
        })


def srgb(v):
    v = max(0.0, min(1.0, v))
    return v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


class FakeEditor:
    """A small edit pipeline. The loop must not know its maths: it only renders and measures."""

    def __init__(self, image, edit=None, reverse=False, as_shot=0.0):
        self.image = image
        self.edit = dict(edit or {})
        self.reverse = reverse  # every control acts the wrong way
        self.as_shot = as_shot  # kelvin: temperature is a raw white balance
        self.renders = 0

    def render(self, **kwargs):
        self.renders += 1
        edit = ga._deep_merge(self.edit, kwargs.get("patch") or {})
        sign = -1.0 if self.reverse else 1.0

        def get(key):
            return sign * (edit.get(key) or 0.0)

        gain = 2.0 ** get("exposure")
        sat = 1.0 + get("saturation") / 100.0
        contrast = 1.0 + get("contrast") / 100.0
        if self.as_shot:
            kelvin = edit.get("temperature") or self.as_shot
            warm = sign * (1e6 / self.as_shot - 1e6 / kelvin) / 300.0
        else:
            warm = get("temperature") / 250.0
        tint = get("tint") / 250.0
        balance = (1.0 + warm + tint * 0.5, 1.0 - tint, 1.0 - warm + tint * 0.5)
        tints = []
        for key, lo, hi in (("grade_global", -1, 256), ("grade_shadows", -1, 85), ("grade_midtones", 85, 170),
                            ("grade_highlights", 170, 256)):
            wheel = edit.get(key) or {}
            amount = sign * wheel.get("saturation", 0.0) / 100.0 * 0.25
            if amount:
                # The wheel turns 20 degrees away from the prior of the loop.
                hue = math.radians(wheel.get("hue", 0.0) + 20.0)
                tints.append((lo, hi, [amount * math.cos(hue - math.radians(a)) for a in (0.0, 120.0, 240.0)]))

        def tone(v):
            v = max(0.0, min(1.0, v))
            v = 0.5 + (v - 0.5) * contrast
            v += get("shadows") / 100.0 * 0.3 * max(0.0, 1.0 - 2.0 * v) + get("highlights") / 100.0 * 0.3 * max(0.0, 2.0 * v - 1.0)
            v += get("blacks") / 100.0 * 0.25 * max(0.0, 1.0 - 4.0 * v) + get("whites") / 100.0 * 0.25 * max(0.0, 4.0 * v - 3.0)
            return max(0.0, min(1.0, v)) ** 1.12  # a stage after the controls

        w, h, data = self.image
        out = bytearray(len(data))
        for i in range(0, len(data), 3):
            rgb = [srgb(lin(c / 255.0) * gain * k) for c, k in zip(data[i:i + 3], balance)]
            luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            for lo, hi, shift in tints:
                if lo <= luma * 255.0 < hi:
                    rgb = [c + t for c, t in zip(rgb, shift)]
            rgb = [luma + (c - luma) * sat for c in rgb]
            for j in range(3):
                out[i + j] = int(round(255.0 * tone(rgb[j])))
        return (w, h, bytes(out))


def scene(w=64, h=48):
    """Tones from dark to light with a few colours."""
    def fn(x, y):
        v = 20 + 200 * x / (w - 1)
        band = y * 4 // h
        tint = [(18, 0, -18), (-14, 12, 0), (0, -8, 16), (6, 6, 6)][band]
        return tuple(int(max(0, min(255, v + t))) for t in tint)
    return mk(w, h, fn)


class ClosedLoopTest(unittest.TestCase):
    def run_loop(self, look, edit=None, strength=1.0, reverse=False, as_shot=0.0):
        photo = scene()
        ref = FakeEditor(photo, look, as_shot=as_shot).render()
        editor = FakeEditor(photo, edit, reverse, as_shot)
        cur = editor.render()
        editor.renders = 0
        patch, report = ga._closed_loop(ref, cur, strength, dict(edit or {}), lambda p: editor.render(patch=p), as_shot)
        self.assertEqual(report["renders"], editor.renders)
        json.dumps(report)
        return patch, report

    def test_identical_images_need_no_render(self):
        patch, report = self.run_loop({})
        self.assertEqual(patch, {})
        self.assertEqual(report["renders"], 0)
        self.assertEqual(report["distance"]["before"], report["distance"]["after"])
        self.assertEqual(report["limited"], [])

    def test_tone_and_colour_reach_the_target(self):
        look = {"exposure": 0.7, "contrast": 18, "blacks": 20, "saturation": 25, "temperature": 20, "tint": -8}
        patch, report = self.run_loop(look)
        before, after = report["distance"]["before"], report["distance"]["after"]
        self.assertGreater(before["total"], 10.0)
        self.assertLess(after["total"], 0.2 * before["total"], msg=report)
        self.assertLess(after["tone"], 1.5, msg=report)
        self.assertLess(after["cast"], 1.5, msg=report)
        self.assertLess(after["chroma"], 1.5, msg=report)
        self.assertLessEqual(report["renders"], 26)
        self.assertAlmostEqual(patch["exposure"], 0.7, delta=0.3)
        # More than one set of values gives these statistics: the signs are those of the look.
        self.assertGreater(patch["temperature"], 8)
        self.assertGreater(patch["saturation"], 5)
        self.assertNotIn("curve_rgb", patch)

    def test_base_edit_is_the_start(self):
        # The photo has an edit: the patch gives absolute values over it.
        edit = {"exposure": -0.8, "saturation": -20, "temperature": -15, "contrast": 10,
                "curve_rgb": [[0, 0], [0.5, 0.5], [1, 1]]}
        patch, report = self.run_loop({}, edit)
        self.assertLess(report["distance"]["after"]["total"], 0.2 * report["distance"]["before"]["total"], msg=report)
        self.assertAlmostEqual(patch["exposure"], 0.0, delta=0.25)
        self.assertAlmostEqual(patch["saturation"], 0.0, delta=6)
        self.assertAlmostEqual(patch["temperature"], 0.0, delta=5)

    def test_raw_temperature_is_kelvin(self):
        patch, report = self.run_loop({"temperature": 7200.0}, as_shot=5600.0)
        self.assertLess(report["distance"]["after"]["cast"], 1.0, msg=report)
        self.assertAlmostEqual(patch["temperature"], 7200.0, delta=500)
        self.assertEqual(patch["temperature"] % 10, 0)
        # A cold look is under the kelvin as shot.
        patch, _report = self.run_loop({"temperature": 4600.0}, as_shot=5600.0)
        self.assertLess(patch["temperature"], 5200.0)

    def test_split_toning_goes_to_the_zone_wheels(self):
        look = {"grade_shadows": {"hue": 220, "saturation": 16}, "grade_highlights": {"hue": 40, "saturation": 16}}
        patch, report = self.run_loop(look)
        self.assertLess(report["distance"]["after"]["zones"], 0.4 * report["distance"]["before"]["zones"], msg=report)
        self.assertAlmostEqual(patch["grade_shadows"]["hue"], 220, delta=25)
        self.assertAlmostEqual(patch["grade_highlights"]["hue"], 40, delta=25)
        self.assertLessEqual(patch["grade_shadows"]["saturation"], ga._LIMITS["wheel"])

    def test_monochrome_target(self):
        patch, report = self.run_loop({"saturation": -100})
        self.assertEqual(patch, {"saturation": -100.0})
        self.assertLess(report["distance"]["after"]["total"], 0.05)

    def test_controls_stop_at_their_limit(self):
        # A look that is far away: the result is a part of it, and the report says so.
        look = {"exposure": 3.2, "saturation": 80, "temperature": 70}
        patch, report = self.run_loop(look)
        self.assertLessEqual(patch["exposure"], ga._LIMITS["exposure"])
        self.assertLessEqual(patch["saturation"], ga._LIMITS["saturation"])
        self.assertLessEqual(patch["temperature"], ga._LIMITS["temperature"])
        self.assertIn("exposure", report["limited"])
        self.assertIn("temperature", report["limited"])
        for key in ga._ZONE_WHEELS:
            self.assertLessEqual(patch.get(key, {}).get("saturation", 0), ga._LIMITS["wheel"])
        self.assertLess(report["distance"]["after"]["total"], report["distance"]["before"]["total"])
        # The limit is from the value of the edit, not from zero.
        patch, _report = self.run_loop({"saturation": 80}, {"saturation": 40})
        self.assertGreater(patch["saturation"], 60)

    def test_strength_sets_a_target_between(self):
        look = {"exposure": 0.8, "saturation": 30}
        _patch, full = self.run_loop(look)
        patch, half = self.run_loop(look, strength=0.5)
        self.assertLess(half["distance"]["before"]["total"], 0.7 * full["distance"]["before"]["total"])
        self.assertAlmostEqual(patch["exposure"], 0.4, delta=0.2)
        self.assertLess(half["distance"]["after"]["total"], 0.3 * half["distance"]["before"]["total"], msg=half)

    def test_never_worse_than_no_change(self):
        # Controls that act the wrong way: the second step of each control uses the measured rate.
        look = {"exposure": 0.7, "saturation": 30, "temperature": 20}
        patch, report = self.run_loop(look, reverse=True)
        self.assertLessEqual(report["distance"]["after"]["total"], report["distance"]["before"]["total"])
        last = report["distance"]["before"]["total"]
        for step in report["steps"]:
            if step["accepted"]:
                self.assertLess(step["distance"], last)
                last = step["distance"]

    def test_match_edit_gives_absolute_values(self):
        photo = scene()
        edit = {"exposure": -0.5, "saturation": 0, "grain_amount": 0}
        editor = FakeEditor(photo, edit)
        ref = FakeEditor(photo, {"exposure": 0.3, "saturation": 25}).render()
        state = {"photo": {"id": "p1", "is_raw": False}, "revision": "r1", "edit": edit}
        calls = []

        def call(method, params):
            calls.append(method)
            return state

        def render(**kwargs):
            self.assertEqual((kwargs["photo"], kwargs["revision"]), ("p1", "r1"))
            return editor.render(**kwargs)

        out = ga.match_edit({"path": "ref"}, call, render, lambda path, size: ref)
        self.assertEqual(calls, ["get"])
        self.assertEqual((out["photo"], out["revision"]), ("p1", "r1"))
        self.assertAlmostEqual(out["patch"]["exposure"], 0.3, delta=0.25)
        self.assertNotIn("grain_size", out["patch"])
        self.assertLess(out["match"]["distance"]["after"]["total"], 0.3 * out["match"]["distance"]["before"]["total"])
        zero = ga.match_edit({"path": "ref", "strength": 0}, call, render, lambda path, size: ref)
        self.assertEqual(zero["patch"], {})
        self.assertNotIn("match", zero)
        with self.assertRaisesRegex(ValueError, "revision conflict"):
            ga.match_edit({"path": "ref", "revision": "old"}, call, render, lambda path, size: ref)


if __name__ == "__main__":
    unittest.main(verbosity=2)
