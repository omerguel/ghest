#!/usr/bin/env python3
"""Synthetic tests for ghest_taste. No real Ghest app, photos or edits are used."""
import copy
import json
import os
import stat
import tempfile
import unittest
from unittest import mock as umock

import ghest_taste


SCALAR_LIMITS = {
    "exposure": (-5, 5),
    "contrast": (-100, 100),
    "highlights": (-100, 100),
    "shadows": (-100, 100),
    "whites": (-100, 100),
    "blacks": (-100, 100),
    "texture": (-100, 100),
    "clarity": (-100, 100),
    "dehaze": (-100, 100),
    "vibrance": (-100, 100),
    "saturation": (-100, 100),
    "grade_blending": (0, 100),
    "grade_balance": (-100, 100),
    "calib_shadow_tint": (-100, 100),
    "calib_red_hue": (-100, 100),
    "calib_red_sat": (-100, 100),
    "calib_green_hue": (-100, 100),
    "calib_green_sat": (-100, 100),
    "calib_blue_hue": (-100, 100),
    "calib_blue_sat": (-100, 100),
    "vignette_amount": (-100, 100),
    "vignette_midpoint": (0, 100),
    "vignette_feather": (0, 100),
    "vignette_roundness": (-100, 100),
    "vignette_highlights": (0, 100),
    "grain_amount": (0, 100),
    "grain_size": (0, 100),
    "grain_roughness": (0, 100),
    "sharpen_amount": (0, 150),
    "sharpen_radius": (0.5, 3),
    "sharpen_detail": (0, 100),
    "sharpen_masking": (0, 100),
    "nr_luminance": (0, 100),
    "nr_color": (0, 100),
}

FILM_LIMITS = {
    "exposure": (-5, 5),
    "push": (-2, 3),
    "contrast": (0.5, 1.5),
    "grain": (0, 3),
    "grain_size": (0.5, 2),
    "grain_softness": (0, 2),
    "grain_roughness": (-1, 1),
    "grain_color": (0, 1),
    "halation": (0, 4),
    "halation_radius": (0.5, 3),
    "highlight_boost": (0, 6),
    "scatter": (0, 3),
    "bloom": (0, 2),
    "vignette": (-100, 100),
    "acutance": (0, 2),
    "sharpness": (0, 2),
    "bleach_bypass": (0, 1),
    "print_exposure": (-3, 3),
    "print_contrast": (0.5, 1.5),
    "dodge": (0, 2),
    "character": (0, 2),
    "toning_amount": (0, 1),
    "flare": (0, 4),
    "amount": (0, 1),
    "interlayer": (0, 2),
    "auto_balance": (0, 1),
}

FILM_DEFAULTS = {
    "exposure": 0,
    "push": 0,
    "contrast": 1,
    "grain": 0,
    "grain_size": 1,
    "grain_softness": 0,
    "grain_roughness": 0,
    "grain_color": 0,
    "halation": 0,
    "halation_radius": 1,
    "highlight_boost": 0,
    "scatter": 0,
    "bloom": 0,
    "vignette": 0,
    "acutance": 0,
    "sharpness": 0,
    "bleach_bypass": 0,
    "print_exposure": 0,
    "print_contrast": 1,
    "dodge": 0,
    "character": 0,
    "toning_amount": 0,
    "flare": 0,
    "amount": 1,
    "interlayer": 1,
    "auto_balance": 0,
}

FILM_STOCKS = ["kodak_portra_400", "cinestill_800t", "kodak_trix_400", "fuji_pro_400h"]


def make_schema(is_raw=False):
    fields = {}
    for key in ghest_taste.LEARN_SCALARS:
        if key == "temperature":
            if is_raw:
                spec = {"type": "number", "min": 2000, "max": 12000, "default": 6500}
            else:
                spec = {"type": "number", "min": -100, "max": 100, "default": 0}
        elif key == "tint":
            if is_raw:
                spec = {"type": "number", "min": -150, "max": 150, "default": 0}
            else:
                spec = {"type": "number", "min": -100, "max": 100, "default": 0}
        else:
            low, high = SCALAR_LIMITS.get(key, (-100, 100))
            spec = {"type": "number", "min": low, "max": high, "default": 0}
        fields[key] = spec
    fields["hsl"] = {
        "type": "object",
        "bands": list(ghest_taste.LEARN_HSL_BANDS),
        "properties": list(ghest_taste.LEARN_HSL_PROPS),
        "min": -100,
        "max": 100,
        "default": 0,
    }
    fields["grading"] = {
        "type": "object",
        "wheels": list(ghest_taste.LEARN_WHEELS),
        "properties": {
            "hue": {"min": 0, "max": 360, "default": 0},
            "saturation": {"min": 0, "max": 100, "default": 0},
            "luminance": {"min": -100, "max": 100, "default": 0},
        },
    }
    film_fields = {}
    for key in ghest_taste.LEARN_FILM_FIELDS:
        low, high = FILM_LIMITS.get(key, (0, 10))
        film_fields[key] = {
            "type": "number",
            "min": low,
            "max": high,
            "default": FILM_DEFAULTS.get(key, 0),
        }
    fields["film"] = {"type": "object", "fields": film_fields}
    return {"is_raw": is_raw, "fields": fields, "film_stocks": list(FILM_STOCKS)}


def merge_dict(target, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge_dict(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def make_edit(is_raw=False, **overrides):
    schema = make_schema(is_raw)
    edit = {}
    for path, default in ghest_taste._learnable_defaults(schema).items():
        parts = path.split(".")
        node = edit
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = default
    film = {"enabled": False, "stock": ""}
    film.update(ghest_taste._film_defaults(schema))
    edit["film"] = film
    edit["crop"] = {"x": 0, "y": 0, "w": 1, "h": 1, "angle": 0, "aspect": 0}
    edit["profile_look"] = "standard"
    edit["masks"] = []
    edit["spots"] = []
    merge_dict(edit, overrides)
    return edit


def solid_image(r, g, b, width=8, height=8):
    return lambda: (width, height, bytes([r, g, b]) * (width * height))


def split_image(top, bottom, width=8, height=8):
    top_bytes = bytes(top) * (width * (height // 2))
    bottom_bytes = bytes(bottom) * (width * (height - height // 2))
    return lambda: (width, height, top_bytes + bottom_bytes)


def ramp_image(low, high, width=16, height=8):
    pixels = bytearray()
    for _row in range(height):
        for col in range(width):
            value = int(round(low + (high - low) * col / (width - 1)))
            pixels.extend((value, value, value))
    return lambda: (width, height, bytes(pixels))


class MockGhest:
    def __init__(self, support):
        self.support = support
        self.photos = {}
        self.revisions = {}
        self.current = None
        self.rev_counter = 0
        self.call_log = []
        self.set_attempts = []
        self.set_calls = []
        self.render_calls = []
        self.fail_render = {}
        self.bump_after_render = set()
        self.omit_revision = set()
        self.select_error = {}

    def bump(self, photo_id):
        self.rev_counter += 1
        revision = "r%d" % self.rev_counter
        self.revisions[photo_id] = revision
        return revision

    def add_photo(self, photo_id, name=None, edit=None, image=None, is_raw=False, missing=False):
        name = name or photo_id
        self.photos[photo_id] = {
            "id": photo_id,
            "path": "/photos/%s.jpg" % name,
            "name": name,
            "is_raw": is_raw,
            "has_edits": False,
            "missing": missing,
            "edit": copy.deepcopy(edit if edit is not None else make_edit(is_raw)),
            "image": image or solid_image(128, 128, 128),
        }
        self.bump(photo_id)
        return photo_id

    def info(self, photo_id):
        photo = self.photos[photo_id]
        return {
            "id": photo_id,
            "path": photo["path"],
            "name": photo["name"],
            "current": self.current == photo_id,
            "is_raw": photo["is_raw"],
            "has_edits": photo["has_edits"],
            "missing": photo["missing"],
        }

    def resolve(self, target):
        if target is None or target == "":
            if not self.current:
                raise ValueError("no current photo")
            return self.current
        if target in self.photos:
            return target
        for photo_id, photo in self.photos.items():
            if photo["path"] == target or photo["name"] == target:
                return photo_id
        raise ValueError("photo not found: " + str(target))

    def call(self, method, params):
        params = copy.deepcopy(params or {})
        self.call_log.append((method, copy.deepcopy(params)))
        if method == "status":
            return {
                "version": 1,
                "pid": 123,
                "support": self.support,
                "module": "develop",
                "photo_count": len(self.photos),
                "photo": self.info(self.current) if self.current else None,
            }
        if method == "photos":
            return {"count": len(self.photos), "photos": [self.info(pid) for pid in self.photos]}
        if method == "schema":
            target = params.get("photo", self.current)
            is_raw = self.photos[target]["is_raw"] if target in self.photos else False
            return copy.deepcopy(make_schema(is_raw))
        if method == "get":
            photo_id = self.resolve(params.get("photo", ""))
            photo = self.photos[photo_id]
            result = {
                "changed": False,
                "photo": self.info(photo_id),
                "edit": copy.deepcopy(photo["edit"]),
                "history": {"steps": [], "cursor": -1, "can_undo": False, "can_redo": False},
            }
            if photo_id not in self.omit_revision:
                result["revision"] = self.revisions[photo_id]
            return result
        if method == "select":
            target = params.get("photo")
            if target in self.select_error:
                raise ValueError(self.select_error[target])
            photo_id = self.resolve(target)
            self.current = photo_id
            return {"photo": self.info(photo_id)}
        if method == "set":
            target = params.get("photo")
            photo_id = self.resolve(target) if target else self.resolve("")
            self.set_attempts.append(copy.deepcopy(params))
            revision = params.get("revision")
            if not isinstance(revision, str) or revision != self.revisions[photo_id]:
                raise ValueError("revision mismatch")
            patch = params.get("patch")
            if not isinstance(patch, dict):
                raise ValueError("missing patch")
            if target and photo_id != self.current:
                self.current = photo_id
            old = copy.deepcopy(self.photos[photo_id]["edit"])
            new = copy.deepcopy(old)
            merge_dict(new, patch)
            changed = new != old
            self.set_calls.append(
                {
                    "photo": photo_id,
                    "name": params.get("name"),
                    "revision": revision,
                    "patch": copy.deepcopy(patch),
                    "changed": changed,
                }
            )
            if changed:
                self.photos[photo_id]["edit"] = new
                self.photos[photo_id]["has_edits"] = True
                new_revision = self.bump(photo_id)
            else:
                new_revision = self.revisions[photo_id]
            return {
                "changed": changed,
                "photo": self.info(photo_id),
                "edit": copy.deepcopy(self.photos[photo_id]["edit"]),
                "history": {
                    "steps": [params.get("name")] if changed else [],
                    "cursor": 0 if changed else -1,
                    "can_undo": changed,
                    "can_redo": False,
                },
                "revision": new_revision,
            }
        raise ValueError("unknown method: " + str(method))

    def render(self, **kwargs):
        self.render_calls.append(copy.deepcopy(kwargs))
        photo_id = kwargs.get("photo")
        if not isinstance(photo_id, str) or not photo_id:
            raise ValueError("photo is required")
        if photo_id != self.current:
            raise ValueError("photo is not current: " + photo_id)
        revision = kwargs.get("revision")
        if revision is not None and revision != self.revisions[photo_id]:
            raise ValueError("revision mismatch")
        if photo_id in self.fail_render:
            error = self.fail_render[photo_id]
            if isinstance(error, BaseException):
                raise error
            raise ValueError(str(error))
        width, height, pixels = self.photos[photo_id]["image"]()
        if photo_id in self.bump_after_render:
            self.bump(photo_id)
        return width, height, pixels


class TasteTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.support = self.tmp.name
        self.mock = MockGhest(self.support)
        self.memory_path = os.path.join(self.support, ghest_taste.MEMORY_FILENAME)

    def tearDown(self):
        self.tmp.cleanup()

    def tool(self, name, args=None):
        return ghest_taste.handle(name, {} if args is None else args, self.mock.call, self.mock.render)

    def opt_in(self):
        return self.tool("ghest_taste_opt_in", {"enabled": True})

    def add_basic(self, photo_id="p1", current=True, **kwargs):
        edit = kwargs.pop("edit", None)
        self.mock.add_photo(photo_id, **kwargs) if edit is None else self.mock.add_photo(photo_id, edit=edit, **kwargs)
        if current:
            self.mock.current = photo_id
        return photo_id

    def memory_json(self):
        with open(self.memory_path, "r", encoding="utf-8") as handle:
            return json.load(handle)


class ToolsAndMemoryTests(TasteTestCase):
    def test_tool_definitions_and_dispatch_errors(self):
        names = [tool["name"] for tool in ghest_taste.TOOLS]
        self.assertEqual(len(names), len(set(names)))
        for tool in ghest_taste.TOOLS:
            self.assertTrue(tool["name"].startswith("ghest_taste_"))
            self.assertTrue(tool["description"])
            self.assertEqual(tool["inputSchema"]["type"], "object")
            self.assertIsInstance(tool["inputSchema"].get("properties"), dict)
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_unknown", {})
        with self.assertRaises(ValueError):
            ghest_taste.handle("ghest_taste_status", [], self.mock.call, self.mock.render)
        with self.assertRaises(ValueError):
            ghest_taste.handle("", {}, self.mock.call, self.mock.render)

    def test_status_and_opt_in_lifecycle(self):
        self.add_basic("p1")
        status = self.tool("ghest_taste_status")
        self.assertFalse(status["enabled"])
        self.assertFalse(status["exists"])
        self.assertEqual(status["path"], self.memory_path)
        self.assertEqual(status["counts"], {"approved": 0, "corrections": 0, "film": 0, "references": 0})
        self.assertFalse(os.path.exists(self.memory_path))
        got = self.tool("ghest_taste_get")
        self.assertFalse(got["enabled"])
        self.assertEqual(got["profile"]["target_deltas"], {})
        self.assertFalse(os.path.exists(self.memory_path))
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_record_approval", {})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_grade", {})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_opt_in", {})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_opt_in", {"enabled": "yes"})
        self.opt_in()
        self.assertTrue(os.path.exists(self.memory_path))
        data = self.memory_json()
        self.assertEqual(data["version"], 1)
        self.assertTrue(data["enabled"])
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(os.stat(self.memory_path).st_mode), 0o600)
        self.tool("ghest_taste_record_approval", {"patch": {"exposure": 0.2}})
        self.tool("ghest_taste_opt_in", {"enabled": False})
        off = self.tool("ghest_taste_status")
        self.assertFalse(off["enabled"])
        self.assertEqual(off["counts"]["approved"], 1)
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_record_approval", {"patch": {"exposure": 0.1}})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_grade", {})
        self.opt_in()
        got = self.tool("ghest_taste_get")
        self.assertTrue(got["enabled"])
        self.assertAlmostEqual(got["profile"]["target_deltas"]["exposure"], 0.2)

    def test_approval_full_and_sparse_learning(self):
        self.opt_in()
        self.add_basic("p1", edit=make_edit(exposure=0.4, contrast=10))
        first = self.tool("ghest_taste_record_approval", {})
        self.assertEqual(first["recorded"], "approved_edit")
        self.assertAlmostEqual(first["deltas"]["exposure"], 0.4)
        self.assertAlmostEqual(first["deltas"]["contrast"], 10.0)
        profile = self.tool("ghest_taste_get")["profile"]
        self.assertAlmostEqual(profile["target_deltas"]["exposure"], 0.4)
        self.assertAlmostEqual(profile["target_deltas"]["contrast"], 10.0)
        self.assertNotIn("temperature", profile["target_deltas"])
        self.add_basic("p2", current=False)
        self.tool("ghest_taste_record_approval", {"photo": "p2"})
        profile = self.tool("ghest_taste_get")["profile"]
        self.assertAlmostEqual(profile["target_deltas"]["exposure"], 0.2)
        self.assertAlmostEqual(profile["target_deltas"]["contrast"], 5.0)
        self.tool("ghest_taste_record_approval", {"patch": {"contrast": 8}, "tags": ["Portrait"]})
        profile = self.tool("ghest_taste_get")["profile"]
        self.assertAlmostEqual(profile["target_deltas"]["exposure"], 0.2)
        self.assertAlmostEqual(profile["target_deltas"]["contrast"], 6.0)
        scoped = self.tool("ghest_taste_get", {"tags": ["portrait"]})
        self.assertEqual(scoped["tags"], ["portrait"])
        self.assertAlmostEqual(scoped["profile"]["target_deltas"]["contrast"], 8.0)
        self.assertNotIn("exposure", scoped["profile"]["target_deltas"])
        self.assertEqual(len(self.memory_json()["approved"]), 3)
        self.assertEqual(self.memory_json()["approved"][2]["tags"], ["portrait"])

    def test_approval_from_patch_validation(self):
        self.opt_in()
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_record_approval", {"patch": {"crop": {"x": 0.1}}})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_record_approval", {"patch": {"exposure": "bright"}})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_record_approval", {"patch": "exposure"})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_record_approval", {"patch": {"hsl": []}})
        result = self.tool("ghest_taste_record_approval", {"patch": {"exposure": 0.25, "unknown": 1}})
        self.assertEqual(result["deltas"], {"exposure": 0.25})

    def test_correction_learning_and_bias(self):
        self.opt_in()
        self.add_basic("p1", edit=make_edit(exposure=0.3, contrast=10))
        result = self.tool(
            "ghest_taste_record_correction",
            {"ai_patch": {"exposure": 0.8, "contrast": 10}},
        )
        self.assertAlmostEqual(result["deltas"]["exposure"], 0.3)
        self.assertAlmostEqual(result["deltas"]["contrast"], 10.0)
        self.assertAlmostEqual(result["correction"]["exposure"], -0.5)
        self.assertNotIn("contrast", result["correction"])
        profile = self.tool("ghest_taste_get")["profile"]
        self.assertAlmostEqual(profile["target_deltas"]["exposure"], 0.3)
        self.assertAlmostEqual(profile["target_deltas"]["contrast"], 10.0)
        self.assertAlmostEqual(profile["bias"]["exposure"], -0.5)
        result2 = self.tool(
            "ghest_taste_record_correction",
            {
                "ai_patch": {"exposure": 0.8, "contrast": 10},
                "corrected_patch": {"exposure": 0.2, "contrast": 10},
            },
        )
        self.assertAlmostEqual(result2["correction"]["exposure"], -0.6)
        profile = self.tool("ghest_taste_get")["profile"]
        self.assertAlmostEqual(profile["target_deltas"]["exposure"], 0.25)
        self.assertAlmostEqual(profile["bias"]["exposure"], -0.55)
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_record_correction", {})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_record_correction", {"ai_patch": []})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_record_correction", {"ai_patch": {}, "corrected_patch": {}})

    def test_film_preferences(self):
        self.opt_in()
        self.tool("ghest_taste_record_film", {"stock": "kodak_portra_400"})
        self.tool("ghest_taste_record_film", {"stock": "kodak_portra_400"})
        self.tool("ghest_taste_record_film", {"stock": "cinestill_800t"})
        film = self.tool("ghest_taste_get")["profile"]["film"]
        self.assertEqual(film["stock"], "kodak_portra_400")
        self.assertAlmostEqual(film["scores"]["kodak_portra_400"], 2.0)
        self.assertAlmostEqual(film["scores"]["cinestill_800t"], 1.0)
        self.assertEqual(film["settings_deltas"], {})
        self.tool(
            "ghest_taste_record_film",
            {"stock": "kodak_portra_400", "settings": {"grain": 1.2, "contrast": 1.2}},
        )
        self.tool(
            "ghest_taste_record_film",
            {"stock": "kodak_portra_400", "settings": {"grain": 0.8}},
        )
        film = self.tool("ghest_taste_get")["profile"]["film"]
        self.assertAlmostEqual(film["settings_deltas"]["grain"], 1.0)
        self.assertAlmostEqual(film["settings_deltas"]["contrast"], 0.2)
        self.tool("ghest_taste_record_film", {"stock": "cinestill_800t", "enabled": False})
        film = self.tool("ghest_taste_get")["profile"]["film"]
        self.assertEqual(film["stock"], "kodak_portra_400")
        self.assertNotIn("cinestill_800t", film["scores"])
        self.tool("ghest_taste_record_film", {"stock": "fuji_pro_400h", "tags": ["Portrait"], "weight": 10})
        scoped = self.tool("ghest_taste_get", {"tags": ["portrait"]})["profile"]["film"]
        self.assertEqual(scoped["stock"], "fuji_pro_400h")
        self.assertEqual(list(scoped["scores"].keys()), ["fuji_pro_400h"])
        empty = self.tool("ghest_taste_get", {"tags": ["nothing"]})["profile"]["film"]
        self.assertIsNone(empty["stock"])
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_record_film", {"stock": "not_a_stock"})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_record_film", {"stock": "kodak_portra_400", "settings": {"bad": 1}})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_record_film", {"stock": "kodak_portra_400", "settings": {"grain": 99}})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_record_film", {"weight": 1})

    def test_auto_film_from_approved_edit(self):
        self.opt_in()
        self.add_basic(
            "p1",
            edit=make_edit(film={"enabled": True, "stock": "kodak_portra_400", "grain": 0.6}),
        )
        self.tool("ghest_taste_record_approval", {})
        counts = self.tool("ghest_taste_status")["counts"]
        self.assertEqual(counts["film"], 1)
        film = self.tool("ghest_taste_get")["profile"]["film"]
        self.assertEqual(film["stock"], "kodak_portra_400")
        self.assertAlmostEqual(film["settings_deltas"]["grain"], 0.6)
        self.assertNotIn("contrast", film["settings_deltas"])

    def test_references_and_tags(self):
        self.opt_in()
        self.add_basic("p1", edit=make_edit(exposure=0.5))
        added = self.tool(
            "ghest_taste_reference",
            {"photo": "p1", "tags": ["Portrait", "Warm"], "note": "favorite"},
        )
        ref = added["reference"]
        self.assertTrue(ref["full"])
        self.assertAlmostEqual(ref["deltas"]["exposure"], 0.5)
        self.assertEqual(ref["tags"], ["portrait", "warm"])
        self.tool("ghest_taste_reference", {"patch": {"exposure": -0.2}, "tags": ["landscape"]})
        listing = self.tool("ghest_taste_reference", {"action": "list"})
        self.assertEqual(listing["count"], 2)
        tagged = self.tool("ghest_taste_reference", {"action": "list", "tags": ["portrait"]})
        self.assertEqual(tagged["count"], 1)
        profile = self.tool("ghest_taste_get")["profile"]
        self.assertAlmostEqual(profile["target_deltas"]["exposure"], 0.15)
        portrait = self.tool("ghest_taste_get", {"tags": ["portrait"]})["profile"]
        self.assertAlmostEqual(portrait["target_deltas"]["exposure"], 0.5)
        landscape = self.tool("ghest_taste_get", {"tags": ["landscape"]})["profile"]
        self.assertAlmostEqual(landscape["target_deltas"]["exposure"], -0.2)
        nothing = self.tool("ghest_taste_get", {"tags": ["none"]})["profile"]
        self.assertEqual(nothing["target_deltas"], {})
        self.assertIsNone(nothing["film"]["stock"])
        removed = self.tool("ghest_taste_reference", {"action": "remove", "photo": "p1"})
        self.assertEqual(removed["removed"], 1)
        self.assertEqual(removed["counts"]["references"], 1)
        removed2 = self.tool("ghest_taste_reference", {"action": "remove", "id": listing["references"][1]["id"]})
        self.assertEqual(removed2["removed"], 1)
        self.assertEqual(removed2["counts"]["references"], 0)
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_reference", {"action": "remove", "id": "missing"})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_reference", {})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_reference", {"action": "bad"})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_reference", {"patch": {"exposure": 0.1}, "weight": 0})
        self.tool("ghest_taste_opt_in", {"enabled": False})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_reference", {"patch": {"exposure": 0.1}})
        self.assertEqual(self.tool("ghest_taste_reference", {"action": "list"})["count"], 0)

    def test_forget(self):
        self.opt_in()
        self.tool("ghest_taste_record_approval", {"patch": {"exposure": 0.2}, "tags": ["a"]})
        self.tool("ghest_taste_record_approval", {"patch": {"contrast": 10}, "tags": ["b"]})
        self.tool(
            "ghest_taste_record_correction",
            {"ai_patch": {"exposure": 0.5}, "corrected_patch": {"exposure": 0.2}, "tags": ["a"]},
        )
        self.tool("ghest_taste_record_film", {"stock": "kodak_portra_400", "tags": ["a"]})
        self.tool("ghest_taste_reference", {"patch": {"exposure": 0.1}, "tags": ["b"]})
        counts = self.tool("ghest_taste_status")["counts"]
        self.assertEqual(counts, {"approved": 2, "corrections": 1, "film": 1, "references": 1})
        result = self.tool("ghest_taste_forget", {"tag": "a"})
        self.assertEqual(result["removed"], 3)
        self.assertEqual(result["counts"], {"approved": 1, "corrections": 0, "film": 0, "references": 1})
        result = self.tool("ghest_taste_forget", {"what": "references"})
        self.assertEqual(result["removed"], 1)
        self.assertEqual(result["counts"]["references"], 0)
        self.assertTrue(result["enabled"])
        self.tool("ghest_taste_record_approval", {"patch": {"exposure": 0.2}, "tags": ["c"]})
        result = self.tool("ghest_taste_forget", {})
        self.assertEqual(result["removed"], 2)
        self.assertEqual(result["counts"], {"approved": 0, "corrections": 0, "film": 0, "references": 0})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_forget", {"what": "bad"})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_forget", {"tag": ""})

    def test_forget_disabled_without_file_does_not_create_file(self):
        result = self.tool("ghest_taste_forget", {})
        self.assertEqual(result["removed"], 0)
        self.assertFalse(os.path.exists(self.memory_path))

    def test_atomic_write_failure_keeps_old_file(self):
        self.opt_in()
        self.tool("ghest_taste_record_approval", {"patch": {"exposure": 0.3}})
        with open(self.memory_path, "r", encoding="utf-8") as handle:
            before = handle.read()
        with umock.patch.object(ghest_taste.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(ValueError):
                self.tool("ghest_taste_forget", {})
        with open(self.memory_path, "r", encoding="utf-8") as handle:
            after = handle.read()
        self.assertEqual(before, after)
        leftovers = [name for name in os.listdir(self.support) if name != ghest_taste.MEMORY_FILENAME]
        self.assertEqual(leftovers, [])

    def test_corrupt_memory_is_not_overwritten(self):
        self.opt_in()
        with open(self.memory_path, "w", encoding="utf-8") as handle:
            handle.write("not json")
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_get")
        with open(self.memory_path, "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "not json")
        with open(self.memory_path, "w", encoding="utf-8") as handle:
            json.dump({"version": 99, "enabled": True}, handle)
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_status")
        with open(self.memory_path, "w", encoding="utf-8") as handle:
            json.dump({"version": 1, "enabled": True, "approved": "bad"}, handle)
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_get")


class StatsAndGradeTests(TasteTestCase):
    def test_image_stats(self):
        stats = ghest_taste._image_stats(8, 8, bytes(8 * 8 * 3))
        self.assertAlmostEqual(stats["mean_luma"], 0.0)
        self.assertAlmostEqual(stats["shadow_clip"], 1.0)
        self.assertAlmostEqual(stats["highlight_clip"], 0.0)
        white = ghest_taste._image_stats(8, 8, bytes([255, 255, 255]) * 64)
        self.assertAlmostEqual(white["mean_luma"], 1.0)
        self.assertAlmostEqual(white["highlight_clip"], 1.0)
        self.assertAlmostEqual(white["shadow_clip"], 0.0)
        gray = ghest_taste._image_stats(8, 8, bytes([128, 128, 128]) * 64)
        self.assertAlmostEqual(gray["mean_luma"], 128 / 255.0, places=4)
        self.assertAlmostEqual(gray["span"], 0.0)
        warm = ghest_taste._image_stats(4, 4, bytes([200, 100, 50]) * 16)
        self.assertGreater(warm["warmth"], 0.1)
        self.assertGreater(warm["magenta"], 0.0)
        width, height, pixels = split_image((255, 255, 255), (100, 100, 100))()
        split = ghest_taste._image_stats(width, height, pixels)
        self.assertAlmostEqual(split["highlight_clip"], 0.5, places=2)
        self.assertGreater(split["span"], 0.4)
        with self.assertRaises(ValueError):
            ghest_taste._image_stats(8, 8, b"short")
        with self.assertRaises(ValueError):
            ghest_taste._image_stats(0, 8, b"")
        with self.assertRaises(ValueError):
            ghest_taste._image_stats(True, 8, bytes(8 * 3))
        with self.assertRaises(ValueError):
            ghest_taste._image_stats(8, 8, None)

    def _setup_adaptive_memory(self):
        self.opt_in()
        self.tool(
            "ghest_taste_record_approval",
            {
                "patch": {
                    "exposure": 0.3,
                    "contrast": 10,
                    "highlights": -20,
                    "shadows": 10,
                    "saturation": 20,
                    "temperature": 15,
                    "grain_amount": 15,
                }
            },
        )

    def test_grade_dry_run_adapts_per_photo(self):
        self._setup_adaptive_memory()
        self.add_basic("dark", current=False, image=solid_image(30, 30, 30))
        self.add_basic("bright", current=False, image=solid_image(220, 220, 220))
        self.add_basic("clipped", current=False, image=split_image((255, 255, 255), (100, 100, 100)))
        self.add_basic("ramp", current=False, image=ramp_image(60, 200))
        self.add_basic("warm", current=False, image=solid_image(240, 170, 100))
        self.add_basic("cool", current=False, image=solid_image(90, 150, 240))
        self.add_basic("muted", current=False, image=solid_image(128, 120, 112))
        self.add_basic("saturated", current=False, image=solid_image(250, 20, 20))
        self.mock.current = "warm"
        edits_before = {pid: copy.deepcopy(p["edit"]) for pid, p in self.mock.photos.items()}
        revisions_before = dict(self.mock.revisions)
        with open(self.memory_path, "rb") as handle:
            memory_before = handle.read()
        result = self.tool("ghest_taste_grade", {})
        self.assertTrue(result["dry_run"])
        self.assertFalse(result["apply"])
        self.assertEqual(self.mock.set_calls, [])
        self.assertEqual(self.mock.set_attempts, [])
        self.assertEqual(self.mock.current, "warm")
        self.assertTrue(result["selection_restored"])
        self.assertEqual(result["original_photo"], "warm")
        selects = [params for method, params in self.mock.call_log if method == "select"]
        self.assertEqual(selects[-1]["photo"], "warm")
        for pid, photo in self.mock.photos.items():
            self.assertEqual(photo["edit"], edits_before[pid])
        with open(self.memory_path, "rb") as handle:
            self.assertEqual(handle.read(), memory_before)
        self.assertEqual(result["summary"]["proposed"], 8)
        self.assertEqual(len(self.mock.render_calls), 8)
        for call in self.mock.render_calls:
            self.assertEqual(call["max_size"], 128)
            self.assertEqual(call["revision"], revisions_before[call["photo"]])
        by_id = {item["photo"]: item for item in result["results"]}
        for item in result["results"]:
            self.assertEqual(item["status"], "proposed")
            self.assertTrue(item["patch"])
        dark = by_id["dark"]["patch"]
        bright = by_id["bright"]["patch"]
        clipped = by_id["clipped"]["patch"]
        ramp = by_id["ramp"]["patch"]
        warm = by_id["warm"]["patch"]
        cool = by_id["cool"]["patch"]
        muted = by_id["muted"]["patch"]
        saturated = by_id["saturated"]["patch"]
        self.assertGreater(dark["exposure"], bright["exposure"])
        self.assertAlmostEqual(dark["exposure"], 0.55, places=3)
        self.assertAlmostEqual(bright["exposure"], 0.05, places=3)
        self.assertLess(clipped["highlights"], -25.0)
        self.assertAlmostEqual(dark["contrast"], 22.0, places=3)
        self.assertLess(ramp["contrast"], dark["contrast"])
        self.assertLess(saturated["saturation"], muted["saturation"])
        self.assertAlmostEqual(saturated["saturation"], 8.72, places=2)
        self.assertLess(warm["temperature"], cool["temperature"])
        self.assertAlmostEqual(warm["temperature"], 5.25, places=2)
        self.assertAlmostEqual(cool["temperature"], 15.0, places=2)
        for item in result["results"]:
            patch = item["patch"]
            self.assertGreaterEqual(patch["exposure"], -5)
            self.assertLessEqual(patch["exposure"], 5)
            self.assertGreaterEqual(patch["contrast"], -100)
            self.assertLessEqual(patch["contrast"], 100)
            self.assertGreaterEqual(patch["grain_amount"], 0)
            self.assertAlmostEqual(patch["grain_amount"], 15.0)

    def test_grade_apply_revision_guard_name_and_restore(self):
        self.opt_in()
        self.tool("ghest_taste_record_approval", {"patch": {"grain_amount": 20, "exposure": 0.2}})
        self.add_basic("p1", current=False, name="one", image=solid_image(40, 40, 40))
        self.add_basic("p2", current=False, name="two", image=solid_image(215, 215, 215))
        self.add_basic("p3", current=True, name="three", image=solid_image(128, 128, 128))
        self.mock.current = "p3"
        rev_before = dict(self.mock.revisions)
        p3_edit = copy.deepcopy(self.mock.photos["p3"]["edit"])
        result = self.tool(
            "ghest_taste_grade",
            {"photos": ["p1", "p2"], "apply": True, "name": "Evening", "max_size": 64},
        )
        self.assertFalse(result["dry_run"])
        self.assertTrue(result["apply"])
        self.assertTrue(result["selection_restored"])
        self.assertEqual(result["original_photo"], "p3")
        self.assertEqual(self.mock.current, "p3")
        self.assertEqual(result["summary"]["applied"], 2)
        self.assertEqual(len(self.mock.set_calls), 2)
        self.assertEqual(self.mock.photos["p3"]["edit"], p3_edit)
        for set_call in self.mock.set_calls:
            pid = set_call["photo"]
            self.assertEqual(set_call["name"], "Evening")
            self.assertEqual(set_call["revision"], rev_before[pid])
            self.assertIn("exposure", set_call["patch"])
            self.assertAlmostEqual(set_call["patch"]["grain_amount"], 20.0)
            self.assertTrue(set_call["changed"])
            self.assertAlmostEqual(self.mock.photos[pid]["edit"]["grain_amount"], 20.0)
            self.assertAlmostEqual(
                self.mock.photos[pid]["edit"]["exposure"], set_call["patch"]["exposure"]
            )
            self.assertNotEqual(self.mock.revisions[pid], rev_before[pid])
        for item in result["results"]:
            self.assertEqual(item["status"], "applied")
            self.assertEqual(item["revision"], rev_before[item["photo"]])
            self.assertIn("new_revision", item)
        last_select = [params for method, params in self.mock.call_log if method == "select"][-1]
        self.assertEqual(last_select["photo"], "p3")
        for render_call in self.mock.render_calls:
            self.assertEqual(render_call["max_size"], 64)
            self.assertEqual(render_call["revision"], rev_before[render_call["photo"]])
        dark_patch = next(item["patch"] for item in result["results"] if item["photo"] == "p1")
        bright_patch = next(item["patch"] for item in result["results"] if item["photo"] == "p2")
        self.assertGreater(dark_patch["exposure"], bright_patch["exposure"])

    def test_grade_unchanged_and_duplicate_and_limit(self):
        self.opt_in()
        self.tool("ghest_taste_record_approval", {"patch": {"grain_amount": 20}})
        self.add_basic("p1", current=True, edit=make_edit(grain_amount=20))
        self.add_basic("p2", current=False)
        self.add_basic("p3", current=False)
        result = self.tool("ghest_taste_grade", {"photos": ["p1", "p2", "p2"], "apply": True})
        by_status = {item["photo"]: item["status"] for item in result["results"]}
        self.assertEqual(by_status["p1"], "unchanged")
        self.assertEqual(by_status["p2"], "applied")
        self.assertEqual(result["summary"]["unchanged"], 1)
        self.assertEqual(result["summary"]["applied"], 1)
        self.assertEqual(result["summary"]["skipped"], 0)
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(len(self.mock.set_calls), 1)
        self.assertEqual(self.mock.set_calls[0]["photo"], "p2")
        self.assertEqual(self.mock.current, "p1")
        limited = self.tool("ghest_taste_grade", {"photos": ["p1", "p2"], "limit": 1})
        self.assertEqual(len(limited["results"]), 1)
        self.assertEqual(limited["results"][0]["photo"], "p1")
        self.assertEqual(limited["results"][0]["status"], "unchanged")

    def test_grade_conflict_and_errors_do_not_change_photo(self):
        self.opt_in()
        self.tool("ghest_taste_record_approval", {"patch": {"grain_amount": 20}})
        self.add_basic("p1", current=False)
        self.add_basic("p2", current=False)
        self.add_basic("p3", current=True)
        self.mock.current = "p3"
        p1_edit = copy.deepcopy(self.mock.photos["p1"]["edit"])
        self.mock.bump_after_render.add("p1")
        result = self.tool("ghest_taste_grade", {"photos": ["p1", "p2"], "apply": True})
        by_id = {item["photo"]: item for item in result["results"]}
        self.assertEqual(by_id["p1"]["status"], "conflict")
        self.assertIn("error", by_id["p1"])
        self.assertEqual(self.mock.photos["p1"]["edit"], p1_edit)
        self.assertEqual(by_id["p2"]["status"], "applied")
        self.assertEqual(self.mock.current, "p3")
        p1_attempts = [attempt for attempt in self.mock.set_attempts if attempt.get("photo") == "p1"]
        self.assertEqual(len(p1_attempts), 1)
        p2_attempts = [attempt for attempt in self.mock.set_attempts if attempt.get("photo") == "p2"]
        self.assertEqual(len(p2_attempts), 1)
        self.assertTrue(result["selection_restored"])

    def test_grade_dry_run_render_error_never_sets(self):
        self.opt_in()
        self.tool("ghest_taste_record_approval", {"patch": {"grain_amount": 20}})
        self.add_basic("p1", current=False)
        self.add_basic("p2", current=False)
        self.add_basic("p3", current=True)
        self.mock.current = "p3"
        edits_before = {pid: copy.deepcopy(p["edit"]) for pid, p in self.mock.photos.items()}
        self.mock.fail_render["p2"] = ValueError("revision mismatch")
        result = self.tool("ghest_taste_grade", {"photos": ["p1", "p2", "p3"], "apply": False})
        by_id = {item["photo"]: item for item in result["results"]}
        self.assertEqual(by_id["p1"]["status"], "proposed")
        self.assertEqual(by_id["p2"]["status"], "conflict")
        self.assertNotIn("patch", by_id["p2"])
        self.assertEqual(by_id["p3"]["status"], "proposed")
        self.assertEqual(self.mock.set_calls, [])
        self.assertEqual(self.mock.set_attempts, [])
        for pid, photo in self.mock.photos.items():
            self.assertEqual(photo["edit"], edits_before[pid])
        self.assertEqual(self.mock.current, "p3")
        self.assertTrue(result["selection_restored"])

    def test_grade_missing_revision_skips_photo(self):
        self.opt_in()
        self.tool("ghest_taste_record_approval", {"patch": {"grain_amount": 20}})
        self.add_basic("p1", current=False)
        self.add_basic("p2", current=True)
        self.mock.omit_revision.add("p1")
        renders_before = len(self.mock.render_calls)
        result = self.tool("ghest_taste_grade", {"photos": ["p1"], "apply": True})
        item = result["results"][0]
        self.assertEqual(item["status"], "error")
        self.assertIn("revision", item["error"])
        self.assertEqual(len(self.mock.render_calls), renders_before)
        self.assertEqual(self.mock.set_attempts, [])
        self.assertEqual(self.mock.current, "p2")

    def test_grade_restore_failure_raises(self):
        self.opt_in()
        self.tool("ghest_taste_record_approval", {"patch": {"grain_amount": 20}})
        self.add_basic("p1", current=False)
        self.add_basic("p2", current=True)
        self.mock.current = "p2"
        self.mock.select_error["p2"] = "restore failed"
        with self.assertRaises(ValueError) as ctx:
            self.tool("ghest_taste_grade", {"photos": ["p1"], "apply": False})
        self.assertIn("could not restore selection", str(ctx.exception))
        self.assertEqual(self.mock.set_calls, [])
        self.assertEqual(self.mock.photos["p1"]["edit"], make_edit())
        selects = [params.get("photo") for method, params in self.mock.call_log if method == "select"]
        self.assertEqual(selects[-1], "p2")

    def test_grade_tags_select_preferences(self):
        self.opt_in()
        self.tool("ghest_taste_record_approval", {"patch": {"exposure": 0.5}, "tags": ["portrait"]})
        self.tool("ghest_taste_record_approval", {"patch": {"exposure": -0.2}})
        self.add_basic("p1", current=True, image=solid_image(30, 30, 30))
        portrait = self.tool("ghest_taste_grade", {"tags": ["portrait"]})
        portrait_patch = portrait["results"][0]["patch"]
        untagged = self.tool("ghest_taste_grade", {})
        untagged_patch = untagged["results"][0]["patch"]
        self.assertAlmostEqual(portrait_patch["exposure"], 0.75, places=3)
        self.assertAlmostEqual(untagged_patch["exposure"], 0.40, places=3)
        self.assertGreater(portrait_patch["exposure"], untagged_patch["exposure"])
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_grade", {"tags": ["nothing"]})

    def test_grade_film_preference_and_noop(self):
        self.opt_in()
        self.tool(
            "ghest_taste_record_film",
            {"stock": "kodak_portra_400", "settings": {"grain": 1.2}},
        )
        self.add_basic("p1", current=False)
        self.add_basic(
            "p2",
            current=False,
            edit=make_edit(film={"enabled": True, "stock": "cinestill_800t", "grain": 0.2}),
        )
        self.add_basic(
            "p3",
            current=True,
            edit=make_edit(film={"enabled": True, "stock": "kodak_portra_400", "grain": 1.2}),
        )
        self.mock.current = "p3"
        result = self.tool("ghest_taste_grade", {"photos": ["p1", "p2", "p3"]})
        by_id = {item["photo"]: item for item in result["results"]}
        self.assertEqual(
            by_id["p1"]["patch"],
            {"film": {"enabled": True, "stock": "kodak_portra_400", "grain": 1.2}},
        )
        self.assertEqual(
            by_id["p2"]["patch"],
            {"film": {"enabled": True, "stock": "kodak_portra_400", "grain": 1.2}},
        )
        self.assertEqual(by_id["p3"]["status"], "unchanged")
        self.assertEqual(by_id["p3"]["patch"], {})
        with self.assertRaises(ValueError):
            self.tool("ghest_taste_grade", {"include_film": False})
        applied = self.tool("ghest_taste_grade", {"photos": ["p3"], "apply": True})
        self.assertEqual(applied["results"][0]["status"], "unchanged")
        self.assertEqual(self.mock.set_calls, [])

    def test_grade_nested_values_and_clamps(self):
        self.opt_in()
        self.tool(
            "ghest_taste_record_approval",
            {
                "patch": {
                    "hsl": {"red": {"saturation": -20}},
                    "grade_shadows": {"hue": 210, "saturation": 30, "luminance": 10},
                    "contrast": 500,
                }
            },
        )
        self.add_basic("p1", current=True, image=solid_image(128, 128, 128))
        result = self.tool("ghest_taste_grade", {})
        patch = result["results"][0]["patch"]
        self.assertEqual(patch["contrast"], 100.0)
        self.assertEqual(patch["hsl"], {"red": {"saturation": -20.0}})
        self.assertEqual(
            patch["grade_shadows"], {"hue": 210.0, "saturation": 30.0, "luminance": 10.0}
        )

    def test_grade_raw_and_nonraw_temperature_delta(self):
        self.opt_in()
        self.add_basic("r1", current=True, is_raw=True, edit=make_edit(True, temperature=7000))
        self.tool("ghest_taste_record_approval", {})
        approval = self.tool("ghest_taste_get")["profile"]["target_deltas"]
        self.assertAlmostEqual(approval["temperature"], 500.0)
        self.add_basic("n1", current=False, is_raw=False)
        self.add_basic("r2", current=False, is_raw=True)
        result = self.tool("ghest_taste_grade", {"photos": ["n1", "r2"]})
        by_id = {item["photo"]: item for item in result["results"]}
        self.assertNotIn("temperature", by_id["n1"]["patch"])
        self.assertEqual(by_id["r2"]["patch"]["temperature"], 7000.0)

    def test_grade_argument_validation(self):
        self.opt_in()
        self.tool("ghest_taste_record_approval", {"patch": {"grain_amount": 20}})
        self.add_basic("p1", current=True)
        for bad in (
            {"apply": "yes"},
            {"include_film": 1},
            {"max_size": 63},
            {"max_size": 1025},
            {"max_size": "128"},
            {"max_size": True},
            {"limit": 0},
            {"limit": "2"},
            {"name": ""},
            {"photos": []},
            {"photos": [""]},
            {"tags": [""]},
            {"tags": 4},
        ):
            with self.assertRaises(ValueError):
                self.tool("ghest_taste_grade", bad)

    def test_grade_skips_missing_photo(self):
        self.opt_in()
        self.tool("ghest_taste_record_approval", {"patch": {"grain_amount": 20}})
        self.add_basic("p1", current=True, missing=True)
        self.add_basic("p2", current=False)
        result = self.tool("ghest_taste_grade", {"photos": ["p1", "p2"], "apply": True})
        by_id = {item["photo"]: item for item in result["results"]}
        self.assertEqual(by_id["p1"]["status"], "skipped")
        self.assertEqual(by_id["p2"]["status"], "applied")
        self.assertEqual(len(self.mock.set_calls), 1)


if __name__ == "__main__":
    unittest.main()
