#!/usr/bin/env python3
"""Local opt-in taste memory and adaptive batch grading for Ghest agents.

The module has no third-party dependencies. The MCP server passes in two
functions:

    call(method, params) -> dict
        Native Ghest control result, unwrapped. Raises ValueError on failure.
    render(**kwargs) -> (width, height, bytes)
        Tightly packed sRGB RGB8 pixels. Supports max_size, photo (must be the
        current photo), revision, before, patch and region.

Memory is one JSON file in the support directory from `status`. It is never
written or used for grading until the user opts in.
"""
import copy
import json
import math
import os
import tempfile
import uuid
from datetime import datetime, timezone

MEMORY_VERSION = 1
MEMORY_FILENAME = "agent-taste.json"

LEARN_SCALARS = (
    "temperature",
    "tint",
    "exposure",
    "contrast",
    "highlights",
    "shadows",
    "whites",
    "blacks",
    "texture",
    "clarity",
    "dehaze",
    "vibrance",
    "saturation",
    "grade_blending",
    "grade_balance",
    "calib_shadow_tint",
    "calib_red_hue",
    "calib_red_sat",
    "calib_green_hue",
    "calib_green_sat",
    "calib_blue_hue",
    "calib_blue_sat",
    "vignette_amount",
    "vignette_midpoint",
    "vignette_feather",
    "vignette_roundness",
    "vignette_highlights",
    "grain_amount",
    "grain_size",
    "grain_roughness",
    "sharpen_amount",
    "sharpen_radius",
    "sharpen_detail",
    "sharpen_masking",
    "nr_luminance",
    "nr_color",
)
LEARN_HSL_BANDS = ("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta")
LEARN_HSL_PROPS = ("hue", "saturation", "luminance")
LEARN_WHEELS = ("grade_shadows", "grade_midtones", "grade_highlights", "grade_global")
LEARN_WHEEL_PROPS = ("hue", "saturation", "luminance")
LEARN_FILM_FIELDS = (
    "exposure",
    "push",
    "contrast",
    "grain",
    "grain_size",
    "grain_softness",
    "grain_roughness",
    "grain_color",
    "halation",
    "halation_radius",
    "highlight_boost",
    "scatter",
    "bloom",
    "vignette",
    "acutance",
    "sharpness",
    "bleach_bypass",
    "print_exposure",
    "print_contrast",
    "dodge",
    "character",
    "toning_amount",
    "flare",
    "amount",
    "interlayer",
    "auto_balance",
)
SECTIONS = ("approved", "corrections", "film", "references")

TOOLS = [
    {
        "name": "ghest_taste_status",
        "description": "Show if local taste memory is on, its file path and entry counts.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "ghest_taste_opt_in",
        "description": "Turn local taste memory on or off. Off keeps learned data. Memory is off until enabled.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "enabled": {"type": "boolean", "description": "True turns memory on. False turns it off."}
            },
            "required": ["enabled"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ghest_taste_get",
        "description": "Show learned grade preferences, film preferences and counts. Optional tags limit the profile.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional tags. Use only memory entries with one of these tags.",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ghest_taste_record_approval",
        "description": "Record an approved edit as a taste example. Without patch, read the current edit of the photo.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "photo": {"type": "string", "description": "Optional photo id or path. Default: current photo."},
                "patch": {
                    "type": "object",
                    "description": "Optional sparse grade patch that the user approved.",
                },
                "tags": {"type": "array", "items": {"type": "string"}},
                "name": {"type": "string", "description": "Optional label for the example."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ghest_taste_record_correction",
        "description": "Record how the user changed an AI edit. Stores the final look and the difference from the AI patch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "photo": {"type": "string", "description": "Optional photo id or path. Default: current photo."},
                "ai_patch": {
                    "type": "object",
                    "description": "The partial edit that the AI applied.",
                },
                "corrected_patch": {
                    "type": "object",
                    "description": "Optional final sparse grade patch. Without it, read the current edit of the photo.",
                },
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["ai_patch"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ghest_taste_record_film",
        "description": "Record a film stock preference and optional film settings. Without stock, read film from the photo edit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "stock": {"type": "string", "description": "Optional film stock id."},
                "enabled": {"type": "boolean", "description": "True likes the stock. False rejects it."},
                "settings": {
                    "type": "object",
                    "description": "Optional numeric film fields, for example {grain: 1.1}.",
                },
                "photo": {"type": "string", "description": "Optional photo id or path. Default: current photo."},
                "tags": {"type": "array", "items": {"type": "string"}},
                "weight": {"type": "number", "description": "Positive weight. Default 1."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ghest_taste_reference",
        "description": "Add, remove or list tagged reference looks. A reference with no patch reads the photo edit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "remove", "list"], "description": "Default: add."},
                "id": {"type": "string", "description": "Reference id for remove."},
                "photo": {"type": "string", "description": "Photo id or path."},
                "patch": {"type": "object", "description": "Optional grade patch for the reference look."},
                "tags": {"type": "array", "items": {"type": "string"}},
                "note": {"type": "string"},
                "weight": {"type": "number", "description": "Positive weight. Default 1."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ghest_taste_forget",
        "description": "Remove learned taste data. Optional tag removes only entries with that tag.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "what": {
                    "type": "string",
                    "enum": ["all", "approved", "corrections", "film", "references"],
                    "description": "Memory section to clear. Default: all.",
                },
                "tag": {"type": "string", "description": "Optional tag filter."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ghest_taste_grade",
        "description": "Grade catalog photos with learned taste. Dry run by default. Each photo adapts to its image statistics. Apply uses a revision guard and restores the selection.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "photos": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional photo ids or paths. Default: all catalog photos.",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional tags. Use only memory entries with one of these tags.",
                },
                "apply": {"type": "boolean", "description": "Default false: dry run. True writes edits."},
                "include_film": {"type": "boolean", "description": "Default true: include film preference."},
                "max_size": {"type": "integer", "description": "Stats render long edge, 64..1024. Default 128."},
                "limit": {"type": "integer", "description": "Optional maximum number of photos."},
                "name": {"type": "string", "description": "History step name. Default: Taste grade."},
            },
            "additionalProperties": False,
        },
    },
]


# ---------------------------------------------------------------------------
# Small value helpers


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _new_id():
    return uuid.uuid4().hex[:12]


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _round(value, digits=6):
    result = round(float(value), digits)
    return 0.0 if result == 0 else result


def _clamp(value, low, high):
    if low is not None and value < low:
        value = low
    if high is not None and value > high:
        value = high
    return value


def _num_or_none(value):
    return float(value) if _is_number(value) else None


def _positive_number(value, name, default=None):
    if value is None:
        if default is None:
            raise ValueError(name + " is required")
        return float(default)
    if not _is_number(value) or float(value) <= 0:
        raise ValueError(name + " must be a positive number")
    return float(value)


def _norm_tags(value):
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise ValueError("tags must be an array of strings")
    out = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("tags must be non-empty strings")
        tag = item.strip().lower()
        if tag not in out:
            out.append(tag)
    return out


def _norm_photos(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value:
        raise ValueError("photos must be a non-empty array of photo ids or paths")
    out = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("photos must be non-empty strings")
        if item not in out:
            out.append(item)
    return out


def _entry_tags(entry):
    tags = entry.get("tags") if isinstance(entry, dict) else None
    if not isinstance(tags, list):
        return set()
    return {t.strip().lower() for t in tags if isinstance(t, str) and t.strip()}


# ---------------------------------------------------------------------------
# Memory file (support dir from status, atomic writes)


def _empty_memory():
    return {
        "version": MEMORY_VERSION,
        "enabled": False,
        "created_at": None,
        "updated_at": None,
        "approved": [],
        "corrections": [],
        "film": [],
        "references": [],
    }


def _memory_location(call):
    status = call("status", {})
    if not isinstance(status, dict):
        raise ValueError("Ghest status returned an invalid result")
    support = status.get("support")
    if not isinstance(support, str) or not support.strip():
        raise ValueError("Ghest status did not return a support directory")
    return os.path.join(support, MEMORY_FILENAME), status


def _load_memory(path):
    if not os.path.exists(path):
        return _empty_memory()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("cannot read taste memory: " + str(exc))
    if not isinstance(data, dict):
        raise ValueError("taste memory file is not a JSON object")
    version = data.get("version", MEMORY_VERSION)
    if version != MEMORY_VERSION:
        raise ValueError("unsupported taste memory version: " + str(version))
    memory = _empty_memory()
    memory["enabled"] = bool(data.get("enabled", False))
    if isinstance(data.get("created_at"), str):
        memory["created_at"] = data["created_at"]
    if isinstance(data.get("updated_at"), str):
        memory["updated_at"] = data["updated_at"]
    for key in SECTIONS:
        value = data.get(key, [])
        if value is None:
            value = []
        if not isinstance(value, list):
            raise ValueError("taste memory section is not a list: " + key)
        for item in value:
            if not isinstance(item, dict):
                raise ValueError("taste memory entry is not an object in " + key)
        memory[key] = [copy.deepcopy(item) for item in value]
    return memory


def _save_memory(path, memory):
    support = os.path.dirname(path) or "."
    memory["version"] = MEMORY_VERSION
    memory["enabled"] = bool(memory.get("enabled", False))
    if not memory.get("created_at"):
        memory["created_at"] = _now()
    memory["updated_at"] = _now()
    try:
        text = json.dumps(memory, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ValueError("cannot encode taste memory: " + str(exc))
    fd = -1
    tmp = None
    try:
        os.makedirs(support, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".agent-taste-", suffix=".tmp", dir=support)
        try:
            os.fchmod(fd, 0o600)
        except (AttributeError, OSError):
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        tmp = None
    except OSError as exc:
        raise ValueError("cannot write taste memory: " + str(exc))
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _require_enabled(memory):
    if not memory.get("enabled"):
        raise ValueError("taste memory is off; use ghest_taste_opt_in with enabled=true first")


def _counts(memory):
    return {key: len(memory.get(key, [])) for key in SECTIONS}


# ---------------------------------------------------------------------------
# Schema helpers


def _call_schema(call, photo=None):
    schema = call("schema", {"photo": photo} if photo else {})
    if not isinstance(schema, dict) or not isinstance(schema.get("fields"), dict) or not schema["fields"]:
        raise ValueError("Ghest schema returned no fields")
    temp = schema["fields"].get("temperature", {})
    if schema.get("is_raw") and temp.get("as_shot"):
        # A stored zero means the camera white balance, never zero Kelvin.
        temp["default"] = temp["as_shot"]
    return schema


def _schema_fields(schema):
    if not isinstance(schema, dict):
        return {}
    fields = schema.get("fields")
    return fields if isinstance(fields, dict) else {}


def _film_fields(schema):
    film = _schema_fields(schema).get("film")
    if not isinstance(film, dict):
        return {}
    fields = film.get("fields")
    return fields if isinstance(fields, dict) else {}


def _learnable_defaults(schema):
    fields = _schema_fields(schema)
    out = {}
    for key in LEARN_SCALARS:
        spec = fields.get(key)
        if isinstance(spec, dict) and _is_number(spec.get("default")):
            out[key] = float(spec["default"])
    hsl = fields.get("hsl")
    if isinstance(hsl, dict):
        bands = hsl.get("bands")
        props = hsl.get("properties")
        bands = [b for b in bands if b in LEARN_HSL_BANDS] if isinstance(bands, list) else list(LEARN_HSL_BANDS)
        props = [p for p in props if p in LEARN_HSL_PROPS] if isinstance(props, list) else list(LEARN_HSL_PROPS)
        default = hsl.get("default")
        default = float(default) if _is_number(default) else 0.0
        for band in bands:
            for prop in props:
                out["hsl.%s.%s" % (band, prop)] = default
    grading = fields.get("grading")
    if isinstance(grading, dict):
        wheels = grading.get("wheels")
        wheels = [w for w in wheels if w in LEARN_WHEELS] if isinstance(wheels, list) else list(LEARN_WHEELS)
        properties = grading.get("properties")
        properties = properties if isinstance(properties, dict) else {}
        for wheel in wheels:
            for prop in LEARN_WHEEL_PROPS:
                spec = properties.get(prop)
                default = spec.get("default") if isinstance(spec, dict) else 0.0
                default = float(default) if _is_number(default) else 0.0
                out["%s.%s" % (wheel, prop)] = default
    return out


def _film_defaults(schema):
    fields = _film_fields(schema)
    out = {}
    for key in LEARN_FILM_FIELDS:
        spec = fields.get(key)
        if isinstance(spec, dict) and _is_number(spec.get("default")):
            out[key] = float(spec["default"])
    return out


def _path_spec(path, schema):
    fields = _schema_fields(schema)
    if "." not in path:
        spec = fields.get(path)
        if not isinstance(spec, dict) or not _is_number(spec.get("default")):
            return None
        return float(spec["default"]), _num_or_none(spec.get("min")), _num_or_none(spec.get("max"))
    if path.startswith("hsl."):
        spec = fields.get("hsl")
        if not isinstance(spec, dict):
            return None
        default = spec.get("default", 0.0)
        default = float(default) if _is_number(default) else 0.0
        return default, _num_or_none(spec.get("min")), _num_or_none(spec.get("max"))
    parts = path.split(".")
    if len(parts) == 2 and parts[0] in LEARN_WHEELS:
        grading = fields.get("grading")
        if not isinstance(grading, dict):
            return None
        properties = grading.get("properties")
        if not isinstance(properties, dict):
            return None
        spec = properties.get(parts[1])
        if not isinstance(spec, dict):
            return 0.0, None, None
        default = spec.get("default", 0.0)
        default = float(default) if _is_number(default) else 0.0
        return default, _num_or_none(spec.get("min")), _num_or_none(spec.get("max"))
    return None


# ---------------------------------------------------------------------------
# Value extraction and learning


def _get_path_value(obj, path, default):
    current = obj
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return default
    return float(current) if _is_number(current) else default


def _extract_full_values(edit, defaults):
    values = {path: _get_path_value(edit, path, default) for path, default in defaults.items()}
    if values.get("temperature") == 0:
        values["temperature"] = defaults["temperature"]
    return values


def _extract_sparse_values(patch, defaults):
    values = {}
    for key in LEARN_SCALARS:
        if key not in patch:
            continue
        value = patch[key]
        if not _is_number(value):
            raise ValueError(key + " must be a finite number")
        if key in defaults:
            values[key] = defaults[key] if key == "temperature" and value == 0 else float(value)
    if "hsl" in patch:
        hsl = patch["hsl"]
        if not isinstance(hsl, dict):
            raise ValueError("hsl must be an object")
        for band in LEARN_HSL_BANDS:
            band_obj = hsl.get(band)
            if band_obj is None:
                continue
            if not isinstance(band_obj, dict):
                raise ValueError("hsl.%s must be an object" % band)
            for prop in LEARN_HSL_PROPS:
                if prop not in band_obj:
                    continue
                value = band_obj[prop]
                path = "hsl.%s.%s" % (band, prop)
                if not _is_number(value):
                    raise ValueError(path + " must be a finite number")
                if path in defaults:
                    values[path] = float(value)
    for wheel in LEARN_WHEELS:
        if wheel not in patch:
            continue
        wheel_obj = patch[wheel]
        if not isinstance(wheel_obj, dict):
            raise ValueError(wheel + " must be an object")
        for prop in LEARN_WHEEL_PROPS:
            if prop not in wheel_obj:
                continue
            value = wheel_obj[prop]
            path = "%s.%s" % (wheel, prop)
            if not _is_number(value):
                raise ValueError(path + " must be a finite number")
            if path in defaults:
                values[path] = float(value)
    return values


def _deltas_from_values(values, defaults, full):
    deltas = {}
    if full:
        known = set(defaults.keys()) | set(values.keys())
        for path in sorted(known):
            default = defaults.get(path, 0.0)
            value = values.get(path, default)
            delta = _round(value - default, 6)
            if abs(delta) > 1e-9:
                deltas[path] = delta
        return deltas, True
    for path, value in values.items():
        default = defaults.get(path, 0.0)
        deltas[path] = _round(value - default, 6)
    return deltas, False


def _has_film_payload(obj):
    return isinstance(obj, dict) and isinstance(obj.get("film"), dict)


def _film_deltas(film_obj, defaults, full):
    deltas = {}
    if full:
        for key, default in defaults.items():
            value = film_obj.get(key, default)
            if not _is_number(value):
                value = default
            delta = _round(float(value) - default, 6)
            if abs(delta) > 1e-9:
                deltas[key] = delta
        return deltas
    for key in LEARN_FILM_FIELDS:
        if key not in film_obj or key not in defaults:
            continue
        value = film_obj[key]
        if not _is_number(value):
            raise ValueError("film.%s must be a finite number" % key)
        deltas[key] = _round(float(value) - defaults[key], 6)
    return deltas


def _parse_film_settings(settings, schema):
    if not isinstance(settings, dict):
        raise ValueError("settings must be an object")
    defaults = _film_defaults(schema)
    fields = _film_fields(schema)
    deltas = {}
    for key, value in settings.items():
        if not isinstance(key, str) or key not in LEARN_FILM_FIELDS or key not in defaults:
            raise ValueError("unsupported film setting: " + str(key))
        if not _is_number(value):
            raise ValueError("film setting %s must be a finite number" % key)
        value = float(value)
        spec = fields.get(key)
        if isinstance(spec, dict):
            low = _num_or_none(spec.get("min"))
            high = _num_or_none(spec.get("max"))
            if (low is not None and value < low) or (high is not None and value > high):
                raise ValueError("film setting %s is out of range" % key)
        deltas[key] = _round(value - defaults[key], 6)
    return deltas


def _add_film_observation(memory, schema, source, film_obj, full, tags, photo_id, weight, at):
    if not isinstance(film_obj, dict):
        return None
    stock = film_obj.get("stock")
    if "enabled" in film_obj:
        enabled = film_obj.get("enabled") is True
    else:
        enabled = isinstance(stock, str) and bool(stock.strip())
    if not enabled:
        return None
    if not isinstance(stock, str) or not stock.strip():
        return None
    stock = stock.strip()
    stocks = schema.get("film_stocks") if isinstance(schema, dict) else None
    if isinstance(stocks, list) and stocks and stock not in stocks:
        return None
    defaults = _film_defaults(schema)
    deltas = _film_deltas(film_obj, defaults, full)
    entry = {
        "id": _new_id(),
        "at": at or _now(),
        "source": source,
        "photo": photo_id,
        "tags": list(tags or []),
        "stock": stock,
        "enabled": True,
        "weight": weight,
        "full": bool(full),
        "deltas": deltas,
    }
    memory["film"].append(entry)
    return entry


def _get_state(call, photo=None):
    params = {"photo": photo} if isinstance(photo, str) and photo else {"photo": ""}
    state = call("get", params)
    if not isinstance(state, dict):
        raise ValueError("Ghest get returned an invalid result")
    info = state.get("photo")
    if not isinstance(info, dict) or not info.get("id"):
        raise ValueError("photo not found: " + (str(photo) if photo else "current"))
    edit = state.get("edit")
    if not isinstance(edit, dict):
        raise ValueError("Ghest get returned no edit")
    return state, info, edit


def _state_revision(state, info=None):
    if isinstance(state, dict):
        revision = state.get("revision")
        if isinstance(revision, str) and revision:
            return revision
    if isinstance(info, dict):
        revision = info.get("revision")
        if isinstance(revision, str) and revision:
            return revision
    return None


def _optional_photo_arg(args):
    photo = args.get("photo")
    if photo is not None and (not isinstance(photo, str) or not photo.strip()):
        raise ValueError("photo must be a non-empty string")
    return photo


# ---------------------------------------------------------------------------
# Profile derivation


def _derive_profile(memory, schema, tags=None):
    tagset = set(tags or [])

    def keep(entry):
        if not tagset:
            return True
        return bool(tagset & _entry_tags(entry))

    defaults = _learnable_defaults(schema)
    all_paths = set(defaults.keys())
    num = {}
    den = {}
    bias_num = {}
    bias_den = {}
    weight_sums = {"approved": 0.0, "corrections": 0.0, "references": 0.0}

    def add_observation(entry, weight, kind):
        if weight <= 0:
            return
        weight_sums[kind] += weight
        deltas = entry.get("deltas")
        deltas = deltas if isinstance(deltas, dict) else {}
        full = bool(entry.get("full", False))
        same_units = entry.get("is_raw") == schema.get("is_raw")
        if full:
            paths = set(all_paths) | {p for p, v in deltas.items() if _is_number(v)}
            for path in paths:
                if path == "temperature" and not same_units:
                    continue
                value = deltas.get(path, 0.0)
                value = float(value) if _is_number(value) else 0.0
                num[path] = num.get(path, 0.0) + weight * value
                den[path] = den.get(path, 0.0) + weight
        else:
            for path, value in deltas.items():
                if path == "temperature" and not same_units:
                    continue
                if not _is_number(value):
                    continue
                if path not in all_paths and _path_spec(path, schema) is None:
                    continue
                num[path] = num.get(path, 0.0) + weight * float(value)
                den[path] = den.get(path, 0.0) + weight

    for entry in memory.get("approved", []):
        if not keep(entry):
            continue
        add_observation(entry, _positive_number(entry.get("weight"), "weight", 1.0), "approved")
    for entry in memory.get("corrections", []):
        if not keep(entry):
            continue
        weight = _positive_number(entry.get("weight"), "weight", 0.75)
        add_observation(entry, weight, "corrections")
        correction = entry.get("correction")
        if isinstance(correction, dict):
            for path, value in correction.items():
                if path == "temperature" and entry.get("is_raw") != schema.get("is_raw"):
                    continue
                if not _is_number(value):
                    continue
                bias_num[path] = bias_num.get(path, 0.0) + weight * float(value)
                bias_den[path] = bias_den.get(path, 0.0) + weight
    for entry in memory.get("references", []):
        if not keep(entry):
            continue
        add_observation(entry, _positive_number(entry.get("weight"), "weight", 1.0), "references")

    target_deltas = {}
    for path in sorted(den):
        if den[path] > 0:
            value = num[path] / den[path]
            if abs(value) > 1e-6:
                target_deltas[path] = _round(value, 4)
    bias = {}
    for path in sorted(bias_den):
        if bias_den[path] > 0:
            value = bias_num[path] / bias_den[path]
            if abs(value) > 1e-6:
                bias[path] = _round(value, 4)

    film_defaults = _film_defaults(schema)
    scores = {}
    stock_settings = {}
    for entry in memory.get("film", []):
        if not keep(entry):
            continue
        stock = entry.get("stock")
        if not isinstance(stock, str) or not stock.strip():
            continue
        stock = stock.strip()
        weight = _positive_number(entry.get("weight"), "weight", 1.0)
        enabled = entry.get("enabled", True) is True
        scores[stock] = scores.get(stock, 0.0) + (weight if enabled else -weight)
        if not enabled:
            continue
        accum = stock_settings.setdefault(stock, {"num": {}, "den": {}})
        deltas = entry.get("deltas")
        deltas = deltas if isinstance(deltas, dict) else {}
        if bool(entry.get("full", False)):
            paths = set(film_defaults.keys()) | {p for p, v in deltas.items() if _is_number(v)}
            for path in paths:
                value = deltas.get(path, 0.0)
                value = float(value) if _is_number(value) else 0.0
                accum["num"][path] = accum["num"].get(path, 0.0) + weight * value
                accum["den"][path] = accum["den"].get(path, 0.0) + weight
        else:
            for path, value in deltas.items():
                if not _is_number(value):
                    continue
                accum["num"][path] = accum["num"].get(path, 0.0) + weight * float(value)
                accum["den"][path] = accum["den"].get(path, 0.0) + weight
    positive_scores = {s: _round(sc, 4) for s, sc in sorted(scores.items()) if abs(sc) > 1e-9}
    best_stock = None
    for stock in sorted(scores):
        if scores[stock] > 1e-9 and (best_stock is None or scores[stock] > scores[best_stock] + 1e-9):
            best_stock = stock
    settings_deltas = {}
    if best_stock and best_stock in stock_settings:
        accum = stock_settings[best_stock]
        for path in sorted(accum["den"]):
            if accum["den"][path] > 0:
                value = accum["num"][path] / accum["den"][path]
                if abs(value) > 1e-6:
                    settings_deltas[path] = _round(value, 4)

    return {
        "target_deltas": target_deltas,
        "bias": bias,
        "film": {
            "stock": best_stock,
            "scores": positive_scores,
            "settings_deltas": settings_deltas,
        },
        "weights": {key: _round(value, 4) for key, value in weight_sums.items()},
    }


# ---------------------------------------------------------------------------
# Image statistics and adaptive grading


def _percentile(values, q):
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    low = int(pos)
    high = min(low + 1, len(values) - 1)
    frac = pos - low
    return values[low] * (1.0 - frac) + values[high] * frac


def _image_stats(width, height, pixels):
    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int):
        raise ValueError("render returned an invalid size")
    if width <= 0 or height <= 0:
        raise ValueError("render returned an empty image")
    try:
        data = bytes(pixels)
    except (TypeError, ValueError):
        raise ValueError("render returned invalid pixel bytes")
    total = width * height
    if len(data) != total * 3:
        raise ValueError("render returned a size mismatch")
    stride = max(1, total // 20000)
    lumas = []
    sum_luma = 0.0
    sum_luma_sq = 0.0
    sum_r = 0.0
    sum_g = 0.0
    sum_b = 0.0
    sum_sat = 0.0
    highlight_clip = 0
    shadow_clip = 0
    count = 0
    for index in range(0, total, stride):
        offset = index * 3
        r = data[offset] / 255.0
        g = data[offset + 1] / 255.0
        b = data[offset + 2] / 255.0
        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
        lumas.append(luma)
        sum_luma += luma
        sum_luma_sq += luma * luma
        sum_r += r
        sum_g += g
        sum_b += b
        high = max(r, g, b)
        low = min(r, g, b)
        sum_sat += (high - low) / high if high > 0 else 0.0
        if luma >= 0.98:
            highlight_clip += 1
        if luma <= 0.02:
            shadow_clip += 1
        count += 1
    lumas.sort()
    mean_luma = sum_luma / count
    variance = max(0.0, sum_luma_sq / count - mean_luma * mean_luma)
    mean_r = sum_r / count
    mean_g = sum_g / count
    mean_b = sum_b / count
    p10 = _percentile(lumas, 0.10)
    p50 = _percentile(lumas, 0.50)
    p90 = _percentile(lumas, 0.90)
    return {
        "width": width,
        "height": height,
        "samples": count,
        "mean_luma": _round(mean_luma, 6),
        "median_luma": _round(p50, 6),
        "p10": _round(p10, 6),
        "p90": _round(p90, 6),
        "span": _round(p90 - p10, 6),
        "std_luma": _round(math.sqrt(variance), 6),
        "mean_saturation": _round(sum_sat / count, 6),
        "highlight_clip": _round(highlight_clip / count, 6),
        "shadow_clip": _round(shadow_clip / count, 6),
        "warmth": _round((mean_r - mean_b) / (mean_r + mean_b + 1e-6), 6),
        "magenta": _round(((mean_r + mean_b) / 2.0 - mean_g) / ((mean_r + mean_b) / 2.0 + mean_g + 1e-6), 6),
        "mean_r": _round(mean_r, 6),
        "mean_g": _round(mean_g, 6),
        "mean_b": _round(mean_b, 6),
    }


def _adapt_delta(path, delta, stats):
    value = float(delta)
    median = stats["median_luma"]
    if path == "exposure":
        result = value + _clamp((0.45 - median) * 1.2, -0.25, 0.25)
        if stats["highlight_clip"] > 0.02:
            result -= min(0.15, (stats["highlight_clip"] - 0.02) * 1.5)
        if stats["shadow_clip"] > 0.05:
            result += min(0.10, (stats["shadow_clip"] - 0.05) * 1.0)
        return _clamp(result, -3.0, 3.0)
    if path == "contrast":
        return value + _clamp((0.32 - stats["span"]) * 40.0, -12.0, 12.0)
    if path == "highlights":
        return value - min(18.0, stats["highlight_clip"] * 180.0)
    if path == "shadows":
        return value + min(15.0, stats["shadow_clip"] * 120.0)
    if path == "whites":
        return value - min(12.0, stats["highlight_clip"] * 150.0)
    if path == "blacks":
        if stats["shadow_clip"] > 0.03:
            return value + min(10.0, stats["shadow_clip"] * 80.0)
        return value
    if path == "temperature":
        warmth = stats["warmth"]
        if value > 0:
            factor = _clamp(1.0 - max(0.0, warmth - 0.04) * 3.5, 0.35, 1.0)
        elif value < 0:
            factor = _clamp(1.0 - max(0.0, -warmth - 0.04) * 3.5, 0.35, 1.0)
        else:
            factor = 1.0
        return value * factor
    if path == "tint":
        magenta = stats["magenta"]
        if value > 0:
            factor = _clamp(1.0 - max(0.0, magenta - 0.03) * 3.5, 0.35, 1.0)
        elif value < 0:
            factor = _clamp(1.0 - max(0.0, -magenta - 0.03) * 3.5, 0.35, 1.0)
        else:
            factor = 1.0
        return value * factor
    if path in ("vibrance", "saturation"):
        saturation = stats["mean_saturation"]
        if value > 0:
            factor = _clamp(1.0 - (saturation - 0.45) * 1.2, 0.35, 1.25)
        else:
            factor = _clamp(1.0 - max(0.0, 0.25 - saturation) * 2.0, 0.4, 1.0)
        return value * factor
    if path == "vignette_amount":
        if value < 0 and median < 0.25:
            return value * 0.6
        if value > 0 and median > 0.70:
            return value * 0.7
        return value
    return value


def _set_nested(patch, path, value):
    parts = path.split(".")
    target = patch
    for part in parts[:-1]:
        child = target.get(part)
        if not isinstance(child, dict):
            child = {}
            target[part] = child
        target = child
    target[parts[-1]] = value


def _build_patch(profile, edit, schema, stats, include_film):
    patch = {}
    for path, delta in (profile.get("target_deltas") or {}).items():
        if not _is_number(delta):
            continue
        spec = _path_spec(path, schema)
        if spec is None:
            continue
        default, low, high = spec
        adapted = _adapt_delta(path, float(delta), stats)
        value = _clamp(default + adapted, low, high)
        value = _round(value, 4)
        current = _get_path_value(edit, path, default)
        if abs(value - current) < 1e-4:
            continue
        _set_nested(patch, path, value)
    if include_film:
        film_profile = profile.get("film") or {}
        stock = film_profile.get("stock")
        if isinstance(stock, str) and stock:
            stocks = schema.get("film_stocks") if isinstance(schema, dict) else None
            if not (isinstance(stocks, list) and stocks and stock not in stocks):
                defaults = _film_defaults(schema)
                fields = _film_fields(schema)
                current_film = edit.get("film")
                current_film = current_film if isinstance(current_film, dict) else {}
                film_patch = {}
                current_enabled = current_film.get("enabled") is True
                if not (current_enabled and current_film.get("stock") == stock):
                    film_patch["enabled"] = True
                    film_patch["stock"] = stock
                for key, delta in (film_profile.get("settings_deltas") or {}).items():
                    if key not in defaults or not _is_number(delta):
                        continue
                    spec = fields.get(key)
                    spec = spec if isinstance(spec, dict) else {}
                    default = defaults[key]
                    value = _clamp(default + float(delta), _num_or_none(spec.get("min")), _num_or_none(spec.get("max")))
                    value = _round(value, 4)
                    current_value = current_film.get(key, default)
                    if not _is_number(current_value):
                        current_value = default
                    if abs(value - float(current_value)) < 1e-4:
                        continue
                    film_patch[key] = value
                if film_patch:
                    patch["film"] = film_patch
    return patch


# ---------------------------------------------------------------------------
# Tools


def _tool_status(args, call):
    path, status = _memory_location(call)
    memory = _load_memory(path)
    result = {
        "enabled": bool(memory.get("enabled")),
        "path": path,
        "exists": os.path.exists(path),
        "counts": _counts(memory),
    }
    photo = status.get("photo") if isinstance(status, dict) else None
    if isinstance(photo, dict) and photo.get("id"):
        result["current_photo"] = photo["id"]
    return result


def _tool_opt_in(args, call):
    enabled = args.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be true or false")
    path, _status = _memory_location(call)
    memory = _load_memory(path)
    memory["enabled"] = enabled
    if not memory.get("created_at"):
        memory["created_at"] = _now()
    _save_memory(path, memory)
    return {"enabled": enabled, "path": path, "counts": _counts(memory)}


def _tool_get(args, call):
    tags = _norm_tags(args.get("tags"))
    path, _status = _memory_location(call)
    memory = _load_memory(path)
    schema = _call_schema(call)
    profile = _derive_profile(memory, schema, tags)
    return {
        "enabled": bool(memory.get("enabled")),
        "path": path,
        "counts": _counts(memory),
        "tags": tags,
        "profile": profile,
    }


def _tool_record_approval(args, call):
    photo_arg = _optional_photo_arg(args)
    tags = _norm_tags(args.get("tags"))
    name = args.get("name")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("name must be a non-empty string")
    patch_arg = args.get("patch")
    if patch_arg is not None and not isinstance(patch_arg, dict):
        raise ValueError("patch must be an object")
    path, _status = _memory_location(call)
    memory = _load_memory(path)
    _require_enabled(memory)
    state = None
    info = None
    if patch_arg is None:
        state, info, edit = _get_state(call, photo_arg)
        schema = _call_schema(call, info["id"])
        defaults = _learnable_defaults(schema)
        values = _extract_full_values(edit, defaults)
        full = True
        source_obj = edit
    else:
        if photo_arg:
            state, info, edit = _get_state(call, photo_arg)
            schema = _call_schema(call, info["id"])
        else:
            schema = _call_schema(call)
        defaults = _learnable_defaults(schema)
        values = _extract_sparse_values(patch_arg, defaults)
        full = False
        source_obj = patch_arg
    if not values and not _has_film_payload(source_obj):
        raise ValueError("no learnable grade controls in approved edit")
    deltas, full_flag = _deltas_from_values(values, defaults, full)
    photo_id = info.get("id") if isinstance(info, dict) else None
    photo_path = info.get("path") if isinstance(info, dict) else None
    entry = {
        "id": _new_id(),
        "at": _now(),
        "source": "approved_edit",
        "is_raw": schema["is_raw"],
        "photo": photo_id,
        "path": photo_path,
        "tags": tags,
        "name": name.strip() if name else "approved edit",
        "weight": 1.0,
        "full": full_flag,
        "deltas": deltas,
    }
    memory["approved"].append(entry)
    if isinstance(source_obj, dict) and isinstance(source_obj.get("film"), dict):
        _add_film_observation(
            memory, schema, "approved_edit", source_obj["film"], full_flag, tags, photo_id, 1.0, entry["at"]
        )
    _save_memory(path, memory)
    return {
        "recorded": "approved_edit",
        "id": entry["id"],
        "tags": tags,
        "deltas": deltas,
        "counts": _counts(memory),
    }


def _tool_record_correction(args, call):
    photo_arg = _optional_photo_arg(args)
    tags = _norm_tags(args.get("tags"))
    ai_patch = args.get("ai_patch")
    if not isinstance(ai_patch, dict):
        raise ValueError("ai_patch must be an object")
    corrected_arg = args.get("corrected_patch")
    if corrected_arg is not None and not isinstance(corrected_arg, dict):
        raise ValueError("corrected_patch must be an object")
    path, _status = _memory_location(call)
    memory = _load_memory(path)
    _require_enabled(memory)
    info = None
    if corrected_arg is None:
        state, info, edit = _get_state(call, photo_arg)
        schema = _call_schema(call, info["id"])
        defaults = _learnable_defaults(schema)
        corrected_values = _extract_full_values(edit, defaults)
        corrected_full = True
        source_obj = edit
    else:
        if photo_arg:
            state, info, edit = _get_state(call, photo_arg)
            schema = _call_schema(call, info["id"])
        else:
            schema = _call_schema(call)
        defaults = _learnable_defaults(schema)
        corrected_values = _extract_sparse_values(corrected_arg, defaults)
        corrected_full = False
        source_obj = corrected_arg
    ai_values = _extract_sparse_values(ai_patch, defaults)
    keys = set(ai_values.keys()) | (set(defaults.keys()) if corrected_full else set(corrected_values.keys()))
    correction = {}
    for key_path in sorted(keys):
        default = defaults.get(key_path, 0.0)
        ai_abs = ai_values.get(key_path, default)
        corrected_abs = corrected_values.get(key_path, default)
        diff = _round(corrected_abs - ai_abs, 6)
        if abs(diff) > 1e-9:
            correction[key_path] = diff
    if not corrected_values and not ai_values and not _has_film_payload(source_obj) and not _has_film_payload(ai_patch):
        raise ValueError("no learnable grade controls in correction")
    deltas, full_flag = _deltas_from_values(corrected_values, defaults, corrected_full)
    photo_id = info.get("id") if isinstance(info, dict) else None
    photo_path = info.get("path") if isinstance(info, dict) else None
    entry = {
        "id": _new_id(),
        "at": _now(),
        "source": "correction",
        "is_raw": schema["is_raw"],
        "photo": photo_id,
        "path": photo_path,
        "tags": tags,
        "weight": 0.75,
        "full": full_flag,
        "deltas": deltas,
        "correction": correction,
        "ai_patch": copy.deepcopy(ai_patch),
    }
    memory["corrections"].append(entry)
    if isinstance(source_obj, dict) and isinstance(source_obj.get("film"), dict):
        _add_film_observation(
            memory, schema, "correction", source_obj["film"], full_flag, tags, photo_id, 0.75, entry["at"]
        )
    _save_memory(path, memory)
    return {
        "recorded": "correction",
        "id": entry["id"],
        "tags": tags,
        "deltas": deltas,
        "correction": correction,
        "counts": _counts(memory),
    }


def _tool_record_film(args, call):
    tags = _norm_tags(args.get("tags"))
    photo_arg = _optional_photo_arg(args)
    stock_arg = args.get("stock")
    if stock_arg is not None and (not isinstance(stock_arg, str) or not stock_arg.strip()):
        raise ValueError("stock must be a non-empty string")
    enabled_arg = args.get("enabled", True)
    if not isinstance(enabled_arg, bool):
        raise ValueError("enabled must be true or false")
    settings_arg = args.get("settings")
    if settings_arg is not None and not isinstance(settings_arg, dict):
        raise ValueError("settings must be an object")
    weight = _positive_number(args.get("weight"), "weight", 1.0)
    path, _status = _memory_location(call)
    memory = _load_memory(path)
    _require_enabled(memory)
    info = None
    if stock_arg is None:
        state, info, edit = _get_state(call, photo_arg)
        schema = _call_schema(call, info["id"])
        film = edit.get("film")
        if not isinstance(film, dict) or film.get("enabled") is not True or not isinstance(film.get("stock"), str) or not film["stock"].strip():
            raise ValueError("current edit has no enabled film stock; give stock")
        stock = film["stock"].strip()
        enabled = enabled_arg
        if enabled:
            if settings_arg is None:
                deltas = _film_deltas(film, _film_defaults(schema), True)
                full = True
            else:
                deltas = _parse_film_settings(settings_arg, schema)
                full = False
        else:
            deltas = {}
            full = False
    else:
        stock = stock_arg.strip()
        if photo_arg:
            state, info, edit = _get_state(call, photo_arg)
            schema = _call_schema(call, info["id"])
        else:
            schema = _call_schema(call)
        stocks = schema.get("film_stocks") if isinstance(schema, dict) else None
        if isinstance(stocks, list) and stocks and stock not in stocks:
            raise ValueError("unknown film stock: " + stock)
        enabled = enabled_arg
        if enabled:
            if settings_arg is None:
                deltas = {}
                full = False
            else:
                deltas = _parse_film_settings(settings_arg, schema)
                full = False
        else:
            deltas = {}
            full = False
    entry = {
        "id": _new_id(),
        "at": _now(),
        "source": "film",
        "photo": info.get("id") if isinstance(info, dict) else None,
        "path": info.get("path") if isinstance(info, dict) else None,
        "tags": tags,
        "stock": stock,
        "enabled": enabled,
        "weight": weight,
        "full": full,
        "deltas": deltas,
    }
    memory["film"].append(entry)
    _save_memory(path, memory)
    return {
        "recorded": "film",
        "id": entry["id"],
        "stock": stock,
        "enabled": enabled,
        "tags": tags,
        "deltas": deltas,
        "counts": _counts(memory),
    }


def _tool_reference(args, call):
    action = args.get("action", "add")
    if action not in ("add", "remove", "list"):
        raise ValueError("action must be add, remove or list")
    tags = _norm_tags(args.get("tags"))
    path, _status = _memory_location(call)
    memory = _load_memory(path)
    if action == "list":
        refs = []
        for entry in memory.get("references", []):
            if tags and not (set(tags) & _entry_tags(entry)):
                continue
            refs.append(entry)
        return {"references": refs, "count": len(refs)}
    if action == "remove":
        ref_id = args.get("id")
        photo_arg = _optional_photo_arg(args)
        if ref_id is not None and (not isinstance(ref_id, str) or not ref_id.strip()):
            raise ValueError("id must be a non-empty string")
        if not ref_id and not photo_arg:
            raise ValueError("id or photo is required")
        if ref_id:
            ref_id = ref_id.strip()
        target_id = photo_arg
        if photo_arg:
            try:
                _state, info, _edit = _get_state(call, photo_arg)
                target_id = info.get("id")
            except ValueError:
                target_id = photo_arg
        removed = []
        kept = []
        for entry in memory.get("references", []):
            matches = False
            if ref_id and entry.get("id") == ref_id:
                matches = True
            elif not ref_id and photo_arg and (
                entry.get("photo") == target_id or entry.get("photo") == photo_arg or entry.get("path") == photo_arg
            ):
                matches = True
            if matches:
                removed.append(entry)
            else:
                kept.append(entry)
        if not removed:
            raise ValueError("reference not found")
        memory["references"] = kept
        _save_memory(path, memory)
        return {"removed": len(removed), "removed_ids": [e.get("id") for e in removed], "counts": _counts(memory)}
    if action == "add":
        _require_enabled(memory)
        photo_arg = _optional_photo_arg(args)
        patch_arg = args.get("patch")
        if patch_arg is not None and not isinstance(patch_arg, dict):
            raise ValueError("patch must be an object")
        note = args.get("note")
        if note is not None and not isinstance(note, str):
            raise ValueError("note must be a string")
        weight = _positive_number(args.get("weight"), "weight", 1.0)
        if not photo_arg and patch_arg is None:
            raise ValueError("photo or patch is required")
        info = None
        if photo_arg:
            state, info, edit = _get_state(call, photo_arg)
            schema = _call_schema(call, info["id"])
        else:
            schema = _call_schema(call)
        defaults = _learnable_defaults(schema)
        if patch_arg is None:
            values = _extract_full_values(edit, defaults)
            full = True
            source_obj = edit
        else:
            values = _extract_sparse_values(patch_arg, defaults)
            full = False
            source_obj = patch_arg
        if not values and not _has_film_payload(source_obj):
            raise ValueError("no learnable grade controls in reference")
        deltas, full_flag = _deltas_from_values(values, defaults, full)
        entry = {
            "id": _new_id(),
            "at": _now(),
            "source": "reference",
            "is_raw": schema["is_raw"],
            "photo": info.get("id") if isinstance(info, dict) else None,
            "path": info.get("path") if isinstance(info, dict) else None,
            "tags": tags,
            "note": note,
            "weight": weight,
            "full": full_flag,
            "deltas": deltas,
        }
        memory["references"].append(entry)
        if isinstance(source_obj, dict) and isinstance(source_obj.get("film"), dict):
            _add_film_observation(
                memory, schema, "reference", source_obj["film"], full_flag, tags, entry["photo"], weight, entry["at"]
            )
        _save_memory(path, memory)
        return {"recorded": "reference", "reference": entry, "counts": _counts(memory)}
    raise ValueError("action must be add, remove or list")


def _tool_forget(args, call):
    what = args.get("what", "all")
    if what not in ("all", "approved", "corrections", "film", "references"):
        raise ValueError("what must be all, approved, corrections, film or references")
    tag_arg = args.get("tag")
    tag = None
    if tag_arg is not None:
        if not isinstance(tag_arg, str) or not tag_arg.strip():
            raise ValueError("tag must be a non-empty string")
        tag = tag_arg.strip().lower()
    path, _status = _memory_location(call)
    if not os.path.exists(path):
        return {"removed": 0, "what": what, "tag": tag, "counts": _counts(_empty_memory()), "enabled": False}
    memory = _load_memory(path)
    sections = list(SECTIONS) if what == "all" else [what]
    removed = 0
    for section in sections:
        entries = memory.get(section, [])
        if tag is None:
            removed += len(entries)
            memory[section] = []
        else:
            kept = []
            for entry in entries:
                if tag in _entry_tags(entry):
                    removed += 1
                else:
                    kept.append(entry)
            memory[section] = kept
    _save_memory(path, memory)
    return {
        "removed": removed,
        "what": what,
        "tag": tag,
        "counts": _counts(memory),
        "enabled": bool(memory.get("enabled")),
    }


def _tool_grade(args, call, render):
    if not callable(render):
        raise ValueError("render function is required for grading")
    path, status = _memory_location(call)
    memory = _load_memory(path)
    _require_enabled(memory)
    tags = _norm_tags(args.get("tags"))
    apply_flag = args.get("apply", False)
    if not isinstance(apply_flag, bool):
        raise ValueError("apply must be true or false")
    include_film = args.get("include_film", True)
    if not isinstance(include_film, bool):
        raise ValueError("include_film must be true or false")
    max_size = args.get("max_size", 128)
    if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 64 or max_size > 1024:
        raise ValueError("max_size must be an integer from 64 to 1024")
    limit = args.get("limit")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer")
    name = args.get("name", "Taste grade")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    name = name.strip()
    photos_arg = _norm_photos(args.get("photos"))
    base_schema = _call_schema(call)
    profiles = {raw: _derive_profile(memory, dict(base_schema, is_raw=raw), tags) for raw in (False, True)}
    has_grade = any(p.get("target_deltas") for p in profiles.values())
    has_film = include_film and any((p.get("film") or {}).get("stock") for p in profiles.values())
    if not has_grade and not has_film:
        raise ValueError("no usable taste preferences for this request")
    original_info = status.get("photo") if isinstance(status, dict) else None
    original_id = original_info.get("id") if isinstance(original_info, dict) else None
    current_id = original_id
    if photos_arg is None:
        photos_result = call("photos", {})
        if not isinstance(photos_result, dict) or not isinstance(photos_result.get("photos"), list):
            raise ValueError("Ghest photos returned an invalid result")
        targets = []
        for item in photos_result["photos"]:
            if isinstance(item, dict) and item.get("id") and not item.get("missing"):
                targets.append(item["id"])
    else:
        targets = list(photos_arg)
    if limit is not None:
        targets = targets[:limit]
    results = []
    seen = set()
    selected_away = False
    schema_cache = {}
    body_exc = None
    restore_error = None
    try:
        for target in targets:
            entry = {"photo": target}
            try:
                state = call("get", {"photo": target})
                info = state.get("photo") if isinstance(state, dict) else None
                edit = state.get("edit") if isinstance(state, dict) else None
                if not isinstance(info, dict) or not info.get("id") or not isinstance(edit, dict):
                    raise ValueError("photo not found: " + str(target))
                photo_id = info["id"]
                entry["photo"] = photo_id
                if info.get("name"):
                    entry["name"] = info.get("name")
                if photo_id in seen:
                    entry["status"] = "skipped"
                    entry["error"] = "duplicate photo"
                    results.append(entry)
                    continue
                seen.add(photo_id)
                if info.get("missing"):
                    entry["status"] = "skipped"
                    entry["error"] = "photo file is missing"
                    results.append(entry)
                    continue
                revision = _state_revision(state, info)
                if not revision:
                    entry["status"] = "error"
                    entry["error"] = "get did not return a revision"
                    results.append(entry)
                    continue
                entry["revision"] = revision
                is_raw = bool(info.get("is_raw"))
                if current_id != photo_id:
                    call("select", {"photo": photo_id})
                    selected_away = True
                    current_id = photo_id
                width, height, pixels = render(photo=photo_id, max_size=max_size, revision=revision)
                stats = _image_stats(width, height, pixels)
                entry["stats"] = stats
                schema = schema_cache.get(is_raw)
                if schema is None or is_raw:
                    schema = _call_schema(call, photo_id)
                    schema_cache[is_raw] = schema
                patch = _build_patch(profiles[is_raw], edit, schema, stats, include_film)
                if not patch:
                    entry["status"] = "unchanged"
                    entry["patch"] = {}
                    results.append(entry)
                    continue
                entry["patch"] = patch
                if not apply_flag:
                    entry["status"] = "proposed"
                    results.append(entry)
                    continue
                try:
                    set_result = call(
                        "set",
                        {"photo": photo_id, "name": name, "revision": revision, "patch": patch},
                    )
                except ValueError as exc:
                    message = str(exc)
                    lowered = message.lower()
                    if "revision" in lowered or "stale" in lowered or "changed" in lowered or "conflict" in lowered:
                        entry["status"] = "conflict"
                    else:
                        entry["status"] = "error"
                    entry["error"] = message
                    results.append(entry)
                    continue
                if not isinstance(set_result, dict):
                    entry["status"] = "error"
                    entry["error"] = "set returned an invalid result"
                    results.append(entry)
                    continue
                result_photo = set_result.get("photo") if isinstance(set_result.get("photo"), dict) else {}
                if result_photo.get("id") and result_photo.get("id") != photo_id:
                    entry["status"] = "error"
                    entry["error"] = "set changed a different photo"
                    results.append(entry)
                    continue
                if set_result.get("changed") is False:
                    entry["status"] = "unchanged"
                    entry["patch"] = {}
                else:
                    entry["status"] = "applied"
                    if isinstance(set_result.get("revision"), str):
                        entry["new_revision"] = set_result["revision"]
                results.append(entry)
            except ValueError as exc:
                message = str(exc)
                lowered = message.lower()
                if "revision" in lowered or "stale" in lowered:
                    entry["status"] = "conflict"
                else:
                    entry["status"] = "error"
                entry["error"] = message
                results.append(entry)
            except Exception as exc:
                entry["status"] = "error"
                entry["error"] = str(exc)
                results.append(entry)
    except BaseException as exc:
        body_exc = exc
    finally:
        if selected_away and original_id and current_id != original_id:
            try:
                call("select", {"photo": original_id})
                current_id = original_id
            except Exception as exc:
                restore_error = str(exc)
    if body_exc is not None:
        raise body_exc
    if restore_error is not None:
        raise ValueError("could not restore selection: " + restore_error)
    selection_restored = (not selected_away) or (original_id is not None and current_id == original_id)
    summary = {"applied": 0, "proposed": 0, "unchanged": 0, "conflict": 0, "error": 0, "skipped": 0}
    for item in results:
        status_name = item.get("status")
        if status_name in summary:
            summary[status_name] += 1
    return {
        "apply": apply_flag,
        "dry_run": not apply_flag,
        "name": name,
        "tags": tags,
        "original_photo": original_id,
        "selection_restored": selection_restored,
        "summary": summary,
        "results": results,
    }


# ---------------------------------------------------------------------------
# MCP handler entry point


def handle(name, args, call, render):
    if not isinstance(name, str) or not name:
        raise ValueError("tool name is required")
    if not callable(call):
        raise ValueError("call function is required")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    if name == "ghest_taste_status":
        return _tool_status(args, call)
    if name == "ghest_taste_opt_in":
        return _tool_opt_in(args, call)
    if name == "ghest_taste_get":
        return _tool_get(args, call)
    if name == "ghest_taste_record_approval":
        return _tool_record_approval(args, call)
    if name == "ghest_taste_record_correction":
        return _tool_record_correction(args, call)
    if name == "ghest_taste_record_film":
        return _tool_record_film(args, call)
    if name == "ghest_taste_reference":
        return _tool_reference(args, call)
    if name == "ghest_taste_forget":
        return _tool_forget(args, call)
    if name == "ghest_taste_grade":
        return _tool_grade(args, call, render)
    raise ValueError("unknown tool: " + str(name))
