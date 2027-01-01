#!/usr/bin/env python3
"""Ghest stdio MCP server. The app owns all live edits and history."""

import base64
import difflib
import json
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True  # Do not add cache files to a signed bundle.
import ghest_analysis
import ghest_semantic
import ghest_taste
import ghest_workflow as workflow
from ghest_workflow import BOOL, OBJECT, PATCHES, RENDER, RETURN_EDIT, TARGET, TEXT, tool
from ghest_text import text_mask

CLI_TIMEOUT = 60  # seconds that ghest-cli waits for the answer of the app
SERVER_NAME = "ghest"
SERVER_VERSION = "2.1.0"
INSTRUCTIONS = """Ghest is a photo editor. These tools read and change the edit of photos in the running app; the user sees each change at once and can undo it.

Work order: ghest_status, then ghest_select_photo. Look with ghest_preview (a JPEG, long edge 1024; use region for detail) and measure with ghest_analyze before you change values. ghest_schema gives the controls of a photo with their ranges.
Try before you write: ghest_begin_session, ghest_try_edit and ghest_compare render candidates and change nothing; ghest_commit_session writes one history step. ghest_set_edit writes at once.
A write returns only the values it changed ("changes"), the new revision and the history position. Give return_edit: true for the full edit.
The analysis tools (ghest_analyze, ghest_histogram, ghest_sample and the scopes) take the render arguments of ghest_preview: max_size, region, before, patch, photo, revision.
Images are JPEG (quality 85) by default; format: "png" gives exact pixels. A session stops with a revision conflict when the photo changed outside it: rebase: true continues on the current edit.
Local changes: ghest_mask (subject, sky, people, background, a point or box object, a linear or radial gradient, a luminance range) and ghest_region_mask (depth, skin, vegetation). Each result gives coverage and box: check them, then look at the overlay with ghest_preview mask=<group>. All coordinates are fractions of the final cropped frame, as in a preview.
A missing model is an error that names its id: ghest_models lists the models and downloads one."""

LIST = {"offset": {"type": "integer", "minimum": 0}, "limit": {"type": "integer", "minimum": 1, "maximum": 500,
                                                                "description": "Default 50."},
        "filter": dict(TEXT, description="Text in the file name or path."),
        "edited": BOOL, "min_rating": {"type": "integer", "minimum": 0, "maximum": 5},
        "flag": {"type": "string", "enum": ["none", "pick", "reject"]},
        "label": {"type": "string", "enum": ["none", "red", "yellow", "green", "blue", "purple"]},
        "detail": {"type": "boolean", "description": "Add rating, flag, label, size, capture time, camera and exposure data."}}
TOOLS = [
    tool("status", "Show the running app, the current photo with its metadata, the module and the open sessions.", {}),
    tool("photos", "List catalog photos (id, path, raw status, edit state) in pages. total is the number that match.", LIST),
    tool("schema", "Describe editable controls, defaults, ranges and mask coordinates for a photo.", {"photo": TEXT, "node": workflow.NODE}),
    tool("luts", "List available LUTs.", {}),
    tool("models", "List the local AI models (installed, size, use). download starts the download of one model id; call again for progress.",
         {"download": TEXT}),
    tool("preview", "Read-only image of the current photo. Use a region for detail, mask index for overlay, clipping for warnings, before for defaults or patch for a trial.",
         RENDER),
    tool("export", "Write the current edit of the current photo to a JPEG or PNG file (sRGB, no metadata). Without max_size: full resolution.",
         {"path": TEXT, "max_size": {"type": "integer", "minimum": 64, "maximum": 16384},
          "format": {"type": "string", "enum": ["jpg", "png"]},
          "quality": {"type": "integer", "minimum": 1, "maximum": 100},
          "overwrite": {"type": "boolean", "description": "Replace an existing file."}}, "path"),
    tool("get_edit", "Read edit, revision and history. modified_only returns changes from photo defaults.",
         {"photo": TEXT, "modified_only": BOOL, "node": workflow.NODE}),
    tool("set_edit", "Apply patch or atomic patches to one photo. Optional history name, revision guard and inline preview.",
         {**TARGET, **PATCHES, "node": workflow.NODE, "name": TEXT, "preview": BOOL, "return_edit": RETURN_EDIT}),
    tool("reset_edit", "Reset a photo to defaults.", {**TARGET, "return_edit": RETURN_EDIT}),
    tool("undo", "Undo one step on the current photo.", {"revision": workflow.REVISION, "return_edit": RETURN_EDIT}),
    tool("redo", "Redo one step on the current photo.", {"revision": workflow.REVISION, "return_edit": RETURN_EDIT}),
    tool("history", "List history steps.", {"photo": TEXT}),
    tool("select_photo", "Select a photo by path or 16-hex id in Develop.", {"photo": TEXT}, "photo"),
    tool("open_path", "Add a file or folder to the catalog.", {"path": TEXT}, "path"),
    tool("rate", "Set rating (0..5), flag and color label of the current photo, of photo, or of photos.",
         {"photo": TEXT, "photos": {"type": "array", "items": TEXT, "minItems": 1, "maxItems": 2000},
          "rating": {"type": "integer", "minimum": 0, "maximum": 5},
          "flag": {"type": "string", "enum": ["none", "pick", "reject"]},
          "label": {"type": "string", "enum": ["none", "red", "yellow", "green", "blue", "purple"]}}),
    tool("raw", "Call a native control method.", {"method": TEXT, "params": OBJECT}, "method"),
]
MODULES = (workflow, ghest_analysis, ghest_semantic, ghest_taste)
HANDLERS = {t["name"]: module for module in MODULES for t in module.TOOLS}
TOOLS.extend(t for module in MODULES for t in module.TOOLS)
SCHEMAS = {t["name"]: t["inputSchema"] for t in TOOLS}
METHODS = {"get_edit": "get", "set_edit": "set", "reset_edit": "reset", "select_photo": "select", "open_path": "open"}

# Tools that only read. The others change the edit, the catalog or a file.
READ_ONLY = {"status", "photos", "schema", "luts", "preview", "get_edit", "history", "compare", "try_edit",
             "validate_edit", "list_masks", "analyze", "histogram", "palette", "waveform", "vectorscope", "sample",
             "analyze_reference", "compare_reference", "taste_status", "taste_get"}
# Tools that can remove work of the user (a reset, a deleted mask, a replaced file, forgotten memory).
DESTRUCTIVE = {"reset_edit", "edit_mask", "export", "taste_forget", "raw"}
for _tool in TOOLS:
    _key = _tool["name"][len("ghest_"):]
    _hints = {"readOnlyHint": True} if _key in READ_ONLY else {"destructiveHint": _key in DESTRUCTIVE}
    if _key not in ("models", "raw"):  # a model download reads from the network
        _hints["openWorldHint"] = False
    _tool["annotations"] = _hints

# Native methods that change an edit, and the tools whose result is short:
# the changed values and the history position, not the full edit.
WRITES = {"set", "reset", "undo", "redo", "mask", "region_mask", "validate"}
SHORT = {"set_edit", "reset_edit", "undo", "redo", "mask", "region_mask", "edit_mask", "commit_session",
         "validate_edit"}
DETAIL = None  # edit detail of the write results of the tool call in hand

# Names that an agent tries for a control, with the control that Ghest has.
ALIASES = {"brightness": "exposure", "exposure_ev": "exposure", "ev": "exposure", "temp": "temperature",
           "white_balance": "temperature", "wb": "temperature", "kelvin": "temperature", "warmth": "temperature",
           "sharpness": "sharpen_amount", "sharpening": "sharpen_amount", "sharpen": "sharpen_amount",
           "noise_reduction": "nr_luminance", "denoise": "nr_luminance", "noise": "nr_luminance",
           "grain": "grain_amount", "vignette": "vignette_amount", "vibrancy": "vibrance", "structure": "clarity",
           "haze": "dehaze", "black": "blacks", "white": "whites", "shadow": "shadows", "highlight": "highlights",
           "hue": "hsl", "luminance": "hsl", "curve": "curves", "tone_curve": "curves", "color_grading": "grading",
           "split_toning": "grading", "rotation": "crop", "rotate": "crop", "straighten": "crop", "angle": "crop"}


def find_cli():
    return (os.environ.get("GHEST_CLI") or shutil.which("ghest-cli")
            or "/Applications/Ghest.app/Contents/MacOS/ghest-cli")


def call_ghest(method, params=None):
    payload = json.dumps(params or {}, allow_nan=False, separators=(",", ":"))
    if len(payload) > 15 * 1024 * 1024:
        raise ValueError("request exceeds the control server limit")
    via_stdin = len(payload) > 65536
    try:
        proc = subprocess.run([find_cli(), "raw", method, "-" if via_stdin else payload],
                              input=payload if via_stdin else None, capture_output=True,
                              text=True, timeout=CLI_TIMEOUT + 10)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Ghest timed out. Check the current edit before retrying.") from exc
    if not proc.stdout:
        text = proc.stderr.strip() or "Ghest is not running"
        if "no answer from Ghest" in text:
            text = (f"Ghest did not answer in {CLI_TIMEOUT} seconds: the app is busy. The request can still "
                    "complete, so check the current edit before you try again.")
        raise ValueError(text.removeprefix("ghest-cli: "))
    result = json.loads(proc.stdout)
    if not result.get("ok"):
        raise ValueError(result.get("error", "Ghest request failed"))
    return result["result"]


def call(method, params):
    if DETAIL and method in WRITES and "edit" not in params:
        params = {**params, "edit": DETAIL}
    deadline = time.monotonic() + 20
    while True:
        try:
            result = call_ghest(method, params)
            if method != "select" or not result.get("pending"):
                return result
            if time.monotonic() >= deadline:
                raise ValueError("photo selection is pending")
        except ValueError as exc:
            # The app waits for the photo by itself; this covers a longer load.
            if "still loading" not in str(exc) or time.monotonic() >= deadline:
                raise hint(exc, params) from None
        time.sleep(0.1)


def near_keys(name, label, photo):
    """Control names of the photo for an unknown one: (the names near it, all names of a small object).

    label names the object that has the key (film, crop, lut, hsl, a mask); it is empty for a control."""
    try:
        fields = call_ghest("schema", {"photo": photo} if photo else {})["fields"]
    except (ValueError, KeyError, OSError):
        return [], []
    keys, name = list(fields), name.lower()
    node = fields.get(label.split(".")[0].split("[")[0])
    if isinstance(node, dict):
        inner = node.get("fields") or node.get("properties") or [k for k, v in node.items() if isinstance(v, dict)]
        keys = list(inner) or keys
    near = []
    if not label:
        alias = ALIASES.get(name) or ALIASES.get(next(iter(difflib.get_close_matches(name, ALIASES, 1, 0.8)), ""))
        near = [alias] if alias in keys else []
    near += [k for k in difflib.get_close_matches(name, keys, n=3, cutoff=0.7) if k not in near]
    near += [k for k in keys if len(name) > 2 and name in k and k not in near]
    return near[:4], keys if label and len(keys) <= 16 else []


def hint(exc, params):
    """An unknown control name gets the names that are near it."""
    text = str(exc)
    label, marker, rest = text.partition("unknown key")
    if not marker:
        return exc
    name = rest.strip(' :"\'').split('"')[0]
    label = label.rpartition("]: ")[2] if label.startswith("patches[") else label
    label = label.strip(" :")
    photo = params.get("photo") if isinstance(params, dict) else None
    near, every = near_keys(name, label, photo if isinstance(photo, str) else None)
    if near:
        return ValueError(f"{text}. Did you mean: {', '.join(near)}? ghest_schema lists the controls.")
    if every:
        return ValueError(f"{text}. Keys of {label.split('.')[0]}: {', '.join(every)}.")
    return ValueError(text + ". ghest_schema lists the controls.")


def pixels(result):
    w, h = result["width"], result["height"]
    rgb = base64.b64decode(result.pop("data"), validate=True)
    if result["format"] != "rgb8" or len(rgb) != w * h * 3:
        raise ValueError("unexpected render format")
    return w, h, rgb


def render(**args):
    return pixels(call("render", args))


def image(**args):
    """A render to look at: a JPEG from the app, or a PNG of its pixels (format png)."""
    args = dict(args)
    form = args.pop("format", "jpeg")
    quality = args.pop("quality", 85)
    args.setdefault("max_size", 1024)
    if form == "png":
        result = call("render", args)
        data = workflow.png(*pixels(result))
    else:
        result = call("render", {**args, "format": "jpeg", "quality": quality})
        if result.get("format") != "jpeg":
            raise ValueError("unexpected render format")
        data = base64.b64decode(result["data"], validate=True)
    return {"mime": "image/" + form, "data": data, "width": result["width"], "height": result["height"],
            "photo": result.get("photo"), "revision": result.get("revision")}


def reference(path, max_size, stored=False):
    return pixels(call("reference", {"path": os.path.abspath(os.path.expanduser(path)),
                                     "max_size": max_size, "stored": stored}))


sessions = workflow.Workflow(call, image)


def check_fields(args, schema):
    if not isinstance(args, dict):
        raise ValueError("expected an object")
    for key in schema.get("required", []):
        if key not in args:
            raise ValueError(f"{key} is required")
    for key, value in args.items():
        spec = schema["properties"].get(key)
        if spec is None:
            raise ValueError(f"unknown argument: {key}")
        check_value(key, value, spec)


def check_value(key, value, spec):
    kind = spec.get("type")
    if kind == "boolean" and type(value) is not bool:
        raise ValueError(f"{key} must be a boolean")
    if kind == "string" and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{key} must be a nonempty string")
    if kind in ("integer", "number"):
        if type(value) not in ((int,) if kind == "integer" else (int, float)):
            raise ValueError(f"{key} must be a {kind}")
        if not spec.get("minimum", value) <= value <= spec.get("maximum", value):
            raise ValueError(f"{key} is out of range")
    if kind == "object":
        if not isinstance(value, dict):
            raise ValueError(f"{key} must be an object")
        if "properties" in spec:
            check_fields(value, spec)
    if kind == "array":
        if not isinstance(value, list) or not spec.get("minItems", 0) <= len(value) <= spec.get("maxItems", len(value)):
            raise ValueError(f"{key} must be an array of the specified length")
        for item in value:
            check_value(key, item, spec.get("items", {}))
    if "enum" in spec and value not in spec["enum"]:
        raise ValueError(f"invalid {key}")


def dispatch(name, args):
    global DETAIL
    schema = SCHEMAS.get(name)
    if schema is None or not isinstance(args, dict):
        raise ValueError("unknown tool or invalid arguments")
    key = name[len("ghest_"):]
    if key == "preview" and "path" in args:
        raise ValueError("unknown argument: path (ghest_export writes a file)")
    check_fields(args, schema)
    args = dict(args)
    short = key in SHORT and not args.pop("return_edit", False)
    DETAIL = "changes" if short else None
    try:
        result = run(name, key, args)
    finally:
        DETAIL = None
    if short and isinstance(result, dict):
        if "history" in result:
            result["history"] = workflow.short_history(result["history"])
        workflow.short_masks(result)
    return result


def run(name, key, args):
    module = HANDLERS.get(name)
    if module is workflow:
        return sessions.handle(name, args)
    if module is ghest_analysis:
        if name == "ghest_match_palette":
            return module.match_edit(args, call, render, reference)
        return module.handle(name, args, render, reference)
    if module is ghest_semantic:
        if "target" in args or "exclude" in args:
            return text_mask(args, call, reference)
        return module.handle(name, args, call)
    if module is ghest_taste:
        return module.handle(name, args, call, render)
    if key == "raw":
        return call(args["method"], args.get("params", {}))
    if key == "status":
        return {**call("status", {}), "sessions": sessions.summary()}
    if key == "photos":
        return call("photos", {"limit": 50, **args})
    if key == "export":
        params = {k: v for k, v in args.items() if k != "max_size"}
        return call("preview", {**params, **({"max_size": args["max_size"]} if "max_size" in args else {"full": True})})
    if key == "preview":
        picture = image(**args)
        return {"width": picture["width"], "height": picture["height"], "photo": picture["photo"],
                "revision": picture["revision"], "format": picture["mime"].split("/")[1], "_images": [picture]}
    params = dict(args)
    preview = params.pop("preview", False)
    result = call(METHODS.get(key, key), params)
    return workflow.after_edit(result, preview, image)


def image_content(data, mime):
    return {"type": "image", "data": base64.b64encode(data).decode("ascii"), "mimeType": mime}


def tool_call(name, args):
    try:
        result = dispatch(name, args)
        images = result.pop("_images", []) if isinstance(result, dict) else []
        content = [{"type": "text", "text": json.dumps(result, allow_nan=False, separators=(",", ":"))}]
        for picture in images:
            if isinstance(picture, dict):
                content.append(image_content(picture["data"], picture["mime"]))
            else:  # packed RGB pixels: a scope drawing
                content.append(image_content(workflow.png(*picture), "image/png"))
        return {"content": content, "isError": False}
    except Exception as exc:
        # A bad request or an optional model backend must not end other sessions.
        return {"content": [{"type": "text", "text": str(exc)}], "isError": True}


def main():
    for raw in sys.stdin:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict) or msg.get("id") is None:
            continue
        method = msg.get("method")
        params = msg.get("params", {})
        response = {"jsonrpc": "2.0", "id": msg["id"]}
        if not isinstance(params, dict):
            response["error"] = {"code": -32602, "message": "expected an object for params"}
        elif method == "initialize":
            response["result"] = {"protocolVersion": params.get("protocolVersion") or "2024-11-05",
                                  "capabilities": {"tools": {}},
                                  "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                                  "instructions": INSTRUCTIONS}
        elif method == "ping":
            response["result"] = {}
        elif method == "tools/list":
            response["result"] = {"tools": TOOLS}
        elif method == "tools/call":
            response["result"] = tool_call(params.get("name", ""), params.get("arguments", {}))
        else:
            response["error"] = {"code": -32601, "message": "method not found: " + str(method)}
        print(json.dumps(response, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
