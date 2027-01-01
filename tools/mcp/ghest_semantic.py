"""Semantic mask tools for Ghest (native "mask" control method).

TOOLS holds the MCP tool definitions. handle(name, args, call) maps a tool call
to the native method and returns the unwrapped app result dict. call(method,
params) is supplied by the MCP server: it returns the unwrapped app result or
raises ValueError with the app error text.
"""

_PHOTO_SCHEMA = {
    "type": "string",
    "description": "Optional photo path or 16-hex id. Default: the current photo.",
}
_TARGET_SCHEMA = {
    "type": "string",
    "description": "Current photo. Use skin, vegetation, subject, people, sky or background. Other text requires local CLIPSeg.",
}
_EXCLUDE_SCHEMA = {
    "type": "array",
    "items": {"type": "string"},
    "maxItems": 5,
    "description": "Exclude these text prompts with local CLIPSeg.",
}
_KIND_SCHEMA = {
    "type": "string",
    "enum": ["subject", "sky", "people", "background", "object", "linear", "radial", "luminance"],
    "description": "AI kinds: subject, sky, people, background, object (needs point or box). Shapes: linear (from, to), "
                   "radial (center, radius), luminance (range). Default: object with point or box, else subject.",
}
_POINT_SCHEMA = {
    "type": "array",
    "items": {"type": "number", "minimum": 0, "maximum": 1},
    "minItems": 2,
    "maxItems": 2,
    "description": "[x, y] on the object (kind object).",
}
_BOX_SCHEMA = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 4,
    "maxItems": 4,
    "description": "[x, y, w, h] around the object (kind object).",
}
_PAIR = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
_FROM_SCHEMA = dict(_PAIR, description="linear: [x, y] of the full effect.")
_TO_SCHEMA = dict(_PAIR, description="linear: [x, y] where the effect ends.")
_CENTER_SCHEMA = dict(_PAIR, description="radial: [x, y] of the center.")
_RADIUS_SCHEMA = dict(_PAIR, description="radial: [rx, ry] as fractions of the frame width and height. Default 0.25.")
_ANGLE_SCHEMA = {"type": "number", "minimum": -360, "maximum": 360}
_RANGE_SCHEMA = dict(_PAIR, description="luminance: [low, high] in 0..100.")
_NAME_SCHEMA = {
    "type": "string",
    "description": "Mask name. Default: the mask kind label.",
}
_ADJUST_SCHEMA = {
    "type": "object",
    "description": "Local adjustments of the mask group, 0 is neutral: exposure (-5..5); temperature, tint, contrast, "
                   "highlights, shadows, whites, blacks, texture, clarity, dehaze, hue, saturation, sharpness, grain "
                   "(-100..100); noise, color_sat (0..100); color_hue (0..360).",
}
_REVISION_SCHEMA = {
    "type": "string",
    "description": "Expected edit revision. Rejected if the edit changed.",
}
_OPTS_SCHEMA = {
    "type": "object",
    "description": "op, invert, feather (0..100), expand (-64..64), group (add the component to this mask), amount, "
                   "group_amount, new (add even when an equal mask exists), allow_empty.",
    "properties": {
        "op": {"type": "string", "enum": ["add", "subtract", "intersect"]},
        "invert": {"type": "boolean"},
        "feather": {"type": "number", "minimum": 0, "maximum": 100},
        "expand": {"type": "number", "minimum": -64, "maximum": 64},
        "group": {"type": "integer", "minimum": 0},
        "amount": {"type": "number", "minimum": 0, "maximum": 100},
        "group_amount": {"type": "number", "minimum": 0, "maximum": 100},
        "new": {"type": "boolean"},
        "allow_empty": {"type": "boolean"},
    },
}

TOOLS = [
    {
        "name": "ghest_mask",
        "description": "Add a mask with local adjustments: an AI kind, a gradient or a luminance range, or a text "
                       "target (CLIPSeg). The result gives coverage (percent of the photo) and box for AI kinds. "
                       "An AI mask that selects nothing is an error. An equal mask is returned, not added again.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "photo": _PHOTO_SCHEMA,
                "target": _TARGET_SCHEMA,
                "exclude": _EXCLUDE_SCHEMA,
                "kind": _KIND_SCHEMA,
                "point": _POINT_SCHEMA,
                "box": _BOX_SCHEMA,
                "from": _FROM_SCHEMA,
                "to": _TO_SCHEMA,
                "center": _CENTER_SCHEMA,
                "radius": _RADIUS_SCHEMA,
                "angle": _ANGLE_SCHEMA,
                "range": _RANGE_SCHEMA,
                "name": _NAME_SCHEMA,
                "adjust": _ADJUST_SCHEMA,
                "revision": _REVISION_SCHEMA,
                "opts": _OPTS_SCHEMA,
                "return_edit": {"type": "boolean"},
            },
        },
    },
]

MASK_TOOL_NAMES = {"ghest_mask"}
_PARAM_KEYS = (
    "photo",
    "target",
    "exclude",
    "kind",
    "point",
    "box",
    "from",
    "to",
    "center",
    "radius",
    "angle",
    "range",
    "name",
    "adjust",
    "revision",
    "opts",
)


def _mask_params(args):
    args = args or {}
    params = {}
    for key in _PARAM_KEYS:
        if key in args and args[key] is not None:
            params[key] = args[key]
    if "point" in params and "box" in params:
        raise ValueError("give point or box, not both")
    return params


def handle(name, args, call):
    """Run a semantic mask tool. Returns the unwrapped app result dict.

    The app runs the model on a worker thread and answers when the mask is
    there, and call() waits for a photo that still loads.
    """
    if name not in MASK_TOOL_NAMES:
        raise ValueError("unknown tool: " + str(name))
    return call("mask", _mask_params(args))
