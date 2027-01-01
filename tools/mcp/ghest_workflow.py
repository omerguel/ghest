"""Non-destructive grade trials. Only a commit calls the native set method."""

import secrets
import struct
import zlib

SESSION_LIMIT = 16


def tool(name, doc, fields, *required):
    schema = {"type": "object", "properties": fields, "additionalProperties": False}
    if required:
        schema["required"] = list(required)
    return {"name": "ghest_" + name, "description": doc, "inputSchema": schema}


TEXT = {"type": "string", "minLength": 1}
BOOL = {"type": "boolean"}
OBJECT = {"type": "object"}
REVISION = dict(TEXT, description="Only proceed if the photo still has this revision from get_edit.")
SIZE = {"type": "integer", "minimum": 64, "maximum": 4096, "description": "Long edge in pixels. Default 1024."}
# The server instructions explain these: image format (default jpeg, quality
# 85), the full edit in a write result, and a session on a changed photo.
IMAGE = {"format": {"type": "string", "enum": ["jpeg", "png"]},
         "quality": {"type": "integer", "minimum": 1, "maximum": 100}}
RETURN_EDIT = BOOL
REBASE = BOOL
REGION = {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
          "minItems": 4, "maxItems": 4,
          "description": "Normalized [left,top,width,height] in the final cropped frame."}
VIEW = {"max_size": SIZE, "region": REGION, "clipping": BOOL,
        "mask": {"type": "integer", "minimum": 0, "description": "Overlay this zero-based mask group."}, **IMAGE}
TARGET = {"photo": TEXT, "revision": REVISION}
NODE = {"type": "integer", "minimum": 0, "maximum": 11, "description": "Node whose grade is read or patched. Default 0, the first node; the edit lists the others in nodes."}
PATCHES = {"patch": OBJECT, "patches": {"type": "array", "items": OBJECT, "minItems": 1, "maxItems": 64}}
RENDER = {**VIEW, **TARGET, "before": BOOL, **PATCHES}
TRIAL = {"session": TEXT, "candidate": TEXT}
VARIANTS = {"type": "array", "minItems": 1, "maxItems": 6, "items": {
    "type": "object", "properties": {"label": TEXT, "patch": OBJECT, "before": BOOL, "candidate": TEXT},
    "additionalProperties": False}}

TOOLS = [
    tool("begin_session", "Start a private grading session for the current photo. Trials never enter history. ghest_status lists the open sessions.",
         {"name": TEXT, "revision": REVISION}),
    tool("try_edit", "Preview a named candidate from the session baseline or extend a previous candidate with 'from'.",
         {**TRIAL, "from": TEXT, "patch": OBJECT, **VIEW, "rebase": REBASE}, "session", "candidate", "patch"),
    tool("compare", "Compare defaults and current, named trials, or up to six labeled patches. Returns images in order.",
         {**VIEW, "session": TEXT, "variants": VARIANTS, "revision": REVISION, "rebase": REBASE}),
    tool("commit_session", "Apply one candidate to the original photo as one named history step, then close the session.",
         {**TRIAL, "name": TEXT, "preview": BOOL, "rebase": REBASE, "return_edit": RETURN_EDIT}, "session", "candidate"),
    tool("discard_session", "Forget all candidates without changing the photo.", {"session": TEXT}, "session"),
    tool("validate_edit", "Validate a patch or atomic patch list without changing selection or history.",
         {**TARGET, **PATCHES, "node": NODE, "return_edit": RETURN_EDIT}),
    tool("list_masks", "List the masks of the current photo. An ID stays the same while the mask has its first component.", {}),
    tool("edit_mask", "Update one mask by ID. Local adjust keys merge; a supplied components array replaces the group geometry.",
         {"id": TEXT, "patch": OBJECT, "delete": BOOL, "preview": BOOL, "return_edit": RETURN_EDIT}, "id"),
    tool("region_mask", "Add a brush mask from relative depth, the skin of the people in the photo, or green vegetation. The result gives coverage (percent of the photo) and box. A mask that selects nothing is an error.",
         {"target": {"enum": ["depth", "skin", "vegetation"], "type": "string"},
          "range": {**REGION, "minItems": 2, "maxItems": 2, "description": "Depth interval [low,high]: 0 far, 1 near."},
          "feather": {"type": "number", "minimum": 0, "maximum": 100}, "adjust": OBJECT,
          "refine": BOOL, "invert": BOOL, "name": TEXT, "photo": TEXT, "revision": REVISION,
          "group": {"type": "integer", "minimum": 0, "description": "Add the component to this mask group."},
          "op": {"type": "string", "enum": ["add", "subtract", "intersect"]},
          "new": {"type": "boolean", "description": "Add even when an equal mask exists."},
          "allow_empty": BOOL, "return_edit": RETURN_EDIT}, "target"),
]


def png(width, height, rgb):
    """Encode packed RGB pixels without a file or a Python imaging dependency."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    stride = width * 3
    if len(rgb) != height * stride or min(width, height) <= 0:
        raise ValueError("invalid RGB buffer")
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = (b"\0" + rgb[i:i + stride] for i in range(0, len(rgb), stride))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"sRGB", b"\0")
            + chunk(b"IDAT", zlib.compress(b"".join(rows), 2)) + chunk(b"IEND", b""))


def mask_id(group, index):
    """The uid of the first component names the group: it does not change with other edits."""
    components = group.get("components") or []
    uid = components[0].get("uid") if components else None
    return f"m{int(uid)}" if uid else f"i{index}"


def describe_masks(state):
    return [dict(id=mask_id(group, index), index=index, group=group)
            for index, group in enumerate(state["edit"]["masks"])]


def find_mask(state, key):
    """A mask by its ID. The old revision:index form is valid for that revision only."""
    items = describe_masks(state)
    rev, sep, index = key.rpartition(":")
    if sep and rev == state["revision"] and index.isdigit() and int(index) < len(items):
        return items, items[int(index)]
    return items, next((x for x in items if x["id"] == key), None)


def short_history(history):
    """History of a write result: where the edit is, not every step name."""
    if not isinstance(history, dict) or "steps" not in history:
        return history
    steps, cursor = history["steps"], history.get("cursor", -1)
    out = {k: v for k, v in history.items() if k != "steps"}
    out["count"] = len(steps)
    if isinstance(cursor, int) and 0 <= cursor < len(steps):
        out["step"] = steps[cursor]
    return out


def short_masks(result):
    """Masks of a write result: the ID and name of each one, and the ID of the mask that the call made."""
    changes = result.get("changes")
    masks = changes.get("masks") if isinstance(changes, dict) else None
    if not isinstance(masks, list):
        return
    made = result.get("mask")
    if isinstance(made, dict) and isinstance(made.get("group"), int) and 0 <= made["group"] < len(masks):
        made["id"] = mask_id(masks[made["group"]], made["group"])
    changes["masks"] = [{"id": mask_id(group, index), "name": group.get("name", "")}
                        for index, group in enumerate(masks)]


def after_edit(result, preview, image):
    if preview:
        # If a second client moves on, never return the wrong photo or imply
        # that the first write failed and needs to be repeated.
        try:
            result["_images"] = [image(photo=result["photo"]["id"], revision=result["revision"])]
        except (ValueError, KeyError, OSError) as exc:
            result["preview_error"] = str(exc)
    return result


class Workflow:
    def __init__(self, call, image):
        """image(**render args) gives the picture of a render for the caller to look at."""
        self.call, self.image = call, image
        self.sessions = {}

    def summary(self):
        return [{"session": key, "name": label, **base, "candidates": list(trials)}
                for key, (base, label, trials) in self.sessions.items()]

    def rebase(self, key, args):
        """The session baseline. When the photo changed outside, rebase moves it to the current edit."""
        base, label, trials = self.sessions[key]
        state = self.call("get", {"photo": base["photo"], "edit": "none"})
        if state["revision"] != base["revision"]:
            if not args.get("rebase"):
                raise ValueError(f"revision conflict: the photo changed outside this session ({base['revision']} to "
                                 f"{state['revision']}). Give rebase: true to continue on the current edit, "
                                 "or discard the session.")
            base["revision"] = state["revision"]
        return base, label, trials

    def handle(self, name, args):
        if name == "ghest_validate_edit":
            return self.call("validate", args)
        if name == "ghest_region_mask":
            return self.call("region_mask", args)
        if name in ("ghest_list_masks", "ghest_edit_mask"):
            return self.masks(name, args)
        if name == "ghest_begin_session":
            if len(self.sessions) >= SESSION_LIMIT:
                open_keys = ", ".join(self.sessions)
                raise ValueError(f"{SESSION_LIMIT} sessions are open ({open_keys}): commit or discard one first")
            state = self.call("get", {"edit": "none"})
            rev = state["revision"]
            if args.get("revision", rev) != rev:
                raise ValueError("revision conflict")
            key = secrets.token_hex(8)
            base = {"photo": state["photo"]["id"], "revision": rev}
            self.sessions[key] = (base, args.get("name", "AI Grade"), {})
            return {"session": key, **base}

        key = args.get("session")
        if key is None and name == "ghest_compare":
            state = self.call("get", {"edit": "none"})
            base = {"photo": state["photo"]["id"], "revision": state["revision"]}
            return self.compare(args, base, {})
        if key not in self.sessions:
            raise ValueError("unknown or closed session")
        if name == "ghest_discard_session":
            del self.sessions[key]
            return {"discarded": key}
        base, label, trials = self.rebase(key, args)
        if name == "ghest_compare":
            return self.compare(args, base, trials)
        candidate = args["candidate"]
        if name == "ghest_try_edit":
            if "from" in args and args["from"] not in trials:
                raise ValueError("unknown parent candidate")
            patches = trials.get(args.get("from"), []) + [args["patch"]]
            if len(patches) > 64 or (len(trials) >= 24 and candidate not in trials):
                raise ValueError("trial limit reached")
            view = {k: args[k] for k in VIEW if k in args}
            image = self.image(**base, patches=patches, **view)
            trials[candidate] = patches
            return {"session": key, "candidate": candidate, **base, "_images": [image]}
        if candidate not in trials:
            raise ValueError("unknown candidate")
        result = self.call("set", {**base, "patches": trials[candidate], "name": args.get("name", label)})
        del self.sessions[key]
        return after_edit(result, args.get("preview"), self.image)

    def compare(self, args, base, trials):
        if args.get("revision", base["revision"]) != base["revision"]:
            raise ValueError("revision conflict")
        variants = args.get("variants")
        if variants is None:
            variants = [{"label": "Current"}]
            if trials:
                variants.extend({"candidate": key} for key in list(trials)[-5:])
            else:
                variants.insert(0, {"label": "Before", "before": True})
        if not 1 <= len(variants) <= 6:
            raise ValueError("compare 1 to 6 variants")
        view = {k: args[k] for k in VIEW if k in args}
        view.setdefault("max_size", 768)
        if view["max_size"] ** 2 * len(variants) > 20_000_000:
            raise ValueError("reduce max_size for this comparison")
        labels, images = [], []
        for variant in variants:
            key = variant.get("candidate")
            if key is not None and (key not in trials or variant.get("before")):
                raise ValueError("candidate must exist and use the session baseline")
            patches = trials.get(key, [])
            if "patch" in variant:
                patches = patches + [variant["patch"]]
            images.append(self.image(**base, **view, before=variant.get("before", False),
                                     **({"patches": patches} if patches else {})))
            labels.append(variant.get("label", key or str(len(images))))
        return {**base, "labels": labels, "_images": images}

    def masks(self, name, args):
        state = self.call("get", {})
        if name == "ghest_list_masks":
            return {"photo": state["photo"], "revision": state["revision"], "masks": describe_masks(state)}
        _, item = find_mask(state, args["id"])
        if item is None:
            raise ValueError("unknown mask ID; list masks again")
        groups = state["edit"]["masks"]
        if args.get("delete") is True:
            if "patch" in args:
                raise ValueError("use delete or patch")
            del groups[item["index"]]
        else:
            patch = args.get("patch")
            if not isinstance(patch, dict) or not patch:
                raise ValueError("provide a nonempty mask patch")
            group = item["group"]
            if "adjust" in patch:
                patch = {**patch, "adjust": {**group.get("adjust", {}), **patch["adjust"]}}
            group.update(patch)
        result = self.call("set", {"revision": state["revision"], "patch": {"masks": groups},
                                   "name": "Delete Mask" if args.get("delete") else "Edit Mask"})
        return after_edit(result, args.get("preview"), self.image)
