"""Local, optional open-vocabulary segmentation. Never download weights."""

import base64
import functools
import os


CONFIDENT = 0.35  # least peak score of a selection
SOLID = 0.6  # a score from this part of the peak is full selection
RIM = 0.5  # a score under this part of the solid level is no selection


@functools.lru_cache(maxsize=1)
def _load_model(path):
    try:
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
    except ImportError as exc:
        raise ValueError("Text masks need transformers, torch and Pillow in the MCP Python environment") from exc
    processor = CLIPSegProcessor.from_pretrained(path, local_files_only=True)
    model = CLIPSegForImageSegmentation.from_pretrained(
        path, local_files_only=True, use_safetensors=True).eval()
    return processor, model


def _segment(image, prompts):
    path = os.environ.get("GHEST_CLIPSEG")
    if not path or not os.path.isdir(path):
        raise ValueError("Set GHEST_CLIPSEG to a local CLIPSeg model directory, or use a point or box with kind=object")
    processor, model = _load_model(path)
    import torch
    from PIL import Image
    w, h, rgb = image
    # Keep the entire field of view. The native mask sampler maps it back to
    # the photo aspect ratio before guided edge refinement.
    size = model.config.vision_config.image_size
    frame = Image.frombytes("RGB", (w, h), rgb).resize((size, size))
    inputs = processor(text=prompts, images=[frame] * len(prompts),
                       padding=True, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits
        scores = logits.reshape(len(prompts), *logits.shape[-2:]).sigmoid()
        mask = scores[0]
        if len(prompts) > 1:
            mask = mask * (1 - scores[1:].amax(dim=0))
        peak = mask.max().item() if torch.isfinite(mask).all() else 0
        if peak < CONFIDENT:
            raise ValueError("no confident selection; try a point or box")
        # The scores are soft: an object is at 0.4 to 0.9 with a wide weak rim.
        # As mask values they give half an effect and a halo. The curve makes
        # the object solid and drops the rim; the app then fits the edge to
        # the photo (guided refinement).
        solid = max(SOLID * peak, CONFIDENT)
        t = ((mask - RIM * solid) / (solid - RIM * solid)).clamp(0, 1)
        mask = t * t * (3 - 2 * t)
        gray = (mask * 255).round().to(torch.uint8).contiguous()
    return gray.shape[1], gray.shape[0], bytes(gray.flatten().tolist())


def text_mask(args, call, reference):
    prompt, exclusions = args.get("target", "").strip(), args.get("exclude", [])
    if (not prompt or not isinstance(exclusions, list) or len(exclusions) > 5
            or any(not isinstance(s, str) or not s.strip() for s in exclusions)):
        raise ValueError("provide target and up to five exclusion prompts")
    if any(key in args for key in ("kind", "point", "box")):
        raise ValueError("use a text target or a native kind with optional coordinates")
    opts = args.get("opts", {})
    state = call("get", {"edit": "none"})
    photo, rev = state["photo"], state["revision"]
    if args.get("photo", photo["id"]) not in (photo["id"], photo["path"]) or args.get("revision", rev) != rev:
        raise ValueError("photo or revision conflict")
    token = prompt.lower()
    if not exclusions and token in ("people", "subject", "sky", "background"):
        return call("mask", {**args, "kind": token, "revision": rev})
    if opts.keys() - {"feather", "invert"}:
        raise ValueError("text masks support feather and invert")
    label = prompt.encode("utf-8")[:23].decode("utf-8", "ignore")
    region = {"name": args.get("name", label), "adjust": args.get("adjust", {}), "revision": rev, **opts}
    if not exclusions and token in ("skin", "vegetation"):
        return call("region_mask", {**region, "target": token})
    # The model sees the photo upright (a photo shot in portrait orientation is
    # on its side in the stored rows); the app turns the raster back.
    w, h, gray = _segment(reference(photo["path"], 768), [prompt, *exclusions])
    return call("region_mask", {**region, "target": "raster", "upright": True, "refine": True,
                                "width": w, "height": h, "data": base64.b64encode(gray).decode("ascii")})
