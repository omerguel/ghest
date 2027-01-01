# /// script
# dependencies = ["numpy", "scipy", "shapely", "pillow"]
# ///
"""Makes the logo: assets/AppIcon.icon for macOS, icon.ico for Windows, icon.png for the README.

    uv run tools/icon/make.py

The mark is a ghost, a "g", and the light that its tail holds. The outline has four parts: a
circle for the head, a ring with an even gap around the light, a golden spiral around the light
for the back and the tail, and one curve from the head to the spiral.

The glass is not painted. macOS bends the sky and the light through the ghost, so its rim shows
the colors of the other side. The milk is a soft white body below the glass.
"""

import io, json, shutil, struct, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
from shapely.geometry import Polygon

ASSETS = Path(__file__).resolve().parents[2] / "assets"
ICON = ASSETS / "AppIcon.icon"

# The mark, in the 1024 points of the tile. Angles are clockwise from the right.
HEAD, HEAD_R = np.array([578.0, 355.0]), 231.0
LIGHT_R, GAP, LIGHT_AT = 101.0, 20.6, np.radians(126)
SPIRAL, GROWTH = 408.0, (1 + 5**0.5) / 2
BACK = np.radians([6, 26])  # where the back leaves the head, and where the spiral starts
TIP = 22.7

EYE = dict(at=(-30.25, 16.2), dx=72, w=70, h=134)
CATCHLIGHT = dict(at=(-12, 35), r=12, color="#ffe3b8")
GLASS = {"refractivity": True, "refractivity-strength": 1, "refractivity-depth": 0.7, "blur-material": 0.055}

# The spectrum of the light, from the light to the night, and two cool lights on the other side.
DAY = dict(radius=778, colors=[(0, "#fcf1d7"), (.125, "#f8d298"), (.20, "#f2aa69"), (.32, "#e47357"), (.47, "#aa4383"), (.66, "#4736a8"), (.84, "#19245a"), (1, "#0c1231")],
           cool=[(930, 430, 560, "#489eea", .55), (720, 920, 460, "#3d57f6", .45)])
NIGHT = dict(radius=735, colors=[(0, "#fcedce"), (.12, "#f6c486"), (.19, "#e29157"), (.29, "#c05648"), (.41, "#7c3168"), (.57, "#312475"), (.76, "#0f1234"), (1, "#05060e")],
             cool=[(930, 450, 520, "#387dca", .42), (720, 920, 440, "#3044d0", .34)])


def unit(a): return np.array([np.cos(a), np.sin(a)])
def smoothstep(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)
def cubic(p, t): return (1 - t)**3 * p[0] + 3 * (1 - t)**2 * t * p[1] + 3 * (1 - t) * t**2 * p[2] + t**3 * p[3]
def speed(p, t): return 3 * (1 - t)**2 * (p[1] - p[0]) + 6 * (1 - t) * t * (p[2] - p[1]) + 3 * t**2 * (p[3] - p[2])


def arc(center, r, a, b):
    """A circle arc as cubic curves of 80 degrees or less."""
    ends = np.linspace(a, b, int(np.ceil(abs(b - a) / np.radians(80))) + 1)
    out = []
    for p, q in zip(ends[:-1], ends[1:]):
        k = 4 / 3 * np.tan((q - p) / 4) * r
        out.append((center + r * unit(p), center + r * unit(p) + k * unit(p + np.pi / 2), center + r * unit(q) - k * unit(q + np.pi / 2), center + r * unit(q)))
    return out


RING = LIGHT_R + GAP
LIGHT = HEAD + (HEAD_R + RING) * unit(LIGHT_AT)


def outline():
    """The ghost as cubic curves, clockwise from the point where the head touches the ring."""
    b = np.log(GROWTH) / (np.pi / 2)
    radius = lambda t: SPIRAL * np.exp(-b * t)
    at = lambda t: LIGHT + radius(t) * unit(t)
    along = lambda t: radius(t) * (unit(t + np.pi / 2) - b * unit(t))

    # The tip is a circle that touches the ring and the spiral.
    center = lambda t: LIGHT + (RING + TIP) * unit(t)
    near = lambda t: minimize_scalar(lambda u: np.hypot(*(at(u) - center(t))), bounds=np.radians([120, 300]), method="bounded", options={"xatol": 1e-10})
    room = lambda t: near(t).fun * np.sign(radius(t) - RING - TIP) - TIP
    end = brentq(room, *np.radians([100, 290]))
    touch = near(end).x

    leave, start = 2 * np.pi + BACK[0], BACK[1]
    curves = arc(HEAD, HEAD_R, LIGHT_AT, leave)
    p, q = curves[-1][3], at(start)
    reach = np.hypot(*(q - p)) / 2.6
    curves.append((p, p + reach * unit(leave + np.pi / 2), q - reach * along(start) / np.hypot(*along(start)), q))
    ts = np.linspace(start, touch, 5)
    curves += [(at(s), at(s) + along(s) * (t - s) / 3, at(t) - along(t) * (t - s) / 3, at(t)) for s, t in zip(ts[:-1], ts[1:])]
    a = np.arctan2(*(at(touch) - center(end))[::-1])
    curves += arc(center(end), TIP, a, a + (end + np.pi - a) % (2 * np.pi))
    return curves + arc(LIGHT, RING, end, LIGHT_AT - np.pi)


def short(curves, step=4):
    """The same curves in short pieces. The renderer makes facets in the glass from long ones."""
    out = []
    for c in curves:
        n = max(1, int(np.ceil(np.hypot(*np.diff(cubic(c, np.linspace(0, 1, 50)[:, None]), axis=0).T).sum() / step)))
        for t in np.arange(n) / n:
            u = t + 1 / n
            out.append((cubic(c, t), cubic(c, t) + speed(c, t) / n / 3, cubic(c, u) - speed(c, u) / n / 3, cubic(c, u)))
    return out


def through(points):
    """A closed smooth curve through points."""
    a, b, c = np.roll(points, 1, 0), np.roll(points, -1, 0), np.roll(points, -2, 0)
    return list(zip(points, points + (b - a) / 6, b - (c - points) / 6, b))


def path(curves, digits=2):
    n = lambda v: f"{v:.{digits}f}".rstrip("0").rstrip(".")
    return f"M{n(curves[0][0][0])} {n(curves[0][0][1])}" + "".join("C" + " ".join(n(v) for p in c[1:] for v in p) for c in curves) + "Z"


def svg(body, defs=""):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">\n<defs>{defs}</defs>\n{body}\n</svg>\n'


def stops(items): return "".join(f'<stop offset="{round(float(o), 4)}" stop-color="{c}" stop-opacity="{round(float(a), 4)}"/>' for o, c, a in items)
def linear(name, a, b, items): return f'<linearGradient id="{name}" gradientUnits="userSpaceOnUse" x1="{a[0]:.0f}" y1="{a[1]:.0f}" x2="{b[0]:.0f}" y2="{b[1]:.0f}">{stops(items)}</linearGradient>'
def radial(name, at, r, items, focus=None):
    f = f' fx="{focus[0]:.0f}" fy="{focus[1]:.0f}"' if focus is not None else ""
    return f'<radialGradient id="{name}" gradientUnits="userSpaceOnUse" cx="{at[0]:.1f}" cy="{at[1]:.1f}" r="{r:.1f}"{f}>{stops(items)}</radialGradient>'


M1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]])
M2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]])


def ramp(colors, n=22):
    """Many stops between few colors, smooth in OKLab."""
    c = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for _, h in colors])
    lab = np.cbrt(np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055)**2.4) @ M1.T) @ M2.T
    ts = np.linspace(0, 1, n)
    c = np.clip((PchipInterpolator([o for o, _ in colors], lab)(ts) @ np.linalg.inv(M2).T)**3 @ np.linalg.inv(M1).T, 0, 1)
    c = np.clip(np.where(c <= .0031308, c * 12.92, 1.055 * c**(1 / 2.4) - .055), 0, 1)
    return [(t, "#" + "".join(f"{round(v * 255):02x}" for v in rgb), 1) for t, rgb in zip(ts, c)]


def sky(light):
    """The light falls off slower to the lower left. The cool lights color the left rim of the glass."""
    tile = lambda name: f'<rect width="1024" height="1024" fill="url(#{name})"/>'
    defs, body = [radial("light", LIGHT + (-60, 50), light["radius"], ramp(light["colors"]), LIGHT)], [tile("light")]
    for i, (x, y, r, color, a) in enumerate(light["cool"]):
        ts = np.linspace(0, 1, 15)
        defs.append(radial(f"cool{i}", (x, y), r, [(t, color, a * (np.exp(-4 * t * t) - np.exp(-4)) / (1 - np.exp(-4))) for t in ts]))
        body.append(tile(f"cool{i}"))
    return svg("\n".join(body), "".join(defs))


def milk(body, rim=(15.1, 86.4), fade=(300, 860), full=.97, rest=.05, n=9):
    """Nested insets of the ghost: clear at the rim, white inside, and thin toward the tail."""
    edge = np.linspace(*rim, n + 1)
    alpha = full * smoothstep((edge - rim[0]) / (rim[1] - rim[0]))**.8
    each = 1 - (1 - alpha[1:]) / (1 - alpha[:-1])
    paths = []
    for inset, a in zip((edge[1:] + edge[:-1]) / 2, each):
        line = body.buffer(-inset, quad_segs=24).exterior
        points = np.array([line.interpolate(t, normalized=True).coords[0] for t in np.arange(int(line.length / 16)) / int(line.length / 16)])
        paths.append(f'<path d="{path(through(points), 1)}" fill-opacity="{a:.3f}"/>')
    # The layers add up, so each needs less than the opacity that all of them have to give.
    total = lambda k: 1 - np.prod(1 - k * each)
    fades = [(o, "#fff", brentq(lambda k: total(k) - full * (rest + (1 - rest) * (1 - smoothstep(o))), 0, 1.0001)) for o in np.linspace(0, 1, 11)]
    top, slope = np.array([HEAD[0], fade[0]]), np.array([-.22, 1])
    return svg(f'<g fill="url(#fade)">\n{chr(10).join(paths)}\n</g>', linear("fade", top, top + slope * (fade[1] - fade[0]) / (slope @ slope), fades))


def ghost(curves):
    glass = [(0, "#fff", .22), (.52, "#fff", .12), (1, "#fff", .03)]
    return svg(f'<path d="{path(short(curves))}" fill="url(#glass)"/>', linear("glass", (HEAD[0] + 40, 150), (HEAD[0] - 90, 880), glass))


def sun():
    x, y = LIGHT
    white = [(0, "#ffffff", 1), (.55, "#fffaf0", 1), (.85, "#ffeed0", 1), (1, "#ffdeac", 1)]
    return svg(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{LIGHT_R}" fill="url(#sun)"/>', radial("sun", LIGHT + LIGHT_R * np.array([-.10, -.22]), LIGHT_R * 1.32, white))


def eyes():
    """Dark liquid that the light touches from the lower left, with its reflection."""
    w, h = EYE["w"], EYE["h"]
    defs, body = [], []
    for side in (-1, 1):
        x, y = HEAD + EYE["at"] + (side * EYE["dx"], 0)
        name = "left" if side < 0 else "right"
        defs.append(radial(name, (x - w * .36, y + h * .40), h * .86, [(0, "#3b2440", 1), (1, "#05060d", 1)]))
        body.append(f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w}" height="{h}" rx="{w / 2}" fill="url(#{name})"/>')
        body.append(f'<circle cx="{x + CATCHLIGHT["at"][0]:.1f}" cy="{y + CATCHLIGHT["at"][1]:.1f}" r="{CATCHLIGHT["r"]}" fill="{CATCHLIGHT["color"]}"/>')
    return svg("\n".join(body), "".join(defs))


def group(name, layers, shadow=0, **glass):
    return {"name": name, "layers": layers, "shadow": {"kind": "neutral" if shadow else "none", "opacity": shadow}, "specular": bool(glass), "translucency": {"enabled": False, "value": .5}, **glass}


def layer(name, glass=False): return {"name": name, "image-name": f"{name}.svg", "glass": glass}


def document():
    curves = outline()
    body = Polygon(np.vstack([cubic(c, np.linspace(0, 1, 60)[:-1, None]) for c in curves]))
    shutil.rmtree(ICON, ignore_errors=True)
    (ICON / "Assets").mkdir(parents=True)
    files = {"sky": sky(DAY), "sky-dark": sky(NIGHT), "sun": sun(), "milk": milk(body), "ghost": ghost(curves), "eyes": eyes()}
    for name, text in files.items():
        (ICON / "Assets" / f"{name}.svg").write_text(text)
    skies = {"name": "sky", "glass": False, "image-name-specializations": [{"value": "sky.svg"}, {"appearance": "dark", "value": "sky-dark.svg"}]}
    icon = {
        "fill": "system-dark",
        "groups": [group("Eyes", [layer("eyes")]), group("Ghost", [layer("ghost", True)], .55, **GLASS), group("Sun", [layer("milk"), layer("sun")]), group("Sky", [skies])],
        "supported-platforms": {"squares": ["macOS"]},
    }
    (ICON / "icon.json").write_text(json.dumps(icon, indent=2) + "\n")


def render(size):
    """The icon as macOS draws it."""
    xcode = subprocess.run(["xcode-select", "-p"], capture_output=True, text=True, check=True).stdout.strip()
    tool = Path(xcode).parent / "Applications/Icon Composer.app/Contents/Executables/ictool"
    out = ASSETS / f".icon-{size}.png"
    args = ["--platform", "macOS", "--rendition", "Default", "--width", str(size), "--height", str(size), "--scale", "1"]
    try:
        subprocess.run([tool, ICON, "--export-image", "--output-file", out, *args], capture_output=True, check=True)
        return out.read_bytes()
    finally:
        out.unlink(missing_ok=True)


def srgb(png):
    """The render is Display P3 with 16 bits. Windows needs plain sRGB."""
    im = Image.open(io.BytesIO(png))
    profile, rgba = ImageCms.ImageCmsProfile(io.BytesIO(im.info["icc_profile"])), im.convert("RGBA")
    out = ImageCms.profileToProfile(rgba.convert("RGB"), profile, ImageCms.createProfile("sRGB"))
    out.putalpha(rgba.getchannel("A"))
    out.info.clear()
    data = io.BytesIO()
    out.save(data, "PNG", optimize=True)
    return data.getvalue()


def exports():
    sizes = [16, 24, 32, 48, 64, 128, 256]
    with ThreadPoolExecutor(6) as pool:
        data = [srgb(png) for png in pool.map(render, sizes)]
    (ASSETS / "icon.png").write_bytes(data[-1])
    at, head = 6 + 16 * len(sizes), struct.pack("<HHH", 0, 1, len(sizes))
    for size, png in zip(sizes, data):
        head += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(png), at)
        at += len(png)
    (ASSETS / "icon.ico").write_bytes(head + b"".join(data))


document()
exports()
