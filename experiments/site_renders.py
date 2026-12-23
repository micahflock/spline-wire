"""The renders on /print/ and /buy/: the chain's three parts, the link from the side, the snap, and the chain laid flat and
against a molding. Written as webp into web/src/print/img/ and web/src/pages/img/.

    uv run --with cadquery-ocp python experiments/site_renders.py                            # all eight, ~40 s
    uv run --with cadquery-ocp python experiments/site_renders.py side snap-b --out out/renders   # some, to look at

The parts are the design's own, from models/: the link from the untilted reference, the start link and the end pin from
the print file, which alone has them (docs/snap-chain.md). OpenCascade (cadquery-ocp) reads the STEP files; everything
else is numpy, so the same files give the same pictures on any machine, without Blender or a graphics card.

Each picture is orthographic, in mm, with x right, y away from the eye and z up, and the table at z = 0. The light comes
from the upper left, and the shadows fall to the lower right on a transparent background: the pages put their own gray
behind it. A picture's size is what its scene takes, so after a change set the <img>'s width and height to it; the script
prints them, and tests/test_site_renders.py checks them.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import shapely
import trimesh
from PIL import Image
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "web" / "scripts")]
import snap_link_geometry  # noqa: E402
import step_parts  # noqa: E402

LINK_STEP = ROOT / "models" / "3DP_Link_Ver_MF.step"
PRINT_STEP = ROOT / "models" / "3DP_Link_Ver_MF_deskew.step"
PRINT_IMG, PAGES_IMG = ROOT / "web/src/print/img", ROOT / "web/src/pages/img"

# The chain (data/chain-snap.yaml), mm.
PITCH, HALF_WIDTH = 13.0, 4.39
RIM_FOOT = 12.65                # the rim, printed in white, is what is above this

# ---- the parts -----------------------------------------------------------------------------------------------------

BLACK, WHITE, WOOD = 0, 1, 2
ALBEDO = np.array([[0.026, 0.026, 0.027], [0.60, 0.61, 0.58], [0.41, 0.30, 0.18]])       # linear light
LINE = np.array([[98, 98, 101], [150, 150, 145], [150, 128, 98]], float)                 # the edges, sRGB
CREASE = np.radians(12)         # faces that meet at more than this have an edge between them


@dataclass
class Solid:
    """A part ready to draw: its triangles, their corners' normals, what each is made of, and its edges."""
    corners: np.ndarray         # (n, 3, 3)
    normals: np.ndarray         # (n, 3, 3)
    stuff: np.ndarray           # (n,)
    edges: np.ndarray           # (m, 2, 3)
    edge_stuff: np.ndarray      # (m,)

    def at(self, heading: float = 0.0, x: float = 0.0, y: float = 0.0) -> Solid:
        """Turned by `heading` degrees about the z axis, then moved."""
        c, s = np.cos(np.radians(heading)), np.sin(np.radians(heading))
        turn, by = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]), [x, y, 0]
        return Solid(self.corners @ turn + by, self.normals @ turn, self.stuff, self.edges @ turn + by, self.edge_stuff)


def solid(mesh: trimesh.Trimesh, stuff: Callable[[np.ndarray], np.ndarray]) -> Solid:
    """`stuff`: what the points at these heights are made of."""
    smooth = trimesh.graph.smooth_shade(mesh, angle=CREASE)
    sharp = mesh.face_adjacency_angles > CREASE
    edges = mesh.vertices[mesh.face_adjacency_edges[sharp]]
    of = stuff(mesh.triangles_center[:, 2])
    return Solid(smooth.triangles.view(np.ndarray), smooth.vertex_normals[smooth.faces], stuff(smooth.triangles_center[:, 2]),
                 edges, of[mesh.face_adjacency[sharp]].max(1))


def chain_solid(mesh: trimesh.Trimesh) -> Solid:
    return solid(mesh, lambda z: np.where(z > RIM_FOOT + 0.01, WHITE, BLACK))


@cache
def parts() -> dict[str, Solid]:
    """The link, the start link and the end pin: pin axis on the origin, the sleeve at (-PITCH, 0), foot on the table."""
    def load(step: Path) -> trimesh.Trimesh:
        return snap_link_geometry.load(step, 0.005, 0.08)

    source = step_parts.StepParts(PRINT_STEP.read_text(encoding="ascii"))
    alone = {}
    with tempfile.TemporaryDirectory() as d:
        for name in (step_parts.START, step_parts.END):
            file = Path(d) / "part.step"
            file.write_text(source.write([(name, 0, 0)], name), encoding="ascii")
            alone[name] = load(file)
    pin = alone[step_parts.END]
    pin.apply_translation([*-pin.bounds.mean(0)[:2], -pin.bounds[0, 2]])
    return {"link": chain_solid(snap_link_geometry.place(load(LINK_STEP))),
            "start": chain_solid(snap_link_geometry.place(alone[step_parts.START])), "end": chain_solid(pin)}


# ---- the scenes ----------------------------------------------------------------------------------------------------

HEADING = -28.0                 # the parts, turned so that the pin is nearer the eye than the sleeve
# The snap. A link goes on folded back, its pin ahead of it into the opening of the hook: turned SNAP_IN degrees from a
# straight chain the least of the hook is in the way (snap_link_geometry.py; the owner's photos show the same). The joint
# stops at 127 degrees, so the two are still folded when they have snapped.
SNAP_IN, SNAPPED = -135.0, -125.0
SNAP_HEADING = 200.0            # the link pushed in: from the right and a little towards the eye, so that its head hides no hook
SNAP_AWAY = 13.0                # before: how far its pin is from its place in the hook, mm

# The chain along a molding's S: each link's heading, from the end pin on the left to the start link on the right.
S_HEADINGS = (34.2, 26.6, -17.2, -55.8, -56.4, -32.7, -2.2, 26.6, 51.6, 63.7, 40.5, 11.2)
BOARD_MM = 20.0                 # the molding's height on the table
BOARD_DEEP, BOARD_PAST = 25.0, 6.0      # how far it goes back from the furthest pin, and past the end pins


def s_pins() -> np.ndarray:
    a = np.radians(S_HEADINGS)
    return np.vstack([[0, 0], np.cumsum(PITCH * np.c_[np.cos(a), np.sin(a)], 0)])


def chain() -> list[Solid]:
    pins, p = s_pins(), parts()
    last = len(S_HEADINGS) - 1
    return [p["end"].at(S_HEADINGS[0], *pins[0]),
            *(p["start" if j == last else "link"].at(h, *pins[j + 1]) for j, h in enumerate(S_HEADINGS))]


def molding_outline() -> shapely.Polygon:
    """The molding from above. Its face touches every sleeve and head: it runs through each pin's contact, half a width
    from the pin along the bisector of its two links (splinelink/contact.py)."""
    pins, a = s_pins(), np.radians(S_HEADINGS)
    at_pin = np.r_[a[0], (a[:-1] + a[1:]) / 2, a[-1]]
    face = pins + HALF_WIDTH * np.c_[-np.sin(at_pin), np.cos(at_pin)]
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(face, axis=0).T))]
    curve = CubicSpline(along, face, bc_type=((1, (np.cos(a[0]), np.sin(a[0]))), (1, (np.cos(a[-1]), np.sin(a[-1])))))
    line = curve(np.linspace(0, along[-1], 600))
    x0, x1, back = pins[0, 0] - BOARD_PAST, pins[-1, 0] + BOARD_PAST, pins[:, 1].max() + BOARD_DEEP

    def past(end: np.ndarray, slope: float, x: float) -> np.ndarray:
        """On from an end of the curve as far as x, at half the slope by then."""
        t, w = np.linspace(0, 1, 40)[1:, None], x - end[0]
        return np.c_[end[0] + w * t, end[1] + slope * w * (t - t**2 / 4)]

    left, right = past(line[0], np.tan(a[0]), x0)[::-1], past(line[-1], np.tan(a[-1]), x1)
    return shapely.Polygon([*left, *line, *right, (x1, back), (x0, back)])


def molding() -> Solid:
    return solid(trimesh.creation.extrude_polygon(molding_outline(), BOARD_MM), lambda z: np.full(len(z), WOOD))


def ahead(heading: float, far: float) -> np.ndarray:
    return far * np.array([np.cos(np.radians(heading)), np.sin(np.radians(heading))])


def snap(turn: float, away: float) -> list[Solid]:
    """The link pushed in, its pin on the origin, and the link whose hook takes it: turned by `turn`, its hook `away` mm on."""
    link, other = parts()["link"], SNAP_HEADING + turn
    return [link.at(SNAP_HEADING), link.at(other, *(ahead(SNAP_HEADING, away) + ahead(other, PITCH)))]


def push() -> np.ndarray:
    """The arrow on the table beside the link pushed in, along it: its corners, mm."""
    along, across = ahead(SNAP_HEADING, 1), ahead(SNAP_HEADING + 90, 1)
    x = np.array([-16, -4.2, -4.2, 0, -4.2, -4.2, -16]) + 2.0
    y = np.array([-0.55, -0.55, -1.8, 0, 1.8, 0.55, 0.55]) + 9.0
    return x[:, None] * along + y[:, None] * across


@dataclass
class Picture:
    folder: Path
    scene: Callable[[], list[Solid]]
    up: float                   # how far above the table the eye is, degrees
    scale: float                # pixels to a mm
    key: tuple[float, float, float] = (-0.62, 0.16, 1.0)       # towards the main light: from the left, a little behind
    shadow: bool = True         # on the table, and the main light's on the parts
    arrow: Callable[[], np.ndarray] | None = None       # drawn flat on the table, under the parts


PICTURES = {
    "p-start": Picture(PRINT_IMG, lambda: [parts()["start"].at(HEADING)], 32, 26),
    "p-link": Picture(PRINT_IMG, lambda: [parts()["link"].at(HEADING)], 32, 26),
    "p-end": Picture(PRINT_IMG, lambda: [parts()["end"].at(HEADING)], 32, 26),
    # Level with the table, and nothing round it: /print/ draws the bed and the color change on it to scale.
    "side": Picture(PRINT_IMG, lambda: [parts()["link"]], 0, 52, key=(-0.7, -1.0, 0.8), shadow=False),
    "snap-a": Picture(PRINT_IMG, lambda: snap(SNAP_IN, SNAP_AWAY), 50, 18, arrow=push),
    "snap-b": Picture(PRINT_IMG, lambda: snap(SNAPPED, 0), 50, 18),
    "flat": Picture(PAGES_IMG, chain, 46, 11),
    # From higher up and not from behind, or the molding would shade the white rims.
    "wrap": Picture(PAGES_IMG, lambda: [molding(), *chain()], 46, 11, key=(-0.5, -0.02, 1.0)),
}
INK = 21                        # the arrow, as the words on the pages' pictures
# Side by side on /print/, at one height on a wide screen: all as tall as the tallest, so that the parts are at one scale.
SAME_HEIGHT = (("p-start", "p-link", "p-end"), ("snap-a", "snap-b"))

# ---- the light -----------------------------------------------------------------------------------------------------

KEY_WIDE, KEY_RAYS, SKY_RAYS = np.radians(8), 27, 54          # both a multiple of FINE squared
KEY_LIGHT, SKY_LIGHT = 1.0, 0.62
FILL, FILL_LIGHT = np.array([-0.45, -1.0, 0.35]), 0.16      # from the front, casting no shadow
SHADOW = 0.44                               # how dark the table is where no light comes
CELL = 0.2                                  # the shadow maps' cells, mm
FINE = 3                                    # the scene is drawn this many times larger, then brought down


def _spiral(n: int) -> tuple[np.ndarray, np.ndarray]:
    """n points evenly over a disc: (radius 0 to 1, angle)."""
    k = np.arange(n) + 0.5
    return np.sqrt(k / n), k * np.pi * (3 - np.sqrt(5))


def _toward(axis: np.ndarray) -> np.ndarray:
    """A frame (rows) whose last axis is `axis`."""
    z = axis / np.linalg.norm(axis)
    x = np.cross([0.0, 1.0, 0.0] if abs(z[1]) < 0.9 else [1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z])


def lights(toward: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """(the main light's directions, the sky's): the sky's lie as thick as a level surface is lit from them."""
    r, t = _spiral(KEY_RAYS)
    r = r * np.tan(KEY_WIDE)
    key = np.c_[r * np.cos(t), r * np.sin(t), np.ones_like(r)] @ _toward(np.array(toward))
    r, t = _spiral(SKY_RAYS)
    r *= 0.97                               # none along the table
    key /= np.linalg.norm(key, axis=1)[:, None]
    return key.astype(np.float32), np.c_[r * np.cos(t), r * np.sin(t), np.sqrt(1 - r**2)].astype(np.float32)


class Shade:
    """Which points of a scene a light reaches: for each direction, how near the light the scene comes in every cell."""

    def __init__(self, corners: np.ndarray):
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
        rng = np.random.default_rng(0)
        n = int(area.sum() * 4 / CELL**2)
        i = np.searchsorted(np.cumsum(area) / area.sum(), rng.random(n)).clip(0, len(area) - 1)
        u, v = rng.random((2, n, 1))
        u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
        self.points = (corners[i, 0] * (1 - u - v) + corners[i, 1] * u + corners[i, 2] * v).astype(np.float32)
        self.maps: dict[bytes, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def map(self, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(the light's frame, the first cell's corner, how near the light the scene comes in each cell)"""
        if (key := direction.tobytes()) not in self.maps:
            frame = _toward(direction).astype(np.float32)
            p = self.points @ frame.T
            lo = p[:, :2].min(0)
            cell = ((p[:, :2] - lo) / CELL).astype(np.int32)
            near = np.full(cell.max(0) + 1, -np.inf, np.float32)
            np.maximum.at(near.reshape(-1), cell[:, 0] * near.shape[1] + cell[:, 1], p[:, 2])
            self.maps[key] = frame, lo, near
        return self.maps[key]

    def lit(self, at: np.ndarray, direction: np.ndarray, slack: float = 0.12) -> np.ndarray:
        frame, lo, near = self.map(direction)
        q = at @ frame.T
        cell = np.floor((q[:, :2] - lo) / CELL).astype(np.int32)
        inside = (cell >= 0).all(1) & (cell < near.shape).all(1)
        out = np.ones(len(at), bool)
        cell = cell[inside]
        out[inside] = near[cell[:, 0], cell[:, 1]] <= q[inside, 2] + slack
        return out


# ---- drawing -------------------------------------------------------------------------------------------------------

LINE_PX = (0.67, 1.0)           # the lines' width: thinner where the parts are small, below LINE_FULL pixels to a mm
LINE_FULL = 24
PAD_MM = 20.0                   # room for the shadow, before what is empty is cut off


def raster(xyz: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """The triangle in front at each pixel, -1 for none, and how near the eye it is. xyz: x and y in pixels, y down."""
    face, near = np.full((h, w), -1, np.int32), np.full((h, w), -np.inf, np.float32)
    a, b, c = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    lo, hi = np.ceil(xyz[..., :2].min(1) - 0.5).astype(int), np.floor(xyz[..., :2].max(1) - 0.5).astype(int) + 1
    for i in np.flatnonzero((det < -1e-9) & (hi > lo).all(1)):                  # y is down: these face the eye
        (x0, y0), (x1, y1), (xc, yc, zc) = lo[i], hi[i], c[i]
        x, y = np.arange(x0, x1) + 0.5 - xc, (np.arange(y0, y1) + 0.5 - yc)[:, None]
        u = ((b[i, 1] - yc) * x + (xc - b[i, 0]) * y) / det[i]
        v = ((yc - a[i, 1]) * x + (a[i, 0] - xc) * y) / det[i]
        z = zc + u * (a[i, 2] - zc) + v * (b[i, 2] - zc)
        at = near[y0:y1, x0:x1]
        on = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (z > at)
        at[on] = z[on]
        face[y0:y1, x0:x1][on] = i
    return face, near


def srgb(linear: np.ndarray) -> np.ndarray:
    x = linear.clip(0, 1)
    return 255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def edges(solids: list[Solid], project: Callable[[np.ndarray], np.ndarray], near: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    """(how much of each pixel a line covers, its color): the edges the eye sees, bit by bit."""
    whole = np.concatenate([s.edges for s in solids])
    bits = np.ceil(np.linalg.norm(whole[:, 1] - whole[:, 0], axis=1) / 0.15).astype(int).clip(1)
    of = np.repeat(np.arange(len(whole)), bits)
    k = (np.arange(len(of)) - np.repeat(np.cumsum(bits) - bits, bits))[:, None]
    a, step = whole[of, 0], (whole[of, 1] - whole[of, 0]) / bits[of, None]
    seg = project(np.stack([a + k * step, a + (k + 1) * step], 1))
    stuff = np.concatenate([s.edge_stuff for s in solids])[of]
    h, w = near.shape
    # A bit is seen where its middle isn't behind what is drawn there, or right beside it.
    mid = seg.mean(1)
    x, y = mid[:, 0].astype(int).clip(1, w - 2), mid[:, 1].astype(int).clip(1, h - 2)
    front = np.min([near[y + j, x + i] for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)
    seen = mid[:, 2] >= front - 0.06
    cover, color = np.zeros((h, w), np.uint8), np.zeros((h, w, 3), np.float32)
    ends = np.round(seg[..., :2] * 16 - 8).astype(np.int32)
    for k in (WOOD, BLACK, WHITE):
        mask = np.zeros((h, w), np.uint8)
        for p, q in ends[seen & (stuff == k)]:
            cv2.line(mask, p.tolist(), q.tolist(), 255, max(1, round(width * FINE)), cv2.LINE_AA, 4)
        color[mask > 0] = LINE[k]
        cover = np.maximum(cover, mask)
    return cover / 255.0, color


def draw(picture: Picture) -> Image.Image:
    solids = picture.scene()
    up, s = np.radians(picture.up), picture.scale
    eye = np.array([0, -np.cos(up), np.sin(up)])
    corners = np.concatenate([o.corners for o in solids])
    view = np.array([[1, 0, 0], [0, -np.sin(up), -np.cos(up)], eye])            # right, down, towards the eye
    flat = corners.reshape(-1, 3) @ view.T
    pad = PAD_MM if picture.shadow else 0.0
    lo = flat[:, :2].min(0) - pad
    w, h = np.round((flat[:, :2].max(0) + pad - lo) * s).astype(int)

    def project(p: np.ndarray) -> np.ndarray:
        q = p @ view.T
        return np.concatenate([(q[..., :2] - lo) * s * FINE, q[..., 2:]], -1)

    seen = project(corners)
    face, near = raster(seen, w * FINE, h * FINE)
    shade, (key, sky) = Shade(corners), lights(picture.key)

    # What is seen: where each pixel is on its triangle, and so the point, its normal and its light.
    ys, xs = np.nonzero(face >= 0)
    f = face[ys, xs]
    a, b, c = (seen[f, k, :2] for k in range(3))
    det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    x, y = xs + 0.5 - c[:, 0], ys + 0.5 - c[:, 1]
    u, v = ((b[:, 1] - c[:, 1]) * x + (c[:, 0] - b[:, 0]) * y) / det, ((c[:, 1] - a[:, 1]) * x + (a[:, 0] - c[:, 0]) * y) / det
    k = np.stack([u, v, 1 - u - v], 1).clip(0, 1)[..., None]
    normal = (np.concatenate([o.normals for o in solids])[f] * k).sum(1).astype(np.float32)
    normal /= np.linalg.norm(normal, axis=1)[:, None].clip(1e-6)
    point = (corners[f] * k).sum(1).astype(np.float32) + 0.15 * normal
    # Each of the FINE x FINE points of a pixel takes its share of the rays, so that the pixel gets them all.
    direct, soft, open_sky = (np.zeros(len(f), np.float32) for _ in range(3))
    share = (ys % FINE) * FINE + xs % FINE
    for turn in range(FINE**2):
        mine = np.flatnonzero(share == turn)
        p, n = point[mine], normal[mine]
        for d in key[turn::FINE**2]:
            direct[mine] += (n @ d).clip(0) * (shade.lit(p, d) if picture.shadow else 1) * FINE**2 / len(key)
        for d in sky[turn::FINE**2]:
            falls = (n @ d).clip(0) / d[2] * FINE**2 / len(sky)                 # the rays lie thick by d[2] already
            soft[mine] += falls * shade.lit(p, d)
            open_sky[mine] += falls
    around = (soft / open_sky.clip(1e-3)).clip(0, 1)                            # how much of its sky a point sees
    # The fill, and what the table gives back from below, more the more a face looks down.
    fill = (FILL_LIGHT * (normal @ (FILL / np.linalg.norm(FILL))).clip(0) + 0.16 * (1 - normal[:, 2]) / 2) * (0.3 + 0.7 * around)
    stuff = np.concatenate([o.stuff for o in solids])[f]
    half = np.array(picture.key) / np.linalg.norm(picture.key) + eye
    gleam = (normal @ (half / np.linalg.norm(half))).clip(0) ** 26 * np.array([0.03, 0.05, 0.012])[stuff] * (0.35 + direct)
    grazing = (1 - (normal @ eye).clip(0, 1)) ** 4 * np.array([0.022, 0.0, 0.0])[stuff] * around
    light = KEY_LIGHT * direct + SKY_LIGHT * soft.clip(0, 1.4) + fill
    colors = srgb(ALBEDO[stuff] * light[:, None] + (gleam + grazing)[:, None])

    big = np.zeros((h * FINE, w * FINE, 4), np.float32)
    big[ys, xs, :3], big[ys, xs, 3] = colors, 1
    cover, line = edges(solids, project, near, LINE_PX[s >= LINE_FULL])
    cover = (cover * big[..., 3])[..., None] * 0.8                              # lines stay on the part
    big[..., :3] = big[..., :3] * (1 - cover) + line * cover * big[..., 3:]
    small = big.reshape(h, FINE, w, FINE, 4).mean((1, 3))                       # premultiplied: empty is 0

    table = np.zeros((h, w), np.float32)
    if picture.shadow:
        # As finely as the shadow maps are, then as large as the picture.
        gw, gh = int(w / s / CELL), int(h / s / CELL)
        gx, gy = np.meshgrid((np.arange(gw) + 0.5) * w / gw / s + lo[0], -((np.arange(gh) + 0.5) * h / gh / s + lo[1]) / np.sin(up))
        ground = np.stack([gx.ravel(), gy.ravel(), np.zeros(gw * gh)], 1).astype(np.float32)
        got = KEY_LIGHT * np.mean([shade.lit(ground, d) for d in key], 0) + SKY_LIGHT * np.mean([shade.lit(ground, d) for d in sky], 0)
        table = (SHADOW * (1 - got / (KEY_LIGHT + SKY_LIGHT))).reshape(gh, gw).astype(np.float32)
        table = cv2.resize(cv2.GaussianBlur(table, (0, 0), 0.9), (w, h), interpolation=cv2.INTER_CUBIC)
        table = ((table - 0.035) / 0.965).clip(0)                               # it ends, not far off
    ink = np.zeros((h, w), np.float32)
    if picture.arrow:
        corners_at = project(np.c_[picture.arrow(), np.zeros(len(picture.arrow()))])[:, :2]
        fine = np.zeros((h * FINE, w * FINE), np.uint8)
        cv2.fillPoly(fine, [np.round(corners_at * 16 - 8).astype(np.int32)], 255, cv2.LINE_AA, 4)
        ink = fine.reshape(h, FINE, w, FINE).mean((1, 3)).astype(np.float32) / 255
    under = 1 - small[..., 3]                                                   # how much of the table is seen
    alpha = small[..., 3] + (ink + table * (1 - ink)) * under
    rgb = (small[..., :3] + INK * (ink * under)[..., None]) / alpha[..., None].clip(1e-4)
    out = np.dstack([rgb, alpha * 255]).round().clip(0, 255).astype(np.uint8)
    out[out[..., 3] == 0] = 0
    ys, xs = np.nonzero(out[..., 3] > 3)
    return Image.fromarray(out[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


def render(name: str) -> tuple[str, Image.Image]:
    return name, draw(PICTURES[name])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="PICTURE", help=f"which, of {', '.join(PICTURES)}; all if none is named")
    ap.add_argument("--out", type=Path, help="write them here, not into the site")
    a = ap.parse_args()
    if unknown := set(a.names) - set(PICTURES):
        ap.error(f"no such picture: {', '.join(sorted(unknown))}. There are {', '.join(PICTURES)}")
    names = a.names or list(PICTURES)
    # Those of one height are made together; the largest pictures come first.
    group = {n: g for g in SAME_HEIGHT for n in g}
    todo = [n for n in reversed(PICTURES) if set(group.get(n, [n])) & set(names)]
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")            # for the processes: one picture each, not one matrix
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1), mp_context=get_context("spawn")) as pool:
        made = dict(pool.map(render, todo))
    for name in names:
        im = made[name]
        tallest = max(made[n].height for n in group.get(name, [name]))
        im = im.crop((0, im.height - tallest, im.width, im.height))
        folder = a.out or PICTURES[name].folder
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.webp"
        im.save(path, quality=88, alpha_quality=90, method=6)
        shown = path.resolve()
        print(f'{shown.relative_to(ROOT) if shown.is_relative_to(ROOT) else shown}: width="{im.width}" height="{im.height}", {path.stat().st_size / 1024:.0f} KB')


if __name__ == "__main__":
    main()
