"""Synthetic chain poses and photos with exactly known geometry.

Used by the tests and by `splinelink synth` to exercise the pipeline
without hardware.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from splinelink.camera import (
    EXIF_IFD,
    TAG_FOCAL_LENGTH_35MM,
    Camera,
    apply_homography,
    focal_px_from_35mm,
    look_at_plane,
)
from splinelink.chain import ChainSpec, pins_from_turns
from splinelink.detect import Fiducial

TRUTH_SCHEMA = "splinelink/truth@1"

TABLE_GRAY = 205
Rgb = tuple[float, float, float]
# A colour photo's noise per channel (R, G, B), gray levels: a phone's white
# balance under indoor light multiplies blue by about 2 and red by about 1.4
# over green (experiments/colour_channel/render_still.py).
SNAP_RGB_NOISE = (4.0, 3.0, 6.0)
LINK_GRAY = 45
RING_GRAY = 235


def _shades(spec: ChainSpec) -> tuple[int, int]:
    """(link gray, fiducial gray): dark links with light fiducials, or the
    other way round for a chain with fiducial_shade "dark"."""
    return (LINK_GRAY, RING_GRAY) if spec.fiducial_shade == "light" else (RING_GRAY, LINK_GRAY)


def s_curve_pins(spec: ChainSpec, bend_deg: float = 14.0) -> np.ndarray:
    """Chain bent one way for its first half and the other way for the rest."""
    n_turns = spec.n_pins - 2
    half = n_turns // 2
    turns = np.radians(np.r_[np.full(half, bend_deg), np.full(n_turns - half, -bend_deg)])
    return pins_from_turns(spec.pitch_mm, turns)


def circle_wrap_pins(spec: ChainSpec, radius_mm: float, concave: bool = False) -> np.ndarray:
    """Pins of a chain touching a circle of radius_mm centered at the origin.

    Convex (wrapped around a disc): each link's inner edge is tangent to the
    circle at the link's midpoint. Concave (pressed into a circular hollow):
    each pin's rounded end touches the circle. A chain with round contact
    touches with the sleeve about each pin either way.
    """
    p, w = spec.pitch_mm, spec.half_width_mm
    if concave:
        pin_radius = radius_mm - w
    else:
        pin_radius = radius_mm + w if spec.contact == "round" else math.hypot(radius_mm + w, p / 2)
    step = 2 * math.asin(p / (2 * pin_radius))
    angles = -step * (spec.n_pins - 1) / 2 + step * np.arange(spec.n_pins)
    return pin_radius * np.c_[np.cos(angles), np.sin(angles)]


# The snap-fit chain's relief, mm below the top of its rims (the link
# 3DP_Link_Ver_MF, 2026-11-17; numbers from experiments/snap_link_geometry.py).
# Each pin hangs from a head, a cone that narrows downwards 16.7 degrees from
# vertical: the rim's full width at the rim's foot, 3.15 mm radius at the
# head's foot. Under the head the next link's sleeve, its outside a zigzag
# between its widest (the chain's half width) and 0.71 mm less, reaches down
# to the table.
SNAP_TABLE_MM = 13.05
SNAP_RIM_MM = 0.4
SNAP_HEAD_FOOT_MM = 4.55
SNAP_HEAD_SLOPE = 0.3            # radius lost per mm down (tan 16.7 degrees)
SNAP_PIN_MM = 3.0                # the pin's radius below the head (the first pin has no sleeve)
SNAP_ARM_MM = 5.0                # arm width
# The sleeve's outside: (depth, how much narrower than its widest).
SNAP_SLEEVE_PROFILE = ((5.07, 0.71), (5.95, 0.0), (8.40, 0.71), (10.9, 0.0), (12.6, 0.0), (13.05, 0.11))
SNAP_SLEEVE_MM = SNAP_SLEEVE_PROFILE[0][0]     # the sleeve tops


def render_snap_photo(
    pins_mm: np.ndarray,
    spec: ChainSpec,
    camera: Camera,
    rng: np.random.Generator | None = None,
    table_gray: int | Rgb = TABLE_GRAY,
    noise_gray: float | Rgb = 3.0,
    blur_px: float = 0.7,
    supersample: int = 3,
    texture_px_per_mm: float = 20.0,
    link_gray: int | Rgb | None = None,
    rim_gray: int | Rgb | None = None,
) -> np.ndarray:
    """Grayscale photo of the snap-fit chain (contact: round), with its relief.

    Unlike the flat chains, this one stands 13 mm tall with its rims on top.
    The rim is as wide as the head it sits on, which narrows downwards, and
    the sleeves are 5 mm below the rims, so straight down the camera sees
    the table right next to a rim, and a tilted camera sees the near side
    of the head, the sleeves and the table shifted against the rims. The
    chain is drawn as a stack of flat slices, deepest first, each put where
    the camera sees it on the rim plane (z = 0, where pins_mm are): sleeves
    and arms, the heads, then the white rims with their 0.4 mm walls.
    The chain starts with the start link, whose pin is a plain column as
    wide as its rim down to the table, and ends with the end pin, a lone
    pin and head in the last link's sleeve (3DP_Link_Ver_MF_deskew.step).

    link_gray and rim_gray override the chain's shades (_shades). Given as
    (R, G, B), any of the table, link, rim or noise makes a colour photo,
    H x W x 3: each channel drawn as the gray one is, with its own noise
    (a coloured chain, for the colour channel the pipeline reads, ChainSpec
    gray_channel).
    """
    rng = rng or np.random.default_rng(0)
    link_default, rim_default = _shades(spec)
    link_gray = link_default if link_gray is None else link_gray
    rim_gray = rim_default if rim_gray is None else rim_gray
    rgb = any(np.ndim(v) for v in (table_gray, noise_gray, link_gray, rim_gray))
    if rgb:
        table_gray, noise_gray, link_gray, rim_gray = (
            np.broadcast_to(np.asarray(v, np.float32), (3,)).copy() for v in (table_gray, noise_gray, link_gray, rim_gray))
    tau = texture_px_per_mm
    w, h = camera.image_size
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    seen = apply_homography(np.linalg.inv(camera.plane_homography), corners)
    reach = spec.half_width_mm + SNAP_TABLE_MM * 1.5 + 5.0
    x0, y0 = np.maximum(pins_mm.min(axis=0) - reach, seen.min(axis=0))
    x1, y1 = np.minimum(pins_mm.max(axis=0) + reach, seen.max(axis=0))
    tex_w, tex_h = int(math.ceil((x1 - x0) * tau)) + 1, int(math.ceil((y1 - y0) * tau)) + 1
    T = np.array([[1 / tau, 0, x0], [0, -1 / tau, y1], [0, 0, 1]])
    shift = 4
    scale = 1 << shift

    def to_tex(p: np.ndarray) -> tuple[int, int]:
        return (int(round((p[0] - x0) * tau * scale)), int(round((y1 - p[1]) * tau * scale)))

    def disc(img, p, radius_mm):
        cv2.circle(img, to_tex(p), int(round(radius_mm * tau * scale)), 255, -1, cv2.LINE_AA, shift)

    def arms(img):
        for a, b in zip(pins_mm[:-1], pins_mm[1:]):
            cv2.line(img, to_tex(a), to_tex(b), 255, int(round(SNAP_ARM_MM * tau)), cv2.LINE_AA, shift)

    blank = np.zeros((tex_h, tex_w), np.uint8)
    sleeve_d, sleeve_dr = np.array(SNAP_SLEEVE_PROFILE).T

    def link_slice(depth_mm: float) -> np.ndarray:
        """What of the chain is cut by the plane depth_mm below the rims' top."""
        mask = blank.copy()
        arms(mask)
        if depth_mm >= SNAP_SLEEVE_MM:
            sleeve = spec.half_width_mm - float(np.interp(depth_mm, sleeve_d, sleeve_dr))
        head = spec.fiducial_mm / 2 - SNAP_HEAD_SLOPE * (depth_mm - SNAP_RIM_MM)
        for k, p in enumerate(pins_mm):
            if k == 0:                                  # the start link: a plain column as wide as the rim, to the table
                disc(mask, p, spec.fiducial_mm / 2)
            elif depth_mm <= SNAP_HEAD_FOOT_MM:
                disc(mask, p, head)
            elif depth_mm >= SNAP_SLEEVE_MM:            # every other pin sits in the next link's sleeve (the last: the end pin)
                disc(mask, p, sleeve)
            else:
                disc(mask, p, SNAP_PIN_MM)
        return mask

    rim = blank.copy()
    for p in pins_mm:
        disc(rim, p, spec.fiducial_mm / 2)
        cv2.circle(rim, to_tex(p), int(round(spec.ring_inner_mm / 2 * tau * scale)), 0, -1, cv2.LINE_AA, shift)

    def lowered(mask, depth_mm):
        """The slice as the camera sees it on the rim plane from depth_mm below."""
        if depth_mm == 0:
            return mask
        below = camera.K @ np.c_[camera.R[:, 0], camera.R[:, 1], camera.t - depth_mm * camera.R[:, 2]]
        M = np.linalg.inv(T) @ np.linalg.inv(camera.plane_homography) @ below @ T
        return cv2.warpPerspective(mask, M, (tex_w, tex_h), flags=cv2.INTER_LINEAR)

    if rgb:
        tex = np.empty((tex_h, tex_w, 3), np.float32)
        tex[:] = table_gray
    else:
        tex = np.full((tex_h, tex_w), float(table_gray), np.float32)
    depths = np.r_[np.arange(SNAP_TABLE_MM, SNAP_HEAD_FOOT_MM, -0.5), np.arange(SNAP_HEAD_FOOT_MM, SNAP_RIM_MM - 1e-9, -0.25)]
    slices = [(link_slice(float(d)), float(d), link_gray) for d in depths]
    slices += [(rim, d, rim_gray) for d in (SNAP_RIM_MM, SNAP_RIM_MM / 2, 0.0)]
    for mask, depth, gray in slices:
        a = lowered(mask, float(depth)).astype(np.float32) / 255.0
        if rgb:
            a = a[..., None]
        tex = tex * (1 - a) + gray * a

    ss = supersample
    S = np.array([[ss, 0, (ss - 1) / 2], [0, ss, (ss - 1) / 2], [0, 0, 1]])
    hi = cv2.warpPerspective(
        np.clip(tex, 0, 255).astype(np.uint8), S @ camera.plane_homography @ T, (w * ss, h * ss),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
        borderValue=tuple(int(v) for v in table_gray) if rgb else int(table_gray),
    )
    img = cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA).astype(np.float64)
    if blur_px > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_px)
    img += rng.normal(0.0, noise_gray if not rgb else noise_gray.astype(np.float64), img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def render_photo(
    pins_mm: np.ndarray,
    spec: ChainSpec,
    camera: Camera,
    rng: np.random.Generator | None = None,
    noise_gray: float = 3.0,
    blur_px: float = 0.7,
    supersample: int = 3,
    texture_px_per_mm: float = 20.0,
) -> np.ndarray:
    """Grayscale photo of the chain lying on a table, seen by `camera`.

    Link bodies are dark with light dot or ring fiducials over each pin. The chain
    is drawn flat on the plane at high resolution, warped through the
    camera, then downsampled, blurred and given sensor noise.
    """
    rng = rng or np.random.default_rng(0)
    tau = texture_px_per_mm
    margin = spec.half_width_mm + 5.0
    x0, y0 = pins_mm.min(axis=0) - margin
    x1, y1 = pins_mm.max(axis=0) + margin
    tex_w, tex_h = int(math.ceil((x1 - x0) * tau)) + 1, int(math.ceil((y1 - y0) * tau)) + 1
    link_gray, fid_gray = _shades(spec)
    tex = np.full((tex_h, tex_w), TABLE_GRAY, np.uint8)

    shift = 4
    scale = 1 << shift

    def to_tex(p: np.ndarray) -> tuple[int, int]:
        return (int(round((p[0] - x0) * tau * scale)), int(round((y1 - p[1]) * tau * scale)))

    link_thickness = max(1, int(round(2 * spec.half_width_mm * tau)))
    for a, b in zip(pins_mm[:-1], pins_mm[1:]):
        cv2.line(tex, to_tex(a), to_tex(b), link_gray, link_thickness, cv2.LINE_AA, shift)
    for p in pins_mm:
        c = to_tex(p)
        cv2.circle(tex, c, int(round(spec.fiducial_mm / 2 * tau * scale)), fid_gray, -1, cv2.LINE_AA, shift)
        if spec.fiducial == "ring":
            cv2.circle(tex, c, int(round(spec.ring_inner_mm / 2 * tau * scale)), link_gray, -1, cv2.LINE_AA, shift)

    # texture pixel -> plane mm -> image pixel (supersampled grid)
    T = np.array([[1 / tau, 0, x0], [0, -1 / tau, y1], [0, 0, 1]])
    ss = supersample
    S = np.array([[ss, 0, (ss - 1) / 2], [0, ss, (ss - 1) / 2], [0, 0, 1]])
    w, h = camera.image_size
    hi = cv2.warpPerspective(
        tex, S @ camera.plane_homography @ T, (w * ss, h * ss),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=TABLE_GRAY,
    )
    img = cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA).astype(np.float64)
    if blur_px > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_px)
    img += rng.normal(0.0, noise_gray, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def seen_fiducials(pins_mm: np.ndarray, spec: ChainSpec, cam: Camera, relief: float = 0.0) -> list[Fiducial]:
    """What a perfect detector finds in a photo of the pins, with no photo
    rendered: each fiducial's outline as the camera sees it. relief: the depth
    of a rim's inner wall as a share of its diameter, which covers part of the
    hole on the side away from the camera."""
    eye = -cam.R.T @ cam.t
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    circle = spec.fiducial_mm / 2 * np.c_[np.cos(angles), np.sin(angles)]
    found = []
    for center, pin in zip(cam.project(pins_mm), pins_mm):
        away = pin - eye[:2]                        # the line of sight along the plane; its length over the height is a tangent
        along = away / max(float(np.hypot(*away)), 1e-9)
        covered = relief * float(np.hypot(*away)) / abs(float(eye[2]))
        outline = circle - covered * np.outer(circle @ along, along)
        _, axes, angle = cv2.fitEllipseDirect((cam.project(pin + outline) - center).astype(np.float32))
        found.append(Fiducial(
            center_px=(float(center[0]), float(center[1])), outer_axes_px=(float(max(axes)), float(min(axes))),
            inner_axes_px=(0.0, 0.0), angle_deg=float(angle) + (90.0 if axes[1] > axes[0] else 0.0),
            contrast=150.0, polarity=1, surround=60.0))
    return found


def write_synthetic_photo(
    path: Path,
    pins_mm: np.ndarray,
    spec: ChainSpec,
    image_size: tuple[int, int],
    focal_35mm: float = 26.0,
    distance_mm: float = 200.0,
    tilt_deg: float = 25.0,
    seed: int = 0,
    colours: dict[str, Rgb] | None = None,
) -> None:
    """Render a tilted phone photo of the chain and save it with EXIF focal length.

    colours: a colour photo of the snap-fit chain instead, from any of "rim",
    "link" and "table" as (R, G, B) (render_snap_photo; the rest as the gray
    photo has them), with each channel's noise as a phone's under indoor
    light (SNAP_RGB_NOISE)."""
    focal = focal_px_from_35mm(focal_35mm, image_size)
    cam = look_at_plane(focal, image_size, distance_mm, tilt_deg=tilt_deg,
                        tilt_direction_deg=35.0, roll_deg=10.0, target_mm=tuple(pins_mm.mean(axis=0)))
    rng = np.random.default_rng(seed)
    if colours:
        if spec.contact != "round":
            raise ValueError("colours are drawn for the snap-fit chain only (contact: round)")
        link, rim = _shades(spec)
        img = render_snap_photo(pins_mm, spec, cam, rng=rng, table_gray=colours.get("table", (TABLE_GRAY,) * 3),
                                link_gray=colours.get("link", (link,) * 3), rim_gray=colours.get("rim", (rim,) * 3),
                                noise_gray=SNAP_RGB_NOISE)
    else:
        render = render_snap_photo if spec.contact == "round" else render_photo
        img = render(pins_mm, spec, cam, rng=rng)
    save_photo(path, img, focal_35mm)


def save_photo(path: Path, image: np.ndarray, focal_35mm: float, quality: int = 92) -> None:
    """Save as JPEG with the 35 mm-equivalent focal length in EXIF, like a phone."""
    exif = Image.Exif()
    exif.get_ifd(EXIF_IFD)[TAG_FOCAL_LENGTH_35MM] = int(round(focal_35mm))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path, quality=quality, exif=exif)


def write_truth(path: Path, pins_mm: np.ndarray) -> None:
    doc = {"schema": TRUTH_SCHEMA, "units": "mm",
           "pin_points": [[round(float(x), 6), round(float(y), 6)] for x, y in pins_mm]}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
