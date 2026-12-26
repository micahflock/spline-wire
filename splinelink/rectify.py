"""Recover the chain's true shape from a photo using only the fixed pin pitch.

Every pin lies on one plane. Given the camera's focal length, each detected
pin defines a ray from the camera, and the plane {X : m . X = 1} cuts those
rays at X_i = ray_i / (m . ray_i). The three numbers in m (the plane's tilt
and distance) are chosen so that consecutive pins come out exactly one pitch
apart. That removes perspective without any reference object in the photo.

If the focal length is unknown it is added as a fourth unknown. That works
for strongly curved chains but is poorly constrained for nearly straight
ones, so prefer the EXIF value.

The link lengths alone can fit two planes. On a gentle arc, pins a tenth of
a millimetre out of place (a real chain's) can make a plane tilted 50 degrees
fit a hair better than the true one, nearly level, and the curve on it is up
to 15 mm off. The fiducials tell the two apart: a circle on a plane tilted
50 degrees looks a third narrower than long. So, given their outlines
(`shapes`), the choice among the fits the solver finds is made by both; the
plane is still one that fits the links alone, and rims_disagree says when even
the best of them is at odds with the outlines.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from splinelink.camera import intrinsics
from splinelink.remarks import MeasureError


@dataclass(frozen=True)
class Rectification:
    # (N, 2) pin positions in mm, origin at the first pin. Axes follow the
    # photo: +x toward the image's right edge, +y toward its top edge.
    pins_mm: np.ndarray
    focal_px: float
    focal_estimated: bool
    tilt_deg: float          # angle between the optical axis and the plane normal
    residual_rms_mm: float   # how far link lengths deviate from the pitch
    residual_max_mm: float
    link_residuals_mm: np.ndarray | None = None   # per link: length minus pitch
    depth_mm: np.ndarray | None = None            # per pin: distance along the optical axis
    distortion_k1: float = 0.0                    # radial distortion solved for (0 unless asked)
    normal: np.ndarray | None = None              # the plane's unit normal in camera axes (x right, y down, z ahead), away from the camera
    shape_misfit: float | None = None             # how far the fiducials' outlines are from what this plane predicts (_shape_misfit); None without them


def min_links(focal_known: bool = True, estimate_distortion: bool = False) -> int:
    """Fewest links rectify_chain accepts: two more than it has unknowns (the
    plane's three, the focal length if unknown, the distortion if asked for),
    so that the fit is over-determined."""
    return 3 + (not focal_known) + estimate_distortion + 2


def rectify_chain(
    points_px: np.ndarray,
    links: list[tuple[int, int]],
    pitch_mm: float,
    image_size: tuple[int, int],
    focal_px: float | None = None,
    estimate_distortion: bool = False,
    shapes: np.ndarray | None = None,
    fit_shapes: bool = False,
) -> Rectification:
    """Place detected pins on the chain plane.

    points_px: (N, 2) pin centers in pixel coordinates.
    links: index pairs of pins known to be exactly one pitch apart.
    estimate_distortion: also solve for residual radial lens distortion k1
    (see experiments/lens_distortion.py for when it helps).
    shapes: (N, 3) outline of each pin's fiducial, an ellipse's (major, minor,
    major axis's angle in degrees, image y down), NaN for a pin without one of
    its own (added by hand). They choose among the planes that fit the links;
    fewer than _MIN_SHAPES of them are ignored. fit_shapes: fit the plane to
    them as well as to the links (rims_disagree).
    """
    points_px = np.asarray(points_px, dtype=float)
    links_arr = np.asarray(links, dtype=int).reshape(-1, 2)
    solve_f = focal_px is None
    n_unknowns = 3 + solve_f + estimate_distortion
    need = min_links(not solve_f, estimate_distortion)
    if len(links_arr) < need:
        raise MeasureError("few_links", f"need at least {need} links to rectify, got {len(links_arr)}",
                           pins=len(points_px))
    if focal_px is not None and not (math.isfinite(focal_px) and focal_px > 0):
        raise ValueError(f"the focal length must be a positive number of pixels, got {focal_px}")

    w, h = image_size
    diag = math.hypot(w, h)
    stretch = _stretch(shapes)
    seen = np.flatnonzero(np.isfinite(stretch[:, 0])) if stretch is not None else np.array([], dtype=int)
    if len(seen) < _MIN_SHAPES:
        stretch = None
    focal_guesses = [focal_px] if focal_px is not None else [0.6 * diag, 0.85 * diag, 1.2 * diag]

    def unpack(p: np.ndarray, f0: float) -> tuple[float, float]:
        f = _focal(f0, p[3]) if solve_f else f0
        k1 = float(np.clip(p[-1], -30.0, 30.0)) / _K1_SCALE if estimate_distortion else 0.0
        return f, k1

    def misfit(p: np.ndarray, f0: float) -> np.ndarray:
        return _shape_misfit(p[:3], _rays(points_px[seen], unpack(p, f0)[0], image_size), stretch[seen])

    best = chosen = None            # the cheapest fit; the one that suits the outlines best too
    for f0 in focal_guesses:
        px_pitch = np.median(np.linalg.norm(
            points_px[links_arr[:, 1]] - points_px[links_arr[:, 0]], axis=1))
        d0 = f0 * pitch_mm / px_pitch   # distance if the photo were straight-on

        def _one_side(p: np.ndarray, f0: float, d0: float) -> bool:
            """Every pin on one side of the camera: a plane only fits as
            well with m and -m, never with pins both in front and behind."""
            f, k1 = unpack(p, f0)
            s = _rays(points_px, f, image_size, k1) @ (p[:3] / d0)
            return bool(np.all(np.isfinite(s)) and (np.all(s > 0) or np.all(s < 0)))

        def residuals(p: np.ndarray, f0=f0, d0=d0) -> np.ndarray:
            m = p[:3] / d0
            f, k1 = unpack(p, f0)
            X = _lift(m, _rays(points_px, f, image_size, k1))
            off = np.linalg.norm(X[links_arr[:, 1]] - X[links_arr[:, 0]], axis=1) - pitch_mm
            if stretch is None or not fit_shapes:
                return off
            return np.r_[off / (_LINK_SIGMA * pitch_mm), misfit(p, f0) / _SHAPE_SIGMA]

        for q0 in _plane_starts():
            p0 = np.r_[q0, [0.0] * (n_unknowns - 3)]
            try:
                sol = least_squares(residuals, p0, method="lm", max_nfev=400)
            except ValueError:
                continue
            if not _one_side(sol.x, f0, d0):
                continue        # a plane through the camera: some pins in front of it, some behind
            if best is None or sol.cost < best[0].cost:
                best = (sol, f0, d0)
            if stretch is not None and not fit_shapes:
                score = _score(sol.cost, len(links_arr), pitch_mm, float(np.linalg.norm(misfit(sol.x, f0))))
                if chosen is None or score < chosen[1]:
                    chosen = ((sol, f0, d0), score)

    if best is None:
        raise MeasureError("no_plane", "could not fit a plane through the pins; check the detections and the focal length")
    if chosen is not None:
        sol, f0, _ = best
        if chosen[1] < _score(sol.cost, len(links_arr), pitch_mm, float(np.linalg.norm(misfit(sol.x, f0)))) - 1.0:
            best = chosen[0]
    sol, f0, d0 = best
    m = sol.x[:3] / d0
    f, k1 = unpack(sol.x, f0)
    X = _lift(m, _rays(points_px, f, image_size, k1))
    if np.any(X[:, 2] <= 0):   # m and -m fit equally; keep the plane in front of the camera
        m, X = -m, -X

    n = m / np.linalg.norm(m)                  # plane normal, pointing away from camera
    e1 = np.array([1.0, 0.0, 0.0]) - n[0] * n  # image +x, projected into the plane
    if np.linalg.norm(e1) < 1e-9:              # the plane's normal along x: image +y instead
        e1 = np.array([0.0, 1.0, 0.0]) - n[1] * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(-n, e1)                      # image "up", projected into the plane
    pins = np.c_[X @ e1, X @ e2]
    pins -= pins[0]

    res = np.linalg.norm(pins[links_arr[:, 1]] - pins[links_arr[:, 0]], axis=1) - pitch_mm
    return Rectification(
        pins_mm=pins,
        focal_px=float(f),
        focal_estimated=focal_px is None,
        tilt_deg=float(math.degrees(math.acos(min(1.0, abs(n[2]))))),
        residual_rms_mm=float(np.sqrt(np.mean(res ** 2))),
        residual_max_mm=float(np.max(np.abs(res))),
        link_residuals_mm=res,
        depth_mm=X[:, 2].copy(),
        distortion_k1=k1,
        normal=n,
        shape_misfit=None if stretch is None else float(np.linalg.norm(misfit(sol.x, f0))),
    )


# What the fiducials' outlines are worth, as a natural logarithm of the axis
# ratio (0.07: 7%), and the links as a share of the pitch. Rims read from their
# hole look too narrow at a tilt: by 0.01 at 15 degrees and 0.04 to 0.08 at 40
# in renders (a relief of 0.1), but by 0.14 at 21 degrees on a real print
# (experiments/live_view/data/wood-table-iphone.png: a relief of 0.35). The
# planes to be told apart differ by 0.15 to 0.7. A real chain's pins are about
# 0.1 mm from where its pitch puts them.
_RELIEF = 0.5
_SHAPE_SIGMA = 0.07
_LINK_SIGMA = 0.008
_LINK_FLOOR = 0.0015    # links are never trusted to better than this share of the pitch
_MIN_SHAPES = 3
# rims_disagree: outlines further than this from the plane's (the error of
# good photos, above, stays below it), and a curve that would move by this
# share of the pitch.
_SHAPE_LIMIT = 0.12
_MOVED = 0.06


def _score(cost: float, n_links: int, pitch_mm: float, misfit: float) -> float:
    """Minus twice the log likelihood of a plane, but for a constant: the links
    with an error of unknown size (so an exact chain's links decide alone, and
    a loose one's hardly), the outlines with theirs. Lower is better."""
    return (n_links * math.log(2.0 * cost / n_links / pitch_mm ** 2 + _LINK_FLOOR ** 2)
            + (misfit / _SHAPE_SIGMA) ** 2)


def rims_disagree(
    rect: Rectification,
    points_px: np.ndarray,
    links: list[tuple[int, int]],
    pitch_mm: float,
    image_size: tuple[int, int],
    shapes: np.ndarray | None,
) -> float | None:
    """How far (mm) the pins would move on the plane that suits the links and
    the fiducials' outlines together, if that is enough to matter and the
    outlines are clearly at odds with rect's plane; else None.

    Seldom: a short or gentle chain seen at a slant, whose links leave the tilt
    loose. Outlines at odds are not enough on their own: a straight chain's
    links say nothing of the plane's turn about the chain, nor does its curve
    depend on it.
    """
    if rect.shape_misfit is None or rect.shape_misfit <= _SHAPE_LIMIT:
        return None
    try:
        both = rectify_chain(points_px, links, pitch_mm, image_size, rect.focal_px, shapes=shapes, fit_shapes=True)
    except ValueError:
        return None
    moved = _moved(rect.pins_mm, both.pins_mm)
    return moved if moved > _MOVED * pitch_mm else None


def _moved(a: np.ndarray, b: np.ndarray) -> float:
    """The furthest any point of a is from b's after the best rigid fit
    (turned and shifted, not mirrored)."""
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    turn = math.atan2(float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])), float(np.sum(a * b)))
    c, s = math.cos(turn), math.sin(turn)
    return float(np.max(np.linalg.norm(a @ np.array([[c, s], [-s, c]]) - b, axis=1)))


def _stretch(shapes: np.ndarray | None) -> np.ndarray | None:
    """Each outline as a vector: ln(major / minor) long, at twice the major
    axis's angle. A circle is 0 whatever its angle, and errors in it are alike
    in every direction, so vectors can be averaged where angles can't."""
    if shapes is None:
        return None
    major, minor, angle = np.asarray(shapes, dtype=float).reshape(-1, 3).T
    with np.errstate(invalid="ignore", divide="ignore"):
        size = np.log(major / minor)
    size[~np.isfinite(size)] = np.nan
    twice = np.radians(2.0 * angle)
    return np.c_[size * np.cos(twice), size * np.sin(twice)]


def _shape_misfit(m: np.ndarray, rays: np.ndarray, stretch: np.ndarray) -> np.ndarray:
    """What the outlines have beyond those of circles on the plane of normal m
    seen along the pins' rays (as _stretch's vectors): the median over the
    pins, so that a few spoiled by glare don't count.

    An outline may be narrower than its circle is seen, since a fiducial has
    relief: a rim's inner wall, or a recess, covers the far side of what lies
    in it, by its depth times the tangent of the angle it is seen at. How deep
    is not known, so anything from flat to _RELIEF is no misfit."""
    n = m / np.linalg.norm(m)
    flat, deep = (np.median(stretch - _seen_circles(n, rays, relief), axis=0) for relief in (0.0, _RELIEF))
    step = flat - deep
    part = float(np.clip(flat @ step / max(float(step @ step), 1e-12), 0.0, 1.0))
    return flat - part * step


def _seen_circles(n: np.ndarray, rays: np.ndarray, relief: float) -> np.ndarray:
    """How small circles on the plane of unit normal n look along each ray, as
    _stretch's vectors, with the far side covered by `relief` (a depth as a
    share of the circle's diameter) times the tangent of the viewing angle.

    An image point p = (x, y) = X / Z moves by (dX - p dZ) / Z, so a circle in
    the plane becomes the ellipse of the matrix A (I - n n') A' with
    A = [I | -p]: its axes are the square roots of the eigenvalues, along the
    eigenvectors. It depends on where the pin is in the photo, not only on the
    tilt. The direction the relief narrows, along the ray, has A n for its
    image too, so it only adds to the n n' term."""
    x, y = rays[:, 0], rays[:, 1]
    cos = np.minimum(np.abs(n[0] * x + n[1] * y + n[2]) / np.sqrt(1.0 + x * x + y * y), 1.0)
    tan = np.maximum(np.sqrt(1.0 - cos * cos) / np.maximum(cos, 1e-9), 1e-9)
    left = np.maximum(1.0 - relief * tan, 0.25)
    k = 1.0 + (1.0 - left * left) / (tan * tan)
    ax, ay = n[0] - x * n[2], n[1] - y * n[2]
    xx, yy, xy = 1.0 + x * x - k * ax * ax, 1.0 + y * y - k * ay * ay, x * y - k * ax * ay
    half, mean = (xx - yy) / 2, (xx + yy) / 2
    spread = np.maximum(np.hypot(half, xy), 1e-12)
    size = 0.5 * np.log((mean + spread) / np.maximum(mean - spread, 1e-12))
    return np.c_[size * half / spread, size * xy / spread]


_K1_SCALE = 100.0    # solver works on 100 * k1, which is of order 1


def _focal(f0: float, log_ratio: float) -> float:
    # Keep the focal-length search within a plausible range for phone cameras.
    return f0 * math.exp(float(np.clip(log_ratio, -1.0, 1.0)))


def _rays(points_px: np.ndarray, focal_px: float, image_size: tuple[int, int], k1: float = 0.0) -> np.ndarray:
    """Viewing rays (z = 1) of pixels; k1 undoes radial distortion,
    x_ideal = x_image * (1 + k1 r^2) with r in focal lengths."""
    K = intrinsics(focal_px, image_size)
    xy = (points_px - K[:2, 2]) / focal_px
    if k1:
        xy = xy * (1.0 + k1 * np.sum(xy ** 2, axis=1, keepdims=True))
    return np.c_[xy, np.ones(len(points_px))]


def _lift(m: np.ndarray, rays: np.ndarray) -> np.ndarray:
    return rays / (rays @ m)[:, None]


def _plane_starts() -> list[np.ndarray]:
    """Initial plane orientations: straight-on plus tilts in 8 directions.

    Several starts matter: from a single straight-on start the solver can
    settle in a wrong local minimum for circular-arc chains.
    """
    starts = [np.array([0.0, 0.0, 1.0])]
    for tilt in (20.0, 40.0, 60.0):
        t = math.radians(tilt)
        for k in range(8):
            a = k * math.pi / 4
            starts.append(np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)]))
    return starts
