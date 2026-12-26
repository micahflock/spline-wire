"""Photo in, curve points out."""
from __future__ import annotations

import io
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

from splinelink.camera import focal_px_from_exif
from splinelink.chain import ChainSpec
from splinelink.contact import Side, contact_points, object_sign, side_name, sign_from_photo_point
from splinelink.detect import THIN_RING, Fiducial, detect_fiducials
from splinelink.edits import Edits, ManualPin, add_pins, pin_to_pitch, remove_detections
from splinelink.order import ChainOrder, order_chain
from splinelink.rectify import Rectification, min_links, rectify_chain, rims_disagree

register_heif_opener()          # HEIC/HEIF, the iPhone default photo format

# How many times pins that turn out not to belong on the chain are dropped
# and the chain solved again.
_MISFIT_ROUNDS = 4

# More detections than this is a busy background (woven fabric, terrazzo,
# print seen close up), where look-alikes can pass for the chain: none of
# the 167 benchmark photos has more than 510; the video frame study's 12 MP
# photos of fabric have 900 to 1,500 (detection refines no more than 1,500
# candidates). Ordering starts fewer walks from about here on too
# (order._MAX_STARTS).
_BUSY = 600


@dataclass(frozen=True)
class Measurement:
    fiducials: list[Fiducial]            # every fiducial detected in the photo, as edited by hand
    order: ChainOrder
    rectification: Rectification
    object_side: Side            # inside or outside of the chain's bend
    contacts_mm: np.ndarray      # points on the target curve, in chain order
    warnings: list[str]          # things that may make the measurement wrong: check them
    manual: list[ManualPin] = field(default_factory=list)   # pins a person added
    object_sign: int = 1         # the object's side of the pin line: +1 left, -1 right (y-up, chain order)
    side_px: tuple[float, float] | None = None   # the photo point that picked the side, if one did
    notes: list[str] = field(default_factory=list)   # for information only, e.g. look-alikes left out

    @property
    def pins_mm(self) -> np.ndarray:
        return self.rectification.pins_mm

    @property
    def pins_px(self) -> np.ndarray:
        return np.array([self.fiducials[i].center_px for i in self.order.indices])

    def to_photo_px(self, points_mm: np.ndarray) -> np.ndarray:
        """Where points on the chain plane (mm) fall in the photo, for drawing.

        The plane maps to the photo by a homography, fitted to the pins. A
        nearly straight chain leaves it undetermined across the chain; then
        each point is placed by its nearest link's scale and direction instead.
        """
        pts = np.asarray(points_mm, dtype=float)
        mm, px = self.pins_mm, self.pins_px
        spread = np.linalg.svd(mm - mm.mean(axis=0), compute_uv=False)
        if len(mm) >= 5 and spread[1] > 0.1 * spread[0]:
            H, _ = cv2.findHomography(mm, px, 0)
            if H is not None and np.abs(_apply(H, mm) - px).max() < 3.0:
                return _apply(H, pts)
        a_mm, a_px = mm[:-1], px[:-1]
        d_mm, d_px = mm[1:] - a_mm, px[1:] - a_px
        len2 = np.maximum(np.sum(d_mm ** 2, axis=1), 1e-12)
        out = np.empty_like(pts)
        for j, p in enumerate(pts):
            t = np.clip(np.sum((p - a_mm) * d_mm, axis=1) / len2, 0.0, 1.0)
            k = int(np.argmin(np.linalg.norm(a_mm + t[:, None] * d_mm - p, axis=1)))
            r = p - a_mm[k]
            along = float(np.dot(r, d_mm[k])) / len2[k]
            left = float(d_mm[k, 0] * r[1] - d_mm[k, 1] * r[0]) / len2[k]
            # mm runs y-up and the photo y-down: mm's left normal is (v, -u) of a photo direction (u, v)
            out[j] = a_px[k] + along * d_px[k] + left * np.array([d_px[k, 1], -d_px[k, 0]])
        return out


def load_photo(path: Path, channel: str = "luma") -> tuple[np.ndarray, float | None]:
    """Grayscale pixels (upright per EXIF orientation) and EXIF focal length in px.

    channel: what of the colour becomes the gray (ChainSpec gray_channel):
    "luma", Pillow's convert("L"), or "r", "g" or "b" alone (gray_from_image).
    Rotating to upright keeps the image diagonal, so the focal length holds.
    Raises ValueError, with a message for the person, if the file is not a
    photo or is damaged.
    """
    return _load(path, Path(path).name, channel)


def load_photo_bytes(data: bytes, name: str, channel: str = "luma") -> tuple[np.ndarray, float | None]:
    """load_photo for a photo held in memory (PhotoSession.open).
    name is only used in messages."""
    return _load(io.BytesIO(data), name, channel)


def gray_from_image(im: Image.Image, channel: str = "luma") -> np.ndarray:
    """The gray image detection reads: Pillow's luma, L = (19595 R + 38470 G
    + 7471 B + 0x8000) >> 16, or one of the R, G, B channels as they are
    (a gray photo's channels are its gray). web/src/pipeline/decode.ts does
    the same in the browser."""
    if channel == "luma":
        return np.asarray(im.convert("L"))
    if channel not in ("r", "g", "b"):
        raise ValueError(f"gray_channel must be one of ('luma', 'r', 'g', 'b'), got {channel!r}")
    rgb = im if im.mode == "RGB" else im.convert("RGB")
    return np.asarray(rgb.getchannel("RGB".index(channel.upper())))


def _load(source, name: str, channel: str = "luma") -> tuple[np.ndarray, float | None]:
    try:
        with Image.open(source) as im:
            focal = focal_px_from_exif(im)
            upright = ImageOps.exif_transpose(im)
            return gray_from_image(upright, channel), focal
    except FileNotFoundError:
        raise
    except UnidentifiedImageError:
        raise ValueError(f"{name} is not a photo this program can read "
                         "(JPEG, HEIC, PNG, TIFF, BMP or WebP)") from None
    except OSError as err:              # a file cut short in transfer, or damaged
        raise ValueError(f"could not read the photo {name}: {err}") from None


def measure(
    image: np.ndarray,
    spec: ChainSpec,
    focal_px: float | None,
    side: Side | tuple[float, float] = "inside",
    edits: Edits | None = None,
    detected: list[Fiducial] | None = None,
) -> Measurement:
    """Measure the chain in a photo.

    side: where the object touched the chain: "inside" or "outside" of its
    bend, or a point (x, y) in photo pixels on the object's side of the chain.

    edits: pins a person removed or added by hand, see splinelink.edits.
    detected: this photo's fiducials if already found (detection is the slow
    part, and does not change when only the edits do).
    """
    warnings: list[str] = []
    notes: list[str] = []
    fiducials = list(detected) if detected is not None else detect_fiducials(image, spec)
    manual: list[ManualPin] = []
    if edits:
        fiducials = remove_detections(fiducials, edits)
        chain = _order(fiducials, spec, set()).indices if _can_order(fiducials) else []
        fiducials, manual = add_pins(image, fiducials, spec, edits, chain)
    if len(fiducials) < 3:
        raise ValueError(f"found {len(fiducials)} fiducials; need the whole chain in view")
    keep = {mp.fiducial for mp in manual}
    by_click = {mp.fiducial for mp in manual if not mp.snapped}      # no fiducial under the click

    busy = (f"the background has {len(fiducials)} dot-like spots (fabric, terrazzo, print?) that can pass "
            "for pins: lay the chain on a plain surface" if len(fiducials) > _BUSY else "")
    h, w = image.shape[:2]
    centers = np.array([r.center_px for r in fiducials])
    # An added pin's outline is its neighbours', not its own (edits.add_pins).
    shapes = np.array([(np.nan,) * 3 if i in keep else (*f.outer_axes_px, f.angle_deg)
                       for i, f in enumerate(fiducials)])
    excluded: set[int] = set()
    for attempt in range(_MISFIT_ROUNDS + 1):
        order = _order(fiducials, spec, excluded)
        # Fit the plane from links between pins that were measured, not clicked.
        links = _measured_links(order, by_click)
        need = min_links(focal_known=focal_px is not None)
        if len(links) < need:
            raise ValueError(
                f"found {len(order.indices)} pins in a row, joined by {len(links)} links; taking the "
                f"perspective out needs at least {need} links ({need + 1} pins)"
                + ("" if focal_px is not None else " when the focal length is unknown")
                + ". Is the whole chain in the photo?" + (f" Also, {busy}." if busy else ""))
        rect = rectify_chain(centers[order.indices], links, spec.pitch_mm, (w, h), focal_px, shapes=shapes[order.indices])
        if attempt == _MISFIT_ROUNDS:
            break                       # solved without the last misfits; stop looking for more
        misfits = _misfits(fiducials, replace(order, links=links), rect, spec, keep)
        if not misfits:
            break
        excluded |= misfits
    # Not with an estimated focal length, which has a warning of its own.
    tilt_unsure = focal_px is not None and rims_disagree(
        rect, centers[order.indices], links, spec.pitch_mm, (w, h), shapes[order.indices])
    free = [k for k, i in enumerate(order.indices) if i in by_click]
    if free:
        rect = _settle_clicked_pins(rect, order, free, spec)
    n_on_chain = len(order.indices)
    left_out = [mp for mp in manual if mp.fiducial in order.rejected]
    by_hand = [mp for mp in manual if not mp.snapped and mp not in left_out]
    skipped = len(order.rejected) - len(left_out)
    if skipped:
        # Normal on a busy or dotted background, and the pins on the chain are
        # checked by the warnings below, so this is not one.
        notes.append(f"ignored {skipped} look-alike detection(s) not on the chain")
    if left_out:
        warnings.append(f"{len(left_out)} pin(s) you added were left out: each must be about one pitch "
                        "from the pins next to it, in line with the chain")
    if by_hand:
        warnings.append(f"{len(by_hand)} pin(s) you added have no fiducial to snap to: placed by your click, "
                        "then fitted to the link lengths around them")
    if order.gaps:
        warnings.append(f"{len(order.gaps)} pin(s) not detected; the curve bridges those gaps")
    expected = spec.n_pins - len(order.gaps)
    beyond = _past_the_ends(fiducials, order, rect.pins_mm, spec,
                            set(order.rejected) - {mp.fiducial for mp in left_out})
    if beyond and n_on_chain == expected:
        warnings.append(
            f"the chain seems to go on past its end ({beyond} more pin(s) about one pitch on); "
            f"is the pin count ({spec.n_pins}) right?"
        )
    if n_on_chain != expected:
        warnings.append(
            f"found {n_on_chain} pins on the chain, which is set to have {spec.n_pins}"
            + (f" ({len(order.gaps)} more missed in between)" if order.gaps else "")
            + "; is the whole chain in the photo, free of glare (a lamp's reflection on the links), "
            "and is the pin count right?"
        )
    if focal_px is None:
        warnings.append(
            "no focal length (none in the photo's EXIF, and none set); estimating it from the chain, "
            "which is unreliable for nearly straight chains"
        )
    if rect.residual_max_mm > 0.05 * spec.pitch_mm:
        warnings.append(
            f"link lengths deviate from the pitch by up to {rect.residual_max_mm:.2f} mm; "
            "check the detections in the preview image"
        )
    if tilt_unsure:
        warnings.append(
            f"the camera's tilt is uncertain: the links and the shapes of the fiducials disagree, by about "
            f"{tilt_unsure:.1f} mm on the curve; take the photo again with the camera about 15 degrees "
            "from straight down"
        )
    if busy and (n_on_chain != expected or order.gaps or rect.residual_max_mm > 0.05 * spec.pitch_mm):
        warnings.append(busy)

    side_px = None
    if isinstance(side, str):
        sign = object_sign(rect.pins_mm, side)
    else:
        side_px = (float(side[0]), float(side[1]))
        sign = sign_from_photo_point(centers[order.indices], side_px)
    contacts = contact_points(rect.pins_mm, spec.half_width_mm, sign, spec.contact == "round", gaps=order.gaps)
    return Measurement(
        fiducials=fiducials, order=order, rectification=rect, object_side=side_name(rect.pins_mm, sign),
        contacts_mm=contacts, warnings=warnings, manual=manual, object_sign=sign, side_px=side_px,
        notes=notes,
    )


def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:]


def _measured_links(order: ChainOrder, by_click: set[int]) -> list[tuple[int, int]]:
    """The links between pins whose positions were measured. Those touching a
    pin placed by a click are left out of the plane fit, so a click does not
    bend it (unless too few remain to fit it)."""
    clicked = {k for k, i in enumerate(order.indices) if i in by_click}
    measured = [(a, b) for a, b in order.links if a not in clicked and b not in clicked]
    return measured if len(measured) >= 6 else order.links


def _settle_clicked_pins(rect: Rectification, order: ChainOrder, free: list[int], spec: ChainSpec) -> Rectification:
    """Move the pins placed by a click onto the pitch (see pin_to_pitch), and
    recompute the link errors, now over every link."""
    depth = float(np.median(rect.depth_mm[free])) if rect.depth_mm is not None else 3.0 * spec.pitch_mm
    pins = pin_to_pitch(rect.pins_mm, order.links, free, spec.pitch_mm,
                        sigma_click_mm=3.0 * depth / rect.focal_px)     # a click is good to ~3 px
    res = np.array([np.linalg.norm(pins[b] - pins[a]) - spec.pitch_mm for a, b in order.links])
    return replace(rect, pins_mm=pins, link_residuals_mm=res,
                   residual_rms_mm=float(np.sqrt(np.mean(res ** 2))), residual_max_mm=float(np.max(np.abs(res))))


def _past_the_ends(fiducials: list[Fiducial], order: ChainOrder, pins_mm: np.ndarray, spec: ChainSpec,
                   candidates: set[int]) -> int:
    """How many chain ends have one of `candidates` (detections left off the
    chain) just past them, looking like the next pin: the end pin's polarity
    and size, about one pitch on, within the sharpest bend, and on a link (what
    surrounds it like what surrounds the pins), not on the table. A chain of
    thin rims goes without the last test: they are as wide as the link's head,
    so a rim at the chain's real end is surrounded by the table, and the test
    dropped the very pin it was to find.

    The usual cause is a pin count set lower than the chain has. Look-alikes
    are left out of the chain all the time, so on their own they are no warning.
    """
    idx = order.indices
    if len(idx) < 3 or not candidates:
        return 0
    # How much what surrounds a pin varies along the chain (as in _misfits).
    surround = np.array([fiducials[i].surround for i in idx])
    spread = max(5.0, 1.4826 * float(np.median(np.abs(np.diff(surround)))))
    thin_rims = spec.fiducial == "ring" and spec.ring_inner_mm / spec.fiducial_mm >= THIN_RING
    found = 0
    for end, prev in ((0, 1), (len(idx) - 1, len(idx) - 2)):
        e, q = fiducials[idx[end]], fiducials[idx[prev]]
        # The end link maps photo to plane locally: a scale and a rotation,
        # as complex numbers (photo y flipped to point up like the plane's).
        d_px = complex(e.center_px[0] - q.center_px[0], q.center_px[1] - e.center_px[1])
        d_mm = complex(*(pins_mm[end] - pins_mm[prev]))
        if abs(d_px) < 1e-9 or abs(d_mm) < 1e-9:
            continue
        for c in candidates:
            f = fiducials[c]
            if f.polarity != e.polarity or abs(f.outer_axes_px[0] / e.outer_axes_px[0] - 1.0) > 0.25:
                continue
            if not thin_rims and abs(f.surround - (e.surround + q.surround) / 2) > 3.0 * spread:
                continue
            step = complex(f.center_px[0] - e.center_px[0], e.center_px[1] - f.center_px[1]) * d_mm / d_px
            turn = abs(np.degrees(np.angle(step / d_mm)))
            if abs(abs(step) / spec.pitch_mm - 1.0) < 0.15 and turn <= spec.max_bend_deg + 10.0:
                found += 1
                break
    return found


def _can_order(fiducials: list[Fiducial]) -> bool:
    return any(sum(f.polarity == p for f in fiducials) >= 3 for p in (1, -1))


def _order(fiducials: list[Fiducial], spec: ChainSpec, excluded: set[int]) -> ChainOrder:
    """Chain order over the fiducials, trying each polarity on its own.

    Every fiducial on the chain has the same polarity (light on the dark link),
    while look-alikes often have the other one (printed letters are dark on
    light), so the polarities are never mixed. The longer chain wins.
    """
    best = None
    for polarity in (1, -1):
        idx = [i for i, r in enumerate(fiducials) if r.polarity == polarity and i not in excluded]
        if len(idx) < 3:
            continue
        o = order_chain(
            np.array([fiducials[i].center_px for i in idx]),
            axes_px=np.array([fiducials[i].outer_axes_px for i in idx]),
            pitch_per_diameter=spec.pitch_mm / spec.fiducial_mm,
            n_pins=spec.n_pins,
            max_turn_deg=spec.max_bend_deg,
            strength=np.array([fiducials[i].contrast for i in idx]),
        )
        mapped = ChainOrder(
            indices=[idx[i] for i in o.indices], links=o.links, gaps=o.gaps,
            rejected=sorted(set(range(len(fiducials))) - {idx[i] for i in o.indices}),
        )
        if best is None or len(mapped.indices) > len(best.indices):
            best = mapped
    if best is None:
        raise ValueError(f"found {len(fiducials)} fiducials; need the whole chain in view")
    return best


def _misfits(fiducials: list[Fiducial], order: ChainOrder, rect: Rectification, spec: ChainSpec,
             keep: frozenset[int] | set[int] = frozenset()) -> set[int]:
    """Pins that do not belong on the chain, judged after deskewing.

    - A fiducial whose physical size differs from its chain neighbours' by more
      than 12%: a washer or other look-alike that happened to sit about one
      pitch from the end of the chain.
    - An end pin whose link is far from one pitch: a stray look-alike next to the
      end. One bad link would otherwise bend the whole solution.
    - With more pins than the spec's chain has, whichever end looks least
      like the rest of the chain.

    Pins in `keep` (added by hand) are never named.
    """
    idx = order.indices
    if len(idx) < 6:
        return set()
    major = np.array([fiducials[i].outer_axes_px[0] for i in idx])
    size_mm = major * rect.depth_mm / rect.focal_px
    bad = set()
    for k in range(len(idx)):
        nb = [j for j in range(max(0, k - 2), min(len(idx), k + 3)) if j != k]
        if abs(size_mm[k] / np.median(size_mm[nb]) - 1.0) > 0.12 and idx[k] not in keep:
            bad.add(idx[k])
    if not bad and len(idx) + len(order.gaps) > spec.n_pins:
        # More pins than the chain has, so a look-alike lies about one
        # pitch past an end, the same size as a pin's (a small washer). A real
        # pin's fiducial sits on its link; a look-alike sits on the table. Drop
        # the end that stands out more by what surrounds it, and by size.
        # Compared with its neighbours only: light changes along the chain.
        surround = np.array([fiducials[i].surround for i in idx])
        spread = max(5.0, 1.4826 * float(np.median(np.abs(np.diff(surround)))))

        def oddness(k: int) -> float:
            nb = [1, 2] if k == 0 else [len(idx) - 2, len(idx) - 3]
            return (abs(surround[k] - np.median(surround[nb])) / spread
                    + abs(size_mm[k] / np.median(size_mm[nb]) - 1.0) / 0.03)

        ends = [k for k in (0, len(idx) - 1) if idx[k] not in keep]
        if ends:
            bad.add(idx[max(ends, key=oddness)])
        return bad
    res = rect.link_residuals_mm
    links = order.links
    if links and len(links) >= 6:
        worst = float(np.max(np.abs(res)))
        for end_link, end_pin in ((0, 0), (len(links) - 1, len(idx) - 1)):
            a, b = links[end_link]
            if end_pin not in (a, b) or idx[end_pin] in keep:
                continue            # the end is across a gap, or added by hand; leave it
            if abs(res[end_link]) > 0.08 * spec.pitch_mm and abs(res[end_link]) >= 0.999 * worst:
                bad.add(idx[end_pin])
    return bad


def compare_to_truth(pins_mm: np.ndarray, truth_mm: np.ndarray) -> dict[str, float]:
    """Error of measured pins against known pins.

    max/rms_error_mm: after the best rigid fit (rotation + translation).
    max_error_scaled_mm: after also fitting a uniform scale, which removes
    a test part's own print or paper scale error. scale is measured/true
    size from that fit; far from 1 means either the part is off-size
    (check it with calipers) or the chain spec's pitch is wrong.

    The chain has no labels, so both directions along the chain are tried.
    Reflections are not allowed: a mirrored result is an error.
    """
    if len(pins_mm) != len(truth_mm):
        raise ValueError(f"measured {len(pins_mm)} pins but truth has {len(truth_mm)}")
    best = None
    for t in (truth_mm, truth_mm[::-1]):
        err = rigid_fit_errors(pins_mm, t)
        scaled_err, scale = similarity_fit_errors(pins_mm, t)
        if best is None or err.max() < best[0].max():
            best = (err, scaled_err, scale)
    err, scaled_err, scale = best
    return {
        "max_error_mm": float(err.max()),
        "rms_error_mm": float(np.sqrt(np.mean(err ** 2))),
        "max_error_scaled_mm": float(scaled_err.max()),
        "scale": float(scale),
    }


def rigid_fit_errors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-point distance after rotating and translating a onto b (no reflection)."""
    errors, _ = _fit(a, b, with_scale=False)
    return errors


def similarity_fit_errors(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-point distance after rotating, translating and uniformly scaling
    a onto b (no reflection), plus the size of a relative to b."""
    errors, s = _fit(a, b, with_scale=True)
    return errors, 1.0 / s


def _fit(a: np.ndarray, b: np.ndarray, with_scale: bool) -> tuple[np.ndarray, float]:
    a0, b0 = a - a.mean(axis=0), b - b.mean(axis=0)
    u, sv, vt = np.linalg.svd(a0.T @ b0)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, d]) @ vt
    s = (sv[0] + d * sv[1]) / np.sum(a0 ** 2) if with_scale else 1.0
    return np.linalg.norm(s * a0 @ rot - b0, axis=1), s
