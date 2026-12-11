import math

import cv2
import numpy as np
import pytest

from splinewire.camera import focal_px_from_35mm, look_at_plane
from splinewire.detect import detect_dots, detect_fiducials, detect_rings
from splinewire.synthetic import s_curve_pins, render_photo

SIZE = (2000, 1500)


def _photo(spec, tilt):
    pins = s_curve_pins(spec)
    cam = look_at_plane(focal_px_from_35mm(26, SIZE), SIZE, 180.0, tilt_deg=tilt,
                        tilt_direction_deg=60.0, roll_deg=20.0, target_mm=tuple(pins.mean(axis=0)))
    return render_photo(pins, spec, cam), cam.project(pins)


@pytest.mark.parametrize("tilt", [0.0, 25.0, 40.0])
def test_finds_every_fiducial_with_subpixel_accuracy(spec, tilt):
    img, truth = _photo(spec, tilt)
    rings = detect_fiducials(img, spec)
    assert len(rings) == spec.n_pins
    centers = np.array([r.center_px for r in rings])
    err = np.linalg.norm(centers[:, None] - truth[None], axis=2).min(axis=0)
    assert err.max() < 0.3


def test_dark_ring_on_light_background_is_found():
    img = np.full((400, 400), 220, np.uint8)
    cv2.circle(img, (200, 200), 40, 30, -1, cv2.LINE_AA)
    cv2.circle(img, (200, 200), 20, 220, -1, cv2.LINE_AA)
    rings = detect_rings(img, 0.5)
    assert len(rings) == 1
    np.testing.assert_allclose(rings[0].center_px, (200, 200), atol=0.2)


def test_shapes_that_are_not_our_ring_are_ignored():
    img = np.full((400, 600), 220, np.uint8)
    cv2.circle(img, (100, 200), 40, 30, -1, cv2.LINE_AA)            # solid dot
    cv2.circle(img, (300, 200), 40, 30, -1, cv2.LINE_AA)            # thin ring: wrong ratio
    cv2.circle(img, (300, 200), 38, 220, -1, cv2.LINE_AA)
    cv2.rectangle(img, (440, 160), (520, 240), 30, -1)               # square with square hole
    cv2.rectangle(img, (460, 180), (500, 220), 220, -1)
    assert detect_rings(img, 0.5) == []


def test_noise_specks_inside_the_ring_do_not_hide_it():
    # Real photos threshold into rings with a few tiny dark specks, which
    # appear as extra holes. They must not count as the ring's hole.
    img = np.full((400, 400), 220, np.uint8)
    cv2.circle(img, (200, 200), 40, 30, -1, cv2.LINE_AA)
    cv2.circle(img, (200, 200), 20, 220, -1, cv2.LINE_AA)   # light ring on a dark disc...
    img = 255 - img                                          # ...so dark specks land in a light ring
    for x, y in [(200, 170), (228, 205), (185, 228)]:
        img[y:y + 3, x:x + 3] = 0
    rings = detect_rings(img, 0.5)
    assert len(rings) == 1
    np.testing.assert_allclose(rings[0].center_px, (200, 200), atol=0.3)


def test_dot_on_a_dark_link_is_found_to_subpixel():
    img = np.full((400, 400), 200, np.uint8)
    cv2.circle(img, (200 * 16 + 5, 200 * 16 - 3), 64 * 16, 40, -1, cv2.LINE_AA, 4)   # the link
    cv2.circle(img, (200 * 16 + 5, 200 * 16 - 3), 40 * 16, 230, -1, cv2.LINE_AA, 4)  # the dot
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    dots = detect_dots(img)
    assert len(dots) == 1
    np.testing.assert_allclose(dots[0].center_px, (200 + 5 / 16, 200 - 3 / 16), atol=0.05)
    assert dots[0].outer_axes_px[0] == pytest.approx(80, abs=1.5)


def test_bright_blobs_without_a_steady_dark_margin_are_not_dots():
    """A dot has no hole, so it is told from other bright blobs by a dark
    margin all round it. A chip half on a dark patch and a ring (dark
    middle) are rejected here. (A white disc on a plain grey table does pass:
    locally it is a dot; ordering and the chain's geometry reject those.)"""
    img = np.full((400, 900), 150, np.uint8)
    cv2.rectangle(img, (250, 100), (330, 300), 40, -1)                # dark patch...
    cv2.circle(img, (330, 200), 40, 235, -1, cv2.LINE_AA)            # ...a chip half on it
    cv2.circle(img, (600, 200), 70, 40, -1, cv2.LINE_AA)             # a ring on a dark disc
    cv2.circle(img, (600, 200), 40, 235, -1, cv2.LINE_AA)
    cv2.circle(img, (600, 200), 20, 40, -1, cv2.LINE_AA)
    assert detect_dots(img) == []


def test_dot_crossed_by_a_shadow_edge_is_found():
    """A cast shadow over part of a dot, with a ~1.5 mm penumbra (this dot is
    5 mm = 80 px). A knife-edge shadow is found too but can pull the centre
    by ~2 px; real shadows at phone distance are this soft or softer."""
    img = np.full((400, 400), 200, np.uint8)
    cv2.circle(img, (200, 200), 64, 40, -1, cv2.LINE_AA)
    cv2.circle(img, (200, 200), 40, 230, -1, cv2.LINE_AA)
    ramp = np.clip((np.arange(400) - 210) / 25.0 + 0.5, 0, 1)
    shade = np.tile(1 - 0.55 * ramp, (400, 1)).astype(np.float32)
    img = np.round(cv2.GaussianBlur(img * shade, (0, 0), 1.0)).astype(np.uint8)
    dots = detect_dots(img)
    assert len(dots) == 1
    np.testing.assert_allclose(dots[0].center_px, (200, 200), atol=0.6)


def test_a_region_finds_what_the_whole_photo_does_inside_it(tmp_path):
    """detect_fiducials(region=...): the same pyramid, as deep as the whole
    photo's, on pixels aligned with it: the same fiducials, to float rounding."""
    from splinewire.chain import default_chain_path, load_chain_spec
    from splinewire.detect import detect_fiducials, search_box
    from splinewire.synthetic import s_curve_pins, write_synthetic_photo

    spec = load_chain_spec(default_chain_path())
    path = tmp_path / "snap.jpg"
    write_synthetic_photo(path, s_curve_pins(spec), spec, (3024, 4032))
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    whole = detect_fiducials(gray, spec)
    assert len(whole) == spec.n_pins
    c = np.array([f.center_px for f in whole])
    box = (*(c.min(axis=0) - 150), *(c.max(axis=0) + 150))
    part = detect_fiducials(gray, spec, box)
    a, b = sorted(f.center_px for f in whole), sorted(f.center_px for f in part)
    assert len(a) == len(b) and max(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(a, b)) < 0.001
    x0, y0, x1, y1 = search_box(3024, 4032, box)
    assert x0 % 8 == y0 % 8 == 0 and (x1 - x0) * (y1 - y0) < 0.5 * 3024 * 4032
    assert search_box(3024, 4032, (-50, -50, 5000, 5000)) is None        # the whole photo: no box
    assert search_box(3024, 4032, (10, 10, 20, 20)) == (0, 0, 512, 512)      # grown to 512 px, inside the photo
    assert search_box(3024, 4032, (3000, 100, 3010, 110)) == (2512, 0, 3024, 512)


def test_a_fitted_ellipse_far_larger_than_its_blob_is_no_candidate():
    """The audit's H11: a stray outline whose ellipse runs thousands of px
    across passed _ellipse_like (its tolerance grows with the fit) and filled
    the claims grid with hundreds of thousands of cells. Never longer than
    twice the blob's box; a real outline's is at most its diagonal."""
    from splinewire.detect import _Claims, _fits_its_box
    assert _fits_its_box(((10, 10), (20.0, 22.0), 0.0), 22)
    assert _fits_its_box(((10, 10), (20.0, 31.0), 45.0), 22)            # a rotated, elongated dot
    assert not _fits_its_box(((10, 10), (4400.0, 4900.0), 0.0), 600)
    assert not _fits_its_box(((10, 10), (float("nan"), 20.0), 0.0), 600)
    claims = _Claims()
    claims.add((5.0, 5.0), float("inf"), "x")                          # checked against every point
    assert claims.near((5000.0, -3.0), []) == ["x"]

