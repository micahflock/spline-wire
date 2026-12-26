"""The snap-fit chain (data/chain-snap.yaml): thin white rims on tall pins,
round sleeves that touch the target."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from splinelink.camera import focal_px_from_35mm, look_at_plane
from splinelink.chain import ChainSpec, chain_presets, load_chain_spec, pins_from_turns
from splinelink.detect import detect_fiducials, snap_fiducial
from splinelink.pipeline import compare_to_truth, measure
from splinelink.synthetic import circle_wrap_pins, render_snap_photo, s_curve_pins, seen_fiducials
from tests.conftest import REPO, fit_circle

SIZE = (2000, 1500)
FOCAL = focal_px_from_35mm(26, SIZE)
WHITE_PAPER, GREY, BLACK = 250, 120, 40


@pytest.fixture
def snap() -> ChainSpec:
    return load_chain_spec(chain_presets()["snap"])


def _photo(spec, pins, table, tilt=30.0, distance=230.0):
    cam = look_at_plane(FOCAL, SIZE, distance, tilt_deg=tilt, tilt_direction_deg=35.0,
                        roll_deg=-15.0, target_mm=tuple(pins.mean(axis=0)))
    return render_snap_photo(pins, spec, cam, table_gray=table), cam


def test_preset(snap):
    assert (snap.pitch_mm, snap.half_width_mm, snap.contact) == (13.0, 4.39, "round")
    assert (snap.fiducial, snap.fiducial_mm, snap.ring_inner_mm) == ("ring", 8.79, 7.07)
    assert load_chain_spec(chain_presets()["oring"]).contact == "edge"


@pytest.mark.parametrize("table", [WHITE_PAPER, GREY, BLACK])
@pytest.mark.parametrize("tilt", [0.0, 35.0])
def test_every_rim_is_found_whatever_lies_beyond_it(snap, table, tilt):
    """At a tilt the table shows right next to each rim's far side, and the
    first pin has no sleeve round it at all: on white paper the rims have
    no outer edge there."""
    pins = pins_from_turns(snap.pitch_mm, np.radians([20, 35, -10, -40, 60, 15, -25, 90, -30, 10, -95]))
    img, cam = _photo(snap, pins, table, tilt)
    found = detect_fiducials(img, snap)
    assert len(found) == snap.n_pins
    m = measure(img, snap, FOCAL, detected=found)
    assert m.warnings == []
    assert compare_to_truth(m.pins_mm, pins)["max_error_mm"] < 0.03
    sizes = np.array([f.outer_axes_px[0] for f in found]) * m.rectification.depth_mm / FOCAL
    assert np.median(sizes) == pytest.approx(snap.fiducial_mm, rel=0.05)   # reported as the rim, not its hole


@pytest.mark.parametrize("concave, side, radius", [(False, "inside", 30.0), (True, "outside", 60.0)])
def test_measured_curve_matches_the_target_circle(snap, concave, side, radius):
    pins = circle_wrap_pins(snap, radius, concave=concave)
    img, _ = _photo(snap, pins, WHITE_PAPER)
    m = measure(img, snap, FOCAL, side=side)
    assert len(m.contacts_mm) == snap.n_pins                             # one per sleeve
    center, r = fit_circle(m.contacts_mm)
    assert r == pytest.approx(radius, abs=0.05)
    assert np.abs(np.linalg.norm(m.contacts_mm - center, axis=1) - radius).max() < 0.05


def test_a_bend_past_the_limit_breaks_the_chain_rather_than_misordering_it(snap):
    """At 120 degrees the pins either side of a joint are one pitch apart,
    like a link: nothing in the photo says which order they come in."""
    pins = pins_from_turns(snap.pitch_mm, np.radians([20, 35, -10, -40, 60, 15, -25, 90, -30, 10, -120]))
    img, _ = _photo(snap, pins, GREY, tilt=20.0)
    m = measure(img, snap, FOCAL)
    assert len(m.pins_mm) == snap.n_pins - 1
    assert {"code": "pin_count", "found": 12, "expected": 13, "missing": 0} in [w.to_json() for w in m.warnings]
    assert compare_to_truth(m.pins_mm, pins[:-1])["max_error_mm"] < 0.03


def test_a_click_snaps_to_a_rim(snap):
    pins = circle_wrap_pins(snap, 30.0)
    img, cam = _photo(snap, pins, WHITE_PAPER)
    found = detect_fiducials(img, snap)
    truth = cam.project(pins)
    for k in (0, 6):
        click = truth[k] + [6.0, -5.0]
        hit = snap_fiducial(img, tuple(click), snap, found[0])
        assert hit is not None
        assert np.hypot(*(np.array(hit.center_px) - truth[k])) < 2.0
    assert snap_fiducial(img, (40.0, 40.0), snap, found[0]) is None       # bare table


def test_wide_rings_keep_their_own_detector(snap, monkeypatch):
    import splinelink.detect as detect
    called = []
    monkeypatch.setattr(detect, "detect_rings", lambda image, ratio: called.append(ratio) or [])
    detect.detect_fiducials(np.zeros((50, 50), np.uint8), replace(snap, fiducial_mm=5.0, ring_inner_mm=2.0))
    assert called == [0.4]


@pytest.mark.parametrize("table", [WHITE_PAPER, GREY, BLACK])
@pytest.mark.parametrize("fewer", [0, 1, 2])
def test_pin_count_set_too_low_warns(snap, table, fewer):
    """Set one too low, the pin left out is the chain's real end: its rim is as
    wide as the link's head, so the table surrounds it, not a link."""
    pins = s_curve_pins(snap)
    img, _ = _photo(snap, pins, table, tilt=20.0)
    m = measure(img, replace(snap, n_pins=len(pins) - fewer), FOCAL)
    assert len(m.pins_mm) == len(pins) - fewer
    assert {w.code for w in m.warnings} <= {"chain_goes_on"}
    assert bool(m.warnings) == (fewer > 0)


@pytest.mark.parametrize("table", [200, BLACK])
def test_rims_that_fill_a_close_up_are_found(snap, table):
    """At 420 px from pin to pin the rim's band is wider than the threshold
    window, and shows a ring of its own a fifth larger than the hole."""
    spec = replace(snap, n_pins=3)
    size = (1500, 1200)
    pins = pins_from_turns(spec.pitch_mm, np.radians([25.0]))
    cam = look_at_plane(3000.0, size, 3000.0 * spec.pitch_mm / 420, tilt_deg=12.0, tilt_direction_deg=35.0,
                        roll_deg=10.0, target_mm=tuple((pins.max(axis=0) + pins.min(axis=0)) / 2))
    img = render_snap_photo(pins, spec, cam, table_gray=table, texture_px_per_mm=30)
    found = detect_fiducials(img, spec)
    for pin in cam.project(pins):
        rim = min(found, key=lambda f: np.hypot(*(np.array(f.center_px) - pin)))
        assert np.hypot(*(np.array(rim.center_px) - pin)) < 5.0         # the rim stands above the pin's plane
        assert rim.outer_axes_px[0] == pytest.approx(420 * spec.fiducial_mm / spec.pitch_mm, rel=0.05)


# Photos of the snap-fit chain (12 MP, 24 mm) without the photo, for the many
# it takes to meet a plane that fits by chance: (radius, tilt, scatter of the
# pins in mm, seed).
BIG = (4032, 3024)
BIG_FOCAL = focal_px_from_35mm(24, BIG)


def _seen(spec, pins, tilt, scatter, seed, distance=320.0, relief=0.0):
    rng = np.random.default_rng(seed)
    cam = look_at_plane(BIG_FOCAL, BIG, distance, tilt_deg=tilt, tilt_direction_deg=rng.uniform(0, 360),
                        roll_deg=rng.uniform(-180, 180), target_mm=tuple((pins.max(axis=0) + pins.min(axis=0)) / 2))
    real = pins + rng.normal(0, scatter, pins.shape)
    return real, seen_fiducials(real, spec, cam, relief)


def _measured(spec, seen):
    return measure(np.zeros(BIG[::-1], np.uint8), spec, BIG_FOCAL, detected=seen)


@pytest.mark.parametrize("radius, tilt, scatter, seed", [
    (100, 5, 0.05, 2), (100, 5, 0.05, 46), (150, 5, 0.05, 10), (200, 5, 0.05, 46), (100, 5, 0.1, 58),
    (60, 35, 0.05, 26), (60, 40, 0.1, 1)])
def test_a_gentle_arc_is_not_read_on_the_other_plane_its_links_fit(snap, radius, tilt, scatter, seed):
    """Each was 6 to 13 mm out, with links that fit and no warning."""
    pins, seen = _seen(snap, circle_wrap_pins(snap, radius), tilt, scatter, seed)
    m = _measured(snap, seen)
    assert compare_to_truth(m.pins_mm, pins)["max_error_mm"] < 0.8
    assert m.rectification.tilt_deg == pytest.approx(tilt, abs=8.0)
    assert m.warnings == []


@pytest.mark.parametrize("n, bend, seed", [(9, 3.0, 91), (9, 3.0, 323), (7, 2.0, 2)])
def test_a_tilt_the_rims_contradict_is_a_warning(snap, n, bend, seed):
    """Too short and straight for the links to give the tilt at all."""
    spec = replace(snap, n_pins=n)
    pins, seen = _seen(spec, pins_from_turns(spec.pitch_mm, np.radians(np.full(n - 2, bend))), 39.0, 0.1, seed, 300.0)
    m = _measured(spec, seen)
    assert compare_to_truth(m.pins_mm, pins)["max_error_mm"] > 1.0
    assert [w.code for w in m.warnings] == ["tilt_uncertain"]


def test_a_good_photo_of_a_nearly_straight_chain_raises_no_warning(snap):
    """The links of a straight chain hardly say how the camera was tilted, and
    it hardly matters: most such photos measure right."""
    for seed in range(30):
        pins, seen = _seen(snap, pins_from_turns(snap.pitch_mm, np.radians(np.full(11, 0.5))), 1.0 * seed, 0.05, seed)
        m = _measured(snap, seen)
        assert compare_to_truth(m.pins_mm, pins)["max_error_mm"] < 0.8
        assert m.warnings == [], seed


@pytest.mark.parametrize("n, radius, tilt, seed", [
    (13, 100, 33, 1), (13, 100, 33, 6), (13, 100, 33, 26), (9, 60, 35, 34), (9, 60, 35, 41), (9, 60, 35, 53)])
def test_deep_rims_are_not_taken_for_a_steeper_tilt(snap, n, radius, tilt, seed):
    """A rim is read from its hole, whose far side its inner wall covers at a
    tilt: these exact chains, their rims as narrow as the real frame below has
    them, are read right and had a false warning."""
    spec = replace(snap, n_pins=n)
    pins, seen = _seen(spec, circle_wrap_pins(spec, radius), tilt, 0.0, seed, relief=0.35)
    m = _measured(spec, seen)
    assert compare_to_truth(m.pins_mm, pins)["max_error_mm"] < 0.05
    assert m.rectification.shape_misfit < 0.03 and m.warnings == []


def test_a_real_prints_rims_agree_with_the_plane_its_links_give(snap):
    """The owner's chain on a wooden table (a screenshot of the camera view,
    which fills it; 24 mm), enlarged so that its rims, 38 px across, are all
    found: the links put the camera at 21 degrees, the outlines alone at 37."""
    frame = cv2.imread(str(REPO / "experiments" / "live_view" / "data" / "wood-table-iphone.png"), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(frame, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    m = measure(img, snap, focal_px_from_35mm(24, img.shape[::-1]))
    assert len(m.pins_mm) == 13 and m.warnings == []
    assert m.rectification.tilt_deg == pytest.approx(20.5, abs=1.5)
    assert m.rectification.shape_misfit < 0.1


@pytest.mark.parametrize("seed", [41, 43, 93, 94])
def test_a_chain_round_a_50_mm_pipe_is_not_ordered_across_its_opening(snap, seed):
    """Its ends are about two pitches apart: a walk from inside the chain
    stepped across as if over a missing pin, and left out the last one."""
    pins, seen = _seen(snap, circle_wrap_pins(snap, 25.0), 20.0, 0.05, seed, 230.0)
    m = _measured(snap, seen)
    assert m.warnings == [] and m.order.gaps == []
    assert compare_to_truth(m.pins_mm, pins)["max_error_mm"] < 0.3
