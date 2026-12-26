import numpy as np
import pytest

from splinelink.camera import look_at_plane
from splinelink.chain import ChainSpec, chain_presets, load_chain_spec, pins_from_turns
from splinelink.pipeline import rigid_fit_errors
from splinelink.rectify import rectify_chain, rims_disagree
from splinelink.synthetic import seen_fiducials

SIZE = (2000, 1500)
FOCAL = 1500.0
SHAPES = {
    "s-curve": np.radians(np.r_[np.full(5, 14.0), np.full(6, -14.0)]),
    "pipe": np.full(11, 0.4),
    "gentle-arc": np.full(11, 10 / 300),
    "straight": np.zeros(11),
}


def _photo(turns, tilt=25.0):
    pins = pins_from_turns(10.0, turns)
    cam = look_at_plane(FOCAL, SIZE, 180.0, tilt_deg=tilt, tilt_direction_deg=30.0,
                        roll_deg=10.0, target_mm=tuple(pins.mean(axis=0)))
    return pins, cam.project(pins)


def _links(n):
    return [(i, i + 1) for i in range(n - 1)]


@pytest.mark.parametrize("shape", SHAPES)
def test_recovers_exact_shape_without_noise(shape):
    pins, px = _photo(SHAPES[shape])
    r = rectify_chain(px, _links(len(pins)), 10.0, SIZE, FOCAL)
    # rigid_fit_errors disallows reflection, so this also checks handedness
    assert rigid_fit_errors(r.pins_mm, pins).max() < 1e-4
    assert r.residual_max_mm < 1e-6
    np.testing.assert_allclose(r.pins_mm[0], [0.0, 0.0])
    if shape != "straight":   # a straight chain says nothing about tilt
        assert r.tilt_deg == pytest.approx(25.0, abs=1e-3)


def test_output_axes_follow_the_photo():
    pins = pins_from_turns(10.0, np.full(11, 0.2))
    cam = look_at_plane(FOCAL, SIZE, 180.0, target_mm=tuple(pins.mean(axis=0)))
    r = rectify_chain(cam.project(pins), _links(len(pins)), 10.0, SIZE, FOCAL)
    np.testing.assert_allclose(r.pins_mm, pins - pins[0], atol=1e-6)


@pytest.mark.parametrize("shape", ["s-curve", "pipe", "gentle-arc"])
def test_half_pixel_noise_stays_well_under_a_millimetre(shape):
    rng = np.random.default_rng(1)
    pins, px = _photo(SHAPES[shape])
    errs = [
        rigid_fit_errors(
            rectify_chain(px + rng.normal(0, 0.5, px.shape), _links(len(pins)), 10.0, SIZE, FOCAL).pins_mm,
            pins,
        ).max()
        for _ in range(10)
    ]
    assert np.median(errs) < 0.4


def test_unknown_focal_length_is_estimated_for_a_curved_chain():
    pins, px = _photo(SHAPES["s-curve"])
    r = rectify_chain(px, _links(len(pins)), 10.0, SIZE, focal_px=None)
    assert r.focal_estimated
    assert r.focal_px == pytest.approx(FOCAL, rel=1e-3)
    assert rigid_fit_errors(r.pins_mm, pins).max() < 1e-3


def test_links_across_a_missing_pin_can_be_left_out():
    pins, px = _photo(SHAPES["s-curve"])
    keep = [i for i in range(len(pins)) if i != 6]
    links = [(a, b) for a, b in _links(len(keep)) if keep[b] - keep[a] == 1]
    r = rectify_chain(px[keep], links, 10.0, SIZE, FOCAL)
    assert rigid_fit_errors(r.pins_mm, pins[keep]).max() < 1e-4


def test_too_few_links_raises():
    pins, px = _photo(SHAPES["s-curve"])
    with pytest.raises(ValueError, match="links"):
        rectify_chain(px[:5], _links(5), 10.0, SIZE, FOCAL)


@pytest.mark.parametrize("focal", [0.0, -1500.0, float("nan")])
def test_a_focal_length_that_is_not_one_is_refused(focal):
    pins, px = _photo(SHAPES["s-curve"])
    with pytest.raises(ValueError, match="focal length"):
        rectify_chain(px, _links(len(pins)), 10.0, SIZE, focal)


def test_a_plane_through_the_camera_never_wins_however_low_its_cost(monkeypatch):
    """The audit's H12: the multi-start kept the lowest cost without checking
    that every pin lies on one side of the camera. A solve whose plane has
    pins in front and behind is now no candidate, whatever its cost."""
    import splinelink.rectify as rectify
    pins, px = _photo(SHAPES["pipe"])
    want = rectify_chain(px, _links(len(pins)), 10.0, SIZE, FOCAL)
    real = rectify.least_squares
    calls = []

    def first_one_straddles(fun, x0, **kw):
        calls.append(1)
        sol = real(fun, x0, **kw)
        if len(calls) == 1:     # a plane tilted about the image's centre column: half the pins behind
            sol.x = np.r_[[50.0, 0.0, 0.0], sol.x[3:]]
            sol.cost = 0.0
        return sol

    monkeypatch.setattr(rectify, "least_squares", first_one_straddles)
    got = rectify_chain(px, _links(len(pins)), 10.0, SIZE, FOCAL)
    assert np.all(got.depth_mm > 0)
    np.testing.assert_allclose(got.pins_mm, want.pins_mm, atol=1e-9)


def test_a_plane_edge_on_to_the_image_rows_has_a_basis(monkeypatch):
    """A normal along the image's x axis left e1 zero, so the pins were NaN."""
    import splinelink.rectify as rectify
    px = np.array([[1500.0 + 10 * k, 700.0 + 25 * k] for k in range(12)])       # right of centre
    real = rectify.least_squares
    monkeypatch.setattr(rectify, "least_squares", lambda fun, x0, **kw: _fixed(real(fun, x0, **kw)))
    r = rectify_chain(px, _links(len(px)), 10.0, SIZE, FOCAL)
    assert np.all(np.isfinite(r.pins_mm)) and r.tilt_deg == pytest.approx(90.0)


def _fixed(sol):
    sol.x = np.r_[[1.0, 0.0, 0.0], sol.x[3:]]
    sol.cost = 0.0
    return sol


def _gentle(tilt: float, scatter: float, seed: int, radius: float = 100.0):
    """The snap-fit chain on a gentle arc, its pins off by their print's scatter."""
    spec: ChainSpec = load_chain_spec(chain_presets()["snap"])
    rng = np.random.default_rng(seed)
    pins = pins_from_turns(spec.pitch_mm, np.full(spec.n_pins - 2, spec.pitch_mm / radius)) + rng.normal(0, scatter, (13, 2))
    cam = look_at_plane(FOCAL, SIZE, 320.0, tilt_deg=tilt, tilt_direction_deg=rng.uniform(0, 360),
                        roll_deg=10.0, target_mm=tuple(pins.mean(axis=0)))
    seen = seen_fiducials(pins, spec, cam)
    return (pins, np.array([f.center_px for f in seen]), np.array([[*f.outer_axes_px, f.angle_deg] for f in seen]))


def test_the_outlines_choose_between_planes_the_links_fit_alike():
    """Scattered pins on a gentle arc: of 40 photos at a tilt of 5 degrees the
    links alone take some for one at 40 or more."""
    alone, helped = [], []
    for seed in range(40):
        pins, px, shapes = _gentle(5.0, 0.1, seed)
        for errors, more in ((alone, {}), (helped, {"shapes": shapes})):
            r = rectify_chain(px, _links(13), 13.0, SIZE, FOCAL, **more)
            errors.append(rigid_fit_errors(r.pins_mm, pins).max())
    assert max(alone) > 4.0
    assert max(helped) < 1.0
    assert all(h <= a + 1e-6 for a, h in zip(alone, helped))      # never worse


def test_outlines_leave_an_unambiguous_plane_as_it_was():
    pins, px, shapes = _gentle(25.0, 0.02, 3, radius=30.0)
    want = rectify_chain(px, _links(13), 13.0, SIZE, FOCAL)
    got = rectify_chain(px, _links(13), 13.0, SIZE, FOCAL, shapes=shapes)
    np.testing.assert_array_equal(got.pins_mm, want.pins_mm)
    assert want.shape_misfit is None and got.shape_misfit < 0.02
    assert rims_disagree(got, px, _links(13), 13.0, SIZE, shapes) is None


def test_pins_without_an_outline_of_their_own_are_left_out_of_it():
    pins, px, shapes = _gentle(20.0, 0.02, 1, radius=40.0)
    shapes[4:7] = np.nan                                          # added by hand
    r = rectify_chain(px, _links(13), 13.0, SIZE, FOCAL, shapes=shapes)
    assert r.shape_misfit < 0.02 and np.isfinite(r.pins_mm).all()
    shapes[2:] = np.nan                                           # two are too few to say anything
    assert rectify_chain(px, _links(13), 13.0, SIZE, FOCAL, shapes=shapes).shape_misfit is None
