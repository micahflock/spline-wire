"""The realistic photo simulator: its truth must be right, or every
robustness number built on it is wrong."""
from dataclasses import replace

import numpy as np
import pytest

from splinelink.chain import ChainSpec, default_chain_path, load_chain_spec, pins_from_turns
from splinelink.detect import detect_fiducials
from splinelink.fiducials import ARUCO, BULLSEYE, RING_X, chain_design, marker_cells
from splinelink.scene import (
    BASE,
    PERFECT_PRINT,
    PRESETS,
    PrintQuality,
    printed_fiducial,
    random_environment,
    render_scene,
)
from splinelink.synthetic import render_snap_photo, s_curve_pins

# 200 mm from the chain, like a real phone photo. Much closer, the perspective
# bias of ellipse centres (~f (r/Z)^2) grows past the tolerances used here.
SMALL = dict(image_size=(1600, 1200), px_per_mm=6.0)


def _centres_error(scene, spec):
    rings = detect_fiducials(scene.image, spec)
    c = np.array([r.center_px for r in rings]).reshape(-1, 2)
    d = np.linalg.norm(scene.pins_px[:, None] - c[None], axis=2).min(axis=1)
    return d


def test_perfect_print_rings_sit_on_the_true_pins(spec):
    env = replace(PRESETS["ideal"], **SMALL, tilt_deg=30.0)
    scene = render_scene(s_curve_pins(spec), spec, env, seed=1)
    assert _centres_error(scene, spec).max() < 0.15


def test_relief_makes_fiducials_appear_at_half_its_height(spec):
    """Walls hide the same share of every window edge: the pattern looks as if
    it lay at half the relief height, which is where pins_px is projected.
    (The tolerance includes the perspective bias of ellipse centres at this
    close, steep view: ~0.2 px for a dot, which has only its 5 mm edge.)"""
    pq = replace(PERFECT_PRINT, relief_mm=0.8)
    env = replace(PRESETS["ideal"], **SMALL, tilt_deg=35.0, print_quality=pq)
    scene = render_scene(s_curve_pins(spec), spec, env, seed=2)
    assert _centres_error(scene, spec).max() < 0.25


def test_lens_distortion_moves_the_truth_with_the_image(spec):
    env = replace(PRESETS["ideal"], **SMALL, distortion_k1=0.05, offset_frac=(0.4, 0.3))
    scene = render_scene(s_curve_pins(spec), spec, env, seed=3)
    assert _centres_error(scene, spec).max() < 0.2


def test_every_preset_and_random_environment_renders(spec):
    rng = np.random.default_rng(0)
    envs = list(PRESETS.values()) + [random_environment(rng) for _ in range(3)]
    for env in envs:
        small = replace(env, image_size=(640, 480), px_per_mm=min(env.px_per_mm, 3.5))
        img = render_scene(s_curve_pins(spec), spec, small, seed=0).image
        assert img.shape == (480, 640) and img.dtype == np.uint8
        assert 5 < img.mean() < 250, env.name


def test_print_model_rounds_black_corners_and_keeps_window_corners(spec):
    """A 0.4 mm nozzle rounds convex black corners (the checker's black
    quadrants meeting at the pin) but the white windows keep sharp corners."""
    cover, tau = printed_fiducial(spec, RING_X, PrintQuality(corner_radius_mm=0.2, gap_close_mm=0.0,
                                                             edge_offset_mm=0.0, wobble_mm=0.0, seam_mm=0.0))
    c = cover.shape[0] // 2
    # 0.1 mm out along the black quadrants' diagonal: black in the design, white once rounded
    k = int(round(0.1 / np.sqrt(2) * tau))
    assert cover[c + k, c + k] < 0.5 and cover[c - k, c - k] < 0.5
    # well inside a black quadrant it is black
    k = int(round(0.8 / np.sqrt(2) * tau))
    assert cover[c + k, c + k] > 0.5


def test_print_model_closes_gaps_narrower_than_a_line(spec):
    thin = replace(BULLSEYE, windows=(type(BULLSEYE.windows[0])(3.0, 2.85),))   # a 0.15 mm white ring
    cover, tau = printed_fiducial(spec, thin, PrintQuality(gap_close_mm=0.1, edge_offset_mm=0.0,
                                                           wobble_mm=0.0, seam_mm=0.0))
    c = cover.shape[0] // 2
    assert cover[c, c + int(round(2.93 * tau))] > 0.5          # filled in: black


def test_bullseye_bands_survive_a_normal_print(spec):
    cover, tau = printed_fiducial(spec, BULLSEYE, PrintQuality(wobble_mm=0.0, seam_mm=0.0))
    c = cover.shape[0] // 2
    radial = cover[c, c:c + int(3.5 * tau)]
    # white 3.0-2.2, black 2.2-1.4, white 1.4-0.6, black centre: four transitions
    assert np.count_nonzero(np.diff(radial > 0.5)) == 4


def test_aruco_marker_is_printed_inverted_and_unmirrored(spec):
    """The printed marker's white cells are the standard marker's black ones,
    oriented to read correctly from above."""
    cells = marker_cells(ARUCO.windows[0], 5)
    assert cells[0].all() and cells[-1].all() and cells[:, 0].all() and cells[:, -1].all()  # white border
    cover, tau = printed_fiducial(spec, ARUCO, PERFECT_PRINT)
    n = cells.shape[0]
    cell = ARUCO.windows[0].size_mm / n
    c = cover.shape[0] // 2
    # the middle pin of printed_fiducial is pin 1
    expect = marker_cells(ARUCO.windows[0], 1)
    for i in range(n):
        for j in range(n):
            row = c + int(round((-ARUCO.windows[0].size_mm / 2 + (i + 0.5) * cell) * tau))
            col = c + int(round((-ARUCO.windows[0].size_mm / 2 + (j + 0.5) * cell) * tau))
            assert (cover[row, col] < 0.5) == expect[i, j]


@pytest.mark.parametrize("design", [chain_design, lambda s: BULLSEYE])
def test_designs_fit_inside_the_link(spec, design):
    d = design(spec)
    assert d.outer_mm / 2 < spec.half_width_mm - 0.5


def test_base_environment_is_a_plain_good_photo():
    assert BASE.background == "paper" and BASE.shadow is None and BASE.clutter == 0


# ---------------------------------------------------------------------------
# The snap-fit chain (scene_snap.py)

@pytest.fixture
def snap() -> ChainSpec:
    return load_chain_spec(default_chain_path())


def _bent(spec) -> np.ndarray:
    return pins_from_turns(spec.pitch_mm, np.radians([20, 35, -10, -40, 60, 15, -25, 90, -30, 10, -95]))


@pytest.mark.parametrize("overrides", [
    dict(tilt_deg=0.0),
    dict(tilt_deg=30.0),
    dict(tilt_deg=20.0, distortion_k1=0.05, offset_frac=(0.4, 0.3)),
])
def test_perfect_snap_fit_rims_sit_on_the_true_pins(snap, overrides):
    env = replace(PRESETS["ideal"], **{**SMALL, **overrides})
    scene = render_scene(_bent(snap), snap, env, seed=1)
    assert _centres_error(scene, snap).max() < 0.2


def test_the_mesh_and_the_sliced_chain_have_one_outline(snap):
    """scene_snap poses the link's mesh; synthetic.render_snap_photo stacks discs
    and bars. Both show the same dark chain, 13 mm of it, from the same camera."""
    env = replace(PRESETS["ideal"], **SMALL, tilt_deg=40.0, white_albedo=0.05)     # black rims too
    scene = render_scene(_bent(snap), snap, env, seed=0)
    flat = render_snap_photo(_bent(snap), snap, scene.camera, table_gray=250, noise_gray=0.0, rim_gray=45)
    a, b = scene.image < 90, flat < 140
    assert np.sum(a & b) / np.sum(a | b) > 0.93


def test_a_lamp_reflected_in_the_chain_lights_stripes_in_the_head_tops(snap):
    """The known difficulty of black, glossy heads (docs/open-items.md, item 1)."""
    def holes(name):
        env = replace(PRESETS[name], image_size=(2000, 1500), px_per_mm=10.0, background="grey")
        scene = render_scene(s_curve_pins(snap)[2:8], replace(snap, n_pins=6), env, seed=1)
        half = int(2.0 * env.px_per_mm)
        return [scene.image[int(y) - half:int(y) + half, int(x) - half:int(x) + half] for x, y in scene.pins_px]

    plain, lit = holes("daylight"), holes("glossy-print")
    assert np.mean([h.mean() for h in lit]) > 1.5 * np.mean([h.mean() for h in plain])
    assert np.mean([h.std() for h in lit]) > 2 * np.mean([h.std() for h in plain])


def test_the_snap_fit_chain_renders_in_every_kind_of_environment(snap):
    rng = np.random.default_rng(0)
    for env in [*list(PRESETS.values())[::4], random_environment(rng), random_environment(rng)]:
        small = replace(env, image_size=(640, 480), px_per_mm=2.5)
        img = render_scene(s_curve_pins(snap), snap, small, seed=0).image
        assert img.shape == (480, 640) and img.dtype == np.uint8
        assert 5 < img.mean() < 250, env.name


def test_dark_rims_are_not_drawn_as_light_ones(snap):
    with pytest.raises(ValueError, match="white rims on black links"):
        render_scene(s_curve_pins(snap), replace(snap, fiducial_shade="dark"), BASE)
