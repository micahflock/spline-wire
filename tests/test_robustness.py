"""End to end on realistic photos that broke the original detector, of the
O-ring chain with dots and rings, and on hard ones of the snap-fit chain.

Each scene comes from splinelink/scene.py at a reduced size (3 MP) to keep
the suite fast; experiments/cv_benchmark.py runs the full-size sweep of the
snap-fit chain.
"""
from dataclasses import replace

import numpy as np
import pytest

from splinelink.chain import default_chain_path, load_chain_spec, pins_from_turns
from splinelink.pipeline import compare_to_truth, measure
from splinelink.scene import BAD_PRINT, PRESETS, render_scene
from splinelink.synthetic import circle_wrap_pins, s_curve_pins

SIZE = dict(image_size=(2000, 1500))


def _measure(spec, env, pins, seed=0):
    scene = render_scene(pins, spec, env, seed=seed)
    m = measure(scene.image, spec, scene.focal_px)
    return scene, m


def _assert_whole_chain(m, scene, pins, max_mm=0.1):
    assert len(m.order.indices) == len(pins) and not m.order.gaps
    got = m.pins_px
    d = np.linalg.norm(got[:, None] - scene.pins_px[None], axis=2)
    assert d.min(axis=1).max() < 1.5, "a pin in the chain is not a true pin"
    assert compare_to_truth(m.pins_mm, pins)["max_error_mm"] < max_mm


@pytest.mark.parametrize("name, overrides", [
    # Extrusion lines catching a lamp, which bridged rings to the white rim.
    ("grey-table", dict(tilt_direction_deg=224.0, roll_deg=132.0)),
    # A shadow edge across the chain.
    ("shadow", dict(tilt_direction_deg=224.0, roll_deg=132.0)),
    # Close up: seam blobs a few pixels high failed the strict ellipse test.
    ("close", dict(px_per_mm=15.0)),
    # Over-extruded, wobbly, blobby print.
    ("bad-print", {}),
    # Black links on a black table.
    ("black-table", {}),
])
def test_hard_lighting_and_prints(spec, name, overrides):
    env = replace(PRESETS[name], **{**SIZE, "px_per_mm": 7.0, **overrides})
    pins = s_curve_pins(spec)
    scene, m = _measure(spec, env, pins, seed=2)
    _assert_whole_chain(m, scene, pins)


def test_printed_letters_are_not_pins(spec):
    """A printed page: 'O', '0', '@' are ring-like (dark on light, many sizes)."""
    env = replace(PRESETS["text"], **SIZE, px_per_mm=7.0)
    pins = circle_wrap_pins(spec, 30.0)
    scene, m = _measure(spec, env, pins, seed=1)
    assert len(m.fiducials) > 30                   # plenty of look-alikes were detected...
    _assert_whole_chain(m, scene, pins)           # ...and none made it into the chain


def test_washers_near_the_chain_end_are_not_pins(spec):
    """Clutter always puts one washer in line with a chain end, 1-2 pitches out."""
    env = replace(PRESETS["clutter"], **SIZE, px_per_mm=7.0)
    pins = s_curve_pins(spec)
    for seed in (0, 1):
        scene, m = _measure(spec, env, pins, seed=seed)
        _assert_whole_chain(m, scene, pins)


def test_matte_filament_survives_the_lamp_reflection(spec):
    env = replace(PRESETS["glare-matte"], **SIZE, px_per_mm=7.0)
    pins = s_curve_pins(spec)
    scene, m = _measure(spec, env, pins)
    _assert_whole_chain(m, scene, pins)


def test_bad_print_is_still_accurate(spec):
    env = replace(PRESETS["daylight"], **SIZE, px_per_mm=7.0, print_quality=BAD_PRINT, tilt_deg=30.0)
    pins = circle_wrap_pins(spec, 45.0, concave=True)
    scene, m = _measure(spec, env, pins, seed=4)
    _assert_whole_chain(m, scene, pins, max_mm=0.15)


def test_woven_fabric_close_up_is_measured_in_seconds(dot_spec):
    """Fabric at 18 px/mm resolves into thousands of dot-like spots (here
    over 7,000 candidates; a 12 MP photo has up to 46,000). Detection used
    to compare each with every other, and ordering built tables of every
    pair: minutes and gigabytes. Only the largest candidates are refined
    now, and ordering starts from the most end-like detections."""
    import time

    from splinelink.detect import _MAX_CANDIDATES, detect_dots
    env = replace(PRESETS["fabric"], **SIZE, px_per_mm=18.0)
    pins = circle_wrap_pins(dot_spec, 30.0)
    scene = render_scene(pins, dot_spec, env, seed=1)
    t = time.perf_counter()
    found = detect_dots(scene.image)
    m = measure(scene.image, dot_spec, scene.focal_px, detected=found)
    seconds = time.perf_counter() - t
    assert 600 < len(found) <= _MAX_CANDIDATES          # busy enough to bound both stages
    _assert_whole_chain(m, scene, pins, max_mm=0.05)
    assert seconds < 30.0, f"{seconds:.1f} s"


@pytest.mark.parametrize("name", ["black-table", "text", "clutter", "bad-print", "glare-matte", "worst"])
def test_the_snap_fit_chain_in_hard_conditions(name):
    snap = load_chain_spec(default_chain_path())
    pins = pins_from_turns(snap.pitch_mm, np.radians([20, 35, -10, -40, 60, 15, -25, 90, -30, 10, -95]))
    env = replace(PRESETS[name], **SIZE, px_per_mm=7.0)
    scene, m = _measure(snap, env, pins, seed=1)
    _assert_whole_chain(m, scene, pins)
