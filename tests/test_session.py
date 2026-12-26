"""The in-memory session (bytes in, JSON out) that the website's TypeScript session is checked against."""
import json
from dataclasses import asdict

import numpy as np
import pytest

import splinelink.session as session_module
from splinelink.process import process_photo
from splinelink.session import SCHEMA, PhotoSession
from splinelink.synthetic import s_curve_pins, write_synthetic_photo


@pytest.fixture
def photo(spec, tmp_path):
    path = tmp_path / "chain.jpg"
    pins = s_curve_pins(spec)
    write_synthetic_photo(path, pins, spec, (2000, 1500))
    return path, pins


def options(spec, **more) -> dict:
    return {"chain": asdict(spec), **more}


def test_measures_bytes_and_returns_a_json_document(spec, photo):
    path, pins = photo
    s = PhotoSession.open(path.read_bytes(), "chain.jpg")
    doc = s.measure(options(spec, truth={"name": "truth.json", "pin_points": pins.tolist()}))
    json.dumps(doc)                                     # nothing in it but JSON types
    assert doc["schema"] == SCHEMA and doc["ok"] and doc["error"] is None
    assert doc["result"]["pins"] == spec.n_pins
    assert doc["result"]["focal_source"] == "exif"
    assert doc["result"]["truth"]["max_error_mm"] < 0.05
    assert len(doc["curve"]["points"]) == doc["result"]["curve_points"]
    assert [p["k"] for p in doc["view"]["pins"]] == list(range(spec.n_pins))
    assert (doc["view"]["width"], doc["view"]["height"]) == (2000, 1500)


def test_same_numbers_and_files_as_process_photo(spec, photo, tmp_path):
    path, _ = photo
    res = process_photo(path, spec, tmp_path / "out")
    s = PhotoSession.open(path.read_bytes(), path.name)
    doc = s.measure(options(spec))
    assert np.allclose(doc["curve"]["pins"], res.measurement.pins_mm, atol=1e-4)
    texts = s.outputs()
    for kind in ("json", "csv", "svg", "fusion_csv", "dxf"):
        assert res.outputs[kind].read_bytes().decode("utf-8") == texts[kind], kind
    assert texts["tsv"].startswith("x_mm\ty_mm\n")


def test_an_edit_measures_again_without_detecting_again(spec, photo, monkeypatch):
    path, _ = photo
    s = PhotoSession.open(path.read_bytes(), path.name)
    first = s.measure(options(spec))
    monkeypatch.setattr(session_module, "detect_fiducials",
                        lambda *a: pytest.fail("detected the same photo twice"))
    pin = first["view"]["pins"][0]
    doc = s.measure(options(spec, edits={"remove": [[pin["x"], pin["y"]]], "add": []}))
    assert doc["ok"] and doc["result"]["pins"] == spec.n_pins - 1
    assert doc["view"]["removed"] == [{"x": pin["x"], "y": pin["y"], "edit": 0}]
    side = s.measure(options(spec, side=[10.0, 10.0]))
    assert side["view"]["side_px"] == [10.0, 10.0]


def test_no_chain_is_a_document_not_an_exception(spec):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("L", (640, 480), 128).save(buf, "JPEG")
    s = PhotoSession.open(buf.getvalue(), "blank.jpg")
    doc = s.measure(options(spec))
    assert not doc["ok"] and "found 0 fiducials" in doc["error"]["message"]
    assert doc["result"] is None and doc["curve"] is None
    assert doc["view"]["pins"] == [] and doc["view"]["width"] == 640
    with pytest.raises(ValueError, match="no measurement yet"):
        s.outputs()


def test_bad_input_is_explained(spec, photo):
    path, _ = photo
    with pytest.raises(ValueError, match="notes.txt is not a photo"):
        PhotoSession.open(b"not a photo", "notes.txt")
    s = PhotoSession.open(path.read_bytes(), path.name)
    assert "must be an object with a chain" in s.measure({})["error"]["message"]
    assert "side must be" in s.measure(options(spec, side="left"))["error"]["message"]
    assert "between 5 and 500" in s.measure(options(spec, saved_focal_35mm=4000))["error"]["message"]
    assert "the chain is missing" in s.measure({"chain": {"pitch_mm": 10}})["error"]["message"]


def test_saved_focal_is_used_only_without_exif(spec, photo):
    path, _ = photo
    s = PhotoSession.open(path.read_bytes(), path.name)
    assert s.measure(options(spec, saved_focal_35mm=40))["result"]["focal_source"] == "exif"
    assert s.measure(options(spec, focal_override_35mm=40))["result"]["focal_source"] == "override"
    s.exif_focal_px = None
    assert s.measure(options(spec, saved_focal_35mm=40))["result"]["focal_source"] == "default"
    assert s.measure(options(spec))["result"]["focal_source"] == "estimated"


def _pins_px(doc) -> np.ndarray:
    return np.array([[p["x"], p["y"]] for p in doc["view"]["pins"]])


def test_search_px_finds_the_same_chain_in_its_box_without_searching_the_whole_photo(spec, photo):
    path, _ = photo
    whole = PhotoSession.open(path.read_bytes(), "chain.jpg").measure(options(spec))
    pins = _pins_px(whole)
    link = float(np.median(np.hypot(*np.diff(pins, axis=0).T)))
    box = [*(pins.min(axis=0) - 1.5 * link), *(pins.max(axis=0) + 1.5 * link)]
    s = PhotoSession.open(path.read_bytes(), "chain.jpg")
    doc = s.measure(options(spec, search_px=box))
    assert doc["ok"] and doc["result"]["pins"] == spec.n_pins
    assert s._detected is None                          # the whole photo was never searched
    assert np.abs(_pins_px(doc) - pins).max() < 0.01
    assert np.abs(np.array(doc["curve"]["points"]) - np.array(whole["curve"]["points"])).max() < 0.001


def test_search_px_off_the_chain_falls_back_to_the_whole_photo(spec, photo):
    path, _ = photo
    s = PhotoSession.open(path.read_bytes(), "chain.jpg")
    doc = s.measure(options(spec, search_px=[0, 0, 300, 300]))       # a corner with no chain
    assert doc["ok"] and doc["result"]["pins"] == spec.n_pins
    assert s._detected is not None


def test_a_failed_measure_leaves_no_curve_from_an_earlier_one(spec, photo):
    """A re-measure that fails, even in reading its options, has ok false and
    no curve: never the error beside the last good curve (the audit's H9)."""
    path, _ = photo
    s = PhotoSession.open(path.read_bytes(), "chain.jpg")
    assert s.measure(options(spec))["ok"]
    for bad in (options(spec, side="up"), {"chain": {k: v for k, v in asdict(spec).items() if k != "pitch_mm"}},
                options(spec, focal_override_35mm=600)):
        doc = s.measure(bad)
        assert not doc["ok"] and doc["error"] and doc["curve"] is None and doc["result"] is None
        assert s.last is None
    assert s.measure(options(spec))["ok"]                # and measures again after


def test_search_px_must_be_a_box(spec, photo):
    path, _ = photo
    doc = PhotoSession.open(path.read_bytes(), "chain.jpg").measure(options(spec, search_px=[1, 2, "x"]))
    assert not doc["ok"] and "search_px" in doc["error"]["message"]


def test_a_side_point_at_infinity_is_refused(spec, photo):
    """The audit's item 7: side [inf, 0] passed as a photo point."""
    path, _ = photo
    doc = PhotoSession.open(path.read_bytes(), "chain.jpg").measure(options(spec, side=["inf", 0]))
    assert not doc["ok"] and "side must be" in doc["error"]["message"]

