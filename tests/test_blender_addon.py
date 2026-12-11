"""The Blender add-on (blender/splinewire): its copy of the Fusion add-in's parser, the Bézier handles
against SciPy's spline (the one splinewire/contact.py draws), and, where Blender's Python module is
installed, the operator run in Blender.

The Blender runs need a Python with bpy (`uv venv -p 3.11 bpy && uv pip install -p bpy bpy`, then
BLENDER_PYTHON=bpy/bin/python) or a blender binary on PATH or in BLENDER. CI has neither, so they
are skipped there.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import textwrap
import tomllib
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).parent.parent
ADDON = ROOT / "blender" / "splinewire"


def _geometry():
    spec = importlib.util.spec_from_file_location("splinewire_blender_geometry", ADDON / "geometry.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bezier(p0, p1, p2, p3, u):
    v = 1 - u
    return (v ** 3)[:, None] * p0 + (3 * v * v * u)[:, None] * p1 + (3 * v * u * u)[:, None] * p2 + (u ** 3)[:, None] * p3


def test_curvedata_is_the_fusion_addins():
    assert (ADDON / "curvedata.py").read_bytes() == (ROOT / "fusion" / "splinewire" / "curvedata.py").read_bytes(), \
        "copy fusion/splinewire/curvedata.py to blender/splinewire/"


def test_manifest():
    m = tomllib.loads((ADDON / "blender_manifest.toml").read_text())
    assert m["id"] == "splinewire" and m["type"] == "add-on" and m["license"] == ["SPDX:MIT"]
    assert "clipboard" in m["permissions"]


@pytest.mark.parametrize("points", [
    [[0, 0], [10, 5], [18, -2]],
    [[0, 0], [9.5, 3], [17, 10], [21, 19.5]],
    [[0, 0], [13, 0.4], [25.8, 3.1], [37.6, 8.5], [47.9, 16.4], [55.6, 26.8], [60, 39]],
])
def test_handles_are_scipys_spline(points):
    p = np.array(points, dtype=float)
    left, right = _geometry().bezier_handles(p)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    spline = CubicSpline(s, p, bc_type="not-a-knot")
    u = np.linspace(0, 1, 11)
    for i in range(len(p) - 1):
        ours = _bezier(p[i], right[i], left[i + 1], p[i + 1], u)
        np.testing.assert_allclose(ours, spline(s[i] + u * (s[i + 1] - s[i])), atol=1e-9)
    # The outer handles continue the curve's tangent at its ends.
    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]
    assert abs(cross(p[0] - left[0], right[0] - p[0])) < 1e-9
    assert abs(cross(p[-1] - left[-1], right[-1] - p[-1])) < 1e-9


def test_two_points_are_straight():
    left, right = _geometry().bezier_handles([[0, 0], [3, 6]])
    np.testing.assert_allclose(right[0], [1, 2])
    np.testing.assert_allclose(left[1], [2, 4])


def _run_in_blender(tmp_path, body):
    python = os.environ.get("BLENDER_PYTHON")
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not python and not blender:
        pytest.skip("Blender is not installed (set BLENDER_PYTHON or BLENDER)")
    out = tmp_path / "out.json"
    script = tmp_path / "check.py"
    script.write_text(textwrap.dedent(f"""
        import json, sys
        import bpy
        sys.path.insert(0, {str(ADDON.parent)!r})
        import splinewire
        splinewire.register()
        result = {{}}
    """) + textwrap.dedent(body) + f"\nopen({str(out)!r}, 'w').write(json.dumps(result))\n")
    cmd = [python, str(script)] if python else [blender, "--background", "--factory-startup", "--python", str(script)]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert out.exists(), run.stdout + run.stderr
    return json.loads(out.read_text())


def test_paste_in_blender(tmp_path):
    r = _run_in_blender(tmp_path, """
        text = "x_mm\\ty_mm\\tcorner\\n0\\t0\\t0\\n10\\t5\\t0\\n20\\t3\\t1\\n30\\t3\\t1\\n40\\t10\\t0\\n50\\t0\\t0\\n60\\t4\\t0\\n"
        bpy.context.scene.cursor.location = (1, 2, 3)
        result["op"] = list(bpy.ops.curve.splinewire_paste(text=text))
        obj = bpy.context.active_object
        result["location"] = list(obj.location)
        sp = obj.data.splines[0]
        result["type"] = sp.type
        result["points"] = [[p.co.x, p.co.y, p.co.z] for p in sp.bezier_points]
        result["left"] = [[p.handle_left.x, p.handle_left.y] for p in sp.bezier_points]
        result["right"] = [[p.handle_right.x, p.handle_right.y] for p in sp.bezier_points]
        result["kinds"] = [p.handle_left_type for p in sp.bezier_points]
        bpy.context.scene.unit_settings.scale_length = 0.001
        bpy.ops.curve.splinewire_paste(text=text, spline_type="POLY")
        poly = bpy.context.active_object.data.splines[0]
        result["poly"] = [poly.type, [list(p.co)[:2] for p in poly.points]]
        result["objects"] = len([o for o in bpy.data.objects if o.name.startswith("splinewire")])
        try:
            bpy.ops.curve.splinewire_paste(text="no points")
        except RuntimeError as err:
            result["error"] = str(err)
    """)
    pts = [[0, 0], [10, 5], [20, 3], [30, 3], [40, 10], [50, 0], [60, 4]]
    assert r["op"] == ["FINISHED"]
    assert r["location"] == [1, 2, 3]
    assert r["type"] == "BEZIER"
    np.testing.assert_allclose(np.array(r["points"]), np.array([[x / 1000, y / 1000, 0] for x, y in pts]), atol=1e-7)
    assert r["kinds"] == ["ALIGNED", "ALIGNED", "FREE", "FREE", "ALIGNED", "ALIGNED", "ALIGNED"]
    geometry = _geometry()
    first = geometry.bezier_handles(np.array(pts[:3]) / 1000)
    last = geometry.bezier_handles(np.array(pts[3:]) / 1000)
    left, right = np.array(r["left"]), np.array(r["right"])
    np.testing.assert_allclose(left[:3], first[0], atol=1e-7)         # stored as made, not recomputed
    np.testing.assert_allclose(right[:2], first[1][:2], atol=1e-7)
    np.testing.assert_allclose(right[2], [20 / 1000 + 10 / 3000, 3 / 1000], atol=1e-7)   # along the straight stretch
    np.testing.assert_allclose(left[3], [30 / 1000 - 10 / 3000, 3 / 1000], atol=1e-7)
    np.testing.assert_allclose(right[3:], last[1], atol=1e-7)
    np.testing.assert_allclose(left[4:], last[0][1:], atol=1e-7)
    assert r["poly"][0] == "POLY"
    np.testing.assert_allclose(np.array(r["poly"][1]), np.array(pts, dtype=float), atol=1e-5)   # mm scene: the numbers as they are
    assert r["objects"] == 2
    assert "The clipboard has no points" in r["error"]


def test_handles_for_many_points_are_scipys_spline_in_linear_memory():
    """The audit (2026-12-11, H23): the system was solved as a dense n x n matrix (800 MB for 10,000
    points). Now O(n), and the same spline."""
    rng = np.random.default_rng(3)
    p = np.cumsum(rng.uniform(0.5, 1.5, (3000, 2)) * [1, rng.choice([-1, 1])], axis=0)
    left, right = _geometry().bezier_handles(p)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    d = CubicSpline(s, p, bc_type="not-a-knot")(s, 1)
    h = np.diff(s)[:, None] / 3
    np.testing.assert_allclose(right[:-1], p[:-1] + d[:-1] * h, atol=1e-7)
    np.testing.assert_allclose(left[1:], p[1:] - d[1:] * h, atol=1e-7)


def test_an_excluded_collection_and_a_failure_leave_nothing_behind(tmp_path):
    """The audit (2026-12-11, item 18): an object linked into a collection excluded from the view layer
    can't be selected, and the failure left an orphan curve."""
    r = _run_in_blender(tmp_path, """
        text = "x_mm\\ty_mm\\n0\\t0\\n10\\t5\\n20\\t3\\n"
        hidden = bpy.data.collections.new("hidden")
        bpy.context.scene.collection.children.link(hidden)
        layer = bpy.context.view_layer.layer_collection.children["hidden"]
        layer.exclude = True
        bpy.context.view_layer.active_layer_collection = layer
        curves = len(bpy.data.curves)
        result["op"] = list(bpy.ops.curve.splinewire_paste(text=text))
        obj = bpy.context.active_object
        result["in_scene"] = obj.name in bpy.context.scene.collection.objects
        result["selected"] = obj.select_get()
        result["new_curves"] = len(bpy.data.curves) - curves
        import splinewire as S
        before = (len(bpy.data.curves), len(bpy.data.objects))
        try:
            S.add_curve(bpy.context, [(0, 0), (1, 1)], [], 0.001, spline_type="NOT A TYPE")
        except Exception as err:
            result["failed"] = type(err).__name__
        result["left_behind"] = [len(bpy.data.curves) - before[0], len(bpy.data.objects) - before[1]]
    """)
    assert r["op"] == ["FINISHED"] and r["in_scene"] and r["selected"] and r["new_curves"] == 1
    assert r["failed"] and r["left_behind"] == [0, 0]
    # (Blender without a window has no clipboard, so the redo panel's snapshot is checked by hand.)
