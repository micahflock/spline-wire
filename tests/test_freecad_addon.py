"""The FreeCAD add-on (freecad/splinelink): its copies of the Fusion add-in's files, and, where FreeCAD
is installed, Paste from splinelink run in FreeCAD itself.

The FreeCAD runs need freecadcmd: on PATH, or named by the FREECADCMD environment variable (FreeCAD
from conda-forge works: `micromamba create -p fc -c conda-forge freecad`, then FREECADCMD=fc/bin/freecadcmd).
CI has none, so they are skipped there.
"""
import json
import os
import shutil
import subprocess
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
ADDON = ROOT / "freecad" / "splinelink"
FUSION = ROOT / "fusion" / "splinelink"


def test_curvedata_is_the_fusion_addins():
    assert (ADDON / "splinelinkfc" / "curvedata.py").read_bytes() == (FUSION / "curvedata.py").read_bytes(), \
        "copy fusion/splinelink/curvedata.py to freecad/splinelink/splinelinkfc/"


def test_icon_is_the_fusion_addins():
    ours = ADDON / "splinelinkfc" / "icons" / "paste-from-splinelink.svg"
    assert ours.read_bytes() == (FUSION / "resources" / "paste-from-splinelink" / "icon.svg").read_bytes()


def test_package_version_matches():
    ns = {"p": "https://wiki.freecad.org/Package_Metadata"}
    version = ET.parse(ADDON / "package.xml").getroot().find("p:version", ns).text
    init = (ADDON / "splinelinkfc" / "__init__.py").read_text()
    assert f'__version__ = "{version}"' in init


def test_package_is_content_that_freecad_loads():
    """FreeCAD 1.0 and 1.1 run a package's InitGui.py only for its <workbench> content (FreeCADGuiInit.py)."""
    ns = {"p": "https://wiki.freecad.org/Package_Metadata"}
    content = ET.parse(ADDON / "package.xml").getroot().find("p:content", ns)
    assert [e.tag.split("}")[1] for e in content if isinstance(e.tag, str)] == ["workbench"]
    folder = content.find("p:workbench/p:subdirectory", ns).text
    assert (ADDON / folder / "InitGui.py").exists()


def _freecadcmd():
    return os.environ.get("FREECADCMD") or shutil.which("freecadcmd") or shutil.which("FreeCADCmd")


def _run_in_freecad(tmp_path, body):
    cmd = _freecadcmd()
    if not cmd:
        pytest.skip("FreeCAD is not installed (set FREECADCMD)")
    out = tmp_path / "out.json"
    script = tmp_path / "check.py"
    script.write_text(textwrap.dedent(f"""
        import json, sys
        sys.path.insert(0, {str(ADDON)!r})
        import FreeCAD as App, Part
        from splinelinkfc import sketch as S
        result = {{}}
    """) + textwrap.dedent(body) + f"\nopen({str(out)!r}, 'w').write(json.dumps(result))\n")
    run = subprocess.run([cmd, str(script)], capture_output=True, text=True, timeout=300)
    assert out.exists(), run.stdout + run.stderr
    return json.loads(out.read_text())


def test_paste_in_freecad(tmp_path):
    r = _run_in_freecad(tmp_path, """
        doc = App.newDocument("t")
        text = "x_mm\\ty_mm\\tcorner\\n0\\t0\\t0\\n10\\t5\\t0\\n20\\t3\\t1\\n30\\t3\\t1\\n40\\t10\\t0\\n50\\t0\\t0\\n60\\t4\\t0\\n"
        sk = S.paste(doc, text)
        geo = sk.Geometry
        result["kinds"] = [type(g).__name__ for g in geo]
        result["curve"] = [i for i, g in enumerate(geo) if not sk.getConstruction(i)]
        result["coincident"] = [[c.First, c.FirstPos, c.Second, c.SecondPos] for c in sk.Constraints if c.Type == "Coincident"]
        fit = [(0, 0), (10, 5), (20, 3), (30, 3), (40, 10), (50, 0), (60, 4)]
        shape = Part.Compound([g.toShape() for i, g in enumerate(geo) if not sk.getConstruction(i)])
        result["off_curve"] = max(shape.distToShape(Part.Vertex(App.Vector(x, y, 0)))[0] for x, y in fit)
        marks = [(round(g.X, 6), round(g.Y, 6)) for g in geo if isinstance(g, Part.Point)]
        result["marked"] = sorted(set(marks)) == sorted(set((float(x), float(y)) for x, y in fit))
        result["solve"] = sk.solve()
        result["undo"] = doc.UndoNames
        doc.undo()
        result["after_undo"] = [o.Name for o in doc.Objects]
        try:
            S.paste(doc, "no points here")
        except ValueError as err:
            result["error"] = str(err)
        result["undo_after_error"] = doc.UndoCount
        body = doc.addObject("PartDesign::Body", "Body")
        in_body = S.paste(doc, "x_cm\\ty_cm\\n0\\t0\\n1\\t1\\n2\\t0\\n3\\t1\\n", body=body)
        result["body"] = in_body.getParentGeoFeatureGroup().Name
        result["map_mode"] = in_body.MapMode
        result["cm"] = [round(in_body.Geometry[0].EndPoint.x, 6), round(in_body.Geometry[0].EndPoint.y, 6)]
    """)
    # Three pieces: a spline over points 0-2, a line 2-3, a spline over 3-6, joined end to start.
    assert [r["kinds"][i] for i in r["curve"]] == ["BSplineCurve", "LineSegment", "BSplineCurve"]
    a, b, c = r["curve"]
    assert r["coincident"] == [[a, 2, b, 1], [b, 2, c, 1]]
    assert r["off_curve"] < 1e-9
    assert r["marked"], "every measured point is a point in the sketch"
    assert r["solve"] == 0
    assert r["undo"] == ["Paste from splinelink"]
    assert r["after_undo"] == []
    assert r["error"].startswith("The clipboard has no points")
    assert r["undo_after_error"] == 0
    assert r["body"] == "Body" and r["map_mode"] == "FlatFace"
    assert r["cm"] == [30.0, 10.0]
