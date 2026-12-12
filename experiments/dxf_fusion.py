"""Which DXF does Fusion's Insert DXF take? Variants of one curve for the owner to try.

Fusion refused the site's DXF ("DXF file failed to insert", 2026-12-03, the Fusion run),
though ezdxf reads and audits it clean. The file is our own small R2000 writer
(splinelink/dxf.py, D19); it was never tried in Fusion before. These files bisect the cause:

  1-ours.dxf                  the site's file: our R2000, the spline and the points (the old writer:
                              round 1 ran at 010d54f; since then 1 and 2 come from the new one)
  2-ours-spline-only.dxf      the same without the POINT entities
  3-ezdxf-r2000.dxf           ezdxf's full R2000 document (layouts, viewports, all the tables), spline and points
  4-ezdxf-r2000-spline.dxf    the same without the points
  5-ezdxf-r2013.dxf           ezdxf's full R2013 document, spline and points
  6-r12-polyline.dxf          R12 (no SPLINE entity there): a polyline through the points, and the points

Reading the results: 1 fails and 2 loads → POINT entities; 1, 2 fail and 3 or 4 load → our file
lacks something ezdxf's has; 3-5 fail too → the spline itself (6 has none).
Every file: the same 14 points on a 30.2 mm arc (the 60.4 mm cylinder), in mm ($INSUNITS 4).

Results (the owner, 2026-12-03): 1 and 2 refused; 3, 4 and 5 loaded, the spline right but not
editable like one drawn in Fusion (no fit points to drag), the points loose beside it; 6 loaded,
a polyline. So our file lacked something of ezdxf's document, not the spline or the points:
the writers now put their entities into ezdxf's R2000 document (web/scripts/dxf_template.py).

Round 2 (--round 2), the new writer, and whether a spline can come in editable:

  7-new.dxf                   the writers' new file (ezdxf's document, our spline and points)
  8-new-fit-points.dxf        the same spline carrying its fit points too (74, 11/21/31), as AutoCAD's do
  9-new-fit-points-only.dxf   a spline of fit points alone (no control points or knots)

    uv run python experiments/dxf_fusion.py [--round 2] [OUT_DIR]     # default out/dxf-fusion/
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import ezdxf
import numpy as np
from ezdxf.math import BSpline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from splinelink.dxf import cad_spline, dxf_text  # noqa: E402


def curve() -> np.ndarray:
    a = np.linspace(0.3, 2.6, 14)
    return np.c_[30.2 * np.cos(a), 30.2 * np.sin(a)]


def without_points(text: str) -> str:
    """Our file with its POINT entities taken out (each is 0/POINT up to the next 0 tag)."""
    return re.sub(r"  0\nPOINT\n(?:(?!  0\n).*\n.*\n)*", "", text)


def ezdxf_doc(version: str, pts: np.ndarray, points: bool) -> ezdxf.document.Drawing:
    doc = ezdxf.new(version, setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$MEASUREMENT"] = 1
    doc.layers.add("CURVE", color=7)
    doc.layers.add("CURVE_POINTS", color=1)
    msp = doc.modelspace()
    knots, control = cad_spline(pts)
    spline = msp.add_spline(dxfattribs={"layer": "CURVE"})
    spline.apply_construction_tool(BSpline([(x, y, 0) for x, y in control], order=4, knots=list(knots)))
    if points:
        for x, y in pts:
            msp.add_point((x, y), dxfattribs={"layer": "CURVE_POINTS"})
    return doc


def r12(pts: np.ndarray) -> ezdxf.document.Drawing:
    doc = ezdxf.new("R12")
    doc.units = ezdxf.units.MM
    doc.layers.add("CURVE", color=7)
    doc.layers.add("CURVE_POINTS", color=1)
    msp = doc.modelspace()
    msp.add_polyline2d([tuple(p) for p in pts], dxfattribs={"layer": "CURVE"})
    for x, y in pts:
        msp.add_point((x, y), dxfattribs={"layer": "CURVE_POINTS"})
    return doc


def round_2(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pts = curve()
    new = dxf_text(pts)
    (out / "7-new.dxf").write_text(new, newline="\n")
    ezdxf.options.write_fixed_meta_data_for_testing = True
    doc = ezdxf.read(io.StringIO(new))
    spline = next(e for e in doc.modelspace() if e.dxftype() == "SPLINE")
    spline.fit_points = [(x, y, 0) for x, y in pts]
    doc.saveas(out / "8-new-fit-points.dxf")
    doc = ezdxf.read(io.StringIO(new))
    msp = doc.modelspace()
    old = next(e for e in msp if e.dxftype() == "SPLINE")
    msp.add_spline([(x, y, 0) for x, y in pts], degree=3, dxfattribs={"layer": "CURVE"})
    msp.delete_entity(old)
    doc.saveas(out / "9-new-fit-points-only.dxf")
    report(out, "[789]-*.dxf")


def report(out: Path, pattern: str) -> None:
    for f in sorted(out.glob(pattern)):
        doc = ezdxf.readfile(f)
        kinds = sorted({e.dxftype() for e in doc.modelspace()})
        sp = next((e for e in doc.modelspace() if e.dxftype() == "SPLINE"), None)
        detail = f"control {sp.dxf.n_control_points}, fit {sp.dxf.n_fit_points}" if sp else ""
        print(f"{f.name:28} {f.stat().st_size:6d} B  {doc.dxfversion}  {', '.join(kinds)}  {detail}")


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pts = curve()
    ours = dxf_text(pts)
    (out / "1-ours.dxf").write_text(ours, newline="\n")
    (out / "2-ours-spline-only.dxf").write_text(without_points(ours), newline="\n")
    ezdxf_doc("R2000", pts, True).saveas(out / "3-ezdxf-r2000.dxf")
    ezdxf_doc("R2000", pts, False).saveas(out / "4-ezdxf-r2000-spline.dxf")
    ezdxf_doc("R2013", pts, True).saveas(out / "5-ezdxf-r2013.dxf")
    r12(pts).saveas(out / "6-r12-polyline.dxf")
    report(out, "[1-6]-*.dxf")


if __name__ == "__main__":
    args = sys.argv[1:]
    second = args[:2] == ["--round", "2"]
    out = Path((args[2:] if second else args)[0]) if (args[2:] if second else args) else Path("out/dxf-fusion")
    (round_2 if second else main)(out)
