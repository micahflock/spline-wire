"""Which DXF does Fusion's Insert DXF take? Variants of one curve for the owner to try.

Fusion refused the site's DXF ("DXF file failed to insert", 2026-12-03, the Fusion run),
though ezdxf reads and audits it clean. The file is our own small R2000 writer
(splinewire/dxf.py, D19); it was never tried in Fusion before. These files bisect the cause:

  1-ours.dxf                  the site's file: our R2000, the spline and the points
  2-ours-spline-only.dxf      the same without the POINT entities
  3-ezdxf-r2000.dxf           ezdxf's full R2000 document (layouts, viewports, all the tables), spline and points
  4-ezdxf-r2000-spline.dxf    the same without the points
  5-ezdxf-r2013.dxf           ezdxf's full R2013 document, spline and points
  6-r12-polyline.dxf          R12 (no SPLINE entity there): a polyline through the points, and the points

Reading the results: 1 fails and 2 loads → POINT entities; 1, 2 fail and 3 or 4 load → our file
lacks something ezdxf's has; 3-5 fail too → the spline itself (6 has none).
Every file: the same 14 points on a 30.2 mm arc (the 60.4 mm cylinder), in mm ($INSUNITS 4).

    uv run python experiments/dxf_fusion.py [OUT_DIR]     # default out/dxf-fusion/
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import ezdxf
import numpy as np
from ezdxf.math import BSpline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from splinewire.dxf import cad_spline, dxf_text  # noqa: E402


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
    for f in sorted(out.glob("*.dxf")):
        doc = ezdxf.readfile(f)
        kinds = sorted({e.dxftype() for e in doc.modelspace()})
        print(f"{f.name:28} {f.stat().st_size:6d} B  {doc.dxfversion}  {', '.join(kinds)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out/dxf-fusion"))
