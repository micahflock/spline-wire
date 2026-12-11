"""The curve as a DXF: one cubic spline through the curve points (layer CURVE) and the
points themselves (layer CURVE_POINTS), in mm.

DXF R2000 (AC1015). Everything but the entities is ezdxf's R2000 document, made once with
fixed metadata (splinewire/dxf_template.py, web/scripts/dxf_template.py): $INSUNITS = mm so
importers don't guess the scale, and nothing that depends on the time, so the same curve gives
the same file, here and in the browser (web/src/pipeline/dxf.ts writes it byte for byte;
decision D19 in docs/web-build.md). From 2026-11-18 the rest of the file was a minimal one of
our own (the tables, two blocks, a root dictionary), which ezdxf read but Fusion's Insert DXF
refused (the Fusion run, 2026-12-03, experiments/dxf_fusion.py); ezdxf's full document loaded.

The spline is built as CAD programs build one from fit points, so it passes
through every point: a cubic B-spline by global interpolation, knots at the
points' chord-length parameters, the second derivative zero at both ends
(Piegl & Tiller, The NURBS Book, 9.2.1 with (3.9)/(3.10); the construction
ezdxf's add_cad_spline_control_frame uses). Coordinates are written to 1 nm
(6 decimals), knots to 9 decimals.
"""
from __future__ import annotations

import numpy as np

from splinewire import dxf_template as T


def dxf_text(curve_points_mm) -> str:
    """The DXF file's text for a curve through the points (mm)."""
    pts = np.asarray(curve_points_mm, dtype=float).reshape(-1, 2)
    tags: list[tuple[int, str]] = []
    add = tags.append
    handle = T.FIRST_HANDLE
    if len(distinct_points(pts)) >= 2:
        knots, control = cad_spline(pts)
        for code, value in ((0, "SPLINE"), (5, f"{handle:X}"), (330, T.MODEL_RECORD), (100, "AcDbEntity"),
                            (8, "CURVE"), (100, "AcDbSpline"), (210, "0.0"), (220, "0.0"), (230, "1.0"),
                            (70, "8"), (71, "3"), (72, str(len(knots))), (73, str(len(control))), (74, "0")):
            add((code, value))
        for k in knots:
            add((40, _num(k, 9)))
        for x, y in control:
            add((10, _num(x, 6)))
            add((20, _num(y, 6)))
            add((30, "0.0"))
        handle += 1
    for x, y in pts:
        for code, value in ((0, "POINT"), (5, f"{handle:X}"), (330, T.MODEL_RECORD), (100, "AcDbEntity"),
                            (8, "CURVE_POINTS"), (100, "AcDbPoint"), (10, _num(x, 6)), (20, _num(y, 6)), (30, "0.0")):
            add((code, value))
        handle += 1
    entities = "".join(f"{code:>3}\n{value}\n" for code, value in tags)
    return f"{T.HEAD_1}{handle:X}{T.HEAD_2}{entities}{T.TAIL}"


def _num(x: float, digits: int) -> str:
    s = f"{x:.{digits}f}"
    return s[1:] if s.startswith("-") and not s.strip("-0.") else s       # no "-0.000000"


SAME_POINT_MM = 1e-9


def distinct_points(points_mm) -> np.ndarray:
    """The points without any that repeats the one before it (within 1 pm): a
    repeated point gives two equal parameters, and the spline's system no
    solution (a LinAlgError in numpy, NaN in TypeScript)."""
    pts = np.asarray(points_mm, dtype=float).reshape(-1, 2)
    if len(pts) < 2:
        return pts
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > SAME_POINT_MM]
    return pts[keep]


def cad_spline(points_mm) -> tuple[np.ndarray, np.ndarray]:
    """Knots and control points of the cubic B-spline through the points:
    chord-length parameters, the interior ones as knots, the second
    derivative zero at both ends. A point that repeats the one before it is
    left out; fewer than two distinct points have no spline (ValueError)."""
    pts = distinct_points(points_mm)
    if len(pts) < 2:
        raise ValueError("a spline needs at least 2 distinct points")
    n = len(pts) - 1
    p = 3
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    t = np.r_[0.0, np.cumsum(d)[:-1] / d.sum(), 1.0]
    knots = np.r_[[0.0] * 4, t[1:n], [1.0] * 4]
    count = n + 3
    rows = [_basis(knots, count, u) for u in t]
    up1, up2 = knots[p + 1], knots[p + 2]
    f1 = p * (p - 1) / up1
    c1 = np.r_[f1 / up1, -f1 * (up1 + up2) / (up1 * up2), f1 / up2, np.zeros(n)]
    m = len(knots) - 1
    ump1, ump2 = knots[m - p - 1], knots[m - p - 2]
    f2 = p * (p - 1) / (1.0 - ump1)
    c2 = np.r_[np.zeros(n), f2 / (1.0 - ump2), -f2 * (2.0 - ump1 - ump2) / (1.0 - ump1) / (1.0 - ump2), f2 / (1.0 - ump1)]
    rows.insert(1, c1)
    rows.insert(len(rows) - 1, c2)
    rhs = np.vstack([pts[:1], [[0.0, 0.0]], pts[1:-1], [[0.0, 0.0]], pts[-1:]]) if n >= 1 else pts
    return knots, np.linalg.solve(np.array(rows), rhs)


def _basis(knots: np.ndarray, count: int, u: float) -> np.ndarray:
    """The count cubic basis functions at u (Cox-de Boor, Piegl & Tiller A2.2)."""
    p = 3
    span = count - 1 if u >= knots[count] else int(np.searchsorted(knots, u, side="right")) - 1
    span = max(p, min(span, count - 1))
    N = [1.0, 0.0, 0.0, 0.0]
    left, right = [0.0] * 4, [0.0] * 4
    for j in range(1, p + 1):
        left[j] = u - knots[span + 1 - j]
        right[j] = knots[span + j] - u
        saved = 0.0
        for r in range(j):
            temp = N[r] / (right[r + 1] + left[j - r])
            N[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        N[j] = saved
    row = np.zeros(count)
    row[span - p:span + 1] = N
    return row
