"""Reading Copy points' table: the part the splinelink add-ins for Fusion, FreeCAD and Blender share.

This file is fusion/splinelink/curvedata.py. FreeCAD's add-on (freecad/splinelink/splinelinkfc/)
and Blender's extension (blender/splinelink/) carry byte-identical copies, and their tests fail if a
copy differs: change this one, then copy it. What only Fusion uses is in the Fusion add-in's own
modules (clipboard.py, palettedata.py), so this holds only what all three use.

Pure Python with no program's imports, so it can be unit-tested outside each program.
"""
from __future__ import annotations

import math
import re

MM_PER_UNIT = {"mm": 1.0, "cm": 10.0, "in": 25.4}
# What a curve may hold, pasted or sent by the palette: Fusion, FreeCAD and Blender all choke on
# NaN, on huge numbers and on two points at one place.
MAX_POINTS = 2000
MAX_COORD_MM = 1e5
_SEPARATORS = re.compile(r"[\t,; ]+")
_UNIT = re.compile(r"(?<![a-z])(mm|cm|in|inch|inches)(?![a-z])")


def parse_table(text: str) -> tuple[list[tuple[float, float]], list[int]]:
    """Points in mm from a pasted table, and the indices of its sharp corners.

    One point per line: two or three numbers separated by tabs, commas,
    semicolons or spaces. Other lines, like a header, are skipped. Units default
    to mm; a header mentioning cm or in (e.g. "x_cm", "X (in)", "inches")
    switches them. A third number is a z value and is ignored, unless the
    header's last column is "corner" (splinelink's Copy points with sharp
    corners): then 1 marks a corner, where the curve breaks into two splines.

    ValueError, for a person, if a number isn't finite or is beyond MAX_COORD_MM,
    or there are fewer than 2 or more than MAX_POINTS points. A point at the same
    place as the one before it is dropped (a corner on it stays, on the one kept).
    """
    scale = 1.0
    corner_column = False
    points: list[tuple[float, float]] = []
    corners: list[int] = []
    for number, line in enumerate((text or "").replace("\ufeff", "").splitlines(), 1):
        fields = [f for f in _SEPARATORS.split(line.strip()) if f]
        values = _floats(fields)
        if values is None or not 2 <= len(values) <= 3:
            if not points:
                unit = _unit_scale(line)
                if unit is not None:
                    scale = unit
                if len(fields) >= 3 and fields[-1].lower() == "corner":
                    corner_column = True
            continue
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"Line {number} of the clipboard has a number that isn't one (nan or inf). "
                             "Copy the points on the splinelink page again.")
        x, y = values[0] * scale, values[1] * scale
        if abs(x) > MAX_COORD_MM or abs(y) > MAX_COORD_MM:
            raise ValueError(f"Line {number} of the clipboard has a point more than {MAX_COORD_MM:g} mm "
                             "from the origin: is it the table you meant to copy?")
        corner = corner_column and len(values) == 3 and values[2] == 1
        if points and points[-1] == (x, y):
            if corner and (not corners or corners[-1] != len(points) - 1):
                corners.append(len(points) - 1)       # the corner stays, on the point kept
            continue
        if len(points) == MAX_POINTS:
            raise ValueError(f"The clipboard has more than {MAX_POINTS} points: paste a shorter curve.")
        if corner:
            corners.append(len(points))
        points.append((x, y))
    if len(points) < 2:
        raise ValueError(
            "The clipboard has no points. On the splinelink page, select a curve "
            "and click Copy points, then try again."
        )
    return points, [i for i in corners if 0 < i < len(points) - 1]


def _unit_scale(line: str) -> float | None:
    """Millimetres per unit, if a header line names a unit. mm or cm win over
    "in", which is also a word: "points in mm" is not inches."""
    named = set(_UNIT.findall(line.lower()))
    for unit in ("mm", "cm"):
        if unit in named:
            return MM_PER_UNIT[unit]
    return MM_PER_UNIT["in"] if named else None


def _floats(fields: list[str]) -> list[float] | None:
    try:
        return [float(f) for f in fields]
    except ValueError:
        return None
