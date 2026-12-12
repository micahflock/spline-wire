"""The Onshape custom feature (onshape/splinelink.fs): its Points box parser, transliterated to Python.

FeatureScript can't run here, so `splinelink_table` below follows splinelinkTable and the functions it
calls line for line (match() is a whole-string match, as FeatureScript's is), and the tests check it
against the Fusion add-in's parser (fusion/splinelink/curvedata.py) on what Copy points copies: with
its line breaks, with them turned into spaces, and with them dropped, as a browser may do on pasting
into a one-line box (the pre-release audit, 2026-12-11, B3). A change to the .fs file's parsing goes
here too. Whether the .fs file compiles, and how Onshape's box takes a paste, only Onshape can tell
(onshape/README.md).
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
FS = (ROOT / "onshape" / "splinelink.fs").read_text(encoding="utf-8")
sys.path.insert(0, str(ROOT / "fusion" / "splinelink"))
try:
    import curvedata
finally:
    sys.path.pop(0)

NUMBER = r"[-+]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][-+]?[0-9]+)?"
FIXED = r"[-+]?[0-9]+\.[0-9]{4}"
MAX_POINTS, MAX_MM = 2000, 1e5


class RegenError(Exception):
    pass


def match(s, rx):
    m = re.fullmatch(rx, s, re.S)
    return (True, [m.group(0), *m.groups()]) if m else (False, [])


def fields_of(line):
    return [f for f in re.split("[\t,; ﻿]+", line) if f != ""]


def numbers(fields):
    if not fields:
        return None
    if not all(match(f, NUMBER)[0] for f in fields):
        return None
    return [float(f) for f in fields]


def unit(header):
    named = set()
    for field in header:
        for word in re.split("[^A-Za-z]+", field):
            if match(word, "[mM][mM]")[0]:
                named.add("mm")
            elif match(word, "[cC][mM]")[0]:
                named.add("cm")
            elif match(word, "[iI][nN]|[iI][nN][cC][hH]|[iI][nN][cC][hH][eE][sS]")[0]:
                named.add("in")
    return 1 if "mm" in named else 10 if "cm" in named else 25.4 if "in" in named else None


def header_of(fields, head):
    out = dict(head)
    u = unit(fields)
    if u is not None:
        out["scale"] = u
    if fields and match(fields[-1], "[cC][oO][rR][nN][eE][rR]")[0]:
        out["corner"], out["columns"] = True, 3
    elif len(fields) in (2, 3) and not any(match(f, NUMBER)[0] for f in fields):
        out["columns"] = len(fields)
    return out


def one_line(fields):
    start, glued, first = -1, "", ""
    for i, f in enumerate(fields):
        ok, c = match(f, f"(.*?)({FIXED}.*)")
        if ok:
            start, glued, first = i, c[1], c[2]
            break
    if start < 0:
        for i, f in enumerate(fields):
            if match(f, NUMBER)[0]:
                start, first = i, f
                break
    header = fields[:len(fields) if start < 0 else start]
    if glued != "":
        header = header + [glued]
    head = header_of(header, {"scale": 1, "corner": False, "columns": 2})
    rows = []
    if start < 0:
        return head, rows
    pending = fields[start:]
    pending[0] = first
    row, carry, i = [], "", 0
    while i < len(pending) or carry != "":
        t = carry
        if carry == "":
            t = pending[i]
            i += 1
        carry = ""
        if head["corner"] and len(row) == 2:
            ok, c = match(t, f"([01])({FIXED}.*)")
            if match(t, "[01]")[0]:
                row.append(float(t))
            elif ok:
                row.append(float(c[1]))
                carry = c[2]
            elif match(t, NUMBER)[0]:
                row.append(float(t))
            else:
                raise RegenError("words among its numbers")
        elif match(t, NUMBER)[0]:
            row.append(float(t))
        else:
            ok, g = match(t, f"({FIXED})([-+]?[0-9.].*)")
            if not ok:
                raise RegenError("numbers ran together")
            row.append(float(g[1]))
            carry = g[2]
        if len(row) == head["columns"]:
            rows.append(row)
            row = []
    if row:
        raise RegenError("part way through a point")
    return head, rows


def to_points(rows, head):
    points, corners = [], []
    for row in rows:
        x, y = row[0] * head["scale"], row[1] * head["scale"]
        if abs(x) > MAX_MM or abs(y) > MAX_MM:
            raise RegenError("more than 100 m")
        corner = head["corner"] and len(row) == 3 and row[2] == 1
        n = len(points)
        if n > 0 and points[-1] == (x, y):
            if corner and (not corners or corners[-1] != n - 1):
                corners.append(n - 1)
            continue
        if n == MAX_POINTS:
            raise RegenError("more than 2000 points")
        if corner:
            corners.append(n)
        points.append((x, y))
    if len(points) < 2:
        raise RegenError("No points yet")
    return points, [i for i in corners if 0 < i < len(points) - 1]


def splinelink_table(text):
    lines = [line for line in re.split("\r\n|\r|\n", text) if fields_of(line)]
    head, rows = {"scale": 1, "corner": False, "columns": 2}, []
    if len(lines) == 1:
        head, rows = one_line(fields_of(lines[0]))
    else:
        for line in lines:
            f = fields_of(line)
            v = numbers(f)
            if v is not None and 2 <= len(v) <= 3:
                rows.append(v)
            elif not rows:
                head = header_of(f, head)
    return to_points(rows, head)


def test_the_transliteration_follows_the_feature():
    """The constants and the functions transliterated here are the .fs file's."""
    assert f'const SPLINELINK_NUMBER = "{NUMBER.replace(chr(92), chr(92) * 2)}";' in FS
    assert f'const SPLINELINK_FIXED = "{FIXED.replace(chr(92), chr(92) * 2)}";' in FS
    for name in ("splinelinkTable", "splinelinkHeader", "splinelinkWords", "splinelinkOneLine", "splinelinkPoints",
                 "splinelinkFields", "splinelinkNumbers", "splinelinkUnit"):
        assert f"function {name}(" in FS, name
    assert FS.count("{") == FS.count("}") and FS.count("(") == FS.count(")") and FS.count("[") == FS.count("]")


def _copied(points, corners=()):
    """What Copy points copies (web/src/relay/messages.ts pointsTsv)."""
    if not corners:
        return "x_mm\ty_mm\n" + "".join(f"{x:.4f}\t{y:.4f}\n" for x, y in points)
    return "x_mm\ty_mm\tcorner\n" + "".join(f"{x:.4f}\t{y:.4f}\t{int(i in corners)}\n" for i, (x, y) in enumerate(points))


CURVE = [(0, 0), (12.3456, -7.25), (30.5, 4.125), (-1.5, 120.0), (44.0, 9.0), (52.25, -3.5)]
PASTES = {
    "as copied": lambda t: t,
    "breaks as spaces": lambda t: t.replace("\n", " "),
    "breaks dropped": lambda t: t.replace("\n", ""),
    "breaks dropped, CRLF": lambda t: t.replace("\n", "\r\n").replace("\r\n", ""),
}


@pytest.mark.parametrize("paste", PASTES)
@pytest.mark.parametrize("corners", [(), (2,), (1, 2, 4)])
def test_copy_points_reads_the_same_however_the_box_takes_the_paste(paste, corners):
    text = _copied(CURVE, corners)
    assert splinelink_table(PASTES[paste](text)) == curvedata.parse_table(text)


@pytest.mark.parametrize("paste", PASTES)
def test_a_spaced_header_a_bom_and_a_number_in_the_header(paste):
    body = "".join(f"{x:.4f}\t{y:.4f}\t{int(i == 2)}\n" for i, (x, y) in enumerate(CURVE))
    spaced = "﻿X (mm)\tY (mm)\tcorner\n" + body
    assert splinelink_table(PASTES[paste](spaced)) == curvedata.parse_table(spaced)
    inches = "curve 1 (in)\n" + "".join(f"{x:.4f}\t{y:.4f}\n" for x, y in CURVE[:3])
    assert splinelink_table(PASTES[paste](inches)) == curvedata.parse_table(inches)
    assert splinelink_table(PASTES[paste](inches))[0][1] == pytest.approx((12.3456 * 25.4, -7.25 * 25.4))


def test_tables_from_elsewhere_still_read():
    assert splinelink_table("1 2 3 4 5 6") == ([(1, 2), (3, 4), (5, 6)], [])            # in pairs
    assert splinelink_table("x_cm,y_cm\n1,2\n3,4\n") == curvedata.parse_table("x_cm,y_cm\n1,2\n3,4\n")
    assert splinelink_table("x y z 1 2 0 3 4 0") == ([(1, 2), (3, 4)], [])               # three columns: z


def test_repeated_points_and_limits():
    text = _copied([(0, 0), (10, 0), (10, 0), (20, 5)], corners=(2,))
    assert splinelink_table(text) == curvedata.parse_table(text) == ([(0, 0), (10, 0), (20, 5)], [1])
    with pytest.raises(RegenError, match="100 m"):
        splinelink_table(_copied([(0, 0), (200000, 0)]))
    with pytest.raises(RegenError, match="2000"):
        splinelink_table(_copied([(i, 0) for i in range(2001)]).replace("\n", ""))
    with pytest.raises(RegenError, match="ran together|part way"):
        splinelink_table("x_mm\ty_mm1.5\t2.53.5\t4.5")                                # not four decimals
    with pytest.raises(RegenError, match="part way"):
        splinelink_table("x_mm\ty_mm\tcorner 1.0000 2.0000 0 3.0000")
    with pytest.raises(RegenError, match="No points"):
        splinelink_table("")
