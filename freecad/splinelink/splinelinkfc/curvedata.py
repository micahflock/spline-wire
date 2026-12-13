"""Clipboard reading and point parsing for the splinelink Fusion add-in.

Pure Python with no Fusion imports, so it can be unit-tested outside Fusion.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys

MM_PER_UNIT = {"mm": 1.0, "cm": 10.0, "in": 25.4}
# What a curve may hold, pasted or sent by the palette: Fusion, FreeCAD and Blender all choke on
# NaN, on huge numbers and on two points at one place.
MAX_POINTS = 2000
MAX_COORD_MM = 1e5
_SEPARATORS = re.compile(r"[\t,; ]+")
_UNIT = re.compile(r"(?<![a-z])(mm|cm|in|inch|inches)(?![a-z])")


def parse_points(text: str) -> list[tuple[float, float]]:
    """Points in mm from a pasted table (parse_table, without its corners)."""
    return parse_table(text)[0]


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


def dedupe(points: list[tuple[float, float]], corners: list[int]) -> tuple[list[tuple[float, float]], list[int]]:
    """The points without any at the same place as the one before it, and the corners on what is
    kept (ascending, never an end). A spline through two coincident points fails in every program."""
    kept: list[tuple[float, float]] = []
    index = []                                        # each original point's index among the kept
    for p in points:
        if not kept or kept[-1] != p:
            kept.append(p)
        index.append(len(kept) - 1)
    inner = sorted({index[i] for i in corners if 0 <= i < len(points)})
    return kept, [i for i in inner if 0 < i < len(kept) - 1]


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


def read_clipboard() -> str:
    """Text on the system clipboard ("" if there is none, or it can't be read)."""
    if sys.platform == "win32":
        return _read_clipboard_windows()
    if sys.platform == "darwin":
        return _read_clipboard_mac()
    return ""


def _read_clipboard_mac() -> str:
    """pbpaste, by its full path (an app's PATH may not hold /usr/bin), as UTF-8 whatever the
    locale an app was started with (under LANG=C pbpaste writes non-ASCII text as "?")."""
    import os

    env = dict(os.environ, LANG="en_US.UTF-8", LC_ALL="en_US.UTF-8")
    try:
        run = subprocess.run(["/usr/bin/pbpaste", "-Prefer", "txt"], capture_output=True,
                             check=False, timeout=5, env=env)
    except (OSError, subprocess.SubprocessError):
        return ""
    return run.stdout.decode("utf-8", errors="replace")


def _read_clipboard_windows() -> str:
    """CF_UNICODETEXT through the Win32 API. Its own WinDLL handles, so the argument types set here
    don't change ctypes.windll for other add-ins in Fusion's Python; a few tries, as another program
    may hold the clipboard for a moment."""
    import ctypes
    import time
    from ctypes import wintypes

    CF_UNICODETEXT = 13
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.CloseClipboard.restype = wintypes.BOOL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    for _attempt in range(5):
        if user32.OpenClipboard(None):
            break
        time.sleep(0.05)
    else:
        return ""
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return ""
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return ""
        try:
            return ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


# --- requests from the splinelink palette (palette.py) -------------------------------
# The palette runs JavaScript from the website, so what it sends is checked here before
# anything touches the design: a fixed set of actions, JSON parsed (never evaluated), a size
# cap, and every curve's points, id and name bounded. The contract is in
# web/src/desktop/fusion.ts; PROTOCOL changes on both sides together.

PROTOCOL = 1
ACTIONS = ("status", "insert", "paste")
MAX_REQUEST_CHARS = 256 * 1024
MAX_NAME_CHARS = 120
_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def parse_request(action, data) -> dict:
    """The palette's message for `action`, checked; ValueError (for a person) otherwise."""
    if action not in ACTIONS:
        raise ValueError(f"This add-in doesn't know the page's request {str(action)[:40]!r}: it is older "
                         "than the page. Download it again from splinelink.com, then restart Fusion.")
    if not isinstance(data, str) or len(data) > MAX_REQUEST_CHARS:
        raise ValueError("The splinelink page sent too much data, or none.")
    try:
        msg = json.loads(data)
    except ValueError:
        raise ValueError("The splinelink page sent something that isn't JSON.") from None
    if not isinstance(msg, dict) or type(msg.get("v")) is not int or msg["v"] != PROTOCOL:
        raise ValueError("The splinelink page and this add-in don't match: download the add-in "
                         "again from splinelink.com, then restart Fusion.")
    return msg


def parse_insert(msg: dict) -> dict:
    """An insert request: {"id", "photo", "points" (mm), "corners", "how": "auto" | "ask"}.

    "corners" (optional; pages before sharp corners send none) are indices into
    the points where the curve breaks: ascending, never the first or last point. A point at the
    same place as the one before it is dropped (dedupe), its corner kept on the point that stays."""
    curve_id = msg.get("id")
    if not isinstance(curve_id, str) or not _ID.match(curve_id):
        raise ValueError("The curve has no usable id.")
    how = msg.get("how")
    if how not in ("auto", "ask"):
        raise ValueError("This add-in doesn't know the page's kind of insert: it is older than the page. "
                         "Download it again from splinelink.com, then restart Fusion.")
    photo = msg.get("photo")
    photo = _CONTROL.sub(" ", photo).strip()[:MAX_NAME_CHARS] if isinstance(photo, str) else ""
    points = points_mm(msg.get("points_mm"))
    corners = msg.get("corners", [])
    ok = isinstance(corners, list) and all(type(i) is int and 0 < i < len(points) - 1 for i in corners) \
        and all(a < b for a, b in zip(corners, corners[1:]))
    if not ok:
        raise ValueError("The curve's corners must be points of it, in order, and not its ends.")
    points, corners = dedupe(points, corners)
    if len(points) < 2:
        raise ValueError("The curve's points are all at one place.")
    return {"id": curve_id, "photo": photo, "points": points, "corners": corners, "how": how}


def points_mm(value) -> list[tuple[float, float]]:
    """2 to MAX_POINTS [x, y] pairs of finite numbers within MAX_COORD_MM, or ValueError."""
    ok = isinstance(value, list) and 2 <= len(value) <= MAX_POINTS and all(
        isinstance(p, list) and len(p) == 2 and all(
            type(c) in (int, float) and math.isfinite(c) and abs(c) <= MAX_COORD_MM for c in p)
        for p in value)
    if not ok:
        raise ValueError(f"The curve's points must be 2 to {MAX_POINTS} pairs of numbers in mm, "
                         f"each within {MAX_COORD_MM:g} mm.")
    return [(float(x), float(y)) for x, y in value]
