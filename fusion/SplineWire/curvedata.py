"""Clipboard reading and point parsing for the Spline Wire Fusion add-in.

Pure Python with no Fusion imports, so it can be unit-tested outside Fusion.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys

MM_PER_UNIT = {"mm": 1.0, "cm": 10.0, "in": 25.4}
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
    header names that column "corner" (Spline Wire's Copy points with sharp
    corners): then 1 marks a corner, where the curve breaks into two splines.
    """
    scale = 1.0
    corner_column = False
    points: list[tuple[float, float]] = []
    corners: list[int] = []
    for line in (text or "").splitlines():
        fields = [f for f in _SEPARATORS.split(line.strip()) if f]
        values = _floats(fields)
        if values is None or not 2 <= len(values) <= 3:
            if not points:
                unit = _unit_scale(line)
                if unit is not None:
                    scale = unit
                if len(fields) == 3 and fields[2].lower() == "corner":
                    corner_column = True
            continue
        if corner_column and len(values) == 3 and values[2] == 1:
            corners.append(len(points))
        points.append((values[0] * scale, values[1] * scale))
    if len(points) < 2:
        raise ValueError(
            "The clipboard has no points. On the Spline Wire page, select a curve "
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


def read_clipboard() -> str:
    """Text on the system clipboard ("" if there is none)."""
    if sys.platform == "win32":
        return _read_clipboard_windows()
    if sys.platform == "darwin":
        return subprocess.run(["pbpaste"], capture_output=True, text=True, check=False).stdout
    return ""


def _read_clipboard_windows() -> str:
    import ctypes
    from ctypes import wintypes

    CF_UNICODETEXT = 13
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    if not user32.OpenClipboard(None):
        return ""
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return ""
        ptr = kernel32.GlobalLock(handle)
        try:
            return ctypes.wstring_at(ptr) if ptr else ""
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


# --- requests from the Spline Wire palette (palette.py) -------------------------------
# The palette runs JavaScript from the website, so what it sends is checked here before
# anything touches the design: a fixed set of actions, JSON parsed (never evaluated), a size
# cap, and every curve's points, id and name bounded. The contract is in
# web/src/desktop/fusion.ts; PROTOCOL changes on both sides together.

PROTOCOL = 1
ACTIONS = ("status", "insert", "paste")
MAX_REQUEST_CHARS = 256 * 1024
MAX_POINTS = 2000
MAX_COORD_MM = 1e5
MAX_NAME_CHARS = 120
_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def parse_request(action, data) -> dict:
    """The palette's message for `action`, checked; ValueError (for a person) otherwise."""
    if action not in ACTIONS:
        raise ValueError(f"This add-in doesn't know the page's request {str(action)[:40]!r}: it is older "
                         "than the page. Download it again from splinewire.com, then restart Fusion.")
    if not isinstance(data, str) or len(data) > MAX_REQUEST_CHARS:
        raise ValueError("The Spline Wire page sent too much data, or none.")
    try:
        msg = json.loads(data)
    except ValueError:
        raise ValueError("The Spline Wire page sent something that isn't JSON.") from None
    if not isinstance(msg, dict) or msg.get("v") != PROTOCOL:
        raise ValueError("The Spline Wire page and this add-in don't match: download the add-in "
                         "again from splinewire.com, then restart Fusion.")
    return msg


def parse_insert(msg: dict) -> dict:
    """An insert request: {"id", "photo", "points" (mm), "corners", "how": "auto" | "ask"}.

    "corners" (optional; pages before sharp corners send none) are indices into
    the points where the curve breaks: ascending, never the first or last point."""
    curve_id = msg.get("id")
    if not isinstance(curve_id, str) or not _ID.match(curve_id):
        raise ValueError("The curve has no usable id.")
    how = msg.get("how")
    if how not in ("auto", "ask"):
        raise ValueError("This add-in doesn't know the page's kind of insert: it is older than the page. "
                         "Download it again from splinewire.com, then restart Fusion.")
    photo = msg.get("photo")
    photo = _CONTROL.sub(" ", photo).strip()[:MAX_NAME_CHARS] if isinstance(photo, str) else ""
    points = points_mm(msg.get("points_mm"))
    corners = msg.get("corners", [])
    ok = isinstance(corners, list) and all(type(i) is int and 0 < i < len(points) - 1 for i in corners) \
        and all(a < b for a, b in zip(corners, corners[1:]))
    if not ok:
        raise ValueError("The curve's corners must be points of it, in order, and not its ends.")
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
