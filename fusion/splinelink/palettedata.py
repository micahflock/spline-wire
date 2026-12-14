"""Requests from the splinelink palette (palette.py), checked: the Fusion add-in's alone.

The palette runs JavaScript from the website, so what it sends is checked here before anything
touches the design: a fixed set of actions, JSON parsed (never evaluated), a size cap, and every
curve's points, id and name bounded. The contract is in web/src/desktop/fusion.ts; PROTOCOL changes
on both sides together. A curve's limits (MAX_POINTS, MAX_COORD_MM) are those of a pasted table
(curvedata.py, shared with the other programs' add-ons).

Pure Python with no Fusion imports, so it can be unit-tested outside Fusion.
"""
from __future__ import annotations

import json
import math
import re

from .curvedata import MAX_COORD_MM, MAX_POINTS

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
