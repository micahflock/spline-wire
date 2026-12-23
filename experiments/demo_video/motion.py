"""The demo's motion, without Blender: the chain laid along a subject's edge, wrapped on, slid off, and the camera.

Millimetres, x right, y up, z towards the camera's side. The subject lies above its edge (larger y), the chain below
it, nearest the camera; edges run left to right. Used by render.py (films) and export_web.py (the site)."""
from __future__ import annotations

import numpy as np

PITCH, HALF, PINS, RIM_Z = 13.0, 4.39, 13, 13.05
FPS = 24
# The shot, seconds: when each part of it ends.
T_WRAP, T_HOLD, T_SLIDE, T_PHOTO, T_SKETCH, T_EXTRUDE, T_FIT, T_END = 1.9, 2.3, 3.7, 5.7, 6.2, 7.5, 8.0, 9.6


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def smooth(points, n=60):
    """Catmull-Rom through the points, n samples a stretch."""
    p = np.asarray(points, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
           for a, b, c, d in zip(p, p[1:], p[2:], p[3:], strict=False)]
    return np.vstack([*out, p[-2:-1]])


def resample(p, step=0.1):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    u = np.arange(0, s[-1], step)
    return np.c_[np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])]


def offset(p, r):
    """The line moved r to its right (below it, for one running left to right)."""
    d = np.gradient(p, axis=0)
    d /= np.hypot(*d.T)[:, None]
    return p + r * np.c_[d[:, 1], -d[:, 0]]


def lay(edge, start):
    """Pins a pitch apart along the edge, half a width off it, from arc length `start`; and the points they touch."""
    step = 0.01                                          # finer than it shows: what a pin is over adds up along the chain
    e = resample(smooth(edge), step)
    q = offset(e, HALF)
    i = int(start / step)
    pins, touch = [q[i]], [e[i]]
    for a, b in zip(q[i:], e[i:], strict=True):
        if np.hypot(*(a - pins[-1])) >= PITCH and len(pins) < PINS:
            pins.append(a)
            touch.append(b)
    assert len(pins) == PINS, f"the edge is too short: {len(pins)} pins"
    return np.array(pins), np.array(touch)


def wrap(pins, k, away=0.42, drop=26.0, pivot=0):
    """The chain at wrap progress k: pin `pivot` comes up to the edge first, then it closes along it link by link, to
    one side from an end pin, or down both sides from a middle one."""
    d = np.diff(pins, axis=0)
    th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    n = len(th)
    if pivot == 0:
        lag = np.arange(n) / n
        loose = np.full(n, th[0] * 0.55 + th.mean() * 0.45 - away)       # nearly straight, swung clear of the subject
    else:
        lag = np.abs(np.arange(n) + 0.5 - pivot) / max(pivot, n - pivot)
        side = np.where(np.arange(n) < pivot, 1, -1)
        loose = th[pivot - 1:pivot + 1].mean() + away * side * (0.35 + 0.65 * lag)
    ang = loose + (th - loose) * ease((k * 1.75 - 0.25 - lag * 0.75) / 0.75)
    step = PITCH * np.c_[np.cos(ang), np.sin(ang)]
    line = np.vstack([[0, 0], np.cumsum(step, axis=0)])
    return pins[pivot] - np.array([0, drop]) * (1 - ease(k / 0.35)) + line - line[pivot]


def clearance(p, edge):
    """How far the nearest pin axis is outside the edge, less the half width (negative: into the subject)."""
    e = resample(smooth(edge), 0.5)
    d = np.gradient(e, axis=0)
    d /= np.hypot(*d.T)[:, None]
    out = []
    for q in p:
        i = int(np.argmin(np.hypot(*(e - q).T)))
        v = q - e[i]
        out.append(np.hypot(*v) * np.sign(v @ np.array([d[i, 1], -d[i, 0]])) - HALF)
    return min(out)


def comes_off(pins, edge, slide):
    """Whether the chain, keeping its shape, gets away along `slide` without passing through the subject: how much
    nearer than at rest it comes on the way (mm; the real one can only do it at about 0)."""
    both = np.vstack([pins, (pins[1:] + pins[:-1]) / 2])
    rest = clearance(both, edge)
    return max(rest - clearance(both + np.asarray(slide, float) * u, edge) for u in np.linspace(0, 1, 120))
