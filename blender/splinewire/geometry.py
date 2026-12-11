"""The Bézier handles of the spline through a curve's points. No bpy, so it is tested outside Blender.

The spline is the one the splinewire pages draw (web/src/desktop/spline.ts splineBeziers, a port of
splinewire/contact.py spline_samples): SciPy's CubicSpline with not-a-knot ends over the chord
length, per coordinate. On each gap between two points both coordinates are cubics in the chord
parameter, which is exactly a cubic Bézier with its handles a third of the gap along the slopes at
its ends, so the Blender curve is that spline, not an approximation of it.
"""
import numpy as np


def bezier_handles(points):
    """(left, right) handles, each an (n, 2) array, for a Bézier spline through `points` (n, 2).
    The first point's left handle and the last one's right handle are on the curve's tangent there,
    as long as the neighbouring gap. Fewer than 3 points, or two points at one place: straight."""
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    n = len(p)
    gaps = np.diff(p, axis=0)
    lengths = np.hypot(gaps[:, 0], gaps[:, 1])
    if n < 3 or not np.all(lengths > 0):
        # Straight: each gap a line, its handles a third along it.
        third = gaps / 3
        return np.vstack([p[:1] - third[:1], p[1:] - third]), np.vstack([p[:-1] + third, p[-1:] + third[-1:]])
    s = np.concatenate([[0.0], np.cumsum(lengths)])
    d = _derivatives(s, p)
    h = (lengths / 3)[:, None]
    right = p[:-1] + d[:-1] * h
    left = p[1:] - d[1:] * h
    return (np.vstack([p[:1] - d[:1] * h[:1], left]), np.vstack([right, p[-1:] + d[-1:] * h[-1:]]))


def _derivatives(x, y):
    """dy/dx at each point of the not-a-knot cubic spline through (x, y), y an (n, k) array: the
    system SciPy's CubicSpline solves, as spline.ts slopes() writes it."""
    n = len(x)
    dx = np.diff(x)
    slope = np.diff(y, axis=0) / dx[:, None]
    a = np.zeros((n, n))
    b = np.zeros((n, y.shape[1]))
    if n == 3:
        # Not-a-knot at both ends of three points is the parabola through them.
        a[:] = [[1, 1, 0], [dx[1], 2 * (dx[0] + dx[1]), dx[0]], [0, 1, 1]]
        b[:] = [2 * slope[0], 3 * (dx[0] * slope[1] + dx[1] * slope[0]), 2 * slope[1]]
        return np.linalg.solve(a, b)
    for i in range(1, n - 1):
        a[i, i - 1], a[i, i], a[i, i + 1] = dx[i], 2 * (dx[i - 1] + dx[i]), dx[i - 1]
        b[i] = 3 * (dx[i] * slope[i - 1] + dx[i - 1] * slope[i])
    d0 = x[2] - x[0]
    a[0, 0], a[0, 1] = dx[1], d0
    b[0] = ((dx[0] + 2 * d0) * dx[1] * slope[0] + dx[0] ** 2 * slope[1]) / d0
    m = n - 1
    dn = x[m] - x[m - 2]
    a[m, m], a[m, m - 1] = dx[m - 2], dn
    b[m] = (dx[m - 1] ** 2 * slope[m - 2] + (2 * dn + dx[m - 1]) * dx[m - 2] * slope[m - 1]) / dn
    return np.linalg.solve(a, b)
