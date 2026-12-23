"""The demo's subjects: the edge the chain is pressed on (mm), the thing itself and the part made to fit it.
Builders take render.py's kit (K), so this file has no Blender imports."""
from __future__ import annotations

import numpy as np
from motion import offset, resample, smooth

# ---- ukulele: lying on its back, neck to the right; the near side of the body is measured ---------------------------
UKE_HALF = [(0, 0), (3, 26), (14, 52), (34, 73), (62, 83), (92, 78), (118, 64), (140, 56), (162, 57), (186, 63), (206, 60), (222, 46), (231, 24), (233, 0)]


def uke_body():
    near = smooth([(x, -w) for x, w in UKE_HALF], 24)
    return np.vstack([near, (near * [1, -1])[::-1][1:-1]])


def ukulele(K):
    body = uke_body()
    inner = offset(np.vstack([body, body[:1]]), -2.4)[:-1]
    wood, side, dark = K.wood("koa", "#c98a4b", "#8a4f22"), K.wood("sides", "#8a4a22", "#5a2b12"), K.plastic("rosewood", "#2a1710", 0.4)
    K.prism("ribs", body, 0, 46, side, holes=[inner], bevel=0.6)
    K.prism("back", body, 0, 2, side)
    hole = K.circle((152, 0), 23)
    K.prism("top", body, 46, 48.2, wood, holes=[hole], bevel=0.7)
    K.prism("binding", offset(np.vstack([body, body[:1]]), 0.5)[:-1], 44.5, 47.6, K.plastic("cream", "#efe3c6", 0.35), holes=[inner])
    K.prism("rosette", K.circle((152, 0), 29), 48.2, 48.35, K.plastic("cream", "#efe3c6", 0.35), holes=[K.circle((152, 0), 26.5)])
    K.prism("bridge", K.rounded(58, -30, 16, 60, 4), 48, 53, dark, bevel=0.8)
    K.prism("saddle", K.rounded(65, -22, 2.4, 44, 1), 53, 55.5, K.plastic("bone", "#f4efe2", 0.3))
    K.prism("fretboard", K.rounded(181, -19, 260, 38, 1), 48, 52.5, dark, bevel=0.5)
    K.prism("neck", K.rounded(228, -17, 210, 34, 3), 30, 48, side, bevel=5)
    x, gap = 192.0, 9.2
    while x < 420:
        K.prism("fret", K.rounded(x, -19, 1.3, 38, 0.3), 52.4, 53.5, K.metal())
        x, gap = x + gap, gap * 1.059
    for y in (-13.5, -4.5, 4.5, 13.5):
        K.tube("string", [(64, y * 1.05, 55.7), (440, y * 0.8, 55.4)], 0.42, K.plastic("nylon", "#f6f4ee", 0.25))


# For a thing whose top is measured, drawn upright (x right, y up) and turned half round into the scene's own axes, where
# the chain is always below the thing: render.py turns the camera with it (`over`). Its edge runs right to left.
def turned(p):
    return -np.asarray(p, float)


def upright(half):
    """A symmetric top edge from its right half, given from the middle out."""
    r = [(x, y) for x, y in half]
    return turned([*r[::-1], *[(-x, y) for x, y in r[1:]]])


# ---- banister: the rail's end towards us, the balusters under it ----------------------------------------------------
# A wide, loaf-shaped rail with no grip cut under its edges: the sides open a little on the way down, so a chain that
# keeps its shape lifts straight off. One that closes in under its widest part would hold it (motion.comes_off).
RAIL = upright([(0, 0), (14, -1), (27, -4.5), (37, -11.5), (43, -21.5), (46, -34), (48, -47), (50, -60), (51.5, -70)])


def banister(K):
    top = smooth(RAIL, 24)
    oak, paint = K.timber("oak", "#cf9450", "#a3683a"), K.plastic("paint", "#f3f2ee", 0.4)
    K.prism("rail", np.vstack([top, turned([(-49, -76), (49, -76)])]), -1500, 19, oak, bevel=1.2)
    K.prism("fillet", K.box(turned((0, -82)), 40, 14), -1500, 4, paint)
    for z in range(-40, -1500, -125):
        K.prism("baluster", K.box(turned((0, -400)), 34, 640), z - 30, z, paint, bevel=1.5)


# ---- dashboard: the hood over the gauges -------------------------------------------------------------------------
HOOD = turned([(230, -92), (160, -84), (124, -66), (98, -40), (66, -17), (28, -4), (-14, 0), (-56, -7), (-94, -26), (-122, -54), (-150, -76), (-230, -84)])


def dashboard(K):
    top = smooth(HOOD, 24)
    skin, dark = K.plastic("vinyl", "#8f867a", 0.6), K.plastic("dial", "#0c0d0f", 0.35)
    white, red, chrome = K.plastic("ticks", "#f2f2ee", 0.4), K.plastic("needle", "#ff3b1f", 0.4), K.metal()
    low = turned([(-230, -330), (230, -330)])
    K.prism("dash", np.vstack([top, low]), -420, -34, skin)
    K.prism("hood", np.vstack([top, offset(top, -11)[::-1]]), -34, 34, skin, bevel=2.5)
    K.prism("panel", K.box(turned((0, -150)), 420, 150), -34, 8, skin, bevel=3)
    for cx, r, turn in ((-58, 41, 200), (42, 47, 118)):
        c = turned((cx, -62))
        K.prism("bezel", K.circle(c, r), -34, -20, chrome, holes=[K.circle(c, r - 3)], bevel=0.8)
        K.prism("face", K.circle(c, r - 3), -34, -27, dark)
        for i in range(25):
            a = np.radians(-50 + 280 * i / 24)
            n, long = np.array([np.cos(a), np.sin(a)]), 9 if i % 4 == 0 else 5
            K.tube("tick", [(*(c - n * (r - 7)), -26.6), (*(c - n * (r - 7 - long)), -26.6)], 0.8 if i % 4 == 0 else 0.45, white)
        n = np.array([np.cos(np.radians(turn)), np.sin(np.radians(turn))])
        K.tube("needle", [(*(c + n * 8), -24), (*(c - n * (r - 11)), -24)], 1.1, red)
        K.prism("hub", K.circle(c, 5), -27, -21, dark, bevel=0.8)
    a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    K.tube("wheel", [(*(turned((-8, -262)) + 172 * np.array([np.cos(t), np.sin(t)])), 90) for t in a], 13, K.plastic("leather", "#1b1c1e", 0.5), cyclic=True)


# ---- helmet, from the side -----------------------------------------------------------------------------------------
CROWN = turned([(117, 30), (110, 66), (88, 98), (52, 120), (6, 128), (-42, 119), (-82, 93), (-107, 53), (-115, 6)])


def helmet(K):
    rest = turned([(-109, -42), (-93, -84), (-66, -108), (-10, -112), (60, -118), (106, -114), (134, -94), (141, -62), (131, -30), (121, 0)])
    ring = smooth(np.vstack([CROWN, rest, CROWN[:1]]), 46)[:-1]
    c, w = turned((6, 2)), 118.0
    rows, zs = [], np.sin(np.linspace(-np.pi / 2, np.pi / 2, 420))
    for z in zs:
        rows.append(np.c_[c + (ring - c) * max(0, 1 - abs(z) ** 2.5) ** (1 / 2.3), np.full(len(ring), z * w + 6.5)])
    o = K.grid("shell", rows, K.plastic("gloss", "#f2b705", 0.16), closed=True)
    o.data.materials.append(K.plastic("visor", "#0d1116", 0.06))
    o.data.materials.append(K.plastic("seal", "#1c1d1f", 0.6))
    for f in o.data.polygons:
        x, y = -f.center[0] * 100, -f.center[1] * 100
        lo, hi = -34 + max(0, 60 - x) * 0.32, 60 - max(0, 60 - x) * 0.42
        inside = min(y - lo, hi - y, x - 4)
        f.material_index = 1 if inside > 3.5 else 2 if inside > 0 else 0
    K.floor(turned((0, -115))[1])


# ---- handlebar: a road bike's drop bar, from the side ----------------------------------------------------------------
def bar_path():
    a = np.radians(np.linspace(80, -95, 40))
    hook = np.c_[22 + 58 * np.cos(a), -6 + 58 * np.sin(a)]
    return np.vstack([[(-62, 66), (-30, 60)], hook, [(-20, -66), (-75, -62)]])


def handlebar(K):
    p = smooth(bar_path(), 12)
    tape, steel = K.plastic("tape", "#2b8a8f", 0.6), K.metal("alloy", "#c9ccd0", 0.28)
    p = resample(p, 1.0)
    d = np.gradient(p, axis=0)
    d /= np.hypot(*d.T)[:, None]
    rows, ph = [], np.linspace(0, 2 * np.pi, 48, endpoint=False)
    for i, (q, u) in enumerate(zip(p, d, strict=True)):
        n = np.array([-u[1], u[0]])
        r = 15.4 + 0.75 * (((i + ph * 3.2) % 20) / 20)              # the tape's laps
        rows.append(np.c_[turned(q + np.outer(r * np.cos(ph), n)), 6.5 + r * np.sin(ph)])
    K.grid("drop", rows, tape, closed=True)
    e, u = p[-1], d[-1]
    K.tube("plug", [(*turned(e - u * 4), 6.5), (*turned(e + u * 5), 6.5)], 15.8, steel, bevel=16)
    q = p[0]
    K.tube("top", [(*turned(q + (8, -1.5)), 6.5), (*turned(q + (-10, 1)), 2), (*turned(q + (-19, 2)), -14), (*turned(q + (-22, 2)), -40), (*turned(q + (-22, 2)), -430)],
           13.2, steel, bevel=16)


BAR = turned(offset(bar_path(), 0)[::-1])


# ---- molding: a length of it on the table ----------------------------------------------------------------------------
MOLDING = [(-34, 26), (-14, 26), (4, 24), (16, 17), (24, 6), (32, -6), (44, -14), (58, -16), (72, -10), (82, 1), (92, 12), (106, 18), (124, 16), (140, 8), (156, 2), (178, 1), (196, 1)]


def molding(K):
    top = smooth(MOLDING, 24)
    K.prism("molding", np.vstack([top, [(196, 78), (-34, 78)]]), 0, 62, K.timber("pine", "#ecc78f", "#cb995e", ring=6.5), bevel=0.5)


# ---- the parts made from the curve: outlines, with holes --------------------------------------------------------------
def shape(polygon, r=2.5):
    """An outline and its holes, its corners rounded r."""
    g = polygon.buffer(-r).buffer(2 * r).buffer(-r)
    return np.array(g.exterior.coords)[:-1], [np.array(h.coords)[:-1] for h in g.interiors]


def band(curve, i0, i1, thick, gap=0.5):
    from shapely.geometry import Polygon
    c = smooth(curve[i0:i1 + 1], 20)
    return Polygon(np.vstack([offset(c, gap), offset(c, gap + thick)[::-1]])).buffer(0)


def cradle(curve):
    """A stand: the curve along its top, a flat foot, an arch between two legs."""
    from shapely.geometry import Point, Polygon
    c = offset(smooth(curve, 20), 0.6)
    y0, xa, xb = c[:, 1].min() - 30, c[0][0], c[-1][0]
    body = Polygon([*c, (xb + 6, y0), (xa - 6, y0)])
    from shapely import affinity
    return shape(body.difference(affinity.scale(Point((xa + xb) / 2, y0).buffer(1, 64), (xb - xa) / 2 - 24, 21)))


def gate(curve):
    """A clamp over a rail, a lug each side for the gate's bolts."""
    from shapely.geometry import Point, box
    from shapely.ops import unary_union
    b = band(curve, 0, 12, 7)
    out = [b]
    for p, side in ((curve[1], -1), (curve[11], 1)):
        x0 = p[0] + side * 4
        out.append(box(min(x0, x0 + side * 24), p[1] - 11, max(x0, x0 + side * 24), p[1] + 9))
    g = unary_union(out)
    for p, side in ((curve[1], -1), (curve[11], 1)):
        g = g.difference(Point(p[0] + side * 19, p[1] - 1).buffer(3.6))
    return shape(g, 2)


def pod(curve):
    from shapely.geometry import Point, Polygon
    c = curve[5]
    n = np.array([0, -1.0])
    ring = Point(c + n * 37).buffer(31, 64)
    foot = band(curve, 2, 9, 5)
    neck = Polygon([c + (-24, 2), c + (24, 2), c + (15, -20), c + (-15, -20)]).difference(Polygon(np.vstack([offset(smooth(curve, 20), 0.5), [(900, 900), (-900, 900)]])).buffer(0))
    return shape(foot.union(ring).union(neck).difference(Point(c + n * 37).buffer(26, 64)), 1.8)


def camera_mount(curve):
    from shapely.geometry import LineString, Point
    c, t = curve[6], curve[7] - curve[5]
    n = np.array([t[1], -t[0]]) / np.hypot(*t)
    return shape(band(curve, 4, 8, 6).union(LineString([c + n * 3, c + n * 23]).buffer(8.5, 32)).difference(Point(c + n * 23).buffer(3, 32)), 2)


def grip(curve):
    from shapely.geometry import Polygon
    c = smooth(curve[1:12], 20)
    k = np.sin(np.linspace(0, np.pi, len(c)))[:, None]
    o = offset(c, 1)
    return shape(Polygon(np.vstack([offset(c, 0.4), (c + (o - c) * (4 + 11 * k**0.7 + 1.4 * np.cos(np.linspace(0, 8 * np.pi, len(c)))[:, None] * k))[::-1]])).buffer(0), 1.5)


def mate(curve):
    from shapely.geometry import Polygon
    c = offset(smooth(curve, 20), 0.6)
    y0 = c[:, 1].min() - 26
    return shape(Polygon([*c, (c[-1][0], y0), (c[0][0], y0)]), 0.6)


SUBJECTS = {
    "ukulele": dict(label="Ukulele", makes="a stand", edge=[(x, -w) for x, w in UKE_HALF[1:-1]], start=62, build=ukulele, part=cradle, foot=uke_body, hole=(152, 0, 23, 44),
                    height=26, width=350, tilt=33, look=(14, 52), away=0.38, pivot=3, slide=(0, -100)),
    "banister": dict(label="Banister", makes="a gate mount", edge=RAIL, start=32, build=banister, part=gate, over=True, depth=-1500,
                     table="#aebbbb", yaw=-24, height=19, width=320, tilt=27, look=(-8, 18), away=0.12, pivot=6, slide=(0, -90)),
    "dashboard": dict(label="Dashboard", makes="a gauge pod", edge=HOOD, start=150, build=dashboard, part=pod, over=True, depth=-420,
                      height=24, width=380, tilt=24, yaw=-8, look=(4, 8), away=0.2, pivot=6, slide=(0, -90)),
    "helmet": dict(label="Helmet", makes="a camera mount", edge=CROWN, start=62, build=helmet, part=camera_mount, over=True, depth=-900,
                   height=13, width=440, tilt=20, yaw=-14, look=(4, 60), away=0.4, slide=(0, -90)),
    "handlebar": dict(label="Handlebar", makes="a grip", edge=None, start=176, build=handlebar, part=grip, over=True, depth=-900,
                      height=14, width=300, tilt=24, yaw=-16, look=(60, 10), away=0.1, pivot=6, slide=(-98, -50)),
    "molding": dict(label="Molding", makes="a matching piece", edge=MOLDING, start=22, build=molding, part=mate, foot=lambda: np.vstack([smooth(MOLDING, 24), [(196, 78), (-34, 78)]]),
                    height=62, width=270, tilt=36, look=(6, 14), away=0.05, pivot=6, slide=(0, -90)),
}
# The bar's edge is its path moved out by the tape's radius, right side of travel.
SUBJECTS["handlebar"]["edge"] = offset(smooth(BAR, 6), 16.1)[::5]
