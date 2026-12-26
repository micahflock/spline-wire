"""The snap-fit chain in scene.py's realistic photos.

scene.py's own chain is a flat pattern on a plate. This one stands 13 mm
tall with its rims on top, so its photo depends on its relief: at a tilt
the camera sees the heads' undercut sides, the arms, the sleeves and the
table beside each rim, some of it in the chain's own shadow. render_snap_scene
draws, over scene.py's tables and through its lamp, lens and sensor:

- the links from the real one's mesh (models/snap-link.stl.gz, read as
  fixed_chain does, so this needs a checkout of the repository), one per
  pair of pins, with the start link's full-width column at the first pin and
  the end pin at the last;
- the black plastic lit by the lamp and the room, point by point, with its
  printed lines as ridges: a lamp whose reflection falls near the chain then
  shows as bright stripes in the head tops and on the arms, along a
  different direction on every link, as in the owner's photos
  (web/src/overlay/test-data/);
- the white rims, 0.4 mm tall, with the printer's defects on both edges
  (offset, wobble, a seam blob);
- the chain's shadow and the darker table round its foot.

Of the Environment, `mount` and the print's relief and corners say nothing
here: the chain lies on the table, its rims are as tall as the link's, and
its drawn shapes have no corners.
"""
from __future__ import annotations

import functools
import gzip
import math

import cv2
import numpy as np

from splinelink.camera import focal_px_from_35mm
from splinelink.chain import ChainSpec
from splinelink.fiducials import chain_design
from splinelink.scene import (
    TAU_PRINT,
    Environment,
    Scene,
    _background,
    _camera,
    _hit_plane,
    _lamp,
    _Layer,
    _light,
    _near_layer,
    _noise_tex,
    _optics,
    _pixel_rays,
    _sample,
    _sensor,
    _shade_and_gradient,
    _smooth_noise,
    project_points,
)
from splinelink.synthetic import SNAP_HEAD_FOOT_MM, SNAP_HEAD_SLOPE, SNAP_PIN_MM, SNAP_RIM_MM, SNAP_TABLE_MM

# The rims are two layers of white over black. White PLA lets light through,
# so they are darker than a thick white print: by how much is assumed here,
# not measured.
RIM_WHITE = 0.85
WALL_LIGHT = 0.7            # the rims' walls, against their tops
LAYER_MM = 0.2              # the layers' height: the lines on the chain's sides
LAMP_BLUR_MM = 0.5          # the edge of the chain's shadow on the table (a lamp ~50 mm across at ~700)
_FINE_MM = 1.2              # triangles no longer than this, so that sorting them by distance hides the right ones


def render_snap_scene(pins_mm: np.ndarray, spec: ChainSpec, env: Environment, seed: int = 0) -> Scene:
    """scene.render_scene for the snap-fit chain. The rims' tops lie on z = 0."""
    if spec.fiducial_shade != "light":
        raise ValueError("the realistic scenes draw white rims on black links only (fiducial_shade: light)")
    rng = np.random.default_rng(seed)
    pins_mm = np.asarray(pins_mm, dtype=float)
    focal = focal_px_from_35mm(env.focal_35mm, env.image_size)
    cam = _camera(pins_mm, env, focal)
    center3 = -cam.R.T @ cam.t
    _, lamp, _ = _lamp(env, pins_mm, center3)
    faces = _Faces(pins_mm, spec)

    # The table, 13 mm below the rims, with what lies on it.
    rays = _pixel_rays(cam, env)
    _, _, depth = _hit_plane(rays, center3, 0.0)
    X, Y, depth_table = _hit_plane(rays, center3, -SNAP_TABLE_MM)
    del rays
    albedo, gloss = _background(env.background, X, Y, depth_table / focal, rng, env.background_gloss)
    metal = None
    near = _near_layer(pins_mm, spec, env, rng)
    if near is not None:
        blur = 0.45 * near.tau / env.px_per_mm
        a = _sample(near.alpha, near, X, Y, blur)
        albedo = (1 - a) * albedo + _sample(near.albedo * near.alpha, near, X, Y, blur)
        metal = _sample(near.gloss * near.alpha, near, X, Y, blur)
        gloss = None if gloss is None else (1 - a) * gloss
    shadow = _Shadow(faces, lamp)
    radiance = _light(env, pins_mm, center3, X, Y, albedo, None, gloss, metal,
                      occlusion=(1 - _sample(shadow.on_table, shadow.layer, X, Y, 0),
                                 1 - _sample(_foot(pins_mm, spec, shadow.layer), shadow.layer, X, Y, 0)))
    del X, Y, albedo, gloss, metal

    # The chain over it, drawn finer than the photo and averaged down.
    chain, alpha, (x0, y0) = _chain(faces, pins_mm, spec, env, cam, center3, shadow, rng)
    box = np.s_[y0:y0 + alpha.shape[0], x0:x0 + alpha.shape[1]]
    radiance[box] = chain + (1 - alpha) * radiance[box]
    distance = depth_table
    distance[box] = alpha * depth[box] + (1 - alpha) * depth_table[box]

    radiance = _optics(radiance, distance, env, focal, cam, pins_mm, rng)
    image = _sensor(radiance, env, rng)
    # A rim's hole is seen between its top edge on one side and its foot on
    # the other, so it looks as if it lay at half the rim's height: the same
    # for every pin, so deskewing is unaffected. Pixel truth uses that plane.
    truth = np.c_[pins_mm, np.full(len(pins_mm), -SNAP_RIM_MM / 2)]
    return Scene(image=image, pins_px=project_points(cam, truth, env), pins_mm=pins_mm,
                 focal_px=focal, camera=cam, environment=env, design=chain_design(spec))


# ---------------------------------------------------------------------------
# The links

@functools.cache
def _link() -> np.ndarray:
    """The link's triangles (n, 3, 3), without its rim: pin axis on the
    origin, sleeve axis at (-pitch, 0), the rim's top on z = 0."""
    from splinelink.fixed_chain import link_mesh_path
    raw = gzip.decompress(link_mesh_path().read_bytes())            # a binary STL
    record = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
    tris = np.frombuffer(raw, record, count=int.from_bytes(raw[80:84], "little"), offset=84)["corners"].astype(float)
    tris = tris - [0, 0, SNAP_TABLE_MM]
    return _fine(tris[tris[:, :, 2].max(axis=1) <= -SNAP_RIM_MM + 1e-3])


def _fine(tris: np.ndarray) -> np.ndarray:
    """The triangles, the long ones halved until no edge is over _FINE_MM."""
    done = []
    while len(tris):
        edges = np.linalg.norm(tris - np.roll(tris, -1, axis=1), axis=2)        # edge k: corner k to k + 1
        k = edges.argmax(axis=1)
        long = edges.max(axis=1) > _FINE_MM
        done.append(tris[~long])
        t, k = tris[long], k[long]
        rows = np.arange(len(t))
        a, b, c = t[rows, k], t[rows, (k + 1) % 3], t[rows, (k + 2) % 3]
        m = (a + b) / 2
        tris = np.concatenate([np.stack([a, m, c], axis=1), np.stack([m, b, c], axis=1)])
    return np.concatenate(done)


def _turned(profile, n: int = 72) -> np.ndarray:
    """The triangles of the solid a (radius, z) profile sweeps round the pin's axis, from the top down."""
    a = np.linspace(0, 2 * math.pi, n + 1)
    ring = np.c_[np.cos(a), np.sin(a)]
    tris = []
    for (r0, z0), (r1, z1) in zip(profile[:-1], profile[1:]):
        top, foot = (np.c_[r * ring, np.full(n + 1, z)] for r, z in ((r0, z0), (r1, z1)))
        tris += [np.stack([top[:-1], foot[:-1], foot[1:]], axis=1), np.stack([top[:-1], foot[1:], top[1:]], axis=1)]
    tris = np.concatenate(tris)
    area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    return _fine(tris[area > 1e-9])


class _Faces:
    """The black part of the chain in this pose, as triangles with their
    outward normals n, their planes' n . x, and the angle of their link."""

    def __init__(self, pins_mm: np.ndarray, spec: ChainSpec):
        top, foot, table = -SNAP_RIM_MM, -SNAP_HEAD_FOOT_MM, -SNAP_TABLE_MM
        rim = spec.fiducial_mm / 2
        link = _link()
        # Under every rim the head's top, whole, so that a badly printed rim shows black beside it.
        head = _turned([(0, top), (rim, top)])
        column = _turned([(rim, top), (rim, table)])                 # the start link's pin
        end_pin = _turned([(rim, top), (rim - SNAP_HEAD_SLOPE * (SNAP_HEAD_FOOT_MM - SNAP_RIM_MM), foot),
                           (SNAP_PIN_MM, foot), (SNAP_PIN_MM, table)])
        steps = np.diff(pins_mm, axis=0)
        angles = np.arctan2(steps[:, 1], steps[:, 0]) - math.pi      # the link's sleeve lies along -x
        tris, turn = [], []
        for k, p in enumerate(pins_mm):
            a = angles[min(k, len(angles) - 1)]
            part = np.concatenate([head, column] if k == 0 else [head]
                                  + ([end_pin] if k == len(pins_mm) - 1 else []))
            if k < len(pins_mm) - 1:
                part = np.concatenate([part, link])
            R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            tris.append(np.concatenate([part[:, :, :2] @ R.T + p, part[:, :, 2:]], axis=2))
            turn.append(np.full(len(part), a))
        self.tris = np.concatenate(tris)
        self.turn = np.concatenate(turn).astype(np.float32)
        n = np.cross(self.tris[:, 1] - self.tris[:, 0], self.tris[:, 2] - self.tris[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        self.normal = n.astype(np.float32)
        self.offset = np.einsum("ij,ij->i", n, self.tris[:, 0]).astype(np.float32)

    def paint(self, eye: np.ndarray, project, shape: tuple[int, int]) -> np.ndarray:
        """Which triangle is seen from eye at each pixel (its index, -1 for
        none): the ones facing it, drawn from the farthest to the nearest.
        project takes points (n, 3) to pixels (n, 2)."""
        facing = np.flatnonzero(np.einsum("ij,ij->i", self.normal, eye - self.tris[:, 0]) > 0)
        tris = self.tris[facing]
        far_first = np.argsort(-np.linalg.norm(tris.mean(axis=1) - eye, axis=1), kind="stable")
        shift = 4
        px = np.round(project(tris[far_first].reshape(-1, 3)) * (1 << shift)).astype(np.int32).reshape(-1, 3, 2)
        seen = np.full(shape, -1, np.int32)
        for k, corners in zip(facing[far_first].tolist(), px):
            cv2.fillConvexPoly(seen, corners, k, cv2.LINE_8, shift)
        return seen


# ---------------------------------------------------------------------------
# Shadows

class _Shadow:
    """What the lamp sees of the chain, on a raster of the table: a ray from
    the lamp is named by where it meets the table."""

    TAU = 6.0           # px per mm

    def __init__(self, faces: _Faces, lamp: np.ndarray):
        self.faces, self.lamp = faces, lamp
        ends = self._on_table(faces.tris.reshape(-1, 3))
        (x0, y0), (x1, y1) = ends.min(axis=0) - 25.0, ends.max(axis=0) + 25.0
        shape = (int((y1 - y0) * self.TAU) + 1, int((x1 - x0) * self.TAU) + 1)
        self.layer = _Layer(x0, y1, self.TAU, None, None, None)
        self.seen = faces.paint(lamp, lambda p: self.layer.to_px(self._on_table(p)), shape)
        self.on_table = cv2.GaussianBlur((self.seen >= 0).astype(np.float32), (0, 0), LAMP_BLUR_MM * self.TAU)

    def _on_table(self, p: np.ndarray) -> np.ndarray:
        t = (self.lamp[2] + SNAP_TABLE_MM) / (self.lamp[2] - p[:, 2:])
        return self.lamp[:2] + t * (p[:, :2] - self.lamp[:2])

    def lit(self, points: np.ndarray) -> np.ndarray:
        """Whether the lamp reaches each point (n, 3) of the chain."""
        px = np.round(self.layer.to_px(self._on_table(points))).astype(int)
        h, w = self.seen.shape
        k = self.seen[np.clip(px[:, 1], 0, h - 1), np.clip(px[:, 0], 0, w - 1)]
        d = points - self.lamp
        far = np.linalg.norm(d, axis=1)
        n = self.faces.normal[k]
        along = np.einsum("ij,ij->i", n, d / far[:, None])
        hit = (self.faces.offset[k] - n @ self.lamp) / np.where(np.abs(along) < 1e-6, 1e-6, along)
        return (k < 0) | (hit > far - 0.4)                          # 0.4 mm: the raster's own coarseness


def _foot(pins_mm: np.ndarray, spec: ChainSpec, layer: _Layer) -> np.ndarray:
    """The share of the room's light the chain keeps off the table round it."""
    pts = np.round(layer.to_px(pins_mm) * 16).astype(np.int32)
    w, h = (pts.max(axis=0) / 16 + 40 * layer.tau).astype(int)
    m = np.zeros((h, w), np.uint8)
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(m, tuple(a.tolist()), tuple(b.tolist()), 255, int(round(1.6 * spec.half_width_mm * layer.tau)), cv2.LINE_8, 4)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 4.0 * layer.tau) * 0.8


# ---------------------------------------------------------------------------
# The chain in the photo

def _chain(faces: _Faces, pins_mm, spec: ChainSpec, env: Environment, cam, center3, shadow: _Shadow, rng):
    """(radiance times coverage, coverage, (x0, y0)) of the part of the photo that holds the chain."""
    w, h = env.image_size
    corners = np.array([[x, y, z] for x, y in pins_mm for z in (0.0, -SNAP_TABLE_MM)])
    px = project_points(cam, corners, env)
    margin = 1.6 * spec.fiducial_mm * env.px_per_mm
    x0, y0 = np.clip(np.floor(px.min(axis=0) - margin).astype(int), 0, [w - 1, h - 1])
    x1, y1 = np.clip(np.ceil(px.max(axis=0) + margin).astype(int), 1, [w, h])
    ss = int(np.clip(math.ceil(30.0 / env.px_per_mm), 2, 5))         # a lit line is a small part of the 0.42 mm between lines
    size = (x1 - x0, y1 - y0)
    seen = faces.paint(center3, lambda p: (project_points(cam, p, env) - [x0, y0] + 0.5) * ss - 0.5,
                       (size[1] * ss, size[0] * ss))
    rims = _rims(pins_mm, spec, env, 0.45 / (env.px_per_mm * ss), rng)
    light = _Light(faces, env, pins_mm, center3, shadow, rng)
    slices = int(np.clip(math.ceil(SNAP_RIM_MM * math.tan(math.radians(env.tilt_deg)) * env.px_per_mm * ss), 2, 24))

    out, cover = np.zeros(size[::-1], np.float32), np.zeros(size[::-1], np.float32)
    u = x0 - 0.5 + (np.arange(size[0] * ss) + 0.5) / ss
    band = 128
    for top in range(0, size[1], band):
        rows = min(band, size[1] - top)
        v = y0 + top - 0.5 + (np.arange(rows * ss) + 0.5) / ss
        rays = _pixel_rays(cam, env, u, v)
        k = seen[top * ss:(top + rows) * ss]
        on = k >= 0
        rad, a = np.zeros(on.shape, np.float32), on.astype(np.float32)
        if on.any():
            rad[on] = light.black(k[on], np.stack([np.broadcast_to(r, on.shape)[on] for r in rays], axis=1))
        X, Y, _ = _hit_plane(rays, center3, 0.0)
        if _sample(rims.alpha, rims, X, Y, 0).any() or on.any():
            white = light.white(X, Y, rims)
            for z in np.linspace(-SNAP_RIM_MM, 0.0, slices + 1):
                Xs, Ys, _ = _hit_plane(rays, center3, z)
                c = _sample(rims.alpha, rims, Xs, Ys, 0)
                rad = rad * (1 - c) + c * white * (WALL_LIGHT if z < 0 else 1.0)
                a = a + (1 - a) * c
        out[top:top + rows] = cv2.resize(rad, (size[0], rows), interpolation=cv2.INTER_AREA)
        cover[top:top + rows] = cv2.resize(a, (size[0], rows), interpolation=cv2.INTER_AREA)
    return out, cover, (int(x0), int(y0))


def _rims(pins_mm, spec: ChainSpec, env: Environment, blur_mm: float, rng) -> _Layer:
    """The rims as printed, seen straight down: coverage, and the white's albedo with its lines."""
    pq = env.print_quality
    r_out, r_in = spec.fiducial_mm / 2, spec.ring_inner_mm / 2
    tau = TAU_PRINT
    margin = r_out + 1.5
    x0, y0 = pins_mm.min(axis=0) - margin
    x1, y1 = pins_mm.max(axis=0) + margin
    shape = (int(math.ceil((y1 - y0) * tau)) + 1, int(math.ceil((x1 - x0) * tau)) + 1)
    layer = _Layer(x0, y1, tau, np.zeros(shape, np.float32), np.zeros(shape, np.float32), None)
    half = int(margin * tau)
    for c in layer.to_px(pins_mm):
        ci, cj = int(round(c[1])), int(round(c[0]))
        yy, xx = np.mgrid[ci - half:ci + half + 1, cj - half:cj + half + 1].astype(np.float32)
        r = np.hypot(xx - c[0], yy - c[1]) / tau
        d = np.minimum(r_out - r, r - r_in) + pq.edge_offset_mm      # over-extruded, the white spreads both ways
        if pq.wobble_mm > 0:
            d += pq.wobble_mm * _smooth_noise(d.shape, 0.7 * tau, rng)
        for edge in (r_out, r_in):                                  # each loop starts and ends in a blob
            at, high = rng.uniform(0, 2 * math.pi), pq.seam_mm * rng.uniform(0.5, 1.5)
            dx, dy = xx - c[0] - edge * tau * math.cos(at), yy - c[1] - edge * tau * math.sin(at)
            d += high * np.exp(-(dx * dx + dy * dy) / (2 * (0.15 * tau) ** 2))
        box = np.s_[max(ci - half, 0):ci + half + 1, max(cj - half, 0):cj + half + 1]
        part = np.s_[max(half - ci, 0):, max(half - cj, 0):]
        a = np.clip(0.5 + d * tau, 0.0, 1.0)[part]
        lines = (1 + pq.line_contrast * np.cos(2 * np.pi * (r - r_in) / pq.line_period_mm))[part]
        fit = layer.alpha[box].shape
        layer.alpha[box] = np.maximum(layer.alpha[box], a[:fit[0], :fit[1]])
        near = a[:fit[0], :fit[1]] > 0
        layer.albedo[box][near] = lines[:fit[0], :fit[1]][near]
    if blur_mm * tau > 0.3:
        layer.alpha = cv2.GaussianBlur(layer.alpha, (0, 0), blur_mm * tau)
    layer.albedo[layer.albedo == 0] = 1.0
    return layer


class _Light:
    """Radiance of points of the chain, from the lamp and from the room."""

    def __init__(self, faces: _Faces, env: Environment, pins_mm, center3, shadow: _Shadow, rng):
        self.faces, self.env, self.eye, self.shadow = faces, env, center3.astype(np.float32), shadow
        self.c, lamp, self.ref = _lamp(env, pins_mm, center3)
        self.lamp = lamp.astype(np.float32)
        # The ridge of a printed line: how steep its sides are. 0.06 (scene.py's usual line contrast) is a slope of 0.15.
        self.ridge = 2.5 * env.print_quality.line_contrast
        self.uneven = _noise_tex(rng)

    def black(self, k: np.ndarray, ray: np.ndarray) -> np.ndarray:
        """Of triangles k, where the rays (n, 3) from the camera meet them."""
        n = self.faces.normal[k]
        t = (self.faces.offset[k] - n @ self.eye) / np.einsum("ij,ij->i", n, ray)
        p = self.eye + t[:, None] * ray
        pq = self.env.print_quality
        # Printed lines: at 45 degrees to the link on what faces up, one per layer on the sides.
        a = self.faces.turn[k] + np.float32(math.pi / 4)
        ca, sa = np.cos(a), np.sin(a)
        flat = n[:, 2] > 0.95
        across = np.where(flat, (p[:, 0] * ca + p[:, 1] * sa) / np.float32(pq.line_period_mm), p[:, 2] / np.float32(LAYER_MM))
        along = np.where(flat, -p[:, 0] * sa + p[:, 1] * ca, p[:, 0] - p[:, 1])
        line, along = np.floor(across).astype(int) % 256, along / np.float32(2.5)                # each line uneven in its own way
        at = np.floor(along).astype(int)
        f = along - at
        uneven = (1 - f) * self.uneven[line, at % 256] + f * self.uneven[line, (at + 1) % 256]
        ridge = np.float32(self.ridge) * (1 + np.float32(0.5) * uneven) * np.cos(np.float32(2 * np.pi) * across)
        lean = np.stack([np.where(flat, ca, 0), np.where(flat, sa, 0), np.where(flat, 0, 1)], axis=1).astype(np.float32)
        n = n + ridge[:, None] * lean
        n /= np.linalg.norm(n, axis=1)[:, None]
        room = 0.5 * (1 + n[:, 2]) * (1 + 0.6 * np.clip(p[:, 2] / SNAP_TABLE_MM, -1, 0))     # less of it low down
        lit = self.shadow.lit(p)
        return self._radiance(p, n, self.env.black_albedo, room, lit)

    def white(self, X: np.ndarray, Y: np.ndarray, rims: _Layer) -> np.ndarray:
        """Of a rim's top at (X, Y)."""
        p = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size, np.float32)], axis=1)
        up = np.broadcast_to(np.array([0, 0, 1], np.float32), p.shape)
        lines = _sample(rims.albedo, rims, X, Y, 0).ravel()
        return self._radiance(p, up, self.env.white_albedo * RIM_WHITE * lines, 1.0, 1.0).reshape(X.shape)

    def _radiance(self, p, n, albedo, room, lit) -> np.ndarray:
        env = self.env
        to_lamp = self.lamp - p
        r = np.linalg.norm(to_lamp, axis=1)
        to_lamp /= r[:, None]
        to_eye = self.eye - p
        to_eye /= np.linalg.norm(to_eye, axis=1)[:, None]
        half = to_lamp + to_eye
        half /= np.linalg.norm(half, axis=1)[:, None]

        def cosine(a, b):
            return np.clip(np.einsum("ij,ij->i", a, b), 0, 1)

        shade, grad = _shade_and_gradient(env, self.c, p[:, 0], p[:, 1])
        lamp = (1 - env.ambient) * shade * grad * lit * cosine(n, to_lamp) / (r * r * self.ref)
        room = env.ambient * grad * room
        mirror = env.pla_gloss + (1 - env.pla_gloss) * (1 - cosine(n, to_eye)) ** 5     # Schlick: more at a glancing angle
        shine = env.pla_gloss * (env.pla_shininess + 2) / 2 * cosine(n, half) ** env.pla_shininess
        return (albedo * (room + lamp) + mirror * 0.7 * room + shine * lamp).astype(np.float32)
