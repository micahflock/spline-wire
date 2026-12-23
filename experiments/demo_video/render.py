"""Renders the demo's shots in Blender's Cycles, from the chain's real parts. Run by a Python with the bpy wheel:

    python render.py SUBJECT OUT --meshes DIR [--frames all|wrap@0.5,cad@1,...] [--size 960x540] [--samples 48]

DIR holds link.stl, start.stl and end.stl (README.md says how to make them). A frame is SCENE@SECONDS:
scenes are real (subject, chain), bare (chain alone), empty (the table), cad (sketch and part), fit (subject, part)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent))
import motion as M  # noqa: E402
from subjects import SUBJECTS  # noqa: E402

S = 0.01     # Blender units per mm


def rgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return (*[x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c], 1)


class Kit:
    """What the subjects are built from. Everything made goes in the current collection."""

    def __init__(self, light=False):
        self.mats, self.into, self.light = {}, None, light      # light: few triangles, for the browser
        self.grain = {}                                         # the woods' colours, for the browser to draw them itself

    def _mat(self, name, make):
        if name not in self.mats:
            m = bpy.data.materials.new(name)
            m.use_nodes = True
            make(m.node_tree, m.node_tree.nodes["Principled BSDF"])
            self.mats[name] = m
        return self.mats[name]

    def plastic(self, name, colour, rough=0.45, layers=0.0, alpha=1.0):
        def make(t, b):
            b.inputs["Base Color"].default_value = rgb(colour)
            b.inputs["Roughness"].default_value = rough
            b.inputs["Alpha"].default_value = alpha
            if layers:                                    # a print's layer lines, 0.2 mm
                g, w, k = t.nodes.new("ShaderNodeNewGeometry"), t.nodes.new("ShaderNodeTexWave"), t.nodes.new("ShaderNodeBump")
                w.bands_direction = "Z"
                w.inputs["Scale"].default_value = 0.314 / (0.2 * S) / 1.0
                k.inputs["Strength"].default_value = layers
                k.inputs["Distance"].default_value = 0.05 * S
                t.links.new(g.outputs["Position"], w.inputs["Vector"])
                t.links.new(w.outputs["Color"], k.inputs["Height"])
                t.links.new(k.outputs["Normal"], b.inputs["Normal"])
        return self._mat(name, make)

    def metal(self, name="metal", colour="#d8d8d4", rough=0.25):
        def make(t, b):
            b.inputs["Base Color"].default_value = rgb(colour)
            b.inputs["Metallic"].default_value = 1
            b.inputs["Roughness"].default_value = rough
        return self._mat(name, make)

    def wood(self, name, light, dark, axis=0, rough=0.32, scale=1.0):
        def make(t, b):
            self.grain[name] = dict(light=rgb(light)[:3], dark=rgb(dark)[:3])
            g, mp, n, r = (t.nodes.new(x) for x in ("ShaderNodeNewGeometry", "ShaderNodeMapping", "ShaderNodeTexNoise", "ShaderNodeValToRGB"))
            stretch = [9.0 * scale] * 3
            stretch[axis] = 0.7 * scale
            mp.inputs["Scale"].default_value = stretch
            n.inputs["Detail"].default_value = 8
            n.inputs["Distortion"].default_value = 0.7
            n.inputs["Scale"].default_value = 1.6
            r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = 0.36, 0.64
            r.color_ramp.elements[0].color, r.color_ramp.elements[1].color = rgb(dark), rgb(light)
            t.links.new(g.outputs["Position"], mp.inputs["Vector"])
            t.links.new(mp.outputs["Vector"], n.inputs["Vector"])
            t.links.new(n.outputs["Fac"], r.inputs["Fac"])
            t.links.new(r.outputs["Color"], b.inputs["Base Color"])
            b.inputs["Roughness"].default_value = rough
            b.inputs["Coat Weight"].default_value = 0.35
            b.inputs["Coat Roughness"].default_value = 0.12
        return self._mat(name, make)

    def timber(self, name, light, dark, ring=5.0, rough=0.4):
        """Solid wood along z: growth rings on a cut end, long grain down the sides."""
        def make(t, b):
            self.grain[name] = dict(light=rgb(light)[:3], dark=rgb(dark)[:3], ring=ring)
            g, mp, w, n, r, mx = (t.nodes.new(x) for x in ("ShaderNodeNewGeometry", "ShaderNodeMapping", "ShaderNodeTexWave", "ShaderNodeTexNoise",
                                                             "ShaderNodeValToRGB", "ShaderNodeMath"))
            mp.inputs["Location"].default_value, mp.inputs["Scale"].default_value = (0.35, -0.75, 0), (1, 1, 0.12)
            w.wave_type, w.rings_direction = "RINGS", "Z"
            w.inputs["Scale"].default_value = 0.314 / (ring * S)
            w.inputs["Distortion"].default_value, w.inputs["Detail"].default_value, w.inputs["Detail Scale"].default_value = 3.0, 3, 0.5
            n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 14, 6
            mx.operation = "MULTIPLY_ADD"
            mx.inputs[1].default_value, mx.inputs[2].default_value = 0.55, 0.0
            r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = 0.05, 1.0
            r.color_ramp.elements[0].color, r.color_ramp.elements[1].color = rgb(light), rgb(dark)
            add = t.nodes.new("ShaderNodeMath")
            add.operation, add.inputs[1].default_value = "MULTIPLY", 0.5
            t.links.new(g.outputs["Position"], mp.inputs["Vector"])
            t.links.new(mp.outputs["Vector"], w.inputs["Vector"])
            t.links.new(mp.outputs["Vector"], n.inputs["Vector"])
            t.links.new(n.outputs["Fac"], add.inputs[0])
            t.links.new(w.outputs["Fac"], mx.inputs[0])
            t.links.new(add.outputs[0], mx.inputs[2])
            t.links.new(mx.outputs[0], r.inputs["Fac"])
            t.links.new(r.outputs["Color"], b.inputs["Base Color"])
            b.inputs["Roughness"].default_value = rough
            b.inputs["Coat Weight"].default_value = 0.25
        return self._mat(name, make)

    # ---- shapes: outlines in mm, x-y, from z0 up to z1
    def circle(self, c, r, n=72):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)]

    def rounded(self, x, y, w, h, r):
        out = []
        for cx, cy, a0 in ((x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180), (x + w - r, y + r, 270)):
            a = np.radians(np.linspace(a0, a0 + 90, 8))
            out.append(np.c_[cx + r * np.cos(a), cy + r * np.sin(a)])
        return np.vstack(out)

    def box(self, c, w, h):
        return np.array([(c[0] - w / 2, c[1] - h / 2), (c[0] + w / 2, c[1] - h / 2), (c[0] + w / 2, c[1] + h / 2), (c[0] - w / 2, c[1] + h / 2)])

    def floor(self, y):
        """A table the subject stands on, seen from the side."""
        self.mesh("floor", [(-9000, y, -9000), (9000, y, -9000), (9000, y, 9000), (-9000, y, 9000)], [(0, 1, 2, 3)], self.plastic("floor", "#efede8", 0.75), smooth=False)

    def add(self, name, data, mat):
        o = bpy.data.objects.new(name, data)
        data.materials.append(mat)
        (self.into or bpy.context.scene.collection).objects.link(o)
        return o

    def prism(self, name, outline, z0, z1, mat, holes=(), bevel=0.0):
        c = bpy.data.curves.new(name, "CURVE")
        c.dimensions, c.fill_mode = "2D", "BOTH"
        for ring in (outline, *holes):
            if self.light:
                from shapely.geometry import LinearRing
                ring = np.array(LinearRing(ring).simplify(0.1).coords)[:-1]
            sp = c.splines.new("POLY")
            sp.points.add(len(ring) - 1)
            sp.points.foreach_set("co", np.c_[np.asarray(ring) * S, np.zeros(len(ring)), np.ones(len(ring))].ravel())
            sp.use_cyclic_u = True
        c.extrude = ((z1 - z0) / 2 - bevel) * S
        c.bevel_depth, c.bevel_resolution, c.offset = bevel * S, 1 if self.light else 3, -bevel * S
        o = self.add(name, c, mat)
        o.location.z = (z0 + z1) / 2 * S
        return o

    def tube(self, name, pts, r, mat, cyclic=False, bevel=6):
        bevel = min(bevel, 2) if self.light else bevel
        c = bpy.data.curves.new(name, "CURVE")
        c.dimensions, c.bevel_depth, c.bevel_resolution, c.use_fill_caps = "3D", r * S, bevel, True
        sp = c.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        sp.points.foreach_set("co", np.c_[np.asarray(pts, float) * S, np.ones(len(pts))].ravel())
        sp.use_cyclic_u, sp.use_smooth = cyclic, True
        return self.add(name, c, mat)

    def mesh(self, name, verts, faces, mat, smooth=True):
        m = bpy.data.meshes.new(name)
        m.from_pydata([tuple(np.asarray(v, float) * S) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
        m.update()
        if smooth:
            m.shade_smooth()
        return self.add(name, m, mat)

    def grid(self, name, rows, mat, closed=False):
        """A skin through rows of points, all as long (rows x n x 3)."""
        rows = np.asarray(rows, float)
        a, b = rows.shape[:2]
        f = [(i * b + j, i * b + (j + 1) % b, (i + 1) * b + (j + 1) % b, (i + 1) * b + j)
             for i in range(a - 1) for j in range(b if closed else b - 1)]
        return self.mesh(name, rows.reshape(-1, 3), f, mat)


def chain_part(path, k):
    """One printed part, black with its rim white (the filament change, 12.65 mm up)."""
    bpy.ops.wm.stl_import(filepath=str(path))
    o = bpy.context.object
    bpy.context.scene.collection.objects.unlink(o)
    m = o.data
    m.transform(Matrix.Scale(S, 4) @ Matrix.Translation((0, 0, -min(v.co.z for v in m.vertices))))     # its foot on the table
    m.materials.append(k.plastic("black", "#17181a", 0.42, layers=0.25))
    m.materials.append(k.plastic("white", "#f4f4f0", 0.5))
    n = np.empty(len(m.polygons) * 3)
    c = np.empty_like(n)
    m.polygons.foreach_get("normal", n)
    m.polygons.foreach_get("center", c)
    m.polygons.foreach_set("material_index", (c.reshape(-1, 3)[:, 2] > 12.66 * S).astype(np.int32))
    m.shade_smooth_by_angle(angle=math.radians(35)) if hasattr(m, "shade_smooth_by_angle") else None
    return m


class Shot:
    def __init__(self, subject, meshes, size, samples, light=False):
        self.s = s = SUBJECTS[subject]
        self.over = s.get("over", False)
        self.pins, self.touch = M.lay(s["edge"], s["start"])
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = self.scene = bpy.context.scene
        self.k = k = Kit(light)
        self.cols = {}
        for n in ("subject", "chain", "sketch", "part", "edge", "ground", "table", "paper"):
            self.cols[n] = bpy.data.collections.new(n)
            sc.collection.children.link(self.cols[n])
        k.into = self.cols["subject"]
        s["build"](k)
        # the chain
        links = {n: chain_part(Path(meshes) / f"{n}.stl", k) for n in ("start", "link", "end")}
        self.links = []
        for j in range(M.PINS):
            o = bpy.data.objects.new(f"link{j}", links["start" if j == 0 else "end" if j == M.PINS - 1 else "link"])
            self.cols["chain"].objects.link(o)
            self.links.append(o)
        # the sketch's curve and points, and the part made from it
        k.into = self.cols["sketch"]
        blue = k.plastic("curve", "#2456f0", 0.4)
        k.tube("curve", [(*p, 1.2) for p in M.smooth(self.touch, 16)], 1.0, blue)
        for p in self.touch:
            k.prism("point", k.circle(p, 2.3, 32), 0.4, 2.6, blue)
        k.into = self.cols["part"]
        outline, holes = s["part"](self.touch)
        self.part = k.prism("part", outline, 0, s["height"], k.plastic("part", "#ff5a14", 0.42, layers=0.25), holes=holes, bevel=0.8)
        # the curve again along the part's top edge, as a CAD program shows it
        k.into = self.cols["edge"]
        self.edge = k.tube("edge", [(*p, 0) for p in M.smooth(self.touch, 16)], 1.0, blue)
        # the table, and the sketch's paper
        for n, colour, z in (("table", "#efede8", 0.0), ("ground", s.get("table", "#efede8"), s.get("depth", 0.0)), ("paper", "#f4f5f7", 0.0)):
            k.into = self.cols[n]
            o = k.mesh(n, [(-9000, -9000, z), (9000, -9000, z), (9000, 9000, z), (-9000, 9000, z)], [(0, 1, 2, 3)], k.plastic(n, colour, 0.75), smooth=False)
            if n == "paper":
                self._gridlines(o.data.materials[0])
        # light: a big soft window upper left, a weak one opposite, and the room
        for name, loc, size_, power in (("key", (-430, 250, 560), 260, 78), ("fill", (520, -260, 420), 420, 12)):
            d = bpy.data.lights.new(name, "AREA")
            d.size, d.energy = size_ * S, power
            o = bpy.data.objects.new(name, d)
            c = Vector((self.pins[:, 0].mean(), self.pins[:, 1].mean(), 0))
            o.location = (c + Vector(loc) * (Vector((-1, -1, 1)) if self.over else Vector((1, 1, 1)))) * S
            o.rotation_euler = (c * S - o.location).to_track_quat("-Z", "Y").to_euler()
            o.parent = None
            sc.collection.objects.link(o)
        w = bpy.data.worlds.new("w")
        sc.world = w
        w.use_nodes = True
        w.node_tree.nodes["Background"].inputs[0].default_value = (0.95, 0.97, 1, 1)
        w.node_tree.nodes["Background"].inputs[1].default_value = 0.62
        cam = bpy.data.cameras.new("cam")
        cam.lens, cam.sensor_width, cam.clip_end = 85, 36, 200
        self.cam = bpy.data.objects.new("cam", cam)
        sc.collection.objects.link(self.cam)
        sc.camera = self.cam
        r = sc.render
        r.engine, (r.resolution_x, r.resolution_y) = "CYCLES", size
        r.use_persistent_data = True
        sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.denoiser = samples, True, "OPENIMAGEDENOISE"
        sc.cycles.adaptive_threshold = 0.03
        sc.cycles.use_animated_seed = True if hasattr(sc.cycles, "use_animated_seed") else None
        sc.view_settings.view_transform, sc.view_settings.exposure = "Standard", 0.32
        r.image_settings.file_format, r.image_settings.color_mode, r.film_transparent = "PNG", "RGBA", False
        c = sc.cycles
        c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.caustics_reflective, c.caustics_refractive = 4, 2, 2, False, False
        c.denoising_quality, c.denoising_prefilter = "BALANCED", "FAST"

    def _gridlines(self, mat):
        t = mat.node_tree
        g, sep = t.nodes.new("ShaderNodeNewGeometry"), t.nodes.new("ShaderNodeSeparateXYZ")
        t.links.new(g.outputs["Position"], sep.inputs[0])
        prev = None
        for ax in ("X", "Y"):
            for every, wide in ((10, 0.35), (50, 0.8)):
                a, b = t.nodes.new("ShaderNodeMath"), t.nodes.new("ShaderNodeMath")
                a.operation, a.inputs[1].default_value = "PINGPONG", every / 2 * S
                b.operation, b.inputs[1].default_value = "LESS_THAN", wide / 2 * S
                t.links.new(sep.outputs[ax], a.inputs[0])
                t.links.new(a.outputs[0], b.inputs[0])
                if prev is None:
                    prev = b
                else:
                    m = t.nodes.new("ShaderNodeMath")
                    m.operation = "MAXIMUM"
                    t.links.new(prev.outputs[0], m.inputs[0])
                    t.links.new(b.outputs[0], m.inputs[1])
                    prev = m
        mix = t.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs[6].default_value, mix.inputs[7].default_value = rgb("#f6f7f8"), rgb("#c3cad6")
        t.links.new(prev.outputs[0], mix.inputs[0])
        t.links.new(mix.outputs[2], t.nodes["Principled BSDF"].inputs["Base Color"])

    # ---- where everything is at time t
    def state(self, t):
        """(pins, chain z, extrusion 0..1, the camera: centre, tilt and yaw in degrees, width seen in mm)"""
        s = self.s
        slide = np.array(s["slide"], float)
        k = np.clip(t / M.T_WRAP, 0, 1)
        g = float(M.ease((t - M.T_HOLD) / (M.T_SLIDE - M.T_HOLD)))
        pins = M.wrap(self.pins, k, s["away"], pivot=s.get("pivot", 0)) + slide * g
        z = 16 * math.sin(math.pi * g)
        mid = (self.pins.min(0) + self.pins.max(0)) / 2
        near = mid + np.array(s["look"], float)
        span = max(np.ptp(self.pins[:, 0]) + 34, (np.ptp(self.pins[:, 1]) + 34) * 16 / 9)
        if t < M.T_SKETCH:
            return pins, z, 0.0, (near * (1 - g) + (mid + slide) * g, s["tilt"] * (1 - g), s["width"] * (1 - g) + span * g, s.get("yaw", 0) * (1 - g))
        h = float(M.ease((t - M.T_SKETCH) / (M.T_EXTRUDE - M.T_SKETCH)))
        return pins, 0, float(M.ease((t - M.T_SKETCH - 0.35) / 0.9)), (mid * (1 - h) + near * h, s["tilt"] * h, span * (1 - h) + s["width"] * h, s.get("yaw", 0) * h)

    def aim(self, centre, tilt, width, yaw=0.0):
        """From the chain's side, `tilt` off straight on. `over`: the picture half a turn round, for a subject whose
        top is measured, so that the chain is above it."""
        c = Vector((centre[0], centre[1], 8))
        dist = width * self.cam.data.lens / self.cam.data.sensor_width
        a = math.radians(tilt)
        back = Vector((0, -math.sin(a), math.cos(a)))
        up = Vector((0, math.cos(a), math.sin(a))) if not self.over else Vector((0, -math.cos(a), -math.sin(a)))
        turn = Matrix.Rotation(math.radians(yaw), 3, "Y")
        back, up = turn @ back, turn @ up
        right = up.cross(back)
        m = Matrix((right, up, back)).transposed().to_4x4()
        m.translation = (c + back * dist) * S
        self.cam.matrix_world = m

    def pixels(self, pts):
        """Where mm points are in the picture as it is aimed now, 0..1, y down."""
        from bpy_extras.object_utils import world_to_camera_view
        bpy.context.view_layer.update()
        out = [world_to_camera_view(self.scene, self.cam, Vector(p) * S) for p in pts]
        return [(p.x, 1 - p.y) for p in out]

    def pose(self, scene, t):
        pins, z, up, view = self.state(t)
        self.aim(*view)
        for j, o in enumerate(self.links):
            u = pins[min(j + 1, M.PINS - 1)] - pins[min(j, M.PINS - 2)]
            o.location = (pins[j][0] * S, pins[j][1] * S, z * S)
            o.rotation_euler = (0, 0, math.atan2(u[1], u[0]) - math.pi)
        show = {"real": ("subject", "chain", "ground"), "alone": ("subject", "ground"), "bare": ("chain", "table"), "cad": ("sketch", "part", "edge", "paper"),
                "sketch": ("sketch", "paper"), "fit": ("subject", "part", "ground")}[scene]
        for n, c in self.cols.items():
            c.hide_render = n not in show
        h = self.s["height"] * (1 if scene == "fit" else max(up, 1e-3))
        self.part.scale.z = h / self.s["height"]
        self.part.location.z = h / 2 * S + (0.05 * S if scene == "cad" else 0)
        self.edge.location.z = h * S
        if scene == "cad" and up < 0.01:
            self.cols["part"].hide_render = self.cols["edge"].hide_render = True
        self.part.active_material = self.k.plastic("cadpart", "#9db4ee", 0.35) if scene == "cad" else self.k.mats["part"]

    def render(self, scene, t, path):
        self.pose(scene, t)
        self.scene.frame_set(int(t * M.FPS) + 1)
        self.pose(scene, t)
        r = self.scene.render
        r.use_border = scene == "real" and t < M.T_HOLD
        if r.use_border:                                  # nothing but the chain moves: only the patch round it
            pins = self.state(t)[0]
            px = np.array(self.pixels([(x, y, z) for x, y in pins for z in (0, M.RIM_Z)]))
            (x0, y0), (x1, y1) = px.min(0) - (0.075, 0.1), px.max(0) + (0.075, 0.1)
            r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = max(x0, 0), min(x1, 1), max(1 - y1, 0), min(1 - y0, 1)
        r.filepath = str(path)
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        return time.time() - t0


def overlay_points(shot):
    """What film.py draws over the photograph: the pins, their rims' size and the curve, in parts of the picture."""
    shot.aim(*shot.state(M.T_SLIDE)[3])
    by = np.array(shot.s["slide"], float)
    at = lambda pts, z: shot.pixels([(x + by[0], y + by[1], z) for x, y in pts])
    pins, off = at(shot.pins, M.RIM_Z), at(shot.pins + (M.HALF, 0), M.RIM_Z)
    line = M.smooth(shot.touch, 16)
    return dict(pins=pins, rim=[abs(b[0] - a[0]) for a, b in zip(pins, off, strict=True)], curve_top=at(line, M.RIM_Z), curve_table=at(line, 1.2),
                dissolve=bool(shot.s.get("depth")))


def frame_list(dissolve):
    """Every picture the film needs. Stills are shot once: film.py holds them and blends between the scenes."""
    n = [("real", i / M.FPS) for i in range(int(M.T_SLIDE * M.FPS) + 1) if not M.T_WRAP * M.FPS < i < M.T_HOLD * M.FPS - 1]
    n += [("alone", 0.0), ("bare", M.T_SLIDE), ("sketch", M.T_SKETCH)]
    n += [("cad", M.T_SKETCH + i / M.FPS) for i in range(int((M.T_EXTRUDE - M.T_SKETCH) * M.FPS) + 2)]
    if dissolve:
        n += [("bare", t) for s, t in n if s == "real" and t > M.T_HOLD + 0.3]
    return sorted({*n, ("fit", M.T_END)}, key=lambda f: (f[0] not in ("alone", "fit", "sketch"), f))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("subject")
    a.add_argument("out", type=Path)
    a.add_argument("--meshes", required=True)
    a.add_argument("--frames", default="all")
    a.add_argument("--size", default="960x540")
    a.add_argument("--samples", type=int, default=48)
    a.add_argument("--part", default="0/1", help="i/n: every nth frame from the ith, to share the work")
    o = a.parse_args()
    shot = Shot(o.subject, o.meshes, tuple(int(x) for x in o.size.split("x")), o.samples)
    frames = frame_list(bool(shot.s.get("depth"))) if o.frames == "all" else [(f.split("@")[0], float(f.split("@")[1])) for f in o.frames.split(",")]
    i, n = (int(x) for x in o.part.split("/"))
    o.out.mkdir(parents=True, exist_ok=True)
    (o.out / "overlay.json").write_text(json.dumps(overlay_points(shot)))
    for scene, t in frames[i::n]:
        p = o.out / f"{scene}-{t:06.3f}.png"
        if not p.exists():
            print(f"FRAME {p.name} {shot.render(scene, t, p):.1f}s", flush=True)


if __name__ == "__main__":
    main()
