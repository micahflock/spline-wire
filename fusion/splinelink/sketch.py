"""Putting a curve into a sketch: shared by Paste from splinelink (splinelink.py) and the palette (palette.py)."""
import adsk.core
import adsk.fusion

SKETCH_NAME = "splinelink"


def design_of(app):
    design = adsk.fusion.Design.cast(app.activeProduct)
    if not design:
        raise ValueError("Open a design in the Design workspace, then try again.")
    return design


def active_sketch(app):
    """The sketch being edited, or None."""
    return adsk.fusion.Sketch.cast(app.activeEditObject)


def new_sketch(app, plane=None, name=SKETCH_NAME):
    """A new sketch in the root component, on `plane` (a construction plane or planar face) or XY."""
    root = design_of(app).rootComponent
    sketch = root.sketches.add(plane or root.xYConstructionPlane)
    sketch.name = name
    return sketch


# The photo's axes as the sketch's own: +x right, +y up of the photo onto the sketch's x and y.
SKETCH_AXES = ((1.0, 0.0), (0.0, 1.0))

# Seen more obliquely than this (the cosine of the angle between the view and the sketch's normal,
# about 75°), the view says too little about which way is up in the sketch: its own axes are used.
MIN_FACING = 0.25


def view_axes(app, sketch):
    """Where the photo's +x and +y go in the sketch, so that the curve looks on screen as it does
    in the photo: the sketch's axis (or its reverse) nearest to the view's right, and the one
    nearest to its up. A sketch seen from behind (on the XZ plane, looked at from the Front, its
    y runs down the screen) gets the photo's y reversed, so it is not drawn mirrored to the
    person looking at it. Axis-aligned, so the points keep their numbers, only swapped or
    negated. SKETCH_AXES if the view can't be read or the sketch is seen nearly edge-on."""
    try:
        camera = app.activeViewport.camera
        eye, target, up = camera.eye, camera.target, camera.upVector
        ahead = _unit((target.x - eye.x, target.y - eye.y, target.z - eye.z))
        right = _unit(_cross(ahead, (up.x, up.y, up.z)))
        up = _cross(right, ahead)                      # the screen's up, square to the view
        origin = sketch.modelToSketchSpace(target)

        def in_sketch(v):
            p = sketch.modelToSketchSpace(adsk.core.Point3D.create(
                target.x + v[0], target.y + v[1], target.z + v[2]))
            return (p.x - origin.x, p.y - origin.y)
        return photo_axes(in_sketch(right), in_sketch(up))
    except Exception:
        return SKETCH_AXES                         # the orientation is a nicety: never stop an insert for it


def photo_axes(right, up):
    """The photo's axes in a sketch whose view has these unit right and up vectors, projected
    into the sketch (sketch x, y): one of the eight axis-aligned frames, the nearest to the view,
    mirrored when the sketch is seen from behind. SKETCH_AXES when nearly edge-on."""
    facing = right[0] * up[1] - right[1] * up[0]   # + from the front, - from behind
    if abs(facing) < MIN_FACING:
        return SKETCH_AXES
    side = 1.0 if facing > 0 else -1.0
    frames = []
    for ex in ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)):
        ey = (-side * ex[1], side * ex[0])
        score = ex[0] * right[0] + ex[1] * right[1] + ey[0] * up[0] + ey[1] * up[1]
        frames.append((score, (ex, ey)))
    return max(frames, key=lambda f: f[0])[1]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(v):
    n = (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5
    if n < 1e-12:
        raise ValueError("no direction")
    return (v[0] / n, v[1] / n, v[2] / n)


def add_curve(sketch, points_mm, corners=(), axes=SKETCH_AXES):
    """A fitted spline through the points (mm), its fit points the only sketch points: they can be
    dragged to edit it. Fusion's API works in cm. axes: where the photo's +x and +y go in the
    sketch (view_axes), the sketch's own by default; the photo's origin stays the sketch's.

    corners: indices of points where the curve has a sharp corner. The curve is then one
    spline per piece between corners (a line for a piece of two points), each piece starting
    on the sketch point the last one ended on, so they stay joined.

    Until add-in 0.5.0 a separate sketch point was put at every point as well, and handed to the
    spline as its fit points; Fusion took plain coordinates instead, so every fit point had an
    unattached point over it, picked first when the spline was edited (the Fusion run, 2026-12-03)."""
    (ax, ay), (bx, by) = axes
    xyz = [adsk.core.Point3D.create((x * ax + y * bx) / 10.0, (x * ay + y * by) / 10.0, 0.0)
           for x, y in points_mm]
    bounds = [0, *sorted(set(i for i in corners if 0 < i < len(xyz) - 1)), len(xyz) - 1]
    joint = None                                    # the sketch point the last piece ended on
    for a, b in zip(bounds, bounds[1:]):
        if b - a == 1:
            line = sketch.sketchCurves.sketchLines.addByTwoPoints(joint or xyz[a], xyz[b])
            joint = line.endSketchPoint
        else:
            fit = adsk.core.ObjectCollection.create()
            for p in xyz[a:b + 1]:
                fit.add(p)
            points = sketch.sketchCurves.sketchFittedSplines.add(fit).fitPoints
            if joint:
                _join(sketch, joint, points.item(0))
            joint = points.item(points.count - 1)
    return sketch


def _join(sketch, kept, other):
    """One sketch point where two pieces meet: `other` merged into `kept` (or held to it)."""
    try:
        if kept.merge(other):
            return
    except Exception:
        pass
    sketch.geometricConstraints.addCoincident(kept, other)
