"""Putting a curve into a sketch: shared by Paste from Spline Wire (SplineWire.py) and the palette (palette.py)."""
import adsk.core
import adsk.fusion

SKETCH_NAME = "Spline Wire"


def design_of(app):
    design = adsk.fusion.Design.cast(app.activeProduct)
    if not design:
        raise ValueError("Open a design (not a drawing or CAM setup), then try again.")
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


def add_curve(sketch, points_mm, corners=()):
    """A fitted spline through the points (mm), its fit points the only sketch points: they can be
    dragged to edit it. Fusion's API works in cm.

    corners: indices of points where the curve has a sharp corner. The curve is then one
    spline per piece between corners (a line for a piece of two points), each piece starting
    on the sketch point the last one ended on, so they stay joined.

    Until add-in 0.5.0 a separate sketch point was put at every point as well, and handed to the
    spline as its fit points; Fusion took plain coordinates instead, so every fit point had an
    unattached point over it, picked first when the spline was edited (the Fusion run, 2026-12-03)."""
    xyz = [adsk.core.Point3D.create(x_mm / 10.0, y_mm / 10.0, 0.0) for x_mm, y_mm in points_mm]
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
