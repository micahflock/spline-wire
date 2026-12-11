"""Putting a curve into a FreeCAD sketch: the FreeCAD side of Paste from splinewire.

The port of the Fusion add-in's sketch.py. FreeCAD works in mm, so the points go in as they are.
Each stretch between sharp corners is a B-spline interpolated through its points (as the Sketcher's
own B-spline by interpolation tool makes one), or a line where the stretch is two points; each
piece starts on the point the last one ended on (a coincident constraint). The spline's knot points
are shown, and they are the measured points: the spline is interpolated with its knots at them.
Dragging one reshapes the spline. Its control-point circles are left hidden (the Sketcher's "Show
control points" brings them back).
"""
import FreeCAD as App
import Part
import Sketcher

SKETCH_NAME = "splinewire"
START, END = 1, 2                 # Sketcher's PointPos


def add_curve(sketch, points_mm, corners=()):
    """The curve through the points (mm, in the sketch's own coordinates) into the sketch.
    Returns the indices of the geometry added for the curve itself (splines and lines)."""
    vectors = [App.Vector(float(x), float(y), 0.0) for x, y in points_mm]
    bounds = [0, *sorted(set(i for i in corners if 0 < i < len(vectors) - 1)), len(vectors) - 1]
    added = []
    joint = None                  # the geometry index whose end the last piece ended on
    for a, b in zip(bounds, bounds[1:]):
        if b - a == 1:
            index = sketch.addGeometry(Part.LineSegment(vectors[a], vectors[b]), False)
        else:
            spline = Part.BSplineCurve()
            spline.interpolate(Points=vectors[a:b + 1])
            index = sketch.addGeometry(spline, False)
            _knot_points(sketch, index, vectors[a:b + 1])
        if joint is not None:
            sketch.addConstraint(Sketcher.Constraint("Coincident", joint, END, index, START))
        joint = index
        added.append(index)
    return added


def _knot_points(sketch, index, fit):
    """The spline's knot points shown, its control-point circles not: exposeInternalGeometry adds
    both (after every geometry already there), and the circles go again. A point of `fit` with no
    knot on it (the middle one of three, which OCC interpolates with one quadratic piece) gets a
    construction point held on the spline instead."""
    before = sketch.GeometryCount
    sketch.exposeInternalGeometry(index)
    circles = [i for i in range(before, sketch.GeometryCount) if isinstance(sketch.Geometry[i], Part.Circle)]
    if circles:
        sketch.delGeometries(circles)
    knots = [g for g in sketch.Geometry[before:] if isinstance(g, Part.Point)]
    for p in fit:
        if not any(abs(k.X - p.x) < 1e-6 and abs(k.Y - p.y) < 1e-6 for k in knots):
            point = sketch.addGeometry(Part.Point(p), True)
            sketch.addConstraint(Sketcher.Constraint("PointOnObject", point, 1, index))


def new_sketch(doc, body=None):
    """A new sketch on the XY plane: in `body` (a PartDesign Body) on its origin's XY plane, else in the document."""
    if body is None:
        return doc.addObject("Sketcher::SketchObject", SKETCH_NAME)
    sketch = body.newObject("Sketcher::SketchObject", SKETCH_NAME)
    origin = getattr(body, "Origin", None)
    xy = [f for f in getattr(origin, "OriginFeatures", None) or [] if getattr(f, "Role", "") == "XY_Plane"]
    if xy:
        support = "AttachmentSupport" if hasattr(sketch, "AttachmentSupport") else "Support"
        setattr(sketch, support, [(xy[0], "")])
        sketch.MapMode = "FlatFace"
    return sketch


def paste(doc, text, sketch=None, body=None):
    """Paste from splinewire: the table's points into `sketch`, or a new sketch (in `body` if given).
    One undo step. ValueError, for a person, if the text holds no points."""
    from splinewirefc import curvedata

    points_mm, corners = curvedata.parse_table(text)
    doc.openTransaction("Paste from splinewire")
    try:
        target = sketch or new_sketch(doc, body)
        add_curve(target, points_mm, corners)
        doc.recompute()
    except Exception:
        doc.abortTransaction()
        raise
    doc.commitTransaction()
    return target
