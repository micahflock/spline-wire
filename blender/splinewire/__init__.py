"""splinewire for Blender: Add → Curve → splinewire curve, a measured curve from the clipboard.

Reads the table the splinewire desktop page's Copy points puts on the clipboard (curvedata.py, a copy
of the Fusion add-in's; tests/test_blender_addon.py fails if they differ) and adds a curve object at
the 3D cursor: one Bézier spline through the points, its handles those of the spline the splinewire
pages draw (geometry.py), so it can be edited like any Bézier. At a sharp corner the handles are
free, each along its own side; elsewhere they are aligned. Or, in the redo panel, a poly spline
through the points alone. The numbers are mm, scaled to the scene's unit scale, so a scene set up
for 3D printing (Unit Scale 0.001, Length in millimetres) gets them as they are. One undo step.
"""
import bpy

from . import curvedata, geometry

MM = 0.001   # metres per mm


class SPLINEWIRE_OT_paste_curve(bpy.types.Operator):
    """Add the curve copied with Copy points on splinewire.com"""
    bl_idname = "curve.splinewire_paste"
    bl_label = "splinewire curve"
    bl_options = {"REGISTER", "UNDO"}

    spline_type: bpy.props.EnumProperty(
        name="Type",
        items=[("BEZIER", "Bézier", "A smooth curve through the points, sharp at marked corners"),
               ("POLY", "Poly", "Straight lines between the points")],
        default="BEZIER")
    text: bpy.props.StringProperty(
        name="Points", description="The table to read; empty reads the clipboard",
        default="", options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        try:
            points_mm, corners = curvedata.parse_table(self.text or context.window_manager.clipboard)
        except ValueError as err:
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}
        scale = MM / (context.scene.unit_settings.scale_length or 1.0)
        obj = add_curve(context, points_mm, corners, scale, self.spline_type)
        self.report({"INFO"}, f"Added {obj.name}: {len(points_mm)} points"
                    + (f", {len(corners)} sharp corners" if corners else ""))
        return {"FINISHED"}


def add_curve(context, points_mm, corners, scale, spline_type="BEZIER"):
    """A new curve object at the 3D cursor through the points (mm), `scale` Blender units per mm."""
    data = bpy.data.curves.new("splinewire", "CURVE")
    data.dimensions = "3D"
    spline = data.splines.new(spline_type)
    pts = [(x * scale, y * scale) for x, y in points_mm]
    if spline_type == "POLY":
        spline.points.add(len(pts) - 1)
        for p, (x, y) in zip(spline.points, pts):
            p.co = (x, y, 0.0, 1.0)
    else:
        left, right = _handles(pts, corners)
        spline.bezier_points.add(len(pts) - 1)
        corner = set(corners)
        for i, (p, (x, y)) in enumerate(zip(spline.bezier_points, pts)):
            p.co = (x, y, 0.0)
            # Free while both are set: an aligned handle keeps the other's length, so setting one
            # would undo the other (Blender 5.0). They are already in line where they are aligned.
            p.handle_left_type = p.handle_right_type = "FREE"
            p.handle_left = (*left[i], 0.0)
            p.handle_right = (*right[i], 0.0)
            if i not in corner:
                p.handle_left_type = p.handle_right_type = "ALIGNED"
    obj = bpy.data.objects.new("splinewire", data)
    obj.location = context.scene.cursor.location
    context.collection.objects.link(obj)
    for o in context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    return obj


def _handles(pts, corners):
    """Each point's left and right handle: the spline of each stretch between corners (geometry.py),
    a corner taking its left handle from the stretch before it and its right from the one after."""
    left, right = [None] * len(pts), [None] * len(pts)
    bounds = [0, *sorted(i for i in corners if 0 < i < len(pts) - 1), len(pts) - 1]
    for a, b in zip(bounds, bounds[1:]):
        l, r = geometry.bezier_handles(pts[a:b + 1])
        for k in range(b - a + 1):
            j = a + k
            if k > 0 or j == 0:
                left[j] = tuple(l[k])
            if k < b - a or j == len(pts) - 1:
                right[j] = tuple(r[k])
    return left, right


def menu(self, context):
    self.layout.operator(SPLINEWIRE_OT_paste_curve.bl_idname, icon="CURVE_BEZCURVE")


def register():
    bpy.utils.register_class(SPLINEWIRE_OT_paste_curve)
    bpy.types.VIEW3D_MT_curve_add.append(menu)


def unregister():
    bpy.types.VIEW3D_MT_curve_add.remove(menu)
    bpy.utils.unregister_class(SPLINEWIRE_OT_paste_curve)
