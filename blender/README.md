# splinelink for Blender

`splinelink/` is a Blender extension (Blender 4.2 and later): **Add → Curve → splinelink curve**, in
Object mode, adds the curve that Copy points on splinelink.com put on the clipboard. It becomes a
curve object at the 3D cursor: one Bézier spline through the points, with the same shape as the
spline the splinelink pages draw (`geometry.py`). At a sharp corner the handles are free; elsewhere
they are aligned. In the redo panel you can switch to a poly spline through the points alone.
Numbers are mm, scaled to the scene's unit scale, so a scene set up for 3D printing (Unit Scale
0.001, Length in millimetres) gets them unchanged. Adding the curve is one undo step.

`curvedata.py` is a copy of the Fusion add-in's (`fusion/splinelink/curvedata.py`); edit that one and
copy it here (`tests/test_blender_addon.py` fails if they differ). Design notes:
[docs/cad-targets.md](../docs/cad-targets.md), Blender.

## Installing

A copy installed before the rename (2026-12-12) is replaced, not upgraded: remove the *splinewire*
extension first (Preferences → Get Extensions, its menu → Uninstall), then install `splinelink` (0.2.0).

The desktop page offers `splinelink-blender-extension.zip` (`npm run assets` builds it from this
folder). In Blender: Edit → Preferences → Get Extensions → the menu at the top right → Install from
Disk, and pick the zip.

## Testing

`tests/test_blender_addon.py` checks the handles against SciPy's spline. It also runs the operator in
Blender when `BLENDER_PYTHON` (a Python 3.11 with the `bpy` wheel) or `BLENDER` (a blender binary)
is set.

Licence: MIT (`splinelink/LICENSE`). Listing it on extensions.blender.org may need
`SPDX:GPL-3.0-or-later` in the manifest as well; that is the owner's call.
