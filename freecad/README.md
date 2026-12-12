# splinelink for FreeCAD

`splinelink/` is a FreeCAD add-on: **Edit → Paste from splinelink** (and a button at the end of the
Sketcher toolbar). It reads the table the splinelink desktop page's Copy points puts on the
clipboard and adds the curve to the sketch being edited, or to a new sketch on the XY plane (in the
active Body, if there is one): a B-spline interpolated through each stretch between sharp corners,
or a line where a stretch is two points, the pieces held together by coincident constraints. The
spline's knot points are the measured points and are shown; drag one to reshape it. One undo step.
FreeCAD works in mm, so the numbers go in as they are.

It is the port of the Fusion add-in's Paste from splinelink (`fusion/splinelink/sketch.py`).
`splinelinkfc/curvedata.py` and the icon are copies of the Fusion add-in's; `tests/test_freecad_addon.py`
fails if they differ, and runs the paste in FreeCAD itself where `freecadcmd` is installed
(`FREECADCMD=…`). Tried in FreeCAD 26.3 (conda-forge, Linux), also in its GUI offscreen: the menu
item, the toolbar button, the clipboard and pasting into an open sketch.

## Installing (until it is in the Addon Manager)

A copy installed before the rename (2026-12-12) is replaced, not upgraded: delete the `splinewire`
folder from `Mod` first, then copy in `splinelink` (0.2.0).

Copy the `splinelink` folder into FreeCAD's `Mod` folder and restart FreeCAD. The folder is
`FreeCAD.getUserAppDataDir()` + `Mod` (in FreeCAD's Python console:
`App.getUserAppDataDir()`): on Windows `%APPDATA%\FreeCAD\v26-3\Mod`, on macOS
`~/Library/Application Support/FreeCAD/v26-3/Mod`, on Linux `~/.local/share/FreeCAD/v26-3/Mod`
(the `v26-3` part is the FreeCAD version).

The Addon Manager installs from a git repository whose root holds `package.xml`, so listing it
there needs this folder as a repository of its own (or published to one), then a request to the
FreeCAD Addons index. That is for the owner: `package.xml` still has no maintainer email.
