# Getting the curve into Fusion — feasibility

[← Back to the README](../README.md)

Goal: measured curve in the active Fusion sketch, correctly scaled in mm, with as little clicking as possible. Points are acceptable; a spline is a bonus.

## What Fusion can and can't do (researched 2026-09)

- **No native paste of coordinates.** Fusion's clipboard only carries its own sketch geometry; there is no way to paste text coordinates into a sketch, and no built-in "type in a table of points" tool.
- **Built-in `ImportSplineCSV` sample script** (Utilities > Scripts and Add-Ins). Reads headerless lines of `x,y,z` in **centimeters** (Fusion's internal API unit; the script doesn't convert), always makes a **new sketch on the XY plane**, and adds a fitted spline through the points.
- **Insert > Insert DXF** keeps scale when the file declares its units (`$INSUNITS`); if it doesn't, the document units are assumed.
- **Insert > Insert SVG** has a history of wrong scale (pixel-per-inch assumptions); not recommended for dimensional work.
- **Add-ins** (Python, installed per user) can add a toolbar button that reads the clipboard and creates sketch points and fitted splines (`sketchPoints.add`, `sketchFittedSplines.add`) in the sketch being edited, in one undo step. Add-in commands can be promoted onto a toolbar panel.

## Options compared

| Route | One-time setup | Clicks per curve | Lands in active sketch? | Scale risk |
|---|---|---|---|---|
| **Add-in "Paste from splinelink"** (recommended) | Download the add-in zip from the desktop page, drag its folder into Fusion's AddIns folder | Copy points → Insert → Paste from splinelink (2–3) | Yes (else new XY sketch) | None: mm → cm in code |
| Insert DXF (`-curve.dxf`) | None | ~6: Insert > Insert DXF, pick plane, browse to file, OK | Its own sketch on a chosen plane | Low: file says mm |
| ImportSplineCSV (`-fusion-cm.csv`) | None | ~5: Scripts and Add-Ins, pick script, Run, browse to file | No: always a new XY sketch | Low: file already in cm |
| Insert SVG (`-curve.svg`) | None | ~6 | Its own sketch | High: known scale issues |
| Paste text into a sketch | — | Not possible | — | — |

The clipboard idea only works with the add-in; the "table" idea is covered by the same copied text, which is a tab-separated `x_mm / y_mm` table that also pastes cleanly into a spreadsheet.

## What's built

- The desktop page (website):
  - **Copy points** (or Ctrl+C) puts the selected curve's points on the clipboard as that table.
  - **Fusion Add-in** offers `splinelink-fusion-addin.zip` (built from `fusion/splinelink` by `npm run assets`) and the steps to add it in Fusion.
  - Every curve also comes with `-curve.dxf` (mm, spline + points on separate layers) and `-fusion-cm.csv` (for ImportSplineCSV) as no-install fallbacks.
  - Until 2026-11-18 the Windows app (`SplineWire.exe`, now retired) did the same, with an **Install Fusion add-in…** button; that is how the 2026-10-19 test below installed it.
- `fusion/splinelink/` add-in, since 0.2.0 (2026-11-19): **Add from phone** (since 0.4.0 the splinelink logo on the Solid and Sketch toolbars) shows a palette with the desktop page in its `?fusion` mode; pair the phone there once and each curve goes into the sketch being edited, with no desktop page and no clipboard ([fusion-palette.md](fusion-palette.md)).
- `fusion/splinelink/` add-in: **Paste from splinelink** (called Paste points before 0.4.0) in the Insert menu and in the splinelink panel's dropdown on the Solid and Sketch tabs (`toolbar.py`). It reads the clipboard (tab/comma/space separated, optional header, mm by default, `cm`/`in` headers honored), adds a fitted spline through the curve points, whose fit points are the only sketch points (drag them to edit it), in the sketch being edited or a new "splinelink" sketch on XY. One undo step.

- `fusion/app_store.py` builds the same add-in as an Autodesk App Store `.bundle` (2026-12-06, not yet submitted): [fusion-app-store.md](fusion-app-store.md).

Tested outside Fusion only: the add-in runs in the test suite against a stand-in for Fusion's API (unit conversion, sketch choice, toolbar registration and cleanup), and the DXF is read back to check units and that the spline passes through every point. Since then it has been tested in Fusion (2026-10-19): it worked with no issues, well under the 5 s target.

*Settled in the Fusion run (2026-12-03):* `sketchFittedSplines.add` did not take existing sketch points as its fit points, so up to add-in 0.4.0 (which put a sketch point at every curve point first, then fell back to coordinates) every fit point had an unattached point over it, picked first when editing. Since 0.5.0 the spline is made from coordinates alone; pieces between sharp corners are joined by merging their end points (`SketchPoint.merge`, a coincident constraint if that fails).

## Test protocol (in Fusion)

**Installed before the rename (2026-12-12)?** A copy is replaced, not upgraded: stop `splinewire` in Utilities → Add-Ins, delete the `splinewire` folder from the AddIns folder, then install the `splinelink` folder (add-in 0.6.0) as below; two copies would both start.

1. Desktop page → **Fusion Add-in** → follow its steps: download the zip, drag its splinelink folder into Fusion's AddIns folder (the page copies the path), restart Fusion. Check that the splinelink logo is on the Solid and Sketch toolbars and **Paste from splinelink** is in Insert.
2. Process a photo (a synthetic one from `splinelink synth` is fine) → **Copy points**.
3. In Fusion, create or edit a sketch → **Insert → Paste from splinelink**. Check:
   - the points and spline appear in *that* sketch;
   - a distance between two points, measured with Inspect > Measure, matches the JSON/CSV values in mm;
   - one Ctrl+Z removes everything pasted;
   - timing from Copy to visible points (target < 5 s).
4. Paste with no sketch open → a new "splinelink" sketch on the XY plane.
5. Paste with junk on the clipboard → a friendly message, nothing created.
6. Fallbacks: Insert > Insert DXF with `-curve.dxf` (check the units field says mm and the size matches), and ImportSplineCSV with `-fusion-cm.csv`.
7. Optional: see whether Fusion lets you assign a keyboard shortcut to Paste from splinelink (toolbar commands have a ⋮ menu with a shortcut option; unconfirmed for add-in commands). That would make pasting a single keystroke.
