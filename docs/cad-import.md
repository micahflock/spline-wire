# Import notes: CAD with no splinelink add-in

[← Back to the README](../README.md) · [cad-targets.md](cad-targets.md) · [fusion-import.md](fusion-import.md)

The CAD packages that are common but get no add-in (the owner, 2026-12-11): **SOLIDWORKS**, **Siemens NX**, **PTC Creo** and **AutoCAD**. Each gets steps for a smooth import of the files the desktop page already saves instead. Written 2026-12-11 from documentation and what is known of each program. **None of it has been tried in the program yet**: every step marked *to check* needs a real install, and the steps go on `/start/` (Into CAD, *Other programs*) only in the short form there, which must be kept in step with this file.

Which programs get add-ins and why: [cad-targets.md](cad-targets.md).

## What the desktop page saves

| File | What it is | Units | Best for |
|---|---|---|---|
| **DXF** (`-curve.dxf`) | DXF R2000 (AC1015). One SPLINE through the curve points on layer `CURVE` (a cubic B-spline by global interpolation, knots at the chord-length parameters, so it passes through every point), and the points as POINT entities on layer `CURVE_POINTS`. With sharp corners: one spline per stretch between them (`splinelink/dxf.py`, `web/src/pipeline/dxf.ts`). | mm, and says so: `$INSUNITS = 4`, `$MEASUREMENT = 1` | Every program here: all four read DXF R2000 with its units. |
| **SVG 1:1** (`-curve.svg`) | The curve as one path (straight segments, densely sampled), the pins and the points in their own groups. | mm (`width="…mm"`, viewBox in mm) | Drawing programs; CAD only as a fallback. |
| **CSV** (`-curve.csv`) | `x_mm,y_mm` and one point per row (with sharp corners a third column, `corner`, 1 at a corner). | mm | Spreadsheets, scripts. Not directly a CAD "points from file" format: those want x y z without a header (below). |

Copy points puts the CSV's table on the clipboard, tab-separated (what Fusion's, FreeCAD's and Blender's add-ins and Onshape's feature read).

What Fusion taught us (open item, Fusion run 2026-12-03, [open-items.md](open-items.md) item 6): a DXF spline carrying its fit points can come in as a **fixed curve**, its points loose beside it, not as a spline you edit by its points. Expect the same elsewhere until checked: the DXF gives the right shape at the right size, the add-ins give an editable one.

## SOLIDWORKS

**No add-in** (the owner, 2026-12-11). Windows only, paid, and SOLIDWORKS for Makers may not run add-ins at all ([cad-targets.md](cad-targets.md), SOLIDWORKS). Import instructions instead; **the copy-and-paste route (a VBA macro) is still to evaluate** (below).

**Into a sketch (the usual route).**

1. In a part, select the plane or flat face the curve goes on (Front, Top, Right, or a face).
2. **Insert** → **DXF/DWG**, pick the `-curve.dxf`. The DXF/DWG Import dialog opens.
3. Import it as a **2D sketch**. Units: **Millimeters** (the file says mm; check the dialog agrees). Layers: keep `CURVE`; untick `CURVE_POINTS` unless you want the points as sketch points.
4. Finish: the curve is a sketch on the plane, with the spline at true size.

*To check:* that Insert → DXF/DWG in a part puts the geometry into a new sketch on the selected plane (rather than asking for a new part), that the spline arrives as one spline (not as segments), whether it is editable by its points, where the origin lands (the DXF's origin is the photo's first pin), and the dialog's wording in a current release. File → Open on the DXF (a new part, **Import to new part as 2D sketch**) is the fallback.

**Points through Curve Through XYZ Points (a possible second route).** Insert → Curve → **Curve Through XYZ Points** reads a text file of x y z rows (document units, no header) and makes a 3D curve; Convert Entities then brings it into a sketch. Our CSV has a header and two columns, so it would need its own file, *x y 0* per row, no header (a "Points (XYZ)" download; not built). Worth building only if the DXF route proves clumsy.

**The copy-and-paste route: still to evaluate.** A VBA macro (`.swp`) that reads the clipboard (Win32 calls) and calls `ISketchManager.CreateSpline2` with the points in metres, put on a toolbar with *Tools → Customize → Macro → New Macro Button*, would give Fusion's two clicks without an add-in ([cad-targets.md](cad-targets.md), SOLIDWORKS: about a day, written blind). What decides it: whether **SOLIDWORKS for Makers runs macros** (not stated by Dassault; a 2025 third-party review says most third-party add-ins are not supported), and whether anyone asks. Evaluate before building: find a Makers licence holder who can run a one-line macro.

## Siemens NX

NX is used in industry and rarely at home. The DXF is the route.

1. **File** → **Import** → **AutoCAD DXF/DWG**, pick the `-curve.dxf`. The import wizard opens.
2. Import to the **work part**. Units: **Metric** (millimetres). Import as **2D** (or 3D: the curve is flat at z = 0 either way). Layers: `CURVE`, and `CURVE_POINTS` if wanted.
3. Finish: the spline is a curve in the part, outside any sketch.
4. To use it in a sketch: open or create the sketch on the plane you want, then **Add Existing Curves** (or **Project Curve**) and pick it.

*To check:* the wizard's wording and defaults in a current NX (it maps DXF layers to NX layers on a page of its own), that the units follow the file's `$INSUNITS`, where the curve lands (the DXF's origin on the absolute coordinate system, XY plane), and that the spline is one curve. NX also reads a points file for *Spline → Through Points → Points from File* (x y z rows); the same "Points (XYZ)" download as SOLIDWORKS's second route would serve it.

## PTC Creo Parametric

Creo is industrial too, and rare at home. The DXF goes straight into a sketch.

1. Open or start a sketch on the plane you want (**Sketch**).
2. **Sketch** tab → **Get Data** → **File System**, pick the `-curve.dxf` (set the file type to DXF).
3. Click in the sketch to place it. In the **Import Section** (scale and rotate) box: **Scale 1**, rotation 0. Creo places the geometry by a point you pick, so to keep the DXF's origin, snap that point to the sketch's origin.
4. OK: the curve is sketch geometry at true size, if the part is in mm.

*To check:* whether Creo scales by the file's units or by the part's (a part in inches: the scale may need 1/25.4), that the spline stays a spline, the names in a current release (Get Data's place in the ribbon has moved between releases), and Creo's other route, **File** → **Open** of the DXF into a drawing or sketch. Creo's datum *Curve from File* reads `.ibl` point files (a header, then numbered x y z rows): a third use of a points download, with its own format.

## AutoCAD

AutoCAD reads DXF natively, so the file opens as it is: no wizard, no unit question.

1. **Open** the `-curve.dxf` (File → Open, files of type DXF): a drawing in mm with the spline on layer `CURVE` and the points on `CURVE_POINTS`.
2. To add it to a drawing you already have: **INSERT** the DXF as a block (Insert → Block, browse to the file), then **EXPLODE** it. If your drawing's units are not mm (`INSUNITS`), AutoCAD scales the block by the units the file declares: mm into an inch drawing comes in at 1/25.4, the right size.
3. The points are POINT entities: set **PDMODE** (say 3, a cross) and **PDSIZE** to see them.

*To check:* that the spline opens editable by its fit points (AutoCAD writes fit-point splines itself; ours carries control points only, so it may open as a control-vertex spline: SPLINEDIT can show either), the block-insert scaling with mismatched units, and AutoCAD LT (which reads DXF the same way).

**A copy-and-paste route with no add-in (an idea, not built).** AutoCAD's command line takes pasted coordinates: start **SPLINE** (fit points), paste one `x,y` per line, press Enter. A *Copy for AutoCAD* text, `_SPLINE` then the points as `x,y` lines and a blank line (`_LINE` for a stretch of two points between sharp corners), would make it one paste, in AutoCAD and AutoCAD LT alike, with nothing to install. *To check:* that a multi-line paste into the command line runs as typed input, the prompts after the last point in a current release, and that the text never reaches a command the user did not mean (it is plain input: a stray line is a stray command).

## Summary

| | Route | Smoothness | Built? | To check |
|---|---|---|---|---|
| **SOLIDWORKS** | Insert → DXF/DWG into a sketch | Wizard, a few clicks | Instructions here and on the desktop page | Sketch placement, editability, units; Makers and macros for the paste route |
| **NX** | File → Import → DXF, then Add Existing Curves | Wizard, then a sketch step | Instructions | Wizard defaults, units |
| **Creo** | Sketch → Get Data → File System | Place and scale 1 | Instructions | Scaling by units, ribbon names |
| **AutoCAD** | Open the DXF, or INSERT it as a block | Native | Instructions | Spline editability; a *Copy for AutoCAD* paste |

Possible additions, none built: a **Points (XYZ)** download (x y 0 per row, no header) for SOLIDWORKS's Curve Through XYZ Points and NX's points-from-file spline; a **Copy for AutoCAD** text. Build either only once someone uses these programs with splinelink.
