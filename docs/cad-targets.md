# CAD packages beyond Fusion — assessment

[← Back to the README](../README.md) · [fusion-import.md](fusion-import.md) · [fusion-palette.md](fusion-palette.md) · [future-work.md](future-work.md)

Research of 2026-12-03, done from documentation only; the claims that still need a check are listed at the end. **2026-12-11 (the owner): work started in the recommended order** (*Built so far*, below); SOLIDWORKS gets import instructions and no add-in, Inkscape and Blender move to before release, and NX, Creo and AutoCAD get import notes ([cad-import.md](cad-import.md)). The question: which CAD packages besides Fusion deserve a splinelink integration? Each is judged on (1) how common it is among home 3D-printing hobbyists, and (2) how smoothly splinelink would fit into it, with today's Fusion add-in as the benchmark.

## Built so far (2026-12-11)

| Target | What | Where | Tried |
|---|---|---|---|
| **Onshape** | *splinelink curve* custom feature: a plane and a Points box, Copy points pasted in, `skFitSpline` per stretch between sharp corners | `onshape/splinelink.fs` (offered on the desktop page as `splinelink-onshape.fs`) | **Not run in Onshape.** Its parser checked against `curvedata.py` by a Python transliteration (`tests/test_onshape_addon.py`), line breaks kept, turned into spaces or dropped in the paste. |
| **FreeCAD** | *Paste from splinelink* in the Edit menu (after Paste) and on the Sketcher toolbar: interpolated B-splines with their knot points (the measured points) shown, lines between corners, coincident joints, one undo step; a new sketch in the active Body | `freecad/splinelink` (`splinelink-freecad-addon.zip`) | **FreeCAD 26.3** (conda-forge, Linux): `tests/test_freecad_addon.py` with `FREECADCMD`, and the GUI offscreen (menu, toolbar, clipboard, an open sketch). Not on Windows or a Mac. |
| **OpenSCAD** | *Copy as OpenSCAD* on the desktop page: the points, the curve sampled every 0.5 mm, a module that draws it | `web/src/desktop/copy-as.ts` | **OpenSCAD 2021.01** (Ubuntu, CLI): the copied text, with and without sharp corners, renders as one 2D contour of the right size. |
| **Inkscape** (and anything that pastes SVG) | *Copy as SVG*: the page's spline as exact cubic Béziers in one path, sized in mm with px user units; `image/svg+xml` on the clipboard where the browser offers it (Chromium does), else text with a toast saying so | `web/src/desktop/copy-as.ts` | **Inkscape 1.2.2** (Ubuntu, under Xvfb, pasted over D-Bus): `image/svg+xml` on the clipboard pastes as the path, **1:1** (13.0062 mm for a 13.0062 mm gap); text alone pastes nothing. Inkscape reads a pasted path's coordinates as px and ignores the document's mm size: with mm user units the curve came in 3.78 times too small, hence px. Not tried on Windows or macOS, or from Chrome's own clipboard (the test put the type on the X clipboard with xclip). |
| **Blender** | *Add → Curve → splinelink curve*: a Bézier with the page's spline's exact handles (free at sharp corners), or a poly spline; mm scaled to the scene's unit scale; one undo step | `blender/splinelink` (`splinelink-blender-extension.zip`) | **Blender 5.0** (`bpy` module): `tests/test_blender_addon.py` with `BLENDER_PYTHON`, and the zip installed through Blender's extension system. Not in a desktop Blender. |
| **SOLIDWORKS, NX, Creo, AutoCAD** | Import notes, no add-in | [cad-import.md](cad-import.md), the desktop page | Not tried. |

## The benchmark: what the Fusion integration does

| Tier | Fusion today | What it relies on |
|---|---|---|
| **Phone-direct** | The splinelink logo opens a palette that loads the hosted page (`?fusion`). Once it is paired with the phone, each curve goes into the sketch being edited as one command, undone with one Ctrl+Z. | An embedded browser that loads an https URL (so the relay accepts its Origin, and the relay client, pairing and crypto are reused unchanged), a JS → Python bridge, and an API that adds a fitted spline to the *open* sketch |
| **Paste** | Copy points on the desktop page, then Insert → Paste from splinelink. The spline lands in the open sketch. | A scripting language with clipboard access and the same sketch API |
| **No install** | Insert DXF (`-curve.dxf`, mm) or the ImportSplineCSV script | DXF import that honours units |

Fusion is also the easiest market fit: a free personal-use licence, Windows and macOS, and the default recommendation in most "CAD for 3D printing" guides.

## Market: how common each one is among home 3D-printing hobbyists

No survey measures this directly. CNCCookbook's CAD surveys cover machinists, not 3D printing, and no forum poll with tallies turned up. The ranking below is a judgement from licences, platforms and how often each package is recommended to beginners, not a measured share.

| | Price for a hobbyist | Platforms | Standing with 3DP hobbyists |
|---|---|---|---|
| **Fusion** | Free personal use (non-commercial, under US$1,000 a year from it) | Windows, macOS | The default. Most guides and forum answers point beginners here first. |
| **Onshape** | Free plan: non-commercial, **every document public**. Standard costs US$1,500 a year. | Any browser, including Linux, ChromeOS and iPad | A clear second, and the usual pick for people without Windows or a Mac or who dislike Autodesk's licence. 3 million users across all plans; the share on the Free plan is not published. |
| **FreeCAD** | Free, open source (LGPL) | Windows, macOS, Linux | A loyal minority that is growing. 1.0 (Nov 2024) fixed the worst usability problems, and 26.3 is out today on a new three-releases-a-year schedule. Its opt-in telemetry is small (559 users) but telling: 47% Linux, and the two most-installed add-ons are 3D-printing ones (FusedFilamentDesign 26%, Gridfinity 18%). |
| **SOLIDWORKS** | "for Makers": US$48 a year (US$24 on offer now), non-commercial, under US$2,000 a year in sales | **Windows only** | Small among home printers. Used by engineers who also print at home, out of work habit. Maker files are watermarked and open only under a Maker licence. |

Rough order for our market: **Fusion > Onshape > FreeCAD > SOLIDWORKS**. Tinkercad is probably bigger than all but Fusion among absolute beginners, but it has no sketches to put a spline in (see *Others* below).

## Onshape

**Market: high. Integration: good for Paste, harder phone-direct.**

What the platform offers:

- **Extensions are an HTTPS page in an iframe** (an element tab, or the element right panel beside the BOM and configurations). This is architecturally the closest thing to Fusion's palette: the iframe would load our hosted page, so its Origin is the site's and the relay, pairing and crypto carry over unchanged. ([extensions](https://onshape-public.github.io/docs/app-dev/extensions/), [right panel](https://onshape-public.github.io/docs/app-dev/element-right-panel/))
- **The iframe cannot change the model.** Its postMessage API covers selection, message bubbles and opening or closing feature dialogs, nothing that writes geometry. Geometry goes through the REST API: `POST …/partstudios/…/features` adds a feature, for example a new sketch, to a Part Studio. ([right-panel messages](https://onshape-public.github.io/docs/app-dev/messages/element-right-panel/), [feature access](https://onshape-public.github.io/docs/api-adv/featureaccess/))
- **REST needs OAuth2** with the authorization-code flow and a client secret, so a small backend is required. It could live in the Cloudflare Worker that already runs the relay. For other people to use the app, the documented route is an **App Store listing** (a developer agreement, QA, beta testing). A single account cannot simply share an unlisted app. ([OAuth](https://onshape-public.github.io/docs/auth/oauth/), [launch checklist](https://onshape-public.github.io/docs/app-store/checklist/))
- **The API adds features. It does not edit the sketch the user has open.** A phone-direct curve would land as a new sketch feature on a chosen plane, not inside the sketch being edited. That is a step back from Fusion, though in Onshape's feature-list model it is natural.
- **FeatureScript custom features can take a string parameter** (a text box) and a CSV table (`TableData`). The sketch library has `skFitSpline` ("an interpolated spline through the given points"). ([UI spec](https://cad.onshape.com/FsDoc/uispec.html), [imports](https://cad.onshape.com/FsDoc/imports.html), [library](https://cad.onshape.com/FsDoc/library.html))
- **Insert DXF/DWG into a sketch** exists, with the units picked in the dialog. The file must be uploaded to the document first, and the units must be set *before* picking the file, because picking it closes the dialog. ([help](https://cad.onshape.com/help/Content/Sketch/insert_dwg_or_dxf.htm))

How splinelink would fit:

1. **Paste, as a custom feature (recommended first step).** A public Onshape document holds a "splinelink curve" FeatureScript feature: a sketch plane, a text box, and `skFitSpline` through the parsed points (mm, with the same parsing rules as `curvedata.py`). The workflow is Copy points on the desktop page, then in Onshape the feature button (added to the toolbar once from the public document), a plane, Ctrl+V and OK. That is about the same number of clicks as Fusion's Paste, with **no backend, no OAuth and no App Store**. It works on the Free plan, any OS and a Chromebook, and is **parametric**: the points live in the feature and can be pasted again later. To check: the string parameter's length limit (2000 points of copied text is about 32 KB) and whether pasting into the feature dialog is comfortable.
2. **Phone-direct, as an extension.** A right-panel extension loads a `?onshape` page (fusion.ts's contract made host-neutral). When a curve arrives, the backend adds an instance of the custom feature above with the points filled in. It needs OAuth through the Worker, an App Store listing, and handling for Onshape's API limits. To check: whether a REST call can instantiate a *custom* feature (the docs show only built-in ones; the documented way to learn the JSON is to make the feature in the UI and read it back), whether Free-plan accounts can use App Store apps, and how the step shows in undo history.
3. **No install: the DXF works today.** Upload it, open a sketch, Insert DXF, set mm, pick the file: about 6 steps.

Effort: (1) about 1–2 days, mostly FeatureScript and a test document. (2) about 1.5–2 weeks, mostly OAuth, the App Store paperwork and a second host in the page. Do (2) only if (1) gets used.

## FreeCAD

**Market: medium. Integration: easiest Paste of all, hardest phone-direct.**

What the platform offers:

- **Python, as in Fusion.** The add-in's logic carries over almost line for line: parse the table (`curvedata.py`), make a B-spline through the points, add it to the sketch being edited (`Gui.ActiveDocument.getInEdit()`), and wrap it in `openTransaction`/`commitTransaction` for one undo step. FreeCAD works in mm, so the Fusion add-in's /10 goes away. The clipboard is Qt's (`QApplication.clipboard().text()`, through FreeCAD's `PySide` shim). ([Qt in add-ons](https://www.freecad.org/dev/academy/guides/qt/))
- **No embedded browser.** QtWebEngine was removed during the 1.0 cycle (the Web workbench GUI and the old Start page went with it; [issue 12505](https://github.com/FreeCAD/FreeCAD/issues/12505), [PR 13134](https://github.com/FreeCAD/FreeCAD/pull/13134)). The palette design (fusion-palette.md, option (a)) does not carry over.
- **Phone-direct would mean a relay client in Python**: a WebSocket, HKDF and AES-GCM, which is option (b) that fusion-palette.md rejected for Fusion. The standard library has neither WebSocket nor AES-GCM. Add-ons may declare pip dependencies only from an allow-list, which has `autobahn` but **not `cryptography` or `websockets`** ([allow-list](https://github.com/FreeCAD/Addons/blob/main/Data/Python/3.14/Allowed-Packages)). The relay also refuses a request with no Origin, so the client would have to send the site's own. All of this is doable, but it means a second implementation of the link, outbox and crypto to keep in step with the TypeScript.
- **Distribution:** the Addon Manager's index (an issue or forum post, then a review, and the add-on must be "substantially complete"), or a custom repository URL that users add in settings. Macros go through the FreeCAD-macros repository. ([indexed add-ons](https://www.freecad.org/dev/academy/guides/indexed/), [manifest](https://www.freecad.org/dev/academy/topics/manifest/))
- **DXF import** can create sketches, but it needs an external DXF library from the Addon Manager first, and its unit handling was not confirmed. ([importDXF.py](https://github.com/FreeCAD/FreeCAD/blob/main/src/Mod/Draft/importDXF.py))

How splinelink would fit:

1. **Paste, as a small workbench or macro (recommended).** "Paste from splinelink" in the Sketcher, a port of `sketch.py` and `curvedata.py` sharing their tests' inputs. Same clicks as Fusion's Paste. Effort about 1–2 days, plus the Addon Manager review.
2. **Phone-direct:** only if FreeCAD users ask for it, and then preferably through a relay feature that needs no client crypto beyond what the allow-list offers. That would be a design decision (a new D-number), not a port.
3. **No install:** the DXF, if the importer keeps mm (to check).

**Found in FreeCAD 26.3 (2026-12-11, conda-forge on Linux, `tests/test_freecad_addon.py`).** An interpolated `Part.BSplineCurve` added to a sketch is stored by its poles, with no fit points; OCC puts a knot at every point for four or more points (three give one quadratic piece with no knot in the middle). `exposeInternalGeometry` adds the knot points (and control-point circles, which the add-on deletes): those are the measured points, held on the spline by internal-alignment constraints, and dragging one reshapes the spline, moving its neighbours a little (nothing holds them; Fusion keeps the other fit points where they are). The middle point of a three-point stretch gets a construction point held on the curve instead. `openTransaction`/`commitTransaction` give one undo step. A workbench manipulator finds a menu item only at a menu's top level: the Sketch menu's geometry tools are in a submenu, so the command goes in the Edit menu after Paste (every workbench) and at the end of the Sketcher toolbar. *Before:* to check in a real FreeCAD (26.3): how an interpolated B-spline behaves in the Sketcher. It may be stored by its poles, so the fit points would not stay draggable as they do in Fusion; the Sketcher's own interpolation tool would be the model to follow. Also check that `sketch.addGeometry` of an interpolated `Part.BSplineCurve` gives the expected curve, and the transaction's undo.

## SOLIDWORKS

**Market: low. Integration: capable but heavy. No add-in (the owner, 2026-12-11): import instructions ([cad-import.md](cad-import.md)); the copy-and-paste route (the VBA macro below) is still to evaluate.**

- **API:** `ISketchManager.CreateSpline2` puts a spline through x,y,z points (in **metres**) into the active sketch, and makes a sketch if none is active ([CreateSpline](https://help.solidworks.com/2018/English/api/sldworksapi/SolidWorks.Interop.sldworks~SolidWorks.Interop.sldworks.ISketchManager~CreateSpline.html), [CSV example](https://www.codestack.net/solidworks-api/document/sketch/csv-create-spline/)). Task panes can host any WinForms control ([task pane](https://www.codestack.net/labs/solidworks/swex/add-in/hosting-user-controls/task-pane/)). A WebView2 control there would run the hosted page, but nobody has documented doing it.
- **The cost:** a C#/.NET COM add-in, registered with `regasm` (the usual keys are in HKLM, so an admin installer) ([add-ins](https://www.codestack.net/solidworks-api/getting-started/add-ins/csharp/)). That is a third language next to Python and TypeScript, and Windows only. We have no SOLIDWORKS licence to test with.
- **Lighter route:** a VBA macro (`.swp`) that reads the clipboard through Win32 calls and calls `CreateSpline2`, which the user puts on a toolbar with *Tools → Customize → Macro → New Macro Button* ([macro buttons](https://www.codestack.net/solidworks-api/getting-started/macros/macro-buttons/)). That gives Paste-tier smoothness for about a day's work, written blind.
- **Unconfirmed, and it decides the rest:** whether SOLIDWORKS for Makers runs macros and third-party add-ins at all. The Makers FAQ ([3ds.com](https://www.3ds.com/store/faq/makers)) does not say. A 2025 third-party review says most third-party add-ins are not supported ([Engineers Rule](https://www.engineersrule.com/understanding-solidworks-for-makers/)). If Makers blocks them, the only route for hobbyists is the DXF.

## Others worth a line

- **Tinkercad:** a large beginner audience, but no sketches. It imports SVG, so the 1:1 SVG is the route, if Tinkercad's SVG import keeps scale (to check).
- **OpenSCAD:** popular with makers who script. A "Copy as OpenSCAD" (`polygon([[x,y],…])` or a points list) on the desktop page is minutes of work and needs no add-in.
- **Shapr3D, Plasticity:** DXF or SVG fallbacks only. No action.
- **Inkscape, Blender:** not CAD, but targets before release (the owner, 2026-12-04; moved from after release on 2026-12-11). See the next section.
- **NX, Creo, AutoCAD:** common in industry, no add-in planned: import notes in [cad-import.md](cad-import.md) (the owner, 2026-12-11).

## Beyond CAD: Inkscape and Blender

A target **before release** (the owner, 2026-12-04; moved from after release on 2026-12-11): the same two-click path into software that is not CAD but that makers use for curves. Built 2026-12-11: *Copy as SVG* and the Blender add-on (*Built so far*, above). Not researched against live documentation yet; what follows is a first sketch from what is known of each, and every point marked *to check* needs a real install.

**Why these two.** Inkscape is the free vector editor behind most hobby laser cutting, vinyl and plotter cutting and pen plotting, and many 2D CNC jobs: a captured profile there is a cut path. Blender is the free modeller many 3D-printing hobbyists already have for organic shapes: a captured profile there is a curve to spin (Screw modifier), extrude, bevel along, or model against. Both are free on Windows, macOS and Linux, so like FreeCAD they reach people without Fusion.

### Inkscape

- **No-install works today.** The 1:1 SVG declares its size in mm (`width="…mm"` with a viewBox in mm, `splinelink/output.py`), so opening or importing it in Inkscape should give true size. *To check:* that import keeps the scale in a document whose user unit is px, and that the curve and pins groups arrive as editable paths.
- **Paste tier, possibly with no add-in at all.** Inkscape 1.x pastes SVG markup from the clipboard as objects. A *Copy as SVG* on the desktop page (the curve as one path in mm, and the pins in their own group or left out) would make it Copy, then Ctrl+V in Inkscape: as few clicks as Fusion's Paste, nothing to install. *To check:* that a text/plain clipboard holding SVG markup pastes as objects on all three platforms (Inkscape may want the `image/svg+xml` MIME type, which the browser's async clipboard API may not offer), and at what scale; and whether the path should be smooth Béziers (Catmull-Rom through the points, as cutters want smooth paths) or the points as a polyline.
- **An extension, if pasting falls short.** Inkscape extensions are Python (`inkex`) run as a separate process on the document; an *Extensions → splinelink → Paste* that reads the copied table and adds a path is a port of `curvedata.py` plus a few lines. `inkex` has no clipboard access of its own (*to check* what the extension can use: Gtk is available inside Inkscape's Python on some platforms only).
- **Phone-direct: unlikely.** Extensions run once and exit; there is no persistent panel or embedded browser to hold a pairing.

### Blender

- **Paste tier: a small add-on, close to `sketch.py`.** *Built 2026-12-11 (above, Built so far) as* **Add → Curve → splinelink curve**, *in Object mode only (its `poll`), a Bézier with the desktop page's exact handles or a Poly line; what follows is the plan it came from.* An operator (*Add → Curve → From splinelink*, also in the Edit-mode Add menu) reads the copied table from `context.window_manager.clipboard`, parses it as `curvedata.py` does, and adds a curve object (a NURBS or poly spline through the points, or a Bézier with auto handles) at the 3D cursor. `bl_options = {'REGISTER', 'UNDO'}` makes it one undo step and gives the redo panel for free: spline type, scale, flip, close. Units: Blender's default is metres, so mm × 0.001 ÷ `unit_settings.scale_length`; a scene set up for 3D printing (scale 0.001, length in mm) then gets the numbers as they are. *To check:* that the scale is right in both setups, and which spline type is most useful (a Bézier is editable with handles; NURBS with endpoint order 4 interpolates less faithfully than Fusion's fitted spline).
- **Distribution:** Blender 4.2 and later install add-ons as *extensions* (a zip with `blender_manifest.toml`, dragged onto the window or listed on extensions.blender.org after a review). That is as easy as the Fusion zip.
- **Phone-direct: possible later, unlike FreeCAD's hardest point.** Blender has no embedded browser, so it would need a relay client in Python (WebSocket, HKDF, AES-GCM), the option (b) that fusion-palette.md rejected for Fusion. But extensions may bundle platform wheels (`wheels = [...]` in the manifest), so `cryptography` and `websockets` are allowed where FreeCAD's allow-list has neither. A modal timer or a background thread would poll the relay, and curves would be added on the main thread. Still a second implementation of the link, outbox and crypto to keep in step with the TypeScript, so a design decision (a new D-number), and only if Blender users ask.
- **No-install today:** the 1:1 SVG through Blender's SVG importer, which is known to scale by its own px conversion (*to check*: the factor, and whether mm-sized SVGs come in true size), or the DXF through the DXF importer extension (*to check*: units).

### Order

After the CAD packages' Paste tiers above, cheapest first: (1) *Copy as SVG* on the desktop page, if the Inkscape paste check passes, since it needs no add-in and also serves anything else that pastes SVG; (2) the Blender Paste add-on; (3) an Inkscape extension only if (1) fails. Phone-direct for either waits for demand.

## Summary

| | Market (3DP hobbyists) | Paste tier vs Fusion | Phone-direct vs Fusion | No-install fallback |
|---|---|---|---|---|
| **Fusion** (benchmark) | Highest | ✔ Paste from splinelink | ✔ palette, into the open sketch | DXF, ImportSplineCSV |
| **Onshape** | High | ✔ **About equal:** a public custom feature, paste into a text box, and the curve is parametric | ◐ An iframe extension like the palette, but the curve lands as a new sketch feature, not the open sketch, and it needs OAuth, a backend and an App Store listing | DXF (units chosen first) |
| **FreeCAD** | Medium (strong on Linux) | ✔ **Equal:** a near-direct Python port, mm natively | ✘ No embedded browser. A Python relay client would be a second crypto/link implementation | DXF (needs a library add-on; units to check) |
| **SOLIDWORKS** | Low (Windows, paid) | ◐ A VBA macro, untested; Makers may block macros (still to evaluate) | ✘ No add-in (the owner, 2026-12-11) | DXF, with import instructions ([cad-import.md](cad-import.md)) |

**Recommended order** (after open items 4 and 5, the real-phone checks and the end-to-end Fusion run):

1. **Onshape custom feature (Paste tier).** The biggest audience after Fusion, cheapest to build, and no account or server work. It also shows whether Onshape users want more.
2. **FreeCAD "Paste from splinelink".** A cheap port of code we already have, and it reaches Linux users, who have no Fusion.
3. **"Copy as OpenSCAD"** on the desktop page, if wanted. Trivial.
   Then the non-CAD targets (section above): *Copy as SVG* for Inkscape, a Blender Paste add-on.
4. **Onshape phone-direct extension.** Only once (1) is used. Plan the OAuth backend in the Worker and the App Store listing as the bulk of the work, and make the `?fusion` bridge host-neutral then.
5. **SOLIDWORKS:** no add-in (the owner, 2026-12-11); import instructions ([cad-import.md](cad-import.md)). The macro (Paste tier) is still to evaluate: first find out whether Makers runs macros.

*2026-12-11:* 1, 2, 3 and the non-CAD targets are built (*Built so far*); 4 waits, as planned, until the custom feature is used.

## Open questions (each needs a real install)

- Onshape: the length limit of a FeatureScript string parameter, and whether pasting into the feature dialog is comfortable. Whether REST can instantiate a custom feature, whether Free accounts can use App Store apps, and how an API-added feature undoes.
- FreeCAD: how interpolated B-splines behave in the Sketcher (fit points kept or not), one-step undo, and DXF import units.
- SOLIDWORKS for Makers: macros, the API and third-party add-ins, allowed or not. And the import steps in [cad-import.md](cad-import.md) (as for NX, Creo and AutoCAD).
- Tinkercad: SVG import scale.
- Inkscape: whether SVG markup on the clipboard (text/plain from the browser) pastes as objects, and at what scale; SVG import scale.
- Blender: curve scale in the default and the mm scene setup, SVG and DXF import scale. (The spline type is settled: Bézier, with Poly as the other choice.)
