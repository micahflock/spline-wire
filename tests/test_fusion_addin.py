"""The Fusion add-in, run against a minimal stand-in for Fusion's adsk API."""
import importlib
import sys
import types
from pathlib import Path

import pytest

ADDIN_DIR = Path(__file__).parent.parent / "fusion"


# --- a fake of the parts of adsk.core / adsk.fusion the add-ins use --------------------------
# Events can be fired; palettes are kept by id (a test can delete them, as a workspace switch may);
# a command's execute() runs its commandCreated handlers, then (unless the test cancels the
# dialog) its execute handlers, then its destroy handlers, as Fusion runs one.

class Point3D:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z

    @staticmethod
    def create(x, y, z):
        return Point3D(x, y, z)


class ObjectCollection(list):
    @staticmethod
    def create():
        return ObjectCollection()

    def add(self, item):
        self.append(item)


class SketchPoint:
    def __init__(self, geometry, sketch=None):
        self.geometry, self._sketch = geometry, sketch

    def merge(self, other):
        """Fusion's SketchPoint.merge: `other` goes, and what used it uses this point."""
        s = self._sketch
        s.points.remove(other)
        for fit in s.splines:
            fit[:] = [self if p is other else p for p in fit]
        s.lines[:] = [tuple(self if p is other else p for p in line) for line in s.lines]
        return True


# Sketch planes as (the sketch's x axis, its y axis) in model space. Fusion's XZ plane sketch has
# its y along -Z: seen from the Front (Z up), it is seen from behind and its y runs down the screen.
XY_PLANE = ((1, 0, 0), (0, 1, 0))
XZ_PLANE = ((1, 0, 0), (0, 0, -1))


class FakeSketch:
    """A sketch as Fusion's API makes one: a spline from Point3Ds, with a sketch point made for
    each (its fit points); a line from two sketch points or Point3Ds. self.points: every sketch
    point; self.splines: each spline's fit points; self.lines: each line's two points. `axes`:
    its plane (XY_PLANE...), through the origin, for modelToSketchSpace."""
    def __init__(self, name="Sketch1", axes=XY_PLANE):
        self.points, self.splines, self.lines, self.name, self.axes = [], [], [], name, axes
        sketch = self
        self.sketchPoints = types.SimpleNamespace(add=self._add_point)

        class Splines:
            def add(self, fit_points):
                if not all(isinstance(p, Point3D) for p in fit_points):
                    raise RuntimeError("fit points must be Point3D")
                fit = [sketch._add_point(p) for p in fit_points]
                sketch.splines.append(fit)
                return types.SimpleNamespace(fitPoints=types.SimpleNamespace(item=lambda i: fit[i], count=len(fit)))

        def line(a, b):
            ends = tuple(p if isinstance(p, SketchPoint) else sketch._add_point(p) for p in (a, b))
            sketch.lines.append(ends)
            return types.SimpleNamespace(startSketchPoint=ends[0], endSketchPoint=ends[1])
        lines = types.SimpleNamespace(addByTwoPoints=line)
        self.sketchCurves = types.SimpleNamespace(sketchFittedSplines=Splines(), sketchLines=lines)
        self.coincident = []
        self.geometricConstraints = types.SimpleNamespace(addCoincident=lambda a, b: self.coincident.append((a, b)))

    def _add_point(self, xyz):
        p = SketchPoint(xyz, self)
        self.points.append(p)
        return p

    def modelToSketchSpace(self, p):
        (xx, xy, xz), (yx, yy, yz) = self.axes
        return Point3D(p.x * xx + p.y * xy + p.z * xz, p.x * yx + p.y * yy + p.z * yz, 0.0)


def look(app, ahead, up):
    """The viewport's camera looking along `ahead` with `up` up, at the origin."""
    app.activeViewport = types.SimpleNamespace(camera=types.SimpleNamespace(
        eye=Point3D(-10 * ahead[0], -10 * ahead[1], -10 * ahead[2]), target=Point3D(0, 0, 0),
        upVector=Point3D(*up)))


class FakeDesign:
    def __init__(self):
        self.created = []
        design = self

        class Sketches:
            def add(self, plane):
                s = FakeSketch(name="")
                s.plane = plane
                design.created.append(s)
                return s
        self.rootComponent = types.SimpleNamespace(sketches=Sketches(), xYConstructionPlane="XY")


def _cast(kind):
    return staticmethod(lambda obj: obj if isinstance(obj, kind) else None)


class Event:
    def __init__(self):
        self.handlers = []

    def add(self, handler):
        self.handlers.append(handler)

    def remove(self, handler):
        self.handlers.remove(handler)

    def fire(self, args=None):
        args = args if args is not None else types.SimpleNamespace()
        for h in list(self.handlers):
            h.notify(args)
        return args


class Controls:
    def __init__(self):
        self.items = {}

    def itemById(self, cid):
        return self.items.get(cid)

    def addCommand(self, cmd_def):
        control = types.SimpleNamespace(isPromoted=False, deleteMe=lambda: self.items.pop(cmd_def.id))
        self.items[cmd_def.id] = control
        return control


class ToolbarPanels:
    """A toolbar tab's panels: the add-in adds its own."""
    def __init__(self):
        self.items = {}

    def itemById(self, pid):
        return self.items.get(pid)

    def add(self, pid, name):
        panel = types.SimpleNamespace(id=pid, name=name, controls=Controls(), deleteMe=lambda: self.items.pop(pid))
        self.items[pid] = panel
        return panel


class SelectionInput:
    def __init__(self, chosen, name="", prompt=""):
        self.filters, self.limits, self._chosen = [], None, chosen
        self.name, self.prompt = name, prompt

    def addSelectionFilter(self, name):
        self.filters.append(name)

    def setSelectionLimits(self, low, high):
        self.limits = (low, high)

    @property
    def selectionCount(self):
        return len(self._chosen)

    def selection(self, i):
        return types.SimpleNamespace(entity=self._chosen[i])


class CommandDefinitions:
    def __init__(self, dialog):
        self.items, self.dialog = {}, dialog       # dialog: what the person does in a command's dialog

    def itemById(self, cid):
        return self.items.get(cid)

    def addButtonDefinition(self, cid, name, tooltip, resources=""):
        defs = self
        cmd = types.SimpleNamespace(id=cid, name=name, resources=resources, commandCreated=Event(), runs=[])

        def execute():
            inputs = []
            command = types.SimpleNamespace(execute=Event(), destroy=Event())
            command.commandInputs = types.SimpleNamespace(
                addSelectionInput=lambda cid, name, prompt: inputs.append(
                    SelectionInput(defs.dialog.get("pick", []), name, prompt)) or inputs[-1])
            cmd.commandCreated.fire(types.SimpleNamespace(command=command))
            ran = None
            if not (inputs and defs.dialog.get("cancel")):
                ran = command.execute.fire(types.SimpleNamespace(executeFailed=False, executeFailedMessage=""))
            command.destroy.fire()
            cmd.runs.append(types.SimpleNamespace(inputs=inputs, args=ran))
        cmd.execute = execute
        cmd.deleteMe = lambda: defs.items.pop(cid)
        self.items[cid] = cmd
        return cmd


class Palette:
    def __init__(self, palettes, pid, name, url, visible):
        self.id, self.name, self.htmlFileURL, self.isVisible = pid, name, url, visible
        self.incomingFromHTML, self.closed, self.sent, self._palettes = Event(), Event(), [], palettes
        self.dockingState = None

    def sendInfoToHTML(self, action, data):
        self.sent.append((action, data))
        return "OK"

    def deleteMe(self):
        self._palettes.items.pop(self.id)


class Palettes:
    def __init__(self):
        self.items = {}

    def itemById(self, pid):
        return self.items.get(pid)

    def add(self, pid, name, url, visible, close_button, resizable, width, height):
        self.items[pid] = Palette(self, pid, name, url, visible)
        return self.items[pid]


def fake_fusion(monkeypatch, panel_ids, tab_ids=("SolidTab", "SketchTab")):
    """Install a fake `adsk` and return (app, panels). The Design workspace's tabs are ui.tabs."""
    panels = {pid: types.SimpleNamespace(controls=Controls()) for pid in panel_ids}
    tabs = {tid: types.SimpleNamespace(toolbarPanels=ToolbarPanels()) for tid in tab_ids}
    design = types.SimpleNamespace(toolbarTabs=types.SimpleNamespace(itemById=tabs.get))
    dialog = {}
    ui = types.SimpleNamespace(
        commandDefinitions=CommandDefinitions(dialog), palettes=Palettes(), workspaceActivated=Event(),
        allToolbarPanels=types.SimpleNamespace(itemById=panels.get), messages=[], tabs=tabs,
        workspaces=types.SimpleNamespace(itemById=lambda wid: design if wid == "FusionSolidEnvironment" else None),
    )
    ui.messageBox = lambda *a: ui.messages.append(a[0])
    app = types.SimpleNamespace(userInterface=ui, activeProduct=FakeDesign(), activeEditObject=None,
                                version="2705.1.30", custom={}, fired=[], dialog=dialog)

    def register(eid):
        app.custom[eid] = Event()
        return app.custom[eid]
    app.registerCustomEvent = register
    app.unregisterCustomEvent = lambda eid: app.custom.pop(eid)
    app.fireCustomEvent = lambda eid, info: app.fired.append((eid, info))

    core = types.ModuleType("adsk.core")
    core.Application = types.SimpleNamespace(get=lambda: app)
    core.Point3D, core.ObjectCollection = Point3D, ObjectCollection
    for name in ("CommandCreatedEventHandler", "CommandEventHandler", "CustomEventHandler",
                 "WorkspaceEventHandler", "HTMLEventHandler", "UserInterfaceGeneralEventHandler"):
        setattr(core, name, type(name, (), {}))
    core.HTMLEventArgs = types.SimpleNamespace(cast=lambda args: args)
    core.PaletteDockingStates = types.SimpleNamespace(PaletteDockStateRight="right")
    fusion = types.ModuleType("adsk.fusion")
    fusion.Design = types.SimpleNamespace(cast=_cast(FakeDesign).__func__)
    fusion.Sketch = types.SimpleNamespace(cast=_cast(FakeSketch).__func__)
    adsk = types.ModuleType("adsk")
    adsk.core, adsk.fusion = core, fusion
    monkeypatch.setitem(sys.modules, "adsk", adsk)
    monkeypatch.setitem(sys.modules, "adsk.core", core)
    monkeypatch.setitem(sys.modules, "adsk.fusion", fusion)
    monkeypatch.syspath_prepend(str(ADDIN_DIR))
    return app, panels


# The add-in's folder, fusion/splinelink, has the name of this repo's pipeline package, so the tests
# import it under another name: its modules import each other relatively, whatever the package's name.
ADDIN = "splinelink"
ADDIN_PACKAGE = "splinelink_addin"


def _import(folder, module, package=None):
    """fusion/<folder>/<module>.py, imported as Fusion does it: a package named after the folder
    (or `package`), made afresh."""
    package = package or folder
    for name in [n for n in sys.modules if n == package or n.startswith(package + ".")]:
        sys.modules.pop(name, None)
    pkg = types.ModuleType(package)
    pkg.__path__ = [str(ADDIN_DIR / folder)]
    sys.modules[package] = pkg
    return importlib.import_module(f"{package}.{module}")


@pytest.fixture
def addin(monkeypatch):
    app, panels = fake_fusion(monkeypatch, ["InsertPanel", "SolidCreatePanel", "SketchCreatePanel"])
    module = _import(ADDIN, ADDIN, ADDIN_PACKAGE)
    yield module, app, panels
    module.palette.stop(app)            # the palette module's state lives across tests otherwise


TABLE = "x_mm\ty_mm\n0.0000\t0.0000\n10.0000\t5.0000\n20.0000\t3.0000\n"


def test_paste_into_the_active_sketch_converts_mm_to_cm(addin):
    module, app, _ = addin
    app.activeEditObject = FakeSketch()
    sketch = module.paste_points(app, TABLE)
    assert sketch is app.activeEditObject
    assert [(p.geometry.x, p.geometry.y) for p in sketch.points] == [(0, 0), (1.0, 0.5), (2.0, 0.3)]
    assert len(sketch.splines) == 1 and sketch.splines[0][0] is sketch.points[0]


def test_paste_without_an_open_sketch_makes_one_on_xy(addin):
    module, app, _ = addin
    sketch = module.paste_points(app, TABLE)
    assert app.activeProduct.created == [sketch]
    assert sketch.plane == "XY" and sketch.name == "splinelink"


def test_the_splines_fit_points_are_the_only_points(addin):
    """No separate point over each fit point (the Fusion run, 2026-12-03: one was picked first when editing)."""
    module, app, _ = addin
    sketch = app.activeEditObject = FakeSketch()
    module.paste_points(app, TABLE)
    assert sketch.points == sketch.splines[0]


def _xy(sketch):
    return [(p.geometry.x, p.geometry.y) for p in sketch.points]


def test_a_sketch_seen_from_behind_gets_the_curve_as_the_photo_shows_it(addin):
    """The XZ plane looked at from the Front (Z up): its y runs down the screen, so the photo's y
    goes to the sketch's -y, and the curve looks on screen as in the photo (the owner, 2026-12-12)."""
    module, app, _ = addin
    look(app, ahead=(0, 1, 0), up=(0, 0, 1))
    sketch = app.activeEditObject = FakeSketch(axes=XZ_PLANE)
    module.paste_points(app, TABLE)
    assert _xy(sketch) == [(0, 0), (1.0, -0.5), (2.0, -0.3)]


def test_a_sketch_seen_from_the_front_keeps_its_axes(addin):
    module, app, _ = addin
    look(app, ahead=(0, 0, -1), up=(0, 1, 0))                    # Top of a Y-up design: XY face on
    sketch = app.activeEditObject = FakeSketch()
    module.paste_points(app, TABLE)
    assert _xy(sketch) == [(0, 0), (1.0, 0.5), (2.0, 0.3)]


def test_a_turned_view_turns_the_curve_by_a_quarter(addin):
    """The view's up along the sketch's -x: the photo's up goes there, its right along +y."""
    module, app, _ = addin
    look(app, ahead=(0, 0, -1), up=(-1, 0.2, 0))
    sketch = app.activeEditObject = FakeSketch()
    module.paste_points(app, TABLE)
    assert _xy(sketch) == [(0, 0), (-0.5, 1.0), (-0.3, 2.0)]


@pytest.mark.parametrize("ahead, up", [((1, 0, 0), (0, 0, 1)),          # XY seen edge-on
                                       ((0, 0, 0), (0, 0, 1))])         # no view direction
def test_an_edge_on_or_unreadable_view_keeps_the_sketchs_axes(addin, ahead, up):
    module, app, _ = addin
    look(app, ahead, up)
    sketch = app.activeEditObject = FakeSketch()
    module.paste_points(app, TABLE)
    assert _xy(sketch) == [(0, 0), (1.0, 0.5), (2.0, 0.3)]


def test_photo_axes_picks_the_axis_aligned_frame_nearest_the_view(addin):
    module, _, _ = addin
    sk = module.sketch
    assert sk.photo_axes((1, 0), (0, 1)) == ((1, 0), (0, 1))
    assert sk.photo_axes((1, 0), (0, -1)) == ((1, 0), (0, -1))          # from behind: mirrored
    assert sk.photo_axes((0.8, 0.6), (-0.6, 0.8)) == ((1, 0), (0, 1))   # 37° off: nearest is square
    assert sk.photo_axes((0.6, 0.8), (-0.8, 0.6)) == ((0, 1), (-1, 0))  # 53° off: the quarter turn
    assert sk.photo_axes((1, 0), (0, 0.2)) == sk.SKETCH_AXES            # nearly edge-on


def test_bad_clipboard_or_no_design_is_a_friendly_error(addin):
    module, app, _ = addin
    with pytest.raises(ValueError, match="Copy points"):
        module.paste_points(app, "some text someone copied")
    app.activeProduct = object()
    with pytest.raises(ValueError, match="Open a design"):
        module.paste_points(app, TABLE)


def test_run_puts_the_logo_on_the_solid_and_sketch_toolbars_and_paste_in_the_insert_menu(addin):
    module, app, panels = addin
    module.run({})
    ui = app.userInterface
    assert ui.messages == []
    for tab_id, panel_id in module.toolbar.TABS.items():
        panel = ui.tabs[tab_id].toolbarPanels.itemById(panel_id)
        assert panel.name == "splinelink"
        assert panel.controls.itemById(module.palette.SHOW_ID).isPromoted        # the logo, on the toolbar
        assert not panel.controls.itemById(module.CMD_ID).isPromoted             # paste, in its dropdown
    paste = panels["InsertPanel"].controls.itemById(module.CMD_ID)
    assert paste is not None and not paste.isPromoted                            # in the Insert menu
    assert ui.commandDefinitions.itemById(module.CMD_ID).name == "Paste from splinelink"
    assert panels["SketchCreatePanel"].controls.items == {} and panels["SolidCreatePanel"].controls.items == {}
    module.stop({})
    assert all(t.toolbarPanels.items == {} for t in ui.tabs.values())
    assert all(p.controls.items == {} for p in panels.values())
    assert ui.commandDefinitions.items == {}


def test_both_buttons_have_icons_for_every_size_and_theme(addin):
    module, app, _ = addin
    module.run({})
    defs = app.userInterface.commandDefinitions
    for cid in (module.palette.SHOW_ID, module.CMD_ID):
        names = {f.name for f in Path(defs.itemById(cid).resources).iterdir()}
        assert {f"{n}x{n}{theme}{scale}.png" for n in (16, 32, 64) for theme in ("", "-dark")
                for scale in ("", "@2x")} <= names


def test_without_the_solid_and_sketch_tabs_the_logo_goes_on_the_create_panels(monkeypatch):
    app, panels = fake_fusion(monkeypatch, ["InsertPanel", "SolidCreatePanel", "SketchCreatePanel"], tab_ids=())
    module = _import(ADDIN, ADDIN, ADDIN_PACKAGE)
    module.run({})
    for panel_id in ("SolidCreatePanel", "SketchCreatePanel"):
        assert panels[panel_id].controls.itemById(module.palette.SHOW_ID).isPromoted
    assert panels["InsertPanel"].controls.itemById(module.CMD_ID) is not None
    module.stop({})
    assert all(p.controls.items == {} for p in panels.values())
    assert app.userInterface.commandDefinitions.items == {}


@pytest.mark.parametrize("text, expected", [
    ("x_mm\ty_mm\n1\t2\n3\t4\n", [(1, 2), (3, 4)]),              # what splinelink copies
    ("x_cm,y_cm,z_cm\n1,2,0\n3,4,0\n", [(10, 20), (30, 40)]),    # cm header, xyz
    ("1.5 -2e1\n.5 3\n", [(1.5, -20), (0.5, 3)]),                # spaces, exponents
    ("X (in);Y (in)\n1;0\n0;1\n", [(25.4, 0), (0, 25.4)]),       # inches, semicolons
    ("Inches\n1 0\n0 1\n", [(25.4, 0), (0, 25.4)]),
    ("points in mm\n1\t2\n3\t4\n", [(1, 2), (3, 4)]),             # "in" the word, not the unit
    ("x in cm, y in cm\n1,2\n3,4\n", [(10, 20), (30, 40)]),
    ("1\t2\n3\t4\nx_cm\ty_cm\n5\t6\n", [(1, 2), (3, 4), (5, 6)]),   # units are set by a header, not mid-table
])
def test_parse_points_formats(addin, text, expected):
    import numpy as np
    from splinelink_addin import curvedata
    np.testing.assert_allclose(curvedata.parse_table(text)[0], expected)


CORNER_TABLE = ("x_mm\ty_mm\tcorner\n0.0000\t0.0000\t0\n10.0000\t0.0000\t0\n20.0000\t0.0000\t1\n"
                "20.0000\t10.0000\t1\n30.0000\t12.0000\t0\n40.0000\t10.0000\t0\n")


def test_a_corner_column_breaks_the_curve(addin):
    from splinelink_addin import curvedata
    points, corners = curvedata.parse_table(CORNER_TABLE)
    assert len(points) == 6 and corners == [2, 3]
    # Without the header's "corner" a third number is z, and the ends are never corners.
    assert curvedata.parse_table("1 2 1\n3 4 1\n5 6 1\n")[1] == []
    assert curvedata.parse_table("x\ty\tcorner\n1\t2\t1\n3\t4\t1\n5\t6\t1\n")[1] == [1]


def test_paste_with_corners_puts_one_spline_per_piece_joined_at_the_corners(addin):
    module, app, _ = addin
    sketch = app.activeEditObject = FakeSketch()
    module.paste_points(app, CORNER_TABLE)
    assert len(sketch.points) == 6
    # 0-1-2 and 3-4-5 are splines; 2-3, two points, is a line; each starts where the last ended.
    assert [[sketch.points.index(p) for p in s] for s in sketch.splines] == [[0, 1, 2], [3, 4, 5]]
    assert [(sketch.points.index(a), sketch.points.index(b)) for a, b in sketch.lines] == [(2, 3)]


def test_pieces_are_held_together_where_a_point_will_not_merge(addin, monkeypatch):
    module, app, _ = addin
    sketch = app.activeEditObject = FakeSketch()
    monkeypatch.setattr(SketchPoint, "merge", lambda self, other: False)
    module.paste_points(app, CORNER_TABLE)
    # The second spline's first point stays, held on the line's end by a coincident constraint.
    assert sketch.coincident == [(sketch.lines[0][1], sketch.splines[1][0])]


def test_copied_table_round_trips_through_the_addin_parser():
    import numpy as np

    from splinelink.output import points_tsv
    sys.path.insert(0, str(ADDIN_DIR / "splinelink"))
    try:
        import curvedata
    finally:
        sys.path.pop(0)
    pts = np.array([[0.0, 0.0], [12.3456, -7.25], [30.5, 4.125]])
    np.testing.assert_allclose(curvedata.parse_table(points_tsv(pts))[0], pts, atol=1e-4)


def test_curvedata_stands_alone_for_its_copies():
    """FreeCAD's and Blender's add-ons carry copies of curvedata.py (their tests check the bytes)
    without the Fusion add-in's other modules: it imports nothing but the standard library."""
    import ast
    tree = ast.parse((ADDIN_DIR / ADDIN / "curvedata.py").read_text(encoding="utf-8"))
    imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not [n for n in imports if isinstance(n, ast.ImportFrom) and n.level], "a relative import"
    names = {a.name for n in imports if isinstance(n, ast.Import) for a in n.names} \
        | {n.module for n in imports if isinstance(n, ast.ImportFrom)}
    assert {name.split(".")[0] for name in names} <= set(sys.stdlib_module_names) | {"__future__"}


# --- the palette (fusion/splinelink/palette.py, docs/fusion-palette.md) -----------------------

FUSION_PAGE = Path(__file__).parent.parent / "web" / "src" / "desktop" / "fusion.ts"
CURVE = '{"v": 1, "id": "0mi4x2-ab12", "photo": "IMG_0042.jpg", "points_mm": [[0, 0], [10, 5], [20, 3]], "how": "%s"}'


@pytest.fixture
def phone(addin):
    """The add-in started, with its palette shown by the logo button."""
    module, app, panels = addin
    module.run({})
    app.userInterface.commandDefinitions.itemById(module.palette.SHOW_ID).execute()
    return module.palette, app, panels


def _request(app, action, data, palette_id="SplineLinkPhone"):
    """The page's adsk.fusionSendData(action, data): the add-in's returnData, parsed."""
    import json
    args = types.SimpleNamespace(action=action, data=data, returnData="")
    app.userInterface.palettes.itemById(palette_id).incomingFromHTML.fire(args)
    return json.loads(args.returnData)


def _pushed(app, palette_id="SplineLinkPhone"):
    import json
    return [(a, json.loads(d)) for a, d in app.userInterface.palettes.itemById(palette_id).sent]


def test_the_palette_waits_for_the_logo_button_and_stop_removes_everything(addin):
    module, app, panels = addin
    module.run({})
    ui = app.userInterface
    assert ui.messages == []
    assert ui.palettes.items == {}                       # the palette waits for the button
    ui.commandDefinitions.itemById(module.palette.SHOW_ID).execute()
    module.stop({})
    assert ui.palettes.items == {} and app.custom == {} and ui.commandDefinitions.items == {}
    assert all(p.controls.items == {} for p in panels.values()) and ui.workspaceActivated.handlers == []
    assert all(t.toolbarPanels.items == {} for t in ui.tabs.values())


def test_the_logo_button_shows_the_hosted_page_and_toggles_it(phone):
    palette, app, _ = phone
    ui = app.userInterface
    shown = ui.palettes.itemById(palette.PALETTE_ID)
    assert shown.htmlFileURL == "https://splinelink.com/?fusion"   # https: Origin null is refused
    assert shown.isVisible and shown.dockingState == "right" and len(shown.incomingFromHTML.handlers) == 1
    button = ui.commandDefinitions.itemById(palette.SHOW_ID)
    button.execute()
    assert ui.palettes.itemById(palette.PALETTE_ID) is shown and not shown.isVisible   # hidden, still running
    button.execute()
    assert ui.palettes.itemById(palette.PALETTE_ID) is shown and shown.isVisible


def test_status_names_the_sketch_being_edited_and_the_add_in(phone):
    palette, app, _ = phone
    assert _request(app, "status", '{"v": 1}') == {"ok": True, "v": 1, "addin": palette.VERSION, "sketch": None}
    app.activeEditObject = FakeSketch(name="Sketch3")
    assert _request(app, "status", '{"v": 1}')["sketch"] == "Sketch3"


def test_the_manifest_carries_the_add_in_version(phone):
    import json
    palette, _, _ = phone
    manifest = json.loads((ADDIN_DIR / "splinelink" / "splinelink.manifest").read_text(encoding="utf-8"))
    assert manifest["version"] == palette.VERSION
    # Fusion's Add-Ins dialog shows the description: it names both commands, in plain ASCII.
    description = manifest["description"][""]
    assert description.isascii() and "Paste from splinelink" in description and "logo" in description


def test_the_commands_are_named_for_what_they_do(phone):
    """Names and tooltips a person sees (the 2026-12-06 Log entry in web-build.md lists each text)."""
    palette, app, _ = phone
    defs = app.userInterface.commandDefinitions
    names = {cid: defs.itemById(cid).name for cid in (palette.SHOW_ID, palette.INTO_ID, palette.NEW_ID)}
    assert names == {palette.SHOW_ID: "splinelink", palette.INTO_ID: "Insert splinelink curve",
                     palette.NEW_ID: "Insert splinelink curve in a new sketch"}
    assert "palette" in palette.SHOW_TOOLTIP and "panel" not in palette.SHOW_TOOLTIP


def test_a_curve_goes_into_the_sketch_being_edited_as_one_command(phone):
    palette, app, _ = phone
    sketch = app.activeEditObject = FakeSketch(name="Sketch3")
    assert _request(app, "insert", CURVE % "auto") == {"ok": True, "queued": True}
    assert sketch.splines == []                          # nothing inside the palette's HTML event
    _deliver(app)
    assert len(app.userInterface.commandDefinitions.itemById(palette.INTO_ID).runs) == 1   # one undo step
    assert [(p.geometry.x, p.geometry.y) for p in sketch.points] == [(0, 0), (1.0, 0.5), (2.0, 0.3)]   # mm -> cm
    assert len(sketch.splines) == 1 and app.activeProduct.created == []
    assert _pushed(app) == [("inserted", {"v": 1, "id": "0mi4x2-ab12", "ok": True, "sketch": "Sketch3", "points": 3})]


def test_the_palette_matches_the_curve_to_the_view_too(phone):
    _, app, _ = phone
    look(app, ahead=(0, 1, 0), up=(0, 0, 1))
    sketch = app.activeEditObject = FakeSketch(name="Sketch1", axes=XZ_PLANE)
    _request(app, "insert", CURVE % "auto")
    _deliver(app)
    assert _xy(sketch) == [(0, 0), (1.0, -0.5), (2.0, -0.3)]


def test_a_curve_with_a_sharp_corner_goes_in_as_two_splines(phone):
    _, app, _ = phone
    sketch = app.activeEditObject = FakeSketch(name="Sketch3")
    curve = (CURVE % "ask").replace('"how"', '"corners": [1], "how"')
    assert _request(app, "insert", curve) == {"ok": True, "queued": True}
    _deliver(app)
    assert len(sketch.points) == 3 and sketch.splines == [] and len(sketch.lines) == 2
    assert sketch.lines[0][1] is sketch.lines[1][0]


def test_an_arriving_curve_waits_when_no_sketch_is_open(phone):
    _, app, _ = phone
    assert _request(app, "insert", CURVE % "auto") == {"ok": True, "queued": False, "sketch": None}
    assert app.fired == [] and app.activeProduct.created == []


def test_the_sketch_closed_before_the_command_ran(phone):
    _, app, _ = phone
    app.activeEditObject = FakeSketch()
    _request(app, "insert", CURVE % "auto")
    app.activeEditObject = None
    _deliver(app)
    [(action, reply)] = _pushed(app)
    assert reply["ok"] is False and "No sketch" in reply["error"] and app.activeProduct.created == []


def test_insert_with_no_sketch_asks_for_a_plane_xy_if_none(phone):
    palette, app, _ = phone
    assert _request(app, "insert", CURVE % "ask") == {"ok": True, "queued": True}
    _deliver(app)
    [run] = app.userInterface.commandDefinitions.itemById(palette.NEW_ID).runs
    [pick] = run.inputs
    assert pick.filters == ["ConstructionPlanes", "PlanarFaces"] and pick.limits == (0, 1)
    assert pick.name == "Sketch plane" and "OK for the XY plane" in pick.prompt
    [made] = app.activeProduct.created
    assert made.plane == "XY" and made.name == "splinelink · IMG_0042" and len(made.splines) == 1
    assert _pushed(app)[0][1]["sketch"] == "splinelink · IMG_0042"


def test_insert_on_a_picked_face(phone):
    _, app, _ = phone
    app.dialog["pick"] = ["face 7"]
    _request(app, "insert", CURVE % "ask")
    _deliver(app)
    assert app.activeProduct.created[0].plane == "face 7"


def test_insert_with_a_sketch_open_goes_into_it_without_a_dialog(phone):
    palette, app, _ = phone
    sketch = app.activeEditObject = FakeSketch(name="Sketch3")
    _request(app, "insert", CURVE % "ask")
    _deliver(app)
    assert len(sketch.splines) == 1 and app.userInterface.commandDefinitions.itemById(palette.NEW_ID).runs == []


def test_a_cancelled_dialog_inserts_nothing_and_says_so(phone):
    _, app, _ = phone
    app.dialog["cancel"] = True
    _request(app, "insert", CURVE % "ask")
    _deliver(app)
    [(action, reply)] = _pushed(app)
    assert reply == {"v": 1, "id": "0mi4x2-ab12", "ok": False, "error": "Not inserted: the dialog was cancelled.",
                     "cancelled": True}
    assert app.activeProduct.created == []


def test_a_failed_insert_is_undone_and_reported(phone):
    palette, app, _ = phone
    app.activeEditObject = FakeSketch()
    _request(app, "insert", CURVE % "auto")
    app.activeProduct = object()                         # not a design any more
    _deliver(app)
    [run] = app.userInterface.commandDefinitions.itemById(palette.INTO_ID).runs
    assert run.args.executeFailed and "Open a design" in run.args.executeFailedMessage
    assert "Open a design" in _pushed(app)[0][1]["error"]


@pytest.mark.parametrize("action, data, message", [
    ("delete", '{"v": 1}', "doesn't know"),
    ("status", None, "too much data, or none"),
    ("status", "alert(1)", "isn't JSON"),
    ("status", '{"v": 2}', "don't match"),
    ("status", "[1]", "don't match"),
    ("insert", '{"v": 1, "pad": "' + "x" * 300000 + '"}', "too much data"),
    ("insert", (CURVE % "auto").replace('"0mi4x2-ab12"', '"../etc"'), "no usable id"),
    ("insert", (CURVE % "auto").replace('"0mi4x2-ab12"', "7"), "no usable id"),
    ("insert", CURVE % "now", "doesn't know"),
    ("insert", (CURVE % "auto").replace("[[0, 0], [10, 5], [20, 3]]", "[[0, 0]]"), "2 to 2000"),
    ("insert", (CURVE % "auto").replace("[10, 5]", "[NaN, 5]"), "2 to 2000"),
    ("insert", (CURVE % "auto").replace("[10, 5]", "[1e6, 5]"), "2 to 2000"),
    ("insert", (CURVE % "auto").replace("[10, 5]", "[true, 5]"), "2 to 2000"),
    ("insert", (CURVE % "auto").replace("[10, 5]", '["10", 5]'), "2 to 2000"),
    ("insert", (CURVE % "auto").replace('"how"', '"corners": [0], "how"'), "corners must be"),
    ("insert", (CURVE % "auto").replace('"how"', '"corners": [2], "how"'), "corners must be"),
    ("insert", (CURVE % "auto").replace('"how"', '"corners": [1, 1], "how"'), "corners must be"),
    ("insert", (CURVE % "auto").replace('"how"', '"corners": [true], "how"'), "corners must be"),
    ("insert", (CURVE % "auto").replace('"how"', '"corners": "1", "how"'), "corners must be"),
])
def test_requests_are_checked_before_anything_happens(phone, action, data, message):
    _, app, _ = phone
    app.activeEditObject = FakeSketch()
    reply = _request(app, action, data)
    assert reply["ok"] is False and message in reply["error"] and "Traceback" not in reply["error"]
    assert app.fired == []


def test_a_photo_name_is_cleaned_for_the_sketch(phone):
    palette, app, _ = phone
    _request(app, "insert", (CURVE % "ask").replace("IMG_0042.jpg", r"a\u0000b\nc.jpeg"))
    _deliver(app)
    assert app.activeProduct.created[0].name == "splinelink · a b c"
    assert palette.sketch_name("") == "splinelink"


def test_too_many_curves_waiting_is_refused(phone):
    palette, app, _ = phone
    app.activeEditObject = FakeSketch()
    for i in range(palette.MAX_PENDING):
        assert _request(app, "insert", (CURVE % "auto").replace("ab12", f"n{i}"))["queued"]
    assert "busy" in _request(app, "insert", CURVE % "auto")["error"]
    _deliver(app)
    assert len(app.activeEditObject.splines) == palette.MAX_PENDING


def test_the_palette_comes_back_after_a_workspace_switch_deletes_it(phone):
    palette, app, _ = phone
    ui = app.userInterface
    ui.workspaceActivated.fire()                         # kept (as in S6)
    assert len(ui.palettes.itemById(palette.PALETTE_ID).incomingFromHTML.handlers) == 1
    ui.palettes.items.clear()                            # deleted
    ui.workspaceActivated.fire()
    again = ui.palettes.itemById(palette.PALETTE_ID)
    assert again.isVisible and len(again.incomingFromHTML.handlers) == 1
    again.closed.fire()                                  # the person closed it: it comes back hidden
    ui.palettes.items.clear()
    ui.workspaceActivated.fire()
    assert not ui.palettes.itemById(palette.PALETTE_ID).isVisible


def test_no_palette_before_the_logo_button_is_pressed(addin):
    module, app, _ = addin
    module.run({})
    app.userInterface.workspaceActivated.fire()
    assert app.userInterface.palettes.items == {}


def test_the_page_and_the_add_in_agree_on_the_contract(phone):
    import re
    palette, _, _ = phone
    page = FUSION_PAGE.read_text(encoding="utf-8")
    from splinelink_addin import palettedata
    assert re.search(rf"FUSION_PROTOCOL = {palettedata.PROTOCOL};", page)
    for name in (*palettedata.ACTIONS, "inserted"):
        assert f'"{name}"' in page
    assert "?fusion" in palette.PAGE_URL


# --- the palette spike (fusion/SplineWirePaletteSpike/, docs/fusion-palette.md) -------------

SPIKE_PAGE = Path(__file__).parent.parent / "web" / "spikes" / "fusion-palette" / "main.ts"


@pytest.fixture
def spike(monkeypatch, tmp_path):
    app, panels = fake_fusion(monkeypatch, ["SolidScriptsAddinsPanel"])
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    module = _import("SplineWirePaletteSpike", "SplineWirePaletteSpike")
    module.run({})
    yield module, app, panels["SolidScriptsAddinsPanel"]
    if module._events:
        module.stop({})


def _ask(app, action, data):
    return _request(app, action, data, "SplineWirePaletteSpike")


def _deliver(app):
    """Fusion delivering the custom events fired during an HTML event, afterwards."""
    fired, app.fired = app.fired, []
    for eid, info in fired:
        app.custom[eid].fire(types.SimpleNamespace(additionalInfo=info))


def test_spike_opens_the_hosted_page_in_a_palette_and_stop_undoes_everything(spike):
    module, app, panel = spike
    ui = app.userInterface
    palette = ui.palettes.itemById(module.PALETTE_ID)
    assert ui.messages == []
    assert palette.htmlFileURL.startswith("https://") and palette.isVisible     # not a file: Origin null is refused
    assert len(palette.incomingFromHTML.handlers) == 1
    assert panel.controls.itemById(module.CMD_SHOW) is not None
    module.stop({})
    assert ui.palettes.items == {} and app.custom == {} and ui.commandDefinitions.items == {}
    assert panel.controls.itemById(module.CMD_SHOW) is None and ui.workspaceActivated.handlers == []


def test_spike_echo_answers_with_the_nonce_and_fusion_facts(spike):
    module, app, _ = spike
    app.activeEditObject = FakeSketch()
    app.activeEditObject.name = "Sketch3"
    reply = _ask(app, "spike-echo", '{"v": 1, "nonce": "abc"}')
    assert reply["ok"] and reply["nonce"] == "abc" and reply["fusion"] == "2705.1.30"
    assert reply["sketch"] == "Sketch3" and reply["palettes_made"] == 1 and reply["started"]


def test_spike_insert_runs_as_a_command_and_reports_back(spike):
    module, app, _ = spike
    sketch = app.activeEditObject = FakeSketch()
    sketch.name = "Sketch1"
    assert _ask(app, "spike-insert", '{"v": 1, "points_mm": [[0, 0], [20, 10], [40, 0]]}') == {"ok": True}
    assert sketch.splines == []                    # nothing inside the HTML event itself
    _deliver(app)
    assert app.userInterface.commandDefinitions.itemById(module.CMD_INSERT).runs.__len__() == 1      # one command: one undo step
    assert [(p.geometry.x, p.geometry.y, p.geometry.z) for p in sketch.splines[0]] == [(0, 0, 0), (2.0, 1.0, 0), (4.0, 0, 0)]   # mm -> cm
    palette = app.userInterface.palettes.itemById(module.PALETTE_ID)
    assert palette.sent == [("spike-inserted", '{"ok": true, "sketch": "Sketch1", "points": 3}')]


def test_spike_insert_without_a_sketch_makes_one_on_xy(spike):
    module, app, _ = spike
    _ask(app, "spike-insert", '{"v": 1, "points_mm": [[0, 0], [1, 1]]}')
    _deliver(app)
    [sketch] = app.activeProduct.created
    assert sketch.plane == "XY" and len(sketch.splines) == 1


@pytest.mark.parametrize("action, data, message", [
    ("spike-delete", '{"v": 1}', "Unknown request"),
    ("spike-echo", None, "not JSON"),
    ("spike-echo", "eval('x')", "not JSON"),
    ("spike-echo", '{"v": 2}', "another version"),
    ("spike-echo", "[1]", "another version"),
    ("spike-echo", '{"v": 1, "pad": "' + "x" * 70000 + '"}', "too much"),
    ("spike-insert", '{"v": 1, "points_mm": [[0, 0]]}', "2 to 2000"),
    ("spike-insert", '{"v": 1, "points_mm": [[0, 0], [NaN, 1]]}', "2 to 2000"),
    ("spike-insert", '{"v": 1, "points_mm": [[0, 0], [1e6, 1]]}', "2 to 2000"),
    ("spike-insert", '{"v": 1, "points_mm": [[0, 0], [true, 1]]}', "2 to 2000"),
    ("spike-insert", '{"v": 1, "points_mm": [[0, 0], [1, 1, 1]]}', "2 to 2000"),
    ("spike-insert", '{"v": 1, "points_mm": [[0, 0], ["1", 1]]}', "2 to 2000"),
    ("spike-insert", '{"v": 1, "points_mm": ' + str([[0, 0]] * 2001) + "}", "2 to 2000"),
])
def test_spike_refuses_bad_requests_with_a_message(spike, action, data, message):
    _, app, _ = spike
    reply = _ask(app, action, data)
    assert reply["ok"] is False and message in reply["error"] and "Traceback" not in reply["error"]
    assert app.fired == []


def test_spike_insert_with_no_design_reports_an_error_to_the_page(spike):
    module, app, _ = spike
    app.activeProduct = object()
    _ask(app, "spike-insert", '{"v": 1, "points_mm": [[0, 0], [1, 1]]}')
    _deliver(app)
    [(action, data)] = app.userInterface.palettes.itemById(module.PALETTE_ID).sent
    assert action == "spike-inserted" and "Open a design" in data and '"ok": false' in data


def test_spike_makes_the_palette_again_after_a_workspace_switch(spike):
    module, app, _ = spike
    ui = app.userInterface
    ui.workspaceActivated.fire(types.SimpleNamespace())         # the palette survived this one
    ui.palettes.items.clear()                                    # this one deleted it
    ui.workspaceActivated.fire(types.SimpleNamespace())
    palette = ui.palettes.itemById(module.PALETTE_ID)
    assert palette is not None and len(palette.incomingFromHTML.handlers) == 1
    reply = _ask(app, "spike-echo", '{"v": 1}')
    assert (reply["palettes_made"], reply["switches"], reply["palette_lost"]) == (2, 2, 1)


def test_spike_saves_the_summary_to_a_file(spike, tmp_path):
    _, app, _ = spike
    reply = _ask(app, "spike-report", '{"v": 1, "text": "chromium: 108"}')
    assert reply["ok"] and Path(reply["path"]).read_text(encoding="utf-8") == "chromium: 108"
    assert Path(reply["path"]).parent == tmp_path


def test_spike_page_and_add_in_agree_on_the_actions(spike):
    import re
    module, _, _ = spike
    page = SPIKE_PAGE.read_text(encoding="utf-8")
    source = Path(module.__file__).read_text(encoding="utf-8")
    actions = set(re.findall(r'"(spike-[a-z]+)"', source))
    assert actions == {"spike-echo", "spike-insert", "spike-report", "spike-inserted"}
    assert all(f'"{a}"' in page for a in actions)
    assert module.PAGE_URL.endswith("/spikes/fusion-palette/")


def test_the_palettes_paste_points_runs_paste_from_splinelink_as_a_command(addin, monkeypatch):
    module, app, _ = addin
    module.run({})
    app.userInterface.commandDefinitions.itemById(module.palette.SHOW_ID).execute()
    monkeypatch.setattr(module.clipboard, "text", lambda: TABLE)
    sketch = app.activeEditObject = FakeSketch(name="Sketch3")
    assert _request(app, "paste", '{"v": 1}') == {"ok": True, "queued": True}
    assert sketch.points == []                           # nothing inside the palette's HTML event
    _deliver(app)
    assert len(app.userInterface.commandDefinitions.itemById(module.CMD_ID).runs) == 1   # one undo step
    assert [(p.geometry.x, p.geometry.y) for p in sketch.points] == [(0, 0), (1.0, 0.5), (2.0, 0.3)]
    assert app.userInterface.messages == []


# --- the pre-release audit's findings (2026-12-11): H20, H21, H22 and medium items 16-17 ---------

@pytest.mark.parametrize("text, message", [
    ("x_mm\ty_mm\n1\tnan\n3\t4\n", "isn't one"),
    ("x_mm\ty_mm\n1\tinf\n3\t4\n", "isn't one"),
    ("x_mm\ty_mm\n1\t-Infinity\n3\t4\n", "isn't one"),
    ("x_mm\ty_mm\n1\t200000\n3\t4\n", "more than 100000 mm"),
    ("x_in\ty_in\n1\t5000\n3\t4\n", "more than 100000 mm"),      # within the limit only before scaling
    ("x_mm\ty_mm\n" + "".join(f"{i}\t0\n" for i in range(2001)), "more than 2000 points"),
    ("x_mm\ty_mm\n1\t2\n1\t2\n1\t2\n", "no points"),            # all at one place
])
def test_a_pasted_table_is_checked_as_the_palettes_curves_are(text, message):
    from splinelink_addin import curvedata
    with pytest.raises(ValueError, match=message):
        curvedata.parse_table(text)


def test_a_pasted_table_drops_repeated_points_keeping_their_corners():
    sys.path.insert(0, str(ADDIN_DIR / "splinelink"))
    try:
        import curvedata
    finally:
        sys.path.pop(0)
    text = ("x_mm\ty_mm\tcorner\n0\t0\t0\n10\t0\t0\n10\t0\t1\n20\t5\t0\n20\t5\t0\n30\t0\t1\n30\t0\t0\n40\t0\t0\n")
    points, corners = curvedata.parse_table(text)
    assert points == [(0, 0), (10, 0), (20, 5), (30, 0), (40, 0)] and corners == [1, 3]
    assert len(curvedata.parse_table("2000 points\n" + "".join(f"{i}\t0\n" for i in range(2000)))[0]) == 2000


def test_a_pasted_table_reads_a_bom_and_a_spaced_corner_header():
    sys.path.insert(0, str(ADDIN_DIR / "splinelink"))
    try:
        import curvedata
    finally:
        sys.path.pop(0)
    assert curvedata.parse_table("\ufeffx_mm\ty_mm\n1\t2\n3\t4\n")[0] == [(1, 2), (3, 4)]
    assert curvedata.parse_table("\ufeff1\t2\n3\t4\n")[0] == [(1, 2), (3, 4)]     # the first point kept
    spaced = "X (mm)\tY (mm)\tcorner\n0\t0\t0\n10\t0\t1\n20\t5\t0\n"
    assert curvedata.parse_table(spaced) == ([(0, 0), (10, 0), (20, 5)], [1])


def test_dedupe_maps_corners_to_the_points_kept():
    c = _import(ADDIN, "palettedata", ADDIN_PACKAGE)
    assert c.dedupe([(0, 0), (1, 1), (1, 1), (2, 2), (3, 3)], [2, 3]) == ([(0, 0), (1, 1), (2, 2), (3, 3)], [1, 2])
    assert c.dedupe([(0, 0), (0, 0), (1, 1)], [1]) == ([(0, 0), (1, 1)], [])       # a corner at an end goes


def test_an_inserted_curve_with_repeated_points_goes_in_without_them(phone):
    _, app, _ = phone
    sketch = app.activeEditObject = FakeSketch()
    curve = (CURVE % "auto").replace("[[0, 0], [10, 5], [20, 3]]", "[[0, 0], [10, 5], [10, 5], [20, 3]]") \
        .replace('"how"', '"corners": [2], "how"')
    assert _request(app, "insert", curve)["queued"]
    _deliver(app)
    assert [(p.geometry.x, p.geometry.y) for p in sketch.points] == [(0, 0), (1.0, 0.5), (2.0, 0.3)]
    assert len(sketch.lines) == 2 and sketch.lines[0][1] is sketch.lines[1][0]    # corner kept on (10, 5)


@pytest.mark.parametrize("data", ['{"v": true}', '{"v": 1.0}', '{"v": "1"}'])
def test_the_protocol_version_must_be_the_number_1(phone, data):
    _, app, _ = phone
    reply = _request(app, "status", data)
    assert reply["ok"] is False and "don't match" in reply["error"]


def test_sketch_names_keep_only_the_photos_own_name(phone):
    palette, _, _ = phone
    assert palette.sketch_name("../../etc/passwd") == "splinelink · passwd"
    assert palette.sketch_name(r"C:\Users\me\IMG_7.HEIC") == "splinelink · IMG_7"
    assert palette.sketch_name("..") == "splinelink"


def test_an_unexpected_failure_reaches_the_page_without_its_traceback(phone, monkeypatch):
    palette, app, _ = phone
    logged = []
    app.log = logged.append
    monkeypatch.setattr(palette.sketch, "active_sketch", lambda app: (_ for _ in ()).throw(KeyError("C:/Users/me")))
    reply = _request(app, "status", '{"v": 1}')
    assert reply["ok"] is False and "KeyError" in reply["error"] and "Users" not in reply["error"]
    assert "Traceback" not in reply["error"] and "Traceback" in logged[0]


def test_a_failure_mid_curve_is_undone_and_the_page_gets_no_traceback(phone, monkeypatch):
    palette, app, _ = phone
    app.log = lambda text: None
    app.activeEditObject = FakeSketch()
    _request(app, "insert", CURVE % "auto")
    monkeypatch.setattr(palette.sketch, "add_curve", lambda *a: (_ for _ in ()).throw(RuntimeError("at C:/x")))
    _deliver(app)
    [run] = app.userInterface.commandDefinitions.itemById(palette.INTO_ID).runs
    assert run.args.executeFailed and "Traceback" in run.args.executeFailedMessage    # Fusion's own message
    error = _pushed(app)[0][1]["error"]
    assert "RuntimeError" in error and "C:/x" not in error


def test_a_palette_that_cannot_be_told_does_not_undo_the_insert(phone):
    """H21: telling the page used to be inside the try that undoes the command."""
    palette, app, _ = phone
    sketch = app.activeEditObject = FakeSketch()
    _request(app, "insert", CURVE % "auto")
    shown = app.userInterface.palettes.itemById(palette.PALETTE_ID)
    shown.sendInfoToHTML = lambda *a: (_ for _ in ()).throw(RuntimeError("the palette is reloading"))
    app.log = lambda text: None
    _deliver(app)
    [run] = app.userInterface.commandDefinitions.itemById(palette.INTO_ID).runs
    assert not run.args.executeFailed and len(sketch.splines) == 1


def test_another_command_starting_keeps_an_open_dialogs_handlers(phone):
    """H21: the logo pressed while the Sketch plane dialog is open used to drop the dialog's handlers,
    so the page waited on "Inserting..." for ever."""
    palette, app, _ = phone
    defs = app.userInterface.commandDefinitions
    _request(app, "insert", CURVE % "ask")
    fired, app.fired = app.fired, []
    [(eid, info)] = fired
    palette._state["current"] = palette._state["pending"].pop(info)
    dialog = types.SimpleNamespace(execute=Event(), destroy=Event())
    dialog.commandInputs = types.SimpleNamespace(addSelectionInput=lambda *a: SelectionInput([]))
    defs.itemById(palette.NEW_ID).commandCreated.fire(types.SimpleNamespace(command=dialog))   # the dialog opens
    defs.itemById(palette.SHOW_ID).execute()                                              # the logo, meanwhile
    kept = [h for keep in palette._command_handlers.values() for _, h in keep]
    assert all(h in kept for h in dialog.destroy.handlers)
    dialog.destroy.fire()                                                                  # cancelled
    assert _pushed(app)[-1][1]["cancelled"] is True
    assert palette._command_handlers == {}                                                 # all let go


def test_the_palette_keeps_to_its_own_site(phone):
    palette, app, _ = phone
    assert palette.on_page("https://splinelink.com/?fusion") and palette.on_page("https://splinelink.com/print/")
    for url in ("https://splinelink.com.evil.example/", "http://splinelink.com/", "https://evil.example/",
                "https://splinelink.com:8443/", "https://me@splinelink.com/", "javascript:alert(1)", ""):
        assert not palette.on_page(url), url
    args = types.SimpleNamespace(navigationURL="https://github.com/micahflock/spline-wire", launchExternally=False)
    palette._navigating(args)
    assert args.launchExternally
    args = types.SimpleNamespace(navigationURL="https://splinelink.com/?fusion", launchExternally=False)
    palette._navigating(args)
    assert not args.launchExternally


def test_each_paste_lets_its_handlers_go_and_a_failure_mid_curve_is_undone(addin, monkeypatch):
    module, app, _ = addin
    module.run({})
    monkeypatch.setattr(module.clipboard, "text", lambda: TABLE)
    app.activeEditObject = FakeSketch()
    paste = app.userInterface.commandDefinitions.itemById(module.CMD_ID)
    for _ in range(3):
        paste.execute()
    assert module._runs == {}                                          # H22: no handler kept per Paste
    monkeypatch.setattr(module.sketch, "add_curve", lambda *a: (_ for _ in ()).throw(RuntimeError("half way")))
    paste.execute()
    assert paste.runs[-1].args.executeFailed and "half way" in app.userInterface.messages[-1]


def test_stop_carries_on_past_a_step_that_fails(addin, monkeypatch):
    module, app, panels = addin
    module.run({})
    monkeypatch.setattr(module.toolbar, "remove", lambda *a: (_ for _ in ()).throw(RuntimeError("gone")))
    module.stop({})
    assert app.userInterface.commandDefinitions.items == {} and app.custom == {}


def test_the_mac_clipboard_is_read_as_utf8_by_pbpastes_full_path(monkeypatch):
    """Item 16: an app started with LANG=C made pbpaste's non-ASCII text fail to decode, and PATH may
    not hold /usr/bin."""
    clipboard = _import(ADDIN, "clipboard", ADDIN_PACKAGE)
    calls = []

    def run(args, **kw):
        calls.append((args, kw))
        return types.SimpleNamespace(stdout="x_mm\ty_mm\n1\t2\nµ\n".encode() + b"\xff")
    monkeypatch.setattr(clipboard.sys, "platform", "darwin")
    monkeypatch.setattr(clipboard.subprocess, "run", run)
    text = clipboard.text()
    assert text.startswith("x_mm") and "µ" in text and text.endswith("�")
    [(args, kw)] = calls
    assert args[0] == "/usr/bin/pbpaste" and kw["timeout"] and kw["env"]["LC_ALL"].endswith("UTF-8")

    def broken(args, **kw):
        raise clipboard.subprocess.TimeoutExpired(args, 5)
    monkeypatch.setattr(clipboard.subprocess, "run", broken)
    assert clipboard.text() == ""
