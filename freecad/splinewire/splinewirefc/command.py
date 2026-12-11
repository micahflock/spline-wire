"""The Paste from splinewire command, and where it shows: the Edit menu after Paste, and the Sketcher toolbar."""
import os

import FreeCAD as App
import FreeCADGui as Gui

CMD_ID = "Splinewire_Paste"
ICON = os.path.join(os.path.dirname(__file__), "icons", "paste-from-splinewire.svg")


def clipboard_text():
    from PySide import QtGui

    return QtGui.QGuiApplication.clipboard().text() or ""


def target():
    """The sketch being edited, or the active Body to make one in: (sketch, body), either None."""
    gui_doc = Gui.ActiveDocument
    editing = gui_doc.getInEdit() if gui_doc else None
    obj = getattr(editing, "Object", None)
    if obj is not None and obj.isDerivedFrom("Sketcher::SketchObject"):
        return obj, None
    view = gui_doc.ActiveView if gui_doc else None
    body = view.getActiveObject("pdbody") if view is not None and hasattr(view, "getActiveObject") else None
    return None, body


class PasteCommand:
    def GetResources(self):
        return {
            "Pixmap": ICON,
            "MenuText": "Paste from splinewire",
            "ToolTip": ("Adds the points from the splinewire page's Copy points to the sketch you are editing, "
                        "as a spline. With no sketch open, makes a new sketch on the XY plane."),
        }

    def IsActive(self):
        return App.ActiveDocument is not None

    def Activated(self):
        from PySide import QtWidgets

        from splinewirefc import sketch

        try:
            editing, body = target()
            sketch.paste(App.ActiveDocument, clipboard_text(), editing, body)
        except ValueError as err:
            QtWidgets.QMessageBox.warning(Gui.getMainWindow(), "Paste from splinewire", str(err))


class Manipulator:
    """Puts the command in the Edit menu after Paste, in every workbench, and at the end of the Sketcher
    workbench's Sketcher toolbar. (A menu item is found only at a menu's top level: the Sketch menu's
    geometry tools are in a submenu, where the command did not appear, FreeCAD 26.3.)"""
    def modifyMenuBar(self):
        return [{"insert": CMD_ID, "menuItem": "Std_Paste", "after": ""}]

    def modifyToolBars(self):
        return [{"append": CMD_ID, "toolBar": "Sketcher"}]


def install():
    Gui.addCommand(CMD_ID, PasteCommand())
    Gui.addWorkbenchManipulator(Manipulator())
