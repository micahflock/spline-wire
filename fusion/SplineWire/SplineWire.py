"""Spline Wire add-in for Autodesk Fusion: measured curves into a sketch.

Adds two commands (where they go: toolbar.py):

- The Spline Wire logo, on the Solid and Sketch toolbars (palette.py), shows a palette with the
  Spline Wire page: pair a phone once, and each curve measured on it goes into the sketch being edited.
- Paste from Spline Wire, in the Insert menu, reads the table the desktop page's Copy points puts
  on the clipboard (or any pasted x/y table in mm).

Both add, as sketch.py does it, a fitted spline through the curve's points to the sketch being
edited (or a new sketch on the XY plane): its fit points are the only sketch points, so they can be
dragged to edit it, and a piece of two points between sharp corners is a line. Each insert or paste
is one undo step. Fusion's API works in centimeters, so the millimeter values are divided by 10.
"""
import traceback

import adsk.core
import adsk.fusion

from . import curvedata, palette, sketch, toolbar

CMD_ID = "SplineWirePastePoints"
CMD_NAME = "Paste from Spline Wire"
CMD_TOOLTIP = ("Adds the points from the Spline Wire page's Copy points to the sketch you are editing, "
               "as a spline. With no sketch open, makes a new sketch on the XY plane.")

_handlers = []   # Fusion only holds weak references to event handlers


def run(context):
    ui = adsk.core.Application.get().userInterface
    try:
        cmd_def = ui.commandDefinitions.itemById(CMD_ID) or ui.commandDefinitions.addButtonDefinition(
            CMD_ID, CMD_NAME, CMD_TOOLTIP, toolbar.icons("PasteFromSplineWire"))
        handler = _CommandCreated()
        cmd_def.commandCreated.add(handler)
        _handlers.append(handler)
        show = palette.start(adsk.core.Application.get(), CMD_ID)
        toolbar.add(ui, show, cmd_def)
    except Exception:
        ui.messageBox("The Spline Wire add-in failed to start:\n" + traceback.format_exc(), "Spline Wire")


def stop(context):
    app = adsk.core.Application.get()
    ui = app.userInterface
    toolbar.remove(ui, palette.SHOW_ID, CMD_ID)
    palette.stop(app)
    cmd_def = ui.commandDefinitions.itemById(CMD_ID)
    if cmd_def:
        cmd_def.deleteMe()
    _handlers.clear()


class _CommandCreated(adsk.core.CommandCreatedEventHandler):
    def notify(self, args):
        handler = _Execute()
        args.command.execute.add(handler)
        _handlers.append(handler)


class _Execute(adsk.core.CommandEventHandler):
    def notify(self, args):
        app = adsk.core.Application.get()
        try:
            paste_points(app, curvedata.read_clipboard())
        except ValueError as err:
            app.userInterface.messageBox(str(err), CMD_NAME)
        except Exception:
            app.userInterface.messageBox("Paste from Spline Wire failed:\n" + traceback.format_exc(), CMD_NAME)


def paste_points(app, clipboard_text):
    """Add the clipboard's points (mm) and a spline through them to a sketch."""
    points_mm, corners = curvedata.parse_table(clipboard_text)
    sketch.design_of(app)
    target = sketch.active_sketch(app) or sketch.new_sketch(app)
    return sketch.add_curve(target, points_mm, corners)
