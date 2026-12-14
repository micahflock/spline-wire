"""splinelink add-in for Autodesk Fusion: measured curves into a sketch.

Adds two commands (where they go: toolbar.py):

- The splinelink logo, on the Solid and Sketch toolbars (palette.py), shows a palette with the
  splinelink page: pair a phone once, and each curve measured on it goes into the sketch being edited.
- Paste from splinelink, in the Insert menu, reads the table the desktop page's Copy points puts
  on the clipboard (or any pasted x/y table in mm).

Both add, as sketch.py does it, a fitted spline through the curve's points to the sketch being
edited (or a new sketch on the XY plane): its fit points are the only sketch points, so they can be
dragged to edit it, and a piece of two points between sharp corners is a line. Each insert or paste
is one undo step. Fusion's API works in centimeters, so the millimeter values are divided by 10.
"""
import traceback

import adsk.core
import adsk.fusion

from . import clipboard, curvedata, palette, sketch, toolbar

CMD_ID = "SplineLinkPastePoints"
CMD_NAME = "Paste from splinelink"
CMD_TOOLTIP = ("Adds the points from the splinelink page's Copy points to the sketch you are editing, "
               "as a spline. With no sketch open, makes a new sketch on the XY plane.")

_handlers = []   # Fusion only holds weak references to event handlers: the command definition's
_runs = {}       # each Paste's own handlers, kept from its start until its destroy event, by a key


def run(context):
    ui = adsk.core.Application.get().userInterface
    try:
        cmd_def = ui.commandDefinitions.itemById(CMD_ID) or ui.commandDefinitions.addButtonDefinition(
            CMD_ID, CMD_NAME, CMD_TOOLTIP, toolbar.icons("paste-from-splinelink"))
        handler = _CommandCreated()
        cmd_def.commandCreated.add(handler)
        _handlers.append((cmd_def.commandCreated, handler))
        show = palette.start(adsk.core.Application.get(), CMD_ID)
        toolbar.add(ui, show, cmd_def)
    except Exception:
        ui.messageBox("The splinelink add-in failed to start:\n" + traceback.format_exc(), "splinelink")


def stop(context):
    """Each step on its own: one that fails (Fusion closing, a toolbar already gone) doesn't keep
    the others from running, or the next start would find this run's commands still there."""
    app = adsk.core.Application.get()
    ui = app.userInterface
    for step in (lambda: toolbar.remove(ui, palette.SHOW_ID, CMD_ID), lambda: palette.stop(app)):
        try:
            step()
        except Exception:
            pass
    for event, handler in _handlers + [h for keep in _runs.values() for h in keep]:
        try:
            event.remove(handler)
        except Exception:
            pass
    _handlers.clear()
    _runs.clear()
    try:
        cmd_def = ui.commandDefinitions.itemById(CMD_ID)
        if cmd_def:
            cmd_def.deleteMe()
    except Exception:
        pass


class _CommandCreated(adsk.core.CommandCreatedEventHandler):
    def notify(self, args):
        command = args.command
        key = object()
        keep = _runs[key] = []
        for event, handler in ((command.execute, _Execute()), (command.destroy, _Done(key))):
            event.add(handler)
            keep.append((event, handler))


class _Done(adsk.core.CommandEventHandler):
    """A Paste has ended: its handlers can go."""
    def __init__(self, key):
        super().__init__()
        self.key = key

    def notify(self, args):
        _runs.pop(self.key, None)


class _Execute(adsk.core.CommandEventHandler):
    def notify(self, args):
        app = adsk.core.Application.get()
        try:
            paste_points(app, clipboard.text())
        except ValueError as err:
            # Raised before anything is added (the table, no design): nothing to undo.
            app.userInterface.messageBox(str(err), CMD_NAME)
        except Exception:
            # Part of the curve may be in the sketch: Fusion undoes the command.
            message = "Paste from splinelink failed:\n" + traceback.format_exc()
            args.executeFailed = True
            args.executeFailedMessage = message
            app.userInterface.messageBox(message, CMD_NAME)


def paste_points(app, clipboard_text):
    """Add the clipboard's points (mm) and a spline through them to a sketch."""
    points_mm, corners = curvedata.parse_table(clipboard_text)
    sketch.design_of(app)
    target = sketch.active_sketch(app) or sketch.new_sketch(app)
    return sketch.add_curve(target, points_mm, corners, sketch.view_axes(app, target))
