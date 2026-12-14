"""The splinelink palette (the logo button): curves measured on a paired phone go straight into a sketch (docs/fusion-palette.md).

A palette loads the website's desktop page in its ?fusion mode from PAGE_URL. It must be the
https page: a local file sends Origin null, which the relay refuses. The page pairs with the phone,
receives and keeps the curves, and asks this module to insert them; this module only answers and
inserts. The contract, version palettedata.PROTOCOL, is written out in web/src/desktop/fusion.ts:

  page -> add-in   adsk.fusionSendData(action, json) -> returnData (json)
    "status" {v}                                -> {ok, v, addin, sketch: name | null}
    "insert" {v, id, photo, points_mm, corners?, how} -> {ok, queued: true}; for how "auto" with no
                                                   sketch being edited, {ok, queued: false, sketch: null}
    "paste" {v}                                 -> {ok, queued: true}: the palette's Paste points runs
                                                   Paste from splinelink (splinelink.py) on the clipboard
                                                   (since 0.5.0; it reports its errors itself)
    anything refused                            -> {ok: false, error: <a message for a person>}
  add-in -> page   palette.sendInfoToHTML("inserted", json)
    {v, id, ok: true, sketch, points} | {v, id, ok: false, error, cancelled}

Inserts run as commands (a custom event, then a command's execute()), never inside the palette's
HTML event: each is one undo step (checked in Fusion, S6), and no API call waits on the palette.
With a sketch being edited the curve goes into it with no dialog; otherwise, when the person
pressed Insert, a dialog asks for a plane or planar face (XY if none) for a new sketch.

The page is the only thing the palette shows: a link to any other address opens in the browser
(navigatingURL). A failure's traceback goes to Fusion's Text Commands window, never to the page.
"""
import itertools
import json
import os
import re
import traceback
from urllib.parse import urlsplit

import adsk.core
import adsk.fusion

from . import palettedata, sketch, toolbar

VERSION = "0.6.0"          # the manifest's; the page shows it
PAGE_URL = "https://splinelink.com/?fusion"
PAGE_ORIGIN = ("https", "splinelink.com")     # where the palette may go; anything else opens in the browser
PALETTE_ID, PALETTE_NAME = "SplineLinkPhone", "splinelink"
SHOW_ID, SHOW_NAME = "SplineLinkAddFromPhone", "splinelink"     # the id from when it was Add from phone
SHOW_TOOLTIP = ("Shows or hides the splinelink palette. Pair your phone in it once; then each curve "
                "you measure goes into the sketch you are editing.")
INTO_ID, NEW_ID = "SplineLinkInsertIntoSketch", "SplineLinkInsertNewSketch"
EVENT_ID = "SplineLinkInsertCurve"
PASTE_EVENT = "paste:clipboard"        # the custom event's info for a paste: never a curve id (palettedata._ID)
MAX_PENDING = 20

_handlers = []             # (event, handler) for the add-in's life: Fusion holds handlers weakly
_command_handlers = {}     # the same for each command that has started and not yet ended, by a key of its own
_command_keys = itertools.count()
MAX_COMMANDS = 20          # commands whose destroy never came are let go after this many more
_state = {"pending": {}, "current": None, "made": False, "visible": False, "paste": None}


def _on(event, base, fn, keep=_handlers):
    handler = type("Handler", (base,), {"notify": lambda self, args: fn(args)})()
    event.add(handler)
    keep.append((event, handler))


def _app():
    return adsk.core.Application.get()


# --- starting and stopping ----------------------------------------------------------------

def start(app, paste_id=None):
    """Make the logo button's command (it opens the palette; toolbar.py puts it on the toolbars)
    and the insert commands. `paste_id`: the command the palette's Paste points runs. Returns the
    button's command definition."""
    _state["paste"] = paste_id
    ui = app.userInterface
    defs = ui.commandDefinitions
    show = defs.itemById(SHOW_ID) or defs.addButtonDefinition(SHOW_ID, SHOW_NAME, SHOW_TOOLTIP,
                                                                    toolbar.icons("splinelink"))
    _on(show.commandCreated, adsk.core.CommandCreatedEventHandler, _show_created)
    for cid, name, created in ((INTO_ID, "Insert splinelink curve", _into_created),
                               (NEW_ID, "Insert splinelink curve in a new sketch", _new_created)):
        cmd = defs.itemById(cid) or defs.addButtonDefinition(cid, name, "")
        _on(cmd.commandCreated, adsk.core.CommandCreatedEventHandler, created)
    try:
        app.unregisterCustomEvent(EVENT_ID)         # left over from a run that did not stop cleanly
    except Exception:
        pass
    _on(app.registerCustomEvent(EVENT_ID), adsk.core.CustomEventHandler, _on_event)
    _on(ui.workspaceActivated, adsk.core.WorkspaceEventHandler, lambda a: _restore(_app()))
    return show


def stop(app):
    """Remove the palette, its events and commands (take the button off the toolbars first: toolbar.remove).
    Each step on its own: one that fails doesn't keep the others from running."""
    ui = app.userInterface
    for event, handler in _handlers + [h for keep in _command_handlers.values() for h in keep]:
        try:
            event.remove(handler)
        except Exception:
            pass                                    # a finished command's event
    _handlers.clear()
    _command_handlers.clear()
    try:
        app.unregisterCustomEvent(EVENT_ID)
    except Exception:
        pass
    try:
        palette = ui.palettes.itemById(PALETTE_ID)
        if palette:
            palette.deleteMe()
    except Exception:
        pass
    for cid in (SHOW_ID, INTO_ID, NEW_ID):
        try:
            cmd = ui.commandDefinitions.itemById(cid)
            if cmd:
                cmd.deleteMe()
        except Exception:
            pass
    _state.update(pending={}, current=None, made=False, visible=False, paste=None)


# --- the palette ------------------------------------------------------------------------

def toggle(app):
    """The logo button: show the palette (made on first use), or hide it if it is showing.
    Hidden, the page keeps running, so curves still arrive and go into the open sketch."""
    palette = app.userInterface.palettes.itemById(PALETTE_ID)
    if palette and palette.isVisible:
        palette.isVisible = False
        _state["visible"] = False
        return palette
    palette = palette or _make_palette(app)
    palette.isVisible = True
    _state["visible"] = True
    return palette


def _make_palette(app):
    palette = app.userInterface.palettes.add(PALETTE_ID, PALETTE_NAME, PAGE_URL, True, True, True, 380, 720)
    try:
        palette.dockingState = adsk.core.PaletteDockingStates.PaletteDockStateRight
    except Exception:
        pass                                        # floating is fine too
    _on(palette.incomingFromHTML, adsk.core.HTMLEventHandler, _incoming)
    navigating = getattr(palette, "navigatingURL", None)
    if navigating is not None and hasattr(adsk.core, "NavigationEventHandler"):
        _on(navigating, adsk.core.NavigationEventHandler, _navigating)
    _on(palette.closed, adsk.core.UserInterfaceGeneralEventHandler, lambda a: _state.update(visible=False))
    _state["made"] = True
    return palette


def _restore(app):
    """Palettes may be deleted by a workspace switch (it kept it in S6, on Windows): make it again."""
    try:
        if _state["made"] and not app.userInterface.palettes.itemById(PALETTE_ID):
            palette = _make_palette(app)
            palette.isVisible = _state["visible"]
    except Exception:
        _log(app, "The splinelink palette could not be made again:\n" + traceback.format_exc())


def on_page(url):
    """Whether `url` is on the page's own site, where the palette may go."""
    try:
        parts = urlsplit(url or "")
    except ValueError:
        return False
    return (parts.scheme, parts.hostname) == PAGE_ORIGIN and parts.port is None and not parts.username


def _navigating(args):
    """The palette is about to load `navigationURL`: only the page's own site stays in it. A web
    address elsewhere opens in the browser instead; Fusion gives no way to refuse any other."""
    try:
        url = args.navigationURL
        if not on_page(url) and urlsplit(url or "").scheme in ("http", "https"):
            args.launchExternally = True
    except Exception:
        pass


def _log(app, text):
    """A message in Fusion's Text Commands window (where tracebacks go: never to the page)."""
    try:
        app.log(text)
    except Exception:
        pass


def failed(err):
    """What the page is told about an exception that is not a ValueError: its kind, not its
    traceback (which names folders on this computer)."""
    return (f"The splinelink add-in failed ({type(err).__name__}). Fusion's Text Commands window "
            "(File > View > Show Text Commands) has the details.")


def _incoming(args):
    html = adsk.core.HTMLEventArgs.cast(args)
    try:
        reply = answer(_app(), html.action, html.data)
    except ValueError as err:
        reply = {"ok": False, "error": str(err)}
    except Exception as err:
        _log(_app(), "The splinelink add-in failed:\n" + traceback.format_exc())
        reply = {"ok": False, "error": failed(err)}
    html.returnData = json.dumps(reply)


def answer(app, action, data):
    """The reply to one request from the page. Raises ValueError with a message for a person."""
    msg = palettedata.parse_request(action, data)
    if action == "status":
        current = sketch.active_sketch(app)
        return {"ok": True, "v": palettedata.PROTOCOL, "addin": VERSION, "sketch": current.name if current else None}
    if action == "paste":
        if not _state["paste"]:
            raise ValueError("This add-in can't paste from here: use Insert → Paste from splinelink.")
        app.fireCustomEvent(EVENT_ID, PASTE_EVENT)  # run as a command, after this event
        return {"ok": True, "queued": True}
    req = palettedata.parse_insert(msg)
    if req["how"] == "auto" and not sketch.active_sketch(app):
        return {"ok": True, "queued": False, "sketch": None}
    pending = _state["pending"]
    if len(pending) >= MAX_PENDING and req["id"] not in pending:
        raise ValueError("Fusion is still busy with earlier curves: try again in a moment.")
    pending[req["id"]] = req
    app.fireCustomEvent(EVENT_ID, req["id"])        # inserted by a command, after this event
    return {"ok": True, "queued": True}


# --- inserting --------------------------------------------------------------------------

def _on_event(args):
    app = _app()
    req = None
    try:
        if args.additionalInfo == PASTE_EVENT:
            paste = app.userInterface.commandDefinitions.itemById(_state["paste"] or "")
            if paste:
                paste.execute()
            return
        req = _state["pending"].pop(args.additionalInfo, None)
        if req is None:
            return
        if sketch.active_sketch(app):
            cid = INTO_ID
        elif req["how"] == "ask":
            cid = NEW_ID
        else:
            _report(app, req, error="No sketch is being edited any more: open one, or press Insert.")
            return
        command = app.userInterface.commandDefinitions.itemById(cid)
        if command is None:
            raise RuntimeError(f"the command {cid} is gone")
        _state["current"] = req
        command.execute()
    except Exception as err:
        _state["current"] = None
        _log(app, "The splinelink add-in failed:\n" + traceback.format_exc())
        _report(app, req, error=failed(err))


def _command(command):
    """The handler list for a command just created. It is kept until the command's destroy event,
    whatever other commands start meanwhile (one that clears the lot would let Fusion drop the
    handlers of a dialog still open): call _until_destroyed last, once its handlers are added."""
    while len(_command_handlers) >= MAX_COMMANDS:
        _command_handlers.pop(next(iter(_command_handlers)))
    key = next(_command_keys)
    _command_handlers[key] = keep = []
    return key, keep


def _until_destroyed(command, key):
    """Let a command's handlers go when it ends. Added after its other handlers, so it runs after them."""
    _on(command.destroy, adsk.core.CommandEventHandler,
        lambda a: _command_handlers.pop(key, None), _command_handlers[key])


def _show_created(args):
    """The logo button: show or hide the palette."""
    cmd = args.command
    key, keep = _command(cmd)
    _on(cmd.execute, adsk.core.CommandEventHandler, lambda _: toggle(_app()), keep)
    _until_destroyed(cmd, key)


def _into_created(args):
    """Into the sketch being edited: no inputs, so Fusion runs it at once."""
    req, _state["current"] = _state["current"], None
    cmd = args.command
    key, keep = _command(cmd)
    _on(cmd.execute, adsk.core.CommandEventHandler,
        lambda a: _insert(a, req, lambda: sketch.active_sketch(_app()) or sketch.new_sketch(_app())), keep)
    _until_destroyed(cmd, key)


def _new_created(args):
    """A new sketch: a dialog asks for a plane or planar face, XY if none is picked."""
    req, _state["current"] = _state["current"], None
    cmd = args.command
    pick = cmd.commandInputs.addSelectionInput("plane", "Sketch plane",
                                              "Select a plane or planar face, or click OK for the XY plane")
    pick.addSelectionFilter("ConstructionPlanes")
    pick.addSelectionFilter("PlanarFaces")
    pick.setSelectionLimits(0, 1)
    ran = []

    def execute(a):
        ran.append(True)
        plane = pick.selection(0).entity if pick.selectionCount else None
        _insert(a, req, lambda: sketch.new_sketch(_app(), plane, sketch_name(req["photo"] if req else "")))

    key, keep = _command(cmd)
    _on(cmd.execute, adsk.core.CommandEventHandler, execute, keep)
    _on(cmd.destroy, adsk.core.CommandEventHandler,
        lambda a: ran or _report(_app(), req, error="Not inserted: the dialog was cancelled.", cancelled=True), keep)
    _until_destroyed(cmd, key)


def sketch_name(photo):
    """'splinelink · IMG_0042' for a new sketch: the photo's name without its folders or extension."""
    base = re.split(r"[\\/]", photo or "")[-1]
    stem = os.path.splitext(base)[0].strip(" .")[:60]
    return f"{sketch.SKETCH_NAME} · {stem}" if stem else sketch.SKETCH_NAME


def _insert(args, req, target):
    """A command's execute: the curve into the sketch `target()` gives. If it fails, Fusion undoes
    what the command did (executeFailed); the page is told how it ended once it has ended."""
    if req is None:
        return
    app = _app()
    try:
        sketch.design_of(app)
        made = target()
        sketch.add_curve(made, req["points"], req.get("corners", []), sketch.view_axes(app, made))
        into = made.name
    except Exception as err:
        if isinstance(err, ValueError):
            message = page_message = str(err)
        else:
            message = "The splinelink add-in failed:\n" + traceback.format_exc()
            page_message = failed(err)
            _log(app, message)
        args.executeFailed = True                  # Fusion undoes what the command did
        args.executeFailedMessage = message
        _report(app, req, error=page_message)
        return
    _report(app, req, into=into)


def _report(app, req, into=None, error=None, cancelled=False):
    """Tell the page how an insert ended. The palette may be closing or reloading: a failure to
    tell it changes nothing in the design."""
    if req is None:
        return
    reply = {"v": palettedata.PROTOCOL, "id": req["id"]}
    reply.update({"ok": True, "sketch": into, "points": len(req["points"])} if error is None
                 else {"ok": False, "error": error, "cancelled": cancelled})
    try:
        palette = app.userInterface.palettes.itemById(PALETTE_ID)
        if palette:
            palette.sendInfoToHTML("inserted", json.dumps(reply))
    except Exception:
        _log(app, "The splinelink palette could not be told how an insert ended:\n" + traceback.format_exc())
