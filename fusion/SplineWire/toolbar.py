"""Where Spline Wire's buttons go in Fusion's toolbar.

- A Spline Wire panel on the Design workspace's Solid tab, and another on its Sketch tab (the one
  shown while a sketch is being edited), each with the Spline Wire logo on the toolbar: it shows or
  hides the palette (palette.py). The panel's dropdown also holds Paste from Spline Wire.
- Paste from Spline Wire in the Insert menu (the Solid tab's Insert panel), not on the toolbar.

If the Solid and Sketch tabs cannot be found (another Fusion than the one this was written
for), the logo goes on the sketch and solid Create panels instead, so it is somewhere.
"""
import os

RESOURCES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources")
WORKSPACE = "FusionSolidEnvironment"
PANEL_NAME = "Spline Wire"
TABS = {"SolidTab": "SplineWireSolidPanel", "SketchTab": "SplineWireSketchPanel"}
INSERT_PANELS = ["InsertPanel"]
FALLBACK_PANELS = ["SolidCreatePanel", "SketchCreatePanel"]


def icons(name):
    """A command's resource folder: 16x16.png, 32x32.png, 64x64.png, @2x and -dark (web/scripts/fusion_icons.ts)."""
    return os.path.join(RESOURCES, name)


def _tabs(ui):
    workspace = ui.workspaces.itemById(WORKSPACE)
    if not workspace:
        return []
    found = []
    for tab_id, panel_id in TABS.items():
        tab = workspace.toolbarTabs.itemById(tab_id)
        if tab:
            found.append((tab, panel_id))
    return found


def _add(panel, cmd_def, promoted):
    control = panel.controls.itemById(cmd_def.id) or panel.controls.addCommand(cmd_def)
    control.isPromoted = promoted
    control.isPromotedByDefault = promoted
    return control


def add(ui, show, paste):
    """Put `show` (the logo, opening the palette) and `paste` (Paste from Spline Wire) where they go."""
    tabs = _tabs(ui)
    for tab, panel_id in tabs:
        panel = tab.toolbarPanels.itemById(panel_id) or tab.toolbarPanels.add(panel_id, PANEL_NAME)
        _add(panel, show, True)
        _add(panel, paste, False)
    if not tabs:
        for panel_id in FALLBACK_PANELS:
            panel = ui.allToolbarPanels.itemById(panel_id)
            if panel:
                _add(panel, show, True)
    for panel_id in INSERT_PANELS:
        panel = ui.allToolbarPanels.itemById(panel_id)
        if panel:
            _add(panel, paste, False)


def remove(ui, *cmd_ids):
    """Take the commands `cmd_ids` off every panel they were put on, and the Spline Wire panels away."""
    for tab, panel_id in _tabs(ui):
        panel = tab.toolbarPanels.itemById(panel_id)
        if panel:
            for cid in cmd_ids:
                control = panel.controls.itemById(cid)
                if control:
                    control.deleteMe()
            panel.deleteMe()
    for panel_id in INSERT_PANELS + FALLBACK_PANELS:
        panel = ui.allToolbarPanels.itemById(panel_id)
        for cid in cmd_ids:
            control = panel.controls.itemById(cid) if panel else None
            if control:
                control.deleteMe()
