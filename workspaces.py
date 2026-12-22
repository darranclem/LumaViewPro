"""workspaces.py - the workflow across the top of the window (pure, no Kivy).

Owner's wish, 2026-12-22: "a stepped toolbase, where there is a workflow
across the top to do live imaging, or 'High throughput' or plate imaging
and then add modules as we wish", so that only the functions and the
layout a task needs are on screen.

Workspaces (``WORKSPACES``):

- ``live``: the camera fills the image area; the controls to look at a
  sample here and take it (LIVE CHANNEL with START, Channel settings,
  Autofocus, Z-stack, Tile scan, shading, load / work position).
- ``plate`` (HIGH THROUGHPUT): the plate map fills the image area; the
  wizard, plate navigator, calibration, positions, protocol.
- ``dynamic``: the camera and the recovery plot; the live experiment
  designer (FRAP, FLIP, optogenetics) and the fast time-lapse.
- ``data``: not a layout but the data viewer, opened over the window.

Every section of the side panels is a module (``MODULES``: key, title,
column). Each workspace shows its default modules (``DEFAULTS``) unless
the user has chosen others ("Modules..." in the workflow bar), kept per
workspace in the settings (``workspace_modules``).
"""

from __future__ import annotations

# (key, label on the button)
WORKSPACES = (
    ('live', 'LIVE'),
    ('plate', 'HIGH THROUGHPUT'),
    ('dynamic', 'DYNAMIC'),
    ('data', 'DATA'),
)
LAYOUTS = ('live', 'plate', 'dynamic')     # the workspaces that are layouts
LABELS = dict(WORKSPACES)

# (key, title as in the panel, column) in the order they stand in the window.
MODULES = (
    ('layout', 'Layout (panel widths)', 'left'),
    ('live_channel', 'Live channel and START', 'left'),
    ('channel_settings', 'Channel settings', 'left'),
    ('corrections', 'Corrections (focus surface, Z offsets)', 'left'),
    ('shading', 'Shading correction', 'left'),
    ('flatten', 'Shading / field flattening (Quark)', 'left'),
    ('load_work', 'Load / work position, coarse focus', 'left'),
    ('autofocus', 'Autofocus', 'left'),
    ('focus_surface', 'Focus surface', 'left'),
    ('zstack', 'Z-stack', 'left'),
    ('tile_scan', 'Tile scan', 'left'),
    ('exp_tools', 'Experiment tools (from the wizard)', 'left'),
    ('protocol', 'Protocol / time-lapse', 'left'),
    ('fast_tl', 'Fast time-lapse (one colour, here)', 'left'),
    ('saved_protocols', 'Saved protocols', 'left'),
    ('image_scale', 'Image scale / centering', 'left'),
    ('wizard', 'Experiment setup wizard', 'right'),
    ('plate_nav', 'Plate navigator', 'right'),
    ('calibration', 'Plate calibration', 'right'),
    ('positions', 'Protocol positions', 'right'),
    ('live_exp', 'Live experiment (FRAP, FLIP, optogenetics)', 'right'),
    ('stage', 'Stage', 'right'),
)
MODULE_KEYS = tuple(k for k, _t, _c in MODULES)
TITLES = {k: t for k, t, _c in MODULES}
COLUMN = {k: c for k, _t, c in MODULES}

DEFAULTS = {
    'live': ('live_channel', 'channel_settings', 'corrections', 'shading',
             'load_work', 'autofocus', 'zstack', 'tile_scan', 'stage'),
    'plate': ('live_channel', 'channel_settings', 'corrections', 'autofocus',
              'focus_surface', 'zstack', 'exp_tools', 'protocol',
              'saved_protocols', 'wizard', 'plate_nav', 'calibration',
              'positions', 'stage'),
    'dynamic': ('live_channel', 'channel_settings', 'load_work', 'autofocus',
                'fast_tl', 'live_exp', 'stage'),
}
DEFAULT_WORKSPACE = 'plate'


def layout_of(ws) -> str:
    """A workspace that is a layout; anything else is the default one."""
    return ws if ws in LAYOUTS else DEFAULT_WORKSPACE


def shown(ws: str, chosen: dict | None) -> tuple:
    """The modules shown in workspace ``ws`` in window order: the user's
    choice for it (``chosen``: {workspace: [keys]}) or its defaults."""
    ws = layout_of(ws)
    pick = (chosen or {}).get(ws)
    keys = set(DEFAULTS[ws] if pick is None else pick)
    return tuple(k for k in MODULE_KEYS if k in keys)


def toggled(ws: str, chosen: dict | None, key: str) -> dict:
    """``chosen`` with module ``key`` switched on / off in ``ws`` (a new dict)."""
    ws = layout_of(ws)
    out = {w: list(v) for w, v in (chosen or {}).items() if w in LAYOUTS}
    now = list(shown(ws, chosen))
    if key in now:
        now.remove(key)
    elif key in MODULE_KEYS:
        now.append(key)
    out[ws] = [k for k in MODULE_KEYS if k in now]
    return out


def reset(ws: str, chosen: dict | None) -> dict:
    """``chosen`` with workspace ``ws`` back to its defaults."""
    out = {w: list(v) for w, v in (chosen or {}).items() if w in LAYOUTS}
    out.pop(layout_of(ws), None)
    return out


def from_settings(d) -> dict:
    """The per-workspace choice from the settings file; unknown workspaces
    and modules are dropped."""
    out = {}
    if isinstance(d, dict):
        for ws, keys in d.items():
            if ws in LAYOUTS and isinstance(keys, (list, tuple)):
                out[ws] = [k for k in MODULE_KEYS if k in set(map(str, keys))]
    return out


def insert_index(order: list, present: list, item) -> int:
    """Where ``item`` goes back into a Kivy BoxLayout so that it stands in
    its place of ``order`` (top to bottom): Kivy counts ``index`` from the
    BOTTOM, so it is the number of widgets now present that stand below it."""
    if item not in order:
        return 0
    below = set(order[order.index(item) + 1:])
    return sum(1 for w in present if w in below)
