"""luma_sim.py - LumaViewPro with a simulated microscope.

Runs the app with ``sim_hardware``'s camera, LED board and stage in place
of the stock drivers (``pyloncamera``, ``ledboard``, ``motorboard``), so it
can be tried on a PC without a microscope or the stock install: live view,
stage moves and homing, the plate navigator, snaps, autofocus, protocol
runs, the fast time-lapse and bleaching experiments. What the simulated
specimen and hardware do is described at the top of ``sim_hardware.py``.

    .venv\\Scripts\\python luma_sim.py

Settings are this folder's ``data/lvp_custom_settings.json`` (set through
``LUMAVIEW_SETTINGS``), never the account's own. Run it from a COPY of the
program folder (see CLAUDE.md): ``protocol_dir`` / ``output_dir`` in that
settings file are absolute paths.

What the real application keeps and acts on at its next start is kept
apart in ``sim_data/`` beside this file, wherever it runs: the logs (with
``run_active.json`` and ``parked.flag``), the shading references, the
autofocus template and the custom labware (copied from ``data/`` the first
time). The simulator never finishes, reports or carries on copying earlier
runs: those of the real application may be going on at the time.
"""
from __future__ import annotations

import os
import shutil
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)
SIM_DATA = os.path.join(script_dir, 'sim_data')

# The simulator keeps its settings with its own copy of the program, so a
# simulator run never reads or changes the user's real settings.
os.environ.setdefault('LUMAVIEW_SETTINGS', os.path.join(
    script_dir, 'data', 'lvp_custom_settings.json'))
os.environ.setdefault('LUMAVIEW_LOGS', os.path.join(SIM_DATA, 'logs'))

import sim_hardware  # noqa: E402


def _app():
    try:
        from kivy.app import App
        return App.get_running_app()
    except Exception:
        return None


def _um_per_px():
    """The image scale the app uses (it follows the objective chosen)."""
    app = _app()
    return getattr(app, 'base_um_per_px', None) if app else None


def _labware():
    """The labware chosen in the app: the simulated plate is that one."""
    app = _app()
    return getattr(app, 'current_labware', None) if app else None


def _depth_of_field():
    """The selected objective's AF_max (um): how far the focus spreads."""
    app = _app()
    obj = (getattr(app, 'objectives', None) or {}).get(
        getattr(app, 'objective_name', '')) if app else None
    return (obj or {}).get('AF_max')


world = sim_hardware.install()
world.um_per_px_fn = _um_per_px
world.labware_fn = _labware
world.dof_fn = _depth_of_field

print('[LumaViewPro Simulator] simulated camera, LED board and stage '
      'installed (sim_hardware.py); settings: '
      + os.environ['LUMAVIEW_SETTINGS'], flush=True)

import lumaviewpro  # noqa: E402
import acquisition  # noqa: E402
import labware_defs  # noqa: E402


def _keep_apart():
    """The simulator's state in sim_data/, not where the real application
    reads it at its next start."""
    os.makedirs(SIM_DATA, exist_ok=True)
    acquisition.SHADING_DIR = os.path.join(SIM_DATA, 'shading')
    lumaviewpro.AF_TEMPLATE_PATH = os.path.join(SIM_DATA, 'af_template.npy')
    real = labware_defs.CUSTOM_LABWARE_PATH
    mine = os.path.join(SIM_DATA, 'custom_labware.json')
    if not os.path.exists(mine) and os.path.exists(real):
        try:
            shutil.copyfile(real, mine)     # the plates defined so far
        except OSError:
            pass
    labware_defs.CUSTOM_LABWARE_PATH = mine
    # No recovery of earlier runs (logs/run_active.json, the machine-wide
    # local buffer <disk>:\LumaViewPro_runs): the real application's may be
    # going on at this moment.
    lumaviewpro.LumaViewProApp._check_last_run = lambda self: None


if __name__ == '__main__':
    _keep_apart()
    print('[LumaViewPro Simulator] logs, shading references, autofocus '
          'template and custom labware in ' + SIM_DATA, flush=True)
    lumaviewpro.LumaViewProApp().run()
