"""LumaViewPro custom control application.

LAS X Navigator-inspired interface over the stock Etaluma drivers:
live view with per-channel LUTs, interactive well plate navigator with
double-click stage navigation, double-click-to-center on the image,
startup stage calibration against the limit switches, per-channel
exposure/gain/LED control, bit depth and binning switching, autofocus
with focus surface mapping, shading correction, tile/spiral scans with
stitching, and z-stacks. Fails safe on exit (all LEDs off, camera
stopped).
"""

from __future__ import annotations
import os
import sys


def _relaunch_in_project_venv():
    """Re-run this script with the repo's .venv Python if it exists and we
    were started with some other interpreter (e.g. a bare `python` that
    has none of the dependencies installed)."""
    here = os.path.dirname(os.path.abspath(__file__))
    venv = os.path.join(here, '.venv')
    exe = os.path.join(venv, 'Scripts' if os.name == 'nt' else 'bin',
                       'python.exe' if os.name == 'nt' else 'python')
    if (not os.path.isfile(exe)
            or os.environ.get('LVP_VENV_RELAUNCHED')
            or os.path.normcase(os.path.abspath(sys.prefix))
            == os.path.normcase(os.path.abspath(venv))):
        return
    import subprocess
    print(f'[LumaViewPro] Relaunching with project venv: {exe}')
    env = dict(os.environ, LVP_VENV_RELAUNCHED='1')
    sys.exit(subprocess.call([exe, os.path.abspath(__file__), *sys.argv[1:]],
                             env=env))


if __name__ == '__main__':
    _relaunch_in_project_venv()

import enum
import time
import threading
import math

if not hasattr(enum, 'StrEnum'):
    class StrEnum(str, enum.Enum):
        pass
    enum.StrEnum = StrEnum

driver_paths = [
    r"C:\Program Files (x86)\LumaViewPro-stock",
    r"C:\Program Files (x86)\Etaluma\LumaViewPro",
]
# APPEND the stock install paths so this repo's own modules (lvp_logger,
# modules/, image_utils, ...) always win; the stock drivers (pyloncamera,
# ledboard, motorboard) have no same-named files here, so they still
# resolve from the stock folder.
for p in driver_paths:
    if os.path.exists(p) and p not in sys.path:
        sys.path.append(p)


def _ensure_lvp_logger():
    """Make `from lvp_logger import logger` work for the stock drivers.

    With this repo first on sys.path, a bare import resolves to the repo's
    own lvp_logger (requires Python 3.12+ for its module chain). If that
    fails (older interpreter, missing deps), fall back to a minimal
    stand-in module that just provides `logger`.
    """
    import types
    import logging
    try:
        import lvp_logger
        if hasattr(lvp_logger, 'logger'):
            return
    except Exception:
        sys.modules.pop('lvp_logger', None)
    logger = logging.getLogger('lumaviewpro')
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    mod = types.ModuleType('lvp_logger')
    mod.logger = logger
    sys.modules['lvp_logger'] = mod


_ensure_lvp_logger()

import numpy as np
from kivy.config import Config
# Right/middle mouse buttons pan the plate map; without this Kivy turns a
# right-click into a simulated second finger and leaves a red dot behind.
Config.set('input', 'mouse', 'mouse,disable_multitouch')
from kivy.app import App
from kivy.base import ExceptionHandler, ExceptionManager
from kivy.clock import Clock
from kivy.properties import StringProperty, NumericProperty, BooleanProperty, ListProperty, ObjectProperty
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.splitter import Splitter, SplitterStrip
from kivy.factory import Factory

import plate_navigator
import acquisition as acq
import experiment
import online_processing
import well_file
from experiment_wizard import ExperimentWizardMixin
from live_experiment_ui import LiveExperimentMixin
from shading_tools_ui import ShadingToolsMixin
from wizard_layout import WizardLayoutMixin
from workspace_ui import WorkspaceMixin
from run_review_ui import RunReviewMixin
import run_review

# LED current ceiling for the sliders/fields (mA).
LED_MAX_MA = 600
import labware_defs
from acquisition import (CHANNELS, AF_CHANNEL, ChannelSettings,
                         AutofocusConfig, ScopeHW, FocusSurface,
                         ShadingCorrector, AcquisitionWorker, PlateCalibration)

# What can be live: the colours and the Autofocus channel.
LIVE_CHANNELS = CHANNELS + [AF_CHANNEL]

Factory.register('ZoomPanCameraWidget', cls=plate_navigator.ZoomPanCameraWidget)
Factory.register('WellPlateMapWidget', cls=plate_navigator.WellPlateMapWidget)
Factory.register('InteractiveScaledPlateCanvas', cls=plate_navigator.InteractiveScaledPlateCanvas)
Factory.register('Collapsible', cls=plate_navigator.Collapsible)
Factory.register('DragAwareScrollView', cls=plate_navigator.DragAwareScrollView)

LAYOUTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'data', 'layouts')


# Display LUTs: (R, G, B) tint applied to the mono camera image per channel.
# Fluorescence channels get false color matched to their emission band;
# transmitted channels (BF/PC/DF) stay grayscale. 'LONG' is reserved for a
# longer excitation/detection channel (shown magenta) if such hardware is
# fitted -- standard Etaluma LED boards do not have one.
CHANNEL_LUTS = {
    'BF': (1.0, 1.0, 1.0),
    'PC': (1.0, 1.0, 1.0),
    'DF': (1.0, 1.0, 1.0),
    'BLUE': (0.0, 0.0, 1.0),   # ~420 nm emission -> blue (pure blue, as in
                               # the files: owner's rule 2026-12-14)
    'GREEN': (0.0, 1.0, 0.0),  # 500 nm+ -> green
    'RED': (1.0, 0.0, 0.0),    # 560-650 nm -> red
    'LONG': (1.0, 0.0, 1.0),   # longer ex/em (if fitted) -> magenta
}

# Folders used until the user chooses their own: with the program for the
# account that can write there, else in the user's Documents.
if acq.dir_writable(os.path.join(acq.APP_DIR, 'data')):
    CAPTURES_DIR = os.path.join(acq.APP_DIR, 'captures')
    PROTOCOLS_DIR = os.path.join(acq.APP_DIR, 'data', 'protocols')
else:
    CAPTURES_DIR = os.path.join(acq.user_documents_dir(), 'captures')
    PROTOCOLS_DIR = os.path.join(acq.user_documents_dir(), 'protocols')

# Basler daA3840-45um sensor pixel pitch is 2.0 um; divide by objective
# magnification for the default sample-plane scale (editable in the UI).
DEFAULT_UM_PER_PX = 0.5   # 2.0 um / 4x objective

OBJECTIVES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'data', 'objectives.json')
CAMERA_PIXEL_UM = 2.0     # sensor pixel pitch, unbinned
# Travel used to take up XY drive backlash before a measured move.
XY_BACKLASH_UM = 100.0
# Lumascope tube lens focal length (data/scopes.json: 47.8 mm on most
# models). Image scale = pixel pitch * objective focal length / this.
TUBE_FOCAL_MM = 47.8


# LUMAVIEW_LOGS: another place for the logs (the simulator keeps its own).
LOGS_DIR = os.environ.get('LUMAVIEW_LOGS') or \
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
# Written on a clean shutdown after the stage was parked; the park guard
# process parks the stage itself when the app ends without leaving it.
PARKED_FLAG = os.path.join(LOGS_DIR, 'parked.flag')
# The in-focus picture high-stability autofocus compares with.
AF_TEMPLATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                'data', 'af_template.npy')

# A native crash (camera, LED or graphics driver) leaves the stack of every
# thread in logs/crash.log; an error on a background thread goes to
# logs/errors.log (see run_guard).
import run_guard
run_guard.install(LOGS_DIR)
import post_process
import hdr
import camera_temp
import run_mirror
import run_space
import fast_timelapse
import roi
import live_shading
import multi_acquire


class _LogAndContinue(ExceptionHandler):
    """An error in a button handler or a scheduled callback used to close
    the whole application (and, with it, any experiment being set up).
    Record the traceback in logs/errors.log, show it in the status bar and
    keep running."""

    _last = None
    _repeats = 0

    def handle_exception(self, exc):
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            return ExceptionManager.RAISE
        import traceback
        text = ''.join(traceback.format_exception(
            type(exc), exc, exc.__traceback__))
        # The same error every frame must not flood the log.
        if text == self._last:
            self._repeats += 1
        else:
            self._last, self._repeats = text, 0
        if self._repeats < 3:
            try:
                os.makedirs(LOGS_DIR, exist_ok=True)
                with open(os.path.join(LOGS_DIR, 'errors.log'), 'a',
                          encoding='utf-8') as f:
                    f.write(f'=== {time.strftime("%Y-%m-%d %H:%M:%S")}\n'
                            f'{text}\n')
            except Exception:
                pass
            print(text, flush=True)
        app = App.get_running_app()
        if app is not None:
            app.status_msg = (f'ERROR: {type(exc).__name__}: {exc}  '
                              f'(details in logs/errors.log)')
        return ExceptionManager.PASS


ExceptionManager.add_handler(_LogAndContinue())


class LumaViewProMainLayout(BoxLayout):
    pass


class ColumnStrip(SplitterStrip):
    """The divider between two columns of the window. Drag it to resize
    the column beside it; double-click it for the usual width. It lights
    up, and the mouse pointer becomes a left-right arrow, when the mouse
    is on it. The width is remembered for the user when it is let go."""
    hot = BooleanProperty(False)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from kivy.core.window import Window
        Window.bind(mouse_pos=self._on_mouse)

    def _on_mouse(self, window, pos):
        if self.get_root_window() is None:
            return
        hot = self.state == 'down' or self.collide_point(*self.to_widget(*pos))
        if hot != self.hot:
            self.hot = hot
            try:
                window.set_system_cursor('size_we' if hot else 'arrow')
            except Exception:
                pass

    def on_touch_down(self, touch):
        if touch.is_double_tap and self.collide_point(*touch.pos):
            app = App.get_running_app()
            if app is not None and self.parent is not None:
                app.reset_panel_width(self.parent)
            return True
        return super().on_touch_down(touch)

    def on_touch_up(self, touch):
        # Not on_release: that is not sent when the mouse is let go off
        # the strip, as it is when the column has reached its limit.
        mine = touch.grab_current is self
        result = super().on_touch_up(touch)
        app = App.get_running_app()
        if mine and app is not None:
            app.remember_panel_widths()
        return result


class ColumnSplitter(Splitter):
    """A column of the window with a ColumnStrip as its divider."""
    strip_cls = ObjectProperty(ColumnStrip)


class LumaViewProApp(ExperimentWizardMixin, LiveExperimentMixin,
                     ShadingToolsMixin, WizardLayoutMixin, RunReviewMixin,
                     WorkspaceMixin, App):
    title = 'LumaViewPro Navigator'

    status_msg = StringProperty('Starting...')
    stage_coord_str = StringProperty('X 0.000  Y 0.000  Z 0.000 mm')
    selected_well_str = StringProperty('--')
    live_channel = StringProperty('OFF')
    selected_channel = StringProperty('BF')
    # Autofocus runs in the Autofocus channel, always (acq.AF_CHANNEL):
    # a channel of its own with its light, exposure and binning.
    af_channel = StringProperty(AF_CHANNEL)
    af_source = StringProperty('BF')        # its light, for the spinners
    af_binning_text = StringProperty('2x2')  # its binning, for the spinners
    bit_depth_options = ListProperty(['8-bit'])
    bit_depth = StringProperty('8-bit')
    # The camera's bit depth wanted (owner's wish, 2026-12-14): 12 bits by
    # default, the most the sensor gives (the Lumascope's Basler camera has
    # Mono8 and Mono12, no Mono16; 12-bit images are kept in 16-bit files).
    # The stock driver puts the camera in Mono8 at every connect, so it is
    # set again after connecting; the choice is kept in the settings.
    bit_depth_wanted = NumericProperty(12)
    # The sensor's conversion gain (owner's wish, 2026-12-22): 'Low' gives
    # the wider dynamic range, 'High' the lower read noise. Offered only
    # when the camera has it (Basler BslConversionGainMode); '' = leave it
    # as the camera has it. Kept in the settings, set again at connect.
    conv_gain_options = ListProperty([])
    conv_gain = StringProperty('')
    conv_gain_wanted = StringProperty('')
    # Extended dynamic range of the colour in the Channel settings panel.
    hdr_mode_text = StringProperty('Off')
    hdr_step_text = StringProperty('x16')
    hdr_info = StringProperty('')
    # The camera's temperature (owner's wish, 2026-12-22; camera_temp): a
    # protocol timepoint waits at temp_pause_c or more until the camera is
    # down to temp_resume_c; between timepoints the camera is slowed.
    temp_guard_on = BooleanProperty(True)
    temp_pause_c = NumericProperty(camera_temp.PAUSE_C)
    temp_resume_c = NumericProperty(camera_temp.RESUME_C)
    temp_idle_slow_on = BooleanProperty(True)
    cam_temp_text = StringProperty('')
    af_rev = NumericProperty(0)          # bumped when any channel setting changes
    binning = StringProperty('1')
    crosshair_on = BooleanProperty(False)
    autoscale_on = BooleanProperty(True)
    clip_overlay_on = BooleanProperty(True)
    exp_min_ms = NumericProperty(0.02)
    exp_max_ms = NumericProperty(1000.0)
    gain_min_db = NumericProperty(0.0)
    gain_max_db = NumericProperty(24.0)
    sat_pct = NumericProperty(0.0)
    camera_auto_warning = StringProperty('')
    high_stability_on = BooleanProperty(False)
    af_method = StringProperty('two_pass')
    shading_info = StringProperty('')
    initializing = BooleanProperty(False)
    frame_stats = StringProperty('No frames yet')
    shading_on = BooleanProperty(False)
    # Shading correction of the LIVE image (and of Snap, the map
    # previews, tile scans and live z-stacks where it applies): 'off'
    # (the default), 'reference' (each colour's stored reference) or
    # 'auto' (Quark measures each transmitted-light field from itself,
    # live_shading.py; fluorescence colours use their reference).
    # shading_on is live_shading == 'reference'.
    live_shading = StringProperty('off')
    # Shading references: the general ones of the lens (set by the
    # administrator account) and the user's own sets on top of them.
    shading_set = StringProperty('')          # the user's set chosen ('' = general only)
    shading_set_labels = ListProperty(['General (all users)'])
    shading_where = StringProperty('')
    # "Start" under LIVE CHANNEL (multi_acquire): what is included, what
    # it will do, the last one, and the autosave folder.
    # Start takes every dimension that is set (a z-stack in the Z-STACK
    # panel, more than one tile in TILE SCAN); these only skip one.
    acq_use_z = BooleanProperty(True)
    acq_use_tiles = BooleanProperty(True)
    acq_z_text = StringProperty('Z: -')
    acq_tiles_text = StringProperty('Tiles: -')
    acq_z_active = BooleanProperty(False)
    acq_tiles_active = BooleanProperty(False)
    acq_times_text = StringProperty('1')
    acq_interval_text = StringProperty('0')
    acq_autosave_on = BooleanProperty(False)
    acq_autosave_dir = StringProperty('')
    acq_plan = StringProperty('')
    acq_info = StringProperty('')
    acq_in_memory = BooleanProperty(False)
    # The camera view drawn turned by 180 degrees (see _refresh_view_turned).
    view_turned = BooleanProperty(False)
    # The last acquisition shown as ONE image in the camera view (all
    # its tiles), with its shading divided out or not.
    acq_review_on = BooleanProperty(False)
    acq_shade_on = BooleanProperty(False)
    acq_review_colour = StringProperty('')
    surface_info = StringProperty('Surface: no anchor')
    worker_busy = BooleanProperty(False)
    # Progress of a protocol run, shown in a strip under the image.
    run_active = BooleanProperty(False)
    run_fraction = NumericProperty(0.0)
    run_line = StringProperty('')
    fast_info = StringProperty('')        # fast time-lapse: the last one
    # Region of interest drawn on the live image (roi.py): the tool the
    # mouse draws with now, whether the image is cut to the region, and
    # the region in words.
    roi_tool = StringProperty('')
    roi_on = BooleanProperty(False)
    roi_info = StringProperty('')
    roi_region = None
    _roi_box = None               # the cut of the frame shown last, px
    _cam_rows = (0.0, 1.0)        # part of the frame's height the camera reads
    map_big = BooleanProperty(False)      # plate map fills the image area
    pos_edit_mode = StringProperty('')    # map clicks: '', 'move', 'add',
    #                                       'focus' or 'centre'
    zman_info = StringProperty('')        # manual z-stack: what will be run
    zman_mode = StringProperty('ends')    # set by 'ends' or 'centre' +/-
    zman_order = StringProperty('slice')  # 'slice' by slice, or by 'channel'
    zman_step_text = StringProperty('5')  # its interval: one for all colours
    zman_marked = StringProperty('')      # colours ticked "Use in protocol"
    marked_channels = ListProperty([])    # the same, for the channel buttons
    channel_summary = StringProperty('')  # protocol colours and autofocus
    zstack_dir = StringProperty('')       # live z-stacks; '' = data folder
    # How protocol runs and z-stacks are saved: one file per well / stack
    # ('ome-tiff' or 'zarr'), one file for the whole run ('run-ome-tiff',
    # 'run-zarr'), or single-page TIFFs ('single').
    save_format = StringProperty('position')
    # Where runs kept on a network drive or a USB disk are written first
    # ('' = the internal disk run_mirror chooses): see run_mirror.
    spool_dir = StringProperty('')
    # The local buffer: how much may wait there to be copied before
    # timepoints are skipped, and whether local images are deleted once
    # they are on the drive and checked (owner's decision, 2026-12-08).
    buffer_gb = NumericProperty(300.0)
    buffer_delete_on = BooleanProperty(True)
    buffer_info = StringProperty('')
    # One round of the protocol with no gaps (round_text, kept up once a s).
    round_info = StringProperty('')
    lens_pos_info = StringProperty('')    # work position of the lens in use
    work_at_start_on = BooleanProperty(True)   # raise to it after homing
    # The plate map is drawn as a plate is always drawn: A1 top left. (It
    # was mirrored by default for a short while, together with the stage
    # direction; the stage direction was right, the mirrored map was not.)
    map_flip_x = BooleanProperty(False)
    # Settings are kept per Windows account.
    user_name = StringProperty(os.environ.get('USERNAME') or 'this user')
    settings_path = StringProperty(acq.SETTINGS_PATH)
    labware_options = ListProperty(['96-well plate'])
    objective_name = StringProperty('')
    objective_options = ListProperty([])
    labware_name = StringProperty('96-well plate')
    builtin_labware_names = ListProperty([])
    cal_active = BooleanProperty(False)
    cal_label = StringProperty('')
    cal_progress = StringProperty('')
    protocol_loaded = StringProperty('')
    cal_info = StringProperty('Plate not calibrated')
    use_surface_on = BooleanProperty(True)
    use_z_offsets_on = BooleanProperty(True)
    xy_step_um = NumericProperty(100.0)
    stage_x_um = NumericProperty(0.0)
    stage_y_um = NumericProperty(0.0)
    stage_z_um = NumericProperty(0.0)
    af_each_cycle_on = BooleanProperty(True)
    output_dir = StringProperty(CAPTURES_DIR)
    # The folder "Stitch folder" works on: the last tile scan, or one typed in.
    quark_folder = StringProperty('')
    positions_info = StringProperty('No positions defined')
    pos_review_active = BooleanProperty(False)
    pos_review_label = StringProperty('')
    protocol_name = StringProperty('protocol1')
    protocol_files = ListProperty([])
    protocol_dir = StringProperty(PROTOCOLS_DIR)
    layout_files = ListProperty(['(none)'])

    # -------------------------------------------------------------- setup

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.hw = ScopeHW()
        self.worker = AcquisitionWorker()
        self.surface = FocusSurface()
        self.shading = ShadingCorrector()
        self.live_flat = None          # live_shading.LiveFlatField, made when first used
        self.shading_focus_z: float | None = None
        self.channel_settings: dict[str, ChannelSettings] = acq.default_channel_settings()
        self.af_config = AutofocusConfig()
        self.camera_connected = False
        self.led_connected = False
        self.stage_connected = False
        self.latest_frame = None
        self.latest_raw = None
        self.acq_images = None           # multi_acquire.ImageSet of the last Start
        self._review = None              # its tiles as one image (2-D)
        self._review_raw = None          # the same before the display curve
        self._review_dirty = False
        self._review_to_stage = None     # image pixel -> stage position
        self._review_shown = None        # the part in view, and where it is
        self._review_rect = None
        self._review_zoom = 1.0
        self._review_centre = (0.5, 0.5)
        self._acq_stitched = {}          # {(colour, corrected): (image, to_stage, how)}
        self._acq_gains = {}             # {colour: (gain, how measured)}
        self.significant_bits = 8
        self.frame_count = 0
        self.last_log_time = 0.0
        self.last_cam_err = 'None'
        self._mosaic = None
        self._mosaic_meta = None

        # Stage/plate mapping calibration
        self.a1_stage_um: tuple[float, float] | None = None
        # The stage against the plate (acq.STAGE_AXES: on the Lumascope
        # stage +X goes toward column 1 and +Y toward row A; +1 would be
        # toward column 12 / row H).
        self.plate_sign_x, self.plate_sign_y = acq.STAGE_AXES
        self.base_um_per_px = DEFAULT_UM_PER_PX
        self.img_sign_x = 1.0      # double-click-to-center direction trims
        self.img_sign_y = 1.0
        # Measured pixel->stage mapping: {'A': 2x2 (px shift per stage um),
        # 'binning': int}. Set by auto-calibration; None = use um/px+signs.
        self.img_cal: dict | None = None
        # Sign of the determinant of the calibrations accepted so far:
        # whether the image is mirrored against the stage, which the
        # optics fix (acq.calibration_problem). 0 = not known yet.
        self.img_handed = 0
        self._cal_reason = ''
        # In-focus reference template for high-stability AF.
        self.af_template = None
        try:
            if os.path.exists(AF_TEMPLATE_PATH):
                self.af_template = np.load(AF_TEMPLATE_PATH)
        except Exception:
            pass

        self.stage_x_um = 0.0
        self.stage_y_um = 0.0
        self.stage_z_um = 0.0  # NumericProperties; values reset here

        self._load_objectives()

        # Labware + plate calibration
        self.labware_lib = labware_defs.LabwareLibrary()
        self.builtin_labware_names = list(self.labware_lib.builtins)
        self.current_labware = self.labware_lib.get('96-well plate')
        self.plate_cal: PlateCalibration | None = None   # solved calibration
        self.cal_wizard: PlateCalibration | None = None  # in-progress wizard

        # Protocol interaction positions: dicts with name, x_um, y_um, z_um.
        # z_um is stored drift-normalized (minus the surface drift at the
        # time it was set) so per-cycle AF re-referencing shifts every
        # position consistently.
        self.protocol_positions: list[dict] = []
        self._pos_review_index = 0
        self.travel_clearance_um = 500.0
        # Focus map points the user has put somewhere else in their well:
        # {label: [dx_mm, dy_mm] from the well center}.
        self.focus_moves: dict = {}
        # A well's own centre point, set by hand: {well name: [dx_mm,
        # dy_mm] from the well center}. Its positions (one field or a
        # tile scan) are generated around it; they keep the well's name.
        self.well_centres: dict = {}

        # Global z-stack plan (setup wizard): lens data for the suggested
        # step, and the opt-outs. zstack_optout maps a well name to the
        # channels that are NOT stacked there ('*' = no channel is).
        self.zplan: dict = {'na': None, 'mag': None, 'rate': 1.0,
                            'override_um': None, 'channels_off': []}
        self.zstack_optout: dict[str, list[str]] = {}
        # Work position per objective: the Z at which that lens is roughly
        # in focus, {objective name: z um}. The load position is the same
        # for every lens: objective fully down, stage centered.
        self.lens_work_z: dict[str, float] = {}
        self.lens_load_z: dict[str, float] = {}
        # Widths of the left and right columns in dp, as the user left
        # them ({} = the usual widths).
        self.panel_widths: dict[str, float] = {}

        self._load_persisted()

    def build(self):
        pass  # root comes from lumaviewpro.kv

    def on_start(self):
        from kivy.core.window import Window
        Window.maximize()
        # In front of everything else when it opens: at once, and again
        # after the other start-up work (which can take the focus away).
        for delay in (0.3, 1.5, 4.0):
            Clock.schedule_once(self._bring_to_front, delay)
        self.root_widget = self.root
        Clock.schedule_interval(self.acq_refresh, 1.0)
        self._fix_old_a1_anchor()
        Clock.schedule_interval(self._refresh_view_turned, 1.0)
        Clock.schedule_once(self._refresh_view_turned, 0)
        Clock.schedule_interval(self._refresh_round_info, 1.0)
        viewport = self.root.ids.get('main_camera_viewport')
        if viewport:
            viewport.on_image_double_click = self._viewport_double_click
            viewport.on_roi_drawn = self.roi_drawn
            viewport.on_focus_scroll = self.on_focus_scroll
        plate = self.root.ids.get('plate_map')
        if plate:
            plate.on_well_double_click = self.on_well_double_click
            plate.on_point_double_click = self.on_plate_point_double_click
            plate.on_live_double_click = self.on_live_double_click
            plate.on_well_selected = self.on_well_selected
            plate.on_wells_toggle = self.on_wells_toggled
            # Over the plate map the wheel always focuses (Ctrl zooms the
            # map): the acquired image is zoomed only over the camera view.
            plate.on_focus_scroll = self.focus_jog_scroll
            plate.on_point_click = self.on_plate_point_click
            # A well's centre point dragged on the map / put back.
            plate.on_centre_moved = self.well_centre_drop
            plate.on_centre_reset = self.well_centre_back
            plate.set_labware(self.current_labware)
        self.labware_options = self.labware_lib.names()
        self.labware_name = self.current_labware.name
        self._refresh_cal_info()
        self._refresh_positions()
        self._refresh_protocol_files()
        self._refresh_layout_files()
        self._sync_channel_fields()
        self._sync_af_fields()
        self._sync_shading_fields()
        self._refresh_lens_info()
        self._apply_panel_widths()
        for split in self._panel_splits().values():
            split.bind(width=self._limit_panel)
        Window.bind(size=lambda *_: [self._limit_panel(s, s.width) for s in
                                     self._panel_splits().values()])
        Clock.schedule_once(lambda dt: self._start_init_thread(), 0.1)
        Clock.schedule_interval(self.update_live_feed, 1.0 / 30.0)
        threading.Thread(target=self._position_poller, daemon=True).start()
        from kivy.core.window import Window
        Window.bind(on_key_down=self._on_key_down, on_key_up=self._on_key_up)
        Window.bind(on_request_close=self._on_request_close)
        # A window that stops drawing for a minute (frozen) leaves every
        # thread's stack in logs/crash.log.
        self.watchdog = run_guard.Watchdog()
        Clock.schedule_interval(
            lambda dt: self.watchdog.beat('window', 60.0, 'drawing'), 2.0)
        # What the local buffer does (shown under its settings).
        Clock.schedule_once(self.refresh_buffer_info, 3.0)
        Clock.schedule_interval(self.refresh_buffer_info, 10.0)
        # A protocol run that never ended (the program died during it).
        threading.Thread(target=self._check_last_run, daemon=True).start()
        # Windows ending the session during a run anyway (a forced log
        # off, the console closed): the run is ended cleanly (run_guard).
        run_guard.on_session_end(self._windows_ends_session)
        # The live experiment designer; the window opens in plate mode.
        self.live_on_start()

    # ------------------------------------------- runs that did not end

    def _check_last_run(self):
        """If the last protocol run never ended, find out what Windows
        recorded about it, finish its well files and say so."""
        try:
            found = run_guard.previous_run_died(LOGS_DIR,
                                                well_file.finish_folder)
        except Exception as e:
            run_guard.log_error(f'checking the last run failed: {e}')
            return
        if found:
            # Interrupted from outside (Windows ended the session, the
            # process died): offered to be carried on (run_guard).
            try:
                found['resume'] = run_guard.resume_offer(found['run_dir'],
                                                         died=True)
            except Exception as e:
                run_guard.log_error(f'the resume offer failed: {e}')
                found['resume'] = None
            Clock.schedule_once(lambda dt: self._last_run_popup(found), 1.0)
        # Runs written to the local disk whose copying to where they are
        # kept was cut short (after their files were finished, above).
        try:
            roots = {r for r in (self.spool_dir.strip(),
                                 run_mirror.default_spool_root(),
                                 self._spool_fallback()) if r}
            for root in sorted(roots):
                self._mirrors.extend(run_mirror.resume_pending(
                    root, status_cb=self._set_status,
                    skip=[m.src for m in self._mirrors]))
        except Exception as e:
            run_guard.log_error(f'carrying on the copying of earlier runs '
                                f'failed: {e}')

    _mirrors: list = []

    def _spool_fallback(self) -> str:
        """This account's own folder for runs, when the local disk's
        cannot be written."""
        try:
            return os.path.join(acq.user_documents_dir(), 'runs')
        except Exception:
            return ''

    def _windows_ends_session(self, reason: str):
        """Windows ends the session during a run although it was refused
        (a FORCED log off or shutdown, the console window closed): on the
        session guard's thread, before the process is ended. The run is
        stopped, its files finished, "RUN ENDED: Windows ended the session
        (...)" written, run_active.json kept (the next start offers to
        carry it on), the light off and the stage parked if there is time
        (park_guard is ended with the session too)."""
        how = run_guard.session_end_how(reason)
        self._session_ending = how
        try:
            self.worker.request_cancel()
        except Exception:
            pass
        active = getattr(self, '_active_run', None)
        if active is not None:
            saver, run_log = active
            run_log.error(f'the run is ended: {how}')
            try:
                saver.close(timeout_s=8.0)
            except Exception as e:
                run_log.error('finishing the files at the session end failed',
                              e)
            run_log.end(how, keep_active=True)
        try:
            job = self.worker._thread
            if job is not None and job.is_alive():
                job.join(8.0)       # the other kinds of run finish their files
        except Exception:
            pass
        try:
            self.hw.leds_off()
        except Exception:
            pass
        if not self.stage_connected:
            return
        done = []
        t = threading.Thread(target=lambda: done.append(bool(self.hw.park())),
                             daemon=True, name='session-end-park')
        t.start()
        t.join(20.0)
        if done and done[0]:
            self._parked_early = True
            try:
                with open(PARKED_FLAG, 'w', encoding='utf-8') as f:
                    f.write(str(os.getpid()))
            except Exception:
                pass
        run_guard.log_error('at the session end the stage was '
                            + ('parked' if done and done[0] else 'NOT parked'))

    def resume_run(self, offer: dict):
        """Carry on a run that was interrupted from outside (the "Carry on
        the run" button): the same protocol, in the same folder, with the
        timepoints left on its original clock (run_guard.resume_offer)."""
        if not offer or not offer.get('possible'):
            return
        if not (self.stage_connected and self.camera_connected):
            self._set_status('Carry on the run: waiting for the stage and the '
                             'camera to be connected...')
            tries = offer.setdefault('_tries', [0])
            tries[0] += 1
            if tries[0] < 60:
                Clock.schedule_once(lambda dt: self.resume_run(offer), 2.0)
            else:
                self._set_status('Carry on the run: the stage and camera did '
                                 'not connect - not carried on')
            return
        run_dir = offer['run_dir']
        if not acq.dir_writable(run_dir):
            self._set_status(f'Carry on the run: {run_dir} cannot be written '
                             f'from this Windows account - not carried on')
            return
        # The run's own settings (colours, focus map, z, processing) from
        # its experiment.json; the positions are used as they were (stage
        # coordinates), not placed again on the plate.
        payload = dict(offer['experiment'])
        payload.pop('plate_rel', None)
        self.load_protocol(payload.get('name') or 'resumed', payload=payload)
        self.save_format = offer['save_format']
        # Restarting: run the protocol on the run's clock (review first).
        self.run_protocol(confirmed=True, resume=offer)

    def _last_run_popup(self, found: dict):
        try:
            from kivy.metrics import dp
            from kivy.uix.button import Button
            from kivy.uix.scrollview import ScrollView
            self._set_status('The last protocol run did not end: see '
                             'run.log in its folder and logs/errors.log')
            box = BoxLayout(orientation='vertical', spacing=dp(8),
                            padding=dp(10))
            scroll = ScrollView()
            offer = found.get('resume')
            text = found['report']
            if offer:
                text = offer['text'] + '\n\n' + text
            msg = Label(text=text, halign='left', valign='top',
                        size_hint_y=None, font_size='13sp')
            msg.bind(width=lambda w, v: setattr(w, 'text_size', (v, None)),
                     texture_size=lambda w, s: setattr(w, 'height', s[1]))
            scroll.add_widget(msg)
            row = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(6))
            open_b = Button(text='Open the run folder')
            ok = Button(text='OK')
            carry = None
            if offer and offer.get('possible'):
                carry = Button(text='Carry on the run', bold=True,
                               background_color=(0.1, 0.6, 0.35, 1))
                row.add_widget(carry)
            row.add_widget(open_b)
            row.add_widget(ok)
            box.add_widget(scroll)
            box.add_widget(row)
            popup = Popup(title='The last protocol run did not end',
                          content=box, size_hint=(0.7, 0.75))
            if carry is not None:
                def _carry(*_):
                    popup.dismiss()
                    self.resume_run(offer)
                carry.bind(on_press=_carry)

            def _open(*_):
                try:
                    os.startfile(found['run_dir'])
                except Exception as e:
                    self._set_status(f'Open folder failed: {e}')
            open_b.bind(on_press=_open)
            ok.bind(on_press=popup.dismiss)
            popup.open()
        except Exception:
            pass

    def _on_request_close(self, *args, **kwargs):
        """Closing the window while a protocol runs asks first (a stray
        click or Alt+F4 used to end a multi-day run)."""
        if getattr(self, '_close_ready', False):
            return False                # parked: the window may go
        if getattr(self, '_closing', False):
            return True                 # parking: wait for it
        if not self.run_active or getattr(self, '_close_confirmed', False):
            return self._begin_shutdown()
        try:
            from kivy.metrics import dp
            from kivy.uix.button import Button
            box = BoxLayout(orientation='vertical', spacing=dp(8),
                            padding=dp(10))
            msg = Label(text='A protocol is running. Closing LumaViewPro '
                             'stops it (what was taken so far is kept).',
                        halign='center', valign='middle')
            msg.bind(size=lambda w, s: setattr(w, 'text_size', s))
            row = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(6))
            stop_b = Button(text='Stop the run and close')
            keep = Button(text='Keep running')
            row.add_widget(stop_b)
            row.add_widget(keep)
            box.add_widget(msg)
            box.add_widget(row)
            popup = Popup(title='Close LumaViewPro?', content=box,
                          size_hint=(None, None), size=(dp(520), dp(200)))

            def _close(*_):
                popup.dismiss()
                self._close_confirmed = True
                run_guard.log_error('window closed by the user during a run')
                if not self._begin_shutdown():
                    self.stop()
            stop_b.bind(on_press=_close)
            keep.bind(on_press=popup.dismiss)
            popup.open()
        except Exception:
            return False
        return True

    def _begin_shutdown(self) -> bool:
        """Closing: say what is happening while the microscope is made
        safe (any acquisition stopped, light off, objective lowered, stage
        centered), then close. True when the window is kept open for it."""
        if not self.stage_connected:
            return False                # nothing to wait for
        try:
            from kivy.metrics import dp
            self._closing = True
            msg = Label(text='', halign='center', valign='middle',
                        font_size='18sp', bold=True)
            msg.bind(size=lambda w, s: setattr(w, 'text_size', s))
            popup = Popup(title='LumaViewPro is closing', content=msg,
                          size_hint=(None, None), size=(dp(620), dp(240)),
                          auto_dismiss=False)
            popup.open()

            def say(text):
                Clock.schedule_once(lambda dt: setattr(msg, 'text', text), 0)
            say('Closing: please wait.\n\nThe objective is being lowered to '
                'a safe position, then the stage is centered.')

            def work():
                parked = False
                try:
                    self.worker.request_cancel()
                    job = self.worker._thread
                    if job is not None and job.is_alive():
                        say('Closing: stopping the acquisition...')
                        job.join(10.0)
                    try:
                        self.hw.leds_off()
                    except Exception:
                        pass
                    say('Closing: please wait.\n\nLowering the objective to '
                        'a safe position, then centering the stage...')
                    parked = bool(self.hw.park())
                except Exception as e:
                    run_guard.log_error(f'parking at close: {e}')
                self._parked_early = parked
                say('The objective is down and the stage is centered.\n\n'
                    'Closing.' if parked else
                    'THE STAGE COULD NOT BE PARKED (the objective was not '
                    'confirmed down).\n\nClosing.')

                def _finish(dt):
                    self._close_ready = True
                    self.stop()
                Clock.schedule_once(_finish, 0.8 if parked else 3.0)
            threading.Thread(target=work, daemon=True,
                             name='shutdown-park').start()
            return True
        except Exception:
            self._closing = False
            return False

    def _bring_to_front(self, *_):
        """Put the application window above every other window and give
        it the keyboard. It is not kept on top afterwards."""
        from kivy.core.window import Window
        try:
            Window.raise_window()
        except Exception:
            pass
        if os.name != 'nt':
            return
        try:
            import ctypes
            from ctypes import wintypes
            u = ctypes.windll.user32
            k = ctypes.windll.kernel32
            hwnd = None
            try:
                hwnd = Window.get_window_info().window
            except Exception:
                pass
            if not hwnd:
                return
            hwnd = wintypes.HWND(hwnd)
            u.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND,
                                       ctypes.c_int, ctypes.c_int,
                                       ctypes.c_int, ctypes.c_int,
                                       wintypes.UINT]
            u.GetForegroundWindow.restype = wintypes.HWND
            u.GetWindowThreadProcessId.argtypes = [wintypes.HWND,
                                                   ctypes.c_void_p]
            u.SetForegroundWindow.argtypes = [wintypes.HWND]
            u.BringWindowToTop.argtypes = [wintypes.HWND]
            u.IsIconic.argtypes = [wintypes.HWND]
            u.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
            if u.IsIconic(hwnd):
                u.ShowWindow(hwnd, 9)                    # SW_RESTORE
            flags = 0x0001 | 0x0002 | 0x0040   # NOSIZE | NOMOVE | SHOWWINDOW
            # Topmost and back again: above all windows, but not pinned.
            u.SetWindowPos(hwnd, wintypes.HWND(-1), 0, 0, 0, 0, flags)
            u.SetWindowPos(hwnd, wintypes.HWND(-2), 0, 0, 0, 0, flags)
            fg = u.GetForegroundWindow()
            if fg and fg != hwnd.value:
                # Windows only lets the foreground program hand over the
                # keyboard: join its input queue for the moment.
                other = u.GetWindowThreadProcessId(fg, None)
                me = k.GetCurrentThreadId()
                joined = other and other != me and                     u.AttachThreadInput(other, me, True)
                u.BringWindowToTop(hwnd)
                u.SetForegroundWindow(hwnd)
                if joined:
                    u.AttachThreadInput(other, me, False)
                if u.GetForegroundWindow() != hwnd.value:
                    # Still refused: a tap of the Alt key lifts Windows'
                    # lock on changing the foreground window.
                    u.keybd_event(0x12, 0, 0, 0)
                    u.SetForegroundWindow(hwnd)
                    u.keybd_event(0x12, 0, 2, 0)
        except Exception:
            pass

    def _on_key_up(self, window, key, scancode):
        if key in (304, 303):
            self._shift_down = False
        elif key in (305, 306):
            self._ctrl_down = False
        return False

    def _text_input_focused(self) -> bool:
        if not self.root:
            return False
        return any(getattr(w, 'focus', False) for w in self.root.walk())

    def _on_key_down(self, window, key, scancode, codepoint, modifiers):
        """Keyboard nudge: arrows = XY jog by the step size (Shift = 10x);
        PgUp/PgDn = Z +/-10 um (Shift = 100 um). Also tracks Shift/Ctrl
        for mouse-wheel focus speed."""
        if key in (304, 303):
            self._shift_down = True
            return False
        if key in (305, 306):
            self._ctrl_down = True
            return False
        if self._text_input_focused():
            return False
        if key in (13, 271) and self.cal_active:
            self.cal_mark()         # Enter = confirm the calibration point
            return True
        mult = 10.0 if 'shift' in (modifiers or []) else 1.0
        s = self.xy_step_um * mult
        # The arrows move the view the way they point on the plate map.
        if key == 276:    self.jog_view(-1, 0, s)
        elif key == 275:  self.jog_view(1, 0, s)
        elif key == 273:  self.jog_view(0, 1, s)
        elif key == 274:  self.jog_view(0, -1, s)
        elif key == 280:  self.jog('Z', 10.0 * mult)
        elif key == 281:  self.jog('Z', -10.0 * mult)
        else:
            return False
        return True

    # --------------------------------------------------- hardware startup

    def _start_init_thread(self):
        threading.Thread(target=self._init_hardware, daemon=True).start()

    def _set_status(self, msg: str):
        Clock.schedule_once(lambda dt: setattr(self, 'status_msg', msg), 0)

    def _init_hardware(self):
        Clock.schedule_once(lambda dt: setattr(self, 'initializing', True), 0)
        self._set_status('Initializing camera...')
        try:
            import pyloncamera
            # Stock PylonCamera.__init__() auto-connects and starts grabbing.
            # A second connect() while open fails and leaves a dead handler,
            # so only retry when the auto-connect did not succeed.
            cam = pyloncamera.PylonCamera()
            if not getattr(cam, 'active', False):
                cam.connect()
            if getattr(cam, 'active', False):
                self.hw.camera = cam
                self.camera_connected = True
                try:
                    formats = [f for f in cam.get_supported_pixel_formats()
                               if f.startswith('Mono') and f[4:].isdigit()]
                    opts = sorted({f'{int(f[4:])}-bit' for f in formats},
                                  key=lambda o: -int(o.split('-')[0]))
                    cur_bits = int(''.join(c for c in cam.get_pixel_format()
                                           if c.isdigit()) or 8)
                    # The depth wanted (12 by default), else the most the
                    # camera has.
                    have = sorted(int(f[4:]) for f in formats)
                    want = int(self.bit_depth_wanted or 12)
                    if have and want not in have:
                        want = max(b for b in have if b <= max(want, have[0]))
                    if have and want != cur_bits:
                        try:
                            if cam.set_pixel_format(f'Mono{want}'):
                                cur_bits = want
                        except Exception:
                            pass
                    def _apply(dt, o=opts, b=cur_bits):
                        self.bit_depth_options = o or ['8-bit']
                        self.bit_depth = f'{b}-bit'
                    Clock.schedule_once(_apply, 0)
                    self.significant_bits = cur_bits
                except Exception:
                    pass
                Clock.schedule_once(lambda dt: self._refresh_camera_limits(), 0)
                # (a frame-rate cap left by a session that ended while the camera was
                # slowed between timepoints is taken off: the camera keeps it while powered)
                self.hw.set_idle_frame_rate(None)
                self._connect_conversion_gain()
                self._write_camera_report()
                self._check_camera_manual()
                self._set_status('Camera connected')
            else:
                self.last_cam_err = 'PylonCamera.connect() failed'
                self._set_status('Camera connection FAILED')
        except Exception as e:
            self.last_cam_err = str(e)
            self._set_status(f'Camera error: {e}')

        self._set_status('Initializing LED board...')
        try:
            import ledboard
            led = ledboard.LEDBoard()
            if not getattr(led, 'driver', False):
                led.connect()
            self.hw.led = led
            self.led_connected = bool(getattr(led, 'driver', False))
            if self.led_connected:
                # The firmware reset issued during connect() leaves a
                # partial line in the serial buffer, so the first command
                # gets a garbled response ('...mand not recognized').
                # Absorb it with a STATUS exchange before real commands.
                try:
                    led.exchange_command('STATUS')
                except Exception:
                    pass
            self.hw.leds_off()
        except Exception as e:
            self._set_status(f'LED board error: {e}')

        self._set_status('Initializing stage...')
        try:
            import motorboard
            stg = motorboard.MotorBoard()
            if not getattr(stg, 'driver', False):
                stg.connect()
            self.hw.stage = stg
            self.stage_connected = bool(getattr(stg, 'driver', False))
            # Only for the real motor board, never a simulated stage.
            if self.stage_connected and                     type(stg).__module__ == 'motorboard':
                self._start_park_guard()
        except Exception as e:
            self._set_status(f'Stage error: {e}')

        # Startup calibration: objective fully lowered, XY homed against the
        # limit switches (firmware measures travel), then stage centered.
        if self.stage_connected:
            homed = self.hw.home_and_center(status_cb=self._set_status)
            # Then up to where this lens was last roughly in focus.
            z = self.lens_work_z.get(self.objective_name)
            if homed and self.work_at_start_on and z is not None:
                self._set_status(f'Raising {self.objective_name} to its work '
                                 f'position (z = {z:.0f} um)...')
                self.hw.move_z(float(z))
                self._set_status(f'Ready: {self.objective_name} at its work '
                                 f'position (z = {z:.0f} um). Use Coarse AF '
                                 f'to find focus.')
        else:
            self._set_status('Ready (no stage)')
        # A stored image calibration that is not the selected objective's
        # means the wrong objective is selected (or the lens was changed).
        hint = self._lens_hint()
        if hint:
            self._set_status(hint.strip())
        Clock.schedule_once(lambda dt: setattr(self, 'initializing', False), 0)

    def _start_park_guard(self):
        """Start the separate process that parks the stage (objective
        down, then stage centered) if this application ever ends without
        doing so itself: a crash, or a frozen window that gets killed."""
        if getattr(self, '_park_guard', None) is not None:
            return
        try:
            import subprocess
            here = os.path.dirname(os.path.abspath(__file__))
            os.makedirs(LOGS_DIR, exist_ok=True)
            try:
                os.remove(PARKED_FLAG)
            except OSError:
                pass
            flags = 0
            if os.name == 'nt':
                # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP: it must
                # outlive this process and its console window, and show no
                # window of its own. (Not DETACHED_PROCESS: the .venv
                # python.exe starts the real interpreter as a child, and
                # Windows opens a new console window for a console program
                # whose parent has none.)
                flags = 0x08000000 | 0x00000200
            self._park_guard = subprocess.Popen(
                [sys.executable, os.path.join(here, 'park_guard.py'),
                 str(os.getpid()), PARKED_FLAG,
                 os.path.join(LOGS_DIR, 'park_guard.log')],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, close_fds=True,
                creationflags=flags, cwd=here)
        except Exception as e:
            print(f'[LumaViewPro] park guard NOT started: {e}', flush=True)

    # ------------------------------------------------- live view pipeline

    def update_live_feed(self, dt: float):
        cam = self.hw.camera
        if cam is None or not getattr(cam, 'active', False):
            return
        # While a job (protocol, scan, autofocus) runs, its thread is the
        # only one that talks to the camera: two threads in the camera
        # driver at once can crash it. The window shows the frame that
        # thread took last (cam.array).
        if not self.worker_busy:
            try:
                cam.grab()   # non-blocking: refresh cam.array from the grab loop
            except Exception as e:
                self.last_cam_err = f'grab err: {e}'
        # Live off: the last image taken with the light on stays on screen
        # (the camera keeps running, but its dark frames are not shown).
        # A job's frames and the acquisition review are shown as before.
        if self.live_channel == 'OFF' and not self.worker_busy \
                and not self.acq_review_on and self.latest_frame is not None:
            return
        arr = getattr(cam, 'array', None)
        if not isinstance(arr, np.ndarray) or arr.size == 0:
            return
        frame = arr
        ch = self.live_channel if self.live_channel in CHANNELS else \
            (self.hw.active_channel or 'BF')
        # Shown as it is taken: with the binning of the channel that is
        # lit (the imaged colours share one, the Autofocus channel has
        # its own).
        live_bin = self.hw.soft_bin
        if live_bin > 1:
            frame = acq.bin_sum(frame, live_bin, self.hw.soft_bin_top)
        # As the camera gave it: what saturation is judged on, whatever
        # correction is shown (a correction pulls a saturated bright spot
        # below full scale).
        raw = frame
        self.latest_raw = frame            # before any live correction
        self.flat_keep_raw(frame, ch)
        # The live shading correction chosen in SHADING CORRECTION (off,
        # reference or automatic); where that does nothing, each frame
        # flattened from itself when that is on (SHADING / FIELD
        # FLATTENING). Never both.
        corrected = self._live_correct(frame, ch)
        frame = corrected if corrected is not frame \
            else self.flat_live_frame(frame, ch)
        self._live_bin = live_bin
        self.latest_frame = frame
        self.frame_count += 1
        now = time.time()
        if now - self.last_log_time >= 5.0:
            self.last_log_time = now
            print(f'[CAM STREAM] Frame #{self.frame_count}: shape={frame.shape}, '
                  f'dtype={frame.dtype}, min={frame.min()}, max={frame.max()}, '
                  f'mean={frame.mean():.1f}', flush=True)
        if self.frame_count % 15 == 0:
            sat = acq.saturated_fraction(raw, self.significant_bits) * 100.0
            self.sat_pct = sat
            full = acq.saturation_level(self.significant_bits)
            self.frame_stats = (f'Live #{self.frame_count}  {frame.shape[1]}x'
                                f'{frame.shape[0]}  {self.significant_bits}-bit  '
                                f'min {raw.min()}  max {raw.max()}/{full}  '
                                f'mean {frame.mean():.1f}  '
                                f'SAT {sat:.2f}%{self.camera_auto_warning}')
        viewport = self.root.ids.get('main_camera_viewport') if self.root else None
        if viewport:
            # The last acquisition as one image, until Live is pressed.
            if self.acq_review_on and self._review is not None \
                    and not self.worker_busy:
                if self._review_dirty:
                    self._review_dirty = False
                    self._roi_box = None
                    viewport.roi_region = None
                    viewport.roi_view = (0.0, 0.0, 1.0, 1.0)
                    # Shown as the live image is: the same brightness.
                    self._review_shown, self._review_rect = \
                        multi_acquire.view_of(self._review, self._review_centre,
                                              self._review_zoom)
                    viewport.autoscale = self.autoscale_on
                    viewport.update_frame_texture(
                        self._review_shown,
                        significant_bits=self.significant_bits,
                        tint=CHANNEL_LUTS.get(self.acq_review_colour,
                                              (1.0, 1.0, 1.0)))
                return
            # During a tile scan show the growing mosaic instead of live frames.
            if self.worker_busy and self._mosaic is not None:
                viewport.autoscale = False
                viewport.update_frame_texture(self._mosaic, significant_bits=8)
                return
            tint = CHANNEL_LUTS.get(ch, (1.0, 1.0, 1.0))
            viewport.autoscale = self.autoscale_on
            frame_full = frame
            frame, self._roi_box, viewport.roi_view = self._roi_shown(frame)
            viewport.roi_region = self.roi_region
            box = self._roi_box
            viewport.update_frame_texture(
                frame, tint=tint, significant_bits=self.significant_bits,
                clip_level=(acq.saturation_level(self.significant_bits)
                            if self.clip_overlay_on else None),
                # Red where the CAMERA saturated, not the corrected frame.
                clip_source=raw if box is None else raw[box[1]:box[3],
                                                        box[0]:box[2]])
            # The plate map draws the same texture: repaint it too.
            plate = self.root.ids.get('plate_map')
            if plate is not None and plate.live_texture is not None:
                plate.canvas.ask_update()
            self._preview_when_resting(frame_full, ch)

    def _position_poller(self):
        while True:
            time.sleep(0.5)
            if not self.stage_connected:
                continue
            try:
                x, y, z = self.hw.get_pos()
            except Exception:
                continue
            def _apply(dt, x=x, y=y, z=z):
                self.stage_x_um, self.stage_y_um, self.stage_z_um = x, y, z
                self.stage_coord_str = (f'X {x / 1000:.3f}  Y {y / 1000:.3f}  '
                                        f'Z {z / 1000:.3f} mm')
                self._update_plate_marker()
                self._sync_z_slider(z)
            Clock.schedule_once(_apply, 0)

    def _update_plate_marker(self):
        plate = self.root.ids.get('plate_map') if self.root else None
        if plate is None:
            return
        rel = self.stage_to_plate_rel(self.stage_x_um, self.stage_y_um)
        if rel is None:
            return
        viewport = self.root.ids.get('main_camera_viewport')
        corners = self._live_image_corners_rel()
        plate.set_live_image(viewport.texture if viewport and corners
                             else None, corners)
        # The crosshair marks the middle of the whole field (where the
        # stage is), also while the image is cut to a region.
        full = None
        f = self.latest_frame
        if f is not None:
            h, w = f.shape[:2]
            full = self._image_corners_rel(self.stage_x_um, self.stage_y_um,
                                           w, h, live=True)
        plate.set_field_corners(full)
        plate.set_marker_plate_mm(rel[0], rel[1])

    def _live_image_corners_rel(self):
        """Where the corners of the live image (top-left, top-right,
        bottom-right, bottom-left) are on the plate, in mm from the A1
        center; None when there is no live image to place.

        With the image motion calibrated, each corner is placed where the
        stage would have to be to bring it to the center, so the image is
        drawn with its real orientation and scale. Without it, the image
        is drawn upright at the scale given by the objective."""
        f = self.latest_frame
        if f is None or (self.worker_busy and self._mosaic is not None) \
                or self.acq_review_on:
            return None
        # No light on (all channels off, or the end of a scan): the frame
        # is black, and would cover the preview left on the map there.
        if self.hw.active_channel is None:
            return None
        h, w = f.shape[:2]
        return self._image_corners_rel(self.stage_x_um, self.stage_y_um,
                                       w, h, live=True, box=self._roi_box)

    def _image_corners_rel(self, x_um: float, y_um: float, w: int, h: int,
                           live: bool = False, box=None):
        """Plate position (mm from the A1 center) of the corners of a
        ``w`` x ``h`` pixel image taken with the stage at (x_um, y_um);
        with ``box`` (x0, y0, x1, y1 in its pixels) of that part of it."""
        x0, y0, x1, y1 = box if box else (0, 0, w, h)
        px = ((x0 - w / 2.0, y0 - h / 2.0), (x1 - w / 2.0, y0 - h / 2.0),
              (x1 - w / 2.0, y1 - h / 2.0), (x0 - w / 2.0, y1 - h / 2.0))
        inv = None
        A = self._img_cal_matrix(live)
        if A is not None:
            try:
                inv = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                inv = None
        out = []
        if inv is not None:
            for p in px:
                s = -(inv @ np.asarray(p))
                rel = self.stage_to_plate_rel(x_um + float(s[0]),
                                              y_um + float(s[1]))
                if rel is None:
                    return None
                out.append(rel)
            return out
        c = self.stage_to_plate_rel(x_um, y_um)
        if c is None:
            return None
        mm_per_px = self.base_um_per_px * (
            self._bin_now() if live else
            acq.imaging_binning(self.channel_settings)) / 1000.0
        return [(c[0] + p[0] * mm_per_px, c[1] + p[1] * mm_per_px)
                for p in px]

    # ------------------------------------- previews left on the plate map

    PREVIEW_PX = 192          # longer side of a preview left on the map
    PREVIEW_REST_S = 2.0      # live view at rest this long leaves one

    def _preview_rgb(self, frame, ch: str):
        """Small display copy of a frame in its channel colour (uint8,
        h x w x 3), scaled like the live display. Thread safe."""
        if frame is None or frame.ndim != 2 or frame.size == 0:
            return None
        h, w = frame.shape[:2]
        f = max(max(w, h) // self.PREVIEW_PX, 1)
        small = frame[::f, ::f]
        if self.autoscale_on:
            lo, hi = float(small.min()), float(small.max())
            g = ((small.astype(np.float32) - lo) * (255.0 / (hi - lo))
                 if hi > lo else np.zeros(small.shape, np.float32))
        else:
            g = small.astype(np.float32) / float(
                2 ** max(self.significant_bits - 8, 0))
        g = np.clip(g, 0, 255)
        tint = CHANNEL_LUTS.get(ch, (1.0, 1.0, 1.0))
        return np.stack([(g * t).astype(np.uint8) for t in tint[:3]],
                        axis=-1)

    def leave_preview(self, ch: str, frame, x_um: float, y_um: float):
        """Leave (or renew) the preview of an image at the stage position
        it was taken at. May be called from the acquisition thread."""
        try:
            rgb = self._preview_rgb(frame, ch)
        except Exception:
            return
        if rgb is None:
            return
        h, w = frame.shape[:2]

        def _add(dt):
            plate = self._plate_map()
            if plate is None or self.no_plate_on:
                return
            corners = self._image_corners_rel(x_um, y_um, w, h)
            if corners:
                plate.add_snapshot(rgb, corners)
        Clock.schedule_once(_add, 0)

    def clear_map_previews(self):
        plate = self._plate_map()
        if plate is not None:
            plate.clear_snapshots()

    def _preview_when_resting(self, frame, ch: str):
        """Called for every live frame: once the stage has been still
        with the light on for PREVIEW_REST_S, the frame stays on the map
        (again after each further move or refocus)."""
        if self.worker_busy or ch not in CHANNELS or \
                self.live_channel not in CHANNELS:
            self._rest = None
            return
        key = (round(self.stage_x_um), round(self.stage_y_um),
               round(self.stage_z_um), ch)
        now = time.time()
        rest = getattr(self, '_rest', None)
        if rest is None or rest['key'] != key:
            self._rest = {'key': key, 'since': now, 'done': False}
        elif not rest['done'] and now - rest['since'] >= self.PREVIEW_REST_S:
            rest['done'] = True
            self.leave_preview(ch, frame, self.stage_x_um, self.stage_y_um)

    def open_data_viewer(self, folder=None):
        """The data viewer (data_viewer_ui): runs, tile scans and
        recordings, wells stitched and laid out on the plate,
        post-processing. Without a folder it asks for one."""
        import data_viewer_ui
        data_viewer_ui.open_data_viewer(self, folder)

    def _plate_map(self):
        return self.root.ids.get('plate_map') if self.root else None

    def set_map_big(self, big: bool):
        """Show the plate map in the image area (large) or in its panel.
        Large, the camera view makes way for it: the live image is drawn
        on the map at its real place, size and channel colour."""
        ids = self.root.ids if self.root else {}
        plate, home = ids.get('plate_map'), ids.get('plate_map_home')
        holder, viewport = ids.get('big_map_holder'), \
            ids.get('main_camera_viewport')
        if None in (plate, home, holder, viewport) or \
                bool(big) == self.map_big:
            return
        plate = getattr(plate, '__self__', plate)   # keep it alive unparented
        if plate.parent is not None:
            plate.parent.remove_widget(plate)
        if big:
            viewport.size_hint_x, viewport.width = None, 0
            viewport.opacity = 0
            holder.size_hint_x = 1
            holder.add_widget(plate)
            # Zooming in then goes to the image, and the view stays with
            # it as the stage moves (a right-drag pan releases it).
            plate.follow_stage = True
        else:
            holder.size_hint_x, holder.width = None, 0
            viewport.size_hint_x = 1
            viewport.opacity = 1
            home.add_widget(plate)
        plate.wheel_focus = bool(big)
        self.map_big = bool(big)
        # The same plate point stays in the middle at the new size.
        Clock.schedule_once(lambda dt: (plate.redraw(),
                                        self._update_plate_marker()), 0)

    def toggle_map_flip(self):
        """Mirror the plate map left to right (the picture only), and
        remember the choice for this user."""
        self.map_flip_x = not self.map_flip_x
        self._persist()
        self._set_status('Plate map: column 1 on the '
                         + ('right (mirrored)' if self.map_flip_x else 'left'))

    def plate_zoom(self, what: str):
        """Zoom buttons under the plate map: in, out, fit, stage."""
        plate = self._plate_map()
        if plate is None:
            return
        if what == 'in':
            plate.zoom_by(1.5)
        elif what == 'out':
            plate.zoom_by(1.0 / 1.5)
        elif what == 'fit':
            plate.zoom_fit()
        elif what == 'stage':
            plate.follow_stage = True
            plate.zoom_to_stage()

    # -------------------------------------------- plate <-> stage transform

    def _fix_old_a1_anchor(self):
        """A "Set A1 = here" anchor saved while the plate was taken to lie
        the other way round was at the last well of the last row: move it
        to where A1 really is (once, after the labware is known)."""
        old = getattr(self, '_a1_was_last_well', None)
        self._a1_was_last_well = None
        if not old or not self.a1_stage_um:
            return
        lw = self.current_labware
        self.a1_stage_um = (
            self.a1_stage_um[0] + old[0] * (lw.cols - 1) * lw.spacing_x_mm * 1000.0,
            self.a1_stage_um[1] + old[1] * (lw.rows - 1) * lw.spacing_y_mm * 1000.0)
        self._plate_turned_note = True

    def plate_axes(self) -> tuple[float, float]:
        """The signs of the stage move toward the last column and toward
        the last row: from the plate calibration when there is one, else
        the directions set."""
        if self.plate_cal is not None and self.plate_cal.matrix is not None:
            M = self.plate_cal.matrix
            return (1.0 if M[0][0] >= 0 else -1.0,
                    1.0 if M[1][1] >= 0 else -1.0)
        return (1.0 if self.plate_sign_x >= 0 else -1.0,
                1.0 if self.plate_sign_y >= 0 else -1.0)

    def _refresh_view_turned(self, *_):
        """Whether the camera view is drawn turned by 180 degrees, so that
        right and up in it are right and up on the plate map: from the
        measured image motion (else the camera's usual directions) and the
        plate's directions."""
        if getattr(self, '_plate_turned_note', False) and self.root:
            self._plate_turned_note = False
            self._set_status(
                'PLATE ORIENTATION CORRECTED: A1 is at the far corner of the '
                'stage (it used to land on the last well). The saved plate '
                'calibration was turned to match; positions and protocols '
                'saved before are at the wells they were taken at, under '
                'their old names: generate them again.')
            self._persist()
        try:
            A = self._img_cal_matrix(True)
        except Exception:
            A = None
        image = acq.IMAGE_AXES if A is None else (
            1.0 if A[0][0] >= 0 else -1.0, 1.0 if A[1][1] >= 0 else -1.0)
        turned = acq.view_turned(image, self.plate_axes())
        if self.map_flip_x:
            turned = False      # a mirrored map: no turn makes them agree
        if turned != self.view_turned:
            self.view_turned = turned

    def jog_view(self, right: int, up: int, um: float | None = None):
        """Jog the way the arrows point ON THE PLATE MAP (and in the camera
        view, which is drawn the same way round): right is toward the last
        column, up toward row A, whatever way the stage's own axes run."""
        if not self.stage_connected:
            return
        step = float(self.xy_step_um if um is None else um)
        sx, sy = self.plate_axes()
        if self.map_flip_x:
            right = -right
        dx = right * sx * step          # toward the last column
        dy = -up * sy * step            # up = toward the first row
        if dx and dy:
            self.jog_xy(dx, dy)
        elif dx:
            self.jog('X', dx)
        elif dy:
            self.jog('Y', dy)

    def _default_a1_stage(self) -> tuple[float, float]:
        """Approximate A1 position assuming the plate is centered on the
        stage (X 120 mm, Y 80 mm travel) - used for the FOV marker before
        any calibration has been done.

        A1 is on the side of the center the plate axes point away from:
        with an axis inverted (stage +X toward column 1, as on the
        Lumascope) it is on the other side. Assuming the uninverted side
        drew the plate turned 180 degrees (A1 where D6 is on a 24-well
        plate) although every move went the right way."""
        lw = self.current_labware
        return (60000.0 - self.plate_sign_x
                * (lw.plate_length_mm / 2.0 - lw.a1_offset_x_mm) * 1000.0,
                40000.0 - self.plate_sign_y
                * (lw.plate_width_mm / 2.0 - lw.a1_offset_y_mm) * 1000.0)

    def plate_rel_to_stage(self, rel_x_mm: float,
                           rel_y_mm: float) -> tuple[float, float] | None:
        """Plate position relative to the A1 center (mm) -> stage um.

        Uses the full plate calibration (rotation-aware affine) when solved,
        else the quick 'Set A1 = here' anchor with the flip signs, else an
        approximate plate-centered-on-stage assumption."""
        if self.plate_cal is not None and self.plate_cal.matrix is not None:
            lw = self.current_labware
            return self.plate_cal.plate_mm_to_stage_um(
                lw.a1_offset_x_mm + rel_x_mm, lw.a1_offset_y_mm + rel_y_mm)
        a1 = self.a1_stage_um or self._default_a1_stage()
        return (a1[0] + rel_x_mm * 1000.0 * self.plate_sign_x,
                a1[1] + rel_y_mm * 1000.0 * self.plate_sign_y)

    def stage_to_plate_rel(self, x_um: float,
                           y_um: float) -> tuple[float, float] | None:
        if self.plate_cal is not None and self.plate_cal.matrix is not None:
            p = self.plate_cal.stage_um_to_plate_mm(x_um, y_um)
            if p is None:
                return None
            lw = self.current_labware
            return (p[0] - lw.a1_offset_x_mm, p[1] - lw.a1_offset_y_mm)
        a1 = self.a1_stage_um or self._default_a1_stage()
        return ((x_um - a1[0]) * self.plate_sign_x / 1000.0,
                (y_um - a1[1]) * self.plate_sign_y / 1000.0)

    # ----------------------------------------------------- labware library

    def select_labware(self, name: str, force: bool = False):
        lw = self.labware_lib.get(name)
        if lw is None:
            return
        if not force and lw is self.current_labware and \
                self.labware_name == lw.name:
            return   # spinner echo of the current selection
        self.current_labware = lw
        self.labware_name = lw.name
        plate = self.root.ids.get('plate_map') if self.root else None
        if plate:
            plate.set_labware(lw)
        # A calibration belongs to a specific labware/mounting.
        if self.plate_cal is not None and \
                getattr(self.plate_cal.labware, 'name', '') != lw.name:
            self.plate_cal = None
            self._refresh_cal_info()
        self._refresh_positions()
        self._persist()

    def duplicate_labware(self):
        dup = self.labware_lib.duplicate(self.labware_name)
        if dup is None:
            return
        self.labware_options = self.labware_lib.names()
        self.select_labware(dup.name)
        self._set_status(f'Created "{dup.name}" - use Edit to modify it')

    def delete_labware(self):
        name = self.labware_name
        lw = self.labware_lib.get(name)
        if lw is None or lw.builtin:
            self._set_status('Built-in labware cannot be deleted')
            return
        from kivy.uix.button import Button
        box = BoxLayout(orientation='vertical', spacing=6, padding=6)
        box.add_widget(Label(text=f'Delete custom labware\n"{name}"?',
                             halign='center'))
        btns = BoxLayout(size_hint_y=None, height='36dp', spacing=6)
        yes, no = Button(text='Delete'), Button(text='Cancel')
        btns.add_widget(yes)
        btns.add_widget(no)
        box.add_widget(btns)
        popup = Popup(title='Delete labware', content=box,
                      size_hint=(None, None), size=('320dp', '160dp'))

        def _do(*_):
            popup.dismiss()
            self.labware_lib.delete(name)
            self.labware_options = self.labware_lib.names()
            self.select_labware('96-well plate')
            self._set_status(f'Deleted "{name}"')

        yes.bind(on_press=_do)
        no.bind(on_press=popup.dismiss)
        popup.open()

    def new_labware(self):
        """Design a new labware from scratch (SBS footprint defaults)."""
        blank = labware_defs.LabwareDef(
            name=self.labware_lib.unique_name('My labware'),
            rows=8, cols=12, spacing_x_mm=9.0, spacing_y_mm=9.0,
            well_size_x_mm=6.4, well_size_y_mm=6.4, shape='round')
        self.open_labware_editor(blank, is_new=True)

    def open_labware_editor(self, src=None, is_new: bool = False):
        """Labware designer with a live preview. Editing a built-in saves a
        new custom copy; editing a custom updates (or renames) it."""
        from kivy.uix.gridlayout import GridLayout
        from kivy.uix.textinput import TextInput
        from kivy.uix.button import Button
        from kivy.uix.spinner import Spinner

        if src is None:
            src = self.current_labware
        # The custom being edited (may be renamed); None = save as new.
        replacing = None if (is_new or src.builtin) else src.name
        if src.builtin and not is_new:
            suggested = self.labware_lib.unique_name(f'{src.name} (custom)')
        else:
            suggested = src.name

        grid = GridLayout(cols=2, spacing=4, size_hint_y=None,
                          row_default_height='28dp', row_force_default=True)
        grid.bind(minimum_height=grid.setter('height'))
        fields = {}
        spec = [
            ('name', 'Name', suggested),
            ('rows', 'Rows', src.rows),
            ('cols', 'Columns', src.cols),
            ('spacing_x_mm', 'Spacing X (mm)', src.spacing_x_mm),
            ('spacing_y_mm', 'Spacing Y (mm)', src.spacing_y_mm),
            ('well_size_x_mm', 'Well size X (mm)', src.well_size_x_mm),
            ('well_size_y_mm', 'Well size Y (mm)', src.well_size_y_mm),
            ('a1_offset_x_mm', 'A1 centre from left (mm)', src.a1_offset_x_mm),
            ('a1_offset_y_mm', 'A1 centre from top (mm)', src.a1_offset_y_mm),
            ('plate_length_mm', 'Plate length X (mm)', src.plate_length_mm),
            ('plate_width_mm', 'Plate width Y (mm)', src.plate_width_mm),
        ]
        for key, label, value in spec:
            grid.add_widget(Label(text=label, font_size='12sp'))
            txt = f'{value:g}' if isinstance(value, float) else str(value)
            ti = TextInput(text=txt, multiline=False, write_tab=False,
                           font_size='12sp')
            grid.add_widget(ti)
            fields[key] = ti
        grid.add_widget(Label(text='Well shape', font_size='12sp'))
        shape_spin = Spinner(text=src.shape, values=['round', 'square'],
                             font_size='12sp')
        grid.add_widget(shape_spin)

        preview = plate_navigator.WellPlateMapWidget(size_hint_y=None,
                                                     height='200dp')
        info = Label(text='', font_size='11sp', size_hint_y=None,
                     height='44dp', halign='left', valign='top')
        info.bind(size=lambda w, s: setattr(w, 'text_size', s))

        box = BoxLayout(orientation='vertical', spacing=6, padding=6)
        box.add_widget(preview)
        box.add_widget(grid)
        box.add_widget(info)
        btns = BoxLayout(size_hint_y=None, height='36dp', spacing=6)
        center_btn = Button(text='Centre grid on plate')
        save_btn = Button(text='Save')
        cancel_btn = Button(text='Cancel')
        for b in (center_btn, save_btn, cancel_btn):
            btns.add_widget(b)
        box.add_widget(btns)
        if is_new:
            title = 'New labware'
        elif src.builtin:
            title = f'Labware designer - new copy of {src.name}'
        else:
            title = f'Labware designer - {src.name}'
        popup = Popup(title=title, content=box, size_hint=(None, None),
                      size=('460dp', '720dp'))
        red, amber, green = (1.0, 0.45, 0.35, 1), (1.0, 0.8, 0.3, 1), \
            (0.6, 0.9, 0.6, 1)

        def _read():
            """Current design from the fields, or (None, error text)."""
            try:
                vals = {k: fields[k].text.strip() for k, _, _ in spec}
                d = labware_defs.LabwareDef(
                    name=vals['name'],
                    rows=int(float(vals['rows'])),
                    cols=int(float(vals['cols'])),
                    shape=shape_spin.text,
                    **{k: float(vals[k]) for k, _, _ in spec
                       if k.endswith('_mm')})
            except ValueError:
                return None, 'A field does not contain a valid number'
            return d, None

        def _problems(d):
            errors, warnings = labware_defs.validate_labware(d)
            name_err = self.labware_lib.check_name(d.name, replacing)
            if name_err:
                errors = [name_err] + [e for e in errors
                                       if e != 'Name is empty']
            return errors, warnings

        def _refresh(*_):
            d, err = _read()
            if d is None:
                info.text, info.color = err, red
                save_btn.disabled = True
                return
            errors, warnings = _problems(d)
            geometry_ok = not [e for e in errors if 'name' not in e.lower()
                               and 'design' not in e]
            if geometry_ok:
                preview.set_labware(d)
            save_btn.disabled = bool(errors)
            if errors:
                info.text, info.color = 'Cannot save: ' + '; '.join(errors), red
            elif warnings:
                info.text, info.color = 'Note: ' + '; '.join(warnings), amber
            else:
                info.text = (f'{d.rows} x {d.cols} = {d.rows * d.cols} '
                             f'{d.shape} wells. Preview: plate seen from '
                             f'above, A1 top-left.')
                info.color = green

        def _center(*_):
            d, err = _read()
            if d is None:
                info.text, info.color = err, red
                return
            ax, ay = labware_defs.centered_a1_offsets(
                d.rows, d.cols, d.spacing_x_mm, d.spacing_y_mm,
                d.plate_length_mm, d.plate_width_mm)
            fields['a1_offset_x_mm'].text = f'{ax:.3f}'.rstrip('0').rstrip('.')
            fields['a1_offset_y_mm'].text = f'{ay:.3f}'.rstrip('0').rstrip('.')

        def _save(*_):
            d, _err = _read()
            if d is None or _problems(d)[0]:
                _refresh()
                return
            self.labware_lib.save(d, replacing=replacing)
            self.labware_options = self.labware_lib.names()
            self.select_labware(d.name, force=True)
            popup.dismiss()
            self._set_status(f'Saved labware "{d.name}"')

        for ti in fields.values():
            ti.bind(text=_refresh)
        shape_spin.bind(text=_refresh)
        center_btn.bind(on_press=_center)
        save_btn.bind(on_press=_save)
        cancel_btn.bind(on_press=popup.dismiss)
        _refresh()
        popup.open()

    # ----------------------------------------------- plate calibration wizard

    def cal_start(self):
        """Begin the guided LAS X-style plate calibration."""
        if not self.stage_connected:
            self._set_status('Calibration needs the stage')
            return
        self.cal_wizard = PlateCalibration(self.current_labware)
        self._cal_rejected = {}
        self.cal_active = True
        self._cal_log(f'--- start, labware {self.current_labware.name}')
        self._set_status('Calibration: drive the FOV center to the marked '
                         'position, then press CONFIRM THIS POINT (or Enter)')
        # Show the well being calibrated, with the live image on it, and
        # keep the stage position in the middle as it moves between rims.
        plate = self._plate_map()
        if plate is not None and plate.marker_plate_mm is not None:
            plate.follow_stage = True
            plate.zoom_to_span(plate.marker_plate_mm,
                               max(plate._well_size()) * 1.6)
        self._cal_show_current(move=True)

    def _cal_show_current(self, move: bool = True):
        wiz = self.cal_wizard
        if wiz is None:
            return
        t = wiz.current
        n = len(wiz.targets)
        done = '  - CONFIRMED' if t.marked_stage_um is not None else ''
        self.cal_label = f'Point {wiz.index + 1} of {n}: {t.label}{done}'
        self.cal_progress = self._cal_progress_text()
        plate = self.root.ids.get('plate_map') if self.root else None
        if plate:
            plate.set_target_plate_mm(t.plate_mm)
        if move:
            # Drive to where the target is expected: from the marks made
            # so far, else the previous calibration / A1 anchor, else the
            # plate-centered-on-the-stage assumption.
            est = wiz.estimate_stage_for(
                t, self.plate_rel_to_stage,
                (self.plate_sign_x, self.plate_sign_y))
            if est is None:
                return
            if not acq.in_stage_bounds(*est):
                self._set_status(f'{t.label}: expected position is outside '
                                 f'the stage travel - jog there by hand')
                return
            self._bg(self.hw.move_xy, est[0], est[1])

    def _cal_missing(self) -> list[int]:
        wiz = self.cal_wizard
        return [] if wiz is None else [
            i for i, t in enumerate(wiz.targets) if t.marked_stage_um is None]

    def _cal_progress_text(self) -> str:
        wiz = self.cal_wizard
        if wiz is None:
            return ''
        missing = self._cal_missing()
        n = len(wiz.targets)
        text = f'{n - len(missing)} of {n} points confirmed.'
        if missing:
            text += ' Still to confirm: ' + ', '.join(
                wiz.targets[i].label for i in missing) + '.'
        return text

    def _cal_goto_missing(self, why: str) -> bool:
        """Go to the first point that has not been confirmed; False when
        every point is confirmed."""
        wiz = self.cal_wizard
        missing = self._cal_missing()
        if wiz is None or not missing:
            return False
        wiz.index = missing[0]
        self._cal_show_current(move=True)
        self._set_status(
            f'{why}{len(missing)} point{"s" if len(missing) != 1 else ""} '
            f'not confirmed yet - going to {wiz.current.label}. Center the '
            f'rim, then press CONFIRM THIS POINT (or Enter).')
        return True

    def cal_mark(self):
        """Confirm the shown target: record where the stage is now, then
        go on to the next one."""
        wiz = self.cal_wizard
        if wiz is None:
            return
        if not self.hw.xy_settled() and \
                getattr(self, '_cal_moving_warned', None) != wiz.index:
            # Ask once per point; a second press confirms regardless, so
            # a stage that never reports "arrived" cannot block the user.
            self._cal_moving_warned = wiz.index
            self._cal_log(f'confirm pressed at {wiz.current.label} while '
                          f'the stage reported moving - asked to repeat')
            self._set_status('The stage reports it is still moving. Wait '
                             'for it to stop, then press CONFIRM again.')
            return
        self._cal_moving_warned = None
        # Read the stage itself: the displayed position is refreshed only
        # twice a second and may lag a jog made just before the press.
        now = self.hw.get_pos_now()
        x, y = (now[0], now[1]) if now is not None else \
            (self.stage_x_um, self.stage_y_um)
        wiz.mark_current(x, y)
        self._cal_log(f'marked {wiz.current.label} at ({x:.0f}, {y:.0f})')
        self._set_status(f'Confirmed {wiz.current.label}')
        if all(t.marked_stage_um is not None for t in wiz.targets[:4]) \
                and wiz.matrix is None:
            # All four A1 edges marked: provisional solve enables
            # auto-driving to the two long-range targets.
            wiz.provisional_solve()
        if wiz.complete:
            self.cal_finish()
            return
        if wiz.next():
            self._cal_show_current(move=True)
            return
        # Last target marked but an earlier one was stepped over: go back
        # to it instead of leaving the calibration silently unfinished.
        self._cal_goto_missing('')

    def cal_next(self):
        """Skip to the next point WITHOUT confirming the current one."""
        wiz = self.cal_wizard
        if wiz is None:
            return
        t = wiz.current
        skipped = t.marked_stage_um is None
        self._cal_log(f'skip pressed at {t.label} '
                      f'({"not confirmed" if skipped else "confirmed"})')
        if wiz.next():
            self._cal_show_current(move=True)
            if skipped:
                self._set_status(
                    f'{t.label} was skipped, NOT confirmed. A point only '
                    f'counts when you press CONFIRM THIS POINT (or Enter).')
        elif not self._cal_goto_missing('That was the last point. '):
            self.cal_finish()

    def cal_prev(self):
        if self.cal_wizard and self.cal_wizard.prev():
            self._cal_log(f'back to {self.cal_wizard.current.label}')
            self._cal_show_current(move=True)

    def cal_cancel(self):
        self.cal_wizard = None
        self.cal_active = False
        self.cal_label = ''
        self.cal_progress = ''
        self._cal_log('canceled')
        plate = self.root.ids.get('plate_map') if self.root else None
        if plate:
            plate.set_target_plate_mm(None)
            plate.zoom_fit()
        self._set_status('Calibration canceled')

    def cal_finish(self):
        wiz = self.cal_wizard
        if wiz is None:
            return
        if not wiz.complete:
            self._cal_log('finish pressed with points missing')
            self._cal_goto_missing('Cannot finish: ')
            return
        try:
            solved = wiz.solve()
        except Exception as e:
            self._cal_log(f'solve raised {type(e).__name__}: {e}')
            solved = False
        if not solved:
            self._cal_log('solve FAILED, marks: ' + str(
                [t.marked_stage_um for t in wiz.targets]))
            self._set_status('Calibration solve FAILED - two marks may be '
                             'at the same place. Use Previous to re-mark.')
            return
        problems = wiz.scale_problems()
        if problems:
            idx, text = problems[0]
            mark = wiz.targets[idx].marked_stage_um
            before = getattr(self, '_cal_rejected', {}).get(idx)
            if before is not None and math.hypot(
                    mark[0] - before[0], mark[1] - before[1]) < 300.0:
                self._cal_log(f'accepted on the second confirmation: {text}')
            else:
                # A plate cannot be stretched: this mark is on another
                # well (or the definition is for another plate). Take the
                # mark back and drive to where the well should be.
                self._cal_rejected = {idx: mark}
                label = wiz.targets[idx].label
                wiz.targets[idx].marked_stage_um = None
                wiz.matrix = None
                wiz.provisional_solve()
                wiz.index = idx
                self._cal_log(f'NOT ACCEPTED: {text}')
                self._cal_show_current(move=True)
                self._set_status(f'Calibration NOT accepted: {text}. '
                                 f'Confirm {label} again.')
                self._info_popup(
                    'Calibration NOT accepted',
                    f'{text}.\n\nThe stage is going to where {label} '
                    f'should be. Bring that rim to the image center and '
                    f'confirm it again.\n\n(If this plate really is spaced '
                    f'like that, confirm at the same place a second time '
                    f'to accept it.)')
                return
        # Positions, the AF point and the focus points belong to the
        # plate: carry them over to where the plate is now.
        anchored = self._plate_anchored_snapshot()
        self.plate_cal = wiz
        self._plate_anchored_restore(anchored)
        self.cal_wizard = None
        self.cal_active = False
        self.cal_label = 'CALIBRATION COMPLETE'
        self.cal_progress = 'All 6 points confirmed.'
        plate = self.root.ids.get('plate_map') if self.root else None
        if plate:
            plate.set_target_plate_mm(None)
            plate.zoom_fit()
            # Previews were placed with the old plate position.
            plate.clear_snapshots()
        self._refresh_cal_info()
        self._cal_log('complete: ' + self.cal_info)
        self._set_status('Plate calibrated: ' + self.cal_info)
        self._persist()
        self._update_plate_marker()
        # Positions and selected wells are drawn through the calibration.
        self._refresh_positions()
        self._refresh_surface_info()
        self._cal_done_popup()

    def _info_popup(self, title: str, text: str):
        try:
            from kivy.metrics import dp
            from kivy.uix.button import Button
            box = BoxLayout(orientation='vertical', spacing=dp(8),
                            padding=dp(10))
            msg = Label(text=text, halign='center', valign='middle')
            msg.bind(size=lambda w, s: setattr(w, 'text_size', s))
            ok = Button(text='OK', size_hint_y=None, height=dp(36))
            box.add_widget(msg)
            box.add_widget(ok)
            popup = Popup(title=title, content=box, size_hint=(None, None),
                          size=(dp(460), dp(320)))
            ok.bind(on_press=popup.dismiss)
            popup.open()
        except Exception:
            pass

    def _cal_done_popup(self):
        """Unmissable confirmation that the calibration was accepted."""
        try:
            from kivy.metrics import dp
            from kivy.uix.button import Button
            box = BoxLayout(orientation='vertical', spacing=dp(8),
                            padding=dp(10))
            msg = Label(text='The plate is calibrated.\n\n'
                        + self.cal_info.replace('Calibrated: ', '')
                        .replace(', ', '\n'), halign='center')
            msg.bind(size=lambda w, s: setattr(w, 'text_size', s))
            ok = Button(text='OK', size_hint_y=None, height=dp(36))
            box.add_widget(msg)
            box.add_widget(ok)
            popup = Popup(title='Plate calibration complete', content=box,
                          size_hint=(None, None), size=(dp(420), dp(280)))
            ok.bind(on_press=popup.dismiss)
            popup.open()
        except Exception:
            pass

    # ------------------------------ things that are fixed to the plate

    def _plate_located(self) -> bool:
        """True when the plate position is measured, not just assumed."""
        return (self.plate_cal is not None
                and self.plate_cal.matrix is not None) or \
            bool(self.a1_stage_um)

    def _plate_anchored_snapshot(self):
        """Plate coordinates (mm from the A1 center) of every position,
        the AF point and the focus points; None when they cannot be tied
        to the plate (no plate, or the plate was never located).
        A configuration loaded before calibrating supplies its own."""
        pending, self._pending_plate_rel = \
            getattr(self, '_pending_plate_rel', None), None
        if self.no_plate_on:
            return None
        if pending:
            return pending
        if not self._plate_located():
            return None
        rel = self.stage_to_plate_rel
        a = self.surface.anchor_xy
        return {
            'positions': [rel(p['x_um'], p['y_um'])
                          for p in self.protocol_positions],
            'anchor': rel(a[0], a[1]) if a else None,
            'points': [rel(p[0], p[1]) for p in self.surface.points],
        }

    def _plate_anchored_restore(self, snap) -> None:
        """Put positions, AF point and focus points back at their plate
        coordinates using the current plate transform."""
        if not snap:
            return
        to_stage = self.plate_rel_to_stage
        rels = snap.get('positions') or []
        if len(rels) == len(self.protocol_positions):
            for p, r in zip(self.protocol_positions, rels):
                if r is not None:
                    p['x_um'], p['y_um'] = [float(v) for v in to_stage(*r)]
        if snap.get('anchor') and self.surface.anchor_xy:
            self.surface.anchor_xy = tuple(
                float(v) for v in to_stage(*snap['anchor']))
        rels = snap.get('points') or []
        if len(rels) == len(self.surface.points):
            self.surface.points = [
                (*[float(v) for v in to_stage(*r)], *p[2:])
                if r is not None else p
                for p, r in zip(self.surface.points, rels)]

    def _cal_log(self, msg: str):
        """Append to logs/calibration.log (what was marked, the result)."""
        try:
            os.makedirs(LOGS_DIR, exist_ok=True)
            with open(os.path.join(LOGS_DIR, 'calibration.log'), 'a',
                      encoding='utf-8') as f:
                f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")}  {msg}\n')
        except Exception:
            pass

    def well_size_mm(self) -> tuple[float, float]:
        """Well size (x, y) in plate mm: as measured by the plate
        calibration, else from the labware definition."""
        c = self.plate_cal
        if c is not None and c.matrix is not None and \
                c.measured_well_x_mm and c.measured_well_y_mm:
            return float(c.measured_well_x_mm), float(c.measured_well_y_mm)
        lw = self.current_labware
        return lw.well_size_x_mm, lw.well_size_y_mm

    def _refresh_cal_info(self):
        c = self.plate_cal
        plate = self.root.ids.get('plate_map') if self.root else None
        if plate is not None:
            measured = c is not None and c.matrix is not None and \
                c.measured_well_x_mm and c.measured_well_y_mm
            plate.well_size_override = self.well_size_mm() if measured \
                else None
            plate.redraw()
        if c is None or c.matrix is None:
            self.cal_info = 'Plate not calibrated'
            return
        parts = []
        if c.measured_well_diameter_mm is not None:
            parts.append(f'well {c.measured_well_diameter_mm:.2f} mm')
        if c.measured_spacing_x_mm is not None:
            parts.append(f'pitch X {c.measured_spacing_x_mm:.2f} mm')
        if c.measured_spacing_y_mm is not None:
            parts.append(f'pitch Y {c.measured_spacing_y_mm:.2f} mm')
        if c.rotation_deg is not None:
            parts.append(f'rot {c.rotation_deg:+.2f} deg')
        self.cal_info = 'Calibrated: ' + ', '.join(parts)

    def cal_save_measured_labware(self):
        """Store the measured geometry as a custom copy of the labware."""
        c = self.plate_cal
        if c is None or c.matrix is None:
            self._set_status('Calibrate the plate first')
            return
        import dataclasses
        src = self.current_labware
        d = dataclasses.replace(
            src,
            name=f'{src.name} (measured)',
            builtin=False,
            spacing_x_mm=c.measured_spacing_x_mm or src.spacing_x_mm,
            spacing_y_mm=c.measured_spacing_y_mm or src.spacing_y_mm,
            well_size_x_mm=c.measured_well_diameter_mm or src.well_size_x_mm,
            well_size_y_mm=c.measured_well_diameter_mm or src.well_size_y_mm,
        )
        self.labware_lib.save(d)
        self.labware_options = self.labware_lib.names()
        self._set_status(f'Saved measured geometry as "{d.name}"')

    # --------------------------------------------------------- bg helper

    def _bg(self, fn, *args, busy_job=False, **kwargs):
        """Run hardware IO off the UI thread. busy_job routes through the
        acquisition worker (one long job at a time, cancelable)."""
        if busy_job:
            def wrapped():
                Clock.schedule_once(lambda dt: setattr(self, 'worker_busy', True), 0)
                try:
                    fn(*args, **kwargs)
                except acq.AFSaturated as e:
                    # The Autofocus channel as set saturates: said, and it
                    # is shown live with its settings, to be put right.
                    self._set_status(str(e))
                    Clock.schedule_once(lambda dt: self._af_show_settings(), 0.2)
                finally:
                    Clock.schedule_once(lambda dt: setattr(self, 'worker_busy', False), 0)
            if not self.worker.start(wrapped):
                self._set_status('Busy: another acquisition is running')
            return
        threading.Thread(target=fn, args=args, kwargs=kwargs, daemon=True).start()

    def cancel_job(self):
        self.worker.request_cancel()
        self._set_status('Cancel requested...')

    # ------------------------------------------------ region of interest

    def _roi_shown(self, frame):
        """(what to show of ``frame``, its cut in the frame's pixels or
        None, the part of the full frame that is: x0, y0, x1, y1 as
        fractions). The whole frame unless the image is cut to a region;
        while a region is drawn, the whole frame as well."""
        r0, r1 = self._cam_rows
        region = self.roi_region
        if not self.roi_on or region is None or self.roi_tool:
            return frame, None, (0.0, r0, 1.0, r1)
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = roi.pixels(region, w, h, (r0, r1))
        view = (x0 / w, r0 + y0 / h * (r1 - r0),
                x1 / w, r0 + y1 / h * (r1 - r0))
        return frame[y0:y1, x0:x1], (x0, y0, x1, y1), view

    def _viewport_double_click(self, dx_px: float, dy_px: float):
        """Double-click on the camera view: (dx, dy) from the centre of
        what is shown. With the image cut to a region that centre is not
        the centre of the frame."""
        if self.acq_review_on:
            self._review_goto(dx_px, dy_px)
            return
        f, box = self.latest_frame, self._roi_box
        if box and f is not None:
            h, w = f.shape[:2]
            dx_px += (box[0] + box[2]) / 2.0 - w / 2.0
            dy_px += (box[1] + box[3]) / 2.0 - h / 2.0
        self.on_image_double_click(dx_px, dy_px)

    def roi_pick_tool(self, tool: str):
        """A drawing tool was pressed: the mouse draws a region with it
        on the camera view (the whole frame is shown to draw on). The same
        button again puts the tool away."""
        if self.worker_busy:
            self._set_status('Region of interest: not while an acquisition '
                             'is running')
            return
        if self.map_big:
            self.set_map_big(False)
        self.roi_tool = '' if self.roi_tool == tool else tool
        how = {'polygon': 'click the corners; double-click (or click the '
                          'first corner) to close it',
               'freehand': 'hold the left button and draw around it'}.get(
            tool, 'hold the left button and drag from corner to corner')
        self._set_status(f'Region of interest, {tool}: {how}. Right-click '
                         f'gives up.' if self.roi_tool else
                         'Region of interest: tool put away')

    def roi_drawn(self, region):
        """From the camera view: a region was drawn (None: given up)."""
        self.roi_tool = ''
        if region is None:
            self._set_status('Region of interest: nothing drawn')
            return
        self.roi_region = region
        self.roi_on = True
        self._roi_refresh()
        self._set_status(f'Region of interest: {self.roi_info}. The image is '
                         f'cut to its rectangle; a fast time-lapse records '
                         f'that.')

    def roi_toggle(self):
        if self.roi_region is None:
            self._set_status('Region of interest: draw one first (the tools '
                             'under the image)')
            return
        self.roi_on = not self.roi_on
        self._roi_refresh()

    def roi_clear(self):
        self.roi_tool = ''
        self.roi_region = None
        self.roi_on = False
        self._roi_refresh()
        self._set_status('Region of interest removed: the whole frame')

    def _roi_refresh(self):
        w = h = 0
        f = self.latest_frame
        if f is not None and self._cam_rows == (0.0, 1.0):
            b = max(int(getattr(self, '_live_bin', 1)), 1)
            h, w = f.shape[0] * b, f.shape[1] * b
        self.roi_info = roi.describe(self.roi_region, w, h) \
            if self.roi_region is not None else ''

    def _roi_for_recording(self):
        """The region a recording is cut to: the one drawn while the
        image is cut to it, else None."""
        return self.roi_region if self.roi_on else None

    # ------------------------------------------------- fast time-lapse

    def fast_plan(self, channel: str, frames_text: str, duration_text: str,
                  cycle_text: str, lines_text: str = '', *shown) -> str:
        """What "Record" will do with the fields as they are, in words."""
        lines = int(self._f(lines_text, 0) or 0)
        frames = int(self._f(frames_text, 0) or 0)
        duration = float(self._f(duration_text, 0.0) or 0.0)
        cycle = max(float(self._f(cycle_text, 0.0) or 0.0), 0.0)
        if channel not in CHANNELS:
            return ('Choose the colour to record in LIVE CHANNEL (the '
                    'Autofocus channel is not recorded).')
        ends = [f'{frames} frames'] if frames > 0 else []
        if duration > 0:
            ends.append(f'{duration:g} s')
        end = (' or '.join(ends) + (', whichever comes first'
                                    if len(ends) == 2 else '')
               if ends else 'until Stop')
        strip = (f' The camera reads {lines} lines only (a strip across the '
                 f'middle of the field).' if lines > 0 else '')
        if self.roi_on and self.roi_region is not None:
            strip = (f' Only the region of interest ({self.roi_info}); the '
                     f'camera reads its lines only.')
        return (f'{channel}, where the stage is now: '
                f'{fast_timelapse.describe_cycle(cycle)}; {end}.{strip}')

    def run_fast_timelapse(self):
        """Record the channel shown in Channel settings as a time-lapse at
        the place the stage is: fast_timelapse (cycle time from the start
        of a frame to the start of the next; 0 = as fast as the camera)."""
        if self.worker_busy:
            self._set_status('Busy: another acquisition is running')
            return
        ch = self.selected_channel
        if ch not in CHANNELS:
            self._set_status('Fast time-lapse: choose the colour to record '
                             'in LIVE CHANNEL first')
            return
        if not self.camera_connected:
            self._set_status('Fast time-lapse: no camera')
            return
        if not self._lock_exposure_for_run('Fast time-lapse'):
            return
        ids = self.root.ids
        frames = int(self._f(ids.fast_frames_input.text, 0) or 0)
        duration = float(self._f(ids.fast_duration_input.text, 0.0) or 0.0)
        cycle = max(float(self._f(ids.fast_cycle_input.text, 0.0) or 0.0), 0.0)
        lines = max(int(self._f(ids.fast_lines_input.text, 0) or 0), 0)
        cs = self.channel_settings[ch]
        # Written to the local disk first when it is kept on a network
        # drive, as a protocol run is (run_mirror).
        keep_root = (self.output_dir or '').strip() or CAPTURES_DIR
        spool = run_mirror.spool_for(keep_root, self.spool_dir,
                                     self._spool_fallback())
        mirror = None
        if spool:
            folder = acq.timestamp_dir(spool, 'fast')
            mirror = run_mirror.Mirror(
                folder, os.path.join(keep_root, os.path.basename(folder)),
                status_cb=self._set_status,
                delete_after=self.buffer_delete_on)
            self._mirrors.append(mirror)
        else:
            folder = acq.timestamp_dir(self._out_base(), 'fast')
        path = os.path.join(folder, f'{ch}.ome.tiff')
        cancel = self.worker.cancel
        pulsed = cycle >= fast_timelapse.LIGHT_OFF_FROM_S
        x_um, y_um, z_um = self.stage_x_um, self.stage_y_um, self.stage_z_um
        # Cut to the region of interest, when the image is: the camera
        # reads its lines only (the speed), the columns are cut here.
        region = self._roi_for_recording()
        self._roi_refresh()
        roi_words = self.roi_info
        cut = {'rows': (0.0, 1.0), 'region': region}
        self.live_channel = ch
        shown = {'t': 0.0}

        def _grab():
            if pulsed:
                # A long gap: the light is only on for the frame.
                self.hw.set_channel(ch, cs)
                frame = self.hw.grab_settled(settle_s=0.1)
                self.hw.leds_off()
            else:
                # The light stays on: every frame the camera gives is used.
                frame = self.hw.grab_next()
            if cut['region'] is not None and frame is not None:
                frame = np.ascontiguousarray(
                    roi.crop(frame, cut['region'], cut['rows']))
            return frame

        def _progress(taken, t_s, last_cycle):
            # The wait for the next frame is not a stall.
            self.watchdog.beat('run', 600.0 + cycle,
                               f'fast time-lapse frame {taken}')
            now = time.time()
            if now - shown['t'] < 0.25:
                return
            shown['t'] = now
            frac = 0.0
            if frames > 0:
                frac = max(frac, taken / frames)
            if duration > 0:
                frac = max(frac, t_s / duration)
            line = (f'Fast time-lapse {ch}: frame {taken}'
                    + (f' of {frames}' if frames > 0 else '')
                    + f'   |   {t_s:.1f} s'
                    + (f' of {duration:g} s' if duration > 0 else '')
                    + (f'   |   {last_cycle * 1000:.0f} ms from start to start'
                       if last_cycle > 0 else '')
                    + (f'   |   {rec.waiting} frames waiting for the disk'
                       if rec.waiting > 20 else ''))
            Clock.schedule_once(lambda dt: (
                setattr(self, 'run_fraction', min(frac, 1.0)),
                setattr(self, 'run_line', line)), 0)

        rec = None

        def _job():
            nonlocal rec
            result, failed = {}, ''
            Clock.schedule_once(lambda dt: (
                setattr(self, 'run_fraction', 0.0),
                setattr(self, 'run_line', f'Fast time-lapse {ch}: starting'),
                setattr(self, 'run_active', True)), 0)
            run_guard.keep_awake(True)
            got_lines = None
            roi_restore = None
            camera_note = ''
            try:
                # Light and camera as the colour is set.
                self.hw.set_channel(ch, cs)
                # Fewer lines read by the camera: a higher frame rate. Put
                # back to what it was when the recording is over.
                rows0 = self.hw.frame_rows() \
                    if region is not None or lines > 0 else None
                if region is not None:
                    camera_note = f'; region of interest ({roi_words})'
                elif lines > 0 and rows0 and lines < rows0[1]:
                    # The lines of the panel: a strip across the middle.
                    half = lines / rows0[1] / 2.0
                    cut['region'] = roi.make(
                        'rectangle', [(0.0, 0.5 - half), (1.0, 0.5 + half)])
                    camera_note = f'; {lines} of {rows0[1]} lines'
                if cut['region'] is not None and rows0:
                    top0, full = rows0
                    y0, n = roi.camera_rows(cut['region'], full)
                    roi_restore = rows0
                    got = self.hw.set_frame_rows_fastest(top0 + y0, n, rows0)
                    if got:
                        got_lines = got[1]
                        cut['rows'] = ((got[0] - top0) / full,
                                       (got[0] - top0 + got[1]) / full)
                        self._cam_rows = cut['rows']
                        camera_note += (
                            f'; the camera read {got[1]} lines'
                            + (' (it is slower with fewer; the rest was cut '
                               'away here)' if got[1] >= n + 8 else ''))
                if (region is not None or lines > 0) and not got_lines:
                    camera_note += ('; this camera did not take a number of '
                                    'lines: whole frames were read'
                                    + (' and cut' if cut['region'] is not None
                                       else ''))
                fps = self.hw.camera_frame_rate()
                if fps:
                    camera_note += (f'; the camera gives up to {fps:.1f} '
                                    f'frames a second like this')
                rec = fast_timelapse.Recorder(
                    path, ch, um_per_px=self.effective_um_per_px(),
                    x_um=x_um, y_um=y_um, z_um=z_um,
                    exposure_ms=cs.exposure_ms,
                    info={'objective': self.objective_name or ''},
                    should_stop=cancel.is_set,
                    describe={
                        'started': time.strftime('%Y-%m-%d %H:%M:%S'),
                        'objective': self.objective_name or '',
                        'um_per_px': self.effective_um_per_px(),
                        'asked_for': {'frames': frames or None,
                                      'duration_s': duration or None,
                                      'cycle_s': cycle,
                                      'lines': (lines or None)
                                      if region is None else None},
                        'region_of_interest': None if region is None else {
                            'shape': region['kind'],
                            'points': [list(p) for p in region['points']],
                            'rectangle': list(roi.bounds(region)),
                            'in_words': roi_words,
                            'note': 'the frames are the rectangle around the '
                                    'shape. Points and rectangle (x0, y0, x1, '
                                    'y1) are fractions of the full camera '
                                    'frame, x to the right, y down; the stage '
                                    'position is the centre of the FULL '
                                    'frame'},
                        'camera_lines': got_lines,
                        'camera_lines_tried': [
                            {'lines': n, 'frames_per_s': f} for _, n, f in
                            getattr(self.hw, 'rows_tried', [])]
                        if got_lines else None,
                        'camera_lines_full_frame': rows0[1] if rows0 else None,
                        'camera_lines_note': (
                            'the lines are a strip centred in the full frame; '
                            'the stage position is the centre of both'
                            if got_lines and region is None else None),
                        'camera_frame_rate': fps,
                        'light': ('on for each frame only' if pulsed
                                  else 'on throughout'),
                        'colour_settings': acq.channel_settings_to_dict(
                            {ch: cs})[ch]})
                if mirror is not None:
                    mirror.start()
                # The first frames after a change are not used (and none
                # of the height the camera had before).
                first = self.hw.grab_settled(settle_s=0.2)
                for _ in range(10):
                    if not got_lines or first is None or first.shape[0] \
                            <= got_lines:
                        break
                    first = self.hw.grab_fresh()
                if pulsed:
                    self.hw.leds_off()
                result = fast_timelapse.record(
                    _grab, rec.put, frames=frames, duration_s=duration,
                    cycle_s=cycle, should_stop=cancel.is_set,
                    progress=_progress)
            except Exception as e:
                failed = f'{type(e).__name__}: {e}'
                run_guard.log_error(f'fast time-lapse: {failed}')
            finally:
                try:
                    self.hw.leds_off()
                except Exception:
                    pass
                if roi_restore:
                    back = self.hw.set_frame_rows(*roi_restore)
                    if back != roi_restore:
                        failed = failed or (
                            f'the camera reads lines {back}, not {roi_restore} '
                            f'(first, number) as before: restart the '
                            f'application')
                        run_guard.log_error(f'fast time-lapse: {failed}')
                self._cam_rows = (0.0, 1.0)
                Clock.schedule_once(
                    lambda dt: setattr(self, 'live_channel', 'OFF'), 0)
                if rec is not None:
                    if rec.waiting:
                        self._set_status(f'Fast time-lapse: writing the last '
                                         f'{rec.waiting} frames...')
                    try:
                        rec.close(result)
                    except Exception as e:
                        failed = failed or f'{type(e).__name__}: {e}'
                        run_guard.log_error(f'fast time-lapse, saving: {e}')
                if mirror is not None:
                    mirror.finish()
                run_guard.keep_awake(False)
                self.watchdog.rest('run')
                Clock.schedule_once(
                    lambda dt: setattr(self, 'run_active', False), 0)
            n = rec.written if rec is not None else 0
            mean = result.get('mean_cycle_s', 0.0)
            text = (f'{n} frames of {ch}'
                    + (f', {mean * 1000:.1f} ms from start to start on average '
                       f'({1.0 / mean:.1f} frames a second)' if mean > 0 else '')
                    + (f', over {result.get("elapsed_s", 0.0):.1f} s'
                       if n > 1 else '')
                    + (f'; {result["missed"]} frames the camera did not give'
                       if result.get('missed') else '')
                    + (f'; the camera waited for the disk at '
                       f'{rec.waited_for_disk} frames'
                       if rec is not None and rec.waited_for_disk else '')
                    + camera_note + f' -> {path}')
            how = result.get('how', '')
            head = ('FAST TIME-LAPSE STOPPED by an error (' + failed + '): '
                    if failed else
                    'FAST TIME-LAPSE STOPPED (no frames from the camera): '
                    if how == 'no frames from the camera' else
                    'Fast time-lapse stopped: ' if how == 'stopped' else
                    'Fast time-lapse finished: ')
            Clock.schedule_once(
                lambda dt: setattr(self, 'fast_info', head + text), 0)
            self._set_status(head + text)

        self._bg(_job, busy_job=True)

    # ------------------------------------------------------ channel control

    def _cs(self, channel: str | None = None) -> ChannelSettings:
        return self.channel_settings[channel or self.selected_channel]

    def select_channel(self, channel: str):
        if channel not in LIVE_CHANNELS:
            return
        self.selected_channel = channel
        self._sync_channel_fields()
        self._refresh_shading_info()

    def _sync_channel_fields(self):
        if not self.root:
            return
        cs = self._cs()
        ids = self.root.ids
        def _set(k, v):
            w = ids.get(k)
            if w is not None:
                w.text = str(v)
        _set('exposure_input', f'{cs.exposure_ms:g}')
        _set('gain_input', f'{cs.gain_db:g}')
        _set('led_input', f'{cs.led_power}')
        _set('zoffset_input', f'{cs.z_offset_um:g}')
        _set('zstack_range_input', f'{cs.zstack.range_um:g}')
        _set('zstack_step_input', f'{cs.zstack.step_um:g}')
        enabled = ids.get('channel_enabled_chk')
        if enabled is not None:
            enabled.active = cs.enabled
        zstack_chk = ids.get('zstack_enabled_chk')
        if zstack_chk is not None:
            zstack_chk.active = cs.zstack.enabled
        self._sync_channel_sliders()
        self._refresh_channel_marks()
        self.af_rev += 1
        self.zman_refresh()   # marked colours, optical section of this one
        self._hdr_refresh()

    # -------- the Autofocus channel is set in the Channel settings panel:
    # with it shown there, the panel's exposure, gain, LED, binning and
    # "in protocol" are its own, and a row of buttons chooses its light

    def show_af_channel(self):
        """The Autofocus channel live, with its settings in view."""
        self.set_live(AF_CHANNEL)
        try:
            panel = self.root.ids.channel_panel
            panel.open = True
            sv = panel.parent
            while sv is not None and not hasattr(sv, 'scroll_to'):
                sv = sv.parent if sv.parent is not sv else None
            if sv is not None:
                Clock.schedule_once(lambda dt: sv.scroll_to(panel), 0.1)
        except Exception:
            pass

    def _af_show_settings(self):
        if not self.worker_busy:
            self.set_live(AF_CHANNEL)

    def af_status_text(self, live: str, *_) -> str:
        """What autofocus uses, always in view (owner's wish, 2026-12-22:
        the autofocus must use exactly what was set up and seen live), and
        a warning when the live image is something else."""
        if not getattr(self, 'channel_settings', None):
            return ''
        a = self._af_cs()
        text = 'Autofocus uses: ' + acq.af_settings_text(a)
        if live == AF_CHANNEL:
            return text + '  (this is the live image now)'
        ch = live if live in CHANNELS else None
        if ch is None:
            return text + '  (Live is off: press the button above to see it)'
        c = self.channel_settings[ch]
        same = (ch == acq.led_channel(AF_CHANNEL, a)
                and abs(c.exposure_ms - a.exposure_ms) < 1e-9
                and abs(c.gain_db - a.gain_db) < 1e-9
                and int(c.led_power) == int(a.led_power)
                and int(c.binning) == int(a.binning))
        if same:
            return text + f'  (the same as the live {ch} image)'
        return (text + f'\n[color=ff5050]The live image is {ch} ('
                + acq.af_settings_text(c, ch) + '): NOT what autofocus uses.[/color]')

    def af_live_differs(self, live: str, *_) -> bool:
        if live not in CHANNELS or not getattr(self, 'channel_settings', None):
            return False
        return 'NOT what autofocus uses' in self.af_status_text(live)

    def af_from_live(self):
        """"Autofocus = this live image": the live colour's light, exposure,
        gain, LED current and binning become the Autofocus channel's, exactly
        (the colour itself is not changed), and the Autofocus channel is
        shown live: the same picture."""
        if self.worker_busy:
            self._set_status('Busy: the Autofocus channel is not changed during '
                             'an acquisition')
            return
        ch = self.live_channel if self.live_channel in CHANNELS else (
            self.selected_channel if self.selected_channel in CHANNELS else None)
        if ch is None:
            self._set_status('Show the colour that looks right first, then press this')
            return
        c, a = self.channel_settings[ch], self._af_cs()
        a.lights[acq.led_channel(AF_CHANNEL, a)] = [a.exposure_ms, a.gain_db, a.led_power]
        a.source = ch
        a.exposure_ms, a.gain_db, a.led_power = (float(c.exposure_ms), float(c.gain_db),
                                                 int(c.led_power))
        a.binning = int(c.binning) if int(c.binning) in acq.AF_BINNINGS else 1
        a.lights[ch] = [a.exposure_ms, a.gain_db, a.led_power]
        self.af_rev += 1
        self._af_changed('Autofocus channel = the live ' + ch + ' image: '
                         + acq.af_settings_text(a))
        self.set_live(AF_CHANNEL)

    def set_panel_binning(self, text: str):
        """The binning list of the Channel settings panel: the Autofocus
        channel's own while that is shown, else the one of all the imaged
        colours."""
        if self.selected_channel == AF_CHANNEL:
            self.set_af_binning(text)
        else:
            self.set_binning(text)

    # -------- which colours are imaged, and whether the Autofocus channel
    # runs in protocols: the P mark under each channel button

    def _af_cs(self) -> ChannelSettings:
        """The Autofocus channel's settings."""
        return self.channel_settings[AF_CHANNEL]

    def af_channel_text(self) -> str:
        """The Autofocus channel in words: light, binning, exposure."""
        a = self._af_cs()
        b = max(int(a.binning), 1)
        return (f'{acq.led_channel(AF_CHANNEL, a)} light, {b}x{b} binned, '
                f'{a.exposure_ms:g} ms')

    def _refresh_channel_marks(self, *_):
        if not getattr(self, 'channel_settings', None):
            return      # a setting changed before the app was built
        a = self._af_cs()
        marked = [ch for ch in CHANNELS if self.channel_settings[ch].enabled]
        self.marked_channels = marked + ([AF_CHANNEL] if a.enabled else [])
        self.af_source = acq.led_channel(AF_CHANNEL, a)
        self.af_binning_text = f'{a.binning}x{a.binning}'
        img_bin = str(acq.imaging_binning(self.channel_settings))
        if self.binning != img_bin:
            self.binning = img_bin
        # One switch, shown in three places (P under the Autofocus
        # channel, "AF every cycle", the wizard's time-lapse step).
        if self.af_each_cycle_on != a.enabled:
            self.af_each_cycle_on = a.enabled
        text = ('Imaged: ' + ', '.join(marked) if marked
                else 'No colour is imaged (press P under a colour)')
        if img_bin != '1':
            text += f', all {img_bin}x{img_bin} binned'
        text += f'.  Autofocus channel ({self.af_channel_text()}): '
        text += ('once per timepoint at the AF point; the focus map and '
                 'every position follow what it finds' if a.enabled else
                 'NOT in the protocol (press P under it): the focus stays '
                 'where it was set')
        offs = [ch for ch in marked
                if abs(self.channel_settings[ch].z_offset_um) > 1e-6]
        if offs and self.use_z_offsets_on:
            text += '; ' + ', '.join(offs) + ' shifted by ' + \
                ('its' if len(offs) == 1 else 'their') + ' colour Z offset'
        self.channel_summary = text + '.'

    def on_af_each_cycle_on(self, *_):
        if not getattr(self, 'channel_settings', None):
            return
        a = self._af_cs()
        if a.enabled != bool(self.af_each_cycle_on):
            a.enabled = bool(self.af_each_cycle_on)
            if self.root:
                self._sync_channel_fields()
            else:
                self._refresh_channel_marks()

    def on_use_z_offsets_on(self, *_):
        self._refresh_channel_marks()

    def toggle_channel_protocol(self, channel: str):
        """P under a channel button: image this colour in protocols,
        marked stacks and scans, or leave it out."""
        cs = self.channel_settings[channel]
        cs.enabled = not cs.enabled
        self._sync_channel_fields()
        self._persist()
        if channel == AF_CHANNEL:
            self._set_status(
                'Autofocus channel: runs once per timepoint at the AF point'
                if cs.enabled else
                'Autofocus channel: left out of protocols (no autofocus)')
            return
        self._set_status(f'{channel} ' + ('is imaged' if cs.enabled
                                          else 'is left out') +
                         ' in protocols, marked stacks and scans')

    def _af_changed(self, said: str):
        """The Autofocus channel's light or binning was changed."""
        self._sync_channel_fields()
        self._persist()
        try:
            self._wiz_refresh_info()
        except Exception:
            pass
        if self.live_channel == AF_CHANNEL and not self.worker_busy:
            self._bg(self.hw.set_channel, AF_CHANNEL, self._af_cs())
        self._set_status(said)

    def _af_show(self) -> bool:
        """The Autofocus channel becomes the live one (its box was used);
        False while an acquisition runs."""
        if self.worker_busy:
            return False
        self.live_channel = AF_CHANNEL
        self.af_source = acq.led_channel(AF_CHANNEL, self._af_cs())
        self.selected_channel = AF_CHANNEL
        return True

    def set_af_source(self, channel: str, show: bool = False):
        """The light the Autofocus channel uses (any colour). ``show``:
        pressed in its box, so the channel is lit with it at once."""
        if not self.root or channel not in CHANNELS:
            return      # (or the layout is being built: nothing chosen)
        a = self._af_cs()
        if channel == a.source and not show:
            return
        if self.worker_busy:
            self._set_status('Busy: the Autofocus channel is not changed '
                             'during an acquisition')
            return
        # What is typed in the panel for the light it leaves counts.
        if self.selected_channel == AF_CHANNEL:
            ids = self.root.ids
            a.exposure_ms = min(max(self._f(ids.exposure_input.text,
                                            a.exposure_ms),
                                    self.exp_min_ms), self.exp_max_ms)
            a.gain_db = min(max(self._f(ids.gain_input.text, a.gain_db),
                                self.gain_min_db), self.gain_max_db)
        fresh = acq.af_use_light(self.channel_settings, channel,
                                 self.exp_min_ms, self.exp_max_ms)
        a.exposure_ms = self._round_sig(a.exposure_ms)
        if show:
            self._af_show()
        self._af_changed(
            f'Autofocus channel uses {channel}: {a.exposure_ms:g} ms, gain '
            f'{a.gain_db:g} dB, LED {a.led_power} mA '
            + (f'(started from the {channel} colour; change them here, '
               f'the {channel} colour itself is not touched)' if fresh
               else '(its own settings for this light)'))

    def panel_channel_picked(self, text: str):
        """The Channel pulldown of the Channel settings panel. With the
        Autofocus channel shown it chooses the light autofocus uses (the
        panel stays the Autofocus channel's); otherwise it chooses the
        colour whose settings are shown."""
        if not self.root or text not in CHANNELS:
            return
        if self.selected_channel == AF_CHANNEL:
            if text != acq.led_channel(AF_CHANNEL, self._af_cs()):
                self.set_af_source(text, True)
        else:
            self.select_channel(text)

    def set_af_binning(self, text: str, show: bool = False):
        """Pixels a side summed into one in the Autofocus channel: '2x2'
        is four times as bright, so a quarter of the exposure does."""
        try:
            n = int(str(text).split('x')[0])
        except ValueError:
            return
        a = self._af_cs()
        if not self.root or n not in acq.AF_BINNINGS or \
                (n == a.binning and not show):
            return
        if self.worker_busy:
            self._set_status('Busy: the Autofocus channel is not changed '
                             'during an acquisition')
            return
        a.binning = n
        if show:
            self._af_show()
        self._af_changed(f'Autofocus channel: {n}x{n} binning ({n * n} '
                         f'pixels summed into one)')

    def af_take_from_light(self):
        """The Autofocus channel starts from the settings of the colour
        whose light it uses: its gain and LED current, and its exposure
        made shorter by what the binning gains (16 pixels summed: a
        sixteenth of the exposure gives the same brightness)."""
        if not self.root or self.worker_busy:
            return
        a = self._af_cs()
        ch = acq.led_channel(AF_CHANNEL, a)
        src = self.channel_settings[ch]
        gain = (max(int(a.binning), 1)
                / acq.imaging_binning(self.channel_settings)) ** 2
        a.exposure_ms = self._round_sig(min(max(
            src.exposure_ms / gain, self.exp_min_ms), self.exp_max_ms))
        a.gain_db = src.gain_db
        a.led_power = src.led_power
        self._af_show()
        self._af_changed(f'Autofocus channel: started from {ch} '
                         f'({self.af_channel_text()}, gain {a.gain_db:g} '
                         f'dB, LED {a.led_power} mA)')

    @staticmethod
    def _f(widget_text, fallback):
        try:
            return float(widget_text)
        except Exception:
            return fallback

    def apply_channel_fields(self):
        """Read the per-channel fields into the selected channel's settings
        and apply them to hardware if that channel is live."""
        if not self.root:
            return
        ids = self.root.ids
        cs = self._cs()
        # While a job runs, exposure, gain and LED current stay as they
        # were at its start (run_review_ui): a run is taken with one
        # brightness from beginning to end.
        kept = (cs.exposure_ms, cs.gain_db, cs.led_power)
        cs.exposure_ms = min(max(self._f(ids.exposure_input.text,
                                         cs.exposure_ms), self.exp_min_ms),
                             self.exp_max_ms)
        cs.gain_db = min(max(self._f(ids.gain_input.text, cs.gain_db),
                             self.gain_min_db), self.gain_max_db)
        cs.led_power = int(min(max(round(self._f(ids.led_input.text,
                                                 cs.led_power)), 0),
                               LED_MAX_MA))
        refused = self.worker_busy and \
            (cs.exposure_ms, cs.gain_db, cs.led_power) != kept
        if self.worker_busy:
            cs.exposure_ms, cs.gain_db, cs.led_power = kept
        cs.z_offset_um = self._f(ids.zoffset_input.text, cs.z_offset_um)
        cs.zstack.range_um = self._f(ids.zstack_range_input.text, cs.zstack.range_um)
        cs.zstack.step_um = self._f(ids.zstack_step_input.text, cs.zstack.step_um)
        cs.enabled = bool(ids.channel_enabled_chk.active)
        cs.zstack.enabled = bool(ids.zstack_enabled_chk.active)
        if self.selected_channel == AF_CHANNEL:
            cs.z_offset_um = 0.0       # the focus the offsets refer to
            cs.zstack.enabled = False  # never imaged
        self._sync_channel_fields()   # show the clamped values
        self._refresh_shading_info()  # z-stack / offset change the planes
        self._persist()
        # While a job runs (a protocol, a live experiment waiting with the
        # light off) only its thread switches the light: the values are
        # kept and used the next time the colour is lit.
        if self.live_channel == self.selected_channel and not self.worker_busy:
            self._bg(self.hw.set_channel, self.selected_channel, cs)
        if refused:
            self.settings_locked(f'{self.selected_channel}: exposure, gain '
                                 f'and LED current')
            return
        self._set_status(f'{self.selected_channel} settings applied')

    def set_live(self, channel: str):
        """Make a channel live (LED on + camera settings), or 'OFF' for all
        channels off."""
        if self.worker_busy:
            self._set_status('Busy: acquisition running')
            return
        if channel == 'OFF':
            # The last lit image stays: on the camera view as it is, and on
            # the plate map where it was taken (the field there no longer
            # goes black).
            was = self.live_channel
            if was in CHANNELS and self.latest_frame is not None:
                self.leave_preview(was, self.latest_frame,
                                   self.stage_x_um, self.stage_y_um)
            self.live_channel = 'OFF'
            self._bg(self.hw.set_channel, None)
            if self.latest_frame is not None:
                self.frame_stats = ('Live off: the last image is shown '
                                    '(press Live for the live image)')
            self._set_status('All channels off')
            return
        self.acq_review_on = False      # the live image again
        self.live_channel = channel
        # The Channel settings panel shows the channel that is live. (Its
        # pulldown shows the Autofocus light while that channel is shown:
        # it must be the present one before the panel changes over, or
        # the change would be taken for a choice.)
        self.af_source = acq.led_channel(AF_CHANNEL, self._af_cs())
        self.selected_channel = channel
        self._sync_channel_fields()
        self._bg(self.hw.set_channel, channel, self._cs(channel))
        self._set_status(
            f'Live: Autofocus channel ({self.af_channel_text()}): set it '
            f'in Channel settings' if channel == AF_CHANNEL
            else f'Live: {channel}')

    def toggle_live(self):
        """The Live button: the live image of the selected colour on, or
        off (the light off)."""
        if self.worker_busy:
            self._set_status('Busy: acquisition running')
            return
        if self.live_channel != 'OFF':
            self.set_live('OFF')
            self._set_status('Live off (press Live to see the image again)')
            return
        ch = self.selected_channel if self.selected_channel in LIVE_CHANNELS \
            else 'BF'
        self.set_live(ch)

    def channel_pressed(self, channel: str):
        """A colour button: that colour is selected (its settings are shown)
        and, while Live is on, shown live; with Live off the light stays
        off."""
        if self.live_channel != 'OFF':
            self.set_live(channel)
            return
        if self.worker_busy:
            self._set_status('Busy: acquisition running')
            return
        self.af_source = acq.led_channel(AF_CHANNEL, self._af_cs())
        self.selected_channel = channel
        self._sync_channel_fields()
        self._set_status(f'{channel} selected (Live is off: press Live to '
                         f'see it, or Start to take the images)')

    # ------------------------------------------------- Start (multi_acquire)

    def set_acq_dir(self, text: str):
        path = (text or '').strip().strip('"')
        self.acq_autosave_dir = os.path.normpath(path) if path else ''
        self._persist()
        self._set_status('Images of Start are autosaved to '
                         + (self.acq_autosave_dir or self._out_base()))

    def open_acq_dir(self):
        folder = self.acq_autosave_dir or self._out_base()
        try:
            os.makedirs(folder, exist_ok=True)
            os.startfile(folder)
        except Exception as e:
            self._set_status(f'Open folder failed: {e}')

    def acq_toggle(self, what: str):
        if what == 'z':
            self.acq_use_z = not self.acq_use_z
        elif what == 'tiles':
            self.acq_use_tiles = not self.acq_use_tiles
        elif what == 'autosave':
            self.acq_autosave_on = not self.acq_autosave_on
        self._persist()
        self.acq_refresh()

    def _stage_here(self):
        """(x, y, z) read from the stage now. (The position shown is asked
        for twice a second, so straight after a move it can still be the
        place the stage came from: a scan centred on that would begin with
        a jump back.)"""
        if self.stage_connected:
            try:
                p = self.hw.get_pos_now()
                if p is not None:
                    return p
            except Exception:
                pass
        return (self.stage_x_um, self.stage_y_um, self.stage_z_um)

    def _acq_setup(self, here=None):
        """What Start will take, from the left column as it is: (plan,
        '') or (None, why not). ``here``: the stage position to take it
        at (default: the one shown)."""
        channels = self._marked_channels() or (
            [self.selected_channel] if self.selected_channel in CHANNELS else [])
        if not channels:
            return None, ('Mark the colours to take with P (or select a '
                          'colour)')
        x0, y0, z0 = here or (self.stage_x_um, self.stage_y_um,
                              self.stage_z_um)
        # Z: the stack set in the Z-STACK panel (begin and end, or a centre
        # and a range, and an interval); none set there: this plane only.
        begin, end, step = self._zman_fields()
        z_set = begin is not None and end is not None and step > 0
        planes = experiment.stack_between(begin, end, step) if z_set else [z0]
        self.acq_z_active = bool(self.acq_use_z and z_set and len(planes) > 1)
        if not self.acq_use_z:
            planes = [z0]
            self.acq_z_text = 'Z: skipped'
        elif z_set and len(planes) > 1:
            self.acq_z_text = f'Z: {len(planes)} planes'
        else:
            planes = [z0]
            self.acq_z_text = 'Z: 1 (set a stack in Z-STACK)'
        # Tiles: the TILE SCAN panel's rows x columns around the stage.
        rows, cols, overlap = self._tile_params()
        self.acq_tiles_active = bool(self.acq_use_tiles and rows * cols > 1)
        if self.acq_tiles_active:
            fx, fy = self._fov_um()
            # From where the stage is outwards, each tile the nearest one
            # not yet taken: no jump to a corner at the start.
            tiles = multi_acquire.nearest_first(
                acq.tile_positions_grid(x0, y0, fx, fy, rows, cols,
                                        overlap_pct=overlap), (x0, y0))
            self.acq_tiles_text = f'Tiles: {rows} x {cols}'
        else:
            tiles = [(x0, y0)]
            self.acq_tiles_text = ('Tiles: skipped' if not self.acq_use_tiles
                                   else 'Tiles: 1 (set rows x cols)')
        times = max(int(self._f(self.acq_times_text, 1) or 1), 1)
        interval = max(float(self._f(self.acq_interval_text, 0.0) or 0.0), 0.0)
        surface = self.surface if (self.use_surface_on and
                                   self.surface.current_z is not None) else None
        dz = []
        for tx, ty in tiles:
            d = 0.0
            if surface is not None and len(tiles) > 1:
                zt, zc = surface.z_at(tx, ty), surface.z_at(x0, y0)
                if zt is not None and zc is not None:
                    d = float(zt - zc)
            dz.append(d)
        offsets = {ch: (self._cs(ch).z_offset_um if self.use_z_offsets_on
                        else 0.0) for ch in channels}

        def planes_for(ch, i):
            return [min(max(z + offsets[ch] + dz[i], 0.0), self.Z_TRAVEL_UM)
                    for z in planes]
        order = self.zman_order if len(planes) > 1 else 'slice'
        return {'channels': channels, 'planes': planes, 'tiles': tiles,
                'times': times, 'interval': interval, 'order': order,
                'planes_for': planes_for, 'start': (x0, y0, z0),
                'steps': multi_acquire.steps(len(tiles), channels, planes_for,
                                             times, order)}, ''

    def _acq_bytes_each(self) -> int:
        mb = self._plane_mb_estimate()
        if mb is None:
            return 1900 * 1900 * 2
        return int(mb * 2 ** 20 * 3 / 4)       # without the reduced copies

    def acq_refresh(self, *_):
        """The line under Start: what it will take."""
        if self.worker_busy:
            return
        try:
            plan, why = self._acq_setup()
        except Exception as e:
            plan, why = None, str(e)
        if plan is None:
            self.acq_plan = why
            return
        n = len(plan['steps'])
        gb = n * self._acq_bytes_each() / 2 ** 30
        fits = n * self._acq_bytes_each() <= multi_acquire.memory_budget()
        where = []
        if fits:
            where.append('kept in memory (View, Save as)')
        if self.acq_autosave_on:
            where.append('autosaved to ' + (self.acq_autosave_dir or self._out_base()))
        if not where:
            where.append('TOO LARGE for memory: switch Autosave on')
        b = acq.imaging_binning(self.channel_settings)
        self.acq_plan = (multi_acquire.describe(
            plan['channels'], len(plan['planes']), len(plan['tiles']),
            plan['times'], plan['interval'])
            + f', {b}x{b} binning ({self.effective_um_per_px():.3f} um/px), '
              f'about {gb:.1f} GB; ' + ' and '.join(where))

    def start_acquisition(self, review: bool = True,
                          reviewed: dict | None = None):
        """Start: take the images set up in the left column (the colours
        marked P, the Z-STACK panel's planes, the TILE SCAN panel's tiles,
        the timepoints) with each colour's settings, here; the stage and
        the light go back to how they were. STOP while it runs.

        The colours' settings are first shown live and confirmed one by
        one (run_review); ``review=False`` is for code that starts an
        acquisition itself, ``reviewed`` the record of a review done."""
        if self.worker_busy:
            self.cancel_job()
            return
        if self.run_review_on:
            self._set_status('The settings are being checked: use OK / Back '
                             '/ Cancel in the strip above this line')
            return
        if not self.camera_connected:
            self._set_status('Start needs the camera')
            return
        self.apply_channel_fields()
        plan, why = self._acq_setup(here=self._stage_here())
        if plan is None:
            self._set_status('Start: ' + why)
            return
        moves = len(plan['tiles']) > 1 or len(plan['planes']) > 1 or \
            any(plan['planes_for'](ch, 0)[0] != plan['start'][2]
                for ch in plan['channels'])
        if moves and not self.stage_connected:
            self._set_status('Start: z planes and tiles need the stage')
            return
        steps = plan['steps']
        each = self._acq_bytes_each()
        keep = len(steps) * each <= multi_acquire.memory_budget()
        autosave = bool(self.acq_autosave_on)
        if not keep and not autosave:
            self._set_status(f'Start: about {len(steps) * each / 2 ** 30:.1f} '
                             f'GB, more than the memory can hold: switch '
                             f'Autosave on to write the images as they come')
            return
        if review and reviewed is None:
            self.run_review_begin(
                'start', run_review.colours_for_start(plan['channels']),
                lambda record: self.start_acquisition(reviewed=record),
                notes=[self._hdr_review_note(plan['channels'])])
            return
        if not self._lock_exposure_for_run('Start'):
            return
        if reviewed is None:
            reviewed = run_review.not_reviewed()
        said = multi_acquire.describe(plan['channels'], len(plan['planes']),
                                      len(plan['tiles']), plan['times'],
                                      plan['interval'])
        x0, y0, z0 = plan['start']
        info = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'said': said,
                'objective': self.objective_name or '',
                'um_per_px': self.effective_um_per_px(),
                'colours': plan['channels'], 'z_planes_um': plan['planes'],
                'tiles_um': [list(t) for t in plan['tiles']],
                'timepoints': plan['times'], 'interval_s': plan['interval'],
                'order': plan['order'], 'start_um': [x0, y0, z0],
                'colour_settings': acq.channel_settings_to_dict(
                    {ch: self._cs(ch) for ch in plan['channels']}),
                'shading': self.live_shading,
                'binning': acq.imaging_binning(self.channel_settings),
                'focus_surface': bool(self.use_surface_on),
                'colour_z_offsets': bool(self.use_z_offsets_on),
                'camera_auto': self.exposure_lock_text,
                'settings_review': reviewed}
        path = mirror = None
        if autosave:
            keep_root = self.acq_autosave_dir or self._out_base()
            spool = run_mirror.spool_for(keep_root, self.spool_dir,
                                         self._spool_fallback())
            folder = acq.timestamp_dir(spool or keep_root, 'acq')
            if spool:
                mirror = run_mirror.Mirror(
                    folder, os.path.join(keep_root, os.path.basename(folder)),
                    status_cb=self._set_status)
                self._mirrors.append(mirror)
            path = os.path.join(folder, 'acquisition.ome.tiff')
        images = multi_acquire.ImageSet(info, self.effective_um_per_px()) \
            if keep else None
        # (The review before the run ends with the light off.)
        was_live = (self.review_live_before if reviewed.get('reviewed')
                    else self.live_channel)
        shading = self._shading_for_jobs()
        cancel = self.worker.cancel
        um = self.effective_um_per_px()
        # Shown while it runs: every tile on the plate view, and the tiles
        # together in the camera view (first colour, middle plane).
        self.acq_review_on = False
        self._mosaic_reset()
        show_ch = plan['channels'][0]
        show_zi = len(plan['planes']) // 2
        many = len(plan['tiles']) > 1

        def _job():
            state = {'taken': 0, 'missing': 0, 'how': 'finished', 'error': ''}
            Clock.schedule_once(lambda dt: (
                setattr(self, 'run_fraction', 0.0),
                setattr(self, 'run_line', f'Start: {said}'),
                setattr(self, 'run_active', True)), 0)
            run_guard.keep_awake(True)
            writer = None
            try:
                if path:
                    writer = well_file.WellWriter(
                        path, 'ome-tiff', um_per_px=um,
                        info=dict(info, kind='acquisition'),
                        should_stop=cancel.is_set)
                    if mirror is not None:
                        mirror.start()
                cur_ch, at_tile, at_z = None, None, None
                t_start = time.time()
                for k, (t, ti, ch, zi, z) in enumerate(steps):
                    if cancel.is_set():
                        state['how'] = 'stopped'
                        break
                    if k == 0 or steps[k - 1][0] != t:
                        due = t_start + t * plan['interval']
                        while time.time() < due and not cancel.is_set():
                            left = due - time.time()
                            Clock.schedule_once(lambda dt, left=left: setattr(
                                self, 'run_line',
                                f'Start: timepoint {t + 1} in {left:.0f} s'), 0)
                            self.watchdog.beat('run', 600.0, 'Start: waiting')
                            time.sleep(min(left, 0.5))
                        if cancel.is_set():
                            state['how'] = 'stopped'
                            break
                    settle = 0.05
                    if ti != at_tile:
                        tx, ty = plan['tiles'][ti]
                        self.hw.move_xy(tx, ty)
                        at_tile, settle = ti, 0.2
                    if at_z is None or abs(z - at_z) > 0.01:
                        self.hw.move_z(z)
                        at_z, settle = z, max(settle, 0.1)
                    if ch != cur_ch:
                        self.hw.set_channel(ch, self._cs(ch))
                        cur_ch, settle = ch, max(settle, 0.1)
                        Clock.schedule_once(lambda dt, ch=ch: setattr(
                            self, 'live_channel', ch), 0)
                    frame, hinfo = self.hw.grab_channel(self._cs(ch), settle)
                    if frame is None:
                        state['missing'] += 1
                        continue
                    if shading is not None and shading.has_reference(ch):
                        frame = shading.apply(frame, ch, z)
                    frame = multi_acquire.storable(frame)
                    tx, ty = plan['tiles'][ti]
                    t_s = time.time() - t_start
                    # (extended dynamic range: the exposure a stored value
                    # corresponds to)
                    exp = hinfo['equivalent_ms'] if hinfo else \
                        self._cs(ch).exposure_ms
                    if images is not None:
                        images.add(frame, ti, t, ch, zi, x_um=tx, y_um=ty,
                                   z_um=z, t_s=t_s, exposure_ms=exp)
                    if writer is not None:
                        writer.add(frame, tile=f'P{ti + 1}', z=zi, channel=ch,
                                   timepoint=t, x_um=tx, y_um=ty, z_um=z,
                                   t_s=t_s, exposure_ms=exp)
                    state['taken'] += 1
                    if ch == show_ch and zi == show_zi:
                        shown = self._hdr_shown(frame, hinfo)
                        if many:
                            self._mosaic_add(ch, shown, tx, ty)
                        else:
                            self.leave_preview(ch, shown, tx, ty)
                    self.watchdog.beat('run', 600.0, f'Start: image {k + 1}')
                    line = (f'Start: image {k + 1} of {len(steps)}   |   {ch}'
                            + (f'   z {zi + 1}' if len(plan['planes']) > 1 else '')
                            + (f'   tile {ti + 1} of {len(plan["tiles"])}'
                               if len(plan['tiles']) > 1 else '')
                            + (f'   timepoint {t + 1} of {plan["times"]}'
                               if plan['times'] > 1 else ''))
                    frac = (k + 1) / len(steps)
                    Clock.schedule_once(lambda dt, line=line, frac=frac: (
                        setattr(self, 'run_line', line),
                        setattr(self, 'run_fraction', frac)), 0)
            except Exception as e:
                state['how'] = 'error'
                state['error'] = f'{type(e).__name__}: {e}'
                run_guard.log_error(f'Start: {state["error"]}')
            finally:
                if writer is not None:
                    try:
                        writer.close()
                        multi_acquire.write_description(path, dict(
                            info, how=state['how'], taken=state['taken']))
                    except Exception as e:
                        state['error'] = state['error'] or f'saving: {e}'
                if mirror is not None:
                    mirror.finish()
                try:
                    if moves:
                        self.hw.move_xy(x0, y0)
                        self.hw.move_z(z0)
                    # With the images in memory the result is shown, the
                    # light off, until Live is pressed.
                    if was_live in LIVE_CHANNELS and not (
                            images is not None and len(images)):
                        self.hw.set_channel(was_live, self._cs(was_live))
                    else:
                        self.hw.leds_off()
                except Exception:
                    pass
                run_guard.keep_awake(False)
                self.watchdog.rest('run')

            def _done(dt):
                self.run_active = False
                self._mosaic_reset()
                if images is not None and len(images):
                    self.acq_images = images
                    self.acq_in_memory = True
                    self._acq_gains = {}
                    self._acq_stitched = {}
                    self._acq_seam_base = None
                    self.acq_review_colour = images.channels[0]
                    self.live_channel = 'OFF'
                    self._review = self._review_raw = None
                    self.acq_review_on = True
                    self.acq_review_build()
                else:
                    self.live_channel = was_live
                head = {'finished': 'Start finished', 'stopped': 'Start STOPPED',
                        'error': 'Start STOPPED by an error'}[state['how']]
                text = (f'{head}: {state["taken"]} of {len(steps)} images'
                        + (f' ({state["error"]})' if state['error'] else '')
                        + (f'; {state["missing"]} not given by the camera'
                           if state['missing'] else '')
                        + ('; shown as one image (Live: back to the live '
                           'image), in memory: View or Save as'
                           if images is not None and len(images) else '')
                        + (f'; saved to {path}' if path else '')
                        + ('; copying to ' + self.acq_autosave_dir
                           if mirror is not None else ''))
                self.acq_info = text
                self._set_status(text)
                self.acq_refresh()
            Clock.schedule_once(_done, 0)
        self._bg(_job, busy_job=True)

    def acq_view(self):
        import acquire_view
        acquire_view.open_viewer(self)

    # ---------- the last acquisition as one image, shading corrected or not

    def _acq_origins(self, where):
        """Where each tile lies in the image of all of them (pixels of the
        saved images), from the stage positions and the measured image
        motion (else upright at the nominal scale)."""
        return multi_acquire.tile_origins(where, self._img_cal_matrix(),
                                          self.effective_um_per_px())

    def _acq_gain_for(self, ch: str):
        """(gain, how measured) of colour ``ch`` of the last acquisition,
        measured from its own tiles (kept once measured); None with the
        reason on the status line when it cannot be. Blocking."""
        import quark_stitch
        import shading_models
        got = self._acq_gains.get(ch)
        if got is not None:
            return got
        images = self.acq_images
        _, frames, where = images.tiles_of(ch)
        if not frames:
            return None
        self._set_status(f'Measuring the shading of {ch} from the '
                         f'{len(frames)} image(s) taken...')
        origins = self._acq_origins(where)
        h, w = frames[0].shape[:2]
        predicted = {}
        for i in range(len(frames)):
            for j in range(i + 1, len(frames)):
                d = (origins[i][0] - origins[j][0], origins[i][1] - origins[j][1])
                if abs(d[0]) < 0.95 * w and abs(d[1]) < 0.95 * h:
                    predicted[(i, j)] = d
        try:
            got = shading_models.from_tiles(
                frames, predicted, quark_stitch.flat_field_from_tiles
                if quark_stitch.available() else None)
        except Exception as e:
            self._set_status(
                f'SHADING NOT CORRECTED: {e}. Shown as taken. For a sample '
                f'like this, take a reference where the field is evenly '
                f'filled ("Measure here" or "Take reference") and switch '
                f'the live correction to Reference image before START.')
            return None
        self._acq_gains[ch] = got
        return got

    def _acq_stitch(self, ch: str, shade: bool):
        """(image, pixel -> stage, how in words) of colour ``ch`` of the
        last acquisition as ONE image at the resolution it was taken at:
        Quark's stitching (the shading measured from the tiles and divided
        out first when ``shade``; the tiles set at their stage positions,
        refined from their overlaps, and blended), or without Quark the
        tiles blended at their stage positions. Kept once made. Blocking."""
        import shutil
        import tempfile
        import quark_stitch
        import shading_models
        key = (ch, bool(shade))
        if key in self._acq_stitched:
            return self._acq_stitched[key]
        images = self.acq_images
        _, frames, where = images.tiles_of(ch)
        if not frames:
            return None
        um = float(images.um_per_px or self.effective_um_per_px())
        h, w = frames[0].shape[:2]
        A = self._img_cal_matrix()
        result = None
        shaded = ''
        if shade:
            # The shading first: measured from the tiles that have light,
            # and only used when it can be the light over a field.
            got = self._acq_gain_for(ch)
            if got is None:
                return None
            frames = [shading_models.divide(f, got[0]) for f in frames]
            shaded = f', shading divided out first ({got[1]})'
        if len(frames) > 1 and all(f.ndim == 2 for f in frames):
            # As one picture (seamless.py): tiles matched on their overlaps
            # (all colours together, so they lie on one another), each tile
            # levelled to its neighbours, blended.
            try:
                import seamless
                origins = np.asarray(self._acq_origins(where), dtype=np.float64)
                span = ((origins[:, 0].max() - origins[:, 0].min() + w)
                        * (origins[:, 1].max() - origins[:, 1].min() + h))
                if span <= multi_acquire.MAX_STITCH_PIXELS:
                    self._set_status(f'Stitching {len(frames)} tiles of {ch} '
                                     f'as one picture...')
                    base = getattr(self, '_acq_seam_base', None)
                    if base is None or len(base.xy) != len(frames) or \
                            getattr(base, 'ref', None) != self.stitch_ref:
                        # Placed ONCE for every colour, by the reference
                        # colour's overlaps (Stitch on; 'auto': together).
                        def load(c, n=len(frames)):
                            fr = frames if c == ch else images.tiles_of(c)[1]
                            return fr if len(fr) == n else None
                        pos, matched, pairs, placed = \
                            seamless.match_positions(
                                list(images.channels), load, origins,
                                self.stitch_ref)
                        base = seamless.Model(shape=(h, w), xy=pos,
                                              matched=matched, pairs=pairs)
                        base.ref, base.placed = self.stitch_ref, placed
                        self._acq_seam_base = base
                    if base.pairs:
                        img, model = seamless.stitch(frames, origins,
                                                     positions_from=base)
                        ox, oy = model.origin()
                        p0 = where[0]
                        o0 = origins[0]

                        def to_stage(X, Y, ox=ox, oy=oy, o0=o0, p0=p0):
                            v = np.array([X + ox - o0[0] - w / 2.0,
                                          Y + oy - o0[1] - h / 2.0])
                            d = -np.linalg.solve(A, v) if A is not None \
                                else v * um
                            return p0[0] + float(d[0]), p0[1] + float(d[1])
                        result = (img, to_stage,
                                  'stitched as one picture at the resolution '
                                  'taken: ' + model.summary()
                                  + (shaded or ''))
            except Exception as e:
                self._set_status(f'Could not stitch as one picture ({e})')
                result = None
        if result is None and len(frames) > 1 and quark_stitch.available():
            self._set_status(f'Stitching {len(frames)} tiles of {ch}'
                             + (', shading corrected first' if shade else '')
                             + ' (Quark)...')
            folder = tempfile.mkdtemp(prefix='lvp_stitch_')
            try:
                multi_acquire.write_tile_scan(folder, frames, where, ch, um)
                span_x = max(p[0] for p in where) - min(p[0] for p in where)
                span_y = max(p[1] for p in where) - min(p[1] for p in where)
                pixels = (span_x / um + w) * (span_y / um + h)
                reduce = max(int(np.ceil(np.sqrt(
                    pixels / multi_acquire.MAX_STITCH_PIXELS))), 1)
                mos, info = quark_stitch.stitch_well(
                    folder, 'scan', channels=[0], reduce=reduce, shading=False)
                img = mos[0]
                if frames[0].dtype == np.uint8:     # as the tiles are stored
                    img = np.clip(img, 0, 255).astype(np.uint8)
                px_um = float(info.get('pixel_um_of_result') or um * reduce)
                mirrored = list(info.get('mirrored') or [False, False])
                x_min = min(p[0] for p in where)
                y_min = min(p[1] for p in where)
                H, W = img.shape

                def to_stage(X, Y, px_um=px_um, W=W, H=H):
                    # A tile taken at p lies at (p - least p) / pixel size;
                    # its middle is where the stage was.
                    if mirrored[0]:
                        X = W - X
                    if mirrored[1]:
                        Y = H - Y
                    return (x_min + (X - w / reduce / 2.0) * px_um,
                            y_min + (Y - h / reduce / 2.0) * px_um)
                how = ('stitched by Quark at '
                       + ('the resolution taken' if reduce == 1 else
                          f'1/{reduce} of the resolution taken (too large '
                          f'otherwise)')
                       + ', tiles set from their overlaps and blended'
                       + (shaded or ', shading as taken'))
                result = (img, to_stage, how)
            except Exception as e:
                self._set_status(f'Quark could not stitch this ({e}): the '
                                 f'tiles are blended at their stage positions')
            finally:
                shutil.rmtree(folder, ignore_errors=True)
        if result is None:
            how = shaded
            origins = self._acq_origins(where)
            img, k = multi_acquire.mosaic(frames, origins)
            lo = (min(o[0] for o in origins), min(o[1] for o in origins))
            p0 = where[0]

            def to_stage(X, Y):
                v = np.array([X * k + lo[0] - w / 2.0, Y * k + lo[1] - h / 2.0])
                d = -np.linalg.solve(A, v) if A is not None else v * um
                return p0[0] + float(d[0]), p0[1] + float(d[1])
            result = (img, to_stage,
                      (f'{len(frames)} tiles blended at their stage positions'
                       if len(frames) > 1 else 'one image') + how)
        self._acq_stitched[key] = result
        return result

    def acq_review_build(self):
        """Show the last acquisition as ONE image in the camera view (the
        colour chosen, middle plane, last timepoint), stitched at the
        resolution it was taken at, with the shading divided out first
        when that is switched on; and renew its tiles on the plate view.
        On a thread of its own."""
        images = self.acq_images
        if images is None or not len(images):
            return
        ch = self.acq_review_colour if self.acq_review_colour in images.channels \
            else images.channels[0]
        shade = bool(self.acq_shade_on)

        def work():
            import shading_models
            try:
                got = self._acq_stitch(ch, shade)
                if got is None and shade:
                    # No shading could be measured (the reason is on the
                    # status line): shown as taken.
                    Clock.schedule_once(lambda dt: setattr(
                        self, 'acq_shade_on', False), 0)
                    return
                if got is None:
                    return
                img, to_stage, how = got
                self._review_to_stage = to_stage
                # Values above the camera's full scale come only from
                # extended dynamic range: shown on its log curve.
                top = acq.saturation_level(int(self.significant_bits or 12))
                hdr_on = img is not None and img.dtype == np.uint16 and \
                    int(img.max()) > top
                self._review = hdr.for_display(img, top) if hdr_on else img
                self._review_raw = img        # (saved as measured)
                self._review_dirty = True
                # The tiles on the plate view, as shown here.
                _, frames, where = images.tiles_of(ch)
                gain = self._acq_gain_for(ch) if shade else None
                for f, (x, y) in zip(frames, where):
                    if gain is not None:
                        f = shading_models.divide(f, gain[0])
                    if hdr_on:
                        f = hdr.for_display(f, top)
                    self.leave_preview(ch, f, x, y)
                self._set_status(
                    f'{ch}: {img.shape[1]} x {img.shape[0]} px, {how}. Wheel: '
                    f'zoom. Double-click: go there. Live: the live image.')
            except Exception as e:
                self._set_status(f'The acquired image could not be shown: {e}')
        threading.Thread(target=work, daemon=True, name='acq-review').start()

    def acq_review_toggle(self):
        """Show the last acquisition as one image, or the live image."""
        if self.worker_busy:
            return
        if self.acq_review_on:
            self.toggle_live() if self.live_channel == 'OFF' else None
            self.acq_review_on = False
            return
        if self.acq_images is None or not len(self.acq_images):
            self._set_status('No acquisition in memory: press START first')
            return
        if self.live_channel != 'OFF':
            self.set_live('OFF')
        if self.map_big:
            self.set_map_big(False)     # it is shown in the camera view
        self.acq_review_on = True
        self._review_zoom, self._review_centre = 1.0, (0.5, 0.5)
        if self._review is None:
            self.acq_review_build()
        else:
            self._review_dirty = True

    def acq_save_stitched(self):
        """Save the one image shown (stitched, shading corrected or not, at
        its full resolution) as a TIFF."""
        img = self._review_raw if self._review_raw is not None \
            else self._review
        if img is None or self.acq_images is None:
            self._set_status('No acquired image to save: press START first')
            return
        try:
            import tkinter
            from tkinter import filedialog
            tk = tkinter.Tk()
            tk.withdraw()
            tk.attributes('-topmost', True)
            start = self.acq_autosave_dir or self._out_base()
            name = (f'stitched_{self.acq_review_colour}_'
                    + ('shading_corrected_' if self.acq_shade_on else '')
                    + time.strftime('%Y%m%d_%H%M%S') + '.tiff')
            path = filedialog.asksaveasfilename(
                parent=tk, title='Save the stitched image as',
                initialdir=start if os.path.isdir(start) else None,
                initialfile=name, defaultextension='.tiff',
                filetypes=[('TIFF', '*.tiff *.tif'), ('All files', '*.*')])
            tk.destroy()
        except Exception as e:
            self._set_status(f'Save window not available: {e}')
            return
        if not path:
            return
        path = os.path.normpath(path)
        um = float(self.acq_images.um_per_px or 0.0)

        def _job():
            try:
                import well_file
                well_file.write_plane(path, img, self.acq_review_colour, um)
                self._set_status(f'Stitched image ({img.shape[1]} x '
                                 f'{img.shape[0]} px) saved to {path}')
            except Exception as e:
                self._set_status(f'Saving the stitched image failed: {e}')
        self._bg(_job)

    def acq_shade_toggle(self):
        """Shading correction of the acquired image on or off: measured
        from the tiles that were taken. The images in memory stay as taken;
        "Save as" writes them as shown."""
        if self.acq_images is None or not len(self.acq_images):
            self._set_status('No acquisition in memory: press START first')
            return
        self.acq_shade_on = not self.acq_shade_on
        if not self.acq_review_on:
            self.acq_review_toggle()
        self.acq_review_build()       # (the zoom stays: the same place, compared)

    def acq_review_next_colour(self):
        images = self.acq_images
        if images is None or not len(images):
            return
        chans = images.channels
        i = chans.index(self.acq_review_colour) \
            if self.acq_review_colour in chans else -1
        self.acq_review_colour = chans[(i + 1) % len(chans)]
        self.acq_review_build()

    def acq_keep_correction(self):
        """The shading measured from the acquisition's tiles as the
        reference of that colour (live view, scans, protocol runs)."""
        ch = self.acq_review_colour

        def _job():
            got = self._acq_gain_for(ch) if self.acq_images is not None else None
            if got is None:
                return
            Clock.schedule_once(lambda dt: self.keep_shading_reference(
                ch, got[0], f'{got[1]}, acquisition of '
                            f'{self.acq_images.info.get("started", "")}'), 0)
        self._bg(_job)

    def _review_zoom_by(self, factor: float, frac=(0.5, 0.5)):
        """Zoom the acquired image about the point under the mouse
        (fractions of what is shown)."""
        img, rect = self._review, self._review_rect
        if img is None or rect is None:
            return
        H, W = img.shape[:2]
        x0, y0, vw, vh = rect
        px, py = x0 + frac[0] * vw, y0 + frac[1] * vh     # stays under the mouse
        least = max(W, H) / 64.0                           # no closer than this
        zoom = min(max(self._review_zoom * factor, 1.0), max(W, H) / least)
        nvw, nvh = W / zoom, H / zoom
        cx = (px - frac[0] * nvw + nvw / 2.0) / W
        cy = (py - frac[1] * nvh + nvh / 2.0) / H
        self._review_zoom = zoom
        self._review_centre = (min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0))
        self._review_dirty = True

    def _review_goto(self, dx_px: float, dy_px: float):
        """Double-click on the acquired image: the stage goes to that
        place."""
        shown, rect, to_stage = (self._review_shown, self._review_rect,
                                 self._review_to_stage)
        if shown is None or rect is None or to_stage is None \
                or not self.stage_connected or self.worker_busy:
            return
        x0, y0, vw, vh = rect
        X = x0 + (0.5 + dx_px / shown.shape[1]) * vw
        Y = y0 + (0.5 + dy_px / shown.shape[0]) * vh
        try:
            x, y = to_stage(X, Y)
        except Exception:
            return
        if not acq.in_stage_bounds(x, y):
            self._set_status('That place is outside the stage travel')
            return
        self._set_status(f'Going to x {x / 1000:.3f}, y {y / 1000:.3f} mm '
                         f'(press Live to see it)')
        self._bg(self.hw.move_xy, x, y)

    def acq_save_as(self):
        """Save the images of the last Start (held in memory) to a file
        chosen in the Windows "Save as" window (OME-TIFF)."""
        images = self.acq_images
        if images is None or not len(images):
            self._set_status('Nothing in memory to save: press Start first')
            return
        try:
            import tkinter
            from tkinter import filedialog
            tk = tkinter.Tk()
            tk.withdraw()
            tk.attributes('-topmost', True)
            start = self.acq_autosave_dir or self._out_base()
            path = filedialog.asksaveasfilename(
                parent=tk, title='Save the images as',
                initialdir=start if os.path.isdir(start) else None,
                initialfile=f'acq_{time.strftime("%Y%m%d_%H%M%S")}.ome.tiff',
                defaultextension='.ome.tiff',
                filetypes=[('OME-TIFF', '*.ome.tiff'), ('All files', '*.*')])
            tk.destroy()
        except Exception as e:
            self._set_status(f'Save window not available: {e}')
            return
        if not path:
            return
        path = os.path.normpath(path)
        if not path.lower().endswith(('.ome.tiff', '.ome.tif')):
            path = os.path.splitext(path)[0] + '.ome.tiff'

        shade = bool(self.acq_shade_on)

        def _job():
            try:
                gains, how = {}, {}
                if shade:
                    for ch in images.channels:
                        got = self._acq_gain_for(ch)
                        if got is not None:
                            gains[ch], how[ch] = got
                    images.info['shading_corrected'] = how
                else:
                    images.info.pop('shading_corrected', None)
                images.save(path, status_cb=self._set_status, gains=gains)
                self._set_status(
                    f'{len(images)} images saved to {path}'
                    + (' with the shading divided out (' + ', '.join(gains)
                       + ')' if gains else ' as taken'))
            except Exception as e:
                self._set_status(f'Saving failed: {e}')
        self._bg(_job)

    def cycle_channel(self):
        """Single-toggle channel skip: advance live view to the next channel
        (wraps around; OFF -> first channel)."""
        if self.live_channel in CHANNELS:
            idx = (CHANNELS.index(self.live_channel) + 1) % len(CHANNELS)
        else:
            idx = 0
        self.set_live(CHANNELS[idx])

    # -------- sliders: sync with the text fields, debounce live apply

    def slider_changed(self, kind: str, pos: float):
        """Exposure and LED sliders are logarithmic (equal travel = equal
        brightness ratio) over what the hardware accepts; gain is in dB,
        already logarithmic, so its slider is linear over the camera's
        range."""
        if not self.root or getattr(self, '_slider_sync', False):
            return
        if self.settings_locked():      # a job runs: the slider goes back
            self._sync_channel_sliders()
            return
        ids = self.root.ids
        cs = self._cs()
        if kind == 'exposure':
            cs.exposure_ms = self._round_sig(acq.log_slider_value(
                pos, self.exp_min_ms, self.exp_max_ms))
            ids.exposure_input.text = f'{cs.exposure_ms:g}'
        elif kind == 'gain':
            cs.gain_db = round(float(pos), 1)
            ids.gain_input.text = f'{cs.gain_db:g}'
        elif kind == 'led':
            cs.led_power = int(round(acq.log_slider_value(
                pos, 1.0, LED_MAX_MA, zero_at_start=True)))
            ids.led_input.text = f'{cs.led_power}'
        self.af_rev += 1               # (what autofocus uses, shown)
        if self.live_channel == self.selected_channel:
            self._live_apply_debounced()

    @staticmethod
    def _round_sig(v: float, sig: int = 3) -> float:
        if v <= 0:
            return 0.0
        return round(v, max(sig - 1 - int(math.floor(math.log10(v))), 0))

    def _live_apply_debounced(self):
        if not hasattr(self, '_apply_trigger'):
            def _do(dt):
                ch = self.selected_channel
                if self.live_channel == ch and not self.worker_busy:
                    self._bg(self.hw.set_channel, ch, self._cs(ch))
            self._apply_trigger = Clock.create_trigger(_do, 0.08)
        self._apply_trigger()

    def _sync_channel_sliders(self):
        if not self.root:
            return
        ids = self.root.ids
        cs = self._cs()
        self._slider_sync = True
        try:
            for key, pos in (
                    ('exposure_slider', acq.log_slider_pos(
                        cs.exposure_ms, self.exp_min_ms, self.exp_max_ms)),
                    ('gain_slider', min(max(cs.gain_db, self.gain_min_db),
                                        self.gain_max_db)),
                    ('led_slider', acq.log_slider_pos(
                        cs.led_power, 1.0, LED_MAX_MA, zero_at_start=True))):
                w = ids.get(key)
                if w is not None:
                    w.value = float(pos)
        finally:
            self._slider_sync = False

    def toggle_autoscale(self):
        if not self.autoscale_on and (self.worker_busy or self.run_review_on):
            self._set_status('Display autoscale stays OFF while an '
                             'acquisition runs or its settings are checked: '
                             'the picture shows the real signal')
            return
        self.autoscale_on = not self.autoscale_on
        self._persist()
        self._set_status('Display autoscale ' + ('ON - brightness is '
                         're-stretched per frame, so exposure/LED changes '
                         'will not look brighter/darker' if self.autoscale_on
                         else 'off - display follows the real signal'))

    def toggle_clip_overlay(self):
        self.clip_overlay_on = not self.clip_overlay_on
        self._persist()

    def _check_camera_manual(self):
        """Make sure the camera's own auto gain/exposure is really off
        (it would override the sliders) and flag it if it will not stay
        off. Runs on the hardware-init thread."""
        ok = self.hw.ensure_manual_exposure()
        state = self.hw.camera_auto_state()
        print(f'[CAM] auto state after connect: {state} (manual ok={ok})',
              flush=True)
        warn = '' if ok else '   !! CAMERA AUTO EXPOSURE/GAIN STILL ON'
        Clock.schedule_once(
            lambda dt: setattr(self, 'camera_auto_warning', warn), 0)
        if not ok:
            self._set_status(f'WARNING: camera auto gain/exposure could not '
                             f'be turned off ({state}) - sliders will be '
                             f'overridden')

    def _refresh_camera_limits(self):
        """Fit the sliders to the connected camera's real ranges."""
        lo, hi, glo, ghi = self.hw.camera_limits()
        self.exp_min_ms, self.exp_max_ms = lo, hi
        self.gain_min_db, self.gain_max_db = glo, ghi
        self._sync_channel_sliders()

    def nudge(self, kind: str, direction: int, channel: str | None = None):
        """Fine step buttons: exposure / LED by ~10 %, gain by 1 dB (of
        the colour shown in the panel, or of ``channel``)."""
        if self.settings_locked():
            return
        cs = self._cs(channel)
        if kind == 'exposure':
            v = cs.exposure_ms * (1.1 if direction > 0 else 1 / 1.1)
            cs.exposure_ms = self._round_sig(
                min(max(v, self.exp_min_ms), self.exp_max_ms))
        elif kind == 'led':
            cur = cs.led_power
            v = max(cur * 1.1, cur + 1) if direction > 0 else \
                min(cur / 1.1, cur - 1)
            cs.led_power = int(min(max(round(v), 0), LED_MAX_MA))
        elif kind == 'gain':
            cs.gain_db = round(min(max(cs.gain_db + direction,
                                       self.gain_min_db), self.gain_max_db), 1)
        self._sync_channel_fields()
        if self.live_channel == self.selected_channel:
            self._live_apply_debounced()

    # ---------------------------------------------------- camera controls

    def set_bit_depth(self, label: str):
        bits = int(''.join(c for c in label if c.isdigit()) or 8)
        cam = self.hw.camera
        if cam is None or not self.camera_connected:
            return
        if bits == int(self.significant_bits or 0):
            return       # (also the spinner showing what the camera has)
        if self.settings_locked('The bit depth'):
            Clock.schedule_once(lambda dt: setattr(
                self, 'bit_depth', f'{int(self.significant_bits)}-bit'), 0)
            return
        self.bit_depth_wanted = bits
        self._persist()
        def _apply():
            try:
                ok = cam.set_pixel_format(f'Mono{bits}')
                if ok:
                    self.significant_bits = bits
                    self._set_status(f'Pixel format: Mono{bits} ({bits}-bit images'
                                     + (', kept in 16-bit files' if bits > 8 else '')
                                     + ')')
                else:
                    self._set_status(f'Mono{bits} not supported by camera')
            except Exception as e:
                self._set_status(f'Bit depth error: {e}')
        self._bg(_apply)

    # ------------------------------------- sensor conversion gain

    CONV_GAIN_WORDS = {'Low': 'Sensor: wide range',
                       'High': 'Sensor: low noise'}

    def _connect_conversion_gain(self):
        """At connect (camera thread): which conversion gains the camera
        offers, and the one wanted set again."""
        try:
            modes = self.hw.conversion_gain_modes()
            want = self.conv_gain_wanted
            if modes and want in modes and self.hw.conversion_gain() != want:
                self.hw.set_conversion_gain(want)
            cur = self.hw.conversion_gain() or ''
        except Exception:
            modes, cur = [], ''

        def _apply(dt):
            self.conv_gain_options = [self.CONV_GAIN_WORDS.get(m, m)
                                      for m in modes]
            self.conv_gain = self.CONV_GAIN_WORDS.get(cur, cur)
        Clock.schedule_once(_apply, 0)

    def set_conversion_gain(self, label: str):
        """The "Sensor" list in the top bar."""
        mode = next((m for m, w in self.CONV_GAIN_WORDS.items()
                     if w == label), label)
        if mode not in self.CONV_GAIN_WORDS or not self.camera_connected or \
                mode == (self.hw.conversion_gain() or ''):
            return
        if self.settings_locked('The sensor gain mode'):
            Clock.schedule_once(lambda dt: setattr(
                self, 'conv_gain', self.CONV_GAIN_WORDS.get(
                    self.hw.conversion_gain() or '', '')), 0)
            return
        self.conv_gain_wanted = mode
        self._persist()

        def _apply():
            ok = self.hw.set_conversion_gain(mode)
            cur = self.hw.conversion_gain() or ''
            Clock.schedule_once(lambda dt: setattr(
                self, 'conv_gain', self.CONV_GAIN_WORDS.get(cur, cur)), 0)
            self._set_status(
                f'Sensor conversion gain: {mode} ('
                + ('wider dynamic range, more read noise; the image is '
                   'darker for the same exposure' if mode == 'Low' else
                   'lower read noise, smaller dynamic range')
                + ')' if ok else f'The camera refused conversion gain {mode}')
        self._bg(_apply)

    def _write_camera_report(self):
        """logs/camera_features.txt: everything the camera offers (read
        only), written on a thread of its own at every connect."""
        cam = getattr(self.hw.camera, 'active', None)
        if not cam:
            return

        def work():
            try:
                import camera_report
                with self.hw.lock:
                    lines = camera_report.report_lines(cam)
                path = os.path.join(LOGS_DIR, 'camera_features.txt')
                with open(path, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(lines) + '\n')
            except Exception as e:
                run_guard.log_error(f'camera features report: {e}')
        threading.Thread(target=work, daemon=True,
                         name='camera-report').start()

    # ------------------------------- extended dynamic range, per colour

    HDR_MODES = {'Off': 1, '2 exposures': 2, '3 exposures': 3}

    def _hdr_refresh(self):
        """The panel's two lists and the line under them, for the colour
        shown in Channel settings."""
        if self.selected_channel == AF_CHANNEL or \
                self.selected_channel not in CHANNELS:
            self.hdr_mode_text, self.hdr_info = 'Off', ''
            return
        cs = self._cs()
        self.hdr_mode_text = next(k for k, v in self.HDR_MODES.items()
                                  if v == cs.hdr_n)
        self.hdr_step_text = f'x{cs.hdr_step:g}'
        if cs.hdr_n <= 1:
            self.hdr_info = ''
            return
        _, hi_ms, _, _ = self.hw.camera_limits()
        exps = hdr.exposures(cs.exposure_ms, cs.hdr_n, cs.hdr_step, hi_ms)
        top = acq.saturation_level(int(self.significant_bits or 12))
        sc = hdr.equivalent_ms(cs.exposure_ms, exps, top) / cs.exposure_ms
        bits = math.log2(max(top * sc, 2))
        self.hdr_info = (
            ' + '.join(f'{e:g}' for e in exps) + ' ms per image, merged '
            f'(protocol runs, START): about {bits:.0f} bits, stored as a '
            f'{cs.exposure_ms * sc:g} ms exposure. The live view shows the '
            'shortest: keep its brightest part below saturation.'
            + ('' if len(exps) == cs.hdr_n else
               ' (the camera\'s longest exposure cuts the bracket)'))

    def set_hdr_mode(self, text: str):
        n = self.HDR_MODES.get(text)
        if n is None or self.selected_channel not in CHANNELS:
            return
        cs = self._cs()
        if n == cs.hdr_n:
            return
        if self.settings_locked('Extended dynamic range'):
            Clock.schedule_once(lambda dt: self._hdr_refresh(), 0)
            return
        cs.hdr_n = n
        self._persist()
        self._hdr_refresh()

    def set_hdr_step(self, text: str):
        try:
            step = float(str(text).lstrip('x'))
        except ValueError:
            return
        if self.selected_channel not in CHANNELS:
            return
        cs = self._cs()
        if step == cs.hdr_step:
            return
        if self.settings_locked('Extended dynamic range'):
            Clock.schedule_once(lambda dt: self._hdr_refresh(), 0)
            return
        cs.hdr_n, cs.hdr_step = acq.hdr_setting(cs.hdr_n, step)
        self._persist()
        self._hdr_refresh()

    def set_binning(self, label: str):
        """Binning of the imaged colours: one value for all of them, so
        every image of a protocol has the same size and pixel size. (The
        Autofocus channel has its own, in its box.) Pixels are summed
        after the camera has delivered the frame; the camera itself is
        not reconfigured."""
        try:
            size = int(str(label).split('x')[0])
        except ValueError:
            return
        if not self.root or size not in acq.AF_BINNINGS or \
                size == acq.imaging_binning(self.channel_settings):
            return
        if self.worker_busy:
            self._set_status('Busy: the binning is not changed during an '
                             'acquisition')
            self.binning = ''       # (so that the list shows it again)
            self.binning = str(acq.imaging_binning(self.channel_settings))
            return
        acq.set_imaging_binning(self.channel_settings, size)
        self.binning = str(size)
        self._refresh_channel_marks()
        self._persist()
        if self.live_channel in CHANNELS:
            self._bg(self.hw.set_channel, self.live_channel,
                     self._cs(self.live_channel))
        self._set_status(
            f'Imaged colours: {size}x{size} binning, '
            f'{self.effective_um_per_px():.3f} um per pixel'
            + (f' ({size * size} pixels summed: about {size * size} times '
               f'as bright, shorten the exposures)' if size > 1 else ''))

    def effective_um_per_px(self) -> float:
        """Pixel size of the IMAGED colours (their binning included)."""
        return self.base_um_per_px * acq.imaging_binning(
            self.channel_settings)

    def _plane_mb_estimate(self) -> float | None:
        """Disk space of one imaged frame in a well file (MB): the camera
        frame at the imaged colours' binning, 16-bit unless the camera
        gives 8, plus its reduced copies (a third more). None before the
        camera has given a frame."""
        f = self.latest_frame
        if f is None:
            return None
        b_live = max(int(getattr(self, '_live_bin', 1)), 1)
        b_img = max(int(acq.imaging_binning(self.channel_settings)), 1)
        h, w = (n * b_live // b_img for n in f.shape[:2])
        item = 1 if self.significant_bits <= 8 else 2
        return h * w * item * 4.0 / 3.0 / 2 ** 20

    def set_um_per_px(self, text: str):
        self.base_um_per_px = self._f(text, self.base_um_per_px)
        self._persist()

    def _load_objectives(self):
        """Objective list (Etaluma data/objectives.json): magnification,
        focal length, NA and autofocus step suggestions per lens."""
        import json
        self.objectives = {}
        try:
            with open(OBJECTIVES_PATH, encoding='utf-8') as f:
                self.objectives = json.load(f)
        except Exception:
            pass
        self.objective_options = list(self.objectives)

    def objective_na(self) -> float | None:
        obj = self.objectives.get(self.objective_name)
        return float(obj['aperture']) if obj and obj.get('aperture') else None

    def set_objective(self, name: str):
        """Select the objective in use: sets the image scale from its
        focal length and pre-fills the lens-dependent wizard fields."""
        obj = self.objectives.get(name)
        if obj is None or name == self.objective_name:
            return
        previous = self.objective_name
        self.objective_name = name
        self.base_um_per_px = round(
            CAMERA_PIXEL_UM * float(obj['focal_length']) / TUBE_FOCAL_MM, 4)
        # A measured pixel-to-stage mapping belongs to the previous lens.
        self.img_cal = None
        self._img_cal_ok = False
        # ... and so do the shading references: those of this lens now.
        self.shading.set_library(name, self.shading_set)
        if self.live_flat is not None:
            self.live_flat.forget()
        self._refresh_shading_sets()
        self._refresh_shading_info()
        self.zplan['na'] = None
        ids = self.root.ids if self.root else {}
        if ids:
            ids.um_per_px_input.text = str(self.base_um_per_px)
            if obj.get('AF_max'):
                ids.wiz_coarse_step.text = f"{float(obj['AF_max']):g}"
            if obj.get('AF_range'):
                ids.wiz_fine_range.text = f"{float(obj['AF_range']) / 2.0:g}"
            if obj.get('z_fine'):
                ids.wiz_fine_step.text = f"{float(obj['z_fine']):g}"
        self._persist()
        note = ''
        laid = getattr(self, 'positions_objective', '')
        if self.protocol_positions and laid and laid != name:
            note = (f' The positions were laid out for {laid}: generate '
                    f'them again (wizard step 6) so the fields fit this '
                    f'lens.')
        self._set_status(
            f'Objective {name}: NA {obj.get("aperture", "?")}, image scale '
            f'{self.base_um_per_px:g} um/px. Re-run "Auto-calibrate '
            f'centering" for this lens.' + note)
        if previous and self.wiz_active:
            self._wiz_refresh_info()
        self._refresh_lens_info()
        self.zman_refresh()

    def snap_image(self):
        frame = self.latest_frame
        if frame is None:
            self._set_status('No frame to save')
            return
        os.makedirs(self._out_base(), exist_ok=True)
        ch = self.live_channel if self.live_channel in LIVE_CHANNELS \
            else 'IMG'
        stamp = time.strftime("%Y%m%d_%H%M%S")
        if ch in CHANNELS and self.flat_live_applies(ch) and \
                self._raw_live_frame is not None:
            # The live view is flattened with a correction up to a second
            # old (measured before a move, perhaps): the frame on view is
            # flattened from itself for the file.
            box = self._roi_box
            shown = self._roi_shown(frame)[0]

            def _flat_snap():
                import quark_stitch
                try:
                    got = self.flat_snap_frame(ch)
                    if got is None:
                        raise ValueError('the frame on view changed colour')
                    fixed, info = got
                    if box is not None:
                        fixed = fixed[box[1]:box[3], box[0]:box[2]]
                    path = os.path.join(self._out_base(),
                                        f'snap_{ch}_{stamp}_flattened.tiff')
                    acq.save_image(path, fixed)
                    self._set_status(
                        f'Saved {os.path.basename(path)} (flattened from '
                        f'itself: {quark_stitch.describe_flatten(info)})')
                except Exception as e:
                    # (too dark to measure, for one) The frame as shown.
                    path = os.path.join(self._out_base(),
                                        f'snap_{ch}_{stamp}.tiff')
                    acq.save_image(path, shown)
                    self._set_status(f'Saved {os.path.basename(path)} (not '
                                     f'flattened: {e})')
            self._bg(_flat_snap)
            if ch in CHANNELS:
                self.leave_preview(ch, frame, self.stage_x_um, self.stage_y_um)
            return
        path = os.path.join(self._out_base(), f'snap_{ch}_{stamp}.tiff')
        acq.save_image(path, self._roi_shown(frame)[0])
        if ch in CHANNELS:
            self.leave_preview(ch, frame, self.stage_x_um, self.stage_y_um)
        self._set_status(f'Saved {os.path.basename(path)}')

    # --------------------------------------------------- stage navigation

    def jog(self, axis: str, um: float):
        if not self.stage_connected:
            return
        self._bg(self.hw.move_rel, axis, um)

    def jog_xy(self, dx_um: float, dy_um: float):
        """Diagonal jog: both axes move together along the vector."""
        if not self.stage_connected:
            return
        self._bg(self.hw.move_xy_rel, dx_um, dy_um)

    # ---------------------- load / work position per lens, coarse focus

    Z_TRAVEL_UM = 14000.0
    COARSE_AF_STEPS_EACH_WAY = 30     # "near here": this many lens steps

    def _lens_af_step(self) -> float:
        """Large autofocus step for the lens in use (objectives.json
        AF_max: the widest step that still cannot step over the focus)."""
        obj = self.objectives.get(self.objective_name) or {}
        try:
            step = float(obj.get('AF_max') or 0.0)
        except (TypeError, ValueError):
            step = 0.0
        return step if step > 0 else 100.0

    def _refresh_lens_info(self):
        name = self.objective_name
        if not name:
            self.lens_pos_info = ('No objective selected: select it in the '
                                  'top bar first.')
            return
        z = self.lens_work_z.get(name)
        step = self._lens_af_step()
        near = step * self.COARSE_AF_STEPS_EACH_WAY
        load = self.lens_load_z.get(name, 0.0)
        self.lens_pos_info = (
            f'{name}: work z = '
            + (f'{z:.0f} um' if z is not None else
               'NOT SET (focus, then press "Work = here")')
            + f', load z = {load:.0f} um'
            + ('' if name in self.lens_load_z else ' (objective fully down)')
            + '. Both only raise or lower the objective: X, Y, the light and '
              f'the camera stay as they are. Coarse autofocus steps {step:g} '
              f'um; "near here" searches {near:g} um each way.')

    def lens_set_work_here(self):
        """Remember the present Z as the work position of this lens."""
        name = self.objective_name
        if not name:
            self._set_status('Select the objective first')
            return
        self.lens_work_z[name] = round(float(self.stage_z_um), 1)
        self._persist()
        self._refresh_lens_info()
        self._set_status(f'{name}: work position = z '
                         f'{self.lens_work_z[name]:.0f} um (saved for '
                         f'{self.user_name})')

    def lens_goto_work(self):
        z = self.lens_work_z.get(self.objective_name)
        if z is None:
            self._set_status(f'No work position saved for '
                             f'{self.objective_name or "this lens"} yet')
            return
        if not self.stage_connected or self.worker_busy:
            return
        self._set_status(f'{self.objective_name}: going to the work '
                         f'position (z = {z:.0f} um)...')

        def _job():
            self.hw.move_z(float(z))
            self._set_status(f'{self.objective_name} at its work position '
                             f'(z = {z:.0f} um)')
        self._bg(_job)

    def lens_set_load_here(self):
        """Remember the present Z as the load position of this lens."""
        name = self.objective_name
        if not name:
            self._set_status('Select the objective first')
            return
        self.lens_load_z[name] = round(float(self.stage_z_um), 1)
        self._persist()
        self._refresh_lens_info()
        self._set_status(f'{name}: load position = z '
                         f'{self.lens_load_z[name]:.0f} um (saved for '
                         f'{self.user_name})')

    def lens_goto_load(self):
        """The objective to the load Z of this lens (fully down when none
        is saved). Only Z moves: X, Y, the light and the camera stay as
        they are."""
        if not self.stage_connected or self.worker_busy:
            return
        name = self.objective_name or 'this lens'
        z = float(self.lens_load_z.get(self.objective_name, 0.0))
        self._set_status(f'{name}: lowering to the load position '
                         f'(z = {z:.0f} um)...')

        def _job():
            self.hw.move_z(z)
            self._set_status(f'{name} at its load position (z = {z:.0f} um)')
        self._bg(_job)

    def coarse_af(self, whole: bool = False):
        """Find focus here in large steps suited to the lens: around the
        present Z, or over the whole travel. The fine autofocus range is
        then centered on what was found."""
        if not (self.stage_connected and self.camera_connected):
            self._set_status('Autofocus needs stage + camera')
            return
        if not self.objective_name:
            self._set_status('Select the objective first: the step is '
                             'taken from the lens')
            return
        step = self._lens_af_step()
        z0 = self.stage_z_um
        if whole:
            lo, hi = 0.0, self.Z_TRAVEL_UM
        else:
            half = step * self.COARSE_AF_STEPS_EACH_WAY
            lo, hi = max(z0 - half, 0.0), min(z0 + half, self.Z_TRAVEL_UM)
        cfg = AutofocusConfig(z_bottom_um=lo, z_top_um=hi, step_um=step,
                              channel=self.af_channel)
        self._set_status(f'Coarse autofocus ({self.objective_name}): '
                         f'{lo:.0f} to {hi:.0f} um in {step:g} um steps...')

        def _job():
            best, ok = self._wiz_sweep(cfg)
            if best is None:
                self._set_status('Coarse autofocus canceled')
                return
            if not ok:
                self.hw.move_z(z0)
                self._set_status(
                    f'No clear focus between {lo:.0f} and {hi:.0f} um. Is '
                    f'there structure in view and is the exposure right?'
                    + ('' if whole else ' Otherwise try "Whole travel".'))
                return
            self.hw.move_z(best)
            Clock.schedule_once(lambda dt: self._wiz_fine_window(best), 0)
            self._set_status(f'Coarse focus found at z = {best:.1f} um; '
                             f'fine autofocus range centered on it')
        self._bg(_job, busy_job=True)

    # ------------------------------------------------------- Z focus control

    def on_focus_scroll(self, direction: int):
        """Mouse wheel over the live image: focus jog. Default 10 um per
        notch; Shift = 2 um (fine), Ctrl = 100 um (coarse)."""
        if self.acq_review_on and not self.map_big:
            # The acquired image is shown in the camera view: the wheel
            # zooms it. (With the plate map in front the camera view is
            # hidden: zooming it there did nothing that could be seen.)
            viewport = self.root.ids.get('main_camera_viewport')
            frac = getattr(viewport, 'scroll_frac', (0.5, 0.5))
            self._review_zoom_by(1.25 if direction > 0 else 0.8, frac)
            return
        self.focus_jog_scroll(direction)

    def focus_jog_scroll(self, direction: int):
        """A wheel notch = a focus jog: 10 um, Shift 2 um, Ctrl 100 um."""
        if getattr(self, '_shift_down', False):
            step = 2.0
        elif getattr(self, '_ctrl_down', False):
            step = 100.0
        else:
            step = 10.0
        self.jog('Z', direction * step)

    def _sync_z_slider(self, z_um: float):
        ids = self.root.ids if self.root else None
        if not ids:
            return
        # Don't fight the user: skip sync shortly after a manual slider move.
        if time.time() - getattr(self, '_z_user_ts', 0.0) < 1.5:
            return
        slider = ids.get('z_slider')
        if slider is not None:
            self._z_slider_sync = True
            slider.value = min(max(z_um, slider.min), slider.max)
            self._z_slider_sync = False

    def z_slider_changed(self, value: float):
        """Absolute Z from the focus slider (debounced while dragging)."""
        if getattr(self, '_z_slider_sync', False):
            return
        if not self.stage_connected:
            return
        self._z_user_ts = time.time()
        self._z_target = float(value)
        if not hasattr(self, '_z_trigger'):
            def _go(dt):
                self._bg(self.hw.move_z, self._z_target)
            self._z_trigger = Clock.create_trigger(_go, 0.2)
        self._z_trigger()

    def z_goto(self, text: str):
        """Absolute Z position typed in um."""
        z = self._f(text, None)
        if z is None or not self.stage_connected:
            return
        self._bg(self.hw.move_z, float(z))

    # ------------------------------------------------------ output directory

    def _out_base(self) -> str:
        base = (self.output_dir or '').strip() or CAPTURES_DIR
        try:
            os.makedirs(base, exist_ok=True)
        except Exception:
            base = CAPTURES_DIR
            os.makedirs(base, exist_ok=True)
        return base

    def _dir_note(self, path: str) -> str:
        """' (saved for <user>)', or a warning when nothing can be written
        there now. The choice is kept either way (a network drive may
        simply not be connected yet)."""
        if acq.dir_writable(path):
            return f' (saved for {self.user_name})'
        return (f' - CANNOT WRITE THERE NOW (drive not connected, or no '
                f'permission); the choice is still saved for '
                f'{self.user_name}')

    def set_output_dir(self, text: str):
        self.output_dir = text.strip() or CAPTURES_DIR
        self._persist()
        self._set_status(f'Protocol data directory: {self.output_dir}'
                         + self._dir_note(self.output_dir))

    # ------------------------------------- local folder runs are written to

    def spool_default(self) -> str:
        return run_mirror.default_spool_root()

    def spool_note(self, spool_dir: str, output_dir: str) -> str:
        """What a run does with the two folders as they are set now."""
        keep = (output_dir or '').strip() or CAPTURES_DIR
        chosen = (spool_dir or '').strip()
        if chosen and run_mirror.needs_buffer(chosen):
            return (f'{chosen} is on a network drive or a USB disk and is not '
                    f'used as the local buffer; {self.spool_default()} is.')
        try:
            a = os.path.normcase(os.path.abspath(chosen)) if chosen else ''
            b = os.path.normcase(os.path.abspath(keep))
        except Exception:
            a = b = ''
        if chosen and (a == b or a.startswith(b.rstrip('\\/') + os.sep)):
            return f'A run is written straight to {keep}.'
        if run_mirror.needs_buffer(keep):
            kind = ('a network drive' if run_mirror.is_network_path(keep)
                    else 'a USB / removable disk')
            return (f'{keep} is on {kind}: a run is written to '
                    f'{chosen or self.spool_default()} while it is taken and '
                    f'copied (checked) to {keep} in the background.')
        return (f'A run is written straight to {keep} (an internal disk).')

    def set_spool_dir(self, text: str):
        """The local folder a run is written to while it is taken ('' =
        chosen by the program) when it is kept on a network or USB drive."""
        text = text.strip()
        if text and run_mirror.needs_buffer(text):
            self._set_status(f'{text} is on a network drive or a USB disk: '
                             f'choose a folder on an internal disk of this PC '
                             f'for the local buffer')
            return
        self.spool_dir = text
        self._persist()
        self.refresh_buffer_info()
        if not text:
            self._set_status('Local buffer: chosen automatically ('
                             + self.spool_default() + ')')
            return
        free = run_guard.free_disk_gb(text if os.path.isdir(text)
                                      else os.path.splitdrive(text)[0] + os.sep)
        self._set_status(
            f'Runs are written to {text} first'
            + (f' ({free:.0f} GB free)' if free is not None else '')
            + ('' if acq.dir_writable(text) else
               ' - CANNOT WRITE THERE NOW: another local folder is used '
               'until it can'))

    def open_spool_dir(self):
        try:
            path = self.spool_dir.strip() or self.spool_default()
            os.makedirs(path, exist_ok=True)
            os.startfile(path)
        except Exception as e:
            self._set_status(f'Open folder failed: {e}')

    def set_buffer_gb(self, text: str):
        """How much may wait in the local buffer to be copied before a run
        skips timepoints (GB)."""
        try:
            gb = float(str(text).strip())
        except ValueError:
            self._set_status(f'Buffer size: "{text}" is not a number of GB')
            return
        if gb < 1.0:
            self._set_status('Buffer size: at least 1 GB')
            return
        self.buffer_gb = gb
        self._persist()
        self.refresh_buffer_info()
        self._set_status(f'Local buffer: up to {gb:g} GB waiting to be copied')

    def set_buffer_delete(self, on: bool):
        self.buffer_delete_on = bool(on)
        self._persist()
        self.refresh_buffer_info()
        self._set_status(
            'Local images are deleted once they are on the drive and checked'
            if on else 'Local images are kept after copying (the buffer then '
                       'only empties when you delete them)')

    def _timepoint_estimate(self) -> tuple[int, float] | None:
        """(images, GB) of one timepoint of the protocol as it is set up
        now, or None before the camera has given a frame."""
        plane_mb = self._plane_mb_estimate()
        channels = [ch for ch in CHANNELS if self.channel_settings[ch].enabled]
        if plane_mb is None or not channels:
            return None
        images = 0
        for p in (self.protocol_positions or [{}]):
            opt = self.zstack_optout.get(p.get('well') or '', ())
            for ch in channels:
                images += 1 if ('*' in opt or ch in opt) else len(
                    acq.zstack_planes(0.0, self.channel_settings[ch],
                                      self.use_z_offsets_on))
        return images, images * plane_mb / 1024.0

    def round_estimate(self) -> tuple[int, float]:
        """(images, seconds) of one round of the protocol as it is set up
        now, with no gaps: every image's exposure (positions x colours x
        planes) plus 10 % for the autofocus and the moves."""
        channels = [ch for ch in CHANNELS if self.channel_settings[ch].enabled]
        exposures = []
        for p in (self.protocol_positions or []):
            opt = self.zstack_optout.get(p.get('well') or '', ())
            for ch in channels:
                cs = self.channel_settings[ch]
                n = 1 if ('*' in opt or ch in opt) else len(
                    acq.zstack_planes(0.0, cs, self.use_z_offsets_on))
                # (with extended dynamic range, every exposure of the
                # bracket)
                exposures += [hdr.total_ms(cs.exposure_ms, cs.hdr_n,
                                           cs.hdr_step)] * n
        return len(exposures), experiment.round_time_s(exposures)

    # ------------------------------------------- extended dynamic range

    def _hdr_shown(self, frame, info):
        """A merged image as the map previews and mosaics show it: on a
        log curve in the camera's own range (a merged image holds up to
        16 x the range; linear, its dim parts would be black)."""
        if info is None or frame is None:
            return frame
        return hdr.for_display(frame, acq.saturation_level(
            int(self.significant_bits or 12)))

    def _hdr_review_note(self, channels) -> str:
        """For the pre-run review: the colours that are merged from a
        bracket (the review shows each at its shortest exposure)."""
        on = [f'{ch} {hdr.describe(self.channel_settings[ch].hdr_n, self.channel_settings[ch].hdr_step)}'
              for ch in channels
              if ch in CHANNELS and self.channel_settings[ch].hdr_n > 1]
        if not on:
            return ''
        return ('Extended dynamic range: ' + ', '.join(on) + ' (shown here '
                'at the shortest exposure: its brightest part must not '
                'saturate)')

    def _hdr_plan_lines(self, channels) -> list[str]:
        """run.log at the start: the colours with extended dynamic
        range, their exposures, and the sensor's conversion gain."""
        out = []
        _, hi_ms, _, _ = self.hw.camera_limits()
        top = acq.saturation_level(int(self.significant_bits or 12))
        for ch in channels:
            cs = self.channel_settings[ch]
            if cs.hdr_n > 1:
                exps = hdr.exposures(cs.exposure_ms, cs.hdr_n, cs.hdr_step,
                                     hi_ms)
                out.append(
                    f'extended dynamic range {ch}: exposures '
                    + ', '.join(f'{e:g}' for e in exps) + ' ms merged; '
                    f'stored values = counts of a '
                    f'{hdr.equivalent_ms(cs.exposure_ms, exps, top):g} ms '
                    f'exposure (16-bit)')
        cg = self.hw.conversion_gain()
        if cg:
            out.append(f'sensor conversion gain: {cg}')
        return out

    @staticmethod
    def _hdr_lines(seen: dict, tp: int) -> list[str]:
        """run.log at the end of a timepoint: per colour, the camera's
        black offset measured from the images, how well the exposures of
        one image agreed (a sample that moved, a light that changed) and
        the most saturated even in the shortest exposure."""
        out = []
        for ch, infos in seen.items():
            fits = [f for i in infos for f in i.get('fits', ())]
            blacks = [f['black'] for f in fits
                      if f.get('pixels', 0) >= hdr.MIN_PAIR_PIXELS]
            mis = [f['mismatch'] for f in fits if f.get('mismatch') is not None]
            sat = max((i.get('saturated', 0.0) for i in infos), default=0.0)
            words = [f'{ch} extended range, {len(infos)} images']
            if blacks:
                words.append(f'camera offset {np.median(blacks):.1f} counts')
            if mis:
                worst = max(mis)
                words.append(f'exposures agree within {100 * np.median(mis):.1f} % '
                             f'(worst {100 * worst:.1f} %)'
                             + (' WARNING: the sample moved or the light '
                                'changed between exposures'
                                if worst > hdr.MISMATCH_WARN else ''))
            words.append(f'saturated even at the shortest exposure: up to '
                         f'{100 * sat:.2f} %')
            out.append(f'timepoint {tp}: ' + '; '.join(words))
        return out

    def round_text(self, *_) -> str:
        """The round time for the PROTOCOL panel and the wizard."""
        try:
            ids = self.root.ids
            cycles = max(int(self._f(ids.protocol_cycles_input.text, 1)), 1)
            interval_s = max(self._f(ids.protocol_interval_input.text, 5.0),
                             0.0) * 60.0
            images, secs = self.round_estimate()
            return experiment.round_time_text(images, secs, interval_s, cycles)
        except Exception as e:
            return f'(round time: {e})'

    def _post_process_later(self, run_dir: str, mirror, run_log,
                            video: bool):
        """Processing after the run (post_process.py), on a thread of its
        own: once the copying to the run's final folder is through (a run
        written straight there: at once)."""
        ref = self.stitch_ref

        def work():
            if mirror is not None:
                mirror.wait()
                if not mirror.complete:
                    msg = ('PROCESSING AFTER THE RUN not done: the run is '
                           'not all on the drive yet (process it in DATA '
                           'VIEWER once it is)')
                    self._set_status(msg)
                    try:
                        run_log.write(msg)
                    except Exception:
                        pass
                    return

            def log(text):
                # run.log of the run's final folder (the local one is no
                # longer copied once the copying is through)
                try:
                    with open(os.path.join(run_dir, 'run.log'), 'a',
                              encoding='utf-8') as f:
                        f.write(time.strftime('%Y-%m-%d %H:%M:%S')
                                + f'  {text}\n')
                except Exception:
                    pass
            res = post_process.run_after(
                run_dir, video=video, ref=ref, status_cb=self._set_status,
                log_cb=log)
            if res['error'] is None:
                self._set_status(
                    f'PROCESSING AFTER THE RUN finished in '
                    f'{experiment.duration_text(res["seconds"])}: '
                    f'{res["folder"]}')
            else:
                run_guard.log_error(f'processing after the run: '
                                    f'{res["error"]}')
        threading.Thread(target=work, name='post-process',
                         daemon=True).start()

    def _refresh_round_info(self, *_):
        text = self.round_text()
        if text != self.round_info:
            self.round_info = text
        try:            # (the exposure may have changed: the bracket's times)
            self._hdr_refresh()
        except Exception:
            pass
        # The camera's temperature, every 10 s, read on a thread (the
        # camera's lock may be held by a job for a moment).
        now = time.time()
        if now - getattr(self, '_temp_read_at', 0.0) >= 10.0:
            self._temp_read_at = now
            threading.Thread(target=self._read_cam_temp, daemon=True,
                             name='camera-temperature').start()

    def _read_cam_temp(self):
        try:
            temps, cstate = self.hw.camera_temperatures()
        except Exception:
            return
        if not temps and not cstate:
            words = ''
        else:
            t = camera_temp.main_temp(temps)
            words = 'Camera ' + (f'{t:.1f} C' if t is not None else '')
            if cstate:
                words += f' ({cstate})'
            if self.temp_guard_on:
                words += f'; a timepoint waits at {self.temp_pause_c:g} C'
        Clock.schedule_once(lambda dt: setattr(self, 'cam_temp_text', words), 0)

    def set_temp_limits(self, pause_text: str, resume_text: str):
        """The two limits typed in PROTOCOL (made sensible, saved)."""
        p, r = camera_temp.limits(pause_text or self.temp_pause_c,
                                  resume_text or self.temp_resume_c)
        self.temp_pause_c, self.temp_resume_c = p, r
        self._persist()
        self._set_status(f'Camera temperature: a timepoint waits at {p:g} C or more, '
                         f'until the camera is down to {r:g} C')

    def refresh_buffer_info(self, *_):
        """What the local buffer does for the folders and protocol as they
        are set now (shown under the buffer settings)."""
        try:
            keep = (self.output_dir or '').strip() or CAPTURES_DIR
            chosen = self.spool_dir.strip()
            if chosen and run_mirror.needs_buffer(chosen):
                chosen = ''
            root = chosen or self.spool_default()
            a = os.path.normcase(os.path.abspath(chosen)) if chosen else ''
            b = os.path.normcase(os.path.abspath(keep))
            if not run_mirror.needs_buffer(keep) or (chosen and (
                    a == b or a.startswith(b.rstrip('\\/') + os.sep))):
                self.buffer_info = (f'The buffer is not used now: {keep} is on '
                                    f'an internal disk and is written directly.')
                return
            free = run_guard.free_disk_gb(
                root if os.path.isdir(root)
                else os.path.splitdrive(root)[0] + os.sep)
            waiting = run_mirror.waiting_gb(self._mirrors)
            parts = [f'Buffer in {root}: up to {self.buffer_gb:g} GB; '
                     f'{waiting:.1f} GB waiting to be copied now'
                     + (f'; {free:.0f} GB free on that disk' if free is not None
                        else '') + '.']
            est = self._timepoint_estimate()
            if est and est[1] > 0:
                n = int(self.buffer_gb // est[1])
                interval_s = 0.0
                try:
                    interval_s = max(float(
                        self.root.ids.protocol_interval_input.text), 0.0) * 60.0
                except Exception:
                    pass
                parts.append(
                    f'One timepoint of this protocol is about {est[1]:.1f} GB '
                    f'({est[0]} images): the buffer holds about {n} timepoints'
                    + (f', {experiment.duration_text(n * interval_s)} of the '
                       f'run,' if interval_s > 0 and n > 0 else '')
                    + ' while the drive is away.')
            if self.buffer_delete_on:
                parts.append('Local images are deleted once they are on the '
                             'drive and checked; when the buffer is full, '
                             'timepoints are skipped until there is room.')
            else:
                parts.append('Local images are KEPT after copying: the buffer '
                             'does not empty, and a run stops when the disk is '
                             'nearly full.')
            if free is not None and free < self.buffer_gb:
                parts.append(f'WARNING: that disk has only {free:.0f} GB free, '
                             f'less than the buffer size.')
            self.buffer_info = ' '.join(parts)
        except Exception as e:
            self.buffer_info = f'(buffer: {e})'

    def _no_well_folder(self) -> str:
        """The folder of a run's positions that are in no well: named after
        the dish or slide, 'outside_wells' on a plate, 'positions' without
        a plate definition."""
        lw = self.current_labware
        if self.no_plate_on or lw is None:
            return 'positions'
        if lw.rows * lw.cols <= 1:
            return well_file.folder_name(lw.name)
        return 'outside_wells'

    def browse_dir(self, which: str):
        """Pick the data ('output'), local ('spool') or autosave
        ('protocol') folder in the Windows folder window."""
        current = {'output': self.output_dir,
                   'spool': self.spool_dir or self.spool_default(),
                   'zstack': self.zstack_dir or self.output_dir,
                   'acq': self.acq_autosave_dir or self.output_dir
                   }.get(which, self.protocol_dir)
        try:
            import tkinter
            from tkinter import filedialog
            root = tkinter.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            path = filedialog.askdirectory(
                parent=root, mustexist=False,
                initialdir=current if os.path.isdir(current) else None,
                title={'output': 'Final destination of the image data',
                       'spool': 'Local folder runs are written to first',
                       'zstack': 'Folder for z-stacks taken by hand',
                       'acq': 'Folder the images of Start are saved to'
                       }.get(which, 'Folder for autosaved and saved protocols'))
            root.destroy()
        except Exception as e:
            self._set_status(f'Folder window not available ({e}): type the '
                             f'path and press Set')
            return
        if not path:
            return
        path = os.path.normpath(path)
        if which == 'output':
            self.set_output_dir(path)
        elif which == 'spool':
            self.set_spool_dir(path)
        elif which == 'zstack':
            self.set_zstack_dir(path)
        elif which == 'acq':
            self.set_acq_dir(path)
        else:
            self.set_protocol_dir(path)

    def open_protocol_dir(self):
        try:
            os.makedirs(self.protocol_dir, exist_ok=True)
            os.startfile(self.protocol_dir)
        except Exception as e:
            self._set_status(f'Open folder failed: {e}')

    def ask_protocol_file(self, name: str, load: bool = False):
        """Windows "Save as" (or, with ``load``, "Open") window for a
        protocol file: (folder, name without .json), or None when it was
        closed."""
        try:
            import tkinter
            from tkinter import filedialog
            root = tkinter.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            start = (self.protocol_dir
                     if os.path.isdir(self.protocol_dir) else None)
            if load:
                path = filedialog.askopenfilename(
                    parent=root, title='Load a protocol', initialdir=start,
                    filetypes=[('Protocol', '*.json')])
            else:
                path = filedialog.asksaveasfilename(
                    parent=root, title='Save the protocol as',
                    initialdir=start,
                    initialfile=(name or 'protocol1') + '.json',
                    defaultextension='.json',
                    filetypes=[('Protocol', '*.json')])
            root.destroy()
        except Exception as e:
            self._set_status(f'File window not available ({e}): type the '
                             f'protocol folder, then use the name or list')
            return None
        if not path:
            return None
        path = os.path.normpath(path)
        stem = os.path.basename(path)
        if stem.lower().endswith('.json'):
            stem = stem[:-5]
        return os.path.dirname(path), stem

    def open_output_dir(self):
        try:
            os.startfile(self._out_base())
        except Exception as e:
            self._set_status(f'Open folder failed: {e}')

    # ---------------------------------------------- protocol positions

    def _safe_goto(self, x_um: float, y_um: float, z_um: float | None):
        """Move to a position safely: drop Z by the travel clearance first,
        make the XY move, then go to the target focus Z."""
        clear = max(self.travel_clearance_um, 0.0)
        cur_z = self.hw.get_pos()[2]
        travel_z = max(cur_z - clear, 0.0)
        if clear > 0:
            self.hw.move_z(travel_z)
        self.hw.move_xy(x_um, y_um)
        if z_um is not None:
            self.hw.move_z(max(z_um, 0.0))

    def _pos_well(self, x_um: float, y_um: float) -> tuple[int, int] | None:
        """(row, col) of the well a stage position falls in, or None."""
        rel = self.stage_to_plate_rel(x_um, y_um)
        if rel is None:
            return None
        lw = self.current_labware
        sx = lw.spacing_x_mm or 1.0
        sy = lw.spacing_y_mm or 1.0
        col = round(rel[0] / sx)
        row = round(rel[1] / sy)
        if 0 <= row < lw.rows and 0 <= col < lw.cols:
            wx, wy = col * sx, row * sy
            if abs(rel[0] - wx) < sx * 0.5 and abs(rel[1] - wy) < sy * 0.5:
                return row, col
        return None

    def _pos_well_name(self, x_um: float, y_um: float) -> str | None:
        well = self._pos_well(x_um, y_um)
        return None if well is None else             self.current_labware.get_well_name(*well)

    def on_wells_toggled(self, wells: list[tuple[int, int]], turn_on: bool):
        """Plate navigator click / rectangle: wells that are "on" are the
        wells holding a protocol position. Turning a well on adds a position
        at its center; turning it off removes every position inside it."""
        if self.pos_review_active:
            self._set_status('Finish the position review before editing wells')
            return
        lw = self.current_labware
        drift = self.surface.drift_um

        def _make(well):
            row, col = well
            x_um, y_um = self.plate_rel_to_stage(
                col * (lw.spacing_x_mm or 0.0),
                row * (lw.spacing_y_mm or 0.0))
            z_um = self.surface.z_at(x_um, y_um)
            if z_um is None:
                z_um = self.stage_z_um
            return {'name': lw.get_well_name(row, col),
                    'x_um': x_um, 'y_um': y_um, 'z_um': z_um - drift}

        # A position belongs to the well it is named after (a tile array
        # around a centre point near the rim reaches over the next well).
        self.protocol_positions, n = plate_navigator.toggle_well_positions(
            self.protocol_positions, wells, turn_on, self._pos_rc, _make)
        if not n:
            return
        if turn_on:
            # In the wizard a well switched on has its field or tile
            # array at once, around its centre point.
            n = self.wiz_fill_new_wells(self.protocol_positions[-n:]) or n
        verb = 'added' if turn_on else 'removed'
        self._persist()
        self._refresh_positions()
        note = ''
        if turn_on and self.plate_cal is None and self.a1_stage_um is None:
            note = ' - plate not calibrated, positions are approximate'
        self._set_status(f'{n} position{"s" if n != 1 else ""} {verb} '
                         f'({len(self.protocol_positions)} total){note}')

    def _refresh_positions(self, highlight: int | None = None):
        n = len(self.protocol_positions)
        if n == 0:
            self.positions_info = 'No positions defined'
        else:
            names = ', '.join(p['name'] for p in self.protocol_positions[:8])
            if n > 8:
                names += ', ...'
            self.positions_info = f'{n} positions: {names}'
        plate = self.root.ids.get('plate_map') if self.root else None
        if plate is not None:
            lw = self.current_labware
            marks, rels, wells = [], [], []
            index = self._well_index()
            for p in self.protocol_positions:
                rel = self.stage_to_plate_rel(p['x_um'], p['y_um'])
                if rel is not None:
                    marks.append((lw.a1_offset_x_mm + rel[0],
                                  lw.a1_offset_y_mm + rel[1]))
                    rels.append(rel)
                    wells.append(self._pos_rc(p, index))
            plate.active_wells = {w for w in wells if w is not None}
            # Every position's field of view outlined (a well's tiles).
            plate.set_tile_outlines(self.map_tile_outlines(rels, wells))
            plate.set_position_markers(marks, highlight, wells=wells)
        self.fmap_marks_refresh()
        if self.wiz_active:
            self._wiz_refresh_info()

    # ------------------ moving and adding positions, designations kept

    def _designated_positions(self) -> list[dict]:
        """The positions with their well and tile/point tag written in,
        so that moving one does not change what it is called."""
        if self.no_plate_on:
            # Free positions: the wizard still tells the places that were
            # added by hand (no tag yet) from the sites it generated.
            return [dict(p) for p in self.protocol_positions]
        well_of = (lambda p: self._pos_well_name(p['x_um'], p['y_um'])) \
            if self._use_wells() else None
        return experiment.assign_designations(self.protocol_positions,
                                              well_of)

    def _edit_target_well(self, x_um: float, y_um: float):
        """(ok, well name or None) for a point that is to hold a position."""
        if self.pos_review_active:
            self._set_status('Finish the position review first')
            return False, None
        if not acq.in_stage_bounds(x_um, y_um):
            self._set_status('That point is outside the stage travel')
            return False, None
        if not self._use_wells():
            return True, None
        rc = self._pos_well(x_um, y_um)
        inside = False
        if rc is not None:
            # Inside the well itself (as measured by the calibration),
            # with a little margin - not merely nearest to it.
            lw = self.current_labware
            rel = self.stage_to_plate_rel(x_um, y_um)
            dx = rel[0] - rc[1] * (lw.spacing_x_mm or 0.0)
            dy = rel[1] - rc[0] * (lw.spacing_y_mm or 0.0)
            hx, hy = (v / 2.0 * 1.1 for v in self.well_size_mm())
            if getattr(lw, 'shape', 'round') == 'square':
                inside = abs(dx) <= hx and abs(dy) <= hy
            else:
                inside = (dx / hx) ** 2 + (dy / hy) ** 2 <= 1.0
        if not inside:
            self._set_status('That point is not inside a well')
            return False, None
        return True, self.current_labware.get_well_name(*rc)

    def _edit_z_of(self, z_here: float | None):
        """Focus for a moved or added position: the focus surface where
        there is one, else the focus the stage is at now (when the point
        is where the stage is), else what the position had."""
        drift = self.surface.drift_um

        def z_of(x, y, old):
            z = self.surface.z_at(x, y)
            if z is not None:
                return z - drift
            return old if z_here is None else z_here
        return z_of

    def pos_move_to(self, x_um: float, y_um: float,
                    z_here: float | None = None):
        """Move the nearest position of the well at (x_um, y_um) there; a
        tile scan moves as a whole, centered on the point. The well and
        the tile/point tags stay as they are."""
        ok, well = self._edit_target_well(x_um, y_um)
        if not ok:
            return
        new, what = experiment.move_in_well(
            self._designated_positions(), well, x_um, y_um,
            z_of=self._edit_z_of(z_here))
        if not what:
            self._set_status(f'{well or "There"} holds no position to move: '
                             f'switch the well on, or add a point')
            return
        self.protocol_positions = new
        self._persist()
        self._refresh_positions()
        self._set_status(f'{what} moved; it keeps its name')

    def pos_add_at(self, x_um: float, y_um: float,
                   z_here: float | None = None):
        """Add a point that takes the name of the well it is dropped in
        and the next point tag there (B3_P1, B3_P2, ...)."""
        ok, well = self._edit_target_well(x_um, y_um)
        if not ok:
            return
        z = self._edit_z_of(z_here)(
            x_um, y_um, self.stage_z_um - self.surface.drift_um)
        self.protocol_positions, point = experiment.add_point(
            self._designated_positions(), well, x_um, y_um, z)
        self._persist()
        self._refresh_positions()
        self._set_status(f'Point {point["name"]} added '
                         f'({len(self.protocol_positions)} positions)')

    def pos_move_here(self):
        """Move the nearest position (or tile scan) of this well to where
        the stage is now."""
        self.pos_move_to(self.stage_x_um, self.stage_y_um,
                         z_here=self.stage_z_um - self.surface.drift_um)

    def set_pos_edit(self, mode: str):
        """Clicks on the plate map move ('move') or add ('add') positions,
        or move a focus map point ('focus'), instead of switching wells on
        and off; the same mode again, or '', goes back to normal."""
        self.pos_edit_mode = '' if mode == self.pos_edit_mode else mode
        plate = self._plate_map()
        if plate is not None:
            plate.point_click_mode = bool(self.pos_edit_mode)
        self.fmap_marks_refresh()
        self._set_status({
            'focus': 'Click in a well: its focus point (the square with a '
                     'cross) moves to the click. Zoom in first (Ctrl + '
                     'wheel). A double-click still drives the stage.',
            'move': 'Click in a well: its position (or the center of its '
                    'tile scan) moves to the click. Zoom in first (Ctrl + '
                    'wheel). A double-click still drives the stage.',
            'add': 'Click in a well: a point is added there, named after '
                   'the well. Zoom in first (Ctrl + wheel). A double-click '
                   'still drives the stage.',
            'centre': 'Click in a well: that is its centre point (magenta '
                      'ring); its field or tile scan is generated around '
                      'it and keeps the well\'s name. Zoom in first (Ctrl + '
                      'wheel). A double-click still drives the stage.',
        }.get(self.pos_edit_mode, 'Map clicks switch wells on and off again'))

    def on_plate_point_click(self, rel_x_mm: float, rel_y_mm: float,
                             well=None):
        """A single click on the plate map while a position edit mode is
        on (mm from the A1 center)."""
        target = self.plate_rel_to_stage(rel_x_mm, rel_y_mm)
        if target is None:
            self._set_status('Calibrate the plate first (or "Set A1 = here")')
            return
        if self.pos_edit_mode == 'move':
            self.pos_move_to(float(target[0]), float(target[1]))
        elif self.pos_edit_mode == 'add':
            self.pos_add_at(float(target[0]), float(target[1]))
        elif self.pos_edit_mode == 'focus':
            self.focus_point_move_to(float(target[0]), float(target[1]))
        elif self.pos_edit_mode == 'centre':
            self.well_centre_set(float(target[0]), float(target[1]))

    def position_add_here(self):
        """Add the current stage position (and focus) as a protocol
        interaction point. With a plate it takes the name of the well and
        the next point tag in it."""
        if not self.no_plate_on:
            self.pos_add_at(self.stage_x_um, self.stage_y_um,
                            z_here=self.stage_z_um - self.surface.drift_um)
            return
        drift = self.surface.drift_um
        well = self._pos_well_name(self.stage_x_um, self.stage_y_um)
        name = well or f'P{len(self.protocol_positions) + 1:02d}'
        self.protocol_positions.append({
            'name': name,
            'x_um': self.stage_x_um,
            'y_um': self.stage_y_um,
            'z_um': self.stage_z_um - drift,
        })
        self._persist()
        self._refresh_positions()
        self._set_status(f'Position {name} added '
                         f'({len(self.protocol_positions)} total)')

    def position_remove_last(self):
        if self.protocol_positions:
            gone = self.protocol_positions.pop()
            self._persist()
            self._refresh_positions()
            self._set_status(f'Removed position {gone["name"]}')

    def position_clear(self):
        self.protocol_positions = []
        self._persist()
        self._refresh_positions()
        self._set_status('Positions cleared')

    # --------------------------------------- position review walkthrough

    def _pos_current_z(self, p: dict) -> float:
        return p['z_um'] + self.surface.drift_um

    def pos_review_start(self):
        """Walk through every stored position: the stage moves there safely,
        you fine-tune focus, press 'Set focus = here', then Next."""
        if not self.protocol_positions:
            self._set_status('No positions to review - add some first')
            return
        if not self.stage_connected:
            self._set_status('Position review needs the stage')
            return
        self._pos_review_index = 0
        self.pos_review_active = True
        self._pos_review_goto()

    def _pos_review_goto(self):
        i = self._pos_review_index
        p = self.protocol_positions[i]
        n = len(self.protocol_positions)
        self.pos_review_label = f'[{i + 1}/{n}] {p["name"]}'
        self._refresh_positions(highlight=i)
        z = self._pos_current_z(p)
        self._set_status(f'Moving to {p["name"]}...')
        self._bg(self._safe_goto, p['x_um'], p['y_um'], z)

    def pos_review_next(self):
        if not self.pos_review_active:
            return
        if self._pos_review_index < len(self.protocol_positions) - 1:
            self._pos_review_index += 1
            self._pos_review_goto()
        else:
            self._set_status('Last position - press Done when finished')

    def pos_review_prev(self):
        if not self.pos_review_active:
            return
        if self._pos_review_index > 0:
            self._pos_review_index -= 1
            self._pos_review_goto()

    def pos_review_set_focus(self):
        """Store the current focus (and XY trim) into the shown position."""
        if not self.pos_review_active:
            return
        p = self.protocol_positions[self._pos_review_index]
        p['x_um'] = self.stage_x_um
        p['y_um'] = self.stage_y_um
        p['z_um'] = self.stage_z_um - self.surface.drift_um
        self._persist()
        self._set_status(f'{p["name"]}: focus updated '
                         f'(z={self.stage_z_um:.1f} um)')

    def pos_review_done(self):
        self.pos_review_active = False
        self.pos_review_label = ''
        self._refresh_positions(highlight=None)
        self._set_status('Position review finished')

    # ------------------------------------------------ protocol save/load

    def _refresh_protocol_files(self):
        try:
            os.makedirs(self.protocol_dir, exist_ok=True)
            names = [f[:-5] for f in os.listdir(self.protocol_dir)
                     if f.endswith('.json')]
        except Exception:
            names = []
        self.protocol_files = names or ['(none saved)']

    def set_protocol_dir(self, text: str):
        self.protocol_dir = text.strip() or PROTOCOLS_DIR
        self._refresh_protocol_files()
        self._persist()
        self._set_status(f'Protocol autosave directory: {self.protocol_dir}'
                         + self._dir_note(self.protocol_dir))

    def _protocol_payload(self, name: str) -> dict:
        ids = self.root.ids if self.root else {}
        return {
            'format': 'lvp-protocol-1',
            'name': name,
            'labware_name': self.labware_name,
            'labware_def': (None if self.current_labware.builtin else
                            labware_defs.labware_to_dict(
                                self.current_labware)),
            'channel_settings': acq.channel_settings_to_dict(self.channel_settings),
            'af_config': {
                'z_bottom_um': self.af_config.z_bottom_um,
                'z_top_um': self.af_config.z_top_um,
                'step_um': self.af_config.step_um,
                'channel': self.af_config.channel,
            },
            'surface': self.surface.to_dict(),
            'positions': self.protocol_positions,
            'cycles': ids.protocol_cycles_input.text if ids else '1',
            'interval_min': ids.protocol_interval_input.text if ids else '5',
            'af_each_cycle': self.af_each_cycle_on,
            'af_channel': self.af_channel,
            'af_method': self.af_method,
            'use_surface': self.use_surface_on,
            'use_z_offsets': self.use_z_offsets_on,
            'no_plate': self.no_plate_on,
            'focus_mode': self.wiz_focus_mode,
            'focus_moves': self.focus_moves,
            'well_centres': self.well_centres,
            'af_every_n': int(self.af_every_n),
            'zplan': self.zplan,
            'zstack_optout': self.zstack_optout,
            'compose_on': bool(self.compose_on),
            'stitch_on': bool(self.stitch_on),
            'run_shading': self.run_shading,
            'stitch_ref': self.stitch_ref,
            'post_process_on': bool(self.post_process_on),
            'post_video_on': bool(self.post_video_on),
            # What 'flatten' does (SHADING / FIELD FLATTENING): the shape,
            # the strength and the colours.
            'field_flatten': {k: v for k, v in self.flat_to_settings().items()
                              if k != 'path'},
            'objective_name': self.objective_name,
            'positions_objective': getattr(self, 'positions_objective', ''),
            'travel_clearance_um': self.travel_clearance_um,
            'output_dir': self.output_dir,
            # Where everything is on the PLATE (mm from the A1 center),
            # so the configuration can be reused after the plate has been
            # taken off and put back: calibrate, and it all follows.
            'plate_rel': self._plate_anchored_snapshot_keep(),
        }

    def _plate_anchored_snapshot_keep(self):
        pending = getattr(self, '_pending_plate_rel', None)
        snap = self._plate_anchored_snapshot()
        self._pending_plate_rel = pending
        return snap

    def update_protocol(self):
        """Save the current state over the configuration that was loaded
        (or last saved), without asking for a new name."""
        if not self.protocol_loaded:
            self._set_status('Nothing to update: load or save a '
                             'configuration first')
            return
        self.save_protocol(self.protocol_loaded)

    def _write_protocol(self, name: str) -> bool:
        import json
        try:
            os.makedirs(self.protocol_dir, exist_ok=True)
            with open(os.path.join(self.protocol_dir, f'{name}.json'), 'w',
                      encoding='utf-8') as f:
                json.dump(self._protocol_payload(name), f, indent=2)
            return True
        except Exception:
            return False

    def _autosave_protocol(self):
        """Continuous snapshot of the current protocol state."""
        try:
            self._write_protocol('_autosave')
        except Exception:
            pass

    def save_protocol(self, name: str):
        """Save the full protocol definition: labware, channel settings,
        AF configuration, focus surface, positions and timelapse settings.
        Plate calibration is intentionally NOT included - redo that (plus
        the position focus review) when the plate is remounted."""
        name = (name or '').strip() or 'protocol1'
        self.apply_channel_fields_quiet()
        self.af_apply_fields()
        if self._write_protocol(name):
            self.protocol_name = name
            self.protocol_loaded = '' if name.startswith('_') else name
            self._refresh_protocol_files()
            self._set_status(f'Protocol "{name}" saved to {self.protocol_dir}')
        else:
            self._set_status('Protocol save FAILED (directory writable?)')

    def load_protocol(self, name: str, payload: dict | None = None):
        """Load a saved protocol (``payload``: its contents already read,
        e.g. a run's experiment.json). Afterwards only the plate
        calibration and the position focus review are needed before
        running."""
        name = (name or '').strip()
        if not name or name == '(none saved)':
            return
        try:
            import json
            if payload is not None:
                d = payload
            else:
                with open(os.path.join(self.protocol_dir, f'{name}.json'),
                          'r', encoding='utf-8') as f:
                    d = json.load(f)
        except Exception as e:
            self._set_status(f'Protocol load failed: {e}')
            return
        try:
            self.channel_settings = acq.channel_settings_from_dict(
                d.get('channel_settings', {}))
            if AF_CHANNEL not in (d.get('channel_settings') or {}):
                # Saved before there was an Autofocus channel.
                acq.adopt_af_channel(self.channel_settings,
                                     d.get('af_channel', 'BF'),
                                     bool(d.get('af_each_cycle', True)))
            af = d.get('af_config', {})
            self.af_config = AutofocusConfig(
                z_bottom_um=float(af.get('z_bottom_um', 0.0)),
                z_top_um=float(af.get('z_top_um', 200.0)),
                step_um=float(af.get('step_um', 10.0)),
                channel=AF_CHANNEL)
            if d.get('surface'):
                self.surface.from_dict(d['surface'])
            self.protocol_positions = [dict(p) for p in d.get('positions', [])]
            self.af_each_cycle_on = self._af_cs().enabled
            if d.get('af_method') in acq.AF_METHODS:
                self.af_method = d['af_method']
            self.surface.anchor_channel = AF_CHANNEL
            self.use_surface_on = bool(d.get('use_surface', True))
            self.use_z_offsets_on = bool(d.get('use_z_offsets', True))
            self.no_plate_on = bool(d.get('no_plate', False))
            if d.get('focus_mode') in experiment.FOCUS_MODES:
                self.wiz_focus_mode = d['focus_mode']
            if 'focus_moves' in d:
                self.focus_moves = dict(d.get('focus_moves') or {})
            if 'well_centres' in d:
                self.well_centres = dict(d.get('well_centres') or {})
            self.af_every_n = max(int(d.get('af_every_n', 1)), 1)
            self.zplan.update(d.get('zplan') or {})
            self.zstack_optout = dict(d.get('zstack_optout') or {})
            self.compose_on = bool(d.get('compose_on', False))
            self.stitch_on = bool(d.get('stitch_on', False))
            if d.get('run_shading') in online_processing.SHADING_MODES:
                self.run_shading = d['run_shading']
            if d.get('stitch_ref') in list(acq.CHANNELS) + ['auto']:
                self.stitch_ref = d['stitch_ref']
            self.post_process_on = bool(d.get('post_process_on', True))
            self.post_video_on = bool(d.get('post_video_on', True))
            # (A protocol from before it has none: the panel is left as it is.)
            self.flat_from_settings({'field_flatten': d.get('field_flatten')})
            self.positions_objective = (d.get('positions_objective')
                                        or d.get('objective_name') or '')
            self.travel_clearance_um = float(d.get('travel_clearance_um', 500.0))
            # The data folder is the user's own setting: a loaded
            # configuration (perhaps someone else's) does not change it.
            lw_name = d.get('labware_name')
            if lw_name and self.labware_lib.get(lw_name) is None and \
                    d.get('labware_def'):
                try:
                    lw_def = labware_defs.labware_from_dict(d['labware_def'])
                    if not labware_defs.validate_labware(lw_def)[0]:
                        self.labware_lib.save(lw_def)
                        self.labware_options = self.labware_lib.names()
                except Exception:
                    pass
            if lw_name and self.labware_lib.get(lw_name) is not None:
                self.select_labware(lw_name)
            # Place everything by its plate coordinates: now if the plate
            # is already calibrated, otherwise when it is.
            self._pending_plate_rel = None
            snap = d.get('plate_rel')
            located = self._plate_located()
            if snap and not self.no_plate_on:
                if located:
                    self._plate_anchored_restore(snap)
                else:
                    self._pending_plate_rel = snap
            ids = self.root.ids
            ids.protocol_cycles_input.text = str(d.get('cycles', '1'))
            ids.protocol_interval_input.text = str(d.get('interval_min', '5'))
            self.protocol_name = 'protocol1' if name.startswith('_') else name
            self.protocol_loaded = '' if name.startswith('_') else name
            self._sync_channel_fields()
            self._sync_af_fields()
            self._refresh_surface_info()
            self._refresh_positions()
            self._persist()
            self._set_status(
                f'"{name}" loaded. ' + (
                    'Positions placed on the calibrated plate. '
                    if (snap and located) else
                    'Calibrate the plate next: the positions will follow '
                    'it. ') + 'Then use "Update focus" (wizard step 7).'
                + (f' NOTE: it was set up with {self.positions_objective}; '
                   f'the objective selected now is '
                   f'{self.objective_name or "not set"}.'
                   if self.positions_objective and
                   self.positions_objective != self.objective_name else ''))
        except Exception as e:
            self._set_status(f'Protocol load failed: {e}')

    def apply_channel_fields_quiet(self):
        try:
            self.apply_channel_fields()
        except Exception:
            pass

    def goto_center(self):
        if not self.stage_connected:
            return
        self._bg(lambda: (self.hw.stage.xycenter()))

    def rehome(self):
        if not self.stage_connected:
            return
        self._bg(self.hw.home_and_center, status_cb=self._set_status,
                 busy_job=True)

    def set_a1_here(self):
        """Calibrate the plate map: current stage position = A1 center."""
        self.a1_stage_um = (self.stage_x_um, self.stage_y_um)
        self._persist()
        self._update_plate_marker()
        self._set_status(f'A1 set to X={self.stage_x_um / 1000:.2f} mm, '
                         f'Y={self.stage_y_um / 1000:.2f} mm')

    def on_well_selected(self, row: int, col: int, rel_x_mm: float, rel_y_mm: float):
        name = self.current_labware.get_well_name(row, col)
        self.selected_well_str = name

    def on_well_double_click(self, row: int, col: int, rel_x_mm: float, rel_y_mm: float):
        """Double-click on the plate navigator: move stage to that well."""
        lw = self.current_labware
        name = lw.get_well_name(row, col)
        self.selected_well_str = name
        if not self.stage_connected:
            self._set_status(f'{name}: stage not connected')
            return
        target = self.plate_rel_to_stage(rel_x_mm, rel_y_mm)
        if target is None:
            self._set_status('Calibrate the plate first (or "Set A1 = here")')
            return
        tx, ty = target
        self._set_status(f'Moving to {name}...')
        def _move():
            self.hw.move_xy(tx, ty)
            if self.use_surface_on:
                z = self.surface.z_at(tx, ty)
                if z is not None:
                    self.hw.move_z(z)
            self._set_status(f'At {name}')
        self._bg(_move)

    def on_plate_point_double_click(self, rel_x_mm: float, rel_y_mm: float,
                                    well=None):
        """Double-click on the zoomed-in plate navigator: move the stage
        to the exact point clicked (mm from the A1 center)."""
        where = (f'point in {self.current_labware.get_well_name(*well)}'
                 if well is not None else 'point on the plate')
        if well is not None:
            self.selected_well_str = self.current_labware.get_well_name(*well)
        if not self.stage_connected:
            self._set_status(f'{where}: stage not connected')
            return
        target = self.plate_rel_to_stage(rel_x_mm, rel_y_mm)
        if target is None:
            self._set_status('Calibrate the plate first (or "Set A1 = here")')
            return
        tx, ty = target
        if not acq.in_stage_bounds(tx, ty):
            self._set_status(f'{where}: outside the stage travel')
            return
        self._set_status(f'Moving to {where}...')
        def _move():
            self.hw.move_xy(tx, ty)
            if self.use_surface_on:
                z = self.surface.z_at(tx, ty)
                if z is not None:
                    self.hw.move_z(z)
            self._set_status(f'At {where}')
        self._bg(_move)

    def _img_cal_matrix(self, live: bool = False):
        """Current px-shift-per-stage-um 2x2 (binning compensated), or None.
        ``live``: in pixels of the frames handed out right now (binned
        while the Autofocus channel is lit), not of the saved images."""
        if not self.img_cal or not self.img_cal.get('A'):
            return None
        A = np.asarray(self.img_cal['A'], dtype=np.float64)
        cal_bin = max(int(self.img_cal.get('binning', 1)), 1)
        problem = acq.calibration_problem(
            A, self.base_um_per_px * cal_bin if self.base_um_per_px else None,
            self.img_handed or None)
        if problem:
            # A calibration that cannot be right (measured on a field the
            # shift could not be told from, or kept from another lens) is
            # not used: it would send double-clicks the wrong way and draw
            # the image on the plate map askew.
            self._discard_img_cal(problem)
            return None
        cur_bin = self._bin_now() if live else \
            acq.imaging_binning(self.channel_settings)
        return A * (cal_bin / cur_bin)

    def _discard_img_cal(self, why: str):
        self.img_cal = None
        self._img_cal_ok = False
        self._center_log(f'calibration DISCARDED: {why}')
        self._set_status(f'Centering calibration discarded: {why}. The next '
                         f'double-click measures it again.')
        try:
            self._persist()
        except Exception:
            pass

    def _bin_now(self) -> int:
        """Pixels a side summed into one in the frames handed out now (the
        binning of the channel that is lit)."""
        return max(int(getattr(self.hw, 'soft_bin', 1) or 1), 1)

    def _image_cal_sync(self, ch: str, explicit: bool = False) -> bool:
        """Blocking pixel->stage calibration from two probe moves.

        The probes are about an eighth of the field of view (large enough
        to measure precisely, small enough that the frames still overlap
        well). Drive backlash is taken up first and every measured move
        runs in the same direction, so lost motion does not end up in the
        measured scale."""
        D = float(min(max(0.12 * min(self._fov_um()), 50.0), 1000.0))
        B = XY_BACKLASH_UM
        self.hw.set_channel(ch, self._cs(ch))
        self.hw.move_xy_rel(-B, -B)
        self.hw.move_xy_rel(B, B)     # both axes now loaded in +
        time.sleep(0.3)
        f0 = self.hw.grab_fresh(2.0)
        self.hw.move_xy_rel(D, 0)
        time.sleep(0.2)
        f1 = self.hw.grab_fresh(2.0)
        self.hw.move_xy_rel(0, D)
        time.sleep(0.2)
        f2 = self.hw.grab_fresh(2.0)
        self.hw.move_xy_rel(-D - B, -D - B)   # back to the start,
        self.hw.move_xy_rel(B, B)             # arriving in + again
        sx = acq.measure_image_shift(f0, f1)
        sy = acq.measure_image_shift(f1, f2)
        said = (f'probes of {D:.0f} um: X moved the image '
                + (f'({sx[0]:+.0f}, {sx[1]:+.0f}) px, response {sx[2]:.2f}'
                   if sx else 'unmeasured')
                + ', Y moved it '
                + (f'({sy[0]:+.0f}, {sy[1]:+.0f}) px, response {sy[2]:.2f}'
                   if sy else 'unmeasured'))
        if (sx is None or sy is None or sx[2] < 0.15 or sy[2] < 0.15 or
                (abs(sx[0]) + abs(sx[1])) < 2 or (abs(sy[0]) + abs(sy[1])) < 2):
            self._cal_reason = ('the image shift could not be measured: '
                                'light and focus a field with features, and '
                                'check that the objective selected is the one '
                                'on the microscope (the probe moves are made '
                                'for it)')
            self._center_log(f'calibration FAILED ({said}): {self._cal_reason}')
            return False
        A = [[sx[0] / D, sy[0] / D], [sx[1] / D, sy[1] / D]]
        cur_bin = self._bin_now()
        # A mirror is only refused at a double-click; "Auto-calibrate" and
        # "Measure the lens" are asked for and may find a new one.
        problem = acq.calibration_problem(
            A, self.base_um_per_px * cur_bin if self.base_um_per_px else None,
            None if explicit else (self.img_handed or None))
        if problem:
            self._cal_reason = problem
            self._center_log(f'calibration REJECTED ({said}): {problem}')
            return False
        self._center_log(f'calibration accepted ({said})')
        self.img_handed = int(np.sign(np.linalg.det(np.asarray(A))))
        self.img_cal = {'A': A, 'binning': cur_bin}
        self._img_cal_ok = True
        self._lens_measured_at = time.time()
        self._persist()
        return True

    def calibrate_image_motion(self):
        """Solve the exact pixel->stage mapping (scale, direction, rotation)
        by moving the stage ~100 um in X then Y and measuring the image
        shift with phase correlation. Needs a lit, feature-rich field."""
        if not (self.stage_connected and self.camera_connected):
            self._set_status('Image calibration needs stage + camera')
            return
        ch = self.live_channel if self.live_channel in LIVE_CHANNELS else self.selected_channel
        def _job():
            if self._image_cal_sync(ch, explicit=True):
                A = np.asarray(self.img_cal['A'])
                scale = 1.0 / float(np.linalg.norm(A[:, 0]))
                self._set_status(f'Image motion calibrated: {scale:.3f} um/px')
            else:
                self._set_status(f'Image calibration FAILED: {self._cal_reason}. '
                                 'Need a lit field '
                                 'with visible features (try focusing first)')
        self._bg(_job, busy_job=True)

    def on_live_double_click(self, fx: float, fy: float):
        """Double-click on the live image drawn on the plate map: the
        same centering as on the camera view."""
        f = self.latest_frame
        if f is None:
            return
        h, w = f.shape[:2]
        if self._roi_box:
            x0, y0, x1, y1 = self._roi_box
            w, h = x1 - x0, y1 - y0
        self._viewport_double_click(fx * w, fy * h)

    def _lens_hint(self) -> str:
        """A sentence for the status line when the measured image scale is
        not that of the selected objective, else ''."""
        try:
            A = self._img_cal_matrix()
            if A is None or not self.base_um_per_px:
                return ''
            um = 1.0 / float(np.linalg.norm(A[:, 0]))       # per pixel now
            sel = self.effective_um_per_px()
            if abs(um / sel - 1.0) <= 0.2:
                return ''
            b = max(sel / self.base_um_per_px, 1.0)
            best, best_d = None, None
            for name, obj in self.objectives.items():
                try:
                    nom = (CAMERA_PIXEL_UM * float(obj['focal_length'])
                           / TUBE_FOCAL_MM) * b
                    mag = float(obj.get('magnification'))
                except Exception:
                    continue
                d = abs(float(np.log(um / nom)))
                if best_d is None or d < best_d:
                    best, best_d = mag, d
            fits = f', which fits a {best:g}x objective' \
                if best is not None else ''
            return (f' THE IMAGE SCALE MEASURES {um:.3f} um/px{fits}, but '
                    f'"{self.objective_name}" ({sel:.3f} um/px) is '
                    f'selected: select the objective that is on the '
                    f'microscope.')
        except Exception:
            return ''

    def _center_log(self, msg: str):
        """Append to logs/centering.log: what each double-click did."""
        try:
            os.makedirs(LOGS_DIR, exist_ok=True)
            with open(os.path.join(LOGS_DIR, 'centering.log'), 'a',
                      encoding='utf-8') as f:
                f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")}  {msg}\n')
        except Exception:
            pass

    # After a centering the picture has only just changed under the mouse:
    # a double-click in this time would repeat the move from where the
    # mouse still is, not go to something the user has seen and chosen.
    CENTER_REST_S = 0.8

    def on_image_double_click(self, dx_px: float, dy_px: float):
        """Double-click on the live image: bring the clicked point to the
        center.

        One double-click is one centering: clicks that arrive while the
        stage is still on its way, or in the moment after it, are ignored.

        The move is planned from the calibrated pixel->stage mapping and
        made as ONE straight move to the point. Afterwards it is checked
        in the picture (how far the image moved; where the clicked spot
        is now):

        - The spot is a little off center (backlash): one small trim,
          never a repeat of the move (acq.trim_allowed).
        - The image moved much further than planned: the calibration is
          not that of the lens on the microscope. It is corrected by what
          was measured and the rest of the way is made with it.
        - Until the calibration has been seen to be right once in this
          session, a LONG move is made in two parts, the first (about
          15 % of the field) measured, so that a wrong calibration cannot
          throw the point out of view. After that: one move.

        Every double-click is recorded in logs/centering.log."""
        if not self.stage_connected or self.worker_busy:
            return
        if getattr(self, '_centering', False):
            self._center_log(f'click ({dx_px:+.0f}, {dy_px:+.0f}) px '
                             f'IGNORED: a centering move is under way')
            return
        since = time.time() - getattr(self, '_center_done_t', 0.0)
        if since < self.CENTER_REST_S:
            self._center_log(f'click ({dx_px:+.0f}, {dy_px:+.0f}) px '
                             f'IGNORED: {since:.2f} s after the last '
                             f'centering')
            return
        self._centering = True
        self._set_status('Centering...')
        ch = self.live_channel if self.live_channel in LIVE_CHANNELS else self.selected_channel
        target_px = np.array([-dx_px, -dy_px], dtype=np.float64)

        class _Refused(Exception):
            pass

        def _job():
            try:
                _center()
            except _Refused as e:
                self._center_log(f'click ({dx_px:+.0f}, {dy_px:+.0f}) px '
                                 f'REFUSED: {e}')
                self._discard_img_cal(str(e))
            except Exception as e:
                self._center_log(f'click ({dx_px:+.0f}, {dy_px:+.0f}) px '
                                 f'ERROR {type(e).__name__}: {e}')
                self._set_status(f'Centering failed: {e}')
            finally:
                self._center_done_t = time.time()
                self._centering = False

        def _leg(shift_px, A):
            """Move the stage so the image shifts by ``shift_px``; returns
            (stage move, frame after the stage has come to rest, arrived)."""
            s = np.linalg.solve(A, np.asarray(shift_px, dtype=np.float64))
            # A point in the picture is never further away than the
            # picture is wide: a longer move comes from a calibration
            # that is wrong, and is not made.
            limit = float(np.hypot(*self._fov_um()))
            if float(np.linalg.norm(s)) > limit:
                raise _Refused(
                    f'the calibration asked for a move of ({s[0]:+.0f}, '
                    f'{s[1]:+.0f}) um, more than the field of view '
                    f'({limit:.0f} um across)')
            self.hw.move_xy_rel(float(s[0]), float(s[1]))
            arrived = self.hw.xy_arrived()
            # Two new frames after the stage is at rest: the first may
            # have been exposed while it was still moving.
            return s, self.hw.grab_settled(settle_s=0.2, timeout_s=1.5), arrived

        def _measured(fa, fb, planned_px):
            """(image shift px, shift / plan, text for the log)."""
            m = None
            if fa is not None and fb is not None and fa.shape == fb.shape:
                m = acq.measure_image_shift(fa, fb)
            if m is None:
                return None, None, 'image shift not measurable'
            k = acq.centering_scale(planned_px, m[:2])
            if m[2] < 0.15 or k is None:
                return None, None, (f'image shift not measurable '
                                    f'(response {m[2]:.2f})')
            if not acq.shift_direction_agrees(planned_px, m[:2]):
                if m[2] >= 0.3:
                    raise _Refused(
                        f'the image moved ({m[0]:+.0f}, {m[1]:+.0f}) px for '
                        f'a planned ({planned_px[0]:+.0f}, '
                        f'{planned_px[1]:+.0f}) px: in another direction')
                return None, None, (f'image moved ({m[0]:+.0f}, {m[1]:+.0f}) '
                                    f'px, not in the planned direction '
                                    f'(response {m[2]:.2f}): not used')
            return (np.array(m[:2]), k,
                    f'image moved ({m[0]:+.0f}, {m[1]:+.0f}) px = '
                    f'{k:.2f} x plan (response {m[2]:.2f})')

        def _center():
            if self._img_cal_matrix(True) is None:
                self._set_status('First double-click: calibrating image '
                                 'motion (two short probe moves)...')
                if not self._image_cal_sync(ch):
                    self._set_status(f'Centering calibration FAILED '
                                     f'({self._cal_reason}) - light a '
                                     'featured field and try again')
                    return
            A = self._img_cal_matrix(True)
            try:
                np.linalg.solve(A, target_px)
            except np.linalg.LinAlgError:
                self._set_status('Centering: calibration degenerate - recalibrate')
                return
            f0 = self.hw.grab_fresh(1.0)
            p0 = self.hw.get_pos()
            log = f'click ({dx_px:+.0f}, {dy_px:+.0f}) px'
            note = ''
            if f0 is None or f0.ndim != 2:
                # No picture to measure with: the planned move, unchecked.
                s, _f, arrived = _leg(target_px, A)
                self._center_log(log + f'  no frame: moved ({s[0]:+.1f}, '
                                       f'{s[1]:+.1f}) um unchecked')
                self._set_status(f'Centered: moved dx={s[0]:.0f}, '
                                 f'dy={s[1]:.0f} um (not checked: no image)')
                return
            h, w = f0.shape
            cx, cy = w / 2.0, h / 2.0
            dist = float(np.linalg.norm(target_px))
            first = 0.15 * min(h, w)
            # ONE move, straight to the point. Only while the calibration
            # has not yet been seen to be right in this session (after the
            # start, or a change of objective) does a long move begin with
            # a first part that is measured: a calibration that is not the
            # lens's would otherwise throw the point out of view.
            proven = getattr(self, '_img_cal_ok', False)
            part = target_px * (first / dist) \
                if (dist > 1.5 * first and not proven) else target_px
            s, f1, arrived = _leg(part, A)
            log += (f'  first move ({s[0]:+.1f}, {s[1]:+.1f}) um for '
                    f'({part[0]:+.0f}, {part[1]:+.0f}) px, arrived {arrived}')
            seen, k, said = (None, None, 'too short to measure')
            if abs(part[0]) > 0.4 * w or abs(part[1]) > 0.4 * h:
                said = 'too far to measure (little overlap)'
            elif float(np.linalg.norm(part)) >= 40.0:
                seen, k, said = _measured(f0, f1, part)
            log += '  ' + said
            if seen is not None and k < 0.3:
                # The image has hardly moved. Either the frame is still
                # the view from before the move, or the move was lost in
                # the drive's backlash: look once more, then go by the
                # plan rather than by a picture that cannot be trusted.
                f1 = self.hw.grab_settled(settle_s=0.4, timeout_s=1.5)
                seen, k, said = _measured(f0, f1, part)
                log += f'  looked again: {said}'
                if seen is not None and k < 0.3:
                    seen, k = None, None
            last_px, last_f = part, f1
            # Further than planned: backlash can only make a move shorter,
            # so the calibration is not that of this lens. Shorter than
            # planned by more than backlash can swallow (40 um of travel):
            # the same, the other way round.
            short_um = 0.0 if k is None else \
                (1.0 - k) * float(np.linalg.norm(s))
            off = seen is not None and arrived and (
                k > 1.3 or (k < 0.75 and short_um > 40.0))
            if seen is not None and arrived and 0.8 <= k <= 1.2:
                self._img_cal_ok = True
            if off:
                # It is put right by what was just measured (no extra
                # moves) and checked again at the next double-click.
                A = A * k
                try:
                    stored = np.asarray(self.img_cal['A'], dtype=np.float64)
                    self.img_cal = {'A': (stored * k).tolist(),
                                    'binning': self.img_cal.get('binning', 1)}
                    self._persist()
                except Exception:
                    pass
                self._img_cal_ok = False
                note = (f' (the image moved {k:.2g} times as far as '
                        f'calibrated: calibration corrected)'
                        + self._lens_hint())
                log += f'  CALIBRATION SCALED by {k:.2f}'
            rest = target_px - (seen if seen is not None else part)
            if arrived and float(np.linalg.norm(rest)) > 3.0 and (
                    part is not target_px or off):
                # The rest of the way, from where the image really is. (A
                # short move that went as planned is left to the trim.)
                s2, f2, arrived = _leg(rest, A)
                log += (f'  then ({s2[0]:+.1f}, {s2[1]:+.1f}) um for '
                        f'({rest[0]:+.0f}, {rest[1]:+.0f}) px, '
                        f'arrived {arrived}')
                last_px, last_f = rest, f2
            # The clicked spot itself: is it at the center now?
            found = None
            if last_f is not None and last_f.shape == f0.shape:
                found = acq.locate_patch(f0, (cx + dx_px, cy + dy_px),
                                         last_f, (cx, cy))
            if found is None:
                log += '  spot not found for the check'
            else:
                resid = np.array([found[0] - cx, found[1] - cy])
                err = float(np.linalg.norm(resid))
                log += (f'  spot off by ({resid[0]:+.0f}, {resid[1]:+.0f}) '
                        f'px, score {found[2]:.2f}')
                # 25 um of travel, in pixels: what backlash may eat.
                floor = 25.0 * float(np.linalg.norm(A[:, 0]))
                if found[2] >= 0.6 and acq.trim_allowed(
                        last_px, resid, min(h, w), arrived, floor_px=floor):
                    trim = np.linalg.solve(A, -resid)
                    self.hw.move_xy_rel(float(trim[0]), float(trim[1]))
                    self.hw.xy_arrived()
                    note += f' (trimmed {err:.0f} px)'
                    log += f'  trimmed ({trim[0]:+.1f}, {trim[1]:+.1f}) um'
                elif err > 3.0:
                    log += '  not trimmed'
                if found[2] >= 0.6 and err <= 0.03 * min(h, w) and arrived:
                    self._img_cal_ok = True     # it landed where planned
            p1 = self.hw.get_pos()
            log += (f'  stage moved ({p1[0] - p0[0]:+.1f}, '
                    f'{p1[1] - p0[1]:+.1f}) um in all')
            self._center_log(log)
            self._set_status(f'Centered: moved dx={p1[0] - p0[0]:.0f}, '
                             f'dy={p1[1] - p0[1]:.0f} um{note}')
        self._bg(_job)

    def toggle_invert(self, which: str):
        if which == 'plate_x':
            self.plate_sign_x *= -1.0
        elif which == 'plate_y':
            self.plate_sign_y *= -1.0
        elif which == 'img_x':
            self.img_sign_x *= -1.0
        elif which == 'img_y':
            self.img_sign_y *= -1.0
        self._persist()
        self._set_status(f'Inverted {which}')

    # ---------------------------------------------------------- autofocus

    def _sync_af_fields(self):
        if not self.root:
            return
        ids = self.root.ids
        ids.af_bottom_input.text = f'{self.af_config.z_bottom_um:g}'
        ids.af_top_input.text = f'{self.af_config.z_top_um:g}'
        ids.af_step_input.text = f'{self.af_config.step_um:g}'

    def af_set_bottom_here(self):
        self.af_config.z_bottom_um = self.stage_z_um
        self._sync_af_fields()
        self._persist()
        self._set_status(f'AF bottom = {self.stage_z_um:.1f} um')

    def af_set_top_here(self):
        self.af_config.z_top_um = self.stage_z_um
        self._sync_af_fields()
        self._persist()
        self._set_status(f'AF top = {self.stage_z_um:.1f} um')

    def af_apply_fields(self):
        ids = self.root.ids
        self.af_config.z_bottom_um = self._f(ids.af_bottom_input.text,
                                             self.af_config.z_bottom_um)
        self.af_config.z_top_um = self._f(ids.af_top_input.text,
                                          self.af_config.z_top_um)
        self.af_config.step_um = self._f(ids.af_step_input.text,
                                         self.af_config.step_um)
        self._persist()

    def cycle_af_method(self):
        """Step to the next autofocus algorithm (two-pass / global fit)."""
        methods = acq.AF_METHODS
        i = methods.index(self.af_method) if self.af_method in methods else -1
        self.af_method = methods[(i + 1) % len(methods)]
        self._persist()

    @staticmethod
    def af_method_text(method: str) -> str:
        return 'AF method: ' + acq.AF_METHOD_LABELS.get(method, method)

    @staticmethod
    def af_range_text(bottom_txt: str, top_txt: str) -> str:
        try:
            rng = abs(float(top_txt) - float(bottom_txt))
            return f'Range thickness: {rng:.1f} um'
        except (TypeError, ValueError):
            return 'Range thickness: ?'

    def _save_af_template(self):
        try:
            if self.af_template is not None:
                os.makedirs(os.path.dirname(AF_TEMPLATE_PATH), exist_ok=True)
                np.save(AF_TEMPLATE_PATH, self.af_template)
        except Exception:
            pass

    def af_set_anchor_here(self):
        """The autofocus point used to re-reference every cycle (uses the
        designated AF channel). Also captures an in-focus reference image
        of this view for high-stability AF - you marked it in focus for a
        reason, so AF can return to exactly this appearance."""
        self.af_config.channel = self.af_channel
        self.surface.set_anchor(self.stage_x_um, self.stage_y_um,
                                self.af_channel, z_um=self.stage_z_um)
        self._af_window_follow()
        self._persist()
        self._refresh_surface_info()
        ch = self.af_channel
        where = (f'AF point set at X {self.stage_x_um / 1000:.3f}, '
                 f'Y {self.stage_y_um / 1000:.3f} mm, Z '
                 f'{self.stage_z_um:.1f} um: autofocus searches '
                 f'{self.af_config.z_bottom_um:.0f} to '
                 f'{self.af_config.z_top_um:.0f} um')
        self._set_status(where)
        def _capture():
            self.hw.set_channel(ch, self._cs(ch))
            time.sleep(0.3)
            frame = self.hw.grab_fresh(2.0)
            tpl = acq.make_focus_template(frame)
            if tpl is not None:
                self.af_template = tpl
                self._save_af_template()
                Clock.schedule_once(
                    lambda dt: setattr(self, 'live_channel', ch), 0)
                self._set_status(f'{where} (focus reference image '
                                 f'taken, {ch})')
            else:
                self._set_status(f'{where} (no reference image)')
        self._bg(_capture)

    def _anchor_af_cfg(self) -> AutofocusConfig:
        """The autofocus search at the AF point: the range and interval
        around the Z kept with the point (the Z it was set at, then the
        last focus found there), so the search always starts in range."""
        cfg = AutofocusConfig(z_bottom_um=self.af_config.z_bottom_um,
                              z_top_um=self.af_config.z_top_um,
                              step_um=self.af_config.step_um,
                              channel=AF_CHANNEL)
        z = self.surface.anchor_z
        return cfg if z is None else acq.af_window(z, cfg)

    def _af_window_follow(self):
        """Show the range where the next autofocus at the AF point will
        search (Bottom / Top follow the point's Z)."""
        z = self.surface.anchor_z
        if z is None:
            return
        w = acq.af_window(z, self.af_config)
        self.af_config.z_bottom_um = w.z_bottom_um
        self.af_config.z_top_um = w.z_top_um
        Clock.schedule_once(lambda dt: self._sync_af_fields(), 0)

    def af_goto_anchor(self):
        """Back to the AF point: X, Y and the Z kept with it."""
        if self.surface.anchor_xy is None:
            self._set_status('No AF anchor set')
            return
        x, y = self.surface.anchor_xy
        self._bg(self._safe_goto, x, y, self.surface.anchor_z)

    def run_af_test(self):
        """Test autofocus on the CURRENT field of view with the selected
        channel and the configured bottom/top/interval. Does not touch the
        focus surface."""
        if not (self.stage_connected and self.camera_connected):
            self._set_status('AF test needs stage + camera')
            return
        self.af_apply_fields()
        ch = self.af_channel
        cfg = AutofocusConfig(z_bottom_um=self.af_config.z_bottom_um,
                              z_top_um=self.af_config.z_top_um,
                              step_um=self.af_config.step_um,
                              channel=ch)
        def _job():
            t0 = time.time()
            def _pos(z):
                Clock.schedule_once(lambda dt: setattr(self, 'stage_z_um', z), 0)
            best, ok = acq.autofocus_sweep(self.hw, cfg, self._cs(ch),
                                           cancel=self.worker.cancel,
                                           status_cb=self._set_status,
                                           pos_cb=_pos,
                                           template=self.af_template,
                                           high_stability=self.high_stability_on,
                                           method=self.af_method)
            # Keep the AF channel lit so the image stream stays visible.
            Clock.schedule_once(lambda dt: setattr(self, 'live_channel', ch), 0)
            dt_s = time.time() - t0
            if best is None:
                self._set_status('AF test canceled')
            elif ok:
                self._set_status(f'AF TEST: best focus z={best:.2f} um '
                                 f'({ch}, {dt_s:.1f} s)')
            else:
                self._set_status(f'AF TEST: LOW CONTRAST - parked mid-range '
                                 f'z={best:.1f} um ({dt_s:.1f} s)')
        self._bg(_job, busy_job=True)

    def run_af_cycle(self):
        """Move to the AF anchor, autofocus over the configured range, and
        update the focus surface so every map point follows the new focus."""
        if self.surface.anchor_xy is None:
            self._set_status('Set the AF anchor first')
            return
        self.af_apply_fields()
        def _job():
            x, y = self.surface.anchor_xy
            ch = AF_CHANNEL
            self._set_status('AF cycle: moving to anchor...')
            self.hw.move_xy(x, y)
            cfg = self._anchor_af_cfg()
            def _pos(z):
                Clock.schedule_once(lambda dt: setattr(self, 'stage_z_um', z), 0)
            best, ok = acq.autofocus_checked(
                self.hw, cfg, self._cs(ch), cancel=self.worker.cancel,
                status_cb=self._set_status, pos_cb=_pos,
                template=self.af_template,
                high_stability=self.high_stability_on, method=self.af_method)
            # Keep the AF channel lit so the image stream stays visible.
            Clock.schedule_once(lambda dt: setattr(self, 'live_channel', ch), 0)
            if best is None:
                self._set_status('Autofocus canceled')
                return
            if not ok:
                self._set_status(
                    f'AF: NO FOCUS FOUND between '
                    f'{cfg.z_bottom_um:.0f} and {cfg.z_top_um:.0f} um or '
                    f'just beyond (low contrast, or focus is outside the '
                    f'range) - focus surface NOT changed')
                return
            if self.surface.ref_z is None:
                self.surface.set_reference_z(best)
            else:
                self.surface.update_cycle(best)
            self._af_window_follow()
            self._persist()
            Clock.schedule_once(lambda dt: self._refresh_surface_info(), 0)
            self._set_status(f'AF done: best focus z={best:.2f} um '
                             f'(drift {self.surface.drift_um:+.1f} um)')
        self._bg(_job, busy_job=True)

    # ------------------------------------------------------ focus surface

    def _refresh_surface_info(self):
        s = self.surface
        if s.anchor_xy is None:
            self.surface_info = 'Surface: no anchor'
            return
        z = f'{s.current_z:.1f}' if s.current_z is not None else '?'
        self.surface_info = (f'Surface: anchor ({s.anchor_xy[0] / 1000:.2f}, '
                             f'{s.anchor_xy[1] / 1000:.2f}) mm [{s.anchor_channel}]  '
                             f'z={z} um  drift {s.drift_um:+.1f} um  '
                             f'{len(s.points)} points')

    def surface_add_point_here(self):
        """Record the current position/focus as a surface point. Offsets are
        stored relative to the anchor focus, so each AF cycle updates them."""
        if self.surface.current_z is None:
            self._set_status('Run an AF cycle first to reference the surface')
            return
        self.surface.add_point(self.stage_x_um, self.stage_y_um, self.stage_z_um)
        self._persist()
        self._refresh_surface_info()
        self._set_status(f'Surface point added ({len(self.surface.points)} total)')

    def surface_clear_points(self):
        self.surface.clear_points()
        self._persist()
        self._refresh_surface_info()

    def surface_goto_here_z(self):
        """Move Z to the surface focus for the current XY."""
        z = self.surface.z_at(self.stage_x_um, self.stage_y_um)
        if z is None:
            self._set_status('Surface not referenced yet')
            return
        self._bg(self.hw.move_z, z)

    # ------------------------------------------------------------ shading

    def capture_shading_reference(self):
        """Capture a flat-field reference for the selected channel. Point the
        optics at an empty/uniform field first."""
        ch = self.selected_channel
        if ch not in CHANNELS:
            self._set_status('Shading references are for the imaged colours: '
                             'select one (the Autofocus channel is not '
                             'imaged)')
            return
        def _job():
            self._set_status(f'Shading: capturing reference for {ch}...')
            self.hw.set_channel(ch, self._cs(ch))
            time.sleep(0.3)
            ok = self.shading.capture_reference(self.hw, ch)
            self.hw.leds_off()
            Clock.schedule_once(lambda dt: self._refresh_shading_info(), 0)
            self._set_status(f'Shading reference for {ch} '
                             f'{"captured" if ok else "FAILED"}')
        self._bg(_job, busy_job=True)

    def _shading_planes(self, channel: str | None = None):
        """The acquisition z-stack planes for ``channel`` around the marked
        focus Z (exactly what run_z_stack will visit), or None."""
        if self.shading_focus_z is None:
            return None
        ch = channel or self.selected_channel
        cs = self._cs(ch)
        if self.root and ch == self.selected_channel:
            ids = self.root.ids   # use what is typed, even if not applied
            cs.zstack.range_um = self._f(ids.zstack_range_input.text,
                                         cs.zstack.range_um)
            cs.zstack.step_um = self._f(ids.zstack_step_input.text,
                                        cs.zstack.step_um)
            cs.z_offset_um = self._f(ids.zoffset_input.text, cs.z_offset_um)
        return acq.zstack_planes(self.shading_focus_z, cs,
                                 self.use_z_offsets_on, force_stack=True)

    def shading_focus_here(self):
        """Step 1 (labware IN, sample in focus): mark the focus Z the
        acquisition z-stack will be centered on."""
        self.shading_focus_z = float(self.stage_z_um)
        self._persist()
        self._refresh_shading_info()
        self._set_status(f'Shading: focus Z = {self.shading_focus_z:.1f} um. '
                         f'Now remove the labware and capture.')

    def capture_shading_stack(self):
        """Step 2 (labware REMOVED): capture a flat-field reference at every
        plane of the selected channel's acquisition z-stack (z-stack range /
        step and colour Z offset around the marked focus Z) - the same
        planes the run will acquire. Confirms first."""
        if not (self.stage_connected and self.camera_connected):
            self._set_status('Shading stack needs stage + camera')
            return
        zs = self._shading_planes()
        if zs is None:
            self._set_status('Shading: focus on the sample (labware in) and '
                             'press "Focus Z = here" first')
            return
        ch = self.selected_channel
        from kivy.uix.button import Button
        box = BoxLayout(orientation='vertical', spacing=6, padding=6)
        planes = ', '.join(f'{z:.1f}' for z in zs[:12]) + \
            (' ...' if len(zs) > 12 else '')
        msg = Label(text=(f'Remove the labware so the field is empty.\n\n'
                          f'{ch}: {len(zs)} planes, {zs[0]:.1f} to '
                          f'{zs[-1]:.1f} um\n({planes})\n\n'
                          f'These are the planes the {ch} z-stack acquires '
                          f'around focus Z {self.shading_focus_z:.1f} um.'),
                    halign='center', valign='middle', font_size='12sp')
        msg.bind(size=lambda w, s: setattr(w, 'text_size', s))
        box.add_widget(msg)
        btns = BoxLayout(size_hint_y=None, height='36dp', spacing=6)
        go, no = Button(text='Labware removed - capture'), Button(text='Cancel')
        btns.add_widget(go)
        btns.add_widget(no)
        box.add_widget(btns)
        popup = Popup(title='Capture shading Z-stack', content=box,
                      size_hint=(None, None), size=('440dp', '300dp'))
        focus_z = self.shading_focus_z

        def _job():
            self.hw.set_channel(ch, self._cs(ch))
            time.sleep(0.3)
            ok = self.shading.capture_reference_stack(
                self.hw, ch, zs, cancel=self.worker.cancel,
                status_cb=self._set_status, return_z=focus_z)
            Clock.schedule_once(lambda dt: self._refresh_shading_info(), 0)
            if not ok:
                self._set_status(f'Shading Z-stack for {ch} FAILED/canceled '
                                 f'(previous reference kept)')
            elif self.shading.last_structure > self.shading.STRUCTURE_WARN:
                self._set_status(
                    f'Shading Z-stack for {ch} captured, BUT the field does '
                    f'not look empty (detail {self.shading.last_structure:.1%})'
                    f' - is the labware still in? Recapture if so.')
            else:
                self._set_status(f'Shading Z-stack for {ch} captured: '
                                 f'{len(zs)} planes {zs[0]:.1f}-{zs[-1]:.1f} um')

        def _go(*_):
            popup.dismiss()
            self._bg(_job, busy_job=True)

        go.bind(on_press=_go)
        no.bind(on_press=popup.dismiss)
        popup.open()

    def _sync_shading_fields(self):
        self._refresh_shading_info()

    def _refresh_shading_info(self):
        if self.shading.active_set != self.shading_set or \
                not self.shading_where:
            self._refresh_shading_sets()   # (a set was made by a first save)
        ch = self.selected_channel
        info = 'Stored: ' + self.shading.describe(ch)
        mode = self.live_shading
        if mode == 'off':
            live = 'Live: off (raw images)'
        elif mode == 'auto' and ch in acq.TRANSMITTED_CHANNELS:
            live = f'Live: {ch} measured from each field by Quark'
        elif self.shading.has_reference(ch):
            live = f'Live: {ch} reference divided out'
        else:
            live = f'Live: {ch} has no reference, shown raw'
        info = live + '\n' + info
        zs = None
        try:
            zs = self._shading_planes(ch)
        except Exception:
            pass
        if zs is None:
            plan = 'Focus Z not marked'
        else:
            cs = self._cs(ch)
            plan = (f'Will capture {len(zs)} planes {zs[0]:.1f}-{zs[-1]:.1f} um'
                    f' (focus {self.shading_focus_z:.1f}'
                    f'{", z-stack OFF for " + ch if not cs.zstack.enabled else ""})')
        self.shading_info = f'{plan}\n{info}'

    def toggle_shading(self, active: bool):
        self.set_live_shading('reference' if active else 'off')

    LIVE_SHADING_MODES = ('off', 'reference', 'auto')
    LIVE_SHADING_LABELS = {'off': 'Off (raw images)',
                           'reference': 'Reference image',
                           'auto': 'Automatic (Quark, each field)'}

    def live_shading_label(self, mode: str) -> str:
        return self.LIVE_SHADING_LABELS.get(mode, 'Off (raw images)')

    def set_live_shading(self, label_or_mode: str, quiet: bool = False):
        """Shading correction of the live image: an option, off unless it
        is chosen. 'reference' divides each colour's stored reference out;
        'auto' has Quark measure each transmitted-light field from itself
        (fluorescence colours: their reference, if they have one)."""
        mode = {v: k for k, v in self.LIVE_SHADING_LABELS.items()}.get(
            label_or_mode, label_or_mode)
        if mode not in self.LIVE_SHADING_MODES:
            return
        changed = mode != self.live_shading
        self.live_shading = mode
        self.shading_on = mode == 'reference'
        self.shading.enabled = self.shading_on
        if mode == 'auto':
            import quark_stitch
            if not quark_stitch.available():
                self.live_shading = 'off'
                self.shading_on = self.shading.enabled = False
                if not quiet:
                    self._set_status('Automatic shading needs Quark: '
                                     + quark_stitch.why_unavailable())
                return
            if self.live_flat is None:
                self.live_flat = live_shading.LiveFlatField()
        elif self.live_flat is not None:
            self.live_flat.forget()
        if changed and not quiet:
            self._persist()
            self._set_status({
                'off': 'Live shading correction off: images as the camera '
                       'gives them',
                'reference': 'Live shading correction: each colour\'s '
                             'reference image is divided out',
                'auto': 'Live shading correction: Quark measures each '
                        'transmitted-light field (BF, PC, DF) from itself; '
                        'fluorescence colours use their reference image'}[mode])
        self._refresh_shading_info()

    def _live_correct(self, frame, ch: str):
        """The live frame with the live shading correction chosen (none by
        default)."""
        mode = self.live_shading
        if mode == 'off' or frame is None:
            return frame
        if mode == 'auto' and ch in acq.TRANSMITTED_CHANNELS \
                and self.live_flat is not None:
            if not self.worker_busy:
                fov = max(self._fov_um())
                self.live_flat.offer(frame, ch, (self.stage_x_um,
                                                 self.stage_y_um,
                                                 self.stage_z_um, fov))
            return self.live_flat.apply(frame, ch)
        if self.shading.has_reference(ch):
            return self.shading.apply(frame, ch, self.stage_z_um)
        return frame

    def _shading_for_jobs(self):
        """What a tile scan, live z-stack or the map's spiral divides out of
        its frames: the stored references when the live correction is on
        (in 'auto', Quark's stitch measures the shading of a tile scan from
        the tiles themselves)."""
        return self.shading if self.live_shading != 'off' else None

    def open_shading_tool(self):
        """The shading corrector window (shading_tool.py)."""
        import shading_tool
        shading_tool.open_shading_tool(self)

    def shading_reference_colours(self):
        return list(CHANNELS)

    def keep_shading_reference(self, ch: str, gain, note: str):
        """A gain map from the shading corrector as ``ch``'s reference,
        divided out of everything from now on (the live correction is set
        to Reference image if it was off; protocol runs use it with
        "Reference image")."""
        self.shading.set_measured(ch, gain, note)
        if self.live_flat is not None:
            self.live_flat.forget(ch)
        if self.live_shading == 'off':
            self.set_live_shading('reference', quiet=True)
        self._persist()
        self._refresh_shading_info()
        self._set_status(f'Shading reference of {ch}: {note}')

    def correct_folder_with_model(self, folder: str, kind: str, marks,
                                  fixed_gain, centre_first: bool = False):
        """Corrected copies of a folder's images with a shading model
        (shading_models.correct_folder), in the background."""
        import shading_models

        def _job():
            try:
                rec = shading_models.correct_folder(
                    folder, kind, marks, fixed_gain,
                    centre_from_first_mark=centre_first,
                    status_cb=self._set_status,
                    should_stop=self.worker.cancel.is_set)
                files = rec['files']
                if files:
                    b = sorted(v['uneven_before'] for v in files.values())
                    a = sorted(v['uneven_after'] for v in files.values())
                    said = (f'background unevenness {b[len(b) // 2] * 100:.1f} % '
                            f'-> {a[len(a) // 2] * 100:.1f} % (typical)')
                else:
                    said = 'no images corrected'
                self._set_status(
                    f'Shading-corrected copies of {len(files)} images in '
                    f"{rec['out_dir']}: {said}"
                    + (f"; {len(rec['skipped'])} skipped (see shading.json)"
                       if rec['skipped'] else '')
                    + ('; STOPPED' if rec.get('stopped') else ''))
            except Exception as e:
                self._set_status(f'Correcting the folder failed: {e}')
        self._bg(_job, busy_job=True)

    GENERAL_SET_LABEL = 'General (all users)'

    def _refresh_shading_sets(self):
        """The list of reference sets for the lens in use, and where a new
        reference will be saved."""
        sh = self.shading
        self.shading_set = sh.active_set
        self.shading_set_labels = [self.GENERAL_SET_LABEL] + sh.user_sets()
        lens = self.objective_name or 'no lens selected'
        if sh.active_set:
            where = (f'New references are saved to your set '
                     f'"{sh.active_set}" ({lens}). Colours without one in '
                     f'it use the general reference.')
        elif sh.can_write_general():
            where = (f'New references are saved as the GENERAL ones of '
                     f'{lens}, for all users. For a sample of your own, make '
                     f'a set below.')
        else:
            where = (f'The general references of {lens} are set by the '
                     f'administrator. Yours go to a set of your own: make '
                     f'one below (else "my references" is used).')
        self.shading_where = where

    def shading_set_label(self, name: str) -> str:
        return name or self.GENERAL_SET_LABEL

    def set_shading_set(self, label: str):
        """Choose the user's own reference set, or the general references
        only."""
        name = '' if label == self.GENERAL_SET_LABEL else label
        if name == self.shading.active_set:
            return
        self.shading.set_library(active_set=name)
        if self.live_flat is not None:
            self.live_flat.forget()
        self._refresh_shading_sets()
        self._refresh_shading_info()
        self._persist()
        self._set_status('Shading references: ' + (
            f'your set "{name}" over the general ones' if name
            else 'the general ones of this lens'))

    def new_shading_set(self, name: str):
        name = (name or '').strip()
        if not name:
            self._set_status('Type a name for the set first (the sample, '
                             'the dish, ...)')
            return
        made = self.shading.new_set(name)
        self._refresh_shading_sets()
        self._refresh_shading_info()
        self._persist()
        self._set_status(f'Your reference set "{made}" for '
                         f'{self.objective_name or "this lens"}: references '
                         f'you take now are saved in it')

    def delete_shading_set(self):
        name = self.shading.active_set
        if not name:
            self._set_status('Choose one of your own sets to delete (the '
                             'general references are not a set)')
            return
        self.shading.delete_set(name)
        self._refresh_shading_sets()
        self._refresh_shading_info()
        self._persist()
        self._set_status(f'Your reference set "{name}" deleted; the general '
                         f'references are in use')

    def shading_clear(self):
        """Forget the selected colour's shading reference (the one in use:
        your own, or the general one for the account that sets those)."""
        ch = self.selected_channel
        if not self.shading.has_reference(ch):
            self._set_status(f'{ch} has no shading reference for this lens')
            return
        src = self.shading.origin.get(ch, 'general')
        if src == 'general' and not self.shading.can_write_general():
            self._set_status(f'The general reference of {ch} is set by the '
                             f'administrator. Take your own in a set of '
                             f'yours: it is used instead.')
            return
        self.shading.clear(ch)
        self._refresh_shading_sets()
        self._refresh_shading_info()
        self._set_status(
            f'Shading reference of {ch} removed ('
            + ('general' if src == 'general' else f'your set "{src}"') + ')'
            + ('; the general one is in use again'
               if src != 'general' and self.shading.has_reference(ch) else ''))

    SHADING_HERE_GRID = 3          # fields a side around the stage
    SHADING_HERE_STEP = 0.6        # apart, as a part of the field of view

    def shading_measure_here(self):
        """Measure the selected colour's shading with no empty field: the
        stage visits a 3 x 3 pattern of fields around where it is (0.6 of a
        field apart, so neighbours overlap by 40 %) and goes back. Where two
        fields overlap, the same place of the sample is seen at two places
        in the field: the ratio of its brightness is the ratio of the light
        there, and all the overlaps together give the light over the whole
        field (shading_models.from_overlaps). When the overlaps cannot be
        matched, Quark finds the illumination the fields share instead
        (flat_field_from_tiles). The map is kept as the colour's reference.
        Works for every colour, fluorescence too."""
        import quark_stitch
        import shading_models
        ch = self.selected_channel
        if ch not in CHANNELS:
            self._set_status('Shading is measured for the imaged colours: '
                             'select one in Channel settings')
            return
        if not (self.stage_connected and self.camera_connected):
            self._set_status('Measuring the shading needs stage + camera')
            return
        if self.worker_busy:
            self._set_status('Busy: another acquisition is running')
            return
        n = int(self.SHADING_HERE_GRID)
        A = self._img_cal_matrix(True)
        fx, fy = (self.SHADING_HERE_STEP * v for v in self._fov_um())
        x0, y0, _ = self._stage_here()
        offsets = [((i - (n - 1) / 2.0) * fx, (j - (n - 1) / 2.0) * fy)
                   for j in range(n) for i in range(n)]
        was_lit = self.live_channel in LIVE_CHANNELS
        cancel = self.worker.cancel

        def _job():
            tiles, where = [], []
            try:
                self.hw.set_channel(ch, self._cs(ch))
                for k, (dx, dy) in enumerate(offsets):
                    if cancel.is_set():
                        break
                    self._set_status(f'Measuring the shading of {ch}: field '
                                     f'{k + 1} of {len(offsets)}...')
                    self.hw.move_xy(x0 + dx, y0 + dy)
                    f = self.hw.grab_settled(settle_s=0.2)
                    if f is not None and f.ndim == 2:
                        tiles.append(f)
                        where.append((dx, dy))
            finally:
                self.hw.move_xy(x0, y0)
                if not was_lit:
                    self.hw.leds_off()
            if cancel.is_set():
                self._set_status(f'Measuring the shading of {ch}: stopped')
                return
            if len(tiles) < 4:
                self._set_status(f'Measuring the shading of {ch} FAILED: '
                                 f'only {len(tiles)} fields from the camera')
                return
            self._set_status(f'Measuring the shading of {ch}: matching the '
                             f'overlaps of {len(tiles)} fields...')
            gain, said, why_not = None, '', ''
            try:
                shifts = {}
                for i in range(len(tiles)):
                    for j in range(i + 1, len(tiles)):
                        d_um = np.subtract(where[j], where[i])
                        pred = None if A is None else tuple(A @ d_um)
                        got = shading_models.pair_shift(tiles[i], tiles[j], pred)
                        if got is not None:
                            shifts[(i, j)] = got[:2]
                model = shading_models.from_overlaps(tiles, shifts)
                gain = shading_models.gain(model,
                                           shading_models.reduce(tiles[0]).shape)
                said = (f'measured from the overlaps of {len(tiles)} fields '
                        f"({model['pairs']} pairs, fit to "
                        f"{model['residual'] * 100:.1f} %)")
            except Exception as e:
                why_not = f'overlaps not usable ({e})'
            if gain is None and quark_stitch.available():
                try:
                    gain, info = quark_stitch.flat_field_from_tiles(tiles)
                    said = (quark_stitch.describe_shading(info)
                            + f' ({why_not})')
                except Exception as e:
                    why_not += f'; Quark: {e}'
            if gain is None:
                self._set_status(f'Shading of {ch} could not be measured '
                                 f'here: {why_not}. Try a place with more '
                                 f'to see in the field.')
                return
            note = (said + f', {len(tiles)} fields around x {x0 / 1000:.2f}, '
                    f'y {y0 / 1000:.2f} mm ({self.objective_name or "lens?"})')
            self.shading.set_measured(ch, gain, note)
            if self.live_flat is not None:
                self.live_flat.forget(ch)

            def _done(dt):
                if self.live_shading == 'off':
                    self.set_live_shading('reference', quiet=True)
                    self._persist()
                self._refresh_shading_info()
            Clock.schedule_once(_done, 0)
            self._set_status(f'Shading of {ch} {note}; now divided out of the '
                             f'live image (Shading correction: '
                             f'{self.live_shading_label("reference")})')
        self._bg(_job, busy_job=True)

    # ------------------------------------------------------- acquisitions

    def _tile_params(self):
        ids = self.root.ids
        rows = int(self._f(ids.tile_rows_input.text, 3))
        cols = int(self._f(ids.tile_cols_input.text, 3))
        overlap = self._f(ids.tile_overlap_input.text, 10.0)
        return max(rows, 1), max(cols, 1), min(max(overlap, 0.0), 60.0)

    def _fov_um(self) -> tuple[float, float]:
        # The field of view does not depend on the binning: the pixels
        # of the frame times how many camera pixels each one holds.
        scale = self.base_um_per_px
        if self.latest_frame is not None:
            b = max(int(getattr(self, '_live_bin', 1)), 1)
            h, w = (n * b for n in self.latest_frame.shape[:2])
        else:
            w = h = 1900
        return w * scale, h * scale

    def toggle_tile_scan(self, pattern: str = 'grid'):
        """Click-on/click-off: starts the tile scan, or cancels the running
        acquisition when pressed again."""
        if self.worker_busy:
            self.cancel_job()
            return
        self.run_tile_scan(pattern)

    def run_tile_scan(self, pattern: str = 'grid'):
        if not (self.stage_connected and self.camera_connected):
            self._set_status('Tile scan needs stage + camera')
            return
        if not self._lock_exposure_for_run('Tile scan'):
            return
        rows, cols, overlap = self._tile_params()
        fov_x, fov_y = self._fov_um()
        cx, cy, _ = self._stage_here()
        stitch = True
        total = None
        if pattern == 'spiral':
            # Endless spiral: runs until STOP or the stage's physical edges.
            positions = acq.spiral_positions_unbounded(cx, cy, fov_x, fov_y,
                                                       overlap_pct=overlap)
            stitch = False   # unbounded: tiles saved per-position instead
        else:
            positions = acq.tile_positions_grid(cx, cy, fov_x, fov_y,
                                                rows, cols, overlap_pct=overlap)
            total = len(positions)
        out_dir = acq.timestamp_dir(self._out_base(), f'tiles_{pattern}')
        self.quark_folder = out_dir
        use_surface = self.use_surface_on and self.surface.current_z is not None
        self._mosaic_reset()
        def _job():
            acq.run_tile_scan(self.hw, positions, self.channel_settings,
                              self.surface if use_surface else None,
                              self._shading_for_jobs(),
                              self.effective_um_per_px(), out_dir,
                              self.worker.cancel, status_cb=self._set_status,
                              use_channel_z_offsets=self.use_z_offsets_on,
                              total=total, stitch=stitch,
                              on_tile=self._mosaic_add,
                              save_format=self.save_format,
                              stitch_ref=self.stitch_ref)
            Clock.schedule_once(lambda dt: setattr(self, 'live_channel', 'OFF'), 0)
        self._bg(_job, busy_job=True)

    # ------------------- spiral overview on the plate map (no files)

    OVERVIEW_OVERLAP_PCT = 2.0     # fields just meet: nothing is stitched

    def toggle_overview_spiral(self):
        """Click-on / click-off, like the tile scan buttons."""
        if self.worker_busy:
            self.cancel_job()
            return
        self.run_overview_spiral()

    def run_overview_spiral(self):
        """Spiral outwards from here and leave every field on the plate
        map, all the imaged colours of a field in one picture. Nothing is
        saved: it is an overview of the sample to navigate by. Runs until
        STOP, the stage edges, or the map holds as many as it keeps."""
        if not (self.stage_connected and self.camera_connected):
            self._set_status('The spiral needs stage + camera')
            return
        if not self._lock_exposure_for_run('Spiral overview'):
            return
        plate = self._plate_map()
        if plate is None or self.no_plate_on or self._image_corners_rel(
                self.stage_x_um, self.stage_y_um, 10, 10) is None:
            self._set_status('The spiral overview is drawn on the plate '
                             'map: choose and calibrate the plate first')
            return
        channels = self._marked_channels()
        if not channels:
            self._set_status('No colour is imaged: press P under the '
                             'colours to scan (top of the left column)')
            return
        fov_x, fov_y = self._fov_um()
        cx, cy, z0 = self._stage_here()
        positions = acq.spiral_positions_unbounded(
            cx, cy, fov_x, fov_y, overlap_pct=self.OVERVIEW_OVERLAP_PCT)
        surface = (self.surface if self.use_surface_on
                   and self.surface.current_z is not None else None)
        shading = self._shading_for_jobs()
        offsets = self.use_z_offsets_on
        settings = self.channel_settings
        limit = int(plate.MAX_SNAPSHOTS)
        cancel = self.worker.cancel
        said = ' + '.join(channels)

        def _leave(rgb, x, y, w, h):
            def _add(dt):
                corners = self._image_corners_rel(x, y, w, h)
                if corners:
                    plate.add_snapshot(rgb, corners)
            Clock.schedule_once(_add, 0)

        def _job():
            limits: dict[str, list[float]] = {}
            n = 0
            try:
                for (x, y) in positions:
                    if cancel.is_set() or n >= limit:
                        break
                    self._set_status(f'Spiral overview, field {n + 1} '
                                     f'({said}; nothing is saved). STOP '
                                     f'to end')
                    self.hw.move_xy(x, y)
                    base_z = surface.z_at(x, y) if surface is not None \
                        else None
                    planes = {}
                    for ch in channels:
                        if cancel.is_set():
                            break
                        cs = settings[ch]
                        z_now = None
                        if base_z is not None:
                            z_now = base_z + (cs.z_offset_um if offsets
                                              else 0.0)
                            self.hw.move_z(z_now)
                        self.hw.set_channel(ch, cs)
                        frame = self.hw.grab_settled(settle_s=0.15)
                        if frame is None:
                            continue
                        if shading is not None and shading.enabled:
                            if z_now is None and shading.has_stack(ch):
                                z_now = self.hw.get_pos()[2]
                            frame = shading.apply(frame, ch, z_now)
                        planes[ch] = frame
                    if len(planes) < len(channels):
                        continue      # stopped part way, or no frame
                    rgb = acq.overview_rgb(planes, CHANNEL_LUTS, limits,
                                           self.PREVIEW_PX)
                    if rgb is not None:
                        h, w = next(iter(planes.values())).shape[:2]
                        _leave(rgb, x, y, w, h)
                        n += 1
            finally:
                self.hw.leds_off()
                # Back to where it started, at the focus it started with.
                self.hw.move_xy(cx, cy)
                if surface is not None:
                    self.hw.move_z(z0)
                self._set_status(
                    f'Spiral overview: {n} fields ({said}) left on the '
                    f'plate map; no files were saved'
                    + (f'. Stopped at {limit}, the most the map keeps'
                       if n >= limit else ''))
                Clock.schedule_once(
                    lambda dt: setattr(self, 'live_channel', 'OFF'), 0)
        self._bg(_job, busy_job=True)

    # ------------------------------------------- stitching with Quark

    def quark_stitch_folder(self, text: str = ''):
        """Stitch a finished tile scan or plate folder with Quark's stitching
        and shading correction (see quark_stitch.py): one OME-TIFF per well
        into ``<folder>/quark``. Touches no hardware; runs off the UI thread.
        The tiles themselves are never changed."""
        import quark_stitch
        folder = (text or '').strip().strip('"') or self.quark_folder
        if not folder:
            self._set_status('Stitch folder: type a tile scan or plate folder, or run a tile scan first')
            return
        if not os.path.isdir(folder):
            self._set_status(f'Stitch folder: {folder} is not a folder')
            return
        if not quark_stitch.available():
            self._set_status(quark_stitch.why_unavailable())
            return
        self.quark_folder = folder

        def _job():
            try:
                written = quark_stitch.export_folder(folder, status_cb=self._set_status)
                self._set_status(f'Quark: {len(written)} stitched file(s) written to '
                                 f'{os.path.join(folder, "quark")}')
            except Exception as e:
                self._set_status(f'Quark stitching failed: {e}')
        self._bg(_job)

    def _quark_folder_for(self, text: str, what: str):
        """The folder typed (or the last tile scan's) for a Quark tool, or None with the
        reason on the status line."""
        import quark_stitch
        folder = (text or '').strip().strip('"') or self.quark_folder
        if not folder:
            self._set_status(f'{what}: type a tile scan or plate folder, or run a tile scan first')
            return None
        if not os.path.isdir(folder):
            self._set_status(f'{what}: {folder} is not a folder')
            return None
        if not quark_stitch.available():
            self._set_status(quark_stitch.why_unavailable())
            return None
        self.quark_folder = folder
        return folder

    def quark_measure_shading(self, text: str = ''):
        """Measure every channel's shading from the tiles of a folder (Quark's algorithmic
        shading correction: no empty-field reference) and store it as that channel's shading
        reference. The Shading switch then applies it to the live view, to snapshots, tile
        scans and protocol runs. Touches no hardware; runs off the UI thread."""
        import quark_stitch
        folder = self._quark_folder_for(text, 'Shading from folder')
        if folder is None:
            return
        if self.worker_busy:
            # A run applying the references would change part way.
            self._set_status('Shading from folder: not while an acquisition runs')
            return
        if not quark_stitch.shading_was_applied(folder) and \
                quark_stitch.saved_corrected(folder):
            self._set_status('Shading from folder: these images were saved corrected as they '
                             'were taken: measure from images taken with Shading correction '
                             'off')
            return

        def _job():
            try:
                measured = quark_stitch.measure_shading(folder, status_cb=self._set_status)
                on_top = quark_stitch.shading_was_applied(folder)
                said = []
                for ch, (gain, info) in measured.items():
                    note = quark_stitch.describe_shading(info)
                    if gain is None:
                        said.append(f'{ch}: {note}')
                        continue
                    if ch not in acq.CHANNELS:
                        said.append(f'{ch}: not a channel of this microscope')
                        continue
                    # Tiles saved with the shading switch on hold only what the reference of
                    # the time left: the new map is that reference times what was measured.
                    old = self.shading.gain_at(ch) if on_top else None
                    if old is not None:
                        if old.shape != gain.shape and acq.cv2 is not None:
                            old = acq.cv2.resize(old, (gain.shape[1], gain.shape[0]),
                                                 interpolation=acq.cv2.INTER_LINEAR)
                        if old.shape == gain.shape:
                            gain = gain * old
                            note += ', on top of the reference in use when the tiles were taken'
                    self.shading.set_measured(ch, gain, note)
                    said.append(f'{ch}: {note}')
                Clock.schedule_once(lambda dt: self._refresh_shading_info(), 0)
                self._set_status('Shading ' + '; '.join(said)
                                 + ('' if self.live_shading != 'off' else
                                    ' | choose Shading correction: Reference image to see it live'))
            except Exception as e:
                self._set_status(f'Shading from folder failed: {e}')
        self._bg(_job)

    def quark_correct_folder(self, text: str = ''):
        """Write a shading-corrected copy of every tile of a folder to
        ``<folder>/shading_corrected`` (Quark; the shading is measured from the tiles
        themselves, the tiles are never changed). Touches no hardware."""
        import quark_stitch
        folder = self._quark_folder_for(text, 'Correct tiles')
        if folder is None:
            return

        def _job():
            try:
                record = quark_stitch.correct_folder(folder, status_cb=self._set_status)
                said = [f"{ch}: {e['corrected']} tiles ({e['measured']})"
                        + (f", {len(e['skipped'])} skipped" if e['skipped'] else '')
                        for ch, e in record['channels'].items()]
                self._set_status('Shading-corrected tiles written to '
                                 f"{record['out_dir']} | " + '; '.join(said))
            except Exception as e:
                self._set_status(f'Shading correction of the folder failed: {e}')
        self._bg(_job)

    def quark_flatten_folder(self, text: str = ''):
        """Write a copy of every transmitted-light image of a folder with its own illumination
        (meniscus bright spot and rings, lamp hot spot, well-wall shadow) divided out to
        ``<folder>/field_flattened`` (Quark; each field is measured from itself, the originals
        are never changed). Touches no hardware."""
        import quark_stitch
        folder = self._quark_folder_for(text, 'Flatten fields')
        if folder is None:
            return

        def _job():
            try:
                record = quark_stitch.flatten_folder(folder, status_cb=self._set_status)
                done = list(record['corrected'].values())
                if not done:
                    self._set_status('No transmitted-light images (BF, PC, ...) were found in '
                                     f"{folder}; {len(record['skipped'])} skipped")
                    return
                before = sorted(i['spread_before'] for i in done)[len(done) // 2]
                after = sorted(i['spread_after'] for i in done)[len(done) // 2]
                self._set_status(f"{len(done)} fields flattened to {record['out_dir']} | brightness "
                                 f'spread over the field {before * 100:.0f} % -> {after * 100:.1f} % '
                                 f"(typical){', ' + str(len(record['skipped'])) + ' skipped' if record['skipped'] else ''}")
            except Exception as e:
                self._set_status(f'Flattening the folder failed: {e}')
        self._bg(_job)

    # ---------------------------------------------- live mosaic preview

    def _mosaic_reset(self):
        self._mosaic = None
        self._mosaic_meta = None

    def _mosaic_add(self, ch: str, frame, x_um: float, y_um: float):
        """Overlay a captured tile into the on-the-fly mosaic preview
        (shown in the viewport while the scan runs). Worker-thread safe:
        the canvas reference is swapped atomically."""
        self.leave_preview(ch, frame, x_um, y_um)   # and on the plate map
        try:
            h, w = frame.shape[:2]
            f = max(w // 160, 1)
            small = frame[::f, ::f]
            if small.dtype != np.uint8:
                shift = max(self.significant_bits - 8, 0)
                small = (small >> shift).astype(np.uint8)
            tint = CHANNEL_LUTS.get(ch, (1.0, 1.0, 1.0))
            chans = []
            for t in tint[:3]:
                if t >= 0.999:
                    chans.append(small)
                elif t <= 0.001:
                    chans.append(np.zeros_like(small))
                else:
                    chans.append((small.astype(np.float32) * t).astype(np.uint8))
            rgb = np.stack(chans, axis=-1)
            th, tw = rgb.shape[:2]
            pv_um_per_px = self.effective_um_per_px() * f
            meta = self._mosaic_meta
            if meta is None:
                size = 1024
                canvas = np.zeros((size, size, 3), np.uint8)
                meta = {'ox_um': x_um, 'oy_um': y_um, 'scale': pv_um_per_px,
                        'cx': size // 2, 'cy': size // 2}
                self._mosaic_meta = meta
                self._mosaic = canvas
            canvas = self._mosaic
            px = int((x_um - meta['ox_um']) / meta['scale']) + meta['cx'] - tw // 2
            py = int((y_um - meta['oy_um']) / meta['scale']) + meta['cy'] - th // 2
            # Expand the canvas (up to 4096 px) when a tile falls outside.
            while (px < 0 or py < 0 or px + tw > canvas.shape[1] or
                   py + th > canvas.shape[0]) and canvas.shape[0] < 4096:
                old = canvas
                oh, ow = old.shape[:2]
                canvas = np.zeros((oh * 2, ow * 2, 3), np.uint8)
                canvas[oh // 2: oh // 2 + oh, ow // 2: ow // 2 + ow] = old
                meta['cx'] += ow // 2
                meta['cy'] += oh // 2
                px = int((x_um - meta['ox_um']) / meta['scale']) + meta['cx'] - tw // 2
                py = int((y_um - meta['oy_um']) / meta['scale']) + meta['cy'] - th // 2
            if (0 <= px and 0 <= py and px + tw <= canvas.shape[1] and
                    py + th <= canvas.shape[0]):
                canvas[py:py + th, px:px + tw] = rgb   # simple overlay
            self._mosaic = canvas
        except Exception:
            pass

    # ----------------------------------------------------- saved layouts

    def _refresh_layout_files(self):
        try:
            os.makedirs(LAYOUTS_DIR, exist_ok=True)
            names = [f[:-5] for f in os.listdir(LAYOUTS_DIR)
                     if f.endswith('.json')]
        except Exception:
            names = []
        self.layout_files = names or ['(none)']

    def _collapsibles(self):
        import plate_navigator as pn
        if not self.root:
            return []
        found = [w for w in self.root.walk() if isinstance(w, pn.Collapsible)]
        # (and the sections the workspace has taken out of the window)
        for top in self.ws_hidden_widgets():
            found += [w for w in top.walk() if isinstance(w, pn.Collapsible)]
        return found

    # ------------------------------------------------ column dividers

    PANEL_DEFAULT_DP = {'left': 260.0, 'right': 320.0}
    IMAGE_MIN_DP = 240.0      # the image area is never squeezed below this

    def _panel_splits(self) -> dict:
        ids = self.root.ids if self.root else {}
        return {k: ids[f'{k}_split'] for k in ('left', 'right')
                if ids.get(f'{k}_split') is not None}

    def _limit_panel(self, split, width):
        """A column cannot be dragged over the image area: the two
        columns always leave it IMAGE_MIN_DP."""
        from kivy.metrics import dp
        if not self.root or self.root.width <= 0:
            return
        others = sum(s.width for s in self._panel_splits().values()
                     if s is not split)
        room = self.root.width - others - dp(self.IMAGE_MIN_DP)
        if width > room and room >= split.min_size:
            split.width = room

    def _apply_panel_widths(self):
        from kivy.metrics import dp
        for key, split in self._panel_splits().items():
            w = self.panel_widths.get(key)
            if w:
                split.width = min(max(dp(w), split.min_size), split.max_size)

    def remember_panel_widths(self):
        """Keep the column widths for this user (called when a divider
        is let go)."""
        from kivy.metrics import dp
        self.panel_widths = {k: round(s.width / dp(1), 1)
                             for k, s in self._panel_splits().items()}
        self._persist()

    def reset_panel_width(self, which):
        """Put a column ('left', 'right' or its splitter) back to its
        usual width."""
        from kivy.metrics import dp
        for key, split in self._panel_splits().items():
            if which == key or which is split:
                split.width = dp(self.PANEL_DEFAULT_DP[key])
                self.remember_panel_widths()
                self._set_status(f'{key.capitalize()} column back to its '
                                 f'usual width')

    def save_layout(self, name: str):
        """Save panel widths and which sections are open as a named layout."""
        name = (name or '').strip() or 'default'
        ids = self.root.ids
        data = {
            'left_w': ids.left_split.width if ids.get('left_split') else 250,
            'right_w': ids.right_split.width if ids.get('right_split') else 300,
            'sections': {c.title: c.open for c in self._collapsibles()
                         if c.title},
        }
        try:
            import json
            os.makedirs(LAYOUTS_DIR, exist_ok=True)
            with open(os.path.join(LAYOUTS_DIR, f'{name}.json'), 'w',
                      encoding='utf-8') as f:
                json.dump(data, f, indent=2)
            self._refresh_layout_files()
            self._set_status(f'Layout "{name}" saved')
        except Exception as e:
            self._set_status(f'Layout save failed: {e}')

    def load_layout(self, name: str):
        name = (name or '').strip()
        if not name or name == '(none)':
            return
        try:
            import json
            with open(os.path.join(LAYOUTS_DIR, f'{name}.json'), 'r',
                      encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            self._set_status(f'Layout load failed: {e}')
            return
        ids = self.root.ids
        if ids.get('left_split'):
            ids.left_split.width = float(data.get('left_w', 250))
        if ids.get('right_split'):
            ids.right_split.width = float(data.get('right_w', 300))
        self.remember_panel_widths()
        sections = data.get('sections', {})
        for c in self._collapsibles():
            if c.title and c.title in sections:
                c.open = bool(sections[c.title])
        self._set_status(f'Layout "{name}" loaded')

    # --------------- live z-stack: begin / end, or a centre and a range

    def set_channel_enabled(self, active: bool):
        """'Use in protocol' takes effect when it is ticked (it used to
        wait for the channel fields to be applied, and was lost when
        another channel was selected first)."""
        cs = self._cs()
        if cs.enabled == bool(active):
            return
        cs.enabled = bool(active)
        self._persist()
        self._refresh_channel_marks()
        self.zman_refresh()
        if self.selected_channel == AF_CHANNEL:
            self._set_status(
                'Autofocus channel: runs once per timepoint at the AF point'
                if cs.enabled else
                'Autofocus channel: left out of protocols (no autofocus)')
            return
        self._set_status(f'{self.selected_channel} '
                         + ('marked' if cs.enabled else 'not marked')
                         + ' for protocols and "Stack marked colours"')

    def _marked_channels(self) -> list[str]:
        return [ch for ch in CHANNELS if self.channel_settings[ch].enabled]

    def _zman_num(self, widget_id: str) -> float | None:
        try:
            return float(self.root.ids[widget_id].text.strip())
        except (ValueError, KeyError):
            return None

    def _zman_fields(self) -> tuple[float | None, float | None, float]:
        """(begin, end, interval) of the live z-stack, from whichever
        pair of controls is in use. A centre and a range runs upwards,
        from centre - below to centre + above."""
        step = self._zman_num('zman_step_input')
        step = abs(step) if step else 0.0
        if self.zman_mode == 'centre':
            centre = self._zman_num('zman_centre_input')
            if centre is None:
                return None, None, step
            above = abs(self._zman_num('zman_plus_input') or 0.0)
            below = abs(self._zman_num('zman_minus_input') or 0.0)
            return (max(centre - below, 0.0),
                    min(centre + above, self.Z_TRAVEL_UM), step)
        return (self._zman_num('zman_begin_input'),
                self._zman_num('zman_end_input'), step)

    def set_zman_mode(self, mode: str):
        """Set the stack by its two ends or by a centre and a range. The
        other pair of fields shows the same stack, so switching keeps it."""
        self.zman_mode = 'centre' if mode == 'centre' else 'ends'
        self._persist()
        self.zman_refresh()

    def set_zman_order(self, order: str):
        self.zman_order = 'channel' if order == 'channel' else 'slice'
        self._persist()
        self.zman_refresh()

    def zman_set(self, which: str):
        """Take the present focus position as the begin, end or centre."""
        self.root.ids[f'zman_{which}_input'].text = f'{self.stage_z_um:.1f}'
        self.zman_refresh()

    def zman_goto(self, which: str):
        z = self._zman_num(f'zman_{which}_input')
        if z is None or not self.stage_connected:
            return
        self._bg(self.hw.move_z, min(max(z, 0.0), self.Z_TRAVEL_UM))

    def _lens_section(self, channels: list[str]) -> tuple[float, str, float]:
        """(optical section um, the channel it is for, NA) for this lens:
        the thinnest section among the channels, so none is undersampled."""
        na = self._wiz_na()
        scale = self.effective_um_per_px()
        section, ch = min(
            (experiment.optical_section_um(
                na, experiment.CHANNEL_WAVELENGTH_NM.get(c, 550.0), 1.0,
                scale), c) for c in channels)
        return section, ch, na

    def zman_optimise(self, sampling: float = 1.0):
        """Set the interval from the optical section (depth of field) of
        the lens in use: 1 = one section per step, 2.3 = Nyquist."""
        section, ch, na = self._lens_section([self.selected_channel])
        step = experiment.stack_step_um(section, sampling)
        self.zman_step_text = f'{step:.2f}'
        self._persist()
        self.zman_refresh()
        self._set_status(
            f'Step {step:.2f} um: optical section {section:.2f} um for '
            f'{self.objective_name or "this lens"} (NA {na:g}, {ch}) at '
            f'{sampling:g}x sampling')

    def _zman_mirror(self, begin: float | None, end: float | None):
        """Show the stack in the pair of fields that is not in use."""
        if begin is None or end is None:
            return
        ids = self.root.ids
        if self.zman_mode == 'centre':
            shown = {'zman_begin_input': f'{begin:.1f}',
                     'zman_end_input': f'{end:.1f}'}
        else:
            half = abs(end - begin) / 2.0
            shown = {'zman_centre_input': f'{(begin + end) / 2.0:.1f}',
                     'zman_plus_input': f'{half:g}',
                     'zman_minus_input': f'{half:g}'}
        self._zman_sync = True
        try:
            for widget_id, text in shown.items():
                if ids[widget_id].text != text:
                    ids[widget_id].text = text
        finally:
            self._zman_sync = False

    def zman_refresh(self, *_):
        """Show what the z-stack controls amount to."""
        if getattr(self, '_zman_sync', False):
            return
        if not self.root or 'zman_centre_input' not in self.root.ids:
            return
        marked = self._marked_channels()
        self.zman_marked = ('Marked colours: ' + ', '.join(marked) if marked
                            else 'No colour is ticked "Use in protocol"')
        begin, end, step = self._zman_fields()
        self._zman_mirror(begin, end)
        section, ch, na = self._lens_section([self.selected_channel])
        lens = (f'Optical section {section:.2f} um ({ch}, NA {na:g}, '
                f'{self.objective_name or "no objective selected"}).')
        if begin is None or end is None:
            self.zman_info = (
                ('Focus to the middle of the sample and press "= here" on '
                 'Centre, then type how far above (+) and below (-) to go. '
                 if self.zman_mode == 'centre' else
                 'Focus to one end of the sample and press "= here" on '
                 'Begin, then the other end and "= here" on End. ') + lens)
            return
        if step <= 0:
            self.zman_info = 'Type an interval, or press Optimise. ' + lens
            return
        planes = experiment.stack_between(begin, end, step)
        real = abs(planes[1] - planes[0]) if len(planes) > 1 else 0.0
        self.zman_info = (
            f'{len(planes)} planes from {begin:.1f} to {end:.1f} um '
            f'({abs(end - begin):.1f} um), every {real:.2f} um. ' + lens
            + (' The interval is wider than the optical section: planes '
               'are skipped.' if real > section * 1.05 else ''))

    # Where live z-stacks are saved: their own folder, kept per user.

    def _zstack_base(self) -> str:
        base = (self.zstack_dir or '').strip()
        if base:
            try:
                os.makedirs(base, exist_ok=True)
                if acq.dir_writable(base):
                    return base
            except Exception:
                pass
            self._set_status(f'CANNOT WRITE TO {base}: this stack goes to '
                             f'the data directory instead')
        return self._out_base()

    def cycle_save_format(self):
        """The next way of saving protocol runs and z-stacks."""
        order = well_file.SAVE_FORMATS
        at = order.index(self.save_format) if self.save_format in order else -1
        self.save_format = order[(at + 1) % len(order)]
        self._set_status('Saving as ' + well_file.SAVE_FORMAT_LABEL[self.save_format])
        self._persist()

    def save_format_label(self, fmt: str) -> str:
        return well_file.SAVE_FORMAT_LABEL.get(fmt, fmt)

    def set_zstack_dir(self, text: str):
        self.zstack_dir = text.strip()
        self._persist()
        if not self.zstack_dir:
            self._set_status('Z-stacks are saved in the data directory: '
                             f'{self.output_dir}')
            return
        self._set_status(f'Z-stack directory: {self.zstack_dir}'
                         + self._dir_note(self.zstack_dir))

    def open_zstack_dir(self):
        try:
            os.startfile(self._zstack_base())
        except Exception as e:
            self._set_status(f'Open folder failed: {e}')

    def toggle_zstack(self, marked: bool = False):
        """Click-on / click-off: start the stack, or stop the one running."""
        if self.worker_busy:
            self.cancel_job()
            return
        self.run_zstack_between(marked)

    def run_zstack_between(self, marked: bool = False):
        """Z-stack here over the planes shown, for the selected colour or
        for exactly the colours ticked "Use in protocol"."""
        if not (self.stage_connected and self.camera_connected):
            self._set_status('Z-stack needs stage + camera')
            return
        if not self._lock_exposure_for_run('Z-stack'):
            return
        begin, end, step = self._zman_fields()
        if begin is None or end is None:
            self._set_status('Set the centre of the stack first'
                             if self.zman_mode == 'centre' else
                             'Set the begin and the end of the stack first')
            return
        if step <= 0:
            self._set_status('Type an interval, or press Optimise')
            return
        self.apply_channel_fields()
        channels = (self._marked_channels() if marked
                    else [self.selected_channel])
        if not channels:
            self._set_status('No colour is ticked "Use in protocol": tick '
                             'the colours to stack, or use "Stack this '
                             'colour"')
            return
        planes = experiment.stack_between(begin, end, step)
        out_dir = acq.timestamp_dir(self._zstack_base(), 'zstack')
        back = self.stage_z_um
        order = self.zman_order
        said = (f'Z-stack: {len(planes)} planes x {", ".join(channels)}, '
                + ('colour by colour' if order == 'channel'
                   else 'slice by slice') + f' -> {out_dir}')

        def _job():
            self._set_status(said)
            acq.run_z_planes(self.hw, self.channel_settings, channels,
                             planes, self._shading_for_jobs(),
                             out_dir, self.worker.cancel,
                             status_cb=self._set_status, return_z_um=back,
                             order=order, save_format=self.save_format,
                             um_per_px=self.effective_um_per_px())
            Clock.schedule_once(lambda dt: setattr(self, 'live_channel', 'OFF'), 0)
        self._bg(_job, busy_job=True)

    def zman_to_range(self):
        """Use the begin / end span and the interval as this channel's
        centered z-stack (the one protocols run around each position's
        focus)."""
        begin, end, step = self._zman_fields()
        if begin is None or end is None or step <= 0:
            self._set_status('Set begin, end and interval first')
            return
        ids = self.root.ids
        ids.zstack_range_input.text = f'{abs(end - begin):g}'
        ids.zstack_step_input.text = f'{step:g}'
        ids.zstack_enabled_chk.active = True
        self.apply_channel_fields()
        self._set_status(
            f'{self.selected_channel}: protocols stack {abs(end - begin):g} '
            f'um around each position\'s focus, every {step:g} um')

    # ------------------------------------------------- timelapse protocol

    def _processing_done_popup(self, base_dir: str, summary: str,
                               videos: list[str]):
        """Say what the online processing made, and where the movies
        are (the status bar alone is easy to miss after a long run)."""
        try:
            from kivy.metrics import dp
            from kivy.uix.button import Button
            folder = os.path.join(base_dir, 'videos') if videos else base_dir
            text = f'{summary}\n\n'
            if videos:
                text += 'Movies:\n' + '\n'.join(
                    os.path.basename(v) for v in videos) + \
                    '\n\n(.mp4 for viewing, .avi opens in ImageJ/Fiji)\n\n'
            elif self.stitch_on or self.compose_on:
                text += ('No movie: a movie needs at least two completed '
                         'timepoints.\n\n')
            text += folder
            box = BoxLayout(orientation='vertical', spacing=dp(8),
                            padding=dp(10))
            msg = Label(text=text, halign='center', valign='middle')
            msg.bind(size=lambda w, s: setattr(w, 'text_size', s))
            row = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(6))
            open_b = Button(text='Open the folder')
            ok = Button(text='OK')
            row.add_widget(open_b)
            row.add_widget(ok)
            box.add_widget(msg)
            box.add_widget(row)
            popup = Popup(title='Online processing finished', content=box,
                          size_hint=(None, None), size=(dp(560), dp(360)))

            def _open(*_):
                try:
                    os.startfile(folder)
                except Exception as e:
                    self._set_status(f'Open folder failed: {e}')
            open_b.bind(on_press=_open)
            ok.bind(on_press=popup.dismiss)
            popup.open()
        except Exception:
            pass

    def _lens_report(self) -> tuple[list[str], list[str]]:
        """What is known about the objective against the moves the
        protocol will make: (lines that are in order, problems)."""
        name = self.objective_name
        fov = self._fov_um()
        lines, problems = [], []
        if name:
            lines.append(f'Objective selected: {name}. Field of view '
                         f'{fov[0] / 1000:.3f} x {fov[1] / 1000:.3f} mm.')
        else:
            problems.append('No objective is selected.')
        laid = getattr(self, 'positions_objective', '')
        if self.protocol_positions and laid:
            if laid != name:
                problems.append(f'The positions were laid out for {laid}. '
                                f'Generate them again (wizard step 6).')
            else:
                lines.append('The positions were laid out for this lens.')
        verdict, text = experiment.lens_fit(
            experiment.tile_step_um(self.protocol_positions), fov)
        (problems if verdict in ('gaps', 'dense') else lines).append(text)
        measured = None
        A = self._img_cal_matrix()
        if A is not None:
            n = float(np.linalg.norm(A[:, 0]))
            measured = 1.0 / n if n > 0 else None
        verdict, text = experiment.lens_scale_check(
            measured, self.effective_um_per_px())
        if measured:
            at = getattr(self, '_lens_measured_at', None)
            text += (f' (measured at {time.strftime("%H:%M", time.localtime(at))})'
                     if at else ' (measured in an earlier session: press '
                                '"Measure the lens" to check it now)')
        (problems if verdict == 'wrong' else lines).append(text)
        return lines, problems

    def _objective_gate(self):
        """Last check before a run: the objective, and whether the stage
        moves between tiles fit its field of view. The run starts only
        from this window."""
        from kivy.metrics import dp
        from kivy.uix.button import Button
        box = BoxLayout(orientation='vertical', spacing=dp(8), padding=dp(10))
        msg = Label(halign='left', valign='top')
        msg.bind(size=lambda w, s: setattr(w, 'text_size', s))
        row = BoxLayout(size_hint_y=None, height=dp(38), spacing=dp(6))
        measure = Button(text='Measure the lens')
        cancel = Button(text='Cancel')
        run = Button(text='RUN')
        for b in (measure, cancel, run):
            row.add_widget(b)
        box.add_widget(msg)
        box.add_widget(row)
        popup = Popup(title='Check the objective before the run',
                      content=box, size_hint=(None, None),
                      size=(dp(600), dp(400)), auto_dismiss=False)

        def fill(note: str = ''):
            lines, problems = self._lens_report()
            msg.text = '\n\n'.join(
                lines + ['PROBLEM: ' + p for p in problems]
                + ([note] if note else [])
                + ['"Measure the lens" moves the stage about an eighth of '
                   'a field and back, and needs a lit field with something '
                   'in it.'])
            run.disabled = not self.objective_name
            run.text = ('Run anyway' if problems else
                        f'{self.objective_name} is fitted: RUN')
            run.background_color = (0.75, 0.2, 0.17, 1) if problems \
                else (0.1, 0.6, 0.35, 1)

        def do_measure(*_):
            if self.worker_busy:
                return
            ch = self.live_channel if self.live_channel in LIVE_CHANNELS \
                else self.selected_channel
            measure.disabled = run.disabled = True
            msg.text = 'Measuring the image scale...'

            def _job():
                try:
                    ok = self._image_cal_sync(ch, explicit=True)
                except Exception as e:
                    ok = False
                    self._set_status(f'Lens measurement error: {e}')

                def _done(dt):
                    measure.disabled = False
                    fill('' if ok else f'MEASUREMENT FAILED ({self._cal_reason}): '
                         'light a field '
                         'with visible features, focus, and try again.')
                Clock.schedule_once(_done, 0)
            self._bg(_job, busy_job=True)

        def do_run(*_):
            popup.dismiss()
            self.run_protocol(confirmed=True)

        measure.bind(on_press=do_measure)
        cancel.bind(on_press=popup.dismiss)
        run.bind(on_press=do_run)
        fill()
        popup.open()

    def _run_notes(self, positions, channels, cycles: int,
                   interval_s: float, resume: dict | None = None) -> list:
        """Warnings about a protocol run as a whole, for the pre-run review
        (they do not block the start): the drive cannot hold the whole run
        (run_space.space_plan), PPMS Tracker is running (run_guard)."""
        notes = [self._hdr_review_note(channels)]
        try:
            plane_mb = self._plane_mb_estimate()
            if plane_mb:
                frames = 0
                for p in positions:
                    opt = self.zstack_optout.get(p.get('well') or '', ())
                    for ch in channels:
                        frames += 1 if ('*' in opt or ch in opt) else len(
                            acq.zstack_planes(0.0, self.channel_settings[ch],
                                              self.use_z_offsets_on))
                tp = plane_mb * frames / 1024.0
                proc = self.compose_on or self.stitch_on
                tp_gb = tp * (2 if self.run_shading == 'auto' else 1) + (
                    tp * 0.75 if proc else 0.0)
                if resume:
                    keep = resume['kept_in']
                    buffered = os.path.normcase(keep) != os.path.normcase(
                        resume['run_dir'])
                    local = resume['run_dir']
                    left = resume['plan']['left']
                else:
                    keep = (self.output_dir or '').strip() or CAPTURES_DIR
                    spool = run_mirror.spool_for(keep, self.spool_dir,
                                                 self._spool_fallback())
                    buffered = spool is not None
                    local = spool or keep
                    left = cycles
                local_free = run_space.free_gb_within(local, 3.0)
                plan = run_space.space_plan(
                    timepoints=left, tp_gb=tp_gb, local_tp_gb=tp_gb,
                    local_free_gb=local_free,
                    dest_free_gb=(run_space.free_gb_within(keep, 3.0)
                                  if buffered else local_free),
                    buffered=buffered, buffer_gb=float(self.buffer_gb),
                    interval_s=interval_s,
                    dest_name=run_space.drive_name(keep),
                    local_name=run_space.drive_name(local))
                if plan['warning']:
                    notes.append('SPACE: ' + plan['warning'] + ' (or start '
                                 'it anyway: it runs until the drive is full)')
        except Exception as e:
            run_guard.log_error(f'the space estimate for the review: {e}')
        try:
            warning, found = run_guard.ppms_warning()
            if warning:
                notes.append(warning)
        except Exception:
            pass
        return notes

    def run_protocol(self, confirmed: bool = False, review: bool = True,
                     reviewed: dict | None = None,
                     resume: dict | None = None):
        """Timelapse protocol over all stored positions.

        ``resume``: carry on a run that was interrupted from outside
        (run_guard.resume_offer): in its folder, on its original clock,
        from the timepoint after the last one started (those whose time
        has passed are recorded as missed, not taken late).

        Every cycle: optionally re-reference focus at the AF anchor (the
        measured drift shifts every position's stored focus), then visit
        each interaction position with safe Z-travel moves and acquire all
        protocol-marked channels (plus their z-stacks). With no positions
        defined, the current location is used. Focus per position: the
        focus surface (if enabled and referenced with points), else the
        position's reviewed focus plus drift."""
        if not (self.stage_connected and self.camera_connected):
            self._set_status('Protocol needs stage + camera')
            return
        ids = self.root.ids
        cycles = max(int(self._f(ids.protocol_cycles_input.text, 1)), 1)
        interval_s = max(self._f(ids.protocol_interval_input.text, 5.0), 0.0) * 60.0
        if resume:
            cycles = int(resume['cycles'])
            interval_s = float(resume['interval_s'])
        channels = [ch for ch in CHANNELS if self.channel_settings[ch].enabled]
        if not channels:
            self._set_status('No channels marked "Use in protocol"')
            return
        if self.worker_busy:
            self._set_status('Another job is running')
            return
        if self.run_review_on:
            self._set_status('The settings are being checked: use OK / Back '
                             '/ Cancel in the strip above this line')
            return
        if not confirmed:
            # The objective is checked here, at the last moment before
            # anything moves; the run starts from that window.
            self._objective_gate()
            return
        # Autofocus is in the protocol when the Autofocus channel is (P),
        # and there is an AF point to run it at.
        do_af = (self._af_cs().enabled and
                 self.surface.anchor_xy is not None)
        af_every = max(int(self.af_every_n), 1)
        self.af_apply_fields()
        positions = [dict(p) for p in self.protocol_positions]
        if not positions:
            positions = [{'name': 'POS', 'x_um': self.stage_x_um,
                          'y_um': self.stage_y_um,
                          'z_um': self.stage_z_um - self.surface.drift_um}]
        # Every position gets a well (unless there is no plate definition
        # or the labware is a single dish/slide) and a tile/position
        # designation; both go into the file names.
        positions = experiment.assign_designations(
            positions,
            (lambda p: self._pos_well_name(p['x_um'], p['y_um']))
            if self._use_wells() else None)
        if resume:
            # Carried on: the positions exactly as the run had them.
            positions = [dict(p) for p in
                         resume['experiment'].get('positions') or positions]
        # Before anything is written: every colour of the run (and the
        # Autofocus channel when it autofocuses) is shown live at the
        # first position with the settings the run will use, and
        # confirmed (run_review). Code that starts a run itself passes
        # review=False; ``reviewed`` is the record of a review done.
        if review and reviewed is None:
            goto = None
            if self.protocol_positions:
                p0 = positions[0]
                z0 = None
                if self.use_surface_on and self.surface.points and \
                        self.surface.current_z is not None:
                    z0 = self.surface.z_at(p0['x_um'], p0['y_um'])
                if z0 is None:
                    z0 = p0['z_um'] + self.surface.drift_um
                goto = (p0['x_um'], p0['y_um'], z0)
            self.run_review_begin(
                'protocol',
                run_review.colours_for_protocol(channels, do_af, AF_CHANNEL),
                lambda record: self.run_protocol(confirmed=True,
                                                 reviewed=record,
                                                 resume=resume),
                goto=goto,
                notes=self._run_notes(positions, channels, cycles,
                                      interval_s, resume))
            return
        if not self._lock_exposure_for_run('Protocol run'):
            return
        if reviewed is None:
            reviewed = run_review.not_reviewed()
        # Local first: a run that is kept on a network drive is written to
        # a local disk and copied there in the background (run_mirror), so
        # that a drive that stops answering cannot stop or delay the run.
        keep_root = (self.output_dir or '').strip() or CAPTURES_DIR
        spool = run_mirror.spool_for(keep_root, self.spool_dir,
                                     self._spool_fallback())
        mirror = None
        # The online processing reads single-page files back from the run
        # folder: they stay there until it is through.
        proc_done = threading.Event()
        if resume:
            # Carried on in the run's own folder, copied where it was.
            base_dir = resume['run_dir']
            keep_dir = resume['kept_in'] or base_dir
            if os.path.normcase(os.path.abspath(keep_dir)) != \
                    os.path.normcase(os.path.abspath(base_dir)):
                for m in list(self._mirrors):
                    if os.path.normcase(m.src) == os.path.normcase(
                            os.path.abspath(base_dir)):
                        m.stop()
                        m.wait(30.0)
                        self._mirrors.remove(m)
                mirror = run_mirror.Mirror(
                    base_dir, keep_dir, status_cb=self._set_status,
                    delete_after=None,          # as its transfer.json says
                    hold=(lambda: proc is not None and not proc_done.is_set()
                          and not proc.off)
                    if self.save_format == 'single' else None)
                self._mirrors.append(mirror)
        elif spool:
            base_dir = acq.timestamp_dir(spool, 'protocol')
            keep_dir = os.path.join(keep_root, os.path.basename(base_dir))
            mirror = run_mirror.Mirror(
                base_dir, keep_dir, status_cb=self._set_status,
                delete_after=self.buffer_delete_on,
                hold=(lambda: proc is not None and not proc_done.is_set()
                      and not proc.off)
                if self.save_format == 'single' else None)
            self._mirrors.append(mirror)
            self._set_status(f'This run is written to {base_dir} and copied '
                             f'to {keep_dir} in the background')
        else:
            base_dir = acq.timestamp_dir(self._out_base(), 'protocol')
            keep_dir = base_dir
        # Shading correction of this run (the pulldown beside the online
        # processing), settled before anything is written: 'reference'
        # divides each colour's reference out as the frames are taken;
        # 'auto' has Quark measure the pattern from the run's own images
        # (online processing); 'flatten' flattens each frame of the colours
        # ticked in SHADING / FIELD FLATTENING from itself, as fixed now.
        run_shading = self.run_shading
        if run_shading in ('auto', 'flatten'):
            import quark_stitch
            if not quark_stitch.available():
                self._set_status(
                    ('Automatic shading' if run_shading == 'auto' else
                     'Field flattening') + ' is not possible ('
                    + quark_stitch.why_unavailable() + ') - running without')
                run_shading = 'off'
        flat_cfg = (self.flat_snapshot(channels) if run_shading == 'flatten'
                    else None)
        flat_stats: dict = {}
        if flat_cfg is not None and not flat_cfg['colours']:
            self._set_status("Field flattening: none of this run's colours is "
                             'ticked in SHADING / FIELD FLATTENING - every '
                             'frame is saved as taken')
        ref_missing = (set(ch for ch in channels
                           if not self.shading.has_reference(ch))
                       if run_shading == 'reference' else set())
        if ref_missing:
            self._set_status('Shading: no reference image for '
                             + ', '.join(sorted(ref_missing))
                             + ' - those colours are saved uncorrected')
        if run_shading == 'off':
            shading_words = 'none: the frames are saved as taken'
        elif run_shading == 'reference':
            shading_words = (
                "each colour's reference image divided out as the frames "
                'are taken (' + (', '.join(c for c in channels
                                           if c not in ref_missing)
                                 or 'no colour') + ')'
                + (f'; {", ".join(sorted(ref_missing))} saved uncorrected '
                   f'(no reference)' if ref_missing else ''))
        elif run_shading == 'auto':
            shading_words = ('measured from the run by Quark (online '
                             'processing): the frames are saved as taken, a '
                             'corrected copy in shading_corrected')
        else:
            shading_words = (
                f"each image flattened (Quark, {flat_cfg['shape_words']}) in "
                + (', '.join(flat_cfg['colours']) or 'no colour')
                + (f"; {', '.join(flat_cfg['saved_as_taken'])} saved as "
                   f"taken" if flat_cfg['saved_as_taken'] else '')
                + f"; {flat_cfg['how']}")
        try:
            import json
            if resume:
                # Carried on: its experiment.json stays as it was written.
                raise LookupError('carried on')
            manifest = self._protocol_payload(self.protocol_name)
            manifest['positions'] = positions
            manifest['file_name_order'] = ['well', 'tile_or_position',
                                           'z_plane', 'colour', 'timepoint']
            manifest['run'] = {
                'started': time.strftime('%Y-%m-%d %H:%M:%S'),
                'timepoints': cycles, 'interval_s': interval_s,
                'colours': list(channels),
                'objective': self.objective_name or '',
                'um_per_px': self.effective_um_per_px(),
                'save_format': self.save_format,
                'saved_as': well_file.SAVE_FORMAT_LABEL.get(
                    self.save_format, self.save_format),
                'files': ('<well>/<well>_<site>_t<timepoint>.ome.tiff: every '
                          'colour and z plane of one position at one '
                          'timepoint; <same name>.json beside it describes it'
                          if self.save_format == 'position' else ''),
                'written_to': base_dir, 'kept_in': keep_dir,
                'shading': run_shading,
                'shading_done': shading_words,
                'camera_auto': self.exposure_lock_text,
                'display_autoscale': bool(self.autoscale_on),
                'settings_review': reviewed,
                # which way the plate lay: the well names follow these
                # (stage step toward the next column, the next row)
                'plate_axes': [float(v) for v in self.plate_axes()],
            }
            if flat_cfg is not None:
                manifest['run']['flatten'] = flat_cfg
            with open(os.path.join(base_dir, 'experiment.json'), 'w',
                      encoding='utf-8') as f:
                json.dump(manifest, f, indent=2)
        except Exception:
            pass
        cancel = self.worker.cancel

        # Online compositing / stitching: told about every completed
        # position, it works on its own thread from the saved files.
        # Shading correction of this run (the pulldown beside the online
        # processing): 'reference' divides each colour's empty-field
        # reference out as the frames are taken; 'auto' has Quark measure
        # the pattern from the run's own images (online processing).
        proc = None
        if self.compose_on or self.stitch_on or run_shading == 'auto':
            if online_processing.available():
                A = self._img_cal_matrix()
                scale = max(self.effective_um_per_px(), 1e-6)
                stacked = [self.channel_settings[ch] for ch in channels
                           if self.channel_settings[ch].zstack.enabled]
                corrected = None
                if run_shading == 'auto':
                    # The corrected copy of the run, in its save format.
                    corrected = well_file.RunSaver(
                        os.path.join(base_dir, 'shading_corrected'),
                        self.save_format, um_per_px=scale,
                        z_step_um=(stacked[0].zstack.step_um
                                   if stacked else 0.0),
                        info={'protocol': self.protocol_name or '',
                              'objective': self.objective_name or '',
                              'shading': 'measured from the run (Quark)'},
                        single_writer=acq.save_image,
                        name_of=experiment.file_name,
                        no_well_folder=self._no_well_folder())
                proc = online_processing.OnlineProcessor(
                    base_dir, positions, channels,
                    compose=self.compose_on, stitch=self.stitch_on,
                    stitch_ref=self.stitch_ref,
                    shading=run_shading, corrected_saver=corrected,
                    no_well_folder=self._no_well_folder(),
                    # Planes it has used are deleted at once (run_space:
                    # they must never pile up on the local disk).
                    release_cb=lambda paths: saver.release(paths),
                    # A is the image shift per um of stage travel; a tile
                    # sits on the canvas the opposite way.
                    px_per_um=(-A if A is not None else np.eye(2) / scale),
                    um_per_px=scale,
                    z_step_um=stacked[0].zstack.step_um if stacked else 0.0,
                    cycles=cycles, status_cb=self._set_status,
                    done_cb=lambda summary, videos: (
                        # The planes kept for the processing are no longer
                        # needed: the well files are the data.
                        proc_done.set(),
                        saver.remove_planes(),
                        mirror.finish() if mirror is not None else None,
                        Clock.schedule_once(
                        lambda dt: self._processing_done_popup(
                            base_dir, summary, videos), 0)))
            else:
                self._set_status('Online processing needs the tifffile and '
                                 'opencv-python packages - running without')
        apply_reference = run_shading == 'reference'
        # Times in the files count from the run's start (also when it is
        # carried on).
        t_run = resume['started'] if resume else time.time()
        stacked_all = [self.channel_settings[ch] for ch in channels
                       if self.channel_settings[ch].zstack.enabled]
        # One file per well, one for the whole run, or single-page TIFFs:
        # see well_file.RunSaver.
        saver = well_file.RunSaver(
            base_dir, self.save_format,
            um_per_px=self.effective_um_per_px(),
            z_step_um=stacked_all[0].zstack.step_um if stacked_all else 0.0,
            keep_planes=proc is not None,
            info={'protocol': self.protocol_name or '',
                  'objective': self.objective_name or ''},
            single_writer=acq.save_image,
            name_of=experiment.file_name,
            no_well_folder=self._no_well_folder(),
            # A drive that stops answering: the run waits and carries on
            # (well_file.retry_io); Stop ends the waiting.
            on_wait=self._set_status, should_stop=cancel.is_set,
            # What was being done, for the sidecar of every position file.
            describe={
                'protocol': self.protocol_name or '',
                'objective': self.objective_name or '',
                'timepoints': cycles, 'interval_s': interval_s,
                'shading': run_shading,
                **({'flatten': flat_cfg} if flat_cfg is not None else {}),
                'colours': {ch: dict(v) for ch, v in
                            acq.channel_settings_to_dict(
                                {c: self.channel_settings[c]
                                 for c in channels}).items()}})
        if mirror is not None:
            mirror.start()

        # What the run will take, for the progress strip: the images of
        # one timepoint, the wells in the order they are visited, and each
        # position's place among those of its well.
        use_offs = self.use_z_offsets_on
        cycle_total = 0
        for p in positions:
            opt = self.zstack_optout.get(p['well'] or '', ())
            for ch in channels:
                cycle_total += 1 if ('*' in opt or ch in opt) else len(
                    acq.zstack_planes(0.0, self.channel_settings[ch],
                                      use_offs))
        total = cycle_total * cycles
        well_order = list(dict.fromkeys(p['well'] or '' for p in positions))
        in_well: dict = {}
        site_no = []
        for p in positions:
            in_well[p['well'] or ''] = in_well.get(p['well'] or '', 0) + 1
            site_no.append(in_well[p['well'] or ''])
        fmt = self.save_format
        prog = {'done': 0, 'cyc_done': 0, 't0': time.time()}

        def _progress(cyc, note='', **where):
            done = prog['done']
            left = experiment.time_left_s(
                done, total, cyc, cycles, prog['cyc_done'], cycle_total,
                time.time() - prog['t0'], interval_s)
            if note:
                line = f'{100.0 * done / max(total, 1):.0f}%   |   {note}'
                if left is not None:
                    line += ('   |   about '
                             f'{experiment.duration_text(left)} left')
            else:
                line = experiment.progress_line(
                    done=done, total=total, cycle=cyc + 1, cycles=cycles,
                    left_s=left, **where)
            frac = min(done / max(total, 1), 1.0)

            def _show(dt):
                self.run_fraction = frac
                self.run_line = line
            Clock.schedule_once(_show, 0)

        # Will it fit? (run_space, owner's wish 2026-12-14: a run goes on
        # for the time asked for; the ONLY space reason to stop is the
        # destination being full.) Each frame with its reduced copies, the
        # corrected copy; the stitches / composites about one more copy
        # without reduced copies; the working copies of the processing
        # (single-page planes, deleted as soon as they are used) only on
        # the local disk while a timepoint is taken.
        plane_mb = self._plane_mb_estimate()
        copies = 1 + (1 if run_shading == 'auto' else 0)
        need_gb = (plane_mb * copies * total / 1024.0
                   if plane_mb is not None else None)
        tp_frames_gb = (plane_mb or 0.0) * cycle_total / 1024.0
        est_tp_gb = tp_frames_gb * copies + (
            tp_frames_gb * 0.75 if proc is not None and (
                self.compose_on or self.stitch_on) else 0.0)
        planes_tp_gb = (tp_frames_gb * 0.75
                        if proc is not None and fmt != 'single' else 0.0)
        # Never written below this on the local disk.
        reserve_gb = max(run_space.FLOOR_GB, (plane_mb or 0) * copies
                         * cycle_total / 1024.0 / max(len(positions), 1) * 3)
        about = (f'{cycles} timepoints x {len(positions)} positions, '
                 f'{total} images, save format {fmt}, channels '
                 f'{",".join(channels)}'
                 + (f', needs about {need_gb:.1f} GB' if need_gb else ''))
        local_name = run_space.drive_name(base_dir)
        dest_name = run_space.drive_name(keep_dir)
        state = {'how': None, 'failed': 0, 'missing': 0, 'skipped': [],
                 'taken_tp': 0, 'proc_off': '', 'cut': False,
                 'cap_gb': None, 'free0': None, 'warned': '',
                 # Carried on: the timepoints taken before (what the copying
                 # has counted includes them).
                 'taken_before': (max(resume['plan']['next'] - 1
                                      - len(resume['plan']['missed']), 0)
                                  if resume else 0)}

        # The camera's temperature (camera_temp): kept in temperature.csv
        # and run.log at every timepoint; a timepoint waits while the camera
        # is too hot; the camera is slowed between timepoints.
        tguard = camera_temp.Guard(self.temp_pause_c, self.temp_resume_c,
                                   bool(self.temp_guard_on))
        tstate = {'rec': None, 'paused_s': 0.0, 'pauses': 0}

        def _idle(on: bool) -> None:
            """The camera's frame rate capped while nothing is taken (it
            free-runs and warms up otherwise), or the cap taken off."""
            if on and not self.temp_idle_slow_on:
                return
            try:
                self.hw.set_idle_frame_rate(camera_temp.IDLE_FPS if on else None)
            except Exception:
                pass

        def _temp_row(cyc, event):
            temps, cstate = self.hw.camera_temperatures()
            try:
                if tstate['rec'] is not None:
                    tstate['rec'].add(cyc + 1, event, temps, cstate)
            except Exception:
                pass
            return temps, cstate

        def _temp_check(cyc) -> None:
            """At the start of a timepoint: the temperature written down;
            too hot, the timepoint WAITS (light off, camera slowed) until
            the camera is cool enough, Stop, or MAX_PAUSE_S."""
            try:
                temps, cstate = _temp_row(cyc, 'timepoint')
            except Exception as e:
                state['log'].error('reading the camera temperature failed', e)
                return
            state['log'].write(f'timepoint {cyc + 1}: camera '
                               + camera_temp.text(temps, cstate))
            why = tguard.too_hot(camera_temp.main_temp(temps), cstate)
            if not why:
                return
            t_hot = time.time()
            tstate['pauses'] += 1
            _temp_row(cyc, 'pause')
            state['log'].error(f'timepoint {cyc + 1} WAITS: {why}; light off, '
                               f'camera slowed to {camera_temp.IDLE_FPS:g} frames a '
                               f'second until it is down to {tguard.resume_c:g} C')
            try:
                self.hw.leds_off()
            except Exception:
                pass
            self.hw.set_idle_frame_rate(camera_temp.IDLE_FPS)

            def report(t, cst, waited):
                self._set_status(
                    'PROTOCOL WAITING: camera at '
                    + (f'{t:.1f} C' if t is not None else str(cst))
                    + f', carries on at {tguard.resume_c:g} C '
                    f'(waiting {experiment.duration_text(waited)}; timepoint '
                    f'{cyc + 1} of {cycles} is held, not skipped)')
                _progress(cyc, note=f'timepoint {cyc + 1}: waiting for the camera '
                                    f'to cool ({t if t is not None else "?"} C)')
            try:
                got = camera_temp.wait_until_cool(self.hw.camera_temperatures, tguard,
                                                  cancel, report)
            finally:
                self.hw.set_idle_frame_rate(None)
            if got['how'] == 'gave up':
                state['log'].error(
                    f'timepoint {cyc + 1}: the camera did not cool to '
                    f'{tguard.resume_c:g} C in '
                    f'{experiment.duration_text(got["waited_s"])}: the run goes on at '
                    + camera_temp.text(got['temps'], got['state']))
            waited = time.time() - t_hot
            tstate['paused_s'] += waited
            temps, cstate = _temp_row(cyc, 'resume')
            if got['how'] == 'stopped':
                state['log'].write(f'timepoint {cyc + 1}: stopped while waiting for the '
                                   f'camera to cool (at ' + camera_temp.text(temps, cstate)
                                   + ')')
            elif got['how'] == 'cool':
                state['log'].write(f'timepoint {cyc + 1}: camera cooled to '
                                   + camera_temp.text(temps, cstate) + ' after '
                                   + experiment.duration_text(waited) + '; carried on')

        def _job():
            Clock.schedule_once(lambda dt: (
                setattr(self, 'run_fraction', 0.0),
                setattr(self, 'run_line', f'0%   |   {total} images to take'),
                setattr(self, 'run_active', True)), 0)
            run_log = run_guard.RunLog(base_dir, LOGS_DIR, about)
            state['log'] = run_log
            run_log.write('shading: ' + shading_words)
            run_log.write(self.exposure_lock_text + '; display autoscale '
                          + ('ON' if self.autoscale_on else 'off')
                          + '; exposure, gain and LED current are locked '
                            'while the run goes on')
            for line in run_review.log_lines(reviewed):
                run_log.write(line)
            for line in self._hdr_plan_lines(channels):
                run_log.write(line)
            try:
                tstate['rec'] = camera_temp.RunRecord(base_dir, t_run)
                temps, cstate = self.hw.camera_temperatures()
                run_log.write('camera temperature at the start: '
                              + camera_temp.text(temps, cstate)
                              + '; temperature guard: ' + tguard.describe()
                              + '; between timepoints the camera is '
                              + (f'slowed to {camera_temp.IDLE_FPS:g} frames a second'
                                 if self.temp_idle_slow_on else 'left at full speed')
                              + f' (each timepoint in {camera_temp.CSV_NAME})')
            except Exception as e:
                run_log.error('the temperature record could not be started', e)
            self._active_run = (saver, run_log)
            if mirror is not None:
                run_log.write(
                    f'local buffer: written here, copied to {keep_dir}; up to '
                    f'{self.buffer_gb:g} GB may wait to be copied; local images '
                    + ('deleted once checked on the drive'
                       if self.buffer_delete_on else 'kept'))
            # The space plan (run_space): the buffer capped by the disk,
            # and whether the destination holds the whole run.
            try:
                free0 = run_guard.free_disk_gb(base_dir)
                state['free0'] = free0
                plan = run_space.space_plan(
                    timepoints=cycles, tp_gb=est_tp_gb,
                    local_tp_gb=est_tp_gb + planes_tp_gb,
                    local_free_gb=free0,
                    dest_free_gb=(run_space.free_gb_within(keep_dir, 5.0)
                                  if mirror is not None else free0),
                    buffered=mirror is not None,
                    buffer_gb=float(self.buffer_gb),
                    deletes=bool(self.buffer_delete_on),
                    interval_s=interval_s, dest_name=dest_name,
                    local_name=local_name)
                state['cap_gb'] = plan['cap_gb']
                for line in plan['lines']:
                    run_log.write(line)
                if plan['warning']:
                    state['warned'] = plan['warning']
                    self._set_status('WARNING: ' + plan['warning'])
            except Exception as e:
                run_log.error('the space plan could not be made', e)
            # Windows must not go to sleep part way through; nor end the
            # session, nor starve the process (run_guard.SessionGuard).
            run_guard.keep_awake(True)
            if interval_s > 0:
                run_guard.expect_end(t_run + cycles * interval_s)
            run_log.write(run_guard.persist_words())
            try:
                ppms, found = run_guard.ppms_warning()
                if ppms:
                    run_log.write('WARNING ' + ppms + ' (found: '
                                  + ', '.join(found) + ')')
            except Exception:
                pass
            if resume:
                pl = resume['plan']
                run_log.write(
                    f'CARRIED ON after: {resume["how"] or "LumaViewPro stopped"}'
                    f'; timepoints {pl["next"]} to {cycles} on the original '
                    f'clock (started {time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_run))})')
                for k in pl['missed']:
                    run_log.write(f'timepoint {k} MISSED: its time passed '
                                  f'while the run was interrupted')
            stopped = ''
            try:
                _run()
            except OSError as e:
                # Saving failed for good (the waiting ran out, or Stop was
                # pressed while it waited). What was taken is kept.
                stopped = (f'PROTOCOL STOPPED: the images could not be '
                           f'saved to {base_dir} ({e}). ')
                state['how'] = f'stopped: the images could not be saved ({e})'
                run_log.error('the run stopped: saving failed', e)
                try:
                    self.hw.leds_off()
                except Exception:
                    pass
            except Exception as e:
                state['how'] = f'stopped by an error: {type(e).__name__}: {e}'
                run_log.error('the run stopped', e)
                self._set_status(f'PROTOCOL STOPPED by an error: {e} '
                                 f'(details in run.log)')
            finally:
                run_guard.keep_awake(False)
                self.watchdog.rest('run')
                _idle(False)
                if tstate['rec'] is not None:
                    if tstate['pauses']:
                        run_log.write(
                            f'camera temperature: {tstate["pauses"]} timepoint(s) '
                            f'waited for the camera to cool, '
                            f'{experiment.duration_text(tstate["paused_s"])} in all')
                    tstate['rec'].close()
                Clock.schedule_once(
                    lambda dt: setattr(self, 'run_active', False), 0)
                # The well files get their metadata now, whatever happened.
                try:
                    saver.close()
                    if stopped:
                        self._set_status(stopped + 'The images taken until '
                                         'then are saved.')
                except Exception as e:
                    run_log.error('closing the well files failed', e)
                    self._set_status(stopped + f'Closing the well files: {e}')
                if state['missing']:
                    run_log.write(f'{state["missing"]} images could not be '
                                  f'taken (no frame from the camera)')
                if state['skipped']:
                    run_log.write(
                        f'{len(state["skipped"])} timepoints skipped for want '
                        f'of local space (the reasons are above): '
                        + ', '.join(str(t) for t in state['skipped']))
                    Clock.schedule_once(lambda dt: self._set_status(
                        f'{len(state["skipped"])} TIMEPOINTS WERE SKIPPED (the '
                        f'local buffer or disk was full until the drive took '
                        f'the images): '
                        + ', '.join(str(t) for t in state['skipped'])
                        + f'. See run.log in {base_dir}'), 6.0)
                if state['proc_off']:
                    run_log.write(run_space.proc_off_text(state['proc_off']))
                if flat_cfg is not None:
                    run_log.write(self.flat_run_summary(flat_stats))
                ending = getattr(self, '_session_ending', '')
                run_log.end(ending or state['how'] or (
                    'stopped by the user' if cancel.is_set() else 'finished'),
                    keep_active=bool(ending))
                self._active_run = None
                if self.post_process_on and not ending:
                    self._post_process_later(keep_dir, mirror, run_log,
                                             bool(self.post_video_on))
                if mirror is not None:
                    if proc is None or not state.get('proc_told'):
                        # Nothing more is written to the run folder.
                        mirror.finish()
                    if not mirror.complete:
                        run_log.write('copying: ' + mirror.progress())
                        Clock.schedule_once(lambda dt: self._set_status(
                            f'The run is in {base_dir}; '
                            f'{mirror.progress()}. Leave LumaViewPro open '
                            f'until it says the run is on the drive (it '
                            f'carries on at the next start otherwise).'), 3.0)

        def _position_failed(what: str, exc: BaseException | None = None):
            """One position went wrong: log it and go on with the next,
            unless it keeps happening or the disk is full."""
            state['failed'] += 1
            zmoves['z'] = None      # where the focus is: not known now
            state['log'].error(what, exc)
            try:
                self.hw.leds_off()
            except Exception:
                pass
            full = run_mirror.is_disk_full(exc)
            if full and mirror is not None:
                # The local buffer's disk, not the destination: the rest of
                # this timepoint is given up, the run goes on (run_space).
                state['failed'] = 0
                state['cut'] = True
                _proc_off(f'the local disk {local_name} is full')
                self._set_status(f'Protocol: {what} - the local disk is full: '
                                 f'the rest of this timepoint is skipped; the '
                                 f'run goes on when there is room')
                return
            if full:
                state['how'] = f'stopped: the drive {local_name} is full'
            elif state['failed'] >= 3:
                state['how'] = (f'stopped: {state["failed"]} positions in a '
                                f'row failed (last: {what})')
            if state['how']:
                self._set_status(f'PROTOCOL STOPPED - {state["how"]} '
                                 f'(see run.log in {base_dir})')
                cancel.set()
            else:
                self._set_status(f'Protocol: {what} - skipped, going on '
                                 f'(see run.log)')

        # The autofocus range is centered on the Z kept with the AF point,
        # which follows the focus found there: a slow drift over a long
        # run does not walk out of it.
        af_state = {'missed': 0}
        # Focus moves of the current timepoint (_position): the position
        # imaged last, the height the focus was last sent to (None: unknown,
        # e.g. after the autofocus), moves made, moves with the clearance.
        zmoves = {'prev': None, 'z': None, 'n': 0, 'cleared': 0}
        # Extended dynamic range: what each merge measured this timepoint.
        hdr_seen: dict = {}

        def _wait_next(cyc, t0) -> bool:
            """Wait until the next timepoint is due (the camera slowed
            meanwhile when there are more than 15 s); False if stopped."""
            if interval_s - (time.time() - t0) > 15.0:
                _idle(True)
            try:
                return _wait_next_(cyc, t0)
            finally:
                _idle(False)

        def _wait_next_(cyc, t0) -> bool:
            while time.time() - t0 < interval_s:
                if cancel.is_set():
                    break
                remaining = interval_s - (time.time() - t0)
                self._set_status(
                    f'Protocol: cycle {cyc + 1}/{cycles} done, '
                    f'next in {remaining / 60:.1f} min')
                _progress(cyc, note=(
                    f'timepoint {cyc + 1} of {cycles} done, next '
                    f'in {experiment.duration_text(remaining)}'))
                time.sleep(min(2.0, max(remaining, 0.1)))
            return not cancel.is_set()

        def _proc_off(reason: str) -> None:
            """The online processing is switched off for the rest of the
            run (it must never be what fills the disk); its working copies
            are deleted; the acquisition goes on."""
            if proc is None or proc.off:
                return
            state['proc_off'] = reason
            try:
                proc.switch_off(reason)
            except Exception:
                pass
            try:
                saver.stop_planes()
            except Exception:
                pass
            text = run_space.proc_off_text(reason)
            state['log'].write('WARNING ' + text)
            self._set_status(text.upper()[:1] + text[1:])

        def _sizes() -> tuple[float, float, float]:
            """(GB a timepoint leaves on the destination, GB it needs on
            the local disk while taken, GB written so far), measured over
            the timepoints taken once there are any."""
            written = None
            try:
                if mirror is not None:
                    written = mirror.run_bytes() / 2 ** 30
                elif state['free0'] is not None:
                    now_free = run_guard.free_disk_gb(base_dir)
                    if now_free is not None:
                        written = state['free0'] - now_free
            except Exception:
                written = None
            tp = run_space.per_timepoint(
                written, state['taken_tp'] + (state['taken_before']
                                              if mirror is not None else 0),
                est_tp_gb)
            planes = planes_tp_gb if proc is not None and not proc.off \
                else 0.0
            return tp, tp + planes, written or 0.0

        def _space_check(cyc: int):
            """At the start of a timepoint: go on, skip it, switch the
            processing off, or stop because the destination is full
            (run_space.decide); the forecast line in run.log."""
            tp, local_tp, _w = _sizes()
            local_free = run_guard.free_disk_gb(base_dir)
            dest_free = mirror.dest_free() if mirror is not None else None
            waiting = (run_mirror.waiting_gb(self._mirrors)
                       if mirror is not None else 0.0)
            d = run_space.decide(
                buffered=mirror is not None, local_free_gb=local_free,
                dest_free_gb=dest_free, tp_gb=tp, local_tp_gb=local_tp,
                waiting_gb=waiting, cap_gb=state['cap_gb'],
                deletes=bool(self.buffer_delete_on),
                proc_on=proc is not None and not proc.off,
                proc_backlog_tp=(proc.backlog_timepoints()
                                 if proc is not None else 0.0),
                floor_gb=reserve_gb, dest_name=dest_name,
                local_name=local_name)
            if d.proc_off:
                _proc_off(d.proc_reason)
            if d.action == 'go':
                f = run_space.forecast(
                    tp_gb=tp, left=cycles - cyc, local_free_gb=local_free,
                    dest_free_gb=(dest_free if mirror is not None
                                  else local_free),
                    buffered=mirror is not None, waiting_gb=waiting,
                    local_tp_gb=local_tp, cap_gb=state['cap_gb'],
                    interval_s=interval_s, measured_over=state['taken_tp'],
                    floor_gb=reserve_gb, dest_name=dest_name,
                    local_name=local_name)
                state['log'].write(f['line'])
                if f['warning']:
                    state['log'].write('WARNING ' + f['warning'])
                    if f['warning'] != state['warned']:
                        state['warned'] = f['warning']
                        self._set_status('WARNING: ' + f['warning'])
            return d

        def _proc_guard() -> None:
            """Between positions: the processing switched off when it
            falls behind or the local disk gets low."""
            if proc is None or proc.off:
                return
            try:
                backlog = proc.backlog_timepoints()
            except Exception:
                return
            if backlog > run_space.MAX_BACKLOG_TP:
                _proc_off(f'it was {backlog:.1f} timepoints behind')

        def _run():
            first = resume['plan']['next'] - 1 if resume else 0
            for cyc in range(cycles):
                if cyc < first:
                    # Carried on: taken (or missed) before the interruption.
                    prog['done'] += cycle_total
                    continue
                t0 = time.time()
                if resume and interval_s > 0:
                    # On the run's original clock.
                    t0 = t_run + cyc * interval_s
                    while time.time() < t0 and not cancel.is_set():
                        left_s = t0 - time.time()
                        self._set_status(
                            f'Carrying on the run: timepoint {cyc + 1} of '
                            f'{cycles} in {left_s / 60:.1f} min')
                        _progress(cyc, note=(
                            f'carried on: timepoint {cyc + 1} of {cycles} in '
                            f'{experiment.duration_text(left_s)}'))
                        time.sleep(min(2.0, max(left_s, 0.1)))
                if cancel.is_set():
                    break
                # The camera's temperature: written down; too hot, this
                # timepoint waits (held, not skipped) until it has cooled.
                _temp_check(cyc)
                if cancel.is_set():
                    break
                self._set_status(f'Protocol timepoint {cyc + 1}/{cycles}...')
                prog['cyc_done'] = 0
                prog['t0'] = t0

                # Space (run_space): the destination full is the one clean
                # stop; the local buffer or disk full skips this timepoint
                # (the schedule kept) until the copying has made room.
                try:
                    d = _space_check(cyc)
                except Exception as e:
                    state['log'].error('the space check failed', e)
                    d = run_space.Decision()
                if d.action == 'stop':
                    state['how'] = 'stopped: ' + d.reason
                    state['log'].error(
                        f'timepoint {cyc + 1}: STOPPED, {d.reason}'
                        + (f'; the copying of what was taken goes on '
                           f'({mirror.progress()})' if mirror is not None
                           else ''))
                    self._set_status(
                        f'PROTOCOL STOPPED at timepoint {cyc + 1} of {cycles}: '
                        f'{d.reason}. Everything taken is saved'
                        + ('; the copying of it goes on' if mirror is not None
                           else ''))
                    cancel.set()
                    break
                if d.action == 'skip':
                    state['skipped'].append(cyc + 1)
                    state['log'].error(
                        f'timepoint {cyc + 1} SKIPPED: {d.reason}; '
                        + (mirror.progress() if mirror is not None else ''))
                    self._set_status(
                        f'TIMEPOINT {cyc + 1} SKIPPED: {d.reason}. '
                        + (mirror.progress() if mirror is not None else ''))
                    prog['done'] += cycle_total
                    if cyc < cycles - 1 and not _wait_next(cyc, t0):
                        break
                    continue

                # Autofocus at the one AF point (every af_every-th
                # timepoint). Its result moves the whole focus surface up
                # or down by the measured drift.
                state['log'].state(f'timepoint {cyc + 1} of {cycles} starts;')
                if do_af and cyc % af_every == 0:
                    _progress(cyc, note=f'timepoint {cyc + 1} of {cycles}: '
                                        f'autofocus at the AF point')
                    self.watchdog.beat('run', 600.0,
                                       f'autofocus, timepoint {cyc + 1}')
                    try:
                        ax, ay = self.surface.anchor_xy
                        self._safe_goto(ax, ay, None)
                        cfg = self._anchor_af_cfg()
                        best, af_ok = acq.autofocus_checked(
                            self.hw, cfg, self._cs(AF_CHANNEL),
                            cancel=cancel, status_cb=self._set_status,
                            template=self.af_template,
                            high_stability=self.high_stability_on,
                            method=self.af_method)
                    except Exception as e:
                        # Imaged at the focus of the last good autofocus.
                        state['log'].error(
                            f'autofocus at timepoint {cyc + 1} failed', e)
                        best, af_ok = None, False
                        af_state['missed'] += 1
                    if best is not None and af_ok:
                        if self.surface.ref_z is None:
                            self.surface.set_reference_z(best)
                        else:
                            self.surface.update_cycle(best)
                        self._af_window_follow()
                        Clock.schedule_once(
                            lambda dt: self._refresh_surface_info(), 0)
                    elif best is not None:
                        # No focus found: this timepoint is imaged at the
                        # focus of the last good autofocus.
                        af_state['missed'] += 1
                    if cancel.is_set():
                        break

                drift = self.surface.drift_um
                zmoves.update(prev=None, z=None, n=0, cleared=0)
                for pi, p in enumerate(positions):
                    if cancel.is_set():
                        break
                    if state['cut']:
                        break
                    free = run_guard.free_disk_gb(base_dir)
                    if free is not None and free < reserve_gb:
                        if mirror is not None:
                            # The local buffer's disk is low, the destination
                            # is not: the rest of this timepoint is skipped,
                            # the run goes on (run_space).
                            _proc_off(f'the local disk {local_name} had '
                                      f'{free:.1f} GB free')
                            state['log'].error(
                                f'timepoint {cyc + 1} CUT SHORT before '
                                f'{p["name"]}: the local disk {local_name} has '
                                f'{free:.1f} GB free (nothing is written below '
                                f'{reserve_gb:.1f} GB); the run goes on when '
                                f'the copying to {dest_name} has made room')
                            self._set_status(
                                f'TIMEPOINT {cyc + 1} CUT SHORT: the local disk '
                                f'is low ({free:.1f} GB free); the run goes on '
                                f'when the copying has made room')
                            break
                        state['how'] = (f'stopped: the drive {local_name} is '
                                        f'full ({free:.1f} GB free)')
                        state['log'].error(state['how'])
                        self._set_status(f'PROTOCOL STOPPED - {state["how"]}; '
                                         f'everything taken so far is saved')
                        cancel.set()
                        break
                    _proc_guard()
                    where = (f't{cyc + 1} {p["name"]} '
                             f'({p["well"] or "-"} {p["site"]})')
                    self.watchdog.beat('run', 600.0, where)
                    try:
                        taken = _position(cyc, pi, p, drift, t0)
                    except Exception as e:
                        _position_failed(f'{where} failed', e)
                        continue
                    finally:
                        # 'position' format: this position's file is
                        # complete and closed now, whatever happened.
                        try:
                            saver.end_position()
                        except Exception as e:
                            state['log'].error(
                                f'{where}: closing its file failed', e)
                    if taken is None:
                        continue            # cancelled part way
                    if taken == 0:
                        _position_failed(f'{where}: no image from the camera')
                    else:
                        state['failed'] = 0
                        state['log'].write(f'{where}: {taken} images')
                self._persist()
                self.watchdog.rest('run')
                for line in self._hdr_lines(hdr_seen, cyc + 1):
                    state['log'].write(line)
                hdr_seen.clear()
                state['log'].write(
                    f'timepoint {cyc + 1}: {zmoves["n"]} focus moves for '
                    f'{len(positions)} positions ({zmoves["cleared"]} with '
                    f'the objective lowered for the move: first position and '
                    f'changes of well)')
                if not cancel.is_set():
                    state['taken_tp'] += 1
                state['cut'] = False

                if cyc < cycles - 1 and not _wait_next(cyc, t0):
                    break
            Clock.schedule_once(lambda dt: setattr(self, 'live_channel', 'OFF'), 0)
            if not state['how']:        # else the status says why it stopped
                self._set_status(
                    f'Protocol finished -> {base_dir}' + (
                        f'  |  AUTOFOCUS FOUND NO FOCUS at '
                        f'{af_state["missed"]} of {cycles} timepoints: those '
                        f'were imaged at the last good focus'
                        if af_state['missed'] else ''))
            if proc is not None:
                # Videos need every timepoint, so they are made now; the
                # processing thread reports when it is through.
                state['proc_told'] = True
                proc.finish()

        def _position(cyc, pi, p, drift, t0):
            """Image one position at one timepoint: every colour and plane.
            Returns how many images were taken, or None when cancelled."""
            files: dict = {}
            complete = True
            taken = 0
            base_z = None
            if self.use_surface_on and self.surface.points and \
                    self.surface.current_z is not None:
                base_z = self.surface.z_at(p['x_um'], p['y_um'])
            if base_z is None:
                base_z = p['z_um'] + drift
            self._set_status(f'Timepoint {cyc + 1}/{cycles}: '
                             f'{p["name"]}...')
            # Every colour's planes first: the z-stack, centered on the
            # focus (plus the colour's offset) and taken from the top of
            # the range down - or that one center plane where the well
            # opted out.
            plan = []
            opt = self.zstack_optout.get(p['well'] or '', ())
            for ch in channels:
                cs = self.channel_settings[ch]
                if '*' in opt or ch in opt:
                    planes = [base_z + (cs.z_offset_um if
                                        self.use_z_offsets_on else 0.0)]
                else:
                    planes = acq.zstack_planes(
                        base_z, cs, self.use_z_offsets_on)[::-1]
                plan.append((ch, cs, [max(float(z), 0.0) for z in planes]))
            # The focus moves only where it has to (owner's wish,
            # 2026-12-17): the objective is lowered for the move only when
            # the well changes (experiment.needs_clearance), goes straight
            # to the first image's height, and then moves only where a
            # colour's offset or a z-stack asks for another height.
            first_z = plan[0][2][0] if plan and plan[0][2] else base_z
            at_z = zmoves['z']        # where the run last sent the focus
            if at_z is None or experiment.needs_clearance(zmoves['prev'], p):
                self._safe_goto(p['x_um'], p['y_um'], first_z)
                zmoves['n'] += 2 if self.travel_clearance_um > 0 else 1
                zmoves['cleared'] += 1
                at_z = first_z
            else:
                self.hw.move_xy(p['x_um'], p['y_um'])
                if at_z is None or abs(first_z - at_z) > experiment.FOCUS_TOL_UM:
                    self.hw.move_z(first_z)
                    zmoves['n'] += 1
                    at_z = first_z
            zmoves['prev'] = p
            zmoves['z'] = at_z
            for ch, cs, planes in plan:
                if cancel.is_set():
                    break
                self.hw.set_channel(ch, cs)
                # Field flattening ('flatten'): the colour's correction is
                # measured from its first plane here, with the light off
                # (Quark takes a good part of a second), and divided out of
                # every plane of it, so a z-stack is corrected as one.
                flatten = flat_cfg is not None and ch in flat_cfg['colours']
                factor, measured, relight = None, False, False
                for zi, z in enumerate(planes, 1):
                    if cancel.is_set():
                        break
                    self.watchdog.beat('run', 600.0, f'{p["name"]} {ch} '
                                       f'plane {zi}, timepoint {cyc + 1}')
                    if abs(z - at_z) > experiment.FOCUS_TOL_UM:
                        self.hw.move_z(z)
                        zmoves['n'] += 1
                        at_z = zmoves['z'] = z
                    settle = 0.2 if zi == 1 else 0.1
                    if relight:
                        self.hw.set_channel(ch, cs)
                        relight, settle = False, 0.2
                    frame, hinfo = self.hw.grab_channel(cs, settle)
                    t_grab = time.time() - t_run
                    if frame is None:
                        complete = False
                        state['missing'] += 1
                        continue
                    exp_ms = cs.exposure_ms
                    if hinfo is not None:
                        # Extended dynamic range: a stored value is what
                        # this (longer) exposure would have recorded.
                        exp_ms = hinfo['equivalent_ms']
                        hdr_seen.setdefault(ch, []).append(hinfo)
                    if apply_reference and ch not in ref_missing:
                        frame = self.shading.apply(frame, ch, z)
                    elif flatten:
                        if not measured:
                            measured = True
                            self.hw.leds_off()
                            relight = zi < len(planes)
                            factor = self.flat_run_measure(
                                frame, ch, flat_cfg, flat_stats)
                        frame = self.flat_run_apply(frame, ch, factor,
                                                    flat_stats)
                    path = saver.save(
                        frame, well=p['well'], site=p['site'],
                        z_index=zi, channel=ch, timepoint=cyc + 1,
                        x_um=p['x_um'], y_um=p['y_um'], z_um=z,
                        t_s=t_grab,
                        exposure_ms=exp_ms)
                    taken += 1
                    if path is not None:
                        files.setdefault(ch, []).append(path)
                    prog['done'] += 1
                    prog['cyc_done'] += 1
                    _progress(
                        cyc, well=p['well'],
                        well_i=well_order.index(p['well'] or '') + 1,
                        wells=len(well_order), site=p['site'],
                        site_i=site_no[pi],
                        sites=in_well[p['well'] or ''], channel=ch,
                        plane=zi, planes=len(planes),
                        file=os.path.basename(
                            path if (path and fmt == 'single')
                            else saver.last_path if fmt == 'position'
                            else well_file.run_path(base_dir, fmt)
                            if well_file.whole_run(fmt)
                            else well_file.well_path(
                                base_dir, p['well'], fmt)))
                    # The image stays on the plate map where it
                    # was taken (middle plane of a z-stack).
                    if zi == (len(planes) + 1) // 2:
                        self.leave_preview(ch, self._hdr_shown(frame, hinfo),
                                           p['x_um'], p['y_um'])
            self.hw.leds_off()
            # All colours and planes of this position are on
            # disk: it can be composited, and it counts toward
            # its well's stitch.
            if cancel.is_set():
                return None
            if proc is not None and complete:
                proc.position_done(pi, cyc + 1, files, t0 - t_run)
            return taken

        self._bg(_job, busy_job=True)

    # -------------------------------------------------------- persistence

    def _persist(self):
        payload = {
            'channel_settings': acq.channel_settings_to_dict(self.channel_settings),
            'a1_stage_um': self.a1_stage_um,
            'plate_axes_v2': True,
            'plate_sign_x': self.plate_sign_x,
            'plate_sign_y': self.plate_sign_y,
            'base_um_per_px': self.base_um_per_px,
            'objective_name': self.objective_name,
            'img_sign_x': self.img_sign_x,
            'img_sign_y': self.img_sign_y,
            'af_config': {
                'z_bottom_um': self.af_config.z_bottom_um,
                'z_top_um': self.af_config.z_top_um,
                'step_um': self.af_config.step_um,
                'channel': self.af_config.channel,
            },
            'surface': self.surface.to_dict(),
            'labware_name': self.labware_name,
            'plate_cal': self.plate_cal.to_dict() if self.plate_cal else None,
            'use_surface_on': self.use_surface_on,
            'use_z_offsets_on': self.use_z_offsets_on,
            'af_each_cycle_on': self.af_each_cycle_on,
            'output_dir': self.output_dir,
            'protocol_positions': self.protocol_positions,
            'travel_clearance_um': self.travel_clearance_um,
            'img_cal': self.img_cal,
            'img_handed': int(self.img_handed or 0),
            'af_channel': self.af_channel,
            'high_stability_on': self.high_stability_on,
            'af_method': self.af_method,
            'autoscale_on': self.autoscale_on,
            'clip_overlay_on': self.clip_overlay_on,
            'shading_focus_z': self.shading_focus_z,
            'protocol_dir': self.protocol_dir,
            'zstack_dir': self.zstack_dir,
            'save_format': self.save_format,
            'save_format_v2': True,
            'spool_dir': self.spool_dir,
            'buffer_gb': float(self.buffer_gb),
            'buffer_delete_on': bool(self.buffer_delete_on),
            'zman_mode': self.zman_mode,
            'zman_order': self.zman_order,
            'panel_widths': self.panel_widths,
            'zman_step': self.zman_step_text,
            'map_mirror': bool(self.map_flip_x),
            'lens_work_z': self.lens_work_z,
            'lens_load_z': self.lens_load_z,
            'live_shading': self.live_shading,
            'shading_set': self.shading_set,
            'acq': {'z_on': bool(self.acq_use_z),
                    'tiles_on': bool(self.acq_use_tiles),
                    'times': self.acq_times_text,
                    'interval': self.acq_interval_text,
                    'autosave': bool(self.acq_autosave_on),
                    'dir': self.acq_autosave_dir},
            'work_at_start_on': bool(self.work_at_start_on),
            'protocol_optin_v2': True,
            'no_plate_on': self.no_plate_on,
            'focus_mode': self.wiz_focus_mode,
            'focus_moves': self.focus_moves,
            'well_centres': self.well_centres,
            'af_every_n': int(self.af_every_n),
            'zplan': self.zplan,
            'zstack_optout': self.zstack_optout,
            'compose_on': bool(self.compose_on),
            'stitch_on': bool(self.stitch_on),
            'run_shading': self.run_shading,
            'stitch_ref': self.stitch_ref,
            'post_process_on': bool(self.post_process_on),
            'post_video_on': bool(self.post_video_on),
            'bit_depth': int(self.bit_depth_wanted),
            'conversion_gain': self.conv_gain_wanted,
            'temp_guard_on': bool(self.temp_guard_on),
            'temp_pause_c': float(self.temp_pause_c),
            'temp_resume_c': float(self.temp_resume_c),
            'temp_idle_slow_on': bool(self.temp_idle_slow_on),
            'live_design': self.live_to_settings(),
            'field_flatten': self.flat_to_settings(),
            **self.ws_to_settings(),
        }
        try:
            acq.save_settings(payload)
            self._settings_save_failed = False
        except Exception as e:
            # Say so (once): settings that cannot be saved are the ones
            # that "revert" at the next launch.
            if not getattr(self, '_settings_save_failed', False):
                self._settings_save_failed = True
                self._set_status(f'SETTINGS NOT SAVED to {acq.SETTINGS_PATH} '
                                 f'({type(e).__name__}: {e})')
        self._autosave_protocol()

    def _load_persisted(self):
        d = acq.load_settings()
        if not d:
            self.shading.load_all()
            return
        # The user's folders first and on their own: a problem with any
        # other setting below must not put them back to the defaults.
        if isinstance(d.get('output_dir'), str) and d['output_dir'].strip():
            self.output_dir = d['output_dir']
        if isinstance(d.get('protocol_dir'), str) and d['protocol_dir'].strip():
            self.protocol_dir = d['protocol_dir']
        if isinstance(d.get('zstack_dir'), str):
            self.zstack_dir = d['zstack_dir'].strip()
        # (settings from before the 'position' format start with it: it is
        # the default now; a choice made since is kept)
        if d.get('save_format') in well_file.SAVE_FORMATS and \
                d.get('save_format_v2'):
            self.save_format = d['save_format']
        if isinstance(d.get('spool_dir'), str):
            self.spool_dir = d['spool_dir'].strip()
        try:
            self.buffer_gb = max(float(d.get('buffer_gb', 300.0)), 1.0)
        except (TypeError, ValueError):
            pass
        self.buffer_delete_on = bool(d.get('buffer_delete_on', True))
        self.live_from_settings(d)
        self.flat_from_settings(d)
        self.ws_from_settings(d)
        self.zman_mode = ('centre' if d.get('zman_mode') == 'centre'
                          else 'ends')
        self.zman_order = ('channel' if d.get('zman_order') == 'channel'
                           else 'slice')
        try:
            self.zman_step_text = f"{abs(float(d.get('zman_step', 5))):g}"
        except (TypeError, ValueError):
            pass
        try:
            self.panel_widths = {
                k: float(v) for k, v in (d.get('panel_widths') or {}).items()
                if k in self.PANEL_DEFAULT_DP and float(v) > 0}
        except (TypeError, ValueError, AttributeError):
            self.panel_widths = {}
        # (a new key: the 'map_flip_x' saved while mirrored was the
        # default is not read back, so A1 returns to the top left)
        self.map_flip_x = bool(d.get('map_mirror', False))
        self.work_at_start_on = bool(d.get('work_at_start_on', True))
        try:
            self.lens_work_z = {
                str(k): min(max(float(v), 0.0), self.Z_TRAVEL_UM)
                for k, v in (d.get('lens_work_z') or {}).items()}
        except (TypeError, ValueError):
            self.lens_work_z = {}
        try:
            self.lens_load_z = {
                str(k): min(max(float(v), 0.0), self.Z_TRAVEL_UM)
                for k, v in (d.get('lens_load_z') or {}).items()}
        except (TypeError, ValueError):
            self.lens_load_z = {}
        self.shading_set = str(d.get('shading_set', '') or '')
        if d.get('live_shading') in self.LIVE_SHADING_MODES:
            self.set_live_shading(d['live_shading'], quiet=True)
        a = d.get('acq') or {}
        if isinstance(a, dict):
            # (A new key: the switches saved before 2026-12-10 started off.)
            self.acq_use_z = bool(a.get('z_on', True))
            self.acq_use_tiles = bool(a.get('tiles_on', True))
            self.acq_times_text = str(a.get('times', '1'))
            self.acq_interval_text = str(a.get('interval', '0'))
            self.acq_autosave_on = bool(a.get('autosave', False))
            self.acq_autosave_dir = str(a.get('dir', '') or '')
        try:
            self.channel_settings = acq.channel_settings_from_dict(
                d.get('channel_settings', {}))
            if AF_CHANNEL not in (d.get('channel_settings') or {}):
                # Saved before there was an Autofocus channel.
                acq.adopt_af_channel(self.channel_settings,
                                     d.get('af_channel', 'BF'),
                                     bool(d.get('af_each_cycle_on', True)))
            a1 = d.get('a1_stage_um')
            self.a1_stage_um = tuple(a1) if a1 else None
            if d.get('plate_axes_v2'):
                self.plate_sign_x = float(d.get('plate_sign_x', acq.STAGE_AXES[0]))
                self.plate_sign_y = float(d.get('plate_sign_y', acq.STAGE_AXES[1]))
            else:
                # Saved before 2026-12-15, when the plate was taken to lie
                # the other way round on the stage (A1 landed on H12): the
                # Lumascope's directions, and a "Set A1 = here" anchor,
                # which was really the last well, moved to the real A1.
                old = (float(d.get('plate_sign_x', 1.0)),
                       float(d.get('plate_sign_y', 1.0)))
                self.plate_sign_x, self.plate_sign_y = acq.STAGE_AXES
                self._a1_was_last_well = old if self.a1_stage_um else None
            self.base_um_per_px = float(d.get('base_um_per_px', DEFAULT_UM_PER_PX))
            if d.get('objective_name') in self.objectives:
                self.objective_name = d['objective_name']
            self.img_sign_x = float(d.get('img_sign_x', 1.0))
            self.img_sign_y = float(d.get('img_sign_y', 1.0))
            af = d.get('af_config', {})
            self.af_config = AutofocusConfig(
                z_bottom_um=float(af.get('z_bottom_um', 0.0)),
                z_top_um=float(af.get('z_top_um', 200.0)),
                step_um=float(af.get('step_um', 10.0)),
                channel=AF_CHANNEL)
            if d.get('surface'):
                self.surface.from_dict(d['surface'])
            self.surface.anchor_channel = AF_CHANNEL
            lw_name = d.get('labware_name')
            if lw_name and self.labware_lib.get(lw_name) is not None:
                self.current_labware = self.labware_lib.get(lw_name)
            cal = d.get('plate_cal')
            if cal and cal.get('matrix') and \
                    cal.get('labware_name') == self.current_labware.name:
                pc = PlateCalibration(self.current_labware)
                pc.from_dict(cal)
                # Re-solve from the stored marks, so a calibration made
                # by an earlier version gets the current (measured-well)
                # solution; one that cannot be right is not used.
                if pc.complete:
                    pc.solve()
                if pc.backwards():
                    # Made while the guide went to the wrong corner: the
                    # well it called A1 was the last well of the last row.
                    pc.turn_180()
                    self._cal_log(
                        'stored calibration TURNED BY 180 DEGREES at launch: '
                        'the well it called A1 is the last well of the last '
                        'row on this stage; A1 is now at stage '
                        f'({pc.a1_center_stage_um[0]:.0f}, '
                        f'{pc.a1_center_stage_um[1]:.0f}) um')
                    self._plate_turned_note = True
                if pc.scale_ok():
                    self.plate_cal = pc
                else:
                    self._cal_log('stored calibration dropped at launch: '
                                  + '; '.join(t for _, t in
                                              pc.scale_problems())
                                  or 'row and column pitch do not agree')
            self.use_surface_on = bool(d.get('use_surface_on', True))
            self.use_z_offsets_on = bool(d.get('use_z_offsets_on', True))
            self.no_plate_on = bool(d.get('no_plate_on', False))
            if d.get('focus_mode') in experiment.FOCUS_MODES:
                self.wiz_focus_mode = d['focus_mode']
            self.focus_moves = dict(d.get('focus_moves') or {})
            self.well_centres = dict(d.get('well_centres') or {})
            self.af_every_n = max(int(d.get('af_every_n', 1)), 1)
            self.zplan.update(d.get('zplan') or {})
            self.af_each_cycle_on = self._af_cs().enabled
            self.compose_on = bool(d.get('compose_on', False))
            self.stitch_on = bool(d.get('stitch_on', False))
            if d.get('run_shading') in online_processing.SHADING_MODES:
                self.run_shading = d['run_shading']
            if d.get('stitch_ref') in list(acq.CHANNELS) + ['auto']:
                self.stitch_ref = d['stitch_ref']
            self.post_process_on = bool(d.get('post_process_on', True))
            self.post_video_on = bool(d.get('post_video_on', True))
            if d.get('bit_depth') in (8, 10, 12, 16):
                self.bit_depth_wanted = int(d['bit_depth'])
            if d.get('conversion_gain') in ('', 'Low', 'High'):
                self.conv_gain_wanted = d['conversion_gain']
            self.temp_guard_on = bool(d.get('temp_guard_on', True))
            self.temp_idle_slow_on = bool(d.get('temp_idle_slow_on', True))
            self.temp_pause_c, self.temp_resume_c = camera_temp.limits(
                d.get('temp_pause_c', camera_temp.PAUSE_C),
                d.get('temp_resume_c', camera_temp.RESUME_C))
            # Every launch starts with an empty plate: no selected wells,
            # positions, z-stack opt-outs or focus map from the last run.
            # (Instrument settings and the plate calibration are kept; a
            # saved configuration brings its own back when loaded.)
            self.protocol_positions = []
            self.zstack_optout = {}
            self.surface.clear_points()
            self.travel_clearance_um = float(d.get('travel_clearance_um', 500.0))
            self.img_cal = d.get('img_cal')
            try:
                self.img_handed = int(d.get('img_handed', 0) or 0)
            except (TypeError, ValueError):
                self.img_handed = 0
            self.high_stability_on = bool(d.get('high_stability_on', False))
            if d.get('af_method') in acq.AF_METHODS:
                self.af_method = d['af_method']
            self.autoscale_on = bool(d.get('autoscale_on', self.autoscale_on))
            self.clip_overlay_on = bool(d.get('clip_overlay_on', True))
            fz = d.get('shading_focus_z')
            self.shading_focus_z = float(fz) if fz is not None else None
            # One-time migration: protocol membership became opt-in; clear
            # any enables carried over from older settings files.
            if not d.get('protocol_optin_v2'):
                for ch in CHANNELS:
                    self.channel_settings[ch].enabled = False
        except Exception as e:
            # Not silent: the rest of the settings after the failing one
            # keep their defaults for this session.
            try:
                import traceback
                os.makedirs(LOGS_DIR, exist_ok=True)
                with open(os.path.join(LOGS_DIR, 'errors.log'), 'a',
                          encoding='utf-8') as f:
                    f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")}  settings '
                            f'not fully loaded ({type(e).__name__}: {e})\n'
                            f'{traceback.format_exc()}\n')
            except Exception:
                pass
        self._keep_last_session()
        # The shading references of the lens that is selected, with the
        # user's own set over the general ones.
        self.shading.set_library(self.objective_name, self.shading_set)
        self._refresh_shading_sets()
        self.af_config.channel = AF_CHANNEL
        self.surface.anchor_channel = AF_CHANNEL
        self._refresh_channel_marks()   # the Autofocus channel's spinners

    def _keep_last_session(self):
        """The previous run's working state stays loadable as the
        configuration "_last_session" (the live autosave is about to be
        overwritten by this run's empty plate)."""
        try:
            import json
            import shutil
            src = os.path.join(self.protocol_dir, '_autosave.json')
            with open(src, 'r', encoding='utf-8') as f:
                if json.load(f).get('positions'):
                    shutil.copyfile(src, os.path.join(
                        self.protocol_dir, '_last_session.json'))
        except Exception:
            pass

    # ---------------------------------------------------------- fail safe

    def on_stop(self):
        """Tidy, fail-safe shutdown: cancel any acquisition, turn every LED
        off, park the stage (objective fully lowered, stage centered for
        lens access), then stop/disconnect the camera."""
        if getattr(self, '_shutdown_done', False):
            return
        self._shutdown_done = True
        try:
            self.worker.request_cancel()
            job = self.worker._thread
            if job is not None and job.is_alive():
                job.join(10.0)      # let it stop moving before we park
        except Exception:
            pass
        # A run whose thread is stuck in a driver call: its well files are
        # finished from here, so they are complete files.
        active = getattr(self, '_active_run', None)
        if active is not None:
            saver, run_log = active
            try:
                saver.close(timeout_s=10.0)
            except Exception as e:
                run_log.error('closing the well files at exit failed', e)
            run_log.end('LumaViewPro was closed during the run')
        try:
            self.hw.leds_off()
        except Exception:
            pass
        parked = bool(getattr(self, '_parked_early', False))
        if self.stage_connected:
            if not parked:      # (else done while the closing notice showed)
                print('[LumaViewPro] Parking: lowering the objective and '
                      'centering the stage...', flush=True)
                try:
                    parked = self.hw.park()
                except Exception:
                    pass
            if parked:
                # Tell the park guard there is nothing left for it to do.
                try:
                    os.makedirs(LOGS_DIR, exist_ok=True)
                    with open(PARKED_FLAG, 'w', encoding='utf-8') as f:
                        f.write(str(os.getpid()))
                except Exception:
                    pass
        cam = self.hw.camera
        if cam is not None:
            try:
                cam.stop_grabbing()
            except Exception:
                pass
            try:
                cam.disconnect()
            except Exception:
                pass
        try:
            self._persist()
        except Exception:
            pass
        print('[LumaViewPro] Shutdown complete (LEDs off, camera stopped, '
              + ('objective lowered and stage centered' if parked
                 else 'stage NOT parked') + ').', flush=True)


if __name__ == '__main__':
    _app = LumaViewProApp()
    try:
        _app.run()
    finally:
        # However the main loop ended, leave the microscope safe. If even
        # this cannot run (process killed), the park guard does it.
        try:
            _app.on_stop()
        except Exception:
            pass
