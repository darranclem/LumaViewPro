"""Plate mode and single-view mode, and the LIVE EXPERIMENT designer
(FRAP, photoactivation, optogenetics) of single-view mode.

Mixed into the application class, as the experiment wizard is.

- Plate mode (the window opens in it): the plate map fills the image area,
  with the live image drawn on it at its place; the panel on the right has
  the experiment setup wizard, the labware, the calibration and the
  positions. "Show camera view" under the image shows the camera instead
  for a while (the panels stay).
- Single-view mode: the camera fills the image area; the panel on the
  right has the live experiment designer instead, and a plot of the
  brightness of the region of interest under the image while one runs.

The designer edits a ``live_experiment.Design`` (phases: imaging,
stimulus, wait; repeats) and runs it with :func:`live_experiment.run`
through :class:`_ScopeOps`, which does the hardware and the files:

    live_<time>/experiment.json        the design and the settings used
    live_<time>/timeline.csv           every frame and every light on/off,
                                       on one clock, with the mean
                                       brightness of the region
    live_<time>/r001_p01_<phase>/<colour>.ome.tiff (+ <colour>.json)
                                       the frames of one phase of one
                                       repeat, one file per colour

written local first when the data folder is on a network or USB drive, as
protocol runs are (run_mirror).
"""

from __future__ import annotations

import copy
import csv
import glob
import json
import math
import os
import re
import threading
import time
from dataclasses import asdict

import numpy as np
from kivy.clock import Clock
from kivy.factory import Factory
from kivy.properties import (BooleanProperty, ListProperty, NumericProperty,
                             StringProperty)
from kivy.uix.boxlayout import BoxLayout

import acquisition as acq
import fast_timelapse
import live_experiment as le
import roi
import run_guard
import run_mirror
from acquisition import AF_CHANNEL, CHANNELS
from live_plot import RecoveryPlot

# RecoveryPlot is imported for the kv file (the plot under the camera view).
__all__ = ['LiveExperimentMixin', 'LivePhaseCard', 'RecoveryPlot']

# Colours of the plot lines, by imaged colour.
PLOT_RGBA = {'BLUE': (0.35, 0.55, 1.0, 1), 'GREEN': (0.3, 0.9, 0.4, 1),
             'RED': (1.0, 0.35, 0.3, 1), 'BF': (0.85, 0.85, 0.85, 1),
             'PC': (0.75, 0.75, 0.6, 1), 'DF': (0.6, 0.6, 0.75, 1)}
# A frame of the whole sensor when the camera cannot say (daA3840-45um).
FULL_FRAME_FPS = 38.0
# After a light is switched, frames are used from an exposure, a read-out
# of the whole sensor and this much later: the camera runs freely and reads
# its lines one after another, so the frame being taken at the switch (and
# the one after it) can hold lines exposed before it.
LIGHT_SETTLE_MARGIN_S = 0.02
# Free space a live experiment leaves on the disk it writes to: it stops
# (files closed) below this. The frames still in memory (up to 1 GB a
# colour) are written after the check.
LIVE_RESERVE_GB = 3.0
PLACEHOLDER_LOAD = 'Saved experiments...'


def light_settle_s(exposure_ms: float) -> float:
    """Seconds to wait after a light change before a frame is taken that was
    exposed wholly in the new light."""
    return (max(float(exposure_ms or 0.0), 0.0) / 1000.0
            + 1.0 / FULL_FRAME_FPS + LIGHT_SETTLE_MARGIN_S)


def _slug(text: str) -> str:
    s = re.sub(r'[^A-Za-z0-9]+', '_', text or '').strip('_')
    return s[:40] or 'phase'


def _g(v) -> str:
    return f'{v:g}' if v else ''


class LivePhaseCard(BoxLayout):
    """One phase in the designer (kv: LivePhaseImage, LivePhaseStim,
    LivePhaseWait). The text boxes call app.live_set as they change."""
    index = NumericProperty(0)
    last = BooleanProperty(False)
    words = StringProperty('')
    name = StringProperty('')
    channels = ListProperty([])
    interval = StringProperty('')
    frames = StringProperty('')
    duration = StringProperty('')
    area = StringProperty('full')
    lines = StringProperty('')
    light = StringProperty('BLUE')
    current = StringProperty('')
    on = StringProperty('')
    pulses = StringProperty('')
    off = StringProperty('')

    def load(self, p: le.Phase):
        self.name = p.name
        self.channels = list(p.channels)
        self.interval = f'{p.interval_s:g}'
        self.frames = _g(p.frames)
        self.duration = _g(p.duration_s)
        self.area = p.area
        self.lines = _g(p.lines)
        self.light = p.light
        self.current = str(p.current_ma)
        self.on = f'{p.on_s:g}'
        self.pulses = str(p.pulses)
        self.off = _g(p.off_s)


class LiveExperimentMixin:
    view_mode = StringProperty('plate')         # 'plate' or 'single'
    live_summary = StringProperty('')
    live_info = StringProperty('')
    live_files = ListProperty([])
    live_af_each = BooleanProperty(False)
    live_plot_log = BooleanProperty(False)
    live_plot_norm = BooleanProperty(True)
    live_plot_shown = BooleanProperty(False)
    live_running = BooleanProperty(False)

    live_design: le.Design = None
    _live_points: dict = None
    _live_lock = None
    _live_plot_dirty = False
    # True while the boxes are filled from the design: their on_text would
    # write them back into it (half-filled) and save that.
    _live_loading = False
    _live_fps_seen = None

    # ------------------------------------------------------------- modes

    def set_view_mode(self, mode: str):
        """'plate': the plate map in the image area and the plate panels;
        'single': the camera in the image area and the live experiment
        designer."""
        mode = 'single' if mode == 'single' else 'plate'
        if mode == 'single' and getattr(self, 'fmap_active', False):
            # Leaving would close the wizard and lose the points set so far.
            self._set_status('Finish or cancel the focus map (step 7) first; '
                             '"Show camera view" under the image shows the '
                             'camera')
            return
        self.view_mode = mode
        if mode == 'plate':
            self.set_map_big(not self.no_plate_on)
            self._set_status('Plate mode: the plate map is the image area '
                             '("Show camera view" under it for the camera)')
        else:
            if getattr(self, 'wiz_active', False):
                self.wiz_close()
            self.set_map_big(False)
            self.live_refresh()
            self._set_status('Single view: the camera fills the image area; '
                             'LIVE EXPERIMENT on the right')

    def live_on_start(self):
        """From on_start: the designer as it was last, and plate mode."""
        self._live_lock = threading.Lock()
        self._live_points = {}
        if self.live_design is None:
            self.live_design = le.frap()
        self.live_refresh_files()
        Clock.schedule_once(lambda dt: self.live_rebuild(), 0)
        Clock.schedule_once(lambda dt: self.set_view_mode('plate'), 0.5)
        Clock.schedule_interval(self._live_plot_tick, 0.5)

    # ---------------------------------------------------- settings file

    def live_to_settings(self) -> dict:
        return le.to_dict(self.live_design) if self.live_design else {}

    def live_from_settings(self, d: dict):
        try:
            if isinstance(d.get('live_design'), dict) and \
                    d['live_design'].get('phases'):
                self.live_design = le.from_dict(d['live_design'])
                self.live_af_each = self.live_design.af_each_repeat
        except Exception:
            self.live_design = None

    # ----------------------------------------------------------- editing

    def _live_box(self):
        return self.root.ids.get('live_phases_box') if self.root else None

    def live_rebuild(self):
        """The phase cards, from the design."""
        box = self._live_box()
        if box is None or self.live_design is None:
            return
        d = self.live_design
        # The boxes' on_text writes them into the design as they are set;
        # not while they are filled from it (it would take the other boxes'
        # old texts, and save that).
        self._live_loading = True
        try:
            box.clear_widgets()
            n = len(d.phases)
            for i, p in enumerate(d.phases):
                cls = {'image': 'LivePhaseImage', 'stimulus': 'LivePhaseStim',
                       'wait': 'LivePhaseWait'}[p.kind]
                card = getattr(Factory, cls)()
                card.index = i
                card.last = i == n - 1
                card.load(p)
                box.add_widget(card)
            ids = self.root.ids
            if 'live_repeats_input' in ids:
                reps, every, name = d.repeats, d.repeat_every_s, d.name
                ids.live_repeats_input.text = str(reps)
                ids.live_every_input.text = f'{every:g}' if every else ''
                ids.live_name_input.text = name
        finally:
            self._live_loading = False
        self.live_af_each = d.af_each_repeat
        self.live_refresh()

    def live_refresh(self, *_):
        """The plan in words, and each card's line."""
        if self.live_design is None:
            return
        box = self._live_box()
        if box is not None:
            for card in box.children:
                i = card.index
                if i < len(self.live_design.phases):
                    p = self.live_design.phases[i]
                    card.words = le.describe(
                        p, self._live_round_s(p) if p.kind == 'image'
                        else None)
        self.live_summary = le.summary(
            self.live_design, self._live_round_s,
            has_region=self.roi_region is not None)

    def _live_changed(self, rebuild=False):
        if rebuild:
            self.live_rebuild()
        else:
            self.live_refresh()
        Clock.unschedule(self._live_persist)
        Clock.schedule_once(self._live_persist, 1.0)

    def _live_persist(self, *_):
        self._persist()

    def live_add(self, kind: str):
        if kind == 'stimulus':
            p = le.Phase('stimulus', light='BLUE', current_ma=le.MAX_CURRENT_MA,
                         on_s=1.0)
        elif kind == 'wait':
            p = le.Phase('wait', duration_s=60.0)
        else:
            last = next((q for q in reversed(self.live_design.phases)
                         if q.kind == 'image'), None)
            chans = list(last.channels) if last else \
                [self.selected_channel if self.selected_channel in CHANNELS
                 else 'GREEN']
            p = le.Phase('image', channels=chans, interval_s=1.0,
                         duration_s=60.0)
        self.live_design.phases.append(p)
        self._live_changed(rebuild=True)

    def live_remove(self, i: int):
        if 0 <= i < len(self.live_design.phases):
            del self.live_design.phases[i]
            self._live_changed(rebuild=True)

    def live_duplicate(self, i: int):
        if 0 <= i < len(self.live_design.phases):
            self.live_design.phases.insert(
                i + 1, copy.deepcopy(self.live_design.phases[i]))
            self._live_changed(rebuild=True)

    def live_move(self, i: int, step: int):
        ph = self.live_design.phases
        j = i + step
        if 0 <= i < len(ph) and 0 <= j < len(ph):
            ph[i], ph[j] = ph[j], ph[i]
            self._live_changed(rebuild=True)

    def live_set(self, i: int, key: str, text):
        """A field of phase ``i`` from its text box (or a value)."""
        if self._live_loading or self.live_design is None or \
                not 0 <= i < len(self.live_design.phases):
            return
        p = self.live_design.phases[i]
        kinds = {'interval_s': float, 'frames': int, 'duration_s': float,
                 'lines': int, 'current_ma': int, 'on_s': float,
                 'pulses': int, 'off_s': float}
        if key in kinds:
            try:
                v = kinds[key](float(str(text).strip() or 0))
            except ValueError:
                return
            v = max(v, 0)
            if key == 'current_ma':
                v = min(v, le.MAX_CURRENT_MA)
            if key == 'pulses':
                v = max(v, 1)
            setattr(p, key, v)
        elif key in ('name', 'light', 'area'):
            setattr(p, key, str(text))
        self._live_changed()

    def live_toggle_colour(self, i: int, ch: str):
        p = self.live_design.phases[i]
        if ch in p.channels:
            p.channels.remove(ch)
        else:
            p.channels = [c for c in le.COLOURS
                          if c in p.channels or c == ch]
        self._live_changed(rebuild=True)

    def live_set_area(self, i: int, area: str):
        self.live_design.phases[i].area = area
        self._live_changed(rebuild=True)

    def live_set_sequence(self, repeats_text: str, every_text: str,
                          name: str):
        d = self.live_design
        if self._live_loading or d is None:
            return
        try:
            d.repeats = max(int(float(repeats_text or 1)), 0)
        except ValueError:
            pass
        try:
            d.repeat_every_s = max(float(every_text or 0), 0.0)
        except ValueError:
            pass
        d.name = (name or '').strip() or 'live experiment'
        self._live_changed()

    def live_toggle_af(self):
        self.live_design.af_each_repeat = not self.live_design.af_each_repeat
        self.live_af_each = self.live_design.af_each_repeat
        self._live_changed()

    def live_preset(self, name: str):
        colour = self.selected_channel if self.selected_channel in \
            ('BLUE', 'GREEN', 'RED') else None
        if name == 'frap':
            self.live_design = le.frap(colour or 'GREEN')
        elif name == 'opto':
            self.live_design = le.optogenetics(colour or 'RED')
        else:
            self.live_design = le.Design(phases=[])
        self._live_changed(rebuild=True)
        self._set_status(f'Live experiment: {self.live_design.name} example '
                         f'loaded; change it to suit' if name != 'empty'
                         else 'Live experiment: empty, add phases')

    # ------------------------------------------------------ save / load

    def _live_dir(self) -> str:
        return os.path.join(self.protocol_dir or '.', 'live_experiments')

    def live_refresh_files(self):
        try:
            self.live_files = sorted(
                os.path.splitext(os.path.basename(f))[0]
                for f in glob.glob(os.path.join(self._live_dir(), '*.json')))
        except Exception:
            self.live_files = []

    def live_save(self):
        d = self.live_design
        try:
            os.makedirs(self._live_dir(), exist_ok=True)
            path = os.path.join(self._live_dir(), _slug(d.name) + '.json')
            le.save(d, path)
            self.live_refresh_files()
            self._set_status(f'Live experiment saved: {path}')
        except Exception as e:
            self._set_status(f'Live experiment NOT saved: {e}')

    def live_load(self, name: str, spinner=None):
        """``spinner``: the list it was chosen from, put back to its
        placeholder afterwards, so that the same design can be chosen again
        (to go back to it as saved)."""
        if not name or name not in self.live_files:
            return
        try:
            self.live_design = le.load(
                os.path.join(self._live_dir(), name + '.json'))
            self._live_changed(rebuild=True)
            self._set_status(f'Live experiment loaded: {name}')
        except Exception as e:
            self._set_status(f'Live experiment NOT loaded: {e}')
        if spinner is not None:
            Clock.schedule_once(
                lambda dt: setattr(spinner, 'text', PLACEHOLDER_LOAD), 0)

    # ------------------------------------------------------- estimates

    def _live_fps_full(self) -> float:
        """Frames a second of the whole frame, as the camera last said. It
        is asked only when the hardware is free at once: this runs on the
        window's thread, which must not wait (the stage homes under the
        same lock at start-up)."""
        hw = getattr(self, 'hw', None)
        lock = getattr(hw, 'lock', None)
        if hw is not None and lock is not None and \
                getattr(hw, 'camera', None) is not None and \
                not self.worker_busy and lock.acquire(blocking=False):
            try:
                fps = hw.camera_frame_rate()
                if fps and fps > 0:
                    self._live_fps_seen = float(fps)
            except Exception:
                pass
            finally:
                lock.release()
        return self._live_fps_seen or FULL_FRAME_FPS

    def _live_area_fraction(self, p) -> float:
        if p.area == 'region' and self.roi_region is not None:
            x0, y0, x1, y1 = roi.bounds(self.roi_region)
            return max(y1 - y0, 0.02)
        if p.area == 'lines' and p.lines > 0:
            return min(p.lines / 2160.0, 1.0)
        return 1.0

    def _live_round_s(self, p) -> float:
        """About how long one round of a phase's colours takes at full
        speed (exposure, read-out of the lines it reads, light switching:
        the wait for a frame exposed wholly in the new light, the frame
        thrown away after it, the frame used)."""
        if p.kind != 'image' or not p.channels:
            return 0.0
        readout = self._live_area_fraction(p) / self._live_fps_full()
        total = 0.0
        for ch in p.channels:
            exp_ms = self.channel_settings[ch].exposure_ms \
                if ch in self.channel_settings else 50.0
            frame = max(exp_ms / 1000.0, readout)
            total += frame if le.lit_throughout(p) else \
                light_settle_s(exp_ms) + 2 * frame + 0.03
        return total

    # ------------------------------------------------------------- plot

    def _live_plot_tick(self, dt):
        if not self._live_plot_dirty:
            return
        self._live_plot_dirty = False
        self.live_plot_redraw()

    def live_plot_redraw(self):
        plot = self.root.ids.get('live_plot') if self.root else None
        if plot is None or self._live_points is None:
            return
        series = []
        with self._live_lock:
            items = sorted((k, list(v)) for k, v in self._live_points.items())
        # Each repeat's clock starts at its first frame, whatever colour.
        rep_t0 = {}
        for (rep, ch), pts in items:
            if pts:
                rep_t0[rep] = min(rep_t0.get(rep, pts[0][0]), pts[0][0])
        for (rep, ch), pts in items:
            if not pts:
                continue
            # Normalised to the mean before the stimulus, or to the first
            # frame when the colour has none before it. A frame without a
            # mean of the shape (a strip that does not hold it) is nan.
            pre = [m for t, since, m in pts
                   if since is None and math.isfinite(m)] or \
                [next((m for t, since, m in pts if math.isfinite(m)), 1.0)]
            base = float(np.mean(pre)) if self.live_plot_norm else 1.0
            base = base or 1.0
            if self.live_plot_log:
                xy = [(since, m / base) for t, since, m in pts
                      if since is not None and since > 0]
            else:
                xy = [(t - rep_t0[rep], m / base) for t, since, m in pts]
            rgba = PLOT_RGBA.get(ch, (1, 1, 1, 1))
            if rep < max(rep_t0):
                rgba = rgba[:3] + (0.45,)
            series.append({'label': f'{ch} r{rep + 1}', 'rgba': rgba,
                           'points': xy})
        plot.x_label = ('s after the stimulus' if self.live_plot_log
                        else 's from the start of the repeat')
        plot.empty_text = ('No data yet' if not self.live_plot_log else
                           'Points appear after a stimulus (log time axis)')
        plot.log_x = self.live_plot_log
        plot.series = series

    def live_plot_toggle_log(self):
        self.live_plot_log = not self.live_plot_log
        self.live_plot_redraw()

    def live_plot_toggle_norm(self):
        self.live_plot_norm = not self.live_plot_norm
        self.live_plot_redraw()

    # -------------------------------------------------------------- run

    def live_run(self):
        if self.worker_busy:
            self._set_status('Busy: another acquisition is running')
            return
        if not self.camera_connected:
            self._set_status('Live experiment: no camera')
            return
        # The camera's own automatic gain / exposure off, the display
        # autoscale off (run_review_ui): refused if the camera will not.
        if not self._lock_exposure_for_run('Live experiment'):
            return
        # The run keeps the design as it is now: the designer stays open
        # for the next one while it runs.
        d = copy.deepcopy(self.live_design)
        problems = le.check(d, has_region=self.roi_region is not None)
        if problems:
            self._set_status('Live experiment: ' + ' '.join(problems))
            return
        keep_root = (self.output_dir or '').strip() or self._out_base()
        spool = run_mirror.spool_for(keep_root, self.spool_dir,
                                     self._spool_fallback())
        root = spool or self._out_base()
        free = run_guard.free_disk_gb(root)
        if free is not None and free < LIVE_RESERVE_GB:
            self._set_status(f'Live experiment NOT started: the disk of '
                             f'{root} has only {free:.1f} GB free')
            return
        mirror = None
        if spool:
            folder = acq.timestamp_dir(spool, 'live')
            mirror = run_mirror.Mirror(
                folder, os.path.join(keep_root, os.path.basename(folder)),
                status_cb=self._set_status,
                delete_after=self.buffer_delete_on)
            self._mirrors.append(mirror)
        else:
            folder = acq.timestamp_dir(self._out_base(), 'live')
        ops = _ScopeOps(self, d, folder)
        ops.mirror = mirror
        est = le.estimate(d, self._live_round_s)
        total = est['total_s']
        cancel = self.worker.cancel
        with self._live_lock:
            self._live_points = {}
        self._live_plot_dirty = True
        self.live_plot_shown = True

        def _job():
            result, failed = {}, ''
            Clock.schedule_once(lambda dt: (
                setattr(self, 'run_fraction', 0.0),
                setattr(self, 'run_line', f'Live experiment {d.name}: '
                                          f'starting'),
                setattr(self, 'run_active', True),
                setattr(self, 'live_running', True)), 0)
            run_guard.keep_awake(True)
            ops.total_s = total
            try:
                ops.start()
                if mirror is not None:
                    mirror.start()
                result = le.run(d, ops, should_stop=cancel.is_set)
            except Exception as e:
                failed = f'{type(e).__name__}: {e}'
                run_guard.log_error(f'live experiment: {failed}')
            finally:
                try:
                    ops.finish(result, failed)
                except Exception as e:
                    failed = failed or f'{type(e).__name__}: {e}'
                    run_guard.log_error(f'live experiment, finishing: {e}')
                if mirror is not None:
                    mirror.finish()
                run_guard.keep_awake(False)
                self.watchdog.rest('run')
                Clock.schedule_once(lambda dt: (
                    setattr(self, 'run_active', False),
                    setattr(self, 'live_running', False),
                    setattr(self, 'live_channel', 'OFF')), 0)
            how = result.get('how', '')
            head = ('LIVE EXPERIMENT STOPPED by an error (' + failed + ')'
                    if failed else
                    'LIVE EXPERIMENT STOPPED: no frames from the camera'
                    if how == 'no frames from the camera' else
                    'Live experiment stopped' if how == 'stopped' else
                    'Live experiment finished')
            text = (f'{head}: {result.get("repeats", 0)} repeat(s), '
                    f'{ops.frames_saved} frames, '
                    f'{result.get("elapsed_s", 0.0):.1f} s'
                    + (f'; {ops.notes[-1]}' if ops.notes else '')
                    + f' -> {folder}')
            Clock.schedule_once(lambda dt: setattr(self, 'live_info', text), 0)
            self._set_status(text)
            self._live_plot_dirty = True

        self._bg(_job, busy_job=True)


class _ScopeOps(le.Ops):
    """The microscope and the files for live_experiment.run."""

    def __init__(self, app, design: le.Design, folder: str):
        self.app = app
        self.hw = app.hw
        self.design = design
        self.folder = folder
        self.region = app.roi_region
        # The colours as set at the start: a change in the window during
        # the run is for the next one (the files say what was used).
        self.cs = copy.deepcopy(app.channel_settings)
        self.mirror = None           # the local buffer's copier, if any
        self.total_s = None
        self.frames_saved = 0
        self.notes: list[str] = []
        self._disk_t = 0.0
        self.rows0 = None            # (first line, lines): the full frame
        self.rows_now = None
        self.rows_for: dict = {}     # area key -> (first, lines)
        self.cut = {'region': None, 'rows': (0.0, 1.0)}
        self.expect_lines = None
        self.recorders: dict = {}
        self.closing: list = []
        self.masks: dict = {}
        self.t_shown = 0.0
        self.phase_note = ''
        self.cur = (0, 0)
        self._csv = None
        self._csv_w = None
        self._csv_lock = threading.Lock()

    # ------------------------------------------------------------ files

    def start(self):
        os.makedirs(self.folder, exist_ok=True)
        app = self.app
        self.x_um, self.y_um, self.z_um = (app.stage_x_um, app.stage_y_um,
                                           app.stage_z_um)
        doc = {
            'lumaviewpro_live_experiment_run': 1,
            'started': time.strftime('%Y-%m-%d %H:%M:%S'),
            'design': le.to_dict(self.design),
            'objective': app.objective_name or '',
            'um_per_px': app.effective_um_per_px(),
            'stage_x_um': self.x_um, 'stage_y_um': self.y_um,
            'stage_z_um': self.z_um,
            'region_of_interest': None if self.region is None else {
                'shape': self.region['kind'],
                'points': [list(p) for p in self.region['points']],
                'rectangle': list(roi.bounds(self.region)),
                'note': 'fractions of the full camera frame, x to the right, '
                        'y down; frames of a phase with area "region" are its '
                        'rectangle; "mean" in timeline.csv is inside the '
                        'shape (the whole frame without a region); for a '
                        'phase that reads a strip of lines, inside the shape '
                        'when the strip holds all of it, else nan'},
            'colour_settings': acq.channel_settings_to_dict(
                {c: self.cs[c] for c in CHANNELS if c in self.cs}),
            'files': 'r<repeat>_p<phase>_<name>/<colour>.ome.tiff: one OME '
                     'image with a time axis per colour; <colour>.json beside '
                     'it has every frame\'s start time (s after the start of '
                     'the experiment); timeline.csv has every frame and every '
                     'light on/off on that clock',
            'light_note': 'the Lumascope lights the whole field: a stimulus '
                          'reaches all the objective sees',
        }
        with open(os.path.join(self.folder, 'experiment.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(doc, f, indent=1)
        self._csv = open(os.path.join(self.folder, 'timeline.csv'), 'w',
                         newline='', encoding='utf-8')
        self._csv_w = csv.writer(self._csv)
        self._csv_w.writerow(['t_s', 't_since_stimulus_s', 'repeat', 'phase',
                              'phase_name', 'what', 'colour', 'frame',
                              'mean', 'file', 'note'])
        self.rows0 = self.hw.frame_rows()
        self.rows_now = self.rows0

    def _row(self, *values):
        with self._csv_lock:
            if self._csv_w is not None:
                self._csv_w.writerow(values)
                self._csv.flush()

    def finish(self, result: dict, failed: str):
        try:
            self.hw.leds_off()
        except Exception:
            pass
        if self.rows0 and self.rows_now != self.rows0:
            back = self.hw.set_frame_rows(*self.rows0)
            if back != self.rows0:
                self.notes.append('the camera did not go back to the whole '
                                  'frame: restart the application')
        self.app._cam_rows = (0.0, 1.0)
        for key in list(self.recorders):
            self._close(key)
        for t in self.closing:
            t.join()
        with self._csv_lock:
            if self._csv is not None:
                self._csv.close()
                self._csv = None
                self._csv_w = None
        path = os.path.join(self.folder, 'experiment.json')
        try:
            with open(path, encoding='utf-8') as f:
                doc = json.load(f)
            doc['ended'] = time.strftime('%Y-%m-%d %H:%M:%S')
            doc['result'] = {k: v for k, v in (result or {}).items()}
            doc['frames_saved'] = self.frames_saved
            if failed:
                doc['error'] = failed
            if self.notes:
                doc['notes'] = self.notes
            with open(path + '.tmp', 'w', encoding='utf-8') as f:
                json.dump(doc, f, indent=1, default=str)
            os.replace(path + '.tmp', path)
        except Exception as e:
            run_guard.log_error(f'live experiment: experiment.json: {e}')

    def _close(self, key):
        rec = self.recorders.pop(key, None)
        if rec is None:
            return

        def _c():
            try:
                rec.close({'frames': rec.written})
            except Exception as e:
                run_guard.log_error(f'live experiment, saving {rec.path}: {e}')
        # Closing waits for the frames still in memory: not on the
        # acquisition's time.
        t = threading.Thread(target=_c, daemon=True, name='live-close')
        t.start()
        self.closing.append(t)

    # --------------------------------------------------------- hardware

    def before_repeat(self, repeat: int):
        self.cur = (repeat, 0)
        self._wait_for_buffer(repeat)
        if not self._room(force=True):
            return                      # stopped: the run ends at once
        if not self.design.af_each_repeat:
            return
        app = self.app
        self.progress(repeat, 0, 0.0, 'autofocus')
        # Autofocus always sees the whole frame: the camera may still read
        # the strip or region of the last phase of the repeat before.
        self.camera_for(le.Phase('image', area='full'))
        try:
            cfg = acq.af_window(app.stage_z_um, app.af_config)
            best, ok = acq.autofocus_checked(
                self.hw, cfg, app._cs(AF_CHANNEL), cancel=app.worker.cancel,
                status_cb=app._set_status, template=app.af_template,
                high_stability=app.high_stability_on, method=app.af_method)
            if best is not None and ok:
                self.hw.move_z(best)
                self.z_um = best
                self.notes.append(f'repeat {repeat + 1}: autofocus at '
                                  f'{best:.1f} um')
            else:
                self.notes.append(f'repeat {repeat + 1}: autofocus found no '
                                  f'focus; imaged where it was')
                if self.z_um is not None:
                    self.hw.move_z(self.z_um)
        except Exception as e:
            run_guard.log_error(f'live experiment: autofocus: {e}')
            self.notes.append(f'repeat {repeat + 1}: autofocus failed '
                              f'({type(e).__name__}: {e}); imaged where it '
                              f'was')
            # Not left part way up a sweep.
            if self.z_um is not None:
                try:
                    self.hw.move_z(self.z_um)
                except Exception as e2:
                    run_guard.log_error(f'live experiment: back to the '
                                        f'focus before the autofocus: {e2}')
        self._row('', '', repeat + 1, '', '', 'autofocus', '', '', '', '',
                  self.notes[-1] if self.notes else '')

    # ------------------------------------------------- disk and buffer

    def _room(self, force: bool = False) -> bool:
        """False, with the run stopped (files closed, a note), when the disk
        written to is nearly full. Looked at every 2 s at most."""
        now = time.monotonic()
        if not force and now - self._disk_t < 2.0:
            return True
        self._disk_t = now
        free = run_guard.free_disk_gb(self.folder)
        if free is None or free >= LIVE_RESERVE_GB:
            return True
        cancel = self.app.worker.cancel
        if not cancel.is_set():
            note = (f'stopped: the disk is nearly full ({free:.1f} GB free); '
                    f'everything taken so far is saved')
            self.notes.append(note)
            run_guard.log_error(f'live experiment {self.folder}: {note}')
            self._row('', '', self.cur[0] + 1, '', '', 'disk full', '', '',
                      '', '', note)
            cancel.set()
        return False

    def _wait_for_buffer(self, repeat: int):
        """The local buffer holds more than its size waiting to be copied
        (the drive has not taken the images for a while): the repeat waits
        until it has room (Stop answers)."""
        app = self.app
        if self.mirror is None or not app.buffer_delete_on:
            return
        cancel = app.worker.cancel
        t0 = None
        while not cancel.is_set():
            waiting = run_mirror.waiting_gb(app._mirrors)
            if waiting < app.buffer_gb:
                break
            if t0 is None:
                t0 = time.monotonic()
                note = (f'repeat {repeat + 1} waits: {waiting:.0f} GB in the '
                        f'local buffer to be copied (size {app.buffer_gb:g} '
                        f'GB); {self.mirror.progress()}')
                self.notes.append(note)
                self._row('', '', repeat + 1, '', '', 'buffer full', '', '',
                          '', '', note)
            app.watchdog.beat('run', 600.0, 'live experiment, waiting for '
                                            'the local buffer')
            line = (f'Live experiment: repeat {repeat + 1} WAITS for the drive '
                    f'to take the images ({waiting:.0f} GB waiting in the '
                    f'local buffer)')
            Clock.schedule_once(
                lambda dt, s=line: setattr(app, 'run_line', s), 0)
            cancel.wait(5.0)
        if t0 is not None:
            note = (f'repeat {repeat + 1} started {time.monotonic() - t0:.0f} '
                    f's late: the local buffer was full')
            self.notes.append(note)
            self._row('', '', repeat + 1, '', '', 'buffer full', '', '', '',
                      '', note)

    def _area_rows(self, p):
        """(camera rows wanted or None, region to cut to or None)."""
        if p.area == 'region' and self.region is not None:
            return 'region', self.region
        if p.area == 'lines' and p.lines > 0:
            full = self.rows0[1] if self.rows0 else 2160
            half = min(p.lines / full, 1.0) / 2.0
            return f'lines{p.lines}', roi.make(
                'rectangle', [(0.0, 0.5 - half), (1.0, 0.5 + half)])
        return 'full', None

    def camera_for(self, p):
        key, region = self._area_rows(p)
        if not self.rows0:
            # This camera reads whole frames: they are cut here.
            self.cut = {'region': region, 'rows': (0.0, 1.0)}
            self.expect_lines = None
            return
        top0, full = self.rows0
        if key == 'full':
            want = self.rows0
        elif key in self.rows_for:
            want = self.rows_for[key]
        else:
            y0, n = roi.camera_rows(region, full)
            got = self.hw.set_frame_rows_fastest(top0 + y0, n, self.rows0)
            want = got[:2] if got else self.rows0
            self.rows_for[key] = want
            if not got:
                # It may have changed the camera before it failed: what the
                # camera reads is not known, so the whole frame is set below.
                self.rows_now = None
                self.notes.append(f'the camera could not read only the lines '
                                  f'of "{key}": whole frames were cut')
            else:
                self.rows_now = want
        if want != self.rows_now:
            got = self.hw.set_frame_rows(*want)
            # When that failed too: what the camera says it reads.
            self.rows_now = got or self.hw.frame_rows()
        rows = self.rows_now or self.rows0
        self.cut = {'region': region,
                    'rows': ((rows[0] - top0) / full,
                             (rows[0] - top0 + rows[1]) / full)}
        self.app._cam_rows = self.cut['rows']
        self.expect_lines = rows[1]

    def _fix(self, frame):
        """None for a frame of the camera's height before the change;
        else the frame cut to the phase's area."""
        if frame is None:
            return None
        if self.expect_lines and frame.shape[0] > self.expect_lines:
            return None
        if self.cut['region'] is not None:
            frame = np.ascontiguousarray(
                roi.crop(frame, self.cut['region'], self.cut['rows']))
        return frame

    def _grab(self, fn):
        for _ in range(10):
            f = self._fix(fn())
            if f is not None:
                return f
        return None

    def light_for(self, ch):
        Clock.schedule_once(lambda dt: setattr(self.app, 'live_channel', ch),
                            0)
        self.hw.set_channel(ch, self.cs[ch])
        # Frames started before the light was on are not used: the one
        # being taken now and, the lines being read one after another, the
        # one after it may hold lines exposed before.
        time.sleep(light_settle_s(self.cs[ch].exposure_ms))
        self.hw.grab_fresh()

    def grab_stream(self, ch):
        return self._grab(self.hw.grab_next)

    def grab_lit(self, ch):
        self.hw.set_channel(ch, self.cs[ch])
        settle = light_settle_s(self.cs[ch].exposure_ms)
        return self._grab(lambda: self.hw.grab_settled(settle_s=settle))

    def stimulus_on(self, light, current_ma):
        self.hw.led_on(light, int(current_ma))

    def lights_off(self):
        self.hw.leds_off()

    # ------------------------------------------------------------ saving

    def _mean(self, frame) -> float:
        """Mean brightness inside the drawn shape; the whole frame without
        one. A phase that reads a strip of lines: inside the shape when the
        strip holds all of it, else nan (not the same measure)."""
        cut = self.cut['region']
        if self.region is None:
            return float(frame.mean())
        if cut is self.region:
            crop = frame
        elif cut is None:
            crop = roi.crop(frame, self.region)
        else:
            # The frame is the strip: its rows are those of the strip.
            _, s0, _, s1 = roi.bounds(cut)
            _, y0, _, y1 = roi.bounds(self.region)
            if y0 < s0 - 1e-9 or y1 > s1 + 1e-9:
                return float('nan')
            crop = roi.crop(frame, self.region, (s0, s1))
        m = self.masks.get(crop.shape[:2])
        if m is None:
            m = self.masks[crop.shape[:2]] = roi.mask(self.region,
                                                      *crop.shape[:2])
        return float(crop[m].mean())

    def save(self, repeat, phase_index, channel, number, t_s, since_stim_s,
             frame):
        p = self.design.phases[phase_index]
        key = (repeat, phase_index, channel)
        rec = self.recorders.get(key)
        if rec is None:
            sub = f'r{repeat + 1:03d}_p{phase_index + 1:02d}_{_slug(p.title())}'
            path = os.path.join(self.folder, sub, f'{channel}.ome.tiff')
            cs = self.cs[channel]
            rec = fast_timelapse.Recorder(
                path, channel, um_per_px=self.app.effective_um_per_px(),
                x_um=self.x_um, y_um=self.y_um, z_um=self.z_um,
                exposure_ms=cs.exposure_ms,
                info={'objective': self.app.objective_name or ''},
                should_stop=self.app.worker.cancel.is_set,
                json_name=f'{channel}.json',
                describe={'phase': asdict(p),
                          'repeat': repeat + 1, 'phase_number': phase_index + 1,
                          'colour_settings': acq.channel_settings_to_dict(
                              {channel: cs})[channel],
                          'area': self.cut['region'] and roi.bounds(
                              self.cut['region']),
                          'time_note': 'frame_start_s: seconds after the '
                                       'start of the experiment'})
            rec.rel = os.path.relpath(path, self.folder)
            self.recorders[key] = rec
        rec.put(frame, number, t_s)
        self.frames_saved += 1
        try:
            mean = self._mean(frame)
        except Exception:
            mean = float('nan')
        self._row(f'{t_s:.4f}', '' if since_stim_s is None
                  else f'{since_stim_s:.4f}', repeat + 1, phase_index + 1,
                  p.title(), 'frame', channel, number, f'{mean:.3f}',
                  rec.rel, '')
        app = self.app
        with app._live_lock:
            app._live_points.setdefault((repeat, channel), []).append(
                (t_s, since_stim_s, mean))
        app._live_plot_dirty = True

    def phase_done(self, repeat, phase_index, result):
        for key in [k for k in self.recorders
                    if k[0] == repeat and k[1] == phase_index]:
            self._close(key)
        p = self.design.phases[phase_index]
        self._row(f'{result.get("ended_s", 0.0):.4f}', '', repeat + 1,
                  phase_index + 1, p.title(), 'phase end', '',
                  result.get('frames', ''), '', '',
                  json.dumps({k: v for k, v in result.items()
                              if isinstance(v, (int, float, str))}))

    def event(self, what, **info):
        if what in ('light on', 'light off', 'late', 'phase', 'repeat'):
            note = {k: v for k, v in info.items()
                    if k not in ('t_s', 'repeat', 'phase')}
            self._row(f'{info.get("t_s", 0.0):.4f}', '',
                      info.get('repeat', 0) + 1,
                      '' if info.get('phase') is None else info['phase'] + 1,
                      info.get('name', ''),
                      'phase start' if what == 'phase' else
                      'repeat start' if what == 'repeat' else what,
                      info.get('light', ''), '', '', '',
                      json.dumps(note) if note else '')

    def progress(self, repeat, phase_index, t_s, note):
        app = self.app
        ph = self.design.phases
        p = ph[phase_index] if 0 <= phase_index < len(ph) else None
        # The longest the phase may go on without telling (the wait for its
        # next frame, its stimulus, the wait itself) is not a stall.
        quiet = 0.0
        if p is not None:
            quiet = (p.interval_s if p.kind == 'image' else
                     p.duration_s if p.kind == 'wait' else
                     p.pulses * (p.on_s + p.off_s))
        app.watchdog.beat('run', 600.0 + max(quiet, 0.0),
                          f'live experiment, phase {phase_index + 1}')
        self._room()
        now = time.time()
        if now - self.t_shown < 0.25 and (repeat, phase_index) == self.cur:
            return
        self.t_shown = now
        if (repeat, phase_index) != self.cur:
            self.cur = (repeat, phase_index)
        reps = self.design.repeats
        line = (f'Live experiment: repeat {repeat + 1}'
                + (f' of {reps}' if reps else ' (until Stop)')
                + (f'   |   phase {phase_index + 1} of '
                   f'{len(self.design.phases)}: {p.title()}' if p else '')
                + f'   |   {note}   |   {t_s:.1f} s')
        frac = (min(t_s / self.total_s, 1.0) if self.total_s else 0.0)
        Clock.schedule_once(lambda dt: (
            setattr(app, 'run_fraction', frac),
            setattr(app, 'run_line', line)), 0)

    def waiting(self, repeat, wait_s):
        app = self.app
        app.watchdog.beat('run', 600.0 + max(wait_s, 0.0),
                          f'live experiment, waiting for repeat {repeat + 1}')
        at = time.strftime('%H:%M:%S', time.localtime(time.time() + wait_s))
        reps = self.design.repeats
        line = (f'Live experiment: repeat {repeat + 1}'
                + (f' of {reps}' if reps else ' (until Stop)')
                + f' starts at {at}')
        Clock.schedule_once(lambda dt: setattr(app, 'run_line', line), 0)
