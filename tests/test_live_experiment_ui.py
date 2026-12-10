"""The live experiment designer and its run on the microscope
(live_experiment_ui): the boxes filled from a design, the camera's lines,
autofocus before a repeat, the mean of a strip, the plot's lines, the
estimate that never waits for the hardware. Fake hardware, no window."""

import math
import os
import sys
import threading
import time
from types import SimpleNamespace

os.environ.setdefault('KIVY_NO_ARGS', '1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from kivy.clock import Clock  # noqa: E402
from kivy.event import EventDispatcher  # noqa: E402
from kivy.factory import Factory  # noqa: E402

import live_experiment as le  # noqa: E402
import live_experiment_ui as leu  # noqa: E402
import roi  # noqa: E402
from live_plot import MAX_LINE_POINTS, thin  # noqa: E402

for _name in ('LivePhaseImage', 'LivePhaseStim', 'LivePhaseWait'):
    if _name not in Factory.classes:
        Factory.register(_name, cls=leu.LivePhaseCard)


class Ids(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None


class Box:
    def __init__(self):
        self.children = []

    def clear_widgets(self):
        self.children = []

    def add_widget(self, w):
        self.children.insert(0, w)


class SequenceBox:
    """A text box whose on_text writes the three sequence boxes into the
    design, as the kv's do."""

    def __init__(self, app, ids, text):
        self.app, self.ids, self._text = app, ids, text

    @property
    def text(self):
        return self._text

    @text.setter
    def text(self, value):
        changed = value != self._text
        self._text = value
        if changed:
            self.app.live_set_sequence(self.ids['live_repeats_input'].text,
                                       self.ids['live_every_input'].text,
                                       self.ids['live_name_input'].text)


class FakeApp(leu.LiveExperimentMixin, EventDispatcher):
    def __init__(self, tmp=''):
        super().__init__()
        self.roi_region = None
        self.channel_settings = {}
        self.hw = None
        self.worker_busy = False
        self.selected_channel = 'GREEN'
        self.protocol_dir = tmp
        self.status = ''
        self.changed = 0
        ids = Ids(live_phases_box=Box())
        for key, text in (('live_repeats_input', '1'), ('live_every_input', ''),
                          ('live_name_input', 'FRAP')):
            ids[key] = SequenceBox(self, ids, text)
        self.root = SimpleNamespace(ids=ids)

    def _persist(self):
        pass

    def _set_status(self, text):
        self.status = text

    def _live_changed(self, rebuild=False):
        self.changed += 1
        super()._live_changed(rebuild)


def _boxes(app):
    ids = app.root.ids
    return (ids.live_repeats_input.text, ids.live_every_input.text,
            ids.live_name_input.text)


def test_a_design_shown_keeps_its_repeat_time_and_name_and_is_not_saved():
    app = FakeApp()
    d = le.Design(name='My opto', repeats=12, repeat_every_s=300.0,
                  phases=[le.Phase('image', channels=['GREEN'], frames=5)])
    app.live_design = d
    app.live_rebuild()
    assert (d.repeats, d.repeat_every_s, d.name) == (12, 300.0, 'My opto')
    assert _boxes(app) == ('12', '300', 'My opto')
    assert app.changed == 0, 'showing a design is not a change to save'
    # Typing in a box is.
    app.root.ids.live_every_input.text = '600'
    assert d.repeat_every_s == 600.0 and app.changed == 1
    Clock.unschedule(app._live_persist)


def test_the_same_saved_design_can_be_loaded_again(tmp_path):
    app = FakeApp(str(tmp_path))
    os.makedirs(app._live_dir())
    le.save(le.Design(name='GFP', repeats=3,
                      phases=[le.Phase('image', frames=2)]),
            os.path.join(app._live_dir(), 'GFP.json'))
    app.live_refresh_files()
    spinner = SimpleNamespace(text='GFP')
    app.live_load('GFP', spinner)
    assert app.live_design.name == 'GFP' and app.live_design.repeats == 3
    Clock.tick()
    assert spinner.text == leu.PLACEHOLDER_LOAD
    Clock.unschedule(app._live_persist)


class FakeHW:
    def __init__(self, fastest_ok=True):
        self.rows = (0, 2160)
        self.calls = []
        self.lock = threading.RLock()
        self.fastest_ok = fastest_ok
        self.camera = None

    def frame_rows(self):
        return self.rows

    def set_frame_rows(self, top, lines):
        self.rows = (int(top), int(lines))
        self.calls.append(('rows',) + self.rows)
        return self.rows

    def set_frame_rows_fastest(self, top, lines, within):
        self.set_frame_rows(top, lines)        # the camera is changed ...
        return self.rows + (180.0,) if self.fastest_ok else None  # ... or not

    def leds_off(self):
        pass

    def move_z(self, z):
        self.calls.append(('z', z))


REGION = roi.make('rectangle', [(0.2, 0.4), (0.4, 0.5)])


def _app(hw, region=REGION):
    return SimpleNamespace(
        hw=hw, roi_region=region, channel_settings={}, stage_z_um=100.0,
        af_config=None, _cs=lambda ch: None, af_template=None,
        high_stability_on=False, af_method='x', _set_status=lambda s: None,
        worker=SimpleNamespace(cancel=threading.Event()),
        watchdog=SimpleNamespace(beat=lambda *a: None), buffer_delete_on=True,
        _mirrors=[], buffer_gb=300.0)


def test_the_whole_frame_is_set_again_when_the_fastest_lines_fail(tmp_path):
    hw = FakeHW(fastest_ok=False)
    ops = leu._ScopeOps(_app(hw), le.Design(), str(tmp_path))
    ops.rows0 = ops.rows_now = hw.frame_rows()
    ops.camera_for(le.Phase('image', area='region'))
    assert hw.rows == (0, 2160), 'not left on the lines it tried'
    assert ops.cut['rows'] == (0.0, 1.0) and ops.cut['region'] is REGION
    assert any('could not read only' in n for n in ops.notes)


def test_autofocus_before_a_repeat_sees_the_whole_frame(tmp_path, monkeypatch):
    hw = FakeHW()
    seen = []

    def fake_af(hw_, cfg, cs, **kw):
        seen.append(hw_.rows)
        return 123.0, True
    monkeypatch.setattr(leu.acq, 'autofocus_checked', fake_af)
    monkeypatch.setattr(leu.acq, 'af_window', lambda z, cfg: None)
    d = le.Design(phases=[le.Phase('image', area='region', frames=1)],
                  af_each_repeat=True)
    ops = leu._ScopeOps(_app(hw), d, str(tmp_path))
    ops.rows0 = ops.rows_now = hw.frame_rows()
    ops.z_um = 100.0
    ops.camera_for(d.phases[0])     # the repeat before ended on the region
    assert hw.rows != (0, 2160)
    ops.before_repeat(1)
    assert seen == [(0, 2160)]
    assert ('z', 123.0) in hw.calls and ops.z_um == 123.0


def test_a_failed_autofocus_goes_back_to_the_focus_before(tmp_path, monkeypatch):
    hw = FakeHW()

    def broken_af(hw_, cfg, cs, **kw):
        hw_.move_z(80.0)                # part way up a sweep
        raise RuntimeError('camera gone')
    monkeypatch.setattr(leu.acq, 'autofocus_checked', broken_af)
    monkeypatch.setattr(leu.acq, 'af_window', lambda z, cfg: None)
    monkeypatch.setattr(leu.run_guard, 'log_error', lambda *a, **k: None)
    d = le.Design(phases=[le.Phase('image', frames=1)], af_each_repeat=True)
    ops = leu._ScopeOps(_app(hw), d, str(tmp_path))
    ops.z_um = 100.0
    ops.before_repeat(0)
    assert hw.calls[-1] == ('z', 100.0)
    assert 'autofocus failed' in ops.notes[-1]


def test_a_nearly_full_disk_stops_the_run(tmp_path, monkeypatch):
    app = _app(FakeHW())
    ops = leu._ScopeOps(app, le.Design(phases=[le.Phase('image', frames=1)]),
                        str(tmp_path))
    monkeypatch.setattr(leu.run_guard, 'free_disk_gb', lambda p: 1.0)
    monkeypatch.setattr(leu.run_guard, 'log_error', lambda *a, **k: None)
    ops.before_repeat(0)
    assert app.worker.cancel.is_set()
    assert 'disk is nearly full' in ops.notes[-1]


def test_the_mean_of_a_strip_is_inside_the_shape_or_nan(tmp_path):
    region = roi.make('rectangle', [(0.4, 0.45), (0.6, 0.55)])
    ops = leu._ScopeOps(_app(None, region), le.Design(), str(tmp_path))
    full = np.full((216, 384), 10, np.uint16)
    x0, y0, x1, y1 = roi.pixels(region, 384, 216)
    full[y0:y1, x0:x1] = 1000
    holds = roi.make('rectangle', [(0.0, 0.5 - 20 / 216), (1.0, 0.5 + 20 / 216)])
    ops.cut = {'region': holds, 'rows': (0.0, 1.0)}
    assert ops._mean(roi.crop(full, holds)) > 990
    cuts = roi.make('rectangle', [(0.0, 0.5 - 5 / 216), (1.0, 0.5 + 5 / 216)])
    ops.cut = {'region': cuts, 'rows': (0.0, 1.0)}
    assert math.isnan(ops._mean(roi.crop(full, cuts)))
    # the whole frame and the region itself
    ops.cut = {'region': None, 'rows': (0.0, 1.0)}
    assert ops._mean(full) > 990
    ops.cut = {'region': region, 'rows': (0.0, 1.0)}
    assert ops._mean(roi.crop(full, region)) > 990


def test_a_long_line_is_thinned_keeping_its_spread():
    pts = [(i, (i % 7) - 3) for i in range(20000)]
    t = thin(pts)
    assert len(t) <= MAX_LINE_POINTS
    assert t[0] == pts[0]
    assert min(y for _, y in t) == -3 and max(y for _, y in t) == 3
    assert [x for x, _ in t] == sorted(x for x, _ in t)
    assert thin(pts[:100]) == pts[:100]


def test_the_estimate_never_waits_for_the_hardware():
    hw = FakeHW()
    hw.camera = object()
    hw.camera_frame_rate = lambda: 50.0
    app = FakeApp()
    app.hw = hw
    assert app._live_fps_full() == 50.0
    held, release = threading.Event(), threading.Event()

    def hold():
        with hw.lock:
            held.set()
            release.wait(5)
    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    t0 = time.monotonic()
    try:
        assert app._live_fps_full() == 50.0      # the last answer, at once
        assert time.monotonic() - t0 < 0.5
    finally:
        release.set()
        t.join()


def test_frames_after_a_light_change_wait_an_exposure_and_a_read_out():
    assert leu.light_settle_s(0) > 1.0 / leu.FULL_FRAME_FPS
    assert abs(leu.light_settle_s(500) - leu.light_settle_s(0) - 0.5) < 1e-9
