"""The check of the settings before a run, and the lock on the camera's
automatic gain / exposure (owner's wish, 2026-12-14): run_review.py (no
Kivy) and the flow of run_review_ui.RunReviewMixin on a stand-in app."""

from __future__ import annotations

import os

os.environ.setdefault('KIVY_NO_ARGS', '1')

import numpy as np
import pytest

import acquisition as acq
import run_review as rr
from run_review_ui import RunReviewMixin as M


# ------------------------------------------------------------- pure logic

def test_colours_of_a_protocol_with_and_without_autofocus():
    assert rr.colours_for_protocol(['BF', 'GREEN'], False) == ['BF', 'GREEN']
    assert rr.colours_for_protocol(['BF', 'GREEN'], True) == \
        ['AF', 'BF', 'GREEN']
    assert rr.colours_for_protocol(['BF', 'BF'], True, 'AF') == ['AF', 'BF']


def test_colours_of_a_start():
    assert rr.colours_for_start(['RED', 'BLUE', 'RED']) == ['RED', 'BLUE']


def test_settings_of_a_colour_and_of_the_autofocus_channel():
    cs = acq.ChannelSettings(exposure_ms=12.5, gain_db=3.0, led_power=80)
    s = rr.settings_of('GREEN', cs, binning=2)
    assert s == {'light': 'GREEN', 'exposure_ms': 12.5, 'gain_db': 3.0,
                 'led_ma': 80, 'binning': 2}
    af = acq.ChannelSettings(exposure_ms=2.0, source='BF', binning=4)
    s = rr.settings_of('AF', af, light='BF')
    assert s['light'] == 'BF' and s['binning'] == 4
    line = rr.settings_line('AF', s)
    for word in ('AF', 'light BF', '2 ms', 'gain 0 dB', '50 mA', '4x4'):
        assert word in line


def test_measure_maximum_mean_and_saturated_share():
    f = np.zeros((100, 100), np.uint16)
    f[:, :] = 1000
    f[0, :5] = 4095
    m = rr.measure(f, 4095)
    assert m['max'] == 4095 and m['top'] == 4095
    assert m['saturated_pct'] == pytest.approx(0.05)
    assert m['mean'] == pytest.approx(f.mean())
    assert rr.measure(None, 4095) is None
    assert rr.measure(np.zeros((0, 0)), 4095) is None
    assert 'No image' in rr.measure_line(None)
    assert '4095 of 4095' in rr.measure_line(m)


def test_warnings_saturated_and_dark():
    top = 4095
    fine = {'max': 3000.0, 'mean': 500.0, 'saturated_pct': 0.0, 'top': top}
    assert rr.warnings(fine) == []
    at_limit = dict(fine, saturated_pct=0.1)
    assert rr.warnings(at_limit) == []          # more than 0.1 % warns
    sat = dict(fine, max=4095.0, saturated_pct=0.11)
    w = rr.warnings(sat)
    assert len(w) == 1 and w[0].startswith('SATURATED')
    dark = dict(fine, max=0.05 * top - 1)
    w = rr.warnings(dark)
    assert len(w) == 1 and w[0].startswith('VERY DARK')
    assert rr.warnings(dict(fine, max=0.05 * top)) == []
    assert rr.warnings(None) == []


def test_auto_state_in_words():
    t = rr.auto_state_text({'GainAuto': 'Off', 'ExposureAuto': 'Off'}, True)
    assert 'OFF' in t and 'ExposureAuto Off, GainAuto Off' in t
    t = rr.auto_state_text({'GainAuto': 'Continuous'}, False)
    assert 'COULD NOT' in t and 'GainAuto Continuous' in t
    assert 'OFF' in rr.auto_state_text({}, True)


def _s(exp=10.0, led=50, light='X'):
    return {'light': light, 'exposure_ms': exp, 'gain_db': 0.0,
            'led_ma': led, 'binning': 1}


def test_review_goes_through_every_colour_then_done():
    r = rr.Review('protocol', ['AF', 'BF', 'GREEN'], now=lambda: 0.0)
    assert r.current == 'AF' and not r.last and not r.can_back
    assert r.ok_label == 'OK, next colour'
    assert r.record() == rr.not_reviewed('the review was not completed')
    assert r.confirm(_s()) == 'next' and r.current == 'BF' and r.can_back
    assert r.confirm(_s()) == 'next' and r.current == 'GREEN'
    assert r.last and r.ok_label == 'OK, start the run'
    assert r.state == 'reviewing'
    m = {'max': 4095.0, 'mean': 100.0, 'saturated_pct': 1.0, 'top': 4095}
    assert r.confirm(_s(), m) == 'done' and r.state == 'confirmed'
    rec = r.record()
    assert rec['reviewed'] and rec['order'] == ['AF', 'BF', 'GREEN']
    assert rec['confirmed_at'] and rec['kind'] == 'protocol'
    g = rec['colours']['GREEN']
    assert g['exposure_ms'] == 10.0 and g['saturated_pct'] == 1.0
    assert g['warnings'] and g['confirmed_at']
    lines = rr.log_lines(rec)
    assert 'reviewed and confirmed' in lines[0]
    assert any('GREEN' in ln and 'saturated 1.00 %' in ln for ln in lines)
    assert any('confirmed with the warning' in ln for ln in lines)


def test_back_needs_the_colour_confirmed_again():
    r = rr.Review('start', ['BF', 'GREEN'])
    assert not r.back()
    r.confirm(_s())
    assert r.back() and r.current == 'BF' and 'BF' not in r.confirmed
    assert r.confirm(_s()) == 'next'
    assert r.confirm(_s()) == 'done'


def test_cancel_confirms_nothing():
    r = rr.Review('start', ['BF', 'GREEN'])
    r.confirm(_s())
    r.cancel()
    assert r.state == 'cancelled' and not r.confirmed
    assert r.confirm(_s()) == 'cancelled'
    assert not r.back()
    assert r.record()['reviewed'] is False


def test_a_colour_changed_after_it_was_confirmed_is_looked_at_again():
    r = rr.Review('start', ['BF', 'GREEN', 'RED'])
    r.confirm(_s(exp=10))
    r.confirm(_s(exp=20))
    assert r.confirm(_s(exp=30)) == 'done'
    now = {'BF': _s(exp=11), 'GREEN': _s(exp=20), 'RED': _s(exp=30)}
    assert r.changed(now) == ['BF']
    r.revisit('BF')
    assert r.state == 'reviewing' and r.current == 'BF' and r.last
    assert r.record()['reviewed'] is False
    assert r.confirm(now['BF']) == 'done'        # the others still stand
    assert r.changed(now) == []
    assert r.record()['colours']['BF']['exposure_ms'] == 11


def test_a_review_needs_something_to_review():
    with pytest.raises(ValueError):
        rr.Review('start', [])


def test_not_reviewed_is_said_in_the_log():
    assert 'NOT reviewed' in rr.log_lines(rr.not_reviewed())[0]
    assert 'NOT reviewed' in rr.log_lines(None)[0]


# ------------------------------------------------- the flow in the window

class Hw:
    def __init__(self, auto_ok=True):
        self.auto_ok = auto_ok
        self.asked = 0
        self.lit = []

    def ensure_manual_exposure(self):
        self.asked += 1
        return self.auto_ok

    def camera_auto_state(self):
        return {'GainAuto': 'Off' if self.auto_ok else 'Continuous',
                'ExposureAuto': 'Off'}

    def set_channel(self, ch, cs=None):
        self.lit.append(ch)


class Fake:
    """Just enough of the app for the lock and the review."""
    for _n in ('_lock_exposure_for_run', 'settings_locked', '_rr_settings',
               'run_review_begin', '_rr_return_stage', '_rr_show', '_rr_tick',
               'run_review_ok', 'run_review_back', 'run_review_cancel',
               '_rr_close'):
        locals()[_n] = getattr(M, _n)
    del _n
    _rr = _rr_start = _rr_before = _rr_event = _rr_seen = _rr_measured = None
    _rr_since = 0.0
    _rr_moving = False
    exposure_lock_text = ''
    review_live_before = 'OFF'
    run_review_on = run_review_ready = run_review_can_back = False
    run_review_title = run_review_settings = run_review_measured = ''
    run_review_warning = run_review_ok_text = ''

    def __init__(self, auto_ok=True):
        self.hw = Hw(auto_ok)
        self.autoscale_on = True
        self.worker_busy = False
        self.camera_auto_warning = ''
        self.status = []
        self.persisted = 0
        self.live_channel = 'OFF'
        self.selected_channel = 'RED'
        self.channel_settings = acq.default_channel_settings()
        self.latest_raw = np.full((10, 10), 2000, np.uint16)
        self.significant_bits = 12
        self.moves = []
        self.started = []
        self.typed = None      # an exposure typed but not yet applied

    def _set_status(self, msg):
        self.status.append(msg)

    def _persist(self):
        self.persisted += 1

    def _bg(self, fn, *a, **k):
        fn(*a, **k)

    def _rr_later(self, fn, delay=0.0):
        fn()

    def set_live(self, ch):
        self.live_channel = ch
        if ch != 'OFF':
            self.selected_channel = ch

    def select_channel(self, ch):
        self.selected_channel = ch

    def _stage_here(self):
        return (1.0, 2.0, 3.0)

    def _safe_goto(self, x, y, z):
        self.moves.append((x, y, z))

    def apply_channel_fields_quiet(self):
        if self.typed is not None:
            self.channel_settings[self.selected_channel].exposure_ms = \
                self.typed
            self.typed = None

    def measured(self):
        """As if the live frame had been looked at after settling."""
        self._rr_since = 0.0
        self._rr_tick()


def test_lock_switches_autoscale_off_and_says_so_once():
    a = Fake()
    assert a._lock_exposure_for_run('Tile scan')
    assert a.hw.asked == 1 and a.autoscale_on is False and a.persisted == 1
    assert 'autoscale switched OFF' in a.status[-1]
    assert 'OFF' in a.exposure_lock_text
    n = len(a.status)
    assert a._lock_exposure_for_run('Tile scan')
    assert len(a.status) == n and a.persisted == 1


def test_lock_refuses_when_the_camera_keeps_its_automatic_gain():
    a = Fake(auto_ok=False)
    assert not a._lock_exposure_for_run('Protocol run')
    assert 'NOT STARTED' in a.status[-1] and 'GainAuto Continuous' in \
        a.status[-1]
    assert a.camera_auto_warning
    assert not a.run_review_begin('protocol', ['BF'], a.started.append)
    assert not a.run_review_on and a.started == []


def test_lock_leaves_the_camera_to_a_running_job():
    a = Fake()
    a.worker_busy = True
    assert a._lock_exposure_for_run('Tile scan') and a.hw.asked == 0


def test_settings_locked_only_while_a_job_runs():
    a = Fake()
    assert not a.settings_locked() and a.status == []
    a.worker_busy = True
    assert a.settings_locked() and 'cannot be changed' in a.status[-1]


def test_review_of_a_protocol_start_to_finish():
    a = Fake()
    a.channel_settings['AF'].source = 'BF'
    assert a.run_review_begin('protocol', ['AF', 'BF', 'GREEN'],
                              a.started.append, goto=(10.0, 20.0, 30.0))
    assert a.moves == [(10.0, 20.0, 30.0)]
    assert a.run_review_on and a.run_review_ready
    assert a.live_channel == 'AF' and 'light BF' in a.run_review_settings
    assert a.autoscale_on is False
    # Not before the live image was measured.
    a.run_review_ok()
    assert a.live_channel == 'AF' and 'wait' in a.status[-1]
    a.measured()
    assert 'maximum 2000 of 4095' in a.run_review_measured
    assert a.run_review_warning == ''
    a.run_review_ok()
    assert a.live_channel == 'BF' and a.run_review_can_back
    a.run_review_back()
    assert a.live_channel == 'AF'
    a.measured()
    a.run_review_ok()
    a.measured()
    a.run_review_ok()
    assert a.live_channel == 'GREEN'
    assert a.run_review_ok_text == 'OK, start the run' and a.started == []
    a.latest_raw = np.full((10, 10), 4095, np.uint16)
    a.measured()
    assert a.run_review_warning.startswith('SATURATED')
    a.run_review_ok()
    # Light off, then the run, with the record.
    assert a.live_channel == 'OFF' and a.hw.lit[-1] is None
    assert not a.run_review_on and len(a.started) == 1
    rec = a.started[0]
    assert rec['reviewed'] and rec['order'] == ['AF', 'BF', 'GREEN']
    assert rec['colours']['GREEN']['warnings']
    assert a.moves == [(10.0, 20.0, 30.0)]      # the stage stays there


def test_values_typed_and_not_applied_are_looked_at_first():
    a = Fake()
    a.run_review_begin('start', ['BF'], a.started.append)
    assert a.moves == []                         # a Start stays where it is
    a.measured()
    a.typed = 77.0
    a.run_review_ok()
    assert a.started == [] and a.channel_settings['BF'].exposure_ms == 77.0
    assert 'just changed' in a.status[-1]
    a.run_review_ok()                            # not yet measured with them
    assert a.started == []
    a.measured()
    a.run_review_ok()
    assert a.started[0]['colours']['BF']['exposure_ms'] == 77.0


def test_a_change_in_the_panel_is_measured_afresh():
    a = Fake()
    a.run_review_begin('start', ['BF'], a.started.append)
    a.measured()
    a.channel_settings['BF'].led_power = 123     # a slider was moved
    a._rr_tick()
    assert a._rr_measured is None and 'LED 123 mA' in a.run_review_settings
    a.run_review_ok()
    assert a.started == []
    a.measured()
    a.run_review_ok()
    assert a.started[0]['colours']['BF']['led_ma'] == 123


def test_a_colour_changed_after_its_ok_comes_back():
    a = Fake()
    a.run_review_begin('start', ['BF', 'GREEN'], a.started.append)
    a.measured()
    a.run_review_ok()
    a.channel_settings['BF'].gain_db = 6.0       # BF, behind the review
    a.measured()
    a.run_review_ok()
    assert a.started == [] and a.live_channel == 'BF'
    assert 'check it again' in a.status[-1]
    a.measured()
    a.run_review_ok()
    assert a.started[0]['colours']['BF']['gain_db'] == 6.0


def test_another_colour_shown_live_is_not_confirmed():
    a = Fake()
    a.run_review_begin('start', ['BF', 'GREEN'], a.started.append)
    a.measured()
    a.set_live('RED')                            # the user pressed RED
    a._rr_tick()
    assert a.run_review_ok_text == 'Show BF again'
    a.run_review_ok()
    assert a.live_channel == 'BF' and a._rr.current == 'BF'
    assert a._rr.confirmed == {}


def test_cancel_puts_things_back_and_starts_nothing():
    a = Fake()
    a.selected_channel = 'RED'
    a.run_review_begin('protocol', ['BF', 'GREEN'], a.started.append,
                       goto=(10.0, 20.0, 30.0))
    a.measured()
    a.run_review_ok()
    a.run_review_cancel()
    assert a.started == [] and not a.run_review_on and a._rr is None
    assert a.live_channel == 'OFF' and a.hw.lit[-1] is None
    assert a.moves[-1] == (1.0, 2.0, 3.0)        # back where the stage was
    assert a.selected_channel == 'RED'
    assert 'NOT STARTED' in a.status[-1]
    a.run_review_ok()                            # the buttons do nothing now
    assert a.started == []


def test_a_job_started_meanwhile_ends_the_review_hands_off():
    a = Fake()
    a.run_review_begin('start', ['BF'], a.started.append)
    lit = list(a.hw.lit)
    a.worker_busy = True
    a._rr_tick()
    assert not a.run_review_on and a.hw.lit == lit and a.started == []


def test_a_second_review_is_not_opened_over_the_first():
    a = Fake()
    assert a.run_review_begin('start', ['BF'], a.started.append)
    assert not a.run_review_begin('start', ['GREEN'], a.started.append)
    assert a._rr.current == 'BF'


# ------------------------------- the Channel settings panel during a job

def _panel(busy):
    import types
    import lumaviewpro as lvp
    App = lvp.LumaViewProApp

    class W:
        def __init__(self, text='', active=False):
            self.text, self.active = text, active

    class Panel:
        apply_channel_fields = App.apply_channel_fields
        slider_changed = App.slider_changed
        nudge = App.nudge
        toggle_autoscale = App.toggle_autoscale
        settings_locked = M.settings_locked
        _f = staticmethod(App._f)
        _round_sig = staticmethod(App._round_sig)
        exp_min_ms, exp_max_ms = 0.02, 1000.0
        gain_min_db, gain_max_db = 0.0, 24.0
        run_review_on = False
        autoscale_on = False
        af_rev = 0          # (what autofocus uses, refreshed)

        def __init__(self):
            self.worker_busy = busy
            self.selected_channel = 'BF'
            self.live_channel = 'OFF'
            self.channel_settings = acq.default_channel_settings()
            self.status = []
            self.synced = 0
            self.root = types.SimpleNamespace(ids=types.SimpleNamespace(
                exposure_input=W('99'), gain_input=W('5'), led_input=W('200'),
                zoffset_input=W('0'), zstack_range_input=W('10'),
                zstack_step_input=W('1'), channel_enabled_chk=W(active=True),
                zstack_enabled_chk=W()))

        def _cs(self, ch=None):
            return self.channel_settings[ch or self.selected_channel]

        def _set_status(self, msg):
            self.status.append(msg)

        def _sync_channel_sliders(self):
            self.synced += 1

        def _sync_channel_fields(self):
            pass

        _refresh_shading_info = _persist = _live_apply_debounced = \
            _sync_channel_fields
    return Panel()


def _three(p):
    cs = p._cs()
    return cs.exposure_ms, cs.gain_db, cs.led_power


def test_the_panel_changes_the_settings_between_jobs():
    p = _panel(busy=False)
    p.apply_channel_fields()
    assert _three(p) == (99.0, 5.0, 200)
    p.nudge('gain', 1)
    assert p._cs().gain_db == 6.0
    p.slider_changed('gain', 12.0)
    assert p._cs().gain_db == 12.0


def test_exposure_gain_and_led_are_locked_while_a_job_runs():
    p = _panel(busy=True)
    before = _three(p)
    p.apply_channel_fields()
    assert _three(p) == before and 'cannot be changed' in p.status[-1]
    assert p._cs().enabled is True               # the rest is still taken
    p.nudge('exposure', 1)
    p.nudge('led', -1)
    p.slider_changed('gain', 12.0)
    p.slider_changed('exposure', 900.0)
    assert _three(p) == before and p.synced == 2  # the sliders go back


def test_display_autoscale_stays_off_during_a_run_or_its_review():
    p = _panel(busy=True)
    p.toggle_autoscale()
    assert p.autoscale_on is False and 'stays OFF' in p.status[-1]
    p = _panel(busy=False)
    p.run_review_on = True
    p.toggle_autoscale()
    assert p.autoscale_on is False
    p.run_review_on = False
    p.toggle_autoscale()
    assert p.autoscale_on is True


def test_the_app_has_the_review_and_runs_can_skip_it():
    import inspect
    import lumaviewpro as lvp
    App = lvp.LumaViewProApp
    assert issubclass(App, M)
    for fn in (App.run_protocol, App.start_acquisition):
        sig = inspect.signature(fn)
        assert sig.parameters['review'].default is True
        assert sig.parameters['reviewed'].default is None
