"""The camera's temperature (owner's wish, 2026-12-22): a protocol timepoint
waits while the camera is too hot and carries on once it has cooled, the
camera is slowed while nothing is taken, the temperature is kept with the
run, and how the response moved with it is worked out from the run."""
from __future__ import annotations

import os
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import acquisition as acq  # noqa: E402
import camera_temp as ct  # noqa: E402
import sim_hardware as sh  # noqa: E402


def test_too_hot_waits_and_cool_enough_carries_on_with_a_gap_between():
    g = ct.Guard(70, 65)
    assert g.too_hot(69.9) == '' and 'limit 70' in g.too_hot(70.0)
    assert 'Critical' in g.too_hot(40.0, 'Critical')       # the camera's own word
    assert not g.cool_enough(67.0) and g.cool_enough(65.0)
    assert not g.cool_enough(50.0, 'Error')
    # A temperature that cannot be read never holds a run.
    assert g.too_hot(None) == '' and g.cool_enough(None)
    assert ct.Guard(70, 65, on=False).too_hot(99.0, 'Critical') == ''
    # Limits made sensible: carrying on at least 2 C under waiting.
    assert ct.limits(70, 69.5) == (70.0, 68.0)
    assert ct.limits('x', None) == (ct.PAUSE_C, ct.PAUSE_C - 5.0)
    assert ct.limits(200, 10) == (90.0, 20.0)


def test_the_wait_ends_when_cool_when_stopped_or_after_the_longest_pause():
    g = ct.Guard(70, 65)
    temps = iter([72.0, 70.5, 68.0, 66.0, 64.9, 60.0])
    now = [0.0]
    seen = []

    def read():
        return {'Sensor': next(temps), 'Coreboard': 80.0}, 'Ok'

    def sleep(s):
        now[0] += s
    got = ct.wait_until_cool(read, g, report=lambda t, s, w: seen.append((t, w)),
                             check_s=10, clock=lambda: now[0], sleep=sleep)
    assert got['how'] == 'cool' and ct.main_temp(got['temps']) == 64.9
    assert [t for t, _ in seen] == [72.0, 70.5, 68.0, 66.0]   # the image sensor counts
    assert got['waited_s'] == 40.0
    stop = threading.Event()
    stop.set()
    assert ct.wait_until_cool(read, g, stop)['how'] == 'stopped'
    hot = ct.wait_until_cool(lambda: ({'Sensor': 75.0}, None), g, check_s=10, max_s=25,
                             clock=lambda: now[0], sleep=sleep)
    assert hot['how'] == 'gave up'


def test_the_record_of_a_run_and_its_pauses(tmp_path):
    rec = ct.RunRecord(str(tmp_path), t_run=1000.0)
    rec.add(1, 'timepoint', {'Sensor': 50.0, 'Coreboard': 54.0}, 'Ok', when=1000.0)
    rec.add(2, 'timepoint', {'Sensor': 71.0}, 'Ok', when=1600.0)
    rec.add(2, 'pause', {'Sensor': 71.0}, 'Ok', when=1600.5)
    rec.add(2, 'resume', {'Sensor': 64.5}, 'Ok', when=2200.5)
    rec.add(3, 'timepoint', {}, None, when=2800.0)          # (not readable)
    rec.close()
    rows = ct.read_record(str(tmp_path))
    assert len(rows) == 5 and rows[0]['all_sensors'] == 'Coreboard=54.00 Sensor=50.00'
    assert ct.timepoint_temps(rows) == {1: 50.0, 2: 64.5}   # as the timepoint was taken
    p = ct.pauses(rows)
    assert len(p) == 1 and p[0]['timepoint'] == 2 and p[0]['seconds'] == pytest.approx(600)
    assert ct.read_record(str(tmp_path / 'nothing')) == []
    assert ct.text({'Sensor': 51.25, 'Coreboard': 55.0}, 'Ok') == \
        '51.2 C (Sensor; Coreboard 55.0 C), state Ok'


def test_a_response_that_moves_with_the_temperature_is_measured():
    rng = np.random.default_rng(2)
    t = np.linspace(40, 60, 30)
    drifting = 1000.0 * (1 + 0.004 * (t - 40)) + rng.normal(0, 1, t.size)   # +0.4 %/C
    f = ct.fit(t, drifting)
    assert f['pct_per_c'] == pytest.approx(0.4 / 1.04, rel=0.05) and f['r'] > 0.99
    assert f['span_pct'] == pytest.approx(f['pct_per_c'] * 20)
    assert 'rises' in ct.verdict('BF brightness', f)
    steady = ct.fit(t, 1000.0 + rng.normal(0, 1, t.size))
    assert 'steady' in ct.verdict('BF brightness', steady)
    assert ct.fit([50, 50, 50], [1, 2, 3]) is None              # no spread in temperature
    got = ct.analyse({'a': list(zip(t, drifting)), 'b': [(50, 1.0)]})
    assert got['fits']['b'] is None and 'too few' in got['lines'][1]
    pic = ct.plot({'a': list(zip(t, drifting))}, (600, 400), 'x')
    assert pic.shape == (400, 600, 3) and pic.min() < 255


def test_the_camera_is_read_and_slowed_and_warms_with_its_frame_rate():
    world = sh.SimWorld()
    cam = sh.SimPylonCamera(world=world)
    try:
        hw = acq.ScopeHW(cam, sh.SimLEDBoard(world=world), sh.SimMotorBoard(world=world))
        temps, state = hw.camera_temperatures()
        assert set(temps) == {'Sensor', 'Coreboard'} and state == 'Ok'
        assert temps['Coreboard'] == pytest.approx(temps['Sensor'] + 4.0, abs=0.05)
        assert ct.main_sensor(temps) == 'Sensor'
        fast = 1.0 / cam._frame_period_s()
        assert hw.set_idle_frame_rate(2.0) and hw.idle_fps == 2.0
        assert 1.0 / cam._frame_period_s() == pytest.approx(2.0)
        assert hw.set_idle_frame_rate(None) and hw.idle_fps is None
        assert 1.0 / cam._frame_period_s() == pytest.approx(fast)
        # Running fast is warmer than running slowly (the simulator's model).
        assert sh.SIM_C_PER_FPS * (fast - 2.0) > 1.0
        cam.sim_heat = 100.0
        cam._temp_at -= 10 * sh.SIM_TAU_S                     # long after
        temps, state = hw.camera_temperatures()
        assert temps['Sensor'] > 100 and state == 'Critical'
        assert ct.Guard().too_hot(ct.main_temp(temps), state)
    finally:
        cam.disconnect()
    # A camera without temperature nodes: nothing, never an error.
    assert acq.ScopeHW(None, None, None).camera_temperatures() == ({}, None)


def test_the_response_against_the_temperature_from_a_run(tmp_path):
    import data_viewer as dv
    from tests.test_data_viewer import make_run
    folder = make_run(tmp_path / 'protocol_20261222_090000', 'position', timepoints=4)
    cat = dv.open_folder(folder)
    none = dv.temperature_analysis(cat)
    assert none['series'] == {} and 'no camera temperature record' in none['lines'][0]
    rec = ct.RunRecord(folder, t_run=0.0)
    for k, c in enumerate((45.0, 50.0, 55.0, 60.0)):
        rec.add(k + 1, 'timepoint', {'Sensor': c}, 'Ok', when=60.0 * k)
    rec.close()
    cat = dv.open_folder(folder)                 # (the csv is not data: not a tile)
    got = dv.temperature_analysis(cat)
    assert got['temps'] == {1: 45.0, 2: 50.0, 3: 55.0, 4: 60.0}
    for c in cat.colours:
        b = got['series'][f'{c} brightness']
        assert [t for t, _ in b] == [45.0, 50.0, 55.0, 60.0]
        assert b[0][1] == pytest.approx(100.0)              # against its own first
        assert len(got['series'][f'{c} dark level']) == 4
    assert got['lines'][0].startswith('Camera 45.0 - 60.0 C over 4 timepoints')
