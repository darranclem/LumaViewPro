"""The disk space of a protocol run (run_space.py): the buffer capped by
the disk, the forecast, and what a run does at a timepoint (go on, skip
it, switch the online processing off, or stop because the destination is
full). Owner's wish, 2026-12-14: a run goes on for the time asked for, or
until the drive is full."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_space as rs  # noqa: E402


# ------------------------------------------------------------- sizes

def test_the_buffer_is_capped_by_the_free_space_of_its_disk():
    # The run of 2026-12-11: buffer set to 100 GB, 50 GB free on D:
    reserve = rs.local_reserve(10.0)                # 2 GB floor + a timepoint
    assert reserve == pytest.approx(12.0)
    assert rs.buffer_cap(100.0, 50.0, reserve) == pytest.approx(38.0)
    assert rs.buffer_cap(30.0, 500.0, reserve) == pytest.approx(30.0)
    assert rs.buffer_cap(100.0, 5.0, reserve) == 0.0
    assert rs.buffer_cap(100.0, None, reserve) == 100.0


def test_per_timepoint_is_measured_once_there_is_something_to_measure():
    assert rs.per_timepoint(None, 0, 4.0) == 4.0
    assert rs.per_timepoint(0.0, 3, 4.0) == 4.0
    assert rs.per_timepoint(20.1, 3, 4.0) == pytest.approx(6.7)
    assert rs.per_timepoint(None, 0, None) == 0.0


def test_holds_counts_whole_timepoints():
    assert rs.holds(100.0, 6.7, 2.0) == 14
    assert rs.holds(1.0, 6.7, 2.0) == 0
    assert rs.holds(None, 6.7) is None
    assert rs.holds(100.0, 0.0) is None


def test_drive_names_and_free_space(tmp_path):
    assert rs.drive_name('E:\\Etaluma\\Mia').upper() == 'E:'
    free = rs.free_gb_within(str(tmp_path / 'not' / 'there' / 'yet'), 10.0)
    assert free is not None and free > 0


# ---------------------------------------------------------- decision

def decide(**kw):
    base = dict(buffered=True, local_free_gb=50.0, dest_free_gb=900.0,
                tp_gb=6.7, local_tp_gb=9.8, waiting_gb=0.0, cap_gb=38.0,
                deletes=True, proc_on=True, proc_backlog_tp=0.2,
                dest_name='E:', local_name='D:')
    base.update(kw)
    return rs.decide(**base)


def test_room_everywhere_goes_on():
    d = decide()
    assert d.action == 'go' and not d.proc_off


def test_the_destination_full_is_the_one_clean_stop():
    d = decide(dest_free_gb=7.0)
    assert d.action == 'stop'
    assert 'the drive E: is full' in d.reason
    # what is still to be copied there counts against it
    assert decide(dest_free_gb=20.0, waiting_gb=12.0).action == 'stop'


def test_a_destination_that_does_not_answer_is_not_full():
    d = decide(dest_free_gb=None)
    assert d.action == 'go'
    # ... the buffer fills meanwhile: timepoints are skipped, never stopped
    d = decide(dest_free_gb=None, waiting_gb=40.0)
    assert d.action == 'skip' and 'waiting in the local buffer' in d.reason


def test_the_local_disk_low_skips_and_switches_the_processing_off():
    d = decide(local_free_gb=8.0)
    assert d.action == 'skip'
    assert d.proc_off and 'D:' in d.proc_reason
    assert 'the copying to E: has made room' in d.reason


def test_local_copies_kept_say_so_when_the_disk_is_low():
    d = decide(local_free_gb=8.0, deletes=False)
    assert d.action == 'skip' and 'KEPT' in d.reason


def test_the_buffer_over_its_size_skips_only_when_it_empties():
    assert decide(waiting_gb=40.0).action == 'skip'
    assert decide(waiting_gb=40.0, deletes=False).action == 'go'


def test_processing_behind_or_the_disk_low_switches_it_off_and_goes_on():
    d = decide(proc_backlog_tp=2.5)
    assert d.action == 'go' and d.proc_off and 'behind' in d.proc_reason
    d = decide(local_free_gb=15.0)          # under 2 + 2 x 9.8 GB
    assert d.action == 'go' and d.proc_off
    assert not decide(local_free_gb=15.0, proc_on=False).proc_off


def test_written_straight_to_its_disk_low_there_is_full():
    d = decide(buffered=False, local_free_gb=8.0, dest_free_gb=None)
    assert d.action == 'stop' and 'the drive E: is full' in d.reason
    assert decide(buffered=False, local_free_gb=80.0).action == 'go'


def test_proc_off_text_points_to_the_data_viewer():
    text = rs.proc_off_text('it was 3.0 timepoints behind')
    assert 'stopped to keep the run going' in text
    assert 'DATA VIEWER' in text


# ---------------------------------------------- forecast and plan

def test_forecast_warns_when_the_drive_cannot_hold_the_rest():
    f = rs.forecast(tp_gb=6.7, left=60, local_free_gb=48.0,
                    dest_free_gb=100.0, buffered=True, waiting_gb=0.0,
                    local_tp_gb=9.8, cap_gb=38.0, interval_s=3600.0,
                    now=0.0, measured_over=12, dest_name='E:',
                    local_name='D:')
    assert f['dest_holds'] == 14
    assert 'measured over 12 timepoints' in f['line']
    assert 'holds 14 of the 60 timepoints left' in f['line']
    assert 'holds about 14 of the 60' in f['warning']
    assert 'at about' in f['warning']
    ok = rs.forecast(tp_gb=6.7, left=60, local_free_gb=48.0,
                     dest_free_gb=900.0, buffered=True, dest_name='E:')
    assert ok['warning'] == ''
    away = rs.forecast(tp_gb=6.7, left=60, local_free_gb=48.0,
                       dest_free_gb=None, buffered=True, dest_name='E:')
    assert 'NOT ANSWERING' in away['line'] and away['warning'] == ''


def test_space_plan_of_the_run_of_2026_12_11():
    plan = rs.space_plan(timepoints=72, tp_gb=7.1, local_tp_gb=10.2,
                         local_free_gb=50.0, dest_free_gb=930.0,
                         buffered=True, buffer_gb=100.0, interval_s=3600.0,
                         start=0.0, dest_name='E:', local_name='D:')
    assert plan['cap_gb'] == pytest.approx(50.0 - 12.2)
    text = '\n'.join(plan['lines'])
    assert 'capped by the disk' in text and 'setting 100 GB' in text
    assert 'holds the whole run' in text and plan['warning'] == ''
    small = rs.space_plan(timepoints=72, tp_gb=7.1, local_tp_gb=10.2,
                          local_free_gb=50.0, dest_free_gb=100.0,
                          buffered=True, buffer_gb=100.0, interval_s=3600.0,
                          start=0.0, dest_name='E:', local_name='D:')
    assert small['dest_holds'] == 13
    assert 'holds about 13 of the 72 timepoints' in small['warning']
    assert any(line.startswith('WARNING') for line in small['lines'])


def test_space_plan_written_straight_to_an_internal_disk():
    plan = rs.space_plan(timepoints=10, tp_gb=5.0, local_tp_gb=5.0,
                         local_free_gb=30.0, dest_free_gb=None,
                         buffered=False, dest_name='D:')
    assert plan['cap_gb'] is None and plan['dest_holds'] == 5
    assert 'holds about 5 of the 10' in plan['warning']


# ------------------------------- the run of 2026-12-11, step by step

def simulate(planes_freed: bool, dest_free: float = 930.0, timepoints=72):
    """The run of 2026-12-11 at every timepoint start: 50 GB free on the
    local disk D:, frames 4.1 GB and stitches 2.6 GB a timepoint (copied
    to E: and deleted locally), working copies of the processing 3.05 GB a
    timepoint (deleted as soon as used, or, as before, never). Returns
    the actions and the timepoint the processing was switched off at."""
    local, proc_on, acts, off_at = 50.0, True, [], None
    planes_left = 0.0
    for tp in range(1, timepoints + 1):
        d = rs.decide(buffered=True, local_free_gb=local - planes_left,
                      dest_free_gb=dest_free, tp_gb=6.7,
                      local_tp_gb=6.7 + (3.05 if proc_on else 0.0),
                      waiting_gb=0.0, cap_gb=37.8, proc_on=proc_on,
                      dest_name='E:', local_name='D:')
        if d.proc_off:
            proc_on, off_at = False, tp
            planes_left = 0.0               # deleted when switched off
        acts.append(d.action)
        if d.action == 'stop':
            break
        if d.action == 'go':
            dest_free -= 6.7
            if proc_on and not planes_freed:
                planes_left += 3.05
    return acts, off_at


def test_the_run_of_2026_12_11_now_takes_all_72_timepoints():
    acts, off_at = simulate(planes_freed=True)
    assert acts == ['go'] * 72 and off_at is None
    # Even with working copies that were never freed (the fault), the
    # processing is switched off before the disk is low, and the run goes
    # on: it never stops for the local disk.
    acts, off_at = simulate(planes_freed=False)
    assert acts == ['go'] * 72
    assert off_at is not None and 8 <= off_at <= 12


def test_a_drive_too_small_stops_the_run_when_it_is_full():
    acts, _ = simulate(planes_freed=True, dest_free=100.0)
    assert acts[-1] == 'stop' and acts.count('go') == 14
