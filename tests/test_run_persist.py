"""A run goes on until its time is over, the drive is full, or Stop (owner,
2026-12-14): which Windows events end a run and what is logged, the plan
for carrying an interrupted run on, PPMS Tracker found among the
processes (run_guard.py). Nothing here logs off, locks or shuts down the
PC: the Windows calls are only checked to start and stop without
raising."""

from __future__ import annotations

import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_guard as rg  # noqa: E402


# ------------------------------------------------ session events

def test_locking_switching_user_and_disconnecting_never_end_a_run():
    for code in range(1, 12):
        ev = rg.session_event(rg.WM_WTSSESSION_CHANGE, code, 0)
        assert ev is not None and not ev['ends_run'] and not ev['block']
    lock = rg.session_event(rg.WM_WTSSESSION_CHANGE, 7, 0)
    assert 'locked' in lock['text'] and 'the run goes on' in lock['text']


def test_a_request_to_end_the_session_is_refused_during_a_run():
    ev = rg.session_event(rg.WM_QUERYENDSESSION, 0, rg.ENDSESSION_LOGOFF)
    assert ev['block'] and not ev['ends_run']
    assert 'log off' in ev['text'] and 'REFUSED' in ev['text']
    idle = rg.session_event(rg.WM_QUERYENDSESSION, 0, 0, running=False)
    assert not idle['block'] and 'shut down or restart' in idle['text']


def test_who_asked_is_read_from_lparam():
    words = rg.end_session_words(rg.ENDSESSION_LOGOFF | rg.ENDSESSION_CRITICAL)
    assert 'log off' in words and 'critical' in words
    assert 'Windows Update' in rg.end_session_words(rg.ENDSESSION_CLOSEAPP)


def test_only_an_ending_session_ends_the_run():
    ends = rg.session_event(rg.WM_ENDSESSION, 1, rg.ENDSESSION_LOGOFF)
    assert ends['ends_run'] and ends['reason'] == 'log off'
    not_after_all = rg.session_event(rg.WM_ENDSESSION, 0, 0)
    assert not not_after_all['ends_run']
    assert not rg.session_event(rg.WM_ENDSESSION, 1, 0,
                                running=False)['ends_run']


def test_sleep_and_the_display_are_recorded_not_ending_anything():
    sus = rg.session_event(rg.WM_POWERBROADCAST, 0x4, 0)
    assert 'sleep' in sus['text'] and not sus['ends_run']
    assert rg.session_event(rg.WM_POWERBROADCAST, 0x0, 0)['block']
    off = rg.session_event(rg.WM_POWERBROADCAST, 0x8013, 1, data=0)
    assert off['text'] == 'the display was turned off'
    assert rg.session_event(rg.WM_POWERBROADCAST, 0x8013, 1) is None
    assert rg.session_event(0x0400, 0, 0) is None


def test_console_events():
    assert rg.console_event(rg.CTRL_CLOSE_EVENT)['ends_run']
    assert rg.console_event(rg.CTRL_LOGOFF_EVENT)['ends_run']
    assert not rg.console_event(0)['ends_run']          # Ctrl+C: Python's


def test_the_words_of_a_run_windows_ended():
    how = rg.session_end_how('log off', t=0.0)
    assert how.startswith('Windows ended the session (log off) at ')
    assert rg.ended_by_session(how)
    assert not rg.ended_by_session('finished')
    assert 'until' in rg.block_reason(time.time() + 3600)
    assert 'stop it in LumaViewPro first' in rg.block_reason()


def test_session_events_go_into_the_run_log(tmp_path, monkeypatch):
    errors = []
    monkeypatch.setattr(rg, 'log_error', errors.append)
    (tmp_path / 'run').mkdir()
    log = rg.RunLog(str(tmp_path / 'run'), str(tmp_path / 'logs'), 'x')
    rg.record_event('the screen was locked (the run goes on)')
    log.end('finished')
    rg.record_event('after the end')
    text = (tmp_path / 'run' / 'run.log').read_text(encoding='utf-8')
    assert 'WINDOWS: the screen was locked' in text
    assert 'after the end' not in text
    assert any('the screen was locked' in e for e in errors)


def test_a_run_windows_ended_keeps_run_active(tmp_path):
    logs = tmp_path / 'logs'
    (tmp_path / 'run').mkdir()
    log = rg.RunLog(str(tmp_path / 'run'), str(logs), 'x')
    log.end(rg.session_end_how('log off'), keep_active=True)
    assert (logs / rg.ACTIVE_NAME).exists()
    log.end('stopped by the user')                      # no second ending
    text = (tmp_path / 'run' / 'run.log').read_text(encoding='utf-8')
    assert text.count('RUN ENDED') == 1


def test_the_guard_starts_and_stops_without_raising():
    g = rg.session_guard()
    rg.keep_awake(True)
    try:
        assert g.running
        rg.expect_end(time.time() + 3600)
        words = rg.persist_words()
        assert 'kept from sleeping' in words
        if os.name == 'nt':
            time.sleep(0.3)
            assert g.hwnd
            assert 'ABOVE NORMAL' in words
    finally:
        rg.keep_awake(False)
    assert not g.running
    assert isinstance(rg.set_run_priority(False), list)


# ------------------------------------------------ carrying on

H = 3600.0


def test_resume_plan_takes_the_rest_on_the_original_clock():
    # started at 0, every hour, 72 timepoints; timepoint 16 was started;
    # the PC comes back at 16:20 (timepoint 17 is due at 16:00)
    p = rg.resume_plan(0.0, H, 72, 16, now=16 * H + 20 * 60)
    assert p['missed'] == [17] and p['next'] == 18
    assert p['next_at'] == 17 * H and p['left'] == 55
    assert p['end_at'] == 71 * H


def test_resume_plan_within_the_grace_takes_the_due_timepoint_now():
    p = rg.resume_plan(0.0, H, 72, 16, now=16 * H + 3 * 60)
    assert p['missed'] == [] and p['next'] == 17
    assert p['next_at'] == pytest.approx(16 * H + 180)


def test_resume_plan_never_takes_a_started_timepoint_again():
    p = rg.resume_plan(0.0, H, 72, 16, now=15 * H)       # clock went back
    assert p['next'] == 17 and p['next_at'] == 16 * H


def test_resume_plan_after_the_end_leaves_nothing():
    p = rg.resume_plan(0.0, H, 72, 16, now=100 * H)
    assert p['left'] == 0 and p['missed'] == list(range(17, 73))


def test_resume_plan_back_to_back():
    p = rg.resume_plan(0.0, 0.0, 10, 4, now=1e6)
    assert p['next'] == 5 and p['left'] == 6 and p['missed'] == []


def make_run(tmp_path, ended: str | None, fmt='position', last=16,
             started='2026-12-11 11:57:21'):
    run = tmp_path / 'protocol_20261211_115721'
    run.mkdir()
    (run / 'experiment.json').write_text(json.dumps({
        'name': 'mia', 'positions': [{'name': 'A', 'x_um': 0, 'y_um': 0}],
        'run': {'started': started, 'timepoints': 72, 'interval_s': H,
                'save_format': fmt, 'kept_in': 'E:\\Etaluma\\Mia\\x'}}),
        encoding='utf-8')
    lines = ['2026-12-11 11:57:21  run started (pid 1) 72 timepoints']
    lines += [f'2026-12-11 12:00:00  timepoint {k} of 72 starts;'
              for k in range(1, last + 1)]
    if ended:
        lines.append(f'2026-12-12 03:06:43  RUN ENDED: {ended}')
    (run / 'run.log').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(run)


def test_a_run_windows_ended_is_offered_to_be_carried_on(tmp_path):
    t0 = time.mktime(time.strptime('2026-12-11 11:57:21',
                                   '%Y-%m-%d %H:%M:%S'))
    run = make_run(tmp_path, rg.session_end_how('log off'))
    offer = rg.resume_offer(run, now=t0 + 16 * H + 30 * 60, died=True)
    assert offer['possible'] and offer['plan']['next'] == 18
    assert offer['plan']['missed'] == [17]
    assert offer['kept_in'] == 'E:\\Etaluma\\Mia\\x'
    assert 'MISSED' in offer['text'] and 't0018' in offer['text']


def test_a_run_that_died_without_a_word_is_offered(tmp_path):
    run = make_run(tmp_path, None)
    assert rg.resume_offer(run, died=True) is not None
    assert rg.resume_offer(run, died=False) is None


@pytest.mark.parametrize('how', [
    'finished', 'stopped by the user',
    'stopped: the drive E: is full: 3.0 GB free',
    'stopped by an error: OSError: x'])
def test_a_run_that_ended_on_its_own_is_not_offered(tmp_path, how):
    assert rg.resume_offer(make_run(tmp_path, how), died=True) is None


def test_a_run_in_one_file_per_well_cannot_be_carried_on(tmp_path):
    run = make_run(tmp_path, rg.session_end_how('log off'), fmt='ome-tiff')
    offer = rg.resume_offer(run, died=True)
    assert offer is not None and not offer['possible']
    assert 'cannot be carried on' in offer['text']


def test_run_log_facts(tmp_path):
    run = make_run(tmp_path, 'finished', last=5)
    with open(os.path.join(run, 'run.log'), 'a', encoding='utf-8') as f:
        f.write('2026-12-11 18:00:00  ERROR timepoint 7 SKIPPED: room\n')
    facts = rg.run_log_facts(run)
    assert facts['last_started'] == 7 and facts['how'] == 'finished'
    assert facts['started'] is not None


# ------------------------------------------------ PPMS Tracker

def test_ppms_is_found_by_name_or_path():
    procs = [('explorer.exe', 'C:\\Windows\\explorer.exe'),
             ('PPMSTracker.exe', 'C:\\Program Files\\PPMS\\PPMSTracker.exe'),
             ('python.exe', 'C:\\x\\python.exe')]
    assert rg.ppms_found(procs) == ['C:\\Program Files\\PPMS\\PPMSTracker.exe']
    assert rg.ppms_found([('Tracker.exe',
                           'C:\\Program Files\\Stratocore\\Tracker.exe')])
    assert rg.ppms_found(['ppms-agent.exe']) == ['ppms-agent.exe']
    assert rg.ppms_found([('tracker.exe', 'C:\\Games\\tracker.exe')]) == []
    assert rg.ppms_found([]) == []


def test_ppms_warning_from_the_processes_running():
    warning, found = rg.ppms_warning()
    assert (warning == rg.PPMS_WARNING) == bool(found)
    assert 'lock the screen instead of logging off' in rg.PPMS_WARNING
    if os.name == 'nt':
        assert rg.running_processes()
