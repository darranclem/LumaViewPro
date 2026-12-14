"""Staying up through a long protocol run, and saying why when it did not.

- :func:`install` (once, at start-up): Python's fault handler writes the
  stack of every thread to ``logs/crash.log`` if the process dies in
  native code (a camera, LED or graphics driver); an exception on any
  background thread goes to ``logs/errors.log`` instead of a console
  nobody sees.
- :class:`Watchdog`: a thread that dumps every thread's stack to
  ``logs/crash.log`` when the window or a run stops making progress
  (a freeze, a deadlock, a driver call that never returns).
- :class:`RunLog`: ``<run folder>/run.log``, a line per position (with the
  memory in use and the free disk space) and how the run ended; and
  ``logs/run_active.json`` while a run goes on.
- :func:`previous_run_died`: at the next start, a run that never ended is
  reported, with what Windows recorded about that time (an application
  crash and the DLL it happened in, a hang, sleep, a restart or a power
  loss), and its well files are finished (:func:`well_file.finish_folder`).
- :func:`keep_awake`: Windows does not sleep while a run goes on; and the
  session guard (owner, 2026-12-14: a run ends only by its time, the drive
  full, or Stop): an ordinary log off / restart refused, every session
  event (lock, log off, sleep, ...) recorded, priority raised, power
  throttling off, a session Windows ends anyway ended cleanly
  (:class:`SessionGuard`); PPMS Tracker looked for (:func:`ppms_warning`);
  an interrupted run carried on at the next start (:func:`resume_offer`).

No Kivy in here.
"""
from __future__ import annotations

import faulthandler
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback

_crash_file = None
_logs_dir = None
_lock = threading.Lock()

# Windows process exit codes worth naming (park_guard logs them too).
EXIT_CODES = {
    0: 'closed normally',
    1: 'ended by another program (e.g. Task Manager "End task") or exit(1)',
    0xC0000005: 'ACCESS VIOLATION in native code (a driver or library crashed)',
    0xC0000374: 'HEAP CORRUPTION in native code',
    0xC0000409: 'native code stopped itself (stack buffer overrun / fail-fast)',
    0xC00000FD: 'STACK OVERFLOW',
    0xC0000017: 'OUT OF MEMORY',
    0xC000013A: 'console window closed / Ctrl+C',
    0x40010004: 'killed because Windows was shutting down or logging off',
    0xC0000142: 'could not start (DLL initialisation failed)',
    0xE06D7363: 'unhandled C++ exception in native code',
    3: 'C runtime abort()',
}


def exit_code_text(code) -> str:
    if code is None:
        return 'exit code unknown'
    code = int(code) & 0xFFFFFFFF
    what = EXIT_CODES.get(code)
    return f'exit code 0x{code:08X}' + (f' = {what}' if what else '')


def _stamp() -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S')


def log_error(text: str) -> None:
    """Append to logs/errors.log (never raises)."""
    if not _logs_dir:
        return
    try:
        with _lock, open(os.path.join(_logs_dir, 'errors.log'), 'a',
                         encoding='utf-8') as f:
            f.write(f'=== {_stamp()}\n{text.rstrip()}\n\n')
    except Exception:
        pass


def install(logs_dir: str) -> None:
    """Fault handler into logs/crash.log, background-thread exceptions into
    logs/errors.log. Safe to call more than once."""
    global _crash_file, _logs_dir
    _logs_dir = logs_dir
    try:
        os.makedirs(logs_dir, exist_ok=True)
    except Exception:
        return
    if _crash_file is None:
        try:
            _crash_file = open(os.path.join(logs_dir, 'crash.log'), 'a',
                               encoding='utf-8', buffering=1)
            _crash_file.write(f'\n=== {_stamp()}  LumaViewPro started '
                              f'(pid {os.getpid()}, Python '
                              f'{sys.version.split()[0]})\n')
            _crash_file.flush()
            faulthandler.enable(file=_crash_file, all_threads=True)
        except Exception:
            _crash_file = None

    def _hook(args):
        if args.exc_type is SystemExit:
            return
        name = args.thread.name if args.thread is not None else '?'
        text = ''.join(traceback.format_exception(
            args.exc_type, args.exc_value, args.exc_traceback))
        log_error(f'Uncaught error on thread {name}:\n{text}')
        try:
            sys.__stderr__.write(text)
        except Exception:
            pass
    threading.excepthook = _hook


def dump_stacks(reason: str) -> None:
    """Every thread's stack into logs/crash.log, with the reason."""
    f = _crash_file
    if f is None:
        return
    try:
        with _lock:
            f.write(f'\n--- {_stamp()}  {reason}: stacks of all threads\n')
            f.flush()
            faulthandler.dump_traceback(file=f, all_threads=True)
            f.flush()
    except Exception:
        pass


class Watchdog:
    """``beat(name, limit_s)`` says "``name`` is alive, and should say so
    again within ``limit_s``"; ``rest(name)`` stops watching it. When a
    beat is late, every thread's stack goes to crash.log (once per
    stall), and to errors.log a line saying so."""

    def __init__(self, check_s: float = 5.0):
        self._beats: dict[str, tuple[float, float, str]] = {}
        self._reported: set[str] = set()
        self._check_s = check_s
        t = threading.Thread(target=self._loop, name='watchdog', daemon=True)
        t.start()

    def beat(self, name: str, limit_s: float, doing: str = '') -> None:
        self._beats[name] = (time.time(), float(limit_s), doing)
        if name in self._reported:
            self._reported.discard(name)
            log_error(f'{name}: going again')

    def rest(self, name: str) -> None:
        self._beats.pop(name, None)
        self._reported.discard(name)

    def _loop(self):
        while True:
            time.sleep(self._check_s)
            now = time.time()
            for name, (t, limit, doing) in list(self._beats.items()):
                late = now - t
                if late > limit and name not in self._reported:
                    self._reported.add(name)
                    what = f'{name} has not moved on for {late:.0f} s' + (
                        f' (last: {doing})' if doing else '')
                    log_error(f'STALL: {what}; stacks in crash.log')
                    dump_stacks(f'STALL: {what}')


def memory_mb() -> tuple[float | None, float | None]:
    """(this process's memory in use, memory still free on the PC) in MB."""
    try:
        import psutil
        rss = psutil.Process().memory_info().rss / 2 ** 20
        free = psutil.virtual_memory().available / 2 ** 20
        return rss, free
    except Exception:
        return None, None


def free_disk_gb(path: str) -> float | None:
    try:
        return shutil.disk_usage(path).free / 2 ** 30
    except Exception:
        return None


def keep_awake(on: bool) -> None:
    """While ``on``, Windows does not go to sleep (the display may still
    turn off). Applies to the calling thread: call it from the thread that
    runs the protocol, and again with False when the run ends; it also
    ends when that thread ends.

    Every kind of run calls this (protocol, START, fast time-lapse, live
    experiment), so it also holds the session guard for the calling thread
    (:class:`SessionGuard`: an ordinary log off / restart refused, session
    events recorded, priority raised, no power throttling) until it is
    called with False."""
    try:
        g = session_guard()
        key = ('thread', threading.get_ident())
        if on:
            g.hold(key)
        else:
            g.release(key)
    except Exception:
        pass
    if os.name != 'nt':
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:
        pass


# ------------------------------------------------------------- run log

ACTIVE_NAME = 'run_active.json'


class RunLog:
    """``<run folder>/run.log``, and ``logs/run_active.json`` until
    :meth:`end` (if that file is still there at the next start, the run
    never ended: :func:`previous_run_died`)."""

    def __init__(self, run_dir: str, logs_dir: str, about: str = ''):
        self.run_dir = run_dir
        self.path = os.path.join(run_dir, 'run.log')
        self._active = os.path.join(logs_dir, ACTIVE_NAME)
        self.started = time.time()
        self.ended = False
        # Session events (lock, log off, ...) are written here meanwhile.
        _active_logs.append(self)
        try:
            os.makedirs(logs_dir, exist_ok=True)
            with open(self._active, 'w', encoding='utf-8') as f:
                json.dump({'pid': os.getpid(), 'run_dir': run_dir,
                           'started': self.started}, f)
        except Exception:
            pass
        self.write(f'run started (pid {os.getpid()}) {about}'.rstrip())
        self.state()

    def write(self, msg: str) -> None:
        try:
            with open(self.path, 'a', encoding='utf-8') as f:
                f.write(f'{_stamp()}  {msg}\n')
                f.flush()
        except Exception:
            pass

    def state(self, prefix: str = '') -> None:
        """A line with the memory in use and the free disk space."""
        rss, free = memory_mb()
        disk = free_disk_gb(self.run_dir)
        parts = []
        if rss is not None:
            parts.append(f'memory used {rss:.0f} MB, free {free:.0f} MB')
        if disk is not None:
            parts.append(f'disk free {disk:.1f} GB')
        if parts:
            self.write((prefix + '  ' if prefix else '') + ', '.join(parts))

    def error(self, msg: str, exc: BaseException | None = None) -> None:
        text = msg
        if exc is not None:
            text += '\n' + ''.join(traceback.format_exception(
                type(exc), exc, exc.__traceback__))
        self.write('ERROR ' + text)
        log_error(f'run {os.path.basename(self.run_dir)}: {text}')

    def end(self, how: str, keep_active: bool = False) -> None:
        """The last lines. ``keep_active``: run_active.json stays (Windows
        ended the session: the next start reports the run and offers to
        carry it on)."""
        if self.ended:
            return
        self.ended = True
        try:
            _active_logs.remove(self)
        except ValueError:
            pass
        self.state('at the end:')
        self.write(f'RUN ENDED: {how}')
        if keep_active:
            return
        try:
            os.remove(self._active)
        except OSError:
            pass


def _iso_utc(t: float) -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S.000Z', time.gmtime(t))


def _wevt(log: str, query: str, count: int = 12) -> str:
    try:
        flags = 0x08000000 if os.name == 'nt' else 0   # no console window
        out = subprocess.run(
            ['wevtutil', 'qe', log, f'/q:{query}', '/f:text', f'/c:{count}',
             '/rd:true'], capture_output=True, text=True, timeout=20,
            creationflags=flags, errors='replace')
        return out.stdout
    except Exception:
        return ''


def _events(text: str) -> list[str]:
    """wevtutil text output split into events, each trimmed to what
    matters (time, source, id and the start of the message)."""
    events, cur = [], []
    for line in text.replace('\x00', '').splitlines():
        if line.startswith('Event[') and cur:
            events.append(cur)
            cur = []
        cur.append(line.rstrip())
    if cur:
        events.append(cur)
    out = []
    for ev in events:
        keep, desc = [], False
        for line in ev:
            s = line.strip()
            if s.startswith(('Date:', 'Source:', 'Event ID:')):
                keep.append(s)
            elif s.startswith('Description:'):
                desc = True
            elif desc and s:
                keep.append('  ' + s)
                if len(keep) > 14:
                    break
        if keep:
            out.append('\n'.join(keep))
    return out


def windows_events(since: float, until: float | None = None) -> list[str]:
    """What Windows recorded between ``since`` and ``until`` that can end a
    program: Python crashing or hanging (Application log) and sleep,
    restart, shutdown and power loss (System log)."""
    if os.name != 'nt':
        return []
    until = until or time.time()
    span = (f"TimeCreated[@SystemTime>='{_iso_utc(since - 60)}' and "
            f"@SystemTime<='{_iso_utc(until + 60)}']")
    app = _events(_wevt('Application', (
        "*[System[(Provider[@Name='Application Error'] or "
        "Provider[@Name='Application Hang'] or "
        "Provider[@Name='Windows Error Reporting']) and " + span + "]]")))
    app = [e for e in app if 'python' in e.lower()]
    system = _events(_wevt('System', (
        "*[System[(EventID=41 or EventID=42 or EventID=107 or EventID=1 or "
        "EventID=6006 or EventID=6008 or EventID=1074 or EventID=1076) and "
        + span + "]]")))
    # EventID 1 is also used by other sources; keep the power ones.
    system = [e for e in system if 'Event ID: 1\n' not in e + '\n'
              or 'Power-Troubleshooter' in e]
    return app + system


def _last_lines(path: str, n: int = 6) -> list[str]:
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            return [line.rstrip() for line in f.readlines()[-n:]]
    except Exception:
        return []


def previous_run_died(logs_dir: str, finish_files=None) -> dict | None:
    """If the last protocol run never ended (``logs/run_active.json`` is
    still there), find out what is known about it, record it in its
    run.log and in errors.log, finish its well files with
    ``finish_files(run_dir) -> list[str]`` and return
    ``{'run_dir', 'last', 'events', 'finished', 'report'}``. None when the
    last run ended."""
    active = os.path.join(logs_dir, ACTIVE_NAME)
    try:
        with open(active, 'r', encoding='utf-8') as f:
            info = json.load(f)
    except FileNotFoundError:
        return None
    except Exception:
        info = {}
    run_dir = info.get('run_dir') or ''
    started = float(info.get('started') or 0.0)
    log_path = os.path.join(run_dir, 'run.log')
    try:
        last_t = os.path.getmtime(log_path)
    except OSError:
        last_t = started or time.time()
    last = _last_lines(log_path)
    events = windows_events(started or last_t - 3600, None)
    guard = [line for line in _last_lines(os.path.join(logs_dir,
                                                       'park_guard.log'), 12)
             if str(info.get('pid', '?')) in line or 'exit code' in line]
    finished: list[str] = []
    if finish_files is not None and run_dir and os.path.isdir(run_dir):
        try:
            finished = list(finish_files(run_dir))
        except Exception as e:
            finished = [f'finishing the well files failed: {e}']
    report = [f'The protocol run in {run_dir} did not end: LumaViewPro '
              f'stopped while it was going on.',
              f'Last entry in its run.log ({time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(last_t))}):']
    report += ['    ' + line for line in (last or ['(none)'])]
    if guard:
        report.append('Park guard:')
        report += ['    ' + line for line in guard[-3:]]
    if events:
        report.append('Windows recorded, from the start of the run until now:')
        for e in events:
            report += ['    ' + line for line in e.splitlines()]
    else:
        report.append('Windows recorded no crash, hang, sleep or restart in '
                      'that time.')
    report.append('See also logs/crash.log (stacks at a native crash or '
                  'a stall).')
    if finished:
        report.append('Well files finished now: ' + ', '.join(
            os.path.basename(p) for p in finished))
    text = '\n'.join(report)
    try:
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(f'{_stamp()}  FOUND AT THE NEXT START: the run did not '
                    f'end\n{text}\n')
    except Exception:
        pass
    log_error(text)
    try:
        os.remove(active)
    except OSError:
        pass
    return {'run_dir': run_dir, 'last': last, 'events': events,
            'finished': finished, 'report': text}



# ================================================================
# A run goes on until its time is over, the drive is full, or Stop
# (owner, 2026-12-14): "the application is persistent until the above
# conditions are met, or additionally, the user cancels it. There needs
# to be no interruption of the acquisition due to other pc processes."
#
# PPMS Tracker (Stratocore's booking client) can lock the screen or log
# Windows off when a booking ends or the booked user changes. While a run
# (protocol, START, fast time-lapse, live experiment: whatever calls
# keep_awake(True)) goes on:
#
# - a hidden window of this process, on a thread of its own with its own
#   message loop (the Kivy / SDL window cannot be relied on), answers
#   WM_QUERYENDSESSION with FALSE and registers a reason
#   (ShutdownBlockReasonCreate): an ordinary log off, restart or Windows
#   Update restart is held back, and Windows shows the reason. A FORCED
#   log off or shutdown (``shutdown /f``, ``logoff`` from another session,
#   a policy, PPMS if it forces it, the power button held) CANNOT be
#   blocked by any program: then the run is ended cleanly (files finished,
#   "RUN ENDED: Windows ended the session (...)" in run.log, the stage
#   parked if there is time, run_active.json kept so that the next start
#   offers to carry the run on: ``resume_offer``);
# - every session event is written to run.log and errors.log with its
#   time: lock / unlock, log on / off, console and remote connect /
#   disconnect, a request to end the session (and who asked: log off,
#   critical, close app), sleep / resume, the display going off / on (the
#   screen saver itself has no cheap notification and is not recorded).
#   Locking the screen or switching user does NOT stop anything: the run
#   simply goes on;
# - the process runs at ABOVE_NORMAL priority and is opted out of Windows'
#   power throttling (EcoQoS), back to normal when the last run ends; the
#   PC is kept from sleeping (keep_awake).
# ================================================================

ENDSESSION_CLOSEAPP = 0x00000001
ENDSESSION_CRITICAL = 0x40000000
ENDSESSION_LOGOFF = 0x80000000
WM_QUERYENDSESSION = 0x0011
WM_ENDSESSION = 0x0016
WM_POWERBROADCAST = 0x0218
WM_WTSSESSION_CHANGE = 0x02B1
WM_DESTROY = 0x0002
WM_APP_BLOCK = 0x8000 + 1          # WM_APP + 1: set / clear the reason
CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT = 2, 5, 6

WTS_EVENTS = {
    1: 'a console session connected', 2: 'the console session disconnected',
    3: 'a remote session connected', 4: 'the remote session disconnected',
    5: 'a user logged on', 6: 'a user logged off', 7: 'the screen was locked',
    8: 'the screen was unlocked', 9: 'remote control of the session changed',
    10: 'a session was created', 11: 'a session was ended',
}
PBT_EVENTS = {
    0x0000: 'Windows asks whether it may sleep',
    0x0004: 'Windows is going to sleep (suspend)',
    0x0007: 'Windows woke from sleep (by the user)',
    0x0012: 'Windows woke from sleep',
    0x000A: 'the power source changed (mains / battery)',
}
DISPLAY_STATE = {0: 'the display was turned off', 1: 'the display was turned on',
                 2: 'the display was dimmed'}
SESSION_END_PREFIX = 'Windows ended the session'
BROADCAST_QUERY_DENY = 0x424D5144


def end_session_words(lparam: int) -> str:
    """Who asked to end the session, from WM_(QUERY)ENDSESSION's lParam."""
    lparam = int(lparam) & 0xFFFFFFFF
    words = []
    if lparam & ENDSESSION_LOGOFF:
        words.append('log off')
    else:
        words.append('shut down or restart')
    if lparam & ENDSESSION_CRITICAL:
        words.append('critical (forced: it cannot be refused)')
    if lparam & ENDSESSION_CLOSEAPP:
        words.append('an installer or Windows Update closing programs')
    return ', '.join(words)


def session_event(msg: int, wparam: int = 0, lparam: int = 0,
                  data: int | None = None, running: bool = True) -> dict | None:
    """What a window message from Windows means for a run: {'text' (for
    run.log), 'ends_run' (the run must be ended now: the session is ending
    whatever we answer), 'block' (the answer refuses: WM_QUERYENDSESSION
    while a run goes on)}; None for a message that says nothing. ``data``:
    the display state of a PBT_POWERSETTINGCHANGE. Locking, unlocking,
    switching user, connecting and disconnecting never end a run."""
    if msg == WM_WTSSESSION_CHANGE:
        text = WTS_EVENTS.get(int(wparam), f'session change {int(wparam)}')
        return {'text': text + (' (the run goes on)' if running else ''),
                'ends_run': False, 'block': False}
    if msg == WM_QUERYENDSESSION:
        who = end_session_words(lparam)
        if running:
            return {'text': f'Windows asked to end the session ({who}): '
                            f'REFUSED, an acquisition is running',
                    'ends_run': False, 'block': True}
        return {'text': f'Windows asked to end the session ({who})',
                'ends_run': False, 'block': False}
    if msg == WM_ENDSESSION:
        who = end_session_words(lparam)
        if wparam:
            return {'text': f'Windows is ending the session ({who})',
                    'ends_run': running, 'block': False, 'reason': who}
        return {'text': f'Windows does not end the session after all ({who})',
                'ends_run': False, 'block': False}
    if msg == WM_POWERBROADCAST:
        if int(wparam) == 0x8013:
            if data is None:
                return None
            return {'text': DISPLAY_STATE.get(int(data),
                                              f'display state {data}'),
                    'ends_run': False, 'block': False}
        text = PBT_EVENTS.get(int(wparam))
        if text is None:
            return None
        return {'text': text, 'ends_run': False,
                'block': int(wparam) == 0 and running}
    return None


def console_event(ctrl: int) -> dict:
    """A console control event: the console window closed, log off or
    shut down end the process; Ctrl+C / Ctrl+Break are left to Python."""
    words = {0: 'Ctrl+C in the console', 1: 'Ctrl+Break in the console',
             CTRL_CLOSE_EVENT: 'the console window was closed',
             CTRL_LOGOFF_EVENT: 'log off', CTRL_SHUTDOWN_EVENT: 'shut down'}
    text = words.get(int(ctrl), f'console event {ctrl}')
    return {'text': text,
            'ends_run': int(ctrl) in (CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT,
                                      CTRL_SHUTDOWN_EVENT),
            'block': False, 'reason': text}


def session_end_how(reason: str, t: float | None = None) -> str:
    """The RUN ENDED words of a run that Windows ended."""
    t = time.time() if t is None else t
    return (f'{SESSION_END_PREFIX} ({reason}) at '
            f'{time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))}')


def ended_by_session(how: str) -> bool:
    return SESSION_END_PREFIX.lower() in (how or '').lower()


# -------------------------------------------------- the hidden window

_active_logs: list = []             # RunLogs of the runs going on
_end_handlers: list = []            # called with the reason at a session end
_expected_end: list = [None]        # when the run going on should end (epoch)


def on_session_end(handler) -> None:
    """``handler(reason)`` is called (on the guard's thread, before Windows
    ends the process) when Windows ends the session during a run: stop the
    acquisition, finish the files, park. Registered once by the app."""
    if handler not in _end_handlers:
        _end_handlers.append(handler)


def expect_end(t: float | None) -> None:
    """When the run going on will end (for the reason Windows shows)."""
    _expected_end[0] = t
    g = _guard[0]
    if g is not None:
        g.update()


def block_reason(until: float | None = None) -> str:
    """The text Windows shows beside LumaViewPro when it would end the
    session."""
    when = (f' until {time.strftime("%Y-%m-%d %H:%M", time.localtime(until))}'
            if until else '')
    return (f'LumaViewPro: an acquisition is running{when} - stop it in '
            f'LumaViewPro first')


def record_event(text: str) -> None:
    """A session event: into the run.log of every run going on and into
    errors.log, with the time."""
    for log in list(_active_logs):
        try:
            log.write('WINDOWS: ' + text)
        except Exception:
            pass
    log_error('Windows session: ' + text)


class SessionGuard:
    """The hidden window (see above). ``hold(key)`` / ``release(key)``:
    while anything is held, the session end is refused and the process is
    kept at a higher priority. Windows only; elsewhere it does nothing."""

    def __init__(self):
        self._holds: set = set()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self.hwnd = None
        self.blocking = False
        self.done: list[str] = []   # what was set up, in words
        self._ended = False
        self._refs: list = []       # ctypes callbacks kept alive

    @property
    def running(self) -> bool:
        with self._lock:
            return bool(self._holds)

    def hold(self, key) -> None:
        with self._lock:
            first = not self._holds
            self._holds.add(key)
        if os.name != 'nt':
            return
        self._start()
        if first:
            self.done = set_run_priority(True)
            self.update()

    def release(self, key) -> None:
        with self._lock:
            had = key in self._holds
            self._holds.discard(key)
            last = had and not self._holds
        if os.name != 'nt' or not last:
            return
        set_run_priority(False)
        _expected_end[0] = None
        self.update()

    def update(self) -> None:
        """Have the window's thread set or clear the reason."""
        if self.hwnd:
            try:
                import ctypes
                from ctypes import wintypes
                post = ctypes.windll.user32.PostMessageW
                post.argtypes = [wintypes.HWND, wintypes.UINT,
                                 wintypes.WPARAM, wintypes.LPARAM]
                post(self.hwnd, WM_APP_BLOCK, 0, 0)
            except Exception:
                pass

    def _start(self) -> None:
        with self._lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(target=self._main, daemon=True,
                                            name='session-guard')
            self._thread.start()
        self._ready.wait(5.0)

    # --- on the guard's thread

    def _session_ends(self, reason: str) -> None:
        if self._ended:
            return
        self._ended = True
        record_event(f'THE SESSION ENDS ({reason}): the run is ended now')
        for h in list(_end_handlers):
            try:
                h(reason)
            except Exception as e:
                log_error(f'ending the run at the session end: {e}')

    def _set_block(self, user32) -> None:
        want = self.running
        try:
            if want:
                user32.ShutdownBlockReasonCreate(
                    self.hwnd, block_reason(_expected_end[0]))
            elif self.blocking:
                user32.ShutdownBlockReasonDestroy(self.hwnd)
            self.blocking = want
        except Exception:
            pass

    def _main(self) -> None:
        try:
            self._window()
        except Exception as e:
            log_error(f'the session guard could not start: {e}')
        finally:
            self._ready.set()

    def _window(self) -> None:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.WinDLL('user32', use_last_error=True)
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        LRESULT = wintypes.LPARAM
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT,
                                     wintypes.WPARAM, wintypes.LPARAM)

        class WNDCLASSEXW(ctypes.Structure):
            _fields_ = [('cbSize', wintypes.UINT), ('style', wintypes.UINT),
                        ('lpfnWndProc', WNDPROC), ('cbClsExtra', ctypes.c_int),
                        ('cbWndExtra', ctypes.c_int),
                        ('hInstance', wintypes.HINSTANCE),
                        ('hIcon', wintypes.HICON), ('hCursor', wintypes.HANDLE),
                        ('hbrBackground', wintypes.HBRUSH),
                        ('lpszMenuName', wintypes.LPCWSTR),
                        ('lpszClassName', wintypes.LPCWSTR),
                        ('hIconSm', wintypes.HICON)]

        class GUID(ctypes.Structure):
            _fields_ = [('Data1', wintypes.DWORD), ('Data2', wintypes.WORD),
                        ('Data3', wintypes.WORD),
                        ('Data4', ctypes.c_ubyte * 8)]

        class POWERBROADCAST_SETTING(ctypes.Structure):
            _fields_ = [('PowerSetting', GUID), ('DataLength', wintypes.DWORD),
                        ('Data', wintypes.DWORD)]

        user32.DefWindowProcW.restype = LRESULT
        user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT,
                                          wintypes.WPARAM, wintypes.LPARAM]
        user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.CreateWindowExW.argtypes = [
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
        user32.ShutdownBlockReasonCreate.argtypes = [wintypes.HWND,
                                                     wintypes.LPCWSTR]
        user32.ShutdownBlockReasonDestroy.argtypes = [wintypes.HWND]
        user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG),
                                       wintypes.HWND, wintypes.UINT,
                                       wintypes.UINT]
        user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.RegisterPowerSettingNotification.restype = wintypes.HANDLE
        user32.RegisterPowerSettingNotification.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(GUID), wintypes.DWORD]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]

        def proc(hwnd, msg, wparam, lparam):
            try:
                if msg == WM_APP_BLOCK:
                    self._set_block(user32)
                    return 0
                if msg == WM_DESTROY:
                    user32.PostQuitMessage(0)
                    return 0
                if msg in (WM_QUERYENDSESSION, WM_ENDSESSION,
                           WM_POWERBROADCAST, WM_WTSSESSION_CHANGE):
                    data = None
                    if msg == WM_POWERBROADCAST and wparam == 0x8013 and lparam:
                        data = POWERBROADCAST_SETTING.from_address(lparam).Data
                    running = self.running
                    ev = session_event(msg, wparam, lparam, data, running)
                    if ev is not None and (running or msg in (
                            WM_QUERYENDSESSION, WM_ENDSESSION)):
                        record_event(ev['text'])
                    if ev is not None and ev.get('ends_run'):
                        self._session_ends(ev.get('reason', ''))
                        return 0
                    if msg == WM_QUERYENDSESSION:
                        return 0 if running else 1
                    if msg == WM_POWERBROADCAST:
                        return (BROADCAST_QUERY_DENY
                                if ev is not None and ev['block'] else 1)
                    return 0
            except Exception as e:
                try:
                    log_error(f'session guard: {e}')
                except Exception:
                    pass
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        wndproc = WNDPROC(proc)
        self._refs.append(wndproc)
        hinst = kernel32.GetModuleHandleW(None)
        cls = WNDCLASSEXW()
        cls.cbSize = ctypes.sizeof(WNDCLASSEXW)
        cls.lpfnWndProc = wndproc
        cls.hInstance = hinst
        cls.lpszClassName = f'LumaViewProRunGuard{os.getpid()}'
        if not user32.RegisterClassExW(ctypes.byref(cls)):
            raise OSError(f'RegisterClassExW: {ctypes.get_last_error()}')
        # A top-level window that is never shown (a message-only window
        # would not get WM_QUERYENDSESSION).
        hwnd = user32.CreateWindowExW(0, cls.lpszClassName,
                                      'LumaViewPro run guard', 0, 0, 0, 0, 0,
                                      None, None, hinst, None)
        if not hwnd:
            raise OSError(f'CreateWindowExW: {ctypes.get_last_error()}')
        self.hwnd = hwnd
        # Asked early when the session ends (before the other programs).
        try:
            kernel32.SetProcessShutdownParameters(0x3FF, 0)
        except Exception:
            pass
        try:
            wts = ctypes.WinDLL('wtsapi32')
            wts.WTSRegisterSessionNotification.argtypes = [wintypes.HWND,
                                                           wintypes.DWORD]
            wts.WTSRegisterSessionNotification(hwnd, 0)  # this session
        except Exception:
            pass
        try:                                     # GUID_CONSOLE_DISPLAY_STATE
            g = GUID(0x6FE69556, 0x704A, 0x47A0,
                     (ctypes.c_ubyte * 8)(0x8F, 0x24, 0xC2, 0x8D, 0x93, 0x6F,
                                          0xDA, 0x47))
            self._refs.append(g)
            user32.RegisterPowerSettingNotification(hwnd, ctypes.byref(g), 0)
        except Exception:
            pass
        self._install_console_handler(kernel32)
        self._set_block(user32)
        self._ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    def _install_console_handler(self, kernel32) -> None:
        """With a console window (LumaViewPro.bat): closing it ends the
        process after a few seconds; the run is ended cleanly first. (Log
        off / shut down reach a program with windows by WM_ENDSESSION.)"""
        import ctypes
        from ctypes import wintypes
        try:
            if not kernel32.GetConsoleWindow():
                return
            HANDLER = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

            def handler(ctrl):
                ev = console_event(ctrl)
                if not ev['ends_run']:
                    return False                 # Ctrl+C: Python's own
                record_event(ev['text'])
                if self.running:
                    self._session_ends(ev['reason'])
                return False
            h = HANDLER(handler)
            self._refs.append(h)
            kernel32.SetConsoleCtrlHandler.argtypes = [HANDLER, wintypes.BOOL]
            kernel32.SetConsoleCtrlHandler(h, True)
        except Exception:
            pass


_guard: list = [None]


def session_guard() -> SessionGuard:
    if _guard[0] is None:
        _guard[0] = SessionGuard()
    return _guard[0]


# ---------------------------------------------------- not starved

def set_run_priority(on: bool) -> list[str]:
    """During a run: the process at ABOVE_NORMAL priority and opted out of
    power throttling (EcoQoS); afterwards NORMAL and as Windows decides.
    Returns what was done, in words."""
    done: list[str] = []
    if os.name != 'nt':
        return done
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        proc = k32.GetCurrentProcess()
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        if k32.SetPriorityClass(proc, 0x8000 if on else 0x20):
            done.append('process priority ' + ('ABOVE NORMAL' if on
                                               else 'normal'))

        class PPTS(ctypes.Structure):            # PROCESS_POWER_THROTTLING_STATE
            _fields_ = [('Version', wintypes.ULONG),
                        ('ControlMask', wintypes.ULONG),
                        ('StateMask', wintypes.ULONG)]
        # Execution speed and timer resolution: controlled and off during
        # a run; left to Windows afterwards.
        st = PPTS(1, (0x1 | 0x4) if on else 0, 0)
        k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                              ctypes.c_void_p, wintypes.DWORD]
        if k32.SetProcessInformation(proc, 4, ctypes.byref(st),
                                     ctypes.sizeof(st)):
            done.append('power throttling (EcoQoS) ' + ('OFF' if on else
                                                         'as Windows decides'))
    except Exception:
        pass
    return done


def persist_words() -> str:
    """What is done to keep a run going, for run.log."""
    g = _guard[0]
    parts = ['Windows is kept from sleeping']
    if os.name == 'nt':
        parts.append('an ordinary log off / restart is refused while the run '
                     'goes on (a FORCED one cannot be; the run is then ended '
                     'cleanly and can be carried on at the next start)')
        if g is not None and g.done:
            parts.extend(g.done)
        if g is None or not g.hwnd:
            parts.append('(the session guard window is NOT running: see '
                         'errors.log)')
    return 'keeping the run going: ' + '; '.join(parts)


# ---------------------------------------------------- PPMS Tracker

PPMS_WARNING = ('PPMS Tracker is running: if it logs Windows off when a '
                'booking ends, the run will be ended. Book the instrument to '
                'the end of the run, or set PPMS for this instrument to lock '
                'the screen instead of logging off.')


def ppms_found(processes) -> list[str]:
    """The PPMS clients among ``processes`` ((name, path) pairs or names):
    a name or path containing 'ppms', or 'tracker' with 'stratocore' in
    the path (case ignored)."""
    out = []
    for item in processes or ():
        if isinstance(item, str):
            name, path = item, ''
        else:
            name, path = (list(item) + ['', ''])[:2]
        n, p = (name or '').lower(), (path or '').lower()
        if 'ppms' in n or 'ppms' in p or (
                'tracker' in (n + ' ' + p) and 'stratocore' in p):
            out.append(path or name)
    return sorted(set(out))


def running_processes() -> list[tuple[str, str]]:
    """(name, full path) of the processes running that this account may
    ask about."""
    if os.name != 'nt':
        return []
    out = []
    try:
        import ctypes
        from ctypes import wintypes
        psapi = ctypes.WinDLL('psapi')
        k32 = ctypes.WinDLL('kernel32')
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL,
                                    wintypes.DWORD]
        k32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD)]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        pids = (wintypes.DWORD * 4096)()
        got = wintypes.DWORD(0)
        if not psapi.EnumProcesses(pids, ctypes.sizeof(pids),
                                   ctypes.byref(got)):
            return out
        for pid in pids[:got.value // ctypes.sizeof(wintypes.DWORD)]:
            h = k32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
            if not h:
                continue
            try:
                buf = ctypes.create_unicode_buffer(1024)
                size = wintypes.DWORD(1024)
                if k32.QueryFullProcessImageNameW(h, 0, buf,
                                                  ctypes.byref(size)):
                    out.append((os.path.basename(buf.value), buf.value))
            finally:
                k32.CloseHandle(h)
    except Exception:
        pass
    return out


def ppms_warning() -> tuple[str, list[str]]:
    """(the warning, the PPMS processes found) or ('', [])."""
    found = ppms_found(running_processes())
    return (PPMS_WARNING if found else ''), found


# ---------------------------------------------------- carrying on

RESUMABLE_FORMATS = ('position', 'single')


def resume_plan(started: float, interval_s: float, cycles: int,
                last_started: int, now: float,
                grace_s: float | None = None) -> dict:
    """Which timepoints a run interrupted after starting timepoint
    ``last_started`` (counted from 1) still takes, on its original clock
    (timepoint k is due at ``started + (k - 1) * interval_s``). A
    timepoint already started is never taken again (its files are there).
    One whose time has passed by more than ``grace_s`` (default: a tenth
    of the interval, at least 60 s) is MISSED: it is not taken late (no
    burst of timepoints). Returns {'next' (the first to take, counted from
    1; > cycles when none is left), 'next_at', 'missed' (list), 'left'
    (how many are still taken), 'end_at' (when the last is due)}."""
    interval_s = max(float(interval_s), 0.0)
    cycles = int(cycles)
    first = max(int(last_started), 0) + 1
    if grace_s is None:
        grace_s = max(0.1 * interval_s, 60.0)
    nxt = first
    if interval_s > 0:
        while nxt <= cycles and \
                started + (nxt - 1) * interval_s < now - grace_s:
            nxt += 1
    missed = list(range(first, min(nxt, cycles + 1)))
    left = max(cycles - nxt + 1, 0)
    next_at = (max(started + (nxt - 1) * interval_s, now)
               if left and interval_s > 0 else now)
    end_at = (started + (cycles - 1) * interval_s if interval_s > 0
              else now)
    return {'next': nxt, 'next_at': next_at, 'missed': missed, 'left': left,
            'end_at': end_at}


def run_log_facts(run_dir: str) -> dict:
    """From a run.log: the last timepoint started (or skipped / missed),
    how the run ended (the last RUN ENDED line, '' when none), and when
    it started."""
    import re
    last, how, started = 0, '', None
    try:
        with open(os.path.join(run_dir, 'run.log'), encoding='utf-8',
                  errors='replace') as f:
            for line in f:
                m = re.search(r'timepoint (\d+) (of \d+ starts|SKIPPED|'
                              r'MISSED|CUT SHORT)', line)
                if m:
                    last = max(last, int(m.group(1)))
                m = re.search(r'RUN ENDED: (.*)$', line)
                if m:
                    how = m.group(1).strip()
                if started is None and 'run started' in line:
                    try:
                        started = time.mktime(time.strptime(
                            line[:19], '%Y-%m-%d %H:%M:%S'))
                    except Exception:
                        pass
    except OSError:
        pass
    return {'last_started': last, 'how': how, 'started': started}


def interrupted(how: str, died: bool) -> bool:
    """Did the run end from outside (to be offered to carry on)? ``how``:
    its last RUN ENDED words ('' when it has none); ``died``:
    run_active.json was left. Ended by its time, by Stop, the drive full
    or an error it reported: no. Windows ended the session, or the process
    died without a word: yes."""
    if ended_by_session(how):
        return True
    if not how:
        return bool(died)
    return False


def resume_offer(run_dir: str, now: float | None = None,
                 died: bool = True) -> dict | None:
    """What carrying on the run in ``run_dir`` would do, or None when it
    was not interrupted from outside (:func:`interrupted`) or has no
    ``experiment.json``. The dict has the experiment, the plan
    (:func:`resume_plan`), 'possible' / 'why' (the format cannot be added
    to, or nothing is left) and 'text' for the popup."""
    now = time.time() if now is None else now
    try:
        with open(os.path.join(run_dir, 'experiment.json'),
                  encoding='utf-8') as f:
            exp = json.load(f)
    except Exception:
        return None
    run = exp.get('run') or {}
    facts = run_log_facts(run_dir)
    how = facts['how']
    if not interrupted(how, died):
        return None
    fmt = run.get('save_format') or ''
    try:
        started = time.mktime(time.strptime(run.get('started', ''),
                                            '%Y-%m-%d %H:%M:%S'))
    except Exception:
        started = facts['started']
    if started is None:
        return None
    cycles = int(run.get('timepoints') or exp.get('cycles') or 1)
    interval_s = float(run.get('interval_s') or 0.0)
    plan = resume_plan(started, interval_s, cycles, facts['last_started'],
                       now)
    why = ''
    if fmt not in RESUMABLE_FORMATS:
        why = (f'it was saved as "{fmt}" (one file per well or for the whole '
               f'run, which cannot be added to once closed); only runs saved '
               f'one file per position, or as single images, can be carried '
               f'on')
    elif plan['left'] <= 0:
        why = 'no timepoint of its schedule is left'

    def clock(t):
        return time.strftime('%Y-%m-%d %H:%M', time.localtime(t))
    lines = [f'The run {os.path.basename(run_dir)} '
             + (f'ended: {how}.' if how else 'did not end (LumaViewPro '
                'stopped while it was going on).'),
             f'Started {clock(started)}; {cycles} timepoints every '
             f'{interval_s / 60:g} min; timepoint {facts["last_started"]} was '
             f'the last one started.']
    if why:
        lines.append(f'It cannot be carried on: {why}.')
    else:
        if plan['missed']:
            m = plan['missed']
            lines.append(
                (f'Timepoints {m[0]} to {m[-1]} are' if len(m) > 1 else
                 f'Timepoint {m[0]} is') + ' past their time and are recorded '
                'as MISSED (not taken late).')
        lines.append(f'"Carry on the run" takes timepoints {plan["next"]} to '
                     f'{cycles} ({plan["left"]} left) on the original clock: '
                     f'the next at {clock(plan["next_at"])}, the last at about '
                     f'{clock(plan["end_at"])}; into the same folder (files '
                     f't{plan["next"]:04d} on), with the settings the run was '
                     f'started with.')
    return {'run_dir': run_dir, 'experiment': exp, 'plan': plan,
            'started': started, 'cycles': cycles, 'interval_s': interval_s,
            'save_format': fmt, 'kept_in': run.get('kept_in') or run_dir,
            'how': how, 'possible': not why, 'why': why,
            'text': '\n'.join(lines)}
