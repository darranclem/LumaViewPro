"""run_space.py - the disk space of a protocol run (owner's wish,
2026-12-14).

"I want the imaging to carry on for the length of time i asked for, or
until the drive is full."

A run of 2026-12-11 (72 timepoints, data on a USB drive, written through
the local buffer) stopped after 16 timepoints with "the disk is nearly
full", although the drive had plenty of room: the working copies of the
online processing (``_processing_planes``) were never copied, never
deleted while the run went on, and filled the local disk by about 3 GB a
timepoint. The rules since:

- the ONLY space reason a run stops is the destination (the data
  directory's drive) being full: it cannot take the next timepoint
  (:func:`decide`, 'stop');
- the local disk running low while the destination has room never ends a
  run: the timepoint is skipped (the schedule kept), the online processing
  is switched off, and the run carries on as soon as the copying has made
  room again ('skip'). Nothing is written below :data:`FLOOR_GB` free, so
  Windows itself never runs out;
- the buffer's size is capped by the disk (:func:`buffer_cap`);
- the online processing is switched off when it falls behind or the local
  disk gets low (``proc_off``), never allowed to fill the disk;
- every timepoint, a forecast (:func:`forecast`), and at the start a plan
  (:func:`space_plan`): GB per timepoint, how many more timepoints each
  disk holds, a warning when the destination cannot hold the rest.

When the run is written straight to its data directory (an internal
disk, no buffer), the local disk IS the destination: low there is full,
and the run stops cleanly.

No hardware and no UI in here, apart from :func:`free_gb_within`, which
asks Windows for a drive's free space on a thread of its own so that a
network drive that hangs cannot hold up the caller.
"""

from __future__ import annotations

import math
import os
import shutil
import threading
import time
from dataclasses import dataclass

# Never written below this on the local disk (Windows needs room too).
FLOOR_GB = 2.0
# Kept free on the destination beyond one timepoint.
DEST_RESERVE_GB = 2.0
# The online processing more than this many timepoints behind (planes
# waiting to be used): switched off for the rest of the run.
MAX_BACKLOG_TP = 2.0

PROC_OFF_ADVICE = ('make the stitches afterwards in DATA VIEWER from the '
                   'raw data')


def drive_name(path: str) -> str:
    """'E:' for a path on a drive letter, the share for a UNC path."""
    if not path:
        return '?'
    drive = os.path.splitdrive(os.path.abspath(path))[0]
    return drive or path


def free_gb(path: str) -> float | None:
    """Free space (GB) of the disk ``path`` is on (the nearest folder of it
    that exists), None when it cannot be asked."""
    p = os.path.abspath(path) if path else ''
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    try:
        return shutil.disk_usage(p).free / 2 ** 30
    except Exception:
        return None


def free_gb_within(path: str, timeout_s: float = 5.0) -> float | None:
    """:func:`free_gb`, given up (None) after ``timeout_s``: a network
    drive that does not answer must not hold up a run or the window."""
    out: list = []
    t = threading.Thread(target=lambda: out.append(free_gb(path)),
                         daemon=True, name='free-space')
    t.start()
    t.join(timeout_s)
    return out[0] if out else None


# --------------------------------------------------------------- sizes

def per_timepoint(written_gb: float | None, taken: int,
                  estimate: float | None) -> float:
    """GB a timepoint takes: measured (what the run has written, over the
    timepoints taken) once there is something to measure, else the
    estimate (0 when there is none)."""
    if written_gb is not None and taken >= 1 and written_gb > 0.01:
        return written_gb / taken
    return max(float(estimate or 0.0), 0.0)


def local_reserve(local_tp_gb: float, floor_gb: float = FLOOR_GB) -> float:
    """What the buffer leaves free on the local disk: the floor and the
    room to take one timepoint."""
    return floor_gb + max(local_tp_gb, 0.0)


def buffer_cap(buffer_gb: float, local_free_gb: float | None,
               reserve_gb: float) -> float:
    """The buffer's effective size: the size set, but never more than the
    local disk has free (at the start of the run) less ``reserve_gb``."""
    if local_free_gb is None:
        return float(buffer_gb)
    return max(min(float(buffer_gb), local_free_gb - reserve_gb), 0.0)


def holds(free: float | None, tp_gb: float, reserve_gb: float = 0.0
          ) -> int | None:
    """How many timepoints of ``tp_gb`` fit into ``free`` GB less
    ``reserve_gb``; None when the free space or the size is not known."""
    if free is None or not tp_gb or tp_gb <= 0:
        return None
    return max(int(math.floor((free - reserve_gb) / tp_gb)), 0)


def _clock(t: float) -> str:
    return time.strftime('%Y-%m-%d %H:%M', time.localtime(t))


# ------------------------------------------------------------ decision

@dataclass
class Decision:
    """What a run does at a timepoint: ``action`` 'go', 'skip' (this
    timepoint, the schedule kept) or 'stop' (the destination is full);
    ``proc_off``: switch the online processing off for the rest of the
    run; ``reason``: in words, for run.log and the status line."""
    action: str = 'go'
    proc_off: bool = False
    reason: str = ''
    proc_reason: str = ''


def decide(*, buffered: bool, local_free_gb: float | None,
           dest_free_gb: float | None, tp_gb: float, local_tp_gb: float,
           waiting_gb: float = 0.0, cap_gb: float | None = None,
           deletes: bool = True, proc_on: bool = False,
           proc_backlog_tp: float = 0.0, floor_gb: float = FLOOR_GB,
           dest_reserve_gb: float = DEST_RESERVE_GB,
           max_backlog_tp: float = MAX_BACKLOG_TP, dest_name: str = '',
           local_name: str = '') -> Decision:
    """Go on, skip this timepoint, switch the online processing off, or
    stop because the destination is full, from the free spaces and sizes
    (GB) at the start of a timepoint.

    ``buffered``: written to a local buffer and copied to the destination
    (``dest_free_gb``: its free space, None when it is not answering,
    which is NOT full); else written straight there (the local disk is the
    destination, ``dest_free_gb`` is ignored). ``tp_gb``: what a timepoint
    leaves on the destination; ``local_tp_gb``: what it needs on the local
    disk while it is taken (with the working copies of the processing).
    ``waiting_gb``: in the buffer, not yet copied; ``cap_gb``: the
    buffer's effective size (:func:`buffer_cap`); ``deletes``: local
    images are deleted once copied (else the buffer never empties)."""
    tp_gb = max(float(tp_gb or 0.0), 0.0)
    local_tp_gb = max(float(local_tp_gb or 0.0), tp_gb)
    dest = dest_name or 'the data directory'
    local = local_name or 'the local disk'
    d = Decision()

    def proc_check(why: str = '') -> None:
        if not proc_on:
            return
        if why:
            d.proc_off, d.proc_reason = True, why
        elif proc_backlog_tp > max_backlog_tp:
            d.proc_off = True
            d.proc_reason = (f'it is {proc_backlog_tp:.1f} timepoints behind '
                             f'(more than {max_backlog_tp:g})')
        elif local_free_gb is not None and \
                local_free_gb < floor_gb + 2 * local_tp_gb:
            d.proc_off = True
            d.proc_reason = (f'{local} has {local_free_gb:.1f} GB free, under '
                             f'{floor_gb + 2 * local_tp_gb:.1f} GB (two '
                             f'timepoints and {floor_gb:g} GB for Windows)')

    if not buffered:
        if local_free_gb is not None and local_free_gb < tp_gb + floor_gb:
            d.action = 'stop'
            d.reason = (f'the drive {dest} is full: {local_free_gb:.1f} GB '
                        f'free, a timepoint needs about {tp_gb:.1f} GB and '
                        f'{floor_gb:g} GB stay free for Windows')
            return d
        proc_check()
        return d

    if dest_free_gb is not None and \
            dest_free_gb - waiting_gb < tp_gb + dest_reserve_gb:
        d.action = 'stop'
        d.reason = (f'the drive {dest} is full: {dest_free_gb:.1f} GB free, '
                    f'{waiting_gb:.1f} GB still to be copied there, a '
                    f'timepoint needs about {tp_gb:.1f} GB (and '
                    f'{dest_reserve_gb:g} GB are kept free)')
        return d
    if local_free_gb is not None and local_free_gb < local_tp_gb + floor_gb:
        d.action = 'skip'
        d.reason = (f'{local} has {local_free_gb:.1f} GB free and a timepoint '
                    f'needs about {local_tp_gb:.1f} GB there ({floor_gb:g} GB '
                    f'stay free for Windows): this timepoint is skipped; the '
                    f'run goes on when '
                    + (f'the copying to {dest} has made room'
                       if deletes else
                       'room is made (local images are KEPT after copying: '
                       'delete some, or turn deleting on)'))
        proc_check(f'{local} is low ({local_free_gb:.1f} GB free)')
        return d
    if deletes and cap_gb is not None and waiting_gb >= cap_gb:
        d.action = 'skip'
        d.reason = (f'{waiting_gb:.0f} GB are waiting in the local buffer to '
                    f'be copied to {dest} (the buffer holds {cap_gb:.0f} GB): '
                    f'this timepoint is skipped; the run goes on when the '
                    f'drive takes the images')
        proc_check()
        return d
    proc_check()
    return d


def proc_off_text(reason: str) -> str:
    return (f'online stitching / compositing stopped to keep the run going '
            f'({reason}): {PROC_OFF_ADVICE}')


# ------------------------------------------------------------ forecast

def forecast(*, tp_gb: float, left: int, local_free_gb: float | None,
             dest_free_gb: float | None, buffered: bool,
             waiting_gb: float = 0.0, local_tp_gb: float = 0.0,
             cap_gb: float | None = None, interval_s: float = 0.0,
             now: float | None = None, measured_over: int = 0,
             floor_gb: float = FLOOR_GB,
             dest_reserve_gb: float = DEST_RESERVE_GB,
             dest_name: str = '', local_name: str = '') -> dict:
    """The space line of a timepoint (``left``: timepoints still to take,
    this one included). Returns {'line', 'warning' ('' when the
    destination holds the rest), 'dest_holds', 'local_holds'}."""
    now = time.time() if now is None else now
    dest = dest_name or 'the data directory'
    local = local_name or 'the local disk'
    local_tp_gb = max(local_tp_gb, tp_gb)
    how = (f'measured over {measured_over} timepoints' if measured_over
           else 'estimated')
    parts = [f'space: about {tp_gb:.1f} GB per timepoint ({how})']
    if buffered:
        room = None if local_free_gb is None else local_free_gb - floor_gb
        if room is not None and cap_gb is not None:
            room = min(room, max(cap_gb - waiting_gb, 0.0))
        local_holds = holds(room, local_tp_gb)
        parts.append(
            f'{local} ' + (f'{local_free_gb:.1f} GB free' if local_free_gb
                           is not None else 'free space unknown')
            + (f' (the buffer holds {local_holds} timepoints while the drive '
               f'is away)' if local_holds is not None else ''))
        dest_holds = holds(None if dest_free_gb is None
                           else dest_free_gb - waiting_gb, tp_gb,
                           dest_reserve_gb)
        parts.append(
            f'{dest} ' + (f'{dest_free_gb:.1f} GB free, {waiting_gb:.1f} GB '
                          f'still to copy' if dest_free_gb is not None else
                          'NOT ANSWERING (free space unknown)')
            + (f' (holds {dest_holds} of the {left} timepoints left)'
               if dest_holds is not None else ''))
    else:
        dest_holds = holds(local_free_gb, tp_gb, floor_gb)
        local_holds = dest_holds
        parts.append(
            f'{dest} ' + (f'{local_free_gb:.1f} GB free' if local_free_gb
                          is not None else 'free space unknown')
            + (f' (holds {dest_holds} of the {left} timepoints left)'
               if dest_holds is not None else ''))
    warning = ''
    if dest_holds is not None and dest_holds < left:
        warning = (f'the drive {dest} holds about {dest_holds} of the {left} '
                   f'timepoints left: the run will stop when it is full')
        if interval_s > 0:
            warning += f', at about {_clock(now + dest_holds * interval_s)}'
    return {'line': '; '.join(parts), 'warning': warning,
            'dest_holds': dest_holds, 'local_holds': local_holds}


def space_plan(*, timepoints: int, tp_gb: float, local_tp_gb: float,
               local_free_gb: float | None, dest_free_gb: float | None,
               buffered: bool, buffer_gb: float = 0.0, deletes: bool = True,
               interval_s: float = 0.0, start: float | None = None,
               floor_gb: float = FLOOR_GB,
               dest_reserve_gb: float = DEST_RESERVE_GB,
               dest_name: str = '', local_name: str = '') -> dict:
    """The space of a whole run, before it starts. Returns {'lines' (for
    run.log), 'warning' ('' when the destination holds the whole run;
    for the status line and the pre-run review), 'cap_gb' (the buffer's
    effective size, None without a buffer), 'need_gb', 'dest_holds'}."""
    start = time.time() if start is None else start
    dest = dest_name or 'the data directory'
    local = local_name or 'the local disk'
    local_tp_gb = max(local_tp_gb, tp_gb)
    need = tp_gb * timepoints
    lines = [f'space plan: about {tp_gb:.1f} GB per timepoint, about '
             f'{need:.0f} GB for the {timepoints} timepoints'
             + (f' (about {local_tp_gb:.1f} GB per timepoint on {local} '
                f'while it is taken, with the working copies of the online '
                f'processing)' if buffered and local_tp_gb > tp_gb + 0.05
                else '')]
    cap = None
    if buffered:
        reserve = local_reserve(local_tp_gb, floor_gb)
        cap = buffer_cap(buffer_gb, local_free_gb, reserve)
        if local_free_gb is None:
            lines.append(f'local buffer on {local}: free space unknown; up '
                         f'to {buffer_gb:g} GB may wait to be copied')
        else:
            lines.append(
                f'local buffer on {local}: {local_free_gb:.1f} GB free; up to '
                f'{cap:.0f} GB may wait to be copied'
                + (f' (setting {buffer_gb:g} GB, capped by the disk: '
                   f'{local_free_gb:.0f} GB free less {reserve:.1f} GB kept)'
                   if cap < buffer_gb else f' (setting {buffer_gb:g} GB)')
                + ('' if deletes else '; local images are KEPT after copying'))
        dest_holds = holds(dest_free_gb, tp_gb, dest_reserve_gb)
    else:
        dest_holds = holds(local_free_gb, tp_gb, floor_gb)
        dest_free_gb = local_free_gb
    warning = ''
    if dest_free_gb is None:
        lines.append(f'drive {dest}: free space unknown (not answering)')
    elif dest_holds is not None and dest_holds < timepoints:
        warning = (f'the drive {dest} has {dest_free_gb:.0f} GB free and '
                   f'holds about {dest_holds} of the {timepoints} timepoints '
                   f'(about {need:.0f} GB): the run will stop when it is full'
                   + (f', at about {_clock(start + dest_holds * interval_s)}'
                      if interval_s > 0 else ''))
        lines.append('WARNING: ' + warning)
    else:
        lines.append(f'drive {dest}: {dest_free_gb:.0f} GB free: holds the '
                     f'whole run')
    return {'lines': lines, 'warning': warning, 'cap_gb': cap,
            'need_gb': need, 'dest_holds': dest_holds}
