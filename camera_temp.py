"""The camera's temperature: kept in a run, a pause when it is too hot, and
how the response moved with it (owner's wish, 2026-12-22). Pure (NumPy;
OpenCV only to draw the plot).

* ``Guard``: a protocol run checks the camera at the start of every
  timepoint. At ``pause_c`` or more (or when the camera itself says
  Critical / Error: Basler's dart cameras stop taking images when they
  overheat) the timepoint is HELD, light off and the camera slowed to
  ``IDLE_FPS``, until it is down to ``resume_c`` (a lower limit, so it does
  not stop and start around one value). Never a pause for a temperature
  that cannot be read.
* ``RunRecord``: ``temperature.csv`` in the run folder, one row per
  timepoint and per pause / resume (time since the run started, every
  sensor, the camera's state).
* ``fit`` / ``analyse``: how a quantity (each colour's dark level and its
  brightness, relative to each tile's own first timepoint) changed with
  the temperature: slope per degree, in % per degree, correlation, the
  range seen; ``verdict`` in words, ``plot`` as a picture.
"""
from __future__ import annotations

import csv
import math
import os
import time

import numpy as np

PAUSE_C = 70.0          # default: a timepoint is held at this or more
RESUME_C = 65.0         # ... until the camera is down to this
IDLE_FPS = 2.0          # the camera's frame rate while nothing is taken
CHECK_S = 10.0          # how often a held run reads the temperature
MAX_PAUSE_S = 2 * 3600  # a pause longer than this: the run goes on, with a warning
HOT_STATES = ('critical', 'error')
CSV_NAME = 'temperature.csv'
# The sensors in the order one of them is taken as "the" temperature.
PREFERRED = ('Sensor', 'SensorBoard', 'Coreboard', 'CoreBoard', 'FpgaCore',
             'Framegrabber', 'Camera')
# A response moving less than this per degree is called steady.
STEADY_PCT_PER_C = 0.05


def main_sensor(temps: dict) -> str | None:
    """The sensor whose reading stands for the camera (the image sensor
    when there is one)."""
    if not temps:
        return None
    for name in PREFERRED:
        if name in temps:
            return name
    return sorted(temps)[0]


def main_temp(temps: dict) -> float | None:
    name = main_sensor(temps or {})
    if name is None:
        return None
    try:
        v = float(temps[name])
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def hot_state(state) -> bool:
    return str(state or '').strip().lower() in HOT_STATES


def limits(pause_c, resume_c) -> tuple[float, float]:
    """(pause, resume) made sensible: 30 - 90 C, resume at least 2 C under."""
    try:
        p = float(pause_c)
    except (TypeError, ValueError):
        p = PAUSE_C
    p = min(max(p, 30.0), 90.0)
    try:
        r = float(resume_c)
    except (TypeError, ValueError):
        r = p - 5.0
    r = min(max(r, 20.0), p - 2.0)
    return round(p, 1), round(r, 1)


class Guard:
    """Too hot to go on, and cool enough to carry on (with hysteresis)."""

    def __init__(self, pause_c: float = PAUSE_C, resume_c: float = RESUME_C,
                 on: bool = True):
        self.pause_c, self.resume_c = limits(pause_c, resume_c)
        self.on = bool(on)

    def too_hot(self, temp_c, state=None) -> str:
        """Why a timepoint must wait ('' when it may go)."""
        if not self.on:
            return ''
        if hot_state(state):
            return f'the camera reports its temperature as {state}'
        if temp_c is not None and temp_c >= self.pause_c:
            return f'the camera is at {temp_c:.1f} C (limit {self.pause_c:g} C)'
        return ''

    def cool_enough(self, temp_c, state=None) -> bool:
        if hot_state(state):
            return False
        if temp_c is None:
            return True          # (cannot be read: never held for that)
        return temp_c <= self.resume_c

    def describe(self) -> str:
        if not self.on:
            return 'off'
        return (f'a timepoint waits at {self.pause_c:g} C or more (or when the camera '
                f'reports Critical), until the camera is down to {self.resume_c:g} C')


def text(temps: dict, state=None) -> str:
    """'52.3 C (Sensor; Coreboard 55.0 C), state Ok' or 'not readable'."""
    if not temps:
        return 'temperature not readable' + (f', state {state}' if state else '')
    name = main_sensor(temps)
    rest = '; '.join(f'{k} {float(v):.1f} C' for k, v in sorted(temps.items()) if k != name)
    out = f'{float(temps[name]):.1f} C ({name}' + (f'; {rest}' if rest else '') + ')'
    if state:
        out += f', state {state}'
    return out


class RunRecord:
    """``temperature.csv`` of one run: appended a row at a time (each row
    flushed, so a run that dies keeps what it had)."""

    FIELDS = ('time_s', 'clock', 'timepoint', 'event', 'temp_c', 'sensor', 'state',
              'all_sensors')

    def __init__(self, folder: str, t_run: float | None = None):
        self.path = os.path.join(folder, CSV_NAME)
        self.t_run = time.time() if t_run is None else float(t_run)
        new = not os.path.exists(self.path)
        os.makedirs(folder, exist_ok=True)
        self._f = open(self.path, 'a', newline='', encoding='utf-8')
        self._w = csv.writer(self._f)
        if new:
            self._w.writerow(self.FIELDS)
            self._f.flush()

    def add(self, timepoint, event: str, temps: dict, state=None, when=None) -> None:
        when = time.time() if when is None else float(when)
        t = main_temp(temps)
        self._w.writerow([f'{when - self.t_run:.1f}',
                          time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(when)),
                          '' if timepoint is None else int(timepoint), event,
                          '' if t is None else f'{t:.2f}', main_sensor(temps) or '',
                          state or '',
                          ' '.join(f'{k}={float(v):.2f}' for k, v in sorted((temps or {}).items()))])
        self._f.flush()

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


def read_record(folder: str) -> list[dict]:
    """The rows of a run's ``temperature.csv`` ([] when there is none)."""
    path = os.path.join(folder, CSV_NAME)
    if not os.path.exists(path):
        return []
    out = []
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            try:
                row['time_s'] = float(row.get('time_s') or 'nan')
                row['temp_c'] = float(row['temp_c']) if row.get('temp_c') else None
                row['timepoint'] = int(row['timepoint']) if row.get('timepoint') else None
            except ValueError:
                continue
            out.append(row)
    return out


def timepoint_temps(rows) -> dict:
    """{timepoint (from 1): temperature} at the moment each timepoint
    started (its 'timepoint' row; the last 'resume' row when it waited)."""
    out = {}
    for r in rows:
        if r.get('timepoint') and r.get('temp_c') is not None and \
                r.get('event') in ('timepoint', 'resume'):
            out[r['timepoint']] = r['temp_c']
    return out


def pauses(rows) -> list[dict]:
    """[{timepoint, from_c, to_c, seconds}] of every pause in a run."""
    out, start = [], None
    for r in rows:
        if r.get('event') == 'pause':
            start = r
        elif r.get('event') == 'resume' and start is not None:
            out.append({'timepoint': start.get('timepoint'), 'from_c': start.get('temp_c'),
                        'to_c': r.get('temp_c'),
                        'seconds': float(r['time_s']) - float(start['time_s'])})
            start = None
    return out


def fit(temps, values) -> dict | None:
    """A straight line through (temperature, value): {'n', 'slope' (per C),
    'pct_per_c' (relative to the mean value), 'r', 't_min', 't_max',
    'span_pct' (how far the line moves over the range seen, %),
    'intercept'}; None with fewer than 3 points or no spread in temperature."""
    t = np.asarray(temps, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(v)
    t, v = t[ok], v[ok]
    if t.size < 3 or float(np.ptp(t)) < 0.2:
        return None
    slope, icpt = np.polyfit(t, v, 1)
    r = float(np.corrcoef(t, v)[0, 1]) if float(np.std(v)) > 0 else 0.0
    mean = float(np.mean(v))
    pct = 100.0 * float(slope) / mean if mean else float('nan')
    return {'n': int(t.size), 'slope': float(slope), 'intercept': float(icpt),
            'pct_per_c': pct, 'r': r, 't_min': float(t.min()), 't_max': float(t.max()),
            'span_pct': pct * float(np.ptp(t))}


def verdict(name: str, f: dict | None) -> str:
    if f is None:
        return f'{name}: too few timepoints with different temperatures to tell'
    steady = abs(f['pct_per_c']) < STEADY_PCT_PER_C or abs(f['r']) < 0.3
    how = 'steady' if steady else ('rises' if f['slope'] > 0 else 'falls')
    return (f"{name}: {how}, {f['pct_per_c']:+.2f} % per C (r = {f['r']:.2f}), "
            f"{f['span_pct']:+.1f} % over {f['t_min']:.1f} - {f['t_max']:.1f} C, "
            f"{f['n']} timepoints")


def analyse(series: dict) -> dict:
    """``series``: {name: [(temperature, value), ...]} (e.g. 'BF brightness',
    'BF dark level'). Returns {name: fit or None} and 'lines' (``verdict``)."""
    fits, lines = {}, []
    for name, pts in series.items():
        pts = [(a, b) for a, b in pts if a is not None and b is not None]
        f = fit([a for a, _ in pts], [b for _, b in pts]) if pts else None
        fits[name] = f
        lines.append(verdict(name, f))
    return {'fits': fits, 'lines': lines}


def plot(series: dict, size=(900, 520), title: str = '') -> np.ndarray:
    """Every series as dots against the temperature, each relative to its
    own mean (%), with its line: an RGB picture (white background)."""
    import cv2
    w, h = size
    img = np.full((h, w, 3), 255, np.uint8)
    pts = {k: [(a, b) for a, b in v if a is not None and b is not None and math.isfinite(b)]
           for k, v in series.items()}
    pts = {k: v for k, v in pts.items() if v}
    left, right, top, bottom = 70, 20, 40 if title else 20, 50
    if title:
        cv2.putText(img, title, (left, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1,
                    cv2.LINE_AA)
    if not pts:
        cv2.putText(img, 'no temperatures recorded', (left, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 90, 90), 1, cv2.LINE_AA)
        return img
    rel = {}
    for k, v in pts.items():
        m = float(np.mean([b for _, b in v])) or 1.0
        rel[k] = [(a, 100.0 * (b / m - 1.0)) for a, b in v]
    ts = [a for v in rel.values() for a, _ in v]
    ys = [b for v in rel.values() for _, b in v]
    t0, t1 = min(ts), max(ts)
    if t1 - t0 < 1.0:
        t0, t1 = t0 - 0.5, t1 + 0.5
    y0, y1 = min(min(ys), -1.0), max(max(ys), 1.0)
    pad = 0.08 * (y1 - y0)
    y0, y1 = y0 - pad, y1 + pad

    def X(t):
        return int(left + (t - t0) / (t1 - t0) * (w - left - right))

    def Y(y):
        return int(h - bottom - (y - y0) / (y1 - y0) * (h - top - bottom))
    cv2.rectangle(img, (left, top), (w - right, h - bottom), (0, 0, 0), 1)
    cv2.line(img, (left, Y(0)), (w - right, Y(0)), (200, 200, 200), 1)
    for k in range(6):
        t = t0 + (t1 - t0) * k / 5
        cv2.putText(img, f'{t:.1f}', (X(t) - 16, h - bottom + 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 0, 0), 1, cv2.LINE_AA)
        y = y0 + (y1 - y0) * k / 5
        cv2.putText(img, f'{y:+.1f}%', (4, Y(y) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, 'camera temperature (C)', (w // 2 - 90, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    palette = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189),
               (255, 127, 14), (23, 190, 207), (140, 86, 75), (127, 127, 127)]
    for i, (k, v) in enumerate(rel.items()):
        c = palette[i % len(palette)]
        for a, b in v:
            cv2.circle(img, (X(a), Y(b)), 3, c, -1, cv2.LINE_AA)
        f = fit([a for a, _ in v], [b for _, b in v])
        if f is not None:
            cv2.line(img, (X(t0), Y(f['intercept'] + f['slope'] * t0)),
                     (X(t1), Y(f['intercept'] + f['slope'] * t1)), c, 2, cv2.LINE_AA)
        cv2.putText(img, k, (left + 10, top + 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    c, 1, cv2.LINE_AA)
    return img


def wait_until_cool(read, guard: Guard, cancel=None, report=None,
                    check_s: float = CHECK_S, max_s: float = MAX_PAUSE_S,
                    clock=time.time, sleep=None) -> dict:
    """Wait while the camera is too hot: ``read()`` -> (temps, state) every
    ``check_s`` until ``guard.cool_enough``, ``cancel`` (an Event) is set, or
    ``max_s`` has passed. ``report(temp_c, state, waited_s)`` is called at
    every reading that is still too hot. Returns {'how': 'cool' | 'stopped' |
    'gave up', 'waited_s', 'temps', 'state'}."""
    t0 = clock()
    temps, state = {}, None
    while True:
        if cancel is not None and cancel.is_set():
            how = 'stopped'
            break
        try:
            temps, state = read()
        except Exception:
            temps, state = {}, None
        t = main_temp(temps)
        if guard.cool_enough(t, state):
            how = 'cool'
            break
        waited = clock() - t0
        if waited > max_s:
            how = 'gave up'
            break
        if report is not None:
            report(t, state, waited)
        if sleep is not None:
            sleep(check_s)
        elif cancel is not None:
            cancel.wait(check_s)
        else:
            time.sleep(check_s)
    return {'how': how, 'waited_s': clock() - t0, 'temps': temps, 'state': state}
