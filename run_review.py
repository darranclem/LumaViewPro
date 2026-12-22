"""run_review.py - the settings of a run looked at and confirmed before it
starts (owner's wish, 2026-12-14).

"When we start acquisition, the auto gain and exposure needs to
automatically switch off. We need to keep this stable through the
experiment ... the software starts the scan in a preview mode so that the
user can see what the current settings are and gives them a splash screen
to ok the settings per channel before final launch."

This module is the part without Kivy or hardware: which colours a run
takes (and so are reviewed), what a live frame says about a colour's
settings (maximum, mean, saturated pixels, the warnings), and the review
itself as a small state machine (OK / Back / Cancel, one colour at a
time). ``run_review_ui.RunReviewMixin`` shows it in the window.
"""

from __future__ import annotations

import time

import numpy as np

# More than this share of the pixels at the camera's top: a warning.
SATURATED_WARN_PCT = 0.1
# The brightest pixel under this share of the camera's range: a warning.
DIM_WARN_FRACTION = 0.05
# The live frame is measured this often while a colour is reviewed.
MEASURE_EVERY_S = 0.5

KIND_WORDS = {'protocol': 'Protocol run', 'start': 'Start'}


# ------------------------------------------------------- what is reviewed

def colours_for_protocol(channels, autofocus: bool,
                         af_channel: str = 'AF') -> list[str]:
    """The channels a protocol run lights, in the order of a timepoint:
    the Autofocus channel first when the protocol autofocuses (it has its
    own light, exposure, gain and binning), then the imaged colours."""
    out = [af_channel] if autofocus else []
    for ch in channels:
        if ch not in out:
            out.append(ch)
    return out


def colours_for_start(channels) -> list[str]:
    """The colours a Start (multidimensional acquisition) takes."""
    out: list[str] = []
    for ch in channels:
        if ch not in out:
            out.append(ch)
    return out


def settings_of(channel: str, cs, light: str | None = None,
                binning: int | None = None) -> dict:
    """What a channel is taken with: the values the run will use.
    ``cs``: its ChannelSettings; ``light``: the LED it is lit with (the
    Autofocus channel borrows one); ``binning``: the binning it is taken
    with (the imaged colours share one)."""
    return {
        'light': light or channel,
        'exposure_ms': float(getattr(cs, 'exposure_ms', 0.0)),
        'gain_db': float(getattr(cs, 'gain_db', 0.0)),
        'led_ma': int(getattr(cs, 'led_power', 0)),
        'binning': int(binning if binning is not None
                       else getattr(cs, 'binning', 1) or 1),
    }


def settings_line(channel: str, s: dict) -> str:
    b = s['binning']
    return (f'{channel}   |   light {s["light"]}   |   exposure '
            f'{s["exposure_ms"]:g} ms   |   gain {s["gain_db"]:g} dB   |   '
            f'LED {s["led_ma"]} mA   |   binning {b}x{b}')


# ------------------------------------------------ what the live frame says

def measure(frame, top: int) -> dict | None:
    """Maximum, mean and the share of pixels at the camera's top
    (``top``: acquisition.saturation_level) of a frame as the camera gave
    it; None without a frame."""
    if frame is None or getattr(frame, 'size', 0) == 0:
        return None
    top = max(int(top), 1)
    return {
        'max': float(np.max(frame)),
        'mean': float(np.mean(frame)),
        'saturated_pct': float(np.count_nonzero(frame >= top)) * 100.0
        / frame.size,
        'top': top,
    }


def measure_line(m: dict | None) -> str:
    if m is None:
        return 'No image from the camera yet'
    return (f'maximum {m["max"]:.0f} of {m["top"]}   |   mean '
            f'{m["mean"]:.1f}   |   saturated {m["saturated_pct"]:.2f} % '
            f'of the pixels')


def warnings(m: dict | None, extend: float = 1.0) -> list[str]:
    """Plain warnings about a measured frame: too many pixels at the top,
    or hardly any signal. ``extend``: how much longer the longest exposure
    of an extended-dynamic-range bracket is than the one shown (it is the
    shortest), so a dim shortest exposure is not called too dark."""
    if m is None:
        return []
    out = []
    if m['saturated_pct'] > SATURATED_WARN_PCT:
        out.append(
            f'SATURATED: {m["saturated_pct"]:.2f} % of the pixels are at '
            f'the camera\'s maximum (more than {SATURATED_WARN_PCT:g} %) - '
            f'lower the exposure, the gain or the LED current')
    if m['max'] * max(float(extend), 1.0) < DIM_WARN_FRACTION * m['top']:
        out.append(
            f'VERY DARK: the brightest pixel is {m["max"]:.0f} of '
            f'{m["top"]} (under {DIM_WARN_FRACTION * 100:g} % of the '
            f'range) - raise the exposure, the gain or the LED current, or '
            f'check the focus and the sample')
    return out


def auto_state_text(state: dict | None, ok: bool) -> str:
    """The camera's own automatic gain / exposure in words, for the status
    line and the run log."""
    said = ', '.join(f'{k} {v}' for k, v in sorted((state or {}).items()))
    if ok:
        return ('camera automatic gain / exposure OFF'
                + (f' ({said})' if said else
                   ' (the camera has no such switches, or is not connected)'))
    return ('CAMERA AUTOMATIC GAIN / EXPOSURE COULD NOT BE SWITCHED OFF'
            + (f' ({said})' if said else ''))


# --------------------------------------------------------------- the review

def _stamp(t: float) -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t))


def _same(a: dict, b: dict) -> bool:
    return (a.get('light') == b.get('light')
            and abs(a.get('exposure_ms', 0.0) - b.get('exposure_ms', 0.0)) < 1e-9
            and abs(a.get('gain_db', 0.0) - b.get('gain_db', 0.0)) < 1e-9
            and a.get('led_ma') == b.get('led_ma')
            and a.get('binning') == b.get('binning'))


class Review:
    """The colours of a run gone through one at a time. ``state`` is
    'reviewing' until every colour was confirmed ('confirmed') or the
    review was cancelled ('cancelled')."""

    def __init__(self, kind: str, colours, now=time.time):
        self.kind = kind
        self.colours = list(colours)
        if not self.colours:
            raise ValueError('nothing to review')
        self.index = 0
        self.state = 'reviewing'
        self.confirmed: dict[str, dict] = {}
        self.confirmed_at: float | None = None
        self._now = now

    @property
    def current(self) -> str:
        return self.colours[self.index]

    @property
    def last(self) -> bool:
        """Confirming the colour shown completes the review."""
        return all(c in self.confirmed for c in self.colours
                   if c != self.current)

    @property
    def can_back(self) -> bool:
        return self.state == 'reviewing' and self.index > 0

    @property
    def ok_label(self) -> str:
        return 'OK, start the run' if self.last else 'OK, next colour'

    @property
    def title(self) -> str:
        return (f'CHECK THE SETTINGS BEFORE THE RUN   |   '
                f'{self.index + 1} of {len(self.colours)}: {self.current}')

    def confirm(self, settings: dict, measured: dict | None = None) -> str:
        """The colour shown is OK with ``settings`` (settings_of) as
        measured. Returns 'next' (the next colour is shown now) or 'done'
        (every colour is confirmed: the run may start)."""
        if self.state != 'reviewing':
            return self.state
        entry = dict(settings)
        entry['confirmed_at'] = _stamp(self._now())
        if measured is not None:
            entry['max'] = measured['max']
            entry['mean'] = round(measured['mean'], 2)
            entry['saturated_pct'] = round(measured['saturated_pct'], 3)
            entry['camera_top'] = measured['top']
            entry['warnings'] = warnings(measured)
        self.confirmed[self.current] = entry
        left = [i for i, c in enumerate(self.colours)
                if c not in self.confirmed]
        if not left:
            self.state = 'confirmed'
            self.confirmed_at = self._now()
            return 'done'
        # The next colour not yet confirmed (after this one, if any).
        self.index = next((i for i in left if i > self.index), left[0])
        return 'next'

    def back(self) -> bool:
        """To the colour before; it has to be confirmed again. False at
        the first colour."""
        if not self.can_back:
            return False
        self.index -= 1
        self.confirmed.pop(self.current, None)
        return True

    def cancel(self) -> None:
        self.state = 'cancelled'
        self.confirmed.clear()
        self.confirmed_at = None

    def changed(self, settings_now: dict) -> list[str]:
        """Colours whose settings are no longer the ones confirmed
        ({colour: settings_of} as they are now)."""
        return [c for c in self.colours
                if c in self.confirmed and c in settings_now
                and not _same(self.confirmed[c], settings_now[c])]

    def revisit(self, colour: str) -> None:
        """A confirmed colour was changed afterwards: it is shown and has
        to be confirmed again."""
        self.confirmed.pop(colour, None)
        self.index = self.colours.index(colour)
        self.state = 'reviewing'
        self.confirmed_at = None

    def record(self) -> dict:
        """For the run's files: that the settings were looked at and
        confirmed, when, and what they were."""
        if self.state != 'confirmed':
            return not_reviewed('the review was not completed')
        return {
            'reviewed': True,
            'confirmed_at': _stamp(self.confirmed_at),
            'kind': self.kind,
            'order': list(self.colours),
            'colours': {c: dict(self.confirmed[c]) for c in self.colours},
        }


def not_reviewed(why: str = 'started from code without the review') -> dict:
    return {'reviewed': False, 'why': why}


def log_lines(record: dict | None) -> list[str]:
    """The record in lines for run.log."""
    if not record or not record.get('reviewed'):
        return ['settings NOT reviewed before the run: '
                + (record or {}).get('why', 'no review')]
    out = [f'settings reviewed and confirmed by the user at '
           f'{record["confirmed_at"]}:']
    for c in record.get('order', []):
        s = record['colours'][c]
        line = '  ' + settings_line(c, s)
        if 'max' in s:
            line += (f'   |   maximum {s["max"]:.0f} of {s["camera_top"]}, '
                     f'mean {s["mean"]:.1f}, saturated '
                     f'{s["saturated_pct"]:.2f} %')
        out.append(line)
        out.extend(f'    confirmed with the warning: {w}'
                   for w in s.get('warnings', []))
    return out
