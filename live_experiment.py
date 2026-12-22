"""Timed experiments at one place: FRAP, photoactivation, optogenetics.

An experiment is a list of PHASES run one after the other on a common
clock, and the list can be repeated:

- ``image``: frames of one or more colours, a set time from the START of
  one round of colours to the START of the next (0: as fast as the camera
  gives them), ending after a number of rounds and/or a duration. The
  camera may read the whole frame, the drawn region of interest or a strip
  of lines across the middle (fewer lines: more frames a second).
- ``stimulus``: one light at a set current, on for a set time, as one
  pulse or a train of pulses with a gap between them (bleaching,
  activation). No frames are taken. A colour's light is the LED that
  excites its dye (GREEN: the blue ~470 nm LED that excites GFP and drives
  channelrhodopsin). The Lumascope lights the whole field:
  the stimulus reaches everything the objective sees, not a spot in it.
- ``wait``: lights off, no frames, for a set time.

Typical FRAP: image (pre-bleach) -> stimulus (bleach) -> image fast ->
image slower -> image slow; repeated if wished.

The light: a single colour imaged with less than ``LIT_BELOW_S`` from the
start of one frame to the next is lit throughout its phase and every frame
the camera gives is used; otherwise the light is on for each frame only, so
that slow imaging (a pre-bleach baseline, a slow recovery) bleaches as
little as it can. Several colours are switched in turn,
and the light is off between rounds unless the rounds follow on.

:func:`run` is the timing loop. It does no hardware and no files itself:
it is given an ``ops`` object (see :class:`Ops`) that does them, so that
it is tested with a fake one. The times it hands out are seconds after the
start of the experiment, the same clock for every phase and repeat, plus
the time since the end of the last stimulus of the repeat (the time axis of
a recovery curve).

No UI and no hardware in here.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

from fast_timelapse import record

PHASE_KINDS = ('image', 'stimulus', 'wait')
AREAS = ('full', 'region', 'lines')
COLOURS = ('BF', 'PC', 'DF', 'BLUE', 'GREEN', 'RED')
MAX_CURRENT_MA = 1000
# Below this time from the start of one frame to the next, the light stays
# on through an imaging phase of one colour.
LIT_BELOW_S = 0.5
FORMAT = 1


@dataclass
class Phase:
    kind: str = 'image'
    name: str = ''
    # image
    channels: list = field(default_factory=lambda: ['GREEN'])
    interval_s: float = 0.0     # start to start; 0 = full speed
    frames: int = 0             # rounds of colours; 0 = not by number
    duration_s: float = 0.0     # image and wait; 0 = not by time
    area: str = 'full'          # 'full', 'region', 'lines'
    lines: int = 0
    # stimulus
    light: str = 'BLUE'
    current_ma: int = 1000
    on_s: float = 1.0
    pulses: int = 1
    off_s: float = 0.0          # gap between pulses

    def title(self) -> str:
        return self.name or {'image': 'Imaging', 'stimulus': 'Stimulus',
                             'wait': 'Wait'}.get(self.kind, self.kind)


@dataclass
class Design:
    name: str = 'live experiment'
    phases: list = field(default_factory=list)
    repeats: int = 1            # 0 = until Stop
    repeat_every_s: float = 0.0 # start to start; 0 = straight on
    af_each_repeat: bool = False


# ------------------------------------------------------------ to and from

def to_dict(design: Design) -> dict:
    d = asdict(design)
    d['lumaviewpro_live_experiment'] = FORMAT
    return d


def _num(v, kind, default):
    try:
        return kind(v)
    except (TypeError, ValueError):
        return default


def phase_from_dict(d: dict) -> Phase:
    p = Phase()
    d = dict(d or {})
    p.kind = d.get('kind') if d.get('kind') in PHASE_KINDS else 'image'
    p.name = str(d.get('name') or '')
    chans = d.get('channels')
    if isinstance(chans, (list, tuple)):
        p.channels = [c for c in chans if c in COLOURS]
    p.interval_s = max(_num(d.get('interval_s'), float, 0.0), 0.0)
    p.frames = max(_num(d.get('frames'), int, 0), 0)
    p.duration_s = max(_num(d.get('duration_s'), float, 0.0), 0.0)
    p.area = d.get('area') if d.get('area') in AREAS else 'full'
    p.lines = max(_num(d.get('lines'), int, 0), 0)
    p.light = d.get('light') if d.get('light') in COLOURS else 'BLUE'
    p.current_ma = min(max(_num(d.get('current_ma'), int, 0), 0),
                       MAX_CURRENT_MA)
    p.on_s = max(_num(d.get('on_s'), float, 0.0), 0.0)
    p.pulses = max(_num(d.get('pulses'), int, 1), 1)
    p.off_s = max(_num(d.get('off_s'), float, 0.0), 0.0)
    return p


def from_dict(d: dict) -> Design:
    d = dict(d or {})
    return Design(
        name=str(d.get('name') or 'live experiment'),
        phases=[phase_from_dict(p) for p in d.get('phases') or []],
        repeats=max(_num(d.get('repeats'), int, 1), 0),
        repeat_every_s=max(_num(d.get('repeat_every_s'), float, 0.0), 0.0),
        af_each_repeat=bool(d.get('af_each_repeat', False)))


def save(design: Design, path: str) -> None:
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(to_dict(design), f, indent=1)
    os.replace(path + '.tmp', path)


def load(path: str) -> Design:
    with open(path, encoding='utf-8') as f:
        return from_dict(json.load(f))


# ---------------------------------------------------------------- presets

def frap(colour: str = 'GREEN', bleach: str | None = None) -> Design:
    """Pre-bleach, bleach, then imaging slowing down as the recovery
    slows down. Bleached with the colour's own light (the one that excites
    its dye) unless ``bleach`` says otherwise."""
    bleach = bleach or colour
    return Design(name='FRAP', phases=[
        Phase('image', 'Pre-bleach', [colour], interval_s=1.0, frames=10),
        Phase('stimulus', 'Bleach', light=bleach, current_ma=MAX_CURRENT_MA,
              on_s=5.0),
        Phase('image', 'Fast recovery', [colour], interval_s=0.0,
              duration_s=10.0, area='region'),
        Phase('image', 'Slower recovery', [colour], interval_s=1.0,
              duration_s=60.0),
        Phase('image', 'Slow recovery', [colour], interval_s=10.0,
              duration_s=600.0),
    ])


def flip(colour: str = 'GREEN', bleach: str | None = None,
         cycles: int = 20) -> Design:
    """Fluorescence loss in photobleaching: imaging and bleaching in turn,
    ``cycles`` times, the loss of fluorescence followed in the drawn
    region. The Lumascope lights the WHOLE field, so every bleach reaches
    the whole field (no bleach spot): the loss measured is that of the
    region under repeated whole-field bleaching, against a region or a cell
    outside the field when one is wanted."""
    bleach = bleach or colour
    return Design(name='FLIP', repeats=max(int(cycles), 1), phases=[
        Phase('image', 'Image', [colour], interval_s=1.0, frames=3),
        Phase('stimulus', 'Bleach', light=bleach, current_ma=MAX_CURRENT_MA,
              on_s=2.0),
    ])


def optogenetics(colour: str = 'RED', light: str = 'GREEN') -> Design:
    """Baseline, a train of activation pulses, then the response. The
    GREEN channel's light is the blue (about 470 nm) LED that drives
    channelrhodopsin."""
    return Design(name='Optogenetics', phases=[
        Phase('image', 'Baseline', [colour], interval_s=2.0, frames=15),
        Phase('stimulus', 'Activation', light=light, current_ma=200,
              on_s=0.1, pulses=10, off_s=0.9),
        Phase('image', 'Response', [colour], interval_s=0.5,
              duration_s=60.0),
        Phase('image', 'Late response', [colour], interval_s=5.0,
              duration_s=300.0),
    ])


# ------------------------------------------------------- words and checks

def _t(s: float) -> str:
    s = float(s)
    if s >= 3600:
        return f'{s / 3600:.3g} h'
    if s >= 120:
        return f'{s / 60:.3g} min'
    if s >= 1 or s == 0:
        return f'{s:g} s'
    return f'{s * 1000:.3g} ms'


def lit_throughout(p: Phase) -> bool:
    return (p.kind == 'image' and len(p.channels) == 1
            and p.interval_s < LIT_BELOW_S)


def describe(p: Phase, round_s: float | None = None) -> str:
    """One phase in words. ``round_s``: the time a round of its colours
    takes, when known."""
    if p.kind == 'stimulus':
        pulse = f'{p.light} at {p.current_ma} mA for {_t(p.on_s)}'
        if p.pulses > 1:
            return (f'{p.pulses} pulses of {pulse}, {_t(p.off_s)} between '
                    f'them ({_t(stimulus_s(p))} in all); no frames')
        return pulse + '; no frames'
    if p.kind == 'wait':
        return f'lights off, no frames, for {_t(p.duration_s)}'
    cols = ' + '.join(p.channels) or 'no colour'
    rate = ('as fast as the camera gives frames' if p.interval_s <= 0 else
            f'every {_t(p.interval_s)} (start to start)')
    ends = []
    if p.frames:
        ends.append(f'{p.frames} frames' if len(p.channels) == 1
                    else f'{p.frames} rounds')
    if p.duration_s:
        ends.append(_t(p.duration_s))
    end = ' or '.join(ends) + (', whichever is first' if len(ends) == 2
                               else '') if ends else 'NO END SET'
    area = {'full': 'whole frame', 'region': 'region of interest',
            'lines': f'{p.lines} lines across the middle'}[p.area]
    light = ('light on throughout' if lit_throughout(p)
             else 'light on for each frame only')
    text = f'{cols}, {rate}, {end}; {area}; {light}'
    if round_s and p.interval_s > 0 and round_s > p.interval_s:
        text += f' (a round takes about {_t(round_s)}: full speed)'
    return text


def stimulus_s(p: Phase) -> float:
    return p.pulses * p.on_s + (p.pulses - 1) * p.off_s


def phase_estimate(p: Phase, round_s: float) -> tuple[float, int]:
    """(seconds, rounds of frames) a phase takes; ``round_s`` the time a
    round of its colours takes at full speed."""
    if p.kind == 'stimulus':
        return stimulus_s(p), 0
    if p.kind == 'wait':
        return p.duration_s, 0
    step = max(p.interval_s, round_s, 1e-3)
    # No frame is started at or after the end of the duration.
    by_time = max(math.ceil(p.duration_s / step - 1e-9), 1)
    if p.frames and p.duration_s:
        n = min(p.frames, by_time)
    elif p.frames:
        n = p.frames
    elif p.duration_s:
        n = by_time
    else:
        n = 0
    return (max(n - 1, 0) * step + round_s if n else 0.0), n


def check(design: Design, *, has_region: bool = False) -> list[str]:
    """What stops the design from running, in words; empty when it can."""
    out = []
    if not design.phases:
        out.append('Add at least one phase.')
    if not any(p.kind == 'image' for p in design.phases):
        out.append('No phase takes images.')
    for i, p in enumerate(design.phases, 1):
        head = f'Phase {i} ({p.title()}): '
        if p.kind == 'image':
            if not p.channels:
                out.append(head + 'choose a colour.')
            if not p.frames and not p.duration_s:
                out.append(head + 'give a number of frames or a duration.')
            if p.area == 'region' and not has_region:
                out.append(head + 'draw a region of interest on the image '
                                  '(Region: tools under it), or use the '
                                  'whole frame.')
            if p.area == 'lines' and p.lines <= 0:
                out.append(head + 'give the number of lines.')
        elif p.kind == 'stimulus':
            if p.on_s <= 0:
                out.append(head + 'give the time the light is on.')
            if not 0 < p.current_ma <= MAX_CURRENT_MA:
                out.append(head + f'current 1 to {MAX_CURRENT_MA} mA.')
        elif p.kind == 'wait' and p.duration_s <= 0:
            out.append(head + 'give the time to wait.')
    return out


def estimate(design: Design, round_s) -> dict:
    """``round_s(phase) -> seconds`` a round of the phase's colours takes.
    Returns {'repeat_s', 'total_s' (None: until Stop), 'frames' per repeat
    for each phase, 'notes'}."""
    per = []
    for p in design.phases:
        s, n = phase_estimate(p, round_s(p) if p.kind == 'image' else 0.0)
        per.append({'s': s, 'rounds': n,
                    'frames': n * max(len(p.channels), 1)
                    if p.kind == 'image' else 0})
    rep = sum(x['s'] for x in per)
    notes = []
    every = design.repeat_every_s
    if design.repeats != 1 and every and every < rep:
        notes.append(f'One repeat takes about {_t(rep)}, longer than '
                     f'"every {_t(every)}": the repeats follow straight on.')
    step = max(rep, every) if design.repeats != 1 else rep
    total = None if design.repeats == 0 else \
        step * (design.repeats - 1) + rep
    return {'repeat_s': rep, 'total_s': total, 'phases': per,
            'notes': notes}


def summary(design: Design, round_s, *, has_region: bool = False) -> str:
    """The whole plan in words, for the window."""
    problems = check(design, has_region=has_region)
    est = estimate(design, round_s)
    lines = []
    for i, (p, e) in enumerate(zip(design.phases, est['phases']), 1):
        extra = f', {e["frames"]} frames' if p.kind == 'image' else ''
        lines.append(f'{i}. {p.title()}: about {_t(e["s"])}{extra}')
    rep = est['repeat_s']
    if design.repeats == 1:
        lines.append(f'In all about {_t(rep)}.')
    else:
        how = ('until Stop' if design.repeats == 0
               else f'{design.repeats} times')
        every = (f', starting every {_t(design.repeat_every_s)}'
                 if design.repeat_every_s else ', one straight after another')
        lines.append(f'One repeat about {_t(rep)}; repeated {how}{every}'
                     + (f'; in all about {_t(est["total_s"])}.'
                        if est['total_s'] is not None else '.'))
    if design.af_each_repeat:
        lines.append('Autofocus (AF channel) before each repeat.')
    lines += est['notes']
    if problems:
        lines.append('TO DO: ' + ' '.join(problems))
    return '\n'.join(lines)


# -------------------------------------------------------------- the run

class Ops:
    """What :func:`run` needs done; the application gives a subclass that
    talks to the microscope. Times are ``clock()`` values."""

    def before_repeat(self, repeat: int) -> None:
        """E.g. autofocus."""

    def camera_for(self, phase: Phase) -> None:
        """Have the camera read the phase's area (may be called again for
        the same phase: then nothing to do)."""

    def light_for(self, channel: str) -> None:
        """Light and camera as ``channel`` is set, kept on (a phase lit
        throughout); the frames after the change are not used."""

    def grab_stream(self, channel: str):
        """The next frame while the light stays on."""

    def grab_lit(self, channel: str):
        """Light and camera as ``channel`` is set, one frame."""

    def stimulus_on(self, light: str, current_ma: int) -> None:
        ...

    def lights_off(self) -> None:
        ...

    def save(self, repeat: int, phase_index: int, channel: str,
             number: int, t_s: float, since_stim_s, frame) -> None:
        """A frame: ``t_s`` after the start of the experiment,
        ``since_stim_s`` after the end of the repeat's last stimulus
        (None before one)."""

    def phase_done(self, repeat: int, phase_index: int, result: dict) -> None:
        ...

    def event(self, what: str, **info) -> None:
        """For the timeline: 'repeat', 'phase', 'light on', 'light off',
        'late' ..., with 't_s' and more."""

    def progress(self, repeat: int, phase_index: int, t_s: float,
                 note: str) -> None:
        ...

    def waiting(self, repeat: int, wait_s: float) -> None:
        """Before the wait of ``wait_s`` seconds for the start of repeat
        ``repeat`` (repeats started every so many seconds)."""


def _wait_until(due, clock, sleep, stopped) -> bool:
    """False when stopped first."""
    while True:
        if stopped():
            return False
        left = due - clock()
        if left <= 0:
            return True
        sleep(min(left, 0.02))


def run(design: Design, ops: Ops, *, should_stop=None,
        clock=time.monotonic, sleep=time.sleep) -> dict:
    """Runs the design. Returns {'repeats', 'how' ('done', 'stopped',
    'no frames from the camera'), 'phases': [per repeat, per phase
    result], 'elapsed_s'}."""
    stopped = should_stop or (lambda: False)
    phases = [copy.deepcopy(p) for p in design.phases]
    t_start = clock()
    results = []
    how = 'done'
    r = 0
    while design.repeats == 0 or r < design.repeats:
        if r and design.repeat_every_s > 0:
            due = t_start + r * design.repeat_every_s
            left = due - clock()
            if left < -0.5:
                ops.event('late', t_s=clock() - t_start, repeat=r,
                          late_s=-left)
            elif left > 0:
                ops.waiting(r, left)
            if not _wait_until(due, clock, sleep, stopped):
                how = 'stopped'
                break
        if stopped():
            how = 'stopped'
            break
        ops.event('repeat', t_s=clock() - t_start, repeat=r)
        ops.before_repeat(r)
        stim_end = [None]
        rep = []
        for i, p in enumerate(phases):
            if stopped():
                how = 'stopped'
                break
            t_p = clock()
            ops.event('phase', t_s=t_p - t_start, repeat=r, phase=i,
                      kind=p.kind, name=p.title())
            ops.progress(r, i, t_p - t_start, describe(p))
            if p.kind == 'image':
                res = _image(p, r, i, ops, t_start, stim_end, stopped,
                             clock, sleep)
            elif p.kind == 'stimulus':
                # The camera is made ready for the imaging after it first,
                # so that the imaging starts as soon as the light is off.
                if i + 1 < len(phases) and phases[i + 1].kind == 'image':
                    ops.camera_for(phases[i + 1])
                res = _stimulus(p, r, i, ops, t_start, stopped, clock, sleep)
                if res.get('pulses'):
                    stim_end[0] = res['ended']
            else:
                ops.lights_off()
                ok = _wait_until(t_p + p.duration_s, clock, sleep, stopped)
                res = {'how': 'done' if ok else 'stopped'}
            res['started_s'] = t_p - t_start
            res['ended_s'] = clock() - t_start
            if 'ended' in res:
                res['ended'] = res['ended'] - t_start
            rep.append(res)
            ops.phase_done(r, i, res)
            if res.get('how') == 'no frames from the camera':
                how = res['how']
                break
            if res.get('how') == 'stopped':
                how = 'stopped'
                break
        results.append(rep)
        r += 1
        if how != 'done':
            break
    ops.lights_off()
    return {'repeats': len(results), 'how': how, 'phases': results, 'elapsed_s': clock() - t_start}


def _image(p, r, i, ops, t_start, stim_end, stopped, clock, sleep) -> dict:
    ops.camera_for(p)
    stream = lit_throughout(p)
    if stream:
        ops.light_for(p.channels[0])

    def _round():
        got = []
        for ch in p.channels:
            t = clock()
            f = ops.grab_stream(ch) if stream else ops.grab_lit(ch)
            if f is not None:
                got.append((ch, t, f))
        if not stream and p.interval_s > 0:
            ops.lights_off()
        return got or None

    def _save(got, number, _t_rel):
        for ch, t, f in got:
            since = None if stim_end[0] is None else t - stim_end[0]
            ops.save(r, i, ch, number, t - t_start, since, f)

    def _prog(taken, t_rel, cycle):
        ops.progress(r, i, clock() - t_start,
                     f'{taken}' + (f' of {p.frames}' if p.frames else '')
                     + (f', {cycle * 1000:.0f} ms start to start'
                        if cycle else ''))

    res = record(_round, _save, frames=p.frames or None,
                 duration_s=p.duration_s or None, cycle_s=p.interval_s,
                 should_stop=stopped, progress=_prog, clock=clock,
                 sleep=sleep)
    if stream:
        ops.lights_off()
    return res


def _stimulus(p, r, i, ops, t_start, stopped, clock, sleep) -> dict:
    ops.lights_off()
    done = 0
    on_total = 0.0
    ended = None
    how = 'done'
    t0 = clock()
    for k in range(p.pulses):
        if k and not _wait_until(t0 + k * (p.on_s + p.off_s), clock, sleep,
                                 stopped):
            how = 'stopped'
            break
        if stopped():
            how = 'stopped'
            break
        ops.stimulus_on(p.light, p.current_ma)
        # From when the light is on (the commands to the LED board take a
        # while): the pulse lasts on_s and the timeline says when it began.
        t_on = clock()
        ops.event('light on', t_s=t_on - t_start, repeat=r, phase=i,
                  light=p.light, current_ma=p.current_ma, pulse=k + 1)
        ok = _wait_until(t_on + p.on_s, clock, sleep, stopped)
        ops.lights_off()
        ended = clock()
        on_total += ended - t_on
        done += 1
        ops.event('light off', t_s=ended - t_start, repeat=r, phase=i,
                  on_s=ended - t_on, pulse=k + 1)
        if not ok:
            how = 'stopped'
            break
    out = {'how': how, 'pulses': done, 'light_on_s': on_total}
    if ended is not None:
        out['ended'] = ended
    return out
