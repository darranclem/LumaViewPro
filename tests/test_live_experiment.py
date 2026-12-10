"""Timed experiments at one place (live_experiment): phases, timing,
light, stopping, repeats, words. A fake clock and fake hardware."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import live_experiment as le
from live_experiment import Design, Phase


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeOps(le.Ops):
    def __init__(self, clock, frame_s=0.01, fail_after=None):
        self.c = clock
        self.frame_s = frame_s
        self.log = []
        self.frames = []
        self.light = None
        self.fail_after = fail_after
        self.grabs = 0

    def _frame(self, ch):
        self.grabs += 1
        if self.fail_after is not None and self.grabs > self.fail_after:
            self.c.t += 0.01
            return None
        self.c.t += self.frame_s
        return ('frame', ch, self.light)

    def before_repeat(self, r):
        self.log.append(('repeat', r))

    def camera_for(self, p):
        self.log.append(('camera', p.area))

    def light_for(self, ch):
        self.light = ch
        self.log.append(('light_for', ch))

    def grab_stream(self, ch):
        assert self.light == ch, 'streamed without its light'
        return self._frame(ch)

    def grab_lit(self, ch):
        self.light = ch
        return self._frame(ch)

    def stimulus_on(self, light, ma):
        self.light = light
        self.log.append(('on', light, ma, round(self.c.t, 3)))

    def lights_off(self):
        if self.light is not None:
            self.log.append(('off', round(self.c.t, 3)))
        self.light = None

    def save(self, r, i, ch, n, t_s, since, frame):
        self.frames.append((r, i, ch, n, round(t_s, 4),
                            None if since is None else round(since, 4)))


def _run(design, ops, clock, **kw):
    return le.run(design, ops, clock=clock, sleep=clock.sleep, **kw)


def test_frap_times_are_one_clock_and_recovery_is_timed_from_the_bleach():
    c = Clock()
    ops = FakeOps(c, frame_s=0.01)
    d = Design(phases=[
        Phase('image', 'pre', ['GREEN'], interval_s=1.0, frames=3),
        Phase('stimulus', 'bleach', light='BLUE', current_ma=800, on_s=2.0),
        Phase('image', 'fast', ['GREEN'], interval_s=0.0, frames=5),
        Phase('image', 'slow', ['GREEN'], interval_s=10.0, duration_s=30.0),
    ])
    res = _run(d, ops, c)
    assert res['how'] == 'done' and res['repeats'] == 1
    pre = [f for f in ops.frames if f[1] == 0]
    fast = [f for f in ops.frames if f[1] == 2]
    slow = [f for f in ops.frames if f[1] == 3]
    assert len(pre) == 3 and len(fast) == 5 and len(slow) == 3
    # pre-bleach: 1 s apart, no time since a stimulus yet
    assert [f[4] for f in pre] == [0.0, 1.0, 2.0]
    assert all(f[5] is None for f in pre)
    # the bleach: on at 800 mA for 2 s
    on = next(x for x in ops.log if x[0] == 'on')
    assert on[1:3] == ('BLUE', 800)
    offs = [x for x in ops.log if x[0] == 'off' and x[1] > on[3]]
    assert abs(offs[0][1] - on[3] - 2.0) < 0.03
    # the fast frames follow the bleach straight away, timed from its end
    assert 0 <= fast[0][5] < 0.05
    assert all(b[4] > a[4] for a, b in zip(fast, fast[1:]))
    # slow: 10 s start to start; none started at or after 30 s
    gaps = [round(b[4] - a[4], 3) for a, b in zip(slow, slow[1:])]
    assert gaps == [10.0, 10.0]
    # times on one clock: every frame later than the one before
    ts = [f[4] for f in ops.frames]
    assert ts == sorted(ts)


def test_camera_is_made_ready_for_the_imaging_after_a_stimulus_before_it():
    c = Clock()
    ops = FakeOps(c)
    d = Design(phases=[
        Phase('image', 'pre', ['GREEN'], interval_s=1.0, frames=1),
        Phase('stimulus', light='BLUE', on_s=1.0),
        Phase('image', 'fast', ['GREEN'], frames=2, area='region'),
    ])
    _run(d, ops, c)
    i_cam = ops.log.index(('camera', 'region'))
    i_on = next(i for i, x in enumerate(ops.log) if x[0] == 'on')
    assert i_cam < i_on


def test_light_on_throughout_only_for_one_fast_colour():
    c = Clock()
    ops = FakeOps(c)
    d = Design(phases=[
        Phase('image', 'a', ['GREEN'], interval_s=0.2, frames=3),
        Phase('image', 'b', ['GREEN'], interval_s=1.0, frames=2),
        Phase('image', 'c', ['GREEN', 'RED'], interval_s=1.0, frames=2),
    ])
    _run(d, ops, c)
    assert le.lit_throughout(d.phases[0])
    assert not le.lit_throughout(d.phases[1])
    assert not le.lit_throughout(d.phases[2])
    assert ('light_for', 'GREEN') in ops.log
    chans = [f[2] for f in ops.frames if f[1] == 2]
    assert chans == ['GREEN', 'RED', 'GREEN', 'RED']


def test_pulse_train_start_to_start():
    c = Clock()
    ops = FakeOps(c)
    d = Design(phases=[
        Phase('image', frames=1, channels=['RED']),
        Phase('stimulus', light='BLUE', current_ma=100, on_s=0.1, pulses=4,
              off_s=0.4)])
    res = _run(d, ops, c)
    ons = [x[3] for x in ops.log if x[0] == 'on']
    assert len(ons) == 4
    assert [round(b - a, 3) for a, b in zip(ons, ons[1:])] == [0.5] * 3
    assert res['phases'][0][1]['pulses'] == 4
    assert abs(res['phases'][0][1]['light_on_s'] - 0.4) < 0.05


def test_a_pulse_is_timed_from_when_the_light_is_on():
    """The commands to the LED board take a while: each pulse lasts its
    time from their end, and that is when the timeline says it began."""
    c = Clock()

    class SlowBoard(FakeOps):
        def stimulus_on(self, light, ma):
            self.c.t += 0.05                    # the board answers
            super().stimulus_on(light, ma)

    ops = SlowBoard(c)
    d = Design(phases=[Phase('stimulus', light='BLUE', current_ma=100,
                             on_s=0.1, pulses=3, off_s=0.4)])
    res = _run(d, ops, c)
    ons = [x[3] for x in ops.log if x[0] == 'on']
    offs = [x[1] for x in ops.log if x[0] == 'off']
    assert len(ons) == len(offs) == 3
    assert [round(b - a, 3) for a, b in zip(ons, offs)] == [0.1] * 3
    assert abs(res['phases'][0][0]['light_on_s'] - 0.3) < 1e-6


def test_the_wait_for_a_repeat_is_told_first():
    c = Clock()
    waits = []

    class Told(FakeOps):
        def waiting(self, r, s):
            waits.append((r, s))

    ops = Told(c)
    d = Design(phases=[Phase('image', channels=['GREEN'], frames=2)],
               repeats=3, repeat_every_s=10.0)
    _run(d, ops, c)
    assert [r for r, _ in waits] == [1, 2]
    assert all(9.9 < s <= 10.0 for _, s in waits)


def test_repeats_start_to_start_and_since_stimulus_per_repeat():
    c = Clock()
    ops = FakeOps(c)
    d = Design(phases=[
        Phase('stimulus', on_s=1.0),
        Phase('image', channels=['GREEN'], interval_s=1.0, frames=2)],
        repeats=3, repeat_every_s=60.0)
    res = _run(d, ops, c)
    assert res['repeats'] == 3
    starts = sorted({f[0]: f[4] for f in reversed(ops.frames)}.items())
    first = [t for _, t in starts]
    assert [round(b - a, 2) for a, b in zip(first, first[1:])] == [60.0, 60.0]
    assert all(f[5] is not None and f[5] < 1.1 for f in ops.frames)
    assert [x for x in ops.log if x[0] == 'repeat'] == \
        [('repeat', 0), ('repeat', 1), ('repeat', 2)]


def test_stop_ends_at_once_and_turns_the_light_off():
    c = Clock()
    ops = FakeOps(c)
    d = Design(phases=[
        Phase('image', channels=['GREEN'], frames=3),
        Phase('stimulus', on_s=100.0),
        Phase('image', channels=['GREEN'], frames=3)])
    stop_at = c.t + 10.0
    res = _run(d, ops, c, should_stop=lambda: c.t >= stop_at)
    assert res['how'] == 'stopped'
    assert ops.light is None
    assert c.t < stop_at + 0.1
    assert not [f for f in ops.frames if f[1] == 2]


def test_until_stop_repeats():
    c = Clock()
    ops = FakeOps(c)
    d = Design(phases=[Phase('image', channels=['GREEN'], frames=1)],
               repeats=0, repeat_every_s=5.0)
    stop_at = c.t + 22.0
    res = _run(d, ops, c, should_stop=lambda: c.t >= stop_at)
    assert res['repeats'] == 5


def test_no_frames_from_the_camera_ends_the_run():
    c = Clock()
    ops = FakeOps(c, fail_after=2)
    d = Design(phases=[Phase('image', channels=['GREEN'], frames=50),
                       Phase('wait', duration_s=10)])
    res = _run(d, ops, c)
    assert res['how'] == 'no frames from the camera'
    assert len(res['phases'][0]) == 1


def test_check_words_and_estimate():
    d = le.frap()
    assert le.check(d, has_region=True) == []
    assert any('region of interest' in x for x in le.check(d))
    bad = Design(phases=[Phase('image', channels=[]),
                         Phase('stimulus', on_s=0, current_ma=0),
                         Phase('wait')])
    probs = le.check(bad)
    assert len(probs) == 5
    est = le.estimate(le.frap(), lambda p: 0.05)
    assert 665 < est['repeat_s'] < 680
    text = le.summary(le.frap(), lambda p: 0.05, has_region=True)
    assert 'TO DO' not in text and 'Bleach' in text
    many = Design(phases=[Phase('image', channels=['RED'], frames=10,
                                interval_s=10)], repeats=3,
                  repeat_every_s=120)
    assert abs(le.estimate(many, lambda p: 0.1)['total_s']
               - (120 * 2 + 90.1)) < 1e-6
    many.repeat_every_s = 60     # shorter than a repeat: straight on
    est = le.estimate(many, lambda p: 0.1)
    assert abs(est['total_s'] - 3 * 90.1) < 1e-6 and est['notes']
    assert 'whichever' in le.describe(
        Phase('image', channels=['RED'], frames=3, duration_s=5))


def test_round_trip_and_bad_values():
    d = le.optogenetics()
    back = le.from_dict(le.to_dict(d))
    assert back == d
    odd = le.from_dict({'phases': [{'kind': 'nonsense', 'channels': ['X',
                        'RED'], 'current_ma': 5000, 'pulses': 0,
                        'area': '?', 'frames': 'abc'}], 'repeats': -3})
    p = odd.phases[0]
    assert p.kind == 'image' and p.channels == ['RED']
    assert p.current_ma == le.MAX_CURRENT_MA and p.pulses == 1
    assert p.area == 'full' and p.frames == 0 and odd.repeats == 0


def test_save_and_load(tmp_path):
    path = str(tmp_path / 'x.json')
    le.save(le.frap(), path)
    assert le.load(path) == le.frap()
