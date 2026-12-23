"""timelapse_player.py - plays a time-lapse in the data viewer (owner's wish,
2026-12-21: "open up a well, the stitched image, or the preview and play
the timelapse").

What the viewer shows when the player is opened (a well stitched as one
picture, a tile, the plate, the processing's preview, a stitched picture or
time-lapse file) is made for EVERY kept timepoint on a thread of its own,
with the brightness fixed at that moment (so the frames do not flicker),
and kept in memory as display pictures; playing then only shows them. It
can start while frames are still being made: a frame not made yet is
waited for. Rejected timepoints are left out. Nothing is written.

``frame_side`` and ``play_order`` are pure (tested without a window).
"""
from __future__ import annotations

import math
import threading

import numpy as np

import data_viewer as dv

MEMORY_BYTES = 1.5e9        # all frames together, as 8-bit RGB
MAX_SIDE = 1800             # px: a frame's longer side at most
THREADS = 3                 # frames made at a time
SPEEDS = ('1', '2', '3', '5', '8', '10', '15', '20', '30')


def frame_side(n_frames: int, width: int, height: int,
               budget: float = MEMORY_BYTES, top: int = MAX_SIDE) -> int:
    """The longer side every frame is kept at so that all of them fit
    ``budget`` bytes as RGB (at most ``top``, at most the picture's own)."""
    n = max(int(n_frames), 1)
    long_side = max(int(width), int(height), 1)
    aspect = min(width, height) / float(long_side) if long_side else 1.0
    per = budget / float(n) / 3.0                 # pixels per frame
    side = int(math.sqrt(per / max(aspect, 1e-3)))
    return max(min(side, top, long_side), 64)


def play_order(i: int, n: int, loop: bool) -> int | None:
    """The frame after ``i`` of ``n`` (None at the end when not looping)."""
    if n <= 0:
        return None
    j = i + 1
    if j >= n:
        return 0 if loop else None
    return j


def _shrink(rgb: np.ndarray, side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    f = max(h, w) / float(side)
    if f <= 1.0:
        return np.ascontiguousarray(rgb)
    try:
        import cv2
        return cv2.resize(rgb, (max(int(round(w / f)), 1), max(int(round(h / f)), 1)),
                          interpolation=cv2.INTER_AREA)
    except Exception:
        k = int(math.ceil(f))
        return np.ascontiguousarray(rgb[::k, ::k])


def render(raw: dict, ranges: dict, tints: dict, gamma: float = 1.0) -> np.ndarray:
    """One frame as the viewer draws it, with brightness fixed (``ranges``
    is filled in for a colour that has none, from this frame)."""
    planes = {c: a for c, a in raw.items() if a is not None}
    if len(planes) == 1:
        c, img = next(iter(planes.items()))
        if img.ndim == 3:
            if img.dtype != np.uint8:
                img = dv.to_8bit(img[..., :3], 0.0, dv.display_top(img))
            return np.ascontiguousarray(img[..., :3]).astype(np.uint8)
        if c not in ranges:
            ranges[c] = dv.auto_range(img)
        lo, hi = ranges[c]
        return dv.colourize(img, lo, hi, tints.get(c) or dv.tint_of(c), gamma)
    flat = {c: a for c, a in planes.items() if a.ndim == 2}
    for c, a in flat.items():
        if c not in ranges:
            ranges[c] = dv.auto_range(a)
    return dv.composite(flat, ranges, {c: t for c, t in tints.items() if t},
                        gamma=gamma)


def open_player(viewer):
    """The player window over the data viewer (``data_viewer_ui.DataViewer``)."""
    from kivy.clock import Clock
    from kivy.metrics import dp
    from kivy.uix.boxlayout import BoxLayout
    from kivy.uix.modalview import ModalView
    from kivy.uix.slider import Slider
    import data_viewer_ui as ui

    v = viewer
    if v.shown is None:
        v.say_job('Show something first (a well, a picture or the preview)')
        return None
    prm = v._params()
    sel = v._selection()
    idx = [i for i in range(max(int(v.n_t), 1)) if v._t_value(i) not in sel.t]
    if len(idx) < 2:
        v.say_job('One timepoint kept: there is nothing to play')
        return None
    colours = prm['colours'] or ['']
    ranges = {c: tuple(r) for c, r in v.ranges.items() if c in colours}
    tints = {c: v._tint(prm, c) for c in colours if c}
    n = len(idx)
    frames: list = [None] * n
    stop = threading.Event()
    state = {'i': 0, 'ev': None, 'fps': 5.0, 'loop': True, 'made': 0, 'side': None,
             'error': ''}
    group = prm.get('group')

    def when(i):
        t = v._t_value(idx[i])
        if v.picture is None and v.cat is not None:
            s = dv.time_of(v.cat, t, group)
            if s is not None:
                return f't {t + 1}   {dv.stamp_clock(s)}'
        return f't {t + 1}'

    view = ui.ImageView()
    view.turned = v.view.turned
    slider = Slider(min=0, max=n - 1, step=1, value=0, size_hint_y=None, height=dp(26))
    info = ui._label('', dim=False)
    made = ui._label('', wrap=True)

    def show(i):
        f = frames[i]
        if f is None:
            return False
        state['i'] = i
        view.set_picture(f, keep_view=True)
        info.text = f'{when(i)}   (frame {i + 1} of {n})'
        if int(slider.value) != i:
            slider.value = i
        return True

    def tick(dt):
        j = play_order(state['i'], n, state['loop'])
        if j is None:
            play(False)
            return
        show(j)                     # (a frame not made yet: waited for)

    def play(on):
        if state['ev'] is not None:
            state['ev'].cancel()
            state['ev'] = None
        if on:
            state['ev'] = Clock.schedule_interval(tick, 1.0 / state['fps'])
        play_btn.state = 'down' if on else 'normal'
        play_btn.text = 'Pause' if on else 'Play'

    def speed(text):
        try:
            state['fps'] = min(max(float(text), 0.5), 60.0)
        except ValueError:
            return
        if state['ev'] is not None:
            play(True)

    def step(by):
        play(False)
        show(min(max(state['i'] + by, 0), n - 1))

    def slid(*_):
        i = int(slider.value)
        if i != state['i']:
            show(i)

    def loop(on):
        state['loop'] = on

    def close():
        stop.set()
        play(False)
        win.dismiss()

    play_btn = ui._toggle('Play', lambda b: play(b.state == 'down'), size_hint_x=None,
                          width=dp(70))
    speed_sp = ui._spinner(SPEEDS, '5', speed, size_hint_x=None, width=dp(56))
    loop_btn = ui._toggle('Loop', lambda b: loop(b.state == 'down'), state='down',
                          size_hint_x=None, width=dp(60))
    slider.bind(value=slid)
    bar = ui._row(play_btn,
                  ui._button('|<', lambda: step(-n), size_hint_x=None, width=dp(36)),
                  ui._button('<', lambda: step(-1), size_hint_x=None, width=dp(32)),
                  ui._button('>', lambda: step(1), size_hint_x=None, width=dp(32)),
                  ui._button('>|', lambda: step(n), size_hint_x=None, width=dp(36)),
                  speed_sp, ui._label('frames per s', height=28, size_hint_x=None,
                                      width=dp(80)),
                  loop_btn, ui._button('Close', close, size_hint_x=None, width=dp(70)),
                  height=34)
    root = BoxLayout(orientation='vertical', spacing=dp(4), padding=dp(6))
    root.add_widget(ui._label(f'TIME-LAPSE PLAYER   {v._what(prm)}', dim=False))
    root.add_widget(view)
    root.add_widget(slider)
    root.add_widget(info)
    root.add_widget(bar)
    root.add_widget(made)
    win = ModalView(size_hint=(0.96, 0.96), auto_dismiss=False)
    win.add_widget(root)
    win.bind(on_dismiss=lambda *_: (stop.set(), play(False)))

    def progress(dt=None):
        k = state['made']
        if state['error']:
            made.text = state['error']
        elif k < n:
            made.text = (f'Making the frames: {k} of {n} (it can play meanwhile; a frame '
                         f'not made yet is waited for)')
        else:
            made.text = (f'All {n} frames in memory ({state["side"]} px a side), brightness as '
                         f'when the player was opened')

    # A well is made at about the size it is kept at (not first in full and
    # then reduced), and ``THREADS`` frames at a time, in playing order.
    base = dict(prm)
    if (prm.get('mode') in ('well', 'preview') and prm.get('level') == 'auto'
            and v.cat is not None and group in v.cat.groups):
        ps = [q for q in v.cat.groups[group].positions.values()
              if q.site not in sel.tiles_of(group)]
        lvl = dv.auto_level(ps, int(MAX_SIDE * 1.25)) if ps else 0
        if ps and lvl > dv.auto_level(ps, ui.VIEW_SIDE):
            base['level'] = lvl
        base['playing'] = True              # (the tiles' levelling found once, reused)
    lock = threading.Lock()

    def one(k):
        if stop.is_set():
            return
        p = dict(base, t=v._t_value(idx[k]))
        try:
            raw = {}
            for c in colours:
                _g, img = v._make(p, c)
                if img is not None:
                    raw[c] = img
            if raw:
                with lock:
                    # (the brightness fixed by the first frame made: one at a time)
                    rgb = render(raw, ranges, tints, getattr(v, 'gamma', 1.0))
                    if state['side'] is None:
                        state['side'] = frame_side(n, rgb.shape[1], rgb.shape[0])
                frames[k] = _shrink(rgb, state['side'])
        except Exception as e:              # (one frame: said, the rest go on)
            state['error'] = f'{when(k)}: {e}'
        with lock:
            state['made'] += 1
        Clock.schedule_once(progress, 0)
        if k == 0:
            Clock.schedule_once(lambda dt: show(0), 0)

    def work():
        from concurrent.futures import ThreadPoolExecutor
        one(0)                              # (the first sets the brightness and size)
        with ThreadPoolExecutor(max_workers=THREADS,
                                thread_name_prefix='timelapse-player') as pool:
            for k in range(1, n):
                if stop.is_set():
                    break
                pool.submit(one, k)
    threading.Thread(target=work, daemon=True, name='timelapse-player').start()
    progress()
    win.open()
    return win
