"""The data viewer window: look at a run, a tile scan, an acquisition or a
recording without taking it elsewhere, see how the tiles of every well
stitch together and where the wells lie on the plate, open ANY picture file
with all its pages, interrogate what is shown, and post-process (stitch,
shading-correct, export) into new files beside the data.

Opened with ``open_data_viewer(app, folder=None)``. All reading and making of
pictures is done on a thread of the window's own (``_Worker``): the window
never waits for the disk. The logic is in ``data_viewer.py``.

Opening: "Open folder...", "Open file..." (any TIFF / OME-TIFF / PNG; a file
of a run opens the run at that position), a path typed or pasted into the
box (Enter), or a file or folder dropped on the window.

Views:
- Plate: every well's tiles at their stage positions (from the reduced copies
  the files store), well names and outlines; click a well to open it.
- Well: the well's tiles placed where the stage was (or stitched by Quark),
  blended, with each tile's outline and name; click a tile to see it alone.
- Image: one position, one plane.
- A picture file (the list "Stitched pictures and other files"): every page
  of it, with the colour, composite, timepoint and z controls.
Mouse wheel zooms about the pointer, dragging pans, right-click goes back
up (Image -> Well -> Plate), "Fit" shows all of it.

Interrogating:
- the line under the picture says what is under the pointer (pixel, tile,
  stage position, the stored value of every colour shown);
- "Info": everything recorded about the position last clicked, and the run;
- the strip under the picture: histogram of the colour chosen (drag in it to
  set black and white), statistics of the view or of a region (Shift + drag
  in the picture), and the profile along a measuring line (Ctrl + drag; Esc
  clears);
- Play steps through the timepoints (Space; the arrow keys step time and z).

Rejecting (``data_viewer.Selection``, kept in ``<folder>/viewer_selection.json``;
the data is never changed): "Reject tiles" turns a click in the Well view
into leaving that tile out / taking it back (Alt + drag: every tile in the
rectangle; in the Plate view: wells), the picture is stitched again without
it; every well and position in the lists has an in / out button; timepoints
and z planes are rejected with the buttons under their sliders; the channel
ticks leave a colour out of composites, re-stitched files and videos.

Processing and videos (owner's wish, 2026-12-14: simple, per well, never in
the run's own folder): PROCESS has "Stitch on" (owner's wish, 2026-12-14: the
reference colour whose overlaps place the tiles for EVERY colour, so the
colours cannot shift against each other; each colour is then flattened and
levelled on its own; Auto = up to three colours together), "Shading
correction" (one flat field per channel for the whole run), "Preview (this
well, this timepoint)" (shown, not written) and "START processing (all
wells, all timepoints)..." (a folder is asked for, the run's own folder first;
``data_viewer.process_run`` makes ``processed_<time>`` in it, elsewhere
``<run>_processed_<time>``: 1_stitched_flattened, 2_composite_slices,
3_timelapse_channels (one per channel per well),
4_composite_timelapse (assembled from those, 2 channels or more). VIDEO has
a format, a speed, the well shown or every well, and "START video(s)..."
(``data_viewer.make_videos``: ``<folder>/videos/<well>_<fps>fps.<ext>``).

Staying quick: a well's tiles are matched once (at its first kept timepoint)
and lie there for every timepoint, colour and plane; a well opened for the
first time is shown at the stage positions at once and replaced by the
stitched picture; while playing, the next timepoint is made ahead; brightness
only redraws what is in memory.
"""

from __future__ import annotations

import math
import os
import threading
import time

import numpy as np
from kivy.clock import Clock
from kivy.core.text import Label as CoreLabel
from kivy.graphics import Color, Line, Rectangle
from kivy.graphics.texture import Texture
from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.gridlayout import GridLayout
from kivy.uix.label import Label
from kivy.uix.modalview import ModalView
from kivy.uix.scrollview import ScrollView
from kivy.uix.slider import Slider
from kivy.uix.spinner import Spinner
from kivy.uix.stencilview import StencilView
from kivy.uix.textinput import TextInput
from kivy.uix.togglebutton import ToggleButton
from kivy.uix.widget import Widget

import data_viewer as dv
import enhance
import video_tools as vt

# The app's colours (lumaviewpro.kv).
BG = (0.118, 0.118, 0.129, 1)
PANEL = (0.161, 0.165, 0.180, 1)
PANEL2 = (0.196, 0.200, 0.216, 1)
ACCENT = (0.0, 0.62, 0.84, 1)
RED = (0.75, 0.20, 0.17, 1)
TXT = (0.88, 0.89, 0.90, 1)
TXT_DIM = (0.60, 0.62, 0.65, 1)
MONO = 'data/fonts/RobotoMono-Regular.ttf'

VIEW_SIDE = 4096            # the largest picture the window makes (pixels a side)
SHOW_SIDE = 8192            # the largest picture shown when a level is forced
CACHE = 6                   # pictures always kept, so that going back is immediate
CACHE_BYTES = 1.0e9         # and as many more as fit in this (a time-lapse played again)
HOVER_S = 0.05              # the readout under the pointer: 20 times a second
PLAY_RATES = ('0.5', '1', '2', '5', '10', '15', '20', '30')
PLAY_SIDE = 1200            # px: while playing, a well is made about this size (then full on pause)
PLAY_AHEAD_S = 2.0          # seconds of playing made ahead ...
PLAY_AHEAD_MAX = 16         # ... but no more timepoints than this
PLAY_THREADS = 2            # pictures made ahead at a time (more starve the window's own threads)
MAX_LISTED = 500            # pictures listed, at most
MAX_SLICES = 600            # timepoint / z buttons in a row, at most
VIDEO_SPEEDS = ('1', '2', '5', '10', '15', '25', '30')
VIDEO_FORMATS = (('MP4', 'mp4'), ('AVI', 'avi'), ('GIF', 'gif'),
                 # every timepoint in ONE TIFF, colours kept separate (Fiji)
                 ('TIFF, channels separate', 'hyperstack'))
WHAT_ONE, WHAT_ALL = 'the well shown', 'every well (one video each)'
REF_AUTO = 'Auto (all channels)'
OUT = (0.80, 0.26, 0.22, 1)     # what is rejected

# Keys (SDL): the app's own handler jogs the stage on the arrows and moves
# the focus on PgUp / PgDn; while the viewer is open they are the viewer's.
K_ESC, K_SPACE = 27, 32
K_UP, K_DOWN, K_RIGHT, K_LEFT = 273, 274, 275, 276
K_PGUP, K_PGDN = 280, 281


def _window():
    """Kivy's window (imported when first needed: importing it opens one)."""
    from kivy.core.window import Window
    return Window


# ------------------------------------------------------------- small widgets

def _slider_top(img: np.ndarray) -> float:
    """The top of the brightness sliders for a picture: 255 for 8 bits,
    4095 for 12-bit samples in 16 bits, else the type's (or the data's) top."""
    return dv.display_top(img)


def _button(text, cb=None, accent=False, **kw):
    kw.setdefault('size_hint_y', None)
    kw.setdefault('height', dp(28))
    b = Button(text=text, background_normal='', background_down='',
               background_color=ACCENT if accent else PANEL2, color=TXT,
               font_size='12sp', **kw)
    if cb is not None:
        b.bind(on_release=lambda *_: cb())
    return b


def _toggle(text, cb=None, group=None, state='normal', **kw):
    kw.setdefault('size_hint_y', None)
    kw.setdefault('height', dp(28))
    b = ToggleButton(text=text, group=group, state=state, background_normal='',
                     background_down='', color=TXT, font_size='12sp',
                     allow_no_selection=group is None, **kw)

    def paint(*_):
        b.background_color = ACCENT if b.state == 'down' else PANEL2
    b.bind(state=paint)
    paint()
    if cb is not None:
        b.bind(on_release=lambda *_: cb(b))
    return b


def _spinner(values, text, cb=None, **kw):
    kw.setdefault('size_hint_y', None)
    kw.setdefault('height', dp(28))
    s = Spinner(text=text, values=list(values), background_normal='', background_down='',
                background_color=PANEL2, color=TXT, font_size='12sp', **kw)
    if cb is not None:
        s.bind(text=lambda _w, v: cb(v))
    return s


def _label(text='', dim=True, height=18, wrap=False, **kw):
    lab = Label(text=text, color=TXT_DIM if dim else TXT, font_size='11sp',
                size_hint_y=None, halign='left', valign='middle', **kw)
    if wrap:
        lab.bind(width=lambda w, v: setattr(w, 'text_size', (v, None)),
                 texture_size=lambda w, v: setattr(w, 'height', v[1] + dp(4)))
    else:
        lab.height = dp(height)
        lab.bind(size=lambda w, v: setattr(w, 'text_size', v))
    return lab


def _row(*widgets, height=28, spacing=4):
    r = BoxLayout(size_hint_y=None, height=dp(height), spacing=dp(spacing))
    for w in widgets:
        r.add_widget(w)
    return r


_TEXTS: dict = {}


def _text_texture(text, size=10, bold=False):
    key = (str(text), size, bold)
    tex = _TEXTS.get(key)
    if tex is None:
        lab = CoreLabel(text=str(text), font_size=sp(size), bold=bold)
        lab.refresh()
        tex = lab.texture
        if len(_TEXTS) > 3000:
            _TEXTS.clear()
        _TEXTS[key] = tex
    return tex


# ----------------------------------------------------------------- the view

def _row_letters(row: int) -> str:
    return chr(65 + row) if row < 26 else chr(64 + row // 26) + chr(65 + row % 26)


class ImageView(StencilView):
    """A picture that zooms about the pointer (wheel) and pans (drag), with
    outlines and names drawn over it. Positions in the picture are its
    pixels, (0, 0) the top-left corner, y down.

    With Shift held a drag draws a region (``on_region(rect or None)`` when
    the button is let go), with Ctrl a measuring line (``on_line(line or
    None)`` as it is drawn).

    While ``reject_mode`` is on a click calls ``on_reject(px, py)`` instead
    of ``on_pick``, and a drag with Alt held draws a rectangle
    (``on_reject_rect(rect)``). Rejected tiles (a 7th value in ``rects``) and
    wells (``wells_out``) are drawn dimmed, hatched and crossed out.

    ``turned``: the picture is DRAWN turned by 180 degrees (a run's tiles
    show the plate as the camera sees it, turned; drawn back so that A1 is
    at the top left, as in the acquisition's plate map). Everything else
    (clicks, regions, lines, rectangles) stays in the picture's own pixels.
    ``grid``: every well of the plate (``dv.GridWell``), drawn with its
    name, and the row letters and column numbers along the plate's edges."""

    def __init__(self, on_pick=None, on_back=None, on_region=None, on_line=None,
                 on_reject=None, on_reject_rect=None, **kw):
        super().__init__(**kw)
        self.on_pick = on_pick
        self.on_back = on_back
        self.on_region = on_region
        self.on_line = on_line
        self.on_reject = on_reject
        self.on_reject_rect = on_reject_rect
        self.reject_mode = False
        self.wells_out = []             # (x, y, w, h, name): rejected wells
        self.band = None                # (x0, y0, x1, y1): the rectangle drawn with Alt
        self.img_w = self.img_h = 0
        self.turned = False
        self.grid = []                  # dv.GridWell: every well of the plate
        self.s = 1.0
        self.ox = self.oy = 0.0         # picture's top-left from the widget's top-left
        self.texture = None
        self.rects = []                 # (x, y, w, h, name, missing[, rejected])
        self.outlines = []              # (cx, cy, w, h, shape)
        self.names = []                 # (x, y, name): well names above their tiles
        self.highlight = None
        self.show_outlines = True
        self.region = None              # (x0, y0, x1, y1) in the picture
        self.line = None                # ((x0, y0), (x1, y1)) in the picture
        self._labels: dict = {}
        self._down = None
        self._drag = 'pan'
        self.bind(pos=lambda *_: self.redraw(), size=self._resized)

    # --- the picture

    def set_picture(self, rgb: np.ndarray, keep_view: bool = False):
        h, w = rgb.shape[:2]
        tex = Texture.create(size=(w, h), colorfmt='rgb')
        tex.blit_buffer(np.ascontiguousarray(rgb[::-1]).tobytes(), colorfmt='rgb',
                        bufferfmt='ubyte')
        same = (w, h) == (self.img_w, self.img_h)
        # (the same picture at another size, as while playing and on pause:
        # the view is kept, scaled)
        similar = (keep_view and self.img_w and self.img_h and not same
                   and abs(w / float(self.img_w) - h / float(self.img_h))
                   < 0.02 * w / float(self.img_w))
        if similar:
            self.s *= self.img_w / float(w)
        self.texture = tex
        self.img_w, self.img_h = w, h
        if keep_view and (same or similar):
            self.redraw()
        else:
            self.fit()

    def clear_picture(self):
        self.texture = None
        self.img_w = self.img_h = 0
        self.rects, self.outlines, self.names = [], [], []
        self.wells_out = []
        self.grid = []
        self.region = self.line = self.band = None
        self.redraw()

    def fit(self):
        """The picture fitted to the view; with the plate's wells drawn
        (``grid``), the whole plate, its row letters and column numbers."""
        if not self.img_w or self.width <= 0:
            self.redraw()
            return
        x0, y0, x1, y1 = 0.0, 0.0, float(self.img_w), float(self.img_h)
        if self.grid:
            xs, ys = [x0, x1], [y0, y1]
            for g in self.grid:
                for px in (g.cx - g.w / 2.0, g.cx + g.w / 2.0):
                    for py in (g.cy - g.h / 2.0, g.cy + g.h / 2.0):
                        sx, sy = self._flip(px, py)
                        xs.append(sx)
                        ys.append(sy)
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        m = dp(30) if self.grid else 0.0          # room for the letters and numbers
        self.s = min((self.width - 2 * m) / bw, (self.height - 2 * m) / bh)
        self.ox = (self.width - bw * self.s) / 2.0 - x0 * self.s
        self.oy = (self.height - bh * self.s) / 2.0 - y0 * self.s
        self.redraw()

    def _resized(self, *_):
        self.fit()

    def _flip(self, px, py):
        if self.turned:
            return self.img_w - px, self.img_h - py
        return px, py

    def _to_shown(self, X, Y):
        """Screen -> the picture as drawn (before it is turned back)."""
        return (X - self.x - self.ox) / self.s, (self.top - Y - self.oy) / self.s

    def to_picture(self, X, Y):
        return self._flip(*self._to_shown(X, Y))

    def to_screen(self, px, py):
        px, py = self._flip(px, py)
        return self.x + self.ox + px * self.s, self.top - self.oy - py * self.s

    def screen_rect(self, x, y, w, h):
        """A rectangle of the picture on the screen: (X, Y, W, H), (X, Y) its
        bottom-left corner."""
        X0, Y0 = self.to_screen(x, y)
        X1, Y1 = self.to_screen(x + w, y + h)
        return min(X0, X1), min(Y0, Y1), abs(X1 - X0), abs(Y1 - Y0)

    # --- drawing

    def _text(self, text, size=11):
        key = (text, size)
        tex = self._labels.get(key)
        if tex is None:
            lab = CoreLabel(text=str(text), font_size=sp(size), bold=True)
            lab.refresh()
            tex = lab.texture
            if len(self._labels) > 2000:
                self._labels.clear()
            self._labels[key] = tex
        return tex

    def redraw(self, *_):
        self.canvas.clear()
        with self.canvas:
            Color(0.06, 0.06, 0.07, 1)
            Rectangle(pos=self.pos, size=self.size)
            if self.texture is None:
                return
            self.texture.mag_filter = 'nearest' if self.s > 2 else 'linear'
            Color(1, 1, 1, 1)
            X, Y, W, H = self.screen_rect(0, 0, self.img_w, self.img_h)
            uv = (1, 1, 0, 1, 0, 0, 1, 0) if self.turned else (0, 0, 1, 0, 1, 1, 0, 1)
            Rectangle(texture=self.texture, pos=(X, Y), size=(W, H), tex_coords=uv)
            if self.grid:
                self._draw_grid()
            if self.show_outlines:
                self._draw_outlines()
            self._draw_rejected()
            self._draw_marks()

    def _label(self, text, X, Y, size=11, colour=(1, 1, 1, 1), back=0.6):
        """Text with its bottom-left corner at screen (X, Y)."""
        tex = self._text(text, size)
        Color(0, 0, 0, back)
        Rectangle(pos=(X, Y), size=tex.size)
        Color(*colour)
        Rectangle(texture=tex, pos=(X, Y), size=tex.size)
        return tex

    def _draw_grid(self):
        """Every well of the plate with its name (dim where nothing was
        imaged), and the row letters and column numbers along the plate's
        left and top edges as it is drawn."""
        rows: dict = {}
        cols: dict = {}
        for g in self.grid:
            X, Y, W, H = self.screen_rect(g.cx - g.w / 2.0, g.cy - g.h / 2.0, g.w, g.h)
            if g.imaged:
                Color(0.0, 0.63, 1.0, 0.85)
            else:
                Color(0.45, 0.5, 0.58, 0.55)
            if g.shape == 'round':
                Line(ellipse=(X, Y, W, H), width=1.0)
            else:
                Line(rectangle=(X, Y, W, H), width=1.0)
            if W > dp(26):
                size = 12 if W > dp(70) else 10
                tex = self._text(g.name, size)
                colour = (1, 1, 1, 1) if g.imaged else (0.72, 0.76, 0.82, 0.9)
                self._label(g.name, X + (W - tex.width) / 2.0, Y + H - tex.height - dp(3),
                            size, colour, 0.45 if g.imaged else 0.25)
            r = rows.get(g.row)
            if r is None or X < r[0]:
                rows[g.row] = (X, Y + H / 2.0)
            c = cols.get(g.col)
            if c is None or Y + H > c[1]:
                cols[g.col] = (X + W / 2.0, Y + H)
        for row, (X, Yc) in rows.items():
            name = _row_letters(row)
            tex = self._text(name, 13)
            self._label(name, X - tex.width - dp(6), Yc - tex.height / 2.0, 13,
                        (1.0, 0.9, 0.5, 1), 0.5)
        for col, (Xc, Y) in cols.items():
            name = str(col + 1)
            tex = self._text(name, 13)
            self._label(name, Xc - tex.width / 2.0, Y + dp(4), 13, (1.0, 0.9, 0.5, 1), 0.5)

    def _draw_outlines(self):
        for cx, cy, w, h, shape in self.outlines:
            X, Y, W, H = self.screen_rect(cx - w / 2.0, cy - h / 2.0, w, h)
            Color(0.0, 0.63, 1.0, 0.8)
            if shape == 'round':
                Line(ellipse=(X, Y, W, H), width=1.1)
            else:
                Line(rectangle=(X, Y, W, H), width=1.1)
        for x, y, w, h, name, missing, *more in self.rects:
            if more and more[0]:
                continue                # rejected: drawn by _draw_rejected
            X, Y, W, H = self.screen_rect(x, y, w, h)
            if missing:
                Color(0.55, 0.55, 0.58, 0.7)
            else:
                Color(1.0, 0.78, 0.0, 0.85)
            Line(rectangle=(X, Y, W, H), width=1.0)
            if name and W > dp(46):
                tex = self._text(name, 10)
                Color(0, 0, 0, 0.55)
                Rectangle(pos=(X + dp(2), Y + H - tex.height - dp(2)), size=tex.size)
                if missing:
                    Color(0.7, 0.7, 0.7, 1)
                else:
                    Color(1.0, 0.85, 0.3, 1)
                Rectangle(texture=tex, pos=(X + dp(2), Y + H - tex.height - dp(2)),
                          size=tex.size)
        for x, y, name, *box in self.names:
            if self.grid and not box:
                continue                # (the plate's grid names the wells)
            if box:
                X, Y, W, H = self.screen_rect(x, y, box[0], box[1])
                Y = Y + H
            else:
                X, Y = self.to_screen(x, y)
            self._label(name, X, Y + dp(1), 12)
        if self.highlight is not None:
            x, y, w, h = self.highlight
            X, Y, W, H = self.screen_rect(x, y, w, h)
            Color(*ACCENT)
            Line(rectangle=(X, Y, W, H), width=2.0)

    def _cross_out(self, x, y, w, h, name):
        X, Y, W, H = self.screen_rect(x, y, w, h)
        if W < 2 or H < 2:
            return
        Color(0.04, 0.04, 0.05, 0.55)
        Rectangle(pos=(X, Y), size=(W, H))
        Color(OUT[0], OUT[1], OUT[2], 0.55)
        d = max(dp(14), (W + H) / 60.0)
        c = d
        while c < W + H:
            Line(points=[X + min(c, W), Y + max(c - W, 0.0),
                         X + max(c - H, 0.0), Y + min(c, H)], width=1.0)
            c += d
        Color(OUT[0], OUT[1], OUT[2], 0.95)
        Line(rectangle=(X, Y, W, H), width=1.3)
        Line(points=[X, Y, X + W, Y + H], width=1.3)
        Line(points=[X, Y + H, X + W, Y], width=1.3)
        if name and W > dp(46):
            tex = self._text(f'{name} rejected', 10)
            Color(0, 0, 0, 0.7)
            Rectangle(pos=(X + dp(2), Y + H - tex.height - dp(2)), size=tex.size)
            Color(1.0, 0.6, 0.55, 1)
            Rectangle(texture=tex, pos=(X + dp(2), Y + H - tex.height - dp(2)), size=tex.size)

    def _draw_rejected(self):
        """Rejected tiles and wells (drawn whether or not the outlines are
        shown), and the rectangle being drawn with Alt."""
        for x, y, w, h, name, _missing, *more in self.rects:
            if more and more[0]:
                self._cross_out(x, y, w, h, name)
        for x, y, w, h, name in self.wells_out:
            self._cross_out(x, y, w, h, name)
        if self.band is not None:
            x0, y0, x1, y1 = self.band
            X, Y, W, H = self.screen_rect(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
            Color(OUT[0], OUT[1], OUT[2], 1)
            Line(rectangle=(X, Y, W, H), width=1.5)

    def _draw_marks(self):
        """The region and the measuring line (drawn whether or not the
        outlines are shown)."""
        if self.region is not None:
            x0, y0, x1, y1 = self.region
            X, Y, W, H = self.screen_rect(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
            Color(0.2, 1.0, 0.4, 0.95)
            Line(rectangle=(X, Y, W, H), width=1.3)
        if self.line is not None:
            (x0, y0), (x1, y1) = self.line
            X0, Y0 = self.to_screen(x0, y0)
            X1, Y1 = self.to_screen(x1, y1)
            Color(0, 0, 0, 0.7)
            Line(points=[X0, Y0, X1, Y1], width=2.6)
            Color(1.0, 0.3, 0.9, 1)
            Line(points=[X0, Y0, X1, Y1], width=1.3)
            for X, Y in ((X0, Y0), (X1, Y1)):
                Line(circle=(X, Y, dp(4)), width=1.2)

    # --- the mouse

    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos):
            return False
        button = getattr(touch, 'button', 'left')
        if button in ('scrollup', 'scrolldown'):
            # Kivy reports wheel-forward as 'scrolldown': zoom in.
            f = 1.25 if button == 'scrolldown' else 1 / 1.25
            if self.img_w:
                px, py = self._to_shown(*touch.pos)      # (zoomed about the pointer)
                fit = min(self.width / self.img_w, self.height / self.img_h)
                self.s = min(max(self.s * f, fit * 0.25), 64.0)
                self.ox = touch.x - self.x - px * self.s
                self.oy = self.top - touch.y - py * self.s
                self.redraw()
            return True
        if button == 'right':
            if self.on_back is not None:
                self.on_back()
            return True
        touch.grab(self)
        self._down = (touch.x, touch.y, self.ox, self.oy)
        try:
            mods = set(_window().modifiers)
        except Exception:
            mods = set()
        self._drag = 'pan'
        if self.img_w and 'shift' in mods:
            self._drag = 'region'
        elif self.img_w and 'ctrl' in mods:
            self._drag = 'line'
        elif self.img_w and self.reject_mode and 'alt' in mods:
            self._drag = 'reject'
        return True

    def on_touch_move(self, touch):
        if touch.grab_current is not self or self._down is None:
            return False
        x0, y0, ox, oy = self._down
        if self._drag == 'pan':
            self.ox = ox + (touch.x - x0)
            self.oy = oy - (touch.y - y0)
        else:
            a = self.to_picture(x0, y0)
            b = self.to_picture(*touch.pos)
            if self._drag == 'region':
                self.region = (a[0], a[1], b[0], b[1])
            elif self._drag == 'reject':
                self.band = (a[0], a[1], b[0], b[1])
            else:
                self.line = (a, b)
                if self.on_line is not None:
                    self.on_line(self.line)
        self.redraw()
        return True

    def on_touch_up(self, touch):
        if touch.grab_current is not self:
            return False
        touch.ungrab(self)
        down, self._down = self._down, None
        drag, self._drag = self._drag, 'pan'
        still = down is not None and abs(touch.x - down[0]) + abs(touch.y - down[1]) < dp(5)
        if drag == 'region':
            if still:
                self.region = None
            if self.on_region is not None:
                self.on_region(self.region)
            self.redraw()
        elif drag == 'line':
            if still:
                self.line = None
            if self.on_line is not None:
                self.on_line(self.line)
            self.redraw()
        elif drag == 'reject':
            band, self.band = self.band, None
            if still or band is None:
                if self.on_reject is not None:
                    self.on_reject(*self.to_picture(*touch.pos))
            elif self.on_reject_rect is not None:
                self.on_reject_rect(band)
            self.redraw()
        elif still and self.img_w:
            if self.reject_mode and self.on_reject is not None:
                self.on_reject(*self.to_picture(*touch.pos))
            elif self.on_pick is not None:
                self.on_pick(*self.to_picture(*touch.pos), touch.is_double_tap)
        return True


class HistogramView(Widget):
    """Counts of the shown colour's values (log scale), with the black and
    white points of the display marked; a click or drag moves the nearer of
    the two (``on_range(lo, hi)``)."""

    def __init__(self, on_range=None, **kw):
        super().__init__(**kw)
        self.on_range = on_range
        self.counts = None
        self.e0, self.e1 = 0.0, 1.0
        self.lo, self.hi = 0.0, 1.0
        self.tint = (1.0, 1.0, 1.0)
        self._which = None
        self.bind(pos=lambda *_: self.redraw(), size=lambda *_: self.redraw())

    def set_data(self, counts, edges, tint=(1.0, 1.0, 1.0)):
        self.counts = None if counts is None else np.asarray(counts)
        if edges is not None and len(edges) > 1:
            self.e0, self.e1 = float(edges[0]), float(edges[-1])
        self.tint = tint
        self.redraw()

    def set_range(self, lo, hi):
        self.lo, self.hi = float(lo), float(hi)
        self.redraw()

    def _x_of(self, v):
        return self.x + (float(v) - self.e0) / max(self.e1 - self.e0, 1e-9) * self.width

    def _value_at(self, X):
        f = min(max((X - self.x) / max(self.width, 1.0), 0.0), 1.0)
        return self.e0 + f * (self.e1 - self.e0)

    def redraw(self):
        self.canvas.clear()
        with self.canvas:
            Color(*PANEL)
            Rectangle(pos=self.pos, size=self.size)
            if self.counts is None or not len(self.counts) or self.height < 4:
                return
            logs = np.log10(1.0 + self.counts.astype(np.float64))
            peak = float(logs.max()) or 1.0
            n = len(logs)
            bw = self.width / n
            r, g, b = (0.25 + 0.75 * float(c) for c in self.tint)
            Color(r, g, b, 1)
            for i in np.nonzero(logs)[0]:
                Rectangle(pos=(self.x + i * bw, self.y),
                          size=(max(bw, 1.0), logs[i] / peak * (self.height - dp(2))))
            for v, col in ((self.lo, (1, 1, 1, 0.95)), (self.hi, ACCENT)):
                X = min(max(self._x_of(v), self.x), self.right)
                Color(0, 0, 0, 0.6)
                Line(points=[X, self.y, X, self.top], width=2.0)
                Color(*col)
                Line(points=[X, self.y, X, self.top], width=1.1)
            Color(*TXT_DIM)
            for text, right in ((f'{self.e0:.0f}', False), (f'{self.e1 - 1:.0f}', True)):
                tex = _text_texture(text, 9)
                Rectangle(texture=tex, size=tex.size,
                          pos=(self.right - tex.width - dp(2) if right else self.x + dp(2),
                               self.top - tex.height - dp(1)))

    def _move(self, touch):
        v = self._value_at(touch.x)
        if self._which == 'lo':
            self.lo = min(v, self.hi - 1.0)
        else:
            self.hi = max(v, self.lo + 1.0)
        self.redraw()
        if self.on_range is not None:
            self.on_range(self.lo, self.hi)

    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos) or self.counts is None:
            return False
        if getattr(touch, 'button', 'left') != 'left':
            return False
        v = self._value_at(touch.x)
        self._which = 'lo' if abs(v - self.lo) <= abs(v - self.hi) else 'hi'
        touch.grab(self)
        self._move(touch)
        return True

    def on_touch_move(self, touch):
        if touch.grab_current is not self:
            return False
        self._move(touch)
        return True

    def on_touch_up(self, touch):
        if touch.grab_current is not self:
            return False
        touch.ungrab(self)
        return True


class ProfilePlot(Widget):
    """The values along the measuring line: one curve per colour, in its
    tint, on one scale."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.curves = []                # (name, distances, values, tint)
        self.x_label = ''
        self.bind(pos=lambda *_: self.redraw(), size=lambda *_: self.redraw())

    def set_data(self, curves, x_label=''):
        self.curves = list(curves or ())
        self.x_label = x_label
        self.redraw()

    def redraw(self):
        self.canvas.clear()
        with self.canvas:
            Color(*PANEL)
            Rectangle(pos=self.pos, size=self.size)
            if not self.curves or self.width < dp(40) or self.height < dp(30):
                return
            vals = np.concatenate([np.asarray(v, dtype=np.float64) for _n, _d, v, _t in self.curves])
            vals = vals[np.isfinite(vals)]
            if not vals.size:
                return
            lo, hi = float(vals.min()), float(vals.max())
            if hi <= lo:
                hi = lo + 1.0
            pad = dp(4)
            left = self.x + dp(44)
            bottom = self.y + dp(14)
            w = max(self.right - pad - left, 1.0)
            h = max(self.top - pad - bottom, 1.0)
            Color(0.35, 0.36, 0.40, 1)
            Line(rectangle=(left, bottom, w, h), width=1.0)
            for _name, d, v, tint in self.curves:
                d = np.asarray(d, dtype=np.float64)
                v = np.asarray(v, dtype=np.float64)
                if d.size < 2:
                    continue
                step = max(int(math.ceil(d.size / 1500.0)), 1)
                d, v = d[::step], v[::step]
                span = float(d[-1] - d[0]) or 1.0
                r, g, b = (0.25 + 0.75 * float(c) for c in tint)
                Color(r, g, b, 1)
                run: list = []
                for dk, vk in zip(d, v):
                    if not math.isfinite(vk):
                        if len(run) >= 4:
                            Line(points=run, width=1.1)
                        run = []
                        continue
                    run.extend((left + (dk - d[0]) / span * w,
                                bottom + (vk - lo) / (hi - lo) * h))
                if len(run) >= 4:
                    Line(points=run, width=1.1)
            Color(*TXT_DIM)
            for text, X, Y in ((f'{hi:.5g}', self.x + dp(2), self.top - pad - dp(11)),
                               (f'{lo:.5g}', self.x + dp(2), bottom),
                               ('0', left, self.y), (self.x_label, None, self.y)):
                tex = _text_texture(text, 9)
                Rectangle(texture=tex, size=tex.size,
                          pos=(self.right - pad - tex.width if X is None else X, Y))


# ------------------------------------------------------------- the worker

class _Worker:
    """One thread that makes the pictures: only the newest request is done
    (a slider dragged over ten values makes one picture, not ten)."""

    def __init__(self, name='data-viewer'):
        self._pending = None
        self._cv = threading.Condition()
        self._stop = False
        self.busy = False
        threading.Thread(target=self._run, daemon=True, name=name).start()

    def submit(self, fn):
        with self._cv:
            self._pending = fn
            self._cv.notify()

    def stop(self):
        with self._cv:
            self._stop = True
            self._pending = None
            self._cv.notify()

    def _run(self):
        while True:
            with self._cv:
                while self._pending is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                fn, self._pending = self._pending, None
                self.busy = True
            try:
                fn()
            except Exception:
                pass
            finally:
                self.busy = False


def stats_table(stats: dict, heading: str = '') -> str:
    """``{colour: data_viewer.region_stats}`` as a table (fixed-width font)."""
    lines = [heading] if heading else []
    lines.append(f"{'':<7}{'min':>8}{'max':>8}{'mean':>10}{'median':>9}{'sd':>9}{'sat %':>8}")
    for c, s in stats.items():
        name = (c or 'grey')[:6]
        if not s or not s.get('n'):
            lines.append(f'{name:<7}  no samples')
            continue
        lines.append(f"{name:<7}{s['min']:>8.6g}{s['max']:>8.6g}{s['mean']:>10.5g}"
                     f"{s['median']:>9.6g}{s['std']:>9.4g}{s['saturated_pct']:>8.3g}")
    tops = sorted({s['top'] for s in stats.values() if s and s.get('top') is not None})
    if tops:
        lines.append('saturated: at ' + ' / '.join(f'{t:.0f}' for t in tops))
    return '\n'.join(lines)


# ------------------------------------------------------------- the window

class DataViewer:
    def __init__(self, app, folder: str | None = None):
        self.app = app
        self.cat: dv.Catalogue | None = None
        self.folder = ''
        self.mode = 'plate'
        self.group = ''
        self.site = ''
        self.product = ''
        self.picture: dv.Picture | None = None
        self.colour = ''
        self.composite_on = False
        self.composite_set: list[str] = []
        self.t_index = 0
        self.n_t = 1
        self.z = 0
        self.n_z = 1
        self.level = 'auto'
        self.method = 'auto'
        self.shading = 'none'
        self.run_label = None
        self.ranges: dict[str, tuple[float, float]] = {}
        self.gamma = 1.0           # display curve (dv.CURVES)
        self.auto: dict[str, bool] = {}
        self.data_top: dict[str, float] = {}
        self.shown = None               # (geometry, {colour: raw}, rgb, prm)
        self.region = None              # (x0, y0, x1, y1) of the picture shown
        self.line = None                # ((x0, y0), (x1, y1)) of the picture shown
        self._info_target = None        # (group, site): the tile last clicked
        self._info_on = False
        self.sel = dv.Selection()       # what is rejected in the folder open
        self._pic_sel: dict = {}        # picture file -> Selection (kept while open)
        self._sel_note = ''
        self._colours: list = []
        self.max_proj = False
        self.shade_on = True            # PROCESS: one flat field per channel divided out
        # (off by default, owner's rule 2026-12-22: what is made shows what
        # was acquired; switched on only when asked for)
        self.even_on = False            # PROCESS: each well evened out (meniscus)
        # (on: around a round well they are found from their repetition and
        # a picture without any is left as it is, even_out.well_petals)
        self.petals_on = True           # PROCESS: darkfield petals subtracted
        # PROCESS: each field flattened by Quark (lens / meniscus shading),
        # for the colours in flatten_set (owner's wish, 2026-12-21); ON by
        # default for brightfield and phase (2026-12-22: it removes each
        # tile's meniscus hot spot, which stitched showed as a double centre)
        self.flatten_on = True
        # PROCESS: the stitched picture swept for a gradient of the light,
        # where that applies (tile_sweep: decided from the picture)
        self.sweep_on = True
        # every well's brightness steadied through its timepoints (no flicker),
        # and the HTML report of what the processing did (owner, 2026-12-23)
        self.steady_on = True
        self.report_on = True
        # fluorescence: the transmitted light in it taken out against brightfield
        self.bleed_on = True
        # round wells: what every well shares at each tile place taken out
        self.shared_on = True
        self.flatten_model = 'auto'
        self.flatten_strength = 1.0
        self.flatten_set: set = set()
        self._flat_ev = None
        self._flat_chips: dict = {}
        self.view_set: list = []        # the channels shown (2+: a composite)
        self._chips: dict = {}
        self.denoise_level = 'off'      # PROCESS: enhance.DENOISE_LEVELS
        self.fuse_on = True             # PROCESS: darkfield + brightfield fused (BF+DF)
        # PROCESS: which products are made (all by default; the stitched
        # pictures always, the others are made from them).
        self.out_stitched = True        # 1_stitched_flattened kept
        self.out_composite = True       # 2_composite_slices
        self.out_lapses = True          # 3_timelapse_channels
        self.out_composite_lapse = True  # 4_composite_timelapse
        self._proc_chan_btns: dict = {}
        self.stitch_ref = 'auto'        # PROCESS: the colour the tiles are placed by
        self._last_out = ''             # the folder last processed into / videos went to
        self._seen: set = set()         # wells already shown stitched (no quick view first)
        self._cache_lock = threading.Lock()
        self._key_locks: dict = {}
        self._group_btns: dict = {}
        self._group_ticks: dict = {}
        self._site_ticks: dict = {}
        self._chan_btns: dict = {}
        self._inputs: list = []         # text boxes of the dialogs (keys are theirs)
        self._cache: dict = {}
        self._cache_order: list = []
        self._gen = 0
        self._an_gen = 0
        self._info_gen = 0
        self._waiting = False           # a picture has been asked for and is not shown yet
        self._quiet = False
        self._mouse = None
        self._play_ev = None
        self._play_rate = 2.0
        self._job: threading.Thread | None = None
        self._job_cancel = threading.Event()
        self.worker = _Worker()
        self.analyst = _Worker('data-viewer-measure')
        self.informer = _Worker('data-viewer-info')
        self.saver = _Worker('data-viewer-selection')
        self.prefetcher = _Worker('data-viewer-ahead')
        # (while playing: several timepoints made ahead at a time)
        from concurrent.futures import ThreadPoolExecutor
        self._play_pool = ThreadPoolExecutor(max_workers=PLAY_THREADS,
                                             thread_name_prefix='data-viewer-play')
        self._ahead_busy: set = set()
        self._ahead_lock = threading.Lock()
        self._play_gen = 0
        self._hover_trigger = Clock.create_trigger(self._hover, HOVER_S)
        self._build()
        self.popup.bind(on_dismiss=lambda *_: self._closed(), on_open=lambda *_: self._opened_window())
        if folder:
            Clock.schedule_once(lambda dt: self.open_path(folder), 0)
        else:
            Clock.schedule_once(lambda dt: self.choose_folder(), 0.2)

    # ------------------------------------------------------------ layout

    def _build(self):
        root = BoxLayout(orientation='vertical', spacing=dp(4), padding=dp(6))
        with root.canvas.before:
            Color(*BG)
            self._bg = Rectangle(pos=root.pos, size=root.size)
        root.bind(pos=lambda w, v: setattr(self._bg, 'pos', v),
                  size=lambda w, v: setattr(self._bg, 'size', v))

        top = BoxLayout(size_hint_y=None, height=dp(32), spacing=dp(6))
        top.add_widget(_button('Open folder...', self.choose_folder, accent=True,
                               size_hint_x=None, width=dp(110)))
        top.add_widget(_button('Open file...', self.choose_file, accent=True,
                               size_hint_x=None, width=dp(100)))
        top.add_widget(_button('Reload', lambda: self.open_path(self.folder),
                               size_hint_x=None, width=dp(70)))
        self.path_box = TextInput(
            text='', multiline=False, write_tab=False, font_size='12sp',
            hint_text='Path of a folder or a file: type or paste it and press Enter, '
                      'or drop a file or folder on the window',
            background_normal='', background_active='', background_color=PANEL2,
            foreground_color=TXT, hint_text_color=TXT_DIM, cursor_color=TXT,
            padding=(dp(6), dp(7), dp(6), dp(4)))
        self.path_box.bind(on_text_validate=lambda w: self.open_path(w.text))
        top.add_widget(self.path_box)
        # Processing starts from here too: this bar is always on screen.
        top.add_widget(_button('START processing...', self.process_all, accent=True,
                               size_hint_x=None, width=dp(150)))
        top.add_widget(_button('Close', lambda: self.popup.dismiss(),
                               size_hint_x=None, width=dp(80)))
        root.add_widget(top)

        self.middle = middle = BoxLayout(spacing=dp(6))
        middle.add_widget(self._left_panel())
        centre = BoxLayout(orientation='vertical', spacing=dp(4))
        modes = BoxLayout(size_hint_y=None, height=dp(28), spacing=dp(4))
        self.mode_buttons = {}
        for m, text in (('plate', 'Plate'), ('well', 'Well'), ('image', 'Image')):
            b = _toggle(text, lambda b, m=m: self.set_mode(m), group='dv_mode',
                        state='down' if m == self.mode else 'normal')
            self.mode_buttons[m] = b
            modes.add_widget(b)
        self.outline_btn = _toggle('Outlines', lambda b: self._outlines(b.state == 'down'),
                                   state='down', size_hint_x=None, width=dp(74))
        modes.add_widget(self.outline_btn)
        self.reject_btn = _toggle('Reject tiles', lambda b: self._reject_mode(b.state == 'down'),
                                  size_hint_x=None, width=dp(92))
        modes.add_widget(self.reject_btn)
        self.info_btn = _toggle('Info', lambda b: self._toggle_info(b.state == 'down'),
                                size_hint_x=None, width=dp(50))
        modes.add_widget(self.info_btn)
        modes.add_widget(_button('Temperature', self.show_temperature, size_hint_x=None,
                                 width=dp(92)))
        self.measure_btn = _toggle('Histogram', lambda b: self._toggle_strip(b.state == 'down'),
                                   size_hint_x=None, width=dp(80))
        modes.add_widget(self.measure_btn)
        modes.add_widget(_button('Fit', lambda: self.view.fit(), size_hint_x=None,
                                 width=dp(44)))
        modes.add_widget(_button('Back', self.back, size_hint_x=None, width=dp(50)))
        centre.add_widget(modes)
        # The channels shown: any one, any combination, or all (owner's wish,
        # 2026-12-21); two or more are shown as a composite.
        self.chip_bar = BoxLayout(size_hint_y=None, height=dp(30), spacing=dp(4))
        self.chip_bar.add_widget(_label('Show', dim=False, height=30, size_hint_x=None,
                                        width=dp(40)))
        self.chip_row = BoxLayout(spacing=dp(3), size_hint_x=None)
        self.chip_row.bind(minimum_width=self.chip_row.setter('width'))
        self.chip_bar.add_widget(self.chip_row)
        self.chip_bar.add_widget(_button('All', self.show_all_channels, size_hint_x=None,
                                         width=dp(44), height=dp(26)))
        self.chip_bar.add_widget(Widget())
        centre.add_widget(self.chip_bar)
        self.view = ImageView(on_pick=self.picked, on_back=self.back,
                              on_region=self._region_drawn, on_line=self._line_drawn,
                              on_reject=self._reject_click, on_reject_rect=self._reject_rect)
        centre.add_widget(self.view)
        for bar in self._play_bars():
            centre.add_widget(bar)
        self.readout = _label('Pointer over the picture: pixel, tile, stage position and '
                              'stored values.  Shift + drag: region.  Ctrl + drag: '
                              'measuring line (Esc clears).', dim=False, height=20)
        centre.add_widget(self.readout)
        self.info = _label('', dim=True, height=20)
        centre.add_widget(self.info)
        centre.add_widget(self._strip())
        middle.add_widget(centre)
        middle.add_widget(self._right_panel())
        root.add_widget(middle)
        self._toggle_strip(False)

        self.info_box = TextInput(
            text='', readonly=True, font_size='11sp', size_hint_x=None, width=dp(300),
            background_normal='', background_active='', background_color=PANEL,
            foreground_color=TXT, cursor_color=TXT)

        self.status = _label('', dim=True, height=22)
        root.add_widget(self.status)
        self.popup = ModalView(size_hint=(1, 1), auto_dismiss=False,
                               background_color=(0, 0, 0, 1))
        self.popup.add_widget(root)

    def _strip(self):
        """Under the picture: histogram, statistics, the line's profile."""
        self.strip = BoxLayout(size_hint_y=None, height=dp(124), spacing=dp(6))
        left = BoxLayout(orientation='vertical', size_hint_x=None, width=dp(300), spacing=dp(2))
        self.hist_label = _label('Histogram (log counts): drag in it to set black / white',
                                 height=16)
        left.add_widget(self.hist_label)
        self.hist = HistogramView(on_range=self._hist_range)
        left.add_widget(self.hist)
        self.strip.add_widget(left)
        self.stats_label = Label(text='', color=TXT, font_size='10.5sp', font_name=MONO,
                                 halign='left', valign='top')
        self.stats_label.bind(size=lambda w, v: setattr(w, 'text_size', v))
        self.strip.add_widget(self.stats_label)
        right = BoxLayout(orientation='vertical', size_hint_x=None, width=dp(340), spacing=dp(2))
        self.line_label = _label('Measuring line: Ctrl + drag in the picture', height=16)
        right.add_widget(self.line_label)
        self.plot = ProfilePlot()
        right.add_widget(self.plot)
        self.strip.add_widget(right)
        return self.strip

    def _slice_strip(self):
        """A row of small numbered buttons that scrolls sideways (one per
        timepoint or z plane: pressed, it is rejected / taken back)."""
        row = BoxLayout(size_hint_x=None, spacing=dp(2))
        row.bind(minimum_width=row.setter('width'))
        sv = ScrollView(do_scroll_y=False, do_scroll_x=True, bar_width=dp(4),
                        size_hint_y=None, height=dp(32))
        sv.add_widget(row)
        return sv, row

    def _scroll_list(self):
        grid = GridLayout(cols=1, size_hint_y=None, spacing=dp(2))
        grid.bind(minimum_height=grid.setter('height'))
        sv = ScrollView(do_scroll_x=False, bar_width=dp(6))
        sv.add_widget(grid)
        return sv, grid

    def _left_panel(self):
        box = BoxLayout(orientation='vertical', size_hint_x=None, width=dp(210),
                        spacing=dp(4))
        self.run_spinner = _spinner([], '', self._run_picked)
        self.run_row = _row(_label('Run', height=28, size_hint_x=None, width=dp(36)),
                            self.run_spinner)
        box.add_widget(self.run_row)
        box.add_widget(_label('Wells / groups'))
        sv, self.group_list = self._scroll_list()
        box.add_widget(sv)
        self.site_label = _label('Positions of the well')
        box.add_widget(self.site_label)
        sv, self.site_list = self._scroll_list()
        box.add_widget(sv)
        box.add_widget(_label('Stitched pictures and other files'))
        sv, self.product_list = self._scroll_list()
        sv.size_hint_y = 0.5
        box.add_widget(sv)
        return box

    def _section(self, box, title: str):
        """A heading in a tab: a thin line and a bold title."""
        box.add_widget(Widget(size_hint_y=None, height=dp(4)))
        lab = _label(title.upper(), dim=False, height=20, bold=True)
        box.add_widget(lab)
        return lab

    def _tab_scroll(self):
        box = BoxLayout(orientation='vertical', size_hint_y=None, spacing=dp(4),
                        padding=(0, 0, dp(8), dp(6)))
        box.bind(minimum_height=box.setter('height'))
        sv = ScrollView(do_scroll_x=False, bar_width=dp(6), effect_cls='ScrollEffect')
        sv.add_widget(box)
        return sv, box

    def _right_panel(self):
        """Three tabs (owner's wish, 2026-12-21: easy, little room): VIEW
        (brightness, how it is shown, rejecting), PROCESS (channels, field
        correction with Quark's flattening, what is made, Preview / START)
        and EXPORT (videos, picture). Job progress and Stop under them."""
        col = BoxLayout(orientation='vertical', size_hint_x=None, width=dp(290),
                        spacing=dp(4))
        tabs = BoxLayout(size_hint_y=None, height=dp(30), spacing=dp(2))
        self.tab_buttons = {}
        for key, text in (('view', 'View'), ('process', 'Process'), ('export', 'Export')):
            b = _toggle(text, lambda b, k=key: self.show_tab(k), group='dv_tab',
                        state='down' if key == 'view' else 'normal', height=dp(30))
            b.bold = True
            self.tab_buttons[key] = b
            tabs.add_widget(b)
        col.add_widget(tabs)
        self.tab_area = BoxLayout()
        col.add_widget(self.tab_area)
        self.tabs = {'view': self._view_tab(), 'process': self._process_tab(),
                     'export': self._export_tab()}
        self.tab_area.add_widget(self.tabs['view'])
        self.job_label = _label('', wrap=True)
        col.add_widget(self.job_label)
        col.add_widget(_row(_button('Stop job', self.stop_job),
                            _button('Open output folder', self.open_output)))
        return col

    def show_tab(self, key: str):
        if key not in self.tabs:
            return
        self.tab_area.clear_widgets()
        self.tab_area.add_widget(self.tabs[key])
        for k, b in self.tab_buttons.items():
            b.state = 'down' if k == key else 'normal'

    def _view_tab(self):
        sv, box = self._tab_scroll()
        self._section(box, 'Brightness')
        self.colour_spinner = _spinner([], '', self._colour_picked)
        box.add_widget(_row(_label('Of', height=28, size_hint_x=None, width=dp(30)),
                            self.colour_spinner))
        self.lo_slider = Slider(min=0, max=4095, value=0, size_hint_y=None, height=dp(24))
        self.hi_slider = Slider(min=0, max=4095, value=4095, size_hint_y=None, height=dp(24))
        for s in (self.lo_slider, self.hi_slider):
            s.bind(value=lambda *_: self._brightness_moved())
        self.range_label = _label('')
        box.add_widget(_row(_label('black', height=24, size_hint_x=None, width=dp(36)),
                            self.lo_slider, height=24))
        box.add_widget(_row(_label('white', height=24, size_hint_x=None, width=dp(36)),
                            self.hi_slider, height=24))
        box.add_widget(_row(self.range_label, _button('Auto', self._auto_pressed,
                                                      size_hint_x=None, width=dp(60))))
        # Display curve (the view, the smooth player and PNG exports only).
        self.curve_spinner = _spinner(list(dv.CURVES), 'Linear', self._curve_picked)
        box.add_widget(_row(_label('Curve', height=28, size_hint_x=None, width=dp(44)),
                            self.curve_spinner))

        self._section(box, 'Shown as')
        self.shading_spinner = _spinner(
            [dv.SHADING_LABELS[m] for m in dv.SHADING_MODES], dv.SHADING_LABELS['none'],
            self._shading_picked)
        box.add_widget(_label('Shading (the view only)'))
        box.add_widget(self.shading_spinner)
        self.method_spinner = _spinner(
            [dv.STITCH_LABELS[m] for m in dv.STITCH_METHODS], dv.STITCH_LABELS['auto'],
            self._method_picked)
        box.add_widget(_label('Stitching (Well view)'))
        box.add_widget(self.method_spinner)
        self.level_spinner = _spinner(['auto'], 'auto', self._level_picked)
        box.add_widget(_row(_label('Detail level', height=28, size_hint_x=None,
                                   width=dp(80)), self.level_spinner))

        self._section(box, 'Rejecting (the data is not changed)')
        self.t_rej_btn = _button('Reject the timepoint shown', lambda: self.reject_t())
        box.add_widget(self.t_rej_btn)
        self.t_scroll, self.t_strip = self._slice_strip()
        box.add_widget(self.t_scroll)
        self.z_rej_btn = _button('Reject the z plane shown', lambda: self.reject_z())
        box.add_widget(self.z_rej_btn)
        self.z_scroll, self.z_strip = self._slice_strip()
        box.add_widget(self.z_scroll)
        box.add_widget(_label('Tiles: "Reject tiles" above the picture, then click them.',
                              wrap=True))
        self.sel_label = _label('nothing rejected', wrap=True)
        box.add_widget(self.sel_label)
        box.add_widget(_row(_button('All tiles back', self.tiles_back),
                            _button('Clear all', self.clear_rejections)))
        return sv

    def _process_tab(self):
        quark_ok = dv.quark_stitch.available()
        outer = BoxLayout(orientation='vertical', spacing=dp(4))
        sv, box = self._tab_scroll()
        outer.add_widget(sv)

        self._section(box, 'Channels in the files')
        self.comp_row = GridLayout(cols=3, size_hint_y=None, height=dp(28), spacing=dp(2))
        box.add_widget(self.comp_row)
        self.chan_label = _label('', wrap=True)
        box.add_widget(self.chan_label)
        self.ref_spinner = _spinner([REF_AUTO], REF_AUTO, self._ref_picked)
        box.add_widget(_row(_label('Stitch on', height=28, size_hint_x=None, width=dp(62)),
                            self.ref_spinner))

        self._section(box, 'Field correction (every tile)')
        self.flat_btn = _toggle('Flatten each field (lens / meniscus)',
                                lambda b: self._flatten_on(b.state == 'down'),
                                state='down' if (self.flatten_on and quark_ok) else 'normal')
        self.flat_btn.disabled = not quark_ok
        box.add_widget(self.flat_btn)
        self.flat_box = BoxLayout(orientation='vertical', size_hint_y=None, spacing=dp(4))
        self.flat_box.bind(minimum_height=self.flat_box.setter('height'))
        self.flat_model_spinner = _spinner(
            [lab for _m, lab in dv.quark_stitch.FLAT_MODELS],
            dv.quark_stitch.FLAT_LABELS[self.flatten_model], self._flatten_model)
        self.flat_box.add_widget(_row(_label('Shape', height=28, size_hint_x=None,
                                             width=dp(54)), self.flat_model_spinner))
        self.flat_strength = Slider(min=0.0, max=dv.quark_stitch.MAX_STRENGTH, step=0.05,
                                    value=self.flatten_strength, size_hint_y=None,
                                    height=dp(24))
        self.flat_strength_label = _label(f'{self.flatten_strength:.2f}', height=24,
                                          size_hint_x=None, width=dp(36))
        self.flat_strength.bind(value=lambda *_: self._flatten_strength_moved())
        self.flat_box.add_widget(_row(_label('Strength', height=24, size_hint_x=None,
                                             width=dp(54)), self.flat_strength,
                                      self.flat_strength_label, height=24))
        self.flat_box.add_widget(_label('Colours flattened:'))
        self.flat_chan_row = GridLayout(cols=3, size_hint_y=None, height=dp(28),
                                        spacing=dp(2))
        self.flat_box.add_widget(self.flat_chan_row)
        box.add_widget(self.flat_box)
        self.flat_note = _label('' if quark_ok else
                                'Quark is not installed here: ' +
                                dv.quark_stitch.why_unavailable(), wrap=True)
        box.add_widget(self.flat_note)
        self.shade_btn = _toggle('One flat field for the run (other colours)',
                                 lambda b: self._shade(b.state == 'down'),
                                 state='down' if self.shade_on else 'normal')
        box.add_widget(self.shade_btn)
        self.petals_btn = _toggle('Darkfield petals removed',
                                  lambda b: self._petals(b.state == 'down'),
                                  state='down' if self.petals_on else 'normal')
        box.add_widget(self.petals_btn)
        self.shared_btn = _toggle('Round wells: pattern shared by all wells removed',
                                  lambda b: self._shared(b.state == 'down'),
                                  state='down' if self.shared_on else 'normal')
        box.add_widget(self.shared_btn)
        self.bleed_btn = _toggle('Fluorescence: transmitted light removed (against BF)',
                                 lambda b: self._bleed(b.state == 'down'),
                                 state='down' if self.bleed_on else 'normal')
        box.add_widget(self.bleed_btn)
        self._section(box, 'After stitching')
        self.sweep_btn = _toggle('Sweep gradients (automatic, where it applies)',
                                 lambda b: self._sweep(b.state == 'down'),
                                 state='down' if self.sweep_on else 'normal')
        box.add_widget(self.sweep_btn)
        self.even_btn = _toggle('Even out each well (meniscus, hot spots)',
                                lambda b: self._even(b.state == 'down'),
                                state='down' if self.even_on else 'normal')
        box.add_widget(self.even_btn)
        self.denoise_spinner = _spinner(enhance.DENOISE_NAMES, self.denoise_level,
                                        self._denoise)
        box.add_widget(_row(_label('Denoise', height=28, size_hint_x=None, width=dp(62)),
                            self.denoise_spinner))
        self.fuse_btn = _toggle('Darkfield + brightfield fused (adds BF+DF)',
                                lambda b: self._fuse(b.state == 'down'),
                                state='down' if self.fuse_on else 'normal')
        box.add_widget(self.fuse_btn)
        self.steady_btn = _toggle('Steady brightness through the timepoints (no flicker)',
                                  lambda b: setattr(self, 'steady_on', b.state == 'down'),
                                  state='down' if self.steady_on else 'normal')
        box.add_widget(self.steady_btn)

        self._section(box, 'Files made (raw data never changed)')
        self.out_stitch_btn = _toggle('1  Stitched picture per well and timepoint',
                                      lambda b: self._outputs(stitched=b.state == 'down'),
                                      state='down')
        self.out_comp_btn = _toggle('2  Composite slices (2+ channels)',
                                    lambda b: self._outputs(composite=b.state == 'down'),
                                    state='down')
        self.out_lapse_btn = _toggle('3  Time-lapse per channel per well',
                                     lambda b: self._outputs(lapses=b.state == 'down'),
                                     state='down')
        self.out_clapse_btn = _toggle('4  Composite time-lapse (2+ channels)',
                                      lambda b: self._outputs(clapse=b.state == 'down'),
                                      state='down')
        self.report_btn = _toggle('Report of what was done (HTML, for methods / RO-Crate)',
                                  lambda b: setattr(self, 'report_on', b.state == 'down'),
                                  state='down' if self.report_on else 'normal')
        for b in (self.out_stitch_btn, self.out_comp_btn, self.out_lapse_btn,
                  self.out_clapse_btn, self.report_btn):
            b.halign = 'left'
            b.bind(size=lambda w, v: setattr(w, 'text_size', (v[0] - dp(10), None)))
            box.add_widget(b)

        # Always on screen at the bottom of the tab.
        self.preview_btn = _toggle('Preview', lambda b: self._preview_toggle(b.state == 'down'),
                                   height=dp(32))
        outer.add_widget(_row(self.preview_btn,
                              _label('this well, this timepoint, as it will be made',
                                     wrap=True), height=32))
        go = _button('START processing (all wells, all timepoints)...', self.process_all,
                     accent=True, height=dp(36))
        outer.add_widget(_row(go, height=36))
        self._paint_flatten()
        return outer

    def _export_tab(self):
        sv, box = self._tab_scroll()
        self._section(box, 'Video or time-lapse TIFF')
        box.add_widget(_label('One per well, the channels shown above the picture as a '
                              'composite, with the PROCESS settings.', wrap=True))
        names = [n for n, f in VIDEO_FORMATS
                 if f in vt.offered() or (f == 'hyperstack' and 'tiff' in vt.offered())] or ['-']
        self.fmt_spinner = _spinner(names, names[0])
        self.fps_spinner = _spinner(VIDEO_SPEEDS, '5', size_hint_x=None, width=dp(50))
        box.add_widget(_row(_label('Format', height=28, size_hint_x=None, width=dp(48)),
                            self.fmt_spinner))
        box.add_widget(_row(_label('Speed', height=28, size_hint_x=None, width=dp(48)),
                            self.fps_spinner,
                            _label('frames per s', height=28)))
        self.what_spinner = _spinner([WHAT_ONE, WHAT_ALL], WHAT_ONE)
        box.add_widget(_row(_label('Wells', height=28, size_hint_x=None, width=dp(48)),
                            self.what_spinner))
        box.add_widget(_row(_button('START video(s)...', self.make_videos, accent=True,
                                    height=dp(34)), height=34))
        self._section(box, 'Picture')
        box.add_widget(_row(_button('Save the view as PNG', lambda: self.export('png'))))
        self._section(box, 'Report')
        box.add_widget(_label('What the files are and how they were processed, step by step, '
                              'with the metadata of every acquired image (also as JSON): '
                              'an HTML page in the processed folder, opened in the browser '
                              'to read or print.', wrap=True))
        box.add_widget(_row(_button('Processing report (HTML)...', self.make_report,
                                    height=dp(34)), height=34))
        return sv

    # ------------------------------------------------- channels and playing

    def _chip(self, colour: str, on: bool, cb):
        """A channel's toggle in its own colour (on: filled, off: dim)."""
        tint = dv.tint_of(colour) if colour else (0.6, 0.6, 0.6)
        b = ToggleButton(text=colour or '-', state='down' if on else 'normal',
                         background_normal='', background_down='', font_size='12sp',
                         bold=True, size_hint=(None, None), size=(dp(64), dp(26)))

        def paint(*_):
            if b.state == 'down':
                b.background_color = (0.25 + 0.6 * tint[0], 0.25 + 0.6 * tint[1],
                                      0.25 + 0.6 * tint[2], 1)
                b.color = (0.05, 0.05, 0.05, 1) if sum(tint) > 1.2 else TXT
            else:
                b.background_color = PANEL2
                b.color = TXT_DIM
        b.bind(state=paint)
        paint()
        b.bind(on_release=lambda *_: cb(colour, b.state == 'down'))
        return b

    def _fill_chips(self, colours):
        """The channels above the picture: any one, any combination or all
        of them shown (two or more: a composite)."""
        self.chip_row.clear_widgets()
        self._chips = {}
        if len(colours) <= 1:
            self.chip_bar.height, self.chip_bar.opacity = 0, 0
            return
        self.chip_bar.height, self.chip_bar.opacity = dp(30), 1
        for c in colours:
            b = self._chip(c, c in self.view_set, self._chip_pressed)
            self._chips[c] = b
            self.chip_row.add_widget(b)

    def _chip_pressed(self, colour: str, on: bool):
        if on and colour not in self.view_set:
            self.view_set.append(colour)
        elif not on and colour in self.view_set:
            if len(self.view_set) == 1:         # (one is always shown)
                self._chips[colour].state = 'down'
                return
            self.view_set.remove(colour)
        self._view_set_changed()

    def show_all_channels(self):
        self.view_set = list(self._colours)
        self._view_set_changed()

    def show_only(self, colour: str):
        self.view_set = [colour]
        self._view_set_changed()

    def _view_set_changed(self):
        order = list(self._colours)
        self.view_set = [c for c in order if c in self.view_set] or order[:1]
        for c, b in self._chips.items():
            b.state = 'down' if c in self.view_set else 'normal'
        self.composite_on = len(self.view_set) > 1
        self.composite_set = list(self.view_set)
        if self.colour not in self.view_set and self.view_set:
            self.colour = self.view_set[0]
            self._quiet = True
            self.colour_spinner.text = self.colour
            self._quiet = False
            self._sync_brightness()
        self.colour_spinner.values = list(self.view_set)
        self.request(keep_view=True)

    def _play_bars(self):
        """Under the picture: the timepoint (play, step, slider, time, speed,
        the smooth player) and, for a z-stack, the plane."""
        self.play_btn = _toggle('Play', lambda b: self.play(b.state == 'down'),
                                size_hint_x=None, width=dp(64))
        self.play_btn.bold = True
        self.t_slider = Slider(min=0, max=1, step=1, value=0, size_hint_y=None,
                               height=dp(30))
        self.t_slider.bind(value=lambda *_: self._slider_moved())
        self.t_label = _label('', dim=False, height=30, size_hint_x=None, width=dp(190))
        self.rate_spinner = _spinner(PLAY_RATES, '2', self._rate_picked, size_hint_x=None,
                                     width=dp(52))
        self.t_bar = _row(self.play_btn,
                          _button('<', lambda: self.step_time(-1), size_hint_x=None,
                                  width=dp(30)),
                          self.t_slider,
                          _button('>', lambda: self.step_time(1), size_hint_x=None,
                                  width=dp(30)),
                          self.t_label, self.rate_spinner,
                          _label('/s', height=30, size_hint_x=None, width=dp(18)),
                          _button('Smooth player...', lambda: self.open_player(),
                                  size_hint_x=None, width=dp(118)),
                          height=30)
        self.z_slider = Slider(min=0, max=1, step=1, value=0, size_hint_y=None,
                               height=dp(28))
        self.z_slider.bind(value=lambda *_: self._slider_moved())
        self.z_label = _label('', dim=False, height=28, size_hint_x=None, width=dp(190))
        self.max_btn = _toggle('Max projection', lambda b: self._max_proj(b.state == 'down'),
                               size_hint_x=None, width=dp(118))
        self.z_bar = _row(_label('  Z plane', dim=False, height=28, size_hint_x=None,
                                 width=dp(64)),
                          self.z_slider, self.z_label, self.max_btn, height=28)
        return self.t_bar, self.z_bar

    def _show_play_bars(self):
        for bar, n, h in ((self.t_bar, self.n_t, 30), (self.z_bar, self.n_z, 28)):
            on = n > 1
            bar.height = dp(h) if on else 0
            bar.opacity = 1 if on else 0
            bar.disabled = not on

    # ------------------------------------------------- field flattening

    def _flatten_spec(self):
        if not (self.flatten_on and dv.quark_stitch.available()):
            return None
        return {'model': self.flatten_model, 'strength': round(self.flatten_strength, 2),
                'colours': [c for c in self._colours if c in self.flatten_set]}

    def _paint_flatten(self):
        on = bool(self.flatten_on and dv.quark_stitch.available())
        self.flat_box.opacity = 1 if on else 0.35
        self.flat_box.disabled = not on
        self.flat_chan_row.clear_widgets()
        self._flat_chips = {}
        for c in self._colours:
            b = self._chip(c, c in self.flatten_set, self._flatten_chip)
            self._flat_chips[c] = b
            self.flat_chan_row.add_widget(b)
        self.flat_chan_row.height = dp(30) * max((len(self._colours) + 2) // 3, 1)
        if dv.quark_stitch.available():
            spec = self._flatten_spec()
            self.flat_note.text = (
                'Each tile\'s own lens / meniscus shading divided out by Quark before '
                'stitching, in the Preview, the processed files and the videos.'
                if spec and spec['colours'] else
                'Tick the colours to flatten.' if on else '')

    def _flatten_changed(self):
        self._paint_flatten()
        if self.mode == 'preview':
            self.request(keep_view=True)

    def _flatten_on(self, on: bool):
        self.flatten_on = on
        if on and not self.flatten_set:
            self.flatten_set = dv.flatten_colours(self._colours) or list(self._colours[:1])
        self._flatten_changed()

    def _flatten_model(self, text):
        self.flatten_model = next((m for m, lab in dv.quark_stitch.FLAT_MODELS
                                   if lab == text), 'auto')
        self._flatten_changed()

    def _flatten_strength_moved(self):
        self.flatten_strength = float(self.flat_strength.value)
        self.flat_strength_label.text = f'{self.flatten_strength:.2f}'
        # (the preview is made again once the slider rests)
        if self._flat_ev is not None:
            self._flat_ev.cancel()
        self._flat_ev = Clock.schedule_once(lambda dt: self._flatten_changed(), 0.6)

    def _flatten_chip(self, colour: str, on: bool):
        if on:
            self.flatten_set.add(colour)
        else:
            self.flatten_set.discard(colour)
        self._flatten_changed()

    def _preview_toggle(self, on: bool):
        """Preview on: the well as it will be made; off: back to it as stored."""
        if on:
            self.preview()
            if self.mode != 'preview':
                self.preview_btn.state = 'normal'
        elif self.mode == 'preview':
            self.set_mode('well')


    # ------------------------------------------------------------ status

    def say(self, text: str):
        Clock.schedule_once(lambda dt: setattr(self.status, 'text', str(text)), 0)

    def say_job(self, text: str):
        Clock.schedule_once(lambda dt: setattr(self.job_label, 'text', str(text)), 0)

    # ------------------------------------------------------------ the window's events

    def _opened_window(self):
        """Pointer, keys and dropped files come to the viewer while it is
        open (bound last, so asked first)."""
        try:
            w = _window()
            w.bind(mouse_pos=self._on_mouse, on_key_down=self._key_down)
            for name in ('on_drop_file', 'on_dropfile'):
                try:
                    w.bind(**{name: self._dropped})
                    break
                except Exception:
                    continue
        except Exception as e:
            self.say(f'No pointer readout or file drop ({e})')

    def _closed(self):
        self.play(False)
        for w in (self.worker, self.analyst, self.informer, self.saver, self.prefetcher):
            w.stop()
        self._play_gen += 1
        try:
            self._play_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        self._job_cancel.set()
        try:
            w = _window()
            w.unbind(mouse_pos=self._on_mouse, on_key_down=self._key_down)
            for name in ('on_drop_file', 'on_dropfile'):
                try:
                    w.unbind(**{name: self._dropped})
                except Exception:
                    pass
        except Exception:
            pass

    def _dropped(self, window, filename, *args):
        """A file or folder dropped on the window (``on_drop_file``)."""
        path = filename.decode('utf-8', 'replace') if isinstance(filename, bytes) else str(filename)
        Clock.schedule_once(lambda dt: self.open_path(path), 0)
        return True

    def _typing(self) -> bool:
        return bool(self.path_box.focus or self.info_box.focus
                    or any(w.focus for w in self._inputs))

    def _key_down(self, window, key, *args):
        """Esc clears the measuring line and the region; the arrows step time
        (left / right) and z (up / down); Space plays. These keys stop here:
        behind the viewer the arrows and PgUp / PgDn move the stage."""
        if self._typing():
            return False
        if key == K_ESC:
            self.clear_marks()
            return True
        if key in (K_LEFT, K_RIGHT):
            self.step_time(1 if key == K_RIGHT else -1)
            return True
        if key in (K_UP, K_DOWN):
            self.step_z(1 if key == K_UP else -1)
            return True
        if key in (K_PGUP, K_PGDN):
            return True
        if key == K_SPACE:
            self.play(self._play_ev is None)
            return True
        return False

    # ------------------------------------------------------------ opening

    def _ask(self, kind: str, start: str, title: str | None = None):
        """Windows' own folder or file window; None when it cannot be shown
        (the caller then shows Kivy's), '' when it was closed."""
        try:
            import tkinter
            from tkinter import filedialog
            tk = tkinter.Tk()
            tk.withdraw()
            tk.attributes('-topmost', True)
            initial = start if os.path.isdir(start) else None
            if kind == 'folder':
                path = filedialog.askdirectory(
                    parent=tk, mustexist=True, initialdir=initial,
                    title=title or 'A run, tile scan or other data folder')
            else:
                path = filedialog.askopenfilename(
                    parent=tk, initialdir=initial,
                    title='A picture, or a file of a run',
                    filetypes=[('Pictures', '*.tif *.tiff *.ome.tif *.ome.tiff *.png *.jpg *.jpeg'),
                               ('All files', '*.*')])
            tk.destroy()
        except Exception:
            return None
        return os.path.normpath(path) if path else ''

    def _start_dir(self) -> str:
        start = self.folder or getattr(self.app, 'output_dir', '') or ''
        if start and not os.path.isdir(start):
            start = os.path.dirname(start)
        return start

    def choose_folder(self):
        start = self._start_dir()
        path = self._ask('folder', start)
        if path is None:
            self._kivy_chooser(start, True)
        elif path:
            self.open_path(path)

    def choose_file(self):
        start = self._start_dir()
        path = self._ask('file', start)
        if path is None:
            self._kivy_chooser(start, False)
        elif path:
            self.open_path(path)

    def _kivy_chooser(self, start: str, folders: bool = True, then=None):
        from kivy.uix.filechooser import FileChooserListView
        box = BoxLayout(orientation='vertical', spacing=dp(4), padding=dp(6))
        chooser = FileChooserListView(
            path=start if os.path.isdir(start) else os.path.expanduser('~'),
            dirselect=True,
            filters=[] if folders else ['*.tif', '*.tiff', '*.png', '*.jpg', '*.jpeg', '*.zarr'])
        box.add_widget(chooser)
        pop = ModalView(size_hint=(0.7, 0.8))

        def use(*_):
            path = chooser.selection[0] if chooser.selection else chooser.path
            pop.dismiss()
            (then or self.open_path)(path)
        box.add_widget(_row(_button(('Use this folder' if then else 'Open this folder')
                                    if folders else 'Open', use, accent=True),
                            _button('Cancel', pop.dismiss)))
        pop.add_widget(box)
        pop.open()

    def open_path(self, path: str):
        """Open a folder, a ``.zarr`` store or one file (``data_viewer.open_path``)."""
        path = str(path or '').strip().strip('"').strip()
        if not path:
            return
        self.play(False)
        self.folder = path
        self.path_box.text = path
        self.path_box.focus = False
        self.say(f'Reading {path}...')
        self._gen += 1
        gen = self._gen
        self._waiting = False

        def work():
            try:
                res = dv.open_path(path, status_cb=self.say)
            except Exception as e:
                self.say(f'Could not open {path}: {e}')
                return
            try:
                sel = dv.Selection.load(res.cat.root)
            except Exception:
                sel = dv.Selection()
            Clock.schedule_once(lambda dt: self._catalogue_ready(res.cat, gen, res, sel), 0)
        self.worker.submit(work)

    def load_folder(self, folder: str):
        self.open_path(folder)

    def _set_controls(self, colours, n_t: int, n_z: int, levels: int, t: int = 0):
        """The colour, composite, timepoint, z and level controls for what is
        open now (a run, or a picture file); brightness back to automatic."""
        self._quiet = True
        colours = list(colours)
        sel = self._selection()
        same = colours == self._colours
        self._colours = colours
        # The channels shown: kept when the same channels come again (the
        # next well of a run), else all of them (owner's wish, 2026-12-21).
        if not same or not self.view_set:
            self.view_set = list(colours)
        self.composite_on = len(self.view_set) > 1
        self.composite_set = list(self.view_set)
        self.colour_spinner.values = list(self.view_set)
        if self.colour not in self.view_set:
            self.colour = self.view_set[0] if self.view_set else ''
        self.colour_spinner.text = self.colour
        self._fill_chips(colours)
        if not same:
            self.flatten_set = set(dv.flatten_colours(colours))
        self._paint_flatten()
        self.comp_row.clear_widgets()
        self._chan_btns = {}
        for c in colours:
            b = _toggle(c, lambda b, c=c: self._tick(c, b.state == 'down'),
                        state='normal' if c in sel.colours else 'down')
            self._chan_btns[c] = b
            self.comp_row.add_widget(b)
        self.comp_row.height = dp(30) * max((len(colours) + 2) // 3, 1)
        # (the reference channel stays when the new data has it)
        self.ref_spinner.values = [REF_AUTO] + colours
        if self.stitch_ref not in colours:
            self.stitch_ref = 'auto'
        self.ref_spinner.text = REF_AUTO if self.stitch_ref == 'auto' else self.stitch_ref
        if self.cat is not None:
            self.cat.stitch_ref = self.stitch_ref
        self.n_t, self.n_z = max(int(n_t), 1), max(int(n_z), 1)
        self.t_index = min(max(int(t), 0), self.n_t - 1)
        self.t_slider.max = max(self.n_t - 1, 1)
        self.t_slider.value = self.t_index
        self.t_slider.disabled = self.n_t <= 1
        self.z = self.n_z // 2
        self.z_slider.max = max(self.n_z - 1, 1)
        self.z_slider.value = self.z
        self.z_slider.disabled = self.n_z <= 1
        self.level_spinner.values = ['auto'] + [str(k) for k in range(max(int(levels), 1))]
        self.level_spinner.text = 'auto'
        self.level = 'auto'
        self._quiet = False
        self.ranges.clear()
        self.auto.clear()
        self.data_top.clear()
        self._fill_slices()
        self._show_play_bars()
        self._tz_labels()
        self._paint_selection()

    def _fill_slices(self):
        """The rows of timepoint and z-plane buttons for what is open."""
        for strip, scroll, n, press in ((self.t_strip, self.t_scroll, self.n_t, self.reject_t),
                                        (self.z_strip, self.z_scroll, self.n_z, self.reject_z)):
            strip.clear_widgets()
            show = n > 1
            scroll.height = dp(32) if show else 0
            scroll.opacity = 1 if show else 0
            scroll.disabled = not show
            if not show:
                continue
            for i in range(min(n, MAX_SLICES)):
                b = Button(text=str(i + 1), size_hint=(None, None), size=(dp(30), dp(24)),
                           background_normal='', background_down='',
                           background_color=PANEL2, color=TXT, font_size='10sp')
                b.bind(on_release=lambda _b, i=i, press=press: press(i))
                strip.add_widget(b)
        for b, n in ((self.t_rej_btn, self.n_t), (self.z_rej_btn, self.n_z),
                     (self.max_btn, self.n_z)):
            b.disabled = n <= 1
            b.opacity = 1 if n > 1 else 0.35

    def _tz_labels(self):
        sel = self._selection()
        t_out = self._t_value() in sel.t
        z_out = self.n_z > 1 and self.z in sel.z
        n_t_out = sum(1 for i in range(self.n_t) if self._t_value(i) in sel.t)
        n_z_out = sum(1 for z in range(self.n_z) if z in sel.z) if self.n_z > 1 else 0
        when = ''
        if self.picture is None and self.cat is not None and self.n_t > 1:
            try:
                secs = dv.time_of(self.cat, self._t_value(), self.group or None)
                when = f'   {dv.stamp_clock(secs)}' if secs is not None else ''
            except Exception:
                when = ''
        self.t_label.text = (f't {self.t_index + 1} / {self.n_t}{when}'
                             + ('  REJECTED' if t_out else '')
                             + (f'  ({n_t_out} out)' if n_t_out and not t_out else ''))
        self.z_label.text = (f'plane {self.z + 1} / {self.n_z}'
                             + ('  REJECTED' if z_out else '')
                             + (f'  ({n_z_out} out)' if n_z_out and not z_out else ''))
        self.t_label.color = OUT if t_out else TXT
        self.z_label.color = OUT if z_out else TXT
        self.t_rej_btn.text = ('Take the timepoint shown back' if t_out
                               else 'Reject the timepoint shown')
        self.z_rej_btn.text = ('Take the z plane shown back' if z_out
                               else 'Reject the z plane shown')
        # (children are held last first)
        for strip, now, gone in ((self.t_strip, self.t_index,
                                  lambda i: self._t_value(i) in sel.t),
                                 (self.z_strip, self.z, lambda i: i in sel.z)):
            n = len(strip.children)
            for k, b in enumerate(strip.children):
                i = n - 1 - k
                b.background_color = OUT if gone(i) else ACCENT if i == now else PANEL2

    # ------------------------------------------------------------ rejecting

    def _selection(self) -> dv.Selection:
        """What is rejected in what is open: the folder's selection, or, for
        a picture file, one of its own (z planes, timepoints, channels; kept
        while the viewer is open)."""
        if self.picture is not None:
            return self._pic_sel.setdefault(self.picture.path, dv.Selection())
        return self.sel

    def _t_value(self, i: int | None = None) -> int:
        """The timepoint (as the catalogue numbers it) at slider place ``i``."""
        i = self.t_index if i is None else int(i)
        if self.picture is not None or self.cat is None or not self.cat.timepoints:
            return i
        ts = self.cat.timepoints
        return ts[min(max(i, 0), len(ts) - 1)]

    def _snapshot(self) -> dv.Selection:
        """A copy of the selection, for a job or a picture on its way."""
        return dv.Selection.from_json(self._selection().to_json())

    def _selection_changed(self, refresh: bool = True):
        """Keep the selection with the folder (on a thread), show it, and
        make the picture again when it changed what is shown."""
        sel = self._selection()
        if sel is self.sel and self.cat is not None:
            snap, root = self._snapshot(), self.cat.root

            def work():
                try:
                    path = snap.save(root)
                    note = f'kept in {dv.SELECTION_FILE}' if path else ''
                except OSError as e:
                    note = (f'NOT saved ({root} cannot be written to: {e.strerror or e}); '
                            f'kept until the viewer is closed')
                Clock.schedule_once(lambda dt: self._selection_saved(note), 0)
            self.saver.submit(work)
        else:
            self._sel_note = 'of this picture, kept until the viewer is closed'
        self.composite_set = sel.keep_colours(self._colours)
        self._paint_selection()
        self._tz_labels()
        if refresh:
            self.request(keep_view=True)

    def _selection_saved(self, note: str):
        if self.picture is None:
            self._sel_note = note
            self._paint_selection()

    def _paint_selection(self):
        sel = self._selection()
        note = self._sel_note if (self.picture is None or not sel.empty) else ''
        self.sel_label.text = sel.summary() + (f'  [{note}]' if note else '')
        self.sel_label.color = TXT_DIM if sel.empty else TXT
        for key, b in self._group_ticks.items():
            self._paint_tick(b, key in self.sel.wells)
        for (group, site), b in self._site_ticks.items():
            self._paint_tick(b, self.sel.tile_rejected(group, site))
        for c, b in list(self._chan_btns.items()) + list(self._proc_chan_btns.items()):
            b.state = 'normal' if c in sel.colours else 'down'
        kept = sel.keep_colours(self._colours)
        self.chan_label.text = (f'{len(kept)} of {len(self._colours)} channels: '
                                + (' '.join(kept) or 'NONE: tick at least one'))
        self._outputs()

    @staticmethod
    def _paint_tick(b, rejected: bool):
        b.text = 'out' if rejected else 'in'
        b.background_color = OUT if rejected else PANEL2
        b.color = TXT if rejected else TXT_DIM

    def _tick_button(self, rejected: bool, cb):
        b = Button(text='', size_hint=(None, None), size=(dp(34), dp(28)),
                   background_normal='', background_down='', font_size='11sp')
        self._paint_tick(b, rejected)
        b.bind(on_release=lambda *_: cb())
        return b

    def _reject_mode(self, on: bool):
        self.view.reject_mode = on
        if on:
            self.say('Rejecting: click a tile (Well view) or a well (Plate view) to leave it '
                     'out or take it back; Alt + drag: everything in the rectangle. Dragging '
                     'still moves the picture. Press "Reject tiles" again when done.')

    def reject_tile(self, group: str, site: str, rejected=None):
        """Leave a tile out of its well's picture, or take it back."""
        if self.cat is None or group not in self.cat.groups:
            return
        sel = self.sel
        was = sel.tile_rejected(group, site)
        now = (not was) if rejected is None else bool(rejected)
        if now and not was and len(sel.sites(self.cat, group)) <= 1:
            self.say(f'{self._name(group)}: the last tile cannot be rejected (reject the '
                     f'well instead: Plate view, or its "in" button in the list)')
            return
        sel.set_tile(group, site, now)
        self._selection_changed(refresh=self.mode in ('well', 'plate', 'preview'))

    def reject_well(self, key: str, rejected=None):
        if self.cat is None or key not in self.cat.groups:
            return
        self.sel.set_well(key, rejected)
        self._selection_changed(refresh=self.mode == 'plate')

    def reject_t(self, i: int | None = None):
        """Reject the timepoint at slider place ``i`` (None: the one shown),
        or take it back. It can still be looked at."""
        self._selection().set_timepoint(self._t_value(i))
        self._selection_changed(refresh=False)

    def reject_z(self, z: int | None = None):
        self._selection().set_z(self.z if z is None else int(z))
        self._selection_changed(refresh=self.max_proj)

    def _max_proj(self, on: bool):
        self.max_proj = on
        self.request(keep_view=True)

    def tiles_back(self):
        """Every tile of the well shown back in (and the well itself); in
        the Plate view every tile and every well."""
        if self.picture is not None:
            self.say('Tiles are rejected (and taken back) in a run: Plate or Well view')
            return
        if self.mode in ('well', 'image', 'preview') and self.group:
            self.sel.tiles_back(self.group)
            self.sel.set_well(self.group, False)
        else:
            self.sel.tiles_back()
            self.sel.wells.clear()
        self._selection_changed()

    def clear_rejections(self):
        self._selection().clear()
        self._selection_changed()

    def _reject_click(self, px, py):
        """A click while "Reject tiles" is on."""
        if self.shown is None or self.picture is not None:
            return
        geometry = self.shown[0]
        if isinstance(geometry, dv.Overview):
            w = geometry.well_at(px, py)
            if w is not None:
                self.reject_well(w.key or w.name)
        elif isinstance(geometry, dv.Mosaic):
            t = geometry.tile_at(px, py)
            if t is not None:
                self.reject_tile(t.group, t.site)
        else:
            self.say('Tiles are rejected in the Well view, wells in the Plate view')

    def _reject_rect(self, rect):
        """Alt + drag while "Reject tiles" is on: everything whose middle is
        in the rectangle is rejected (taken back when all of it was)."""
        if self.shown is None or self.picture is not None or self.cat is None:
            return
        geometry = self.shown[0]
        x0, x1 = sorted((rect[0], rect[2]))
        y0, y1 = sorted((rect[1], rect[3]))

        def inside(cx, cy):
            return x0 <= cx <= x1 and y0 <= cy <= y1
        sel = self.sel
        if isinstance(geometry, dv.Overview):
            keys = [w.key or w.name for w in geometry.wells
                    if inside(w.x + w.w / 2.0, w.y + w.h / 2.0)]
            if not keys:
                return
            back = all(k in sel.wells for k in keys)
            for k in keys:
                sel.set_well(k, not back)
        elif isinstance(geometry, dv.Mosaic):
            tiles = [t for t in geometry.tiles if inside(*t.centre)]
            if not tiles:
                return
            back = all(sel.tile_rejected(t.group, t.site) for t in tiles)
            for t in tiles:
                sel.set_tile(t.group, t.site, not back)
            group = tiles[0].group
            if not sel.sites(self.cat, group):
                # Not all of them: the first one stays.
                sel.set_tile(group, tiles[0].site, False)
                self.say(f'{self._name(group)}: one tile is kept (reject the well instead)')
        else:
            return
        self._selection_changed()

    def _run_controls(self, t: int = 0):
        cat = self.cat
        self._set_controls(cat.colours, len(cat.timepoints), cat.max_z, cat.max_levels, t)

    def _catalogue_ready(self, cat: dv.Catalogue, gen: int, res=None, sel=None):
        if gen != self._gen:
            return
        self.cat = cat
        self.sel = sel if sel is not None else dv.Selection()
        self._sel_note = '' if self.sel.empty else f'read from {dv.SELECTION_FILE}'
        self._pic_sel.clear()
        self.picture = None
        self.product = ''
        self.shown = None
        self._info_target = None
        self.clear_marks()
        self._cache.clear()
        self._cache_order.clear()
        runs = list(cat.runs)
        self.run_row.opacity = 1 if len(runs) > 1 else 0
        self.run_row.disabled = len(runs) <= 1
        with_wells = [r for r in runs if any(g.run == r and g.is_well for g in cat.groups.values())]
        self.run_label = (with_wells or runs or [None])[0] if len(runs) > 1 else None
        if res is not None and res.group in cat.groups and len(runs) > 1:
            self.run_label = cat.groups[res.group].run
        self._quiet = True
        self.run_spinner.values = [r or '(this folder)' for r in runs]
        self.run_spinner.text = (self.run_label or '(this folder)') if runs else ''
        self._quiet = False
        self._run_controls()
        groups = self._groups_in_run()
        self.group = groups[0] if groups else ''
        sites = list(cat.groups[self.group].positions) if self.group else []
        self.site = sites[0] if sites else ''
        notes = ('; ' + '; '.join(cat.notes[:3])) if cat.notes else ''
        self.say((cat.summary() if cat.groups else (res.what if res is not None else ''))
                 + notes)
        if res is not None and res.picture is not None:
            self._fill_lists()
            self._adopt_picture(res.picture)
            return
        if res is not None and res.group in cat.groups:
            # One file of a run: that position, at its timepoint.
            self.group = res.group
            self.site = res.site if res.site in cat.groups[res.group].positions else self.site
            if res.t is not None and res.t in cat.timepoints:
                self._run_controls(cat.timepoints.index(res.t))
            self._info_target = (self.group, self.site)
            self._fill_lists()
            self.set_mode('image')
            return
        self._fill_lists()
        if not groups and cat.products:
            self.show_product(cat.products[0])
            return
        many = len(groups) > 1 or any(cat.groups[g].is_well for g in groups)
        if many:
            self.set_mode('plate')
        elif len(sites) > 1:
            self.set_mode('well')
        else:
            self.set_mode('image')

    def _groups_in_run(self) -> list[str]:
        if self.cat is None:
            return []
        return [k for k, g in self.cat.groups.items()
                if self.run_label is None or g.run == self.run_label]

    def _fill_lists(self):
        self.group_list.clear_widgets()
        self._group_btns, self._group_ticks = {}, {}
        if self.cat is None:
            return
        for k in self._groups_in_run():
            g = self.cat.groups[k]
            text = f'{g.name}  ({len(g.positions)})'
            b = _toggle(text, lambda b, k=k: self.open_group(k), group='dv_group',
                        state='down' if k == self.group else 'normal')
            b.halign = 'left'
            tick = self._tick_button(k in self.sel.wells, lambda k=k: self.reject_well(k))
            self._group_btns[k], self._group_ticks[k] = b, tick
            self.group_list.add_widget(_row(tick, b, spacing=2))
        self._fill_sites()
        self.product_list.clear_widgets()
        products = self.cat.products
        if len(products) > MAX_LISTED:
            self.product_list.add_widget(_label(f'the first {MAX_LISTED} of {len(products)}'))
        for path in products[:MAX_LISTED]:
            try:
                name = os.path.relpath(path, self.cat.root)
            except ValueError:
                name = path
            self.product_list.add_widget(_toggle(name, lambda b, p=path: self.show_product(p),
                                                 group='dv_product',
                                                 state='down' if path == self.product else 'normal'))

    def _fill_sites(self):
        self.site_list.clear_widgets()
        self._site_ticks = {}
        pic = self.picture
        if self.mode == 'product' and pic is not None and pic.n_series > 1:
            # A file with several images: they are listed where the positions are.
            self.site_label.text = 'Images in the file'
            for i, name in enumerate(pic.series_names[:MAX_LISTED]):
                self.site_list.add_widget(_toggle(
                    f'{i + 1}: {name}', lambda b, i=i: self.show_product(pic.path, i),
                    group='dv_site', state='down' if i == pic.series else 'normal'))
            return
        self.site_label.text = 'Positions of the well'
        if self.cat is None or self.group not in self.cat.groups:
            return
        group = self.group
        for site, p in self.cat.groups[group].positions.items():
            text = site if p.xy_known else f'{site} (no stage position)'
            b = _toggle(text, lambda b, s=site: self.open_site(s), group='dv_site',
                        state='down' if site == self.site else 'normal')
            tick = self._tick_button(self.sel.tile_rejected(group, site),
                                     lambda s=site, g=group: self.reject_tile(g, s))
            self._site_ticks[(group, site)] = tick
            self.site_list.add_widget(_row(tick, b, spacing=2))

    # ------------------------------------------------------------ choices

    def set_mode(self, mode: str):
        if mode != 'product' and (self.cat is None or not self.cat.groups):
            # Only pictures are open: there is no plate, well or position.
            for b in self.mode_buttons.values():
                b.state = 'normal'
            return
        if self.picture is not None and mode != 'product':
            # Back from a picture file to the run: its colours and timepoints.
            self.picture = None
            self.product = ''
            if self.cat is not None:
                self._run_controls()
            for b in self.product_list.children:
                if isinstance(b, ToggleButton):
                    b.state = 'normal'
            self._fill_sites()
        # (from the preview back to the well: the same place in the picture)
        same_place = self.mode == 'preview' and mode == 'well'
        self.mode = mode
        for m, b in self.mode_buttons.items():
            b.state = 'down' if m == mode else 'normal'
        if hasattr(self, 'preview_btn'):
            self.preview_btn.state = 'down' if mode == 'preview' else 'normal'
        self.request(keep_view=same_place)

    def open_group(self, key: str):
        if self.cat is None or key not in self.cat.groups:
            return
        self.group = key
        sites = list(self.cat.groups[key].positions)
        if self.site not in sites:
            self.site = sites[0] if sites else ''
        if self._info_target is None or self._info_target[0] != key:
            self._info_target = (key, self.site)
        self._fill_sites()
        for k, b in self._group_btns.items():
            b.state = 'down' if k == key else 'normal'
        self.set_mode('well' if len(sites) > 1 else 'image')

    def open_site(self, site: str):
        self.site = site
        self._info_target = (self.group, site)
        self._fill_sites()
        self.set_mode('image')

    def show_product(self, path: str, series: int = 0):
        """A picture file with all its pages (read on the worker thread)."""
        self.play(False)
        self._gen += 1
        gen = self._gen
        self._waiting = False
        self.say(f'{os.path.basename(path)}: reading...')

        def work():
            try:
                pic = dv.Picture(path, series=series)
            except Exception as e:
                self.say(f'{os.path.basename(path)}: {e}')
                return
            Clock.schedule_once(lambda dt: self._adopt_picture(pic, gen), 0)
        self.worker.submit(work)

    def _adopt_picture(self, pic: dv.Picture, gen: int | None = None):
        if gen is not None and gen != self._gen:
            return
        self.picture = pic
        self.product = pic.path
        self.mode = 'product'
        for b in self.mode_buttons.values():
            b.state = 'normal'
        for b in self.product_list.children:
            if isinstance(b, ToggleButton) and self.cat is not None:
                try:
                    here = os.path.join(self.cat.root, b.text)
                except Exception:
                    here = b.text
                b.state = 'down' if dv._same_file(here, pic.path) else 'normal'
        self._set_controls(pic.channels, pic.n_t, pic.n_z,
                           max(pic.stored_levels, pic.auto_level(VIEW_SIDE) + 1), pic.t0)
        self._fill_sites()
        self.say(f'{os.path.basename(pic.path)}: {pic.summary()}')
        self.request(keep_view=False)

    def back(self):
        if self.mode == 'preview':
            n = len(self.cat.groups[self.group].positions) if self.cat is not None \
                and self.group in self.cat.groups else 0
            self.set_mode('well' if n > 1 else 'image')
            return
        if self.mode == 'image' and self.cat is not None and self.group in self.cat.groups \
                and len(self.cat.groups[self.group].positions) > 1:
            self.set_mode('well')
        elif self.mode in ('image', 'well', 'product') and len(self._groups_in_run()) > 1:
            self.set_mode('plate')
        elif self.mode == 'product' and self.cat is not None and self.group in self.cat.groups:
            self.set_mode('well' if len(self.cat.groups[self.group].positions) > 1 else 'image')

    def _run_picked(self, text):
        if self._quiet or self.cat is None:
            return
        self.run_label = '' if text == '(this folder)' else text
        groups = self._groups_in_run()
        self.group = groups[0] if groups else ''
        self._fill_lists()
        self.set_mode('plate')

    def _colour_picked(self, text):
        if self._quiet:
            return
        self.colour = text
        self._sync_brightness()
        self.request(keep_view=True)

    def _tick(self, colour, on):
        """A channel ticked / unticked: in or out of composites, re-stitched
        files and videos."""
        self._selection().set_colour(colour, not on)
        self._selection_changed(refresh=self.composite_on)

    def _composite(self, on):
        self.composite_on = on
        self.request(keep_view=True)

    def _slider_moved(self):
        if self._quiet:
            return
        self.t_index = int(round(self.t_slider.value))
        self.z = int(round(self.z_slider.value))
        self._tz_labels()
        self.request(keep_view=True)

    def _level_picked(self, text):
        if self._quiet:
            return
        self.level = text
        self.request(keep_view=False)

    def _method_picked(self, text):
        self.method = next((m for m, t in dv.STITCH_LABELS.items() if t == text), 'auto')
        if self.mode == 'well':
            self.request(keep_view=True)

    def _shading_picked(self, text):
        self.shading = next((m for m, t in dv.SHADING_LABELS.items() if t == text), 'none')
        self.request(keep_view=True)

    def _outputs(self, composite=None, lapses=None, clapse=None, stitched=None):
        """Which products PROCESS makes; only those are kept. The composite
        ones need two channels or more; the composite time-lapse is
        assembled from the one-channel ones, so it goes when they go."""
        if stitched is not None:
            self.out_stitched = stitched
        if composite is not None:
            self.out_composite = composite
        if lapses is not None:
            self.out_lapses = lapses
        if clapse is not None:
            self.out_composite_lapse = clapse
        if not hasattr(self, 'out_comp_btn'):
            return
        n = len(self._selection().keep_colours(getattr(self, '_colours', [])))
        many = n > 1
        self.out_comp_btn.disabled = not many
        self.out_lapse_btn.disabled = False
        self.out_clapse_btn.disabled = not (many and self.out_lapses)
        self.out_stitch_btn.state = 'down' if self.out_stitched else 'normal'
        self.out_comp_btn.state = 'down' if self.out_composite else 'normal'
        self.out_lapse_btn.state = 'down' if self.out_lapses else 'normal'
        self.out_clapse_btn.state = 'down' if (self.out_composite_lapse
                                               and self.out_lapses) else 'normal'

    def _shade(self, on: bool):
        self.shade_on = on
        if self.mode == 'preview':
            self.request(keep_view=True)

    def _even(self, on: bool):
        """Each well of a transmitted-light colour evened out after
        stitching (any number of meniscus hot spots and rings)."""
        self.even_on = on
        if self.mode == 'preview':
            self.request(keep_view=True)

    def _shared(self, on: bool):
        """Round wells: what every well of the run shares at each tile place
        is taken out of every tile (``dv.Shared``)."""
        self.shared_on = on
        if self.mode == 'preview':
            self.request(keep_view=True)

    def _bleed(self, on: bool):
        """Fluorescence colours: the transmitted light in every tile taken out
        against its brightfield image of the same time (``bleed.py``)."""
        self.bleed_on = on
        if self.mode == 'preview':
            self.request(keep_view=True)

    def _sweep(self, on: bool):
        """Transmitted-light and darkfield colours: the stitched picture
        swept for a gradient of the light, decided from its background."""
        self.sweep_on = on
        if self.mode == 'preview':
            self.request(keep_view=True)

    def _petals(self, on: bool):
        """Darkfield colours: the ring light's petal pattern subtracted from
        every tile (instead of a flat field)."""
        self.petals_on = on
        if self.mode == 'preview':
            self.request(keep_view=True)

    def _denoise(self, text):
        """Each well's noise measured on its first picture and taken out of
        every picture of it (enhance.Denoiser); 'off' leaves it."""
        self.denoise_level = text if text in enhance.DENOISE_LEVELS else 'off'
        if self.mode == 'preview':
            self.request(keep_view=True)

    def _fuse(self, on: bool):
        """Darkfield's detail fused into brightfield (or phase contrast) as one
        more channel, BF+DF; composites take it instead of the two."""
        self.fuse_on = on
        if self.mode == 'preview':
            self.request(keep_view=True)

    def _ref_picked(self, text):
        """The reference channel chosen: the wells are placed again by it."""
        self.stitch_ref = 'auto' if text in ('', REF_AUTO) else text
        if self.cat is not None:
            self.cat.stitch_ref = self.stitch_ref
        if self._quiet:
            return
        if self.mode in ('well', 'preview'):
            self.say('Placing the tiles by '
                     + ('the automatic choice' if self.stitch_ref == 'auto'
                        else self.stitch_ref) + '...')
            self.request(keep_view=True)

    def _process_groups(self) -> list[str]:
        """The wells of the run shown (what "all wells" means)."""
        if self.cat is None:
            return []
        in_run = self._groups_in_run()
        return [g for g in in_run if self.cat.groups[g].is_well] or in_run

    def preview(self):
        """The well shown at the timepoint shown, made as "START processing"
        would make it (the same flat fields, rejections and channels), and
        shown: nothing is written. Back returns to the well."""
        if self.cat is None or self.picture is not None or self.group not in self.cat.groups:
            self.say_job('Choose a well of a run first (Plate or Well view)')
            return
        if not self.sel.keep_colours(self.cat.colours):
            self.say_job('No channel is ticked')
            return
        self.mode = 'preview'
        for b in self.mode_buttons.values():
            b.state = 'normal'
        if hasattr(self, 'preview_btn'):
            self.preview_btn.state = 'down'
        self.request(keep_view=False)

    def _outlines(self, on):
        self.view.show_outlines = on
        self.view.redraw()

    # ------------------------------------------------------------ time

    def step_time(self, by: int):
        if self.n_t > 1:
            self.t_slider.value = (self.t_index + int(by)) % self.n_t

    def step_z(self, by: int):
        if self.n_z > 1:
            self.z_slider.value = min(max(self.z + int(by), 0), self.n_z - 1)

    def open_player(self):
        """Every kept timepoint of what is shown made once and played from
        memory (``timelapse_player``)."""
        self.play(False)
        import timelapse_player
        return timelapse_player.open_player(self)

    def play(self, on: bool):
        """Step through the timepoints of what is shown, at the rate chosen
        (a picture that is still being read is waited for, not skipped).
        While playing, the next few seconds are made ahead on several
        threads, a well at about the size it is seen at; on pause the
        picture shown is made in full again."""
        was = self._play_ev is not None
        if self._play_ev is not None:
            self._play_ev.cancel()
            self._play_ev = None
        if on and self.n_t > 1:
            self._play_ev = Clock.schedule_interval(self._play_step, 1.0 / self._play_rate)
        on = self._play_ev is not None
        if on != was:
            self._play_gen += 1
        if hasattr(self, 'play_btn'):
            self.play_btn.state = 'down' if on else 'normal'
            self.play_btn.text = 'Pause' if on else 'Play'
        if on and not was and self.cat is not None and self.shown is not None:
            try:
                self._ahead(self._params())
            except Exception:
                pass
        elif was and not on and self.cat is not None:
            self.request(keep_view=True)        # (in full again)

    def _play_step(self, dt=None):
        if self._waiting or self.n_t <= 1:
            return
        self._last_step = time.monotonic()
        sel = self._selection()
        i = self.t_index
        for _ in range(self.n_t):
            i = (i + 1) % self.n_t
            if self._t_value(i) not in sel.t:
                break
        self.t_slider.value = i

    def _rate_picked(self, text):
        try:
            self._play_rate = min(max(float(text), 0.1), 30.0)
        except ValueError:
            return
        if self._play_ev is not None:
            self.play(True)

    # ------------------------------------------------------------ brightness

    def _sync_brightness(self):
        c = self.colour
        if c not in self.ranges:
            return
        lo, hi = self.ranges[c]
        top = self.data_top.get(c, 4095.0)
        self._quiet = True
        for s in (self.lo_slider, self.hi_slider):
            s.max = top
        self.lo_slider.value = min(lo, top)
        self.hi_slider.value = min(hi, top)
        self._quiet = False
        self.hist.set_range(lo, hi)
        self.range_label.text = f'{c}: {lo:.0f} .. {hi:.0f}' + (' (auto)' if self.auto.get(c, True)
                                                                else '')

    def _set_range(self, lo: float, hi: float):
        if hi <= lo:
            hi = lo + 1.0
        self.ranges[self.colour] = (lo, hi)
        self.auto[self.colour] = False
        self.range_label.text = f'{self.colour}: {lo:.0f} .. {hi:.0f}'
        self.rerender()

    def _brightness_moved(self):
        if self._quiet or not self.colour:
            return
        lo, hi = float(self.lo_slider.value), float(self.hi_slider.value)
        self.hist.set_range(lo, max(hi, lo + 1.0))
        self._set_range(lo, hi)

    def _hist_range(self, lo: float, hi: float):
        """Black and white set in the histogram."""
        if not self.colour or self.colour not in self.ranges:
            return
        self._quiet = True
        self.lo_slider.value = min(max(lo, 0.0), self.lo_slider.max)
        self.hi_slider.value = min(max(hi, 0.0), self.hi_slider.max)
        self._quiet = False
        self._set_range(float(lo), float(hi))

    def _curve_picked(self, text):
        g = dv.CURVES.get(text, 1.0)
        if g != self.gamma:
            self.gamma = g
            self.rerender()

    def _auto_pressed(self):
        if self.colour:
            self.auto[self.colour] = True
            self.ranges.pop(self.colour, None)
            self.rerender()

    # ------------------------------------------------------------ pictures

    def _params(self) -> dict:
        cat = self.cat
        pic = self.picture if self.mode == 'product' else None
        if pic is not None:
            names = pic.channels
            t = min(self.t_index, pic.n_t - 1)
        else:
            names = cat.colours
            t = cat.timepoints[min(self.t_index, len(cat.timepoints) - 1)] if cat.timepoints else 0
        colours = ([c for c in names if c in self.composite_set]
                   if self.composite_on and not (pic is not None and pic.rgb) else [self.colour])
        if not colours:
            colours = [self.colour]
        sel = self._snapshot()
        anchor, wells = None, ()
        if self.mode in ('well', 'preview') and pic is None and self.group in cat.groups:
            # The well's tiles are matched once, at its first kept timepoint.
            gone = sel.tiles_of(self.group)
            ts = sel.timepoints(sorted({v for p in cat.groups[self.group].positions.values()
                                        if p.site not in gone for v in p.parts}))
            anchor = (ts[0], None) if ts else None
        if self.mode == 'preview':
            kept = sel.keep_colours(names)
            colours = [c for c in kept if c in self.view_set] or kept or [self.colour]
            if self.fuse_on and enhance.fuse_base(colours):
                colours = list(colours) + [enhance.FUSED]
            wells = tuple(self._process_groups())
        z = int(self.z)
        if self.max_proj and self.n_z > 1:
            kept = sel.z_planes(self.n_z)
            z = tuple(kept) if len(kept) > 1 else kept[0]
        prm = {'mode': self.mode, 'group': self.group, 'site': self.site,
               'product': self.product, 'colours': [c for c in colours if c], 't': t,
               'z': z, 'level': self.level, 'method': self.method,
               'shading': self.shading, 'run': self.run_label, 'pic': pic, 'plevel': 0,
               'sel': sel, 'anchor': anchor, 'wells': wells, 'shade': self.shade_on,
               'even': self.even_on, 'petals': self.petals_on, 'sweep': self.sweep_on,
               'bleed': self.bleed_on, 'shared': self.shared_on,
               'flatten': self._flatten_spec(), 'denoise': self.denoise_level,
               'fuse': self.fuse_on, 'ref': self.stitch_ref}
        if pic is not None:
            lvl = pic.auto_level(VIEW_SIDE) if self.level == 'auto' else int(self.level)
            while max(pic.shape) // (2 ** lvl) > SHOW_SIDE:
                lvl += 1
            if self._play_ev is not None and self.level == 'auto':
                lvl = max(lvl, pic.auto_level(PLAY_SIDE))
            prm['plevel'] = lvl
        elif (self._play_ev is not None and self.mode in ('well', 'preview')
              and self.group in cat.groups):
            # While playing a well is made at about the size it is seen at
            # (four times fewer pixels or more), with the tiles' levelling
            # found once and used again: a frame in a fraction of the time;
            # the full picture again on pause.
            prm['playing'] = True
            ps = [p for p in cat.groups[self.group].positions.values()
                  if p.site not in sel.tiles_of(self.group)]
            if self.level == 'auto' and ps \
                    and dv.auto_level(ps, PLAY_SIDE) > dv.auto_level(ps, VIEW_SIDE):
                prm['level'] = dv.auto_level(ps, PLAY_SIDE)
        return prm

    def _data_key(self, prm: dict, colour: str) -> tuple:
        if prm['mode'] == 'product':
            pic = prm.get('pic')
            return ('product', prm['product'], getattr(pic, 'series', 0), colour, prm['t'],
                    prm['z'], prm['plevel'])
        sel = prm.get('sel') or dv.Selection()
        out = (sel.tiles_of(prm['group']) if prm['mode'] == 'well'
               else sel.key()[:2] if prm['mode'] == 'plate' else ())
        if prm['mode'] == 'preview':
            # (one flat field for the run: it depends on all that is rejected)
            flat = prm.get('flatten')
            out = (sel.key()[:2], sel.key()[3], prm.get('shade'), prm.get('wells'),
                   prm.get('even'), prm.get('petals'), prm.get('sweep'), prm.get('bleed'), prm.get('shared'),
                   (flat['model'], flat['strength'], colour in flat['colours'])
                   if flat else None, prm.get('denoise'), prm.get('fuse'),
                   tuple(prm.get('colours') or ()))
        return (prm['mode'], prm['group'], prm['site'] if prm['mode'] == 'image' else '',
                'playing' if prm.get('playing') else '', colour, prm['t'], prm['z'],
                prm['level'], prm['method'] if prm['mode'] == 'well' else '', prm['shading'],
                prm['run'] if prm['mode'] == 'plate' else '', out,
                prm.get('ref', 'auto') if prm['mode'] in ('well', 'preview') else '')

    def _remember(self, key, value):
        with self._cache_lock:
            self._remember_now(key, value)

    def _remember_now(self, key, value):
        self._cache[key] = value
        if key in self._cache_order:
            self._cache_order.remove(key)
        self._cache_order.append(key)

        def size(k):
            v = self._cache.get(k)
            return getattr(v[1], 'nbytes', 0) if v else 0
        total = sum(size(k) for k in self._cache_order)
        while len(self._cache_order) > CACHE and total > CACHE_BYTES:
            old = self._cache_order.pop(0)
            total -= size(old)
            self._cache.pop(old, None)

    def _make(self, prm: dict, colour: str):
        """(geometry: a Mosaic, an Overview or None; the picture) of one colour.
        On the worker thread."""
        key = self._data_key(prm, colour)
        got = self._cache.get(key)
        if got is not None:
            return got
        # (the same picture asked for by the thread that works ahead: waited
        # for, not made twice)
        with self._cache_lock:
            lock = self._key_locks.setdefault(key, threading.Lock())
        try:
            with lock:
                got = self._cache.get(key)
                if got is None:
                    got = self._make_now(prm, colour)
                    self._remember(key, got)
        finally:
            with self._cache_lock:
                self._key_locks.pop(key, None)
        return got

    def _make_now(self, prm: dict, colour: str):
        cat = self.cat
        level = None if prm['level'] == 'auto' else int(prm['level'])
        mode = prm['mode']
        if mode == 'product':
            pic = prm.get('pic')
            if pic is None:
                img = dv.read_product(prm['product'], 0)
                k = 0
                while max(img.shape[:2]) // (2 ** k) > VIEW_SIDE:
                    k += 1
                got = (None, dv._reduce(img, 2 ** k))
            else:
                got = (None, dv.picture_planes(pic, [colour], prm['t'], prm['z'],
                                               prm['plevel']).get(colour))
        elif mode == 'plate':
            ov = dv.plate_overview(cat, colour, prm['t'], prm['z'], level, VIEW_SIDE,
                                   run=prm['run'], shading=prm['shading'], status_cb=self.say,
                                   exclude=prm.get('sel'))
            got = (ov, ov.image)
        elif mode == 'well':
            m = dv.well_mosaic(cat, prm['group'], colour, prm['t'], prm['z'], level,
                               method=prm['method'], shading=prm['shading'],
                               max_pixels=VIEW_SIDE * VIEW_SIDE, status_cb=self.say,
                               exclude=(prm.get('sel') or dv.Selection()).tiles_of(prm['group']),
                               anchor=prm.get('anchor'), ref=prm.get('ref'),
                               reuse_levels=bool(prm.get('playing')))
            got = (m, m.image)
        elif mode == 'preview' and colour == enhance.FUSED:
            # (made from the previews of its two, as process_planes makes it)
            base = enhance.fuse_base(prm['colours'])
            m, b_img = self._make(prm, base)
            _m, d_img = self._make(prm, 'DF')
            got = (m, enhance.fuse(b_img, d_img))
        elif mode == 'preview':
            # As process_run makes it: the run's flat field of this colour
            # divided out of every tile, then stitched as one picture.
            sel = prm.get('sel') or dv.Selection()
            wells = list(prm.get('wells') or ())
            fix = None
            if prm.get('shade') or prm.get('petals') or prm.get('flatten') or prm.get('bleed') \
                    or prm.get('shared'):
                self.say(f'Preview: the corrections of {colour} (measured once for the run)...')
                fix = dv.run_fixes(cat, [colour], sel, wells, bool(prm.get('shade')),
                                   bool(prm.get('petals')),
                                   flatten=prm.get('flatten'),
                                   bleed=bool(prm.get('bleed')),
                                   shared=bool(prm.get('shared')),
                                   status_cb=self.say)[colour]
                if fix is None and prm.get('shade'):
                    words = dv.process_gain(cat, colour, sel, wells)[1]
                    self.say_job(f'Preview: {colour} {words}; it is left as stored')
            m = dv.well_mosaic(cat, prm['group'], colour, prm['t'], prm['z'], level,
                               method='seamless', shading='none' if fix is None else fix,
                               max_pixels=VIEW_SIDE * VIEW_SIDE, status_cb=self.say,
                               exclude=sel.tiles_of(prm['group']), anchor=prm.get('anchor'),
                               ref=prm.get('ref'))
            img = m.image
            if prm.get('petals') and dv.is_darkfield(colour):
                # As the processing does it: the ring light's highlights
                # around a round well, found from their repetition.
                circle = dv.well_circle(cat, prm['group'], m)
                if circle is not None:
                    import even_out
                    self.say(f'Preview: {colour} petals around the well...')
                    rim = even_out.well_petals(img, circle[:2], circle[2])
                    img = rim.apply(img)
                    m.how += '; ' + rim.words
                    if rim.excess is None:
                        self.say_job(f'Preview: {colour} {rim.words}')
            if prm.get('sweep'):
                import tile_sweep
                if tile_sweep.mode_of(colour) is not None:
                    sw = tile_sweep.gradient(img, tile_sweep.mode_of(colour))
                    img = sw.apply(img)
                    m.how += '; ' + sw.words
            if prm.get('even') and dv.even_mode(colour) is not None:
                anchor_t = (prm.get('anchor') or (None,))[0]
                ev, words = dv.well_evening(cat, prm['group'], colour, sel, anchor_t, fix,
                                            prm.get('ref'), status_cb=self.say)
                if ev is not None:
                    img = ev.apply(img)
                    m.how += '; ' + words
                else:
                    self.say_job(f'Preview: {colour} {words}')
            if prm.get('denoise') not in (None, 'off'):
                dz, words = enhance.denoiser(img, prm['denoise'])
                if dz is not None:
                    img = dz.apply(img)
                    m.how += '; ' + dz.words
                else:
                    self.say_job(f'Preview: {colour} {words}')
            got = (m, img)
        else:
            img = dv.position_image(cat, prm['group'], prm['site'], colour, prm['t'], prm['z'],
                                    level or 0, prm['shading'])
            got = (None, img)
        return got

    def _quick(self, prm: dict, gen: int):
        """A well not shown stitched before: its tiles at the stage positions
        from a coarser level, at once (the stitched picture replaces it)."""
        if prm['mode'] not in ('well', 'preview') or not prm['colours']:
            return
        if prm['mode'] == 'well' and prm['method'] not in ('auto', 'seamless'):
            return
        sel = prm.get('sel') or dv.Selection()
        mark = (prm['group'], sel.tiles_of(prm['group']), prm['level'])
        c = prm['colours'][0]
        if mark in self._seen or self._data_key(prm, c) in self._cache:
            return
        try:
            ps = list(self.cat.groups[prm['group']].positions.values())
            if len(ps) < 2:
                return
            level = (dv.auto_level(ps, VIEW_SIDE) if prm['level'] == 'auto'
                     else int(prm['level'])) + 1
            m = dv.well_mosaic(self.cat, prm['group'], c, prm['t'], prm['z'], level,
                               method='stage', exclude=sel.tiles_of(prm['group']))
            raw = {c: m.image}
            rgb = self._render(raw, prm)
        except Exception:
            return
        if gen == self._gen:
            Clock.schedule_once(lambda dt: self._show(
                gen, dict(prm, colours=[c], quick=True), m, raw, rgb, False, 0.0,
                fresh=False, final=False), 0)

    def _ahead(self, prm: dict):
        """Made ahead on another thread, so that it is in memory when it is
        asked for: while playing, the next timepoint that is not rejected;
        otherwise, in the Well view, the other ticked channels of what is
        shown (the composite and a change of colour are then immediate)."""
        if prm.get('quick') or prm['mode'] == 'product':
            return
        sel = prm.get('sel') or dv.Selection()
        if self._play_ev is not None and self.n_t > 1:
            # The next few seconds of playing, nearest first, several at a
            # time (``PLAY_THREADS``); a picture made already or being made
            # is not asked for again.
            want = int(min(max(math.ceil(self._play_rate * PLAY_AHEAD_S), 2), PLAY_AHEAD_MAX,
                           self.n_t - 1))
            i, nxt = self.t_index, []
            for _ in range(self.n_t):
                i = (i + 1) % self.n_t
                if i == self.t_index or len(nxt) >= want:
                    break
                if self._t_value(i) not in sel.t:
                    nxt.append(dict(prm, t=self._t_value(i)))
            gen = self._play_gen
            for p in nxt:
                for c in p['colours'] or ['']:
                    key = self._data_key(p, c)
                    with self._ahead_lock:
                        if key in self._cache or key in self._ahead_busy:
                            continue
                        self._ahead_busy.add(key)

                    def one(p=p, c=c, key=key):
                        try:
                            if gen == self._play_gen:       # (not when stopped since)
                                self._make(p, c)
                        except Exception:
                            pass
                        finally:
                            with self._ahead_lock:
                                self._ahead_busy.discard(key)
                    self._play_pool.submit(one)
            return
        if prm['mode'] == 'well':
            todo = [(prm, c) for c in sel.keep_colours(self._colours)
                    if c not in prm['colours']]
        else:
            return
        todo = [(p, c) for p, c in todo if self._data_key(p, c) not in self._cache]
        if not todo:
            return

        def work():
            for p, c in todo:
                try:
                    self._make(p, c)
                except Exception:
                    return
        self.prefetcher.submit(work)

    def request(self, keep_view: bool = True):
        """Make the picture of what is chosen now (on the worker thread)."""
        if self.cat is None:
            return
        if self.mode in ('well', 'image', 'preview') and not self.group:
            return
        if self.mode == 'product' and self.picture is None:
            return
        prm = self._params()
        self._gen += 1
        gen = self._gen
        self._waiting = True
        self.say(self._what(prm) + ': reading...')

        def settle():
            Clock.schedule_once(lambda dt: self._settled(gen), 0)

        def work():
            t0 = time.monotonic()
            if not keep_view:
                self._quick(prm, gen)
            try:
                geometry, raw = None, {}
                for c in prm['colours'] or ['']:
                    g, img = self._make(prm, c)
                    if img is None:
                        continue
                    geometry = geometry or g
                    raw[c] = img
                    if gen != self._gen:
                        return
                if not raw:
                    self.say(self._what(prm) + ': nothing of this colour here')
                    Clock.schedule_once(lambda dt: self._show_nothing(gen), 0)
                    return
                rgb = self._render(raw, prm)
            except dv.Cancelled:
                settle()
                return
            except Exception as e:
                self.say(f'{self._what(prm)}: {e}')
                settle()
                return
            took = time.monotonic() - t0
            Clock.schedule_once(lambda dt: self._show(gen, prm, geometry, raw, rgb,
                                                      keep_view, took), 0)
        self.worker.submit(work)

    def _settled(self, gen):
        if gen == self._gen:
            self._waiting = False

    def rerender(self):
        """The same pictures with other brightness settings."""
        if self.shown is None or self._waiting:
            # (a picture on its way is drawn with the new settings anyway)
            return
        geometry, raw, _rgb, prm = self.shown
        self._gen += 1
        gen = self._gen

        def work():
            try:
                rgb = self._render(raw, prm)
            except Exception as e:
                self.say(str(e))
                return
            Clock.schedule_once(lambda dt: self._show(gen, prm, geometry, raw, rgb, True, 0.0,
                                                      fresh=False), 0)
        self.worker.submit(work)

    @staticmethod
    def _tint(prm: dict, colour: str):
        if not colour:
            return (1.0, 1.0, 1.0)
        pic = prm.get('pic') if prm else None
        if colour.upper() in dv.TINTS or pic is None:
            return dv.tint_of(colour)
        return pic.tints.get(colour) or (1.0, 1.0, 1.0)

    def _render(self, raw: dict, prm: dict | None = None) -> np.ndarray:
        prm = prm or {}
        playing = self._play_ev is not None
        for c, img in raw.items():
            if img.ndim == 2:
                if playing and c in self.ranges:
                    # (while playing, the brightness stays as it was when
                    # Play was pressed: no flicker, and no percentiles of
                    # every frame)
                    continue
                self.data_top[c] = _slider_top(img)
                if self.auto.get(c, True) or c not in self.ranges:
                    self.ranges[c] = dv.auto_range(img)
                    self.auto[c] = True
        if len(raw) == 1:
            c, img = next(iter(raw.items()))
            if img.ndim == 3:
                if img.dtype != np.uint8:
                    img = dv.to_8bit(img[..., :3], 0.0, dv.display_top(img))
                return np.ascontiguousarray(img[..., :3]).astype(np.uint8)
            lo, hi = self.ranges[c]
            return dv.colourize(img, lo, hi, self._tint(prm, c), self.gamma)
        tints = {c: self._tint(prm, c) for c in raw if c.upper() not in dv.TINTS}
        return dv.composite({c: a for c, a in raw.items() if a.ndim == 2}, self.ranges, tints,
                            gamma=self.gamma)

    def _what(self, prm: dict) -> str:
        cols = ' + '.join(prm['colours']) if prm['colours'] else ''
        if prm['mode'] == 'product':
            pic = prm.get('pic')
            tz = ''
            if pic is not None:
                tz = ((f" t{prm['t'] + 1}" if pic.n_t > 1 else '')
                      + (self._ztext(prm['z']) if pic.n_z > 1 else ''))
                return f"{os.path.basename(pic.file_of(prm['t']))} {cols}{tz}"
            return os.path.basename(prm['product'])
        tz = f"t{prm['t'] + 1}" + (self._ztext(prm['z']) if self.cat and self.cat.max_z > 1
                                   else '')
        if prm['mode'] == 'preview':
            return f"Processed preview of {self._name(prm['group'])} {cols} {tz}"
        if prm['mode'] == 'plate':
            return f"Plate {cols} {tz}"
        if prm['mode'] == 'well':
            return f"{self._name(prm['group'])} {cols} {tz}"
        return f"{self._name(prm['group'])} {prm['site']} {cols} {tz}"

    @staticmethod
    def _ztext(z) -> str:
        return ' zmax' if isinstance(z, tuple) else f' z{int(z) + 1}'

    def _name(self, key):
        if self.cat is not None and key in self.cat.groups:
            return self.cat.groups[key].name
        return key

    def _show_nothing(self, gen):
        if gen == self._gen:
            self._waiting = False
            self.view.clear_picture()
            self.shown = None
            self.region = self.line = None
            self.hist.set_data(None, None)
            self.stats_label.text = ''
            self.plot.set_data(())
            self.readout.text = ''

    def _show(self, gen, prm, geometry, raw, rgb, keep_view, took, fresh=True, final=True):
        if gen != self._gen:
            return
        if final:
            self._waiting = False
            if prm['mode'] in ('well', 'preview'):
                sel = prm.get('sel') or dv.Selection()
                self._seen.add((prm['group'], sel.tiles_of(prm['group']), prm['level']))
        before = self.shown[2].shape[:2] if self.shown is not None else None
        self.shown = (geometry, raw, rgb, prm)
        v = self.view
        v.rects, v.outlines, v.names, v.highlight = [], [], [], None
        v.wells_out = []
        v.grid = []
        # Pictures of a run are drawn turned back by 180 degrees (A1 at the
        # top left, as in the acquisition's plate map); others as they are.
        v.turned = bool(self.cat is not None and dv.view_turned(self.cat))
        if isinstance(geometry, dv.Overview):
            gone = {w.key for w in geometry.wells if w.rejected}
            v.rects = [(t.x, t.y, t.w, t.h, '', t.missing,
                        t.rejected and t.group not in gone) for t in geometry.tiles]
            v.grid = list(geometry.grid or [])
            if v.grid:
                # (the grid names every well; a well whose files have another
                # name says so above its tiles)
                v.outlines = []
                v.names = [(w.x, w.y, w.name, w.w, w.h) for w in geometry.wells
                           if '(files:' in w.name]
                if geometry.plate_note:
                    self.say_job(geometry.plate_note)
            else:
                v.outlines = [w.outline for w in geometry.wells if w.outline is not None]
                v.names = [(w.x, w.y, w.name, w.w, w.h) for w in geometry.wells]
            v.wells_out = [(w.x, w.y, w.w, w.h, w.name) for w in geometry.wells if w.rejected]
        elif isinstance(geometry, dv.Mosaic):
            v.rects = [(t.x, t.y, t.w, t.h, t.site, t.missing, t.rejected)
                       for t in geometry.tiles]
            if self.site:
                for t in geometry.tiles:
                    if t.site == self.site:
                        v.highlight = (t.x, t.y, t.w, t.h)
        if before != rgb.shape[:2] or not keep_view:
            # Another picture: the region and the line were drawn on the last.
            self.region = self.line = None
            v.region = v.line = None
        v.set_picture(rgb, keep_view=keep_view)
        self._sync_brightness()
        img = next(iter(raw.values()))
        how = getattr(geometry, 'how', '')
        um = self._view_um()
        if prm['mode'] == 'image' and self.cat is not None:
            p = self.cat.position(prm['group'], prm['site'])
            how = (f'stage {p.x_um / 1000:.3f}, {p.y_um / 1000:.3f} mm' if p.xy_known
                   else 'stage position not recorded')
        elif prm['mode'] == 'product' and prm.get('pic') is not None:
            pic = prm['pic']
            how = (f"level {prm['plevel']} of {pic.shape[1]} x {pic.shape[0]} px"
                   if prm['plevel'] else 'as stored')
        self.info.text = (f'{self._what(prm)}   {img.shape[1]} x {img.shape[0]} px'
                          + (f', {um:.4g} um/px' if um else '') + (f'   {how}' if how else ''))
        if not final:
            self.info.text = (f'{self._what(prm)}   quick view (tiles at the stage positions); '
                              f'stitching as one picture...')
            return
        self.say(f'{self._what(prm)} shown ({took:.1f} s)' if took > 0.05 else
                 f'{self._what(prm)} shown')
        self._ahead(prm)
        if self._play_ev is not None and time.monotonic() - getattr(self, '_last_step', 0.0) \
                >= 0.9 / max(self._play_rate, 0.1):
            # (a frame that came after its beat: the next at once, not at the
            # beat after; playing keeps the rate chosen whenever it can)
            Clock.schedule_once(lambda dt: self._play_step(), 0)
        if fresh and self._play_ev is None:
            # (while playing the statistics, the profile and the position's
            # record wait for the pause: they took the threads from the frames)
            self._analyse()
            self._profile()
            self._refresh_info()
            self._hover_trigger()

    # ------------------------------------------------------------ interrogation

    def _view_reduce(self) -> float:
        """Stored pixels per pixel of the picture shown."""
        if self.shown is None:
            return 1.0
        geometry, _raw, _rgb, prm = self.shown
        if geometry is not None:
            return float(geometry.px_scale)
        if prm['mode'] == 'product':
            return float(2 ** prm['plevel'])
        return float(2 ** (0 if prm['level'] == 'auto' else int(prm['level'])))

    def _view_um(self):
        """um per pixel of the picture shown (None when the files do not say)."""
        if self.shown is None:
            return None
        geometry, _raw, _rgb, prm = self.shown
        try:
            if geometry is not None:
                ps = self.cat.groups[geometry.tiles[0].group].positions
                known = any(p.um_per_px > 0 for p in ps.values())
                return float(geometry.um_per_px) if known else None
            if prm['mode'] == 'product':
                pic = prm.get('pic')
                return pic.um_per_px * self._view_reduce() if pic and pic.um_per_px > 0 else None
            p = self.cat.position(prm['group'], prm['site'])
            return p.um_per_px * self._view_reduce() if p.um_per_px > 0 else None
        except Exception:
            return None

    def _on_mouse(self, window, pos):
        self._mouse = pos
        self._hover_trigger()

    def probe_at(self, px: float, py: float) -> str:
        """The readout for (px, py) of the picture shown: from the pixels
        held in memory, never from the files."""
        if self.shown is None:
            return ''
        geometry, raw, _rgb, prm = self.shown
        note = ''
        if prm['mode'] == 'product':
            pic = prm.get('pic')
            d = dv.probe(raw, px, py, level=prm['plevel'],
                         um_per_px=(pic.um_per_px or None) if pic is not None else None)
        elif geometry is not None:
            d = dv.probe(raw, px, py, geometry=geometry)
        else:
            lvl = 0 if prm['level'] == 'auto' else int(prm['level'])
            d = dv.probe(raw, px, py, position=self.cat.position(prm['group'], prm['site']),
                         level=lvl)
        if d is None:
            return ''
        if prm['mode'] != 'product' and prm.get('shading', 'none') != 'none':
            note = f"shading-corrected for the view ({dv.SHADING_LABELS.get(prm['shading'], '')})"
        well = self._name(d['group']) if d.get('group') and not d.get('well') else ''
        if well == d.get('site'):
            well = ''
        return dv.probe_text(d, well=well, note=note)

    def _hover(self, dt=None):
        if self.shown is None or self._mouse is None:
            return
        v = self.view
        if not v.img_w or not v.collide_point(*self._mouse):
            return
        try:
            text = self.probe_at(*v.to_picture(*self._mouse))
        except Exception:
            return
        if text:
            self.readout.text = text

    def clear_marks(self):
        self.region = self.line = None
        if hasattr(self, 'view'):
            self.view.region = self.view.line = None
            self.view.redraw()
            self._analyse()
            self._profile()

    def _region_drawn(self, rect):
        self.region = rect
        self._analyse()

    def _line_drawn(self, line):
        self.line = line
        self._profile()

    def _toggle_strip(self, on: bool):
        self.strip.height = dp(124) if on else 0
        self.strip.opacity = 1 if on else 0
        self.strip.disabled = not on

    def _analyse(self):
        """Histogram of the colour chosen and statistics of every colour
        shown, of the region when one is drawn, else of the view (on a
        thread of its own)."""
        if self.shown is None:
            return
        geometry, raw, _rgb, prm = self.shown
        colour = self.colour if self.colour in raw else next(iter(raw))
        region = self.region
        mosaic = geometry is not None
        bits = getattr(prm.get('pic'), 'bits', None)
        top = self.data_top.get(colour)
        tint = self._tint(prm, colour)
        self._an_gen += 1
        gen = self._an_gen

        def work():
            try:
                img = raw[colour]
                rect = dv.clip_rect(img.shape, region) if region is not None else None
                part = img if rect is None else img[rect[1]:rect[3], rect[0]:rect[2]]
                counts, edges = dv.histogram(part, 256, top or dv.display_top(img), mosaic)
                stats = {c: dv.region_stats(a, None, region, mosaic, bits)
                         for c, a in raw.items()}
            except Exception as e:
                self.say(f'Statistics: {e}')
                return
            if region is not None and rect is not None:
                head = (f'REGION x {rect[0]}..{rect[2] - 1}, y {rect[1]}..{rect[3] - 1} '
                        f'({rect[2] - rect[0]} x {rect[3] - rect[1]} px shown)')
            elif region is not None:
                head = 'REGION outside the picture'
            else:
                head = f'VIEW {img.shape[1]} x {img.shape[0]} px (Shift + drag: a region)'
            if mosaic:
                head += '\nzeros (between the tiles) left out'
            text = stats_table(stats, head)
            Clock.schedule_once(lambda dt: self._analysed(gen, colour, counts, edges, tint,
                                                          text, region is not None), 0)
        self.analyst.submit(work)

    def _analysed(self, gen, colour, counts, edges, tint, text, of_region):
        if gen != self._an_gen:
            return
        self.hist.set_data(counts, edges, tint)
        lo, hi = self.ranges.get(colour, (self.hist.lo, self.hist.hi))
        self.hist.set_range(lo, hi)
        self.hist_label.text = (f'{colour or "grey"} histogram of the '
                                f'{"region" if of_region else "view"} (log counts): drag to set '
                                f'black / white')
        self.stats_label.text = text

    def _profile(self):
        """Length of the measuring line and the values along it."""
        if self.shown is None or self.line is None:
            self.plot.set_data(())
            self.line_label.text = 'Measuring line: Ctrl + drag in the picture (Esc clears)'
            return
        _geometry, raw, _rgb, prm = self.shown
        p0, p1 = self.line
        reduce = self._view_reduce()
        um = self._view_um()
        px, length_um = dv.line_length(p0, p1, um)
        curves = []
        for c, a in raw.items():
            try:
                d, v = dv.line_profile(a, p0, p1)
            except Exception:
                continue
            curves.append((c, d * (um if um else reduce), v, self._tint(prm, c)))
        text = (f'Line: {length_um:.1f} um, ' if length_um is not None else 'Line: ') \
            + f'{px * reduce:.1f} px' + (f' ({px:.1f} px as shown)' if reduce != 1.0 else '')
        self.line_label.text = text + '   Esc clears'
        self.plot.set_data(curves, (f'{length_um:.1f} um' if length_um is not None
                                    else f'{px * reduce:.0f} px'))

    def _toggle_info(self, on: bool):
        self._info_on = on
        if on and self.info_box.parent is None:
            self.middle.add_widget(self.info_box, index=1)
        elif not on and self.info_box.parent is not None:
            self.middle.remove_widget(self.info_box)
        self._refresh_info()

    def info_now(self) -> str:
        """The Info panel's text for what is shown (reads small files: on a
        thread)."""
        if self.cat is None or self.shown is None:
            return ''
        cat = self.cat
        _geometry, _raw, _rgb, prm = self.shown
        if prm['mode'] == 'product':
            pic = prm.get('pic')
            run = dv.run_info(cat) if cat.runs else None
            z = prm['z'] if isinstance(prm['z'], int) else int(self.z)
            return dv.info_text(pic.info(prm['t'], z) if pic is not None else None, run)
        group, site = self._info_target or (prm['group'], prm['site'])
        if prm['mode'] == 'image':
            group, site = prm['group'], prm['site']
        if group not in cat.groups or site not in cat.groups[group].positions:
            return dv.info_text(None, dv.run_info(cat, run=prm.get('run')))
        text = dv.info_text(dv.position_info(cat, group, site, prm['t']),
                            dv.run_info(cat, group=group))
        if prm['mode'] != 'image':
            text = ('(the tile last clicked; click a tile, or choose a position, for '
                    'another)\n\n' + text)
        return text

    def _refresh_info(self):
        if not self._info_on:
            return
        self._info_gen += 1
        gen = self._info_gen

        def work():
            try:
                text = self.info_now()
            except Exception as e:
                text = f'Nothing could be read about this: {e}'

            def put(dt):
                if gen == self._info_gen:
                    self.info_box.text = text
                    self.info_box.cursor = (0, 0)
            Clock.schedule_once(put, 0)
        self.informer.submit(work)

    # ------------------------------------------------------------ clicks

    def picked(self, px, py, double):
        if self.shown is None:
            return
        geometry, raw, _rgb, prm = self.shown
        if isinstance(geometry, dv.Mosaic):
            t = geometry.tile_at(px, py)
            if t is not None:
                self._info_target = (t.group, t.site)
        if isinstance(geometry, dv.Overview):
            w = geometry.well_at(px, py)
            if w is not None:
                self.open_group(w.key or w.name)
            else:
                self._refresh_info()
            return
        if isinstance(geometry, dv.Mosaic):
            t = geometry.tile_at(px, py)
            if t is not None:
                self.group = t.group
                self.open_site(t.site)
            return
        text = self.probe_at(px, py)
        if text:
            self.readout.text = text
        self._refresh_info()

    # ------------------------------------------------------------ jobs

    def _run_job(self, what: str, fn):
        if self._job is not None and self._job.is_alive():
            self.say_job('A job is running: stop it first')
            return
        self._job_cancel = threading.Event()
        cancel = self._job_cancel
        self.say_job(what + '...')

        def work():
            try:
                text = fn(cancel)
            except dv.Cancelled:
                text = what + ': stopped'
            except Exception as e:
                text = f'{what}: {e}'
            self.say_job(text)
        self._job = threading.Thread(target=work, daemon=True, name='data-viewer-job')
        self._job.start()

    def stop_job(self):
        self._job_cancel.set()

    # --------------------------------------------- the camera's temperature

    def show_temperature(self):
        """How the camera's response moved with its temperature in this run
        (``dv.temperature_analysis``, on the job thread), in a window: the
        findings in words and the plot (each quantity against the
        temperature, relative to its own mean)."""
        if self.cat is None:
            self.say_job('Open a run first')
            return
        cat = self.cat
        sel = dv.Selection.from_json(self.sel.to_json())
        channels = [c for c in sel.keep_colours(cat.colours) if c in self.view_set] \
            or sel.keep_colours(cat.colours)

        def fn(cancel):
            import camera_temp
            got = dv.temperature_analysis(cat, sel, channels, cancel=cancel,
                                          status_cb=self.say_job)
            pic = camera_temp.plot(got['series'], (900, 460),
                                   'Response against the camera temperature')
            Clock.schedule_once(lambda dt: self._temperature_window(got, pic), 0)
            return 'Camera temperature: ' + (got['lines'][0] if got['lines'] else 'done')
        self._run_job('Camera temperature', fn)

    def _temperature_window(self, got: dict, pic):
        pop, box, _field = self._dialog('Camera temperature and the response', 940, 720)
        if got.get('series'):
            h, w = pic.shape[:2]
            tex = Texture.create(size=(w, h), colorfmt='rgb')
            tex.blit_buffer(np.ascontiguousarray(pic[::-1]).tobytes(), colorfmt='rgb',
                            bufferfmt='ubyte')
            img = Widget(size_hint_y=None, height=dp(460 * 0.9))
            with img.canvas:
                Color(1, 1, 1, 1)
                rect = Rectangle(texture=tex, pos=img.pos, size=img.size)
            img.bind(pos=lambda wd, v: setattr(rect, 'pos', v),
                     size=lambda wd, v: setattr(rect, 'size', v))
            box.add_widget(img)
        words = Label(text='\n'.join(got.get('lines') or []), font_size='12sp', color=TXT,
                      halign='left', valign='top', size_hint_y=None)
        words.bind(width=lambda wd, v: setattr(wd, 'text_size', (v, None)),
                   texture_size=lambda wd, v: setattr(wd, 'height', v[1]))
        sc = ScrollView()
        sc.add_widget(words)
        box.add_widget(sc)
        box.add_widget(_button('Close', pop.dismiss, size_hint_y=None, height=dp(30)))
        pop.open()

    # ------------------------------------------------------------ dialogs

    def _dialog(self, title: str, width: int = 640, height: int = 360):
        """A small window over the viewer: (the window, its column of rows,
        a function that makes a text box whose keys stay with it)."""
        box = BoxLayout(orientation='vertical', spacing=dp(4), padding=dp(10))
        with box.canvas.before:
            Color(*PANEL)
            bg = Rectangle(pos=box.pos, size=box.size)
        box.bind(pos=lambda w, v: setattr(bg, 'pos', v),
                 size=lambda w, v: setattr(bg, 'size', v))
        head = _label(title, dim=False, height=24)
        head.bold = True
        box.add_widget(head)
        pop = ModalView(size_hint=(None, None), size=(dp(width), dp(height)),
                        auto_dismiss=False)
        pop.add_widget(box)
        mine: list = []

        def gone(*_):
            for w in mine:
                if w in self._inputs:
                    self._inputs.remove(w)
        pop.bind(on_dismiss=gone)

        def field(text='', width=None):
            t = TextInput(text=str(text), multiline=False, write_tab=False, font_size='12sp',
                          background_normal='', background_active='',
                          background_color=PANEL2, foreground_color=TXT, cursor_color=TXT,
                          padding=(dp(6), dp(6), dp(6), dp(2)), size_hint_y=None,
                          height=dp(28))
            if width is not None:
                t.size_hint_x = None
                t.width = dp(width)
            self._inputs.append(t)
            mine.append(t)
            return t
        return pop, box, field

    @staticmethod
    def _named(text: str, width: int = 150):
        return _label(text, dim=False, height=28, size_hint_x=None, width=dp(width))

    def _choose_dest(self, start: str, title: str, then):
        """The folder window (Windows' own, else Kivy's): ``then(folder)``."""
        path = self._ask('folder', start, title)
        if path is None:
            self._kivy_chooser(start, True, then)
        elif path:
            then(path)

    def _job_running(self) -> bool:
        if self._job is not None and self._job.is_alive():
            self.say_job('A job is running: stop it first ("Stop job")')
            return True
        return False

    def _run_folder(self, run) -> str:
        """The run's own folder: where its processed files go (owner's
        wish, 2026-12-22), in a folder ``processed_<time>``."""
        path = (run.path if run is not None else self.cat.root).rstrip('\\/')
        return path if os.path.isdir(path) else (os.path.dirname(path) or path)

    def process_all(self):
        """Every kept well at every kept timepoint, shading-corrected (when
        on) and stitched as one picture, the ticked channels with their
        look-up tables, in a NEW folder inside the one chosen, the run's
        own folder first: ``<run>/processed_<time>``
        (``data_viewer.process_run``). Never in the run's data folders."""
        if self.cat is None or not self.cat.groups or self.picture is not None:
            self.say_job('Open a run and show its Plate or a Well first')
            return
        if self._job_running():
            return
        cat = self.cat
        sel = dv.Selection.from_json(self.sel.to_json())
        channels = sel.keep_colours(cat.colours)
        if not channels:
            self.say_job('No channel is ticked')
            return
        groups = self._process_groups()
        label = self.run_label
        run = dv.run_of_groups(cat, groups, label)
        shade = self.shade_on
        even, petals = self.even_on, self.petals_on
        sweep = self.sweep_on
        steady, report, bleed = self.steady_on, self.report_on, self.bleed_on
        shared = self.shared_on
        flatten = self._flatten_spec()
        denoise, fuse = self.denoise_level, self.fuse_on
        ref = self.stitch_ref
        ranges = {c: v for c, v in self.ranges.items() if c in channels}
        many = len(channels) > 1
        outputs = dict(stitched=self.out_stitched,
                       composite=self.out_composite and many,
                       timelapses=self.out_lapses,
                       composite_timelapses=self.out_lapses and self.out_composite_lapse)
        if not (outputs['stitched'] or outputs['composite'] or outputs['timelapses']):
            self.say_job('Nothing to make: switch on at least one of 1 - 4')
            return

        def go(dest, carry):
            def fn(cancel):
                folder = dv.process_run(cat, dest, channels, shade, sel,
                                        status_cb=self.say_job, cancel=cancel,
                                        groups=groups, run=label, carry_on=carry,
                                        ref=ref, ranges=ranges, even=even, petals=petals,
                                        sweep=sweep,
                                        flatten=flatten, denoise=denoise, fuse=fuse,
                                        steady=steady, report=report, bleed=bleed,
                                        shared=shared,
                                        **outputs)
                self._last_out = folder
                doc = dv.processed_info(folder) or {}
                left = [f'{c}: {w}' for c, w in (doc.get('gains') or {}).items()
                        if str(w).startswith(('not corrected', 'no '))]
                n_c = len(doc.get('composites', ()))
                n_l = len(doc.get('timelapses', ()))
                n_v = len(doc.get('composite_timelapses', ()))
                return (f"Processed: {len(doc.get('files', ()))} stitched files"
                        + (f", {n_c} composite slices" if n_c else '')
                        + (f", {n_l} time-lapses (one per channel per well)" if n_l else '')
                        + (f", {n_v} composite time-lapses" if n_v else '')
                        + f" in {folder} (placed by "
                        + ('the automatic choice' if ref == 'auto' else ref) + ')'
                        + ('.  Shading ' + '; '.join(left) if left else ''))
            self._run_job('Processing', fn)

        def chosen(dest):
            try:
                dest = dv.check_destination(cat, dest)
            except ValueError as e:
                self.say_job(str(e))
                return
            doc = dv.processed_info(dest, cat, run)
            if doc is None:
                go(dest, False)
                return
            pop, box, _field = self._dialog('This is a processed folder of this run', 600, 210)
            box.add_widget(_label(
                f"{dest}\nholds {len(doc.get('files', ()))} processed files"
                + ('' if doc.get('complete') else ' (it was not finished)')
                + '. Carry on there (what is finished is left; the channels, reference '
                'channel, shading and rejections must be the same), or make a new folder '
                'beside it?',
                dim=False, wrap=True))
            box.add_widget(Widget())

            def pick(carry):
                pop.dismiss()
                go(dest if carry else os.path.dirname(dest.rstrip('\\/')) or dest, carry)
            box.add_widget(_row(_button('Carry on there', lambda: pick(True), accent=True),
                                _button('New folder', lambda: pick(False)),
                                _button('Cancel', pop.dismiss)))
            pop.open()
        self._choose_dest(self._run_folder(run),
                          'Where the processed run goes: the run\'s own folder (a new '
                          'folder processed_<time> is made in it), or another folder',
                          chosen)

    def make_report(self):
        """The report of a processed folder of this run
        (``processing_report.write``: ``processing_report.html`` and
        ``image_metadata.json`` in that folder, nothing else written), on
        the job thread, then opened in the browser. One processed folder:
        that one; several: chosen from a list (newest first), or another
        folder of this run chosen with the folder window."""
        if self.cat is None or not self.cat.groups or self.picture is not None:
            self.say_job('Open a run first')
            return
        if self._job_running():
            return
        cat = self.cat
        run = dv.run_of_groups(cat, None, self.run_label)
        folders = [f for f in dv.processed_folders(self._run_folder(run))
                   if dv.processed_info(f, cat, run) is not None]
        last = self._last_out
        if (last and os.path.isdir(last) and dv.processed_info(last, cat, run) is not None
                and all(os.path.normcase(os.path.abspath(last)) != os.path.normcase(os.path.abspath(f))
                        for f in folders)):
            folders.append(last)

        def go(folder):
            def fn(cancel):
                import processing_report
                path = processing_report.write(folder, cat=cat, status_cb=self.say_job,
                                               cancel=cancel)
                self._last_out = folder
                try:
                    os.startfile(path)
                    opened = ' (opened in the browser: print it or save it as PDF from there)'
                except Exception:
                    opened = ''
                return f'Report written: {path}{opened}'
            self._run_job('Writing the report', fn)

        def other():
            def chosen(dest):
                if dv.processed_info(dest, cat, run) is None:
                    self.say_job(f'{dest} is not a processed folder of this run '
                                 '(it has no processing.json made from this run)')
                    return
                go(dest)
            self._choose_dest(self._run_folder(run),
                              'The processed folder to report on (a folder with processing.json)',
                              chosen)
        if not folders:
            self.say_job('This run has no processed folder in its own folder yet: process it '
                         '(PROCESS tab, START processing), or choose the processed folder')
            other()
            return
        if len(folders) == 1:
            go(folders[0])
            return
        pop, box, _field = self._dialog('Report on which processing of this run?', 620,
                                        min(140 + 40 * len(folders), 520))
        for f in sorted(folders, key=lambda f: os.path.basename(f.rstrip('\\/')), reverse=True):
            doc = dv.processed_info(f) or {}
            name = os.path.basename(f.rstrip('\\/'))
            text = (f"{name}: {len(doc.get('files', ()))} files"
                    + ('' if doc.get('complete') else ', not finished')
                    + (', has a report' if os.path.isfile(os.path.join(f, 'processing_report.html'))
                       else ''))
            box.add_widget(_row(_button(text, lambda f=f: (pop.dismiss(), go(f)))))
        box.add_widget(Widget())
        box.add_widget(_row(_button('Another folder...', lambda: (pop.dismiss(), other())),
                            _button('Cancel', pop.dismiss)))
        pop.open()

    def make_videos(self):
        """A video of the well shown, or one of every kept well, in
        ``<folder chosen>/videos`` (``data_viewer.make_videos``): from the
        processed files when the folder is a processed folder of this run,
        else stitched for the video with the PROCESS settings."""
        if self.cat is None or not self.cat.groups or self.picture is not None:
            self.say_job('Open a run and show a well first')
            return
        if self._job_running():
            return
        cat = self.cat
        fmt = dict(VIDEO_FORMATS).get(self.fmt_spinner.text)
        if fmt is None:
            self.say_job('No video format can be written here (it needs OpenCV or Pillow)')
            return
        fps = float(self.fps_spinner.text)
        sel = dv.Selection.from_json(self.sel.to_json())
        channels = sel.keep_colours(cat.colours)
        if not channels:
            self.say_job('No channel is ticked')
            return
        if self.what_spinner.text == WHAT_ONE:
            if self.group not in cat.groups:
                self.say_job('Choose a well first')
                return
            wells = [self.group]
            sel.set_well(self.group, False)         # asked for by name
        else:
            wells = self._process_groups()
        if len(sel.timepoints(cat)) < 2:
            self.say_job('One timepoint kept: there is nothing to make a video of')
            return
        run = dv.run_of_groups(cat, wells, self.run_label)
        ranges = {c: v for c, v in self.ranges.items() if c in channels}
        z = int(self.z) if self.n_z > 1 else None
        shade = self.shade_on
        even, petals = self.even_on, self.petals_on
        sweep = self.sweep_on
        steady, bleed, shared = self.steady_on, self.bleed_on, self.shared_on
        flatten = self._flatten_spec()
        denoise, fuse = self.denoise_level, self.fuse_on
        ref = self.stitch_ref
        # (as the view shows it: its curve, and turned back like the view)
        gamma, turned = float(getattr(self, 'gamma', 1.0)), bool(self.view.turned)
        # (the video shows the channels shown above the picture)
        channels = [c for c in channels if c in self.view_set] or channels

        def chosen(dest):
            try:
                dest = dv.check_destination(cat, dest)
            except ValueError as e:
                self.say_job(str(e))
                return

            def fn(cancel):
                done = dv.make_videos(cat, dest, wells, fmt, fps, channels=channels,
                                      shading=shade, selection=sel, ranges=ranges, z=z,
                                      status_cb=self.say_job, cancel=cancel, ref=ref,
                                      even=even, petals=petals, flatten=flatten,
                                      sweep=sweep,
                                      denoise=denoise, fuse=fuse, gamma=gamma,
                                      turned=turned, steady=steady, bleed=bleed,
                                      shared=shared)
                self._last_out = os.path.join(dest, dv.VIDEO_DIR)
                if not done:
                    return 'No video was made'
                d = done[-1]
                return (f"{len(done)} video" + ('' if len(done) == 1 else 's')
                        + f" in {os.path.join(dest, dv.VIDEO_DIR)} ({d['frames']} frames of "
                        f"{d['size'][0]} x {d['size'][1]} at {d['fps']:g} per second, "
                        f"{d['codec']}; frames "
                        + ('from ' if d['from'].startswith('the ') else '') + f"{d['from']})"
                        + (f"; {d['note']}" if d['note'] else ''))
            self._run_job('Video' + ('' if len(wells) == 1 else 's'), fn)
        start = self._last_out if os.path.isdir(self._last_out or '') else ''
        if not start:
            # (the run's newest processed folder, else the run's own folder)
            made = dv.processed_folders(self._run_folder(run))
            start = made[-1] if made else self._run_folder(run)
        if os.path.basename(start) == dv.VIDEO_DIR:
            start = os.path.dirname(start)
        self._choose_dest(start, 'Where the videos go (in a folder "videos" there): a '
                                 'processed folder of the run, the run\'s own folder, or '
                                 'another folder', chosen)

    def export(self, kind: str):
        if self.shown is None or self.cat is None:
            self.say_job('Nothing shown to export')
            return
        geometry, raw, rgb, prm = self.shown
        root = self.cat.root
        stamp = time.strftime('%Y%m%d_%H%M%S')
        name = dv._clean(self._what(prm)) + '_' + stamp
        path = os.path.join(root, dv.EXPORT_OUT, f'{name}.{kind}')
        outlines = self.view.show_outlines
        um = self._view_um()
        turned = self.view.turned

        def fn(cancel):
            # As it is shown: a run's picture turned back (A1 top left).
            if kind == 'png':
                pic = dv.turn_180(rgb) if turned else rgb
                if outlines and isinstance(geometry, dv.Mosaic):
                    tiles = geometry.tiles
                    wells = geometry.wells if isinstance(geometry, dv.Overview) else None
                    if turned:
                        tiles, wells = dv.turn_rects(tiles, wells, rgb.shape[1], rgb.shape[0])
                    pic = dv.draw_outlines(pic, tiles,
                                           labels=not isinstance(geometry, dv.Overview),
                                           wells=wells)
                dv.export_view(path, pic, cat=self.cat)
            else:
                data = next(iter(raw.values())) if len(raw) == 1 else rgb
                dv.export_view(path, dv.turn_180(data) if turned else data, um, cat=self.cat)
            return f'Written: {path}'
        self._run_job('Exporting the view', fn)

    def open_output(self):
        if self.cat is None:
            return
        for d in (dv.STITCH_OUT, dv.SHADING_OUT, dv.EXPORT_OUT, dv.SEAMLESS_OUT):
            p = os.path.join(self.cat.root, d)
            if os.path.isdir(p):
                break
        else:
            p = self.cat.root
        if self._last_out and os.path.isdir(self._last_out):
            p = self._last_out          # what was processed / the videos made last
        try:
            os.startfile(p)
        except Exception as e:
            self.say_job(f'Could not open {p}: {e}')


def open_data_viewer(app, folder: str | None = None) -> DataViewer:
    """Open the data viewer over the whole window, on ``folder`` (a run, a
    tile scan, an acquisition, any folder of them, or ONE file) or, without
    one, with the folder window to choose it."""
    v = DataViewer(app, folder)
    v.popup.open()
    return v
