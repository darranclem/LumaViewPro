"""The data viewer window: look at a run, a tile scan, an acquisition or a
recording without taking it elsewhere, see how the tiles of every well
stitch together and where the wells lie on the plate, and post-process
(stitch, shading-correct, export) into new files beside the data.

Opened with ``open_data_viewer(app, folder=None)``. All reading and making of
pictures is done on a thread of the window's own (``_Worker``): the window
never waits for the disk. The logic is in ``data_viewer.py``.

Views:
- Plate: every well's tiles at their stage positions (from the reduced copies
  the files store), well names and outlines; click a well to open it.
- Well: the well's tiles placed where the stage was (or stitched by Quark),
  blended, with each tile's outline and name; click a tile to see it alone.
- Image: one position, one plane.
Mouse wheel zooms about the pointer, dragging pans, right-click goes back
up (Image -> Well -> Plate), "Fit" shows all of it.
"""

from __future__ import annotations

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
from kivy.uix.togglebutton import ToggleButton

import data_viewer as dv

# The app's colours (lumaviewpro.kv).
BG = (0.118, 0.118, 0.129, 1)
PANEL = (0.161, 0.165, 0.180, 1)
PANEL2 = (0.196, 0.200, 0.216, 1)
ACCENT = (0.0, 0.62, 0.84, 1)
RED = (0.75, 0.20, 0.17, 1)
TXT = (0.88, 0.89, 0.90, 1)
TXT_DIM = (0.60, 0.62, 0.65, 1)

VIEW_SIDE = 4096            # the largest picture the window makes (pixels a side)
CACHE = 6                   # pictures kept, so that going back is immediate


# ------------------------------------------------------------- small widgets

def _slider_top(img: np.ndarray) -> float:
    """The top of the brightness sliders for a picture: 255 for 8 bits,
    4095 for 12-bit samples in 16 bits, else the type's (or the data's) top."""
    if img.dtype == np.uint8:
        return 255.0
    peak = float(img.max()) if img.size else 1.0
    if img.dtype.kind in 'ui':
        return 4095.0 if peak <= 4095 else float(np.iinfo(img.dtype).max)
    return max(peak, 1.0)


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


# ----------------------------------------------------------------- the view

class ImageView(StencilView):
    """A picture that zooms about the pointer (wheel) and pans (drag), with
    outlines and names drawn over it. Positions in the picture are its
    pixels, (0, 0) the top-left corner, y down."""

    def __init__(self, on_pick=None, on_back=None, **kw):
        super().__init__(**kw)
        self.on_pick = on_pick
        self.on_back = on_back
        self.img_w = self.img_h = 0
        self.s = 1.0
        self.ox = self.oy = 0.0         # picture's top-left from the widget's top-left
        self.texture = None
        self.rects = []                 # (x, y, w, h, name, missing)
        self.outlines = []              # (cx, cy, w, h, shape)
        self.names = []                 # (x, y, name): well names above their tiles
        self.highlight = None
        self.show_outlines = True
        self._labels: dict = {}
        self._down = None
        self.bind(pos=lambda *_: self.redraw(), size=self._resized)

    # --- the picture

    def set_picture(self, rgb: np.ndarray, keep_view: bool = False):
        h, w = rgb.shape[:2]
        tex = Texture.create(size=(w, h), colorfmt='rgb')
        tex.blit_buffer(np.ascontiguousarray(rgb[::-1]).tobytes(), colorfmt='rgb',
                        bufferfmt='ubyte')
        same = (w, h) == (self.img_w, self.img_h)
        self.texture = tex
        self.img_w, self.img_h = w, h
        if keep_view and same:
            self.redraw()
        else:
            self.fit()

    def clear_picture(self):
        self.texture = None
        self.img_w = self.img_h = 0
        self.rects, self.outlines, self.names = [], [], []
        self.redraw()

    def fit(self):
        if not self.img_w or self.width <= 0:
            self.redraw()
            return
        self.s = min(self.width / self.img_w, self.height / self.img_h)
        self.ox = (self.width - self.img_w * self.s) / 2.0
        self.oy = (self.height - self.img_h * self.s) / 2.0
        self.redraw()

    def _resized(self, *_):
        self.fit()

    def to_picture(self, X, Y):
        return (X - self.x - self.ox) / self.s, (self.top - Y - self.oy) / self.s

    def to_screen(self, px, py):
        return self.x + self.ox + px * self.s, self.top - self.oy - py * self.s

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
            x0, y0 = self.to_screen(0, self.img_h)
            Rectangle(texture=self.texture, pos=(x0, y0),
                      size=(self.img_w * self.s, self.img_h * self.s))
            if not self.show_outlines:
                return
            for cx, cy, w, h, shape in self.outlines:
                X, Y = self.to_screen(cx - w / 2.0, cy + h / 2.0)
                Color(0.0, 0.63, 1.0, 0.8)
                if shape == 'round':
                    Line(ellipse=(X, Y, w * self.s, h * self.s), width=1.1)
                else:
                    Line(rectangle=(X, Y, w * self.s, h * self.s), width=1.1)
            for x, y, w, h, name, missing in self.rects:
                X, Y = self.to_screen(x, y + h)
                if missing:
                    Color(0.55, 0.55, 0.58, 0.7)
                else:
                    Color(1.0, 0.78, 0.0, 0.85)
                Line(rectangle=(X, Y, w * self.s, h * self.s), width=1.0)
                if name and w * self.s > dp(46):
                    tex = self._text(name, 10)
                    Color(0, 0, 0, 0.55)
                    Rectangle(pos=(X + dp(2), Y + h * self.s - tex.height - dp(2)),
                              size=tex.size)
                    if missing:
                        Color(0.7, 0.7, 0.7, 1)
                    else:
                        Color(1.0, 0.85, 0.3, 1)
                    Rectangle(texture=tex, pos=(X + dp(2), Y + h * self.s - tex.height - dp(2)),
                              size=tex.size)
            for x, y, name in self.names:
                tex = self._text(name, 12)
                X, Y = self.to_screen(x, y)
                Color(0, 0, 0, 0.6)
                Rectangle(pos=(X, Y + dp(1)), size=tex.size)
                Color(1, 1, 1, 1)
                Rectangle(texture=tex, pos=(X, Y + dp(1)), size=tex.size)
            if self.highlight is not None:
                x, y, w, h = self.highlight
                X, Y = self.to_screen(x, y + h)
                Color(*ACCENT)
                Line(rectangle=(X, Y, w * self.s, h * self.s), width=2.0)

    # --- the mouse

    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos):
            return False
        button = getattr(touch, 'button', 'left')
        if button in ('scrollup', 'scrolldown'):
            # Kivy reports wheel-forward as 'scrolldown': zoom in.
            f = 1.25 if button == 'scrolldown' else 1 / 1.25
            if self.img_w:
                px, py = self.to_picture(*touch.pos)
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
        return True

    def on_touch_move(self, touch):
        if touch.grab_current is not self or self._down is None:
            return False
        x0, y0, ox, oy = self._down
        self.ox = ox + (touch.x - x0)
        self.oy = oy - (touch.y - y0)
        self.redraw()
        return True

    def on_touch_up(self, touch):
        if touch.grab_current is not self:
            return False
        touch.ungrab(self)
        down, self._down = self._down, None
        if down is not None and abs(touch.x - down[0]) + abs(touch.y - down[1]) < dp(5):
            if self.on_pick is not None and self.img_w:
                self.on_pick(*self.to_picture(*touch.pos), touch.is_double_tap)
        return True


# ------------------------------------------------------------- the worker

class _Worker:
    """One thread that makes the pictures: only the newest request is done
    (a slider dragged over ten values makes one picture, not ten)."""

    def __init__(self):
        self._pending = None
        self._cv = threading.Condition()
        self._stop = False
        self.busy = False
        threading.Thread(target=self._run, daemon=True, name='data-viewer').start()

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
        self.colour = ''
        self.composite_on = False
        self.composite_set: list[str] = []
        self.t_index = 0
        self.z = 0
        self.level = 'auto'
        self.method = 'auto'
        self.shading = 'none'
        self.fix_method = 'tiles'
        self.run_label = None
        self.ranges: dict[str, tuple[float, float]] = {}
        self.auto: dict[str, bool] = {}
        self.data_top: dict[str, float] = {}
        self.shown = None               # (geometry, {colour: raw}, rgb, key)
        self._cache: dict = {}
        self._cache_order: list = []
        self._gen = 0
        self._quiet = False
        self._job: threading.Thread | None = None
        self._job_cancel = threading.Event()
        self.worker = _Worker()
        self._build()
        self.popup.bind(on_dismiss=lambda *_: self._closed())
        if folder:
            Clock.schedule_once(lambda dt: self.load_folder(folder), 0)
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
                               size_hint_x=None, width=dp(120)))
        top.add_widget(_button('Reload', lambda: self.load_folder(self.folder),
                               size_hint_x=None, width=dp(70)))
        self.path_label = _label('No folder open', dim=False, height=28)
        top.add_widget(self.path_label)
        top.add_widget(_button('Close', lambda: self.popup.dismiss(),
                               size_hint_x=None, width=dp(80)))
        root.add_widget(top)

        middle = BoxLayout(spacing=dp(6))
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
                                   state='down', size_hint_x=None, width=dp(80))
        modes.add_widget(self.outline_btn)
        modes.add_widget(_button('Fit', lambda: self.view.fit(), size_hint_x=None,
                                 width=dp(50)))
        modes.add_widget(_button('Back', self.back, size_hint_x=None, width=dp(60)))
        centre.add_widget(modes)
        self.view = ImageView(on_pick=self.picked, on_back=self.back)
        centre.add_widget(self.view)
        self.info = _label('', dim=False, height=20)
        centre.add_widget(self.info)
        middle.add_widget(centre)
        middle.add_widget(self._right_panel())
        root.add_widget(middle)

        self.status = _label('', dim=True, height=22)
        root.add_widget(self.status)
        self.popup = ModalView(size_hint=(1, 1), auto_dismiss=False,
                               background_color=(0, 0, 0, 1))
        self.popup.add_widget(root)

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
        box.add_widget(_label('Positions of the well'))
        sv, self.site_list = self._scroll_list()
        box.add_widget(sv)
        box.add_widget(_label('Stitched pictures and other files'))
        sv, self.product_list = self._scroll_list()
        sv.size_hint_y = 0.5
        box.add_widget(sv)
        return box

    def _right_panel(self):
        # In a scroll view: it is taller than a small screen.
        box = BoxLayout(orientation='vertical', size_hint_y=None, spacing=dp(4),
                        padding=(0, 0, dp(8), 0))
        box.bind(minimum_height=box.setter('height'))
        box.add_widget(_label('Colour'))
        self.colour_spinner = _spinner([], '', self._colour_picked)
        box.add_widget(self.colour_spinner)
        self.comp_btn = _toggle('Composite of the colours ticked',
                                lambda b: self._composite(b.state == 'down'))
        box.add_widget(self.comp_btn)
        self.comp_row = GridLayout(cols=3, size_hint_y=None, height=dp(28), spacing=dp(2))
        box.add_widget(self.comp_row)

        self.t_label = _label('Timepoint')
        box.add_widget(self.t_label)
        self.t_slider = Slider(min=0, max=1, step=1, value=0, size_hint_y=None, height=dp(26))
        self.t_slider.bind(value=lambda *_: self._slider_moved())
        box.add_widget(self.t_slider)
        self.z_label = _label('Z plane')
        box.add_widget(self.z_label)
        self.z_slider = Slider(min=0, max=1, step=1, value=0, size_hint_y=None, height=dp(26))
        self.z_slider.bind(value=lambda *_: self._slider_moved())
        box.add_widget(self.z_slider)

        self.level_spinner = _spinner(['auto'], 'auto', self._level_picked)
        box.add_widget(_row(_label('Level', height=28, size_hint_x=None, width=dp(70)),
                            self.level_spinner))
        self.method_spinner = _spinner(
            [dv.STITCH_LABELS[m] for m in dv.STITCH_METHODS], dv.STITCH_LABELS['auto'],
            self._method_picked)
        box.add_widget(_label('Stitching (Well view)'))
        box.add_widget(self.method_spinner)
        self.shading_spinner = _spinner(
            [dv.SHADING_LABELS[m] for m in dv.SHADING_MODES], dv.SHADING_LABELS['none'],
            self._shading_picked)
        box.add_widget(_label('Shading (shown)'))
        box.add_widget(self.shading_spinner)

        box.add_widget(_label('Brightness (colour chosen)'))
        self.lo_slider = Slider(min=0, max=4095, value=0, size_hint_y=None, height=dp(24))
        self.hi_slider = Slider(min=0, max=4095, value=4095, size_hint_y=None, height=dp(24))
        for s in (self.lo_slider, self.hi_slider):
            s.bind(value=lambda *_: self._brightness_moved())
        self.range_label = _label('')
        box.add_widget(_row(_label('min', height=24, size_hint_x=None, width=dp(30)),
                            self.lo_slider, height=24))
        box.add_widget(_row(_label('max', height=24, size_hint_x=None, width=dp(30)),
                            self.hi_slider, height=24))
        box.add_widget(_row(self.range_label, _button('Auto', self._auto_pressed,
                                                      size_hint_x=None, width=dp(60))))

        box.add_widget(_label('Post-processing (new files beside the data)'))
        box.add_widget(_row(_button('Stitch this well', lambda: self.stitch(False)),
                            _button('Stitch all wells', lambda: self.stitch(True))))
        self.fix_spinner = _spinner(['shading from the tiles', 'BaSiC (Quark)',
                                     'flatten each (Quark)'], 'shading from the tiles',
                                    self._fix_picked)
        box.add_widget(_row(_button('Shading-correct copy', self.correct), self.fix_spinner))
        box.add_widget(_row(_button('Export view PNG', lambda: self.export('png')),
                            _button('Export data TIFF', lambda: self.export('tiff'))))
        box.add_widget(_row(_button('Open output folder', self.open_output),
                            _button('Stop job', self.stop_job)))
        self.job_label = _label('', wrap=True)
        box.add_widget(self.job_label)
        sv = ScrollView(do_scroll_x=False, bar_width=dp(6), size_hint_x=None, width=dp(262))
        sv.add_widget(box)
        return sv

    # ------------------------------------------------------------ status

    def say(self, text: str):
        Clock.schedule_once(lambda dt: setattr(self.status, 'text', str(text)), 0)

    def say_job(self, text: str):
        Clock.schedule_once(lambda dt: setattr(self.job_label, 'text', str(text)), 0)

    def _closed(self):
        self.worker.stop()
        self._job_cancel.set()

    # ------------------------------------------------------------ folder

    def choose_folder(self):
        start = self.folder or getattr(self.app, 'output_dir', '') or ''
        try:
            import tkinter
            from tkinter import filedialog
            tk = tkinter.Tk()
            tk.withdraw()
            tk.attributes('-topmost', True)
            path = filedialog.askdirectory(
                parent=tk, mustexist=True, title='A run, tile scan or other data folder',
                initialdir=start if os.path.isdir(start) else None)
            tk.destroy()
        except Exception:
            self._kivy_chooser(start)
            return
        if path:
            self.load_folder(os.path.normpath(path))

    def _kivy_chooser(self, start: str):
        from kivy.uix.filechooser import FileChooserListView
        box = BoxLayout(orientation='vertical', spacing=dp(4), padding=dp(6))
        chooser = FileChooserListView(path=start if os.path.isdir(start) else os.path.expanduser('~'),
                                      dirselect=True)
        box.add_widget(chooser)
        pop = ModalView(size_hint=(0.7, 0.8))

        def use(*_):
            path = chooser.selection[0] if chooser.selection else chooser.path
            pop.dismiss()
            self.load_folder(path)
        box.add_widget(_row(_button('Open this folder', use, accent=True),
                            _button('Cancel', pop.dismiss)))
        pop.add_widget(box)
        pop.open()

    def load_folder(self, folder: str):
        if not folder:
            return
        self.folder = folder
        self.path_label.text = folder
        self.say(f'Reading {folder}...')
        self._gen += 1
        gen = self._gen

        def work():
            try:
                cat = dv.open_folder(folder, status_cb=self.say)
            except Exception as e:
                self.say(f'Could not read {folder}: {e}')
                return
            Clock.schedule_once(lambda dt: self._catalogue_ready(cat, gen), 0)
        self.worker.submit(work)

    def _catalogue_ready(self, cat: dv.Catalogue, gen: int):
        if gen != self._gen:
            return
        self.cat = cat
        self._cache.clear()
        self._cache_order.clear()
        self.ranges.clear()
        self.auto.clear()
        self.data_top.clear()
        runs = list(cat.runs)
        self.run_row.opacity = 1 if len(runs) > 1 else 0
        self.run_row.disabled = len(runs) <= 1
        with_wells = [r for r in runs if any(g.run == r and g.is_well for g in cat.groups.values())]
        self.run_label = (with_wells or runs or [None])[0] if len(runs) > 1 else None
        self._quiet = True
        self.run_spinner.values = [r or '(this folder)' for r in runs]
        self.run_spinner.text = (self.run_label or '(this folder)') if runs else ''
        colours = cat.colours
        self.colour_spinner.values = colours
        self.colour = colours[0] if colours else ''
        self.colour_spinner.text = self.colour
        self.composite_set = list(colours)
        self.comp_row.clear_widgets()
        for c in colours:
            self.comp_row.add_widget(_toggle(c, lambda b, c=c: self._tick(c, b.state == 'down'),
                                             state='down'))
        self.comp_row.height = dp(30) * max((len(colours) + 2) // 3, 1)
        n_t = len(cat.timepoints)
        self.t_slider.max = max(n_t - 1, 1)
        self.t_slider.value = 0
        self.t_slider.disabled = n_t <= 1
        self.z_slider.max = max(cat.max_z - 1, 1)
        self.z_slider.value = cat.max_z // 2
        self.z_slider.disabled = cat.max_z <= 1
        self.level_spinner.values = ['auto'] + [str(k) for k in range(max(cat.max_levels, 1))]
        self.level_spinner.text = 'auto'
        self.level = 'auto'
        self.t_index, self.z = 0, cat.max_z // 2
        self._quiet = False
        self._fill_lists()
        notes = ('; ' + '; '.join(cat.notes[:3])) if cat.notes else ''
        self.say(cat.summary() + notes)
        groups = self._groups_in_run()
        if not groups and cat.products:
            self.show_product(cat.products[0])
            return
        self.group = groups[0] if groups else ''
        sites = list(cat.groups[self.group].positions) if self.group else []
        self.site = sites[0] if sites else ''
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
        if self.cat is None:
            return
        for k in self._groups_in_run():
            g = self.cat.groups[k]
            text = f'{g.name}  ({len(g.positions)})'
            b = _toggle(text, lambda b, k=k: self.open_group(k), group='dv_group',
                        state='down' if k == self.group else 'normal')
            b.halign = 'left'
            self.group_list.add_widget(b)
        self._fill_sites()
        self.product_list.clear_widgets()
        for path in self.cat.products:
            name = os.path.relpath(path, self.cat.root)
            self.product_list.add_widget(_toggle(name, lambda b, p=path: self.show_product(p),
                                                 group='dv_product',
                                                 state='down' if path == self.product else 'normal'))

    def _fill_sites(self):
        self.site_list.clear_widgets()
        if self.cat is None or self.group not in self.cat.groups:
            return
        for site, p in self.cat.groups[self.group].positions.items():
            text = site if p.xy_known else f'{site} (no stage position)'
            self.site_list.add_widget(_toggle(text, lambda b, s=site: self.open_site(s),
                                              group='dv_site',
                                              state='down' if site == self.site else 'normal'))

    # ------------------------------------------------------------ choices

    def set_mode(self, mode: str):
        self.mode = mode
        for m, b in self.mode_buttons.items():
            b.state = 'down' if m == mode else 'normal'
        self.request(keep_view=False)

    def open_group(self, key: str):
        if self.cat is None or key not in self.cat.groups:
            return
        self.group = key
        sites = list(self.cat.groups[key].positions)
        if self.site not in sites:
            self.site = sites[0] if sites else ''
        self._fill_sites()
        for b in self.group_list.children:
            b.state = 'down' if b.text.startswith(self.cat.groups[key].name + '  (') else 'normal'
        self.set_mode('well' if len(sites) > 1 else 'image')

    def open_site(self, site: str):
        self.site = site
        self._fill_sites()
        self.set_mode('image')

    def show_product(self, path: str):
        self.product = path
        self.mode = 'product'
        for b in self.mode_buttons.values():
            b.state = 'normal'
        self.request(keep_view=False)

    def back(self):
        if self.mode == 'image' and self.cat is not None and self.group in self.cat.groups \
                and len(self.cat.groups[self.group].positions) > 1:
            self.set_mode('well')
        elif self.mode in ('image', 'well', 'product') and len(self._groups_in_run()) > 1:
            self.set_mode('plate')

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
        if on and colour not in self.composite_set:
            self.composite_set.append(colour)
        elif not on and colour in self.composite_set:
            self.composite_set.remove(colour)
        if self.composite_on:
            self.request(keep_view=True)

    def _composite(self, on):
        self.composite_on = on
        self.request(keep_view=True)

    def _slider_moved(self):
        if self._quiet:
            return
        self.t_index = int(round(self.t_slider.value))
        self.z = int(round(self.z_slider.value))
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

    def _fix_picked(self, text):
        self.fix_method = {'BaSiC (Quark)': 'basic',
                           'flatten each (Quark)': 'flatten'}.get(text, 'tiles')

    def _outlines(self, on):
        self.view.show_outlines = on
        self.view.redraw()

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
        self.range_label.text = f'{c}: {lo:.0f} .. {hi:.0f}' + (' (auto)' if self.auto.get(c, True)
                                                                else '')

    def _brightness_moved(self):
        if self._quiet or not self.colour:
            return
        lo, hi = float(self.lo_slider.value), float(self.hi_slider.value)
        if hi <= lo:
            hi = lo + 1.0
        self.ranges[self.colour] = (lo, hi)
        self.auto[self.colour] = False
        self.range_label.text = f'{self.colour}: {lo:.0f} .. {hi:.0f}'
        self.rerender()

    def _auto_pressed(self):
        if self.colour:
            self.auto[self.colour] = True
            self.ranges.pop(self.colour, None)
            self.rerender()

    # ------------------------------------------------------------ pictures

    def _params(self) -> dict:
        cat = self.cat
        t = cat.timepoints[min(self.t_index, len(cat.timepoints) - 1)] if cat.timepoints else 0
        colours = ([c for c in cat.colours if c in self.composite_set]
                   if self.composite_on else [self.colour])
        if not colours:
            colours = [self.colour]
        return {'mode': self.mode, 'group': self.group, 'site': self.site,
                'product': self.product, 'colours': [c for c in colours if c], 't': t,
                'z': int(self.z), 'level': self.level, 'method': self.method,
                'shading': self.shading, 'run': self.run_label}

    def _data_key(self, prm: dict, colour: str) -> tuple:
        return (prm['mode'], prm['group'], prm['site'] if prm['mode'] == 'image' else '',
                prm['product'] if prm['mode'] == 'product' else '', colour, prm['t'], prm['z'],
                prm['level'], prm['method'] if prm['mode'] == 'well' else '', prm['shading'],
                prm['run'] if prm['mode'] == 'plate' else '')

    def _remember(self, key, value):
        self._cache[key] = value
        if key in self._cache_order:
            self._cache_order.remove(key)
        self._cache_order.append(key)
        while len(self._cache_order) > CACHE:
            self._cache.pop(self._cache_order.pop(0), None)

    def _make(self, prm: dict, colour: str):
        """(geometry: a Mosaic, an Overview or None; the picture) of one colour.
        On the worker thread."""
        key = self._data_key(prm, colour)
        got = self._cache.get(key)
        if got is not None:
            return got
        cat = self.cat
        level = None if prm['level'] == 'auto' else int(prm['level'])
        mode = prm['mode']
        if mode == 'product':
            img = dv.read_product(prm['product'], 0)
            k = 0
            while max(img.shape[:2]) // (2 ** k) > VIEW_SIDE:
                k += 1
            got = (None, dv._reduce(img, 2 ** k))
        elif mode == 'plate':
            ov = dv.plate_overview(cat, colour, prm['t'], prm['z'], level, VIEW_SIDE,
                                   run=prm['run'], shading=prm['shading'], status_cb=self.say)
            got = (ov, ov.image)
        elif mode == 'well':
            m = dv.well_mosaic(cat, prm['group'], colour, prm['t'], prm['z'], level,
                               method=prm['method'], shading=prm['shading'],
                               max_pixels=VIEW_SIDE * VIEW_SIDE, status_cb=self.say)
            got = (m, m.image)
        else:
            img = dv.position_image(cat, prm['group'], prm['site'], colour, prm['t'], prm['z'],
                                    level or 0, prm['shading'])
            got = (None, img)
        self._remember(key, got)
        return got

    def request(self, keep_view: bool = True):
        """Make the picture of what is chosen now (on the worker thread)."""
        if self.cat is None:
            return
        if self.mode in ('well', 'image') and not self.group:
            return
        prm = self._params()
        self._gen += 1
        gen = self._gen
        self.say(self._what(prm) + ': reading...')

        def work():
            t0 = time.monotonic()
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
                rgb = self._render(raw)
            except dv.Cancelled:
                return
            except Exception as e:
                self.say(f'{self._what(prm)}: {e}')
                return
            took = time.monotonic() - t0
            Clock.schedule_once(lambda dt: self._show(gen, prm, geometry, raw, rgb,
                                                      keep_view, took), 0)
        self.worker.submit(work)

    def rerender(self):
        """The same pictures with other brightness settings."""
        if self.shown is None:
            return
        geometry, raw, _rgb, prm = self.shown
        self._gen += 1
        gen = self._gen

        def work():
            try:
                rgb = self._render(raw)
            except Exception as e:
                self.say(str(e))
                return
            Clock.schedule_once(lambda dt: self._show(gen, prm, geometry, raw, rgb, True, 0.0), 0)
        self.worker.submit(work)

    def _render(self, raw: dict) -> np.ndarray:
        for c, img in raw.items():
            if img.ndim == 2:
                self.data_top[c] = _slider_top(img)
                if self.auto.get(c, True) or c not in self.ranges:
                    self.ranges[c] = dv.auto_range(img)
                    self.auto[c] = True
        if len(raw) == 1:
            c, img = next(iter(raw.items()))
            if img.ndim == 3:
                return np.ascontiguousarray(img[..., :3]).astype(np.uint8)
            lo, hi = self.ranges[c]
            return dv.colourize(img, lo, hi, dv.tint_of(c) if c else (1.0, 1.0, 1.0))
        return dv.composite(raw, self.ranges)

    def _what(self, prm: dict) -> str:
        cols = '+'.join(prm['colours']) if prm['colours'] else ''
        tz = f"t{prm['t'] + 1}" + (f" z{prm['z'] + 1}" if self.cat and self.cat.max_z > 1 else '')
        if prm['mode'] == 'product':
            return os.path.basename(prm['product'])
        if prm['mode'] == 'plate':
            return f"Plate {cols} {tz}"
        if prm['mode'] == 'well':
            return f"{self._name(prm['group'])} {cols} {tz}"
        return f"{self._name(prm['group'])} {prm['site']} {cols} {tz}"

    def _name(self, key):
        if self.cat is not None and key in self.cat.groups:
            return self.cat.groups[key].name
        return key

    def _show_nothing(self, gen):
        if gen == self._gen:
            self.view.clear_picture()
            self.shown = None

    def _show(self, gen, prm, geometry, raw, rgb, keep_view, took):
        if gen != self._gen:
            return
        self.shown = (geometry, raw, rgb, prm)
        v = self.view
        v.rects, v.outlines, v.names, v.highlight = [], [], [], None
        if isinstance(geometry, dv.Overview):
            v.rects = [(t.x, t.y, t.w, t.h, '', t.missing) for t in geometry.tiles]
            v.outlines = [w.outline for w in geometry.wells if w.outline is not None]
            v.names = [(w.x, w.y, w.name) for w in geometry.wells]
        elif isinstance(geometry, dv.Mosaic):
            v.rects = [(t.x, t.y, t.w, t.h, t.site, t.missing) for t in geometry.tiles]
            if self.site:
                for t in geometry.tiles:
                    if t.site == self.site:
                        v.highlight = (t.x, t.y, t.w, t.h)
        v.set_picture(rgb, keep_view=keep_view)
        self._sync_brightness()
        img = next(iter(raw.values()))
        how = getattr(geometry, 'how', '')
        um = getattr(geometry, 'um_per_px', None)
        if prm['mode'] == 'image' and self.cat is not None:
            p = self.cat.position(prm['group'], prm['site'])
            lvl = 0 if prm['level'] == 'auto' else int(prm['level'])
            um = p.um * 2 ** lvl
            how = (f'stage {p.x_um / 1000:.3f}, {p.y_um / 1000:.3f} mm' if p.xy_known
                   else 'stage position not recorded')
        self.info.text = (f'{self._what(prm)}   {img.shape[1]} x {img.shape[0]} px'
                          + (f', {um:.3g} um/px' if um else '') + (f'   {how}' if how else ''))
        self.say(f'{self._what(prm)} shown ({took:.1f} s)' if took > 0.05 else
                 f'{self._what(prm)} shown')

    # ------------------------------------------------------------ clicks

    def picked(self, px, py, double):
        if self.shown is None:
            return
        geometry, raw, _rgb, prm = self.shown
        if isinstance(geometry, dv.Overview):
            w = geometry.well_at(px, py)
            if w is not None:
                self.open_group(w.key or w.name)
            return
        if isinstance(geometry, dv.Mosaic):
            t = geometry.tile_at(px, py)
            if t is not None:
                self.group = t.group
                self.open_site(t.site)
            return
        img = next(iter(raw.values()))
        x, y = int(px), int(py)
        if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
            vals = ', '.join(f'{c} {int(a[y, x]) if a.ndim == 2 else tuple(a[y, x])}'
                             for c, a in raw.items() if y < a.shape[0] and x < a.shape[1])
            self.say(f'pixel {x}, {y}: {vals}')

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

    def stitch(self, every: bool):
        if self.cat is None:
            return
        cat = self.cat
        prm = self._params()
        if every:
            groups = [g for g in self._groups_in_run() if cat.groups[g].is_well] \
                or self._groups_in_run()
        else:
            if not self.group:
                self.say_job('Choose a well first')
                return
            groups = [self.group]
        level = 0 if prm['level'] == 'auto' else int(prm['level'])

        def fn(cancel):
            paths = dv.stitch_to_files(cat, prm['colours'], groups, prm['t'], prm['z'], level,
                                       method=prm['method'], shading=prm['shading'],
                                       status_cb=self.say_job, cancel=cancel)
            Clock.schedule_once(lambda dt: self._products_changed(), 0)
            return (f'{len(paths)} stitched pictures in '
                    f'{os.path.join(cat.root, dv.STITCH_OUT)}')
        self._run_job('Stitching ' + (f'{len(groups)} wells' if every else self._name(self.group)),
                      fn)

    def _products_changed(self):
        if self.cat is None:
            return
        out = os.path.join(self.cat.root, dv.STITCH_OUT)
        try:
            for n in sorted(os.listdir(out)):
                p = os.path.join(out, n)
                if n.lower().endswith(dv._IMAGE_EXT) and p not in self.cat.products:
                    self.cat.products.append(p)
        except OSError:
            pass
        self._fill_lists()

    def correct(self):
        if self.cat is None or not self.colour:
            return
        cat, colour, method = self.cat, self.colour, self.fix_method
        groups = self._groups_in_run()

        def fn(cancel):
            rec = dv.shading_correct_to_files(cat, colour, groups, method=method,
                                              status_cb=self.say_job, cancel=cancel)
            return (f"{rec['planes']} {colour} planes corrected ({rec['how']}) in "
                    f"{rec['out_dir']}")
        self._run_job(f'Shading correction of {colour}', fn)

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

        def fn(cancel):
            if kind == 'png':
                pic = rgb
                if outlines and isinstance(geometry, dv.Mosaic):
                    wells = geometry.wells if isinstance(geometry, dv.Overview) else None
                    pic = dv.draw_outlines(rgb, geometry.tiles,
                                           labels=not isinstance(geometry, dv.Overview),
                                           wells=wells)
                dv.export_view(path, pic, cat=self.cat)
            else:
                data = next(iter(raw.values())) if len(raw) == 1 else rgb
                dv.export_view(path, data, getattr(geometry, 'um_per_px', None), cat=self.cat)
            return f'Written: {path}'
        self._run_job('Exporting the view', fn)

    def open_output(self):
        if self.cat is None:
            return
        for d in (dv.STITCH_OUT, dv.SHADING_OUT, dv.EXPORT_OUT):
            p = os.path.join(self.cat.root, d)
            if os.path.isdir(p):
                break
        else:
            p = self.cat.root
        try:
            os.startfile(p)
        except Exception as e:
            self.say_job(f'Could not open {p}: {e}')


def open_data_viewer(app, folder: str | None = None) -> DataViewer:
    """Open the data viewer over the whole window, on ``folder`` (a run, a
    tile scan, an acquisition or any folder of them) or, without one, with
    the folder window to choose it."""
    v = DataViewer(app, folder)
    v.popup.open()
    return v
