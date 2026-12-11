"""The shading corrector window: one image (a live frame or a file), a
shading model fitted to it (shading_models: automatic by Quark, linear,
curved, circular, smooth), fitted to the whole image or to marks put on the
background with the mouse, shown before / after / as a map; then kept as a
colour's reference (live view, snapshots, scans, protocol runs) or used to
correct a folder of images afterwards.

Opened with ``open_shading_tool(app)``.
"""

from __future__ import annotations

import os
import threading

import numpy as np
from kivy.clock import Clock
from kivy.graphics import Color, Line
from kivy.graphics.texture import Texture
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.spinner import Spinner

import shading_models as sm

SHOW = ('Original', 'Corrected', 'Shading map')
FIT_TO = ('Whole image (background found)', 'Marks (click empty background)')
FOLDER_WAYS = ('Each image fitted on its own', 'This map for every image')


def to_display(img: np.ndarray) -> np.ndarray:
    """8-bit grey RGB of a 2-D image, stretched between its 0.5th and
    99.5th percentiles."""
    f = np.asarray(img, dtype=np.float32)
    lo, hi = np.percentile(f, (0.5, 99.5))
    if hi <= lo:
        hi = lo + 1.0
    g = np.clip((f - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


class MarkImage(Image):
    """The image with the marks on it. Left click: a mark; right click: the
    nearest mark goes. ``on_marks`` is called with the list of marks
    (fractions of the image, x right, y down)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.fit_mode = 'contain'
        self.marks: list[tuple[float, float]] = []
        self.marking = False
        self.centre_first = False
        self.on_marks = None
        self.bind(pos=self.redraw, size=self.redraw)

    def _rect(self):
        nw, nh = self.norm_image_size
        return self.center_x - nw / 2.0, self.center_y - nh / 2.0, nw, nh

    def redraw(self, *_):
        self.canvas.after.clear()
        x, y, w, h = self._rect()
        r = max(sm.MARK_RADIUS * max(w, h), 4)
        with self.canvas.after:
            for i, (fx, fy) in enumerate(self.marks):
                sx, sy = x + fx * w, y + (1.0 - fy) * h
                if i == 0 and self.centre_first:
                    Color(1.0, 0.35, 0.25, 1)
                    Line(points=[sx - 2 * r, sy, sx + 2 * r, sy], width=1.2)
                    Line(points=[sx, sy - 2 * r, sx, sy + 2 * r], width=1.2)
                else:
                    Color(1.0, 0.85, 0.1, 1)
                Line(circle=(sx, sy, r), width=1.3)

    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos) or not self.marking:
            return super().on_touch_down(touch)
        x, y, w, h = self._rect()
        if w < 2 or h < 2:
            return True
        fx, fy = (touch.x - x) / w, 1.0 - (touch.y - y) / h
        if getattr(touch, 'button', 'left') == 'right':
            if self.marks:
                d = [(mx - fx) ** 2 + (my - fy) ** 2 for mx, my in self.marks]
                self.marks.pop(int(np.argmin(d)))
        elif 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
            self.marks.append((fx, fy))
        else:
            return True
        self.redraw()
        if self.on_marks:
            self.on_marks(list(self.marks))
        return True


class ShadingTool:
    def __init__(self, app):
        self.app = app
        self.image: np.ndarray | None = None
        self.what = ''                 # where the image came from
        self.model: dict | None = None
        self.gain_small: np.ndarray | None = None
        self._busy = False
        self._again = False
        self._build()

    # ------------------------------------------------------------ layout

    def _build(self):
        root = BoxLayout(orientation='horizontal', spacing=dp(8), padding=dp(6))
        left = BoxLayout(orientation='vertical', spacing=dp(4))
        self.view = MarkImage()
        self.view.on_marks = lambda marks: self.refit()
        left.add_widget(self.view)
        self.stats = Label(size_hint_y=None, height=dp(44), halign='left',
                           valign='middle', font_size='12sp')
        self.stats.bind(size=lambda w, s: setattr(w, 'text_size', s))
        left.add_widget(self.stats)
        root.add_widget(left)

        side = BoxLayout(orientation='vertical', spacing=dp(4),
                         size_hint_x=None, width=dp(330))

        def label(text, h=22):
            lab = Label(text=text, size_hint_y=None, height=dp(h),
                        halign='left', valign='middle', font_size='12sp')
            lab.bind(size=lambda w, s: setattr(w, 'text_size', s))
            side.add_widget(lab)
            return lab

        def button(text, cb, h=32):
            b = Button(text=text, size_hint_y=None, height=dp(h), font_size='12sp')
            b.bind(on_press=lambda *_: cb())
            side.add_widget(b)
            return b

        def spinner(values, cb, h=32):
            s = Spinner(text=values[0], values=values, size_hint_y=None,
                        height=dp(h), font_size='12sp')
            s.bind(text=lambda w, t: cb())
            side.add_widget(s)
            return s

        self.source = label('No image yet', 40)
        row = BoxLayout(size_hint_y=None, height=dp(32), spacing=dp(4))
        for text, cb in (('Live frame', self.grab_live), ('Open image...', self.open_file)):
            b = Button(text=text, font_size='12sp')
            b.bind(on_press=lambda *_, cb=cb: cb())
            row.add_widget(b)
        side.add_widget(row)
        label('Model')
        self.kind = spinner([sm.LABELS[k] for k in sm.MODELS], self.refit)
        self.kind.text = sm.LABELS['linear']
        label('Fitted to')
        self.fit_to = spinner(list(FIT_TO), self._fit_to_changed)
        self.marks_help = label('', 52)
        row = BoxLayout(size_hint_y=None, height=dp(30), spacing=dp(4))
        self.centre_btn = Button(text='Circular: centre = 1st mark: off', font_size='11sp')
        self.centre_btn.bind(on_press=lambda *_: self._toggle_centre())
        clear = Button(text='Clear marks', font_size='11sp', size_hint_x=0.5)
        clear.bind(on_press=lambda *_: self._clear_marks())
        row.add_widget(self.centre_btn)
        row.add_widget(clear)
        side.add_widget(row)
        label('Show')
        self.show = spinner(list(SHOW), self.redisplay)
        label('Use it:', 22)
        self.keep_btn = button('Keep as reference of ' + self._colour(), self.keep)
        label('Correct a folder afterwards (copies; originals kept):', 34)
        self.folder_way = spinner(list(FOLDER_WAYS), lambda: None)
        button('Correct a folder...', self.correct_folder)
        side.add_widget(BoxLayout())
        button('Close', lambda: self.popup.dismiss())
        root.add_widget(side)
        self.popup = Popup(title='Shading corrector', content=root,
                           size_hint=(0.92, 0.92))
        self._fit_to_changed()

    def _colour(self) -> str:
        return self.app.selected_channel

    def open(self):
        self.popup.open()
        if self.image is None and getattr(self.app, 'latest_frame', None) is not None:
            self.grab_live()

    # ------------------------------------------------------------ inputs

    def grab_live(self):
        # The frame as the camera gave it, before any live correction.
        f = getattr(self.app, 'latest_raw', None)
        if f is None:
            f = getattr(self.app, 'latest_frame', None)
        if f is None:
            self.source.text = 'No live frame: switch a colour on first'
            return
        img = np.array(f, copy=True)
        if img.ndim == 3:
            img = img.mean(axis=2).astype(f.dtype)
        self._set_image(img, f'Live frame of {self.app.live_channel} '
                             f'(x {self.app.stage_x_um / 1000:.2f}, '
                             f'y {self.app.stage_y_um / 1000:.2f} mm)')

    def open_file(self):
        try:
            import tkinter
            from tkinter import filedialog
            tk = tkinter.Tk()
            tk.withdraw()
            tk.attributes('-topmost', True)
            path = filedialog.askopenfilename(
                parent=tk, title='Image to fit the shading to',
                filetypes=[('TIFF', '*.tif *.tiff'), ('All files', '*.*')])
            tk.destroy()
        except Exception as e:
            self.source.text = f'File window not available: {e}'
            return
        if not path:
            return
        try:
            import tifffile
            data = tifffile.imread(path)
        except Exception as e:
            self.source.text = f'Could not read {os.path.basename(path)}: {e}'
            return
        if data.ndim > 2:
            if data.shape[-1] in (3, 4) and data.ndim == 3:
                data = data[..., :3].mean(axis=2)
            else:
                data = data.reshape(-1, data.shape[-2], data.shape[-1])[0]
                path += ' (first plane)'
        self._set_image(np.asarray(data), os.path.basename(path))

    def _set_image(self, img, what):
        self.image = img
        self.what = what
        self.source.text = what
        self.refit()

    # ----------------------------------------------------------- options

    def _kind(self) -> str:
        return {v: k for k, v in sm.LABELS.items()}.get(self.kind.text, 'linear')

    def _marking(self) -> bool:
        return self.fit_to.text == FIT_TO[1]

    def _fit_to_changed(self):
        self.view.marking = self._marking()
        self.marks_help.text = (
            'Click on EMPTY background, spread over the field (left: add, '
            'right: remove). Linear 3+, curved 6+, circular 4+, smooth 3+.'
            if self._marking() else
            'The background is found in the image itself: block medians, '
            'with cells and debris left out of the fit.')
        self.refit()

    def _toggle_centre(self):
        self.view.centre_first = not self.view.centre_first
        self.centre_btn.text = ('Circular: centre = 1st mark: '
                                + ('ON' if self.view.centre_first else 'off'))
        self.view.redraw()
        self.refit()

    def _clear_marks(self):
        self.view.marks = []
        self.view.redraw()
        self.refit()

    # --------------------------------------------------------------- fit

    def refit(self):
        """Fit the model again (on a thread: Quark takes a moment)."""
        if self.image is None:
            return
        if self._busy:
            self._again = True
            return
        self._busy = True
        self.keep_btn.text = 'Keep as reference of ' + self._colour()
        img = self.image
        kind = self._kind()
        marks = list(self.view.marks) if self._marking() else None
        centre = self.view.centre_first

        def work():
            try:
                if marks is not None and len(marks) < sm.MIN_MARKS.get(kind, 0):
                    raise sm.FitError(
                        f'{sm.LABELS[kind]}: put at least {sm.MIN_MARKS[kind]} '
                        f'marks on the background ({len(marks)} so far)')
                small = sm.reduce(img)
                model = sm.model_for(img, kind, marks,
                                     centre_from_first_mark=centre)
                g = sm.gain(model, small.shape)
                fixed = small / g
                result = (model, g, sm.unevenness(small), sm.unevenness(fixed),
                          '')
            except Exception as e:
                result = (None, None, None, None, f'{e}')
            Clock.schedule_once(lambda dt: self._fitted(*result), 0)
        threading.Thread(target=work, daemon=True, name='shading-fit').start()

    def _fitted(self, model, g, before, after, error):
        self._busy = False
        self.model, self.gain_small = model, g
        if error:
            self.stats.text = error
        else:
            gmin, gmax = float(g.min()), float(g.max())
            self.stats.text = (
                f'{sm.describe(model)}.\nBackground unevenness '
                f'{before * 100:.1f} % -> {after * 100:.1f} %; the light '
                f'varies {gmin:.2f} to {gmax:.2f} x the mean over the field.')
        self.redisplay()
        if self._again:
            self._again = False
            self.refit()

    def redisplay(self):
        if self.image is None:
            return
        small = sm.reduce(self.image)
        show = self.show.text
        if show == 'Corrected' and self.gain_small is not None:
            pic = small / self.gain_small
        elif show == 'Shading map' and self.gain_small is not None:
            pic = self.gain_small
        else:
            pic = small
        rgb = to_display(pic)
        h, w = rgb.shape[:2]
        tex = Texture.create(size=(w, h), colorfmt='rgb')
        tex.blit_buffer(np.ascontiguousarray(rgb[::-1]).tobytes(),
                        colorfmt='rgb', bufferfmt='ubyte')
        self.view.texture = tex
        Clock.schedule_once(lambda dt: self.view.redraw(), 0)

    # ------------------------------------------------------------ use it

    def keep(self):
        """The model as the selected colour's shading reference: the live
        view (Reference image), snapshots, scans and protocol runs with
        'Reference image' divide it out from now on."""
        app = self.app
        ch = self._colour()
        if self.model is None or self.image is None:
            self.stats.text = 'Nothing fitted yet'
            return
        if ch not in getattr(app, 'shading_reference_colours', lambda: [])():
            self.stats.text = (f'{ch} is not an imaged colour: choose one in '
                               f'Channel settings')
            return
        try:
            g = sm.gain(self.model, sm.reduce(self.image).shape)
        except Exception as e:
            self.stats.text = f'Not kept: {e}'
            return
        app.keep_shading_reference(ch, g, sm.describe(self.model)
                                   + f' (shading corrector, {self.what})')
        self.stats.text = (f'Kept as the shading reference of {ch}: divided '
                           f'out of the live image (Reference image) and of '
                           f'protocol runs with "Reference image".')

    def correct_folder(self):
        try:
            import tkinter
            from tkinter import filedialog
            tk = tkinter.Tk()
            tk.withdraw()
            tk.attributes('-topmost', True)
            folder = filedialog.askdirectory(parent=tk, mustexist=True,
                                             title='Folder of images to correct')
            tk.destroy()
        except Exception as e:
            self.stats.text = f'Folder window not available: {e}'
            return
        if not folder:
            return
        kind = self._kind()
        marks = list(self.view.marks) if self._marking() else None
        fixed = None
        if self.folder_way.text == FOLDER_WAYS[1]:
            if self.model is None or self.image is None:
                self.stats.text = 'Fit a model to an image first'
                return
            fixed = sm.gain(self.model, sm.reduce(self.image).shape)
        self.app.correct_folder_with_model(
            os.path.normpath(folder), kind, marks, fixed,
            self.view.centre_first)
        self.stats.text = (f'Correcting {folder} in the background; the status '
                           f'line follows it.')


def open_shading_tool(app):
    tool = getattr(app, '_shading_tool', None)
    if tool is None:
        tool = ShadingTool(app)
        app._shading_tool = tool
    tool.open()
    return tool
