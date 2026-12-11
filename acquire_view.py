"""A window to look through the images of the last acquisition held in
memory (multi_acquire.ImageSet): colour, z plane, tile and timepoint, and
"Save as...". Opened with ``open_viewer(app)``."""

from __future__ import annotations

import numpy as np
from kivy.graphics.texture import Texture
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.slider import Slider
from kivy.uix.spinner import Spinner

TINTS = {'BLUE': (0.3, 0.95, 1.0), 'GREEN': (0.35, 1.0, 0.35),
         'RED': (1.0, 0.35, 0.3)}


def to_rgb(img: np.ndarray, tint=(1.0, 1.0, 1.0)) -> np.ndarray:
    f = np.asarray(img, dtype=np.float32)
    lo, hi = np.percentile(f, (0.5, 99.8))
    if hi <= lo:
        hi = lo + 1.0
    g = np.clip((f - lo) / (hi - lo), 0, 1)
    return (np.stack([g * c for c in tint], axis=-1) * 255).astype(np.uint8)


class Viewer:
    def __init__(self, app, images):
        self.app = app
        self.images = images
        root = BoxLayout(orientation='vertical', spacing=dp(4), padding=dp(6))
        self.view = Image(fit_mode='contain')
        root.add_widget(self.view)
        self.where = Label(size_hint_y=None, height=dp(22), font_size='12sp')
        root.add_widget(self.where)
        self.sliders = {}
        for name, values in (('Z plane', None), ('Tile', images.tiles),
                             ('Timepoint', images.timepoints)):
            row = BoxLayout(size_hint_y=None, height=dp(30), spacing=dp(6))
            row.add_widget(Label(text=name, size_hint_x=None, width=dp(80),
                                 font_size='12sp'))
            s = Slider(min=0, max=1, step=1, value=0)
            s.bind(value=lambda *_: self.show())
            row.add_widget(s)
            self.sliders[name] = (s, row)
            root.add_widget(row)
        bottom = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(6))
        self.colour = Spinner(text=images.channels[0], values=images.channels,
                              size_hint_x=None, width=dp(120))
        self.colour.bind(text=lambda *_: self.show())
        bottom.add_widget(self.colour)
        save = Button(text='Save as...')
        save.bind(on_press=lambda *_: app.acq_save_as())
        bottom.add_widget(save)
        close = Button(text='Close', size_hint_x=0.5)
        bottom.add_widget(close)
        root.add_widget(bottom)
        self.popup = Popup(title='Acquisition: ' + images.info.get('said', ''),
                           content=root, size_hint=(0.9, 0.92))
        close.bind(on_press=lambda *_: self.popup.dismiss())
        self._ranges()
        self.show()

    def _ranges(self):
        im = self.images
        for name, n in (('Tile', len(im.tiles)), ('Timepoint', len(im.timepoints))):
            s, row = self.sliders[name]
            s.max = max(n - 1, 1)
            row.opacity = 1 if n > 1 else 0
            row.disabled = n <= 1

    def _index(self, name):
        return int(round(self.sliders[name][0].value))

    def show(self):
        im = self.images
        tile = im.tiles[min(self._index('Tile'), len(im.tiles) - 1)]
        t = im.timepoints[min(self._index('Timepoint'), len(im.timepoints) - 1)]
        ch = self.colour.text
        planes = im.planes(tile, t, ch)
        s, row = self.sliders['Z plane']
        s.max = max(len(planes) - 1, 1)
        row.opacity = 1 if len(planes) > 1 else 0
        row.disabled = len(planes) <= 1
        if not planes:
            self.where.text = f'{ch}: nothing at this tile and timepoint'
            return
        zi = planes[min(self._index('Z plane'), len(planes) - 1)]
        frame = im.get(tile, t, ch, zi)
        meta = im.meta.get((tile, t, ch, zi), {})
        rgb = to_rgb(frame, TINTS.get(ch, (1.0, 1.0, 1.0)))
        h, w = rgb.shape[:2]
        tex = Texture.create(size=(w, h), colorfmt='rgb')
        tex.blit_buffer(np.ascontiguousarray(rgb[::-1]).tobytes(),
                        colorfmt='rgb', bufferfmt='ubyte')
        self.view.texture = tex
        z = meta.get('z_um')
        self.where.text = (f'{ch}   z plane {zi + 1} of {len(planes)}'
                           + (f' ({z:.1f} um)' if z is not None else '')
                           + (f'   tile {tile + 1} of {len(im.tiles)}'
                              if len(im.tiles) > 1 else '')
                           + (f'   timepoint {t + 1} of {len(im.timepoints)}'
                              if len(im.timepoints) > 1 else '')
                           + f'   {w} x {h}')


def open_viewer(app):
    images = getattr(app, 'acq_images', None)
    if images is None or not len(images):
        app._set_status('No acquisition in memory: press Start first')
        return None
    v = Viewer(app, images)
    v.popup.open()
    return v
