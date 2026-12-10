"""SHADING / FIELD FLATTENING (Quark): Quark's flat-field tools for any
image, in the window. Mixed into the application class, like the wizard.

Everything here calls Quark's own code through ``quark_stitch`` (the
compiled ``quark_tiles`` module, PyO3):

- **Field flattening** (``quark_core::field_flatten``): the illumination of
  ONE picture measured from that picture, with its shape chosen from the
  catalogue (``quark_stitch.FLAT_MODELS``: automatic, even tilt, smooth curve
  = lens vignetting, rings about the bright spot = circular lens / meniscus
  shading, free form, any shape) and how much of it is divided out
  (strength 0..2).
  - "Measure from the live image": the correction measured from the frame
    on view is stored as the colour's shading reference
    (``ShadingCorrector.set_measured``), so the Shading switch applies it to
    the live view, snaps, tile scans and protocol runs ("Reference image").
  - "Each live frame flattened from itself": the live view corrected frame
    by frame, the correction re-measured about once a second; Snap saves
    the frame on view flattened from itself.
  - Protocol runs: "Each image flattened (Quark)" in the Shading correction
    pulldown flattens the colours ticked here, as they are taken. What a run
    does is fixed at its start (``flat_snapshot``) and written to its
    records; frames are never rescaled one by one, so they stay comparable.
  - Any TIFF file (one field or a stitched picture, grey, colour, a stack,
    this app's position and well files) or every image of a folder: a
    flattened copy in ``field_flattened``.
- **BaSiC shading** (``quark_core::shading_correction``): the flat field
  many fields share, measured from a folder of images and stored as each
  colour's shading reference. (BaSiC's dark field is not stored: it is
  estimated from the same fields, in their units alone.)
"""

from __future__ import annotations

import math
import os
import threading
import time

import numpy as np
from kivy.clock import Clock
from kivy.properties import (BooleanProperty, ListProperty, NumericProperty,
                             StringProperty)

import quark_stitch
import run_guard
from acquisition import CHANNELS, saturation_level

TRANSMITTED = ('BF', 'PC', 'DF')
# The live view's correction is measured again after this long.
LIVE_REMEASURE_S = 1.0
# How a protocol run flattens, for its records.
RUN_FLATTEN_HOW = (
    "each colour's illumination measured at every position from its first "
    'plane (the top of a z-stack) and divided out of every plane of it; '
    'never rescaled, so frames stay comparable: samples past the top of the '
    'range are clipped there (counted in run.log)')


class ShadingToolsMixin:
    flat_model = StringProperty('auto')
    flat_strength = NumericProperty(1.0)
    flat_colours = ListProperty(list(TRANSMITTED))
    flat_live_on = BooleanProperty(False)
    flat_info = StringProperty('')
    flat_path = StringProperty('')
    flat_busy = BooleanProperty(False)
    flat_labels = ListProperty([label for _, label in quark_stitch.FLAT_MODELS])

    _flat_live = None              # (colour, shape, factor) for the live view
    _flat_live_t = 0.0
    _flat_live_busy = False
    _raw_live_frame = None         # the frame on view before any correction
    _raw_live_channel = None       # ... and the colour it is of

    # --------------------------------------------------------- settings

    def flat_to_settings(self) -> dict:
        return {'model': self.flat_model, 'strength': float(self.flat_strength),
                'colours': list(self.flat_colours), 'path': self.flat_path}

    def flat_from_settings(self, d: dict):
        """The panel's choices from saved settings (or a protocol). Values
        that make no sense (edited by hand, or from another version) are
        left at what they were."""
        f = d.get('field_flatten') if isinstance(d, dict) else None
        if not isinstance(f, dict):
            return
        model = f.get('model')
        if isinstance(model, str) and model in quark_stitch.FLAT_LABELS:
            self.flat_model = model
        try:
            strength = float(f.get('strength', 1.0))
        except (TypeError, ValueError):
            strength = float('nan')
        if math.isfinite(strength):
            self.flat_strength = min(max(strength, 0.0),
                                     quark_stitch.MAX_STRENGTH)
        if isinstance(f.get('colours'), list):
            self.flat_colours = [c for c in CHANNELS if c in f['colours']]
        if isinstance(f.get('path'), str):
            self.flat_path = f['path']

    # ---------------------------------------------------------- choices

    def flat_model_label(self, key: str) -> str:
        return quark_stitch.FLAT_LABELS.get(key, quark_stitch.FLAT_LABELS['auto'])

    def set_flat_model(self, label: str):
        key = next((k for k, v in quark_stitch.FLAT_MODELS if v == label), None)
        if key is None or key == self.flat_model:
            return
        self.flat_model = key
        self._flat_live = None
        self._persist()

    def set_flat_strength(self, value):
        try:
            v = min(max(float(value), 0.0), quark_stitch.MAX_STRENGTH)
        except (TypeError, ValueError):
            return
        if not math.isfinite(v) or abs(v - self.flat_strength) < 1e-6:
            return
        self.flat_strength = round(v, 2)
        self._flat_live = None
        Clock.unschedule(self._flat_persist)
        Clock.schedule_once(self._flat_persist, 1.0)

    def _flat_persist(self, *_):
        self._persist()

    def flat_toggle_colour(self, ch: str):
        cols = list(self.flat_colours)
        if ch in cols:
            cols.remove(ch)
        else:
            cols.append(ch)
        self.flat_colours = [c for c in CHANNELS if c in cols]
        self._persist()

    def _flat_ready(self) -> bool:
        if quark_stitch.available():
            return True
        self._set_status('Field flattening needs the Quark module: '
                         + quark_stitch.why_unavailable())
        return False

    def _flat_words(self, model=None, strength=None) -> str:
        model = self.flat_model if model is None else model
        strength = self.flat_strength if strength is None else strength
        return f'{self.flat_model_label(model)}, {100 * strength:.0f} %'

    def _frame_top(self, frame) -> float | None:
        """The top of the camera's range for a frame: 255 for 8-bit, the
        camera's full scale (4095 at 12 bits) for 16-bit."""
        if frame is None or frame.dtype.kind not in 'ui':
            return None
        if frame.dtype == np.uint8:
            return 255.0
        bits = int(getattr(self, 'significant_bits', 16) or 16)
        if frame.dtype == np.uint16 and bits > 8:
            return float(saturation_level(min(bits, 16)))
        return None

    # ------------------------------------------------- the live picture

    def flat_keep_raw(self, frame, ch=None):
        """From the live view: the frame before any correction, and the
        colour it is of."""
        self._raw_live_frame = frame
        self._raw_live_channel = ch

    def flat_measure_live(self):
        """The correction measured from the live frame on view becomes the
        colour's shading reference, and Shading is switched on."""
        if not self._flat_ready():
            return
        if self.worker_busy:
            # The picture on view is then the job's (another colour, the
            # autofocus binning, a strip of lines), not the live colour's.
            self._set_status('Measure shading from the live image: not while '
                             'an acquisition runs (the image on view is '
                             "the acquisition's)")
            return
        ch = self.live_channel if self.live_channel in CHANNELS else None
        frame = self._raw_live_frame
        if ch is None or frame is None or self._raw_live_channel != ch:
            self._set_status('Field flattening: show a colour live first '
                             '(LIVE CHANNEL)')
            return
        if frame.ndim != 2:
            frame = frame.mean(axis=2).astype(frame.dtype)
        why = quark_stitch.too_dark(frame)
        if why:
            # Measured from noise, the "illumination" would be divided out
            # of everything taken in this colour.
            text = f'{ch}: nothing measured, the live image is {why}.'
            self.flat_info = text
            self._set_status(text)
            return
        frame = np.array(frame, copy=True)
        model, strength = self.flat_model, float(self.flat_strength)
        self.flat_busy = True
        self._set_status(f'Measuring the illumination of {ch} from the live '
                         f'image (Quark: {self._flat_words()})...')

        def _job():
            try:
                factor, info = quark_stitch.field_illumination(
                    frame, model=model, strength=strength)
                words = quark_stitch.describe_flatten(info)
                gain = 1.0 / np.maximum(factor, 1e-6)
                self.shading.set_measured(
                    ch, gain, note=f'flattened from a live image (Quark): '
                                   f'{words}')
                text = (f'{ch}: shading reference measured from the live '
                        f'image. {words}. Shading ON: applied to the live '
                        f'view and everything taken in {ch}.')

                def _done(dt):
                    self.flat_info = text
                    self.toggle_shading(True)
                    self._refresh_shading_info()
                    self._set_status(text)
                Clock.schedule_once(_done, 0)
            except BaseException as e:
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                msg = f'Field flattening of the live image failed: {e}'
                run_guard.log_error(msg)
                self._set_status(msg)
                Clock.schedule_once(lambda dt: setattr(self, 'flat_info', msg), 0)
            finally:
                Clock.schedule_once(lambda dt: setattr(self, 'flat_busy', False), 0)
        threading.Thread(target=_job, daemon=True, name='flatten-live').start()

    def flat_toggle_live(self):
        if not self.flat_live_on and not self._flat_ready():
            return
        self.flat_live_on = not self.flat_live_on
        self._flat_live = None
        self._set_status(
            ('Live view: each frame flattened from itself ('
             + self._flat_words() + ') in ' + (', '.join(self.flat_colours)
                                               or 'no colour: tick some')
             + '. Snap saves the frame on view flattened from itself.')
            if self.flat_live_on else 'Live view: field flattening off')

    def flat_live_applies(self, ch: str) -> bool:
        """Whether the live view of ``ch`` is flattened frame by frame now
        (on, the colour ticked, no shading reference applied already)."""
        return bool(self.flat_live_on and ch in self.flat_colours and not (
            self.shading_on and self.shading.has_reference(ch)))

    def flat_live_frame(self, frame, ch: str):
        """The live frame flattened (when that is on for its colour and no
        shading reference is applied already). The correction is measured
        on a thread of its own about once a second; meanwhile the last one
        is used. Never rescaled; clipped at the camera's full scale."""
        if frame is None or frame.ndim != 2 or not self.flat_live_applies(ch):
            return frame
        now = time.time()
        if not self._flat_live_busy and now - self._flat_live_t >= LIVE_REMEASURE_S:
            self._flat_live_busy = True
            self._flat_live_t = now
            sample = np.array(frame, copy=True)
            model, strength = self.flat_model, float(self.flat_strength)

            def _measure():
                try:
                    factor, info = quark_stitch.field_illumination(
                        sample, model=model, strength=strength)
                    self._flat_live = (ch, sample.shape, factor)
                    words = quark_stitch.describe_flatten(info)
                    Clock.schedule_once(lambda dt: setattr(
                        self, 'flat_info', f'Live {ch}: {words}'), 0)
                except BaseException as e:
                    if isinstance(e, (KeyboardInterrupt, SystemExit)):
                        raise
                    # (too dark, for one: shown as it is)
                    self._flat_live = None
                    msg = f'Live {ch}: not flattened, {e}'
                    Clock.schedule_once(lambda dt: setattr(
                        self, 'flat_info', msg), 0)
                finally:
                    self._flat_live_busy = False
            threading.Thread(target=_measure, daemon=True,
                             name='flatten-live-view').start()
        held = self._flat_live
        if held is None or held[0] != ch or held[1] != frame.shape:
            return frame
        return quark_stitch.apply_factor(frame, held[2], self._frame_top(frame))

    def flat_snap_frame(self, ch: str):
        """For Snap while the live view is flattened frame by frame: the
        frame on view flattened from itself now (the live correction may
        be a second old, measured on the field before a move), or None
        when that does not apply."""
        frame = self._raw_live_frame
        if frame is None or frame.ndim != 2 or self._raw_live_channel != ch \
                or not self.flat_live_applies(ch):
            return None
        return quark_stitch.flatten_field(
            frame, model=self.flat_model, strength=float(self.flat_strength),
            fit_range=False, top=self._frame_top(frame))

    # ------------------------------------------------- protocol frames

    def flat_snapshot(self, channels) -> dict:
        """What a protocol run with shading 'flatten' does, fixed at its
        start (the panel may be changed while it runs): the run's colours
        that are flattened, the shape and the strength."""
        return {'colours': [c for c in channels if c in self.flat_colours],
                'saved_as_taken': [c for c in channels
                                   if c not in self.flat_colours],
                'model': self.flat_model, 'strength': float(self.flat_strength),
                'shape_words': self._flat_words(), 'how': RUN_FLATTEN_HOW}

    def flat_run_measure(self, frame, ch: str, cfg: dict, stats: dict):
        """The correction of a colour at a position, measured from its
        first frame there (``cfg`` from ``flat_snapshot``). None when the
        frame is too dark to measure (an empty well in fluorescence) or
        Quark fails: the colour's planes at that position are then saved as
        taken. Counted in ``stats``; never raises."""
        st = stats.setdefault(ch, {'flattened': 0, 'as_taken': 0,
                                   'clipped_samples': 0, 'shapes': {},
                                   'why_as_taken': ''})
        try:
            if frame is None or frame.ndim != 2:
                raise ValueError('not a grey picture')
            why = quark_stitch.too_dark(frame)
            if why:
                raise ValueError(f'the picture is {why}')
            factor, info = quark_stitch.field_illumination(
                frame, model=cfg['model'], strength=cfg['strength'])
            shape = str(info.get('model', '?'))
            st['shapes'][shape] = st['shapes'].get(shape, 0) + 1
            return factor
        except BaseException as e:
            # (pyo3 turns a Rust panic into a BaseException: a run must not
            # end on it with the light left on)
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            if not st['why_as_taken']:
                st['why_as_taken'] = str(e)
                if not isinstance(e, ValueError):
                    run_guard.log_error(f'field flattening of a run frame '
                                        f'({ch}): {e}')
            return None

    def flat_run_apply(self, frame, ch: str, factor, stats: dict):
        """A run frame with the colour's correction at this position
        applied (never rescaled; clipped at the camera's full scale), or
        the frame as taken when there is none. Counted in ``stats``."""
        st = stats.setdefault(ch, {'flattened': 0, 'as_taken': 0,
                                   'clipped_samples': 0, 'shapes': {},
                                   'why_as_taken': ''})
        if factor is None or frame is None or factor.shape != frame.shape:
            st['as_taken'] += 1
            return frame
        try:
            out, clipped = quark_stitch.apply_correction(
                frame, factor, self._frame_top(frame))
        except Exception as e:
            st['as_taken'] += 1
            st['why_as_taken'] = st['why_as_taken'] or str(e)
            return frame
        st['flattened'] += 1
        st['clipped_samples'] += clipped
        return out

    @staticmethod
    def flat_run_summary(stats: dict) -> str:
        """What a run's flattening did, for run.log."""
        parts = []
        for ch, st in stats.items():
            text = f"{ch}: {st['flattened']} frames flattened"
            if st['shapes']:
                text += ' (' + ', '.join(
                    f'{quark_stitch.FLAT_LABELS.get(k, k)} x{n}'
                    for k, n in sorted(st['shapes'].items())) + ')'
            if st['clipped_samples']:
                text += (f", {st['clipped_samples']} samples clipped at the "
                         f'top of the range')
            if st['as_taken']:
                text += (f", {st['as_taken']} saved as taken "
                         f"({st['why_as_taken'] or 'no correction'})")
            parts.append(text)
        return 'field flattening: ' + ('; '.join(parts) or 'no frame')

    # ------------------------------------------ files and folders (any)

    def flat_browse(self, kind: str):
        """Pick an image file ('file') or a folder ('folder')."""
        try:
            import tkinter
            from tkinter import filedialog
            root = tkinter.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            start = self.flat_path if os.path.isdir(self.flat_path) else \
                os.path.dirname(self.flat_path) or None
            if kind == 'file':
                path = filedialog.askopenfilename(
                    parent=root, title='An image to flatten (one field or '
                                       'stitched)', initialdir=start,
                    filetypes=[('TIFF', '*.tif *.tiff'), ('All files', '*.*')])
            else:
                path = filedialog.askdirectory(
                    parent=root, title='A folder of images', initialdir=start)
            root.destroy()
        except Exception as e:
            self._set_status(f'File window not available ({e}): type the '
                             f'path')
            return
        if path:
            self.flat_path = os.path.normpath(path)
            self._persist()

    def flat_run_path(self, path: str):
        """A flattened copy of an image file or of every image of a folder
        (of the colours ticked), in ``field_flattened`` beside it."""
        path = (path or '').strip().strip('"')
        if not self._flat_ready():
            return
        if not path or not os.path.exists(path):
            self._set_status('Field flattening: choose an image file or a '
                             'folder first')
            return
        self.flat_path = path
        model, strength = self.flat_model, float(self.flat_strength)
        colours = list(self.flat_colours)
        if os.path.isdir(path) and not colours:
            self._set_status('Field flattening of a folder: tick the colours '
                             'to flatten first')
            return
        self.flat_busy = True

        def _job():
            try:
                if os.path.isfile(path):
                    self._set_status(f'Flattening {os.path.basename(path)} '
                                     f'(Quark: {self._flat_words(model, strength)})...')
                    out, info = quark_stitch.flatten_file(
                        path, model=model, strength=strength)
                    text = (f'{quark_stitch.describe_flatten(info)} -> '
                            f'{out}')
                else:
                    record = quark_stitch.flatten_folder(
                        path, status_cb=self._set_status, model=model,
                        strength=strength, colours=colours)
                    text = (f'{len(record["corrected"])} files flattened '
                            f'({self._flat_words(model, strength)}; '
                            f'{", ".join(colours)}; never rescaled), '
                            f'{len(record["skipped"])} skipped -> '
                            f'{record["out_dir"]}')
                self._set_status('Field flattening: ' + text)
                Clock.schedule_once(lambda dt: setattr(self, 'flat_info', text), 0)
            except BaseException as e:
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                msg = f'Field flattening failed: {e}'
                run_guard.log_error(msg)
                self._set_status(msg)
                Clock.schedule_once(lambda dt: setattr(self, 'flat_info', msg), 0)
            finally:
                Clock.schedule_once(lambda dt: setattr(self, 'flat_busy', False), 0)
        threading.Thread(target=_job, daemon=True, name='flatten-files').start()

    def flat_basic_path(self, path: str):
        """BaSiC flat field of every colour of a folder, measured from its
        images, stored as the colours' shading references; Shading
        switched on."""
        path = (path or '').strip().strip('"')
        if not self._flat_ready():
            return
        if self.worker_busy:
            # A run applying the references would change part way.
            self._set_status('BaSiC shading: not while an acquisition runs')
            return
        if not path or not os.path.isdir(path):
            self._set_status('BaSiC shading: choose a folder of images (a '
                             'tile scan or a run) first')
            return
        # Images saved corrected: a tile scan taken with Shading on was
        # divided by the references in use, which can be put back; a run's
        # frames divided or flattened as they were taken cannot be.
        on_top = quark_stitch.shading_was_applied(path)
        how = '' if on_top else quark_stitch.saved_corrected(path)
        if how:
            self._set_status(
                'BaSiC shading: these images were saved '
                + ('flattened one by one' if how == 'flatten' else
                   'divided by the shading references in use then')
                + ': measure from images taken with Shading correction off')
            return
        self.flat_path = path
        self.flat_busy = True

        def _job():
            try:
                import cv2
                found = quark_stitch.basic_folder(
                    path, channels=list(CHANNELS), status_cb=self._set_status,
                    darkfield=False)
                done, failed = [], []
                for ch, (flat, _dark, info) in found.items():
                    if flat is None:
                        failed.append(f'{ch} ({info.get("error")})')
                        continue
                    note = quark_stitch.describe_basic(info)
                    old = self.shading.gain_at(ch) if on_top else None
                    if old is not None:
                        # saved = raw / old: raw = old x flat x true
                        if old.shape != flat.shape:
                            old = cv2.resize(old, (flat.shape[1], flat.shape[0]),
                                             interpolation=cv2.INTER_LINEAR)
                        flat = flat * old
                        note += (', on top of the reference in use when the '
                                 'tiles were taken')
                    self.shading.set_measured(ch, flat, note=note)
                    done.append(ch)
                text = ('BaSiC shading (Quark) measured for '
                        + (', '.join(done) or 'no colour')
                        + (f'; not for {"; ".join(failed)}' if failed else '')
                        + ('. Shading ON: applied to the live view and '
                           'everything taken in those colours.' if done else
                           '. (A folder of tile-scan or protocol images is '
                           'needed.)'))

                def _done(dt):
                    self.flat_info = text
                    if done:
                        self.toggle_shading(True)
                        self._refresh_shading_info()
                    self._set_status(text)
                Clock.schedule_once(_done, 0)
            except BaseException as e:
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                msg = f'BaSiC shading failed: {e}'
                run_guard.log_error(msg)
                self._set_status(msg)
                Clock.schedule_once(lambda dt: setattr(self, 'flat_info', msg), 0)
            finally:
                Clock.schedule_once(lambda dt: setattr(self, 'flat_busy', False), 0)
        threading.Thread(target=_job, daemon=True, name='basic-shading').start()
