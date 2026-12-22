"""run_review_ui.py - the review before a run in the window, and the lock
on the camera's automatic gain / exposure (owner's wish, 2026-12-14).

Mixed into the application class (like ``WizardLayoutMixin``); the logic
without Kivy is in ``run_review.py``.

- ``_lock_exposure_for_run``: called at the start of EVERY acquisition.
  The camera's own automatic gain / exposure is forced off and read back
  (``ScopeHW.ensure_manual_exposure``); if it will not go off the
  acquisition is refused. The display autoscale is switched off as well,
  so that the picture shows the real signal.
- ``settings_locked``: while a job runs, exposure, gain and LED current
  are not changed from the Channel settings panel.
- ``run_review_begin`` ... : before a protocol run or a Start, every
  colour it takes is shown live with the settings the run will use, one
  at a time, in a strip above the status line (the image stays in view,
  the Channel settings panel stays usable); the run starts only when
  each was confirmed. The review is NOT a job (``worker_busy`` stays
  off): the live view runs as usual.
"""

from __future__ import annotations

import time

from kivy.clock import Clock
from kivy.properties import BooleanProperty, StringProperty

import acquisition as acq
import run_review


class RunReviewMixin:
    run_review_on = BooleanProperty(False)
    run_review_ready = BooleanProperty(False)   # a colour is shown
    run_review_can_back = BooleanProperty(False)
    run_review_title = StringProperty('')
    run_review_settings = StringProperty('')
    run_review_measured = StringProperty('')
    run_review_warning = StringProperty('')
    # Warnings about the run as a whole, shown for the whole review (the
    # destination cannot hold the run, PPMS Tracker is running, ...):
    # ``notes`` of run_review_begin.
    run_review_notes = StringProperty('')
    run_review_ok_text = StringProperty('OK, next colour')

    # The camera's automatic gain / exposure as found at the last start
    # of an acquisition, in words (for run.log).
    exposure_lock_text = ''
    # The live channel before the review (a Start puts it back).
    review_live_before = 'OFF'

    _rr = None              # run_review.Review while one is open
    _rr_start = None        # called with the record once all is confirmed
    _rr_before = None       # how things were, for Cancel
    _rr_event = None
    _rr_since = 0.0         # when the colour shown was lit / last changed
    _rr_seen = None         # its settings at the last look
    _rr_measured = None     # the last measurement of the colour shown
    _rr_moving = False      # the stage is on its way to the first position

    # ------------------------------------------------------------ the lock

    def _lock_exposure_for_run(self, what: str) -> bool:
        """The start of every acquisition: the camera's own automatic
        gain / exposure forced OFF and read back, the display autoscale
        off. False (and the status line says why) when the camera will
        not let go: the acquisition must not start then."""
        if self.worker_busy:
            # A job has the camera (only its thread talks to it); the
            # caller is told "busy" by the worker.
            return True
        try:
            ok = bool(self.hw.ensure_manual_exposure())
            state = self.hw.camera_auto_state()
        except Exception as e:
            ok, state = False, {'error': f'{type(e).__name__}: {e}'}
        self.exposure_lock_text = run_review.auto_state_text(state, ok)
        print(f'[CAM] {what}: {self.exposure_lock_text}', flush=True)
        if not ok:
            self.camera_auto_warning = \
                '   !! CAMERA AUTO EXPOSURE/GAIN STILL ON'
            self._set_status(
                f'{what} NOT STARTED: the camera\'s automatic gain / '
                f'exposure could not be switched off ('
                + (', '.join(f'{k} {v}' for k, v in sorted(state.items()))
                   or 'state unknown')
                + '). The brightness would change during the experiment. '
                  'Reconnect the camera (restart LumaViewPro) and try again.')
            return False
        self.camera_auto_warning = ''
        if self.autoscale_on:
            self.autoscale_on = False
            try:
                self._persist()
            except Exception:
                pass
            self._set_status(
                f'{what}: display autoscale switched OFF (the picture now '
                f'shows the real signal); {self.exposure_lock_text}')
        return True

    def settings_locked(self, what: str = 'Exposure, gain and LED current'
                        ) -> bool:
        """True while a job runs: the colours' exposure, gain and LED
        current stay as they were when it started (the status line says
        so). Between jobs, and during the review before a run, they can
        be changed."""
        if not self.worker_busy:
            return False
        self._set_status(f'{what} cannot be changed while an acquisition '
                         f'runs: they stay as they were at its start')
        return True

    # ---------------------------------------------------------- the review

    def _rr_later(self, fn, delay: float = 0.0):
        Clock.schedule_once(lambda dt: fn(), delay)

    def _rr_settings(self, ch: str) -> dict:
        cs = self.channel_settings[ch]
        if ch == acq.AF_CHANNEL:
            return run_review.settings_of(
                ch, cs, light=acq.led_channel(ch, cs),
                binning=max(int(cs.binning), 1))
        return run_review.settings_of(
            ch, cs, binning=acq.imaging_binning(self.channel_settings))

    def run_review_begin(self, kind: str, colours, start, goto=None,
                         notes=()) -> bool:
        """Open the review of ``colours`` ('protocol' or 'start').
        ``start(record)`` is called on the main thread once every colour
        was confirmed, with the light off; ``goto``: (x, y, z) in um the
        stage goes to first (a protocol's first position at its focus
        height). ``notes``: warnings about the run as a whole, shown on a
        line of their own while the review is open (they do not block the
        start). False when it could not be opened."""
        what = run_review.KIND_WORDS.get(kind, kind)
        if self.run_review_on:
            self._set_status('The settings of the run are being checked: '
                             'use the buttons of the strip above this line '
                             '(OK / Back / Cancel)')
            return False
        if self.worker_busy:
            self._set_status('Another job is running')
            return False
        if not self._lock_exposure_for_run(what):
            return False
        rv = run_review.Review(kind, colours)
        self._rr = rv
        self._rr_start = start
        self.review_live_before = self.live_channel
        self._rr_before = {'selected': self.selected_channel, 'stage': None}
        self._rr_measured = None
        self.run_review_ready = False
        self.run_review_can_back = False
        self.run_review_ok_text = rv.ok_label
        self.run_review_settings = ''
        self.run_review_warning = ''
        self.run_review_notes = '   '.join(n for n in (notes or ()) if n)
        self.run_review_on = True
        if self._rr_event is None:
            self._rr_event = Clock.schedule_interval(
                self._rr_tick, run_review.MEASURE_EVERY_S)
        if goto is None:
            self._rr_show()
            return True
        self.run_review_title = (f'{what}: going to the first position of '
                                 f'the run...')
        self.run_review_measured = ''
        self._rr_before['stage'] = self._stage_here()
        self._rr_moving = True

        def _move():
            failed = ''
            try:
                self._safe_goto(*goto)
            except Exception as e:
                failed = f'{type(e).__name__}: {e}'
            if self._rr is not rv or rv.state == 'cancelled':
                # Cancelled on the way: back to where the stage was.
                self._rr_return_stage(rv_before)
                self._rr_moving = False
                return
            self._rr_moving = False
            if failed:
                self._rr_later(lambda: self.run_review_cancel(
                    f'the stage could not go to the first position '
                    f'({failed})'))
            else:
                self._rr_later(lambda: self._rr_show() if self._rr is rv
                               else None)
        rv_before = self._rr_before
        self._bg(_move)
        return True

    def _rr_return_stage(self, before):
        back = (before or {}).get('stage')
        if back is None:
            return
        try:
            self._safe_goto(*back)
        except Exception as e:
            self._set_status(f'The stage could not go back: {e}')

    def _rr_show(self):
        """Show the colour under review live, with its settings in the
        Channel settings panel."""
        rv = self._rr
        if rv is None or rv.state != 'reviewing':
            return
        ch = rv.current
        self.set_live(ch)
        self._rr_since = time.time()
        self._rr_seen = self._rr_settings(ch)
        self._rr_measured = None
        self.run_review_ready = True
        self.run_review_can_back = rv.can_back
        self.run_review_ok_text = rv.ok_label
        self.run_review_title = rv.title + (
            '  (the Autofocus channel)' if ch == acq.AF_CHANNEL else '')
        self.run_review_settings = run_review.settings_line(ch, self._rr_seen)
        self.run_review_measured = 'Measuring the live image...'
        self.run_review_warning = ''
        self._set_status(
            f'Check {ch} ({rv.index + 1} of {len(rv.colours)}): this is the '
            f'image the run will take. Change exposure, gain or LED in '
            f'Channel settings if needed, then press "{rv.ok_label}"')

    def _rr_tick(self, dt=0.0):
        """Twice a second: the settings as they are, and what the live
        frame says about them."""
        rv = self._rr
        if rv is None or not self.run_review_on:
            return
        if self.worker_busy:
            # Something else was started meanwhile: its thread has the
            # hardware now.
            self.run_review_cancel('another job was started',
                                   hardware=False)
            return
        if not self.run_review_ready:
            return
        ch = rv.current
        now_s = self._rr_settings(ch)
        self.run_review_settings = run_review.settings_line(ch, now_s)
        if self.live_channel != ch:
            self._rr_measured = None
            self.run_review_ok_text = f'Show {ch} again'
            self.run_review_measured = (
                f'{ch} is not the live image now ('
                + ('the light is off' if self.live_channel == 'OFF'
                   else f'{self.live_channel} is') + f'): press "Show {ch} '
                f'again"')
            self.run_review_warning = ''
            return
        self.run_review_ok_text = rv.ok_label
        if self._rr_seen is None or not run_review._same(now_s, self._rr_seen):
            self._rr_seen = now_s
            self._rr_since = time.time()
            self._rr_measured = None
        # Frames from before the light and the exposure were as they are
        # now say nothing: two exposures and a little longer.
        if time.time() - self._rr_since < 0.4 + 2e-3 * now_s['exposure_ms']:
            self.run_review_measured = 'Measuring the live image...'
            return
        m = run_review.measure(
            self.latest_raw, acq.saturation_level(self.significant_bits))
        self._rr_measured = m
        self.run_review_measured = run_review.measure_line(m)
        cs = self.channel_settings.get(ch)
        extend = 1.0
        if cs is not None and getattr(cs, 'hdr_n', 1) > 1:
            import hdr
            exps = hdr.exposures(cs.exposure_ms, cs.hdr_n, cs.hdr_step)
            extend = max(exps) / min(exps)
        self.run_review_warning = '   '.join(run_review.warnings(m, extend))

    def run_review_ok(self):
        """"OK, next colour" / "OK, start the run"."""
        rv = self._rr
        if rv is None or not self.run_review_ready or self.worker_busy:
            return
        ch = rv.current
        if self.live_channel != ch:
            self._rr_show()
            return
        # Values typed into the panel and not yet applied are part of
        # what is confirmed: they are applied, and looked at first.
        before = self._rr_settings(ch)
        if self.selected_channel == ch:
            self.apply_channel_fields_quiet()
        now_s = self._rr_settings(ch)
        if not run_review._same(before, now_s) or (
                self._rr_seen is not None
                and not run_review._same(now_s, self._rr_seen)):
            self._rr_seen = now_s
            self._rr_since = time.time()
            self._rr_measured = None
            self.run_review_measured = 'Measuring the live image...'
            self._set_status(f'{ch}: the settings were just changed - look '
                             f'at the image with them, then press OK again')
            return
        if self._rr_measured is None:
            self._set_status(f'{ch}: wait for the live image to be measured '
                             f'(no image from the camera yet), then press '
                             f'OK again')
            return
        if rv.confirm(now_s, self._rr_measured) != 'done':
            self._rr_show()
            return
        # A colour changed after it was confirmed is looked at again.
        changed = rv.changed({c: self._rr_settings(c) for c in rv.colours})
        if changed:
            rv.revisit(changed[0])
            self._rr_show()
            self._set_status(f'{changed[0]} was changed after it was '
                             f'confirmed: check it again')
            return
        record, start = rv.record(), self._rr_start
        self._rr_close()
        self.live_channel = 'OFF'
        self._set_status('Settings confirmed: light off, the run starts')

        def _off():
            try:
                self.hw.set_channel(None)
            except Exception:
                pass
            self._rr_later(lambda: start(record))
        self._bg(_off)

    def run_review_back(self):
        rv = self._rr
        if rv is None or not self.run_review_ready or self.worker_busy:
            return
        if rv.back():
            self._rr_show()

    def run_review_cancel(self, why: str = '', hardware: bool = True):
        """Nothing is started: the light off, the stage back where it
        was, the Channel settings panel on the colour it showed.
        (Settings changed during the review stay changed.)"""
        rv, before = self._rr, self._rr_before
        if rv is None:
            return
        rv.cancel()
        self._rr_close()
        if hardware and not self.worker_busy:
            self.live_channel = 'OFF'
            moving = self._rr_moving

            def _off():
                try:
                    self.hw.set_channel(None)
                except Exception:
                    pass
                if not moving:      # (else the move itself goes back)
                    self._rr_return_stage(before)
            self._bg(_off)
            sel = (before or {}).get('selected')
            if sel and sel != self.selected_channel:
                self.select_channel(sel)
        self._set_status(
            'RUN NOT STARTED: the check of the settings was cancelled'
            + (f' ({why})' if why else '') + '. Nothing was recorded'
            + ('; the light is off' if hardware else ''))

    def _rr_close(self):
        self.run_review_on = False
        self.run_review_ready = False
        self._rr = None
        self._rr_start = None
        self._rr_before = None
        self._rr_measured = None
        if self._rr_event is not None:
            self._rr_event.cancel()
            self._rr_event = None
