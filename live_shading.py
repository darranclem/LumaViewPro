"""Automatic shading correction of the live image (optional; off unless it
is chosen).

Quark measures the illumination of a transmitted-light field from the field
itself (``quark_stitch.flatten_field``: the meniscus bright spot and rings,
a lamp's hot spot, the well wall's shadow). That takes about half a second
on a camera frame, too long for every frame, so it is measured on a reduced
copy of one frame on a thread of its own and the gain map it gives is
divided out of every live frame (tens of milliseconds) until it is
measured again: when the stage has moved by a part of the field, the focus
has changed, the colour has changed, or after ``REFRESH_S``.

For transmitted light only (it divides the field by its own smooth
brightness); fluorescence colours are corrected with a stored reference
(``acquisition.ShadingCorrector``) or not at all.

No hardware and no UI in here.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np

try:
    import cv2
except Exception:           # the gain is then applied without resizing
    cv2 = None

REFRESH_S = 5.0             # measured again at least this often
MOVE_FRACTION = 0.2         # ... or when the stage moved this part of a field
Z_CHANGE_UM = 5.0           # ... or the focus changed this much
WORK_SIDE = 960             # the frame is reduced to about this size to measure


def reduce(frame: np.ndarray, side: int = WORK_SIDE) -> np.ndarray:
    """A 2-D uint16 copy of ``frame`` reduced by whole factors (block
    means) to at most about ``side`` pixels a side."""
    f = frame if frame.ndim == 2 else frame.mean(axis=2)
    k = max(int(math.ceil(max(f.shape) / float(side))), 1)
    if k > 1:
        h, w = (f.shape[0] // k) * k, (f.shape[1] // k) * k
        f = f[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))
    return np.clip(f, 0, 65535).astype(np.uint16)


def gain_from(frame: np.ndarray, flatten) -> tuple[np.ndarray, dict]:
    """The gain map (mean 1, at the reduced size) that ``flatten`` (Quark's
    ``flatten_field``: image -> (corrected, info)) divides out of a reduced
    copy of ``frame``."""
    small = reduce(frame)
    fixed, info = flatten(small)
    before = small.astype(np.float32)
    after = np.maximum(fixed.astype(np.float32), 1.0)
    gain = np.where(before > 0, before / after, np.nan)
    good = np.isfinite(gain) & (gain > 0)
    fill = float(np.median(gain[good])) if good.any() else 1.0
    gain = np.where(good, gain, fill).astype(np.float32)
    if cv2 is not None:                 # rounding of dim pixels: smoothed away
        gain = cv2.GaussianBlur(gain, (0, 0), 2.0)
    return (gain / float(gain.mean())).astype(np.float32), dict(info or {})


def divide(frame: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """``frame`` with ``gain`` (any size, resized to it) divided out, in the
    frame's own type."""
    g = gain
    if g.shape != frame.shape[:2]:
        if cv2 is None:
            return frame
        g = cv2.resize(g, (frame.shape[1], frame.shape[0]),
                       interpolation=cv2.INTER_LINEAR)
    if frame.ndim == 3:
        g = g[:, :, None]
    out = frame.astype(np.float32) / g
    top = 255 if frame.dtype == np.uint8 else 65535
    return np.clip(out, 0, top).astype(frame.dtype)


class LiveFlatField:
    """Per-colour gain maps of the live image, measured from the live image
    by Quark in the background. ``offer`` hands it a raw frame (it measures
    when one is due and none is being measured), ``apply`` divides the
    latest map out of a frame."""

    def __init__(self, flatten=None, clock=time.monotonic,
                 background: bool = True):
        if flatten is None:
            import quark_stitch
            flatten = quark_stitch.flatten_field
        self.flatten = flatten
        self.clock = clock
        self.background = background
        self.gains: dict[str, np.ndarray] = {}
        self.info: dict[str, dict] = {}
        self.error = ''
        self._at: dict[str, tuple] = {}     # where and when each was measured
        self._busy = False
        self._lock = threading.Lock()
        self._resized: dict[str, tuple] = {}

    def due(self, channel: str, where) -> bool:
        """Whether ``channel``'s map is to be measured again with the stage
        at ``where`` = (x_um, y_um, z_um, field_um)."""
        last = self._at.get(channel)
        if last is None:
            return True
        t, (x, y, z, fov) = last
        nx, ny, nz, _ = where
        if self.clock() - t >= REFRESH_S:
            return True
        if math.hypot(nx - x, ny - y) > MOVE_FRACTION * max(fov, 1e-6):
            return True
        return abs(nz - z) > Z_CHANGE_UM

    def offer(self, frame: np.ndarray, channel: str, where) -> bool:
        """Measure ``channel``'s map from ``frame`` if one is due and none
        is being measured. True when a measurement was started."""
        if frame is None or frame.size == 0 or not self.due(channel, where):
            return False
        with self._lock:
            if self._busy:
                return False
            self._busy = True
        self._at[channel] = (self.clock(), tuple(float(v) for v in where))
        work = np.array(frame, copy=True)

        def _measure():
            try:
                gain, info = gain_from(work, self.flatten)
                self.gains[channel] = gain
                self.info[channel] = info
                self._resized.pop(channel, None)
                self.error = ''
            except Exception as e:
                self.error = f'{type(e).__name__}: {e}'
            finally:
                with self._lock:
                    self._busy = False
        if self.background:
            threading.Thread(target=_measure, daemon=True,
                             name='live-shading').start()
        else:
            _measure()
        return True

    def has(self, channel: str) -> bool:
        return channel in self.gains

    def apply(self, frame: np.ndarray, channel: str) -> np.ndarray:
        gain = self.gains.get(channel)
        if gain is None or frame is None:
            return frame
        # The map at the frame's size, kept for the frames after it.
        hit = self._resized.get(channel)
        if hit is not None and hit[0] is gain and hit[1].shape == frame.shape[:2]:
            full = hit[1]
        else:
            full = gain
            if gain.shape != frame.shape[:2] and cv2 is not None:
                full = cv2.resize(gain, (frame.shape[1], frame.shape[0]),
                                  interpolation=cv2.INTER_LINEAR)
            self._resized[channel] = (gain, full)
        return divide(frame, full)

    def forget(self, channel: str | None = None) -> None:
        if channel is None:
            self.gains.clear()
            self._at.clear()
            self._resized.clear()
        else:
            self.gains.pop(channel, None)
            self._at.pop(channel, None)
            self._resized.pop(channel, None)
