"""Transmitted light in a fluorescence image, taken out against the
brightfield image of the same place and time (owner, 2026-12-23: "due to
the optical design of the microscope, in low light conditions, there is
some signal equivalent to transmitted light, i want to remove that too, by
processing against the brightfield image at any timepoint"). Pure NumPy /
OpenCV.

On the 18 Dec 2026 run (96-well plate, 4x) the GREEN tiles' background was
the brightfield tile scaled by 0.045 - 0.08 plus a constant: brightfield
explained 85 - 90 % of the variation of the background in three tiles of
four (the meniscus' bright core and bowl, seen dimly), phase contrast and
darkfield far less. So:

    fluorescence = a x brightfield + b + what fluoresces

``measure`` fits ``a`` and ``b`` robustly on smoothed, reduced copies:
what fluoresces lies ABOVE the line and is given no weight, saturated
brightfield is left out. ``a x (brightfield - its median)`` is subtracted:
the pattern goes, the image keeps its level. Declined, the image left as
it is, when brightfield explains too little of the background, or the
factor is not a small positive one.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SMOOTH = 6.0            # px (of a 950 px field): both images are compared smoothed by this
STEP = 8                # ... and at every 8th pixel
SATURATED = 0.97        # of the brightfield's range: brighter is left out
ABOVE = 3.0             # robust widths above the line: fluorescence, no weight
BELOW = 6.0             # ... and below it
MIN_EXPLAINED = 0.2     # brightfield must explain this share of the background's variance
FACTOR = (0.002, 0.5)   # the factor must lie between these
MIN_PIXELS = 400


@dataclass
class Bleed:
    """``a`` and ``b`` of the line, the share of the background's variance
    brightfield explains, and in words. ``a`` None: declined."""
    a: float | None
    b: float = 0.0
    explained: float = 0.0
    words: str = ''


def measure(fl: np.ndarray, bf: np.ndarray, top: float | None = None) -> Bleed:
    """How much of ``bf`` is in ``fl`` (two planes of one size). ``top``:
    the brightfield's saturation (None: its type's maximum)."""
    f, b = np.asarray(fl), np.asarray(bf)
    if f.ndim != 2 or f.shape != b.shape:
        return Bleed(None, words='transmitted light not taken out: the brightfield image '
                                 'is not of this size')
    if top is None:
        top = float(np.iinfo(b.dtype).max) if np.issubdtype(b.dtype, np.integer) else float(b.max())
    k = max(f.shape) / 950.0
    s = max(SMOOTH * k, 1.0)
    step = max(int(round(STEP * k)), 1)
    fs = cv2.GaussianBlur(f.astype(np.float32), (0, 0), s)[::step, ::step].ravel()
    bs = cv2.GaussianBlur(b.astype(np.float32), (0, 0), s)[::step, ::step].ravel()
    lit = (cv2.dilate((b >= SATURATED * top).astype(np.uint8), np.ones((3, 3), np.uint8))
           [::step, ::step].ravel() == 0)
    ok = lit & (f[::step, ::step].ravel() > 0) & (b[::step, ::step].ravel() > 0)
    if int(ok.sum()) < MIN_PIXELS:
        return Bleed(None, words='transmitted light not taken out: too little of the image '
                                 'to compare')
    g, x = fs[ok].astype(np.float64), bs[ok].astype(np.float64)
    A = np.stack([x, np.ones_like(x)], 1)
    w = np.ones_like(g)
    coef = np.zeros(2)
    for _ in range(12):
        coef = np.linalg.lstsq(A * w[:, None], g * w, rcond=None)[0]
        r = g - A @ coef
        kept = w > 0.1
        width = 1.4826 * float(np.median(np.abs(r[kept] - np.median(r[kept])))) + 1e-6
        w = np.where(r > 0, np.clip(1 - (r / (ABOVE * width)) ** 2, 0, None) ** 2,
                     np.clip(1 - (r / (BELOW * width)) ** 2, 0, None) ** 2)
        if float(w.sum()) < 50:
            return Bleed(None, words='transmitted light not taken out: no line fits')
    a, c = float(coef[0]), float(coef[1])
    inl = w > 0.3
    var = float(np.var(g[inl]))
    explained = 1.0 - float(np.var((g - A @ coef)[inl])) / var if var > 0 else 0.0
    if not (FACTOR[0] <= a <= FACTOR[1]):
        return Bleed(None, c, explained,
                     f'transmitted light not taken out: the factor against brightfield '
                     f'({a:.4f}) is not a small positive one')
    if explained < MIN_EXPLAINED:
        return Bleed(None, c, explained,
                     f'transmitted light not taken out: brightfield explains only '
                     f'{100 * explained:.0f} % of the background')
    return Bleed(a, c, explained,
                 f'transmitted light taken out against brightfield: {a:.4f} x brightfield, '
                 f'which explains {100 * explained:.0f} % of the background')


def remove(fl: np.ndarray, bf: np.ndarray, top: float | None = None) -> tuple[np.ndarray, Bleed]:
    """``fl`` with the brightfield in it subtracted (its level kept: the
    brightfield's median is not subtracted), in ``fl``'s type; ``fl`` itself
    when declined."""
    m = measure(fl, bf, top)
    if m.a is None:
        return np.asarray(fl), m
    f = np.asarray(fl)
    b = np.asarray(bf).astype(np.float32)
    lit = b[b > 0]
    out = f.astype(np.float32) - m.a * (b - (float(np.median(lit)) if lit.size else 0.0))
    out = np.maximum(out, 0.0)
    out[f == 0] = 0.0                   # (empty canvas stays empty)
    if np.issubdtype(f.dtype, np.integer):
        out = np.clip(np.rint(out), 0, np.iinfo(f.dtype).max)
    return out.astype(f.dtype), m
