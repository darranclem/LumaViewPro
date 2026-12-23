"""Brightness steadied through the timepoints (owner's wish, 2026-12-23:
"normalise the intensity per channel through the timepoints so there is no
flicker"). Pure NumPy.

A well's picture of one channel has a level at every timepoint (the median
of the middle of the picture: its background). Through a time-lapse that
level does two things: it follows what really changes (the culture grows,
the medium is changed, the meniscus sinks), slowly or in a step that stays;
and it jumps from one timepoint to the next (the lamp, the camera, a
correction measured afresh on every picture), which plays as flicker.

``trend``: the level without the jumps: a running median (a jump of a few
timepoints is dropped, a step that stays is kept where it is), then a
little smoothing among timepoints at nearly the same level. ``factors``: what each timepoint is multiplied by to lie
on that trend. A timepoint further from the trend than ``LIMIT`` is not a
flicker: it is brought no further than the limit, and counted.
"""
from __future__ import annotations

import numpy as np

WINDOW = 9          # timepoints of the running median (a jump of up to 4 is dropped)
SMOOTH = 1.0        # Gaussian sigma, in timepoints, of the trend afterwards
STEP = 0.03         # ... among timepoints whose levels differ by less: a step stays sharp
LIMIT = 0.15        # no timepoint is changed by more
MIN_POINTS = 5      # fewer timepoints: nothing is steadied


def _usable(levels) -> np.ndarray:
    a = np.asarray(levels, dtype=np.float64).ravel()
    return np.isfinite(a) & (a > 0)


def _line(v) -> tuple[float, float]:
    """(value at the first point, slope per point) of the line through
    ``v``, robustly (the median of the slopes between all pairs)."""
    v = np.asarray(v, dtype=np.float64)
    n = v.size
    if n < 3:
        return float(np.median(v)), 0.0
    i, j = np.triu_indices(n, 1)
    slope = float(np.median((v[j] - v[i]) / (j - i)))
    return float(np.median(v - slope * np.arange(n))), slope


def trend(levels, window: int = WINDOW, smooth: float = SMOOTH) -> np.ndarray:
    """The level of each timepoint without the jumps between timepoints
    (levels that are not finite or not positive are bridged)."""
    a = np.asarray(levels, dtype=np.float64).ravel()
    ok = _usable(a)
    n = a.size
    if n == 0 or not ok.any():
        return np.ones(n)
    filled = np.interp(np.arange(n), np.where(ok)[0], a[ok])
    half = min(max(int(window) // 2, 0), n - 1)
    # (beyond the ends the series is carried on along the line it runs on
    # there, fitted robustly, so a slope is not flattened at the first and
    # last timepoints and the noise of the end values is not doubled)
    if half:
        lead, tail = _line(filled[:2 * half + 1]), _line(filled[::-1][:2 * half + 1])
        k = np.arange(1, half + 1)
        pad = np.concatenate([(lead[0] - lead[1] * k)[::-1], filled, tail[0] - tail[1] * k])
    else:
        pad = filled
    med = np.array([np.median(pad[i:i + 2 * half + 1]) for i in range(n)])
    if smooth and smooth > 0 and n > 2:
        # Smoothed only among timepoints at nearly the same level: a step
        # that stays is not spread over its neighbours.
        r = int(np.ceil(3 * smooth))
        out = np.empty(n)
        for i in range(n):
            j = np.arange(max(i - r, 0), min(i + r + 1, n))
            w = np.exp(-0.5 * ((j - i) / float(smooth)) ** 2) \
                * (np.abs(med[j] / med[i] - 1.0) < STEP)
            out[i] = float(np.sum(w * med[j]) / np.sum(w))
        med = out
    return med


def factors(levels, window: int = WINDOW, smooth: float = SMOOTH,
            limit: float = LIMIT) -> np.ndarray:
    """What each timepoint is multiplied by to lie on the trend of its
    levels (1 where a level could not be measured, and for fewer than
    ``MIN_POINTS`` timepoints); never further from 1 than ``limit``."""
    a = np.asarray(levels, dtype=np.float64).ravel()
    ok = _usable(a)
    f = np.ones(a.size)
    if int(ok.sum()) < MIN_POINTS:
        return f
    t = trend(a, window, smooth)
    f[ok] = t[ok] / a[ok]
    return np.clip(f, 1.0 - limit, 1.0 + limit)


def steps(levels) -> np.ndarray:
    """The change from each timepoint to the next, as a share of the level."""
    a = np.asarray(levels, dtype=np.float64).ravel()
    a = a[_usable(a)]
    if a.size < 2:
        return np.zeros(0)
    return np.abs(np.diff(a)) / a[:-1]


def summary(levels, fac=None, limit: float = LIMIT) -> dict:
    """In numbers: the timepoints, the typical and the largest change from
    one timepoint to the next before and after, the largest factor's
    distance from 1, and how many timepoints were held at the limit."""
    a = np.asarray(levels, dtype=np.float64).ravel()
    f = factors(a, limit=limit) if fac is None else np.asarray(fac, dtype=np.float64).ravel()
    before, after = steps(a), steps(np.where(_usable(a), a * f, np.nan))
    pct = lambda v, fn: round(float(fn(v)) * 100, 3) if v.size else 0.0  # noqa: E731
    return {'timepoints': int(a.size), 'measured': int(_usable(a).sum()),
            'typical_before_pct': pct(before, np.median), 'largest_before_pct': pct(before, np.max),
            'typical_after_pct': pct(after, np.median), 'largest_after_pct': pct(after, np.max),
            'largest_factor_pct': round(float(np.max(np.abs(f - 1.0))) * 100, 3) if f.size else 0.0,
            'at_limit': int(np.sum(np.abs(f - 1.0) >= limit - 1e-9))}


def words(s: dict) -> str:
    """``summary`` in a sentence."""
    if s['measured'] < MIN_POINTS:
        return (f'brightness not steadied: {s["measured"]} timepoints '
                f'(at least {MIN_POINTS} are needed)')
    out = (f'brightness steadied through {s["measured"]} timepoints: from one to the next it '
           f'changed by {s["typical_before_pct"]:.2f} % typically and {s["largest_before_pct"]:.1f} % '
           f'at most, afterwards {s["typical_after_pct"]:.2f} % and {s["largest_after_pct"]:.1f} %; '
           f'no timepoint changed by more than {s["largest_factor_pct"]:.1f} %')
    if s['at_limit']:
        out += (f'; {s["at_limit"]} further from the trend than {LIMIT * 100:.0f} %: '
                f'brought no further (a real change, not a flicker)')
    return out
