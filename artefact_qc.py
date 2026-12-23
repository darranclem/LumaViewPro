"""How much of each illumination artefact a well's picture holds, in numbers
(owner, 2026-12-23: "I'm very keen we generate a satisfactory and
quantitative processing pipeline to eliminate all of these artifacts").
Pure NumPy / OpenCV.

``measure(picture, (centre x, centre y, radius))`` looks at the BACKGROUND
of a round well's picture: the well is cut into rings and sectors about its
centre and the MEDIAN of every cell is taken, so a specimen that covers
part of a cell does not count. From those medians, each as a percentage of
the picture's level:

``radial``    how much the level changes with the distance from the centre
              (the meniscus' bowl and rings; the dark band inside the wall)
``centre``    the middle of the well against the ring around it (what is
              left of the hot spot, of darkfield's disc and dots)
``lopsided``  one side of the well against another (a tilt, tiles at
              different levels)
``patchy``    what is left after those two: mottling (and, where it covers
              whole cells, the specimen itself)
``petals``    the strongest repetition around the well at 25 - 45 a turn
              (darkfield's ring-light reflections)
``seam``      the step across the line where two tiles meet (given
              ``seam_x``), against the same comparison beside it

They measure evenness of the background, not truth: a specimen that fills
the well raises ``patchy``, a real difference between the middle and the
rim raises ``radial``. They are for comparing the same well before and
after a correction, and one timepoint with the next.
"""
from __future__ import annotations

import math
import warnings

import cv2
import numpy as np

KEYS = ('radial', 'centre', 'lopsided', 'patchy', 'petals', 'seam')
LABELS = {'radial': 'Radial non-uniformity', 'centre': 'Centre against surround',
          'lopsided': 'Azimuthal non-uniformity', 'patchy': 'Residual patchiness',
          'petals': 'Periodic reflections', 'seam': 'Step at the tile boundary'}
WHAT = {'radial': 'standard deviation of the radial profile of the background, 5 - 85 % of the '
                  'well radius',
        'centre': 'background within 12 % of the radius against the annulus 20 - 45 %',
        'lopsided': 'standard deviation between angular sectors after removal of the radial profile',
        'patchy': 'robust scatter of ring-sector medians after removal of the radial and angular '
                  'components',
        'petals': 'largest angular Fourier amplitude at 25 - 45 cycles per turn, 40 - 85 % of the radius',
        'seam': 'ratio of the background on either side of the tile boundary'}

SIDE = 900          # px: measured on a copy this size at most
RINGS = 50
SECTORS = 36
REACH = 0.88        # of the well's radius: what is looked at
ANGLES = 1024
PETAL_BAND = (25, 46)   # repetitions a turn


def measure(img: np.ndarray, circle, seam_x: float | None = None) -> dict | None:
    """The artefact measures of one picture of a round well (see above):
    ``{'level', 'radial', 'centre', 'lopsided', 'patchy', 'petals'[,
    'seam']}``, percentages of the level; None when too little of the well
    is in the picture. ``circle``: the well's (centre x, centre y, radius)
    in the picture's px; zeros are empty canvas."""
    a0 = np.asarray(img)
    if a0.ndim != 2 or circle is None:
        return None
    f = max(max(a0.shape) / float(SIDE), 1.0)
    a = a0.astype(np.float32)
    if f > 1.0:
        a = cv2.resize(a, (max(int(round(a0.shape[1] / f)), 4), max(int(round(a0.shape[0] / f)), 4)),
                       interpolation=cv2.INTER_AREA)
    h, w = a.shape
    cx, cy, R = float(circle[0]) / f, float(circle[1]) / f, float(circle[2]) / f
    if not (R > 20 and math.isfinite(R)):
        return None
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(xx - cx, yy - cy)
    th = np.arctan2(yy - cy, xx - cx)
    ok = (a > 0) & (r < REACH * R)
    if int(ok.sum()) < 5000:
        return None
    nr, ns = RINGS, SECTORS
    ri = np.minimum((r[ok] / (REACH * R) * nr).astype(int), nr - 1)
    si = np.minimum(((th[ok] + math.pi) / (2 * math.pi) * ns).astype(int), ns - 1)
    v = a[ok]
    cell = ri * ns + si
    o = np.lexsort((v, cell))
    cv_, vv = cell[o], v[o]
    cuts = np.searchsorted(cv_, np.arange(nr * ns + 1))
    cnt = np.diff(cuts)
    m = np.full(nr * ns, np.nan)
    has = cnt >= 12
    m[has] = vv[(cuts[:-1] + cnt // 2)[has]]
    m = m.reshape(nr, ns)
    if float(np.isfinite(m).mean()) < 0.3:
        return None
    rr = (np.arange(nr) + 0.5) / nr * REACH
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        level = float(np.nanmedian(m))
        if not (level > 0):
            return None
        p = np.nanmedian(m, axis=1)                       # the radial profile
        band = (rr > 0.05) & (rr < 0.85)
        out = {'level': round(level, 2)}
        out['radial'] = 100 * float(np.nanstd(p[band])) / level
        mid, ring = np.nanmedian(p[rr < 0.12]), np.nanmedian(p[(rr > 0.2) & (rr < 0.45)])
        out['centre'] = 100 * abs(float(mid / ring) - 1.0) if ring > 0 and np.isfinite(mid) else 0.0
        q = m / p[:, None]
        sect = np.nanmedian(q[band], axis=0)
        out['lopsided'] = 100 * float(np.nanstd(sect))
        rest = q[band] / sect[None, :]
        out['patchy'] = 100 * 1.4826 * float(np.nanmedian(np.abs(rest - np.nanmedian(rest))))
    # The petals: the angular spectrum of three rings.
    nth, best = ANGLES, 0.0
    ti = np.minimum(((th + math.pi) / (2 * math.pi) * nth).astype(int), nth - 1)
    for r0, r1 in ((0.40, 0.55), (0.55, 0.70), (0.70, 0.85)):
        mk = (a > 0) & (r >= r0 * R) & (r < r1 * R)
        if int(mk.sum()) < 1200:
            continue
        s = np.bincount(ti[mk], weights=a[mk], minlength=nth)
        n = np.bincount(ti[mk], minlength=nth)
        good = n > 2
        if float(good.mean()) < 0.6:
            continue
        prof = np.interp(np.arange(nth), np.where(good)[0], s[good] / n[good], period=nth)
        k = np.ones(61) / 61.0
        trend = np.convolve(np.concatenate([prof[-30:], prof, prof[:30]]), k, 'valid')
        spec = np.abs(np.fft.rfft((prof - trend) * np.hanning(nth))) / (nth / 4.0)
        best = max(best, float(spec[PETAL_BAND[0]:PETAL_BAND[1]].max()))
    out['petals'] = 100 * best / level
    if seam_x is not None:
        x0 = int(round(float(seam_x) / f))
        d0, d1 = max(int(55 / f), 2), max(int(70 / f), 4)
        rows = np.where(np.abs(np.arange(h) - cy) < 0.6 * R)[0]
        if rows.size > 20 and d1 < x0 < w - d1:
            lft, rgt = a[rows, x0 - d1:x0 - d0], a[rows, x0 + d0:x0 + d1]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                ratio = (np.nanmedian(np.where(lft > 0, lft, np.nan), axis=1)
                         / np.nanmedian(np.where(rgt > 0, rgt, np.nan), axis=1))
                step = float(np.nanmedian(ratio))
            if np.isfinite(step):
                out['seam'] = 100 * abs(step - 1.0)
    return {k: (round(float(v), 3) if k != 'level' else v) for k, v in out.items()}


def summary(rows) -> dict:
    """Over many pictures (``measure`` of each; None left out): per measure
    the median and the 90th percentile, and how many pictures."""
    rows = [r for r in rows if r]
    out = {'pictures': len(rows)}
    for k in KEYS:
        vals = [r[k] for r in rows if k in r and np.isfinite(r[k])]
        if vals:
            out[k] = {'median': round(float(np.median(vals)), 2),
                      'p90': round(float(np.percentile(vals, 90)), 2)}
    return out
