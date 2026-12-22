"""Extended dynamic range: one image made from the same field taken at two
or three exposure times (owner's wish, 2026-12-22).

Pure NumPy, no hardware. The camera's sensor gives 12 bits (4096 levels);
two exposures 16 x apart give about 16 bits, three 8 x apart about 18.

The merge is LINEAR (a measurement, not a picture made to look nice):
every pixel is the light it received, scaled to one exposure, so values
can be compared and measured as before.

- Each frame is mapped onto the scale of the LONGEST exposure: times the
  exposure ratio, which the camera sets to the microsecond, with the
  camera's black offset taken into account (`fit_pair`). The offset is
  measured from the two frames themselves: from their MEAN brightness over
  4 x 4 blocks clear of saturation, which noise does not bias (a straight
  line fitted to the pixels is flattened by the short frame's noise: on an
  even brightfield field it gave 6.7 for a ratio of 8). It works on a dark
  field as well. How well the frames agree block by block (``mismatch``)
  shows a sample that moved or a light that flickered.
- Every pixel is the weighted mean of the frames where it is neither
  saturated nor lost in the noise; a frame's weight grows with its exposure
  (more light, less noise) and falls to 0 as the pixel nears saturation, so
  the frames blend instead of switching at a hard line.
- The result is stored in 16 bits, scaled so the brightest value the short
  exposure can record fits: ``scale`` (at most the ratio of the longest to
  the shortest exposure) is the factor between the stored values and the
  counts the SHORTEST exposure would have given. A stored value is
  therefore the count an exposure of ``exposure_ms * scale`` would give
  (`equivalent_ms`), and that is what is written into the files.
"""
from __future__ import annotations

import numpy as np

STEPS = (2.0, 4.0, 8.0, 16.0, 32.0)   # offered ratios between exposures
COUNTS = (1, 2, 3)                    # 1 = off
SAT_START = 0.80    # weight starts to fall at this fraction of full scale
SAT_END = 0.95      # ... and is 0 from here
MIN_PAIR_PIXELS = 2000
MISMATCH_WARN = 0.05   # frames differing by more: sample moved, light changed
OUT_TOP = 65535


def exposures(base_ms: float, n: int, step: float,
              max_ms: float | None = None) -> list[float]:
    """The exposure times of a bracket, shortest first: ``base_ms`` and
    each one ``step`` x longer, cut off at the camera's longest."""
    n = int(n) if int(n) in COUNTS else 1
    out = [float(base_ms) * float(step) ** k for k in range(n)]
    if max_ms:
        out = [min(e, float(max_ms)) for e in out]
    # An exposure that the cap made equal to the one before adds nothing.
    keep = [out[0]]
    for e in out[1:]:
        if e > keep[-1] * 1.01:
            keep.append(e)
    return keep


def total_ms(base_ms: float, n: int, step: float) -> float:
    """Time the camera exposes for one merged image (for the round time)."""
    return float(sum(exposures(base_ms, n, step)))


def scale_for(exposures_ms, top: int) -> float:
    """The factor between the stored 16-bit values and the shortest
    exposure's counts: the exposure ratio, unless the short exposure's
    full scale times it would not fit in 16 bits."""
    ratio = max(exposures_ms) / min(exposures_ms)
    return float(max(1.0, min(ratio, OUT_TOP / max(int(top), 1))))


def equivalent_ms(base_ms: float, exposures_ms, top: int) -> float:
    """The exposure a stored value corresponds to."""
    return float(base_ms) * scale_for(exposures_ms, top)


def _weight(v: np.ndarray, top: float) -> np.ndarray:
    """1 up to SAT_START of full scale, falling to 0 at SAT_END."""
    lo, hi = SAT_START * top, SAT_END * top
    return np.clip((hi - v) / (hi - lo), 0.0, 1.0)


def _blocks(img: np.ndarray, k: int = 4, how: str = 'mean') -> np.ndarray:
    h, w = (img.shape[0] // k) * k, (img.shape[1] // k) * k
    v = img[:h, :w].reshape(h // k, k, w // k, k)
    return v.max(axis=(1, 3)) if how == 'max' else \
        v.mean(axis=(1, 3), dtype=np.float64)


def fit_pair(short: np.ndarray, long: np.ndarray, ratio: float, top: int,
             black: float = 0.0) -> tuple[float, float, int, float | None]:
    """``long ~ a * short + c`` with ``a`` the exposure ratio and
    ``c = b * (1 - a)``, ``b`` the camera's black offset measured from
    the frames' mean brightness over the 4 x 4 blocks with no pixel near
    saturation in the long frame. Returns (a, c, pixels used, mismatch:
    the median relative difference of the long frame's bright blocks
    from the short frame mapped onto it, or None); ``b = black`` when
    there are too few blocks or the offset found is not believable."""
    r = float(ratio)
    xs = _blocks(short)
    ys = _blocks(long)
    clear = _blocks(long, how='max') < SAT_START * top
    n = int(clear.sum()) * 16
    b = float(black)
    if n >= MIN_PAIR_PIXELS and r > 1.0:
        mx, my = float(xs[clear].mean()), float(ys[clear].mean())
        est = (r * mx - my) / (r - 1.0)
        # (an offset is a few % of the range at most; anything else is not
        # an offset but frames that disagree)
        if -0.02 * top <= est <= 0.1 * top:
            b = est
    else:
        n = min(n, MIN_PAIR_PIXELS - 1)
    c = b * (1.0 - r)
    mismatch = None
    bright = clear & (ys > 0.1 * top)
    if bright.sum() >= 50:
        pred = r * xs[bright] + c
        mismatch = float(np.median(np.abs(ys[bright] - pred) / ys[bright]))
    return r, c, n, mismatch


def merge(frames, exposures_ms, top: int, black: float = 0.0
          ) -> tuple[np.ndarray, dict]:
    """One 16-bit image from ``frames`` (the same field, exposures in
    ``exposures_ms``, any order) whose full scale is ``top`` (4095 for
    12 bits). Returns (image, info): info has the exposures, the fitted
    ratios and offsets, ``scale`` and ``saturated`` (fraction of pixels
    saturated even in the shortest frame)."""
    if len(frames) != len(exposures_ms) or not frames:
        raise ValueError('one exposure per frame')
    order = np.argsort(exposures_ms)
    frames = [np.asarray(frames[i]) for i in order]
    exps = [float(exposures_ms[i]) for i in order]
    top = int(top)
    if len(frames) == 1:
        f = frames[0]
        return f.astype(np.uint16) if f.dtype != np.uint16 else f, {
            'exposures_ms': exps, 'scale': 1.0, 'fits': [],
            'saturated': float(np.mean(f >= SAT_END * top))}
    # Map every frame onto the longest one's scale: a chain of fits from
    # the longest down.
    n = len(frames)
    maps = [None] * n
    maps[-1] = (1.0, 0.0)
    fits = []
    for i in range(n - 2, -1, -1):
        a, c, used, mis = fit_pair(frames[i], frames[i + 1],
                                   exps[i + 1] / exps[i], top, black)
        fits.append({'short_ms': exps[i], 'long_ms': exps[i + 1],
                     'ratio': round(a, 4),
                     'black': round(c / (1.0 - a), 2) if a != 1 else 0.0,
                     'pixels': used,
                     'mismatch': None if mis is None else round(mis, 4)})
        a2, c2 = maps[i + 1]
        maps[i] = (a2 * a, a2 * c + c2)
    acc = np.zeros(frames[0].shape, np.float32)
    wsum = np.zeros(frames[0].shape, np.float32)
    for f, (a, c), e in zip(frames, maps, exps):
        v = f.astype(np.float32)
        # More light, less noise: a frame counts in proportion to its
        # exposure, until its pixel nears saturation.
        w = _weight(v, top) * np.float32(e / exps[-1])
        acc += w * (np.float32(a) * v + np.float32(c))
        wsum += w
    short = frames[0].astype(np.float32)
    a0, c0 = maps[0]
    # Saturated in every frame: the shortest frame's value, which is the
    # most that can be said (it reads as saturated after scaling).
    merged = np.where(wsum > 0, acc / np.maximum(wsum, 1e-12),
                      np.float32(a0) * short + np.float32(c0))
    sc = scale_for(exps, top)
    # Longest scale -> stored: divide by the full ratio, times the scale.
    ratio_total = a0
    out = merged * np.float32(sc / ratio_total)
    saturated = float(np.mean(short >= SAT_END * top))
    img = np.clip(np.rint(out), 0, OUT_TOP).astype(np.uint16)
    return img, {'exposures_ms': exps, 'scale': round(sc, 4),
                 'fits': fits[::-1], 'saturated': round(saturated, 6),
                 'top_in': top}


def describe(n: int, step: float) -> str:
    """Short words for the panel and the logs."""
    n = int(n)
    if n <= 1:
        return 'off'
    return f'{n} exposures, x{step:g} apart'


def for_display(img: np.ndarray, top: int, knee: float = 64.0) -> np.ndarray:
    """A merged 16-bit image on a log curve in ``0 .. top`` (the camera's
    own range), for previews drawn like camera frames: dim and bright
    parts both visible. Never stored."""
    a = np.asarray(img, dtype=np.float32)
    k = float(knee)
    g = np.log1p(np.maximum(a, 0.0) / k) / np.log1p(OUT_TOP / k)
    return np.clip(np.rint(g * int(top)), 0, int(top)).astype(np.uint16)
