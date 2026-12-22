"""tile_sweep.py - a tile scan swept for gradients, automatically.

Owner's wish (2026-12-22): one tool that goes over a tile scan (one field,
a stitched well, a mosaic of any size, from this or another microscope)
and takes out a gradient of the light WHERE THAT APPLIES, deciding for
itself from the picture. Pure NumPy / OpenCV; nothing here reads or writes
files: every function returns a corrected copy and says what it did.

How it decides (``gradient``):

1. The imaging method (``mode_of`` a channel's name): transmitted light
   (brightfield, phase contrast: the light is a FACTOR, divided out),
   darkfield (stray light ADDS, subtracted) or fluorescence (left alone:
   its background is not the illumination).
2. The picture is cut into blocks. A block is BACKGROUND when it holds no
   structure: its detail is as quiet as the quietest of the picture, and
   no broader than noise is (noise lives at single pixels, structure is
   broader: the ratio of the two scales tells them apart whatever share of
   the picture the specimen covers). Only those blocks say anything about
   the light; cells, walls and the empty canvas between tiles never do.
3. Not applicable, and the picture is left exactly as it is, when the
   background blocks are too few or do not reach across the picture (the
   specimen covers it: a surface through one corner would be a guess),
   when the gradient found is too small to matter, when it is so large
   that it cannot be a gradient of the light, or when the background is
   scattered about the surface (it is not a smooth gradient at all).
4. Otherwise the SIMPLEST surface is fitted to the background, robustly: a
   tilt; a curve only when it fits clearly better and background lies in
   all four quarters.

``Sweep.apply`` makes the correction; ``Sweep.words`` say what was found,
in numbers, and why it was or was not applied (kept with the processed
files).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import cv2
except Exception:               # pragma: no cover - OpenCV is a dependency
    cv2 = None

WORK_SIDE = 768         # px: the picture is measured on a copy this size at most
BLOCKS = 28             # blocks along the longer side
MIN_FILL = 0.7          # share of a block that must be usable picture
QUIET = 1.8             # a block is background up to this x the noise floor's texture
WHITE = 1.14            # texture at the block's scale over texture at one pixel's, for
                        # noise alone (white noise; measured)
NOISE_LIKE = 2.0        # a block is background only up to this x WHITE: structure is
                        # broader than a pixel, noise is not (real backgrounds: 1.2 - 1.8 x,
                        # cells: 2.6 - 4.5 x, on the run of 18 Dec 2026). This anchor does
                        # not depend on how much of the picture the specimen covers.
MIN_BACKGROUND = 0.2    # share of the usable blocks that must be background
MIN_SPAN = 0.6          # share of the picture's width and height they must reach across
MIN_SIZE = 0.02         # a gradient under this (2 %) is left alone
MAX_SIZE = 1.0          # ... and one over this (a factor of 2) is not a gradient of the light
CURVE_GAIN = 0.25       # a curve is taken only when it leaves this much less than a tilt
MAX_SCATTER = 0.3       # the background may scatter about the surface by this share of the
                        # gradient at most: otherwise the surface does not explain it

TRANSMITTED, DARKFIELD = 'divide', 'subtract'


def mode_of(colour: str) -> str | None:
    """How a channel's light is taken out, from its name: 'divide'
    (brightfield, phase contrast, DIC and other transmitted light),
    'subtract' (darkfield) or None (fluorescence and names not known)."""
    try:
        import well_file
        key = well_file.channel_key(colour)
        if key == 'DF':
            return DARKFIELD
        if well_file.is_transmitted(colour):
            return TRANSMITTED
        return None
    except Exception:
        c = str(colour).upper()
        if c in ('DF', 'DARKFIELD'):
            return DARKFIELD
        return TRANSMITTED if c in ('BF', 'PC', 'BRIGHTFIELD', 'PHASE', 'DIC') else None


@dataclass
class Sweep:
    """What a sweep found in one picture. ``applied`` False: the picture is
    left as it is, ``words`` say why."""
    mode: str | None
    applied: bool = False
    order: int = 0
    coeffs: np.ndarray | None = None        # of the surface, in (u, v) from -1 to 1
    centre: float = 0.0                     # the surface's typical value (kept)
    size: float = 0.0                       # the gradient across the picture (0.1 = 10 %)
    background: float = 0.0                 # share of the blocks that were background
    words: str = ''

    def surface(self, shape) -> np.ndarray:
        h, w = shape[:2]
        v = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        u = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        s = np.zeros((h, w), np.float32)
        for c, (a, b) in zip(self.coeffs, _terms(self.order)):
            s += np.float32(c) * (u ** a) * (v ** b)
        return s

    def apply(self, img: np.ndarray) -> np.ndarray:
        """A copy of ``img`` with the gradient taken out (``img`` itself
        when nothing applies). The empty canvas (zeros) stays empty; the
        picture keeps its typical brightness."""
        a = np.asarray(img)
        if not self.applied or self.coeffs is None or a.ndim != 2:
            return a
        s = self.surface(a.shape)
        f = a.astype(np.float32)
        if self.mode == TRANSMITTED:
            out = f / np.exp(s - np.float32(self.centre))
        else:
            out = f - (s - np.float32(self.centre))
        out = np.maximum(out, 0.0)
        out[a == 0] = 0.0
        if np.issubdtype(a.dtype, np.integer):
            out = np.clip(np.rint(out), 0, np.iinfo(a.dtype).max)
        return out.astype(a.dtype)


def _terms(order: int):
    return [(a, d - a) for d in range(order + 1) for a in range(d, -1, -1)]


def _fit(U, V, Y, order: int):
    """A robust polynomial through (U, V, Y): (coefficients, robust spread
    of what is left)."""
    A = np.column_stack([(U ** a) * (V ** b) for a, b in _terms(order)])
    w = np.ones(len(Y))
    sol = np.zeros(A.shape[1])
    for _ in range(8):
        Aw = A * w[:, None]
        sol = np.linalg.solve(Aw.T @ A + 1e-6 * np.eye(A.shape[1]), Aw.T @ Y)
        r = Y - A @ sol
        scale = 1.4826 * float(np.median(np.abs(r))) + 1e-9
        w = 1.0 / (1.0 + (r / (3.0 * scale)) ** 2)
    r = Y - A @ sol
    return sol, 1.4826 * float(np.median(np.abs(r)))


def background_blocks(img: np.ndarray, usable: np.ndarray | None = None,
                      blocks: int = BLOCKS):
    """The picture in blocks: (u, v of each usable block's middle in -1..1,
    its level (median), its texture (typical size of its fine detail),
    which are background). ``usable``: pixels that are picture (default:
    not 0). None when there are too few blocks to say anything."""
    a = np.asarray(img, dtype=np.float32)
    h, w = a.shape
    ok = (a > 0) if usable is None else np.asarray(usable, bool)
    b = max(int(round(max(h, w) / float(blocks))), 4)
    ny, nx = h // b, w // b
    if ny < 3 or nx < 3:
        return None
    fine = np.abs(a - cv2.GaussianBlur(a, (0, 0), max(b / 6.0, 1.0)))
    pixel = np.abs(a - cv2.GaussianBlur(a, (0, 0), 1.0))
    cut = (slice(0, ny * b), slice(0, nx * b))
    A = a[cut].reshape(ny, b, nx, b).transpose(0, 2, 1, 3).reshape(ny, nx, b * b)
    F = fine[cut].reshape(ny, b, nx, b).transpose(0, 2, 1, 3).reshape(ny, nx, b * b)
    P = pixel[cut].reshape(ny, b, nx, b).transpose(0, 2, 1, 3).reshape(ny, nx, b * b)
    K = ok[cut].reshape(ny, b, nx, b).transpose(0, 2, 1, 3).reshape(ny, nx, b * b)
    fill = K.mean(axis=2)
    use = fill >= MIN_FILL
    if int(use.sum()) < 12:
        return None
    Am = np.where(K, A, np.nan)
    Fm = np.where(K, F, np.nan)
    Pm = np.where(K, P, np.nan)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            level = np.nanmedian(Am, axis=2)
            texture = np.nanmedian(Fm, axis=2)
            noise = np.nanmedian(Pm, axis=2)
    vv, uu = np.mgrid[0:ny, 0:nx]
    u = ((uu + 0.5) * b / w) * 2.0 - 1.0
    v = ((vv + 0.5) * b / h) * 2.0 - 1.0
    # Texture against the block's own level (shot noise grows with it).
    rel = texture / np.sqrt(np.maximum(level, 1.0))
    floor = float(np.percentile(rel[use], 20))
    # Background: as quiet as the quietest of the picture AND no broader
    # than noise (so a picture that is all specimen has none).
    like_noise = texture <= NOISE_LIKE * WHITE * np.maximum(noise, 1e-9)
    quiet = use & (rel <= QUIET * max(floor, 1e-9)) & like_noise
    return u[use], v[use], level[use], rel[use], quiet[use]


def gradient(img: np.ndarray, mode: str | None, usable: np.ndarray | None = None) -> Sweep:
    """The gradient of the light across a picture (one field or a mosaic;
    zeros are empty canvas), measured from its background blocks; see the
    top of this file. ``mode``: 'divide', 'subtract' or None (``mode_of``).
    ``usable``: the pixels that may be background (default: for transmitted
    light the lit part, so that a well's dark wall is never taken for it)."""
    if mode not in (TRANSMITTED, DARKFIELD):
        return Sweep(mode, words='not swept: not transmitted light or darkfield')
    a = np.asarray(img)
    if a.ndim != 2:
        raise ValueError('one plane at a time')
    f = max(max(a.shape) / float(WORK_SIDE), 1.0)
    small = a.astype(np.float32)
    if f > 1.0:
        small = cv2.resize(small, (max(int(round(a.shape[1] / f)), 8),
                                   max(int(round(a.shape[0] / f)), 8)),
                           interpolation=cv2.INTER_AREA)
        if usable is not None:
            usable = cv2.resize(np.asarray(usable, np.uint8), (small.shape[1], small.shape[0]),
                                interpolation=cv2.INTER_NEAREST) > 0
    have = small > 0
    if int(have.sum()) < 400:
        return Sweep(mode, words='not swept: no picture')
    if usable is None:
        typical = float(np.median(small[have]))
        if mode == TRANSMITTED:
            usable = have & (small > 0.5 * typical)             # not the dark walls
        else:
            usable = have & (small < float(np.percentile(small[have], 99.5)))
    got = background_blocks(small, usable)
    if got is None:
        return Sweep(mode, words='not swept: the picture is too small to measure')
    u, v, level, _rel, quiet = got
    share = float(quiet.mean())
    if share < MIN_BACKGROUND or int(quiet.sum()) < 10:
        return Sweep(mode, background=share,
                     words=f'not swept: only {100 * share:.0f} % of the picture is '
                           f'background (the specimen covers it)')
    U, V, L = u[quiet], v[quiet], level[quiet]
    span_u = float(np.ptp(U)) / max(float(np.ptp(u)), 1e-6)
    span_v = float(np.ptp(V)) / max(float(np.ptp(v)), 1e-6)
    if min(span_u, span_v) < MIN_SPAN:
        return Sweep(mode, background=share,
                     words=f'not swept: the background reaches across only '
                           f'{100 * min(span_u, span_v):.0f} % of the picture')
    Y = np.log(np.maximum(L, 1e-3)) if mode == TRANSMITTED else L.astype(np.float64)
    c1, left1 = _fit(U, V, Y, 1)
    order, coeffs, left = 1, c1, left1
    quarters = {(bool(x > 0), bool(y > 0)) for x, y in zip(U, V)}
    if len(quarters) == 4 and len(Y) >= 30:
        c2, left2 = _fit(U, V, Y, 2)
        if left2 < (1.0 - CURVE_GAIN) * left1:
            order, coeffs, left = 2, c2, left2
    sw = Sweep(mode, order=order, coeffs=np.asarray(coeffs, np.float64), background=share)
    # How large it is, over the part of the picture that is usable.
    s = sw.surface(small.shape)[usable]
    lo, hi = float(np.percentile(s, 1)), float(np.percentile(s, 99))
    sw.centre = float(np.median(s))
    if mode == TRANSMITTED:
        sw.size = float(np.exp(hi - lo) - 1.0)
    else:
        sw.size = float((hi - lo) / max(float(np.median(L)), 1e-6))
    kind = 'a tilt' if order == 1 else 'a curve'
    found = (f'{kind} of {100 * sw.size:.1f} % across the picture, from the '
             f'{100 * share:.0f} % of it that is background')
    if sw.size < MIN_SIZE:
        sw.words = f'not swept: {found}: too small to matter'
        return sw
    if sw.size > MAX_SIZE:
        sw.words = f'not swept: {found}: too large to be a gradient of the light'
        return sw
    scatter = float(np.exp(left) - 1.0) if mode == TRANSMITTED else \
        left / max(float(np.median(L)), 1e-6)
    if scatter > MAX_SCATTER * sw.size:
        sw.words = (f'not swept: {found}, but the background is scattered by '
                    f'{100 * scatter:.1f} % about it: not a smooth gradient')
        return sw
    sw.applied = True
    sw.words = (f'gradient swept: {found}, '
                + ('divided out' if mode == TRANSMITTED else 'subtracted')
                + f' (background left within {100 * scatter:.1f} %)')
    return sw


def sweep(img: np.ndarray, colour: str, usable: np.ndarray | None = None):
    """``img`` of channel ``colour`` swept: (picture, ``Sweep``)."""
    sw = gradient(img, mode_of(colour), usable)
    return sw.apply(img), sw
