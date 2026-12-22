"""enhance.py - denoising and darkfield + brightfield fusion of processed
pictures (pure: NumPy, OpenCV; no Kivy). Owner's wish, 2026-12-22.

Denoising (``Denoiser``): a camera picture's noise is photon noise (its
variance grows with the brightness) plus read noise. The noise of the
picture is measured from the picture itself (``measure_noise``: in blocks,
the variance of neighbouring pixels' differences against the blocks'
brightness, the quiet blocks of each brightness, a straight line
variance = a * value + b), the picture is put through the generalised
Anscombe transform (after which the noise is the same, 1, everywhere),
OpenCV's non-local means takes the noise out (patches of 7 px, searched
within 11 px; h = strength), and the transform is undone. Measured once per
well and colour (at the well's first kept timepoint) and used for every
timepoint, so a time-lapse does not flicker. On test pictures "normal"
took the error to a quarter or a fifth; it costs about 0.4 s per 4
megapixels. OpenCV 5's non-local means works on 8 bits: the transformed
picture (noise 1) is held in steps of about a third of the noise, finer
than the noise itself.

Darkfield + brightfield (``fuse``): ONE picture with brightfield's light
and shade and darkfield's fine scattering detail: both brought to the same
range, split into detail layers (a Laplacian pyramid); at each place and
size the stronger detail of the two is kept (softly, so there are no
seams), the coarsest layer is brightfield's. The result is a channel of its
own, ``FUSED`` ('BF+DF', grey), beside BF and DF, which stay as they are;
composites then use it instead of the two (``well_file.composite_weights``).
Phase contrast stands in for brightfield when there is no brightfield.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import cv2
except Exception:                       # pragma: no cover
    cv2 = None

FUSED = 'BF+DF'
# Strength of the denoising (h, in units of the noise after the transform).
DENOISE_LEVELS = {'off': 0.0, 'light': 0.9, 'normal': 1.3, 'strong': 1.8}
DENOISE_NAMES = tuple(DENOISE_LEVELS)
TEMPLATE_PX, SEARCH_PX = 7, 11
BLOCK = 16


def available() -> bool:
    return cv2 is not None


def _top(img: np.ndarray) -> float:
    """The top of the picture's range (fixed by its kind, not its content,
    so every timepoint is held in the same steps)."""
    if img.dtype == np.uint8:
        return 255.0
    m = float(np.max(img)) if img.size else 0.0
    return 4095.0 if m <= 4095 else 65535.0


# ------------------------------------------------------------ the noise

@dataclass
class NoiseModel:
    a: float            # variance per unit of value (photon noise)
    b: float            # variance at 0 (read noise, less the offset)
    top: float          # the range the picture is held in

    @property
    def words(self) -> str:
        return (f'noise measured: variance = {self.a:.3g} x value '
                f'{"+" if self.b >= 0 else "-"} {abs(self.b):.3g}')


def measure_noise(img: np.ndarray) -> NoiseModel | None:
    """The picture's noise (variance = a * value + b) from its quiet blocks;
    None when it cannot be measured (too small, flat or saturated)."""
    f = np.asarray(img, dtype=np.float32)
    if f.ndim != 2 or min(f.shape) < 4 * BLOCK:
        return None
    top = _top(img)
    d = (f[:, 1:] - f[:, :-1]) / np.sqrt(2.0)
    h = (f.shape[0] // BLOCK) * BLOCK
    w = ((f.shape[1] - 1) // BLOCK) * BLOCK
    blk = (h // BLOCK, BLOCK, w // BLOCK, BLOCK)
    mean = f[:h, :w].reshape(blk).mean(axis=(1, 3)).ravel()
    var = d[:h, :w].reshape(blk).var(axis=(1, 3)).ravel()
    hi = f[:h, :w].reshape(blk).max(axis=(1, 3)).ravel()
    lo = f[:h, :w].reshape(blk).min(axis=(1, 3)).ravel()
    # (no saturated blocks, none of the empty canvas around a stitched well)
    ok = (hi < 0.98 * top) & (lo > 0) & (var > 0)
    if ok.sum() < 50:
        return None
    mean, var = mean[ok], var[ok]
    edges = np.unique(np.quantile(mean, np.linspace(0.0, 1.0, 21)))
    xs, ys = [], []
    for a0, a1 in zip(edges[:-1], edges[1:]):
        s = (mean >= a0) & (mean <= a1)
        if s.sum() >= 10:
            xs.append(float(np.median(mean[s])))
            ys.append(float(np.quantile(var[s], 0.25)))   # the quiet ones
    if len(xs) < 2 or max(xs) - min(xs) < 1e-6:
        if not ys:
            return None
        return NoiseModel(a=max(float(np.median(ys)) / max(float(np.median(xs)), 1.0), 1e-4),
                          b=0.0, top=top)
    a, b = np.polyfit(xs, ys, 1)
    if not np.isfinite(a) or not np.isfinite(b):
        return None
    if a <= 1e-4:
        # no photon noise to speak of: Gaussian noise of the median variance
        return NoiseModel(a=1e-4, b=float(max(np.median(ys), 1e-3)), top=top)
    return NoiseModel(a=float(a), b=float(b), top=top)


def _gat(x, m: NoiseModel):
    return (2.0 / m.a) * np.sqrt(np.maximum(m.a * x + 0.375 * m.a * m.a + m.b, 0.0))


def _inverse_gat(y, m: NoiseModel):
    # (algebraic inverse with the asymptotic bias correction a / 4)
    return ((m.a * y / 2.0) ** 2 - 0.375 * m.a * m.a - m.b) / m.a + m.a / 4.0


@dataclass
class Denoiser:
    model: NoiseModel
    strength: float

    @property
    def words(self) -> str:
        return f'denoised (non-local means, h {self.strength:g}; {self.model.words})'

    def apply(self, img: np.ndarray) -> np.ndarray:
        """``img`` with its noise taken out, in its own type; zeros (the
        canvas around a stitched well) stay zero."""
        if cv2 is None or self.strength <= 0:
            return img
        src = np.asarray(img)
        f = src.astype(np.float32)
        y = _gat(f, self.model)
        ytop = float(_gat(np.float32(self.model.top), self.model))
        scale = 255.0 / max(ytop, 1e-6)
        y8 = np.clip(np.rint(y * scale), 0, 255).astype(np.uint8)
        out = cv2.fastNlMeansDenoising(y8, None, float(self.strength * scale),
                                       TEMPLATE_PX, SEARCH_PX).astype(np.float32)
        x = _inverse_gat(out / scale, self.model)
        x = np.where(src == 0, 0.0, x)
        top = 255.0 if src.dtype == np.uint8 else float(np.iinfo(src.dtype).max) \
            if np.issubdtype(src.dtype, np.integer) else float(self.model.top)
        x = np.clip(x, 0.0, top)
        if np.issubdtype(src.dtype, np.integer):
            return np.rint(x).astype(src.dtype)
        return x.astype(src.dtype)


def denoiser(img: np.ndarray, level: str | float) -> tuple[Denoiser | None, str]:
    """A Denoiser measured on ``img`` at ``level`` (a name of
    ``DENOISE_LEVELS`` or a strength), with words for the record; (None,
    why) when off or not possible."""
    s = DENOISE_LEVELS.get(level, None) if isinstance(level, str) else float(level)
    if not s:
        return None, 'not denoised'
    if cv2 is None:
        return None, 'not denoised (OpenCV is not installed)'
    m = measure_noise(img)
    if m is None:
        return None, 'not denoised (its noise could not be measured)'
    return Denoiser(m, float(s)), ''


# ------------------------------------------------------------ fusion

def fuse_base(colours) -> str | None:
    """The transmitted-light picture darkfield is fused with: brightfield,
    else phase contrast; None without darkfield or either."""
    cs = set(colours or ())
    if 'DF' not in cs:
        return None
    return 'BF' if 'BF' in cs else 'PC' if 'PC' in cs else None


def _norm(img):
    f = np.asarray(img, dtype=np.float32)
    v = f[f > 0] if np.any(f > 0) else f.ravel()
    lo, hi = (np.percentile(v, (0.5, 99.8)) if v.size else (0.0, 1.0))
    if hi <= lo:
        hi = lo + 1.0
    return (f - lo) / (hi - lo), float(lo), float(hi)


def _pyramid(f, n):
    gs = [f]
    for _ in range(n):
        gs.append(cv2.pyrDown(gs[-1]))
    lap = []
    for i in range(n):
        up = cv2.pyrUp(gs[i + 1], dstsize=(gs[i].shape[1], gs[i].shape[0]))
        lap.append(gs[i] - up)
    return lap, gs[-1]


def fuse(base: np.ndarray, df: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Brightfield (or phase contrast) ``base`` with darkfield's detail, in
    ``base``'s type and range. ``strength``: how much darkfield detail is
    let in (0: brightfield alone, 1: where it is the stronger)."""
    if cv2 is None:
        return np.asarray(base)
    h = min(base.shape[0], df.shape[0])
    w = min(base.shape[1], df.shape[1])
    b0 = np.asarray(base)[:h, :w]
    bn, lo, hi = _norm(b0)
    dn, _l, _h = _norm(np.asarray(df)[:h, :w])
    n = int(max(1, min(6, np.floor(np.log2(max(min(h, w), 2) / 16.0)))))
    lb, cb = _pyramid(bn, n)
    ld, _cd = _pyramid(dn, n)
    out = cb
    for i in range(n - 1, -1, -1):
        eb = cv2.GaussianBlur(lb[i] * lb[i], (0, 0), 2.0)
        ed = cv2.GaussianBlur(ld[i] * ld[i], (0, 0), 2.0)
        wgt = float(strength) * ed / (ed + eb + 1e-12)
        detail = (1.0 - wgt) * lb[i] + wgt * ld[i]
        out = cv2.pyrUp(out, dstsize=(lb[i].shape[1], lb[i].shape[0])) + detail
    x = out * (hi - lo) + lo
    x = np.where(b0 == 0, 0.0, x)
    if np.issubdtype(b0.dtype, np.integer):
        return np.clip(np.rint(x), 0, np.iinfo(b0.dtype).max).astype(b0.dtype)
    return x.astype(b0.dtype)
