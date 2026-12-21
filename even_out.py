"""even_out.py - light that is not the sample, taken out of copies of pictures.

Pure NumPy / OpenCV / SciPy; nothing here writes or changes data on disk:
every function returns a corrected copy, and the raw files stay as taken.

Two kinds of light (owner's wishes, 2026-12-21):

- A stitched well lit unevenly by the meniscus: its lensing gives bright
  centres and rings, sometimes two or more ("a 2 centre meniscus ring"). A
  pattern with a fixed number of centres cannot follow that, so the
  well's background is measured WITHOUT a model: the robust level of
  blocks of the picture (cells are small against them), the well's dark
  walls and the empty space between tiles left out, smoothed into a
  surface that can have any number of hot spots, rings or slopes.
  ``measure_well`` gives an ``Evening`` that divides it out (transmitted
  light) or subtracts what lies above the dark level (darkfield). Measured
  once per well and used for every timepoint, so a time-lapse keeps its
  brightness from frame to frame.

- Darkfield "petals": a regular pattern of highlights from the darkfield
  ring light, the same in every field. ``petals_from_fields`` measures it
  from many fields of a run (the low part of every pixel over the fields:
  cells lie in different places in different fields, the petals in the
  same place) and ``Petals.apply`` subtracts it from a field. With only a
  few fields, ``petals_from_image`` takes the background of one field
  (a grey-level opening larger than cells, smoothed).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

try:
    import cv2
except Exception:               # pragma: no cover - OpenCV is a dependency
    cv2 = None

WORK_SIDE = 1024        # px: the well is measured on a copy this size at most
BLOCKS = 48             # blocks along the well's longer side
SMOOTH_BLOCKS = 1.2     # Gaussian sigma of the surface, in blocks
DARK_FRAC = 0.3         # blocks darker than this of the typical level: walls
MIN_VALID = 0.6         # share of a block that must hold picture
GAIN_RANGE = (0.25, 4.0)  # a divided-out surface changes no pixel more
HOT_FRAC = 1.08         # a bright centre: at least this over the typical level
PETAL_SIDE = 512        # px: the petal pattern is measured this size at most
PETAL_FIELDS = 5        # fields needed to measure petals from a run
PETAL_LOW = 30.0        # percentile of each pixel over the fields


def _resize(img: np.ndarray, w: int, h: int, area: bool = True) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    if img.shape[1] == w and img.shape[0] == h:
        return img
    if cv2 is not None:
        return cv2.resize(img, (int(w), int(h)),
                          interpolation=cv2.INTER_AREA if area else cv2.INTER_LINEAR)
    ys = np.clip((np.arange(h) * img.shape[0] / h).astype(int), 0, img.shape[0] - 1)
    xs = np.clip((np.arange(w) * img.shape[1] / w).astype(int), 0, img.shape[1] - 1)
    return img[ys][:, xs]


def _gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(a, sigma, mode='nearest')


def _to_dtype(out: np.ndarray, like: np.ndarray) -> np.ndarray:
    like = np.asarray(like)
    if np.issubdtype(like.dtype, np.integer):
        info = np.iinfo(like.dtype)
        return np.clip(np.rint(out), info.min, info.max).astype(like.dtype)
    return out.astype(like.dtype)


def _fill(values: np.ndarray, known: np.ndarray, sigma: float) -> np.ndarray:
    """A smooth surface through the known cells of a grid (normalised
    convolution), reaching cells without a value from their neighbours,
    further and further out until every cell has one."""
    v = np.where(known, values, 0.0).astype(np.float64)
    k = known.astype(np.float64)
    out = np.full(values.shape, np.nan)
    s = float(sigma)
    for _ in range(8):
        num = _gauss(v, s)
        den = _gauss(k, s)
        ok = den > 1e-3
        out = np.where(np.isnan(out) & ok, num / np.maximum(den, 1e-12), out)
        if not np.isnan(out).any():
            break
        s *= 2.0
    if np.isnan(out).any():
        out[np.isnan(out)] = float(np.median(values[known])) if known.any() else 1.0
    return out


@dataclass
class Evening:
    """A well's uneven background, measured once (``measure_well``)."""
    surface: np.ndarray         # the background on a coarse grid (float)
    shape: tuple                # (H, W) of the picture it was measured on
    mode: str                   # 'divide' (transmitted light) or 'subtract'
    level: float                # the typical background level
    floor: float = 0.0          # 'subtract': the dark level kept
    centres: int = 0            # bright centres found
    rings: bool = False
    words: str = ''
    _full: dict = field(default_factory=dict, repr=False)

    def field_for(self, h: int, w: int) -> np.ndarray:
        """The background at the size of a picture (the same well at any
        reduced level)."""
        key = (int(h), int(w))
        got = self._full.get(key)
        if got is None:
            got = _resize(self.surface, w, h, area=False)
            if len(self._full) > 4:
                self._full.clear()
            self._full[key] = got
        return got

    def apply(self, img: np.ndarray) -> np.ndarray:
        """A corrected copy of the well (same type; the empty space between
        tiles, zeros, stays empty)."""
        a = np.asarray(img)
        if a.ndim != 2:
            raise ValueError('one plane at a time')
        bg = self.field_for(*a.shape)
        f = a.astype(np.float32)
        if self.mode == 'divide':
            gain = np.clip(self.level / np.maximum(bg, 1e-6), *GAIN_RANGE)
            out = f * gain
        else:
            out = np.maximum(f - np.maximum(bg - self.floor, 0.0), 0.0)
        out[a == 0] = 0
        return _to_dtype(out, a)


def _blocks(small: np.ndarray, valid: np.ndarray, n: int, low: float | None):
    """The robust level of every block (median, or the ``low`` percentile)
    and whether the block holds enough picture."""
    h, w = small.shape
    b = max(int(math.ceil(max(h, w) / float(n))), 2)
    ny, nx = int(math.ceil(h / b)), int(math.ceil(w / b))
    pad = np.full((ny * b, nx * b), np.nan, dtype=np.float32)
    pad[:h, :w] = np.where(valid, small, np.nan)
    cells = pad.reshape(ny, b, nx, b).transpose(0, 2, 1, 3).reshape(ny, nx, b * b)
    share = np.mean(~np.isnan(cells), axis=-1)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            if low is None:
                val = np.nanmedian(cells, axis=-1)
            else:
                val = np.nanpercentile(cells, low, axis=-1)
    return val, share >= MIN_VALID, b


def measure_well(img: np.ndarray, mode: str = 'divide', valid: np.ndarray | None = None,
                 top: float | None = None) -> Evening:
    """The uneven background of a stitched well (any number of hot spots,
    rings and slopes), to divide out (``mode`` 'divide': brightfield, phase
    contrast) or to subtract above the dark level ('subtract': darkfield).
    ``valid``: where the picture is (default: not zero). ``top``: the
    camera's top value; saturated blocks are not used. Raises ValueError
    when too little of the picture can be measured."""
    a = np.asarray(img)
    if a.ndim != 2:
        raise ValueError('one plane at a time')
    if mode not in ('divide', 'subtract'):
        raise ValueError("mode must be 'divide' or 'subtract'")
    H, W = a.shape
    f = max(H, W) / float(WORK_SIDE)
    if f > 1.0:
        w, h = max(int(round(W / f)), 8), max(int(round(H / f)), 8)
    else:
        w, h = W, H
    v = (a != 0) if valid is None else np.asarray(valid, dtype=bool)
    vs = _resize(v.astype(np.float32), w, h)
    small = _resize(np.where(v, a, 0).astype(np.float32), w, h)
    ok = vs > 0.5
    small = np.where(ok, small / np.maximum(vs, 1e-6), 0.0)
    vals, enough, _b = _blocks(small, ok, BLOCKS, None if mode == 'divide' else 25.0)
    known = enough & np.isfinite(vals)
    if top:
        known &= vals < 0.98 * float(top)
    if known.sum() < 6:
        raise ValueError('too little of the picture to measure its background')
    typical = float(np.median(vals[known]))
    if mode == 'divide':
        if typical <= 0:
            raise ValueError('no light to measure')
        known &= vals >= DARK_FRAC * typical          # the well's walls
        if known.sum() < 6:
            raise ValueError('too little lit picture to measure its background')
        typical = float(np.median(vals[known]))
    surface = _fill(np.where(known, vals, 0.0), known, SMOOTH_BLOCKS).astype(np.float32)
    level = float(np.median(surface[known]))
    floor = float(np.percentile(surface[known], 5)) if mode == 'subtract' else 0.0
    centres, rings = _shape_of(surface, known, level)
    if mode == 'divide':
        spread = surface[known] / max(level, 1e-6)
        words = (f'the well evened out ({_count(centres)}'
                 + (', rings' if rings else '')
                 + f'; background {spread.min():.2f} to {spread.max():.2f} of its typical '
                   f'level divided out)')
    else:
        words = (f'the well evened out ({_count(centres)}'
                 + (', rings' if rings else '')
                 + f'; up to {float(surface[known].max() - floor):.0f} counts above the '
                   f'dark level subtracted)')
    return Evening(surface=surface, shape=(H, W), mode=mode, level=level, floor=floor,
                   centres=centres, rings=rings, words=words)


def save_evening(path: str, ev: Evening) -> None:
    """Keep a well's evening-out (a processed folder carried on uses it)."""
    with open(path, 'wb') as f:
        np.savez(f, surface=ev.surface, shape=np.array(ev.shape), mode=np.array(ev.mode),
                 level=np.array(ev.level), floor=np.array(ev.floor),
                 centres=np.array(ev.centres), rings=np.array(ev.rings),
                 words=np.array(ev.words))


def load_evening(path: str) -> Evening:
    with np.load(path, allow_pickle=False) as d:
        return Evening(surface=d['surface'].astype(np.float32),
                       shape=tuple(int(v) for v in d['shape']), mode=str(d['mode']),
                       level=float(d['level']), floor=float(d['floor']),
                       centres=int(d['centres']), rings=bool(d['rings']),
                       words=str(d['words']))


def _count(n: int) -> str:
    return 'no bright centre' if n == 0 else '1 bright centre' if n == 1 \
        else f'{n} bright centres'


def _shape_of(surface: np.ndarray, known: np.ndarray, level: float):
    """How many bright centres the background has (local maxima clearly
    over its typical level), and whether there are rings (a maximum along
    a closed band rather than at points)."""
    from scipy.ndimage import binary_fill_holes, label, maximum_filter
    s = np.where(known, surface, -np.inf)
    size = max(5, int(round(min(surface.shape) / 6.0)) | 1)
    peaks = (s == maximum_filter(s, size=size, mode='nearest')) & known & \
        (surface >= HOT_FRAC * level)
    bright = known & (surface >= HOT_FRAC * level)
    blab, nb = label(bright)
    rings = False
    for i in range(1, nb + 1):
        region = blab == i
        # A ring: a bright region whose middle (filled in) is darker.
        hole = binary_fill_holes(region) & ~region
        if hole.sum() >= 4:
            rings = True
            break
    # A centre: everything around it, at a fifth of the grid, is clearly
    # lower (a point on a ring has the ring at the same height beside it).
    h, w = surface.shape
    r = max(min(h, w) / 5.0, 2.0)
    angles = np.linspace(0.0, 2 * np.pi, 32, endpoint=False)
    n = 0
    lab, k = label(peaks)
    for i in range(1, k + 1):
        ys, xs = np.nonzero(lab == i)
        y, x = int(ys[0]), int(xs[0])
        cy = np.clip(np.round(y + r * np.sin(angles)).astype(int), 0, h - 1)
        cx = np.clip(np.round(x + r * np.cos(angles)).astype(int), 0, w - 1)
        around = surface[cy, cx][known[cy, cx]]
        if around.size and float(around.max()) < surface[y, x] - 0.05 * level:
            n += 1
    return int(n), rings


# ------------------------------------------------------------ darkfield

@dataclass
class Petals:
    """The darkfield ring light's highlights in a field (the same in every
    field), above the field's dark level, to subtract."""
    excess: np.ndarray          # at a reduced size, >= 0
    fields: int                 # how many fields it was measured from
    words: str = ''
    _full: dict = field(default_factory=dict, repr=False)

    def apply(self, img: np.ndarray) -> np.ndarray:
        """A copy of a field (any reduced level) with the petals taken out."""
        a = np.asarray(img)
        if a.ndim != 2:
            raise ValueError('one plane at a time')
        key = a.shape
        ex = self._full.get(key)
        if ex is None:
            ex = _resize(self.excess, a.shape[1], a.shape[0], area=False)
            if len(self._full) > 4:
                self._full.clear()
            self._full[key] = ex
        out = np.maximum(a.astype(np.float32) - ex, 0.0)
        return _to_dtype(out, a)


def _small(img: np.ndarray, side: int) -> np.ndarray:
    a = np.asarray(img, dtype=np.float32)
    f = max(a.shape) / float(side)
    if f > 1.0:
        return _resize(a, max(int(round(a.shape[1] / f)), 4),
                       max(int(round(a.shape[0] / f)), 4))
    return a


def _petals(pattern: np.ndarray, n: int, how: str) -> Petals:
    sm = _gauss(pattern, max(pattern.shape) / 256.0)
    floor = float(np.percentile(sm, 2.0))
    excess = np.maximum(sm - floor, 0.0).astype(np.float32)
    peak = float(excess.max())
    return Petals(excess=excess, fields=n,
                  words=f'darkfield petals subtracted ({how}; up to {peak:.0f} counts over '
                        f'the dark level)')


def petals_from_fields(fields) -> Petals:
    """The pattern every darkfield field shares, from many fields of a run
    (at least ``PETAL_FIELDS``, all of one size): each pixel's low value
    over the fields (cells are in different places in different fields),
    smoothed, above the dark level."""
    fields = [np.asarray(f) for f in fields if f is not None]
    if len(fields) < PETAL_FIELDS:
        raise ValueError(f'{len(fields)} fields: at least {PETAL_FIELDS} are needed')
    shape = fields[0].shape
    fields = [f for f in fields if f.shape == shape]
    if len(fields) < PETAL_FIELDS:
        raise ValueError('the fields are not all of one size')
    stack = np.stack([_small(f, PETAL_SIDE) for f in fields])
    pattern = np.percentile(stack, PETAL_LOW, axis=0).astype(np.float32)
    return _petals(pattern, len(fields), f'measured from {len(fields)} fields')


def petals_from_image(img: np.ndarray) -> Petals:
    """The petals of ONE darkfield field: its background under the cells
    (a grey-level opening larger than cells, smoothed)."""
    from scipy.ndimage import grey_opening
    small = _small(img, PETAL_SIDE)
    r = max(int(round(max(small.shape) / 40.0)), 3)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx * xx + yy * yy) <= r * r
    bg = grey_opening(small, footprint=disk, mode='nearest')
    return _petals(bg, 1, 'measured from the field itself')


def petals(fields) -> Petals:
    """From many fields when there are enough, else from the first."""
    fields = [f for f in fields if f is not None]
    if not fields:
        raise ValueError('no field')
    try:
        return petals_from_fields(fields)
    except ValueError:
        return petals_from_image(fields[0])
