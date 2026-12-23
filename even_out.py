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


# ------------------------------------------------- petals around a well
#
# In a well the darkfield ring light's LEDs are mirrored by the meniscus
# and the wall: a ring of highlights around the WELL's centre, one per LED,
# evenly spaced in angle (owner, 2026-12-22: "a repeating wave pattern,
# there must be some way of mathematically isolating such a pattern";
# 35 a turn in a 96-well plate at 4x). They differ from well to well and
# drift as the meniscus changes, so they are measured on each picture from
# their repetition alone:
#
#   the picture is unrolled around the well's centre (angle x radius); the
#   strongest angular frequency gives the spacing; each petal is found, all
#   are laid on one another and the MEDIAN taken: the specimen differs
#   under every petal and drops out, the shape they share stays. That
#   shape, at each petal's own brightness (per band of radii, robustly),
#   never more than the light that is there above the level between
#   petals, is subtracted. What only one petal has is left alone.

RIM_THETA = 4096            # angles of the unrolled picture
RIM_SIDE = 700              # radius in px the petals are measured at, at most
RIM_FREQS = (15, 80)        # petals a turn looked for
RIM_PEAK = 3.0              # the spacing's power over the typical power: a repetition
RIM_FOUND = 0.5             # share of the places a petal must be found at
RIM_BAND = (0.40, 0.85)     # radii (of the well's) the petals are located in
RIM_COVER = 0.4             # share of that ring that must be in the picture
RIM_BANDS = 6               # bands of radii, each with its own brightness
RIM_NEAR = 7                # petals whose median is one petal's shape (itself and its neighbours)
RIM_NEAR_MIN = 4            # of them in the picture at a place, else the shape all share


@dataclass
class RimPetals:
    """The petals of one picture of a well, to subtract (``excess`` None:
    none were found, ``words`` says why, the picture is left as it is)."""
    excess: np.ndarray | None
    count: int = 0
    words: str = ''

    def apply(self, img: np.ndarray) -> np.ndarray:
        a = np.asarray(img)
        if self.excess is None or self.excess.shape != a.shape:
            return a
        out = np.maximum(a.astype(np.float32) - self.excess, 0.0)
        out[a == 0] = 0.0               # (the empty canvas stays empty)
        return _to_dtype(out, a)


def well_petals(img: np.ndarray, centre, radius: float) -> RimPetals:
    """The repeating highlights around a well in a darkfield picture of it
    (``centre`` (x, y) and ``radius`` of the well in the picture's px; zeros
    are empty canvas). See above. Refused (``excess`` None) when too little
    of the ring is in the picture or nothing repeats clearly."""
    from scipy.ndimage import percentile_filter
    from scipy.signal import find_peaks
    a = np.asarray(img)
    if a.ndim != 2:
        raise ValueError('one plane at a time')
    h, w = a.shape
    R = float(radius)
    if not (R > 20 and math.isfinite(R)):
        return RimPetals(None, 0, 'petals: the well\'s outline is not known')
    f = max(R / float(RIM_SIDE), 1.0)             # measured on a reduced copy
    small = a.astype(np.float32)
    if f > 1.0:
        small = _resize(small, max(int(round(w / f)), 4), max(int(round(h / f)), 4))
    sh, sw = small.shape
    cx, cy, Rs = float(centre[0]) / f, float(centre[1]) / f, R / f
    nth, nr = RIM_THETA, max(int(Rs), 16)
    flags = cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR
    pol = cv2.warpPolar(small, (nr, nth), (cx, cy), nr, flags)
    val = cv2.warpPolar((small > 0).astype(np.float32), (nr, nth), (cx, cy), nr, flags) > 0.99
    b0, b1 = int(RIM_BAND[0] * nr), int(RIM_BAND[1] * nr)
    if float(val[:, b0:b1].mean()) < RIM_COVER:
        return RimPetals(None, 0, 'petals: too little of the well\'s ring is in the picture')

    # The spacing: the strongest angular frequency of the ring.
    seg = np.where(val[:, b0:b1], pol[:, b0:b1], np.nan)
    seg = np.nan_to_num(seg - np.nanmean(seg, axis=0, keepdims=True))
    lo, hi = RIM_FREQS
    # (the whole turn, and each half turn on its own: a well may show its
    # petals on one side only)
    ang = np.arange(nth) / float(nth)
    k, strength = lo, 0.0
    for mid in (None, 0.0, 0.25, 0.5, 0.75):
        win = 1.0 if mid is None else \
            np.clip(np.cos(2 * np.pi * (ang - mid)), 0, None)[:, None] ** 2
        spec = np.abs(np.fft.rfft(seg * win, axis=0)).mean(axis=1)
        kk = lo + int(np.argmax(spec[lo:hi]))
        st = float(spec[max(kk - 1, lo):kk + 2].max() / max(np.median(spec[lo:hi]), 1e-9))
        if st > strength:
            k, strength = kk, st
    if strength < RIM_PEAK:
        return RimPetals(None, 0, f'petals: nothing repeats around the well '
                                  f'(strongest spacing {strength:.1f} x the typical)')
    P = nth / float(k)

    # The light above the level between the petals.
    # (smooth, so measured on a copy reduced 8 x in angle and 4 x in radius)
    pad = int(2 * P)
    # (outside the picture: high, so that the low percentile beside the
    # picture's edge is of the picture, not of the empty canvas, which made
    # the level too low there and the edge come out in dark specks)
    full = np.where(val, pol, float(np.nanmax(np.where(val, pol, np.nan))) if val.any() else 0.0)
    wrap = np.concatenate([full[-pad:], full, full[:pad]])
    red = cv2.resize(wrap, (max(nr // 4, 4), max(wrap.shape[0] // 8, 8)),
                     interpolation=cv2.INTER_AREA)
    base = percentile_filter(red, 20, size=(int(1.5 * P / 8.0) | 1, 1))
    base = cv2.GaussianBlur(base, (0, 0), sigmaX=1, sigmaY=P / 24.0)
    base = cv2.resize(base, (nr, wrap.shape[0]), interpolation=cv2.INTER_LINEAR)[pad:-pad]
    E = np.where(val, pol - base, np.nan).astype(np.float32)

    # Where the petals are (a place hidden by the specimen: evenly between).
    s = np.nan_to_num(np.nanmean(np.where(val[:, b0:b1], E[:, b0:b1], np.nan), axis=1))
    s3 = cv2.GaussianBlur(np.concatenate([s, s, s]).reshape(-1, 1).astype(np.float32),
                          (0, 0), sigmaX=1, sigmaY=P / 8.0).ravel()
    pk, _ = find_peaks(s3, distance=0.6 * P, prominence=0.15 * float(np.std(s3)))
    pk = pk[(pk >= nth) & (pk < 2 * nth)] - nth
    if len(pk) < max(RIM_FOUND * k, 4):
        return RimPetals(None, 0, f'petals: only {len(pk)} of about {k} places show one')
    pts = [float(pk[0])]
    for p0, p1 in zip(list(pk), list(pk[1:]) + [pk[0] + nth]):
        n = max(int(round((p1 - p0) / P)), 1)
        pts += [p0 + (p1 - p0) * j / n for j in range(1, n + 1)]
    pts = np.asarray(pts, dtype=np.float64)       # (the last is the first, a turn on)
    n_pet = len(pts) - 1

    # Every interval between two petals at one length (phase), laid on one another.
    NP = max(int(round(P)), 8)
    E3 = np.concatenate([E, E, E])

    def cut(p0, p1):
        x = np.linspace(p0, p1, NP, endpoint=False) + nth
        i0 = np.floor(x).astype(int)
        fr = (x - i0)[:, None]
        return E3[i0] * (1 - fr) + E3[i0 + 1] * fr
    stack = np.stack([cut(p0, p1) for p0, p1 in zip(pts[:-1], pts[1:])])
    edges = np.linspace(0, nr, RIM_BANDS + 1).astype(int)
    mid = (edges[:-1] + edges[1:]) / 2.0
    amp = np.ones((n_pet, RIM_BANDS), dtype=np.float32)

    def amp_r(i):
        return np.interp(np.arange(nr), mid, amp[i]).astype(np.float32)
    import warnings
    T = None
    for _ in range(4):
        scaled = np.stack([stack[i] / np.maximum(amp_r(i), 0.05)[None, :]
                           for i in range(n_pet)])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')        # (radii outside the picture)
            T = np.nan_to_num(np.nanmedian(scaled, axis=0)).astype(np.float32)
        # Only what repeats: above the level between the petals at each radius.
        T = np.clip(T - np.percentile(T, 15, axis=0)[None, :], 0, None)
        T = cv2.GaussianBlur(T, (0, 0), 1.0)
        top = float(np.percentile(T, 99))
        if top <= 0:
            return RimPetals(None, 0, 'petals: no shape the petals share')
        strong = T > 0.35 * top
        for i in range(n_pet):
            for b in range(RIM_BANDS):
                sl = slice(edges[b], edges[b + 1])
                m = strong[:, sl] & np.isfinite(stack[i][:, sl])
                if int(m.sum()) >= 30:
                    # (the median ratio: specimen on a petal is an outlier)
                    amp[i, b] = float(np.clip(
                        np.median(stack[i][:, sl][m] / T[:, sl][m]), 0.0, 4.0))

    # Each petal's own shape: the median of its neighbours around the well
    # (the shape changes slowly around the turn, the well not being quite
    # on the ring light's axis; one shape for all left "hints of the
    # petals", owner, 2026-12-23). The specimen still drops out.
    scaled = np.stack([stack[i] / np.maximum(amp_r(i), 0.05)[None, :] for i in range(n_pet)])
    half = RIM_NEAR // 2
    shapes = []
    for i in range(n_pet):
        near = [(i + d) % n_pet for d in range(-half, half + 1)] if n_pet > RIM_NEAR \
            else list(range(n_pet))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            have = np.isfinite(scaled[near]).sum(axis=0)
            Ti = np.nanmedian(scaled[near], axis=0)
        ok = have >= RIM_NEAR_MIN
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            floor = np.nan_to_num(np.nanpercentile(np.where(ok, Ti, np.nan), 15, axis=0))
        # (too few neighbours in the picture there: the shape all share)
        Ti = np.where(ok, np.clip(np.nan_to_num(Ti) - floor[None, :], 0, None), T)
        shapes.append(cv2.GaussianBlur(Ti.astype(np.float32), (0, 0), 1.0))
    M = np.zeros_like(pol)
    for i, (p0, p1) in enumerate(zip(pts[:-1], pts[1:])):
        i0, i1 = int(math.ceil(p0)), int(math.ceil(p1))
        if i1 <= i0:
            continue
        ph = (np.arange(i0, i1) - p0) / (p1 - p0) * NP
        j = np.clip(np.floor(ph).astype(int), 0, NP - 1)
        fr = (ph - j)[:, None].astype(np.float32)
        Ti = shapes[i]
        M[np.arange(i0, i1) % nth] = amp_r(i)[None, :] * (Ti[j] * (1 - fr)
                                                         + Ti[(j + 1) % NP] * fr)
    M = cv2.GaussianBlur(M, (0, 0), 1.0)
    # Never more than the light that is there: nothing is made darker than
    # the level between the petals.
    # ... and no darker than the picture is between the petals at that
    # radius (the level is a low percentile: taken right down to it, a
    # place came out as a dark speck).
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        between = np.nan_to_num(np.nanmedian(np.where(M < 0.05 * max(float(M.max()), 1e-6), E, np.nan),
                                             axis=0))
    M = np.minimum(M, np.clip(np.nan_to_num(E) - np.clip(between, 0, None)[None, :], 0, None))
    ex = cv2.warpPolar(M, (sw, sh), (cx, cy), nr, flags + cv2.WARP_INVERSE_MAP)
    if f > 1.0:
        ex = _resize(ex, w, h, area=False)
    ex = np.where(a > 0, np.clip(ex, 0, None), 0).astype(np.float32)
    return RimPetals(ex, n_pet,
                     f'darkfield petals around the well subtracted ({n_pet} a turn, found '
                     f'from their repetition, {strength:.1f} x the typical; up to '
                     f'{float(ex.max()):.0f} counts)')


# ------------------------------------------ what is left of a hot spot
#
# The meniscus' bright spot in a transmitted-light field is a bright core
# with rings around it, beside the well's centre and often cut by the
# field's edge. Flattening a field from itself (Quark) takes the broad part
# out and leaves a little of the core and a darker ring beside it; stitched,
# a well's fields showed that as "a slight double shadow" (owner,
# 2026-12-22). A second pass: around the core's centre what is left
# depends on the distance from it alone, the specimen on the direction as
# well, so the MEDIAN around each circle is what is left, and is divided
# out, out to ``SPOT_REACH`` of the field, fading to nothing there.

SPOT_WINDOW = 0.12      # of the field's side: how far from where it must be it is looked for
SPOT_SHIFT = 0.09       # the spot lies this share of the way from the well's centre to the field's
SPOT_CORE = 1.25        # the core in the raw field: at least this over the field's lit level
SPOT_REACH = 0.35       # of the field's side: how far the rings are evened out
SPOT_LIMITS = (0.7, 1.4)  # no sample is changed by more


def spot_place(well_centre, shape) -> tuple[float, float]:
    """Where the hot spot must lie in a field of ``shape`` whose well's
    centre is at ``well_centre`` (x, y in the field's px, may be outside):
    beside the well's centre, a little toward the field's middle."""
    h, w = shape[:2]
    cx, cy = float(well_centre[0]), float(well_centre[1])
    return (cx + SPOT_SHIFT * (w / 2.0 - cx), cy + SPOT_SHIFT * (h / 2.0 - cy))


def hot_spot_rest(raw: np.ndarray, flat: np.ndarray, near) -> tuple[np.ndarray, str]:
    """``flat`` (the field ``raw`` after its flattening) with what is left
    of the hot spot's core and rings divided out; ``near``: where the spot
    must lie (x, y in px, ``spot_place``). Returns (field, words); the field
    is ``flat`` itself when no bright core is found there."""
    a = np.asarray(raw, dtype=np.float32)
    f = np.asarray(flat)
    if a.ndim != 2 or a.shape != f.shape or near is None:
        return f, ''
    h, w = a.shape
    side = float(max(h, w))
    k = side / 950.0
    if side < 64:
        return f, ''
    med = float(np.median(a))
    if med <= 0:
        return f, ''
    lit0 = (cv2.GaussianBlur(a, (0, 0), max(4 * k, 1)) > 0.5 * med).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(lit0, connectivity=4)
    if n <= 1:
        return f, ''
    lit = lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))   # the inside of the well
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # The compact bright core, looked for only where it must be.
    dog = cv2.GaussianBlur(a, (0, 0), 14 * k) - cv2.GaussianBlur(a, (0, 0), 45 * k)
    window = lit & (np.hypot(xx - float(near[0]), yy - float(near[1])) <= SPOT_WINDOW * side)
    if int(window.sum()) < 50:
        return f, ''
    hy, hx = np.unravel_index(int(np.argmax(np.where(window, dog, -np.inf))), dog.shape)
    level = float(np.median(a[lit]))
    core = float(cv2.GaussianBlur(a, (0, 0), 6 * k)[hy, hx]) / max(level, 1e-6)
    if core < SPOT_CORE:
        return f, ''
    r = np.hypot(xx - hx, yy - hy)
    rmax = SPOT_REACH * side
    nb = max(int(rmax / max(3 * k, 1)), 16)
    idx = np.minimum((r / rmax * nb).astype(np.int32), nb)
    fs = cv2.GaussianBlur(f.astype(np.float32), (0, 0), max(2 * k, 0.8))
    prof = np.full(nb, np.nan, dtype=np.float64)
    order = np.argsort(idx[lit], kind='stable')
    vals, bins = fs[lit][order], idx[lit][order]
    cuts = np.searchsorted(bins, np.arange(nb + 1))
    for b in range(nb):
        seg = vals[cuts[b]:cuts[b + 1]]
        if seg.size > 40:
            prof[b] = float(np.median(seg))
    ok = np.isfinite(prof)
    if int(ok.sum()) < nb // 2:
        return f, ''
    prof = np.interp(np.arange(nb), np.where(ok)[0], prof[ok])
    far = float(np.median(prof[int(0.75 * nb):]))
    if far <= 0:
        return f, ''
    prof = cv2.GaussianBlur(prof.reshape(1, -1).astype(np.float32), (0, 0), 1.5).ravel()
    before = (float(prof.min()) / far - 1.0, float(prof.max()) / far - 1.0)
    c = np.clip(far / np.maximum(prof, 1e-6), *SPOT_LIMITS)
    c = 1.0 + (c - 1.0) * np.clip((1.0 - np.arange(nb) / float(nb)) / 0.25, 0.0, 1.0)
    cmap = np.interp(r.ravel(), (np.arange(nb) + 0.5) * rmax / nb, c,
                     right=1.0).reshape(h, w).astype(np.float32)
    out = f.astype(np.float32) * cmap
    if np.issubdtype(f.dtype, np.integer):
        out = np.clip(np.rint(out), 0, np.iinfo(f.dtype).max)
    return out.astype(f.dtype), (f'what was left of the hot spot at ({hx}, {hy}) evened out '
                                 f'({100 * before[0]:+.1f} to {100 * before[1]:+.1f} % around it)')


# --------------------------------------- the light around a round well
#
# In a round well the light over a field is the meniscus' doing: a bright
# core with rings beside the well's centre, a bowl falling off toward the
# wall, in darkfield a bright disc with a dark dot at its middle. All of it
# is very nearly circular about one point; the specimen is not. Flattening
# a field "from itself" with a free-form surface (Quark) follows the
# specimen as well: a dense clump of cells came out hollow and bright
# inside, and phase contrast "lost a lot of definition" (owner,
# 2026-12-23). Here the light is ONLY what circles share: about the core
# (found close to where it must be), each ring's level is fitted robustly
# to the medians of its sectors, a level and, away from the core, one
# harmonic (the bowl is centred on the well, not on the core), so a
# specimen that covers part of a ring is an outlier and stays in the
# picture. Transmitted light is divided by it, darkfield has it
# subtracted; outside the well nothing is changed.

WELL_SECTORS = 24           # sectors of a ring whose medians are fitted
WELL_SIDE = 512             # px: the light is measured on a copy this size at most
WELL_RING = 2.0             # px (of that copy): width of the rings at the core, growing by
WELL_GROW = 0.03            # ... this share of the radius
WELL_CORE = 0.06            # of the field's side: how far from where it must be the core is looked for
WELL_DOT = 0.035            # of the side: darkfield's dot is looked for this far from brightfield's core
WELL_FINE = 0.06            # of the side: the core and its rings, kept fine out to here
WELL_HARMONIC = 0.15        # of the side: rings wider than this may lean to one side
WELL_LIMITS = (1 / 3.0, 3.0)  # a divided field changes no sample by more
WELL_INSIDE = 0.97          # of the well's radius: the light is measured and corrected inside
WELL_ZONE = (0.45, 0.75)    # of the radius: the ring whose light is the level kept


def bright_own(mode: str) -> bool:
    """Whether the meniscus' core is bright in a channel's own picture
    (transmitted light) or a dark dot (darkfield)."""
    return mode == 'divide'


@dataclass
class WellField:
    """The light over one field of a round well, to divide (``mode``
    'divide': ``field`` is the factor) or subtract ('subtract': the counts
    above the level). ``field`` None: not measured, ``words`` says why."""
    field: np.ndarray | None
    mode: str = 'divide'
    centre: tuple | None = None
    words: str = ''

    def apply(self, img: np.ndarray) -> np.ndarray:
        a = np.asarray(img)
        if self.field is None or self.field.shape != a.shape[:2]:
            return a
        f = a.astype(np.float32)
        out = f * self.field if self.mode == 'divide' else f - self.field
        out = np.maximum(out, 0.0)
        out[a == 0] = 0.0
        return _to_dtype(out, a)


def _ring_fits(a, inside, cx, cy, mode):
    """(ring radii, [level, cos, sin] per ring) of ``a`` about (cx, cy):
    each ring's sector medians fitted robustly. None: too little inside."""
    h, w = a.shape
    side = float(max(h, w))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ok = (inside & (a > 0)).ravel()
    if int(ok.sum()) < 500:
        return None
    r = np.hypot(xx - cx, yy - cy).ravel()[ok]
    th = np.arctan2(yy - cy, xx - cx).ravel()[ok]
    v = a.ravel()[ok]
    if mode == 'divide':
        v = np.log(np.maximum(v, 1.0))
    edges = [0.0]
    rmax = float(r.max())
    while edges[-1] < rmax:
        edges.append(edges[-1] + max(WELL_RING * side / WELL_SIDE, WELL_GROW * edges[-1]))
    edges = np.asarray(edges)
    nb = len(edges) - 1
    ns = WELL_SECTORS
    ri = np.clip(np.searchsorted(edges, r, side='right') - 1, 0, nb - 1)
    si = np.minimum(((th + math.pi) / (2 * math.pi) * ns).astype(int), ns - 1)
    cell = ri * ns + si
    order = np.lexsort((v, cell))
    cv, vv = cell[order], v[order]
    cuts = np.searchsorted(cv, np.arange(nb * ns + 1))
    cnt = np.diff(cuts)
    med = np.full(nb * ns, np.nan)
    has = cnt >= 8
    med[has] = vv[(cuts[:-1] + cnt // 2)[has]]
    med, cnt = med.reshape(nb, ns), cnt.reshape(nb, ns)
    # (rings too small for sectors: the whole ring's median)
    o2 = np.lexsort((v, ri))
    rv, r2 = v[o2], ri[o2]
    c2 = np.searchsorted(r2, np.arange(nb + 1))
    ang = (np.arange(ns) + 0.5) / ns * 2 * math.pi - math.pi
    rc = 0.5 * (edges[:-1] + edges[1:])
    P = np.full((nb, 3), np.nan)
    for b in range(nb):
        m = np.isfinite(med[b])
        if int(m.sum()) < ns // 3:
            if c2[b + 1] - c2[b] >= 6:
                P[b] = (float(rv[(c2[b] + c2[b + 1]) // 2]), 0.0, 0.0)
            continue
        y, wgt = med[b][m], np.sqrt(cnt[b][m].astype(np.float64))
        lean = rc[b] > WELL_HARMONIC * side
        A = np.stack([np.ones(int(m.sum())), np.cos(ang[m]), np.sin(ang[m])], 1) if lean \
            else np.ones((int(m.sum()), 1))
        ww, p = wgt.copy(), None
        for _ in range(8):
            p = np.linalg.lstsq(A * ww[:, None], y * ww, rcond=None)[0]
            res = y - A @ p
            s = 1.4826 * float(np.median(np.abs(res))) + 1e-6
            ww = wgt * np.clip(1 - (res / (4.0 * s)) ** 2, 0, None) ** 2
            if float(ww.sum()) <= 0:
                break
        P[b] = 0.0
        P[b, :len(p)] = p
    good = np.isfinite(P[:, 0])
    if int(good.sum()) < 4:
        return None
    for j in range(3):
        P[:, j] = np.interp(np.arange(nb), np.where(good)[0], P[good, j])

    def smooth(x, s):
        return cv2.GaussianBlur(x.reshape(1, -1).astype(np.float32), (0, 0), s).ravel()
    fine, broad = smooth(P[:, 0], 0.8), smooth(P[:, 0], 3.0)
    mix = np.clip((rc - WELL_FINE * side) / (WELL_FINE * side), 0, 1)
    P[:, 0] = fine * (1 - mix) + broad * mix
    ramp = np.clip((rc - WELL_HARMONIC * side) / (0.10 * side), 0, 1)
    P[:, 1] = smooth(P[:, 1], 8.0) * ramp
    P[:, 2] = smooth(P[:, 2], 8.0) * ramp
    return rc, P


def well_field(img: np.ndarray, well_centre, radius: float, near=None,
               mode: str = 'divide', guide: np.ndarray | None = None) -> WellField:
    """The light over a field of a round well (see above). ``well_centre``
    (x, y) and ``radius`` of the well in the field's px (the centre may lie
    outside the field); ``near``: where the meniscus' core must be
    (``spot_place``; None: at the well's centre); ``mode`` 'divide'
    (transmitted light) or 'subtract' (darkfield). ``guide``: the
    brightfield image of the same field: the core is located in IT (the
    meniscus' axis is one point for every channel, and brightfield shows
    it most clearly: owner's idea, 2026-12-23, "use the brightfield image
    as a template")."""

    if mode not in ('divide', 'subtract'):
        raise ValueError("mode must be 'divide' or 'subtract'")
    a0 = np.asarray(img)
    if a0.ndim != 2:
        raise ValueError('one plane at a time')
    H, W = a0.shape
    R = float(radius)
    if not (R > 20 and math.isfinite(R)) or max(H, W) < 64:
        return WellField(None, mode, None, 'the well\'s outline is not known')
    f = max(max(H, W) / float(WELL_SIDE), 1.0)
    a = a0.astype(np.float32)
    if f > 1.0:
        a = _resize(a, max(int(round(W / f)), 4), max(int(round(H / f)), 4))
    h, w = a.shape
    side = float(max(h, w))
    k = side / WELL_SIDE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wx, wy, Rs = float(well_centre[0]) / f, float(well_centre[1]) / f, R / f
    inside = np.hypot(xx - wx, yy - wy) < WELL_INSIDE * Rs
    if float(inside.mean()) < 0.1:
        return WellField(None, mode, None, 'too little of the well is in the field')
    c = (float(near[0]) / f, float(near[1]) / f) if near is not None else (wx, wy)
    # The core itself, close to where it must be: bright in transmitted
    # light, a dark dot in darkfield.
    look, bright = a, mode == 'divide'
    if guide is not None and np.asarray(guide).shape == a0.shape:
        look, bright = np.asarray(guide).astype(np.float32), True
        if f > 1.0:
            look = _resize(look, w, h)
    if bright:
        g = cv2.GaussianBlur(look, (0, 0), 7 * k) - cv2.GaussianBlur(look, (0, 0), 22 * k)
    else:
        g = cv2.GaussianBlur(look, (0, 0), 12 * k) - cv2.GaussianBlur(look, (0, 0), 3 * k)
    win = inside & (np.hypot(xx - c[0], yy - c[1]) <= WELL_CORE * side)
    found = False
    if int(win.sum()) > 20:
        j = int(np.argmax(np.where(win, g, -np.inf)))
        gi = g[inside]
        if float(g.ravel()[j]) > 3.0 * 1.4826 * float(np.median(np.abs(gi - np.median(gi)))):
            c, found = (float(j % w), float(j // w)), True
    if look is not a and not bright_own(mode) and found:
        # Darkfield led by brightfield: the dark dot is the same axis seen
        # in darkfield, but lay up to 10 px beside brightfield's core, and
        # taken out about that the dot stayed (seen in the first 30 - 40
        # timepoints of the 18 Dec run). The dot itself is looked for, only
        # in a small window about brightfield's core.
        g2 = cv2.GaussianBlur(a, (0, 0), 12 * k) - cv2.GaussianBlur(a, (0, 0), 3 * k)
        win2 = inside & (np.hypot(xx - c[0], yy - c[1]) <= WELL_DOT * side)
        if int(win2.sum()) > 10:
            j2 = int(np.argmax(np.where(win2, g2, -np.inf)))
            gi2 = g2[inside]
            if float(g2.ravel()[j2]) > 3.0 * 1.4826 * float(np.median(np.abs(gi2 - np.median(gi2)))):
                c = (float(j2 % w), float(j2 // w))
    # Twice: about the core (its rings are fine), then, on what that
    # leaves, about the well's centre (the bowl's edge is a circle about
    # the well, a little beside the core: about the core alone it left a
    # pale oval band where a well's fields meet).
    YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = c[0] * f, c[1] * f
    L = np.zeros((H, W), np.float32)
    work = a
    for n, (px, py) in enumerate(((c[0], c[1]), (wx, wy))):
        if n and math.hypot(px - c[0], py - c[1]) < 0.02 * side:
            break
        fit = _ring_fits(work, inside, px, py, mode)
        if fit is None:
            if n:
                break
            return WellField(None, mode, None, 'too little of the well is in the field')
        rc, P = fit
        r = (np.hypot(XX - px * f, YY - py * f) / f).ravel()
        th = np.arctan2(YY - py * f, XX - px * f).ravel()
        part = (np.interp(r, rc, P[:, 0]) + np.interp(r, rc, P[:, 1]) * np.cos(th)
                + np.interp(r, rc, P[:, 2]) * np.sin(th)).reshape(H, W).astype(np.float32)
        if n:
            part -= float(np.median(part[::4, ::4]))     # (what it adds to the first)
        L += part
        if not n:
            small = _resize(part, w, h) if f > 1.0 else part
            lvl = float(np.median(small[inside]))
            work = np.where(a > 0, a * np.exp(lvl - small) if mode == 'divide'
                            else np.maximum(a - (small - lvl), 1e-3), 0).astype(np.float32)
    rw = np.hypot(XX - float(well_centre[0]), YY - float(well_centre[1]))
    ins = rw < WELL_INSIDE * R
    fade = np.clip((WELL_INSIDE * R - rw) / (0.03 * R) + 1.0, 0.0, 1.0)
    where = f'about ({cx:.0f}, {cy:.0f})' + ('' if found else ', where the core must be')
    # The level everything is brought to: the light in a ring half way out
    # in the well, which every field of the well sees its part of (so a
    # well's fields come out at one level; each field's own median left a
    # step between them).
    zone = (rw > WELL_ZONE[0] * R) & (rw < WELL_ZONE[1] * R)
    if int(zone.sum()) < 0.02 * zone.size:
        zone = ins
    if mode == 'divide':
        ref = float(np.median(L[zone]))
        fac = np.clip(np.exp(ref - L), *WELL_LIMITS)
        fac = (1.0 + (fac - 1.0) * fade).astype(np.float32)
        # The field keeps the level it was taken at (its median inside the
        # well): brightness still means what was acquired, and the level
        # cannot flicker from one timepoint to the next (the light measured
        # in a ring did, by 1 % and at times 5 %); a well's fields are then
        # matched by one factor each when stitched.
        st = max(int(max(H, W) // 512), 1)
        ra = a0[::st, ::st].astype(np.float32)
        m = ins[::st, ::st] & (ra > 0)
        if int(m.sum()) > 100:
            was, now = float(np.median(ra[m])), float(np.median((ra * fac[::st, ::st])[m]))
            if was > 0 and now > 0:
                fac = (1.0 + (fac * (was / now) - 1.0) * fade).astype(np.float32)
        return WellField(fac, mode, (cx, cy),
                         f'the light around the well divided out {where} '
                         f'(x {float(fac[ins].min()):.2f} to x {float(fac[ins].max()):.2f})')
    ref = float(np.median(L[zone]))
    ex = ((L - ref) * fade).astype(np.float32)
    return WellField(ex, mode, (cx, cy),
                     f'the light around the well subtracted {where} '
                     f'({float(ex[ins].min()):+.0f} to {float(ex[ins].max()):+.0f} counts)')


# ------------------------------------ what every well shares at a place
#
# After each field's own light is taken out (``well_field``), what is left
# of the light is nearly the same in EVERY well at the same tile place:
# rings where the bowl ends, the dark band inside the wall, mottling of the
# illumination (18 Dec 2026 run: two halves of the 18 wells agreed with
# r = 0.8 - 0.99, at +-8 % in phase contrast; the pattern at timepoint 1
# and at timepoint 25 agreed with r = 0.96 - 0.99). The specimen differs
# from well to well. So the MEDIAN over the wells, each field laid on the
# others by its well's centre, is that light and holds no specimen; it is
# divided out (transmitted light) or subtracted (darkfield, fluorescence).
# Darkfield's petals sit at slightly different places in each well: the
# pattern is smoothed beyond them, or it would leave their ghosts.

SHARED_MIN = 8              # wells needed
SHARED_LIMITS = (0.4, 2.5)  # a divided pattern changes no sample by more
SHARED_SMOOTH = {'divide': 3.0, 'subtract': 10.0, 'darkfield': 20.0}  # px of a 950 px field


def shared_pattern(fields, mode: str = 'divide', sigma: float = 3.0) -> np.ndarray | None:
    """What the fields share: their median, pixel by pixel. ``fields``:
    planes of one size laid on one another, nan where a field holds
    nothing; for 'divide' each divided by its own level (about 1), for
    'subtract' its level taken off (about 0). Smoothed by ``sigma`` px
    among the pixels that hold something; neutral (1 or 0) where under
    half the fields do. None for fewer than ``SHARED_MIN`` fields."""
    fields = [np.asarray(f, dtype=np.float32) for f in fields]
    if len(fields) < SHARED_MIN:
        return None
    import warnings
    stack = np.stack(fields)
    have = np.isfinite(stack).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        med = np.nanmedian(stack, axis=0)
    neutral = 1.0 if mode == 'divide' else 0.0
    ok = np.isfinite(med) & (have >= max(len(fields) // 2, SHARED_MIN // 2))
    dev = np.where(ok, med - neutral, 0.0).astype(np.float32)
    if sigma and sigma > 0:
        num = cv2.GaussianBlur(dev, (0, 0), float(sigma))
        den = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), float(sigma))
        dev = np.where(ok & (den > 0.2), num / np.maximum(den, 1e-6), 0.0)
    out = (neutral + dev).astype(np.float32)
    if mode == 'divide':
        out = np.clip(out, *SHARED_LIMITS)
    return out


def apply_shared(img: np.ndarray, pattern: np.ndarray, mode: str = 'divide') -> np.ndarray:
    """``img`` with the shared ``pattern`` (of its size, laid on it) divided
    out or subtracted; empty canvas stays empty; in ``img``'s type."""
    a = np.asarray(img)
    if pattern is None or pattern.shape != a.shape[:2]:
        return a
    f = a.astype(np.float32)
    out = f / np.clip(pattern, *SHARED_LIMITS) if mode == 'divide' else f - pattern
    out = np.maximum(out, 0.0)
    out[a == 0] = 0.0
    return _to_dtype(out, a)
