"""Shading models fitted to one image, for the shading corrector window and
for correcting folders of images afterwards.

A model describes the smooth brightness of the field (the illumination)
and gives a gain map with mean 1; the image divided by it is the corrected
image. Models:

- 'auto':     Quark measures the field from itself (``flatten_field``, the
              meniscus bright spot and rings, a lamp hot spot, the well
              wall's shadow; transmitted light).
- 'linear':   a plane, a + b x + c y (a brightness gradient across the field).
- 'curved':   a second-order surface (a gradient that bends).
- 'circular': brightness falling off (or rising) with the distance from a
              centre: a + b r^2 + c r^4, the centre found by the fit or
              given by the first mark (vignetting, a meniscus).
- 'smooth':   a smooth surface through the points it is fitted to (a thin
              plate spline): any shape, best fitted to marks.

What a model is fitted to: the whole image (the background found
automatically: block medians, with what does not fit the model left out
step by step, so cells and debris do not count) or marks (points the user
put on empty background, each the median of a small patch around it).

Coordinates: marks are fractions of the image, x to the right and y down.
No hardware and no UI in here.
"""

from __future__ import annotations

import json
import os
import shutil

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None

MODELS = ('auto', 'linear', 'curved', 'circular', 'smooth')
LABELS = {'auto': 'Automatic (Quark, from the field)',
          'linear': 'Linear (gradient)',
          'curved': 'Linear, curved (2nd order)',
          'circular': 'Circular (centre, vignette, meniscus)',
          'smooth': 'Smooth surface (any shape)',
          'overlap': 'From overlapping fields (tile scan)'}
MIN_MARKS = {'linear': 3, 'curved': 6, 'circular': 4, 'smooth': 3, 'auto': 0}
WORK_SIDE = 512             # models are fitted to a reduced copy this size
MARK_RADIUS = 0.02          # a mark's patch, as a part of the longer side
OUT_DIR = 'shading_models'


class FitError(ValueError):
    pass


# ------------------------------------------------------------- samples

def reduce(img: np.ndarray, side: int = WORK_SIDE) -> np.ndarray:
    """A 2-D float32 copy reduced by whole factors (block means) to at most
    about ``side`` pixels a side."""
    f = np.asarray(img, dtype=np.float32)
    if f.ndim == 3:
        f = f.mean(axis=2)
    k = max(int(np.ceil(max(f.shape) / float(side))), 1)
    if k > 1:
        h, w = (f.shape[0] // k) * k, (f.shape[1] // k) * k
        f = f[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))
    return f


def _uv(fx, fy, shape):
    """Fractions of the image -> coordinates centred on it, scaled by half
    the longer side (circles stay circles)."""
    h, w = shape
    s = max(h, w) / 2.0
    return ((np.asarray(fx, dtype=np.float64) - 0.5) * w / s,
            (np.asarray(fy, dtype=np.float64) - 0.5) * h / s)


def samples_from_image(img: np.ndarray, grid: int = 24):
    """(fx, fy, value): the median of each block of a ``grid`` x ``grid``
    division of the image (the background where the image is mostly
    background)."""
    f = np.asarray(img, dtype=np.float32)
    h, w = f.shape[:2]
    gy, gx = max(min(grid, h), 1), max(min(grid, w), 1)
    ys = np.linspace(0, h, gy + 1).astype(int)
    xs = np.linspace(0, w, gx + 1).astype(int)
    fx, fy, val = [], [], []
    for j in range(gy):
        for i in range(gx):
            block = f[ys[j]:ys[j + 1], xs[i]:xs[i + 1]]
            if block.size:
                fx.append((xs[i] + xs[i + 1]) / 2.0 / w)
                fy.append((ys[j] + ys[j + 1]) / 2.0 / h)
                val.append(float(np.median(block)))
    return np.array(fx), np.array(fy), np.array(val)


def samples_from_marks(img: np.ndarray, marks, radius: float = MARK_RADIUS):
    """(fx, fy, value): the median of a small patch around each mark."""
    f = np.asarray(img, dtype=np.float32)
    h, w = f.shape[:2]
    r = max(int(round(radius * max(h, w))), 2)
    fx, fy, val = [], [], []
    for mx, my in marks:
        cx, cy = int(round(mx * w)), int(round(my * h))
        patch = f[max(cy - r, 0):cy + r + 1, max(cx - r, 0):cx + r + 1]
        if patch.size:
            fx.append(float(mx))
            fy.append(float(my))
            val.append(float(np.median(patch)))
    return np.array(fx), np.array(fy), np.array(val)


# ---------------------------------------------------------------- fits

def _columns(kind, u, v, centre=(0.0, 0.0)):
    if kind == 'linear':
        return np.stack([np.ones_like(u), u, v], axis=1)
    if kind == 'curved':
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)
    if kind == 'circular':
        r2 = (u - centre[0]) ** 2 + (v - centre[1]) ** 2
        return np.stack([np.ones_like(u), r2, r2 * r2], axis=1)
    raise FitError(f'no model {kind!r}')


def _robust_lstsq(A, y, robust: bool, rounds: int = 5):
    keep = np.ones(len(y), dtype=bool)
    coef = None
    for _ in range(rounds if robust else 1):
        if keep.sum() < A.shape[1]:
            break
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        if not robust:
            break
        resid = y - A @ coef
        med = np.median(resid[keep])
        mad = 1.4826 * np.median(np.abs(resid[keep] - med))
        if mad <= 0:
            break
        new = np.abs(resid - med) <= 2.5 * mad
        if new.sum() < A.shape[1] or np.array_equal(new, keep):
            break
        keep = new
    if coef is None:
        raise FitError('too few points to fit')
    return coef, keep


def _tps_kernel(r2):
    with np.errstate(divide='ignore', invalid='ignore'):
        k = 0.5 * r2 * np.log(r2)
    return np.where(r2 > 0, k, 0.0)


def fit(kind: str, fx, fy, val, shape, robust: bool = True,
        centre=None, smoothing: float = 0.02) -> dict:
    """The model ``kind`` fitted to samples (fractions of an image of
    ``shape`` and their brightness). ``centre`` (fractions) fixes the
    centre of a circular model; else it is found."""
    fx, fy, val = (np.asarray(a, dtype=np.float64) for a in (fx, fy, val))
    need = MIN_MARKS.get(kind, 3)
    if len(val) < max(need, 1):
        raise FitError(f'the {LABELS.get(kind, kind)} model needs at least '
                       f'{need} points, {len(val)} given')
    u, v = _uv(fx, fy, shape)
    if kind in ('linear', 'curved'):
        coef, keep = _robust_lstsq(_columns(kind, u, v), val, robust)
        return {'kind': kind, 'coef': coef.tolist(), 'used': int(keep.sum()),
                'of': len(val)}
    if kind == 'circular':
        if centre is None:
            # First an isotropic bowl a + b (u^2 + v^2) + d u + e v: its
            # lowest or highest point is the centre.
            A = np.stack([np.ones_like(u), u, v, u * u + v * v], axis=1)
            c1, keep = _robust_lstsq(A, val, robust)
            if abs(c1[3]) > 1e-12:
                cu, cv = -c1[1] / (2 * c1[3]), -c1[2] / (2 * c1[3])
            else:
                cu = cv = 0.0
            cu, cv = float(np.clip(cu, -1.5, 1.5)), float(np.clip(cv, -1.5, 1.5))
        else:
            cu, cv = (float(a) for a in _uv(centre[0], centre[1], shape))
        coef, keep = _robust_lstsq(_columns('circular', u, v, (cu, cv)), val,
                                   robust)
        return {'kind': 'circular', 'coef': coef.tolist(), 'centre_uv': [cu, cv],
                'used': int(keep.sum()), 'of': len(val)}
    if kind == 'smooth':
        # Thin plate spline with a little smoothing (relative to the
        # spread of the values), through at most 600 points.
        if len(val) > 600:
            pick = np.linspace(0, len(val) - 1, 600).astype(int)
            u, v, val = u[pick], v[pick], val[pick]
        n = len(val)
        d2 = (u[:, None] - u[None, :]) ** 2 + (v[:, None] - v[None, :]) ** 2
        K = _tps_kernel(d2)
        lam = float(smoothing) * n
        P = np.stack([np.ones(n), u, v], axis=1)
        M = np.zeros((n + 3, n + 3))
        M[:n, :n] = K + lam * np.eye(n)
        M[:n, n:] = P
        M[n:, :n] = P.T
        rhs = np.concatenate([val, np.zeros(3)])
        try:
            sol = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
        return {'kind': 'smooth', 'u': u.tolist(), 'v': v.tolist(),
                'w': sol[:n].tolist(), 'a': sol[n:].tolist(), 'used': n, 'of': n}
    raise FitError(f'no model {kind!r}')


def surface(model: dict, shape, side: int = 256) -> np.ndarray:
    """The model's brightness over an image of ``shape`` (float32)."""
    h, w = shape
    if model['kind'] == 'auto':
        g = np.asarray(model['gain'], dtype=np.float32)
        return _resize(g, (h, w))
    k = max(int(np.ceil(max(h, w) / float(side))), 1)
    sh, sw = max(h // k, 2), max(w // k, 2)
    fy, fx = np.mgrid[0:sh, 0:sw]
    fx = (fx + 0.5) / sw
    fy = (fy + 0.5) / sh
    u, v = _uv(fx.ravel(), fy.ravel(), (h, w))
    kind = model['kind']
    if kind in ('linear', 'curved'):
        s = _columns(kind, u, v) @ np.asarray(model['coef'])
    elif kind == 'circular':
        s = _columns('circular', u, v, model['centre_uv']) @ np.asarray(model['coef'])
    elif kind == 'overlap':
        s = np.exp(_poly(u, v, _monomials(int(model['degree'])),
                         model['coef']))
    elif kind == 'smooth':
        cu, cv = np.asarray(model['u']), np.asarray(model['v'])
        s = np.zeros(len(u))
        for i0 in range(0, len(u), 4096):     # in parts: memory
            uu, vv = u[i0:i0 + 4096], v[i0:i0 + 4096]
            d2 = (uu[:, None] - cu[None, :]) ** 2 + (vv[:, None] - cv[None, :]) ** 2
            a = model['a']
            s[i0:i0 + 4096] = _tps_kernel(d2) @ np.asarray(model['w']) \
                + a[0] + a[1] * uu + a[2] * vv
    else:
        raise FitError(f'no model {kind!r}')
    return _resize(s.reshape(sh, sw).astype(np.float32), (h, w))


def _resize(g, shape):
    h, w = shape
    if g.shape == (h, w):
        return g
    if cv2 is not None:
        return cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
    ys = (np.arange(h) * g.shape[0] / h).astype(int)
    xs = (np.arange(w) * g.shape[1] / w).astype(int)
    return g[ys][:, xs]


def gain(model: dict, shape) -> np.ndarray:
    """The gain map (mean 1) of a model over an image of ``shape``."""
    s = surface(model, shape)
    m = float(np.mean(s))
    if not np.isfinite(m) or m <= 0:
        raise FitError('the fitted brightness is not positive')
    g = s / m
    return np.clip(np.where(np.isfinite(g), g, 1.0), 0.05, 20.0).astype(np.float32)


def _monomials(degree: int):
    return [(i, j) for n in range(1, degree + 1) for i in range(n + 1)
            for j in [n - i]]


def _poly(u, v, terms, coef):
    out = np.zeros_like(u, dtype=np.float64)
    for (i, j), c in zip(terms, coef):
        out += c * (u ** i) * (v ** j)
    return out


def _overlap_score(a, b, dx: int, dy: int, min_share: float = 0.08):
    """Correlation of what tiles a and b show where they overlap, when what
    is at q in a is at q + (dx, dy) in b; None for too little overlap."""
    h, w = a.shape
    x0, x1 = max(0, -dx), min(w, w - dx)
    y0, y1 = max(0, -dy), min(h, h - dy)
    if x1 - x0 < 8 or y1 - y0 < 8 or (x1 - x0) * (y1 - y0) < min_share * h * w:
        return None
    pa = a[y0:y1, x0:x1]
    pb = b[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    pa = pa - pa.mean()
    pb = pb - pb.mean()
    den = float(np.sqrt((pa * pa).sum() * (pb * pb).sum()))
    return float((pa * pb).sum() / den) if den > 0 else None


def pair_shift(tile_a, tile_b, predicted=None, min_score: float = 0.5):
    """(dx, dy, score): what is at q in ``tile_a`` is at q + (dx, dy) in
    ``tile_b``, or None when they do not overlap recognisably. Phase
    correlation gives the shift only up to whole image sizes (a shift of
    more than half a field reads as one the other way), so every candidate
    is checked by how well the overlap matches; ``predicted`` (from the
    stage moves) decides between candidates that match equally."""
    if cv2 is None:
        return None
    a, b = reduce(tile_a), reduce(tile_b)
    k = max(np.asarray(tile_a).shape) / max(a.shape)
    # Detail only: the shading itself must not decide the match.
    a = a - cv2.GaussianBlur(a, (0, 0), 8)
    b = b - cv2.GaussianBlur(b, (0, 0), 8)
    h, w = a.shape
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (sx, sy), _ = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), win)
    best = None
    for ox in (-w, 0, w):
        for oy in (-h, 0, h):
            dx, dy = int(round(sx + ox)), int(round(sy + oy))
            sc = _overlap_score(a, b, dx, dy)
            if sc is None:
                continue
            near = 0.0 if predicted is None else -np.hypot(
                dx * k - predicted[0], dy * k - predicted[1]) / (w * k)
            key = (round(sc, 2), near)
            if best is None or key > best[0]:
                best = (key, dx, dy, sc)
    if best is None or best[3] < min_score:
        return None
    _, dx, dy, sc = best
    return dx * k, dy * k, sc


def from_overlaps(tiles, shifts: dict, degree: int = 4, block: int = 8,
                  min_pairs: int = 2) -> dict:
    """The shading measured from fields that overlap: where one place of
    the sample is seen in two fields, at two places in the field, the
    ratio of its brightness in the two is the ratio of the light at those
    two places. With many such pairs the light over the whole field is
    found (as a smooth surface, log of a polynomial of ``degree``), for
    any colour and any sample, no empty field needed.

    ``tiles``: 2-D images of the same size. ``shifts``: {(i, j): (dx, dy)}
    pixels: what is at q in tile i is at q + (dx, dy) in tile j (as
    ``acquisition.measure_image_shift(tile_i, tile_j)`` gives it)."""
    if cv2 is None:
        raise FitError('needs opencv')
    if len(shifts) < min_pairs:
        raise FitError(f'needs at least {min_pairs} overlapping pairs of '
                       f'fields, {len(shifts)} given')
    first = np.asarray(tiles[0])
    k = max(int(np.ceil(max(first.shape) / float(WORK_SIDE))), 1)
    small = [reduce(t) for t in tiles]
    h, w = small[0].shape
    terms = _monomials(degree)
    rows, rhs, weights = [], [], []
    ys, xs = np.mgrid[0:h // block, 0:w // block]
    cx = (xs + 0.5) * block
    cy = (ys + 0.5) * block
    pairs_used = 0
    for (i, j), (dx, dy) in shifts.items():
        dx, dy = dx / k, dy / k
        # Tile j moved back by the shift: aligned with tile i.
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        aligned = cv2.warpAffine(small[j], M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        a = small[i][:h // block * block, :w // block * block]
        b = aligned[:h // block * block, :w // block * block]
        ma = a.reshape(h // block, block, w // block, block).mean(axis=(1, 3))
        mb = b.reshape(h // block, block, w // block, block).min(axis=(1, 3))
        inside = mb >= 0       # every pixel of the block is inside tile j
        mb = b.reshape(h // block, block, w // block, block).mean(axis=(1, 3))
        ok = inside & (ma > 0) & (mb > 0)
        if ok.sum() < 20:
            continue
        lo = np.minimum(ma, mb)
        ok &= lo >= np.percentile(lo[ok], 50)    # where there is signal
        qx, qy = cx[ok], cy[ok]
        u0, v0 = _uv(qx / w, qy / h, (h, w))
        u1, v1 = _uv((qx + dx) / w, (qy + dy) / h, (h, w))
        cols = np.stack([(u0 ** p) * (v0 ** q) - (u1 ** p) * (v1 ** q)
                         for p, q in terms], axis=1)
        rows.append(cols)
        rhs.append(np.log(ma[ok]) - np.log(mb[ok]))
        weights.append(np.sqrt(lo[ok]))
        pairs_used += 1
    if pairs_used < min_pairs:
        raise FitError('the fields do not overlap enough, or there is too '
                       'little in them to compare')
    A = np.concatenate(rows)
    y = np.concatenate(rhs)
    wt = np.concatenate(weights)
    wt = wt / wt.mean()
    try:
        from scipy.optimize import least_squares
        Aw = A * wt[:, None]
        fit_ = least_squares(lambda c: Aw @ c - wt * y, np.zeros(len(terms)),
                             jac=lambda c: Aw, loss='soft_l1', f_scale=0.02)
        coef = fit_.x
        resid = A @ coef - y
    except ImportError:
        coef, _ = _robust_lstsq(A * wt[:, None], y * wt, True)
        resid = A @ coef - y
    return {'kind': 'overlap', 'degree': degree, 'coef': coef.tolist(),
            'pairs': pairs_used, 'points': int(len(y)),
            'residual': float(np.median(np.abs(resid))),
            'source': f'{len(tiles)} overlapping fields ({pairs_used} pairs)',
            'used': int(len(y)), 'of': int(len(y))}


GAIN_PLAUSIBLE = (0.33, 3.0)    # the light over a field varies less than this
LIT_SHARE = 0.3                 # a tile counts when it is this bright, of the brightest


def implausible(g) -> str:
    """Why a gain map cannot be the light over the field ('' when it can):
    judged on block means, so single pixels do not count."""
    g = np.asarray(g, dtype=np.float32)
    if g.ndim != 2 or not np.all(np.isfinite(g)):
        return 'not a map'
    b = max(min(g.shape) // 16, 1)
    h, w = (g.shape[0] // b) * b, (g.shape[1] // b) * b
    blocks = g[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3))
    blocks = blocks / float(blocks.mean())
    lo, hi = float(blocks.min()), float(blocks.max())
    if lo < GAIN_PLAUSIBLE[0] or hi > GAIN_PLAUSIBLE[1]:
        return (f'it would make the light vary {lo:.2f} to {hi:.1f} times '
                f'the mean over the field')
    return ''


def lit_tiles(tiles) -> list[int]:
    """The tiles with light in them: at least ``LIT_SHARE`` as bright
    (median) as the brightest. A tile outside the sample (beside a well,
    under its wall) says nothing about the illumination."""
    med = [float(np.median(reduce(t))) for t in tiles]
    top = max(med) if med else 0.0
    if top <= 0:
        return []
    return [i for i, m in enumerate(med) if m >= LIT_SHARE * top]


def from_tiles(tiles, predicted_shifts=None, quark_flat_field=None, guess: bool = True):
    """The shading of a set of fields taken with the same light, measured
    from the fields themselves: (gain at a reduced size, how in words).
    Only tiles with light in them are used, and a result that cannot be
    the light over a field (``implausible``) is not accepted.

    Tried in this order: Quark's ``flat_field_from_tiles`` (the pattern
    four or more fields share; ``quark_flat_field`` is that function), the
    overlaps of neighbouring fields (``predicted_shifts``: {(i, j): (dx,
    dy)} expected from the stage, see ``pair_shift``), and last the mean
    of a second-order surface fitted to each lit field's own background
    (``guess``; that one is a guess, not a measurement: the processed files
    and videos of a run never use it, owner's rule 2026-12-22, output must
    show what was acquired). Raises FitError when none of them gives a
    plausible map."""
    why = []
    lit = lit_tiles(tiles)
    if not lit:
        raise FitError('there is no light in these images')
    used = [tiles[i] for i in lit]
    of = (f'{len(used)} of {len(tiles)} tiles (the others are dark)'
          if len(used) < len(tiles) else f'{len(used)} tiles')
    small_shape = reduce(tiles[0]).shape
    if quark_flat_field is not None and len(used) >= 4:
        try:
            g, info = quark_flat_field(
                [np.clip(np.asarray(t), 0, 65535).astype(np.uint16) for t in used])
            g = _resize(np.asarray(g, dtype=np.float32), small_shape)
            bad = implausible(g)
            if bad:
                raise FitError(bad)
            how = f'Quark, the pattern {of} share'
            if info.get('split_half_rms') is not None:
                how += f" (known to {100.0 * float(info['split_half_rms']):.1f} %)"
            return (g / float(g.mean())).astype(np.float32), how
        except Exception as e:
            why.append(f'Quark: {e}')
    if predicted_shifts and len(used) >= 2:
        try:
            place = {i: n for n, i in enumerate(lit)}
            shifts = {}
            for (i, j), pred in predicted_shifts.items():
                if i in place and j in place:
                    got = pair_shift(tiles[i], tiles[j], pred)
                    if got is not None:
                        shifts[(place[i], place[j])] = got[:2]
            model = from_overlaps(used, shifts)
            g = gain(model, small_shape)
            bad = implausible(g)
            if bad:
                raise FitError(bad)
            return g, f"the overlaps of {of} ({model['pairs']} pairs)"
        except Exception as e:
            why.append(f'overlaps: {e}')
    if not guess:
        raise FitError('no shading could be measured from these images, so they '
                       'are left as acquired' + (' (' + '; '.join(why) + ')' if why else ''))
    surfaces = []
    for t in used:
        try:
            g = gain(model_for(t, 'curved'), small_shape)
            if not implausible(g):
                surfaces.append(g)
        except Exception:
            pass
    if not surfaces:
        raise FitError('no plausible shading could be measured from these '
                       'images' + (' (' + '; '.join(why) + ')' if why else ''))
    g = np.mean(surfaces, axis=0)
    return (g / float(g.mean())).astype(np.float32), (
        f'a curved surface fitted to the background of {len(surfaces)} lit '
        f'image(s)' + (f" ({'; '.join(why)})" if why else ''))


def model_for(img: np.ndarray, kind: str, marks=None, robust: bool = True,
              centre_from_first_mark: bool = False, flatten=None) -> dict:
    """The model ``kind`` for one image: fitted to ``marks`` (fractions)
    when there are any, else to the whole image's background. 'auto'
    needs Quark's ``flatten`` (image -> corrected, info)."""
    small = reduce(img)
    if kind == 'auto':
        if flatten is None:
            import quark_stitch
            flatten = quark_stitch.flatten_field
        before = np.clip(small, 0, 65535).astype(np.uint16)
        fixed, info = flatten(before)
        after = np.maximum(fixed.astype(np.float32), 1.0)
        g = np.where(before > 0, before / after, np.nan)
        ok = np.isfinite(g) & (g > 0)
        g = np.where(ok, g, np.median(g[ok]) if ok.any() else 1.0).astype(np.float32)
        if cv2 is not None:
            g = cv2.GaussianBlur(g, (0, 0), 2.0)
        return {'kind': 'auto', 'gain': g, 'info': info, 'used': int(ok.sum()),
                'of': int(g.size)}
    marks = list(marks or [])
    if marks:
        fx, fy, val = samples_from_marks(small, marks)
        centre = marks[0] if (kind == 'circular' and centre_from_first_mark) else None
        if centre is not None:
            fx, fy, val = fx[1:], fy[1:], val[1:]
        # Through the marks (they were put on background on purpose).
        model = fit(kind, fx, fy, val, small.shape, robust=False, centre=centre,
                    smoothing=0.001)
        model['source'] = f'{len(marks)} marks'
        return model
    fx, fy, val = samples_from_image(small, grid=16 if kind == 'smooth' else 24)
    model = fit(kind, fx, fy, val, small.shape, robust=robust,
                smoothing=0.05 if kind == 'smooth' else 0.02)
    model['source'] = 'the whole image'
    return model


def divide(img: np.ndarray, g: np.ndarray) -> np.ndarray:
    """``img`` with gain ``g`` divided out, in ``img``'s own type."""
    if g.shape != img.shape[:2]:
        g = _resize(g, img.shape[:2])
    gg = g[:, :, None] if img.ndim == 3 else g
    out = img.astype(np.float32) / gg
    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        return np.clip(np.rint(out), info.min, info.max).astype(img.dtype)
    return out.astype(img.dtype)


def unevenness(img: np.ndarray) -> float:
    """How uneven the background is: the spread (5th to 95th percentile)
    of the block medians, as a part of their median."""
    _, _, val = samples_from_image(reduce(img), grid=12)
    med = float(np.median(val)) if len(val) else 0.0
    if med <= 0:
        return 0.0
    return float((np.percentile(val, 95) - np.percentile(val, 5)) / med)


def describe(model: dict) -> str:
    kind = model['kind']
    text = LABELS.get(kind, kind)
    if model.get('source'):
        text += f", fitted to {model['source']}"
    if kind != 'auto' and model.get('of') and model.get('used') != model.get('of'):
        text += f" ({model['used']} of {model['of']} points fitted, the rest left out)"
    return text


def to_record(model: dict) -> dict:
    """The model as JSON (without a Quark gain map)."""
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in model.items() if k != 'gain'}


# ----------------------------------------------- correcting a folder

def _images(folder: str, out_dir: str):
    skip = {os.path.normcase(os.path.abspath(out_dir))}
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs
                   if os.path.normcase(os.path.abspath(os.path.join(root, d))) not in skip
                   and d not in ('quark', '_processing_planes')]
        for name in sorted(files):
            low = name.lower()
            if low.endswith(('.tif', '.tiff')) and not low.startswith('stitched'):
                yield os.path.join(root, name)


def correct_folder(folder: str, kind: str, marks=None, fixed_gain=None,
                   out_dir: str | None = None, centre_from_first_mark=False,
                   status_cb=None, should_stop=None, flatten=None) -> dict:
    """A corrected copy of every TIFF under ``folder`` (all its planes) in
    ``<folder>/shading_models/<kind>`` with the same names, the
    description files (.json) beside them copied, and ``shading.json``
    saying what was done. With ``fixed_gain`` that map is divided out of
    every plane; else each plane gets the model fitted to itself (to the
    marks, which are fractions of the image, when given). The originals
    are never changed."""
    import tifffile
    folder = os.fspath(folder)
    out_dir = out_dir or os.path.join(folder, OUT_DIR, kind if fixed_gain is None else 'map')
    os.makedirs(out_dir, exist_ok=True)
    record = {'format': 'lvp-shading-models-1', 'source': folder,
              'model': kind, 'marks': [list(m) for m in (marks or [])],
              'each_image_fitted': fixed_gain is None, 'files': {}, 'skipped': {}}
    files = list(_images(folder, out_dir))
    for k, path in enumerate(files):
        if should_stop is not None and should_stop():
            record['stopped'] = True
            break
        rel = os.path.relpath(path, folder)
        if status_cb and k % 5 == 0:
            status_cb(f'Shading correction ({LABELS.get(kind, kind)}): '
                      f'image {k + 1} of {len(files)}')
        try:
            with tifffile.TiffFile(path) as tf:
                series = tf.series[0]
                data = series.asarray()
                axes = series.axes
                is_ome = tf.is_ome
            if data.dtype not in (np.uint8, np.uint16) or data.ndim < 2:
                record['skipped'][rel] = f'{data.dtype} {data.shape}'
                continue
            if axes.endswith('S') and data.ndim >= 3:     # colour pixels
                record['skipped'][rel] = 'colour (RGB) image'
                continue
            planes = data.reshape(-1, data.shape[-2], data.shape[-1])
            out = np.empty_like(planes)
            before, after = [], []
            for i, plane in enumerate(planes):
                if fixed_gain is not None:
                    g = _resize(np.asarray(fixed_gain, dtype=np.float32), plane.shape)
                else:
                    m = model_for(plane, kind, marks,
                                  centre_from_first_mark=centre_from_first_mark,
                                  flatten=flatten)
                    g = gain(m, plane.shape)
                out[i] = divide(plane, g)
                if i < 4:
                    before.append(unevenness(plane))
                    after.append(unevenness(out[i]))
            target = os.path.join(out_dir, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            arr = out.reshape(data.shape)
            if is_ome:
                tifffile.imwrite(target, arr, ome=True, photometric='minisblack',
                                 metadata={'axes': axes})
            else:
                tifffile.imwrite(target, arr, photometric='minisblack')
            side = os.path.splitext(path)[0]
            if side.lower().endswith('.ome'):
                side = side[:-4]
            if os.path.exists(side + '.json'):
                shutil.copyfile(side + '.json', os.path.join(
                    out_dir, os.path.relpath(side + '.json', folder)))
            record['files'][rel] = {'planes': len(planes),
                                    'uneven_before': round(float(np.median(before)), 4),
                                    'uneven_after': round(float(np.median(after)), 4)}
        except Exception as e:
            record['skipped'][rel] = f'{type(e).__name__}: {e}'
    for name in ('experiment.json', 'tile_scan.json'):
        if os.path.exists(os.path.join(folder, name)):
            shutil.copyfile(os.path.join(folder, name), os.path.join(out_dir, name))
    with open(os.path.join(out_dir, 'shading.json'), 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=1)
    record['out_dir'] = out_dir
    return record
