"""Tiles put together so the result looks like one picture taken in one shot.

Why the plain ways leave seams (measured on a 5 x 5 tile scan of 24-well
plate wells at 4x, 2026-12-11): the same piece of sample seen in two
neighbouring tiles differed in brightness by up to 2.4 x in transmitted light
and 5 x in a fluorescence colour dominated by light coming back from above,
identically at every timepoint. The light at a place in the sample depends on
where the objective stands under the well (meniscus, well wall, lid), so no
single shading pattern per colour can make the tiles agree. What is done here,
per colour:

1. ``register``: every pair of overlapping tiles is matched on its overlap
   (phase correlation of the fine structure), and the tile positions are
   solved from all matches at once, the stage positions holding those that
   could not be matched.
2. ``level``: every tile gets its OWN smooth correction (the exponential of a
   low-order polynomial over the tile), solved from all overlaps at once so
   that both tiles show the same brightness wherever they see the same
   sample. A pattern shared by all tiles (lens vignetting, lamp profile) comes
   out of the same solve. The corrections average to 1 over the mosaic: the
   mosaic keeps the brightness of the tiles as a whole.
3. ``blend``: what difference is left is spread over the whole width of the
   overlap for the coarse structure, while the fine structure changes over
   from one tile to the other in a narrow band (two-band blending), so no
   detail is seen double or blurred.

Pure NumPy / OpenCV; no Kivy, no files. ``stitch`` does all three; the model
it returns (positions, corrections) can be used again for other colours'
positions or kept beside the result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# Polynomial terms of a tile's correction, in u, v in [-1, 1] over the tile:
# constant, tilt, twist, curvature.
ORDER = 2            # of each tile's own correction
SHARED_ORDER = 4     # of the pattern all tiles share
FINE = 16            # px a side of the cells of the fine levelling
BLOCK = 32            # px a side of the blocks whose means are compared
MAX_SHIFT_FRAC = 0.5  # a match moving a tile by more of the overlap is refused
MIN_RESPONSE = 0.08   # phase correlation peak below this: no match
NARROW = 24           # px over which fine structure changes tile at a seam


def _terms(order: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]


def _basis(u: np.ndarray, v: np.ndarray, order: int) -> np.ndarray:
    return np.stack([u ** i * v ** j for i, j in _terms(order)], axis=-1)


@dataclass
class Model:
    """How a set of tiles goes together."""
    shape: tuple[int, int]                    # tile rows, columns
    xy: np.ndarray                            # (n, 2) top-left x, y in px
    coeffs: np.ndarray | None = None          # (n, terms) log-gain polynomials
    order: int = ORDER
    matched: int = 0                          # pairs placed by their overlap
    pairs: int = 0                            # pairs that overlap
    levelled: bool = False
    residual: float | None = None             # rms log-ratio left at overlaps
    before: float | None = None               # the same before levelling
    shared: np.ndarray | None = None          # (terms,) the part all share
    fields: np.ndarray | None = None          # (n, gh, gw) log fine levelling
    notes: list[str] = field(default_factory=list)

    def gain(self, i: int, step: int = 1) -> np.ndarray:
        """Tile ``i``'s correction (multiply the tile by it). The polynomial
        is evaluated as one matrix product (rows of v powers x coefficients
        x columns of u powers: the same numbers, a fraction of the time),
        and a correction asked for again with the same coefficients is
        given from memory (the levelling, the fine levelling and the
        blending each ask for every tile's)."""
        h, w = self.shape
        key = (int(i), int(step),
               None if self.coeffs is None else np.asarray(self.coeffs[i]).tobytes(),
               int(self.order),
               None if self.fields is None else np.asarray(self.fields[i]).tobytes())
        memo = self.__dict__.setdefault('_gains', {})
        got = memo.get(key)
        if got is not None:
            return got
        v = np.linspace(-1.0, 1.0, h, dtype=np.float64)[::step]
        u = np.linspace(-1.0, 1.0, w, dtype=np.float64)[::step]
        g = np.zeros((len(v), len(u)), np.float32)
        if self.coeffs is not None:
            terms = _terms(self.order)
            top = max([max(a, b) for a, b in terms] + [0])
            C = np.zeros((top + 1, top + 1), np.float64)          # C[b, a]
            for c, (a, b) in zip(self.coeffs[i], terms):
                C[b, a] += float(c)
            if C.any():
                V = v[:, None] ** np.arange(top + 1)[None, :]
                U = u[:, None] ** np.arange(top + 1)[None, :]
                g = (V @ C @ U.T).astype(np.float32)
        if self.fields is not None:
            g += cv2.resize(self.fields[i].astype(np.float32),
                            (len(u), len(v)), interpolation=cv2.INTER_CUBIC)
        out = np.exp(g)
        if len(memo) > 64:
            memo.clear()
        memo[key] = out
        return out

    def shared_pattern(self) -> np.ndarray | None:
        """The shading all tiles of this colour share (brightness over the
        field, 1 on average), as the levelling found it; None without."""
        if self.shared is None:
            return None
        h, w = self.shape
        v = np.linspace(-1.0, 1.0, h, dtype=np.float32)
        u = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        g = np.zeros((h, w), np.float32)
        for c, (a, b) in zip(self.shared, _terms(self.order)):
            if c:
                g += np.float32(c) * (u[None, :] ** a) * (v[:, None] ** b)
        g = np.exp(-g)
        return g / float(g.mean())

    def size(self) -> tuple[int, int]:
        """(rows, columns) of the mosaic."""
        h, w = self.shape
        x0, y0 = np.floor(self.xy.min(axis=0)).astype(int)
        x1, y1 = np.ceil(self.xy.max(axis=0)).astype(int)
        return int(y1 - y0 + h), int(x1 - x0 + w)

    def origin(self) -> tuple[int, int]:
        x0, y0 = np.floor(self.xy.min(axis=0)).astype(int)
        return int(x0), int(y0)

    def summary(self) -> str:
        s = (f'{len(self.xy)} tiles; {self.matched} of {self.pairs} '
             f'overlaps matched')
        if self.levelled and self.residual is not None:
            s += (f'; brightness at the overlaps differs by '
                  f'{100 * (np.exp(self.residual) - 1):.1f} % rms '
                  f'(was {100 * (np.exp(self.before) - 1):.0f} %)')
        elif not self.levelled:
            s += '; brightness not levelled'
        return s

    def to_json(self) -> dict:
        return {'tile_shape': list(self.shape),
                'positions_px': [[round(float(x), 2), round(float(y), 2)]
                                 for x, y in self.xy],
                'order': self.order,
                'shared_log_gain': None if self.shared is None else
                [round(float(c), 5) for c in self.shared],
                'fine_levelling': self.fields is not None,
                'log_gain_terms': [list(t) for t in _terms(self.order)],
                'log_gain': None if self.coeffs is None else
                [[round(float(c), 5) for c in row] for row in self.coeffs],
                'matched': self.matched, 'pairs': self.pairs,
                'levelled': self.levelled,
                'residual_log': self.residual, 'before_log': self.before,
                'notes': list(self.notes)}


def _overlaps(xy: np.ndarray, shape, min_px: int = 16):
    """[(i, j, x0, y0, x1, y1)]: pairs whose tiles overlap by at least
    ``min_px`` each way, with the overlap in mosaic px (whole numbers)."""
    h, w = shape
    out = []
    n = len(xy)
    r = np.round(xy).astype(int)
    for i in range(n):
        for j in range(i + 1, n):
            x0, x1 = max(r[i, 0], r[j, 0]), min(r[i, 0], r[j, 0]) + w
            y0, y1 = max(r[i, 1], r[j, 1]), min(r[i, 1], r[j, 1]) + h
            if x1 - x0 >= min_px and y1 - y0 >= min_px:
                out.append((i, j, x0, y0, x1, y1))
    return out


def _cut(tile: np.ndarray, xy, x0, y0, x1, y1) -> np.ndarray:
    tx, ty = int(round(xy[0])), int(round(xy[1]))
    return tile[y0 - ty:y1 - ty, x0 - tx:x1 - tx]


def _fine(a: np.ndarray) -> np.ndarray:
    """The fine structure of a strip (what a match is made on)."""
    a = np.log1p(np.maximum(a.astype(np.float32), 0.0))
    return a - cv2.GaussianBlur(a, (0, 0), 6.0)


def register(tiles, xy, max_shift: float | None = None,
             cancel=None) -> tuple[np.ndarray, int, int]:
    """Tile positions refined from the overlaps: (xy, matched, pairs).
    ``tiles``: 2-D arrays of one shape (or a list of such lists, several
    colours of the same tiles: the best match of any colour counts);
    ``xy``: (n, 2) top-left positions in px from the stage."""
    sets = tiles if isinstance(tiles[0], (list, tuple)) else [tiles]
    xy = np.asarray(xy, np.float64).copy()
    shape = sets[0][0].shape
    pairs = _overlaps(xy, shape)
    if not pairs:
        return xy, 0, 0
    found = []
    for i, j, x0, y0, x1, y1 in pairs:
        if cancel is not None and cancel():
            break
        ow, oh = x1 - x0, y1 - y0
        # Corner-to-corner overlaps are too small to match on.
        if min(ow, oh) < 24 or ow * oh < 24 * 200:
            continue
        limit = max_shift if max_shift is not None else \
            max(MAX_SHIFT_FRAC * min(ow, oh), 4.0)
        best = None
        for s in sets:
            a = _fine(_cut(s[i], xy[i], x0, y0, x1, y1))
            b = _fine(_cut(s[j], xy[j], x0, y0, x1, y1))
            if a.std() < 1e-4 or b.std() < 1e-4:
                continue
            win = cv2.createHanningWindow((ow, oh), cv2.CV_32F)
            (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
            if resp < MIN_RESPONSE or abs(dx) > limit or abs(dy) > limit:
                continue
            if best is None or resp > best[2]:
                best = (dx, dy, resp)
        if best is not None:
            # b is a moved by (dx, dy): tile j lies (dx, dy) less far on.
            found.append((i, j, -best[0], -best[1], best[2]))
    if not found:
        return xy, 0, len(pairs)
    # Solve all positions at once: matches, and the stage holding each tile
    # weakly where it is (so unmatched tiles and the whole stay put).
    n = len(xy)
    rows = len(found) + n
    A = np.zeros((rows, n))
    bx, by = np.zeros(rows), np.zeros(rows)
    for k, (i, j, dx, dy, resp) in enumerate(found):
        wgt = float(np.sqrt(resp))
        A[k, j], A[k, i] = wgt, -wgt
        bx[k], by[k] = wgt * dx, wgt * dy
    hold = 0.05
    for i in range(n):
        A[len(found) + i, i] = hold
    sx = np.linalg.lstsq(A, bx, rcond=None)[0]
    sy = np.linalg.lstsq(A, by, rcond=None)[0]
    out = xy + np.stack([sx - sx.mean(), sy - sy.mean()], axis=1)
    return out, len(found), len(pairs)



TRANSMITTED = ('BF', 'PC', 'DF')
AUTO = 'auto'
REF_MIN_SHARE = 0.25    # a reference matching fewer overlaps is not trusted


def auto_order(colours) -> list:
    """The colours to match on when none is nominated: transmitted light
    first (most structure), then the others, at most three."""
    return sorted(colours, key=lambda c: (str(c).upper() not in TRANSMITTED,
                                          str(c)))[:3]


def match_positions(colours, load, xy, ref=AUTO, cancel=None):
    """The tile positions of a well matched ONCE, to be used for every colour
    (so the colours cannot shift against each other): (xy, matched, pairs,
    words).

    ``ref``: the reference colour nominated by the user; its tiles alone are
    matched on their overlaps. When it was not taken, or none of its
    overlaps can be matched (too little in the picture), the automatic
    choice is used instead and the words say so; so it is when it matches
    under a quarter of the overlaps (``REF_MIN_SHARE``: a channel with
    little in it gives chance matches, which would move tiles). ``ref``
    'auto' / None: the
    overlaps of up to three colours together, transmitted light first, the
    best match of any colour counting. ``load(colour)``: that colour's tiles
    (a list in the order of ``xy``) or None when they are not all there."""
    xy = np.asarray(xy, np.float64)
    colours = list(colours)
    note = ''
    if ref and ref != AUTO:
        if ref in colours:
            tiles = load(ref)
            if tiles is not None and len(tiles) == len(xy):
                pos, matched, pairs = register([list(tiles)], xy,
                                               cancel=cancel)
                if not pairs or matched >= max(1.0, REF_MIN_SHARE * pairs):
                    return (pos, matched, pairs,
                            f'positions matched on {ref} ({matched} of '
                            f'{pairs} overlaps), used for every colour')
                note = (f'{ref} (the reference) matched none of the '
                        f'{pairs} overlaps; ' if not matched else
                        f'{ref} (the reference) matched only {matched} of '
                        f'the {pairs} overlaps, too few to trust; ')
            else:
                note = f'{ref} (the reference) is not in every tile; '
        else:
            note = f'{ref} (the reference) was not taken here; '
    use, sets = [], []
    for c in auto_order(colours):
        tiles = load(c)
        if tiles is not None and len(tiles) == len(xy):
            use.append(c)
            sets.append(list(tiles))
    if not sets:
        return xy.copy(), 0, 0, \
            note + 'no colour to match on: placed by the stage'
    pos, matched, pairs = register(sets, xy, cancel=cancel)
    return (pos, matched, pairs,
            note + f'positions matched on {" + ".join(use)} ({matched} of '
            f'{pairs} overlaps), used for every colour')

def _samples(tiles, xy, shape, floor, top, block=BLOCK, sat=None):
    """For every overlap, block means of both tiles where both are usable:
    [(i, j, ui, vi, uj, vj, log(a_j / a_i), weight)] as arrays."""
    h, w = shape
    I, J, UI, VI, UJ, VJ, D, W = ([] for _ in range(8))
    for i, j, x0, y0, x1, y1 in _overlaps(xy, shape):
        a = _cut(tiles[i], xy[i], x0, y0, x1, y1)
        b = _cut(tiles[j], xy[j], x0, y0, x1, y1)
        oh, ow = a.shape
        ny, nx = max(oh // block, 1), max(ow // block, 1)
        a32, b32 = a.astype(np.float32), b.astype(np.float32)
        if sat is not None:
            ok = (~(_cut(sat[i], xy[i], x0, y0, x1, y1) |
                    _cut(sat[j], xy[j], x0, y0, x1, y1))).astype(np.float32)
        else:
            ok = ((a32 < top) & (b32 < top)).astype(np.float32)
        am = cv2.resize(a32, (nx, ny), interpolation=cv2.INTER_AREA)
        bm = cv2.resize(b32, (nx, ny), interpolation=cv2.INTER_AREA)
        okm = cv2.resize(ok, (nx, ny), interpolation=cv2.INTER_AREA)
        good = (okm > 0.98) & (am > floor) & (bm > floor)
        if not good.any():
            continue
        cy = (np.arange(ny) + 0.5) * oh / ny + y0
        cx = (np.arange(nx) + 0.5) * ow / nx + x0
        gx, gy = np.meshgrid(cx, cy)
        gx, gy = gx[good], gy[good]
        for lst, t in ((UI, i), (UJ, j)):
            lst.append((gx - round(xy[t, 0])) / (w - 1) * 2.0 - 1.0)
        for lst, t in ((VI, i), (VJ, j)):
            lst.append((gy - round(xy[t, 1])) / (h - 1) * 2.0 - 1.0)
        am, bm = am[good] - 0.0, bm[good] - 0.0
        D.append(np.log(bm / am))
        # Dim blocks are noisier (and an offset counts for more there).
        W.append(np.sqrt(np.minimum(am, bm) / (np.minimum(am, bm) + 4 * floor)))
        I.append(np.full(gx.shape, i))
        J.append(np.full(gx.shape, j))
    if not D:
        return None
    return tuple(np.concatenate(v) for v in (I, J, UI, VI, UJ, VJ, D, W))


def _solve_pairs(I, J, Bi, Bj, D, W, n, reg):
    """Per-tile coefficients x (n, nt) with  Bi.x_i - Bj.x_j = D, weighted
    and ridged, a few rounds with disagreeing blocks counting for less."""
    nt = Bi.shape[1]
    N = n * nt
    w = W.copy()
    pair = I * n + J
    keys = np.unique(pair)
    x = np.zeros(N)
    res = D
    for _ in range(4):
        AtA = np.zeros((N, N))
        Atb = np.zeros(N)
        for key in keys:
            sel = pair == key
            i, j = int(key // n), int(key % n)
            wi = w[sel][:, None]
            bi, bj, d = Bi[sel], Bj[sel], D[sel]
            si, sj = slice(i * nt, i * nt + nt), slice(j * nt, j * nt + nt)
            AtA[si, si] += (bi * wi).T @ bi
            AtA[sj, sj] += (bj * wi).T @ bj
            cross = (bi * wi).T @ bj
            AtA[si, sj] -= cross
            AtA[sj, si] -= cross.T
            Atb[si] += (bi * wi).T @ d
            Atb[sj] -= (bj * wi).T @ d
        AtA[np.diag_indices(N)] += reg
        x = np.linalg.solve(AtA, Atb)
        c = x.reshape(n, nt)
        res = D - (np.einsum('mk,mk->m', Bi, c[I]) -
                   np.einsum('mk,mk->m', Bj, c[J]))
        scale = 1.4826 * np.median(np.abs(res)) + 1e-4
        w = W / (1.0 + (res / (3.0 * scale)) ** 2)
    return x.reshape(n, nt).copy(), res


def level(tiles, xy, order: int = ORDER, floor: float | None = None,
          top: float | None = None, ridge: float = 0.02,
          shared_order: int = SHARED_ORDER, constants_only: bool = False):
    """The corrections from all overlaps at once: first the pattern every
    tile shares (lens, lamp: a polynomial of ``shared_order``), then each
    tile's OWN smooth correction on what is left. Returns (coeffs (n, terms
    of the higher order), shared (terms,), rms log-ratio before, after), or
    (None, None, None, None) when the overlaps hold nothing to compare.

    ``floor``: block means under it are not compared (noise; default: from
    the darkest overlap blocks); ``top``: the camera's top (saturated pixels
    are left out).

    ``constants_only``: the tiles were each flattened on their own already
    (every field's illumination divided out, each against its own level):
    what is left between them is ONE factor per tile, solved from all
    overlaps at once; no shared pattern and no slopes are looked for. (A
    step between two flattened tiles, 23 % in well E11 of the run of 18 Dec
    2026, was otherwise explained as a tilt every tile shares, and showed
    as a broad gradient across the well.)"""
    if constants_only:
        order, shared_order, ridge = 0, 0, 1e-4
    shape = tiles[0].shape
    n = len(tiles)
    if top is None:
        top = _top_of(tiles)
    if floor is None:
        floor = _floor_of(tiles)
    s = _samples(tiles, np.asarray(xy, float), shape, floor, top * 0.985)
    if s is None:
        return None, None, None, None
    I, J, UI, VI, UJ, VJ, D, W = s
    m = len(D)
    before = float(np.sqrt(np.average(D ** 2, weights=W)))
    big = max(order, shared_order)
    terms = _terms(big)
    # 1. What all tiles share: one polynomial g with g(p_i) - g(p_j) = D.
    #    (Its constant cannot be seen and stays 0.)
    Si, Sj = _basis(UI, VI, big), _basis(UJ, VJ, big)
    keep = np.array([a + b > 0 and a + b <= shared_order for a, b in terms])
    A = (Si - Sj)[:, keep]
    shared = np.zeros(len(terms))
    rest = D.copy()
    if shared_order > 0 and m > 4 * keep.sum():
        w = W.copy()
        sol = np.zeros(keep.sum())
        for _ in range(4):
            Aw = A * w[:, None]
            sol = np.linalg.solve(Aw.T @ A + ridge * w.sum() *
                                  np.eye(A.shape[1]) * 0.1, Aw.T @ D)
            r = D - A @ sol
            scale = 1.4826 * np.median(np.abs(r)) + 1e-4
            w = W / (1.0 + (r / (3.0 * scale)) ** 2)
        shared[keep] = sol
        rest = D - A @ sol
    # 2. Each tile's own, on what is left.
    own_terms = _terms(order)
    Bi, Bj = _basis(UI, VI, order), _basis(UJ, VJ, order)
    nt = len(own_terms)
    reg = np.full(n * nt, ridge * m / max(n, 1))
    reg[0::nt] *= 0.25      # the constants differ most: held less
    own, res = _solve_pairs(I, J, Bi, Bj, rest, W, n, reg)
    c = np.tile(shared, (n, 1))
    for k, t in enumerate(own_terms):
        c[:, terms.index(t)] += own[:, k]
    # A brightness that steps the same way from tile to tile across the
    # whole mosaic and a slope within every tile explain the overlaps
    # equally well. The slope is taken (a lamp a little off centre), so the
    # corrections add no trend across the mosaic: the trend of the tiles'
    # constants is moved into every tile's tilt, which leaves every overlap
    # as it was solved.
    xy = np.asarray(xy, float)
    h, w = shape
    if n >= 3 and not constants_only:
        G = np.column_stack([np.ones(n), xy[:, 0], xy[:, 1]])
        if np.linalg.matrix_rank(G) == 3:
            plane = np.linalg.lstsq(G, c[:, 0], rcond=None)[0]
            c[:, 0] -= G[:, 1:] @ plane[1:]
            c[:, terms.index((1, 0))] -= plane[1] * (w - 1) / 2.0
            c[:, terms.index((0, 1))] -= plane[2] * (h - 1) / 2.0
            shared[terms.index((1, 0))] -= plane[1] * (w - 1) / 2.0
            shared[terms.index((0, 1))] -= plane[2] * (h - 1) / 2.0
    # The mosaic as a whole keeps its brightness: the corrections average
    # to 1 (in the logarithm) over all tiles' areas.
    mean_log = np.mean([_mean_of(c[i], big) for i in range(n)])
    c[:, 0] -= mean_log
    after = float(np.sqrt(np.average(res ** 2, weights=W)))
    return c, shared, before, after


def fine_level(tiles, model: 'Model', floor: float | None = None,
               top: float | None = None, cell: int = FINE,
               cancel=None) -> np.ndarray | None:
    """What the polynomials leave: for each tile a smooth field (logarithm,
    on cells of ``cell`` px) that brings it, wherever it overlaps others, to
    the mean of all tiles there, and passes smoothly through the rest of the
    tile (the smoothest surface between its edges). So neighbours agree
    over the whole overlap, and what they disagreed by is spread over the
    whole tile instead of showing at the seam. (n, gh, gw), or None."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    h, w = model.shape
    n = len(tiles)
    if top is None:
        top = _top_of(tiles)
    if floor is None:
        floor = _floor_of(tiles)
    gh, gw = max(h // cell, 2), max(w // cell, 2)
    H, W = model.size()
    ox, oy = model.origin()
    GH, GW = int(np.ceil(H / cell)) + 1, int(np.ceil(W / cell)) + 1
    xy = np.round(model.xy).astype(int) - (ox, oy)
    logs, oks, where = [], [], []
    acc = np.zeros((GH, GW), np.float32)
    cnt = np.zeros((GH, GW), np.float32)
    for i, t in enumerate(tiles):
        if cancel is not None and cancel():
            return None
        a = t.astype(np.float32)
        ok = (a < top * 0.985).astype(np.float32)
        a *= model.gain(i)
        # On the mosaic's cell grid (so the tiles' cells lie on one
        # another): cut the tile to whole cells of the mosaic.
        x, y = int(xy[i, 0]), int(xy[i, 1])
        cx0, cy0 = -(-x // cell), -(-y // cell)          # first whole cell
        cx1, cy1 = (x + w) // cell, (y + h) // cell
        sub = a[cy0 * cell - y:cy1 * cell - y, cx0 * cell - x:cx1 * cell - x]
        sok = ok[cy0 * cell - y:cy1 * cell - y, cx0 * cell - x:cx1 * cell - x]
        size = (cx1 - cx0, cy1 - cy0)
        m = cv2.resize(sub, size, interpolation=cv2.INTER_AREA)
        k = cv2.resize(sok, size, interpolation=cv2.INTER_AREA)
        good = (k > 0.98) & (m > floor)
        lg = np.where(good, np.log(np.maximum(m, 1e-6)), 0.0).astype(np.float32)
        logs.append(lg)
        oks.append(good)
        where.append((cx0, cy0, cx1, cy1))
        acc[cy0:cy1, cx0:cx1] += lg
        cnt[cy0:cy1, cx0:cx1] += good
    out = np.zeros((n, gh, gw), np.float32)
    for i in range(n):
        if cancel is not None and cancel():
            return None
        cx0, cy0, cx1, cy1 = where[i]
        c = cnt[cy0:cy1, cx0:cx1]
        known = oks[i] & (c > 1.5)
        if not known.any():
            continue
        target = np.where(known, acc[cy0:cy1, cx0:cx1] /
                          np.maximum(c, 1.0) - logs[i], 0.0)
        # A little smoothing of what is asked for (block noise).
        kf = known.astype(np.float32)
        num = cv2.GaussianBlur(target * kf, (0, 0), 1.0)
        den = cv2.GaussianBlur(kf, (0, 0), 1.0)
        target = np.where(known, num / np.maximum(den, 1e-6), 0.0)
        field_ = _harmonic(target, known, coo_matrix, spsolve)
        # From the mosaic's cells back to the tile's own grid.
        x, y = int(xy[i, 0]), int(xy[i, 1])
        # cell centres in tile px -> the tile's (gh, gw) sample points
        ys = (np.arange(cy0, cy1) + 0.5) * cell - y
        xs = (np.arange(cx0, cx1) + 0.5) * cell - x
        ty = (np.arange(gh) + 0.5) * h / gh
        tx = (np.arange(gw) + 0.5) * w / gw
        mapx = np.interp(tx, xs, np.arange(len(xs))).astype(np.float32)
        mapy = np.interp(ty, ys, np.arange(len(ys))).astype(np.float32)
        out[i] = cv2.remap(field_.astype(np.float32),
                           np.tile(mapx, (gh, 1)),
                           np.tile(mapy[:, None], (1, gw)),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


def _harmonic(values: np.ndarray, known: np.ndarray, coo_matrix, spsolve):
    """``values`` where ``known``; elsewhere the smoothest surface through
    them (each unknown cell the mean of its neighbours)."""
    hh, ww = values.shape
    unk = ~known
    nu = int(unk.sum())
    if nu == 0:
        return values
    idx = -np.ones((hh, ww), np.int64)
    idx[unk] = np.arange(nu)
    rows, cols, vals = [], [], []
    rhs = np.zeros(nu)
    deg = np.zeros(nu)
    yy, xx = np.nonzero(unk)
    me = idx[yy, xx]
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        y2, x2 = yy + dy, xx + dx
        inside = (y2 >= 0) & (y2 < hh) & (x2 >= 0) & (x2 < ww)
        m, y2, x2 = me[inside], y2[inside], x2[inside]
        deg[m] += 1
        other = idx[y2, x2]
        isu = other >= 0
        rows.append(m[isu]); cols.append(other[isu])
        vals.append(-np.ones(int(isu.sum())))
        np.add.at(rhs, m[~isu], values[y2[~isu], x2[~isu]])
    rows.append(np.arange(nu)); cols.append(np.arange(nu)); vals.append(deg)
    A = coo_matrix((np.concatenate(vals),
                    (np.concatenate(rows), np.concatenate(cols))),
                   shape=(nu, nu)).tocsc()
    out = values.astype(np.float64).copy()
    out[unk] = spsolve(A, rhs)
    return out


def _mean_of(coeff, order) -> float:
    """Mean of a polynomial over u, v in [-1, 1]."""
    tot = 0.0
    for cf, (a, b) in zip(coeff, _terms(order)):
        ma = 0.0 if a % 2 else 1.0 / (a + 1)
        mb = 0.0 if b % 2 else 1.0 / (b + 1)
        tot += cf * ma * mb
    return tot


def _top_of(tiles) -> float:
    if tiles[0].dtype.kind == 'f':
        return float('inf')
    mx = max(int(t.max()) for t in tiles)
    for bits in (8, 10, 12, 14, 16):
        if mx <= (1 << bits) - 1:
            return float((1 << bits) - 1)
    return float(mx)


def _floor_of(tiles) -> float:
    """A brightness under which block means are not compared (too close to
    the noise): 1/256 of the camera's range, at least 8 counts."""
    if tiles[0].dtype.kind == 'f':
        return max(1e-6, float(max(float(t.max()) for t in tiles)) / 256.0)
    return max(8.0, _top_of(tiles) / 256.0)


def _weights(shape, ramp_x: float, ramp_y: float) -> np.ndarray:
    """Weight of a tile's pixels: 1 inside, falling to 0 at the edges over
    ``ramp`` px (the overlap), smoothly."""
    h, w = shape

    def edge(n, ramp):
        d = np.minimum(np.arange(n) + 0.5, n - np.arange(n) - 0.5)
        t = np.clip(d / max(ramp, 1.0), 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)   # smoothstep
    return np.maximum(edge(h, ramp_y)[:, None] * edge(w, ramp_x)[None, :],
                      1e-6)


def blend(tiles, model: Model, flat: np.ndarray | None = None,
          dtype=None, narrow: int = NARROW, cancel=None) -> np.ndarray:
    """The mosaic of ``tiles`` after ``model``: each tile times its
    correction (and divided by ``flat``, a shared pattern, when given), the
    coarse structure changing tile over the whole overlap and the fine
    structure over ``narrow`` px."""
    h, w = model.shape
    H, W = model.size()
    ox, oy = model.origin()
    xy = np.round(model.xy).astype(int) - (ox, oy)
    # The overlap each way (what the wide ramp may use): from the closest
    # neighbour's distance.
    ramp_x, ramp_y = _ramps(model)
    w_wide, w_fine = _blend_weights(h, w, ramp_x, ramp_y, narrow)
    sigma = max(min(ramp_x, ramp_y) / 4.0, 4.0)
    low = np.zeros((H, W), np.float32)
    lw = np.zeros((H, W), np.float32)
    high = np.zeros((H, W), np.float32)
    hw = np.zeros((H, W), np.float32)
    for i, t in enumerate(tiles):
        if cancel is not None and cancel():
            break
        a = t.astype(np.float32)
        if flat is not None:
            a /= flat
        if model.coeffs is not None:
            a *= model.gain(i)
        # Coarse part: blurred on a reduced copy (it is smooth anyway).
        k = max(int(sigma // 2), 1)
        small = cv2.resize(a, (max(w // k, 1), max(h // k, 1)),
                           interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / k,
                                 borderType=cv2.BORDER_REFLECT)
        lo = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        x, y = int(xy[i, 0]), int(xy[i, 1])
        sl = (slice(y, y + h), slice(x, x + w))
        low[sl] += lo * w_wide
        lw[sl] += w_wide
        high[sl] += (a - lo) * w_fine
        hw[sl] += w_fine
    np.maximum(lw, 1e-12, out=lw)
    low /= lw
    np.divide(high, hw, out=high, where=hw > 0)
    low += high
    empty = lw <= 1e-11
    if empty.any():
        low[empty] = 0.0
    dtype = np.dtype(dtype or tiles[0].dtype)
    if dtype.kind in 'ui':
        info = np.iinfo(dtype)
        np.rint(low, out=low)
        np.clip(low, info.min, info.max, out=low)
    return low.astype(dtype)


_WEIGHTS: dict = {}


def _blend_weights(h: int, w: int, ramp_x: float, ramp_y: float, narrow: int):
    """(wide, fine) blending weights of a tile: the same for every tile of
    a mosaic and every timepoint of a well, so made once and kept."""
    key = (int(h), int(w), round(float(ramp_x), 3), round(float(ramp_y), 3), int(narrow))
    got = _WEIGHTS.get(key)
    if got is not None:
        return got
    w_wide = _weights((h, w), ramp_x, ramp_y)
    # (kept above float32's smallest number: at an edge with no neighbour
    # the power went to 0, the fine structure was divided away and a band
    # half a tile wide along every outer edge of a mosaic came out blurred,
    # seen in the videos of 18 Dec 2026)
    w_fine = np.maximum(np.maximum(w_wide, 1e-6).astype(np.float64)
                        ** (max(ramp_x, ramp_y, 1.0) / max(float(narrow), 1.0)),
                        1e-30).astype(np.float32)
    if len(_WEIGHTS) > 16:
        _WEIGHTS.clear()
    _WEIGHTS[key] = (w_wide, w_fine)
    return w_wide, w_fine


def _ramps(model: Model) -> tuple[float, float]:
    """The overlap of neighbouring tiles each way, in px (half a tile when
    there is no neighbour that way)."""
    h, w = model.shape

    def pitch(v, size):
        v = np.sort(np.asarray(v, float))
        d = np.diff(v)
        d = d[d > size * 0.2]        # steps between rows / columns of tiles
        return float(np.min(d)) if len(d) else float(size)
    px, py = pitch(model.xy[:, 0], w), pitch(model.xy[:, 1], h)
    rx = w - px if px < w else w / 2.0
    ry = h - py if py < h else h / 2.0
    return max(rx, 2.0), max(ry, 2.0)


def _rms_left(tiles, model: Model) -> float | None:
    """rms log-ratio at the overlaps with the model's corrections on."""
    corrected = [t.astype(np.float32) * model.gain(i)
                 for i, t in enumerate(tiles)]
    top, floor = _top_of(tiles), _floor_of(tiles)
    # Saturated pixels are those of the tiles as taken.
    sat = [t >= top * 0.985 for t in tiles]
    s = _samples(corrected, model.xy, model.shape, floor, top, sat=sat)
    if s is None:
        return None
    return float(np.sqrt(np.average(s[6] ** 2, weights=s[7])))


def solve(tiles, xy, do_register: bool = True, do_level: bool = True,
          order: int = ORDER, register_on=None, do_fine: bool = True,
          cancel=None, flat_tiles: bool = False) -> Model:
    """The model for ``tiles`` (2-D arrays of one shape) at ``xy`` (top-left
    px from the stage). ``register_on``: other colours of the same tiles
    (a list of tile lists) to match the positions on as well.
    ``flat_tiles``: each tile was flattened on its own already: one factor
    per tile is all that is solved (``level(constants_only=True)``)."""
    xy = np.asarray(xy, np.float64)
    model = Model(shape=tuple(tiles[0].shape), xy=xy.copy(), order=order)
    model.pairs = len(_overlaps(xy, model.shape))
    if len(tiles) < 2 or not model.pairs:
        model.notes.append('the tiles do not overlap: placed by the stage')
        return model
    if do_register:
        sets = [list(tiles)] + [list(s) for s in (register_on or [])]
        model.xy, model.matched, model.pairs = register(sets, xy,
                                                        cancel=cancel)
        if not model.matched:
            model.notes.append('no overlap could be matched: placed by the '
                               'stage')
    if do_level:
        c, shared, before, after = level(tiles, model.xy, order=order,
                                         constants_only=flat_tiles)
        if c is None:
            model.notes.append('the overlaps are too dark or saturated to '
                               'compare: brightness not levelled')
        else:
            model.coeffs, model.shared = c, shared
            model.order = 0 if flat_tiles else max(order, SHARED_ORDER)
            if flat_tiles:
                model.notes.append('flattened tiles: one factor per tile from the '
                                   'overlaps')
            model.before, model.residual = before, after
            model.levelled = True
            if do_fine:
                model.fields = fine_level(tiles, model, cancel=cancel)
                if model.fields is not None:
                    model.residual = _rms_left(tiles, model)
    return model


def stitch(tiles, xy, flat: np.ndarray | None = None, model: Model | None = None,
           positions_from: Model | None = None, do_register: bool = True,
           do_level: bool = True, order: int = ORDER, dtype=None,
           cancel=None) -> tuple[np.ndarray, Model]:
    """(mosaic, model) of one colour's tiles. ``flat``: a pattern shared by
    all tiles, divided out first. ``positions_from``: a model whose tile
    positions are used as they are (another colour of the same tiles), so
    all colours of a well lie exactly on one another."""
    if flat is not None:
        f = np.asarray(flat, np.float32)
        f = f / max(float(np.median(f)), 1e-9)
        work = [t.astype(np.float32) / f for t in tiles]
    else:
        work = list(tiles)
    if model is None:
        if positions_from is not None:
            model = solve(work, positions_from.xy, do_register=False,
                          do_level=do_level, order=order, cancel=cancel)
            model.matched, model.pairs = (positions_from.matched,
                                          positions_from.pairs)
        else:
            model = solve(work, xy, do_register=do_register,
                          do_level=do_level, order=order, cancel=cancel)
    out = blend(work, model, dtype=dtype or tiles[0].dtype, cancel=cancel)
    return out, model


def on_canvas(img: np.ndarray, model: Model, width: int, height: int,
              at=(0, 0)) -> np.ndarray:
    """``img`` (the mosaic of ``model``) on a canvas of a set size, whose
    (0, 0) is where the stage put the first row and column of tiles
    (``at``: that corner in the model's px). Matching the tiles on their
    overlaps moves the mosaic's edges by a few px; a time series needs
    every timepoint the same size."""
    out = np.zeros((int(height), int(width)), img.dtype)
    ox, oy = model.origin()
    dx, dy = int(ox - at[0]), int(oy - at[1])      # img (0, 0) on the canvas
    h, w = img.shape
    x0, y0 = max(dx, 0), max(dy, 0)
    x1, y1 = min(dx + w, int(width)), min(dy + h, int(height))
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = img[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return out
