"""Tiles put together as one picture (seamless.py): positions from the
overlaps, each tile's own brightness correction, blending."""

from __future__ import annotations

import numpy as np
import pytest

import seamless

TH = TW = 256
STEP = 208                      # 48 px overlap (19 %)


def scene(h, w, seed=3):
    """A picture with fine structure everywhere and slow changes."""
    rng = np.random.default_rng(seed)
    import cv2
    fine = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 1.5)
    slow = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 40)
    fine = (fine - fine.min()) / (fine.max() - fine.min())
    slow = (slow - slow.min()) / (slow.max() - slow.min())
    return 600.0 + 1500.0 * slow + 700.0 * fine


def cut(img, rows=3, cols=3, jitter=None, gains=None, pattern=None):
    """Tiles of ``img``; ``jitter``: (n, 2) px the stage was off by;
    ``gains``: per-tile factor or field; ``pattern``: shared shading."""
    tiles, xy = [], []
    n = 0
    for r in range(rows):
        for c in range(cols):
            x, y = c * STEP + 16, r * STEP + 16
            jx, jy = (jitter[n] if jitter is not None else (0, 0))
            t = img[y + jy:y + jy + TH, x + jx:x + jx + TW].copy()
            if pattern is not None:
                t = t * pattern
            if gains is not None:
                t = t * gains[n]
            tiles.append(np.clip(t, 0, 4095).astype(np.uint16))
            xy.append((x, y))          # what the stage says
            n += 1
    return tiles, np.array(xy, float)


@pytest.fixture(scope='module')
def picture():
    return scene(3 * STEP + TH + 64, 3 * STEP + TH + 64)


def seam_step(img, model):
    """Largest jump of the row / column means across the tile borders,
    relative to the picture's mean (coarse structure only)."""
    import cv2
    low = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 6)
    worst = 0.0
    for k in (1, 2):
        x = k * STEP + (TW - STEP) // 2
        for a in (low[:, x - 3] - low[:, x + 3], low[x - 3, :] - low[x + 3, :]):
            worst = max(worst, float(np.abs(np.median(a))))
    return worst / float(low.mean())


def test_the_stage_being_off_is_found_from_the_overlaps(picture):
    jitter = np.array([(0, 0), (5, -3), (-4, 2), (3, 6), (0, 0), (-6, -5),
                       (2, 2), (-3, 4), (6, -1)])
    tiles, xy = cut(picture, jitter=jitter)
    pos, matched, pairs = seamless.register(tiles, xy)
    assert matched >= 10 and pairs >= 12
    true = xy + jitter
    err = (pos - pos.mean(0)) - (true - true.mean(0))
    assert np.abs(err).max() < 0.6


def test_tiles_with_their_own_brightness_come_out_as_one_picture(picture):
    gains = [1.0, 0.45, 1.0, 1.45, 0.7, 1.45, 1.0, 0.45, 1.0]   # no trend, none saturates
    tiles, xy = cut(picture, gains=gains)
    pasted, m0 = seamless.stitch(tiles, xy, do_level=False)
    img, m = seamless.stitch(tiles, xy)
    assert m.levelled and m.before > 0.4 and m.residual < 0.04
    assert seam_step(img, m) < 0.01
    # The truth, up to one factor for the whole picture.
    ref = picture[16:16 + img.shape[0], 16:16 + img.shape[1]]
    ratio = img[40:-40:8, 40:-40:8] / ref[40:-40:8, 40:-40:8]
    assert np.std(ratio) / np.mean(ratio) < 0.08    # as taken: 0.4
    # And the whole keeps its brightness (the corrections average to 1).
    assert 0.6 < np.mean(ratio) < 1.7


def test_a_shading_all_tiles_share_and_a_slope_per_tile(picture):
    v, u = np.mgrid[-1:1:TH * 1j, -1:1:TW * 1j]
    pattern = 1.0 - 0.25 * (u * u + v * v) + 0.12 * u
    rng = np.random.default_rng(5)
    fields = [np.exp(rng.normal(0, 0.25) + rng.normal(0, 0.15) * u
                     + rng.normal(0, 0.15) * v) for _ in range(9)]
    tiles, xy = cut(picture, gains=fields, pattern=pattern)
    img, m = seamless.stitch(tiles, xy)
    assert m.residual < 0.05 < m.before
    assert seam_step(img, m) < 0.015
    assert m.shared_pattern().shape == (TH, TW)


def test_all_colours_lie_on_one_another(picture):
    jitter = np.array([(0, 0), (4, -2), (-3, 3), (2, 5), (0, 0), (-5, -4),
                       (1, 2), (-2, 3), (5, -1)])
    a, xy = cut(picture, jitter=jitter)
    b, _ = cut(picture * 0.3 + 100, jitter=jitter)
    pos, matched, pairs = seamless.register([a, b], xy)
    base = seamless.Model(shape=(TH, TW), xy=pos, matched=matched, pairs=pairs)
    ia, ma = seamless.stitch(a, xy, positions_from=base)
    ib, mb = seamless.stitch(b, xy, positions_from=base)
    assert ia.shape == ib.shape
    assert np.allclose(ma.xy, mb.xy)


def test_saturated_and_dark_overlaps_are_not_compared(picture):
    tiles, xy = cut(picture)
    tiles[4][:] = 4095                     # one tile burnt out
    img, m = seamless.stitch(tiles, xy)
    assert np.isfinite(m.coeffs).all()
    assert abs(m.coeffs[4]).max() < 0.2    # nothing to level it by
    dark = [np.full((TH, TW), 3, np.uint16) for _ in range(4)]
    img, m = seamless.stitch(dark, xy[[0, 1, 3, 4]])
    assert not m.levelled and img.shape[0] > TH


def test_tiles_that_do_not_overlap_are_placed_by_the_stage():
    tiles = [np.full((64, 64), v, np.uint16) for v in (100, 200)]
    img, m = seamless.stitch(tiles, [(0, 0), (80, 0)])
    assert img.shape == (64, 144) and not m.levelled
    assert img[10, 10] == 100 and img[10, 100] == 200 and img[10, 70] == 0


def test_a_set_canvas_for_a_time_series(picture):
    jitter = np.array([(0, 0), (5, -3), (-4, 2), (3, 6), (0, 0), (-6, -5),
                       (2, 2), (-3, 4), (6, -1)])
    tiles, xy = cut(picture, jitter=jitter)
    img, m = seamless.stitch(tiles, xy - xy.min(0))
    out = seamless.on_canvas(img, m, 2 * STEP + TW, 2 * STEP + TH)
    assert out.shape == (2 * STEP + TH, 2 * STEP + TW)
    assert out[300:400, 300:400].std() > 0


def test_the_model_can_be_written_down(picture):
    import json
    tiles, xy = cut(picture, gains=[1, 2, 1, 2, 1, 2, 1, 2, 1])
    _, m = seamless.stitch(tiles, xy)
    d = json.loads(json.dumps(m.to_json()))
    assert d['levelled'] and len(d['positions_px']) == 9
    assert 'overlaps matched' in m.summary()


# ------------------------------------------------ colours in the files

def test_a_single_plane_is_written_with_its_colours_look_up_table(tmp_path):
    import tifffile
    import well_file
    img = (np.arange(64 * 48, dtype=np.uint16).reshape(64, 48) * 3)
    want = {'GREEN': (0, 255, 0), 'RED': (255, 0, 0), 'BLUE': (0, 0, 255),
            'BF': (255, 255, 255), 'PC': (255, 255, 255), 'DF': (255, 255, 255)}
    for ch, top in want.items():
        path = str(tmp_path / f'snap_{ch}_20261214.tiff')
        well_file.write_plane(path, img, um_per_px=1.5)     # colour from the name
        with tifffile.TiffFile(path) as t:
            lut = np.asarray(t.imagej_metadata['LUTs']).reshape(-1, 3, 256)[0]
            assert tuple(int(v) for v in lut[:, -1]) == top
            assert np.array_equal(t.asarray(), img)          # values untouched
    assert well_file.channel_of_name('C4_TA1_Z001_GREEN_t0001.tiff') == 'GREEN'
    assert well_file.channel_of_name('stitched_BF_RED.tiff') is None
    rgb = np.zeros((8, 8, 3), np.uint8)
    well_file.write_plane(str(tmp_path / 'view.tiff'), rgb)  # colour picture: plain
    assert tifffile.imread(str(tmp_path / 'view.tiff')).shape == (8, 8, 3)
    assert well_file.ome_color('GREEN') == 16711935 and well_file.ome_color('BF') == -1


def spots(h, w, n=900, seed=5):
    """Fluorescence-like: sparse bright spots on a dark field."""
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w), np.float32)
    ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
    img[ys, xs] = rng.uniform(0.5, 1.0, n)
    img = cv2.GaussianBlur(img, (0, 0), 1.8)
    return 80.0 + 3000.0 * img / img.max()


JITTER = np.array([(0, 0), (5, -3), (-4, 2), (3, 6), (0, 0), (-6, -5),
                   (2, 2), (-3, 4), (6, -1)])


@pytest.mark.parametrize('ref', ['BF', 'GREEN', 'auto'])
def test_any_reference_colour_places_every_colour_the_same(picture, ref):
    h, w = picture.shape
    bf, xy = cut(picture, jitter=JITTER)
    green, _ = cut(spots(h, w), jitter=JITTER)
    by = {'BF': bf, 'GREEN': green}
    pos, matched, pairs, words = seamless.match_positions(['BF', 'GREEN'], by.get, xy, ref)
    assert matched >= 8 and pairs >= 12, words
    assert (f'matched on {ref}' in words) if ref != 'auto' else ('BF + GREEN' in words)
    true = xy + JITTER
    err = (pos - pos.mean(0)) - (true - true.mean(0))
    assert np.abs(err).max() < 1.0, (ref, err)
    # Every colour stitched at those places: no shift between the colours,
    # each levelled on its own.
    base = seamless.Model(shape=(TH, TW), xy=pos, matched=matched, pairs=pairs)
    ib, mb = seamless.stitch(bf, xy, positions_from=base)
    ig, mg = seamless.stitch(green, xy, positions_from=base)
    assert ib.shape == ig.shape and np.allclose(mb.xy, mg.xy)
    assert np.allclose(mb.xy, pos)


def test_a_reference_with_nothing_to_match_falls_back_and_says_so(picture):
    rng = np.random.default_rng(9)
    bf, xy = cut(picture, jitter=JITTER)
    flat = [np.full((TH, TW), 300, np.uint16) for _ in bf]      # nothing in it
    noise = [(200 + rng.normal(0, 20, (TH, TW))).astype(np.uint16) for _ in bf]
    by = {'BF': bf, 'RED': flat, 'BLUE': noise}
    true = xy + JITTER
    for ref in ('RED', 'BLUE'):
        pos, matched, pairs, words = seamless.match_positions(['BF', ref], by.get, xy, ref)
        assert f'{ref} (the reference) matched' in words and 'matched on BF' in words, words
        err = (pos - pos.mean(0)) - (true - true.mean(0))
        assert np.abs(err).max() < 1.0
    # A colour that was not taken, and one missing tiles.
    pos, _m, _p, words = seamless.match_positions(['BF'], by.get, xy, 'GREEN')
    assert 'GREEN (the reference) was not taken here' in words and 'matched on BF' in words
    short = {'BF': bf, 'RED': bf[:-1]}
    pos, _m, _p, words = seamless.match_positions(['BF', 'RED'], short.get, xy, 'RED')
    assert 'not in every tile' in words
    # Nothing at all to match on: the stage's places.
    pos, matched, _p, words = seamless.match_positions(['RED'], {'RED': None}.get, xy, 'RED')
    assert matched == 0 and np.allclose(pos, xy) and 'placed by the stage' in words


def test_the_fine_structure_is_kept_out_to_the_mosaics_outer_edges(picture):
    """One row of tiles (no neighbour above or below): the band along the
    outer edges came out blurred (the fine structure's weight went to 0 in
    float32 there; seen in the videos of 18 Dec 2026). Every pixel covered
    by one tile alone must be that tile's pixel."""
    tiles, xy = cut(picture, rows=1, cols=2)
    img, m = seamless.stitch(tiles, xy, do_register=False, do_level=False)
    t0 = tiles[0].astype(np.float32)
    got = img[:, :STEP - 8].astype(np.float32)       # left of the overlap
    assert got.shape == t0[:, :STEP - 8].shape
    assert np.abs(got - t0[:, :STEP - 8]).max() <= 1.0
    # And the top and bottom rows across the whole mosaic keep their detail.
    for rows in (slice(0, 12), slice(-12, None)):
        band = img[rows].astype(np.float32)
        truth = picture[16:16 + TH, 16:16 + img.shape[1]][rows]
        hp = band - np.mean(band)
        ht = truth - np.mean(truth)
        assert float(np.corrcoef(hp.ravel(), ht.ravel())[0, 1]) > 0.97


def test_tiles_flattened_on_their_own_differ_by_one_factor_each_not_by_slopes(picture):
    """Well E11 of the run of 18 Dec 2026: Quark had flattened each of its
    two tiles against a level of its own (23 % apart). The step was taken
    for a tilt every tile shares, and showed as a broad gradient across the
    well. Flattened tiles: one factor per tile from the overlaps."""
    tiles, xy = cut(picture, rows=1, cols=2, gains=[1.0, 1.0 / 1.23])
    truth = picture[16:16 + TH, 16:16 + STEP + TW]
    # As raw tiles: the step becomes a slope across each tile.
    sloped, _ = seamless.stitch(tiles, xy, do_register=False)
    # As flattened tiles: one factor each.
    model = seamless.solve(tiles, xy, do_register=False, flat_tiles=True)
    assert model.levelled and model.order == 0 and model.coeffs.shape == (2, 1)
    assert np.exp(model.coeffs[1, 0] - model.coeffs[0, 0]) == pytest.approx(1.23, rel=0.02)
    img = seamless.blend(tiles, model).astype(np.float32)

    def trend(a):       # how the picture's ratio to the truth runs from left to right
        r = a[20:-20, 20:-20] / truth[20:-20, 20:-20]
        cols = r.mean(axis=0)
        return float(cols[-60:].mean() / cols[:60].mean() - 1.0)
    assert abs(trend(img)) < 0.01
    assert abs(trend(sloped.astype(np.float32))) > 0.04      # what it was
    # Raw tiles are levelled as before (slopes and the shared pattern).
    raw = seamless.solve(tiles, xy, do_register=False)
    assert raw.order == seamless.SHARED_ORDER
