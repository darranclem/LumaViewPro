"""Start under LIVE CHANNEL (multi_acquire): the order images are taken in,
holding them in memory and saving them as one OME-TIFF."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

tifffile = pytest.importorskip('tifffile')
import multi_acquire as ma  # noqa: E402


def test_slice_by_slice_and_colour_by_colour():
    planes = lambda ch, tile: [10.0, 20.0] if ch == 'BF' else [11.0, 21.0, 31.0]
    s = ma.steps(1, ['BF', 'GREEN'], planes, order='slice')
    assert [(c, zi) for _, _, c, zi, _ in s] == [
        ('BF', 0), ('GREEN', 0), ('BF', 1), ('GREEN', 1), ('GREEN', 2)]
    s = ma.steps(1, ['BF', 'GREEN'], planes, order='channel')
    assert [(c, zi) for _, _, c, zi, _ in s] == [
        ('BF', 0), ('BF', 1), ('GREEN', 0), ('GREEN', 1), ('GREEN', 2)]


def test_every_tile_at_a_timepoint_then_the_next():
    s = ma.steps(3, ['BF'], lambda ch, t: [5.0 + t], timepoints=2)
    assert [(t, tile, z) for t, tile, _, _, z in s] == [
        (0, 0, 5.0), (0, 1, 6.0), (0, 2, 7.0), (1, 0, 5.0), (1, 1, 6.0), (1, 2, 7.0)]


def test_in_words():
    assert ma.describe(['BF', 'RED'], 11, 9, 3, 60) == \
        '594 images: BF, RED, 11 z planes, 9 tiles, 3 timepoints every 60 s'
    assert ma.describe(['BF'], 1, 1, 1, 0) == '1 images: BF'


def test_kept_in_memory_and_saved(tmp_path):
    im = ma.ImageSet({'said': 'test'}, um_per_px=0.65)
    rng = np.random.default_rng(0)
    want = {}
    for t, tile, ch, zi, z in ma.steps(2, ['BF', 'GREEN'], lambda c, i: [1.0, 2.0, 3.0],
                                       timepoints=2):
        f = rng.integers(0, 4000, (64, 80), dtype=np.uint16)
        want[(tile, t, ch, zi)] = f
        im.add(f, tile, t, ch, zi, x_um=100.0 * tile, y_um=0.0, z_um=z, t_s=t)
    assert len(im) == 24 and im.channels == ['BF', 'GREEN']
    assert im.tiles == [0, 1] and im.timepoints == [0, 1]
    assert im.planes(1, 0, 'GREEN') == [0, 1, 2]
    path = str(tmp_path / 'x' / 'acq.ome.tiff')
    im.save(path)
    with tifffile.TiffFile(path) as tf:
        assert tf.is_ome and len(tf.series) == 2           # one image per tile
        data = tf.series[1].asarray()                       # tile 2: T C Z Y X
        assert data.shape == (2, 2, 3, 64, 80)
        assert np.array_equal(data[1, 1, 2], want[(1, 1, 'GREEN', 2)])
    with open(str(tmp_path / 'x' / 'acq.json')) as f:
        doc = json.load(f)
    assert doc['images'] == 24 and doc['said'] == 'test'
    assert im.saved_to == path


def test_float_frames_are_stored_as_16_bit():
    assert ma.storable(np.full((4, 4), 70000.0)).dtype == np.uint16
    with pytest.raises(ValueError):
        ma.storable(np.zeros((4, 4, 3)))


def test_tiles_are_walked_from_the_stage_outwards():
    grid = [(x * 100.0, y * 100.0) for y in (-1, 0, 1) for x in (-1, 0, 1)]
    order = ma.nearest_first(grid, (0.0, 0.0))
    assert order[0] == (0.0, 0.0) and sorted(order) == sorted(grid)
    steps_ = [abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(order, order[1:])]
    assert max(steps_) <= 100.0             # always to a neighbouring tile


def test_the_spiral_begins_where_the_stage_is_and_never_jumps():
    import acquisition as acq
    cx, cy = acq.STAGE_X_MAX_UM / 2, acq.STAGE_Y_MAX_UM / 2
    gen = acq.spiral_positions_unbounded(cx, cy, 1000.0, 1000.0, overlap_pct=10.0)
    pts = [next(gen) for _ in range(49)]
    assert pts[0] == (cx, cy)
    assert len(set(pts)) == 49
    for a, b in zip(pts, pts[1:]):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == pytest.approx(900.0)
    # it ends once the whole stage has been covered
    assert sum(1 for _ in acq.spiral_positions_unbounded(
        cx, cy, 20000.0, 20000.0)) < 200


def test_all_the_tiles_as_one_image():
    scene = (np.arange(300)[:, None] * 100 + np.arange(400)[None, :]).astype(np.uint16)
    # four tiles of 200 x 250 cut from the scene, overlapping
    cuts = [(0, 0), (150, 0), (0, 100), (150, 100)]
    tiles = [scene[y:y + 200, x:x + 250] for x, y in cuts]
    img, k = ma.mosaic(tiles, [(float(x), float(y)) for x, y in cuts])
    assert k == 1 and np.array_equal(img[:300, :400], scene)
    # only reduced when it would be too large to hold
    small, k = ma.mosaic(tiles, [(float(x), float(y)) for x, y in cuts],
                         max_pixels=300 * 400 / 4)
    assert k == 2 and small.shape[0] <= 152 and small.shape[1] <= 202


def test_where_tiles_lie_from_the_stage_positions():
    where = [(1000.0, 2000.0), (1100.0, 2000.0), (1000.0, 2050.0)]
    # the image moves 2 px against the stage per um (as on the microscope)
    A = [[-2.0, 0.0], [0.0, -2.0]]
    assert ma.tile_origins(where, A) == [(0.0, 0.0), (200.0, 0.0), (0.0, 100.0)]
    assert ma.tile_origins(where, None, um_per_px=0.5) == \
        [(0.0, 0.0), (200.0, 0.0), (0.0, 100.0)]


def test_saved_with_the_shading_divided_out(tmp_path):
    im = ma.ImageSet({}, um_per_px=1.0)
    im.add(np.full((32, 32), 1000, np.uint16), 0, 0, 'BF', 0)
    path = str(tmp_path / 'c.ome.tiff')
    im.save(path, gains={'BF': np.full((8, 8), 2.0, np.float32)})
    assert int(tifffile.imread(path).max()) == 500
    assert int(im.get(0, 0, 'BF', 0).max()) == 1000      # memory as taken


def test_tiles_are_blended_where_they_overlap():
    a = np.full((100, 100), 1000, np.uint16)
    b = np.full((100, 100), 2000, np.uint16)
    img, k = ma.mosaic([a, b], [(0.0, 0.0), (80.0, 0.0)])
    assert k == 1 and img.shape[1] >= 180
    row = img[50, :180].astype(int)
    assert row[10] == 1000 and row[170] == 2000
    seam = row[80:100]
    assert np.all(np.diff(seam) >= 0) and seam[0] < 1200 and seam[-1] > 1800
    assert np.abs(np.diff(row)).max() < 150          # a ramp, not a step


def test_the_view_shows_stored_pixels_when_zoomed_in():
    img = np.arange(4000 * 4000, dtype=np.uint32).reshape(4000, 4000).astype(np.uint16)
    part, rect = ma.view_of(img, max_side=1000)
    assert rect == (0, 0, 4000, 4000) and part.shape == (1000, 1000)
    part, rect = ma.view_of(img, (0.25, 0.75), 8.0, max_side=1000)
    assert rect == (750, 2750, 500, 500)
    assert np.array_equal(part, img[2750:3250, 750:1250])    # 1 : 1
    part, rect = ma.view_of(img, (0.0, 0.0), 4.0, max_side=1000)
    assert rect[:2] == (0, 0)                                 # kept inside
