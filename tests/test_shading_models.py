"""Shading models fitted to one image (shading_models): linear, curved,
circular and smooth, to the whole image or to marks; shading measured from
overlapping fields; correcting a folder of images afterwards."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

cv2 = pytest.importorskip('cv2')
import shading_models as sm  # noqa: E402

H, W = 480, 640
yy, xx = np.mgrid[0:H, 0:W]


def scene(light, seed=0, cells=True):
    rng = np.random.default_rng(seed)
    s = np.full((H, W), 2000.0)
    if cells:                       # bright blobs on the background
        for _ in range(40):
            cy, cx = rng.integers(0, H), rng.integers(0, W)
            s += 3000 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 6.0 ** 2))
    s += rng.normal(0, 20, (H, W))
    return np.clip(s * light, 0, 65535).astype(np.uint16)


def norm(g):
    return (g / g.mean()).astype(np.float32)


LINEAR = norm(1.0 + 0.4 * xx / W - 0.2 * yy / H)
CIRCULAR = norm(1.0 - 0.45 * (((xx - 380) ** 2 + (yy - 220) ** 2) / 400.0 ** 2))


def err(model, light):
    return float(np.abs(sm.gain(model, (H, W)) - light).max())


def test_linear_and_curved_from_the_whole_image():
    img = scene(LINEAR)
    assert err(sm.model_for(img, 'linear'), LINEAR) < 0.02
    assert err(sm.model_for(img, 'curved'), LINEAR) < 0.03
    assert sm.unevenness(sm.divide(img, sm.gain(sm.model_for(img, 'linear'),
                                                 img.shape))) < 0.25 * sm.unevenness(img)


def test_circular_finds_its_centre():
    img = scene(CIRCULAR, seed=2)
    m = sm.model_for(img, 'circular')
    assert err(m, CIRCULAR) < 0.03
    cu, cv = m['centre_uv']
    # centre at (380, 220) px of 640 x 480: in fractions (0.594, 0.458)
    assert (0.5 + cu * 320 / W, 0.5 + cv * 320 / H) == pytest.approx((0.594, 0.458), abs=0.02)


def test_marks_on_the_background():
    img = scene(CIRCULAR, seed=3, cells=False)
    marks = [(fx, fy) for fx in (0.1, 0.5, 0.9) for fy in (0.1, 0.5, 0.9)]
    for kind in ('linear', 'circular', 'smooth', 'curved'):
        m = sm.model_for(img, kind, marks)
        assert m['source'] == '9 marks'
    assert err(sm.model_for(img, 'circular', marks), CIRCULAR) < 0.03
    # a smooth surface is right between the marks (outside it can only guess)
    g = sm.gain(sm.model_for(img, 'smooth', marks), (H, W))
    inner = (slice(int(0.1 * H), int(0.9 * H)), slice(int(0.1 * W), int(0.9 * W)))
    assert float(np.abs(g[inner] / g[inner].mean()
                        - CIRCULAR[inner] / CIRCULAR[inner].mean()).max()) < 0.06
    with pytest.raises(sm.FitError):
        sm.model_for(img, 'curved', marks[:4])
    # the centre given by the first mark
    m = sm.model_for(img, 'circular', [(380 / W, 220 / H)] + marks,
                     centre_from_first_mark=True)
    assert err(m, CIRCULAR) < 0.03


def test_overlapping_fields():
    rng = np.random.default_rng(1)
    h = w = 600
    step = 360
    big = cv2.GaussianBlur(rng.random((h + 3 * step, w + 3 * step)).astype(np.float32), (0, 0), 4)
    big = 1000 + 3000 * (big - big.min()) / (big.max() - big.min())
    y, x = np.mgrid[0:h, 0:w]
    light = norm((1 + 0.5 * np.exp(-((x - 250) ** 2 + (y - 330) ** 2) / (2 * 180. ** 2)))
                 * (1 - 0.2 * x / w))
    tiles, where = [], []
    for j in range(3):
        for i in range(3):
            tiles.append((big[j * step:j * step + h, i * step:i * step + w] * light)
                         .astype(np.uint16))
            where.append((i * step, j * step))
    shifts = {}
    for a in range(9):
        for b in range(a + 1, 9):
            # what is at q in tile a is at q - (offset of b - offset of a) in b
            pred = (where[a][0] - where[b][0], where[a][1] - where[b][1])
            got = sm.pair_shift(tiles[a], tiles[b], pred)
            if got is not None:
                assert got[:2] == pytest.approx(pred, abs=3)
                shifts[(a, b)] = got[:2]
    assert len(shifts) >= 12
    m = sm.from_overlaps(tiles, shifts)
    g = sm.gain(m, (h, w))
    assert float(np.sqrt(((g - light) ** 2).mean())) < 0.02


def test_correcting_a_folder(tmp_path):
    tifffile = pytest.importorskip('tifffile')
    src = tmp_path / 'run'
    (src / 'A1').mkdir(parents=True)
    stack = np.stack([scene(LINEAR, seed=k) for k in range(3)])
    tifffile.imwrite(src / 'A1' / 'A1_1_t0001.ome.tiff', stack, ome=True,
                     photometric='minisblack', metadata={'axes': 'ZYX'})
    (src / 'A1' / 'A1_1_t0001.json').write_text('{"x": 1}')
    tifffile.imwrite(src / 'single.tiff', scene(LINEAR, seed=9))
    (src / 'experiment.json').write_text('{}')
    rec = sm.correct_folder(str(src), 'linear')
    out = rec['out_dir']
    assert out == os.path.join(str(src), 'shading_models', 'linear')
    fixed = tifffile.imread(os.path.join(out, 'A1', 'A1_1_t0001.ome.tiff'))
    assert fixed.shape == stack.shape and fixed.dtype == np.uint16
    assert sm.unevenness(fixed[1]) < 0.25 * sm.unevenness(stack[1])
    assert os.path.exists(os.path.join(out, 'A1', 'A1_1_t0001.json'))
    assert os.path.exists(os.path.join(out, 'experiment.json'))
    with open(os.path.join(out, 'shading.json')) as f:
        doc = json.load(f)
    assert len(doc['files']) == 2 and doc['each_image_fitted']
    # the same map for every image; the originals untouched
    g = sm.gain(sm.model_for(stack[0], 'linear'), (H, W))
    rec = sm.correct_folder(str(src), 'linear', fixed_gain=g)
    assert rec['out_dir'].endswith(os.path.join('shading_models', 'map'))
    assert np.array_equal(tifffile.imread(src / 'A1' / 'A1_1_t0001.ome.tiff'), stack)


def test_shading_from_the_tiles_that_were_taken():
    # one image only: a curved surface fitted to its own background
    g, how = sm.from_tiles([scene(LINEAR)])
    assert 'curved surface' in how
    assert float(np.abs(sm._resize(g, (H, W)) - LINEAR).max()) < 0.04
    # Quark's routine when there are four or more
    calls = []

    def quark(tiles):
        calls.append(len(tiles))
        return LINEAR.copy(), {'fields_used': len(tiles), 'split_half_rms': 0.01}
    g, how = sm.from_tiles([scene(LINEAR, seed=k) for k in range(4)], None, quark)
    assert calls == [4] and how.startswith('Quark') and 'known to 1.0 %' in how
    # ... and when Quark refuses, the next way
    def refuses(tiles):
        raise RuntimeError('the two halves disagree')
    g, how = sm.from_tiles([scene(LINEAR, seed=k) for k in range(4)], None, refuses)
    assert 'curved surface' in how and 'two halves disagree' in how


def test_dark_tiles_and_impossible_maps_are_not_used():
    # A well at low magnification (acquisition of 2026-12-10): one tile
    # has the light, its neighbours are nearly dark.
    lit = scene(LINEAR, seed=1)
    dark = [(scene(LINEAR, seed=k) // 20).astype(np.uint16) for k in range(2, 6)]
    tiles = dark[:2] + [lit] + dark[2:]
    assert sm.lit_tiles(tiles) == [2]
    seen = []

    def quark(ts):
        seen.append(len(ts))
        return np.ones((H, W), np.float32), {}
    g, how = sm.from_tiles(tiles, None, quark)
    assert seen == []                       # one lit tile: Quark not asked
    assert '1 lit image' in how and not sm.implausible(g)
    # A map no illumination can have is refused, whoever measured it.
    wild = np.ones((H, W), np.float32)
    wild[:100, :100] = 400.0
    assert 'vary' in sm.implausible(wild)
    assert sm.implausible(LINEAR) == ''
    g, how = sm.from_tiles([scene(LINEAR, seed=k) for k in range(4)], None,
                           lambda ts: (wild, {}))
    assert 'curved surface' in how and 'Quark' in how
    with pytest.raises(sm.FitError):
        sm.from_tiles([np.zeros((H, W), np.uint16)] * 3)
