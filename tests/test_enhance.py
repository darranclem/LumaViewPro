"""Denoising and darkfield + brightfield fusion (enhance.py), and both in
the data viewer's processing (data_viewer.process_run(denoise=, fuse=))."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

cv2 = pytest.importorskip('cv2')
tifffile = pytest.importorskip('tifffile')

import enhance  # noqa: E402
import well_file  # noqa: E402

GAIN, READ, OFFSET = 2.0, 6.0, 100.0


def _scene(h=512, w=512, bright=1500.0, floor=300.0):
    yy, xx = np.mgrid[0:h, 0:w]
    return (floor + bright * np.exp(-(((xx % 100) - 50) ** 2 + ((yy % 100) - 50) ** 2) / 200.0)
            + 150 * np.sin(xx / 23.0) ** 2)


def _camera(clean, seed=1):
    rng = np.random.default_rng(seed)
    noisy = rng.poisson(clean / GAIN) * GAIN + rng.normal(0, READ, clean.shape) + OFFSET
    return np.clip(noisy, 0, 4095).astype(np.uint16)


def _rmse(a, b):
    return float(np.sqrt(np.mean((a.astype(float) - b) ** 2)))


def test_the_noise_is_measured_from_the_picture():
    m = enhance.measure_noise(_camera(_scene()))
    assert m is not None
    assert 1.4 < m.a < 2.6            # photon noise: variance per count of value
    assert m.top == 4095.0


@pytest.mark.parametrize('bright,floor', [(1500.0, 300.0), (300.0, 30.0)])
def test_denoising_takes_most_of_the_noise_out_bright_or_dim(bright, floor):
    clean = _scene(bright=bright, floor=floor) + OFFSET
    noisy = _camera(clean - OFFSET)
    d, words = enhance.denoiser(noisy, 'normal')
    assert d is not None and words == ''
    out = d.apply(noisy)
    assert out.dtype == noisy.dtype and out.shape == noisy.shape
    assert _rmse(out, clean) < 0.45 * _rmse(noisy, clean)
    # stronger takes more noise out of flat parts; off changes nothing
    assert enhance.denoiser(noisy, 'off')[0] is None


def test_one_denoiser_serves_every_timepoint_and_keeps_the_empty_canvas():
    first = _camera(_scene(), seed=1)
    d, _ = enhance.denoiser(first, 'normal')
    later = _camera(_scene() * 1.3, seed=2)
    later[:20, :] = 0                       # (outside a stitched well)
    out = d.apply(later)
    assert np.all(out[:20, :] == 0)
    assert _rmse(out[40:], _scene()[40:] * 1.3 + OFFSET) < \
        0.5 * _rmse(later[40:], _scene()[40:] * 1.3 + OFFSET)


def test_a_flat_or_tiny_picture_is_left_as_it_is():
    assert enhance.denoiser(np.full((40, 40), 500, np.uint16), 'normal')[0] is None
    assert enhance.denoiser(np.full((300, 300), 500, np.uint16), 'normal')[0] is None


def test_darkfield_detail_is_fused_into_brightfield():
    h = w = 256
    yy, xx = np.mgrid[0:h, 0:w]
    bf = (2000 - 600 * np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / 3000.0)).astype(np.uint16)
    # fine scattering detail that brightfield does not show
    df = (200 + 1500 * (((xx // 4) + (yy // 4)) % 2) * (xx > 128)).astype(np.uint16)
    out = enhance.fuse(bf, df)
    assert out.dtype == bf.dtype and out.shape == bf.shape
    hp = lambda a: a.astype(float) - cv2.GaussianBlur(a.astype(np.float32), (0, 0), 3)  # noqa: E731
    right, left = (slice(None), slice(140, None)), (slice(None), slice(0, 110))
    assert np.std(hp(out)[right]) > 5 * np.std(hp(bf)[right])     # the detail is in
    assert np.std(hp(out)[left]) < 0.2 * np.std(hp(out)[right])  # and only where it is
    # brightfield's light and shade (the coarse level) stay
    assert abs(float(out[:, :100].mean()) - float(bf[:, :100].mean())) < 0.1 * float(bf.mean())
    assert np.array_equal(enhance.fuse(bf, df, strength=0.0).astype(int) // 8,
                          enhance.fuse(bf, np.zeros_like(df), strength=0.0).astype(int) // 8)
    assert enhance.fuse_base(['BF', 'DF', 'GREEN']) == 'BF'
    assert enhance.fuse_base(['PC', 'DF']) == 'PC'
    assert enhance.fuse_base(['BF', 'GREEN']) is None


def test_composites_take_the_fused_picture_instead_of_its_two():
    w = well_file.composite_weights(['BF', 'DF', enhance.FUSED, 'GREEN'])
    assert w['BF'] == 0.0 and w['DF'] == 0.0
    assert w[enhance.FUSED] == pytest.approx(well_file.TRANSMITTED_SHARE)
    assert w['GREEN'] == pytest.approx(1 - well_file.TRANSMITTED_SHARE)
    assert well_file.fused_parts(['PC', 'DF', 'BF+DF']) == {'PC', 'DF'}
    assert well_file.fused_parts(['BF', 'DF']) == set()
    assert well_file.rgb_of(enhance.FUSED) == (1.0, 1.0, 1.0)


def test_processing_denoises_and_adds_the_fused_channel(tmp_path):
    import data_viewer as dv
    import test_data_viewer as T
    run = T.make_run(str(tmp_path / 'run'), 'position', timepoints=2, planes=1,
                     channels=('BF', 'DF', 'GREEN'))
    cat = dv.open_folder(run)
    out = dv.process_run(cat, str(tmp_path / 'out'), ['BF', 'DF', 'GREEN'], shading=False,
                         even=False, petals=False, denoise='normal', fuse=True)
    doc = json.load(open(os.path.join(out, dv.PROCESSED_FILE), encoding='utf-8'))
    assert doc['denoise'] == 'normal' and doc['fused_bf_df'] is True
    assert set(doc['denoised']) >= {f'{g}/{c}' for g in cat.groups for c in ('BF', 'DF', 'GREEN')}
    rec = doc['files'][0]
    assert rec['colours'] == ['BF', 'DF', 'GREEN', enhance.FUSED]
    lapses = {r['colour'] for r in doc['timelapses']}
    assert enhance.FUSED in lapses
    for r in doc['composite_timelapses']:
        with tifffile.TiffFile(os.path.join(out, *r['file'].split('/'))) as tf:
            n_c = tf.imagej_metadata.get('channels')
        assert n_c == 2                     # BF+DF and GREEN, not BF and DF too
    # carrying on with other settings is refused
    with pytest.raises(ValueError):
        dv.process_run(cat, out, ['BF', 'DF', 'GREEN'], shading=False, even=False,
                       petals=False, denoise='off', fuse=True, carry_on=True)
