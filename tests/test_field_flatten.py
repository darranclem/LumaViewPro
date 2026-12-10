"""Quark's field flattening and BaSiC shading through quark_stitch (the
PyO3 module quark_tiles): pictures of any kind, the range kept or clipped,
copies of files and folders, and what is read from this app's run files.

The Quark tests skip themselves when the compiled module is absent or older
than these functions."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import quark_stitch  # noqa: E402

_mod = quark_stitch._load()
needs_quark = pytest.mark.skipif(
    _mod is None or not hasattr(_mod, 'field_illumination'),
    reason='the Quark module with field_illumination is not installed')

H, W = 360, 480


def _scene(seed, h=H, w=W):
    """Small bright and dark specks on a plain background (a sparse
    specimen), mean about 1."""
    rng = np.random.default_rng(seed)
    s = np.ones((h, w), np.float32)
    for _ in range(60):
        y, x = rng.integers(8, h - 8), rng.integers(8, w - 8)
        s[y - 3:y + 3, x - 3:x + 3] *= rng.uniform(0.6, 1.4)
    return s


def _vignette(h=H, w=W, depth=0.5):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    return (1.0 - depth * r2 / 2).astype(np.float32)


def _spread(img, mask_lo=0.05):
    """(p95 - p5) / median of a picture smoothed over 24 px blocks."""
    h, w = img.shape
    b = 24
    small = img[:h // b * b, :w // b * b].reshape(h // b, b, w // b, b).mean(axis=(1, 3))
    lo, hi, mid = np.percentile(small, [5, 95, 50])
    return (hi - lo) / mid


@needs_quark
def test_lens_vignetting_is_flattened_with_the_curve_shape():
    img = np.clip(2000 * _scene(1) * _vignette(), 0, 4095).astype(np.uint16)
    fixed, info = quark_stitch.flatten_field(img, model='curve')
    assert info['model'] == 'curve' and info['model_asked_for'] == 'curve'
    assert fixed.dtype == np.uint16 and fixed.shape == img.shape
    assert _spread(fixed.astype(np.float32)) < 0.4 * _spread(img.astype(np.float32))
    assert fixed.max() <= 4095          # 12-bit stays 12-bit
    assert info['spread_after'] < info['spread_before']


@needs_quark
def test_circular_shading_about_an_off_centre_spot_with_the_rings_shape():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot(xx - 300, yy - 150)
    light = 0.45 + 0.55 * np.exp(-(r / 140.0) ** 2)
    img = np.clip(3000 * _scene(2) * light, 0, 4095).astype(np.uint16)
    fixed, info = quark_stitch.flatten_field(img, model='rings')
    assert info['model'] == 'rings'
    sx, sy = info['bright_spot_px']
    assert abs(sx - 300) < 40 and abs(sy - 150) < 40
    assert _spread(fixed.astype(np.float32)) < 0.5 * _spread(img.astype(np.float32))


@needs_quark
def test_strength_divides_out_part_of_the_illumination():
    img = np.clip(2000 * _scene(3) * _vignette(), 0, 4095).astype(np.uint16)
    none, i0 = quark_stitch.flatten_field(img, model='curve', strength=0.0)
    half, _ = quark_stitch.flatten_field(img, model='curve', strength=0.5)
    full, _ = quark_stitch.flatten_field(img, model='curve', strength=1.0)
    s = [_spread(x.astype(np.float32)) for x in (none, half, full)]
    assert s[0] > s[1] > s[2]
    assert abs(i0['strength']) < 1e-6


@needs_quark
def test_any_picture_uint8_float_colour_and_stack():
    base = 150 * _scene(4) * _vignette()
    u8 = np.clip(base, 0, 255).astype(np.uint8)
    out, _ = quark_stitch.flatten_field(u8)
    assert out.dtype == np.uint8 and out.shape == u8.shape
    f32 = (base * 10).astype(np.float32)
    out, _ = quark_stitch.flatten_field(f32)
    assert out.dtype == np.float32
    rgb = np.stack([u8, u8, u8], axis=2)
    out, info = quark_stitch.flatten_field(rgb)
    assert out.shape == rgb.shape and len(info['planes']) == 3
    stack = np.stack([u8.astype(np.uint16) * 10] * 2)
    out, info = quark_stitch.flatten_field(stack)
    assert out.shape == stack.shape and len(info['planes']) == 2


@needs_quark
def test_the_illumination_kept_corrects_like_flattening():
    img = np.clip(2000 * _scene(5) * _vignette(), 0, 4095).astype(np.uint16)
    factor, info = quark_stitch.field_illumination(img, model='curve')
    assert factor.shape == img.shape and factor.dtype == np.float32
    # the correction alone, never scaled: as flattening without the range fit
    assert info['scale_to_stay_in_range'] == 1.0 and info['range_fit'] is False
    fixed, _ = quark_stitch.flatten_field(img, model='curve', fit_range=False)
    by_factor = np.clip(np.rint(img * factor.astype(np.float64)), 0, 4095)
    assert np.abs(by_factor - fixed).max() <= 1
    # corners brightened, middle about kept
    assert factor[0, 0] > factor[H // 2, W // 2]
    # what the live view does with the kept factor (OpenCV), at the camera's top
    live = quark_stitch.apply_factor(img, factor, top=4095)
    assert live.dtype == np.uint16 and live.max() <= 4095
    assert np.abs(live.astype(int) - by_factor).max() <= 1


def test_a_kept_factor_is_applied_in_the_pictures_own_type():
    f = np.full((4, 5), 1.5, dtype=np.float32)
    f[0, 0] = 100.0
    u8 = quark_stitch.apply_factor(np.full((4, 5), 100, np.uint8), f)
    assert u8.dtype == np.uint8 and u8[1, 1] == 150 and u8[0, 0] == 255
    u16 = quark_stitch.apply_factor(np.full((4, 5), 1000, np.uint16), f)
    assert u16.dtype == np.uint16 and u16[1, 1] == 1500 and u16[0, 0] == 65535
    fl = quark_stitch.apply_factor(np.full((4, 5), 2.0, np.float32), f)
    assert fl.dtype == np.float32 and fl[1, 1] == 3.0
    with pytest.raises(ValueError):
        quark_stitch.apply_factor(np.zeros((3, 3), np.uint16), f)


@needs_quark
def test_bad_shape_name():
    with pytest.raises(ValueError):
        quark_stitch.flatten_field(np.ones((100, 100), np.uint16), model='nope')


@needs_quark
def test_basic_flat_field_with_the_dark_field_asked_for():
    # Fields of different brightness (as real fields are: with every field
    # equally bright, a flat field and a dark field cannot be told apart).
    # The dark field is only an estimate from these fields (the app stores
    # the flat field alone), so only its shape and use are checked here.
    rng = np.random.default_rng(0)
    flat_true = _vignette(depth=0.6)
    flat_true = flat_true / flat_true.mean()
    frames = [np.clip(rng.uniform(800, 2500) * _scene(10 + k) * flat_true + 100.0,
                      0, 65535).astype(np.uint16) for k in range(24)]
    flat, dark, info = quark_stitch.shading_from_fields(frames, darkfield=True)
    assert flat.shape == (H, W) and dark.shape == (H, W)
    assert np.isfinite(dark).all() and info['darkfield'] is True
    assert abs(float(flat.mean()) - 1.0) < 0.02
    assert np.percentile(np.abs(flat / flat_true - 1), 95) < 0.15
    assert info['fields_used'] == 24
    # the fields it was measured from come out even
    fixed = (frames[0] - dark) / flat
    assert _spread(fixed) < 0.15 * _spread(frames[0].astype(np.float32))


@needs_quark
def test_basic_without_a_dark_field_recovers_the_flat_field():
    rng = np.random.default_rng(1)
    flat_true = _vignette(depth=0.6)
    flat_true = flat_true / flat_true.mean()
    frames = [np.clip(rng.uniform(800, 2500) * _scene(40 + k) * flat_true, 0, 65535)
              .astype(np.uint16) for k in range(24)]
    flat, dark, info = quark_stitch.shading_from_fields(frames, darkfield=False)
    assert not dark.any() and info['darkfield'] is False
    assert np.percentile(np.abs(flat / flat_true - 1), 95) < 0.08


@needs_quark
def test_flatten_file_writes_a_copy_in_field_flattened(tmp_path):
    import tifffile
    img = np.clip(2000 * _scene(6) * _vignette(), 0, 4095).astype(np.uint16)
    src = tmp_path / 'stitched_BF.tiff'
    tifffile.imwrite(str(src), img)
    out, info = quark_stitch.flatten_file(str(src), model='curve')
    assert out == str(tmp_path / quark_stitch.FLATTEN_OUT / 'stitched_BF.tiff')
    assert os.path.exists(out)
    assert np.array_equal(tifffile.imread(str(src)), img)      # original kept
    with open(quark_stitch._record_path(out), encoding='utf-8') as f:
        rec = json.load(f)
    assert rec['model_asked_for'] == 'curve' and 'spread' in rec['summary']
    assert rec['flattened'] == 1 and info['planes_flattened'] == 1
    with pytest.raises(ValueError, match='original'):
        quark_stitch.flatten_file(str(src), out_path=str(src))


@needs_quark
def test_a_flattened_tile_is_not_a_colour_of_its_tile_scan(tmp_path):
    import tifffile
    for k in range(4):
        tifffile.imwrite(str(tmp_path / f'tile_{k:04d}_BF.tiff'),
                         np.clip(2000 * _scene(60 + k) * _vignette(), 0, 4095)
                         .astype(np.uint16))
    before = quark_stitch.scan(str(tmp_path))['channels']
    quark_stitch.flatten_file(str(tmp_path / 'tile_0000_BF.tiff'))
    assert quark_stitch.scan(str(tmp_path))['channels'] == before


def _two_colour_ome(path, images=2):
    """An OME-TIFF of ``images`` images (BF and GREEN, CYX) with a pixel
    size, as this app and other software write them."""
    import tifffile
    with tifffile.TiffWriter(str(path), ome=True) as tw:
        for k in range(images):
            a = np.stack([np.clip(2000 * _scene(20 + 2 * k + c) * _vignette(), 0, 4095)
                          for c in range(2)]).astype(np.uint16)
            tw.write(a, metadata={'axes': 'CYX', 'Name': f'tile {k}',
                                  'PhysicalSizeX': 0.5, 'PhysicalSizeY': 0.5,
                                  'Channel': {'Name': ['BF', 'GREEN']}})


@needs_quark
def test_a_flattened_copy_keeps_every_image_its_axes_names_and_pixel_size(tmp_path):
    import tifffile
    src = tmp_path / 'two.ome.tiff'
    _two_colour_ome(src)
    out, info = quark_stitch.flatten_file(str(src))
    with tifffile.TiffFile(str(src)) as a, tifffile.TiffFile(out) as b:
        assert [(s.axes, s.shape) for s in a.series] == \
            [(s.axes, s.shape) for s in b.series]
        got = quark_stitch._ome_images(b)
    assert [g['channels'] for g in got] == [['BF', 'GREEN']] * 2
    assert all(float(g['meta']['PhysicalSizeX']) == 0.5 for g in got)
    assert [g['meta']['Name'] for g in got] == ['tile 0', 'tile 1']
    assert info['planes_flattened'] == 4
    assert 'planes flattened' in quark_stitch.describe_flatten(info)


@needs_quark
def test_a_folder_copy_flattens_only_the_colours_chosen(tmp_path):
    import tifffile
    run = tmp_path / 'run'
    run.mkdir()
    _two_colour_ome(run / 'two.ome.tiff', images=1)
    (run / 'two.json').write_text('{"what": "the position"}')
    rec = quark_stitch.flatten_folder(str(run), colours=['BF'])
    done = rec['corrected']['two.ome.tiff']
    assert done['flattened'] == 1 and done['copied_as_they_are'] == 1
    src = tifffile.imread(str(run / 'two.ome.tiff'))
    out = tifffile.imread(os.path.join(rec['out_dir'], 'two.ome.tiff'))
    assert np.array_equal(out[1], src[1]) and not np.array_equal(out[0], src[0])
    assert os.path.exists(os.path.join(rec['out_dir'], 'two.json'))
    assert rec['scaled_to_stay_in_range'] is False
    # a colour the folder does not have: nothing copied
    other = quark_stitch.flatten_folder(str(run), out_dir=str(tmp_path / 'x'),
                                        colours=['RED'])
    assert not other['corrected']
    with pytest.raises(ValueError, match='originals'):
        quark_stitch.flatten_folder(str(run), out_dir=str(run))


@needs_quark
def test_one_picture_is_kept_in_range_frames_of_a_run_are_clipped_and_counted():
    img = np.clip(3000 * _scene(7) * _vignette(depth=0.9), 0, 4095).astype(np.uint16)
    img[20:40, 20:40] = 3900            # something bright in a dim corner
    fit, fi = quark_stitch.flatten_field(img, model='curve')
    raw, ri = quark_stitch.flatten_field(img, model='curve', fit_range=False)
    assert fi['range_fit'] is True and fi['scale_to_stay_in_range'] < 1
    assert fit.max() <= 4095
    assert ri['range_fit'] is False and ri['scale_to_stay_in_range'] == 1.0
    assert ri['clipped_samples'] > 0 and raw.max() == 4095
    assert 'scaled to' in quark_stitch.describe_flatten(fi)
    assert 'clipped' in quark_stitch.describe_flatten(ri)
    # the planes of a stack are never scaled (they stay comparable)
    _, si = quark_stitch.flatten_field(np.stack([img, img]), model='curve')
    assert all(p['scale_to_stay_in_range'] == 1.0 for p in si['planes'])
    assert si['clipped_samples'] == 2 * ri['clipped_samples']


@needs_quark
def test_an_8_bit_picture_and_a_floating_point_one():
    u8 = np.clip(200 * _scene(8) * _vignette(), 0, 255).astype(np.uint8)
    out, info = quark_stitch.flatten_field(u8, model='curve')
    assert out.dtype == np.uint8 and info['top'] == 255.0
    assert _spread(out.astype(np.float32)) < 0.5 * _spread(u8.astype(np.float32))
    f = (_scene(9) * _vignette()).astype(np.float32) * 0.5       # about 0..0.7
    out, info = quark_stitch.flatten_field(f, model='curve')
    assert out.dtype == np.float32 and info['top'] is None
    assert len(np.unique(out[:40, :40])) > 100      # fractions, not rounded
    assert _spread(out) < 0.5 * _spread(f)
    with pytest.raises(ValueError, match='negative'):
        quark_stitch.flatten_field(f - 0.6)
    with pytest.raises(ValueError):
        quark_stitch.flatten_field(u8, strength=float('nan'))
    with pytest.raises(ValueError):
        quark_stitch.flatten_field(u8, model=['rings'])


@needs_quark
def test_a_big_picture_is_measured_on_a_reduced_copy(monkeypatch):
    monkeypatch.setattr(quark_stitch, 'MEASURE_SIDE', 240)
    img = np.clip(2000 * _scene(11) * _vignette(), 0, 4095).astype(np.uint16)
    out, info = quark_stitch.flatten_field(img, model='curve', fit_range=False)
    assert info['measured_on'] == [240, 180] and out.shape == img.shape
    assert _spread(out.astype(np.float32)) < 0.4 * _spread(img.astype(np.float32))


@needs_quark
def test_basic_reads_this_apps_files_and_not_the_copies_made_from_them(tmp_path):
    import shutil

    import well_file
    rng = np.random.default_rng(5)
    flat_true = _vignette(depth=0.6)
    s = well_file.RunSaver(str(tmp_path), 'position', um_per_px=0.5)
    for k in range(10):
        for ch, base in (('BF', 2000), ('GREEN', 700)):
            img = np.clip(rng.uniform(0.6, 1.4) * base * _scene(80 + k) * flat_true,
                          0, 4095).astype(np.uint16)
            s.save(img, well='A1', site=f'TA{k + 1}', z_index=1, channel=ch,
                   timepoint=1, x_um=float(k), y_um=0.0, z_um=100.0, t_s=1.0,
                   exposure_ms=5)
        s.end_position()
    s.close()
    docs = quark_stitch._run_docs(str(tmp_path))
    assert len(docs) == 10
    assert {'BF', 'GREEN'} <= set(quark_stitch._folder_channels(str(tmp_path), docs))
    got = quark_stitch.basic_folder(str(tmp_path), channels=['BF'])
    flat, dark, info = got['BF']
    assert flat.shape == (H, W) and dark is None
    assert info['fields_used'] == 10 and info['images_found'] == 10
    assert np.percentile(np.abs(flat / (flat_true / flat_true.mean()) - 1), 95) < 0.15
    assert 'BaSiC flat field' in quark_stitch.describe_basic(info)
    # copies made from the folder's images are not read as more fields
    for sub in (quark_stitch.FLATTEN_OUT, quark_stitch.SHADING_OUT):
        shutil.copytree(tmp_path / 'A1', tmp_path / sub / 'A1')
    assert len(quark_stitch._run_docs(str(tmp_path))) == 10


def test_copies_and_stitched_pictures_are_not_tiles(tmp_path):
    import tifffile
    z = np.zeros((8, 8), np.uint16)
    for rel in ('tile_0000_BF.tiff', 'tile_0001_BF.tiff', 'stitched_BF.tiff',
                'tile_0000_BF_flattened.tif', 'field_flattened/tile_0000_BF.tiff',
                'quark/tile_0000_BF.tiff', 'shading_corrected/tile_0000_BF.tiff'):
        p = tmp_path / rel
        p.parent.mkdir(exist_ok=True)
        tifffile.imwrite(str(p), z)
    got = sorted(os.path.relpath(p, tmp_path)
                 for p in quark_stitch._tile_files(str(tmp_path), 'BF'))
    assert got == ['tile_0000_BF.tiff', 'tile_0001_BF.tiff']


def test_how_a_folder_was_saved_is_read_from_its_records(tmp_path):
    assert quark_stitch.saved_corrected(str(tmp_path)) == ''
    exp = tmp_path / 'experiment.json'
    exp.write_text(json.dumps({'run': {'shading': 'flatten'}}))
    assert quark_stitch.saved_corrected(str(tmp_path)) == 'flatten'
    exp.write_text(json.dumps({'run': {'shading': 'auto'}}))     # raw kept
    assert quark_stitch.saved_corrected(str(tmp_path)) == ''
    (tmp_path / 'tile_scan.json').write_text(json.dumps({'shading_applied': True}))
    assert quark_stitch.saved_corrected(str(tmp_path)) == 'reference'


def test_range_top_and_a_correction_applied_in_strips(monkeypatch):
    import cv2
    assert quark_stitch.range_top(np.zeros((2, 2), np.uint8)) == 255
    assert quark_stitch.range_top(np.full((2, 2), 4095, np.uint16)) == 4095
    assert quark_stitch.range_top(np.full((2, 2), 4096, np.uint16)) == 65535
    assert quark_stitch.range_top(np.zeros((2, 2), np.float32)) is None
    rng = np.random.default_rng(0)
    img = rng.integers(0, 4000, size=(90, 160)).astype(np.uint16)
    small = (1.0 + rng.random((9, 16))).astype(np.float32)
    monkeypatch.setattr(quark_stitch, '_STRIP_SAMPLES', 160 * 7)    # 7 rows
    out, clipped = quark_stitch.apply_correction(img, small)
    whole = cv2.resize(small, (160, 90), interpolation=cv2.INTER_LINEAR)
    want = img * whole.astype(np.float64)
    assert out.dtype == np.uint16 and out.max() <= 4095
    assert np.abs(out.astype(float) - np.clip(np.rint(want), 0, 4095)).max() <= 1
    expected = int((want > 4095).sum())
    assert expected > 0 and abs(clipped - expected) <= max(2, expected // 100)
    with pytest.raises(ValueError):
        quark_stitch.apply_correction(img, np.ones((100, 200), np.float32))


def test_bad_strengths_and_shapes_are_refused():
    for bad in (float('nan'), float('inf'), 'x', None):
        with pytest.raises(ValueError):
            quark_stitch._strength(bad)
    assert quark_stitch._strength(5) == quark_stitch.MAX_STRENGTH
    with pytest.raises(ValueError):
        quark_stitch._model_arg(['rings'])
    with pytest.raises(ValueError):
        quark_stitch._model_arg('nope')
    assert quark_stitch._model_arg('Auto') is None
    assert quark_stitch._model_arg('rings') == 'rings'


def test_models_and_words():
    keys = [k for k, _ in quark_stitch.FLAT_MODELS]
    assert keys[0] == 'auto' and {'curve', 'rings', 'adaptive'} <= set(keys)
    text = quark_stitch.describe_flatten({'model': 'rings', 'spread_before': 0.5,
                                          'spread_after': 0.05, 'strength': 1.0})
    assert 'Circular' in text and '50 %' in text
    assert 'automatically' not in text
    text = quark_stitch.describe_flatten({'model': 'curve', 'model_asked_for': 'auto',
                                          'spread_before': 0.2, 'spread_after': 0.02,
                                          'strength': 0.5})
    assert 'chosen automatically' in text and 'strength 50 %' in text
    # the words fit the pulldown of a narrow panel
    assert max(len(label) for _, label in quark_stitch.FLAT_MODELS) <= 32


def test_too_dark_is_judged_on_camera_pictures_only():
    assert quark_stitch.too_dark(np.full((50, 60), 2, np.uint8))
    assert quark_stitch.too_dark(np.full((50, 60), 9, np.uint16))
    assert quark_stitch.too_dark(np.full((50, 60), 10, np.uint8)) == ''
    assert quark_stitch.too_dark(np.full((50, 60), 0.01, np.float32)) == ''


@needs_quark
def test_a_picture_too_dark_is_not_measured_from_noise():
    rng = np.random.default_rng(3)
    dark = rng.integers(0, 5, size=(H, W)).astype(np.uint8)       # LED far too low
    with pytest.raises(ValueError, match='too dark'):
        quark_stitch.field_illumination(dark, model='curve')
    with pytest.raises(ValueError, match='too dark'):
        quark_stitch.flatten_field(dark)
    # a colour picture with one dark colour: that colour is left as it is
    lit = np.clip(150 * _scene(4) * _vignette(), 0, 255).astype(np.uint8)
    rgb = np.stack([lit, lit, dark], axis=2)
    fixed, info = quark_stitch.flatten_field(rgb, model='curve')
    assert np.array_equal(fixed[:, :, 2], dark)
    assert 'too dark' in info['planes'][2]['error'] and 'error' not in info
    assert _spread(fixed[:, :, 0].astype(np.float32)) < _spread(lit.astype(np.float32))
    assert info['left_as_taken'] == 1
