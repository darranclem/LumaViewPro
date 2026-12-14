"""Opening one file and interrogating what is shown (the end of
data_viewer.py): ``open_path``, ``Picture`` (every page of any TIFF),
``position_info`` / ``run_info`` / ``info_text``, ``probe``, ``histogram``,
``region_stats``, ``line_profile``. The runs are made by
tests/test_data_viewer.py's ``make_run`` (the app's own writers)."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

tifffile = pytest.importorskip('tifffile')

import data_viewer as dv  # noqa: E402
from tests.test_data_viewer import (TH, TW, UM, frame_at, make_run, snapshot,  # noqa: E402
                                    tile_xy)

SETTINGS = {
    'BF': {'exposure_ms': 1.0, 'gain_db': 0.0, 'led_power': 2, 'binning': 1, 'source': ''},
    'GREEN': {'exposure_ms': 28.2, 'gain_db': 9.6, 'led_power': 600, 'binning': 2,
              'source': ''},
    'AF': {'exposure_ms': 0.6, 'gain_db': 9.6, 'led_power': 600, 'binning': 2,
           'source': 'GREEN'},
}


def describe_run(folder, fmt):
    """experiment.json as a protocol run writes it (the parts the viewer reads)."""
    path = os.path.join(folder, 'experiment.json')
    with open(path, encoding='utf-8') as f:
        doc = json.load(f)
    doc.update({'name': 'Mia-timelapse', 'channel_settings': SETTINGS,
                'objective_name': '4x Oly', 'cycles': '72', 'interval_min': '60'})
    doc['run'].update({'started': '2026-12-11 11:57:21', 'timepoints': 72,
                       'interval_s': 3600.0, 'colours': ['BF', 'GREEN'],
                       'objective': '4x Oly', 'save_format': fmt, 'shading': 'off',
                       'shading_done': 'none: the frames are saved as taken'})
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(doc, f)


def stack(shape, dtype=np.uint16, top=4000):
    n = int(np.prod(shape))
    return (np.arange(n, dtype=np.int64) * 7919 % top).astype(dtype).reshape(shape)


# ------------------------------------------------------------- opening

def test_a_file_of_a_run_opens_the_run_at_that_position(tmp_path):
    folder = make_run(tmp_path / 'protocol_20261211_120000', 'position')
    before = snapshot(folder)
    res = dv.open_path(os.path.join(folder, 'C3', 'C3_TB1_t0002.ome.tiff'))
    assert res.kind == 'run' and res.picture is None
    assert (res.group, res.site, res.t) == ('C3', 'TB1', 1)
    assert res.cat.wells == ['B2', 'C3'] and res.cat.root == folder
    assert dv.run_root(os.path.join(folder, 'C3', 'C3_TB1_t0002.ome.tiff')) == folder
    assert dv.find_file(res.cat, os.path.join(folder, 'nothing.tiff')) is None
    assert snapshot(folder) == before


@pytest.mark.parametrize('fmt', ['single', 'ome-tiff', 'zarr'])
def test_a_file_of_a_run_in_other_save_formats(tmp_path, fmt):
    folder = make_run(tmp_path / 'protocol_20261211_120000', fmt)
    cat = dv.open_folder(folder)
    p = cat.position('C3', 'TA2')
    source = p.parts[1][0][0]
    path = source.paths[(1, 'GREEN', 2)] if fmt == 'single' else source.path
    res = dv.open_path(path)
    assert res.kind == 'run' and res.group == 'C3' and res.cat.wells == ['B2', 'C3']
    if fmt == 'single':
        assert (res.site, res.t) == ('TA2', 1)
    else:
        assert res.site in res.cat.groups['C3'].positions


def test_a_folder_and_a_quoted_path_open_as_before(tmp_path):
    folder = make_run(tmp_path / 'protocol_20261211_120000', 'position', timepoints=1, planes=1)
    res = dv.open_path(f'  "{folder}" ')
    assert res.kind == 'run' and not res.group and res.cat.wells == ['B2', 'C3']
    with pytest.raises(FileNotFoundError):
        dv.open_path(os.path.join(folder, 'no_such_file.tiff'))
    other = tmp_path / 'notes.txt'
    other.write_text('x')
    with pytest.raises(ValueError):
        dv.open_path(str(other))


def test_a_picture_made_from_a_run_opens_the_run_with_the_picture(tmp_path):
    folder = make_run(tmp_path / 'protocol_20261211_120000', 'position', timepoints=1, planes=1)
    os.makedirs(os.path.join(folder, 'stitched'))
    data = stack((2, 40, 50))
    path = os.path.join(folder, 'stitched', 'C3_stitched_t0001.tiff')
    tifffile.imwrite(path, data, imagej=True, metadata={
        'axes': 'CYX', 'unit': 'um', 'Labels': ['BF Z001', 'GREEN Z001']},
        resolution=(1 / UM, 1 / UM))
    res = dv.open_path(path)
    assert res.kind == 'picture' and res.cat.wells == ['B2', 'C3']
    assert any(dv._same_file(p, path) for p in res.cat.products)
    pic = res.picture
    assert pic.channels == ['BF', 'GREEN'] and pic.kind == 'ImageJ TIFF'
    assert pic.um_per_px == pytest.approx(UM, rel=1e-3)
    assert np.array_equal(pic.read('GREEN'), data[1])


def test_a_picture_alone_lists_the_pictures_beside_it(tmp_path):
    for name in ('a.tif', 'b.tiff', 'c.png', 'd.txt'):
        if name.endswith('.txt'):
            (tmp_path / name).write_text('x')
        elif name.endswith('.png'):
            import cv2
            cv2.imwrite(str(tmp_path / name), np.zeros((8, 9, 3), np.uint8))
        else:
            tifffile.imwrite(str(tmp_path / name), stack((20, 30)))
    res = dv.open_path(str(tmp_path / 'b.tiff'))
    assert res.kind == 'picture' and not res.cat.groups
    assert [os.path.basename(p) for p in res.cat.products] == ['a.tif', 'b.tiff', 'c.png']
    assert res.picture.shape == (20, 30) and res.picture.channels == ['C1']
    assert dv.run_info(res.cat)['pictures'] == 3


# ------------------------------------------------------------- pictures

def test_every_page_of_an_imagej_hyperstack_is_read(tmp_path):
    data = stack((3, 4, 2, 48, 64))                 # T Z C Y X
    path = str(tmp_path / 'hyper.tif')
    tifffile.imwrite(path, data, imagej=True, resolution=(2.0, 2.0),
                     metadata={'axes': 'TZCYX', 'unit': 'um', 'spacing': 3.0,
                               'finterval': 10.0})
    pic = dv.Picture(path)
    assert (pic.n_t, pic.n_z, len(pic.channels)) == (3, 4, 2)
    assert pic.shape == (48, 64) and pic.dtype == 'uint16' and not pic.rgb
    assert pic.um_per_px == pytest.approx(0.5) and pic.z_step_um == pytest.approx(3.0)
    assert pic.channels == ['C1', 'C2'] and set(pic.tints) == {'C1', 'C2'}
    for t, z, c in ((0, 0, 0), (2, 3, 1), (1, 2, 0)):
        assert np.array_equal(pic.read(pic.channels[c], t, z), data[t, z, c])
    # A reduced level is the mean of 2 x 2 (4 x 4) stored samples.
    half = pic.read('C2', 1, 1, level=1)
    assert half.shape == (24, 32)
    want = data[1, 1, 1].reshape(24, 2, 32, 2).mean(axis=(1, 3))
    assert np.abs(half.astype(np.float64) - want).max() <= 0.5
    assert pic.auto_level(16) == 2
    info = pic.info(1, 2)
    assert info['timepoints'] == 3 and info['z_planes'] == 4 and info['axes'] == 'TZCYX'
    text = dv.info_text(info)
    assert 'PICTURE' in text and '64 x 48 px' in text and 'C1, C2' in text


def test_an_ome_tiff_of_another_program_gives_its_names_and_planes(tmp_path):
    data = stack((2, 2, 32, 40))                    # T C Y X
    path = str(tmp_path / 'other.ome.tif')
    tifffile.imwrite(path, data, ome=True, metadata={
        'axes': 'TCYX', 'Channel': {'Name': ['DAPI', 'GREEN']},
        'PhysicalSizeX': 0.65, 'PhysicalSizeXUnit': '\u00b5m',
        'PhysicalSizeY': 0.65, 'PhysicalSizeYUnit': '\u00b5m',
        'Plane': {'ExposureTime': [0.05] * 4, 'ExposureTimeUnit': ['s'] * 4,
                  'DeltaT': [0.0, 1.0, 60.0, 61.0]}})
    res = dv.open_path(path)
    pic = res.picture
    assert pic is not None and pic.kind == 'OME-TIFF'
    assert pic.channels == ['DAPI', 'GREEN'] and pic.n_t == 2 and pic.n_z == 1
    assert pic.um_per_px == pytest.approx(0.65)
    # Both colours follow from their names (DAPI is blue light), not the file.
    assert 'DAPI' not in pic.tints and 'GREEN' not in pic.tints
    assert dv.tint_of('DAPI') == (0.0, 0.0, 1.0) and dv.tint_of('GREEN') == (0.0, 1.0, 0.0)
    assert np.array_equal(pic.read('GREEN', 1), data[1, 1])
    info = pic.info(1)
    assert info['colours']['DAPI']['exposure_ms'] == pytest.approx(50.0)
    assert info['time_s'] == pytest.approx(60.0)
    assert 'exposure: 50 ms' in dv.info_text(info)


def test_a_plain_stack_of_pages_is_browsed_as_time(tmp_path):
    data = stack((5, 24, 24), np.uint8, 250)
    path = str(tmp_path / 'pages.tif')
    tifffile.imwrite(path, data, photometric='minisblack')
    pic = dv.Picture(path)
    assert pic.n_t == 5 and pic.n_z == 1 and pic.channels == ['C1']
    assert np.array_equal(pic.read(0, 3), data[3])


def test_stitched_pictures_named_by_timepoint_are_one_time_series(tmp_path):
    frames = [stack((2, 20, 30)) + k for k in range(3)]
    for k, f in enumerate(frames):
        tifffile.imwrite(str(tmp_path / f'C4_stitched_t{k + 1:04d}.tiff'), f, imagej=True,
                         metadata={'axes': 'CYX', 'Labels': ['BF Z001', 'RED Z001']})
    tifffile.imwrite(str(tmp_path / 'C5_stitched_t0001.tiff'), frames[0], imagej=True,
                     metadata={'axes': 'CYX'})
    pic = dv.Picture(str(tmp_path / 'C4_stitched_t0002.tiff'))
    assert pic.n_t == 3 and pic.t0 == 1 and pic.time_across_files
    assert pic.channels == ['BF', 'RED']
    assert np.array_equal(pic.read('RED', 2), frames[2][1])
    assert os.path.basename(pic.file_of(0)) == 'C4_stitched_t0001.tiff'
    assert dv.Picture(str(tmp_path / 'C5_stitched_t0001.tiff')).n_t == 1
    assert dv.Picture(str(tmp_path / 'C4_stitched_t0002.tiff'), siblings=False).n_t == 1


def test_colour_pictures_stay_colour(tmp_path):
    rgb = stack((16, 20, 3), np.uint8, 250)
    path = str(tmp_path / 'photo.tif')
    tifffile.imwrite(path, rgb, photometric='rgb')
    pic = dv.Picture(path)
    assert pic.rgb and pic.channels == ['RGB'] and pic.shape == (16, 20)
    assert np.array_equal(pic.read('RGB'), rgb)
    import cv2
    png = str(tmp_path / 'photo.png')
    cv2.imwrite(png, rgb[..., ::-1])
    pic = dv.Picture(png)
    assert pic.rgb and np.array_equal(pic.read(0), rgb)
    d = dv.probe({'RGB': rgb}, 3.2, 4.9)
    assert d['values']['RGB'] == tuple(int(v) for v in rgb[4, 3])


# ------------------------------------------------------------- what is known

@pytest.mark.parametrize('fmt', ['position', 'ome-tiff', 'single'])
def test_position_and_run_information(tmp_path, fmt):
    folder = make_run(tmp_path / 'protocol_20261211_120000', fmt)
    describe_run(folder, fmt)
    before = snapshot(folder)
    cat = dv.open_folder(folder)
    info = dv.position_info(cat, 'C3', 'TB2', 1)
    x, y = tile_xy('C3', 'TB2')
    assert info['well'] == 'C3' and info['site'] == 'TB2' and info['timepoint'] == 2
    assert info['stage_x_um'] == pytest.approx(x) and info['stage_y_um'] == pytest.approx(y)
    assert (info['width_px'], info['height_px']) == (TW, TH)
    assert info['um_per_px'] == pytest.approx(UM) and info['objective'] == '4x Oly'
    assert os.path.isfile(info['file']) and info['file'].startswith(folder)
    assert info['shading_run'] == 'off' and info['z_planes'] == 3
    green = info['colours']['GREEN']
    assert green['gain_db'] == pytest.approx(9.6) and green['led_ma'] == 600
    assert green['binning'] == 2 and green['light'] == 'GREEN' and green['planes'] == 3
    if fmt != 'single':                             # recorded with every frame
        assert green['exposure_ms'] == pytest.approx(10.0)
        assert info['time_s'] == pytest.approx(120.0)
        assert info['z_um'] == [5001.0, 5002.0, 5003.0]
    else:                                           # only the protocol's settings
        assert green['exposure_ms'] == pytest.approx(28.2)
    run = dv.run_info(cat, group='C3')
    assert run['protocol'] == 'Mia-timelapse' and run['started'] == '2026-12-11 11:57:21'
    assert run['timepoints_planned'] == 72 and run['timepoints_found'] == 2
    assert run['interval_s'] == 3600.0 and run['colours'] == ['BF', 'GREEN']
    assert run['labware'] == '96-well plate' and run['save_format'] == fmt
    assert run['wells'] == 2 and run['positions'] == 8 and run['kind'] == 'protocol run'
    text = dv.info_text(info, run)
    for part in ('POSITION', 'Well: C3', 'Site: TB2', 'Timepoint: 2 of 2', 'gain: 9.6 dB',
                 'LED: 600 mA', 'binning: 2', 'RUN', 'Protocol: Mia-timelapse',
                 'Timepoints: 72 planned, 2 found', 'Labware: 96-well plate',
                 'Shading (run): off'):
        assert part in text, part
    assert snapshot(folder) == before


def test_information_tolerates_what_is_missing(tmp_path):
    folder = make_run(tmp_path / 'protocol_20261211_120000', 'position', timepoints=1, planes=1)
    os.remove(os.path.join(folder, 'experiment.json'))
    for root, _d, files in os.walk(folder):
        for n in files:
            if n.endswith('.json'):
                os.remove(os.path.join(root, n))
    cat = dv.open_folder(folder)
    group = next(iter(cat.groups))
    site = next(iter(cat.groups[group].positions))
    info = dv.position_info(cat, group, site, 0)
    assert info['site'] == site and info['colours']['BF']['exposure_ms'] == pytest.approx(10.0)
    assert 'gain_db' not in info['colours']['BF'] and 'objective' not in info
    assert 'timepoints_planned' not in dv.run_info(cat)
    assert 'POSITION' in dv.info_text(info, dv.run_info(cat))
    assert dv.info_text(None, None) == ''


# ------------------------------------------------------------- under the pointer

def test_the_probe_names_the_tile_the_stage_position_and_the_stored_values(tmp_path):
    folder = make_run(tmp_path / 'protocol_20261211_120000', 'position', timepoints=1, planes=1)
    cat = dv.open_folder(folder)
    m = dv.well_mosaic(cat, 'B2', 'BF', level=0, method='stage')
    tile = next(t for t in m.tiles if t.site == 'TB2')
    px, py = tile.x + tile.w - 10.5, tile.y + tile.h - 20.5       # where only TB2 is
    d = dv.probe({'BF': m.image}, px, py, geometry=m)
    x, y = tile_xy('B2', 'TB2')
    assert d['site'] == 'TB2' and d['group'] == 'B2' and d['reduce'] == 1.0
    assert (d['tile_x'], d['tile_y']) == (TW - 11, TH - 21)
    assert d['stage_x_um'] == pytest.approx(x + (TW / 2 - 10.5) * UM, abs=UM)
    assert d['stage_y_um'] == pytest.approx(y + (TH / 2 - 20.5) * UM, abs=UM)
    assert d['values']['BF'] == int(frame_at(x, y)[TH - 21, TW - 11])
    text = dv.probe_text(d, well='B2')
    assert 'B2 TB2' in text and f"BF {d['values']['BF']}" in text and 'mm' in text
    assert dv.probe({'BF': m.image}, -1.0, 5.0, geometry=m) is None
    assert dv.probe({'BF': m.image}, 5.0, m.image.shape[0] + 0.5, geometry=m) is None
    # The plate: the well as well, values from a reduced copy.
    ov = dv.plate_overview(cat, 'BF', level=1)
    t = next(t for t in ov.tiles if t.group == 'C3' and t.site == 'TA1')
    d = dv.probe({'BF': ov.image}, t.x + 3.5, t.y + 3.5, geometry=ov)
    assert d['well'] == 'C3' and d['site'] == 'TA1' and d['reduce'] == 2.0
    assert 'reduced level 1' in dv.probe_text(d)
    # One position read at level 1.
    p = cat.position('B2', 'TA1')
    img = p.read('BF', 0, None, 1)
    d = dv.probe({'BF': img, 'GREEN': p.read('GREEN', 0, None, 1)}, 10.5, 4.5, position=p,
                 level=1)
    x, y = tile_xy('B2', 'TA1')
    assert (d['tile_x'], d['tile_y']) == (21, 9) and set(d['values']) == {'BF', 'GREEN'}
    assert d['values']['BF'] == int(img[4, 10])
    assert d['stage_x_um'] == pytest.approx(x + (21 - TW / 2) * UM)
    assert d['stage_y_um'] == pytest.approx(y + (9 - TH / 2) * UM)
    # A picture: full-size pixels and um from the corner.
    d = dv.probe({'': img}, 10.5, 4.5, level=2, um_per_px=0.5)
    assert (d['x_full'], d['y_full']) == (42, 18) and d['x_um'] == pytest.approx(21.0)
    assert 'as stored' in dv.probe_text(dv.probe({'': img}, 1, 1))
    assert dv.probe_text(None) == ''


# ------------------------------------------------------------- measuring

def test_histogram_counts_every_sample():
    img = np.zeros((10, 20), np.uint16)
    img[:, 10:] = 4095
    img[0, 0] = 100
    counts, edges = dv.histogram(img, 256)
    assert counts.sum() == img.size and len(edges) == 257 and edges[-1] == 4096.0
    assert counts[0] == 99 and counts[-1] == 100 and counts[100 * 256 // 4096] == 1
    counts, _ = dv.histogram(img, 256, ignore_zero=True)
    assert counts.sum() == 101 and counts[0] == 0
    # 16-bit data: the scale is the type's; 8-bit: one value a bin.
    img16 = img.copy()
    img16[1, 1] = 60000
    counts, edges = dv.histogram(img16, 64)
    assert edges[-1] == 65536.0 and counts.sum() == img.size
    counts, edges = dv.histogram(np.arange(256, dtype=np.uint8).reshape(16, 16), 1000)
    assert len(counts) == 256 and counts.tolist() == [1] * 256
    # Values over the given top are counted in the last bin; floats work.
    counts, edges = dv.histogram(img16, 16, top=4095)
    assert counts.sum() == img.size and counts[-1] == 101
    counts, edges = dv.histogram(np.linspace(0, 2, 101, dtype=np.float32).reshape(1, -1), 4)
    assert counts.sum() == 101 and edges[0] == 0.0 and edges[-1] == pytest.approx(2.0)


def test_region_statistics_and_saturation():
    img = np.arange(100, dtype=np.uint16).reshape(10, 10) * 10
    img[9, 9] = 4095
    s = dv.region_stats(img)
    assert s['n'] == 100 and s['min'] == 0 and s['max'] == 4095 and s['top'] == 4095.0
    assert s['mean'] == pytest.approx(img.mean()) and s['median'] == pytest.approx(np.median(img))
    assert s['std'] == pytest.approx(img.std()) and s['saturated_pct'] == pytest.approx(1.0)
    r = dv.region_stats(img, rect=(2.2, 1.0, 4.9, 3.0))             # columns 2..4, rows 1..2
    assert r['rect'] == (2, 1, 5, 3) and r['n'] == 6
    assert r['mean'] == pytest.approx(img[1:3, 2:5].mean()) and r['saturated_pct'] == 0.0
    assert dv.region_stats(img, rect=(50, 50, 60, 60))['n'] == 0
    assert dv.region_stats(img, rect=(8, 8, -5, -5))['n'] == 64     # any order, clipped
    assert dv.region_stats(img, ignore_zero=True)['n'] == 99
    # Over 12 bits: the file's significant bits, else the type's top.
    img14 = img.copy()
    img14[0, 0] = 16383
    assert dv.saturation_top(img14, 14) == 16383.0 and dv.saturation_top(img14) == 65535.0
    assert dv.saturation_top(img14, 12) == 65535.0                  # the data says otherwise
    assert dv.region_stats(img14, bits=14)['saturated_pct'] == pytest.approx(1.0)
    assert dv.saturation_top(np.zeros((2, 2), np.uint8)) == 255.0
    assert dv.saturation_top(np.zeros((2, 2), np.float32)) is None
    assert dv.region_stats(np.ones((2, 2), np.float32))['saturated_pct'] == 0.0
    assert 'median' in dv.stats_text(s) and dv.stats_text({'n': 0}) == 'no samples'
    assert dv.display_top(img) == 4095.0 and dv.display_top(img14) == 65535.0


def test_line_profile_and_length():
    yy, xx = np.mgrid[0:50, 0:80]
    img = (10 * xx + 3 * yy).astype(np.uint16)
    d, v = dv.line_profile(img, (10.5, 20.5), (60.5, 20.5))
    assert d[0] == 0.0 and d[-1] == pytest.approx(50.0) and len(d) == 51
    assert np.allclose(v, 10 * np.arange(10, 61) + 60)
    d, v = dv.line_profile(img, (10.5, 5.5), (40.5, 45.5))           # 30, 40: length 50
    assert d[-1] == pytest.approx(50.0)
    assert np.allclose(v, 10 * np.linspace(10, 40, len(v)) + 3 * np.linspace(5, 45, len(v)))
    d, v = dv.line_profile(img, (70.5, 10.5), (90.5, 10.5))
    assert np.isfinite(v[0]) and np.isnan(v[-1])
    d, v = dv.line_profile(img, (5.5, 5.5), (5.5, 5.5), samples=4)
    assert len(v) == 4 and np.allclose(v, 65.0)
    assert dv.line_length((0, 0), (30, 40), 2.0) == (50.0, 100.0)
    assert dv.line_length((0, 0), (3, 4)) == (5.0, None)
    rgb = np.dstack([img, img, img]).astype(np.uint16)
    assert np.allclose(dv.line_profile(rgb, (10.5, 20.5), (60.5, 20.5))[1],
                       10 * np.arange(10, 61) + 60)
