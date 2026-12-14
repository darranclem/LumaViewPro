"""Rejecting tiles, wells, z planes, timepoints and colours in the data viewer
(data_viewer.Selection) and what it does to the pictures, the re-stitched
files, the shading-corrected copies and the frames of a video."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

tifffile = pytest.importorskip('tifffile')

import data_viewer as dv  # noqa: E402
from tests.test_data_viewer import (STEP_X, STEP_Y, TH, TW, UM, make_run,  # noqa: E402
                                    scene, snapshot, tile_xy)


def test_a_selection_goes_to_json_and_back(tmp_path):
    sel = dv.Selection()
    assert sel.empty and not sel and sel.summary() == 'nothing rejected'
    assert sel.save(str(tmp_path)) is None and not os.listdir(tmp_path)
    assert sel.set_tile('B2', 'TA2') is True
    sel.set_tile('B2', 'TB1', True)
    sel.set_tile('C3', 'TA1')
    assert sel.set_tile('C3', 'TA1') is False and 'C3' not in sel.tiles
    sel.set_well('C3')
    sel.set_z(0)
    sel.set_timepoint(1)
    sel.set_colour('GREEN')
    assert sel.tiles_of('B2') == ('TA2', 'TB1') and sel.tiles_of('C3') == ()
    assert sel.pairs() == {('B2', 'TA2'), ('B2', 'TB1')}
    assert sel.groups(['B2', 'C3']) == ['B2']
    assert sel.timepoints([0, 1, 2]) == [0, 2]
    assert sel.z_planes(3) == [1, 2] and sel.z_planes(1) == [0]
    assert sel.keep_colours(['BF', 'GREEN']) == ['BF']
    doc = sel.to_json()
    # In the file planes and timepoints are counted from 1, as they are shown.
    assert doc['rejected'] == {'tiles': {'B2': ['TA2', 'TB1']}, 'wells': ['C3'],
                               'z_planes': [1], 'timepoints': [2], 'colours': ['GREEN']}
    again = dv.Selection.from_json(json.loads(json.dumps(doc)))
    assert again == sel and again.key() == sel.key()
    path = sel.save(str(tmp_path))
    assert os.path.basename(path) == dv.SELECTION_FILE
    assert dv.Selection.load(str(tmp_path)) == sel
    sel.clear()
    assert sel.empty
    # Cleared after it was written: the file says that nothing is rejected.
    assert sel.save(str(tmp_path)) == path
    assert dv.Selection.load(str(tmp_path)).empty
    assert dv.Selection.from_json({'rejected': 'nonsense'}).empty
    assert dv.Selection.from_json(None).empty


def test_the_selection_file_is_not_read_as_data(tmp_path):
    folder = make_run(tmp_path / 'run', 'position', timepoints=1, planes=1)
    before = snapshot(folder)
    sel = dv.Selection()
    sel.set_tile('B2', 'TA1')
    sel.save(folder)
    cat = dv.open_folder(folder)
    assert cat.wells == ['B2', 'C3'] and not cat.products
    assert dv.Selection.load(cat.root).tiles_of('B2') == ('TA1',)
    after = snapshot(folder)
    assert all(after[k] == v for k, v in before.items())
    assert [n for n in after if n not in before] == [dv.SELECTION_FILE]


def test_a_rejected_tile_is_left_out_of_the_well_picture(tmp_path):
    cat = dv.open_folder(make_run(tmp_path / 'run', 'position', timepoints=1, planes=1))
    full = dv.well_mosaic(cat, 'B2', 'BF', level=0, method='stage')
    m = dv.well_mosaic(cat, 'B2', 'BF', level=0, method='stage', exclude=('TB2',))
    r = {t.site: t for t in m.tiles}
    assert [t.site for t in m.tiles] == ['TA1', 'TA2', 'TB1', 'TB2']
    assert r['TB2'].rejected and r['TB2'].missing
    assert not any(r[s].rejected or r[s].missing for s in ('TA1', 'TA2', 'TB1'))
    # Its rectangle is where the stage says it is, so it can be clicked back.
    assert (r['TB2'].x, r['TB2'].y, r['TB2'].w, r['TB2'].h) == (STEP_X, STEP_Y, TW, TH)
    assert m.tile_at(STEP_X + TW - 5, STEP_Y + TH - 5).site == 'TB2'
    assert m.image.shape == full.image.shape
    # Made from the others: the same where they are, empty where only it was.
    assert np.array_equal(m.image[:STEP_Y], full.image[:STEP_Y])
    assert np.array_equal(m.image[:, :STEP_X], full.image[:, :STEP_X])
    assert not m.image[TH:, TW:].any() and full.image[TH:, TW:].all()
    assert 'rejected' in m.how
    # A tile at the edge of a row: the picture is the other tiles'.
    m2 = dv.well_mosaic(cat, 'B2', 'BF', level=0, method='stage', exclude=('TA2', 'TB2'))
    assert m2.image.shape == (TH + STEP_Y, TW)
    r2 = {t.site: t for t in m2.tiles}
    assert r2['TA2'].rejected and r2['TA2'].x == STEP_X
    x0, y0 = tile_xy('B2', 'TA1')
    assert np.array_equal(m2.image, scene(int(round(x0 / UM - TW / 2)),
                                          int(round(y0 / UM - TH / 2)), TH + STEP_Y, TW))
    # Rejecting the first tile: the stage positions still hold.
    m3 = dv.well_mosaic(cat, 'B2', 'BF', level=0, method='stage', exclude=('TA1',))
    r3 = {t.site: t for t in m3.tiles}
    assert (r3['TA1'].x, r3['TA1'].y) == (0, 0) and r3['TA1'].rejected
    assert m3.to_stage(*r3['TB1'].centre) == pytest.approx(tile_xy('B2', 'TB1'))
    with pytest.raises(ValueError):
        dv.well_mosaic(cat, 'B2', 'BF', method='stage', exclude=('TA1', 'TA2', 'TB1', 'TB2'))


def test_stitched_as_one_picture_without_the_rejected_tile(tmp_path):
    cat = dv.open_folder(make_run(tmp_path / 'run', 'position', timepoints=2, planes=1))
    full = dv.well_mosaic(cat, 'B2', 'BF', level=0, method='seamless')
    m = dv.well_mosaic(cat, 'B2', 'BF', level=0, method='seamless', exclude=('TB2',))
    r = {t.site: t for t in m.tiles}
    assert r['TB2'].rejected and not r['TA1'].rejected
    assert m.image.shape[0] >= TH + STEP_Y - 2 and m.image.shape[1] >= TW + STEP_X - 2
    assert not m.image[TH + 4:, TW + 4:].any()
    if 'as one picture' in full.how:
        assert 'as one picture' in m.how
        # The positions matched for four tiles are not used for three.
        keys = list(cat.__dict__['_seamless_xy'])
        assert len({k[-2] for k in keys}) == 2      # (the sites; last: the reference)
    # Anchored on another timepoint: the same canvas.
    a = dv.well_mosaic(cat, 'B2', 'BF', 1, level=0, method='seamless', anchor=(0, None))
    assert a.image.shape == full.image.shape


def test_rejected_wells_and_tiles_keep_their_place_on_the_plate(tmp_path):
    cat = dv.open_folder(make_run(tmp_path / 'run', 'position', timepoints=1, planes=1))
    full = dv.plate_overview(cat, 'BF', level=0)
    sel = dv.Selection()
    sel.set_well('C3')
    sel.set_tile('B2', 'TA1')
    ov = dv.plate_overview(cat, 'BF', level=0, exclude=sel)
    assert ov.image.shape == full.image.shape
    wells = {w.key: w for w in ov.wells}
    assert wells['C3'].rejected and not wells['B2'].rejected
    c3 = wells['C3']
    assert not ov.image[int(c3.y):int(c3.y + c3.h), int(c3.x):int(c3.x + c3.w)].any()
    gone = {(t.group, t.site) for t in ov.tiles if t.rejected}
    assert gone == {('B2', 'TA1')} | {('C3', s) for s in cat.groups['C3'].positions}
    b2 = wells['B2']
    assert np.array_equal(ov.image[int(b2.y) + TH:int(b2.y + b2.h), int(b2.x) + TW:int(b2.x + b2.w)],
                          full.image[int(b2.y) + TH:int(b2.y + b2.h),
                                     int(b2.x) + TW:int(b2.x + b2.w)])
    # The same with keys and pairs instead of a Selection.
    ov2 = dv.plate_overview(cat, 'BF', level=0, exclude=['C3', ('B2', 'TA1')])
    assert np.array_equal(ov2.image, ov.image)


def test_a_maximum_projection_leaves_out_the_rejected_planes(tmp_path):
    cat = dv.open_folder(make_run(tmp_path / 'run', 'position', timepoints=1, planes=3))
    p = cat.position('B2', 'TA1')
    # (the scene gets brighter with z: the maximum is the highest plane kept)
    assert np.array_equal(dv.read_plane(p, 'BF', 0, (0, 1, 2)), p.read('BF', 0, 2))
    assert np.array_equal(dv.read_plane(p, 'BF', 0, (0, 1)), p.read('BF', 0, 1))
    m = dv.well_mosaic(cat, 'B2', 'BF', z=(0, 1), level=0, method='stage')
    one = dv.well_mosaic(cat, 'B2', 'BF', z=1, level=0, method='stage')
    assert np.array_equal(m.image, one.image) and 'maximum' in m.how
    img = dv.position_image(cat, 'B2', 'TA1', 'BF', z=[0, 2])
    assert np.array_equal(img, p.read('BF', 0, 2))


def test_restitching_skips_what_is_rejected_and_says_so(tmp_path):
    folder = make_run(tmp_path / 'run', 'position', timepoints=3, planes=3)
    before = snapshot(folder)
    cat = dv.open_folder(folder)
    sel = dv.Selection()
    sel.set_timepoint(1)
    sel.set_colour('GREEN')
    sel.set_z(0)
    sel.set_well('C3')
    sel.set_tile('B2', 'TB2')
    said = []
    paths = dv.restitch_run(cat, selection=sel, status_cb=said.append)
    assert [os.path.basename(p) for p in paths] == ['B2_stitched_t0001.tiff',
                                                    'B2_stitched_t0003.tiff']
    with tifffile.TiffFile(paths[0]) as tf:
        data = tf.asarray()
    assert data.shape[0] == 2 and data.ndim == 3        # two planes of one colour
    with open(paths[0][:-5] + '.json', encoding='utf-8') as f:
        rec = json.load(f)
    assert rec['colours'] == ['BF'] and rec['z_planes'] == 2
    assert rec['z_planes_used'] == [2, 3] and rec['complete'] is False
    assert rec['rejected'] == {'tiles': ['TB2'], 'z_planes': [1], 'colours': ['GREEN']}
    assert rec['tiles_used'] == ['TA1', 'TA2', 'TB1']
    # Nothing rejected now: the files there are left, and it is said.
    said.clear()
    assert dv.restitch_run(cat, ['B2'], [0], status_cb=said.append) == []
    assert any('other rejections' in s for s in said)
    # ... unless they are to be overwritten.
    again = dv.restitch_run(cat, ['B2'], [0], overwrite=True)
    assert len(again) == 1
    with tifffile.TiffFile(again[0]) as tf:
        assert tf.asarray().shape[:2] == (3, 2)         # three planes, two colours
    with open(again[0][:-5] + '.json', encoding='utf-8') as f:
        rec = json.load(f)
    assert rec['complete'] is True and rec['rejected']['tiles'] == []
    # A maximum projection and one plane have names of their own.
    mx = dv.restitch_run(cat, ['B2'], [0], selection=sel, z='max')
    assert [os.path.basename(p) for p in mx] == ['B2_stitched_max_t0001.tiff']
    with open(mx[0][:-5] + '.json', encoding='utf-8') as f:
        rec = json.load(f)
    assert rec['z'] == 'max' and rec['z_planes_used'] == [[2, 3]] and rec['z_planes'] == 1
    one = dv.restitch_run(cat, ['B2'], [0], z=2, out_dir=str(tmp_path / 'elsewhere'))
    assert [os.path.basename(p) for p in one] == ['B2_stitched_z03_t0001.tiff']
    assert os.path.dirname(one[0]) == str(tmp_path / 'elsewhere')
    after = snapshot(folder)
    assert all(after[k] == v for k, v in before.items())


def test_stitched_files_and_shading_copies_follow_the_selection(tmp_path):
    folder = make_run(tmp_path / 'run', 'position', timepoints=2, planes=2)
    cat = dv.open_folder(folder)
    sel = dv.Selection()
    sel.set_well('C3')
    sel.set_colour('GREEN')
    sel.set_tile('B2', 'TA2')
    sel.set_timepoint(0)
    sel.set_z(1)
    paths = dv.stitch_to_files(cat, ['BF', 'GREEN'], method='stage', level=0, selection=sel)
    assert [os.path.basename(p) for p in paths] == ['B2_BF_t0001_z02.tiff']
    with open(paths[0][:-5] + '.json', encoding='utf-8') as f:
        rec = json.load(f)
    assert rec['complete'] is False and rec['rejected'] == {'tiles': ['TA2']}
    assert [t['site'] for t in rec['tiles'] if t['rejected']] == ['TA2']
    mx = dv.stitch_to_files(cat, 'BF', ['B2'], z=(0, 1), method='stage', level=0)
    assert os.path.basename(mx[0]) == 'B2_BF_t0001_zmax.tiff'
    record = dv.shading_correct_to_files(cat, 'BF', method='tiles', selection=sel)
    # One well, three tiles, one timepoint, one plane.
    assert record['planes'] == 3 and record['timepoints'] == [2]
    assert not any('TA2' in f or '_z02' in f or 'C3' in f for f in record['files'])
    assert record['rejected']['tiles'] == {'B2': ['TA2']}
    # The shading is not measured from a rejected tile.
    seen = []
    real = dv._fields

    def spy(*a, **k):
        frames, used, level = real(*a, **k)
        seen.extend((p.group, p.site) for p in used)
        return frames, used, level
    dv._fields = spy
    try:
        cat._gains.clear()
        dv.well_mosaic(cat, 'B2', 'BF', level=0, method='stage', shading='tiles',
                       exclude=('TA2',))
    finally:
        dv._fields = real
    assert seen and ('B2', 'TA2') not in seen


def test_the_frames_of_a_video_are_made_one_at_a_time(tmp_path):
    import video_tools as vt
    folder = make_run(tmp_path / 'run', 'position', timepoints=4, planes=3)
    cat = dv.open_folder(folder)
    sel = dv.Selection()
    sel.set_timepoint(2)
    sel.set_tile('B2', 'TB2')
    view = {'mode': 'well', 'group': 'B2', 'colours': ['BF', 'GREEN'], 'level': 0,
            'method': 'stage', 'selection': sel}
    steps = [(t, 1) for t in sel.timepoints(cat)]
    assert [t for t, _z in steps] == [0, 1, 3]
    draw = {'ranges': {'BF': (900, 2600), 'GREEN': (200, 1900)}, 'size': 200,
            'stamp': 'time', 'title': 'B2', 'bar': True, 'um_per_px': UM}
    gen = dv.video_frames(cat, view, steps, draw)
    first = next(gen)                                   # (a generator: nothing held)
    assert first.dtype == np.uint8 and first.shape == (156, 200, 3)
    rest = list(gen)
    assert len(rest) == 2 and all(f.shape == first.shape for f in rest)
    assert first[100:, 150:].max() == 0 or first[100:150, 150:].mean() < first[:50, :50].mean()
    # The run's own times.
    assert dv.time_of(cat, 0, 'B2') == 60.0 and dv.time_of(cat, 3, 'B2') == 240.0
    assert dv.stamp_clock(3725) == '01:02:05' and dv.stamp_clock(90000) == '1 d 01:00:00'
    # Cropped to a region, and a fly-through over z at one timepoint.
    z_steps = [(0, z) for z in (0, 1, 2)]
    frames = list(dv.video_frames(cat, dict(view, mode='image', site='TA1'), z_steps,
                                  {'crop': (10, 20, 110, 80), 'stamp': 'z'}))
    assert len(frames) == 3 and frames[0].shape == (60, 100, 3)
    # Written as a video in the export folder, never over the data.
    path = vt.output_path(os.path.join(folder, dv.EXPORT_OUT),
                          dv.video_name('B2', ['BF', 'GREEN']), 2, 'avi')
    assert os.path.basename(path) == 'B2_BF+GREEN_2fps.avi'
    info = vt.write(path, dv.video_frames(cat, view, steps, draw), 2, 'avi')
    assert info['frames'] == 3 and vt.read_info(path)['frames'] == 3
    # A picture file with a time axis.
    stack = (np.arange(5 * 40 * 60, dtype=np.uint16).reshape(5, 40, 60) % 4000)
    tifffile.imwrite(str(tmp_path / 'stack.tif'), stack, imagej=True, metadata={'axes': 'TYX'})
    pic = dv.Picture(str(tmp_path / 'stack.tif'))
    frames = list(dv.video_frames(None, {'colours': pic.channels[:1]},
                                  [(t, 0) for t in range(pic.n_t)], {'stamp': 'time'},
                                  picture=pic))
    assert len(frames) == 5 and frames[0].shape == (40, 60, 3)
    with pytest.raises(ValueError):
        list(dv.video_frames(cat, dict(view, colours=['RED']), steps, draw))
