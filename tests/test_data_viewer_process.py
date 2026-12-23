"""Processing a run into a NEW folder (data_viewer.process_run): every kept
well at every kept timepoint, shading-corrected with one flat field per
colour and stitched as one picture, the colours with their look-up tables;
videos of wells; inside the run only in its own ``processed_<time>`` folder
(owner's wish, 2026-12-22), never in or over its data."""

from __future__ import annotations

import json
import os
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

tifffile = pytest.importorskip('tifffile')

import data_viewer as dv  # noqa: E402
import video_tools as vt  # noqa: E402
from tests.test_data_viewer import STEP_X, STEP_Y, TH, TW, make_run, snapshot  # noqa: E402


def run_and_cat(tmp_path, **kw):
    folder = make_run(tmp_path / 'data' / 'protocol_20261211_120000', 'position', **kw)
    return folder, dv.open_folder(folder)


def read_doc(folder):
    with open(os.path.join(folder, dv.PROCESSED_FILE), encoding='utf-8') as f:
        return json.load(f)


def stitched_in(names):
    """The stitched files (1_stitched_flattened/...), without that folder."""
    pre = dv.STITCHED_DIR + '/'
    return [n[len(pre):] for n in names if n.startswith(pre) and n.endswith('.tiff')]


def files_in(folder):
    return sorted(os.path.relpath(os.path.join(r, n), folder).replace('\\', '/')
                  for r, _d, names in os.walk(folder) for n in names)


def test_a_run_is_processed_into_a_new_folder(tmp_path):
    folder, cat = run_and_cat(tmp_path, timepoints=3, planes=2)
    before = snapshot(folder)
    dest = tmp_path / 'out'
    said = []
    out = dv.process_run(cat, str(dest), stamp='20261214_0900', status_cb=said.append)
    assert out == str(dest / 'protocol_20261211_120000_processed_20261214_0900')
    names = files_in(out)
    assert stitched_in(names) == [
        f'{w}/{w}_t{t:04d}.tiff' for w in ('B2', 'C3') for t in (1, 2, 3)]
    assert dv.PROCESSED_FILE in names and not [n for n in names if n.endswith('.part')]
    # One file: every colour and plane of the well, each colour with its LUT.
    with tifffile.TiffFile(os.path.join(out, dv.STITCHED_DIR, 'B2', 'B2_t0002.tiff')) as tf:
        data = tf.asarray()
        meta = tf.imagej_metadata
        assert tf.series[0].axes == 'ZCYX'
    assert data.shape[:2] == (2, 2) and data.dtype == np.uint16
    assert abs(data.shape[2] - (TH + STEP_Y)) <= 2 and abs(data.shape[3] - (TW + STEP_X)) <= 2
    luts = meta['LUTs']
    assert luts[0][:, 255].tolist() == [255, 255, 255]          # BF: grey
    assert luts[1][:, 255].tolist() == [0, 255, 0]              # GREEN: green
    assert meta['mode'] == 'composite'
    doc = read_doc(out)
    assert doc['format'] == dv.PROCESSED_FORMAT and doc['complete'] is True
    assert os.path.normcase(doc['source']) == os.path.normcase(folder)
    assert doc['channels'] == ['BF', 'GREEN'] and doc['shading'] is True
    assert set(doc['gains']) == {'BF', 'GREEN'} and doc['started'] and doc['ended']
    assert doc['rejected'] == {'tiles': {}, 'wells': [], 'z_planes': [], 'timepoints': [],
                               'colours': []}
    assert len(doc['files']) == 6
    rec = doc['files'][1]
    assert rec['file'] == dv.STITCHED_DIR + '/B2/B2_t0002.tiff' and rec['timepoint'] == 2 and rec['well'] == 'B2'
    assert rec['colours'] == ['BF', 'GREEN'] and rec['z_planes'] == [1, 2]
    assert rec['tiles_used'] == ['TA1', 'TA2', 'TB1', 'TB2'] and rec['time_s'] == 120.0
    # A flat field that was accepted is kept beside the files.
    for c, how in doc['gains'].items():
        kept = os.path.exists(os.path.join(out, 'shading', f'gain_{c}.npy'))
        assert kept == (not how.startswith(('not corrected', 'no '))), (c, how)
    assert any('of 3' in s and 'files)' in s for s in said)
    assert any('left' in s for s in said)                       # the time left
    # The run itself: byte for byte as it was, and nothing new in it.
    assert snapshot(folder) == before


def test_shading_off_and_a_subset_of_channels_and_rejections(tmp_path):
    folder, cat = run_and_cat(tmp_path, timepoints=3, planes=2)
    before = snapshot(folder)
    sel = dv.Selection()
    sel.set_well('C3')
    sel.set_tile('B2', 'TB2')
    sel.set_timepoint(1)
    sel.set_z(0)
    sel.set_colour('BF')
    out = dv.process_run(cat, str(tmp_path / 'out'), shading=False, selection=sel)
    assert stitched_in(files_in(out)) == ['B2/B2_t0001.tiff',
                                                                 'B2/B2_t0003.tiff']
    assert not os.path.exists(os.path.join(out, 'shading'))
    doc = read_doc(out)
    assert doc['channels'] == ['GREEN'] and doc['shading'] is False and doc['gains'] == {}
    assert doc['rejected']['tiles'] == {'B2': ['TB2']} and doc['rejected']['wells'] == ['C3']
    assert doc['rejected']['timepoints'] == [2] and doc['rejected']['z_planes'] == [1]
    rec = doc['files'][0]
    assert rec['colours'] == ['GREEN'] and rec['z_planes'] == [2]
    assert rec['tiles_used'] == ['TA1', 'TA2', 'TB1']
    with tifffile.TiffFile(os.path.join(out, dv.STITCHED_DIR, 'B2', 'B2_t0001.tiff')) as tf:
        data = tf.asarray()
        lut = np.asarray(tf.imagej_metadata['LUTs']).reshape(-1, 3, 256)[0]
        assert lut[:, 255].tolist() == [0, 255, 0]
    assert data.ndim == 2                                       # one plane of one colour
    assert not data[TH + 4:, TW + 4:].any()                     # where the rejected tile was
    # Channels named by the caller, and timepoints.
    out2 = dv.process_run(cat, str(tmp_path / 'out'), ['BF'], False, timepoints=[2],
                          groups=['C3'], stamp='x')
    assert stitched_in(files_in(out2)) == ['C3/C3_t0003.tiff']
    assert snapshot(folder) == before


def test_the_processing_is_the_same_as_its_preview(tmp_path):
    folder, cat = run_and_cat(tmp_path, timepoints=2, planes=1)
    sel = dv.Selection()
    sel.set_tile('B2', 'TA2')
    gains = {c: dv.process_gain(cat, c, sel)[0] for c in cat.colours}
    # Brightfield evened out as the processing does it: measured once, at the
    # well's first kept timepoint (fluorescence is not evened out).
    ev, words = dv.well_evening(cat, 'B2', 'BF', sel, 0, gains['BF'])
    assert dv.well_evening(cat, 'B2', 'GREEN', sel, 0)[0] is None
    evening = {'BF': ev} if ev is not None else {}
    got = dv.process_planes(cat, 'B2', 1, cat.colours, gains, sel, anchor_t=0,
                            evening=evening)
    assert got['colours'] == ['BF', 'GREEN'] and got['tiles'] == ['TA1', 'TB1', 'TB2']
    out = dv.process_run(cat, str(tmp_path / 'out'), selection=sel, even=True)
    data = tifffile.imread(os.path.join(out, dv.STITCHED_DIR, 'B2', 'B2_t0002.tiff'))
    assert np.array_equal(data[0], got['planes'][(0, 'BF')])
    assert np.array_equal(data[1], got['planes'][(0, 'GREEN')])
    # One flat field for the run: measured once, the same whatever is asked next.
    again = dv.process_gain(cat, 'BF', sel)[0]
    assert (again is None and gains['BF'] is None) or np.array_equal(again, gains['BF'])


def test_a_flat_field_that_is_refused_leaves_the_colour_as_stored(tmp_path, monkeypatch):
    folder, cat = run_and_cat(tmp_path, timepoints=1, planes=1)

    def refuse(*a, **k):
        import shading_models
        raise shading_models.FitError('it would make the light vary 0.5 to 418 times')
    monkeypatch.setattr(dv, 'measure_gain', refuse)
    gain, why = dv.process_gain(cat, 'BF')
    assert gain is None and 'not corrected' in why and '418' in why
    out = dv.process_run(cat, str(tmp_path / 'out'), even=False)
    doc = read_doc(out)
    assert doc['gains']['BF'].startswith('not corrected') and len(doc['files']) == 2
    assert not os.path.exists(os.path.join(out, 'shading', 'gain_BF.npy'))
    plain = dv.process_planes(cat, 'B2', 0, ['BF'])
    assert np.array_equal(tifffile.imread(os.path.join(out, dv.STITCHED_DIR, 'B2', 'B2_t0001.tiff'))[0],
                          plain['planes'][(0, 'BF')])


def test_nothing_is_written_into_the_runs_data_folders(tmp_path):
    folder, cat = run_and_cat(tmp_path, timepoints=1, planes=1)
    before = snapshot(folder)
    inside = [os.path.join(folder, 'B2'), os.path.join(folder, 'B2', 'new'),
              os.path.join(folder, 'B2', 'processed_x'),
              os.path.join(folder, 'viewer_export'), os.path.join(folder, 'anything', 'deep')]
    for dest in inside:
        with pytest.raises(ValueError, match='inside the original data'):
            dv.check_destination(cat, dest)
        with pytest.raises(ValueError):
            dv.process_run(cat, dest)
        with pytest.raises(ValueError):
            dv.make_videos(cat, dest, ['B2'])
    with pytest.raises(ValueError):
        dv.check_destination(cat, '')
    # Beside the run, and above it, is fine.
    assert dv.check_destination(cat, os.path.dirname(folder)) == os.path.dirname(folder)
    assert dv.check_destination(cat, folder + '_processed')
    assert snapshot(folder) == before and not os.path.exists(os.path.join(folder, 'B2', 'new'))
    # Several runs opened together: none of them takes new files, their parent does.
    make_run(tmp_path / 'data' / 'protocol_2', 'position', timepoints=1, planes=1)
    both = dv.open_folder(str(tmp_path / 'data'))
    assert len(both.runs) == 2
    with pytest.raises(ValueError):
        dv.check_destination(both, os.path.join(str(tmp_path / 'data'), 'protocol_2', 'x'))
    assert dv.check_destination(both, os.path.join(str(tmp_path / 'data'), 'protocol_2'))
    out = dv.process_run(both, str(tmp_path / 'data'), run='protocol_2',
                         groups=[k for k, g in both.groups.items() if g.run == 'protocol_2'])
    assert os.path.basename(out).startswith('protocol_2_processed_')
    assert snapshot(folder) == before


def test_a_job_cut_short_is_carried_on(tmp_path):
    folder, cat = run_and_cat(tmp_path, timepoints=3, planes=1)
    before = snapshot(folder)
    stop = threading.Event()
    said = []

    def status(text):
        said.append(text)
        if text.startswith('B2 t03'):
            stop.set()
    with pytest.raises(dv.Cancelled):
        dv.process_run(cat, str(tmp_path / 'out'), stamp='s', status_cb=status, cancel=stop)
    out = str(tmp_path / 'out' / 'protocol_20261211_120000_processed_s')
    doc = read_doc(out)
    assert doc['complete'] is False and [f['file'] for f in doc['files']] == [
        dv.STITCHED_DIR + '/B2/B2_t0001.tiff', dv.STITCHED_DIR + '/B2/B2_t0002.tiff']
    assert not [n for n in files_in(out) if n.endswith('.part')]
    assert dv.processed_info(out, cat) is not None
    assert dv.processed_info(str(tmp_path / 'out'), cat) is None
    times = {n: os.path.getmtime(os.path.join(out, n)) for n in files_in(out)
             if n.endswith('.tiff')}
    # Carried on: what is there is left, the rest is made.
    assert dv.process_run(cat, out, carry_on=True) == out
    doc = read_doc(out)
    assert doc['complete'] is True and len(doc['files']) == 6
    for n, when in times.items():
        assert os.path.getmtime(os.path.join(out, n)) == when, n
    # Other settings are not mixed into it.
    with pytest.raises(ValueError, match='other settings'):
        dv.process_run(cat, out, shading=False, carry_on=True)
    sel = dv.Selection()
    sel.set_tile('B2', 'TA1')
    with pytest.raises(ValueError, match='other settings'):
        dv.process_run(cat, out, selection=sel, carry_on=True)
    with pytest.raises(ValueError, match='not a processed folder'):
        dv.process_run(cat, str(tmp_path / 'out'), carry_on=True)
    # A new job in the same place gets a folder of its own.
    other = dv.process_run(cat, str(tmp_path / 'out'), stamp='s', timepoints=[0])
    assert other == out + '_2'
    # A file that this processing did not make is never written over.
    os.remove(os.path.join(other, dv.STITCHED_DIR, 'C3', 'C3_t0001.tiff'))
    doc = read_doc(other)
    doc['files'] = [f for f in doc['files'] if f['well'] != 'C3']
    with open(os.path.join(other, dv.PROCESSED_FILE), 'w', encoding='utf-8') as f:
        json.dump(doc, f)
    with open(os.path.join(other, dv.STITCHED_DIR, 'C3', 'C3_t0001.tiff'), 'wb') as f:
        f.write(b'somebody else\'s file')
    with pytest.raises(ValueError, match='not written over'):
        dv.process_run(cat, other, timepoints=[0], carry_on=True)
    with open(os.path.join(other, dv.STITCHED_DIR, 'C3', 'C3_t0001.tiff'), 'rb') as f:
        assert f.read() == b'somebody else\'s file'
    assert snapshot(folder) == before


def test_videos_of_wells_from_a_processed_folder_and_stitched_on_the_way(tmp_path):
    if not vt.available()['avi']['ok']:
        pytest.skip('no OpenCV')
    folder, cat = run_and_cat(tmp_path, timepoints=4, planes=2)
    before = snapshot(folder)
    sel = dv.Selection()
    sel.set_timepoint(2)
    out = dv.process_run(cat, str(tmp_path / 'out'), selection=sel)
    # The frames of a well, one at a time, from the processed files.
    frames = list(dv.processed_frames(out, 'B2', ['GREEN']))
    assert [f[0] for f in frames] == [0, 1, 3] and list(frames[0][1]) == ['GREEN']
    assert frames[0][3] == 60.0 and frames[0][2] == 2.0
    data = tifffile.imread(os.path.join(out, dv.STITCHED_DIR, 'B2', 'B2_t0001.tiff'))
    assert np.array_equal(frames[0][1]['GREEN'], data[1, 1])    # the middle plane kept
    small = next(dv.processed_frames(out, 'B2', side=100))
    assert max(small[1]['BF'].shape) <= 150 and small[2] == 4.0
    said = []
    done = dv.make_videos(cat, out, ['B2', 'C3'], 'avi', 5, selection=sel,
                          status_cb=said.append)
    assert [os.path.relpath(d['path'], out).replace('\\', '/') for d in done] == [
        'videos/B2_5fps.avi', 'videos/C3_5fps.avi']
    assert all(d['from'] == 'the processed files' and d['frames'] == 3 for d in done)
    got = vt.read_info(done[0]['path'])
    assert got['frames'] == 3 and got['size'][0] % 2 == 0 and got['size'][1] % 2 == 0
    # Again: beside the first, never over it.
    again = dv.make_videos(cat, out, ['B2'], 'avi', 5, selection=sel)
    assert os.path.basename(again[0]['path']) == 'B2_5fps_2.avi'
    # Any other folder: stitched for the video, with the Process settings.
    else_ = dv.make_videos(cat, str(tmp_path / 'elsewhere'), ['B2'], 'avi', 2, selection=sel,
                           channels=['BF'], shading=False,
                           ranges={'BF': (900.0, 2600.0)})
    assert else_[0]['from'] == 'stitched for the video' and else_[0]['frames'] == 3
    assert os.path.exists(str(tmp_path / 'elsewhere' / 'videos' / 'B2_2fps.avi'))
    if vt.available()['gif']['ok']:
        gif = dv.make_videos(cat, out, ['B2'], 'gif', 10, selection=sel)
        assert vt.read_info(gif[0]['path'])['frames'] == 3
    # A rejected well gets no video; no well, no video.
    sel.set_well('C3')
    with pytest.raises(ValueError):
        dv.make_videos(cat, out, ['C3'], 'avi', 5, selection=sel)
    assert snapshot(folder) == before


def test_the_display_tables_give_the_same_numbers():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 4096, (300, 300)).astype(np.uint16)
    slow = np.clip((img.astype(np.float32) - 100.0) / 2900.0, 0, 1)
    assert np.array_equal(dv.to_8bit(img, 100, 3000), (slow * 255.0 + 0.5).astype(np.uint8))
    g = dv.to_8bit(img, 100, 3000).astype(np.float32)
    tint = (0.2, 0.45, 1.0)
    want = np.clip(np.stack([g * c for c in tint], axis=-1) + 0.5, 0, 255).astype(np.uint8)
    assert np.array_equal(dv.colourize(img, 100, 3000, tint), want)
    small = img[:50, :50]
    assert np.array_equal(dv.to_8bit(small, 100, 3000), dv.to_8bit(img, 100, 3000)[:50, :50])
    assert dv.eta_text(40) == 'about 40 s left' and dv.eta_text(1380) == 'about 23 min left'
    assert dv.eta_text(9000) == 'about 2.5 h left'


@pytest.mark.parametrize('ref', ['BF', 'GREEN'])
def test_any_channel_nominated_places_the_tiles_of_every_channel(tmp_path, ref):
    folder, cat = run_and_cat(tmp_path, timepoints=2, planes=1)
    out = dv.process_run(cat, str(tmp_path / 'out'), shading=False, ref=ref, stamp=ref)
    doc = read_doc(out)
    assert doc['stitch_reference'] == ref and ref in doc['stitching']
    for rec in doc['files']:
        assert rec['stitch_reference'] == ref
        for c in rec['colours']:
            # every colour says it was placed by the reference colour
            assert f'positions matched on {ref}' in rec['how'][c] or \
                f'{ref} (the reference)' in rec['how'][c], rec['how'][c]
    # The places are the same for every colour: what the viewer shows and
    # what the files hold.
    cat.stitch_ref = ref
    a = dv.well_mosaic(cat, 'B2', 'BF', 0, method='seamless', max_pixels=dv.FILE_PIXELS,
                       level=0)
    b = dv.well_mosaic(cat, 'B2', 'GREEN', 0, method='seamless', max_pixels=dv.FILE_PIXELS,
                       level=0)
    assert np.allclose(a.model.xy, b.model.xy) and a.image.shape == b.image.shape
    assert a.matched_on == b.matched_on
    # Carrying on with another reference is refused.
    other = 'GREEN' if ref == 'BF' else 'BF'
    with pytest.raises(ValueError, match='other settings'):
        dv.process_run(cat, out, shading=False, ref=other, carry_on=True)


def test_the_processed_folder_holds_stitched_composites_then_timelapses(tmp_path):
    folder, cat = run_and_cat(tmp_path, timepoints=3, planes=2)
    before = snapshot(folder)
    out = dv.process_run(cat, str(tmp_path / 'out'), stamp='c',
                         ranges={'BF': (500.0, 3000.0)})
    names = files_in(out)
    assert stitched_in(names) == [f'{w}/{w}_t{t:04d}.tiff' for w in ('B2', 'C3')
                                  for t in (1, 2, 3)]
    slices = sorted(n for n in names if n.startswith(dv.SLICES_DIR + '/'))
    assert slices == sorted(f'{dv.SLICES_DIR}/t{t:04d}/{w}_z{z:02d}.tiff'
                            for t in (1, 2, 3) for w in ('B2', 'C3') for z in (1, 2))
    # One time-lapse per colour per well, then the composite made from them.
    assert sorted(n for n in names if n.startswith(dv.TIMELAPSE_DIR + '/')) == [
        f'{dv.TIMELAPSE_DIR}/{w}_{c}_timelapse.tif' for w in ('B2', 'C3')
        for c in ('BF', 'GREEN')]
    assert sorted(n for n in names if n.startswith(dv.COMPOSITE_DIR + '/')) == [
        f'{dv.COMPOSITE_DIR}/B2_composite_timelapse.tif',
        f'{dv.COMPOSITE_DIR}/C3_composite_timelapse.tif']
    # A composite slice: ONE RGB picture of the stitched, flattened colours.
    stitched = tifffile.imread(os.path.join(out, dv.STITCHED_DIR, 'B2', 'B2_t0002.tiff'))
    rgb = tifffile.imread(os.path.join(out, dv.SLICES_DIR, 't0002', 'B2_z02.tiff'))
    assert rgb.dtype == np.uint8 and rgb.shape == stitched.shape[2:] + (3,)
    doc = read_doc(out)
    fixed = doc['composite_ranges']['B2']
    assert fixed['BF'] == [500.0, 3000.0] and len(fixed['GREEN']) == 2
    want = dv.composite({'BF': stitched[1, 0], 'GREEN': stitched[1, 1]},
                        {c: tuple(v) for c, v in fixed.items()})
    assert np.array_equal(rgb, want)
    # A colour's time-lapse: every timepoint and plane of that colour, its LUT.
    with tifffile.TiffFile(os.path.join(out, dv.TIMELAPSE_DIR, 'B2_GREEN_timelapse.tif')) as tf:
        green = tf.asarray()
        meta = tf.imagej_metadata
    assert green.shape == (3, 2) + stitched.shape[2:]
    assert np.array_equal(green[1], stitched[:, 1])
    lut = np.asarray(meta['LUTs']).reshape(-1, 3, 256)[0]
    assert lut[:, 255].tolist() == [0, 255, 0] and meta['finterval'] == 60.0
    # The composite: assembled from the colours' time-lapses, colours separate.
    with tifffile.TiffFile(os.path.join(out, dv.COMPOSITE_DIR, 'B2_composite_timelapse.tif')) as tf:
        comp = tf.asarray()
        meta = tf.imagej_metadata
        assert tf.series[0].axes == 'TZCYX'
    assert comp.shape == (3,) + stitched.shape and np.array_equal(comp[1], stitched)
    assert meta['mode'] == 'composite' and meta['channels'] == 2 and meta['frames'] == 3
    assert [np.asarray(x)[:, 255].tolist() for x in meta['LUTs']] == [[255, 255, 255],
                                                                     [0, 255, 0]]
    # Fiji adds the colours: each white point widened by its share
    # (BF and GREEN half each), so the sum cannot saturate.
    assert list(meta['Ranges'][:2]) == [500.0, 500.0 + 2500.0 / 0.5]
    assert len(doc['composites']) == 12 and len(doc['timelapses']) == 4
    rec = [r for r in doc['timelapses'] if r['well'] == 'B2' and r['colour'] == 'BF'][0]
    assert rec['frames'] == 3 and rec['times_s'] == [60.0, 120.0, 180.0]
    comp_rec = [r for r in doc['composite_timelapses'] if r['well'] == 'B2'][0]
    assert comp_rec['made_from'] == [f'{dv.TIMELAPSE_DIR}/B2_BF_timelapse.tif',
                                     f'{dv.TIMELAPSE_DIR}/B2_GREEN_timelapse.tif']
    assert doc['folders'] == {'stitched': dv.STITCHED_DIR, 'composite_slices': dv.SLICES_DIR,
                              'timelapse_per_channel': dv.TIMELAPSE_DIR,
                              'composite_timelapse': dv.COMPOSITE_DIR}
    assert snapshot(folder) == before
    # One timepoint of a z-stack: a folder per plane; no time-lapse.
    folder2 = make_run(tmp_path / 'data' / 'protocol_z', 'position', timepoints=1, planes=3)
    out2 = dv.process_run(dv.open_folder(folder2), str(tmp_path / 'out'), stamp='z')
    names2 = files_in(out2)
    assert f'{dv.SLICES_DIR}/z01/B2.tiff' in names2 and f'{dv.SLICES_DIR}/z03/C3.tiff' in names2
    assert not [n for n in names2 if n.startswith((dv.TIMELAPSE_DIR, dv.COMPOSITE_DIR))]
    # One colour: its time-lapse, and nothing to composite.
    out3 = dv.process_run(cat, str(tmp_path / 'out'), ['GREEN'], stamp='g')
    assert [n for n in files_in(out3)
            if n.startswith((dv.SLICES_DIR, dv.TIMELAPSE_DIR, dv.COMPOSITE_DIR))] == [
        f'{dv.TIMELAPSE_DIR}/B2_GREEN_timelapse.tif', f'{dv.TIMELAPSE_DIR}/C3_GREEN_timelapse.tif']


def test_a_time_lapse_tiff_with_the_channels_separate_from_the_video_formats(tmp_path):
    """Every timepoint in ONE TIFF, the colours kept apart with their own
    look-up tables, so Fiji can still change them (owner's wish, 2026-12-14)."""
    folder, cat = run_and_cat(tmp_path, timepoints=3, planes=2)
    before = snapshot(folder)
    out = dv.process_run(cat, str(tmp_path / 'out'), stamp='h')
    comp = tifffile.imread(os.path.join(out, dv.COMPOSITE_DIR, 'B2_composite_timelapse.tif'))
    # From the processed files, and stitched on the way.
    done = dv.make_videos(cat, out, ['B2'], dv.HYPERSTACK_FMT, 10)
    assert os.path.basename(done[0]['path']) == 'B2_10fps_channels.tif'
    assert done[0]['from'] == 'the processed files'
    with tifffile.TiffFile(done[0]['path']) as tf:
        assert np.array_equal(tf.asarray(), comp) and tf.imagej_metadata['fps'] == 10.0
    sel = dv.Selection()
    sel.set_timepoint(1)
    fresh = dv.make_videos(cat, str(tmp_path / 'elsewhere'), ['B2'], dv.HYPERSTACK_FMT, 2,
                           selection=sel, channels=['GREEN'], shading=False)
    assert fresh[0]['from'] == 'stitched for the video' and fresh[0]['frames'] == 2
    with tifffile.TiffFile(fresh[0]['path']) as tf:
        assert tf.imagej_metadata['frames'] == 2 and tf.imagej_metadata.get('channels', 1) == 1
    # Too large for one ImageJ TIFF: reduced by a whole factor, and it says so.
    old = dv.HYPERSTACK_BYTES
    try:
        dv.HYPERSTACK_BYTES = comp.nbytes / 3.0
        small = dv.make_videos(cat, out, ['B2'], dv.HYPERSTACK_FMT, 5)[0]
        assert small['reduced'] >= 2 and 'reduced' in small['note']
    finally:
        dv.HYPERSTACK_BYTES = old
    assert snapshot(folder) == before


def test_only_the_products_asked_for_are_kept(tmp_path):
    """Owner's rule, 2026-12-15: the raw data is safe in the run; the
    processing gives exactly the products ticked, no product a second copy
    of another; everything by default."""
    folder, cat = run_and_cat(tmp_path, timepoints=3, planes=1)
    before = snapshot(folder)
    lapses = [f'{dv.TIMELAPSE_DIR}/{w}_{c}_timelapse.tif'
              for w in ('B2', 'C3') for c in ('BF', 'GREEN')]
    # Time-lapses only: the stitched pictures are a working step, removed.
    out = dv.process_run(cat, str(tmp_path / 'out'), stamp='a', stitched=False,
                         composite=False, composite_timelapses=False)
    names = files_in(out)
    assert sorted(n for n in names if not n.startswith('shading/')
                  and n != dv.PROCESSED_FILE) == lapses
    doc = read_doc(out)
    assert doc['keep_stitched'] is False and len(doc['files']) == 6
    assert all(r['removed'] for r in doc['files'])
    with tifffile.TiffFile(os.path.join(out, lapses[0])) as tf:
        assert tf.asarray().shape[0] == 3                      # every timepoint
    # carried on: nothing is stitched again (they were removed on purpose)
    again = dv.process_run(cat, out, carry_on=True, stitched=False, composite=False,
                           composite_timelapses=False)
    assert again == out and files_in(out) == names
    # Composite slices only.
    out = dv.process_run(cat, str(tmp_path / 'out'), stamp='b', stitched=False,
                         timelapses=False)
    names = files_in(out)
    assert not stitched_in(names) and not [n for n in names if n.startswith(
        (dv.TIMELAPSE_DIR, dv.COMPOSITE_DIR))]
    assert len([n for n in names if n.startswith(dv.SLICES_DIR + '/')]) == 6
    # The channel time-lapses without the composite one.
    out = dv.process_run(cat, str(tmp_path / 'out'), stamp='c', composite=False,
                         composite_timelapses=False)
    names = files_in(out)
    assert len(stitched_in(names)) == 6 and not [n for n in names if n.startswith(
        (dv.SLICES_DIR, dv.COMPOSITE_DIR))]
    # Channels left out: only GREEN, so nothing to composite.
    out = dv.process_run(cat, str(tmp_path / 'out'), ['GREEN'], stamp='d')
    doc = read_doc(out)
    assert doc['channels'] == ['GREEN']
    assert all(r['colours'] == ['GREEN'] for r in doc['files'])
    # Nothing asked for: refused, nothing made.
    with pytest.raises(ValueError, match='nothing to make'):
        dv.process_run(cat, str(tmp_path / 'out'), stamp='e', stitched=False,
                       composite=False, timelapses=False)
    # A single timepoint has no time-lapse: its stitched picture is kept.
    folder1 = make_run(tmp_path / 'data' / 'protocol_one', 'position', timepoints=1)
    out = dv.process_run(dv.open_folder(folder1), str(tmp_path / 'out'), stamp='f',
                         stitched=False, composite=False)
    assert len(stitched_in(files_in(out))) == 2
    assert snapshot(folder) == before


def unprocessed(folder):
    """The run's files without its processed folders and the lines the
    processing adds to run.log."""
    return {k: v for k, v in snapshot(folder).items()
            if not dv.is_processed_dir(k.split(os.sep)[0]) and k != 'run.log'}


def test_processed_files_go_into_a_folder_of_their_own_inside_the_run(tmp_path):
    """Owner's wish, 2026-12-22: raw and processed together."""
    folder, cat = run_and_cat(tmp_path, timepoints=3, planes=1)
    before = snapshot(folder)
    out = dv.process_run(cat, stamp='20261222_1000')
    assert out == os.path.join(folder, 'processed_20261222_1000')
    assert dv.process_run(cat, folder, stamp='20261222_1000') == out + '_2'
    names = files_in(out)
    assert stitched_in(names) == [f'{w}/{w}_t{t:04d}.tiff' for w in ('B2', 'C3')
                                  for t in (1, 2, 3)]
    assert read_doc(out)['complete'] is True
    assert dv.processed_folders(folder) == [out, out + '_2']
    # The run's own files: byte for byte as they were.
    assert unprocessed(folder) == before
    # Opened again, the run is the same: processed files are not read as data.
    again = dv.open_folder(folder)
    assert list(again.groups) == list(cat.groups) and again.colours == cat.colours
    assert {g: sorted(v.positions) for g, v in again.groups.items()} == \
        {g: sorted(v.positions) for g, v in cat.groups.items()}
    assert dv._sources(again) == dv._sources(cat)
    # It is carried on there, videos go into it, and a new one is made beside it.
    assert dv.check_destination(again, out) == out
    assert dv.process_run(again, out, carry_on=True) == out
    assert dv.process_run(again, out, stamp='b') == os.path.join(folder, 'processed_b')
    if vt.available()['avi']['ok']:
        done = dv.make_videos(again, out, ['B2'], 'avi')
        assert os.path.dirname(done[0]['path']) == os.path.join(out, 'videos')
        assert done[0]['from'].startswith('the ')               # from the processed files
    # Other code that reads a folder's tiles leaves the processed files out.
    import quark_stitch
    assert not [r for r, _d, _f in quark_stitch._walk(folder)
                if 'processed_' in os.path.relpath(r, folder)]
    # A run copied elsewhere with its processed folder inside: still its own.
    import shutil
    copy = str(tmp_path / 'elsewhere' / 'protocol_20261211_120000')
    shutil.copytree(folder, copy)
    moved = dv.open_folder(copy)
    there = os.path.join(copy, 'processed_20261222_1000')
    assert dv.processed_info(there, moved) is not None
    assert dv.process_run(moved, there, carry_on=True) == there
    assert unprocessed(folder) == before


def test_processing_after_the_run_makes_everything_inside_the_run(tmp_path):
    """post_process.run_after (owner's wish, 2026-12-16): flattened,
    stitched, composited, time-lapses and (unless left out) videos, in a new
    folder inside the run's folder (2026-12-22); the run's own files are not
    changed."""
    import post_process
    folder, _ = run_and_cat(tmp_path, timepoints=3, planes=1)
    before = snapshot(folder)
    lines = []
    res = post_process.run_after(folder, video=False, log_cb=lines.append)
    assert res['error'] is None, res
    out = res['folder']
    assert os.path.dirname(out) == folder
    assert os.path.basename(out).startswith('processed_')
    names = files_in(out)
    assert stitched_in(names)
    assert [n for n in names if n.startswith(dv.SLICES_DIR + '/')]
    assert [n for n in names if n.startswith(dv.TIMELAPSE_DIR + '/')]
    assert [n for n in names if n.startswith(dv.COMPOSITE_DIR + '/')]
    assert not [n for n in names if n.startswith('videos/')]
    assert res['videos'] == [] and any('time-lapses' in s for s in lines)
    assert unprocessed(folder) == before
    # a folder with nothing in it: said, nothing raised
    empty = tmp_path / 'data' / 'protocol_empty'
    empty.mkdir()
    res = post_process.run_after(str(empty), video=False)
    assert res['error'] and res['folder'] is None


def test_fields_flattened_by_quark_in_the_processed_files(tmp_path):
    """Owner's wish, 2026-12-21: each field's lens / meniscus shading divided
    out by Quark before stitching, for the colours chosen, recorded, and in
    place of the run's flat field for those colours."""
    import pytest
    import quark_stitch
    assert dv.flatten_spec(None) is None
    spec = dv.flatten_spec({'strength': 5}, ['BF', 'PC', 'DF', 'GREEN'])
    assert spec == {'model': 'auto', 'strength': quark_stitch.MAX_STRENGTH,
                    'colours': ['BF', 'PC']}           # transmitted, not DF / fluorescence
    with pytest.raises(ValueError):
        dv.flatten_spec({'model': 'nonsense'})
    fix = dv.tile_fix(None, None, {'model': 'rings', 'strength': 0.5})
    assert callable(fix) and 'flattened by Quark' in fix.words and '0.5' in fix.words
    assert dv.tile_fix(None, None, None) is None
    if not quark_stitch.available():
        pytest.skip('Quark is not installed here')
    folder, cat = run_and_cat(tmp_path, timepoints=2, planes=1)
    before = snapshot(folder)
    out = dv.process_run(cat, str(tmp_path / 'out'), stamp='f', timelapses=False,
                         flatten={'model': 'curve', 'strength': 1.0, 'colours': ['BF']})
    doc = read_doc(out)
    assert doc['field_flatten'] == {'model': 'curve', 'strength': 1.0, 'colours': ['BF']}
    assert doc['gains']['BF'].startswith('not used: each field is flattened by Quark')
    assert not doc['gains']['GREEN'].startswith('not used')
    assert stitched_in(files_in(out))
    # carrying on needs the same flattening
    with pytest.raises(ValueError):
        dv.process_run(cat, out, carry_on=True, timelapses=False)
    assert snapshot(folder) == before


def test_what_is_made_shows_what_was_acquired(tmp_path):
    """Owner's rule (2026-12-22): every output, the videos above all, must
    look like the raw data played. No shading is guessed (a surface fitted
    to each image's background made a round well's dark corners glow), the
    well is not evened out and no petals are subtracted unless asked for,
    black points leave the empty canvas out, and a video is drawn as the
    viewer draws the run (turned, on the view's curve)."""
    import inspect
    import shading_models
    import online_processing as op
    # Nothing guessed: with neither Quark's pattern nor overlaps, refused.
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[0:128, 0:128]
    lit = [(2000 - 0.05 * ((yy - 64) ** 2 + (xx - 64) ** 2)
            + rng.normal(0, 20, (128, 128))).astype(np.float32) for _ in range(3)]
    shading_models.from_tiles(lit)                      # (a guess is possible)
    with pytest.raises(shading_models.FitError, match='left as acquired'):
        shading_models.from_tiles(lit, guess=False)
    # Corrections that change the look are off unless switched on.
    for fn in (dv.process_run, dv.make_videos, dv.run_fixes):
        ps = inspect.signature(fn).parameters
        assert ps['petals'].default is False
        if 'even' in ps:
            assert ps['even'].default is False
    # Black points without the empty canvas between tiles.
    canvas = np.zeros((200, 200), np.uint16)
    canvas[50:150, 50:150] = rng.integers(1000, 1100, (100, 100))
    assert dv.auto_range(canvas)[0] > 900 and op.display_range(canvas)[0] > 900
    # The view's curve reaches the video's pictures.
    img = np.linspace(0, 4000, 256 * 64).reshape(64, 256).astype(np.uint16)
    lin = dv.view_rgb({'BF': img}, {'BF': (0, 4000)})
    g3 = dv.view_rgb({'BF': img}, {'BF': (0, 4000)}, gamma=3.0)
    assert g3[32, 32, 0] > lin[32, 32, 0] + 40
    # A video of a run is turned as the viewer turns it.
    if not vt.available()['avi']['ok']:
        return
    import cv2
    folder, cat = run_and_cat(tmp_path, timepoints=2)
    before = snapshot(folder)
    frames = {}
    for turned in (False, True):
        d = dv.make_videos(cat, str(tmp_path / f'v{int(turned)}'), ['B2'], 'avi', 5,
                           channels=['BF'], ranges={'BF': (900.0, 2600.0)},
                           turned=turned)[0]
        ok, f = cv2.VideoCapture(d['path']).read()
        assert ok
        frames[turned] = f[..., 0].astype(np.float32)
    a, b = frames[False], frames[True]
    h, w = a.shape
    mid = (slice(h // 4, 3 * h // 4), slice(w // 4, 3 * w // 4))
    flipped = a[::-1, ::-1][mid]
    assert np.corrcoef(flipped.ravel(), b[mid].ravel())[0, 1] > 0.95
    assert np.corrcoef(a[mid].ravel(), b[mid].ravel())[0, 1] < 0.9
    assert snapshot(folder) == before


def test_round_wells_get_no_field_pattern_of_petals(tmp_path, monkeypatch):
    """The 18 Dec run, processed on 22 Dec 2026: with the petals taken out
    around each well, the processing ALSO subtracted the one pattern per
    field from every darkfield tile, which left two arcs back to back in
    the stitched darkfield. Round wells: only the petals around the well
    (measured on each stitched picture); the field pattern is not even
    measured."""
    folder = make_run(tmp_path / 'data' / 'protocol_20261222_120000', 'position',
                      timepoints=1, planes=1, channels=('BF', 'DF'))
    cat = dv.open_folder(folder)
    monkeypatch.setattr(dv, 'wells_are_round', lambda cat, groups=None: True)

    def never(*a, **k):
        raise AssertionError('the field pattern of petals was measured for round wells')
    monkeypatch.setattr(dv, 'process_petals', never)
    seen = []
    real = dv.process_planes

    def planes(*a, **k):
        seen.append(k.get('petals'))
        return real(*a, **k)
    monkeypatch.setattr(dv, 'process_planes', planes)
    out = dv.process_run(cat, str(tmp_path / 'out'), petals=True)
    doc = read_doc(out)
    assert 'around each round well' in doc['petals']['DF']
    assert not os.path.exists(os.path.join(out, 'shading', 'petals_DF.npy'))
    assert seen and all(seen)                   # asked of every stitched picture
    # (the videos' route: it would raise if it measured the field pattern)
    dv.run_fixes(cat, ['DF'], shading=False, petals=True)
    # Without round wells the field pattern is used as before.
    monkeypatch.setattr(dv, 'wells_are_round', lambda cat, groups=None: False)
    with pytest.raises(AssertionError, match='field pattern'):
        dv.process_run(cat, str(tmp_path / 'out2'), petals=True)


def test_a_flattened_tile_is_told_where_its_hot_spot_must_be(tmp_path, monkeypatch):
    """The second pass after Quark's flattening (``even_out.hot_spot_rest``)
    looks for the hot spot only beside the well's centre: every tile's
    correction is given that place; a correction that does not flatten is
    called as before."""
    import even_out
    folder, cat = run_and_cat(tmp_path, timepoints=1, planes=1)
    p = next(iter(cat.groups['B2'].positions.values()))
    img = dv.read_plane(p, 'BF', 0, None, 0)
    got = []

    def flat(img, spot=None, well=None):
        got.append((spot, well))
        return img
    flat.wants_spot = True
    monkeypatch.setattr(dv, 'well_in_tile', lambda cat, p, shape: ((0.0, 50.0), 80.0))
    assert dv._fix_tile(flat, img, cat, p) is img
    (spot, well), = got
    assert well == ((0.0, 50.0), 80.0)                  # the well's place in the tile
    assert spot == even_out.spot_place((0.0, 50.0), img.shape[:2])
    # (no round well known: the correction is called plainly)
    monkeypatch.setattr(dv, 'well_in_tile', lambda cat, p, shape: None)
    assert dv._fix_tile(flat, img, cat, p) is img and got[-1] == (None, None)
    plain = []
    assert dv._fix_tile(lambda im: plain.append(1) or im, img, cat, p) is img and plain == [1]
    # The run's correction asks for it exactly when it flattens.
    assert dv.tile_fix(None, None, {'model': 'auto', 'strength': 1.0}).wants_spot is True
    assert 'hot spot' in dv.tile_fix(None, None, {'model': 'auto', 'strength': 1.0}).words
    # Where it must be: beside the well's centre, a little toward the field's middle.
    x, y = even_out.spot_place((0.0, 50.0), (100, 200))
    assert 0 < x < 20 and y == 50.0


def test_a_field_flattened_by_quark_keeps_its_level(monkeypatch):
    """Quark flattens each field against a level of its own choosing: two
    tiles of one well came out 23 % apart (E11, 18 Dec 2026), and a tile's
    level could change between timepoints. The flattened field is scaled to
    the lit part's median the raw field has."""
    rng = np.random.default_rng(3)
    raw = rng.normal(2400, 30, (300, 300)).clip(0, 4095).astype(np.uint16)
    raw[:, :40] = 200                                   # a well's dark wall
    monkeypatch.setattr(dv.quark_stitch, 'flatten_field',
                        lambda img, model, strength, fit_range=False:
                        ((img.astype(np.float32) * 0.62).astype(np.uint16), {}))
    out = dv._flatten(raw, 'auto', 1.0)
    assert out.dtype == raw.dtype
    lit = raw > 1200
    assert np.median(out[lit]) == pytest.approx(np.median(raw[lit]), rel=0.003)
    # A field too dark to measure is given back as it is.

    def refuse(*a, **k):
        raise ValueError('too dark')
    monkeypatch.setattr(dv.quark_stitch, 'flatten_field', refuse)
    assert dv._flatten(raw, 'auto', 1.0) is raw
    # The gradient sweep is part of the processing only when asked for.
    import inspect
    for fn in (dv.process_run, dv.make_videos, dv.process_planes):
        assert inspect.signature(fn).parameters['sweep'].default is False


def test_round_wells_have_the_light_around_the_well_taken_out_not_a_free_form(tmp_path, monkeypatch):
    """Owner, 2026-12-23: phase contrast "lost a lot of definition". Quark's
    free-form flattening followed the specimen (a dense clump came out
    hollow). Round wells: each field's light is what circles about the
    meniscus' core share (``even_out.well_field``), divided out of
    transmitted light, subtracted from darkfield when its petals are taken
    out; Quark is then not needed, and stays for other vessels and for a
    shape the user chose."""
    folder, cat = run_and_cat(tmp_path, timepoints=1, planes=1)
    spec = dv.flatten_spec({'model': 'auto'}, ['BF', 'DF', 'GREEN'])
    monkeypatch.setattr(dv, 'wells_are_round', lambda cat, groups=None: True)
    assert dv.around_mode(cat, 'BF', None, spec, petals=True) == 'divide'
    assert dv.around_mode(cat, 'DF', None, spec, petals=True) == 'subtract'
    assert dv.around_mode(cat, 'DF', None, spec, petals=False) is None
    assert dv.around_mode(cat, 'GREEN', None, spec, petals=True) is None      # fluorescence: never
    assert dv.around_mode(cat, 'BF', None, dv.flatten_spec({'model': 'rings'}, ['BF']), True) is None
    monkeypatch.setattr(dv, 'wells_are_round', lambda cat, groups=None: False)
    assert dv.around_mode(cat, 'BF', None, spec, petals=True) is None

    # A tile of a round well: the well's light, not Quark.
    def no_quark(*a, **k):
        raise AssertionError('Quark was asked to flatten a field of a round well')
    monkeypatch.setattr(dv, '_flatten', no_quark)
    fix = dv.tile_fix(None, None, {'model': 'auto', 'strength': 1.0}, 'divide')
    assert fix.wants_spot and fix.flat_tiles and 'around the well' in fix.words
    yy, xx = np.mgrid[0:240, 0:240].astype(np.float32)
    r = np.hypot(xx - 120, yy - 120)
    img = (1500 * (1 + 0.8 * np.exp(-(r / 40.0) ** 2))).astype(np.uint16)
    out = fix(img, (120.0, 120.0), ((120.0, 120.0), 400.0))
    inner = out[40:200, 40:200].astype(np.float32)
    assert inner.std() / inner.mean() < 0.02            # the bright core is gone
    # Darkfield with its light subtracted: tiles may still differ by a slope.
    df = dv.tile_fix(None, None, None, 'subtract')
    assert df.wants_spot and not df.flat_tiles
    # No well known for the tile: Quark's flattening as before.
    called = []
    monkeypatch.setattr(dv, '_flatten', lambda im, model, strength: called.append(1) or im)
    fix(img)
    assert called == [1]


def test_a_wells_black_and_white_come_from_inside_the_well():
    """The walls and the plastic around a well are far darker and brighter
    than anything in it: black and white are set from the middle of a
    well's picture, so the specimen has the range."""
    rng = np.random.default_rng(5)
    img = rng.normal(2000, 40, (400, 600)).astype(np.float32)
    img[:, :60] = 150                                    # the wall
    img[:, 540:] = 6000                                  # plastic outside
    lo, hi = dv.auto_range(img)
    li, hi_in = dv.auto_range(img, inner=dv.WELL_INNER)
    assert lo < 400 and hi > 5000
    assert 1800 < li < 2000 < hi_in < 2200
    # A picture that is mostly empty in the middle: the whole of it.
    hollow = img.copy()
    hollow[70:330, 110:490] = 0
    assert dv.auto_range(hollow, inner=dv.WELL_INNER) == dv.auto_range(hollow)
