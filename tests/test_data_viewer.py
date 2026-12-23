"""The data viewer's logic (data_viewer.py): what a folder holds, mosaics of a
well placed where the stage was, the plate overview, display scaling and
post-processing that writes new files only.

Runs, scans and recordings are made with the app's own writers
(well_file.RunSaver / WellWriter, acquisition.run_tile_scan,
multi_acquire.ImageSet, fast_timelapse.Recorder) from one synthetic scene, so
that every tile's pixels are known from its stage position."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

tifffile = pytest.importorskip('tifffile')

import data_viewer as dv  # noqa: E402
import experiment  # noqa: E402
import quark_stitch  # noqa: E402
import well_file  # noqa: E402

UM = 2.0                    # um per pixel
TH, TW = 128, 160           # tile rows, columns (one reduced copy: 64 x 80)
STEP_X, STEP_Y = 128, 96    # tile pitch in pixels (20 / 25 % overlap)
# Where the wells' middles are on the stage (um): B2 and C3 of a 9 mm plate.
# (the Lumascope's stage runs against the plate: C3 lies at lower X and Y than B2)
WELLS = {'B2': (29000.0, 24000.0), 'C3': (20000.0, 15000.0)}
SITES = {'TA1': (0, 0), 'TA2': (0, 1), 'TB1': (1, 0), 'TB2': (1, 1)}
needs_quark = pytest.mark.skipif(not quark_stitch.available(),
                                 reason=quark_stitch.why_unavailable() or 'no Quark')


def scene(x0: int, y0: int, h: int = TH, w: int = TW, channel: str = 'BF',
          z: int = 0, t: int = 0) -> np.ndarray:
    """The sample seen with the field's top-left at global pixel (x0, y0)."""
    yy, xx = np.mgrid[y0:y0 + h, x0:x0 + w]
    base = {'BF': 1000, 'GREEN': 300}.get(channel, 500)
    v = (base + 40 * z + 25 * t + ((xx * 7 + yy * 13) % 997)
         + 400 * (((xx // 11) + (yy // 9)) % 2))
    return v.astype(np.uint16)


def tile_xy(well: str, site: str) -> tuple[float, float]:
    """The stage position (middle of the field) of a tile."""
    cx, cy = WELLS[well]
    r, c = SITES[site]
    return cx + (c - 0.5) * STEP_X * UM, cy + (r - 0.5) * STEP_Y * UM


def frame_at(x_um: float, y_um: float, **kw) -> np.ndarray:
    x0 = int(round(x_um / UM - TW / 2))
    y0 = int(round(y_um / UM - TH / 2))
    return scene(x0, y0, **kw)


def positions_list():
    return [{'name': f'{w}_{s}', 'well': w, 'site': s, 'x_um': tile_xy(w, s)[0],
             'y_um': tile_xy(w, s)[1], 'z_um': 5000.0} for w in WELLS for s in SITES]


def write_experiment(folder, fmt):
    with open(os.path.join(folder, 'experiment.json'), 'w', encoding='utf-8') as f:
        json.dump({'format': 'lvp-protocol-1', 'labware_name': '96-well plate',
                   'positions': positions_list(),
                   'run': {'um_per_px': UM, 'save_format': fmt}}, f)


def make_run(folder, fmt, timepoints=2, planes=3, channels=('BF', 'GREEN')):
    os.makedirs(folder, exist_ok=True)
    write_experiment(folder, fmt)
    saver = well_file.RunSaver(str(folder), fmt, um_per_px=UM, z_step_um=2.0,
                               name_of=experiment.file_name)
    for t in range(1, timepoints + 1):
        for p in positions_list():
            for ch in channels:
                for z in range(1, planes + 1):
                    saver.save(frame_at(p['x_um'], p['y_um'], channel=ch, z=z - 1, t=t - 1),
                               well=p['well'], site=p['site'], z_index=z, channel=ch,
                               timepoint=t, x_um=p['x_um'], y_um=p['y_um'],
                               z_um=5000.0 + z, t_s=60.0 * t, exposure_ms=10.0)
            saver.end_position()
    saver.close()
    return str(folder)


def snapshot(folder):
    out = {}
    for root, _d, files in os.walk(folder):
        for n in files:
            p = os.path.join(root, n)
            with open(p, 'rb') as f:
                out[os.path.relpath(p, folder)] = hashlib.sha1(f.read()).hexdigest()
    return out


# ------------------------------------------------------------- indexing

@pytest.mark.parametrize('fmt', ['position', 'ome-tiff', 'zarr', 'run-ome-tiff',
                                 'run-zarr', 'single'])
def test_a_protocol_run_is_indexed_in_every_save_format(tmp_path, fmt):
    folder = make_run(tmp_path / 'protocol_20261211_120000', fmt)
    cat = dv.open_folder(folder)
    assert cat.wells == ['B2', 'C3'], cat.summary()
    assert cat.colours == ['BF', 'GREEN']
    assert cat.timepoints == [0, 1] and cat.max_z == 3
    assert list(cat.runs) == [''] and cat.runs[''].kind == 'protocol run'
    assert fmt in cat.runs[''].formats
    assert cat.runs[''].labware is not None and cat.runs[''].labware.rows == 8
    for well in WELLS:
        g = cat.groups[well]
        assert list(g.positions) == ['TA1', 'TA2', 'TB1', 'TB2']
        for site, p in g.positions.items():
            assert (p.x_um, p.y_um) == tile_xy(well, site) and p.xy_known
            assert p.um_per_px == UM and p.shape == (TH, TW)
            assert p.n_z('GREEN') == 3
    p = cat.position('C3', 'TB1')
    want = frame_at(*tile_xy('C3', 'TB1'), channel='GREEN', z=2, t=1)
    assert np.array_equal(p.read('GREEN', t=1, z=2), want)
    # The middle plane when no z is asked for; a reduced copy at level 1.
    assert np.array_equal(p.read('BF', t=0), frame_at(*tile_xy('C3', 'TB1'), z=1))
    small = p.read('BF', t=0, z=0, level=1)
    assert small.shape == (TH // 2, TW // 2)
    assert np.array_equal(small, well_file.reduced(frame_at(*tile_xy('C3', 'TB1')), 2))
    assert p.read('RED', t=0) is None


def test_output_folders_are_not_read_as_data_and_pictures_are_products(tmp_path):
    folder = make_run(tmp_path / 'run', 'position', timepoints=1, planes=1)
    # What processing made from the run: never indexed as wells.
    make_run(tmp_path / 'run' / 'shading_corrected', 'position', timepoints=1, planes=1)
    os.makedirs(tmp_path / 'run' / 'quark')
    tifffile.imwrite(str(tmp_path / 'run' / 'quark' / 'B2_stitched.ome.tif'),
                     np.zeros((10, 10), np.uint16))
    cat = dv.open_folder(folder)
    assert sum(len(g.positions) for g in cat.groups.values()) == 8
    assert any(p.endswith('B2_stitched.ome.tif') for p in cat.products)
    assert dv.read_product(cat.products[0]).shape == (10, 10)


def test_an_unfinished_position_file_is_read_from_its_index(tmp_path):
    saver = well_file.RunSaver(str(tmp_path), 'position', um_per_px=UM)
    x, y = tile_xy('B2', 'TA1')
    saver.save(frame_at(x, y), well='B2', site='TA1', z_index=1, channel='BF',
               timepoint=1, x_um=x, y_um=y)
    # Not closed: the run is still taking it.
    path = os.path.join(str(tmp_path), 'B2', 'B2_TA1_t0001.ome.tiff')
    assert os.path.exists(path + '.index.json')
    cat = dv.open_folder(str(tmp_path))
    assert np.array_equal(cat.position('B2', 'TA1').read('BF'), frame_at(x, y))
    saver.close()


def _scope_scan(tmp_path, save_format):
    import acquisition as acq

    class Scope:
        x = y = 0.0

        def move_xy(self, x, y, wait=True):
            self.x, self.y = float(x), float(y)

        def move_z(self, z, wait=True):
            pass

        def set_channel(self, ch, cs=None):
            pass

        def leds_off(self):
            pass

        def get_pos(self):
            return self.x, self.y, 0.0

        def grab_settled(self, settle_s=0.0, **_):
            return frame_at(self.x, self.y)

    positions = acq.tile_positions_grid(20000.0, 20000.0, TW * UM, TH * UM, 2, 3,
                                        overlap_pct=20.0)
    out = str(tmp_path / 'tilescan_20261211_120000')
    os.makedirs(out)
    acq.run_tile_scan(Scope(), positions, {'BF': acq.ChannelSettings(enabled=True)},
                      None, None, UM, out, threading.Event(), settle_s=0.0,
                      total=len(positions), save_format=save_format)
    return out, positions


@pytest.mark.parametrize('save_format', ['single', 'ome-tiff', 'zarr'])
def test_a_tile_scan_is_one_group_with_its_tiles_where_the_stage_was(tmp_path, save_format):
    out, positions = _scope_scan(tmp_path, save_format)
    cat = dv.open_folder(out)
    assert cat.runs[''].kind == 'tile scan'
    (g,) = cat.groups.values()
    assert len(g.positions) == len(positions) == 6
    for i, (x, y) in enumerate(positions):
        p = g.positions[f'tile_{i:04d}']
        assert (p.x_um, p.y_um) == (x, y) and p.um_per_px == UM
        assert np.array_equal(p.read('BF'), frame_at(x, y))
    assert any(os.path.basename(p) == 'stitched_BF.tiff' for p in cat.products)


def test_a_start_acquisition_a_fast_time_lapse_and_a_live_experiment(tmp_path):
    import fast_timelapse
    import multi_acquire
    # START: three tiles, two timepoints, saved as the app saves them.
    acq_dir = tmp_path / 'data' / 'acq_20261211_120000'
    images = multi_acquire.ImageSet({'said': 'test'}, um_per_px=UM)
    where = [(10000.0, 10000.0), (10000.0 + STEP_X * UM, 10000.0),
             (10000.0, 10000.0 + STEP_Y * UM)]
    for t in range(2):
        for i, (x, y) in enumerate(where):
            images.add(frame_at(x, y, t=t), i, t, 'BF', 0, x_um=x, y_um=y)
    images.save(str(acq_dir / 'acquisition.ome.tiff'))
    # A fast time-lapse of five frames (no reduced copies).
    fast_dir = tmp_path / 'data' / 'fast_20261211_120500'
    rec = fast_timelapse.Recorder(str(fast_dir / 'GREEN.ome.tiff'), 'GREEN', um_per_px=UM,
                                  x_um=5000.0, y_um=6000.0)
    for n in range(5):
        rec.put(frame_at(5000.0, 6000.0, channel='GREEN', t=n), n, 0.1 * n)
    rec.close()
    # A live experiment: two colours of one imaging phase.
    live = tmp_path / 'data' / 'live_20261211_121000'
    os.makedirs(live)
    (live / 'timeline.csv').write_text('t_s,event\n', encoding='utf-8')
    (live / 'experiment.json').write_text('{}', encoding='utf-8')
    for ch in ('GREEN', 'RED'):
        r = fast_timelapse.Recorder(str(live / 'r001_p01_image' / f'{ch}.ome.tiff'), ch,
                                    um_per_px=UM, json_name=f'{ch}.json')
        for n in range(3):
            r.put(frame_at(0.0 + 1000, 1000.0, channel=ch, t=n), n, 0.2 * n)
        r.close()

    cat = dv.open_folder(str(tmp_path / 'data'))
    kinds = {r.label: r.kind for r in cat.runs.values()}
    assert kinds == {'acq_20261211_120000': 'acquisition',
                     'fast_20261211_120500': 'fast time-lapse',
                     'live_20261211_121000': 'live experiment'}
    acq_g = cat.groups['acq_20261211_120000/acq_20261211_120000']
    assert list(acq_g.positions) == ['P1', 'P2', 'P3']
    assert (acq_g.positions['P2'].x_um, acq_g.positions['P2'].y_um) == where[1]
    assert np.array_equal(acq_g.positions['P3'].read('BF', t=1), frame_at(*where[2], t=1))
    fast = cat.groups['fast_20261211_120500/fast_20261211_120500'].positions['P1']
    assert fast.timepoints == [0, 1, 2, 3, 4] and fast.colours == ['GREEN']
    assert np.array_equal(fast.read('GREEN', t=3),
                          frame_at(5000.0, 6000.0, channel='GREEN', t=3))
    # Read at a level the file does not store: reduced here.
    assert fast.read('GREEN', t=0, level=1).shape == (TH // 2, TW // 2)
    phase = cat.groups['live_20261211_121000/r001_p01_image'].positions['P1']
    assert sorted(phase.colours) == ['GREEN', 'RED'] and phase.timepoints == [0, 1, 2]


def test_positions_without_a_stage_position_are_laid_out_by_their_names(tmp_path):
    with well_file.WellWriter(str(tmp_path / 'B2.ome.tiff'), 'ome-tiff', um_per_px=UM,
                              well='B2') as w:
        for site in SITES:
            w.add(scene(0, 0), tile=site, channel='BF')
    cat = dv.open_folder(str(tmp_path))
    g = cat.groups['B2']
    assert not any(p.xy_known for p in g.positions.values())
    m = dv.well_mosaic(cat, 'B2', 'BF', method='stage')
    r = {t.site: t for t in m.tiles}
    # TA2 right of TA1, TB1 below it, abutting.
    assert r['TA2'].x - r['TA1'].x == pytest.approx(TW)
    assert r['TB1'].y - r['TA1'].y == pytest.approx(TH)
    assert 'not recorded' in m.how


# -------------------------------------------------------------- mosaics

def test_a_well_mosaic_puts_every_tile_where_the_stage_was(tmp_path):
    cat = dv.open_folder(make_run(tmp_path / 'run', 'position', timepoints=1, planes=1))
    m = dv.well_mosaic(cat, 'B2', 'BF', level=0, method='stage')
    assert m.image.shape == (TH + STEP_Y, TW + STEP_X)
    r = {t.site: t for t in m.tiles}
    assert (r['TA1'].x, r['TA1'].y) == (0, 0)
    assert (r['TA2'].x, r['TA2'].y) == (STEP_X, 0)
    assert (r['TB2'].x, r['TB2'].y) == (STEP_X, STEP_Y)
    assert (r['TB2'].w, r['TB2'].h) == (TW, TH)
    # The same sample everywhere (the tiles agree where they overlap).
    x0, y0 = tile_xy('B2', 'TA1')
    want = scene(int(round(x0 / UM - TW / 2)), int(round(y0 / UM - TH / 2)),
                 TH + STEP_Y, TW + STEP_X)
    assert np.array_equal(m.image, want)
    assert m.um_per_px == UM
    # A pixel of the picture is where the stage says.
    cx, cy = r['TB1'].centre
    assert m.to_stage(cx, cy) == pytest.approx(tile_xy('B2', 'TB1'))
    assert m.tile_at(cx, cy).site == 'TB1'
    # Level 1: half the size, the same layout.
    m1 = dv.well_mosaic(cat, 'B2', 'BF', level=1, method='stage')
    r1 = {t.site: t for t in m1.tiles}
    assert (r1['TB2'].x, r1['TB2'].y) == (STEP_X / 2, STEP_Y / 2)
    assert m1.um_per_px == 2 * UM
    # Kept under the size asked: reduced by a whole factor.
    m2 = dv.well_mosaic(cat, 'B2', 'BF', level=0, method='stage', max_pixels=5000)
    assert m2.image.size <= 5000 * 1.2 and m2.px_scale > 1


def test_a_missing_tile_is_outlined_but_empty(tmp_path):
    folder = make_run(tmp_path / 'run', 'position', timepoints=1, planes=1)
    os.remove(os.path.join(folder, 'B2', 'B2_TB2_t0001.ome.tiff'))
    # A tile taken in one colour only.
    os.remove(os.path.join(folder, 'B2', 'B2_TA2_t0001.ome.tiff'))
    saver = well_file.RunSaver(folder, 'position', um_per_px=UM)
    x, y = tile_xy('B2', 'TA2')
    saver.save(frame_at(x, y), well='B2', site='TA2', z_index=1, channel='BF',
               timepoint=1, x_um=x, y_um=y)
    saver.close()
    cat = dv.open_folder(folder)
    assert 'TB2' not in cat.groups['B2'].positions
    assert cat.groups['B2'].positions['TA2'].colours == ['BF']
    m = dv.well_mosaic(cat, 'B2', 'GREEN', level=0, method='stage')
    r = {t.site: t for t in m.tiles}
    assert r['TA2'].missing and not r['TA1'].missing


@needs_quark
def test_quark_stitches_a_well_and_its_tiles_lie_where_the_overlaps_say(tmp_path):
    cat = dv.open_folder(make_run(tmp_path / 'run', 'position', timepoints=1, planes=1))
    m = dv.well_mosaic(cat, 'B2', 'BF', level=0, method='quark')
    assert 'Quark' in m.how
    r = {t.site: t for t in m.tiles}
    assert abs(r['TA2'].x - r['TA1'].x - STEP_X) <= 1.5
    assert abs(r['TB1'].y - r['TA1'].y - STEP_Y) <= 1.5
    assert abs(m.image.shape[1] - (TW + STEP_X)) <= 2
    assert abs(m.image.shape[0] - (TH + STEP_Y)) <= 2


def test_without_quark_auto_stitching_falls_back_to_the_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(quark_stitch, '_load', lambda: None)
    monkeypatch.setattr(quark_stitch, '_why', 'not installed (test)')
    cat = dv.open_folder(make_run(tmp_path / 'run', 'position', timepoints=1, planes=1))
    m = dv.well_mosaic(cat, 'C3', 'BF', level=0, method='auto')
    assert 'as one picture' in m.how          # seamless.py needs no Quark
    m = dv.well_mosaic(cat, 'C3', 'BF', level=0, method='stage')
    assert 'stage positions' in m.how
    with pytest.raises(quark_stitch.QuarkUnavailable):
        dv.well_mosaic(cat, 'C3', 'BF', method='quark')


def test_the_plate_overview_puts_the_wells_at_their_places(tmp_path):
    cat = dv.open_folder(make_run(tmp_path / 'run', 'position', timepoints=1, planes=1))
    ov = dv.plate_overview(cat, 'BF', max_side=512)
    assert max(ov.image.shape) <= 512 + 1
    w = {r.name: r for r in ov.wells}
    assert sorted(w) == ['B2', 'C3']
    um = ov.um_per_px
    # The wells' middles are as far apart as on the stage.
    dx = (w['C3'].x + w['C3'].w / 2) - (w['B2'].x + w['B2'].w / 2)
    dy = (w['C3'].y + w['C3'].h / 2) - (w['B2'].y + w['B2'].h / 2)
    assert dx * um == pytest.approx(WELLS['C3'][0] - WELLS['B2'][0], abs=2 * um)
    assert dy * um == pytest.approx(WELLS['C3'][1] - WELLS['B2'][1], abs=2 * um)
    # Each well as wide as its tiles; the 96-well outline (6.4 mm) about it.
    assert w['B2'].w * um == pytest.approx((TW + STEP_X) * UM, abs=2 * um)
    cx, cy, ow, oh, shape = w['B2'].outline
    assert shape == 'round' and ow * um == pytest.approx(6400.0, rel=1e-6)
    assert ov.well_at(cx, cy).name == 'B2'
    # Read from the reduced copies: the tiles are far smaller than stored.
    assert ov.tiles[0].w < TW / 2
    assert ov.to_stage(cx, cy) == pytest.approx(WELLS['B2'], abs=2 * um)
    # Tiles between the wells are empty, inside them is the sample.
    assert ov.image[int(cy), int(cx)] > 0
    assert ov.image[int(cy) + int((dy) / 2), int(cx) + int(dx / 2)] == 0


def test_the_plate_overview_reads_the_stored_halvings(tmp_path, monkeypatch):
    cat = dv.open_folder(make_run(tmp_path / 'run', 'ome-tiff', timepoints=1, planes=1))
    levels = []
    real = well_file.read_plane

    def spy(path, doc, row, level=0):
        levels.append(level)
        return real(path, doc, row, level)
    monkeypatch.setattr(well_file, 'read_plane', spy)
    dv.plate_overview(cat, 'BF', max_side=256)
    assert levels and set(levels) == {1}


# -------------------------------------------------------------- display

def test_display_scaling_tints_and_composites():
    img = np.arange(0, 1000, dtype=np.uint16).reshape(20, 50)
    lo, hi = dv.auto_range(img, 0, 100)
    assert (lo, hi) == (1.0, 999.0)            # zeros (gaps) left out
    g = dv.to_8bit(img, 100, 600)
    assert g.dtype == np.uint8 and g.flat[100] == 0 and g.flat[600] == 255
    assert g.flat[350] == 128
    rgb = dv.colourize(img, 0, 999, dv.tint_of('GREEN'))
    assert rgb.shape == (20, 50, 3) and rgb[..., 0].max() == 0 and rgb[..., 1].max() == 255
    assert dv.tint_of('BLUE') == (0.0, 0.0, 1.0)      # pure blue, as in the files
    assert set(dv.CHANNELS) <= set(dv.TINTS)
    bf = np.full((20, 50), 500, np.uint16)
    red = np.zeros((22, 60), np.uint16)
    red[5, 5] = 1000
    comp = dv.composite({'BF': bf, 'RED': red}, {'BF': (0, 1000), 'RED': (0, 1000)})
    assert comp.shape == (20, 50, 3)
    # BF and RED have half the range each: the sum cannot saturate.
    assert tuple(comp[0, 0]) == (64, 64, 64)
    assert comp[5, 5, 0] in (191, 192) and comp[5, 5, 1] == 64
    out = dv.draw_outlines(comp, [dv.TileRect('g', 'TA1', 2, 2, 20, 10, 0, 0)])
    assert out.shape == comp.shape and not np.array_equal(out, comp)


def test_acquisition_channels_match():
    import acquisition
    assert tuple(acquisition.CHANNELS) == dv.CHANNELS


# ------------------------------------------------------- post-processing

def test_post_processing_writes_new_files_only(tmp_path):
    folder = make_run(tmp_path / 'run', 'position', timepoints=1, planes=2)
    before = snapshot(folder)
    cat = dv.open_folder(folder)
    paths = dv.stitch_to_files(cat, ['BF', 'GREEN'], method='stage', level=0)
    assert sorted(os.path.basename(p) for p in paths) == [
        'B2_BF_t0001_z02.tiff', 'B2_GREEN_t0001_z02.tiff',
        'C3_BF_t0001_z02.tiff', 'C3_GREEN_t0001_z02.tiff']
    img = tifffile.imread(paths[0])
    assert img.shape == (TH + STEP_Y, TW + STEP_X)
    with open(paths[0][:-5] + '.json', encoding='utf-8') as f:
        rec = json.load(f)
    assert {t['site'] for t in rec['tiles']} == set(SITES)
    record = dv.shading_correct_to_files(cat, 'BF', groups=['B2'], method='tiles')
    assert record['planes'] == 4 * 2
    assert os.path.exists(os.path.join(record['out_dir'], 'shading.json'))
    assert os.path.exists(os.path.join(record['out_dir'], 'gain_BF.npy'))
    view = dv.composite({'BF': img}, {'BF': dv.auto_range(img)})
    dv.export_view(os.path.join(folder, dv.EXPORT_OUT, 'view.png'), view, cat=cat)
    dv.export_view(os.path.join(folder, dv.EXPORT_OUT, 'view.tiff'), img, UM, cat=cat)
    with pytest.raises(ValueError):
        dv.export_view(os.path.join(folder, 'B2', 'B2_TA1_t0001.ome.tiff'), img, cat=cat)
    after = snapshot(folder)
    for name, digest in before.items():
        assert after[name] == digest, f'{name} was changed'
    new = [n for n in after if n not in before]
    assert new and all(n.split(os.sep)[0] in dv.VIEWER_DIRS for n in new), new
    # And the viewer's own output is not read as data the next time.
    again = dv.open_folder(folder)
    assert sum(len(g.positions) for g in again.groups.values()) == 8
    assert any(dv.STITCH_OUT in p for p in again.products)


@needs_quark
def test_quark_shading_options_write_corrected_copies(tmp_path):
    folder = make_run(tmp_path / 'run', 'position', timepoints=1, planes=1)
    before = snapshot(folder)
    cat = dv.open_folder(folder)
    rec = dv.shading_correct_to_files(cat, 'BF', method='flatten')
    assert rec['planes'] == 8
    m = dv.well_mosaic(cat, 'B2', 'BF', level=0, method='stage', shading='flatten')
    assert 'flattened' in m.how
    after = snapshot(folder)
    assert all(after[k] == v for k, v in before.items())


def test_a_cancelled_job_stops(tmp_path):
    cat = dv.open_folder(make_run(tmp_path / 'run', 'position', timepoints=1, planes=1))
    stop = threading.Event()
    stop.set()
    with pytest.raises(dv.Cancelled):
        dv.stitch_to_files(cat, 'BF', cancel=stop)


def test_every_channel_has_the_colour_its_name_says(tmp_path):
    """Owner's rule (2026-12-14): brightfield, phase contrast and darkfield
    grey; blue, green and red each their own colour; never by order."""
    tifffile = pytest.importorskip('tifffile')
    import online_processing as op
    grey, blue, green, red = (1.0, 1.0, 1.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)
    for names, want in ((('BF', 'Brightfield', 'PC', 'Phase', 'DF', 'darkfield', 'BF Z001'), grey),
                        (('BLUE', 'Blue', 'DAPI', 'snap_BLUE_1200'), blue),
                        (('GREEN', 'green', 'GFP', 'FITC', 'GREEN Z002'), green),
                        (('RED', 'Red', 'mCherry', 'TRITC'), red)):
        for n in names:
            assert well_file.rgb_of(n) == want, n
            assert dv.tint_of(n) == want, n
            assert tuple(well_file.lut_of(n)[:, 255] / 255.0) == want, n
    assert well_file.rgb_of('C1') == grey and well_file.channel_key('C1') is None
    assert well_file.ome_color('GFP') == well_file.ome_color('GREEN') == 0x00FF00FF
    # Files written by the app: the colours follow the names, in any order.
    order = ['RED', 'BF', 'BLUE', 'GREEN']
    path = str(tmp_path / 'stack.tiff')
    planes = [np.full((8, 8), 100 * (i + 1), np.uint16) for i in range(len(order))]
    op.write_hyperstack(path, iter(planes), 1, order, 8, 8, np.uint16)
    with tifffile.TiffFile(path) as tf:
        tops = [tuple(np.asarray(lut)[:, 255].tolist()) for lut in tf.imagej_metadata['LUTs']]
    assert tops == [(255, 0, 0), (255, 255, 255), (0, 0, 255), (0, 255, 0)]
    one = str(tmp_path / 'snap_PC_1.tiff')
    well_file.write_plane(one, planes[0], 'PC')
    with tifffile.TiffFile(one) as tf:
        lut = np.asarray(tf.imagej_metadata['LUTs']).reshape(-1, 3, 256)[0]
        assert lut[:, 255].tolist() == [255, 255, 255]
    # A file that carries other colours (BF stored green, GREEN magenta, as
    # a viewer colouring by order would): shown by the names.
    wrong = str(tmp_path / 'wrong.tiff')
    luts = [np.stack([np.zeros(256), np.arange(256), np.zeros(256)]).astype(np.uint8),
            np.stack([np.arange(256), np.zeros(256), np.arange(256)]).astype(np.uint8),
            np.stack([np.zeros(256), np.arange(256), np.arange(256)]).astype(np.uint8)]
    tifffile.imwrite(wrong, np.stack(planes[:3]), imagej=True,
                     metadata={'axes': 'CYX', 'mode': 'composite', 'LUTs': luts,
                               'Labels': ['BF', 'GREEN', 'C3']})
    pic = dv.open_path(wrong).picture
    assert pic.channels == ['BF', 'GREEN', 'C3']
    shown = {c: pic.tints.get(c) or dv.tint_of(c) for c in pic.channels}
    assert shown['BF'] == grey and shown['GREEN'] == green
    assert shown['C3'] == (0.0, 1.0, 1.0)          # a name it does not know: the file's


def test_a_composite_through_tables_gives_the_same_numbers():
    """``composite`` looks up each grey's share of red, green and blue
    (owner, 2026-12-23: playing "not very responsive"): the same 8-bit
    numbers as multiplying every pixel."""
    import well_file
    rng = np.random.default_rng(7)
    planes = {c: rng.integers(0, 4096, (60, 90)).astype(np.uint16) for c in ('BF', 'DF', 'GREEN')}
    ranges = {'BF': (300.0, 3800.0), 'DF': (100.0, 2000.0), 'GREEN': (50.0, 900.0)}
    for gamma in (1.0, 1.8):
        got = dv.composite(planes, ranges, gamma=gamma)
        tint = {c: tuple(dv.tint_of(c)) for c in planes}
        w = well_file.composite_weights(list(planes), tint, well_file.TRANSMITTED_SHARE)
        out = np.zeros((60, 90, 3), np.float32)
        for c, img in planes.items():
            g = dv.to_8bit(img, *ranges[c], gamma).astype(np.float32) * (w[c] / 255.0)
            for k in range(3):
                if tint[c][k]:
                    out[..., k] += g * float(tint[c][k])
        want = (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        assert np.abs(got.astype(int) - want.astype(int)).max() <= 1
        assert (got == want).mean() > 0.999


def test_playing_reuses_the_levelling_of_the_tiles(tmp_path):
    """``well_mosaic(reuse_levels=True)``: the tiles' levelling solved once
    for a well, colour and size, then used again (a played frame in a
    fraction of the time); without it every frame is solved afresh."""
    import seamless
    folder = make_run(tmp_path / 'protocol_20261211_120000', 'position', timepoints=3)
    cat = dv.open_folder(folder)
    calls = []
    real = seamless.solve

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)
    seamless.solve, keep = counting, seamless.solve
    try:
        kw = dict(method='seamless', anchor=(0, None))
        a = dv.well_mosaic(cat, 'B2', 'BF', 1, **kw, reuse_levels=True)
        dv.well_mosaic(cat, 'B2', 'BF', 2, **kw, reuse_levels=True)
        assert len(calls) == 1                          # solved once, then used again
        dv.well_mosaic(cat, 'B2', 'BF', 2, **kw)
        assert len(calls) == 2                          # not playing: solved afresh
        b = dv.well_mosaic(cat, 'B2', 'BF', 1, **kw, reuse_levels=True)
        assert np.array_equal(a.image, b.image)
    finally:
        seamless.solve = keep
