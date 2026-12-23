"""Transmitted light in fluorescence, taken out against brightfield
(owner's wish, 2026-12-23), and brightfield as the guide to the meniscus'
core in the other transmitted channels: ``bleed.py``,
``data_viewer.tile_fix(bleed=, guide=)``."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bleed  # noqa: E402
import even_out  # noqa: E402


def _pair(seed=0, a=0.06):
    """A brightfield field (a bright core, a bowl, a dark clump) and the
    fluorescence field of the same place: a share of it, an offset, noise,
    and a clump that fluoresces."""
    rng = np.random.default_rng(seed)
    h = w = 380
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(xx - 120, yy - 190)
    bf = 1800.0 * (0.35 + 0.65 / (1 + np.exp((r - 190) / 20))) * (1 + 0.8 * np.exp(-(r / 35) ** 2))
    clump = np.hypot(xx - 250, yy - 150) < 30
    bf[clump] *= 0.3
    bf = bf + rng.normal(0, 10, bf.shape)
    signal = np.where(clump, 600.0, 0.0)
    fl = a * bf + 140.0 + signal + rng.normal(0, 6, bf.shape)
    return (np.clip(fl, 1, 65535).astype(np.uint16), np.clip(bf, 1, 4095).astype(np.uint16),
            clump, signal)


def test_the_brightfield_in_a_fluorescence_field_is_found_and_subtracted():
    fl, bf, clump, signal = _pair()
    m = bleed.measure(fl, bf, top=4095)
    assert m.a == pytest.approx(0.06, abs=0.006) and m.explained > 0.9
    assert 'taken out against brightfield' in m.words
    out, m2 = bleed.remove(fl, bf, top=4095)
    assert out.dtype == fl.dtype and m2.a == m.a
    bg = ~clump
    assert fl[bg].astype(np.float32).std() > 25           # the core and bowl were in it
    assert out[bg].astype(np.float32).std() < 9            # ... and are gone: noise is left
    # The level is kept, and what fluoresces is all still there.
    assert abs(float(np.median(out[bg])) - float(np.median(fl[bg]))) < 15
    gain = float(np.median(out[clump])) - float(np.median(out[bg]))
    assert gain == pytest.approx(600.0 + 0.06 * 0.7 * float(np.median(bf[bg])), rel=0.25)
    assert gain >= 590


def test_it_is_declined_when_brightfield_does_not_explain_the_background():
    rng = np.random.default_rng(1)
    fl, bf, _clump, _s = _pair()
    other = rng.normal(300, 25, fl.shape)
    other = np.clip(other + 80 * np.sin(np.arange(fl.shape[1]) / 20.0)[None, :], 1, None).astype(np.uint16)
    out, m = bleed.remove(other, bf, top=4095)
    assert m.a is None and out is other and 'not taken out' in m.words
    # Another size, or nothing to compare: declined, never an error.
    assert bleed.measure(fl, bf[:100, :100]).a is None
    assert bleed.measure(np.zeros((300, 300), np.uint16), bf[:300, :300]).a is None
    # A saturated brightfield field is not compared where it is saturated.
    sat = bf.copy()
    sat[:, :190] = 4095
    m3 = bleed.measure(fl, sat, top=4095)
    assert m3.a is None or abs(m3.a - 0.06) < 0.02


def test_a_fluorescence_tile_is_corrected_against_its_brightfield_tile(tmp_path, monkeypatch):
    pytest.importorskip('tifffile')
    import data_viewer as dv
    from tests.test_data_viewer_process import run_and_cat
    folder, cat = run_and_cat(tmp_path, timepoints=1, planes=1)
    assert dv.bleed_colour(cat, 'GREEN') == 'BF'
    assert dv.bleed_colour(cat, 'BF') is None and dv.bleed_colour(cat, 'DF') is None
    fl, bf, clump, _s = _pair()
    fix = dv.tile_fix(None, None, None, None, 'BF')
    assert fix.wants_colour == 'BF' and 'against its BF image' in fix.words
    out = fix(fl, other=bf)
    assert out[~clump].astype(np.float32).std() < fl[~clump].astype(np.float32).std() / 2
    assert fix(fl) is fl                                   # no brightfield image: as taken
    # The tile's brightfield of the same time and plane is what is handed over.
    p = next(iter(cat.groups['B2'].positions.values()))
    seen = []
    monkeypatch.setattr(dv, 'read_plane', lambda q, c, t, z, lvl: seen.append((c, t, z, lvl)) or bf)
    got = []

    def fn(img, other=None):
        got.append(other)
        return img
    fn.wants_colour = 'BF'
    dv._fix_tile(fn, fl, cat, p, 0, None, 2)
    assert seen == [('BF', 0, None, 2)] and got[0] is bf
    fixes = dv.run_fixes(cat, ['BF', 'GREEN'], dv.Selection(), None, shading=False, bleed=True)
    assert fixes['BF'] is None and fixes['GREEN'].wants_colour == 'BF'
    assert dv.run_fixes(cat, ['GREEN'], dv.Selection(), None, shading=False)['GREEN'] is None


def test_the_meniscus_core_of_another_channel_is_located_in_brightfield():
    """Owner's idea, 2026-12-23: "use the brightfield image as a template".
    The meniscus' axis is one point for every channel; phase contrast's own
    picture gave it 40 px off, and a ring was left beside the specimen."""
    import data_viewer as dv
    h = w = 400
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    well, R, core = (30.0, 200.0), 360.0, (62.0, 200.0)
    r = np.hypot(xx - core[0], yy - core[1])
    bf = (1500 * (1 + 0.9 * np.exp(-(r / 30.0) ** 2))).astype(np.uint16)
    # Phase contrast: a faint core, and a brighter blob of specimen beside it.
    pc = 1000 * (1 + 0.15 * np.exp(-(r / 30.0) ** 2)) \
        + 400 * np.exp(-(np.hypot(xx - 78, yy - 222) / 12.0) ** 2)
    pc = pc.astype(np.uint16)
    near = even_out.spot_place(well, pc.shape)
    own = even_out.well_field(pc, well, R, near, 'divide')
    led = even_out.well_field(pc, well, R, near, 'divide', guide=bf)
    assert np.hypot(led.centre[0] - core[0], led.centre[1] - core[1]) < 4
    assert np.hypot(own.centre[0] - core[0], own.centre[1] - core[1]) > 10
    fix = dv.tile_fix(None, None, None, 'divide', None, 'BF')
    assert fix.wants_colour == 'BF' and 'located in the BF image' in fix.words
    assert dv.tile_fix(None, None, None, 'divide').wants_colour is None


def test_what_the_wells_share_is_measured_when_asked_and_laid_on_each_tile(tmp_path, monkeypatch):
    """``dv.Shared``: measured at every ``SHARED_EVERY``-th timepoint the
    first time a tile asks, interpolated between, laid on the tile by its
    well's centre; ``run_fixes(shared=)`` attaches it for round wells."""
    pytest.importorskip('tifffile')
    import data_viewer as dv
    from tests.test_data_viewer_process import run_and_cat
    folder, cat = run_and_cat(tmp_path, timepoints=3, planes=1)
    assert dv.shared_mode('BF')[0] == 'divide' and dv.shared_mode('GREEN')[0] == 'subtract'
    assert dv.shared_mode('DF') == ('subtract', even_out.SHARED_SMOOTH['darkfield'])
    assert dv.shared_mode('BF+DF') is None
    # Not round wells: nothing is attached.
    monkeypatch.setattr(dv, 'wells_are_round', lambda cat, groups=None: False)
    plain = dv.run_fixes(cat, ['BF'], dv.Selection(), None, shading=False, shared=True)
    assert plain['BF'] is None
    monkeypatch.setattr(dv, 'wells_are_round', lambda cat, groups=None: True)
    fixes = dv.run_fixes(cat, ['BF', 'GREEN'], dv.Selection(), None, shading=False, shared=True)
    sh = fixes['BF'].shared
    assert isinstance(sh, dv.Shared) and sh.mode == 'divide' and fixes['GREEN'].shared.mode == 'subtract'
    # Between two measurements it is interpolated, and shifted onto the tile's own well.
    p = next(iter(cat.groups['B2'].positions.values()))
    a = np.full((40, 60), 1.0, np.float32)
    a[10:20, 10:20] = 1.2
    sh.every, sh.t_last = 4, 8
    sh.knots = {0: {p.site: (a, (30.0, 20.0), 9)}, 4: {p.site: (a + 0.1, (30.0, 20.0), 9)}}
    got = sh.at(p, 1, (40, 60), ((30.0, 20.0), 25.0))
    assert got[15, 15] == pytest.approx(1.2 + 0.025, abs=1e-4) and got[30, 50] == pytest.approx(1.025, abs=1e-4)
    moved = sh.at(p, 0, (40, 60), ((35.0, 20.0), 25.0))            # the well lies 5 px further right
    assert moved[15, 20] == pytest.approx(1.2, abs=1e-4) and moved[15, 11] == pytest.approx(1.0, abs=1e-4)
    big = sh.at(p, 0, (80, 120), ((60.0, 40.0), 50.0))             # a tile twice the size
    assert big.shape == (80, 120) and big[30, 30] == pytest.approx(1.2, abs=1e-3)
    assert 'median of 9 wells' in sh.words() and 'timepoints 1, 5' in sh.words()
    # The tile's correction divides it out as its last step.
    img = np.full((40, 60), 1200, np.uint16)
    out = fixes['BF'](img, shared=a)
    assert out[15, 15] == 1000 and out[30, 50] == 1200
    # A place it could not be measured for: the tile as it is.
    sh.knots = {0: {}, 4: {}}
    assert sh.at(p, 1, (40, 60), ((30.0, 20.0), 25.0)) is None
    assert 'could not be measured' in sh.words()
