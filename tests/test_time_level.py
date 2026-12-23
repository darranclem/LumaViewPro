"""Brightness steadied through the timepoints (owner's wish, 2026-12-23:
"normalise the intensity per channel through the timepoints so there is no
flicker"): ``time_level`` (pure) and ``data_viewer.process_run(steady=)``."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time_level  # noqa: E402


def test_jumps_between_timepoints_go_and_what_really_changes_stays():
    rng = np.random.default_rng(0)
    n = 60
    real = 2000.0 * (1.0 - 0.004 * np.arange(n))        # the culture darkens slowly
    real[35:] *= 0.8                                    # the medium is changed: a step that stays
    flicker = 1.0 + rng.normal(0, 0.01, n)
    flicker[20] = 1.06                                  # one bad timepoint
    seen = real * flicker
    f = time_level.factors(seen)
    out = seen * f
    # The flicker is gone ...
    # (against what really happened, which itself falls by 0.4 % a timepoint)
    before, after = time_level.steps(seen / real), time_level.steps(out / real)
    quiet = np.r_[0:33, 37:n - 1]                       # (not across the real step)
    assert np.median(before[quiet]) > 0.005
    assert np.median(after[quiet]) < 0.003 and after[quiet].max() < 0.012
    # ... the slow change and the step are still there, where they were.
    assert abs(out[5] / out[30] - real[5] / real[30]) < 0.02
    assert 0.76 < out[40] / out[30] < 0.84
    assert np.abs(out / real - 1.0).max() < 0.03
    s = time_level.summary(seen, f)
    assert s['typical_after_pct'] < s['typical_before_pct']
    assert 'steadied through 60 timepoints' in time_level.words(s)


def test_a_timepoint_far_from_the_trend_is_not_a_flicker():
    seen = np.full(20, 1000.0)
    seen[10] = 400.0                                    # (the light failed, or the dish was moved)
    f = time_level.factors(seen)
    assert f[10] == pytest.approx(1.0 + time_level.LIMIT)      # brought no further
    assert np.allclose(np.delete(f, 10), 1.0)
    s = time_level.summary(seen, f)
    assert s['at_limit'] == 1 and 'not a flicker' in time_level.words(s)


def test_too_few_timepoints_or_no_level_are_left_alone():
    assert np.allclose(time_level.factors([1000, 1100, 900]), 1.0)
    assert 'not steadied' in time_level.words(time_level.summary([1000, 1100, 900]))
    seen = [1000, float('nan'), 1010, 0, 990, 1005, 1000, 995]
    f = time_level.factors(seen)
    assert f[1] == 1.0 and f[3] == 1.0 and np.all(np.isfinite(f))
    assert time_level.factors([]).size == 0


def test_a_processed_run_is_steadied_and_says_so(tmp_path, monkeypatch):
    """Every well's stitched pictures lie on the trend of their levels: the
    flicker put into the data is gone from the files, the factors and the
    levels are recorded, the composites are made from the steadied
    pictures, and carrying on does not steady a picture twice."""
    pytest.importorskip('tifffile')
    import tifffile
    import data_viewer as dv
    from tests.test_data_viewer_process import run_and_cat
    folder, cat = run_and_cat(tmp_path, timepoints=12, planes=1)
    wobble = [1.0, 1.02, 0.98, 1.02, 0.98, 1.02, 0.98, 1.02, 0.98, 1.02, 0.98, 1.0]
    real = dv.read_plane

    def flickering(p, colour, t=0, z=None, level=0):
        a = real(p, colour, t, z, level)
        return np.clip(a.astype(np.float32) * wobble[int(t)], 0, 65535).astype(a.dtype)
    monkeypatch.setattr(dv, 'read_plane', flickering)

    def levels(out, well, colour):
        doc = json.load(open(os.path.join(out, dv.PROCESSED_FILE), encoding='utf-8'))
        vals = []
        for r in sorted((r for r in doc['files'] if r['well'] == well),
                        key=lambda r: r['timepoint']):
            with tifffile.TiffFile(os.path.join(out, *r['file'].split('/'))) as tf:
                a = tf.pages[r['colours'].index(colour)].asarray()
            vals.append(dv.plane_level(a, dv.well_inner(cat, well)))
        return np.array(vals), doc

    plain = dv.process_run(cat, str(tmp_path / 'a'), shading=False, stamp='20261223_0900')
    was, _ = levels(plain, 'B2', 'BF')
    out = dv.process_run(cat, str(tmp_path / 'b'), shading=False, stamp='20261223_0901',
                         steady=True)
    now, doc = levels(out, 'B2', 'BF')

    def off_its_line(v):                    # (the test run itself brightens with time)
        k = np.arange(v.size)
        return np.abs(v / np.polyval(np.polyfit(k, v, 2), k) - 1.0).max()
    assert off_its_line(was) > 0.015                    # the flicker was in the files
    assert off_its_line(now) < 0.006                    # ... and is not any more
    rec = doc['levels']['B2']['BF']
    assert doc['steady_levels'] is True and rec['timepoints'] == list(range(1, 13))
    assert 'steadied through 12 timepoints' in rec['words']
    assert all(r.get('steadied') and 'steadied through the timepoints' in r['how']['BF']
               for r in doc['files'])
    assert max(abs(r['factors']['BF'] - 1.0) for r in doc['files']) > 0.01
    assert len(doc['composites']) == len(doc['files'])  # made from the steadied pictures
    # Carried on: nothing is multiplied a second time.
    again = dv.process_run(cat, out, shading=False, steady=True, carry_on=True)
    twice, _ = levels(again, 'B2', 'BF')
    assert np.allclose(twice, now)
    # A folder made without it is not carried on with it.
    with pytest.raises(ValueError):
        dv.process_run(cat, plain, shading=False, steady=True, carry_on=True)
