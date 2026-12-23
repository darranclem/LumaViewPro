"""The artefact measures of a well's picture (``artefact_qc.py``; owner,
2026-12-23: "a satisfactory and quantitative processing pipeline")."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import artefact_qc as qc  # noqa: E402

CIRCLE = (450.0, 300.0, 280.0)


def _well(seed=0):
    rng = np.random.default_rng(seed)
    h, w = 600, 900
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(xx - CIRCLE[0], yy - CIRCLE[1])
    th = np.arctan2(yy - CIRCLE[1], xx - CIRCLE[0])
    flat = 2000.0 + rng.normal(0, 15, (h, w))
    return flat.astype(np.float32), r / CIRCLE[2], th, xx


def test_an_even_well_measures_as_even():
    flat, _r, _th, _xx = _well()
    m = qc.measure(flat, CIRCLE, seam_x=450)
    assert abs(m['level'] - 2000) < 5
    assert all(m[k] < 0.5 for k in qc.KEYS), m


def test_each_artefact_raises_its_own_measure():
    flat, r, th, xx = _well()
    even = qc.measure(flat, CIRCLE, seam_x=450)
    # The meniscus' bowl: bright in the middle, dark toward the wall.
    bowl = qc.measure(flat * (1.3 - 0.6 * r ** 2), CIRCLE, seam_x=450)
    assert bowl['radial'] > 10 and bowl['lopsided'] < 1 and bowl['petals'] < 1
    # A hot spot at the centre.
    spot = qc.measure(flat * (1 + 0.5 * np.exp(-(r / 0.08) ** 2)), CIRCLE, seam_x=450)
    assert spot['centre'] > 15 and spot['centre'] > 5 * even['centre'] + 5
    # One side brighter.
    tilt = qc.measure(flat * (1 + 0.1 * np.cos(th)), CIRCLE)
    assert tilt['lopsided'] > 5 and tilt['radial'] < 1 and 'seam' not in tilt
    # Petals: 34 a turn in the outer part.
    pet = qc.measure(flat * (1 + 0.1 * np.cos(34 * th) * (r > 0.4)), CIRCLE)
    assert 7 < pet['petals'] < 12 and pet['radial'] < 1
    assert qc.measure(flat * (1 + 0.1 * np.cos(8 * th)), CIRCLE)['petals'] < 1    # not that spacing
    # A step where two tiles meet.
    step = qc.measure(flat * np.where(xx < 450, 1.0, 1.06), CIRCLE, seam_x=450)
    assert step['seam'] == pytest.approx(5.7, abs=0.6) and even['seam'] < 0.5


def test_the_specimen_does_not_count_as_an_artefact():
    """Medians of the cells: a specimen that covers part of each is not seen."""
    flat, r, th, xx = _well()
    yy = np.mgrid[0:600, 0:900][0]
    speck = flat.copy()
    speck[(xx.astype(int) % 23 < 5) & (yy % 19 < 5)] = 300.0       # a fifth of every cell dark
    m = qc.measure(speck, CIRCLE, seam_x=450)
    assert m['radial'] < 1 and m['lopsided'] < 1 and m['centre'] < 1.5 and m['patchy'] < 1.5


def test_what_cannot_be_measured_gives_nothing_and_many_are_summed_up():
    flat, _r, _th, _xx = _well()
    assert qc.measure(np.zeros((300, 300), np.uint16), (150, 150, 120)) is None
    assert qc.measure(flat, None) is None
    assert qc.measure(flat, (450, 300, float('nan'))) is None
    assert qc.measure(flat, (5000, 5000, 280)) is None              # the well is not in it
    big = np.kron(flat, np.ones((3, 3), np.float32))                # larger pictures: the same
    a, b = qc.measure(flat, CIRCLE), qc.measure(big, tuple(3 * v for v in CIRCLE))
    assert abs(a['level'] - b['level']) < 5 and b['radial'] < 0.5
    s = qc.summary([{'radial': 1.0, 'centre': 2.0}, None, {'radial': 3.0, 'centre': 2.0},
                    {'radial': 2.0, 'centre': 8.0}])
    assert s['pictures'] == 3 and s['radial']['median'] == 2.0 and s['centre']['p90'] > 6
    assert 'seam' not in s and qc.summary([]) == {'pictures': 0}
