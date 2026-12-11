"""Live shading correction (live_shading.py): the gain map Quark's field
flattening gives, when it is measured again, and dividing it out; the
crosshair on the plate map (WellPlateMapWidget.crosshair_lines); and
removing a colour's stored reference (ShadingCorrector.clear)."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import live_shading  # noqa: E402

H = W = 600
yy, xx = np.mgrid[0:H, 0:W]
LIGHT = (1.0 + 0.6 * np.exp(-((xx - 250) ** 2 + (yy - 320) ** 2)
                            / (2 * 150.0 ** 2))).astype(np.float32)


def sample(seed=0):
    rng = np.random.default_rng(seed)
    cells = 1500 + 300 * (rng.random((H, W)) > 0.97)
    return np.clip(cells * LIGHT, 0, 65535).astype(np.uint16)


def ideal_flatten(img):
    """What a perfect flattening does: the light divided out."""
    small_light = LIGHT[::H // img.shape[0], ::W // img.shape[1]][:img.shape[0], :img.shape[1]]
    return np.clip(img / small_light, 0, 65535).astype(np.uint16), {}


def spread(img):
    f = img.astype(np.float64)
    q = [f[:200, :200].mean(), f[-200:, -200:].mean(), f[200:400, 150:350].mean()]
    return (max(q) - min(q)) / np.mean(q)


def test_the_light_is_divided_out_of_the_frames_after():
    lf = live_shading.LiveFlatField(flatten=ideal_flatten, background=False)
    assert lf.offer(sample(), 'BF', (0, 0, 100, 1000))
    later = sample(seed=3)                       # another frame, same light
    fixed = lf.apply(later, 'BF')
    assert fixed.dtype == later.dtype and fixed.shape == later.shape
    assert spread(later) > 0.3 and spread(fixed) < 0.03
    assert lf.apply(later, 'PC') is later        # nothing measured for PC


def test_measured_again_only_when_due():
    t = {'now': 0.0}
    lf = live_shading.LiveFlatField(flatten=ideal_flatten, background=False,
                                    clock=lambda: t['now'])
    assert lf.offer(sample(), 'BF', (0, 0, 100, 1000))
    assert not lf.offer(sample(), 'BF', (50, 50, 102, 1000))   # small moves
    assert lf.offer(sample(), 'BF', (300, 0, 100, 1000))       # 0.3 field
    assert lf.offer(sample(), 'BF', (300, 0, 120, 1000))       # focus
    t['now'] = live_shading.REFRESH_S + 1
    assert lf.offer(sample(), 'BF', (300, 0, 120, 1000))       # time
    assert lf.offer(sample(), 'PC', (300, 0, 120, 1000))       # colour


def test_a_failing_measurement_keeps_the_last_map():
    lf = live_shading.LiveFlatField(flatten=ideal_flatten, background=False)
    lf.offer(sample(), 'BF', (0, 0, 0, 1000))
    kept = lf.gains['BF']

    def broken(img):
        raise RuntimeError('no')
    lf.flatten = broken
    lf.offer(sample(), 'BF', (900, 0, 0, 1000))
    assert lf.gains['BF'] is kept and 'no' in lf.error


def test_with_quark_itself():
    quark_stitch = pytest.importorskip('quark_stitch')
    if not quark_stitch.available():
        pytest.skip(quark_stitch.why_unavailable())
    lf = live_shading.LiveFlatField(background=False)
    lf.offer(sample(), 'BF', (0, 0, 0, 1000))
    assert spread(lf.apply(sample(seed=5), 'BF')) < 0.5 * spread(sample(seed=5))


def test_the_crosshair_crosses_at_the_middle_of_the_field():
    pytest.importorskip('kivy')
    from plate_navigator import WellPlateMapWidget
    a = math.radians(20)
    c, s = math.cos(a), math.sin(a)
    pts = [(-100, 60), (100, 60), (100, -60), (-100, -60)]          # TL TR BR BL
    corners = [(300 + c * x - s * y, 200 + s * x + c * y) for x, y in pts]
    h, v, (cx, cy), side = WellPlateMapWidget.crosshair_lines(corners)
    assert (cx, cy) == pytest.approx((300, 200))
    assert side == pytest.approx(120)
    # the lines run along the field's own sides, through the middle
    assert (h[0] + h[2]) / 2 == pytest.approx(300) and (v[1] + v[3]) / 2 == pytest.approx(200)
    assert math.degrees(math.atan2(h[3] - h[1], h[2] - h[0])) == pytest.approx(20)


def test_removing_a_reference(tmp_path, monkeypatch):
    import acquisition as acq
    monkeypatch.setattr(acq, 'SHADING_DIR', str(tmp_path))
    sc = acq.ShadingCorrector()
    sc.set_measured('GREEN', np.ones((8, 8), np.float32) * 2, 'test')
    where = tmp_path / 'no lens'            # a folder per lens
    assert sc.has_reference('GREEN') and os.listdir(where)
    sc.clear('GREEN')
    assert not sc.has_reference('GREEN') and not os.listdir(where)
