"""Regions of interest (roi.py): the rectangle around what was drawn, the
cut of a frame, the lines the camera has to read; and reading lines that
are not in the middle (ScopeHW.set_frame_rows)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import roi  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_frame_lines import Camera, hw_with  # noqa: E402


def frame(w=1900, h=1900):
    return (np.arange(h)[:, None] * 10000 + np.arange(w)[None, :]).astype(np.int64)


def test_a_rectangle_is_cut_out_as_drawn():
    r = roi.make('rectangle', [(0.75, 0.5), (0.25, 0.25)])   # any two corners
    assert roi.bounds(r) == (0.25, 0.25, 0.75, 0.5)
    cut = roi.crop(frame(), r)
    assert cut.shape == (475, 950)
    assert cut[0, 0] == 475 * 10000 + 475


def test_other_shapes_are_cut_to_the_rectangle_around_them():
    tri = roi.make('polygon', [(0.1, 0.9), (0.5, 0.2), (0.8, 0.6)])
    assert roi.bounds(tri) == (0.1, 0.2, 0.8, 0.9)
    assert roi.crop(frame(1000, 1000), tri).shape == (700, 700)
    circle = roi.make('circle', [(0.4, 0.4), (0.6, 0.6)])
    line = roi.outline(circle)
    assert line[0] == line[-1] or np.allclose(line[0], line[-1])
    assert max(p[0] for p in line) == 0.6
    assert roi.outline(tri)[-1] == tri['points'][0]


def test_what_is_not_a_region():
    assert roi.make('rectangle', [(0.2, 0.2), (0.2, 0.8)]) is None    # no area
    assert roi.make('freehand', [(0.2, 0.2), (0.3, 0.3)]) is None
    assert roi.make('star', [(0, 0), (1, 1)]) is None
    assert roi.bounds(roi.make('rectangle', [(-1, -1), (2, 2)])) == (0, 0, 1, 1)


def test_a_region_is_the_same_part_of_a_binned_frame():
    r = roi.make('ellipse', [(0.25, 0.5), (0.5, 1.0)])
    assert roi.crop(frame(1900, 1900), r).shape == (950, 475)
    assert roi.crop(frame(950, 950), r).shape == (475, 238)


def test_a_tiny_region_is_widened():
    r = roi.make('rectangle', [(0.5, 0.5), (0.501, 0.501)])
    x0, y0, x1, y1 = roi.pixels(r, 1900, 1900)
    assert (x1 - x0, y1 - y0) == (roi.MIN_PX, roi.MIN_PX)
    r = roi.make('rectangle', [(0.999, 0.999), (1.0, 1.0)])
    assert roi.pixels(r, 1900, 1900) == (1884, 1884, 1900, 1900)


def test_the_cut_of_a_frame_of_which_the_camera_read_some_lines_only():
    r = roi.make('rectangle', [(0.25, 0.30), (0.75, 0.40)])
    full = frame()
    want = roi.crop(full, r)
    y0, n = roi.camera_rows(r, 1900)
    assert (y0, n) == (570, 190)
    # The camera read a little more than was asked for (its steps).
    top, lines = 568, 196
    part = full[top:top + lines]
    got = roi.crop(part, r, (top / 1900, (top + lines) / 1900))
    assert np.array_equal(got, want)


def test_the_camera_reads_lines_that_are_not_in_the_middle_and_goes_back():
    cam = Camera()
    hw = hw_with(cam)
    assert hw.frame_rows() == (130, 1900)
    # Lines 571..761 of the frame: sensor line 701 on. Steps of 2.
    assert hw.set_frame_rows(130 + 571, 191) == (700, 192)
    assert cam.active.grabbing
    assert hw.set_frame_rows(130, 1900) == (130, 1900)
    assert cam.active.v == {'Height': 1900, 'OffsetY': 130}


def test_lines_at_the_edge_of_the_sensor():
    hw = hw_with(Camera())
    assert hw.set_frame_rows(2100, 200) == (1960, 200)
    assert hw.set_frame_rows(0, 5000) == (0, 2160)


def test_a_camera_without_lines_says_so_and_keeps_running():
    class Mock:
        active = True
    assert hw_with(Mock()).set_frame_rows(10, 10) is None
    assert hw_with(Mock()).frame_rows() is None


def test_in_words():
    r = roi.make('rectangle', [(0.0, 0.0), (0.5, 0.25)])
    assert roi.describe(r, 1900, 1900) == 'rectangle, 950 x 475 px of 1900 x 1900'
    assert roi.describe(None) == 'no region'


class Rate:
    """A camera as the one on the microscope: with very few lines it gives
    the frame rate of the full frame."""

    def __init__(self, cam):
        self.cam = cam

    def GetValue(self):
        h = self.cam.v['Height']
        return 37.68 if h < 60 else min(184.23, 70000.0 / h)


def test_too_few_lines_are_slower_so_more_are_read_around_them():
    cam = Camera()
    cam.active.ResultingFrameRate = Rate(cam.active)
    hw = hw_with(cam)
    top, lines, fps = hw.set_frame_rows_fastest(130 + 900, 20, (130, 1900))
    assert lines == 64 and fps == 184.23
    assert top <= 1030 and top + lines >= 1050      # holds what was asked for
    # Enough lines already: as asked.
    assert hw.set_frame_rows_fastest(130 + 800, 178, (130, 1900)) == \
        (930, 178, 184.23)
    # At the edge of the frame the taller window stays inside it.
    top, lines, _ = hw.set_frame_rows_fastest(130, 20, (130, 1900))
    assert (top, lines) == (130, 64)
    top, lines, _ = hw.set_frame_rows_fastest(130 + 1880, 20, (130, 1900))
    assert (top, lines) == (130 + 1900 - 64, 64)


def test_a_camera_that_does_not_say_its_rate_reads_the_lines_asked_for():
    hw = hw_with(Camera())
    assert hw.set_frame_rows_fastest(130 + 900, 20, (130, 1900)) == \
        (1030, 20, None)


def test_mask_is_the_shape_inside_its_rectangle():
    import numpy as np
    ell = roi.make('ellipse', [(0.2, 0.2), (0.6, 0.6)])
    m = roi.mask(ell, 200, 200)
    assert m.shape == (200, 200) and m.dtype == np.bool_
    assert abs(m.mean() - np.pi / 4) < 0.02
    assert m[100, 100] and not m[0, 0]
    tri = roi.make('polygon', [(0, 0), (1, 0), (0, 1)])
    assert abs(roi.mask(tri, 100, 100).mean() - 0.5) < 0.03
    rect = roi.make('rectangle', [(0.1, 0.1), (0.3, 0.2)])
    assert roi.mask(rect, 10, 30).all()
