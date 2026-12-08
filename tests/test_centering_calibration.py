"""The checks a pixel-to-stage calibration must pass before double-click
centering or the plate map uses it (acquisition.calibration_problem), and
the direction check of a measured move (shift_direction_agrees)."""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import acquisition as acq  # noqa: E402

# The calibration that sent the stage 10 mm on 2026-12-08 (4x objective,
# 1.88 um/px): X and Y 169 degrees apart in the image, and mirrored.
BAD = [[-0.4457739614070731, 0.42147797732596975],
       [-0.09959986524376907, 0.1844904642596669]]


def good(um_per_px=1.8828, angle_deg=0.0, handed=1):
    s = 1.0 / um_per_px
    a = math.radians(angle_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (-s * R @ np.diag([1.0, float(handed)])).tolist()


def test_the_calibration_of_the_runaway_move_is_refused():
    why = acq.calibration_problem(BAD, 1.8828)
    assert why and 'right angles' in why


def test_a_calibration_like_the_ones_that_worked_is_used():
    assert acq.calibration_problem(good(), 1.8828) is None
    assert acq.calibration_problem(good(angle_deg=8.0), 1.8828, handed=1) is None
    # 10x, as measured on 2026-11-27 (0.75 um/px, image opposite the stage)
    assert acq.calibration_problem([[-1.333, 0.0], [0.0, -1.333]], 0.75) is None


def test_skew_unequal_axes_scale_and_mirror():
    A = np.array(good())
    skew = A.copy()
    skew[:, 1] = np.array([[math.cos(0.5), -math.sin(0.5)],
                           [math.sin(0.5), math.cos(0.5)]]) @ skew[:, 1]
    assert 'right angles' in acq.calibration_problem(skew, 1.8828)
    uneq = A.copy()
    uneq[:, 1] *= 1.5
    assert 'equally' in acq.calibration_problem(uneq, 1.8828)
    assert 'objective' in acq.calibration_problem(good(0.75), 1.8828)
    assert 'mirrored' in acq.calibration_problem(good(handed=-1), 1.8828,
                                                handed=1)
    assert acq.calibration_problem(good(handed=-1), 1.8828) is None
    assert acq.calibration_problem([[0, 0], [0, 0]]) is not None
    assert acq.calibration_problem([[float('nan'), 0], [0, 1]]) is not None


def test_a_move_in_another_direction_is_not_a_scale():
    # 2026-12-08 17:13:56: planned (-620, -655) px, the image moved (-672, +87).
    assert not acq.shift_direction_agrees((-620, -655), (-672, 87))
    assert acq.shift_direction_agrees((-388, -279), (-388, -279))
    assert acq.shift_direction_agrees((100, 0), (60, 20))       # 18 degrees
    assert not acq.shift_direction_agrees((100, 0), (0, 0))
