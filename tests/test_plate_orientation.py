"""Which way round the plate lies on the Lumascope's stage (A1 at the far
corner), a calibration made the wrong way round turned by 180 degrees, and
whether the camera view has to be drawn turned to agree with the plate map."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import acquisition as acq  # noqa: E402
import labware_defs  # noqa: E402


def plate96():
    lib = labware_defs.LabwareLibrary() if hasattr(labware_defs, 'LabwareLibrary') else None
    if lib is not None and lib.get('96-well plate') is not None:
        return lib.get('96-well plate')
    return labware_defs.LabwareDef(name='96', rows=8, cols=12, spacing_x_mm=9.0,
                                   spacing_y_mm=9.0, well_size_x_mm=6.4,
                                   well_size_y_mm=6.4, shape='round')


def test_the_stage_runs_against_the_plate():
    # As the stock software: stage +X toward column 1, +Y toward row A.
    assert acq.STAGE_AXES == (-1.0, -1.0)


def test_the_calibration_of_2026_12_15_is_turned():
    # Marked with the guide at the wrong corner: "A1" at stage (9.1, 7.4) mm,
    # "A12" toward +X, "H1" toward +Y. Those wells are H12, H1 and A12.
    lw = plate96()
    pc = acq.PlateCalibration(lw)
    pc.a1_center_stage_um = (9118.0, 7404.6)
    pc.matrix = [[1000.96, 1.60], [-1.41, 1000.85]]
    assert pc.backwards()
    old_a1 = pc.plate_mm_to_stage_um(lw.a1_offset_x_mm, lw.a1_offset_y_mm)
    old_h12 = pc.plate_mm_to_stage_um(lw.a1_offset_x_mm + 11 * lw.spacing_x_mm,
                                      lw.a1_offset_y_mm + 7 * lw.spacing_y_mm)
    old_a12 = pc.plate_mm_to_stage_um(lw.a1_offset_x_mm + 11 * lw.spacing_x_mm,
                                      lw.a1_offset_y_mm)
    pc.turn_180()
    assert not pc.backwards()
    new = lambda col, row: pc.plate_mm_to_stage_um(
        lw.a1_offset_x_mm + col * lw.spacing_x_mm,
        lw.a1_offset_y_mm + row * lw.spacing_y_mm)
    assert new(0, 0) == pytest.approx(old_h12)       # A1 is where "H12" was
    assert new(11, 7) == pytest.approx(old_a1)       # H12 where "A1" was
    assert new(0, 7) == pytest.approx(old_a12)       # H1 where "A12" was
    # A1 at the far corner of the stage, the stage running against the plate
    assert new(0, 0)[0] > 100000 and new(0, 0)[1] > 60000
    # and back again
    back = pc.stage_um_to_plate_mm(*new(3, 2))
    assert back == pytest.approx((lw.a1_offset_x_mm + 3 * lw.spacing_x_mm,
                                  lw.a1_offset_y_mm + 2 * lw.spacing_y_mm))


def test_a_calibration_the_right_way_round_is_left():
    pc = acq.PlateCalibration(plate96())
    pc.a1_center_stage_um = (108000.0, 70000.0)
    pc.matrix = [[-1000.0, 0.0], [0.0, -1000.0]]
    assert not pc.backwards()


def test_when_the_camera_view_is_drawn_turned():
    # Lumascope: the picture moves against the stage, the stage against the
    # plate: going right on the plate the view pans LEFT in the picture.
    assert acq.view_turned(acq.IMAGE_AXES, acq.STAGE_AXES)
    # (what the app believed before: it then looked the same way round)
    assert not acq.view_turned((-1.0, -1.0), (1.0, 1.0))
    assert not acq.view_turned((1.0, 1.0), (-1.0, -1.0))
    assert not acq.view_turned((-1.0, 1.0), (-1.0, -1.0))   # a mirror: not a turn
