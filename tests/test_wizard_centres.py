"""Plate orientation without a calibration (A1 where the stage puts it) and
the wells' centre points of the experiment wizard (owner's wishes,
2026-12-11)."""

from __future__ import annotations

import os

os.environ.setdefault('KIVY_NO_ARGS', '1')

import pytest

import labware_defs
import lumaviewpro as lvp
from experiment_wizard import ExperimentWizardMixin as W

App = lvp.LumaViewProApp


class Surface:
    drift_um = 0.0

    def z_at(self, x, y):
        return None


class Fake:
    """Just enough of the app for the plate geometry and centre points."""

    _default_a1_stage = App._default_a1_stage
    plate_rel_to_stage = App.plate_rel_to_stage
    stage_to_plate_rel = App.stage_to_plate_rel
    well_size_mm = App.well_size_mm
    CENTRED_MODES = W.CENTRED_MODES
    _well_centre = W._well_centre
    _well_index = W._well_index
    _shift_well = W._shift_well
    well_centre_set = W.well_centre_set
    wiz_centres_reset = W.wiz_centres_reset
    _wiz_site_z = W._wiz_site_z

    def __init__(self, sx=-1.0, sy=-1.0, well='B2'):
        self.current_labware = labware_defs.builtin_labware()['24-well plate']
        self.plate_cal = None
        self.a1_stage_um = None
        self.plate_sign_x, self.plate_sign_y = sx, sy
        self.well_centres = {}
        self.wiz_sampling = 'tiles'
        self.protocol_positions = []
        self.surface = Surface()
        self.stage_z_um = 3500.0
        self.status = ''
        self.root = None
        self._well = well

    # the app's own, stubbed
    def _edit_target_well(self, x, y):
        return True, self._well

    def _refresh_positions(self):
        pass

    def _persist(self):
        pass

    def _wiz_refresh_info(self):
        pass

    def well_centres_refresh(self):
        pass

    def _set_status(self, msg):
        self.status = msg


@pytest.mark.parametrize('sx,sy', [(-1, -1), (1, 1), (-1, 1), (1, -1)])
def test_plate_centre_lies_at_stage_centre_whatever_the_signs(sx, sy):
    """The plate is centred on the stage for every direction of its axes:
    with inverted axes A1 was put on the far side, which drew the plate
    turned by 180 degrees (A1 shown where D6 is)."""
    app = Fake(sx, sy)
    lw = app.current_labware
    centre = app.plate_rel_to_stage(lw.plate_length_mm / 2 - lw.a1_offset_x_mm,
                                    lw.plate_width_mm / 2 - lw.a1_offset_y_mm)
    assert centre == pytest.approx((60000.0, 40000.0))


def test_a1_on_the_side_the_stage_axis_points_to():
    lw = Fake().current_labware
    inverted = Fake(-1, -1)._default_a1_stage()
    upright = Fake(1, 1)._default_a1_stage()
    # Plate x grows as stage x falls (stock LVP): A1, at small plate x,
    # is at large stage x.
    assert inverted[0] > 60000 > upright[0]
    assert inverted[1] > 40000 > upright[1]
    assert inverted[0] - upright[0] == pytest.approx(
        2 * (lw.plate_length_mm / 2 - lw.a1_offset_x_mm) * 1000)


def test_stage_and_plate_round_trip():
    app = Fake(-1, -1)
    for rel in [(0.0, 0.0), (19.3, 0.0), (96.5, 57.9)]:
        st = app.plate_rel_to_stage(*rel)
        assert app.stage_to_plate_rel(*st) == pytest.approx(rel)


def _b2_tiles(app):
    lw = app.current_labware
    out = []
    for i, (dx, dy) in enumerate([(-1.0, -1.0), (1.0, -1.0), (0.0, 1.0)]):
        x, y = app.plate_rel_to_stage(lw.spacing_x_mm + dx,
                                      lw.spacing_y_mm + dy)
        out.append({'name': f'B2_T{i}', 'well': 'B2',
                    'x_um': x, 'y_um': y, 'z_um': 3500.0})
    x, y = app.plate_rel_to_stage(0.0, 0.0)
    out.append({'name': 'A1_T0', 'well': 'A1', 'x_um': x, 'y_um': y,
                'z_um': 3500.0})
    return out


def test_centre_point_moves_that_wells_tiles_and_keeps_its_name():
    app = Fake(-1, -1)
    app.protocol_positions = _b2_tiles(app)
    before = [dict(p) for p in app.protocol_positions]
    lw = app.current_labware
    x, y = app.plate_rel_to_stage(lw.spacing_x_mm + 0.8,
                                  lw.spacing_y_mm + 0.5)
    app.well_centre_set(x, y)
    assert app.well_centres['B2'] == pytest.approx([0.8, 0.5])
    for b, a in zip(before, app.protocol_positions):
        assert a['well'] == b['well'] and a['name'] == b['name']
        if b['well'] == 'B2':
            rel_b = app.stage_to_plate_rel(b['x_um'], b['y_um'])
            rel_a = app.stage_to_plate_rel(a['x_um'], a['y_um'])
            assert (rel_a[0] - rel_b[0], rel_a[1] - rel_b[1]) == \
                pytest.approx((0.8, 0.5))
        else:
            assert (a['x_um'], a['y_um']) == (b['x_um'], b['y_um'])

    # Set again elsewhere: moved by the difference only, not twice.
    x, y = app.plate_rel_to_stage(lw.spacing_x_mm - 1.0, lw.spacing_y_mm)
    app.well_centre_set(x, y)
    rel = app.stage_to_plate_rel(app.protocol_positions[2]['x_um'],
                                 app.protocol_positions[2]['y_um'])
    assert rel == pytest.approx((lw.spacing_x_mm - 1.0, lw.spacing_y_mm + 1.0))

    app.wiz_centres_reset()
    assert app.well_centres == {}
    for b, a in zip(before, app.protocol_positions):
        assert (a['x_um'], a['y_um']) == pytest.approx((b['x_um'], b['y_um']))


def test_random_fields_are_not_moved_by_a_centre_point():
    app = Fake(-1, -1)
    app.wiz_sampling = 'random'
    app.protocol_positions = _b2_tiles(app)
    before = [dict(p) for p in app.protocol_positions]
    lw = app.current_labware
    app.well_centre_set(*app.plate_rel_to_stage(lw.spacing_x_mm + 0.8,
                                                lw.spacing_y_mm))
    assert app.protocol_positions == before
    assert app.well_centres['B2'] == pytest.approx([0.8, 0.0])


def test_centre_point_outside_the_well_is_ignored():
    app = Fake()
    app.well_centres = {'B2': [12.0, 0.0], 'A1': [2.0, -1.0]}
    assert app._well_centre('B2') == (0.0, 0.0)      # beyond the well
    assert app._well_centre('A1') == (2.0, -1.0)
    assert app._well_centre(None) == (0.0, 0.0)
