"""A tile in every selected well, the array's size, and a well's centre
point dragged on the plate map inside that well (owner's wish,
2026-12-14): the pure geometry (experiment.py), the map widget's drag
(plate_navigator.WellPlateMapWidget) and the wizard's side of it."""

from __future__ import annotations

import math
import os

os.environ.setdefault('KIVY_NO_ARGS', '1')

import pytest

import experiment
import labware_defs
import lumaviewpro as lvp
import plate_navigator as pn
from experiment_wizard import ExperimentWizardMixin as W

App = lvp.LumaViewProApp


# ------------------------------------------------------------ geometry

def test_a_point_inside_a_round_well_is_left_where_it_is():
    assert experiment.clamp_to_well(1.0, -2.0, 10.0, 10.0, 'round') == \
        (1.0, -2.0)
    assert experiment.in_well(1.0, -2.0, 10.0, 10.0, 'round')


def test_a_point_outside_a_round_well_comes_back_to_the_rim():
    x, y = experiment.clamp_to_well(30.0, 40.0, 10.0, 10.0, 'round')
    assert math.hypot(x, y) == pytest.approx(5.0)
    assert (x, y) == pytest.approx((3.0, 4.0))      # straight to the centre
    assert not experiment.in_well(30.0, 40.0, 10.0, 10.0, 'round')
    assert experiment.in_well(x, y, 10.0, 10.0, 'round')
    # The corner of the square around the circle is outside the well.
    assert not experiment.in_well(4.0, 4.0, 10.0, 10.0, 'round')
    assert experiment.in_well(4.0, 4.0, 10.0, 10.0, 'square')


def test_a_square_well_clamps_each_side_on_its_own():
    assert experiment.clamp_to_well(9.0, 1.0, 10.0, 6.0, 'square') == \
        (5.0, 1.0)
    assert experiment.clamp_to_well(-9.0, -7.0, 10.0, 6.0, 'square') == \
        (-5.0, -3.0)


def test_an_oval_well_clamps_onto_its_own_outline():
    x, y = experiment.clamp_to_well(0.0, 9.0, 10.0, 4.0, 'round')
    assert (x, y) == pytest.approx((0.0, 2.0))
    x, y = experiment.clamp_to_well(20.0, 0.0, 10.0, 4.0, 'round')
    assert (x, y) == pytest.approx((5.0, 0.0))
    assert experiment.clamp_to_well(3.0, 3.0, 0.0, 0.0, 'round') == (0.0, 0.0)


def test_one_by_one_is_the_single_field_at_the_centre_point():
    assert experiment.centred_sites(1, 1, 2.0, 1.5, 10.0, (0.7, -0.2)) == \
        [('P1', 0.7, -0.2)]


def test_a_tile_array_lies_around_the_centre_point():
    sites = experiment.centred_sites(2, 3, 2.0, 1.5, 10.0, (0.7, -0.2))
    assert sorted(s[0] for s in sites) == ['TA1', 'TA2', 'TA3',
                                           'TB1', 'TB2', 'TB3']
    assert sum(s[1] for s in sites) / 6 == pytest.approx(0.7)
    assert sum(s[2] for s in sites) / 6 == pytest.approx(-0.2)
    at = {s[0]: s[1:] for s in sites}
    assert at['TA2'][0] - at['TA1'][0] == pytest.approx(1.8)    # 10 % overlap
    assert at['TB1'][1] - at['TA1'][1] == pytest.approx(1.35)


def test_the_array_is_read_back_from_the_tile_names():
    assert experiment.array_of_sites(['TA1', 'TB3', 'TC2', 'P1']) == (3, 3)
    assert experiment.array_of_sites(['TA1', 'TA2']) == (1, 2)
    assert experiment.array_of_sites(['P1', None, 'R1-TA1']) is None


# ----------------------------------------------------- the map's drag

class FakeTouch:
    def __init__(self, x, y, double=False, button='left'):
        self.x, self.y = x, y
        self.is_double_tap = double
        self.button = button
        self.grab_current = None

    @property
    def pos(self):
        return (self.x, self.y)

    def grab(self, w):
        self.grab_current = w

    def ungrab(self, w):
        self.grab_current = None


class Plate:
    """A 96-well map with well C4 on, its centre handle and one tile."""

    WELL = (2, 3)

    def __init__(self, handle=True, offset=(0.0, 0.0)):
        self.w = pn.WellPlateMapWidget()
        self.w.pos = (0, 0)
        self.w.size = (1280, 880)
        self.mods: set[str] = set()
        self.w._modifiers = lambda: self.mods
        self.w.click_delay_s = 0
        self.toggles: list = []
        self.moved: list = []
        self.resets: list = []
        self.points: list = []
        self.stage: list = []
        self.w.on_wells_toggle = self._toggle
        self.w.on_centre_moved = lambda w, dx, dy: self.moved.append((w, dx, dy))
        self.w.on_centre_reset = self.resets.append
        self.w.on_point_click = lambda x, y, well: self.points.append((x, y, well))
        self.w.on_well_double_click = lambda r, c, x, y: self.stage.append((r, c))
        self.w.set_active_wells({self.WELL})
        cx, cy = self.w._well_center_mm(*self.WELL)
        self.centre = (cx + offset[0], cy + offset[1])
        if handle:
            self.w.set_centre_handles({self.WELL: self.centre})
        x, y = self.centre
        self.w.set_tile_outlines([(self.WELL, [(x - 1.5, y - 1.0),
                                               (x + 1.5, y - 1.0),
                                               (x + 1.5, y + 1.0),
                                               (x - 1.5, y + 1.0)])])
        self.w.set_position_markers([self.centre], wells=[self.WELL])

    def _toggle(self, wells, turn_on):
        self.toggles.append((list(wells), turn_on))
        active = set(self.w.active_wells)
        self.w.set_active_wells(active | set(wells) if turn_on
                                else active - set(wells))

    def px(self, mm_x, mm_y):
        return self.w._mm_to_screen(mm_x, mm_y)

    def per_mm(self):
        return self.px(1.0, 0.0)[0] - self.px(0.0, 0.0)[0]

    def drag(self, start_px, by_mm, steps=4):
        t = FakeTouch(*start_px)
        self.w.on_touch_down(t)
        k = self.per_mm()
        for i in range(1, steps + 1):
            t.x = start_px[0] + by_mm[0] * k * i / steps
            t.y = start_px[1] - by_mm[1] * k * i / steps     # plate y is down
            self.w.on_touch_move(t)
        return t

    def radius(self):
        return self.w._well_size()[0] / 2.0


def test_dragging_the_handle_moves_the_centre_inside_the_well():
    p = Plate()
    t = p.drag(p.px(*p.centre), (1.2, -0.8))
    # The tiles follow under the mouse while it is held.
    well, dx, dy = p.w._drag_shift()
    assert well == p.WELL and (dx, dy) == pytest.approx((1.2, -0.8))
    p.w.on_touch_up(t)
    assert len(p.moved) == 1
    well, dx, dy = p.moved[0]
    assert well == p.WELL and (dx, dy) == pytest.approx((1.2, -0.8))
    assert p.toggles == [] and p.points == []
    # Shown where it was dropped until the owner generates there.
    assert p.w.centre_handles[p.WELL] == pytest.approx(
        (p.centre[0] + 1.2, p.centre[1] - 0.8))
    assert p.w.position_markers[0] == pytest.approx(
        (p.centre[0] + 1.2, p.centre[1] - 0.8))
    assert p.w.tile_rects[0][1][0] == pytest.approx(
        (p.centre[0] - 0.3, p.centre[1] - 1.8))


def test_the_centre_cannot_leave_its_well_or_jump_to_the_next():
    p = Plate()
    t = p.drag(p.px(*p.centre), (25.0, 0.0))       # nearly three wells on
    p.w.on_touch_up(t)
    well, dx, dy = p.moved[0]
    assert well == p.WELL
    assert dx == pytest.approx(p.radius()) and dy == pytest.approx(0.0)
    assert p.toggles == []

    p = Plate()
    t = p.drag(p.px(*p.centre), (-30.0, 40.0))
    p.w.on_touch_up(t)
    _well, dx, dy = p.moved[0]
    assert math.hypot(dx, dy) == pytest.approx(p.radius())
    assert (dx, dy) == pytest.approx((-0.6 * p.radius(), 0.8 * p.radius()))


def test_a_square_well_keeps_the_centre_inside_its_rectangle():
    p = Plate()
    p.w._lw().shape = 'square'
    t = p.drag(p.px(*p.centre), (30.0, 30.0))
    p.w.on_touch_up(t)
    _well, dx, dy = p.moved[0]
    assert (dx, dy) == pytest.approx((p.radius(), p.radius()))


def test_a_press_on_the_wells_tiles_drags_too_without_a_jump():
    p = Plate()
    start = p.px(p.centre[0] + 1.3, p.centre[1] + 0.8)   # on the tile, off the handle
    assert math.hypot(start[0] - p.px(*p.centre)[0],
                      start[1] - p.px(*p.centre)[1]) > p.w.HANDLE_GRAB_PX
    t = p.drag(start, (-1.0, 0.5))
    p.w.on_touch_up(t)
    _well, dx, dy = p.moved[0]
    assert (dx, dy) == pytest.approx((-1.0, 0.5))


def test_a_press_elsewhere_still_selects_wells():
    p = Plate()
    # A click on another well switches it on.
    t = FakeTouch(*p.px(*p.w._well_center_mm(5, 7)))
    p.w.on_touch_down(t)
    p.w.on_touch_up(t)
    assert p.toggles == [([(5, 7)], True)]
    # A rectangle from empty plate switches the wells inside it.
    a = p.px(*p.w._well_center_mm(0, 0))
    b = p.px(*p.w._well_center_mm(1, 1))
    t = FakeTouch(a[0] - 8, a[1] + 8)
    p.w.on_touch_down(t)
    t.x, t.y = b[0] + 8, b[1] - 8
    p.w.on_touch_move(t)
    p.w.on_touch_up(t)
    assert sorted(p.toggles[-1][0]) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert p.moved == []


def test_a_press_on_the_handle_without_a_drag_is_the_click_it_was():
    p = Plate()
    t = FakeTouch(*p.px(*p.centre))
    p.w.on_touch_down(t)
    t.x += 2                                 # a wobble, not a drag
    p.w.on_touch_move(t)
    p.w.on_touch_up(t)
    assert p.moved == []
    assert p.toggles == [([p.WELL], False)]

    # ...and in a point-click mode it is that point.
    p = Plate()
    p.w.point_click_mode = True
    t = FakeTouch(*p.px(*p.centre))
    p.w.on_touch_down(t)
    p.w.on_touch_up(t)
    assert p.toggles == [] and len(p.points) == 1
    assert p.points[0][2] == p.WELL


def test_shift_or_ctrl_on_the_handle_starts_the_rectangle():
    p = Plate()
    p.mods = {'ctrl'}
    t = p.drag(p.px(*p.centre), (1.0, 1.0))
    p.w.on_touch_up(t)
    assert p.moved == []
    assert p.toggles == [([p.WELL], False)]


def test_a_double_click_on_the_handle_puts_the_centre_back():
    p = Plate(offset=(1.0, 0.5))
    p.w.click_delay_s = 0.28                  # as in the app
    at = p.px(*p.centre)
    t = FakeTouch(*at)
    p.w.on_touch_down(t)
    p.w.on_touch_up(t)                        # first click: waits
    assert p.w._pending is not None
    p.w.on_touch_down(FakeTouch(*at, double=True))
    assert p.resets == [p.WELL]
    assert p.w._pending is None               # the click did not switch it off
    assert p.toggles == [] and p.stage == [] and p.moved == []


def test_a_double_click_beside_the_handle_still_drives_the_stage():
    p = Plate()
    far = p.px(p.centre[0] + 1.3, p.centre[1] + 0.8)      # on the tile only
    p.w.on_touch_down(FakeTouch(*far, double=True))
    assert p.resets == [] and p.stage == [p.WELL]


def test_without_handles_the_map_is_as_before():
    p = Plate(handle=False)
    t = p.drag(p.px(*p.centre), (1.0, 0.0))
    p.w.on_touch_up(t)
    assert p.moved == []
    assert p.toggles and p.toggles[-1][1] is False     # a rectangle from an on well


def test_right_drag_still_pans_over_a_handle():
    p = Plate()
    p.w.set_view(8.0, p.centre)
    before = p.w.view_center_mm
    t = FakeTouch(*p.px(*p.centre), button='right')
    p.w.on_touch_down(t)
    t.x += 60
    p.w.on_touch_move(t)
    p.w.on_touch_up(t)
    assert p.w.view_center_mm != before
    assert p.moved == [] and p.toggles == []


def test_zoomed_in_the_drag_is_finer_and_still_clamped():
    p = Plate()
    p.w.set_view(20.0, p.centre)
    t = p.drag(p.px(*p.centre), (0.05, 0.02))
    p.w.on_touch_up(t)
    _well, dx, dy = p.moved[0]
    assert (dx, dy) == pytest.approx((0.05, 0.02), abs=1e-6)


# ------------------------------------------------- the wizard's side

class Surface:
    drift_um = 0.0

    def z_at(self, x, y):
        return None


class Fake:
    """Just enough of the app: wells switched on, the array, the drop."""

    _default_a1_stage = App._default_a1_stage
    plate_rel_to_stage = App.plate_rel_to_stage
    stage_to_plate_rel = App.stage_to_plate_rel
    well_size_mm = App.well_size_mm
    _pos_well = App._pos_well
    on_wells_toggled = App.on_wells_toggled
    CENTRED_MODES = W.CENTRED_MODES
    MAX_ARRAY = W.MAX_ARRAY
    for _n in ('_well_centre', '_well_index', '_pos_rc', '_wiz_wells',
               '_wiz_site_z', '_use_wells', '_wiz_centred_blocks',
               'wiz_regenerate', 'wiz_fill_new_wells', 'well_centre_drop',
               'well_centre_back', '_wiz_as_planned', '_wiz_move_well'):
        locals()[_n] = getattr(W, _n)
    del _n

    def __init__(self, array=(1, 1)):
        self.current_labware = labware_defs.builtin_labware()['24-well plate']
        self.plate_cal = None
        self.a1_stage_um = None
        self.plate_sign_x = self.plate_sign_y = -1.0
        self.well_centres = {}
        self.array = array
        self.wiz_sampling = 'tiles' if array != (1, 1) else 'single'
        self.wiz_active = True
        self.no_plate_on = False
        self.pos_review_active = False
        self.protocol_positions = []
        self.positions_objective = ''
        self.objective_name = '10x'
        self.surface = Surface()
        self.stage_z_um = 3500.0
        self.status = ''
        self.root = None

    def _wiz_array(self):
        return self.array if self.wiz_sampling == 'tiles' else (1, 1)

    def _wiz_overlap(self):
        return 10.0

    def _fov_um(self):
        return 2000.0, 1500.0

    def _refresh_positions(self):
        pass

    def _persist(self):
        pass

    def _wiz_refresh_info(self):
        pass

    def _set_status(self, msg):
        self.status = msg

    def rel(self, p):
        """A position in mm from its well's centre."""
        lw = self.current_labware
        r, c = self._well_index()[p['well']]
        x, y = self.stage_to_plate_rel(p['x_um'], p['y_um'])
        return x - c * lw.spacing_x_mm, y - r * lw.spacing_y_mm

    def of(self, well):
        return [p for p in self.protocol_positions if p.get('well') == well]


def test_a_well_switched_on_in_the_wizard_has_its_field_at_once():
    app = Fake()
    app.well_centres = {'B2': [1.0, -2.0]}
    app.on_wells_toggled([(0, 0), (1, 1)], True)
    assert [p['name'] for p in app.protocol_positions] == ['A1_P1', 'B2_P1']
    assert app.rel(app.of('A1')[0]) == pytest.approx((0.0, 0.0))
    assert app.rel(app.of('B2')[0]) == pytest.approx((1.0, -2.0))
    assert '2 positions added' in app.status


def test_a_well_switched_on_has_the_tile_array_that_is_set():
    app = Fake(array=(2, 3))
    app.on_wells_toggled([(1, 1)], True)
    assert sorted(p['site'] for p in app.of('B2')) == [
        'TA1', 'TA2', 'TA3', 'TB1', 'TB2', 'TB3']
    assert '6 positions added' in app.status
    # Switched off: every tile of it goes, the others stay.
    app.on_wells_toggled([(0, 0)], True)
    app.on_wells_toggled([(1, 1)], False)
    assert {p['well'] for p in app.protocol_positions} == {'A1'}
    assert len(app.protocol_positions) == 6


def test_outside_the_wizard_a_well_gets_one_position_as_before():
    app = Fake(array=(2, 3))
    app.wiz_active = False
    app.on_wells_toggled([(1, 1)], True)
    assert app.protocol_positions == [
        {'name': 'B2', 'x_um': pytest.approx(app.plate_rel_to_stage(19.3, 19.3)[0]),
         'y_um': pytest.approx(app.plate_rel_to_stage(19.3, 19.3)[1]),
         'z_um': 3500.0}]


def test_random_fields_are_left_to_generate_positions():
    app = Fake()
    app.wiz_sampling = 'random'
    app.on_wells_toggled([(1, 1)], True)
    assert [p['name'] for p in app.protocol_positions] == ['B2']


def test_changing_the_array_regenerates_every_selected_well_at_its_centre():
    app = Fake()
    app.well_centres = {'B2': [1.5, 0.5]}
    app.on_wells_toggled([(0, 0), (1, 1)], True)
    # A place added by hand that is in no well (left of column 1).
    lw = app.current_labware
    x, y = app.plate_rel_to_stage(-lw.spacing_x_mm, 0.0)
    outside = {'name': 'P07', 'x_um': x, 'y_um': y, 'z_um': 3400.0}
    assert app._pos_well(x, y) is None
    app.protocol_positions = [outside] + app.protocol_positions
    for p in app.protocol_positions:
        p['z_um'] = 3333.0                   # focus set since

    app.array = (3, 3)
    app.wiz_sampling = 'tiles'
    assert app.wiz_regenerate() == 18
    assert len(app.of('A1')) == 9 and len(app.of('B2')) == 9
    for well, centre in (('A1', (0.0, 0.0)), ('B2', (1.5, 0.5))):
        pts = [app.rel(p) for p in app.of(well)]
        assert (sum(p[0] for p in pts) / 9, sum(p[1] for p in pts) / 9) == \
            pytest.approx(centre)
    # The position outside the wells is kept; without a focus surface the
    # wells keep the focus they had.
    assert app.protocol_positions[-1] == outside
    assert {p['z_um'] for p in app.protocol_positions} == {3333.0}
    assert '3 x 3 tiles in each of 2 wells' in app.status

    app.wiz_sampling = 'single'
    assert app.wiz_regenerate() == 2
    assert [p['name'] for p in app.protocol_positions] == [
        'A1_P1', 'B2_P1', 'P07']


def test_a_dropped_centre_is_clamped_stored_and_generated_there():
    app = Fake(array=(2, 2))
    app.on_wells_toggled([(0, 0), (1, 1)], True)
    a1 = [dict(p) for p in app.of('A1')]
    app.well_centre_drop((1, 1), 3.0, -4.0)
    assert app.well_centres == {'B2': [3.0, -4.0]}
    pts = [app.rel(p) for p in app.of('B2')]
    assert len(pts) == 4
    assert (sum(p[0] for p in pts) / 4, sum(p[1] for p in pts) / 4) == \
        pytest.approx((3.0, -4.0))
    assert app.of('A1') == a1                           # the others stay
    assert [p['well'] for p in app.protocol_positions] == ['A1'] * 4 + ['B2'] * 4

    # Beyond the rim: onto it (a 24-well plate's wells are 15.6 mm).
    radius = app.well_size_mm()[0] / 2.0
    app.well_centre_drop((1, 1), 30.0, 40.0)
    assert app.well_centres['B2'] == pytest.approx([0.6 * radius, 0.8 * radius],
                                                   abs=1e-3)
    assert app._well_centre('B2') == pytest.approx((0.6 * radius, 0.8 * radius),
                                                   abs=1e-3)

    app.well_centre_back((1, 1))
    assert app.well_centres == {}
    pts = [app.rel(p) for p in app.of('B2')]
    assert (sum(p[0] for p in pts) / 4, sum(p[1] for p in pts) / 4) == \
        pytest.approx((0.0, 0.0), abs=1e-6)
    assert 'back at the well centre' in app.status


def test_positions_the_wizard_did_not_make_are_moved_as_they_are():
    """A loaded protocol with 3 x 3 tiles while the wizard says one field:
    a dragged centre moves the nine, it does not replace them by one."""
    app = Fake(array=(3, 3))
    app.on_wells_toggled([(1, 1)], True)
    before = [app.rel(p) for p in app.of('B2')]
    app.wiz_sampling = 'single'
    app.well_centre_drop((1, 1), 1.0, 2.0)
    after = [app.rel(p) for p in app.of('B2')]
    assert len(after) == 9
    for b, a in zip(before, after):
        assert (a[0] - b[0], a[1] - b[1]) == pytest.approx((1.0, 2.0))


def test_a_stored_centre_outside_the_outline_is_ignored():
    app = Fake()
    r = app.well_size_mm()[0] / 2.0
    app.well_centres = {'A1': [r * 0.8, r * 0.8],     # the square's corner
                        'B2': [r * 0.7, r * 0.7], 'C3': [0.0, r]}
    assert app._well_centre('A1') == (0.0, 0.0)
    assert app._well_centre('B2') == pytest.approx((r * 0.7, r * 0.7))
    assert app._well_centre('C3') == (0.0, r)
