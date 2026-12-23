"""Tests for the corrections of 2026-12-21: wells evened out (any number of
meniscus hot spots and rings), darkfield petals, composites that cannot
saturate, the plate drawn A1 top left in the data viewer and the
time-lapse player's pure parts."""
from types import SimpleNamespace

import numpy as np
import pytest

import data_viewer as dv
import even_out
import timelapse_player as tp
import well_file


# ---------------------------------------------------------------- even out
def _well_with_hot_spots(n=512, seed=1):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    bg = np.full((n, n), 1000.0, np.float32)
    for cy, cx in ((0.35, 0.35), (0.62, 0.66)):       # two meniscus centres
        r2 = (yy - cy * n) ** 2 + (xx - cx * n) ** 2
        bg += 900.0 * np.exp(-r2 / (2 * (0.09 * n) ** 2))
    r = np.hypot(yy - n / 2, xx - n / 2)
    bg += 250.0 * np.exp(-((r - 0.38 * n) ** 2) / (2 * (0.02 * n) ** 2))   # a ring
    cells = (rng.random((n, n)) < 0.002).astype(np.float32)
    img = bg * (1.0 - 0.4 * cells) + rng.normal(0, 15, (n, n))
    return np.clip(img, 1, 4095).astype(np.uint16), bg


def _spread(img, n=8):
    h, w = img.shape
    meds = [np.median(img[i * h // n:(i + 1) * h // n, j * w // n:(j + 1) * w // n])
            for i in range(n) for j in range(n)]
    meds = np.array(meds, float)
    return meds.max() / meds.min()


def test_two_hot_spots_and_a_ring_are_evened_out():
    img, _bg = _well_with_hot_spots()
    ev = even_out.measure_well(img, 'divide', top=4095)
    out = ev.apply(img)
    assert out.dtype == img.dtype and out.shape == img.shape
    assert _spread(img) > 1.5
    assert _spread(out) < 1.2
    assert ev.centres == 2 and ev.rings


def test_evening_keeps_empty_space_and_works_at_any_size(tmp_path):
    img, _ = _well_with_hot_spots()
    img[:, :40] = 0                                   # outside the tiles
    ev = even_out.measure_well(img, 'divide', top=4095)
    out = ev.apply(img)
    assert (out[:, :40] == 0).all()
    half = ev.apply(img[::2, ::2])                    # a reduced level
    assert half.shape == (256, 256)
    p = tmp_path / 'even.npz'
    even_out.save_evening(str(p), ev)
    back = even_out.load_evening(str(p))
    assert np.array_equal(back.apply(img), out)


def test_evening_never_changes_the_data_it_was_given():
    img, _ = _well_with_hot_spots()
    keep = img.copy()
    even_out.measure_well(img, 'divide').apply(img)
    assert np.array_equal(img, keep)


# ------------------------------------------------------------ darkfield
def _darkfield_fields(k=8, n=256, seed=2):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) - n / 2
    ang = np.arctan2(yy, xx)
    r = np.hypot(yy, xx)
    petals = 200.0 * np.clip(np.cos(3 * ang), 0, None) ** 2 * np.exp(-((r - 0.3 * n) ** 2)
                                                                    / (2 * (0.1 * n) ** 2))
    out = []
    for _ in range(k):
        f = 40.0 + petals + rng.normal(0, 3, (n, n))
        for _c in range(30):                           # bright cells, anywhere
            cy, cx = rng.integers(10, n - 10, 2)
            f[cy - 3:cy + 3, cx - 3:cx + 3] += 800
        out.append(np.clip(f, 0, 4095).astype(np.uint16))
    return out, petals


@pytest.mark.parametrize('many', [True, False])
def test_darkfield_petals_are_taken_out_and_cells_kept(many):
    fields, petals = _darkfield_fields()
    pet = even_out.petals(fields if many else fields[:1])
    assert pet.fields == (len(fields) if many else 1)
    f = fields[0]
    out = pet.apply(f)
    quiet = f < 600                                     # the background
    assert np.std(out[quiet]) < 0.5 * np.std(f[quiet])
    cells = f > 600
    assert np.median(out[cells].astype(float)) > 0.8 * np.median(f[cells].astype(float))


def test_darkfield_is_subtracted_and_transmitted_divided():
    assert dv.even_mode('DF') == 'subtract'
    assert dv.even_mode('BF') == 'divide'
    assert dv.even_mode('PC') == 'divide'
    assert dv.even_mode('GREEN') is None
    assert dv.is_darkfield('DF') and not dv.is_darkfield('BF')


# ------------------------------------------------------------ composites
def _all_white(names):
    return {c: np.full((4, 4), 4000, np.uint16) for c in names}


@pytest.mark.parametrize('names', [
    ['BF', 'PC', 'DF'], ['BF', 'PC'], ['BF', 'PC', 'GREEN'], ['BF', 'DF', 'RED', 'BLUE'],
    ['BF', 'GREEN', 'RED', 'BLUE'], ['GREEN'], ['RED', 'GREEN']])
def test_no_composite_saturates_however_many_channels(names):
    w = well_file.composite_weights(names)
    for k in range(3):
        load = sum(w[c] * well_file.rgb_of(c)[k] for c in names)
        assert load <= 1.0 + 1e-6
    comp = dv.composite(_all_white(names), {c: (0, 4000) for c in names})
    assert comp.max() <= 255
    # every channel at full brightness: no colour component is clipped
    # beyond full (it reaches at most 255)
    assert comp.dtype == np.uint8


def test_two_transmitted_lights_together_stay_in_range():
    comp = dv.composite(_all_white(['BF', 'PC']), {'BF': (0, 4000), 'PC': (0, 4000)})
    assert int(comp.max()) <= 255
    half = dv.composite({'BF': np.full((4, 4), 2000, np.uint16),
                         'PC': np.full((4, 4), 2000, np.uint16)},
                        {'BF': (0, 4000), 'PC': (0, 4000)})
    assert 100 < int(half[0, 0, 0]) < 160              # half-bright stays mid-grey


def test_fiji_ranges_are_widened_by_the_weight():
    r = well_file.weighted_ranges({'BF': (100.0, 1100.0)}, {'BF': 0.25})
    assert r['BF'] == (100.0, 100.0 + 1000.0 / 0.25)
    assert well_file.weighted_ranges({'BF': (0, 10)}, {'BF': 1.0})['BF'] == (0, 10)


# ------------------------------------------------------------ the plate
def test_well_names_and_rows():
    assert dv.well_rc('A1') == (0, 0)
    assert dv.well_rc('D6') == (3, 5)
    assert dv.well_rc('h12') == (7, 11)
    assert dv.well_rc('outside') is None
    assert dv._well_name(3, 5) == 'D6'


def test_runs_are_drawn_a1_top_left():
    # stage and camera both run against the plate on the Lumascope: the
    # picture is turned so that A1 is at the top left
    assert dv.view_turned(SimpleNamespace(runs={'r': object()}))
    assert not dv.view_turned(SimpleNamespace(runs={}))
    img = np.arange(12).reshape(3, 4)
    assert dv.turn_180(img)[0, 0] == 11


def test_turned_rectangles_follow_the_picture():
    t = SimpleNamespace(x=0.0, y=0.0, w=10.0, h=5.0)
    import dataclasses

    @dataclasses.dataclass
    class R:
        x: float
        y: float
        w: float
        h: float
        outline: tuple | None = None
    tiles, wells = dv.turn_rects([R(0, 0, 10, 5)], [R(0, 0, 50, 50, (25, 25, 20))], 100, 80)
    assert (tiles[0].x, tiles[0].y) == (90, 75)
    assert wells[0].outline[:2] == (75, 55)
    assert t.w == 10.0


def _fake_run(names_at):
    lw = SimpleNamespace(rows=4, cols=6, spacing_x_mm=19.3, spacing_y_mm=19.3,
                         well_size_x_mm=15.6, well_size_y_mm=15.6, shape='round')
    groups = {}
    for name, (x, y) in names_at.items():
        p = SimpleNamespace(xy_known=True, x_um=x, y_um=y)
        groups[name] = SimpleNamespace(run='r', is_well=True, name=name, positions={'P1': p})
    return SimpleNamespace(runs={'r': SimpleNamespace(labware=lw)}, groups=groups)


def _stage_of(row, col, x0=100000.0, y0=80000.0):
    # the Lumascope: stage +X toward column 1, +Y toward row A
    return x0 - col * 19300.0, y0 - row * 19300.0


def test_a_run_named_the_right_way_round_is_left_as_named():
    names = {n: _stage_of(*dv.well_rc(n)) for n in ('A1', 'A2', 'B1', 'C4', 'D6')}
    fit = dv.fit_plate(_fake_run(names))
    assert not fit.names_turned
    assert fit.true_name('A1') == 'A1'
    assert fit.residual_um < 1.0


def test_a_run_named_turned_is_found_and_named_by_the_plate():
    # planned before 15 Dec 2026: the well the files call A1 was really D6
    names = {}
    for n in ('A1', 'A2', 'B1', 'C4', 'D6'):
        r, c = dv.well_rc(n)
        names[n] = _stage_of(3 - r, 5 - c)
    fit = dv.fit_plate(_fake_run(names))
    assert fit.names_turned
    assert fit.true_name('A1') == 'D6'
    assert fit.true_name('D6') == 'A1'
    assert fit.true_name('B1') == 'C6'
    assert 'turned' in fit.words


# ------------------------------------------------------------ the player
def test_player_frames_fit_memory():
    side = tp.frame_side(200, 8000, 8000, budget=1.5e9)
    assert side * side * 3 * 200 <= 1.5e9
    assert tp.frame_side(3, 500, 400) == 500           # never larger than the picture
    assert tp.frame_side(2, 9000, 9000) == tp.MAX_SIDE


def test_player_order():
    assert tp.play_order(0, 3, False) == 1
    assert tp.play_order(2, 3, False) is None
    assert tp.play_order(2, 3, True) == 0
    assert tp.play_order(0, 0, True) is None


def test_player_render_keeps_brightness_fixed():
    ranges = {}
    a = tp.render({'BF': np.full((8, 8), 1000, np.uint16)}, ranges, {})
    first = dict(ranges)
    b = tp.render({'BF': np.full((8, 8), 3000, np.uint16)}, ranges, {})
    assert ranges == first                              # the first frame's range is kept
    assert a.shape == (8, 8, 3) and b.shape == (8, 8, 3)


def _well_with_petals(n=30, seed=5, petals=True):
    """A darkfield picture of a round well (centre and radius known): a
    specimen of small bright blobs at random places and, around the well,
    ``n`` curved highlights, one per LED of the ring light, each with its
    own brightness. Returns (picture, specimen alone, petals alone, centre,
    radius)."""
    rng = np.random.default_rng(seed)
    h, w = 700, 900
    cx, cy, R = 450.0, 350.0, 420.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(xx - cx, yy - cy)
    th = np.arctan2(yy - cy, xx - cx)
    spec = np.zeros((h, w), np.float32)
    for _ in range(400):
        x, y = rng.uniform(40, w - 40), rng.uniform(40, h - 40)
        spec += rng.uniform(150, 500) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2)
                                               / (2 * rng.uniform(2, 5) ** 2))
    base = 300.0 + 200.0 * np.exp(-(r / (0.5 * R)) ** 2)
    pet = np.zeros((h, w), np.float32)
    if petals:
        amp = rng.uniform(0.6, 1.6, n)
        for i in range(n):
            # (curved: the angle of the highlight moves with the radius)
            t0 = 2 * np.pi * i / n + 0.35 * (r / R - 0.6)
            d = np.angle(np.exp(1j * (th - t0)))
            pet += amp[i] * 400.0 * np.exp(-(d / 0.035) ** 2) \
                * np.exp(-((r / R - 0.62) / 0.12) ** 2)
    img = base + spec + pet + rng.normal(0, 6, (h, w)).astype(np.float32)
    return (np.clip(img, 1, 4095).astype(np.uint16), spec, pet, (cx, cy), R)


def test_the_petals_around_a_well_are_found_from_their_repetition_and_taken_out():
    """Owner, 2026-12-22: "a repeating wave pattern, there must be some way
    of mathematically isolating such a pattern". Unrolled around the well's
    centre the petals repeat in angle; the shape they share is subtracted,
    the specimen (different under every petal) is not."""
    img, spec, pet, centre, R = _well_with_petals(30)
    rp = even_out.well_petals(img, centre, R)
    assert rp.excess is not None and 27 <= rp.count <= 33 and 'repetition' in rp.words
    out = rp.apply(img).astype(np.float32)
    assert out.dtype == np.float32 and rp.apply(img).dtype == img.dtype
    lit = pet > 40                                   # where the petals were
    left = np.abs(out - (img.astype(np.float32) - pet))[lit].mean()
    assert left < 0.3 * pet[lit].mean()              # most of each petal is gone
    # The specimen stays: where it is bright and no petal lies, nothing changed.
    cells = (spec > 150) & (pet < 5)
    assert np.abs(out - img)[cells].mean() < 0.03 * spec[cells].mean()
    # Never darker than the level between the petals (no dark ghosts).
    assert (out >= img.astype(np.float32) - rp.excess - 0.5).all()
    assert rp.excess.min() >= 0 and (rp.excess <= img).all()
    # The empty canvas stays empty.
    holed = img.copy()
    holed[:40] = 0
    assert (even_out.well_petals(holed, centre, R).apply(holed)[:40] == 0).all()


def test_a_well_without_petals_is_left_exactly_as_it_is():
    img, _spec, _pet, centre, R = _well_with_petals(petals=False)
    rp = even_out.well_petals(img, centre, R)
    assert rp.excess is None and 'nothing repeats' in rp.words
    assert rp.apply(img) is img or np.array_equal(rp.apply(img), img)
    # Too little of the ring in the picture: refused as well.
    part = even_out.well_petals(img[:120, :200], centre, R)
    assert part.excess is None
    assert even_out.well_petals(img, centre, 0).excess is None


def _field_with_a_hot_spot(seed=7):
    """A transmitted-light field (raw, and as a flattening left it): the
    hot spot's core and rings beside the left edge, the wall dark on the
    right, cells as small dark blobs. Returns (raw, flattened, what was
    left of the spot as a factor, the spot's centre)."""
    rng = np.random.default_rng(seed)
    h = w = 600
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    hx, hy = 55.0, 300.0
    r = np.hypot(xx - hx, yy - hy)
    spot = 1.0 + 1.2 * np.exp(-(r / 40.0) ** 2) + 0.35 * np.exp(-((r - 150.0) / 40.0) ** 2)
    cells = np.ones((h, w), np.float32)
    for _ in range(150):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        cells -= 0.25 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * rng.uniform(3, 6) ** 2))
    wall = np.where(xx > 520, 0.15, 1.0).astype(np.float32)
    raw = 1500.0 * spot * cells * wall + rng.normal(0, 8, (h, w))
    # what the flattening left: a little of the core, a darker ring beside it
    left = 1.0 + 0.09 * np.exp(-(r / 35.0) ** 2) - 0.05 * np.exp(-((r - 90.0) / 25.0) ** 2)
    flat = 1500.0 * left * cells * wall + rng.normal(0, 8, (h, w))
    return (np.clip(raw, 0, 4095).astype(np.uint16), np.clip(flat, 0, 4095).astype(np.uint16),
            left, (hx, hy))


def test_what_a_flattening_leaves_of_the_hot_spot_is_evened_out_around_it():
    """Owner, 2026-12-22: "a small amount of the hotspot in the middle,
    which has been over-corrected and is now a slight double shadow"."""
    raw, flat, left, (hx, hy) = _field_with_a_hot_spot()
    near = even_out.spot_place((30.0, 300.0), raw.shape)      # the well's centre, by the edge
    assert abs(near[0] - 55.0) < 30 and abs(near[1] - 300.0) < 5
    out, words = even_out.hot_spot_rest(raw, flat, near)
    assert out.dtype == flat.dtype and 'hot spot' in words
    lit = np.asarray(raw) > 700
    yy, xx = np.mgrid[0:600, 0:600]
    r = np.hypot(xx - hx, yy - hy)
    truth = flat.astype(np.float32) / left                    # the field without what was left
    for zone in (r < 25, (r > 75) & (r < 105)):               # the core, the darker ring
        m = zone & lit
        before = abs(float(np.mean(flat[m] / truth[m])) - 1.0)
        after = abs(float(np.mean(out[m] / truth[m])) - 1.0)
        assert before > 0.03 and after < 0.35 * before
    # Far from the spot nothing is changed; the cells keep their depth.
    far = (r > 0.36 * 600) & lit
    assert np.array_equal(out[far], flat[far])
    # No bright core where it must be: the field is left exactly as it is.
    dull = np.full_like(raw, 1500)
    same, said = even_out.hot_spot_rest(dull, flat, near)
    assert same is flat and said == ''
    # A core far from where it must be is not taken for it.
    assert even_out.hot_spot_rest(raw, flat, (450.0, 80.0))[0] is flat
    assert even_out.hot_spot_rest(raw, flat, None)[0] is flat


def _well_field_picture(seed=0, mode='divide'):
    """A field of a round well: the meniscus' light about a core beside the
    well's centre, noise, and a dense clump of specimen."""
    rng = np.random.default_rng(seed)
    h = w = 400
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    well, R = (30.0, 200.0), 360.0                      # the centre near the field's edge
    core = (62.0, 200.0)
    r = np.hypot(xx - core[0], yy - core[1])
    rw = np.hypot(xx - well[0], yy - well[1])
    if mode == 'divide':
        light = 1.0 + 0.9 * np.exp(-(r / 30.0) ** 2) + 0.25 * np.cos(r / 9.0) * np.exp(-r / 60.0)
        light *= 1.0 / (1.0 + np.exp((rw - 0.6 * R) / 12.0)) * 0.7 + 0.3      # the bowl
        clean = np.full((h, w), 2000.0, np.float32)
        clump = np.hypot(xx - 200, yy - 150) < 35
        clean[clump] = 600.0                            # a dense clump: dark
        img = clean * light
    else:
        light = 900.0 / (1.0 + np.exp((r - 110.0) / 8.0)) - 500.0 * np.exp(-(r / 6.0) ** 2)
        clean = np.full((h, w), 400.0, np.float32)
        clump = np.hypot(xx - 200, yy - 150) < 35
        clean[clump] = 60.0
        img = clean + light
    img = img + rng.normal(0, 8, img.shape)
    img[rw > R] = 5000.0                                # outside the well
    return np.clip(img, 1, 65535).astype(np.uint16), clean, clump, well, R, core, rw


def test_the_light_around_a_round_well_is_divided_out_and_the_specimen_stays():
    img, clean, clump, well, R, core, rw = _well_field_picture()
    wf = even_out.well_field(img, well, R, even_out.spot_place(well, img.shape), 'divide')
    assert wf.field is not None and 'divided out' in wf.words
    assert abs(wf.centre[0] - core[0]) < 6 and abs(wf.centre[1] - core[1]) < 6
    out = wf.apply(img).astype(np.float32)
    bg = (rw < 0.55 * R) & ~clump & (np.hypot(*np.indices(img.shape)[::-1] - np.array([200, 150])[:, None, None]) > 45)
    before = img[bg].astype(np.float32)
    assert before.std() / before.mean() > 0.10          # the core and rings were there
    assert out[bg].std() / out[bg].mean() < 0.03        # ... and are gone
    # The clump is as dark against its surroundings as it was: not hollowed.
    ratio = float(np.median(out[clump]) / np.median(out[bg]))
    assert 0.25 < ratio < 0.36                          # (600 / 2000 = 0.30)
    # Outside the well nothing is changed.
    assert np.array_equal(wf.apply(img)[rw > 1.01 * R], img[rw > 1.01 * R])


def test_darkfields_bright_middle_and_dark_dot_are_subtracted():
    img, clean, clump, well, R, core, rw = _well_field_picture(1, 'subtract')
    wf = even_out.well_field(img, well, R, even_out.spot_place(well, img.shape), 'subtract')
    assert wf.field is not None and 'subtracted' in wf.words
    out = wf.apply(img).astype(np.float32)
    yy, xx = np.indices(img.shape)
    bg = (rw < 0.9 * R) & (np.hypot(xx - 200, yy - 150) > 45)
    before = img[bg].astype(np.float32)
    assert before.max() - before.min() > 800            # the disc, and the dot in it
    assert np.percentile(out[bg], 99) - np.percentile(out[bg], 1) < 120
    dot = np.hypot(xx - core[0], yy - core[1]) < 4
    assert abs(float(np.median(out[dot])) - float(np.median(out[bg]))) < 80
    # The clump stays darker than what is around it.
    assert float(np.median(out[clump])) < float(np.median(out[bg])) - 200


def test_a_field_with_no_well_known_is_left_alone():
    img = np.full((200, 200), 1000, np.uint16)
    wf = even_out.well_field(img, (100.0, 100.0), float('nan'))
    assert wf.field is None and wf.apply(img) is img
    far = even_out.well_field(img, (5000.0, 5000.0), 300.0)
    assert far.field is None


def test_each_petal_has_its_own_shape_from_its_neighbours():
    """Owner, 2026-12-23: "hints of the petals" were left. The petals' shape
    changes slowly around the well (it is not quite on the ring light's
    axis); one shape for all left what each differed by."""
    rng = np.random.default_rng(2)
    h = w = 700
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = cy = 350.0
    R = 330.0
    r = np.hypot(xx - cx, yy - cy)
    th = np.arctan2(yy - cy, xx - cx)
    n = 30
    # Petals whose width and radius drift around the turn.
    width = 0.12 * (1.0 + 0.5 * np.cos(th))             # of the spacing
    where = 0.62 * R * (1.0 + 0.08 * np.sin(th))
    ph = (th * n / (2 * np.pi)) % 1.0
    pet = 700.0 * np.exp(-((ph - 0.5) / width) ** 2) * np.exp(-((r - where) / (0.12 * R)) ** 2)
    img = 400.0 + pet + rng.normal(0, 6, (h, w))
    img[r > R] = 0
    img = np.clip(img, 0, 65535).astype(np.uint16)
    rim = even_out.well_petals(img, (cx, cy), R)
    assert rim.excess is not None and rim.count == n
    out = rim.apply(img).astype(np.float32)
    ring = (r > 0.45 * R) & (r < 0.8 * R)
    left = out[ring] - 400.0
    assert np.percentile(img[ring].astype(np.float32) - 400.0, 99) > 450
    assert np.percentile(left, 99) < 110                # under a quarter is left anywhere
    assert np.percentile(left, 1) > -60                 # and nothing made dark


def test_what_every_well_shares_is_their_median_and_holds_no_specimen():
    """Owner, 2026-12-23: "is there any way to model the illumination".
    After each field's own correction, what is left of the light is the
    same in every well at the same tile place; the specimen is not."""
    rng = np.random.default_rng(4)
    h = w = 240
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(xx - 40, yy - 120)
    common = 1.0 + 0.08 * np.cos(r / 14.0)              # rings every well shows
    fields = []
    for k in range(12):
        f = common * (1.0 + rng.normal(0, 0.01, (h, w)))
        cy, cx = rng.integers(30, 210, 2)
        f[np.hypot(xx - cx, yy - cy) < 28] *= 0.4       # a clump, elsewhere in every well
        f[r > 200] = np.nan                             # outside the well
        fields.append(f.astype(np.float32))
    pat = even_out.shared_pattern(fields, 'divide', 2.0)
    inside = r < 190
    assert np.abs(pat[inside] - common[inside]).max() < 0.02      # the rings, no clump
    assert np.all(pat[r > 205] == 1.0)                  # nothing where no well holds anything
    assert even_out.shared_pattern(fields[:5], 'divide') is None  # too few wells
    # Taken out of one well: its rings go, its clump stays as dark as it was.
    img = (2000 * np.nan_to_num(fields[0], nan=0.0)).astype(np.uint16)
    out = even_out.apply_shared(img, pat, 'divide').astype(np.float32)
    clump = (img > 0) & (img < 1100)
    bg = inside & ~clump
    assert out[bg].std() / out[bg].mean() < 0.02 < img[bg].std() / img[bg].mean()
    assert 0.36 < np.median(out[clump]) / np.median(out[bg]) < 0.44
    assert np.all(even_out.apply_shared(img, pat, 'divide')[img == 0] == 0)
    # Subtracted (darkfield, fluorescence): about 0 where the wells share nothing.
    add = [np.where(np.isfinite(f), (f - 1.0) * 500, np.nan).astype(np.float32) for f in fields]
    pat2 = even_out.shared_pattern(add, 'subtract', 2.0)
    assert np.abs(pat2[inside] - (common[inside] - 1) * 500).max() < 12
    assert even_out.apply_shared(img, np.ones((5, 5), np.float32)) is img    # another size: as it is
