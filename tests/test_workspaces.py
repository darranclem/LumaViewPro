"""The workflow bar's rules (workspaces.py): which panels each workspace
shows, the user's own choice per workspace, the settings file, and where a
panel taken out goes back. Also the FLIP example of the live experiments."""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import live_experiment as le  # noqa: E402
import workspaces as wsp  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_every_workspace_has_its_own_panels_in_window_order():
    live = wsp.shown('live', None)
    plate = wsp.shown('plate', None)
    dynamic = wsp.shown('dynamic', None)
    assert 'wizard' in plate and 'plate_nav' in plate and 'wizard' not in live
    assert 'live_exp' in dynamic and 'fast_tl' in dynamic and 'live_exp' not in plate
    assert 'tile_scan' in live and 'zstack' in live
    for keys in (live, plate, dynamic):
        assert 'stage' in keys and 'channel_settings' in keys
        assert list(keys) == [k for k in wsp.MODULE_KEYS if k in keys]
    # DATA and anything unknown are no layout of their own
    assert wsp.layout_of('data') == wsp.DEFAULT_WORKSPACE
    assert wsp.shown('nonsense', None) == plate


def test_a_module_switched_on_or_off_is_kept_for_that_workspace_only():
    chosen = wsp.toggled('live', None, 'flatten')
    assert 'flatten' in wsp.shown('live', chosen)
    assert 'flatten' not in wsp.shown('plate', chosen)
    chosen = wsp.toggled('live', chosen, 'tile_scan')
    assert 'tile_scan' not in wsp.shown('live', chosen)
    assert wsp.shown('dynamic', chosen) == wsp.shown('dynamic', None)
    back = wsp.reset('live', chosen)
    assert wsp.shown('live', back) == wsp.shown('live', None)
    # every panel can be taken away, and nothing then is shown
    none = None
    for k in wsp.shown('dynamic', None):
        none = wsp.toggled('dynamic', none, k)
    assert wsp.shown('dynamic', none) == ()


def test_the_choice_survives_the_settings_file_and_drops_what_is_unknown():
    chosen = wsp.toggled('plate', None, 'tile_scan')
    d = {'live': ['stage', 'gone', 'zstack'], 'data': ['stage'], 'x': 3}
    d.update(chosen)
    back = wsp.from_settings(d)
    assert back['live'] == ['zstack', 'stage']
    assert 'data' not in back and 'x' not in back
    assert wsp.shown('plate', back) == wsp.shown('plate', chosen)
    assert wsp.from_settings(None) == {}


def test_a_panel_goes_back_into_its_own_place():
    order = ['a', 'b', 'c', 'd']            # top to bottom
    # Kivy's children run bottom to top; index counts from the bottom
    present = ['d', 'b']                    # (a and c taken out)
    assert wsp.insert_index(order, present, 'c') == 1     # above d, below b
    assert wsp.insert_index(order, present, 'a') == 2     # the top
    kids = list(present)
    kids.insert(wsp.insert_index(order, kids, 'c'), 'c')
    kids.insert(wsp.insert_index(order, kids, 'a'), 'a')
    assert list(reversed(kids)) == order
    assert wsp.insert_index(order, [], 'b') == 0


def test_every_module_is_one_section_of_the_window():
    with open(os.path.join(HERE, 'lumaviewpro.kv'), encoding='utf-8') as f:
        kv = f.read()
    found = re.findall(r"^\s+module: '([a-z_]+)'\s*$", kv, re.M)
    assert sorted(found) == sorted(wsp.MODULE_KEYS)
    for key in ('live', 'plate', 'dynamic', 'data'):
        assert f"app.set_workspace('{key}')" in kv


def test_the_flip_example_bleaches_and_images_in_turn():
    d = le.flip('GREEN', cycles=12)
    assert d.name == 'FLIP' and d.repeats == 12
    kinds = [p.kind for p in d.phases]
    assert kinds == ['image', 'stimulus']
    assert d.phases[1].light == 'GREEN' and d.phases[1].on_s > 0
    assert le.check(d) == []
    assert le.from_dict(le.to_dict(d)) == d
