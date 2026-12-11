"""Shading references as a library (ShadingCorrector): general ones per
lens, set by the account that may write to the program folder, and the
user's own sets on top of them."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import acquisition as acq  # noqa: E402


@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setattr(acq, 'SHADING_DIR', str(tmp_path / 'general'))
    monkeypatch.setattr(acq, 'USER_SHADING_DIR', str(tmp_path / 'user'))
    os.makedirs(tmp_path / 'general')
    sc = acq.ShadingCorrector()
    sc.set_library('4x Oly', '')
    return sc, tmp_path


def gain(v):
    g = np.ones((8, 8), np.float32)
    g[:, :4] = v
    return g


def test_general_references_are_per_lens(lib):
    sc, root = lib
    sc.set_measured('BF', gain(2.0), 'for the 4x')
    assert os.path.exists(root / 'general' / '4x Oly' / 'BF.npy')
    assert sc.origin['BF'] == 'general' and 'general reference' in sc.describe('BF')
    sc.set_library('40x Oly')
    assert not sc.has_reference('BF')            # another lens: its own
    assert 'none for this lens' in sc.describe('BF')
    sc.set_library('4x Oly')
    assert sc.has_reference('BF') and sc.notes['BF'] == 'for the 4x'


def test_a_users_own_set_comes_before_the_general_one(lib):
    sc, root = lib
    sc.set_measured('BF', gain(2.0), 'general')
    sc.set_measured('GREEN', gain(3.0), 'general green')
    name = sc.new_set('organoids: dish 3')
    assert name == 'organoids_ dish 3' and sc.user_sets() == [name]
    assert sc.origin['BF'] == 'general'          # nothing of its own yet
    sc.set_measured('BF', gain(4.0), 'my sample')
    assert sc.origin['BF'] == name and sc.origin['GREEN'] == 'general'
    assert os.path.exists(root / 'user' / '4x Oly' / name / 'BF.npy')
    mine = sc.gain_at('BF').copy()
    # the general one is untouched, and in use again without the set
    sc.set_library(active_set='')
    assert not np.array_equal(sc.gain_at('BF'), mine)
    assert sc.notes['BF'] == 'general'
    sc.set_library(active_set=name)
    assert np.array_equal(sc.gain_at('BF'), mine)
    # removing the user's own brings the general one back
    assert sc.clear('BF') and sc.origin['BF'] == 'general'
    assert sc.delete_set(name) and sc.user_sets() == [] and sc.active_set == ''


def test_an_account_that_cannot_write_general_saves_to_its_own(lib, monkeypatch):
    sc, root = lib
    sc.set_measured('BF', gain(2.0), 'general')
    monkeypatch.setattr(sc, 'can_write_general', lambda: False)
    sc.set_measured('BF', gain(5.0), 'mine')
    assert sc.active_set == 'my references' and sc.origin['BF'] == 'my references'
    assert np.load(root / 'general' / '4x Oly' / 'BF.npy')[0, 0] != \
        sc.gain_at('BF')[0, 0]


def test_references_from_before_the_folders_become_the_lens_general(lib):
    sc, root = lib
    np.save(root / 'general' / 'RED.npy', gain(2.0))
    (root / 'general' / 'RED.txt').write_text('old')
    sc.set_library('4x Oly')
    assert sc.has_reference('RED') and sc.notes['RED'] == 'old'
    assert os.path.exists(root / 'general' / '4x Oly' / 'RED.npy')
    assert not os.path.exists(root / 'general' / 'RED.npy')
