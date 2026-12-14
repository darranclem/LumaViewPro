"""Videos and picture sequences from frames made one at a time
(video_tools.py)."""

from __future__ import annotations

import os
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import video_tools as vt  # noqa: E402


def frames(n=5, w=64, h=48):
    """Each made when it is asked for."""
    for i in range(n):
        a = np.zeros((h, w, 3), dtype=np.uint8)
        a[..., 0] = 40 * i
        a[8:20, 8:30, 1] = 255
        yield a


def test_plan_says_which_frames_and_how_long():
    p = vt.plan(20, 5)
    assert p['indices'] == list(range(20)) and p['frames'] == 20
    assert p['duration_s'] == 4.0 and p['real_s_per_s'] is None
    p = vt.plan(20, 4, first=3, last=12, step=3, loops=2, interval_s=600)
    assert p['indices'] == [2, 5, 8, 11] and p['n'] == 4 and p['frames'] == 8
    assert p['duration_s'] == 2.0
    # Every third frame of one taken every 10 min, four a second: 2 h a second.
    assert p['real_s_per_s'] == 7200.0 and '2 h 00 min' in p['text']
    # Out of range: brought into it.
    p = vt.plan(5, 1000, first=0, last=99, step=0, loops=0)
    assert p['indices'] == [0, 1, 2, 3, 4] and p['fps'] == 60.0 and p['loops'] == 1
    assert vt.plan(5, 0.01)['fps'] == 0.1 and vt.plan(5, 0.1)['duration_s'] == 50.0
    assert vt.plan(5, 'x')['fps'] == 5.0
    assert vt.plan(5, 2, first=4, last=2)['indices'] == [3]
    assert vt.plan(0, 5)['indices'] == [] and vt.plan(0, 5)['duration_s'] == 0.0
    assert vt.clock(0.5) == '0.5 s' and vt.clock(200) == '3 min 20 s'
    assert vt.clock(2 * 86400 + 3 * 3600) == '2 d 3 h'


def test_fit_size_keeps_the_shape_and_makes_the_sides_even():
    assert vt.fit_size(4096, 3000) == (4096, 3000)
    assert vt.fit_size(4095, 3001, 'full') == (4094, 3000)
    assert vt.fit_size(4096, 3000, '1080p') == (1474, 1080)
    assert vt.fit_size(4000, 1000, '1080p') == (1920, 480)
    assert vt.fit_size(4096, 3000, '720p') == (982, 720)
    assert vt.fit_size(800, 600, '1080p') == (800, 600)          # never enlarged
    assert vt.fit_size(1000, 500, 640) == (640, 320)
    assert vt.fit_size(500, 1000, 640) == (320, 640)
    assert vt.fit_size(1, 1) == (2, 2)
    with pytest.raises(ValueError):
        vt.fit_size(100, 100, 0)


def test_scale_bar_is_a_round_length():
    assert vt.scale_bar(1.0, 1000) == (200.0, 200)
    assert vt.scale_bar(0.65, 1920) == (200.0, 308)
    assert vt.scale_bar(2.0, 1000) == (200.0, 100)
    assert vt.scale_bar(26.0, 1000) == (5000.0, 192)
    assert vt.scale_bar(0.1, 300) == (5.0, 50)
    assert vt.scale_bar(0, 1000) is None and vt.scale_bar(None, 1000) is None
    assert vt.bar_text(200.0) == '200 um' and vt.bar_text(5000.0) == '5 mm'
    a = np.zeros((200, 400, 3), dtype=np.uint8)
    b = vt.draw_scale_bar(a, 1.0, 'br')
    assert not a.any() and b.shape == a.shape
    rows = np.nonzero((b == 255).all(axis=-1).sum(axis=1) >= 50)[0]
    assert rows.size and rows.min() > 150                         # the bar, 50 px long
    assert np.array_equal(vt.draw_scale_bar(a, None), a)


def test_stamp_writes_into_a_copy_in_the_corner_asked():
    a = np.zeros((240, 320, 3), dtype=np.uint8)
    for corner in vt.CORNERS:
        b = vt.stamp(a, '01:23:45', corner)
        assert not a.any() and b.shape == a.shape and b.dtype == np.uint8
        ys, xs = np.nonzero(b.max(axis=-1))
        assert ys.size, corner
        assert (ys.mean() < 120) == (corner[0] == 't')
        assert (xs.mean() < 160) == (corner[1] == 'l')
    assert np.array_equal(vt.stamp(a, ''), a)
    with pytest.raises(ValueError):
        vt.stamp(a, 'x', 'middle')
    # A grey picture becomes RGB.
    assert vt.stamp(np.zeros((50, 60), dtype=np.uint8), 'a').shape == (50, 60, 3)


def test_crop_and_conform():
    a = np.arange(40 * 60 * 3, dtype=np.uint8).reshape(40, 60, 3)
    assert vt.crop(a, None) is a
    assert vt.crop(a, (50.2, 30.0, 10.7, 5.0)).shape == (25, 41, 3)
    assert vt.crop(a, (-20, -20, 30, 1000)).shape == (40, 30, 3)
    assert vt.crop(a, (100, 100, 200, 200)) is a                  # outside: the whole
    assert vt.conform(a, (30, 20)).shape == (20, 30, 3)
    assert vt.conform(np.zeros((9, 9), np.uint16), (4, 4)).dtype == np.uint8


def test_what_can_be_written_here():
    av = vt.available()
    assert set(av) == set(vt.FORMATS)
    for fmt, state in av.items():
        assert state['ok'] or state['needs'], fmt
    assert vt.format_of('a.MP4') == 'mp4' and vt.format_of('a.tif') == 'tiff'
    assert vt.output_path('out', 'C4 BF+GREEN', 2.5, 'mp4') == os.path.join(
        'out', 'C4_BF+GREEN_2p5fps.mp4')
    assert vt.output_path('out', 'C4', 10, 'png') == os.path.join('out', 'C4_10fps_frames')


@pytest.mark.parametrize('fmt', vt.FORMATS)
def test_every_format_that_works_here_is_written_and_read_back(tmp_path, fmt):
    state = vt.available()[fmt]
    if not state['ok']:
        pytest.skip(f'{fmt} needs {state["needs"]}')
    path = vt.output_path(str(tmp_path / 'viewer_export'), 'B2 BF', 5, fmt)
    seen = []
    info = vt.write(path, frames(), 5, fmt, progress=seen.append)
    assert info['path'] == path and os.path.exists(path)
    assert info['source_frames'] == 5 and info['size'] == (64, 48) and seen == [1, 2, 3, 4, 5]
    assert info['codec']
    # Nothing half written is left beside it.
    assert os.listdir(tmp_path / 'viewer_export') == [os.path.basename(path)]
    got = vt.read_info(path)
    assert got['frames'] == 5 and got['size'] == (64, 48)
    if got['fps'] is not None:
        assert got['fps'] == pytest.approx(5.0, rel=0.02)


def test_frames_are_made_even_and_one_size(tmp_path):
    if not vt.available()['avi']['ok']:
        pytest.skip('no OpenCV')

    def odd():
        yield np.zeros((49, 65, 3), dtype=np.uint8)
        yield np.zeros((60, 80), dtype=np.uint8)                  # another size, grey
    info = vt.write(str(tmp_path / 'a.avi'), odd(), 3)
    assert info['size'] == (64, 48) and vt.read_info(info['path'])['frames'] == 2
    info = vt.write(str(tmp_path / 'b.avi'), odd(), 3, size=(32, 24))
    assert vt.read_info(info['path'])['size'] == (32, 24)


def test_repeats(tmp_path):
    av = vt.available()
    if av['avi']['ok']:
        info = vt.write(str(tmp_path / 'a.avi'), frames(4), 4, loops=3)
        assert info['frames'] == 12 and vt.read_info(info['path'])['frames'] == 12
    if av['mp4']['ok']:
        info = vt.write(str(tmp_path / 'a.mp4'), frames(4), 4, loops=2)
        assert vt.read_info(info['path'])['frames'] == 8
        assert 'H.264' in info['codec'] or 'MPEG-4' in info['codec']
    if av['gif']['ok']:
        once = vt.write(str(tmp_path / 'once.gif'), frames(3), 4)
        assert vt.read_info(once['path']).get('loop') is None     # plays once
        ever = vt.write(str(tmp_path / 'ever.gif'), frames(3), 4, loops=0)
        assert vt.read_info(ever['path'])['loop'] == 0            # for ever
        info = vt.write(str(tmp_path / 'three.gif'), frames(3), 7, loops=3)
        assert vt.read_info(info['path'])['frames'] == 3
        assert info['fps'] == pytest.approx(1000.0 / 140) and info['note']


def test_stopping_leaves_nothing_behind(tmp_path):
    fmt = next((f for f in ('avi', 'tiff', 'png') if vt.available()[f]['ok']), None)
    if fmt is None:
        pytest.skip('nothing can be written')
    stop = threading.Event()

    def some():
        for i, f in enumerate(frames(10)):
            if i == 3:
                stop.set()
            yield f
    path = vt.output_path(str(tmp_path), 'x', 5, fmt)
    with pytest.raises(vt.Stopped):
        vt.write(path, some(), 5, fmt, cancel=stop)
    assert os.listdir(tmp_path) == []
    with pytest.raises(ValueError):
        vt.write(path, iter(()), 5, fmt)
    assert os.listdir(tmp_path) == []
    with pytest.raises(ValueError):
        vt.write(str(tmp_path / 'a.xyz'), frames(), 5)


def test_png_frames_of_an_earlier_export_are_kept(tmp_path):
    if not vt.available()['png']['ok']:
        pytest.skip('no PNG writer')
    path = vt.output_path(str(tmp_path), 'x', 5, 'png')
    a = vt.write(path, frames(2), 5, 'png')
    b = vt.write(path, frames(3), 5, 'png')
    assert a['path'] == path and b['path'] == path + '_2'
    assert sorted(os.listdir(path)) == ['frame_0001.png', 'frame_0002.png']
    assert vt.read_info(b['path'])['frames'] == 3
