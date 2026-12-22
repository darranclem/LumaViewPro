"""The autofocus uses exactly what was set up and seen live for the
Autofocus channel (owner's wish, 2026-12-22: on 22 Dec the BF colour was
set up while the Autofocus channel stayed on GREEN light at 307 mA and
14 ms, 2x2 binned, so every autofocus saturated). What autofocus uses is
always shown, a different live image is pointed out, one button makes the
Autofocus channel the live image exactly, and a saturated autofocus image
is refused."""
from __future__ import annotations

import os

os.environ.setdefault('KIVY_NO_ARGS', '1')

import pytest

import acquisition as acq
import lumaviewpro as lvp
import sim_hardware as sh
from acquisition import AF_CHANNEL, AutofocusConfig, ChannelSettings

App = lvp.LumaViewProApp


class Fake:
    """Just enough of the app for what autofocus uses."""

    _af_cs = App._af_cs
    af_status_text = App.af_status_text
    af_live_differs = App.af_live_differs
    af_from_live = App.af_from_live

    def __init__(self):
        self.channel_settings = acq.default_channel_settings()
        self.channel_settings['BF'] = ChannelSettings(exposure_ms=0.0675, gain_db=0.0,
                                                      led_power=3, binning=2)
        self.channel_settings[AF_CHANNEL] = ChannelSettings(
            exposure_ms=14.0, gain_db=11.1, led_power=307, binning=2, source='GREEN')
        self.live_channel = 'BF'
        self.selected_channel = 'BF'
        self.worker_busy = False
        self.af_rev = 0
        self.said, self.lit = [], []

    def _set_status(self, text):
        self.said.append(text)

    def _af_changed(self, said):
        self.said.append(said)

    def set_live(self, ch):
        self.lit.append(ch)
        self.live_channel = ch


def test_what_autofocus_uses_is_shown_and_a_different_live_image_is_pointed_out():
    app = Fake()
    text = app.af_status_text('BF')
    assert 'Autofocus uses: GREEN light, 2x2 binned, 14 ms, 11.1 dB, LED 307 mA' in text
    assert 'The live image is BF (BF light, 2x2 binned, 0.0675 ms, 0 dB, LED 3 mA)' in text
    assert 'NOT what autofocus uses' in text and app.af_live_differs('BF')
    assert 'this is the live image now' in app.af_status_text(AF_CHANNEL)
    assert not app.af_live_differs(AF_CHANNEL) and not app.af_live_differs('OFF')


def test_autofocus_becomes_the_live_image_exactly():
    app = Fake()
    app.af_from_live()
    a, bf = app.channel_settings[AF_CHANNEL], app.channel_settings['BF']
    assert (acq.led_channel(AF_CHANNEL, a), a.exposure_ms, a.gain_db, a.led_power,
            a.binning) == ('BF', 0.0675, 0.0, 3, 2)
    assert (bf.exposure_ms, bf.led_power) == (0.0675, 3)        # the colour unchanged
    assert a.lights['GREEN'] == [14.0, 11.1, 307]                # the old light kept
    assert app.lit == [AF_CHANNEL]                               # shown live: the same picture
    assert 'the same as the live BF image' in app.af_status_text('BF')
    assert not app.af_live_differs('BF')
    busy = Fake()
    busy.worker_busy = True
    busy.af_from_live()
    assert busy.channel_settings[AF_CHANNEL].source == 'GREEN'  # not during a job


@pytest.fixture
def rig():
    world = sh.SimWorld()
    cam = sh.SimPylonCamera(world=world)
    hw = acq.ScopeHW(cam, sh.SimLEDBoard(world=world), sh.SimMotorBoard(world=world))
    yield hw
    cam.disconnect()


def test_a_saturated_autofocus_image_is_refused_and_says_what_was_used(rig):
    hw = rig
    z = hw.get_pos()[2]
    cfg = AutofocusConfig(z_bottom_um=z - 20, z_top_um=z + 20, step_um=10.0,
                          channel=AF_CHANNEL)
    hot = ChannelSettings(exposure_ms=200.0, gain_db=24.0, led_power=1000, binning=2,
                          source='BF')
    with pytest.raises(acq.AFSaturated, match='saturated with the Autofocus channel as set'):
        acq.autofocus_sweep(hw, cfg, hot)
    assert hw.soft_bin == 2                         # lit as set: its own binning
    said = []
    ok = ChannelSettings(exposure_ms=1.0, gain_db=0.0, led_power=20, binning=2, source='BF')
    acq.autofocus_sweep(hw, cfg, ok, status_cb=said.append)
    assert said[0].startswith('AF with BF light, 2x2 binned, 1 ms, 0 dB, LED 20 mA')
