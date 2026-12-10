"""The simulated microscope (sim_hardware.py) behind acquisition.ScopeHW:
frames, frame rate with fewer lines, stage moves and homing, a focus
peak, and photobleaching with its recovery."""
from __future__ import annotations

import time

import numpy as np
import pytest

import acquisition as acq
import park_guard
import sim_hardware as sh


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _a1(world):
    lw = world.labware()
    x = sh.STAGE_CENTER_UM[0] - (lw.plate_length_mm / 2
                                 - lw.a1_offset_x_mm) * 1000 \
        + sh.PLATE_OFFSET_UM[0]
    y = sh.STAGE_CENTER_UM[1] - (lw.plate_width_mm / 2
                                 - lw.a1_offset_y_mm) * 1000 \
        + sh.PLATE_OFFSET_UM[1]
    return x + 1000.0, y          # 1 mm right of the A1 centre: cells


def _place(world, x, y, z):
    for a, v in zip('XYZ', (x, y, z)):
        ax = world.axes[a]
        ax.p0 = ax.target = v
        ax.t0 = ax.t1 = world.clock()


@pytest.fixture
def rig():
    world = sh.SimWorld()
    cam = sh.SimPylonCamera(world=world)
    led = sh.SimLEDBoard(world=world)
    stage = sh.SimMotorBoard(world=world)
    hw = acq.ScopeHW(cam, led, stage)
    yield world, hw
    cam.disconnect()


def test_not_the_real_motorboard():
    world = sh.SimWorld()
    assert type(sh.SimMotorBoard(world=world)).__module__ != 'motorboard'


def test_frames_light_and_dark(rig):
    world, hw = rig
    x, y = _a1(world)
    _place(world, x, y, world.focus_z(x, y))
    assert hw.significant_bits() == 8
    hw.set_channel('BF', acq.ChannelSettings(exposure_ms=40.0, gain_db=24.0,
                                           led_power=50))
    lit = hw.grab_settled(timeout_s=3.0)
    assert lit is not None and lit.dtype == np.uint8
    assert lit.shape == (sh.SENSOR_H, sh.SENSOR_W)
    hw.leds_off()
    hw.grab_fresh(3.0)
    dark = hw.grab_fresh(3.0)
    assert dark.mean() < 5 < lit.mean()
    assert hw.camera.set_pixel_format('Mono12')
    hw.set_channel('BF', acq.ChannelSettings(exposure_ms=40.0, gain_db=24.0,
                                           led_power=50))
    f12 = hw.grab_settled(timeout_s=3.0)
    assert f12.dtype == np.uint16 and f12.max() <= 4095
    assert abs(f12.mean() / 16 - lit.mean()) < 0.1 * lit.mean()
    assert hw.ensure_manual_exposure()


def test_fewer_lines_more_frames(rig):
    world, hw = rig
    hw.set_channel('BF', acq.ChannelSettings(exposure_ms=1.0, led_power=50))
    assert hw.frame_lines() == sh.SENSOR_H
    assert hw.camera_frame_rate() == pytest.approx(38, abs=1)
    assert hw.set_frame_lines(100) == 100
    assert hw.frame_rows() == ((sh.SENSOR_H - 100) // 2, 100)
    assert hw.camera_frame_rate() == pytest.approx(184, abs=2)
    hw.grab_next(2.0)
    t0 = time.perf_counter()
    frames = [hw.grab_next(2.0) for _ in range(20)]
    rate = 20 / (time.perf_counter() - t0)
    assert all(f is not None and f.shape == (100, sh.SENSOR_W)
               for f in frames)
    assert rate > 60
    # Very few lines are slow on this camera: the fastest choice is taller.
    top, lines, fps = hw.set_frame_rows_fastest(900, 20,
                                                (0, sh.SENSOR_H))
    assert lines >= 32 and top <= 900 and top + lines >= 920
    assert fps > 100
    assert hw.set_frame_lines(sh.SENSOR_H) == sh.SENSOR_H
    assert hw.frame_rows() == (0, sh.SENSOR_H)
    assert hw.grab_fresh(3.0).shape == (sh.SENSOR_H, sh.SENSOR_W)


def test_stage_moves_homing_and_park(rig):
    world, hw = rig
    t0 = time.monotonic()
    hw.move_xy(50000.0, 30000.0)
    assert time.monotonic() - t0 > 0.1
    x, y, _ = hw.get_pos()
    assert (x, y) == pytest.approx((50000.0, 30000.0))
    hw.move_z(2000.0)
    assert hw.get_pos()[2] == pytest.approx(2000.0)
    hw.move_rel('Z', -500.0)
    assert hw.get_pos()[2] == pytest.approx(1500.0)
    hw.move_xy(48000.0, -10.0)               # clamped to the travel
    assert hw.get_pos()[:2] == pytest.approx((48000.0, 0.0))
    assert hw.home_and_center()
    assert hw.get_pos() == pytest.approx(sh.STAGE_CENTER_UM + (0.0,))
    hw.move_z(3000.0)
    assert park_guard.park(hw.stage, timeout_s=10)
    assert hw.get_pos()[2] == pytest.approx(0.0)


def test_focus_peak(rig):
    world, hw = rig
    x, y = _a1(world)
    zf = world.focus_z(x, y)
    _place(world, x, y, zf)
    hw.set_channel('BF', acq.ChannelSettings(exposure_ms=40.0, gain_db=24.0,
                                           led_power=50))
    scores = {}
    for dz in (-150.0, -36.0, 0.0, 36.0, 150.0):
        hw.move_z(zf + dz)
        scores[dz] = acq.focus_metric(hw.grab_settled(timeout_s=3.0))
    assert scores[0.0] > scores[36.0] > scores[150.0]
    assert scores[0.0] > scores[-36.0] > scores[-150.0]


def test_bleach_and_recovery():
    clock = FakeClock()
    world = sh.SimWorld(clock=clock)
    led = sh.SimLEDBoard(world=world)
    x, y = _a1(world)
    _place(world, x, y, world.focus_z(x, y))

    def green():
        return float(world.signal(50.0, 0.0).mean())

    led.exchange_command('LEDS_ENT')
    led.exchange_command('LED1_100')
    before = green()
    assert world.bleach_factor('GREEN') == pytest.approx(1.0)
    led.exchange_command('LED1_600')          # bleach pulse, 5 s
    clock.t += 5.0
    led.exchange_command('LEDS_OFF')
    f_end = world.bleach_factor('GREEN')
    assert 0.45 < f_end < 0.75
    # Other colours, and fields next door, are untouched.
    assert world.bleach_factor('BLUE') == 1.0
    assert world.bleach_factor('GREEN', x + 2000.0, y) == 1.0
    clock.t += 2.0                            # fast part mostly back
    f2 = world.bleach_factor('GREEN')
    clock.t += 30.0
    f32 = world.bleach_factor('GREEN')
    clock.t += 300.0
    f_late = world.bleach_factor('GREEN')
    assert f_end < f2 < f32 < f_late
    assert f2 - f_end > 0.05                  # the fast component
    assert f_late > 0.99
    # The image follows: dimmer right after the pulse, back later.
    clock.t += 1.0
    led.exchange_command('LEDS_ENT')
    led.exchange_command('LED1_600')
    clock.t += 5.0
    led.exchange_command('LED1_100')
    after = green()
    clock.t += 300.0
    led.exchange_command('LED1_0')
    clock.t += 300.0
    led.exchange_command('LED1_100')
    recovered = green()
    assert after < 0.8 * before
    assert recovered == pytest.approx(before, rel=0.03)
