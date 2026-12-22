"""Extended dynamic range (hdr.py): merging exposures of the same field."""
import numpy as np
import pytest

import hdr

TOP = 4095


def _scene(shape=(256, 256)):
    """Light per ms at every pixel: a ramp over 4 decades, so a single
    exposure cannot hold it (dim corner lost in noise, bright corner
    saturated)."""
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    return 10 ** (-1.5 + 4.0 * (x + y) / (shape[0] + shape[1] - 2))


def _take(light, ms, black=0.0, rng=None, real_ms=None):
    """A 12-bit camera frame: photons (Poisson), read noise, offset,
    clipped at full scale."""
    rng = rng or np.random.default_rng(1)
    sig = light * (real_ms if real_ms is not None else ms)
    v = rng.poisson(sig).astype(np.float64) + rng.normal(0, 2.0, sig.shape)
    return np.clip(np.rint(v + black), 0, TOP).astype(np.uint16)


def test_exposures_of_a_bracket():
    assert hdr.exposures(10, 1, 16) == [10.0]
    assert hdr.exposures(10, 2, 16) == [10.0, 160.0]
    assert hdr.exposures(10, 3, 8) == [10.0, 80.0, 640.0]
    # Cut at the camera's longest; one equal to the one before is dropped.
    assert hdr.exposures(100, 3, 16, max_ms=1000) == [100.0, 1000.0]
    assert hdr.total_ms(10, 2, 16) == 170.0
    assert hdr.describe(1, 16) == 'off'
    assert hdr.describe(2, 16) == '2 exposures, x16 apart'


def test_the_stored_values_fit_16_bits():
    assert hdr.scale_for([10, 160], TOP) == 16.0
    # 64 x would overflow: as much as fits.
    assert hdr.scale_for([10, 640], TOP) == pytest.approx(65535 / 4095)
    assert hdr.equivalent_ms(10, [10, 160], TOP) == 160.0


@pytest.mark.parametrize('black', [0.0, 25.0])
def test_merge_is_linear_over_the_whole_range(black):
    """Dim pixels come from the long frame, bright ones from the short
    frame, with no step where they meet, also with a camera black offset
    (measured from the frames)."""
    light = _scene()
    short = _take(light, 10, black)
    long = _take(light, 160, black, np.random.default_rng(2))
    img, info = hdr.merge([long, short], [160, 10], TOP)
    assert img.dtype == np.uint16
    assert info['scale'] == 16.0
    fit = info['fits'][0]
    assert fit['ratio'] == 16.0
    assert fit['black'] == pytest.approx(black, abs=3)
    assert fit['mismatch'] < 0.03
    # Stored value = counts of a 160 ms exposure; the camera's offset stays
    # in, as in any raw image.
    expect = light * 160.0 + black
    ok = expect < 0.9 * TOP * 16
    bright = ok & (expect > 200)
    rel_b = img[bright] / expect[bright]
    assert np.median(rel_b) == pytest.approx(1.0, abs=0.01)
    assert np.percentile(np.abs(rel_b - 1), 95) < 0.12
    # ... over far more than 12 bits.
    assert img[ok].max() > 50000
    # No step at the join: around where the long frame saturates, the
    # merged values follow the light.
    band = (expect > 0.6 * TOP) & (expect < 1.4 * TOP)
    assert abs(np.median(img[band] / expect[band]) - 1) < 0.01


def test_an_even_field_gets_the_offset_right():
    """An even brightfield field (the brightness range is mostly noise):
    a straight-line fit was flattened there; the means are not."""
    light = np.full((256, 256), 15.0)
    light += np.random.default_rng(9).normal(0, 0.5, light.shape)
    short = _take(light, 20, 16.0)
    long = _take(light, 160, 16.0, np.random.default_rng(4))
    img, info = hdr.merge([short, long], [20, 160], TOP)
    assert info['fits'][0]['black'] == pytest.approx(16.0, abs=2)
    assert img.mean() == pytest.approx(15.0 * 160 + 16.0, rel=0.01)


def test_a_sample_that_moved_shows_as_mismatch():
    light = _scene()
    short = _take(light, 10)
    long = _take(np.roll(light, 40, axis=1), 160)
    _, info = hdr.merge([short, long], [10, 160], TOP)
    assert info['fits'][0]['mismatch'] > hdr.MISMATCH_WARN


def test_dim_pixels_are_less_noisy_than_the_short_frame_alone():
    light = np.full((200, 200), 2.0)          # 20 counts in 10 ms
    rng = np.random.default_rng(5)
    short = _take(light, 10, rng=rng)
    long = _take(light, 160, rng=rng)
    img, _ = hdr.merge([short, long], [10, 160], TOP)
    # Short alone, scaled to the same units: noise x 16.
    noise_short = (short.astype(float) * 16).std()
    assert img.std() < noise_short / 2.5


def test_a_dark_field_is_merged_too():
    # A dark fluorescence field: nothing above the short frame's noise.
    light = np.full((100, 100), 0.05)
    a = _take(light, 10)
    b = _take(light, 160)
    img, info = hdr.merge([a, b], [10, 160], TOP)
    assert info['fits'][0]['ratio'] == 16.0
    assert abs(img.mean() - 0.05 * 160) < 2


def test_three_exposures_and_saturation():
    light = _scene()
    light[-20:, -20:] = 5000.0          # saturates even in 2 ms
    frames = [_take(light, e, rng=np.random.default_rng(i))
              for i, e in enumerate((2, 16, 128))]
    img, info = hdr.merge(frames, [2, 16, 128], TOP)
    assert len(info['fits']) == 2
    assert info['scale'] == pytest.approx(65535 / 4095, rel=1e-4)
    expect = light * 2 * info['scale']
    ok = (expect > 300) & (light * 2 < 0.8 * TOP)
    assert np.median(img[ok] / expect[ok]) == pytest.approx(1.0, abs=0.03)
    # The brightest corner saturates even at 2 ms: it reads as the top.
    assert info['saturated'] > 0
    assert img[-1, -1] >= 0.9 * 65535


def test_one_frame_is_passed_through():
    f = _take(_scene(), 10)
    img, info = hdr.merge([f], [10], TOP)
    assert np.array_equal(img, f) and info['scale'] == 1.0
    with pytest.raises(ValueError):
        hdr.merge([f], [10, 20], TOP)


# ------------------------------------------------ the camera side (faked)

class _Node:
    def __init__(self, value, symbolics=None, lo=None, hi=None):
        self.value, self.sym, self.lo, self.hi = value, symbolics, lo, hi

    def GetValue(self):
        return self.value

    def SetValue(self, v):
        if self.sym and v not in self.sym:
            raise ValueError(v)
        self.value = v

    def GetSymbolics(self):
        if self.sym is None:
            raise AttributeError
        return tuple(self.sym)

    def GetMin(self):
        if self.lo is None:
            raise AttributeError
        return self.lo

    def GetMax(self):
        if self.hi is None:
            raise AttributeError
        return self.hi


class _Active:
    def __init__(self, conv=True):
        if conv:
            self.BslConversionGainMode = _Node('High', ['Low', 'High'])
        self.GainAuto = _Node('Off')
        self.ExposureAuto = _Node('Off')
        self.DeviceModelName = _Node('daA3840-45um')
        self.Gain = _Node(0.0, lo=0.0, hi=24.0)


class _Cam:
    """Frames of a fixed scene at whatever exposure is set; records the
    exposures set and whether settings changed inside
    update_camera_config."""
    max_exposure = 1000.0

    def __init__(self, conv=True):
        self.active = _Active(conv)
        self.exp = 10.0
        self.set_log = []
        self.in_config = False
        self.config_changes = 0
        self.light = _scene((64, 64))
        self.rng = np.random.default_rng(3)
        self.array = None

    def exposure_t(self, ms):
        self.exp = float(ms)
        self.set_log.append(self.exp)

    def gain(self, db):
        pass

    def auto_gain(self, state=False):
        pass

    def get_pixel_format(self):
        return 'Mono12'

    def grab_new_capture(self, timeout):
        self.array = _take(self.light, self.exp, rng=self.rng)
        return True, None

    def update_camera_config(self):
        import contextlib
        cam = self

        @contextlib.contextmanager
        def ctx():
            cam.in_config = True
            cam.config_changes += 1
            yield
            cam.in_config = False
        return ctx()


def test_grab_channel_takes_the_bracket_and_puts_the_exposure_back():
    import acquisition as acq
    cam = _Cam()
    hw = acq.ScopeHW(camera=cam)
    cs = acq.ChannelSettings(exposure_ms=10.0)
    f, info = hw.grab_channel(cs)
    assert info is None and f.dtype == np.uint16      # off: a plain frame
    cs.hdr_n, cs.hdr_step = 2, 16.0
    cam.set_log.clear()
    img, info = hw.grab_channel(cs)
    assert cam.set_log[0] == 160.0 and cam.exp == 10.0   # put back
    assert info['exposures_ms'] == [10.0, 160.0]
    assert info['equivalent_ms'] == 160.0
    assert img.max() > 4095                     # beyond one 12-bit frame
    expect = cam.light * 160.0
    ok = (expect > 300) & (expect < 0.9 * 4095 * 16)
    assert np.median(img[ok] / expect[ok]) == pytest.approx(1.0, abs=0.03)
    # Cut at the camera's longest exposure.
    cs.exposure_ms, cs.hdr_n = 100.0, 3
    _, info = hw.grab_channel(cs)
    assert info['exposures_ms'] == [100.0, 1000.0]


def test_conversion_gain_is_set_through_the_drivers_config_context():
    import acquisition as acq
    cam = _Cam()
    hw = acq.ScopeHW(camera=cam)
    assert hw.conversion_gain_modes() == ['Low', 'High']
    assert hw.conversion_gain() == 'High'
    assert hw.set_conversion_gain('Low') is True
    assert hw.conversion_gain() == 'Low' and cam.config_changes == 1
    assert hw.set_conversion_gain('Medium') is False
    # A camera without it: nothing offered, nothing set.
    hw2 = acq.ScopeHW(camera=_Cam(conv=False))
    assert hw2.conversion_gain_modes() == []
    assert hw2.conversion_gain() is None
    assert hw2.set_conversion_gain('Low') is False


def test_the_setting_is_kept_and_made_valid():
    import acquisition as acq
    cs = acq.default_channel_settings()
    cs['GREEN'].hdr_n, cs['GREEN'].hdr_step = 3, 8.0
    back = acq.channel_settings_from_dict(acq.channel_settings_to_dict(cs))
    assert (back['GREEN'].hdr_n, back['GREEN'].hdr_step) == (3, 8.0)
    assert back['BF'].hdr_n == 1
    assert acq.hdr_setting(7, 'x') == (1, 16.0)
    # Never for the Autofocus channel.
    d = acq.channel_settings_to_dict(cs)
    d[acq.AF_CHANNEL]['hdr_n'] = 2
    assert acq.channel_settings_from_dict(d)[acq.AF_CHANNEL].hdr_n == 1


def test_the_camera_report_lists_what_the_camera_has():
    import camera_report
    lines = camera_report.report_lines(_Active())
    text = '\n'.join(lines)
    assert 'daA3840-45um' in text
    row = next(x for x in lines if 'BslConversionGainMode' in x)
    assert '[yes]' in row and 'Low' in row
    assert '[ no]' in next(x for x in lines if 'SequencerMode' in x)


def test_merged_images_are_shown_on_a_log_curve():
    img = np.array([[0, 64, 4095, 65535]], np.uint16)
    d = hdr.for_display(img, 4095)
    assert d[0, 0] == 0 and d[0, -1] == 4095
    assert d[0, 1] > 0.08 * 4095     # 4 counts of the short exposure: visible
    assert np.all(np.diff(d[0].astype(int)) > 0)


def test_round_time_counts_every_exposure_of_the_bracket():
    assert hdr.total_ms(100, 1, 16) == 100
    assert hdr.total_ms(100, 2, 4) == 500
    assert hdr.total_ms(10, 3, 8) == 10 + 80 + 640


def test_the_review_does_not_call_a_bracket_s_short_exposure_too_dark():
    import run_review
    m = {'saturated_pct': 0.0, 'max': 150.0, 'top': 4095}
    assert any('VERY DARK' in w for w in run_review.warnings(m))
    assert not run_review.warnings(m, extend=16.0)
