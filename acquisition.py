"""Acquisition engine for the custom LumaViewPro app.

Hardware orchestration and processing that sits between the stock Etaluma
drivers (pyloncamera / ledboard / motorboard) and the Kivy UI:

- per-channel settings (exposure, gain, LED power, chromatic Z offset,
  z-stack configuration)
- autofocus (contrast sweep over a user-defined top/bottom range)
- focus surface map anchored to an autofocus reference point, updated
  per cycle
- shading (flat-field) correction: capture per channel, apply live
- tile scans (grid snake or center-out spiral) with stitching
- z-stacks per channel

All motion and acquisition helpers are blocking and must be called from a
worker thread, never the UI thread. ``AcquisitionWorker`` provides that
thread with cancel support and status callbacks.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass, field, asdict

import numpy as np

import experiment

try:
    import cv2
except Exception:  # pragma: no cover - opencv is in requirements
    cv2 = None

try:
    import tifffile
except Exception:  # pragma: no cover
    tifffile = None


# Channels with an LED (official Etaluma designations / board indices).
CHANNELS = ['BF', 'PC', 'DF', 'BLUE', 'GREEN', 'RED']
LED_CHANNEL_MAP = {'BLUE': 0, 'GREEN': 1, 'RED': 2, 'BF': 3, 'PC': 4, 'DF': 5}
# The Autofocus channel: not a light of its own and never imaged. It is
# the ONE channel autofocus runs in, with its own light (any of CHANNELS),
# exposure, gain, LED current and binning, so that it can be bright,
# binned and short whatever the imaged colours need.
AF_CHANNEL = 'AF'
AF_BINNINGS = (1, 2, 4, 8)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
# The settings file that lives with the program: the starting point for a
# Windows account that has no settings of its own yet. Only the account
# that installed the program can write there.
SHARED_SETTINGS_PATH = os.path.join(APP_DIR, 'data',
                                    'lvp_custom_settings.json')


def user_data_dir() -> str:
    """This Windows account's own LumaViewPro folder (roaming profile)."""
    base = os.environ.get('APPDATA') or os.path.expanduser('~')
    return os.path.join(base, 'LumaViewPro')


def user_documents_dir() -> str:
    """Where this account's data goes when no folder has been chosen and
    the program folder cannot be written to."""
    return os.path.join(os.path.expanduser('~'), 'Documents', 'LumaViewPro')


def dir_writable(path: str) -> bool:
    """True when files can be created in ``path`` (made if missing)."""
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, f'.write_test_{os.getpid()}')
        with open(probe, 'w'):
            pass
        os.remove(probe)
        return True
    except Exception:
        return False


# Every account keeps its own settings. LUMAVIEW_SETTINGS overrides the
# place (the simulator points it at its own copy of the data folder).
SETTINGS_PATH = os.environ.get('LUMAVIEW_SETTINGS') or \
    os.path.join(user_data_dir(), 'settings.json')
# The GENERAL shading references of the microscope, one folder per lens:
# set by the account that may write to the program folder (the
# administrator of the microscope), read by everyone.
SHADING_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'data', 'shading')
# Every account's OWN reference sets (for a sample, a dish, ...), per lens:
# <this>/<lens>/<set name>/. They come before the general ones.
USER_SHADING_DIR = os.path.join(user_data_dir(), 'shading')


def _pixel_format_bits(pixel_format: str) -> int:
    """Significant bits for a GenICam mono pixel format name."""
    digits = ''.join(ch for ch in pixel_format if ch.isdigit())
    try:
        return int(digits)
    except ValueError:
        return 8


@dataclass
class ZStackConfig:
    enabled: bool = False
    range_um: float = 50.0     # total range, centered on the focus position
    step_um: float = 5.0


@dataclass
class ChannelSettings:
    exposure_ms: float = 20.0
    gain_db: float = 0.0
    led_power: int = 50        # value sent on the wire: LED{ch}_{value} (mA)
    enabled: bool = False      # include in protocols - must be actively set
    z_offset_um: float = 0.0   # chromatic aberration compensation
    zstack: ZStackConfig = field(default_factory=ZStackConfig)
    # The Autofocus channel only: which light it uses, and how many
    # pixels a side are summed into one (1, 2, 4 or 8).
    source: str = ''
    binning: int = 1
    # The Autofocus channel only: its own exposure (ms), gain (dB) and LED
    # current for each light it has been used with, {light: [e, g, led]}.
    lights: dict = field(default_factory=dict)
    # Extended dynamic range (hdr.py): 1 = off, 2 or 3 exposures, each
    # ``hdr_step`` x longer than the one before (exposure_ms the shortest).
    hdr_n: int = 1
    hdr_step: float = 16.0


def led_channel(channel: str, settings: ChannelSettings | None) -> str:
    """The light a channel is lit with: itself, or for the Autofocus
    channel the light chosen for it."""
    if channel != AF_CHANNEL:
        return channel
    src = getattr(settings, 'source', '') if settings is not None else ''
    return src if src in CHANNELS else 'BF'


def bin_sum(img: np.ndarray, n: int, top: int | None = None) -> np.ndarray:
    """``img`` with every ``n`` x ``n`` block of pixels summed into one
    (the sum is cut off at ``top``, the camera's full scale, or at what
    the data type holds). Four pixels summed are four times as bright, so
    the exposure can be a quarter as long for the same picture."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        return img
    if img is None or n <= 1 or getattr(img, 'ndim', 0) != 2:
        return img
    h, w = (img.shape[0] // n) * n, (img.shape[1] // n) * n
    if h == 0 or w == 0:
        return img
    s = img[:h, :w].reshape(h // n, n, w // n, n).sum(axis=(1, 3),
                                                      dtype=np.uint32)
    if np.issubdtype(img.dtype, np.integer):
        full = int(np.iinfo(img.dtype).max)
        top = full if top is None else min(int(top), full)
        return np.minimum(s, top).astype(img.dtype)
    return s.astype(img.dtype)


def imaging_binning(cs: dict) -> int:
    """The binning of the imaged colours (one value for all of them)."""
    b = getattr(cs.get(CHANNELS[0]), 'binning', 1)
    return b if b in AF_BINNINGS else 1


def set_imaging_binning(cs: dict, n: int) -> int:
    """Every imaged colour gets the same binning, so that all the images
    of a protocol have one size and one pixel size. The Autofocus channel
    keeps its own. Returns the binning set."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = 1
    n = n if n in AF_BINNINGS else 1
    for ch in CHANNELS:
        if ch in cs:
            cs[ch].binning = n
    return n


def af_use_light(cs: dict, light: str, min_ms: float = 0.02,
                 max_ms: float = 1000.0) -> bool:
    """The Autofocus channel changes to ``light``. Its exposure, gain and
    LED current for the light it leaves are kept, and those it last had
    with the new light come back. With a light it has not used yet it
    starts from that colour's settings (the exposure shortened by what
    its binning gains): a copy, the colour itself is never changed.
    Returns True when it started from the colour."""
    af = cs[AF_CHANNEL]
    light = light if light in CHANNELS else 'BF'
    old = led_channel(AF_CHANNEL, af)
    af.lights[old] = [af.exposure_ms, af.gain_db, af.led_power]
    kept = af.lights.get(light)
    fresh = True
    if kept is not None and old != light:
        try:
            af.exposure_ms, af.gain_db, af.led_power = (
                float(kept[0]), float(kept[1]), int(kept[2]))
            fresh = False
        except (TypeError, ValueError, IndexError):
            pass
    elif old == light:
        fresh = False
    if fresh:
        src = cs.get(light) or ChannelSettings()
        gain = (max(int(af.binning), 1) / imaging_binning(cs)) ** 2
        af.exposure_ms = float(min(max(src.exposure_ms / gain, min_ms),
                                   max_ms))
        af.gain_db = src.gain_db
        af.led_power = src.led_power
    af.source = light
    return fresh


def adopt_af_channel(cs: dict, source: str, enabled: bool = True) -> None:
    """Settings saved before there was an Autofocus channel: it takes the
    light, exposure, gain and LED current of the colour autofocus ran in
    (unbinned), so autofocus behaves as it did."""
    source = source if source in CHANNELS else 'BF'
    src = cs.get(source) or ChannelSettings()
    cs[AF_CHANNEL] = ChannelSettings(
        exposure_ms=src.exposure_ms, gain_db=src.gain_db,
        led_power=src.led_power, enabled=bool(enabled),
        source=source, binning=1)


def default_channel_settings() -> dict[str, ChannelSettings]:
    defaults = {
        'BF': ChannelSettings(exposure_ms=20.0, led_power=50),
        'PC': ChannelSettings(exposure_ms=30.0, led_power=50),
        'DF': ChannelSettings(exposure_ms=50.0, led_power=100),
        'BLUE': ChannelSettings(exposure_ms=100.0, led_power=100),
        'GREEN': ChannelSettings(exposure_ms=100.0, led_power=100),
        'RED': ChannelSettings(exposure_ms=100.0, led_power=100),
        AF_CHANNEL: ChannelSettings(exposure_ms=5.0, led_power=100,
                                    enabled=True, source='BF', binning=2),
    }
    return defaults


SLIDER_STEPS = 1000.0   # slider position range 0..SLIDER_STEPS


def log_slider_value(pos: float, lo: float, hi: float,
                     zero_at_start: bool = False) -> float:
    """Slider position (0..SLIDER_STEPS) -> value on a log scale lo..hi.

    Exposure and LED current act multiplicatively on brightness, so equal
    slider travel should give equal brightness *ratios*: on a linear
    1-1000 ms slider the whole useful brightfield range (< 5 ms) would sit
    in the first few pixels. With ``zero_at_start`` position 0 is exactly
    0 (e.g. LED off) and the log range starts one step later.
    """
    pos = min(max(float(pos), 0.0), SLIDER_STEPS)
    lo, hi = max(lo, 1e-9), max(hi, lo * 1.000001)
    if zero_at_start:
        if pos <= 0.0:
            return 0.0
        frac = (pos - 1.0) / (SLIDER_STEPS - 1.0)
    else:
        frac = pos / SLIDER_STEPS
    return float(lo * (hi / lo) ** max(frac, 0.0))


def log_slider_pos(value: float, lo: float, hi: float,
                   zero_at_start: bool = False) -> float:
    """Inverse of ``log_slider_value``."""
    lo, hi = max(lo, 1e-9), max(hi, lo * 1.000001)
    if zero_at_start and value <= 0:
        return 0.0
    v = min(max(float(value), lo), hi)
    frac = math.log(v / lo) / math.log(hi / lo)
    if zero_at_start:
        return 1.0 + frac * (SLIDER_STEPS - 1.0)
    return frac * SLIDER_STEPS


def saturation_level(significant_bits: int) -> int:
    return (1 << max(int(significant_bits), 1)) - 1


def saturated_fraction(img: np.ndarray, significant_bits: int) -> float:
    """Fraction of pixels at the sensor's full-scale value (clipped)."""
    if img is None or img.size == 0:
        return 0.0
    return float(np.count_nonzero(img >= saturation_level(significant_bits))
                 / img.size)


def save_settings(payload: dict) -> None:
    """Write this account's settings. Written to a second file first and
    swapped in, so a crash mid-write cannot leave a broken file (which
    would reset every setting at the next launch).

    Windows refuses the write or the swap for a moment while another
    program (virus scanner, indexer) has the file just written open, as
    happens when two settings are changed in quick succession; it is
    tried again for up to half a second before the failure is reported."""
    os.makedirs(os.path.dirname(SETTINGS_PATH), exist_ok=True)
    tmp = SETTINGS_PATH + '.tmp'
    text = json.dumps(payload, indent=2)
    for attempt in range(10):
        try:
            with open(tmp, 'w', encoding='utf-8') as f:
                f.write(text)
            os.replace(tmp, SETTINGS_PATH)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.05)


def load_settings() -> dict:
    """This account's settings; an account without any starts from the
    settings stored with the program (instrument set-up, channels), minus
    the folders, which are each user's own choice."""
    try:
        with open(SETTINGS_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        pass
    if os.path.abspath(SETTINGS_PATH) == os.path.abspath(SHARED_SETTINGS_PATH):
        return {}
    try:
        with open(SHARED_SETTINGS_PATH, 'r', encoding='utf-8') as f:
            d = json.load(f)
    except Exception:
        return {}
    # The account that owns the program folder is the one whose settings
    # these were: it keeps everything. Anyone else chooses their own.
    if not dir_writable(os.path.dirname(SHARED_SETTINGS_PATH)):
        d.pop('output_dir', None)
        d.pop('protocol_dir', None)
    return d


class ScopeHW:
    """Thread-safe facade over the stock camera / LED / stage drivers."""

    def __init__(self, camera=None, led=None, stage=None):
        self.camera = camera
        self.led = led
        self.stage = stage
        self.lock = threading.RLock()
        self.active_channel: str | None = None
        self.active_led: str | None = None     # the light that is on
        # Frames are handed out with soft_bin x soft_bin pixels summed
        # into one (the Autofocus channel's binning; 1 for every colour).
        self.soft_bin: int = 1
        self.soft_bin_top: int | None = None   # full scale of the camera
        self.idle_fps: float | None = None     # the cap while nothing is taken

    # ------------------------------------------------------------- LEDs

    def leds_off(self) -> None:
        with self.lock:
            if self.led is not None and getattr(self.led, 'driver', False):
                try:
                    self.led.exchange_command('LEDS_OFF')
                except Exception:
                    pass
            self.active_channel = None
            self.active_led = None
            self.soft_bin = 1

    def led_on(self, channel: str, power: int,
               source: str | None = None) -> None:
        """``source``: the light to use when the channel is not a light
        itself (the Autofocus channel)."""
        with self.lock:
            if self.led is None or not getattr(self.led, 'driver', False):
                return
            light = source or channel
            idx = LED_CHANNEL_MAP.get(light, 3)
            try:
                if channel != self.active_channel or light != self.active_led:
                    # Switching channel: everything else off first.
                    self.led.exchange_command('LEDS_OFF')
                    self.led.exchange_command('LEDS_ENT')
                # Same channel (e.g. a slider drag): just change the
                # current - no off/on flash between steps.
                self.led.exchange_command(f'LED{idx}_{int(round(power))}')
                self.active_channel = channel
                self.active_led = light
            except Exception:
                self.active_channel = None   # unknown state: resync next time
                self.active_led = None

    # ----------------------------------------------------------- camera

    def camera_limits(self) -> tuple[float, float, float, float]:
        """(exposure_min_ms, exposure_max_ms, gain_min_db, gain_max_db) the
        camera actually accepts; conservative defaults without a camera."""
        exp_lo, exp_hi, g_lo, g_hi = 0.02, 1000.0, 0.0, 24.0
        cam = self.camera
        prof = getattr(cam, 'profile', None)
        try:
            v = getattr(prof, 'exposure_min_us', None)
            if v:
                exp_lo = float(v) / 1000.0
            v = getattr(prof, 'exposure_max_us', None)
            if v:
                exp_hi = float(v) / 1000.0
        except Exception:
            pass
        try:   # the driver refuses anything above its own cap
            exp_hi = min(exp_hi, float(getattr(cam, 'max_exposure', exp_hi)))
        except Exception:
            pass
        try:
            g = getattr(prof, 'gain', None)
            if g is not None and g.total_max_db is not None:
                g_lo = float(g.total_min_db or 0.0)
                g_hi = float(g.total_max_db)
        except Exception:
            pass
        exp_lo = max(exp_lo, 0.001)
        return exp_lo, max(exp_hi, exp_lo * 2), g_lo, max(g_hi, g_lo + 1.0)

    def camera_auto_state(self) -> dict[str, str]:
        """{'GainAuto': ..., 'ExposureAuto': ...} as the camera reports
        them right now ('Off' / 'Once' / 'Continuous'); empty when they
        cannot be read."""
        out = {}
        cam = self.camera
        node_owner = getattr(cam, 'active', None)
        if not node_owner:
            return out
        for name in ('GainAuto', 'ExposureAuto'):
            try:
                out[name] = str(getattr(node_owner, name).GetValue())
            except Exception:
                pass
        return out

    def ensure_manual_exposure(self) -> bool:
        """Force the camera's auto gain / auto exposure OFF and verify it.

        While either runs, the camera overwrites the exposure and gain the
        user sets, so sliders appear not to work. The driver turns them
        off at connect but only logs if that fails; this re-asserts and
        reads back. Returns True when both read back 'Off' (or the camera
        has no such nodes)."""
        with self.lock:
            state = self.camera_auto_state()
            if all(v == 'Off' for v in state.values()):
                return True
            cam = self.camera
            try:
                cam.auto_gain(state=False)
            except Exception:
                pass
            for name in ('GainAuto', 'ExposureAuto'):
                if self.camera_auto_state().get(name, 'Off') != 'Off':
                    try:
                        getattr(cam.active, name).SetValue('Off')
                    except Exception:
                        pass
            return all(v == 'Off' for v in self.camera_auto_state().values())

    def apply_camera_settings(self, settings: ChannelSettings) -> None:
        with self.lock:
            cam = self.camera
            if cam is None or not getattr(cam, 'active', False):
                return
            self.ensure_manual_exposure()
            try:
                cam.exposure_t(float(settings.exposure_ms))
            except Exception:
                pass
            try:
                cam.gain(float(settings.gain_db))
            except Exception:
                pass

    def set_channel(self, channel: str | None,
                    settings: ChannelSettings | None = None) -> None:
        """Make ``channel`` live (LED + camera settings), or all off."""
        with self.lock:
            if channel is None:
                self.leds_off()
                return
            if settings is not None:
                self.apply_camera_settings(settings)
            n = getattr(settings, 'binning', 1) if settings is not None else 1
            n = n if n in AF_BINNINGS else 1
            if n > 1:
                self.soft_bin_top = saturation_level(self.significant_bits())
            self.soft_bin = n
            self.led_on(channel, settings.led_power if settings else 50,
                        source=led_channel(channel, settings))
            if self.led is None or not getattr(self.led, 'driver', False):
                self.active_channel = channel   # no LED board: track anyway

    def grab_fresh(self, timeout_s: float = 3.0) -> np.ndarray | None:
        """Block for a genuinely new frame; returns a copy or None.
        The camera grab happens OUTSIDE the hardware lock so position
        polling and UI reads stay responsive during sweeps."""
        with self.lock:
            cam = self.camera
        if cam is None or not getattr(cam, 'active', False):
            return None
        try:
            ok, _ = cam.grab_new_capture(timeout_s)
        except Exception:
            return None
        if not ok:
            return None
        arr = getattr(cam, 'array', None)
        if isinstance(arr, np.ndarray) and arr.size > 0:
            n = getattr(self, 'soft_bin', 1)
            if n > 1:
                return bin_sum(arr, n, getattr(self, 'soft_bin_top', None))
            return arr.copy()
        return None

    def grab_settled(self, settle_s: float = 0.0,
                     timeout_s: float = 3.0) -> np.ndarray | None:
        if settle_s > 0:
            time.sleep(settle_s)
        # First fresh frame may predate settings taking effect; use second.
        self.grab_fresh(timeout_s)
        return self.grab_fresh(timeout_s)

    def grab_channel(self, settings: ChannelSettings, settle_s: float = 0.0
                     ) -> tuple[np.ndarray | None, dict | None]:
        """One image of the colour that is lit, with the colour's
        settings: a plain frame, or with extended dynamic range on
        (``settings.hdr_n`` > 1) one merged from a bracket of exposures
        (``hdr.merge``). Returns (frame, info); info is None for a plain
        frame, else the exposures, measured ratios, ``scale`` and the
        exposure a stored value corresponds to (``equivalent_ms``). The
        camera's exposure is put back afterwards."""
        n = int(getattr(settings, 'hdr_n', 1) or 1)
        if n <= 1:
            return self.grab_settled(settle_s=settle_s), None
        import hdr
        _, hi_ms, _, _ = self.camera_limits()
        base = float(settings.exposure_ms)
        exps = hdr.exposures(base, n, float(getattr(settings, 'hdr_step',
                                                    16.0)), hi_ms)
        if len(exps) < 2:
            return self.grab_settled(settle_s=settle_s), None
        top = saturation_level(self.significant_bits())
        frames = []
        cam = self.camera
        try:
            for k, e in enumerate(exps):
                if k:
                    with self.lock:
                        try:
                            cam.exposure_t(float(e))
                        except Exception:
                            return None, None
                # Two frames' read-out: the first may have started before
                # the exposure changed (grab_settled throws it away).
                f = self.grab_settled(settle_s=settle_s if k == 0 else 0.0,
                                      timeout_s=max(3.0, 2.5 * e / 1000.0
                                                    + 1.0))
                if f is None:
                    return None, None
                frames.append(f)
        finally:
            with self.lock:
                try:
                    if cam is not None and getattr(cam, 'active', False):
                        cam.exposure_t(base)
                except Exception:
                    pass
        img, info = hdr.merge(frames, exps, top)
        info['equivalent_ms'] = round(base * info['scale'], 4)
        return img, info

    # ------------------------------------------------- conversion gain

    def conversion_gain_modes(self) -> list[str]:
        """The sensor's conversion gain modes the camera offers ('Low' =
        wide dynamic range, 'High' = low noise), empty when it has none
        (Basler's ``BslConversionGainMode``)."""
        with self.lock:
            cam = self.camera
            try:
                node = cam.active.BslConversionGainMode
                return [str(s) for s in node.GetSymbolics()]
            except Exception:
                return []

    def conversion_gain(self) -> str | None:
        with self.lock:
            try:
                return str(self.camera.active.BslConversionGainMode.GetValue())
            except Exception:
                return None

    def set_conversion_gain(self, mode: str) -> bool:
        """Set the sensor's conversion gain; True when it reads back as
        set. The camera stops grabbing for the change (the stock driver's
        ``update_camera_config``), as for the pixel format."""
        if mode not in self.conversion_gain_modes():
            return False
        with self.lock:
            cam = self.camera
            try:
                ctx = getattr(cam, 'update_camera_config', None)
                if ctx is not None:
                    with ctx():
                        cam.active.BslConversionGainMode.SetValue(mode)
                else:
                    cam.active.BslConversionGainMode.SetValue(mode)
            except Exception:
                return False
        return self.conversion_gain() == mode

    def grab_next(self, timeout_s: float = 3.0) -> np.ndarray | None:
        """The next frame the camera has that was not handed out yet: the
        one waiting if there is one, else the one being taken. Unlike
        ``grab_fresh`` it does not throw a waiting frame away, so frames
        taken one after the other come at the camera's own rate. Only for
        an unchanged light and position (a waiting frame was exposed
        before the call)."""
        with self.lock:
            cam = self.camera
        if cam is None or not getattr(cam, 'active', False):
            return None
        q = getattr(getattr(cam, 'cam_image_handler', None),
                    '_frame_queue', None)
        if q is None:
            return self.grab_fresh(timeout_s)
        try:
            ok, arr, _ = q.get(block=True, timeout=timeout_s)
        except Exception:
            return None
        if not ok or not isinstance(arr, np.ndarray) or arr.size == 0:
            return None
        n = getattr(self, 'soft_bin', 1)
        if n > 1:
            return bin_sum(arr, n, getattr(self, 'soft_bin_top', None))
        return arr.copy()

    # ------------------------------------------- lines the camera reads

    def frame_lines(self) -> int | None:
        """How many lines (rows) the camera reads per frame, or None when
        the camera cannot say."""
        with self.lock:
            cam = self.camera
            try:
                return int(cam.active.Height.GetValue())
            except Exception:
                return None

    def set_frame_lines(self, lines: int) -> int | None:
        """Have the camera read ``lines`` rows per frame, a strip centred
        on the sensor (fewer rows = a higher frame rate; the width is not
        changed). Returns the number of rows it now reads (rounded to what
        the camera takes), or None when the camera cannot do it.

        Not the stock ``set_frame_size``: that one takes its upper limit
        with the offset of the strip in use, so it cannot grow a strip
        back to the full frame."""
        with self.lock:
            cam = self.camera
            try:
                node = cam.active.Height
                with cam.update_camera_config():
                    try:
                        cam.active.OffsetY.SetValue(cam.active.OffsetY.GetMin())
                    except Exception:
                        pass
                    lo, hi = int(node.GetMin()), int(node.GetMax())
                    step = max(int(node.GetInc()), 1)
                    want = min(max(int(lines), lo), hi)
                    want = lo + (want - lo) // step * step
                    node.SetValue(int(want))
                    try:
                        cam.active.BslCenterY.Execute()
                    except Exception:
                        try:
                            off = cam.active.OffsetY
                            inc = max(int(off.GetInc()), 1)
                            off.SetValue((hi - want) // 2 // inc * inc)
                        except Exception:
                            pass
                try:
                    cam.cam_image_handler.reset()
                except Exception:
                    pass
                return int(node.GetValue())
            except Exception:
                self._keep_grabbing(cam)
                return None

    def frame_rows(self) -> tuple[int, int] | None:
        """(first line on the sensor, number of lines) the camera reads
        now, or None when the camera cannot say."""
        with self.lock:
            cam = self.camera
            try:
                return (int(cam.active.OffsetY.GetValue()),
                        int(cam.active.Height.GetValue()))
            except Exception:
                return None

    def set_frame_rows(self, top: int, lines: int) -> tuple[int, int] | None:
        """Have the camera read ``lines`` rows from sensor line ``top`` on
        (a region of interest that is not in the middle). The camera takes
        both in its own steps: what is returned, (first line, lines), is
        what it reads now and holds all of what was asked for wherever the
        sensor allows. None when the camera cannot do it. Back to the full
        frame with ``set_frame_lines``."""
        with self.lock:
            cam = self.camera
            try:
                h_node, o_node = cam.active.Height, cam.active.OffsetY
                with cam.update_camera_config():
                    o_node.SetValue(o_node.GetMin())
                    lo, hi = int(h_node.GetMin()), int(h_node.GetMax())
                    h_inc = max(int(h_node.GetInc()), 1)
                    o_inc = max(int(o_node.GetInc()), 1)
                    o_lo = int(o_node.GetMin())
                    # The first line down to a step, the number of lines
                    # up to one, so that nothing asked for is left out.
                    first = o_lo + max(int(top) - o_lo, 0) // o_inc * o_inc
                    end = max(int(top), first) + max(int(lines), 1)
                    want = min(max(end - first, lo), hi)
                    want = min(lo + -(-(want - lo) // h_inc) * h_inc,
                               lo + (hi - lo) // h_inc * h_inc)
                    h_node.SetValue(int(want))
                    first = min(first, int(o_node.GetMax()) // o_inc * o_inc)
                    o_node.SetValue(int(first))
                try:
                    cam.cam_image_handler.reset()
                except Exception:
                    pass
                return int(o_node.GetValue()), int(h_node.GetValue())
            except Exception:
                self._keep_grabbing(cam)
                return None

    @staticmethod
    def _keep_grabbing(cam) -> None:
        """After a change of the camera's frame that failed part-way: the
        stock driver stops the camera for the change and only starts it
        again when nothing went wrong."""
        try:
            if not cam.active.IsGrabbing():
                cam.start_grabbing()
        except Exception:
            pass

    # Heights tried when the lines asked for are few: below some number of
    # lines this camera is no faster but SLOWER (20 lines gave the 38
    # frames a second of the full frame, 100 and 178 lines gave 184).
    TALLER_LINES = (32, 48, 64, 96, 128, 192, 256)

    def set_frame_rows_fastest(self, top: int, lines: int,
                               within: tuple[int, int]
                               ) -> tuple[int, int, float | None] | None:
        """As ``set_frame_rows``, but with the number of lines the camera
        is fastest at: the lines asked for or, when the camera says it
        gives more frames a second with more lines, the fewest lines that
        give that, around the ones asked for and inside ``within`` (first
        line, lines: the full frame). Returns (first line, lines, frames a
        second or None), or None when the camera cannot do it."""
        w_top, w_lines = int(within[0]), int(within[1])
        tried = []
        self.rows_tried = []
        for n in (int(lines),) + tuple(h for h in self.TALLER_LINES
                                       if int(lines) < h <= w_lines):
            t = int(top) - (n - int(lines)) // 2
            t = min(max(t, w_top), w_top + w_lines - n)
            got = self.set_frame_rows(t, n)
            if got is None:
                break
            fps = self.camera_frame_rate()
            if fps is None:
                return got + (None,)        # no way to compare: as asked
            tried.append((t, n, fps))
        # For the record of the recording: (first line, lines, frames/s).
        self.rows_tried = [(t, n, round(f, 2)) for t, n, f in tried]
        if not tried:
            return None
        best = max(f for _, _, f in tried)
        t, n, _ = next(c for c in tried if c[2] >= 0.98 * best)
        got = self.set_frame_rows(t, n)
        if got is None:
            return None
        return got + (self.camera_frame_rate(),)

    def camera_frame_rate(self) -> float | None:
        """Frames a second the camera says it gives with its settings as
        they are (lines, exposure), or None."""
        with self.lock:
            cam = self.camera
            for name in ('ResultingFrameRate', 'BslResultingAcquisitionFrameRate',
                         'ResultingFrameRateAbs'):
                try:
                    return float(getattr(cam.active, name).GetValue())
                except Exception:
                    continue
            return None

    def camera_temperatures(self) -> tuple[dict, str | None]:
        """({sensor: degrees C}, the camera's temperature state or None),
        read from the camera (``DeviceTemperatureSelector`` /
        ``DeviceTemperature``, ``TemperatureState`` or
        ``BslTemperatureStatus``); ({}, None) when it has none. Never raises:
        a reading that fails is simply not there (``camera_temp``)."""
        temps: dict = {}
        state = None
        with self.lock:
            cam = self.camera
            active = getattr(cam, 'active', None) if cam is not None else None
            if not active:
                return temps, state
            try:
                nm = active.GetNodeMap()
            except Exception:
                return temps, state

            def node(name):
                try:
                    return nm.GetNode(name)
                except Exception:
                    return None
            sel, val = node('DeviceTemperatureSelector'), node('DeviceTemperature')
            if val is not None:
                names = []
                if sel is not None:
                    try:
                        names = list(sel.GetSymbolics())
                    except Exception:
                        names = []
                try:
                    was = sel.GetValue() if sel is not None else None
                except Exception:
                    was = None
                for name in names or [None]:
                    try:
                        if name is not None:
                            sel.SetValue(name)
                        temps[name or 'Camera'] = float(val.GetValue())
                    except Exception:
                        continue
                if was is not None and names:
                    try:
                        sel.SetValue(was)
                    except Exception:
                        pass
            for name in ('TemperatureState', 'BslTemperatureStatus'):
                n = node(name)
                if n is None:
                    continue
                try:
                    state = str(n.GetValue())
                    break
                except Exception:
                    continue
        return temps, state

    def set_idle_frame_rate(self, fps: float | None) -> bool:
        """Cap the camera's frame rate at ``fps`` while nothing is taken
        (it free-runs at full speed otherwise, and warms up), or take the
        cap off again (None). True when the camera took it."""
        with self.lock:
            cam = self.camera
            active = getattr(cam, 'active', None) if cam is not None else None
            if not active:
                return False
            try:
                if fps:
                    active.AcquisitionFrameRateEnable.Value = True
                    active.AcquisitionFrameRate.Value = float(fps)
                else:
                    active.AcquisitionFrameRateEnable.Value = False
                self.idle_fps = float(fps) if fps else None
                return True
            except Exception:
                return False

    def significant_bits(self) -> int:
        with self.lock:
            cam = self.camera
            if cam is None or not getattr(cam, 'active', False):
                return 8
            try:
                return _pixel_format_bits(cam.get_pixel_format())
            except Exception:
                return 8

    # ------------------------------------------------------------ stage

    def stage_ok(self) -> bool:
        return self.stage is not None and getattr(self.stage, 'driver', False)

    def get_pos(self) -> tuple[float, float, float]:
        """Current (x, y, z) in um."""
        with self.lock:
            if not self.stage_ok():
                return (0.0, 0.0, 0.0)
            try:
                return (float(self.stage.current_pos('X')),
                        float(self.stage.current_pos('Y')),
                        float(self.stage.current_pos('Z')))
            except Exception:
                return (0.0, 0.0, 0.0)

    def _wait_axis(self, axis: str, timeout_s: float = 30.0) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                if self.stage.target_status(axis):
                    return True
            except Exception:
                return False
            time.sleep(0.02)
        return False

    def move_xy(self, x_um: float, y_um: float, wait: bool = True) -> None:
        """Vector move: both axis targets are written back-to-back so X and
        Y travel simultaneously (straight diagonal), then wait for both."""
        with self.lock:
            if not self.stage_ok():
                return
            try:
                self.stage.move_abs_pos('X', float(x_um))
                self.stage.move_abs_pos('Y', float(y_um))
            except Exception:
                return
        if wait:
            self._wait_axis('X')
            self._wait_axis('Y')

    def move_xy_rel(self, dx_um: float, dy_um: float, wait: bool = True) -> None:
        """Relative vector move along (dx, dy): targets computed first, then
        written together so the path is a straight line, not X-then-Y."""
        with self.lock:
            if not self.stage_ok():
                return
            try:
                tx = float(self.stage.target_pos('X')) + float(dx_um)
                ty = float(self.stage.target_pos('Y')) + float(dy_um)
                self.stage.move_abs_pos('X', tx)
                self.stage.move_abs_pos('Y', ty)
            except Exception:
                return
        if wait:
            self._wait_axis('X')
            self._wait_axis('Y')

    def xy_arrived(self, tol_um: float = 1.0, timeout_s: float = 10.0) -> bool:
        """Wait until the stage itself reports X and Y at their targets
        (actual position against target, not only the status flag, which
        can still say "arrived" for an instant after a new target is
        written). True when it got there."""
        deadline = time.time() + timeout_s
        while True:
            try:
                with self.lock:
                    if not self.stage_ok():
                        return False
                    off = max(abs(float(self.stage.current_pos(a))
                                  - float(self.stage.target_pos(a)))
                              for a in ('X', 'Y'))
            except Exception:
                return False
            if off <= tol_um:
                return True
            if time.time() >= deadline:
                return False
            time.sleep(0.03)

    def move_z(self, z_um: float, wait: bool = True) -> None:
        with self.lock:
            if not self.stage_ok():
                return
            try:
                self.stage.move_abs_pos('Z', float(z_um))
            except Exception:
                return
        if wait:
            self._wait_axis('Z')

    def move_rel(self, axis: str, um: float, wait: bool = True) -> None:
        with self.lock:
            if not self.stage_ok():
                return
            try:
                self.stage.move_rel_pos(axis, float(um))
            except Exception:
                return
        if wait:
            self._wait_axis(axis)

    def park(self, timeout_s: float = 30.0,
             lock_timeout_s: float = 5.0) -> bool:
        """Leave the microscope ready for the next user: objective lowered
        all the way first and confirmed down (so nothing can catch during
        the XY move), then the stage at the center of its travel, where
        the objectives are easiest to reach. The stage is not moved if
        the objective cannot be confirmed down."""
        if not self.stage_ok():
            return False
        # Never wait forever for a lock held by a stuck hardware thread:
        # give up, and the park guard process parks after we exit.
        if not self.lock.acquire(timeout=lock_timeout_s):
            return False
        try:
            import park_guard
            return park_guard.park(self.stage, timeout_s=timeout_s)
        finally:
            self.lock.release()

    def xy_settled(self) -> bool:
        """True when neither X nor Y is still travelling to its target."""
        if not self.stage_ok():
            return True
        try:
            return bool(self.stage.target_status('X')) and \
                bool(self.stage.target_status('Y'))
        except Exception:
            return True

    def get_pos_now(self, lock_timeout_s: float = 1.0):
        """(x, y, z) read from the stage right now, or None when the
        stage is busy or not connected (never blocks for long)."""
        if not self.stage_ok():
            return None
        if not self.lock.acquire(timeout=lock_timeout_s):
            return None
        try:
            return (float(self.stage.current_pos('X')),
                    float(self.stage.current_pos('Y')),
                    float(self.stage.current_pos('Z')))
        except Exception:
            return None
        finally:
            self.lock.release()

    def home_and_center(self, status_cb=None) -> bool:
        """Startup calibration: objective fully lowered, XY homed against
        the limit switches, then stage moved to the center position."""
        def _status(msg):
            if status_cb:
                status_cb(msg)
        if not self.stage_ok():
            _status('Stage not connected - skipping calibration')
            return False
        with self.lock:
            try:
                _status('Calibrating: lowering objective (Z home)...')
                self.stage.zhome()
                _status('Calibrating: homing XY to limit switches...')
                self.stage.xyhome()  # firmware homes Z first, then X and Y
            except Exception as e:
                _status(f'Homing failed: {e}')
                return False
        # xyhome blocks until the firmware replies 'XYZ home complete'
        with self.lock:
            try:
                _status('Calibrating: moving stage to center...')
                self.stage.xycenter()
            except Exception as e:
                _status(f'Centering failed: {e}')
                return False
        self._wait_axis('X', 60.0)
        self._wait_axis('Y', 60.0)
        _status('Stage calibrated (homed and centered)')
        return True


# ---------------------------------------------------------------- focus

FLUOR_CHANNELS = {'BLUE', 'GREEN', 'RED'}


def _prep_focus_img(img: np.ndarray) -> np.ndarray:
    """Center crop + downsample + denoise for focus scoring."""
    h, w = img.shape[:2]
    s = img[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    if s.shape[0] > 512:
        f = s.shape[0] // 512 + 1
        s = s[::f, ::f]
    s = s.astype(np.float32)
    if cv2 is not None:
        s = cv2.GaussianBlur(s, (5, 5), 0)   # kill shot noise before gradients
    return s


def focus_metric(img: np.ndarray, mode: str = 'transmitted') -> float:
    """Sharpness score (higher = sharper).

    transmitted: Tenengrad (mean squared Sobel magnitude) - strong for
    BF/PC/DF detail. fluor: normalized variance (var/mean) - robust to the
    shot noise and intensity changes of fluorescence imaging. Both operate
    on a denoised center crop.
    """
    if img is None or img.size == 0:
        return 0.0
    s = _prep_focus_img(img)
    if cv2 is None:
        gy, gx = np.gradient(s)
        return float((gx * gx + gy * gy).mean())
    if mode == 'fluor':
        m = float(s.mean())
        return float(s.var() / (m + 1e-3))
    sx = cv2.Sobel(s, cv2.CV_32F, 1, 0)
    sy = cv2.Sobel(s, cv2.CV_32F, 0, 1)
    return float((sx * sx + sy * sy).mean())


def make_focus_template(img: np.ndarray) -> np.ndarray | None:
    """Reference descriptor of a user-approved in-focus view."""
    if img is None or img.size == 0:
        return None
    return _prep_focus_img(img)


def template_score(img: np.ndarray, tpl: np.ndarray) -> float:
    """Normalized cross-correlation (-1..1) against the stored in-focus
    reference - peaks exactly where the image looks like the marked focus."""
    s = _prep_focus_img(img)
    if cv2 is not None and s.shape != tpl.shape:
        s = cv2.resize(s, (tpl.shape[1], tpl.shape[0]))
    elif s.shape != tpl.shape:
        return 0.0
    a = s - s.mean()
    b = tpl - tpl.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float((a * b).sum() / denom)


# An autofocus whose image is more saturated than this is refused (owner,
# 2026-12-22: a saturated picture has no contrast where it is white, so
# the focus found would be wrong; the protocol keeps its last good focus).
AF_SAT_LIMIT = 0.02


class AFSaturated(RuntimeError):
    """The Autofocus channel's image is saturated: no autofocus with it."""


def af_settings_text(settings: 'ChannelSettings', channel: str = 'AF') -> str:
    """'GREEN light, 2x2 binned, 14 ms, 11.1 dB, LED 307 mA'."""
    b = max(int(getattr(settings, 'binning', 1) or 1), 1)
    return (f'{led_channel(channel, settings)} light, {b}x{b} binned, '
            f'{float(settings.exposure_ms):g} ms, {float(settings.gain_db):g} dB, '
            f'LED {int(settings.led_power)} mA')


def af_check_saturation(hw: 'ScopeHW', settings: 'ChannelSettings',
                        channel: str = 'AF', limit: float = AF_SAT_LIMIT) -> float:
    """One image with the autofocus settings as they are set (lit by the
    caller): its saturated fraction; raises AFSaturated over ``limit``."""
    timeout = max(3.0, 2.5 * float(settings.exposure_ms) / 1000.0 + 1.0)
    grab = getattr(hw, 'grab_settled', None)
    frame = grab(0.0, timeout) if grab is not None else hw.grab_fresh(timeout)
    if frame is None:
        return 0.0
    bits = getattr(hw, 'significant_bits', None)
    bits = bits() if bits is not None else (8 if frame.dtype == np.uint8 else 12)
    sat = saturated_fraction(frame, bits)
    if sat > limit:
        raise AFSaturated(
            f'AUTOFOCUS NOT RUN: its image is {100.0 * sat:.1f} % saturated with the '
            f'Autofocus channel as set ({af_settings_text(settings, channel)}). Show the '
            f'Autofocus channel (AUTOFOCUS panel) and lower its exposure, gain or LED, '
            f'or use "Autofocus = this live image" on a colour that looks right')
    return sat


@dataclass
class AutofocusConfig:
    z_bottom_um: float = 0.0
    z_top_um: float = 200.0
    step_um: float = 10.0
    channel: str = 'BF'
    settle_s: float = 0.05


def _af_measure(hw, z, settle_s, pos_cb, scorer):
    hw.move_z(z)
    if pos_cb:
        pos_cb(z)
    if settle_s > 0:
        time.sleep(settle_s)
    frame = hw.grab_fresh(2.0)
    return scorer(frame) if frame is not None else 0.0


def _parabolic_peak(zs, scores, i, lo, hi, step):
    best = zs[i]
    if 0 < i < len(zs) - 1:
        y0, y1, y2 = scores[i - 1], scores[i], scores[i + 1]
        denom = (y0 - 2 * y1 + y2)
        if abs(denom) > 1e-9:
            best = zs[i] + 0.5 * step * (y0 - y2) / denom
    return min(max(best, lo), hi)


# ---------------------------------------------------- global curve fitting

AF_METHODS = ('two_pass', 'vcurve')
AF_METHOD_LABELS = {'two_pass': 'Two-pass', 'vcurve': 'Global V-curve fit'}


@dataclass
class FocusFit:
    """Result of a global focus-curve fit."""
    z: float            # estimated best focus
    model: str          # 'parabola' (log-parabola / Gaussian) or 'vcurve'
    r2: float           # goodness of fit on the points used (0..1)
    n_points: int       # points used in the fit
    z_alt: float | None = None   # the other model's estimate, if available


def _peak_window(zs: np.ndarray, s: np.ndarray, floor_frac: float):
    """Indices of the contiguous region around the global maximum whose
    normalized score stays above ``floor_frac``. Restricting the fit to
    the main peak keeps secondary maxima (coverslip / dust reflections)
    out of the model."""
    i = int(np.argmax(s))
    a = i
    while a > 0 and s[a - 1] >= floor_frac:
        a -= 1
    b = i
    while b < len(s) - 1 and s[b + 1] >= floor_frac:
        b += 1
    return a, b, i


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum()) + 1e-12
    return max(0.0, 1.0 - ss_res / ss_tot)


def _fit_log_parabola(zs: np.ndarray, sn: np.ndarray):
    """Weighted least-squares parabola through log(score) over the peak.

    A defocus curve is close to Gaussian, b + A*exp(-(z-z0)^2 / 2s^2), so
    after baseline removal its log is an exact parabola whose vertex is the
    focus. Weights ~ score^2 (Caruana) favour the well-measured top of the
    peak over the noisy flanks. One pass of outlier rejection drops a
    single bad frame (vibration, LED flicker). Returns (z0, r2, n) or None.
    """
    a, b, _ = _peak_window(zs, sn, 0.15)
    z, y = zs[a:b + 1], sn[a:b + 1]
    if len(z) < 4:
        return None
    zc = z.mean()   # center Z for numerical conditioning
    ly = np.log(np.maximum(y, 1e-6))

    def _fit(zk, lyk, wk):
        return np.polyfit(zk - zc, lyk, 2, w=wk)

    c = _fit(z, ly, y)
    zk, yk = z, y
    if len(z) > 4:
        # Weighted residuals; drop the single worst frame if it is a
        # clear outlier, then refit once.
        resid = np.abs(np.polyval(c, z - zc) - ly) * y
        worst = int(np.argmax(resid))
        if resid[worst] > 6.0 * (float(np.median(resid)) + 1e-9):
            keep = np.arange(len(z)) != worst
            zk, yk = z[keep], y[keep]
            c = _fit(zk, ly[keep], yk)
    if c[0] >= -1e-12:          # opens upward / flat: no peak
        return None
    z0 = zc - c[1] / (2.0 * c[0])
    # The vertex must lie within the fitted span (no wild extrapolation).
    span = zk.max() - zk.min()
    if not (zk.min() - 0.1 * span <= z0 <= zk.max() + 0.1 * span):
        return None
    # Judge the fit in linear score space - that is what was measured.
    yhat = np.exp(np.polyval(c, zk - zc))
    return float(z0), _r2(yk, yhat), int(len(zk))


def _fit_vcurve(zs: np.ndarray, sn: np.ndarray):
    """Symmetric V-curve: s = c - m*|z - z0| fitted to the flanks of the
    peak (the rounded top, > 90 %, is excluded). Insensitive to the exact
    peak shape - flat-topped, saturated or plateau peaks that a parabola
    describes poorly - because it relies on the steep, information-rich
    flanks. The shared slope makes it robust with few points per side.
    Solved exactly: for each candidate z0 on a fine grid the model is
    linear in (c, m); the z0 with least squared error wins. Returns
    (z0, r2, n) or None."""
    a, b, i = _peak_window(zs, sn, 0.10)
    idx = [k for k in range(a, b + 1) if 0.15 <= sn[k] <= 0.90]
    if not any(k < i for k in idx) or not any(k > i for k in idx):
        return None
    z, y = zs[idx], sn[idx]
    if len(z) < 5:               # 3 parameters: keep >= 2 spare dof
        return None
    left_z, right_z = zs[max(a, 0)], zs[min(b, len(zs) - 1)]
    grid = np.linspace(left_z, right_z, 2001)
    d = np.abs(z[None, :] - grid[:, None])            # G x n
    dm = d - d.mean(axis=1, keepdims=True)
    ym = y - y.mean()
    var = (dm * dm).sum(axis=1) + 1e-12
    slope = (dm * ym).sum(axis=1) / var               # = -m
    sse = ((ym[None, :] - slope[:, None] * dm) ** 2).sum(axis=1)
    g = int(np.argmin(sse))
    if slope[g] >= 0:            # not a peak
        return None
    yhat = y.mean() + slope[g] * dm[g]
    return float(grid[g]), _r2(y, yhat), int(len(z))


def fit_focus_curve(zs, scores, min_r2: float = 0.85) -> FocusFit | None:
    """Global fit of a whole focus curve (all sampled Z positions).

    Scores are normalized to 0..1 (baseline = low percentile, so a
    background offset does not bias the shape), then fitted with a
    log-parabola (Gaussian model). If that fit is poor or impossible the
    symmetric V-curve is used instead. Returns None when neither
    model describes the data well enough - the caller should then sample
    more finely.
    """
    zs = np.asarray(zs, dtype=float)
    s = np.asarray(scores, dtype=float)
    if len(zs) < 4 or not np.all(np.isfinite(s)):
        return None
    order = np.argsort(zs)
    zs, s = zs[order], s[order]
    base = float(np.percentile(s, 10))
    amp = float(s.max()) - base
    if amp <= 1e-12:
        return None
    sn = np.clip((s - base) / amp, 0.0, None)
    par = _fit_log_parabola(zs, sn)
    vc = _fit_vcurve(zs, sn)
    # The Gaussian model matches real defocus curves best (sharp metrics
    # are cusp-like with convex flanks, which bias straight-line flank
    # fits), so it is preferred; the V-curve covers peaks it cannot
    # describe, e.g. flat-topped / saturated ones.
    if par is not None and par[1] >= min_r2:
        return FocusFit(par[0], 'parabola', par[1], par[2],
                        vc[0] if vc else None)
    if vc is not None and vc[1] >= min_r2:
        return FocusFit(vc[0], 'vcurve', vc[1], vc[2],
                        par[0] if par else None)
    return None


def _describe_fit(tag: str, fit: FocusFit) -> str:
    alt = '' if fit.z_alt is None else f', other model z={fit.z_alt:.2f}'
    return (f'{tag}: {fit.model} z={fit.z:.2f} um  R2={fit.r2:.3f}  '
            f'n={fit.n_points}{alt}')


def autofocus_sweep(hw: ScopeHW, cfg: AutofocusConfig,
                    settings: ChannelSettings,
                    cancel: threading.Event | None = None,
                    status_cb=None,
                    pos_cb=None,
                    template: np.ndarray | None = None,
                    high_stability: bool = False,
                    method: str = 'two_pass') -> tuple[float | None, bool]:
    """Autofocus over [bottom, top] (z-stack style range).

    ``method``:

    - ``'two_pass'``: coarse pass, then a fine pass around the coarse
      maximum with a 3-point parabolic refinement (described below).
    - ``'vcurve'``: global curve fit. The WHOLE coarse curve is fitted
      (log-parabola / Gaussian model, V-curve flank intersection as the
      fallback model - see ``fit_focus_curve``). When the fit is good the
      stage goes straight to the fitted focus: a single pass, using every
      sample rather than the three around the maximum, so it is faster
      and less sensitive to one noisy frame. When the coarse curve is too
      sparse to fit (interval wide relative to depth of field) a fine pass
      is run around the best estimate and fitted the same way. High
      stability always runs the template fine pass, centered on the fit.

    Coarse pass at ``step_um`` using a channel-appropriate sharpness
    metric (Tenengrad for transmitted, normalized variance for
    fluorescence), then a fine pass (step/5) around the peak with a
    parabolic fit - fast and sub-step accurate.

    High stability: when ``template`` (a stored in-focus reference) is
    provided and ``high_stability`` is True, the fine pass maximizes the
    normalized cross-correlation against that reference instead - it
    returns to the focus THE USER marked, not just a generically sharp
    plane. Slightly slower, highly repeatable.

    Returns (z, ok). On an unusable contrast profile the stage parks at
    the RANGE MIDDLE and (middle, False) is returned.
    """
    lo = min(cfg.z_bottom_um, cfg.z_top_um)
    hi = max(cfg.z_bottom_um, cfg.z_top_um)
    mid = (lo + hi) / 2.0
    step = max(abs(cfg.step_um), 0.5)
    if hi - lo < 1e-6:
        hw.move_z(mid)
        return mid, False
    mode = 'fluor' if led_channel(cfg.channel, settings) in FLUOR_CHANNELS \
        else 'transmitted'
    coarse_scorer = lambda f: focus_metric(f, mode)
    if high_stability and template is not None:
        fine_scorer = lambda f: template_score(f, template)
    else:
        fine_scorer = coarse_scorer
    hw.set_channel(cfg.channel, settings)
    time.sleep(0.15)   # LED + exposure settle before the first metric
    # Exactly the settings set up (and shown live) for the Autofocus
    # channel; a saturated picture is refused rather than focused on.
    sat = af_check_saturation(hw, settings, cfg.channel)
    if status_cb:
        status_cb(f'AF with {af_settings_text(settings, cfg.channel)}'
                  + (f' ({100.0 * sat:.2f} % saturated)' if sat > 0 else ''))

    def canceled():
        return cancel is not None and cancel.is_set()

    # ---- coarse pass (bottom -> top)
    zs, scores = [], []
    z = lo
    while z <= hi + 1e-6:
        if canceled():
            return None, False
        s = _af_measure(hw, z, cfg.settle_s, pos_cb, coarse_scorer)
        zs.append(z)
        scores.append(s)
        if status_cb:
            status_cb(f'AF coarse: z={z:.1f} um  metric={s:.2f}')
        z += step
    smax, smin = max(scores), min(scores)
    if smax <= 1e-9 or (smax - smin) / abs(smax) < 0.05:
        if status_cb:
            status_cb('AF: no usable contrast - parking at range middle')
        hw.move_z(mid)
        if pos_cb:
            pos_cb(mid)
        return mid, False
    i = int(np.argmax(scores))
    z_coarse = zs[i]
    use_template = fine_scorer is not coarse_scorer

    if method == 'vcurve':
        fit = fit_focus_curve(zs, scores)
        if fit is not None:
            if status_cb:
                status_cb(_describe_fit('AF global fit', fit))
            z_coarse = min(max(fit.z, lo), hi)
            if not use_template:
                best = z_coarse
                # Approach from below for repeatable mechanics.
                hw.move_z(max(best - 5.0, 0.0))
                hw.move_z(best)
                if pos_cb:
                    pos_cb(best)
                if status_cb:
                    status_cb(f'AF best focus (global {fit.model} fit, '
                              f'1 pass): z={best:.2f} um')
                return float(best), True
        elif status_cb:
            status_cb('AF global fit: coarse curve too sparse - refining')

    # ---- fine pass around the coarse peak
    fstep = max(step / 5.0, 0.4)
    flo = max(z_coarse - step, lo)
    fhi = min(z_coarse + step, hi)
    # Approach from below again for repeatable mechanics.
    hw.move_z(max(flo - 5.0, 0.0))
    fzs, fscores = [], []
    z = flo
    while z <= fhi + 1e-6:
        if canceled():
            return None, False
        s = _af_measure(hw, z, cfg.settle_s, pos_cb, fine_scorer)
        fzs.append(z)
        fscores.append(s)
        if status_cb:
            tag = 'AF fine (hi-stab)' if use_template else 'AF fine'
            status_cb(f'{tag}: z={z:.1f} um  score={s:.3f}')
        z += fstep
    if not fscores or max(fscores) <= -1.0:
        hw.move_z(mid)
        return mid, False
    j = int(np.argmax(fscores))
    best = None
    if method == 'vcurve':
        ffit = fit_focus_curve(fzs, fscores)
        if ffit is not None:
            best = min(max(ffit.z, lo), hi)
            if status_cb:
                status_cb(_describe_fit('AF fine fit', ffit))
    if best is None:
        best = _parabolic_peak(fzs, fscores, j, lo, hi, fstep)
    hw.move_z(best)
    if pos_cb:
        pos_cb(best)
    if status_cb:
        status_cb(f'AF best focus: z={best:.2f} um')
    return float(best), True


def af_window(center_um: float, cfg: AutofocusConfig) -> AutofocusConfig:
    """``cfg`` with its range (same height, same interval) centered on
    ``center_um``: the search starts around a known focus instead of at
    fixed heights. A range that would go below 0 keeps its height."""
    half = abs(cfg.z_top_um - cfg.z_bottom_um) / 2.0
    lo = max(float(center_um) - half, 0.0)
    return AutofocusConfig(z_bottom_um=lo, z_top_um=lo + 2.0 * half,
                           step_um=cfg.step_um, channel=cfg.channel,
                           settle_s=cfg.settle_s)


def af_edge_side(best_um: float, cfg: AutofocusConfig) -> int:
    """-1 / +1 when an autofocus result lies at the bottom / top edge of
    the range it was searched in (within one step), else 0. A focus at
    the edge was not bracketed: the sharpest plane seen was the last one,
    so the real focus is probably outside the range."""
    lo = min(cfg.z_bottom_um, cfg.z_top_um)
    hi = max(cfg.z_bottom_um, cfg.z_top_um)
    margin = min(max(abs(cfg.step_um), 0.5), (hi - lo) / 4.0)
    if best_um <= lo + margin:
        return -1
    if best_um >= hi - margin:
        return 1
    return 0


def autofocus_checked(hw: ScopeHW, cfg: AutofocusConfig,
                      settings: ChannelSettings, status_cb=None,
                      sweep=None, **kwargs) -> tuple[float | None, bool]:
    """``autofocus_sweep`` that does not take the edge of its range for
    focus. When the best plane is at an edge, the range is moved three
    quarters of its height that way and searched once more; a focus that
    is still at an edge is returned as not found (z, False), so that the
    caller keeps the focus it had rather than following a wrong one."""
    sweep = sweep or autofocus_sweep
    best, ok = sweep(hw, cfg, settings, status_cb=status_cb, **kwargs)
    if best is None or not ok:
        return best, ok
    side = af_edge_side(best, cfg)
    if side == 0:
        return best, True
    lo = min(cfg.z_bottom_um, cfg.z_top_um)
    hi = max(cfg.z_bottom_um, cfg.z_top_um)
    shift = side * 0.75 * (hi - lo)
    lo2 = max(lo + shift, 0.0)
    again = AutofocusConfig(z_bottom_um=lo2, z_top_um=lo2 + (hi - lo),
                            step_um=cfg.step_um, channel=cfg.channel,
                            settle_s=cfg.settle_s)
    if status_cb:
        status_cb(f'AF: sharpest at the {"top" if side > 0 else "bottom"} '
                  f'edge of the range (z={best:.1f} um) - searching '
                  f'{again.z_bottom_um:.0f} to {again.z_top_um:.0f} um')
    best2, ok2 = sweep(hw, again, settings, status_cb=status_cb, **kwargs)
    if best2 is None:
        return None, False
    if ok2 and af_edge_side(best2, again) == 0:
        return best2, True
    if status_cb:
        status_cb(f'AF: focus is outside {min(lo, lo2):.0f} to '
                  f'{max(hi, again.z_top_um):.0f} um - result NOT used')
    return best2, False


class FocusSurface:
    """Focus map anchored to an autofocus reference point.

    The anchor is an (x, y, channel) position where autofocus is run each
    cycle. Surface points are stored as offsets from the anchor's reference
    Z, so re-running the anchor AF shifts the whole surface by the measured
    drift - every map point updates each cycle.
    """

    def __init__(self):
        self.anchor_xy: tuple[float, float] | None = None
        self.anchor_channel: str = 'BF'
        self.ref_z: float | None = None      # anchor AF result at definition
        self.current_z: float | None = None  # anchor AF result this cycle
        # Points: list of (x_um, y_um, z_offset_um_from_ref)
        self.points: list[tuple[float, float, float]] = []
        # The autofocus point was moved after its last autofocus: the
        # anchor Z the stored offsets still refer to (see set_anchor).
        self.rebase_from: float | None = None
        # Where the autofocus search at the anchor is centered: the Z the
        # stage was at when the point was set, then the last focus found.
        self.anchor_z: float | None = None

    MOVED_UM = 5.0      # an anchor set this close to the old one is the same

    def set_anchor(self, x_um: float, y_um: float, channel: str,
                   z_um: float | None = None) -> None:
        """Set the autofocus point. The focus there may differ from the
        focus at the old point, and that difference is not drift: the
        next autofocus re-ties every stored focus to the new point at the
        height it has now, instead of shifting it all by the difference."""
        new = (float(x_um), float(y_um))
        old = self.anchor_xy
        if old is not None and self.current_z is not None and \
                self.rebase_from is None and \
                math.hypot(new[0] - old[0], new[1] - old[1]) > self.MOVED_UM:
            self.rebase_from = self.current_z
        self.anchor_xy = new
        self.anchor_channel = channel
        if z_um is not None:
            self.anchor_z = float(z_um)

    def set_reference_z(self, z_um: float) -> None:
        self.ref_z = float(z_um)
        self.current_z = float(z_um)
        self.anchor_z = float(z_um)

    def update_cycle(self, new_anchor_z: float) -> None:
        """Per-cycle update: record this cycle's anchor AF result."""
        if self.ref_z is None:
            self.set_reference_z(new_anchor_z)
            self.rebase_from = None
            return
        if self.rebase_from is not None:
            # First autofocus at a moved AF point: keep every stored focus
            # (map points and positions) at its present height.
            d = float(new_anchor_z) - self.rebase_from
            self.points = [(x, y, off - d) for x, y, off in self.points]
            self.ref_z += d
            self.rebase_from = None
        self.current_z = float(new_anchor_z)
        self.anchor_z = float(new_anchor_z)

    @property
    def drift_um(self) -> float:
        if self.ref_z is None or self.current_z is None:
            return 0.0
        return self.current_z - self.ref_z

    def add_point(self, x_um: float, y_um: float, z_um: float) -> None:
        """Record a surface point at its *absolute* focus z (current cycle)."""
        base = self.current_z if self.current_z is not None else 0.0
        self.points.append((float(x_um), float(y_um), float(z_um) - base))

    def clear_points(self) -> None:
        self.points = []

    def z_at(self, x_um: float, y_um: float) -> float | None:
        """Focus Z for (x, y) this cycle: the anchor Z plus the focus-map
        offset interpolated/extrapolated from the surface points (see
        ``experiment.interpolate_offsets``), or the anchor Z alone when
        there are no points."""
        base = self.current_z
        if base is None:
            return None
        off = experiment.interpolate_offsets(self.points, x_um, y_um)
        return base if off is None else base + off

    def to_dict(self) -> dict:
        return {
            'anchor_xy': self.anchor_xy,
            'anchor_channel': self.anchor_channel,
            'ref_z': self.ref_z,
            'current_z': self.current_z,
            'points': self.points,
            'rebase_from': self.rebase_from,
            'anchor_z': self.anchor_z,
        }

    def from_dict(self, d: dict) -> None:
        self.anchor_xy = tuple(d['anchor_xy']) if d.get('anchor_xy') else None
        self.anchor_channel = d.get('anchor_channel', 'BF')
        self.ref_z = d.get('ref_z')
        self.current_z = d.get('current_z')
        self.points = [tuple(p) for p in d.get('points', [])]
        self.rebase_from = d.get('rebase_from')
        self.anchor_z = d.get('anchor_z')


# -------------------------------------------------------------- shading

def zstack_planes(center_z_um: float, cs: ChannelSettings,
                  use_channel_z_offsets: bool = True,
                  force_stack: bool = False) -> np.ndarray:
    """The Z planes a channel is acquired at around ``center_z_um``.

    Single source for both the z-stack acquisition and the shading
    reference stack, so the shading planes are exactly the acquisition
    planes. A channel without an enabled z-stack is acquired at one plane
    (center + chromatic offset) unless ``force_stack``.
    """
    z0 = center_z_um + (cs.z_offset_um if use_channel_z_offsets else 0.0)
    zc = cs.zstack
    if not (zc.enabled or force_stack) or abs(zc.range_um) < 1e-6:
        return np.array([z0], dtype=np.float64)
    # Symmetric about the center, which is always one of the planes.
    # Returned bottom to top; acquisitions run it top to bottom.
    offs = experiment.stack_offsets(zc.range_um, max(abs(zc.step_um), 0.1))
    return z0 + np.array(offs[::-1], dtype=np.float64)


def field_structure(img: np.ndarray) -> float:
    """Fine detail relative to brightness (high-pass std / mean, on a
    downsampled copy). Near the noise floor for an empty field; clearly
    higher when cells / a plate / dust are in view."""
    if img is None or img.size == 0 or cv2 is None:
        return 0.0
    s = img.astype(np.float32)
    if s.ndim == 3:
        s = s.mean(axis=2)
    f = max(max(s.shape) // 512, 1)
    s = s[::f, ::f]
    s = cv2.GaussianBlur(s, (3, 3), 0)          # suppress pixel noise
    hp = s - cv2.GaussianBlur(s, (0, 0), 6.0)
    return float(hp.std() / (s.mean() + 1e-6))


class ShadingCorrector:
    """Per-channel flat-field (shading) correction.

    ``capture_reference`` averages frames of an empty/uniform field and
    smooths them; ``apply`` divides a raw frame by the normalized reference
    (gain map), preserving the frame's mean brightness. References persist
    to data/shading/<channel>.npy.

    ``set_measured`` takes a gain map that was MEASURED FROM IMAGES instead
    (Quark's algorithmic shading correction, see quark_stitch.measure_shading:
    the pattern a set of tiles share, no empty field needed). It is stored
    and applied exactly like a captured reference, with a note of where it
    came from (data/shading/<channel>.txt).

    Depth-resolved (Z-stack) references: phase contrast in particular has
    a shading pattern that changes with focal depth (annulus / meniscus
    refraction), so one flat field is wrong away from the Z it was taken
    at. ``capture_reference_stack`` records a gain map per Z plane over a
    range; ``apply(img, ch, z_um)`` then linearly blends the two planes
    bracketing ``z_um`` (clamped at the ends). Stacks persist to
    data/shading/<channel>_zstack.npz. A channel holds either a single
    map or a stack - capturing one replaces the other.
    """

    STACK_MAX_SIDE = 512     # stack planes stored downsampled (smooth maps)
    _CACHE_Z_RES_UM = 0.5    # blended map reused within this Z tolerance

    def __init__(self):
        self.references: dict[str, np.ndarray] = {}
        self.stacks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.enabled = False
        self.last_structure = 0.0
        self._cache: dict[str, tuple[tuple, np.ndarray]] = {}
        # Where a channel's map came from when it was measured from images.
        self.notes: dict[str, str] = {}
        # The library: the general references of the lens in use, and on
        # top of them the user's own set that is chosen ('' = none).
        self.lens = ''
        self.active_set = ''
        self.origin: dict[str, str] = {}    # channel -> 'general' or the set

    # ------------------------------------------------------------ capture

    @staticmethod
    def _gain_from_frames(frames: list[np.ndarray]) -> np.ndarray:
        ref = np.mean(frames, axis=0)
        if ref.ndim == 3:            # colour camera: one map for all planes
            ref = ref.mean(axis=2)
        if cv2 is not None:
            k = max(int(min(ref.shape[:2]) * 0.05) | 1, 31)
            ref = cv2.GaussianBlur(ref, (k, k), 0)
        ref[ref <= 0] = 1.0
        return (ref / float(ref.mean())).astype(np.float32)  # mean 1.0

    @staticmethod
    def _grab_frames(hw, n_frames: int) -> list[np.ndarray]:
        frames = []
        for _ in range(n_frames):
            f = hw.grab_fresh()
            if f is not None:
                frames.append(f.astype(np.float32))
        return frames

    def capture_reference(self, hw: ScopeHW, channel: str,
                          n_frames: int = 8) -> bool:
        frames = self._grab_frames(hw, n_frames)
        if not frames:
            return False
        self.references[channel] = self._gain_from_frames(frames)
        self._drop_stack(channel)
        self._cache.pop(channel, None)
        self.notes.pop(channel, None)
        self._save(channel)
        return True

    def set_measured(self, channel: str, gain: np.ndarray, note: str = '') -> None:
        """Use a gain map measured from images (``stored = gain x true``,
        any scale) as ``channel``'s reference. Replaces a captured reference
        or stack; ``note`` says where it came from."""
        g = np.asarray(gain, dtype=np.float32)
        if g.ndim != 2 or g.size == 0:
            raise ValueError('a gain map is a 2-D array')
        g = np.where(np.isfinite(g) & (g > 0), g, 1.0).astype(np.float32)
        self.references[channel] = (g / float(g.mean())).astype(np.float32)
        self._drop_stack(channel)
        self._cache.pop(channel, None)
        self.notes[channel] = note or 'measured from images'
        self._save(channel)

    # High-pass detail above this (fraction of mean) means the field is
    # probably not empty - labware / sample still in the light path.
    STRUCTURE_WARN = 0.03

    def capture_reference_stack(self, hw: ScopeHW, channel: str,
                                zs, n_frames: int = 6,
                                cancel: threading.Event | None = None,
                                status_cb=None,
                                settle_s: float = 0.2,
                                return_z: float | None = None) -> bool:
        """Capture a gain map at each Z in ``zs`` over an empty field (the
        labware removed). Planes are visited bottom to top (always moving
        up, for repeatable mechanics); the stage then goes to ``return_z``
        (default: the lowest plane). Returns False on cancel or if any
        plane fails - the old reference is then kept.

        ``self.last_structure`` holds the largest field-structure value
        seen; above ``STRUCTURE_WARN`` the field was probably not empty.
        """
        zs = np.unique(np.asarray(zs, dtype=np.float64))
        if zs.size == 0:
            return False
        lo = float(zs[0])
        self.last_structure = 0.0
        hw.move_z(max(lo - 5.0, 0.0))
        maps = []
        for k, z in enumerate(zs):
            if cancel is not None and cancel.is_set():
                return False
            if status_cb:
                status_cb(f'Shading stack {channel}: plane {k + 1}/{len(zs)} '
                          f'z={z:.1f} um')
            hw.move_z(float(z))
            if settle_s > 0:
                time.sleep(settle_s)
            hw.grab_fresh()          # discard a frame exposed during the move
            frames = self._grab_frames(hw, n_frames)
            if not frames:
                return False
            self.last_structure = max(self.last_structure,
                                      field_structure(frames[0]))
            maps.append(self._downsample(self._gain_from_frames(frames)))
        hw.move_z(float(lo if return_z is None else return_z))
        self.stacks[channel] = (zs, np.stack(maps).astype(np.float32))
        self.references.pop(channel, None)
        self._cache.pop(channel, None)
        self.notes.pop(channel, None)
        self._save(channel)
        return True

    @classmethod
    def _downsample(cls, gain: np.ndarray) -> np.ndarray:
        h, w = gain.shape[:2]
        f = max(h, w) / cls.STACK_MAX_SIDE
        if f <= 1.0 or cv2 is None:
            return gain
        return cv2.resize(gain, (max(int(round(w / f)), 1),
                                 max(int(round(h / f)), 1)),
                          interpolation=cv2.INTER_AREA)

    def clear(self, channel: str) -> bool:
        """Forget ``channel``'s reference (single map, stack and note), on
        disk too: the one in use, the user's own or the general one. A
        general reference can only be removed by the account that may
        write there (False when it could not be). The general one comes
        back into use when the user's own is removed."""
        where = self._dir_of(self.origin.get(channel, 'general'))
        removed = True
        for path in self._paths(channel, where) + (
                os.path.join(where, f'{channel}.txt'),):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                removed = False
        self.load_all()
        return removed

    # -------------------------------------------------------------- query

    def has_reference(self, channel: str) -> bool:
        return channel in self.references or channel in self.stacks

    def has_stack(self, channel: str) -> bool:
        return channel in self.stacks

    def describe(self, channel: str) -> str:
        src = self.origin.get(channel, 'general')
        tag = ('general reference' if src == 'general'
               else f'your set "{src}"')
        if channel in self.stacks:
            zs = self.stacks[channel][0]
            return (f'{channel} ({tag}): Z-stack, {len(zs)} planes '
                    f'{zs[0]:.0f}-{zs[-1]:.0f} um')
        if channel in self.references:
            note = self.notes.get(channel)
            return (f'{channel} ({tag}): {note}' if note
                    else f'{channel} ({tag}): single plane')
        return f'{channel}: none for this lens'

    def gain_at(self, channel: str, z_um: float | None = None
                ) -> np.ndarray | None:
        """Gain map for ``channel`` at ``z_um`` (stack: linear blend of the
        bracketing planes, clamped at the ends; no Z given -> the middle of
        the stack). Single-plane references ignore Z."""
        st = self.stacks.get(channel)
        if st is None:
            return self.references.get(channel)
        zs, maps = st
        if len(zs) == 1:
            return maps[0]
        z = float(zs[len(zs) // 2]) if z_um is None else \
            min(max(float(z_um), float(zs[0])), float(zs[-1]))
        j = int(np.clip(np.searchsorted(zs, z) - 1, 0, len(zs) - 2))
        t = (z - zs[j]) / (zs[j + 1] - zs[j])
        return ((1.0 - t) * maps[j] + t * maps[j + 1]).astype(np.float32)

    # -------------------------------------------------------------- apply

    def _full_gain(self, channel: str, z_um: float | None,
                   shape: tuple) -> np.ndarray | None:
        zq = None if z_um is None or channel not in self.stacks else \
            round(float(z_um) / self._CACHE_Z_RES_UM)
        key = (zq, shape)
        hit = self._cache.get(channel)
        if hit is not None and hit[0] == key:
            return hit[1]
        gain = self.gain_at(channel, z_um)
        if gain is None:
            return None
        if gain.shape != shape:
            if cv2 is None:
                return None
            gain = cv2.resize(gain, (shape[1], shape[0]),
                              interpolation=cv2.INTER_LINEAR)
        self._cache[channel] = (key, gain)
        return gain

    def apply(self, img: np.ndarray, channel: str,
              z_um: float | None = None) -> np.ndarray:
        if img is None:
            return img
        gain = self._full_gain(channel, z_um, img.shape[:2])
        if gain is None:
            return img
        if img.ndim == 3:
            gain = gain[:, :, None]
        out = img.astype(np.float32) / gain
        if img.dtype == np.uint8:
            return np.clip(out, 0, 255).astype(np.uint8)
        return np.clip(out, 0, 65535).astype(np.uint16)

    # -------------------------------------------------------- persistence

    # ---- where references are kept: general (per lens) and the user's sets

    @staticmethod
    def folder_name(name: str) -> str:
        """A lens or set name as a folder name."""
        import re
        text = re.sub(r'[^A-Za-z0-9._ +-]+', '_', str(name or '')).strip(' .')
        return text or 'no lens'

    def general_dir(self) -> str:
        return os.path.join(SHADING_DIR, self.folder_name(self.lens))

    def user_dir(self, set_name: str | None = None) -> str:
        base = os.path.join(USER_SHADING_DIR, self.folder_name(self.lens))
        name = self.active_set if set_name is None else set_name
        return os.path.join(base, self.folder_name(name)) if name else base

    def _dir_of(self, origin: str) -> str:
        return self.general_dir() if origin == 'general' \
            else self.user_dir(origin)

    def can_write_general(self) -> bool:
        """Whether this account sets the general references (it may write
        to the program's data folder)."""
        return dir_writable(SHADING_DIR)

    def save_target(self) -> str:
        """Where a new reference goes: the user's own set when one is
        chosen, else 'general' for the account that may set those, else a
        set of the user's own named 'my references' (made and chosen)."""
        if self.active_set:
            return self.active_set
        if self.can_write_general():
            return 'general'
        self.active_set = 'my references'
        return self.active_set

    def user_sets(self) -> list[str]:
        """The user's own sets for the lens in use."""
        base = self.user_dir('')
        try:
            return sorted(d for d in os.listdir(base)
                          if os.path.isdir(os.path.join(base, d)))
        except OSError:
            return []

    def set_library(self, lens: str | None = None,
                    active_set: str | None = None) -> None:
        """Change the lens in use and / or the user's set that is chosen
        ('' = the general references only), and load what belongs to them."""
        if lens is not None:
            self.lens = str(lens or '')
        if active_set is not None:
            self.active_set = self.folder_name(active_set) if active_set else ''
        self._adopt_old_files()
        self.load_all()

    def new_set(self, name: str) -> str:
        """Make (and choose) a set of the user's own; returns its name."""
        name = self.folder_name(name)
        os.makedirs(self.user_dir(name), exist_ok=True)
        self.set_library(active_set=name)
        return name

    def delete_set(self, name: str) -> bool:
        import shutil
        path = self.user_dir(self.folder_name(name))
        if not name or not os.path.isdir(path):
            return False
        shutil.rmtree(path, ignore_errors=True)
        if self.active_set == self.folder_name(name):
            self.active_set = ''
        self.load_all()
        return True

    def _adopt_old_files(self) -> None:
        """References from before there was a folder per lens lay directly
        in data/shading: they become the general references of the lens
        in use when they are first met (by the account that may write
        there)."""
        if not self.lens:
            return
        try:
            old = [f for f in os.listdir(SHADING_DIR)
                   if os.path.isfile(os.path.join(SHADING_DIR, f))
                   and f.lower().endswith(('.npy', '.npz', '.txt'))]
            if not old:
                return
            os.makedirs(self.general_dir(), exist_ok=True)
            for f in old:
                target = os.path.join(self.general_dir(), f)
                if not os.path.exists(target):
                    os.replace(os.path.join(SHADING_DIR, f), target)
        except OSError:
            pass

    def _paths(self, channel: str, where: str | None = None
               ) -> tuple[str, str]:
        where = where or self._dir_of(self.origin.get(channel, 'general'))
        return (os.path.join(where, f'{channel}.npy'),
                os.path.join(where, f'{channel}_zstack.npz'))

    def _drop_stack(self, channel: str) -> None:
        self.stacks.pop(channel, None)

    def _save(self, channel: str) -> None:
        """Write ``channel``'s reference (just captured or measured) to
        where new references go (``save_target``)."""
        target = self.save_target()
        self.origin[channel] = target
        where = self._dir_of(target)
        single, stack = self._paths(channel, where)
        try:
            os.makedirs(where, exist_ok=True)
            if channel in self.stacks:
                zs, maps = self.stacks[channel]
                np.savez_compressed(stack, zs=zs, maps=maps)
                if os.path.exists(single):
                    os.remove(single)
            elif channel in self.references:
                np.save(single, self.references[channel])
                if os.path.exists(stack):
                    os.remove(stack)
            note_path = os.path.join(where, f'{channel}.txt')
            if self.notes.get(channel):
                with open(note_path, 'w', encoding='utf-8') as f:
                    f.write(self.notes[channel])
            elif os.path.exists(note_path):
                os.remove(note_path)
        except Exception:
            pass

    def _load_from(self, where: str, origin: str) -> None:
        for ch in CHANNELS:
            single, stack = self._paths(ch, where)
            try:
                if os.path.exists(stack):
                    with np.load(stack) as d:
                        self.stacks[ch] = (d['zs'].astype(np.float64),
                                           d['maps'].astype(np.float32))
                    self.references.pop(ch, None)
                elif os.path.exists(single):
                    self.references[ch] = np.load(single)
                    self.stacks.pop(ch, None)
                else:
                    continue
                self.origin[ch] = origin
                self.notes.pop(ch, None)
                note_path = os.path.join(where, f'{ch}.txt')
                if os.path.exists(note_path):
                    with open(note_path, encoding='utf-8') as f:
                        self.notes[ch] = f.read().strip()
            except Exception:
                pass

    def load_all(self) -> None:
        """The references of the lens in use: the general ones, and over
        them those of the user's set that is chosen."""
        self.references.clear()
        self.stacks.clear()
        self.notes.clear()
        self.origin.clear()
        self._load_from(self.general_dir(), 'general')
        if self.active_set:
            self._load_from(self.user_dir(), self.active_set)
        self._cache.clear()


# --------------------------------------------------------------- tiling

def tile_positions_grid(center_x: float, center_y: float,
                        fov_x_um: float, fov_y_um: float,
                        rows: int, cols: int,
                        overlap_pct: float = 10.0) -> list[tuple[float, float]]:
    """Snake-ordered grid of tile centers around (center_x, center_y)."""
    sx = fov_x_um * (1.0 - overlap_pct / 100.0)
    sy = fov_y_um * (1.0 - overlap_pct / 100.0)
    x0 = center_x - sx * (cols - 1) / 2.0
    y0 = center_y - sy * (rows - 1) / 2.0
    out = []
    for r in range(rows):
        rng = range(cols) if r % 2 == 0 else range(cols - 1, -1, -1)
        for c in rng:
            out.append((x0 + c * sx, y0 + r * sy))
    return out


STAGE_X_MAX_UM = 120000.0
STAGE_Y_MAX_UM = 80000.0


def in_stage_bounds(x_um: float, y_um: float) -> bool:
    return 0.0 <= x_um <= STAGE_X_MAX_UM and 0.0 <= y_um <= STAGE_Y_MAX_UM


def tile_positions_spiral(center_x: float, center_y: float,
                          fov_x_um: float, fov_y_um: float,
                          n_rings: int,
                          overlap_pct: float = 10.0) -> list[tuple[float, float]]:
    """Center-out square spiral of tile centers (ring 0 = center tile)."""
    out = [(center_x, center_y)]
    gen = spiral_positions_unbounded(center_x, center_y, fov_x_um, fov_y_um,
                                     overlap_pct)
    next(gen)  # skip center (already added)
    sx = fov_x_um * (1.0 - overlap_pct / 100.0)
    per_ring = lambda r: 8 * r
    want = sum(per_ring(r) for r in range(1, n_rings + 1))
    for _ in range(want):
        try:
            out.append(next(gen))
        except StopIteration:
            break
    return out


def spiral_positions_unbounded(center_x: float, center_y: float,
                               fov_x_um: float, fov_y_um: float,
                               overlap_pct: float = 10.0):
    """Endless center-out square spiral generator.

    Yields only positions inside the stage travel; raises StopIteration
    once an entire ring falls outside the physical limits (the scan has
    reached the edges in every direction).
    """
    sx = fov_x_um * (1.0 - overlap_pct / 100.0)
    sy = fov_y_um * (1.0 - overlap_pct / 100.0)
    # The first field is where the stage is, and every field after it is
    # the neighbour of the one before (right 1, down 1, left 2, up 2,
    # right 3, ...): no jump at the start or between rings.
    if in_stage_bounds(center_x, center_y):
        yield (center_x, center_y)
    gx = gy = 0
    turns = ((1, 0), (0, 1), (-1, 0), (0, -1))
    run, turn, quiet = 1, 0, 0
    while True:
        for _ in range(2):
            dx, dy = turns[turn % 4]
            emitted = 0
            for _ in range(run):
                gx += dx
                gy += dy
                p = (center_x + gx * sx, center_y + gy * sy)
                if in_stage_bounds(*p):
                    emitted += 1
                    yield p
            turn += 1
            quiet = 0 if emitted else quiet + 1
            if quiet >= 4:
                return   # a whole turn out of bounds: physical edge reached
        run += 1


TRANSMITTED_CHANNELS = ('BF', 'PC', 'DF')


def overview_rgb(planes: dict[str, np.ndarray],
                 tints: dict[str, tuple],
                 limits: dict[str, list[float]],
                 max_px: int = 192) -> np.ndarray | None:
    """One small colour picture of a field from its channels, for an
    overview built up on the plate map (uint8, h x w x 3).

    Each channel is drawn in its own colour and the channels are added.
    ``limits`` ({channel: [black, white]}) is kept by the caller between
    fields so that every field of a scan is scaled alike: black is set
    by the first field (0 for transmitted light) and only ever goes
    down, white only ever goes up. Transmitted light is drawn at half
    strength when there is fluorescence too, so it does not drown it."""
    out = None
    with_fluo = any(ch not in TRANSMITTED_CHANNELS for ch in planes)
    for ch, frame in planes.items():
        if frame is None or frame.ndim != 2 or frame.size == 0:
            continue
        h, w = frame.shape[:2]
        f = max(max(w, h) // max(int(max_px), 1), 1)
        small = frame[::f, ::f].astype(np.float32)
        transmitted = ch in TRANSMITTED_CHANNELS
        lo = 0.0 if transmitted else float(np.percentile(small, 1.0))
        hi = float(np.percentile(small, 99.8))
        lim = limits.get(ch)
        if lim is None:
            lim = limits[ch] = [lo, hi]
        else:
            lim[0], lim[1] = min(lim[0], lo), max(lim[1], hi)
        # An empty first field must not be stretched into noise.
        span = max(lim[1] - lim[0], 0.25 * lim[0], 16.0)
        g = np.clip((small - lim[0]) / span, 0.0, 1.0) * 255.0
        if transmitted and with_fluo:
            g *= 0.5
        tint = tints.get(ch, (1.0, 1.0, 1.0))
        rgb = np.stack([g * float(t) for t in tint[:3]], axis=-1)
        out = rgb if out is None else out + rgb
    if out is None:
        return None
    return np.clip(out, 0, 255).astype(np.uint8)


def stitch_seamless(tiles_by_channel: dict, positions, um_per_px: float,
                    status_cb=None, ref: str = 'auto'):
    """({channel: mosaic}, [what was done, in words]) of a tile scan as ONE
    picture per colour (seamless.py): the tile positions ONCE, from the
    overlaps of the reference colour ``ref`` ('auto': all colours together;
    ``seamless.match_positions``), the same for every colour so the colours
    lie on one another; then each colour's tiles levelled to their
    neighbours on their own, blended. Raises when the tiles do not
    overlap."""
    import seamless
    chans = list(tiles_by_channel)
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    xy = np.array([[(x - min(xs)) / um_per_px, (y - min(ys)) / um_per_px]
                   for x, y in zip(xs, ys)], dtype=np.float64)
    sets = [[np.asarray(t) for t in tiles_by_channel[ch]] for ch in chans]
    if any(t.ndim != 2 for s in sets for t in s):
        raise ValueError('colour pictures')
    by = dict(zip(chans, sets))
    pos, matched, pairs, placed = seamless.match_positions(chans, by.get, xy,
                                                           ref)
    if not pairs:
        raise ValueError('the tiles do not overlap')
    base = seamless.Model(shape=sets[0][0].shape, xy=pos, matched=matched,
                          pairs=pairs)
    out, said = {}, [placed]
    for ch, tiles in zip(chans, sets):
        if status_cb is not None:
            status_cb(f'Stitching {ch} as one picture ({len(tiles)} tiles)...')
        img, model = seamless.stitch(tiles, xy, positions_from=base)
        out[ch] = img
        said.append(f'{ch}: {model.summary()}')
    return out, said


def stitch_tiles(tiles: list[np.ndarray],
                 positions: list[tuple[float, float]],
                 um_per_px: float) -> np.ndarray | None:
    """Stitch tiles by stage position (nearest-pixel placement).

    Later tiles overwrite earlier ones in overlap regions, which is robust
    for shading-corrected input.
    """
    if not tiles or um_per_px <= 0:
        return None
    th, tw = tiles[0].shape[:2]
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    min_x, min_y = min(xs), min(ys)
    px = [int(round((x - min_x) / um_per_px)) for x in xs]
    py = [int(round((y - min_y) / um_per_px)) for y in ys]
    W = max(px) + tw
    H = max(py) + th
    if W * H > 60000 * 60000:
        return None
    canvas = np.zeros((H, W), dtype=tiles[0].dtype)
    for img, x, y in zip(tiles, px, py):
        canvas[y:y + th, x:x + tw] = img[:th, :tw]
    return canvas


# ---------------------------------------------------------------- worker

class AcquisitionWorker:
    """Single background worker for long-running acquisition jobs."""

    def __init__(self):
        self._thread: threading.Thread | None = None
        self.cancel = threading.Event()

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, target, *args, **kwargs) -> bool:
        if self.busy:
            return False
        self.cancel.clear()
        self._thread = threading.Thread(
            target=target, args=args, kwargs=kwargs, daemon=True)
        self._thread.start()
        return True

    def request_cancel(self) -> None:
        self.cancel.set()


def timestamp_dir(base: str, prefix: str) -> str:
    path = os.path.join(base, f'{prefix}_{time.strftime("%Y%m%d_%H%M%S")}')
    os.makedirs(path, exist_ok=True)
    return path


def save_image(path: str, img: np.ndarray, channel: str | None = None,
               um_per_px: float | None = None) -> None:
    """A picture as a TIFF; one plane of a known colour (given, or in the
    file's name) with that colour's look-up table (well_file.write_plane)."""
    if tifffile is not None:
        import well_file
        well_file.write_plane(path, img, channel, um_per_px)
    elif cv2 is not None:
        cv2.imwrite(path, img)


def run_tile_scan(hw: ScopeHW,
                  positions,
                  channel_settings: dict[str, ChannelSettings],
                  surface: FocusSurface | None,
                  shading: ShadingCorrector | None,
                  um_per_px: float,
                  out_dir: str,
                  cancel: threading.Event,
                  status_cb=None,
                  settle_s: float = 0.2,
                  stitch: bool = True,
                  use_channel_z_offsets: bool = True,
                  total: int | None = None,
                  on_tile=None,
                  save_format: str = 'single',
                  stitch_ref: str = 'auto') -> dict[str, str]:
    """Acquire every enabled channel at each tile position, then stitch.

    ``save_format`` other than 'single' (see ``well_file.SAVE_FORMATS``):
    every tile also goes into ONE file, ``<out_dir>/scan.ome.tiff`` or
    ``scan.zarr`` (each tile an image with its stage position, as the
    wells of a protocol run are saved; Quark reads it as the well 'scan').
    The single-page tiles are still written while the scan runs (a Quark
    module older than the one file's format stitches from them) and are
    removed once the stitching is through: the one file is then the data
    of record.

    ``positions`` may be a list or an endless generator (spiral-until-edge);
    out-of-bounds positions are skipped. ``on_tile(channel, frame, x, y)``
    is called per captured tile for live mosaic preview. Returns
    {channel: stitched_path}.

    Every scan leaves ``tile_scan.json`` beside its tiles (each tile's stage
    position and the pixel size), so the folder can be stitched again later.
    When Quark's stitching is installed (``quark_stitch``) the mosaic is made
    by it: the shading every tile shares is measured from the tiles
    themselves and divided out, and tiles are placed by their overlaps and
    blended. Otherwise (or for a channel Quark cannot do) the tiles are
    placed by stage position as before.
    """
    def _status(msg):
        if status_cb:
            status_cb(msg)

    enabled = [ch for ch in CHANNELS
               if ch in channel_settings and channel_settings[ch].enabled]
    if not enabled:
        _status('Tile scan: no channels enabled ("Use in protocol")')
        return {}
    collected: dict[str, list[np.ndarray]] = {ch: [] for ch in enabled}
    writer = None
    in_one_file: list[str] = []     # single-page tiles the one file also holds
    if save_format != 'single':
        import well_file
        kind = well_file.container(save_format)
        os.makedirs(out_dir, exist_ok=True)
        writer = well_file.WellWriter(
            os.path.join(out_dir, 'scan' + well_file.EXTENSION[kind]), kind,
            um_per_px=um_per_px, info={'kind': 'tile scan'})
    used_positions: list[tuple[float, float]] = []
    used_indices: list[int] = []    # the number in each tile's file name
    n_txt = str(total) if total else '...'

    i = -1
    for (x, y) in positions:
        i += 1
        if cancel.is_set():
            _status('Tile scan stopped')
            break
        if not in_stage_bounds(x, y):
            continue
        _status(f'Tile {i + 1}/{n_txt}: moving to '
                f'({x / 1000:.2f}, {y / 1000:.2f}) mm')
        hw.move_xy(x, y)
        base_z = surface.z_at(x, y) if surface is not None else None
        used_positions.append((x, y))
        used_indices.append(i)
        for ch in enabled:
            if cancel.is_set():
                break
            cs = channel_settings[ch]
            z_now = None
            if base_z is not None:
                z_off = cs.z_offset_um if use_channel_z_offsets else 0.0
                z_now = base_z + z_off
                hw.move_z(z_now)
            hw.set_channel(ch, cs)
            frame = hw.grab_settled(settle_s=settle_s)
            if frame is None:
                _status(f'Tile {i + 1}: no frame for {ch}')
                continue
            if shading is not None and shading.enabled:
                if z_now is None and shading.has_stack(ch):
                    z_now = hw.get_pos()[2]
                frame = shading.apply(frame, ch, z_now)
            tile_path = os.path.join(out_dir, f'tile_{i:04d}_{ch}.tiff')
            save_image(tile_path, frame)
            if writer is not None:
                plane = well_file.storable(frame)
                if plane is not None:
                    try:
                        writer.add(plane, tile=f'tile_{i:04d}', channel=ch,
                                   x_um=x, y_um=y, z_um=z_now)
                        in_one_file.append(tile_path)
                    except Exception as e:
                        # (A frame of another size: it stays a file of its own.)
                        _status(f'Tile {i + 1} {ch} kept as its own file: {e}')
            collected[ch].append(frame)
            if on_tile is not None:
                try:
                    on_tile(ch, frame, x, y)
                except Exception:
                    pass
    hw.leds_off()
    one_file_done = False
    if writer is not None:
        # Finished before the stitching, which may read it.
        try:
            writer.close()
            one_file_done = True
        except Exception as e:
            _status(f'The one file could not be finished ({e}): the single tiles are kept')

    # The record that lets this folder be stitched again (by Quark, or by
    # quark_stitch.py from the command line), whether or not it is stitched now.
    quark_note = ''
    try:
        import quark_stitch
        quark_stitch.write_tile_scan_record(
            out_dir, [(i, x, y) for i, (x, y) in zip(used_indices, used_positions)],
            um_per_px, enabled,
            shading_applied=bool(shading is not None and shading.enabled))
    except Exception as e:
        quark_stitch = None
        quark_note = f' (no tile_scan.json: {e})'

    stitched_paths: dict[str, str] = {}
    if stitch:
        mosaics: dict[str, np.ndarray] = {}
        # As one picture first (seamless.py: tiles matched on their
        # overlaps, each tile levelled to its neighbours, blended).
        full = [ch for ch in enabled
                if collected[ch] and len(collected[ch]) == len(used_positions)]
        if len(used_positions) >= 2 and full and um_per_px > 0:
            try:
                mosaics, said = stitch_seamless(
                    {ch: collected[ch] for ch in full}, used_positions,
                    um_per_px, status_cb=_status, ref=stitch_ref)
                quark_note = ' | ' + ' | '.join(said) if said else ''
            except Exception as e:
                mosaics = {}
                quark_note = f' | stitching as one picture failed: {e}'
        if not mosaics and quark_stitch is not None and len(used_positions) >= 2:
            if quark_stitch.available():
                try:
                    mosaics, infos = quark_stitch.stitch_tile_scan(
                        out_dir, enabled, status_cb=_status)
                    said = [quark_stitch.describe(infos[ch]) for ch in enabled if ch in infos]
                    quark_note = ' | ' + ' | '.join(said) if said else ''
                except Exception as e:
                    mosaics = {}
                    quark_note = f' | Quark stitching failed, plain stitch used: {e}'
            else:
                quark_note = ' | plain stitch (Quark stitching not installed)'
        for ch in enabled:
            tiles = collected[ch]
            mosaic = mosaics.get(ch)
            if mosaic is None and len(tiles) == len(used_positions) and tiles:
                _status(f'Stitching {ch} ({len(tiles)} tiles)...')
                mosaic = stitch_tiles(tiles, used_positions, um_per_px)
            if mosaic is not None:
                p = os.path.join(out_dir, f'stitched_{ch}.tiff')
                save_image(p, mosaic)
                stitched_paths[ch] = p
    if one_file_done:
        # The one file holds them: the single-page tiles are not kept.
        for tile_path in in_one_file:
            try:
                os.remove(tile_path)
            except OSError:
                pass
    _status(f'Tile scan finished ({len(used_positions)} tiles) -> {out_dir}{quark_note}')
    return stitched_paths


def run_z_stack(hw: ScopeHW,
                channel_settings: dict[str, ChannelSettings],
                channels: list[str],
                center_z_um: float,
                shading: ShadingCorrector | None,
                out_dir: str,
                cancel: threading.Event,
                status_cb=None,
                settle_s: float = 0.1,
                use_channel_z_offsets: bool = True,
                save_format: str = 'single',
                um_per_px: float = 0.0) -> None:
    """Acquire a z-stack for each channel using its own z-stack config.

    The stack is centered on ``center_z_um`` plus the channel's chromatic
    offset; range/step come from the channel's ZStackConfig.
    """
    def _status(msg):
        if status_cb:
            status_cb(msg)

    import well_file
    saver = well_file.StackSaver(
        out_dir, save_format,
        {ch: zstack_planes(center_z_um, channel_settings[ch],
                           use_channel_z_offsets, force_stack=True)
         for ch in channels if channel_settings.get(ch) is not None},
        um_per_px=um_per_px, single_writer=save_image)
    for ch in channels:
        if cancel.is_set():
            break
        cs = channel_settings.get(ch)
        if cs is None:
            continue
        # Top of the range first, stepping down through the center.
        zs = zstack_planes(center_z_um, cs, use_channel_z_offsets,
                           force_stack=True)[::-1]
        hw.set_channel(ch, cs)
        _status(f'Z-stack {ch}: {len(zs)} slices '
                f'({zs[0]:.1f} to {zs[-1]:.1f} um)')
        for j, z in enumerate(zs):
            if cancel.is_set():
                break
            hw.move_z(float(z))
            frame = hw.grab_settled(settle_s=settle_s)
            if frame is None:
                continue
            if shading is not None and shading.enabled:
                frame = shading.apply(frame, ch, float(z))
            saver.save(frame, ch, j, float(z))
    hw.move_z(center_z_um)
    hw.leds_off()
    _status(f'Z-stack finished -> {saver.close()}')


def run_z_planes(hw: ScopeHW,
                 channel_settings: dict[str, ChannelSettings],
                 channels: list[str],
                 planes_um: list[float],
                 shading: ShadingCorrector | None,
                 out_dir: str,
                 cancel: threading.Event,
                 status_cb=None,
                 settle_s: float = 0.1,
                 return_z_um: float | None = None,
                 order: str = 'slice',
                 save_format: str = 'single',
                 um_per_px: float = 0.0) -> int:
    """Acquire the channels at exactly the given Z planes, in the order
    given (a stack set by its begin and end, or a centre and a range).

    ``order`` 'slice': every channel at one plane, then the next plane
    (one Z move per plane, the channels of a plane taken together).
    'channel': the whole stack in one channel, then the same stack in
    the next. The planes are absolute: no chromatic offset is added. Z
    returns to ``return_z_um`` at the end (default: the first plane).
    Returns the number of images saved."""
    def _status(msg):
        if status_cb:
            status_cb(msg)

    zs = [max(float(z), 0.0) for z in planes_um]
    chans = [ch for ch in channels if channel_settings.get(ch) is not None]
    if not zs or not chans:
        return 0
    if order == 'channel':
        shots = [(ch, j) for ch in chans for j in range(len(zs))]
    else:
        shots = [(ch, j) for j in range(len(zs)) for ch in chans]
    import well_file
    saver = well_file.StackSaver(out_dir, save_format, {ch: zs for ch in chans},
                                 um_per_px=um_per_px, single_writer=save_image)
    saved = 0
    at_ch = at_j = None
    for ch, j in shots:
        if cancel.is_set():
            break
        z = zs[j]
        if j != at_j:
            hw.move_z(z)
            at_j = j
        if ch != at_ch:
            hw.set_channel(ch, channel_settings[ch])
            at_ch = ch
        _status(f'Z-stack plane {j + 1}/{len(zs)} ({z:.1f} um) {ch}')
        frame = hw.grab_settled(settle_s=settle_s)
        if frame is None:
            continue
        if shading is not None and shading.enabled:
            frame = shading.apply(frame, ch, z)
        saver.save(frame, ch, j, z)
        saved += 1
    hw.move_z(zs[0] if return_z_um is None else float(return_z_um))
    hw.leds_off()
    _status(f'Z-stack {"STOPPED" if cancel.is_set() else "finished"}: '
            f'{saved} images -> {saver.close()}')
    return saved


def measure_image_shift(img_a: np.ndarray, img_b: np.ndarray,
                        downsample_to: int = 512):
    """Translation of img_b relative to img_a in full-res pixels via phase
    correlation. Returns (dx_px, dy_px, response) or None. Image coords:
    +x right, +y down."""
    if cv2 is None or img_a is None or img_b is None:
        return None
    if img_a.shape != img_b.shape or img_a.size == 0:
        return None
    f = max(img_a.shape[0] // downsample_to, 1)
    a = img_a[::f, ::f].astype(np.float32)
    b = img_b[::f, ::f].astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    try:
        # Hanning window: without it the frame edges dominate the
        # correlation and bias the measured shift.
        win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
        (sx, sy), resp = cv2.phaseCorrelate(a, b, win)
    except Exception:
        return None
    return sx * f, sy * f, float(resp)


# What a measured pixel-to-stage calibration must look like to be used:
# the stage's X and Y move the image at right angles (within this many
# degrees), equally far (within this ratio), at the scale the objective
# gives (within this factor), and not mirrored compared with the
# calibrations before it.
CAL_MAX_SKEW_DEG = 15.0
CAL_MAX_AXIS_RATIO = 1.25
CAL_MAX_SCALE_FACTOR = 1.6


def calibration_problem(A, um_per_px: float | None = None,
                        handed: int | None = None) -> str | None:
    """Why the pixel-shift-per-stage-um matrix ``A`` (columns: the image
    shift of 1 um of stage X, of stage Y) cannot be right, in words, or
    None when it can. ``um_per_px``: the scale the objective gives in the
    same pixels; ``handed``: the sign of the determinant of the
    calibrations accepted before (a mirror in the image cannot appear by
    itself)."""
    try:
        A = np.asarray(A, dtype=np.float64)
    except Exception:
        return 'not a calibration'
    if A.shape != (2, 2) or not np.all(np.isfinite(A)):
        return 'not a calibration'
    n = np.linalg.norm(A, axis=0)
    if n.min() <= 1e-9:
        return 'a stage axis did not move the image'
    ratio = float(n.max() / n.min())
    if ratio > CAL_MAX_AXIS_RATIO:
        return (f'the stage X and Y moved the image {ratio:.2f} times as '
                f'far as each other (they move it equally)')
    cos = float(A[:, 0] @ A[:, 1] / (n[0] * n[1]))
    angle = math.degrees(math.acos(min(max(cos, -1.0), 1.0)))
    if abs(angle - 90.0) > CAL_MAX_SKEW_DEG:
        return (f'the stage X and Y moved the image {angle:.0f} degrees '
                f'apart (they move it at right angles)')
    if um_per_px:
        measured = 1.0 / float(n.mean())
        k = measured / float(um_per_px)
        if not 1.0 / CAL_MAX_SCALE_FACTOR <= k <= CAL_MAX_SCALE_FACTOR:
            return (f'it measures {measured:.3f} um per pixel, the '
                    f'objective selected gives {float(um_per_px):.3f} (is '
                    f'that the objective on the microscope?)')
    if handed and int(np.sign(np.linalg.det(A))) != int(np.sign(handed)):
        return ('the image would be mirrored compared with the '
                'calibrations before')
    return None


def shift_direction_agrees(planned_px, measured_px,
                           max_deg: float = 25.0) -> bool:
    """Whether the image moved in (about) the planned direction."""
    p = np.asarray(planned_px, dtype=np.float64)[:2]
    m = np.asarray(measured_px, dtype=np.float64)[:2]
    if np.linalg.norm(p) < 1e-9 or np.linalg.norm(m) < 1e-9:
        return False
    cos = float(p @ m / (np.linalg.norm(p) * np.linalg.norm(m)))
    return cos >= math.cos(math.radians(max_deg))


def centering_scale(planned_px, measured_px) -> float | None:
    """How far the image moved along the planned shift, as a fraction of
    it: 1 = as planned, 2 = twice as far (the pixel-to-stage calibration
    is not that of the lens in use), 0 = not at all. None for no plan."""
    px, py = float(planned_px[0]), float(planned_px[1])
    n2 = px * px + py * py
    if n2 < 1e-9:
        return None
    return (float(measured_px[0]) * px + float(measured_px[1]) * py) / n2


def trim_allowed(planned_px, resid_px, frame_min_px: float,
                 arrived: bool, floor_px: float = 40.0) -> bool:
    """Whether the offset still measured after a centering move may be
    corrected with one small move. Not when the stage had not arrived
    when the check frame was taken, and not when the offset is the move
    itself over again and the move was a long one: then the frame shows
    the view from before the move, and "correcting" it would make the
    move a second time. A move shorter than ``floor_px`` can be lost
    whole in the drive's backlash, so there the full offset is made up."""
    err = math.hypot(float(resid_px[0]), float(resid_px[1]))
    move = math.hypot(float(planned_px[0]), float(planned_px[1]))
    if not arrived or not 3.0 < err < 0.12 * frame_min_px:
        return False
    return err <= max(0.6 * move, float(floor_px))


def locate_patch(img_a: np.ndarray, point_xy: tuple[float, float],
                 img_b: np.ndarray, expected_xy: tuple[float, float],
                 patch_px: int = 96, search_frac: float = 0.15,
                 work_size: int = 1024):
    """Find where the neighbourhood of ``point_xy`` in ``img_a`` ended up
    in ``img_b``, searching around ``expected_xy``.

    Used to check a "bring this point to the center" stage move: unlike a
    whole-frame correlation it stays reliable when the two frames barely
    overlap, because only the small patch around the clicked point has to
    be visible in both. Returns (x, y, score) in full-resolution pixels
    of ``img_b`` (score: normalized correlation, 1 = perfect) or None."""
    if cv2 is None or img_a is None or img_b is None:
        return None
    if img_a.shape != img_b.shape or img_a.ndim != 2 or img_a.size == 0:
        return None
    f = max(min(img_a.shape) // work_size, 1)
    a = img_a[::f, ::f].astype(np.float32)
    b = img_b[::f, ::f].astype(np.float32)
    h, w = a.shape
    half = max(min(patch_px // 2, h // 4, w // 4), 4)
    px, py = point_xy[0] / f, point_xy[1] / f
    # Patch around the point, slid inward where the point is near an edge.
    x0 = int(round(min(max(px - half, 0), w - 2 * half)))
    y0 = int(round(min(max(py - half, 0), h - 2 * half)))
    tmpl = a[y0:y0 + 2 * half, x0:x0 + 2 * half]
    if float(tmpl.std()) < 1e-3:
        return None                              # featureless
    off_x, off_y = px - x0, py - y0              # point inside the patch
    r = int(search_frac * min(h, w))
    ex, ey = expected_xy[0] / f, expected_xy[1] / f
    sx0 = int(round(min(max(ex - off_x - r, 0), w - 2 * half)))
    sy0 = int(round(min(max(ey - off_y - r, 0), h - 2 * half)))
    sx1 = int(round(min(max(ex - off_x + r + 2 * half, sx0 + 2 * half), w)))
    sy1 = int(round(min(max(ey - off_y + r + 2 * half, sy0 + 2 * half), h)))
    search = b[sy0:sy1, sx0:sx1]
    try:
        res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
    except Exception:
        return None
    return ((sx0 + loc[0] + off_x) * f, (sy0 + loc[1] + off_y) * f,
            float(score))


def channel_settings_to_dict(cs: dict[str, ChannelSettings]) -> dict:
    return {k: asdict(v) for k, v in cs.items()}


# ----------------------------------------------------- plate calibration

@dataclass
class CalTarget:
    """One guided calibration position (LAS X style)."""
    label: str                 # e.g. "A1 12 o'clock"
    plate_mm: tuple[float, float]   # nominal position, plate top-left origin
    marked_stage_um: tuple[float, float] | None = None


# The Lumascope's stage against a plate in its holder (as the stock
# software has it: "plate coordinates from top left, stage coordinates
# from bottom right"): stage +X goes toward column 1 and stage +Y toward
# row A, so A1 is at the HIGH-X, HIGH-Y corner of the travel.
STAGE_AXES = (-1.0, -1.0)
# The camera picture against the stage: when the stage moves +X the
# picture's content moves toward -x, and the same in y (measured with the
# 4x and the 10x; the image-motion calibration gives it for the lens in use).
IMAGE_AXES = (-1.0, -1.0)


def view_turned(image_axes, plate_axes) -> bool:
    """Whether the camera picture is the plate seen turned by 180 degrees.

    ``image_axes``: the signs of the picture's shift for stage +X and +Y;
    ``plate_axes``: the signs of the stage move for plate +x (toward the
    last column) and +y (toward the last row). Going toward the last
    column the stage moves by plate_axes[0], the picture's content by
    image_axes[0] * plate_axes[0], and the view the other way: when that
    product is positive the view pans LEFT in the picture while it goes
    RIGHT on the plate (and the same in y)."""
    return image_axes[0] * plate_axes[0] > 0 and \
        image_axes[1] * plate_axes[1] > 0


class PlateCalibration:
    """LAS X-style plate calibration.

    Guided targets: the 12, 3, 6 and 9 o'clock well-edge positions of A1,
    the 9 o'clock position of the last well of the first row, and the
    12 o'clock position of the last well of the first column. The user
    centers the FOV on each physical position and marks it.

    From the six marks we solve:
    - the A1 well center (stage um) and the measured well diameter,
    - a full 2x2 affine mapping plate-mm -> stage-um, which captures the
      well spacing/distances, any plate rotation, and axis directions.
    """

    def __init__(self, labware):
        self.labware = labware
        self.targets = self._build_targets(labware)
        self.index = 0
        # Results
        self.a1_center_stage_um: tuple[float, float] | None = None
        self.matrix: list[list[float]] | None = None   # 2x2, mm -> um
        self.measured_well_diameter_mm: float | None = None
        self.rotation_deg: float | None = None
        self.measured_spacing_x_mm: float | None = None
        self.measured_spacing_y_mm: float | None = None
        # Measured well size in the labware's own plate units (what the
        # map draws and the sampling fills).
        self.measured_well_x_mm: float | None = None
        self.measured_well_y_mm: float | None = None

    @staticmethod
    def _build_targets(lw) -> list[CalTarget]:
        rx = lw.well_size_x_mm / 2.0
        ry = lw.well_size_y_mm / 2.0
        a1x, a1y = lw.a1_offset_x_mm, lw.a1_offset_y_mm
        last_col = lw.cols - 1
        last_row = lw.rows - 1
        row_end_x = a1x + last_col * lw.spacing_x_mm
        col_end_y = a1y + last_row * lw.spacing_y_mm
        first_row_name = lw.get_well_name(0, last_col)
        first_col_name = lw.get_well_name(last_row, 0)
        return [
            CalTarget("A1 12 o'clock", (a1x, a1y - ry)),
            CalTarget("A1 3 o'clock", (a1x + rx, a1y)),
            CalTarget("A1 6 o'clock", (a1x, a1y + ry)),
            CalTarget("A1 9 o'clock", (a1x - rx, a1y)),
            CalTarget(f"{first_row_name} 9 o'clock",
                      (row_end_x - rx, a1y)),
            CalTarget(f"{first_col_name} 12 o'clock",
                      (a1x, col_end_y - ry)),
        ]

    @property
    def current(self) -> CalTarget:
        return self.targets[self.index]

    @property
    def complete(self) -> bool:
        return all(t.marked_stage_um is not None for t in self.targets)

    def mark_current(self, stage_x_um: float, stage_y_um: float) -> None:
        self.targets[self.index].marked_stage_um = (float(stage_x_um),
                                                    float(stage_y_um))

    def next(self) -> bool:
        if self.index < len(self.targets) - 1:
            self.index += 1
            return True
        return False

    def prev(self) -> bool:
        if self.index > 0:
            self.index -= 1
            return True
        return False

    def provisional_solve(self) -> bool:
        """Axis-aligned estimate from the four A1 edge marks, used to
        auto-drive the stage near the remaining targets."""
        if any(t.marked_stage_um is None for t in self.targets[:4]):
            return False
        lw = self.labware
        m12, m3, m6, m9 = [np.asarray(t.marked_stage_um, dtype=np.float64)
                           for t in self.targets[:4]]
        c_a1 = (m12 + m3 + m6 + m9) / 4.0
        self.a1_center_stage_um = (float(c_a1[0]), float(c_a1[1]))
        # Only the DIRECTIONS of the plate axes come from the A1 marks.
        # The stage reads true micrometres, so one plate millimetre is
        # 1000 um whatever the size of the well turns out to be (scaling
        # by measured/catalogue well size sent the stage to the wrong
        # row for a plate with smaller wells than the definition).
        dx, dy = m3 - m9, m6 - m12
        lx, ly = float(np.linalg.norm(dx)), float(np.linalg.norm(dy))
        if lx < 1.0 or ly < 1.0:
            return False
        ex, ey = dx / lx * 1000.0, dy / ly * 1000.0
        # Targets are defined with the catalogue well radius; aim at the
        # rim of the well as measured instead.
        kx = (lx / 2000.0) / (lw.well_size_x_mm / 2.0)
        ky = (ly / 2000.0) / (lw.well_size_y_mm / 2.0)
        self._rim_scale = (kx, ky)
        self.matrix = [[float(ex[0]), float(ey[0])],
                       [float(ex[1]), float(ey[1])]]
        return True

    def estimate_stage_for(self, target: CalTarget, fallback_transform,
                           signs: tuple[float, float] = (1.0, 1.0)
                           ) -> tuple[float, float] | None:
        """Best-known stage position for a target: its own mark, else the
        current (possibly partial) solve, else the nominal plate offset
        from the nearest target already marked (``signs`` = stage axis
        directions), else the caller's transform."""
        if target.marked_stage_um is not None:
            return target.marked_stage_um
        if self.matrix is not None and self.a1_center_stage_um is not None:
            lw = self.labware
            kx, ky = getattr(self, '_rim_scale', (1.0, 1.0))
            px, py = target.plate_mm
            i = self.targets.index(target)
            if i == 4:      # last well of the first row, 9 o'clock rim
                px += lw.well_size_x_mm / 2.0 * (1.0 - kx)
            elif i == 5:    # last well of the first column, 12 o'clock rim
                py += lw.well_size_y_mm / 2.0 * (1.0 - ky)
            return self.plate_mm_to_stage_um(px, py)
        marked = [t for t in self.targets if t.marked_stage_um is not None]
        if marked:
            ref = min(marked, key=lambda t: math.hypot(
                t.plate_mm[0] - target.plate_mm[0],
                t.plate_mm[1] - target.plate_mm[1]))
            return (ref.marked_stage_um[0] + (target.plate_mm[0]
                                              - ref.plate_mm[0]) * 1000.0 * signs[0],
                    ref.marked_stage_um[1] + (target.plate_mm[1]
                                              - ref.plate_mm[1]) * 1000.0 * signs[1])
        if fallback_transform is not None:
            lw = self.labware
            rel = (target.plate_mm[0] - lw.a1_offset_x_mm,
                   target.plate_mm[1] - lw.a1_offset_y_mm)
            return fallback_transform(rel[0], rel[1])
        return None

    def solve(self) -> bool:
        """Compute A1 center, well size, spacing, rotation and the affine
        plate->stage transform from the six marks."""
        if not self.complete:
            return False
        lw = self.labware
        m12, m3, m6, m9, m_row, m_col = [np.asarray(t.marked_stage_um,
                                                    dtype=np.float64)
                                         for t in self.targets]
        # A1 center: midpoints of the opposing edge marks.
        c_a1 = (m12 + m3 + m6 + m9) / 4.0
        self.a1_center_stage_um = (float(c_a1[0]), float(c_a1[1]))

        # Everything comes from the marks; the catalogue well size is
        # not used. The well across (3 minus 9 o'clock) and down (6 minus
        # 12 o'clock) give the well size and the plate axes. The center
        # of the last well of the first row is its 9 o'clock mark plus
        # half the well across; the center of the last well of the first
        # column is its 12 o'clock mark plus half the well down.
        across, down = m3 - m9, m6 - m12
        l_across = float(np.linalg.norm(across))
        l_down = float(np.linalg.norm(down))
        if l_across < 1.0 or l_down < 1.0:
            return False
        last_col = lw.cols - 1
        last_row = lw.rows - 1
        c_row = m_row + across / 2.0
        c_col = m_col + down / 2.0
        # Column k of the matrix: stage um per plate mm along that axis,
        # so that well (row, col) of the definition lands on the measured
        # well centers, evenly spaced between A1 and the far wells.
        if last_col > 0 and lw.spacing_x_mm:
            mx = (c_row - c_a1) / (last_col * lw.spacing_x_mm)
        else:
            mx = across / l_across * 1000.0
        if last_row > 0 and lw.spacing_y_mm:
            my = (c_col - c_a1) / (last_row * lw.spacing_y_mm)
        else:
            my = down / l_down * 1000.0
        M = np.column_stack([mx, my])
        if abs(float(np.linalg.det(M))) < 1e-6:
            return False
        self.matrix = [[float(M[0, 0]), float(M[0, 1])],
                       [float(M[1, 0]), float(M[1, 1])]]

        scale_x = float(np.linalg.norm(M[:, 0]))   # um per plate-mm along x
        scale_y = float(np.linalg.norm(M[:, 1]))
        # Well size and pitch in real millimetres (for display)...
        self.measured_well_diameter_mm = (l_across + l_down) / 2000.0
        self.rotation_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        if last_col > 0:
            self.measured_spacing_x_mm = \
                float(np.linalg.norm(c_row - c_a1)) / 1000.0 / last_col
        if last_row > 0:
            self.measured_spacing_y_mm = \
                float(np.linalg.norm(c_col - c_a1)) / 1000.0 / last_row
        # ...and the well size in the definition's plate units (for the
        # map and for filling a well with sites).
        self.measured_well_x_mm = l_across / scale_x
        self.measured_well_y_mm = l_down / scale_y
        return True

    def scale_ok(self, tolerance: float = 0.03) -> bool:
        """The measured geometry is taken as it is: the catalogue pitch
        and well size are not a condition. Only what no plate of this
        class can be is refused: rows and columns spaced in a different
        proportion from the class (a mark on the wrong well does that),
        or wells that would overlap."""
        if self.matrix is None:
            return True
        if self.complete:
            return not self.scale_problems(tolerance)
        M = np.asarray(self.matrix, dtype=np.float64)
        sx = float(np.linalg.norm(M[:, 0]))
        sy = float(np.linalg.norm(M[:, 1]))
        return sy > 0 and abs(sx / sy - 1.0) <= tolerance

    def scale_problems(self, tolerance: float = 0.03
                       ) -> list[tuple[int, str]]:
        """(target index, explanation) for a far mark that cannot be on
        the well it is meant for, judged from the measurements alone."""
        if self.matrix is None or not self.complete:
            return []
        lw = self.labware
        M = np.asarray(self.matrix, dtype=np.float64)
        # (target, far-well index, catalogue pitch, measured um per
        # catalogue mm, measured well in catalogue mm, well namer)
        axes = [(4, lw.cols - 1, lw.spacing_x_mm,
                 float(np.linalg.norm(M[:, 0])), self.measured_well_x_mm,
                 lambda k: lw.get_well_name(0, k)),
                (5, lw.rows - 1, lw.spacing_y_mm,
                 float(np.linalg.norm(M[:, 1])), self.measured_well_y_mm,
                 lambda k: lw.get_well_name(k, 0))]
        out = []
        # Wells cannot overlap: the pitch must be larger than the well.
        for idx, last, pitch, scale, well, name_of in axes:
            if last > 0 and pitch and well and well >= pitch:
                out.append((idx, (
                    f'{self.targets[idx].label} was confirmed only '
                    f'{last * pitch * scale / 1e6:.1f} mm from A1, which '
                    f'would make the wells overlap')))
        if out:
            return out
        (_, last_x, pitch_x, sx, _, _), (_, last_y, pitch_y, sy, _, _) = axes
        if last_x <= 0 or last_y <= 0 or not pitch_x or not pitch_y \
                or sx <= 0 or sy <= 0:
            return []
        # Rows and columns of one plate class keep their proportion
        # (equal pitch on a standard plate). The two far marks check
        # each other; no absolute size is assumed.
        if abs(sx / sy - 1.0) <= tolerance:
            return []
        # Which of the two? The one whose pitch is further from the
        # catalogue value is the likelier slip (a hint, nothing more).
        bad, good = (axes[0], axes[1]) if abs(sx - 1000.0) >= \
            abs(sy - 1000.0) else (axes[1], axes[0])
        idx, last, pitch, scale, _, name_of = bad
        label = self.targets[idx].label
        wells = last * scale / good[3]     # in pitches of the other axis
        k = int(round(wells))
        real = pitch * scale / 1000.0
        other = good[2] * good[3] / 1000.0
        if 0 < k != last and abs(wells - k) < 0.2:
            text = (f'{label} was confirmed {wells:.1f} wells from A1. '
                    f'That is well {name_of(k) if k < last else "beyond " + name_of(last)}, '
                    f'not {name_of(last)}')
        else:
            text = (f'{label} gives a well pitch of {real:.2f} mm, but the '
                    f'other direction measures {other:.2f} mm')
        return [(idx, text)]

    # ------------------------------------------------------- transforms

    def plate_mm_to_stage_um(self, plate_x_mm: float,
                             plate_y_mm: float) -> tuple[float, float]:
        """Plate coords (top-left origin, mm) -> stage um via the solve."""
        lw = self.labware
        rel = np.array([plate_x_mm - lw.a1_offset_x_mm,
                        plate_y_mm - lw.a1_offset_y_mm])
        M = np.asarray(self.matrix)
        c = np.asarray(self.a1_center_stage_um)
        out = c + M @ rel
        return float(out[0]), float(out[1])

    def stage_um_to_plate_mm(self, x_um: float,
                             y_um: float) -> tuple[float, float] | None:
        try:
            M = np.asarray(self.matrix)
            c = np.asarray(self.a1_center_stage_um)
            rel = np.linalg.solve(M, np.array([x_um, y_um]) - c)
        except Exception:
            return None
        lw = self.labware
        return (float(rel[0]) + lw.a1_offset_x_mm,
                float(rel[1]) + lw.a1_offset_y_mm)

    def backwards(self) -> bool:
        """Whether this calibration has the plate the wrong way round for
        the Lumascope's stage (``STAGE_AXES``): the last column toward
        stage +X and the last row toward stage +Y. That is what a guided
        calibration gave while the guide went to the wrong corner: the
        well it called A1 was the last well of the last row."""
        if self.matrix is None:
            return False
        M = np.asarray(self.matrix, dtype=np.float64)
        return bool(M[0, 0] * STAGE_AXES[0] < 0 and M[1, 1] * STAGE_AXES[1] < 0)

    def turn_180(self) -> None:
        """The same measured plate with its wells named the other way
        round: what was called A1 is the last well of the last row, and
        the other way about. The marks are dropped (they were of wells
        under their old names)."""
        if self.matrix is None or self.a1_center_stage_um is None:
            return
        lw = self.labware
        M = np.asarray(self.matrix, dtype=np.float64)
        span = np.array([(lw.cols - 1) * lw.spacing_x_mm,
                         (lw.rows - 1) * lw.spacing_y_mm], dtype=np.float64)
        a1 = np.asarray(self.a1_center_stage_um, dtype=np.float64) + M @ span
        self.a1_center_stage_um = (float(a1[0]), float(a1[1]))
        M = -M
        self.matrix = [[float(M[0, 0]), float(M[0, 1])],
                       [float(M[1, 0]), float(M[1, 1])]]
        for t in self.targets:
            t.marked_stage_um = None
        self.index = 0

    def to_dict(self) -> dict:
        return {
            'labware_name': getattr(self.labware, 'name', ''),
            'a1_center_stage_um': self.a1_center_stage_um,
            'matrix': self.matrix,
            'measured_well_diameter_mm': self.measured_well_diameter_mm,
            'rotation_deg': self.rotation_deg,
            'measured_spacing_x_mm': self.measured_spacing_x_mm,
            'measured_spacing_y_mm': self.measured_spacing_y_mm,
            'measured_well_x_mm': self.measured_well_x_mm,
            'measured_well_y_mm': self.measured_well_y_mm,
            'marks': [t.marked_stage_um for t in self.targets],
        }

    def from_dict(self, d: dict) -> None:
        a1 = d.get('a1_center_stage_um')
        self.a1_center_stage_um = tuple(a1) if a1 else None
        self.matrix = d.get('matrix')
        self.measured_well_diameter_mm = d.get('measured_well_diameter_mm')
        self.rotation_deg = d.get('rotation_deg')
        self.measured_spacing_x_mm = d.get('measured_spacing_x_mm')
        self.measured_spacing_y_mm = d.get('measured_spacing_y_mm')
        self.measured_well_x_mm = d.get('measured_well_x_mm')
        self.measured_well_y_mm = d.get('measured_well_y_mm')
        marks = d.get('marks') or []
        for t, m in zip(self.targets, marks):
            t.marked_stage_um = tuple(m) if m else None


def hdr_setting(n, step) -> tuple[int, float]:
    """(exposures, step) of extended dynamic range, made valid."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = 1
    try:
        step = float(step)
    except (TypeError, ValueError):
        step = 16.0
    return (n if n in (1, 2, 3) else 1,
            step if 1.5 <= step <= 64.0 else 16.0)


def channel_settings_from_dict(d: dict) -> dict[str, ChannelSettings]:
    out = default_channel_settings()
    for ch, v in (d or {}).items():
        if ch not in out:
            continue
        z = v.get('zstack', {})
        out[ch] = ChannelSettings(
            exposure_ms=float(v.get('exposure_ms', 20.0)),
            gain_db=float(v.get('gain_db', 0.0)),
            led_power=int(v.get('led_power', 50)),
            enabled=bool(v.get('enabled', False)),
            z_offset_um=float(v.get('z_offset_um', 0.0)),
            zstack=ZStackConfig(
                enabled=bool(z.get('enabled', False)),
                range_um=float(z.get('range_um', 50.0)),
                step_um=float(z.get('step_um', 5.0)),
            ),
        )
        try:
            b = int(v.get('binning', 1))
        except (TypeError, ValueError):
            b = 1
        out[ch].binning = b if b in AF_BINNINGS else 1
        out[ch].hdr_n, out[ch].hdr_step = hdr_setting(
            v.get('hdr_n', 1), v.get('hdr_step', 16.0))
        if ch == AF_CHANNEL:
            # Never imaged: no stack, no colour offset; its own light.
            a = out[ch]
            a.z_offset_um = 0.0
            a.zstack.enabled = False
            a.hdr_n = 1
            a.source = v.get('source') if v.get('source') in CHANNELS \
                else 'BF'
            for light, kept in (v.get('lights') or {}).items():
                try:
                    if light in CHANNELS:
                        a.lights[light] = [float(kept[0]), float(kept[1]),
                                           int(kept[2])]
                except (TypeError, ValueError, IndexError):
                    pass
    # One binning for all the imaged colours.
    set_imaging_binning(out, imaging_binning(out))
    return out
