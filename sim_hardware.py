"""Simulated Lumascope hardware: camera, LED board and motor stage.

Stand-ins for the stock Etaluma drivers ``pyloncamera.PylonCamera``,
``ledboard.LEDBoard`` and ``motorboard.MotorBoard`` with the methods and
attributes this application uses (``acquisition.ScopeHW``, ``park_guard``
and ``lumaviewpro._init_hardware``). ``install()`` puts them into
``sys.modules`` under the stock names; ``luma_sim.py`` does that before it
imports the app. The classes live in THIS module, so
``type(stage).__module__`` is ``'sim_hardware'`` and the app does not start
the park guard for them.

The world (``SimWorld``, one shared by the three devices)
-------------------------------------------------------
- Stage: X 0..120000 um, Y 0..80000 um, Z 0..14000 um (Z 0 = objective all
  the way down). Moves take time: XY 40 mm/s, Z 5 mm/s, at least 40 ms;
  ``target_status`` is True once the axis has arrived. ``zhome`` lowers Z,
  ``xyhome`` (blocking) lowers Z and homes X and Y to 0, ``xycenter`` goes
  to (60000, 40000).
- Specimen: the labware selected in the app (``labware_fn``; default the
  96-well plate) lies centred on the stage, as ``_default_a1_stage``
  assumes, shifted by ``PLATE_OFFSET_UM`` (so a plate calibration has
  something to find). Every well holds cells (density differs per well):
  nuclei (BLUE), cytoplasm in 75 % of them (GREEN), 30 % with a RED
  marker. Positions are a hash of the plate coordinates, so a place always
  shows the same cells. Transmitted light (BF / PC / DF) shows the cells
  as dark/bright rings, the well wall, the meniscus darkening near it and
  a lamp hot spot; outside the wells only plastic.
- Focus: best at ``FOCUS_Z_UM`` (3500 um) plus a small plate tilt and a
  few um per well. Away from it the image is blurred by a Gaussian of
  ``8 um * |dz| / D``, D the depth of field: the selected objective's
  ``AF_max`` (``dof_fn``; 72 um for the 4x), else ``144 * um_per_px``.
  So autofocus finds a sharp peak.
- Camera: a 1900 x 1900 mono sensor, Mono8 / Mono12 (uint8 / uint16),
  exposure 0.021..1000 ms, gain 0..24 dB. Brightness = pattern x LED mA x
  exposure x gain (plus the bleaching below), with shot noise (10000 e-
  full well at 0 dB), read noise and a small offset: no light gives a dark
  frame with noise. A grab thread takes frames at the camera's rate, one
  every max(exposure, readout); readout is 13.85 us a line, at least
  5.43 ms (184 frames/s), 26 ms for the full frame (38 frames/s); fewer
  than 32 lines are read as slowly as the full frame (as the real camera
  does). ``Height`` / ``OffsetY`` choose the lines read and can only be
  written while the camera is not grabbing (``update_camera_config``).
  The image scale is the app's ``base_um_per_px`` (``um_per_px_fn``).
- LED board: ``LEDS_OFF`` (all currents 0, off), ``LEDS_ENT`` (enable),
  ``LED{i}_{mA}`` (i = 0 BLUE, 1 GREEN, 2 RED, 3 BF, 4 PC, 5 DF),
  ``LED{i}_OFF``, ``STATUS``. Lights add up when several are on.

Photobleaching (BLUE, GREEN, RED; for FRAP / optogenetics tests)
----------------------------------------------------------------
Each fluorescent colour has a bleach map over the plate in 25 um cells.
The light of a colour lights the whole camera field at the stage position
(not only the lines read) and bleaches that colour's dye there. In each
cell the dye left is ``F = 1 - bf - bs``:

    dbf/dt = FAST_FRACTION * k * I * F - bf / TAU_FAST_S
    dbs/dt = (1 - FAST_FRACTION) * k * I * F - bs / TAU_SLOW_S

with ``I`` the LED current (mA) while lit, 0 otherwise, ``k`` =
``BLEACH_PER_MA_S`` (2e-4 per mA s: 100 mA dims by 2 %/s, a 600 mA pulse
of 5 s bleaches ~40 %), ``TAU_FAST_S`` 2 s and ``TAU_SLOW_S`` 30 s,
``FAST_FRACTION`` 0.6. So light off, the field recovers toward full with a
fast and a slow component; imaging itself bleaches a little (continuous
live view at 100 mA settles about 20 % down). The fluorescence in the
image is multiplied by ``F``. ``SimWorld.bleach_factor`` reads it.
"""
from __future__ import annotations

import contextlib
import datetime
import math
import queue
import sys
import threading
import time
import types
from types import SimpleNamespace

import numpy as np

try:
    import cv2
except Exception:          # pragma: no cover - cv2 is a requirement
    cv2 = None

# ------------------------------------------------------------ parameters

STAGE_X_MAX_UM = 120000.0
STAGE_Y_MAX_UM = 80000.0
STAGE_Z_MAX_UM = 14000.0
STAGE_CENTER_UM = (60000.0, 40000.0)
XY_SPEED_UM_S = 40000.0
Z_SPEED_UM_S = 5000.0
HOME_SPEED_UM_S = 80000.0
MIN_MOVE_S = 0.04

PLATE_OFFSET_UM = (200.0, -150.0)    # plate against a perfectly centred one
FOCUS_Z_UM = 3500.0
FOCUS_TILT_UM_PER_MM = (0.8, -0.5)   # plate not quite level
FOCUS_WELL_SPREAD_UM = 4.0           # well bottoms differ this much (+-)

SENSOR_W = 1900
SENSOR_H = 1900
LINE_TIME_S = 13.85e-6               # 1900 lines: 26.3 ms, 38 frames/s
MIN_READOUT_S = 1.0 / 184.0          # the most frames a second
SLOW_BELOW_LINES = 32                # fewer lines: as slow as a full frame
HEIGHT_INC = 2
OFFSET_INC = 2
HEIGHT_MIN = 4
EXPOSURE_MIN_MS = 0.021
EXPOSURE_MAX_MS = 1000.0
GAIN_MAX_DB = 24.0
PIXEL_FORMATS = ('Mono8', 'Mono12', 'Mono12p')

FULL_WELL_E = 10000.0
READ_NOISE_FS = 0.0008               # of full scale
DARK_OFFSET_FS = 0.004

LED_INDEX = {0: 'BLUE', 1: 'GREEN', 2: 'RED', 3: 'BF', 4: 'PC', 5: 'DF'}
FLUOR = ('BLUE', 'GREEN', 'RED')
# Full-scale fraction per mA per ms of exposure (at 0 dB) for a pattern
# value of 1: BF at 50 mA / 290 ms / 16 dB (the real microscope's BF
# settings) is ~45 % of full scale, a bright nucleus at 100 mA / 100 ms
# ~30 %.
RATE = {'BF': 5e-6, 'PC': 6e-6, 'DF': 2e-5,
        'BLUE': 3e-5, 'GREEN': 3e-5, 'RED': 3e-5}

BLEACH_PER_MA_S = 2e-4
TAU_FAST_S = 2.0
TAU_SLOW_S = 30.0
FAST_FRACTION = 0.6
BLEACH_CELL_UM = 25.0
_TILE = 32                            # bleach cells a tile side

CELL_BIN_UM = 25.0                    # one cell at most per 25 um square


# ----------------------------------------------------------- hashing

_M1 = np.uint64(0x9E3779B97F4A7C15)
_M2 = np.uint64(0xC2B2AE3D27D4EB4F)
_M3 = np.uint64(0xFF51AFD7ED558CCD)
_M4 = np.uint64(0xC4CEB9FE1A85EC53)


def _hash_u(ix, iy, salt: int) -> np.ndarray:
    """Pseudo-random floats in [0, 1), one per (ix, iy), fixed forever."""
    with np.errstate(over='ignore'):
        a = (np.asarray(ix, np.int64).astype(np.uint64) * _M1
             + np.asarray(iy, np.int64).astype(np.uint64) * _M2
             + np.uint64(salt) * _M3)
        a ^= a >> np.uint64(33)
        a *= _M3
        a ^= a >> np.uint64(33)
        a *= _M4
        a ^= a >> np.uint64(33)
    return (a >> np.uint64(11)).astype(np.float64) * (1.0 / 2 ** 53)


_LW_FIELDS = ('rows', 'cols', 'spacing_x_mm', 'spacing_y_mm',
              'well_size_x_mm', 'well_size_y_mm', 'shape', 'a1_offset_x_mm',
              'a1_offset_y_mm', 'plate_length_mm', 'plate_width_mm')


def _lw_key(lw) -> tuple:
    return tuple(getattr(lw, f, None) for f in _LW_FIELDS)


_DEFAULT_LW = []


def _default_labware():
    if not _DEFAULT_LW:
        _DEFAULT_LW.append(_make_default_labware())
    return _DEFAULT_LW[0]


def _make_default_labware():
    try:
        import labware_defs
        return labware_defs.builtin_labware()['96-well plate']
    except Exception:
        return SimpleNamespace(
            name='96-well plate', rows=8, cols=12, spacing_x_mm=9.0,
            spacing_y_mm=9.0, well_size_x_mm=6.4, well_size_y_mm=6.4,
            shape='round', a1_offset_x_mm=14.38, a1_offset_y_mm=11.24,
            plate_length_mm=127.76, plate_width_mm=85.48)


def _blur(img: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px < 0.3:
        return img
    if cv2 is not None:
        return cv2.GaussianBlur(img, (0, 0), sigmaX=float(sigma_px),
                                sigmaY=float(sigma_px),
                                borderType=cv2.BORDER_REFLECT)
    from scipy.ndimage import gaussian_filter          # pragma: no cover
    return gaussian_filter(img, sigma_px, mode='reflect')


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(img, (int(w), int(h)),
                          interpolation=cv2.INTER_LINEAR)
    from scipy.ndimage import zoom                      # pragma: no cover
    return zoom(img, (h / img.shape[0], w / img.shape[1]), order=1)


# ------------------------------------------------------------- world

class _Axis:
    def __init__(self, pos: float, lo: float, hi: float, speed: float):
        self.lo, self.hi, self.speed = lo, hi, speed
        self.p0 = self.target = float(pos)
        self.t0 = self.t1 = 0.0

    def pos(self, now: float) -> float:
        if now >= self.t1 or self.t1 <= self.t0:
            return self.target
        f = (now - self.t0) / (self.t1 - self.t0)
        return self.p0 + (self.target - self.p0) * f

    def move(self, target: float, now: float, speed: float | None = None):
        target = min(max(float(target), self.lo), self.hi)
        p = self.pos(now)
        dist = abs(target - p)
        self.p0, self.target, self.t0 = p, target, now
        self.t1 = now + (max(dist / (speed or self.speed), MIN_MOVE_S)
                         if dist > 0.01 else 0.0)

    def arrived(self, now: float) -> bool:
        return now >= self.t1


class SimWorld:
    """Stage position, lights and specimen (with its bleaching) shared by
    the simulated camera, LED board and stage."""

    def __init__(self, um_per_px_fn=None, labware_fn=None,
                 clock=time.monotonic):
        self.lock = threading.RLock()
        self.clock = clock
        now = clock()
        self.axes = {'X': _Axis(STAGE_CENTER_UM[0], 0.0, STAGE_X_MAX_UM,
                                XY_SPEED_UM_S),
                     'Y': _Axis(STAGE_CENTER_UM[1], 0.0, STAGE_Y_MAX_UM,
                                XY_SPEED_UM_S),
                     'Z': _Axis(0.0, 0.0, STAGE_Z_MAX_UM, Z_SPEED_UM_S)}
        for a in self.axes.values():
            a.t0 = a.t1 = now
        self.led_ma = {i: 0.0 for i in LED_INDEX}
        self.led_enabled = False
        self.um_per_px_fn = um_per_px_fn
        self.labware_fn = labware_fn
        # Depth of field (um): the objective's AF_max in the simulator,
        # else 144 x um_per_px (72 um at 0.5 um a pixel).
        self.dof_fn = None
        self._bleach: dict[str, dict] = {c: {} for c in FLUOR}
        self._t_adv = now
        self._cache: dict = {}
        self.um_per_px_default = 0.5

    # ------------------------------------------------ app-dependent bits

    def um_per_px(self) -> float:
        try:
            v = float(self.um_per_px_fn()) if self.um_per_px_fn else 0.0
        except Exception:
            v = 0.0
        return v if v > 0 else self.um_per_px_default

    def dof_um(self) -> float:
        try:
            v = float(self.dof_fn()) if self.dof_fn else 0.0
        except Exception:
            v = 0.0
        return v if v > 0 else 144.0 * self.um_per_px()

    def labware(self):
        try:
            lw = self.labware_fn() if self.labware_fn else None
        except Exception:
            lw = None
        return lw if lw is not None else _default_labware()

    # ------------------------------------------------------------ lights

    def lit(self) -> dict[str, float]:
        """{light: mA} of every light that is on."""
        if not self.led_enabled:
            return {}
        return {LED_INDEX[i]: ma for i, ma in self.led_ma.items() if ma > 0}

    # ------------------------------------------------------------ stage

    def pos(self, now: float | None = None) -> tuple[float, float, float]:
        now = self.clock() if now is None else now
        return tuple(self.axes[a].pos(now) for a in 'XYZ')

    def plate_um(self, x_um: float, y_um: float, lw=None):
        """Stage position -> position on the plate (um from its top-left
        corner)."""
        lw = lw or self.labware()
        x0 = STAGE_CENTER_UM[0] - lw.plate_length_mm * 500.0 \
            + PLATE_OFFSET_UM[0]
        y0 = STAGE_CENTER_UM[1] - lw.plate_width_mm * 500.0 \
            + PLATE_OFFSET_UM[1]
        return x_um - x0, y_um - y0

    def focus_z(self, x_um: float, y_um: float, lw=None) -> float:
        lw = lw or self.labware()
        """Best focus (um) at a stage position."""
        px, py = self.plate_um(x_um, y_um, lw)
        return self._focus_plate(px, py, lw)

    @staticmethod
    def _nearest_well(px_mm, py_mm, lw):
        sx = lw.spacing_x_mm or 1.0
        sy = lw.spacing_y_mm or 1.0
        c = np.clip(np.round((np.asarray(px_mm) - lw.a1_offset_x_mm) / sx),
                    0, lw.cols - 1).astype(np.int64)
        r = np.clip(np.round((np.asarray(py_mm) - lw.a1_offset_y_mm) / sy),
                    0, lw.rows - 1).astype(np.int64)
        return c, r

    def _well_geom(self, px_mm, py_mm, lw):
        """(inside, distance to the wall in mm (>0 inside), col, row)."""
        c, r = self._nearest_well(px_mm, py_mm, lw)
        dx = np.asarray(px_mm) - (lw.a1_offset_x_mm + c * lw.spacing_x_mm)
        dy = np.asarray(py_mm) - (lw.a1_offset_y_mm + r * lw.spacing_y_mm)
        hx, hy = lw.well_size_x_mm / 2.0, lw.well_size_y_mm / 2.0
        if getattr(lw, 'shape', 'round') == 'square':
            d = np.minimum(hx - np.abs(dx), hy - np.abs(dy))
        else:
            # Ellipse; distance to the wall measured along the radius.
            rr = np.sqrt((dx / hx) ** 2 + (dy / hy) ** 2)
            d = (1.0 - rr) * min(hx, hy)
        return d > 0, d, c, r

    # --------------------------------------------------------- bleaching

    def field_um(self) -> tuple[float, float]:
        s = self.um_per_px()
        return SENSOR_W * s, SENSOR_H * s

    def advance(self, now: float | None = None) -> None:
        """Bring the bleach maps up to ``now`` with the lights as they
        were since the last call (call it before every change of a light
        or of the stage position)."""
        with self.lock:
            now = self.clock() if now is None else now
            t_prev, self._t_adv = self._t_adv, now
            dt = now - t_prev
            if dt <= 0:
                return
            lit = {c: ma for c, ma in self.lit().items() if c in FLUOR}
            if not lit:
                return
            x, y, _ = self.pos(now)
            px, py = self.plate_um(x, y)
            fw, fh = self.field_um()
            ix0 = int(math.floor((px - fw / 2) / BLEACH_CELL_UM + 0.5))
            ix1 = int(math.floor((px + fw / 2) / BLEACH_CELL_UM + 0.5))
            iy0 = int(math.floor((py - fh / 2) / BLEACH_CELL_UM + 0.5))
            iy1 = int(math.floor((py + fh / 2) / BLEACH_CELL_UM + 0.5))
            for colour, ma in lit.items():
                self._dose(colour, ix0, ix1, iy0, iy1, ma, t_prev, now)

    def _dose(self, colour, ix0, ix1, iy0, iy1, ma, t0, t1):
        tiles = self._bleach[colour]
        kI = BLEACH_PER_MA_S * float(ma)
        dt = t1 - t0
        n = max(1, min(int(math.ceil(dt / 0.02)), 200))
        h = dt / n
        ef, es = math.exp(-h / TAU_FAST_S), math.exp(-h / TAU_SLOW_S)
        for ty in range(ix_floor(iy0), ix_floor(iy1 - 1) + 1):
            for tx in range(ix_floor(ix0), ix_floor(ix1 - 1) + 1):
                tile = tiles.get((tx, ty))
                if tile is None:
                    tile = np.zeros((3, _TILE, _TILE))
                    tile[2] = t0
                    tiles[(tx, ty)] = tile
                ax0 = max(ix0 - tx * _TILE, 0)
                ax1 = min(ix1 - tx * _TILE, _TILE)
                ay0 = max(iy0 - ty * _TILE, 0)
                ay1 = min(iy1 - ty * _TILE, _TILE)
                if ax1 <= ax0 or ay1 <= ay0:
                    continue
                sub = tile[:, ay0:ay1, ax0:ax1]
                bf, bs, tl = sub[0], sub[1], sub[2]
                gap = np.maximum(t0 - tl, 0.0)
                bf *= np.exp(-gap / TAU_FAST_S)
                bs *= np.exp(-gap / TAU_SLOW_S)
                for _ in range(n):
                    f = np.maximum(1.0 - bf - bs, 0.0)
                    gone = kI * f * h
                    bf[...] = bf * ef + FAST_FRACTION * gone
                    bs[...] = bs * es + (1.0 - FAST_FRACTION) * gone
                tl[...] = t1

    def _bleach_grid(self, colour, ix0, nx, iy0, ny, now):
        """Dye left (F) in cells ix0..ix0+nx, iy0..iy0+ny at ``now``."""
        out = np.ones((ny, nx), np.float32)
        tiles = self._bleach[colour]
        if not tiles:
            return out
        for ty in range(ix_floor(iy0), ix_floor(iy0 + ny - 1) + 1):
            for tx in range(ix_floor(ix0), ix_floor(ix0 + nx - 1) + 1):
                tile = tiles.get((tx, ty))
                if tile is None:
                    continue
                ax0 = max(ix0 - tx * _TILE, 0)
                ax1 = min(ix0 + nx - tx * _TILE, _TILE)
                ay0 = max(iy0 - ty * _TILE, 0)
                ay1 = min(iy0 + ny - ty * _TILE, _TILE)
                if ax1 <= ax0 or ay1 <= ay0:
                    continue
                sub = tile[:, ay0:ay1, ax0:ax1]
                age = np.maximum(now - sub[2], 0.0)
                b = sub[0] * np.exp(-age / TAU_FAST_S) + \
                    sub[1] * np.exp(-age / TAU_SLOW_S)
                ox, oy = tx * _TILE + ax0 - ix0, ty * _TILE + ay0 - iy0
                out[oy:oy + (ay1 - ay0), ox:ox + (ax1 - ax0)] = \
                    np.clip(1.0 - b, 0.0, 1.0)
        return out

    def bleach_factor(self, colour: str, x_um: float | None = None,
                      y_um: float | None = None) -> float:
        """Dye of ``colour`` left (0..1) at a stage position (default:
        where the stage is), now."""
        with self.lock:
            self.advance()
            now = self.clock()
            if x_um is None or y_um is None:
                x_um, y_um, _ = self.pos(now)
            px, py = self.plate_um(x_um, y_um)
            ix = int(math.floor(px / BLEACH_CELL_UM))
            iy = int(math.floor(py / BLEACH_CELL_UM))
            return float(self._bleach_grid(colour, ix, 1, iy, 1, now)[0, 0])

    # --------------------------------------------------------- rendering

    def _pattern(self, light, cx_um, cy_um, z, s, lw, k):
        """The specimen as ``light`` shows it, without the light's
        strength or bleaching: float32 (ceil(H/k), ceil(W/k)) pixels of
        k camera pixels, field centred on plate position (cx_um, cy_um)."""
        key = (light, round(cx_um, 2), round(cy_um, 2), round(z, 2), s,
               _lw_key(lw), k)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        r_um = s * k                                   # render pixel
        lw_px = -(-SENSOR_W // k)
        lh_px = -(-SENSOR_H // k)
        ox = cx_um - SENSOR_W * s / 2.0
        oy = cy_um - SENSOR_H * s / 2.0
        xs = ox + (np.arange(lw_px) + 0.5) * r_um      # plate um
        ys = oy + (np.arange(lh_px) + 0.5) * r_um
        # Wells: separable nearest-well geometry, a coarse grid then up.
        step = max(1, lw_px // 240)
        gx, gy = xs[::step] / 1000.0, ys[::step] / 1000.0
        inside, dist, _, _ = self._well_geom(gx[None, :], gy[:, None], lw)
        dist = dist.astype(np.float32)
        if step > 1:
            dist = _resize(dist, lw_px, lh_px)
        inside_f = (dist > 0).astype(np.float32)

        # Cells in the field (and a margin for their blur).
        dz = z - self._focus_plate(cx_um, cy_um, lw)
        dof = self.dof_um()
        sd_um = 8.0 * abs(dz) / dof
        margin = 30.0 + 3 * sd_um
        ix = np.arange(int(math.floor((ox - margin) / CELL_BIN_UM)),
                       int(math.floor((ox + SENSOR_W * s + margin)
                                      / CELL_BIN_UM)) + 1)
        iy = np.arange(int(math.floor((oy - margin) / CELL_BIN_UM)),
                       int(math.floor((oy + SENSOR_H * s + margin)
                                      / CELL_BIN_UM)) + 1)
        IX, IY = np.meshgrid(ix, iy)
        IX, IY = IX.ravel(), IY.ravel()
        cx = (IX + 0.15 + 0.7 * _hash_u(IX, IY, 1)) * CELL_BIN_UM
        cy = (IY + 0.15 + 0.7 * _hash_u(IX, IY, 2)) * CELL_BIN_UM
        cin, _, wc, wr = self._well_geom(cx / 1000.0, cy / 1000.0, lw)
        density = 0.12 + 0.5 * _hash_u(wc, wr, 3)
        keep = cin & (_hash_u(IX, IY, 4) < density)
        if light == 'BLUE':
            w = 0.7 + 0.5 * _hash_u(IX, IY, 5)
            sig = 3.5
        elif light == 'GREEN':
            expr = 0.4 + 0.6 * _hash_u(wc, wr, 6)       # differs per well
            keep &= _hash_u(IX, IY, 7) < 0.75
            w = expr * (0.4 + 0.6 * _hash_u(IX, IY, 8))
            sig = 7.0
        elif light == 'RED':
            keep &= _hash_u(IX, IY, 9) < 0.3
            w = 0.6 + 0.8 * _hash_u(IX, IY, 10)
            sig = 4.5
        else:
            w = 0.8 + 0.4 * _hash_u(IX, IY, 11)
            sig = 4.0
        cx, cy, w = cx[keep], cy[keep], w[keep]
        imp = np.zeros((lh_px, lw_px), np.float32)
        fx = (cx - ox) / r_um - 0.5
        fy = (cy - oy) / r_um - 0.5
        x0 = np.floor(fx).astype(np.int64)
        y0 = np.floor(fy).astype(np.int64)
        ax, ay = fx - x0, fy - y0
        for dxp, dyp, ww in ((0, 0, (1 - ax) * (1 - ay)), (1, 0, ax * (1 - ay)),
                             (0, 1, (1 - ax) * ay), (1, 1, ax * ay)):
            xx, yy = x0 + dxp, y0 + dyp
            ok = (xx >= 0) & (xx < lw_px) & (yy >= 0) & (yy < lh_px)
            np.add.at(imp, (yy[ok], xx[ok]), (w * ww)[ok].astype(np.float32))

        def spot(sig_um):
            """Cells as Gaussian spots of sig_um, defocused; an in-focus
            spot peaks at its weight."""
            tot = math.hypot(sig_um, sd_um) / r_um
            return _blur(imp, tot) * np.float32(
                2 * math.pi * (sig_um / r_um) ** 2)

        # Illumination profile (lamp hot spot / fluorescence fall-off).
        u = (np.arange(lw_px, dtype=np.float32) + 0.5) / lw_px * 2 - 1
        v = (np.arange(lh_px, dtype=np.float32) + 0.5) / lh_px * 2 - 1
        if light in FLUOR:
            prof = 1.0 - 0.15 * (u[None, :] ** 2 + v[:, None] ** 2)
            bg = 0.012 * inside_f + 0.004
            img = (spot(sig) * inside_f + bg) * prof
        else:
            prof = 1.0 - 0.12 * ((u[None, :] - 0.15) ** 2
                                 + (v[:, None] + 0.1) ** 2)
            small = spot(sig)
            large = spot(sig * 2.2)
            # Inside a well: bright, darker towards the wall (meniscus);
            # the wall a dark line; outside: plastic.
            d = dist
            well_bg = np.where(d > 0, 1.0 - 0.55 * np.exp(-d / 0.35), 0.7)
            well_bg = np.where(np.abs(d) < 0.04, 0.25, well_bg)
            if light == 'BF':
                img = well_bg * (1.0 - 0.22 * small + 0.10 * large)
            elif light == 'PC':
                img = well_bg * 0.5 * (1.0 - 0.9 * small + 0.6 * large)
            else:                                   # DF: edges bright
                img = 0.03 * well_bg + 0.5 * np.abs(small - 0.55 * large)
            img = np.maximum(img, 0.0) * prof
        img = img.astype(np.float32)
        if len(self._cache) > 24:
            self._cache.clear()
        self._cache[key] = img
        return img

    def _focus_plate(self, px_um, py_um, lw):
        z = (FOCUS_Z_UM
             + FOCUS_TILT_UM_PER_MM[0] * (px_um / 1000.0 - lw.plate_length_mm / 2)
             + FOCUS_TILT_UM_PER_MM[1] * (py_um / 1000.0 - lw.plate_width_mm / 2))
        c, r = self._nearest_well(px_um / 1000.0, py_um / 1000.0, lw)
        return z + FOCUS_WELL_SPREAD_UM * (2 * float(_hash_u(c, r, 12)) - 1)

    def signal(self, exposure_ms: float, gain_db: float,
               rows: tuple[int, int] = (0, SENSOR_H)) -> np.ndarray | None:
        """Expected signal (fraction of full scale, float32) of the sensor
        lines rows[0]..rows[0]+rows[1] for a frame taken now; None when no
        light is on."""
        got = self.signal_low(exposure_ms, gain_db)
        if got is None:
            return None
        return _upsample_rows(got[0], got[1], rows)

    def signal_low(self, exposure_ms: float, gain_db: float):
        """(signal of the whole sensor in pixels of k x k camera pixels,
        k), or None when no light is on."""
        with self.lock:
            now = self.clock()
            self.advance(now)
            lit = self.lit()
            if not lit:
                return None
            x, y, z = self.pos(now)
            lw = self.labware()
            s = self.um_per_px()
            px, py = self.plate_um(x, y, lw)
            dz = z - self._focus_plate(px, py, lw)
            sd_px = 8.0 * abs(dz) / self.dof_um() / s
            # Render pixel: half the camera's, coarser when blurred.
            k = int(min(max(2, int(math.hypot(3.5 / s, sd_px) / 3)), 32))
            g = 10 ** (float(gain_db) / 20.0)
            total = None
            bleach = {}
            for light, ma in lit.items():
                if light in FLUOR:
                    bleach[light] = self._bleach_map(light, px, py, s, k, now)
            snapshot = (px, py, z, s, lw, k, now)
        for light, ma in lit.items():
            pat = self._pattern(light, snapshot[0], snapshot[1], snapshot[2],
                                snapshot[3], snapshot[4], snapshot[5])
            part = pat * np.float32(RATE.get(light, 1e-4) * ma
                                    * float(exposure_ms) * g)
            if light in bleach:
                part = part * bleach[light]
            total = part if total is None else total + part
        return total, k

    def _bleach_map(self, colour, px, py, s, k, now):
        if not self._bleach[colour]:
            return np.float32(1.0)
        lw_px = -(-SENSOR_W // k)
        lh_px = -(-SENSOR_H // k)
        r_um = s * k
        xs = px - SENSOR_W * s / 2.0 + (np.arange(lw_px) + 0.5) * r_um
        ys = py - SENSOR_H * s / 2.0 + (np.arange(lh_px) + 0.5) * r_um
        cx = np.floor(xs / BLEACH_CELL_UM).astype(np.int64)
        cy = np.floor(ys / BLEACH_CELL_UM).astype(np.int64)
        ix0, iy0 = int(cx[0]), int(cy[0])
        grid = self._bleach_grid(colour, ix0, int(cx[-1]) - ix0 + 1,
                                 iy0, int(cy[-1]) - iy0 + 1, now)
        if np.all(grid == 1.0):
            return np.float32(1.0)
        return grid[(cy - iy0)[:, None], (cx - ix0)[None, :]]


def ix_floor(i: int) -> int:
    """Tile index of bleach cell ``i``."""
    return int(i) // _TILE


def _upsample_rows(low: np.ndarray, k: int, rows) -> np.ndarray:
    top, n = int(rows[0]), int(rows[1])
    lh = low.shape[0]
    l0 = max(top // k - 1, 0)
    l1 = min((top + n) // k + 2, lh)
    crop = np.ascontiguousarray(low[l0:l1])
    up = _resize(crop, crop.shape[1] * k, crop.shape[0] * k)
    a = top - l0 * k
    return up[a:a + n, :SENSOR_W]


DEFAULT_WORLD: SimWorld | None = None


def default_world() -> SimWorld:
    global DEFAULT_WORLD
    if DEFAULT_WORLD is None:
        DEFAULT_WORLD = SimWorld()
    return DEFAULT_WORLD


# ------------------------------------------------------------ LED board

class SimLEDBoard:
    """``ledboard.LEDBoard`` stand-in."""

    def __init__(self, world: SimWorld | None = None, **kwargs):
        self.world = world or default_world()
        self.driver = None
        self.port = 'SIM-LED'
        self.connect()

    def connect(self):
        self.driver = SimpleNamespace(port=self.port, timeout=0.1,
                                      write_timeout=0.1,
                                      close=lambda: None, is_open=True)

    def disconnect(self):
        self.leds_off()
        self.driver = None

    def exchange_command(self, command: str, response_numlines: int = 1):
        if not self.driver:
            return None
        cmd = str(command).strip().upper()
        w = self.world
        with w.lock:
            w.advance()
            if cmd == 'LEDS_OFF':
                for i in w.led_ma:
                    w.led_ma[i] = 0.0
                w.led_enabled = False
                return 'RE: LEDS_OFF'
            if cmd in ('LEDS_ENT', 'LEDS_ENF'):
                # Enable / disable the LED driver.
                w.led_enabled = cmd == 'LEDS_ENT'
                return f'RE: {cmd}'
            if cmd == 'STATUS':
                on = ', '.join(f'{LED_INDEX[i]} {ma:g} mA'
                               for i, ma in w.led_ma.items() if ma > 0)
                return (f'Etaluma LED driver (simulated); enabled='
                        f'{w.led_enabled}; on: {on or "none"}')
            if cmd.startswith('LED') and '_' in cmd:
                head, val = cmd[3:].split('_', 1)
                try:
                    idx = int(head)
                except ValueError:
                    return 'Command not recognized'
                if idx not in w.led_ma:
                    return 'Command not recognized'
                if val == 'OFF':
                    w.led_ma[idx] = 0.0
                else:
                    try:
                        w.led_ma[idx] = min(max(float(val), 0.0), 1000.0)
                    except ValueError:
                        return 'Command not recognized'
                return f'RE: {cmd}'
        return 'Command not recognized'

    # Stock helpers, for scripts that use them.
    def leds_off(self):
        self.exchange_command('LEDS_OFF')

    def led_on(self, channel, mA):
        idx = channel if isinstance(channel, int) else \
            {v: k for k, v in LED_INDEX.items()}.get(str(channel), 3)
        self.exchange_command('LEDS_ENT')
        self.exchange_command(f'LED{idx}_{int(round(mA))}')

    def led_off(self, channel):
        idx = channel if isinstance(channel, int) else \
            {v: k for k, v in LED_INDEX.items()}.get(str(channel), 3)
        self.exchange_command(f'LED{idx}_OFF')


# --------------------------------------------------------------- stage

class SimMotorBoard:
    """``motorboard.MotorBoard`` stand-in. Positions in um."""

    def __init__(self, world: SimWorld | None = None, **kwargs):
        self.world = world or default_world()
        self.driver = None
        self.port = 'SIM-MOTOR'
        self.overshoot = False
        self.connect()

    def connect(self):
        self.driver = SimpleNamespace(port=self.port, timeout=0.1,
                                      write_timeout=0.1,
                                      close=lambda: None, is_open=True)

    def disconnect(self):
        self.driver = None

    def _axis(self, axis: str) -> _Axis:
        return self.world.axes[str(axis).upper()[:1]]

    def current_pos(self, axis: str) -> float:
        w = self.world
        with w.lock:
            return float(self._axis(axis).pos(w.clock()))

    def target_pos(self, axis: str) -> float:
        with self.world.lock:
            return float(self._axis(axis).target)

    def target_status(self, axis: str) -> bool:
        w = self.world
        with w.lock:
            return self._axis(axis).arrived(w.clock())

    def move_abs_pos(self, axis: str, pos: float, **kwargs) -> None:
        w = self.world
        with w.lock:
            w.advance()
            self._axis(axis).move(float(pos), w.clock())

    def move_rel_pos(self, axis: str, um: float, **kwargs) -> None:
        w = self.world
        with w.lock:
            w.advance()
            a = self._axis(axis)
            a.move(a.target + float(um), w.clock())

    def _wait(self, axes, timeout_s=60.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if all(self.target_status(a) for a in axes):
                return True
            time.sleep(0.01)
        return False

    def zhome(self) -> None:
        w = self.world
        with w.lock:
            w.advance()
            w.axes['Z'].move(0.0, w.clock(), HOME_SPEED_UM_S / 4)

    def xyhome(self) -> None:
        """Z down, then X and Y to their home switches; returns when done
        (as the firmware replies 'XYZ home complete')."""
        self.zhome()
        self._wait('Z')
        w = self.world
        with w.lock:
            w.advance()
            now = w.clock()
            w.axes['X'].move(0.0, now, HOME_SPEED_UM_S)
            w.axes['Y'].move(0.0, now, HOME_SPEED_UM_S)
        self._wait('XY')

    def home(self) -> None:
        self.xyhome()

    def xycenter(self) -> None:
        w = self.world
        with w.lock:
            w.advance()
            now = w.clock()
            w.axes['X'].move(STAGE_CENTER_UM[0], now)
            w.axes['Y'].move(STAGE_CENTER_UM[1], now)

    def exchange_command(self, command: str, response_numlines: int = 1):
        return f'RE: {command} (simulated)'

    def fullinfo(self) -> str:
        return 'Etaluma motor board (simulated)'


# -------------------------------------------------------------- camera

SIM_AMBIENT_C = 38.0     # the simulated camera's temperature at rest
SIM_C_PER_FPS = 0.4      # ... and degrees more per frame a second
SIM_TAU_S = 240.0        # how fast it warms and cools
SIM_CRITICAL_C = 80.0    # its board says Critical from here


class _Node:
    """A GenICam-like node: GetValue / SetValue / GetMin / GetMax /
    GetInc. ``writable`` is a callable; writing out of range or while not
    writable raises, as pypylon does."""

    def __init__(self, value, lo=None, hi=None, inc=1, writable=None,
                 on_set=None, name=''):
        self._v = value
        self._lo, self._hi, self._inc = lo, hi, inc
        self._writable = writable
        self._on_set = on_set
        self.name = name

    def _get(self, b):
        return b() if callable(b) else b

    def GetValue(self):
        return self._v() if callable(self._v) else self._v

    def GetMin(self):
        return self._get(self._lo)

    def GetMax(self):
        return self._get(self._hi)

    def GetInc(self):
        return self._inc

    def SetValue(self, v):
        if self._writable is not None and not self._writable():
            raise RuntimeError(f'Node {self.name} is not writable now '
                               f'(camera grabbing)')
        if isinstance(v, (int, float)) and self._lo is not None:
            lo, hi = self.GetMin(), self.GetMax()
            if v < lo or v > hi:
                raise ValueError(f'{self.name}: {v} out of range '
                                 f'[{lo}, {hi}]')
            if self._inc and int(self._inc) > 1 and \
                    (int(v) - int(lo)) % int(self._inc):
                raise ValueError(f'{self.name}: {v} not a multiple of '
                                 f'{self._inc}')
        self._v = v
        if self._on_set:
            self._on_set(v)

    @property
    def Value(self):
        return self.GetValue()

    @Value.setter
    def Value(self, v):            # (pypylon's ``node.Value = v``)
        self.SetValue(v)


class _Enum(_Node):
    """An enumeration node (``GetSymbolics``)."""

    def __init__(self, value, symbolics, writable=None, name=''):
        super().__init__(value, writable=writable, name=name)
        self._sym = tuple(symbolics)

    def GetSymbolics(self):
        return self._sym

    def SetValue(self, v):
        if v not in self._sym:
            raise ValueError(f'{self.name}: {v} is not one of {self._sym}')
        super().SetValue(v)


class _NodeMap:
    """What ``PylonCamera.active`` (the pypylon InstantCamera) offers."""

    def __init__(self, cam: 'SimPylonCamera'):
        self._cam = cam
        not_grabbing = lambda: not cam._grabbing.is_set()   # noqa: E731
        self.Width = _Node(SENSOR_W, SENSOR_W, SENSOR_W, 1, name='Width')
        self.OffsetX = _Node(0, 0, 0, 1, name='OffsetX')
        self.Height = _Node(SENSOR_H, HEIGHT_MIN,
                            lambda: SENSOR_H - self.OffsetY.GetValue(),
                            HEIGHT_INC, not_grabbing, name='Height')
        self.OffsetY = _Node(0, 0,
                             lambda: SENSOR_H - self.Height.GetValue(),
                             OFFSET_INC, not_grabbing, name='OffsetY')
        self.SensorWidth = _Node(SENSOR_W, name='SensorWidth')
        self.SensorHeight = _Node(SENSOR_H, name='SensorHeight')
        self.WidthMax = _Node(SENSOR_W, name='WidthMax')
        self.HeightMax = _Node(lambda: SENSOR_H - self.OffsetY.GetValue(),
                               name='HeightMax')
        self.GainAuto = _Node('Off', name='GainAuto')
        self.ExposureAuto = _Node('Off', name='ExposureAuto')
        self.PixelFormat = _Node('Mono8', name='PixelFormat')
        self.ResultingFrameRate = _Node(lambda: 1.0 / cam._frame_period_s(),
                                        name='ResultingFrameRate')
        self.ExposureTime = _Node(lambda: cam._exposure_ms * 1000.0,
                                  EXPOSURE_MIN_MS * 1000,
                                  EXPOSURE_MAX_MS * 1000, 0,
                                  on_set=None, name='ExposureTime')
        self.Gain = _Node(lambda: cam._gain_db, 0.0, GAIN_MAX_DB, 0,
                          name='Gain')
        self.BslCenterY = SimpleNamespace(Execute=self._center_y)
        # The sensor's conversion gain, as on Basler cameras that have it:
        # Low (wide dynamic range) gives half the signal per photon.
        self.BslConversionGainMode = _Enum('High', ('Low', 'High'),
                                           not_grabbing,
                                           name='BslConversionGainMode')
        self.DeviceModelName = _Node('daA1920-SIM (simulated)',
                                     name='DeviceModelName')
        # A frame-rate cap (the stock ``set_max_acquisition_frame_rate``).
        self.AcquisitionFrameRateEnable = _Node(False, name='AcquisitionFrameRateEnable')
        self.AcquisitionFrameRate = _Node(30.0, 0.1, 1000.0, 0,
                                          name='AcquisitionFrameRate')
        # Temperatures as a dart camera has them: they rise towards a level
        # set by how fast the camera runs (``SimPylonCamera._temperature``).
        self.DeviceTemperatureSelector = _Enum('Sensor', ('Sensor', 'Coreboard'),
                                               name='DeviceTemperatureSelector')
        self.DeviceTemperature = _Node(
            lambda: cam._temperature(self.DeviceTemperatureSelector.GetValue()),
            name='DeviceTemperature')
        self.TemperatureState = _Node(
            lambda: ('Critical' if cam._temperature('Coreboard') >= SIM_CRITICAL_C
                     else 'Ok'), name='TemperatureState')

    def GetNodeMap(self):
        return self

    def GetNode(self, name):
        return getattr(self, name, None)

    def _center_y(self):
        if self._cam._grabbing.is_set():
            raise RuntimeError('BslCenterY: camera grabbing')
        h = self.Height.GetValue()
        self.OffsetY._v = (SENSOR_H - h) // 2 // OFFSET_INC * OFFSET_INC

    def IsGrabbing(self) -> bool:
        return self._cam._grabbing.is_set()

    def IsOpen(self) -> bool:
        return True


class _ImageHandler:
    """The stock image handler: a one-frame queue of (ok, image, time),
    the newest frame replacing one not taken yet."""

    def __init__(self):
        self._frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self._last = (False, None, None)
        self._lock = threading.Lock()
        self.frames = 0

    def put(self, img, ts):
        item = (True, img, ts)
        with self._lock:
            self._last = item
            self.frames += 1
            try:
                self._frame_queue.put_nowait(item)
            except queue.Full:
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._frame_queue.put_nowait(item)
                except queue.Full:
                    pass

    def get_last_image(self):
        with self._lock:
            return self._last

    def reset(self):
        while True:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break


_fine_timer = False


def _ask_for_fine_sleeps() -> None:
    """Python before 3.11 sleeps on Windows in steps of the system timer
    (15.6 ms), so the grab thread could not give more than about 64 frames
    a second (184 with 100 lines) and the full frame came at 32, not 38.
    Ask Windows for 1 ms steps for this process (once; the simulator's own
    process only; Python 3.11 and later sleep finely by themselves)."""
    global _fine_timer
    if _fine_timer or sys.platform != 'win32' or sys.version_info >= (3, 11):
        return
    _fine_timer = True
    try:
        import ctypes
        ctypes.WinDLL('winmm').timeBeginPeriod(1)
    except Exception:
        pass


class SimPylonCamera:
    """``pyloncamera.PylonCamera`` stand-in: connects and starts grabbing
    when made, like the stock driver."""

    def __init__(self, world: SimWorld | None = None, **kwargs):
        _ask_for_fine_sleeps()
        self.world = world or default_world()
        self.active = None
        self.sim_heat = 0.0      # degrees added to the temperature (tests)
        self.array = np.zeros((SENSOR_H, SENSOR_W), np.uint8)
        self.cam_image_handler = None
        self.max_exposure = EXPOSURE_MAX_MS
        self.profile = SimpleNamespace(
            name='simulated', exposure_min_us=EXPOSURE_MIN_MS * 1000.0,
            exposure_max_us=EXPOSURE_MAX_MS * 1000.0,
            gain=SimpleNamespace(total_min_db=0.0, total_max_db=GAIN_MAX_DB))
        self._exposure_ms = 20.0
        self._gain_db = 0.0
        self._pixel_format = 'Mono8'
        self._grabbing = threading.Event()
        self._closed = threading.Event()
        self._gen = 0
        self._thread = None
        self._rng = np.random.default_rng()
        self._noise = None
        self.render_ms = 0.0          # how long the last frame took to make
        self.connect()

    # ---------------------------------------------------- connection

    def connect(self) -> bool:
        if self.active:
            return True
        self.active = _NodeMap(self)
        self.cam_image_handler = _ImageHandler()
        self._closed.clear()
        self._thread = threading.Thread(target=self._grab_loop,
                                        name='SimCameraGrab', daemon=True)
        self._thread.start()
        self.start_grabbing()
        return True

    def disconnect(self) -> bool:
        self.stop_grabbing()
        self._closed.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2.0)
        self._thread = None
        self.active = None
        return True

    def is_connected(self) -> bool:
        return bool(self.active)

    def start_grabbing(self) -> None:
        if self.active:
            self._gen += 1
            self._grabbing.set()

    def stop_grabbing(self) -> None:
        self._grabbing.clear()
        self._gen += 1

    def is_grabbing(self) -> bool:
        return self._grabbing.is_set()

    @contextlib.contextmanager
    def update_camera_config(self):
        """Grabbing stopped for the change; started again only when the
        change went through (as the stock driver does)."""
        was = self._grabbing.is_set()
        self.stop_grabbing()
        yield
        if was:
            self.start_grabbing()

    # ---------------------------------------------------- settings

    def exposure_t(self, exposure_ms: float):
        v = min(max(float(exposure_ms), EXPOSURE_MIN_MS), self.max_exposure)
        self._exposure_ms = v
        return v

    def get_exposure_t(self) -> float:
        return self._exposure_ms

    def gain(self, value: float):
        v = min(max(float(value), 0.0), GAIN_MAX_DB)
        self._gain_db = v
        return v

    def get_gain(self) -> float:
        return self._gain_db

    def auto_gain(self, state: bool = True, **kwargs):
        if self.active:
            v = 'Continuous' if state else 'Off'
            self.active.GainAuto.SetValue(v)
            self.active.ExposureAuto.SetValue(v)
        return True

    def auto_exposure_t(self, state: bool = True):
        if self.active:
            self.active.ExposureAuto.SetValue('Continuous' if state else 'Off')
        return True

    def get_supported_pixel_formats(self) -> tuple:
        return PIXEL_FORMATS

    def get_pixel_format(self) -> str:
        return self._pixel_format

    def set_pixel_format(self, pixel_format: str) -> bool:
        if pixel_format not in PIXEL_FORMATS:
            return False
        self._pixel_format = pixel_format
        if self.active:
            self.active.PixelFormat._v = pixel_format
        self._gen += 1
        if self.cam_image_handler:
            self.cam_image_handler.reset()
        return True

    def get_max_frame_size(self) -> dict:
        return {'width': SENSOR_W, 'height': SENSOR_H}

    def get_min_frame_size(self) -> dict:
        return {'width': SENSOR_W, 'height': HEIGHT_MIN}

    def set_frame_size(self, w: int, h: int) -> None:
        """Stock helper: a strip of ``h`` lines centred (width fixed)."""
        with self.update_camera_config():
            self.active.OffsetY.SetValue(0)
            hh = min(max(int(h), HEIGHT_MIN), SENSOR_H)
            self.active.Height.SetValue(hh - (hh - HEIGHT_MIN) % HEIGHT_INC)
            self.active.BslCenterY.Execute()
        self.cam_image_handler.reset()

    def get_resulting_frame_rate(self) -> float:
        return 1.0 / self._frame_period_s()

    # ---------------------------------------------------- frames

    def grab(self):
        """Non-blocking: the newest frame into ``array``."""
        h = self.cam_image_handler
        if not self.active or h is None:
            return False, None
        ok, img, ts = h.get_last_image()
        if not ok or img is None:
            return False, None
        self.array = img
        return True, ts

    def _signal_db(self) -> float:
        """The gain the signal gets: the gain set, 6 dB less with the
        sensor's Low conversion gain."""
        try:
            low = self.active.BslConversionGainMode.GetValue() == 'Low'
        except Exception:
            low = False
        return self._gain_db - (6.0 if low else 0.0)

    def grab_new_capture(self, timeout_s: float):
        """Drop the frames waiting, block for the next one."""
        h = self.cam_image_handler
        if not self.active or h is None:
            return False, None
        h.reset()
        try:
            ok, img, ts = h._frame_queue.get(block=True,
                                             timeout=float(timeout_s))
        except queue.Empty:
            return False, None
        if not ok:
            return False, None
        self.array = img
        return True, ts

    def _lines(self) -> tuple[int, int]:
        a = self.active
        return int(a.OffsetY.GetValue()), int(a.Height.GetValue())

    def _frame_period_s(self) -> float:
        _, n = self._lines() if self.active else (0, SENSOR_H)
        if n < SLOW_BELOW_LINES:
            n = SENSOR_H
        readout = max(MIN_READOUT_S, n * LINE_TIME_S)
        period = max(readout, self._exposure_ms / 1000.0)
        a = self.active
        if a is not None and a.AcquisitionFrameRateEnable.GetValue():
            period = max(period, 1.0 / max(float(a.AcquisitionFrameRate.GetValue()), 0.1))
        return period

    def _temperature(self, sensor: str = 'Sensor') -> float:
        """Degrees C: each moment a step towards SIM_AMBIENT_C plus a part
        per frame a second (time constant SIM_TAU_S); ``sim_heat`` adds
        degrees (tests: a camera made hot)."""
        now = time.time()
        fps = 1.0 / self._frame_period_s() if self._grabbing.is_set() else 0.0
        target = SIM_AMBIENT_C + SIM_C_PER_FPS * fps + self.sim_heat
        t, last = getattr(self, '_temp_c', None), getattr(self, '_temp_at', None)
        if t is None:
            t = target
        else:
            t += (target - t) * (1.0 - math.exp(-(now - last) / SIM_TAU_S))
        self._temp_c, self._temp_at = t, now
        return round(t + (4.0 if sensor == 'Coreboard' else 0.0), 2)

    def _noise_bank(self) -> np.ndarray:
        if self._noise is None:
            self._noise = self._rng.standard_normal(
                (SENSOR_H + 128, SENSOR_W + 128), dtype=np.float32)
        return self._noise

    def make_frame(self) -> np.ndarray:
        """One frame as the camera would give it now."""
        top, n = self._lines()
        bits = int(''.join(c for c in self._pixel_format if c.isdigit()) or 8)
        full = (1 << bits) - 1
        got = self.world.signal_low(self._exposure_ms, self._signal_db())
        bank = self._noise_bank()
        r = int(self._rng.integers(0, bank.shape[0] - n + 1))
        c = int(self._rng.integers(0, 129))
        noise = bank[r:r + n, c:c + SENSOR_W]
        g = 10 ** (self._signal_db() / 20.0)
        read = READ_NOISE_FS * max(g, 1.0)
        fs = np.float32(full)
        if got is None:
            img = noise * np.float32(read * full)
            img += np.float32(DARK_OFFSET_FS * full + 0.5)
        else:
            # Mean and noise worked out on the coarse grid, then brought
            # up to camera pixels (two resizes instead of many full-size
            # operations).
            low, k = got
            low = np.minimum(low, np.float32(2.0))
            std = np.sqrt(low * np.float32(g / FULL_WELL_E)
                          + np.float32(read * read)) * fs
            mean = low * fs + np.float32(DARK_OFFSET_FS * full + 0.5)
            mean = _upsample_rows(mean, k, (top, n))
            std = _upsample_rows(std, k, (top, n))
            img = np.multiply(noise, std)
            img += mean
        np.clip(img, 0, full, out=img)
        return img.astype(np.uint8 if bits <= 8 else np.uint16)

    def _grab_loop(self):
        next_t = time.perf_counter()
        while not self._closed.is_set():
            if not self._grabbing.wait(timeout=0.2):
                next_t = time.perf_counter()
                continue
            gen = self._gen
            try:
                period = self._frame_period_s()
            except Exception:
                period = 0.03
            start = max(time.perf_counter(), next_t)
            due = start + period
            # The frame is made while it is "exposed", then handed out
            # when the exposure / readout is over (short naps: a stop is
            # noticed at once). When making it takes longer than the
            # period, frames come as fast as they can be made.
            t0 = time.perf_counter()
            try:
                img = self.make_frame()
            except Exception as e:      # never let the grab thread die
                print(f'[SimCamera] frame failed: {e!r}', flush=True)
                time.sleep(0.1)
                continue
            self.render_ms = (time.perf_counter() - t0) * 1000.0
            while True:
                left = due - time.perf_counter()
                if left <= 0 or not self._grabbing.is_set() or \
                        self._gen != gen:
                    break
                time.sleep(min(left, 0.01))
            if self._grabbing.is_set() and self._gen == gen and \
                    self.cam_image_handler is not None:
                self.cam_image_handler.put(img, datetime.datetime.now())
            next_t = due


# ------------------------------------------------------------ install

def install(world: SimWorld | None = None) -> SimWorld:
    """Put the simulated drivers in ``sys.modules`` as ``pyloncamera``,
    ``ledboard`` and ``motorboard`` (the classes stay in this module)."""
    global DEFAULT_WORLD
    if world is not None:
        DEFAULT_WORLD = world
    world = default_world()
    for name, attr, cls in (('pyloncamera', 'PylonCamera', SimPylonCamera),
                            ('ledboard', 'LEDBoard', SimLEDBoard),
                            ('motorboard', 'MotorBoard', SimMotorBoard)):
        mod = types.ModuleType(name)
        mod.__doc__ = f'Simulated {name} (sim_hardware.py)'
        setattr(mod, attr, cls)
        mod.SIMULATED = True
        sys.modules[name] = mod
    return world
