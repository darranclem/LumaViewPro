"""What the camera offers: every feature of its GenICam node map, written
to ``logs/camera_features.txt`` when the app connects to it (owner's
question, 2026-12-22: "what possibilities are there in the Basler camera
that we aren't currently exploiting?").

Read only: values are read, nothing is set. The first part lists the
features that matter for imaging and whether this camera has them
(``NOTABLE``); the rest is the whole tree, category by category.

Standalone, with LumaViewPro closed (the camera can be opened by one
program at a time):  ``.venv\\Scripts\\python camera_report.py``
"""
from __future__ import annotations

import os
import time

# Feature name -> what it would give us. Names are Basler's / SFNC.
NOTABLE = [
    ('BslConversionGainMode', 'sensor conversion gain: Low = wider dynamic '
     'range (larger full well), High = lower read noise'),
    ('SequencerMode', 'sequencer: the camera itself steps through sets of '
     'settings frame by frame (e.g. exposures for extended dynamic range '
     'without waiting between them)'),
    ('ChunkModeActive', 'chunk data: exposure time, gain, timestamp and '
     'frame counter carried WITH each frame (proof of what each image got)'),
    ('BlackLevel', 'black level offset'),
    ('Gamma', 'gamma curve in the camera (not wanted for measurements)'),
    ('DigitalShift', 'digital shift: multiplies values by 2^n in the camera'),
    ('BslDefectPixelCorrectionMode', 'defect (hot) pixel correction in the '
     'camera'),
    ('BslNoiseReduction', 'noise reduction in the camera'),
    ('BslSharpnessEnhancement', 'sharpening in the camera'),
    ('PgiMode', 'Basler PGI (demosaicing / sharpening / noise)'),
    ('LUTEnable', 'look-up table in the camera'),
    ('BinningHorizontal', 'binning in the sensor / FPGA (sum or average)'),
    ('BinningHorizontalMode', 'binning mode: Sum or Average'),
    ('DecimationHorizontal', 'decimation (skip pixels: faster, smaller)'),
    ('ReverseX', 'mirror the image left-right in the camera'),
    ('ReverseY', 'mirror the image top-bottom in the camera'),
    ('OffsetY', 'region of interest (lines read: faster frame rate)'),
    ('ExposureMode', 'exposure modes (Timed, TriggerWidth)'),
    ('BslExposureTimeMode', 'exposure time range mode (Standard, UltraShort)'),
    ('SensorShutterMode', 'rolling / global reset shutter'),
    ('TriggerMode', 'triggering: frames started by software or a signal'),
    ('TriggerSource', 'trigger sources (Software, Line1, ...)'),
    ('LineSelector', 'I/O lines: e.g. an output that is high while the '
     'sensor exposes (to switch the LED only during exposure)'),
    ('LineSource', 'what an output line signals (ExposureActive, ...)'),
    ('TimerSelector', 'timers (delayed / timed output pulses)'),
    ('CounterSelector', 'counters (frames, triggers)'),
    ('AcquisitionBurstFrameCount', 'burst: several frames per trigger'),
    ('AcquisitionFrameRateEnable', 'fixed frame rate'),
    ('DeviceTemperature', 'sensor / board temperature'),
    ('BslTemperatureStatus', 'temperature status (Ok, Critical, Error)'),
    ('UserSetSelector', 'user sets: settings stored in the camera'),
    ('EventSelector', 'events (exposure end, frame start, ...)'),
    ('TestPattern', 'test patterns (check the data path without light)'),
    ('BslLightControlMode', 'Basler light control (drive a light directly)'),
    ('PixelFormat', 'pixel formats'),
    ('Gain', 'gain'),
    ('BslContrast', 'contrast in the camera'),
    ('BslBrightness', 'brightness in the camera'),
    ('BslScalingFactor', 'image scaling in the camera'),
]


def _value(node) -> str:
    """The node's value (and range or choices) in words; '' when it has
    none (a command, a category, not readable now)."""
    parts = []
    for get in ('GetValue',):
        try:
            v = getattr(node, get)()
            parts.append(str(v))
        except Exception:
            pass
    try:
        lo, hi = node.GetMin(), node.GetMax()
        parts.append(f'[{lo} .. {hi}]')
    except Exception:
        pass
    try:
        sy = list(node.GetSymbolics())
        if sy:
            parts.append('{' + ', '.join(str(s) for s in sy) + '}')
    except Exception:
        pass
    try:
        u = node.GetUnit()
        if u:
            parts.append(str(u))
    except Exception:
        pass
    return ' '.join(parts)


def _access(node) -> str:
    try:
        from pypylon import genicam
        if genicam.IsWritable(node):
            return 'RW'
        if genicam.IsReadable(node):
            return 'RO'
        if genicam.IsAvailable(node):
            return 'avail'
        return 'n/a'
    except Exception:
        # (not a pylon node: readable when it answers)
        try:
            node.GetValue()
            return 'RO'
        except Exception:
            return '?'


def _named(owner, name):
    try:
        return getattr(owner, name)
    except Exception:
        return None


def _features(node):
    try:
        return list(node.GetFeatures())
    except Exception:
        return []


def _name(node) -> str:
    for get in ('GetName',):
        try:
            return str(getattr(node, get)())
        except Exception:
            pass
    try:
        return str(node.GetNode().GetName())
    except Exception:
        return '?'


def report_lines(camera) -> list[str]:
    """Every line of the report for an open pylon camera (the stock
    driver's ``PylonCamera.active``)."""
    out = [f'Camera features, {time.strftime("%Y-%m-%d %H:%M:%S")}']
    for name in ('DeviceModelName', 'DeviceSerialNumber', 'DeviceFirmwareVersion',
                 'SensorWidth', 'SensorHeight', 'DeviceTemperature'):
        n = _named(camera, name)
        if n is not None:
            out.append(f'  {name}: {_value(n)}')
    out += ['', 'FEATURES THAT MATTER FOR IMAGING (yes = this camera has it)', '']
    for name, why in NOTABLE:
        n = _named(camera, name)
        acc = _access(n) if n is not None else 'n/a'
        has = n is not None and acc != 'n/a'
        out.append(f'  [{"yes" if has else " no"}] {name:30s} {acc:5s} '
                   f'{_value(n) if has else "":40s}  {why}')
    out += ['', 'EVERY FEATURE, BY CATEGORY', '']
    try:
        root = camera.GetNodeMap().GetNode('Root')
    except Exception:
        root = None
    seen = set()

    def walk(node, depth):
        for f in _features(node):
            nm = _name(f)
            if nm in seen:
                continue
            seen.add(nm)
            kids = _features(f)
            if kids:
                out.append('  ' * depth + f'{nm}/')
                walk(f, depth + 1)
            else:
                typed = _named(camera, nm) or f
                out.append('  ' * depth + f'{nm:40s} {_access(typed):5s} '
                           f'{_value(typed)}')
    if root is not None:
        walk(root, 1)
    else:
        out.append('  (the node tree could not be read)')
    return out


def write(camera, path: str) -> str:
    """Write the report; returns the path."""
    lines = report_lines(camera)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = path + '.part'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    os.replace(tmp, path)
    return path


if __name__ == '__main__':          # pragma: no cover (needs the camera)
    from pypylon import pylon
    cam = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
    cam.Open()
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        p = write(cam, os.path.join(os.environ.get('LUMAVIEW_LOGS')
                                    or os.path.join(here, 'logs'),
                                    'camera_features.txt'))
        print(open(p, encoding='utf-8').read())
    finally:
        cam.Close()
