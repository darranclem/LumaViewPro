"""Videos and picture sequences from frames that are made one at a time
(the data viewer's "Video..." window, ``data_viewer_ui.py``). Pure: no Kivy,
nothing here knows about runs; a frame is an RGB picture (rows, columns, 3)
of 8 bits.

- ``plan``: which frames, how long the video lasts, how much real time one
  second of it shows.
- ``fit_size``, ``conform``, ``crop``: the size of the frames (sides even,
  as the video codecs want).
- ``scale_bar``, ``draw_scale_bar``, ``stamp``: what is drawn into a frame.
- ``available``: the formats that can be written with what is installed
  (OpenCV for MP4 / AVI, Pillow or imageio for GIF, tifffile for a TIFF
  stack, OpenCV or Pillow for PNG frames), and what a missing one needs.
- ``write``: frames from an iterator into one file (written beside it
  first, then renamed), never holding more than one frame, except for a GIF
  (Pillow keeps every frame, one byte a pixel, until the file is written).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile

import numpy as np

try:
    import cv2
except Exception:                                   # pragma: no cover
    cv2 = None
try:
    from PIL import Image as _PIL, ImageDraw as _PILDraw
except Exception:                                   # pragma: no cover
    _PIL = _PILDraw = None
try:
    import imageio as _imageio
except Exception:
    _imageio = None
try:
    import tifffile
except Exception:                                   # pragma: no cover
    tifffile = None

FORMATS = ('mp4', 'avi', 'gif', 'tiff', 'png')
LABELS = {'mp4': 'MP4 video', 'avi': 'AVI video (Motion JPEG, opens in ImageJ / Fiji)',
          'gif': 'Animated GIF', 'tiff': 'TIFF stack of the frames (RGB)',
          'png': 'Folder of PNG frames'}
EXT = {'mp4': '.mp4', 'avi': '.avi', 'gif': '.gif', 'tiff': '.tiff', 'png': ''}
FPS_MIN, FPS_MAX = 0.1, 60.0
SIZES = ('full', '1080p', '720p')
CORNERS = ('tl', 'tr', 'bl', 'br')
CORNER_LABELS = {'tl': 'top left', 'tr': 'top right', 'bl': 'bottom left',
                 'br': 'bottom right'}
GIF_BYTES = 1.5e9           # what a GIF's frames may take in memory (one byte a pixel)



def _swap(tmp: str, path: str) -> None:
    """``os.replace`` that tries again for up to 3 s: Windows refuses the
    swap for a moment while another program (virus scanner, indexer, a
    window reading the file) has the target open."""
    import time as _time
    for attempt in range(30):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 29:
                raise
            _time.sleep(0.1)

class Stopped(RuntimeError):
    """The writing was stopped; nothing is left behind."""


def _stopped(cancel) -> bool:
    if cancel is None:
        return False
    if hasattr(cancel, 'is_set'):
        return bool(cancel.is_set())
    return bool(cancel())


# -------------------------------------------------------------- planning

def clamp_fps(fps) -> float:
    try:
        v = float(fps)
    except (TypeError, ValueError):
        v = 5.0
    if not math.isfinite(v):
        v = 5.0
    return min(max(v, FPS_MIN), FPS_MAX)


def clock(seconds: float) -> str:
    """A length of time in words: 0.8 s, 12 s, 3 min 20 s, 2 h 05 min, 3 d 4 h."""
    s = max(float(seconds), 0.0)
    if s < 10:
        return f'{s:.1f} s'
    if s < 60:
        return f'{s:.0f} s'
    if s < 3600:
        return f'{int(s // 60)} min {int(s % 60):02d} s'
    if s < 86400:
        return f'{int(s // 3600)} h {int(s % 3600 // 60):02d} min'
    return f'{int(s // 86400)} d {int(s % 86400 // 3600)} h'


def plan(n_frames: int, fps: float, first: int = 1, last: int | None = None,
         step: int = 1, loops: int = 1, interval_s: float | None = None) -> dict:
    """Which of ``n_frames`` source frames go into the video and how long it
    lasts. ``first`` / ``last`` are counted from 1 (``last`` None: the last
    one), every ``step``-th is taken, and the whole is repeated ``loops``
    times. Returns ``indices`` (counted from 0, one pass), ``n`` (their
    number), ``frames`` (with the repeats), ``fps`` (within 0.1 .. 60),
    ``duration_s`` and, with the time between source frames ``interval_s``,
    ``real_s_per_s`` (seconds of the experiment in one second of video), and
    all of it in words (``text``)."""
    n_frames = max(int(n_frames), 0)
    fps = clamp_fps(fps)
    step = max(int(step or 1), 1)
    loops = max(int(loops or 1), 1)
    first = min(max(int(first or 1), 1), max(n_frames, 1))
    last = n_frames if last in (None, '', 0) else min(max(int(last), first), n_frames)
    indices = list(range(first - 1, last, step)) if n_frames else []
    n = len(indices)
    frames = n * loops
    duration = frames / fps
    real = None
    if interval_s is not None and float(interval_s) > 0:
        real = float(interval_s) * step * fps
    text = (f'{n} frame' + ('' if n == 1 else 's')
            + (f' x {loops} repeats' if loops > 1 else '')
            + f' at {fps:g} per second: {clock(duration)}')
    if real is not None:
        text += f'; one second of video shows {clock(real)} of the experiment'
    return {'indices': indices, 'n': n, 'frames': frames, 'fps': fps, 'step': step,
            'loops': loops, 'first': first, 'last': last, 'duration_s': duration,
            'real_s_per_s': real, 'text': text}


def _even(v: float) -> int:
    return max(int(round(v)) // 2 * 2, 2)


def fit_size(w: int, h: int, target=None) -> tuple[int, int]:
    """The frame size (width, height; both even) for a picture of ``w`` x
    ``h``: ``target`` None or 'full' as it is, '1080p' / '720p' made smaller
    to fit 1920 x 1080 / 1280 x 720 (never enlarged), a number: the longest
    side made that many pixels."""
    w, h = max(int(w), 1), max(int(h), 1)
    if target in (None, '', 'full'):
        f = 1.0
    elif target in ('1080p', '720p'):
        bw, bh = (1920, 1080) if target == '1080p' else (1280, 720)
        f = min(bw / w, bh / h, 1.0)
    else:
        side = float(target)
        if not side >= 2:
            raise ValueError('the longest side must be 2 pixels or more')
        f = side / max(w, h)
    return _even(w * f), _even(h * f)


def crop(frame: np.ndarray, rect) -> np.ndarray:
    """``frame`` cut to ``rect`` (x0, y0, x1, y1 in its pixels, any order;
    cut to the picture). None, or a rectangle outside it: the whole frame."""
    if rect is None:
        return frame
    h, w = frame.shape[:2]
    x0, x1 = sorted((float(rect[0]), float(rect[2])))
    y0, y1 = sorted((float(rect[1]), float(rect[3])))
    x0, y0 = max(int(math.floor(x0)), 0), max(int(math.floor(y0)), 0)
    x1, y1 = min(int(math.ceil(x1)), w), min(int(math.ceil(y1)), h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return frame
    return frame[y0:y1, x0:x1]


def _rgb8(frame: np.ndarray) -> np.ndarray:
    a = np.asarray(frame)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=-1)
    elif a.shape[-1] > 3:
        a = a[..., :3]
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


def conform(frame: np.ndarray, size=None) -> np.ndarray:
    """``frame`` as 8-bit RGB of exactly ``size`` (width, height)."""
    a = _rgb8(frame)
    if size is None:
        return a
    w, h = int(size[0]), int(size[1])
    if (a.shape[1], a.shape[0]) == (w, h):
        return a
    if cv2 is not None:
        small = w <= a.shape[1] and h <= a.shape[0]
        return np.ascontiguousarray(cv2.resize(
            a, (w, h), interpolation=cv2.INTER_AREA if small else cv2.INTER_LINEAR))
    ys = np.clip((np.arange(h) * a.shape[0] / h).astype(int), 0, a.shape[0] - 1)
    xs = np.clip((np.arange(w) * a.shape[1] / w).astype(int), 0, a.shape[1] - 1)
    return np.ascontiguousarray(a[ys][:, xs])


# ------------------------------------------------------- drawn into frames

def scale_bar(um_per_px: float, width_px: int, fraction: float = 0.2):
    """A round length for a scale bar in a picture ``width_px`` wide: the
    longest of 1, 2, 5 x a power of ten (um) that takes at most ``fraction``
    of the width. Returns (um, pixels), or None when the pixel size is not
    known or the picture is too small."""
    try:
        um_per_px = float(um_per_px)
    except (TypeError, ValueError):
        return None
    if not (um_per_px > 0 and math.isfinite(um_per_px)) or width_px < 8:
        return None
    most = um_per_px * width_px * float(fraction)
    k = math.floor(math.log10(most))
    um = 10.0 ** k
    for m in (5.0, 2.0, 1.0):
        if m * 10.0 ** k <= most * (1 + 1e-9):
            um = m * 10.0 ** k
            break
    px = int(round(um / um_per_px))
    if px < 1:
        return None
    return um, px


def bar_text(um: float) -> str:
    if um >= 1000:
        return f'{um / 1000:g} mm'
    return f'{um:g} um'


def _text_size(h: int) -> float:
    return max(h / 900.0, 0.35)


def _anchor(w, h, tw, th, corner, pad):
    x = pad if corner in ('tl', 'bl') else w - pad - tw
    y = pad if corner in ('tl', 'tr') else h - pad - th
    return max(int(x), 0), max(int(y), 0)


def stamp(frame: np.ndarray, text: str, corner: str = 'tl') -> np.ndarray:
    """A copy of ``frame`` with ``text`` in a corner ('tl', 'tr', 'bl',
    'br'): white with a black edge, its size by the frame's height."""
    out = _rgb8(frame).copy()
    if not text:
        return out
    if corner not in CORNERS:
        raise ValueError(f'corner must be one of {CORNERS}')
    h, w = out.shape[:2]
    if cv2 is not None:
        size = _text_size(h)
        thick = max(int(round(1.6 * size)), 1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), base = cv2.getTextSize(text, font, size, thick)
        pad = int(10 * size) + 3
        x, y = _anchor(w, h, tw, th + base, corner, pad)
        org = (x, y + th)
        cv2.putText(out, text, org, font, size, (0, 0, 0), thick + max(int(2 * size), 2),
                    cv2.LINE_AA)
        cv2.putText(out, text, org, font, size, (255, 255, 255), thick, cv2.LINE_AA)
        return out
    if _PIL is not None:
        im = _PIL.fromarray(out)
        d = _PILDraw.Draw(im)
        box = d.textbbox((0, 0), text)
        x, y = _anchor(w, h, box[2] - box[0], box[3] - box[1], corner, 4)
        d.text((x, y), text, fill=(255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0))
        return np.asarray(im).copy()
    return out


def draw_scale_bar(frame: np.ndarray, um_per_px: float, corner: str = 'br') -> np.ndarray:
    """A copy of ``frame`` with a scale bar and its length (``scale_bar``)
    in a corner; unchanged when the pixel size is not known."""
    out = _rgb8(frame).copy()
    h, w = out.shape[:2]
    found = scale_bar(um_per_px, w)
    if found is None:
        return out
    um, px = found
    size = _text_size(h)
    pad = int(12 * size) + 3
    bar_h = max(int(round(6 * size)), 2)
    left = pad if corner in ('tl', 'bl') else w - pad - px
    top = pad if corner in ('tl', 'tr') else h - pad - bar_h
    left, top = max(left, 0), max(top, 0)
    out[max(top - 1, 0):top + bar_h + 1, max(left - 1, 0):left + px + 1] = 0
    out[top:top + bar_h, left:left + px] = 255
    text = bar_text(um)
    if cv2 is not None:
        thick = max(int(round(1.6 * size)), 1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), base = cv2.getTextSize(text, font, size * 0.8, thick)
        x = min(max(left + (px - tw) // 2, 0), max(w - tw, 0))
        y = top - base - 2 if corner in ('bl', 'br') else top + bar_h + th + 4
        if 0 < y <= h:
            cv2.putText(out, text, (x, y), font, size * 0.8, (0, 0, 0),
                        thick + max(int(2 * size), 2), cv2.LINE_AA)
            cv2.putText(out, text, (x, y), font, size * 0.8, (255, 255, 255), thick,
                        cv2.LINE_AA)
    return out


# ------------------------------------------------------------- formats

_MP4 = None                 # (codec name, fourcc, backend) once tried


def _try_writer(path, fourcc, api, fps, size):
    try:
        if api is None:
            w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), float(fps), size)
        else:
            w = cv2.VideoWriter(path, api, cv2.VideoWriter_fourcc(*fourcc), float(fps), size)
    except Exception:
        return None
    if not w.isOpened():
        w.release()
        return None
    return w


def _mp4_candidates():
    """(name, fourcc, backend) to try, in order: H.264 by Windows' own
    encoder (Media Foundation), H.264 by whatever OpenCV finds, MPEG-4."""
    out = []
    msmf = getattr(cv2, 'CAP_MSMF', None)
    if os.name == 'nt' and msmf is not None:
        out.append(('H.264 (avc1)', 'avc1', msmf))
    else:
        out.append(('H.264 (avc1)', 'avc1', None))
    out.append(('MPEG-4 (mp4v)', 'mp4v', getattr(cv2, 'CAP_FFMPEG', None)))
    out.append(('MPEG-4 (mp4v)', 'mp4v', None))
    return out


def _frames_in(path: str) -> int:
    cap = cv2.VideoCapture(path)
    try:
        n = 0
        while n < 100000:
            ok, _f = cap.read()
            if not ok:
                break
            n += 1
        return n
    finally:
        cap.release()


def mp4_codec():
    """What an MP4 is written with here: (name, fourcc, backend) of the first
    codec that writes a small video which can be read back (H.264 tried
    first), or None. Tried once."""
    global _MP4
    if cv2 is None:
        return None
    if _MP4 is not None:
        return _MP4 or None
    os.environ.setdefault('OPENCV_FFMPEG_LOGLEVEL', '-8')
    folder = tempfile.mkdtemp(prefix='lvp_video_probe_')
    found = False
    try:
        yy, xx = np.mgrid[0:240, 0:320]
        for i, (name, fourcc, api) in enumerate(_mp4_candidates()):
            path = os.path.join(folder, f'probe{i}.mp4')
            w = _try_writer(path, fourcc, api, 10.0, (320, 240))
            if w is None:
                continue
            try:
                for k in range(5):
                    w.write(np.stack([(xx + 20 * k) % 256, (yy * 2) % 256,
                                      np.full_like(xx, 40 * k)], axis=-1).astype(np.uint8))
            finally:
                w.release()
            try:
                good = os.path.getsize(path) > 0 and _frames_in(path) >= 1
            except OSError:
                good = False
            if good:
                found = (name, fourcc, api)
                break
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    _MP4 = found
    return found or None


def available() -> dict:
    """Every format: ``{'ok': bool, 'how': words, 'needs': what is missing}``."""
    out = {}
    codec = mp4_codec() if cv2 is not None else None
    if codec:
        how = codec[0]
        if codec[1] != 'avc1':
            how += ' (H.264 cannot be written by the installed OpenCV)'
        out['mp4'] = {'ok': True, 'how': how, 'needs': ''}
    else:
        out['mp4'] = {'ok': False, 'how': '',
                      'needs': 'opencv-python with a video encoder (or imageio-ffmpeg)'}
    out['avi'] = ({'ok': True, 'how': 'Motion JPEG', 'needs': ''} if cv2 is not None else
                  {'ok': False, 'how': '', 'needs': 'opencv-python'})
    if _PIL is not None:
        out['gif'] = {'ok': True, 'how': 'Pillow, 256 colours per frame', 'needs': ''}
    elif _imageio is not None:
        out['gif'] = {'ok': True, 'how': 'imageio', 'needs': ''}
    else:
        out['gif'] = {'ok': False, 'how': '', 'needs': 'Pillow (pip install pillow) or imageio'}
    out['tiff'] = ({'ok': True, 'how': 'multi-page RGB TIFF', 'needs': ''}
                   if tifffile is not None else
                   {'ok': False, 'how': '', 'needs': 'tifffile'})
    out['png'] = ({'ok': True, 'how': 'frame_0001.png, ...', 'needs': ''}
                  if cv2 is not None or _PIL is not None else
                  {'ok': False, 'how': '', 'needs': 'opencv-python or Pillow'})
    return out


def offered() -> list:
    """The formats there is a writer for, without trying one out (``write``
    finds the codec; ``available`` says exactly what works)."""
    out = []
    if cv2 is not None:
        out += ['mp4', 'avi']
    if _PIL is not None or _imageio is not None:
        out.append('gif')
    if tifffile is not None:
        out.append('tiff')
    if cv2 is not None or _PIL is not None:
        out.append('png')
    return out


def format_of(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    return {'.mp4': 'mp4', '.m4v': 'mp4', '.avi': 'avi', '.gif': 'gif', '.tif': 'tiff',
            '.tiff': 'tiff', '.png': 'png', '': 'png'}.get(ext, '')


def output_path(folder: str, name: str, fps: float, fmt: str) -> str:
    """``<folder>/<name>_<fps>fps.<ext>`` (for 'png' a folder ``..._frames``)."""
    if fmt not in FORMATS:
        raise ValueError(f'format must be one of {FORMATS}')
    safe = ''.join(c if (c.isalnum() or c in '-_+') else '_' for c in str(name)).strip('_')
    rate = f'{clamp_fps(fps):g}'.replace('.', 'p')
    base = f'{safe or "video"}_{rate}fps'
    return os.path.join(folder, base + ('_frames' if fmt == 'png' else EXT[fmt]))


def _part(path: str, fmt: str) -> str:
    """The name the file has while it is written (the video writers go by
    the extension, so it is kept)."""
    if fmt == 'png':
        return path + '.part'
    stem, ext = os.path.splitext(path)
    return stem + '.part' + ext


def _save_png(path: str, rgb: np.ndarray) -> None:
    if cv2 is not None:
        ok, buf = cv2.imencode('.png', rgb[..., ::-1])
        if not ok:
            raise IOError(f'could not encode {path}')
        with open(path, 'wb') as f:
            f.write(buf.tobytes())
    else:
        _PIL.fromarray(rgb).save(path)


def _load_png(path: str) -> np.ndarray:
    if cv2 is not None:
        return np.ascontiguousarray(
            cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)[..., ::-1])
    return np.asarray(_PIL.open(path).convert('RGB'))


def _sized(frames, size, cancel, progress):
    """The frames as 8-bit RGB of one size (the first frame's, sides even,
    when none is given), one at a time."""
    n = 0
    for f in frames:
        if _stopped(cancel):
            raise Stopped('stopped')
        a = _rgb8(f)
        if size is None:
            size = (_even(a.shape[1]), _even(a.shape[0]))
        a = conform(a, size)
        n += 1
        if progress is not None:
            progress(n)
        yield a


def write(path: str, frames, fps: float, fmt: str | None = None, *, loops: int = 1,
          size=None, cancel=None, progress=None) -> dict:
    """Write ``frames`` (an iterator of RGB pictures, taken one at a time) to
    ``path`` as ``fmt`` ('mp4', 'avi', 'gif', 'tiff', 'png'; None: by the
    extension). Every frame is made ``size`` (width, height; None: the first
    frame's, sides made even). ``loops``: an MP4 / AVI holds the frames that
    many times over (they are kept as PNGs in a temporary folder meanwhile),
    a GIF is told to play that many times (0: for ever); a TIFF stack and PNG
    frames hold them once. Written beside ``path`` first and renamed when
    whole; ``cancel`` (an Event or a function) stops it and leaves nothing.
    ``progress(n)`` is called after every frame taken.

    Returns ``{'path', 'format', 'frames' (in the file), 'source_frames',
    'size', 'fps', 'codec', 'note'}``."""
    fmt = fmt or format_of(path)
    if fmt not in FORMATS:
        raise ValueError(f'format must be one of {FORMATS}')
    state = available()[fmt]
    if not state['ok']:
        raise RuntimeError(f'{LABELS[fmt]} cannot be written here: it needs {state["needs"]}')
    fps = clamp_fps(fps)
    loops = int(loops)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    tmp = _part(path, fmt)
    it = _sized(frames, size, cancel, progress)
    info = {'path': path, 'format': fmt, 'fps': fps, 'codec': state['how'], 'note': ''}
    try:
        if fmt in ('mp4', 'avi'):
            n, got = _write_video(tmp, it, fps, fmt, max(loops, 1), cancel, info)
        elif fmt == 'gif':
            n, got = _write_gif(tmp, it, fps, loops, info)
        elif fmt == 'tiff':
            n, got = _write_tiff(tmp, it, fps)
        else:
            n, got = _write_pngs(tmp, it)
        if not n:
            raise ValueError('no frame to write')
    except BaseException:
        _remove(tmp)
        raise
    if fmt == 'png' and os.path.isdir(path):
        # Frames of an earlier export of this name: this one beside them.
        k = 2
        while os.path.exists(f'{path}_{k}'):
            k += 1
        path = f'{path}_{k}'
        info['path'] = path
    _swap(tmp, path)
    info.update(frames=n * (max(loops, 1) if fmt in ('mp4', 'avi') else 1),
                source_frames=n, size=got)
    return info


def _remove(tmp: str) -> None:
    try:
        if os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
        elif os.path.exists(tmp):
            os.remove(tmp)
    except OSError:
        pass


def _write_video(tmp, it, fps, fmt, loops, cancel, info):
    writer, size, n = None, None, 0
    spool = tempfile.mkdtemp(prefix='lvp_video_frames_') if loops > 1 else None
    try:
        for a in it:
            if writer is None:
                size = (a.shape[1], a.shape[0])
                if fmt == 'avi':
                    writer = _try_writer(tmp, 'MJPG', None, fps, size)
                    if writer is not None:
                        writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 92)
                else:
                    first = mp4_codec()
                    tried = ([first] if first else []) + [c for c in _mp4_candidates()
                                                          if c != first]
                    for name, fourcc, api in tried:
                        _remove(tmp)
                        writer = _try_writer(tmp, fourcc, api, fps, size)
                        if writer is not None:
                            info['codec'] = name
                            if first and name != first[0]:
                                info['note'] = (f'{first[0]} does not take {size[0]} x '
                                                f'{size[1]} pixels here: written as {name}')
                            break
                if writer is None:
                    raise RuntimeError(f'no video encoder for {fmt} at {size[0]} x {size[1]}')
            writer.write(np.ascontiguousarray(a[..., ::-1]))
            if spool is not None:
                _save_png(os.path.join(spool, f'{n:06d}.png'), a)
            n += 1
        for _k in range(loops - 1):
            for i in range(n):
                if _stopped(cancel):
                    raise Stopped('stopped')
                writer.write(np.ascontiguousarray(
                    _load_png(os.path.join(spool, f'{i:06d}.png'))[..., ::-1]))
    finally:
        if writer is not None:
            writer.release()
        if spool is not None:
            shutil.rmtree(spool, ignore_errors=True)
    return n, size


def _write_gif(tmp, it, fps, loops, info):
    # A GIF's frame time is in hundredths of a second (and players treat
    # under 0.02 s as slow): the rate is rounded to that.
    ms = max(int(round(100.0 / fps)) * 10, 20)
    if abs(1000.0 / ms - fps) > 0.01 * fps:
        info['note'] = f'a GIF frame lasts a whole number of 1/100 s: {1000.0 / ms:.3g} per second'
    info['fps'] = 1000.0 / ms
    size, n, held = None, 0, 0

    def pages():
        nonlocal size, n, held
        for a in it:
            size = (a.shape[1], a.shape[0])
            held += a.shape[0] * a.shape[1]
            if held > GIF_BYTES:
                raise MemoryError('too many pixels for an animated GIF (its frames are held '
                                  'in memory): choose a smaller size, fewer frames, or MP4')
            n += 1
            yield a
    if _PIL is not None:
        gen = (_PIL.fromarray(a).quantize(256) for a in pages())
        first = next(gen, None)
        if first is None:
            return 0, None
        kw = {'save_all': True, 'append_images': gen, 'duration': ms, 'disposal': 1,
              'optimize': False}
        if loops != 1:
            # Pillow's "loop" is the number of repeats after the first showing.
            kw['loop'] = 0 if loops <= 0 else loops - 1
        first.save(tmp, format='GIF', **kw)
    else:
        with _imageio.get_writer(tmp, format='GIF', mode='I', duration=ms / 1000.0,
                                 loop=0 if loops <= 0 else loops) as w:
            for a in pages():
                w.append_data(a)
    return n, size


def _write_tiff(tmp, it, fps):
    size, n = None, 0
    with tifffile.TiffWriter(tmp, bigtiff=True) as tw:
        for a in it:
            size = (a.shape[1], a.shape[0])
            tw.write(a, photometric='rgb', contiguous=False, metadata=None,
                     description=json.dumps({'lumaviewpro_viewer': 'video frames',
                                             'fps': fps}) if n == 0 else None)
            n += 1
    return n, size


def _write_pngs(tmp, it):
    _remove(tmp)
    os.makedirs(tmp)
    size, n = None, 0
    for a in it:
        size = (a.shape[1], a.shape[0])
        _save_png(os.path.join(tmp, f'frame_{n + 1:04d}.png'), a)
        n += 1
    return n, size


def read_info(path: str) -> dict:
    """What a written file holds: ``{'frames', 'size' (width, height),
    'fps' (None when the format has none)}`` (to check an export)."""
    if os.path.isdir(path):
        names = sorted(n for n in os.listdir(path) if n.lower().endswith('.png'))
        a = _load_png(os.path.join(path, names[0])) if names else None
        return {'frames': len(names), 'fps': None,
                'size': (a.shape[1], a.shape[0]) if a is not None else None}
    fmt = format_of(path)
    if fmt in ('mp4', 'avi'):
        cap = cv2.VideoCapture(path)
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        finally:
            cap.release()
        return {'frames': _frames_in(path), 'size': size, 'fps': fps}
    if fmt == 'gif':
        with _PIL.open(path) as im:
            ms = im.info.get('duration') or 0
            return {'frames': getattr(im, 'n_frames', 1), 'size': im.size,
                    'fps': 1000.0 / ms if ms else None, 'loop': im.info.get('loop')}
    if fmt == 'tiff':
        with tifffile.TiffFile(path) as tf:
            page = tf.pages[0]
            return {'frames': len(tf.pages), 'fps': None,
                    'size': (int(page.imagewidth), int(page.imagelength))}
    raise ValueError(f'not a video or frames: {path}')
