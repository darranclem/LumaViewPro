"""Quark's tile stitching and shading (flat-field) correction, for LumaViewPro.

Quark is a separate program (Rust). Its stitching and shading code is used here as it is, not
re-written in Python: the compiled module ``quark_tiles`` (built from Quark's ``quark-py``
crate with PyO3) is loaded and its functions wrapped so that they take and return NumPy
arrays. One module file serves every Python from 3.9 on.

What it does that LumaViewPro's own code does not:

* **Shading without a reference image.** The illumination pattern every tile shares is
  measured from the tiles themselves (the per-pixel median over the plain ones) and divided
  out. No empty-field reference has to be captured first.
* **Stitching by the overlaps.** Tiles start at their stage positions and are moved only
  where their overlaps agree better elsewhere; overlaps are blended instead of one tile
  overwriting the other.

Where the module is looked for: ``lib/quark/quark_tiles.pyd`` in this folder (committed; built
with ``tools/build_quark_tiles.ps1``), then anywhere on ``sys.path``. Without it every function
here raises ``QuarkUnavailable`` with instructions, and LumaViewPro carries on with its own
stitching.

Folders it reads:

* a **tile scan** written by ``acquisition.run_tile_scan``: ``tile_NNNN_<channel>.tiff`` with
  ``tile_scan.json`` (the stage position of every tile and the pixel size);
* a **plate protocol** folder: ``experiment.json`` and one sub-folder per well holding
  ``<well>_<site>_Z<n>_<channel>_t<n>.tiff``.

Shading correction on its own (no stitching):

* ``measure_shading(folder)``: the gain map of every channel, measured from the folder's
  tiles. LumaViewPro stores it as that channel's shading reference
  (``ShadingCorrector.set_measured``), so the **Shading** switch applies it to the live
  view and to everything captured afterwards, with no empty-field reference.
* ``correct_folder(folder)``: a shading-corrected copy of every tile, written to
  ``<folder>/shading_corrected`` with the gain maps and a record of what was measured. The
  tiles themselves are never changed.
* ``basic_folder(folder)``: each colour's BaSiC flat field (Quark's robust shading
  correction) from the folder's images, its tiles and this app's position, well and run files.

Shading of any one picture, stitched or not (field flattening): ``flatten_field`` (the
illumination measured from the picture itself, its shape chosen from ``FLAT_MODELS``),
``field_illumination`` (the correction alone, to keep and apply to later frames),
``flatten_file`` / ``flatten_folder`` (corrected copies in ``field_flattened``).

Command line (writes ``<name>_stitched.ome.tif`` per well into ``<folder>/quark``)::

    .venv\\Scripts\\python quark_stitch.py <folder> [--well D5] [--out DIR] [--reduce 2]
    .venv\\Scripts\\python quark_stitch.py <folder> --correct     (corrected tiles instead)
    .venv\\Scripts\\python quark_stitch.py <folder or file> --flatten [--model rings]
    .venv\\Scripts\\python quark_stitch.py <folder> --basic
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
from collections import Counter

import numpy as np

TILE_SCAN_SIDECAR = 'tile_scan.json'
SHADING_OUT = 'shading_corrected'
FLATTEN_OUT = 'field_flattened'
# Sub-folders that hold what was made from a folder's images (Quark's stitches, corrected and
# flattened copies, the online processing's stitches, composites, videos, previews and shading
# maps, the planes it keeps): never read as fields, corrected or flattened again.
OUTPUT_DIRS = frozenset({'quark', SHADING_OUT, FLATTEN_OUT, 'stitched', 'composites', 'videos',
                         'previews', 'shading', '_processing_planes'})
# Copies written beside their original by an earlier version: not fields either.
FLATTENED_SUFFIX = '_flattened'
# A run's processed files (data_viewer.process_run): <run>/processed_<time>, not fields either.
PROCESSED_PREFIX = 'processed_'
_HERE = os.path.dirname(os.path.abspath(__file__))
_MODULE_DIR = os.path.join(_HERE, 'lib', 'quark')
_module = None
_why = ''


class QuarkUnavailable(RuntimeError):
    """The compiled Quark module is not installed on this computer."""


def _load():
    """The ``quark_tiles`` module, or None (the reason is kept for ``why_unavailable``)."""
    global _module, _why
    if _module is not None:
        return _module
    if os.path.isdir(_MODULE_DIR) and _MODULE_DIR not in sys.path:
        sys.path.insert(0, _MODULE_DIR)
    try:
        import quark_tiles
        _module = quark_tiles
        _why = ''
    except Exception as e:          # ImportError, or a DLL that will not load
        _why = (f'Quark stitching is not installed ({e}). Copy quark_tiles.pyd into '
                f'{_MODULE_DIR}, or build it with tools\\build_quark_tiles.ps1.')
    return _module


def available() -> bool:
    """Whether Quark's stitching can be used on this computer."""
    return _load() is not None


def why_unavailable() -> str:
    """Why not (empty when it is available)."""
    _load()
    return _why


def version() -> str:
    return _need().version()


def _need():
    m = _load()
    if m is None:
        raise QuarkUnavailable(_why)
    return m


# ------------------------------------------------------------------ folders

def scan(folder: str) -> dict:
    """What a tile-scan or plate folder holds: name, wells (a tile scan is one well named
    ``scan``), channels, time points, tile size, stage pitch, notes."""
    return json.loads(_need().scan(os.fspath(folder)))


def flat_field(folder: str, channel: int = 0, time: int | None = None,
               z: int | None = None, max_fields: int = 64):
    """The illumination pattern the tiles of ``channel`` share, measured from the folder's
    own tiles. Returns ``(gain, info)``: ``gain`` is float32 (rows, columns) with mean 1,
    ``stored = gain x true``; ``info`` says how many tiles were plain enough to use and how
    well the pattern is known (``split_half_rms``, 0.004 = 0.4 %)."""
    raw, w, h, info = _need().flat_field(os.fspath(folder), channel, time, z, max_fields)
    return np.frombuffer(raw, dtype='<f4').reshape(h, w).copy(), json.loads(info)


def stitch_well(folder: str, well: str = 'scan', channels: list[int] | None = None,
                time: int | None = None, z: int | None = None, reduce: int = 1,
                pixel_um: float | None = None, shading: bool = True,
                register: bool = True):
    """One well (or the tile scan) stitched as Quark opens it.

    Returns ``(mosaic, info)``: ``mosaic`` is uint16 (channels, rows, columns); ``info``
    states the pixel size used and where it came from, what the shading correction found
    for each channel, what the registration found, and any tile that was missing.

    ``channels``: indices into ``scan(folder)['channels']`` (default all). ``reduce``: each
    output pixel is the mean of ``reduce x reduce`` stored ones. ``pixel_um``: micrometres
    per stored pixel (default: the scan's own, else measured from the plate, else the size
    at which the tiles abut). ``shading`` / ``register``: switch either step off.
    """
    raw, w, h, c, info = _need().stitch_well(os.fspath(folder), well, channels, time, z,
                                             max(int(reduce), 1), pixel_um, shading, register)
    return np.frombuffer(raw, dtype='<u2').reshape(c, h, w).copy(), json.loads(info)


def export_well(folder: str, well: str = 'scan', out_dir: str | None = None,
                stem: str | None = None, **kwargs):
    """``stitch_well`` written as an OME-TIFF (channel names and pixel size in its metadata).
    Returns ``(path, info)``. ``out_dir`` defaults to ``<folder>/quark``."""
    out_dir = os.fspath(out_dir) if out_dir else os.path.join(os.fspath(folder), 'quark')
    path, info = _need().export_well(os.fspath(folder), well, out_dir, stem,
                                     kwargs.get('channels'), kwargs.get('time'),
                                     kwargs.get('z'), max(int(kwargs.get('reduce', 1)), 1),
                                     kwargs.get('pixel_um'), kwargs.get('shading', True),
                                     kwargs.get('register', True))
    return path, json.loads(info)


def export_folder(folder: str, out_dir: str | None = None, wells: list[str] | None = None,
                  status_cb=None, cancel=None, **kwargs) -> list[str]:
    """Every well of a folder (or the wells named) stitched and written, one OME-TIFF each.
    ``status_cb(text)`` is told what is being done; ``cancel`` is a ``threading.Event``."""
    listed = scan(folder)
    names = wells or [w['name'] for w in listed['wells']]
    written = []
    for i, name in enumerate(names):
        if cancel is not None and cancel.is_set():
            break
        if status_cb:
            status_cb(f'Quark stitching {name} ({i + 1}/{len(names)})...')
        path, _ = export_well(folder, name, out_dir, **kwargs)
        written.append(path)
    return written


# ------------------------------------------------------------- in memory

def flat_field_from_tiles(tiles: list[np.ndarray]):
    """The shared illumination pattern of tiles in memory (same shape, 2-D, at least four
    of them plain). Returns ``(gain, info)`` as ``flat_field`` does."""
    if not tiles:
        raise ValueError('no tiles')
    h, w = tiles[0].shape[:2]
    raw, info = _need().flat_field_from_tiles(
        [np.ascontiguousarray(t, dtype='<u2').tobytes() for t in tiles], w, h)
    return np.frombuffer(raw, dtype='<f4').reshape(h, w).copy(), json.loads(info)


def apply_flat_field(tile: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """A tile with the illumination divided out (``true = stored / gain``), uint16."""
    if tile.shape[:2] != gain.shape[:2]:
        raise ValueError(f'tile {tile.shape} and gain {gain.shape} differ in size')
    raw = _need().apply_flat_field(np.ascontiguousarray(tile, dtype='<u2').tobytes(),
                                   np.ascontiguousarray(gain, dtype='<f4').tobytes())
    return np.frombuffer(raw, dtype='<u2').reshape(tile.shape).copy()


# -------------------------------------------------------------- tile scans

# ------------------------------------------------------ shading on its own

def measure_shading(folder: str, channels: list[str] | None = None, status_cb=None) -> dict:
    """The shading of every channel of a tile-scan or plate folder, measured from its own
    tiles: ``{channel name: (gain, info)}``. ``gain`` is ``None`` where it could not be
    measured (too few plain tiles), with the reason in ``info['error']``."""
    listed = scan(folder)
    out = {}
    for index, ch in enumerate(listed['channels']):
        if channels is not None and ch not in channels:
            continue
        if status_cb:
            status_cb(f'Measuring the shading of {ch} from the images (Quark)...')
        try:
            out[ch] = flat_field(folder, index)
        except Exception as e:
            out[ch] = (None, {'error': str(e)})
    return out


def describe_shading(info: dict) -> str:
    """A few words on a measured gain map, for the status line and the stored note."""
    if 'error' in info:
        return f"not measured ({info['error']})"
    parts = ['measured from images (Quark)']
    if info.get('fields_used') is not None:
        of = f" of {info['fields_read']}" if info.get('fields_read') is not None else ''
        parts.append(f"{info['fields_used']}{of} tiles")
    if info.get('split_half_rms') is not None:
        parts.append(f"known to {100.0 * float(info['split_half_rms']):.1f} %")
    return ', '.join(parts)


def shading_was_applied(folder: str) -> bool:
    """Whether a tile scan's tiles were saved with LumaViewPro's shading switched on (what
    is measured from them is then what that reference left, not the whole pattern)."""
    try:
        with open(os.path.join(folder, TILE_SCAN_SIDECAR), encoding='utf-8') as f:
            return bool(json.load(f).get('shading_applied', False))
    except Exception:
        return False


def saved_corrected(folder: str) -> str:
    """How a folder's images were corrected when they were saved, from its records:
    'reference' (a tile scan taken with the Shading switch on, or a protocol run with shading
    'reference': divided by the references in use then), 'flatten' (a run whose frames were
    each flattened from themselves) or '' (saved as taken)."""
    if shading_was_applied(folder):
        return 'reference'
    try:
        with open(os.path.join(folder, 'experiment.json'), encoding='utf-8') as f:
            doc = json.load(f)
    except Exception:
        return ''
    run = doc.get('run') if isinstance(doc.get('run'), dict) else {}
    mode = run.get('shading', doc.get('run_shading', ''))
    return mode if mode in ('reference', 'flatten') else ''


def _walk(folder: str):
    """``os.walk`` of a folder without the sub-folders that hold what was made from its images
    (``OUTPUT_DIRS``, a run's ``processed_<time>`` folders)."""
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in OUTPUT_DIRS
                         and not d.lower().startswith(PROCESSED_PREFIX))
        yield root, dirs, sorted(files)


def _tile_files(folder: str, channel: str) -> list[str]:
    """The tiles of ``channel`` under ``folder`` (a tile scan's ``tile_NNNN_<ch>.tiff``, a
    plate's ``<well>_<site>_Z<n>_<ch>_t<n>.tiff``), not what this module or the online
    processing made from them (``OUTPUT_DIRS``, stitched pictures, flattened copies)."""
    named = re.compile(rf'(^|_){re.escape(channel)}(_t\d+)?\.tiff?$', re.IGNORECASE)
    found = []
    for root, _dirs, files in _walk(folder):
        for name in files:
            low = name.lower()
            if named.search(name) and not low.startswith('stitched') \
                    and '_stitched' not in low and FLATTENED_SUFFIX not in low:
                found.append(os.path.join(root, name))
    return found


def correct_folder(folder: str, out_dir: str | None = None, channels: list[str] | None = None,
                   status_cb=None) -> dict:
    """Write a shading-corrected copy of every tile of a tile-scan or plate folder to
    ``<folder>/shading_corrected`` (same names and sub-folders), with each channel's gain map
    (``gain_<channel>.npy``) and ``shading.json`` saying what was measured and done. The
    shading is measured from the folder's own tiles. Returns that record."""
    import tifffile
    folder = os.fspath(folder)
    out_dir = out_dir or os.path.join(folder, SHADING_OUT)
    os.makedirs(out_dir, exist_ok=True)
    record = {'format': 'lvp-shading-1', 'source': folder, 'channels': {}}
    for ch, (gain, info) in measure_shading(folder, channels, status_cb).items():
        entry = {'measured': describe_shading(info), 'info': info, 'corrected': 0, 'skipped': []}
        record['channels'][ch] = entry
        if gain is None:
            continue
        np.save(os.path.join(out_dir, f'gain_{ch}.npy'), gain)
        files = _tile_files(folder, ch)
        for k, path in enumerate(files):
            if status_cb and k % 10 == 0:
                status_cb(f'Shading correction {ch}: tile {k + 1} of {len(files)}')
            tile = tifffile.imread(path)
            if tile.ndim != 2 or tile.shape != gain.shape or tile.dtype not in (np.uint8, np.uint16):
                entry['skipped'].append(os.path.relpath(path, folder))
                continue
            fixed = apply_flat_field(tile.astype(np.uint16), gain)
            if tile.dtype == np.uint8:
                fixed = np.clip(fixed, 0, 255).astype(np.uint8)
            target = os.path.join(out_dir, os.path.relpath(path, folder))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            tifffile.imwrite(target, fixed)
            entry['corrected'] += 1
    # The records that make the corrected copy a folder of its own (stitchable as it is).
    try:
        with open(os.path.join(folder, TILE_SCAN_SIDECAR), encoding='utf-8') as f:
            scan_record = json.load(f)
        scan_record['shading_applied'] = True
        with open(os.path.join(out_dir, TILE_SCAN_SIDECAR), 'w', encoding='utf-8') as f:
            json.dump(scan_record, f, indent=1)
    except FileNotFoundError:
        pass
    if os.path.exists(os.path.join(folder, 'experiment.json')):
        shutil.copyfile(os.path.join(folder, 'experiment.json'), os.path.join(out_dir, 'experiment.json'))
    with open(os.path.join(out_dir, 'shading.json'), 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=1)
    record['out_dir'] = out_dir
    return record


# ------------------------------------------- field flattening of any image

# The shapes of the illumination Quark's field flattening fits (quark_core::field_flatten),
# simplest first, with the words the window uses. 'auto' lets the picture choose: the simplest
# shape that flattens it as well as the best of them.
FLAT_MODELS = (
    ('auto', 'Automatic (the picture chooses)'),
    ('tilt', 'Even tilt (one side brighter)'),
    ('curve', 'Curve: lens vignetting'),
    ('rings', 'Circular: lens / meniscus rings'),
    ('free', 'Free form (patch by patch)'),
    ('free_fine', 'Free form, fine (thin specimen)'),
    ('adaptive', 'Any shape (background surface)'),
)
FLAT_LABELS = dict(FLAT_MODELS)
MAX_STRENGTH = 2.0

# A camera picture whose mean is below this many counts has too little light for its
# illumination to be measured from it: what would be found is noise and rounding (and,
# divided out, would draw a shape that is not there).
MIN_MEAN_COUNTS = 10.0


def too_dark(image) -> str:
    """Why a camera picture (whole numbers) is too dark to measure its illumination from, or
    '' when it is not. Pictures of floating-point numbers are not judged."""
    a = np.asarray(image)
    if a.dtype.kind not in 'ui' or a.size == 0:
        return ''
    m = float(a.mean())
    if m >= MIN_MEAN_COUNTS:
        return ''
    return (f'too dark to measure its illumination from (mean {m:.1f}, at least '
            f'{MIN_MEAN_COUNTS:.0f} needed: more light, exposure or gain)')


# Larger pictures (a stitched one) are measured on a copy reduced to this many pixels a side
# (Quark fits the illumination on a grid of a few hundred points a side in any case) and
# corrected a strip of rows at a time: only the picture and its corrected copy are in memory.
MEASURE_SIDE = 4096
_STRIP_SAMPLES = 1 << 22


def range_top(image) -> float | None:
    """The top of the range a picture's samples can reach: 255 for 8-bit; for 16-bit 4095 when
    no sample is above it (12-bit samples, as the camera gives them), else 65535; the type's own
    top for other whole numbers; None for floating point (no top)."""
    a = np.asarray(image)
    if a.dtype == np.uint8:
        return 255.0
    if a.dtype == np.uint16:
        return 4095.0 if a.size and int(a.max()) <= 4095 else 65535.0
    if a.dtype.kind in 'ui':
        return float(np.iinfo(a.dtype).max)
    return None


def _strength(strength) -> float:
    """``strength`` as a number from 0 to ``MAX_STRENGTH`` (NaN and the like refused)."""
    try:
        s = float(strength)
    except (TypeError, ValueError):
        s = float('nan')
    if not math.isfinite(s):
        raise ValueError(f'the strength is a number from 0 to {MAX_STRENGTH:g}, not {strength!r}')
    return min(max(s, 0.0), MAX_STRENGTH)


def _quark(fn, *args, **kwargs):
    """A call into the compiled module. A Rust panic reaches Python as pyo3's PanicException,
    a BaseException that ``except Exception`` lets through (it would end the calling thread,
    a protocol run's among them): it is made a RuntimeError."""
    try:
        return fn(*args, **kwargs)
    except Exception:
        raise
    except BaseException as e:
        if isinstance(e, (KeyboardInterrupt, SystemExit, GeneratorExit)):
            raise
        raise RuntimeError(f'Quark failed ({type(e).__name__}: {e})') from e


def _model_arg(model):
    if model is not None and not isinstance(model, str):
        raise ValueError(f'no illumination shape {model!r}: one of {", ".join(FLAT_LABELS)}')
    model = (model or 'auto').strip().lower()
    if model not in FLAT_LABELS:
        raise ValueError(f'no illumination shape {model!r}: one of {", ".join(FLAT_LABELS)}')
    return None if model == 'auto' else model


def _planes(image: np.ndarray):
    """The 2-D planes of a picture, how to put them back and what it is: a grey picture is one
    plane ('grey'); a colour picture (height, width, 3 or 4) one plane per colour ('colour'); a
    stack (n, height, width) one plane per page ('stack')."""
    if image.ndim == 2:
        return [image], lambda planes: planes[0], 'grey'
    if image.ndim == 3 and image.shape[2] in (3, 4) and image.shape[0] > 8:
        return ([image[:, :, c] for c in range(image.shape[2])],
                lambda planes: np.stack(planes, axis=2), 'colour')
    if image.ndim >= 3:
        shape = image.shape
        flat = image.reshape((-1,) + shape[-2:])
        return list(flat), lambda planes: np.stack(planes).reshape(shape), 'stack'
    raise ValueError(f'a picture of shape {image.shape} has no planes to flatten')


def _measuring_copy(plane: np.ndarray):
    """A 2-D plane as Quark measures it: uint16, at most ``MEASURE_SIDE`` pixels a side. An 8-bit
    picture is lifted to the 12-bit range (Quark's range guess is then the picture's own);
    floating point and other types are scaled so that their bright end sits at about 3000.
    Returns the copy and its size (width, height)."""
    import cv2
    h, w = plane.shape
    k = max(h, w) / MEASURE_SIDE
    size = ((max(int(round(w / k)), min(64, w)), max(int(round(h / k)), min(64, h)))
            if k > 1 else (w, h))
    if plane.dtype in (np.uint8, np.uint16):
        m = plane if size == (w, h) else cv2.resize(plane, size, interpolation=cv2.INTER_AREA)
        if m.dtype == np.uint8:
            m = np.rint(m.astype(np.float32) * np.float32(4095.0 / 255.0))
        return np.ascontiguousarray(m, dtype='<u2'), size
    if plane.dtype.kind not in 'uif':
        raise ValueError(f'a picture of {plane.dtype} cannot be flattened')
    a = plane.astype(np.float32)
    a[~np.isfinite(a)] = 0.0
    if a.size and float(a.min()) < 0:
        raise ValueError('the picture has negative values: no illumination can be divided out '
                         'of it')
    if size != (w, h):
        a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    ref = float(np.percentile(a, 99.9)) if a.size else 0.0
    if not ref > 0:
        raise ValueError('the picture is black')
    return (np.ascontiguousarray(np.clip(np.rint(a * np.float32(3000.0 / ref)), 0, 65535),
                                 dtype='<u2'), size)


def _illumination(plane: np.ndarray, asked, strength: float):
    """Quark's correction of one 2-D plane: ``(factor, info)``, ``factor`` the float32 map every
    sample is multiplied by, at the measured size (``info['measured_on']`` when that is a
    reduced copy), WITHOUT the scale Quark adds to keep the result in range
    (``info['quark_scale']``)."""
    mod = _need()
    if not hasattr(mod, 'field_illumination'):
        raise QuarkUnavailable('the Quark module here is older than this tool: pull the latest '
                               'version (or rebuild it with tools\\build_quark_tiles.ps1)')
    m, (mw, mh) = _measuring_copy(plane)
    raw, info = _quark(mod.field_illumination, m.tobytes(), mw, mh, model=asked,
                       strength=strength)
    info = json.loads(info)
    scale = float(info.get('scale_to_stay_in_range') or 1.0)
    if not (math.isfinite(scale) and scale > 0):
        scale = 1.0
    factor = np.frombuffer(raw, dtype='<f4').reshape(mh, mw) / np.float32(scale)
    if not np.isfinite(factor).all() or float(factor.min()) <= 0:
        raise RuntimeError('Quark gave a correction that is not a positive number everywhere')
    info['quark_scale'] = scale
    if (mw, mh) != (plane.shape[1], plane.shape[0]):
        info['measured_on'] = [mw, mh]
    return factor, info


def _factor_rows(factor: np.ndarray, shape: tuple, r0: int, r1: int) -> np.ndarray:
    """Rows ``r0``..``r1`` of ``factor`` stretched to ``shape`` (bilinear between the centres
    of its samples, the edges held, as ``cv2.resize``), without making the whole of it."""
    fh, fw = factor.shape
    h, w = shape
    sx = np.clip((np.arange(w) + 0.5) * (fw / w) - 0.5, 0, fw - 1)
    x0 = np.floor(sx).astype(np.intp)
    x1 = np.minimum(x0 + 1, fw - 1)
    ax = (sx - x0).astype(np.float32)
    sy = np.clip((np.arange(r0, r1) + 0.5) * (fh / h) - 0.5, 0, fh - 1)
    y0 = np.floor(sy).astype(np.intp)
    y1 = np.minimum(y0 + 1, fh - 1)
    ay = (sy - y0).astype(np.float32)[:, None]
    lo, hi = int(y0.min()), int(y1.max()) + 1
    band = factor[lo:hi]
    across = band[:, x0] * (1 - ax) + band[:, x1] * ax
    return across[y0 - lo] * (1 - ay) + across[y1 - lo] * ay


def apply_correction(image: np.ndarray, factor: np.ndarray, top: float | None = None):
    """A 2-D picture multiplied by a correction ``factor`` (of its size, or smaller and then
    stretched to it), in the picture's own type: whole numbers rounded and clipped at ``top``
    (default ``range_top``: 255, 4095 for 12-bit samples, 65535). Returns ``(corrected, number
    of samples clipped at the top)``. Done a strip of rows at a time."""
    image = np.asarray(image)
    if image.ndim != 2 or factor.ndim != 2:
        raise ValueError('a correction is applied to one grey picture (2-D)')
    h, w = image.shape
    whole = factor.shape == (h, w)
    if not whole and (factor.shape[0] > h or factor.shape[1] > w):
        raise ValueError(f'a correction of shape {factor.shape} for a picture of {image.shape}')
    if image.dtype.kind == 'f':
        top = None
    elif top is None:
        top = range_top(image)
    work = np.float64 if image.dtype.itemsize > 2 else np.float32
    out = np.empty_like(image)
    clipped = 0
    rows = max(1, min(h, _STRIP_SAMPLES // max(w, 1)))
    for r0 in range(0, h, rows):
        r1 = min(h, r0 + rows)
        f = factor[r0:r1] if whole else _factor_rows(factor, (h, w), r0, r1)
        prod = image[r0:r1].astype(work) * f
        if top is not None:
            over = prod > top
            n = int(np.count_nonzero(over))
            if n:
                clipped += n
                prod[over] = top
            np.rint(prod, out=prod)
        out[r0:r1] = prod
    return out, clipped


def _corrected(plane, factor, info, scale, top, fit):
    """One plane corrected (``factor`` times ``scale``), with what was done in ``info``."""
    t = None if plane.dtype.kind == 'f' else (range_top(plane) if top is None else float(top))
    if t is None or not fit:
        scale = 1.0
    out, clipped = apply_correction(plane, factor * np.float32(scale) if scale != 1.0 else factor,
                                    t)
    info = dict(info)
    info.update({'scale_to_stay_in_range': float(scale), 'range_fit': bool(fit and t),
                 'top': t, 'clipped_samples': clipped})
    return out, info


def flatten_field(image: np.ndarray, model: str | None = None, strength: float = 1.0,
                  fit_range: bool = True, top: float | None = None):
    """A picture with its own illumination divided out, measured from the picture alone
    (Quark's field flattening): the bright spot and rings a meniscus puts in a
    low-magnification field, a lamp's hot spot, lens vignetting, the well wall's shadow.

    Any picture: one field or a stitched one, grey (2-D: whole numbers or floating point, not
    negative), colour (each colour measured separately) or a stack (each page separately).
    ``model``: the shape of the illumination, one of ``FLAT_MODELS`` ('auto' or None: the
    picture's choice; 'curve' for lens vignetting; 'rings' for circular shading about a bright
    spot); a shape that cannot be fitted to the picture gives way to the picture's choice
    (``info['model']`` is the one used). ``strength``: how much of it is divided out, 0..2 (1:
    all of it; above 1 the dim edge may be brightened further).

    ``fit_range``: where the correction would brighten samples past the top of the picture's
    range (``top``, default ``range_top``), the whole picture is scaled down to keep them, as
    Quark does for one picture on its own (``info['scale_to_stay_in_range']``; a colour
    picture's colours by one scale). False, and always for a stack: never scaled, so that
    pictures stay comparable with each other (the frames of a run, the fields of a folder, the
    planes of a stack); samples past the top are clipped there and counted
    (``info['clipped_samples']``). Floating-point pictures are never scaled or clipped.

    Returns ``(corrected, info)``; ``info`` (of the first plane, with ``planes`` for all of
    them) has the shape used and the spread of brightness before and after
    (``spread_before`` / ``spread_after``). It divides: for transmitted light, and for
    fluorescence whose background carries the illumination. A plane too dark to measure
    (``too_dark``) is left as it is (its info has ``error``); a picture with no plane light
    enough raises ``ValueError``."""
    _need()
    asked = _model_arg(model)
    strength = _strength(strength)
    planes, join, kind = _planes(np.asarray(image))
    dark = [too_dark(plane) for plane in planes]
    if all(dark):
        raise ValueError(f'the picture is {dark[0]}')
    fit = bool(fit_range) and kind != 'stack'
    if kind == 'colour':
        # Measured first, then one scale for all colours (the colour balance is kept).
        found = [(None, {'error': why}) if why else _illumination(plane, asked, strength)
                 for plane, why in zip(planes, dark)]
        common = min(i['quark_scale'] for f, i in found if f is not None)
        results = [(plane, i) if f is None else _corrected(plane, f, i, common, top, fit)
                   for plane, (f, i) in zip(planes, found)]
    else:
        results = []
        for plane, why in zip(planes, dark):
            if why:
                results.append((plane, {'error': why}))
                continue
            f, i = _illumination(plane, asked, strength)
            results.append(_corrected(plane, f, i, i['quark_scale'], top, fit))
    infos = [i for _, i in results]
    info = dict(next(i for i in infos if 'error' not in i))
    if len(infos) > 1:
        info['planes'] = infos
        info['clipped_samples'] = sum(int(i.get('clipped_samples', 0)) for i in infos)
        info['left_as_taken'] = sum(1 for i in infos if 'error' in i)
    return join([p for p, _ in results]), info


def field_illumination(image: np.ndarray, model: str | None = None, strength: float = 1.0):
    """The correction ``flatten_field`` makes to a 2-D picture, without making it:
    ``(factor, info)``, ``factor`` a float32 map of the picture's size that every sample is
    multiplied by (``apply_correction``, or ``apply_factor`` for the live view). It is the
    correction alone, never scaled to stay in range (``info['quark_scale']`` is the scale Quark
    would add for this picture), so that, kept, it corrects later pictures taken with the same
    light the same way (the live view, the other planes of a z-stack); LumaViewPro stores
    ``1 / factor`` as a colour's shading reference."""
    _need()
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError('the illumination is measured from one grey picture (2-D)')
    why = too_dark(image)
    if why:
        raise ValueError(f'the picture is {why}')
    factor, info = _illumination(image, _model_arg(model), _strength(strength))
    if factor.shape != image.shape:
        factor = _factor_rows(factor, image.shape, 0, image.shape[0])
    info.update({'scale_to_stay_in_range': 1.0, 'range_fit': False})
    return np.ascontiguousarray(factor, dtype=np.float32), info


def apply_factor(image: np.ndarray, factor: np.ndarray, top: float | None = None) -> np.ndarray:
    """A 2-D picture multiplied by a kept ``factor`` (from ``field_illumination``), rounded and
    clipped in the picture's own data type, and at ``top`` when given (4095 for 12-bit
    samples). With OpenCV about 10 ms for a 3840 x 2160 frame (a quarter of the time numpy
    takes), so the live view can do it every frame."""
    if image.shape != factor.shape:
        raise ValueError(f'a factor of shape {factor.shape} for a picture of {image.shape}')
    out = None
    if image.dtype in (np.uint8, np.uint16):
        try:
            import cv2
            out = cv2.multiply(image, np.asarray(factor, dtype=np.float32),
                               dtype=cv2.CV_8U if image.dtype == np.uint8 else cv2.CV_16U)
        except ImportError:
            pass
    if out is None:
        out = image.astype(np.float32) * factor
        if image.dtype.kind not in 'ui':
            return out.astype(image.dtype)
        info = np.iinfo(image.dtype)
        out = np.clip(np.rint(out), max(info.min, 0), info.max).astype(image.dtype)
    if top is not None and image.dtype.kind in 'ui' and top < np.iinfo(image.dtype).max:
        np.minimum(out, out.dtype.type(top), out=out)
    return out


def describe_flatten(info: dict) -> str:
    """The result of a field flattening in words."""
    if 'error' in info:
        return f"not flattened ({info['error']})"
    model = info.get('model')
    shape = FLAT_LABELS.get(model, info.get('model_label', 'flattened'))
    asked = info.get('model_asked_for')
    if asked == 'auto':
        shape += ' (chosen automatically)'
    elif asked in FLAT_LABELS and asked != model:
        shape += f' ({FLAT_LABELS[asked]} could not be fitted to this picture)'
    if float(info.get('strength', 1.0)) != 1.0:
        shape += f", strength {100 * float(info['strength']):.0f} %"
    text = (f"{shape}. Brightness spread "
            f"{100 * float(info.get('spread_before', 0)):.0f} % -> "
            f"{100 * float(info.get('spread_after', 0)):.1f} %")
    limited = float(info.get('share_too_dim_to_correct_fully', 0.0))
    if limited > 0.005:
        text += f'; {100 * limited:.0f} % of the field too dim to correct fully'
    scale = float(info.get('scale_to_stay_in_range', 1.0))
    if scale < 0.9995:
        text += f'; scaled to {100 * scale:.0f} % to stay in range'
    clipped = int(info.get('clipped_samples', 0) or 0)
    if clipped:
        text += f'; {clipped} samples clipped at the top of the range'
    if int(info.get('planes_flattened', 0) or 0) > 1:
        text += f"; {info['planes_flattened']} planes flattened (the first described)"
    if info.get('left_as_taken'):
        text += f"; {info['left_as_taken']} planes too dark, left as they were"
    return text


# Fields are reduced to at most this many pixels a side before the BaSiC estimate (the flat
# field is smooth; the estimate holds every field in memory).
BASIC_SIDE = 512


def shading_from_fields(frames: list[np.ndarray], darkfield: bool = False,
                        max_frames: int = 64):
    """The illumination many fields share, BaSiC-style (Quark's robust shading correction):
    ``(flat, dark, info)`` at the fields' size, ``flat`` with mean 1 and ``dark`` in the fields'
    units (zero unless ``darkfield``), so that ``true = (stored - dark) / flat``. ``frames``: 2-D
    pictures of one size, different scenes through the same optics (2 at least; a few dozen is
    plenty). Measured on copies reduced to ``BASIC_SIDE`` pixels a side.

    The dark field is estimated together with the flat field, from the same fields: it is not a
    measurement of the camera's dark level (with fields that are all about as bright, part of
    the illumination goes into it), and it is in the units of these fields alone. Use it, if at
    all, only for the very fields it was measured from; the flat field measured without it
    (``darkfield`` False) holds at any exposure, light, gain, binning and bit depth."""
    import cv2
    mod = _need()
    if not hasattr(mod, 'shading_from_fields'):
        raise QuarkUnavailable('the Quark module here is older than this tool: pull the latest '
                               'version (or rebuild it with tools\\build_quark_tiles.ps1)')
    frames = [np.asarray(f) for f in frames if f is not None]
    if len(frames) < 2:
        raise ValueError('the shading of many fields needs at least 2 of them')
    h, w = frames[0].shape[:2]
    if any(f.shape[:2] != (h, w) or f.ndim != 2 for f in frames):
        raise ValueError('the fields must be grey pictures of one size')
    if len(frames) > max_frames:
        step = len(frames) / max_frames
        frames = [frames[int(k * step)] for k in range(max_frames)]
    k = max(h, w) / BASIC_SIDE
    sw, sh = (max(int(round(w / k)), 8), max(int(round(h / k)), 8)) if k > 1 else (w, h)
    small = [cv2.resize(f.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
             if (sw, sh) != (w, h) else f for f in frames]
    small = [np.ascontiguousarray(np.clip(np.rint(np.asarray(s, dtype=np.float32)), 0, 65535),
                                  dtype='<u2') for s in small]
    raw_flat, raw_dark, info = _quark(
        mod.shading_from_fields, [s.tobytes() for s in small], sw, sh,
        darkfield=bool(darkfield), max_frames=max_frames)
    flat = np.frombuffer(raw_flat, dtype='<f4').reshape(sh, sw)
    dark = np.frombuffer(raw_dark, dtype='<f4').reshape(sh, sw)
    if (sw, sh) != (w, h):
        flat = cv2.resize(flat, (w, h), interpolation=cv2.INTER_LINEAR)
        dark = cv2.resize(dark, (w, h), interpolation=cv2.INTER_LINEAR)
    if not np.isfinite(flat).all() or float(flat.min()) <= 0:
        raise RuntimeError('Quark gave a flat field that is not a positive number everywhere')
    info = json.loads(info)
    info['measured_at'] = [sw, sh]
    return flat.astype(np.float32), dark.astype(np.float32), info


def describe_basic(info: dict) -> str:
    if 'error' in info:
        return f"not measured ({info['error']})"
    text = (f"BaSiC flat field (Quark) from {info.get('fields_used')} images: flat "
            f"{float(info.get('flat_min', 1)):.2f} to {float(info.get('flat_max', 1)):.2f}")
    if info.get('darkfield'):
        text += f", dark field about {float(info.get('dark_mean', 0)):.1f} counts"
    left = int(info.get('left_out', 0) or 0)
    if left:
        text += f' ({left} images of another size or type left out)'
    return text


def _run_files(folder: str) -> list[str]:
    """This app's OME-TIFF files (one per position, well or run) and Zarr stores in a folder
    and its sub-folders (not in ``OUTPUT_DIRS``)."""
    found = []
    for root, dirs, files in _walk(folder):
        stores = [d for d in dirs if d.lower().endswith('.zarr')]
        found += [os.path.join(root, d) for d in stores]
        dirs[:] = [d for d in dirs if d not in stores]
        found += [os.path.join(root, n) for n in files
                  if n.lower().endswith(('.ome.tif', '.ome.tiff'))]
    return found


def _run_docs(folder: str) -> list[tuple[str, dict]]:
    """The index (``well_file.read_index``: colours, planes, reduced copies) of every one of
    this app's files in a folder that has one."""
    import well_file
    docs = []
    for path in _run_files(folder):
        try:
            docs.append((path, well_file.read_index(path)))
        except Exception:
            continue
    return docs


def _fields_of(folder: str, channel: str, docs: list[tuple[str, dict]]) -> list:
    """Where the fields of ``channel`` are in a folder: its single-page tiles named by colour,
    and in this app's position, well and run files (``docs``) the middle z plane of every
    position and timepoint. Each as ``(((height, width), dtype), source)``."""
    import tifffile
    found = []
    for path in _tile_files(folder, channel):
        try:
            with tifffile.TiffFile(path) as tf:
                if len(tf.pages) != 1:
                    continue
                shape, dtype = tuple(tf.pages[0].shape), np.dtype(tf.pages[0].dtype)
        except Exception:
            continue
        if len(shape) == 2 and dtype in (np.uint8, np.uint16):
            found.append(((shape, dtype.str), ('tile', path)))
    for path, doc in docs:
        try:
            c = list(doc['channels']).index(channel)
            shape = tuple(int(v) for v in doc['levels'][0])
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        dtype = np.dtype('u1' if doc.get('dtype') == 'uint8' else '<u2').str
        stacks: dict = {}
        for row in doc.get('planes', ()):
            if row[1] == c:
                stacks.setdefault((row[0], row[3]), []).append(row)
        for rows in stacks.values():
            rows.sort(key=lambda r: r[2])
            found.append(((shape, dtype), ('plane', path, doc, rows[len(rows) // 2])))
    return found


def _read_field(source, size: tuple) -> np.ndarray:
    """A field from ``_fields_of`` at ``size`` (width, height): from the smallest reduced copy
    the file keeps that is not smaller than that."""
    import cv2
    import tifffile
    if source[0] == 'tile':
        image = tifffile.imread(source[1])
    else:
        import well_file
        _, path, doc, row = source
        levels = doc['levels']
        # (An OME-TIFF's index row holds where each reduced copy is; a Zarr store has them all.)
        usable = len(levels) if os.path.isdir(path) else max(1, min(len(levels), len(row) - 4))
        level = 0
        for k in range(usable):
            lh, lw = levels[k]
            if lw >= size[0] and lh >= size[1]:
                level = k
        image = well_file.read_plane(path, doc, row, level)
    if (image.shape[1], image.shape[0]) != tuple(size):
        image = cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA)
    return image


def _folder_channels(folder: str, docs: list[tuple[str, dict]]) -> list[str]:
    """The colours a folder holds: those Quark's folder reader finds, and those of this app's
    files."""
    names = []
    try:
        names += list(scan(folder)['channels'])
    except Exception:
        pass
    for _path, doc in docs:
        names += list(doc.get('channels') or [])
    return list(dict.fromkeys(n for n in names if n and '.' not in n))


def basic_folder(folder: str, channels: list[str] | None = None, status_cb=None,
                 darkfield: bool = False, max_fields: int = 64) -> dict:
    """The BaSiC flat field of every colour of a folder, from its own images:
    ``{channel: (flat, dark, info)}`` (``flat`` None, with ``info['error']``, where it could not
    be measured; ``dark`` None unless ``darkfield``, see ``shading_from_fields``). Colours with
    no image in the folder are left out.

    The fields: single-page tiles named by colour (a tile scan's, a 'single' run's) and in this
    app's position, well and run files (OME-TIFF or Zarr) the middle z plane of every position
    and timepoint; only those of the size and type most of them have (``info['left_out']`` the
    others), at most ``max_fields`` evenly spread. ``flat`` is at the fields' size."""
    import cv2
    folder = os.fspath(folder)
    docs = _run_docs(folder)
    names = list(channels) if channels is not None else _folder_channels(folder, docs)
    out = {}
    for ch in names:
        found = _fields_of(folder, ch, docs)
        if not found:
            continue
        (shape, dtype), n = Counter(key for key, _ in found).most_common(1)[0]
        use = [src for key, src in found if key == (shape, dtype)]
        if len(use) > max_fields:
            step = len(use) / max_fields
            use = [use[int(k * step)] for k in range(max_fields)]
        h, w = shape
        k = max(h, w) / BASIC_SIDE
        size = (max(int(round(w / k)), 8), max(int(round(h / k)), 8)) if k > 1 else (w, h)
        if status_cb:
            status_cb(f'Measuring the shading of {ch} from {len(use)} images (BaSiC, Quark)...')
        try:
            flat, dark, info = shading_from_fields([_read_field(s, size) for s in use],
                                                   darkfield=darkfield, max_frames=max_fields)
            if flat.shape != (h, w):
                flat = cv2.resize(flat, (w, h), interpolation=cv2.INTER_LINEAR)
                dark = cv2.resize(dark, (w, h), interpolation=cv2.INTER_LINEAR)
            info.update({'field_px': [w, h], 'dtype': np.dtype(dtype).name,
                         'images_found': len(found), 'left_out': len(found) - n})
            out[ch] = (flat, dark if darkfield else None, info)
        except Exception as e:
            out[ch] = (None, None, {'error': str(e)})
    return out


_TRANSMITTED = re.compile(r'(?<![A-Za-z])(BF|PC|DF|DIC|Brightfield|Phase)(?![A-Za-z])', re.IGNORECASE)


def is_transmitted_name(name: str) -> bool:
    """Whether a file or channel name says transmitted light (BF, PC, DF, DIC, brightfield,
    phase) as a word of its own: "APC" and "PCNA" are not."""
    return bool(_TRANSMITTED.search(name.replace('_', ' ')))


def _names_colour(name: str, colours) -> bool:
    """Whether a file or channel name has one of ``colours`` in it as a word of its own."""
    text = name.replace('_', ' ')
    return any(re.search(rf'(?<![A-Za-z]){re.escape(c)}(?![A-Za-z])', text, re.IGNORECASE)
               for c in colours if c)


def _selector(all_channels: bool, colours):
    """What says whether a colour (by its channel's name, or the file's name) is flattened:
    everything, the colours named, or transmitted light."""
    if all_channels:
        return lambda name: True
    if colours:
        colours = list(colours)
        return lambda name: _names_colour(name, colours)
    return is_transmitted_name


def _ome_images(tf) -> list[dict]:
    """Per image of an OME-TIFF: its name, pixel sizes and the names of its colours."""
    import tifffile
    try:
        images = tifffile.xml2dict(tf.ome_metadata)['OME']['Image']
    except Exception:
        return []
    out = []
    for image in images if isinstance(images, list) else [images]:
        pixels = image.get('Pixels', {}) if isinstance(image, dict) else {}
        chans = pixels.get('Channel') or []
        chans = chans if isinstance(chans, list) else [chans]
        meta = {k: pixels[k] for k in ('PhysicalSizeX', 'PhysicalSizeXUnit', 'PhysicalSizeY',
                                       'PhysicalSizeYUnit', 'PhysicalSizeZ', 'PhysicalSizeZUnit')
                if k in pixels}
        if image.get('Name'):
            meta['Name'] = str(image['Name'])
        names = [str(c.get('Name', '')) if isinstance(c, dict) else '' for c in chans]
        out.append({'meta': meta, 'channels': names})
    return out


def _record_path(out_path: str) -> str:
    """Where the record of a flattened copy goes: ``<name>.flatten.json`` beside it."""
    stem = out_path
    for ext in ('.ome.tiff', '.ome.tif', '.tiff', '.tif'):
        if stem.lower().endswith(ext):
            stem = stem[:-len(ext)]
            break
    return stem + '.flatten.json'


def _same_place(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _flatten_tiff(src: str, target: str, select, model, strength: float,
                  fit_range: bool) -> dict | None:
    """``target``: a copy of the TIFF ``src`` with every plane of the chosen colours flattened
    (``flatten_field``, each plane measured from itself) and the other planes as they are.
    Every image of the file is copied, page by page (one plane in memory at a time), with its
    axes, pixel size and colour names. ``select(name)`` says whether a colour is flattened, by
    the names of the image's colours, or, where those do not say, by the file's name. A file
    of one plane is scaled to stay in range when ``fit_range``; one of several planes never is.
    Returns what was done, or None when no plane is of a chosen colour (nothing written)."""
    import tifffile
    if os.path.exists(src + '.index.json'):
        raise ValueError('the file was never finished: complete it first '
                         '(.venv\\Scripts\\python well_file.py <run folder> --finish)')
    with tifffile.TiffFile(src) as tf:
        series = list(tf.series)
        if not series:
            raise ValueError('no image in the file')
        ome = _ome_images(tf) if tf.is_ome else []
        by_name = select(os.path.basename(src))
        plans = []
        for k, s in enumerate(series):
            pages = list(s.pages)
            key = next((p for p in pages if p is not None), None)
            if key is None:
                raise ValueError('an image of the file has no pages')
            pshape = tuple(key.shape)
            lead = tuple(s.shape[:len(s.shape) - len(pshape)])
            if int(np.prod(lead)) != len(pages):
                raise ValueError(f'image {k + 1}: pages laid out in a way this cannot copy')
            names = ome[k]['channels'] if k < len(ome) else []
            cpos = s.axes[:len(lead)].find('C')
            if names and cpos >= 0 and len(names) == lead[cpos] and \
                    any(select(n) for n in names):
                chosen = [select(n) for n in names]
                wanted = [chosen[np.unravel_index(p, lead)[cpos]] for p in range(len(pages))]
            else:
                wanted = [by_name] * len(pages)
            plans.append((s, pages, pshape, wanted, ome[k] if k < len(ome) else {}))
        if not any(any(p[3]) for p in plans):
            return None
        fit = fit_range and len(plans) == 1 and len(plans[0][1]) == 1
        imagej = tf.is_imagej and not tf.is_ome and len(plans) == 1 and \
            re.fullmatch('T?Z?C?YXS?', series[0].axes) is not None and \
            series[0].dtype in (np.uint8, np.uint16, np.float32)
        ij = dict(tf.imagej_metadata or {}) if imagej else {}
        is_ome = target.lower().endswith(('.ome.tif', '.ome.tiff'))
        size = sum(int(np.prod(s.shape)) * s.dtype.itemsize for s in series)
        rec = {'images': len(plans), 'planes': 0, 'flattened': 0, 'copied_as_they_are': 0,
               'left_as_taken': [], 'missing': 0, 'clipped_samples': 0, 'models': {},
               'first': None}

        def planes_of(s, pages, pshape, wanted):
            for p, page in enumerate(pages):
                rec['planes'] += 1
                if page is None:
                    rec['missing'] += 1
                    yield np.zeros(pshape, s.dtype)
                    continue
                plane = page.asarray()
                if not wanted[p]:
                    rec['copied_as_they_are'] += 1
                    yield plane
                    continue
                try:
                    fixed, info = flatten_field(plane, model=model, strength=strength,
                                                fit_range=fit)
                except ValueError as e:         # too dark, negative values
                    rec['left_as_taken'].append(f'plane {rec["planes"]}: {e}')
                    yield plane
                    continue
                rec['flattened'] += 1
                rec['clipped_samples'] += int(info.get('clipped_samples', 0))
                rec['models'][info.get('model', '?')] = rec['models'].get(info.get('model', '?'), 0) + 1
                if rec['first'] is None:
                    rec['first'] = {k: v for k, v in info.items() if k != 'planes'}
                yield np.asarray(fixed, dtype=s.dtype)

        tmp = target + '.part'
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        try:
            with tifffile.TiffWriter(tmp, bigtiff=size > 2 ** 32 - 2 ** 27, ome=is_ome,
                                     imagej=imagej) as tw:
                for s, pages, pshape, wanted, about in plans:
                    page0 = next(p for p in pages if p is not None).keyframe
                    rgb = 'S' in s.axes[len(s.shape) - len(pshape):]
                    kw = {'photometric': 'rgb' if rgb else 'minisblack'}
                    if rgb:
                        kw['planarconfig'] = 'contig' if pshape[-1] in (3, 4) else 'separate'
                    md = {'axes': s.axes}
                    if is_ome:
                        md.update(about.get('meta', {}))
                        names = about.get('channels') or []
                        cpos = s.axes.find('C')
                        if names and cpos >= 0 and len(names) == s.shape[cpos]:
                            md['Channel'] = {'Name': names}
                    elif imagej:
                        md.update({k: ij[k] for k in ('spacing', 'unit', 'finterval') if k in ij})
                    kw['metadata'] = md
                    if 'XResolution' in page0.tags and 'YResolution' in page0.tags:
                        kw['resolution'] = page0.resolution
                        kw['resolutionunit'] = page0.resolutionunit
                    tw.write(planes_of(s, pages, pshape, wanted), shape=s.shape, dtype=s.dtype,
                             **kw)
            os.replace(tmp, target)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
    return rec


def _copy_record(rec: dict) -> dict:
    """What ``_flatten_tiff`` did, for a JSON record."""
    out = {k: v for k, v in rec.items() if k != 'first'}
    if rec.get('first'):
        out['first_plane'] = rec['first']
        out['summary'] = describe_flatten(rec['first'])
    return out


def flatten_file(path: str, out_path: str | None = None, model: str | None = None,
                 strength: float = 1.0) -> tuple[str, dict]:
    """A TIFF (one field, a stitched picture, a colour picture, a stack, an OME-TIFF of several
    images) with every plane flattened (``flatten_field``), written to
    ``<its folder>/field_flattened/<same name>`` (or ``out_path``; never over the original),
    with ``<name>.flatten.json`` beside it saying what was done. A picture of one plane is
    scaled to stay in range; the planes of a stack are not (they stay comparable). Returns
    ``(written path, info)``: the info of the first plane, with the counts of the whole file."""
    path = os.fspath(path)
    if out_path is None:
        out_path = os.path.join(os.path.dirname(os.path.abspath(path)), FLATTEN_OUT,
                                os.path.basename(path))
    if _same_place(out_path, path):
        raise ValueError('the flattened copy would replace the original: choose another place')
    strength = _strength(strength)
    rec = _flatten_tiff(path, out_path, lambda name: True, model, strength, fit_range=True)
    if rec is None or not rec['first']:
        why = '; '.join(rec['left_as_taken'][:1]) if rec else ''
        if rec is not None:
            try:
                os.remove(out_path)
            except OSError:
                pass
        raise ValueError(f'nothing in it could be flattened{": " + why if why else ""}')
    record = {'format': 'lvp-flatten-2', 'source': os.path.abspath(path), 'written': out_path,
              'model_asked_for': model or 'auto', 'strength': strength}
    record.update(_copy_record(rec))
    with open(_record_path(out_path), 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=1)
    info = dict(rec['first'])
    info['clipped_samples'] = rec['clipped_samples']
    info['planes_flattened'] = rec['flattened']
    if rec['left_as_taken']:
        info['left_as_taken'] = len(rec['left_as_taken'])
    return out_path, info


def flatten_folder(folder: str, out_dir: str | None = None, all_channels: bool = False,
                   status_cb=None, model: str | None = None, strength: float = 1.0,
                   colours: list[str] | None = None) -> dict:
    """Write a copy of every image of a folder (and its sub-folders) of the colours chosen, with
    their own illumination divided out (``flatten_field``, each plane from itself, never scaled:
    the fields stay comparable), to ``<folder>/field_flattened``: same names and sub-folders,
    with the JSON and CSV files that describe them, and ``flatten.json`` saying what was done to
    each. The originals are never changed. Which colours: all (``all_channels``), those named in
    ``colours`` (by the colour names an OME-TIFF gives its planes, or else the file's name), or
    else transmitted light (BF, PC, DF... in the names). Files with several colours (this app's
    position and well files) are copied whole, the other colours as they are."""
    folder = os.fspath(folder)
    out_dir = out_dir or os.path.join(folder, FLATTEN_OUT)
    if _same_place(out_dir, folder):
        raise ValueError('the flattened copies would replace the originals: choose another '
                         'folder')
    strength = _strength(strength)
    select = _selector(all_channels, colours)
    record = {'format': 'lvp-flatten-2', 'source': folder, 'corrected': {}, 'skipped': [],
              'model_asked_for': model or 'auto', 'strength': strength,
              'colours': 'all' if all_channels else (list(colours) if colours else
                                                     'transmitted light'),
              'scaled_to_stay_in_range': False}
    out_abs = os.path.normcase(os.path.abspath(out_dir))
    files, dirs_with = [], set()
    for base, dirs, names in _walk(folder):
        dirs[:] = [d for d in dirs
                   if os.path.normcase(os.path.abspath(os.path.join(base, d))) != out_abs]
        files += [os.path.join(base, n) for n in names if n.lower().endswith(('.tif', '.tiff'))]
    os.makedirs(out_dir, exist_ok=True)
    for k, path in enumerate(files):
        rel = os.path.relpath(path, folder)
        if status_cb and k % 10 == 0:
            status_cb(f'Flattening fields: {k + 1} of {len(files)}')
        try:
            rec = _flatten_tiff(path, os.path.join(out_dir, rel), select, model, strength,
                                fit_range=False)
        except Exception as e:
            record['skipped'].append({'file': rel, 'why': str(e)})
            continue
        if rec is None:
            continue                    # not a colour chosen
        record['corrected'][rel] = _copy_record(rec)
        dirs_with.add(os.path.dirname(path))
    # What describes the images (a position's .json, experiment.json, tile_scan.json,
    # timelapse.json, a live experiment's colour .json and timeline.csv) goes with them.
    for d in sorted(dirs_with | {folder}):
        target = os.path.join(out_dir, os.path.relpath(d, folder))
        for name in os.listdir(d):
            low = name.lower()
            if not low.endswith(('.json', '.csv')) or low.endswith('.index.json') or \
                    low.endswith('.flatten.json') or low == 'flatten.json':
                continue
            if os.path.isfile(os.path.join(d, name)) and \
                    not os.path.exists(os.path.join(target, name)):
                os.makedirs(target, exist_ok=True)
                shutil.copyfile(os.path.join(d, name), os.path.join(target, name))
    with open(os.path.join(out_dir, 'flatten.json'), 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=1)
    record['out_dir'] = out_dir
    return record


def write_tile_scan_record(out_dir: str, positions, um_per_px: float,
                           channels: list[str], pattern: str = '',
                           shading_applied: bool = False) -> str:
    """The record that makes a tile-scan folder readable later (by Quark and by this module):
    each tile's stage position, the pixel size and the channels. Plain JSON; needs no Quark.
    ``positions``: ``[(tile index, x_um, y_um), ...]`` for the tiles that were captured."""
    record = {
        'format': 'lvp-tile-scan-1',
        'um_per_px': float(um_per_px),
        'channels': list(channels),
        'pattern': pattern,
        'shading_applied': bool(shading_applied),
        'positions': [{'index': int(i), 'x_um': float(x), 'y_um': float(y)}
                      for (i, x, y) in positions],
    }
    path = os.path.join(out_dir, TILE_SCAN_SIDECAR)
    tmp = path + '.part'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=1)
    os.replace(tmp, path)
    return path


def stitch_tile_scan(out_dir: str, channel_names: list[str], status_cb=None):
    """Stitch a finished tile scan with Quark: ``{channel: mosaic}`` (uint16, 2-D) and what
    was found (``{channel: info}``). Channels Quark could not do are left out, with the
    reason in ``info[channel]['error']``."""
    listed = scan(out_dir)
    mosaics, infos = {}, {}
    for ch in channel_names:
        if ch not in listed['channels']:
            continue
        if status_cb:
            status_cb(f'Stitching {ch} with shading correction (Quark)...')
        try:
            image, info = stitch_well(out_dir, 'scan', channels=[listed['channels'].index(ch)])
            mosaics[ch] = image[0]
            infos[ch] = info
        except Exception as e:      # this channel falls back to the plain stitch
            infos[ch] = {'error': str(e)}
    return mosaics, infos


def describe(info: dict) -> str:
    """One line for the status bar from a stitch's ``info``."""
    if 'error' in info:
        return f"Quark: {info['error']}"
    parts = []
    for s in info.get('shading', []):
        if s.get('corrected'):
            parts.append(f"{s['channel']}: shading measured from {s['fields_used']} of "
                         f"{s['fields_read']} tiles (gain {s['gain_min']:.2f} to {s['gain_max']:.2f})")
        else:
            parts.append(f"{s['channel']}: shading not corrected ({s.get('why', '')})")
    reg = (info.get('plate') or {}).get('registration') or {}
    if reg:
        parts.append('positions refined from the overlaps' if reg.get('applied')
                     else 'stage positions kept')
    if info.get('pixel_um'):
        parts.append(f"{info['pixel_um']:.4f} um/px ({info.get('pixel_source', '')})")
    return '; '.join(parts)


def _main(argv: list[str]) -> int:
    import argparse
    p = argparse.ArgumentParser(description='Stitch a LumaViewPro tile scan or plate folder with Quark.')
    p.add_argument('folder', help='a folder, or with --flatten one image file')
    p.add_argument('--well', action='append', help='well name (repeat for several; default all)')
    p.add_argument('--out', help='output folder (default <folder>/quark)')
    p.add_argument('--reduce', type=int, default=1, help='average NxN pixels (default 1)')
    p.add_argument('--no-shading', action='store_true')
    p.add_argument('--no-register', action='store_true')
    p.add_argument('--correct', action='store_true',
                   help='write shading-corrected tiles to <folder>/shading_corrected instead of stitching')
    p.add_argument('--flatten', action='store_true',
                   help='write each transmitted-light field with its own illumination (meniscus spot, '
                        'rings, lamp hot spot) divided out to <folder>/field_flattened (never '
                        'rescaled, samples past the top clipped and counted); given a file (any '
                        'TIFF, stitched or not), a copy of it in field_flattened beside it, or in '
                        'the --out folder')
    p.add_argument('--model', default='auto', choices=[k for k, _ in FLAT_MODELS],
                   help='shape of the illumination for --flatten (curve: lens vignetting; rings: '
                        'circular about the bright spot; default: the picture chooses)')
    p.add_argument('--strength', type=float, default=1.0,
                   help='how much of the illumination --flatten divides out, 0..2 (default 1)')
    p.add_argument('--all-channels', action='store_true',
                   help='--flatten every image of a folder, not only transmitted light')
    p.add_argument('--colour', action='append',
                   help='--flatten the images of this colour (BF, GREEN... by the colour names of '
                        'the files; repeat for several) instead of transmitted light')
    p.add_argument('--basic', action='store_true',
                   help="measure each channel's BaSiC flat field from the folder's images and "
                        'save it as <folder>/shading_basic_<channel>.npz')
    a = p.parse_args(argv)
    if not available():
        print(why_unavailable())
        return 2
    if a.flatten and os.path.isfile(a.folder):
        out = os.path.join(a.out, os.path.basename(a.folder)) if a.out else None
        path, info = flatten_file(a.folder, out, model=a.model, strength=a.strength)
        print(describe_flatten(info))
        print(path)
        return 0
    if a.basic:
        for ch, (flat, _dark, info) in basic_folder(a.folder, status_cb=print).items():
            print(f'{ch}: {describe_basic(info)}')
            if flat is not None:
                np.savez_compressed(os.path.join(a.folder, f'shading_basic_{ch}.npz'),
                                    flat=flat, info=json.dumps(info))
        return 0
    if a.flatten:
        record = flatten_folder(a.folder, a.out, all_channels=a.all_channels, status_cb=print,
                                model=a.model, strength=a.strength, colours=a.colour)
        print(f"{len(record['corrected'])} files flattened, {len(record['skipped'])} skipped")
        for skipped in record['skipped']:
            print(f"  {skipped['file']}: {skipped['why']}")
        print(record['out_dir'])
        return 0
    if a.correct:
        record = correct_folder(a.folder, a.out, status_cb=print)
        for ch, entry in record['channels'].items():
            print(f"{ch}: {entry['measured']}; {entry['corrected']} tiles corrected, {len(entry['skipped'])} skipped")
        print(record['out_dir'])
        return 0
    for path in export_folder(a.folder, a.out, a.well, status_cb=print, reduce=a.reduce,
                              shading=not a.no_shading, register=not a.no_register):
        print(path)
    return 0


if __name__ == '__main__':
    raise SystemExit(_main(sys.argv[1:]))
