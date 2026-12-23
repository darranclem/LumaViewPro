"""The data viewer's logic: what a folder holds, its images placed where the
stage was (one well stitched, or every well at its place on the plate),
display scaling and colour composites, and post-processing that writes NEW
files beside the data (never changing them). No Kivy in here: the window is
``data_viewer_ui.py``.

What ``open_folder`` recognises (CLAUDE.md, "Stitching and shading by Quark"
and "Protocol runs for a week"):

- protocol runs (``experiment.json``) saved as ``position`` files
  (``<well>/<well>_<site>_t0001.ome.tiff`` + ``.json``), as one file per well
  (``ome-tiff``, ``zarr``), as one file for the run (``run-ome-tiff``,
  ``run-zarr``), or as single-page TIFFs (``single``,
  ``B3_TA1_Z001_GREEN_t0001.tiff``, stage positions from ``experiment.json``);
- tile scans (``tile_scan.json`` with ``scan.ome.tiff`` / ``scan.zarr`` or the
  ``tile_NNNN_<colour>.tiff`` tiles; ``stitched_<colour>.tiff`` is listed as a
  product);
- START acquisitions (``acq_<time>/acquisition.ome.tiff``), fast time-lapses
  (``fast_<time>/<colour>.ome.tiff``), live experiments
  (``live_<time>/r001_p01_<name>/<colour>.ome.tiff``), live z-stacks (one
  file, or ``zstack_<colour>_<n>_<height>um.tiff``);
- any folder holding several of these (each becomes a "run" of its own).

Every well / position file is read through its index (``well_file.read_index``
/ ``read_plane``), so the reduced copies stored with every frame (halvings
down to 64 pixels a side) are used for overviews; images without them are
reduced here. Unfinished files (``.index.json`` beside them) are read too.

Coordinates: a tile's stage position is the middle of its field; stage +x is
image +x and stage +y image +y at the pixel size the run states (as
``multi_acquire.tile_origins`` lays tiles out without a calibration), or
``A`` (pixel shift per stage um, ``app._img_cal_matrix()``) when given.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass, field

import numpy as np

import well_file
import quark_stitch

try:
    import tifffile
except Exception:                                   # pragma: no cover
    tifffile = None
try:
    import cv2
except Exception:                                   # pragma: no cover
    cv2 = None

# The app's imaged colours (acquisition.CHANNELS) and their display tints
# (CHANNEL_LUTS in lumaviewpro.py).
CHANNELS = ('BF', 'PC', 'DF', 'BLUE', 'GREEN', 'RED')
TRANSMITTED = ('BF', 'PC', 'DF')
TINTS = {
    'BF': (1.0, 1.0, 1.0), 'PC': (1.0, 1.0, 1.0), 'DF': (1.0, 1.0, 1.0),
    'BLUE': (0.0, 0.0, 1.0), 'GREEN': (0.0, 1.0, 0.0), 'RED': (1.0, 0.0, 0.0),
    'LONG': (1.0, 0.0, 1.0),
}

# What this module writes, below the folder that was opened.
STITCH_OUT = 'viewer_stitched'
SHADING_OUT = 'viewer_shading'
EXPORT_OUT = 'viewer_export'
SEAMLESS_OUT = 'stitched_seamless'
VIEWER_DIRS = frozenset({STITCH_OUT, SHADING_OUT, EXPORT_OUT, SEAMLESS_OUT})
# Never read as data: what was made from a folder's images.
SKIP_DIRS = frozenset(quark_stitch.OUTPUT_DIRS) | {'_processing_planes'} | VIEWER_DIRS
# Folders whose images are listed as products (stitched pictures to look at).
PRODUCT_DIRS = ('quark', 'stitched', STITCH_OUT, SEAMLESS_OUT)

# Files that mark the folder of one run / scan / recording.
_MARKERS = (('timeline.csv', 'live experiment'), ('experiment.json', 'protocol run'),
            ('tile_scan.json', 'tile scan'), ('timelapse.json', 'fast time-lapse'),
            ('acquisition.json', 'acquisition'))

# Pixels of one picture put together here, at most (two float32 arrays of
# this size are held while it is made).
VIEW_PIXELS = 4096 * 4096
FILE_PIXELS = 100e6
GAIN_SIDE = 1024            # tiles are read this size (or less) to measure shading

_WELL = re.compile(r'^[A-Za-z]{1,2}\d{1,2}$')
_POS_FILE = re.compile(r'^(?P<stem>.+)_t(?P<t>\d{4})(?:_(?P<again>\d+))?\.ome\.tiff?$', re.I)
_TILE_FILE = re.compile(r'^tile_(?P<n>\d+)_(?P<ch>[A-Za-z0-9-]+)\.tiff?$', re.I)
_TILE_SITE = re.compile(r'^(?:R\d+-)?T([A-Z]+)(\d+)$')
_IMAGE_EXT = ('.tif', '.tiff', '.png')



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

class Cancelled(RuntimeError):
    """The job was stopped."""


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled('stopped')


READ_THREADS = 8            # files read at a time (mostly waiting for the disk)
_POOL = None
_POOL_LOCK = threading.Lock()


def _many(fn, items, cancel=None) -> list:
    """``fn`` of every item, in order, several at a time: reading a well's
    tiles from a network drive is mostly waiting (measured 2026-12-14:
    35 ms a file, one after the other)."""
    items = list(items)

    def one(item):
        _check(cancel)
        return fn(item)
    if len(items) < 3 or READ_THREADS < 2:
        return [one(i) for i in items]
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            from concurrent.futures import ThreadPoolExecutor
            _POOL = ThreadPoolExecutor(max_workers=READ_THREADS,
                                       thread_name_prefix='data-viewer-read')
    return list(_POOL.map(one, items))


# ------------------------------------------------------------------ reading

def _reduce(img: np.ndarray, f: int) -> np.ndarray:
    """``img`` with each sample the mean of ``f x f`` (as the stored halvings)."""
    if f <= 1:
        return img
    if img.shape[0] // f < 1 or img.shape[1] // f < 1:
        return img
    if img.dtype in (np.uint8, np.uint16) and img.ndim == 2:
        return well_file.reduced(img, f)
    h, w = img.shape[0] // f, img.shape[1] // f
    a = img[:h * f, :w * f].astype(np.float32)
    a = a.reshape((h, f, w, f) + img.shape[2:]).mean(axis=(1, 3))
    return a.astype(img.dtype) if img.dtype.kind == 'f' else \
        np.clip(np.rint(a), 0, np.iinfo(img.dtype).max).astype(img.dtype)


def _read_tiff_2d(path: str) -> np.ndarray:
    """The first picture of a TIFF (a colour picture as it is)."""
    if tifffile is None:
        raise RuntimeError('reading TIFFs needs the tifffile package')
    with tifffile.TiffFile(path) as tf:
        img = tf.pages[0].asarray()
    while img.ndim > 3 or (img.ndim == 3 and img.shape[-1] not in (3, 4)):
        img = img[0]
    return img


def _tiff_shape(path: str) -> tuple[tuple[int, int], str]:
    with tifffile.TiffFile(path) as tf:
        page = tf.pages[0]
        return (int(page.shape[0]), int(page.shape[1])), str(page.dtype)


def _grey(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return img[..., :3].mean(axis=-1).astype(img.dtype)
    return img


def read_product(path: str, level: int = 0) -> np.ndarray:
    """A picture file (a stitched product, a PNG) at 1 / 2**level."""
    if path.lower().endswith('.png'):
        if cv2 is None:
            raise RuntimeError('reading PNGs needs OpenCV')
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f'{path}: not a picture')
        if img.ndim == 3:
            img = img[..., 2::-1] if img.shape[2] >= 3 else img
    else:
        img = _read_tiff_2d(path)
    return _reduce(img, 2 ** int(level))


class _IndexFile:
    """A well / run / position file, its index read when first needed."""

    def __init__(self, path: str, doc: dict | None = None):
        self.path = path
        self._doc = doc
        self._rows: dict | None = None
        self._keys: dict = {}
        self._lock = threading.Lock()

    def doc(self) -> dict:
        with self._lock:
            if self._doc is None:
                self._doc = well_file.read_index(self.path)
            if self._rows is None:
                d = self._doc
                rows = {}
                for row in d['planes']:
                    rows[(row[0], row[3], d['channels'][row[1]], row[2])] = row
                self._rows = rows
                self._keys = {(e.get('well') or '', e['tile']): i
                              for i, e in enumerate(d['images'])}
            return self._doc

    def image_index(self, key) -> int | None:
        doc = self.doc()
        if key is None:
            return 0 if doc['images'] else None
        return self._keys.get(key)

    def read(self, key, t: int, colour: str, z: int, level: int):
        doc = self.doc()
        image = self.image_index(key)
        if image is None:
            return None
        row = self._rows.get((image, int(t), colour, int(z)))
        if row is None:
            return None
        stored = len(doc['levels'])
        if level < stored:
            return well_file.read_plane(self.path, doc, row, level)
        base = well_file.read_plane(self.path, doc, row, stored - 1)
        return _reduce(base, 2 ** (level - stored + 1))


class _TiffSet:
    """Single-page TIFFs of one position: ``{(t, colour, z): path}``."""

    def __init__(self):
        self.paths: dict[tuple, str] = {}

    def read(self, key, t: int, colour: str, z: int, level: int):
        path = self.paths.get((int(t), colour, int(z)))
        if path is None:
            return None
        return _reduce(_grey(_read_tiff_2d(path)), 2 ** int(level))


# ---------------------------------------------------------------- catalogue

@dataclass
class Position:
    """One field (a tile, a site, a recording) and every plane of it."""
    group: str
    site: str
    x_um: float | None = None
    y_um: float | None = None
    um_per_px: float = 0.0
    shape: tuple = (0, 0)               # rows, columns of the full frame
    dtype: str = 'uint16'
    xy_known: bool = True
    colours: list = field(default_factory=list)
    zcount: dict = field(default_factory=dict)      # colour -> planes
    parts: dict = field(default_factory=dict)       # t -> [(source, key, t in it)]

    @property
    def timepoints(self) -> list[int]:
        return sorted(self.parts)

    @property
    def n_levels(self) -> int:
        return len(well_file.level_shapes(self.shape)) if self.shape[0] else 1

    @property
    def um(self) -> float:
        """Micrometres per pixel (1 when the files do not say)."""
        return self.um_per_px if self.um_per_px > 0 else 1.0

    def level_shape(self, level: int) -> tuple[int, int]:
        f = 2 ** int(level)
        return max(self.shape[0] // f, 1), max(self.shape[1] // f, 1)

    def n_z(self, colour: str | None = None) -> int:
        if colour is not None:
            return int(self.zcount.get(colour, 1))
        return max(self.zcount.values(), default=1)

    def has(self, colour: str, t: int) -> bool:
        return colour in self.colours and int(t) in self.parts

    def add(self, t: int, source, key, t_in: int, first: bool = False) -> None:
        lst = self.parts.setdefault(int(t), [])
        entry = (source, key, int(t_in))
        if entry in lst:
            return
        if first:
            lst.insert(0, entry)
        else:
            lst.append(entry)

    def note(self, colour: str, z_planes: int) -> None:
        if colour not in self.colours:
            self.colours.append(colour)
        self.zcount[colour] = max(int(self.zcount.get(colour, 0)), int(z_planes))

    def read(self, colour: str, t: int = 0, z: int | None = None, level: int = 0):
        """One plane (None when there is none). ``z`` None: the middle plane;
        a colour with fewer planes gives its nearest."""
        n = self.n_z(colour)
        z = n // 2 if z is None else min(max(int(z), 0), n - 1)
        for source, key, t_in in self.parts.get(int(t), ()):
            try:
                img = source.read(key, t_in, colour, z, int(level))
            except (OSError, ValueError, KeyError, IndexError):
                img = None
            if img is not None:
                return img
        return None


@dataclass
class Group:
    """A well (or what is in no well: a dish, a scan, a recording)."""
    key: str
    name: str
    run: str = ''
    well: str = ''
    positions: dict = field(default_factory=dict)   # site -> Position

    @property
    def is_well(self) -> bool:
        return bool(self.well)


@dataclass
class Run:
    label: str
    path: str
    kind: str = 'folder'
    info: dict = field(default_factory=dict)
    labware: object = None
    um_per_px: float = 0.0
    formats: set = field(default_factory=set)


@dataclass
class Catalogue:
    root: str                       # the folder opened (or the file's folder)
    groups: dict = field(default_factory=dict)      # key -> Group
    runs: dict = field(default_factory=dict)        # label -> Run
    products: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    _gains: dict = field(default_factory=dict, repr=False)

    @property
    def colours(self) -> list[str]:
        seen = []
        for g in self.groups.values():
            for p in g.positions.values():
                for c in p.colours:
                    if c not in seen:
                        seen.append(c)
        known = [c for c in CHANNELS if c in seen]
        return known + [c for c in seen if c not in known]

    @property
    def timepoints(self) -> list[int]:
        return sorted({t for g in self.groups.values() for p in g.positions.values()
                       for t in p.parts})

    @property
    def max_z(self) -> int:
        return max((p.n_z() for g in self.groups.values() for p in g.positions.values()),
                   default=1)

    @property
    def max_levels(self) -> int:
        return max((p.n_levels for g in self.groups.values() for p in g.positions.values()),
                   default=1)

    @property
    def wells(self) -> list[str]:
        return [k for k, g in self.groups.items() if g.is_well]

    @property
    def kinds(self) -> list[str]:
        return sorted({r.kind for r in self.runs.values()})

    def positions(self, groups=None, run: str | None = None) -> list[Position]:
        keys = self.groups.keys() if groups is None else groups
        out = []
        for k in keys:
            g = self.groups.get(k)
            if g is None or (run is not None and g.run != run):
                continue
            out.extend(g.positions.values())
        return out

    def position(self, group: str, site: str) -> Position:
        return self.groups[group].positions[site]

    def summary(self) -> str:
        n_pos = sum(len(g.positions) for g in self.groups.values())
        parts = [', '.join(self.kinds) or 'nothing recognised',
                 f'{len(self.wells)} wells' if self.wells else f'{len(self.groups)} groups',
                 f'{n_pos} positions', ', '.join(self.colours) or 'no colour']
        if len(self.timepoints) > 1:
            parts.append(f'{len(self.timepoints)} timepoints')
        if self.max_z > 1:
            parts.append(f'{self.max_z} z planes')
        fmts = sorted({f for r in self.runs.values() for f in r.formats})
        if fmts:
            parts.append('saved as ' + ', '.join(fmts))
        return '; '.join(parts)


def _natural(text: str):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)', str(text))]


def _well_place(name: str) -> tuple[int, int] | None:
    m = re.match(r'^([A-Za-z]{1,2})(\d{1,2})$', name or '')
    if not m:
        return None
    row = 0
    for ch in m.group(1).upper():
        row = row * 26 + (ord(ch) - 64)
    return row - 1, int(m.group(2)) - 1


def _load_json(path: str) -> dict:
    try:
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _labware_of(info: dict):
    try:
        import labware_defs
        if isinstance(info.get('labware_def'), dict):
            return labware_defs.labware_from_dict(info['labware_def'])
        name = info.get('labware_name')
        if name:
            return labware_defs.builtin_labware().get(name) or \
                labware_defs.load_custom_labware().get(name)
    except Exception:
        pass
    return None


class _Indexer:
    def __init__(self, top: str, status_cb=None, cancel=None):
        self.top = os.path.abspath(top)
        self.cat = Catalogue(root=self.top)
        self.status_cb = status_cb
        self.cancel = cancel
        self._run_of: dict[str, str] = {}
        self._first_seen: set = set()
        self.n_files = 0

    # --- runs and names

    def run_dir(self, folder: str) -> str:
        """The nearest folder (from ``folder`` up to the top) holding a run's
        record, else the top."""
        folder = os.path.abspath(folder)
        if folder in self._run_of:
            return self._run_of[folder]
        d = folder
        found = self.top
        while True:
            if any(os.path.exists(os.path.join(d, m)) for m, _k in _MARKERS):
                found = d
                break
            if d == self.top or len(d) <= len(self.top):
                break
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
        self._run_of[folder] = found
        return found

    def run(self, folder: str) -> Run:
        rd = self.run_dir(folder)
        label = '' if rd == self.top else os.path.relpath(rd, self.top).replace(os.sep, '/')
        r = self.cat.runs.get(label)
        if r is None:
            kind = 'folder'
            for marker, k in _MARKERS:
                if os.path.exists(os.path.join(rd, marker)):
                    kind = k
                    break
            info = _load_json(os.path.join(rd, 'experiment.json')) if kind in (
                'protocol run', 'live experiment') else {}
            um = 0.0
            if kind == 'protocol run':
                um = float((info.get('run') or {}).get('um_per_px') or 0.0)
            elif kind == 'tile scan':
                ts = _load_json(os.path.join(rd, quark_stitch.TILE_SCAN_SIDECAR))
                info = ts
                um = float(ts.get('um_per_px') or 0.0)
            elif kind == 'fast time-lapse':
                info = _load_json(os.path.join(rd, 'timelapse.json'))
            elif kind == 'acquisition':
                info = _load_json(os.path.join(rd, 'acquisition.json'))
            r = Run(label=label, path=rd, kind=kind, info=info,
                    labware=_labware_of(info), um_per_px=um)
            self.cat.runs[label] = r
        return r

    def label(self, folder: str, run: Run) -> str:
        """A folder's name within its run (the run's own name for its top)."""
        rel = os.path.relpath(os.path.abspath(folder), run.path)
        if rel in ('.', ''):
            return os.path.basename(run.path) or run.path
        return rel.replace(os.sep, '/')

    def group(self, run: Run, name: str, well: str = '') -> Group:
        key = f'{run.label}/{name}' if run.label else name
        g = self.cat.groups.get(key)
        if g is None:
            g = Group(key=key, name=name, run=run.label,
                      well=well if _WELL.match(well or '') else '')
            self.cat.groups[key] = g
        return g

    def position(self, g: Group, site: str) -> tuple[Position, bool]:
        p = g.positions.get(site)
        if p is None:
            p = Position(group=g.key, site=site)
            g.positions[site] = p
            return p, True
        return p, False

    # --- the walk

    def walk(self, only: str | None = None):
        if only is not None:
            self._file(os.path.dirname(only), os.path.basename(only))
            return
        for root, dirs, files in os.walk(self.top):
            _check(self.cancel)
            stores = [d for d in dirs if d.lower().endswith('.zarr')]
            for d in sorted(dirs):
                if d in PRODUCT_DIRS:
                    self._products(os.path.join(root, d))
            dirs[:] = sorted((d for d in dirs if d not in SKIP_DIRS and d not in stores
                              and not is_processed_dir(d)), key=_natural)
            for d in sorted(stores, key=_natural):
                self._well_file(root, d)
            for name in sorted(files, key=_natural):
                self._file(root, name)

    def _products(self, folder: str) -> None:
        try:
            names = sorted(os.listdir(folder), key=_natural)
        except OSError:
            return
        for n in names:
            if n.lower().endswith(_IMAGE_EXT):
                self.cat.products.append(os.path.join(folder, n))

    def _progress(self):
        self.n_files += 1
        if self.status_cb is not None and self.n_files % 200 == 0:
            self.status_cb(f'Reading the folder: {self.n_files} files...')

    def _file(self, root: str, name: str) -> None:
        low = name.lower()
        if low.endswith('.index.json') or not low.endswith(('.tif', '.tiff')):
            return
        self._progress()
        path = os.path.join(root, name)
        try:
            if low.endswith(('.ome.tiff', '.ome.tif')):
                m = _POS_FILE.match(name)
                if m and self._position_file(root, name, m):
                    return
                if self._well_file(root, name):
                    return
                self.cat.products.append(path)
                return
            m = well_file._RUN_NAME.match(name)
            if m:
                self._single(root, path, m)
                return
            m = _TILE_FILE.match(name)
            if m and os.path.exists(os.path.join(root, quark_stitch.TILE_SCAN_SIDECAR)):
                self._tile(root, path, m)
                return
            m = well_file._ZSTACK_NAME.match(name)
            if m:
                self._zstack(root, path, m)
                return
            self.cat.products.append(path)
        except Cancelled:
            raise
        except Exception as e:
            self.cat.notes.append(f'{os.path.relpath(path, self.top)}: not read ({e})')

    # --- 'position' files

    def _position_file(self, root: str, name: str, m) -> bool:
        path = os.path.join(root, name)
        folder = os.path.basename(root)
        stem = m.group('stem')
        if _WELL.match(folder) and stem.startswith(folder + '_'):
            well, site = folder, stem[len(folder) + 1:]
        else:
            well, site = '', stem
        run = self.run(root)
        run.formats.add('position')
        g = self.group(run, well or self.label(root, run), well)
        p, new = self.position(g, site)
        src = _IndexFile(path)
        t = int(m.group('t')) - 1
        p.add(t, src, None, 0, first=bool(m.group('again')))
        if new or not p.colours:
            side = _load_json(well_file.sidecar_path(path))
            if side.get('channels'):
                h, w = int(side.get('height_px') or 0), int(side.get('width_px') or 0)
                p.shape = (h, w)
                p.dtype = 'uint8' if int(side.get('bits') or 16) == 8 else 'uint16'
                p.um_per_px = float(side.get('um_per_px') or run.um_per_px or 0.0)
                if side.get('stage_x_um') is not None and side.get('stage_y_um') is not None:
                    p.x_um, p.y_um = float(side['stage_x_um']), float(side['stage_y_um'])
                counts: dict = {}
                for pl in side.get('planes') or []:
                    c = pl.get('channel')
                    counts[c] = max(counts.get(c, 0), int(pl.get('z_index') or 1))
                for c in side['channels']:
                    p.note(c, counts.get(c, int(side.get('z_planes') or 1)))
            else:
                self._from_doc(p, src.doc(), 0, run)
        return True

    def _from_doc(self, p: Position, doc: dict, image: int, run: Run) -> None:
        """Size, type, pixel size, stage position and planes of image ``image``."""
        h, w = doc['shape']
        p.shape = (int(h), int(w))
        p.dtype = doc.get('dtype', 'uint16')
        p.um_per_px = float(doc.get('um_per_px') or run.um_per_px or 0.0)
        e = doc['images'][image]
        if e.get('x_um') is not None and e.get('y_um') is not None:
            p.x_um, p.y_um = float(e['x_um']), float(e['y_um'])
        counts: dict = {}
        for row in doc['planes']:
            if row[0] == image:
                c = doc['channels'][row[1]]
                counts[c] = max(counts.get(c, 0), int(row[2]) + 1)
        for c in doc['channels']:
            if c in counts:
                p.note(c, counts[c])

    # --- one file per well, per run, per scan, per recording

    def _well_file(self, root: str, name: str) -> bool:
        path = os.path.join(root, name)
        if os.path.isdir(path):
            if not os.path.exists(os.path.join(path, '.zattrs')):
                return False
            try:
                doc = well_file.read_index(path)
            except Exception:
                return False
            self._progress()
        else:
            try:
                doc = well_file.read_index(path)
            except Exception:
                return False
        if not doc.get('images'):
            return True
        run = self.run(root)
        stem = re.sub(r'\.(ome\.tiff?|zarr)$', '', name, flags=re.I)
        fmt = 'zarr' if os.path.isdir(path) else 'ome-tiff'
        run.formats.add(('run-' + fmt) if doc.get('scope') == 'run' else fmt)
        src = _IndexFile(path, doc)
        here = self.label(root, run)
        plain = (stem in doc.get('channels', ()) or stem.lower() in ('scan', 'acquisition')
                 or os.path.exists(os.path.join(root, quark_stitch.TILE_SCAN_SIDECAR)))
        generic = here if plain else (stem if here == os.path.basename(run.path) else f'{here}/{stem}')
        seen_ts: dict[int, set] = {}
        for row in doc['planes']:
            seen_ts.setdefault(row[0], set()).add(int(row[3]))
        for i, e in enumerate(doc['images']):
            well = e.get('well') or doc.get('well') or ''
            if doc.get('scope') == 'run' and not e.get('well'):
                gname = 'positions'
            else:
                gname = well or generic
            g = self.group(run, gname, well)
            p, new = self.position(g, str(e['tile']))
            key = (e.get('well') or '', e['tile'])
            for t in sorted(seen_ts.get(i, ())):
                p.add(t, src, key, t)
            if new or not p.shape[0]:
                self._from_doc(p, doc, i, run)
            else:
                self._from_doc_planes(p, doc, i)
        return True

    @staticmethod
    def _from_doc_planes(p: Position, doc: dict, image: int) -> None:
        counts: dict = {}
        for row in doc['planes']:
            if row[0] == image:
                c = doc['channels'][row[1]]
                counts[c] = max(counts.get(c, 0), int(row[2]) + 1)
        for c, n in counts.items():
            p.note(c, n)

    # --- single-page files

    def _xy_from_run(self, run: Run, well: str, site: str):
        for q in run.info.get('positions') or []:
            if not isinstance(q, dict):
                continue
            if str(q.get('site') or '') == site and (q.get('well') or '') == (well or ''):
                if q.get('x_um') is not None and q.get('y_um') is not None:
                    return float(q['x_um']), float(q['y_um'])
        return None

    def _tiff_position(self, run: Run, g: Group, site: str, path: str) -> Position:
        p, new = self.position(g, site)
        if new or not p.shape[0]:
            p.shape, p.dtype = _tiff_shape(path)
            p.um_per_px = run.um_per_px
        return p

    def _tiffset(self, p: Position) -> _TiffSet:
        for lst in p.parts.values():
            for src, _k, _t in lst:
                if isinstance(src, _TiffSet):
                    return src
        return _TiffSet()

    def _single(self, root: str, path: str, m) -> None:
        run = self.run(root)
        run.formats.add('single')
        well = m.group('well') or ''
        site = m.group('site')
        g = self.group(run, well or self.label(root, run), well)
        p = self._tiff_position(run, g, site, path)
        if p.x_um is None:
            xy = self._xy_from_run(run, well, site)
            if xy is not None:
                p.x_um, p.y_um = xy
        src = self._tiffset(p)
        t, z, ch = int(m.group('t')) - 1, int(m.group('z')) - 1, m.group('ch')
        src.paths[(t, ch, z)] = path
        p.add(t, src, None, t)
        p.note(ch, z + 1)

    def _tile(self, root: str, path: str, m) -> None:
        run = self.run(root)
        run.formats.add('single')
        n = int(m.group('n'))
        site = f'tile_{n:04d}'
        g = self.group(run, self.label(root, run))
        p = self._tiff_position(run, g, site, path)
        if p.x_um is None:
            for q in (run.info.get('positions') or []):
                if int(q.get('index', -1)) == n:
                    p.x_um, p.y_um = float(q['x_um']), float(q['y_um'])
        src = self._tiffset(p)
        src.paths[(0, m.group('ch'), 0)] = path
        p.add(0, src, None, 0)
        p.note(m.group('ch'), 1)

    def _zstack(self, root: str, path: str, m) -> None:
        run = self.run(root)
        run.formats.add('single')
        g = self.group(run, self.label(root, run))
        p = self._tiff_position(run, g, 'P1', path)
        src = self._tiffset(p)
        ch = m.group('ch')
        heights = getattr(src, 'heights', {})
        heights.setdefault(ch, []).append((float(m.group('z')), path))
        src.heights = heights
        # Planes numbered by height, lowest first, within each colour.
        for c, lst in heights.items():
            lst.sort()
            for k in [k for k in src.paths if k[1] == c]:
                del src.paths[k]
            for zi, (_z, pth) in enumerate(lst):
                src.paths[(0, c, zi)] = pth
            p.zcount[c] = 0
            p.note(c, len(lst))
        p.add(0, src, None, 0)

    # --- the end

    def finish(self) -> Catalogue:
        cat = self.cat
        for g in cat.groups.values():
            g.positions = dict(sorted(g.positions.items(), key=lambda kv: _natural(kv[0])))
        cat.groups = dict(sorted(cat.groups.items(),
                                 key=lambda kv: (_natural(kv[1].run),
                                                 0 if kv[1].is_well else 1,
                                                 _well_place(kv[1].well) or (0, 0),
                                                 _natural(kv[1].name))))
        for run in cat.runs.values():
            _place_unknown(cat, run)
        unknown = [p for p in cat.positions() if p.um_per_px <= 0]
        if unknown:
            cat.notes.append(f'{len(unknown)} positions do not say their pixel size: laid '
                             f'out at 1 um per pixel')
        return cat


def _place_unknown(cat: Catalogue, run: Run) -> None:
    """Positions that do not say where the stage was are given a place: by
    their tile label (TA1, TB2...) or one after the other within their group,
    and groups without any stage position by their well's place on the plate
    (else in a row), so that a mosaic and the plate view still show them."""
    groups = [g for g in cat.groups.values() if g.run == run.label]
    placed_groups = []
    for g in groups:
        ps = list(g.positions.values())
        missing = [p for p in ps if p.x_um is None or p.y_um is None]
        if not missing:
            continue
        known = [p for p in ps if p not in missing]
        n = len(missing)
        cols = max(int(math.ceil(math.sqrt(n))), 1)
        x_base = 0.0
        if known:
            x_base = max(p.x_um + p.shape[1] * p.um / 2.0 for p in known)
        for i, p in enumerate(missing):
            h, w = p.shape[0] * p.um, p.shape[1] * p.um
            m = _TILE_SITE.match(p.site)
            if m and not known:
                r = 0
                for ch in m.group(1):
                    r = r * 26 + (ord(ch) - 64)
                row, col = r - 1, int(m.group(2)) - 1
            else:
                row, col = divmod(i, cols)
            p.x_um = x_base + (w / 2.0 if known else 0.0) + col * w
            p.y_um = row * h
            p.xy_known = False
        if not known:
            placed_groups.append(g)
    if not placed_groups:
        return
    # Whole groups without a position: spread over the plate (or a row).
    ext = []
    for g in placed_groups:
        ps = list(g.positions.values())
        ext.append(max(max(p.x_um for p in ps) - min(p.x_um for p in ps) + ps[0].shape[1] * ps[0].um,
                       max(p.y_um for p in ps) - min(p.y_um for p in ps) + ps[0].shape[0] * ps[0].um))
    pitch = max(ext) * 1.15
    lw = run.labware
    if lw is not None:
        pitch = max(pitch, 1000.0 * float(getattr(lw, 'spacing_x_mm', 0.0) or 0.0))
    for i, g in enumerate(placed_groups):
        place = _well_place(g.well) if g.is_well else None
        row, col = place if place is not None else (0, i)
        for p in g.positions.values():
            p.x_um += col * pitch
            p.y_um += row * pitch


def open_folder(path: str, status_cb=None, cancel=None) -> Catalogue:
    """Recognise and index what is in ``path`` (a folder, or one well /
    position / run file): a ``Catalogue`` of groups (wells) -> positions ->
    timepoints, colours, z planes. Output folders (``quark_stitch.OUTPUT_DIRS``,
    ``_processing_planes``, this viewer's own) are not read as data; pictures in
    ``quark``, ``stitched`` and ``viewer_stitched`` are listed as products."""
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    is_store = os.path.isdir(path) and path.lower().endswith('.zarr')
    if os.path.isfile(path) or is_store:
        ix = _Indexer(os.path.dirname(path), status_cb, cancel)
        if is_store:
            ix._well_file(os.path.dirname(path), os.path.basename(path))
        else:
            ix.walk(only=path)
    else:
        ix = _Indexer(path, status_cb, cancel)
        ix.walk()
    cat = ix.finish()
    if status_cb is not None:
        status_cb(cat.summary())
    return cat


# --------------------------------------------------------------- selection

SELECTION_FILE = 'viewer_selection.json'


def _flip(held: set, item, rejected) -> bool:
    """``item`` put into / taken out of ``held`` (``rejected`` None: the other
    way round). Returns whether it is rejected now."""
    if rejected is None:
        rejected = item not in held
    if rejected:
        held.add(item)
    else:
        held.discard(item)
    return bool(rejected)


class Selection:
    """What of a folder is left out of pictures, re-stitched files and videos:
    tiles (site names per well / group), whole wells, z planes, timepoints
    (both counted from 0, as the catalogue counts them) and colours. Nothing
    rejected is the same as no selection. The data is never touched; the
    selection is kept in ``<folder>/viewer_selection.json`` (``save`` /
    ``load``; there planes and timepoints are counted from 1, as they are
    shown)."""

    def __init__(self):
        self.tiles: dict = {}       # group key -> set of site names
        self.wells: set = set()     # group keys
        self.z: set = set()
        self.t: set = set()
        self.colours: set = set()

    # --- what is rejected

    @property
    def empty(self) -> bool:
        return not (any(self.tiles.values()) or self.wells or self.z or self.t
                    or self.colours)

    def __bool__(self) -> bool:
        return not self.empty

    def __eq__(self, other) -> bool:
        return isinstance(other, Selection) and self.key() == other.key()

    def key(self) -> tuple:
        """Hashable: for caches of what was made with this selection."""
        return (tuple(sorted((g, tuple(sorted(s))) for g, s in self.tiles.items() if s)),
                tuple(sorted(self.wells)), tuple(sorted(self.z)), tuple(sorted(self.t)),
                tuple(sorted(self.colours)))

    def tiles_of(self, group: str) -> tuple:
        """The rejected sites of one well / group."""
        return tuple(sorted(self.tiles.get(group, ()), key=_natural))

    def tile_rejected(self, group: str, site: str) -> bool:
        return site in self.tiles.get(group, ())

    def pairs(self) -> frozenset:
        """Every rejected tile as (group, site)."""
        return frozenset((g, s) for g, sites in self.tiles.items() for s in sites)

    # --- rejecting and taking back (``rejected`` None: switched over)

    def set_tile(self, group: str, site: str, rejected=None) -> bool:
        now = _flip(self.tiles.setdefault(group, set()), site, rejected)
        if not self.tiles[group]:
            del self.tiles[group]
        return now

    def set_well(self, group: str, rejected=None) -> bool:
        return _flip(self.wells, group, rejected)

    def set_z(self, z: int, rejected=None) -> bool:
        return _flip(self.z, int(z), rejected)

    def set_timepoint(self, t: int, rejected=None) -> bool:
        return _flip(self.t, int(t), rejected)

    def set_colour(self, colour: str, rejected=None) -> bool:
        return _flip(self.colours, str(colour), rejected)

    def tiles_back(self, group: str | None = None) -> None:
        """Every tile of ``group`` (None: of every well) back in."""
        if group is None:
            self.tiles.clear()
        else:
            self.tiles.pop(group, None)

    def clear(self) -> None:
        self.tiles.clear()
        for held in (self.wells, self.z, self.t, self.colours):
            held.clear()

    # --- what is kept

    def groups(self, groups) -> list:
        """Of these wells / groups (a catalogue: all of its), those not rejected."""
        if isinstance(groups, Catalogue):
            groups = list(groups.groups)
        return [g for g in groups if g not in self.wells]

    def timepoints(self, timepoints) -> list:
        """Of these timepoints (a catalogue: all of its), those not rejected."""
        if isinstance(timepoints, Catalogue):
            timepoints = timepoints.timepoints
        return [int(t) for t in timepoints if int(t) not in self.t]

    def z_planes(self, n: int) -> list:
        """Of ``n`` planes, those not rejected (the middle one when all are)."""
        n = max(int(n), 1)
        kept = [z for z in range(n) if z not in self.z]
        return kept or [n // 2]

    def keep_colours(self, colours) -> list:
        return [c for c in colours if c not in self.colours]

    def sites(self, cat: Catalogue, group: str) -> list:
        """The sites of a well that are not rejected."""
        gone = self.tiles.get(group, ())
        return [s for s in cat.groups[group].positions if s not in gone]

    def summary(self) -> str:
        if self.empty:
            return 'nothing rejected'
        parts = []
        n = sum(len(s) for s in self.tiles.values())
        if n:
            parts.append(f'{n} tile' + ('' if n == 1 else 's') + ' ('
                         + ', '.join(f'{g}: {" ".join(self.tiles_of(g))}'
                                     for g in sorted(self.tiles, key=_natural)
                                     if self.tiles[g])[:120] + ')')
        if self.wells:
            parts.append('wells ' + ' '.join(sorted(self.wells, key=_natural)))
        if self.z:
            parts.append('z planes ' + ' '.join(str(z + 1) for z in sorted(self.z)))
        if self.t:
            ts = sorted(self.t)
            parts.append('timepoints ' + ' '.join(str(t + 1) for t in ts[:20])
                         + (f' ... ({len(ts)})' if len(ts) > 20 else ''))
        if self.colours:
            parts.append('colours ' + ' '.join(sorted(self.colours)))
        return 'rejected: ' + '; '.join(parts)

    # --- kept with the folder

    def to_json(self) -> dict:
        return {'format': 'lvp-viewer-selection-1',
                'note': 'What the data viewer leaves out of pictures, re-stitched files '
                        'and videos. z planes and timepoints are counted from 1. The '
                        'data itself is not changed.',
                'rejected': {
                    'tiles': {g: list(self.tiles_of(g))
                              for g in sorted(self.tiles, key=_natural) if self.tiles[g]},
                    'wells': sorted(self.wells, key=_natural),
                    'z_planes': [z + 1 for z in sorted(self.z)],
                    'timepoints': [t + 1 for t in sorted(self.t)],
                    'colours': sorted(self.colours)}}

    @classmethod
    def from_json(cls, doc) -> 'Selection':
        sel = cls()
        r = doc.get('rejected') if isinstance(doc, dict) else None
        if not isinstance(r, dict):
            return sel
        tiles = r.get('tiles')
        if isinstance(tiles, dict):
            for g, sites in tiles.items():
                if isinstance(sites, (list, tuple)) and sites:
                    sel.tiles[str(g)] = {str(s) for s in sites}
        sel.wells = {str(w) for w in r.get('wells') or ()}
        sel.colours = {str(c) for c in r.get('colours') or ()}
        for name, held in (('z_planes', sel.z), ('timepoints', sel.t)):
            for v in r.get(name) or ():
                try:
                    if int(v) >= 1:
                        held.add(int(v) - 1)
                except (TypeError, ValueError):
                    continue
        return sel

    @staticmethod
    def path_in(folder: str) -> str:
        return os.path.join(folder, SELECTION_FILE)

    @classmethod
    def load(cls, folder: str) -> 'Selection':
        """The selection kept with ``folder`` (an empty one when there is none
        or it cannot be read)."""
        path = cls.path_in(folder)
        if not os.path.isfile(path):
            return cls()
        return cls.from_json(_load_json(path))

    def save(self, folder: str) -> str | None:
        """Write ``<folder>/viewer_selection.json``. With nothing rejected a
        file is only written when there is one already (to say so). Returns
        the path written (None: nothing to write); OSError when the folder
        cannot be written to."""
        path = self.path_in(folder)
        if self.empty and not os.path.exists(path):
            return None
        tmp = path + '.part'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(self.to_json(), f, indent=1)
        _swap(tmp, path)
        return path


def _rejected(exclude) -> tuple[frozenset, frozenset]:
    """(tiles as (group, site), whole groups) of what is to be left out: a
    ``Selection``, or (group, site) pairs and group keys mixed."""
    if exclude is None:
        return frozenset(), frozenset()
    if isinstance(exclude, Selection):
        return exclude.pairs(), frozenset(exclude.wells)
    pairs, wells = set(), set()
    for e in exclude:
        if isinstance(e, str):
            wells.add(e)
        else:
            pairs.add((e[0], e[1]))
    return frozenset(pairs), frozenset(wells)


def _zkey(z):
    """``z`` as the readers take it: None (the middle plane), one plane, or a
    tuple of planes (their maximum projection)."""
    if z is None or isinstance(z, (int, np.integer)):
        return z
    zs = tuple(sorted({int(v) for v in z}))
    if not zs:
        return None
    return zs[0] if len(zs) == 1 else zs


def read_plane(p: Position, colour: str, t: int = 0, z=None, level: int = 0):
    """``Position.read``, or for a tuple of planes their maximum projection
    (planes the colour does not have are left out)."""
    if not isinstance(z, tuple):
        return p.read(colour, t, z, level)
    n = p.n_z(colour)
    out = None
    for zi in z:
        if zi >= n:
            continue
        img = p.read(colour, t, zi, level)
        if img is not None:
            out = img if out is None else np.maximum(out, img)
    if out is None:
        out = p.read(colour, t, min(z), level)
    return out


def _z_words(z) -> str:
    if isinstance(z, tuple):
        return 'maximum of z planes ' + ' '.join(str(v + 1) for v in z)
    return ''


# ------------------------------------------------------------------ layout

@dataclass
class TileRect:
    """Where a tile lies in a mosaic or overview (output pixels, top-left
    corner, y down)."""
    group: str
    site: str
    x: float
    y: float
    w: float
    h: float
    x_um: float
    y_um: float
    xy_known: bool = True
    missing: bool = False
    rejected: bool = False          # left out on purpose (``Selection``)

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h

    @property
    def centre(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0


@dataclass
class Mosaic:
    """A picture of placed tiles: one well, or (``Overview``) the plate."""
    image: np.ndarray
    tiles: list
    px_scale: float                 # level-0 pixels of the first tile per output pixel
    origin_px: tuple                # the output's (0, 0) in level-0 pixels
    ref: tuple                      # stage (x, y) of the first tile, its um per pixel
    how: str = ''
    level: int = 0
    A: object = None

    @property
    def um_per_px(self) -> float:
        if self.A is not None:
            return float(1.0 / math.sqrt(abs(np.linalg.det(np.asarray(self.A))))) * self.px_scale
        return self.ref[2] * self.px_scale

    def to_stage(self, px: float, py: float) -> tuple[float, float]:
        """The stage position (um) shown at output pixel (px, py)."""
        X = self.origin_px[0] + px * self.px_scale
        Y = self.origin_px[1] + py * self.px_scale
        if self.A is None:
            return self.ref[0] + X * self.ref[2], self.ref[1] + Y * self.ref[2]
        d = -np.linalg.solve(np.asarray(self.A, dtype=np.float64), np.array([X, Y]))
        return self.ref[0] + float(d[0]), self.ref[1] + float(d[1])

    def tile_at(self, px: float, py: float):
        """The tile under (px, py): of those that hold it, the one whose middle
        is nearest."""
        hits = [t for t in self.tiles if t.contains(px, py)]
        if not hits:
            return None
        return min(hits, key=lambda t: (t.centre[0] - px) ** 2 + (t.centre[1] - py) ** 2)


@dataclass
class WellRect:
    name: str
    x: float
    y: float
    w: float
    h: float
    outline: tuple | None = None    # (centre x, centre y, width, height, 'round' | 'square')
    key: str = ''                   # the group's key in the catalogue
    rejected: bool = False          # left out on purpose (``Selection``)

    def contains(self, px: float, py: float) -> bool:
        if self.x <= px < self.x + self.w and self.y <= py < self.y + self.h:
            return True
        if self.outline is not None:
            cx, cy, w, h, _shape = self.outline
            return abs(px - cx) <= w / 2.0 and abs(py - cy) <= h / 2.0
        return False


@dataclass
class GridWell:
    """One well of the plate in an overview: where it is (output pixels),
    its name on the plate, and whether it was imaged."""
    name: str
    row: int
    col: int
    cx: float
    cy: float
    w: float
    h: float
    shape: str = 'round'
    imaged: bool = False
    file_name: str = ''             # the name in the files, when it differs


@dataclass
class Overview(Mosaic):
    wells: list = field(default_factory=list)
    grid: list = field(default_factory=list)      # GridWell: every well of the plate
    plate_note: str = ''

    def well_at(self, px: float, py: float):
        hits = [w for w in self.wells if w.contains(px, py)]
        if not hits:
            return None

        def dist(w):
            cx, cy = w.x + w.w / 2.0, w.y + w.h / 2.0
            return (cx - px) ** 2 + (cy - py) ** 2
        return min(hits, key=dist)


# The Lumascope's stage against the plate and the camera picture against
# the stage (the same as acquisition.STAGE_AXES and IMAGE_AXES): stage +X
# goes toward column 1, +Y toward row A, and the picture's content moves
# toward -x, -y when the stage moves +X, +Y. Laid out by the stage, a run's
# tiles show the plate turned by 180 degrees (A1 at the bottom right), as
# the camera sees it; the viewer draws them turned back, as the app's
# camera view and plate map do, so that A1 is at the top left (owner's
# rule, 2026-12-21: A1 top left, rows A, B, C down, columns 1, 2, 3
# across, the same well under the same name in the acquisition and here).
STAGE_AXES = (-1.0, -1.0)
IMAGE_AXES = (-1.0, -1.0)
_WELL = re.compile(r'^([A-Za-z]{1,2})(\d{1,3})$')


def view_turned(cat=None) -> bool:
    """Whether pictures of runs are drawn turned by 180 degrees (the
    camera sees the plate the other way round). Pictures that are not of a
    run (no catalogue, or one without runs) are drawn as they are."""
    if cat is not None and not getattr(cat, 'runs', None):
        return False
    return IMAGE_AXES[0] * STAGE_AXES[0] > 0 and IMAGE_AXES[1] * STAGE_AXES[1] > 0


def turn_180(img: np.ndarray) -> np.ndarray:
    """A copy of a picture turned by 180 degrees (as it is drawn)."""
    return np.ascontiguousarray(np.asarray(img)[::-1, ::-1])


def turn_rects(tiles, wells, width: float, height: float):
    """Tile and well rectangles of a picture of ``width`` x ``height`` px,
    moved to where they are once the picture is turned by 180 degrees."""
    import dataclasses

    def box(r):
        return dataclasses.replace(r, x=width - r.x - r.w, y=height - r.y - r.h)
    new_wells = None
    if wells is not None:
        new_wells = []
        for w in wells:
            o = w.outline
            if o is not None:
                o = (width - o[0], height - o[1]) + tuple(o[2:])
            new_wells.append(dataclasses.replace(box(w), outline=o))
    return [box(t) for t in tiles], new_wells


def well_rc(name: str):
    """(row, column) from 0 of a well name ('A1' -> (0, 0), 'C12' -> (2, 11),
    'AB3' -> (27, 2)), else None."""
    m = _WELL.match(str(name or '').strip())
    if not m:
        return None
    letters, num = m.group(1).upper(), int(m.group(2))
    if num < 1:
        return None
    row = ord(letters[-1]) - 65
    if len(letters) == 2:
        row += 26 * (ord(letters[0]) - 64)
    return row, num - 1


def _well_name(row: int, col: int) -> str:
    prefix = chr(65 + row) if row < 26 else chr(64 + row // 26) + chr(65 + row % 26)
    return f'{prefix}{col + 1}'


@dataclass
class PlateFit:
    """Where the plate lay on the stage in a run, found from the wells that
    were imaged (their names and stage positions) and the labware.

    ``names_turned``: the files' well names follow the plate turned by 180
    degrees (runs planned before the plate orientation was corrected on
    2026-12-15: the well saved as A1 is the last well of the plate);
    ``true_name`` gives a file's well its name on the plate."""
    rows: int
    cols: int
    pitch_x_um: float
    pitch_y_um: float
    size_x_um: float
    size_y_um: float
    shape: str
    x0_um: float                    # stage position of A1's centre
    y0_um: float
    sx: float                       # stage step toward the next column (+1 / -1)
    sy: float                       # ... toward the next row
    names_turned: bool = False
    residual_um: float = 0.0
    words: str = ''

    def centre_um(self, row: int, col: int) -> tuple[float, float]:
        return (self.x0_um + self.sx * col * self.pitch_x_um,
                self.y0_um + self.sy * row * self.pitch_y_um)

    def true_name(self, name: str) -> str:
        rc = well_rc(name)
        if rc is None or not self.names_turned:
            return name
        return _well_name(self.rows - 1 - rc[0], self.cols - 1 - rc[1])


def fit_plate(cat: 'Catalogue', run: str | None = None) -> PlateFit | None:
    """Where the plate lay in a run (``PlateFit``), or None without a plate
    definition or wells to go by."""
    runs = getattr(cat, 'runs', {}) or {}
    if run is None:
        run = next((r for r in runs if runs[r].labware is not None), None)
    lw = runs[run].labware if run in runs else None
    if lw is None or int(getattr(lw, 'rows', 1)) * int(getattr(lw, 'cols', 1)) < 2:
        return None
    rows, cols = int(lw.rows), int(lw.cols)
    px, py = 1000.0 * float(lw.spacing_x_mm), 1000.0 * float(lw.spacing_y_mm)
    pts = []
    for g in cat.groups.values():
        if g.run != run or not g.is_well:
            continue
        rc = well_rc(g.name)
        ps = [p for p in g.positions.values() if p.xy_known]
        if rc is None or not ps or rc[0] >= rows or rc[1] >= cols:
            continue
        pts.append((rc[0], rc[1], float(np.median([p.x_um for p in ps])),
                    float(np.median([p.y_um for p in ps]))))
    if not pts:
        return None
    a = np.array(pts, dtype=np.float64)

    def sign(idx, val, pitch, physical):
        """The stage step per well index the names follow, with how far the
        wells are from it; the physical direction when it cannot be told."""
        if len(set(idx.tolist())) < 2:
            return physical, None
        best = None
        for s in (1.0, -1.0):
            off = val - s * idx * pitch
            res = float(np.median(np.abs(off - np.median(off))))
            if best is None or res < best[1]:
                best = (s, res)
        return best

    nx, rx = sign(a[:, 1], a[:, 2], px, STAGE_AXES[0])
    ny, ry = sign(a[:, 0], a[:, 3], py, STAGE_AXES[1])
    # A run that recorded which way the plate lay (from 2026-12-21) is
    # named by it: nothing is guessed.
    rec = ((runs[run].info or {}).get('run') or {}).get('plate_axes') \
        if isinstance(getattr(runs[run], 'info', None), dict) else None
    if rec and len(rec) == 2:
        nx, ny = float(rec[0]), float(rec[1])
        rx = ry = 0.0
    told = [(n, p) for n, p, r in ((nx, STAGE_AXES[0], rx), (ny, STAGE_AXES[1], ry))
            if r is not None]
    turned = bool(told) and all(n != p for n, p in told)
    mirrored = bool(told) and not turned and any(n != p for n, p in told)
    r_idx = (rows - 1 - a[:, 0]) if turned else a[:, 0]
    c_idx = (cols - 1 - a[:, 1]) if turned else a[:, 1]
    sx = nx if mirrored else STAGE_AXES[0]
    sy = ny if mirrored else STAGE_AXES[1]
    offx = a[:, 2] - sx * c_idx * px
    offy = a[:, 3] - sy * r_idx * py
    x0, y0 = float(np.median(offx)), float(np.median(offy))
    res = float(np.median(np.hypot(offx - x0, offy - y0)))
    words = ''
    if turned:
        words = ('the well names in this run follow the plate turned by 180 degrees '
                 '(planned before the plate orientation was corrected on 15 Dec 2026): '
                 'each well is shown under its name on the plate, the files\' name beside it')
    elif mirrored:
        words = 'the well names in this run follow a plate map mirrored on one side'
    return PlateFit(rows=rows, cols=cols, pitch_x_um=px, pitch_y_um=py,
                    size_x_um=1000.0 * float(lw.well_size_x_mm),
                    size_y_um=1000.0 * float(lw.well_size_y_mm),
                    shape=str(getattr(lw, 'shape', 'round')), x0_um=x0, y0_um=y0,
                    sx=sx, sy=sy, names_turned=turned, residual_um=res, words=words)


def _layout(positions: list[Position], A=None) -> list[tuple[float, float, float, float]]:
    """Each position's field (left, top, width, height) in level-0 pixels of
    the first position, its middle where the stage was, relative to the first
    position's middle."""
    p0 = positions[0]
    ref_um = p0.um
    out = []
    for p in positions:
        d = np.array([p.x_um - p0.x_um, p.y_um - p0.y_um], dtype=np.float64)
        if A is None:
            c = d / ref_um
            s = p.um / ref_um
        else:
            c = -(np.asarray(A, dtype=np.float64) @ d)
            s = p.um / ref_um
        w, h = p.shape[1] * s, p.shape[0] * s
        out.append((float(c[0]) - w / 2.0, float(c[1]) - h / 2.0, w, h))
    return out


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    if img.shape[1] == w and img.shape[0] == h:
        return img
    if cv2 is not None:
        small = w < img.shape[1] and h < img.shape[0]
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if small else cv2.INTER_LINEAR)
    ys = np.clip((np.arange(h) * img.shape[0] / h).astype(int), 0, img.shape[0] - 1)
    xs = np.clip((np.arange(w) * img.shape[1] / w).astype(int), 0, img.shape[1] - 1)
    return img[ys][:, xs]


class _Canvas:
    """Tiles blended as ``multi_acquire.mosaic`` blends them: a weighted mean,
    each tile's weight rising linearly from its edge."""

    def __init__(self, H: int, W: int):
        self.total = np.zeros((H, W), dtype=np.float32)
        self.weights = np.zeros((H, W), dtype=np.float32)
        self.dtype = None

    def add(self, img: np.ndarray, x0: int, y0: int, w: int, h: int) -> None:
        if self.dtype is None:
            self.dtype = img.dtype
        t = _resize(np.asarray(img, dtype=np.float32), max(w, 1), max(h, 1))
        th, tw = t.shape
        yy = np.minimum(np.arange(th), np.arange(th)[::-1]) + 1.0
        xx = np.minimum(np.arange(tw), np.arange(tw)[::-1]) + 1.0
        wt = np.minimum.outer(yy, xx).astype(np.float32)
        H, W = self.total.shape
        ax0, ay0 = max(x0, 0), max(y0, 0)
        ax1, ay1 = min(x0 + tw, W), min(y0 + th, H)
        if ax1 <= ax0 or ay1 <= ay0:
            return
        sx, sy = ax0 - x0, ay0 - y0
        part = (slice(sy, sy + ay1 - ay0), slice(sx, sx + ax1 - ax0))
        self.total[ay0:ay1, ax0:ax1] += t[part] * wt[part]
        self.weights[ay0:ay1, ax0:ax1] += wt[part]

    def result(self, dtype=None) -> np.ndarray:
        out = np.divide(self.total, self.weights, out=np.zeros_like(self.total),
                        where=self.weights > 0)
        dt = np.dtype(dtype or self.dtype or np.uint16)
        if np.issubdtype(dt, np.integer):
            info = np.iinfo(dt)
            out = np.clip(np.rint(out), info.min, info.max)
        return out.astype(dt)


def _assemble(positions, read, px_scale: float, level_for, A=None, cancel=None,
              status_cb=None, what: str = 'tiles'):
    """Every position read (``read(p, level)``) and blended at its place, at
    ``px_scale`` level-0 pixels per output pixel. Returns (canvas, rects,
    origin in level-0 pixels)."""
    lay = _layout(positions, A)
    x0 = min(r[0] for r in lay)
    y0 = min(r[1] for r in lay)
    x1 = max(r[0] + r[2] for r in lay)
    y1 = max(r[1] + r[3] for r in lay)
    W = max(int(math.ceil((x1 - x0) / px_scale)), 1)
    H = max(int(math.ceil((y1 - y0) / px_scale)), 1)
    canvas = _Canvas(H, W)
    rects = []
    chunk: list = []
    for i, (p, (lx, ly, lw, lh)) in enumerate(zip(positions, lay)):
        _check(cancel)
        if status_cb is not None and i % 16 == 0 and len(positions) > 16:
            status_cb(f'Reading {what}: {i + 1} of {len(positions)}...')
        r = TileRect(group=p.group, site=p.site, x=(lx - x0) / px_scale,
                     y=(ly - y0) / px_scale, w=lw / px_scale, h=lh / px_scale,
                     x_um=p.x_um, y_um=p.y_um, xy_known=p.xy_known)
        rects.append(r)
        if i % 32 == 0:
            # (32 at a time: read together, blended one after the other)
            chunk = _many(lambda q: read(q, level_for(q)), positions[i:i + 32], cancel)
        img = chunk[i % 32]
        if img is None:
            r.missing = True
            continue
        canvas.add(img, int(round(r.x)), int(round(r.y)),
                   max(int(round(r.w)), 1), max(int(round(r.h)), 1))
    return canvas, rects, (x0, y0)


# ----------------------------------------------------------------- shading

SHADING_MODES = ('none', 'tiles', 'flatten', 'petals')
SHADING_LABELS = {'none': 'as stored',
                  'tiles': 'shading measured from the tiles',
                  'flatten': 'each field flattened (Quark)',
                  'petals': 'darkfield petals subtracted'}


def _sample(items: list, n: int) -> list:
    if len(items) <= n:
        return list(items)
    step = len(items) / float(n)
    return [items[int(k * step)] for k in range(n)]


def _gain_level(p: Position, side: int = GAIN_SIDE) -> int:
    k = 0
    while max(p.shape) // (2 ** (k + 1)) >= side // 2 and max(p.shape) // (2 ** k) > side:
        k += 1
    return k


def _fields(cat: Catalogue, colour: str, groups=None, t: int = 0, z=None,
            max_tiles: int = 64, cancel=None, skip=()):
    """Up to ``max_tiles`` fields of ``colour`` at ``t`` (one size, the size most
    have), read at most ``GAIN_SIDE`` a side, with their positions. ``skip``:
    (group, site) of tiles that are not used."""
    ps = [p for p in cat.positions(groups) if p.has(colour, t)
          and (p.group, p.site) not in skip]
    if not ps:
        raise ValueError(f'no {colour} images at timepoint {t + 1}')
    sizes: dict = {}
    for p in ps:
        sizes[p.shape] = sizes.get(p.shape, 0) + 1
    shape = max(sizes, key=sizes.get)
    ps = _sample([p for p in ps if p.shape == shape], max_tiles)
    level = _gain_level(ps[0])
    frames, used = [], []
    for p, img in zip(ps, _many(lambda q: read_plane(q, colour, t, z, level), ps, cancel)):
        if img is not None:
            frames.append(img)
            used.append(p)
    return frames, used, level


def measure_gain(cat: Catalogue, colour: str, groups=None, t: int = 0, z=None,
                 max_tiles: int = 64, cancel=None, skip=(), guess: bool = True):
    """The shading of ``colour``, measured from the tiles themselves
    (``shading_models.from_tiles``: Quark's shared pattern when it is
    installed, else the overlaps of neighbouring tiles, else a curved surface
    per lit tile; ``guess`` False: never that last one, which is a guess).
    Returns (gain map with mean 1, at a reduced size; how in words). Kept
    once measured. ``skip``: (group, site) of tiles not used."""
    import shading_models
    z = _zkey(z)
    skip = frozenset(skip or ())
    key = (colour, None if groups is None else tuple(groups), int(t), z, int(max_tiles))
    if skip:
        key += (skip,)
    if not guess:
        key += ('measured only',)
    got = cat._gains.get(key)
    if got is not None:
        return got
    frames, used, level = _fields(cat, colour, groups, t, z, max_tiles, cancel, skip)
    if not frames:
        raise ValueError(f'no {colour} images could be read')
    lay = _layout(used)
    f = 2 ** level
    h, w = frames[0].shape[:2]
    predicted = {}
    for i in range(len(used)):
        for j in range(i + 1, len(used)):
            d = ((lay[i][0] - lay[j][0]) / f, (lay[i][1] - lay[j][1]) / f)
            if abs(d[0]) < 0.95 * w and abs(d[1]) < 0.95 * h:
                predicted[(i, j)] = d
    ff = quark_stitch.flat_field_from_tiles if quark_stitch.available() else None
    gain, how = shading_models.from_tiles(frames, predicted, ff, guess=guess)
    cat._gains[key] = (gain, how)
    return gain, how


def measure_basic(cat: Catalogue, colour: str, groups=None, t: int = 0, z=None,
                  max_tiles: int = 64, cancel=None, skip=()):
    """Quark's BaSiC flat field of ``colour`` from the tiles (needs Quark):
    (flat with mean 1, how in words)."""
    frames, _used, _level = _fields(cat, colour, groups, t, _zkey(z), max_tiles, cancel,
                                    frozenset(skip or ()))
    flat, _dark, info = quark_stitch.shading_from_fields(frames)
    return flat, quark_stitch.describe_basic(info)


_FLATTEN_LOCK = threading.Lock()


def _flatten(img: np.ndarray, model=None, strength: float = 1.0) -> np.ndarray:
    """A field flattened from itself by Quark, KEEPING ITS LEVEL: Quark
    flattens each field against a level of its own choosing (two tiles of
    one well came out 23 % apart, and a tile's level could change from one
    timepoint to the next), so the result is scaled to have the lit part's
    median the raw field has. Brightness then still means what was taken."""
    try:
        with _FLATTEN_LOCK:         # (tiles are read several at a time)
            out = quark_stitch.flatten_field(img, model, strength, fit_range=False)[0]
    except ValueError:
        return img                  # too dark to measure: as it is
    a = np.asarray(img)
    if out is img or a.ndim != 2 or out.shape != a.shape:
        return out
    step = max(int(max(a.shape) // 512), 1)
    ra, fa = a[::step, ::step].astype(np.float32), np.asarray(out)[::step, ::step].astype(np.float32)
    lit = ra > 0.5 * float(np.median(ra))
    if int(lit.sum()) < 100:
        return out
    was, now = float(np.median(ra[lit])), float(np.median(fa[lit]))
    if not (was > 0 and now > 0) or abs(was / now - 1.0) < 0.002:
        return out
    scaled = np.asarray(out, dtype=np.float32) * (was / now)
    if np.issubdtype(np.asarray(out).dtype, np.integer):
        scaled = np.clip(np.rint(scaled), 0, np.iinfo(np.asarray(out).dtype).max)
    return scaled.astype(np.asarray(out).dtype)


def well_in_tile(cat: 'Catalogue', p: 'Position', shape):
    """The round well of tile ``p`` in a picture of it of ``shape`` (any
    reduced level): ((centre x, centre y), radius) in its px, from the plate
    as the run's wells and stage positions give it (``fit_plate``); None
    when the tile is not of a round well of a fitted plate, or the well's
    centre is far outside the tile."""
    g = cat.groups.get(p.group)
    if g is None or not g.is_well or not p.xy_known or not p.um:
        return None
    fits = cat.__dict__.setdefault('_plate_fits', {})
    run = g.run if g.run in cat.runs else None
    if run not in fits:
        try:
            fits[run] = fit_plate(cat, run)
        except Exception:
            fits[run] = None
    fit = fits[run]
    if fit is None or str(fit.shape).lower() != 'round':
        return None
    rc = well_rc(fit.true_name(g.name))
    if rc is None or rc[0] >= fit.rows or rc[1] >= fit.cols:
        return None
    x, y = fit.centre_um(*rc)
    h, w = shape[:2]
    k = w / float(p.shape[1])                   # this picture's px per level-0 px
    cx = w / 2.0 + (x - p.x_um) / p.um * k
    cy = h / 2.0 + (y - p.y_um) / p.um * k
    if not (-0.25 * w <= cx <= 1.25 * w and -0.25 * h <= cy <= 1.25 * h):
        return None
    return (cx, cy), 0.5 * (fit.size_x_um + fit.size_y_um) / 2.0 / p.um * k


def spot_hint(cat: 'Catalogue', p: 'Position', shape):
    """Where the meniscus' hot spot must lie in a picture of tile ``p`` of
    ``shape`` (any reduced level): (x, y) in its px, beside its round well's
    centre (``even_out.spot_place``); None as ``well_in_tile``."""
    well = well_in_tile(cat, p, shape)
    if well is None:
        return None
    import even_out
    return even_out.spot_place(well[0], shape[:2])


def _fix_tile(shade_fn, img, cat, p, t=None, z=None, level=0, use_shared=True):
    """A tile's correction made, with its round well's place and where its
    hot spot must be when the correction asks for them, the tile's
    brightfield image of the same time and plane when it asks for that, and
    what every well shares at this tile's place when the correction has
    that (``tile_fix``, ``Shared``)."""
    kw = {}
    bf = getattr(shade_fn, 'wants_colour', None)
    if bf and t is not None:
        try:
            kw['other'] = read_plane(p, bf, t, z, level) if p.has(bf, t) else None
        except Exception:
            kw['other'] = None
    sh = getattr(shade_fn, 'shared', None) if use_shared else None
    well = None
    if getattr(shade_fn, 'wants_spot', False) or sh is not None:
        well = well_in_tile(cat, p, np.asarray(img).shape)
    if sh is not None and well is not None and t is not None:
        try:
            kw['shared'] = sh.at(p, t, np.asarray(img).shape[:2], well)
        except Cancelled:
            raise
        except Exception:
            kw['shared'] = None
    if getattr(shade_fn, 'wants_spot', False) and well is not None:
        import even_out
        return shade_fn(img, even_out.spot_place(well[0], np.asarray(img).shape[:2]), well, **kw)
    return shade_fn(img, **kw)


SHARED_EVERY = 12       # timepoints between two measurements of what the wells share
SHARED_SIDE = 512       # px: it is measured on tiles about this size


def shared_mode(colour: str) -> tuple[str, float] | None:
    """How what the wells share is taken out of this colour's tiles, and
    how far it is smoothed (px of a 950 px field): ('divide', ...) for
    transmitted light, ('subtract', ...) for darkfield (smoothed beyond
    its petals) and fluorescence; None for a computed channel."""
    import even_out
    try:
        import enhance
        if colour == enhance.FUSED:
            return None
    except Exception:
        pass
    if is_darkfield(colour):
        return 'subtract', even_out.SHARED_SMOOTH['darkfield']
    if well_file.is_transmitted(colour):
        return 'divide', even_out.SHARED_SMOOTH['divide']
    return 'subtract', even_out.SHARED_SMOOTH['subtract']


class Shared:
    """What every round well of the run shares at each tile place, in one
    colour, after the tiles' own corrections (``even_out.shared_pattern``):
    measured when first asked for, at every ``SHARED_EVERY``-th timepoint
    (it changes little with time: r = 0.96 - 0.99 over 12 h on the 18 Dec
    run) from all the wells' tiles of that place, read reduced; between two
    measurements it is interpolated. ``at`` gives it laid on one tile."""

    def __init__(self, cat: Catalogue, colour: str, fix, selection: Selection | None = None,
                 every: int = SHARED_EVERY, cancel=None, status_cb=None):
        self.cat, self.colour, self.fix = cat, colour, fix
        self.sel = selection if selection is not None else Selection()
        self.every = max(int(every), 1)
        self.cancel, self.status_cb = cancel, status_cb
        self.mode, self.sigma = shared_mode(colour) or ('divide', 3.0)
        self.knots: dict = {}           # timepoint -> {site: (pattern, ref (x, y), n wells)}
        self.lock = threading.Lock()
        gone = set(self.sel.to_json()['rejected'].get('wells') or ())
        self.wells = [g for g, grp in cat.groups.items() if grp.is_well and g not in gone]
        ts = sorted({t for g in self.wells for p in cat.groups[g].positions.values()
                     for t in p.parts})
        self.t_last = ts[-1] if ts else 0

    def _measure(self, t: int) -> dict:
        import even_out
        out = {}
        sites = sorted({p.site for g in self.wells for p in self.cat.groups[g].positions.values()})
        if self.status_cb is not None:
            self.status_cb(f'{self.colour}: what the wells share at timepoint {int(t) + 1} '
                           f'({len(self.wells)} wells)...')
        for site in sites:
            fields, ref, small = [], None, None
            for g in self.wells:
                _check(self.cancel)
                if site in self.sel.tiles_of(g):
                    continue
                p = self.cat.groups[g].positions.get(site)
                if p is None or not p.has(self.colour, t):
                    continue
                lvl = max(int(math.ceil(math.log2(max(max(p.shape), 1) / float(SHARED_SIDE)))), 0)
                try:
                    img = read_plane(p, self.colour, t, None, lvl)
                    img = _fix_tile(self.fix, img, self.cat, p, t, None, lvl, use_shared=False)
                except Cancelled:
                    raise
                except Exception:
                    continue
                well = well_in_tile(self.cat, p, np.asarray(img).shape)
                if well is None:
                    continue
                c = np.asarray(img, dtype=np.float32)
                if small is None:
                    small, ref = c.shape, well[0]
                if c.shape != small:
                    continue
                h, w = c.shape
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                ins = (np.hypot(xx - well[0][0], yy - well[0][1]) < 0.95 * well[1]) & (c > 0)
                if int(ins.sum()) < 0.05 * ins.size:
                    continue
                level = float(np.median(c[ins]))
                if not level > 0:
                    continue
                r = np.where(ins, c / level if self.mode == 'divide' else c - level,
                             np.nan).astype(np.float32)
                M = np.float32([[1, 0, ref[0] - well[0][0]], [0, 1, ref[1] - well[0][1]]])
                fields.append(cv2.warpAffine(r, M, (w, h), flags=cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_CONSTANT,
                                             borderValue=float('nan')))
            if small is None:
                continue
            pat = even_out.shared_pattern(fields, self.mode, self.sigma * max(small) / 950.0)
            if pat is not None:
                out[site] = (pat, ref, len(fields))
        return out

    def _knot(self, t: int) -> dict:
        with self.lock:
            if t not in self.knots:
                self.knots[t] = self._measure(t)
            return self.knots[t]

    def at(self, p, t: int, shape, well):
        """The pattern laid on a tile of ``shape`` of position ``p`` at
        timepoint ``t`` whose well is ``well`` ((centre), radius) in its
        px; None when it could not be measured for that place."""
        t = int(t)
        t0 = min((t // self.every) * self.every, self.t_last)
        t1 = min(t0 + self.every, self.t_last)
        k0 = self._knot(t0).get(p.site)
        k1 = self._knot(t1).get(p.site) if t1 != t0 else k0
        if k0 is None and k1 is None:
            return None
        if k0 is None or k1 is None or t1 == t0:
            pat, ref = (k0 or k1)[0], (k0 or k1)[1]
        else:
            f = (t - t0) / float(t1 - t0)
            pat, ref = (1 - f) * k0[0] + f * k1[0], k0[1]
        h, w = shape
        s = w / float(pat.shape[1])
        neutral = 1.0 if self.mode == 'divide' else 0.0
        big = cv2.resize(pat, (w, h), interpolation=cv2.INTER_LINEAR) if pat.shape != (h, w) else pat
        M = np.float32([[1, 0, well[0][0] - ref[0] * s], [0, 1, well[0][1] - ref[1] * s]])
        return cv2.warpAffine(big, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=neutral)

    def words(self) -> str:
        done = {t: k for t, k in self.knots.items() if k}
        if not done:
            return (f'what the wells share was not taken out of {self.colour}: it could not be '
                    f'measured (round wells of a fitted plate, at least 8 of them, are needed)')
        n = max(v[2] for k in done.values() for v in k.values())
        dev = []
        for k in done.values():
            for pat, _ref, _n in k.values():
                neutral = 1.0 if self.mode == 'divide' else 0.0
                m = pat != neutral
                if m.any():
                    dev.append(float(np.std(pat[m])))
        size = (f'{100 * float(np.median(dev)):.1f} % rms' if self.mode == 'divide'
                else f'{float(np.median(dev)):.0f} counts rms') if dev else ''
        return ('what the wells share at each tile place '
                + ('divided out' if self.mode == 'divide' else 'subtracted')
                + f' (the median of {n} wells\' tiles after their own corrections, measured at '
                f'timepoints {", ".join(str(t + 1) for t in sorted(done))} and interpolated '
                f'between; {size})')


def _shader(cat, colour, shading, groups, t, z, cancel, model=None, skip=()):
    """(function tile -> corrected tile, words). ``shading`` may be a gain
    map itself (one flat field measured elsewhere, ``process_gain``)."""
    import shading_models
    if isinstance(shading, np.ndarray):
        return ((lambda img: shading_models.divide(img, shading)),
                'one flat field of the run divided out')
    if callable(shading):
        # (the run's corrections of a tile, ``tile_fix``)
        return shading, getattr(shading, 'words', "the run's corrections of every tile")
    if shading in (None, '', 'none'):
        return None, ''
    if shading == 'petals':
        pet, words = process_petals(cat, colour, None, groups, cancel)
        if pet is None:
            return None, words
        return pet.apply, words
    if shading == 'tiles':
        gain, how = measure_gain(cat, colour, groups, t, z, cancel=cancel, skip=skip)
        return (lambda img: shading_models.divide(img, gain)), f'shading divided out ({how})'
    if shading == 'flatten':
        if not quark_stitch.available():
            raise quark_stitch.QuarkUnavailable(quark_stitch.why_unavailable())
        return (lambda img: _flatten(img, model)), 'each field flattened from itself (Quark)'
    raise ValueError(f'shading must be one of {SHADING_MODES}, not {shading!r}')


# ---------------------------------------------------------------- mosaics

STITCH_METHODS = ('auto', 'seamless', 'stage', 'quark')
STITCH_LABELS = {'auto': 'as one picture (tiles matched and levelled)',
                 'seamless': 'as one picture (tiles matched and levelled) ',
                 'stage': 'blended at the stage positions',
                 'quark': 'Quark (positions refined from the overlaps)'}


def auto_level(positions: list[Position], max_side: int = 4096) -> int:
    """The finest level at which these positions, placed where the stage was,
    fit ``max_side`` pixels a side."""
    if not positions:
        return 0
    lay = _layout(positions)
    span = max(max(r[0] + r[2] for r in lay) - min(r[0] for r in lay),
               max(r[1] + r[3] for r in lay) - min(r[1] for r in lay))
    k = 0
    top = max(p.n_levels for p in positions) - 1
    while span / (2 ** k) > max_side and k < max(top, 12):
        k += 1
    return k


def _group_positions(cat: Catalogue, group: str) -> list[Position]:
    g = cat.groups.get(group)
    if g is None:
        raise KeyError(f'no well or group {group!r}')
    return list(g.positions.values())


def _quark_mosaic(positions, frames, present, colour, level, max_pixels, shade_tiles, cancel):
    """Quark's stitch of the tiles read (a temporary tile-scan folder, as
    lumaviewpro's _acq_stitch does). Returns (image, rects of the present
    tiles in its pixels, reduce, info)."""
    import multi_acquire
    um_l = positions[0].um * 2 ** level
    folder = tempfile.mkdtemp(prefix='lvp_viewer_stitch_')
    try:
        where = [(p.x_um, p.y_um) for p in present]
        multi_acquire.write_tile_scan(folder, frames, where, colour, um_l)
        h, w = frames[0].shape[:2]
        span_x = max(x for x, _ in where) - min(x for x, _ in where)
        span_y = max(y for _, y in where) - min(y for _, y in where)
        pixels = (span_x / um_l + w) * (span_y / um_l + h)
        reduce = max(int(math.ceil(math.sqrt(pixels / float(max_pixels)))), 1)
        _check(cancel)
        mos, info = quark_stitch.stitch_well(folder, 'scan', channels=[0], reduce=reduce,
                                             shading=bool(shade_tiles))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    img = mos[0]
    if frames[0].dtype == np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    reg = ((info.get('plate') or {}).get('registration') or {}).get('fields') or []
    placed = {}
    for f in reg:
        m = re.search(r'(\d+)$', str(f.get('field', '')))
        at = f.get('registered_px') or f.get('stage_px')
        if m and at is not None:
            placed[int(m.group(1))] = (float(at[0]), float(at[1]))
    rects = []
    if len(placed) == len(present):
        mx = min(v[0] for v in placed.values())
        my = min(v[1] for v in placed.values())
        H, W = img.shape
        mirrored = list(info.get('mirrored') or [False, False])
        for i, fr in enumerate(frames):
            x, y = placed[i]
            x, y = (x - mx) / reduce, (y - my) / reduce
            tw, th = fr.shape[1] / reduce, fr.shape[0] / reduce
            if mirrored[0]:
                x = W - x - tw
            if mirrored[1]:
                y = H - y - th
            rects.append((x, y, tw, th))
    return img, rects, reduce, info


def well_mosaic(cat: Catalogue, well: str, colour: str, t: int = 0, z=None,
                level: int | None = None, *, method: str = 'stage',
                shading: str = 'none', max_pixels: float = VIEW_PIXELS, A=None,
                cancel=None, status_cb=None, exclude=(), anchor=None,
                ref=None, reuse_levels: bool = False) -> Mosaic:
    """The tiles of one well (any group) placed where the stage was and
    blended, at reduced level ``level`` (None: the finest that fits
    ``max_pixels``), with each tile's rectangle in the picture.

    ``exclude``: site names left out (rejected tiles): the picture is made
    from the others, shading is not measured from them, and their
    rectangles are given where they would lie, marked ``rejected`` and
    ``missing`` (outside the picture when nothing else reaches there).
    ``z``: a plane, None (the middle one) or several planes (their maximum
    projection). ``anchor``: (t, z) whose tiles are matched instead of this
    timepoint's and plane's, so that every frame of a video and every plane
    of a file has its tiles at the same places. ``reuse_levels``: as one
    picture, the levelling of the tiles found the first time for this well,
    colour, size and anchor is used again instead of solved afresh (while a
    time-lapse is played: a frame in a fraction of the time, and steadier). ``ref``: the colour whose
    overlaps place the tiles for EVERY colour (as one picture: 'seamless' /
    'auto'); None: ``cat.stitch_ref``, else 'auto' (``stitch_ref_of``).
    Each colour is then levelled and blended on its own.

    ``method``: 'stage' (blended at the stage positions, as
    ``multi_acquire.mosaic``), 'quark' (Quark's ``stitch_well``: positions
    refined from the overlaps; raises when Quark is not installed) or 'auto'
    (Quark when installed and there are two tiles or more, else 'stage').
    ``shading``: 'none', 'tiles' (measured from the well's tiles; with Quark's
    stitch, Quark measures it itself) or 'flatten' (each tile flattened from
    itself by Quark)."""
    everything = _group_positions(cat, well)
    gone = set(exclude or ())
    positions = [p for p in everything if p.site not in gone]
    if not positions:
        raise ValueError(f'{well}: every tile is rejected')
    if method not in STITCH_METHODS:
        raise ValueError(f'method must be one of {STITCH_METHODS}')
    z = _zkey(z)
    if level is None:
        # (from all the tiles: rejecting one does not change the level shown)
        level = auto_level(everything, int(math.sqrt(max_pixels)))
    level = max(int(level), 0)
    skip = frozenset((well, s) for s in gone)
    m = _well_mosaic(cat, well, positions, colour, t, z, level, method, shading,
                     max_pixels, A, cancel, status_cb, skip, anchor,
                     stitch_ref_of(cat, ref), reuse_levels)
    if _z_words(z):
        m.how += '; ' + _z_words(z)
    if len(positions) == len(everything):
        return m
    # The rejected tiles' rectangles, where the stage says they are.
    p0 = positions[0]
    by_id = {id(p): r for p, r in zip(positions, m.tiles)}
    rects = []
    for p in everything:
        r = by_id.get(id(p))
        if r is None:
            d = np.array([p.x_um - p0.x_um, p.y_um - p0.y_um], dtype=np.float64)
            c = d / p0.um if A is None else -(np.asarray(A, dtype=np.float64) @ d)
            s = p.um / p0.um
            w, h = p.shape[1] * s, p.shape[0] * s
            r = TileRect(group=p.group, site=p.site,
                         x=(float(c[0]) - w / 2.0 - m.origin_px[0]) / m.px_scale,
                         y=(float(c[1]) - h / 2.0 - m.origin_px[1]) / m.px_scale,
                         w=w / m.px_scale, h=h / m.px_scale, x_um=p.x_um, y_um=p.y_um,
                         xy_known=p.xy_known, missing=True, rejected=True)
        rects.append(r)
    m.tiles = rects
    n = len(everything) - len(positions)
    m.how += f'; {n} rejected tile' + ('' if n == 1 else 's') + ' left out'
    return m


def _well_mosaic(cat, well, positions, colour, t, z, level, method, shading, max_pixels,
                 A, cancel, status_cb, skip=frozenset(), anchor=None,
                 ref='auto', reuse_levels: bool = False) -> Mosaic:
    """``well_mosaic`` of the positions given."""
    use_quark = method == 'quark'
    if method in ('auto', 'seamless') and len(positions) > 1 and A is None:
        try:
            m = _seamless_mosaic(cat, well, positions, colour, t, z, level, shading,
                                 max_pixels, cancel, status_cb, skip, anchor, ref,
                                 reuse_levels)
        except Cancelled:
            raise
        except Exception as e:
            if status_cb is not None:
                status_cb(f'{well} could not be stitched as one picture ({e}): blended '
                          f'at the stage positions')
            m = None
        if m is not None:
            return m
    if method == 'quark' and not quark_stitch.available():
        raise quark_stitch.QuarkUnavailable(quark_stitch.why_unavailable())
    if use_quark and A is not None:
        use_quark = method == 'quark'
    shade_fn, shade_words = (None, '')
    if not (use_quark and shading == 'tiles'):
        shade_fn, shade_words = _shader(cat, colour, shading, [well], t, z, cancel,
                                        skip=skip)

    def read(p, lvl):
        img = read_plane(p, colour, t, z, lvl)
        if img is not None and shade_fn is not None:
            img = _fix_tile(shade_fn, img, cat, p, t, z, lvl)
        return img

    if use_quark:
        frames, present = [], []
        for i, p in enumerate(positions):
            _check(cancel)
            if status_cb is not None and i % 16 == 0 and len(positions) > 16:
                status_cb(f'Reading {well}: {i + 1} of {len(positions)} tiles...')
            img = read(p, level)
            if img is not None and (not frames or img.shape == frames[0].shape):
                frames.append(img)
                present.append(p)
        if len(frames) >= 2:
            if status_cb is not None:
                status_cb(f'Stitching {well} ({len(frames)} tiles, Quark)...')
            try:
                img, qrects, reduce, info = _quark_mosaic(
                    positions, frames, present, colour, level, max_pixels,
                    shading == 'tiles', cancel)
            except Cancelled:
                raise
            except Exception as e:
                if method == 'quark':
                    raise
                if status_cb is not None:
                    status_cb(f'Quark could not stitch {well} ({e}): blended at the stage '
                              f'positions')
            else:
                f = 2 ** level * reduce
                lay = _layout(positions, A)
                rects = []
                ref_i = positions.index(present[0])
                dx = dy = 0.0
                if qrects:
                    dx = qrects[0][0] - lay[ref_i][0] / f
                    dy = qrects[0][1] - lay[ref_i][1] / f
                by_pos = {id(p): r for p, r in zip(present, qrects)}
                for p, (lx, ly, lw, lh) in zip(positions, lay):
                    r = by_pos.get(id(p))
                    if r is None:
                        r = (lx / f + dx, ly / f + dy, lw / f, lh / f)
                    rects.append(TileRect(group=p.group, site=p.site, x=r[0], y=r[1],
                                          w=r[2], h=r[3], x_um=p.x_um, y_um=p.y_um,
                                          xy_known=p.xy_known,
                                          missing=id(p) not in by_pos))
                p0 = positions[0]
                origin = (lay[0][0] - rects[0].x * f, lay[0][1] - rects[0].y * f)
                how = (f'{len(frames)} tiles stitched by Quark (positions refined from the '
                       f'overlaps, blended)' + (f', 1/{reduce} of level {level}' if reduce > 1
                                                else '')
                       + ('; ' + quark_stitch.describe(info) if shading == 'tiles' else '')
                       + (f'; {shade_words}' if shade_words else ''))
                return Mosaic(image=img, tiles=rects, px_scale=f, origin_px=origin,
                              ref=(p0.x_um, p0.y_um, p0.um), how=how, level=level, A=A)
    # Blended at the stage positions.
    lay = _layout(positions, A)
    span = (max(r[0] + r[2] for r in lay) - min(r[0] for r in lay)) * \
           (max(r[1] + r[3] for r in lay) - min(r[1] for r in lay)) / (4 ** level)
    k = max(int(math.ceil(math.sqrt(span / float(max_pixels)))), 1)
    canvas, rects, origin = _assemble(positions, read, (2 ** level) * k,
                                      lambda p: level, A, cancel, status_cb, well)
    if all(r.missing for r in rects):
        raise ValueError(f'{well}: no {colour} image at timepoint {int(t) + 1}')
    p0 = positions[0]
    n = sum(1 for r in rects if not r.missing)
    how = ((f'{n} tiles blended at their stage positions' if n > 1 else 'one image')
           + (f', level {level}' if level else '') + (f', reduced {k}x' if k > 1 else '')
           + (f'; {shade_words}' if shade_words else ''))
    if any(not p.xy_known for p in positions):
        how += '; some positions are not recorded: laid out by their names'
    return Mosaic(image=canvas.result(), tiles=rects, px_scale=(2 ** level) * k,
                  origin_px=origin, ref=(p0.x_um, p0.y_um, p0.um), how=how, level=level, A=A)


def stitch_ref_of(cat: Catalogue, ref=None) -> str:
    """The reference colour the tiles are matched on: ``ref`` when given,
    else the one chosen for the catalogue (``cat.stitch_ref``), else 'auto'."""
    r = ref if ref is not None else getattr(cat, 'stitch_ref', None)
    return str(r) if r else 'auto'


def _seamless_positions(cat: Catalogue, well: str, positions, t, z, level, k, cancel,
                        ref='auto'):
    """The tiles' top-left px (at ``level`` reduced ``k`` x) matched on their
    overlaps ONCE, the same for every colour of the well at this timepoint
    (kept with the catalogue): (present positions, xy, matched, pairs, shape,
    stage xy, words). ``ref``: the colour matched on (``seamless.
    match_positions``; 'auto': up to three together, transmitted first)."""
    import seamless
    ref = ref or 'auto'
    # (with the sites matched: rejecting a tile is another set of positions)
    key = (well, int(t), z, int(level), int(k), tuple(p.site for p in positions), ref)
    store = cat.__dict__.setdefault('_seamless_xy', {})
    if key in store:
        return store[key]
    f = (2 ** level) * k
    lay = _layout(positions)
    cols = sorted({c for p in positions for c in p.colours})
    loaded: dict = {}
    state = {'present': None, 'shape': None}

    def load(c):
        if c in loaded:
            return loaded[c]
        _check(cancel)
        tiles, got = [], []
        imgs = _many(lambda q, c=c: read_plane(q, c, t, z, level) if q.has(c, t) else None,
                     positions, cancel)
        for p, img in zip(positions, imgs):
            if img is not None and k > 1:
                img = _resize(img, max(img.shape[1] // k, 1), max(img.shape[0] // k, 1))
            if img is not None and (state['shape'] is None or img.shape == state['shape']):
                state['shape'] = img.shape
                tiles.append(img)
                got.append(p)
        if state['present'] is None and len(got) > 1:
            state['present'] = got
        same = state['present'] is not None and \
            [id(p) for p in got] == [id(p) for p in state['present']]
        loaded[c] = tiles if same else None
        return loaded[c]

    # The first colour read decides which tiles take part: the reference.
    for c in ([ref] if ref in cols else []) + seamless.auto_order(cols) + cols:
        load(c)
        if state['present'] is not None:
            break
    present = state['present']
    if present is None:
        return None
    idx = [positions.index(p) for p in present]
    xy = np.array([[lay[i][0] / f, lay[i][1] / f] for i in idx], dtype=np.float64)
    pos, matched, pairs, words = seamless.match_positions(
        cols, load, xy, ref, cancel=(
            (lambda: bool(cancel.is_set())) if hasattr(cancel, 'is_set') else cancel))
    out = (present, pos, matched, pairs, state['shape'], xy, words)
    if len(store) > 64:
        store.clear()
    store[key] = out
    return out


def _seamless_mosaic(cat: Catalogue, well: str, positions, colour, t, z, level, shading,
                     max_pixels, cancel, status_cb, skip=frozenset(), anchor=None,
                     ref='auto', reuse_levels: bool = False):
    """The well as one picture (seamless.py); None when its tiles do not
    overlap (the caller blends them at the stage positions)."""
    import seamless
    lay = _layout(positions)
    if len({(round(r[2]), round(r[3])) for r in lay}) != 1:
        return None                       # tiles of different sizes
    span = (max(r[0] + r[2] for r in lay) - min(r[0] for r in lay)) * \
           (max(r[1] + r[3] for r in lay) - min(r[1] for r in lay)) / (4 ** level)
    k = max(int(math.ceil(math.sqrt(span / float(max_pixels)))), 1)
    f = (2 ** level) * k
    if status_cb is not None:
        status_cb(f'Stitching {well} {colour} as one picture...')
    at, az = (int(anchor[0]), _zkey(anchor[1])) if anchor is not None else (t, z)
    found = _seamless_positions(cat, well, positions, at, az, level, k, cancel, ref)
    if found is not None and (at, az) != (t, z):
        # Matched at another timepoint: only good when every tile taken now
        # was taken then as well.
        then = {id(p) for p in found[0]}
        if any(id(p) not in then for p in positions if p.has(colour, t)):
            found = None
    if found is None and (at, az) != (t, z):
        found = _seamless_positions(cat, well, positions, t, z, level, k, cancel, ref)
    if found is None:
        return None
    present, pos, matched, pairs, shape, xy0, matched_on = found
    if not pairs:
        return None
    shade_fn, shade_words = _shader(cat, colour, shading, [well], t, z, cancel, skip=skip)
    tiles, keep = [], []
    imgs = _many(lambda q: read_plane(q, colour, t, z, level) if q.has(colour, t) else None,
                 present, cancel)
    for i, (p, img) in enumerate(zip(present, imgs)):
        _check(cancel)
        if img is None:
            continue
        if shade_fn is not None:
            img = _fix_tile(shade_fn, img, cat, p, t, z, level)
        if k > 1:
            img = _resize(img, max(img.shape[1] // k, 1), max(img.shape[0] // k, 1))
        if img.shape != shape:
            continue
        tiles.append(img)
        keep.append(i)
    if len(tiles) < 2:
        return None
    stop = (lambda: bool(cancel.is_set())) if hasattr(cancel, 'is_set') else cancel
    # (tiles each flattened on their own differ by one factor each, not by
    # slopes: ``seamless.level(constants_only=)``)
    # (playing: the levelling found once for this well, colour and size)
    mkey = (well, colour, _zkey(z), int(level), int(k), at, az, tuple(keep), skip,
            id(shade_fn) if callable(shade_fn) else str(shading), ref)
    models = cat.__dict__.setdefault('_level_models', {})
    model = models.get(mkey) if reuse_levels else None
    if model is None:
        model = seamless.solve(tiles, pos[keep], do_register=False, cancel=stop,
                               flat_tiles=bool(getattr(shade_fn, 'flat_tiles', False)))
        if len(models) > 256:
            models.clear()
        models[mkey] = model
    model.matched, model.pairs = matched, pairs
    _check(cancel)
    img = seamless.blend(tiles, model, cancel=stop)
    _check(cancel)
    ox, oy = model.origin()
    by_pos = {id(present[i]): model.xy[n] for n, i in enumerate(keep)}
    h, w = shape
    # Tiles without a picture keep their stage place (moved as the first one).
    first = keep[0]
    shift = model.xy[0] - xy0[first]
    rects = []
    for p, (lx, ly, lw, lh) in zip(positions, lay):
        q = by_pos.get(id(p))
        if q is None:
            q = (lx / f + shift[0], ly / f + shift[1])
        rects.append(TileRect(group=p.group, site=p.site, x=float(q[0] - ox),
                              y=float(q[1] - oy), w=float(w), h=float(h), x_um=p.x_um,
                              y_um=p.y_um, xy_known=p.xy_known,
                              missing=id(p) not in by_pos))
    p0 = positions[0]
    origin = (lay[0][0] - rects[0].x * f, lay[0][1] - rects[0].y * f)
    how = (f'as one picture: {matched_on}; {colour} levelled on its own: '
           f'{model.summary()}' + (f', level {level}' if level else '')
           + (f', reduced {k}x' if k > 1 else '') + (f'; {shade_words}' if shade_words else ''))
    m = Mosaic(image=img, tiles=rects, px_scale=f, origin_px=origin,
               ref=(p0.x_um, p0.y_um, p0.um), how=how, level=level, A=None)
    m.model = model
    m.matched_on = matched_on
    return m


RESTITCH_Z = ('all', 'max')


def restitch_name(group: str, t: int, z='all') -> str:
    """The file name (without extension) of a well stitched as one picture
    at timepoint ``t`` (from 0): every plane, their maximum ('max') or one
    plane (its number from 0)."""
    tag = '' if z == 'all' else '_max' if z == 'max' else f'_z{int(z) + 1:02d}'
    return f'{_clean(group)}_stitched{tag}_t{int(t) + 1:04d}'


def restitch_run(cat: Catalogue, groups=None, timepoints=None, colours=None,
                 level: int = 0, out_dir: str | None = None,
                 max_pixels: float = FILE_PIXELS, status_cb=None, cancel=None, *,
                 selection: Selection | None = None, z='all',
                 overwrite: bool = False, ref=None) -> list[str]:
    """Every well (all, or ``groups``) of a run stitched as one picture at
    every timepoint (all, or ``timepoints``, counted from 0), all its colours
    and z planes in ONE file each with the colours' own look-up tables:
    ``<out_dir>/<well>_stitched_t####.tiff`` (default ``<folder>/
    stitched_seamless``) and ``<same name>.json`` (how it was made, per
    colour). Files that exist are left (a run cut short carries on) unless
    ``overwrite``. The originals are never changed. Returns the paths written.

    ``selection``: its rejected wells, tiles, timepoints, colours and z
    planes are left out (and recorded in the ``.json``: a picture made
    without some tiles says so). ``z``: 'all' (every plane not rejected),
    'max' (ONE plane, the maximum projection of the planes not rejected:
    ``<well>_stitched_max_t####.tiff``) or a plane's number from 0
    (``<well>_stitched_z##_t####.tiff``). The tiles of every plane and colour
    of a file lie where the middle plane's overlaps put them."""
    import online_processing as op
    sel = selection if selection is not None else Selection()
    groups = sel.groups(list(cat.groups) if groups is None else list(groups))
    out_dir = out_dir or output_dir(cat, SEAMLESS_OUT)
    os.makedirs(out_dir, exist_ok=True)
    sources = _sources(cat)
    if z not in RESTITCH_Z:
        z = int(z)
    written, kept_other = [], 0
    for g in groups:
        gone = sel.tiles_of(g)
        ps = [p for p in cat.groups[g].positions.values() if p.site not in gone]
        if len(ps) < 2:
            continue
        cols = [c for c in sel.keep_colours(colours or cat.colours)
                if any(c in p.colours for p in ps)]
        ts = sorted({t for p in ps for t in p.parts})
        if timepoints is not None:
            ts = [t for t in ts if t in set(int(v) for v in timepoints)]
        ts = sel.timepoints(ts)
        for t in ts:
            _check(cancel)
            name = restitch_name(g, t, z)
            path = os.path.join(out_dir, name + '.tiff')
            side = os.path.join(out_dir, name + '.json')
            if os.path.normcase(os.path.abspath(path)) in sources:
                raise ValueError(f'{path} is one of the data files: not written over')
            have = [c for c in cols if all(p.has(c, t) for p in ps)]
            n_all = max((p.n_z(c) for p in ps for c in have), default=1)
            used = sel.z_planes(n_all) if n_all > 1 else [0]
            if z == 'all':
                zlist = list(used)
            elif z == 'max':
                zlist = [tuple(used) if len(used) > 1 else used[0]]
            else:
                zlist = [min(max(int(z), 0), n_all - 1)]
            rejected = {'tiles': list(gone),
                        'z_planes': [v + 1 for v in sorted(sel.z) if v < n_all]
                        if n_all > 1 and z in RESTITCH_Z else [],
                        'colours': sorted(c for c in sel.colours if c in cat.colours)}
            if os.path.exists(path) and os.path.exists(side) and not overwrite:
                was = _load_json(side).get('rejected') or {'tiles': [], 'z_planes': [],
                                                           'colours': []}
                if was != rejected:
                    kept_other += 1
                    if status_cb is not None:
                        status_cb(f'{name}.tiff is there already, made with other '
                                  f'rejections: left as it is (choose "overwritten" to '
                                  f'make it again)')
                continue
            if not have:
                if status_cb is not None:
                    status_cb(f'{g} t{t + 1}: not all tiles were taken; left out')
                continue
            if status_cb is not None:
                status_cb(f'Stitching {g}, timepoint {t + 1} ({", ".join(have)})...')
            mid = zlist[len(zlist) // 2]
            anchor = (t, mid if n_all > 1 else None)
            planes, hows, um = {}, {}, None
            for c in have:
                for k, zi in enumerate(zlist):
                    m = well_mosaic(cat, g, c, t, zi if n_all > 1 else None, level,
                                    method='seamless', max_pixels=max_pixels, cancel=cancel,
                                    exclude=gone, anchor=anchor, ref=ref)
                    planes[(k, c)] = m.image
                    um = m.um_per_px
                    if k == len(zlist) // 2:
                        hows[c] = m.how
            shapes = {v.shape for v in planes.values()}
            if len(shapes) != 1:
                raise ValueError(f'{g} t{t + 1}: the colours did not come out one size')
            hh, ww = next(iter(shapes))
            first = planes[(0, have[0])]
            ranges = {c: auto_range(planes[(len(zlist) // 2, c)]) for c in have}
            tmp = path + '.part'
            op.write_hyperstack(tmp, (planes[(k, c)] for k in range(len(zlist)) for c in have),
                                len(zlist), have, hh, ww, first.dtype, ranges=ranges,
                                um_per_px=um or 0.0,
                                info='Stitched as one picture (LumaViewPro seamless): '
                                     + '; '.join(f'{c}: {hows[c]}' for c in have))
            _swap(tmp, path)
            with open(side, 'w', encoding='utf-8') as fh:
                json.dump({'source': cat.root, 'group': g, 'timepoint': int(t) + 1,
                           'colours': have, 'z_planes': len(zlist), 'um_per_px': um,
                           'how': hows, 'z': z if z in RESTITCH_Z else int(z) + 1,
                           'z_planes_used': [[v + 1 for v in zi] if isinstance(zi, tuple)
                                             else zi + 1 for zi in zlist],
                           'tiles_used': [p.site for p in ps],
                           'complete': not gone, 'rejected': rejected},
                          fh, indent=1, default=str)
            written.append(path)
            del planes
    if status_cb is not None:
        status_cb(f'{len(written)} wells stitched as one picture, in {out_dir}'
                  + (f'; {kept_other} left that were made with other rejections'
                     if kept_other else ''))
    return written


def position_image(cat: Catalogue, group: str, site: str, colour: str, t: int = 0,
                   z=None, level: int = 0, shading: str = 'none', cancel=None):
    """One plane of one position (None when it has none), shading-corrected as
    asked."""
    p = cat.position(group, site)
    z = _zkey(z)
    img = read_plane(p, colour, t, z, level)
    if img is None:
        return None
    fn, _ = _shader(cat, colour, shading, [group], t, z, cancel)
    return fn(img) if fn is not None else img


def plate_overview(cat: Catalogue, colour: str, t: int = 0, z=None,
                   level: int | None = None, max_side: int = 4096, *,
                   labware=None, well_spacing_um: float | None = None,
                   groups=None, run: str | None = None, shading: str = 'none',
                   A=None, cancel=None, status_cb=None, exclude=None) -> Overview:
    """Every well's tiles at their stage positions on ONE picture of at most
    ``max_side`` pixels a side, so that the gaps and overlaps between wells
    and between tiles are as they were on the plate. Each tile is read at the
    coarsest stored level that is still at least as fine as the picture
    (``level`` forces one). Returns an ``Overview``: the picture, every tile's
    and every well's rectangle, and, with ``labware`` (a ``LabwareDef``, its
    name, or the run's own) or ``well_spacing_um``, each well's outline drawn
    about the middle of its tiles. ``exclude``: a ``Selection``, or group
    keys and (group, site) pairs: those wells and tiles keep their places
    and rectangles (marked ``rejected``) but are not read, and shading is
    not measured from them."""
    z = _zkey(z)
    gone, gone_wells = _rejected(exclude)
    if groups is None:
        if run is None and len(cat.runs) > 1:
            with_wells = [r for r in cat.runs if any(g.run == r and g.is_well
                                                     for g in cat.groups.values())]
            run = with_wells[0] if with_wells else next(iter(cat.runs))
        groups = [k for k, g in cat.groups.items() if run is None or g.run == run]
    positions = [p for k in groups for p in cat.groups[k].positions.values()]
    if not positions:
        raise ValueError('nothing to show')
    lay = _layout(positions, A)
    span = max(max(r[0] + r[2] for r in lay) - min(r[0] for r in lay),
               max(r[1] + r[3] for r in lay) - min(r[1] for r in lay))
    if level is not None:
        px_scale = float(2 ** int(level))
        if span / px_scale > max_side:
            px_scale = span / float(max_side)
    else:
        px_scale = max(span / float(max_side), 1.0)
    ref_um = positions[0].um

    def level_for(p):
        if level is not None:
            return int(level)
        s = px_scale * ref_um / p.um        # this position's pixels per output pixel
        k = 0
        while 2 ** (k + 1) <= s * 1.0001:
            k += 1
        return k

    def out(p):
        return p.group in gone_wells or (p.group, p.site) in gone

    skip = frozenset((p.group, p.site) for p in positions if out(p))
    shade_fn, shade_words = _shader(cat, colour, shading, groups, t, z, cancel, skip=skip)

    def read(p, lvl):
        if skip and out(p):
            return None
        img = read_plane(p, colour, t, z, lvl)
        if img is not None and shade_fn is not None:
            img = _fix_tile(shade_fn, img, cat, p, t, z, lvl)
        return img

    canvas, rects, origin = _assemble(positions, read, px_scale, level_for, A, cancel,
                                      status_cb, 'the plate')
    for r in rects:
        r.rejected = (r.group, r.site) in skip
    if all(r.missing for r in rects):
        if skip and all(r.rejected for r in rects):
            raise ValueError('every well is rejected')
        raise ValueError(f'no {colour} image at timepoint {int(t) + 1}')
    if labware is None and run is not None and run in cat.runs:
        labware = cat.runs[run].labware
    elif labware is None:
        labware = next((r.labware for r in cat.runs.values() if r.labware is not None), None)
    if isinstance(labware, str):
        labware = _labware_of({'labware_name': labware})
    wells = []
    um_out = ref_um * px_scale if A is None else None
    p0 = positions[0]
    fit = fit_plate(cat, run if run in cat.runs else None) if um_out else None

    def to_px(x_um, y_um):
        return (((x_um - p0.x_um) / ref_um - origin[0]) / px_scale,
                ((y_um - p0.y_um) / ref_um - origin[1]) / px_scale)
    for k in groups:
        g = cat.groups[k]
        mine = [r for r in rects if r.group == k]
        if not mine:
            continue
        x0 = min(r.x for r in mine)
        y0 = min(r.y for r in mine)
        x1 = max(r.x + r.w for r in mine)
        y1 = max(r.y + r.h for r in mine)
        outline = None
        if g.is_well and um_out:
            cx = sum(r.centre[0] for r in mine) / len(mine)
            cy = sum(r.centre[1] for r in mine) / len(mine)
            if labware is not None and getattr(labware, 'rows', 1) * getattr(labware, 'cols', 1) > 1:
                ow = 1000.0 * float(labware.well_size_x_mm) / um_out
                oh = 1000.0 * float(labware.well_size_y_mm) / um_out
                outline = (cx, cy, ow, oh, getattr(labware, 'shape', 'round'))
            elif well_spacing_um:
                s = float(well_spacing_um) / um_out
                outline = (cx, cy, s, s, 'square')
        name = g.name
        if fit is not None and g.is_well and well_rc(g.name) is not None:
            true = fit.true_name(g.name)
            rc = well_rc(true)
            if rc is not None and rc[0] < fit.rows and rc[1] < fit.cols:
                ccx, ccy = to_px(*fit.centre_um(*rc))
                outline = (ccx, ccy, fit.size_x_um / um_out, fit.size_y_um / um_out,
                           fit.shape)
            if true != g.name:
                name = f'{true} (files: {g.name})'
        wells.append(WellRect(name=name, x=x0, y=y0, w=x1 - x0, h=y1 - y0,
                              outline=outline, key=k, rejected=k in gone_wells))
    # Every well of the plate, under its name on the plate.
    grid = []
    if fit is not None:
        imaged = {}
        for k in groups:
            g = cat.groups[k]
            if g.is_well and well_rc(g.name) is not None:
                imaged[fit.true_name(g.name)] = g.name
        for r in range(fit.rows):
            for c in range(fit.cols):
                nm = _well_name(r, c)
                cx, cy = to_px(*fit.centre_um(r, c))
                fname = imaged.get(nm, '')
                grid.append(GridWell(name=nm, row=r, col=c, cx=cx, cy=cy,
                                     w=fit.size_x_um / um_out, h=fit.size_y_um / um_out,
                                     shape=fit.shape, imaged=nm in imaged,
                                     file_name=fname if fname != nm else ''))
    n = sum(1 for r in rects if not r.missing)
    how = (f'{len(wells)} wells / groups, {n} tiles at their stage positions, '
           f'{ref_um * px_scale:.2f} um per pixel' + (f'; {shade_words}' if shade_words else '')
           + (f'; {len(skip)} rejected tiles left out' if skip else '')
           + (f'; {_z_words(z)}' if _z_words(z) else ''))
    if fit is not None and fit.words:
        how += '; ' + fit.words
    return Overview(image=canvas.result(), tiles=rects, px_scale=px_scale, origin_px=origin,
                    ref=(p0.x_um, p0.y_um, p0.um), how=how,
                    level=level if level is not None else -1, A=A, wells=wells,
                    grid=grid, plate_note=fit.words if fit is not None else '')


# ---------------------------------------------------------------- display

WELL_INNER = 0.6        # of a well's picture, about its middle: what sets black and white


def auto_range(img: np.ndarray, low: float = 0.5, high: float = 99.8,
               ignore_zero: bool = True, inner: float | None = None) -> tuple[float, float]:
    """Black and white points from the picture's percentiles (on a sample of
    about a million samples; the empty zeros between tiles left out).
    ``inner``: only this share of the picture about its middle is looked at
    (a well's picture, ``WELL_INNER``: its walls and the plastic around it
    are far darker and brighter than anything in the well, and set from
    them the specimen had a small part of the range, "lost a lot of
    definition", owner, 2026-12-23)."""
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=-1)
    if inner and 0 < inner < 1 and min(a.shape[:2]) >= 32:
        h, w = a.shape[:2]
        dy, dx = int(h * (1 - inner) / 2), int(w * (1 - inner) / 2)
        part = a[dy:h - dy, dx:w - dx]
        if np.count_nonzero(part) >= 0.25 * part.size:
            a = part
    step = max(int(math.sqrt(a.size / 1e6)), 1)
    s = a[::step, ::step].ravel()
    if ignore_zero:
        nz = s[s != 0]
        if nz.size:
            s = nz
    if s.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(s.astype(np.float32), (low, high))
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def well_inner(cat: 'Catalogue', group) -> float | None:
    """``WELL_INNER`` for a group that is a well, else None (``auto_range``)."""
    g = cat.groups.get(group)
    return WELL_INNER if g is not None and g.is_well else None


def to_8bit(img: np.ndarray, lo: float, hi: float, gamma: float = 1.0) -> np.ndarray:
    """``img`` from ``lo`` (black) to ``hi`` (white) as 8-bit."""
    a = np.asarray(img)
    if a.dtype in (np.uint8, np.uint16) and a.size > 65536:
        # The same through a table of every value there is (several times
        # as fast: the brightness sliders redraw a whole well).
        table = to_8bit(np.arange(256 if a.dtype == np.uint8 else 65536, dtype=np.float32),
                        lo, hi, gamma)
        return table[a]
    a = np.asarray(img, dtype=np.float32)
    g = np.clip((a - float(lo)) / max(float(hi) - float(lo), 1e-6), 0.0, 1.0)
    if gamma != 1.0:
        g = g ** (1.0 / float(gamma))
    return (g * 255.0 + 0.5).astype(np.uint8)


def tint_of(colour: str) -> tuple[float, float, float]:
    """A channel's colour by its name: grey for BF, PC, DF (and other names
    of transmitted light), blue, green, red for those lights
    (``well_file.rgb_of``), grey for a name it does not know."""
    c = str(colour).upper()
    if c in TINTS:
        return TINTS[c]
    return tuple(well_file.rgb_of(colour))


def known_colour(name: str) -> bool:
    """True when the channel's colour follows from its name (it is never
    taken from where it lies in a file)."""
    return str(name).upper() in TINTS or well_file.channel_key(name) is not None


# Display curves (the view only; files keep their values): gamma > 1 lifts
# the dim parts, for images with a wide range (extended dynamic range).
CURVES = {'Linear': 1.0, 'Gamma 1.8': 1.8, 'Gamma 3 (wide range)': 3.0}


def colourize(img: np.ndarray, lo: float, hi: float, tint=None,
              gamma: float = 1.0) -> np.ndarray:
    """A grey picture as RGB (8-bit) in its colour's tint."""
    g = to_8bit(img, lo, hi, gamma)
    tint = tint or (1.0, 1.0, 1.0)
    # (each of the 256 greys times the tint, looked up: the same numbers as
    # multiplying every pixel, several times as fast)
    grey = np.arange(256, dtype=np.float32)
    return np.stack([np.clip(grey * float(c) + 0.5, 0, 255).astype(np.uint8)[g]
                     for c in tint], axis=-1)


def composite(planes: dict, ranges: dict, tints: dict | None = None,
              transmitted_share: float | None = None,
              gamma: float = 1.0) -> np.ndarray:
    """Several colours of one place as ONE RGB picture (8-bit) that cannot
    saturate (``well_file.composite_weights``: for each of red, green and
    blue the channels adding to it sum to its white point at most): the
    transmitted-light channels (BF, PC, DF) in grey, sharing their part,
    fluorescence in its tint. Pictures of different sizes are cut to the
    smallest."""
    planes = {k: np.asarray(v) for k, v in planes.items() if v is not None}
    if not planes:
        raise ValueError('no picture')
    h = min(v.shape[0] for v in planes.values())
    w = min(v.shape[1] for v in planes.values())
    tint = {ch: tuple((tints or {}).get(ch) or tint_of(ch)) for ch in planes}
    share = well_file.TRANSMITTED_SHARE if transmitted_share is None else transmitted_share
    weights = well_file.composite_weights(list(planes), tint, share)
    acc = [None, None, None]            # red, green, blue: each plane on its own (contiguous)
    grey = np.arange(256, dtype=np.float32)
    for ch, img in planes.items():
        lo, hi = ranges.get(ch) or auto_range(img)
        g8 = np.ascontiguousarray(to_8bit(img[:h, :w], lo, hi, gamma))
        # (each of the 256 greys' share of red, green and blue looked up:
        # the same numbers as multiplying every pixel, several times faster)
        scaled = grey * np.float32(weights[ch] / 255.0)
        for k in range(3):
            if tint[ch][k]:
                table = scaled * np.float32(tint[ch][k])
                part = cv2.LUT(g8, table) if cv2 is not None else table[g8]
                if acc[k] is None:
                    acc[k] = part.astype(np.float32, copy=True)
                else:
                    acc[k] += part
    out = np.empty((h, w, 3), np.uint8)
    for k in range(3):
        if acc[k] is None:
            out[..., k] = 0
            continue
        a = acc[k]
        np.clip(a, 0.0, 1.0, out=a)
        a *= 255.0
        a += 0.5
        out[..., k] = a.astype(np.uint8)
    return out


composite_of = composite      # (``process_run`` has a ``composite`` switch)


def draw_outlines(rgb: np.ndarray, rects, labels: bool = True,
                  colour=(255, 200, 0), wells=None) -> np.ndarray:
    """A copy of ``rgb`` with the tiles' (and wells') outlines and names drawn
    in (for an exported view). Needs OpenCV; without it the copy is plain."""
    out = np.ascontiguousarray(np.array(rgb, dtype=np.uint8, copy=True))
    if out.ndim == 2:
        out = np.repeat(out[..., None], 3, axis=-1)
    if cv2 is None:
        return out
    thick = max(int(round(max(out.shape[:2]) / 1500.0)), 1)
    size = max(max(out.shape[:2]) / 2500.0, 0.4)
    for r in rects or ():
        c = (128, 128, 128) if getattr(r, 'missing', False) else colour
        cv2.rectangle(out, (int(r.x), int(r.y)), (int(r.x + r.w) - 1, int(r.y + r.h) - 1),
                      c, thick)
        if labels and r.w > 40:
            cv2.putText(out, r.site, (int(r.x) + 3 * thick, int(r.y) + int(14 * size + 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, size * 0.6, c, max(thick, 1), cv2.LINE_AA)
    for wr in wells or ():
        if wr.outline is not None:
            cx, cy, ow, oh, shape = wr.outline
            if shape == 'round':
                cv2.ellipse(out, (int(cx), int(cy)), (int(ow / 2), int(oh / 2)), 0, 0, 360,
                            (0, 160, 255), thick)
            else:
                cv2.rectangle(out, (int(cx - ow / 2), int(cy - oh / 2)),
                              (int(cx + ow / 2), int(cy + oh / 2)), (0, 160, 255), thick)
        if labels:
            cv2.putText(out, wr.name, (int(wr.x), max(int(wr.y) - 4, int(20 * size))),
                        cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick + 1,
                        cv2.LINE_AA)
    return out


# ------------------------------------------------------- post-processing

def _clean(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9_-]+', '_', str(text)).strip('_') or 'image'


def output_dir(cat: Catalogue, kind: str) -> str:
    return os.path.join(cat.root, kind)


def _write_tiff(path: str, img: np.ndarray, um_per_px: float | None = None,
                description: dict | None = None) -> None:
    if tifffile is None:
        raise RuntimeError('writing TIFFs needs the tifffile package')
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    kw: dict = {}
    if um_per_px and um_per_px > 0 and img.ndim == 2:
        kw['resolution'] = (1e4 / um_per_px, 1e4 / um_per_px)
        kw['resolutionunit'] = 'CENTIMETER'
    if description:
        kw['description'] = json.dumps(description, default=str)
    tmp = path + '.part'
    import well_file
    colour = (description or {}).get('colour') or well_file.channel_of_name(path)
    if img.ndim == 2 and colour:
        # One colour: with its look-up table (opens green / red / blue / grey).
        well_file.write_plane(tmp, img, colour, um_per_px,
                              json.dumps(description, default=str) if description else '')
    else:
        tifffile.imwrite(tmp, img, photometric='rgb' if img.ndim == 3 else 'minisblack',
                         metadata=None, **kw)
    _swap(tmp, path)


def _sources(cat: Catalogue) -> set:
    out = set()
    for p in cat.positions():
        for lst in p.parts.values():
            for src, _k, _t in lst:
                if isinstance(src, _IndexFile):
                    out.add(os.path.normcase(os.path.abspath(src.path)))
                else:
                    out.update(os.path.normcase(os.path.abspath(v)) for v in src.paths.values())
    return out


def _guard(cat: Catalogue, path: str) -> None:
    """Never over a file the catalogue reads."""
    if os.path.normcase(os.path.abspath(path)) in _sources(cat):
        raise ValueError(f'{path} is one of the data files: not written over')


def stitch_to_files(cat: Catalogue, colours, groups=None, t: int = 0, z=None,
                    level: int = 0, method: str = 'auto', shading: str = 'none',
                    out_dir: str | None = None, max_pixels: float = FILE_PIXELS,
                    status_cb=None, cancel=None,
                    selection: Selection | None = None) -> list[str]:
    """Each well (all, or ``groups``) stitched and written as
    ``<out_dir>/<well>_<colour>_t####_z##.tiff`` (default out_dir
    ``<folder>/viewer_stitched``), with ``<same name>.json``: how it was made
    and every tile's rectangle. Returns the paths written. ``selection``:
    its rejected wells, colours and tiles are left out (the ``.json`` names
    the tiles left out); ``z`` may be several planes (their maximum,
    ``_zmax`` in the name)."""
    if isinstance(colours, str):
        colours = [colours]
    sel = selection if selection is not None else Selection()
    colours = sel.keep_colours(colours)
    groups = sel.groups(list(cat.groups) if groups is None else list(groups))
    z = _zkey(z)
    out_dir = out_dir or output_dir(cat, STITCH_OUT)
    sources = _sources(cat)
    written = []
    for gi, g in enumerate(groups):
        for colour in colours:
            _check(cancel)
            if status_cb is not None:
                status_cb(f'Stitching {g} {colour} ({gi + 1} of {len(groups)})...')
            gone = sel.tiles_of(g)
            if not any(p.has(colour, t) for p in cat.groups[g].positions.values()
                       if p.site not in gone):
                continue
            m = well_mosaic(cat, g, colour, t, z, level, method=method, shading=shading,
                            max_pixels=max_pixels, cancel=cancel, status_cb=status_cb,
                            exclude=gone)
            n_z = max(p.n_z(colour) for p in cat.groups[g].positions.values())
            if isinstance(z, tuple):
                zi, ztag = [v + 1 for v in z if v < n_z], 'max'
            else:
                zi = (n_z // 2 if z is None else min(int(z), n_z - 1)) + 1
                ztag = f'{zi:02d}'
            name = f'{_clean(g)}_{_clean(colour)}_t{int(t) + 1:04d}_z{ztag}'
            path = os.path.join(out_dir, name + '.tiff')
            if os.path.normcase(os.path.abspath(path)) in sources:
                raise ValueError(f'{path} is one of the data files: not written over')
            record = {'source': cat.root, 'group': g, 'colour': colour,
                      'timepoint': int(t) + 1, 'z_plane': zi, 'how': m.how,
                      'um_per_px': m.um_per_px, 'level': m.level,
                      'tiles': [{'site': r.site, 'x': round(r.x, 2), 'y': round(r.y, 2),
                                 'w': round(r.w, 2), 'h': round(r.h, 2), 'x_um': r.x_um,
                                 'y_um': r.y_um, 'position_recorded': r.xy_known,
                                 'missing': r.missing} for r in m.tiles]}
            if gone:
                record['complete'] = False
                record['rejected'] = {'tiles': list(gone)}
                for entry, r in zip(record['tiles'], m.tiles):
                    entry['rejected'] = r.rejected
            _write_tiff(path, m.image, m.um_per_px, {'lumaviewpro_viewer': 'stitched',
                                                     'how': m.how})
            with open(os.path.join(out_dir, name + '.json'), 'w', encoding='utf-8') as f:
                json.dump(record, f, indent=1, default=str)
            written.append(path)
    if status_cb is not None:
        status_cb(f'{len(written)} stitched pictures written to {out_dir}')
    return written


def shading_correct_to_files(cat: Catalogue, colour: str, groups=None,
                             method: str = 'tiles', timepoints=None, model=None,
                             strength: float = 1.0, out_dir: str | None = None,
                             status_cb=None, cancel=None,
                             selection: Selection | None = None) -> dict:
    """A shading-corrected copy of every plane of ``colour`` (of the wells /
    groups asked, the timepoints asked, all z planes), as single-page TIFFs
    ``<out_dir>/<group>/<group>_<site>_<colour>_t####_z##.tiff`` (default
    out_dir ``<folder>/viewer_shading/<method>``), with ``shading.json`` and
    the gain map (``gain_<colour>.npy``). The originals are never changed.

    ``method``: 'tiles' (``shading_models.from_tiles`` on the tiles, Quark's
    pattern when installed), 'basic' (Quark's BaSiC flat field) or 'flatten'
    (each plane flattened from itself by Quark, ``model`` / ``strength``).
    ``selection``: its rejected wells, tiles, timepoints and z planes are
    neither used to measure the shading nor written."""
    import shading_models
    sel = selection if selection is not None else Selection()
    groups = sel.groups(list(cat.groups) if groups is None else list(groups))
    skip = sel.pairs()
    out_dir = out_dir or os.path.join(output_dir(cat, SHADING_OUT), method)
    ps = [p for p in cat.positions(groups) if colour in p.colours
          and (p.group, p.site) not in skip]
    if not ps:
        raise ValueError(f'no {colour} images')
    t_all = sorted({t for p in ps for t in p.parts})
    ts = sel.timepoints(t_all if timepoints is None else [int(t) for t in timepoints])
    if not ts:
        raise ValueError('every timepoint is rejected')
    gain, how = None, ''
    if method == 'tiles':
        gain, how = measure_gain(cat, colour, groups, ts[0], cancel=cancel, skip=skip)
    elif method == 'basic':
        if not quark_stitch.available():
            raise quark_stitch.QuarkUnavailable(quark_stitch.why_unavailable())
        gain, how = measure_basic(cat, colour, groups, ts[0], cancel=cancel, skip=skip)
    elif method == 'flatten':
        if not quark_stitch.available():
            raise quark_stitch.QuarkUnavailable(quark_stitch.why_unavailable())
        how = 'each plane flattened from itself (Quark field flattening'
        how += f', {quark_stitch.FLAT_LABELS.get(model, "automatic")})'
    else:
        raise ValueError("method must be 'tiles', 'basic' or 'flatten'")
    os.makedirs(out_dir, exist_ok=True)
    if gain is not None:
        np.save(os.path.join(out_dir, f'gain_{_clean(colour)}.npy'), gain)
    sources = _sources(cat)
    def planes_of(p):
        n = p.n_z(colour)
        return sel.z_planes(n) if n > 1 else [0]

    total = sum(len(planes_of(p)) for p in ps for t in ts if t in p.parts)
    done = 0
    files = []
    for p in ps:
        g = cat.groups[p.group]
        for t in ts:
            if t not in p.parts:
                continue
            for zi in planes_of(p):
                _check(cancel)
                img = p.read(colour, t, zi, 0)
                if img is None:
                    continue
                if gain is not None:
                    fixed = shading_models.divide(img, gain)
                else:
                    fixed = _flatten(img, model, strength)
                name = (f'{_clean(g.name)}_{_clean(p.site)}_{_clean(colour)}'
                        f'_t{t + 1:04d}_z{zi + 1:02d}.tiff')
                path = os.path.join(out_dir, _clean(g.key), name)
                if os.path.normcase(os.path.abspath(path)) in sources:
                    raise ValueError(f'{path} is one of the data files: not written over')
                _write_tiff(path, fixed, p.um_per_px)
                files.append(os.path.relpath(path, out_dir))
                done += 1
                if status_cb is not None and done % 10 == 0:
                    status_cb(f'Shading correction {colour}: {done} of {total} planes...')
    record = {'format': 'lvp-viewer-shading-1', 'source': cat.root, 'colour': colour,
              'method': method, 'how': how, 'groups': groups,
              'timepoints': [t + 1 for t in ts], 'planes': done, 'files': files}
    if not sel.empty:
        record['rejected'] = sel.to_json()['rejected']
    with open(os.path.join(out_dir, 'shading.json'), 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=1)
    record['out_dir'] = out_dir
    if status_cb is not None:
        status_cb(f'{done} {colour} planes shading-corrected ({how}) -> {out_dir}')
    return record


def view_data(cat: Catalogue, mode: str, colours, t: int = 0, z=None, *,
              group: str = '', site: str = '', level: int | None = None,
              method: str = 'auto', shading: str = 'none', run: str | None = None,
              selection: Selection | None = None, max_side: int = 4096, anchor=None,
              cancel=None, status_cb=None):
    """The planes of what the window shows in ``mode`` ('plate': the plate
    overview; 'well': the well ``group`` stitched; 'image': the position
    ``site`` of ``group``), one per colour, at timepoint ``t`` and plane ``z``
    (several planes: their maximum), with the selection's rejected tiles and
    wells left out. Returns (geometry: an ``Overview``, a ``Mosaic`` or None;
    ``{colour: picture}``); a colour that has nothing there is left out."""
    sel = selection if selection is not None else Selection()
    geometry, raw, why = None, {}, None
    shadings = shading if isinstance(shading, dict) else None
    for c in colours:
        _check(cancel)
        if shadings is not None:        # {colour: gain map, or None}
            shading = shadings.get(c)
            shading = 'none' if shading is None else shading
        try:
            if mode == 'plate':
                g = plate_overview(cat, c, t, z, level, max_side, run=run, shading=shading,
                                   exclude=sel, cancel=cancel, status_cb=status_cb)
                img = g.image
            elif mode == 'well':
                g = well_mosaic(cat, group, c, t, z, level, method=method, shading=shading,
                                max_pixels=float(max_side) * max_side, cancel=cancel,
                                status_cb=status_cb, exclude=sel.tiles_of(group),
                                anchor=anchor)
                img = g.image
            elif mode == 'image':
                g = None
                img = position_image(cat, group, site, c, t, z, level or 0, shading, cancel)
            else:
                raise ValueError("mode must be 'plate', 'well' or 'image'")
        except Cancelled:
            raise
        except ValueError as e:
            why = e
            continue
        if img is None:
            continue
        geometry = geometry or g
        raw[c] = img
    if not raw and why is not None:
        raise why
    return geometry, raw


def view_rgb(raw: dict, ranges: dict | None = None, tints: dict | None = None,
             gamma: float = 1.0) -> np.ndarray:
    """``{colour: picture}`` as ONE 8-bit RGB picture, as the window shows it:
    one colour in its tint, several as a composite; black and white points
    from ``ranges`` (a colour without one: from its own percentiles), on the
    curve ``gamma`` (``CURVES``; 1 = linear)."""
    planes = {c: np.asarray(a) for c, a in raw.items() if a is not None}
    if not planes:
        raise ValueError('no picture')
    ranges = dict(ranges or {})
    tints = tints or {}
    if len(planes) == 1:
        c, img = next(iter(planes.items()))
        if img.ndim == 3:
            if img.dtype != np.uint8:
                img = to_8bit(img[..., :3], 0.0, display_top(img))
            return np.ascontiguousarray(img[..., :3]).astype(np.uint8)
        lo, hi = ranges.get(c) or auto_range(img)
        return colourize(img, lo, hi, tints.get(c) or tint_of(c), gamma)
    grey = {c: a for c, a in planes.items() if a.ndim == 2}
    for c, a in grey.items():
        if c not in ranges:
            ranges[c] = auto_range(a)
    return composite(grey, ranges, {c: v for c, v in tints.items() if v}, gamma=gamma)


def time_of(cat: Catalogue, t: int, group: str | None = None, site: str | None = None):
    """Seconds since the run started at which timepoint ``t`` (from 0) was
    taken: as recorded with the frames of ``site`` (else the first position)
    of ``group`` (else the first group), else from the run's interval; None
    when neither is recorded."""
    g = cat.groups.get(group) if group else None
    if g is None:
        g = next((v for v in cat.groups.values() if v.positions), None)
    if g is None:
        return None
    s = site if site in g.positions else next(iter(g.positions), None)
    if s is None:
        return None
    try:
        v = position_info(cat, g.key, s, t).get('time_s')
    except Exception:
        v = None
    if v is not None:
        return float(v)
    try:
        interval = run_info(cat, group=g.key).get('interval_s')
    except Exception:
        interval = None
    return float(interval) * int(t) if interval else None


def picture_planes(pic, colours, t: int = 0, z=0, level: int = 0) -> dict:
    """``{colour: plane}`` of a ``Picture`` (several z: their maximum)."""
    raw = {}
    for c in colours:
        if isinstance(z, tuple):
            img = None
            for zi in z:
                a = pic.read(c, t, zi, level)
                img = a if img is None else np.maximum(img, a)
        else:
            img = pic.read(c, t, z or 0, level)
        if img is not None:
            raw[c] = img
    return raw


def stamp_clock(seconds: float) -> str:
    """Elapsed time for a video's time stamp: HH:MM:SS (days in front when
    there are any; tenths under a minute of a fast recording)."""
    s = max(float(seconds), 0.0)
    if s >= 86400:
        return f'{int(s // 86400)} d {int(s % 86400 // 3600):02d}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}'
    return f'{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}'


def video_name(what: str, colours, axis: str = 't') -> str:
    """The name of a video file: what is shown, its colours, 'z' for a
    fly-through."""
    return (_clean(what) + ('_' + '+'.join(_clean(c) for c in colours if c) if any(colours)
                            else '') + ('_z' if axis == 'z' else ''))


def video_frames(cat: Catalogue | None, view: dict, steps, draw: dict | None = None,
                 picture=None, cancel=None, status_cb=None):
    """The frames of a video, made ONE AT A TIME (a generator of 8-bit RGB
    pictures, all of one size): what the window shows (``view``: 'mode'
    'plate' / 'well' / 'image', or anything with ``picture`` given; 'group',
    'site', 'colours', 'level', 'method', 'shading', 'run', 'selection',
    'max_side', for a picture 'plevel') at each of ``steps``, a list of
    (timepoint, z) (z as ``well_mosaic`` takes it).

    ``draw``: 'ranges' ({colour: (black, white)}, the same for every frame;
    a colour without one, or all with 'auto' set, from each frame's own
    percentiles), 'tints', 'crop' (x0, y0, x1, y1 in the picture's pixels),
    'size' (``video_tools.fit_size``'s target), 'stamp' ('time', 'z' or ''),
    'corner', 'title', 'bar' (a scale bar; needs the pixel size: the
    geometry's, else 'um_per_px'), 'bar_corner', 'times' ({timepoint:
    seconds}; without it they are read from the run, ``time_of``).
    The tiles of a well lie in every frame where the first frame's overlaps
    put them. A step with nothing to show is left out (and said)."""
    import video_tools as vt
    draw = dict(draw or {})
    sel = view.get('selection') or Selection()
    colours = [c for c in view.get('colours') or [''] if c or picture is not None]
    mode = view.get('mode', 'well')
    steps = list(steps)
    anchor = steps[0] if steps and mode == 'well' and picture is None else None
    ranges = {} if draw.get('auto') else dict(draw.get('ranges') or {})
    times = draw.get('times') or {}
    size = None
    made = 0
    for i, (t, z) in enumerate(steps):
        _check(cancel)
        if status_cb is not None:
            status_cb(f'Video: frame {i + 1} of {len(steps)}...')
        try:
            if picture is not None:
                geometry = None
                raw = picture_planes(picture, colours or picture.channels[:1], t, z,
                                     int(view.get('plevel', 0)))
            else:
                geometry, raw = view_data(
                    cat, mode, colours, t, z, group=view.get('group', ''),
                    site=view.get('site', ''), level=view.get('level'),
                    method=view.get('method', 'auto'), shading=view.get('shading', 'none'),
                    run=view.get('run'), selection=sel,
                    max_side=int(view.get('max_side', 4096)), anchor=anchor, cancel=cancel)
            if not raw:
                raise ValueError('nothing to show')
            if not draw.get('auto'):
                for c, a in raw.items():        # fixed from the first frame on
                    if c not in ranges and a.ndim == 2:
                        ranges[c] = auto_range(a)
            rgb = view_rgb(raw, ranges, draw.get('tints'))
        except Cancelled:
            raise
        except (ValueError, KeyError, OSError) as e:
            if status_cb is not None:
                status_cb(f'Video: timepoint {int(t) + 1} left out ({e})')
            continue
        um = float(geometry.um_per_px) if geometry is not None and geometry.ref[2] > 0 \
            and draw.get('um_per_px') else draw.get('um_per_px')
        frame = vt.crop(rgb, draw.get('crop'))
        if size is None:
            size = vt.fit_size(frame.shape[1], frame.shape[0], draw.get('size'))
        scale = size[0] / float(frame.shape[1])
        frame = vt.conform(frame, size)
        if draw.get('bar') and um:
            frame = vt.draw_scale_bar(frame, um / scale, draw.get('bar_corner', 'br'))
        words = [str(draw['title'])] if draw.get('title') else []
        if draw.get('stamp') == 'time':
            when = times.get(t)
            if when is None and picture is not None and getattr(picture, 'interval_s', None):
                when = float(picture.interval_s) * int(t)
            elif when is None and cat is not None and picture is None:
                when = time_of(cat, t, view.get('group') or None, view.get('site') or None)
            words.append(stamp_clock(when) if when is not None else f't {int(t) + 1}')
        elif draw.get('stamp') == 'z':
            words.append('z max' if isinstance(z, tuple) else f'z {int(z or 0) + 1}')
        if words:
            frame = vt.stamp(frame, '   '.join(words), draw.get('corner', 'tl'))
        made += 1
        yield frame
    if not made:
        raise ValueError('no frame could be made')


# ------------------------------------------------------------ processing
#
# A run processed into a NEW folder somewhere else (owner's wish,
# 2026-12-14): every well stitched as one picture at every timepoint, with
# one flat field per colour divided out first, the colours with their
# look-up tables; and videos of wells. Wells stay single entities: nothing
# here puts several wells into one picture. The processed files go INSIDE
# the run's folder (owner's wish, 2026-12-22: raw and processed together),
# in a folder of their own, ``<run>/processed_<time>``; nothing is written
# anywhere else in the run, and never over the data.

PROCESSED_FILE = 'processing.json'
PROCESSED_FORMAT = 'lvp-processed-run-2'
PROCESSED_FORMATS = ('lvp-processed-run-1', PROCESSED_FORMAT)   # read
# The processed folder, in the order the work goes (the run itself is the data):
STITCHED_DIR = '1_stitched_flattened'      # <well>/<well>_t0001.tiff, every colour
SLICES_DIR = '2_composite_slices'          # t0001/<well>[_z01].tiff (z01/ for a stack)
TIMELAPSE_DIR = '3_timelapse_channels'     # <well>_<colour>_timelapse.tif, each colour
COMPOSITE_DIR = '4_composite_timelapse'    # <well>_composite_timelapse.tif (2+ colours)
VIDEO_DIR = 'videos'
PROCESSED_PREFIX = 'processed_'            # <run>/processed_<YYYYmmdd_HHMM>
VIDEO_SIDE = 2160           # a video frame is made from a picture about this size


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _inside(path: str, folder: str) -> bool:
    a, b = _norm(path), _norm(folder).rstrip('\\/')
    return a == b or a.startswith(b + os.sep)


def data_folders(cat: Catalogue) -> list[str]:
    """The folders that hold the data: every run's folder and the folder of
    every file that is read."""
    out = {_norm(r.path) for r in cat.runs.values() if r.path}
    out.update(os.path.dirname(s) for s in _sources(cat))
    if not out:
        out.add(_norm(cat.root))
    return sorted(out)


def run_folders(cat: Catalogue) -> list[str]:
    """The folder of every run (without runs: the folder opened): where a
    ``processed_<time>`` folder may be made."""
    out = {_norm(r.path) for r in cat.runs.values() if r.path}
    if not out and cat.root and os.path.isdir(cat.root):
        out.add(_norm(cat.root))
    return sorted(out)


def is_processed_dir(name: str) -> bool:
    """Whether a folder's name is that of processed files inside a run
    (``processed_<time>``): never read as data."""
    return str(name).lower().startswith(PROCESSED_PREFIX)


def processed_place(cat: Catalogue, path: str) -> str | None:
    """The run folder ``path`` belongs to as a place for processed files: the
    run's folder itself, or a ``processed_...`` folder directly in it (and
    anything inside that). None for everywhere else."""
    for top in run_folders(cat):
        if _norm(path) == top:
            return top
        if _inside(path, top):
            first = os.path.relpath(_norm(path), top).split(os.sep)[0]
            if is_processed_dir(first):
                return top
    return None


def check_destination(cat: Catalogue, dest: str) -> str:
    """``dest`` when new files may go there: a folder outside the data, a
    run's own folder (the processed files get a folder ``processed_<time>``
    in it), or such a processed folder. ValueError for a run's well / data
    folders and anything else inside a run."""
    if not dest or not str(dest).strip():
        raise ValueError('no folder chosen')
    dest = os.path.abspath(str(dest).strip().strip('"'))
    if processed_place(cat, dest) is not None:
        return dest
    for folder in data_folders(cat):
        if _inside(dest, folder):
            raise ValueError(f'{dest} is inside the original data ({folder}): choose the '
                             f'run\'s own folder (a folder {PROCESSED_PREFIX}<time> is made '
                             f'in it) or a folder outside the run')
    return dest


def processed_folders(run_dir: str) -> list[str]:
    """The processed folders inside a run's folder, oldest first."""
    try:
        names = sorted(os.listdir(run_dir))
    except OSError:
        return []
    return [os.path.join(run_dir, n) for n in names if is_processed_dir(n)
            and os.path.isfile(os.path.join(run_dir, n, PROCESSED_FILE))]


def run_of_groups(cat: Catalogue, groups=None, run: str | None = None) -> Run | None:
    if run is not None and run in cat.runs:
        return cat.runs[run]
    for g in groups or cat.groups:
        r = cat.runs.get(cat.groups[g].run) if g in cat.groups else None
        if r is not None:
            return r
    return next(iter(cat.runs.values()), None)


def processed_info(folder: str, cat: Catalogue | None = None, run: Run | None = None):
    """``processing.json`` of a processed folder (None when ``folder`` is not
    one, or, with ``cat`` / ``run``, not one of that run)."""
    path = os.path.join(str(folder), PROCESSED_FILE)
    if not os.path.isfile(path):
        return None
    doc = _load_json(path)
    if doc.get('format') not in PROCESSED_FORMATS:
        return None
    if cat is not None:
        src = (run or run_of_groups(cat)).path if (run or cat.runs) else cat.root
        if not _of_source(folder, doc, src):
            return None
    return doc


def _of_source(folder: str, doc: dict, source: str) -> bool:
    """Whether a processed folder is of the run in ``source``: the run it
    names, or the run it lies in (a run copied or moved with its processed
    folder inside names the place it was made at)."""
    return _norm(str(doc.get('source', ''))) == _norm(source) or (
        is_processed_dir(os.path.basename(str(folder).rstrip('\\/')))
        and _norm(os.path.dirname(str(folder).rstrip('\\/'))) == _norm(source))


def eta_text(seconds: float) -> str:
    s = max(float(seconds), 0.0)
    if s < 90:
        return f'about {int(round(s / 10.0)) * 10 or 10} s left'
    if s < 5400:
        return f'about {int(round(s / 60.0))} min left'
    return f'about {s / 3600.0:.1f} h left'


def process_gain(cat: Catalogue, colour: str, selection: Selection | None = None,
                 groups=None, cancel=None):
    """ONE flat field of ``colour`` for the whole run: measured from the
    kept tiles of all kept wells at the first kept timepoint that has the
    colour (``measure_gain``, measured only: Quark's shared pattern or the
    overlaps, never a surface guessed from each image). Returns (gain map,
    words), or (None, why) when nothing could be measured (not the light
    over a field, no light): the colour is then left as acquired. Kept with the catalogue."""
    sel = selection if selection is not None else Selection()
    groups = sel.groups(list(cat.groups) if groups is None else list(groups))
    skip = sel.pairs()
    ps = [p for p in cat.positions(groups) if (p.group, p.site) not in skip]
    ts = sel.timepoints(sorted({t for p in ps for t in p.parts if p.has(colour, t)}))
    if not ts:
        return None, f'no {colour} images kept'
    key = (colour, tuple(groups), ts[0], skip)
    failed = cat.__dict__.setdefault('_gain_refused', {})
    if key in failed:
        return None, failed[key]
    try:
        # (measured, never guessed: a curved surface fitted to each image's
        # background made the corners of a round well glow in the videos
        # of 18 Dec 2026)
        gain, how = measure_gain(cat, colour, groups, ts[0], None, cancel=cancel, skip=skip,
                                 guess=False)
    except Cancelled:
        raise
    except Exception as e:
        failed[key] = f'not corrected ({e})'
        return None, failed[key]
    return gain, f'{how}, from timepoint {ts[0] + 1}'


def process_petals(cat: Catalogue, colour: str, selection: Selection | None = None,
                   groups=None, cancel=None):
    """ONE darkfield petal pattern of ``colour`` for the whole run (owner's
    wish, 2026-12-21: the darkfield ring light's regular highlights taken
    out WITHOUT changing the data): measured from the kept tiles of all kept
    wells at the first kept timepoint that has the colour (each pixel's low
    value over the fields, ``even_out.petals``; with fewer than
    ``even_out.PETAL_FIELDS`` fields, from one field). Returns (``Petals``,
    words) or (None, why). Kept with the catalogue."""
    import even_out
    sel = selection if selection is not None else Selection()
    groups = sel.groups(list(cat.groups) if groups is None else list(groups))
    skip = sel.pairs()
    ps = [p for p in cat.positions(groups) if (p.group, p.site) not in skip]
    ts = sel.timepoints(sorted({t for p in ps for t in p.parts if p.has(colour, t)}))
    if not ts:
        return None, f'no {colour} images kept'
    key = (colour, tuple(groups), ts[0], skip)
    store = cat.__dict__.setdefault('_petals', {})
    if key in store:
        return store[key]
    try:
        frames, _used, _level = _fields(cat, colour, groups, ts[0], None, 64, cancel, skip)
        pet = even_out.petals(frames)
        out = (pet, f'{pet.words}, from timepoint {ts[0] + 1}')
    except Cancelled:
        raise
    except Exception as e:
        out = (None, f'darkfield petals not measured ({e})')
    store[key] = out
    return out


def is_darkfield(colour: str) -> bool:
    return well_file.channel_key(colour) == 'DF'


def even_mode(colour: str) -> str | None:
    """How a stitched well of this colour is evened out: 'divide'
    (brightfield, phase contrast, other grey channels), 'subtract'
    (darkfield: what lies above the dark level) or None (fluorescence: its
    dark background is left as it is)."""
    if is_darkfield(colour):
        return 'subtract'
    return 'divide' if well_file.is_transmitted(colour) else None


FLATTEN_DEFAULT = {'model': 'auto', 'strength': 1.0}


def flatten_colours(colours) -> list:
    """The colours flattened by default (owner's wish, 2026-12-21: the lens
    and meniscus shading of transmitted light): brightfield and phase, not
    darkfield (its petals are subtracted) nor fluorescence."""
    return [c for c in colours if well_file.is_transmitted(c) and not is_darkfield(c)]


def flatten_spec(flatten, colours=None) -> dict | None:
    """``flatten`` made plain: None (off) or {'model', 'strength', 'colours'}
    (``colours`` None: ``flatten_colours`` of ``colours``)."""
    if not flatten:
        return None
    f = dict(FLATTEN_DEFAULT, **(flatten if isinstance(flatten, dict) else {}))
    model = f.get('model') or 'auto'
    if model not in dict(quark_stitch.FLAT_MODELS):
        raise ValueError(f'flattening shape must be one of '
                         f'{[m for m, _ in quark_stitch.FLAT_MODELS]}, not {model!r}')
    strength = min(max(float(f.get('strength', 1.0)), 0.0), quark_stitch.MAX_STRENGTH)
    chosen = f.get('colours')
    if chosen is None:
        chosen = flatten_colours(colours or ())
    return {'model': model, 'strength': round(strength, 3), 'colours': list(chosen)}


def tile_fix(gain=None, petals=None, flatten=None, around=None, bleed=None, guide=None,
             share=None):
    """One correction of every tile of a colour: the darkfield petals
    subtracted, then the light of the field taken out, then the flat field
    divided out (any may be None). The light of the field: ``around``
    ('divide' or 'subtract') for a tile of a round well, what circles about
    the meniscus' core share (``even_out.well_field``: the specimen is not
    followed); else, or where the well is not known, ``flatten`` ({'model',
    'strength'}): the field flattened from itself by Quark, and what that
    leaves of the hot spot evened out. ``bleed``: the name of the run's
    brightfield colour: a fluorescence tile has the transmitted light in it
    taken out first, against the brightfield tile of the same place, time
    and plane (``bleed.remove``; declined when brightfield does not explain
    its background). ``share``: 'divide' or 'subtract': the fix can take
    what every well shares at the tile's place (a ``Shared`` attached as
    ``fix.shared``; handed over as ``shared``) out as the last step.
    ``guide``: the brightfield colour's name for another
    colour corrected ``around`` the well: the meniscus' core is located in
    the brightfield tile (``even_out.well_field(guide=)``). Returns the gain
    itself when there is nothing else (None: nothing)."""
    if petals is None and not flatten and not around and not bleed and not share:
        return gain
    import shading_models
    model = (flatten or {}).get('model')
    strength = float((flatten or {}).get('strength', 1.0))

    def fix(img, spot=None, well=None, other=None, shared=None):
        if bleed and other is not None:
            import bleed as bleed_mod
            try:
                img = bleed_mod.remove(img, other)[0]
            except Exception:
                pass                    # (the tile as it was taken)
        if petals is not None:
            img = petals.apply(img)
        done = False
        if around and well is not None:
            import even_out
            try:
                wf = even_out.well_field(img, well[0], well[1], spot, around,
                                         guide=other if guide else None)
                if wf.field is not None:
                    img, done = wf.apply(img), True
            except Exception:
                pass                    # (Quark's flattening, or as it is)
        if flatten and not done:
            raw = img
            img = _flatten(img, model, strength)
            if spot is not None and img is not raw:
                # (a second pass: what Quark leaves of the meniscus' hot
                # spot, a little core and a darker ring, "a slight double
                # shadow" once stitched; even_out.hot_spot_rest)
                import even_out
                try:
                    img = even_out.hot_spot_rest(raw, img, spot)[0]
                except Exception:
                    pass                # the field as Quark flattened it
        if shared is not None:
            import even_out
            img = even_out.apply_shared(img, shared, share)
        return shading_models.divide(img, gain) if gain is not None else img
    fix.wants_spot = bool(flatten or around)
    fix.shared = None                   # (a ``Shared``, attached once the fix is made)
    fix.wants_colour = bleed or (guide if around else None) or None
    # (fields flattened on their own differ by one factor each; darkfield
    # with its light subtracted may still differ by a slope)
    fix.flat_tiles = bool(flatten) or around == 'divide'
    words = []
    if bleed:
        words.append(f'the transmitted light in each field taken out against its {bleed} '
                     f'image of the same time (bleed.remove: a x brightfield fitted to the '
                     f'background and subtracted; declined where brightfield does not '
                     f'explain it)')
    if petals is not None:
        words.append(petals.words)
    if around:
        words.append('round wells: the light around the well ('
                     + ('the meniscus\' core, rings and bowl, divided out'
                        if around == 'divide' else
                        'darkfield\'s bright middle and dark dot, subtracted')
                     + '), measured on each field from what circles about the core '
                       'share, the specimen left as it is'
                     + (f'; the core located in the {guide} image' if guide else ''))
    if flatten:
        words.append(('other fields: ' if around else '')
                     + f'each field flattened by Quark ('
                     f'{quark_stitch.FLAT_LABELS.get(model or "auto", model)}, '
                     f'strength {strength:g}), then what is left of the hot spot beside '
                     f'the well\'s centre evened out around it')
    if gain is not None:
        words.append('one flat field of the run divided out')
    fix.words = '; '.join(words)
    return fix


def bleed_colour(cat: 'Catalogue', colour: str) -> str | None:
    """The run's brightfield colour when ``colour`` is a fluorescence colour
    (not transmitted light, not darkfield) and the run has brightfield:
    what the transmitted light in its images is taken out against."""
    if well_file.is_transmitted(colour) or is_darkfield(colour):
        return None
    try:
        import enhance
        if colour == enhance.FUSED:
            return None
    except Exception:
        pass
    return next((c for c in cat.colours if well_file.channel_key(c) == 'BF'), None)


def guide_colour(cat: 'Catalogue', colour: str) -> str | None:
    """The run's brightfield colour, for another colour whose light around
    the well is taken out: the meniscus' core is located in brightfield."""
    bf = next((c for c in cat.colours if well_file.channel_key(c) == 'BF'), None)
    return bf if bf and bf != colour else None


def around_mode(cat: 'Catalogue', colour: str, groups=None, flat_spec=None,
                petals: bool = False) -> str | None:
    """How the light around a round well is taken out of this colour's
    tiles (``even_out.well_field``): 'divide' for a colour that is flattened
    with the automatic shape, 'subtract' for darkfield when its petals are
    taken out, None otherwise or when the wells are not round."""
    if not wells_are_round(cat, groups):
        return None
    if is_darkfield(colour):
        return 'subtract' if petals else None
    if flat_spec and colour in flat_spec['colours'] and flat_spec.get('model', 'auto') == 'auto':
        return 'divide'
    return None


def run_fixes(cat: Catalogue, channels, selection: Selection | None = None, groups=None,
              shading: bool = True, petals: bool = False, cancel=None,
              flatten=None, bleed: bool = False, shared: bool = False,
              status_cb=None) -> dict:
    """Each colour's correction of every tile for the whole run, as the
    processing makes it: {colour: ``tile_fix`` or None} (darkfield: its
    petals subtracted instead of a flat field; the colours of ``flatten``
    (``flatten_spec``): each field flattened by Quark instead of the flat
    field; others: the flat field)."""
    spec = flatten_spec(flatten, channels)
    out = {}
    for c in channels:
        flat = spec if spec and c in spec['colours'] else None
        around = around_mode(cat, c, groups, spec, petals)
        if flat and not quark_stitch.available():
            if not around:
                raise quark_stitch.QuarkUnavailable(quark_stitch.why_unavailable())
            flat = None                 # (round wells need no Quark)
        # (round wells: the petals are around each well, taken out of the
        # stitched picture, ``process_planes(petals=)``; one pattern per
        # field made them worse, 2026-12-22)
        pet = process_petals(cat, c, selection, groups, cancel)[0] \
            if petals and is_darkfield(c) and not wells_are_round(cat, groups) else None
        gain = process_gain(cat, c, selection, groups, cancel)[0] \
            if shading and pet is None and flat is None and not around else None
        share = (shared_mode(c) or (None,))[0] if shared and wells_are_round(cat, groups) \
            else None
        out[c] = tile_fix(gain, pet, flat, around, bleed_colour(cat, c) if bleed else None,
                          guide_colour(cat, c) if around else None, share)
        if share and callable(out[c]):
            out[c].shared = Shared(cat, c, out[c], selection, cancel=cancel,
                                   status_cb=status_cb)
    return out


def well_evenings(cat: Catalogue, group: str, channels, selection: Selection | None = None,
                  anchor_t: int | None = None, fixes: dict | None = None, ref=None,
                  cancel=None, status_cb=None) -> dict:
    """{colour: ``Evening``} of a well's transmitted-light colours
    (``well_evening``; colours that cannot be evened out are left out)."""
    out = {}
    for c in channels:
        if even_mode(c) is None:
            continue
        ev, _words = well_evening(cat, group, c, selection, anchor_t, (fixes or {}).get(c),
                                  ref, cancel, status_cb)
        if ev is not None:
            out[c] = ev
    return out


def well_evening(cat: Catalogue, group: str, colour: str, selection: Selection | None = None,
                 anchor_t: int | None = None, fix=None, ref=None, cancel=None,
                 status_cb=None):
    """How a well of ``colour`` is evened out (owner's wish, 2026-12-21: a
    stitched well showed two meniscus centres; any number of hot spots,
    rings and slopes): the uneven background of the well stitched at
    ``anchor_t`` (its first kept timepoint; the middle plane), measured
    without a model (``even_out.measure_well``) and used for EVERY
    timepoint and plane, so a time-lapse keeps its brightness. ``fix``: the
    tiles' correction (``tile_fix``) used for the measurement. Returns
    (``Evening``, words), or (None, why). Kept with the catalogue."""
    import even_out
    mode = even_mode(colour)
    if mode is None:
        return None, f'{colour}: fluorescence is not evened out'
    sel = selection if selection is not None else Selection()
    gone = sel.tiles_of(group)
    ps = [p for p in cat.groups[group].positions.values() if p.site not in gone]
    ts = sel.timepoints(sorted({t for p in ps for t in p.parts if p.has(colour, t)}))
    if anchor_t is None:
        if not ts:
            return None, f'no {colour} images kept'
        anchor_t = ts[0]
    key = (group, colour, int(anchor_t), tuple(sorted(gone)), stitch_ref_of(cat, ref),
           id(fix) if fix is not None else None)
    store = cat.__dict__.setdefault('_evens', {})
    if key in store:
        return store[key]
    try:
        if status_cb is not None:
            status_cb(f'{cat.groups[group].name} {colour}: measuring how the well is lit...')
        m = well_mosaic(cat, group, colour, int(anchor_t), None, None, method='seamless',
                        shading='none' if fix is None else fix,
                        max_pixels=2048.0 * 2048.0, cancel=cancel, exclude=gone,
                        anchor=(int(anchor_t), None), ref=ref)
        top = 255.0 if m.image.dtype == np.uint8 else display_top(m.image)
        ev = even_out.measure_well(m.image, mode, top=top)
        out = (ev, ev.words)
    except Cancelled:
        raise
    except Exception as e:
        out = (None, f'not evened out ({e})')
    if len(store) > 256:
        store.clear()
    store[key] = out
    return out


def well_circle(cat: Catalogue, group: str, m: 'Mosaic'):
    """The round well of ``group`` in the stitched picture ``m``: (centre x,
    centre y, radius) in its pixels, from the plate as the run's wells and
    stage positions give it (``fit_plate``); None when the group is not a
    round well of a plate that could be fitted."""
    g = cat.groups.get(group)
    if g is None or not g.is_well:
        return None
    fits = cat.__dict__.setdefault('_plate_fits', {})
    run = g.run if g.run in cat.runs else None
    if run not in fits:
        try:
            fits[run] = fit_plate(cat, run)
        except Exception:
            fits[run] = None
    fit = fits[run]
    if fit is None or str(fit.shape).lower() != 'round':
        return None
    rc = well_rc(fit.true_name(g.name))
    if rc is None or rc[0] >= fit.rows or rc[1] >= fit.cols:
        return None
    x, y = fit.centre_um(*rc)
    if m.A is None:
        X, Y = (x - m.ref[0]) / m.ref[2], (y - m.ref[1]) / m.ref[2]
    else:
        X, Y = -(np.asarray(m.A, dtype=np.float64) @ np.array([x - m.ref[0], y - m.ref[1]]))
    um = m.um_per_px
    if not um:
        return None
    return (float((X - m.origin_px[0]) / m.px_scale), float((Y - m.origin_px[1]) / m.px_scale),
            float(0.5 * (fit.size_x_um + fit.size_y_um) / 2.0 / um))


def wells_are_round(cat: Catalogue, groups=None) -> bool:
    """Whether the wells' outlines are known circles: their darkfield
    petals are then taken out around each well (``even_out.well_petals``)
    and not as one pattern per field."""
    for k in (groups if groups is not None else list(cat.groups)):
        g = cat.groups.get(k)
        if g is None or not g.is_well:
            continue
        run = g.run if g.run in cat.runs else None
        fits = cat.__dict__.setdefault('_plate_fits', {})
        if run not in fits:
            try:
                fits[run] = fit_plate(cat, run)
            except Exception:
                fits[run] = None
        fit = fits[run]
        return fit is not None and str(fit.shape).lower() == 'round'
    return False


def process_planes(cat: Catalogue, group: str, t: int, channels, gains: dict | None = None,
                   selection: Selection | None = None, *, level: int | None = 0,
                   max_pixels: float = FILE_PIXELS, z='all', anchor_t: int | None = None,
                   cancel=None, status_cb=None, ref=None, evening: dict | None = None,
                   denoise: dict | None = None, fuse: bool = False, petals: bool = False,
                   sweep: bool = False, scale: dict | None = None):
    """One well at one timepoint as the processing makes it: each colour's
    flat field (``gains``: {colour: map, ``tile_fix`` or None}) divided out
    of every kept tile, then the tiles stitched as one picture (placed by the overlaps at
    ``anchor_t``, the same for every colour and plane, levelled and blended
    per colour; the places from the reference colour ``ref``, see
    ``well_mosaic``). ``z``: 'all' (every plane not rejected) or one plane.
    Returns ``{'planes': {(k, colour): picture}, 'colours', 'z' (planes from
    0), 'um_per_px', 'how': {colour: words}, 'tiles': sites used,
    'geometry': a Mosaic}``, or None when no colour has all its tiles.
    ``evening``: {colour: ``Evening``}: the well of that colour evened out
    afterwards (``well_evening``), every plane the same way. ``denoise``:
    {'level': a name of ``enhance.DENOISE_LEVELS``} and what this call adds
    to it, ``by`` {(well, colour): Denoiser or None} and ``words``: each
    colour's noise measured on its first picture of the well (pass the same
    dict for every timepoint: measured once, used for all) and taken out
    after the evening out. ``fuse``: with darkfield and brightfield (or phase
    contrast), the fused picture as one more colour, ``enhance.FUSED``.
    ``petals``: a darkfield picture of a round well has the ring light's
    highlights around the well taken out, measured on THAT picture from
    their repetition (``even_out.well_petals``; they drift over a run).
    ``sweep``: the stitched picture of a transmitted-light or darkfield
    colour swept for a gradient of the light, where that applies
    (``tile_sweep.gradient``: decided from the picture's background; left
    as it is otherwise, and the words say why). ``scale``: {colour: factor}:
    the colour's pictures multiplied by it (its brightness steadied through
    the timepoints, ``well_levels``)."""
    sel = selection if selection is not None else Selection()
    gone = sel.tiles_of(group)
    ps = [p for p in cat.groups[group].positions.values() if p.site not in gone]
    have = [c for c in channels if ps and all(p.has(c, t) for p in ps)]
    if not have:
        return None
    n_all = max(p.n_z(c) for p in ps for c in have)
    zlist = sel.z_planes(n_all) if n_all > 1 else [0]
    if z == 'mid':
        zlist = [zlist[len(zlist) // 2]]
    elif z != 'all' and n_all > 1:
        zlist = [min(max(int(z), 0), n_all - 1)]
    anchor = (int(t if anchor_t is None else anchor_t), None)
    planes, hows, um, geometry = {}, {}, None, None
    for c in have:
        gain = (gains or {}).get(c)
        for k, zi in enumerate(zlist):
            m = well_mosaic(cat, group, c, t, zi if n_all > 1 else None, level,
                            method='seamless', shading='none' if gain is None else gain,
                            max_pixels=max_pixels, cancel=cancel, status_cb=status_cb,
                            exclude=gone, anchor=anchor, ref=ref)
            img = m.image
            rim = None
            if petals and is_darkfield(c):
                circle = well_circle(cat, group, m)
                if circle is not None:
                    import even_out
                    try:
                        rim = even_out.well_petals(img, circle[:2], circle[2])
                        img = rim.apply(img)
                    except Exception as e:      # the picture is left as it is
                        rim = even_out.RimPetals(None, 0, f'petals not taken out ({e})')
            swept = None
            if sweep:
                import tile_sweep
                if tile_sweep.mode_of(c) is not None:
                    try:
                        swept = tile_sweep.gradient(img, tile_sweep.mode_of(c))
                        img = swept.apply(img)
                    except Exception as e:      # the picture is left as it is
                        swept = tile_sweep.Sweep(None, words=f'not swept ({e})')
            ev = (evening or {}).get(c)
            if ev is not None:
                img = ev.apply(img)
            dz = _denoiser_of(denoise, group, c, img)
            if dz is not None:
                img = dz.apply(img)
            planes[(k, c)] = img
            um = m.um_per_px
            geometry = geometry or m
            if k == len(zlist) // 2:
                hows[c] = (m.how + (f'; {rim.words}' if rim is not None else '')
                           + (f'; {swept.words}' if swept is not None else '')
                           + (f'; {ev.words}' if ev is not None else '')
                           + (f'; {dz.words}' if dz is not None else ''))
    hh = min(v.shape[0] for v in planes.values())
    ww = min(v.shape[1] for v in planes.values())
    planes = {k: v[:hh, :ww] for k, v in planes.items()}
    for c in have:
        f = float((scale or {}).get(c) or 1.0)
        if abs(f - 1.0) > 1e-6:
            for k in range(len(zlist)):
                a = planes[(k, c)]
                out = a.astype(np.float32) * f
                if np.issubdtype(a.dtype, np.integer):
                    out = np.clip(np.rint(out), 0, np.iinfo(a.dtype).max)
                planes[(k, c)] = out.astype(a.dtype)
            hows[c] += f'; brightness x {f:.4f} (steadied through the timepoints)'
    if fuse:
        import enhance
        base = enhance.fuse_base(have)
        if base is not None:
            for k in range(len(zlist)):
                planes[(k, enhance.FUSED)] = enhance.fuse(planes[(k, base)], planes[(k, 'DF')])
            have = list(have) + [enhance.FUSED]
            hows[enhance.FUSED] = f'{base} with the darkfield detail (enhance.fuse)'
    return {'planes': planes, 'colours': have, 'z': zlist, 'um_per_px': um, 'how': hows,
            'tiles': [p.site for p in ps], 'geometry': geometry}


def plane_level(img: np.ndarray, inner: float | None = None) -> float:
    """The level of a picture: the median of what is not empty canvas, of
    the middle ``inner`` share of it for a well's picture (``well_inner``);
    nan when there is nothing."""
    a = np.asarray(img)
    if inner and 0 < inner < 1 and min(a.shape[:2]) >= 32:
        h, w = a.shape[:2]
        dy, dx = int(h * (1 - inner) / 2), int(w * (1 - inner) / 2)
        part = a[dy:h - dy, dx:w - dx]
        if np.count_nonzero(part) >= 0.25 * part.size:
            a = part
    v = a[a > 0]
    return float(np.median(v)) if v.size else float('nan')


def levels_record(timepoints, levels: dict) -> dict:
    """What steadies each colour's levels (``time_level``): ``{colour:
    {'timepoints': [from 1], 'level': [...], 'factor': [...], 'summary',
    'words'}}`` from ``{colour: [level of each timepoint, nan: none]}``."""
    import time_level
    out = {}
    for c, vals in levels.items():
        fac = time_level.factors(vals)
        summ = time_level.summary(vals, fac)
        out[c] = {'timepoints': [int(t) + 1 for t in timepoints],
                  'level': [None if v is None or not np.isfinite(v) else round(float(v), 2)
                            for v in vals],
                  'factor': [round(float(v), 5) for v in fac], 'summary': summ,
                  'words': time_level.words(summ)}
    return out


def well_levels(cat: Catalogue, group: str, channels, timepoints, gains: dict | None = None,
                selection: Selection | None = None, *, cancel=None, status_cb=None,
                **how) -> dict:
    """The level of a well's picture of every colour at every timepoint, and
    what steadies it (``levels_record``). The well is made exactly as the
    pictures to be steadied are (``process_planes`` with the same ``how``:
    level, corrections, plane), so the factors fit them; a timepoint without
    all its tiles has no level and is left as it is. (Measured on smaller
    pictures the factors did not fit: 0.2 % of flicker stayed.)"""
    ts = [int(t) for t in timepoints]
    levels: dict = {}
    inner = well_inner(cat, group)
    for n, t in enumerate(ts):
        _check(cancel)
        if status_cb is not None and n % 10 == 0:
            status_cb(f'{cat.groups[group].name}: its brightness through the timepoints '
                      f'({n + 1} of {len(ts)})...')
        got = process_planes(cat, group, t, channels, gains, selection, cancel=cancel, **how)
        cols = list(got['colours']) if got is not None else []
        mid = len(got['z']) // 2 if got is not None else 0
        for c in cols:
            levels.setdefault(c, [float('nan')] * n).append(
                plane_level(got['planes'][(mid, c)], inner))
        for c in levels:
            if len(levels[c]) <= n:
                levels[c].append(float('nan'))
    return levels_record(ts, levels)


def level_factors(levels: dict | None, t: int) -> dict:
    """{colour: factor} of timepoint ``t`` (from 0) from ``well_levels``."""
    out = {}
    for c, rec in (levels or {}).items():
        ts = rec.get('timepoints') or []
        if (int(t) + 1) in ts:
            out[c] = float(rec['factor'][ts.index(int(t) + 1)])
    return out


QC_EVERY = 8            # timepoints between two pictures measured as acquired
QC_SIDE = 900           # px: about the size they are stitched at for that


def qc_of(cat: Catalogue, group: str, planes: dict, colours, geometry, n_tiles: int,
          mid: int = 0) -> dict:
    """The artefact measures of a well's pictures (``artefact_qc.measure``):
    {colour: measures}; {} when the group is not a round well of a fitted
    plate. The step at the tile boundary is measured for a well of two
    tiles side by side."""
    circle = well_circle(cat, group, geometry) if geometry is not None else None
    if circle is None:
        return {}
    import artefact_qc
    out = {}
    for c in colours:
        a = planes[(mid, c)]
        seam = a.shape[1] / 2.0 if n_tiles == 2 and a.shape[1] > 1.4 * a.shape[0] else None
        try:
            m = artefact_qc.measure(a, circle, seam)
        except Exception:
            m = None
        if m:
            out[c] = m
    return out


def qc_acquired(cat: Catalogue, group: str, colours, t: int, selection: Selection | None = None,
                cancel=None) -> dict:
    """The same measures of the well AS ACQUIRED at timepoint ``t``: its
    tiles placed where the stage was and blended, nothing corrected, at a
    reduced size (the baseline the processed pictures are compared with)."""
    sel = selection if selection is not None else Selection()
    gone = sel.tiles_of(group)
    ps = [p for p in cat.groups[group].positions.values() if p.site not in gone]
    lvl = auto_level(ps, QC_SIDE)
    planes, geometry = {}, None
    for c in colours:
        if not (ps and all(p.has(c, t) for p in ps)):
            continue
        try:
            m = well_mosaic(cat, group, c, t, None, lvl, method='stage', shading='none',
                            max_pixels=float(QC_SIDE) ** 2 * 4, cancel=cancel, exclude=gone)
        except Cancelled:
            raise
        except Exception:
            continue
        planes[(0, c)], geometry = m.image, m
    return qc_of(cat, group, planes, [c for _k, c in planes], geometry, len(ps))


def _denoiser_of(denoise: dict | None, group: str, colour: str, img):
    """The Denoiser of a well's colour (``process_planes``' ``denoise``):
    measured on ``img`` the first time, then the same; None when off."""
    if not denoise or denoise.get('level') in (None, '', 'off'):
        return None
    by = denoise.setdefault('by', {})
    key = (group, colour)
    if key not in by:
        import enhance
        d, words = enhance.denoiser(img, denoise['level'])
        by[key] = d
        denoise.setdefault('words', {})[f'{group}/{colour}'] = d.words if d else words
    return by[key]


def _write_json(path: str, doc: dict) -> None:
    tmp = path + '.part'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(doc, f, indent=1, default=str)
    _swap(tmp, path)


def _slice_rel(gname: str, t: int, zi: int, n_t: int, n_z: int) -> str:
    """Where a composite slice goes: a folder per timepoint (per plane for a
    single timepoint of a z-stack), one file per well (and plane)."""
    if n_t <= 1 and n_z > 1:
        return f'{SLICES_DIR}/z{int(zi) + 1:02d}/{gname}.tiff'
    tag = f'_z{int(zi) + 1:02d}' if n_z > 1 else ''
    return f'{SLICES_DIR}/t{int(t) + 1:04d}/{gname}{tag}.tiff'


def write_rgb(path: str, rgb: np.ndarray, um_per_px: float | None = None) -> None:
    """An 8-bit RGB picture as an ImageJ TIFF (with its pixel size), through
    ``.part``."""
    tmp = path + '.part'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    md, kw = {'axes': 'YXS'}, {}
    if um_per_px:
        md['unit'] = 'um'
        kw['resolution'] = (1.0 / float(um_per_px), 1.0 / float(um_per_px))
    tifffile.imwrite(tmp, np.ascontiguousarray(rgb, dtype=np.uint8), imagej=True,
                     photometric='rgb', metadata=md, **kw)
    _swap(tmp, path)


HYPERSTACK_BYTES = 3.5e9    # a time-lapse TIFF stays an ImageJ TIFF (under 4 GB)


def write_channel_timelapse(path: str, frames, n_t: int, *, um_per_px=None,
                            ranges: dict | None = None, fps: float = 5.0,
                            interval_s: float | None = None, info: str = '',
                            cancel=None) -> dict:
    """ONE TIFF holding every timepoint of a well with the colours kept
    SEPARATE (owner's wish, 2026-12-14): an ImageJ hyperstack, time x z x
    colour, each colour with its own look-up table (grey BF / PC / DF; blue,
    green, red), opened in Fiji as a composite movie whose colours,
    brightness and channels can still be changed, and played (``fps``).

    ``frames``: ``(timepoint, seconds or None, {(z index, colour): plane})``
    one timepoint at a time, ``n_t`` of them; the first sets the colours,
    planes and size. The planes are reduced by a whole factor when the file
    would pass ``HYPERSTACK_BYTES``. ``ranges``: {colour: (black, white)}
    shown at opening (a colour without one: from the first timepoint).
    ``interval_s``: the time between timepoints (Fiji's frame interval).
    Written through ``.part``. Returns a record (frames, size, reduced,
    colours, z planes, interval)."""
    it = iter(frames)
    try:
        t0, s0, first = next(it)
    except StopIteration:
        raise ValueError('no timepoint to write')
    if not first:
        raise ValueError('the first timepoint has no picture')
    zs = sorted({z for z, _c in first})
    cols = list(dict.fromkeys(c for _z, c in first))     # in the order given
    sample = next(iter(first.values()))
    h, w = sample.shape[:2]
    dtype = np.dtype(sample.dtype if sample.dtype in (np.uint8, np.uint16) else np.uint16)
    per = len(zs) * len(cols) * dtype.itemsize * max(int(n_t), 1)
    f = 1
    while per * (h // f) * (w // f) > HYPERSTACK_BYTES:
        f += 1
    th, tw = max(h // f, 1), max(w // f, 1)
    shown = {c: tuple(float(v) for v in (ranges or {}).get(c) or
                      auto_range(first[(zs[len(zs) // 2], c)]))
             for c in cols}
    if len(cols) > 1:
        # Fiji adds the colours of a composite: each one's white point
        # widened by its share, so that the sum cannot saturate.
        shown = well_file.weighted_ranges(shown, well_file.composite_weights(cols))
    count = [0]

    def fit(img):
        img = np.asarray(img)
        if f > 1:
            img = _reduce(img, f)
        if img.shape[:2] != (th, tw):
            out = np.zeros((th, tw), img.dtype)
            hh, ww = min(th, img.shape[0]), min(tw, img.shape[1])
            out[:hh, :ww] = img[:hh, :ww]
            img = out
        if img.dtype != dtype:
            img = np.clip(img, 0, np.iinfo(dtype).max)
        return np.ascontiguousarray(img, dtype=dtype)

    def planes():
        frame = first
        while True:
            for z in zs:
                for c in cols:
                    p = frame.get((z, c))
                    yield fit(p) if p is not None else np.zeros((th, tw), dtype)
            count[0] += 1
            if count[0] >= n_t:
                return
            _check(cancel)
            try:
                _t, _s, frame = next(it)
            except StopIteration:
                frame = {}            # (fewer than promised: black frames)

    md = {'axes': 'TZCYX', 'mode': 'composite' if len(cols) > 1 else 'color',
          'LUTs': [well_file.lut_of(c) for c in cols],
          'Labels': [f'{c} t{t + 1:04d} z{z + 1:02d}' for t in range(int(n_t))
                     for z in range(len(zs)) for c in cols],
          'Ranges': tuple(v for c in cols for v in shown[c]),
          'fps': float(fps), 'unit': 'um'}
    if interval_s:
        md['finterval'] = float(interval_s)
    kw = {}
    if um_per_px:
        kw['resolution'] = (1.0 / (float(um_per_px) * f),) * 2
    if info:
        md['Info'] = info
    tmp = path + '.part'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tifffile.imwrite(tmp, planes(), shape=(int(n_t), len(zs), len(cols), th, tw),
                     dtype=dtype, imagej=True, metadata=md, **kw)
    _swap(tmp, path)
    return {'path': path, 'frames': int(n_t), 'size': (tw, th), 'reduced': f,
            'colours': cols, 'z_planes': len(zs), 'fps': float(fps),
            'interval_s': float(interval_s) if interval_s else None,
            'codec': 'ImageJ hyperstack TIFF, colours separate', 'note':
            (f'reduced {f}x to stay under 4 GB' if f > 1 else '')}


def _interval(times) -> float | None:
    """The typical time between timepoints (median of the gaps), or None."""
    ts = [float(v) for v in times if v is not None]
    gaps = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    return float(np.median(gaps)) if gaps else None


def _processed_well_frames(folder: str, doc: dict, g: str, channels=None, timepoints=None,
                           cancel=None):
    """A well's stitched files in a processed folder, one timepoint at a
    time, every colour and plane: (timepoint, seconds, {(z, colour): plane})."""
    recs = sorted((r for r in doc.get('files', ())
                   if r.get('well') == g and not r.get('removed')),
                  key=lambda r: int(r.get('timepoint', 0)))
    want = None if timepoints is None else {int(t) for t in timepoints}
    for rec in recs:
        _check(cancel)
        t = int(rec['timepoint']) - 1
        if want is not None and t not in want:
            continue
        path = os.path.join(folder, *str(rec['file']).split('/'))
        if not os.path.isfile(path):
            continue
        cols = list(rec.get('colours') or ())
        n_z = len(rec.get('z_planes') or [1])
        # (only the pages of the colours asked for are read: z outer, colour inner)
        with tifffile.TiffFile(path) as tf:
            yield t, rec.get('time_s'), {
                (z, c): tf.pages[z * len(cols) + ci].asarray()
                for z in range(n_z) for ci, c in enumerate(cols)
                if channels is None or c in channels}


def _drop_stitched(folder: str, doc: dict, g: str) -> None:
    """Remove well ``g``'s stitched pictures that were only a working step
    (they stay listed, with ``removed``), and its folder when it is empty."""
    gone_dirs = set()
    for r in doc.get('files', ()):
        if r.get('well') != g or r.get('removed'):
            continue
        path = os.path.join(folder, *str(r['file']).split('/'))
        try:
            if os.path.exists(path):
                os.remove(path)
            r['removed'] = 'working step of the time-lapses'
            gone_dirs.add(os.path.dirname(path))
        except OSError:
            pass
    for d in gone_dirs:
        for x in (d, os.path.dirname(d)):
            try:
                if os.path.basename(x) and not os.listdir(x):
                    os.rmdir(x)
            except OSError:
                pass


def _colour_lapses(folder: str, cat: Catalogue, g: str, doc: dict, guard,
                   ranges: dict, status_cb=None, cancel=None) -> list[dict]:
    """``3_timelapse_channels/<well>_<colour>_timelapse.tif``: ONE time-lapse
    per colour of the well (every timepoint and plane, the colour's LUT and
    fixed brightness), from the well's stitched files; [] for a single
    timepoint."""
    recs = sorted((r for r in doc.get('files', ())
                   if r.get('well') == g and not r.get('removed')),
                  key=lambda r: int(r['timepoint']))
    if len({int(r['timepoint']) for r in recs}) < 2:
        return []
    cols = [c for c in (recs[0].get('colours') or ())
            if all(c in (r.get('colours') or ()) for r in recs)]
    gname = _clean(cat.groups[g].name)
    um = next((r.get('um_per_px') for r in recs if r.get('um_per_px')), None)
    step = _interval([r.get('time_s') for r in recs])
    out = []
    for c in cols:
        _check(cancel)
        rel = f'{TIMELAPSE_DIR}/{gname}_{_clean(c)}_timelapse.tif'
        path = os.path.join(folder, *rel.split('/'))
        guard(path)
        if status_cb is not None:
            status_cb(f'{cat.groups[g].name}: {c} time-lapse ({len(recs)} timepoints)...')
        rec = write_channel_timelapse(
            path, _processed_well_frames(folder, doc, g, [c], cancel=cancel), len(recs),
            um_per_px=um, ranges={c: ranges[c]} if c in ranges else None,
            interval_s=step, cancel=cancel,
            info=f'LumaViewPro: {cat.groups[g].name} {c}, every timepoint')
        rec.pop('path', None)
        rec.update(file=rel, well=g, colour=c,
                   times_s=[r.get('time_s') for r in recs],
                   timepoints=[int(r['timepoint']) for r in recs])
        out.append(rec)
    return out


def _lapse_frames(folder: str, lapses: list[dict], cancel=None):
    """The frames of several one-colour time-lapse files, timepoint by
    timepoint: (timepoint index, seconds, {(z, colour): plane})."""
    n_t = min(int(r['frames']) for r in lapses)
    n_z = min(int(r['z_planes']) for r in lapses)
    files = [tifffile.TiffFile(os.path.join(folder, *str(r['file']).split('/')))
             for r in lapses]
    try:
        times = lapses[0].get('times_s') or [None] * n_t
        for t in range(n_t):
            _check(cancel)
            yield t, times[t] if t < len(times) else None, {
                (z, r['colour']): tf.pages[t * n_z + z].asarray()
                for z in range(n_z) for r, tf in zip(lapses, files)}
    finally:
        for tf in files:
            tf.close()


def _assemble_composite(folder: str, cat: Catalogue, g: str, lapses: list[dict], guard,
                        ranges: dict, status_cb=None, cancel=None):
    """``4_composite_timelapse/<well>_composite_timelapse.tif`` assembled
    from the well's one-colour time-lapses (two or more; None otherwise):
    the colours SEPARATE in one hyperstack, each with its LUT, so Fiji can
    still change them."""
    left_out = well_file.fused_parts([r['colour'] for r in lapses])
    lapses = [r for r in lapses if r['colour'] not in left_out]
    if len(lapses) < 2:
        return None
    gname = _clean(cat.groups[g].name)
    rel = f'{COMPOSITE_DIR}/{gname}_composite_timelapse.tif'
    path = os.path.join(folder, *rel.split('/'))
    guard(path)
    if status_cb is not None:
        status_cb(f'{cat.groups[g].name}: composite time-lapse of '
                  + ' + '.join(r['colour'] for r in lapses) + '...')
    first = lapses[0]
    um = None
    with tifffile.TiffFile(os.path.join(folder, *str(first['file']).split('/'))) as tf:
        res = tf.pages[0].tags.get('XResolution')
        if res is not None and res.value[0]:
            um = res.value[1] / float(res.value[0])
    rec = write_channel_timelapse(
        path, _lapse_frames(folder, lapses, cancel), min(int(r['frames']) for r in lapses),
        um_per_px=um, ranges={r['colour']: ranges[r['colour']] for r in lapses
                              if r['colour'] in ranges} or None,
        interval_s=first.get('interval_s'), cancel=cancel,
        info=f'LumaViewPro: {cat.groups[g].name}, composite of '
             + ' + '.join(r['colour'] for r in lapses) + ' (colours separate)')
    rec.pop('path', None)
    rec.update(file=rel, well=g, made_from=[r['file'] for r in lapses])
    return rec


def processed_name(run_name: str | None = None, stamp: str | None = None) -> str:
    """The processed folder's name: ``processed_<time>`` inside the run,
    ``<run>_processed_<time>`` anywhere else (``run_name`` given)."""
    import time
    stamp = stamp or time.strftime("%Y%m%d_%H%M")
    if not run_name:
        return f'{PROCESSED_PREFIX}{stamp}'
    return f'{_clean(run_name)}_processed_{stamp}'


def process_run(cat: Catalogue, dest_root: str | None = None, channels=None, shading: bool = True,
                selection: Selection | None = None, timepoints=None, status_cb=None,
                cancel=None, *, groups=None, run: str | None = None,
                carry_on: bool = False, level: int = 0, max_pixels: float = FILE_PIXELS,
                stamp: str | None = None, ref=None, composite: bool = True,
                ranges: dict | None = None, tints: dict | None = None,
                timelapses: bool = True, composite_timelapses: bool = True,
                stitched: bool = True, even: bool = False, petals: bool = False,
                flatten=None, denoise: str = 'off', fuse: bool = False,
                sweep: bool = False, steady: bool = False, report: bool = False,
                bleed: bool = False, qc: bool | None = None, shared: bool = False) -> str:
    """Every kept well of a run at every kept timepoint, shading-corrected
    and stitched as one picture, in a NEW folder inside the run's own folder,
    ``<run>/processed_<YYYYmmdd_HHMM>`` (owner's wish, 2026-12-22;
    ``dest_root`` None or the run's folder), or, with another ``dest_root``,
    ``<dest_root>/<run folder's name>_processed_<YYYYmmdd_HHMM>``:

    - ``1_stitched_flattened/<well>/<well>_t0001.tiff`` ...: all kept colours
      and z planes of the well at that timepoint, an ImageJ hyperstack with
      each colour's look-up table. The tiles are placed ONCE per well from
      the overlaps of the reference colour ``ref`` (None: ``cat.stitch_ref``,
      else automatic), the same places for every colour, plane and
      timepoint, so the colours cannot shift against each other; each colour
      is then flattened (its flat field), levelled and blended on its own;
    - with ``composite`` (and two colours or more):
      ``2_composite_slices/t0001/<well>[_z01].tiff``: each plane as ONE RGB
      picture (transmitted light grey, fluorescence in its colour; a single
      timepoint of a z-stack: ``z01/<well>.tiff``), black and white points
      fixed per well for the whole run (``ranges``, else from the well's
      first timepoint);
    - with ``timelapses`` (and two timepoints or more):
      ``3_timelapse_channels/<well>_<colour>_timelapse.tif``: ONE time-lapse
      per colour per well (every timepoint and plane, the colour's LUT), and
      from those, for a well with two colours or more,
      ``4_composite_timelapse/<well>_composite_timelapse.tif``: the colours
      SEPARATE in one hyperstack (``write_channel_timelapse``: colours,
      brightness and channels adjustable in Fiji, playable);
      (``composite_timelapses`` False: the one-colour time-lapses only);
    - only what is asked for is kept (owner's rule, 2026-12-15: the raw data
      is safe in the run, so no product is a second copy of another).
      ``stitched`` False: the stitched pictures of 1_stitched_flattened are
      not kept. When a time-lapse is made from them they are written as a
      working step and removed once the well's time-lapses are written
      (``processing.json`` lists them with ``removed``); a well with one
      timepoint has no time-lapse, so its stitched picture is kept;
    - ``shading/gain_<colour>.npy``: the flat fields that were divided out;
    - ``processing.json``: the run it is from, the colours, the shading, the
      reference colour, what was rejected, and every file with what went
      into it.

    ``shading``: one flat field per colour for the whole run
    (``process_gain``), divided out of every tile before stitching; a colour
    whose measurement is refused is left as stored and it is said. Off:
    stitching only. ``petals``: darkfield colours have the ring light's
    petal pattern subtracted from every tile instead (``process_petals``,
    one for the run). ``even``: each well of a transmitted-light colour
    evened out after stitching (meniscus: any number of hot spots and
    rings; ``well_evening``, measured once per well at its first kept
    timepoint, the same for every timepoint and plane). The raw data is
    never changed. ``channels`` None: the colours not rejected.
    ``bleed``: fluorescence colours have the transmitted light in them taken
    out of every tile against the brightfield tile of the same time
    (``bleed.py``; needs brightfield in the run).
    ``shared``: round wells: what every well of the run shares at each tile
    place is taken out of every tile after its own corrections (``Shared``,
    ``even_out.shared_pattern``; from ALL the run's wells, whichever are
    processed).
    ``qc``: every picture of a round well is measured for what is left of
    each artefact (``artefact_qc``: ``qc`` in its record), and every
    ``QC_EVERY``-th timepoint the well as acquired (``qc_acquired`` in
    processing.json), so that the report can say in numbers what the
    processing did; None: when ``report`` is asked for.
    ``steady``: each well's brightness of every colour steadied through
    its timepoints (``well_levels``, ``time_level``: the level of the well's
    picture follows its trend, the jumps from one timepoint to the next are
    taken out; measured first, on reduced pictures, recorded under
    ``levels``). ``report``: ``processing_report.html`` is written into the
    folder at the end (``processing_report.py``: what was done, in the
    language of a methods section).
    ``carry_on``: ``dest_root`` IS a processed folder of this run made with
    the same settings; its finished files are left and the rest are made.

    Nothing is written into the run outside that folder
    (``check_destination``, and every path is checked against the data);
    every file goes through ``.part``; a file that is there and is not one
    this folder's own ``processing.json`` lists is never written over.
    Returns the folder."""
    import time
    import online_processing as op
    sel = selection if selection is not None else Selection()
    all_groups = list(cat.groups) if groups is None else list(groups)
    src = run_of_groups(cat, all_groups, run)
    source = src.path if src is not None else cat.root
    if dest_root is None:
        dest_root = source
    dest_root = check_destination(cat, dest_root)
    groups = [g for g in sel.groups(all_groups) if sel.sites(cat, g)]
    channels = sel.keep_colours(cat.colours) if channels is None else \
        [c for c in channels if c in cat.colours]
    if not channels:
        raise ValueError('no channel is ticked')
    if not groups:
        raise ValueError('every well is rejected')
    reference = stitch_ref_of(cat, ref)
    composite = bool(composite) and len(channels) > 1
    timelapses = bool(timelapses)
    composite_timelapses = timelapses and bool(composite_timelapses) and len(channels) > 1
    stitched = bool(stitched)
    if not (stitched or composite or timelapses):
        raise ValueError('nothing to make: switch on at least one product')
    flat_spec = flatten_spec(flatten, channels)
    if flat_spec is not None:
        flat_spec['colours'] = [c for c in flat_spec['colours'] if c in channels]
        if not flat_spec['colours']:
            flat_spec = None
    arounds = {c: around_mode(cat, c, groups, flat_spec, petals) for c in channels}
    if flat_spec is not None and not quark_stitch.available() \
            and not all(arounds.get(c) for c in flat_spec['colours']):
        raise ValueError('flattening the fields needs Quark, which is not installed here: '
                         + quark_stitch.why_unavailable())
    settings = {'channels': list(channels), 'shading': bool(shading), 'level': int(level),
                'rejected': sel.to_json()['rejected'], 'stitch_reference': reference,
                'composite': composite, 'timelapse_channels': timelapses,
                'timelapse_composite': composite_timelapses,
                'keep_stitched': stitched, 'even_out': bool(even),
                'darkfield_petals': bool(petals), 'field_flatten': flat_spec,
                'denoise': str(denoise or 'off'), 'fused_bf_df': bool(fuse),
                'gradient_sweep': bool(sweep), 'steady_levels': bool(steady),
                'transmitted_bleed': {c: bleed_colour(cat, c) for c in channels
                                      if bleed and bleed_colour(cat, c)},
                'shared_pattern': bool(shared) and wells_are_round(cat, groups)}
    # (folders made before these were switches had them on)
    defaults = {'stitch_reference': 'auto', 'composite': False,
                'timelapse_channels': True,
                'timelapse_composite': len(channels) > 1,
                'keep_stitched': True, 'even_out': False, 'darkfield_petals': False,
                'field_flatten': None, 'denoise': 'off', 'fused_bf_df': False,
                'gradient_sweep': False, 'steady_levels': False, 'transmitted_bleed': {},
                'shared_pattern': False}
    ranges_view = dict(ranges or {})        # (``ranges`` is the file's below)
    sources = _sources(cat)
    if carry_on:
        folder = dest_root
        doc = processed_info(folder)
        if doc is None or not _of_source(folder, doc, source):
            raise ValueError(f'{folder} is not a processed folder of this run')
        doc['source'] = source
        other = [k for k, v in settings.items() if doc.get(k, defaults.get(k)) != v]
        if other:
            raise ValueError('that folder was made with other settings ('
                             + ', '.join(other) + '): choose a new folder')
        doc['complete'], doc['ended'] = False, None
        doc['format'] = PROCESSED_FORMAT
        doc.setdefault('composites', [])
        doc.setdefault('timelapses', [])
        doc.setdefault('composite_timelapses', [])
        doc.setdefault('composite_ranges', {})
        doc.setdefault('petals', {})
        doc.setdefault('evened', {})
        doc.setdefault('denoised', {})
        doc.setdefault('levels', {})
        doc.setdefault('qc_acquired', {})
    else:
        place = processed_place(cat, dest_root)
        if place is not None and place != _norm(dest_root):
            # (a processed folder chosen for a new one: beside it, in the run)
            dest_root = os.path.dirname(dest_root.rstrip('\\/'))
            while processed_place(cat, dest_root) != _norm(dest_root):
                dest_root = os.path.dirname(dest_root)
        name = processed_name(None if place is not None else
                              os.path.basename(source.rstrip('\\/')) or 'run', stamp)
        folder = os.path.join(dest_root, name)
        k = 2
        while os.path.exists(folder):
            folder = os.path.join(dest_root, f'{name}_{k}')
            k += 1
        check_destination(cat, folder)
        doc = dict(format=PROCESSED_FORMAT, source=source, run=os.path.basename(source),
                   **settings)
        doc.update(started=time.strftime('%Y-%m-%d %H:%M:%S'), ended=None, complete=False,
                   stitching='each well as one picture (seamless.py): tiles placed ONCE '
                             'by the overlaps of the reference colour ('
                             + (reference if reference != 'auto' else 'automatic: up to '
                                'three colours together, transmitted light first')
                             + ') at the well\'s first kept timepoint, the same places for '
                             'every colour, plane and timepoint; each colour then '
                             'flattened, levelled and blended on its own',
                   folders={'stitched': STITCHED_DIR, 'composite_slices': SLICES_DIR,
                            'timelapse_per_channel': TIMELAPSE_DIR,
                            'composite_timelapse': COMPOSITE_DIR},
                   gains={}, petals={}, evened={}, denoised={}, levels={}, qc_acquired={},
                   files=[],
                   composites=[],
                   timelapses=[], composite_timelapses=[], composite_ranges={})
    os.makedirs(folder, exist_ok=True)
    side = os.path.join(folder, PROCESSED_FILE)
    mine = {str(f.get('file', '')).replace('\\', '/')
            for key in ('files', 'composites', 'timelapses', 'composite_timelapses')
            for f in doc.get(key, ())}

    originals = data_folders(cat)

    def guard(path):
        # (only inside the processed folder, which may lie in the run's own
        # folder but never in or over one of its data folders or files)
        if _norm(path) in sources or not _inside(path, folder) or any(
                _inside(path, d) and not _inside(folder, d) for d in originals):
            raise ValueError(f'{path} is in the original data: not written')
        rel = os.path.relpath(path, folder).replace('\\', '/')
        if os.path.exists(path) and rel not in mine and rel != PROCESSED_FILE \
                and not rel.startswith('shading/'):
            raise ValueError(f'{path} is there already and was not made by this '
                             f'processing: not written over')

    # The flat fields: measured once, the same for every timepoint.
    gains: dict = {}
    pets: dict = {}
    # Round wells: the petals are around each well and taken out of every
    # stitched picture from their repetition (``process_planes(petals=)``).
    # The one pattern per field is for what has no round well; applied to
    # wells as well it left two arcs back to back (owner, 2026-12-22).
    round_wells = bool(petals) and wells_are_round(cat, groups)
    if round_wells:
        for c in channels:
            if is_darkfield(c):
                doc['petals'][c] = ('around each round well, from their repetition, on '
                                    'every picture (even_out.well_petals)')
    if petals and not round_wells:
        import even_out
        for c in channels:
            if not is_darkfield(c):
                continue
            _check(cancel)
            ppath = os.path.join(folder, 'shading', f'petals_{_clean(c)}.npy')
            if carry_on and c in doc.get('petals', {}):
                pets[c] = (even_out.Petals(excess=np.load(ppath), fields=0,
                                           words=doc['petals'][c])
                           if os.path.exists(ppath) else None)
                continue
            if status_cb is not None:
                status_cb(f'Measuring the darkfield petals of {c} from the kept tiles...')
            pet, how = process_petals(cat, c, sel, groups, cancel)
            pets[c] = pet
            doc['petals'][c] = how
            if pet is not None:
                guard(ppath)
                os.makedirs(os.path.dirname(ppath), exist_ok=True)
                with open(ppath + '.part', 'wb') as f:
                    np.save(f, pet.excess)
                _swap(ppath + '.part', ppath)
    if shading:
        for c in channels:
            _check(cancel)
            if arounds.get(c):
                gains[c] = None         # (the light around each round well instead)
                doc['gains'][c] = ('not used: the light around each round well is taken '
                                   'out of every field instead (even_out.well_field: '
                                   + ('divided out' if arounds[c] == 'divide' else 'subtracted')
                                   + (f'; core located in {guide_colour(cat, c)}'
                                      if guide_colour(cat, c) else '') + ')')
                continue
            if flat_spec is not None and c in flat_spec['colours']:
                gains[c] = None         # (each field flattened by Quark instead)
                doc['gains'].setdefault(c, 'not used: each field is flattened by Quark '
                                           'instead')
                continue
            if pets.get(c) is not None:
                gains[c] = None         # (darkfield: the petals instead)
                doc['gains'].setdefault(c, 'not used: the darkfield petals are subtracted '
                                           'instead')
                continue
            gpath = os.path.join(folder, 'shading', f'gain_{_clean(c)}.npy')
            if carry_on and c in doc.get('gains', {}):
                gains[c] = np.load(gpath) if os.path.exists(gpath) else None
                continue
            if status_cb is not None:
                status_cb(f'Measuring the shading of {c} from the kept tiles...')
            gain, how = process_gain(cat, c, sel, groups, cancel)
            gains[c] = gain
            doc['gains'][c] = how
            if gain is not None:
                guard(gpath)
                os.makedirs(os.path.dirname(gpath), exist_ok=True)
                with open(gpath + '.part', 'wb') as f:
                    np.save(f, gain)
                _swap(gpath + '.part', gpath)
    _write_json(side, doc)
    fixes = {c: tile_fix(gains.get(c), pets.get(c),
                         flat_spec if flat_spec and c in flat_spec['colours']
                         and quark_stitch.available() else None, arounds.get(c),
                         settings['transmitted_bleed'].get(c),
                         guide_colour(cat, c) if arounds.get(c) else None,
                         (shared_mode(c) or (None,))[0] if settings['shared_pattern'] else None)
             for c in channels}
    for c in channels:
        if settings['shared_pattern'] and callable(fixes[c]) and shared_mode(c):
            fixes[c].shared = Shared(cat, c, fixes[c], sel, cancel=cancel, status_cb=status_cb)
    evens: dict = {}
    # (each well's noise measured on its first picture, used for all)
    dn_state: dict = {'level': settings['denoise']}

    def evening_of(g, t0):
        """{colour: Evening} of a well: measured at its first kept timepoint
        (or loaded, carried on), the same for all its timepoints."""
        if not even:
            return None
        if g in evens:
            return evens[g]
        import even_out
        out = {}
        for c in channels:
            if even_mode(c) is None:
                continue
            _check(cancel)
            epath = os.path.join(folder, 'shading', f'even_{_clean(cat.groups[g].name)}_'
                                                    f'{_clean(c)}.npz')
            words = (doc.get('evened') or {}).get(g, {}).get(c)
            if carry_on and words is not None:
                out[c] = even_out.load_evening(epath) if os.path.exists(epath) else None
                continue
            ev, words = well_evening(cat, g, c, sel, t0, fixes.get(c), reference, cancel,
                                     status_cb)
            out[c] = ev
            doc.setdefault('evened', {}).setdefault(g, {})[c] = words
            if ev is not None:
                guard(epath)
                os.makedirs(os.path.dirname(epath), exist_ok=True)
                even_out.save_evening(epath + '.part', ev)
                _swap(epath + '.part', epath)
        evens[g] = {c: v for c, v in out.items() if v is not None}
        return evens[g]

    jobs = []
    for g in groups:
        gone = sel.tiles_of(g)
        ps = [p for p in cat.groups[g].positions.values() if p.site not in gone]
        ts = sorted({t for p in ps for t in p.parts})
        if timepoints is not None:
            want = {int(v) for v in timepoints}
            ts = [t for t in ts if t in want]
        ts = sel.timepoints(ts)
        jobs += [(g, t, ts[0], k + 1, len(ts)) for k, t in enumerate(ts)]
    do_qc = bool(report) if qc is None else bool(qc)
    t_start, made = time.monotonic(), 0
    for n, (g, t, t0, k, of) in enumerate(jobs):
        _check(cancel)
        gname = _clean(cat.groups[g].name)
        rel = f'{STITCHED_DIR}/{gname}/{gname}_t{int(t) + 1:04d}.tiff'
        path = os.path.join(folder, *rel.split('/'))
        rec_done = next((r for r in doc['files'] if r.get('file') == rel), None)
        if rel in mine and (os.path.exists(path) or (rec_done or {}).get('removed')):
            continue                    # carried on: done already
        if status_cb is not None:
            left = (f' ... {eta_text((time.monotonic() - t_start) / made * (len(jobs) - n))}'
                    if made else '')
            status_cb(f'{cat.groups[g].name} t{k:02d} of {of} ({n + 1} of {len(jobs)} files)'
                      + left)
        guard(path)
        got = process_planes(cat, g, t, channels, fixes, sel, level=level,
                             max_pixels=max_pixels, anchor_t=t0, cancel=cancel,
                             ref=reference, evening=evening_of(g, t0),
                             denoise=dn_state, fuse=fuse, petals=petals, sweep=sweep)
        doc['denoised'].update(dn_state.get('words', {}))
        if got is None:
            if status_cb is not None:
                status_cb(f'{cat.groups[g].name} t{int(t) + 1}: not all tiles were taken; '
                          f'left out')
            continue
        have, zlist, planes = got['colours'], got['z'], got['planes']
        first = planes[(0, have[0])]
        ranges = {c: auto_range(planes[(len(zlist) // 2, c)], inner=well_inner(cat, g))
                  for c in have}
        # Written when it is kept, or as the working step of a time-lapse.
        write_it = stitched or timelapses
        if write_it:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + '.part'
            op.write_hyperstack(tmp, (planes[(i, c)] for i in range(len(zlist)) for c in have),
                                len(zlist), have, first.shape[0], first.shape[1], first.dtype,
                                ranges=ranges, um_per_px=got['um_per_px'] or 0.0,
                                info='LumaViewPro processed: '
                                     + '; '.join(f'{c}: {got["how"][c]}' for c in have))
            _swap(tmp, path)
        doc['files'] = [r for r in doc['files'] if r.get('file') != rel]
        doc['files'].append({'file': rel, 'well': g, 'timepoint': int(t) + 1,
                             'time_s': time_of(cat, t, g), 'colours': have,
                             'z_planes': [z + 1 for z in zlist], 'tiles_used': got['tiles'],
                             'um_per_px': got['um_per_px'],
                             'width': int(first.shape[1]), 'height': int(first.shape[0]),
                             'ranges': {c: [float(v) for v in ranges[c]] for c in have},
                             'stitch_reference': reference, 'how': got['how'],
                             'levels': {c: plane_level(planes[(len(zlist) // 2, c)],
                                                       well_inner(cat, g)) for c in have},
                             **({'qc': qc_of(cat, g, planes, have, got.get('geometry'),
                                             len(got['tiles']), len(zlist) // 2)}
                                if do_qc else {}),
                             **({} if write_it else {'removed': 'not asked for'})})
        mine.add(rel)
        if do_qc and (k - 1) % QC_EVERY == 0 or do_qc and k == of:
            # (the well as acquired, for comparison, every few timepoints)
            base = doc['qc_acquired'].setdefault(g, [])
            if not any(b.get('timepoint') == int(t) + 1 for b in base):
                try:
                    got_a = qc_acquired(cat, g, [c for c in have if c in cat.colours], t, sel,
                                        cancel)
                except Cancelled:
                    raise
                except Exception:
                    got_a = {}
                if got_a:
                    base.append({'timepoint': int(t) + 1, **got_a})
        # (steadied: the composites are made from the steadied pictures,
        # once all the well's timepoints are there)
        if composite and len(have) > 1 and not (steady and write_it):
            fixed = doc['composite_ranges'].setdefault(g, {})
            for c in have:
                if c not in fixed:
                    fixed[c] = [float(v) for v in ((ranges_view.get(c) if ranges_view
                                                    else None) or ranges[c])]
            for i, zi in enumerate(zlist):
                _check(cancel)
                crel = _slice_rel(gname, t, zi, of, len(zlist))
                cpath = os.path.join(folder, *crel.split('/'))
                guard(cpath)
                rgb = composite_of({c: planes[(i, c)] for c in have},
                                   {c: tuple(fixed[c]) for c in have}, tints)
                write_rgb(cpath, rgb, got['um_per_px'])
                doc['composites'].append({'file': crel, 'well': g, 'timepoint': int(t) + 1,
                                          'z_plane': int(zi) + 1, 'colours': have,
                                          'time_s': time_of(cat, t, g)})
                mine.add(crel)
                del rgb
        del planes
        made += 1
        _write_json(side, doc)
    if steady:
        for g in groups:
            _check(cancel)
            _steady_well(folder, cat, g, doc, guard, composite, ranges_view, tints,
                         status_cb, cancel)
            mine.update(r['file'] for r in doc['composites'])
            _write_json(side, doc)
    if timelapses:
        # One time-lapse per colour per well; then, from those, the
        # composite time-lapse of a well with two colours or more.
        for g in groups:
            _check(cancel)
            fixed = {c: tuple(v) for c, v in
                     (doc.get('composite_ranges') or {}).get(g, {}).items()}
            for r in doc.get('files', ()):
                if r.get('well') == g:
                    for c, v in (r.get('ranges') or {}).items():
                        fixed.setdefault(c, tuple(v))      # (the well's first file)
            fixed.update({c: tuple(v) for c, v in ranges_view.items()})
            lapses = _colour_lapses(folder, cat, g, doc, guard, fixed, status_cb, cancel)
            if not lapses:
                continue
            doc['timelapses'] = [r for r in doc['timelapses'] if r.get('well') != g] + lapses
            mine.update(r['file'] for r in lapses)
            _write_json(side, doc)
            if composite_timelapses:
                done = _assemble_composite(folder, cat, g, lapses, guard, fixed, status_cb,
                                           cancel)
                if done is not None:
                    doc['composite_timelapses'] = [r for r in doc['composite_timelapses']
                                                   if r.get('well') != g] + [done]
                    mine.add(done['file'])
                    _write_json(side, doc)
            if not stitched:
                # The stitched pictures were the working step of these
                # time-lapses: not kept (the time-lapses hold every frame).
                _drop_stitched(folder, doc, g)
                _write_json(side, doc)
    doc['shared'] = {c: fixes[c].shared.words() for c in channels
                     if getattr(fixes.get(c), 'shared', None) is not None}
    doc['ended'] = time.strftime('%Y-%m-%d %H:%M:%S')
    doc['complete'] = True
    _write_json(side, doc)
    if report:
        # (what was done, for a methods section or an RO-Crate; it never
        # stops a processing that is through)
        try:
            import processing_report
            if status_cb is not None:
                status_cb('Writing the report of what was done...')
            processing_report.write(folder, cat=cat, status_cb=status_cb)
        except Exception as e:
            if status_cb is not None:
                status_cb(f'The report could not be written ({e})')
    if status_cb is not None:
        status_cb(f'{made} files written ({len(doc["files"])} in all) in {folder}')
    return folder


def _steady_well(folder, cat, g, doc, guard, composite, ranges_view, tints, status_cb, cancel):
    """A well's stitched pictures steadied through its timepoints, once all
    are made: each colour's level at every timepoint is what was measured
    on the picture as it was written (``levels`` of its record), the
    factors bring it onto its trend (``time_level``), every picture is
    written again multiplied by its factor (through ``.part``; marked
    ``steadied``, so carrying on does not do it twice), and the composite
    slices are made from the steadied pictures. Recorded under ``levels``."""
    import online_processing as op
    recs = sorted((r for r in doc['files'] if r.get('well') == g and not r.get('removed')),
                  key=lambda r: int(r['timepoint']))
    if not recs:
        return
    cols = list(dict.fromkeys(c for r in recs for c in r.get('colours', ())))
    ts = [int(r['timepoint']) - 1 for r in recs]
    rec_l = levels_record(ts, {c: [float((r.get('levels') or {}).get(c, float('nan')))
                                    for r in recs] for c in cols})
    doc.setdefault('levels', {})[g] = rec_l
    gname = _clean(cat.groups[g].name)
    fixed = doc['composite_ranges'].setdefault(g, {})
    for n, r in enumerate(recs):
        _check(cancel)
        path = os.path.join(folder, *str(r['file']).split('/'))
        if r.get('steadied') or not os.path.isfile(path):
            continue
        if status_cb is not None and n % 10 == 0:
            status_cb(f'{cat.groups[g].name}: brightness steadied through the timepoints '
                      f'({n + 1} of {len(recs)})...')
        have, zs = list(r['colours']), list(r.get('z_planes') or [1])
        fac = level_factors(rec_l, int(r['timepoint']) - 1)
        with tifffile.TiffFile(path) as tf:
            planes = {(i, c): tf.pages[i * len(have) + ci].asarray()
                      for i in range(len(zs)) for ci, c in enumerate(have)}
        for (i, c), a in list(planes.items()):
            f = float(fac.get(c, 1.0))
            if abs(f - 1.0) > 1e-6:
                out = a.astype(np.float32) * f
                if np.issubdtype(a.dtype, np.integer):
                    out = np.clip(np.rint(out), 0, np.iinfo(a.dtype).max)
                planes[(i, c)] = out.astype(a.dtype)
        how = dict(r.get('how') or {})
        for c in have:
            how[c] = (str(how.get(c, '')) + f'; brightness x {float(fac.get(c, 1.0)):.4f} '
                      f'(steadied through the timepoints)')
        first = planes[(0, have[0])]
        guard(path)
        tmp = path + '.part'
        op.write_hyperstack(tmp, (planes[(i, c)] for i in range(len(zs)) for c in have),
                            len(zs), have, first.shape[0], first.shape[1], first.dtype,
                            ranges={c: tuple(v) for c, v in (r.get('ranges') or {}).items()},
                            um_per_px=r.get('um_per_px') or 0.0,
                            info='LumaViewPro processed: '
                                 + '; '.join(f'{c}: {how[c]}' for c in have))
        _swap(tmp, path)
        r['how'], r['steadied'] = how, True
        r['factors'] = {c: round(float(fac.get(c, 1.0)), 5) for c in have}
        if composite and len(have) > 1:
            for c in have:
                if c not in fixed:
                    fixed[c] = [float(v) for v in ((ranges_view.get(c) if ranges_view
                                                    else None) or r['ranges'][c])]
            for i, z1 in enumerate(zs):
                crel = _slice_rel(gname, int(r['timepoint']) - 1, int(z1) - 1, len(recs), len(zs))
                cpath = os.path.join(folder, *crel.split('/'))
                guard(cpath)
                rgb = composite_of({c: planes[(i, c)] for c in have},
                                   {c: tuple(fixed[c]) for c in have}, tints)
                write_rgb(cpath, rgb, r.get('um_per_px'))
                doc['composites'] = [x for x in doc['composites'] if x.get('file') != crel]
                doc['composites'].append({'file': crel, 'well': g,
                                          'timepoint': int(r['timepoint']),
                                          'z_plane': int(z1), 'colours': have,
                                          'time_s': r.get('time_s')})
        del planes
        _write_json(os.path.join(folder, PROCESSED_FILE), doc)


def processed_frames(folder: str, well: str, channels=None, timepoints=None, z=None,
                     side: int = VIDEO_SIDE, cancel=None):
    """The files of one well in a processed folder, one at a time:
    ``(timepoint from 0, {colour: plane}, um per pixel of the planes, seconds
    since the run started or None)``. Planes larger than ``side`` are reduced
    by a whole factor; ``z``: the plane wanted (from 0; None: the middle of
    those in the file)."""
    doc = processed_info(folder) or {}
    files = sorted((f for f in doc.get('files', ())
                    if f.get('well') == well and not f.get('removed')),
                   key=lambda f: f.get('timepoint', 0))
    want_t = None if timepoints is None else {int(t) for t in timepoints}
    for rec in files:
        _check(cancel)
        t = int(rec['timepoint']) - 1
        if want_t is not None and t not in want_t:
            continue
        path = os.path.join(folder, *str(rec['file']).split('/'))
        if not os.path.isfile(path):
            continue
        cols = list(rec.get('colours') or ())
        zs = list(rec.get('z_planes') or [1])
        zi = len(zs) // 2
        if z is not None and (int(z) + 1) in zs:
            zi = zs.index(int(z) + 1)
        raw, f = {}, 1
        with tifffile.TiffFile(path) as tf:
            for ci, c in enumerate(cols):
                if channels is not None and c not in channels:
                    continue
                img = tf.pages[zi * len(cols) + ci].asarray()
                f = max(int(max(img.shape) // max(int(side), 1)), 1)
                raw[c] = _reduce(img, f) if f > 1 else img
        if raw:
            um = rec.get('um_per_px')
            yield t, raw, (float(um) * f if um else None), rec.get('time_s')


def video_path(dest: str, well: str, fps: float, fmt: str) -> str:
    """``<dest>/videos/<well>_<fps>fps.<ext>``; with ``_2``, ``_3`` ... when
    there is one already (nothing is written over)."""
    import video_tools as vt
    base = vt.output_path(os.path.join(dest, VIDEO_DIR), well, fps, fmt)
    stem, ext = os.path.splitext(base)
    path, k = base, 2
    while os.path.exists(path):
        path = f'{stem}_{k}{ext}'
        k += 1
    return path


HYPERSTACK_FMT = 'hyperstack'    # make_videos: a TIFF with the colours separate
HYPERSTACK_SIDE = 4096           # stitched for it: a picture about this size


def channel_movie_path(dest: str, well: str, fps: float) -> str:
    """``<dest>/videos/<well>_<fps>fps_channels.tif`` (``_2``, ... when taken)."""
    base = os.path.join(dest, VIDEO_DIR, f'{_clean(well)}_{fps:g}fps_channels')
    path, k = base + '.tif', 2
    while os.path.exists(path):
        path = f'{base}_{k}.tif'
        k += 1
    return path


def make_videos(cat: Catalogue, dest: str, wells, fmt: str = 'mp4', fps: float = 5.0, *,
                channels=None, shading: bool = True, selection: Selection | None = None,
                ranges: dict | None = None, tints: dict | None = None, z=None,
                size='1080p', status_cb=None, cancel=None, ref=None, even: bool = False,
                petals: bool = False, flatten=None, denoise: str = 'off',
                fuse: bool = False, gamma: float = 1.0,
                turned: bool | None = None, sweep: bool = False,
                steady: bool = False, bleed: bool = False, shared: bool = False) -> list[dict]:
    """One video per well in ``<dest>/videos/<well>_<fps>fps.<ext>``: the kept
    timepoints, the kept channels as a composite with fixed brightness
    (``ranges``; a colour without one: from the first frame), fitted to
    ``size``, the well's name and the time since the run started top left, a
    scale bar bottom right. When ``dest`` is a processed folder of this run
    the frames come from its files; otherwise each frame is stitched (and
    shading-corrected, ``shading``; darkfield petals, ``petals``; the well
    evened out, ``even``) as ``process_run`` would. In the run
    only in its own folder or a processed folder, never over a file.

    Owner's rule (2026-12-22): a video must look like the raw data being
    played. So by default nothing is changed but the stitching (no evening
    out, no petals; the flat field only where one was MEASURED,
    ``process_gain``), the brightness is the view's (``ranges``, else each
    colour's percentiles in the first frame, as the viewer shows a well),
    on the view's curve (``gamma``), and a run's picture is turned by 180
    degrees as the viewer draws it (``turned``; None: ``view_turned(cat)``),
    so A1 is top left. Returns ``video_tools.write``'s record of each video
    (with 'well' and 'from')."""
    import video_tools as vt
    sel = selection if selection is not None else Selection()
    dest = check_destination(cat, dest)
    channels = sel.keep_colours(cat.colours) if channels is None else list(channels)
    if not channels:
        raise ValueError('no channel is ticked')
    wells = [g for g in sel.groups(wells) if g in cat.groups]
    if not wells:
        raise ValueError('no well to make a video of')
    done_doc = processed_info(dest, cat, run_of_groups(cat, wells))
    gains: dict = {}
    evens: dict = {}
    dn_state: dict = {'level': denoise or 'off'}
    # (a processed folder made with the fused picture holds it as a colour)
    read_ch = list(channels) + ([well_file.FUSED] if fuse else [])

    def evening_of(g, t0):
        if not even:
            return None
        if g not in evens:
            evens[g] = well_evenings(cat, g, channels, sel, t0, gains, ref, cancel, status_cb)
        return evens[g]
    if turned is None:
        turned = view_turned(cat)
    out = []
    for n, g in enumerate(wells):
        _check(cancel)
        name = cat.groups[g].name
        ps = [p for p in cat.groups[g].positions.values() if p.site not in sel.tiles_of(g)]
        ts = sel.timepoints(sorted({t for p in ps for t in p.parts}))
        fixed = dict(ranges or {})
        # (a processed folder whose stitched pictures were not kept is
        # stitched again for the video)
        ready = done_doc is not None and any(f.get('well') == g and not f.get('removed')
                                             for f in done_doc['files'])

        def frames(g=g, name=name, ts=ts, fixed=fixed, ready=ready):
            if ready:
                source = processed_frames(dest, g, read_ch, ts, z, cancel=cancel)
            else:
                source = _stitched_frames(g, ts)
            target = None
            for t, raw, um, when in source:
                for c, a in raw.items():
                    fixed.setdefault(c, auto_range(a, inner=well_inner(cat, g)))
                rgb = view_rgb(raw, fixed, tints, gamma)
                if turned:
                    rgb = turn_180(rgb)
                if target is None:
                    target = vt.fit_size(rgb.shape[1], rgb.shape[0], size)
                scale = target[0] / float(rgb.shape[1])
                frame = vt.conform(rgb, target)
                if um:
                    frame = vt.draw_scale_bar(frame, um / scale, 'br')
                if when is None:
                    when = time_of(cat, t, g)
                yield vt.stamp(frame, f'{name}   ' + (stamp_clock(when) if when is not None
                                                      else f't {t + 1}'), 'tl')

        def _stitched_frames(g, ts):
            if not gains:
                gains.update(run_fixes(cat, channels, sel, None, shading, petals, cancel,
                                               flatten=flatten, bleed=bleed, shared=shared,
                                               status_cb=status_cb))
            lvl = auto_level(list(cat.groups[g].positions.values()), VIDEO_SIDE)
            how = dict(level=lvl, max_pixels=float(VIDEO_SIDE) ** 2,
                       z='mid' if z is None else z, anchor_t=ts[0], ref=ref,
                       evening=evening_of(g, ts[0]), denoise=dn_state, fuse=fuse,
                       petals=petals, sweep=sweep)
            # (steadied: every frame is made twice, first for its level)
            lev = well_levels(cat, g, channels, ts, gains, sel, cancel=cancel,
                              status_cb=status_cb, **how) if steady and len(ts) > 1 else None
            for t in ts:
                got = process_planes(cat, g, t, channels, gains, sel, cancel=cancel,
                                     scale=level_factors(lev, t), **how)
                if got is None:
                    continue
                mid = len(got['z']) // 2
                yield (t, {c: got['planes'][(mid, c)] for c in got['colours']},
                       got['um_per_px'], None)

        if fmt == HYPERSTACK_FMT:
            # Every timepoint, colour and plane, colours separate (adjustable
            # in Fiji): from the processed files, else stitched for it.
            path = channel_movie_path(dest, name, fps)
            if _norm(path) in _sources(cat):
                raise ValueError(f'{path} is one of the data files: not written over')
            if status_cb is not None:
                status_cb(f'Time-lapse TIFF of {name} ({n + 1} of {len(wells)})...')
            if ready:
                source = _processed_well_frames(dest, done_doc, g, read_ch, ts, cancel)
                times = [f.get('time_s') for f in sorted(
                    (f for f in done_doc['files'] if f.get('well') == g
                     and not f.get('removed')
                     and int(f['timepoint']) - 1 in ts), key=lambda f: int(f['timepoint']))]
                um = next((f.get('um_per_px') for f in done_doc['files']
                           if f.get('well') == g and f.get('um_per_px')), None)
                n_t = len(times)
            else:
                if not gains:
                    gains.update(run_fixes(cat, channels, sel, None, shading, petals, cancel,
                                               flatten=flatten, bleed=bleed, shared=shared,
                                               status_cb=status_cb))
                lvl = auto_level(ps, HYPERSTACK_SIDE)
                got_um = []

                def source(g=g, ts=ts, lvl=lvl, got_um=got_um):
                    for t in ts:
                        got = process_planes(cat, g, t, channels, gains,
                                             sel, level=lvl,
                                             max_pixels=float(HYPERSTACK_SIDE) ** 2,
                                             z='all' if z is None else z, anchor_t=ts[0],
                                             cancel=cancel, ref=ref,
                                             evening=evening_of(g, ts[0]),
                                             denoise=dn_state, fuse=fuse, petals=petals, sweep=sweep)
                        if got is None:
                            continue
                        got_um.append(got['um_per_px'])
                        yield (t, time_of(cat, t, g),
                               {(k, c): got['planes'][(k, c)]
                                for k in range(len(got['z'])) for c in got['colours']})
                source = source()
                times = [time_of(cat, t, g) for t in ts]
                um = None
                n_t = len(ts)
            # (the pixel size of a picture stitched on the way is known after
            # its first timepoint: the first frame is taken before writing)
            first = next(source, None)
            if first is None:
                continue
            if um is None and not ready:
                um = got_um[0] if got_um else None
            import itertools
            info = write_channel_timelapse(
                path, itertools.chain([first], source), n_t, um_per_px=um,
                ranges={c: v for c, v in fixed.items() if c in channels} or None, fps=fps,
                interval_s=_interval(times), cancel=cancel,
                info=f'LumaViewPro: {name}, every timepoint kept, colours separate')
            info.update(well=g, **{'from': 'the processed files' if ready
                                   else 'stitched for the video'})
            out.append(info)
            continue
        path = video_path(dest, _clean(name), fps, fmt)
        if _norm(path) in _sources(cat):
            raise ValueError(f'{path} is one of the data files: not written over')
        if status_cb is not None:
            status_cb(f'Video of {name} ({n + 1} of {len(wells)})...')
        info = vt.write(path, frames(), fps, fmt, cancel=cancel,
                        progress=(lambda k, name=name, of=len(ts): status_cb(
                            f'Video of {name}: frame {k} of {of}')) if status_cb else None)
        info.update(well=g, **{'from': 'the processed files' if ready
                               else 'stitched for the video'})
        out.append(info)
    return out


def export_view(path: str, image: np.ndarray, um_per_px: float | None = None,
                cat: Catalogue | None = None) -> str:
    """Write the picture shown (an RGB view or the data itself) as TIFF or
    PNG (by the extension). Never over a data file of ``cat``."""
    if cat is not None:
        _guard(cat, path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    low = path.lower()
    img = np.asarray(image)
    if low.endswith('.png'):
        if cv2 is not None:
            data = img[..., ::-1] if img.ndim == 3 else img
            ok, buf = cv2.imencode('.png', np.ascontiguousarray(data))
            if not ok:
                raise IOError(f'could not encode {path}')
            with open(path, 'wb') as f:
                f.write(buf.tobytes())
        else:
            from PIL import Image as _PIL
            _PIL.fromarray(img).save(path)
    elif low.endswith(('.tif', '.tiff')):
        _write_tiff(path, img, um_per_px)
    else:
        raise ValueError('export as .tiff or .png')
    return path


# ------------------------------------------------------------- inspection
#
# Opening one file, pictures with all their pages, what is known about a
# position and a run, and what is measured in the picture shown (the value
# under the pointer, histogram, statistics, a line's profile). Used by
# data_viewer_ui.py; nothing here writes.

_PLAIN_EXT = ('.png', '.jpg', '.jpeg', '.bmp')
PICTURE_EXT = ('.tif', '.tiff') + _PLAIN_EXT
_T_FILE = re.compile(r'^(?P<stem>.*_t)(?P<t>\d{3,6})(?P<rest>(?:\.ome)?\.[A-Za-z]+)$', re.I)
_FREE_TINTS = ((0.0, 1.0, 0.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 0.0),
               (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
_UM_PER = {'nm': 1e-3, 'um': 1.0, 'micron': 1.0, 'microns': 1.0, '\u00b5m': 1.0,
           '\u03bcm': 1.0, 'mm': 1e3, 'cm': 1e4, 'm': 1e6, 'inch': 25400.0, 'in': 25400.0}


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _same_file(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


class Picture:
    """Any picture file with ALL its pages: a TIFF / OME-TIFF / ImageJ
    hyperstack (its channels, z planes and timepoints from its axes), a PNG
    or JPEG. ``read(colour, t, z, level)`` gives one plane as it is stored
    (or the mean of 2**level x 2**level samples: from the reduced copies the
    file holds when it has them).

    A file named ``<name>_t0001.tiff`` whose folder holds ``<name>_t0002...``
    and which has no time axis of its own gets one from those files (the
    stitched pictures of a run: one hyperstack per timepoint); ``t0`` is the
    file that was opened."""

    def __init__(self, path: str, series: int = 0, siblings: bool = True):
        self.path = os.path.abspath(path)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(self.path)
        self.series = int(series)
        self.n_series = 1
        self.series_names: list[str] = []
        self.kind = 'picture'
        self.axes = 'YX'
        self.full_shape: tuple = ()
        self.shape = (0, 0)             # rows, columns
        self.dtype = 'uint8'
        self.bits: int | None = None    # significant bits, when the file says
        self.rgb = False
        self.channels: list[str] = ['C1']
        self.tints: dict = {}           # for names data_viewer.TINTS does not have
        self.n_z = 1
        self.n_t = 1
        self.um_per_px = 0.0
        self.z_step_um: float | None = None
        self.interval_s: float | None = None
        self.stored_levels = 1
        self.description = ''
        self.planes: dict = {}          # (c, z, t) -> what the file says of that plane
        self.stage: tuple | None = None
        self.files = [self.path]        # one per timepoint when time is across files
        self.t_numbers: list[int] = []
        self.t0 = 0
        self._roles: dict = {}          # axis -> 'C' | 'Z' | 'T' | 'S' | None
        self._yx = (0, 1)
        self._sample_c = False          # the colours are the samples of a page
        if self.path.lower().endswith(_PLAIN_EXT):
            self._open_plain()
        else:
            self._open_tiff()
        if siblings and self.n_t == 1:
            self._time_from_files()

    # --- what the file is

    def _open_plain(self):
        img = read_product(self.path, 0)
        self.kind = os.path.splitext(self.path)[1][1:].upper()
        self.shape = (int(img.shape[0]), int(img.shape[1]))
        self.full_shape = tuple(img.shape)
        self.dtype = str(img.dtype)
        self.rgb = img.ndim == 3
        self.axes = 'YXS' if self.rgb else 'YX'
        self.channels = ['RGB'] if self.rgb else [self._name_from_file() or 'C1']

    def _name_from_file(self) -> str:
        tokens = re.split(r'[^A-Za-z0-9]+', os.path.basename(self.path).upper())
        return next((c for c in CHANNELS if c in tokens), '')

    def _open_tiff(self):
        if tifffile is None:
            raise RuntimeError('reading TIFFs needs the tifffile package')
        with tifffile.TiffFile(self.path) as tf:
            if not tf.series:
                raise ValueError(f'{self.path}: no picture in this file')
            self.n_series = len(tf.series)
            self.series = min(max(self.series, 0), self.n_series - 1)
            self.series_names = [str(getattr(s, 'name', '') or f'image {i + 1}')
                                 for i, s in enumerate(tf.series)]
            s = tf.series[self.series]
            self.axes = str(s.axes)
            self.full_shape = tuple(int(n) for n in s.shape)
            self.dtype = str(s.dtype)
            self.stored_levels = max(len(getattr(s, 'levels', ()) or ()), 1)
            self.kind = ('OME-TIFF' if tf.is_ome else 'ImageJ TIFF' if tf.is_imagej
                         else 'TIFF')
            page = tf.pages[0]
            try:
                self.description = str(page.description or '')
            except Exception:
                self.description = ''
            self._axes_roles()
            names = None
            if tf.is_ome:
                try:
                    names = self._ome(tf.ome_metadata)
                    self.description = ''
                except Exception:
                    names = None
            elif tf.is_imagej:
                try:
                    names = self._imagej(tf.imagej_metadata or {}, page)
                except Exception:
                    names = None
            if self.um_per_px <= 0:
                self._resolution(page, '')
            if self.bits is None:
                try:
                    self.bits = int(page.bitspersample)
                except Exception:
                    self.bits = None
        n_c = self._size('C')
        if self.rgb:
            self.channels = ['RGB']
        else:
            if not names or len(names) != n_c or len(set(names)) != n_c:
                one = self._name_from_file() if n_c == 1 else ''
                names = [one or 'C1'] if n_c == 1 else [f'C{i + 1}' for i in range(n_c)]
            self.channels = [str(n) for n in names]
            for i, c in enumerate(self.channels):
                if known_colour(c):
                    self.tints.pop(c, None)     # its name decides (owner's rule)
                elif c not in self.tints and n_c > 1:
                    self.tints[c] = _FREE_TINTS[i % len(_FREE_TINTS)]
        self.n_z = self._size('Z')
        self.n_t = self._size('T')

    def _axes_roles(self):
        axes, shape = self.axes, self.full_shape
        if 'Y' in axes and 'X' in axes:
            iy, ix = axes.index('Y'), axes.index('X')
        elif axes and axes[-1] == 'S' and len(shape) >= 3:
            iy, ix = len(shape) - 3, len(shape) - 2
        else:
            iy, ix = len(shape) - 2, len(shape) - 1
        self.shape = (shape[iy], shape[ix])
        self._yx = (iy, ix)
        roles: dict = {}
        taken = set()
        for i, ax in enumerate(axes):
            if i in (iy, ix):
                continue
            if ax == 'S':
                if shape[i] in (3, 4) and self.dtype == 'uint8':
                    self.rgb = True
                    roles[i] = 'S'
                    continue
                if 'C' not in axes:
                    self._sample_c = True
                    roles[i] = 'C'
                    taken.add('C')
                    continue
            role = ax if ax in ('C', 'Z', 'T') and ax not in taken else None
            roles[i] = role
            if role:
                taken.add(role)
        # Axes that say nothing (I, Q, R...): time, then z, then colour.
        for i, role in list(roles.items()):
            if role is None and shape[i] > 1:
                free = next((r for r in 'TZC' if r not in taken), None)
                if free:
                    roles[i] = free
                    taken.add(free)
        self._roles = roles

    def _size(self, role: str) -> int:
        for i, r in self._roles.items():
            if r == role:
                return int(self.full_shape[i])
        return 1

    def _resolution(self, page, unit: str):
        """um per pixel from the TIFF's resolution (``unit``: ImageJ's; else
        the tag's centimetre / inch, unless it is a printer's dpi)."""
        try:
            num, den = page.tags['XResolution'].value
            if not num or not den:
                return
            per_unit = float(num) / float(den)          # pixels per unit
            unit = (unit or '').strip().lower()
            if unit in _UM_PER:
                self.um_per_px = _UM_PER[unit] / per_unit
                return
            ru = int(page.tags['ResolutionUnit'].value)
            scale = {2: 25400.0, 3: 1e4}.get(ru)
            if scale:
                um = scale / per_unit
                if um < 100.0:
                    self.um_per_px = um
        except Exception:
            pass

    def _imagej(self, meta: dict, page):
        unit = str(meta.get('unit') or '').strip().lower()
        self._resolution(page, unit)
        sp = _num(meta.get('spacing'))
        if sp and unit in _UM_PER:
            self.z_step_um = sp * _UM_PER[unit]
        self.interval_s = _num(meta.get('finterval'))
        info = meta.get('Info')
        if info:
            self.description = str(info)
        n_c = self._size('C')
        names = None
        labels = meta.get('Labels')
        if isinstance(labels, str):
            labels = [labels]
        if labels and len(labels) >= n_c:
            # ImageJ's order is colour fastest: the first labels are the colours'.
            first = [str(lab).split()[0] if str(lab).split() else '' for lab in labels[:n_c]]
            names = first if len(set(first)) == n_c and all(first) else \
                [str(lab) for lab in labels[:n_c]]
        luts = meta.get('LUTs')
        if names and luts is not None and len(luts) >= n_c:
            for name, lut in zip(names, luts):
                if known_colour(name):
                    continue        # its name decides its colour
                try:
                    top = np.asarray(lut)[:, -1].astype(np.float32) / 255.0
                    self.tints[name] = (float(top[0]), float(top[1]), float(top[2]))
                except Exception:
                    pass
        return names

    def _ome(self, xml: str):
        import xml.etree.ElementTree as ET
        root = ET.fromstring(xml)
        ns = root.tag[:root.tag.index('}') + 1] if root.tag.startswith('{') else ''
        images = root.findall(f'{ns}Image')
        if not images:
            return None
        if len(images) == self.n_series:
            self.series_names = [im.get('Name') or f'image {i + 1}'
                                 for i, im in enumerate(images)]
        im = images[min(self.series, len(images) - 1)]
        label = im.find(f'{ns}StageLabel')
        if label is not None and _num(label.get('X')) is not None \
                and _num(label.get('Y')) is not None:
            self.stage = (_num(label.get('X')), _num(label.get('Y')),
                          label.get('XUnit') or 'reference frame')
        px = im.find(f'{ns}Pixels')
        if px is None:
            return None
        size = _num(px.get('PhysicalSizeX'))
        if size:
            unit = (px.get('PhysicalSizeXUnit') or '\u00b5m').strip().lower()
            self.um_per_px = size * _UM_PER.get(unit, 1.0)
        zs = _num(px.get('PhysicalSizeZ'))
        if zs:
            self.z_step_um = zs * _UM_PER.get(
                (px.get('PhysicalSizeZUnit') or '\u00b5m').strip().lower(), 1.0)
        self.interval_s = _num(px.get('TimeIncrement'))
        bits = _num(px.get('SignificantBits'))
        if bits:
            self.bits = int(bits)
        names = []
        for i, ch in enumerate(px.findall(f'{ns}Channel')):
            name = ch.get('Name') or f'C{i + 1}'
            names.append(name)
            col = _num(ch.get('Color'))
            if col is not None and not known_colour(name):
                v = int(col) & 0xFFFFFFFF
                rgb = ((v >> 24) & 255, (v >> 16) & 255, (v >> 8) & 255)
                if any(rgb):
                    self.tints[name] = tuple(c / 255.0 for c in rgb)
        for pl in px.findall(f'{ns}Plane'):
            key = (int(pl.get('TheC') or 0), int(pl.get('TheZ') or 0), int(pl.get('TheT') or 0))
            d = {}
            for attr, k in (('ExposureTime', 'exposure_ms'), ('DeltaT', 't_s'),
                            ('PositionX', 'x_um'), ('PositionY', 'y_um'),
                            ('PositionZ', 'z_um')):
                v = _num(pl.get(attr))
                if v is not None:
                    d[k] = v
            unit = (pl.get('ExposureTimeUnit') or 's').strip().lower()
            if 'exposure_ms' in d:
                d['exposure_ms'] *= {'s': 1000.0, 'ms': 1.0, '\u00b5s': 1e-3,
                                     'us': 1e-3}.get(unit, 1000.0)
            self.planes[key] = d
        return names or None

    def _time_from_files(self):
        folder, name = os.path.split(self.path)
        m = _T_FILE.match(name)
        if not m:
            return
        stem, rest = m.group('stem').lower(), m.group('rest').lower()
        found = []
        try:
            for n in os.listdir(folder):
                k = _T_FILE.match(n)
                if k and k.group('stem').lower() == stem and k.group('rest').lower() == rest:
                    found.append((int(k.group('t')), os.path.join(folder, n)))
        except OSError:
            return
        if len(found) < 2:
            return
        found.sort()
        self.files = [p for _t, p in found]
        self.t_numbers = [t for t, _p in found]
        self.n_t = len(found)
        self.t0 = next((i for i, p in enumerate(self.files) if _same_file(p, self.path)), 0)

    # --- reading

    @property
    def time_across_files(self) -> bool:
        return len(self.files) > 1

    @property
    def um(self) -> float:
        return self.um_per_px if self.um_per_px > 0 else 1.0

    def auto_level(self, max_side: int = 4096) -> int:
        k = 0
        while max(self.shape) // (2 ** k) > max_side:
            k += 1
        return k

    def file_of(self, t: int = 0) -> str:
        if self.time_across_files:
            return self.files[min(max(int(t), 0), len(self.files) - 1)]
        return self.path

    def read(self, colour: str | int = 0, t: int = 0, z: int = 0, level: int = 0) -> np.ndarray:
        """One plane (rows x columns; a colour picture rows x columns x 3)."""
        if isinstance(colour, str):
            c = self.channels.index(colour) if colour in self.channels else 0
        else:
            c = int(colour)
        level = max(int(level), 0)
        path = self.file_of(t)
        if path.lower().endswith(_PLAIN_EXT):
            return _reduce(read_product(path, 0), 2 ** level)
        t_in = 0 if self.time_across_files else min(max(int(t), 0), self.n_t - 1)
        z = min(max(int(z), 0), self.n_z - 1)
        with tifffile.TiffFile(path) as tf:
            s = tf.series[min(self.series, len(tf.series) - 1)]
            levels = list(getattr(s, 'levels', None) or [s])
            lv = min(level, len(levels) - 1)
            img = self._plane(path, levels[lv], lv, c, z, t_in)
        return _reduce(img, 2 ** (level - lv))

    def _plane(self, path, series, lv, c, z, t):
        want = {'C': c, 'Z': z, 'T': t}
        shape = self.full_shape
        flat, n = 0, 1
        sel = []
        for i in range(len(shape)):
            role = self._roles.get(i)
            if i in self._yx or role == 'S':
                sel.append(slice(None))
                continue
            k = min(max(int(want.get(role, 0)), 0), shape[i] - 1) if role else 0
            sel.append(k)
            if role == 'C' and self._sample_c:
                continue
            flat = flat * shape[i] + k
            n *= shape[i]
        pages = series.pages
        img = None
        if len(pages) == n and pages[flat] is not None:
            img = np.squeeze(pages[flat].asarray())
            if self._sample_c and img.ndim == 3:
                n_c = self._size('C')
                k = min(max(int(c), 0), n_c - 1)
                img = img[..., k] if img.shape[-1] == n_c else img[k]
        if img is None:
            try:
                whole = tifffile.memmap(path, series=self.series, level=lv, mode='r')
            except Exception:
                whole = series.asarray()
            img = np.array(whole[tuple(sel)])
        if self.rgb and img.ndim == 3:
            if img.shape[-1] not in (3, 4) and img.shape[0] in (3, 4):
                img = np.moveaxis(img, 0, -1)
            img = img[..., :3]
        while img.ndim > 2 and not self.rgb:
            img = img[0]
        return img

    # --- in words

    def info(self, t: int = 0, z: int = 0) -> dict:
        """What the file says of itself (and of the planes at ``t``, ``z``)."""
        path = self.file_of(t)
        d = {'kind': self.kind, 'file': path, 'axes': self.axes,
             'stored_shape': list(self.full_shape),
             'width_px': self.shape[1], 'height_px': self.shape[0], 'dtype': self.dtype,
             'bits': self.bits, 'um_per_px': self.um_per_px or None,
             'z_planes': self.n_z, 'z_step_um': self.z_step_um,
             'timepoints': self.n_t, 'timepoint': int(t) + 1,
             'interval_s': self.interval_s, 'levels': self.stored_levels,
             'images_in_file': self.n_series, 'description': self.description[:600]}
        if self.time_across_files:
            d['time_from'] = f'{len(self.files)} files, one per timepoint'
        if self.stage is not None:
            d['stage_x'], d['stage_y'], d['stage_unit'] = self.stage
        try:
            d['size_bytes'] = os.path.getsize(path)
        except OSError:
            pass
        t_in = 0 if self.time_across_files else int(t)
        cols = {}
        for i, c in enumerate(self.channels):
            pl = self.planes.get((i, int(z), t_in)) or self.planes.get((i, 0, t_in)) or {}
            cols[c] = dict(pl)
        d['colours'] = cols
        ts = [v['t_s'] for v in cols.values() if 't_s' in v]
        if ts:
            d['time_s'] = min(ts)
        return {k: v for k, v in d.items() if v is not None}

    def summary(self) -> str:
        parts = [self.kind, f'{self.shape[1]} x {self.shape[0]} px', self.dtype,
                 ', '.join(self.channels)]
        if self.n_z > 1:
            parts.append(f'{self.n_z} z planes')
        if self.n_t > 1:
            parts.append(f'{self.n_t} timepoints'
                         + (' (one file each)' if self.time_across_files else ''))
        if self.um_per_px > 0:
            parts.append(f'{self.um_per_px:.4g} um per pixel')
        if self.n_series > 1:
            parts.append(f'image {self.series + 1} of {self.n_series} in the file')
        return '; '.join(parts)


def pictures_beside(path: str, limit: int = 2000) -> list[str]:
    """The picture files in the folder of ``path`` (itself among them)."""
    folder = os.path.dirname(os.path.abspath(path))
    try:
        names = sorted(os.listdir(folder), key=_natural)
    except OSError:
        names = [os.path.basename(path)]
    out = [os.path.join(folder, n) for n in names if n.lower().endswith(PICTURE_EXT)]
    if len(out) > limit:
        out = out[:limit]
    if not any(_same_file(p, path) for p in out):
        out.insert(0, os.path.abspath(path))
    return out


def find_file(cat: Catalogue, path: str):
    """(group, site, timepoint) of the position that ``path`` holds images
    of, or None when it is not one of the catalogue's data files."""
    want = os.path.normcase(os.path.abspath(path))
    for g in cat.groups.values():
        for p in g.positions.values():
            for t, parts in p.parts.items():
                for source, _key, _t_in in parts:
                    if isinstance(source, _TiffSet):
                        for (ft, _c, _z), fp in source.paths.items():
                            if os.path.normcase(os.path.abspath(fp)) == want:
                                return g.key, p.site, int(ft)
                    elif os.path.normcase(os.path.abspath(getattr(source, 'path', ''))) == want:
                        return g.key, p.site, int(t)
    return None


def run_root(path: str, levels: int = 4) -> str | None:
    """The folder of the run / scan / recording that ``path`` lies in (the
    nearest folder above it with the run's record), else None."""
    d = os.path.dirname(os.path.abspath(path))
    for _ in range(max(int(levels), 1)):
        if any(os.path.exists(os.path.join(d, m)) for m, _k in _MARKERS):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


@dataclass
class Opened:
    """What ``open_path`` found: a catalogue (of the run the file belongs to,
    of the folder, or an empty one listing the pictures beside the file) and
    what to show first: a position (``group``, ``site``, ``t``) or a
    ``picture``."""
    path: str
    cat: Catalogue
    picture: Picture | None = None
    group: str = ''
    site: str = ''
    t: int | None = None
    what: str = ''

    @property
    def kind(self) -> str:
        return 'picture' if self.picture is not None else 'run'


def open_path(path: str, status_cb=None, cancel=None) -> Opened:
    """Open a folder, a ``.zarr`` store or ONE file of any kind.

    - A folder: as ``open_folder``.
    - A file (or store) that belongs to a run, a tile scan or a recording
      (its folder, or one up to four above it, holds the run's record): that
      run is opened, with the file's position and timepoint to show first.
      A picture made FROM a run (``stitched/C4_stitched_t0001.tiff``) opens
      the run too, with that picture shown.
    - A well / position / run file on its own: its positions.
    - Anything else: a ``Picture`` (all its pages), the other pictures of its
      folder listed as products."""
    path = os.path.abspath(str(path).strip().strip('"'))
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    is_store = os.path.isdir(path) and path.lower().endswith('.zarr')
    if os.path.isdir(path) and not is_store:
        cat = open_folder(path, status_cb, cancel)
        return Opened(path=path, cat=cat, what=cat.summary())
    if not is_store and not path.lower().endswith(PICTURE_EXT):
        raise ValueError(f'{os.path.basename(path)}: not a TIFF, OME-TIFF, PNG, JPEG or '
                         f'.zarr store')
    root = run_root(path)
    if root is not None:
        if status_cb is not None:
            status_cb(f'{os.path.basename(path)} belongs to {root}: reading the run...')
        cat = open_folder(root, status_cb, cancel)
        hit = find_file(cat, path)
        if hit is not None:
            return Opened(path=path, cat=cat, group=hit[0], site=hit[1], t=hit[2],
                          what=f'{cat.groups[hit[0]].name} {hit[1]} of {root}')
        if is_store:
            raise ValueError(f'{path}: not a store this app wrote')
        if not any(_same_file(p, path) for p in cat.products):
            cat.products.append(path)
        pic = Picture(path)
        return Opened(path=path, cat=cat, picture=pic, what=pic.summary())
    cat = open_folder(path, None, cancel)
    if cat.groups:
        hit = find_file(cat, path)
        if hit is None:
            g = next(iter(cat.groups.values()))
            hit = (g.key, next(iter(g.positions), ''), None)
        return Opened(path=path, cat=cat, group=hit[0], site=hit[1], t=hit[2],
                      what=cat.summary())
    if is_store:
        raise ValueError(f'{path}: not a Zarr store this app wrote (other Zarr stores '
                         f'are not read)')
    pic = Picture(path)
    cat = Catalogue(root=os.path.dirname(path))
    cat.products = pictures_beside(path)
    return Opened(path=path, cat=cat, picture=pic, what=pic.summary())


# --- what is known about a position and a run

def _first(*values):
    for v in values:
        if v is not None and v != '' and v != {} and v != []:
            return v
    return None


def _colour_settings(*docs) -> dict:
    """{colour: its settings} from the first of ``docs`` that has them."""
    for d in docs:
        if not isinstance(d, dict):
            continue
        for key in ('colours', 'channel_settings', 'colour_settings', 'channels'):
            v = d.get(key)
            if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
                return v
    return {}


def _settings_of(cs: dict, colour: str) -> dict:
    """Exposure, gain, LED current, binning and light of one colour, from its
    ``ChannelSettings`` as saved."""
    s = cs.get(colour) if isinstance(cs, dict) else None
    if not isinstance(s, dict):
        return {}
    out = {}
    for k_in, k_out in (('exposure_ms', 'set_exposure_ms'), ('gain_db', 'gain_db'),
                        ('led_power', 'led_ma'), ('led_ma', 'led_ma'),
                        ('binning', 'binning'), ('z_offset_um', 'z_offset_um')):
        v = _num(s.get(k_in))
        if v is not None:
            out[k_out] = v
    out['light'] = str(s.get('source') or colour)
    return out


def _run_of(cat: Catalogue, group: str | None = None, run: str | None = None) -> Run | None:
    if run is None and group is not None and group in cat.groups:
        run = cat.groups[group].run
    if run is not None and run in cat.runs:
        return cat.runs[run]
    return next(iter(cat.runs.values()), None)


def position_info(cat: Catalogue, group: str, site: str, t: int = 0) -> dict:
    """Everything known about one position at one timepoint: its file, well,
    site, time since the run started, z, stage position, objective, pixel
    size, bit depth, image size and, per colour, exposure (as recorded with
    the frame), gain, LED current, binning and light, and whether the frames
    were saved shading-corrected. From the position's ``.json``, the file's
    index, ``experiment.json`` / ``tile_scan.json`` / ``acquisition.json`` /
    ``timelapse.json``; what is not recorded is left out."""
    g = cat.groups[group]
    p = g.positions[site]
    run = _run_of(cat, group)
    rinfo = run.info if run is not None and isinstance(run.info, dict) else {}
    rrun = rinfo.get('run') if isinstance(rinfo.get('run'), dict) else {}
    t = int(t)
    d: dict = {'kind': run.kind if run is not None else 'folder', 'group': g.name,
               'well': g.well, 'site': site, 'timepoint': t + 1,
               'timepoints': len(p.timepoints),
               'width_px': int(p.shape[1]), 'height_px': int(p.shape[0]),
               'dtype': p.dtype, 'bits': 8 if p.dtype == 'uint8' else 16,
               'um_per_px': p.um_per_px or None, 'levels': p.n_levels,
               'stage_known': bool(p.xy_known)}
    if p.xy_known and p.x_um is not None and p.y_um is not None:
        d['stage_x_um'], d['stage_y_um'] = float(p.x_um), float(p.y_um)
    files: list[str] = []
    side: dict = {}
    doc: dict = {}
    planes: dict = {}               # colour -> [{z_index, z_um, t_s, exposure_ms}]
    for source, key, t_in in p.parts.get(t, ()):
        if isinstance(source, _TiffSet):
            for (ft, c, z), fp in sorted(source.paths.items(), key=lambda kv: str(kv[0])):
                if ft == t:
                    files.append(fp)
                    planes.setdefault(c, []).append({'z_index': z + 1})
            continue
        fp = getattr(source, 'path', '')
        if not fp or fp in files:
            continue
        files.append(fp)
        if side or doc:
            continue
        side = _load_json(well_file.sidecar_path(fp)) if os.path.isfile(fp) else {}
        if side.get('planes'):
            for pl in side['planes']:
                if isinstance(pl, dict) and pl.get('channel'):
                    planes.setdefault(pl['channel'], []).append(
                        {k: pl.get(k) for k in ('z_index', 'z_um', 't_s', 'exposure_ms')
                         if pl.get(k) is not None})
            continue
        try:
            doc = source.doc()
            image = source.image_index(key)
        except Exception:
            doc, image = {}, None
        for i, row in enumerate(doc.get('planes') or ()):
            if row[0] != image or int(row[3]) != int(t_in):
                continue
            pl = {'z_index': int(row[2]) + 1}
            for k in ('z_um', 't_s', 'exposure_ms'):
                lst = doc.get(k)
                if isinstance(lst, list) and i < len(lst) and lst[i] is not None:
                    pl[k] = lst[i]
            planes.setdefault(doc['channels'][row[1]], []).append(pl)
    d['file'] = files[0] if files else ''
    d['files'] = files
    dinfo = doc.get('info') if isinstance(doc.get('info'), dict) else {}
    acq = side.get('acquisition') if isinstance(side.get('acquisition'), dict) else {}
    d['written'] = side.get('written')
    d['protocol'] = _first(acq.get('protocol'), dinfo.get('protocol'), rinfo.get('name'))
    d['objective'] = _first(acq.get('objective'), dinfo.get('objective'), rrun.get('objective'),
                            rinfo.get('objective_name'), rinfo.get('objective'))
    d['z_step_um'] = _first(_num(side.get('z_step_um')), _num(doc.get('z_step_um')))
    if _num(rinfo.get('stage_z_um')) is not None:
        d['z_um'] = [float(rinfo['stage_z_um'])]
    cs = _colour_settings(acq, rinfo, dinfo)
    colours: dict = {}
    zs, ts = [], []
    for c in p.colours:
        e = _settings_of(cs, c)
        mine = sorted(planes.get(c, ()), key=lambda pl: pl.get('z_index') or 0)
        if mine:
            e['planes'] = len(mine)
            ex = [pl['exposure_ms'] for pl in mine if _num(pl.get('exposure_ms')) is not None]
            if ex:
                e['exposure_ms'] = float(ex[0])
            zz = [float(pl['z_um']) for pl in mine if _num(pl.get('z_um')) is not None]
            if zz:
                e['z_um'] = zz
                zs.extend(zz)
            tt = [float(pl['t_s']) for pl in mine if _num(pl.get('t_s')) is not None]
            if tt:
                e['t_s'] = tt[0]
                ts.extend(tt)
        if 'exposure_ms' not in e:
            v = _first(e.get('set_exposure_ms'),
                       _num(rinfo.get('exposure_ms')) if rinfo.get('channel') == c else None)
            if v is not None:
                e['exposure_ms'] = v
        e.pop('set_exposure_ms', None)
        colours[c] = e
    d['colours'] = colours
    d['z_planes'] = p.n_z()
    if zs:
        d['z_um'] = sorted(set(round(z, 3) for z in zs))
    if ts:
        d['time_s'] = min(ts)
    else:
        starts = rinfo.get('frame_start_s')
        if isinstance(starts, list) and t < len(starts) and _num(starts[t]) is not None:
            d['time_s'] = float(starts[t])
    d['shading_position'] = _first(acq.get('shading'), dinfo.get('shading'))
    d['shading_run'] = _first(rrun.get('shading'), rinfo.get('run_shading'),
                              rinfo.get('shading_applied'), rinfo.get('shading'))
    d['shading_done'] = rrun.get('shading_done')
    return {k: v for k, v in d.items() if v is not None}


def run_info(cat: Catalogue, run: str | None = None, group: str | None = None) -> dict:
    """The run's own summary: protocol, when it started, timepoints and
    interval, colours, labware, save format, objective, shading."""
    r = _run_of(cat, group, run)
    if r is None:
        return {'folder': cat.root, 'kind': 'pictures', 'pictures': len(cat.products)}
    info = r.info if isinstance(r.info, dict) else {}
    rr = info.get('run') if isinstance(info.get('run'), dict) else {}
    groups = [g for g in cat.groups.values() if g.run == r.label]
    found_t = sorted({t for g in groups for p in g.positions.values() for t in p.parts})
    colours = []
    for g in groups:
        for p in g.positions.values():
            for c in p.colours:
                if c not in colours:
                    colours.append(c)
    interval = _first(_num(rr.get('interval_s')), _num(info.get('interval_s')),
                      _num(info.get('every_s')))
    if interval is None and _num(info.get('interval_min')) is not None:
        interval = 60.0 * _num(info.get('interval_min'))
    lw = r.labware
    listed = rr.get('colours') if isinstance(rr.get('colours'), list) else None
    d = {'folder': r.path, 'kind': r.kind,
         'protocol': _first(info.get('name'), info.get('protocol')),
         'started': _first(rr.get('started'), info.get('started'), info.get('time')),
         'timepoints_planned': _first(_num(rr.get('timepoints')), _num(info.get('cycles')),
                                      _num(info.get('timepoints'))),
         'timepoints_found': len(found_t),
         'interval_s': interval,
         'colours': listed or colours,
         'labware': _first(info.get('labware_name'), getattr(lw, 'name', None)),
         'save_format': _first(rr.get('save_format'), ', '.join(sorted(r.formats))),
         'saved_as': rr.get('saved_as'),
         'objective': _first(rr.get('objective'), info.get('objective_name'),
                             info.get('objective')),
         'um_per_px': _first(_num(rr.get('um_per_px')), r.um_per_px or None,
                             _num(info.get('um_per_px'))),
         'shading': _first(rr.get('shading'), info.get('run_shading'),
                           info.get('shading_applied'), info.get('shading')),
         'shading_done': rr.get('shading_done'),
         'wells': len([g for g in groups if g.is_well]),
         'positions': sum(len(g.positions) for g in groups),
         'written_to': rr.get('written_to'), 'kept_in': rr.get('kept_in'),
         'autofocus': info.get('af_method') if info.get('af_each_cycle') else None,
         'z_planes': max((p.n_z() for g in groups for p in g.positions.values()), default=1)}
    for k in ('timepoints_planned',):
        if isinstance(d.get(k), float):
            d[k] = int(d[k])
    return {k: v for k, v in d.items() if v is not None}


def _clock(seconds: float) -> str:
    s = float(seconds)
    if abs(s) < 120:
        return f'{s:.2f} s'
    h, rem = divmod(int(round(s)), 3600)
    m, sec = divmod(rem, 60)
    return f'{h} h {m:02d} min {sec:02d} s' if h else f'{m} min {sec:02d} s'


def _g(v) -> str:
    if isinstance(v, bool):
        return 'yes' if v else 'no'
    if isinstance(v, float):
        return f'{v:.6g}'
    if isinstance(v, (list, tuple)):
        return ', '.join(_g(x) for x in v)
    return str(v)


def info_text(position: dict | None = None, run: dict | None = None) -> str:
    """``position_info`` (or ``Picture.info``) and ``run_info`` as lines of
    text for the Info panel."""
    out: list[str] = []

    def line(label, value, unit=''):
        if value is None or value == '':
            return
        out.append(f'{label}: {_g(value)}{unit}')

    p = position
    if p:
        out.append('POSITION' if 'site' in p else 'PICTURE')
        line('File', p.get('file'))
        if len(p.get('files') or ()) > 1:
            line('Files at this timepoint', len(p['files']))
        if p.get('size_bytes') is not None:
            line('File size', f"{p['size_bytes'] / 1e6:.1f} MB")
        line('Kind', p.get('kind'))
        line('Well', p.get('well') or (p.get('group') if 'site' in p else None))
        line('Site', p.get('site'))
        if p.get('timepoint') is not None:
            line('Timepoint', f"{p['timepoint']} of {p.get('timepoints', '?')}")
        if p.get('time_s') is not None:
            line('Time since the start', _clock(p['time_s']))
        line('Time from', p.get('time_from'))
        line('Interval', p.get('interval_s'), ' s')
        line('Written', p.get('written'))
        line('Z planes', p.get('z_planes'))
        if p.get('z_um'):
            line('Z', p['z_um'], ' um')
        if p.get('z_step_um'):
            line('Z step', p['z_step_um'], ' um')
        if p.get('stage_x_um') is not None:
            line('Stage x, y', f"{p['stage_x_um'] / 1000.0:.4f}, {p['stage_y_um'] / 1000.0:.4f} mm")
        elif p.get('stage_known') is False:
            out.append('Stage x, y: not recorded')
        if p.get('stage_x') is not None:
            line('Stage label', f"{_g(p['stage_x'])}, {_g(p['stage_y'])} {p.get('stage_unit', '')}")
        line('Objective', p.get('objective'))
        line('Pixel size', p.get('um_per_px'), ' um per pixel')
        if p.get('dtype'):
            bits = p.get('bits')
            line('Bit depth', f"{p['dtype']}" + (f' ({bits} bits in the file)' if bits else ''))
        if p.get('width_px'):
            line('Image size', f"{p['width_px']} x {p['height_px']} px")
            if p.get('um_per_px'):
                line('Field', f"{p['width_px'] * p['um_per_px'] / 1000.0:.3f} x "
                              f"{p['height_px'] * p['um_per_px'] / 1000.0:.3f} mm")
        line('Axes', p.get('axes'))
        if p.get('stored_shape'):
            line('Stored shape', ' x '.join(str(n) for n in p['stored_shape']))
        if p.get('levels'):
            line('Reduced copies', max(int(p['levels']) - 1, 0))
        if (p.get('images_in_file') or 1) > 1:
            line('Images in the file', p['images_in_file'])
        line('Protocol', p.get('protocol'))
        line('Shading (this file)', p.get('shading_position'))
        line('Shading (run)', p.get('shading_run'))
        line('Shading done', p.get('shading_done'))
        line('Description', p.get('description'))
        if 'site' not in p:
            line('Colours', list(p.get('colours') or ()))
        for c, e in (p.get('colours') or {}).items():
            if not e and 'site' not in p:
                continue
            out.append('')
            out.append(f'  {c}')
            for label, key, unit in (('exposure', 'exposure_ms', ' ms'), ('gain', 'gain_db', ' dB'),
                                     ('LED', 'led_ma', ' mA'), ('binning', 'binning', ''),
                                     ('light', 'light', ''), ('z offset', 'z_offset_um', ' um'),
                                     ('z', 'z_um', ' um'), ('taken at', 't_s', None),
                                     ('planes', 'planes', ''), ('x', 'x_um', ' um'),
                                     ('y', 'y_um', ' um')):
                v = e.get(key)
                if v is None or v == '':
                    continue
                if key == 'binning':
                    v = int(v)
                out.append(f'    {label}: {_clock(v) if unit is None else _g(v) + unit}')
            if not e:
                out.append('    (nothing recorded)')
    r = run
    if r:
        if out:
            out.append('')
        out.append('RUN')
        line('Folder', r.get('folder'))
        line('Kind', r.get('kind'))
        line('Protocol', r.get('protocol'))
        line('Started', r.get('started'))
        if r.get('timepoints_planned') is not None:
            line('Timepoints', f"{r['timepoints_planned']} planned, "
                               f"{r.get('timepoints_found', '?')} found")
        else:
            line('Timepoints', r.get('timepoints_found'))
        if r.get('interval_s') is not None:
            line('Interval', f"{_g(float(r['interval_s']))} s ({_clock(r['interval_s'])})")
        line('Colours', r.get('colours'))
        line('Z planes', r.get('z_planes'))
        line('Labware', r.get('labware'))
        line('Wells', r.get('wells'))
        line('Positions', r.get('positions'))
        line('Objective', r.get('objective'))
        line('Pixel size', r.get('um_per_px'), ' um per pixel')
        line('Save format', r.get('save_format'))
        line('Saved as', r.get('saved_as'))
        line('Shading', r.get('shading'))
        line('Shading done', r.get('shading_done'))
        line('Autofocus', r.get('autofocus'))
        line('Written to', r.get('written_to'))
        line('Kept in', r.get('kept_in'))
        line('Pictures', r.get('pictures'))
    return '\n'.join(out)


# --- measuring in the picture shown

def display_top(img: np.ndarray) -> float:
    """The top of the scale for a picture: 255 for 8 bits, 4095 for 12-bit
    samples in 16 bits, else the type's (for floats the data's) top."""
    a = np.asarray(img)
    if a.dtype == np.uint8:
        return 255.0
    peak = float(a.max()) if a.size else 1.0
    if a.dtype.kind in 'ui':
        return 4095.0 if peak <= 4095 else float(np.iinfo(a.dtype).max)
    return max(peak, 1.0)


def saturation_top(img: np.ndarray, bits: int | None = None) -> float | None:
    """The value a saturated sample has: 255 for 8 bits; 4095 when the data's
    maximum is at most 4095 (the camera's 12 bits in 16); else the top of the
    file's significant ``bits``, else of the type. None for floats."""
    a = np.asarray(img)
    if a.dtype.kind not in 'ui':
        return None
    if a.dtype == np.uint8:
        return 255.0
    peak = float(a.max()) if a.size else 0.0
    if peak <= 4095:
        return 4095.0
    type_top = float(np.iinfo(a.dtype).max)
    if bits and 0 < int(bits) < 64 and 2.0 ** int(bits) - 1 >= peak:
        return min(2.0 ** int(bits) - 1, type_top)
    return type_top


def histogram(img: np.ndarray, bins: int = 256, top: float | None = None,
              ignore_zero: bool = False):
    """Counts of the picture's values in ``bins`` equal steps from 0 to
    ``top`` (``display_top`` when None; values above it are counted in the
    last). Returns (counts, edges with ``bins + 1`` values). Whole numbers of
    up to 16 bits are counted exactly, value by value, before they are put
    into the steps; ``ignore_zero`` leaves the zeros out (the empty parts of
    a mosaic)."""
    a = _grey(np.asarray(img))
    if top is None:
        top = display_top(a)
    top = float(top)
    bins = max(int(bins), 1)
    if a.dtype.kind == 'u' and a.dtype.itemsize <= 2:
        n = int(top) + 1
        full = np.bincount(a.ravel(), minlength=n)
        if ignore_zero:
            full[0] = 0
        bins = min(bins, n)
        idx = np.minimum((np.arange(full.size, dtype=np.int64) * bins) // n, bins - 1)
        counts = np.rint(np.bincount(idx, weights=full, minlength=bins)).astype(np.int64)
        return counts, np.linspace(0.0, float(n), bins + 1)
    v = a.ravel().astype(np.float64)
    v = v[np.isfinite(v)]
    if ignore_zero:
        v = v[v != 0]
    lo = min(float(v.min()), 0.0) if v.size else 0.0
    if top <= lo:
        top = lo + 1.0
    counts, edges = np.histogram(np.clip(v, lo, top), bins=bins, range=(lo, top))
    return counts.astype(np.int64), edges


def clip_rect(shape, rect):
    """``rect`` (x0, y0, x1, y1 in pixels, any order) as whole pixels inside a
    picture of ``shape``: (x0, y0, x1, y1), x1 and y1 exclusive; None when
    nothing of it is inside."""
    h, w = int(shape[0]), int(shape[1])
    x0, x1 = sorted((float(rect[0]), float(rect[2])))
    y0, y1 = sorted((float(rect[1]), float(rect[3])))
    x0, y0 = max(int(math.floor(x0)), 0), max(int(math.floor(y0)), 0)
    x1, y1 = min(int(math.ceil(x1)), w), min(int(math.ceil(y1)), h)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def region_stats(img: np.ndarray, top: float | None = None, rect=None,
                 ignore_zero: bool = False, bits: int | None = None) -> dict:
    """Minimum, maximum, mean, median, standard deviation and the share of
    saturated samples (%) of the picture, or of ``rect`` (x0, y0, x1, y1 in
    its pixels). ``top``: the saturated value (``saturation_top`` of the WHOLE
    picture when None). ``ignore_zero``: without the zeros (the empty parts
    between the tiles of a mosaic)."""
    a = _grey(np.asarray(img))
    if top is None:
        top = saturation_top(a, bits)
    out = {'n': 0, 'top': top, 'rect': None}
    if rect is not None:
        r = clip_rect(a.shape, rect)
        if r is None:
            return out
        out['rect'] = r
        a = a[r[1]:r[3], r[0]:r[2]]
    v = a.ravel()
    if a.dtype.kind == 'f':
        v = v[np.isfinite(v)]
    if ignore_zero:
        v = v[v != 0]
    if v.size == 0:
        return out
    f = v.astype(np.float64)
    out.update({'n': int(v.size), 'min': float(v.min()), 'max': float(v.max()),
                'mean': float(f.mean()), 'median': float(np.median(v)),
                'std': float(f.std()),
                'saturated_pct': (100.0 * float(np.count_nonzero(v >= top)) / v.size
                                  if top is not None else 0.0)})
    return out


def stats_text(stats: dict) -> str:
    """One line of ``region_stats``."""
    if not stats or not stats.get('n'):
        return 'no samples'
    return (f"min {stats['min']:.6g}  max {stats['max']:.6g}  mean {stats['mean']:.5g}  "
            f"median {stats['median']:.6g}  sd {stats['std']:.4g}  "
            f"saturated {stats['saturated_pct']:.3g} %"
            + (f" (at {stats['top']:.0f})" if stats.get('top') is not None else ''))


def line_profile(img: np.ndarray, p0, p1, samples: int | None = None):
    """The picture's values along the line from ``p0`` to ``p1`` ((x, y) in
    its pixels, a pixel's middle at +0.5): one sample a pixel of length
    (``samples`` to choose), between the four nearest pixels. Returns
    (distance from p0 in pixels, values); nan where the line is outside."""
    a = _grey(np.asarray(img))
    h, w = a.shape[:2]
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    length = math.hypot(x1 - x0, y1 - y0)
    n = int(samples) if samples else min(int(math.ceil(length)) + 1, 8192)
    n = max(n, 2)
    d = np.linspace(0.0, length, n)
    xs = np.linspace(x0, x1, n) - 0.5
    ys = np.linspace(y0, y1, n) - 0.5
    inside = (xs >= -0.5) & (xs <= w - 0.5) & (ys >= -0.5) & (ys <= h - 0.5)
    xc = np.clip(xs, 0.0, w - 1.0)
    yc = np.clip(ys, 0.0, h - 1.0)
    xi = np.floor(xc).astype(np.int64)
    yi = np.floor(yc).astype(np.int64)
    fx = xc - xi
    fy = yc - yi
    xj = np.minimum(xi + 1, w - 1)
    yj = np.minimum(yi + 1, h - 1)
    v = (a[yi, xi] * (1 - fx) * (1 - fy) + a[yi, xj] * fx * (1 - fy)
         + a[yj, xi] * (1 - fx) * fy + a[yj, xj] * fx * fy).astype(np.float64)
    v[~inside] = np.nan
    return d, v


def line_length(p0, p1, um_per_px: float | None = None) -> tuple[float, float | None]:
    """A line's length in the picture's pixels and, with the picture's pixel
    size, in um."""
    px = math.hypot(float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1]))
    return px, (px * float(um_per_px) if um_per_px else None)


def probe(raw: dict, px: float, py: float, geometry=None, position: Position | None = None,
          level: int = 0, um_per_px: float | None = None) -> dict | None:
    """What is at (px, py) of the picture shown: ``raw`` is {colour: the
    picture's values as held in memory} (nothing is read from the files).
    Returns None outside the picture, else: ``x``, ``y`` (whole pixels of the
    picture), ``values`` {colour: the value there}, ``reduce`` (how many
    stored pixels a side one value is the mean of; 1 = as stored), and

    - with ``geometry`` (a ``Mosaic`` / ``Overview``): ``stage_x_um``,
      ``stage_y_um``, the tile under it (``group``, ``site``, ``tile_x``,
      ``tile_y`` in the tile's own full-size pixels, ``missing``) and the
      well (``well``, ``well_key``);
    - with ``position`` (one tile read at ``level``): the same from its stage
      position;
    - with neither (a picture read at ``level``): ``x_full``, ``y_full``
      (full-size pixels) and, with ``um_per_px`` (of the full size),
      ``x_um``, ``y_um`` from its top-left corner."""
    if not raw:
        return None
    x, y = int(math.floor(px)), int(math.floor(py))
    first = next(iter(raw.values()))
    if not (0 <= x < first.shape[1] and 0 <= y < first.shape[0]):
        return None
    values = {}
    for c, a in raw.items():
        if y < a.shape[0] and x < a.shape[1]:
            v = a[y, x]
            values[c] = tuple(int(s) for s in v) if a.ndim == 3 else \
                (int(v) if a.dtype.kind in 'ui' else float(v))
    d: dict = {'x': x, 'y': y, 'values': values, 'reduce': 1.0}
    if geometry is not None:
        d['reduce'] = float(geometry.px_scale)
        d['mosaic'] = True
        d['blended'] = len(getattr(geometry, 'tiles', ())) > 1
        sx, sy = geometry.to_stage(px, py)
        d['stage_x_um'], d['stage_y_um'] = float(sx), float(sy)
        tile = geometry.tile_at(px, py)
        if tile is not None:
            d.update({'group': tile.group, 'site': tile.site, 'missing': bool(tile.missing),
                      'tile_x': int((px - tile.x) * geometry.px_scale),
                      'tile_y': int((py - tile.y) * geometry.px_scale),
                      'stage_known': bool(tile.xy_known)})
        well = geometry.well_at(px, py) if hasattr(geometry, 'well_at') else None
        if well is not None:
            d['well'], d['well_key'] = well.name, well.key
    elif position is not None:
        f = 2 ** int(level)
        d['reduce'] = float(f)
        d.update({'group': position.group, 'site': position.site,
                  'tile_x': int(px * f), 'tile_y': int(py * f),
                  'stage_known': bool(position.xy_known)})
        if position.x_um is not None and position.y_um is not None:
            d['stage_x_um'] = position.x_um + (px * f - position.shape[1] / 2.0) * position.um
            d['stage_y_um'] = position.y_um + (py * f - position.shape[0] / 2.0) * position.um
    else:
        f = 2 ** int(level)
        d['reduce'] = float(f)
        d['x_full'], d['y_full'] = int(px * f), int(py * f)
        if um_per_px:
            d['x_um'], d['y_um'] = px * f * float(um_per_px), py * f * float(um_per_px)
    return d


def probe_text(d: dict | None, well: str = '', note: str = '') -> str:
    """``probe``'s answer as one line (``well``: the well's name, when the
    caller knows it and the answer does not)."""
    if not d:
        return ''
    parts = [f"x {d['x']}  y {d['y']}"]
    well = d.get('well') or well
    if d.get('site') is not None:
        in_tile = d.get('mosaic') or d.get('reduce', 1.0) != 1.0
        parts.append((f'{well} ' if well else '') + f"{d['site']}"
                     + (f" (x {d['tile_x']}, y {d['tile_y']} in the tile)" if in_tile else '')
                     + (' [no image]' if d.get('missing') else ''))
    elif well:
        parts.append(well)
    if 'x_full' in d and d.get('reduce', 1.0) != 1.0:
        parts.append(f"full size x {d['x_full']}, y {d['y_full']}")
    if d.get('stage_x_um') is not None:
        parts.append(f"stage {d['stage_x_um'] / 1000.0:.4f}, {d['stage_y_um'] / 1000.0:.4f} mm"
                     + ('' if d.get('stage_known', True) else ' (not recorded: by name)'))
    elif d.get('x_um') is not None:
        parts.append(f"{d['x_um']:.1f}, {d['y_um']:.1f} um from the corner")
    vals = '  '.join(f'{c} {v}' if c else f'{v}' for c, v in (d.get('values') or {}).items())
    parts.append(vals or 'no value')
    r = float(d.get('reduce', 1.0))
    if r != 1.0:
        k = math.log2(r) if r > 0 else 0.0
        parts.append(f'values: means of {r:.3g} x {r:.3g} stored pixels'
                     + (f' (reduced level {int(round(k))})' if abs(k - round(k)) < 1e-6 else ''))
    elif d.get('blended'):
        parts.append('values: as stored, blended where tiles overlap')
    else:
        parts.append('values: as stored')
    if note:
        parts.append(note)
    return '   |   '.join(parts)


if __name__ == '__main__':      # python data_viewer.py <run folder> [--wells C4,C5] [--timepoints 1-3] [--ref BF]
    import argparse
    ap = argparse.ArgumentParser(description='Stitch every well of a run as one picture '
                                 '(new files in <run>/stitched_seamless).')
    ap.add_argument('folder')
    ap.add_argument('--wells', default='')
    ap.add_argument('--timepoints', default='', help='e.g. 1-3 or 1,5,9 (counted from 1)')
    ap.add_argument('--out', default='')
    ap.add_argument('--ref', default='auto',
                    help='the colour whose overlaps place the tiles for every colour '
                         '(e.g. BF, GREEN; default auto)')
    a = ap.parse_args()
    cat_ = open_folder(a.folder, status_cb=print)
    ts_ = None
    if a.timepoints:
        ts_ = []
        for part in a.timepoints.split(','):
            lo, _, hi = part.partition('-')
            ts_ += list(range(int(lo) - 1, int(hi or lo)))
    wells_ = [k for k in cat_.groups
              if not a.wells or cat_.groups[k].name in a.wells.split(',')]
    sel_ = Selection.load(cat_.root)        # what was rejected in the viewer
    if not sel_.empty:
        print(sel_.summary())
    restitch_run(cat_, wells_, ts_, out_dir=a.out or None, status_cb=print, selection=sel_,
                 ref=a.ref)


# ------------------------------------------------- the camera's temperature
#
# Owner's wish (2026-12-22): how the camera's response moved with its
# temperature, from a run's own images and its temperature.csv
# (``camera_temp``). Read only.

TEMP_SIDE = 256          # tiles are read at the reduced level nearest this


def temperature_analysis(cat: Catalogue, selection: Selection | None = None,
                         channels=None, cancel=None, status_cb=None) -> dict:
    """For each kept colour, at every kept timepoint with a temperature
    (``camera_temp.timepoint_temps``): its BRIGHTNESS (each kept tile's
    median relative to that tile's own value at the first such timepoint,
    then the median over tiles: so wells of different brightness can be
    compared and the sample's own change counts for little when there are
    many tiles) and its DARK LEVEL (each tile's 0.5th percentile, the median
    over tiles, in counts). Returns {'series': {'<colour> brightness': [(C,
    %)], '<colour> dark level': [(C, counts)]}, 'fits', 'lines' (in words),
    'temps': {timepoint: C}, 'pauses', 'record': rows, 'folder'}; 'lines'
    says so when the run has no temperature record."""
    import camera_temp
    sel = selection if selection is not None else Selection()
    folders = run_folders(cat)
    rows, folder = [], None
    for f in folders:
        rows = camera_temp.read_record(f)
        if rows:
            folder = f
            break
    out = {'series': {}, 'fits': {}, 'lines': [], 'temps': {}, 'pauses': [],
           'record': rows, 'folder': folder}
    if not rows:
        out['lines'] = ['This run has no camera temperature record '
                        f'({camera_temp.CSV_NAME}): runs record it from 22 Dec 2026 on.']
        return out
    temps = camera_temp.timepoint_temps(rows)
    out['temps'] = temps
    out['pauses'] = camera_temp.pauses(rows)
    channels = sel.keep_colours(cat.colours) if channels is None else list(channels)
    skip = sel.pairs()
    ps = [p for p in cat.positions(sel.groups(list(cat.groups)))
          if (p.group, p.site) not in skip]
    kept_t = set(sel.timepoints(sorted({t for p in ps for t in p.parts})))
    level = auto_level(ps, TEMP_SIDE) if ps else 0
    for c in channels:
        first: dict = {}
        bright, dark = [], []
        for tp in sorted(temps):
            t = tp - 1
            if t not in kept_t:
                continue
            _check(cancel)
            if status_cb is not None:
                status_cb(f'Camera temperature: {c}, timepoint {tp}')
            rel, lows = [], []
            for p in ps:
                if not p.has(c, t):
                    continue
                try:
                    a = np.asarray(read_plane(p, c, t, None, level), dtype=np.float32)
                except Exception:
                    continue
                med = float(np.median(a))
                lows.append(float(np.percentile(a, 0.5)))
                key = (p.group, p.site)
                if key not in first and med > 0:
                    first[key] = med
                if first.get(key):
                    rel.append(100.0 * med / first[key])
            if rel:
                bright.append((temps[tp], float(np.median(rel))))
            if lows:
                dark.append((temps[tp], float(np.median(lows))))
        out['series'][f'{c} brightness'] = bright
        out['series'][f'{c} dark level'] = dark
    got = camera_temp.analyse(out['series'])
    out['fits'] = got['fits']
    ts = list(temps.values())
    head = (f'Camera {min(ts):.1f} - {max(ts):.1f} C over {len(ts)} timepoints'
            if ts else 'No timepoint has a temperature')
    if out['pauses']:
        head += (f'; {len(out["pauses"])} timepoint(s) waited for it to cool, '
                 f'{sum(p["seconds"] for p in out["pauses"]) / 60.0:.0f} min in all')
    out['lines'] = [head] + got['lines'] + [
        'Brightness: each tile against its own first timepoint (the sample changing '
        'counts as well: a blank or fixed sample shows the camera alone). Dark level: '
        "the darkest 0.5 % of each tile."]
    return out
