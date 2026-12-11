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
    'BLUE': (0.0, 1.0, 1.0), 'GREEN': (0.0, 1.0, 0.0), 'RED': (1.0, 0.0, 0.0),
    'LONG': (1.0, 0.0, 1.0),
}

# What this module writes, below the folder that was opened.
STITCH_OUT = 'viewer_stitched'
SHADING_OUT = 'viewer_shading'
EXPORT_OUT = 'viewer_export'
VIEWER_DIRS = frozenset({STITCH_OUT, SHADING_OUT, EXPORT_OUT})
# Never read as data: what was made from a folder's images.
SKIP_DIRS = frozenset(quark_stitch.OUTPUT_DIRS) | {'_processing_planes'} | VIEWER_DIRS
# Folders whose images are listed as products (stitched pictures to look at).
PRODUCT_DIRS = ('quark', 'stitched', STITCH_OUT)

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


class Cancelled(RuntimeError):
    """The job was stopped."""


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled('stopped')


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
            dirs[:] = sorted((d for d in dirs if d not in SKIP_DIRS and d not in stores),
                             key=_natural)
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

    def contains(self, px: float, py: float) -> bool:
        if self.x <= px < self.x + self.w and self.y <= py < self.y + self.h:
            return True
        if self.outline is not None:
            cx, cy, w, h, _shape = self.outline
            return abs(px - cx) <= w / 2.0 and abs(py - cy) <= h / 2.0
        return False


@dataclass
class Overview(Mosaic):
    wells: list = field(default_factory=list)

    def well_at(self, px: float, py: float):
        hits = [w for w in self.wells if w.contains(px, py)]
        if not hits:
            return None

        def dist(w):
            cx, cy = w.x + w.w / 2.0, w.y + w.h / 2.0
            return (cx - px) ** 2 + (cy - py) ** 2
        return min(hits, key=dist)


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
    for i, (p, (lx, ly, lw, lh)) in enumerate(zip(positions, lay)):
        _check(cancel)
        if status_cb is not None and i % 16 == 0 and len(positions) > 16:
            status_cb(f'Reading {what}: {i + 1} of {len(positions)}...')
        r = TileRect(group=p.group, site=p.site, x=(lx - x0) / px_scale,
                     y=(ly - y0) / px_scale, w=lw / px_scale, h=lh / px_scale,
                     x_um=p.x_um, y_um=p.y_um, xy_known=p.xy_known)
        rects.append(r)
        img = read(p, level_for(p))
        if img is None:
            r.missing = True
            continue
        canvas.add(img, int(round(r.x)), int(round(r.y)),
                   max(int(round(r.w)), 1), max(int(round(r.h)), 1))
    return canvas, rects, (x0, y0)


# ----------------------------------------------------------------- shading

SHADING_MODES = ('none', 'tiles', 'flatten')
SHADING_LABELS = {'none': 'as stored',
                  'tiles': 'shading measured from the tiles',
                  'flatten': 'each field flattened (Quark)'}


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
            max_tiles: int = 64, cancel=None):
    """Up to ``max_tiles`` fields of ``colour`` at ``t`` (one size, the size most
    have), read at most ``GAIN_SIDE`` a side, with their positions."""
    ps = [p for p in cat.positions(groups) if p.has(colour, t)]
    if not ps:
        raise ValueError(f'no {colour} images at timepoint {t + 1}')
    sizes: dict = {}
    for p in ps:
        sizes[p.shape] = sizes.get(p.shape, 0) + 1
    shape = max(sizes, key=sizes.get)
    ps = _sample([p for p in ps if p.shape == shape], max_tiles)
    level = _gain_level(ps[0])
    frames, used = [], []
    for p in ps:
        _check(cancel)
        img = p.read(colour, t, z, level)
        if img is not None:
            frames.append(img)
            used.append(p)
    return frames, used, level


def measure_gain(cat: Catalogue, colour: str, groups=None, t: int = 0, z=None,
                 max_tiles: int = 64, cancel=None):
    """The shading of ``colour``, measured from the tiles themselves
    (``shading_models.from_tiles``: Quark's shared pattern when it is
    installed, else the overlaps of neighbouring tiles, else a curved surface
    per lit tile). Returns (gain map with mean 1, at a reduced size; how in
    words). Kept once measured."""
    import shading_models
    key = (colour, None if groups is None else tuple(groups), int(t), z, int(max_tiles))
    got = cat._gains.get(key)
    if got is not None:
        return got
    frames, used, level = _fields(cat, colour, groups, t, z, max_tiles, cancel)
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
    gain, how = shading_models.from_tiles(frames, predicted, ff)
    cat._gains[key] = (gain, how)
    return gain, how


def measure_basic(cat: Catalogue, colour: str, groups=None, t: int = 0, z=None,
                  max_tiles: int = 64, cancel=None):
    """Quark's BaSiC flat field of ``colour`` from the tiles (needs Quark):
    (flat with mean 1, how in words)."""
    frames, _used, _level = _fields(cat, colour, groups, t, z, max_tiles, cancel)
    flat, _dark, info = quark_stitch.shading_from_fields(frames)
    return flat, quark_stitch.describe_basic(info)


def _flatten(img: np.ndarray, model=None, strength: float = 1.0) -> np.ndarray:
    try:
        return quark_stitch.flatten_field(img, model, strength, fit_range=False)[0]
    except ValueError:
        return img                  # too dark to measure: as it is


def _shader(cat, colour, shading, groups, t, z, cancel, model=None):
    """(function tile -> corrected tile, words)."""
    if shading in (None, '', 'none'):
        return None, ''
    if shading == 'tiles':
        import shading_models
        gain, how = measure_gain(cat, colour, groups, t, z, cancel=cancel)
        return (lambda img: shading_models.divide(img, gain)), f'shading divided out ({how})'
    if shading == 'flatten':
        if not quark_stitch.available():
            raise quark_stitch.QuarkUnavailable(quark_stitch.why_unavailable())
        return (lambda img: _flatten(img, model)), 'each field flattened from itself (Quark)'
    raise ValueError(f'shading must be one of {SHADING_MODES}, not {shading!r}')


# ---------------------------------------------------------------- mosaics

STITCH_METHODS = ('auto', 'stage', 'quark')
STITCH_LABELS = {'auto': 'Quark when installed, else stage positions',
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
                cancel=None, status_cb=None) -> Mosaic:
    """The tiles of one well (any group) placed where the stage was and
    blended, at reduced level ``level`` (None: the finest that fits
    ``max_pixels``), with each tile's rectangle in the picture.

    ``method``: 'stage' (blended at the stage positions, as
    ``multi_acquire.mosaic``), 'quark' (Quark's ``stitch_well``: positions
    refined from the overlaps; raises when Quark is not installed) or 'auto'
    (Quark when installed and there are two tiles or more, else 'stage').
    ``shading``: 'none', 'tiles' (measured from the well's tiles; with Quark's
    stitch, Quark measures it itself) or 'flatten' (each tile flattened from
    itself by Quark)."""
    positions = _group_positions(cat, well)
    if level is None:
        level = auto_level(positions, int(math.sqrt(max_pixels)))
    level = max(int(level), 0)
    if method not in STITCH_METHODS:
        raise ValueError(f'method must be one of {STITCH_METHODS}')
    use_quark = method == 'quark' or (method == 'auto' and quark_stitch.available()
                                      and len(positions) > 1)
    if method == 'quark' and not quark_stitch.available():
        raise quark_stitch.QuarkUnavailable(quark_stitch.why_unavailable())
    if use_quark and A is not None:
        use_quark = method == 'quark'
    shade_fn, shade_words = (None, '')
    if not (use_quark and shading == 'tiles'):
        shade_fn, shade_words = _shader(cat, colour, shading, [well], t, z, cancel)

    def read(p, lvl):
        img = p.read(colour, t, z, lvl)
        if img is not None and shade_fn is not None:
            img = shade_fn(img)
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


def position_image(cat: Catalogue, group: str, site: str, colour: str, t: int = 0,
                   z=None, level: int = 0, shading: str = 'none', cancel=None):
    """One plane of one position (None when it has none), shading-corrected as
    asked."""
    p = cat.position(group, site)
    img = p.read(colour, t, z, level)
    if img is None:
        return None
    fn, _ = _shader(cat, colour, shading, [group], t, z, cancel)
    return fn(img) if fn is not None else img


def plate_overview(cat: Catalogue, colour: str, t: int = 0, z=None,
                   level: int | None = None, max_side: int = 4096, *,
                   labware=None, well_spacing_um: float | None = None,
                   groups=None, run: str | None = None, shading: str = 'none',
                   A=None, cancel=None, status_cb=None) -> Overview:
    """Every well's tiles at their stage positions on ONE picture of at most
    ``max_side`` pixels a side, so that the gaps and overlaps between wells
    and between tiles are as they were on the plate. Each tile is read at the
    coarsest stored level that is still at least as fine as the picture
    (``level`` forces one). Returns an ``Overview``: the picture, every tile's
    and every well's rectangle, and, with ``labware`` (a ``LabwareDef``, its
    name, or the run's own) or ``well_spacing_um``, each well's outline drawn
    about the middle of its tiles."""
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

    shade_fn, shade_words = _shader(cat, colour, shading, groups, t, z, cancel)

    def read(p, lvl):
        img = p.read(colour, t, z, lvl)
        if img is not None and shade_fn is not None:
            img = shade_fn(img)
        return img

    canvas, rects, origin = _assemble(positions, read, px_scale, level_for, A, cancel,
                                      status_cb, 'the plate')
    if all(r.missing for r in rects):
        raise ValueError(f'no {colour} image at timepoint {int(t) + 1}')
    if labware is None and run is not None and run in cat.runs:
        labware = cat.runs[run].labware
    elif labware is None:
        labware = next((r.labware for r in cat.runs.values() if r.labware is not None), None)
    if isinstance(labware, str):
        labware = _labware_of({'labware_name': labware})
    wells = []
    um_out = ref_um * px_scale if A is None else None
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
        wells.append(WellRect(name=g.name, x=x0, y=y0, w=x1 - x0, h=y1 - y0,
                              outline=outline, key=k))
    p0 = positions[0]
    n = sum(1 for r in rects if not r.missing)
    how = (f'{len(wells)} wells / groups, {n} tiles at their stage positions, '
           f'{ref_um * px_scale:.2f} um per pixel' + (f'; {shade_words}' if shade_words else ''))
    return Overview(image=canvas.result(), tiles=rects, px_scale=px_scale, origin_px=origin,
                    ref=(p0.x_um, p0.y_um, p0.um), how=how,
                    level=level if level is not None else -1, A=A, wells=wells)


# ---------------------------------------------------------------- display

def auto_range(img: np.ndarray, low: float = 0.5, high: float = 99.8,
               ignore_zero: bool = True) -> tuple[float, float]:
    """Black and white points from the picture's percentiles (on a sample of
    about a million samples; the empty zeros between tiles left out)."""
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=-1)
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


def to_8bit(img: np.ndarray, lo: float, hi: float, gamma: float = 1.0) -> np.ndarray:
    """``img`` from ``lo`` (black) to ``hi`` (white) as 8-bit."""
    a = np.asarray(img, dtype=np.float32)
    g = np.clip((a - float(lo)) / max(float(hi) - float(lo), 1e-6), 0.0, 1.0)
    if gamma != 1.0:
        g = g ** (1.0 / float(gamma))
    return (g * 255.0 + 0.5).astype(np.uint8)


def tint_of(colour: str) -> tuple[float, float, float]:
    return TINTS.get(str(colour).upper(), (1.0, 1.0, 1.0))


def colourize(img: np.ndarray, lo: float, hi: float, tint=None) -> np.ndarray:
    """A grey picture as RGB (8-bit) in its colour's tint."""
    g = to_8bit(img, lo, hi).astype(np.float32)
    tint = tint or (1.0, 1.0, 1.0)
    return np.clip(np.stack([g * float(c) for c in tint], axis=-1) + 0.5, 0, 255).astype(np.uint8)


def composite(planes: dict, ranges: dict, tints: dict | None = None) -> np.ndarray:
    """Several colours of one place as ONE RGB picture (8-bit): fluorescence
    added in its tint, transmitted light (BF, PC, DF) in grey underneath,
    dimmed when fluorescence is on top of it (as the online composites).
    Pictures of different sizes are cut to the smallest."""
    planes = {k: np.asarray(v) for k, v in planes.items() if v is not None}
    if not planes:
        raise ValueError('no picture')
    h = min(v.shape[0] for v in planes.values())
    w = min(v.shape[1] for v in planes.values())
    out = np.zeros((h, w, 3), dtype=np.float32)
    grey = []
    fluo = False
    for ch, img in planes.items():
        lo, hi = ranges.get(ch) or auto_range(img)
        g = to_8bit(img[:h, :w], lo, hi).astype(np.float32) / 255.0
        if ch.upper() in TRANSMITTED:
            grey.append(g)
        else:
            fluo = True
            tint = (tints or {}).get(ch) or tint_of(ch)
            for k in range(3):
                if tint[k]:
                    out[..., k] += g * float(tint[k])
    if grey:
        out += (np.mean(grey, axis=0) * (0.6 if fluo else 1.0))[..., None]
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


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
    tifffile.imwrite(tmp, img, photometric='rgb' if img.ndim == 3 else 'minisblack',
                     metadata=None, **kw)
    os.replace(tmp, path)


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
                    status_cb=None, cancel=None) -> list[str]:
    """Each well (all, or ``groups``) stitched and written as
    ``<out_dir>/<well>_<colour>_t####_z##.tiff`` (default out_dir
    ``<folder>/viewer_stitched``), with ``<same name>.json``: how it was made
    and every tile's rectangle. Returns the paths written."""
    if isinstance(colours, str):
        colours = [colours]
    groups = list(cat.groups) if groups is None else list(groups)
    out_dir = out_dir or output_dir(cat, STITCH_OUT)
    sources = _sources(cat)
    written = []
    for gi, g in enumerate(groups):
        for colour in colours:
            _check(cancel)
            if status_cb is not None:
                status_cb(f'Stitching {g} {colour} ({gi + 1} of {len(groups)})...')
            if not any(p.has(colour, t) for p in cat.groups[g].positions.values()):
                continue
            m = well_mosaic(cat, g, colour, t, z, level, method=method, shading=shading,
                            max_pixels=max_pixels, cancel=cancel, status_cb=status_cb)
            n_z = max(p.n_z(colour) for p in cat.groups[g].positions.values())
            zi = n_z // 2 if z is None else min(int(z), n_z - 1)
            name = f'{_clean(g)}_{_clean(colour)}_t{int(t) + 1:04d}_z{zi + 1:02d}'
            path = os.path.join(out_dir, name + '.tiff')
            if os.path.normcase(os.path.abspath(path)) in sources:
                raise ValueError(f'{path} is one of the data files: not written over')
            record = {'source': cat.root, 'group': g, 'colour': colour,
                      'timepoint': int(t) + 1, 'z_plane': zi + 1, 'how': m.how,
                      'um_per_px': m.um_per_px, 'level': m.level,
                      'tiles': [{'site': r.site, 'x': round(r.x, 2), 'y': round(r.y, 2),
                                 'w': round(r.w, 2), 'h': round(r.h, 2), 'x_um': r.x_um,
                                 'y_um': r.y_um, 'position_recorded': r.xy_known,
                                 'missing': r.missing} for r in m.tiles]}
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
                             status_cb=None, cancel=None) -> dict:
    """A shading-corrected copy of every plane of ``colour`` (of the wells /
    groups asked, the timepoints asked, all z planes), as single-page TIFFs
    ``<out_dir>/<group>/<group>_<site>_<colour>_t####_z##.tiff`` (default
    out_dir ``<folder>/viewer_shading/<method>``), with ``shading.json`` and
    the gain map (``gain_<colour>.npy``). The originals are never changed.

    ``method``: 'tiles' (``shading_models.from_tiles`` on the tiles, Quark's
    pattern when installed), 'basic' (Quark's BaSiC flat field) or 'flatten'
    (each plane flattened from itself by Quark, ``model`` / ``strength``)."""
    import shading_models
    groups = list(cat.groups) if groups is None else list(groups)
    out_dir = out_dir or os.path.join(output_dir(cat, SHADING_OUT), method)
    ps = [p for p in cat.positions(groups) if colour in p.colours]
    if not ps:
        raise ValueError(f'no {colour} images')
    t_all = sorted({t for p in ps for t in p.parts})
    ts = t_all if timepoints is None else [int(t) for t in timepoints]
    gain, how = None, ''
    if method == 'tiles':
        gain, how = measure_gain(cat, colour, groups, ts[0], cancel=cancel)
    elif method == 'basic':
        if not quark_stitch.available():
            raise quark_stitch.QuarkUnavailable(quark_stitch.why_unavailable())
        gain, how = measure_basic(cat, colour, groups, ts[0], cancel=cancel)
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
    total = sum(p.n_z(colour) for p in ps for t in ts if t in p.parts)
    done = 0
    files = []
    for p in ps:
        g = cat.groups[p.group]
        for t in ts:
            if t not in p.parts:
                continue
            for zi in range(p.n_z(colour)):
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
    with open(os.path.join(out_dir, 'shading.json'), 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=1)
    record['out_dir'] = out_dir
    if status_cb is not None:
        status_cb(f'{done} {colour} planes shading-corrected ({how}) -> {out_dir}')
    return record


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
