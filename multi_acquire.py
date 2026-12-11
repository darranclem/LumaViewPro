"""A multidimensional acquisition here and now ("Start" under LIVE CHANNEL):
the colours marked P, optionally the Z-STACK panel's planes, the TILE SCAN
panel's tiles and a number of timepoints, taken with the settings in the
left column. The images are held in memory (``ImageSet``: viewed and saved
with "Save as...") and/or written as they come to an autosave folder, one
OME-TIFF (time, colour, z, y, x per tile, with stage positions, the format
protocol runs use: ``well_file.WellWriter``).

No hardware and no UI in here: ``steps`` is the order things are done in,
``ImageSet`` holds and saves the images.
"""

from __future__ import annotations

import json
import os
import threading

import numpy as np

import well_file

MEMORY_SHARE = 0.4          # of the memory free at the start, at most


def steps(n_tiles: int, channels: list[str], planes_for, timepoints: int = 1,
          order: str = 'slice'):
    """(timepoint, tile, colour, plane index, z um) in the order they are
    taken: every tile at a timepoint, then the next timepoint; in a tile
    plane by plane with every colour at each ('slice') or the whole stack in
    one colour, then the next ('channel'). ``planes_for(colour, tile)`` is
    the list of z of that colour at that tile."""
    out = []
    for t in range(max(int(timepoints), 1)):
        for tile in range(int(n_tiles)):
            plan = {ch: list(planes_for(ch, tile)) for ch in channels}
            if order == 'channel':
                for ch in channels:
                    for zi, z in enumerate(plan[ch]):
                        out.append((t, tile, ch, zi, z))
            else:
                deepest = max((len(p) for p in plan.values()), default=0)
                for zi in range(deepest):
                    for ch in channels:
                        if zi < len(plan[ch]):
                            out.append((t, tile, ch, zi, plan[ch][zi]))
    return out


def describe(channels, n_planes: int, n_tiles: int, timepoints: int,
             interval_s: float) -> str:
    parts = [', '.join(channels) if channels else 'no colour']
    if n_planes > 1:
        parts.append(f'{n_planes} z planes')
    if n_tiles > 1:
        parts.append(f'{n_tiles} tiles')
    if timepoints > 1:
        parts.append(f'{timepoints} timepoints'
                     + (f' every {interval_s:g} s' if interval_s > 0 else
                        ' one after the other'))
    n = max(len(channels), 0) * max(n_planes, 1) * max(n_tiles, 1) * max(timepoints, 1)
    return f'{n} images: ' + ', '.join(parts)


def memory_budget() -> int:
    """Bytes an acquisition may keep in memory."""
    try:
        import psutil
        return int(psutil.virtual_memory().available * MEMORY_SHARE)
    except Exception:
        return 2 * 2 ** 30


class ImageSet:
    """The images of one acquisition, in memory, in the order taken."""

    def __init__(self, info: dict | None = None, um_per_px: float = 0.0):
        self.info = dict(info or {})
        self.um_per_px = float(um_per_px or 0.0)
        self.frames: dict[tuple, np.ndarray] = {}
        self.order: list[tuple] = []
        self.meta: dict[tuple, dict] = {}
        self.channels: list[str] = []
        self.tiles: list[int] = []
        self.timepoints: list[int] = []
        self.nbytes = 0
        self.saved_to = ''
        self._lock = threading.Lock()

    def add(self, frame, tile: int, t: int, channel: str, zi: int, *,
            x_um=None, y_um=None, z_um=None, t_s=None, exposure_ms=None):
        key = (int(tile), int(t), str(channel), int(zi))
        with self._lock:
            if key not in self.frames:
                self.order.append(key)
            self.frames[key] = np.asarray(frame)
            self.meta[key] = {'x_um': x_um, 'y_um': y_um, 'z_um': z_um,
                              't_s': t_s, 'exposure_ms': exposure_ms}
            self.nbytes += int(np.asarray(frame).nbytes)
            for lst, v in ((self.channels, channel), (self.tiles, int(tile)),
                           (self.timepoints, int(t))):
                if v not in lst:
                    lst.append(v)

    def __len__(self):
        return len(self.order)

    def planes(self, tile: int, t: int, channel: str) -> list[int]:
        return sorted(k[3] for k in self.frames
                      if k[0] == tile and k[1] == t and k[2] == channel)

    def get(self, tile: int, t: int, channel: str, zi: int):
        return self.frames.get((int(tile), int(t), str(channel), int(zi)))

    def tiles_of(self, channel: str, t: int | None = None,
                 zi: int | None = None):
        """(tile numbers, frames, positions) of one colour at one timepoint
        (default the last) and plane (default the middle one)."""
        t = self.timepoints[-1] if t is None else t
        nums, frames, where = [], [], []
        for tile in self.tiles:
            planes = self.planes(tile, t, channel)
            if not planes:
                continue
            z = planes[len(planes) // 2] if zi is None else zi
            f = self.get(tile, t, channel, z)
            if f is None:
                continue
            m = self.meta[(tile, t, channel, z)]
            nums.append(tile)
            frames.append(f)
            where.append((m['x_um'] or 0.0, m['y_um'] or 0.0))
        return nums, frames, where

    def save(self, path: str, status_cb=None, should_stop=None,
             gains: dict | None = None) -> str:
        """Write the images to ``path`` (an OME-TIFF: one image per tile with
        its stage position; time, colour, z; reduced copies for viewers)
        with ``<name>.json`` beside it. ``gains``: {colour: gain map} to
        divide out of that colour's images (a shading-corrected copy; the
        images in memory stay as taken). Returns the path."""
        if not self.order:
            raise ValueError('no images to save')
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        w = well_file.WellWriter(path, 'ome-tiff', um_per_px=self.um_per_px,
                                 info=dict(self.info, kind='acquisition'),
                                 should_stop=should_stop)
        try:
            for n, key in enumerate(self.order):
                tile, t, ch, zi = key
                m = self.meta[key]
                if status_cb and n % 20 == 0:
                    status_cb(f'Saving {n + 1} of {len(self.order)} images...')
                frame = self.frames[key]
                if gains and gains.get(ch) is not None:
                    import shading_models
                    frame = shading_models.divide(frame, gains[ch])
                w.add(storable(frame), tile=f'P{tile + 1}', z=zi,
                      channel=ch, timepoint=t, x_um=m['x_um'], y_um=m['y_um'],
                      z_um=m['z_um'], t_s=m['t_s'], exposure_ms=m['exposure_ms'])
        finally:
            w.close()
        write_description(path, self.info, self)
        self.saved_to = path
        return path


def storable(frame):
    f = well_file.storable(frame)
    if f is None:
        raise ValueError('only grey frames can be saved')
    return f


def write_description(path: str, info: dict, images: ImageSet | None = None):
    """``<name>.json`` beside the image file: what was asked for and what
    was taken."""
    base = path[:-len('.ome.tiff')] if path.lower().endswith('.ome.tiff') \
        else os.path.splitext(path)[0]
    doc = dict(info)
    if images is not None:
        doc.update({'images': len(images), 'colours': images.channels,
                    'tiles': len(images.tiles),
                    'timepoints': len(images.timepoints)})
    doc['file'] = os.path.basename(path)
    with open(base + '.json', 'w', encoding='utf-8') as f:
        json.dump(doc, f, indent=1, default=str)


def nearest_first(positions, start):
    """The positions in an order that begins with the one nearest
    ``start`` and goes on each time to the nearest one not yet visited: a
    grid centred on the stage is walked from its middle outwards in steps
    of one tile, with no jump to a corner first."""
    left = list(positions)
    out = []
    at = tuple(start)
    while left:
        i = min(range(len(left)),
                key=lambda n: (round((left[n][0] - at[0]) ** 2
                                     + (left[n][1] - at[1]) ** 2, 3), n))
        at = left.pop(i)
        out.append(at)
    return out


# ------------------------------------------- one image of all the tiles

def tile_origins(positions_um, A=None, um_per_px: float = 1.0):
    """Where each tile's top-left corner is in a common pixel frame (first
    tile at 0, 0), from the stage positions. ``A`` is the measured
    pixel-shift-per-stage-um matrix (when the stage moves by s the image
    moves by A s, so a tile taken at p lies at -A (p - p0)); without it the
    tiles are laid out upright at the nominal scale."""
    p0 = np.asarray(positions_um[0], dtype=np.float64)
    out = []
    for p in positions_um:
        d = np.asarray(p, dtype=np.float64) - p0
        if A is not None:
            o = -(np.asarray(A, dtype=np.float64) @ d)
        else:
            o = d / max(float(um_per_px), 1e-9)
        out.append((float(o[0]), float(o[1])))
    return out


MAX_STITCH_PIXELS = 150e6     # a stitched image is reduced to stay under this


def mosaic(tiles, origins_px, max_pixels: float = MAX_STITCH_PIXELS):
    """All the tiles as one image (2-D, the tiles' type) at the tiles' own
    resolution (reduced by a whole factor only when it would be more than
    ``max_pixels``). Where tiles overlap they are blended: a weighted mean,
    each tile's weight rising linearly from its edge, so there is no seam.
    Returns (image, factor)."""
    first = np.asarray(tiles[0])
    h, w = first.shape[:2]
    xs = [o[0] for o in origins_px]
    ys = [o[1] for o in origins_px]
    full_w = max(xs) - min(xs) + w
    full_h = max(ys) - min(ys) + h
    k = max(int(np.ceil(np.sqrt(full_w * full_h / float(max_pixels)))), 1)
    th, tw = h // k, w // k
    W = int(np.ceil(full_w / k)) + 1
    H = int(np.ceil(full_h / k)) + 1
    total = np.zeros((H, W), dtype=np.float32)
    weights = np.zeros((H, W), dtype=np.float32)
    yy, xx = np.mgrid[0:th, 0:tw]
    weight = (np.minimum(np.minimum(xx, tw - 1 - xx),
                         np.minimum(yy, th - 1 - yy)) + 1.0).astype(np.float32)
    for tile, (ox, oy) in zip(tiles, origins_px):
        t = np.asarray(tile, dtype=np.float32)
        if k > 1:
            t = t[:th * k, :tw * k].reshape(th, k, tw, k).mean(axis=(1, 3))
        x0 = int(round((ox - min(xs)) / k))
        y0 = int(round((oy - min(ys)) / k))
        rh = min(th, H - y0)
        rw = min(tw, W - x0)
        total[y0:y0 + rh, x0:x0 + rw] += t[:rh, :rw] * weight[:rh, :rw]
        weights[y0:y0 + rh, x0:x0 + rw] += weight[:rh, :rw]
    out = np.divide(total, weights, out=np.zeros_like(total), where=weights > 0)
    if np.issubdtype(first.dtype, np.integer):
        info = np.iinfo(first.dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(first.dtype), k


def write_tile_scan(folder: str, frames, where, channel: str,
                    um_per_px: float) -> None:
    """The tiles of one colour as a tile-scan folder Quark stitches
    (``tile_NNNN_<colour>.tiff`` and ``tile_scan.json``, as a tile scan
    leaves them)."""
    import tifffile
    import quark_stitch
    os.makedirs(folder, exist_ok=True)
    positions = []
    for i, (frame, (x, y)) in enumerate(zip(frames, where)):
        tifffile.imwrite(os.path.join(folder, f'tile_{i:04d}_{channel}.tiff'),
                         storable(frame))
        positions.append((i, float(x), float(y)))
    quark_stitch.write_tile_scan_record(folder, positions, um_per_px,
                                        [channel], 'acquisition')


def view_of(img, centre=(0.5, 0.5), zoom: float = 1.0, max_side: int = 2048):
    """The part of ``img`` a view shows: (pixels to show, (x0, y0, width,
    height) of that part in the image). ``centre``: fractions of the image;
    ``zoom`` 1 = all of it. What is shown is at most ``max_side`` a side:
    reduced by a whole factor (block means) while zoomed out, the stored
    pixels themselves once zoomed in far enough."""
    H, W = img.shape[:2]
    zoom = max(float(zoom), 1.0)
    vw, vh = max(int(round(W / zoom)), 8), max(int(round(H / zoom)), 8)
    x0 = int(round(centre[0] * W - vw / 2.0))
    y0 = int(round(centre[1] * H - vh / 2.0))
    x0 = min(max(x0, 0), W - vw)
    y0 = min(max(y0, 0), H - vh)
    part = img[y0:y0 + vh, x0:x0 + vw]
    k = max(int(np.ceil(max(vw, vh) / float(max_side))), 1)
    if k > 1:
        hh, ww = (vh // k) * k, (vw // k) * k
        part = part[:hh, :ww].reshape(hh // k, k, ww // k, k).mean(
            axis=(1, 3)).astype(img.dtype)
    return part, (x0, y0, vw, vh)
