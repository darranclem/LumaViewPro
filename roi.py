"""Regions of interest drawn on the live image.

A region is ``{'kind': <tool>, 'points': [(fx, fy), ...]}``: the points
are fractions of the FULL camera frame, x to the right and y DOWN from the
top-left corner (as the rows of the array), so a region does not depend on
the binning or on the size the image is shown at.

- 'rectangle', 'square', 'ellipse', 'circle': two points, opposite corners
  of the box around the shape (the window makes a square or a circle
  equal-sided in pixels while it is drawn).
- 'polygon', 'freehand': the outline, three points or more.

What is shown and recorded is the smallest rectangle that holds the region
(:func:`bounds`, :func:`crop`); the outline is kept for drawing it.

No hardware and no UI in here.
"""

from __future__ import annotations

import math

TOOLS = ('rectangle', 'square', 'ellipse', 'circle', 'polygon', 'freehand')
DRAG_TOOLS = ('rectangle', 'square', 'ellipse', 'circle', 'freehand')
MIN_PX = 16                 # a region is never smaller than this, a side


def make(kind: str, points) -> dict | None:
    """The region for what was drawn, or None when that is not one (too
    few points, no area)."""
    if kind not in TOOLS:
        return None
    pts = [(min(max(float(x), 0.0), 1.0), min(max(float(y), 0.0), 1.0))
           for x, y in points]
    need = 3 if kind in ('polygon', 'freehand') else 2
    if len(pts) < need:
        return None
    region = {'kind': kind, 'points': pts}
    x0, y0, x1, y1 = bounds(region)
    if x1 - x0 <= 0.0 or y1 - y0 <= 0.0:
        return None
    return region


def bounds(region: dict) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1), fractions of the frame: the smallest rectangle
    that holds the region."""
    xs = [p[0] for p in region['points']]
    ys = [p[1] for p in region['points']]
    return (min(xs), min(ys), max(xs), max(ys))


def _span(lo: float, hi: float, n: int, w0: float, w1: float) -> tuple[int, int]:
    """Pixels lo..hi (fractions of the full frame) in an axis of ``n``
    pixels that shows the part w0..w1 of the full frame."""
    scale = n / max(w1 - w0, 1e-9)
    a = int(math.floor((lo - w0) * scale + 1e-6))
    b = int(math.ceil((hi - w0) * scale - 1e-6))
    a = min(max(a, 0), n)
    b = min(max(b, 0), n)
    least = min(MIN_PX, n)
    if b - a < least:               # too thin: widened about its middle
        a = min(max((a + b - least) // 2, 0), n - least)
        b = a + least
    return a, b


def pixels(region_or_bounds, width: int, height: int,
           rows=(0.0, 1.0)) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) in pixels of a ``width`` x ``height`` frame, for
    ``frame[y0:y1, x0:x1]``. ``rows``: the part of the full frame's height
    this frame holds (a camera that reads only some lines), as fractions."""
    b = bounds(region_or_bounds) if isinstance(region_or_bounds, dict) \
        else region_or_bounds
    x0, x1 = _span(b[0], b[2], int(width), 0.0, 1.0)
    y0, y1 = _span(b[1], b[3], int(height), float(rows[0]), float(rows[1]))
    return x0, y0, x1, y1


def crop(frame, region_or_bounds, rows=(0.0, 1.0)):
    """The part of ``frame`` inside the region's rectangle (a view, not a
    copy). ``rows`` as in :func:`pixels`."""
    if frame is None or region_or_bounds is None:
        return frame
    x0, y0, x1, y1 = pixels(region_or_bounds, frame.shape[1], frame.shape[0],
                            rows)
    return frame[y0:y1, x0:x1]


def camera_rows(region_or_bounds, full_lines: int) -> tuple[int, int]:
    """(first line, number of lines) of a frame of ``full_lines`` lines
    that the camera has to read for the region."""
    _, y0, _, y1 = pixels(region_or_bounds, 1, int(full_lines))
    return y0, y1 - y0


def outline(region: dict, steps: int = 72) -> list[tuple[float, float]]:
    """The closed outline of the region as points (fractions of the full
    frame), for drawing."""
    kind, pts = region['kind'], region['points']
    if kind in ('polygon', 'freehand'):
        return list(pts) + [pts[0]]
    x0, y0, x1, y1 = bounds(region)
    if kind in ('ellipse', 'circle'):
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
        return [(cx + rx * math.cos(2 * math.pi * i / steps),
                 cy + ry * math.sin(2 * math.pi * i / steps))
                for i in range(steps + 1)]
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def mask(region: dict, height: int, width: int):
    """Which pixels of the region's rectangle (as :func:`crop` gives it,
    ``height`` x ``width``) are inside the drawn shape: a bool array. A
    rectangle or square is all of it."""
    import numpy as np
    h, w = int(height), int(width)
    out = np.zeros((h, w), dtype=bool)
    if region is None or region['kind'] in ('rectangle', 'square'):
        out[:] = True
        return out
    x0, y0, x1, y1 = bounds(region)
    sx = w / max(x1 - x0, 1e-9)
    sy = h / max(y1 - y0, 1e-9)
    pts = [((x - x0) * sx, (y - y0) * sy) for x, y in outline(region)]
    try:
        import cv2
        poly = np.array([[round(x - 0.5), round(y - 0.5)] for x, y in pts],
                        dtype=np.int32)
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [poly], 1)
        out = m.astype(bool)
    except ImportError:
        # Even-odd rule at the pixel centres.
        yy, xx = np.mgrid[0:h, 0:w]
        xx = xx + 0.5
        yy = yy + 0.5
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            if ay == by:
                continue
            cross = ((ay > yy) != (by > yy)) &                 (xx < (bx - ax) * (yy - ay) / (by - ay) + ax)
            out ^= cross
    if not out.any():
        out[:] = True
    return out


def describe(region: dict | None, width: int = 0, height: int = 0) -> str:
    """The region in words: its shape and, with the size of the full frame
    given, the size of its rectangle in pixels."""
    if not region:
        return 'no region'
    text = region['kind']
    if width and height:
        x0, y0, x1, y1 = pixels(region, width, height)
        text += f', {x1 - x0} x {y1 - y0} px of {width} x {height}'
    return text
