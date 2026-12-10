"""A small line plot for the window: the mean brightness of the region of
interest (or the whole frame) against time, while a live experiment runs.

``series``: a list of ``{'label', 'rgba', 'points': [(x, y), ...]}``.
With ``log_x`` the x axis is logarithmic (points at x <= 0 are left out),
the usual way to show a recovery that is fast at first and slow later.
"""

from __future__ import annotations

import math

from kivy.core.text import Label as CoreLabel
from kivy.graphics import Color, Line, Rectangle
from kivy.metrics import dp
from kivy.properties import BooleanProperty, ListProperty, StringProperty
from kivy.uix.widget import Widget


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """Round numbers between lo and hi, about n of them."""
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    first = math.ceil(lo / step) * step
    out = []
    v = first
    while v <= hi + step * 1e-6:
        out.append(round(v, 10))
        v += step
    return out


def log_ticks(lo: float, hi: float) -> list[float]:
    """Powers of ten (and 2 and 5 between them when few) from lo to hi."""
    if lo <= 0 or hi <= lo:
        return []
    a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    decades = [10.0 ** k for k in range(a, b + 1)]
    out = [v for v in decades if lo <= v <= hi]
    if len(out) < 3:
        out = sorted(v * m for v in decades for m in (1, 2, 5)
                     if lo <= v * m <= hi)
    return out


def fmt(v: float) -> str:
    if v == 0:
        return '0'
    if abs(v) >= 1000:
        return f'{v / 1000:g}k'
    return f'{v:g}'


# Points drawn of one line at most: Kivy numbers the corners of a line
# wider than 1 with 16 bits (about 14 a point), so past about 4,700 points
# its triangles join the wrong corners.
MAX_LINE_POINTS = 2000


def thin(pts: list, n: int = MAX_LINE_POINTS) -> list:
    """At most about ``n`` of ``pts`` (in order): for each run of
    neighbouring points its lowest and highest, so that the spread of
    noisy points stays visible."""
    if len(pts) <= n:
        return pts
    step = math.ceil(len(pts) / max(n // 2, 1))
    out = []
    for k in range(0, len(pts), step):
        run = pts[k:k + step]
        lo = min(range(len(run)), key=lambda j: run[j][1])
        hi = max(range(len(run)), key=lambda j: run[j][1])
        out.extend(run[j] for j in sorted({lo, hi}))
    return out


class RecoveryPlot(Widget):
    series = ListProperty([])
    log_x = BooleanProperty(False)
    x_label = StringProperty('s')
    y_label = StringProperty('')
    empty_text = StringProperty('No data yet')

    def __init__(self, **kw):
        super().__init__(**kw)
        self.bind(pos=self.redraw, size=self.redraw, series=self.redraw,
                  log_x=self.redraw, empty_text=self.redraw)

    @staticmethod
    def _text(s: str, size=9):
        lab = CoreLabel(text=s, font_size=dp(size), color=(0.75, 0.78, 0.82, 1))
        lab.refresh()
        return lab.texture

    def _put(self, s, x, y, anchor='c', size=9):
        tex = self._text(s, size)
        w, h = tex.size
        if anchor == 'r':
            x -= w
        elif anchor == 'c':
            x -= w / 2
        Rectangle(texture=tex, pos=(x, y - h / 2), size=(w, h))

    def redraw(self, *_):
        self.canvas.clear()
        left, bottom = dp(40), dp(18)
        x0, y0 = self.x + left, self.y + bottom
        w = max(self.width - left - dp(8), 1)
        h = max(self.height - bottom - dp(8), 1)
        pts_all = []
        for s in self.series:
            for x, y in s['points']:
                if self.log_x and x <= 0:
                    continue
                if math.isfinite(x) and math.isfinite(y):
                    pts_all.append((x, y))
        with self.canvas:
            Color(0.07, 0.07, 0.08, 1)
            Rectangle(pos=self.pos, size=self.size)
            Color(0.35, 0.37, 0.40, 1)
            Line(points=[x0, y0 + h, x0, y0, x0 + w, y0], width=1)
            if not pts_all:
                self._put(self.empty_text, self.center_x, self.center_y,
                          size=11)
                return
            xs = [p[0] for p in pts_all]
            ys = [p[1] for p in pts_all]
            xlo, xhi = min(xs), max(xs)
            ylo, yhi = min(ys), max(ys)
            pad = (yhi - ylo) * 0.08 or abs(yhi) * 0.05 or 1.0
            ylo, yhi = ylo - pad, yhi + pad
            if self.log_x:
                xlo = max(xlo, 1e-3)
                lx0, lx1 = math.log10(xlo), math.log10(max(xhi, xlo * 10))
                tx = (lambda v: x0 + (math.log10(v) - lx0) / (lx1 - lx0) * w)
                xticks = log_ticks(xlo, 10 ** lx1)
            else:
                if xhi <= xlo:
                    xhi = xlo + 1.0
                tx = (lambda v: x0 + (v - xlo) / (xhi - xlo) * w)
                xticks = nice_ticks(xlo, xhi)

            def ty(v):
                return y0 + (v - ylo) / (yhi - ylo) * h
            Color(0.2, 0.21, 0.23, 1)
            for v in nice_ticks(ylo, yhi, 4):
                Line(points=[x0, ty(v), x0 + w, ty(v)], width=1)
                self._put(fmt(v), x0 - dp(3), ty(v), 'r')
            for v in xticks:
                if (v <= 0 and self.log_x):
                    continue
                X = tx(v)
                if x0 - 1 <= X <= x0 + w + 1:
                    Line(points=[X, y0, X, y0 + h], width=1)
                    self._put(fmt(v), X, y0 - dp(8))
            self._put(self.x_label, x0 + w, y0 - dp(8), 'r')
            for s in self.series:
                pts = thin([(tx(x), ty(y)) for x, y in s['points']
                            if not (self.log_x and x <= 0)
                            and math.isfinite(x) and math.isfinite(y)])
                if not pts:
                    continue
                Color(*s['rgba'])
                if len(pts) > 1:
                    Line(points=[c for p in pts for c in p], width=1.1)
                if len(pts) < 400:
                    for X, Y in pts:
                        Rectangle(pos=(X - dp(1.5), Y - dp(1.5)),
                                  size=(dp(3), dp(3)))
            # the series names
            ly = y0 + h - dp(6)
            for s in self.series[-6:]:
                Color(*s['rgba'])
                Rectangle(pos=(x0 + dp(6), ly - dp(3)), size=(dp(10), dp(3)))
                Color(1, 1, 1, 1)
                self._put(s['label'], x0 + dp(20), ly, 'l')
                ly -= dp(12)
